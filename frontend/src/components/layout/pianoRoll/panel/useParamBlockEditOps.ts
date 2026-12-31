/*
 * 参数块（ParamBlock）的**编辑命令族**：编组 / 拆组 / 创建 / 删除 / 恢复删除 /
 * 应用分割结果 / 按位置分割 / 按播放头分割 / GAME 区间还原。
 *
 * 【为什么单独一个 hook】这些命令曾内联在 `usePianoRollPanelModel` 的 7.2k 行装配
 * 体里（约 600 行）。它们是**一次性用户命令**（菜单 / 快捷键触发，写完即落库），
 * 与手势的逐帧状态机没有交集 —— 依赖全部可以通过一个 deps 对象注入，是装配体里
 * 边界最干净的一族（对应 param-blocks.md 分层里的"提交事务 / 持久化"一侧）。
 *
 * 【为什么 ref 接线留在模型】手势层需要经 `xxxRef` 稳定地取用这些命令（不随渲染
 * 换绑），`useLatestRefValue` 的接线因此留在模型里紧跟调用点 —— 语义与拆分前
 * 完全一致。
 *
 * 函数体自模型机械搬家而来 —— 零行为变化。
 */
import { useCallback, type Dispatch, type RefObject, type SetStateAction } from "react";
import { useAppStore } from "../../../../app/hooks";
import {
    markProjectEdited,
    seekPlayhead,
    setPlayheadSec,
} from "../../../../features/session/sessionSlice";
import type { SessionState } from "../../../../features/session/sessionSlice";
import { timelineApi } from "../../../../services/api";
import { frontendLog } from "../../../../services/frontendLog";
import { backendDetail } from "../../../../services/invoke";
import { useI18n } from "../../../../i18n/I18nProvider";
import { publishParamBlockFeedback, publishParamBlockWriteFailure } from "../paramBlockFeedback";
import { trackParamBlockCommit } from "../paramBlockCommitCoordinator";
import { reportParamBlockDiagnostic } from "../paramBlockDiagnostics";
import { reportParamBlockLocalRejection } from "./paramBlockFailureReporting";
import { warnDev } from "../devWarn";
import { composeParamBlockView } from "../paramBlockComposition";
import { planParamBlockGesture } from "../paramBlockGesture";
import { toFrame, type ParamBlockSourceClip } from "../paramBlockProjection";
import {
    expandParamBlockSelection,
    logicalFrameRangesFromView,
    paramBlockRestoreRanges,
} from "../paramBlockSelection";
import type { ParamBlockSelectionAnchor } from "../paramBlockSelectionGesture";
import { resolveParamBlockSplitSelection } from "../paramBlockSplitSelection";
import { logicalBlockId } from "../paramBlockTypes";
import {
    blocksFromViewForPanel,
    createParamBlock,
    deleteParamBlocks,
    groupParamBlocks,
    isStrictlyInsideParamBlock,
    resolveParamBlockSplitSec,
    resolveParamBlockSplitTarget,
    resolveSplittableParamBlockAt,
    restoreDeletedParamBlocks,
    splitParamBlock,
    ungroupParamBlocks,
    type ParamBlock,
    type ParamBlockState,
} from "../paramBlocks";
import { normalizeSelection, selectionToFrameRanges, type ParamSelection } from "../paramSelection";
import { withParamUndoGroup } from "../withParamUndoGroup";
import type { ParamBlockView } from "../paramBlockTypes";
import { resolveParamBlockTimeSnapResult } from "../paramBlockSnap";
import type { useParamBlockPersistence } from "../useParamBlockPersistence";
import type { PianoRollKernelHost } from "../kernel/host/pianoRollKernelHost";

/** 模型传入的依赖（字段清单即函数体实际引用面）。 */
export interface ParamBlockEditOpsDeps {
    rootTrackId: string | null;
    rootTrackIdRef: RefObject<string | null>;
    editParam: string;
    /** 参与吸附上下文的会话字段（时间轴吸附 / 网格 / BPM / 拍号 / Tempo Map / 轨道 / 多选）。 */
    session: Pick<
        SessionState,
        | "timelineSnap"
        | "project"
        | "bpm"
        | "beats"
        | "tempoMap"
        | "tracks"
        | "multiSelectedClipIds"
    >;
    /** 当前根下参与块几何的 clip（含 GAME / take 投影）。 */
    paramBlockClips: SessionState["clips"];
    paramBlockStateRef: RefObject<ParamBlockState>;
    setParamBlockState: Dispatch<SetStateAction<ParamBlockState>>;
    paramBlockSourceClipsRef: RefObject<readonly ParamBlockSourceClip[]>;
    paramBlocksWithValuesRef: RefObject<readonly ParamBlock[]>;
    paramBlockAnchorRef: RefObject<ParamBlockSelectionAnchor | null>;
    selectionRef: RefObject<ParamSelection | null>;
    hostRef: RefObject<PianoRollKernelHost | null>;
    pxPerSecRef: RefObject<number>;
    selectedParamBlockIdsNow: () => string[];
    setParamBlockSelection: (selection: ParamSelection | null) => void;
    clearParamBlockSelection: () => void;
    composeParamBlockViewNow: () => ParamBlockView | null;
    persistParamBlockEdits: (state: ParamBlockState) => void;
    requireBlockPersistenceReady: () => boolean;
    invalidateParamBlockVisualPreviews: (
        reason: "structure" | "history" | "layout" | "timeout" | "error",
    ) => void;
    bumpParamBlockStructure: () => void;
    setParamBlockContextMenu: Dispatch<SetStateAction<{ x: number; y: number } | null>>;
    blockPersistence: ReturnType<typeof useParamBlockPersistence>;
    dispatch: import("../../../../app/store").AppDispatch;
}

export function useParamBlockEditOps(deps: ParamBlockEditOpsDeps) {
    const {
        rootTrackId,
        rootTrackIdRef,
        editParam,
        session: s,
        paramBlockClips,
        paramBlockStateRef,
        setParamBlockState,
        paramBlockSourceClipsRef,
        paramBlocksWithValuesRef,
        paramBlockAnchorRef,
        selectionRef,
        hostRef,
        pxPerSecRef,
        selectedParamBlockIdsNow,
        setParamBlockSelection,
        clearParamBlockSelection,
        composeParamBlockViewNow,
        persistParamBlockEdits,
        requireBlockPersistenceReady,
        invalidateParamBlockVisualPreviews,
        bumpParamBlockStructure,
        setParamBlockContextMenu,
        blockPersistence,
        dispatch,
    } = deps;
    const { tf } = useI18n();
    const store = useAppStore();

    const groupSelectedParamBlocks = useCallback(() => {
        if (!requireBlockPersistenceReady()) return;
        // Read the live command operands, not the render closure: two quick
        // commands must see the edit set produced by the first one.
        const state = paramBlockStateRef.current;
        const blocks = paramBlocksWithValuesRef.current;
        const clips = paramBlockSourceClipsRef.current;
        const result = groupParamBlocks({
            state,
            blocks,
            selectedBlockIds: selectedParamBlockIdsNow(),
            clips,
        });
        // 前置条件不满足 = 静默 no-op（与时间轴的 `groupClips` 同一约定）。
        // 菜单项已经置灰；走到这里只可能是"菜单打开后状态变了"。
        if (!result.ok) return;
        invalidateParamBlockVisualPreviews("structure");
        setParamBlockState(result.state);
        persistParamBlockEdits(result.state);
        const previousIds = new Set(state.editSet.blocks.map((block) => block.id));
        const createdGroup = result.state.editSet.blocks.find(
            (block) => block.geometry.kind === "group" && !previousIds.has(block.id),
        );
        if (createdGroup !== undefined && rootTrackId !== null) {
            const view = composeParamBlockView(
                rootTrackId,
                clips,
                result.state.editSet,
                result.state.framePeriodMs,
            );
            const ranges = logicalFrameRangesFromView(view.blocks, createdGroup.id);
            setParamBlockSelection(normalizeSelection(ranges));
            paramBlockAnchorRef.current =
                ranges.length > 0
                    ? { blockId: createdGroup.id, frame: ranges[0]!.startFrame }
                    : null;
        } else {
            clearParamBlockSelection();
        }
        setParamBlockContextMenu(null);
    }, [
        clearParamBlockSelection,
        invalidateParamBlockVisualPreviews,
        paramBlockAnchorRef,
        paramBlockSourceClipsRef,
        paramBlockStateRef,
        paramBlocksWithValuesRef,
        persistParamBlockEdits,
        requireBlockPersistenceReady,
        rootTrackId,
        selectedParamBlockIdsNow,
        setParamBlockContextMenu,
        setParamBlockSelection,
        setParamBlockState,
    ]);
    const ungroupSelectedParamBlocks = useCallback(() => {
        if (!requireBlockPersistenceReady()) return;
        const state = paramBlockStateRef.current;
        const clips = paramBlockSourceClipsRef.current;
        const selectedIds = selectedParamBlockIdsNow().filter((id) =>
            paramBlocksWithValuesRef.current.some(
                (block) => logicalBlockId(block) === id && block.kind === "grouped",
            ),
        );
        // 没有编组块可拆 = 静默；菜单项已经置灰。
        if (selectedIds.length === 0) return;
        try {
            const next = ungroupParamBlocks(state, selectedIds);
            invalidateParamBlockVisualPreviews("structure");
            setParamBlockState(next);
            persistParamBlockEdits(next);
            if (rootTrackId !== null) {
                const view = composeParamBlockView(
                    rootTrackId,
                    clips,
                    next.editSet,
                    next.framePeriodMs,
                );
                const childIds = new Set(
                    selectedIds.flatMap((id) => {
                        const group = state.editSet.blocks.find(
                            (block) => block.id === id && block.geometry.kind === "group",
                        );
                        return group?.geometry.kind === "group"
                            ? group.geometry.children.map((child) => child.id)
                            : [];
                    }),
                );
                const remainingIds = new Set(
                    next.editSet.blocks
                        .filter((block) => block.deleted !== true && childIds.has(block.id))
                        .map((block) => block.id),
                );
                const remainingBlocks = view.blocks.filter((block) =>
                    remainingIds.has(logicalBlockId(block)),
                );
                const ranges = remainingBlocks.flatMap((block) =>
                    logicalFrameRangesFromView(view.blocks, block.id),
                );
                setParamBlockSelection(normalizeSelection(ranges));
                const firstRemaining = remainingBlocks[0];
                paramBlockAnchorRef.current =
                    firstRemaining === undefined
                        ? null
                        : {
                              blockId: logicalBlockId(firstRemaining),
                              frame: firstRemaining.startFrame,
                          };
            } else {
                clearParamBlockSelection();
            }
            setParamBlockContextMenu(null);
        } catch (error) {
            warnDev("[pianoRoll] ungroup param blocks failed: " + String(error));
        }
    }, [
        clearParamBlockSelection,
        invalidateParamBlockVisualPreviews,
        paramBlockAnchorRef,
        paramBlockSourceClipsRef,
        paramBlockStateRef,
        paramBlocksWithValuesRef,
        persistParamBlockEdits,
        requireBlockPersistenceReady,
        rootTrackId,
        selectedParamBlockIdsNow,
        setParamBlockContextMenu,
        setParamBlockSelection,
        setParamBlockState,
    ]);
    const createParamBlocksFromSelection = useCallback(() => {
        if (!rootTrackId || !requireBlockPersistenceReady()) return;
        const ranges = selectionToFrameRanges(selectionRef.current);
        if (ranges.length === 0) return;
        const framePeriodMs = paramBlockStateRef.current.framePeriodMs;
        let working = paramBlockStateRef.current;
        let changed = false;
        let lastCreatedId: string | null = null;
        let lastCreatedFrame = 0;
        const failures: string[] = [];
        for (const range of ranges) {
            const result = createParamBlock({
                state: working,
                clips: paramBlockSourceClipsRef.current,
                startSec: (range.startFrame * framePeriodMs) / 1000,
                endSec: ((range.startFrame + range.frameCount) * framePeriodMs) / 1000,
                value: editParam === "pitch" ? 60 : null,
            });
            if (!result.ok) {
                failures.push(result.reason);
                continue;
            }
            working = result.state;
            changed = true;
            lastCreatedId = result.blockId;
            lastCreatedFrame = range.startFrame;
        }
        if (!changed) {
            if (failures.length > 0) {
                reportParamBlockLocalRejection({
                    code: "create_block_failed",
                    detail: failures.join(", "),
                    gesture: "create",
                    rootTrackId,
                    tf,
                });
            }
            return;
        }
        if (failures.length > 0) {
            reportParamBlockLocalRejection({
                code: "create_block_partially_failed",
                detail: failures.join(", "),
                gesture: "create",
                rootTrackId,
                tf,
            });
        }
        invalidateParamBlockVisualPreviews("structure");
        setParamBlockState(working);
        if (lastCreatedId !== null) {
            paramBlockAnchorRef.current = {
                blockId: lastCreatedId,
                frame: lastCreatedFrame,
            };
        }
        persistParamBlockEdits(working);
        bumpParamBlockStructure();
        setParamBlockContextMenu(null);
    }, [
        bumpParamBlockStructure,
        editParam,
        invalidateParamBlockVisualPreviews,
        paramBlockAnchorRef,
        paramBlockSourceClipsRef,
        paramBlockStateRef,
        persistParamBlockEdits,
        requireBlockPersistenceReady,
        rootTrackId,
        selectionRef,
        setParamBlockContextMenu,
        setParamBlockState,
        tf,
    ]);

    const deleteSelectedParamBlocks = useCallback(() => {
        if (!requireBlockPersistenceReady()) return;
        const result = deleteParamBlocks({
            state: paramBlockStateRef.current,
            blocks: paramBlocksWithValuesRef.current,
            selectedBlockIds: selectedParamBlockIdsNow(),
            clips: paramBlockSourceClipsRef.current,
        });
        // 没选中块 / 块不可删 = 静默；菜单项已经置灰。
        if (!result.ok) return;
        invalidateParamBlockVisualPreviews("structure");
        setParamBlockState(result.state);
        persistParamBlockEdits(result.state);
        clearParamBlockSelection();
        setParamBlockContextMenu(null);
    }, [
        clearParamBlockSelection,
        invalidateParamBlockVisualPreviews,
        paramBlockSourceClipsRef,
        paramBlockStateRef,
        paramBlocksWithValuesRef,
        persistParamBlockEdits,
        requireBlockPersistenceReady,
        selectedParamBlockIdsNow,
        setParamBlockContextMenu,
        setParamBlockState,
    ]);
    const restoreParamBlocks = useCallback(() => {
        if (!requireBlockPersistenceReady()) return;
        const state = paramBlockStateRef.current;
        const clips = paramBlockSourceClipsRef.current;
        const deletedSnapshots = state.lastDeletedBlocks ?? [];
        const result = restoreDeletedParamBlocks({
            state,
        });
        // 没有可恢复的块 = 静默；菜单项已经置灰。
        if (!result.ok) return;
        invalidateParamBlockVisualPreviews("structure");
        setParamBlockState(result.state);
        persistParamBlockEdits(result.state);
        if (rootTrackId !== null) {
            const view = composeParamBlockView(
                rootTrackId,
                clips,
                result.state.editSet,
                result.state.framePeriodMs,
            );
            const restoredIds = new Set(deletedSnapshots.map((snapshot) => snapshot.block.id));
            const ranges = view.blocks
                .filter((block) => restoredIds.has(logicalBlockId(block)))
                .flatMap((block) => logicalFrameRangesFromView(view.blocks, block.id));
            setParamBlockSelection(normalizeSelection(ranges));
            paramBlockAnchorRef.current =
                ranges.length > 0
                    ? { blockId: result.blockId, frame: ranges[0]!.startFrame }
                    : null;
        } else {
            clearParamBlockSelection();
        }
        setParamBlockContextMenu(null);
    }, [
        clearParamBlockSelection,
        invalidateParamBlockVisualPreviews,
        paramBlockAnchorRef,
        paramBlockSourceClipsRef,
        paramBlockStateRef,
        persistParamBlockEdits,
        requireBlockPersistenceReady,
        rootTrackId,
        setParamBlockContextMenu,
        setParamBlockSelection,
        setParamBlockState,
    ]);
    const applyParamBlockEdit = useCallback(
        (result: ReturnType<typeof splitParamBlock>, gesture: "split" | "create" = "split") => {
            if (!requireBlockPersistenceReady()) return;
            /*
             * 能走到这里说明前置条件已经通过（目标块由调用方按位置解析），
             * 失败属于实现层问题：开发构建打印，生产静默。
             */
            if (!result.ok) {
                reportParamBlockDiagnostic({
                    code: result.reason,
                    gesture,
                    rootTrackId,
                    blockId: null,
                    frame: null,
                });
                reportParamBlockLocalRejection({
                    code: result.reason,
                    gesture,
                    rootTrackId,
                    tf,
                });
                return;
            }
            invalidateParamBlockVisualPreviews("structure");
            setParamBlockState(result.state);
            persistParamBlockEdits(result.state);
            setParamBlockContextMenu(null);
        },
        [
            invalidateParamBlockVisualPreviews,
            persistParamBlockEdits,
            requireBlockPersistenceReady,
            rootTrackId,
            setParamBlockContextMenu,
            setParamBlockState,
            tf,
        ],
    );
    /**
     * 在播放头处分割。
     *
     * 【操作数由位置决定】块在时间上互不重叠，播放头最多落在一个块里 —— "切哪个块"
     * 天然唯一。要求先选中一个块是多余的一步，还会在 Slip 之后拿旧几何当判据
     * （"切分点离边缘太近"正是这么来的）。与时间轴的 `resolveSplitTargetsAtSec`
     * 同一条思路：位置解析优先，解析不到就静默。
     *
     * 【前置条件不满足 = 静默】没有块 / 编组块 / 切点贴边：没有提示、没有 IPC、
     * 不改选择。只有后端真的拒绝才进状态栏。
     */
    const splitParamBlockAtSec = useCallback(
        (args: {
            readonly rawSec: number;
            readonly targetBlockId?: string;
            readonly snapToggleHeld?: boolean;
            readonly movePlayhead?: boolean;
            readonly selectResult?: boolean;
            /**
             * "none" = exact playhead split; "grid" = click split with
             * grid / clip-edge snapping, but never the playhead itself.
             */
            readonly snapMode?: "none" | "grid";
        }): boolean => {
            if (rootTrackId === null) return false;
            const state = paramBlockStateRef.current;
            const clips = paramBlockSourceClipsRef.current;
            /*
             * Compose from the live command operands. React may not have
             * committed the previous split yet; reading paramBlockViewRef here
             * would split the pre-previous geometry.
             */
            const view = composeParamBlockView(
                rootTrackId,
                clips,
                state.editSet,
                state.framePeriodMs,
            );
            const rawSec = args.rawSec;
            const framePeriodMs = view.framePeriodMs;
            const blocks = blocksFromViewForPanel(rootTrackId, view);
            /*
             * A target id is only a hint. If it no longer strictly contains the
             * split position, the gesture must fail rather than silently split
             * a different block that happens to share an id.
             */
            const target =
                args.targetBlockId === undefined
                    ? resolveParamBlockSplitTarget(blocks, rawSec, framePeriodMs)
                    : (blocks.find(
                          (block) =>
                              (block.id === args.targetBlockId ||
                                  logicalBlockId(block) === args.targetBlockId) &&
                              /*
                               * 与播放头分支同一口径（整数帧）。旧实现在这里用浮点秒判
                               * 包含，边界上（rawSec 与块起点相差不到一帧）两个分支会给出
                               * 不同结论 —— 表现为「位置明显在块内，却提示切分点太靠边」。
                               */
                              isStrictlyInsideParamBlock(block, rawSec, framePeriodMs),
                      ) ?? null);
            if (target === null) return false;
            const selectionBefore = selectionRef.current;
            const snapToggleHeld = args.snapToggleHeld === true;
            const pxPerSec = hostRef.current?.getAxis()?.pxPerSec ?? pxPerSecRef.current;
            const snapMode = args.snapMode ?? "grid";
            let splitSec = rawSec;
            if (snapMode === "grid") {
                const snap = resolveParamBlockTimeSnapResult({
                    rawSec,
                    settings: s.timelineSnap,
                    grid: s.project.gridSize,
                    bpm: s.bpm,
                    beatsPerBar: Math.max(1, Math.round(s.beats || 4)),
                    tempoMap: s.tempoMap,
                    pxPerSec,
                    clips: paramBlockClips,
                    tracks: s.tracks,
                    selectedClipIds: s.multiSelectedClipIds,
                    playheadSec: rawSec,
                    originSec: target.startSec,
                    toggleModifierActive: snapToggleHeld,
                    includePlayhead: false,
                });
                const snapped = resolveParamBlockSplitSec({
                    sec: rawSec,
                    snapSec: () => snap.sec,
                    enabled: s.timelineSnap.enabled !== snapToggleHeld,
                    pxPerSec,
                    thresholdPx: 12,
                });
                if (isStrictlyInsideParamBlock(target, snapped, framePeriodMs)) splitSec = snapped;
            }
            // A split is a click, not a drag: never publish a snap guide here.
            // The playhead split is exact; the click split may move to a grid /
            // clip edge, but it never publishes the playhead line.
            const plan = planParamBlockGesture({
                clips,
                edits: state.editSet,
                framePeriodMs,
                gesture: {
                    kind: "split",
                    blockId: target.id,
                    frame: toFrame(splitSec, framePeriodMs),
                },
            });
            if (!plan.ok) {
                reportParamBlockDiagnostic({
                    code: plan.error.code,
                    gesture: "split",
                    rootTrackId,
                    blockId: target.id,
                    frame: toFrame(splitSec, framePeriodMs),
                    ...(plan.error.detail === undefined ? {} : { detail: plan.error.detail }),
                });
                if (plan.error.code === "split_too_close_to_edge") {
                    publishParamBlockFeedback({
                        text: tf("status_param_block_split_too_close"),
                        tone: "warning",
                        holdMs: 3000,
                    });
                } else {
                    reportParamBlockLocalRejection({
                        code: plan.error.code,
                        ...(plan.error.detail === undefined ? {} : { detail: plan.error.detail }),
                        gesture: "split",
                        rootTrackId,
                        blockId: target.id,
                        tf,
                    });
                }
                return false;
            }
            const next: ParamBlockState = { ...state, editSet: plan.plan.edits };
            invalidateParamBlockVisualPreviews("structure");
            setParamBlockState(next);
            persistParamBlockEdits(next);
            if (args.movePlayhead === true) {
                dispatch(setPlayheadSec(splitSec));
                void dispatch(seekPlayhead(splitSec));
            }
            const leftBlockId = plan.plan.leftBlockId;
            const rightBlockId = plan.plan.rightBlockId;
            if (args.selectResult !== false) {
                const nextSelection = resolveParamBlockSplitSelection({
                    beforeBlocks: view.blocks,
                    beforeSelection: selectionBefore,
                    splitFrame: toFrame(splitSec, framePeriodMs),
                    targetLogicalId: logicalBlockId(target),
                    leftBlockId,
                    rightBlockId,
                    viewAfter: plan.plan.viewAfter,
                    rightSpan: plan.plan.rightSpan,
                });
                setParamBlockSelection(nextSelection.selection);
                paramBlockAnchorRef.current = nextSelection.anchor;
            }
            bumpParamBlockStructure();
            setParamBlockContextMenu(null);
            return true;
        },
        [
            bumpParamBlockStructure,
            dispatch,
            hostRef,
            invalidateParamBlockVisualPreviews,
            paramBlockAnchorRef,
            paramBlockClips,
            paramBlockSourceClipsRef,
            paramBlockStateRef,
            persistParamBlockEdits,
            pxPerSecRef,
            rootTrackId,
            s.beats,
            s.bpm,
            s.multiSelectedClipIds,
            s.project.gridSize,
            s.tempoMap,
            s.timelineSnap,
            s.tracks,
            selectionRef,
            setParamBlockContextMenu,
            setParamBlockSelection,
            setParamBlockState,
            tf,
        ],
    );
    const splitParamBlockAtPlayhead = useCallback(
        (snapToggleHeld = false) => {
            const rawSec = store.getState().session.playheadSec;
            splitParamBlockAtSec({
                rawSec,
                snapToggleHeld,
                movePlayhead: false,
                snapMode: "none",
            });
        },
        [splitParamBlockAtSec, store],
    );
    /** 实时求值：播放头移动 / 块结构变化后，菜单打开即得到正确可用态。 */
    const canSplitParamBlockAtPlayhead = useCallback((): boolean => {
        const view = composeParamBlockViewNow();
        if (view === null || rootTrackId === null) return false;
        return (
            resolveSplittableParamBlockAt(
                blocksFromViewForPanel(rootTrackId, view),
                store.getState().session.playheadSec,
                view.framePeriodMs,
                {
                    clips: paramBlockSourceClipsRef.current,
                    edits: paramBlockStateRef.current.editSet,
                },
            ) !== null
        );
    }, [
        composeParamBlockViewNow,
        paramBlockSourceClipsRef,
        paramBlockStateRef,
        rootTrackId,
        store,
    ]);
    const restoreGameParamBlocks = useCallback(() => {
        if (!requireBlockPersistenceReady()) return;
        const state = paramBlockStateRef.current;
        const view = composeParamBlockViewNow();
        if (view === null || !rootTrackId) return;
        const ranges = paramBlockRestoreRanges(
            view.blocks,
            selectedParamBlockIdsNow(),
            selectionRef.current,
        );
        if (ranges.length === 0) return;
        const requestRoot = rootTrackId;
        invalidateParamBlockVisualPreviews("structure");
        // 「按 GAME 区间还原」这一条菜单命令 = 一个宿主撤销块。这条写入绕过块
        // 写入队列（后端直接落盘），所以分组只能在这里自己开。
        const request = withParamUndoGroup("param_block", () =>
            timelineApi.restoreGameParamBlocks({
                rootTrackId,
                ranges,
                checkpoint: true,
            }),
        );
        void trackParamBlockCommit("restore", requestRoot, request)
            .then((reply) => {
                if (rootTrackIdRef.current !== requestRoot) return;
                /*
                 * 【必须把回包交回持久化钩子】这条写入绕过了 `commit`，服务端代次
                 * 已经前进而钩子里的权威镜像还停在旧值 —— 下一次提交就会以过期基准
                 * 被 CAS 拒绝（表现为"还原之后编辑点了没反应"）。`adopt` 走的是
                 * 同一条落地路径（含单调闸与手势守卫），不需要多一次 IPC。
                 */
                blockPersistence.adopt(rootTrackId, reply);
                const next: ParamBlockState = {
                    ...state,
                    rootTrackId,
                    editSet: reply.edits,
                    framePeriodMs: reply.view.framePeriodMs,
                };
                setParamBlockState(next);
                setParamBlockSelection(expandParamBlockSelection(reply.view.blocks, ranges));
                const restored = reply.view.blocks.find((block) =>
                    ranges.some(
                        (range) =>
                            block.startFrame < range.startFrame + range.frameCount &&
                            block.endFrameExclusive > range.startFrame,
                    ),
                );
                paramBlockAnchorRef.current =
                    restored === undefined
                        ? null
                        : { blockId: logicalBlockId(restored), frame: restored.startFrame };
                dispatch(markProjectEdited());
            })
            .catch((error) => {
                frontendLog("error", "[pianoRoll] restore blocks failed", error);
                /* 这条命令不走块写入队列（整段还原由后端直接落盘），所以由这里上报。 */
                publishParamBlockWriteFailure({
                    failure: "transport",
                    error: {
                        code: "restore_failed",
                        detail: backendDetail(error) ?? String(error),
                    },
                    tf,
                });
            });
        setParamBlockContextMenu(null);
    }, [
        blockPersistence,
        composeParamBlockViewNow,
        dispatch,
        invalidateParamBlockVisualPreviews,
        paramBlockAnchorRef,
        paramBlockStateRef,
        requireBlockPersistenceReady,
        rootTrackId,
        rootTrackIdRef,
        selectedParamBlockIdsNow,
        selectionRef,
        setParamBlockContextMenu,
        setParamBlockSelection,
        setParamBlockState,
        tf,
    ]);

    return {
        groupSelectedParamBlocks,
        ungroupSelectedParamBlocks,
        createParamBlocksFromSelection,
        deleteSelectedParamBlocks,
        restoreParamBlocks,
        applyParamBlockEdit,
        splitParamBlockAtSec,
        splitParamBlockAtPlayhead,
        canSplitParamBlockAtPlayhead,
        restoreGameParamBlocks,
    };
}
