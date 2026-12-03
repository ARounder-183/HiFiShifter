/**
 * `onParamBlockPointerDown` 的机械搬家产物。
 *
 * 【为什么 `paramBlockSpec` 用 thunk】它在模型里声明在指针回调之后
 * （`useParamBlockRenderSpec` 的返回值）。若按值放进 deps 对象，模型在调用本
 * hook 时会触发 TDZ；`() => paramBlockSpec` 只在手势真正发生时才读那个绑定，
 * 与原来 `useCallback` 闭包捕获同一渲染的绑定完全等价。
 */
import {
    useCallback,
    type Dispatch,
    type MutableRefObject,
    type RefObject,
    type SetStateAction,
} from "react";
import type { AppDispatch } from "../../../../app/store";
import type { useAppStore } from "../../../../app/hooks";
import type { ClipSourceGeometry } from "../../../../features/session/clipGeometryTypes";
import type { ClipInfo } from "../../../../features/session/sessionTypes";
import type { SessionState } from "../../../../features/session/sessionSlice";
import type { KeybindingMap } from "../../../../features/keybindings/types";
import type { ScaleLike } from "../../../../utils/musicalScales";
import type { EdgeScrollDriver } from "../kernel/edgeScrollDriver";
import type {
    MutablePianoRollKernelData,
    PianoRollParamBlockSpec,
} from "../kernel/host/pianoRollKernelData";
import type { PianoRollKernelHost } from "../kernel/host/pianoRollKernelHost";
import type { LiveEditFlag } from "../liveEditFlag";
import type { ParamBlock, ParamBlockEditResult, ParamBlockState } from "../paramBlocks";
import type {
    ParamBlockDragActivity,
    ParamBlockDragCommit,
    ParamBlockDragSnapshot,
    ParamBlockDragStart,
} from "../paramBlockDrag";
import type { ParamBlockSpecColors } from "../paramBlockRenderSpec";
import type { ParamBlockSelectionAnchor } from "../paramBlockSelectionGesture";
import type { ParamBlockView } from "../paramBlockTypes";
import type {
    ParamBlockEpoch,
    ParamBlockVisualTransaction,
    ParamBlockVisualTransactionKind,
} from "../paramBlockVisualTransaction";
import type { ParamAuthoritySnapshot } from "../paramBlockTransaction";
import type { ParamSelection } from "../paramSelection";
import type { ParamName, ParamViewSegment, StrokeMode } from "../types";
import type { useParamBlockEditOps } from "./useParamBlockEditOps";
import type { useParamBlockPersistence } from "../useParamBlockPersistence";
import type { ParamBlockResizePreview } from "./useParamBlockRenderSpec";
import type { ParamValuePreviewPayload } from "./useParamValuePreviewPublisher";
import type { usePianoRollInteractions } from "../usePianoRollInteractions";
import { seekPlayhead, setPlayheadSec } from "../../../../features/session/sessionSlice";
import {
    firstBinding,
    isModifierActive,
    isNoneBinding,
} from "../../../../features/keybindings/keybindingsSlice";
import { normalizeSelection, removeRangeAtFrame, selectionFromFrames } from "../paramSelection";
import {
    expandParamBlockSelection,
    logicalFrameRangesFromView,
    paramBlockIdsInSelection,
    paramBlockLogicalFrameRanges,
} from "../paramBlockSelection";
import {
    resolveBlockAnchor,
    resolveBlockPressPlan,
    type BlockClickMode,
} from "../paramBlockSelectionGesture";
import { selectionForRangeDrag } from "../paramSelectionDrag";
import {
    captureParamBlockCreateCurve,
    enqueueParamBlockCreateCommit,
} from "../paramBlockCreationTransaction";
import { frontendLog } from "../../../../services/frontendLog";
import { planParamBlockGesture, type ParamBlockGesturePlan } from "../paramBlockGesture";
import { reportParamBlockDiagnostic } from "../paramBlockDiagnostics";
import { createParamBlockWritePlan } from "./paramBlockCreateWritePlan";
import { reportParamBlockWriteFailure } from "./paramBlockFailureReporting";
import { toFrame } from "../paramBlockProjection";
import { logicalBlockId } from "../paramBlockTypes";
import { readPvRange } from "../selectionEditData";
import { startPointerGesture } from "../gestures/pointerGesture";
import { armRightDragContextMenuGuard } from "../../../../utils/rightDragContextMenuGuard";
import {
    clearParamBlockValues,
    paramBlockEdgeCandidates,
    hitTestParamBlockEdges,
    hitTestParamBlockTransitionHandles,
    hitTestParamBlocksAtPoint,
    blocksFromViewForPanel,
    applyFullResSegmentsToParamView,
    projectParamBlockCreatePreviewFromBase,
    shiftParamBlockCurveValuesToTarget,
    nearestParamBlockByTime,
    resolveParamBlockCreateSpan,
    resolveParamBlockResizeTarget,
    buildParamBlockTransitionPreview,
    PARAM_BLOCK_TRANSITION_HANDLE_OUTSET_X_PX,
    PARAM_BLOCK_TRANSITION_HANDLE_OUTSET_Y_PX,
    sortParamBlocksByTime,
    createParamBlock,
    clipAtParamBlockCreateSpan,
    resolveCreatedParamBlockValue,
    newParamBlockId,
} from "../paramBlocks";
import { resolveParamBlockPanelValues } from "../paramBlockFrame";
import { buildParamBlockRenderSpec, type ParamBlockRenderBlock } from "../paramBlockRenderSpec";
import {
    adoptParamBlockVisualStructureAfterCreate,
    adoptParamBlockVisualStructureAfterEdits,
} from "../paramBlockVisualTransaction";
import { stampParamBlockCurveIntent } from "../paramBlockPreviewRelease";
import { getDrawPreviewValue } from "../paramValuePreviewLogic";
import {
    resolveParamBlockCreateShape,
    resolveParamBlockModifierSnapshot,
    type ParamBlockCreateShape,
} from "../paramBlockModifierPolicy";
import {
    clearParamBlockSnapHighlight,
    publishParamBlockSnapHighlight,
    resolveParamBlockTimeSnapResult,
} from "../paramBlockSnap";
import { viewportPxToSec } from "../../renderKernel/timelineAxis.js";
import { createRafCoalescedReplay } from "./gesturePreviewRaf";

/**
 * 新建块松手后的交接（模型里的局部类型，随回调搬过来）。
 */
type ParamBlockCreateHandoff = {
    readonly blockId: string;
    /** 松手提交的时刻；`resolveParamBlockRelease` 用它算超时。 */
    readonly startedAt: number;
    readonly curveRevisionAtStart: number;
    authorityRequestSeqAtCommit: number;
    requiresCurveAuthority: boolean;
    /** 提交成功回包里的新后端曲线代次（预览释放的唯一证据）。 */
    curveRevisionCommitted?: number;
    committedSegments?: readonly { startFrame: number; values: readonly number[] }[];
    committed: boolean;
};

export interface ParamBlockPointerDownDeps {
    applyDenseToLiveEdit: (
        pv: ParamViewSegment,
        denseStartFrame: number,
        dense: number[] | null,
        minF: number,
        maxF: number,
        mode: StrokeMode,
    ) => void;
    applyParamBlockEditRef: RefObject<((result: ParamBlockEditResult) => void) | null>;
    beginBlockDrag: (args: ParamBlockDragStart) => boolean;
    beginParamBlockMorphRef: RefObject<
        ReturnType<typeof usePianoRollInteractions>["beginParamBlockMorph"]
    >;
    blockPersistence: ReturnType<typeof useParamBlockPersistence>;
    bounds: { min: number; max: number };
    bumpParamBlockStructure: () => void;
    bumpRefreshToken: () => void;
    clearStaleBlockCentersAfterParamEdit: (op: string) => void;
    dispatch: AppDispatch;
    editParam: string;
    effectiveProjectScale: ScaleLike;
    ensureLiveEditBase: (pv: ParamViewSegment) => void;
    getAuthorityWatermark: () => { issuedRequestSeq: number; appliedRequestSeq: number };
    hostRef: RefObject<PianoRollKernelHost | null>;
    invalidate: () => void;
    invalidateParamBlockSpec: () => void;
    kernelDataRef: RefObject<MutablePianoRollKernelData>;
    liveEditActiveRef: LiveEditFlag;
    mergedKeybindings: KeybindingMap;
    onParamCommitSucceeded: () => void;
    paramAuthoritySnapshot: ParamAuthoritySnapshot;
    paramBlockActiveGestureTokenRef: RefObject<number | null>;
    paramBlockAnchorRef: RefObject<ParamBlockSelectionAnchor | null>;
    paramBlockClickCandidateRef: RefObject<{
        readonly blockId: string;
        readonly at: number;
    } | null>;
    paramBlockClips: ClipInfo[];
    paramBlockCreateCommitRef: RefObject<ParamBlockCreateHandoff | null>;
    paramBlockCreateReleaseRafRef: RefObject<number | null>;
    paramBlockDragActivityRef: RefObject<ParamBlockDragActivity>;
    paramBlockDragCommitRef: RefObject<ParamBlockDragCommit | null>;
    paramBlockDragSnapshotRef: RefObject<ParamBlockDragSnapshot | null>;
    paramBlockEpochRef: MutableRefObject<ParamBlockEpoch>;
    paramBlockGestureSerialRef: RefObject<number>;
    paramBlockHitSlopPx: number;
    paramBlockInteractionCurveRef: RefObject<ParamViewSegment | null>;
    paramBlockResizeRef: RefObject<ParamBlockResizePreview | null>;
    paramBlockSourceClipsRef: RefObject<readonly ClipSourceGeometry[]>;
    /** 迟声明值：thunk 保持与原闭包相同的渲染绑定（见文件头）。 */
    paramBlockSpec: () => PianoRollParamBlockSpec | null;
    paramBlockSpecColors: ParamBlockSpecColors;
    paramBlockStateRef: RefObject<ParamBlockState>;
    paramBlockToolActive: boolean;
    paramBlockValueCacheRef: RefObject<
        Map<string, { readonly value: number; readonly startSec: number; readonly endSec: number }>
    >;
    paramBlockViewRef: RefObject<ParamBlockView | null>;
    paramBlockVisualTransactionRef: RefObject<ParamBlockVisualTransaction | null>;
    paramBlocksWithValues: ParamBlock[];
    paramViewRef: RefObject<ParamViewSegment | null>;
    persistBlockTransition: (
        left: ParamBlock,
        right: ParamBlock,
        widthSec: number,
    ) => Promise<void>;
    persistParamBlockEdits: (state: ParamBlockState) => void;
    persistPitchTransitionCurve: (
        left: ParamBlock,
        right: ParamBlock,
        widthSec: number,
        options?: { readonly restoreOriginal?: boolean },
    ) => Promise<void>;
    projectScaleAtSec: (sec: number) => ScaleLike | undefined;
    publishParamBlockVisualTransaction: (
        kind: ParamBlockVisualTransactionKind,
        spec: PianoRollParamBlockSpec,
    ) => void;
    publishParamValuePreview: (next: ParamValuePreviewPayload | null) => void;
    pxPerSecRef: RefObject<number>;
    requestWaveformRepaint: () => void;
    resetLiveEditPreview: (pv: ParamViewSegment, opts?: { keepWrittenRange?: boolean }) => void;
    rootTrackId: string | null;
    s: SessionState;
    selectedParamBlockIdSet: Set<string>;
    selectedParamBlockIds: string[];
    selectionFrameBlocks: {
        startFrame: number;
        endFrameExclusive: number;
        userBlockId?: string;
        id: string;
    }[];
    selectionRef: RefObject<ParamSelection | null>;
    setParamBlockContextMenu: Dispatch<SetStateAction<{ x: number; y: number } | null>>;
    setParamBlockSelection: (next: ParamSelection | null) => void;
    setParamBlockState: (
        next: ParamBlockState | ((prev: ParamBlockState) => ParamBlockState),
    ) => void;
    splitParamBlockAtSecRef: RefObject<
        ReturnType<typeof useParamBlockEditOps>["splitParamBlockAtSec"] | null
    >;
    store: ReturnType<typeof useAppStore>;
    suppressBlockDoubleClickUntilRef: RefObject<number>;
    tf: (key: string) => string;
    valueToY: (param: ParamName, v: number, h: number) => number;
    yToValue: (param: ParamName, y: number, h: number) => number;
}

export function useParamBlockPointerDown(deps: ParamBlockPointerDownDeps) {
    const {
        applyDenseToLiveEdit,
        applyParamBlockEditRef,
        beginBlockDrag,
        beginParamBlockMorphRef,
        blockPersistence,
        bounds,
        bumpParamBlockStructure,
        bumpRefreshToken,
        clearStaleBlockCentersAfterParamEdit,
        dispatch,
        editParam,
        effectiveProjectScale,
        ensureLiveEditBase,
        getAuthorityWatermark,
        hostRef,
        invalidate,
        invalidateParamBlockSpec,
        kernelDataRef,
        liveEditActiveRef,
        mergedKeybindings,
        onParamCommitSucceeded,
        paramAuthoritySnapshot,
        paramBlockActiveGestureTokenRef,
        paramBlockAnchorRef,
        paramBlockClickCandidateRef,
        paramBlockClips,
        paramBlockCreateCommitRef,
        paramBlockCreateReleaseRafRef,
        paramBlockDragActivityRef,
        paramBlockDragCommitRef,
        paramBlockDragSnapshotRef,
        paramBlockEpochRef,
        paramBlockGestureSerialRef,
        paramBlockHitSlopPx,
        paramBlockInteractionCurveRef,
        paramBlockResizeRef,
        paramBlockSourceClipsRef,
        paramBlockSpec: getParamBlockSpec,
        paramBlockSpecColors,
        paramBlockStateRef,
        paramBlockToolActive,
        paramBlockValueCacheRef,
        paramBlockViewRef,
        paramBlockVisualTransactionRef,
        paramBlocksWithValues,
        paramViewRef,
        persistBlockTransition,
        persistParamBlockEdits,
        persistPitchTransitionCurve,
        projectScaleAtSec,
        publishParamBlockVisualTransaction,
        publishParamValuePreview,
        pxPerSecRef,
        requestWaveformRepaint,
        resetLiveEditPreview,
        rootTrackId,
        s,
        selectedParamBlockIdSet,
        selectedParamBlockIds,
        selectionFrameBlocks,
        selectionRef,
        setParamBlockContextMenu,
        setParamBlockSelection,
        setParamBlockState,
        splitParamBlockAtSecRef,
        store,
        suppressBlockDoubleClickUntilRef,
        tf,
        valueToY,
        yToValue,
    } = deps;
    const onParamBlockPointerDown = useCallback(
        (hit: {
            sec: number;
            localY: number;
            clientX: number;
            clientY: number;
            contextMenu: boolean;
            add: boolean;
            toggle: boolean;
            multiSelect: boolean;
            rangeSelect: boolean;
            pointerFrame?: (clientX: number) => number;
            clampSelectionFrame?: (frame: number) => number;
            edgeScroll?: EdgeScrollDriver;
            pointerType: string;
            nativeEvent: globalThis.PointerEvent;
            pointerId: number;
            captureTarget: HTMLCanvasElement;
            setActivePointerGestureEnd: (endGesture: () => void) => void;
            clearActivePointerGestureEnd: (endGesture?: () => void) => void;
            pointerValue: (clientY: number) => number;
            secAtClientX: (clientX: number) => number;
            altKey?: boolean;
            shiftKey?: boolean;
            ctrlKey?: boolean;
            metaKey?: boolean;
        }): import("../gestures/pointerDeps").ParamBlockPointerDownResult => {
            const paramBlockSpec = getParamBlockSpec();
            if (!paramBlockToolActive) return { handled: false };
            // 新手势优先：上一笔等待回读的视觉事务不能盖住本次按下。
            paramBlockVisualTransactionRef.current = null;
            /*
             * 块层未就绪 = 此刻做不了任何块操作。返回 `handled: false`，让指针
             * 落进参数块选择模式的空白分支（按设置移动播放头）—— 用户看到的是"点了一下、
             * 播放头动了"，而不是一条要读三秒的提示。
             */
            if (!blockPersistence.ready || !paramViewRef.current) return { handled: false };
            // 【手势时刻的活值】依赖数组刻意只挑低频标量（见下方 eslint-disable）；
            // tempoMap / tracks / 多选 / 播放头 / 整包 timelineSnap 这些"按下那一刻"
            // 必须最新的输入从 store 现读，不用渲染闭包里的旧值。
            const sLive = store.getState().session;
            const blockModifierActive = (
                action:
                    | "modifier.paramBlockSplitAtClick"
                    | "modifier.paramBlockCreate"
                    | "modifier.paramBlockCreateFlat",
            ): boolean => {
                const binding = firstBinding(mergedKeybindings[action]);
                return (
                    binding !== undefined &&
                    !isNoneBinding(binding) &&
                    isModifierActive(binding, {
                        ctrlKey: hit.ctrlKey === true,
                        shiftKey: hit.shiftKey === true,
                        altKey: hit.altKey === true,
                        metaKey: hit.metaKey === true,
                    })
                );
            };
            const splitAtClick = blockModifierActive("modifier.paramBlockSplitAtClick");
            const createBlock = blockModifierActive("modifier.paramBlockCreate");
            const createFlat = blockModifierActive("modifier.paramBlockCreateFlat");
            if (hit.contextMenu) {
                const layout = paramBlockViewRef.current;
                if (!layout) return { handled: true, seekOnClick: false };
                paramBlockClickCandidateRef.current = null;
                setParamBlockContextMenu(null);
                const fp = layout.framePeriodMs;
                const framedHits = sortParamBlocksByTime(
                    hostRef.current?.getParamBlockHitRects() ?? [],
                );
                const rightHitRect = hitTestParamBlocksAtPoint({
                    blocks: framedHits,
                    sec: hit.sec,
                    localY: hit.localY,
                    slopPx:
                        hit.pointerType === "mouse"
                            ? Math.min(1, paramBlockHitSlopPx)
                            : paramBlockHitSlopPx,
                });
                const axisForRight = hostRef.current?.getAxis();
                const rightEdgeHit =
                    axisForRight === undefined
                        ? null
                        : hitTestParamBlockEdges({
                              blocks: framedHits,
                              clientX: hit.clientX - hit.captureTarget.getBoundingClientRect().left,
                              localY: hit.localY,
                              secToX: (sec) =>
                                  sec * axisForRight.pxPerSec - axisForRight.scrollLeftPx,
                              hitPx: 8,
                          });
                const rightTransition =
                    axisForRight === undefined
                        ? null
                        : hitTestParamBlockTransitionHandles({
                              blocks: framedHits,
                              clientX: hit.clientX - hit.captureTarget.getBoundingClientRect().left,
                              localY: hit.localY,
                              secToX: (sec) =>
                                  sec * axisForRight.pxPerSec - axisForRight.scrollLeftPx,
                              outsetPx: PARAM_BLOCK_TRANSITION_HANDLE_OUTSET_X_PX,
                              outsetYPx: PARAM_BLOCK_TRANSITION_HANDLE_OUTSET_Y_PX,
                          });
                const rightBlockId =
                    rightHitRect?.id ?? rightEdgeHit?.block.id ?? rightTransition?.leftId ?? null;
                const rightBlock =
                    rightBlockId === null
                        ? null
                        : (paramBlocksWithValues.find((block) => block.id === rightBlockId) ??
                          null);
                if (rightBlock !== null) {
                    const logicalId = logicalBlockId(rightBlock);
                    const frame = toFrame(hit.sec, fp);
                    if (!selectedParamBlockIdSet.has(logicalId)) {
                        setParamBlockSelection(
                            normalizeSelection(
                                paramBlockLogicalFrameRanges(selectionFrameBlocks, rightBlock.id),
                            ),
                        );
                    }
                    paramBlockAnchorRef.current = { blockId: logicalId, frame };
                    const rawSelection = selectionRef.current;
                    const expanded =
                        rawSelection === null
                            ? []
                            : expandParamBlockSelection(layout.blocks, rawSelection);
                    const morphSelection =
                        expanded.length > 0 ? normalizeSelection(expanded) : rawSelection;
                    if (morphSelection !== rawSelection) setParamBlockSelection(morphSelection);
                    beginParamBlockMorphRef.current({
                        selection: morphSelection ?? [],
                        nativeEvent: hit.nativeEvent,
                        clientX: hit.clientX,
                        clientY: hit.clientY,
                        pointerId: hit.pointerId,
                        captureTarget: hit.captureTarget,
                        onContextMenu: (x, y) => setParamBlockContextMenu({ x, y }),
                        commitAmplitude: async (segments, authority) => {
                            /*
                             * One backend transaction for both the transformed
                             * curve and the cleared pitch centers. Splitting this
                             * into upload + checkpoint=false used to create a
                             * second write that could land after undo.
                             */
                            const state = clearParamBlockValues(paramBlockStateRef.current, [
                                ...selectedParamBlockIdSet,
                            ]);
                            if (state !== paramBlockStateRef.current) {
                                setParamBlockState(state);
                            }
                            await blockPersistence.commit(
                                state,
                                true,
                                segments.map((segment) => ({ ...segment, param: editParam })),
                                authority,
                                "amplitude",
                            );
                        },
                    });
                    return { handled: true, seekOnClick: false };
                }
                const originalSelection = selectionRef.current;
                const anchorFrame = toFrame(hit.sec, fp);
                let dragging = false;
                let lastX = hit.clientX;
                const setRegion = (region: ParamSelection | null) => {
                    const expanded =
                        region === null ? null : expandParamBlockSelection(layout.blocks, region);
                    const next = expanded !== null && expanded.length > 0 ? expanded : region;
                    setParamBlockSelection(next);
                };
                const seekFollowingPointer = (clientX: number) => {
                    if (!sLive.paramEditorSeekPlayheadEnabled) return;
                    const sec = hit.secAtClientX(clientX);
                    dispatch(setPlayheadSec(sec));
                    void dispatch(seekPlayhead(sec));
                };
                const update = (clientX: number, seek: boolean) => {
                    lastX = clientX;
                    if (!dragging && Math.abs(clientX - hit.clientX) < 3) return;
                    dragging = true;
                    const pointerFrame = toFrame(hit.secAtClientX(clientX), fp);
                    setRegion(
                        selectionForRangeDrag({
                            base: originalSelection,
                            anchorFrame,
                            pointerFrame,
                            mode: "add",
                        }),
                    );
                    if (seek) seekFollowingPointer(clientX);
                };
                startPointerGesture({
                    pointerId: hit.pointerId,
                    captureTarget: hit.captureTarget,
                    onMove: (event) => {
                        if ((event.buttons & 2) !== 2) return;
                        hit.edgeScroll?.track(event.clientX, event.clientY, () => {
                            update(lastX, true);
                        });
                        update(event.clientX, true);
                    },
                    onEnd: (reason, event) => {
                        hit.edgeScroll?.stop();
                        armRightDragContextMenuGuard();
                        if (reason !== "up") {
                            setParamBlockSelection(originalSelection);
                            return;
                        }
                        if (event && dragging) update(event.clientX, true);
                        if (dragging) {
                            paramBlockAnchorRef.current = resolveBlockAnchor({
                                blocks: layout.blocks,
                                anchor: paramBlockAnchorRef.current,
                                selection: selectionRef.current,
                                playheadFrame: anchorFrame,
                            });
                            if (event) seekFollowingPointer(event.clientX);
                            return;
                        }
                        setParamBlockContextMenu({
                            x: event?.clientX ?? hit.clientX,
                            y: event?.clientY ?? hit.clientY,
                        });
                        publishParamValuePreview(null);
                    },
                    registerEnd: hit.setActivePointerGestureEnd,
                    clearEnd: hit.clearActivePointerGestureEnd,
                });
                return { handled: true, seekOnClick: false };
            }
            const framedHits = sortParamBlocksByTime(
                hostRef.current?.getParamBlockHitRects() ?? [],
            );
            const edgeCandidateIds = new Set(
                paramBlockEdgeCandidates(paramBlocksWithValues).map((block) => block.id),
            );
            const noSnapKeyHeld = (event: {
                ctrlKey: boolean;
                shiftKey: boolean;
                altKey: boolean;
                metaKey?: boolean;
            }): boolean => {
                const noSnapKb = firstBinding(mergedKeybindings["modifier.clipNoSnap"]);
                return (
                    noSnapKb !== undefined &&
                    !isNoneBinding(noSnapKb) &&
                    isModifierActive(noSnapKb, event)
                );
            };
            const hitRect = hitTestParamBlocksAtPoint({
                blocks: framedHits,
                sec: hit.sec,
                localY: hit.localY,
                // 触控笔 / 触摸的指针更容易漂 2~3px；鼠标保持精确命中，避免点空白误选。
                slopPx:
                    hit.pointerType === "mouse"
                        ? Math.min(1, paramBlockHitSlopPx)
                        : paramBlockHitSlopPx,
            });
            /*
             * 手柄优先于块体：它画在右边界外侧，已经离开块矩形。若先做块体
             * 命中，手柄区域会被当成空白，后面的手柄手势永远进不去。
             * 手柄可见时即可拖，不要求块已经选中。
             */
            const axisForHandle = hostRef.current?.getAxis();
            const touchedHandle =
                axisForHandle === undefined
                    ? null
                    : hitTestParamBlockTransitionHandles({
                          blocks: framedHits,
                          clientX: hit.clientX - hit.captureTarget.getBoundingClientRect().left,
                          localY: hit.localY,
                          secToX: (sec) =>
                              sec * axisForHandle.pxPerSec - axisForHandle.scrollLeftPx,
                          outsetPx: PARAM_BLOCK_TRANSITION_HANDLE_OUTSET_X_PX,
                          outsetYPx: PARAM_BLOCK_TRANSITION_HANDLE_OUTSET_Y_PX,
                      });
            const handleEdgeHit =
                axisForHandle === undefined
                    ? null
                    : hitTestParamBlockEdges({
                          blocks: framedHits.filter((rect) => edgeCandidateIds.has(rect.id)),
                          clientX: hit.clientX - hit.captureTarget.getBoundingClientRect().left,
                          localY: hit.localY,
                          secToX: (sec) =>
                              sec * axisForHandle.pxPerSec - axisForHandle.scrollLeftPx,
                          hitPx: 8,
                      });
            /*
             * 手柄圆点与左侧块的右边界共线，横向命中区必然覆盖那条伸缩热区。
             * 因此不能因为“命中了左块右边界”就放弃手柄；只有指针落在**另一块**
             * （通常是右邻居）的左边界附近，才应优先让边缘伸缩接管。
             */
            const handleStealsEdge =
                handleEdgeHit !== null &&
                touchedHandle !== null &&
                handleEdgeHit.block.id !== touchedHandle.leftId;
            /*
             * 手柄在右边界正上方；当它离右块的左边界很近时，用户真正想抓的
             * 可能是左边界。边缘（左/右边界）在这些位置优先：手柄只在
             * 不落在任何边缘热区内时才接管。
             */
            /*
             * Alt + 左键点击块内 = 在点击位置分割。它必须优先于边缘伸缩、
             * 过渡手柄与普通块拖动；拖动越过 3px 死区后由 beginBlockDrag
             * 自动取消“点击”回调，回到普通块拖动。
             */
            const splitBlock =
                hitRect !== null
                    ? (paramBlocksWithValues.find((block) => block.id === hitRect.id) ?? null)
                    : handleEdgeHit !== null
                      ? (paramBlocksWithValues.find(
                            (block) => block.id === handleEdgeHit.block.id,
                        ) ?? null)
                      : null;
            if (splitAtClick && !createFlat && splitBlock !== null) {
                const logicalId = logicalBlockId(splitBlock);
                const splitFrame = toFrame(hit.sec, paramBlockStateRef.current.framePeriodMs);
                const splitOriginalSelection = selectionRef.current;
                const splitOriginalAnchor = paramBlockAnchorRef.current;
                if (!selectedParamBlockIdSet.has(logicalId)) {
                    setParamBlockSelection(
                        normalizeSelection(
                            paramBlockLogicalFrameRanges(selectionFrameBlocks, splitBlock.id),
                        ),
                    );
                }
                paramBlockAnchorRef.current = { blockId: logicalId, frame: splitFrame };
                paramBlockClickCandidateRef.current = null;
                setParamBlockContextMenu(null);
                const dragSelection = paramBlockIdsInSelection(
                    selectionFrameBlocks,
                    selectionRef.current,
                );
                const splitDragStarted = beginBlockDrag({
                    anchorBlockId: splitBlock.id,
                    clientX: hit.clientX,
                    clientY: hit.clientY,
                    contextMenu: false,
                    pointerId: hit.pointerId,
                    captureTarget: hit.captureTarget,
                    setActivePointerGestureEnd: hit.setActivePointerGestureEnd,
                    clearActivePointerGestureEnd: hit.clearActivePointerGestureEnd,
                    pointerValue: hit.pointerValue,
                    edgeScroll: hit.edgeScroll,
                    selection: dragSelection,
                    anchorValue:
                        framedHits.find((block) => block.id === splitBlock.id)?.averageValue ??
                        null,
                    centerValues: new Map(
                        framedHits.flatMap((block) =>
                            block.averageValue == null
                                ? []
                                : [[block.id, block.averageValue] as const],
                        ),
                    ),
                    shiftKey: hit.shiftKey,
                    altKey: hit.altKey,
                    ctrlKey: hit.ctrlKey,
                    metaKey: hit.metaKey,
                    onClickWithoutDrag: (event) => {
                        const modifierEvent = {
                            ctrlKey: event?.ctrlKey ?? hit.ctrlKey === true,
                            shiftKey: event?.shiftKey ?? hit.shiftKey === true,
                            altKey: event?.altKey ?? hit.altKey === true,
                            metaKey: event?.metaKey ?? hit.metaKey === true,
                        };
                        const snapshot = resolveParamBlockModifierSnapshot({
                            event: modifierEvent,
                            keybindings: mergedKeybindings,
                        });
                        // 分割是“点击意图”：松开分割键后 pointerup 不再分割。
                        if (!snapshot.splitAtClick) return;
                        const ok = splitParamBlockAtSecRef.current?.({
                            rawSec: hit.sec,
                            targetBlockId: splitBlock.id,
                            snapToggleHeld: snapshot.snapToggle,
                            movePlayhead: false,
                            selectResult: true,
                            snapMode: "grid",
                        });
                        if (ok) {
                            suppressBlockDoubleClickUntilRef.current = performance.now() + 500;
                        } else {
                            setParamBlockSelection(splitOriginalSelection);
                            paramBlockAnchorRef.current = splitOriginalAnchor;
                        }
                    },
                });
                if (!splitDragStarted) return { handled: true, seekOnClick: false };
                return { handled: true, seekOnClick: false };
            }

            if (touchedHandle !== null && !handleStealsEdge && !hit.contextMenu) {
                const leftBlock = paramBlocksWithValues.find(
                    (block) => block.id === touchedHandle.leftId,
                );
                const rightBlock = paramBlocksWithValues.find(
                    (block) => block.id === touchedHandle.rightId,
                );
                if (leftBlock !== undefined && rightBlock !== undefined) {
                    const transitionPress = resolveBlockPressPlan({
                        blocks: selectionFrameBlocks,
                        selection: selectionRef.current,
                        anchor: paramBlockAnchorRef.current,
                        targetBlockId: leftBlock.id,
                        targetFrame: toFrame(hit.sec, paramBlockStateRef.current.framePeriodMs),
                        mode: "replace",
                    });
                    if (transitionPress.downSelection !== selectionRef.current) {
                        setParamBlockSelection(transitionPress.downSelection);
                    }
                    if (transitionPress.downAnchor !== null) {
                        paramBlockAnchorRef.current = transitionPress.downAnchor;
                    }
                    hit.captureTarget.setPointerCapture?.(hit.pointerId);
                    const startX = hit.clientX;
                    const pointerStartSec = hit.secAtClientX(hit.clientX);
                    const startWidth = Math.max(0, touchedHandle.widthSec);
                    let targetWidth = startWidth;
                    let activated = false;
                    let lastClientX = startX;
                    let lastTransitionEvent: globalThis.PointerEvent | null = null;
                    const transitionFramePeriodMs = paramViewRef.current?.framePeriodMs ?? 5;
                    /*
                     * 手柄拖动只改过渡曲线，不改两个块的高度。
                     * 手势开始时冻结两块代表值与行高，防止 live 主簇变化
                     * 让块跟随新重心上下漂移；松手后由正式派生值接替。
                     */
                    const lockedLeftCenter = leftBlock.averageValue;
                    const lockedRightCenter = rightBlock.averageValue;
                    const lockedHeightPx =
                        hostRef.current
                            ?.getParamBlockHitRects()
                            .find((rect) => rect.id === leftBlock.id)?.heightPx ?? null;
                    const transitionBoundaryFrame = Math.round(
                        (rightBlock.startSec * 1000) / transitionFramePeriodMs,
                    );
                    const transitionStartBase = (() => {
                        const pv = paramViewRef.current;
                        if (pv === null) return null;
                        ensureLiveEditBase(pv);
                        // 过渡以相接点为对称中心：冻结两侧最大宽度内的原曲线。
                        const leftMaxFrames = Math.max(
                            1,
                            Math.ceil(
                                ((leftBlock.endSec - leftBlock.startSec) * 1000) /
                                    transitionFramePeriodMs,
                            ),
                        );
                        const rightMaxFrames = Math.max(
                            1,
                            Math.ceil(
                                ((rightBlock.endSec - rightBlock.startSec) * 1000) /
                                    transitionFramePeriodMs,
                            ),
                        );
                        const readStart = Math.max(0, transitionBoundaryFrame - leftMaxFrames);
                        const readEnd = Math.min(
                            Math.round((rightBlock.endSec * 1000) / transitionFramePeriodMs) - 1,
                            transitionBoundaryFrame + rightMaxFrames,
                        );
                        return {
                            pv,
                            base: readPvRange(pv, readStart, readEnd),
                            readStart,
                        };
                    })();
                    const applyTransitionPreview = (widthSec: number) => {
                        const frozen = transitionStartBase;
                        const pv = paramViewRef.current;
                        if (frozen === null || pv === null) return;
                        const source = frozen.pv;
                        const widthFrames = Math.max(
                            1,
                            Math.round((widthSec * 1000) / transitionFramePeriodMs),
                        );
                        const segments = buildParamBlockTransitionPreview({
                            boundaryFrame: transitionBoundaryFrame,
                            widthFrames,
                            targetValue: rightBlock.averageValue ?? leftBlock.averageValue ?? 60,
                            leftStartFrame: Math.max(
                                0,
                                Math.floor((leftBlock.startSec * 1000) / transitionFramePeriodMs),
                            ),
                            rightEndFrame:
                                Math.round((rightBlock.endSec * 1000) / transitionFramePeriodMs) -
                                1,
                            leftValue: leftBlock.averageValue ?? 60,
                            rightValue: rightBlock.averageValue ?? 60,
                            paramView: {
                                startFrame: frozen.readStart,
                                stride: source.stride,
                                edit: frozen.base,
                            },
                        });
                        for (const segment of segments) {
                            applyDenseToLiveEdit(
                                pv,
                                segment.startFrame,
                                segment.values,
                                pv.startFrame,
                                segment.startFrame + segment.values.length - 1,
                                "draw",
                            );
                        }
                        requestWaveformRepaint();
                    };
                    const transitionGesture = startPointerGesture({
                        pointerId: hit.pointerId,
                        captureTarget: hit.captureTarget,
                        onMove: (event) => {
                            if ((event.buttons & 1) !== 1) {
                                transitionGesture.end();
                                return;
                            }
                            const dx = event.clientX - startX;
                            lastClientX = event.clientX;
                            if (!activated) {
                                if (Math.abs(dx) < 3) return;
                                activated = true;
                            }
                            lastTransitionEvent = event;
                            const applyTransitionAt = (clientX: number) => {
                                const pointerNowSec = hit.secAtClientX(clientX);
                                targetWidth = Math.max(
                                    0,
                                    Math.min(
                                        (rightBlock.endSec - rightBlock.startSec) / 2,
                                        startWidth + (pointerStartSec - pointerNowSec),
                                    ),
                                );
                                const widthSpec =
                                    paramBlockSpec ?? kernelDataRef.current.paramBlocks ?? null;
                                if (widthSpec !== null) {
                                    kernelDataRef.current.paramBlocks = {
                                        ...widthSpec,
                                        blocks: widthSpec.blocks.map((block) =>
                                            block.id === touchedHandle.leftId ||
                                            block.id === touchedHandle.rightId
                                                ? {
                                                      ...block,
                                                      displayCenterValue:
                                                          block.id === touchedHandle.leftId
                                                              ? lockedLeftCenter
                                                              : lockedRightCenter,
                                                      displayHeightPx: lockedHeightPx,
                                                      centerPolicy: "locked",
                                                  }
                                                : block,
                                        ),
                                    };
                                }
                                applyTransitionPreview(targetWidth);
                                /*
                                 * 每次先写冻结块高 / 中心，再把新手柄宽度叠到同一份
                                 * 规格上；从 ref 重读会在 React 重绘的间隙拿到旧手柄，
                                 * 拉动时就会在两个宽度之间闪。
                                 */
                                const liveSpec =
                                    kernelDataRef.current.paramBlocks ?? widthSpec ?? null;
                                if (liveSpec !== null) {
                                    const nextSpec = {
                                        ...liveSpec,
                                        blocks: liveSpec.blocks.map((block) =>
                                            block.id === touchedHandle.leftId
                                                ? {
                                                      ...block,
                                                      transitionHandle: {
                                                          ...touchedHandle,
                                                          widthSec: targetWidth,
                                                      },
                                                  }
                                                : block,
                                        ),
                                    };
                                    kernelDataRef.current.paramBlocks = nextSpec;
                                    publishParamBlockVisualTransaction("transition", nextSpec);
                                }
                                invalidate();
                            };
                            hit.edgeScroll?.track(event.clientX, event.clientY, (clientX) => {
                                applyTransitionAt(clientX);
                            });
                            applyTransitionAt(event.clientX);
                        },
                        onEnd: (reason, event) => {
                            hit.edgeScroll?.stop();
                            if (reason === "up" && !activated) {
                                const dx = lastClientX - startX;
                                if (Math.abs(dx) >= 3) {
                                    activated = true;
                                    const releaseEvent = event ?? lastTransitionEvent;
                                    const pointerNowSec =
                                        releaseEvent === null
                                            ? pointerStartSec
                                            : hit.secAtClientX(releaseEvent.clientX);
                                    targetWidth = Math.max(
                                        0,
                                        Math.min(
                                            (rightBlock.endSec - rightBlock.startSec) / 2,
                                            startWidth + (pointerStartSec - pointerNowSec),
                                        ),
                                    );
                                }
                            }
                            if (reason === "up" && activated) {
                                const finalSpec = kernelDataRef.current.paramBlocks ?? null;
                                if (finalSpec !== null) {
                                    publishParamBlockVisualTransaction("transition", finalSpec);
                                    // 过渡几何不变：不在此刻宣布"要写曲线"就会被立刻释放。
                                    stampParamBlockCurveIntent(
                                        paramBlockVisualTransactionRef.current,
                                        editParam === "pitch" && targetWidth > 1e-6,
                                    );
                                }
                                paramBlockDragSnapshotRef.current = null;
                                invalidateParamBlockSpec();
                                const transitionCommit =
                                    editParam === "pitch"
                                        ? targetWidth <= 1e-6
                                            ? persistPitchTransitionCurve(
                                                  leftBlock,
                                                  rightBlock,
                                                  0,
                                                  { restoreOriginal: true },
                                              )
                                            : persistPitchTransitionCurve(
                                                  leftBlock,
                                                  rightBlock,
                                                  targetWidth,
                                              )
                                        : persistBlockTransition(
                                              leftBlock,
                                              rightBlock,
                                              targetWidth,
                                          );
                                void transitionCommit.catch((error) => {
                                    frontendLog(
                                        "error",
                                        "[pianoRoll] transition commit failed",
                                        error,
                                    );
                                    reportParamBlockWriteFailure({
                                        error,
                                        gesture: "transition",
                                        rootTrackId,
                                    });
                                    const pvNow = paramViewRef.current;
                                    if (pvNow !== null) resetLiveEditPreview(pvNow);
                                    bumpRefreshToken();
                                    invalidate();
                                });
                            } else {
                                const pvNow = paramViewRef.current;
                                if (pvNow !== null) resetLiveEditPreview(pvNow);
                            }
                            invalidate();
                            clearParamBlockSnapHighlight();
                        },
                        registerEnd: hit.setActivePointerGestureEnd,
                        clearEnd: hit.clearActivePointerGestureEnd,
                    });
                    return { handled: true, seekOnClick: false };
                }
            }
            /*
             * 宿主首帧尚未产出块几何时（工具刚切换 / 数据刚到），不能用空矩形
             * 集合当成“点在空白”。改为按时间就近命中，保证第一次点击就能选中，
             * 而不是要点两次。
             */
            const fallbackBlock =
                hitRect === null && framedHits.length === 0
                    ? nearestParamBlockByTime(
                          paramBlocksWithValues.map((block) => ({
                              id: block.id,
                              startSec: block.startSec,
                              endSec: block.endSec,
                          })),
                          hit.sec,
                          paramBlockHitSlopPx / Math.max(1, pxPerSecRef.current),
                      )
                    : null;
            const hitId = hitRect?.id ?? fallbackBlock?.id ?? null;
            if (hitId === null) {
                /*
                 * Alt + 左键在空白处拖动 = 快速新建块。普通左键 / Ctrl+左键
                 * 属于选区手势，不能与创建抢占。
                 */
                if (paramBlockToolActive && (createBlock || createFlat) && !hit.contextMenu) {
                    let createShape: ParamBlockCreateShape = createFlat ? "flat" : "normal";
                    const createStartSec = hit.sec;
                    const createStartClientX = hit.clientX;
                    const createStartClientY = hit.clientY;
                    const createStartValue = hit.pointerValue(createStartClientY);
                    const snapCreateResult = (sec: number, toggle: boolean) =>
                        resolveParamBlockTimeSnapResult({
                            rawSec: sec,
                            settings: sLive.timelineSnap,
                            grid: s.project.gridSize,
                            bpm: s.bpm,
                            beatsPerBar: Math.max(1, Math.round(sLive.beats || 4)),
                            tempoMap: sLive.tempoMap,
                            pxPerSec: hostRef.current?.getAxis()?.pxPerSec ?? pxPerSecRef.current,
                            clips: paramBlockClips,
                            tracks: sLive.tracks,
                            selectedClipIds: sLive.multiSelectedClipIds,
                            playheadSec: sLive.playheadSec,
                            originSec: createStartSec,
                            toggleModifierActive: toggle,
                        });
                    const snapCreateAt = (sec: number, toggle: boolean): number => {
                        const result = snapCreateResult(sec, toggle);
                        publishParamBlockSnapHighlight(result);
                        return result.sec;
                    };
                    const noSnapKb = firstBinding(mergedKeybindings["modifier.clipNoSnap"]);
                    const createNoSnap = (event: {
                        shiftKey: boolean;
                        altKey: boolean;
                        ctrlKey: boolean;
                        metaKey: boolean;
                    }) =>
                        noSnapKb !== undefined &&
                        !isNoneBinding(noSnapKb) &&
                        isModifierActive(noSnapKb, event);
                    const createSnapToggle = createNoSnap({
                        shiftKey: hit.shiftKey === true,
                        altKey: hit.altKey === true,
                        ctrlKey: hit.ctrlKey === true,
                        metaKey: hit.metaKey === true,
                    });
                    const createEffectiveSnap = sLive.timelineSnap.enabled !== createSnapToggle;
                    let createSpan = resolveParamBlockCreateSpan({
                        framePeriodMs: paramBlockStateRef.current.framePeriodMs,
                        anchorSec: createStartSec,
                        pointerSec: createStartSec,
                        snapToGrid: (sec) => snapCreateAt(sec, false),
                        snapEnabled: createEffectiveSnap,
                        minBlockSec: paramBlockStateRef.current.framePeriodMs / 1000,
                    });
                    let createCommitted = false;
                    let createActivated = false;
                    let lastCreateEvent: globalThis.PointerEvent | null = null;
                    let preserveCreatePreview = false;
                    const createId = newParamBlockId();
                    const createToken = ++paramBlockGestureSerialRef.current;
                    const previousCreateHandoff = paramBlockCreateCommitRef.current;
                    const previousCreatePreview = paramBlockResizeRef.current;
                    const previousInteractionCurve = paramBlockInteractionCurveRef.current;
                    if (paramBlockCreateReleaseRafRef.current !== null) {
                        cancelAnimationFrame(paramBlockCreateReleaseRafRef.current);
                        paramBlockCreateReleaseRafRef.current = null;
                    }
                    paramBlockCreateCommitRef.current = null;
                    paramBlockDragActivityRef.current.pointerGestureToken = createToken;
                    // The new gesture takes over the previous visible curve.
                    paramBlockActiveGestureTokenRef.current = null;
                    paramBlockDragSnapshotRef.current = null;
                    paramBlockDragCommitRef.current = null;
                    const ownsCreatePreview = () =>
                        paramBlockResizeRef.current?.createdBlockId === createId;
                    let createValue = createStartValue;
                    const resolveCreateBlockValue = (value: number): number =>
                        s.paramBlockFollowPitch && editParam === "pitch"
                            ? getDrawPreviewValue({
                                  editParam: "pitch",
                                  rawValue: value,
                                  effectiveSnap: true,
                                  pitchSnapUnit:
                                      s.pitchSnapUnit === "midi_note"
                                          ? "semitone"
                                          : s.pitchSnapUnit,
                                  projectScale:
                                      s.pitchSnapUnit === "scale"
                                          ? (projectScaleAtSec(createSpan.startSec) ??
                                            effectiveProjectScale)
                                          : undefined,
                                  pitchSnapToleranceCents: s.pitchSnapToleranceCents,
                              })
                            : value;
                    const createLayoutBasis = paramBlockViewRef.current;
                    const createBaseSpec = paramBlockSpec ?? kernelDataRef.current.paramBlocks;
                    const createCurveBase = captureParamBlockCreateCurve(
                        paramViewRef.current,
                        kernelDataRef.current.paramEditorFrame?.view?.key ===
                            paramViewRef.current?.key
                            ? (kernelDataRef.current.paramEditorFrame?.view ??
                                  paramBlockInteractionCurveRef.current)
                            : paramBlockInteractionCurveRef.current,
                    );
                    const createBaseBlocks =
                        createLayoutBasis && rootTrackId
                            ? resolveParamBlockPanelValues({
                                  blocks: blocksFromViewForPanel(rootTrackId, createLayoutBasis),
                                  param: editParam,
                                  paramView: createCurveBase,
                                  fallbackValue: 0,
                                  previousValues: paramBlockValueCacheRef.current,
                                  allowFallback: false,
                              }).map((block) => ({ ...block, selected: false, grouped: false }))
                            : (createBaseSpec?.blocks ?? []);
                    const createStableValues = new Map(
                        createBaseBlocks
                            .filter(
                                (block) =>
                                    block.averageValue != null &&
                                    Number.isFinite(block.averageValue),
                            )
                            .map((block) => [
                                block.id,
                                {
                                    startSec: block.startSec,
                                    endSec: block.endSec,
                                    value: block.averageValue!,
                                },
                            ]),
                    );
                    for (const block of hostRef.current?.getParamBlockHitRects() ?? []) {
                        createStableValues.set(block.id, {
                            startSec: block.startSec,
                            endSec: block.endSec,
                            value: block.averageValue,
                        });
                    }
                    const createAuthorityCurveRevision = paramAuthoritySnapshot.curveRevision;
                    const createAuthorityRequestSeqAtCommit =
                        getAuthorityWatermark().issuedRequestSeq;
                    const updateCreatePreview = (event: {
                        clientX: number;
                        clientY: number;
                        ctrlKey: boolean;
                        shiftKey: boolean;
                        altKey: boolean;
                        metaKey: boolean;
                    }) => {
                        const modifierSnapshot = resolveParamBlockModifierSnapshot({
                            event,
                            keybindings: mergedKeybindings,
                        });
                        createShape = resolveParamBlockCreateShape({
                            previous: createShape,
                            snapshot: modifierSnapshot,
                        });
                        const flatten = createShape === "flat";
                        const noSnap = createNoSnap(event);
                        const axis = hostRef.current?.getAxis();
                        if (axis === undefined) return;
                        const canvasRect = hit.captureTarget.getBoundingClientRect();
                        const pointerSec = viewportPxToSec(axis, event.clientX - canvasRect.left);
                        createSpan = resolveParamBlockCreateSpan({
                            framePeriodMs: paramBlockStateRef.current.framePeriodMs,
                            anchorSec: createStartSec,
                            pointerSec,
                            snapToGrid: (sec) => snapCreateAt(sec, false),
                            snapEnabled: sLive.timelineSnap.enabled !== noSnap,
                            minBlockSec: paramBlockStateRef.current.framePeriodMs / 1000,
                        });
                        const axisValue = yToValue(
                            editParam,
                            event.clientY - canvasRect.top,
                            canvasRect.height,
                        );
                        createValue = resolveCreatedParamBlockValue({
                            pointerValue: editParam === "pitch" ? axisValue - 0.5 : axisValue,
                            param: editParam,
                            pitchSnapEnabled: s.pitchSnapEnabled,
                            pitchSnapUnit:
                                s.pitchSnapUnit === "midi_note" ? "semitone" : s.pitchSnapUnit,
                            pitchSnapToleranceCents: s.pitchSnapToleranceCents,
                            projectScale:
                                projectScaleAtSec(createSpan.startSec) ?? effectiveProjectScale,
                            toggleModifierActive: noSnap,
                        });
                        const createBlockValue = resolveCreateBlockValue(createValue);
                        paramBlockResizeRef.current = {
                            blockId: "__create__",
                            edge: "right",
                            pointerClientX: createStartClientX,
                            startSec: createSpan.startSec,
                            endSec: createSpan.endSec,
                            neighborStartSec: null,
                            neighborEndSec: null,
                            resizeCandidates: [],
                            baseBlockSpans: [],
                            createBaseBlocks,
                            createdBlockId: createId,
                            epoch: paramBlockEpochRef.current,
                            resizePlan: null,
                            targetSec: createSpan.endSec,
                            targetFrame: toFrame(
                                createSpan.endSec,
                                paramBlockStateRef.current.framePeriodMs,
                            ),
                            value: createBlockValue,
                        };
                        /*
                         * 新建块也要报读数：这一笔把块定在什么值上，与画笔落笔同义。
                         * 读数入口与拖块共用（同一个合帧 setState），不另写一份。
                         */
                        if (sLive.showParamValuePopup) {
                            publishParamValuePreview({
                                clientX: event.clientX,
                                clientY: event.clientY,
                                value: createBlockValue,
                            });
                        }
                        if (createBaseSpec !== null) {
                            const preview = projectParamBlockCreatePreviewFromBase({
                                framePeriodMs: paramBlockStateRef.current.framePeriodMs,
                                baseBlocks: createBaseBlocks,
                                startSec: createSpan.startSec,
                                endSec: createSpan.endSec,
                                createId,
                                value: createBlockValue,
                            });
                            const blocks: ParamBlockRenderBlock[] = preview.map((raw) => {
                                const block = raw as ParamBlockRenderBlock & {
                                    readonly grouped?: boolean;
                                    readonly transitionSec?: number;
                                };
                                const existing =
                                    paramBlocksWithValues.find((item) => item.id === block.id) ??
                                    paramBlocksWithValues.find(
                                        (item) => item.userBlockId === block.id,
                                    );
                                const created = block.id === createId;
                                return {
                                    id: block.id,
                                    userBlockId: block.userBlockId ?? existing?.userBlockId,
                                    startSec: block.startSec,
                                    endSec: block.endSec,
                                    averageValue:
                                        block.averageValue ??
                                        existing?.averageValue ??
                                        createBlockValue,
                                    logicalCenterValue: existing?.manualValue,
                                    frameCenterValue: created ? createBlockValue : undefined,
                                    displayCenterValue: created
                                        ? createBlockValue
                                        : (block.displayCenterValue ?? null),
                                    displayCenterSnapToSemitone: created
                                        ? false
                                        : existing?.manualValue == null,
                                    selected: created,
                                    grouped: block.grouped === true,
                                    transitionSec: block.transitionSec ?? existing?.transitionSec,
                                    centerPolicy: created ? "locked" : "live",
                                };
                            });
                            const previewSpec = buildParamBlockRenderSpec({
                                blocks,
                                param: editParam,
                                valueMin: bounds.min,
                                valueMax: bounds.max,
                                valueToY: (value, heightPx) => valueToY(editParam, value, heightPx),
                                colors: paramBlockSpecColors,
                                curveOwned: paramBlockViewRef.current !== null,
                            });
                            kernelDataRef.current.paramBlocks = previewSpec;
                            publishParamBlockVisualTransaction("create", previewSpec);
                        }
                        if (createCurveBase !== null) {
                            const fp = Math.max(1e-6, createCurveBase.framePeriodMs);
                            const stride = Math.max(1, createCurveBase.stride);
                            const startFrame = Math.max(
                                0,
                                (createLayoutBasis ? Math.round : Math.floor)(
                                    (createSpan.startSec * 1000) / fp,
                                ),
                            );
                            const endFrame = Math.max(
                                startFrame,
                                (createLayoutBasis ? Math.round : Math.ceil)(
                                    (createSpan.endSec * 1000) / fp,
                                ) - 1,
                            );
                            const source: number[] = [];
                            for (let frame = startFrame; frame <= endFrame; frame += 1) {
                                const index = Math.round(
                                    (frame - createCurveBase.startFrame) / stride,
                                );
                                const value = createCurveBase.edit[index];
                                source.push(
                                    value !== undefined && Number.isFinite(value) ? value : 0,
                                );
                            }
                            resetLiveEditPreview(createCurveBase);
                            const shiftedValues = shiftParamBlockCurveValuesToTarget({
                                values: source,
                                target: resolveCreateBlockValue(createValue),
                                param: editParam,
                                flatten,
                                curveOwned: paramBlockViewRef.current !== null,
                            });
                            applyDenseToLiveEdit(
                                createCurveBase,
                                startFrame,
                                shiftedValues,
                                createCurveBase.startFrame,
                                endFrame,
                                "draw",
                            );
                            paramBlockInteractionCurveRef.current = {
                                ...createCurveBase,
                                preview: {
                                    base: createCurveBase,
                                    patches: [{ startFrame, values: shiftedValues }],
                                    affectedRanges: [{ startFrame, frameCount: source.length }],
                                    blockValues: createStableValues,
                                },
                                edit: applyFullResSegmentsToParamView({
                                    paramView: createCurveBase,
                                    segments: [{ startFrame, values: shiftedValues }],
                                }).edit,
                            };
                            requestWaveformRepaint();
                        }
                        hostRef.current?.paintNow();
                        invalidate();
                    };
                    if (liveEditActiveRef) liveEditActiveRef.current = true;
                    startPointerGesture({
                        pointerId: hit.pointerId,
                        captureTarget: hit.captureTarget,
                        onMove: (event) => {
                            if ((event.buttons & 1) !== 1) return;
                            const dx = event.clientX - createStartClientX;
                            const dy = event.clientY - createStartClientY;
                            if (!createActivated) {
                                if (Math.abs(dx) < 4 && Math.abs(dy) < 4) return;
                                createActivated = true;
                            }
                            lastCreateEvent = event;
                            hit.edgeScroll?.track(
                                event.clientX,
                                event.clientY,
                                (clientX, clientY) => {
                                    const source = lastCreateEvent;
                                    if (source === null) return;
                                    /*
                                     * 直接复用同一份预览逻辑，只替换坐标；
                                     * 修饰键从最后一次真实事件快照读取。
                                     */
                                    updateCreatePreview({
                                        clientX,
                                        clientY: clientY ?? source.clientY,
                                        ctrlKey: source.ctrlKey,
                                        shiftKey: source.shiftKey,
                                        altKey: source.altKey,
                                        metaKey: source.metaKey,
                                    });
                                },
                            );
                            updateCreatePreview(event);
                        },
                        onEnd: (reason, event) => {
                            hit.edgeScroll?.stop();
                            if (sLive.showParamValuePopup) publishParamValuePreview(null);
                            const activity = paramBlockDragActivityRef.current;
                            if (activity.pointerGestureToken === createToken)
                                activity.pointerGestureToken = null;
                            if (reason === "up" && event !== null) {
                                const dx = event.clientX - createStartClientX;
                                const dy = event.clientY - createStartClientY;
                                if (!createActivated && Math.hypot(dx, dy) >= 4) {
                                    createActivated = true;
                                }
                                if (createActivated) updateCreatePreview(event);
                            }
                            if (reason === "up" && createActivated && !createCommitted) {
                                createCommitted = true;
                                const finalPreviewSpec = kernelDataRef.current.paramBlocks ?? null;
                                if (finalPreviewSpec !== null) {
                                    publishParamBlockVisualTransaction("create", finalPreviewSpec);
                                    // 盖上「权威水位 + 曲线意图」；否则释放判据只能退回几何相等。
                                    const createTx = paramBlockVisualTransactionRef.current;
                                    if (createTx !== null) {
                                        createTx.curveRevisionAtStart =
                                            createAuthorityCurveRevision;
                                        createTx.authorityRequestSeqAtCommit =
                                            createAuthorityRequestSeqAtCommit;
                                        stampParamBlockCurveIntent(
                                            createTx,
                                            (createCurveBase ?? paramViewRef.current) !== null,
                                        );
                                    }
                                }
                                const clip =
                                    clipAtParamBlockCreateSpan({
                                        clips: paramBlockSourceClipsRef.current,
                                        startSec: createSpan.startSec,
                                        endSec: createSpan.endSec,
                                    }) ?? undefined;
                                if (clip !== undefined || paramBlockViewRef.current !== null) {
                                    const created = createParamBlock({
                                        state: paramBlockStateRef.current,
                                        clip,
                                        clips: paramBlockSourceClipsRef.current,
                                        blockId: createId,
                                        startSec: createSpan.startSec,
                                        endSec: createSpan.endSec,
                                        value: resolveCreateBlockValue(createValue),
                                    });
                                    if (created.ok) {
                                        setParamBlockState(created.state);
                                        paramBlockVisualTransactionRef.current =
                                            adoptParamBlockVisualStructureAfterCreate(
                                                paramBlockVisualTransactionRef.current,
                                                created.state.editSet,
                                                createId,
                                                paramBlockResizeRef,
                                            );
                                    } else applyParamBlockEditRef.current?.(created);
                                    preserveCreatePreview = created.ok;
                                    /*
                                     * 显式标注成 ref 的元素类型：字面量推断会漏掉
                                     * `curveRevisionCommitted`（它只在提交成功后写入）。
                                     */
                                    const createHandoff: ParamBlockCreateHandoff | null = created.ok
                                        ? {
                                              blockId: createId,
                                              startedAt: performance.now(),
                                              curveRevisionAtStart: createAuthorityCurveRevision,
                                              authorityRequestSeqAtCommit:
                                                  createAuthorityRequestSeqAtCommit,
                                              requiresCurveAuthority: rootTrackId !== null,
                                              committed: rootTrackId === null,
                                              committedSegments: undefined as
                                                  | readonly {
                                                        startFrame: number;
                                                        values: readonly number[];
                                                    }[]
                                                  | undefined,
                                          }
                                        : null;
                                    if (createHandoff !== null) {
                                        paramBlockCreateCommitRef.current = createHandoff;
                                    }
                                    if (created.ok && rootTrackId !== null) {
                                        const curveBase = createCurveBase ?? paramViewRef.current;
                                        /**
                                         * 本槽算出的逐帧补丁（成功后抄进 handoff / 事务）。
                                         * prepare 在冲突重基时会被再调一次，所以要 mutable。
                                         */
                                        let preparedCreateSegments:
                                            | readonly {
                                                  readonly startFrame: number;
                                                  readonly values: readonly number[];
                                              }[]
                                            | undefined;
                                        const prepareCreate = createParamBlockWritePlan({
                                            state: created.state,
                                            rootTrackId,
                                            editParam,
                                            curveBase,
                                            layoutBasis: createLayoutBasis,
                                            span: createSpan,
                                            value: resolveCreateBlockValue(createValue),
                                            shape: createShape,
                                            onSegments: (segments) => {
                                                preparedCreateSegments = segments;
                                            },
                                        });
                                        void enqueueParamBlockCreateCommit({
                                            activity: paramBlockDragActivityRef,
                                            liveActive: liveEditActiveRef,
                                            run: () =>
                                                blockPersistence.commitPlan({
                                                    kind: "create",
                                                    rootTrackId,
                                                    prepare: prepareCreate,
                                                }),
                                            onSettled: () => {
                                                blockPersistence.flushReadback();
                                                bumpRefreshToken();
                                                bumpParamBlockStructure();
                                                invalidate();
                                            },
                                        })
                                            .then((result) => {
                                                if (createHandoff === null) return;
                                                const createTxNow =
                                                    paramBlockVisualTransactionRef.current;
                                                if (preparedCreateSegments !== undefined) {
                                                    createHandoff.committedSegments =
                                                        preparedCreateSegments;
                                                    if (createTxNow !== null) {
                                                        createTxNow.committedSegments =
                                                            preparedCreateSegments;
                                                    }
                                                }
                                                /*
                                                 * 回包里的新曲线代次是释放判据的唯一证据；
                                                 * 没有它（纯布局提交 / 曲线上传路径）就退回
                                                 * 「几何已到位」。
                                                 */
                                                const committedCurveRevision =
                                                    result?.curveRevision;
                                                createHandoff.curveRevisionCommitted =
                                                    committedCurveRevision;
                                                if (createTxNow !== null) {
                                                    createTxNow.curveRevisionCommitted =
                                                        committedCurveRevision;
                                                }
                                                createHandoff.authorityRequestSeqAtCommit =
                                                    getAuthorityWatermark().issuedRequestSeq;
                                                createHandoff.committed = true;
                                                /*
                                                 * 只有**没有曲线片段**的提交才允许按几何释放。
                                                 * 无条件置 false 会让新建块也按几何释放 ——
                                                 * 那就是「先回弹」。
                                                 */
                                                createHandoff.requiresCurveAuthority =
                                                    preparedCreateSegments !== undefined &&
                                                    createLayoutBasis !== null;
                                                onParamCommitSucceeded();
                                            })
                                            .catch((error) => {
                                                frontendLog(
                                                    "error",
                                                    "[pianoRoll] create block commit failed",
                                                    error,
                                                );
                                                reportParamBlockWriteFailure(error);
                                                if (createHandoff !== null) {
                                                    createHandoff.committed = true;
                                                    createHandoff.requiresCurveAuthority = false;
                                                }
                                                if (ownsCreatePreview()) {
                                                    paramBlockCreateCommitRef.current = null;
                                                    paramBlockResizeRef.current = null;
                                                    paramBlockVisualTransactionRef.current = null;
                                                    paramBlockInteractionCurveRef.current = null;
                                                    const pvNow = paramViewRef.current;
                                                    if (pvNow !== null) resetLiveEditPreview(pvNow);
                                                }
                                            });
                                    }
                                    {
                                        const finalFramePeriod =
                                            paramBlockStateRef.current.framePeriodMs;
                                        const finalStart = toFrame(
                                            createSpan.startSec,
                                            finalFramePeriod,
                                        );
                                        const finalEnd = Math.max(
                                            finalStart + 1,
                                            toFrame(createSpan.endSec, finalFramePeriod),
                                        );
                                        setParamBlockSelection(
                                            selectionFromFrames(finalStart, finalEnd - finalStart),
                                        );
                                    }
                                    if (!created.ok || rootTrackId === null) {
                                        if (!created.ok) {
                                            const pvNow = paramViewRef.current;
                                            if (pvNow !== null) resetLiveEditPreview(pvNow);
                                        }
                                        liveEditActiveRef.current =
                                            activity.pendingCommits > 0 ||
                                            activity.pointerGestureToken !== null;
                                    }
                                } else {
                                    const pvNow = paramViewRef.current;
                                    if (pvNow !== null) resetLiveEditPreview(pvNow);
                                    if (liveEditActiveRef)
                                        liveEditActiveRef.current =
                                            activity.pendingCommits > 0 ||
                                            activity.pointerGestureToken !== null;
                                }
                            } else {
                                const pvNow = paramViewRef.current;
                                if (pvNow !== null) resetLiveEditPreview(pvNow);
                                if (liveEditActiveRef)
                                    liveEditActiveRef.current =
                                        activity.pendingCommits > 0 ||
                                        activity.pointerGestureToken !== null;
                            }
                            if (!preserveCreatePreview) {
                                paramBlockVisualTransactionRef.current = null;
                                paramBlockCreateCommitRef.current = previousCreateHandoff;
                                paramBlockResizeRef.current = previousCreatePreview;
                                paramBlockInteractionCurveRef.current = previousInteractionCurve;
                                const pvNow = paramViewRef.current;
                                if (pvNow) resetLiveEditPreview(pvNow);
                                blockPersistence.flushReadback();
                            }
                            bumpParamBlockStructure();
                            invalidate();
                            clearParamBlockSnapHighlight();
                        },
                        registerEnd: hit.setActivePointerGestureEnd,
                        clearEnd: hit.clearActivePointerGestureEnd,
                    });
                    return { handled: true, seekOnClick: false };
                }
                const framePeriodMs = paramBlockStateRef.current.framePeriodMs;
                const anchorFrame = toFrame(hit.sec, framePeriodMs);
                const startClientX = hit.clientX;
                const originalSelection = selectionRef.current;
                const baseSelection = hit.multiSelect ? originalSelection : null;
                const mode = hit.multiSelect ? "add" : "replace";
                let moved = false;
                let lastX = startClientX;
                const seekFollowingPointer = (clientX: number) => {
                    if (!sLive.paramEditorSeekPlayheadEnabled) return;
                    const sec = hit.secAtClientX(clientX);
                    dispatch(setPlayheadSec(sec));
                    void dispatch(seekPlayhead(sec));
                };
                const update = (clientX: number, seek: boolean) => {
                    lastX = clientX;
                    if (!moved && Math.abs(clientX - startClientX) < 3) return;
                    moved = true;
                    const pointerFrame = toFrame(hit.secAtClientX(clientX), framePeriodMs);
                    const raw = selectionForRangeDrag({
                        base: baseSelection,
                        anchorFrame,
                        pointerFrame,
                        mode,
                    });
                    const expanded =
                        raw === null
                            ? null
                            : expandParamBlockSelection(
                                  paramBlockViewRef.current?.blocks ?? [],
                                  raw,
                              );
                    setParamBlockSelection(
                        expanded !== null && expanded.length > 0 ? expanded : raw,
                    );
                    if (seek) seekFollowingPointer(clientX);
                };
                startPointerGesture({
                    pointerId: hit.pointerId,
                    captureTarget: hit.captureTarget,
                    onMove: (event) => {
                        if ((event.buttons & 1) !== 1) return;
                        hit.edgeScroll?.track(event.clientX, event.clientY, () => {
                            update(lastX, true);
                        });
                        update(event.clientX, true);
                    },
                    onEnd: (reason, event) => {
                        hit.edgeScroll?.stop();
                        if (reason !== "up") {
                            setParamBlockSelection(originalSelection);
                            return;
                        }
                        if (event && moved) update(event.clientX, true);
                        if (!moved) {
                            if (hit.multiSelect) {
                                setParamBlockSelection(
                                    removeRangeAtFrame(originalSelection, anchorFrame),
                                );
                            } else {
                                setParamBlockSelection(null);
                            }
                            paramBlockAnchorRef.current = null;
                        } else {
                            if (event) seekFollowingPointer(event.clientX);
                            const startBlock = paramBlockViewRef.current?.blocks.find(
                                (block) =>
                                    anchorFrame >= block.startFrame &&
                                    anchorFrame < block.endFrameExclusive,
                            );
                            paramBlockAnchorRef.current =
                                startBlock !== undefined
                                    ? {
                                          blockId: startBlock.userBlockId ?? startBlock.id,
                                          frame: anchorFrame,
                                      }
                                    : resolveBlockAnchor({
                                          blocks: paramBlockViewRef.current?.blocks ?? [],
                                          anchor: null,
                                          selection: selectionRef.current,
                                          playheadFrame: anchorFrame,
                                      });
                        }
                        setParamBlockContextMenu(null);
                    },
                    registerEnd: hit.setActivePointerGestureEnd,
                    clearEnd: hit.clearActivePointerGestureEnd,
                });
                return { handled: true, seekOnClick: true };
            }
            const fullBlock = paramBlocksWithValues.find((block) => block.id === hitId);
            if (fullBlock === undefined) return { handled: false };
            /* 命中优先级：手柄已在上方入口处理；这里只剩边缘缩放 > 块体。 */
            const axis = hostRef.current?.getAxis();
            const edgeHit =
                axis === undefined
                    ? null
                    : hitTestParamBlockEdges({
                          blocks: framedHits.filter(
                              (rect) => rect.id === fullBlock.id && edgeCandidateIds.has(rect.id),
                          ),
                          clientX: hit.clientX - hit.captureTarget.getBoundingClientRect().left,
                          localY: hit.localY,
                          secToX: (sec) => sec * axis.pxPerSec - axis.scrollLeftPx,
                          hitPx: 8,
                      });
            if (edgeHit !== null) {
                const resizeEdge = edgeHit.edge;
                const resizePress = resolveBlockPressPlan({
                    blocks: selectionFrameBlocks,
                    selection: selectionRef.current,
                    anchor: paramBlockAnchorRef.current,
                    targetBlockId: fullBlock.id,
                    targetFrame: toFrame(hit.sec, paramBlockStateRef.current.framePeriodMs),
                    mode: "replace",
                });
                if (resizePress.downSelection !== selectionRef.current) {
                    setParamBlockSelection(resizePress.downSelection);
                }
                if (resizePress.downAnchor !== null) {
                    paramBlockAnchorRef.current = resizePress.downAnchor;
                }
                const resizeSelectedIds = new Set(resizePress.dragIds);
                const framePeriodMs =
                    paramBlockViewRef.current?.framePeriodMs ??
                    paramBlockStateRef.current.framePeriodMs;
                const baseBlockSpans = paramBlocksWithValues.map((block) => ({
                    id: block.id,
                    startSec: block.startSec,
                    endSec: block.endSec,
                    selected: resizeSelectedIds.has(logicalBlockId(block)),
                }));
                const valueForBlock = (
                    blockId: string,
                    startSec: number,
                    endSec: number,
                ): number | null => {
                    const exact = paramBlocksWithValues.find((block) => block.id === blockId);
                    if (exact?.averageValue != null) return exact.averageValue;
                    const cached = paramBlockValueCacheRef.current.get(blockId);
                    if (
                        cached !== undefined &&
                        Math.abs(cached.startSec - startSec) <= 1e-6 &&
                        Math.abs(cached.endSec - endSec) <= 1e-6 &&
                        Number.isFinite(cached.value)
                    ) {
                        return cached.value;
                    }
                    const overlapping = paramBlocksWithValues.find(
                        (block) => block.startSec < endSec && block.endSec > startSec,
                    );
                    return overlapping?.averageValue ?? null;
                };
                const previewSpecBlocks = (
                    plan: ParamBlockGesturePlan,
                ): ParamBlockRenderBlock[] => {
                    const fp = plan.viewAfter.framePeriodMs;
                    return plan.viewAfter.blocks.map((block) => {
                        const startSec = (block.startFrame * fp) / 1000;
                        const endSec = (block.endFrameExclusive * fp) / 1000;
                        const existing =
                            paramBlocksWithValues.find((item) => item.id === block.id) ??
                            paramBlocksWithValues.find(
                                (item) => item.userBlockId === block.userBlockId,
                            );
                        return {
                            id: block.id,
                            userBlockId: block.userBlockId,
                            startSec,
                            endSec,
                            averageValue:
                                existing?.averageValue ?? valueForBlock(block.id, startSec, endSec),
                            logicalCenterValue: existing?.manualValue,
                            displayCenterValue:
                                block.id === gestureRef.blockId
                                    ? (gestureRef.displayCenterValue ?? null)
                                    : null,
                            displayCenterSnapToSemitone:
                                block.id === gestureRef.blockId
                                    ? false
                                    : existing?.manualValue == null,
                            displayHeightPx:
                                block.id === gestureRef.blockId
                                    ? (gestureRef.displayHeightPx ?? null)
                                    : null,
                            selected:
                                block.id === gestureRef.blockId ||
                                (existing !== undefined &&
                                    resizeSelectedIds.has(logicalBlockId(existing)) &&
                                    block.id !== gestureRef.blockId),
                            grouped: block.kind === "grouped",
                            transitionSec: existing?.transitionSec,
                            centerPolicy: block.id === gestureRef.blockId ? "locked" : "live",
                        };
                    });
                };
                const initialTargetFrame =
                    resizeEdge === "left"
                        ? toFrame(fullBlock.startSec, framePeriodMs)
                        : toFrame(fullBlock.endSec, framePeriodMs);
                const gestureRef = {
                    blockId: fullBlock.id,
                    edge: resizeEdge,
                    epoch: paramBlockEpochRef.current,
                    pointerClientX: hit.clientX,
                    pointerStartSec: hit.secAtClientX(hit.clientX),
                    startSec: fullBlock.startSec,
                    endSec: fullBlock.endSec,
                    neighborStartSec: null,
                    neighborEndSec: null,
                    resizeCandidates: [],
                    baseBlockSpans,
                    framePeriodMsBasis: framePeriodMs,
                    displayCenterValue: fullBlock.averageValue,
                    displayHeightPx:
                        hostRef.current
                            ?.getParamBlockHitRects()
                            .find((rect) => rect.id === fullBlock.id)?.heightPx ?? null,
                    targetSec: resizeEdge === "left" ? fullBlock.startSec : fullBlock.endSec,
                    targetFrame: initialTargetFrame,
                    resizePlan: null as ParamBlockGesturePlan | null,
                };
                const runResizePlan = (targetFrame: number) =>
                    planParamBlockGesture({
                        clips: paramBlockSourceClipsRef.current,
                        edits: paramBlockStateRef.current.editSet,
                        framePeriodMs,
                        gesture: {
                            kind: "resize",
                            blockId: gestureRef.blockId,
                            edge: gestureRef.edge,
                            targetFrame,
                        },
                    });
                let activateResize = false;
                let lastResizeEvent: globalThis.PointerEvent | null = null;
                // 预览重算 rAF 合帧：planParamBlockGesture + 渲染规格是 O(数据量)，
                // 逐事件重算在长工程上明显卡顿；首个越死区的 move 仍立即执行以保证起步手感。
                let resizePendingImmediate = true;
                const resizeReplay = createRafCoalescedReplay(() => {
                    const source = lastResizeEvent;
                    // PointerEvent 结构上满足 applyResizeAt 的入参形状，直接传。
                    if (source !== null) applyResizeAt(source);
                });
                const { schedule: scheduleResize, flush: flushResize } = resizeReplay;
                const applyResizeAt = (event: {
                    clientX: number;
                    ctrlKey: boolean;
                    shiftKey: boolean;
                    altKey: boolean;
                    metaKey: boolean;
                }) => {
                    /*
                     * 用“当前指针内容坐标 - 按下时内容坐标”的位移，而不是
                     * dx / pxPerSec：滚动或缩放后 pxPerSec 与 scrollLeft 都
                     * 会变，纯像素差会让目标边缘漂移。
                     */
                    const pointerNowSec = hit.secAtClientX(event.clientX);
                    const targetSec =
                        (gestureRef.edge === "left" ? gestureRef.startSec : gestureRef.endSec) +
                        (pointerNowSec - gestureRef.pointerStartSec);
                    const snappedTarget = resolveParamBlockResizeTarget({
                        edge: gestureRef.edge,
                        startSec: gestureRef.startSec,
                        endSec: gestureRef.endSec,
                        rawTargetSec: targetSec,
                        unclampedTargetSec: targetSec,
                        snapToGrid: (sec) => {
                            const result = resolveParamBlockTimeSnapResult({
                                rawSec: sec,
                                settings: sLive.timelineSnap,
                                grid: s.project.gridSize,
                                bpm: s.bpm,
                                beatsPerBar: Math.max(1, Math.round(sLive.beats || 4)),
                                tempoMap: sLive.tempoMap,
                                pxPerSec:
                                    hostRef.current?.getAxis()?.pxPerSec ?? pxPerSecRef.current,
                                clips: paramBlockClips,
                                tracks: sLive.tracks,
                                selectedClipIds: sLive.multiSelectedClipIds,
                                playheadSec: sLive.playheadSec,
                                originSec: gestureRef.startSec,
                                toggleModifierActive: noSnapKeyHeld(event),
                            });
                            publishParamBlockSnapHighlight(result);
                            return result.sec;
                        },
                        minBlockSec: framePeriodMs / 1000,
                    });
                    const targetFrame = toFrame(snappedTarget, framePeriodMs);
                    gestureRef.targetSec = snappedTarget;
                    gestureRef.targetFrame = targetFrame;
                    const result = runResizePlan(targetFrame);
                    if (!result.ok) return;
                    gestureRef.resizePlan = result.plan;
                    const previewSpec = buildParamBlockRenderSpec({
                        blocks: previewSpecBlocks(result.plan),
                        param: editParam,
                        valueMin: bounds.min,
                        valueMax: bounds.max,
                        valueToY: (value, heightPx) => valueToY(editParam, value, heightPx),
                        colors: paramBlockSpecColors,
                        curveOwned: paramBlockViewRef.current !== null,
                    });
                    kernelDataRef.current.paramBlocks = previewSpec;
                    publishParamBlockVisualTransaction("resize", previewSpec);
                    invalidate();
                };
                const resizeGesture = startPointerGesture({
                    pointerId: hit.pointerId,
                    captureTarget: hit.captureTarget,
                    onMove: (event) => {
                        if ((event.buttons & 1) !== 1) {
                            resizeGesture.end();
                            return;
                        }
                        const dx = event.clientX - gestureRef.pointerClientX;
                        if (!activateResize) {
                            if (Math.abs(dx) < 3 && event.pointerType === "mouse") {
                                return;
                            }
                            activateResize = true;
                        }
                        lastResizeEvent = event;
                        hit.edgeScroll?.track(event.clientX, event.clientY, (clientX) => {
                            const source = lastResizeEvent;
                            if (source === null) return;
                            // 边缘滚动的回放已经用当前事件画过一次；刷新它挂起的
                            // 合帧状态，免得提交时再拿旧的 lastResizeEvent 重放。
                            resizeReplay.cancel();
                            applyResizeAt({
                                clientX,
                                ctrlKey: source.ctrlKey,
                                shiftKey: source.shiftKey,
                                altKey: source.altKey,
                                metaKey: source.metaKey,
                            });
                        });
                        if (resizePendingImmediate) {
                            resizePendingImmediate = false;
                            applyResizeAt(event);
                            return;
                        }
                        scheduleResize();
                    },
                    onEnd: (reason) => {
                        // 提交读 gestureRef.resizePlan：挂起的预览帧先同步冲刷，
                        // 漏冲刷会把最后一段位移丢掉。取消路径不提交，丢弃挂起帧。
                        if (reason === "up" && activateResize) {
                            flushResize();
                        } else {
                            resizeReplay.cancel();
                        }
                        const plan = gestureRef.resizePlan;
                        if (reason === "up" && activateResize && plan !== null) {
                            publishParamBlockVisualTransaction(
                                "resize",
                                buildParamBlockRenderSpec({
                                    blocks: previewSpecBlocks(plan),
                                    param: editParam,
                                    valueMin: bounds.min,
                                    valueMax: bounds.max,
                                    valueToY: (value, heightPx) =>
                                        valueToY(editParam, value, heightPx),
                                    colors: paramBlockSpecColors,
                                    curveOwned: paramBlockViewRef.current !== null,
                                }),
                            );
                            const state = paramBlockStateRef.current;
                            const next: ParamBlockState = { ...state, editSet: plan.edits };
                            setParamBlockState(next);
                            paramBlockVisualTransactionRef.current =
                                adoptParamBlockVisualStructureAfterEdits(
                                    paramBlockVisualTransactionRef.current,
                                    next.editSet,
                                );
                            persistParamBlockEdits(next);
                            if (plan.removedIds.includes(gestureRef.blockId)) {
                                paramBlockAnchorRef.current = null;
                            }
                            const remainingIds = new Set(
                                plan.viewAfter.blocks.map((block) => logicalBlockId(block)),
                            );
                            if ([...resizeSelectedIds].some((id) => !remainingIds.has(id))) {
                                const ranges = plan.viewAfter.blocks
                                    .filter((block) => resizeSelectedIds.has(logicalBlockId(block)))
                                    .flatMap((block) =>
                                        logicalFrameRangesFromView(plan.viewAfter.blocks, block.id),
                                    );
                                setParamBlockSelection(normalizeSelection(ranges));
                            }
                            for (const warning of plan.warnings) {
                                reportParamBlockDiagnostic({
                                    code: warning,
                                    gesture: "resize",
                                    rootTrackId,
                                    blockId: gestureRef.blockId,
                                    frame: gestureRef.targetFrame,
                                    edge: gestureRef.edge,
                                });
                            }
                        }
                        hit.edgeScroll?.stop();
                        paramBlockResizeRef.current = null;
                        bumpParamBlockStructure();
                        invalidate();
                        clearParamBlockSnapHighlight();
                    },
                    registerEnd: hit.setActivePointerGestureEnd,
                    clearEnd: hit.clearActivePointerGestureEnd,
                });
                return { handled: true, seekOnClick: false };
            }
            /*
             * 按下计划：无修饰键按下已选块时保留整个选区，只有 pointerup
             * 且没有拖动时才把选区收敛成目标块。这样多选拖动不会在
             * pointerdown 阶段被 resolveBlockClickSelection 压成单选。
             */
            const framePeriodMsForClick =
                paramBlockViewRef.current?.framePeriodMs ??
                paramBlockStateRef.current.framePeriodMs;
            const targetFrame = toFrame(hit.sec, framePeriodMsForClick);
            const mode: BlockClickMode = hit.rangeSelect
                ? "range"
                : hit.multiSelect
                  ? "toggle"
                  : "replace";
            const press = resolveBlockPressPlan({
                blocks: selectionFrameBlocks,
                selection: selectionRef.current,
                anchor: paramBlockAnchorRef.current,
                targetBlockId: fullBlock.id,
                targetFrame,
                mode,
            });
            if (press.downSelection !== selectionRef.current) {
                setParamBlockSelection(press.downSelection);
            }
            if (press.downAnchor !== null) paramBlockAnchorRef.current = press.downAnchor;
            setParamBlockContextMenu(null);
            bumpParamBlockStructure();
            if (!hit.contextMenu) {
                paramBlockClickCandidateRef.current = {
                    blockId: fullBlock.id,
                    at: performance.now(),
                };
            }
            if (!press.startsDrag) {
                /*
                 * Ctrl 移除在按下时已经生效，不需要再启动拖动；Shift 在空选区上
                 * 点击则只等待 pointerup 应用范围选择。这里用一个轻量点击手势
                 * 保证“延迟到松手”的语义，同时不产生任何持久化写入。
                 */
                if (press.clickSelection === null) return { handled: true, seekOnClick: false };
                let clickGesture: ReturnType<typeof startPointerGesture> | null = null;
                let handedOff = false;
                const startX = hit.clientX;
                const startY = hit.clientY;
                clickGesture = startPointerGesture({
                    pointerId: hit.pointerId,
                    captureTarget: hit.captureTarget,
                    onMove: (event) => {
                        if (handedOff) return;
                        if (Math.hypot(event.clientX - startX, event.clientY - startY) < 3) return;
                        handedOff = true;
                        clickGesture?.end("cancel");
                        void beginBlockDrag({
                            anchorBlockId: fullBlock.id,
                            clientX: event.clientX,
                            clientY: event.clientY,
                            contextMenu: hit.contextMenu,
                            pointerId: hit.pointerId,
                            captureTarget: hit.captureTarget,
                            setActivePointerGestureEnd: hit.setActivePointerGestureEnd,
                            clearActivePointerGestureEnd: hit.clearActivePointerGestureEnd,
                            pointerValue: hit.pointerValue,
                            edgeScroll: hit.edgeScroll,
                            selection: press.dragIds.length > 0 ? press.dragIds : [fullBlock.id],
                            anchorValue:
                                framedHits.find((block) => block.id === hitId)?.averageValue ??
                                null,
                            centerValues: new Map(
                                framedHits.flatMap((block) =>
                                    block.averageValue == null
                                        ? []
                                        : [[block.id, block.averageValue] as const],
                                ),
                            ),
                            shiftKey: hit.shiftKey,
                            altKey: hit.altKey,
                            ctrlKey: hit.ctrlKey,
                            metaKey: hit.metaKey,
                        });
                    },
                    onEnd: (reason) => {
                        if (handedOff) return;
                        if (reason === "up") setParamBlockSelection(press.clickSelection);
                    },
                    registerEnd: hit.setActivePointerGestureEnd,
                    clearEnd: hit.clearActivePointerGestureEnd,
                });
                return { handled: true, seekOnClick: false };
            }
            const dragStarted = beginBlockDrag({
                anchorBlockId: fullBlock.id,
                clientX: hit.clientX,
                clientY: hit.clientY,
                contextMenu: hit.contextMenu,
                pointerId: hit.pointerId,
                captureTarget: hit.captureTarget,
                setActivePointerGestureEnd: hit.setActivePointerGestureEnd,
                clearActivePointerGestureEnd: hit.clearActivePointerGestureEnd,
                pointerValue: hit.pointerValue,
                edgeScroll: hit.edgeScroll,
                selection: press.dragIds.length > 0 ? press.dragIds : [fullBlock.id],
                anchorValue: framedHits.find((block) => block.id === hitId)?.averageValue ?? null,
                centerValues: new Map(
                    framedHits.flatMap((block) =>
                        block.averageValue == null ? [] : [[block.id, block.averageValue] as const],
                    ),
                ),
                shiftKey: hit.shiftKey,
                altKey: hit.altKey,
                ctrlKey: hit.ctrlKey,
                metaKey: hit.metaKey,
                onClickWithoutDrag:
                    press.clickSelection === null
                        ? undefined
                        : () => setParamBlockSelection(press.clickSelection),
            });
            if (!dragStarted && press.clickSelection !== null) {
                setParamBlockSelection(press.clickSelection);
            }
            return { handled: true, seekOnClick: true };
        },
        // eslint-disable-next-line react-hooks/exhaustive-deps -- paramBlockSpec 作为事件期几何读取；加入依赖会让手势在预览帧重建。
        [
            editParam,
            beginBlockDrag,
            clearStaleBlockCentersAfterParamEdit,
            mergedKeybindings,
            selectedParamBlockIdSet,
            bumpParamBlockStructure,
            invalidate,
            paramBlockClips,
            paramBlockToolActive,
            blockPersistence.ready,
            paramBlocksWithValues,
            rootTrackId,
            pxPerSecRef,
            selectedParamBlockIds,
            selectionFrameBlocks,
            setParamBlockSelection,
            store,
            s.bpm,
            s.paramBlockFollowPitch,
            s.project.gridSize,
            s.project.timeSignatureDenominator,
            s.timelineSnap.enabled,
            blockPersistence,
            effectiveProjectScale,
            projectScaleAtSec,
            s.pitchSnapEnabled,
            s.pitchSnapToleranceCents,
            s.pitchSnapUnit,
            tf,
        ],
    );
    return onParamBlockPointerDown;
}
