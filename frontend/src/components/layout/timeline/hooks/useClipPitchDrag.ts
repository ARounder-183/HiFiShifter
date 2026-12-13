import { useCallback, useEffect, useRef, useState } from "react";
import { registerDragAbort } from "../../../../utils/gestureFocusGuard";
import type { AppDispatch } from "../../../../app/store";
import type { SessionState } from "../../../../features/session/sessionSlice";
import { bumpParamsEpoch } from "../../../../features/session/sessionSlice";
import { resolveRootTrackId } from "../../../../features/session/trackUtils";
import { webApi } from "../../../../services/webviewApi";
import type { ClipInfo } from "../../../../features/session/sessionTypes";
import type { Keybinding } from "../../../../features/keybindings/types";
import { isModifierActive } from "../../../../features/keybindings/keybindingsSlice";
import { advanceFineAxisDrag, type FineAxisDragState } from "../../../../utils/fineAxisDrag";
import { computePitchDragCents, shiftPitchFrames } from "../clipPitchDrag";
import { beginParamUndoGroup, endParamUndoGroup } from "../../pianoRoll/withParamUndoGroup";

/** 后端预览下发节流间隔（与淡化拖拽的远程同步节奏一致）。 */
const PITCH_DRAG_SEND_INTERVAL_MS = 120;

/** 帧窗口探测用的默认帧周期（backend 会在响应中回传实际值）。 */
const PITCH_DRAG_PROBE_FP_MS = 5;

export interface PitchDragTooltip {
    text: string;
    position: { x: number; y: number };
}

interface ClipPitchDragState {
    pointerId: number;
    clipId: string;
    rootTrackId: string;
    startFrame: number;
    frameCount: number;
    base: number[] | null;
    startClientY: number;
    fineState: FineAxisDragState | null;
    currentCents: number;
    sentCents: number;
    lastSentAt: number;
    sendTimer: number | null;
    sendChain: Promise<unknown>;
    /** 是否已派发 selectClipParamRange（拖拽发生 → 选区定在 Clip 首尾）。 */
    selectionApplied: boolean;
    /** 上次实时预览派发的音分（变化才派发，避免事件刷屏）。 */
    publishedCents: number | null;
}

/**
 * useClipPitchDrag - 音频块"按住修饰键垂直拖拽波形 = 调整 Clip 范围内音高"。
 *
 * 流程：
 * 1. pointerdown（音高修饰键激活）→ 校验根轨道具备音高编辑能力
 *    （composeEnabled 且 pitchAnalysisAlgo != none，与钢琴卷帘 shiftParam
 *    同一守卫），按默认帧周期 5ms 探测取帧窗口，异步拉取基准 pitch 帧；
 * 2. pointermove → advanceFineAxisDrag 累计垂直位移（微调修饰键激活时
 *    自动进入精细刻度），换算音分；节流下发 setParamFrames(checkpoint=false)
 *    做实时预览；同时更新悬浮 ToolTips（跟随指针，展示音分变化量）；
 * 3. pointerup → 等待在途预览完成后，以 checkpoint=true 提交最终偏移
 *    （单次撤销步，与钢琴卷帘形变拖拽的提交约定一致），并 bumpParamsEpoch
 *    通知参数编辑器重新取数。
 *
 * ToolTips 文案由调用方注入（i18n 模板 + formatPitchDragCents）。
 */
export function useClipPitchDrag(deps: {
    sessionRef: React.RefObject<SessionState>;
    dispatch: AppDispatch;
    /** 微调修饰键绑定（modifier.paramFineAdjust） */
    fineAdjustKb: Keybinding;
    /** ToolTips 文案构造：(cents) → 本地化文本 */
    formatDragTooltip: (cents: number) => string;
}) {
    const { sessionRef, dispatch, fineAdjustKb, formatDragTooltip } = deps;
    const [pitchDragTooltip, setPitchDragTooltip] = useState<PitchDragTooltip | null>(null);
    const dragRef = useRef<ClipPitchDragState | null>(null);
    /** 挂起中的 ToolTips rAF 取消器（手势收尾 / 卸载兜底）。 */
    const cancelTooltipRafRef = useRef<(() => void) | null>(null);

    useEffect(() => {
        return () => {
            cancelTooltipRafRef.current?.();
        };
    }, []);

    const startClipPitchDrag = useCallback(
        (e: React.PointerEvent, clipId: string) => {
            if (e.button !== 0 || dragRef.current) return;
            const session = sessionRef.current;
            const clip: ClipInfo | undefined = session.clips.find((c) => c.id === clipId);
            if (!clip) return;
            const rootTrackId = resolveRootTrackId(session.tracks, clip.trackId);
            const rootTrack = session.tracks.find((tr) => tr.id === rootTrackId);
            if (
                !rootTrackId ||
                !rootTrack?.composeEnabled ||
                rootTrack.pitchAnalysisAlgo === "none"
            ) {
                return;
            }

            const pointerId = e.pointerId;
            const startClientY = e.clientY;
            e.preventDefault();
            e.stopPropagation();
            (e.currentTarget as HTMLElement).setPointerCapture?.(pointerId);

            const startFrame = Math.max(
                0,
                Math.floor((clip.startSec * 1000) / PITCH_DRAG_PROBE_FP_MS),
            );
            const frameCount = Math.max(
                1,
                Math.ceil((clip.lengthSec * 1000) / PITCH_DRAG_PROBE_FP_MS),
            );

            const state: ClipPitchDragState = {
                pointerId,
                clipId,
                rootTrackId,
                startFrame,
                frameCount,
                base: null,
                startClientY,
                fineState: null,
                currentCents: 0,
                sentCents: 0,
                lastSentAt: 0,
                sendTimer: null,
                sendChain: Promise.resolve(),
                selectionApplied: false,
                publishedCents: null,
            };
            dragRef.current = state;

            let finalized = false;

            // 指针事件频率（125-1000Hz）远高于显示刷新率；ToolTips 状态提升在
            // TimelinePanel（数千行）里，逐事件 setState 会让整面板每帧多次重渲染。
            // 与 useClipDrag 的 scheduleMove / useEditDrag 的 ticking 同一口径：
            // 只保留最后一个事件，rAF 合并到每帧一次。
            let tooltipRaf = 0;
            let latestTooltipCents = 0;
            let latestTooltipX = 0;
            let latestTooltipY = 0;
            const scheduleTooltip = (cents: number, clientX: number, clientY: number) => {
                latestTooltipCents = cents;
                latestTooltipX = clientX;
                latestTooltipY = clientY;
                if (tooltipRaf !== 0) return;
                tooltipRaf = requestAnimationFrame(() => {
                    tooltipRaf = 0;
                    if (dragRef.current !== state) return;
                    setPitchDragTooltip({
                        text: formatDragTooltip(latestTooltipCents),
                        position: { x: latestTooltipX, y: latestTooltipY },
                    });
                });
            };
            const cancelTooltipRaf = () => {
                if (tooltipRaf !== 0) {
                    cancelAnimationFrame(tooltipRaf);
                    tooltipRaf = 0;
                }
            };
            cancelTooltipRafRef.current = cancelTooltipRaf;

            // ── undo group（惰性开启）────────────────────────────────
            // 预览写入（checkpoint:false）会**真实改动后端参数帧**；若最终
            // 提交才 checkpoint:true，压入的快照是"已预览后"的状态 → 撤销
            // 变成无操作（B2）。因此首次预览写入前必须开 undo group，让组
            // 快照 = 拖拽前状态；最终写入留在组内（checkpoint:false），
            // 收尾时关闭 —— 整个拖拽 = 单个撤销步，且零位移点击不开组、
            // 不产生死撤销步。
            // 【走共享的开合计数】拖拽期间还可能夹着别的命令（例如拖拽中途
            // 触发的参数块写入）。共享计数保证"内层不会把外层的组提前关掉"，
            // 也保证收组一定与开组配对。
            let undoGroupPromise: Promise<unknown> | null = null;
            const ensureUndoGroup = (): Promise<unknown> => {
                if (!undoGroupPromise) {
                    undoGroupPromise = beginParamUndoGroup("param_curve");
                }
                return undoGroupPromise;
            };

            const scheduleSend = () => {
                if (!state.base || state.currentCents === state.sentCents) return;
                if (state.sendTimer != null) return;
                const now = Date.now();
                const wait = Math.max(0, PITCH_DRAG_SEND_INTERVAL_MS - (now - state.lastSentAt));
                state.sendTimer = window.setTimeout(() => {
                    state.sendTimer = null;
                    if (!state.base) return;
                    const cents = state.currentCents;
                    state.sentCents = cents;
                    state.lastSentAt = Date.now();
                    const values = shiftPitchFrames(state.base, cents / 100);
                    state.sendChain = state.sendChain
                        .then(() => ensureUndoGroup())
                        .then(() =>
                            webApi.setParamFrames(
                                state.rootTrackId,
                                "pitch",
                                state.startFrame,
                                values,
                                false,
                                new Array<boolean>(values.length).fill(true),
                            ),
                        )
                        .then((result) => {
                            if (!result?.ok) throw new Error("pitch drag preview rejected");
                        })
                        .catch(() => {
                            /*
                             * 预览没落库时不能让 `sentCents` 继续冒充"已发送"：
                             * 收尾比较 `currentCents !== sentCents` 会因此跳过最终
                             * 写入，后端永久停在旧曲线。置 NaN 强制收尾重写。
                             */
                            state.sentCents = Number.NaN;
                        });
                }, wait);
            };

            const teardown = () => {
                cancelTooltipRaf();
                window.removeEventListener("pointermove", onMove, true);
                window.removeEventListener("pointerup", onUp, true);
                window.removeEventListener("pointercancel", onUp, true);
            };

            // 提交桥：把最终偏移回灌给参数编辑器（paramView 就地更新 + 清除
            // 实时覆盖层）。cents 为 0 时等价于"清除预览、回到基准"—— 用于
            // 基准帧获取失败等无后端写入的收尾路径。
            const publishCommit = (cents: number) => {
                window.dispatchEvent(
                    new CustomEvent("hifi:pitchDragCommit", {
                        detail: {
                            cents,
                            startFrame: state.startFrame,
                            frameCount: state.frameCount,
                        },
                    }),
                );
            };

            function onMove(ev: PointerEvent) {
                const st = dragRef.current;
                if (!st || ev.pointerId !== st.pointerId) return;
                ev.preventDefault();
                if (st.fineState == null) {
                    st.fineState = {
                        raw: st.startClientY,
                        adjusted: st.startClientY,
                        fineActive: false,
                    };
                }
                const adjustedY = advanceFineAxisDrag(
                    st.fineState,
                    ev.clientY,
                    isModifierActive(fineAdjustKb, ev),
                );
                const cents = computePitchDragCents(adjustedY - st.startClientY);
                st.currentCents = cents;
                scheduleTooltip(cents, ev.clientX, ev.clientY);
                // 拖拽发生：把参数编辑器选区定在 Clip 首尾（与时间轴右键手势同一
                // 操作），交互焦点（复制/剪切路由与活动表面）随之切到参数侧。
                if (!st.selectionApplied) {
                    st.selectionApplied = true;
                    window.dispatchEvent(
                        new CustomEvent("hifi:editOp", {
                            detail: { op: "selectClipParamRange", clipId: st.clipId },
                        }),
                    );
                }
                // 实时预览桥：把音分偏移推给参数编辑器，画布立即渲染拖拽
                // 结果（音分不变时跳过，避免事件刷屏）。
                if (st.publishedCents !== st.currentCents) {
                    st.publishedCents = st.currentCents;
                    window.dispatchEvent(
                        new CustomEvent("hifi:pitchDragPreview", {
                            detail: {
                                cents: st.currentCents,
                                startFrame: st.startFrame,
                                frameCount: st.frameCount,
                            },
                        }),
                    );
                }
                scheduleSend();
            }

            async function finish() {
                const st = dragRef.current;
                if (!st || finalized) return;
                finalized = true;
                dragRef.current = null;
                // 收尾第一步注销失焦守卫（幂等防双触发）。
                unregisterAbort();
                teardown();
                if (st.sendTimer != null) {
                    window.clearTimeout(st.sendTimer);
                    st.sendTimer = null;
                }
                setPitchDragTooltip(null);
                // 最终结果回灌参数编辑器（清除实时覆盖层并就地把最终偏移
                // 应用到 paramView，与随后的 epoch 重取数无缝衔接）。
                // 基准帧未就绪（获取失败）时以 0 偏移收尾：清除预览、回到
                // 基准，后端未被写入，保持一致。
                publishCommit(st.base ? st.currentCents : 0);
                // 基准帧未就绪：从未写入后端、也不可能开组，直接收尾。
                //
                // 【不能按 currentCents===0 早退】拖回原点（currentCents===0）
                // 时后端仍停在最后一个非零预览，且惰性 undo group 已在首次预览
                // 时打开——此时必须等待在途写入、写回最终值（含 0）并关闭组，
                // 否则 suppress_checkpoints 永久置位，后续撤销点全被吞掉。
                if (!st.base) return;
                try {
                    await st.sendChain;
                    // 最终提交留在 undo group 内（checkpoint:false）：
                    // 组快照（拖拽前）+ 全部预览写入 = 单个撤销步。
                    // 末次预览已等于最终值时无需重复写入；currentCents 为 0
                    // （拖回原点）时必须显式写回，否则音频与 UI 分叉。
                    if (st.currentCents !== st.sentCents) {
                        const finalValues = shiftPitchFrames(st.base, st.currentCents / 100);
                        const writeResult = await webApi.setParamFrames(
                            st.rootTrackId,
                            "pitch",
                            st.startFrame,
                            finalValues,
                            false,
                            new Array<boolean>(finalValues.length).fill(true),
                        );
                        if (!writeResult?.ok) throw new Error("pitch drag commit rejected");
                    }
                } catch {
                    // 后端写入失败时保留现状；epoch 仍需推进以让编辑器回读。
                } finally {
                    if (undoGroupPromise) {
                        try {
                            await undoGroupPromise;
                        } catch {
                            // ignore
                        }
                        try {
                            await endParamUndoGroup();
                        } catch {
                            // 收尾失败不影响下一次拖拽（组已尽力关闭）。
                        }
                    }
                }
                // 通知参数编辑器重新取数（与拉伸联动参数线同一刷新通道）。
                dispatch(bumpParamsEpoch());
            }

            function onUp(ev: PointerEvent) {
                const st = dragRef.current;
                if (!st || ev.pointerId !== st.pointerId || finalized) return;
                void finish();
            }

            // 失焦取消：切屏期间 pointerup/pointercancel 不送达本窗口，注册
            // 事件无关的 finish()，由 gestureFocusGuard 在窗口 blur 时统一收尾。
            const unregisterAbort = registerDragAbort(() => {
                void finish();
            });

            window.addEventListener("pointermove", onMove, true);
            window.addEventListener("pointerup", onUp, true);
            window.addEventListener("pointercancel", onUp, true);

            // 异步拉取基准帧；响应回传实际 frame_period_ms —— 与探测假设不符时
            // 以真实周期重建取帧窗口（仅多一次往返，罕见路径）。
            // 以闭包中的 state 判归属，避免快速点击/重开拖拽时的错配竞态。
            void (async () => {
                try {
                    let res = await webApi.getParamFrames(
                        rootTrackId,
                        "pitch",
                        startFrame,
                        frameCount,
                        1,
                    );
                    const realFpMs = Number(res?.frame_period_ms) || PITCH_DRAG_PROBE_FP_MS;
                    if (res?.ok && realFpMs !== PITCH_DRAG_PROBE_FP_MS) {
                        if (dragRef.current === state) {
                            state.startFrame = Math.max(
                                0,
                                Math.floor((clip.startSec * 1000) / realFpMs),
                            );
                            state.frameCount = Math.max(
                                1,
                                Math.ceil((clip.lengthSec * 1000) / realFpMs),
                            );
                            res = await webApi.getParamFrames(
                                rootTrackId,
                                "pitch",
                                state.startFrame,
                                state.frameCount,
                                1,
                            );
                        }
                    }
                    if (dragRef.current !== state) return;
                    if (!res?.ok) {
                        dragRef.current = null;
                        finalized = true;
                        unregisterAbort();
                        teardown();
                        setPitchDragTooltip(null);
                        // 清除已派发的实时预览（回到基准）。
                        publishCommit(0);
                        return;
                    }
                    state.base = (res.edit ?? []).map((v) => Number(v) || 0);
                    scheduleSend();
                } catch {
                    if (dragRef.current === state) {
                        dragRef.current = null;
                        // 与上方 !res.ok 分支对齐：一次性 abort 闭包必须注销，
                        // 否则残留在 gestureFocusGuard 的活动集合里（每次
                        // blur 空跑且无法释放）。
                        finalized = true;
                        unregisterAbort();
                        teardown();
                        setPitchDragTooltip(null);
                        // 清除已派发的实时预览（回到基准）。
                        publishCommit(0);
                    }
                }
            })();
        },
        [sessionRef, dispatch, fineAdjustKb, formatDragTooltip],
    );

    return { startClipPitchDrag, pitchDragTooltip };
}
