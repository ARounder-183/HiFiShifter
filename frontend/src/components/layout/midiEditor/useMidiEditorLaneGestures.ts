/**
 * 控制器**行栈**的手势层：一台状态机 + 一张穷尽的表。
 *
 * # 它管哪些手势
 *
 * | 行 | 手势 | 写什么 |
 * |---|---|---|
 * | 力度 | 拖动柱子 / Alt 斜坡 / 空白涂抹 | 音符表（`update_notes`） |
 * | 控制器 | 描点 / 拖点 / Alt 擦点 / 双击删点 | 事件表（`set_expression`） |
 *
 * # 为什么与卷帘分开、又共享守卫
 *
 * 两张表作用在两种数据上（音符 vs 事件），合成一张会让每一支都带一个"这一支永远
 * 用不到"的字段。但"同一时刻只允许一个手势"必须是**一个**事实：两个机器共用同一个
 * `gestureRef` 与 `gestureEndRef`，因此拖音符时按 Esc 与拖 CC 点时按 Esc 走同一条
 * 收尾路径（旧实现里控制器手势有自己的 ref，Esc 根本到不了它 —— D-30）。
 *
 * # 为什么草稿单独一份
 *
 * 控制器的草稿是**事件表**，不是音符表。拖动期间它让曲线跟手，松手才合成一条
 * `set_expression`（一次手势 = 一次 undo）。草稿带 `laneId`：只有正在拖的那一行
 * 读它，其余行照旧读 confirmed。
 *
 * # 时间吸附发生在产生落点的那一处
 *
 * 只吸附"画出来的那条线"会让写回的点与用户看到的线错开。`lanePoint` 因此是唯一的
 * 落点来源：绘制、移动、删除、右键都从它取时间与值。
 */

import React from "react";

import type {
    MidiEditOp,
    MidiExpressionEvent,
    MidiNote,
    MidiTakeSnapshot,
} from "../../../features/midiEditor/types";
import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import type { MessageKey } from "../../../i18n/messages";
import { toBackendExpression } from "../../../features/midiEditor/types";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import { startPointerGesture, type GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import type { MidiCursor } from "./midiCursor";
import { planVelocityBarEdit, velocityBarAtPoint } from "./midiVelocityLayout";
import { laneVelocityBars } from "./midiLaneProjection";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import { applyStroke, snapExpressionTime, type MidiExpressionSource } from "./midiExpressionEdit";
import {
    isMidiLaneGesture,
    makeLaneGesture,
    type MidiAnyGesture,
    type MidiGestureBase,
    type MidiLaneGesture,
} from "./midiGestureState";
import {
    MIDI_LANE_GESTURE_TABLE,
    cancelMidiLaneGesture,
    type MidiLaneGestureContext,
    type MidiLaneGestureHandler,
} from "./midiLaneGestureTable";
import { midiLaneValueAtY, hitMidiExpressionPoint } from "./midiLaneModel";
import type { MidiLaneMenuContext, MidiLaneMenuState } from "./useMidiEditorMenu";
import type { MidiLaneMenuSurface } from "./midiMenuModel";
import { latchSnap } from "./midiSnapLatch";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { indicesOfHandles, type MidiNoteHandle } from "./midiNoteIdentity";
import { resolveMidiSelectionModifiers } from "./midiSelection";
import type { MidiInteractionScope } from "./midiInteractionScope";
import { xToSec, type MidiViewport } from "./midiViewport";
import type { MidiReadoutApi } from "./useMidiReadout";
import type { MidiCommitToken } from "./useMidiTakeSession";
import type { MidiEditorViewportApi } from "./useMidiViewportState";

export interface MidiEditorLaneGesturesApi {
    onLanePointerDown(spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>): void;
    onLanePointerMove(spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>): void;
    onLanePointerLeave(spec: MidiLaneSpec): void;
    onLaneDoubleClick(spec: MidiLaneSpec, event: React.MouseEvent<HTMLCanvasElement>): void;
    onLaneContextMenu(spec: MidiLaneSpec, event: React.MouseEvent<HTMLCanvasElement>): void;
    /** 某一行要画的事件（草稿优先）。 */
    readExpressionEvents(spec: MidiLaneSpec): readonly MidiExpressionEvent[];
}

export interface MidiEditorLaneGesturesArgs {
    readonly snapshotRef: React.RefObject<MidiTakeSnapshot | null>;
    readonly canWrite: boolean;
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
    /** 编辑时间的**物理**上界（24 小时，见 `MIDI_TIME_MAX_SEC`）。 */
    readonly maxTimeSec: number;
    /** 当前速度下一小节的秒数（手势期间延长可滚范围的步长）。 */
    readonly barSec: number;
    /** 视口 API（手势期间临时延长可滚范围）。 */
    readonly viewportRef: React.RefObject<MidiEditorViewportApi>;
    readonly kbNoSnap: Keybinding;
    readonly kbValueOnly: Keybinding;
    readonly kbErase: Keybinding;
    readonly kbVelocityRamp: Keybinding;
    readonly kbFineAdjust: Keybinding;
    readonly kbMultiSelect: Keybinding;
    readonly kbRangeSelect: Keybinding;
    readonly baseNotes: () => readonly MidiNote[];
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectAgainst: (
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ) => void;
    /** 共享的手势守卫（与卷帘同一个）。 */
    readonly gestureRef: React.RefObject<MidiAnyGesture | null>;
    readonly gestureEndRef: React.RefObject<((reason?: GestureEndReason) => void) | null>;
    /**
     * 一次交互的瞬态收口（与卷帘**同一个**实例）。
     *
     * 【为什么必须是同一个】两个手势机共享 `gestureRef`，也就共享"现在有没有手势"。
     * 各建一个收口就意味着两套草稿 / 光标 / 读数生命周期，而屏幕上只有一个。
     */
    readonly interactionScope: MidiInteractionScope;
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    readonly laneMenuRef: React.RefObject<MidiLaneMenuContext | null>;
    readonly setLaneMenu: React.Dispatch<React.SetStateAction<MidiLaneMenuState | null>>;
    readonly beginCommit: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
    ) => MidiCommitToken | null;
    readonly flushCommit: (token: MidiCommitToken, attempt?: number) => Promise<boolean>;
    readonly commitOps: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
    ) => Promise<boolean>;
    readonly readout: MidiReadoutApi;
    readonly readoutPosition: (sec: number) => string;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly applyCursor: (next: MidiCursor, canvas: HTMLCanvasElement | null) => void;
    /** 请求一帧（控制器草稿跟手）。 */
    readonly requestFrame: () => void;
    readonly repaint: () => void;
    readonly readViewport: () => MidiViewport;
    /** 控制器事件的**同步镜像**（命令层读它，不读 state）。 */
    readonly expressionEventsRef: React.RefObject<readonly MidiExpressionEvent[]>;
    /** 这一行是否只读（往返能力位）。 */
    readonly laneReadonlyFor: (spec: MidiLaneSpec) => boolean;
    /** 新点写进哪个通道。 */
    readonly expressionEditChannelFor: (spec: MidiLaneSpec) => number;
    /**
     * 打开"固定力度"对话框，并预填这个值（D-15）。
     *
     * 【为什么由手势层开、而不是让它自己算作用域】双击的对象是**一根柱子**，
     * 而对话框的作用域来自选区。两者要对上，必须先由手势层把选区搬到那根柱子上
     * （见 `planVelocityBarEdit` 的 `keepSelection`），再开对话框。反过来让对话框
     * 自己去找柱子，它就得知道视口、命中容差与柱几何 —— 那是手势层的知识。
     */
    readonly openVelocityFixedDialog: (value: number) => void;
}

/** 草稿带着 laneId：只有正在拖的那一行读它。 */
interface ExpressionDraft {
    readonly laneId: string;
    readonly events: readonly MidiExpressionEvent[];
}

export function useMidiEditorLaneGestures(
    args: MidiEditorLaneGesturesArgs,
): MidiEditorLaneGesturesApi {
    const {
        applyCursor,
        barSec,
        baseNotes,
        beginCommit,
        canWrite,
        commitOps,
        draftRef,
        expressionEditChannelFor,
        expressionEventsRef,
        flushCommit,
        gestureEndRef,
        gestureRef,
        grid,
        interactionScope,
        kbErase,
        kbFineAdjust,
        kbMultiSelect,
        kbNoSnap,
        kbRangeSelect,
        kbValueOnly,
        kbVelocityRamp,
        laneMenuRef,
        laneReadonlyFor,
        maxTimeSec,
        openVelocityFixedDialog,
        readViewport,
        readout,
        readoutPosition,
        repaint,
        requestFrame,
        selectAgainst,
        selectionRef,
        setLaneMenu,
        snapEnabled,
        snapshotRef,
        viewportRef,
        t,
        tVars,
    } = args;

    const expressionDraftRef = React.useRef<ExpressionDraft | null>(null);

    const readExpressionEvents = React.useCallback(
        (spec: MidiLaneSpec): readonly MidiExpressionEvent[] => {
            const draft = expressionDraftRef.current;
            return draft && draft.laneId === spec.id ? draft.events : expressionEventsRef.current;
        },
        [expressionEventsRef],
    );

    /**
     * 这一帧的力度柱几何（**带缓存**，见 `midiLaneProjection`）。
     *
     * 【为什么每个入口都要它】悬停 / 按下 / 涂抹 / 双击 / 右键是 120Hz 路径上的五条
     * 入口，它们此前各自完整调用一次 `velocityBarRects`（遍历**全部**音符）。
     * 柱几何是"一帧一份"的，传同一份进去之后命中与绘制看到的是同一个数组。
     *
     * 【为什么视口要补上画布尺寸】`readViewport()` 里的宽高可能是上一帧的；命中
     * 必须与绘制用同一个宽度，否则可见区间会与画出来的柱子错开一截。
     */
    const velocityBarsFor = React.useCallback(
        (notes: readonly MidiNote[], rect: DOMRect) =>
            laneVelocityBars({
                notes,
                view: {
                    ...readViewport(),
                    viewportWidthPx: Math.max(1, Math.round(rect.width)),
                    viewportHeightPx: Math.max(1, Math.round(rect.height)),
                },
                dpr: readDevicePixelRatio(),
            }),
        [readViewport],
    );

    /** 草稿的唯一读写入口：手势表不需要知道"草稿带 laneId"这件事。 */
    const readExpressionDraft = React.useCallback(
        (laneId: string): readonly MidiExpressionEvent[] | null => {
            const draft = expressionDraftRef.current;
            return draft && draft.laneId === laneId ? draft.events : null;
        },
        [],
    );
    const writeExpressionDraft = React.useCallback(
        (laneId: string, events: readonly MidiExpressionEvent[] | null) => {
            expressionDraftRef.current = events == null ? null : { laneId, events };
        },
        [],
    );

    /** 手势表看到的上下文（纯数据袋子，每次渲染重建；事件里读 ref 里的那一份）。 */
    const laneContext: MidiLaneGestureContext = {
        draftRef,
        readExpressionDraft,
        writeExpressionDraft,
        repaint,
        requestFrame,
        readViewport,
        readout,
        readoutPosition,
        t,
        tVars,
        kbFineAdjust,
        kbNoSnap,
        kbValueOnly,
        grid,
        snapEnabled,
        maxTimeSec,
        barSec,
        viewportRef,
        beginCommit,
        flushCommit,
        commitOps,
    };
    const contextRef = React.useRef<MidiLaneGestureContext>(laneContext);
    contextRef.current = laneContext;

    // ── 收尾 ────────────────────────────────────────────────────────
    /**
     * 收尾：**先业务，后收口**（与卷帘同一条）。
     *
     * 【为什么不能再"先藏读数"】`commitVelocity` 要读 `draftRef` —— 而草稿是收口
     * 清掉的。旧实现把"藏读数"写在业务之前，看起来只是顺序不同，实际上是"收口
     * 的一半先跑了"；一旦收口扩展到七样瞬态，那个顺序就会把草稿提前抹掉。
     */
    const finishLaneGesture = React.useCallback(
        (
            gesture: MidiLaneGesture,
            reason: GestureEndReason,
            event: globalThis.PointerEvent | null,
        ) => {
            const ctx = contextRef.current;
            // (1) 业务收尾：提交 / 回滚。
            if (reason === "cancel") {
                cancelMidiLaneGesture(gesture, ctx);
            } else {
                const handler = MIDI_LANE_GESTURE_TABLE[gesture.kind] as MidiLaneGestureHandler;
                handler.onRelease(gesture, ctx, event);
            }
            // (2) 交还可滚范围（手势期间它被临时推出去过）。
            ctx.viewportRef.current.releaseContentExtension();

            // (3) 收口瞬态：七样一律清空（I13）。
            interactionScope.end(reason, gesture);
        },
        [interactionScope],
    );

    /** 手势移动（window 级）：只做派发。 */
    const handleLaneMove = React.useCallback(
        (event: globalThis.PointerEvent) => {
            const gesture = gestureRef.current;
            if (!gesture || !isMidiLaneGesture(gesture)) return;
            if (event.pointerId !== gesture.pointerId) return;
            const ctx = contextRef.current;
            const canvas = gesture.captureTarget;
            if (!canvas) return;
            const rect = canvas.getBoundingClientRect();
            const x = event.clientX - rect.left;
            const y = event.clientY - rect.top;
            const view = readViewport();
            gesture.lastX = x;
            gesture.lastY = y;
            gesture.lastPoint = { sec: xToSec(view, x), pitch: 0 };
            const handler = MIDI_LANE_GESTURE_TABLE[gesture.kind] as MidiLaneGestureHandler;
            handler.onMove(gesture, ctx, gesture.lastPoint, event);
            // 手势期间把可滚动的右界推到指针之后一小节（与卷帘同一条，见 MidiGestureContext.barSec）。
            ctx.viewportRef.current.extendContentTo(gesture.lastPoint.sec + ctx.barSec);
        },
        [gestureRef, readViewport],
    );

    /** 开始一次行栈手势（window 级 move / up / cancel）。 */
    const beginLaneGesture = React.useCallback(
        (gesture: MidiLaneGesture, captureTarget: Element | null) => {
            gestureRef.current = gesture;
            interactionScope.begin(gesture);
            let unregisterAbort: (() => void) | null = null;
            const handle = startPointerGesture({
                pointerId: gesture.pointerId,
                captureTarget,
                onMove: handleLaneMove,
                onEnd: (reason, event) => {
                    unregisterAbort?.();
                    unregisterAbort = null;
                    if (gestureEndRef.current === handle.end) gestureEndRef.current = null;
                    gestureRef.current = null;
                    finishLaneGesture(gesture, reason, event);
                },
            });
            // Esc / 历史跳转 / 宿主改内容：与卷帘走同一个"取消当前手势"的入口。
            gestureEndRef.current = handle.end;
            unregisterAbort = registerDragAbort(() => handle.end("cancel"));
        },
        [finishLaneGesture, gestureEndRef, gestureRef, handleLaneMove, interactionScope],
    );

    /** 一次按下的公共基础事实。 */
    const gestureBase = React.useCallback(
        (
            event: React.PointerEvent<HTMLCanvasElement>,
            rect: DOMRect,
            base: readonly MidiNote[],
        ): MidiGestureBase => {
            const view = readViewport();
            const x = event.clientX - rect.left;
            const y = event.clientY - rect.top;
            return {
                pointerId: event.nativeEvent.pointerId,
                captureTarget: event.currentTarget,
                startX: x,
                startY: y,
                downMods: resolveMidiSelectionModifiers({
                    event: event.nativeEvent,
                    multiSelectKb: kbMultiSelect,
                    rangeSelectKb: kbRangeSelect,
                }),
                anchorPoint: { sec: xToSec(view, x), pitch: 0 },
                originSelection: selectionRef.current,
                startLatch: latchSnap({ grid, snapEnabled, noSnapModifier: false }),
                base,
                laneHeight: rect.height,
                dragging: true,
                lastPoint: { sec: xToSec(view, x), pitch: 0 },
                lastX: x,
                lastY: y,
            };
        },
        [grid, kbMultiSelect, kbRangeSelect, readViewport, selectionRef, snapEnabled],
    );

    // ── 按下 ────────────────────────────────────────────────────────
    const onLanePointerDown = React.useCallback(
        (spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>) => {
            /*
             * 【门槛不再问"有没有快照"】空编辑器里 @@snapshotRef.current@@ 恒为 null，
             * 旧门槛让整条行栈**按下去什么都不发生**，而外观与可写时完全一致。
             * 现在唯一的门槛是"这一行能不能写" —— 草稿态由 @@laneReadonlyFor@@ 明确
             * 回答"先画一个音符"，而不是静默失效。
             */
            if (event.button !== 0) return;
            if (gestureRef.current) return;
            if (!canWrite || laneReadonlyFor(spec)) return;
            const rect = event.currentTarget.getBoundingClientRect();
            const base = baseNotes();
            const baseFields = gestureBase(event, rect, base);

            if (spec.source.kind === "velocity") {
                const hit = velocityBarAtPoint({
                    notes: base,
                    v: readViewport(),
                    xPx: baseFields.lastX,
                    yPx: baseFields.lastY,
                    heightPx: baseFields.laneHeight,
                    tolerancePx: 6,
                    rects: velocityBarsFor(base, rect),
                });
                if (hit == null) {
                    /*
                     * 空白处按下 = 力度涂抹：这一笔划过哪些柱，就把它们刷成指针的高度。
                     * 起点不选中、不改选区：涂抹是"改值"，不是"选谁"。
                     */
                    draftRef.current = base;
                    beginLaneGesture(
                        makeLaneGesture(baseFields, "velocity-paint", {
                            indices: [],
                            primaryIndex: -1,
                        }),
                        event.currentTarget,
                    );
                    return;
                }
                /*
                 * 【为什么"命中柱在选区里"要改整组】和弦的柱是**一根**，而选区可能是
                 * 八枚音符。此时用户按下的意思是"把这批一起调"，不是"只调这一枚"；
                 * 反之若命中的柱不在选区里，选区先被替换成这一根柱代表的全部音符。
                 */
                let indices = indicesOfHandles(base, selectionRef.current);
                if (!hit.indices.some((index) => indices.includes(index))) {
                    selectAgainst(base, hit.indices, false);
                    indices = [...hit.indices];
                }
                draftRef.current = base;
                /*
                 * Alt + 拖动 = 力度**渐变**（起点值 → 终点值，区间内线性插值）。
                 * 与自由笔画互斥：按下时的修饰键决定这一笔走哪条路径。
                 */
                beginLaneGesture(
                    isModifierActive(kbVelocityRamp, event)
                        ? makeLaneGesture(baseFields, "velocity-ramp", {
                              indices,
                              primaryIndex: hit.index,
                          })
                        : makeLaneGesture(baseFields, "velocity", {
                              indices,
                              primaryIndex: hit.index,
                          }),
                    event.currentTarget,
                );
                return;
            }

            const source: MidiExpressionSource = spec.source;
            const channel = expressionEditChannelFor(spec);
            const events = expressionEventsRef.current;
            const point = expressionPointOf(source, event.currentTarget, event, {
                grid,
                maxTimeSec,
                readViewport,
                snapEnabled,
                noSnap: isModifierActive(kbNoSnap, event.nativeEvent),
            });
            const hit = hitMidiExpressionPoint({
                events,
                source,
                channel: spec.channel,
                view: point.view,
                xPx: point.x,
                yPx: point.y,
                heightPx: point.heightPx,
                tolerancePx: 6,
            });
            const expressionExtra = { laneId: spec.id, source, channel, baseEvents: events };
            const erase = isModifierActive(kbErase, event);
            if (erase) {
                const erased = new Set<number>(hit ? [hit.index] : []);
                writeExpressionDraft(spec.id, events);
                beginLaneGesture(
                    makeLaneGesture(baseFields, "expression-erase", {
                        ...expressionExtra,
                        erased,
                    }),
                    event.currentTarget,
                );
                return;
            }
            if (hit) {
                writeExpressionDraft(spec.id, events);
                beginLaneGesture(
                    makeLaneGesture(baseFields, "expression-move", {
                        ...expressionExtra,
                        pointIndex: hit.index,
                    }),
                    event.currentTarget,
                );
                return;
            }
            // 描点：第一个采样立刻出现（否则按下不动时曲线毫无反应）。
            const stroke = [{ timeSec: point.timeSec, value: point.value }];
            writeExpressionDraft(
                spec.id,
                applyStroke({ events, source, channel, samples: stroke }),
            );
            beginLaneGesture(
                makeLaneGesture(baseFields, "expression-stroke", { ...expressionExtra, stroke }),
                event.currentTarget,
            );
            requestFrame();
        },
        [
            baseNotes,
            beginLaneGesture,
            canWrite,
            draftRef,
            expressionEditChannelFor,
            expressionEventsRef,
            gestureBase,
            gestureRef,
            grid,
            kbErase,
            kbNoSnap,
            kbVelocityRamp,
            laneReadonlyFor,
            maxTimeSec,
            readViewport,
            requestFrame,
            selectAgainst,
            selectionRef,
            snapEnabled,
            velocityBarsFor,
            writeExpressionDraft,
        ],
    );

    // ── 悬停 ────────────────────────────────────────────────────────
    const onLanePointerMove = React.useCallback(
        (spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>) => {
            if (gestureRef.current) {
                /*
                 * 拖动中：纵向值拖拽的光标是 `ns-resize`，**不是**抓取手。
                 *
                 * 抓取手表达的是"我在搬一个对象"（控制器点就是那种东西）；力度柱拖的是
                 * "这根柱子的高度"，而高度是上下调的。光标是"这一下会发生什么"的承诺，
                 * 两个方向相反的承诺不能共用一个符号。
                 */
                if (spec.source.kind === "velocity") {
                    applyCursor("ns-resize", event.currentTarget);
                }
                return;
            }
            const rect = event.currentTarget.getBoundingClientRect();
            const view = readViewport();
            const base = baseNotes();
            /*
             * 【只读行不承诺任何动作】悬停光标此前不看 `laneReadonlyFor`：只读的控制器行
             * 照样给 `ns-resize` 与力度气泡，按下去却什么都不发生。只读是**行**的属性，
             * 两个绘图区必须用同一条判据 —— 这里与 `MidiLaneRow` 传给画布的是同一个函数。
             *
             * 读数**保留**：只读 = 不能改，不是不能看。
             */
            const readonly = laneReadonlyFor(spec);
            if (spec.source.kind === "velocity") {
                const hit = velocityBarAtPoint({
                    notes: base,
                    v: view,
                    xPx: event.clientX - rect.left,
                    yPx: event.clientY - rect.top,
                    heightPx: Math.max(1, Math.round(rect.height)),
                    tolerancePx: 6,
                    rects: velocityBarsFor(base, rect),
                });
                applyCursor(readonly || hit == null ? "default" : "ns-resize", event.currentTarget);
                const note = hit == null ? undefined : base[hit.index];
                if (note) {
                    readout.showHover(event, [
                        tVars("midi_velocity_value", {
                            lane: t("midi_velocity_lane"),
                            value: Math.round(note.velocity),
                        }),
                    ]);
                } else {
                    readout.hideHover();
                }
                return;
            }
            applyCursor("default", event.currentTarget);
            const sec = xToSec(view, event.clientX - rect.left);
            const source: MidiExpressionSource = spec.source;
            /*
             * 【二分，不是线性扫描】事件表按 `timeSec` 升序（`normalizeExpression` 与
             * 内核的 `normalize()` 都排序）。旧实现从表头线性走到指针位置 —— 一条
             * 几千个 CC 点的弯音曲线，每次悬停移动都要走完前面那一段。要的只是
             * "最后一个 `timeSec <= 指针` 且匹配这条曲线的点"，那是二分。
             */
            const found = lastExpressionAtOrBefore({
                events: expressionEventsRef.current,
                sec,
                source,
                channel: spec.channel,
            });
            if (!found) {
                readout.hideHover();
                return;
            }
            if (found.kind.type === "pitch_bend") {
                const value = found.kind.value;
                readout.showHover(event, [
                    tVars("midi_readout_pitch_bend", {
                        value: (value > 0 ? "+" : "") + String(value),
                    }),
                ]);
                return;
            }
            if (found.kind.type === "control_change") {
                readout.showHover(event, [
                    tVars("midi_readout_cc", { n: found.kind.controller, value: found.kind.value }),
                ]);
            }
        },
        [
            applyCursor,
            baseNotes,
            expressionEventsRef,
            gestureRef,
            laneReadonlyFor,
            readViewport,
            readout,
            t,
            tVars,
            velocityBarsFor,
        ],
    );

    /** 离开一行：读数必须跟着消失（拖动中不隐藏 —— 那时读数由手势层接管）。 */
    const onLanePointerLeave = React.useCallback(
        (_spec: MidiLaneSpec) => {
            if (gestureRef.current) return;
            readout.hideHover();
        },
        [gestureRef, readout],
    );

    /**
     * 双击一行。
     *
     * - 控制器点：删掉它（与卷帘双击音符同一条手势语言）；
     * - 力度柱：打开"固定力度"对话框并预填该柱的值（D-15）—— 删的是音符而不是
     *   力度，所以不能照抄"双击 = 删除"，但"就地改这一个值"是同一种期望。
     */
    const onLaneDoubleClick = React.useCallback(
        (spec: MidiLaneSpec, event: React.MouseEvent<HTMLCanvasElement>) => {
            if (!canWrite || laneReadonlyFor(spec)) return;
            if (spec.source.kind === "velocity") {
                const base = baseNotes();
                const rect = event.currentTarget.getBoundingClientRect();
                const plan = planVelocityBarEdit({
                    notes: base,
                    v: readViewport(),
                    xPx: event.clientX - rect.left,
                    yPx: event.clientY - rect.top,
                    heightPx: Math.max(1, Math.round(rect.height)),
                    tolerancePx: 6,
                    selectedIndices: indicesOfHandles(base, selectionRef.current),
                    rects: velocityBarsFor(base, rect),
                });
                if (!plan) return;
                // 双击选区之外的柱 = "我要改的是这一根"；选区内的柱保留整段选区。
                if (!plan.keepSelection) selectAgainst(base, plan.indices, false);
                openVelocityFixedDialog(plan.value);
                return;
            }
            const source: MidiExpressionSource = spec.source;
            const point = expressionPointOf(source, event.currentTarget, event, {
                grid,
                maxTimeSec,
                readViewport,
                snapEnabled,
                noSnap: isModifierActive(kbNoSnap, event.nativeEvent),
            });
            const events = expressionEventsRef.current;
            const hit = hitMidiExpressionPoint({
                events,
                source,
                channel: spec.channel,
                view: point.view,
                xPx: point.x,
                yPx: point.y,
                heightPx: point.heightPx,
                tolerancePx: 6,
            });
            if (!hit) return;
            void commitOps(
                [
                    {
                        type: "set_expression",
                        expression: removePointAt(events, hit.index),
                    },
                ],
                null,
            );
        },
        [
            baseNotes,
            canWrite,
            commitOps,
            expressionEventsRef,
            grid,
            kbNoSnap,
            laneReadonlyFor,
            maxTimeSec,
            openVelocityFixedDialog,
            readViewport,
            selectAgainst,
            selectionRef,
            snapEnabled,
            velocityBarsFor,
        ],
    );

    /** 右键（同一条纪律：拦默认菜单，开项目菜单）。 */
    const onLaneContextMenu = React.useCallback(
        (spec: MidiLaneSpec, event: React.MouseEvent<HTMLCanvasElement>) => {
            event.preventDefault();
            if (!snapshotRef.current) return;
            const rect = event.currentTarget.getBoundingClientRect();
            const view = readViewport();
            const base = baseNotes();
            const x = event.clientX - rect.left;
            const y = event.clientY - rect.top;
            let context: MidiLaneMenuContext;
            if (spec.source.kind === "velocity") {
                const hit = velocityBarAtPoint({
                    notes: base,
                    v: view,
                    xPx: x,
                    yPx: y,
                    heightPx: Math.max(1, Math.round(rect.height)),
                    tolerancePx: 6,
                    rects: velocityBarsFor(base, rect),
                });
                const note = hit ? base[hit.index] : undefined;
                context = {
                    laneId: spec.id,
                    surface: (hit ? "laneVelocityBar" : "laneVelocityEmpty") as MidiLaneMenuSurface,
                    barIndices: hit?.indices ?? [],
                    pointIndex: -1,
                    timeSec: xToSec(view, x),
                    value: note ? Math.round(note.velocity) : 0,
                    muted: hit ? hit.indices.every((index) => base[index]?.muted === true) : false,
                    bend: false,
                };
            } else {
                const source: MidiExpressionSource = spec.source;
                const point = expressionPointOf(source, event.currentTarget, event, {
                    grid,
                    maxTimeSec,
                    readViewport,
                    snapEnabled,
                    noSnap: isModifierActive(kbNoSnap, event.nativeEvent),
                });
                const hit = hitMidiExpressionPoint({
                    events: expressionEventsRef.current,
                    source,
                    channel: spec.channel,
                    view,
                    xPx: x,
                    yPx: y,
                    heightPx: point.heightPx,
                    tolerancePx: 6,
                });
                context = {
                    laneId: spec.id,
                    surface: (hit ? "laneExprPoint" : "laneExprEmpty") as MidiLaneMenuSurface,
                    barIndices: [],
                    pointIndex: hit?.index ?? -1,
                    timeSec: point.timeSec,
                    value: Math.round(point.value),
                    muted: false,
                    bend: spec.source.kind === "pitch_bend",
                };
            }
            laneMenuRef.current = context;
            setLaneMenu({ x: event.clientX, y: event.clientY, ...context });
        },
        [
            baseNotes,
            expressionEventsRef,
            grid,
            kbNoSnap,
            laneMenuRef,
            maxTimeSec,
            readViewport,
            setLaneMenu,
            snapEnabled,
            velocityBarsFor,
            snapshotRef,
        ],
    );

    return {
        onLanePointerDown,
        onLanePointerMove,
        onLanePointerLeave,
        onLaneDoubleClick,
        onLaneContextMenu,
        readExpressionEvents,
    };
}

/** 指针 → 这一行的落点（时间已吸附、值已夹到值域）。 */
function expressionPointOf(
    source: MidiExpressionSource,
    canvas: HTMLCanvasElement,
    event: { clientX: number; clientY: number },
    options: {
        readonly grid: MidiMusicalGrid;
        readonly maxTimeSec: number;
        readonly snapEnabled: boolean;
        readonly noSnap: boolean;
        readonly readViewport: () => MidiViewport;
    },
): {
    readonly x: number;
    readonly y: number;
    readonly heightPx: number;
    readonly timeSec: number;
    readonly value: number;
    /** 与画布尺寸一致的视口（命中测试必须用它，否则横向比例会与绘制差一截）。 */
    readonly view: MidiViewport;
} {
    const rect = canvas.getBoundingClientRect();
    const view = {
        ...options.readViewport(),
        viewportWidthPx: Math.max(1, Math.round(rect.width)),
        viewportHeightPx: Math.max(1, Math.round(rect.height)),
    };
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    return {
        x,
        y,
        heightPx: Math.max(1, Math.round(rect.height)),
        timeSec: snapExpressionTime({
            timeSec: xToSec(view, x),
            grid: options.grid,
            snapEnabled: options.snapEnabled,
            noSnap: options.noSnap,
            lengthSec: options.maxTimeSec,
        }),
        value: midiLaneValueAtY(source, y, rect.height),
        view,
    };
}

/** 删掉一个控制器点（返回后端格式的事件表）。 */
function removePointAt(
    events: readonly MidiExpressionEvent[],
    index: number,
): ReturnType<typeof toBackendExpression>[] {
    return events
        .filter((_entry, position) => position !== index)
        .map((entry) => toBackendExpression(entry));
}

/**
 * 最后一个 `timeSec <= sec` 且属于这条曲线的控制器事件（二分）。
 *
 * 【为什么可以二分】事件表在**每一次**落地时都被排序：前端 `normalizeExpression`
 * 与内核 `MidiTakeData::normalize()` 是同一条规则（按 `time_sec` 升序）。悬停只
 * 需要"指针左边最近的那一个点"，那是 `upperBound - 1`。
 *
 * 【为什么通道过滤不能放进二分】过滤条件不是单调的（同一时刻可能有多条不同通道的
 * 事件），因此从命中位置**往回**找第一条匹配的即可 —— 指针正下方的点通常就是它，
 * 循环几乎总在第一轮退出。
 */
function lastExpressionAtOrBefore(args: {
    readonly events: readonly MidiExpressionEvent[];
    readonly sec: number;
    readonly source: MidiExpressionSource;
    readonly channel: number | null;
}): MidiExpressionEvent | null {
    const { channel, events, sec, source } = args;
    if (!Number.isFinite(sec) || events.length === 0) return null;
    let low = 0;
    let high = events.length;
    while (low < high) {
        const mid = (low + high) >> 1;
        if ((events[mid]?.timeSec ?? 0) <= sec) low = mid + 1;
        else high = mid;
    }
    for (let index = low - 1; index >= 0; index -= 1) {
        const entry = events[index]!;
        const entryChannel = "channel" in entry.kind ? entry.kind.channel : null;
        if (channel != null && entryChannel !== channel) continue;
        if (source.kind === "pitch_bend") {
            if (entry.kind.type !== "pitch_bend") continue;
        } else if (
            entry.kind.type !== "control_change" ||
            entry.kind.controller !== source.controller
        ) {
            continue;
        }
        return entry;
    }
    return null;
}
