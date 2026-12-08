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
    MidiEditStep,
    MidiExpressionEvent,
    MidiNote,
} from "../../../features/midiEditor/types";
import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import type { MessageKey } from "../../../i18n/messages";
import type { Keybinding } from "../../../features/keybindings/types";
import { startPointerGesture, type GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import type { MidiCursor } from "./midiCursor";
import { laneVelocityBars } from "./midiLaneProjection";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import {
    isMidiLaneGesture,
    type MidiAnyGesture,
    type MidiGestureBase,
    type MidiLaneGesture,
    type MidiLanePointSelection,
} from "./midiGestureState";
import { midiGestureExtendsTime } from "./midiGesturePlanner";
import {
    MIDI_LANE_GESTURE_TABLE,
    cancelMidiLaneGesture,
    type MidiLaneGestureContext,
    type MidiLaneGestureHandler,
} from "./midiLaneGestureTable";
import type { MidiLaneMenuContext, MidiLaneMenuState } from "./useMidiEditorMenu";
import { latchSnap } from "./midiSnapLatch";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { type MidiNoteHandle } from "./midiNoteIdentity";
import { resolveMidiSelectionModifiers } from "./midiSelection";
import type { MidiInteractionScope } from "./midiInteractionScope";
import { xToSec, type MidiViewport } from "./midiViewport";
import type { MidiReadoutApi } from "./useMidiReadout";
import type { MidiCommitToken } from "./useMidiTakeSession";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import type { MidiLaneHandlerDeps } from "./midiLaneHandlerDeps";
import { resolvePointSelection, type LanePointSelectionRecord } from "./midiLanePointGeometry";
import { useMidiLanePointerHandlers } from "./useMidiLanePointerHandlers";
import { useMidiLaneMenuHandlers } from "./useMidiLaneMenuHandlers";

export interface MidiEditorLaneGesturesApi {
    onLanePointerDown(spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>): void;
    onLanePointerMove(spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>): void;
    onLanePointerLeave(spec: MidiLaneSpec): void;
    onLaneDoubleClick(spec: MidiLaneSpec, event: React.MouseEvent<HTMLCanvasElement>): void;
    onLaneContextMenu(spec: MidiLaneSpec, event: React.MouseEvent<HTMLCanvasElement>): void;
    /**
     * 键盘：控制器行是**可编辑的一等表面**，鼠标能做的主要动作键盘都要能做。
     *
     * 只有这一行真的接住了那个键时才 `preventDefault + stopPropagation` ——
     * 否则全局的 `midiEditor.nudge` / `delete` 会抢走方向键与 Delete。
     */
    onLaneKeyDown(spec: MidiLaneSpec, event: React.KeyboardEvent<HTMLCanvasElement>): void;
    /** 某一行要画的事件（草稿优先）。 */
    readExpressionEvents(spec: MidiLaneSpec): readonly MidiExpressionEvent[];
    /** 这一行当前选中的点（原表下标）；`null` = 没有选中。 */
    readSelectedPointIndex(spec: MidiLaneSpec): number | null;
    /** 这一行当前悬停的点（原表下标）；`null` = 指针不在点上。 */
    readHoverPointIndex(spec: MidiLaneSpec): number | null;
}

export interface MidiEditorLaneGesturesArgs {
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
        options?: {
            readonly afterExpression?: readonly MidiExpressionEvent[];
            readonly step?: MidiEditStep;
        },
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
    /** 新点写进哪个通道（= 这一行自己的通道，见 `MidiLaneSpec.channel`）。 */
    readonly expressionEditChannelFor: (spec: MidiLaneSpec) => number;
    /**
     * 把播放头放到这一秒（源域）。
     *
     * 【为什么手势层需要它】控制器行空白单击 = **定位**，与卷帘音符同一条语法。
     */
    readonly seekToSource: (sourceSec: number) => void;
    /** 播放头在源域的位置（`Enter` 在播放头处插点）。 */
    readonly readPlayheadSourceSec: () => number | null;
    /**
     * 绑定键（`clipId|takeId`）。
     *
     * 【为什么手势层要知道它】点选中的是**原表下标**；换一条 take 之后那个下标
     * 指向的是另一条曲线上的另一个点。绑定一变就清空选中。
     */
    readonly resetKey: string;
    /**
     * 打开"固定力度"对话框，并预填这个值（D-15）。
     *
     * 【为什么由手势层开、而不是让它自己算作用域】双击的对象是**一根柱子**，
     * 而对话框的作用域来自选区。两者要对上，必须先由手势层把选区搬到那根柱子上
     * （见 `planVelocityBarEdit` 的 `keepSelection`），再开对话框。反过来让对话框
     * 自己去找柱子，它就得知道视口、命中容差与柱几何 —— 那是手势层的知识。
     */
    readonly openVelocityDialog: (value: number) => void;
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
        barSec,
        beginCommit,
        commitOps,
        draftRef,
        expressionEventsRef,
        flushCommit,
        gestureEndRef,
        gestureRef,
        grid,
        interactionScope,
        kbFineAdjust,
        kbMultiSelect,
        kbNoSnap,
        kbRangeSelect,
        kbValueOnly,
        maxTimeSec,
        readViewport,
        readout,
        readoutPosition,
        repaint,
        requestFrame,
        resetKey,
        seekToSource,
        selectionRef,
        snapEnabled,
        viewportRef,
        t,
        tVars,
    } = args;

    const expressionDraftRef = React.useRef<ExpressionDraft | null>(null);
    /**
     * 当前选中的控制器点 / 当前悬停的控制器点。
     *
     * 【为什么是 ref 而不是 state】它们每帧都可能变（悬停跟手），而这块面板的硬
     * 约束是"手势与悬停期间不碰 React"。画布读 ref 并 `requestFrame()`。
     */
    const pointSelectionRef = React.useRef<LanePointSelectionRecord | null>(null);
    const hoverPointRef = React.useRef<MidiLanePointSelection | null>(null);

    const readSelectedPointIndex = React.useCallback((spec: MidiLaneSpec): number | null => {
        const record = pointSelectionRef.current;
        return record && record.laneId === spec.id ? record.index : null;
    }, []);
    const readHoverPointIndex = React.useCallback((spec: MidiLaneSpec): number | null => {
        const record = hoverPointRef.current;
        return record && record.laneId === spec.id ? record.index : null;
    }, []);
    /**
     * 选中一行里的一个点。
     *
     * 记下**时间与值**（而不只是下标）：一次提交会换掉整张事件表，下标随之失效。
     * 带着身份就能在新表里把同一个点重新找回来 —— 这也是"插入一个点并选中它"
     * 在提交落地之后仍然成立的原因。
     */
    const rememberLanePoint = React.useCallback(
        (spec: MidiLaneSpec, events: readonly MidiExpressionEvent[], index: number) => {
            const event = events[index];
            if (!event || spec.source.kind === "velocity") return;
            const value =
                event.kind.type === "pitch_bend" || event.kind.type === "control_change"
                    ? event.kind.value
                    : 0;
            const current = pointSelectionRef.current;
            if (
                current &&
                current.laneId === spec.id &&
                current.index === index &&
                Math.abs(current.timeSec - event.timeSec) < 1e-9 &&
                current.value === value
            ) {
                return;
            }
            pointSelectionRef.current = {
                laneId: spec.id,
                source: spec.source,
                channel: spec.channel,
                index,
                timeSec: event.timeSec,
                value,
            };
            requestFrame();
        },
        [requestFrame],
    );
    const selectLanePoint = React.useCallback(
        (spec: MidiLaneSpec, index: number) => {
            rememberLanePoint(spec, expressionEventsRef.current, index);
        },
        [expressionEventsRef, rememberLanePoint],
    );
    const clearLanePointSelection = React.useCallback(() => {
        if (pointSelectionRef.current == null) return;
        pointSelectionRef.current = null;
        requestFrame();
    }, [requestFrame]);
    const setHoverLanePoint = React.useCallback(
        (laneId: string | null, index: number) => {
            const current = hoverPointRef.current;
            if (laneId == null) {
                if (current == null) return;
                hoverPointRef.current = null;
                requestFrame();
                return;
            }
            if (current && current.laneId === laneId && current.index === index) return;
            hoverPointRef.current = { laneId, index };
            requestFrame();
        },
        [requestFrame],
    );

    /*
     * 事件表一换就**重新定位**选中（不是简单清空）。
     *
     * 下标是原表的位置：提交 / 撤销 / 外部回读都会换掉整张表。按 (时间, 值) 重新
     * 找同一个点 —— 找不到（被删了、被拖到别处了）才清空。悬停环没有身份，直接清掉。
     */
    const lastEventsRef = React.useRef<readonly MidiExpressionEvent[] | null>(null);
    React.useEffect(() => {
        const next = expressionEventsRef.current;
        if (lastEventsRef.current === next) return;
        lastEventsRef.current = next;
        const record = pointSelectionRef.current;
        const resolved = record ? resolvePointSelection(next, record) : null;
        const changed = resolved !== record;
        pointSelectionRef.current = resolved;
        const hadHover = hoverPointRef.current != null;
        hoverPointRef.current = null;
        if (changed || hadHover) requestFrame();
    }, [expressionEventsRef, requestFrame]);

    // 换绑（另一条 take）= 完全另一份数据：选中与悬停都作废。
    React.useEffect(() => {
        pointSelectionRef.current = null;
        hoverPointRef.current = null;
        requestFrame();
    }, [requestFrame, resetKey]);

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

    /**
     * 把守卫里那一支换成升级后的手势（空白 → 绘制）。
     *
     * 只有 `gestureRef` 里的**当前**那一支才允许被换：一次指针交互只升级一次，
     * 而且升级之后 pointerup 收尾的必须是新的那一支（见 `beginLaneGesture`）。
     */
    const upgradeGesture = React.useCallback(
        (next: MidiLaneGesture) => {
            if (!isMidiLaneGesture(next)) return;
            gestureRef.current = next;
        },
        [gestureRef],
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
        seekToSource,
        upgradeGesture,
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
            /*
             * (2) 点选中只活到"这一笔写完了"为止。
             *
             * 一次单击（没有拖动）留下的选中要**保留** —— 那是用户接下来按 Delete
             * 的对象。凡是改动了事件表的手势，旧下标已经指向别的点。
             */
            if (
                gesture.kind === "expression-stroke" ||
                gesture.kind === "expression-erase" ||
                (gesture.kind === "expression-point" && gesture.dragging)
            ) {
                pointSelectionRef.current = null;
                hoverPointRef.current = null;
                ctx.requestFrame();
            }
            // (3) 交还可滚范围（手势期间它被临时推出去过）。
            ctx.viewportRef.current.releaseContentExtension();

            // (4) 收口瞬态：七样一律清空（I13）。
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
            /*
             * 手势期间把**可滚上限**推到指针之后一小节 —— 只对"可能产生更远内容"的
             * 手势。拖力度柱（纯纵向）与擦除都不该碰它：那会让原生 spacer 每一帧
             * 改一次宽度，是可见的抖动来源。
             */
            const live = gestureRef.current;
            if (live && midiGestureExtendsTime(live.kind)) {
                ctx.viewportRef.current.extendContentTo(live.lastPoint.sec + ctx.barSec);
            }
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
                    /*
                     * 【收尾的是**当前**那一支，不是按下时那一支】空白手势越过阈值时
                     * 会升级成绘制（见 `expressionEmptyMove`）。收尾读按下时的对象，
                     * 提交的就会是"空白"那一支 —— 画出来的曲线一条都不会落库。
                     */
                    const live = gestureRef.current;
                    gestureRef.current = null;
                    finishLaneGesture(
                        live && isMidiLaneGesture(live) ? live : gesture,
                        reason,
                        event,
                    );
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

    const deps: MidiLaneHandlerDeps = {
        ...args,
        beginLaneGesture,
        clearLanePointSelection,
        gestureBase,
        pointSelectionRef,
        readSelectedPointIndex,
        rememberLanePoint,
        selectLanePoint,
        setHoverLanePoint,
        velocityBarsFor,
        writeExpressionDraft,
    };
    const { onLanePointerDown, onLanePointerMove, onLanePointerLeave, onLaneDoubleClick } =
        useMidiLanePointerHandlers(deps);
    const { onLaneContextMenu, onLaneKeyDown } = useMidiLaneMenuHandlers(deps);

    return {
        onLanePointerDown,
        onLanePointerMove,
        onLanePointerLeave,
        onLaneDoubleClick,
        onLaneContextMenu,
        onLaneKeyDown,
        readExpressionEvents,
        readSelectedPointIndex,
        readHoverPointIndex,
    };
}
