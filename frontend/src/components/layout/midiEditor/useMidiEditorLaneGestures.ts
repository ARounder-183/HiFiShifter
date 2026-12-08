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
import { toBackendExpression } from "../../../features/midiEditor/types";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import { startPointerGesture, type GestureEndReason } from "../pianoRoll/gestures/pointerGesture";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import type { MidiCursor } from "./midiCursor";
import { planVelocityBarEdit, velocityBarAtPoint } from "./midiVelocityLayout";
import { laneVelocityBars } from "./midiLaneProjection";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import {
    applyStroke,
    expressionValueAt,
    movePoint,
    removePoints,
    snapExpressionTime,
    type MidiExpressionSource,
} from "./midiExpressionEdit";
import {
    isMidiLaneGesture,
    makeLaneGesture,
    type MidiAnyGesture,
    type MidiGestureBase,
    type MidiLaneGesture,
    type MidiLanePointSelection,
} from "./midiGestureState";
import { midiGestureExtendsTime } from "./midiGesturePlanner";
import { expressionIndexFor } from "./midiExpressionIndex";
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
import { handleAt, indicesOfHandles, type MidiNoteHandle } from "./midiNoteIdentity";
import { buildOpsForNextNotes } from "./midiEditorState";
import { velocityKeyEdit, withVelocity } from "./midiVelocityKeyMap";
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
        readPlayheadSourceSec,
        readViewport,
        readout,
        readoutPosition,
        repaint,
        requestFrame,
        resetKey,
        seekToSource,
        selectAgainst,
        selectionRef,
        setLaneMenu,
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

    // ── 按下 ────────────────────────────────────────────────────────
    const onLanePointerDown = React.useCallback(
        (spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>) => {
            /*
             * 【门槛不再问"有没有快照"】空编辑器里 `snapshotRef.current` 恒为 null，
             * 旧门槛让整条行栈**按下去什么都不发生**，而外观与可写时完全一致。
             * 现在唯一的门槛是"这一行能不能写" —— 草稿态由 `laneReadonlyFor` 明确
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
                // 点只有 3px，命中容差要比它宽：抓得住才算"能编辑"。
                tolerancePx: 7,
            });
            const expressionExtra = { laneId: spec.id, source, channel, baseEvents: events };
            /*
             * 三种按下，三种**都不写草稿**（Alt 例外：它按下就写"删掉后的结果"）。
             *
             * 空白按下不写草稿，是"单击 = 定位、双击 = 插入"能成立的全部原因：
             * 旧实现在这里立刻造点，于是单击空白会写事件、双击空白会先建后删。
             */
            if (isModifierActive(kbErase, event)) {
                const erased = new Set<number>(hit ? [hit.index] : []);
                /*
                 * Alt + 点中一个点：草稿**当场**就是"删掉它"的结果。
                 *
                 * 旧实现写的是原表，松手时 `releaseExpression` 判定"没有变化"
                 * 于是什么都不提交 —— Alt+单击一个控制器点永远不会删掉它。
                 */
                writeExpressionDraft(
                    spec.id,
                    hit ? removePoints({ events, indices: [hit.index] }) : events,
                );
                beginLaneGesture(
                    makeLaneGesture({ ...baseFields, dragging: false }, "expression-erase", {
                        ...expressionExtra,
                        erased,
                    }),
                    event.currentTarget,
                );
                requestFrame();
                return;
            }
            if (hit) {
                // 按下一个点 = **选中它**。只有真的拖动才移动（见 expressionPointMove）。
                selectLanePoint(spec, hit.index);
                beginLaneGesture(
                    makeLaneGesture({ ...baseFields, dragging: false }, "expression-point", {
                        ...expressionExtra,
                        pointIndex: hit.index,
                    }),
                    event.currentTarget,
                );
                return;
            }
            clearLanePointSelection();
            beginLaneGesture(
                makeLaneGesture({ ...baseFields, dragging: false }, "expression-empty", {
                    ...expressionExtra,
                    anchorTimeSec: point.timeSec,
                    anchorValue: point.value,
                }),
                event.currentTarget,
            );
        },
        [
            baseNotes,
            beginLaneGesture,
            canWrite,
            clearLanePointSelection,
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
            selectLanePoint,
            selectionRef,
            snapEnabled,
            velocityBarsFor,
            writeExpressionDraft,
        ],
    );

    // ── 悬停 ────────────────────────────────────────────────────────
    const onLanePointerMove = React.useCallback(
        (spec: MidiLaneSpec, event: React.PointerEvent<HTMLCanvasElement>) => {
            const active = gestureRef.current;
            if (active) {
                /*
                 * 拖动中：纵向值拖拽的光标是 `ns-resize`，**不是**抓取手。
                 *
                 * 抓取手表达的是"我在搬一个对象"（控制器点就是那种东西）；力度柱拖的是
                 * "这根柱子的高度"，而高度是上下调的。光标是"这一下会发生什么"的承诺，
                 * 两个方向相反的承诺不能共用一个符号。
                 */
                if (spec.source.kind === "velocity") {
                    applyCursor("ns-resize", event.currentTarget);
                    return;
                }
                if (!isMidiLaneGesture(active)) return;
                switch (active.kind) {
                    case "expression-point":
                        applyCursor("grabbing", event.currentTarget);
                        break;
                    case "expression-erase":
                        applyCursor("not-allowed", event.currentTarget);
                        break;
                    case "expression-empty":
                    case "expression-stroke":
                        applyCursor("crosshair", event.currentTarget);
                        break;
                    default:
                        break;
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
            const source: MidiExpressionSource = spec.source;
            const events = expressionEventsRef.current;
            /*
             * 悬停先回答"指针下面有没有一个点" —— 它决定**光标**（能抓 / 能画 / 只读）。
             * 旧实现无论悬停在哪里都是 `default`，用户没有任何办法知道这一下按下去
             * 会发生什么。
             */
            const point = expressionPointOf(source, event.currentTarget, event, {
                grid,
                maxTimeSec,
                readViewport,
                snapEnabled: false,
                noSnap: true,
            });
            const hit = hitMidiExpressionPoint({
                events,
                source,
                channel: spec.channel,
                view: point.view,
                xPx: point.x,
                yPx: point.y,
                heightPx: point.heightPx,
                tolerancePx: 7,
            });
            setHoverLanePoint(hit ? spec.id : null, hit ? hit.index : 0);
            applyCursor(readonly ? "default" : hit ? "move" : "crosshair", event.currentTarget);
            /*
             * 读数回答"这一刻的曲线值是多少"。CC 是阶梯、弯音是折线 —— 两者的取值
             * 方式不同（见 `expressionValueAt`），旧实现统一取"最后一个点"，
             * 于是弯音在两点之间显示的永远是左边那个点的值。
             */
            const sec = xToSec(view, event.clientX - rect.left);
            const value = expressionValueAt({
                events,
                source,
                channel: spec.channel,
                sec,
            });
            if (value == null) {
                readout.hideHover();
                return;
            }
            const rounded = Math.round(value);
            if (source.kind === "pitch_bend") {
                readout.showHover(event, [
                    tVars("midi_readout_pitch_bend_at", {
                        time: readoutPosition(sec),
                        value: (rounded > 0 ? "+" : "") + String(rounded),
                    }),
                ]);
                return;
            }
            readout.showHover(event, [
                tVars("midi_readout_cc_at", {
                    n: source.controller,
                    time: readoutPosition(sec),
                    value: rounded,
                }),
            ]);
        },
        [
            applyCursor,
            baseNotes,
            expressionEventsRef,
            gestureRef,
            grid,
            laneReadonlyFor,
            maxTimeSec,
            readViewport,
            readout,
            readoutPosition,
            setHoverLanePoint,
            t,
            tVars,
            velocityBarsFor,
        ],
    );

    /** 离开一行：读数与悬停环必须跟着消失（拖动中不清 —— 那时读数由手势层接管）。 */
    const onLanePointerLeave = React.useCallback(
        (_spec: MidiLaneSpec) => {
            if (gestureRef.current) return;
            setHoverLanePoint(null, 0);
            readout.hideHover();
        },
        [gestureRef, readout, setHoverLanePoint],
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
                tolerancePx: 7,
            });
            if (hit) {
                // 双击一个点 = 删除它（与卷帘双击音符同一条手势语言）。
                clearLanePointSelection();
                void commitOps(
                    [
                        {
                            type: "set_expression",
                            expression: removePoints({
                                events,
                                indices: [hit.index],
                            }).map(toBackendExpression),
                        },
                    ],
                    null,
                );
                return;
            }
            /*
             * 双击空白 = **插入一个点**。
             *
             * 旧实现到这里直接 return，而"插入"发生在 pointerdown 的立即造点里 ——
             * 于是双击空白是"先建一个、再删掉"：两条撤销，点闪一下就没了。
             * 单点创建走双击，与"单击 = 定位、拖动 = 绘制"一起构成一套完整语法。
             */
            const inserted = applyStroke({
                events,
                source,
                channel: expressionEditChannelFor(spec),
                samples: [{ timeSec: point.timeSec, value: point.value }],
            });
            void commitOps(
                [{ type: "set_expression", expression: inserted.map(toBackendExpression) }],
                null,
            );
        },
        [
            baseNotes,
            canWrite,
            clearLanePointSelection,
            commitOps,
            expressionEditChannelFor,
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
            /*
             * 【菜单在草稿态也要能开】旧门槛问的是"有没有快照"，于是空编辑器里
             * 右键控制器行什么都不发生 —— 而"插入控制器点 / 清空这条控制器"正是
             * 空编辑器里最需要的两条命令。可写性由 `canWrite` 判，逐项能力由菜单
             * 自己按 `laneWritable` 隐藏 / 禁用。
             */
            if (!canWrite) return;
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
                /*
                 * 右键一个点 = **先选中它，再开菜单**。菜单里的"设值 / 删除 / 吸附"
                 * 都指向这个点；不先选中，用户看到的菜单与屏幕上高亮的对象不一致。
                 */
                if (hit) selectLanePoint(spec, hit.index);
                else clearLanePointSelection();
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
            canWrite,
            clearLanePointSelection,
            expressionEventsRef,
            grid,
            kbNoSnap,
            laneMenuRef,
            maxTimeSec,
            readViewport,
            selectLanePoint,
            setLaneMenu,
            snapEnabled,
            velocityBarsFor,
        ],
    );

    /**
     * 控制器行的**键盘路径**。
     *
     * 【为什么必须补齐】控制器行此前只有指针路径：键盘用户无法建点、删点、调值，
     * 而它在视觉上是一块完全可编辑的表面（上一轮把它登记成未完成项 N-6）。
     *
     * 每条 handled 的分支都 `preventDefault + stopPropagation` —— 否则全局的
     * `midiEditor.nudge`（方向键）与 `midiEditor.delete` 会先一步抢走它们。
     * 未 handled 的键（Tab / 其它）一律不拦截。
     */
    const onLaneKeyDown = React.useCallback(
        (spec: MidiLaneSpec, event: React.KeyboardEvent<HTMLCanvasElement>) => {
            if (!canWrite || laneReadonlyFor(spec)) return;
            const handled = () => {
                event.preventDefault();
                event.stopPropagation();
            };
            /*
             * 力度行：与控制器行**同一份契约**（I126）。
             *
             * 【为什么它此前没有这一段】它只能鼠标。同一个行栈里，控制器行可 Tab、
             * 可 ←→↑↓ / Home / End / Enter，力度行 —— 最常用的那一条 —— 键盘用户
             * 连焦点都进不来。映射表本身是纯函数（见 `midiVelocityKeyMap`）。
             */
            if (spec.source.kind === "velocity") {
                const edit = velocityKeyEdit(
                    event.key,
                    // 细调修饰键与控制器行的"±10"是**同一个绑定**：同一条行栈里
                    // 同一个语义不能有两个键。
                    isModifierActive(kbRangeSelect, event),
                );
                if (edit == null) return;
                const base = baseNotes();
                const indices = indicesOfHandles(base, selectionRef.current);
                // 没有选中时什么都不做，但也不吃按键（那一下属于别处）。
                if (indices.length === 0) return;
                handled();
                if (edit.kind === "dialog") {
                    /*
                     * 预填值 = 选中音符里**最大**的那一个，与聚合柱显示的数同一个
                     * （见 `velocityBarValue`）：用户看到最高的那根柱，对话框里就是它。
                     */
                    let value = 0;
                    for (const index of indices) {
                        const note = base[index];
                        if (note && note.velocity > value) value = note.velocity;
                    }
                    openVelocityFixedDialog(value);
                    return;
                }
                const wanted = new Set(indices);
                const next = base.map((note, index) =>
                    wanted.has(index)
                        ? withVelocity(
                              note,
                              edit.kind === "delta" ? note.velocity + edit.amount : edit.value,
                          )
                        : note,
                );
                const keep = new Set<MidiNoteHandle>();
                for (const index of indices) {
                    const handle = handleAt(next, index);
                    if (handle) keep.add(handle);
                }
                // 力度调整：op 形状与"拖一下音符"相同，种类必须显式标注。
                void commitOps(buildOpsForNextNotes(base, next), keep, { step: "velocity" });
                return;
            }
            // 走到这里只剩下控制器源（力度已在上面 return）—— 类型收窄即证明。
            const source: MidiExpressionSource = spec.source;
            const events = expressionEventsRef.current;
            const selectedIndex = readSelectedPointIndex(spec);
            const selectedEvent = selectedIndex == null ? undefined : events[selectedIndex];
            const selectedValue = selectedEvent ? laneEventValue(selectedEvent) : null;
            /** 选中点的身份跟着一次纯时间 / 纯值的改动走。 */
            const retarget = (patch: { timeSec?: number; value?: number }) => {
                const record = pointSelectionRef.current;
                if (!record) return;
                pointSelectionRef.current = { ...record, ...patch };
            };

            switch (event.key) {
                case "Delete":
                case "Backspace": {
                    if (selectedIndex == null) return;
                    handled();
                    clearLanePointSelection();
                    void commitOps(
                        [
                            {
                                type: "set_expression",
                                expression: removePoints({ events, indices: [selectedIndex] }).map(
                                    toBackendExpression,
                                ),
                            },
                        ],
                        null,
                    );
                    return;
                }
                case "ArrowLeft":
                case "ArrowRight": {
                    if (!selectedEvent || selectedIndex == null) return;
                    handled();
                    const direction = event.key === "ArrowLeft" ? -1 : 1;
                    const stepSec = grid.stepSecAt(selectedEvent.timeSec);
                    const nextTimeSec = snapExpressionTime({
                        timeSec: selectedEvent.timeSec + direction * stepSec,
                        grid,
                        snapEnabled,
                        noSnap: false,
                        lengthSec: maxTimeSec,
                    });
                    if (Math.abs(nextTimeSec - selectedEvent.timeSec) < 1e-9) return;
                    retarget({ timeSec: nextTimeSec });
                    const next = movePoint({
                        events,
                        index: selectedIndex,
                        timeSec: nextTimeSec,
                        value: selectedValue ?? 0,
                        lengthSec: maxTimeSec,
                    });
                    void commitOps(
                        [{ type: "set_expression", expression: next.map(toBackendExpression) }],
                        null,
                    );
                    return;
                }
                case "ArrowUp":
                case "ArrowDown": {
                    if (!selectedEvent || selectedIndex == null) return;
                    handled();
                    // ±10 走「范围选择」修饰键（默认 Shift），±1 是常态 —— 与键位设置同源，
                    // 不在这里写死 Shift。
                    const magnitude = isModifierActive(kbRangeSelect, event) ? 10 : 1;
                    const direction = event.key === "ArrowUp" ? 1 : -1;
                    const range =
                        source.kind === "pitch_bend"
                            ? { min: -8192, max: 8191 }
                            : { min: 0, max: 127 };
                    const nextValue = Math.max(
                        range.min,
                        Math.min(range.max, (selectedValue ?? 0) + direction * magnitude),
                    );
                    retarget({ value: nextValue });
                    const next = movePoint({
                        events,
                        index: selectedIndex,
                        timeSec: selectedEvent.timeSec,
                        value: nextValue,
                        lengthSec: maxTimeSec,
                    });
                    void commitOps(
                        [{ type: "set_expression", expression: next.map(toBackendExpression) }],
                        null,
                    );
                    return;
                }
                case "Home":
                case "End": {
                    const points = expressionIndexFor(events, source, spec.channel).points;
                    if (points.length === 0) return;
                    handled();
                    const target = event.key === "Home" ? points[0]! : points[points.length - 1]!;
                    rememberLanePoint(spec, events, target.index);
                    return;
                }
                case "Enter": {
                    handled();
                    const channel = expressionEditChannelFor(spec);
                    const playhead = readPlayheadSourceSec();
                    const timeSec = snapExpressionTime({
                        timeSec: playhead ?? selectedEvent?.timeSec ?? 0,
                        grid,
                        snapEnabled,
                        noSnap: false,
                        lengthSec: maxTimeSec,
                    });
                    const value = selectedValue ?? (source.kind === "pitch_bend" ? 0 : 64);
                    const inserted = applyStroke({
                        events,
                        source,
                        channel,
                        samples: [{ timeSec, value }],
                    });
                    const index = inserted.findIndex(
                        (entry) =>
                            matchesLaneSource(entry, source) &&
                            Math.abs(entry.timeSec - timeSec) < 1e-9 &&
                            laneEventChannel(entry) === channel,
                    );
                    if (index >= 0) rememberLanePoint(spec, inserted, index);
                    void commitOps(
                        [{ type: "set_expression", expression: inserted.map(toBackendExpression) }],
                        null,
                    );
                    return;
                }
                case "Escape": {
                    // 没有选中时不拦：那一下属于全局的"清空选区"。
                    if (pointSelectionRef.current == null) return;
                    handled();
                    clearLanePointSelection();
                    return;
                }
                default:
                    return;
            }
        },
        [
            baseNotes,
            canWrite,
            clearLanePointSelection,
            commitOps,
            expressionEditChannelFor,
            expressionEventsRef,
            grid,
            kbRangeSelect,
            laneReadonlyFor,
            maxTimeSec,
            openVelocityFixedDialog,
            snapEnabled,
            readPlayheadSourceSec,
            readSelectedPointIndex,
            rememberLanePoint,
            selectionRef,
        ],
    );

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

/**
 * 选中的控制器点：**带身份**，不只是下标。
 *
 * 见 `rememberLanePoint` 与事件表变化时的那段 effect。
 */
interface LanePointSelectionRecord {
    readonly laneId: string;
    readonly source: MidiExpressionSource;
    readonly channel: number | null;
    readonly index: number;
    readonly timeSec: number;
    readonly value: number;
}

/** 事件是否属于这条曲线（不看通道）。 */
function matchesLaneSource(event: MidiExpressionEvent, source: MidiExpressionSource): boolean {
    if (source.kind === "pitch_bend") return event.kind.type === "pitch_bend";
    return event.kind.type === "control_change" && event.kind.controller === source.controller;
}

/** 事件的可编辑值（只有弯音与 CC 有）。 */
function laneEventValue(event: MidiExpressionEvent): number | null {
    if (event.kind.type === "pitch_bend" || event.kind.type === "control_change") {
        return event.kind.value;
    }
    return null;
}

/** 事件的通道（所有带通道的种类都有这个字段）。 */
function laneEventChannel(event: MidiExpressionEvent): number | null {
    return "channel" in event.kind ? event.kind.channel : null;
}

/**
 * 在新事件表里重新找到"同一个点"（同源、同通道、同时间、同值）。
 *
 * @returns 找到时的记录（下标已更新）；找不到返回 `null`。
 */
function resolvePointSelection(
    events: readonly MidiExpressionEvent[],
    record: LanePointSelectionRecord,
): LanePointSelectionRecord | null {
    for (let index = 0; index < events.length; index += 1) {
        const event = events[index]!;
        if (!matchesLaneSource(event, record.source)) continue;
        if (record.channel != null && laneEventChannel(event) !== record.channel) continue;
        if (Math.abs(event.timeSec - record.timeSec) > 1e-9) continue;
        const value = laneEventValue(event);
        if (value == null || Math.abs(value - record.value) > 1e-9) continue;
        return index === record.index ? record : { ...record, index };
    }
    return null;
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
