/**
 * 控制器**行栈**的手势表：每种手势"移动时做什么、松手时提交什么"。
 *
 * # 为什么与卷帘的表分开
 *
 * 两张表作用在两种数据上：卷帘改音符（`draftRef` → `update_notes`），行栈要么改
 * 力度（同样是音符表），要么改控制器事件（`expressionDraftRef` → `set_expression`）。
 * 合成一张表会让每一支都带一个"这一支永远用不到"的字段，也会让"加一种卷帘手势"
 * 被迫去想控制器怎么写。
 *
 * 两表共享的是**守卫**：同一个 `gestureRef`（同一时刻只允许一个手势）与同一个
 * `gestureEndRef`（Esc 取消）。因此"拖音符时按 Esc"与"拖 CC 点时按 Esc"走的是
 * 同一条收尾路径。
 *
 * # 为什么 `satisfies` 而不是类型注解
 *
 * 它同时检查两件事：每个 `kind` 都有一条，且每条只接受自己那一支的参数类型。
 * 少了任何一条都是编译错误 —— 与卷帘手势表同一条契约。
 */
import type React from "react";

import type {
    MidiEditOp,
    MidiEditStep,
    MidiExpressionEvent,
    MidiNote,
} from "../../../features/midiEditor/types";
import { toBackendExpression } from "../../../features/midiEditor/types";
import type { MessageKey } from "../../../i18n/messages";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import type { Keybinding } from "../../../features/keybindings/types";
import type { MidiReadoutApi } from "./useMidiReadout";
import type { MidiCommitToken } from "./useMidiTakeSession";
import type { MidiViewport } from "./midiViewport";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { xToSec } from "./midiViewport";
import { buildOpsForNextNotes, planVelocity } from "./midiEditorState";
import { planVelocityRamp } from "./midiVelocityRamp";
import { velocityBarAtColumnX } from "./midiVelocityLayout";
import { velocityDeltaAtY, velocityFineDeltaAtY, velocityValueAtY } from "./midiLaneGeometry";
import { formatSignedIntDelta, withDeltaText } from "../shared/deltaText";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import { applyStroke, movePoint, removePoints, snapExpressionTime } from "./midiExpressionEdit";
import { MIDI_GESTURE_DRAG_THRESHOLD_PX } from "./midiGesturePlanner";
import { hitMidiExpressionPoint, midiLaneValueAtY } from "./midiLaneModel";
import { handleAt, type MidiNoteHandle } from "./midiNoteIdentity";
import {
    makeLaneGesture,
    type MidiContentPoint,
    type MidiExpressionSample,
    type MidiLaneGesture,
    type MidiLaneGestureBase,
    type MidiLaneGestureOf,
} from "./midiGestureState";

/**
 * 行栈手势层需要的全部句柄。
 *
 * 两组字段各服务一种数据：上半段写音符表（力度），下半段写事件表（控制器）。
 * 一次性打包，是因为手势期间不能碰 React —— 表里的函数只写 ref、只调稳定句柄。
 */
export interface MidiLaneGestureContext {
    /** 力度手势的草稿（音符表）。 */
    readonly draftRef: React.RefObject<readonly MidiNote[] | null>;
    /**
     * 控制器手势的草稿（事件表）。
     *
     * 【为什么是读写函数而不是一个 ref】草稿带着 `laneId`：只有正在拖的那一行读它，
     * 其余行照旧读 confirmed。把"带 laneId"这件事关在这两个函数里，表就不必知道
     * 草稿的形状，也不会有人绕过 laneId 直接写 ref。
     */
    readonly readExpressionDraft: (laneId: string) => readonly MidiExpressionEvent[] | null;
    readonly writeExpressionDraft: (
        laneId: string,
        events: readonly MidiExpressionEvent[] | null,
    ) => void;
    readonly repaint: () => void;
    readonly requestFrame: () => void;
    readonly readViewport: () => MidiViewport;
    readonly readout: MidiReadoutApi;
    readonly readoutPosition: (sec: number) => string;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    readonly kbFineAdjust: Keybinding;
    readonly kbNoSnap: Keybinding;
    readonly kbValueOnly: Keybinding;
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
    /** 编辑时间的**物理**上界（24 小时，见 `MIDI_TIME_MAX_SEC`）。 */
    readonly maxTimeSec: number;
    /** 当前速度下一小节的秒数（手势期间延长可滚范围的步长，见 `MidiGestureContext.barSec`）。 */
    readonly barSec: number;
    /** 视口 API（手势期间临时延长可滚范围）。 */
    readonly viewportRef: React.RefObject<MidiEditorViewportApi>;
    /**
     * 把播放头放到这一秒（源域）。
     *
     * 【为什么控制器行需要它】单击空白 = 定位，是**与卷帘音符同一条**语法
     * （见 `MidiExpressionLane` 头注）。手势层不能自己写传输层状态。
     */
    readonly seekToSource: (sourceSec: number) => void;
    /**
     * 把 `gestureRef` 里的那一支换成升级后的手势（空白 → 绘制）。
     *
     * 【为什么需要它】"按下时什么都不做、越过 4px 才决定"要求手势**换种类**。
     * 换种类必须换掉守卫里那个对象，否则松手时收尾的还是"空白"那一支。
     */
    readonly upgradeGesture: (next: MidiLaneGesture) => void;
    readonly beginCommit: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: { readonly step?: MidiEditStep },
    ) => MidiCommitToken | null;
    readonly flushCommit: (token: MidiCommitToken, attempt?: number) => Promise<boolean>;
    /** 控制器手势：一次手势 = 一条 `set_expression`。 */
    readonly commitOps: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: { readonly afterExpression?: readonly MidiExpressionEvent[] },
    ) => Promise<boolean>;
}

/** 一条行栈手势的两个入口。 */
export interface MidiLaneGestureHandler<G extends MidiLaneGesture = MidiLaneGesture> {
    readonly onMove: (
        gesture: G,
        ctx: MidiLaneGestureContext,
        point: MidiContentPoint,
        event: globalThis.PointerEvent,
    ) => void;
    readonly onRelease: (
        gesture: G,
        ctx: MidiLaneGestureContext,
        event: globalThis.PointerEvent | null,
    ) => void;
    /**
     * 取消（Esc / 窗口失焦）：草稿丢弃，一个字节都不写。
     *
     * 【为什么在表里】"取消时要不要清理别的东西"是这一种手势的知识：控制器手势
     * 还要把读数与 gesture-active 一起收掉。写在派发点就又是一条 kind 分支。
     */
    readonly onCancel?: (gesture: G, ctx: MidiLaneGestureContext) => void;
}

/** 力度手势收尾：把草稿变成一次 `update_notes`。 */
function commitVelocity(
    ctx: MidiLaneGestureContext,
    gesture: MidiLaneGesture,
    indices: readonly number[],
): void {
    const draft = ctx.draftRef.current;
    if (!draft) {
        ctx.repaint();
        return;
    }
    const keep = new Set<MidiNoteHandle>();
    for (const index of indices) {
        const handle = handleAt(draft, index);
        if (handle) keep.add(handle);
    }
    const ops = buildOpsForNextNotes(gesture.base, draft);
    /*
     * 【显式标注 `velocity`】力度手势发出去的 op 是 `update_notes`，与"拖一下音符"
     * 一模一样 —— 后端从形状反推不出来。不标注的话，撤销列表里二十次力度调整会
     * 全叫「编辑 MIDI 音符」。
     */
    const token = ops.length > 0 ? ctx.beginCommit(ops, keep, { step: "velocity" }) : null;
    ctx.draftRef.current = null;
    ctx.repaint();
    if (token) void ctx.flushCommit(token);
}

/**
 * 力度：整组按**同一个增量**移动。
 *
 * 【为什么不是"把指针高度当目标值"】柱身是一个 3px 宽、0..值 高的矩形，抓取点可以
 * 落在其中任意高度 —— 那个高度不编码任何值。把指针高度当目标值意味着"按住柱子
 * 中部"就等于"把力度改成一半"，于是按下的一瞬间值就跳了；多选时更糟：绝对映射
 * 只有**一个**目标值，于是 100 / 80 / 60 被压成 50 / 50 / 50 —— 那不是批量编辑，
 * 是批量覆盖。相对映射才有"一批增量"这种东西。
 *
 * 【为什么增量从 `startY` 量起】基准是按下点，不是上一帧。逐帧差分会在每一次移动
 * 里丢掉累计量（读数永远只显示最后 1px 的位移），夹取还会产生棘轮：推到 127 再
 * 拖回来时值回不到原处。从按下点量起，`draft` 每帧都是 `base + 总增量` 的函数 ——
 * 拖回起点就精确回到原值。
 *
 * 【为什么读数显示音符的值而不是指针的值】相对拖拽里指针高度不对应任何值。
 * 读数必须回答"我改成了多少、改了多少"：`力度 96 [+12]`。夹取之后"改了多少"
 * 与指针位移会不同 —— 那时读数说真话（显示净位移），而不是重复一遍指针。
 */
function velocityMove(
    gesture: MidiLaneGestureOf<"velocity">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const delta = isModifierActive(ctx.kbFineAdjust, event)
        ? velocityFineDeltaAtY(gesture.startY, gesture.lastY)
        : velocityDeltaAtY(gesture.startY, gesture.lastY, gesture.laneHeight);
    const draft = planVelocity({
        base: gesture.base,
        indices: gesture.indices,
        edit: { kind: "delta", delta },
    });
    ctx.draftRef.current = draft;
    const before = gesture.base[gesture.primaryIndex];
    const after = draft[gesture.primaryIndex];
    ctx.readout.showPointer(event, [
        withDeltaText(
            ctx.tVars("midi_velocity_value", {
                lane: ctx.t("midi_velocity_lane"),
                value: after ? Math.round(after.velocity) : 0,
            }),
            before && after ? formatSignedIntDelta(after.velocity - before.velocity) : null,
        ),
    ]);
    ctx.repaint();
}

/** 力度斜坡：按下点到当前位置画一条线性斜坡。 */
function velocityRampMove(
    gesture: MidiLaneGestureOf<"velocity-ramp">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const fromValue = velocityValueAtY(gesture.startY, gesture.laneHeight);
    const toValue = velocityValueAtY(gesture.lastY, gesture.laneHeight);
    ctx.draftRef.current = planVelocityRamp({
        notes: gesture.base,
        indices: gesture.indices,
        fromSec: xToSec(view, gesture.startX),
        toSec: xToSec(view, gesture.lastX),
        fromValue,
        toValue,
    });
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_velocity_ramp_values", {
            label: ctx.t("midi_velocity_ramp"),
            from: fromValue,
            to: toValue,
        }),
    ]);
    ctx.repaint();
}

/** 力度涂抹：扫过的柱子刷成当前高度。 */
function velocityPaintMove(
    gesture: MidiLaneGestureOf<"velocity-paint">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const view = ctx.readViewport();
    const value = velocityValueAtY(gesture.lastY, gesture.laneHeight);
    /*
     * 【为什么这里可以看列而不看点】涂抹的语义是"我按在空白里，横着扫过去"：扫到
     * 哪一列就刷哪一根柱，与指针高度无关。这是**唯一**允许按列命中的地方
     * （见 `velocityBarAtColumnX`）。
     */
    const bar = velocityBarAtColumnX({
        notes: gesture.base,
        v: view,
        xPx: gesture.lastX,
        tolerancePx: 1,
        dpr: readDevicePixelRatio(),
    });
    if (bar) {
        const current = ctx.draftRef.current ?? gesture.base;
        const next = current.map((note, index) =>
            bar.indices.includes(index) ? { ...note, velocity: value } : note,
        );
        ctx.draftRef.current = next;
        // 触摸到的柱都记进 indices：收尾时选区保持在"被刷过的那几枚"上。
        const touched = new Set([...gesture.indices, ...bar.indices]);
        gesture.indices = [...touched];
    }
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_velocity_value", { lane: ctx.t("midi_velocity_lane"), value }),
    ]);
    ctx.repaint();
}

/** 控制器手势的落点（时间已吸附、值已夹到值域）。 */
function lanePoint(
    gesture: MidiLaneGestureBase,
    ctx: MidiLaneGestureContext,
    event: globalThis.PointerEvent,
    noSnap: boolean,
): {
    readonly x: number;
    readonly y: number;
    readonly heightPx: number;
    readonly timeSec: number;
    readonly value: number;
    /** 与画布尺寸一致的视口（命中测试必须用它，否则横向比例会与绘制差一截）。 */
    readonly view: MidiViewport;
} {
    const canvas = gesture.captureTarget;
    const rect = canvas ? canvas.getBoundingClientRect() : { left: 0, top: 0, width: 1, height: 1 };
    const view = {
        ...ctx.readViewport(),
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
            grid: ctx.grid,
            snapEnabled: ctx.snapEnabled,
            noSnap,
            lengthSec: ctx.maxTimeSec,
        }),
        value: midiLaneValueAtY(gesture.source, y, rect.height),
        view,
    };
}

/**
 * 一笔自由画最多保留多少个采样。
 *
 * 【为什么需要上限】一次长笔画（按住不放横扫整个面板、或边缘自动滚屏跑了几分钟）
 * 会产出上万个采样，而它们**每一个都会变成一条事件**：IPC 载荷、撤销快照、内核
 * 序列化全部按事件数线性增长。4096 已经比任何可见像素列都密（1920px 宽 ÷ 2px =
 * 960 个采样），再多只是把内存换成看不见的精度。
 */
export const MAX_EXPRESSION_STROKE_SAMPLES = 4096;

/** 采样之间的最小像素间隔（同一列覆盖最后一个采样）。 */
const EXPRESSION_STROKE_STEP_PX = 2;

/**
 * 把过长的笔画**降采样**（保留首尾 + 等距抽稀）。
 *
 * 【为什么保留首尾】笔画的区间 `[min, max]` 就是 `applyStroke` 的替换区间。
 * 丢掉首尾会把替换区间缩小 —— 用户画过的那一段会残留旧点。
 */
export function capExpressionStroke(
    stroke: MidiExpressionSample[],
    limit: number = MAX_EXPRESSION_STROKE_SAMPLES,
): void {
    if (stroke.length <= limit || limit < 3) return;
    const step = (stroke.length - 1) / (limit - 1);
    const kept: MidiExpressionSample[] = [];
    for (let index = 0; index < limit; index += 1) {
        const source = stroke[Math.round(index * step)];
        if (source) kept.push(source);
    }
    stroke.length = 0;
    stroke.push(...kept);
}

/**
 * 描点：每 2 CSS px 一个采样（同一列覆盖最后一个）。
 *
 * 【为什么基准是 `lastSampleX` 而不是 `lastX`】`lastX` 是"指针现在在哪"，
 * 它在派发**之前**就被写成了当前 x。拿它当"上一个采样在哪"，差值恒为 0 ——
 * 于是每一帧都覆盖同一个采样，一笔自由画最终只会产生**一个点**。
 * `lastSampleX` 只在真的 push 时前进，它才是采样间隔的基准。
 */
function expressionStrokeMove(
    gesture: MidiLaneGestureOf<"expression-stroke">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const point = lanePoint(gesture, ctx, event, isModifierActive(ctx.kbNoSnap, event));
    const last = gesture.stroke[gesture.stroke.length - 1];
    if (last && Math.abs(point.x - gesture.lastSampleX) < EXPRESSION_STROKE_STEP_PX) {
        // 同一列：覆盖最后一个采样（用户最后画的那一笔赢）。
        last.timeSec = point.timeSec;
        last.value = point.value;
    } else {
        gesture.stroke.push({ timeSec: point.timeSec, value: point.value });
        gesture.lastSampleX = point.x;
        capExpressionStroke(gesture.stroke);
    }
    ctx.writeExpressionDraft(
        gesture.laneId,
        applyStroke({
            events: gesture.baseEvents,
            source: gesture.source,
            channel: gesture.channel,
            samples: gesture.stroke,
        }),
    );
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_readout_point", {
            time: ctx.readoutPosition(point.timeSec),
            value: Math.round(point.value),
        }),
    ]);
    ctx.requestFrame();
}

/**
 * 空白按下：**什么都不做**，直到越过 4px 阈值才升级成绘制。
 *
 * 这条分支是"单击空白 = 定位"能成立的全部原因。旧实现在 pointerdown 里立刻
 * 造点，于是单击空白也会写事件；双击空白更糟 —— 先建一个点、再把它删掉。
 */
function expressionEmptyMove(
    gesture: MidiLaneGestureOf<"expression-empty">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    if (gesture.dragging) return;
    const dx = gesture.lastX - gesture.startX;
    const dy = gesture.lastY - gesture.startY;
    if (Math.hypot(dx, dy) < MIDI_GESTURE_DRAG_THRESHOLD_PX) return;
    const point = lanePoint(gesture, ctx, event, isModifierActive(ctx.kbNoSnap, event));
    gesture.dragging = true;
    /*
     * 起点用**按下那一刻**的吸附时间与值，不用第一个 move 的位置：
     * 否则一笔曲线总比手画的短一截（起点被挪到了第一个 move 事件处）。
     */
    const stroke: MidiExpressionSample[] = [
        { timeSec: gesture.anchorTimeSec, value: gesture.anchorValue },
        { timeSec: point.timeSec, value: point.value },
    ];
    const upgraded = makeLaneGesture(gesture, "expression-stroke", {
        laneId: gesture.laneId,
        source: gesture.source,
        channel: gesture.channel,
        baseEvents: gesture.baseEvents,
        stroke,
        lastSampleX: point.x,
    });
    ctx.upgradeGesture(upgraded);
    ctx.writeExpressionDraft(
        gesture.laneId,
        applyStroke({
            events: gesture.baseEvents,
            source: gesture.source,
            channel: gesture.channel,
            samples: stroke,
        }),
    );
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_readout_point", {
            time: ctx.readoutPosition(point.timeSec),
            value: Math.round(point.value),
        }),
    ]);
    ctx.requestFrame();
}

/**
 * 空白按下后**没有**越过阈值就松手：定位播放头。
 *
 * 与卷帘音符的"空白单击 = seek"逐字同一条语法 —— 用户不需要记第二套规则。
 */
function expressionEmptyRelease(
    gesture: MidiLaneGestureOf<"expression-empty">,
    ctx: MidiLaneGestureContext,
): void {
    ctx.writeExpressionDraft(gesture.laneId, null);
    ctx.requestFrame();
    if (gesture.dragging) return;
    ctx.seekToSource(gesture.anchorTimeSec);
}

/**
 * 拖点：「只改值」时时间锁在原处（微调 CC 时手会横向抖）。
 *
 * 【为什么先判阈值】按下一个点 = **选中它**，只有真的拖动才移动。没有这条判据，
 * "点一下看看"会把它挪到指针所在的像素上 —— 一次单击就是一次不可见的数据改动。
 */
function expressionPointMove(
    gesture: MidiLaneGestureOf<"expression-point">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    if (!gesture.dragging) {
        const dx = gesture.lastX - gesture.startX;
        const dy = gesture.lastY - gesture.startY;
        if (Math.hypot(dx, dy) < MIDI_GESTURE_DRAG_THRESHOLD_PX) return;
        gesture.dragging = true;
    }
    const point = lanePoint(gesture, ctx, event, isModifierActive(ctx.kbNoSnap, event));
    const baseEvent = gesture.baseEvents[gesture.pointIndex];
    /*
     * 【为什么不再读 event.shiftKey】Shift 同时是"免吸附"的默认键 —— 写死之后，
     * 用户把免吸附改绑到 Alt，Shift 就只剩"锁时间"这一半语义。两个维度各读各的绑定。
     */
    const timeSec =
        isModifierActive(ctx.kbValueOnly, event) && baseEvent ? baseEvent.timeSec : point.timeSec;
    ctx.writeExpressionDraft(
        gesture.laneId,
        movePoint({
            events: gesture.baseEvents,
            index: gesture.pointIndex,
            timeSec,
            value: point.value,
            lengthSec: ctx.maxTimeSec,
        }),
    );
    ctx.readout.showPointer(event, [
        ctx.tVars("midi_readout_point", {
            time: ctx.readoutPosition(timeSec),
            value: Math.round(point.value),
        }),
    ]);
    ctx.requestFrame();
}

/** 擦点：扫过哪个点删哪个点（手势期间只改草稿）。 */
function expressionEraseMove(
    gesture: MidiLaneGestureOf<"expression-erase">,
    ctx: MidiLaneGestureContext,
    _point: MidiContentPoint,
    event: globalThis.PointerEvent,
): void {
    const point = lanePoint(gesture, ctx, event, isModifierActive(ctx.kbNoSnap, event));
    const hit = hitMidiExpressionPoint({
        events: gesture.baseEvents,
        source: gesture.source,
        channel: gesture.channel,
        view: point.view,
        xPx: point.x,
        yPx: point.y,
        heightPx: point.heightPx,
        tolerancePx: 6,
    });
    if (!hit || gesture.erased.has(hit.index)) return;
    gesture.erased.add(hit.index);
    ctx.writeExpressionDraft(
        gesture.laneId,
        removePoints({ events: gesture.baseEvents, indices: [...gesture.erased] }),
    );
    ctx.requestFrame();
}

/** 控制器手势收尾：一次手势 = 一条 `set_expression`（取消则什么都不写）。 */
function releaseExpression(
    gesture: MidiLaneGestureBase,
    ctx: MidiLaneGestureContext,
    reason: "commit" | "cancel",
): void {
    const draft = ctx.readExpressionDraft(gesture.laneId);
    ctx.writeExpressionDraft(gesture.laneId, null);
    ctx.requestFrame();
    if (reason === "cancel" || !draft) return;
    if (draft === gesture.baseEvents) return;
    /*
     * 【为什么要显式交出 afterExpression】草稿刚刚被清掉，而 confirmed 还是旧快照。
     * 回包到达之前画布没有新事件可读 —— CC 点会先消失、过一会儿再出现。
     * 把"改完之后是什么"交给乐观层，松手到回包之间画的就是它。
     */
    void ctx.commitOps(
        [{ type: "set_expression", expression: draft.map(toBackendExpression) }],
        null,
        {
            afterExpression: draft,
        },
    );
}

/**
 * 每种行栈手势的移动 / 收尾。
 *
 * 【为什么力度与控制器在**同一张**表里】它们共享"一次手势 = 一次提交"与同一个
 * 守卫；分成两张表就等于承认"行栈里可以同时有两种手势"，而那不是真的。
 */
export const MIDI_LANE_GESTURE_TABLE = {
    velocity: {
        onMove: (gesture, ctx, point, event) => velocityMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => commitVelocity(ctx, gesture, gesture.indices),
    },
    "velocity-ramp": {
        onMove: (gesture, ctx, point, event) => velocityRampMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => commitVelocity(ctx, gesture, gesture.indices),
    },
    "velocity-paint": {
        onMove: (gesture, ctx, point, event) => velocityPaintMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => commitVelocity(ctx, gesture, gesture.indices),
    },
    "expression-empty": {
        onMove: (gesture, ctx, point, event) => expressionEmptyMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => expressionEmptyRelease(gesture, ctx),
        onCancel: (gesture, ctx) => {
            ctx.writeExpressionDraft(gesture.laneId, null);
            ctx.requestFrame();
        },
    },
    "expression-stroke": {
        onMove: (gesture, ctx, point, event) => expressionStrokeMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => releaseExpression(gesture, ctx, "commit"),
        onCancel: (gesture, ctx) => releaseExpression(gesture, ctx, "cancel"),
    },
    "expression-point": {
        onMove: (gesture, ctx, point, event) => expressionPointMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => releaseExpression(gesture, ctx, "commit"),
        onCancel: (gesture, ctx) => releaseExpression(gesture, ctx, "cancel"),
    },
    "expression-erase": {
        onMove: (gesture, ctx, point, event) => expressionEraseMove(gesture, ctx, point, event),
        onRelease: (gesture, ctx) => releaseExpression(gesture, ctx, "commit"),
        onCancel: (gesture, ctx) => releaseExpression(gesture, ctx, "cancel"),
    },
} satisfies {
    readonly [K in MidiLaneGesture["kind"]]: MidiLaneGestureHandler<MidiLaneGestureOf<K>>;
};

/** 取消一条行栈手势（Esc / 失焦）：草稿丢弃，一个字节都不写。 */
export function cancelMidiLaneGesture(gesture: MidiLaneGesture, ctx: MidiLaneGestureContext): void {
    const handler = MIDI_LANE_GESTURE_TABLE[gesture.kind] as MidiLaneGestureHandler;
    if (handler.onCancel) {
        handler.onCancel(gesture, ctx);
        return;
    }
    // 力度手势：草稿就是音符表，丢掉即可（与卷帘的取消同一条）。
    ctx.draftRef.current = null;
    ctx.repaint();
}
