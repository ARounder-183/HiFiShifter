/**
 * 控制器行的**模型**：值域、命中、选中身份、力度柱投影与依赖表。
 *
 * 这些函数都只回答"这一行里有什么、指针落在哪个点"，不碰 React、不写宿主。
 * 绘制几何住在 `midiLaneGeometry`，手势表住在 `midiLaneMenu`。
 */
import type React from "react";

import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import type {
    MidiExpressionSource,
    MidiLaneSource,
    MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";
import { toBackendExpression } from "../../../features/midiEditor/types";
import {
    applyStroke,
    movePoint,
    removePoints,
    snapExpressionTime,
    type MidiExpressionPoint,
} from "./midiExpressionEdit";
import { expressionIndexFor, expressionWindowPoints } from "./midiExpressionIndex";
import {
    MIDI_LANE_PADDING_PX,
    laneUsableHeight,
    velocityValueAtY,
    velocityValueToY,
} from "./midiLaneGeometry";
import { secToX, xToSec, type MidiViewport } from "./midiViewport";
import {
    velocityBarRects,
    type VelocityBarRect,
    type VelocityNoteLike,
} from "./midiVelocityLayout";
import {
    MIDI_GESTURE_DRAG_THRESHOLD_PX,
    makeLaneGesture,
    type MidiContentPoint,
    type MidiExpressionSample,
    type MidiGestureBase,
    type MidiLaneGesture,
    type MidiLaneGestureBase,
    type MidiLaneGestureOf,
} from "./midiGestureState";
import type { MidiLaneGestureContext } from "./midiLaneMenu";
import type { MidiEditorLaneGesturesArgs } from "./useMidiEditorLaneGestures";

/** 一条 lane 在行栈里的位置与可用高度（去掉上下留白）。 */
export interface MidiLaneGeometry {
    /** 相对行栈顶边（CSS px）。 */
    readonly topPx: number;
    readonly heightPx: number;
    /** 去掉上下留白后的可用高度（恒 ≥ 1）。 */
    readonly usablePx: number;
}

/** 由行栈里的位置与高度算出几何。 */
export function midiLaneGeometry(topPx: number, heightPx: number): MidiLaneGeometry {
    const height = Math.max(0, Number.isFinite(heightPx) ? heightPx : 0);
    return { topPx, heightPx: height, usablePx: laneUsableHeight(height) };
}

/** 该源的值域（弯音是 14-bit 有符号）。 */
export function midiLaneValueRange(source: MidiLaneSource): {
    readonly min: number;
    readonly max: number;
} {
    return source.kind === "pitch_bend" ? { min: -8192, max: 8191 } : { min: 0, max: 127 };
}

/** 值 → y（绘制用）。 */
export function midiLaneValueToY(source: MidiLaneSource, value: number, heightPx: number): number {
    if (source.kind === "velocity") return velocityValueToY(value, heightPx);
    const usable = laneUsableHeight(heightPx);
    if (source.kind === "pitch_bend") {
        // 中线对称：弯音是**双向**的，0 必须在正中。
        const mid = MIDI_LANE_PADDING_PX + usable / 2;
        return mid - (value / 8192) * (usable / 2 - 3);
    }
    return heightPx - MIDI_LANE_PADDING_PX - (value / 127) * (usable - 2);
}

/** y → 值（命中与手势用，与绘制是同一个反函数）。 */
export function midiLaneValueAtY(source: MidiLaneSource, y: number, heightPx: number): number {
    if (source.kind === "velocity") return velocityValueAtY(y, heightPx);
    const usable = laneUsableHeight(heightPx);
    const range = midiLaneValueRange(source);
    if (source.kind === "pitch_bend") {
        const mid = MIDI_LANE_PADDING_PX + usable / 2;
        const value = ((mid - y) / Math.max(1, usable / 2 - 3)) * 8192;
        return Math.max(range.min, Math.min(range.max, Math.round(value)));
    }
    const value = ((heightPx - MIDI_LANE_PADDING_PX - y) / Math.max(1, usable - 2)) * 127;
    return Math.max(range.min, Math.min(range.max, Math.round(value)));
}

/**
 * 参考线的三个值（左列刻度与 lane 里的横线一一对应）。
 *
 * 弯音的三条是满量程与中线，其余是 127 / 64 / 0 —— 与力度行完全一致。
 */
export function midiLaneReferenceValues(source: MidiLaneSource): readonly number[] {
    return source.kind === "pitch_bend" ? [8191, 0, -8192] : [127, 64, 0];
}

/**
 * 命中一个已有的控制器点（返回原表下标与它的值）。
 *
 * 【为什么放在这里】它与 `midiLaneValueToY` 必须用同一个 y 公式；分成两个模块时，
 * 命中测试引用的是**另一份**几何，改了一处不会改另一处。
 *
 * 【为什么是**二分窗口**而不是遍历全表】容差只有 6px，换算成秒之后窗口里通常只有
 * 一两个点。遍历全表在一条 5000 点的 CC 曲线上就是每秒几十万次比较（120Hz 悬停）。
 * 索引按事件表引用缓存，过滤与排序只在表真的变了时发生一次。
 */
export function hitMidiExpressionPoint(args: {
    readonly events: readonly MidiExpressionEvent[];
    readonly source: MidiExpressionSource;
    readonly channel: number | null;
    readonly view: MidiViewport;
    readonly xPx: number;
    readonly yPx: number;
    readonly heightPx: number;
    readonly tolerancePx: number;
}): MidiExpressionPoint | null {
    const tolerance = Math.max(1, args.tolerancePx);
    const index = expressionIndexFor(args.events, args.source, args.channel);
    /*
     * 窗口按**时间**二分：x 容差换算成秒。窗口之外的点不可能命中（dx > tolerance），
     * 因此这次换算不改变结果，只把候选集缩到 O(log n + k)。
     */
    const fromSec = xToSec(args.view, args.xPx - tolerance);
    const toSec = xToSec(args.view, args.xPx + tolerance);
    let best: MidiExpressionPoint | null = null;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (const point of expressionWindowPoints(index, fromSec, toSec)) {
        const x = secToX(args.view, point.timeSec);
        const y = midiLaneValueToY(args.source, point.value, args.heightPx);
        const dx = Math.abs(x - args.xPx);
        if (dx > tolerance) continue;
        if (Math.abs(y - args.yPx) > tolerance + 2) continue;
        const distance = dx + Math.abs(y - args.yPx);
        if (distance < bestDistance) {
            bestDistance = distance;
            best = point;
        }
    }
    return best;
}

/** 视口外侧的余量：柱宽 3px + 扇开 3px，再留一点给命中容差。 */
const PROJECTION_MARGIN_PX = 8;

interface ProjectionEntry {
    readonly scrollLeftPx: number;
    readonly pxPerSec: number;
    readonly widthPx: number;
    readonly dpr: number;
    readonly rects: readonly VelocityBarRect[];
}

const projections = new WeakMap<readonly VelocityNoteLike[], ProjectionEntry>();

function normalizeDpr(dpr: number | undefined): number {
    return Number.isFinite(dpr) && (dpr as number) > 0 ? (dpr as number) : 1;
}

/**
 * 当前视口下**可见**的力度柱（带缓存）。
 *
 * 返回的数组在下一次"同一份音符表 + 同一视口"调用时是**同一个对象** —— 调用方
 * 因此可以把它直接传给 `velocityBarAtPoint` 的 `rects`，命中与绘制看到的是同一份。
 */
export function laneVelocityBars(args: {
    readonly notes: readonly VelocityNoteLike[];
    readonly view: MidiViewport;
    readonly dpr?: number;
}): readonly VelocityBarRect[] {
    const dpr = normalizeDpr(args.dpr);
    const widthPx = Math.max(1, Math.round(args.view.viewportWidthPx));
    const previous = projections.get(args.notes);
    if (
        previous &&
        previous.scrollLeftPx === args.view.scrollLeftPx &&
        previous.pxPerSec === args.view.pxPerSec &&
        previous.widthPx === widthPx &&
        previous.dpr === dpr
    ) {
        return previous.rects;
    }
    const rects = velocityBarRects(args.notes, args.view, dpr, {
        fromXPx: -PROJECTION_MARGIN_PX,
        toXPx: widthPx + PROJECTION_MARGIN_PX,
    });
    projections.set(args.notes, {
        scrollLeftPx: args.view.scrollLeftPx,
        pxPerSec: args.view.pxPerSec,
        widthPx,
        dpr,
        rects,
    });
    return rects;
}

export interface MidiLaneHandlerDeps extends MidiEditorLaneGesturesArgs {
    readonly beginLaneGesture: (gesture: MidiLaneGesture, captureTarget: Element | null) => void;
    readonly clearLanePointSelection: () => void;
    readonly gestureBase: (
        event: React.PointerEvent<HTMLCanvasElement>,
        rect: DOMRect,
        base: readonly MidiNote[],
    ) => MidiGestureBase;
    readonly pointSelectionRef: React.RefObject<LanePointSelectionRecord | null>;
    readonly readSelectedPointIndex: (spec: MidiLaneSpec) => number | null;
    readonly rememberLanePoint: (
        spec: MidiLaneSpec,
        events: readonly MidiExpressionEvent[],
        index: number,
    ) => void;
    readonly selectLanePoint: (spec: MidiLaneSpec, index: number) => void;
    readonly setHoverLanePoint: (laneId: string | null, index: number) => void;
    readonly velocityBarsFor: (
        notes: readonly MidiNote[],
        rect: DOMRect,
    ) => readonly VelocityBarRect[];
    readonly writeExpressionDraft: (
        laneId: string,
        events: readonly MidiExpressionEvent[] | null,
    ) => void;
}

/**
 * 选中的控制器点：**带身份**，不只是下标。
 *
 * 见 `rememberLanePoint` 与事件表变化时的那段 effect。
 */
export interface LanePointSelectionRecord {
    readonly laneId: string;
    readonly source: MidiExpressionSource;
    readonly channel: number | null;
    readonly index: number;
    readonly timeSec: number;
    readonly value: number;
}

/** 事件是否属于这条曲线（不看通道）。 */
export function matchesLaneSource(
    event: MidiExpressionEvent,
    source: MidiExpressionSource,
): boolean {
    if (source.kind === "pitch_bend") return event.kind.type === "pitch_bend";
    return event.kind.type === "control_change" && event.kind.controller === source.controller;
}

/** 事件的可编辑值（只有弯音与 CC 有）。 */
export function laneEventValue(event: MidiExpressionEvent): number | null {
    if (event.kind.type === "pitch_bend" || event.kind.type === "control_change") {
        return event.kind.value;
    }
    return null;
}

/** 事件的通道（所有带通道的种类都有这个字段）。 */
export function laneEventChannel(event: MidiExpressionEvent): number | null {
    return "channel" in event.kind ? event.kind.channel : null;
}

/**
 * 在新事件表里重新找到"同一个点"（同源、同通道、同时间、同值）。
 *
 * @returns 找到时的记录（下标已更新）；找不到返回 `null`。
 */
export function resolvePointSelection(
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
export function expressionPointOf(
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

// ── 控制器手势的移动 / 收尾 ──────────────────────────────────────────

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
export function expressionStrokeMove(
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
export function expressionEmptyMove(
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
export function expressionEmptyRelease(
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
export function expressionPointMove(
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
export function expressionEraseMove(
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
export function releaseExpression(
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
