/**
 * 行栈的**几何与值域**：画、命中、手势三处共用的唯一一份。
 *
 * # 为什么必须只有一份
 *
 * 力度行已经踩过两次：画的时候按 A 公式算 y、命中时按 B 公式算（"看得见、点不到"）；
 * 之后又出现第三份 `laneHeight - 12` 的手写内边距。控制器行的点更小（2.5px），
 * 两套公式的偏差直接表现为"怎么点都点不中"。
 *
 * 现在：
 *
 * - 内边距只有 `MIDI_LANE_PADDING_PX`（在 `midiLaneGeometry`）；
 * - 值 ↔ y 只有 `midiLaneValueToY` / `midiLaneValueAtY`，按**源**分支一次；
 * - 参考线与左列刻度来自同一个 `midiLaneReferenceValues`。
 *
 * # 三种源的值域
 *
 * - 力度：0..127（7-bit，只有正）；
 * - CC：0..127（7-bit，只有正）；
 * - 弯音：-8192..8191（14-bit 有符号，**有中线**）。
 *
 * 弯音的映射因此不是"从底到顶"，而是"从中线向两侧"——用同一个线性公式会把它画成
 * 一条永远贴底的线。
 */

import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import type { MidiExpressionSource, MidiLaneSource } from "../../../features/midiEditor/lanes";
import type { MidiExpressionPoint } from "./midiExpressionEdit";
import { expressionIndexFor, expressionWindowPoints } from "./midiExpressionIndex";
import {
    MIDI_LANE_PADDING_PX,
    laneUsableHeight,
    velocityValueAtY,
    velocityValueToY,
} from "./midiLaneGeometry";
import { secToX, xToSec, type MidiViewport } from "./midiViewport";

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
