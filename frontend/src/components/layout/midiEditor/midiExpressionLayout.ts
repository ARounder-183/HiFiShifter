/**
 * 控制器行的**几何**（画与命中共用一份）。
 *
 * 【为什么必须共用】力度行已经踩过一次：画的时候按 A 公式算 y、命中时按 B 公式算，
 * 结果"看得见、点不到"。控制器行的点更小（2.5px），两套公式的偏差直接表现为
 * "怎么点都点不中"。
 */
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import { secToX, type MidiViewport } from "./midiViewport";
import {
    expressionValueRange,
    matchingPoints,
    type MidiExpressionPoint,
    type MidiExpressionSource,
} from "./midiExpressionEdit";

/** 上下留白（顶部给满量程、底部给 0）。 */
const EXPRESSION_LANE_PADDING_PX = 6;

/** 值 → y（绘制用）。 */
export function expressionLaneValueY(
    source: MidiExpressionSource,
    value: number,
    height: number,
): number {
    const usable = Math.max(1, height - EXPRESSION_LANE_PADDING_PX * 2);
    if (source.kind === "pitch_bend") {
        const mid = EXPRESSION_LANE_PADDING_PX + usable / 2;
        return mid - (value / 8192) * (usable / 2 - 3);
    }
    return height - EXPRESSION_LANE_PADDING_PX - (value / 127) * (usable - 2);
}

/** y → 值（绘制与命中同一个反函数）。 */
export function expressionLaneValueAtY(
    source: MidiExpressionSource,
    y: number,
    height: number,
): number {
    const usable = Math.max(1, height - EXPRESSION_LANE_PADDING_PX * 2);
    const range = expressionValueRange(source);
    if (source.kind === "pitch_bend") {
        const mid = EXPRESSION_LANE_PADDING_PX + usable / 2;
        const value = ((mid - y) / Math.max(1, usable / 2 - 3)) * 8192;
        return Math.max(range.min, Math.min(range.max, Math.round(value)));
    }
    const value = ((height - EXPRESSION_LANE_PADDING_PX - y) / Math.max(1, usable - 2)) * 127;
    return Math.max(range.min, Math.min(range.max, Math.round(value)));
}

/** 命中一个已有点（返回原表下标与它的值）。 */
export function hitExpressionPoint(args: {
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
    let best: MidiExpressionPoint | null = null;
    let bestDistance = Number.POSITIVE_INFINITY;
    for (const point of matchingPoints(args.events, args.source, args.channel)) {
        const x = secToX(args.view, point.timeSec);
        const y = expressionLaneValueY(args.source, point.value, args.heightPx);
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
