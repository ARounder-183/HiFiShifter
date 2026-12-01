/**
 * 控制器行的**值 ↔ y** 几何（绘制 / 命中 / 手势三处共用）。
 *
 * 此前有三份 6px：`MidiVelocityLane` 的 `LANE_PADDING_PX`、
 * `midiExpressionLayout` 的 `EXPRESSION_LANE_PADDING_PX`、以及面板模型里
 * 力度手势手写的 `laneHeight - 12` / `laneY - 6`。三份常量只要有一份漂移，
 * 用户看到的就是"柱子在这里、点上去却差几像素"。
 *
 * 现在 lane 内边距只有这一个常量，值↔y 只有这两个函数。
 */

/** 上下留白（顶部给满量程、底部给 0）。 */
export const MIDI_LANE_PADDING_PX = 6;

/** 去掉上下留白后的可用高度（恒 ≥ 1，极端高度也不会除零）。 */
export function laneUsableHeight(heightPx: number): number {
    const height = Number.isFinite(heightPx) ? heightPx : 0;
    return Math.max(1, height - MIDI_LANE_PADDING_PX * 2);
}

/** 力度值（0..127）→ y。 */
export function velocityValueToY(value: number, heightPx: number): number {
    const usable = laneUsableHeight(heightPx);
    const clamped = Math.max(0, Math.min(127, Number.isFinite(value) ? value : 0));
    return MIDI_LANE_PADDING_PX + (1 - clamped / 127) * usable;
}

/** y → 力度值（0..127，四舍五入）。 */
export function velocityValueAtY(y: number, heightPx: number): number {
    const usable = laneUsableHeight(heightPx);
    const value =
        127 * (1 - (Math.max(0, Number.isFinite(y) ? y : 0) - MIDI_LANE_PADDING_PX) / usable);
    return Math.max(0, Math.min(127, Math.round(value)));
}
