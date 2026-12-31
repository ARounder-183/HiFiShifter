/**
 * 参数编辑器钢琴轴的**唯一**音高 → y 投影。
 *
 * 时间轴预览用 clip 归一化音域，参数编辑器预览用绝对音高。两者共享的只有
 * "音高 N 的中心是 N + 0.5"这一条约定；把它写成纯函数，sceneBuilders 与
 * MIDI 背景层就不会各写一份公式。
 */

/** 把值夹进区间。 */
function clamp(value: number, min: number, max: number): number {
    return Math.max(min, Math.min(max, value));
}

/**
 * 绝对音高值 → 画布 y。
 *
 * @param value 连续音高（调用方传 `pitch + 0.5` 表示"第 pitch 行的中心"）。
 * @param center 视口中心的连续音高。
 * @param span 视口覆盖的半音数。
 * @param heightPx 画布高度。
 */
export function pitchValueToY(
    value: number,
    center: number,
    span: number,
    heightPx: number,
): number {
    const height = Math.max(1, Number.isFinite(heightPx) ? heightPx : 1);
    const safeSpan = clamp(Number.isFinite(span) ? span : 1, 1e-6, 127);
    const safeCenter = Number.isFinite(center) ? center : 60;
    const min = clamp(safeCenter - safeSpan / 2, 0, 127 - safeSpan);
    const t = (clamp(Number.isFinite(value) ? value : 0, 0, 127) - min) / safeSpan;
    return (1 - t) * height;
}
