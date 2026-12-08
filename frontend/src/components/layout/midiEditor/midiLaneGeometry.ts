import { clampNoteVelocity } from "../../../features/midiEditor/clamps";
/**
 * 控制器行的**值 ↔ y** 几何（绘制 / 命中 / 手势三处共用）。
 *
 * 此前有三份 6px：`MidiVelocityLane` 的 `LANE_PADDING_PX`、
 * `midiExpressionLayout` 的 `EXPRESSION_LANE_PADDING_PX`、以及面板模型里
 * 力度手势手写的 `laneHeight - 12` / `laneY - 6`。三份常量只要有一份漂移，
 * 用户看到的就是"柱子在这里、点上去却差几像素"。
 *
 * 现在 lane 内边距只有这一个常量，值↔y 只有这两个函数。
 *
 * # 绝对还是相对：一条判据
 *
 * **当抓取点不编码被拖对象的那个值时，拖拽必须是相对的。**
 *
 * 力度柱是 3px 宽、0..值 高的一块矩形，抓取点可以在柱身**任意高度** —— 那个高度
 * 不编码任何值，所以"把指针高度当成目标力度"会让柱子一按下就跳（抓中部 = 跳到一半）。
 * 反过来，控制器点是一个 1px 的方点，点的 y **就是**它的值；力度斜坡的起点高度
 * **就是**起点值；内容长度手柄的 x **就是**长度 —— 这三者必须继续绝对。
 *
 * 因此本模块同时提供两组几何：
 *
 * | 组 | 函数 | 用途 |
 * |---|---|---|
 * | 值 ↔ y | `velocityValueToY` / `velocityValueAtY` | 绝对手势（斜坡 / 画笔 / 命中） |
 * | y → 增量 | `velocityDeltaAtY` / `velocityFineDeltaAtY` | 相对手势（力度柱拖动） |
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
    const clamped = clampNoteVelocity(Number.isFinite(value) ? value : 0);
    return MIDI_LANE_PADDING_PX + (1 - clamped / 127) * usable;
}

/** y → 力度值（0..127，四舍五入）。 */
export function velocityValueAtY(y: number, heightPx: number): number {
    const usable = laneUsableHeight(heightPx);
    const value =
        127 * (1 - (Math.max(0, Number.isFinite(y) ? y : 0) - MIDI_LANE_PADDING_PX) / usable);
    return clampNoteVelocity(value);
}

/**
 * 精细模式的步长：**固定 4 CSS px = 1 力度**。
 *
 * 【为什么是固定像素而不是"半速"】精细调整的意义是"我能数得清我改了几个单位"。
 * 按行高比例缩放的"半速"在 96px 行里仍然是 0.75 力度/px —— 用户依然数不清。
 * 固定 4px 之后，满量程 127 需要 508px（比任何一行都长），因此精细模式**永远
 * 够不到两端** —— 这正是"精细"的定义：它是用来微调的，不是用来扫全量程的。
 */
export const MIDI_VELOCITY_FINE_PX_PER_UNIT = 4;

/**
 * 两个 y 之间的力度增量（浮点，向上为正）。
 *
 * 【为什么返回浮点】增量在一帧里可能只有 1.2 个力度；四舍五入属于**写值**那一侧
 * （逐枚夹取时统一取整），不在这里丢精度 —— 否则 0.6 + 0.6 会在两次移动里各自
 * 变成 1 和 1（合计 2），而一次移动 1.2 却变成 1。
 *
 * 【为什么参数是两个 y 而不是"指针 y + 高度"】相对手势的基准是**按下点**，不是
 * 上一帧、也不是某个锚点。函数签名把"从哪到哪"写在类型里，调用方就不可能漏掉
 * 起点（那正是旧实现让柱子跳变的原因：它只传了指针 y）。
 */
export function velocityDeltaAtY(fromY: number, toY: number, heightPx: number): number {
    const usable = laneUsableHeight(heightPx);
    const from = Number.isFinite(fromY) ? fromY : 0;
    const to = Number.isFinite(toY) ? toY : 0;
    return ((from - to) / usable) * 127;
}

/** 精细模式下的力度增量（`MIDI_VELOCITY_FINE_PX_PER_UNIT` 像素 = 1 力度）。 */
export function velocityFineDeltaAtY(fromY: number, toY: number): number {
    const from = Number.isFinite(fromY) ? fromY : 0;
    const to = Number.isFinite(toY) ? toY : 0;
    return (from - to) / MIDI_VELOCITY_FINE_PX_PER_UNIT;
}
