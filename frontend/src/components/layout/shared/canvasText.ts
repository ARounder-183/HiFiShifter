/**
 * 画布文字的**唯一出口**：字体串、测量、省略。
 *
 * # 为什么必须只有一处
 *
 * MIDI 卷帘曾经把 `ctx.font` 写成 `"10px system-ui, sans-serif"`（两处）。用户在
 * 外观设置里换成自己的字体后，时间轴与参数编辑器的文字都跟着变，只有 MIDI 不变 ——
 * 一眼就能看出"这块是拼上去的"。字体必须来自 `useAppTheme().fontFamily`，而这里
 * 是把它拼成 CSS font 简写的唯一地方。
 *
 * 测量与省略复用时间轴已经在用的 `measureTextWidth` / `ellipsizeClipNameToWidth`
 * （同一个 canvas 测量上下文、同一套无 DOM 兜底），因此"画多宽"与"量多宽"不会分叉。
 */

import { measureTextWidth } from "../timeline/runtime/timelineCanvasStyle";

/** 音符内文字 / 琴键音名的字号（与参数编辑器的轴刻度同一档）。 */
export const CANVAS_TEXT_SIZE_PX = 10;

/**
 * 拼一段 CSS font 简写。
 *
 * @param fontFamily 用户选择的字体族（`useAppTheme().fontFamily`）。
 * @param sizePx 字号。
 * @param weight 字重（C 音名用 bold）。
 */
export function canvasFont(
    fontFamily: string,
    sizePx: number = CANVAS_TEXT_SIZE_PX,
    weight: "normal" | "bold" = "normal",
): string {
    const family = fontFamily.trim() || "sans-serif";
    const size = Number.isFinite(sizePx) && sizePx > 0 ? sizePx : CANVAS_TEXT_SIZE_PX;
    return `${weight === "bold" ? "bold " : ""}${size}px ${family}`;
}

/** 测量宽度（与 `canvasFont` 同一字号/字体）。 */
export function measureCanvasText(
    text: string,
    fontFamily: string,
    sizePx: number = CANVAS_TEXT_SIZE_PX,
): number {
    return measureTextWidth(text, `${sizePx}px`, fontFamily);
}

/**
 * 按可用宽度截断并补省略号。
 *
 * 【为什么不直接调 `ellipsizeClipNameToWidth`】那个函数内部按 clip 名的字号
 * （12px）测量；MIDI 音符文字是 10px，用它会把每个名字多截掉一两个字符。二分
 * 逻辑与它同构，只是测量口径换成这里的字号。
 */
export function ellipsizeCanvasText(
    text: string,
    availableWidthPx: number,
    fontFamily: string,
    sizePx: number = CANVAS_TEXT_SIZE_PX,
): string {
    if (!(availableWidthPx > 0)) return "";
    if (measureCanvasText(text, fontFamily, sizePx) <= availableWidthPx) return text;
    const suffix = "...";
    if (measureCanvasText(suffix, fontFamily, sizePx) > availableWidthPx) return "";
    let low = 0;
    let high = text.length;
    while (low < high) {
        const mid = Math.ceil((low + high) / 2);
        const candidate = `${text.slice(0, mid)}${suffix}`;
        if (measureCanvasText(candidate, fontFamily, sizePx) <= availableWidthPx) low = mid;
        else high = mid - 1;
    }
    return low > 0 ? `${text.slice(0, low)}${suffix}` : "";
}
