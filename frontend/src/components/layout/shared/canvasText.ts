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

/** 省略结果的缓存上限（条）。一次 1000 枚音符的卷帘稳态只需要几百条。 */
const ELLIPSIZE_CACHE_LIMIT = 2048;

/**
 * (字体 | 字号 | 可用宽 | 原文) → 省略结果。
 *
 * 【为什么必须有界】无界缓存等于把每个缩放档位的每个音符都留一份，长会话里会
 * 持续增长。2048 条覆盖"当前视口 + 最近几次缩放"绰绰有余。
 */
const ellipsizeCache = new Map<string, string>();

/**
 * 把可用宽量化到 0.5 CSS 像素。
 *
 * 【为什么】缩放拖动时 `box.width - 10` 每帧都可能差 0.03px；不量化会让缓存
 * 每帧全部 miss，缓存反而变成纯粹的分配开销。半像素远细于肉眼可辨的省略位置。
 */
function quantizeWidth(px: number): number {
    return Math.round(px * 2) / 2;
}

/** 清空省略缓存（单测用；运行时没有调用点）。 */
export function clearCanvasTextCache(): void {
    ellipsizeCache.clear();
}

/**
 * 按可用宽度截断并补省略号。
 *
 * 【为什么不直接调 `ellipsizeClipNameToWidth`】那个函数内部按 clip 名的字号
 * （12px）测量；MIDI 音符文字是 10px，用它会把每个名字多截掉一两个字符。二分
 * 逻辑与它同构，只是测量口径换成这里的字号。
 *
 * 【为什么带 LRU】卷帘在低缩放下每帧对每枚音符调用一次本函数；1000 枚 × 60fps
 * 的 `measureText` 是可见的抖动。同一枚音符在同一缩放下的省略结果是稳定的，
 * 缓存命中即返回，稳态零测量。
 */
export function ellipsizeCanvasText(
    text: string,
    availableWidthPx: number,
    fontFamily: string,
    sizePx: number = CANVAS_TEXT_SIZE_PX,
): string {
    if (!(availableWidthPx > 0)) return "";
    const width = quantizeWidth(availableWidthPx);
    const key = fontFamily + "|" + sizePx + "|" + width + "|" + text;
    const cached = ellipsizeCache.get(key);
    if (cached !== undefined) {
        // LRU：命中即移到队尾（Map 的插入顺序就是淘汰顺序）。
        ellipsizeCache.delete(key);
        ellipsizeCache.set(key, cached);
        return cached;
    }
    const result = ellipsizeUncached(text, width, fontFamily, sizePx);
    ellipsizeCache.set(key, result);
    if (ellipsizeCache.size > ELLIPSIZE_CACHE_LIMIT) {
        const oldest = ellipsizeCache.keys().next().value;
        if (oldest !== undefined) ellipsizeCache.delete(oldest);
    }
    return result;
}

/** 真正的二分截断（缓存未命中时才走这里）。 */
function ellipsizeUncached(
    text: string,
    availableWidthPx: number,
    fontFamily: string,
    sizePx: number,
): string {
    if (measureCanvasText(text, fontFamily, sizePx) <= availableWidthPx) return text;
    const suffix = "...";
    if (measureCanvasText(suffix, fontFamily, sizePx) > availableWidthPx) return "";
    let low = 0;
    let high = text.length;
    while (low < high) {
        const mid = Math.ceil((low + high) / 2);
        const candidate = text.slice(0, mid) + suffix;
        if (measureCanvasText(candidate, fontFamily, sizePx) <= availableWidthPx) low = mid;
        else high = mid - 1;
    }
    return low > 0 ? text.slice(0, low) + suffix : "";
}
