/**
 * 增量文本：`值 [±增量]` 的**唯一**实现。
 *
 * # 为什么它必须是一个共享原语
 *
 * 拖拽读数有同一个信息结构：**当前值**在前、**本次手势的净位移**在后（方括号里）。
 * 这条写法此前散在淡变浮标里（`fadeTooltipText` 的 `withDelta`），MIDI 力度行要
 * 再写一遍时它就成了第二份 —— 而两份写法只会在"零增量要不要显示"这种细节上分叉
 * （一处显示 `[+0]`、一处不显示），用户看到的是同一个手势在两种面板里说两种话。
 *
 * # 两条规则
 *
 * 1. **零增量不显示**：四舍五入到显示精度之后为 0 的增量返回 `null`。
 *    显示 `[+0]` 只会让人以为功能坏了 —— 他明明看到值没变。
 * 2. **符号总是显式**：正数带 `+`，负数自带 `-`，零不存在（见规则 1）。
 *    增量是一个**位移**，不是绝对值，因此 `12` 与 `+12` 不是同一句话。
 *
 * 增量以**按下点**为基准（不是上一帧），因此拖回起点时它精确归零 —— 这条约定
 * 属于调用方（手势层），这里只负责把它写成文字。
 */

/**
 * 整数增量文本：`+12` / `-3`；四舍五入为 0（或非有限数）时返回 `null`。
 *
 * 【为什么四舍五入而不是截断】-0.4 与 +0.4 都是"没动"：两者都该显示成"没有增量"。
 * 截断会把 -0.4 显示成 `+0`（`Math.trunc(-0.4) === -0`，符号判断随后给出 `+`）。
 */
export function formatSignedIntDelta(delta: number | null | undefined): string | null {
    if (delta === null || delta === undefined || !Number.isFinite(delta)) return null;
    const rounded = Math.round(delta);
    if (rounded === 0) return null;
    return `${rounded > 0 ? "+" : ""}${rounded}`;
}

/** `值[ [±增量]]`：增量缺席时只给值（悬停态）。 */
export function withDeltaText(value: string, delta: string | null): string {
    return delta === null ? value : `${value} [${delta}]`;
}
