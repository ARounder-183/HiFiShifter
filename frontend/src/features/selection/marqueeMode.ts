/**
 * 框选模式：**普通 / 水平 / 竖直**。
 *
 * 模式是**临时状态**：只活在一次右键拖拽里，手势结束即丢弃，下一次仍从
 * `normal` 开始。不写设置、不进 Redux、不持久化。
 *
 * # 提示符号只有一套
 *
 * 时间轴与 MIDI 卷帘共用同一个 `marqueeModeGlyph`：普通框选不显示任何符号，
 * 水平框选显示 `↔`，竖直框选显示 `↕`。两个表面不再各自维护文案键 ——
 * 文案会把"框的方向"变成需要翻译的句子，而这句话在框上根本读不完。
 */

export type MarqueeMode = "normal" | "horizontal" | "vertical";

export const MARQUEE_MODE_ORDER = ["normal", "horizontal", "vertical"] as const;

/** 循环到下一个模式：normal → horizontal → vertical → normal。 */
export function nextMarqueeMode(mode: MarqueeMode): MarqueeMode {
    const index = MARQUEE_MODE_ORDER.indexOf(mode);
    return MARQUEE_MODE_ORDER[(index + 1) % MARQUEE_MODE_ORDER.length]!;
}

/**
 * 框选提示符号（时间轴与 MIDI 卷帘唯一的视觉语言）。
 *
 * 普通框选返回空串：框本身已经说明了一切，再放一个"矩形"标签只会挡住内容。
 */
export function marqueeModeGlyph(mode: MarqueeMode): string {
    switch (mode) {
        case "normal":
            return "";
        case "horizontal":
            return "↔";
        case "vertical":
            return "↕";
    }
}
