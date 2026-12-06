/**
 * 框选模式：**普通 / 水平 / 竖直**。
 *
 * 模式是**临时状态**：只活在一次右键拖拽里，手势结束即丢弃，下一次仍从
 * `normal` 开始。不写设置、不进 Redux、不持久化。
 */
import type { MessageKey } from "../../i18n/messages";

export type MarqueeMode = "normal" | "horizontal" | "vertical";

export const MARQUEE_MODE_ORDER = ["normal", "horizontal", "vertical"] as const;

/** 循环到下一个模式：normal → horizontal → vertical → normal。 */
export function nextMarqueeMode(mode: MarqueeMode): MarqueeMode {
    const index = MARQUEE_MODE_ORDER.indexOf(mode);
    return MARQUEE_MODE_ORDER[(index + 1) % MARQUEE_MODE_ORDER.length]!;
}

export function marqueeModeLabelKey(mode: MarqueeMode): MessageKey {
    switch (mode) {
        case "normal":
            return "marquee_mode_normal";
        case "horizontal":
            return "marquee_mode_horizontal";
        case "vertical":
            return "marquee_mode_vertical";
    }
}
