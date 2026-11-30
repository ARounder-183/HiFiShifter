/**
 * MIDI 卷帘的**滚轮分类**（纯函数）。
 *
 * # 为什么不是又一份"修饰键 → 动作"表
 *
 * 本项目已经有一份完整的滚轮解析（wheelGesture.ts 的 getParamEditorWheelAction /
 * getTimelineWheelAction），但两者的默认语义与卷帘不同：
 *
 * - 时间轴 / 参数编辑器：**无修饰键滚轮 = 横向缩放**（REAPER 的默认手感）；
 * - MIDI 卷帘：音高域有 128 行，**无修饰键滚轮必须纵向滚动** —— 否则用户没有任何
 *   办法上下看音符，那比"缩放不方便"严重得多。
 *
 * 因此卷帘只借用那套体系的**判据**（modifier.* 绑定 + isModifierActive），
 * 不借用它的**兜底**（无命中时它总会返回一个动作；这里返回 null，把滚轮交还原生
 * 滚动容器）。
 *
 * # 顺序即优先级
 *
 * 1. horizontalZoom —— 横向缩放（锚定指针下的时间）
 * 2. verticalZoom —— 纵向缩放（锚定指针下的音高）
 * 3. scrollHorizontal —— 横向滚动
 * 4. scrollVertical —— 纵向滚动
 * 5. 都没有 → null（不 preventDefault，让原生 scroller 走）
 *
 * 【为什么"无绑定"不等于"命中"】modifier.horizontalZoom 的出厂绑定是"无"
 * （时间轴用它表达"无修饰键滚轮"）。若卷帘也把"无"当成命中，无修饰键滚轮就会变成
 * 横向缩放 —— 与第 1 段说的"纵向滚动是刚需"直接冲突。因此这里**只认真正的修饰键**：
 * 用户想给横向缩放一个滚轮入口时，在键位设置里绑一个修饰键即可。
 *
 * # 当前出厂绑定下的实际手感
 *
 * | 输入 | 行为 |
 * |---|---|
 * | 无修饰键 | 纵向滚动（原生） |
 * | Ctrl / ⌘ | 纵向缩放（modifier.pianoRollVerticalZoom，与参数编辑器同一个绑定） |
 * | Shift | 横向滚动（modifier.scrollHorizontal） |
 * | Alt | 纵向滚动（modifier.scrollVertical） |
 * | 横向缩放 | 默认无滚轮入口；可用标尺 Ctrl+滚轮、+ / -、缩放至片段 |
 */

import type { Keybinding } from "../../../features/keybindings/types";
import { isModifierActive } from "../../../features/keybindings/keybindingsSlice";

/** 一次滚轮手势在卷帘里的语义。 */
export type MidiWheelIntent =
    "horizontal-zoom" | "vertical-zoom" | "horizontal-scroll" | "vertical-scroll";

/** 卷帘消费的四个修饰键绑定（全部来自键位设置，不硬编码 Ctrl/Alt/Shift）。 */
export interface MidiWheelBindings {
    readonly horizontalZoom: Keybinding | null;
    readonly verticalZoom: Keybinding | null;
    readonly scrollHorizontal: Keybinding | null;
    readonly scrollVertical: Keybinding | null;
}

/** 判定所需的事件形状（原生 WheelEvent 天然满足；测试可构造）。 */
export interface MidiWheelEventLike {
    readonly ctrlKey: boolean;
    readonly shiftKey: boolean;
    readonly altKey: boolean;
    readonly metaKey?: boolean;
}

/**
 * 分类一次滚轮手势。
 *
 * @returns 语义；没有任何绑定命中时返回 null（调用方**不得** preventDefault）。
 */
export function classifyMidiWheel(
    event: MidiWheelEventLike,
    bindings: MidiWheelBindings,
): MidiWheelIntent | null {
    if (bindings.horizontalZoom && isModifierActive(bindings.horizontalZoom, event)) {
        return "horizontal-zoom";
    }
    if (bindings.verticalZoom && isModifierActive(bindings.verticalZoom, event)) {
        return "vertical-zoom";
    }
    if (bindings.scrollHorizontal && isModifierActive(bindings.scrollHorizontal, event)) {
        return "horizontal-scroll";
    }
    if (bindings.scrollVertical && isModifierActive(bindings.scrollVertical, event)) {
        return "vertical-scroll";
    }
    return null;
}

/**
 * 一次滚轮手势的**有效位移**（CSS px）。
 *
 * 【为什么横向优先看 deltaX】触摸板横向滑动只给 deltaX；鼠标的倾斜滚轮也是。
 * 两者都应当只滚横向。竖向滚动的位移取 deltaY（触摸板纵向滑动的唯一来源）。
 */
export function wheelDeltaFor(
    intent: MidiWheelIntent,
    event: { readonly deltaX: number; readonly deltaY: number },
): number {
    if (intent === "horizontal-scroll") {
        return Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY;
    }
    return event.deltaY;
}

/**
 * 缩放倍数（一次滚轮 = 一档）。
 *
 * 【为什么是 1.15 而不是按 deltaY 连续缩放】鼠标滚轮一格的 deltaY 在 100–120 之间
 * 跳变，触摸板又是连续的小值。按 deltaY 连续缩放会让同一台机器上的"一格"时快时慢；
 * 按方向给固定档位则与参数编辑器的滚轮缩放同手感。
 */
export function wheelZoomFactor(
    intent: MidiWheelIntent,
    event: { readonly deltaY: number },
): number {
    const zoomIn = event.deltaY < 0;
    const step = intent === "vertical-zoom" ? 1.12 : 1.15;
    return zoomIn ? step : 1 / step;
}
