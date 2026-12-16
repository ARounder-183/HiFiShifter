/**
 * 时间轴框选的**纯合并规则**（共享算术的薄封装）。
 *
 * 框选手势本体由内核宿主实现（`kernel/interaction/boxSelection.ts`）。这里只保留
 * "框选结果如何并入现有多选"的规则函数。
 *
 * 【为什么是薄封装而不是自己算一遍】这条规则与 MIDI 音符框选是同一道题（旧集合 +
 * 命中集 + 合并方式 ⇒ 结果集）。两边各写一份，就会出现"时间轴 Ctrl 框选是翻转、
 * MIDI 是替换"这种只有并排用才发现的差异。真正的算术在
 * `features/selection/marqueeSelection.mergeMarqueeIds`，这里只做参数改名。
 *
 * 注意：右键框选**刻意不做吸附、也不显示吸附高亮** —— 它是 Clip 框选
 * 手势，不与时间轴网格/候选直接交互（吸附仅服务于移动/编辑类拖拽）。
 */
import { mergeMarqueeIds } from "../../../features/selection/marqueeSelection";

export function computeTimelineRectSelection(params: {
    selectionBeforeDrag: string[];
    selectedInRect: string[];
    primaryModifierPressedAtStart: boolean;
}): string[] {
    return [
        ...mergeMarqueeIds({
            origin: params.selectionBeforeDrag,
            hits: params.selectedInRect,
            mode: params.primaryModifierPressedAtStart ? "toggle" : "replace",
        }),
    ];
}
