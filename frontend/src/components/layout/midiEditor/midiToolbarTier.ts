/**
 * 工具条的**让位档位**（纯函数，node 可测）。
 *
 * 【为什么需要让位】实测最小内容宽：482px（无状态片）/ 510px（一枚状态片），而面板
 * 声明的最小宽度是 480px —— 也就是说在声明的最小宽度下工具条**已经排不下**。
 * 没有策略时不是"按钮被挤出去"，而是"源下拉被压到读不出片段名"（控件被 flex 压扁），
 * 两种都不可接受。
 *
 * 【为什么只有两级】三级以上时每一级都要单独验证"这一级少了什么、还能不能完成任务"，
 * 而面板宽度是连续的 —— 档位越多，边界越多，越容易在某个宽度上出现"两级都不对"的
 * 空档。两级刚好覆盖"能全放"与"放不下"两种现实。
 */

/** 让位档位。0 = 全显示；1 = 紧凑（源收起名字）；2 = 槽 5–10 进「⋯」。 */
export type MidiToolbarTier = 0 | 1 | 2;

/** 档位阈值（工具条**可用宽**，不是窗口宽）。 */
export const MIDI_TOOLBAR_TIER_WIDTHS = { full: 640, compact: 520 } as const;

/**
 * 由可用宽算档位。
 *
 * 【为什么 `<= 0` 归到 0 档】0 表示"还没量到"（首帧、jsdom、面板正在挂载）。此时把槽位
 * 收进「⋯」会让用户在第一次布局完成前看到一屏被藏起来的控件，而下一帧又全部弹回来。
 * 未量到就**不让位** —— 宁可挤一点，也不要闪。
 */
export function resolveMidiToolbarTier(availableWidthPx: number): MidiToolbarTier {
    if (!Number.isFinite(availableWidthPx) || availableWidthPx <= 0) return 0;
    if (availableWidthPx >= MIDI_TOOLBAR_TIER_WIDTHS.full) return 0;
    if (availableWidthPx >= MIDI_TOOLBAR_TIER_WIDTHS.compact) return 1;
    return 2;
}
