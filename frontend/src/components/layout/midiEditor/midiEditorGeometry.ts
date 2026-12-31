/**
 * MIDI 编辑器的**空间契约**：行栈最多吃掉多少，卷帘永远拿到多少。
 *
 * # 为什么需要一份契约
 *
 * 编辑器此前从来没有声明过「这块面板里谁让谁」。于是「打开它」的结果由三个互不
 * 相干的数决定：停靠系统的分割比例、面板注册表里的 `minHeight: 220`、以及行栈
 * 默认的 96px。实测（1440×900，未最大化）：面板 296px、标尺 69px、底部滚动条 8px
 * —— 可分配高度只剩 219px，而四条控制器行按默认高度要 384px。
 *
 * 这不是某个数写错了，而是**没有一处代码回答过「行栈与卷帘怎么分」**。
 *
 * # 契约只有一条：卷帘是主体，行栈是附属
 *
 * `LANE_MAX_SHARE = 0.4` ⇒ 可分配高度里卷帘永远拿到至少 `1 / (1 + 0.4) ≈ 71%`。
 * 默认布局（面板 296px）因此是「卷帘 157px ≈ 13 行 + 行栈 62px」—— 13 行足够画
 * 一条旋律；而没有上限时那 219px 会被四条 96px 的行吃光，卷帘剩 0。
 *
 * # 为什么契约里**没有**「面板至少 420px」
 *
 * 它曾经有。2026-12-09 的版本从"20 行 × 12px"反解出 `MIN_PANEL = 420`，打开时
 * 面板低于这个高度就 `toggleMaximizeActive` 一次 —— 理由是「打开就该能用」。
 *
 * 那个决定是错的，而且错的不是数字：停靠系统的最大化是**把整棵布局树换成当前
 * 窗体**，也就是**把时间轴从工作区里拿掉**。本产品是人声编辑工具，时间轴是主
 * 表面，MIDI 编辑器是副表面；为了让副表面好看而关掉主表面，等于用一次双击（或
 * 一次 .mid 导入）打断用户手上正在做的人声编辑。
 *
 * 而且它修的是一个**已经不存在**的问题：行栈预算落地之后，296px 的面板已经能
 * 给出 13 行卷帘（见上）。真正吃掉空间的从来不是「面板太矮」，是「行栈没有上限」。
 *
 * 现在的规矩是：**编辑器适应它拿到的空间，从不向布局索取尺寸**。用户想要更大，
 * 就自己拉分割线、或点标题栏的最大化 —— 那是他的动作，不是打开面板的副作用。
 */

import { midiLaneHeightBudget } from "../../../features/midiEditor/lanes";

/** 行栈总高不得超过**卷帘**高度的这一比例（I301）。 */
export const MIDI_LANE_MAX_SHARE = 0.4;

export interface MidiLaneStackBudgetArgs {
    /** 面板总高（CSS px）。 */
    readonly panelHeightPx: number;
    /** 标尺 + 底部自绘滚动条占掉的高度（行栈与卷帘之外的那一段）。 */
    readonly chromePx: number;
}

/**
 * 行栈可用的高度上限。
 *
 * # 为什么是一个**固定点解**而不是 `available × share`
 *
 * I301 的判据是 `stack ≤ roll × share`，而 `roll = available − stack` ——
 * 卷帘的高度**依赖**行栈。直接用 `available × share` 会让不等式两边同时被减，
 * 结果恒不成立（面板 420 时 available 343 ⇒ 预算 137，于是卷帘 206，
 * 而 `206 × 0.4 = 82 < 137`）。
 *
 * 代入求解：`stack ≤ share × (available − stack)` ⇒ `stack ≤ available × share / (1 + share)`。
 * 这个解与「先定卷帘再算行栈」是同一件事，只是**不需要**先量卷帘 ——
 * 因此没有反馈环（量卷帘 → 改行栈 → 卷帘变 → 再量）。
 *
 * # 它只是**上限**
 *
 * 用户配的四条 320px 的行远大于预算，`fitMidiLaneHeights` 会按比例压。
 * 反过来，面板小到 `laneCount × tight` 都放不下时，那条渲染下限优先 ——
 * 溢出会被父层裁掉，那是更糟的失败（见 `MIDI_LANE_HEIGHT.tight`）。
 */
export function laneStackBudget(args: MidiLaneStackBudgetArgs): number {
    /*
     * 「可用高度」仍然只有一份定义（`midiLaneHeightBudget` = 面板 − chrome）：
     * 本函数在它之上解一次固定点，而不是把 `panel − chrome` 再写一遍。
     */
    const available = midiLaneHeightBudget(args.panelHeightPx, args.chromePx);
    return Math.max(0, Math.floor((available * MIDI_LANE_MAX_SHARE) / (1 + MIDI_LANE_MAX_SHARE)));
}

/**
 * 行栈占掉 `stackPx` 之后，卷帘还剩多少高。
 *
 * 【为什么参数是"可分配高度"而不是面板高度】调用点（行栈高度的 hook）手上只有
 * `midiLaneHeightBudget(panel, chrome)` 的结果；再让它传一次 panel + chrome
 * 等于把"扣 chrome"这件事做两遍。
 */
export function rollHeightAfter(availablePx: number, stackPx: number): number {
    const available = Number.isFinite(availablePx) ? Math.max(0, availablePx) : 0;
    const stack = Number.isFinite(stackPx) ? Math.max(0, stackPx) : 0;
    return Math.max(0, available - stack);
}

/**
 * I301 是否成立。
 *
 * 【谁在用】`useMidiLaneStackHeight` 每次重算预算时顺手算一次，结果写进
 * `data-hs-midi-lane-budget` —— 浏览器验收据此断言"四条行没有把卷帘吃掉"，
 * 而**不需要**在脚本里把 0.4 再写一遍（两份 0.4 就是两个判据）。
 */
export function laneStackFitsRoll(availablePx: number, stackPx: number): boolean {
    const roll = rollHeightAfter(availablePx, stackPx);
    const stack = Number.isFinite(stackPx) ? Math.max(0, stackPx) : 0;
    return stack <= roll * MIDI_LANE_MAX_SHARE + 0.5;
}
