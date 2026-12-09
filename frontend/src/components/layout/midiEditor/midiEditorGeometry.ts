/**
 * MIDI 编辑器的**空间契约**：它需要多大，以及行栈最多能吃掉多少。
 *
 * # 为什么需要一份契约
 *
 * 编辑器此前从来没有声明过自己需要多大。于是「打开它」这件事的结果由三个互不
 * 相干的数决定：停靠系统的分割比例、面板注册表里的 `minHeight: 220`、以及
 * 行栈默认的 96px。实测（1440×900，未最大化）：面板 296px、标尺 69px、底部滚动条
 * 8px —— **卷帘只剩 90px**，而同一块面板里的力度行有 96px。也就是说：
 *
 * > 打开 MIDI 编辑器，你看到的是一块 7 行半高的卷帘，而它下面那条力度行比它还高。
 *
 * 这不是某个数写错了，而是**没有一处代码回答过「这个编辑器需要多大」**。本模块
 * 就是那个答案，而且它是纯常量 + 纯函数：能在 node 里被断言，也能被门禁逐条核对。
 *
 * # 三个数之间的关系（不是三个独立的魔法值）
 *
 * `MIN_ROLL` 是「20 行 × 12px 行高」—— 那是画一条旋律的最低可读量。
 * `LANE_MAX_SHARE` 是「行栈是卷帘的附属，不是它的邻居」—— 40% 让卷帘永远拿到
 * 至少 `1 / (1 + 0.4) ≈ 71%` 的可分配高度。
 * `MIN_PANEL` 由前两者**反解**出来，而不是另拍一个数：
 *
 * ```text
 * available = panel − chrome = roll + stack,  stack ≤ roll × share
 * ⇒ roll ≥ available / (1 + share) ⇒ panel ≥ chrome + MIN_ROLL × (1 + share)
 * ```
 *
 * 取 chrome = 77（标尺 69 + 底部滚动条 8）、share = 0.4、MIN_ROLL = 240：
 * `77 + 240 × 1.4 = 413`，向上取整到 420（20 的倍数，让默认行高的整除数不出小数）。
 * **所以 420 不是选的，是算出来的。**
 *
 * # 为什么「低于 420 就最大化」而不是「把面板撑到 420」
 *
 * 撑面板要改分割比例，而那会永久改写用户排好的布局；最大化是**一次性**的
 * （见 `openMidiEditor` 与 I311），用户还原之后分毫不动。
 */

import { midiLaneHeightBudget } from "../../../features/midiEditor/lanes";

/**
 * 行栈与卷帘之外的那一段：标尺（含 tempo 行）69 + 底部自绘滚动条 8。
 *
 * 【为什么它在这里而不是各自算】它是 `MIN_PANEL` 反解式里的常数。散在
 * `MidiEditorArea` 里写成 `rulerHeight + PARAM_EDITOR_BOTTOM_BAR_PX` 时，
 * 那句算术回答的是"扣多少"，而这里要回答的是"面板至少多高" —— 两件事共用
 * 同一个数，就必须共用同一个符号。
 */
export const MIDI_EDITOR_CHROME_PX = 77;

/** 卷帘可视绘图区的最小高度（20 行 × 12px 行高）。 */
export const MIDI_EDITOR_MIN_ROLL_PX = 240;

/** 行栈总高不得超过**卷帘**高度的这一比例（I301）。 */
export const MIDI_LANE_MAX_SHARE = 0.4;

/**
 * 打开编辑器时，面板低于这个高度就自动最大化一次。
 *
 * 见模块头：`chrome + MIN_ROLL × (1 + LANE_MAX_SHARE)` 向上取整到 20 的倍数。
 */
export const MIDI_EDITOR_MIN_PANEL_PX =
    Math.ceil((MIDI_EDITOR_CHROME_PX + MIDI_EDITOR_MIN_ROLL_PX * (1 + MIDI_LANE_MAX_SHARE)) / 20) *
    20;

/**
 * 面板高到需要自动最大化吗。
 *
 * 非有限值 / 非正数一律回答 `false`：那意味着「量不到」（例如面板还没挂载、
 * 或者在没有 DOM 的环境里跑纯模型测试）。量不到就不动布局 —— 抢布局比少给
 * 一点空间更糟。
 */
export function needsMaximize(panelHeightPx: number): boolean {
    if (!Number.isFinite(panelHeightPx) || panelHeightPx <= 0) return false;
    return panelHeightPx < MIDI_EDITOR_MIN_PANEL_PX;
}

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
