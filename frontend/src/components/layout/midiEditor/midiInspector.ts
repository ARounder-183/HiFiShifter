/**
 * 卷帘右轨（音符检查器）的几何常量。
 *
 * # 为什么抽成常量
 *
 * "检查器占多宽"此前在两处各写了一遍字符串字面量：
 * `MidiEditorArea` 把它塞进 CSS 变量 `--midi-inspector-w`，
 * `MidiNoteInspectorRail` 再把它写成 `width` 的兜底值。两份字面量必须逐字符
 * 相同，否则"检查器打开时竖直滚动条左移"就会错位 —— 而错位只在某个屏幕宽度下
 * 才看得见，代码评审根本抓不住。
 *
 * 抽成一个常量之后，调用方只剩一种写法：引用它。测试再钉住它的**语义**
 * （相对宽度上限 + 百分比兜底），任何人改数值都得先想清楚这两条。
 *
 * # 为什么是 `min(300px, 70%)`
 *
 * - `300px`：字段是"标签 + 输入框"两列，低于 300px 标签就开始折行；
 * - `70%`：面板本身可以被拖到 480px 宽，此时 300px 已经占去六成，再宽就把
 *   卷帘挤没了。用 `min()` 让窄面板自动退让，而不是写死 `300px` 后靠
 *   `overflow` 遮住卷帘。
 */

/**
 * 检查器右轨的宽度（CSS `width` 值）。
 *
 * 卷帘容器把它写进 `--midi-inspector-w`，右轨自己用它作兜底；竖直滚动条的
 * 左偏移读同一个变量，因此三者永远一致。
 */
export const MIDI_INSPECTOR_WIDTH_CSS = "min(300px, 70%)";

/**
 * 面板宽度达到这个值时检查器**默认打开**。
 *
 * 【为什么不是永远打开】480px 宽的面板里 300px 的右轨会把画布压到 180px ——
 * 用户打开编辑器看到的是一列字段而不是音符。窄面板把它当覆盖式抽屉、默认关闭，
 * 用户点开关仍能打开（开关永远可见）。
 */
export const MIDI_INSPECTOR_AUTO_OPEN_PX = 720;

/**
 * 右轨的四个**页签**。
 *
 * 【为什么是四页而不是两页】两页时「来源」只能挤在工具条上、把事件列表塞进
 * 「片段」页底部 —— 于是"这条 take 的来源是什么"与"某枚音符在哪儿"共用一条
 * 滚动条。四页之后每页只回答一个问题：
 *
 * | 页 | 回答 |
 * |---|---|
 * | `note` | 这枚音符是什么 |
 * | `clip` | 这条片段是什么（长度 / 源窗 / 速率 / 统计） |
 * | `source` | 这条 take 的来源规则是什么 |
 * | `list` | 我找不到的那枚音符在哪 |
 *
 * 【为什么只读的内容也住进来】「片段信息」与「事件列表」曾经各是一个模态对话框，
 * 而它们回答的都是"这条 take 是什么"—— 用户要一边看画布一边读它（I304）。
 */
export type MidiInspectorTab = "note" | "clip" | "source" | "list";

/** 页签条上的顺序（也是 `aria` 顺序）。 */
export const MIDI_INSPECTOR_TABS: readonly MidiInspectorTab[] = ["note", "clip", "source", "list"];

/** 页签条的高度（与行带头部同档）。 */
export const MIDI_INSPECTOR_TAB_STRIP_PX = 24;

/** 页签文案的词典键（页签条与手册读同一份）。 */
export const MIDI_INSPECTOR_TAB_LABELS = {
    note: "midi_inspector_tab_note",
    clip: "midi_inspector_tab_clip",
    source: "midi_inspector_tab_source",
    list: "midi_inspector_tab_list",
} as const satisfies Record<MidiInspectorTab, string>;
