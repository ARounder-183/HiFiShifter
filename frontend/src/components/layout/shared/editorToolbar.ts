/**
 * 编辑器面板工具条的**共享外壳**。
 *
 * # 为什么是一个字符串
 *
 * "两个面板的工具条一样高、一样底色"必须由**同一段 class** 保证，而不是两处各写
 * 一遍、再由人眼核对。写两遍时它们迟早会分叉（26px vs 32px、--qt-window vs
 * bg-qt-base），而分叉的表现只是"并排时差 6px"—— 看得见、但没人会想到去搜第二个
 * 高度常量。
 *
 * 消费方：\`ParamToolbar\`（参数编辑器）与 \`MidiEditorToolbar\`（MIDI 音符编辑器）。
 *
 * # 为什么不用 \`AppToolbar\`
 *
 * \`AppToolbar\` 强制 \`--qt-window\` 底色与 \`compact\` 密度上下文，而编辑器面板的
 * 工具条基准是 \`bg-qt-base\` + 桌面密度（24px 按钮 / 14px 图标）。这两个都是
 * \`AppToolbar\` 无法表达的一维，所以编辑器面板绕过它、直接复用它下面的 \`Flex\` 与
 * \`AppIconButton\`。
 *
 * # 逐项说明
 *
 * | 片段 | 作用 |
 * |---|---|
 * | \`h-qt-bar-main\` | 32px，与主工具栏同一档（\`--qt-bar-main\`） |
 * | \`bg-qt-base\` | 面板底色；与内容区的 \`bg-qt-graph-bg\` 拉开一档 |
 * | \`border-b border-qt-border\` | 与下方标尺之间的那条线 |
 * | \`px-2\` | 左右各 8px |
 * | \`shrink-0\` | 面板纵向 flex 里不允许被压扁 |
 * | \`overflow-hidden\` | 放不下时裁切而不是把行撑宽（让位由层级表负责） |
 * | \`whitespace-nowrap\` | 标签绝不逐字折行（折行是"最丑的降级"） |
 *
 * 【不要加 \`overflow-x: auto\`】按 CSS 规范，\`overflow-x: auto\` 会把 \`overflow-y\`
 * 计算成 \`auto\`，于是这个容器变成**裁剪上下文** —— 工具条里的下拉与气泡会被切掉，
 * 而且横向滚动条会吃掉 10px 高度（32px 里放不下 24px 按钮）。
 */
export const EDITOR_TOOLBAR_CLASS =
    "h-qt-bar-main bg-qt-base border-b border-qt-border px-2 shrink-0 overflow-hidden whitespace-nowrap";

/**
 * 工具条内控件之间的间距（Radix space token，`"1"` = 4px）。
 *
 * 【为什么它是一个常量而不是两处各写一遍】S-14 现场看到的就是"两个面板的按钮间距
 * 不一样"：MIDI 侧为了把 11 个槽位塞进 480px 用了 4px，参数编辑器用的是 8px。
 * 并排停靠时两排按钮的中心线因此错开 —— 看得见，但没人会想到去搜第二个间距。
 *
 * 取 4px（而不是 8px）：让位预算按 4px 实测过（MIDI 工具条最小内容宽 482px），
 * 而参数编辑器的控件更少，收紧一档只是更紧凑，不会溢出。
 */
export const EDITOR_TOOLBAR_GAP = "1" as const;
