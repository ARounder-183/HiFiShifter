/**
 * MIDI 编辑器工具条的**让位层级表**。
 *
 * # 铁律（沿用 \`toolbarOverflow.ts\` 的文件头）
 *
 * 层级只决定"显不显示"，**不决定"有什么"**。一切随层级变化的东西必须写成
 * \`<ToolbarSlot hideAt / showAt>\`（常挂载、只改 \`display\`），渲染时读 \`tier\`
 * 去决定"渲染不渲染"是禁止的 —— 那会形成自反馈并让控件每帧横跳。
 *
 * # 为什么只有一级
 *
 * 这一级只让位**读数**（"8 个音符 · 已选 3"）。其余每一个槽位都是"每次编辑都可能
 * 用到"的唯一入口：传输、三个工具、网格、控制器行、试听、试听通道。它们一旦被藏起来，
 * 用户就再也找不到（菜单里没有第二份 —— 见 §7 的命令表面）。
 *
 * 宽度预算（zh-CN，见 \`midiToolbarBudget.test.ts\`）：
 *
 * | 级 | 内容 | 合计 |
 * |---|---|---|
 * | 0 | 全部 | ≈474–488px（480px 面板放得下） |
 * | 1 | 读数让位 | ≈378–392px |
 *
 * 日语/韩语的读数更长（"8 ノート · 3 選択"），最坏约 120px，tier 0 会超出 480 约
 * 8px —— 正是读数 \`hideAt = 1\` 兜住的那一格。控制器行按钮只有图标，不受语言影响。
 *
 * # 为什么没有「⋯」
 *
 * 本项目的常规是"高频上按钮、低频进右键菜单与全局菜单栏、动作有快捷键"。
 * 一个把六组命令塞进兜底菜单的「⋯」既不是前两者，也不是后者；它此前出现只是因为
 * §1.1 那个宽度 bug 让宽屏被当成窄屏。删掉它之后，480px 仍放得下全部主控件。
 */

import { slotDisplay, slotVisible, type SlotRange } from "../pianoRoll/toolbarOverflow";

/** 工具条槽位标识。 */
export type MidiToolbarSlotId = "readout";

/**
 * 各槽位的显隐区间。
 *
 * | 级 | 让位内容 | 去向 |
 * |---|---|---|
 * | 0 | 全部显示 | — |
 * | 1 | 读数 | 消失（音符数/选中数仍可从画布与菜单读出） |
 */
export const MIDI_TOOLBAR_SLOTS: Record<MidiToolbarSlotId, SlotRange> = {
    readout: { hideAt: 1, showAt: null },
};

/** 最大让位层级。 */
export const MIDI_TOOLBAR_MAX_TIER = 1;

/** 该槽位在当前层级是否显示。 */
export function midiSlotVisible(slot: MidiToolbarSlotId, tier: number): boolean {
    return slotVisible(MIDI_TOOLBAR_SLOTS[slot], tier);
}

/** 该槽位在当前层级应取的 \`display\`（渲染与测量共用）。 */
export function midiSlotDisplay(slot: MidiToolbarSlotId, tier: number): "none" | "contents" {
    return slotDisplay(MIDI_TOOLBAR_SLOTS[slot], tier);
}

/** 某一层级下可见的槽位集合（测试与调试共用）。 */
export function midiVisibleSlots(tier: number): MidiToolbarSlotId[] {
    return (Object.keys(MIDI_TOOLBAR_SLOTS) as MidiToolbarSlotId[]).filter((slot) =>
        midiSlotVisible(slot, tier),
    );
}
