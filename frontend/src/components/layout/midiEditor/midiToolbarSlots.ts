/**
 * MIDI 编辑器工具条的**让位层级表**。
 *
 * # 铁律（沿用 `toolbarOverflow.ts` 的文件头）
 *
 * 层级只决定"显不显示"，**不决定"有什么"**。一切随层级变化的东西必须写成
 * `<ToolbarSlot hideAt / showAt>`（常挂载、只改 `display`），渲染时读 `tier`
 * 去决定"渲染不渲染"是禁止的 —— 那会形成自反馈并让控件每帧横跳。
 *
 * # 为什么 MIDI 编辑器的层级表比参数编辑器短
 *
 * 参数编辑器有 12 级，因为它把"静态枚举参数 + 参数药丸整排"搬进了菜单（那里
 * 每一组都是唯一入口）。MIDI 编辑器的工具条只有 9 个槽位，其中 4 个是**视图开关**
 * （跟随 / lane / 通道 / ⋯），宽度压力小得多。层级表因此只到第 6 级：
 * 再往下右簇只剩「⋯」，左簇只剩三个工具，已经没有可让的东西。
 */

import { slotDisplay, slotVisible, type SlotRange } from "../pianoRoll/toolbarOverflow";

/** 工具条槽位标识。 */
export type MidiToolbarSlotId =
    | "readout"
    | "grid"
    | "tools"
    | "follow"
    | "lane"
    | "laneLabel"
    | "channel"
    | "channelLabel"
    | "overflow";

/**
 * 各槽位的显隐区间。
 *
 * | 级 | 让位内容 | 去向 |
 * |---|---|---|
 * | 0 | 全部显示 | — |
 * | 1 | 读数文本 | 消失（信息在 ⋯ 菜单顶部） |
 * | 2 | 通道槽位的文字标签 | 只留图标 |
 * | 3 | lane 槽位的文字标签 | 只留下拉箭头 |
 * | 4 | 网格槽位 | 搬进 ⋯ 菜单（子菜单） |
 * | 5 | lane 槽位 | 搬进 ⋯ 菜单 |
 * | 6 | 通道槽位 | 搬进 ⋯ 菜单 |
 */
export const MIDI_TOOLBAR_SLOTS: Record<MidiToolbarSlotId, SlotRange> = {
    readout: { hideAt: 1, showAt: null },
    channelLabel: { hideAt: 2, showAt: null },
    laneLabel: { hideAt: 3, showAt: null },
    grid: { hideAt: 4, showAt: null },
    lane: { hideAt: 5, showAt: null },
    channel: { hideAt: 6, showAt: null },
    tools: { hideAt: null, showAt: null },
    follow: { hideAt: null, showAt: null },
    // 「⋯」是唯一**反向**的槽位：前 3 级没有东西可收，多一个按钮只是白占宽度。
    // 它必须常挂载并由槽位控制显隐，否则测量到的就是"另一个页面"。
    overflow: { hideAt: null, showAt: 4 },
};

/** 最大让位层级。 */
export const MIDI_TOOLBAR_MAX_TIER = 6;

/** 该槽位在当前层级是否显示。 */
export function midiSlotVisible(slot: MidiToolbarSlotId, tier: number): boolean {
    return slotVisible(MIDI_TOOLBAR_SLOTS[slot], tier);
}

/** 该槽位在当前层级应取的 `display`（渲染与测量共用）。 */
export function midiSlotDisplay(slot: MidiToolbarSlotId, tier: number): "none" | "contents" {
    return slotDisplay(MIDI_TOOLBAR_SLOTS[slot], tier);
}

/** 某一层级下可见的槽位集合（测试与「⋯」菜单排布共用）。 */
export function midiVisibleSlots(tier: number): MidiToolbarSlotId[] {
    return (Object.keys(MIDI_TOOLBAR_SLOTS) as MidiToolbarSlotId[]).filter((slot) =>
        midiSlotVisible(slot, tier),
    );
}
