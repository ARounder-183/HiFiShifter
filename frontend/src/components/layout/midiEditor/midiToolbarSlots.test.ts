/**
 * MIDI 编辑器工具条的让位层级表（单测）。
 *
 * 钉住三件事：
 *
 * 1. 每一级的可见集合与层级表一致；
 * 2. DOM 结构在各级完全相同（只改 \`display\`）—— 这是"不出现逐帧横跳"的结构前提；
 * 3. **没有「⋯」**：工具条不存在"把命令收进兜底菜单"这一级。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_TOOLBAR_MAX_TIER,
    MIDI_TOOLBAR_SLOTS,
    midiSlotDisplay,
    midiSlotVisible,
    midiVisibleSlots,
    type MidiToolbarSlotId,
} from "./midiToolbarSlots";

const ALL_SLOTS = Object.keys(MIDI_TOOLBAR_SLOTS) as MidiToolbarSlotId[];

describe("让位层级表", () => {
    it("只有读数一个槽位参与让位", () => {
        expect(ALL_SLOTS).toEqual(["readout"]);
        expect(MIDI_TOOLBAR_MAX_TIER).toBe(1);
    });

    it("第 0 级全部显示，第 1 级读数让位", () => {
        expect(midiVisibleSlots(0)).toEqual(["readout"]);
        expect(midiVisibleSlots(1)).toEqual([]);
    });

    it("没有「更多命令」这种兜底槽位", () => {
        expect(ALL_SLOTS).not.toContain("overflow");
        expect(midiVisibleSlots(MIDI_TOOLBAR_MAX_TIER)).not.toContain("overflow");
    });

    it("让位是单调的：升一级不会让某个槽位重新出现", () => {
        for (const slot of ALL_SLOTS) {
            const before = midiSlotVisible(slot, 0);
            const after = midiSlotVisible(slot, MIDI_TOOLBAR_MAX_TIER);
            expect(before && !after, slot).toBe(true);
        }
    });

    it("display 只有 contents / none 两种取值（结构不变，只改显隐）", () => {
        for (const slot of ALL_SLOTS) {
            for (let tier = -1; tier <= MIDI_TOOLBAR_MAX_TIER; tier += 1) {
                expect(["contents", "none"]).toContain(midiSlotDisplay(slot, tier));
            }
        }
    });

    it("负数层级（菜单副本）下全部可见", () => {
        for (const slot of ALL_SLOTS) {
            expect(midiSlotVisible(slot, -1), slot).toBe(true);
        }
    });
});
