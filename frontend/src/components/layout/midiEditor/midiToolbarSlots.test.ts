/**
 * 工具条让位层级表的单测。
 *
 * 钉住两件事：**每一级的可见集合与层级表一致**，以及**DOM 结构在各级完全相同**
 * （只改 `display`）。后者是"不出现逐帧横跳"的结构前提 —— 一旦某级少渲染一个
 * 元素，测量就变成自反馈（见 `toolbarOverflow` 模块头的铁律）。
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
    it("第 0 级显示除「⋯」以外的全部槽位", () => {
        const visible = midiVisibleSlots(0);
        expect(visible).not.toContain("overflow");
        expect(visible).toContain("grid");
        expect(visible).toContain("lane");
        expect(visible).toContain("channel");
        expect(visible).toContain("readout");
        expect(visible).toContain("tools");
        expect(visible).toContain("follow");
    });

    it("「⋯」从第 4 级起出现", () => {
        expect(midiSlotVisible("overflow", 3)).toBe(false);
        expect(midiSlotVisible("overflow", 4)).toBe(true);
        expect(midiSlotVisible("overflow", MIDI_TOOLBAR_MAX_TIER)).toBe(true);
    });

    it("读数最先让位，通道最后让位", () => {
        expect(midiSlotVisible("readout", 1)).toBe(false);
        expect(midiSlotVisible("channel", 5)).toBe(true);
        expect(midiSlotVisible("channel", 6)).toBe(false);
    });

    it("三个工具与「跟随」永不让位", () => {
        for (let tier = 0; tier <= MIDI_TOOLBAR_MAX_TIER; tier += 1) {
            expect(midiSlotVisible("tools", tier), `tier=${tier}`).toBe(true);
            expect(midiSlotVisible("follow", tier), `tier=${tier}`).toBe(true);
        }
    });

    it("让位是单调的：升一级不会让某个槽位重新出现", () => {
        for (const slot of ALL_SLOTS) {
            let seen = midiSlotVisible(slot, 0);
            for (let tier = 1; tier <= MIDI_TOOLBAR_MAX_TIER; tier += 1) {
                const now = midiSlotVisible(slot, tier);
                if (seen && !now) seen = false;
                // 只允许"显示 → 隐藏"或"隐藏 → 显示"单向一次（overflow 是唯一的反向槽位）
                if (slot !== "overflow") {
                    expect(now && !seen && tier > 1, `${slot} 在 tier=${tier} 重新出现`).toBe(
                        false,
                    );
                }
            }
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

    it("最窄一级仍有工具、跟随与「⋯」三个锚点", () => {
        const visible = midiVisibleSlots(MIDI_TOOLBAR_MAX_TIER);
        expect(visible).toContain("tools");
        expect(visible).toContain("follow");
        expect(visible).toContain("overflow");
        expect(visible).not.toContain("grid");
        expect(visible).not.toContain("lane");
        expect(visible).not.toContain("channel");
    });
});
