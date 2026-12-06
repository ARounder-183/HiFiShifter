/**
 * 档位表的两条性质：**单调**与**没有空档**。
 *
 * 【为什么值得单独钉】让位表是"哪个宽度收走哪个控件"的唯一真源。它一旦写错，
 * 表现是"某个宽度下某个命令没有按钮、也没有菜单" —— 而这在 jsdom 里量不出来
 * （没有排版引擎），只能从表本身断言。
 */
import { describe, expect, it } from "vitest";

import { MIDI_TOOLBAR_MAX_TIER, MIDI_TOOLBAR_TIERS } from "./midiToolbarSlots";

/** 参与让位的槽位（「⋯」是反向槽位，不在此列）。 */
const HIDING_SLOTS = [
    MIDI_TOOLBAR_TIERS.sourceName,
    MIDI_TOOLBAR_TIERS.transportLocate,
    MIDI_TOOLBAR_TIERS.grid,
    MIDI_TOOLBAR_TIERS.noteLength,
    MIDI_TOOLBAR_TIERS.snap,
    MIDI_TOOLBAR_TIERS.laneStack,
    MIDI_TOOLBAR_TIERS.pitchSource,
    MIDI_TOOLBAR_TIERS.preview,
    MIDI_TOOLBAR_TIERS.channel,
    MIDI_TOOLBAR_TIERS.settings,
];

describe("MIDI_TOOLBAR_TIERS", () => {
    it("层级单调不降：越靠右的槽位越晚让位", () => {
        for (let index = 1; index < HIDING_SLOTS.length; index += 1) {
            expect(HIDING_SLOTS[index]).toBeGreaterThanOrEqual(HIDING_SLOTS[index - 1]);
        }
    });

    it("每一级都落在合法范围内", () => {
        for (const tier of HIDING_SLOTS) {
            expect(tier).toBeGreaterThanOrEqual(1);
            expect(tier).toBeLessThanOrEqual(MIDI_TOOLBAR_MAX_TIER);
        }
    });

    it("没有空档：「⋯」与第一个让位槽位同级", () => {
        /*
         * 第 4 级收走定位键与源的名字形态 —— 从这一级开始行里第一次出现"某个命令没有
         * 按钮"。若「⋯」到第 5 级才出现，第 4 级就是空档：命令消失了，收容它的菜单还
         * 不存在。
         */
        expect(MIDI_TOOLBAR_TIERS.overflowShowAt).toBe(
            Math.min(MIDI_TOOLBAR_TIERS.transportLocate, MIDI_TOOLBAR_TIERS.sourceName),
        );
    });

    it("音高来源排在试听之前：内容属性比低频开关更常看（D-09）", () => {
        expect(MIDI_TOOLBAR_TIERS.pitchSource).toBeGreaterThan(MIDI_TOOLBAR_TIERS.laneStack);
        expect(MIDI_TOOLBAR_TIERS.pitchSource).toBeLessThan(MIDI_TOOLBAR_TIERS.preview);
        // 它在菜单栏与右键菜单里都有第二个入口，因此可以先于试听让位。
        expect(MIDI_TOOLBAR_TIERS.pitchSource).toBeLessThan(MIDI_TOOLBAR_TIERS.channel);
    });

    it("最大级之后只剩「永不让位」的槽位（播放 / 停止 / 源图标 / 状态片 / 新建）", () => {
        // 「⋯」必须活到最大级，否则最后一档没有收容处。
        expect(MIDI_TOOLBAR_TIERS.overflowShowAt).toBeLessThanOrEqual(MIDI_TOOLBAR_MAX_TIER);
        // 设置是最后一个让位的槽位：它到最大级才走。
        expect(MIDI_TOOLBAR_TIERS.settings).toBe(MIDI_TOOLBAR_MAX_TIER);
    });
});
