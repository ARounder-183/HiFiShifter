/**
 * 时间轴 MIDI 身份 chip：几何、命中区与"看到的 = 可点的"。
 *
 * 报告 4 的核心不是"徽标短一点"，而是**它是控件**：16×14 的视觉盒 + 20×18 的
 * 命中区（四周各 2px slop）。命中区小于视觉盒，用户就会点在"看起来是按钮"
 * 的边缘上而什么都不发生。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_CHIP_HEIGHT_PX,
    MIDI_CHIP_HIT_SLOP_PX,
    MIDI_CHIP_WIDTH_PX,
    hitMidiChip,
    midiChipBars,
    midiChipGeometry,
    type MidiChipStyle,
} from "./clipMidiChip";

const STYLE: MidiChipStyle = {
    showIdentityBadge: true,
    identityBadgeOffsetX: 40,
    identityBadgeOffsetY: 3,
    identityBadgeWidth: MIDI_CHIP_WIDTH_PX,
    identityBadgeHeight: MIDI_CHIP_HEIGHT_PX,
};

describe("midiChipGeometry", () => {
    it("尺寸就是 16×14（不再是 26/30 的文字胶囊）", () => {
        const chip = midiChipGeometry(STYLE);
        expect(chip.width).toBe(16);
        expect(chip.height).toBe(14);
        expect(chip.visible).toBe(true);
    });

    it("不可见时 width 为 0 且 visible=false", () => {
        const chip = midiChipGeometry({ ...STYLE, showIdentityBadge: false });
        expect(chip.visible).toBe(false);
        expect(hitMidiChip({ ...STYLE, showIdentityBadge: false }, 45, 8)).toBe(false);
    });
});

describe("hitMidiChip", () => {
    const slop = MIDI_CHIP_HIT_SLOP_PX;

    it("视觉盒内命中", () => {
        expect(hitMidiChip(STYLE, 40, 3)).toBe(true);
        expect(hitMidiChip(STYLE, 40 + 16, 3 + 14)).toBe(true);
        expect(hitMidiChip(STYLE, 48, 10)).toBe(true);
    });

    it("外扩 2px 仍命中（20×18 命中区）", () => {
        expect(hitMidiChip(STYLE, 40 - slop, 3 - slop)).toBe(true);
        expect(hitMidiChip(STYLE, 40 + 16 + slop, 3 + 14 + slop)).toBe(true);
    });

    it("超出 2px 不命中", () => {
        expect(hitMidiChip(STYLE, 40 - slop - 0.5, 10)).toBe(false);
        expect(hitMidiChip(STYLE, 40 + 16 + slop + 0.5, 10)).toBe(false);
        expect(hitMidiChip(STYLE, 48, 3 - slop - 0.5)).toBe(false);
        expect(hitMidiChip(STYLE, 48, 3 + 14 + slop + 0.5)).toBe(false);
    });
});

describe("midiChipBars", () => {
    const chip = midiChipGeometry(STYLE);

    it("三段竖条，全部落在 chip 内", () => {
        const bars = midiChipBars(chip, "midiNotes");
        expect(bars).toHaveLength(3);
        for (const bar of bars) {
            expect(bar.x).toBeGreaterThanOrEqual(chip.x);
            expect(bar.x + bar.width).toBeLessThanOrEqual(chip.x + chip.width);
            expect(bar.y).toBeGreaterThanOrEqual(chip.y);
            expect(bar.y + bar.height).toBeLessThanOrEqual(chip.y + chip.height);
        }
    });

    it("音高参考画成断开的键（两段 / 根）", () => {
        expect(midiChipBars(chip, "midiPitchReference")).toHaveLength(6);
    });
});
