/**
 * `resolveMidiToolbarTier` 的边界。
 *
 * 只钉四件事：两个阈值的**两侧**，以及"没量到"不许让位。
 */
import { describe, expect, it } from "vitest";

import { MIDI_TOOLBAR_TIER_WIDTHS, resolveMidiToolbarTier } from "./midiToolbarTier";

describe("resolveMidiToolbarTier", () => {
    it("阈值两侧各自落在正确档位", () => {
        expect(resolveMidiToolbarTier(MIDI_TOOLBAR_TIER_WIDTHS.full)).toBe(0);
        expect(resolveMidiToolbarTier(MIDI_TOOLBAR_TIER_WIDTHS.full - 1)).toBe(1);
        expect(resolveMidiToolbarTier(MIDI_TOOLBAR_TIER_WIDTHS.compact)).toBe(1);
        expect(resolveMidiToolbarTier(MIDI_TOOLBAR_TIER_WIDTHS.compact - 1)).toBe(2);
    });

    it("没有量到宽度时不让位（0 / 负 / NaN）", () => {
        expect(resolveMidiToolbarTier(0)).toBe(0);
        expect(resolveMidiToolbarTier(-10)).toBe(0);
        expect(resolveMidiToolbarTier(Number.NaN)).toBe(0);
        expect(resolveMidiToolbarTier(Number.POSITIVE_INFINITY)).toBe(0);
    });
});
