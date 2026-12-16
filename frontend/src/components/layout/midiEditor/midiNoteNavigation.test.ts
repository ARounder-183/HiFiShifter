import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import { midiNoteNavigationOrder, nextMidiNavigationIndex } from "./midiNoteNavigation";

function note(startSec: number, pitch: number, channel = 0): MidiNote {
    return {
        startSec,
        endSec: startSec + 0.5,
        note: pitch,
        velocity: 100,
        channel,
        muted: false,
        releaseVelocity: 0,
    };
}

const NOTES = [note(2, 60), note(0, 72), note(0, 60), note(1, 64), note(0, 60, 3)];

describe("midiNoteNavigationOrder", () => {
    it("按 startSec / pitch / channel / 原下标排序", () => {
        expect(midiNoteNavigationOrder(NOTES)).toEqual([2, 4, 1, 3, 0]);
    });
});

describe("nextMidiNavigationIndex", () => {
    const order = midiNoteNavigationOrder(NOTES);

    it("没有选中时 → 第一枚、← 最后一枚", () => {
        expect(nextMidiNavigationIndex(order, new Set(), 1)).toBe(2);
        expect(nextMidiNavigationIndex(order, new Set(), -1)).toBe(0);
    });

    it("从单枚选中向前 / 向后循环", () => {
        expect(nextMidiNavigationIndex(order, new Set([3]), 1)).toBe(0);
        expect(nextMidiNavigationIndex(order, new Set([3]), -1)).toBe(1);
    });

    it("多选时 → 从排序最后、← 从排序最前继续", () => {
        expect(nextMidiNavigationIndex(order, new Set([1, 3]), 1)).toBe(0);
        expect(nextMidiNavigationIndex(order, new Set([1, 3]), -1)).toBe(4);
    });

    it("空表返回 null", () => {
        expect(nextMidiNavigationIndex([], new Set(), 1)).toBeNull();
    });
});
