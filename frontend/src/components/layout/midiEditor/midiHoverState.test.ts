/**
 * 悬停状态机的边界。
 *
 * 这些用例对应一条真实缺陷：从音符移到空白之后描边不消失 —— 因为"清读数"与
 * "清下标"曾经是两条互不负责的路径。这里把每条路径都折成同一个答案。
 */
import { describe, expect, it } from "vitest";

import { MIDI_NO_HOVER, reconcileMidiHoverIndex, resolveMidiHoverIndex } from "./midiHoverState";

describe("resolveMidiHoverIndex", () => {
    it("命中音符 ⇒ 返回它的下标", () => {
        expect(resolveMidiHoverIndex({ hitIndex: 3, noteCount: 10, gestureActive: false })).toBe(3);
    });

    it("落在空白 ⇒ -1", () => {
        expect(resolveMidiHoverIndex({ hitIndex: null, noteCount: 10, gestureActive: false })).toBe(
            MIDI_NO_HOVER,
        );
    });

    it("手势期间一律 -1（即使命中了）", () => {
        expect(resolveMidiHoverIndex({ hitIndex: 2, noteCount: 10, gestureActive: true })).toBe(
            MIDI_NO_HOVER,
        );
    });

    it("越界 / 非整数下标 ⇒ -1（快照变短后的残留）", () => {
        expect(resolveMidiHoverIndex({ hitIndex: 10, noteCount: 10, gestureActive: false })).toBe(
            MIDI_NO_HOVER,
        );
        expect(resolveMidiHoverIndex({ hitIndex: -2, noteCount: 10, gestureActive: false })).toBe(
            MIDI_NO_HOVER,
        );
        expect(resolveMidiHoverIndex({ hitIndex: 1.5, noteCount: 10, gestureActive: false })).toBe(
            MIDI_NO_HOVER,
        );
    });

    it("空表 ⇒ -1", () => {
        expect(resolveMidiHoverIndex({ hitIndex: 0, noteCount: 0, gestureActive: false })).toBe(
            MIDI_NO_HOVER,
        );
    });
});

describe("reconcileMidiHoverIndex", () => {
    it("仍然合法就保持（表没变时不该无缘无故清掉）", () => {
        expect(reconcileMidiHoverIndex(4, 10)).toBe(4);
    });

    it("表变短后越界 ⇒ -1", () => {
        expect(reconcileMidiHoverIndex(4, 3)).toBe(MIDI_NO_HOVER);
    });

    it("本来就是 -1 ⇒ 仍是 -1", () => {
        expect(reconcileMidiHoverIndex(MIDI_NO_HOVER, 10)).toBe(MIDI_NO_HOVER);
    });
});
