import { describe, expect, it } from "vitest";

import { midiCursorFor, type MidiCursorInput } from "./midiCursor";

function input(overrides: Partial<MidiCursorInput> = {}): MidiCursorInput {
    return {
        hit: null,
        dragging: false,
        overVelocityBar: false,
        canWrite: true,
        ...overrides,
    };
}

describe("midiCursorFor", () => {
    it("空白且可写 = crosshair（左键按下即画）", () => {
        expect(midiCursorFor(input())).toBe("crosshair");
    });

    it("音符主体 move、左右缘 ew-resize", () => {
        expect(midiCursorFor(input({ hit: { edge: null } }))).toBe("move");
        expect(midiCursorFor(input({ hit: { edge: "left" } }))).toBe("ew-resize");
        expect(midiCursorFor(input({ hit: { edge: "right" } }))).toBe("ew-resize");
    });

    it("擦除修饰键 = not-allowed（按下会删，不是移动）", () => {
        expect(midiCursorFor(input({ eraseModifier: true, hit: { edge: null } }))).toBe(
            "not-allowed",
        );
        expect(midiCursorFor(input({ eraseModifier: true }))).toBe("not-allowed");
    });

    it("拖动中一律 grabbing（优先于一切）", () => {
        expect(midiCursorFor(input({ dragging: true }))).toBe("grabbing");
        expect(midiCursorFor(input({ dragging: true, overVelocityBar: true }))).toBe("grabbing");
        expect(midiCursorFor(input({ dragging: true, eraseModifier: true }))).toBe("grabbing");
    });

    it("力度柱上 ns-resize", () => {
        expect(midiCursorFor(input({ overVelocityBar: true }))).toBe("ns-resize");
    });

    it("只读恒为 default（不承诺做不到的动作）", () => {
        expect(midiCursorFor(input({ canWrite: false, hit: { edge: "left" } }))).toBe("default");
        expect(midiCursorFor(input({ canWrite: false }))).toBe("default");
        expect(midiCursorFor(input({ canWrite: false, overVelocityBar: true }))).toBe("default");
    });
});
