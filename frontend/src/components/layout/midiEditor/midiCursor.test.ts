import { describe, expect, it } from "vitest";

import { midiCursorFor, type MidiCursorInput } from "./midiCursor";

function input(overrides: Partial<MidiCursorInput> = {}): MidiCursorInput {
    return {
        tool: "select",
        hit: null,
        dragging: false,
        overVelocityBar: false,
        canWrite: true,
        ...overrides,
    };
}

describe("midiCursorFor", () => {
    it("选择工具：主体 move、左右缘 ew-resize、空白 default", () => {
        expect(midiCursorFor(input({ hit: { edge: null } }))).toBe("move");
        expect(midiCursorFor(input({ hit: { edge: "left" } }))).toBe("ew-resize");
        expect(midiCursorFor(input({ hit: { edge: "right" } }))).toBe("ew-resize");
        expect(midiCursorFor(input())).toBe("default");
    });

    it("绘制工具恒为 crosshair", () => {
        expect(midiCursorFor(input({ tool: "draw" }))).toBe("crosshair");
        expect(midiCursorFor(input({ tool: "draw", hit: { edge: "left" } }))).toBe("crosshair");
    });

    it("擦除工具：命中 pointer、空白 default", () => {
        expect(midiCursorFor(input({ tool: "erase", hit: { edge: null } }))).toBe("pointer");
        expect(midiCursorFor(input({ tool: "erase" }))).toBe("default");
    });

    it("拖动中一律 grabbing（优先于工具）", () => {
        expect(midiCursorFor(input({ dragging: true, tool: "draw" }))).toBe("grabbing");
        expect(midiCursorFor(input({ dragging: true, overVelocityBar: true }))).toBe("grabbing");
    });

    it("力度柱上 ns-resize", () => {
        expect(midiCursorFor(input({ overVelocityBar: true }))).toBe("ns-resize");
    });

    it("只读恒为 default（不承诺做不到的动作）", () => {
        expect(midiCursorFor(input({ canWrite: false, hit: { edge: "left" } }))).toBe("default");
        expect(midiCursorFor(input({ canWrite: false, tool: "draw" }))).toBe("default");
        expect(midiCursorFor(input({ canWrite: false, overVelocityBar: true }))).toBe("default");
    });
});
