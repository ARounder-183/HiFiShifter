import { describe, expect, it } from "vitest";

import {
    MIDI_TAKE_LENGTH,
    isTakeLengthAtContent,
    noteContentEndSec,
    resolveTakeLength,
} from "./takeLength";

const notes = (...ends: number[]) => ends.map((endSec) => ({ endSec }));

describe("noteContentEndSec", () => {
    it("空表是 0（不是 -Infinity）", () => {
        expect(noteContentEndSec([])).toBe(0);
    });

    it("取最大末端，忽略非有限值", () => {
        expect(noteContentEndSec(notes(1, 4, 2))).toBe(4);
        expect(noteContentEndSec([{ endSec: Number.NaN }, { endSec: 3 }])).toBe(3);
    });
});

describe("resolveTakeLength", () => {
    it("空内容 + 显式内容长度：保留显式值", () => {
        expect(resolveTakeLength({ explicitLengthSec: 8, notes: [] })).toBe(8);
    });

    it("空内容 + 没有显式值：夹到最小值，而不是 0", () => {
        expect(resolveTakeLength({ explicitLengthSec: 0, notes: [] })).toBe(MIDI_TAKE_LENGTH.min);
    });

    it("音符超出显式内容长度：抬到内容末端", () => {
        expect(resolveTakeLength({ explicitLengthSec: 4, notes: notes(12) })).toBe(12);
    });

    it("显式内容长度超出内容：保留（尾部静音是合法内容）", () => {
        expect(resolveTakeLength({ explicitLengthSec: 16, notes: notes(4) })).toBe(16);
    });

    it("非有限的显式值被当成 0", () => {
        expect(resolveTakeLength({ explicitLengthSec: Number.NaN, notes: notes(3) })).toBe(3);
        expect(resolveTakeLength({ explicitLengthSec: Number.POSITIVE_INFINITY, notes: [] })).toBe(
            MIDI_TAKE_LENGTH.min,
        );
    });

    it("超过上限被夹住", () => {
        expect(resolveTakeLength({ explicitLengthSec: 1e9, notes: [] })).toBe(MIDI_TAKE_LENGTH.max);
    });

    it("低于下限被抬到下限（但内容更长时仍取内容）", () => {
        expect(resolveTakeLength({ explicitLengthSec: 0.001, notes: [] })).toBe(
            MIDI_TAKE_LENGTH.min,
        );
        expect(resolveTakeLength({ explicitLengthSec: 0.001, notes: notes(2) })).toBe(2);
    });

    it("是幂等的：同一个结果再解析一次不变", () => {
        const first = resolveTakeLength({ explicitLengthSec: 4, notes: notes(12) });
        expect(resolveTakeLength({ explicitLengthSec: first, notes: notes(12) })).toBe(first);
    });
});

describe("isTakeLengthAtContent", () => {
    it("相等时为真（含 1e-6 容差）", () => {
        expect(isTakeLengthAtContent({ takeLengthSec: 4, notes: notes(4) })).toBe(true);
        expect(isTakeLengthAtContent({ takeLengthSec: 4.0000001, notes: notes(4) })).toBe(true);
    });

    it("更长时为假（还有尾部留白可收）", () => {
        expect(isTakeLengthAtContent({ takeLengthSec: 8, notes: notes(4) })).toBe(false);
    });
});
