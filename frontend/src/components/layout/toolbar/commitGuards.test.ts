import { describe, expect, test } from "vitest";
import { numericCommitChanged } from "./commitGuards";

describe("numeric commit guard", () => {
    test("equal values never create an edit or undo step", () => {
        expect(numericCommitChanged(120, 120)).toBe(false);
        expect(numericCommitChanged(120, 120.0000000001)).toBe(false);
        expect(numericCommitChanged(3 / 4, 0.75)).toBe(false);
    });
    test("changed finite values commit", () => {
        expect(numericCommitChanged(120, 121)).toBe(true);
        expect(numericCommitChanged(4, 3)).toBe(true);
    });
    test("invalid values never commit", () => {
        expect(numericCommitChanged(120, Number.NaN)).toBe(false);
        expect(numericCommitChanged(Number.NaN, 120)).toBe(false);
    });
});
