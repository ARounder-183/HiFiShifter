/**
 * 增量文本的契约：`值 [±增量]`。
 *
 * 三条断言各自对应一个用户能看见的差别：零增量不出现、符号总是显式、
 * 缺席（悬停态）时只有值。
 */
import { describe, expect, it } from "vitest";

import { formatSignedIntDelta, withDeltaText } from "./deltaText";

describe("formatSignedIntDelta", () => {
    it("正数带加号，负数带减号", () => {
        expect(formatSignedIntDelta(12)).toBe("+12");
        expect(formatSignedIntDelta(-3)).toBe("-3");
    });

    it("四舍五入为 0 时返回 null（含 ±0.4 这种'没动'）", () => {
        expect(formatSignedIntDelta(0)).toBeNull();
        expect(formatSignedIntDelta(0.4)).toBeNull();
        expect(formatSignedIntDelta(-0.4)).toBeNull();
    });

    it("非有限数与缺席都是 null", () => {
        expect(formatSignedIntDelta(Number.NaN)).toBeNull();
        expect(formatSignedIntDelta(Number.POSITIVE_INFINITY)).toBeNull();
        expect(formatSignedIntDelta(null)).toBeNull();
        expect(formatSignedIntDelta(undefined)).toBeNull();
    });

    it("四舍五入到整数（不是截断）", () => {
        expect(formatSignedIntDelta(2.6)).toBe("+3");
        expect(formatSignedIntDelta(-2.6)).toBe("-3");
    });
});

describe("withDeltaText", () => {
    it("有增量时用方括号追加", () => {
        expect(withDeltaText("力度 96", "+12")).toBe("力度 96 [+12]");
    });

    it("没有增量时原样返回（悬停态与'没动'同形）", () => {
        expect(withDeltaText("力度 96", null)).toBe("力度 96");
    });
});
