/**
 * 单位换算：音乐单位 ↔ 秒。
 *
 * 这一层很薄，但它存在的理由是"提交值永远是单位的原生值"（I32）—— 换算只在
 * 使用点发生，于是 Tempo Map 变了，历史值也不会漂。
 */
import { describe, expect, it } from "vitest";

import { formatSecondsHint, percentOfStepToSec, secToPercentOfStep } from "./unitSpec";

describe("formatSecondsHint", () => {
    it("小于 1 秒用毫秒（辅助读数，不是提交值）", () => {
        expect(formatSecondsHint(0.133)).toBe("≈ 133 ms");
        expect(formatSecondsHint(0.01)).toBe("≈ 10 ms");
    });

    it("1 秒及以上用秒", () => {
        expect(formatSecondsHint(1.5)).toBe("≈ 1.50 s");
    });

    it("非法 / 负值折成 0", () => {
        expect(formatSecondsHint(Number.NaN)).toBe("≈ 0 ms");
        expect(formatSecondsHint(-1)).toBe("≈ 0 ms");
    });
});

describe("percentOfStepToSec", () => {
    it("15% 的 1/16（0.125s）是 18.75ms", () => {
        expect(percentOfStepToSec(15, 0.125)).toBeCloseTo(0.01875, 9);
    });

    it("100% 就是一格", () => {
        expect(percentOfStepToSec(100, 0.5)).toBeCloseTo(0.5, 9);
    });

    it("0% / 非法值 ⇒ 0", () => {
        expect(percentOfStepToSec(0, 0.5)).toBe(0);
        expect(percentOfStepToSec(Number.NaN, 0.5)).toBe(0);
        expect(percentOfStepToSec(50, Number.NaN)).toBe(0);
    });
});

describe("secToPercentOfStep", () => {
    it("与 percentOfStepToSec 互逆", () => {
        const sec = percentOfStepToSec(30, 0.25);
        expect(secToPercentOfStep(sec, 0.25)).toBeCloseTo(30, 6);
    });

    it("步长非法 ⇒ 0（不除 0）", () => {
        expect(secToPercentOfStep(0.1, 0)).toBe(0);
    });

    it("结果夹在 0..100", () => {
        expect(secToPercentOfStep(10, 0.1)).toBe(100);
    });
});
