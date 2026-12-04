/**
 * 有界放大原语。
 *
 * 【为什么值得单独测】它是"主线程上永不终止的循环"这一类的唯一出口。测的不是
 * "函数能算对"，而是**退化入参下它一定会返回** —— 因为那种情况在旧写法里就是
 * 一次 42 秒、无法打断的卡死（见 `loopBudget` 的模块文档）。
 */
import { afterEach, describe, expect, it } from "vitest";

import {
    MAX_DOUBLINGS,
    growStepUntilSpacing,
    reportLoopGuard,
    resetLoopGuardReportsForTests,
} from "./loopBudget";

afterEach(() => resetLoopGuardReportsForTests());

describe("growStepUntilSpacing", () => {
    it("把步长放大到间距达标为止", () => {
        // 1 拍 = 0.1 px，要 8 px ⇒ 需要 80 拍 ⇒ 2 的幂到 128。
        expect(growStepUntilSpacing({ step: 1, unit: 0.1, target: 8, label: "t" })).toBe(128);
    });

    it("已经达标时一次都不放大", () => {
        expect(growStepUntilSpacing({ step: 4, unit: 10, target: 8, label: "t" })).toBe(4);
    });

    it("退化步长回落到 1e-9，而不是原地不动", () => {
        // 1e-9 起翻倍到 >= 8 需要 2^33，所以结果不是整数 8，而是"刚好达标"的那个值。
        for (const bad of [0, Number.NaN, -3]) {
            const step = growStepUntilSpacing({ step: bad, unit: 1, target: 8, label: "t" });
            expect(step).toBeGreaterThanOrEqual(8);
            expect(step).toBeLessThan(16);
        }
    });

    /**
     * 这一组就是旧写法**永不返回**的输入。
     *
     * `while (step * unit < target) step *= 2` 在 `unit <= 0` 时乘积恒为 0 或
     * `-Infinity`，条件永远成立。断言"返回了"本身就是全部内容。
     */
    it("unit 非正 / 非有限时立刻返回（旧写法在这里永不终止）", () => {
        expect(growStepUntilSpacing({ step: 1, unit: 0, target: 8, label: "t" })).toBe(1);
        expect(growStepUntilSpacing({ step: 1, unit: -1, target: 8, label: "t" })).toBe(1);
        expect(growStepUntilSpacing({ step: 1, unit: Number.NaN, target: 8, label: "t" })).toBe(1);
        expect(growStepUntilSpacing({ step: 1, unit: 1, target: Number.NaN, label: "t" })).toBe(1);
    });

    it("放大次数有硬上限：极端 unit 下也不会无限翻倍", () => {
        const step = growStepUntilSpacing({ step: 1, unit: 1e-300, target: 8, label: "t" });
        expect(step).toBe(2 ** MAX_DOUBLINGS);
    });
});

describe("reportLoopGuard", () => {
    it("不抛错（它是观测设施，不能把被观测者弄崩）", () => {
        expect(() => reportLoopGuard("t", { a: 1 })).not.toThrow();
    });
});
