/**
 * 内容长度字段的读数（I82）。
 *
 * 【为什么值得一个纯函数测试】一个时长读数有三种坏法，而且都真实发生过：
 * 裸数字（`0.050` —— 不知道是秒还是小节）、两种写法（`4.000 · 2.1.000`）、
 * 单位跟着主时间单位乱跑（工程切成小节之后，一个"秒"字段显示成小节）。
 * 把读数收成一个函数之后，这三条都能在 node 里断言。
 */
import { describe, expect, it } from "vitest";

import type { TimeUnit } from "../../features/session/sessionTypes";
import { takeLengthFieldLabel } from "./takeLengthField";

const CTX = { bpm: 120, beatsPerBar: 4, grid: "1/16" as const };

const label = (sec: number, unit: TimeUnit, unitSuffix = "s") =>
    takeLengthFieldLabel({ sec, unit, ctx: CTX, unitSuffix });

describe("takeLengthFieldLabel", () => {
    it("秒：裸小数必须补后缀（否则不知道是什么单位）", () => {
        expect(label(4, "seconds")).toBe("4.000 s");
        expect(label(0.05, "seconds")).toBe("0.050 s");
    });

    it("小节 / 时钟：自带层级结构，不补后缀", () => {
        // 2 小节（120 BPM、4/4 ⇒ 2 秒/小节）→ "2.0.000"
        expect(label(4, "barBeats")).toBe("2.0.000");
        expect(label(64, "clock")).toBe("1:4.000");
        expect(label(4, "barBeats")).not.toContain("s");
    });

    it("后缀是本地化的（同一个数在五种语言里换的只是后缀）", () => {
        for (const suffix of ["s", "秒", "초"]) {
            expect(label(4, "seconds", suffix)).toBe("4.000 " + suffix);
        }
    });

    it("0 与 MAX 都不抛，也不出现 NaN", () => {
        for (const sec of [0, 86_400, -5, Number.NaN]) {
            const text = label(sec, "seconds");
            expect(text).not.toContain("NaN");
            expect(text).toMatch(/\d/);
        }
    });
});
