import { describe, expect, it } from "vitest";

import {
    consumedSourceInterval,
    isSourceBeyondWindow,
    midiItemEndSourceSec,
    midiLoopCycleSec,
    projectToSource,
    resolveMidiItemWindow,
    sourceToProject,
    sourceToProjectClamped,
} from "./itemWindow";

const base = {
    startSec: 10,
    lengthSec: 2,
    sourceStartSec: 2,
    sourceEndSec: 6,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
    loopPeriodSec: null,
} as const;

describe("resolveMidiItemWindow", () => {
    it("正放只读 sourceStart + length × rate（陈旧 sourceEnd 不参与）", () => {
        const window = resolveMidiItemWindow({ ...base, sourceEndSec: 99, playbackRate: 2 });
        expect(window.sourceStartSec).toBe(2);
        expect(window.sourceEndSec).toBe(6);
        expect(window.sourceSpanSec).toBe(4);
        expect(window.projectStartSec).toBe(10);
        expect(window.projectLengthSec).toBe(2);
    });

    it("倒放从 sourceEnd 向左展开", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, playbackRate: 0.5 });
        expect(window.sourceStartSec).toBe(5);
        expect(window.sourceEndSec).toBe(6);
    });

    it("Loop 原样使用存储窗口", () => {
        const window = resolveMidiItemWindow({ ...base, loopEnabled: true, lengthSec: 20 });
        expect(window.sourceStartSec).toBe(2);
        expect(window.sourceEndSec).toBe(6);
        expect(window.sourceSpanSec).toBe(4);
    });

    it("非法 rate / length 有确定兜底", () => {
        const window = resolveMidiItemWindow({
            ...base,
            playbackRate: Number.NaN,
            lengthSec: Number.NaN,
        });
        expect(window.playbackRate).toBe(1);
        expect(window.projectLengthSec).toBe(0);
        expect(window.sourceEndSec).toBe(2);
    });
});

describe("窗口双向投影", () => {
    it("正放 / 工程起点不为 0", () => {
        const window = resolveMidiItemWindow({ ...base, playbackRate: 2 });
        expect(sourceToProject(window, 4)).toBe(11);
        expect(projectToSource(window, 11)).toBe(4);
        expect(sourceToProject(window, 1.999)).toBeNull();
    });

    it("倒放从右端量起", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, lengthSec: 2 });
        expect(sourceToProject(window, 6)).toBe(10);
        expect(projectToSource(window, 11)).toBe(5);
    });

    it("Loop 在窗口内回绕", () => {
        const window = resolveMidiItemWindow({
            ...base,
            loopEnabled: true,
            loopPeriodSec: 2,
            lengthSec: 5,
        });
        expect(sourceToProject(window, 2)).toBe(10);
        // 周期 2 秒：源 4 的偏移也是 2 ⇒ 折回 0 ⇒ 与源 2 落在同一个工程时刻。
        expect(sourceToProject(window, 4)).toBe(10);
        expect(sourceToProject(window, 3)).toBe(11);
        expect(projectToSource(window, 11)).toBe(3);
    });

    it("窗口前后的判定同源", () => {
        const window = resolveMidiItemWindow(base);
        expect(isSourceBeyondWindow({ startSec: 1, endSec: 3 }, window)).toEqual({
            start: true,
            end: false,
        });
        expect(isSourceBeyondWindow({ startSec: 3, endSec: 7 }, window)).toEqual({
            start: false,
            end: true,
        });
        // 正放窗口是 [2, 2 + 2 × 1) = [2, 4)：`base.sourceEndSec` 是陈旧字段，不参与。
        expect(isSourceBeyondWindow({ startSec: 2, endSec: 4 }, window)).toEqual({
            start: false,
            end: false,
        });
    });
});

/*
 * ★ I23：片段末端在源域**只有一个数**。
 *
 * 旧实现有四个答案（边界层 / 末端手柄 / 消费窗口 / 收口到内容），它们在正放非 Loop
 * 上恰好一致，在倒放上全部反了边，在 Loop 上全部无意义。这三组用例钉的是
 * "三模式 × 两个长度"的自洽性，以及"正放上它与存储字段相等"这条唯一的巧合。
 */
describe("midiItemEndSourceSec —— 末端只有一个数（I23）", () => {
    it("正放：末端 = 起点 + 长度 × 速率，且恰好等于存储的 sourceEnd", () => {
        const window = resolveMidiItemWindow({ ...base, sourceEndSec: 99 });
        expect(midiItemEndSourceSec(window)).toBeCloseTo(4, 9);
        // 正放分支里 sourceEndSec 由公式算出，所以这条等式是**结构**上的，不是巧合。
        expect(midiItemEndSourceSec(window)).toBeCloseTo(window.sourceEndSec, 9);
    });

    it("正放 + 速率 2：末端跟着消费量走", () => {
        const window = resolveMidiItemWindow({ ...base, playbackRate: 2, lengthSec: 3 });
        expect(midiItemEndSourceSec(window)).toBeCloseTo(8, 9);
    });

    it("倒放：末端 = 右缘 − 长度 × 速率（工程末端在源窗口左缘）", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, lengthSec: 2 });
        expect(window.sourceEndSec).toBe(6);
        expect(midiItemEndSourceSec(window)).toBeCloseTo(4, 9);
    });

    it("倒放 + 整窗消费：末端恰好等于 sourceStart", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, lengthSec: 4 });
        expect(midiItemEndSourceSec(window)).toBeCloseTo(window.sourceStartSec, 9);
    });

    it("Loop：末端随长度走，与存储的 sourceEnd **无关**", () => {
        const window = resolveMidiItemWindow({ ...base, loopEnabled: true, lengthSec: 20 });
        expect(window.sourceEndSec).toBe(6);
        expect(midiItemEndSourceSec(window)).toBeCloseTo(22, 9);
    });

    it("Loop + 短长度：末端小于存储锚点（存储锚点是周期，不是末端）", () => {
        const window = resolveMidiItemWindow({ ...base, loopEnabled: true, lengthSec: 1 });
        expect(midiItemEndSourceSec(window)).toBeCloseTo(3, 9);
    });
});

describe("consumedSourceInterval —— 窗口真正消费的源域区间", () => {
    it("正放：起点固定，末端随长度走", () => {
        const window = resolveMidiItemWindow({ ...base, sourceEndSec: 99, lengthSec: 3 });
        expect(consumedSourceInterval(window)).toEqual({ startSec: 2, endSec: 5 });
    });

    it("倒放：整窗都被消费（末端在左缘，但区间仍是 [ss, se]）", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, lengthSec: 2 });
        expect(consumedSourceInterval(window)).toEqual({ startSec: 4, endSec: 6 });
    });

    it("Loop 拖长：区间越过存储锚点（第 2 圈在那里）", () => {
        const window = resolveMidiItemWindow({ ...base, loopEnabled: true, lengthSec: 20 });
        const consumed = consumedSourceInterval(window);
        expect(consumed.startSec).toBe(2);
        expect(consumed.endSec).toBeCloseTo(22, 9);
        expect(consumed.endSec).toBeGreaterThan(window.sourceEndSec);
    });

    it("零长度也不会返回反向区间", () => {
        const window = resolveMidiItemWindow({ ...base, lengthSec: 0 });
        const consumed = consumedSourceInterval(window);
        expect(consumed.endSec).toBeGreaterThanOrEqual(consumed.startSec);
    });
});

describe("sourceToProjectClamped —— seek 钳到片段两端（不回绕）", () => {
    it("正放：左侧之外钳到片段起点", () => {
        const window = resolveMidiItemWindow({ ...base, sourceEndSec: 99 });
        // 窗口 [2, 4)、工程 [10, 12)。
        expect(sourceToProjectClamped(window, 0)).toBe(10);
    });

    it("正放：右侧之外钳到片段末端", () => {
        const window = resolveMidiItemWindow({ ...base, sourceEndSec: 99 });
        expect(sourceToProjectClamped(window, 99)).toBe(12);
    });

    it("正放：窗口内按速率线性映射", () => {
        const window = resolveMidiItemWindow({ ...base, sourceEndSec: 99, playbackRate: 2 });
        // 窗口 [2, 6)、速率 2 ⇒ 源 4 是工程 +1s。
        expect(sourceToProjectClamped(window, 4)).toBe(11);
    });

    it("倒放：源窗口之前 = 工程**末端**", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, lengthSec: 2 });
        // 窗口 [4, 6)、工程 [10, 12)；源 0 在窗口之前。
        expect(sourceToProjectClamped(window, 0)).toBe(12);
    });

    it("倒放：源窗口之后 = 工程起点", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, lengthSec: 2 });
        expect(sourceToProjectClamped(window, 99)).toBe(10);
    });

    it("倒放：窗口内按速率递减映射", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, lengthSec: 2 });
        expect(sourceToProjectClamped(window, 5)).toBe(11);
    });

    it("Loop：多圈位置线性映射（不回绕到第 1 圈）", () => {
        const window = resolveMidiItemWindow({ ...base, loopEnabled: true, lengthSec: 20 });
        // 窗口起点 2、工程 [10, 30]；源 12 ⇒ 工程 20（第 3 圈）。
        expect(sourceToProjectClamped(window, 12)).toBe(20);
        // 超出末端 ⇒ 钳到 30。
        expect(sourceToProjectClamped(window, 99)).toBe(30);
    });

    it("非有限输入 / 零长度都不会产生 NaN 或越界", () => {
        const window = resolveMidiItemWindow({ ...base, sourceEndSec: 99 });
        expect(sourceToProjectClamped(window, Number.NaN)).toBe(10);
        const zero = resolveMidiItemWindow({ ...base, lengthSec: 0 });
        const value = sourceToProjectClamped(zero, 3);
        expect(Number.isFinite(value)).toBe(true);
        expect(value).toBe(10);
    });
});

describe("midiLoopCycleSec —— 循环周期", () => {
    it("宿主给了周期就用它（小于窗口跨度时）", () => {
        const window = resolveMidiItemWindow({
            ...base,
            loopEnabled: true,
            loopPeriodSec: 1.5,
            lengthSec: 20,
        });
        expect(midiLoopCycleSec(window)).toBeCloseTo(1.5, 9);
    });

    it("没给周期时按窗口跨度推断", () => {
        const window = resolveMidiItemWindow({ ...base, loopEnabled: true, lengthSec: 20 });
        expect(midiLoopCycleSec(window)).toBeCloseTo(4, 9);
    });

    it("周期大于跨度时夹到跨度（否则会空转）", () => {
        const window = resolveMidiItemWindow({
            ...base,
            loopEnabled: true,
            loopPeriodSec: 99,
            lengthSec: 20,
        });
        expect(midiLoopCycleSec(window)).toBeCloseTo(4, 9);
    });

    it("恒为正（零跨度也不返回 0，否则取模会 NaN）", () => {
        const window = resolveMidiItemWindow({ ...base, loopEnabled: true, lengthSec: 0 });
        expect(midiLoopCycleSec(window)).toBeGreaterThan(0);
    });
});
