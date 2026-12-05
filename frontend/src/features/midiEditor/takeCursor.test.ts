/**
 * ★ 光标跳转：take 秒 → 工程秒，先钳后映射，Loop 恒取第 1 圈。
 *
 * 【要钉死什么】画布是 take，而 take 的一个位置可能根本不被这条片段播到
 * （Loop 的周期之外、裁剪窗口之外）。旧换算的上界是「重复末端」，于是点击
 * 窗口之后的内容会把播放头送到第 2 圈 —— 那里播的是另一段声音。
 */
import { describe, expect, it } from "vitest";

import { resolveMidiItemWindow, type MidiItemWindowInput } from "./itemWindow";
import { takeSecToProjectSec } from "./takeCursor";

const base: MidiItemWindowInput = {
    startSec: 10,
    lengthSec: 2,
    sourceStartSec: 2,
    sourceEndSec: 6,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
    loopPeriodSec: null,
};

function windowOf(overrides: Partial<MidiItemWindowInput> = {}) {
    return resolveMidiItemWindow({ ...base, ...overrides });
}

describe("取用窗口之内：精确映射", () => {
    it("正放：偏移 + 片段起点", () => {
        expect(takeSecToProjectSec({ window: windowOf(), takeSec: 3 })).toBe(11);
    });

    it("播放速率 2：源域偏移除以速率", () => {
        expect(
            takeSecToProjectSec({
                window: windowOf({ playbackRate: 2, lengthSec: 2 }),
                takeSec: 4,
            }),
        ).toBe(11);
    });

    it("倒放：从窗口右端往回量", () => {
        const window = windowOf({ reversed: true, lengthSec: 2 });
        expect(takeSecToProjectSec({ window, takeSec: 6 })).toBe(10);
        expect(takeSecToProjectSec({ window, takeSec: 4 })).toBe(12);
    });

    it("★ Loop：窗口之内恒取第 1 圈（同一个点击只有一种结果）", () => {
        const window = windowOf({ loopEnabled: true, loopPeriodSec: 2, lengthSec: 10 });
        expect(takeSecToProjectSec({ window, takeSec: 2 })).toBe(10);
        expect(takeSecToProjectSec({ window, takeSec: 3 })).toBe(11);
        expect(takeSecToProjectSec({ window, takeSec: 3.5 })).toBe(11.5);
    });
});

describe("取用窗口之外：钳到最近的一端", () => {
    it("★ Loop：窗口之后的内容落在「这一圈播完」，不是第 2 圈", () => {
        const window = windowOf({ loopEnabled: true, loopPeriodSec: 2, lengthSec: 10 });
        // 窗口是 [2, 4)：take 的 5 秒不被这条片段播到。
        expect(takeSecToProjectSec({ window, takeSec: 5 })).toBe(12);
        expect(takeSecToProjectSec({ window, takeSec: 1 })).toBe(10);
    });

    it("正放：两侧各自钳到片段两端", () => {
        const window = windowOf();
        expect(takeSecToProjectSec({ window, takeSec: -99 })).toBe(10);
        expect(takeSecToProjectSec({ window, takeSec: 99 })).toBe(12);
    });

    it("倒放的两端是反的（更靠后的 take 位置 = 播之前）", () => {
        const window = windowOf({ reversed: true, lengthSec: 2 });
        expect(takeSecToProjectSec({ window, takeSec: 99 })).toBe(10);
        expect(takeSecToProjectSec({ window, takeSec: -99 })).toBe(12);
    });
});

describe("退化输入", () => {
    it("草稿：take 与工程同坐标系", () => {
        expect(takeSecToProjectSec({ window: null, takeSec: 1.13 })).toBeCloseTo(1.13, 9);
        expect(takeSecToProjectSec({ window: null, takeSec: 1.13, draftStartSec: 12 })).toBeCloseTo(
            13.13,
            9,
        );
        expect(takeSecToProjectSec({ window: null, takeSec: -5 })).toBe(0);
    });

    it("非有限输入退回 take 原点", () => {
        expect(takeSecToProjectSec({ window: windowOf(), takeSec: Number.NaN })).toBe(10);
        expect(takeSecToProjectSec({ window: windowOf(), takeSec: Number.POSITIVE_INFINITY })).toBe(
            10,
        );
    });
});
