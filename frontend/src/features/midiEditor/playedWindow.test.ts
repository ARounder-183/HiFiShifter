/**
 * ★ 取用窗口 = 「这条片段在 take 里取哪一段」，与「播几遍」无关。
 *
 * 【要钉死什么】旧模块把这件事叫「可编辑区」，于是 Loop 的圈数被混进了画布的
 * 定义里 —— 5 圈的片段把画布拉到 768 秒，而内容只占 1/6。现在窗口只回答取用，
 * 圈数在别处。
 */
import { describe, expect, it } from "vitest";

import { resolveMidiItemWindow, type MidiItemWindowInput } from "./itemWindow";
import { resolvePlayedWindow } from "./playedWindow";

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

describe("三种模式的取用窗口", () => {
    it("正放：终点由长度派生，不读存储的 sourceEndSec", () => {
        const window = resolvePlayedWindow(windowOf({ sourceEndSec: 99, lengthSec: 3 }));
        expect(window).toEqual({ startSec: 2, endSec: 5, lengthSec: 3 });
    });

    it("倒放：[se − L×rate, se]（工程末端对应源域右缘）", () => {
        const window = resolvePlayedWindow(windowOf({ reversed: true, lengthSec: 2 }));
        expect(window).toEqual({ startSec: 4, endSec: 6, lengthSec: 2 });
    });

    it("★ Loop：一个周期，与片段长度无关", () => {
        const window = resolvePlayedWindow(
            windowOf({ loopEnabled: true, loopPeriodSec: 2, lengthSec: 9 }),
        );
        expect(window).toEqual({ startSec: 2, endSec: 4, lengthSec: 2 });
    });

    it("Loop 且宿主没给周期：退回存储窗口跨度", () => {
        const window = resolvePlayedWindow(windowOf({ loopEnabled: true, lengthSec: 8 }));
        expect(window.startSec).toBe(2);
        expect(window.endSec).toBeCloseTo(6, 9);
        expect(window.lengthSec).toBeCloseTo(4, 9);
    });

    it("rate ≠ 1 时窗口按 rate 折算（源域跨度 = 长度 × 速率）", () => {
        const window = resolvePlayedWindow(
            windowOf({ playbackRate: 2, lengthSec: 3, sourceStartSec: 1 }),
        );
        expect(window).toEqual({ startSec: 1, endSec: 7, lengthSec: 6 });
    });

    it("零长度不产出反向区间", () => {
        for (const overrides of [{ lengthSec: 0 }, { loopEnabled: true, lengthSec: 0 }]) {
            const window = resolvePlayedWindow(windowOf(overrides));
            expect(window.endSec).toBeGreaterThanOrEqual(window.startSec);
            expect(window.lengthSec).toBeGreaterThanOrEqual(0);
        }
    });

    it("★ 圈数不进窗口：2 秒与 10 秒的 Loop 片段取用的是同一段", () => {
        const one = resolvePlayedWindow(
            windowOf({ loopEnabled: true, loopPeriodSec: 2, lengthSec: 2 }),
        );
        const five = resolvePlayedWindow(
            windowOf({ loopEnabled: true, loopPeriodSec: 2, lengthSec: 10 }),
        );
        expect(five).toEqual(one);
    });
});
