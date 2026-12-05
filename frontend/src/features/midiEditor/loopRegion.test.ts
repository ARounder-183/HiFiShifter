/**
 * ★ 可编辑区只有一个答案（I49）。
 *
 * 【要钉死什么】"片段到哪儿结束"曾经有三个互不相干的答案：存储窗口 `[ss, se]`、
 * 播放末端（Loop 时是重复末端）、以及一份零消费者的死代码。卷帘同时用到其中两个，
 * 于是同一个 Loop 片段在时间轴上是"正常播放"、在卷帘里是"越界"。
 *
 * 现在只有 `resolveLoopRegion`。这条文件逐模式钉住它，并钉住"越界"与"遮罩"
 * 读的是同一个区间。
 */
import { describe, expect, it } from "vitest";

import {
    resolveMidiItemWindow,
    midiItemEndSourceSec,
    type MidiItemWindowInput,
} from "./itemWindow";
import { isBeyondRegion, loopRegionLengthSec, resolveLoopRegion } from "./loopRegion";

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

describe("三种模式的可编辑区", () => {
    it("正放非 Loop：[ss, ss + L×rate]，一圈", () => {
        const region = resolveLoopRegion(windowOf({ sourceEndSec: 99, lengthSec: 3 }));
        expect(region.startSec).toBe(2);
        expect(region.endSec).toBe(5);
        expect(region.cycleSec).toBe(3);
        expect(region.repeatCount).toBe(1);
        expect(region.looped).toBe(false);
        expect(loopRegionLengthSec(region)).toBe(3);
    });

    it("倒放：[se − L×rate, se]（工程末端对应源域左缘）", () => {
        const region = resolveLoopRegion(windowOf({ reversed: true, lengthSec: 2 }));
        expect(region.startSec).toBe(4);
        expect(region.endSec).toBe(6);
        expect(region.repeatCount).toBe(1);
    });

    it("★ Loop：[ss, ss + 周期]，圈数 = round(L×rate / 周期)", () => {
        const region = resolveLoopRegion(
            windowOf({ loopEnabled: true, loopPeriodSec: 2, lengthSec: 9 }),
        );
        expect(region.startSec).toBe(2);
        expect(region.endSec).toBe(4);
        expect(region.cycleSec).toBe(2);
        expect(region.repeatCount).toBe(5);
        expect(region.looped).toBe(true);
        // 播放末端仍然是"圈数 × 周期"，只给时间轴与读数用。
        expect(region.playableEndSec).toBeCloseTo(11, 9);
    });

    it("Loop 且宿主没给周期时按存储窗口跨度推断", () => {
        const region = resolveLoopRegion(windowOf({ loopEnabled: true, lengthSec: 8 }));
        expect(region.cycleSec).toBeCloseTo(4, 9);
        expect(region.endSec).toBeCloseTo(6, 9);
        expect(region.repeatCount).toBe(2);
    });

    it("playableEndSec 与 midiItemEndSourceSec 逐值相同（不是第二份末端）", () => {
        for (const overrides of [
            {},
            { reversed: true },
            { loopEnabled: true, loopPeriodSec: 2, lengthSec: 9 },
            { playbackRate: 2, lengthSec: 3 },
        ]) {
            const window = windowOf(overrides);
            expect(resolveLoopRegion(window).playableEndSec).toBe(midiItemEndSourceSec(window));
        }
    });

    it("零长度也不产出反向区间", () => {
        for (const overrides of [{ lengthSec: 0 }, { loopEnabled: true, lengthSec: 0 }]) {
            const region = resolveLoopRegion(windowOf(overrides));
            expect(region.endSec).toBeGreaterThanOrEqual(region.startSec);
            expect(region.repeatCount).toBeGreaterThanOrEqual(1);
        }
    });
});

describe("越界判据 = 可编辑区", () => {
    it("两侧独立回答，容差 1e-6", () => {
        const region = resolveLoopRegion(windowOf({ sourceEndSec: 99, lengthSec: 3 }));
        expect(isBeyondRegion({ startSec: 1, endSec: 3 }, region)).toEqual({
            start: true,
            end: false,
        });
        expect(isBeyondRegion({ startSec: 3, endSec: 7 }, region)).toEqual({
            start: false,
            end: true,
        });
        expect(isBeyondRegion({ startSec: 2, endSec: 5 }, region)).toEqual({
            start: false,
            end: false,
        });
    });

    it("★ Loop 的第 2 圈之后**算越界**（那里不会播放，也没有第二份内容）", () => {
        const region = resolveLoopRegion(
            windowOf({ loopEnabled: true, loopPeriodSec: 2, lengthSec: 9 }),
        );
        // 周期 [2, 4)；源 5 在第二个周期里 —— 卷帘不画它，因为它不参与这条片段的内容。
        expect(isBeyondRegion({ startSec: 5, endSec: 5.5 }, region).end).toBe(true);
        // 而时间轴仍然会把第 2 圈画出来（那是播放结果，不是内容）。
        expect(region.playableEndSec).toBeGreaterThan(region.endSec);
    });
});
