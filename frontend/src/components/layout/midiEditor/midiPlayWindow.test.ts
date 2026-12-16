/**
 * G-WINDOW-BAND · 播放窗口的五个形状。
 *
 * 这一组钉的不是"某个数"，而是**什么时候该有一条范围带**：最常见的片段
 * （未裁剪、未 Loop、速率 1、放置长度 = 内容长度）一条额外的东西都不该有；
 * 只有"片段与内容不是同一个东西"时，界面才解释这件事。
 */
import { describe, expect, it } from "vitest";

import { planMidiPlayWindow } from "./midiPlayWindow";
import {
    resolveClipConsumption,
    type ClipConsumptionFacts,
} from "../../../features/timeline/clipConsumption";

const base: ClipConsumptionFacts = {
    startSec: 10,
    lengthSec: 4,
    sourceStartSec: 0,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
    loopPeriodSec: null,
    contentLengthSec: 4,
};

function plan(facts: Partial<ClipConsumptionFacts>, contentLengthSec?: number) {
    const consumption = resolveClipConsumption({ ...base, ...facts });
    return planMidiPlayWindow({
        consumption,
        contentLengthSec: contentLengthSec ?? consumption.contentLengthSec,
    });
}

describe("planMidiPlayWindow", () => {
    it("最常见的片段：未裁剪、未 Loop、速率 1、长度 = 内容 ⇒ 什么都不画", () => {
        const window = plan({ lengthSec: 4, contentLengthSec: 4 });
        expect(window).not.toBeNull();
        expect(window!.showBand).toBe(false);
        expect(window!.showWash).toBe(false);
        expect(window!.lapLabel).toBeNull();
        expect(window!.startSec).toBeCloseTo(0, 9);
        expect(window!.endSec).toBeCloseTo(4, 9);
    });

    it("裁剪过的片段：范围带 + 洗色（内容被切掉了）", () => {
        // 片段放置 4 秒、源窗口从 2 秒开始、内容 12 秒。
        const window = plan({ lengthSec: 4, sourceStartSec: 2, contentLengthSec: 12 });
        expect(window!.startSec).toBeCloseTo(2, 9);
        expect(window!.endSec).toBeCloseTo(6, 9);
        expect(window!.showBand).toBe(true);
        expect(window!.showWash).toBe(true);
    });

    it("窗口**宽于**内容（rate 2、内容 4、放置 4）⇒ 只画带，不洗色", () => {
        const window = plan({ lengthSec: 4, playbackRate: 2, contentLengthSec: 4 });
        expect(window!.startSec).toBeCloseTo(0, 9);
        expect(window!.endSec).toBeCloseTo(8, 9);
        expect(window!.showBand).toBe(true);
        // 窗口之外只有空白，没有内容可洗。
        expect(window!.showWash).toBe(false);
    });

    it("Loop 5 圈且内容 = 周期 ⇒ 只画带 + ×5", () => {
        const window = plan({
            lengthSec: 20,
            loopEnabled: true,
            loopPeriodSec: 4,
            contentLengthSec: 4,
        });
        expect(window!.laps).toBe(5);
        expect(window!.lapLabel).toBe(5);
        expect(window!.showBand).toBe(true);
        expect(window!.showWash).toBe(false);
    });

    it("Loop 4.5 圈 ⇒ 标签是 ×4.5（不是 ×5）", () => {
        const window = plan({
            lengthSec: 18,
            loopEnabled: true,
            loopPeriodSec: 4,
            contentLengthSec: 4,
        });
        expect(window!.laps).toBe(5);
        expect(window!.lapLabel).toBe(4.5);
    });

    it("Loop 短于一个周期（放置 2、周期 4）⇒ 末端 = 起点 + 2，且洗色", () => {
        const window = plan({
            lengthSec: 2,
            loopEnabled: true,
            loopPeriodSec: 4,
            contentLengthSec: 4,
        });
        expect(window!.startSec).toBeCloseTo(0, 9);
        expect(window!.endSec).toBeCloseTo(2, 9);
        expect(window!.showWash).toBe(true);
    });

    it("倒放的短 Loop：可播段贴着锚点**末端**", () => {
        const window = plan({
            lengthSec: 2,
            loopEnabled: true,
            loopPeriodSec: 4,
            reversed: true,
            sourceStartSec: 0,
            sourceEndSec: 4,
            contentLengthSec: 4,
        });
        expect(window!.startSec).toBeCloseTo(2, 9);
        expect(window!.endSec).toBeCloseTo(4, 9);
    });

    it("没有片段 ⇒ 什么都不画", () => {
        expect(planMidiPlayWindow({ consumption: null, contentLengthSec: 4 })).toBeNull();
    });
});
