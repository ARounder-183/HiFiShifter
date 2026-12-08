/**
 * seek 落点：片段形态 + **永不吸附**（I30）+ **窗口之外没有位置**（I300）。
 *
 * 前半部分覆盖一条真实缺陷：标尺 / 空白单击把**源域秒**直接写进了工程播放头。
 * 片段起点不在 0、反向、循环时，播放头会落在完全不相干的位置。
 *
 * 中段是 2026-12-09 翻转的那一组：旧实现把"跨度之外"线性外延或按周期取模，
 * 于是点 6 秒得到工程 16 秒（而片段只到 14 秒）。现在那些位置返回 `null` ——
 * 那里没有这条 take 的声音，也就没有位置。
 *
 * 后半部分是第五轮加的：**导航不吸附**。它不靠"记得别传网格"，而是靠签名里没有
 * 网格 —— 这一组用例的存在是为了让"哪天有人把 grid 加回来"当场变红。
 */
import { describe, expect, it } from "vitest";

import { resolveMidiSourceSeek } from "./midiSeekTarget";
import { resolveDraftConsumption } from "../../../features/timeline/clipConsumption";
import type { ClipInfo } from "../../../features/session/sessionTypes";

/** 只填本模块读的字段；其余按 ClipInfo 的默认语义补齐。 */
function clip(overrides: Partial<ClipInfo>): ClipInfo {
    return {
        id: "c1",
        trackId: "t1",
        startSec: 0,
        lengthSec: 4,
        sourceStartSec: 0,
        sourceEndSec: 4,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        loopPeriodSec: null,
        ...overrides,
    } as ClipInfo;
}

describe("resolveMidiSourceSeek · 片段形态", () => {
    it("普通片段：源秒 + 片段起点", () => {
        expect(resolveMidiSourceSeek({ sourceSec: 1, clip: clip({ startSec: 10 }) })).toBe(11);
    });

    /*
     * ★ 导航不吸附：1.13 秒必须原样落到 11.13，而不是最近的格点 11.25。
     *
     * 旧签名里带着 `grid` 与 `snapEnabled`，于是"点标尺上两格之间的位置"会把播放头
     * 吸到最近的格点。缩放越大偏得越多：1/16 @ 120BPM = 0.125s，2000px/s 时一格
     * 250px，点中间跳 125px —— 而标尺刻度就在眼前。
     */
    it("落点是连续的：小数秒原样保留（不吸附）", () => {
        expect(
            resolveMidiSourceSeek({ sourceSec: 1.13, clip: clip({ startSec: 10 }) }),
        ).toBeCloseTo(11.13, 9);
        expect(
            resolveMidiSourceSeek({ sourceSec: 0.0371, clip: clip({ startSec: 0 }) }),
        ).toBeCloseTo(0.0371, 9);
    });

    it("播放速率参与映射", () => {
        expect(
            resolveMidiSourceSeek({ sourceSec: 2, clip: clip({ startSec: 0, playbackRate: 2 }) }),
        ).toBe(1);
    });

    it("反向片段从右端量起", () => {
        // 窗口 [0,4)，反向：源 1s ⇒ 偏移 3s ⇒ 工程 3s。
        expect(resolveMidiSourceSeek({ sourceSec: 1, clip: clip({ reversed: true }) })).toBe(3);
    });

    it("Loop 片段的窗口是**一个周期**（内容长度），不是存储的源窗口跨度", () => {
        const looped = clip({
            startSec: 10,
            lengthSec: 8,
            sourceStartSec: 0,
            sourceEndSec: 4,
            loopEnabled: true,
            midiTakeLengthSec: 2,
        });
        // 周期 = 内容长度 2 秒 ⇒ 窗口是 [0, 2]。
        expect(resolveMidiSourceSeek({ sourceSec: 1.5, clip: looped })).toBeCloseTo(11.5, 9);
        // 源 3 秒在窗口之外（旧实现按存储跨度 4 取模，会给出工程 11）。
        expect(resolveMidiSourceSeek({ sourceSec: 3, clip: looped })).toBeNull();
    });

    it("播放头在片段内时保留当前圈", () => {
        const looped = clip({
            startSec: 10,
            lengthSec: 8,
            sourceStartSec: 0,
            sourceEndSec: 4,
            loopEnabled: true,
            midiTakeLengthSec: 4,
        });
        // 播放头 14 s = 第 2 圈（0 基 lap 1）；点源域 2 s ⇒ 工程 16 s（旧实现恒第 1 圈给 12）。
        expect(resolveMidiSourceSeek({ sourceSec: 2, clip: looped, playheadSec: 14 })).toBeCloseTo(
            16,
            9,
        );
        // 播放头不在片段里 ⇒ 第 1 圈。
        expect(resolveMidiSourceSeek({ sourceSec: 2, clip: looped })).toBeCloseTo(12, 9);
    });

    it("Loop 上窗口之外的源秒不折回窗口内", () => {
        // 周期 4 s、放置 20 s = 5 圈。源 9 s 不在 0..4 的周期里。
        expect(
            resolveMidiSourceSeek({
                sourceSec: 9,
                clip: clip({ loopEnabled: true, loopPeriodSec: 4, sourceEndSec: 4, lengthSec: 20 }),
            }),
        ).toBeNull();
        // 窗口之内照常。
        expect(
            resolveMidiSourceSeek({
                sourceSec: 3.5,
                clip: clip({ loopEnabled: true, loopPeriodSec: 4, sourceEndSec: 4, lengthSec: 20 }),
            }),
        ).toBeCloseTo(3.5, 9);
    });

    it("源位置在窗口之前 / 之后 ⇒ 没有落点（不是线性外延）", () => {
        // 片段起点 10、取用窗口从源 1 s 开始；源 0.5 s 在窗口之前。
        expect(
            resolveMidiSourceSeek({
                sourceSec: 0.5,
                clip: clip({ startSec: 10, sourceStartSec: 1 }),
            }),
        ).toBeNull();
        // 片段工程范围 [10, 14]；源 99 远超窗口。
        expect(resolveMidiSourceSeek({ sourceSec: 99, clip: clip({ startSec: 10 }) })).toBeNull();
    });

    it("倒放：窗口两端仍然是窗口两端，窗口之外没有落点", () => {
        const reversed = clip({ startSec: 10, reversed: true });
        // 窗口 [0,4] 倒放：源 0 ⇒ 工程 14；源 4 ⇒ 工程 10。
        expect(resolveMidiSourceSeek({ sourceSec: 0, clip: reversed })).toBeCloseTo(14, 9);
        expect(resolveMidiSourceSeek({ sourceSec: 4, clip: reversed })).toBeCloseTo(10, 9);
        // 窗口之外：源 −5 / 9 都在窗口外（旧实现给出工程 19 / 5）。
        expect(resolveMidiSourceSeek({ sourceSec: -5, clip: reversed })).toBeNull();
        expect(resolveMidiSourceSeek({ sourceSec: 9, clip: reversed })).toBeNull();
    });
});

describe("resolveMidiSourceSeek · 草稿", () => {
    it("草稿：源域相对**草稿原点**（空编辑器里卷帘的 0 秒不是工程的 0 秒）", () => {
        const draft = resolveDraftConsumption(8, 12);
        expect(
            resolveMidiSourceSeek({ sourceSec: 1.13, clip: null, draftConsumption: draft }),
        ).toBeCloseTo(13.13, 9);
        // 原点在工程最前面时不会出现负位置。
        const atZero = resolveDraftConsumption(8, 0);
        expect(resolveMidiSourceSeek({ sourceSec: 0, clip: null, draftConsumption: atZero })).toBe(
            0,
        );
    });

    it("草稿也有窗口：窗口之外没有落点", () => {
        const draft = resolveDraftConsumption(8, 12);
        expect(
            resolveMidiSourceSeek({ sourceSec: 8.5, clip: null, draftConsumption: draft }),
        ).toBeNull();
        expect(
            resolveMidiSourceSeek({ sourceSec: -0.5, clip: null, draftConsumption: draft }),
        ).toBeNull();
    });

    it("没有消费描述 ⇒ 没有落点（不再退回「源域即工程域」）", () => {
        expect(resolveMidiSourceSeek({ sourceSec: 1.13, clip: null })).toBeNull();
        expect(
            resolveMidiSourceSeek({ sourceSec: 2, clip: null, draftConsumption: null }),
        ).toBeNull();
    });
});

describe("resolveMidiSourceSeek · 非法输入", () => {
    it("非有限源秒 ⇒ 没有落点", () => {
        expect(
            resolveMidiSourceSeek({ sourceSec: Number.NaN, clip: clip({ startSec: 10 }) }),
        ).toBeNull();
        expect(
            resolveMidiSourceSeek({ sourceSec: Number.POSITIVE_INFINITY, clip: clip({}) }),
        ).toBeNull();
    });
});
