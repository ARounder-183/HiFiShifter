/**
 * seek 落点：片段形态 + **永不吸附**（I30）。
 *
 * 前半部分覆盖一条真实缺陷：标尺 / 空白单击把**源域秒**直接写进了工程播放头。
 * 片段起点不在 0、反向、循环时，播放头会落在完全不相干的位置。
 *
 * 后半部分是第五轮加的：**导航不吸附**。它不靠"记得别传网格"，而是靠签名里没有
 * 网格 —— 这一组用例的存在是为了让"哪天有人把 grid 加回来"当场变红。
 */
import { describe, expect, it } from "vitest";

import { resolveMidiSourceSeek } from "./midiSeekTarget";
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

describe("resolveMidiSourceSeek", () => {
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

    /*
     * ★ 循环周期 = take 的**内容长度**（I201）。
     *
     * 旧实现拿"存储的源窗口跨度"当周期。它是创建那一刻的跨度 —— 改过内容长度之后
     * 它就是旧值，于是播放头按旧周期映射：点 3 秒落在工程 13 秒，而正确答案是 11 秒
     * （周期 2 秒 ⇒ 3 秒折到 1 秒）。
     */
    it("Loop 片段按内容长度取模，而不是按存储窗口跨度", () => {
        const looped = clip({
            startSec: 10,
            lengthSec: 8,
            sourceStartSec: 0,
            sourceEndSec: 4,
            loopEnabled: true,
            midiTakeLengthSec: 2,
        });
        expect(resolveMidiSourceSeek({ sourceSec: 3, clip: looped })).toBeCloseTo(11, 9);
    });

    /*
     * ★ Loop 的落点**保留当前圈**（I202）。
     *
     * 播放头在第 2 圈时点第 2 圈里的某个音，光标不该跳回第 1 圈 —— 那是"我点哪儿、
     * 光标去哪儿"唯一能成立的前提。播放头不在片段里时才落第 1 圈。
     */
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

    /*
     * ★ 不钳制（I202）。
     *
     * 钳制把"点在片段之外"折叠成"片段的那一端"，于是 `画(点(x)) ≠ x`：用户点 6 秒、
     * 光标画在 4 秒，而界面上没有任何东西能解释这件事。落点在片段之外是**事实**，
     * 不是需要被修掉的错误。
     */
    it("跨度之外的源位置按周期取模，不钳到末端", () => {
        // 周期 4 s、放置 20 s = 5 圈。源 9 s 折到 1 s。
        expect(
            resolveMidiSourceSeek({
                sourceSec: 9,
                clip: clip({ loopEnabled: true, loopPeriodSec: 4, sourceEndSec: 4, lengthSec: 20 }),
            }),
        ).toBeCloseTo(1, 9);
    });

    it("源位置在窗口之前 ⇒ 线性外延（不钳到片段起点）", () => {
        // 片段起点 10、取用窗口从源 1 s 开始；源 0.5 s 在窗口之前 0.5 s。
        expect(
            resolveMidiSourceSeek({
                sourceSec: 0.5,
                clip: clip({ startSec: 10, sourceStartSec: 1 }),
            }),
        ).toBeCloseTo(9.5, 9);
    });

    it("源位置在窗口之后 ⇒ 线性外延（不钳到片段末端）", () => {
        // 片段工程范围 [10, 14]；源 99 远超窗口 ⇒ 工程 109。
        expect(resolveMidiSourceSeek({ sourceSec: 99, clip: clip({ startSec: 10 }) })).toBeCloseTo(
            109,
            9,
        );
    });

    it("倒放：源窗口之前 = 工程**更晚**，之后 = 工程**更早**（映射递减）", () => {
        const reversed = clip({ startSec: 10, reversed: true });
        // 窗口 [0,4] 倒放：源 0 ⇒ 工程 14；源 4 ⇒ 工程 10。
        expect(resolveMidiSourceSeek({ sourceSec: 0, clip: reversed })).toBeCloseTo(14, 9);
        expect(resolveMidiSourceSeek({ sourceSec: 4, clip: reversed })).toBeCloseTo(10, 9);
        // 窗口之外：源 −5 ⇒ 工程 19；源 9 ⇒ 工程 5。
        expect(resolveMidiSourceSeek({ sourceSec: -5, clip: reversed })).toBeCloseTo(19, 9);
        expect(resolveMidiSourceSeek({ sourceSec: 9, clip: reversed })).toBeCloseTo(5, 9);
    });

    it("工程域没有负时间：唯一的夹取是 0 这个物理下界", () => {
        // 片段在 0 秒处、取用窗口从源 1 s 开始 ⇒ 线性落点 −0.5 s ⇒ 夹到 0。
        expect(
            resolveMidiSourceSeek({ sourceSec: 0.5, clip: clip({ sourceStartSec: 1 }) }),
        ).toBeCloseTo(0, 9);
    });

    it("没有绑定片段：源域即工程域（空面板仍可定位）", () => {
        expect(resolveMidiSourceSeek({ sourceSec: 1.13, clip: null })).toBeCloseTo(1.13, 9);
    });

    it("草稿态：源域相对**草稿原点**（空编辑器里卷帘的 0 秒不是工程的 0 秒）", () => {
        expect(
            resolveMidiSourceSeek({ sourceSec: 1.13, clip: null, draftStartSec: 12 }),
        ).toBeCloseTo(13.13, 9);
        // 原点缺失 / 非法 ⇒ 退回 0（空面板仍然可以定位）。
        expect(resolveMidiSourceSeek({ sourceSec: 2, clip: null })).toBe(2);
        // 原点在工程最前面时不会出现负位置。
        expect(resolveMidiSourceSeek({ sourceSec: 0, clip: null, draftStartSec: 0 })).toBe(0);
    });

    it("非法输入 ⇒ 片段起点（落点永远有答案）", () => {
        expect(resolveMidiSourceSeek({ sourceSec: Number.NaN, clip: clip({ startSec: 10 }) })).toBe(
            10,
        );
    });
});
