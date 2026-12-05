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
     * ★ 循环**不**回绕（第四轮改判）。
     *
     * 旧实现把偏移折进一个周期，于是"点击第 3 圈"会把播放头送回第 1 圈 —— 用户明明
     * 指着一个位置，播放头跳到别处。回绕是**播放**的语义，不是定位的语义。
     */
    it("单圈 Loop：周期之外钳到片段末端，不回绕", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: 5,
                clip: clip({ loopEnabled: true, loopPeriodSec: 4 }),
            }),
        ).toBe(4);
    });

    it("★ 多圈 Loop：第 3 圈的源位置钳到「这一圈播完」，不是第 3 圈的工程位置", () => {
        /*
         * 周期 4s、工程长度 20s = 5 圈。画布是 **take**，所以源 9s 是 take 里
         * 第 9 秒的内容 —— 它不在取用窗口 [0,4) 里，这条片段根本不会播到它。
         *
         * 旧实现把它映射到第 3 圈的工程位置（9s）。那里播的是 take 的 1s 处，
         * 不是用户点的那一段 —— 点击与耳朵听到的内容对不上。
         */
        expect(
            resolveMidiSourceSeek({
                sourceSec: 9,
                clip: clip({
                    loopEnabled: true,
                    loopPeriodSec: 4,
                    sourceEndSec: 4,
                    lengthSec: 20,
                }),
            }),
        ).toBe(4);
    });

    it("源位置在窗口之前 ⇒ 钳到片段起点（不是 null，也不是回绕）", () => {
        expect(resolveMidiSourceSeek({ sourceSec: 0.5, clip: clip({ sourceStartSec: 1 }) })).toBe(
            0,
        );
    });

    it("源位置在窗口之后 ⇒ 钳到片段末端", () => {
        // 片段工程范围 [10, 14]；源 99 远超窗口。
        expect(resolveMidiSourceSeek({ sourceSec: 99, clip: clip({ startSec: 10 }) })).toBe(14);
    });

    it("倒放：源窗口之前 = 工程**末端**，之后 = 工程起点（映射递减）", () => {
        const reversed = clip({ startSec: 10, reversed: true });
        // 窗口 [0,4] 倒放：源 0 ⇒ 工程 14；源 4 ⇒ 工程 10。
        expect(resolveMidiSourceSeek({ sourceSec: -5, clip: reversed })).toBe(14);
        expect(resolveMidiSourceSeek({ sourceSec: 9, clip: reversed })).toBe(10);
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
