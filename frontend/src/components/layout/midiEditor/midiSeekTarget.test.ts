/**
 * seek 落点的三种片段形态。
 *
 * 这些用例覆盖的是一条真实缺陷：标尺 / 空白单击把**源域秒**直接写进了工程播放头。
 * 片段起点不在 0、反向、循环时，播放头会落在完全不相干的位置。
 */
import { describe, expect, it } from "vitest";

import { testGrid } from "../../../test/midiGrid";

import { resolveMidiSourceSeek, snapMidiSourceSec } from "./midiSeekTarget";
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

describe("snapMidiSourceSec", () => {
    it("吸附开启时按网格取整", () => {
        expect(
            snapMidiSourceSec({ sourceSec: 1.13, grid: testGrid(0.25), snapEnabled: true }),
        ).toBe(1.25);
    });

    it("吸附关闭时原样返回", () => {
        expect(
            snapMidiSourceSec({ sourceSec: 1.13, grid: testGrid(0.25), snapEnabled: false }),
        ).toBe(1.13);
    });

    it("步长非法时网格回退到 1/4（不除以 0）", () => {
        expect(snapMidiSourceSec({ sourceSec: 1.13, grid: testGrid(0), snapEnabled: true })).toBe(
            1.25,
        );
    });
});

describe("resolveMidiSourceSeek", () => {
    it("普通片段：源秒 + 片段起点", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: 1,
                clip: clip({ startSec: 10 }),
                snapEnabled: false,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBe(11);
    });

    it("吸附在源域执行，再映射到工程域", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: 1.13,
                clip: clip({ startSec: 10 }),
                snapEnabled: true,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBe(11.25);
    });

    it("免吸附修饰键绕过网格，但仍做映射", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: 1.13,
                clip: clip({ startSec: 10 }),
                snapEnabled: true,
                grid: testGrid(0.25),
                noSnap: true,
            }),
        ).toBeCloseTo(11.13, 9);
    });

    it("播放速率参与映射", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: 2,
                clip: clip({ startSec: 0, playbackRate: 2 }),
                snapEnabled: false,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBe(1);
    });

    it("反向片段从右端量起", () => {
        // 窗口 [0,4)，反向：源 1s ⇒ 偏移 3s ⇒ 工程 3s。
        expect(
            resolveMidiSourceSeek({
                sourceSec: 1,
                clip: clip({ reversed: true }),
                snapEnabled: false,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBe(3);
    });

    it("循环片段把偏移折进一个周期", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: 5,
                clip: clip({ loopEnabled: true, loopPeriodSec: 4 }),
                snapEnabled: false,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBe(1);
    });

    it("源位置在窗口之前 ⇒ null（不猜一个工程位置）", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: 0.5,
                clip: clip({ sourceStartSec: 1 }),
                snapEnabled: false,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBeNull();
    });

    it("没有绑定片段：源域即工程域（空面板仍可定位）", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: 1.13,
                clip: null,
                snapEnabled: true,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBe(1.25);
    });

    it("草稿态：源域相对**草稿原点**（空编辑器里卷帘的 0 秒不是工程的 0 秒）", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: 1.13,
                clip: null,
                draftStartSec: 12,
                snapEnabled: true,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBe(13.25);
        // 原点缺失 / 非法 ⇒ 退回 0（空面板仍然可以定位）。
        expect(
            resolveMidiSourceSeek({
                sourceSec: 2,
                clip: null,
                snapEnabled: false,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBe(2);
        // 原点在工程最前面时不会出现负位置。
        expect(
            resolveMidiSourceSeek({
                sourceSec: 0,
                clip: null,
                draftStartSec: 0,
                snapEnabled: false,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBe(0);
    });

    it("非法输入 ⇒ null", () => {
        expect(
            resolveMidiSourceSeek({
                sourceSec: Number.NaN,
                clip: clip({}),
                snapEnabled: false,
                grid: testGrid(0.25),
                noSnap: false,
            }),
        ).toBeNull();
    });
});
