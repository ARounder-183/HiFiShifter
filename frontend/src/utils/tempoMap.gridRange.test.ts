/**
 * 网格线生成的范围护栏。
 *
 * 【为什么必须钉死】2026-12-05 03:48 现场：JS 主线程连续 42 252 ms 没有发出一次
 * 心跳，最后停在被标记为 `history.checkpoint` 的位置，进程再没恢复。
 *
 * `buildTempoGridLines` 的生成循环是 `for (k = first; k <= last; k += 1)`，而
 * `first` / `last` 由 `范围 / step` 算出。范围一旦是 `Infinity`，
 * `Infinity <= Infinity` 恒真、`Infinity + 1 === Infinity` —— 循环永不结束，
 * 一次不分配、不留日志，只是把主线程按住。而它在渲染期跑，没有抢占也没有超时。
 *
 * 下面每个用例在修复前都会**挂住测试进程**。
 */
import { describe, expect, it } from "vitest";

import { buildTimelineTicks } from "../components/layout/timeline/runtime/buildTimelineTicks";
import type { TimelineAxis } from "../components/layout/renderKernel/timelineAxis";
import { buildTempoGridLines } from "./tempoMap";

const baseArgs = {
    map: null,
    stepBeats: 1,
    fallbackBpm: 120,
    fallbackBeatsPerBar: 4,
};

describe("buildTempoGridLines · 非有限范围", () => {
    it("Infinity 范围返回空，而不是原地空转", () => {
        expect(buildTempoGridLines({ ...baseArgs, startSec: Infinity, endSec: Infinity })).toEqual(
            [],
        );
    });

    it("只有右端是 Infinity 时同样返回空", () => {
        expect(buildTempoGridLines({ ...baseArgs, startSec: 0, endSec: Infinity })).toEqual([]);
    });

    it("NaN 范围返回空", () => {
        expect(
            buildTempoGridLines({ ...baseArgs, startSec: Number.NaN, endSec: Number.NaN }),
        ).toEqual([]);
    });

    it("正常范围仍然生成网格（护栏没有误伤）", () => {
        const lines = buildTempoGridLines({ ...baseArgs, startSec: 0, endSec: 4 });
        expect(lines.length).toBeGreaterThan(0);
    });
});

describe("buildTimelineTicks · 退化的缩放", () => {
    const axis = (pxPerSec: number): TimelineAxis => ({
        pxPerSec,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        viewportWidthPx: 1200,
        dpr: 1,
    });
    const args = {
        bpm: 120,
        beatsPerBar: 4,
        grid: "1/8" as const,
        primaryUnit: "barBeats" as const,
        secondaryUnit: "none" as const,
        minLabelSpacingPx: 110,
    };

    /*
     * 【退化轴：不投影，也不假装投影】
     *
     * `pxPerSec <= 0` 或非有限时，"秒 → 像素"这个映射根本不存在。早期实现会把它
     * 钳成 `1e-9`，于是 `像素 / pxPerSec` 变成 `1.2e12` 秒的视口跨度 —— 生成循环
     * 真的去铺满它，测试进程的堆当场被打爆（4 GB）。
     *
     * 因此这里的判据是"返回空"，而不是"返回一个不太长的数组"：一段无意义的刻度
     * 比没有刻度更难查。
     */
    it("pxPerSec 为 0 时返回空刻度（不铺满无穷远）", () => {
        expect(buildTimelineTicks({ ...args, axis: axis(0) })).toEqual([]);
    });

    it("pxPerSec 为负 / NaN 时同样返回空刻度", () => {
        expect(buildTimelineTicks({ ...args, axis: axis(-5) })).toEqual([]);
        expect(buildTimelineTicks({ ...args, axis: axis(Number.NaN) })).toEqual([]);
        expect(buildTimelineTicks({ ...args, axis: axis(Number.POSITIVE_INFINITY) })).toEqual([]);
    });

    it("正常缩放仍然产出刻度（护栏没有误伤）", () => {
        expect(buildTimelineTicks({ ...args, axis: axis(120) }).length).toBeGreaterThan(0);
    });
});
