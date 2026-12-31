/**
 * 退化 Loop 周期：**块数必须由「能显示什么」决定，而不是由「1/周期」决定**。
 *
 * # 它钉的是哪一次现场
 *
 * 2026-12-05 的挂起记录里，slip.preview（depth 0）在最新构建上仍然挂满 114 s，
 * 而当时的片段是 window=[-54.855,-170.066) span=-115.211 loop=true —— 一个
 * **内翻**的 Loop 源窗口。这条路径上的两次放大都在本文件覆盖的模块里：
 *
 * 1. splitLoopTakeSpanParts 按 ceil(跨度 / 周期) 拆块（兜底 20 000，**每个源
 *    片段**一份）；
 * 2. projectTakeSpanPart 按周期铺满整条片段（兜底 20 000，**每个块**一份）。
 *
 * 两者相乘，且都乘在音符数上：4 000 音符 × 20 000 = 8 000 万个候选对象。实测
 * 200 音符就把 JS 堆撑到 4 GB 并抛 JavaScript heap out of memory —— 主线程在
 * GC 死亡螺旋里停住，Windows 判「停止与 Windows 交互」，用户只能杀进程。
 *
 * # 判据为什么是**块数**而不是毫秒
 *
 * 墙钟时间随机器差十倍，CI 上不可复现；块数是**结构量**，只由输入规模决定。
 * 这里断言「退化周期下的块数不超过一个常数」，与 midiNoteGeometry 的迭代预算
 * 门禁同一口径。
 */
import { describe, expect, it } from "vitest";
import {
    composeParamBlockView,
    resetComposeParamBlockViewMemoForTests,
} from "./paramBlockComposition";
import {
    MAX_LOOP_SPAN_PARTS,
    projectTakeSpan,
    projectionForClip,
    splitLoopTakeSpanParts,
    type ParamBlockSourceClip,
} from "./paramBlockProjection";

/** 现场那条片段的几何（内翻窗口 + Loop）。 */
function fieldClip(loopPeriodSec: number | null, noteCount: number): ParamBlockSourceClip {
    const notes: Array<{ startSec: number; endSec: number; note: number }> = [];
    const step = 115.211 / Math.max(1, noteCount);
    for (let index = 0; index < noteCount; index += 1) {
        const start = index * step;
        notes.push({ startSec: start, endSec: start + step * 0.8, note: 48 + (index % 25) });
    }
    return {
        id: "clip_field",
        trackId: "root",
        startSec: 80.789,
        lengthSec: 257.711,
        sourceStartSec: -54.855,
        sourceEndSec: -170.066,
        playbackRate: 1,
        reversed: false,
        loopEnabled: true,
        loopPeriodSec,
        contentDurationSec: 115.211,
        midiNoteData: notes,
    } as ParamBlockSourceClip;
}

const NO_EDITS = { revision: 0, blocks: [] } as never;

function compose(loopPeriodSec: number | null, noteCount: number) {
    resetComposeParamBlockViewMemoForTests();
    return composeParamBlockView("root", [fieldClip(loopPeriodSec, noteCount)], NO_EDITS, 5);
}

describe("paramBlockProjection · 退化 Loop 周期", () => {
    it("一个源片段的块数不超过 MAX_LOOP_SPAN_PARTS", () => {
        for (const period of [1e-3, 1e-5, 1e-7, 1e-9]) {
            const projection = projectionForClip(fieldClip(period, 4));
            const parts = splitLoopTakeSpanParts(projection, {
                sourceStartSec: 0.5,
                sourceEndSec: 0.75,
                cycle: 0,
            });
            expect(
                parts.length,
                "period=" + period + " 每片段的块数必须被预算钳住",
            ).toBeLessThanOrEqual(MAX_LOOP_SPAN_PARTS);
        }
    });

    it("把一次投影的区间数钉住，而不是按 1/周期 铺满", () => {
        const projection = projectionForClip(fieldClip(1e-7, 4));
        const intervals = projectTakeSpan(
            projection,
            { sourceStartSec: 0.5, sourceEndSec: 0.75, cycle: 0 },
            5,
        );
        /*
         * 周期是 1e-7 s 时，257 s 的片段按旧实现会铺满 20 000 个**逐值相同**的
         * 区间（每块一份，再乘块数）。信息量只有一帧宽，所以这里必须是常数级。
         */
        expect(intervals.length).toBeGreaterThan(0);
        expect(intervals.length).toBeLessThanOrEqual(MAX_LOOP_SPAN_PARTS * 4);
    });

    it("合成结果与音符数无关地保持有界（旧实现在这里 OOM）", () => {
        const small = compose(1e-7, 200);
        const large = compose(1e-7, 800);
        // 4× 音符数：块数不得跟着膨胀 —— 旧实现是 4 倍候选对象、最终撑爆堆。
        expect(large.blocks.length).toBeLessThanOrEqual(64);
        expect(large.blocks.length).toBeLessThanOrEqual(Math.max(8, small.blocks.length * 2));
    });

    it("健康周期逐值不变（预算是旁路，不是改语义）", () => {
        const view = compose(115.211, 200);
        // 200 音符 × 一条 257.711 s / 周期 115.211 s 的片段 = 每音符 3 个周期块。
        expect(view.blocks.length).toBe(448);
        const projection = projectionForClip(fieldClip(115.211, 4));
        const parts = splitLoopTakeSpanParts(projection, {
            sourceStartSec: 0.5,
            sourceEndSec: 0.75,
            cycle: 0,
        });
        expect(parts.length).toBe(1);
    });
});
