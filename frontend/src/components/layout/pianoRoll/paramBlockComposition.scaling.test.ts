/**
 * 参数块合成的**复杂度**门禁。
 *
 * 【为什么需要一条按规模而非按输出的测试】2026-12-05 的挂起不是"某个值算错"，
 * 而是「每帧的代价随音符数**平方**增长」：一条 115 s / 4000 音符的 MIDI Take
 * 生成约 4000 个 auto 块，而 `composeParamBlockView` 的占位集合当时是无序、
 * 可重叠、只增不减的数组，每个候选块都要从头扫一遍 —— 约 800 万次内层迭代。
 * 实测（Chromium CPU profile）单帧主线程 **1.25 s**；Slip 每帧走一遍，于是
 * 「按住 Alt 拖一下」= 窗口无响应。
 *
 * 【为什么用相对增长而不是绝对耗时】绝对阈值取决于机器与 CI 负载，必然要么
 * 过松（测不出回归）要么偶发失败。这里量的是**4 倍输入的增长倍率**：线性实现
 * 约 8 倍，平方实现是 64 倍。取 20 作为分界线，两侧都留了 2.5 倍余量；再配合"取 3 次
 * 最小值 + 先热身"把计时噪声压下去。
 */
import { describe, expect, it } from "vitest";

import { composeParamBlockView } from "./paramBlockComposition";
import type { ParamBlockSourceClip } from "./paramBlockProjection";

/** 造一条带 `count` 个音节跨度（= count 个 auto 块）的片段。 */
function clipWithSpans(count: number, gapRatio: number): ParamBlockSourceClip {
    const step = 100 / count;
    const spans = Array.from({ length: count }, (_, index) => ({
        startSec: index * step,
        endSec: index * step + step * (1 - gapRatio),
    }));
    return {
        id: "clip",
        trackId: "root",
        startSec: 0,
        lengthSec: 100,
        sourceStartSec: 0,
        sourceEndSec: 100,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        syllableSpansSec: spans,
    };
}

/** 合成一次并返回耗时（毫秒）。 */
function once(count: number, gapRatio: number): { ms: number; blocks: number } {
    const clip = clipWithSpans(count, gapRatio);
    const started = performance.now();
    const view = composeParamBlockView(
        "root",
        [clip],
        { schemaVersion: 2, revision: 0, blocks: [] },
        5,
    );
    return { ms: performance.now() - started, blocks: view.blocks.length };
}

/** 热身一次后取 3 次最小值：JIT 与 GC 的单次抖动不该决定门禁结果。 */
function bestMs(count: number, gapRatio: number): { ms: number; blocks: number } {
    let best = once(count, gapRatio);
    for (let run = 0; run < 3; run += 1) {
        const next = once(count, gapRatio);
        if (next.ms < best.ms) best = next;
    }
    return best;
}

const SMALL = 2_000;
const LARGE = 16_000;
const MAX_RATIO = 20;

function assertLinear(gapRatio: number, label: string): void {
    const small = bestMs(SMALL, gapRatio);
    const large = bestMs(LARGE, gapRatio);
    expect(small.blocks).toBe(SMALL);
    expect(large.blocks).toBe(LARGE);
    const ratio = large.ms / Math.max(1, small.ms);
    expect(
        ratio,
        label +
            "：" +
            LARGE +
            " 块耗时是 " +
            SMALL +
            " 块的 " +
            ratio.toFixed(1) +
            " 倍（" +
            small.ms.toFixed(1) +
            "ms → " +
            large.ms.toFixed(1) +
            "ms）—— 平方复杂度回归",
    ).toBeLessThan(MAX_RATIO);
}

describe("paramBlockComposition 复杂度", () => {
    it("★ 相邻块（占位集合会合并成一段）必须线性", () => {
        assertLinear(0, "相邻块");
    });

    it("★ 互不相邻的块同样线性（不能靠「合并成一段」作弊）", () => {
        assertLinear(0.5, "离散块");
    });
});
