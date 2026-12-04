/**
 * 笔画后处理链：纯函数，逐值可测。
 *
 * 【为什么这一组必须存在】平滑原本是提交**之后**的一个独立步骤（读回 → 平滑 →
 * 再写一次）。搬进提交之后，"平滑到底改了什么"必须能在没有画布、没有 Redux、
 * 没有 IPC 的地方逐值验证 —— 否则唯一的判据只剩"松手后看起来对"。
 */
import { describe, expect, it } from "vitest";

import { drawSmoothSigmaMsFromStrength, smoothCurveGaussian } from "./paramSmoothing";
import {
    DRAW_POST_PROCESSORS,
    gaussianSmoothingProcessor,
    readDenseRange,
    runStrokePostProcessors,
    type StrokePostProcessContext,
} from "./strokePostProcess";

const FRAME_MS = 5;
const identity = (value: number): number => value;

function ctx(overrides: Partial<StrokePostProcessContext> = {}): StrokePostProcessContext {
    return {
        param: "volume",
        framePeriodMs: FRAME_MS,
        minFrame: 0,
        maxFrame: 31,
        strength: 100,
        clamp: identity,
        ...overrides,
    };
}

/** 一条台阶：平滑后必然变成斜坡。 */
const STEP = [...new Array<number>(16).fill(1.8), ...new Array<number>(16).fill(0.4)];

describe("gaussianSmoothingProcessor", () => {
    it("强度 0 ⇒ 返回 null（与没有这条链逐值相同）", () => {
        expect(gaussianSmoothingProcessor(STEP, ctx({ strength: 0 }))).toBeNull();
    });

    it("强度 1 / 50 / 100 的输出与 smoothCurveGaussian 逐值一致", () => {
        for (const strength of [1, 50, 100]) {
            const sigmaMs = drawSmoothSigmaMsFromStrength(strength);
            const expected = smoothCurveGaussian([...STEP], {
                sigmaMs,
                framePeriodMs: FRAME_MS,
            });
            const actual = gaussianSmoothingProcessor(STEP, ctx({ strength }));
            expect(actual, `strength=${strength}`).not.toBeNull();
            expect(actual, `strength=${strength}`).toEqual(expected);
        }
    });

    it("强度越大越平：台阶中段的斜率单调变缓", () => {
        const slopeAt = (strength: number): number => {
            const out = gaussianSmoothingProcessor(STEP, ctx({ strength }))!;
            // 取台阶正中两侧的差分：σ 越大，过渡越宽、这里越平。
            return Math.abs(out[17]! - out[15]!);
        };
        expect(slopeAt(100)).toBeLessThan(slopeAt(50));
        expect(slopeAt(50)).toBeLessThan(slopeAt(1));
    });

    it("pitch 的 0 哨兵帧既不参与也不被改写", () => {
        const values = [0, 0, 60, 60, 62, 62, 0, 0];
        const out = gaussianSmoothingProcessor(
            values,
            ctx({ param: "pitch", strength: 100, maxFrame: values.length - 1 }),
        )!;
        expect(out[0]).toBe(0);
        expect(out[1]).toBe(0);
        expect(out[6]).toBe(0);
        expect(out[7]).toBe(0);
        // 有声帧被平滑（不再逐值相同），且仍在原位附近。
        expect(out[2]).not.toBe(60);
        expect(Math.abs(out[2]! - 60)).toBeLessThan(1);
    });

    it("输出按 ctx.clamp 钳制（与提交同一口径）", () => {
        const clamped = gaussianSmoothingProcessor(
            STEP,
            ctx({ strength: 100, clamp: (value) => Math.min(1.0, Math.max(0.5, value)) }),
        )!;
        for (const value of clamped) {
            expect(value).toBeGreaterThanOrEqual(0.5);
            expect(value).toBeLessThanOrEqual(1.0);
        }
    });

    it("少于两帧时不做任何事", () => {
        expect(gaussianSmoothingProcessor([1.5], ctx())).toBeNull();
    });
});

describe("runStrokePostProcessors", () => {
    it("默认链就是平滑；强度 0 时整条链返回 null", () => {
        expect(DRAW_POST_PROCESSORS).toHaveLength(1);
        expect(runStrokePostProcessors(STEP, ctx({ strength: 0 }))).toBeNull();
        expect(runStrokePostProcessors(STEP, ctx({ strength: 100 }))).toEqual(
            gaussianSmoothingProcessor(STEP, ctx({ strength: 100 })),
        );
    });

    it("链按声明顺序串起来：后一个吃前一个的输出", () => {
        const seen: number[][] = [];
        const first = (dense: readonly number[]): number[] => {
            seen.push([...dense]);
            return dense.map((value) => value + 1);
        };
        const second = (dense: readonly number[]): number[] => {
            seen.push([...dense]);
            return dense.map((value) => value * 2);
        };
        const out = runStrokePostProcessors([1, 2], ctx(), [first, second]);
        expect(out).toEqual([4, 6]);
        expect(seen[0]).toEqual([1, 2]);
        expect(seen[1]).toEqual([2, 3]);
    });
});

describe("readDenseRange", () => {
    const fromArray = (values: Array<number | undefined>) => ({
        valueAt: (frame: number) => values[frame],
    });

    it("取出区间并标出被覆盖的帧", () => {
        const range = readDenseRange(fromArray([1, 2, undefined, 4]), 0, 3)!;
        expect(range.dense).toEqual([1, 2, 2, 4]);
        expect(range.defined).toEqual([true, true, false, true]);
    });

    it("区间里一个值都没有 ⇒ null（不该跑后处理）", () => {
        expect(readDenseRange(fromArray([undefined, undefined]), 0, 1)).toBeNull();
    });

    it("前缀没有值时用第一个已知值回填（高斯核不能吃 NaN）", () => {
        const range = readDenseRange(fromArray([undefined, undefined, 5, 6]), 0, 3)!;
        expect(range.dense).toEqual([5, 5, 5, 6]);
        expect(range.defined).toEqual([false, false, true, true]);
    });

    it("区间按闭区间取，越界帧读成 undefined", () => {
        const range = readDenseRange(fromArray([1]), 0, 2)!;
        expect(range.dense).toEqual([1, 1, 1]);
        expect(range.defined).toEqual([true, false, false]);
    });
});
