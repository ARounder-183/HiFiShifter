/**
 * 铺音符的**迭代预算**：`maxIterations` 必须真的挡住「Loop 重复」的乘法。
 *
 * 【要钉死什么】旧实现先算 `count` 再降采样，于是 `count` 本身可以是一亿；
 * 降采样发生在转完之后，等于没有。而超预算时的抽稀只允许**降分辨率**：
 * 每一轮仍然覆盖整条片段，最后一段不能丢。
 *
 * 第二轮补充：预算的**缺省值**也必须是有限的。上一轮只给部分调用点补了参数，
 * 漏掉的那个（`buildMidiSourceLine`）就成了全仓唯一一处无界平铺 —— 而"漏掉一个
 * 调用点"这件事本身无法被代码阻止，只能靠"缺省即安全"。
 */
import { describe, expect, it } from "vitest";

import {
    buildMidiNoteOccurrences,
    MIDI_OCCURRENCE_ITERATIONS_DEFAULT,
    resolveOccurrenceIterationBudget,
    type MidiNoteLike,
} from "./midiNoteGeometry";

const notes: MidiNoteLike[] = Array.from({ length: 200 }, (_, index) => ({
    startSec: index * 0.001,
    endSec: index * 0.001 + 0.05,
    note: 48 + (index % 24),
}));

const loopArgs = {
    notes,
    clipLengthSec: 115,
    playbackRate: 1,
    reversed: false,
    loopEnabled: true,
    sourceStartSec: 0,
    sourceEndSec: 0.1,
    loopCycle: { cycleSec: 0.1, fwdAnchorSec: 0, revAnchorEndSec: 0.1 },
} as const;

describe("buildMidiNoteOccurrences · 迭代预算", () => {
    it("0.1 s Loop × 115 s 片段：不设预算时轮数爆炸（前提成立）", () => {
        // 200 音符 × 1151 轮 ≈ 23 万条。这条断言是下面那条的对照组。
        const unbounded = buildMidiNoteOccurrences({ ...loopArgs, maxOccurrences: 1_000_000 });
        expect(unbounded.length).toBeGreaterThan(100_000);
    });

    it("给 2 000 次迭代预算后输出被压到同量级", () => {
        const bounded = buildMidiNoteOccurrences({
            ...loopArgs,
            maxOccurrences: 1_000_000,
            maxIterations: 2_000,
        });
        expect(bounded.length).toBeLessThanOrEqual(2_000);
        expect(bounded.length).toBeGreaterThan(0);
    });

    it("抽稀后仍覆盖整条片段（尾部不丢）", () => {
        const bounded = buildMidiNoteOccurrences({
            ...loopArgs,
            maxOccurrences: 1_000_000,
            maxIterations: 2_000,
        });
        const last = bounded.reduce((max, item) => Math.max(max, item.endSec), 0);
        expect(last).toBeGreaterThan(loopArgs.clipLengthSec * 0.99);
        const first = bounded.reduce((min, item) => Math.min(min, item.startSec), Infinity);
        expect(first).toBeLessThan(loopArgs.clipLengthSec * 0.01);
    });

    it("非 Loop 不受迭代预算影响（每枚音符只有一轮）", () => {
        const plain = {
            notes,
            clipLengthSec: 10,
            playbackRate: 1,
            reversed: false,
            loopEnabled: false,
            sourceStartSec: 0,
            sourceEndSec: 10,
        } as const;
        const withoutBudget = buildMidiNoteOccurrences({ ...plain, maxOccurrences: 100_000 });
        const withBudget = buildMidiNoteOccurrences({
            ...plain,
            maxOccurrences: 100_000,
            maxIterations: 50,
        });
        expect(withBudget).toEqual(withoutBudget);
    });
});

describe("resolveOccurrenceIterationBudget · 缺省即安全", () => {
    it("不传 = 有限缺省（缺省绝不能是 Infinity）", () => {
        expect(resolveOccurrenceIterationBudget(undefined)).toBe(
            MIDI_OCCURRENCE_ITERATIONS_DEFAULT,
        );
        expect(Number.isFinite(MIDI_OCCURRENCE_ITERATIONS_DEFAULT)).toBe(true);
    });

    it("显式 Infinity 才是无界（逃生口保留）", () => {
        expect(resolveOccurrenceIterationBudget(Number.POSITIVE_INFINITY)).toBe(
            Number.POSITIVE_INFINITY,
        );
    });

    it("坏输入（NaN / 负数 / 0）落到安全缺省或 1，绝不变成无界", () => {
        expect(resolveOccurrenceIterationBudget(Number.NaN)).toBe(
            MIDI_OCCURRENCE_ITERATIONS_DEFAULT,
        );
        expect(resolveOccurrenceIterationBudget(-5)).toBe(1);
        expect(resolveOccurrenceIterationBudget(0)).toBe(1);
    });

    it("不传预算与显式传缺省值得到同一份结果（缺省值是唯一的）", () => {
        const plain = {
            notes,
            clipLengthSec: 8,
            playbackRate: 1,
            reversed: false,
            loopEnabled: true,
            sourceStartSec: 0,
            sourceEndSec: 8,
            loopCycle: { cycleSec: 0.5, fwdAnchorSec: 0, revAnchorEndSec: 8 },
            maxOccurrences: 50_000,
        } as const;
        expect(buildMidiNoteOccurrences(plain)).toEqual(
            buildMidiNoteOccurrences({
                ...plain,
                maxIterations: MIDI_OCCURRENCE_ITERATIONS_DEFAULT,
            }),
        );
    });
});

describe("buildMidiNoteOccurrences · 退化输入（G-08）", () => {
    it("★ 不传预算时，2 ns 周期下仍然有界且快速返回", () => {
        /*
         * 2 ns 是 `resolveLoopCycleDescriptor` 允许的**最小合法周期**
         * （它的下限是 `> 1e-9`），因此这是"真实输入能构造出的最坏情况"：
         * 115 s 的片段需要 5.7e10 轮平铺。
         */
        const degenerate = {
            notes,
            clipLengthSec: 115.211,
            playbackRate: 1,
            reversed: false,
            loopEnabled: true,
            sourceStartSec: 0,
            sourceEndSec: 115.211,
            loopCycle: { cycleSec: 2e-9, fwdAnchorSec: 0, revAnchorEndSec: 115.211 },
            maxOccurrences: 50_000,
        } as const;
        const started = performance.now();
        const occurrences = buildMidiNoteOccurrences(degenerate);
        const elapsedMs = performance.now() - started;
        // 上限是"桶数"的 2 倍（每个桶保留首尾两枚，见 maxOccurrences 的说明）。
        expect(occurrences.length).toBeLessThanOrEqual(2 * 50_000);
        // 5.7e10 轮在 2 s 内绝不可能转完 —— 这条断言就是"有界"本身。
        expect(elapsedMs).toBeLessThan(2_000);
    });

    it("0 / NaN / 1e-12 周期：终止且输出全是有限值", () => {
        const degenerateCycles = [
            { cycleSec: 0, fwdAnchorSec: 0, revAnchorEndSec: 0 },
            { cycleSec: Number.NaN, fwdAnchorSec: 0, revAnchorEndSec: 0 },
            { cycleSec: 1e-12, fwdAnchorSec: 0, revAnchorEndSec: 0 },
        ];
        for (const loopCycle of degenerateCycles) {
            const occurrences = buildMidiNoteOccurrences({
                notes: notes.slice(0, 20),
                clipLengthSec: 4,
                playbackRate: 1,
                reversed: false,
                loopEnabled: true,
                sourceStartSec: 0,
                sourceEndSec: 4,
                loopCycle,
            });
            for (const occurrence of occurrences) {
                expect(Number.isFinite(occurrence.startSec)).toBe(true);
                expect(Number.isFinite(occurrence.endSec)).toBe(true);
            }
        }
    });
});
