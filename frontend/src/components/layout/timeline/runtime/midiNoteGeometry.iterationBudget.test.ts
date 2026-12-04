/**
 * 铺音符的**迭代预算**：`maxIterations` 必须真的挡住「Loop 重复」的乘法。
 *
 * 【要钉死什么】旧实现先算 `count` 再降采样，于是 `count` 本身可以是一亿；
 * 降采样发生在转完之后，等于没有。而超预算时的抽稀只允许**降分辨率**：
 * 每一轮仍然覆盖整条片段，最后一段不能丢。
 */
import { describe, expect, it } from "vitest";

import { buildMidiNoteOccurrences, type MidiNoteLike } from "./midiNoteGeometry";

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
