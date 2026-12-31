/**
 * 音高来源的**状态**归一化与补丁载荷。
 *
 * 钉住报告 3 的两条语义：
 * 1. 关闭不等于忘掉规则（`options` 在 `enabled=false` 时仍然可读）；
 * 2. 一次写入只带**改动的字段**（关掉来源不得顺手重置规则）。
 */
import { describe, expect, it } from "vitest";

import {
    DEFAULT_MIDI_PITCH_SOURCE,
    DEFAULT_PITCH_SOURCE_STATE,
    channelNoteCounts,
    normalizePitchSourceState,
    pitchSourceSignature,
    toBackendPitchSourceUpdate,
} from "./pitchSource";

describe("normalizePitchSourceState", () => {
    it("新形状原样读回", () => {
        const state = normalizePitchSourceState({
            enabled: true,
            options: { channels: 1 << 3, flatten: "lowest", fillGaps: true },
        });
        expect(state.enabled).toBe(true);
        expect(state.options).toEqual({ channels: 1 << 3, flatten: "lowest", fillGaps: true });
    });

    it("关闭状态下规则仍然保留（报告 3 的核心）", () => {
        const state = normalizePitchSourceState({
            enabled: false,
            options: { channels: 1 << 2, flatten: "lowest", fillGaps: false },
        });
        expect(state.enabled).toBe(false);
        expect(state.options.channels).toBe(1 << 2);
        expect(state.options.flatten).toBe("lowest");
    });

    it("旧规则形状 = 已启用", () => {
        const state = normalizePitchSourceState({
            channels: 0b0101,
            flatten: "lowest",
            fill_gaps: true,
        });
        expect(state.enabled).toBe(true);
        expect(state.options).toEqual({ channels: 0b0101, flatten: "lowest", fillGaps: true });
    });

    it("布尔 / 空值 / 垃圾值都落到安全默认", () => {
        expect(normalizePitchSourceState(null)).toEqual(DEFAULT_PITCH_SOURCE_STATE);
        expect(normalizePitchSourceState(false)).toEqual(DEFAULT_PITCH_SOURCE_STATE);
        expect(normalizePitchSourceState(42)).toEqual(DEFAULT_PITCH_SOURCE_STATE);
        const legacyTrue = normalizePitchSourceState(true);
        expect(legacyTrue.enabled).toBe(true);
        expect(legacyTrue.options).toEqual(DEFAULT_MIDI_PITCH_SOURCE);
    });

    it("enabled 但缺 options 时用默认规则（不产生 undefined）", () => {
        const state = normalizePitchSourceState({ enabled: true });
        expect(state.enabled).toBe(true);
        expect(state.options).toEqual(DEFAULT_MIDI_PITCH_SOURCE);
    });
});

describe("channelNoteCounts", () => {
    it("16 个通道的真实音符数（静音音符也计数；越界通道忽略）", () => {
        const counts = channelNoteCounts([
            { channel: 0 },
            { channel: 0 },
            { channel: 2 },
            { channel: 15 },
            { channel: -1 },
            { channel: 16 },
            { channel: Number.NaN },
        ]);
        expect(counts).toHaveLength(16);
        expect(counts[0]).toBe(2);
        expect(counts[2]).toBe(1);
        expect(counts[15]).toBe(1);
        expect(counts.reduce((a, b) => a + b, 0)).toBe(4);
    });

    it("空音符表 → 16 个 0", () => {
        expect(channelNoteCounts([])).toEqual(new Array(16).fill(0));
    });
});

describe("pitchSourceSignature", () => {
    const OPTIONS = { channels: 1 << 2, flatten: "lowest" as const, fillGaps: true };

    it("enabled / channels / flatten / fillGaps 每一项变化都会改签名", () => {
        const base = pitchSourceSignature({ enabled: false, options: OPTIONS });
        expect(pitchSourceSignature({ enabled: true, options: OPTIONS })).not.toBe(base);
        expect(
            pitchSourceSignature({ enabled: false, options: { ...OPTIONS, channels: 1 } }),
        ).not.toBe(base);
        expect(
            pitchSourceSignature({ enabled: false, options: { ...OPTIONS, flatten: "highest" } }),
        ).not.toBe(base);
        expect(
            pitchSourceSignature({ enabled: false, options: { ...OPTIONS, fillGaps: false } }),
        ).not.toBe(base);
    });

    it("provenance 的 id / takeId / sourceName 也进签名", () => {
        const state = { enabled: true, options: OPTIONS };
        const reference = { clipId: "src", takeId: "t1", sourceName: "Bass" };
        const base = pitchSourceSignature(state, reference);
        expect(pitchSourceSignature(state, { ...reference, clipId: "other" })).not.toBe(base);
        expect(pitchSourceSignature(state, { ...reference, takeId: "t2" })).not.toBe(base);
        expect(pitchSourceSignature(state, { ...reference, sourceName: "Piano" })).not.toBe(base);
        // 缺省出处与 null 同义。
        expect(pitchSourceSignature(state)).toBe(pitchSourceSignature(state, null));
    });

    it("归一化后相同 → 签名相同（旧形状与新形状）", () => {
        expect(pitchSourceSignature({ channels: 1 << 2, flatten: "lowest", fill_gaps: true })).toBe(
            pitchSourceSignature({ enabled: true, options: OPTIONS }),
        );
    });
});

describe("toBackendPitchSourceUpdate", () => {
    it("只带开关时没有 options（关掉来源不得顺手重置规则）", () => {
        expect(toBackendPitchSourceUpdate({ enabled: false })).toEqual({ enabled: false });
    });

    it("只带规则时没有 enabled", () => {
        const update = toBackendPitchSourceUpdate({
            options: { channels: 1, flatten: "highest", fillGaps: false },
        });
        expect(update.enabled).toBeUndefined();
        expect(update.options).toEqual({ channels: 1, flatten: "highest", fill_gaps: false });
    });

    it("两者都给时都发（一次点击 = 一个撤销步）", () => {
        const update = toBackendPitchSourceUpdate({
            enabled: true,
            options: { channels: 0xffff, flatten: "lowest", fillGaps: true },
        });
        expect(update).toEqual({
            enabled: true,
            options: { channels: 0xffff, flatten: "lowest", fill_gaps: true },
        });
    });
});
