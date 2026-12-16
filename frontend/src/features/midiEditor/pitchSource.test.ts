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
    normalizePitchSourceState,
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
