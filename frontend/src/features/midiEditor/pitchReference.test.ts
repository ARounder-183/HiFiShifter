/**
 * 音高参考压平策略的归一化边界。
 *
 * 这些值来自四个方向：后端 JSON（snake_case）、插件存档（可能是变体名）、
 * 旧工程（缺字段）、以及用户手选的通道号（可能越界）。归一化必须把这四种
 * 形态收敛到同一组值，否则"保存了但下次打开又变了"会重新出现。
 */
import { describe, expect, it } from "vitest";

import {
    DEFAULT_MIDI_PITCH_REFERENCE,
    clampPitchChannel,
    midiPitchFlattenLabelKey,
    normalizeMidiPitchFlatten,
    normalizeMidiPitchReference,
    sameMidiPitchFlatten,
    toBackendMidiPitchReference,
} from "./pitchReference";

describe("normalizeMidiPitchFlatten", () => {
    it("三种合法形态原样保留", () => {
        expect(normalizeMidiPitchFlatten("highest")).toBe("highest");
        expect(normalizeMidiPitchFlatten("lowest")).toBe("lowest");
        expect(normalizeMidiPitchFlatten({ channel: 3 })).toEqual({ channel: 3 });
    });

    it("缺省 / 垃圾值落回 highest（与后端 Default 一致）", () => {
        expect(normalizeMidiPitchFlatten(undefined)).toBe("highest");
        expect(normalizeMidiPitchFlatten(null)).toBe("highest");
        expect(normalizeMidiPitchFlatten("nonsense")).toBe("highest");
        expect(normalizeMidiPitchFlatten(42)).toBe("highest");
    });

    it("通道号夹到 0..15（NaN / 负数 / 越界都落地）", () => {
        expect(normalizeMidiPitchFlatten({ channel: 99 })).toEqual({ channel: 15 });
        expect(normalizeMidiPitchFlatten({ channel: -3 })).toEqual({ channel: 0 });
        expect(normalizeMidiPitchFlatten({ channel: Number.NaN })).toEqual({ channel: 0 });
    });

    it("保留变体名的序列化形态也能读回", () => {
        expect(normalizeMidiPitchFlatten({ Channel: 5 })).toEqual({ channel: 5 });
    });
});

describe("normalizeMidiPitchReference", () => {
    it("snake_case 的 fill_gaps 被读成 fillGaps", () => {
        expect(normalizeMidiPitchReference({ fill_gaps: true, flatten: "lowest" })).toEqual({
            fillGaps: true,
            flatten: "lowest",
        });
    });

    it("缺字段时用默认值", () => {
        expect(normalizeMidiPitchReference({})).toEqual(DEFAULT_MIDI_PITCH_REFERENCE);
        expect(normalizeMidiPitchReference(null)).toEqual(DEFAULT_MIDI_PITCH_REFERENCE);
    });
});

describe("toBackendMidiPitchReference", () => {
    it("输出后端字段名（snake_case）与变体形状", () => {
        expect(toBackendMidiPitchReference({ fillGaps: true, flatten: "highest" })).toEqual({
            fill_gaps: true,
            flatten: "highest",
        });
        expect(toBackendMidiPitchReference({ fillGaps: false, flatten: { channel: 7 } })).toEqual({
            fill_gaps: false,
            flatten: { channel: 7 },
        });
    });

    it("越界通道在出口再夹一次（防手改 JSON）", () => {
        expect(toBackendMidiPitchReference({ fillGaps: false, flatten: { channel: 40 } })).toEqual({
            fill_gaps: false,
            flatten: { channel: 15 },
        });
    });
});

describe("标签与比较", () => {
    it("三种形态各有自己的文案 key", () => {
        expect(midiPitchFlattenLabelKey("highest")).toBe("midi_pitch_reference_highest");
        expect(midiPitchFlattenLabelKey("lowest")).toBe("midi_pitch_reference_lowest");
        expect(midiPitchFlattenLabelKey({ channel: 2 })).toBe("midi_pitch_reference_channel");
    });

    it("sameMidiPitchFlatten 比较通道号而不是对象引用", () => {
        expect(sameMidiPitchFlatten({ channel: 2 }, { channel: 2 })).toBe(true);
        expect(sameMidiPitchFlatten({ channel: 2 }, { channel: 3 })).toBe(false);
        expect(sameMidiPitchFlatten("highest", "highest")).toBe(true);
        expect(sameMidiPitchFlatten("highest", "lowest")).toBe(false);
    });

    it("clampPitchChannel 对非数字返回 0", () => {
        expect(clampPitchChannel("abc")).toBe(0);
        expect(clampPitchChannel(2.6)).toBe(3);
    });
});
