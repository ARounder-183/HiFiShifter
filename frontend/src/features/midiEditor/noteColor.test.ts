/**
 * 音符着色模式与时值标签。
 *
 * 【要钉死什么】三种模式**互斥且各自说一件事**：通道 = 身份、力度 = 强弱、
 * 音高 = 音级。任何两种模式在同一枚音符上必须给出**不同**的颜色（否则"切了模式
 * 但看不出来"就是这条功能的全部症状），而 `channel` 必须与身份调色板逐字一致
 * （它是既有行为，不能被新功能顺带改掉）。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_NOTE_COLOR_MODES,
    normalizeNoteColorMode,
    noteColorFor,
    noteLengthLabel,
} from "./noteColor";
import type { MidiChannelPaint } from "./channelIdentity";

const PAINT: MidiChannelPaint = {
    fill: "#123456",
    selectedFill: "#345678",
    selectedBorder: "#abcdef",
    border: "#010101",
    text: "#ffffff",
    chip: "#111111",
};

const channelPaint = () => PAINT;

const NOTE = { note: 60, velocity: 100, channel: 3 };

describe("noteColorFor", () => {
    it("channel 模式与身份调色板逐字一致（既有行为不变）", () => {
        const color = noteColorFor({
            mode: "channel",
            note: NOTE,
            channelPaint,
            theme: "dark",
        });
        expect(color).toEqual({
            fill: PAINT.fill,
            selectedFill: PAINT.selectedFill,
            text: PAINT.text,
        });
    });

    it("三种模式对同一枚音符给出不同颜色（切模式必须看得见）", () => {
        const seen = MIDI_NOTE_COLOR_MODES.map(
            (mode) => noteColorFor({ mode, note: NOTE, channelPaint, theme: "dark" }).fill,
        );
        expect(new Set(seen).size).toBe(MIDI_NOTE_COLOR_MODES.length);
    });

    it("力度模式：力度越大越亮，且只有一个色相", () => {
        const hueOf = (fill: string) => Number(/hsl\((\d+)/.exec(fill)?.[1] ?? NaN);
        const lightOf = (fill: string) => Number(/ (\d+)%\)$/.exec(fill)?.[1] ?? NaN);
        const soft = noteColorFor({
            mode: "velocity",
            note: { ...NOTE, velocity: 10 },
            channelPaint,
            theme: "dark",
        });
        const loud = noteColorFor({
            mode: "velocity",
            note: { ...NOTE, velocity: 120 },
            channelPaint,
            theme: "dark",
        });
        expect(lightOf(loud.fill)).toBeGreaterThan(lightOf(soft.fill));
        expect(hueOf(loud.fill)).toBe(hueOf(soft.fill));
    });

    it("力度模式：力度 0 被夹到 1（0 在 SMF 里是 note-off）", () => {
        const zero = noteColorFor({
            mode: "velocity",
            note: { ...NOTE, velocity: 0 },
            channelPaint,
            theme: "dark",
        });
        const one = noteColorFor({
            mode: "velocity",
            note: { ...NOTE, velocity: 1 },
            channelPaint,
            theme: "dark",
        });
        expect(zero.fill).toBe(one.fill);
    });

    it("音高模式：同音级同色，八度无关（旋律移到另一个八度仍同色）", () => {
        const c4 = noteColorFor({
            mode: "pitch",
            note: { ...NOTE, note: 60 },
            channelPaint,
            theme: "dark",
        });
        const c5 = noteColorFor({
            mode: "pitch",
            note: { ...NOTE, note: 72 },
            channelPaint,
            theme: "dark",
        });
        const cSharp = noteColorFor({
            mode: "pitch",
            note: { ...NOTE, note: 61 },
            channelPaint,
            theme: "dark",
        });
        expect(c4.fill).toBe(c5.fill);
        expect(cSharp.fill).not.toBe(c4.fill);
    });

    it("音高模式：负音高也落在 12 个色相里（不出现 NaN）", () => {
        const color = noteColorFor({
            mode: "pitch",
            note: { ...NOTE, note: -1 },
            channelPaint,
            theme: "dark",
        });
        expect(color.fill).toMatch(/^hsl\(\d+ \d+% \d+%\)$/);
    });

    it("文字色跟着填充的明暗走（亮底黑字、深底白字）", () => {
        const bright = noteColorFor({
            mode: "velocity",
            note: { ...NOTE, velocity: 127 },
            channelPaint,
            theme: "light",
        });
        const dark = noteColorFor({
            mode: "velocity",
            note: { ...NOTE, velocity: 1 },
            channelPaint,
            theme: "dark",
        });
        expect(bright.text).not.toBe(dark.text);
    });
});

describe("normalizeNoteColorMode", () => {
    it("枚举外的一切退回 channel", () => {
        expect(normalizeNoteColorMode("velocity")).toBe("velocity");
        expect(normalizeNoteColorMode("pitch")).toBe("pitch");
        expect(normalizeNoteColorMode("rainbow")).toBe("channel");
        expect(normalizeNoteColorMode(undefined)).toBe("channel");
        expect(normalizeNoteColorMode(3)).toBe("channel");
    });
});

describe("noteLengthLabel", () => {
    it("120 BPM 下的标准时值", () => {
        // 120 BPM ⇒ 一拍 0.5 s。
        expect(noteLengthLabel(2, 120)).toBe("1/1"); // 4 拍
        expect(noteLengthLabel(1, 120)).toBe("1/2"); // 2 拍
        expect(noteLengthLabel(0.5, 120)).toBe("1/4"); // 1 拍
        expect(noteLengthLabel(0.25, 120)).toBe("1/8");
        expect(noteLengthLabel(0.125, 120)).toBe("1/16");
        expect(noteLengthLabel(0.0625, 120)).toBe("1/32");
    });

    it("时值只与**拍数**有关：60 BPM 下的 1 秒是 1/4", () => {
        expect(noteLengthLabel(1, 60)).toBe("1/4");
        expect(noteLengthLabel(1, 120)).toBe("1/2");
    });

    it("零 / 负 / 非有限时值不产生标签", () => {
        expect(noteLengthLabel(0, 120)).toBe("");
        expect(noteLengthLabel(-1, 120)).toBe("");
        expect(noteLengthLabel(Number.NaN, 120)).toBe("");
    });

    it("极端时值被夹进 [1/1, 1/64]（不出现 1/512）", () => {
        expect(noteLengthLabel(30, 120)).toBe("1/1");
        expect(noteLengthLabel(0.001, 120)).toBe("1/64");
    });

    it("非法 BPM 退回 120（标签永远读得出来）", () => {
        expect(noteLengthLabel(0.5, 0)).toBe("1/4");
        expect(noteLengthLabel(0.5, Number.NaN)).toBe("1/4");
    });
});
