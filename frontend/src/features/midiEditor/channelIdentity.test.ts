/**
 * 通道身份色板的三条硬指标。
 *
 * 1. 16 个填充两两可分（ΔE ≥ 10，CIE76）；
 * 2. 每个填充与它自己的文字色对比度 ≥ 4.5（WCAG AA）—— 音符里要能读出音名；
 * 3. 两套主题**同色相**（切主题时"哪条是哪个通道"不重新洗牌）。
 *
 * 这三条都是"肉眼说了不算"的量：色觉障碍、浅色主题、125% 缩放下的细音符，
 * 任何一处不达标都只能靠算术发现。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_CHANNEL_COUNT,
    MIDI_CHANNEL_PAINT_DARK,
    MIDI_CHANNEL_PAINT_LIGHT,
    isChannelAudible,
    midiChannelMutedFill,
    midiChannelPaint,
} from "./channelIdentity";

type Rgb = [number, number, number];

function parse(color: string): Rgb {
    const match = /rgba?\(([^)]+)\)/.exec(color);
    if (!match) throw new Error("not an rgb color: " + color);
    const parts = match[1]!.split(",").map((value) => Number(value.trim()));
    return [parts[0]!, parts[1]!, parts[2]!];
}

function alphaOf(color: string): number {
    const match = /rgba\(([^)]+)\)/.exec(color);
    if (!match) return 1;
    const parts = match[1]!.split(",").map((value) => Number(value.trim()));
    return parts.length >= 4 ? parts[3]! : 1;
}

function relativeLuminance([r, g, b]: Rgb): number {
    const channel = (value: number) => {
        const v = value / 255;
        return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
}

/** 文字色是半透明的：先按 alpha 合成到底色上再算对比度。 */
function composite(fg: Rgb, bg: Rgb, alpha: number): Rgb {
    return [
        Math.round(fg[0] * alpha + bg[0] * (1 - alpha)),
        Math.round(fg[1] * alpha + bg[1] * (1 - alpha)),
        Math.round(fg[2] * alpha + bg[2] * (1 - alpha)),
    ];
}

function contrast(a: Rgb, b: Rgb): number {
    const la = relativeLuminance(a);
    const lb = relativeLuminance(b);
    return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

function toLab([r, g, b]: Rgb): [number, number, number] {
    const channel = (value: number) => {
        const v = value / 255;
        return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    };
    const R = channel(r);
    const G = channel(g);
    const B = channel(b);
    const x = (R * 0.4124 + G * 0.3576 + B * 0.1805) / 0.95047;
    const y = R * 0.2126 + G * 0.7152 + B * 0.0722;
    const z = (R * 0.0193 + G * 0.1192 + B * 0.9505) / 1.08883;
    const f = (value: number) => (value > 0.008856 ? Math.cbrt(value) : 7.787 * value + 16 / 116);
    const fx = f(x);
    const fy = f(y);
    const fz = f(z);
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function deltaE(a: Rgb, b: Rgb): number {
    const la = toLab(a);
    const lb = toLab(b);
    return Math.hypot(la[0] - lb[0], la[1] - lb[1], la[2] - lb[2]);
}

function hueOf([r, g, b]: Rgb): number {
    const rn = r / 255;
    const gn = g / 255;
    const bn = b / 255;
    const max = Math.max(rn, gn, bn);
    const min = Math.min(rn, gn, bn);
    const delta = max - min;
    if (delta < 1e-9) return 0;
    let hue: number;
    if (max === rn) hue = ((gn - bn) / delta) % 6;
    else if (max === gn) hue = (bn - rn) / delta + 2;
    else hue = (rn - gn) / delta + 4;
    return (((hue * 60) % 360) + 360) % 360;
}

describe("通道身份色板", () => {
    it("16 个填充两两可分（ΔE ≥ 10）", () => {
        for (const palette of [MIDI_CHANNEL_PAINT_DARK, MIDI_CHANNEL_PAINT_LIGHT]) {
            expect(palette).toHaveLength(16);
            for (let a = 0; a < palette.length; a += 1) {
                for (let b = a + 1; b < palette.length; b += 1) {
                    const distance = deltaE(parse(palette[a]!.fill), parse(palette[b]!.fill));
                    expect({ a, b, distance: distance >= 10 }).toEqual({ a, b, distance: true });
                }
            }
        }
    });

    it("每个填充与自己的文字色对比度 ≥ 4.5", () => {
        for (const palette of [MIDI_CHANNEL_PAINT_DARK, MIDI_CHANNEL_PAINT_LIGHT]) {
            for (const paint of palette) {
                const fill = parse(paint.fill);
                const text = composite(parse(paint.text), fill, alphaOf(paint.text));
                expect({ fill: paint.fill, ratio: contrast(fill, text) >= 4.5 }).toEqual({
                    fill: paint.fill,
                    ratio: true,
                });
            }
        }
    });

    it("两套主题的色相序列完全相同", () => {
        for (let channel = 0; channel < 16; channel += 1) {
            const dark = hueOf(parse(MIDI_CHANNEL_PAINT_DARK[channel]!.fill));
            const light = hueOf(parse(MIDI_CHANNEL_PAINT_LIGHT[channel]!.fill));
            const diff = Math.abs(dark - light);
            expect(Math.min(diff, 360 - diff)).toBeLessThanOrEqual(1);
            // 相邻通道之间确实在转。
            expect(
                Math.abs(hueOf(parse(MIDI_CHANNEL_PAINT_DARK[channel]!.fill)) - channel * 22.5),
            ).toBeLessThanOrEqual(1);
        }
    });

    it("越界通道回绕而不是崩", () => {
        expect(midiChannelPaint(16, "dark")).toBe(MIDI_CHANNEL_PAINT_DARK[0]);
        expect(midiChannelPaint(-1, "dark")).toBe(MIDI_CHANNEL_PAINT_DARK[15]);
        expect(midiChannelPaint(Number.NaN, "light")).toBe(MIDI_CHANNEL_PAINT_LIGHT[0]);
    });
});

describe("静音填充与可听判定", () => {
    it("静音填充两套主题都是中性灰（不属于任何通道色相）", () => {
        for (const theme of ["dark", "light"] as const) {
            const fill = parse(midiChannelMutedFill(theme));
            const max = Math.max(fill[0], fill[1], fill[2]);
            const min = Math.min(fill[0], fill[1], fill[2]);
            // 中性 = 三个分量彼此接近（色相不参与表达）。
            expect(max - min).toBeLessThanOrEqual(60);
            for (let channel = 0; channel < MIDI_CHANNEL_COUNT; channel += 1) {
                expect(fill).not.toEqual(parse(midiChannelPaint(channel, theme).fill));
            }
        }
    });

    it("掩码判定：全开 / 全关 / 单通道 / 越界", () => {
        expect(isChannelAudible(0xffff, 0)).toBe(true);
        expect(isChannelAudible(0xffff, 15)).toBe(true);
        expect(isChannelAudible(0, 0)).toBe(false);
        expect(isChannelAudible(1 << 2, 2)).toBe(true);
        expect(isChannelAudible(1 << 2, 3)).toBe(false);
        // 越界按 0..15 回绕，与取色同一套归一化。
        expect(isChannelAudible(1 << 2, 18)).toBe(true);
        expect(isChannelAudible(Number.NaN, 5)).toBe(true);
    });
});
