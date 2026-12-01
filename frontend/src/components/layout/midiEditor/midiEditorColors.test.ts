/**
 * MIDI 编辑器配色表的单测。
 *
 * 钉住三件事：
 * 1. **通道身份色两两可分**（16 色，色相均匀分布 ⇒ 最小 ΔE 约 12.6）；
 * 2. **音符底色与卷帘底色的对比度达标**（浅色主题曾经因为沿用深色 hex 而不可读）；
 * 3. **播放头颜色与标尺同源**（必须是 `--qt-playhead` 变量，不能是字面色值）。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import {
    MIDI_CHANNEL_COLORS_DARK,
    MIDI_CHANNEL_COLORS_LIGHT,
    MIDI_CHANNEL_PALETTE_SIZE,
    resolveMidiChannelColor,
    resolveMidiEditorColors,
} from "./midiEditorColors";
import { PLAYHEAD_COLOR_TOKEN } from "../pianoRoll/colors";
import { getBuiltinThemeColors } from "../../../theme/defaultThemes";

function parseHex(hex: string): [number, number, number] {
    const value = hex.replace("#", "");
    return [
        parseInt(value.slice(0, 2), 16),
        parseInt(value.slice(2, 4), 16),
        parseInt(value.slice(4, 6), 16),
    ];
}

function parseCssColor(css: string): [number, number, number, number] {
    const match = /rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/.exec(
        css,
    );
    if (!match) throw new Error(`不是可解析的颜色：${css}`);
    return [
        Number(match[1]),
        Number(match[2]),
        Number(match[3]),
        match[4] == null ? 1 : Number(match[4]),
    ];
}

function composite(
    over: readonly [number, number, number, number],
    under: readonly [number, number, number],
): [number, number, number] {
    const a = over[3];
    return [
        over[0] * a + under[0] * (1 - a),
        over[1] * a + under[1] * (1 - a),
        over[2] * a + under[2] * (1 - a),
    ];
}

/** WCAG 相对亮度。 */
function relativeLuminance(rgb: readonly number[]): number {
    const channel = (value: number) => {
        const v = value / 255;
        return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * channel(rgb[0]) + 0.7152 * channel(rgb[1]) + 0.0722 * channel(rgb[2]);
}

function contrastRatio(a: readonly number[], b: readonly number[]): number {
    const la = relativeLuminance(a);
    const lb = relativeLuminance(b);
    const high = Math.max(la, lb);
    const low = Math.min(la, lb);
    return (high + 0.05) / (low + 0.05);
}

function toLab(rgb: readonly number[]): [number, number, number] {
    const f = (value: number) => {
        const v = value / 255;
        return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    };
    const r = f(rgb[0]);
    const g = f(rgb[1]);
    const b = f(rgb[2]);
    const x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047;
    const y = r * 0.2126 + g * 0.7152 + b * 0.0722;
    const z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883;
    const cube = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const fx = cube(x);
    const fy = cube(y);
    const fz = cube(z);
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function deltaE(a: readonly number[], b: readonly number[]): number {
    return Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);
}

/** 通道身份色的两两 ΔE 下限（16 色均匀色相下的实测下限约 12.6）。 */
const MIN_CHANNEL_DELTA_E = 11;

describe("通道身份调色板", () => {
    for (const [label, palette] of [
        ["深色主题", MIDI_CHANNEL_COLORS_DARK],
        ["浅色主题", MIDI_CHANNEL_COLORS_LIGHT],
    ] as const) {
        it(`${label}：16 色两两 ΔE ≥ ${MIN_CHANNEL_DELTA_E}`, () => {
            expect(palette).toHaveLength(MIDI_CHANNEL_PALETTE_SIZE);
            const labs = palette.map((css) => toLab(parseCssColor(css)));
            const tooClose: string[] = [];
            for (let i = 0; i < labs.length; i += 1) {
                for (let j = i + 1; j < labs.length; j += 1) {
                    const distance = deltaE(labs[i]!, labs[j]!);
                    if (distance < MIN_CHANNEL_DELTA_E) {
                        tooClose.push(`${palette[i]} ↔ ${palette[j]} = ${distance.toFixed(1)}`);
                    }
                }
            }
            expect(tooClose).toEqual([]);
        });
    }

    it("两套主题同色相、只差明度（切主题不重新洗牌）", () => {
        const hue = (rgb: readonly number[]) => {
            const [r, g, b] = rgb;
            const max = Math.max(r!, g!, b!);
            const min = Math.min(r!, g!, b!);
            if (max === min) return 0;
            const d = max - min;
            let h: number;
            if (max === r) h = ((g! - b!) / d) % 6;
            else if (max === g) h = (b! - r!) / d + 2;
            else h = (r! - g!) / d + 4;
            return (((h * 60) % 360) + 360) % 360;
        };
        MIDI_CHANNEL_COLORS_DARK.forEach((css, index) => {
            const darkHue = hue(parseCssColor(css));
            const lightHue = hue(parseCssColor(MIDI_CHANNEL_COLORS_LIGHT[index]!));
            const diff = Math.abs(darkHue - lightHue);
            expect(Math.min(diff, 360 - diff)).toBeLessThanOrEqual(6);
        });
    });

    it("越界索引自动回绕，alpha 恒为 1", () => {
        expect(resolveMidiChannelColor(0, true)).toBe(MIDI_CHANNEL_COLORS_DARK[0]);
        expect(resolveMidiChannelColor(16, true)).toBe(MIDI_CHANNEL_COLORS_DARK[0]);
        expect(resolveMidiChannelColor(-1, true)).toBe(
            MIDI_CHANNEL_COLORS_DARK[MIDI_CHANNEL_PALETTE_SIZE - 1],
        );
        for (const palette of [MIDI_CHANNEL_COLORS_DARK, MIDI_CHANNEL_COLORS_LIGHT]) {
            for (const css of palette) expect(parseCssColor(css)[3]).toBe(1);
        }
    });
});

describe("音符与卷帘底色的对比度", () => {
    for (const isDark of [false, true]) {
        it(`isDark=${isDark}：默认与选中音符都 ≥ 4.5:1`, () => {
            const colors = resolveMidiEditorColors(isDark);
            const background = parseHex(
                getBuiltinThemeColors(isDark ? "dark" : "light")["qt-graph-bg"],
            );
            for (const css of [colors.noteFill, colors.noteSelectedFill]) {
                const fill = composite(parseCssColor(css), background);
                expect(contrastRatio(fill, background), css).toBeGreaterThanOrEqual(4.5);
            }
        });
    }

    it("静音音符与底色仍可区分（≥ 1.6:1，且明显弱于默认音符）", () => {
        for (const isDark of [false, true]) {
            const colors = resolveMidiEditorColors(isDark);
            const background = parseHex(
                getBuiltinThemeColors(isDark ? "dark" : "light")["qt-graph-bg"],
            );
            const muted = composite(parseCssColor(colors.noteMutedFill), background);
            const normal = composite(parseCssColor(colors.noteFill), background);
            expect(contrastRatio(muted, background)).toBeGreaterThanOrEqual(1.6);
            expect(contrastRatio(muted, background)).toBeLessThan(
                contrastRatio(normal, background),
            );
        }
    });
});

describe("黑键行背景带", () => {
    it("两套主题都压暗（方向与键盘列一致）", () => {
        for (const isDark of [false, true]) {
            const colors = resolveMidiEditorColors(isDark);
            const background = parseHex(
                getBuiltinThemeColors(isDark ? "dark" : "light")["qt-graph-bg"],
            );
            const band = composite(parseCssColor(colors.blackKeyRowBand), background);
            expect(relativeLuminance(band), `isDark=${isDark}`).toBeLessThan(
                relativeLuminance(background),
            );
        }
    });

    it("两套主题都看得见（0–255 亮度差 ≥ 6）", () => {
        /*
         * 【为什么用 0–255 的加权亮度而不是 WCAG 相对亮度】相对亮度是 gamma 之后
         * 的比值，深色底（31）压暗到 23 只差 0.005 —— 但那 8 个色阶肉眼完全看得见。
         * 阈值必须与"看得见"这个判断在同一把尺子上（与 `pianoRoll/colors.test.ts`
         * 的 Δ ≥ 6 同一档），否则深色主题会被误判为"白做"。
         */
        const weighted = (rgb: readonly [number, number, number]) =>
            0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        for (const isDark of [false, true]) {
            const colors = resolveMidiEditorColors(isDark);
            const background = parseHex(
                getBuiltinThemeColors(isDark ? "dark" : "light")["qt-graph-bg"],
            );
            const band = composite(parseCssColor(colors.blackKeyRowBand), background);
            expect(
                Math.abs(weighted(band) - weighted(background)),
                `isDark=${isDark}`,
            ).toBeGreaterThanOrEqual(6);
        }
    });
});

describe("与标尺同源", () => {
    it("播放头必须是 --qt-playhead 变量（不是字面色值）", () => {
        for (const isDark of [false, true]) {
            expect(resolveMidiEditorColors(isDark).playheadLine).toBe(PLAYHEAD_COLOR_TOKEN);
        }
    });

    it("除播放头外全部是可直接喂给 Canvas2D 的 rgba()", () => {
        for (const isDark of [false, true]) {
            const colors = resolveMidiEditorColors(isDark);
            for (const [key, value] of Object.entries(colors)) {
                if (key === "playheadLine") continue;
                if (typeof value !== "string") continue;
                expect(value, `${key} 必须是 rgba() 写法`).toMatch(/^rgba\(/);
            }
        }
    });

    it("鬼影与不可听通道的 alpha 乘数在 (0, 1) 内", () => {
        for (const isDark of [false, true]) {
            const colors = resolveMidiEditorColors(isDark);
            expect(colors.ghostAlpha).toBeGreaterThan(0);
            expect(colors.ghostAlpha).toBeLessThan(1);
            expect(colors.noteInaudibleAlpha).toBeGreaterThan(0);
            expect(colors.noteInaudibleAlpha).toBeLessThan(1);
        }
    });
});

/*
 * ★ 源码门禁：调色板必须真的被**画布**使用。
 *
 * 这一层此前只有"颜色值本身"的断言（ΔE / 对比度），于是出现过"调色板做得很讲究、
 * 画布却在用 noteBorder 当条纹色"—— 16 个通道在界面上完全一样，而所有单测都是绿的。
 */
describe("调色板被画布使用", () => {
    const MIDI_DIR = join("src", "components", "layout", "midiEditor");

    it("音符画布的**填充**读通道身份色（不是突出色 + 2px 条纹）", () => {
        const canvas = readFileSync(join(MIDI_DIR, "MidiEditorNotesCanvas.tsx"), "utf8");
        // 身份色必须决定主体填充：选中只是同一色相的另一档。
        expect(canvas).toContain("d.channelPaint(note.channel)");
        expect(canvas).toContain("spec.selectedFill");
        expect(canvas).toContain("spec.fill");
        // 旧写法两件都已删除：2px 条纹常量、以及"选中边框 : 普通边框"的条纹取色。
        expect(canvas).not.toContain("CHANNEL_STRIPE_PX");
        expect(canvas).not.toContain("colors.noteSelectedBorder : colors.noteBorder");
    });

    it("面板把主题与调色板一起注入画布", () => {
        const area = readFileSync(join(MIDI_DIR, "MidiEditorArea.tsx"), "utf8");
        expect(area).toContain('midiChannelPaint(channel, isDark ? "dark" : "light")');
    });

    it("参数编辑器的 MIDI 音符层用同一份调色板", () => {
        const overlay = readFileSync(
            join("src", "components", "layout", "pianoRoll", "MidiNoteOverlay.tsx"),
            "utf8",
        );
        expect(overlay).toContain("resolveMidiChannelColor");
        // 旧的 16 个硬编码 hex 已删除，任何地方都不该再引用。
        expect(overlay).not.toContain("channelColor(");
    });

    it("旧的硬编码色板与 velocityAlpha 已彻底删除", () => {
        const types = readFileSync(join("src", "features", "midiEditor", "types.ts"), "utf8");
        expect(types).not.toContain("export const MIDI_NOTE_COLORS");
        expect(types).not.toContain("export function velocityAlpha");
    });
});
