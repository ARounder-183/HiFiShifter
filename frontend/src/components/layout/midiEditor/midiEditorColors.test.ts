/**
 * MIDI 编辑器 chrome 配色的单测。
 *
 * 钉住三件事：
 * 1. **每个通道的身份填充与卷帘底色都够对比**（浅色主题曾经因为沿用深色 hex 而不可读）；
 * 2. **播放头颜色与标尺同源**（必须是 `--qt-playhead` 变量，不能是字面色值）；
 * 3. **调色板真的被画布使用**（源码门禁：三处表面必须取同一份通道身份板）。
 *
 * 通道色自身的 ΔE / 文字对比度 / 同色相由 `features/midiEditor/channelIdentity.test.ts`
 * 负责 —— 那是纯模块的不变量，与"编辑器 chrome"无关。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { resolveMidiEditorColors } from "./midiEditorColors";
import { PLAYHEAD_COLOR_TOKEN } from "../pianoRoll/colors";
import { getBuiltinThemeColors } from "../../../theme/defaultThemes";
import { MIDI_CHANNEL_COUNT, midiChannelPaint } from "../../../features/midiEditor/channelIdentity";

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
    if (!match) throw new Error("不是可解析的颜色：" + css);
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

describe("音符与卷帘底色的对比度", () => {
    for (const isDark of [false, true]) {
        /*
         * 阈值是 **3:1**，不是 4.5:1。
         *
         * 音符块是**非文本图形**（WCAG 1.4.11 的口径是 3:1）；4.5:1 是正文文字的
         * 门槛，而文字与填充之间的 4.5:1 由 `channelIdentity.test.ts` 单独钉住。
         * 若在这里也要求 4.5:1，浅色主题只能把 16 个色相全部压到近黑 —— 通道之间
         * 就再也分不出来了（那正是"颜色身份"要解决的问题）。
         */
        it(`isDark=${isDark}：16 个通道的填充与选中填充都 ≥ 3:1`, () => {
            const background = parseHex(
                getBuiltinThemeColors(isDark ? "dark" : "light")["qt-graph-bg"],
            );
            const theme = isDark ? "dark" : "light";
            for (let channel = 0; channel < MIDI_CHANNEL_COUNT; channel += 1) {
                const paint = midiChannelPaint(channel, theme);
                for (const css of [paint.fill, paint.selectedFill]) {
                    const fill = composite(parseCssColor(css), background);
                    expect(contrastRatio(fill, background), css).toBeGreaterThanOrEqual(3);
                }
            }
        });
    }

    it("静音音符与底色仍可区分（≥ 1.6:1，且明显弱于任何通道填充）", () => {
        for (const isDark of [false, true]) {
            const colors = resolveMidiEditorColors(isDark);
            const theme = isDark ? "dark" : "light";
            const background = parseHex(
                getBuiltinThemeColors(isDark ? "dark" : "light")["qt-graph-bg"],
            );
            const muted = composite(parseCssColor(colors.noteMutedFill), background);
            expect(contrastRatio(muted, background)).toBeGreaterThanOrEqual(1.6);
            for (let channel = 0; channel < MIDI_CHANNEL_COUNT; channel += 1) {
                const normal = composite(
                    parseCssColor(midiChannelPaint(channel, theme).fill),
                    background,
                );
                expect(contrastRatio(muted, background)).toBeLessThan(
                    contrastRatio(normal, background),
                );
            }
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
                expect(value, key + " 必须是 rgba() 写法").toMatch(/^rgba\(/);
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
 * ★ 源码门禁：通道身份色板必须真的被**三处表面**使用，且旧的三套真值已删除。
 *
 * 这一层此前只有"颜色值本身"的断言（ΔE / 对比度），于是出现过"调色板做得很讲究、
 * 时间轴却在用另一份 8 色相数组"—— 用户在同一枚音符上看到三种颜色，而所有单测都是绿的。
 */
describe("调色板被所有表面使用", () => {
    const MIDI_DIR = join("src", "components", "layout", "midiEditor");

    it("音符画布的**填充**读通道身份色（不是突出色 + 2px 条纹）", () => {
        const canvas = readFileSync(join(MIDI_DIR, "MidiEditorNotesCanvas.tsx"), "utf8");
        /*
         * 身份色必须决定主体填充：选中只是同一色相的另一档。
         *
         * 【为什么填充现在读 `paint` 而不是 `spec`】着色模式（F-06）把"这一枚是
         * 什么颜色"收口到 `noteColorFor`：`channel` 模式就是身份色，另外两个模式
         * 是力度 / 音高。画布仍然按同一处取值，只是那一处的**名字**变了 ——
         * 门禁钉的是"填充来自哪条通路"，不是变量名。
         */
        expect(canvas).toContain("d.channelPaint(note.channel)");
        expect(canvas).toContain("d.noteColor(note)");
        expect(canvas).toContain("paint.selectedFill");
        expect(canvas).toContain("paint.fill");
        // 旧写法两件都已删除：2px 条纹常量、以及"选中边框 : 普通边框"的条纹取色。
        expect(canvas).not.toContain("CHANNEL_STRIPE_PX");
        expect(canvas).not.toContain("colors.noteSelectedBorder : colors.noteBorder");
    });

    it("面板把主题与调色板一起注入画布", () => {
        const data = readFileSync(join(MIDI_DIR, "useMidiNotesCanvasData.ts"), "utf8");
        expect(data).toContain('midiChannelPaint(channel, isDark ? "dark" : "light")');
    });

    it("参数编辑器的 MIDI 音符层用同一份调色板", () => {
        const overlay = readFileSync(
            join("src", "components", "layout", "pianoRoll", "MidiNotePreviewCanvas.tsx"),
            "utf8",
        );
        expect(overlay).toContain("midiChannelPaint");
        // 旧色板（resolveMidiChannelColor）已彻底删除，任何地方都不该再引用。
        expect(overlay).not.toContain("resolveMidiChannelColor");
    });

    it("时间轴 MIDI 预览用同一份调色板，且不再有 8 色相数组", () => {
        const renderer = readFileSync(
            join("src", "components", "layout", "timeline", "runtime", "timelineCanvasRenderer.ts"),
            "utf8",
        );
        expect(renderer).toContain('midiChannelPaint(note.channel, theme, "preview")');
        expect(renderer).not.toContain("channelHues");
        expect(renderer).not.toContain("blackKeys.has(Math.round(note.note)");
    });

    it("旧的硬编码色板与 velocityAlpha 已彻底删除", () => {
        const types = readFileSync(join("src", "features", "midiEditor", "types.ts"), "utf8");
        expect(types).not.toContain("export const MIDI_NOTE_COLORS");
        expect(types).not.toContain("export function velocityAlpha");
        const colors = readFileSync(join(MIDI_DIR, "midiEditorColors.ts"), "utf8");
        expect(colors).not.toContain("MIDI_CHANNEL_COLORS_DARK");
        expect(colors).not.toContain("MIDI_CHANNEL_COLORS_LIGHT");
        expect(colors).not.toContain("resolveMidiChannelColor");
    });
});
