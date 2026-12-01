/**
 * 通道身份色：**16 个通道各自一枚**，两套主题同色相。
 *
 * # 为什么通道必须有颜色
 *
 * 多通道 take（鼓组、分轨、GM 文件）里，"这一枚是哪个通道"是最基本的阅读前提。
 * 旧实现把通道信息压成音符左缘 2px 的竖条，而且只在宽度 ≥ 4px 时才画 —— 在 12px
 * 行高、常见 16 分音符宽度（pps=64 时约 8px）下，用户看到的是一条彩边加一整块蓝，
 * 根本读不出通道。
 *
 * # 为什么是"均匀色相"
 *
 * 通道号是**序数**，不是类别：1 与 2 的差别和 15 与 16 的差别一样大。均匀分布在
 * 8×6px 的音符上仍然可分（相邻 22.5°）。
 *
 * # 为什么两套主题同色相
 *
 * 切主题时"哪条是哪个通道"不能重新洗牌 —— 这与 `CLIP_PITCH_OVERLAY_COLORS_*`
 * 的既有约定一致。浅色主题只把明度压低、饱和度抬高，色相一个都不动。
 *
 * # 为什么是 rgb() 字面量
 *
 * Canvas2D 的 `fillStyle` **不解析 CSS 变量**（赋 `var(...)` 会被静默忽略，沿用
 * 上一次的颜色）。调色板在模块加载时算好，运行期只做一次数组索引。
 */

/** 一个通道在画布上的全部颜色。 */
export interface MidiChannelPaint {
    /** 未选中的填充。 */
    readonly fill: string;
    /** 选中的填充（亮度向远离背景的方向再走一档）。 */
    readonly selectedFill: string;
    /** 未选中的描边（同色相更深）。 */
    readonly border: string;
    /** 选中的描边（高对比，不随色相）。 */
    readonly selectedBorder: string;
    /** 音符内文字。 */
    readonly text: string;
    /** 矩阵 / 菜单 / 检查器里的色块（与填充同色，不含 alpha）。 */
    readonly chip: string;
}

/** 主题。 */
export type MidiChannelTheme = "dark" | "light";

/** 通道数（与 MIDI_CHANNEL_PALETTE_SIZE 同一个数字，见 midiEditorColors）。 */
const CHANNEL_COUNT = 16;

/** 相邻通道的色相间距。 */
const HUE_STEP_DEG = 360 / CHANNEL_COUNT;

/** 每个填充与文字色必须达到的对比度（WCAG AA，正文）。 */
const MIN_CONTRAST = 4.5;

/** HSL → sRGB（0..255）。 */
function hslToRgb(
    hueDeg: number,
    satPercent: number,
    lightPercent: number,
): [number, number, number] {
    const h = ((hueDeg % 360) + 360) % 360;
    const s = Math.max(0, Math.min(100, satPercent)) / 100;
    const l = Math.max(0, Math.min(100, lightPercent)) / 100;
    const c = (1 - Math.abs(2 * l - 1)) * s;
    const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
    const m = l - c / 2;
    let rgb: [number, number, number];
    if (h < 60) rgb = [c, x, 0];
    else if (h < 120) rgb = [x, c, 0];
    else if (h < 180) rgb = [0, c, x];
    else if (h < 240) rgb = [0, x, c];
    else if (h < 300) rgb = [x, 0, c];
    else rgb = [c, 0, x];
    return [
        Math.round((rgb[0] + m) * 255),
        Math.round((rgb[1] + m) * 255),
        Math.round((rgb[2] + m) * 255),
    ];
}

/** 相对亮度（WCAG 2.x）。 */
function luminance([r, g, b]: readonly [number, number, number]): number {
    const channel = (value: number) => {
        const v = value / 255;
        return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
}

/** 两色对比度。 */
function contrast(
    a: readonly [number, number, number],
    b: readonly [number, number, number],
): number {
    const la = luminance(a);
    const lb = luminance(b);
    return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

/** 主题的基准参数。 */
const THEME_SPEC = {
    dark: {
        saturation: 52,
        lightness: 62,
        /** 深色底上的音符是**亮**色 ⇒ 文字取深色。 */
        text: [15, 23, 42] as [number, number, number],
        textAlpha: 0.95,
        /** 选中：往更亮走。 */
        selectedDelta: 10,
        /** 描边：同色相压暗。 */
        borderDelta: -22,
        selectedBorder: "rgba(255,255,255,0.92)",
    },
    light: {
        saturation: 68,
        lightness: 42,
        /** 浅色底上的音符是**深**色 ⇒ 文字取白色。 */
        text: [255, 255, 255] as [number, number, number],
        textAlpha: 0.96,
        /** 选中：往更深走（白底上"更深 = 更突出"）。 */
        selectedDelta: -8,
        borderDelta: -14,
        selectedBorder: "rgba(15,23,42,0.90)",
    },
} as const;

/** 把文字色按 alpha 合成到填充上（画布上真正看到的那一色）。 */
function composite(
    fg: readonly [number, number, number],
    bg: readonly [number, number, number],
    alpha: number,
): [number, number, number] {
    return [
        Math.round(fg[0] * alpha + bg[0] * (1 - alpha)),
        Math.round(fg[1] * alpha + bg[1] * (1 - alpha)),
        Math.round(fg[2] * alpha + bg[2] * (1 - alpha)),
    ];
}

/**
 * 把明度朝远离文字色的方向挪，直到对比度达标。
 *
 * 【必须按**合成后**的文字色算】文字是半透明的（`rgba(...,.95)`）。拿不透明的
 * 文字色算会高估对比度 —— 实测通道 11 就这样差了 0.1，单测当场抓住。
 */
function accessibleLightness(
    hue: number,
    saturation: number,
    startLightness: number,
    text: readonly [number, number, number],
    textAlpha: number,
    darken: boolean,
): number {
    let lightness = startLightness;
    for (let step = 0; step < 60; step += 1) {
        const fill = hslToRgb(hue, saturation, lightness);
        if (contrast(fill, composite(text, fill, textAlpha)) >= MIN_CONTRAST) break;
        lightness += darken ? -1 : 1;
        if (lightness <= 0 || lightness >= 100) break;
    }
    return Math.max(0, Math.min(100, lightness));
}

function buildPalette(theme: MidiChannelTheme): readonly MidiChannelPaint[] {
    const spec = THEME_SPEC[theme];
    const darken = theme === "light";
    const palette: MidiChannelPaint[] = [];
    for (let channel = 0; channel < CHANNEL_COUNT; channel += 1) {
        const hue = channel * HUE_STEP_DEG;
        const lightness = accessibleLightness(
            hue,
            spec.saturation,
            spec.lightness,
            spec.text,
            spec.textAlpha,
            darken,
        );
        const [r, g, b] = hslToRgb(hue, spec.saturation, lightness);
        const selectedLightness = Math.max(0, Math.min(100, lightness + spec.selectedDelta));
        const [sr, sg, sb] = hslToRgb(hue, spec.saturation, selectedLightness);
        const [br, bg, bb] = hslToRgb(
            hue,
            Math.min(100, spec.saturation + 8),
            Math.max(0, lightness + spec.borderDelta),
        );
        palette.push({
            fill: `rgb(${r}, ${g}, ${b})`,
            selectedFill: `rgb(${sr}, ${sg}, ${sb})`,
            border: `rgba(${br}, ${bg}, ${bb}, 0.9)`,
            selectedBorder: spec.selectedBorder,
            text: `rgba(${spec.text[0]}, ${spec.text[1]}, ${spec.text[2]}, ${spec.textAlpha})`,
            chip: `rgb(${r}, ${g}, ${b})`,
        });
    }
    return palette;
}

/** 深色主题的 16 通道身份色（模块加载时算好）。 */
export const MIDI_CHANNEL_PAINT_DARK: readonly MidiChannelPaint[] = buildPalette("dark");

/** 浅色主题的 16 通道身份色（同色相，压暗）。 */
export const MIDI_CHANNEL_PAINT_LIGHT: readonly MidiChannelPaint[] = buildPalette("light");

/** 取某个通道的身份色（越界回绕，与 resolveMidiChannelColor 同语义）。 */
export function midiChannelPaint(channel: number, theme: MidiChannelTheme): MidiChannelPaint {
    const palette = theme === "dark" ? MIDI_CHANNEL_PAINT_DARK : MIDI_CHANNEL_PAINT_LIGHT;
    const index =
        ((Math.round(Number.isFinite(channel) ? channel : 0) % CHANNEL_COUNT) + CHANNEL_COUNT) %
        CHANNEL_COUNT;
    return palette[index]!;
}
