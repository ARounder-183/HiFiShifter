/**
 * 通道身份：**16 个通道各有一枚颜色**，以及"这一位能不能听"的唯一判定。
 *
 * # 为什么在 features 层
 *
 * 同一枚音符会同时出现在四处：MIDI 编辑器卷帘、时间轴 Clip 预览、参数编辑器的
 * 只读 MIDI 层、以及通道矩阵 / 菜单 / 检查器的色块。它们此前各有一份"通道颜色"：
 *
 * 1. 时间轴用 8 项硬编码色相，再按黑白键改明度；
 * 2. 参数编辑器用旧的 16 色 hex 板；
 * 3. 编辑器用第三套 16 色板。
 *
 * 三份真值的必然结果是"同一个通道，三个面板三种颜色"。现在只有这一份：纯模块、
 * 不依赖 React / DOM，任何表面（画布、按钮、菜单）都从这里取色。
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

/** 通道数（MIDI 1.0 的 16 个通道）。 */
export const MIDI_CHANNEL_COUNT = 16;

/** 相邻通道的色相间距。 */
const HUE_STEP_DEG = 360 / MIDI_CHANNEL_COUNT;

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

function buildPalette(
    theme: MidiChannelTheme,
    variant: "editor" | "preview" = "editor",
): readonly MidiChannelPaint[] {
    const spec = THEME_SPEC[theme];
    const saturation = variant === "preview" ? (theme === "dark" ? 42 : 46) : spec.saturation;
    const darken = theme === "light";
    const palette: MidiChannelPaint[] = [];
    for (let channel = 0; channel < MIDI_CHANNEL_COUNT; channel += 1) {
        const hue = channel * HUE_STEP_DEG;
        const lightness = accessibleLightness(
            hue,
            saturation,
            spec.lightness,
            spec.text,
            spec.textAlpha,
            darken,
        );
        const [r, g, b] = hslToRgb(hue, saturation, lightness);
        const selectedLightness = Math.max(0, Math.min(100, lightness + spec.selectedDelta));
        const [sr, sg, sb] = hslToRgb(hue, saturation, selectedLightness);
        const [br, bg, bb] = hslToRgb(
            hue,
            Math.min(100, saturation + 8),
            Math.max(0, lightness + spec.borderDelta),
        );
        palette.push({
            fill: "rgb(" + r + ", " + g + ", " + b + ")",
            selectedFill: "rgb(" + sr + ", " + sg + ", " + sb + ")",
            border: "rgba(" + br + ", " + bg + ", " + bb + ", 0.9)",
            selectedBorder: spec.selectedBorder,
            text:
                "rgba(" +
                spec.text[0] +
                ", " +
                spec.text[1] +
                ", " +
                spec.text[2] +
                ", " +
                spec.textAlpha +
                ")",
            chip: "rgb(" + r + ", " + g + ", " + b + ")",
        });
    }
    return palette;
}

/** 深色主题的 16 通道身份色（模块加载时算好）。 */
export const MIDI_CHANNEL_PAINT_DARK: readonly MidiChannelPaint[] = buildPalette("dark");

/** 浅色主题的 16 通道身份色（同色相，压暗）。 */
export const MIDI_CHANNEL_PAINT_LIGHT: readonly MidiChannelPaint[] = buildPalette("light");

/** 时间轴 / 参数编辑器缩略图用的低饱和版本（色相不变，身份仍可辨）。 */
export const MIDI_CHANNEL_PREVIEW_DARK: readonly MidiChannelPaint[] = buildPalette(
    "dark",
    "preview",
);
export const MIDI_CHANNEL_PREVIEW_LIGHT: readonly MidiChannelPaint[] = buildPalette(
    "light",
    "preview",
);

/** 把任意通道号折进 0..15（NaN / 负值 / 越界都能落地）。 */
function normalizeChannel(channel: number): number {
    const rounded = Math.round(Number.isFinite(channel) ? channel : 0);
    return ((rounded % MIDI_CHANNEL_COUNT) + MIDI_CHANNEL_COUNT) % MIDI_CHANNEL_COUNT;
}

/** 取某个通道的身份色（越界回绕）。 */
export function midiChannelPaint(
    channel: number,
    theme: MidiChannelTheme,
    variant: "editor" | "preview" = "editor",
): MidiChannelPaint {
    const palette =
        variant === "preview"
            ? theme === "dark"
                ? MIDI_CHANNEL_PREVIEW_DARK
                : MIDI_CHANNEL_PREVIEW_LIGHT
            : theme === "dark"
              ? MIDI_CHANNEL_PAINT_DARK
              : MIDI_CHANNEL_PAINT_LIGHT;
    return palette[normalizeChannel(channel)]!;
}

/**
 * 静音音符 / 整条片段静音时的**中性**填充。
 *
 * 【为什么不属于任何通道】静音不是身份，是状态：一枚静音的第 7 通道音符仍然
 * 是"通道 7 的那一枚"，但"它现在不发声"这件事必须比通道身份更先被读到。
 * 用中性灰是 DAW 的通行做法；再叠 hatch 表达"被关掉"。
 */
const MUTED_FILL: Record<MidiChannelTheme, string> = {
    dark: "rgb(148, 163, 184)",
    light: "rgb(100, 116, 139)",
};

/** 取当前主题的静音填充色。 */
export function midiChannelMutedFill(theme: MidiChannelTheme): string {
    return MUTED_FILL[theme];
}

/**
 * 通道掩码判定：bit i 置位 = 通道 i **可听**。
 *
 * - `0xffff` / 非有限值 = 全部可听（"从来没设过掩码"与"全选"在语义上相同）；
 * - 通道号越界按 0..15 回绕，与 `midiChannelPaint` 同一套归一化。
 */
export function isChannelAudible(mask: number, channel: number): boolean {
    if (!Number.isFinite(mask)) return true;
    if (mask === 0xffff) return true;
    return (mask & (1 << normalizeChannel(channel))) !== 0;
}
