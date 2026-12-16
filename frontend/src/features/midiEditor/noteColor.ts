/**
 * 音符的**填充色**：三种着色模式，一个函数。
 *
 * # 为什么需要"不是通道"的模式
 *
 * 16 个通道色相是**身份**编码，它在"哪几路在响"这个问题上是对的；但在另外两个
 * 问题上它什么都没说：
 *
 * | 问题 | 通道色 | 需要的模式 |
 * |---|---|---|
 * | 这一段谁在响 | ✅ 一眼看出 | — |
 * | 这段的**力度**怎么走 | ❌ 完全看不出 | `velocity`：单色相按力度调明度 |
 * | 旋律**走到哪**了 | ❌ 12 个半音一循环 | `pitch`：按音级取色相 |
 *
 * 三者互斥（同一块像素只能有一种含义），所以它是一个**模式**，不是三个叠加层。
 *
 * # 为什么颜色是算出来的，不是新加一整套 token
 *
 * 通道色是**身份调色板**（16 个手挑的色相，两套主题各一份），值得进
 * `midiEditorColors`。力度与音高是**连续映射**：127 档力度不可能手挑 127 个颜色，
 * 手挑出来也不连续。它们由 HSL 现算，并且只依赖"主题明暗"这一个外部事实 ——
 * 因此不需要（也不应该）在配色表里开两个 127 项的数组。
 *
 * # 文字色为什么跟着算
 *
 * 深底写白字、浅底写黑字。模式切换会把填充从"深蓝"换成"亮黄"，固定白字在亮黄上
 * 直接读不出 —— 而音符上的音名正是"我看不清这块是什么音"时的唯一答案。
 */
import type { MessageKey } from "../../i18n/messages";
import type { MidiChannelPaint } from "./channelIdentity";

/** 音符着色模式（互斥）。 */
export type MidiNoteColorMode = "channel" | "velocity" | "pitch";

/** 全部模式（菜单与归一化共用的**唯一**枚举）。 */
export const MIDI_NOTE_COLOR_MODES: readonly MidiNoteColorMode[] = ["channel", "velocity", "pitch"];

/** 归一化：任何非枚举值退回 `channel`（磁盘上的旧设置什么都可能有）。 */
export function normalizeNoteColorMode(value: unknown): MidiNoteColorMode {
    return MIDI_NOTE_COLOR_MODES.includes(value as MidiNoteColorMode)
        ? (value as MidiNoteColorMode)
        : "channel";
}

/**
 * 模式的显示名键。
 *
 * 【为什么是一张表而不是三元式】菜单、设置对话框、未来的快捷键面板都要给这三个
 * 模式起名字。抄三遍三元式，翻译时就一定有一处漏改。
 */
export function noteColorModeLabelKey(mode: MidiNoteColorMode): MessageKey {
    switch (mode) {
        case "velocity":
            return "midi_color_velocity";
        case "pitch":
            return "midi_color_pitch";
        default:
            return "midi_color_channel";
    }
}

/** 一枚音符的三种颜色（填充 / 选中填充 / 文字）。 */
export interface MidiNoteColor {
    readonly fill: string;
    readonly selectedFill: string;
    readonly text: string;
}

/** 主题明暗：只有这一维影响现算的颜色。 */
export type MidiNoteColorTheme = "dark" | "light";

/**
 * 力度 → 明度（单色相）。
 *
 * 力度 1 是"几乎听不见"，127 是"全力"：用**同一个色相**、明度从 26% 走到 62%，
 * 于是密集段落一眼看出强弱轮廓，而不会像彩虹那样把力度误读成音高。
 */
const VELOCITY_HUE = 212;

/** 音高 → 色相（按音级，12 个半音绕一圈）。 */
const PITCH_HUE_STEP = 30;

function hsl(hue: number, saturation: number, lightness: number): string {
    return "hsl(" + hue + " " + saturation + "% " + Math.round(lightness) + "%)";
}

/** 深底写白字、浅底写黑字（见模块头注）。 */
function textOn(lightness: number): string {
    return lightness >= 56 ? "#12161c" : "#f4f7fb";
}

/**
 * 解析一枚音符的颜色。
 *
 * @param mode 当前着色模式。
 * @param note 只读这三个字段（音符的其余属性与颜色无关）。
 * @param channelPaint 通道身份色（`channel` 模式唯一使用它）。
 * @param theme 主题明暗。
 */
export function noteColorFor(args: {
    readonly mode: MidiNoteColorMode;
    readonly note: {
        readonly note: number;
        readonly velocity: number;
        readonly channel: number;
    };
    readonly channelPaint: (channel: number) => MidiChannelPaint;
    readonly theme: MidiNoteColorTheme;
}): MidiNoteColor {
    const { mode, note, channelPaint, theme } = args;
    if (mode === "channel") {
        const spec = channelPaint(note.channel);
        return { fill: spec.fill, selectedFill: spec.selectedFill, text: spec.text };
    }
    if (mode === "velocity") {
        const velocity = Math.max(1, Math.min(127, Math.round(Number(note.velocity) || 1)));
        // 1..127 → 0..1，明度 26..62（深色主题）/ 34..70（浅色主题，整体更亮）。
        const t = (velocity - 1) / 126;
        const base = theme === "dark" ? 26 + 36 * t : 34 + 36 * t;
        return {
            fill: hsl(VELOCITY_HUE, 58, base),
            selectedFill: hsl(VELOCITY_HUE, 74, base + 12),
            text: textOn(base),
        };
    }
    /*
     * 音高：色相只取**音级**（`note % 12`），不取绝对音高 —— 绝对音高会在
     * 88 个键上绕 7 圈色相，同一段旋律移到另一个八度就换了一套颜色。音级色相
     * 让"同一个调内音"永远同色，调式轮廓因此可读。
     */
    const pitchClass = ((Math.round(Number(note.note) || 0) % 12) + 12) % 12;
    const hue = pitchClass * PITCH_HUE_STEP;
    const base = theme === "dark" ? 48 : 44;
    return {
        fill: hsl(hue, 52, base),
        selectedFill: hsl(hue, 66, base + 12),
        text: textOn(base),
    };
}

/**
 * 音符时值的**可读标签**（`1/16` 这种）。
 *
 * 【为什么要它】高缩放下块宽 40px，用户想知道"这枚音符是十六分还是八分" ——
 * 数像素不可靠（缩放一变就不对），而时值标签与网格、量化、乐理是同一个语言。
 *
 * 【为什么按 2 的幂取整】音乐时值就是 2 的幂（外加附点 / 三连音，那是两个修饰）。
 * 取最接近的 2 的幂等于"这枚音符最像哪个标准时值"，与 DAW 的取值方式一致。
 *
 * @param lengthSec 时值（源域秒）。
 * @param bpm take 的 BPM（音乐时值只在这个速度下有意义）。
 */
export function noteLengthLabel(lengthSec: number, bpm: number): string {
    const safeBpm = Number.isFinite(bpm) && bpm > 0 ? bpm : 120;
    const beats = (Math.max(0, Number.isFinite(lengthSec) ? lengthSec : 0) * safeBpm) / 60;
    if (!(beats > 1e-9)) return "";
    /*
     * 全音符 = 4 拍，所以 `1/N` 的 N = 4 / beats。取 log2 再四舍五入 = 最近的
     * 2 的幂；夹在 [1, 64]（64 分音符是编辑器最细的网格）。
     */
    const raw = 4 / beats;
    const exponent = Math.round(Math.log2(raw));
    const denominator = Math.min(64, Math.max(1, Math.pow(2, exponent)));
    return "1/" + denominator;
}
