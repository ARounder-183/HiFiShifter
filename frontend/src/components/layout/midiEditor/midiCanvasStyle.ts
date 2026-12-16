/**
 * 画布取色：**令牌优先，兜底其次**。
 *
 * # 为什么取色要单独一份
 *
 * Canvas2D 不解析 `var(--qt-*)`，所以"画布跟主题走"只能由 JS 在绘制前把变量读成
 * 具体颜色。这一步有两个容易搞错的地方：① 主题切换时必须重读（缓存在
 * `resolveThemeColor` 里按 `data-theme` 失效）；② 归一化必须交给浏览器
 * （`normalizeCssColor`），否则 `rgb()/rgba()/oklch()` 三种写法会得到三种解析结果。
 *
 * # 为什么不在这里写颜色字面量
 *
 * 这一层的**唯一**输入是令牌表（`MIDI_EDITOR_COLOR_TOKENS`）。写死一个值在这里，
 * 就等于给画布又造了一个不跟主题的私有调色板 —— 那正是本轮要消灭的东西。
 */
import { normalizeCssColor } from "../pianoRoll/colors";
import { resolveThemeColor } from "../timeline/runtime/timelineCanvasStyle";
import {
    MIDI_EDITOR_COLOR_TOKENS,
    MIDI_EDITOR_TOKEN_FALLBACKS,
    type MidiEditorColorField,
    type MidiEditorColors,
} from "./midiEditorColors";
import { PLAYHEAD_COLOR_TOKEN } from "../pianoRoll/colors";

/**
 * 把颜色的 alpha 换成给定值（保留色相）。
 *
 * `normalizeCssColor` 给出的是 `rgb(r, g, b)` 或 `rgba(r, g, b, a)`；两种都吃掉。
 * 解析不出来时原样返回 —— 宁可少一次压透明，也不要在绘制路径上抛错。
 */
function withAlpha(color: string, alpha: number): string {
    const match = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/.exec(color);
    if (!match) return color;
    const clamp = Math.max(0, Math.min(1, alpha));
    return `rgba(${match[1]}, ${match[2]}, ${match[3]}, ${clamp})`;
}

/**
 * 取当前主题的画布配色。
 *
 */
export function resolveMidiEditorColors(): MidiEditorColors {
    const resolved: Record<string, string | number> = {};
    for (const [field, spec] of Object.entries(MIDI_EDITOR_COLOR_TOKENS)) {
        const key = field as MidiEditorColorField;
        const fallback = MIDI_EDITOR_TOKEN_FALLBACKS[spec.token] ?? "";
        const base = normalizeCssColor(resolveThemeColor(spec.token, fallback));
        resolved[key] = spec.alpha == null ? base : withAlpha(base, spec.alpha);
    }
    /*
     * 播放头必须保持**令牌原文**（`var(--qt-playhead)`）：它是与标尺共用的那一份
     * 变量，由绘制层自己解析。归一化会把它变成一个具体颜色，两处就再也对不上了。
     */
    resolved.playheadLine = PLAYHEAD_COLOR_TOKEN;
    // 两个 alpha 乘数是**几何常数**，不是颜色：它们不随主题变。
    resolved.noteInaudibleAlpha = 0.35;
    resolved.ghostAlpha = 0.18;
    return resolved as unknown as MidiEditorColors;
}
