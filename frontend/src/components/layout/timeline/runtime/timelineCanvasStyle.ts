/**
 * timelineCanvasStyle.ts - Timeline Clip 视觉样式与文字标签计算。
 *
 * 主要内容：
 * - 计算 Clip 头部各种 badge / label 的可见性、宽度、坐标。
 * - 根据 gain / playbackRate / 名称等数据生成显示文本与字号宽度。
 *
 * 与其他模块的关系：
 * - 被 `TrackList` / `TimelinePanel` / `ClipRateEditorDialog`（`measureTextWidth` /
 *   `normalizedTrackColorCss` / `parsePlaybackRateInput`）、`kernel/scene/clipInstances`
 *   （`buildTimelineClipVisualStyle`）与基准脚本调用消费。
 *   旧消费者 `ClipHeader.tsx` 与 `timelineCanvasRenderer.ts` 已随旧渲染路径删除。
 * - 依赖 timelineClipHeaderVisibility.ts 决定哪些元素在当前宽度下可见。
 *
 * 维护说明：
 * - playbackRate 显示走 `formatPlaybackRateLabel`，统一规则：保留至多 2 位小数，
 *   再去除末尾多余的 0；这样 1 → "x1"、1.5 → "x1.5"、1.23 → "x1.23"，
 *   避免出现 "x1.50" 这种带冗余尾零或 "x1.0" 让用户误以为没拉伸的情况
 *   （Bug 修复，2026-06-30）。
 */
import { formatGainDbLabel, gainKnobAngleDeg } from "../../../../utils/gainDb";
import { canEditItemGainOrigin } from "../../../../services/hostCapabilities";
import {
    resolveTimelineClipHeaderVisibility,
    type TimelineClipHeaderContentKind,
    type TimelineClipIdentityKind,
} from "./timelineClipHeaderVisibility.js";

// ── Font helpers ─────────────────────────────────────────────────────────
//
// 测量 helper 在浏览器和 Node 测试环境下都需要可用：
// - 浏览器：通过共享一个 measure-canvas 用 ctx.measureText() 拿到精确像素宽度。
// - Node（vitest / tsx 运行单元测试时）：不存在 `document` / `<canvas>`，
//   `getMeasureCtx()` 会抛 ReferenceError。此时退化到一个粗略的固定字符宽度
//   估算 —— 仅用于让纯逻辑断言可跑通，不参与运行时视觉效果。

let _measureCtx: CanvasRenderingContext2D | null = null;
let _measureCtxResolved = false;

/**
 * 取（并缓存）一个用于文字宽度测量的离屏 2D context。
 *
 * 在没有 DOM 的运行时（Node / SSR）下返回 null；调用方必须做好 null 兜底。
 * 第一次失败后会缓存"无 ctx"状态，避免每次测量都尝试访问 document。
 */
function getMeasureCtx(): CanvasRenderingContext2D | null {
    if (_measureCtxResolved) return _measureCtx;
    _measureCtxResolved = true;
    if (typeof document === "undefined") {
        _measureCtx = null;
        return null;
    }
    try {
        const canvas = document.createElement("canvas");
        _measureCtx = canvas.getContext("2d");
    } catch {
        _measureCtx = null;
    }
    return _measureCtx;
}

/**
 * 估算字符串宽度（像素）。
 *
 * 流程：
 * 1. 优先使用浏览器 canvas 的 `ctx.measureText()` 拿到与字体严格一致的宽度。
 * 2. 在 Node 等无 DOM 环境下退化到固定单字符宽估算：从 fontStyle 中解析像素
 *    字号（默认 12），按 0.55 的字符宽高比作为单字符估算宽度。这只在测试
 *    跑断言时被用到，不影响线上视觉。
 *
 * 参数：
 * - `text`：待测字符串。
 * - `fontStyle`：CSS font-style 段（例如 "12px" 或 "bold 10px"）。
 * - `fontFamily`：CSS font-family。
 */
export function measureTextWidth(text: string, fontStyle: string, fontFamily: string): number {
    const ctx = getMeasureCtx();
    if (ctx) {
        ctx.font = `${fontStyle} ${fontFamily}`;
        return ctx.measureText(text).width;
    }
    // Fallback：按字号 × 0.55 估算单字符宽
    const sizeMatch = fontStyle.match(/(\d+(?:\.\d+)?)px/);
    const sizePx = sizeMatch ? Number.parseFloat(sizeMatch[1]) : 12;
    return text.length * sizePx * 0.55;
}

/** 按可用像素宽度截断名称并补省略号；供 header 布局复用。 */
export function ellipsizeClipNameToWidth(
    text: string,
    availableWidthPx: number,
    fontFamily: string,
): string {
    if (!(availableWidthPx > 0)) return "";
    if (measureTextWidth(text, NAME_FONT_STYLE, fontFamily) <= availableWidthPx) return text;
    const suffix = "...";
    if (measureTextWidth(suffix, NAME_FONT_STYLE, fontFamily) > availableWidthPx) return "";
    let lo = 0;
    let hi = text.length;
    while (lo < hi) {
        const mid = Math.ceil((lo + hi) / 2);
        const candidate = `${text.slice(0, mid)}${suffix}`;
        if (measureTextWidth(candidate, NAME_FONT_STYLE, fontFamily) <= availableWidthPx) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo > 0 ? `${text.slice(0, lo)}${suffix}` : "";
}

/**
 * 读取当前字体族（`--qt-font-family`）。
 *
 * 流程：
 * 1. **优先读内联样式**——`AppThemeProvider` 挂载后总是把当前字体写到
 *    `documentElement.style`（`AppThemeProvider.tsx:182`），直接读内联值既
 *    拿得到最新结果，又不会触发强制样式重算；
 * 2. 内联缺失时（首帧早于 provider effect）才回落到 `getComputedStyle`。
 *
 * 特殊说明：本函数在绘制热路径上每帧可能被调用多次（内核模式下由
 * `kernel/scene/clipInstances` 逐 clip 取色）。改前一律走 `getComputedStyle`，把浏览器
 * 的样式重算拖进了每一帧。改后稳态零重算，且因为是现读内联值，不需要任何失效机制。
 * （原文提到 `drawTimelineCanvas` 与 `TimelineCanvasViewport` 各一次——两者均已随旧渲染
 * 路径删除。）
 */
export function resolveFontFamily(): string {
    if (typeof document === "undefined") return "sans-serif";
    const inline = document.documentElement.style.getPropertyValue("--qt-font-family").trim();
    if (inline) return inline;
    const computed = getComputedStyle(document.documentElement)
        .getPropertyValue("--qt-font-family")
        .trim();
    return computed || "sans-serif";
}

// ── 主题色读取（进程级缓存 + 主题切换失效）─────────────────────────────
// 绘制热路径每帧都要读 `--qt-border` 之类的主题变量，而 `getComputedStyle`
// 会触发**强制样式重算**：在 clip 密集的帧里反复调用，等于把浏览器的样式
// 流水线拖进渲染关键路径。这里做一层进程级缓存，并在 documentElement 的
// 主题相关属性变化时整体失效——主题变量的唯一变更入口就是 data-theme 切换
// 与 provider 写内联样式（见 index.css 与 AppThemeProvider）。

const themeColorCache = new Map<string, string>();
let themeObserverInstalled = false;

/** 安装主题变更监听：任何主题相关属性变化都清空缓存（极低频）。 */
function installThemeInvalidation(): void {
    if (themeObserverInstalled || typeof MutationObserver === "undefined") return;
    themeObserverInstalled = true;
    new MutationObserver(() => {
        themeColorCache.clear();
    }).observe(document.documentElement, {
        attributes: true,
        attributeFilter: ["data-theme", "style"],
    });
}

/**
 * 读取主题 CSS 变量（带缓存）。
 *
 * 缓存键包含当前 `data-theme`：主题切换由 provider 在 render 期同步写入
 * data-theme，而 MutationObserver 的清缓存回调是异步微任务 —— 若只靠观察
 * 器失效，切主题当帧的重绘（layout effect）仍会命中旧色，轨道分界线等
 * 画布元素要等下一次交互才变色。键含主题后，同帧重绘必然未命中并读取
 * 新值；内联样式变化（自定义颜色等）仍由观察器整体失效。
 *
 * @param name 变量名，形如 `"--qt-border"`。
 * @param fallback 读取不到时的兜底值。
 * @returns 变量值（已 trim）。
 */
export function resolveThemeColor(name: string, fallback: string): string {
    if (typeof document === "undefined") return fallback;
    installThemeInvalidation();
    // dataset 读取是纯属性访问，不触发样式重算。
    const cacheKey = `${document.documentElement.dataset.theme ?? ""}\u0000${name}`;
    const cached = themeColorCache.get(cacheKey);
    if (cached !== undefined) return cached;
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    const resolved = value || fallback;
    themeColorCache.set(cacheKey, resolved);
    return resolved;
}

const NAME_FONT_STYLE = "12px";
/**
 * 头部尾部标签（倍率 / 增益 / MIDI 事实读数）的字体。
 *
 * 【为什么导出】绘制端要用**同一个**字号画，而宽度是用它量出来的。两处各写一个
 * 字面量时，改字号会让"量出来的宽度"与"画出来的宽度"分叉 —— 表现为文字压到
 * 名字上，或者明明放得下却提前隐藏。
 */
export const CLIP_HEADER_LABEL_FONT_STYLE = "10px";
const LABEL_FONT_STYLE = CLIP_HEADER_LABEL_FONT_STYLE;

/** A representative character set for estimating average char width. */
const CHAR_SAMPLE = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

/** 字符样本宽度的缓存键（字体族 + 字号样式），字体切换即换键。 */
let charSampleCacheKey = "";
let charSampleCacheWidth = 0;

/**
 * 取字符样本在给定字体下的像素宽度（带缓存）。
 *
 * 流程：以 `NAME_FONT_STYLE + fontFamily` 为键缓存 `measureText` 结果；
 * 键变化（字体/字号切换）时重测一次。
 *
 * 特殊说明：这是**每个 clip 每帧**都会走的路径，测量本身必须移出循环——
 * 缓存是这里唯一必要的优化，不能靠调用方保证。
 *
 * @param fontFamily CSS font-family。
 * @returns 样本字符串宽度（像素）。
 */
function charSampleWidth(fontFamily: string): number {
    const key = `${NAME_FONT_STYLE}|${fontFamily}`;
    if (key === charSampleCacheKey) return charSampleCacheWidth;
    charSampleCacheWidth = measureTextWidth(CHAR_SAMPLE, NAME_FONT_STYLE, fontFamily);
    charSampleCacheKey = key;
    return charSampleCacheWidth;
}

function clamp(value: number, min: number, max: number): number {
    return Math.min(max, Math.max(min, value));
}

/**
 * 将 playbackRate 数值格式化为 Clip 头部用的简洁标签。
 *
 * 规则：
 * - 非有限 / 非正值 → "x1"（兜底）。
 * - 保留至多 2 位小数，再去除末尾的 0 与可能多余的小数点：
 *   1.0 → "x1"、1.5 → "x1.5"、1.23 → "x1.23"、0.85 → "x0.85"。
 * - 这样可避免出现 "x1.50" 这种带冗余尾零，也避免历史实现里 1.0001 显示
 *   为 "x1.0" 时让用户难以判断是否真正发生了拉伸（Bug 修复，2026-06-30）。
 *
 * @param rate 播放速率（>0）
 * @returns 形如 "x1" / "x1.5" / "x1.23" 的标签。
 */
export function formatPlaybackRateLabel(rate: number): string {
    if (!Number.isFinite(rate) || rate <= 0) return "x1";
    // toFixed(2) → "1.00" / "1.50" / "1.23"，再去除末尾的 0 和孤立小数点
    const trimmed = rate.toFixed(2).replace(/\.?0+$/, "");
    return `x${trimmed.length > 0 ? trimmed : "1"}`;
}

/**
 * 解析用户输入的播放速率：接受 `1.5`、`x1.5`、`×1.5`、`1.5x`、`150%` 等形式
 * （% 按百分比换算）。返回 null 表示无法解析或数值非法（非有限 / ≤0）。
 * 是否钳制到速率上下限由调用方决定。
 */
export function parsePlaybackRateInput(raw: string): number | null {
    let text = raw.trim().toLowerCase();
    if (text.length === 0) return null;
    let percent = false;
    if (text.endsWith("%")) {
        percent = true;
        text = text.slice(0, -1).trim();
    }
    // 允许 "x1.5" / "×1.5" / "1.5x"（与角标展示格式一致）
    text = text.replace(/^[×x*]/, "").trim();
    text = text.replace(/[×x*]$/, "").trim();
    const value = Number(text);
    if (!Number.isFinite(value) || value <= 0) return null;
    const rate = percent ? value / 100 : value;
    if (!Number.isFinite(rate) || rate <= 0) return null;
    return rate;
}

function parseHexColor(color: string): { r: number; g: number; b: number } | null {
    if (!color.startsWith("#")) return null;
    const hex = color.slice(1);
    const normalized =
        hex.length === 3
            ? hex
                  .split("")
                  .map((part) => part + part)
                  .join("")
            : hex;
    if (normalized.length !== 6) return null;
    return {
        r: Number.parseInt(normalized.slice(0, 2), 16),
        g: Number.parseInt(normalized.slice(2, 4), 16),
        b: Number.parseInt(normalized.slice(4, 6), 16),
    };
}

function rgba(rgb: { r: number; g: number; b: number }, alpha: number): string {
    return `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${alpha})`;
}

// ── HSL 色彩归一化（Ableton 式"亮色块 + 深色波形"）──────────────────────
//
// 设计思路：Clip 主体是一块**明亮的轨道色**（粉彩明度带），波形与文字用
// 深色画在色块上。此前走的是"中等亮度色块 + 白波形"——为了保白波形对比
// 不得不把色块压暗，压暗后的颜色发闷发脏；翻转对比方向后色块可以放开
// 亮度，任何轨道色都出来"干净的糖果色"。
//
// 轨道色是用户随意挑的，归一化把任意输入收敛到可控区间：饱和度夹在
// [0.45, 0.68]、亮度夹在 [0.55, 0.72]，再按感知亮度二次校正。

type Hsl = { h: number; s: number; l: number };

function rgbToHsl(rgb: { r: number; g: number; b: number }): Hsl {
    const r = rgb.r / 255;
    const g = rgb.g / 255;
    const b = rgb.b / 255;
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const l = (max + min) / 2;
    if (max === min) return { h: 0, s: 0, l };
    const d = max - min;
    const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    let h: number;
    if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
    else if (max === g) h = ((b - r) / d + 2) * 60;
    else h = ((r - g) / d + 4) * 60;
    return { h, s, l };
}

function hueToRgb(p: number, q: number, tRaw: number): number {
    let t = tRaw;
    if (t < 0) t += 1;
    if (t > 1) t -= 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
}

function hslToRgb(hsl: Hsl): { r: number; g: number; b: number } {
    const { h, s, l } = hsl;
    if (s === 0) {
        const v = Math.round(l * 255);
        return { r: v, g: v, b: v };
    }
    const hue = (((h % 360) + 360) % 360) / 360;
    const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
    const p = 2 * l - q;
    return {
        r: Math.round(hueToRgb(p, q, hue + 1 / 3) * 255),
        g: Math.round(hueToRgb(p, q, hue) * 255),
        b: Math.round(hueToRgb(p, q, hue - 1 / 3) * 255),
    };
}

/** 感知亮度（0–1，Rec.601 加权）：人眼对绿最亮、对蓝最暗。 */
function perceivedLuminance(rgb: { r: number; g: number; b: number }): number {
    return (rgb.r * 0.299 + rgb.g * 0.587 + rgb.b * 0.114) / 255;
}

/**
 * 把 RGB 的整体感知亮度平移 `delta`（-1..1）。
 *
 * 三通道同加同减：`perceivedLuminance` 是通道的加权和（权重和为 1），因此三通道
 * 同加 `d` 恰好让感知亮度加 `d` —— 步长与轨道色**无关**，是定值。通道按 [0,255]
 * 夹取，所以极暗/极亮的色块上实际步长会略小于请求值。
 *
 * 【为什么不用 HSL 明度位移】HSL 的 l 与感知亮度不成比例（蓝紫色在 l=0.48 时
 * 感知亮度远低于黄色），同一档明度位移在不同色相上得到明显不同的可见步长——
 * 视觉门禁因此会在某些轨道色上莫名变红。这里直接在感知亮度上做加法。
 */
function shiftLuminance(
    rgb: { r: number; g: number; b: number },
    delta: number,
): { r: number; g: number; b: number } {
    const offset = Math.round(delta * 255);
    return {
        r: clamp(Math.round(rgb.r + offset), 0, 255),
        g: clamp(Math.round(rgb.g + offset), 0, 255),
        b: clamp(Math.round(rgb.b + offset), 0, 255),
    };
}

/** 默认轨道色：中性灰（偏深）。未设色/异常色的轨道呈现安静的灰块。 */
export const DEFAULT_TRACK_COLOR = "#74787e";

/** 色块的感知亮度目标带：同一主题内所有轨道色视觉重量一致，
 * 时间线整体安静、有序（Cubase 默认主题式"彩色灰"）。
 * 浅色主题 = 更亮的中低明度（0.52-0.62，配深色前景，块面在浅色界面里
 * 只轻轻"浮"出来，不突兀）；深色主题 = 整体压暗（0.30-0.42，配浅色
 * 前景，大色块在近黑泳道上不再发飘）。 */
const CLIP_LUMINANCE_BAND = {
    light: { min: 0.52, max: 0.62 },
    dark: { min: 0.3, max: 0.42 },
} as const;

/** 轨道色饱和度带：块面大、常驻视野，高饱和会喧宾夺主（"糖果感"）。
 * 两主题共用同一低饱和带 —— 靠明度和前景色方向区分主题。 */
const CLIP_SATURATION_BAND = { min: 0.12, max: 0.22 } as const;

/**
 * 泳道底色的 RGB 分量（clip 背后的轨道区背景）。
 *
 * 半透明色块最终都要与它合成，所以"顶部控件条与音频体分不分得开"必须在
 * 合成之后判断；渲染端的相邻 clip 分隔缝画的也是同一个色。
 */
const LANE_BACKGROUND_RGB = {
    light: { r: 237, g: 240, b: 245 },
    dark: { r: 31, g: 31, b: 31 },
} as const;

/**
 * 顶部控件条相对音频主体的感知亮度步长（正数；方向按主题取）。
 *
 * 【为什么是"背离文字色"而不是"提亮/压深一档"】旧实现按主题给 header 一档 HSL
 * 明度位移（深色 +0.06 / 浅色 −0.05），两个问题：
 * 1. 位移方向**指向文字色** —— 深色主题配浅色文字却把 header 提亮、浅色主题配
 *    深色文字却把 header 压深，文字对比不升反降。现在反过来：深色主题把 header
 *    压深、浅色主题把 header 提亮，两个主题的文字对比都变好（深色主题约 4.4:1
 *    → 12:1，浅色主题约 4.1:1 → 8:1）；
 * 2. 合成后的明度差只有 0.047–0.064，读起来像"同一块表面的高光"而不是"另一块
 *    UI 区域"，于是用户以为顶部也能拉渐变（实际不能）——Issue 141 的第二点。
 *
 * 0.16 由视觉门禁（`timelineCanvasStyle.test.ts`）的合成明度差下限钉住：门禁要求
 * 步长 ≥0.09，实测最坏组合（浅色主题 + 纯黑轨道色）约 0.10。
 */
const HEADER_LUMINANCE_STEP = 0.16;

/**
 * 轨道色 → 归一化 HSL。
 *
 * 两级收敛：
 * 1. HSL 夹取（饱和度、亮度各自限幅）；
 * 2. **感知亮度**校正 —— HSL 的 l 不等于人眼亮度：蓝紫色在 l=0.48 时感知
 *    亮度只有 ~0.21（发黑，暗背景上隐形），黄绿色则偏亮。按感知亮度迭代
 *    微调 l，把任意色相的色块都收敛到同一视觉明度带，时间线才整齐。
 */
function normalizeTrackHsl(color: string, darkMode: boolean): Hsl {
    const base = rgbToHsl(parseHexColor(color) ?? { r: 138, g: 144, b: 153 });
    const band = darkMode ? CLIP_LUMINANCE_BAND.dark : CLIP_LUMINANCE_BAND.light;
    // 中性灰直通：默认轨道色是灰色，不能被强行拉成彩色 —— 低饱和输入
    // 只做明度归一，保持无彩。
    if (base.s < 0.1) {
        const gl = darkMode ? clamp(base.l, 0.26, 0.4) : clamp(base.l, 0.4, 0.6);
        return { h: base.h, s: 0, l: gl };
    }
    const hsl: Hsl = {
        h: base.h,
        s: clamp(base.s, CLIP_SATURATION_BAND.min, CLIP_SATURATION_BAND.max),
        l: clamp(base.l, darkMode ? 0.28 : 0.46, darkMode ? 0.44 : 0.6),
    };
    for (let i = 0; i < 16; i += 1) {
        const lum = perceivedLuminance(hslToRgb(hsl));
        if (lum < band.min) {
            hsl.l = Math.min(0.85, hsl.l + 0.02);
        } else if (lum > band.max) {
            hsl.l = Math.max(0.05, hsl.l - 0.02);
        } else {
            break;
        }
    }
    return hsl;
}

/**
 * 轨道色 → 归一化后的 CSS 颜色（轨道头取色显示用）。
 *
 * Clip 色块画的是归一化色，轨道头的色条/取色块**必须显示同一个颜色**——
 * 否则"挑的颜色"和"时间线上实际出现的颜色"对不上，用户会以为取色器坏了。
 */
export function normalizedTrackColorCss(
    color: string | undefined | null,
    darkMode = false,
): string {
    const rgb = hslToRgb(normalizeTrackHsl(color ?? DEFAULT_TRACK_COLOR, darkMode));
    return `rgb(${rgb.r}, ${rgb.g}, ${rgb.b})`;
}

/**
 * 从基准 HSL 派生明度变体（header 调暗、badge 更暗、旋钮提亮……）。
 * 整个 Clip 的所有颜色都从同一个归一化基准派生 —— 它们天然同调，
 * 不会出现"header 和 body 两张皮"。
 */
function shadeHsl(base: Hsl, lightnessDelta: number, saturationDelta = 0): Hsl {
    return {
        h: base.h,
        s: clamp(base.s + saturationDelta, 0, 1),
        l: clamp(base.l + lightnessDelta, 0, 1),
    };
}

/**
 * 泳道底色（clip 背后的轨道区背景）。
 *
 * 【为什么由样式模块给出】色块是半透明的（深色 ~18% / 浅色 ~24% 透明），最终
 * 呈现的颜色是它与泳道底色的**合成结果**。因此"顶部控件条与音频体分不分得开"
 * 只能在合成之后判断，视觉门禁（`timelineCanvasStyle.test.ts`）需要这个底色做
 * 合成。渲染端的相邻 clip 分隔缝画的也是同一个色（见 `timelineCanvasRenderer`），
 * 两处共用一个来源，而不是各写一份字面量——两份常量迟早漂移。
 */
export function timelineLaneBackgroundCss(darkMode: boolean): string {
    const { r, g, b } = LANE_BACKGROUND_RGB[darkMode ? "dark" : "light"];
    return `rgb(${r}, ${g}, ${b})`;
}

/**
 * Clip 圆角半径（px）。
 *
 * 参考 Ableton Live / REAPER：Clip 近乎直角 —— 边界即命中边界，用户对
 * "边缘在哪、能不能抓"的判断不被圆角干扰。保留 1.5px 只为消除直角的
 * 像素锯齿，视觉上不可辨。绘制端按 Clip 实际尺寸再收敛一次。
 */
export const CLIP_CORNER_RADIUS_PX = 1.5;

function ellipsizeText(text: string, maxChars: number): string {
    if (maxChars <= 0) return "";
    if (text.length <= maxChars) return text;
    if (maxChars <= 3) return ".".repeat(maxChars);
    return `${text.slice(0, maxChars - 3)}...`;
}

export function computeTimelineFadeShadeRange(args: {
    widthPx: number;
    fadeInPx: number;
    fadeOutPx: number;
}): {
    startPx: number;
    endPx: number;
} | null {
    const widthPx = Math.max(1, args.widthPx);
    const startPx = clamp(args.fadeInPx, 0, widthPx);
    const endPx = clamp(widthPx - args.fadeOutPx, 0, widthPx);
    if (endPx <= startPx) return null;
    return { startPx, endPx };
}

export function buildTimelineClipVisualStyle(args: {
    widthPx: number;
    trackColor?: string;
    selected: boolean;
    muted: boolean;
    gain: number;
    playbackRate: number;
    name: string;
    fontFamily?: string;
    /**
     * 片段内容类型。缺省 audio；isPitchAdjustment 仅保留给旧调用点。
     */
    contentKind?: TimelineClipHeaderContentKind;
    origin?: "host_audio" | "host_midi" | "local_audio" | "local_midi";
    /**
     * 预览身份（与 contentKind 正交）：决定是否挂 `SRC` / `MIDI` 徽标。
     *
     * 缺省 `null` = 不挂徽标（旧调用点 / 基准脚本不需要它）。
     */
    identityKind?: TimelineClipIdentityKind | null;
    /** 监听开（preview.enabled）：MIDI chip 右上角的小圆点。 */
    midiPreviewEnabled?: boolean;
    /** @deprecated 使用 contentKind。true 等价于 pitch_reference。 */
    isPitchAdjustment?: boolean;
    groupId?: string;
    isGroupActive?: boolean;
    isGroupDisabled?: boolean;
    /** 主题模式：决定色块明度带与前景（文字/徽章/旋钮/波形）的深浅方向 */
    darkMode?: boolean;
}): {
    headerFill: string;
    bodyFill: string;
    borderStroke: string;
    textFill: string;
    muteBadgeFill: string;
    muteBadgeStroke: string;
    muteBadgeTextFill: string;
    muteBadgeLabel: string;
    muteBadgeWidth: number;
    muteBadgeHeight: number;
    muteBadgeRadius: number;
    muteBadgeOffsetX: number;
    muteBadgeOffsetY: number;
    chainBadgeFill: string;
    chainBadgeStroke: string;
    chainBadgeTextFill: string;
    chainBadgeWidth: number;
    chainBadgeHeight: number;
    chainBadgeRadius: number;
    chainBadgeOffsetX: number;
    chainBadgeOffsetY: number;
    formantBadgeFill: string;
    formantBadgeStroke: string;
    formantBadgeTextFill: string;
    formantBadgeLabel: string;
    formantBadgeWidth: number;
    formantBadgeHeight: number;
    formantBadgeRadius: number;
    formantBadgeOffsetX: number;
    formantBadgeOffsetY: number;
    gainKnobFill: string;
    gainKnobStroke: string;
    gainKnobIndicator: string;
    gainKnobCoreFill: string;
    gainKnobAngleDeg: number;
    gainKnobRadius: number;
    gainKnobCenterOffsetX: number;
    gainKnobCenterOffsetY: number;
    showPlaybackRate: boolean;
    playbackRateLabel: string;
    gainLabel: string;
    displayName: string;
    mutedAlpha: number;
    leadingControlsWidth: number;
    trailingReservePx: number;
    /**
     * 增益标签（如 `+0.0dB`）的像素宽度。
     *
     * 【为什么必须由样式解析给出】绘制端要它做右对齐，命中端（`clipHeaderControls`）
     * 要它划标签命中区。若命中端自己再测一次，字体或测量环境变化时两份宽度会分叉
     * ——「看到的」与「可点的」就不再一致。
     */
    gainLabelWidth: number;
    /** 速率标签（如 `x1`）的像素宽度；标签不可见时为 0。 */
    rateLabelWidth: number;
    showMuteBadge: boolean;
    showChainBadge: boolean;
    showFormantBadge: boolean;
    /**
     * MIDI 身份 chip：**控件**（左键打开编辑器、右键出菜单），不是状态文字。
     *
     * 【为什么不再是 MIDI / SRC 文字】它们是同一条信息的两种取值，而文字既不可点、
     * 又占掉 26–30px 的头部空间。一个 16×14 的图标 chip 同时解决了「太长」与
     * 「不像按钮」两件事。
     */
    showIdentityBadge: boolean;
    identityBadgeKind: "audio" | "midiNotes" | "midiPitchSource" | "midiPitchReference" | "";
    /** 监听开（preview.enabled）—— chip 右上角的小圆点。 */
    identityBadgeMonitor: boolean;
    identityBadgeFill: string;
    identityBadgeStroke: string;
    identityBadgeGlyph: string;
    identityBadgeWidth: number;
    identityBadgeHeight: number;
    identityBadgeRadius: number;
    identityBadgeOffsetX: number;
    identityBadgeOffsetY: number;
    showGainKnob: boolean;
    showGainLabel: boolean;
    showName: boolean;
    borderLineWidth: number;
    snapOffsetTriFill: string;
    snapOffsetTriStroke: string;
    fadeHandleFill: string;
    fadeHandleStroke: string;
} {
    const fontFamily = args.fontFamily || resolveFontFamily();
    const trackColor = args.trackColor ?? DEFAULT_TRACK_COLOR;
    const darkMode = args.darkMode ?? false;
    // ── 色块配色（前景方向跟随主题）──────────────────
    // 浅色主题 = 中明度低饱和色块 + 深色前景；深色主题 = 压暗的低饱和色块
    // + 浅色前景（Ableton 深色主题式）。主体带 ~18% 透明度，泳道底色透出，
    // 大片色块不再"糊死"一团。
    //
    // muted：饱和度压到近灰、明度再沉一档 —— 沉下去后活跃 clip 的层级自然浮现。
    const baseHsl = normalizeTrackHsl(trackColor, darkMode);
    const clipHsl: Hsl = args.muted
        ? {
              h: baseHsl.h,
              s: 0.06,
              l: darkMode ? Math.max(0.1, baseHsl.l - 0.05) : Math.max(0.08, baseHsl.l - 0.12),
          }
        : args.selected
          ? shadeHsl(baseHsl, 0.04)
          : baseHsl;
    const bodyRgb = hslToRgb(clipHsl);
    // header 条带：整体亮度**背离文字色**一档，读作独立的控件条（chrome），
    // 而不是色块上的一道高光。见 HEADER_LUMINANCE_STEP 的推导。
    const headerRgb = shiftLuminance(
        bodyRgb,
        darkMode ? -HEADER_LUMINANCE_STEP : HEADER_LUMINANCE_STEP,
    );

    const contentKind: TimelineClipHeaderContentKind =
        args.contentKind ?? (args.isPitchAdjustment === true ? "pitch_reference" : "audio");
    const {
        showChain,
        showMute,
        showFormant,
        showGainKnob: gainKnobAllowed,
        showPlaybackRate,
        showGainLabel,
        showName,
        showSourceBadge,
        showMidiBadge,
    } = resolveTimelineClipHeaderVisibility(args.widthPx, contentKind, args.identityKind ?? null);
    // ARA-only 宿主读不到 item D_VOL：旋钮不显示（读数由 gainEditable 兜底）。
    const gainEditable = args.origin
        ? canEditItemGainOrigin(args.origin)
        : canEditItemGainOrigin("host_audio");
    const showGainKnob = gainKnobAllowed && gainEditable;
    const showChainBadge = showChain && args.groupId != null;

    // Compute labels early so we can measure their widths with the correct font
    const playbackRate =
        Number.isFinite(args.playbackRate) && args.playbackRate > 0 ? args.playbackRate : 1;
    const playbackRateLabel = formatPlaybackRateLabel(playbackRate);
    // 唯一格式化入口：含单位、含 -inf、含正号；不要在调用点拼 "dB"。
    // ARA-only 宿主读不到 item D_VOL：不要显示一个假的 0 dB。
    const gainLabel = gainEditable ? formatGainDbLabel(args.gain) : "—";

    // Font-aware trailing reserve: measure actual label widths
    const gainLabelWidth = showGainLabel
        ? measureTextWidth(gainLabel, LABEL_FONT_STYLE, fontFamily)
        : 0;
    const rateLabelWidth =
        showGainLabel && showPlaybackRate
            ? measureTextWidth(playbackRateLabel, LABEL_FONT_STYLE, fontFamily)
            : 0;
    const trailingReservePx = showGainLabel
        ? showPlaybackRate
            ? rateLabelWidth + gainLabelWidth + 16
            : gainLabelWidth + 12
        : showGainKnob
          ? 26
          : 10;

    const muteBadgeWidth = 20;
    const muteBadgeHeight = 14;
    const muteBadgeRadius = 4;
    const chainBadgeWidth = 20;
    const chainBadgeHeight = 14;
    const chainBadgeRadius = 4;
    const formantBadgeWidth = 20;
    const formantBadgeHeight = 14;
    const formantBadgeRadius = 4;
    const gainKnobRadius = 7;
    const gainKnobCenterOffsetX = 15;
    const gainKnobCenterOffsetY = 10;
    const chainBadgeOffsetX = showGainKnob ? 28 : 8;
    const chainBadgeOffsetY = 3;
    const muteBadgeOffsetX = showChainBadge
        ? chainBadgeOffsetX + chainBadgeWidth + 2
        : chainBadgeOffsetX;
    const muteBadgeOffsetY = 3;
    const formantBadgeOffsetX = muteBadgeOffsetX + muteBadgeWidth + 2;
    const formantBadgeOffsetY = 3;

    // Compute right edge of left-side controls dynamically (chain-aware)
    const controlsRightEdge = showFormant
        ? formantBadgeOffsetX + formantBadgeWidth
        : showMute
          ? muteBadgeOffsetX + muteBadgeWidth
          : showChainBadge
            ? chainBadgeOffsetX + chainBadgeWidth
            : showGainKnob
              ? gainKnobCenterOffsetX + gainKnobRadius + 2
              : 8;
    /*
     * 身份徽标：`SRC`（音高来源）/ `MIDI`（普通 MIDI 内容）。两者互斥 ——
     * 一条片段在预览上只有一种身份 —— 因此**一个槽位**就够了，不需要两套
     * 偏移量。它排在控件条的最右端：控件是"能点的"，身份是"读的"。
     */
    /*
     * chip 的可见性沿用绘制端原有的三档宽度阈值（它们保证"放得下"），
     * 但宽度从 26/30 收到 16 —— 省下的 10–14px 直接还给名称区。
     */
    const identityBadgeKind = (args.identityKind ?? "") as
        "audio" | "midiNotes" | "midiPitchSource" | "midiPitchReference" | "";
    const showIdentityBadge =
        identityBadgeKind === "midiPitchSource"
            ? showSourceBadge
            : identityBadgeKind === "midiNotes"
              ? showMidiBadge
              : identityBadgeKind === "midiPitchReference";
    const identityBadgeWidth = showIdentityBadge ? 16 : 0;
    const identityBadgeHeight = 14;
    const identityBadgeRadius = 4;
    const identityBadgeOffsetX = controlsRightEdge + 2;
    const identityBadgeOffsetY = 3;
    const controlsRightEdgeWithBadge = showIdentityBadge
        ? identityBadgeOffsetX + identityBadgeWidth
        : controlsRightEdge;
    const leadingControlsWidth = controlsRightEdgeWithBadge + 10;

    // Chain badge：禁用=红（白字）、激活=金（深字）、中性=随主题的半透明底。
    const chainBadgeFill = args.isGroupDisabled
        ? "rgba(189, 54, 54, 0.95)"
        : args.isGroupActive
          ? "rgba(233, 185, 47, 0.95)"
          : darkMode
            ? "rgba(255, 255, 255, 0.14)"
            : "rgba(0, 0, 0, 0.16)";
    const chainBadgeStroke = args.isGroupDisabled
        ? "rgba(120, 22, 22, 0.8)"
        : args.isGroupActive
          ? "rgba(122, 88, 6, 0.75)"
          : darkMode
            ? "rgba(255, 255, 255, 0.25)"
            : "rgba(0, 0, 0, 0.28)";
    const chainBadgeTextFill = args.isGroupDisabled
        ? "rgba(255, 244, 244, 0.96)"
        : args.isGroupActive
          ? "rgba(56, 42, 4, 0.96)"
          : darkMode
            ? "rgba(235, 240, 248, 0.95)"
            : "rgba(28, 32, 40, 0.92)";

    const textStartPx = controlsRightEdgeWithBadge + 6;

    // Font-aware average char width for name truncation.
    // 平均字宽只依赖 (fontStyle, fontFamily) 这一个组合，而它此前**每个 clip
    // 每帧都要重新测一次**（400 clip 即 400 次 measureText）。缓存后整帧只
    // 在字体真正变化时测一次。
    const avgCharWidth = Math.max(1, charSampleWidth(fontFamily) / CHAR_SAMPLE.length);
    const maxChars = Math.max(
        1,
        Math.floor((args.widthPx - textStartPx - trailingReservePx) / avgCharWidth),
    );

    // 角标手柄（吸附偏移三角 / 渐变角三角）：填充取与色块相反的深/浅，保证任意
    // 轨道色上都可辨（写死的黄色在绿/黄轨道色块上会隐身）。深色主题一律浅色；
    // 浅色主题按体感亮度切换（阈值 0.35 覆盖默认灰轨道）。
    const handleFill = darkMode
        ? "rgba(255, 255, 255, 0.92)"
        : perceivedLuminance(bodyRgb) >= 0.35
          ? "rgba(22, 26, 34, 0.88)"
          : "rgba(255, 255, 255, 0.92)";
    const handleStroke = darkMode
        ? "rgba(0, 0, 0, 0.40)"
        : perceivedLuminance(bodyRgb) >= 0.35
          ? "rgba(255, 255, 255, 0.55)"
          : "rgba(0, 0, 0, 0.40)";

    return {
        // 主体半透明（浅色 24% / 深色 18%）：泳道底色透出，大片色块不再
        // 是"糊死"的鲜艳一整块；浅色主题多透一档，块面更轻。
        headerFill: rgba(headerRgb, darkMode ? 0.85 : 0.8),
        bodyFill: rgba(bodyRgb, darkMode ? 0.82 : 0.76),
        // 描边：选中 = 白色 2px（在提亮的色块上清晰醒目，REAPER 惯例）；
        // 未选中 = 主题对比色 1px —— 深色主题亮线、浅色主题暗线（不再用
        // 同色调淡描边）。相邻 clip 交界处两条对比线并排，任何轨道色/主题
        // 下都能一眼看出是两个 clip，而不是连续的同一块。
        borderStroke: args.selected
            ? "rgba(255, 255, 255, 0.6)"
            : darkMode
              ? "rgba(235, 240, 248, 0.50)"
              : "rgba(22, 26, 34, 0.55)",
        borderLineWidth: args.selected ? 2 : 1,
        snapOffsetTriFill: handleFill,
        snapOffsetTriStroke: handleStroke,
        fadeHandleFill: handleFill,
        fadeHandleStroke: handleStroke,
        textFill: darkMode ? "rgba(235, 240, 248, 0.95)" : "rgba(28, 32, 40, 0.92)",
        muteBadgeFill: args.muted
            ? "rgba(189, 54, 54, 0.95)"
            : darkMode
              ? "rgba(255, 255, 255, 0.14)"
              : "rgba(0, 0, 0, 0.16)",
        muteBadgeStroke: args.muted
            ? "rgba(120, 22, 22, 0.8)"
            : darkMode
              ? "rgba(255, 255, 255, 0.25)"
              : "rgba(0, 0, 0, 0.28)",
        muteBadgeTextFill: args.muted
            ? "rgba(255, 244, 244, 0.96)"
            : darkMode
              ? "rgba(235, 240, 248, 0.95)"
              : "rgba(28, 32, 40, 0.92)",
        muteBadgeLabel: "M",
        muteBadgeWidth,
        muteBadgeHeight,
        muteBadgeRadius,
        muteBadgeOffsetX,
        muteBadgeOffsetY,
        chainBadgeFill,
        chainBadgeStroke,
        chainBadgeTextFill,
        chainBadgeWidth,
        chainBadgeHeight,
        chainBadgeRadius,
        chainBadgeOffsetX,
        chainBadgeOffsetY,
        formantBadgeFill: darkMode ? "rgba(255, 255, 255, 0.14)" : "rgba(0, 0, 0, 0.16)",
        formantBadgeStroke: darkMode ? "rgba(255, 255, 255, 0.25)" : "rgba(0, 0, 0, 0.28)",
        formantBadgeTextFill: darkMode ? "rgba(235, 240, 248, 0.95)" : "rgba(28, 32, 40, 0.92)",
        formantBadgeLabel: "F",
        formantBadgeWidth,
        formantBadgeHeight,
        formantBadgeRadius,
        formantBadgeOffsetX,
        formantBadgeOffsetY,
        /*
         * 来源徽标用**固定的青**，不是片段颜色：音高来源是一个身份，不是一种
         * 素材色。同一条来源放在任何轨道色上都该长得一样，而且要与卷帘里的
         * 派生线同色 —— 否则"这两个东西是一回事"只能靠记忆。
         */
        showIdentityBadge,
        identityBadgeKind,
        identityBadgeMonitor: args.midiPreviewEnabled === true,
        /*
         * 徽标颜色一律走主题 token（N-06）。
         *
         * 【为什么不能再写死 rgba】这三笔是时间轴上**唯一**还硬编码颜色的控件：
         * 换主题、换强调色之后，其它所有控件都跟着变，只有 MIDI chip 还是那抹青 ——
         * 而它恰好是"这条片段是什么"的第一眼信息。token 的兜底值保留旧观感，
         * 只用于没有 CSS 变量的环境（单测、离屏渲染）。
         */
        identityBadgeFill: showSourceBadge
            ? resolveThemeColor(
                  "--qt-accent-subtle",
                  darkMode ? "rgba(34, 211, 238, 0.20)" : "rgba(8, 145, 178, 0.18)",
              )
            : resolveThemeColor(
                  "--qt-subtle-3",
                  darkMode ? "rgba(255, 255, 255, 0.14)" : "rgba(0, 0, 0, 0.16)",
              ),
        identityBadgeStroke: showSourceBadge
            ? resolveThemeColor(
                  "--qt-accent",
                  darkMode ? "rgba(34, 211, 238, 0.55)" : "rgba(8, 145, 178, 0.50)",
              )
            : resolveThemeColor(
                  "--qt-border",
                  darkMode ? "rgba(255, 255, 255, 0.25)" : "rgba(0, 0, 0, 0.28)",
              ),
        identityBadgeGlyph: showSourceBadge
            ? resolveThemeColor(
                  "--qt-accent-text",
                  darkMode ? "rgba(34, 211, 238, 0.95)" : "rgba(8, 145, 178, 0.95)",
              )
            : resolveThemeColor(
                  "--qt-text",
                  darkMode ? "rgba(235, 240, 248, 0.95)" : "rgba(28, 32, 40, 0.92)",
              ),
        identityBadgeWidth,
        identityBadgeHeight,
        identityBadgeRadius,
        identityBadgeOffsetX,
        identityBadgeOffsetY,
        gainKnobFill: darkMode ? "rgba(255, 255, 255, 0.16)" : "rgba(0, 0, 0, 0.2)",
        gainKnobStroke: darkMode ? "rgba(255, 255, 255, 0.32)" : "rgba(0, 0, 0, 0.38)",
        gainKnobIndicator: darkMode ? "rgba(235, 240, 248, 0.95)" : "rgba(28, 32, 40, 0.95)",
        gainKnobCoreFill: darkMode ? "rgba(0, 0, 0, 0.35)" : "rgba(255, 255, 255, 0.4)",
        gainKnobAngleDeg: gainKnobAngleDeg(args.gain),
        gainKnobRadius,
        gainKnobCenterOffsetX,
        gainKnobCenterOffsetY,
        showPlaybackRate,
        playbackRateLabel,
        gainLabel,
        displayName: ellipsizeText(args.name, maxChars),
        // muted 已由去饱和的亮灰块表达，保持不透明（透背景会显脏）。
        mutedAlpha: 1,
        leadingControlsWidth,
        trailingReservePx,
        gainLabelWidth,
        rateLabelWidth,
        showMuteBadge: showMute,
        showChainBadge,
        showFormantBadge: showFormant,
        showGainKnob,
        showGainLabel,
        showName,
    };
}
