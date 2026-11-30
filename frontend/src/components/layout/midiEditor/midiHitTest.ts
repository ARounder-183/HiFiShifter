/**
 * MIDI 卷帘的命中测试（纯函数，node 可测）。
 *
 * # 与绘制共用同一个投影
 *
 * 矩形的唯一来源是 `midiViewport.noteRect`。本模块**不重算**任何坐标，
 * 因此"画在这里、点在那里"在结构上不可能发生。
 *
 * # 行内没有死区
 *
 * 纵向判定用**整行高**（`rowTopAtPitch` 起的 `rowHeightPx`），不是音符矩形高度。
 * 旧实现用 `Math.max(3, rowHeight * 0.72)` 并且以**行顶**为 y，于是每行下缘
 * 28% 是点不到的死区 —— rowHeight 8–12px 时就是 2–3px 的"莫名其妙点不中"。
 * 矩形高度仍比行高小 1px（视觉缝），但那 1px 依然落在命中区里。
 *
 * # 边缘带要随目标缩小
 *
 * 5px 的边缘带在 20px 宽的短音符上会吃掉一半 —— 用户想拖动整条，结果每次
 * 都在拉伸。因此实际带宽取 `min(edgeBandPx, width / 3)`：短音符中间仍有一块
 * "移动"区。
 */

import {
    noteRect,
    rectsIntersect,
    rowTopAtPitch,
    secToX,
    type MidiNoteLike,
    type MidiRect,
    type MidiViewport,
} from "./midiViewport";

/** 一次音符命中：命中的数组下标与落在哪条边缘上。 */
export interface MidiNoteHit {
    readonly index: number;
    /** `null` = 命中主体（移动），否则是待拉伸的那条边。 */
    readonly edge: "left" | "right" | null;
}

/** 桌面指针的边缘带宽（CSS px）。 */
export const MIDI_EDGE_BAND_PX = 5;
/** 触摸 / 笔的边缘带宽：手指比鼠标粗，5px 几乎不可能命中。 */
export const MIDI_TOUCH_EDGE_BAND_PX = 10;

/** 按设备剖面取边缘带宽。 */
export function edgeBandForInput(touch: boolean): number {
    return touch ? MIDI_TOUCH_EDGE_BAND_PX : MIDI_EDGE_BAND_PX;
}

/** 输入是否可用（NaN / Infinity 一律视为不可用，绝不猜一个坐标）。 */
function finite(...values: readonly number[]): boolean {
    for (const value of values) if (!Number.isFinite(value)) return false;
    return true;
}

/**
 * 命中一个音符。
 *
 * 规则（顺序即语义）：
 * 1. **倒序遍历**（后画的在上），命中即返回；
 * 2. 纵向用整行高（无死区）；
 * 3. 横向用音符矩形外扩边缘带；
 * 4. 边缘带宽取 `min(edgeBandPx, width / 3)`。
 */
export function hitNote(args: {
    readonly notes: readonly MidiNoteLike[];
    readonly v: MidiViewport;
    readonly xPx: number;
    readonly yPx: number;
    readonly edgeBandPx: number;
}): MidiNoteHit | null {
    const { notes, v, xPx, yPx } = args;
    if (!finite(xPx, yPx)) return null;
    const band = Math.max(0, Number.isFinite(args.edgeBandPx) ? args.edgeBandPx : 0);
    for (let index = notes.length - 1; index >= 0; index -= 1) {
        const note = notes[index]!;
        if (!finite(note.startSec, note.endSec, note.note)) continue;
        const rowTop = rowTopAtPitch(v, note.note);
        if (yPx < rowTop || yPx > rowTop + v.rowHeightPx) continue;
        const rect = noteRect(v, note);
        if (xPx < rect.left - band || xPx > rect.left + rect.width + band) continue;
        const inner = Math.min(band, rect.width / 3);
        const edge: "left" | "right" | null =
            xPx <= rect.left + inner
                ? "left"
                : xPx >= rect.left + rect.width - inner
                  ? "right"
                  : null;
        return { index, edge };
    }
    return null;
}

/**
 * 框选：返回**与框相交**的音符下标（升序）。
 *
 * 采用"相交即选中"而不是"完全包含"：与参数编辑器的选区同语义，
 * 也让"从右下往左上框"这种习惯动作不必精确覆盖整条音符。
 */
export function hitNotesInRect(args: {
    readonly notes: readonly MidiNoteLike[];
    readonly v: MidiViewport;
    readonly rect: MidiRect;
}): number[] {
    const { notes, v, rect } = args;
    if (!finite(rect.left, rect.top, rect.width, rect.height)) return [];
    const out: number[] = [];
    for (let index = 0; index < notes.length; index += 1) {
        const note = notes[index]!;
        if (!finite(note.startSec, note.endSec, note.note)) continue;
        if (rectsIntersect(noteRect(v, note), rect)) out.push(index);
    }
    return out;
}

/**
 * 框选命中（**内容坐标**）。
 *
 * 与 `hitNotesInRect` 的区别：这里的矩形是“时间区间 × 音高区间”，不是像素矩形。
 * 因此在自动滚屏 / 缩放 / 窗口尺寸变化之后，同一个框仍然覆盖同一批音符 ——
 * 这正是“框选随内容扩展/伸缩”的实现基础。
 *
 * 语义与参数编辑器一致：**相交即命中**（不要求完全包含）。
 */
export function hitNotesInContentRect(args: {
    readonly notes: readonly MidiNoteLike[];
    readonly startSec: number;
    readonly endSec: number;
    readonly lowPitch: number;
    readonly highPitch: number;
}): number[] {
    const { notes } = args;
    const startSec = Math.min(args.startSec, args.endSec);
    const endSec = Math.max(args.startSec, args.endSec);
    const lowPitch = Math.min(args.lowPitch, args.highPitch);
    const highPitch = Math.max(args.lowPitch, args.highPitch);
    if (!finite(startSec, endSec, lowPitch, highPitch)) return [];
    const out: number[] = [];
    for (let index = 0; index < notes.length; index += 1) {
        const note = notes[index]!;
        if (!finite(note.startSec, note.endSec, note.note)) continue;
        // 音符占 [startSec, endSec] × [note, note + 1) —— 与绘制时的整行语义一致。
        if (note.endSec < startSec || note.startSec > endSec) continue;
        if (note.note + 1 <= lowPitch || note.note >= highPitch) continue;
        out.push(index);
    }
    return out;
}

/**
 * 力度 lane 的命中：返回"柱子在横向 `tolerancePx` 内且最近"的音符下标。
 *
 * 【为什么只看横向】lane 的纵向是力度值（0–127），点哪一行都应该改同一个音符 ——
 * 用户按住的是"这根柱子"，不是"这个力度值"。因此纵向完全不参与判定。
 *
 * 同距离时取**后画**的那一枚（与卷帘的倒序命中一致）。
 */
export function hitVelocityBar(args: {
    readonly notes: readonly MidiNoteLike[];
    readonly v: MidiViewport;
    readonly xPx: number;
    readonly tolerancePx: number;
}): number | null {
    const { notes, v, xPx } = args;
    if (!finite(xPx)) return null;
    const tolerance = Math.max(1, Number.isFinite(args.tolerancePx) ? args.tolerancePx : 6);
    let best: number | null = null;
    let bestDistance = Infinity;
    for (let index = 0; index < notes.length; index += 1) {
        const note = notes[index]!;
        if (!finite(note.startSec)) continue;
        const distance = Math.abs(secToX(v, note.startSec) - xPx);
        if (distance > tolerance) continue;
        if (distance <= bestDistance) {
            bestDistance = distance;
            best = index;
        }
    }
    return best;
}
