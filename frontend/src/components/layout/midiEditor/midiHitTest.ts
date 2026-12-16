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
    type MidiNoteLike,
    type MidiRect,
    type MidiViewport,
} from "./midiViewport";
import { hitIndexed, indexFor, timeIndexFor } from "./midiNoteIndex";
import { timeBandIntersects } from "../../../features/selection/marqueeHit";
import type { MarqueeMode } from "../../../features/selection/marqueeMode";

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
 * 1. 只考察**指针所在的那一行**（最多两行：正好压在行边界时上下各一行）；
 * 2. 行内**倒序遍历**（后画的在上），取下标最大的那一枚；
 * 3. 纵向用整行高（无死区）；
 * 4. 横向用音符矩形外扩边缘带，带宽取 `min(edgeBandPx, width / 3)`。
 *
 * 【为什么走索引】旧实现每次都从最后一枚倒扫整张表：1000 枚音符 × 120Hz 悬停 ≈
 * 每秒 12 万次比较。索引（`midiNoteIndex`）把"看哪些音符"从 O(n) 降到 O(行内)，
 * 判定规则一字未改 —— 等价性由 `midiNoteIndex.test.ts` 逐项比对线性实现。
 */
export function hitNote(args: {
    readonly notes: readonly MidiNoteLike[];
    readonly v: MidiViewport;
    readonly xPx: number;
    readonly yPx: number;
    readonly edgeBandPx: number;
    /**
     * 可见通道掩码（bit i = 通道 i 可见）。缺省 = 全部可见。
     *
     * 【为什么是后置过滤而不是索引过滤】索引按音高行分桶，与通道无关；把掩码塞进
     * 索引会让"改一次可见性"重建整张索引。后置过滤的代价是"隐藏音符恰好压在可见
     * 音符之上时，那一次点击落空" —— 而用户隐藏一个通道的意图正是"别让我碰到它"。
     */
    readonly channelMask?: number;
}): MidiNoteHit | null {
    const hit = hitIndexed(indexFor(args.notes), args.v, args.xPx, args.yPx, args.edgeBandPx);
    if (!hit) return null;
    const mask = args.channelMask;
    if (mask == null) return hit;
    const note = args.notes[hit.index];
    if (!note) return hit;
    return (mask & (1 << Math.round(note.channel ?? 0))) !== 0 ? hit : null;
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
    /** 可见通道掩码（缺省 = 全部可见）。见 `hitNote` 的同名字段。 */
    readonly channelMask?: number;
}): number[] {
    const { notes } = args;
    const mask = args.channelMask;
    const startSec = Math.min(args.startSec, args.endSec);
    const endSec = Math.max(args.startSec, args.endSec);
    const lowPitch = Math.min(args.lowPitch, args.highPitch);
    const highPitch = Math.max(args.lowPitch, args.highPitch);
    if (!finite(startSec, endSec, lowPitch, highPitch)) return [];
    /*
     * 只遍历音高区间覆盖到的行（见 `midiNoteIndex` 头注的键范围推导）。
     * 一枚音符可能被注册在两三个键上，因此用 Set 去重后再排序 —— 结果仍按下标升序，
     * 与逐枚扫描的输出完全一致。
     */
    const index = indexFor(notes);
    const from = Math.ceil(lowPitch - 1);
    const to = Math.floor(highPitch + 1);
    const out = new Set<number>();
    for (let row = from; row <= to; row += 1) {
        const list = index.rows.get(row);
        if (!list) continue;
        for (const noteIndex of list) {
            const note = notes[noteIndex]!;
            if (!finite(note.startSec, note.endSec, note.note)) continue;
            // 音符占 [startSec, endSec] × [note, note + 1) —— 与绘制时的整行语义一致。
            if (note.endSec < startSec || note.startSec > endSec) continue;
            if (note.note + 1 <= lowPitch || note.note >= highPitch) continue;
            if (mask != null && (mask & (1 << Math.round(note.channel ?? 0))) === 0) continue;
            out.add(noteIndex);
        }
    }
    return [...out].sort((left, right) => left - right);
}

/**
 * 三模式框选：返回命中的音符下标（升序）。
 *
 * - normal：矩形与音符矩形相交（复用 `hitNotesInContentRect`）；
 * - horizontal：时间区间内的**所有**音符（忽略音高）；
 * - vertical：音高区间内的**所有**音符（忽略时间）。
 */
export function hitNotesInMarquee(args: {
    readonly notes: readonly MidiNoteLike[];
    readonly mode: MarqueeMode;
    readonly startSec: number;
    readonly endSec: number;
    readonly lowPitch: number;
    readonly highPitch: number;
    readonly channelMask?: number;
}): number[] {
    const { notes, mode, channelMask: mask } = args;
    const startSec = Math.min(args.startSec, args.endSec);
    const endSec = Math.max(args.startSec, args.endSec);
    const lowPitch = Math.min(args.lowPitch, args.highPitch);
    const highPitch = Math.max(args.lowPitch, args.highPitch);
    if (!finite(startSec, endSec, lowPitch, highPitch)) return [];
    if (mode === "normal") {
        return hitNotesInContentRect({
            notes,
            startSec,
            endSec,
            lowPitch,
            highPitch,
            channelMask: mask,
        });
    }
    if (mode === "vertical") {
        const index = indexFor(notes);
        const from = Math.ceil(lowPitch - 1);
        const to = Math.floor(highPitch + 1);
        const out = new Set<number>();
        for (let row = from; row <= to; row += 1) {
            const list = index.rows.get(row);
            if (!list) continue;
            for (const noteIndex of list) {
                const note = notes[noteIndex]!;
                if (!finite(note.startSec, note.endSec, note.note)) continue;
                if (note.note + 1 <= lowPitch || note.note >= highPitch) continue;
                if (mask != null && (mask & (1 << Math.round(note.channel ?? 0))) === 0) continue;
                out.add(noteIndex);
            }
        }
        return [...out].sort((left, right) => left - right);
    }
    const index = timeIndexFor(notes);
    // 上界：第一个 startSec > endSec 的位置。
    let low = 0;
    let high = index.order.length;
    while (low < high) {
        const mid = (low + high) >> 1;
        if (notes[index.order[mid]!]!.startSec <= endSec) low = mid + 1;
        else high = mid;
    }
    const out: number[] = [];
    for (let at = 0; at < low; at += 1) {
        // 前缀最大终点都够不到区间左缘 ⇒ 更早的也都不可能相交。
        if (index.prefixMaxEnd[at]! < startSec) continue;
        const noteIndex = index.order[at]!;
        const note = notes[noteIndex]!;
        if (!timeBandIntersects(note.startSec, note.endSec, startSec, endSec)) continue;
        if (mask != null && (mask & (1 << Math.round(note.channel ?? 0))) === 0) continue;
        out.push(noteIndex);
    }
    return out.sort((left, right) => left - right);
}
