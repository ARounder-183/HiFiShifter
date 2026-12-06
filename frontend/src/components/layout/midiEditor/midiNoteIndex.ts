/**
 * 按**音高行**建立的音符索引 —— 命中测试从 O(全部音符) 降到 O(行内)。
 *
 * # 为什么需要
 *
 * 旧实现每次悬停都从最后一枚音符倒着扫一遍整张表。1000 枚音符 × 120Hz 悬停 ≈
 * 每秒 12 万次比较；导入的 1 万音符 take 更糟。而悬停只可能命中**指针所在的那一行**
 * （最多两行：正好压在行边界时上下各一行）。
 *
 * # 为什么一行最多注册三个键
 *
 * 命中的纵向判据是"指针落在音符所在行的 y 窗口内"（整行高、无死区）。一个音高为
 * `p` 的音符，其窗口在连续音高坐标里是 `[p-1, p]`；第 `k` 行的窗口是 `[k-1, k]`。
 * 两者相交 ⇔ `k ∈ [p-1, p+1]`。所以把音符注册到 `ceil(p-1) … floor(p+1)` 这些整数键上，
 * 查询时用 `ceil(q) … floor(q+1)`（`q` = 指针处的连续音高）就**精确**覆盖了所有可能命中，
 * 既不会漏也不会多。
 *
 * # 为什么用 WeakMap 缓存
 *
 * 草稿表每帧重建，同一帧里悬停、光标、右键菜单会各查一次。缓存按**数组身份**，
 * 同一帧只建一次索引（O(n) 一次），比每次查询都重建便宜得多，也不会泄漏。
 */

import {
    noteRect,
    pitchAtY,
    rowTopAtPitch,
    type MidiNoteLike,
    type MidiViewport,
} from "./midiViewport";
import type { MidiNoteHit } from "./midiHitTest";

export interface MidiNoteIndex {
    readonly notes: readonly MidiNoteLike[];
    /** 整数音高行 → 音符下标（升序）。 */
    readonly rows: ReadonlyMap<number, readonly number[]>;
}

function finite(...values: readonly number[]): boolean {
    for (const value of values) if (!Number.isFinite(value)) return false;
    return true;
}

/** 建索引（一次 O(n)）。 */
export function indexNotes(notes: readonly MidiNoteLike[]): MidiNoteIndex {
    const rows = new Map<number, number[]>();
    for (let index = 0; index < notes.length; index += 1) {
        const note = notes[index]!;
        if (!finite(note.startSec, note.endSec, note.note)) continue;
        // 见模块头：k ∈ [p-1, p+1]。
        const from = Math.ceil(note.note - 1);
        const to = Math.floor(note.note + 1);
        for (let row = from; row <= to; row += 1) {
            const list = rows.get(row);
            if (list) list.push(index);
            else rows.set(row, [index]);
        }
    }
    return { notes, rows };
}

const CACHE = new WeakMap<readonly MidiNoteLike[], MidiNoteIndex>();

/** 同一份音符表只建一次索引（按数组身份缓存）。 */
export function indexFor(notes: readonly MidiNoteLike[]): MidiNoteIndex {
    const cached = CACHE.get(notes);
    if (cached) return cached;
    const built = indexNotes(notes);
    CACHE.set(notes, built);
    return built;
}

/**
 * 命中一个音符（与线性 `hitNote` **逐项等价**）。
 *
 * 仍然返回**下标最大**的那一枚（后画的在上），边缘带规则完全不变 ——
 * 索引只改变"看哪些音符"，不改变"怎么判定"。
 */
export function hitIndexed(
    index: MidiNoteIndex,
    v: MidiViewport,
    xPx: number,
    yPx: number,
    edgeBandPx: number,
): MidiNoteHit | null {
    if (!finite(xPx, yPx)) return null;
    const band = Math.max(0, Number.isFinite(edgeBandPx) ? edgeBandPx : 0);
    const q = pitchAtY(v, yPx);
    if (!Number.isFinite(q)) return null;
    const from = Math.ceil(q);
    const to = Math.floor(q + 1);

    let best: MidiNoteHit | null = null;
    for (let row = from; row <= to; row += 1) {
        const list = index.rows.get(row);
        if (!list) continue;
        // 行内升序 ⇒ 倒着走；一旦遇到不超过当前最好结果的下标就可以停。
        for (let at = list.length - 1; at >= 0; at -= 1) {
            const noteIndex = list[at]!;
            if (best && noteIndex <= best.index) break;
            const note = index.notes[noteIndex]!;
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
            best = { index: noteIndex, edge };
            break;
        }
    }
    return best;
}

/** 按起点排序的时间索引（水平框选用）。 */
export interface MidiTimeIndex {
    readonly notes: readonly MidiNoteLike[];
    /** 按 startSec 升序的下标。 */
    readonly order: readonly number[];
    /** `order[0..i]` 里的最大 endSec。 */
    readonly prefixMaxEnd: readonly number[];
}

const TIME_CACHE = new WeakMap<readonly MidiNoteLike[], MidiTimeIndex>();

export function timeIndexFor(notes: readonly MidiNoteLike[]): MidiTimeIndex {
    const cached = TIME_CACHE.get(notes);
    if (cached) return cached;
    const order = notes
        .map((_note, index) => index)
        .filter((index) => {
            const note = notes[index]!;
            return finite(note.startSec, note.endSec);
        })
        .sort((a, b) => notes[a]!.startSec - notes[b]!.startSec);
    const prefixMaxEnd: number[] = [];
    let maxEnd = Number.NEGATIVE_INFINITY;
    for (const index of order) {
        maxEnd = Math.max(maxEnd, notes[index]!.endSec);
        prefixMaxEnd.push(maxEnd);
    }
    const built = { notes, order, prefixMaxEnd };
    TIME_CACHE.set(notes, built);
    return built;
}
