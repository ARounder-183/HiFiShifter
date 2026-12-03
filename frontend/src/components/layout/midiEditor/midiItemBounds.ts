/**
 * 片段边界（**源域**的唯一一条线，见 I15）。
 *
 * 边界来自 `MidiItemWindow`：`startSec` / `endSec` 都是 take 源域秒。
 * 工程域的 `clip.lengthSec` 不能直接与 `note.startSec` 比较 —— 那正是旧实现
 * 在 rate / trim / reverse / loop 片段上全部错位的根因。
 *
 * 三件事只在这里回答：
 * 1. 一枚音符是否越界（只回答事实，不删除、不改写）；
 * 2. 新建音符夹到哪里；
 * 3. 整组粘贴 / 移动之后哪些越界部分被丢弃。
 */

import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiItemWindow } from "../../../features/midiEditor/itemWindow";

/** 浮点容差：1ms 以下视为同一点（与内核取整口径一致）。 */
export const MIDI_BOUNDS_EPS_SEC = 1e-6;

/** 片段在源域的边界。 */
export interface MidiItemBounds {
    readonly startSec: number;
    readonly endSec: number;
}

/** 一枚音符在片段边界上处于什么状态。 */
export interface MidiBeyondItem {
    /** 起点在片段之前。 */
    readonly start: boolean;
    /** 终点在片段之后。 */
    readonly end: boolean;
}

/**
 * 片段窗口 → 源域边界（**唯一**的转换点）。
 *
 * 【为什么要有它】窗口还带工程域起点、播放速率、Loop 等信息，边界只需要两条
 * 源域秒。让每个消费者自己写 `{ startSec: w.sourceStartSec, ... }` 就等于让它们
 * 各自决定"边界读哪个字段" —— 那正是旧实现分叉的形态。
 */
export function itemBoundsOf(window: MidiItemWindow): MidiItemBounds {
    return { startSec: window.sourceStartSec, endSec: window.sourceEndSec };
}

function normalizeBounds(bounds: MidiItemBounds): MidiItemBounds {
    const start = Number.isFinite(bounds.startSec) ? bounds.startSec : 0;
    const end = Number.isFinite(bounds.endSec) ? bounds.endSec : start;
    return { startSec: start, endSec: Math.max(start, end) };
}

/**
 * 这枚音符是否越界（只回答事实，不改数据）。
 *
 * 【为什么越界不删除】导入的 SMF / 宿主里已有的越界音符是用户的素材；静默删掉
 * 比显示错位置糟糕得多。
 */
export function isBeyondItem(
    note: MidiNote,
    bounds: MidiItemBounds,
    eps: number = MIDI_BOUNDS_EPS_SEC,
): MidiBeyondItem {
    const window = normalizeBounds(bounds);
    return {
        start: note.startSec < window.startSec - eps,
        end: note.endSec > window.endSec + eps,
    };
}

/**
 * 把一枚**新建**音符夹进片段。
 *
 * @returns 夹取后的音符；起点已经在片段之外（或夹完长度为 0）时返回 `null`。
 */
export function clampNoteToBounds(
    note: MidiNote,
    bounds: MidiItemBounds,
    minLengthSec: number,
): MidiNote | null {
    const window = normalizeBounds(bounds);
    if (!(window.endSec > window.startSec)) return null;
    if (note.startSec < window.startSec - MIDI_BOUNDS_EPS_SEC) return null;
    if (note.startSec >= window.endSec - MIDI_BOUNDS_EPS_SEC) return null;
    const min = Math.max(1e-6, minLengthSec);
    const startSec = Math.max(
        window.startSec,
        Math.min(note.startSec, window.endSec - Math.min(min, window.endSec - window.startSec)),
    );
    const room = Math.max(0, window.endSec - startSec);
    const end = Math.max(startSec + Math.min(min, room), Math.min(note.endSec, window.endSec));
    if (!(end > startSec + 1e-9)) return null;
    return { ...note, startSec, endSec: end };
}

/**
 * 把一枚**已有**音符钉进片段：夹取，但**永不丢弃**。
 *
 * 【为什么与 `clampNoteToBounds` 是两条规则】两个函数回答两个不同的问题：
 *
 * - 插入（画 / 粘贴 / 导入）问"这些**新**音符里有哪些放得下" —— 起点在片段之前
 *   就没有位置，丢弃是诚实的；
 * - 变换（微移 / 伸缩 / 量化 / 连奏…）问"这枚**已经在表里**的音符最多能走到哪里" ——
 *   丢弃等于"拖动把音符删了"，而用户按的是方向键。
 *
 * 旧实现只有前者，于是变换路径**根本没有夹取**：连按 ← 可以把音符推到 0 秒，
 * 它不可听、不可导出，在画布上只是"更靠左"（F-07）。
 */
export function pinNoteToBounds(
    note: MidiNote,
    bounds: MidiItemBounds,
    minLengthSec: number,
): MidiNote {
    const window = normalizeBounds(bounds);
    if (!(window.endSec > window.startSec)) return note;
    const min = Math.max(1e-6, Math.min(minLengthSec, window.endSec - window.startSec));
    const latestStart = window.endSec - min;
    const startSec = Math.max(window.startSec, Math.min(note.startSec, latestStart));
    const endSec = Math.min(window.endSec, Math.max(note.endSec, startSec + min));
    if (startSec === note.startSec && endSec === note.endSec) return note;
    return { ...note, startSec, endSec };
}

/**
 * 只钉**本次写入触及**的那几枚（I21 的"夹取只作用于本次写入"）。
 *
 * 【为什么必须按下标而不是整表】导入的素材、宿主里已有的越界音符都是用户的素材。
 * 整表钉取会在"粘贴一枚音符"时把别的越界音符悄悄挪进片段 —— 一次与用户意图无关
 * 的改写。未触及的音符原样保留，连比较都不做。
 *
 * @returns 没有一枚被改动时返回**同一个数组引用**（调用方据此判断要不要提示）。
 */
export function pinNotesAt(
    notes: readonly MidiNote[],
    indices: readonly number[],
    bounds: MidiItemBounds,
    minLengthSec: number,
): readonly MidiNote[] {
    let out: MidiNote[] | null = null;
    for (const index of indices) {
        const note = notes[index];
        if (!note) continue;
        const pinned = pinNoteToBounds(note, bounds, minLengthSec);
        if (pinned === note) continue;
        if (out === null) out = [...notes];
        out[index] = pinned;
    }
    return out ?? notes;
}

/** 夹取整组音符（粘贴 / 复制移动 / 变换之后）。 */
export function clampNotesToBounds(
    notes: readonly MidiNote[],
    bounds: MidiItemBounds,
    minLengthSec: number,
): MidiNote[] {
    const out: MidiNote[] = [];
    for (const note of notes) {
        const clamped = clampNoteToBounds(note, bounds, minLengthSec);
        if (clamped) out.push(clamped);
    }
    return out;
}

/** 两组音符是否因为夹取而不同（用来决定要不要给"已截断"提示）。 */
export function boundsChanged(before: readonly MidiNote[], after: readonly MidiNote[]): boolean {
    if (before.length !== after.length) return true;
    for (let index = 0; index < before.length; index += 1) {
        const a = before[index]!;
        const b = after[index]!;
        if (Math.abs(a.startSec - b.startSec) > MIDI_BOUNDS_EPS_SEC) return true;
        if (Math.abs(a.endSec - b.endSec) > MIDI_BOUNDS_EPS_SEC) return true;
    }
    return false;
}
