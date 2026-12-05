/**
 * 写入夹取：一枚音符**允许落在哪里**（源域秒）。
 *
 * # 边界从哪儿来
 *
 * 不在这里算。这里的两个函数只接受**已经算好的** `MidiItemBounds`，而那个数的
 * 作者是 `features/midiEditor/takeExtent.resolveTakeExtent` —— 与画布的时间域
 * 同一个函数、同一个调用点（`useMidiEditorModel` 里过一次）。
 *
 * 【为什么边界不能来自片段窗口】窗口回答的是"这条片段**取用**了 take 的哪一段"。
 * 拿它当可编辑范围，等于说"这一圈没播到的内容你不能碰" —— 而画布上那些音符
 * 明明是可拖、可改的 take 内容。Slip 一格、Loop 一圈，编辑域就跟着换一段，
 * 用户在同一份 take 上会撞到一堵看不见的墙（拖到 6 s 就弹回 6 s）。take 的
 * 内容由 take 自己决定，窗口只决定"播哪一段"。
 *
 * 两件事只在这里回答：
 * 1. 新建音符夹到哪里；
 * 2. 整组粘贴 / 移动之后哪些越界部分被丢弃。
 *
 * 【"这一圈会不会播"不在这里】那是 `playedWindow.isOutsidePlayedWindow` 的唯一
 * 职责 —— 它是一个**事实读数**（悬停时告诉用户"这枚音符这一圈不发声"），不是
 * 一道编辑边界。
 */

import type { MidiNote } from "../../../features/midiEditor/types";

/** 浮点容差：1ms 以下视为同一点（与内核取整口径一致）。 */
export const MIDI_BOUNDS_EPS_SEC = 1e-6;

/** 源域的一段区间：`[startSec, endSec)`。 */
export interface MidiItemBounds {
    readonly startSec: number;
    readonly endSec: number;
}

function normalizeBounds(bounds: MidiItemBounds): MidiItemBounds {
    const start = Number.isFinite(bounds.startSec) ? bounds.startSec : 0;
    const end = Number.isFinite(bounds.endSec) ? bounds.endSec : start;
    return { startSec: start, endSec: Math.max(start, end) };
}

/*
 * 【这里曾经有 `isBeyondItem`】它按**存储窗口** `[ss, se]` 回答"越界了吗"。
 * 而 Loop 片段的存储窗口包含"第 2 圈之后"的位置 —— 那里的音符其实**不会播放**。
 * 于是同一枚音符在时间轴上是"正常播放"、在卷帘里是"越界样式"。
 *
 * 现在"会不会播"只有一个判据：`features/midiEditor/playedWindow.isOutsidePlayedWindow`
 * —— 它只出现在悬停读数里（一句事实），不决定任何东西能不能编辑。
 */

/**
 * 把一枚**新建**音符夹进编辑域。
 *
 * @returns 夹取后的音符；起点已经在编辑域之外（或夹完长度为 0）时返回 `null`。
 */
export function clampNoteToBounds(
    note: MidiNote,
    bounds: MidiItemBounds,
    minLengthSec: number,
): MidiNote | null {
    const range = normalizeBounds(bounds);
    if (!(range.endSec > range.startSec)) return null;
    if (note.startSec < range.startSec - MIDI_BOUNDS_EPS_SEC) return null;
    if (note.startSec >= range.endSec - MIDI_BOUNDS_EPS_SEC) return null;
    const min = Math.max(1e-6, minLengthSec);
    const startSec = Math.max(
        range.startSec,
        Math.min(note.startSec, range.endSec - Math.min(min, range.endSec - range.startSec)),
    );
    const room = Math.max(0, range.endSec - startSec);
    const end = Math.max(startSec + Math.min(min, room), Math.min(note.endSec, range.endSec));
    if (!(end > startSec + 1e-9)) return null;
    return { ...note, startSec, endSec: end };
}

/**
 * 把一枚**已有**音符钉进编辑域：夹取，但**永不丢弃**。
 *
 * 【为什么与 `clampNoteToBounds` 是两条规则】两个函数回答两个不同的问题：
 *
 * - 插入（画 / 粘贴 / 导入）问"这些**新**音符里有哪些放得下" —— 起点在编辑域之前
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
    const range = normalizeBounds(bounds);
    if (!(range.endSec > range.startSec)) return note;
    const min = Math.max(1e-6, Math.min(minLengthSec, range.endSec - range.startSec));
    const latestStart = range.endSec - min;
    const startSec = Math.max(range.startSec, Math.min(note.startSec, latestStart));
    const endSec = Math.min(range.endSec, Math.max(note.endSec, startSec + min));
    if (startSec === note.startSec && endSec === note.endSec) return note;
    return { ...note, startSec, endSec };
}

/**
 * 只钉**本次写入触及**的那几枚（I21 的"夹取只作用于本次写入"）。
 *
 * 【为什么必须按下标而不是整表】导入的素材、宿主里已有的越界音符都是用户的素材。
 * 整表钉取会在"粘贴一枚音符"时把别的越界音符悄悄挪进编辑域 —— 一次与用户意图无关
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
