/**
 * 单击创建 与 双击删除 的**唯一仲裁者**。
 *
 * # 为什么需要一层仲裁
 *
 * 两条手势落在同一块画布上：
 * - 空白单击 = 创建一枚音符（REAPER 出厂默认）；
 * - 音符双击 = 删除。
 *
 * 一次双击必然先产生两次单击。若不做仲裁，用户双击空白会依次得到：
 * 第 1 击创建 → 第 2 击再创建一枚重叠的 → dblclick 又把落点上的那枚删掉。
 * 用户看到的是"音符闪一下就没了"，日志里是一次 3 枚音符的来回。
 *
 * 因此创建方在插入前问一次"这一格是不是刚刚建过"，删除方在删之前问一次
 * "这一枚是不是刚刚单击出来的"。两条判据都在这里，且都用**落点 + 时刻**
 * 而不是 handle —— 重复的那一枚连"值键 + 出现序号"都相同，handle 分不清是哪一发。
 */

import type { MidiNote } from "../../../features/midiEditor/types";

/** "这一枚是刚才单击出来的"的判定窗口（与系统双击间隔同量级）。 */
export const MIDI_CLICK_CREATE_WINDOW_MS = 500;

/** 起点相差小于 1ms 视为同一格（浮点尾巴不该被当成两枚音符）。 */
export const MIDI_CLICK_CREATE_EPS_SEC = 0.001;

/** 一次单击创建留下的落点。 */
export interface MidiClickCreated {
    readonly pitch: number;
    readonly startSec: number;
    readonly at: number;
}

/** 落点比较：音高取整后相等 + 起点在 1ms 内。 */
function sameAnchor(
    a: { readonly pitch: number; readonly startSec: number },
    b: { readonly pitch: number; readonly startSec: number },
): boolean {
    if (Math.round(a.pitch) !== Math.round(b.pitch)) return false;
    return Math.abs(a.startSec - b.startSec) <= MIDI_CLICK_CREATE_EPS_SEC;
}

/**
 * 这一枚是不是"刚刚由上一次单击创建出来的"。
 *
 * @param note 待判定的音符（双击命中的那一枚）。
 * @param last 上一次单击创建的记录（没有则 null）。
 * @param nowMs 当前时刻。
 */
export function isJustCreatedNote(
    note: MidiNote,
    last: MidiClickCreated | null,
    nowMs: number,
): boolean {
    if (!last) return false;
    if (nowMs - last.at > MIDI_CLICK_CREATE_WINDOW_MS) return false;
    return sameAnchor({ pitch: note.note, startSec: note.startSec }, last);
}

/**
 * 在手势开始前的音符表里找"上一次单击创建出来的那一枚"；没有则返回 -1。
 *
 * 【为什么还要比对 candidate】记录可能过期（用户先画了一枚，隔一会儿又去同一格
 * 单击）。只有"这一击打算建的落点"与记录一致时，才把现有音符认作重复。
 *
 * @param notes 手势开始前的音符表。
 * @param candidate 这一击打算创建的音符。
 * @param last 上一次单击创建的记录。
 * @param nowMs 当前时刻。
 */
export function findJustCreatedIndex(
    notes: readonly MidiNote[],
    candidate: MidiNote,
    last: MidiClickCreated | null,
    nowMs: number,
): number {
    if (!last) return -1;
    if (nowMs - last.at > MIDI_CLICK_CREATE_WINDOW_MS) return -1;
    if (!sameAnchor({ pitch: candidate.note, startSec: candidate.startSec }, last)) return -1;
    for (let index = 0; index < notes.length; index += 1) {
        const note = notes[index]!;
        if (!sameAnchor({ pitch: note.note, startSec: note.startSec }, last)) continue;
        return index;
    }
    return -1;
}
