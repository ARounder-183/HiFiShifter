/**
 * 「这条参考驱动谁」的**唯一判据**。
 *
 * # 它回答三个数，不算一条线
 *
 * 横幅要写"当前：最高音 · 通道 1、3 · 12/40 枚参与"。三个数里只有第一个需要
 * 派生规则（`flatten`），后两个是**筛选**：哪些音符在掩码里、一共多少枚。
 *
 * 【为什么这不违反"派生函数只有一份"】派生（`MidiTakeData::flatten_with`）回答
 * 的是"压平之后音高线长什么样"，它只在核心里算一次（I705）。这里回答的是
 * "有几枚音符在喂这条规则" —— 一个 `filter` 就能给出，而它的答案与压平结果
 * 之间没有可漂移的中间量。真正会漂移的是"再写一遍 flatten"，这里没有写。
 *
 * # 为什么参与数不算静音
 *
 * 静音音符仍然在事件表里（mute 是 flags，不是删除），但内核的派生**跳过**它们 ——
 * 一个被静音的音符不该驱动人声的音高。横幅必须说同一件事，否则用户看到
 * "12/40 参与"却听不到那 12 枚里的某几枚。
 */
import type { MidiNote } from "../../../features/midiEditor/types";
import {
    clampPitchSourceMask,
    normalizePitchSourceState,
    pitchSourceChannels,
    type MidiPitchSourceOptions,
} from "../../../features/midiEditor/pitchSource";

/** 一条 take 的参考状态（横幅与菜单读同一份）。 */
export interface MidiReferenceScope {
    /** 这条 take 现在是不是音高参考。 */
    readonly enabled: boolean;
    readonly options: MidiPitchSourceOptions;
    /** 参与派生的音符数（通道在掩码里、且未静音）。 */
    readonly participating: number;
    /** 这条 take 的音符总数。 */
    readonly total: number;
    /** 派生出来的音高段数（**快照给出**，前端不自己压平）。 */
    readonly segments: number;
    /** 掩码里打开的通道（升序）。 */
    readonly channels: readonly number[];
}

/**
 * 参与派生的音符数（通道在掩码里、且未静音）。
 *
 * 【为什么单独导出】横幅与"一次性读数"（写入之后那句"已作为音高参考 · N 枚音符"）
 * 必须给出**同一个数**。各算一遍就会出现"横幅说 12、读数说 15"——而两个数都没有
 * 错，只是它们回答的问题被悄悄换了。
 */
export function countParticipatingNotes(
    options: MidiPitchSourceOptions,
    notes: readonly MidiNote[],
): number {
    const mask = clampPitchSourceMask(options.channels);
    let participating = 0;
    for (const note of notes) {
        if (note.muted) continue;
        if ((mask & (1 << (note.channel & 15))) === 0) continue;
        participating += 1;
    }
    return participating;
}

/**
 * 由快照里的参考状态与当前音符算出横幅要的四个数。
 *
 * @param state 快照里的 `pitchSource`（任意形状，`normalizePitchSourceState` 认）。
 * @param notes 这条 take 的音符。
 * @param segments 派生段数（快照的 `pitchSourceNotes.length`）。
 */
export function resolveMidiReferenceScope(
    state: unknown,
    notes: readonly MidiNote[],
    segments: number,
): MidiReferenceScope {
    const normalized = normalizePitchSourceState(state);
    return {
        enabled: normalized.enabled,
        options: normalized.options,
        participating: countParticipatingNotes(normalized.options, notes),
        total: notes.length,
        segments,
        channels: pitchSourceChannels(normalized.options),
    };
}
