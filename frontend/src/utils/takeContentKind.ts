/**
 * Take 内容种类：唯一判据。
 *
 * # 为什么必须与 `clipContentKind` 分开
 *
 * `resolveClipContentKind(clip)` 回答的是「**这条 Clip 的 active-take 投影**是什么」。
 * 它被自动交叉淡化、分割过渡、header 身份这些"确实只关心当前活跃内容"的地方使用，
 * 那个语义是对的。
 *
 * 但「这个 Clip **里有没有** MIDI」是另一个问题。当一条 Clip 同时含音频 Take 与
 * MIDI Take、而 active 是音频时，扁平判据会回答 audio —— 于是源菜单不列出它、双击
 * 打不开、右键没有"编辑 MIDI"、编辑器即使被显式绑定到 MIDI Take 也不读快照。
 *
 * 所以两个问题必须有两个名字：
 *
 * | 问题 | 判据 |
 * |---|---|
 * | 这条 Clip 的**活跃投影**是什么 | `resolveClipContentKind(clip)` |
 * | 这条 Clip **里有没有** MIDI Take | `clipHasMidiTake(clip)` |
 * | 这**一条 Take** 是什么 | `resolveTakeContentKind(take)` |
 *
 * 禁止再用第一个回答第二个。
 */
import type { ClipInfo, ClipTakeInfo } from "../features/session/sessionTypes";

export type TakeContentKind = "audio" | "pitch_reference" | "midi_take";

/** 判定一条 Take 内容种类所需的字段（`ClipTakeInfo` 是其超集）。 */
export interface TakeContentFields {
    midiContentKind?: "midi_take" | "pitch_reference" | string | null;
    midiTakeNoteCount?: number | null;
    midiTakeNoteData?: readonly unknown[] | null;
    /**
     * 内容长度也作为判据：一条**空** MIDI Take（还没画音符）仍然是 MIDI Take。
     * 缺了它，空 MIDI item 会退化成音频 lane —— 用户看到一条"没有波形的音频"。
     */
    midiTakeLengthSec?: number | null;
    midiNoteCount?: number | null;
    midiNoteData?: readonly unknown[] | null;
}

/** 判定"这个 Clip 里有没有 MIDI"所需的字段。 */
export interface ClipTakeContentFields extends TakeContentFields {
    takes?: readonly TakeContentFields[] | null;
}

/**
 * 一条 Take 的内容种类。
 *
 * 顺序即优先级：显式角色 > 新 MIDI Take 的音符/长度 > 旧音高参考镜像 > 音频。
 */
export function resolveTakeContentKind(
    take: TakeContentFields | null | undefined,
): TakeContentKind {
    if (!take) return "audio";
    if (take.midiContentKind === "pitch_reference") return "pitch_reference";
    if (take.midiContentKind === "midi_take") return "midi_take";
    // 旧载荷没有 role：有 midi_take 音符计数即新 MIDI Take；否则旧
    // midi_note_data 镜像按历史语义就是音高参考。
    if (take.midiTakeNoteCount != null) return "midi_take";
    if ((take.midiTakeNoteData?.length ?? 0) > 0) return "midi_take";
    if ((Number(take.midiTakeLengthSec) || 0) > 1e-9) return "midi_take";
    if (take.midiNoteCount != null) return "pitch_reference";
    if ((take.midiNoteData?.length ?? 0) > 0) return "pitch_reference";
    return "audio";
}

/** 这条 Take 是不是音频（没有音符内容）。 */
export function isAudioTake(take: TakeContentFields | null | undefined): boolean {
    return resolveTakeContentKind(take) === "audio";
}

/** 这条 Take 有没有 MIDI 内容（MIDI Take 或音高参考）。 */
export function isMidiTake(take: TakeContentFields | null | undefined): boolean {
    return resolveTakeContentKind(take) !== "audio";
}

/**
 * 一条 Take 的**音符数组**（按内容种类取对应字段）。
 *
 * 音高参考读旧镜像 `midiNoteData`，MIDI Take 读 `midiTakeNoteData`。两者混读会让
 * 一条"既是 MIDI Take 又带旧镜像"的 Take 画出两份不同版本的内容。
 */
export function takeMidiNotes(take: TakeContentFields | null | undefined): readonly unknown[] {
    if (!take) return [];
    return resolveTakeContentKind(take) === "pitch_reference"
        ? (take.midiNoteData ?? [])
        : (take.midiTakeNoteData ?? []);
}

/**
 * 这个 Clip **里有没有** MIDI Take。
 *
 * 取「任一 Take 是 MIDI」与「扁平投影是 MIDI」的并集：前者覆盖混合 Take，后者覆盖
 * 还没展开 `takes` 的旧载荷。两条都不成立才是纯音频。
 */
export function clipHasMidiTake(clip: ClipTakeContentFields | null | undefined): boolean {
    if (!clip) return false;
    const takes = clip.takes;
    if (Array.isArray(takes) && takes.some((take) => isMidiTake(take))) return true;
    return resolveTakeContentKind(clip) !== "audio";
}

/**
 * 列出这个 Clip 里的全部 MIDI Take（时间轴顺序 = `takes` 顺序）。
 *
 * 供源菜单、右键「编辑 MIDI Take ▸」、鬼影与导出使用。纯音频 Clip 返回空数组。
 */
export function listMidiTakes(clip: ClipInfo | null | undefined): ClipTakeInfo[] {
    if (!clip) return [];
    const takes = clip.takes ?? [];
    const midi = takes.filter((take) => isMidiTake(take));
    if (midi.length > 0) return midi;
    // 旧载荷：没有 takes 数组但扁平投影是 MIDI —— 交给调用方用 activeTakeId 兜底。
    return [];
}

/** 这个 Clip 的**活跃** MIDI Take（active 是 MIDI 就是它，否则第一条 MIDI Take）。 */
export function resolveActiveMidiTake(clip: ClipInfo | null | undefined): ClipTakeInfo | null {
    if (!clip) return null;
    const takes = clip.takes ?? [];
    const active = takes.find((take) => take.id === clip.activeTakeId);
    if (active && isMidiTake(active)) return active;
    return takes.find((take) => isMidiTake(take)) ?? null;
}
