/**
 * Clip 内容类型：音频 / 旧音高参考镜像 / MIDI Take。
 *
 * 这个判据以前散落在各个组件里，而且大多数只检查 midiNoteCount，导致
 * MIDI Take（midiTakeNoteCount）在 header 命中、提示、菜单里被当成音频。
 * 统一到这里，内容种类永远优先于旧镜像字段。
 *
 * 【注意 "音高来源" 不在这里】来源是内容上的一个**可选派生**，不是第三种内容
 * 种类 —— 一条 MIDI Take 可以同时是来源。它由 `resolveMidiPreviewIdentity`
 * 判定（`features/midiEditor/previewIdentity.ts`），本模块**不**回答那个问题：
 * 两处各判一次，就是四个表面各说一套的起点。
 */
export type ClipContentKind = "audio" | "pitch_reference" | "midi_take";

export interface ClipContentFields {
    midiContentKind?: "midi_take" | "pitch_reference" | string | null;
    midiNoteCount?: number | null;
    midiTakeNoteCount?: number | null;
    /**
     * 音符数组本身也作为兜底判据：lite / 旧载荷有时只有数组、没有计数。
     * 只看计数会让这类 MIDI 块被当成音频（lane / 交叉淡化 / 命中全错）。
     */
    midiNoteData?: readonly unknown[] | null;
    midiTakeNoteData?: readonly unknown[] | null;
    /** 音高来源的**派生规则**（与内容种类正交）。`null` / 缺省 = 不是来源。 */
    midiPitchSource?: unknown;
}

export function resolveClipContentKind(
    clip: ClipContentFields | null | undefined,
): ClipContentKind {
    if (!clip) return "audio";
    if (clip.midiContentKind === "pitch_reference") return "pitch_reference";
    if (clip.midiContentKind === "midi_take") return "midi_take";
    // 旧载荷没有 role：有 midi_take 音符计数即新 MIDI Take；否则旧
    // midi_note_data 镜像按历史语义就是音高参考。
    if (clip.midiTakeNoteCount != null) return "midi_take";
    if ((clip.midiTakeNoteData?.length ?? 0) > 0) return "midi_take";
    if (clip.midiNoteCount != null) return "pitch_reference";
    if ((clip.midiNoteData?.length ?? 0) > 0) return "pitch_reference";
    return "audio";
}

export function isMidiContentClip(clip: ClipContentFields | null | undefined): boolean {
    return resolveClipContentKind(clip) !== "audio";
}

export function isPitchReferenceClip(clip: ClipContentFields | null | undefined): boolean {
    return resolveClipContentKind(clip) === "pitch_reference";
}

export function isMidiTakeClip(clip: ClipContentFields | null | undefined): boolean {
    return resolveClipContentKind(clip) === "midi_take";
}
