/**
 * Clip 内容类型：音频 / 旧音高参考镜像 / MIDI Take。
 *
 * 这个判据以前散落在各个组件里，而且大多数只检查 midiNoteCount，导致
 * MIDI Take（midiTakeNoteCount）在 header 命中、提示、菜单里被当成音频。
 * 统一到这里，内容种类永远优先于旧镜像字段。
 *
 * 【注意 "音高来源" 不在这里】来源是内容上的一个**可选派生**（见
 * `isPitchSourceClip`），不是第三种内容种类 —— 一条 MIDI Take 可以同时是来源。
 */
export type ClipContentKind = "audio" | "pitch_reference" | "midi_take";

export interface ClipContentFields {
    midiContentKind?: "midi_take" | "pitch_reference" | string | null;
    midiNoteCount?: number | null;
    midiTakeNoteCount?: number | null;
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
    if (clip.midiNoteCount != null) return "pitch_reference";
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

/**
 * 这条片段是否**作为音高来源**覆盖原声（I20 的唯一前端判据）。
 *
 * 【为什么旧载荷要特殊处理】旧后端没有 `midi_pitch_source` 字段，而当时的
 * `pitch_reference` 内容种类在历史语义上就是"覆盖原声"。缺字段时退回那条判据，
 * 而不是把整条曲线判成"不该画"。
 */
export function isPitchSourceClip(clip: ClipContentFields | null | undefined): boolean {
    if (!clip) return false;
    /*
     * 【为什么是"非空即来源"】载荷里的这个字段是**规则对象**
     * （`{ channels, flatten, fill_gaps }`），`null` 才是"不是来源"。
     * 旧载荷的布尔也落进这里：`true` 非空 ⇒ 来源，`false` 非空 ⇒ **也是来源** ——
     * 那是唯一会骗人的形状，所以归一化（`normalizeMidiPitchSource`）必须在写进
     * Redux 之前就把 `false` 折成 `null`。见 `helpersTakes` / `helpersTimeline`。
     */
    if (clip.midiPitchSource != null) return true;
    return resolveClipContentKind(clip) === "pitch_reference";
}
