/**
 * 新片段的**默认名字**：模板 + "工程里现有的 MIDI 片段数 + 1"。
 *
 * 【为什么是纯函数、为什么单独成文件】名字要能在 node 里验（"第二条叫 MIDI 2"），
 * 而对话框要能在 React 里验；两者共用同一份实现，于是"默认名"只有一个真值。
 * 五个语系各自有一份模板，因此这里不写死任何文字。
 */

/** 时间线上一条片段的**最小**信息（只够判断"它是不是 MIDI"）。 */
export interface NamedClip {
    readonly midiContentKind?: unknown;
    readonly midiNoteCount?: unknown;
}

/**
 * 默认片段名：`midi_default_clip_name` 模板 + "工程里现有的 MIDI 片段数 + 1"。
 */
export function midiDefaultClipName(
    clips: readonly NamedClip[],
    tVars: (key: "midi_default_clip_name", vars: { n: number }) => string,
): string {
    const midiCount = clips.filter(
        (clip) => clip.midiContentKind != null || clip.midiNoteCount != null,
    ).length;
    return tVars("midi_default_clip_name", { n: midiCount + 1 });
}
