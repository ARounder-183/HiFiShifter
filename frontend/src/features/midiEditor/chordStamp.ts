/**
 * **和弦印章**（F-03 的「一次画三度叠置」那一半）。
 *
 * # 它做什么
 *
 * 对**选中的每一枚**音符，按预设的音程集合在上方叠出和弦音：选中 C4、按「大三和弦」，
 * 得到 C4 + E4 + G4（原音符保留，只**插入**新增的那几个音）。
 *
 * # 为什么以「选中音符」为根，而不是弹一个根音选择器
 *
 * 用户已经在卷帘上指明了要叠哪几个音（选中的那些）。再让他去对话框里挑一个根音，
 * 等于问「你刚选的那些是什么」—— 而那个答案他已经用手答过了。
 *
 * # 为什么超界的音被**丢掉**而不是折叠八度
 *
 * 折叠会把「C4 上的大三和弦」变成「C4 + E4 + C3」—— 用户听到的是与预期完全不同的
 * 和声。丢掉则是「这个和弦在这个音高上放不下」，而那是事实。
 *
 * # 为什么保留 velocity / channel / muted
 *
 * 和弦音属于**同一句话**：力度、通道、静音状态都是这句话的属性。让它们各自回到
 * 默认值，用户得到的是一堆需要逐个重设的音符。
 */
import type { MessageKey } from "../../i18n/messages";
import type { MidiNote } from "./types";

/** 预设 id（对话框与测试共用的**唯一**枚举）。 */
export type ChordPresetId =
    "major" | "minor" | "power" | "sus4" | "dim" | "aug" | "maj7" | "min7" | "dom7" | "octave";

export interface ChordPreset {
    readonly id: ChordPresetId;
    /** 相对根音的半音数（不含 0 —— 根音由原音符承担）。 */
    readonly intervals: readonly number[];
}

/** 全部预设（顺序即菜单顺序：常用在前）。 */
export const CHORD_PRESETS: readonly ChordPreset[] = [
    { id: "major", intervals: [4, 7] },
    { id: "minor", intervals: [3, 7] },
    { id: "power", intervals: [7] },
    { id: "sus4", intervals: [5, 7] },
    { id: "dim", intervals: [3, 6] },
    { id: "aug", intervals: [4, 8] },
    { id: "maj7", intervals: [4, 7, 11] },
    { id: "min7", intervals: [3, 7, 10] },
    { id: "dom7", intervals: [4, 7, 10] },
    { id: "octave", intervals: [12] },
];

/**
 * 预设的显示名键。
 *
 * 【为什么是一张表】对话框、菜单、快捷键参考都要给这十个预设起名字。抄三遍三元式，
 * 翻译时一定有一处漏改。
 */
export function chordPresetLabelKey(id: ChordPresetId): MessageKey {
    switch (id) {
        case "minor":
            return "midi_chord_minor";
        case "power":
            return "midi_chord_power";
        case "sus4":
            return "midi_chord_sus4";
        case "dim":
            return "midi_chord_dim";
        case "aug":
            return "midi_chord_aug";
        case "maj7":
            return "midi_chord_maj7";
        case "min7":
            return "midi_chord_min7";
        case "dom7":
            return "midi_chord_dom7";
        case "octave":
            return "midi_chord_octave";
        default:
            return "midi_chord_major";
    }
}

/** 预设 id → 音程集合（找不到时退回大三和弦）。 */
export function chordIntervals(id: ChordPresetId): readonly number[] {
    return CHORD_PRESETS.find((preset) => preset.id === id)?.intervals ?? [4, 7];
}

/**
 * 为选中的音符叠出和弦音。
 *
 * @returns **新增**的音符（原音符不在里面）。空数组 = 全都放不下 / 没有选中。
 */
export function buildChordNotes(args: {
    readonly notes: readonly MidiNote[];
    readonly preset: ChordPresetId;
}): readonly MidiNote[] {
    const intervals = chordIntervals(args.preset);
    const out: MidiNote[] = [];
    for (const note of args.notes) {
        const root = Math.round(note.note);
        for (const interval of intervals) {
            const pitch = root + interval;
            // 超出 MIDI 值域的音**丢掉**（见模块头注：折叠八度会改变和声）。
            if (pitch < 0 || pitch > 127) continue;
            out.push({ ...note, note: pitch });
        }
    }
    return out;
}
