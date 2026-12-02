/**
 * 音符悬停读数的两行文案（纯函数）。
 *
 * 第一行回答"这是什么音"：音名 + 力度 + 通道；
 * 第二行回答"它在哪、有多长"：项目时间格式的起点 + 时长。
 *
 * 【为什么单独成文件】这两行同时被卷帘的悬停路径与将来的检查器复用；写在
 * 模型里会让"读数的格式"和"手势的状态机"再次缠在一起。这里只依赖格式化函数
 * 与 i18n，不碰 DOM、不碰 React。
 */
import type { MessageKey } from "../../../i18n/messages";
import { midiToLabel } from "../pianoRoll/utils";
import type { MidiNote } from "../../../features/midiEditor/types";

/** 读数文案的两行。 */
export interface MidiNoteHoverLines {
    readonly line1: string;
    readonly line2: string;
}

export interface MidiNoteHoverArgs {
    readonly note: MidiNote;
    /** 绝对位置（项目当前主时间单位，与标尺 / 光标读数同一个函数）。 */
    readonly formatPosition: (sec: number) => string;
    /** 相对时长（零基点，与淡化长度浮标同一个函数）。 */
    readonly formatDuration: (sec: number) => string;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    /** 音符是否落在片段内容长度之外（越界是正常状态，见方案 §5.5）。 */
    readonly beyondClip: boolean;
}

/** 两行读数。 */
export function midiNoteHoverLines(args: MidiNoteHoverArgs): MidiNoteHoverLines {
    const { note } = args;
    const pitch = midiToLabel(Math.round(note.note));
    const line1 = args.tVars("midi_readout_note", {
        pitch,
        velocity: Math.round(note.velocity),
        channel: Math.round(note.channel) + 1,
    });
    const time = args.formatPosition(note.startSec);
    const length = args.formatDuration(Math.max(0, note.endSec - note.startSec));
    /*
     * 附加状态走**模板键**逐个拼装：`+= " · " + t(...)` 在各语系里会拼出半角点，
     * 而中文/日文/韩文的读数分隔符是全角点（§3.3）。
     */
    let line2 = args.tVars("midi_readout_note_time", { time, length });
    if (note.muted) {
        line2 = args.tVars("midi_detail_pair", { a: line2, b: args.t("midi_readout_muted") });
    }
    if (args.beyondClip) {
        line2 = args.tVars("midi_detail_pair", { a: line2, b: args.t("midi_readout_beyond") });
    }
    return { line1, line2 };
}
