/**
 * MIDI 导入的**默认参数**与结果文案（没有对话框的那条路径）。
 *
 * # 为什么不再先问再做
 *
 * 旧流程把五个正交决策（哪条轨道 / 导到哪里 / 用什么角色 / 用什么 BPM / 要不要
 * 顺带导 tempo map）压进一个阻塞模态。其中三个只在某些目标下有效，于是**任何一格
 * 漏判都会给出一个无效控件** —— 而用户拖一个 .mid 进来时想的是"放下它"。
 *
 * 现在默认路径没有对话框：落点 = 拖放位置，轨道 = 落点轨道，轨道集 = 全部含音符的
 * 轨道（合并），角色 = `midi_take`，BPM = 文件自身，关闭开头空隙 = 开。
 *
 * 一次导入 = 一个撤销步，所以"做错了"有全局撤销；"想改主意"有片段右键菜单里的
 * 角色转换与拆分 —— 都是**事后**动作，不需要在导入前回答。
 */

/** 一条 MIDI 轨道（后端 `get_midi_tracks` 的投影）。 */
export interface MidiImportTrack {
    readonly index: number;
    readonly note_count: number;
}

/**
 * 默认导入参数（**唯一**一份）。
 *
 * 【为什么集中成常量】三个入口（拖放 / 菜单 / 文件浏览器）必须给出同一组默认值。
 * 各写一份时，"拖进来"与"从菜单导入"会得到不同的结果 —— 而用户认为它们是同一件事。
 */
export const MIDI_DIRECT_IMPORT = {
    /** 补齐音符之间的空隙（音高参考块需要连续曲线；MIDI 片段无所谓）。 */
    fillGaps: true,
    /** 多轨合并成一条片段：这是"拖一个 .mid 进来"的默认预期。 */
    multiTrackMerge: true,
    /** 音符 BPM 取文件自身（少数文件没有 tempo，那条路径走轨道选择器）。 */
    noteBpmMode: "midi" as const,
    /** 关掉开头空隙：很多 .mid 前面有 2 秒静音，不关就对不齐。 */
    closeLeadingGap: true,
    /** 走"MIDI Take"导入路径（而不是旧音高线导入）。 */
    asMidiTake: true,
    /** 导入后**不**自动成为音高来源：来源是一个可以随时开关的派生规则。 */
    midiPitchSource: false,
} as const;

/** 一次默认导入的完整计划。 */
export interface MidiDirectImportPlan {
    readonly midiPath: string;
    readonly trackIndices: number[];
    readonly trackId: string | null;
    readonly startSec: number;
    readonly notesCount: number;
}

/**
 * 由"文件里有哪些轨道"算出默认导入计划。
 *
 * @returns `null` = 文件里一个音符都没有（此时不该建出一个空片段）。
 */
export function planMidiDirectImport(args: {
    readonly midiPath: string;
    readonly tracks: readonly MidiImportTrack[];
    readonly trackId: string | null;
    readonly startSec: number;
}): MidiDirectImportPlan | null {
    const withNotes = args.tracks.filter((track) => track.note_count > 0);
    if (withNotes.length === 0) return null;
    return {
        midiPath: args.midiPath,
        trackIndices: withNotes.map((track) => track.index),
        trackId: args.trackId,
        startSec: Math.max(0, Number.isFinite(args.startSec) ? args.startSec : 0),
        notesCount: withNotes.reduce((total, track) => total + track.note_count, 0),
    };
}

/** 「从 MIDI 导入速度映射」的三类事件开关（与对话框的 `MidiTempoMapSelection` 同形）。 */
export interface MidiTempoMapSelection {
    readonly tempo: boolean;
    readonly timeSignature: boolean;
    readonly keySignature: boolean;
}

/** 一次「统一 MIDI 直接导入」的入参（菜单 / 速度映射对话框共用）。 */
export interface MidiDirectImportOptions {
    readonly midiPath: string;
    readonly trackId: string | null;
    readonly startSec: number;
    /** 给了 = 这次导入顺带把这三类事件写进速度映射。 */
    readonly tempoMap?: MidiTempoMapSelection;
    /** 插件里显式选择"导入为本地 MIDI 片段"（默认仍按 midiTarget 路由）。 */
    readonly asLocalClip?: boolean;
}
