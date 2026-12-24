/**
 * 应用级命令带的领域无关类型。
 *
 * 这里不出现任何 MIDI / 时间轴 / 参数编辑器状态。领域模块把自己的命令投影成
 * PaletteCommand, 命令带只负责搜索、排序、呈现和调用。
 */
import type { MessageKey } from "../../i18n/messages";

export type CommandScope = "app" | "timeline" | "track" | "pianoRoll" | "midiEditor";

export type CommandGroupId =
    | "edit"
    | "project"
    | "playback"
    | "mode"
    | "layout"
    | "view"
    | "clip"
    | "track"
    | "pitch"
    | "paramSelection"
    | "paramBlock"
    | "midi";

export const COMMAND_GROUP_LABEL_KEYS: Record<CommandGroupId, MessageKey> = {
    edit: "command_group_edit",
    project: "command_group_project",
    playback: "command_group_playback",
    mode: "command_group_mode",
    layout: "command_group_layout",
    view: "command_group_view",
    clip: "command_group_clip",
    track: "command_group_track",
    pitch: "command_group_pitch",
    paramSelection: "command_group_param_selection",
    paramBlock: "command_group_param_block",
    midi: "command_group_midi",
};

export const COMMAND_GROUP_ORDER: Record<CommandGroupId, number> = {
    edit: 10,
    project: 20,
    playback: 30,
    mode: 40,
    layout: 50,
    view: 60,
    clip: 70,
    track: 80,
    pitch: 90,
    paramSelection: 100,
    paramBlock: 110,
    midi: 120,
};

export const COMMAND_SCOPE_LABEL_KEYS: Record<CommandScope, MessageKey> = {
    app: "command_scope_app",
    timeline: "command_scope_timeline",
    track: "command_scope_track",
    pianoRoll: "command_scope_piano_roll",
    midiEditor: "command_scope_midi_editor",
};

/**
 * 命令在命令带里的一行事实。
 *
 * getDisabledReason 是函数而不仅是快照: 打开期间后台可能改变可用性, 调用前必须
 * 重新求值 (见 CommandPaletteHost)。返回 null 表示可以执行; 返回值是已经翻译好的
 * 具体原因, 不是一个只有"不可用"三个字的布尔。
 */
export interface PaletteCommand {
    readonly id: string;
    readonly scope: CommandScope;
    readonly group: CommandGroupId;
    readonly label: string;
    readonly keywords: readonly string[];
    readonly shortcut: string | null;
    readonly getDisabledReason: () => string | null;
    readonly run: () => void;
}

export function commandGroupOrder(group: CommandGroupId): number {
    return COMMAND_GROUP_ORDER[group];
}

/** 把命令列表按 domain 声明 id 稳定去重; 同 id 只保留第一条。 */
export function dedupeCommands(commands: readonly PaletteCommand[]): PaletteCommand[] {
    const seen = new Set<string>();
    const out: PaletteCommand[] = [];
    for (const command of commands) {
        if (seen.has(command.id)) continue;
        seen.add(command.id);
        out.push(command);
    }
    return out;
}
