/**
 * 把现有的 ActionId handler 投影成应用级命令。
 *
 * 这里不复制编辑逻辑: 大多数命令直接调用 App 的统一快捷键分发器, 参数编辑器
 * 需要打开对话框的命令走既有 hifi:openEditDialog 入口。ActionId 仍拥有键位,
 * 命令只引用它; 因而改键后命令带的键帽自动同步。
 */
import type { MessageKey } from "../../i18n/messages";
import type { ActionId, KeybindingMap } from "../keybindings/types";
import { ACTION_META } from "../keybindings/defaultKeybindings";
import { formatKeybindingList } from "../keybindings/keybindingsSlice";
import type { CommandGroupId, CommandScope, PaletteCommand } from "./commandTypes";

export interface CommandAvailabilityFlags {
    readonly canUndo: boolean;
    readonly canRedo: boolean;
    readonly hasClipSelection: boolean;
    readonly hasTrackSelection: boolean;
    readonly hasParamSelection: boolean;
    readonly blockSelectionActive: boolean;
}

export interface ActionCommandBuildArgs {
    readonly t: (key: MessageKey) => string;
    readonly keybindings: KeybindingMap;
    readonly flags: CommandAvailabilityFlags;
    readonly runAction: (actionId: ActionId) => void;
    readonly openEditDialog: (dialog: string) => void;
}

type DisabledReason = keyof typeof REASON_KEYS | null;

const REASON_KEYS = {
    noUndo: "command_palette_reason_no_undo",
    noRedo: "command_palette_reason_no_redo",
    noClips: "command_palette_reason_no_clips",
    noTrack: "command_palette_reason_no_track",
    noParamSelection: "command_palette_reason_no_param_selection",
    blockMode: "command_palette_reason_block_mode",
} as const satisfies Record<string, MessageKey>;

interface ActionSpec {
    readonly actionId: ActionId;
    readonly scope: CommandScope;
    readonly group: CommandGroupId;
    readonly disabled?: (flags: CommandAvailabilityFlags) => DisabledReason;
    /** 少数命令没有对应 ActionId handler, 由命令带调用已经存在的 UI 入口。 */
    readonly customRun?: "editDialog";
    /** editDialog 的值是对话框名。 */
    readonly dialog?: string;
    readonly keywords?: readonly string[];
}

const APP_COMMANDS: readonly ActionSpec[] = [
    {
        actionId: "edit.undo",
        scope: "app",
        group: "edit",
        disabled: (f) => (f.canUndo ? null : "noUndo"),
    },
    {
        actionId: "edit.redo",
        scope: "app",
        group: "edit",
        disabled: (f) => (f.canRedo ? null : "noRedo"),
    },
    { actionId: "project.new", scope: "app", group: "project" },
    { actionId: "project.open", scope: "app", group: "project" },
    { actionId: "project.save", scope: "app", group: "project" },
    { actionId: "project.saveAs", scope: "app", group: "project" },
    { actionId: "project.export", scope: "app", group: "project" },
    { actionId: "project.importMedia", scope: "app", group: "project" },
    { actionId: "project.importMidi", scope: "app", group: "project" },
    { actionId: "playback.toggle", scope: "app", group: "playback" },
    { actionId: "playback.stop", scope: "app", group: "playback" },
    { actionId: "playback.metronome", scope: "app", group: "playback" },
    { actionId: "playback.seekLeft", scope: "app", group: "playback" },
    { actionId: "playback.seekRight", scope: "app", group: "playback" },
    { actionId: "recording.toggle", scope: "app", group: "playback" },
    { actionId: "view.toggleAutoScroll", scope: "app", group: "view" },
    { actionId: "mode.toggle", scope: "app", group: "mode" },
    { actionId: "mode.selectTool", scope: "app", group: "mode" },
    { actionId: "mode.drawTool", scope: "app", group: "mode" },
    { actionId: "mode.lineTool", scope: "app", group: "mode" },
    { actionId: "mode.vibratoTool", scope: "app", group: "mode" },
    { actionId: "layout.toggleFloat", scope: "app", group: "layout" },
    { actionId: "layout.focusNext", scope: "app", group: "layout" },
    { actionId: "layout.focusPrev", scope: "app", group: "layout" },
    { actionId: "layout.maximize", scope: "app", group: "layout" },
    { actionId: "layout.newPanel", scope: "app", group: "layout" },
];

const TIMELINE_COMMANDS: readonly ActionSpec[] = [
    {
        actionId: "clip.split",
        scope: "timeline",
        group: "clip",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    {
        actionId: "clip.delete",
        scope: "timeline",
        group: "clip",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    {
        actionId: "clip.copy",
        scope: "timeline",
        group: "clip",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    {
        actionId: "clip.cut",
        scope: "timeline",
        group: "clip",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    { actionId: "clip.paste", scope: "timeline", group: "clip" },
    {
        actionId: "clip.normalize",
        scope: "timeline",
        group: "clip",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    {
        actionId: "clip.group",
        scope: "timeline",
        group: "clip",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    {
        actionId: "clip.ungroup",
        scope: "timeline",
        group: "clip",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    {
        actionId: "clip.cycleTake",
        scope: "timeline",
        group: "clip",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    {
        actionId: "clip.cycleTakePrev",
        scope: "timeline",
        group: "clip",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    { actionId: "edit.selectAll", scope: "timeline", group: "edit" },
    {
        actionId: "edit.deselect",
        scope: "timeline",
        group: "edit",
        disabled: (f) => (f.hasClipSelection ? null : "noClips"),
    },
    { actionId: "timeline.zoomIn", scope: "timeline", group: "view" },
    { actionId: "timeline.zoomOut", scope: "timeline", group: "view" },
    { actionId: "track.add", scope: "track", group: "track" },
    {
        actionId: "track.clone",
        scope: "track",
        group: "track",
        disabled: (f) => (f.hasTrackSelection ? null : "noTrack"),
    },
    {
        actionId: "track.delete",
        scope: "track",
        group: "track",
        disabled: (f) => (f.hasTrackSelection ? null : "noTrack"),
    },
    { actionId: "track.selectUp", scope: "track", group: "track" },
    { actionId: "track.selectDown", scope: "track", group: "track" },
    {
        actionId: "track.toggleMute",
        scope: "track",
        group: "track",
        disabled: (f) => (f.hasTrackSelection ? null : "noTrack"),
    },
    {
        actionId: "track.toggleSolo",
        scope: "track",
        group: "track",
        disabled: (f) => (f.hasTrackSelection ? null : "noTrack"),
    },
    { actionId: "edit.pasteTracks", scope: "timeline", group: "clip" },
];

const PIANO_ROLL_COMMANDS: readonly ActionSpec[] = [
    {
        actionId: "edit.transposeDegrees",
        scope: "pianoRoll",
        group: "pitch",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
        customRun: "editDialog",
        dialog: "transposeDegrees",
    },
    {
        actionId: "edit.transposeCents",
        scope: "pianoRoll",
        group: "pitch",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
        customRun: "editDialog",
        dialog: "transposeCents",
    },
    {
        actionId: "edit.setPitch",
        scope: "pianoRoll",
        group: "pitch",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
        customRun: "editDialog",
        dialog: "setPitch",
    },
    {
        actionId: "edit.average",
        scope: "pianoRoll",
        group: "pitch",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
        customRun: "editDialog",
        dialog: "average",
    },
    {
        actionId: "edit.smooth",
        scope: "pianoRoll",
        group: "pitch",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
        customRun: "editDialog",
        dialog: "smooth",
    },
    {
        actionId: "edit.addVibrato",
        scope: "pianoRoll",
        group: "pitch",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
        customRun: "editDialog",
        dialog: "addVibrato",
    },
    {
        actionId: "edit.quantize",
        scope: "pianoRoll",
        group: "pitch",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
        customRun: "editDialog",
        dialog: "quantize",
    },
    {
        actionId: "edit.meanQuantize",
        scope: "pianoRoll",
        group: "pitch",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
        customRun: "editDialog",
        dialog: "meanQuantize",
    },
    {
        actionId: "pianoRoll.copy",
        scope: "pianoRoll",
        group: "paramSelection",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
    },
    {
        actionId: "pianoRoll.cut",
        scope: "pianoRoll",
        group: "paramSelection",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
    },
    { actionId: "pianoRoll.paste", scope: "pianoRoll", group: "paramSelection" },
    { actionId: "edit.selectAll", scope: "pianoRoll", group: "paramSelection" },
    {
        actionId: "edit.deselect",
        scope: "pianoRoll",
        group: "paramSelection",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
    },
    { actionId: "pianoRoll.shiftParamUp", scope: "pianoRoll", group: "pitch" },
    { actionId: "pianoRoll.shiftParamDown", scope: "pianoRoll", group: "pitch" },
    { actionId: "pianoRoll.shiftParamUpLarge", scope: "pianoRoll", group: "pitch" },
    { actionId: "pianoRoll.shiftParamDownLarge", scope: "pianoRoll", group: "pitch" },
    { actionId: "pianoRoll.shiftParamUpSmall", scope: "pianoRoll", group: "pitch" },
    { actionId: "pianoRoll.shiftParamDownSmall", scope: "pianoRoll", group: "pitch" },
    {
        actionId: "pianoRoll.shiftParamUpSelection",
        scope: "pianoRoll",
        group: "paramSelection",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
    },
    {
        actionId: "pianoRoll.shiftParamDownSelection",
        scope: "pianoRoll",
        group: "paramSelection",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
    },
    {
        actionId: "pianoRoll.shiftParamUpSelectionLarge",
        scope: "pianoRoll",
        group: "paramSelection",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
    },
    {
        actionId: "pianoRoll.shiftParamDownSelectionLarge",
        scope: "pianoRoll",
        group: "paramSelection",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
    },
    {
        actionId: "pianoRoll.shiftParamUpSelectionSmall",
        scope: "pianoRoll",
        group: "paramSelection",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
    },
    {
        actionId: "pianoRoll.shiftParamDownSelectionSmall",
        scope: "pianoRoll",
        group: "paramSelection",
        disabled: (f) => (f.hasParamSelection ? null : "noParamSelection"),
    },
    {
        actionId: "paramBlock.split",
        scope: "pianoRoll",
        group: "paramBlock",
        disabled: (f) => (f.blockSelectionActive ? null : "blockMode"),
    },
    {
        actionId: "paramBlock.delete",
        scope: "pianoRoll",
        group: "paramBlock",
        disabled: (f) => (f.blockSelectionActive ? null : "blockMode"),
    },
    {
        actionId: "paramBlock.group",
        scope: "pianoRoll",
        group: "paramBlock",
        disabled: (f) => (f.blockSelectionActive ? null : "blockMode"),
    },
    {
        actionId: "paramBlock.ungroup",
        scope: "pianoRoll",
        group: "paramBlock",
        disabled: (f) => (f.blockSelectionActive ? null : "blockMode"),
    },
    {
        actionId: "paramBlock.selectAll",
        scope: "pianoRoll",
        group: "paramBlock",
        disabled: (f) => (f.blockSelectionActive ? null : "blockMode"),
    },
    {
        actionId: "paramBlock.deselect",
        scope: "pianoRoll",
        group: "paramBlock",
        disabled: (f) => (f.blockSelectionActive ? null : "blockMode"),
    },
    {
        actionId: "paramBlock.restoreGame",
        scope: "pianoRoll",
        group: "paramBlock",
        disabled: (f) => (f.blockSelectionActive ? null : "blockMode"),
    },
    {
        actionId: "paramBlock.restoreDeleted",
        scope: "pianoRoll",
        group: "paramBlock",
        disabled: (f) => (f.blockSelectionActive ? null : "blockMode"),
    },
    {
        actionId: "paramBlock.normalizePitch",
        scope: "pianoRoll",
        group: "paramBlock",
        disabled: (f) => (f.blockSelectionActive ? null : "blockMode"),
    },
];

function makeCommand(spec: ActionSpec, args: ActionCommandBuildArgs): PaletteCommand {
    const meta = ACTION_META[spec.actionId];
    const label = args.t(meta.labelKey);
    const disabledReason = spec.disabled ? spec.disabled(args.flags) : null;
    return {
        id: spec.scope + "." + spec.actionId,
        scope: spec.scope,
        group: spec.group,
        label,
        keywords: spec.keywords ? [...spec.keywords] : [],
        shortcut: formatKeybindingList(args.keybindings[spec.actionId], ""),
        getDisabledReason: () => (disabledReason ? args.t(REASON_KEYS[disabledReason]) : null),
        run: () => {
            if (spec.customRun === "editDialog" && spec.dialog) {
                args.openEditDialog(spec.dialog);
            } else {
                args.runAction(spec.actionId);
            }
        },
    };
}

/** 为当前窗口生成应用 / 时间轴 / 参数编辑器的全部命令; 可见范围由调用方筛。 */
export function buildActionCommands(args: ActionCommandBuildArgs): PaletteCommand[] {
    return [
        ...APP_COMMANDS.map((spec) => makeCommand(spec, args)),
        ...TIMELINE_COMMANDS.map((spec) => makeCommand(spec, args)),
        ...PIANO_ROLL_COMMANDS.map((spec) => makeCommand(spec, args)),
    ];
}

/**
 * 键盘动作 → 当前上下文命令 id（只用于记录最近使用，不决定执行）。
 * 动作在多个域重复出现时，先按当前编辑表面选域命令；没有域命令再回落 app。
 */
export function commandIdForActionId(actionId: ActionId, surface: string | null): string | null {
    const contextSpecs =
        surface === "pianoRoll"
            ? PIANO_ROLL_COMMANDS
            : surface === "timeline" || surface === "trackHeader"
              ? TIMELINE_COMMANDS
              : [];
    const contextual = contextSpecs.find((spec) => spec.actionId === actionId);
    if (contextual) return contextual.scope + "." + actionId;
    const app = APP_COMMANDS.find((spec) => spec.actionId === actionId);
    return app ? "app." + actionId : null;
}
