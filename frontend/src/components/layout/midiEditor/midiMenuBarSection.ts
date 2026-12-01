/**
 * 菜单栏「编辑 ▸ MIDI 音符」段的**纯数据**。
 *
 * 【为什么必须有这一段】本项目的明文约定是「高频上按钮、低频进右键菜单与**全局菜单栏**」。
 * MIDI 编辑此前只有画布右键菜单：用户想量化三个音符，必须先右键**点中一个音符** ——
 * 而"我已经选好了，现在要处理它们"是菜单栏最典型的场景。
 *
 * 【为什么是纯数据】可见性与禁用条件必须能在不渲染 DOM 的情况下断言（见 midiMenuModel 的
 * 头注）。这里同样只产出条目，由 `MenuBar` 映射成 `AppMenuItemSpec`。
 *
 * 【为什么每一条命令都要么在这里、要么在 EXCLUDED 里】三段命令面（音符右键 / 空白右键 /
 * 菜单栏）互不重复地覆盖全部命令。少一条就是"这个功能只在某一条路径上存在"，
 * 而那条路径恰好是用户找不到的那条。
 */

import type { MessageKey } from "../../../i18n/messages";
import type { MidiEditorUiState } from "../../../features/session/sessionSlice/types";
import type { MidiEditCommand, MidiMenuShortcuts } from "./midiMenuModel";

/** 一条菜单栏条目。 */
export interface MidiMenuBarEntry {
    readonly key: string;
    readonly label: string;
    readonly command: MidiEditCommand;
    readonly shortcut?: string;
    readonly disabled?: boolean;
    readonly separatorBefore?: boolean;
}

/** 菜单栏段的输入。 */
export interface MidiMenuBarInput {
    readonly ui: MidiEditorUiState;
    readonly shortcuts: MidiMenuShortcuts;
    readonly t: (key: MessageKey) => string;
}

/**
 * 不进菜单栏段的命令：**每一条都要写理由**。
 *
 * 判据是"用户会不会去菜单栏找它"：常驻选择器（网格 / lane / 通道）、需要指针位置的动作
 * （在此新建 / 在此粘贴）、片段级文件动作（导出 / 在宿主打开）、以及已有专属表面
 * （试听按钮、视图开关）都不属于"编辑命令"。
 */
export const MIDI_MENU_BAR_EXCLUDED: Readonly<Record<string, string>> = {
    pasteAtPointer: "需要指针位置：菜单栏没有指针上下文（画布空白右键里有）",
    newNoteHere: "同上：它落在指针处，不在播放头处",
    setGrid: "网格是工具条上的常驻选择器（带当前值），不是一条命令",
    setMidiSnapGrid: "同上",
    setLane: "控制器行是工具条按钮的右键菜单（带当前 lane 的勾选态）",
    setChannel: "改的是选中音符的通道，已在音符右键菜单的 16 项子菜单里",
    toggleGhosts: "视图偏好，住在空白右键菜单",
    toggleMidiLayer: "同上",
    togglePreview: "试听是工具条按钮（左键开关 / 右键设置）",
    previewSettings: "同上",
    roleMidiTake: "片段级属性，住在片段右键菜单",
    rolePitchReference: "同上",
    pitchReferenceSettings: "音高参考的压平策略是片段级属性，住在角色子菜单与信息对话框里",
    copyMidiToClipboard: "片段级文件动作",
    exportMidi: "片段级文件动作",
    openHostEditor: "片段级动作：把整个 take 交给宿主编辑器",
    midiInfo: "只读元数据，住在空白右键菜单",
    nudgeLeft: "微移六条会把这一段撑长两倍；它们靠快捷键（方向键）使用",
    nudgeRight: "同上",
    nudgeUp: "同上",
    nudgeDown: "同上",
    nudgeOctaveUp: "同上",
    nudgeOctaveDown: "同上",
    toggleMidiSnap: "吸附是工具条磁铁（左键开关 / 右键选划分）",
    // 控制器行右键菜单的九条：它们的输入是"指针落在哪根柱 / 哪个点"，
    // 菜单栏没有指针上下文，放进去只能靠猜。
    laneSetVelocity: "需要命中的力度柱（控制器行右键菜单）",
    laneMuteNotes: "同上",
    laneSelectNotes: "同上",
    laneDeleteNotes: "同上",
    laneInsertPoint: "需要指针时间与值（控制器行空白右键）",
    laneDeletePoint: "需要命中的控制器点（控制器行右键菜单）",
    laneSnapPoint: "同上",
    laneClearController: "作用于当前 lane 的整条曲线，入口在控制器行右键菜单",
    laneSelectAllNotes: "控制器行的批量选择，入口在控制器行右键菜单",
};

/**
 * 构建菜单栏段。
 *
 * 只读形态下**整段消失**（与画布右键菜单同一条纪律：能力不可用 ⇒ 不渲染，而不是灰一片）。
 */
export function midiMenuBarEntries(input: MidiMenuBarInput): MidiMenuBarEntry[] {
    const { ui, shortcuts, t } = input;
    if (!ui.active) return [];
    const noSelection = ui.selectionCount === 0;
    const multi = ui.selectionCount > 1;
    const entries: MidiMenuBarEntry[] = [
        {
            key: "cut",
            label: t("midi_cut"),
            command: "cut",
            shortcut: shortcuts.cut,
            disabled: noSelection,
        },
        {
            key: "copy",
            label: t("midi_copy"),
            command: "copy",
            shortcut: shortcuts.copy,
            disabled: noSelection,
        },
        {
            key: "paste",
            label: t("midi_paste"),
            command: "paste",
            shortcut: shortcuts.paste,
            disabled: ui.clipboardCount === 0,
        },
        {
            key: "duplicate",
            label: t("midi_duplicate"),
            command: "duplicate",
            shortcut: shortcuts.duplicate,
            disabled: noSelection,
        },
        {
            key: "delete",
            label: t("midi_delete"),
            command: "delete",
            shortcut: shortcuts.delete,
            disabled: noSelection,
        },
        {
            key: "quantize",
            label: t("midi_quantize"),
            command: "quantize",
            shortcut: shortcuts.quantize,
            disabled: noSelection,
            separatorBefore: true,
        },
        {
            key: "transpose",
            label: t("midi_transpose"),
            command: "transpose",
            shortcut: shortcuts.transpose,
            disabled: noSelection,
        },
        {
            key: "legato",
            label: t("midi_legato"),
            command: "legato",
            shortcut: shortcuts.legato,
            disabled: noSelection,
        },
        {
            key: "humanize",
            label: t("midi_humanize"),
            command: "humanize",
            disabled: noSelection,
        },
        {
            key: "reverse",
            label: t("midi_reverse"),
            command: "reverse",
            disabled: noSelection,
        },
        {
            key: "removeOverlaps",
            label: t("midi_remove_overlaps"),
            command: "removeOverlaps",
            disabled: noSelection,
        },
        {
            key: "timeStretch",
            label: t("midi_time_stretch"),
            command: "timeStretch",
            disabled: noSelection,
        },
        {
            key: "fitLength",
            label: t("midi_fit_length"),
            command: "fitLength",
        },
        {
            key: "copySmf",
            label: t("midi_copy_smf"),
            command: "copySmf",
            disabled: noSelection,
        },
        {
            key: "pasteSmf",
            label: t("midi_paste_smf"),
            command: "pasteSmf",
        },
        {
            key: "split",
            label: t("midi_split_at_playhead"),
            command: "split",
            shortcut: shortcuts.split,
            disabled: noSelection || !ui.playheadInClip,
            separatorBefore: true,
        },
        {
            key: "join",
            label: t("midi_join_notes"),
            command: "join",
            shortcut: shortcuts.join,
            disabled: !multi,
        },
        {
            key: "velocityUp",
            label: t("midi_velocity_up"),
            command: "velocityUp",
            shortcut: shortcuts.velocityUp,
            disabled: noSelection,
            separatorBefore: true,
        },
        {
            key: "velocityDown",
            label: t("midi_velocity_down"),
            command: "velocityDown",
            shortcut: shortcuts.velocityDown,
            disabled: noSelection,
        },
        {
            key: "velocityFixed",
            label: t("midi_velocity_fixed"),
            command: "velocityFixed",
            disabled: noSelection,
        },
        {
            key: "mute",
            label: t("midi_mute_notes"),
            command: "mute",
            shortcut: shortcuts.mute,
            disabled: noSelection,
            separatorBefore: true,
        },
        {
            key: "noteProperties",
            label: t("midi_note_properties"),
            command: "noteProperties",
            disabled: noSelection,
        },
        {
            key: "selectAll",
            label: t("midi_select_all"),
            command: "selectAll",
            shortcut: shortcuts.selectAll,
            separatorBefore: true,
        },
        {
            key: "deselect",
            label: t("midi_deselect_all"),
            command: "deselect",
            shortcut: shortcuts.deselect,
            disabled: noSelection,
        },
        {
            key: "selectSamePitch",
            label: t("midi_select_same_pitch"),
            command: "selectSamePitch",
            disabled: noSelection,
        },
        {
            key: "selectChannel",
            label: t("midi_select_same_channel"),
            command: "selectChannel",
            disabled: noSelection,
        },
        {
            key: "invertSelection",
            label: t("midi_invert_selection"),
            command: "invertSelection",
        },
        {
            key: "selectPreviousNote",
            label: t("midi_select_previous_note"),
            command: "selectPreviousNote",
            shortcut: shortcuts.selectPreviousNote,
        },
        {
            key: "selectNextNote",
            label: t("midi_select_next_note"),
            command: "selectNextNote",
            shortcut: shortcuts.selectNextNote,
        },
        {
            key: "zoomToSelection",
            label: t("midi_zoom_to_selection"),
            command: "zoomToSelection",
            disabled: noSelection,
            separatorBefore: true,
        },
        {
            key: "zoomToFit",
            label: t("midi_zoom_to_fit"),
            command: "zoomToFit",
            shortcut: shortcuts.zoomToFit,
        },
        {
            key: "zoomIn",
            label: t("midi_zoom_in"),
            command: "zoomIn",
            shortcut: shortcuts.zoomIn,
        },
        {
            key: "zoomOut",
            label: t("midi_zoom_out"),
            command: "zoomOut",
            shortcut: shortcuts.zoomOut,
        },
    ];
    return ui.canWrite ? entries : [];
}
