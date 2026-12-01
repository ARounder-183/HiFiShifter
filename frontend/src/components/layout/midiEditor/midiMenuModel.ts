/**
 * MIDI 编辑器的菜单纯模型。
 *
 * # 为什么是"模型 + 渲染"而不是"直接写 JSX"
 *
 * 与 `clipMenuModel` 同一结构，理由也一样：菜单的**可见性与禁用条件**是纯逻辑，
 * 它决定了"这一项该不该出现"，与"这一项长什么样"无关。把两者混在一个组件里，
 * 就没有任何办法在不渲染 DOM 的情况下验证"能力位关闭时写入项确实消失"——
 * 而那正是这类菜单最容易出错的地方（能力关了但按钮还在，点了没反应）。
 *
 * 因此本模块只产出 `MidiMenuEntry`（纯数据），渲染端 `MidiEditorMenu` 负责
 * 把它映射成 `AppMenuItemSpec`。测试因此不需要 jsdom。
 *
 * # 三条规则
 *
 * 1. **能力不可用 → 整项隐藏**（例如只读形态下所有写入项消失）；
 * 2. **情境不满足 → 只禁用**（例如播放头不在片段内时"在播放头处分割"）；
 * 3. **分隔线由模型收敛**（`collapseMidiMenuEntries`）—— 段首 / 连续 / 段尾的
 *    分隔线全部去掉，空子菜单整体丢弃。这是 `clipMenuModel` 已经踩过的坑。
 *
 * 第 2 条**不解释原因**：与 `ClipContextMenu` 的明文约定一致 —— 结构性不可用的项
 * 不渲染，情境性不可用的项只用 disabled 表示。原因要么可操作（去选中 / 去复制），
 * 要么不可操作（换宿主），写出来只会把菜单撑成两倍高。
 *
 * # 命令词表只有一份
 *
 * 菜单项与快捷键共用同一个 `MidiEditCommand` 联合类型，面板里只有一个
 * `runCommand`。若菜单自己写一套字符串、快捷键再写一套，
 * "改一处忘一处"就会立刻表现为"菜单能做、快捷键不能"。
 */

import type { GridSize } from "../../../features/session/sessionTypes";
import type { MessageKey } from "../../../i18n/messages";
import { MIDI_CHANNEL_INDICES } from "../../../features/midiEditor/channels";

/**
 * 面板能执行的全部命令。
 *
 * 它是菜单、快捷键、工具条溢出的**共同词表**：`hifi:midiEditOp` 的 `op` 字段
 * 就是这里的成员，面板只有一个 `runCommand`。
 */
export type MidiEditCommand =
    | "cut"
    | "copy"
    | "paste"
    | "pasteAtPointer"
    | "duplicate"
    | "delete"
    | "split"
    | "join"
    | "quantize"
    | "transpose"
    | "legato"
    | "humanize"
    | "reverse"
    | "removeOverlaps"
    | "timeStretch"
    | "fitLength"
    | "copySmf"
    | "pasteSmf"
    | "velocityUp"
    | "velocityDown"
    | "velocityFixed"
    | "mute"
    | "noteProperties"
    | "selectAll"
    | "deselect"
    | "selectSamePitch"
    | "selectChannel"
    | "invertSelection"
    | "selectPreviousNote"
    | "selectNextNote"
    | "newNoteHere"
    | "zoomIn"
    | "zoomOut"
    | "zoomToSelection"
    | "zoomToFit"
    | "toggleGhosts"
    | "toggleMidiLayer"
    | "setGrid"
    | "setLane"
    | "setChannel"
    | "togglePreview"
    | "previewSettings"
    | "pitchReferenceSettings"
    | "roleMidiTake"
    | "rolePitchReference"
    | "copyMidiToClipboard"
    | "exportMidi"
    | "openHostEditor"
    | "midiInfo"
    | "nudgeLeft"
    | "nudgeRight"
    | "nudgeUp"
    | "nudgeDown"
    | "nudgeOctaveUp"
    | "nudgeOctaveDown"
    | "toggleMidiSnap"
    | "setMidiSnapGrid"
    | "laneSetVelocity"
    | "laneMuteNotes"
    | "laneSelectNotes"
    | "laneDeleteNotes"
    | "laneInsertPoint"
    | "laneDeletePoint"
    | "laneSnapPoint"
    | "laneClearController"
    | "laneSelectAllNotes";

/**
 * 全部命令的运行时清单（与联合类型同源）。
 *
 * 【为什么需要它】快捷键把 `midiEditor.copy` 这类 ActionId 截成后缀字符串再派发，
 * 而字符串在类型上是 `string`。没有这张表就只能 `as MidiEditCommand` 强转 ——
 * 拼错一个字母会静默变成"按了没反应"。有了它，未知后缀被显式丢弃。
 */
export const MIDI_EDIT_COMMANDS: readonly MidiEditCommand[] = [
    "cut",
    "copy",
    "paste",
    "pasteAtPointer",
    "duplicate",
    "delete",
    "split",
    "join",
    "quantize",
    "transpose",
    "legato",
    "humanize",
    "reverse",
    "removeOverlaps",
    "timeStretch",
    "fitLength",
    "copySmf",
    "pasteSmf",
    "velocityUp",
    "velocityDown",
    "velocityFixed",
    "mute",
    "noteProperties",
    "selectAll",
    "deselect",
    "selectSamePitch",
    "selectChannel",
    "invertSelection",
    "selectPreviousNote",
    "selectNextNote",
    "newNoteHere",
    "zoomIn",
    "zoomOut",
    "zoomToSelection",
    "zoomToFit",
    "toggleGhosts",
    "toggleMidiLayer",
    "setGrid",
    "setLane",
    "setChannel",
    "togglePreview",
    "previewSettings",
    "pitchReferenceSettings",
    "roleMidiTake",
    "rolePitchReference",
    "copyMidiToClipboard",
    "exportMidi",
    "openHostEditor",
    "midiInfo",
    "nudgeLeft",
    "nudgeRight",
    "nudgeUp",
    "nudgeDown",
    "nudgeOctaveUp",
    "nudgeOctaveDown",
    "toggleMidiSnap",
    "setMidiSnapGrid",
    "laneSetVelocity",
    "laneMuteNotes",
    "laneSelectNotes",
    "laneDeleteNotes",
    "laneInsertPoint",
    "laneDeletePoint",
    "laneSnapPoint",
    "laneClearController",
    "laneSelectAllNotes",
];

const MIDI_EDIT_COMMAND_SET: ReadonlySet<string> = new Set<string>(MIDI_EDIT_COMMANDS);

/** 运行时的命令类型守卫（快捷键后缀、事件载荷都过它）。 */
export function isMidiEditCommand(value: string): value is MidiEditCommand {
    return MIDI_EDIT_COMMAND_SET.has(value);
}

/**
 * 命令 → 快捷键动作。
 *
 * 【为什么只有一部分】"音符属性"「在此新建」这类命令没有独立键位（它们要么
 * 需要对话框、要么只能由菜单发起）。映射只覆盖**真的绑了键**的那些，
 * 菜单的快捷键列因此不会显示一个不存在的键。
 */
export const MIDI_COMMAND_ACTION_IDS: Partial<Record<MidiEditCommand, string>> = {
    copy: "midiEditor.copy",
    cut: "midiEditor.cut",
    paste: "midiEditor.paste",
    duplicate: "midiEditor.duplicate",
    delete: "midiEditor.delete",
    selectAll: "midiEditor.selectAll",
    deselect: "midiEditor.deselect",
    selectPreviousNote: "midiEditor.selectPreviousNote",
    selectNextNote: "midiEditor.selectNextNote",
    quantize: "midiEditor.quantize",
    transpose: "midiEditor.transpose",
    legato: "midiEditor.legato",
    split: "midiEditor.split",
    join: "midiEditor.join",
    nudgeLeft: "midiEditor.nudgeLeft",
    nudgeRight: "midiEditor.nudgeRight",
    nudgeUp: "midiEditor.nudgeUp",
    nudgeDown: "midiEditor.nudgeDown",
    nudgeOctaveUp: "midiEditor.nudgeOctaveUp",
    nudgeOctaveDown: "midiEditor.nudgeOctaveDown",
    mute: "midiEditor.toggleMute",
    velocityUp: "midiEditor.velocityUp",
    velocityDown: "midiEditor.velocityDown",
    zoomIn: "midiEditor.zoomIn",
    zoomOut: "midiEditor.zoomOut",
    zoomToFit: "midiEditor.zoomToFit",
    openHostEditor: "midiEditor.openHostEditor",
};

/** 菜单表面：右键点中音符 / 右键点空白。 */
export type MidiMenuSurface = "note" | "empty";

/** 菜单项（纯数据）。 */
export interface MidiMenuEntry {
    readonly key: string;
    readonly label: string;
    /** 触发的命令；子菜单触发项没有它。 */
    readonly command?: MidiEditCommand;
    /** 命令参数（网格值 / 通道号 / lane 类型）。 */
    readonly payload?: string | number;
    /** 展示用快捷键文本（不参与绑定）。 */
    readonly shortcut?: string;
    /*
     * 【这里没有 hint】菜单项**不解释**"为什么点不了"。
     *
     * 与 ClipContextMenu 的明文约定一致：结构性不可用的项不渲染，情境性不可用的项
     * 只用 disabled 表示。原因要么可操作（去选中 / 去复制），要么不可操作（换宿主），
     * 写出来只会把菜单撑成两倍高，而用户本来就能从"灰掉的项"读出"现在不能做"。
     */
    readonly danger?: boolean;
    readonly disabled?: boolean;
    readonly checked?: boolean;
    readonly radio?: boolean;
    readonly separatorBefore?: boolean;
    /** 子菜单项。给了它，这一项就变成"展开子菜单"的触发项。 */
    readonly items?: readonly MidiMenuEntry[];
}

/** 能力位：决定"有没有这一项"。 */
export interface MidiMenuCaps {
    /** 能否写回 MIDI（take FX / ARA-only 形态恒 false）。 */
    readonly canWrite: boolean;
    /** 能否把 MIDI 写进系统剪贴板（需要标准 MIDI 文件编码器）。 */
    readonly canCopyMidi: boolean;
    /** 能否导出 .mid 文件。 */
    readonly canExportMidi: boolean;
    /** 能否在宿主 MIDI 编辑器里打开。 */
    readonly canOpenHostEditor: boolean;
    /** 能否切换角色（会改变音高语义，只读形态下不可）。 */
    readonly canChangeRole: boolean;
}

/** 快捷键列（由调用方从键位系统实时取）。 */
export type MidiMenuShortcuts = Partial<Record<MidiEditCommand, string>>;

/** 菜单模型输入。 */
export interface MidiMenuInput {
    readonly surface: MidiMenuSurface;
    readonly selectionCount: number;
    readonly selectionMixed: {
        readonly pitch: boolean;
        readonly channel: boolean;
        readonly velocity: boolean;
        readonly muted: boolean;
    };
    readonly single: {
        readonly pitch: number;
        readonly startSec: number;
        readonly lengthSec: number;
        readonly velocity: number;
        readonly channel: number;
        readonly muted: boolean;
    } | null;
    /** 指针处的源域时间与音高（空白菜单用来"在此新建"）。 */
    readonly pointer: { readonly sec: number; readonly pitch: number };
    readonly playheadInClip: boolean;
    readonly canWrite: boolean;
    readonly caps: MidiMenuCaps;
    readonly view: {
        readonly ghostNotes: boolean;
        readonly showMidiLayer: boolean;
    };
    /** MIDI 自己的吸附开关（工具条磁铁的状态来源）。 */
    readonly midiSnapEnabled: boolean;
    /** MIDI 自己的网格划分（吸附菜单的勾选项）。 */
    readonly midiGrid: GridSize;
    readonly role: "midi_take" | "pitch_reference";
    /** 音符剪贴板里有多少枚音符（0 = 粘贴禁用）。 */
    readonly clipboardCount: number;
    /** 当前音符表长度（0 = 反选没有对象）。 */
    readonly noteCount: number;
    readonly shortcuts: MidiMenuShortcuts;
    readonly t: (key: MessageKey) => string;
}

/**
 * 收敛分隔线并丢弃空子菜单。
 *
 * 规则：
 * 1. 递归处理子菜单；子菜单收敛后为空 ⇒ **整项丢弃**；
 * 2. 首项不带 `separatorBefore`；
 * 3. 连续两项都带 `separatorBefore` 时只保留第一个（第二个的标志清掉）；
 * 4. 末项的 `separatorBefore` 保留（它分隔的是"最后一段"，不是段尾线）——
 *    实际上末项带分隔线是合法的：它把最后一段与前文分开，视觉上不产生"悬空线"。
 */
export function collapseMidiMenuEntries(entries: readonly MidiMenuEntry[]): MidiMenuEntry[] {
    const out: MidiMenuEntry[] = [];
    for (const entry of entries) {
        if (entry.items) {
            const items = collapseMidiMenuEntries(entry.items);
            if (items.length === 0) continue;
            out.push({ ...entry, items, separatorBefore: entry.separatorBefore === true });
            continue;
        }
        out.push({ ...entry, separatorBefore: entry.separatorBefore === true });
    }
    if (out.length === 0) return out;
    // 段首不能有分隔线；连续分隔线只留一条（读取的是**已更新**的前一项）。
    out[0] = { ...out[0]!, separatorBefore: false };
    for (let index = 1; index < out.length; index += 1) {
        if (out[index]!.separatorBefore && out[index - 1]!.separatorBefore) {
            out[index] = { ...out[index]!, separatorBefore: false };
        }
    }
    return out;
}

/** 只在能写时出现的一组命令。 */
function writeEntries(input: MidiMenuInput): MidiMenuEntry[] {
    if (!input.caps.canWrite) return [];
    const { t, shortcuts } = input;
    const hasSelection = input.selectionCount > 0;
    return [
        {
            key: "cut",
            label: t("midi_cut"),
            command: "cut",
            shortcut: shortcuts.cut,
            disabled: !hasSelection,
        },
        {
            key: "copy",
            label: t("midi_copy"),
            command: "copy",
            shortcut: shortcuts.copy,
            disabled: !hasSelection,
        },
        {
            key: "paste",
            label: t("midi_paste"),
            command: "paste",
            shortcut: shortcuts.paste,
            disabled: input.clipboardCount === 0,
        },
        {
            key: "duplicate",
            label: t("midi_duplicate"),
            command: "duplicate",
            shortcut: shortcuts.duplicate,
            disabled: !hasSelection,
        },
        {
            key: "delete",
            label: t("midi_delete"),
            command: "delete",
            shortcut: shortcuts.delete,
            disabled: !hasSelection,
            danger: true,
        },
    ];
}

/** 结构编辑（分割 / 合并）。 */
function structureEntries(input: MidiMenuInput): MidiMenuEntry[] {
    if (!input.caps.canWrite) return [];
    const { t, shortcuts } = input;
    const canJoin = input.selectionCount >= 2 && !input.selectionMixed.pitch;
    return [
        {
            key: "split",
            label: t("midi_split_at_playhead"),
            command: "split",
            shortcut: shortcuts.split,
            disabled: input.selectionCount === 0 || !input.playheadInClip,
            separatorBefore: true,
        },
        {
            key: "join",
            label: t("midi_join_notes"),
            command: "join",
            shortcut: shortcuts.join,
            disabled: !canJoin,
        },
    ];
}

/** 变换（量化 / 移调 / 连奏）。 */
function transformEntries(input: MidiMenuInput): MidiMenuEntry[] {
    if (!input.caps.canWrite) return [];
    const { t, shortcuts } = input;
    const disabled = input.selectionCount === 0;
    return [
        {
            key: "quantize",
            label: t("midi_quantize"),
            command: "quantize",
            shortcut: shortcuts.quantize,
            disabled,
            separatorBefore: true,
        },
        {
            key: "transpose",
            label: t("midi_transpose"),
            command: "transpose",
            shortcut: shortcuts.transpose,
            disabled,
        },
        {
            key: "legato",
            label: t("midi_legato"),
            command: "legato",
            shortcut: shortcuts.legato,
            disabled,
        },
        {
            key: "humanize",
            label: t("midi_humanize"),
            command: "humanize",
            disabled,
        },
        {
            key: "reverse",
            label: t("midi_reverse"),
            command: "reverse",
            disabled,
        },
        {
            key: "removeOverlaps",
            label: t("midi_remove_overlaps"),
            command: "removeOverlaps",
            disabled,
        },
        {
            key: "timeStretch",
            label: t("midi_time_stretch"),
            command: "timeStretch",
            disabled,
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
            disabled,
        },
        {
            key: "pasteSmf",
            label: t("midi_paste_smf"),
            command: "pasteSmf",
        },
    ];
}

/** 力度与通道。 */
function valueEntries(input: MidiMenuInput): MidiMenuEntry[] {
    if (!input.caps.canWrite) return [];
    const { t, shortcuts } = input;
    const disabled = input.selectionCount === 0;
    const channelItems: MidiMenuEntry[] = MIDI_CHANNEL_INDICES.map((channel) => ({
        key: `channel-${channel}`,
        label: String(channel + 1),
        command: "setChannel" as const,
        payload: channel,
        radio: true,
        checked: !input.selectionMixed.channel && input.single?.channel === channel,
    }));
    return [
        {
            key: "velocityUp",
            label: t("midi_velocity_up"),
            command: "velocityUp",
            shortcut: shortcuts.velocityUp,
            disabled,
            separatorBefore: true,
        },
        {
            key: "velocityDown",
            label: t("midi_velocity_down"),
            command: "velocityDown",
            shortcut: shortcuts.velocityDown,
            disabled,
        },
        {
            key: "velocityFixed",
            label: t("midi_velocity_fixed"),
            command: "velocityFixed",
            disabled,
        },
        {
            key: "channel",
            // 【标签为什么不是 midi_channel_filter】那个键是**试听通道过滤**
            // （工具条右簇的按钮）。这里的子菜单改的是音符自己的 MIDI 通道，
            // 两者同名会让用户以为"改通道 = 改试听过滤"。
            label: t("midi_note_channel"),
            items: channelItems,
        },
    ];
}

/**
 * 选择命令（同音高 / 同通道）。
 *
 * 【为什么住在音符菜单而不是空白菜单】它们的宾语是"我正右键的这一枚"：
 * 用户点中一个 C，想的是"把这个 C 在整段里的同类都选上"。空白菜单没有这枚音符，
 * 也就没有可推断的音高与通道。
 */
function selectionEntries(input: MidiMenuInput): MidiMenuEntry[] {
    const disabled = input.selectionCount === 0;
    return [
        {
            key: "selectSamePitch",
            label: input.t("midi_select_same_pitch"),
            command: "selectSamePitch",
            disabled,
            separatorBefore: true,
        },
        {
            key: "selectChannel",
            label: input.t("midi_select_same_channel"),
            command: "selectChannel",
            disabled,
        },
    ];
}

/**
 * 音符属性（静音 / 属性对话框）。
 *
 * 【为什么没有全选 / 取消选择】它们与"这一枚音符"无关，属于面板级命令，
 * 住在空白菜单与全局「编辑」菜单里。塞进音符菜单会让右键菜单变成第二个工具条 ——
 * 用户点音符想要的是"改这个音"，不是"选全部"。
 */
function propertyEntries(input: MidiMenuInput): MidiMenuEntry[] {
    const { t, shortcuts } = input;
    const disabled = input.selectionCount === 0;
    return [
        {
            key: "mute",
            label: t("midi_mute_notes"),
            command: "mute",
            shortcut: shortcuts.mute,
            checked: !input.selectionMixed.muted && input.single?.muted === true,
            disabled: disabled || !input.caps.canWrite,
        },
        {
            key: "noteProperties",
            label: t("midi_note_properties"),
            command: "noteProperties",
            disabled,
        },
    ];
}

/** 视图组。 */
function viewEntries(input: MidiMenuInput): MidiMenuEntry[] {
    const { t, shortcuts } = input;
    return [
        {
            key: "zoomIn",
            label: t("midi_zoom_in"),
            command: "zoomIn",
            shortcut: shortcuts.zoomIn,
            separatorBefore: true,
        },
        {
            key: "zoomOut",
            label: t("midi_zoom_out"),
            command: "zoomOut",
            shortcut: shortcuts.zoomOut,
        },
        {
            key: "zoomToSelection",
            label: t("midi_zoom_to_selection"),
            command: "zoomToSelection",
            disabled: input.selectionCount === 0,
        },
        {
            key: "zoomToFit",
            label: t("midi_zoom_to_fit"),
            command: "zoomToFit",
            shortcut: shortcuts.zoomToFit,
        },
        {
            key: "toggleGhosts",
            label: t("midi_ghost_notes"),
            command: "toggleGhosts",
            checked: input.view.ghostNotes,
        },
        {
            key: "toggleMidiLayer",
            label: t("midi_show_notes_in_param_editor"),
            command: "toggleMidiLayer",
            checked: input.view.showMidiLayer,
        },
    ];
}

/** 片段级动作（角色 / 复制 / 导出 / 宿主）。 */
function clipEntries(input: MidiMenuInput): MidiMenuEntry[] {
    const { t } = input;
    const items: MidiMenuEntry[] = [];
    if (input.caps.canChangeRole) {
        items.push(
            {
                key: "role-midi-take",
                label: t("midi_role_take"),
                command: "roleMidiTake",
                radio: true,
                checked: input.role === "midi_take",
            },
            {
                key: "role-pitch-reference",
                label: t("midi_role_pitch_reference"),
                command: "rolePitchReference",
                radio: true,
                checked: input.role === "pitch_reference",
            },
            {
                key: "pitch-reference-settings",
                label: t("midi_pitch_reference_settings"),
                command: "pitchReferenceSettings",
                // 选项只在音高参考角色下有意义；普通 MIDI Take 上灰着，
                // 但**不隐藏** —— 用户需要知道"切过去就能设"。
                disabled: input.role !== "pitch_reference",
            },
        );
    }
    if (input.caps.canCopyMidi) {
        items.push({
            key: "copyMidiToClipboard",
            label: t("ctx_copy_midi"),
            command: "copyMidiToClipboard",
        });
    }
    if (input.caps.canExportMidi) {
        items.push({
            key: "exportMidi",
            label: t("midi_export"),
            command: "exportMidi",
        });
    }
    if (input.caps.canOpenHostEditor) {
        items.push({
            key: "openHostEditor",
            label: t("midi_open_host_editor"),
            command: "openHostEditor",
        });
    }
    if (items.length === 0) return [];
    return [
        {
            key: "role",
            label: t("midi_role"),
            items,
            separatorBefore: true,
        },
    ];
}

/** 信息项。 */
function infoEntries(input: MidiMenuInput): MidiMenuEntry[] {
    return [
        {
            key: "midiInfo",
            label: input.t("midi_info"),
            command: "midiInfo",
            separatorBefore: true,
        },
    ];
}

/**
 * 构建音符菜单（右键点中音符）。
 *
 * 音符菜单**不包含**视图/网格/试听/片段组 —— 那些与"这一枚音符"无关，
 * 塞进来只会让右键菜单变成第二个工具条。
 */
export function buildNoteMenu(input: MidiMenuInput): MidiMenuEntry[] {
    return collapseMidiMenuEntries([
        ...writeEntries(input),
        ...structureEntries(input),
        ...transformEntries(input),
        ...valueEntries(input),
        ...selectionEntries(input),
        ...propertyEntries(input),
    ]);
}

/**
 * 构建空白菜单（右键点空白）。
 *
 * 三个表面各司其职：
 *
 * | 表面 | 内容 |
 * |---|---|
 * | 音符菜单 | 只与"这枚/这批音符"有关 |
 * | 空白菜单 | 新建 / 粘贴 / 选择 + 视图 + 片段 + 信息 |
 * | 标尺菜单 | TimeRuler 自带（时间单位 / 读数 / 复制），不重复实现 |
 *
 * 【为什么空白菜单里没有网格 / 控制器行 / 试听】它们是工具条上的**常驻开关**，
 * 再在菜单里放一份，就是同一件事的两个入口（两处状态必然不同步）。
 * 【为什么没有"跟随播放头"】那是全局自动滚屏，工具条与 F 已经覆盖。
 */
export function buildEmptyMenu(input: MidiMenuInput): MidiMenuEntry[] {
    const { t, shortcuts } = input;
    const editable = input.caps.canWrite;
    const edit: MidiMenuEntry[] = editable
        ? [
              {
                  key: "newNoteHere",
                  label: t("midi_new_note_here"),
                  command: "newNoteHere",
              },
              {
                  key: "pasteAtPointer",
                  label: t("midi_paste_here"),
                  command: "pasteAtPointer",
                  /*
                   * 【为什么不显示 Ctrl+V】Ctrl+V 执行的是 paste（在播放头处粘贴），
                   * 不是这一条（在指针处粘贴）。把 paste 的快捷键挂过来，用户会以为
                   * "按 Ctrl+V 就是在这儿粘"，而实际位置差很远。
                   */
                  disabled: input.clipboardCount === 0,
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
                  disabled: input.selectionCount === 0,
              },
              {
                  key: "invertSelection",
                  label: t("midi_invert_selection"),
                  command: "invertSelection",
                  disabled: input.noteCount === 0,
              },
              {
                  key: "selectPreviousNote",
                  label: t("midi_select_previous_note"),
                  command: "selectPreviousNote",
                  shortcut: shortcuts.selectPreviousNote,
                  disabled: input.noteCount === 0,
              },
              {
                  key: "selectNextNote",
                  label: t("midi_select_next_note"),
                  command: "selectNextNote",
                  shortcut: shortcuts.selectNextNote,
                  disabled: input.noteCount === 0,
              },
          ]
        : [
              {
                  key: "selectAll",
                  label: t("midi_select_all"),
                  command: "selectAll",
                  shortcut: shortcuts.selectAll,
              },
              {
                  key: "deselect",
                  label: t("midi_deselect_all"),
                  command: "deselect",
                  shortcut: shortcuts.deselect,
                  disabled: input.selectionCount === 0,
              },
              {
                  key: "invertSelection",
                  label: t("midi_invert_selection"),
                  command: "invertSelection",
                  disabled: input.noteCount === 0,
              },
              {
                  key: "selectPreviousNote",
                  label: t("midi_select_previous_note"),
                  command: "selectPreviousNote",
                  shortcut: shortcuts.selectPreviousNote,
                  disabled: input.noteCount === 0,
              },
              {
                  key: "selectNextNote",
                  label: t("midi_select_next_note"),
                  command: "selectNextNote",
                  shortcut: shortcuts.selectNextNote,
                  disabled: input.noteCount === 0,
              },
          ];
    return collapseMidiMenuEntries([
        ...edit,
        ...viewEntries(input),
        ...clipEntries(input),
        ...infoEntries(input),
    ]);
}

/** 按表面构建菜单。 */
export function buildMidiMenu(input: MidiMenuInput): MidiMenuEntry[] {
    return input.surface === "note" ? buildNoteMenu(input) : buildEmptyMenu(input);
}
