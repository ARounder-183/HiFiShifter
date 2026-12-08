/**
 * MIDI 编辑器**命令索引**的模型：分节、位置推导、行表。
 *
 * # 为什么它不是组件文件
 *
 * 这张表是**纯函数**：给定"当前生效的绑定"与词典，答案就定了。把它与组件放在
 * 同一个文件里有两个代价：React 的 Fast Refresh 会因为"文件里有非组件导出"整块
 * 失效（改一行文案就重挂整个面板）；而门禁也没法只读模型、不读 DOM。
 *
 * # 「位置」这一列为什么必须推导
 *
 * 手写的那一份会在下一次"把某条命令从菜单里拿掉"时静默变成谎言 —— 而这张表
 * 存在的全部理由就是"它说的是真的"。位置来自注册表自己的 `surfaces`。
 */

import type { MessageKey } from "../../../i18n/messages";
import {
    MIDI_EDIT_COMMANDS,
    midiCommandLabelKey,
    midiCommandSpec,
    type MidiCommandGroup,
    type MidiCommandSpec,
} from "./midiCommandSpecs";
import type { MidiMenuShortcuts } from "./midiMenuModel";

/** 没有绑定键位时的占位符（与表里的其它行同宽，视觉上不跳）。 */
export const MIDI_COMMAND_INDEX_NO_KEYS = "—";

/** 这条命令**在哪里**能找到。 */
export type MidiCommandIndexWhere = "menu" | "toolbar" | "both" | "keys";

/**
 * 分节顺序（用户的工作顺序：先编辑 → 再变换 → 再看 → 最后是入口位置）。
 *
 * 【为什么不直接遍历注册表的键】对象键序是"代码里写的顺序"，它随重构漂移；
 * 而索引的阅读顺序是一次**设计决定**，应当被写下来。
 */
export const MIDI_COMMAND_INDEX_GROUPS: readonly MidiCommandGroup[] = [
    "edit",
    "structure",
    "transform",
    "value",
    "property",
    "select",
    "view",
    "clip",
    "file",
    "pitchSource",
    "lane",
    "toolbar",
];

/**
 * 分组 → 词典键。
 *
 * 手写而不是把驼峰转下划线：`pitchSource` → `pitch_source` 这条规则一旦自动
 * 生成，改一个组名就会静默换掉一个词典键（而缺键的表现是界面上出现裸键名）。
 */
/** 词典查询（与 `MidiText` 的 `t` 同一个签名；本表不需要 `tVars`）。 */
export type Translate = (key: MessageKey) => string;

const GROUP_LABEL_KEYS: Record<MidiCommandGroup, MessageKey> = {
    edit: "midi_command_group_edit",
    structure: "midi_command_group_structure",
    transform: "midi_command_group_transform",
    value: "midi_command_group_value",
    property: "midi_command_group_property",
    select: "midi_command_group_select",
    view: "midi_command_group_view",
    clip: "midi_command_group_clip",
    file: "midi_command_group_file",
    pitchSource: "midi_command_group_pitch_source",
    lane: "midi_command_group_lane",
    toolbar: "midi_command_group_toolbar",
};

/**
 * 一条命令出现在哪儿。
 *
 * `toolbarOverflow` 是工具条「⋯」里的那一项，其余都是右键菜单 —— 因此"有菜单
 * 表面"= 至少一个非 `toolbarOverflow` 的 surface。两者都没有 ⇒ 只能靠键位。
 */
export function midiCommandIndexWhere(spec: MidiCommandSpec): MidiCommandIndexWhere {
    let menu = false;
    let toolbar = false;
    for (const surface of spec.surfaces) {
        if (surface === "toolbarOverflow") toolbar = true;
        else menu = true;
    }
    if (menu && toolbar) return "both";
    if (toolbar) return "toolbar";
    if (menu) return "menu";
    return "keys";
}

const WHERE_LABEL_KEYS: Record<MidiCommandIndexWhere, MessageKey> = {
    menu: "midi_command_where_menu",
    toolbar: "midi_command_where_toolbar",
    both: "midi_command_where_both",
    keys: "midi_command_where_keys",
};

export interface MidiCommandIndexRow {
    readonly command: string;
    readonly label: string;
    /** 当前生效的键位；`null` = 没有绑定。 */
    readonly keys: string | null;
    readonly where: MidiCommandIndexWhere;
    /** 「位置」列的文案。 */
    readonly whereLabel: string;
}

export interface MidiCommandIndexSection {
    readonly group: MidiCommandGroup;
    readonly label: string;
    readonly rows: readonly MidiCommandIndexRow[];
}

/**
 * 索引的全部行，按 {@link MIDI_COMMAND_INDEX_GROUPS} 分节。
 *
 * 【为什么是纯函数】"列不全"是这张表上一版的真实缺陷（`eventList` 出现了、
 * 十二条工具条命令没有）。把它做成纯函数之后，测试可以直接断言"行数 = 命令数"，
 * 而不是靠人去数 DOM。
 *
 * @param labels 当前生效的绑定（`command → "Ctrl+Q"`）。
 */
export function midiCommandIndexSections(
    labels: MidiMenuShortcuts,
    t: Translate,
): readonly MidiCommandIndexSection[] {
    const byGroup = new Map<MidiCommandGroup, MidiCommandIndexRow[]>();
    for (const command of MIDI_EDIT_COMMANDS) {
        const spec = midiCommandSpec(command);
        const where = midiCommandIndexWhere(spec);
        const rows = byGroup.get(spec.group) ?? [];
        rows.push({
            command,
            label: t(midiCommandLabelKey(command)),
            keys: labels[command] || null,
            where,
            whereLabel: t(WHERE_LABEL_KEYS[where]),
        });
        byGroup.set(spec.group, rows);
    }
    const sections: MidiCommandIndexSection[] = [];
    for (const group of MIDI_COMMAND_INDEX_GROUPS) {
        const rows = byGroup.get(group);
        if (!rows || rows.length === 0) continue;
        // 按用户看到的文字排序（命令名是给代码看的）。
        rows.sort((a, b) => a.label.localeCompare(b.label));
        sections.push({ group, label: t(GROUP_LABEL_KEYS[group]), rows });
    }
    return sections;
}
