/**
 * 「这条命令**在哪里**能找到」的唯一推导，以及分组次序。
 *
 * # 为什么它必须推导
 *
 * 手写的那一份会在下一次"把某条命令从菜单里拿掉"时静默变成谎言 —— 而这张表
 * 存在的全部理由就是"它说的是真的"。位置来自注册表自己的 `surfaces`。
 *
 * # 为什么它还留在这个文件里（而不是并进命令带）
 *
 * 它回答的问题与渲染目标无关：菜单、命令带、将来的帮助页都要同一列。把它写进
 * 命令带会让"位置"变成那个组件的私有知识，而下一处需要它的地方只能抄一遍。
 */

import type { MessageKey } from "../../../i18n/messages";
import { type MidiCommandGroup, type MidiCommandSpec } from "./midiCommandSpecs";

/**
 * 这条命令**在哪里**能找到。
 *
 * `widget` = 常驻控件的菜单（源选择器 / 行栈按钮 / 通道按钮 / 设置按钮 /
 * 控制器行头部）。它与 `menu` 必须分开：用户读到「右键菜单」会去画布上点右键，
 * 而那一族命令从来不在画布菜单里。
 */
export type MidiCommandIndexWhere = "menu" | "toolbar" | "widget" | "both" | "keys";

/**
 * 分组次序（用户的工作顺序：先编辑 → 再变换 → 再看 → 最后是入口位置）。
 *
 * 【为什么不直接遍历注册表的键】对象键序是"代码里写的顺序"，它随重构漂移；
 * 而列表的阅读顺序是一次**设计决定**，应当被写下来。命令带的分节顺序也读它 ——
 * 一份次序，两个渲染目标。
 */
export const MIDI_COMMAND_GROUP_ORDER: readonly MidiCommandGroup[] = [
    "edit",
    "structure",
    "transform",
    "value",
    "property",
    "select",
    "view",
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
const GROUP_LABEL_KEYS: Record<MidiCommandGroup, MessageKey> = {
    edit: "midi_command_group_edit",
    structure: "midi_command_group_structure",
    transform: "midi_command_group_transform",
    value: "midi_command_group_value",
    property: "midi_command_group_property",
    select: "midi_command_group_select",
    view: "midi_command_group_view",
    file: "midi_command_group_file",
    pitchSource: "midi_command_group_pitch_source",
    lane: "midi_command_group_lane",
    toolbar: "midi_command_group_toolbar",
};

/** 词典查询（与 `MidiText` 的 `t` 同一个签名；本表不需要 `tVars`）。 */
export type Translate = (key: MessageKey) => string;

/** 一个分组在词典里的名字。 */
export function midiCommandGroupLabelKey(group: MidiCommandGroup): MessageKey {
    return GROUP_LABEL_KEYS[group];
}

/** 一个分组在词典里的名字（已翻译）。 */
export function midiCommandGroupLabel(group: MidiCommandGroup, t: Translate): string {
    return t(midiCommandGroupLabelKey(group));
}

/**
 * 一条命令出现在哪儿。
 *
 * `toolbarOverflow` 是工具条「⋯」里的那一项，其余都是右键菜单 —— 因此"有菜单
 * 表面"= 至少一个非 `toolbarOverflow` 的 surface。两者都没有 ⇒ 只能靠键位。
 */
export function midiCommandWhere(spec: MidiCommandSpec): MidiCommandIndexWhere {
    const kinds = new Set<MidiCommandIndexWhere>();
    for (const surface of spec.surfaces) {
        if (surface === "toolbarOverflow") kinds.add("toolbar");
        else if (surface === "handwrittenMenu") kinds.add("widget");
        else kinds.add("menu");
    }
    /*
     * 【为什么是"三类里出现几类"而不是三个布尔】布尔三件套的判据要写七种组合，
     * 而其中五种在今天就存在；漏掉一种的表现是「位置」列说「右键菜单」，而那条
     * 命令其实只在控件里。集合的基数让组合数量不再是判据的一部分。
     */
    if (kinds.size > 1) return "both";
    const [only] = [...kinds];
    return only ?? "keys";
}

const WHERE_LABEL_KEYS: Record<MidiCommandIndexWhere, MessageKey> = {
    menu: "midi_command_where_menu",
    toolbar: "midi_command_where_toolbar",
    widget: "midi_command_where_widget",
    both: "midi_command_where_both",
    keys: "midi_command_where_keys",
};

/** 「位置」列的文案（已翻译）。 */
export function midiCommandWhereLabel(where: MidiCommandIndexWhere, t: Translate): string {
    return t(WHERE_LABEL_KEYS[where]);
}
