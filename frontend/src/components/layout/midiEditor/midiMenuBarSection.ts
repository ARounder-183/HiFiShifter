/**
 * 菜单栏「编辑 ▸ MIDI 音符」段：**由命令注册表生成**。
 *
 * 【为什么必须有这一段】本项目的明文约定是「高频上按钮、低频进右键菜单与**全局
 * 菜单栏**」。MIDI 编辑此前只有画布右键菜单：用户想量化三个音符，必须先右键
 * **点中一个音符** —— 而"我已经选好了，现在要处理它们"是菜单栏最典型的场景。
 *
 * 【为什么不再手写一份清单】这一段曾经是注册表的第三份副本，还要配一张
 * `MIDI_MENU_BAR_EXCLUDED` 豁免表来解释"为什么这条没进来"。现在两者都由
 * `MIDI_COMMANDS` 生成：进了菜单栏的命令自动出现，没进的命令**必须**在注册表里
 * 写 `menuBarExcludedReason`，否则门禁失败。
 *
 * 【菜单栏拿到的是什么状态】只有汇总（选中数 / 剪贴板数 / 播放头在不在片段内），
 * 没有"音符表长度"与"是否混着不同音高"。因此 `noteCount` 传 `null`：
 * 与"有没有对象"有关的判断在菜单栏里不成立 —— 宁可让一条命令点下去静默不动，
 * 也不要因为读不到总数而永远灰着。
 */
import type { MidiEditorUiState } from "../../../features/session/sessionSlice/types";
import type { MessageKey } from "../../../i18n/messages";
import {
    MIDI_EDIT_COMMANDS,
    midiCommandSpec,
    type MidiCommandGroup,
    type MidiCommandState,
    type MidiEditCommand,
    type MidiMenuShortcuts,
} from "./midiCommandSpecs";

export { MIDI_MENU_BAR_EXCLUDED } from "./midiCommandSpecs";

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
 * 菜单栏的组序。
 *
 * 【为什么与音符右键菜单不同】菜单栏是"我已经选好了，现在处理它们"的地方：
 * 参数变换（量化 / 移调 / 连奏）比结构调整（分割 / 合并）更高频，所以排在前面。
 */
const MENU_BAR_GROUP_ORDER: readonly MidiCommandGroup[] = [
    "edit",
    "transform",
    "structure",
    "value",
    "property",
    "select",
    "view",
];

/**
 * 把菜单栏的汇总状态补成命令状态。
 *
 * 【为什么这些字段是常量】菜单栏拿不到它们：`single`（单枚音符的字段）、
 * `selectionMixed`（是否混着不同音高 / 通道）、`view`（鬼影开关）、
 * `role`（片段角色）、`midiSnapEnabled` / `midiGrid`（工具条控件）。
 * 凡是"不知道"的，一律取"不会因此禁用或勾选"的值 —— 菜单栏不替面板猜。
 */
function menuBarState(ui: MidiEditorUiState, t: (key: MessageKey) => string): MidiCommandState {
    return {
        canWrite: ui.canWrite,
        caps: {
            canWrite: ui.canWrite,
            canCopyMidi: true,
            canExportMidi: true,
            canOpenHostEditor: false,
            canChangeRole: true,
        },
        selectionCount: ui.selectionCount,
        noteCount: null,
        clipboardCount: ui.clipboardCount,
        playheadInClip: ui.playheadInClip,
        selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
        single: null,
        role: "midi_take",
        view: { ghostNotes: false, showMidiLayer: false },
        midiSnapEnabled: true,
        midiGrid: "1/16",
        t,
    };
}

/**
 * 构建菜单栏段。
 *
 * 只读形态下**整段消失**（与画布右键菜单同一条纪律：能力不可用 ⇒ 不渲染，
 * 而不是灰一片）。
 */
export function midiMenuBarEntries(input: MidiMenuBarInput): MidiMenuBarEntry[] {
    const { ui, shortcuts, t } = input;
    if (!ui.active || !ui.canWrite) return [];
    const state = menuBarState(ui, t);
    const entries: MidiMenuBarEntry[] = [];
    for (const group of MENU_BAR_GROUP_ORDER) {
        const before = entries.length;
        for (const command of MIDI_EDIT_COMMANDS) {
            const spec = midiCommandSpec(command);
            if (spec.group !== group) continue;
            if (!spec.surfaces.includes("menuBar")) continue;
            if (spec.visible && !spec.visible(state)) continue;
            entries.push({
                key: command,
                label: t(spec.labelKey),
                command,
                shortcut: shortcuts[command],
                disabled: spec.disabled ? spec.disabled(state, "menuBar") : false,
            });
        }
        // 组与组之间一条分隔线（第一组不带，MenuBar 自己会给段首加线）。
        if (entries.length > before && before > 0) {
            entries[before] = { ...entries[before]!, separatorBefore: true };
        }
    }
    return entries;
}
