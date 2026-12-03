/**
 * 菜单栏「编辑 ▸ MIDI 音符」段：**由同一棵菜单树生成**（不变量 I16）。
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
 * 【为什么与右键菜单共用 `midiMenuTree`】层级是同一件事：同一个命令在右键菜单里
 * 属于 `Transform`，在菜单栏里也必须在 `Transform`。两份构建器就会漂移 ——
 * 而"漂移"正是这一轮要消灭的形态。
 *
 * 【菜单栏拿到的是什么状态】只有汇总（选中数 / 剪贴板数 / 播放头在不在片段内），
 * 没有"音符表长度"与"是否混着不同音高"。因此 `noteCount` 传 `null`：
 * 与"有没有对象"有关的判断在菜单栏里不成立 —— 宁可让一条命令点下去静默不动，
 * 也不要因为读不到总数而永远灰着。
 */
import type { MidiEditorUiState } from "../../../features/session/sessionSlice/types";
import type { MessageKey } from "../../../i18n/messages";
import {
    midiCommandLabelKey,
    midiCommandSpec,
    type MidiCommandState,
    type MidiEditCommand,
    type MidiMenuShortcuts,
} from "./midiCommandSpecs";
import { midiMenuTree, type MidiMenuNode } from "./midiMenuModel";

export { MIDI_MENU_BAR_EXCLUDED } from "./midiCommandSpecs";

/** 一条菜单栏条目（容器条目没有 `command`，只有 `items`）。 */
export interface MidiMenuBarEntry {
    readonly key: string;
    readonly label: string;
    readonly command?: MidiEditCommand;
    readonly shortcut?: string;
    readonly disabled?: boolean;
    readonly separatorBefore?: boolean;
    /** 分组标题行（不可选中、不参与键盘导航）。 */
    readonly heading?: boolean;
    readonly items?: readonly MidiMenuBarEntry[];
}

/** 菜单栏段的输入。 */
export interface MidiMenuBarInput {
    readonly ui: MidiEditorUiState;
    readonly shortcuts: MidiMenuShortcuts;
    readonly t: (key: MessageKey) => string;
    /** 带插值的翻译（标题行"已选 {n} 枚音符"）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}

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
            // 菜单栏只在有 MIDI 面板且可写时出现；它拿不到"有没有 clip"，取乐观值。
            canShowInfo: true,
            canExtractPitchReference: true,
        },
        selectionCount: ui.selectionCount,
        noteCount: null,
        clipboardCount: ui.clipboardCount,
        playheadInClip: ui.playheadInClip,
        selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
        single: null,
        // 菜单栏只知道汇总计数（见 MidiCommandState.noteCount 的说明）：没有选区
        // 详情，因此"共同值"也拿不到。
        common: null,
        // 菜单栏命令派发给**当前活跃面板**，由面板自己的模型拒绝不能做的事；
        // 这里不预判片段形状（否则会与面板的真实状态分叉）。
        itemResizable: true,
        role: "midi_take",
        view: { ghostNotes: false, showMidiLayer: false },
        midiSnapEnabled: true,
        midiGrid: "1/16",
        t,
    };
}

/** 树 → 菜单栏条目（递归）。 */
function toEntries(
    nodes: readonly MidiMenuNode[],
    state: MidiCommandState,
    input: MidiMenuBarInput,
): MidiMenuBarEntry[] {
    const { shortcuts, t, tVars } = input;
    const out: MidiMenuBarEntry[] = [];
    for (const node of nodes) {
        if (node.kind === "heading") {
            out.push({
                key: "heading:" + node.labelKey,
                label: tVars(node.labelKey, node.vars),
                heading: true,
                separatorBefore: node.separatorBefore,
            });
            continue;
        }
        if (node.kind === "command") {
            const spec = midiCommandSpec(node.command);
            out.push({
                key: node.command,
                label: t(midiCommandLabelKey(node.command, "menuBar")),
                command: node.command,
                shortcut:
                    spec.shortcutSurfaces && !spec.shortcutSurfaces.includes("menuBar")
                        ? undefined
                        : shortcuts[node.command],
                disabled: spec.disabled ? spec.disabled(state, "menuBar") : false,
                separatorBefore: node.separatorBefore,
            });
            continue;
        }
        if (node.kind === "values") {
            /*
             * 值域子菜单（16 个通道）**也要进菜单栏**（F-16）："选中一批音符改通道"
             * 正是菜单栏最典型的场景 —— 右键菜单要求先指中一枚音符。
             */
            const spec = midiCommandSpec(node.command);
            out.push({
                key: node.command,
                label: t(node.labelKey),
                command: node.command,
                disabled: spec.disabled ? spec.disabled(state, "menuBar") : false,
                separatorBefore: node.separatorBefore,
                items: node.values.map((value) => ({
                    key: "channel-" + String(value),
                    label: String(value + 1),
                    disabled: spec.disabled ? spec.disabled(state, "menuBar") : false,
                    separatorBefore: false,
                })),
            });
            continue;
        }
        const items = toEntries(node.members, state, input);
        if (items.length === 0) continue;
        out.push({
            key: node.submenu,
            label: t(node.labelKey),
            items,
            separatorBefore: node.separatorBefore,
        });
    }
    return out;
}

/**
 * 构建菜单栏段。
 *
 * 只读形态下**整段消失**（与画布右键菜单同一条纪律：能力不可用 ⇒ 不渲染，
 * 而不是灰一片）。
 */
export function midiMenuBarEntries(input: MidiMenuBarInput): MidiMenuBarEntry[] {
    const { ui, t } = input;
    if (!ui.active || !ui.canWrite) return [];
    const state = menuBarState(ui, t);
    return toEntries(midiMenuTree("menuBar", state), state, input);
}
