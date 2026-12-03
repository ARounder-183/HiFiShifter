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
    /**
     * 勾选态。
     *
     * 【为什么菜单栏也要它】"作为音高来源""静音音符""填充间隙"都是**开关**：
     * 不显示勾，用户点一次不知道自己是打开了还是关上了 —— 而菜单栏正是这些
     * 开关唯一的常驻入口（右键菜单要求先指中一枚音符）。
     */
    readonly checked?: boolean;
    /** 值域单选（通道 / 力度档 / 控制器值）。 */
    readonly radio?: boolean;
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
            canChangePitchSource: true,
            /*
             * 菜单栏读不到"现在是不是插件形态"（那是宿主能力位，不在发布的状态里）。
             * 取乐观值：若这条命令在插件里其实不可用，点下去由面板的命令层拒绝 ——
             * 菜单栏不替面板猜能力。
             */
            canMuteOthers: true,
            // 菜单栏只在有 MIDI 面板且可写时出现；它拿不到"有没有 clip"，取乐观值。
            canShowInfo: true,
            canBakePitchSource: true,
        },
        selectionCount: ui.selectionCount,
        noteCount: ui.noteCount,
        clipboardCount: ui.clipboardCount,
        playheadInClip: ui.playheadInClip,
        /*
         * 【这些不再是常量】它们曾经被写死（`itemResizable: true`、`common: null`、
         * `role: "midi_take"`），于是三条可推演的谎话：
         *
         * 1. 音高参考片段上"MIDI Take"那一项永远打着勾；
         * 2. 倒放 / Loop 片段上"收口到内容"永远可点，点下去静默不动；
         * 3. 全选并静音之后"静音音符"没有勾 —— 用户再点一次，把它**取消**。
         *
         * 现在面板把这三件事一起发布过来（见 `MidiEditorPanel`）。
         */
        selectionMixed: ui.selectionMixed,
        single: null,
        common: ui.common,
        itemResizable: ui.itemResizable,
        pitchSource: ui.pitchSource,
        pitchSourceOptions: ui.pitchSourceOptions,
        selectionChannels: ui.selectionChannels,
        view: ui.view,
        midiSnapEnabled: ui.midiSnapEnabled,
        midiGrid: ui.midiGrid,
        // 菜单栏没有"控制器行命中的值"这回事。
        laneValue: null,
        laneBend: false,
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
                checked: spec.checked ? spec.checked(state) : undefined,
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
                    // 值域标签读节点自己的偏移（通道从 1 起，控制器值从 0 起）。
                    label: String(value + node.labelOffset),
                    disabled: spec.disabled ? spec.disabled(state, "menuBar") : false,
                    checked: node.checkedValue === value,
                    radio: true,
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
 * 【只读形态下整段**不再**消失（F-05）】"选择 / 缩放 / 复制 MIDI / 信息"都是读
 * 操作，只读 take 上它们照样能做。写入类命令靠各自的 `visible: writeOnly` 消失
 * （注册表已有的机制），而不是让整段消失 —— 那会让两个表面（右键菜单 / 菜单栏）
 * 对"只读"给出**相反**的答案。
 *
 * 段出现的条件因此只剩一条：`ui.active`（焦点在 MIDI 面板）。
 */
export function midiMenuBarEntries(input: MidiMenuBarInput): MidiMenuBarEntry[] {
    const { ui, t, tVars } = input;
    if (!ui.active) return [];
    const state = menuBarState(ui, t);
    return toEntries(midiMenuTree("menuBar", { ...state, tVars }), state, input);
}
