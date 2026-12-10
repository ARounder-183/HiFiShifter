/**
 * 工具条「⋯」的内容：**被收走的控件各自的菜单形态**。
 *
 * # 判据（I128）
 *
 * 里面**每一项**都必须是"在工具条上有一个控件、但在这一档让位了"的那个控件形态。
 * 命令**不进这里** —— 命令的家是右键菜单（音符 / 空白 / 控制器行 / 琴键）与
 * 命令索引对话框。
 *
 * 【为什么这条判据值得写下来】它此前是一张 16 项的手写清单，混着两类完全不同的
 * 东西：让位的控件（网格、吸附、行栈、监听…）与**没有别处可去的命令**（复制 MIDI /
 * 导出 / 在宿主编辑器里打开 / 片段信息）。后一类是注册表缺家，却在这里被当成了家
 * —— 于是"这条命令到底在哪"只能靠通读工具条的 JSX 回答。
 *
 * 【内容长度与音高来源为什么不在表里】它们是**检查器**的字段（片段页 / 来源页），
 * 不再是工具条控件 —— 一个数一个字段，一个直接操作（标尺手柄）。让位菜单只收
 * "在工具条上有一个控件、但在这一档让位了"的东西。
 *
 * # 为什么它必须是一个纯函数
 *
 * 让位菜单是**数据**：顺序、分组、勾选态、禁用态。把它留在组件的 `useMemo` 里，
 * "里面有没有命令"这件事就只能靠读源码判断；抽出来之后，测试可以直接拿
 * `MIDI_OVERFLOW_CONTROL_KEYS` 逐项比对（见 `midiOverflowMenu.test.ts`）。
 *
 * # 为什么子菜单的内容是注入的
 *
 * 网格 / 默认长度 / 行栈 / 通道四个盒子各有自己的构建器
 * （`buildMidiLaneStackMenu` / `midiSubmenuEntries`…）。
 * 在这里再拼一遍就等于给每个盒子写第二份成员清单 —— 而"两份清单"正是本项目反复
 * 踩过的那个坑。这里只回答"先摆哪个盒子"。
 */
import type { GridSize } from "../../../features/session/sessionTypes";
import { MIDI_GRID_SIZE_CHOICES } from "../../../features/midiEditor/settings";
import type { MessageKey } from "../../../i18n/messages";
import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MidiRunCommand } from "./midiCommandSpecs";

/**
 * 「⋯」里允许出现的条目（**全部是控件形态**）。
 *
 * 【它是什么】这是一张白名单，不是第二份清单：顺序与分组由 `buildMidiOverflowMenu`
 * 决定，这里只回答"允许有哪些"。测试断言两者**逐一相等** —— 加一项新控件必须
 * 同时改这里，于是"顺手把一条命令塞进溢出"会在测试里红。
 */
export const MIDI_OVERFLOW_CONTROL_KEYS = [
    "locate",
    "grid",
    "noteLength",
    "snap",
    // 循环开关（I307）：与吸附同档让位 —— 它也是"偶尔调一次"的开关。
    "loop",
    "lane",
    "lane-stack",
    "monitor",
    "monitor-settings",
    "channels",
    "settings",
] as const;

export type MidiOverflowControlKey = (typeof MIDI_OVERFLOW_CONTROL_KEYS)[number];

/** 每一项真正要做的事（全部是"那个控件的左键动作"）。 */
export interface MidiOverflowActions {
    readonly locate: () => void;
    readonly setGrid: (value: GridSize) => void;
    readonly setNoteLength: (value: GridSize) => void;
    /**
     * 命令分发：网格 / 默认长度 / 行栈由这里写成命令
     * （见 `takeLengthMenu` 头注）。
     */
    readonly runCommand: MidiRunCommand;
    readonly toggleSnap: () => void;
    readonly toggleLoop: () => void;
    readonly toggleLane: () => void;
    readonly togglePreview: () => void;
    readonly openPreviewSettings: () => void;
    readonly openSettings: () => void;
}

export interface MidiOverflowMenuArgs {
    readonly t: (key: MessageKey) => string;
    readonly grid: GridSize;
    readonly followArrangeGrid: boolean;
    readonly noteLength: GridSize;
    readonly snapEnabled: boolean;
    readonly loopEnabled: boolean;
    readonly previewEnabled: boolean;
    /** 行按钮的读数（"控制器行 · CC 11"之类）。 */
    readonly laneLabel: string;
    readonly laneVisible: boolean;
    readonly laneStackItems: readonly AppMenuItemSpec[];
    readonly channelItems: readonly AppMenuItemSpec[];
    readonly actions: MidiOverflowActions;
}

export function buildMidiOverflowMenu(args: MidiOverflowMenuArgs): AppMenuItemSpec[] {
    const { t, actions } = args;
    return [
        {
            key: "locate",
            label: t("midi_transport_locate"),
            onSelect: actions.locate,
        },
        {
            key: "grid",
            label: t("midi_toolbar_grid"),
            separatorBefore: true,
            items: MIDI_GRID_SIZE_CHOICES.map((value) => ({
                key: "grid-" + value,
                label: value,
                radio: true,
                checked: args.grid === value,
                // 跟随时间轴网格时手改 MIDI 网格没有意义（它会被立刻覆盖）。
                disabled: args.followArrangeGrid,
                onSelect: () => actions.setGrid(value),
            })),
        },
        {
            key: "noteLength",
            label: t("midi_settings_note_length"),
            items: MIDI_GRID_SIZE_CHOICES.map((value) => ({
                key: "note-length-" + value,
                label: value,
                radio: true,
                checked: args.noteLength === value,
                onSelect: () => actions.setNoteLength(value),
            })),
        },
        {
            key: "snap",
            label: t("midi_snap"),
            checked: args.snapEnabled,
            onSelect: actions.toggleSnap,
        },
        {
            key: "loop",
            label: t("midi_loop"),
            checked: args.loopEnabled,
            onSelect: actions.toggleLoop,
        },
        {
            key: "lane",
            label: args.laneLabel,
            checked: args.laneVisible,
            separatorBefore: true,
            onSelect: actions.toggleLane,
        },
        { key: "lane-stack", label: t("midi_lane_menu"), items: [...args.laneStackItems] },
        {
            key: "monitor",
            label: t("midi_monitor_toggle"),
            checked: args.previewEnabled,
            separatorBefore: true,
            onSelect: actions.togglePreview,
        },
        {
            key: "monitor-settings",
            label: t("midi_monitor_settings"),
            onSelect: actions.openPreviewSettings,
        },
        {
            key: "channels",
            label: t("midi_channel_filter"),
            separatorBefore: true,
            items: [...args.channelItems],
        },
        {
            key: "settings",
            label: t("midi_settings"),
            separatorBefore: true,
            onSelect: actions.openSettings,
        },
    ];
}
