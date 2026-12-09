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
 * 东西：让位的控件（网格、吸附、行栈、试听…）与**没有别处可去的命令**（复制 MIDI /
 * 导出 / 在宿主编辑器里打开 / 片段信息）。后一类是注册表缺家，却在这里被当成了家
 * —— 于是"这条命令到底在哪"只能靠通读工具条的 JSX 回答。
 *
 * # 为什么它必须是一个纯函数
 *
 * 让位菜单是**数据**：顺序、分组、勾选态、禁用态。把它留在组件的 `useMemo` 里，
 * "里面有没有命令"这件事就只能靠读源码判断；抽出来之后，测试可以直接拿
 * `MIDI_OVERFLOW_CONTROL_KEYS` 逐项比对（见 `midiOverflowMenu.test.ts`）。
 *
 * # 为什么子菜单的内容是注入的
 *
 * 网格 / 默认长度 / 内容长度 / 行栈 / 音高来源 / 通道六个盒子各有自己的构建器
 * （`buildTakeLengthMenu` / `buildMidiLaneStackMenu` / `midiSubmenuEntries`…）。
 * 在这里再拼一遍就等于给每个盒子写第二份成员清单 —— 而"两份清单"正是本项目反复
 * 踩过的那个坑。这里只回答"先摆哪个盒子"。
 */
import type { GridSize } from "../../../features/session/sessionTypes";
import { MIDI_GRID_SIZE_CHOICES } from "../../../features/midiEditor/settings";
import type { MessageKey } from "../../../i18n/messages";
import type { AppMenuItemSpec } from "../../../ui/Menu";
import { buildTakeLengthMenu } from "./takeLengthMenu";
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
    "take-length",
    "snap",
    // 循环开关（I307）：与吸附同档让位 —— 它也是"偶尔调一次"的开关。
    "loop",
    "lane",
    "lane-stack",
    "pitch-source",
    "preview",
    "preview-settings",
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
     * 命令分发：内容长度的三条落点由 `buildTakeLengthMenu` 直接写成命令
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
    /** 循环有没有意义（片段比内容长）。 */
    readonly loopAvailable: boolean;
    readonly previewEnabled: boolean;
    /** 行按钮的读数（"控制器行 · CC 11"之类）。 */
    readonly laneLabel: string;
    readonly laneVisible: boolean;
    /** 内容末端（秒）：决定「收口到内容」能不能点。 */
    readonly contentEndSec: number;
    /** 选中音符的末端；`null` = 没有选中。 */
    readonly selectionEndSec: number | null;
    /** 内容长度可写（只读 take 时「编辑…」禁用）。 */
    readonly takeLengthWritable: boolean;
    readonly laneStackItems: readonly AppMenuItemSpec[];
    readonly pitchSourceItems: readonly AppMenuItemSpec[];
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
        /*
         * 内容长度：字段在档位 6 让位，这里必须仍然可达（I83）。
         *
         * 【为什么是子菜单而不是四条平铺】前三条是"把长度对齐到某个东西"，最后一条
         * 是"我要自己填一个数"—— 它们是同一个量的四种操作，平铺会把「⋯」拉长到
         * 需要滚动。
         */
        {
            key: "take-length",
            label: t("midi_take_length"),
            items: buildTakeLengthMenu({
                t,
                contentEndSec: args.contentEndSec,
                selectionEndSec: args.selectionEndSec,
                // 播放头不传：工具条只拿得到 render 时刻的镜像（见 takeLengthMenu 头注）。
                runCommand: actions.runCommand,
            }),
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
            disabled: !args.loopAvailable,
            hint: args.loopAvailable ? undefined : t("midi_loop_unavailable"),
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
        /*
         * 音高来源盒子：与按钮右键**同一份条目**（`midiSubmenuEntries`）。
         * 让位之后仍然可达，而且不会出现"菜单里的规则与按钮报告的不一样"。
         */
        {
            key: "pitch-source",
            label: t("midi_pitch_source"),
            separatorBefore: true,
            items: [...args.pitchSourceItems],
        },
        {
            key: "preview",
            label: t("midi_preview_toggle"),
            checked: args.previewEnabled,
            separatorBefore: true,
            onSelect: actions.togglePreview,
        },
        {
            key: "preview-settings",
            label: t("midi_preview_settings"),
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
