/**
 * 控制器行的**右键菜单**（纯数据）。
 *
 * # 为什么必须有
 *
 * 力度行与控制器行此前没有 `onContextMenu`：右键落到 WebView 的默认菜单上
 * （"重新加载 / 检查元素 / 另存为"）。在一个 DAW 里对着一根力度柱右键，弹出的是
 * 浏览器的菜单 —— 那不只是缺功能，是**暴露了宿主**。
 *
 * # 为什么是纯数据
 *
 * 可见性与禁用条件必须能在 node 里断言：只读 take 不该出现任何写入项；空白的
 * "在此插入点"只在控制器行有意义（力度行没有"插入"这个概念，只有音符）。
 *
 * # 与音符菜单共用同一个渲染器
 *
 * 条目类型就是共享的 `AppMenuItemSpec`，渲染走 `MidiEditorMenu`。两套菜单 chrome
 * 会让右键在画布上和在 lane 上长得不一样。
 */
import type { MessageKey } from "../../../i18n/messages";
import type { AppMenuItemSpec } from "../../../ui/Menu";
import { collapseMenuSeparators } from "../../../ui/menuSpecs";
import type { MidiEditCommand } from "./midiMenuModel";

/** 右键落在哪里。 */
export type MidiLaneMenuSurface =
    "velocity-bar" | "velocity-empty" | "expression-point" | "expression-empty";

export interface MidiLaneMenuInput {
    readonly surface: MidiLaneMenuSurface;
    readonly t: (key: MessageKey) => string;
    /** 能否写回（宿主能力位）。 */
    readonly canWrite: boolean;
    /** 控制器行是否因往返能力受限而只读。 */
    readonly laneReadonly: boolean;
    /** 当前选中的音符数（力度菜单用）。 */
    readonly selectionCount: number;
    /** 命中的柱/点的当前值（`null` = 没命中）。 */
    readonly pointValue: number | null;
    /** 命中的力度柱是否整组静音（决定"取消静音 / 静音"）。 */
    readonly muted: boolean | null;
    /** 选中一条命令时的派发入口（菜单关闭由调用方负责）。 */
    readonly onCommand: (command: MidiEditCommand, payload?: string | number) => void;
}

/** 力度行常见的几档力度值（与 DAW 的右键"设为…"同一组档位）。 */
export const MIDI_VELOCITY_PRESETS: readonly number[] = [32, 64, 100, 127];

/** 打开菜单那一刻的上下文（命令层读它，见 `laneMenuRef`）。 */
export interface MidiLaneMenuContext {
    /** 哪一行：命令要按这条行的源 / 通道去写事件（行栈里可能同时有 CC11 与弯音）。 */
    readonly laneId: string;
    readonly surface: MidiLaneMenuSurface;
    readonly barIndices: readonly number[];
    readonly pointIndex: number;
    readonly timeSec: number;
    readonly value: number;
    readonly muted: boolean;
}

/** 这条 lane 当前是否可写（能力位 + 往返能力，两者都满足才写）。 */
function writable(input: MidiLaneMenuInput): boolean {
    return input.canWrite && !input.laneReadonly;
}

/**
 * 构造控制器行的右键菜单。
 *
 * 分隔线的收敛交给共享的 `collapseMenuSeparators`（与音符菜单同一条路径）。
 */
export function buildMidiLaneMenu(input: MidiLaneMenuInput): AppMenuItemSpec[] {
    return collapseMenuSeparators(laneItems(input));
}

/** 每个表面各自的一组条目（顺序即语义：先做那件事，再做它旁边的）。 */
function laneItems(input: MidiLaneMenuInput): AppMenuItemSpec[] {
    const { onCommand, t } = input;
    const onBar = input.surface === "velocity-bar";
    const onPoint = input.surface === "expression-point";
    const items: AppMenuItemSpec[] = [];

    if (onBar) {
        items.push(
            {
                key: "lane-set-velocity",
                label: t("midi_lane_set_velocity"),
                items: MIDI_VELOCITY_PRESETS.map((value) => ({
                    key: "lane-velocity-" + String(value),
                    label: String(value),
                    radio: true,
                    checked: input.pointValue != null && Math.round(input.pointValue) === value,
                    disabled: !writable(input),
                    onSelect: () => onCommand("laneSetVelocity", value),
                })),
            },
            {
                key: "lane-mute",
                label: input.muted ? t("midi_lane_unmute") : t("midi_lane_mute"),
                onSelect: () => onCommand("laneMuteNotes"),
                disabled: !writable(input),
            },
            {
                key: "lane-select",
                label: t("midi_lane_select_notes"),
                onSelect: () => onCommand("laneSelectNotes"),
                separatorBefore: true,
            },
            {
                key: "lane-delete",
                label: t("midi_lane_delete_notes"),
                onSelect: () => onCommand("laneDeleteNotes"),
                danger: true,
                disabled: !writable(input),
            },
        );
        return items;
    }

    if (onPoint) {
        items.push(
            {
                key: "lane-delete-point",
                label: t("midi_lane_delete_point"),
                onSelect: () => onCommand("laneDeletePoint"),
                danger: true,
                disabled: !writable(input),
            },
            {
                key: "lane-snap-point",
                label: t("midi_lane_snap_point"),
                onSelect: () => onCommand("laneSnapPoint"),
                separatorBefore: true,
                disabled: !writable(input),
            },
            {
                key: "lane-clear",
                label: t("midi_lane_clear_controller"),
                onSelect: () => onCommand("laneClearController"),
                danger: true,
                separatorBefore: true,
                disabled: !writable(input),
            },
        );
        return items;
    }

    /*
     * 力度行的空白：**没有**"插入点"这个概念（力度属于音符，不能凭空存在）。
     * 只给选择与批量入口，避免用户点了"在此插入"却发现什么都不会发生。
     */
    if (input.surface === "velocity-empty") {
        items.push(
            {
                key: "lane-select-all",
                label: t("midi_lane_select_all"),
                onSelect: () => onCommand("laneSelectAllNotes"),
            },
            {
                key: "lane-delete",
                label: t("midi_lane_delete_notes"),
                onSelect: () => onCommand("laneDeleteNotes"),
                danger: true,
                separatorBefore: true,
                disabled: !writable(input) || input.selectionCount === 0,
            },
        );
        return items;
    }

    // 控制器行空白：插入点 / 全选 / 清空。
    items.push(
        {
            key: "lane-insert-point",
            label: t("midi_lane_insert_point"),
            onSelect: () => onCommand("laneInsertPoint"),
            disabled: !writable(input),
        },
        {
            key: "lane-select-all",
            label: t("midi_lane_select_all"),
            onSelect: () => onCommand("laneSelectAllNotes"),
            separatorBefore: true,
        },
        {
            key: "lane-clear",
            label: t("midi_lane_clear_controller"),
            onSelect: () => onCommand("laneClearController"),
            danger: true,
            disabled: !writable(input),
        },
    );
    return items;
}
