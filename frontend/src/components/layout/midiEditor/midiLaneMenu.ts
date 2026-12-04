/**
 * 控制器**行栈**菜单的纯数据。
 *
 * # 为什么一个构建函数、两种目标
 *
 * 同一个菜单有两个锚点：工具条上的行栈按钮（右键 = 增删）与每行左侧 56px 的标签
 * （= 改这一行的源 / 通道 / 删除）。两处各写一遍必然分叉（"工具条能加 CC 11、
 * 标签里没有"），而这类分叉在测试里看不出来 —— 它们都"能打开一个菜单"。
 *
 * 因此这里只有一份结构：`targetLaneId == null` 是工具条（增删 + 显隐），
 * 否则是某一行（改源 / 通道 / 删除）。
 *
 * # 为什么没有「隐藏」
 *
 * "隐藏"不是一条 lane，而是行栈的一个状态。它曾经作为单选组的第一项存在，于是
 * 用户要隐藏只能打开菜单点一次 —— 而工具条按钮的左键也只能用来打开菜单。
 * 显隐由按钮左键负责（见 `MidiEditorToolbar`），菜单里只有一行显式勾选项。
 *
 * # CC 清单为什么是 0–127 分四页
 *
 * 只列 1 / 7 / 11 / 64 等于替用户决定"你只会用这四个"。完整的 128 个控制器放进
 * 一层菜单会有 128 行（超过屏幕高度），因此按 32 个一页分成四组二级子菜单 ——
 * 与 DAW 的 CC 选择器同一种组织方式。
 *
 * # 只读标注
 *
 * 只在**往返能力位**为 `notesAndControllersOnly` 时出现：那条 take 含 sys_ex / meta，
 * 宿主写回会丢事件。可写时不该出现任何"只读"字样 —— 那会让用户以为功能没做。
 */
import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MessageKey } from "../../../i18n/messages";
import {
    MIDI_LANE_HEIGHT,
    MAX_MIDI_LANES,
    hasMidiLaneSource,
    midiLaneSourceEquals,
    type MidiLaneSource,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import type { ExpressionRoundTrip } from "../../../features/midiEditor/types";
import { MIDI_CHANNEL_INDICES } from "../../../features/midiEditor/channels";

/** 控制器分页（每页 32 个，闭区间）。 */
const MIDI_LANE_CC_PAGES: readonly { readonly from: number; readonly to: number }[] = [
    { from: 0, to: 31 },
    { from: 32, to: 63 },
    { from: 64, to: 95 },
    { from: 96, to: 127 },
];

/** 菜单输入。 */
export interface MidiLaneMenuInput {
    readonly lanes: readonly MidiLaneSpec[];
    readonly laneVisible: boolean;
    /** 往返能力位：决定菜单里有没有"只读"标注。 */
    readonly expressionRoundTrip: ExpressionRoundTrip;
    /** 目标行（左侧标签的菜单）；null = 工具条按钮（增删 + 显隐）。 */
    readonly targetLaneId: string | null;
    readonly t: (key: MessageKey) => string;
    /** 模板文案（CC 号、分页标签这类需要插值的）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}

/** 菜单动作（全部落到面板模型的 setter 上）。 */
export interface MidiLaneMenuActions {
    addLane(source: MidiLaneSource): void;
    removeLane(id: string): void;
    setLaneSource(id: string, source: MidiLaneSource): void;
    setLaneChannel(id: string, channel: number | null): void;
    setLaneVisible(visible: boolean): void;
    setLaneHeight(id: string, heightPx: number): void;
}

/**
 * 构建行栈菜单。
 *
 * 工具条：显隐 / 添加行 ▸ / 删除行 ▸
 * 标签：  数据源 ▸ / 通道 ▸ / 删除这一行
 */
export function buildMidiLaneStackMenu(
    input: MidiLaneMenuInput,
    actions: MidiLaneMenuActions,
): AppMenuItemSpec[] {
    const { lanes, t, tVars } = input;
    // 只在"写回会丢事件"时标注；可写时一个"只读"字样都不该出现。
    const readonlyHint =
        input.expressionRoundTrip === "notesAndControllersOnly"
            ? t("midi_lane_roundtrip_partial")
            : undefined;
    const full = lanes.length >= MAX_MIDI_LANES;
    const target =
        input.targetLaneId == null
            ? undefined
            : lanes.find((lane) => lane.id === input.targetLaneId);

    /** 一个源能不能加进行栈（满了 / 重复了都不行）。 */
    const canAdd = (source: MidiLaneSource): boolean => !full && !hasMidiLaneSource(lanes, source);

    /**
     * 改源时能不能选这个源：**别的行**已经有的不能再选。
     *
     * 【为什么不是一律可选】行栈里出现两条 CC11，用户会以为"一条是旧的"，而它们
     * 画的是同一份数据、改哪条都一样 —— 一个不可能被理解的界面状态。
     */
    const canReplace = (source: MidiLaneSource): boolean =>
        !lanes.some((lane) => lane.id !== target?.id && midiLaneSourceEquals(lane.source, source));

    /** 一串"选源"的条目（添加 / 改源共用，只有 onSelect 不同）。 */
    const sourceItems = (
        selected: MidiLaneSource | null,
        pick: (source: MidiLaneSource) => void,
        mode: "add" | "replace",
    ): AppMenuItemSpec[] => {
        const pickable = (source: MidiLaneSource): boolean =>
            mode === "add" ? canAdd(source) : canReplace(source);
        const ccPages: AppMenuItemSpec[] = MIDI_LANE_CC_PAGES.map((page) => ({
            key: "lane-cc-page-" + String(page.from),
            // 模板键：分页标签里有两个占位符，`replace` 链在五语系里都会漏一个。
            label: tVars("midi_lane_cc_page", { from: page.from, to: page.to }),
            items: Array.from({ length: page.to - page.from + 1 }, (_unused, offset) => {
                const controller = page.from + offset;
                const source: MidiLaneSource = { kind: "control_change", controller };
                return {
                    key: "lane-cc-" + String(controller),
                    label: tVars("midi_lane_cc", { n: controller }),
                    radio: true,
                    checked: selected != null && midiLaneSourceEquals(selected, source),
                    disabled: !pickable(source),
                    hint: pickable(source) ? readonlyHint : t("midi_lane_duplicate"),
                    onSelect: () => pick(source),
                };
            }),
        }));
        return [
            {
                key: "lane-source-velocity",
                label: t("midi_velocity_lane"),
                radio: true,
                checked: selected != null && selected.kind === "velocity",
                disabled: !pickable({ kind: "velocity" }),
                hint: pickable({ kind: "velocity" }) ? undefined : t("midi_lane_duplicate"),
                onSelect: () => pick({ kind: "velocity" }),
            },
            {
                key: "lane-source-pitch-bend",
                label: t("midi_expression_pitch_bend"),
                radio: true,
                checked: selected != null && selected.kind === "pitch_bend",
                disabled: !pickable({ kind: "pitch_bend" }),
                hint: pickable({ kind: "pitch_bend" }) ? readonlyHint : t("midi_lane_duplicate"),
                onSelect: () => pick({ kind: "pitch_bend" }),
            },
            {
                key: "lane-source-cc",
                label: t("midi_expression_cc"),
                separatorBefore: true,
                items: ccPages,
            },
        ];
    };

    if (target) {
        return [
            {
                key: "lane-source",
                label: t("midi_lane_source"),
                items: sourceItems(
                    target.source,
                    (source) => {
                        actions.setLaneSource(target.id, source);
                    },
                    "replace",
                ),
            },
            {
                key: "lane-channel",
                label: t("midi_lane_channel"),
                separatorBefore: true,
                items: [
                    {
                        key: "lane-channel-all",
                        label: t("midi_lane_all_channels"),
                        radio: true,
                        checked: target.channel == null,
                        onSelect: () => actions.setLaneChannel(target.id, null),
                    },
                    ...MIDI_CHANNEL_INDICES.map((channel) => ({
                        key: "lane-channel-" + String(channel),
                        label: String(channel + 1),
                        radio: true,
                        checked: target.channel === channel,
                        onSelect: () => actions.setLaneChannel(target.id, channel),
                    })),
                ],
            },
            {
                key: "lane-height",
                label: t("midi_lane_height"),
                separatorBefore: true,
                items: [
                    {
                        key: "lane-height-compact",
                        label: t("midi_lane_height_compact"),
                        radio: true,
                        checked: target.heightPx === MIDI_LANE_HEIGHT.compact,
                        onSelect: () => actions.setLaneHeight(target.id, MIDI_LANE_HEIGHT.compact),
                    },
                    {
                        key: "lane-height-standard",
                        label: t("midi_lane_height_standard"),
                        radio: true,
                        checked: target.heightPx === MIDI_LANE_HEIGHT.default,
                        onSelect: () => actions.setLaneHeight(target.id, MIDI_LANE_HEIGHT.default),
                    },
                    {
                        key: "lane-height-tall",
                        label: t("midi_lane_height_tall"),
                        radio: true,
                        checked: target.heightPx === MIDI_LANE_HEIGHT.tall,
                        onSelect: () => actions.setLaneHeight(target.id, MIDI_LANE_HEIGHT.tall),
                    },
                ],
            },
            {
                key: "lane-remove",
                label: t("midi_lane_remove"),
                separatorBefore: true,
                danger: true,
                onSelect: () => actions.removeLane(target.id),
            },
        ];
    }

    const removeItems: AppMenuItemSpec[] = lanes.map((lane) => ({
        key: "lane-remove-" + lane.id,
        label:
            lane.source.kind === "velocity"
                ? t("midi_velocity_lane")
                : lane.source.kind === "pitch_bend"
                  ? t("midi_expression_pitch_bend")
                  : tVars("midi_lane_cc", { n: lane.source.controller }),
        onSelect: () => actions.removeLane(lane.id),
    }));

    return [
        {
            key: "lane-visible",
            label: t("midi_lane_menu"),
            checked: input.laneVisible,
            keepOpen: true,
            onSelect: () => actions.setLaneVisible(!input.laneVisible),
        },
        {
            key: "lane-add",
            label: t("midi_lane_add"),
            separatorBefore: true,
            disabled: full,
            hint: full ? tVars("midi_lane_stack_full", { n: MAX_MIDI_LANES }) : undefined,
            items: sourceItems(
                null,
                (source) => {
                    actions.addLane(source);
                },
                "add",
            ),
        },
        {
            key: "lane-remove",
            label: t("midi_lane_remove"),
            disabled: lanes.length === 0,
            items: removeItems,
        },
    ];
}
