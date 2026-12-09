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
 * # 为什么动作是 `runCommand` 而不是回调
 *
 * 这一族动作曾经是四个注入的闭包（`addLane` / `removeLane` / `setLaneSource` /
 * `setLaneChannel`）。闭包让"菜单里有哪些动作"对注册表**隐形**：没有键位、不进
 * 「有家」检查、命令带的「位置」列里根本没有它们（I309）。现在每一项都只写
 * 「哪一条命令 + 什么载荷」，动作本身住在 `midiCommands/widgets.ts`。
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
    MAX_MIDI_LANES,
    hasMidiLaneTarget,
    midiLaneSourceEquals,
    midiLaneTargetEquals,
    midiLaneWritesEvents,
    type MidiLaneSource,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import type { ExpressionRoundTrip } from "../../../features/midiEditor/types";
import { MIDI_CHANNEL_INDICES } from "../../../features/midiEditor/channels";
import type { MidiRunCommand } from "./midiCommandSpecs";
import { encodeLaneSource, encodeLaneTarget } from "./midiCommandPayloads";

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
    /** 命令分发（与右键菜单、命令带同一条路径）。 */
    readonly runCommand: MidiRunCommand;
}

/**
 * 构建行栈菜单。
 *
 * 工具条：显隐 / 添加行 ▸ / 删除行 ▸
 * 头部：  数据源 ▸ / 通道 ▸ / 删除这一行
 *
 * 【为什么没有「行高 ▸ 紧凑/标准/高」】行高只有一个入口：行带顶边的抓手。它是一条
 * 连续可拖的带（`[min, max]` 任意高度），而三档菜单只能表达三个值 —— 用户拖到 73px
 * 之后打开菜单，三个 `radio` 一个都不亮：菜单在说"这条行的高度不属于这三档里的
 * 任何一个"，而它同时又不给第四档。同一个量两个入口、其中一个只会说谎（R-01）。
 */
export function buildMidiLaneStackMenu(input: MidiLaneMenuInput): AppMenuItemSpec[] {
    const { lanes, runCommand, t, tVars } = input;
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

    /**
     * 一个源能不能加进行栈。
     *
     * 【判重看"源 + 通道"】CC 11 · CH 1 已经在行栈里，仍然可以再开一条 CC 11 · CH 2
     * —— 那是两条**不同**的曲线。力度行只比源（它的通道是显示过滤）。
     */
    const addChannelFor = (source: MidiLaneSource): number | null =>
        midiLaneWritesEvents(source) ? 0 : null;
    const canAdd = (source: MidiLaneSource): boolean =>
        !full && !hasMidiLaneTarget(lanes, source, addChannelFor(source));

    /**
     * 改源时能不能选这个源：**别的行**已经有的不能再选。
     *
     * 【为什么不是一律可选】行栈里出现两条 CC11，用户会以为"一条是旧的"，而它们
     * 画的是同一份数据、改哪条都一样 —— 一个不可能被理解的界面状态。
     */
    const canReplace = (source: MidiLaneSource): boolean => {
        // 改源时这一行保留它自己的通道（控制器行永远有具体通道）。
        const channel = midiLaneWritesEvents(source) ? (target?.channel ?? 0) : null;
        return !lanes.some(
            (lane) => lane.id !== target?.id && midiLaneTargetEquals(lane, { source, channel }),
        );
    };

    /**
     * 一串"选源"的条目（添加 / 改源共用，只有命令不同）。
     *
     * 【为什么把命令名当参数】两个表面摆的是**同一份**清单（力度 / 弯音 / 四页 CC），
     * 只有点下去的那条命令不同：工具条是 `laneAdd`，行头部是 `laneSetSource`。
     * 写成两份清单的那一天，两处就会开始漂移（"工具条能加 CC 11、标签里没有"）。
     */
    const sourceItems = (
        selected: MidiLaneSource | null,
        mode: "add" | "replace",
        laneId: string,
    ): AppMenuItemSpec[] => {
        const pickable = (source: MidiLaneSource): boolean =>
            mode === "add" ? canAdd(source) : canReplace(source);
        /*
         * 点一个源 = **一条命令**（I309）：工具条发 `laneAdd`，行头部发
         * `laneSetSource`（载荷带"哪一行"）。两个分支都写成显式的 `runCommand`，
         * 而不是一个中间函数 —— 门禁按这个形状判断"菜单里没有内联动作"。
         */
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
                    onSelect: () =>
                        mode === "add"
                            ? runCommand("laneAdd", encodeLaneSource(source))
                            : runCommand(
                                  "laneSetSource",
                                  encodeLaneTarget(laneId, encodeLaneSource(source)),
                              ),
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
                onSelect: () =>
                    mode === "add"
                        ? runCommand("laneAdd", encodeLaneSource({ kind: "velocity" }))
                        : runCommand(
                              "laneSetSource",
                              encodeLaneTarget(laneId, encodeLaneSource({ kind: "velocity" })),
                          ),
            },
            {
                key: "lane-source-pitch-bend",
                label: t("midi_expression_pitch_bend"),
                radio: true,
                checked: selected != null && selected.kind === "pitch_bend",
                disabled: !pickable({ kind: "pitch_bend" }),
                hint: pickable({ kind: "pitch_bend" }) ? readonlyHint : t("midi_lane_duplicate"),
                onSelect: () =>
                    mode === "add"
                        ? runCommand("laneAdd", encodeLaneSource({ kind: "pitch_bend" }))
                        : runCommand(
                              "laneSetSource",
                              encodeLaneTarget(laneId, encodeLaneSource({ kind: "pitch_bend" })),
                          ),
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
                items: sourceItems(target.source, "replace", target.id),
            },
            {
                key: "lane-channel",
                label: t("midi_lane_channel"),
                separatorBefore: true,
                items: [
                    /*
                     * 【控制器行没有「全部通道」】它的通道是**写入通道**：新点必须落到
                     * 一个具体通道上。一条"全部通道"的曲线无法定义"这个点写进哪个通道"
                     * —— 旧实现因此藏了一个默认值（选区唯一通道，否则 CH 1），用户画完
                     * 切一下过滤就"消失"了。
                     *
                     * 力度行保留它：那里的通道是**显示过滤**，不是写入通道。
                     */
                    ...(target.source.kind === "velocity"
                        ? [
                              {
                                  key: "lane-channel-all",
                                  label: t("midi_lane_all_channels"),
                                  radio: true,
                                  checked: target.channel == null,
                                  // 空字符串 = 「全部通道」（见 `laneSetChannel` 的载荷说明）。
                                  onSelect: () =>
                                      runCommand("laneSetChannel", encodeLaneTarget(target.id, "")),
                              },
                          ]
                        : []),
                    ...MIDI_CHANNEL_INDICES.map((channel) => ({
                        key: "lane-channel-" + String(channel),
                        label: String(channel + 1),
                        radio: true,
                        checked: target.channel === channel,
                        onSelect: () =>
                            runCommand("laneSetChannel", encodeLaneTarget(target.id, channel)),
                    })),
                ],
            },
            {
                key: "lane-remove",
                label: t("midi_lane_remove"),
                separatorBefore: true,
                danger: true,
                onSelect: () => runCommand("laneRemove", target.id),
            },
        ];
    }

    // 删除项的标签必须带通道：同一条 CC 11 可以在两行里（CH 1 / CH 2），
    // 只写 "CC 11" 的话两条菜单项一模一样。
    const removeItems: AppMenuItemSpec[] = lanes.map((lane) => ({
        key: "lane-remove-" + lane.id,
        label: midiLaneLabel(t, tVars, lane.source, lane.channel),
        onSelect: () => runCommand("laneRemove", lane.id),
    }));

    return [
        {
            key: "lane-visible",
            label: t("midi_lane_menu"),
            checked: input.laneVisible,
            keepOpen: true,
            onSelect: () => runCommand("laneToggleVisible"),
        },
        {
            key: "lane-add",
            label: t("midi_lane_add"),
            separatorBefore: true,
            disabled: full,
            hint: full ? tVars("midi_lane_stack_full", { n: MAX_MIDI_LANES }) : undefined,
            items: sourceItems(null, "add", ""),
        },
        {
            key: "lane-remove",
            label: t("midi_lane_remove"),
            disabled: lanes.length === 0,
            items: removeItems,
        },
    ];
}
