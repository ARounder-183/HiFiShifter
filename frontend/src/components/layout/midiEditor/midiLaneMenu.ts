/**
 * 控制器行（lane）菜单的**纯数据**。
 *
 * # 为什么单独成文件
 *
 * 同一份菜单有两个锚点：工具条上的控制器行按钮、控制器行左侧 56px 的标签。
 * 两处各写一遍必然分叉（"工具条能选 CC 11、标签里没有"），而这类分叉在测试里
 * 看不出来 —— 它们都"能打开一个菜单"。
 *
 * # 为什么不是组件
 *
 * 返回 \`AppMenuItemSpec[]\`（纯数据），因此可以在 node 环境里断言"哪些项存在、
 * 哪一项被勾选、通道子菜单有几个成员"，不需要 jsdom。
 */

import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiLaneKind } from "./midiEditorState";

/** 常见控制器号（菜单里只列最常用的四个，其余用宿主编辑器改）。 */
export const MIDI_LANE_CONTROLLERS: readonly number[] = [1, 7, 11, 64];

/** 菜单输入。 */
export interface MidiLaneMenuInput {
    readonly lane: MidiLaneKind;
    readonly expressionKind: "pitch_bend" | "cc";
    readonly expressionController: number;
    readonly expressionChannel: number | null;
    readonly t: (key: MessageKey) => string;
}

/** 菜单动作（全部落到面板模型的 setter 上）。 */
export interface MidiLaneMenuActions {
    setLane(lane: MidiLaneKind): void;
    setExpressionKind(kind: "pitch_bend" | "cc"): void;
    setExpressionController(controller: number): void;
    setExpressionChannel(channel: number | null): void;
}

/**
 * 构建控制器行菜单。
 *
 * 结构：
 *
 * - 隐藏 / 力度（radio，互斥的第一组）
 * - 控制器 ▸（弯音 / CC 1 / CC 7 / CC 11 / CC 64 / 通道 ▸ 全部 · 1..16）
 *
 * 选"控制器"下的任意一项 = 切到控制器行并设置该源（一次点击完成两件事，
 * 与 DAW 里"选一个 CC 就切到那条 lane"一致）。
 */
export function buildMidiLaneMenu(
    input: MidiLaneMenuInput,
    actions: MidiLaneMenuActions,
): AppMenuItemSpec[] {
    const { t, lane } = input;
    const controllerItems: AppMenuItemSpec[] = [
        {
            key: "lane-pitch-bend",
            label: t("midi_expression_pitch_bend"),
            radio: true,
            checked: input.expressionKind === "pitch_bend",
            onSelect: () => {
                actions.setExpressionKind("pitch_bend");
                actions.setLane("expression");
            },
        },
        {
            key: "lane-cc-header",
            label: t("midi_expression_cc"),
            heading: true,
            separatorBefore: true,
        },
        ...MIDI_LANE_CONTROLLERS.map((controller) => ({
            key: "lane-cc-" + String(controller),
            label: "CC " + String(controller),
            radio: true,
            checked: input.expressionKind === "cc" && input.expressionController === controller,
            onSelect: () => {
                actions.setExpressionKind("cc");
                actions.setExpressionController(controller);
                actions.setLane("expression");
            },
        })),
        {
            key: "lane-channel",
            label: t("midi_expression_channel"),
            separatorBefore: true,
            items: [
                {
                    key: "lane-channel-all",
                    label: t("midi_expression_channel_all"),
                    radio: true,
                    checked: input.expressionChannel == null,
                    onSelect: () => actions.setExpressionChannel(null),
                },
                ...Array.from({ length: 16 }, (_, channel) => ({
                    key: "lane-channel-" + String(channel),
                    label: String(channel + 1),
                    radio: true,
                    checked: input.expressionChannel === channel,
                    onSelect: () => actions.setExpressionChannel(channel),
                })),
            ],
        },
    ];
    return [
        {
            key: "lane-none",
            label: t("midi_lane_none"),
            radio: true,
            checked: lane === "none",
            onSelect: () => actions.setLane("none"),
        },
        {
            key: "lane-velocity",
            label: t("midi_velocity_lane"),
            radio: true,
            checked: lane === "velocity",
            onSelect: () => actions.setLane("velocity"),
        },
        {
            key: "lane-expression",
            label: t("midi_expression_lane"),
            separatorBefore: true,
            items: controllerItems,
        },
    ];
}
