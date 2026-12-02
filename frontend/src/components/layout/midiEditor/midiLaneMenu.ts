/**
 * 控制器行（lane）菜单的**纯数据**。
 *
 * # 为什么单独成文件
 *
 * 同一份菜单有两个锚点：工具条上的控制器行按钮（右键）、控制器行左侧 56px 的标签。
 * 两处各写一遍必然分叉（"工具条能选 CC 11、标签里没有"），而这类分叉在测试里
 * 看不出来 —— 它们都"能打开一个菜单"。
 *
 * # 为什么没有「隐藏」
 *
 * "隐藏"不是一种 lane，而是 lane 的一个状态。它曾经作为单选组的第一项存在，于是
 * 用户要隐藏这一行只能打开菜单点一次 —— 而工具条按钮的左键也只能用来打开菜单。
 * 显隐由按钮左键负责（见 `MidiEditorToolbar`），这里只管"显示哪一条"。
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
import type { MidiLaneKind } from "../../../features/midiEditor/settings";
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
    readonly lane: MidiLaneKind;
    readonly expressionKind: "pitch_bend" | "cc";
    readonly expressionController: number;
    readonly expressionChannel: number | null;
    /** 往返能力位：决定菜单里有没有"只读"标注。 */
    readonly expressionRoundTrip: ExpressionRoundTrip;
    readonly t: (key: MessageKey) => string;
    /** 模板文案（分页标签这类需要插值的）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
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
 * 力度（radio）
 * 控制器 ▸
 *     弯音（radio）
 *     控制器编号 ▸ 0–31 / 32–63 / 64–95 / 96–127（每页 32 个 CC）
 *     通道 ▸ 全部 · 1..16（radio）
 *
 * 选任意"控制器"项 = 切到控制器行 + 设源（一次点击完成两件事，与 DAW 里"选一个 CC
 * 就切到那条 lane"一致）。
 */
export function buildMidiLaneMenu(
    input: MidiLaneMenuInput,
    actions: MidiLaneMenuActions,
): AppMenuItemSpec[] {
    const { t, tVars, lane } = input;
    // 只在"写回会丢事件"时标注；可写时一个"只读"字样都不该出现。
    const readonlyHint =
        input.expressionRoundTrip === "notesAndControllersOnly"
            ? t("midi_lane_roundtrip_partial")
            : undefined;
    const ccPages: AppMenuItemSpec[] = MIDI_LANE_CC_PAGES.map((page) => ({
        key: "lane-cc-page-" + String(page.from),
        // 模板键：分页标签里有两个占位符，`replace` 链在五语系里都会漏一个。
        label: tVars("midi_lane_cc_page", { from: page.from, to: page.to }),
        items: Array.from({ length: page.to - page.from + 1 }, (_unused, offset) => {
            const controller = page.from + offset;
            return {
                key: "lane-cc-" + String(controller),
                label: "CC " + String(controller),
                radio: true,
                checked: input.expressionKind === "cc" && input.expressionController === controller,
                hint: readonlyHint,
                onSelect: () => {
                    actions.setExpressionKind("cc");
                    actions.setExpressionController(controller);
                    actions.setLane("expression");
                },
            };
        }),
    }));
    const controllerItems: AppMenuItemSpec[] = [
        {
            key: "lane-pitch-bend",
            label: t("midi_expression_pitch_bend"),
            radio: true,
            checked: input.expressionKind === "pitch_bend",
            hint: readonlyHint,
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
        ...ccPages,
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
                ...MIDI_CHANNEL_INDICES.map((channel) => ({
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
