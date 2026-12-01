/**
 * lane 的显示名：**一处计算**。
 *
 * 【为什么必须只有一处】它曾经在工具条按钮的 tooltip 与 lane 左侧标签里各写一遍
 * 三元式。两份必然分叉：加一条 lane、换一种 CC 的写法、或者只改其中一处的措辞，
 * 用户就会看到"按钮说力度、标签说 VEL"。
 *
 * 【为什么不用 i18n 键 + 拼接】"CC 11" 的 11 是**数据**，不是文案；而
 * "力度 / 弯音"是文案。混在一起拼，五种语言里只有中文读着顺。
 */

import type { MessageKey } from "../../i18n/messages";
import type { MidiLaneKind } from "./settings";

/** 计算 lane 名所需的三个字段（与 `MidiEditorSettings` 的 lane 部分同形）。 */
export interface MidiLaneLabelInput {
    readonly lane: MidiLaneKind;
    readonly expressionKind: "pitch_bend" | "cc";
    readonly expressionController: number;
}

/**
 * 当前 lane 的显示名。
 *
 * @param t 翻译函数（内置键）。
 * @param input 当前 lane 与控制器行源。
 */
export function midiLaneLabel(t: (key: MessageKey) => string, input: MidiLaneLabelInput): string {
    if (input.lane === "velocity") return t("midi_velocity_lane");
    if (input.expressionKind === "pitch_bend") return t("midi_expression_pitch_bend");
    return "CC " + String(input.expressionController);
}
