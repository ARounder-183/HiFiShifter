/**
 * lane 的显示名：**一处计算**。
 *
 * 【为什么必须只有一处】它曾经在工具条按钮的 tooltip 与 lane 左侧标签里各写一遍
 * 三元式。两份必然分叉：加一条 lane、换一种 CC 的写法、或者只改其中一处的措辞，
 * 用户就会看到"按钮说力度、标签说 VEL"。
 *
 * 【为什么 CC 号走模板键】"CC 11" 的 11 是**数据**，但 "CC" 这个前缀是文案。
 * 拼接在中文里读着顺，在日语里会缺助词；模板键把"数据放哪"交给各语言自己决定。
 */

import type { MessageKey } from "../../i18n/messages";
import type { MidiLaneSource } from "./lanes";

/**
 * 一条 lane 的显示名。
 *
 * @param t 翻译函数（内置键）。
 * @param tVars 模板键（带占位符）。
 * @param source 这条 lane 的源。
 */
export function midiLaneLabel(
    t: (key: MessageKey) => string,
    tVars: (key: MessageKey, vars: Record<string, string | number>) => string,
    source: MidiLaneSource,
): string {
    if (source.kind === "velocity") return t("midi_velocity_lane");
    if (source.kind === "pitch_bend") return t("midi_expression_pitch_bend");
    return tVars("midi_lane_cc", { n: source.controller });
}
