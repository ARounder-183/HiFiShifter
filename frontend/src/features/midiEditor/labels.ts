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
 * @param channel 通道（`null` = 不显示通道）。**控制器行永远是具体通道** ——
 *   同一号 CC 可以在 CH 1 与 CH 2 上各有一条行，行头必须能分开它们。
 */
export function midiLaneLabel(
    t: (key: MessageKey) => string,
    tVars: (key: MessageKey, vars: Record<string, string | number>) => string,
    source: MidiLaneSource,
    channel: number | null = null,
): string {
    const base =
        source.kind === "velocity"
            ? t("midi_velocity_lane")
            : source.kind === "pitch_bend"
              ? t("midi_expression_pitch_bend")
              : tVars("midi_lane_cc", { n: source.controller });
    if (channel == null) return base;
    return tVars("midi_lane_label_channel", { lane: base, n: channel + 1 });
}
