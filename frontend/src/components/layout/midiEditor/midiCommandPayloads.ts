/**
 * 复合载荷的**编解码**：控件菜单要往命令里塞「对谁做什么」。
 *
 * # 为什么载荷只有一个字符串
 *
 * 注册表的 `run(ctx, payload)` 收 `string | number`。这是刻意的：菜单项是**数据**
 * （它能被命令带复用、能被测试逐个点下去），而对象载荷会把「一条命令一个私有
 * 类型」变成事实 —— 测试只能靠构造一个对象来驱动它，命令带则根本递不进去。
 *
 * 行栈的两条命令需要两个事实（**哪一行** + **什么值**）。这里把它们编成一个
 * 字符串，分隔符取 `\u001f`（单元分隔符）：lane id 由 `addMidiLane` 生成
 * （`lane-3`），通道号是 0–15，源编码只有 `velocity` / `pitch_bend` / `cc:<n>`
 * —— 三者都不含它，因此切分永远不会歧义。
 *
 * # 为什么解码失败返回 null 而不是抛
 *
 * 载荷可能来自旧版本的菜单项、来自被截断的命令名，或者干脆是手写错的。返回 null
 * 让命令**安静地什么都不做** —— 与「菜单项禁用」是同一种表达（不可用 = 不做事），
 * 而不是让一个拼写错误在运行时炸掉整个面板。
 */
import type { MidiChannelColumn } from "../../../features/midiEditor/channels";
import type { MidiLaneSource } from "../../../features/midiEditor/lanes";

/** 两个事实之间的分隔符（U+001F，单元分隔符）。 */
const SEP = "\u001f";

/** 通道状态的三个「全选 / 全不选」落点。 */
export type MidiChannelStateTarget = number | "all" | "none";

/** 把一条行的源编成载荷（`velocity` / `pitch_bend` / `cc:11`）。 */
export function encodeLaneSource(source: MidiLaneSource): string {
    return source.kind === "control_change" ? "cc:" + String(source.controller) : source.kind;
}

/** 解回一条行的源；不认识的编码返回 null。 */
export function decodeLaneSource(payload: string | number | undefined): MidiLaneSource | null {
    if (typeof payload !== "string") return null;
    if (payload === "velocity") return { kind: "velocity" };
    if (payload === "pitch_bend") return { kind: "pitch_bend" };
    const match = /^cc:(\d{1,3})$/.exec(payload);
    if (!match) return null;
    const controller = Number(match[1]);
    if (!Number.isInteger(controller) || controller < 0 || controller > 127) return null;
    return { kind: "control_change", controller };
}

/** 把「哪一行 + 什么值」编成载荷。 */
export function encodeLaneTarget(laneId: string, value: string | number): string {
    return laneId + SEP + String(value);
}

/** 解回「哪一行 + 什么值」；形状不对返回 null。 */
export function decodeLaneTarget(
    payload: string | number | undefined,
): { readonly laneId: string; readonly value: string } | null {
    if (typeof payload !== "string") return null;
    const at = payload.indexOf(SEP);
    if (at <= 0) return null;
    return { laneId: payload.slice(0, at), value: payload.slice(at + 1) };
}

/** 把「哪一列 + 哪一个通道」编成载荷（`audible` / `visible` / `write`）。 */
export function encodeChannelState(
    column: MidiChannelColumn,
    target: MidiChannelStateTarget,
): string {
    return column + SEP + String(target);
}

/** 解回「哪一列 + 哪一个通道」；不认识的列 / 通道返回 null。 */
export function decodeChannelState(payload: string | number | undefined): {
    readonly column: MidiChannelColumn;
    readonly target: MidiChannelStateTarget;
} | null {
    if (typeof payload !== "string") return null;
    const at = payload.indexOf(SEP);
    if (at <= 0) return null;
    const column = payload.slice(0, at);
    if (column !== "audible" && column !== "visible" && column !== "write") return null;
    const raw = payload.slice(at + 1);
    if (raw === "all" || raw === "none") return { column, target: raw };
    const channel = Number(raw);
    if (!Number.isInteger(channel) || channel < 0 || channel > 15) return null;
    return { column, target: channel };
}
