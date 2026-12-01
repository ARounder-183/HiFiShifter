/**
 * 控制器行命令的**身份集合**。
 *
 * 【为什么需要它】`runLaneCommand` 的第一道守卫此前写成"没有 lane 菜单上下文
 * ⇒ return true（已处理）"。结果是 lane 菜单关着时，角色 / 复制 / 量化 / 删除
 * 等所有普通菜单命令都被这一层吞掉：菜单看起来能点，实际什么也没发生。
 *
 * 守卫必须同时回答两件事：
 * 1. 这次派发有没有 lane 指针上下文；
 * 2. 这条命令**是不是** lane 命令。
 * 缺第 2 条时，任何"当前没有上下文"的普通命令都会被误判成已处理。
 */
import type { MidiEditCommand } from "./midiMenuModel";

/** 九条只属于控制器行右键菜单的命令。 */
export const MIDI_LANE_COMMANDS: ReadonlySet<MidiEditCommand> = new Set([
    "laneSetVelocity",
    "laneMuteNotes",
    "laneSelectNotes",
    "laneDeleteNotes",
    "laneInsertPoint",
    "laneDeletePoint",
    "laneSnapPoint",
    "laneClearController",
    "laneSelectAllNotes",
]);

/** 这条命令是否属于控制器行。 */
export function isMidiLaneCommand(command: MidiEditCommand): boolean {
    return MIDI_LANE_COMMANDS.has(command);
}
