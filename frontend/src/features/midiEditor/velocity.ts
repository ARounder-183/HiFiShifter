/**
 * 力度与控制器值的**取值表与算术**（纯函数，无 DOM）。
 *
 * # 为什么这些常量不在菜单文件里
 *
 * 它们曾被硬编码在控制器行右键菜单里（`MIDI_VELOCITY_PRESETS = [32, 64, 100, 127]`），
 * 与设置里的 `defaultVelocity`（默认 100）毫无关系，也没有"当前值"这一档。现在
 * 取值表只有一个来源：菜单的值域子菜单、工具条、对话框都从这里取。
 *
 * # 为什么"缩放"夹到 1 而不是 0
 *
 * 力度 0 在 SMF 里是 note-off 的等价物：写进去等于**删掉**这枚音符。拖动把一根柱子
 * 拖到地板是用户看得见的显式手势；而"缩放 10%"把一枚力度 1 的音符算成 0 是一次
 * 静默删除。因此缩放的下界是 1。
 */
import type { MidiNote } from "./types";

/** 力度行右键"设为力度"的四档。 */
export const MIDI_VELOCITY_PRESETS: readonly number[] = [32, 64, 100, 127];

/** 控制器点右键"设为值"的五档。 */
export const MIDI_CONTROLLER_VALUE_PRESETS: readonly number[] = [0, 32, 64, 96, 127];

/** 力度下限：0 等于 note-off，命令路径永远不写。 */
export const MIDI_VELOCITY_MIN = 1;

/** 把任意数字夹成合法力度（1..127）。 */
export function clampVelocity(value: number): number {
    if (!Number.isFinite(value)) return MIDI_VELOCITY_MIN;
    return Math.max(MIDI_VELOCITY_MIN, Math.min(127, Math.round(value)));
}

/**
 * 按百分比缩放选中音符的力度。
 *
 * 【为什么是乘法而不是加法】"把这一小节整体压到 80%"改的是**相对关系**
 * （弱拍仍然比强拍弱）；加法会把一个渐强压成一条直线。
 */
export function scaleVelocities(
    notes: readonly MidiNote[],
    indices: readonly number[],
    percent: number,
): MidiNote[] {
    const factor = Math.max(0, Number.isFinite(percent) ? percent : 100) / 100;
    const selected = new Set(indices);
    return notes.map((note, index) =>
        selected.has(index) ? { ...note, velocity: clampVelocity(note.velocity * factor) } : note,
    );
}
