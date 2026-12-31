/**
 * 力度与控制器值的**取值表与算术**（纯函数，无 DOM）。
 *
 * # 为什么这些常量不在菜单文件里
 *
 * 它们曾被硬编码在控制器行右键菜单里（`MIDI_VELOCITY_PRESETS = [32, 64, 100, 127]`），
 * 与设置里的 `defaultVelocity`（默认 100）毫无关系，也没有"当前值"这一档。现在
 * 取值表只有一个来源：菜单的值域子菜单、工具条、对话框都从这里取。
 *
 * # 为什么力度的下界是 1（而不是 0）
 *
 * 力度 0 在 SMF 里是 note-off 的等价物：写进去等于**删掉**这枚音符。缩放是唯一
 * 一个"用户没有逐枚确认"的写路径（一次改一整批），所以它保一个 1 的下限；其余
 * 路径（拖动 / 键盘 / 对话框）都是显式动作，可以到 0。
 */
import type { MidiNote } from "./types";
import { clampNoteVelocity } from "./clamps";

/** 力度行右键"设为力度"的四档。 */
export const MIDI_VELOCITY_PRESETS: readonly number[] = [32, 64, 100, 127];

/** 控制器点右键"设为值"的五档。 */
export const MIDI_CONTROLLER_VALUE_PRESETS: readonly number[] = [0, 32, 64, 96, 127];

/**
 * **缩放**能压到的最低力度：1。
 *
 * 【为什么它不是一个"夹取"】力度字段的域是 0..127（见 `clampNoteVelocity`）。这条
 * 常量只保护**相对**编辑：把一枚力度 1 的音符按 10% 缩放，结果是 0 —— 那等于
 * 在用户只要求"轻一点"的时候**删掉**了它。显式动作（拖到地板、按 Home、输入 0）
 * 仍然可以到 0：那是用户看着屏幕做的选择。
 */
export const MIDI_VELOCITY_MIN = 1;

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
        selected.has(index)
            ? {
                  ...note,
                  velocity: Math.max(MIDI_VELOCITY_MIN, clampNoteVelocity(note.velocity * factor)),
              }
            : note,
    );
}
