/**
 * 力度行的**键盘映射**（纯函数）。
 *
 * # 为什么它必须是一个纯函数
 *
 * 力度行此前**根本没有键盘路径**：同一个行栈里，控制器行可 Tab、可 Delete、可
 * ←→↑↓/Home/End/Enter，而力度行（最常用的那一条）只能鼠标。把"哪个键做什么"写成
 * 一个纯函数之后，这张映射表可以被直接断言，而不必渲染整块面板、伪造视口、
 * 再模拟一次按键。
 *
 * # 为什么 `Home` 是 1（而不是 0）
 *
 * 这里曾经写着"下界是 0，因为 Home 是一个显式动作"。那条理由的代价是：按一下 Home，
 * 这枚音符就变成**看得见但永远不响**（力度 0 = note-off），而界面不会说这件事。
 * 现在力度只有一个下界（`clampNoteVelocity`），"让它不响"由**静音**表达 ——
 * 那是可见的、可撤销的、有专门样式的。
 *
 * # 为什么没有 Delete
 *
 * Delete 在这一行会歧义：删音符还是删柱？删音符在行菜单里有（`laneDeleteNotes`），
 * 那条路径有对象、有上下文、有确认。给一个歧义的键比没有更糟。
 */
import type { MidiNote } from "../../../features/midiEditor/types";
import { clampNoteVelocity } from "../../../features/midiEditor/clamps";

/**
 * 把一次键盘编辑**作用到一枚音符上**（纯函数）。
 *
 * 【为什么它不写成内联对象字面量】"写一个音符的新力度"是这一行唯一的数据改动，
 * 把它单独写成函数之后，键盘分支里只剩"挑哪几枚、用哪种编辑"。
 *
 * 夹取只有一份（`clampNoteVelocity`）：键盘、拖动、对话框、缩放、渐变的落点是
 * 同一个值域。两套下界曾经让"按 Home"与"拖到地板"给出两个不同的数。
 */
export function withVelocity(note: MidiNote, velocity: number): MidiNote {
    return { ...note, velocity: clampNoteVelocity(velocity) };
}

/** 一次力度键盘操作。 */
export type MidiVelocityKeyEdit =
    | { readonly kind: "delta"; readonly amount: number }
    | { readonly kind: "absolute"; readonly value: number }
    /** 打开「固定力度…」，预填当前值。 */
    | { readonly kind: "dialog" };

/**
 * @param key `KeyboardEvent.key`
 * @param fine 细调修饰键是否按下（与控制器行同一个绑定：`modifier.rangeSelect`）
 * @returns 要做的编辑；`null` = 这一行不接这个键
 */
export function velocityKeyEdit(key: string, fine: boolean): MidiVelocityKeyEdit | null {
    switch (key) {
        case "ArrowUp":
            return { kind: "delta", amount: fine ? 10 : 1 };
        case "ArrowDown":
            return { kind: "delta", amount: fine ? -10 : -1 };
        case "Home":
            return { kind: "absolute", value: 0 };
        case "End":
            return { kind: "absolute", value: 127 };
        case "Enter":
            return { kind: "dialog" };
        default:
            return null;
    }
}
