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
 * # 为什么 `Home` 是 0
 *
 * `clampVelocity` 的下界是 1（"缩放把 1 算成 0 是一次静默删除"），但那是**缩放**
 * 的纪律。用户按 Home 是一个**显式**动作，与"把一根柱子拖到地板"同义 ——
 * `changeVelocity` 的增量路径也一直允许 0（它自己的注释写着"用户有正当理由要它"）。
 * 同一个量在同一行栈里不能有两套下界。
 *
 * # 为什么没有 Delete
 *
 * Delete 在这一行会歧义：删音符还是删柱？删音符在行菜单里有（`laneDeleteNotes`），
 * 那条路径有对象、有上下文、有确认。给一个歧义的键比没有更糟。
 */
import type { MidiNote } from "../../../features/midiEditor/types";

/**
 * 把一次键盘编辑**作用到一枚音符上**（纯函数）。
 *
 * 【为什么它不写成内联对象字面量】"写一个音符的新力度"是这一行唯一的数据改动，
 * 把它单独写成函数之后，键盘分支里只剩"挑哪几枚、用哪种编辑"。
 *
 * 下界是 **0**，与 `changeVelocity` 的增量路径一致：`clampVelocity` 的 1 是给
 * "缩放"的纪律（把 1 算成 0 是一次静默删除），而按 Home 是一个显式动作。
 */
export function withVelocity(note: MidiNote, velocity: number): MidiNote {
    return { ...note, velocity: Math.max(0, Math.min(127, Math.round(velocity))) };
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
