/**
 * 变换命令的**作用域**：有选区 = 选中那几枚，没有选区 = 整条 take。
 *
 * # 为什么需要一份共享实现
 *
 * 量化 / 移调 / 连奏 / 人性化四个对话框各自算了一遍"要改哪些下标"，而菜单里这四项
 * 又是 `disabled: !hasSelection` —— 于是出现一个自相矛盾的界面：菜单说不能做，
 * 快捷键 q 却做了（作用于全部音符）。四个对话框里的四份 `indexOf` 还都是 O(n²)。
 *
 * 现在：作用域只有这一个函数，菜单项**始终可用**，对话框用作用域行明示"作用于
 * 全部 N 枚"。用户看到的就是真的会发生的事。
 */
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MessageKey } from "../../../i18n/messages";

/** 面板里到处要用的那对文案函数（同一个引用，不重复取）。 */
export interface MidiText {
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}

/** 作用域：选区的下标，或（无选区时）全部音符的下标。 */
export interface MidiTransformScope {
    /** 要改的下标（升序）。 */
    readonly indices: readonly number[];
    /** 是否来自显式选区（`false` = 作用于全部，对话框要明示）。 */
    readonly explicit: boolean;
    /** 作用域里的音符数（= `indices.length`，单列出来是为了读起来清楚）。 */
    readonly count: number;
    /**
     * 作用域的**参考时刻**（第一枚音符的起点，空作用域为 0）。
     *
     * 【为什么需要一个时刻】音乐单位（1/8、15% 网格）换算成秒时，步长随 Tempo Map
     * 变化 —— 用 0 秒那一段的步长换算，在"4 秒处从 120 变 60"的工程上会给出错误
     * 的长度。对话框用这个时刻取段。
     */
    readonly anchorSec: number;
}

/**
 * 由"全部音符"与"选中音符"算出作用域。
 *
 * 【为什么用 Set 而不是 `indexOf`】`selectedNotes` 里的元素就是 `notes` 里的同一批
 * 引用（选区是 handle 集合，派生时按引用过滤）。一次 `forEach` 建表即可，
 * 四个对话框各自的 O(n²) 因此一并消失。
 */
export function resolveTransformScope(
    notes: readonly MidiNote[],
    selected: readonly MidiNote[],
): MidiTransformScope {
    if (selected.length === 0) {
        return {
            indices: notes.map((_, index) => index),
            explicit: false,
            count: notes.length,
            anchorSec: notes[0]?.startSec ?? 0,
        };
    }
    const chosen = new Set(selected);
    const indices: number[] = [];
    notes.forEach((note, index) => {
        if (chosen.has(note)) indices.push(index);
    });
    return {
        indices,
        explicit: true,
        count: indices.length,
        anchorSec: notes[indices[0] ?? 0]?.startSec ?? 0,
    };
}
