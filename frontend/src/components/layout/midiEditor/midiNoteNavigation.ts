/**
 * 片段内音符导航的**排序与循环**。
 *
 * 顺序是 (startSec, pitch, channel, 原下标)：前三个键就是用户在卷帘上看到的
 * "从左到右、同起点从低到高、同音高按通道"。原下标只做稳定的最后仲裁 ——
 * 两枚完全相同的音符也必须有一个确定的先后，否则 [ / ] 会在它们之间随机跳。
 */
import type { MidiNote } from "../../../features/midiEditor/types";

/** 导航顺序（返回的是**原数组下标**）。 */
export function midiNoteNavigationOrder(notes: readonly MidiNote[]): number[] {
    return notes
        .map((note, index) => ({ note, index }))
        .sort(
            (left, right) =>
                left.note.startSec - right.note.startSec ||
                left.note.note - right.note.note ||
                left.note.channel - right.note.channel ||
                left.index - right.index,
        )
        .map((entry) => entry.index);
}

/**
 * 下一个要选中的原下标。
 *
 * - 没有选中：→ 选第一枚；← 选最后一枚；
 * - 有选中：以选区在排序里的**最后一个**（→）或**第一个**（←）为基准循环。
 *   多选时这样不会在选区内打转：→ 从最右继续、← 从最左继续。
 */
export function nextMidiNavigationIndex(
    order: readonly number[],
    selected: ReadonlySet<number>,
    direction: 1 | -1,
): number | null {
    if (order.length === 0) return null;
    const positions = order
        .map((index, position) => (selected.has(index) ? position : -1))
        .filter((position) => position >= 0);
    if (positions.length === 0) {
        return direction > 0 ? order[0]! : order[order.length - 1]!;
    }
    const current = direction > 0 ? positions[positions.length - 1]! : positions[0]!;
    return order[(current + direction + order.length) % order.length]!;
}
