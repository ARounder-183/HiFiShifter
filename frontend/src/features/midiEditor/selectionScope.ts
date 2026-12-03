/**
 * 选择作用域：**能被选中的音符**只有一个判据。
 *
 * # 为什么需要
 *
 * 可见性此前只约束了**命中 / 框选 / 全选**三条路径，而"反选 / 按音高选择 /
 * 按通道选择 / 按力度选择 / 按长度选择"五条都不过滤通道掩码。于是用户隐藏通道 3
 * 之后按"反选"，选中的集合里包含看不见的音符 —— 下一次 Delete 就删掉了它们。
 *
 * 这不是"某条命令忘了过滤"，是"没有一处定义什么叫可选中"。现在它在这里：
 *
 * > 一枚音符**可被选中**，当且仅当它所在通道当前可见。
 *
 * 六条选择命令全部改写成"在 `selectableIndices` 上做集合运算"，于是下一次加
 * 一条选择命令时，它要么走这里，要么通不过门禁。
 */
import type { MidiNote } from "./types";

/** 通道可见判据（与画布、命中、框选同一份：掩码 bit i = 通道 i 可见）。 */
function channelVisible(mask: number, channel: number): boolean {
    const safe = Math.round(channel);
    if (!(safe >= 0 && safe < 16)) return true;
    return (mask & (1 << safe)) !== 0;
}

/**
 * 当前**可被选中**的下标（升序）。
 *
 * @param notes 音符表（下标即身份）。
 * @param visibleChannels 可见通道掩码；越界通道按"可见"处理（旧数据不得被吞掉）。
 */
export function selectableIndices(
    notes: readonly MidiNote[],
    visibleChannels: number,
): readonly number[] {
    const out: number[] = [];
    notes.forEach((note, index) => {
        if (channelVisible(visibleChannels, note.channel)) out.push(index);
    });
    return out;
}

/**
 * 把一批下标**收窄到作用域内**（交集，保持升序）。
 *
 * 【为什么用"过滤可选中集合"而不是"过滤候选"】两条路等价，但这条保证了输出
 * 顺序与 `selectableIndices` 一致 —— 选择命令的调用方（`applySelectionIndices`）
 * 依赖升序做二分查找。
 */
export function scopedSelection(
    notes: readonly MidiNote[],
    visibleChannels: number,
    indices: Iterable<number>,
): readonly number[] {
    const wanted = new Set<number>();
    for (const index of indices) wanted.add(index);
    return selectableIndices(notes, visibleChannels).filter((index) => wanted.has(index));
}

/**
 * 反选：**在作用域内**取补集。
 *
 * 【为什么不是 `count − 已选`】那样会把隐藏通道的音符全部选进来 —— 用户按下
 * "反选"之后，选区里一半是他看不见的东西。
 */
export function invertScopedSelection(
    notes: readonly MidiNote[],
    visibleChannels: number,
    selected: Iterable<number>,
): readonly number[] {
    const picked = new Set<number>();
    for (const index of selected) picked.add(index);
    return selectableIndices(notes, visibleChannels).filter((index) => !picked.has(index));
}
