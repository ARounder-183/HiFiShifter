/**
 * take 的**范围**：MIDI 编辑器画布的时间域。
 *
 * # 它取代了什么
 *
 * 画布此前按「可编辑区」展开 —— 而那在 Loop 片段上是**一个循环周期**。于是：
 *
 * - 拖一下 Slip，片段取用 take 的位置变了，画布跟着整块跳；
 * - take 里真实存在、只是这一圈没播到的音符，被画成「区外」；
 * - 用户问「红色那块我能编辑吗」—— 界面在说「不能」，而事实是「能」。
 *
 * # 声明
 *
 * > 编辑器画的是**这份 take**，不是「这条片段取用的那一段」。
 *
 * 这条声明直接推出三件事：
 *
 * 1. 画布两端只由 take 自己的事实决定（take 长度、音符首尾、取用窗口），
 *    **不含**周期、圈数、重复末端；
 * 2. Slip 不移动画布 —— Slip 挪的是取用窗口，take 一个像素都没动；
 * 3. 没有「区外」。窗口之外不是「不属于你」，只是「这一圈没播到」。
 *
 * # 为什么取用窗口仍然并进来
 *
 * 片段可以取用到 take 起点之前（`sourceStartSec < 0` = 前导静音）或末端之后
 * （尾部静音）。那时取用窗口有一部分落在 take 之外 —— 若画布只按 take 展开，
 * 标尺上那条带会被裁掉，用户看不到「这条片段在哪儿播」。并进来之后，画布只会
 * **长**、不会缩，而在 take 范围内时它一动不动。
 */
import type { MidiItemWindow } from "./itemWindow";
import { resolvePlayedWindow } from "./playedWindow";

/**
 * 画布的最小长度（秒）。
 *
 * 空 take 的长度是 0 —— 那会让标尺刻度、缩放、滚动条的除数全部退化。1 秒在
 * 任何缩放下都够画出一格，也够用户双击落下一枚音符。
 */
export const MIDI_TAKE_MIN_LENGTH_SEC = 1;

/** 一份 take 在编辑器里占的时间域。 */
export interface MidiTakeExtent {
    /** 起点（源域秒，≤ 0 —— take 的原点就是 0）。 */
    readonly startSec: number;
    /** 终点（源域秒）。 */
    readonly endSec: number;
    /** `endSec − startSec`，恒 > 0。 */
    readonly lengthSec: number;
}

/**
 * 解析画布时间域（**唯一**答案）。
 *
 * 输入只有 take 自己的事实，外加**一个**片段事实（取用窗口，用来保证它可见）：
 *
 * - `startSec` = `min(0, 最早音符起点, 取用窗口起点)`；
 * - `endSec` = `max(take 长度, 最晚音符终点, 取用窗口终点, start + 1s)`。
 *
 * @param args.notes 源域音符（只读首尾，O(n)）。
 * @param args.takeLengthSec take 自己的 `length_sec`（`MidiTakeData` 的内容长度）。
 * @param args.window 片段取用窗口；`null` = 草稿（还没有片段），此时不并入。
 */
export function resolveTakeExtent(args: {
    readonly notes: readonly { readonly startSec: number; readonly endSec: number }[];
    readonly takeLengthSec?: number | null;
    readonly window: MidiItemWindow | null;
}): MidiTakeExtent {
    let firstStart = Number.POSITIVE_INFINITY;
    let lastEnd = Number.NEGATIVE_INFINITY;
    for (const note of args.notes) {
        const start = Number(note.startSec);
        const end = Number(note.endSec);
        if (Number.isFinite(start) && start < firstStart) firstStart = start;
        if (Number.isFinite(end) && end > lastEnd) lastEnd = end;
    }
    const takeLength = Number(args.takeLengthSec);
    let startSec = Math.min(0, Number.isFinite(firstStart) ? firstStart : 0);
    let endSec = Math.max(
        Number.isFinite(lastEnd) ? lastEnd : 0,
        Number.isFinite(takeLength) && takeLength > 0 ? takeLength : 0,
    );
    if (args.window != null) {
        const played = resolvePlayedWindow(args.window);
        startSec = Math.min(startSec, played.startSec);
        endSec = Math.max(endSec, played.endSec);
    }
    endSec = Math.max(endSec, startSec + MIDI_TAKE_MIN_LENGTH_SEC);
    return { startSec, endSec, lengthSec: endSec - startSec };
}
