/**
 * take 的**范围**：MIDI 编辑器画布的时间域。
 *
 * # 它只读 take
 *
 * > 编辑器画的是**这份 take**，不是「这条片段取用的那一段」。
 *
 * 画布两端只由 take 自己的事实决定：take 的长度、音符首尾。片段怎么摆 —— 起点、
 * 长度、速率、倒放、循环圈数、Slip 把取用窗口挪到了哪儿 —— **一个都不进来**。
 *
 * # 为什么一条放置事实都不并进来
 *
 * 那些全是**放置**语义：它们只在这份 take 被放进片段之后才存在，真正的作者是
 * 时间轴。一旦画布跟着它们动，用户会看到两个症状：
 *
 * - 拖一下 Slip，画布整块跳，而 take 一个字节都没变；
 * - take 里真实存在、只是这一圈没播到的音符，被画成「区外」。
 *
 * 上一轮曾经为了「让取用窗口看得见」把窗口并进来。它解决的是一个**编辑器不该
 * 回答的问题**（这条片段取用了哪儿），代价却是画布会跟着窗口长 —— Slip 几下之后
 * 画布无边无际，里面除了 take 什么都没有。窗口在时间轴上，不在这里。
 *
 * # 它现在只服务两件事
 *
 * - **缩放适配**（`zoomToFit`）：用户按「适配」时想看见的是这份 take，不是整个工程；
 * - **内容长度的下界**：`resolveTakeLength` 与它同源，内容长度永远覆盖最后一个音符。
 *
 * 【为什么画布不再读它】画布是"能滚到多远"，而 take 范围只是其中一个下界。空 take
 * 的范围是 1 秒（`MIDI_TAKE_MIN_LENGTH_SEC`）—— 拿它当画布，用户画的第一枚音符就被
 * 一个尚未被创建的内容长度夹住了。画布现在取 `max(take, 工程, 4 小节) + 1 小节`
 * （见 `useMidiEditorDerived.canvasLengthSec`），而它**也不再是编辑上界** ——
 * 编辑器没有编辑域，唯一的时间上界是 `MIDI_TIME_MAX_SEC`。
 */
import { expressionContentEndSec } from "./takeLength";

/** 画布的最小长度（秒）。 */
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
 * - `startSec` = `min(0, 最早音符起点)`；
 * - `endSec` = `max(take 长度, 最晚音符终点, 最晚控制器事件, start + 1s)`。
 *
 * 【为什么控制器事件也进来】它同样是内容（见 `takeLength.contentEndSec`）。
 * 只画一个 8 秒处的 CC 时，take 范围必须覆盖到 8 秒 —— 否则"缩放到片段"会把
 * 唯一看得见的东西缩到画面外。
 *
 * @param args.notes 源域音符（只读首尾，O(n)）。
 * @param args.expression 源域控制器事件（只读时间）。
 * @param args.takeLengthSec take 自己的 `length_sec`（`MidiTakeData` 的内容长度）。
 */
export function resolveTakeExtent(args: {
    readonly notes: readonly { readonly startSec: number; readonly endSec: number }[];
    readonly expression?: readonly { readonly timeSec: number }[] | null;
    readonly takeLengthSec?: number | null;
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
    const startSec = Math.min(0, Number.isFinite(firstStart) ? firstStart : 0);
    const endSec = Math.max(
        Number.isFinite(lastEnd) ? lastEnd : 0,
        expressionContentEndSec(args.expression),
        Number.isFinite(takeLength) && takeLength > 0 ? takeLength : 0,
        startSec + MIDI_TAKE_MIN_LENGTH_SEC,
    );
    return { startSec, endSec, lengthSec: endSec - startSec };
}
