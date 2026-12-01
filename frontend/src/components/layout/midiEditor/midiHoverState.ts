/**
 * 音符悬停的**单一状态机**。
 *
 * # 它解决什么
 *
 * 悬停此前是三条互不负责的路径各写一半：
 *
 * - `pointermove` 命中音符：写 `hoverIndex` 并显示读数；
 * - `pointermove` 落在空白：只 `readout.hideHover()`，**没有**把下标设回 -1；
 * - `pointerleave`：清下标。
 *
 * 于是"从音符移到空白"这一条最常见的路径留下了一个过期的下标：画布仍按它重绘
 * 描边（看起来"移开鼠标还亮着"），读数却已经消失。两件事必须由**同一个答案**
 * 驱动：`hoverIndex = 当前指针下的音符下标；不在音符上就是 -1`。
 *
 * # 为什么是纯函数
 *
 * 下标来自"命中 + 当前表长 + 有没有手势"三个输入。把它写成纯函数之后，边界
 * （越界、删除后残留、手势期间抑制）都能在 node 里断言，而不必起 jsdom。
 */

/** 没有悬停。 */
export const MIDI_NO_HOVER = -1;

/**
 * 把一次命中折成 hover 下标。
 *
 * @param args.hitIndex 命中结果的下标（`null` = 没有命中）。
 * @param args.noteCount 当前音符表长度（快照应用 / 删除之后可能变小）。
 * @param args.gestureActive 手势期间一律 -1：拖拽时不该有任何"悬停"反馈。
 * @returns 合法的下标，或 `MIDI_NO_HOVER`。
 */
export function resolveMidiHoverIndex(args: {
    readonly hitIndex: number | null;
    readonly noteCount: number;
    readonly gestureActive: boolean;
}): number {
    if (args.gestureActive) return MIDI_NO_HOVER;
    const index = args.hitIndex;
    if (index == null) return MIDI_NO_HOVER;
    if (!Number.isInteger(index) || index < 0 || index >= args.noteCount) return MIDI_NO_HOVER;
    return index;
}

/**
 * 音符表变化之后的**收口**：越界即清空。
 *
 * 【为什么需要】删除一枚音符 / 应用一份更短的快照之后，原来的下标可能指向另一枚
 * 音符（或直接越界）。悬停不是选区，没有"恢复"语义 —— 宁可清掉，也不要让它指向
 * 一个用户没有指过的音符。
 */
export function reconcileMidiHoverIndex(currentIndex: number, noteCount: number): number {
    if (currentIndex === MIDI_NO_HOVER) return MIDI_NO_HOVER;
    if (!Number.isInteger(currentIndex) || currentIndex < 0 || currentIndex >= noteCount) {
        return MIDI_NO_HOVER;
    }
    return currentIndex;
}
