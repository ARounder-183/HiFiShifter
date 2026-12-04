/**
 * MIDI 卷帘的**时间范围**（M-02）。
 *
 * # 它解决什么
 *
 * "把这一小节整体压到 80%""只量化前两拍"这类操作，此前只能靠框选：框选是**矩形**
 * （时间 × 音高），而用户想说的是**一段时间**。在标尺上拖出一段范围，是 DAW 里
 * 表达"这一段时间"的标准手势。
 *
 * # 为什么范围不是选区
 *
 * 范围是**输入**，选区是**结果**：松开鼠标时把"范围内的音符 ∩ 原选区"写成新选区，
 * 之后所有命令、对话框的作用域行读的都是同一份选区 —— 不需要给每条命令再加一个
 * "还要和范围求交"的分支。范围本身只作为视觉提示留在画布上，直到下一次范围拖动
 * 或换片段。
 *
 * # 为什么是模块级原子
 *
 * 拖动期间每帧都要改范围（画布要跟手），而选区只在**松手**时变一次。做成 React
 * state 会让整个面板在拖动期间逐帧重渲 —— 与"手势期间不碰 React"的硬约束冲突。
 * 因此：拖动写原子（静默，不通知订阅者），松手才通知一次（面板据此更新选区）。
 */

/** 一段内容坐标（源域秒）的时间范围。 */
export interface MidiTimeRange {
    readonly startSec: number;
    readonly endSec: number;
}

let current: MidiTimeRange | null = null;
const listeners = new Set<() => void>();

/** 当前范围（没有则为 `null`）。 */
export function readMidiTimeRange(): MidiTimeRange | null {
    return current;
}

/**
 * 把两个端点规范成范围。
 *
 * @returns 端点非法或跨度小于 1µs 时为 `null`（一次点击不该产生一条零宽范围）
 */
export function normalizeMidiTimeRange(a: number, b: number): MidiTimeRange | null {
    if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
    const startSec = Math.min(a, b);
    const endSec = Math.max(a, b);
    if (endSec - startSec < 1e-6) return null;
    return { startSec, endSec };
}

/**
 * 设置范围。
 *
 * @param next 新范围（`null` = 清除）
 * @param options.silent true = 只写值，不通知订阅者（拖动中的每一帧用）
 */
export function setMidiTimeRange(
    next: MidiTimeRange | null,
    options: { readonly silent?: boolean } = {},
): void {
    if (
        current === next ||
        (current !== null &&
            next !== null &&
            current.startSec === next.startSec &&
            current.endSec === next.endSec)
    ) {
        return;
    }
    current = next;
    if (options.silent === true) return;
    for (const listener of listeners) listener();
}

/** 清除范围（等价于 `setMidiTimeRange(null)`）。 */
export function clearMidiTimeRange(): void {
    setMidiTimeRange(null);
}

/** 订阅范围变化（返回取消订阅）。 */
export function subscribeMidiTimeRange(listener: () => void): () => void {
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}

/** 时间是否落在范围内（左闭右开，与"音符起点在范围内"同一口径）。 */
export function midiTimeRangeContains(range: MidiTimeRange | null, sec: number): boolean {
    if (range === null) return false;
    return sec >= range.startSec - 1e-9 && sec < range.endSec - 1e-9;
}

/**
 * 范围命中的音符下标（按**起点**判定）。
 *
 * 【为什么按起点】命令改的是"这段里的音符"；一枚从范围外延伸进来的长音，起点在
 * 外面，它属于前一段。按起点判定与"框选命中"（相交）不同，是刻意的：范围选择是
 * 时间切片，不是几何相交。
 */
export function indicesInMidiTimeRange(
    notes: readonly { readonly startSec: number }[],
    range: MidiTimeRange | null,
): number[] {
    if (range === null) return [];
    const out: number[] = [];
    for (let index = 0; index < notes.length; index += 1) {
        if (midiTimeRangeContains(range, notes[index]!.startSec)) out.push(index);
    }
    return out;
}

/** 测试用：清空范围与订阅者。 */
export function resetMidiTimeRangeForTests(): void {
    current = null;
    listeners.clear();
}

/**
 * 一次范围拖动要写成哪个选区：**范围内的音符 ∩ 原选区**。
 *
 * 【为什么有选区时要取交集】范围是"缩小作用域"的手势：用户先框选了一批音符，
 * 再在标尺上划一段，意思显然是"这些里面落在这段的"。反过来（直接替换）会把他
 * 刚才的选择悄悄扩大。
 *
 * @param args 音符表、范围、原选区下标
 * @returns 新选区下标（范围为空时为空数组）
 */
export function resolveTimeRangeSelection(args: {
    readonly notes: readonly { readonly startSec: number }[];
    readonly range: MidiTimeRange | null;
    readonly previousIndices: readonly number[];
}): number[] {
    const inRange = indicesInMidiTimeRange(args.notes, args.range);
    if (args.previousIndices.length === 0) return inRange;
    const previous = new Set(args.previousIndices);
    return inRange.filter((index) => previous.has(index));
}
