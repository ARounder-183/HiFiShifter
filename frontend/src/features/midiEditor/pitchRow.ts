import { clampMidiChannel, clampPitchValue } from "./clamps";
/**
 * 音高来源的**派生行**：已烘焙音符 → 逐段音高（纯函数，无 React、无 DOM）。
 *
 * # 这个模块回答什么
 *
 * "一条当音高来源的 MIDI take，在某一秒**响什么音高**"。答案是逐段常量：每一段
 * 里挑出一枚音符，段的边界是所有起止时刻。它有三个消费者（时间轴 body、参数
 * 编辑器、MIDI 卷帘），三个表面画的是**同一串点** —— 这是 I29。
 *
 * # 为什么显示侧也要一份实现
 *
 * 音频侧的派生行由内核 `MidiTakeData::flatten_with` 决定，那是唯一决定"装配时
 * 用什么音高"的实现。显示侧**不得不**再写一份，因为派生线必须在**手势期间**
 * 跟着草稿走（拖一枚音符，线在同一帧内改 y），而手势期间不可能等一次 IPC。
 *
 * 于是规则是"一份规则、两份实现、一份夹具"：
 *
 * | 侧 | 实现 | 职责 |
 * |---|---|---|
 * | 音频 | 内核 `flatten_with` | 决定"装配时用什么音高" |
 * | 显示 | 本文件的 `derivePitchRow` | 决定"画什么" |
 * | 两侧 | `frontend/tests/fixtures/pitch-row/*.json` | 逐段断言，容差 1e-6 |
 *
 * 与仓库既有的 `IPC adapter` / `parity fixture` 做法同源：允许两份代码，不允许
 * 两份**行为**。
 *
 * # 三个必须与内核逐位相同的细节
 *
 * 1. **并列取值**：同时发声且音高相同的一堆音符里，取最高音时选**最后一个**、
 *    取最低音时选**第一个**（Rust 的 `max_by` / `min_by` 的承诺）。选错只会让
 *    力度 / 通道跟着变 —— 而通道决定派生线的颜色。
 * 2. **边界去重**：相邻边界相距 <= 1e-9 视为同一时刻，且比较对象是"最后一个
 *    保留下来的值"（`Vec::dedup_by` 的语义），不是"前一个元素"。
 * 3. **相邻段合并**：同通道、同音高（1e-6）、首尾相接（1e-6）合并成一段。
 */
import type { MidiExpressionEvent } from "./types";
import {
    clampPitchSourceMask,
    type MidiPitchSourceOptions,
    MIDI_PITCH_SOURCE_CHANNEL_COUNT,
} from "./pitchSource";

/** 派生行的一段：`[startSec, endSec)` 内响 `note`。 */
export interface MidiPitchRowSegment {
    readonly startSec: number;
    readonly endSec: number;
    /** 可为小数（弯音烘焙的结果）。 */
    readonly note: number;
    readonly velocity: number;
    readonly channel: number;
}

/**
 * 派生只读这几个字段：时间、音高、力度、通道、静音。
 *
 * 结构类型而不是 `MidiNote`：时间轴手里的是 `clip.midiTakeNoteData`（载荷形状，
 * 字段可选），卷帘手里的是 `snapshot.data.notes`（`MidiNote`）。两者都满足它。
 */
export interface BakedNoteLike {
    readonly startSec: number;
    readonly endSec: number;
    readonly note: number;
    readonly velocity?: number;
    readonly channel?: number;
    readonly muted?: boolean;
}

/**
 * **已经烘焙过弯音**的音符。
 *
 * 【为什么要包一层】两条输入路径的"是否已烘焙"不同：
 *
 * | 路径 | 输入 | 是否要 `bakePitchBends` |
 * |---|---|---|
 * | 卷帘 / 参数编辑器（有快照） | `snapshot.data.notes`（**名义**音高） | **要** |
 * | 时间轴（只有 clip 载荷） | `clip.midiTakeNoteData`（= 内核 `baked_notes()`） | **不要** |
 *
 * 再烘一次就是烘两遍（颤音变成两倍深度）。用一层包装把"我给的是哪一种"写进
 * 类型里，写错就编译不过 —— 比在注释里写"记得别烘"可靠。
 */
export interface BakedNotes {
    readonly notes: readonly BakedNoteLike[];
}

/**
 * 内核已经烘焙好的音符（时间轴的 `midiTakeNoteData` = `baked_notes()`）→ 本模块
 * 的输入。**不要**再传给 `bakePitchBends`：那会烘两遍，颤音变成两倍深度。
 */
export function bakedNotesFromKernel(notes: readonly BakedNoteLike[]): BakedNotes {
    return { notes };
}

/** 空派生行（共享引用：调用方可以拿它做 `=== ` 判空，省掉一次渲染）。 */
export const EMPTY_PITCH_ROW: readonly MidiPitchRowSegment[] = Object.freeze([]);

/** 音符的**参与状态**（I31）：驱动派生 / 被静音 / 通道不在掩码内。 */
export type MidiPitchParticipation = "in" | "muted" | "channel";

/**
 * 一枚音符在派生里的参与状态 —— 绘制与派生读**同一个函数**（I31）。
 *
 * 顺序即优先级：`muted` 先于 `channel`。一枚既静音又被掩码排除的音符画成
 * "静音"（中性灰 + 斜线），因为"用户显式关掉了它"比"它的通道不在掩码里"
 * 更接近用户的心智模型。
 */
export function pitchSourceParticipation(
    note: { readonly muted?: boolean; readonly channel?: number },
    options: MidiPitchSourceOptions,
): MidiPitchParticipation {
    if (note.muted === true) return "muted";
    const channel = Math.round(note.channel ?? 0);
    // 越界通道按"开"处理，与内核 `channel_enabled` 一致（旧数据不得被吞掉）。
    if (!(channel >= MIDI_PITCH_SOURCE_CHANNEL_COUNT)) {
        const mask = clampPitchSourceMask(options.channels);
        if ((mask & (1 << channel)) === 0) return "channel";
    }
    return "in";
}

// ========================================
// 弯音烘焙
// ========================================

interface BakeCacheEntry {
    readonly expression: readonly MidiExpressionEvent[];
    readonly rangesKey: string;
    readonly baked: BakedNotes;
}

/** 按 notes 数组引用缓存：手势期间每帧都会调用，但输入数组在两次编辑之间不变。 */
const bakeCache = new WeakMap<readonly BakedNoteLike[], BakeCacheEntry>();

const DEFAULT_BEND_RANGE = 2;

function bendRangeFor(ranges: readonly number[], channel: number): number {
    const value = ranges[channel];
    return Number.isFinite(value) ? value : DEFAULT_BEND_RANGE;
}

/**
 * 把弯音写进音高并按事件切分 —— 与内核 `MidiTakeData::baked_notes` 同一规则。
 *
 * 没有弯音事件时**原样返回**（与内核同一条短路）：那条路径上绝大多数 take 都走
 * 这里，克隆一次 5000 枚音符是白花钱。
 */
export function bakePitchBends(
    notes: readonly BakedNoteLike[],
    expression: readonly MidiExpressionEvent[],
    pitchBendRanges: readonly number[],
): BakedNotes {
    const rangesKey = pitchBendRanges.join(",");
    const cached = bakeCache.get(notes);
    if (cached && cached.expression === expression && cached.rangesKey === rangesKey) {
        return cached.baked;
    }
    const hasBend = expression.some((event) => event.kind.type === "pitch_bend");
    let baked: BakedNotes;
    if (!hasBend) {
        baked = { notes };
    } else {
        const out: BakedNoteLike[] = [];
        for (const note of notes) {
            const channel = clampMidiChannel(note.channel ?? 0);
            const range = bendRangeFor(pitchBendRanges, channel);
            const bendValue = (value: number): number =>
                Math.max(-96, Math.min(96, (value / 8192) * range));
            const points: Array<{ time: number; bend: number }> = [];
            for (const event of expression) {
                const kind = event.kind;
                if (kind.type !== "pitch_bend") continue;
                if (Math.round(kind.channel) !== channel) continue;
                if (!(event.timeSec <= note.endSec && event.timeSec > note.startSec)) continue;
                points.push({ time: event.timeSec, bend: bendValue(kind.value) });
            }
            points.sort((a, b) => a.time - b.time);
            /*
             * 起点处的弯音值 = `time <= note.startSec` 的**最后一个**事件。
             * 注意遍历顺序是 `expression` 的原始顺序（与内核的 `.last()` 相同），
             * 不是按时间排序后的最后一个 —— 正常情况下两者一致，而按原始顺序
             * 才能在内核没有排序时也逐位相同。
             */
            let bend = 0;
            for (const event of expression) {
                if (event.timeSec > note.startSec) continue;
                const kind = event.kind;
                if (kind.type !== "pitch_bend") continue;
                if (Math.round(kind.channel) !== channel) continue;
                bend = bendValue(kind.value);
            }
            let cursor = note.startSec;
            for (const point of points) {
                if (point.time > cursor + 1e-9) {
                    out.push({
                        ...note,
                        channel,
                        startSec: cursor,
                        endSec: point.time,
                        note: clampPitchValue(note.note + bend),
                    });
                }
                cursor = point.time;
                bend = point.bend;
            }
            if (note.endSec > cursor + 1e-9) {
                out.push({
                    ...note,
                    channel,
                    startSec: cursor,
                    endSec: note.endSec,
                    note: clampPitchValue(note.note + bend),
                });
            }
        }
        out.sort((a, b) => a.startSec - b.startSec);
        baked = { notes: out };
    }
    bakeCache.set(notes, { expression, rangesKey, baked });
    return baked;
}

// ========================================
// 派生行
// ========================================

interface IndexHeap {
    readonly size: () => number;
    readonly push: (index: number) => void;
    readonly peek: () => number | undefined;
    readonly pop: () => number | undefined;
}

/**
 * 最小索引堆（`less` 换成反向比较即为最大堆）。
 *
 * 【为什么不是排序数组】派生压平需要"当前在响的音符里的最小 / 最大"，而活动
 * 集合每个边界都要增删一次。有序数组的 `splice` 是 O(n) 搬移，20000 枚音符
 * 会退化成 O(n²) —— 正是内核这一轮修掉的病。堆是 O(log n)，且"删除"可以偷懒：
 * 元素只会在自己的结束时刻被删一次，用一个 `alive` 标记 + 出堆时跳过即可。
 */
function createIndexHeap(less: (a: number, b: number) => boolean): IndexHeap {
    const data: number[] = [];
    const swap = (i: number, j: number): void => {
        const value = data[i]!;
        data[i] = data[j]!;
        data[j] = value;
    };
    const siftUp = (start: number): void => {
        let index = start;
        while (index > 0) {
            const parent = (index - 1) >> 1;
            if (!less(data[index]!, data[parent]!)) break;
            swap(index, parent);
            index = parent;
        }
    };
    const siftDown = (start: number): void => {
        let index = start;
        for (;;) {
            const left = index * 2 + 1;
            const right = left + 1;
            let best = index;
            if (left < data.length && less(data[left]!, data[best]!)) best = left;
            if (right < data.length && less(data[right]!, data[best]!)) best = right;
            if (best === index) break;
            swap(index, best);
            index = best;
        }
    };
    return {
        size: () => data.length,
        push: (index) => {
            data.push(index);
            siftUp(data.length - 1);
        },
        peek: () => data[0],
        pop: () => {
            const top = data[0];
            const last = data.pop();
            if (data.length > 0 && last !== undefined) {
                data[0] = last;
                siftDown(0);
            }
            return top;
        },
    };
}

interface RowCacheEntry {
    readonly row: readonly MidiPitchRowSegment[];
}

/** 每份烘焙数组最多保留 4 份规则变体（与曲线缓存同值）。 */
const PITCH_ROW_CACHE_MAX_PER_BAKED = 4;
const rowCache = new WeakMap<readonly BakedNoteLike[], Map<string, RowCacheEntry>>();

/**
 * 已烘焙音符 → 派生行（与内核 `flatten_with` 同一规则，O(n log n)）。
 *
 * 扫描线的等价性推导见内核同名函数的注释；这里只重复一句：边界是去重后的
 * 起止时刻，"走过边界时先移除在此结束的、再加入在此开始的"恰好给出该区间的
 * 活动集合。
 */
export function derivePitchRow(
    baked: BakedNotes,
    options: MidiPitchSourceOptions,
): readonly MidiPitchRowSegment[] {
    const notes = baked.notes;
    const key = `${clampPitchSourceMask(options.channels)}|${options.flatten}`;
    let inner = rowCache.get(notes);
    if (!inner) {
        inner = new Map();
        rowCache.set(notes, inner);
    }
    const hit = inner.get(key);
    if (hit) return hit.row;

    const row = derivePitchRowUncached(notes, options);
    if (inner.size >= PITCH_ROW_CACHE_MAX_PER_BAKED) {
        const oldest = inner.keys().next().value;
        if (oldest !== undefined) inner.delete(oldest);
    }
    inner.set(key, { row });
    return row;
}

function derivePitchRowUncached(
    notes: readonly BakedNoteLike[],
    options: MidiPitchSourceOptions,
): readonly MidiPitchRowSegment[] {
    const source: BakedNoteLike[] = [];
    for (const note of notes) {
        // 绘制与派生读**同一个**判据（I31）：静音与通道掩码在这里一次判完。
        if (pitchSourceParticipation(note, options) !== "in") continue;
        source.push(note);
    }
    if (source.length === 0) return EMPTY_PITCH_ROW;

    const times: number[] = [];
    for (const note of source) {
        times.push(note.startSec, note.endSec);
    }
    times.sort((a, b) => a - b);
    const bounds: number[] = [];
    for (const time of times) {
        const last = bounds[bounds.length - 1];
        if (last === undefined || Math.abs(time - last) > 1e-9) bounds.push(time);
    }
    const boundIndex = (time: number): number => {
        let low = 0;
        let high = bounds.length;
        while (low < high) {
            const mid = (low + high) >> 1;
            if (bounds[mid]! <= time) low = mid + 1;
            else high = mid;
        }
        return Math.max(0, low - 1);
    };

    const startsAt: number[][] = Array.from({ length: bounds.length }, () => []);
    const stopsAt: number[][] = Array.from({ length: bounds.length }, () => []);
    for (let index = 0; index < source.length; index += 1) {
        const note = source[index]!;
        startsAt[boundIndex(note.startSec)]!.push(index);
        stopsAt[boundIndex(note.endSec)]!.push(index);
    }

    const compare = (a: number, b: number): boolean => {
        const left = source[a]!;
        const right = source[b]!;
        if (left.note !== right.note) return left.note < right.note;
        return a < b;
    };
    const alive = new Uint8Array(source.length);
    const minHeap = createIndexHeap(compare);
    const maxHeap = createIndexHeap((a, b) => compare(b, a));
    const peekAlive = (heap: IndexHeap): number | undefined => {
        for (;;) {
            const top = heap.peek();
            if (top === undefined) return undefined;
            if (alive[top]) return top;
            heap.pop();
        }
    };

    const row: MidiPitchRowSegment[] = [];
    for (let index = 0; index < bounds.length; index += 1) {
        for (const noteIndex of stopsAt[index]!) alive[noteIndex] = 0;
        for (const noteIndex of startsAt[index]!) {
            alive[noteIndex] = 1;
            minHeap.push(noteIndex);
            maxHeap.push(noteIndex);
        }
        const start = bounds[index]!;
        const end = bounds[index + 1];
        if (end === undefined) break;
        if (end <= start + 1e-9) continue;
        const selectedIndex =
            options.flatten === "lowest" ? peekAlive(minHeap) : peekAlive(maxHeap);
        if (selectedIndex === undefined) continue;
        const selected = source[selectedIndex]!;
        const last = row[row.length - 1];
        if (
            last &&
            last.channel === (selected.channel ?? 0) &&
            Math.abs(last.endSec - start) <= 1e-6 &&
            Math.abs(last.note - selected.note) <= 1e-6
        ) {
            row[row.length - 1] = { ...last, endSec: end };
            continue;
        }
        row.push({
            startSec: start,
            endSec: end,
            note: selected.note,
            velocity: selected.velocity ?? 100,
            channel: selected.channel ?? 0,
        });
    }
    return row.length === 0 ? EMPTY_PITCH_ROW : row;
}
