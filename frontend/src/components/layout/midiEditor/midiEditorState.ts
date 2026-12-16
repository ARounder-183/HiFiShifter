import { clampNoteVelocity, MIDI_NOTE_VELOCITY_MAX } from "../../../features/midiEditor/clamps";
/**
 * MIDI 音符编辑器的**状态层**（纯逻辑，node 可测）：约束、ops、差异、选择、批量变换。
 *
 * # 这一层为什么不碰 React
 *
 * "这一批 op 应用之后音符表是什么"是一个**纯函数问题**：给定旧表与 op 列表，答案
 * 唯一。写成纯函数之后，撤销 / 重做 / 本地预览都只是重算一次，不需要维护增量状态。
 *
 * # 与 `midiNotePlans` 的分工
 *
 * 计划器回答"拖动之后音符在哪"；本文件回答"这些音符怎么提交、怎么比较、怎么选"。
 * 两者共享的只有 `MIDI_TIME_EPS_SEC` 与几条下标工具。
 */
import {
    fromBackendNote,
    toBackendNote,
    type MidiEditOp,
    type MidiNote,
} from "../../../features/midiEditor/types";
import { MIDI_TIME_MAX_SEC } from "../../../features/midiEditor/takeLength";
import { MIDI_TIME_EPS_SEC, normalizeIndices } from "./midiNotePlans";

/** 主音符：选区里最早开始的那一枚（同起点时取下标最小者）。 */
export function primaryIndexOf(notes: readonly MidiNote[], indices: readonly number[]): number {
    let best = -1;
    for (const index of indices) {
        const note = notes[index];
        if (!note) continue;
        if (best < 0) {
            best = index;
            continue;
        }
        const current = notes[best]!;
        if (note.startSec < current.startSec - 1e-9) best = index;
    }
    return best >= 0 ? best : (indices[0] ?? -1);
}

/**
 * 夹取一组**新**音符（插入路径）。
 *
 * 起点落在 0 之前（或夹完长度不足）的音符被丢弃 —— 那是"这些新音符里有哪些放得下"。
 */
export function clampNotesToTimeRange(
    notes: readonly MidiNote[],
    minLengthSec: number,
): MidiNote[] {
    const min = Math.max(1e-6, Math.min(minLengthSec, MIDI_TIME_MAX_SEC));
    const out: MidiNote[] = [];
    for (const note of notes) {
        if (!Number.isFinite(note.startSec)) continue;
        if (note.startSec < -MIDI_TIME_EPS_SEC) continue;
        if (note.startSec >= MIDI_TIME_MAX_SEC - 1e-9) continue;
        const startSec = Math.min(note.startSec, MIDI_TIME_MAX_SEC - min);
        const endSec = Math.min(MIDI_TIME_MAX_SEC, Math.max(note.endSec, startSec + min));
        out.push(endSec > startSec + 1e-9 ? { ...note, startSec, endSec } : note);
    }
    return out;
}

/** 两组音符是否因为夹取而不同（用来决定要不要给"已截断"提示）。 */
export function timeRangeChanged(before: readonly MidiNote[], after: readonly MidiNote[]): boolean {
    if (before.length !== after.length) return true;
    for (let index = 0; index < before.length; index += 1) {
        const a = before[index]!;
        const b = after[index]!;
        if (Math.abs(a.startSec - b.startSec) > MIDI_TIME_EPS_SEC) return true;
        if (Math.abs(a.endSec - b.endSec) > MIDI_TIME_EPS_SEC) return true;
    }
    return false;
}

/**
 * 擦除：把一个下标加进"已删除"集合。
 *
 * 去重是必需的 —— 指针在同一个音符上抖动会连续触发多次 move，
 * 不去重就会把同一个下标塞进去好几次（提交时内核会拒绝重复删除）。
 *
 * @returns 集合是否发生变化（`false` = 已经删过，调用方可以跳过重绘）。
 */
export function addErasedIndex(target: Set<number>, index: number): boolean {
    if (!Number.isInteger(index) || index < 0) return false;
    if (target.has(index)) return false;
    target.add(index);
    return true;
}

/**
 * 框选矩形在**内容坐标**里的归一化。
 *
 * 【为什么不是像素】框选的锚点属于内容：滚动只改变它的屏幕投影，不改变它指向的
 * 那一刻。旧实现存视口坐标，于是“拖到边缘自动滚屏”时锚点留在屏幕上不动，框看
 * 起来不跟时间轴走（见计划 §1.6）。
 */
export function normalizeContentRect(
    a: { readonly sec: number; readonly pitch: number },
    b: { readonly sec: number; readonly pitch: number },
): { startSec: number; endSec: number; lowPitch: number; highPitch: number } {
    return {
        startSec: Math.min(a.sec, b.sec),
        endSec: Math.max(a.sec, b.sec),
        lowPitch: Math.min(a.pitch, b.pitch),
        highPitch: Math.max(a.pitch, b.pitch),
    };
}

/**
 * 把"改完之后的编辑补丁"在本地套用一遍（乐观层用）。
 *
 * 【为什么需要】手势松手到 IPC ack 之间，画布必须画**改完之后**的样子。若只有
 * ops、没有本地结果，就只能先清掉草稿回到旧快照 —— 用户看到的正是"先闪回原位、
 * 再跳到新位置"（见计划 §1.4）。
 *
 * 返回 null = 含未知 op（本地不敢猜）。调用方应当退回“等 ack 再重读”，
 * 而不是画一个猜出来的结果。
 */
export function applyMidiOpsLocally(
    base: readonly MidiNote[],
    ops: readonly MidiEditOp[],
): MidiNote[] | null {
    let notes: MidiNote[] = [...base];
    for (const op of ops) {
        switch (op.type) {
            case "replace_notes":
                notes = op.notes.map(fromBackendNote);
                break;
            case "update_notes": {
                const next = [...notes];
                for (const update of op.updates) {
                    if (update.index < 0 || update.index >= next.length) return null;
                    next[update.index] = fromBackendNote(update.note);
                }
                notes = next;
                break;
            }
            case "insert_notes":
                notes = [...notes, ...op.notes.map(fromBackendNote)];
                break;
            case "remove_notes": {
                const drop = new Set(op.indices);
                notes = notes.filter((_note, index) => !drop.has(index));
                break;
            }
            case "set_length":
                break;
            /*
             * 控制器事件整表替换：**不改变音符表**。
             *
             * 【为什么不是 default: null】乐观层要能接受这条 op —— 音符没动，
             * 但控制器行的草稿必须能立即上屏（草稿由 `expressionDraftRef` 持有，
             * 这里只需承认"这个补丁本地认识"）。返回 null 会让提交路径退回
             * "等 ack 再重读"，用户画完一笔会先看到曲线闪回。
             */
            case "set_expression":
                break;
            default:
                return null;
        }
    }
    return notes;
}

/** 两枚音符是否在"会写进后端"的字段上不同。 */
export function notesDiffer(a: MidiNote | undefined, b: MidiNote | undefined): boolean {
    if (!a || !b) return a !== b;
    return (
        Math.abs(a.startSec - b.startSec) > 1e-9 ||
        Math.abs(a.endSec - b.endSec) > 1e-9 ||
        Math.round(a.note) !== Math.round(b.note) ||
        Math.round(a.velocity) !== Math.round(b.velocity) ||
        Math.round(a.channel) !== Math.round(b.channel) ||
        a.muted !== b.muted ||
        Math.round(a.releaseVelocity) !== Math.round(b.releaseVelocity)
    );
}

/** 变更过的音符（`update_notes` 的载荷）。 */
export function diffNoteUpdates(
    base: readonly MidiNote[],
    next: readonly MidiNote[],
): Array<{ index: number; note: MidiNote }> {
    const updates: Array<{ index: number; note: MidiNote }> = [];
    const count = Math.min(base.length, next.length);
    for (let index = 0; index < count; index += 1) {
        if (notesDiffer(base[index], next[index])) {
            updates.push({ index, note: next[index]! });
        }
    }
    return updates;
}

// ── 选区命令（P2）────────────────────────────────────────────────────
/*
 * 三条选择命令共用同一条纪律：**纯函数只回答"哪些下标"**。
 *
 * handle 只在模型边界上转换一次（`handlesOfIndices`），因此这里不 import
 * `midiNoteIdentity` —— 否则"下标 → 值键"的转换会散到三个纯函数里，
 * 每加一条选择命令就多一处可能拼错的键。
 */

/** 选中集合里所有音高对应的全部音符（去重后的音高集合）。 */
export function indicesByPitch(notes: readonly MidiNote[], pitches: Iterable<number>): number[] {
    const wanted = new Set<number>();
    for (const pitch of pitches) {
        if (Number.isFinite(pitch)) wanted.add(Math.round(pitch));
    }
    if (wanted.size === 0) return [];
    const out: number[] = [];
    notes.forEach((note, index) => {
        if (wanted.has(Math.round(note.note))) out.push(index);
    });
    return out;
}

/**
 * 选中集合里所有力度对应的全部音符（"这一撮都是 96"）。
 *
 * 【为什么按整数比较】力度是 0..127 的整数；绘制路径上它可能以浮点出现
 * （斜坡插值），但用户看到的永远是整数 —— 按浮点相等匹配会漏掉一半。
 */
export function indicesByVelocity(
    notes: readonly MidiNote[],
    velocities: Iterable<number>,
): number[] {
    const wanted = new Set<number>();
    for (const velocity of velocities) {
        if (Number.isFinite(velocity)) wanted.add(Math.round(velocity));
    }
    if (wanted.size === 0) return [];
    const out: number[] = [];
    notes.forEach((note, index) => {
        if (wanted.has(Math.round(note.velocity))) out.push(index);
    });
    return out;
}

/**
 * 选中集合里所有**时长**对应的全部音符（"这一撮都是 1/16"）。
 *
 * 【为什么用容差而不是相等】时长是浮点秒（`endSec - startSec`），同一个 1/16
 * 在不同的网格换算下会差最后几位。按 1ms 容差匹配才与"看起来一样长"一致。
 */
export function indicesByLength(
    notes: readonly MidiNote[],
    lengths: Iterable<number>,
    toleranceSec = 1e-3,
): number[] {
    const wanted: number[] = [];
    for (const length of lengths) {
        if (Number.isFinite(length) && length >= 0) wanted.push(length);
    }
    if (wanted.length === 0) return [];
    const out: number[] = [];
    notes.forEach((note, index) => {
        const length = Math.max(0, note.endSec - note.startSec);
        if (wanted.some((target) => Math.abs(target - length) <= toleranceSec)) out.push(index);
    });
    return out;
}

/** 选中集合里所有通道对应的全部音符。 */
export function indicesByChannel(notes: readonly MidiNote[], channels: Iterable<number>): number[] {
    const wanted = new Set<number>();
    for (const channel of channels) {
        if (Number.isFinite(channel)) wanted.add(Math.round(channel) & 15);
    }
    if (wanted.size === 0) return [];
    const out: number[] = [];
    notes.forEach((note, index) => {
        if (wanted.has(Math.round(note.channel) & 15)) out.push(index);
    });
    return out;
}

// ── 长度工具（M-03）──────────────────────────────────────────────────
/*
 * DAW 里"一键到下一个 / 到末端"是两条独立命令，而不是"打开连奏对话框、选一个
 * 模式、点确定"。连奏对话框仍然存在（它一次能改整批，且能加重叠量），但最高频的
 * 那两个动作不该藏在一个模态里。
 *
 * 两条命令都**只改终点**：起点是用户排好的位置，改它等于移动音符。
 */

/**
 * 每枚音符的终点延到**同通道下一个音符的起点**（没有下一个则到**内容末端**）。
 *
 * 【为什么按通道找】不同通道是不同声部：让长笛的音符延到中提琴的起点，会在
 * 两条声部之间造出一个没人写过的长音。
 *
 * 【为什么收口是内容末端】"连奏到下一枚"在没有下一枚时需要一条终点线，而这里
 * 唯一有意义的终点线是**内容长度**：它既是用户设过的数，也是这条 take 的循环点。
 * 旧实现用的是画布长度（内容 + 1 小节）—— 又一个用户没设过的派生数。
 */
export function lengthToNextNote(args: {
    readonly notes: readonly MidiNote[];
    readonly indices: readonly number[];
    readonly minLengthSec: number;
    readonly contentEndSec: number;
}): MidiNote[] {
    const indices = normalizeIndices(args.indices, args.notes.length);
    if (indices.length === 0) return args.notes.slice();
    const minLength = Math.max(1e-3, Number(args.minLengthSec) || 1e-3);
    const contentEnd = Number.isFinite(args.contentEndSec)
        ? args.contentEndSec
        : Number.POSITIVE_INFINITY;
    // 每通道的起点表（升序）：一次排序换掉每枚音符一次全扫。
    const startsByChannel = new Map<number, number[]>();
    for (const note of args.notes) {
        const channel = Math.round(note.channel) & 15;
        const list = startsByChannel.get(channel) ?? [];
        list.push(note.startSec);
        startsByChannel.set(channel, list);
    }
    for (const list of startsByChannel.values()) list.sort((a, b) => a - b);
    const nextStartAfter = (channel: number, sec: number): number | null => {
        const list = startsByChannel.get(channel);
        if (!list) return null;
        for (const start of list) {
            if (start > sec + 1e-9) return start;
        }
        return null;
    };
    const selected = new Set(indices);
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const channel = Math.round(note.channel) & 15;
        const next = nextStartAfter(channel, note.startSec);
        const endSec = Math.min(next ?? contentEnd, contentEnd);
        return {
            ...note,
            endSec: Math.max(note.startSec + minLength, endSec),
        };
    });
}

// ── 变换（P2）────────────────────────────────────────────────────────
/*
 * 三个变换都只改"写进后端的字段"（起点 / 终点 / 力度），且都保持表长不变 ——
 * 于是调用方永远只需要一条 `update_notes`（一个手势一个撤销单元）。
 */

/**
 * 确定性噪声：同一个 `seed + index + salt` 永远得到同一个 [-1, 1) 值。
 *
 * 【为什么不用 Math.random】人性化必须是**可复现**的：同一批音符、同一个种子，
 * 结果必须逐位一致，否则单测只能断言"大概在范围内"，而"重复执行会累积漂移"
 * 这类真实缺陷就永远测不出来。
 */
function unitNoise(seed: number, index: number, salt: number): number {
    let value =
        (Math.imul(seed | 0, 0x9e3779b1) ^
            Math.imul(index + 1, 0x85ebca6b) ^
            Math.imul(salt, 0xc2b2ae35)) >>>
        0;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    const unit = ((value ^ (value >>> 14)) >>> 0) / 4294967296;
    return unit * 2 - 1;
}

/**
 * 人性化的固定种子。
 *
 * 【为什么是常量而不是随机数】见上：同一批音符重复执行必须得到同一组偏移，
 * 否则"人性化两次"会变成不可复现的漂移，用户也无法用撤销/重做比较结果。
 */
export const MIDI_HUMANIZE_SEED = 0x51ed270b;

/** 人性化：力度 ±velocityRange、时间 ±timingRangeSec（确定性种子）。 */
export function humanizeNotes(args: {
    readonly notes: readonly MidiNote[];
    readonly indices: readonly number[];
    /** 力度抖动半径（0..127）；0 = 不改力度。 */
    readonly velocityRange: number;
    /** 时间抖动半径（秒）；0 = 不改时间。 */
    readonly timingRangeSec: number;
    readonly seed: number;
}): MidiNote[] {
    const selected = new Set(normalizeIndices(args.indices, args.notes.length));
    const velocityRange = Number.isFinite(args.velocityRange)
        ? clampNoteVelocity(Math.abs(args.velocityRange))
        : 0;
    const timingRange = Number.isFinite(args.timingRangeSec) ? Math.max(0, args.timingRangeSec) : 0;
    const seed = Number.isFinite(args.seed) ? Math.round(args.seed) : 0;
    return args.notes.map((note, index) => {
        if (!selected.has(index)) return note;
        // 【为什么力度下限是 1】0 在 MIDI 里是 note-off，不是"很轻的音"。
        const velocity = Math.min(
            MIDI_NOTE_VELOCITY_MAX,
            Math.max(1, Math.round(note.velocity + unitNoise(seed, index, 1) * velocityRange)),
        );
        const shift = timingRange > 0 ? unitNoise(seed, index, 2) * timingRange : 0;
        const start = Math.max(0, note.startSec + shift);
        return {
            ...note,
            velocity,
            startSec: start,
            endSec: Math.max(start + 1e-4, note.endSec + shift),
        };
    });
}

/**
 * 反向：在选区的时间范围内镜像每一枚音符的起止。
 *
 * `range` 由调用方从**选区本身**算出（最早起点 → 最晚终点），因此反向后的整组
 * 仍落在同一段时间里，不会跑到片段外面。
 */
export function reverseNotes(
    notes: readonly MidiNote[],
    indices: readonly number[],
    range: { readonly startSec: number; readonly endSec: number },
): MidiNote[] {
    const selected = new Set(normalizeIndices(indices, notes.length));
    const start = Math.min(range.startSec, range.endSec);
    const end = Math.max(range.startSec, range.endSec);
    const sum = start + end;
    return notes.map((note, index) => {
        if (!selected.has(index)) return note;
        const nextStart = Math.max(0, sum - note.endSec);
        return {
            ...note,
            startSec: nextStart,
            endSec: Math.max(nextStart + 1e-4, sum - note.startSec),
        };
    });
}

/**
 * 删除重叠：同音高、同通道的相邻音符，后一枚起点早于前一枚终点时收前一枚的终点。
 *
 * 【为什么只在**选中集合内部**比较】未选中的音符是用户没要求改的上下文；
 * 拿它们去裁选中音符会让"我只选了这三个"变成"我的和弦被旁边的音削掉了"。
 * 【为什么按 (音高, 通道) 分组】不同音高叠在一起是和弦，不是重叠。
 */
export function removeOverlaps(notes: readonly MidiNote[], indices: readonly number[]): MidiNote[] {
    const selected = normalizeIndices(indices, notes.length);
    const groups = new Map<string, number[]>();
    for (const index of selected) {
        const note = notes[index]!;
        const key = Math.round(note.note) + ":" + (Math.round(note.channel) & 15);
        const group = groups.get(key);
        if (group) group.push(index);
        else groups.set(key, [index]);
    }
    const trims = new Map<number, number>();
    for (const group of groups.values()) {
        group.sort((a, b) => {
            const diff = notes[a]!.startSec - notes[b]!.startSec;
            return diff !== 0 ? diff : notes[a]!.endSec - notes[b]!.endSec;
        });
        for (let position = 1; position < group.length; position += 1) {
            const previousIndex = group[position - 1]!;
            const current = notes[group[position]!]!;
            const previous = notes[previousIndex]!;
            if (current.startSec >= previous.endSec - 1e-9) continue;
            trims.set(
                previousIndex,
                Math.max(previous.startSec + 1e-4, Math.min(previous.endSec, current.startSec)),
            );
        }
    }
    if (trims.size === 0) return [...notes];
    return notes.map((note, index) => {
        const end = trims.get(index);
        return end == null ? note : { ...note, endSec: end };
    });
}

/**
 * `next` 是不是 `base` 的**原样前缀 + 追加**。
 *
 * 【为什么按"原样"而不是"相同"】追加之后 base 里的每一枚都应当**逐字段不变**；
 * 若某枚也变了，那就是"追加 + 改动"的混合写入，只能整表替换。
 */
function isAppend(base: readonly MidiNote[], next: readonly MidiNote[]): boolean {
    for (let index = 0; index < base.length; index += 1) {
        if (notesDiffer(base[index], next[index])) return false;
    }
    return true;
}

/**
 * 把"改完之后的整份音符表"翻译成**最小**编辑补丁。
 *
 * 【为什么不能一律 replace_notes】1000 个音符时一次提交要序列化 1000 个对象，
 * 而实际改动常常只有一两个。长度不变时只发改动过的 `update_notes`；
 * 只有长度真的变了（插入 / 删除 / 合并）才退回 `replace_notes`。
 */
export function buildOpsForNextNotes(
    base: readonly MidiNote[],
    next: readonly MidiNote[],
): MidiEditOp[] {
    if (next.length !== base.length) {
        /*
         * 末尾追加（画 / 粘贴 / 导入）：只发新增的那些。
         *
         * 【为什么值得单独认出来】一次粘贴 1000 枚音符进一份 1000 枚的 take，
         * `replace_notes` 要序列化 2000 个对象，而实际只多了 1000 个 —— 而且
         * 后端会把整表重写一遍（撤销记录、content hash 全部按整表算）。
         */
        if (next.length > base.length && isAppend(base, next)) {
            return [{ type: "insert_notes", notes: next.slice(base.length).map(toBackendNote) }];
        }
        return [{ type: "replace_notes", notes: next.map(toBackendNote) }];
    }
    const updates = diffNoteUpdates(base, next);
    if (updates.length === 0) return [];
    return [
        {
            type: "update_notes",
            updates: updates.map((entry) => ({
                index: entry.index,
                note: toBackendNote(entry.note),
            })),
        },
    ];
}

/*
 * 计划器住在新文件里，但**对外仍然是 `midiEditorState` 的一部分**：
 * 四十多个调用点、十份单测都按这个名字 import。re-export 让拆分对它们不可见，
 * 也让"这一层只有一扇门"仍然成立。
 */
export {
    MIDI_TIME_EPS_SEC,
    minNoteLengthSec,
    normalizeIndices,
    pinNoteToTimeRange,
    pinNotesToTimeRange,
    planDrawNote,
    planMoveNotes,
    planResizeNotes,
    planVelocity,
} from "./midiNotePlans";
export type { MidiDragPlan, VelocityEdit } from "./midiNotePlans";
