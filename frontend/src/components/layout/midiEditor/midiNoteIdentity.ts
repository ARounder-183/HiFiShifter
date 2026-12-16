/**
 * 音符在**选区**里的身份：值键 + 同值序号（`MidiNoteHandle`）。
 *
 * # 为什么需要第四种键
 *
 * 卷帘里同时存在三种"这个音符是谁"：
 *
 * | 键 | 谁在用 | 稳定性 |
 * |---|---|---|
 * | 数组下标 | 编辑协议（`MidiEditOp` 的 `index`）、命中测试、绘制循环 | 只在**同一份快照**内稳定 |
 * | 值键（起点/终点/音高/通道） | 曾经被画布拿去做选区查询 | 逐字段相同的两枚音符**共用一个键** |
 * | handle（值键 + 同值序号） | 选区、`keepKeys`、撤销后重建 | 同一份表内稳定，且能区分重复音符 |
 *
 * 选区的语义是"用户指了哪几枚音符"，它必须能区分两枚完全相同的音符（否则
 * "选中第二枚"在结构上不可能）；而编辑协议的下标是**相对一份快照**的，它不该
 * 跨越快照。两者是不同的东西，所以必须有两个类型，而不是一个字符串到处用。
 *
 * # 一条边界
 *
 * **handle 只活在状态里，下标只活在绘制里。**
 *
 * 画布与力度行按下标循环，它们只需要"这一枚选没选中"这一个布尔；让它们自己去
 * 拼身份字符串，就必然出现"状态里存的是 handle、绘制里查的是值键"这种谁也没对齐
 * 谁的分叉（那正是 2026-12-03 审计的 D1：选中态从来没有上过屏）。因此：
 *
 * 1. 本模块是**唯一**构造 handle 的地方；
 * 2. 模型层用 `indicesOfHandles` 把选区换算成下标，交给绘制层；
 * 3. 绘制层只收 `ReadonlySet<number>`，不 import 本模块。
 *
 * # 为什么序号可以"收敛"
 *
 * 序号 = "在排序后的音符表里，这个值键第几次出现"。删掉 #0 之后 #1 会变成 #0 ——
 * 这不是缺陷，而是"值 + 序号"语义的必然结果：剩下的那一枚现在就是该值的第一枚。
 * `remapHandles` 因此把"序号已不存在、但值还在"的 handle 收敛到该值的最后一个可用
 * 序号上（见该函数的说明），这样"删掉同值音符里的第一枚"之后选区仍停在剩下的那枚上。
 */

import type { MidiNote } from "../../../features/midiEditor/types";

/**
 * 音符在选区里的身份。
 *
 * 【为什么是 branded string 而不是 interface】它要能直接进 `Set` / `Map` 做键（选区
 * 每帧都要查），而品牌类型让"把值键当 handle 用"在编译期就失败 —— 那正是 D1 的
 * 形态。品牌是零成本的：运行时它就是一个字符串。
 */
export type MidiNoteHandle = string & { readonly __midiNoteHandle: unique symbol };

/** 固定小数位（与写回后端的精度同量级；避免浮点抖动造出两个键）。 */
function fixed(value: number): string {
    return Number.isFinite(value) ? value.toFixed(6) : "0.000000";
}

/**
 * 值键：起点 + 终点 + 音高 + 通道（不含序号）。
 *
 * **不导出**：它是 handle 的内部前缀。绘制层拿不到它，也就不可能再出现
 * "用值键去查一个存 handle 的集合"。
 */
function valueKey(note: {
    readonly startSec: number;
    readonly endSec: number;
    readonly note: number;
    readonly channel: number;
}): string {
    return [
        fixed(note.startSec),
        fixed(note.endSec),
        String(Math.round(note.note)),
        String(Math.round(note.channel)),
    ].join(":");
}

/** 拼一个 handle（值键 + `#` + 序号）。 */
function makeHandle(base: string, occurrence: number): MidiNoteHandle {
    return (base + "#" + String(occurrence)) as MidiNoteHandle;
}

/** 从 handle 里取回值键前缀（只在本模块内用）。 */
function baseOf(handle: MidiNoteHandle): string {
    const index = handle.lastIndexOf("#");
    return index < 0 ? handle : handle.slice(0, index);
}

/**
 * 一份表里每个下标对应的 handle（O(n)，一次遍历）。
 *
 * @param notes 已按 (起点, 音高, 通道) 稳定排序的音符表。
 */
export function noteHandles(notes: readonly MidiNote[]): MidiNoteHandle[] {
    const seen = new Map<string, number>();
    const out: MidiNoteHandle[] = [];
    for (const note of notes) {
        const base = valueKey(note);
        const occurrence = seen.get(base) ?? 0;
        seen.set(base, occurrence + 1);
        out.push(makeHandle(base, occurrence));
    }
    return out;
}

/**
 * 单点查询：第 `index` 枚音符的 handle。
 *
 * 【为什么不复用 noteHandles】点击一枚音符时只为它算一个键，没必要为整表建 Map。
 * 代价是 O(index) 的扫描 —— 但只扫到 `index` 为止，且点击是低频事件。
 */
export function handleAt(notes: readonly MidiNote[], index: number): MidiNoteHandle | null {
    const target = notes[index];
    if (!target) return null;
    const base = valueKey(target);
    let occurrence = 0;
    for (let i = 0; i < index; i += 1) {
        const other = notes[i];
        if (other && valueKey(other) === base) occurrence += 1;
    }
    return makeHandle(base, occurrence);
}

/** handle 集合 → 下标（升序、已过滤失效项）。 */
export function indicesOfHandles(
    notes: readonly MidiNote[],
    handles: ReadonlySet<MidiNoteHandle>,
): number[] {
    if (handles.size === 0 || notes.length === 0) return [];
    const all = noteHandles(notes);
    const out: number[] = [];
    for (let index = 0; index < all.length; index += 1) {
        if (handles.has(all[index]!)) out.push(index);
    }
    return out;
}

/** 下标 → handle 集合（越界下标被忽略）。 */
export function handlesOfIndices(
    notes: readonly MidiNote[],
    indices: readonly number[],
): Set<MidiNoteHandle> {
    const out = new Set<MidiNoteHandle>();
    if (indices.length === 0 || notes.length === 0) return out;
    const all = noteHandles(notes);
    for (const index of indices) {
        const handle = all[index];
        if (handle) out.add(handle);
    }
    return out;
}

/**
 * 选区在**新表**上的重建（撤销 / 重读 / 回包之后）。
 *
 * 规则（顺序即语义）：
 *
 * 1. handle 在新表里原样存在 ⇒ 原样保留（同一份表上是恒等变换）；
 * 2. 值键还在、但序号已经不存在（同值音符被删掉了一枚）⇒ 收敛到该值键的**最后一个
 *    可用序号**。于是"删掉两枚相同音符里的第一枚"之后，选区仍停在剩下的那枚上。
 * 3. 值键也不在了 ⇒ 丢弃（那枚音符真的没了）。
 */
export function remapHandles(
    notes: readonly MidiNote[],
    handles: ReadonlySet<MidiNoteHandle>,
): Set<MidiNoteHandle> {
    const out = new Set<MidiNoteHandle>();
    if (handles.size === 0 || notes.length === 0) return out;
    const all = noteHandles(notes);
    const present = new Set<MidiNoteHandle>(all);
    const lastByBase = new Map<string, MidiNoteHandle>();
    for (const handle of all) lastByBase.set(baseOf(handle), handle);
    for (const handle of handles) {
        if (present.has(handle)) {
            out.add(handle);
            continue;
        }
        const fallback = lastByBase.get(baseOf(handle));
        if (fallback) out.add(fallback);
    }
    return out;
}
