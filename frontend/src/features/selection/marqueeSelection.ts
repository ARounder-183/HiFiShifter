/**
 * 框选的**合并算术**（按索引）。
 *
 * # 为什么单独成模块
 *
 * 时间轴框选（按 id）与 MIDI 框选（按音符下标）是同一道题：给定旧集合、命中集与
 * 合并方式，算出**松手后会得到的集合**。两边各写一遍，就会出现"时间轴 Ctrl 框选是
 * 翻转、MIDI 是替换"这种只有并排用才发现的差异。
 *
 * 这里只做纯算术：不读 store、不读 DOM、不认识 Clip 也不认识音符。
 *
 * # 两种模式
 *
 * - `replace`：命中集就是结果（普通框选、Shift 范围框选）；
 * - `toggle`：旧集合与命中集的**对称差**（Ctrl / ⌘ 框选）。
 *
 * 【为什么没有 `add`】它曾经存在，只被 MIDI 的 Shift 框选用过 —— 而 Shift 的语义
 * 是"范围替换"，不是"追加"。一个没有正确调用方的模式，留着只会被下一个读到它的人
 * 用错。
 */
import type { MarqueeCombineMode } from "./clipSelectionModel";

export type { MarqueeCombineMode };

/**
 * 按索引合并框选结果。
 *
 * 泛型只为了让按 id 的那一份复用同一段算术（`mergeMarqueeIds`）：两者的合并规则
 * 必须逐字相同，否则"时间轴 Ctrl 翻转、MIDI Ctrl 替换"这类差异会重新长出来。
 */
export function mergeMarqueeIndices<T>(args: {
    readonly origin: ReadonlySet<T>;
    readonly hits: ReadonlySet<T>;
    readonly mode: MarqueeCombineMode;
}): ReadonlySet<T> {
    if (args.mode === "replace") return new Set(args.hits);
    const next = new Set(args.origin);
    for (const index of args.hits) {
        if (next.has(index)) next.delete(index);
        else next.add(index);
    }
    return next;
}

/** 按 id 合并框选结果（时间轴用；与 `mergeMarqueeIndices` 同构）。 */
export function mergeMarqueeIds(args: {
    readonly origin: readonly string[];
    readonly hits: readonly string[];
    readonly mode: MarqueeCombineMode;
}): readonly string[] {
    const merged = mergeMarqueeIndices({
        origin: new Set(args.origin),
        hits: new Set(args.hits),
        mode: args.mode,
    });
    // 顺序：先保留原集合的顺序，再追加新出现的命中项 —— 末位因此是"最后加入的"。
    const out: string[] = [];
    for (const id of args.origin) if (merged.has(id)) out.push(id);
    for (const id of args.hits) if (merged.has(id) && !out.includes(id)) out.push(id);
    return out;
}
