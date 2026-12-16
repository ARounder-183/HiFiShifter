/**
 * 两条 take 的**差异**（F-07）。
 *
 * # 鬼影不回答的那个问题
 *
 * 叠显鬼影只说明「另一个 take 里也有东西」。用户真正要问的是**差在哪**：
 * 哪些音符是我加了、哪些是我删了。两者差一个词，实现差一整层。
 *
 * # 匹配判据
 *
 * 同一音高 + 起点相差不超过容差 = 「同一个音符」。
 *
 * 【为什么不比终点】终点是**编辑**里最常改的东西（拉长 / 缩短）；把终点算进身份，
 * 会让「我把这枚音符拉长了一点」显示成「删一枚 + 加一枚」—— 而那是两处噪声，
 * 不是一处编辑。
 *
 * 【为什么不用下标】两条 take 的数组顺序没有任何约定（导入顺序、编辑历史都不同）。
 * 按下标配对会在中间插一枚音符之后让**后面全部错位**。
 *
 * # 为什么返回键集合而不是音符数组
 *
 * 画布在循环里对每一枚音符做 O(1) 查询，键（音高 + 起点）就是它手里已有的数据。
 * 返回数组等于让画布再建一次索引 —— 而第二份索引必然与这份的容差规则分叉。
 */
import type { MidiNote } from "./types";

/** 默认容差：1 毫秒（比任何可听差异都小，比浮点噪声大）。 */
export const TAKE_DIFF_TOLERANCE_SEC = 1e-3;

/** 音符的**身份键**（音高 + 起点，见模块头注）。 */
export function takeDiffKey(note: { readonly note: number; readonly startSec: number }): string {
    return Math.round(note.note) + "|" + Math.round(note.startSec * 1000);
}

export interface TakeDiff {
    /** 只在**对照** take 里有的音符（我删了 / 他加了）。 */
    readonly added: ReadonlySet<string>;
    /** 只在**当前** take 里有的音符（我加了 / 他删了）。 */
    readonly removed: ReadonlySet<string>;
    /** 两边都有（起点在容差内）的音符数 —— 读数用。 */
    readonly shared: number;
}

/**
 * 比较两条 take。
 *
 * @param active 当前编辑的 take。
 * @param other 对照 take。
 * @param toleranceSec 起点容差（缺省 1ms）。
 */
export function diffTakeNotes(args: {
    readonly active: readonly MidiNote[];
    readonly other: readonly MidiNote[];
    readonly toleranceSec?: number;
}): TakeDiff {
    const tolerance = Math.max(0, args.toleranceSec ?? TAKE_DIFF_TOLERANCE_SEC);
    // 音高 → 起点列表（升序），用于容差匹配。
    const index = new Map<number, number[]>();
    for (const note of args.active) {
        const pitch = Math.round(note.note);
        const list = index.get(pitch);
        if (list) list.push(note.startSec);
        else index.set(pitch, [note.startSec]);
    }
    for (const list of index.values()) list.sort((a, b) => a - b);

    const matchedActive = new Set<string>();
    const added = new Set<string>();
    let shared = 0;
    for (const note of args.other) {
        const pitch = Math.round(note.note);
        const list = index.get(pitch);
        let hit = false;
        if (list) {
            for (const startSec of list) {
                if (Math.abs(startSec - note.startSec) > tolerance) continue;
                const key = pitch + "|" + Math.round(startSec * 1000);
                if (matchedActive.has(key)) continue;
                matchedActive.add(key);
                hit = true;
                break;
            }
        }
        if (hit) shared += 1;
        else added.add(takeDiffKey(note));
    }

    const removed = new Set<string>();
    for (const note of args.active) {
        const key = takeDiffKey(note);
        if (!matchedActive.has(key)) removed.add(key);
    }
    return { added, removed, shared };
}
