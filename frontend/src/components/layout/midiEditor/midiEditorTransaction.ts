/**
 * 编辑事务的**纯逻辑**：三层音符表的合成 + 写请求序号。
 *
 * # 为什么单独成模块
 *
 * "画布应该画哪一份音符"与"这个回包还该不该被采纳"是两条**与 React 无关**的规则，
 * 而它们各自都出过真实缺陷：
 *
 * 1. 画布读的是 `draft ?? confirmed`，pending 从来没上过屏 —— 用户松手先看到音符
 *    回到原位，等回包才跳到新位置；
 * 2. 写回包没有序号，撤销把 confirmed 换成旧内容之后，迟到的回包又把它盖回去 ——
 *    "撤销了，音符又回来了"。
 *
 * 放在这里就能用纯函数钉住，而不是靠"读源码里有没有某个字符串"。
 */

import type { MidiNote } from "../../../features/midiEditor/types";

/** 已提交未确认的一笔编辑。 */
export interface MidiPendingEditLike {
    readonly before: readonly MidiNote[];
    readonly after: readonly MidiNote[];
}

/**
 * 画布 / lane / 检查器唯一允许读的音符表。
 *
 * 优先级：`draft`（手势进行中）→ `pending.after`（已发出未确认）→ `confirmed`。
 */
export function displayNotesOf(args: {
    readonly draft: readonly MidiNote[] | null;
    readonly pending: MidiPendingEditLike | null;
    readonly confirmed: readonly MidiNote[];
}): readonly MidiNote[] {
    return args.draft ?? args.pending?.after ?? args.confirmed;
}

/** 写请求序号（单调递增；`invalidate` 让在途回包整体作废）。 */
export interface WriteSequence {
    /** 开一笔新写：返回它的序号。 */
    begin(): number;
    /** 当前序号（`isCurrent` 的比较基准）。 */
    current(): number;
    /** 作废所有在途写（撤销 / 换绑定 / 宿主改了内容）。 */
    invalidate(): void;
    /** 这个序号还是最新的吗？ */
    isCurrent(seq: number): boolean;
}

export function createWriteSequence(): WriteSequence {
    let seq = 0;
    return {
        begin: () => {
            seq += 1;
            return seq;
        },
        current: () => seq,
        invalidate: () => {
            seq += 1;
        },
        isCurrent: (value: number) => value === seq,
    };
}
