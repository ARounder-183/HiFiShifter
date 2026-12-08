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

import type {
    MidiEditOp,
    MidiEditStep,
    MidiExpressionEvent,
    MidiNote,
} from "../../../features/midiEditor/types";
import type { MidiNoteHandle } from "./midiNoteIdentity";

/**
 * 这一步是"什么"。
 *
 * # 为什么默认按 op 形状推导
 *
 * 绝大多数提交点只写一种东西：控制器手势只会是 `set_expression`，音符编辑只会
 * 是 `replace_notes` / `insert_notes` / `update_notes`。让二十个调用点各写一次
 * 标签，漏掉一个就得到一条叫「编辑 MIDI 音符」的 CC 编辑 —— 而漏掉的那一个
 * 恰恰是最不容易被测试覆盖到的分支。
 *
 * # 命令层什么时候覆盖
 *
 * 量化 / 移调 / 连奏 / 人性化 / 时值伸缩发出去的都是 `replace_notes`，op 形状
 * 分不出来。那些地方传 `explicit`（见 `midiCommandActions`）。
 *
 * # 为什么"力度的 op 形状"也分不出来
 *
 * 改力度同样是 `update_notes`，与"拖一下音符"一模一样。因此力度手势在
 * `midiGestureTable` 里显式标注。
 */
export function deriveStep(
    ops: readonly MidiEditOp[],
    explicit?: MidiEditStep,
): MidiEditStep {
    if (explicit) return explicit;
    if (ops.some((op) => op.type === "set_expression")) return "expression";
    return "notes";
}

/** 已提交未确认的一笔编辑。 */
export interface MidiPendingEditLike {
    readonly before: readonly MidiNote[];
    readonly after: readonly MidiNote[];
    /**
     * 这笔编辑顺带写入的**内容长度**（只有 `set_length` 会带它）。
     *
     * 【为什么它在这里】内容长度拖动松手之后、宿主确认之前有一小段窗口：工具条读数与
     * 标尺手柄必须立刻显示新值，否则用户会看到"松手了，线又弹回去，过一会儿才跳"
     * —— 那正是三层状态（draft / pending / confirmed）要消除的闪烁。
     */
    readonly afterLengthSec?: number;
    /**
     * 这笔编辑之后的**控制器事件表**（前端形状）。
     *
     * 【为什么它必须在这里】控制器手势松手时会立刻清掉草稿，而 confirmed 还是旧
     * 快照、pending 只保存音符。回包到达之前画布没有新事件可读 —— 用户看到的 CC
     * 点先消失、过一会儿再出现。这不是"回包慢"，是表达式没有乐观层。
     *
     * 只有 `set_expression` 会改它；其余 op 沿用 `beforeExpression`。
     */
    readonly afterExpression?: readonly MidiExpressionEvent[];
}

/**
 * 一笔待确认的编辑（乐观层）。
 *
 * `ops` 与 `after` 是同一件事的两种表示：前者用来重放（冲突重基），后者用来画。
 * `baseHash` 是这笔编辑**基于**哪一份内容 —— 重读时据此判断它是否还成立。
 */
export interface MidiPendingEdit extends MidiPendingEditLike {
    readonly after: MidiNote[];
    readonly ops: readonly MidiEditOp[];
    readonly keepKeys: ReadonlySet<MidiNoteHandle>;
    /** 这笔编辑基于哪一份内容哈希（重读时据此判断 pending 是否还成立）。 */
    readonly baseHash: string;
    /**
     * 调用方显式标注的种类（缺省 = 由 {@link deriveStep} 按 op 形状推导）。
     *
     * 【为什么存在 pending 上而不是只放参数】冲突重基会重建一笔 pending（`retry`），
     * 那时原始的调用参数已经不在作用域里了 —— 标签必须跟着这笔编辑本身走，
     * 否则重基之后的那一步会丢掉种类、退回「编辑 MIDI 音符」。
     */
    readonly step?: MidiEditStep;
}

/**
 * 画布 / lane / 检查器唯一允许读的音符表。
 *
 * 优先级：`draft`（手势进行中）→ `hold`（草稿物化交接中）→ `pending.after`
 * （已发出未确认）→ `confirmed`。
 *
 * 【`hold` 是什么】空编辑器里第一次写入要先建片段、再绑定、再等快照 —— 这中间
 * 画布**没有**任何一份属于这条 take 的内容（confirmed 是空的，pending 还没立）。
 * `hold` 就是这段窗口里"用户在屏幕上已经画好的东西"，由 `commitOps` 在物化之前
 * 立起、在写结束之后释放。没有它，用户画下的第一枚音符会先消失几百毫秒再出现。
 *
 * 【为什么顺序写死在这一处】四条读取路径（画布 / lane / 检查器 / 命令）各写一份
 * 优先级，就会出现"画布显示新的、命令算旧的"这类只有特定操作顺序才复现的分叉。
 */
export function displayNotesOf(args: {
    readonly draft: readonly MidiNote[] | null;
    readonly hold: readonly MidiNote[] | null;
    readonly pending: MidiPendingEditLike | null;
    readonly confirmed: readonly MidiNote[];
}): readonly MidiNote[] {
    return args.draft ?? args.hold ?? args.pending?.after ?? args.confirmed;
}

/**
 * 控制器事件的唯一读取顺序：`hold` → `pending` → `confirmed`。
 *
 * 【为什么与音符分开一个函数】音符还有 `draft`（手势进行中），事件表的草稿住在
 * 手势层（`expressionDraftRef`，带 laneId）。两边的层数不同，写成一个函数会让
 * "为什么这里少一层"永远说不清。
 *
 * 【为什么 hold 排在最前】空编辑器里画一条 CC 要先建片段、再绑定、再等快照。
 * 这中间 confirmed 是空的新 take，pending 还没立 —— hold 是唯一有内容的那一层。
 */
export function displayExpressionOf(args: {
    readonly hold: readonly MidiExpressionEvent[] | null;
    readonly pending: MidiPendingEditLike | null;
    readonly confirmed: readonly MidiExpressionEvent[];
}): readonly MidiExpressionEvent[] {
    return args.hold ?? args.pending?.afterExpression ?? args.confirmed;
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
