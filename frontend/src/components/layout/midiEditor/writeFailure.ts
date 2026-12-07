/**
 * 写入失败 → **该做什么**（而不是"该说什么"）。
 *
 * # 为什么与 `failure.ts` 分开
 *
 * `failure.ts` 回答"这句话怎么翻译"（文案）。这里回答"接下来干什么"：
 *
 * | 分类 | 含义 | 动作 |
 * |---|---|---|
 * | `rebase` | 内容在别处变了（CAS 冲突） | 把这笔编辑重新套到新内容上再提交一次 |
 * | `fatal` | 这笔补丁本身不会被接受 | **丢弃 + 明确报错**，绝不重试 |
 * | `transport` | 完全不知道发生了什么（IPC 异常 / 旧后端） | 报通用错误 + 静默重读 |
 *
 * # 为什么"有快照"本身就是 fatal 的判据
 *
 * 回包里带快照 = 后端**读到了当前内容**并明确拒绝了这笔补丁。拿同一份快照重基
 * 只会再失败一次（补丁本身有问题，或者它引用的下标已经不存在）。只有"没有快照"
 * 才可能是"我们还不知道现在是什么"，那才值得重读一次。
 *
 * 这条规则让"新增一种后端错误码"不需要同时改前端：只要它带快照，就会以可见的
 * 错误出现，而不是被静默吞掉。
 */
import type { MessageKey } from "../../../i18n/messages";
import { classifyMidiFailure } from "../../../features/midiEditor/failure";

/** 一次写入失败的处置方式。 */
export type MidiWriteFailure = "rebase" | "fatal" | "transport";

/**
 * 明确"重试也不会成功"的错误片段。
 *
 * 【为什么是片段而不是枚举】两侧的契约是人读的英文句子（见 `failure.ts` 头注）；
 * 这里只挑那些**语义上不可重试**的。
 */
const FATAL_NEEDLES: readonly string[] = [
    "invalid_patch",
    "invalid_quantize",
    "transpose_out_of_range",
    "out of range",
    "host midi write is unavailable",
    "host midi api unavailable",
    "limited to the active take",
    "not_a_midi_take",
    "clip_not_found",
    "take_not_found",
];

/**
 * 分类一次**写入回包**里的失败。
 *
 * @param error 回包里的 `error` 文本（可能是空串）。
 * @param hasSnapshot 回包里有没有可用的快照。
 */
export function classifyMidiWriteFailure(
    error: string | undefined,
    hasSnapshot = false,
): MidiWriteFailure {
    const text = String(error ?? "").toLowerCase();
    if (text.includes("midi_take_conflict")) return "rebase";
    if (FATAL_NEEDLES.some((needle) => text.includes(needle))) return "fatal";
    if (hasSnapshot) return "fatal";
    return "transport";
}

/**
 * 失败上屏的文案。
 *
 * 【为什么不统一成"写入失败"】"这次编辑超出了 MIDI 的合法范围"能告诉用户去改什么；
 * "写入失败"只告诉他"失败了"。已知分类走各自的句子，未知才落到通用文案。
 */
export function midiWriteFailureMessage(error: string, t: (key: MessageKey) => string): string {
    return t(classifyMidiFailure(error).messageKey);
}
