/**
 * 后端 MIDI 失败 → 界面文案。
 *
 * 【为什么必须有这一层】此前所有失败都走 `setError(String(cause))`，于是用户看到的是
 * `BackendInvokeError: Backend invoke failed: plugin:edit_midi_take` —— 一条只有
 * 开发者读得懂的字符串，而且它还是**英文**的（后端只产出英文）。
 *
 * 【为什么按子串分类，而不是解析错误码】两侧的契约是「人读的英文句子」：独立 App
 * 与插件回的是不同来源的文本（一个来自内核的 `EditError`，一个来自插件的宿主桥），
 * 没有共享的错误枚举。按**稳定的关键片段**分类，比要求两侧同时改协议便宜得多，
 * 也更容易在新增一种失败时只加一行。
 *
 * 【未知一律通用文案】猜错比不猜更糟：把「磁盘满了」说成「内容已被修改」会让用户
 * 去做一件无关的事。未知的原文进日志与 tooltip（`describeMidiFailure`），界面只给
 * 一句「MIDI 编辑失败」。
 */

import type { MessageKey } from "../../i18n/messages";

/** 一次失败分类的结果。 */
export interface MidiFailure {
    /** 稳定的分类码（日志与测试用，不上屏）。 */
    readonly code: string;
    /** 上屏文案的 i18n 键。 */
    readonly messageKey: MessageKey;
}

/** 分类规则：顺序即优先级（先匹配先返回）。 */
const RULES: ReadonlyArray<{
    readonly code: string;
    readonly needles: readonly string[];
    readonly messageKey: MessageKey;
}> = [
    {
        code: "conflict",
        needles: ["midi_take_conflict"],
        messageKey: "midi_fail_conflict",
    },
    {
        code: "host_unavailable",
        needles: [
            "host midi write is unavailable",
            "host midi api unavailable",
            "host_midi_write_unavailable",
        ],
        messageKey: "midi_fail_host_unavailable",
    },
    {
        code: "take_readonly",
        needles: ["limited to the active take", "take_readonly"],
        messageKey: "midi_fail_take_readonly",
    },
    {
        code: "not_midi",
        needles: ["not_a_midi_take", "clip_not_found", "take_not_found"],
        messageKey: "midi_fail_not_midi",
    },
    {
        code: "invalid_patch",
        needles: ["invalid_patch"],
        messageKey: "midi_fail_invalid_patch",
    },
    /*
     * 【这两条为什么必须分开】"宿主拒绝了这次写入"与"写完这条 take 不再是 MIDI
     * take"是两种完全不同的处境：前者重试一次有意义，后者重试一万次也一样 ——
     * 需要的是重新打开工程 / 换一条 take。旧实现把它们都拍成"MIDI 编辑失败"，
     * 用户唯一能做的只有反复重试。
     */
    {
        code: "host_write_rejected",
        needles: ["reaper rejected midi event write", "host midi take is unavailable after write"],
        messageKey: "midi_fail_host_write",
    },
    {
        code: "take_lost",
        needles: ["midi_take_lost_after_empty_write"],
        messageKey: "midi_fail_empty_write",
    },
    /*
     * 事件表读不出来与"这条 take 不是 MIDI"不同：前者是宿主接口失败，后者是
     * 内容种类。混成一句"不是 MIDI"会让用户去换 take，而真正该做的是重开工程。
     */
    {
        code: "host_events",
        needles: ["host midi event table", "host midi events unavailable"],
        messageKey: "midi_fail_host_events",
    },
    /*
     * 【空表 + 非零计数是一条独立的故障】宿主说"这张表没有事件"，而它自己的
     * 计数说"还有三个音符" —— 两者不可能同时为真。它不是"读不出来"（重试没用），
     * 也不是"空"（当空处理会让下一次写回删掉用户看不见的音符），唯一该做的是
     * 重开工程。读协议修好之后，这句话只会出现在真故障里，因此它值得一条自己的文案。
     */
    {
        code: "host_empty",
        needles: ["host_midi_events_empty_but_counted"],
        messageKey: "midi_fail_host_empty",
    },
    /*
     * 兜底读取（只有音符）下**拒绝写入**：我们看不见这张表里的 CC / PB / SysEx，
     * 整表写回会把它们删掉。文案必须说清"这是保护，不是故障" —— 否则用户会去
     * 反复重试一件永远不会成功的事。
     */
    {
        code: "read_degraded",
        needles: ["midi_take_read_degraded"],
        messageKey: "midi_fail_read_degraded",
    },
];

/** 把任意失败值拍成一段可搜索的文本（不抛）。 */
export function describeMidiFailure(input: unknown): string {
    if (input == null) return "";
    if (typeof input === "string") return input;
    if (input instanceof Error) {
        // `cause` 常常是另一个 Error（`String(error)` 会带出 "Error: " 前缀，
        // 分类用的子串就被污染了）。取 message 而不是 toString。
        const cause = (input as { cause?: unknown }).cause;
        const causeText =
            cause == null ? "" : cause instanceof Error ? cause.message : String(cause);
        return [input.message, causeText].filter(Boolean).join(" ");
    }
    if (typeof input === "object") {
        const record = input as Record<string, unknown>;
        return [record.code, record.error, record.message]
            .filter((value): value is string => typeof value === "string")
            .join(" ");
    }
    return String(input);
}

/**
 * 分类一次 MIDI 失败。
 *
 * @param input 后端返回的错误值（字符串 / Error / `{code,error}` / null）。
 */
export function classifyMidiFailure(input: unknown): MidiFailure {
    const text = describeMidiFailure(input).toLowerCase();
    for (const rule of RULES) {
        if (rule.needles.some((needle) => text.includes(needle))) {
            return { code: rule.code, messageKey: rule.messageKey };
        }
    }
    return { code: "unknown", messageKey: "midi_fail_unknown" };
}
