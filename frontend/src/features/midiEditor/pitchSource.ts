/**
 * 音高来源（pitch source）：一条 MIDI Take 作为 `pitch_orig` 来源的**派生规则**。
 *
 * # 为什么是派生而不是角色
 *
 * 旧模型把"音高参考"建模成 take 的**角色**（互斥枚举），于是"既是内容又是参考"
 * 无法表达，只能复制出一个新片段；复制出来的片段与原片段没有关系 —— 改了源音符，
 * 参考线不跟着变，而用户以为它们是一份数据。
 *
 * 现在它是内容上的一个**可选字段**：`pitch_source: Option<PitchSourceOptions>`。
 * 派生由 `(notes, options)` 现算，永不落盘，因此：
 *
 * - 正交：一条 take 可以既是可编辑的 MIDI，又是人声音高线的来源；
 * - 原地：开关就是一次属性写入，不建片段、不建轨道、不删音符；
 * - 一致：派生跟着内容变，因为派生**就是**内容的函数。
 *
 * # 三个字段各自回答什么
 *
 * | 字段 | 回答 |
 * |---|---|
 * | `channels` | 这条 take 的**哪几路**参与派生（bit i = 通道 i） |
 * | `flatten` | 同时发声时取**最高**还是**最低** |
 * | `fillGaps` | 首尾音符之间的空隙要不要填满 |
 *
 * 【为什么通道是掩码而不是单值】"只要通道 3"与"通道 1 和 3"是同一个概念的两个
 * 取值，不是两种模式。旧实现的 `Channel(u8)` 只能表达前者，于是"按通道提取"不得不
 * 为每个通道各建一条片段。
 */
import type { MessageKey } from "../../i18n/messages";
import { clampChannelMask, clampMidiChannel } from "./clamps";

/** 同时发声时取哪个音。 */
export type MidiPitchFlattenMode = "highest" | "lowest";

/** 音高来源规则（与后端 `PitchSourceOptions` 一一对应）。 */
export interface MidiPitchSourceOptions {
    /** 参与派生的通道掩码（bit i = 通道 i）。`0xFFFF` = 全部通道。 */
    readonly channels: number;
    readonly flatten: MidiPitchFlattenMode;
    /** 首尾音符之间是否填满。 */
    readonly fillGaps: boolean;
}

/**
 * 后端形状的规则（snake_case，与 `PitchSourceOptions` 一一对应）。
 *
 * 【为什么载荷里发规则而不是布尔】时间轴与参数编辑器要自己画派生线，"画成
 * 什么样"由这三个字段决定。发规则（3 个标量）比发结果（压平后上万段）小三个
 * 数量级。
 */
export interface MidiPitchSourcePayload {
    readonly channels?: number;
    readonly flatten?: MidiPitchFlattenMode;
    readonly fill_gaps?: boolean;
}

/**
 * 「取自 MIDI 片段」的出处（`null` = 音高线来自这条 take 自己的音符）。
 *
 * 【为什么前端也要一份】横幅要写「取自「Bass」」，片段头部要显示 `◇ 参考`。
 * 两者读同一个字段，因此它必须与 `pitchSource` 一起被归一化、一起进 take 快照 ——
 * 否则"打开 MIDI 编辑器之后徽标消失"就是必然的回归。
 */
export interface MidiPitchReferenceInfo {
    /** 源片段 id。 */
    readonly clipId: string;
    /** 源 take id；`null` = 源片段的 active take。 */
    readonly takeId: string | null;
    /** 源片段名（后端解析后的显示名）；源片段已不存在时为 `null`。 */
    readonly sourceName: string | null;
}

/**
 * 归一化「取自」的出处。
 *
 * 接受后端的 snake_case 形状（`{ clip_id, take_id?, source_name? }`）与已经归一化过的
 * camelCase 形状；缺 id 一律当作"没有出处"——一条指不到任何片段的出处只会让横幅
 * 写出一个空名字。
 */
export function normalizeMidiPitchReference(value: unknown): MidiPitchReferenceInfo | null {
    if (value == null || typeof value !== "object") return null;
    const record = value as Record<string, unknown>;
    const clipId = record.clipId ?? record.clip_id;
    if (typeof clipId !== "string" || clipId.length === 0) return null;
    const takeId = record.takeId ?? record.take_id;
    const sourceName = record.sourceName ?? record.source_name;
    return {
        clipId,
        takeId: typeof takeId === "string" && takeId.length > 0 ? takeId : null,
        sourceName: typeof sourceName === "string" && sourceName.length > 0 ? sourceName : null,
    };
}

/** 通道数（与声道身份板同一个数字）。 */
export const MIDI_PITCH_SOURCE_CHANNEL_COUNT = 16;

/** 全部通道都参与派生。 */
export const MIDI_PITCH_SOURCE_ALL_CHANNELS = 0xffff;

/** 默认值 = 后端默认 = "全部通道 / 取最高 / 不填隙"。 */
export const DEFAULT_MIDI_PITCH_SOURCE: MidiPitchSourceOptions = {
    channels: MIDI_PITCH_SOURCE_ALL_CHANNELS,
    flatten: "highest",
    fillGaps: false,
};

/**
 * 把任意值夹成合法的 16 位掩码。
 *
 * 【为什么只是一个别名】掩码的夹取只有一份（`clamps.ts` 的 `clampChannelMask`）。
 * 这个名字保留下来是因为"音高来源的通道掩码"与"可见通道掩码"是同一张 16 位矩阵
 * 的两个用法 —— 它们必须逐位一致，否则"我藏了弦乐"与"我从音高来源里排除了弦乐"
 * 会在同一个工程里给出两个答案。
 */
export function clampPitchSourceMask(value: unknown): number {
    return clampChannelMask(value);
}

/**
 * 归一化整份规则。
 *
 * 接受后端可能给出的所有形状：`{ channels, flatten, fill_gaps }`（新）、
 * `{ fill_gaps, flatten: { channel: n } }`（旧 `pitch_reference` 的残留形状）、
 * 缺省、垃圾值。**旧形状折成掩码**：`{ channel: n }` ⇒ `1 << n`。
 */
export function normalizeMidiPitchSource(value: unknown): MidiPitchSourceOptions | null {
    if (value == null) return null;
    /*
     * 【为什么还认 `true`】第三轮之前的载荷里这个字段是布尔（"是不是来源"），
     * 插件侧也有过一段只回布尔的历史。`true` 的唯一合理含义就是"是来源、
     * 规则取默认"；`false` 与 `null` 同义（不是来源）。多认一个形状，换来
     * "旧宿主里打开工程不丢参考线"。
     */
    if (value === true) return DEFAULT_MIDI_PITCH_SOURCE;
    if (value === false) return null;
    if (typeof value !== "object") return null;
    const record = value as Record<string, unknown>;
    const rawFlatten = record.flatten;
    let channels = clampPitchSourceMask(
        record.channels ?? record.mask ?? MIDI_PITCH_SOURCE_ALL_CHANNELS,
    );
    let flatten: MidiPitchFlattenMode = "highest";
    if (rawFlatten === "lowest") {
        flatten = "lowest";
    } else if (rawFlatten && typeof rawFlatten === "object") {
        const raw =
            (rawFlatten as Record<string, unknown>).channel ??
            (rawFlatten as Record<string, unknown>).Channel;
        if (raw !== undefined) {
            const channel = clampMidiChannel(Number(raw));
            channels = Number.isFinite(channel) ? 1 << channel : channels;
        }
    }
    return {
        channels,
        flatten,
        fillGaps: record.fillGaps === true || record.fill_gaps === true,
    };
}

/**
 * 转成**后端 JSON**（Tauri 命令与插件命令共用同一份）。
 *
 * 字段名用后端的 snake_case：`PitchSourceOptions` 是嵌套结构，Tauri 的
 * `rename_all = "camelCase"` 只作用于命令的**顶层参数**。
 */
export function toBackendPitchSource(options: MidiPitchSourceOptions): {
    channels: number;
    flatten: MidiPitchFlattenMode;
    fill_gaps: boolean;
} {
    return {
        channels: clampPitchSourceMask(options.channels),
        flatten: options.flatten === "lowest" ? "lowest" : "highest",
        fill_gaps: options.fillGaps === true,
    };
}

/** 两份规则是否相同（用于"有没有改动"与菜单勾选）。 */
export function samePitchSource(
    a: MidiPitchSourceOptions | null | undefined,
    b: MidiPitchSourceOptions | null | undefined,
): boolean {
    if (a == null || b == null) return a == null && b == null;
    return (
        clampPitchSourceMask(a.channels) === clampPitchSourceMask(b.channels) &&
        a.flatten === b.flatten &&
        a.fillGaps === b.fillGaps
    );
}

/** 掩码里被打开的通道（升序）。 */
export function pitchSourceChannels(options: MidiPitchSourceOptions): number[] {
    const mask = clampPitchSourceMask(options.channels);
    const out: number[] = [];
    for (let channel = 0; channel < MIDI_PITCH_SOURCE_CHANNEL_COUNT; channel += 1) {
        if (mask & (1 << channel)) out.push(channel);
    }
    return out;
}

/** 一组通道 → 掩码。 */
export function pitchSourceChannelMask(channels: readonly number[]): number {
    let mask = 0;
    for (const channel of channels) {
        const safe = Math.round(Number(channel));
        if (!Number.isFinite(safe) || safe < 0 || safe >= MIDI_PITCH_SOURCE_CHANNEL_COUNT) continue;
        mask |= 1 << safe;
    }
    return mask;
}

/** 翻转一个通道（"仅以选中通道为来源"与矩阵勾选共用）。 */
export function togglePitchSourceChannel(
    options: MidiPitchSourceOptions,
    channel: number,
): MidiPitchSourceOptions {
    const bit = 1 << clampMidiChannel(channel);
    return { ...options, channels: clampPitchSourceMask(options.channels) ^ bit };
}

/** 掩码是否是"全部通道"。 */
export function pitchSourceCoversAllChannels(options: MidiPitchSourceOptions): boolean {
    return clampPitchSourceMask(options.channels) === MIDI_PITCH_SOURCE_ALL_CHANNELS;
}

/**
 * 掩码的三种标签形态。
 *
 * 【为什么返回 key + 变量而不是拼好的字符串】文案必须由词典决定；
 * "通道 1、3"里的分隔符也要跟着语言走（`midi_list_separator`）。
 */
export function pitchSourceMaskLabel(
    options: MidiPitchSourceOptions,
    format: {
        readonly t: (key: MessageKey) => string;
        readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    },
): string {
    const channels = pitchSourceChannels(options);
    if (channels.length === 0) return format.t("midi_pitch_source_mask_none");
    if (channels.length === MIDI_PITCH_SOURCE_CHANNEL_COUNT) {
        return format.t("midi_pitch_source_mask_all");
    }
    const separator = format.t("midi_list_separator");
    const list = channels
        .map((channel) => format.tVars("midi_channel_number", { channel: channel + 1 }))
        .join(separator);
    return format.tVars("midi_pitch_source_mask_list", { channels: list });
}

/* ─────────────────────────── 来源状态（开关 + 规则） ─────────────────────────── */

/**
 * 音高来源的**状态**。
 *
 * 【为什么不是 `MidiPitchSourceOptions | null`】可空字段把"是否启用"和"用什么
 * 规则"合成了一件事：关掉来源 = 忘掉规则。用户选过"只要第 3 通道、取最低音"，
 * 关一次再开就变成整条 take —— 这正是报告 3。
 *
 * 现在关闭只翻 `enabled`，`options` 原样保留；重开时规则还在。
 */
export interface MidiPitchSourceState {
    readonly enabled: boolean;
    readonly options: MidiPitchSourceOptions;
}

/** 默认状态：关闭 + 出厂规则。 */
export const DEFAULT_PITCH_SOURCE_STATE: MidiPitchSourceState = {
    enabled: false,
    options: DEFAULT_MIDI_PITCH_SOURCE,
};

/**
 * 归一化任意载荷成状态。
 *
 * 接受的形状：
 * - `{ enabled, options }`（新）；
 * - `{ channels, flatten, fill_gaps }`（旧规则形状 = 已启用）；
 * - `true` / `false` / `null`（更早的布尔载荷）。
 */
export function normalizePitchSourceState(value: unknown): MidiPitchSourceState {
    if (value == null || value === false) return DEFAULT_PITCH_SOURCE_STATE;
    if (value === true) return { enabled: true, options: DEFAULT_MIDI_PITCH_SOURCE };
    if (typeof value !== "object") return DEFAULT_PITCH_SOURCE_STATE;
    const record = value as Record<string, unknown>;
    if (typeof record.enabled === "boolean") {
        return {
            enabled: record.enabled,
            options: normalizeMidiPitchSource(record.options) ?? DEFAULT_MIDI_PITCH_SOURCE,
        };
    }
    const legacy = normalizeMidiPitchSource(value);
    return legacy ? { enabled: true, options: legacy } : DEFAULT_PITCH_SOURCE_STATE;
}

/**
 * 把一次补丁转成后端载荷（`set_midi_pitch_source` 的第三个参数）。
 *
 * 【为什么是补丁】开关与规则是两条独立的写入：关掉来源不应顺手把规则发过去
 * （那会让"关闭"变成"关闭并重置"），改规则也不应顺手把开关拨一遍。
 */
export function toBackendPitchSourceUpdate(update: {
    readonly enabled?: boolean;
    readonly options?: MidiPitchSourceOptions;
}): {
    enabled?: boolean;
    options?: { channels: number; flatten: MidiPitchFlattenMode; fill_gaps: boolean };
} {
    const out: {
        enabled?: boolean;
        options?: { channels: number; flatten: MidiPitchFlattenMode; fill_gaps: boolean };
    } = {};
    if (update.enabled !== undefined) out.enabled = update.enabled;
    if (update.options !== undefined) out.options = toBackendPitchSource(update.options);
    return out;
}

/**
 * 一条 Take 的**派生状态签名**（重读判据用）。
 *
 * 【为什么需要它】内容哈希只回答「音符变了吗」。开关、通道掩码、压平方式与
 * 「取自」出处都不是内容，不进哈希；时间轴改了它们之后，已打开的编辑器如果只
 * 比较哈希，就会停在旧的横幅与旧画布上。签名把这四件事放进同一个可比较的串里。
 *
 * 出处（provenance）只比较 id / sourceName：它们是横幅上「取自」那一段的全部输入。
 */
export function pitchSourceSignature(state: unknown, reference?: unknown): string {
    const normalized = normalizePitchSourceState(state);
    const ref = normalizeMidiPitchReference(reference);
    const options = normalized.options;
    return [
        normalized.enabled ? "1" : "0",
        clampPitchSourceMask(options.channels),
        options.flatten,
        options.fillGaps ? "1" : "0",
        ref?.clipId ?? "",
        ref?.takeId ?? "",
        ref?.sourceName ?? "",
    ].join("|");
}

/** 每个通道里有多少枚音符（16 项；越界通道忽略）。 */
export function channelNoteCounts(notes: readonly { readonly channel?: number }[]): number[] {
    const counts = new Array<number>(MIDI_PITCH_SOURCE_CHANNEL_COUNT).fill(0);
    for (const note of notes) {
        const channel = Math.round(Number(note.channel));
        if (
            !Number.isFinite(channel) ||
            channel < 0 ||
            channel >= MIDI_PITCH_SOURCE_CHANNEL_COUNT
        ) {
            continue;
        }
        counts[channel] += 1;
    }
    return counts;
}
