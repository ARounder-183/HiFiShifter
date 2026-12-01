/**
 * 音高参考（pitch reference）的**压平策略**：类型、归一化与文案。
 *
 * # 为什么它是内容而不是监听
 *
 * 音高参考是 `MidiTakeData.role = pitch_reference` 的派生内容：后端
 * `pitch_reference_notes()` → `flatten_to_note_events()` → clip pitch data 曲线，
 * 它进入参数编辑器、时间轴折线、ARA 读回与导出。若它依赖试听通道掩码：
 *
 * - 同一份工程在"solo 通道 3"与"全部通道"下会得到两条不同的音高线；
 * - 保存后重新打开，监听状态不同则显示不同；
 * - `content_hash` 不含 preview，曲线却随 preview 变化 —— 内容身份被破坏。
 *
 * 所以"按通道压平"必须是**显式、持久化**的选项，而不是监听的副作用。
 *
 * # 后端的三种形态
 *
 * `MidiFlattenMode` 早已存在（`highest` / `lowest` / `channel(n)`），但前端此前
 * 把它当 `unknown` 存着、也没有任何 UI。这里补上类型与归一化，保证：
 *
 * - 缺省 / 旧数据 / 非法值一律落回 `highest`（与后端 `Default` 一致）；
 * - `channel` 夹到 0..15（后端 `want.min(15)` 同一口径）。
 */
import type { MessageKey } from "../../i18n/messages";

/** 压平方式。 */
export type MidiPitchFlatten = "highest" | "lowest" | { readonly channel: number };

/** 音高参考的全部选项（与后端 `PitchReferenceOptions` 一一对应）。 */
export interface MidiPitchReferenceOptions {
    /** 是否填满首尾音符之间的空隙（旧 `midi_fill_gaps`）。 */
    readonly fillGaps: boolean;
    /** 复调压平策略。 */
    readonly flatten: MidiPitchFlatten;
}

/** 默认值 = 后端默认 = 旧行为。 */
export const DEFAULT_MIDI_PITCH_REFERENCE: MidiPitchReferenceOptions = {
    fillGaps: false,
    flatten: "highest",
};

/** 通道数（与声道身份板同一个数字）。 */
const CHANNEL_COUNT = 16;

/** 把任意通道号夹到 0..15（NaN / 负数 / 越界都能落地）。 */
export function clampPitchChannel(value: unknown): number {
    const numeric = Math.round(Number(value));
    if (!Number.isFinite(numeric)) return 0;
    return Math.max(0, Math.min(CHANNEL_COUNT - 1, numeric));
}

/**
 * 归一化压平方式。
 *
 * 接受后端可能给出的所有形状：`"highest"` / `"lowest"` / `{ channel: n }` /
 * `{ "Channel": n }`（某些序列化路径会把变体名保留下来）/ 缺省 / 垃圾值。
 */
export function normalizeMidiPitchFlatten(value: unknown): MidiPitchFlatten {
    if (value === "lowest") return "lowest";
    if (value === "highest") return "highest";
    if (value && typeof value === "object") {
        const record = value as Record<string, unknown>;
        const raw = record.channel ?? record.Channel;
        if (raw !== undefined) return { channel: clampPitchChannel(raw) };
    }
    return "highest";
}

/** 归一化整份选项（缺字段用默认值）。 */
export function normalizeMidiPitchReference(value: unknown): MidiPitchReferenceOptions {
    if (!value || typeof value !== "object") return DEFAULT_MIDI_PITCH_REFERENCE;
    const record = value as Record<string, unknown>;
    const rawFill = record.fillGaps ?? record.fill_gaps;
    return {
        fillGaps: rawFill === true,
        flatten: normalizeMidiPitchFlatten(record.flatten),
    };
}

/**
 * 转成**后端 JSON**（Tauri 命令与插件命令共用同一份）。
 *
 * 字段名用后端的 snake_case：`PitchReferenceOptions` 是嵌套结构，Tauri 的
 * `rename_all = "camelCase"` 只作用于命令的**顶层参数**，嵌套字段仍按
 * serde 自己的命名。
 */
export function toBackendMidiPitchReference(options: MidiPitchReferenceOptions): {
    fill_gaps: boolean;
    flatten: "highest" | "lowest" | { channel: number };
} {
    const flatten = options.flatten;
    return {
        fill_gaps: options.fillGaps === true,
        flatten:
            flatten === "lowest"
                ? "lowest"
                : flatten === "highest"
                  ? "highest"
                  : { channel: clampPitchChannel(flatten.channel) },
    };
}

/** 两种压平方式是否相同（含通道号比较）。 */
export function sameMidiPitchFlatten(a: MidiPitchFlatten, b: MidiPitchFlatten): boolean {
    if (typeof a === "string" || typeof b === "string") return a === b;
    return a.channel === b.channel;
}

/**
 * 压平方式的文案 key。
 *
 * 状态片 / 菜单 / 信息对话框共用一份 —— 三处各拼一次字符串必然分叉。
 */
export function midiPitchFlattenLabelKey(flatten: MidiPitchFlatten): MessageKey {
    if (flatten === "lowest") return "midi_pitch_reference_lowest";
    if (flatten === "highest") return "midi_pitch_reference_highest";
    return "midi_pitch_reference_channel";
}
