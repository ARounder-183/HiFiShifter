/**
 * 从一条 MIDI Take 的**一部分**提取音高参考：纯计划层（I17）。
 *
 * # 为什么"提取"不是"转换"
 *
 * 角色是 **take 级**属性。把整条 take 改成音高参考，会把用户没选中的音符也变成
 * 参考线。用户的诉求是"把这段贝斯变成参考"，而不是"把整条 16 通道的曲子压成一条
 * 折线"。因此提取**创建新片段**，源内容默认不动；"移动"是显式勾选项。
 *
 * # 这一层回答什么
 *
 * 只回答"用户到底要什么"：几个输出组、每组哪些通道、名字、压平方式、会不会删源。
 * 建轨道 / 建片段 / 写内容全在后端一个命令里完成（一次提取 = 一个撤销步）。
 * 在这里再算一遍"最终有几枚音符"只会与内核形成第二份实现 —— 因此本模块只做
 * **计数与校验**，不构造音符。
 */
import type { MidiNote } from "./types";
import {
    clampPitchChannel,
    toBackendMidiPitchReference,
    type MidiPitchFlatten,
    type MidiPitchReferenceOptions,
} from "./pitchReference";

/** 提取哪些音符。 */
export type MidiExtractScope = "selection" | "channels";

/** 新片段放在哪里。 */
export type MidiExtractTarget = "sameTrack" | "newTrackAbove" | "newTrackBelow";

/** 对话框草稿（纯数据，可单测）。 */
export interface MidiPitchReferenceExtractDraft {
    readonly scope: MidiExtractScope;
    /** `scope = channels` 时可编辑；`selection` 时由选区推导（只读展示）。 */
    readonly channels: readonly number[];
    /** 每个通道各建一条（仅 `channels` 作用域）。 */
    readonly perChannel: boolean;
    readonly target: MidiExtractTarget;
    readonly flatten: MidiPitchFlatten;
    readonly fillGaps: boolean;
    /** 移动模式：从源 take 删除被提取的音符。 */
    readonly removeFromSource: boolean;
    /** 空串 = 用模板名。 */
    readonly name: string;
}

/** 计划需要的上下文。 */
export interface MidiExtractContext {
    readonly notes: readonly MidiNote[];
    /** 选区下标（`scope = selection` 用）。 */
    readonly indices: readonly number[];
    /** 源片段名（模板名的一部分）。 */
    readonly sourceName: string;
    /** 能不能移动（只读 take / 草稿态不能）。 */
    readonly canRemoveFromSource: boolean;
}

/** 计划失败的原因（与后端的错误码一一对应）。 */
export type MidiExtractError =
    "midi_extract_empty" | "midi_extract_channel_empty" | "midi_extract_invalid_index";

/** 计划摘要：对话框底部那一行文字的全部输入。 */
export interface MidiExtractPlan {
    readonly clips: number;
    readonly tracks: number;
    readonly notes: number;
    readonly error: MidiExtractError | null;
}

/** 选区内出现的通道（升序、去重）。 */
export function channelsOfSelection(
    notes: readonly MidiNote[],
    indices: readonly number[],
): number[] {
    const out = new Set<number>();
    for (const index of indices) {
        const note = notes[index];
        if (note) out.add(clampPitchChannel(note.channel));
    }
    return [...out].sort((a, b) => a - b);
}

/**
 * 默认草稿。
 *
 * 【为什么默认"新轨下方"】把参考叠在源片段上，用户第一眼看到的是两条片段互相
 * 遮挡；新轨下方既不改变源，也不制造重叠。
 */
export function defaultExtractDraft(
    ctx: MidiExtractContext,
    scope: MidiExtractScope,
): MidiPitchReferenceExtractDraft {
    const channels = channelsOfSelection(ctx.notes, ctx.indices);
    /*
     * 选区恰好一个通道时默认按通道压平：那是"把这条贝斯变成参考"最常见的意图，
     * 而 Highest 在多通道里会挑到别的乐器。
     */
    const single = channels.length === 1 ? channels[0]! : null;
    return {
        scope,
        channels,
        perChannel: scope === "channels",
        target: "newTrackBelow",
        flatten: single == null ? "highest" : { channel: single },
        fillGaps: false,
        removeFromSource: false,
        name: "",
    };
}

/** 这个草稿允许哪些压平方式（按通道模式下固定，返回空数组）。 */
export function allowedFlattenModes(
    draft: MidiPitchReferenceExtractDraft,
    ctx: MidiExtractContext,
): MidiPitchFlatten[] {
    if (draft.scope === "channels") {
        // 每个通道各一条时压平方式被逐组固定成 Channel(n)，没有可选空间。
        if (draft.perChannel) return [];
        return ["highest", "lowest"];
    }
    const channels = channelsOfSelection(ctx.notes, ctx.indices);
    const modes: MidiPitchFlatten[] = ["highest", "lowest"];
    // 只有一个通道时 Channel(n) 与 Highest 等价，但它让用户看得见"这就是那条线"。
    if (channels.length === 1) modes.push({ channel: channels[0]! });
    return modes;
}

/** 把草稿收敛成"当前状态下一定合法"的形状（切换作用域 / 通道后调用）。 */
export function normalizeExtractDraft(
    draft: MidiPitchReferenceExtractDraft,
    ctx: MidiExtractContext,
): MidiPitchReferenceExtractDraft {
    const channels =
        draft.scope === "selection"
            ? channelsOfSelection(ctx.notes, ctx.indices)
            : [...new Set(draft.channels.map(clampPitchChannel))].sort((a, b) => a - b);
    const modes = allowedFlattenModes({ ...draft, channels }, ctx);
    const flatten =
        modes.length === 0
            ? draft.flatten
            : modes.some((mode) =>
                    typeof mode === "string"
                        ? mode === draft.flatten
                        : typeof draft.flatten !== "string" &&
                          mode.channel === draft.flatten.channel,
                )
              ? draft.flatten
              : modes[0]!;
    return {
        ...draft,
        channels,
        flatten,
        // 移动模式只在有源片段、且源可写时成立。
        removeFromSource: ctx.canRemoveFromSource ? draft.removeFromSource : false,
    };
}

/** 选区内某个通道的音符下标。 */
function indicesOfChannels(notes: readonly MidiNote[], channels: readonly number[]): number[] {
    const wanted = new Set(channels.map(clampPitchChannel));
    const out: number[] = [];
    notes.forEach((note, index) => {
        if (wanted.has(clampPitchChannel(note.channel))) out.push(index);
    });
    return out;
}

/**
 * 计划摘要。
 *
 * 【为什么这里也算一次"有几个组"】对话框要显示"将创建 N 条片段"，而用户在看到结果
 * 之前需要一个可核对的数字。规则与内核 `plan_extract_groups` 完全一致：空通道不建
 * 片段、空选区报错。
 */
export function planExtract(
    draft: MidiPitchReferenceExtractDraft,
    ctx: MidiExtractContext,
): MidiExtractPlan {
    const newTrack = draft.target === "sameTrack" ? 0 : 1;
    if (draft.scope === "selection") {
        const valid = ctx.indices.filter((index) => index >= 0 && index < ctx.notes.length);
        if (valid.length !== ctx.indices.length) {
            return { clips: 0, tracks: 0, notes: 0, error: "midi_extract_invalid_index" };
        }
        if (valid.length === 0) {
            return { clips: 0, tracks: 0, notes: 0, error: "midi_extract_empty" };
        }
        return { clips: 1, tracks: newTrack, notes: valid.length, error: null };
    }
    if (draft.channels.length === 0) {
        return { clips: 0, tracks: 0, notes: 0, error: "midi_extract_empty" };
    }
    if (draft.perChannel) {
        const counts = draft.channels.map(
            (channel) => indicesOfChannels(ctx.notes, [channel]).length,
        );
        const used = counts.filter((count) => count > 0);
        if (used.length === 0) {
            return { clips: 0, tracks: 0, notes: 0, error: "midi_extract_empty" };
        }
        const notes = used.reduce((sum, count) => sum + count, 0);
        return { clips: used.length, tracks: used.length * newTrack, notes, error: null };
    }
    const indices = indicesOfChannels(ctx.notes, draft.channels);
    if (indices.length === 0) {
        return { clips: 0, tracks: 0, notes: 0, error: "midi_extract_empty" };
    }
    return { clips: 1, tracks: newTrack, notes: indices.length, error: null };
}

/** 请求里的 `scope` 载荷。 */
export type MidiExtractScopePayload =
    | { readonly kind: "selection"; readonly indices: number[] }
    | { readonly kind: "channels"; readonly channels: number[] };

/** 后端 `extract_midi_pitch_reference` 的请求体（字段名与 serde 对齐）。 */
export interface MidiExtractRequestPayload {
    readonly sourceClipId: string;
    readonly takeId: string | null;
    readonly scope: MidiExtractScopePayload;
    readonly perChannel: boolean;
    readonly target: "same_track" | "new_track_above" | "new_track_below";
    readonly options: { readonly fill_gaps: boolean; readonly flatten: unknown };
    readonly name: string | null;
    readonly removeFromSource: boolean;
    readonly expectedContentHash: string;
}

const TARGET_WIRE: Readonly<Record<MidiExtractTarget, MidiExtractRequestPayload["target"]>> = {
    sameTrack: "same_track",
    newTrackAbove: "new_track_above",
    newTrackBelow: "new_track_below",
};

/**
 * 草稿 → 后端请求。
 *
 * 【为什么名字的默认值在这里算】按通道提取时后端要拼 "base · CH n"，它需要一个
 * base；单组时后端直接用传进来的名字。两种语义都靠"传什么"区分，因此这里的
 * 取舍必须显式：按通道 → 传 base（源名）；单组 → 传完整默认名。
 */
export function toExtractRequest(
    draft: MidiPitchReferenceExtractDraft,
    args: {
        readonly clipId: string;
        readonly takeId: string | null;
        readonly contentHash: string;
        readonly ctx: MidiExtractContext;
    },
): MidiExtractRequestPayload {
    const perChannel = draft.scope === "channels" && draft.perChannel;
    const trimmed = draft.name.trim();
    const base = trimmed || args.ctx.sourceName;
    const options: MidiPitchReferenceOptions = {
        fillGaps: draft.fillGaps,
        flatten: draft.flatten,
    };
    return {
        sourceClipId: args.clipId,
        takeId: args.takeId,
        scope:
            draft.scope === "selection"
                ? { kind: "selection", indices: [...args.ctx.indices] }
                : { kind: "channels", channels: [...draft.channels] },
        perChannel,
        target: TARGET_WIRE[draft.target],
        options: toBackendMidiPitchReference(options),
        // 按通道：base（后端拼 CH n）；单组：完整名字。
        name: perChannel ? base : trimmed || base + " · Pitch Ref",
        removeFromSource: args.ctx.canRemoveFromSource && draft.removeFromSource,
        expectedContentHash: args.contentHash,
    };
}
