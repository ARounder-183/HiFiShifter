/**
 * 把音高来源**烘焙**成独立片段：纯计划层。
 *
 * # 为什么"烘焙"不是默认路径
 *
 * 派生线是内容的函数：改源音符它就会变。默认就该是"原地当来源"，因为那才是
 * **一份数据**。烘焙是"我现在要一份快照，之后改源不影响它" —— 一个显式的、
 * 低频的决定。
 *
 * # 这一层回答什么
 *
 * 只回答"用户到底要什么"：放在哪条轨道、叫什么名字、会产出几枚音符。
 * 建轨道 / 建片段 / 写内容全在内核一个命令里完成（一次烘焙 = 一个撤销步）。
 * 在这里再算一遍"最终是哪几枚音符"只会与内核形成第二份 flatten 实现。
 */
import type { MidiPitchSourceOptions } from "./pitchSource";

/** 新片段放在哪里。 */
export type MidiBakeTarget = "sameTrack" | "newTrackAbove" | "newTrackBelow";

/** 对话框草稿（纯数据，可单测）。 */
export interface MidiBakeDraft {
    readonly target: MidiBakeTarget;
    /** 空串 = 用模板名。 */
    readonly name: string;
}

/** 计划需要的上下文。 */
export interface MidiBakeContext {
    /** 源片段名（模板名的一部分）。 */
    readonly sourceName: string;
    /** 当前的派生行里有几枚音符（快照给出，内核已经压平过）。 */
    readonly derivedNotes: number;
    /** 这条 take 是不是来源（不是 ⇒ 整条命令不可用）。 */
    readonly isPitchSource: boolean;
}

/** 计划摘要：对话框底部那一行文字的全部输入。 */
export interface MidiBakePlan {
    readonly clips: number;
    readonly notes: number;
    readonly error: "midi_pitch_source_empty" | null;
}

/**
 * 默认草稿。
 *
 * 【为什么默认"新轨下方"】把参考叠在源片段上，用户第一眼看到的是两条片段互相
 * 遮挡；新轨下方既不改变源，也不制造重叠。
 */
export function defaultBakeDraft(): MidiBakeDraft {
    return { target: "newTrackBelow", name: "" };
}

export function planBake(_draft: MidiBakeDraft, ctx: MidiBakeContext): MidiBakePlan {
    if (!ctx.isPitchSource || ctx.derivedNotes <= 0) {
        return { clips: 0, notes: 0, error: "midi_pitch_source_empty" };
    }
    return { clips: 1, notes: ctx.derivedNotes, error: null };
}

const TARGET_WIRE: Readonly<
    Record<MidiBakeTarget, "same_track" | "new_track_above" | "new_track_below">
> = {
    sameTrack: "same_track",
    newTrackAbove: "new_track_above",
    newTrackBelow: "new_track_below",
};

/** 后端 `bake_midi_pitch_source` 的请求体（字段名与 serde 对齐）。 */
export interface MidiBakeRequestPayload {
    readonly sourceClipId: string;
    readonly takeId: string | null;
    readonly target: "same_track" | "new_track_above" | "new_track_below";
    readonly name: string | null;
    readonly expectedContentHash: string;
}

/**
 * 草稿 → 后端请求。
 *
 * 【为什么名字的默认值在这里算】对话框要显示"将创建 1 条片段"，而名字也出现在
 * 同一个摘要里；让后端再猜一次默认名会让两者不一致。
 */
export function toBakeRequest(
    draft: MidiBakeDraft,
    args: {
        readonly clipId: string;
        readonly takeId: string | null;
        readonly contentHash: string;
        readonly ctx: MidiBakeContext;
    },
): MidiBakeRequestPayload {
    const trimmed = draft.name.trim();
    return {
        sourceClipId: args.clipId,
        takeId: args.takeId,
        target: TARGET_WIRE[draft.target],
        name: trimmed.length > 0 ? trimmed : null,
        expectedContentHash: args.contentHash,
    };
}

/** 一份来源规则里被打开的通道数（摘要里说清楚"这条线走几路"）。 */
export function pitchSourceChannelCount(options: MidiPitchSourceOptions): number {
    let count = 0;
    for (let channel = 0; channel < 16; channel += 1) {
        if (options.channels & (1 << channel)) count += 1;
    }
    return count;
}
