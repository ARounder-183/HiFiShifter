/**
 * 片段边界（**不变量 I14：一个真值**）。
 *
 * > MIDI 编辑器画的那条竖线、越界判定、播放范围、时间轴上的矩形宽度、宿主 item
 * > 的右缘，是同一个数：`clip.lengthSec`。
 *
 * # 旧实现为什么是错的
 *
 * 两个数互不投影：
 *
 * - `Clip.length_sec` —— 时间轴上的矩形宽度、播放区间、宿主 item 的 `D_LENGTH`；
 * - `MidiTakeData.length_sec` —— MIDI 编辑器画的那条竖线、越界判定、收口目标。
 *
 * 末端手柄改的是后者，而时间轴画的是前者；后端 `set_midi_take` 也不投影到
 * `clip.length_sec`。于是"拖了没反应"在独立 App 里是"只改了编辑器自己那条线"，
 * 在插件里更糟 —— 下一轮 `project_host_item_geometry_locked` 直接拿宿主的
 * `D_LENGTH` 把它覆盖回去。
 *
 * 现在这个模块回答**唯一**一个问题："这个编辑器现在作用于哪一段？"，答案里带着
 * 那条边界。`take.length_sec` 退回它本来的身份：**内容长度**（信息对话框、
 * 导出 SMF 的末事件、收口目标）。
 *
 * # 为什么是判别联合而不是"一个袋子 + 四个可空字段"
 *
 * 空编辑器不是"一个有 null 的片段"，它是**另一种东西**：没有 clipId、没有 takeId、
 * 没有工程域起点。写成联合之后，"草稿态下读 `clipId`"是编译错误，而不是一个
 * 悄悄落进 IPC 的 `null`。
 */

import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import {
    resolveMidiDraftWindow,
    resolveMidiItemWindow,
    type MidiItemWindow,
} from "../../../features/midiEditor/itemWindow";

/** 片段在 MIDI 编辑器里的角色。 */
export type MidiItemRole = "midi_take" | "pitch_reference";

/** 已绑定一个真实片段时的目标。 */
export interface MidiItemTargetItem {
    readonly kind: "item";
    readonly clipId: string;
    readonly takeId: string | null;
    readonly trackId: string;
    /** 工程域起点。 */
    readonly startSec: number;
    /** **片段长度**（工程域；唯一边界，见 I14）。 */
    readonly projectLengthSec: number;
    /** @deprecated 读 `projectLengthSec`；保留别名只为逐点迁移。 */
    readonly lengthSec: number;
    /** 源域消费窗口（边界 / 越界 / 裁切 / 适配的唯一来源，见 I15）。 */
    readonly itemWindow: MidiItemWindow;
    readonly role: MidiItemRole;
    /** 能不能写（插件只读 / 非活动 take）。 */
    readonly writable: boolean;
}

/**
 * 空编辑器里的**草稿片段**。
 *
 * 它没有 clipId —— 物化（第一次写入）时才真的建一个（见 `useMidiDraftItem`）。
 * 长度是"默认 4 小节"，让边界线、标尺与视口有一个真实的内容宽可用。
 */
export interface MidiItemTargetDraft {
    readonly kind: "draft";
    readonly trackId: string | null;
    readonly projectLengthSec: number;
    /** @deprecated 读 `projectLengthSec`。 */
    readonly lengthSec: number;
    /** 草稿窗口（源域与工程域同起点，0..length）。 */
    readonly itemWindow: MidiItemWindow;
    readonly role: "midi_take";
    readonly writable: boolean;
}

/** 编辑器当前作用于哪一段。 */
export type MidiItemTarget = MidiItemTargetItem | MidiItemTargetDraft;

/** 解析目标时需要的片段字段（只取边界需要的四个，便于纯函数单测）。 */
export interface MidiClipBoundary {
    readonly id: string;
    readonly trackId: string;
    readonly startSec: number;
    readonly lengthSec: number;
    /** 以下五项只在「片段消费窗口」里使用；缺省按未裁剪正放处理。 */
    readonly sourceStartSec?: number;
    readonly sourceEndSec?: number;
    readonly playbackRate?: number;
    readonly reversed?: boolean;
    readonly loopEnabled?: boolean;
    readonly loopPeriodSec?: number | null;
}

/**
 * 草稿片段的默认长度：**4 小节**。
 *
 * 【为什么是小节而不是秒】DAW 的默认新片段是"几个小节"，因为用户下一步一定是
 * 画音符，而音符按小节思考。4 秒在 60 BPM 下是 4 拍、在 180 BPM 下是 12 拍 ——
 * 同一个默认值在两种速度下是两种东西。
 */
export const MIDI_DRAFT_ITEM_BARS = 4;

/** 一小节的秒数（非法输入退回 2 秒，即 120 BPM 的 4/4）。 */
export function midiBarSec(bpm: number, beatsPerBar: number): number {
    const safeBpm = Number.isFinite(bpm) && bpm > 0 ? bpm : 120;
    const safeBeats = Number.isFinite(beatsPerBar) && beatsPerBar > 0 ? beatsPerBar : 4;
    return (60 / safeBpm) * safeBeats;
}

/** 草稿片段的默认长度（秒）。 */
export function midiDraftLengthSec(barSec: number): number {
    const bar = Number.isFinite(barSec) && barSec > 0 ? barSec : 2;
    return clampMidiItemLength(MIDI_DRAFT_ITEM_BARS * bar);
}

/**
 * 片段末端**为什么不能拖**（`null` = 能拖）。
 *
 * 只有一种"不能"：宿主 / 只读 take 不允许写。提示语也只有一句。
 *
 * # 为什么倒放与 Loop 不再禁用（第四轮改判）
 *
 * 旧实现把这两种情况判成"拖了不会带来更多内容"，于是手柄禁用并提示"请在时间轴
 * 调整长度"。那条判据的**事实是错的**：`clip.lengthSec` 从来不是"内容有多长"，
 * 它是**裁剪窗**——播放多久、消费多少源。
 *
 * - Loop：长度就是循环播几圈，拖长 = 多播几圈（内容按周期重复，见
 *   `MidiEditorNotesCanvas` 的"循环重复"层）；
 * - 倒放：长度是"从 `sourceEndSec` 往回消费多少"，拖长 = 往前多取一段。
 *
 * 两种情况下 `patch_clip_state` 都只写 `c.length_sec`，而
 * `clip_playback_window_sec` 对这两种模式都有正确的窗口公式 —— 后端早就支持，
 * 是前端的准入判据在撒谎（I25：准入与效果必须读同一份事实）。
 *
 * 【为什么不再"禁用而不是拖了没用"】那条理由只在"拖了真的没用"时成立。现在拖了
 * 有用，禁用就成了"明明能做却不给做"——比拖了回弹更糟。
 */
export type MidiItemEndResizeBlock = "host";

/** 片段末端能不能拖；不能时给出原因。 */
export function resolveItemEndResizeBlock(target: MidiItemTarget): MidiItemEndResizeBlock | null {
    return target.writable ? null : "host";
}

/**
 * 把任意长度夹进 `MIDI_ITEM_LENGTH` 并去掉浮点尾巴（1ms 取整）。
 *
 * 【为什么取整在这里】长度会写回宿主（`D_LENGTH`）。`0.30000000000000004`
 * 这种尾巴在 REAPER 里表现为"item 右缘比网格差一点点"，而用户永远调不回来。
 */
export function clampMidiItemLength(lengthSec: number): number {
    if (!Number.isFinite(lengthSec)) return MIDI_ITEM_LENGTH.min;
    const clamped = Math.max(MIDI_ITEM_LENGTH.min, Math.min(MIDI_ITEM_LENGTH.max, lengthSec));
    return Math.round(clamped * 1000) / 1000;
}

/**
 * 解析"编辑器现在作用于哪一段"。
 *
 * 四种绑定状态 → 两个分支：
 *
 * | 绑定 | kind | 边界 | 能写 |
 * |---|---|---|---|
 * | 有 MIDI 片段 | `item` | `clip.lengthSec` | 宿主可写 且 take 不是只读 |
 * | 有音频片段 | `draft` | 4 小节 | 宿主可写 |
 * | 无绑定 | `draft` | 4 小节 | 宿主可写 |
 *
 * "能写"与"有片段"从此正交 —— 旧实现把它们焊死在 `if (!snapshot) return` 里，
 * 于是空编辑器是一个只读海报。
 */
export function resolveMidiItemTarget(args: {
    readonly clip: MidiClipBoundary | null;
    /** 这个片段的内容是不是 MIDI（音频片段不能当 MIDI 编辑器的主体）。 */
    readonly isMidiClip: boolean;
    readonly takeId: string | null;
    readonly role: MidiItemRole | null;
    /** 非活动 take（插件里的只读 take）。 */
    readonly takeReadonly: boolean;
    /** 宿主是否允许写入（独立 App 恒真；插件按能力位）。 */
    readonly hostWritable: boolean;
    /** 空编辑器落在哪条轨道（选中轨道 → 第一条）。 */
    readonly fallbackTrackId: string | null;
    /** 草稿长度（秒）；由 `midiDraftLengthSec` 给出。 */
    readonly draftLengthSec: number;
}): MidiItemTarget {
    const { clip, draftLengthSec, fallbackTrackId, hostWritable, isMidiClip, role, takeId } = args;
    if (clip != null && isMidiClip) {
        const projectLengthSec = clampMidiItemLength(clip.lengthSec);
        const itemWindow = resolveMidiItemWindow({
            startSec: clip.startSec,
            lengthSec: projectLengthSec,
            sourceStartSec: clip.sourceStartSec ?? 0,
            sourceEndSec:
                clip.sourceEndSec ??
                (clip.sourceStartSec ?? 0) + projectLengthSec * (clip.playbackRate ?? 1),
            playbackRate: clip.playbackRate ?? 1,
            reversed: clip.reversed ?? false,
            loopEnabled: clip.loopEnabled ?? false,
            loopPeriodSec: clip.loopPeriodSec ?? null,
        });
        return {
            kind: "item",
            clipId: clip.id,
            takeId,
            trackId: clip.trackId,
            startSec: Math.max(0, clip.startSec),
            // 边界来自 **clip**，不是 take —— 这就是 I14 的全部内容。
            projectLengthSec,
            lengthSec: projectLengthSec,
            itemWindow,
            role: role ?? "midi_take",
            writable: hostWritable && !args.takeReadonly,
        };
    }
    const draftLength = clampMidiItemLength(draftLengthSec);
    return {
        kind: "draft",
        // 有音频片段时，草稿落在它所在的轨道上（用户是在"这一轨"里工作）。
        trackId: clip?.trackId ?? fallbackTrackId,
        projectLengthSec: draftLength,
        lengthSec: draftLength,
        itemWindow: resolveMidiDraftWindow(draftLength),
        role: "midi_take",
        writable: hostWritable,
    };
}
