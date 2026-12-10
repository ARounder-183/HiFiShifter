/**
 * MIDI 编辑器的**目标**（不变量 I14：一个真值）。
 *
 * > 编辑器只编辑 Take。片段在工程里怎么摆、取多长、播几遍，全部由时间轴负责。
 *
 * 这个模块回答**唯一**一个问题："这个编辑器现在作用于哪一条 take？"
 *
 * - 已绑定 MIDI 片段：目标是那条 take；`consumption` 只用于光标换算与鬼影裁切，
 *   不参与画布长度、不参与编辑域、不暴露为可拖的边界。
 * - 空编辑器：目标是一段**草稿 take**。它没有 clipId，第一次写入时才物化。
 *
 * # 为什么是判别联合而不是"一个袋子 + 四个可空字段"
 *
 * 空编辑器不是"一个有 null 的片段"，它是**另一种东西**：没有 clipId、没有 takeId、
 * 没有工程域起点。写成联合之后，"草稿态下读 `clipId`"是编译错误，而不是一个
 * 悄悄落进 IPC 的 `null`。
 */
import { clampMidiItemLength } from "../../../features/midiEditor/settings";
import {
    resolveClipConsumption,
    resolveDraftConsumption,
    type ClipConsumption,
} from "../../../features/timeline/clipConsumption";

/** 片段在 MIDI 编辑器里的角色。 */
export type MidiItemRole = "midi_take" | "pitch_reference";

/** 已绑定一个真实 take 时的目标。 */
export interface MidiTakeTargetItem {
    readonly kind: "take";
    readonly clipId: string;
    readonly takeId: string | null;
    readonly trackId: string;
    /** 工程域起点。 */
    readonly startSec: number;
    /**
     * 这条 take 怎么被这条片段消费（唯一换算器）。
     *
     * 只用于光标换算 / 鬼影裁切；不参与画布、不参与编辑域。它的周期来自
     * take 的**内容长度**（I201）—— 改内容长度之后，光标立刻按新周期映射。
     */
    readonly consumption: ClipConsumption;
    readonly role: MidiItemRole;
    /** 能不能写（插件只读 / 非活动 take）。 */
    readonly writable: boolean;
}

/**
 * 空编辑器里的**草稿 take**。
 *
 * 它没有 clipId —— 物化（第一次写入）时才真的建一个（见 `useMidiTakeSession` 的
 * `materialize`：内容随创建命令一起落库，因此只产生一条撤销记录）。
 * 长度是"默认 4 小节"，让标尺与视口有一个真实的内容宽可用。
 */
export interface MidiTakeTargetDraft {
    readonly kind: "draft";
    readonly trackId: string | null;
    /**
     * 草稿在**工程域**的起点。
     *
     * 【为什么它必须与消费描述里的 `projectStartSec` 是同一个数】草稿是"未来的
     * 片段"：它的窗口是 `[起点, 起点 + 长度]`。定位、内容长度、物化长度全部走
     * 这一条窗口；两个数一旦不同源，用户在空编辑器里点标尺就会得到"落点在这里、
     * 建出来的片段在那里"。
     */
    readonly startSec: number;
    /** 草稿消费描述（源域 0..length 对应工程域 [startSec, startSec + length]）。 */
    readonly consumption: ClipConsumption;
    readonly role: "midi_take";
    readonly writable: boolean;
}

/** 编辑器当前作用于哪一条 take。 */
export type MidiTakeTarget = MidiTakeTargetItem | MidiTakeTargetDraft;

/** 解析目标时需要的片段字段（只取窗口需要的字段，便于纯函数单测）。 */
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
    /**
     * take 的**内容长度**（秒）。
     *
     * 【为什么它必须在这里】循环周期就是它（引擎 `effective_length_sec`）。
     * 缺了这一个字段，解析出来的周期只能退回"存储的源窗口跨度"—— 那是创建
     * 那一刻的跨度，改过内容长度之后它就是**旧值**，于是播放头按旧周期映射。
     */
    readonly midiTakeLengthSec?: number | null;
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
 * 新建片段对话框的**默认长度**（秒）= 4 小节。
 *
 * 【为什么抽出来】空编辑器的草稿长度和"新建片段"对话框的默认长度是**同一个
 * 概念**，此前是两份互不相干的数：草稿走 `midiDraftLengthSec(midiBarSec(...))`，
 * 对话框写死 `4`（秒）。于是在 60 BPM / 4-4 下，用户先看到的草稿是 16 秒，
 * 点"新建"建出来的却是 4 秒 —— 同一屏里两个"默认长度"。
 *
 * 让两个调用方都走这一个函数，语义就只剩一处：**4 小节**，随速度与拍号变化。
 */
export function midiNewClipDefaultLengthSec(bpm: number, beatsPerBar: number): number {
    return midiDraftLengthSec(midiBarSec(bpm, beatsPerBar));
}

/**
 * 解析"编辑器现在作用于哪一条 take"。
 *
 * | 输入 | kind | 能写 |
 * |---|---|---|
 * | 有 MIDI 目标（`boundary` 非空） | `take` | 宿主可写 且 take 不是只读 |
 * | 音频片段 / 无绑定 | `draft` | 宿主可写 |
 *
 * 【为什么入参叫 `boundary` 而不是 `clip`】它是**一条 Take 的投影**
 * （`midiEditorTarget.projectClipForTake`），不是 Clip 的扁平字段。名字必须不同，
 * 否则下一个人会顺手把 `clip.sourceStartSec` 又读回来 —— 那正是"标尺按另一条
 * Take 解释"的成因。
 */
export function resolveMidiTakeTarget(args: {
    readonly boundary: MidiClipBoundary | null;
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
    /** 草稿在工程域的起点（"进入草稿态那一刻"的播放头，由模型冻结）。 */
    readonly draftStartSec: number;
}): MidiTakeTarget {
    const { boundary, draftLengthSec, draftStartSec, fallbackTrackId, hostWritable, role, takeId } =
        args;
    if (boundary != null) {
        const clipLengthSec = clampMidiItemLength(boundary.lengthSec);
        const sourceStartSec = boundary.sourceStartSec ?? 0;
        const consumption = resolveClipConsumption({
            startSec: boundary.startSec,
            lengthSec: clipLengthSec,
            sourceStartSec,
            sourceEndSec:
                boundary.sourceEndSec ??
                sourceStartSec + clipLengthSec * (boundary.playbackRate ?? 1),
            playbackRate: boundary.playbackRate ?? 1,
            reversed: boundary.reversed ?? false,
            loopEnabled: boundary.loopEnabled ?? false,
            loopPeriodSec: boundary.loopPeriodSec ?? null,
            // 这一行就是「播放头按内容长度回绕」的全部：周期从这里进来。
            contentLengthSec: boundary.midiTakeLengthSec ?? null,
        });
        return {
            kind: "take",
            clipId: boundary.id,
            takeId,
            trackId: boundary.trackId,
            startSec: Math.max(0, boundary.startSec),
            consumption,
            role: role ?? "midi_take",
            writable: hostWritable && !args.takeReadonly,
        };
    }
    const draftLength = clampMidiItemLength(draftLengthSec);
    const draftStart = Math.max(0, Number.isFinite(draftStartSec) ? draftStartSec : 0);
    return {
        kind: "draft",
        // 调用方已按「绑定片段所在轨 → 选中轨 → 第一轨」排好优先级。
        trackId: fallbackTrackId,
        startSec: draftStart,
        consumption: resolveDraftConsumption(draftLength, draftStart),
        role: "midi_take",
        writable: hostWritable,
    };
}
