// Session Take / 源窗口 / 回滚快照 helper。
import type { TimelineClip, TimelineClipTake, TimelineState } from "../../../types/api";
import type { ClipInfo, ClipTakeInfo } from "../sessionTypes";
import { modEuclid, resolveLoopMediaDurationSec } from "../../../utils/loopRender";
import { clampTakeGain } from "../../../utils/gainDb";
import { normalizeChannelMode } from "../../../utils/channelMode";
import { clamp } from "./helpersCore";
import {
    normalizeMidiPitchReference,
    normalizePitchSourceState,
} from "../../midiEditor/pitchSource";
import { applyTimelineState } from "./helpersTimeline";
import type { SessionState } from "./types";
export function parseSelectClipRemoteArg(
    arg:
        | string
        | null
        | {
              clipId: string | null;
              preserveTrackFocus?: boolean;
          },
): { clipId: string | null; preserveTrackFocus: boolean } {
    if (typeof arg === "object" && arg !== null && "clipId" in arg) {
        return {
            clipId: arg.clipId,
            preserveTrackFocus: Boolean(arg.preserveTrackFocus),
        };
    }
    return {
        clipId: arg,
        preserveTrackFocus: false,
    };
}

/**
 * 一条 Take 的音符数组：**按内容哈希复用上一份**。
 *
 * lite 载荷会剥掉 `midi_take_note_data`，只留 count 与 hash（见后端
 * `payload.rs`）。旧实现每次都 `take.midi_take_note_data?.map(...)`，载荷没有就是
 * undefined —— 任何一次轮询之后，**非活跃** MIDI Take 的 lane 预览就整段消失。
 *
 * 复用规则（与顶层 Clip 的 `midiTakeNoteData` 同一口径）：
 * - 有数组：哈希相同且长度相同 ⇒ 复用上一份数组（保住引用身份，几何缓存才命中）；
 * - 没数组：哈希相同 ⇒ 复用；哈希变了 ⇒ undefined（绝不借旧内容画新内容）。
 */
function parseTakeMidiNotes(
    raw: TimelineClipTake["midi_take_note_data"],
    hash: string | undefined,
    previous: ClipTakeInfo | undefined,
): ClipTakeInfo["midiTakeNoteData"] {
    if (raw) {
        if (
            previous?.midiTakeNoteData != null &&
            hash != null &&
            previous.midiTakeContentHash === hash &&
            previous.midiTakeNoteData.length === raw.length
        ) {
            return previous.midiTakeNoteData;
        }
        return raw.map((n) => ({
            startSec: n.start_sec,
            endSec: n.end_sec,
            note: n.note,
            velocity: n.velocity,
            channel: n.channel ?? 0,
            muted: n.muted ?? false,
            releaseVelocity: n.release_velocity ?? 0,
        }));
    }
    if (previous == null) return undefined;
    if (
        hash != null &&
        previous.midiTakeContentHash != null &&
        hash !== previous.midiTakeContentHash
    ) {
        return undefined;
    }
    return previous.midiTakeNoteData;
}

export function parseTimelineClipTake(
    take: TimelineClipTake,
    previous?: ClipTakeInfo,
): ClipTakeInfo {
    // 后端（插件 actor / 独立 App）把音节区间保存在 Take 上；mock 也走同一个
    // camelCase 投影。漏掉这一层会让自动分析的结果在 `fetchTimeline` 后消失，
    // 于是自动分析 effect 再次看到“没有区间”的 Clip —— 在 mock 里就是无限分析
    // 循环（表现为页面无响应、参数区永远空白）。
    return {
        id: take.id,
        name: take.name ?? "",
        gain: clampTakeGain(Number(take.gain ?? 1)),
        sourcePath: take.source_path,
        sourcePathRelative: take.source_path_relative,
        durationSec: Number(take.duration_sec ?? 0) || undefined,
        durationFrames: take.duration_frames,
        sourceSampleRate: take.source_sample_rate,
        sourceStartSec: Number(take.source_start_sec ?? 0) || 0,
        sourceEndSec: Number.isFinite(Number(take.source_end_sec))
            ? Number(take.source_end_sec)
            : 0,
        playbackRate: take.playback_rate != null ? clamp(Number(take.playback_rate), 0.1, 10) : 1,
        reversed: Boolean(take.reversed),
        loopEnabled: Boolean(take.loop_enabled),
        channelMode: normalizeChannelMode(take.channel_mode),
        sourceChannels:
            Number.isFinite(Number(take.source_channels)) && Number(take.source_channels) > 0
                ? Number(take.source_channels)
                : undefined,
        midiNoteData: take.midi_note_data?.map((n) => ({
            startSec: n.start_sec,
            endSec: n.end_sec,
            note: n.note,
            velocity: n.velocity,
            channel: n.channel ?? 0,
        })),
        midiFillGaps: take.midi_fill_gaps ?? false,
        midiTakeNoteData: parseTakeMidiNotes(
            take.midi_take_note_data,
            take.midi_take_content_hash,
            previous,
        ),
        midiTakeNoteCount: take.midi_take_note_count,
        midiTakeLengthSec: take.midi_take_length_sec,
        midiContentKind: take.midi_content_kind,
        midiPitchSource: normalizePitchSourceState(take.midi_pitch_source),
        midiPitchReference: normalizeMidiPitchReference(take.midi_pitch_reference),
        midiPreviewEnabled: take.midi_preview_enabled,
        midiPreviewGainDb: take.midi_monitor_gain_db,
        midiTakeContentHash: take.midi_take_content_hash,
        midiSourcePath: take.midi_source_path,
        syllableSpansSec: take.syllable_spans_sec?.map(([startSec, endSec], index) => ({
            startSec,
            endSec,
            note: take.syllable_notes?.[index] ?? null,
            eventId:
                take.syllable_event_ids?.[index] ?? `${startSec.toFixed(9)}:${endSec.toFixed(9)}`,
        })),
        syllableNotes: Array.isArray(take.syllable_notes) ? take.syllable_notes : undefined,
        syllableEventIds: Array.isArray(take.syllable_event_ids)
            ? take.syllable_event_ids
            : undefined,
        syllableAnalysisWindowSec: Array.isArray(take.syllable_analysis_window_sec)
            ? (take.syllable_analysis_window_sec as [number, number])
            : undefined,
        gameBlockBaseline: take.game_block_baseline
            ? {
                  revision: take.game_block_baseline.revision,
                  algorithm: take.game_block_baseline.algorithm,
                  algorithmVersion: take.game_block_baseline.algorithm_version,
                  sourceSpansSec: take.game_block_baseline.source_spans_sec?.map((span) => ({
                      startSec: span.start_sec,
                      endSec: span.end_sec,
                      note: span.midi_note ?? null,
                      eventId: span.event_id,
                  })),
                  analyzedWindowSec: take.game_block_baseline.analyzed_window_sec,
              }
            : undefined,
        // 宿主的非线性拉伸标记 / take 包络：插件不渲染，但前端要据此把分割/拖边显式
        // 置为只读（见 `clipHasNonlinearStretch` / `clipHasTakeEnvelope`）。
        stretchMarkers: Array.isArray(take.stretch_markers) ? take.stretch_markers : undefined,
        envelopes: take.envelopes ?? undefined,
    };
}

/**
 * Clip → Take 列表。
 *
 * @param previousClip 上一次解析出的同一条 Clip：用来按「Take id + 内容哈希」复用
 *        音符数组。没有它，lite 载荷的每一次轮询都会把非活跃 Take 的音符抹掉。
 */
export function parseClipTakes(
    clip: TimelineClip,
    flat: ClipInfo,
    previousClip?: ClipInfo,
): ClipTakeInfo[] {
    if (Array.isArray(clip.takes) && clip.takes.length > 0) {
        const previousById = new Map(
            (previousClip?.takes ?? []).map((take) => [take.id, take] as const),
        );
        return clip.takes.map((take) => parseTimelineClipTake(take, previousById.get(take.id)));
    }
    // 旧后端/过渡载荷：用 flat 投影合成一个 take。
    const clipRate = clamp(Number(clip.clip_playback_rate ?? 1) || 1, 0.1, 10);
    return [
        {
            id: clip.active_take_id ?? `${clip.id}_take_1`,
            name: flat.name,
            gain: flat.gain,
            sourcePath: flat.sourcePath,
            sourcePathRelative: undefined,
            durationSec: flat.durationSec,
            durationFrames: flat.durationFrames,
            sourceSampleRate: flat.sourceSampleRate,
            sourceStartSec: flat.sourceStartSec,
            sourceEndSec: flat.sourceEndSec,
            playbackRate: clamp(flat.playbackRate / clipRate, 0.1, 10),
            reversed: flat.reversed,
            loopEnabled: flat.loopEnabled,
            channelMode: flat.channelMode,
            sourceChannels: flat.sourceChannels,
            midiNoteData: flat.midiNoteData,
            midiFillGaps: flat.midiFillGaps ?? false,
            // 【F54】旧载荷 fallback 漏了这四个字段：合成出来的那一条 Take 于是
            // 看起来是音频，MIDI 身份 / 内容长度 / 哈希全部丢失。
            midiTakeNoteData: flat.midiTakeNoteData,
            midiTakeNoteCount: flat.midiTakeNoteCount,
            midiTakeLengthSec: flat.midiTakeLengthSec,
            midiContentKind: flat.midiContentKind,
            midiTakeContentHash: flat.midiTakeContentHash,
            midiPitchSource: flat.midiPitchSource ?? null,
            midiPitchReference: flat.midiPitchReference ?? null,
            midiPreviewEnabled: flat.midiPreviewEnabled,
            midiPreviewGainDb: flat.midiPreviewGainDb,
            syllableSpansSec: flat.syllableSpansSec,
            syllableNotes: flat.syllableNotes,
            syllableAnalysisWindowSec: flat.syllableAnalysisWindowSec,
        },
    ];
}

export function getClipRateMultiplier(clip: ClipInfo): number {
    const rate = Number(clip.clipPlaybackRate ?? 1);
    return Number.isFinite(rate) && rate > 0 ? rate : 1;
}

/**
 * 方向翻转（正放 ↔ 倒放）时保持**消费内容**不变的源窗口/锚点换算。
 *
 * 与后端 `flip_direction_source_window` 逐字段同口径，必须在改写
 * `reversed` **之前**调用（内部按"翻转前方向"读取消费窗口）：
 *   - 非 Loop 正放消费窗口 [ss, ss+span)、倒放 [se−span, se)。派生窗口
 *     模型下非锚定方向的存储字段可能陈旧，直接翻布尔会让消费内容跳变
 *     （如裁剪过的 Clip 倒放后播到陈旧 se 所指的文件末段）；
 *   - Loop 的字段承载回绕锚点（引擎正放自 mod(ss, D) 升、倒放自
 *     mod(se, D) 降），换算以原方向消费区间为准：翻为倒放锚定消费
 *     终点 mod(ss + span, D)（自该点下降覆盖原区间的镜像），翻为正放
 *     锚定消费起点 mod(se − span, D)。
 */
export function flipSourceWindowForDirection(
    fields: {
        reversed: boolean;
        loopEnabled: boolean;
        sourceStartSec: number;
        sourceEndSec: number;
    },
    spanSec: number,
    mediaTotalSec: number | null,
): void {
    if (fields.loopEnabled) {
        if (mediaTotalSec != null && mediaTotalSec > 0) {
            if (fields.reversed) {
                // 翻为正放：正放自锚点上升 → 新锚 = 原倒放消费起点。
                fields.sourceStartSec = modEuclid(fields.sourceEndSec - spanSec, mediaTotalSec);
            } else {
                // 翻为倒放：倒放自锚点下降 → 新锚 = 原正放消费终点。
                fields.sourceEndSec = modEuclid(fields.sourceStartSec + spanSec, mediaTotalSec);
            }
        } else if (fields.reversed) {
            // 媒体时长未知：退化为原始字段直算（引擎侧回绕兜底）。
            fields.sourceStartSec = fields.sourceEndSec - spanSec;
        } else {
            fields.sourceEndSec = fields.sourceStartSec + spanSec;
        }
        return;
    }
    if (fields.reversed) {
        // 翻为正放：ss := se − span（原倒放消费窗口的起点）。
        fields.sourceStartSec = fields.sourceEndSec - spanSec;
    } else {
        // 翻为倒放：se := ss + span（原正放消费窗口的终点）。
        fields.sourceEndSec = fields.sourceStartSec + spanSec;
    }
}

/** [`flipSourceWindowForDirection`] 的 Take 封装：span 按该 Take 的组合消费
 * 速率（Clip 倍率 × Take 速率）计算。 */
export function flipTakeSourceWindowForDirection(
    take: ClipTakeInfo,
    lengthSec: number,
    clipRate: number,
): void {
    const clipRateNum = Number.isFinite(clipRate) && clipRate > 1e-6 ? clipRate : 1;
    const takeRate =
        Number.isFinite(take.playbackRate) && take.playbackRate > 1e-6 ? take.playbackRate : 1;
    const span = Math.max(0, Number(lengthSec) || 0) * clipRateNum * takeRate;
    const mediaTotal = resolveLoopMediaDurationSec({
        durationFrames: take.durationFrames,
        sourceSampleRate: take.sourceSampleRate,
        durationSec: take.durationSec,
    });
    flipSourceWindowForDirection(take, span, mediaTotal > 0 ? mediaTotal : null);
}

export function updateActiveTakeFromFlat(clip: ClipInfo): void {
    const takes = clip.takes ?? [];
    const take = takes.find((entry) => entry.id === clip.activeTakeId) ?? takes[0];
    if (!take) return;
    take.gain = clampTakeGain(clip.gain);
    take.sourcePath = clip.sourcePath;
    take.sourcePathRelative = clip.sourcePathRelative;
    take.durationSec = clip.durationSec;
    take.durationFrames = clip.durationFrames;
    take.sourceSampleRate = clip.sourceSampleRate;
    take.sourceStartSec = clip.sourceStartSec;
    take.sourceEndSec = clip.sourceEndSec;
    take.playbackRate = clamp(clip.playbackRate / getClipRateMultiplier(clip), 0.1, 10);
    take.reversed = clip.reversed;
    take.channelMode = clip.channelMode;
    take.sourceChannels = clip.sourceChannels;
    take.loopEnabled = clip.loopEnabled;
    take.midiNoteData = clip.midiNoteData;
    take.midiFillGaps = clip.midiFillGaps;
    if (clip.syllableSpansSec !== undefined) take.syllableSpansSec = clip.syllableSpansSec;
    if (clip.syllableNotes !== undefined) take.syllableNotes = clip.syllableNotes;
    if (clip.syllableEventIds !== undefined) take.syllableEventIds = clip.syllableEventIds;
    if (clip.syllableAnalysisWindowSec !== undefined)
        take.syllableAnalysisWindowSec = clip.syllableAnalysisWindowSec;
    if (clip.gameBlockBaseline !== undefined) take.gameBlockBaseline = clip.gameBlockBaseline;
}

/**
 * “同步编辑所有 Take”的**编辑描述**。
 *
 * 【为什么必须显式列出改了哪些字段】旧实现只要收到任何 patch，就把 flat 上的
 * 源窗口 / 速率**绝对值**复制给全部 Take。于是拖动 Clip 起点、拉伸长度这些
 * 根本不涉及源内容的编辑，也会把 inactive Take 的窗口重置成 active 的窗口 ——
 * 用户看到的是"非活跃波形先闪回、再被后端快照拉回"的抽搐。
 *
 * 只有这里列出的字段才参与同步；未出现的字段保持每条 Take 自己的值。
 */
export interface ClipTakeSyncPatch {
    /** Take 级增益（状态里的 `clip.gain`）。 */
    readonly takeGain?: number;
    /** 组合有效速率（会按 Clip 倍率反推 Take 自身速率）。 */
    readonly playbackRate?: number;
    readonly reversed?: boolean;
    readonly loopEnabled?: boolean;
    readonly channelMode?: number;
    readonly sourceStartSec?: number;
    readonly sourceEndSec?: number;
}

/** 编辑前的 Clip 投影快照（用于把绝对写入换算成相对位移）。 */
export interface ClipTakeSyncBefore {
    readonly sourceStartSec: number;
    readonly sourceEndSec: number;
    readonly activeTakeRate: number;
}

function sanitizeSyncRate(rate: number | undefined): number {
    return Number.isFinite(rate) && (rate as number) > 1e-6 ? (rate as number) : 1;
}

/** 在写入 payload 之前拍下 Clip 投影与 active Take 速率。 */
export function captureClipTakeSyncBefore(clip: ClipInfo): ClipTakeSyncBefore {
    const takes = clip.takes ?? [];
    const active = takes.find((take) => take.id === clip.activeTakeId) ?? takes[0];
    return {
        sourceStartSec: Number(clip.sourceStartSec) || 0,
        sourceEndSec: Number(clip.sourceEndSec) || 0,
        activeTakeRate: active?.playbackRate ?? clip.playbackRate,
    };
}

/**
 * 把一次 Clip 编辑同步到同一 Clip 的其他 Take —— **相对**语义。
 *
 * 规则：
 * - 容器级字段（起点 / 长度 / fade / snapOffset…）永远不触碰 Take；
 * - 增益 / 速率 / 方向 / Loop / 声道是内容级字段，显式出现时同步；
 * - 源窗口：把 active Take 的"旧 → 新"位移换算成源域位移，按**每条 Take 自己
 *   的速率**缩放后平移它自己的窗口。Slip（两端同移）平移两端；trim（单端移动）
 *   按该 Take 的方向改对应端点，Loop 的右缘裁切不动锚点。
 *
 * 这样"相对位置"在所有 Take 上保持，而绝对窗口各自独立。
 */
export function syncTakesForClipEdit(
    state: SessionState,
    clip: ClipInfo,
    patch: ClipTakeSyncPatch,
    before: ClipTakeSyncBefore,
): void {
    updateActiveTakeFromFlat(clip);
    if (!state.syncEditsAcrossTakes) return;
    const takes = clip.takes ?? [];
    if (takes.length <= 1) return;
    const activeId = clip.activeTakeId ?? takes[0]?.id;
    if (activeId === undefined) return;

    const clipRate = getClipRateMultiplier(clip);
    const sourceEdited = patch.sourceStartSec !== undefined || patch.sourceEndSec !== undefined;
    const deltaStart =
        patch.sourceStartSec !== undefined
            ? Number(clip.sourceStartSec) - before.sourceStartSec
            : 0;
    const deltaEnd =
        patch.sourceEndSec !== undefined ? Number(clip.sourceEndSec) - before.sourceEndSec : 0;
    const hasStart = Math.abs(deltaStart) > 1e-9;
    const hasEnd = Math.abs(deltaEnd) > 1e-9;
    const slip = hasStart && hasEnd;
    // trim 的单端位移 → 被拖的是哪条时间轴边缘（倒放下源字段镜像）。
    let trimEdge: "left" | "right" | null = null;
    if (sourceEdited && !slip) {
        if (hasStart) trimEdge = clip.reversed ? "right" : "left";
        else if (hasEnd) trimEdge = clip.reversed ? "left" : "right";
    }
    const activeRate = sanitizeSyncRate(before.activeTakeRate);

    for (const take of takes) {
        if (take.id === activeId) continue;
        const takeRateBefore = sanitizeSyncRate(take.playbackRate);
        const takeLoopBefore = take.loopEnabled;
        const takeReversedBefore = take.reversed;
        const ratio = takeRateBefore / activeRate;

        if (patch.takeGain !== undefined) {
            take.gain = clampTakeGain(patch.takeGain);
        }
        if (patch.playbackRate !== undefined) {
            // 请求的是组合有效速率；按 Clip 倍率反推 Take 自身速率。
            take.playbackRate = clamp(patch.playbackRate / clipRate, 0.1, 10);
        }
        if (sourceEdited && (hasStart || hasEnd)) {
            if (slip) {
                take.sourceStartSec += deltaStart * ratio;
                take.sourceEndSec += deltaEnd * ratio;
            } else if (trimEdge !== null && !(takeLoopBefore && trimEdge === "right")) {
                const delta =
                    (hasStart ? deltaStart : deltaEnd) *
                    ratio *
                    (takeReversedBefore === clip.reversed ? 1 : -1);
                if (trimEdge === "left") {
                    if (takeReversedBefore) take.sourceEndSec += delta;
                    else take.sourceStartSec += delta;
                } else if (takeReversedBefore) {
                    take.sourceStartSec += delta;
                } else {
                    take.sourceEndSec += delta;
                }
            }
            if (takeLoopBefore) {
                const mediaDuration = resolveLoopMediaDurationSec({
                    durationFrames: take.durationFrames,
                    sourceSampleRate: take.sourceSampleRate,
                    durationSec: take.durationSec,
                });
                if (mediaDuration > 1e-9) {
                    take.sourceStartSec =
                        ((take.sourceStartSec % mediaDuration) + mediaDuration) % mediaDuration;
                    take.sourceEndSec =
                        ((take.sourceEndSec % mediaDuration) + mediaDuration) % mediaDuration;
                }
            }
        }
        if (patch.reversed !== undefined && takeReversedBefore !== patch.reversed) {
            // 未显式给窗口时，按该 Take 自己的窗口/速率换算方向，保持内容不跳。
            if (!sourceEdited) {
                flipTakeSourceWindowForDirection(take, clip.lengthSec, clipRate);
            }
            take.reversed = patch.reversed;
        }
        if (patch.loopEnabled !== undefined) {
            take.loopEnabled = patch.loopEnabled;
        }
        if (patch.channelMode !== undefined) {
            take.channelMode = normalizeChannelMode(patch.channelMode);
        }
    }
}

export function applyActiveTakeToFlat(clip: ClipInfo, take: ClipTakeInfo): void {
    clip.gain = clampTakeGain(take.gain);
    clip.sourcePath = take.sourcePath;
    clip.sourcePathRelative = take.sourcePathRelative;
    clip.durationSec = take.durationSec;
    clip.durationFrames = take.durationFrames;
    clip.sourceSampleRate = take.sourceSampleRate;
    clip.sourceStartSec = take.sourceStartSec;
    clip.sourceEndSec = take.sourceEndSec;
    clip.playbackRate = getClipRateMultiplier(clip) * take.playbackRate;
    clip.reversed = take.reversed;
    clip.channelMode = take.channelMode;
    clip.sourceChannels = take.sourceChannels;
    clip.loopEnabled = take.loopEnabled;
    clip.midiNoteData = take.midiNoteData;
    clip.midiNoteCount = take.midiNoteData?.length;
    clip.midiFillGaps = take.midiFillGaps ?? false;
    clip.midiTakeNoteData = take.midiTakeNoteData;
    clip.midiTakeNoteCount = take.midiTakeNoteCount ?? take.midiTakeNoteData?.length;
    clip.midiTakeLengthSec = take.midiTakeLengthSec;
    clip.midiContentKind = take.midiContentKind;
    clip.midiPitchSource = take.midiPitchSource;
    clip.midiPitchReference = take.midiPitchReference;
    clip.midiPreviewEnabled = take.midiPreviewEnabled;
    clip.midiPreviewGainDb = take.midiPreviewGainDb;
    clip.midiTakeContentHash = take.midiTakeContentHash;
    if (take.syllableSpansSec !== undefined) clip.syllableSpansSec = take.syllableSpansSec;
    if (take.syllableNotes !== undefined) clip.syllableNotes = take.syllableNotes;
    if (take.syllableEventIds !== undefined) clip.syllableEventIds = take.syllableEventIds;
    if (take.syllableAnalysisWindowSec !== undefined)
        clip.syllableAnalysisWindowSec = take.syllableAnalysisWindowSec;
    if (take.gameBlockBaseline !== undefined) clip.gameBlockBaseline = take.gameBlockBaseline;
}

/**
 * 应用权威时间轴，但保留前端当前播放光标。
 *
 * 后端 `TimelineState.playhead_sec` 只在显式 seek / transport 操作时同步；
 * 普通 take 管理命令返回的全量快照可能携带旧值。切换/管理 take 不应该
 * 改变播放位置，因此这里在覆写后恢复本地光标。
 */
/**
 * DAW 惯例：分割后选中右段、取消左段。
 *
 * 左段继承被分割 clip 的原 id（选择因此"残留"在左段上），右段为后端新建
 * clip，经 payload.created_clip_ids 按输入顺序返回。这里把单选/多选迁移到
 * 右段：
 * - 多选中未被分割的成员保持选中；
 * - 原单选若属于被分割的 clip，则映射到其对应右段（输入与右段按顺序
 *   一一对应；数量不一致时回退到第一个右段）。
 */
export function applySplitSelection(
    state: SessionState,
    action: { meta: { arg: { clipId?: string; clipIds?: string[] } } },
    payload: { created_clip_ids?: string[] | null } & TimelineState,
) {
    const prevSelectedClipId = state.selectedClipId;
    const prevMultiSelectedClipIds = state.multiSelectedClipIds;
    applyTimelineState(state, payload, { force: true });

    const arg = action.meta.arg ?? {};
    const argIds = arg.clipIds ?? (arg.clipId ? [arg.clipId] : []);
    const splitOriginals = new Set(argIds);
    const rightIds = (payload.created_clip_ids ?? []).filter((id) =>
        state.clips.some((clip) => clip.id === id),
    );
    if (rightIds.length === 0) {
        return;
    }
    state.multiSelectedClipIds = [
        ...prevMultiSelectedClipIds.filter((id) => !splitOriginals.has(id)),
        ...rightIds,
    ];
    // 分割把右段设为选中，属动作驱动（用户没表达"整组拖动"）。
    state.multiSelectionIntentional = false;
    if (prevSelectedClipId && splitOriginals.has(prevSelectedClipId)) {
        const selectedIndex = argIds.indexOf(prevSelectedClipId);
        state.selectedClipId =
            selectedIndex >= 0 && argIds.length === rightIds.length
                ? rightIds[selectedIndex]
                : rightIds[0];
    }
}

export function applyTimelineStatePreservingPlayhead(
    state: SessionState,
    timeline: TimelineState,
): void {
    const playheadSec = state.playheadSec;
    applyTimelineState(state, timeline, { force: true });
    state.playheadSec = Math.max(0, Number(playheadSec ?? 0) || 0);
}

// ── Take 乐观切换的回滚支持 ─────────────────────────────────────────────
// pending 阶段会本地切换 activeTakeId 并物化平铺投影；后端失败（rejected 或
// fulfilled ok:false）时若无回滚，UI 显示与音频引擎播放的内容将持续分裂，
// 直到下一次全量 fetchTimeline。这里按 clipId 记录切换前快照供恢复。

export type TakeOptimisticFlat = Pick<
    ClipInfo,
    | "gain"
    | "sourcePath"
    | "sourcePathRelative"
    | "durationSec"
    | "durationFrames"
    | "sourceSampleRate"
    | "sourceStartSec"
    | "sourceEndSec"
    | "playbackRate"
    | "clipPlaybackRate"
    | "reversed"
    | "loopEnabled"
    | "midiNoteData"
    | "midiNoteCount"
    | "midiFillGaps"
    | "midiTakeNoteData"
    | "midiTakeNoteCount"
    | "midiTakeLengthSec"
    | "midiContentKind"
    | "midiPitchSource"
    | "midiPitchReference"
    | "midiPreviewEnabled"
    | "midiPreviewGainDb"
    | "midiTakeContentHash"
    | "syllableSpansSec"
>;

export const pendingTakeRollbacks = new Map<
    string,
    { activeTakeId: string | undefined; flat: TakeOptimisticFlat; take?: ClipTakeInfo }
>();

/** Immer draft 的 Take 也要脱壳：producer 结束后模块级快照不能留吊销代理。 */
function cloneTakeSnapshot(take: ClipTakeInfo): ClipTakeInfo {
    return JSON.parse(JSON.stringify(take)) as ClipTakeInfo;
}

/**
 * take 快照要浅拷贝的字段。
 *
 * 【为什么带 `satisfies`】`TakeOptimisticFlat` 是 `Pick<ClipInfo, …>`，键集合
 * 必须与它一致。原先只靠一句注释声称"由类型约束保证"，而下面那行
 * `@ts-expect-error` 恰恰**禁用**了这个保证 —— `ClipInfo` 上某键改名或删除时，
 * 回滚会静默写入 `undefined` 而不是编译失败。`satisfies` 把这条不变量交还给
 * 编译器：键写错、写重、或指向已不存在的字段，都会在编译期报错。
 */
export const TAKE_FLAT_KEYS = [
    "gain",
    "sourcePath",
    "sourcePathRelative",
    "durationSec",
    "durationFrames",
    "sourceSampleRate",
    "sourceStartSec",
    "sourceEndSec",
    "playbackRate",
    "clipPlaybackRate",
    "reversed",
    "loopEnabled",
    "midiNoteData",
    "midiNoteCount",
    "midiFillGaps",
    "midiTakeNoteData",
    "midiTakeNoteCount",
    "midiTakeLengthSec",
    "midiContentKind",
    "midiPitchSource",
    "midiPitchReference",
    "midiPreviewEnabled",
    "midiPreviewGainDb",
    "midiTakeContentHash",
    "syllableSpansSec",
] as const satisfies readonly (keyof TakeOptimisticFlat)[];

export function snapshotTakeValue(value: unknown): unknown {
    // captureTakeRollback 在 Immer producer 内运行：对象/数组字段（如
    // midiNoteData）读到的是 draft 代理，存进模块级 Map 后会在 producer
    // 结束时被吊销；回滚时把吊销代理写回 state 会让 Immer finalization
    // 抛 "Cannot perform 'get' on a proxy that has been revoked"。
    // 这里做一次脱壳拷贝（take 快照字段均为 JSON 数据）。
    if (value === null || typeof value !== "object") return value;
    // Immer draft 是 Proxy，structuredClone 会抛 DataCloneError；普通对象则走
    // structuredClone（比 JSON 往返快，且保留 undefined / Date 等 JSON 会丢的值）。
    try {
        return structuredClone(value);
    } catch {
        return JSON.parse(JSON.stringify(value)) as unknown;
    }
}

export function captureTakeRollback(
    state: SessionState,
    clipIds: readonly string[],
    takeId?: string,
): void {
    for (const clipId of clipIds) {
        const clip = state.clips.find((entry) => entry.id === clipId);
        if (!clip) continue;
        // 同一 clip 已有待回滚快照时保留**最早**的那份：快速连续切换两次且
        // 都失败时，第二次失败后仍能回到最初的 take，而不是中间态。
        if (pendingTakeRollbacks.has(clipId)) continue;
        const flat = {} as TakeOptimisticFlat;
        for (const key of TAKE_FLAT_KEYS) {
            // 【为什么这里是一次显式放宽，而不是 `@ts-expect-error`】TS 不做
            // "联合键"的相关推理：`flat[key]` 与 `clip[key]` 在同一联合键下各自
            // 展开成联合类型，赋值要求逐成员可赋值，编译器无法关联二者。
            // `@ts-expect-error` 会连同**键拼错**这类真错误一起吞掉；这里只把目标
            // 类型放宽成 `Record<string, unknown>`，键的合法性仍由上面的
            // `satisfies` 在编译期守住。
            (flat as Record<string, unknown>)[key] = snapshotTakeValue(clip[key]);
        }
        const take =
            takeId !== undefined ? clip.takes?.find((entry) => entry.id === takeId) : undefined;
        pendingTakeRollbacks.set(clipId, {
            activeTakeId: clip.activeTakeId,
            flat,
            ...(take ? { take: cloneTakeSnapshot(take) } : {}),
        });
    }
}

export function restoreTakeRollback(state: SessionState, clipIds: readonly string[]): void {
    for (const clipId of clipIds) {
        const snapshot = pendingTakeRollbacks.get(clipId);
        if (!snapshot) continue;
        pendingTakeRollbacks.delete(clipId);
        const clip = state.clips.find((entry) => entry.id === clipId);
        if (!clip) continue;
        clip.activeTakeId = snapshot.activeTakeId;
        Object.assign(clip, snapshot.flat);
        // reversed / channelMode 的乐观修改落在 take 条目自身；flat 投影还原后
        // 若不同步还原它，下一次应用 active take 又会把失败的值物化回来。
        if (snapshot.take && clip.takes) {
            const index = clip.takes.findIndex((entry) => entry.id === snapshot.take!.id);
            if (index >= 0) clip.takes[index] = cloneTakeSnapshot(snapshot.take);
        }
    }
}

export function clearTakeRollback(clipIds: readonly string[]): void {
    for (const clipId of clipIds) {
        pendingTakeRollbacks.delete(clipId);
    }
}

/**
 * take 族异步操作的「过期响应守卫」。
 *
 * 与 `setClipStateRemote.fulfilled` 的 `_latestEditRequestId` 同一机制、同一动机：
 * 后端命令在线程池上并发执行，响应可能乱序到达；用户打开/新建工程时
 * `openProject/newProject.pending` 会把 `_latestEditRequestId` 置空作废一切在途
 * 编辑响应。take 族的权威回包是**整份 TimelineState 覆写**，不做守卫的话：
 * (a) 工程切换在途的 take 响应会把旧工程的时间线整体压回新工程上；
 * (b) 快速连续切换时旧响应后到，把 UI 回滚到过期 take（后端却持更新状态）。
 * 每个 take 族 thunk 在 `.pending` 登记 `requestId`，`.fulfilled`/`.rejected`
 * 只采纳仍是最新的那份。
 */
export function takeRequestIsStale(state: SessionState, requestId: string): boolean {
    return state._latestEditRequestId !== requestId;
}

/**
 * 将后端返回的 TimelineState 全量覆写到前端 Redux state。
 *
 * @param force  默认 false。当 `_interactionLockCount > 0`（用户正在拖动/滑动等连续交互）
 *               且 force 为 false 时，函数直接 return，跳过全量覆写，避免过期后端快照覆盖
 *               前端乐观更新导致的 UI 闪烁。
 *               对于"权威操作"（open/new/import/undo/redo/save/fetchTimeline 等），
 *               应传 `force: true` 以确保状态一定被应用。
 *               `adoptPlayhead: true` 时采纳载荷的 playhead_sec —— 仅限工程生命
 *               周期载入（打开/新建/导入）与撤销/重做（检查点快照即回退/
 *               恢复后的后端实际光标，视觉编辑点必须跟随）等播放头权威流程。
 *               编辑类命令不得传入：它们携带的 playhead_sec 是编辑未触及的
 *               旧值（播放期间停留在本次播放的起始位置），采纳会让光标跳变。
 */
