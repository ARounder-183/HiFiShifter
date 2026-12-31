// Session 时间线快照应用与导入 upsert helper。
import type { TimelineClip } from "../../../types/api";
import type { GridSize } from "../sessionTypes";
import { clampGain, clampTakeGain } from "../../../utils/gainDb";
import { normalizeChannelMode } from "../../../utils/channelMode";
import { SCALE_KEYS } from "../../../utils/musicalScales";
import type { ScaleLike } from "../../../utils/musicalScales";
import { sanitizeCustomScalePreset } from "../../../utils/customScales";
import { clampDenominator, fromBackendTempoMap, TEMPO_DENOMINATORS } from "../../../utils/tempoMap";
import type { SessionState, StretchAlgorithmOption } from "./types";
import {
    applyTimelineTracksOnly,
    normalizeClipColor,
    clamp,
    importedClipId,
    basenameFromPath,
} from "./helpersCore";
import {
    normalizeMidiPitchReference,
    normalizePitchSourceState,
} from "../../midiEditor/pitchSource";
import { pruneMidiClipCaches } from "../../midiEditor/clipPreview";
import { parseClipTakes } from "./helpersTakes";
import { intentPlayheadSec } from "./playheadIntent";
import { VALID_GRID_SIZES } from "./settings";
import { deferSnapshot, expireStaleGesture, isGestureActive } from "../gestureSession";
import { describeRejectedPayload, readTimelinePatch } from "./timelinePatch";
import { emitEditTelemetry } from "../editTelemetry";
import { markUiAction } from "../../../services/uiStallWatchdog";
import { withStage } from "../../../services/mainThreadBeacon";
/**
 * 把后端的时间线载荷应用到会话状态。
 *
 * 三道闸，顺序不能换：
 *
 * ① **手势会话**（`_gestureDepth > 0`）：不落地，只把最新一份推迟到手势结束。
 *    这是「拖着拖着弹回去」的根治点 —— 手势期间的任何后端快照都描述的是
 *    用户手指**还没做完**的那个状态。
 * ② **版本号仲裁**（`payload.revision`）：比手上那份旧就丢。它替代了原先按
 *    「请求身份」判新旧的单槽 `_latestEditRequestId` —— 后者会让不同动作互相
 *    作废（分割的回包被随后一个改音量的回包挤掉）。
 * ③ **兼容分支**：载荷没有版本号（旧后端 / 插件宿主快照）时退回单槽 requestId
 *    比对。这条分支只在混跑旧后端时生效，不是新逻辑的一部分。
 *
 * @param opts.force          跳过①（工程生命周期 / 撤销重做 / 录音导入等**必须**
 *                            立刻生效**的载荷）。这些路径都不在手势中发生；万一
 *                            真的发生（用户从菜单打开工程而某个指针事件丢了），
 *                            也必须让用户看到新工程而不是卡在旧时间线上。
 * @param opts.requestId      兼容分支用的请求身份（`action.meta.requestId`）。
 * @param opts.preserveProjectNotes / adoptPlayhead 语义不变。
 * @param opts.preserveSelection 保留时间线的选中片段 / 选中轨道（MIDI 写回用：
 *                            那是**编辑器内部**的动作，不该顺手换掉时间线的选中）。
 */
/**
 * 这一次载荷是否该推进参数刷新 epoch。
 *
 * 三条都是"宁可多取一次"的方向：没有版本号（旧后端/合成载荷）或还没见过版本号时
 * 一律推进；只有「同一个版本号再次出现」才确认参数没变。
 */
export function shouldAdvanceParamsEpoch(
    paramsRevision: number | null,
    lastParamsRevision: number | undefined,
): boolean {
    if (paramsRevision === null || lastParamsRevision === undefined) return true;
    return paramsRevision !== lastParamsRevision;
}

export function applyTimelineState(
    ...args: Parameters<typeof applyTimelineStateInner>
): ReturnType<typeof applyTimelineStateInner> {
    /*
     * 阶段归因：这份载荷要在主线程上「反序列化 + 逐 clip 映射 + 逐 note 建对象」，
     * 工程越大这一下越久，而且恰好发生在用户松手的那一刻。
     *
     * 【为什么用 withStage 而不是再调一次 markUiAction】markUiAction 只在内存里
     * 留一个字符串，主线程永久阻塞时没有任何另一条线程能读到它（上一轮 23 秒挂起
     * 上报 0 条的直接原因）。withStage 写的是跨线程可读的信标，并且用 try/finally
     * 保证「进去了没出来」这件事本身成为证据。
     */
    return withStage("timeline.applySnapshot", () => applyTimelineStateInner(...args));
}

function applyTimelineStateInner(
    state: SessionState,
    timeline: unknown,
    opts?: {
        force?: boolean;
        preserveProjectNotes?: boolean;
        adoptPlayhead?: boolean;
        requestId?: string;
        /**
         * 保留时间线的选中片段 / 选中轨道（缺省 = 采纳载荷里的值）。
         *
         * 【为什么需要】MIDI 写回是**编辑器内部**的动作：用户此刻的注意力在卷帘里，
         * 一次音符编辑不该顺手把时间线的选中片段换掉。而"新建 MIDI 片段"对话框
         * 是用户的直接意图，它**不**传这一位（新建的片段就该被选中）。
         */
        preserveSelection?: boolean;
    },
) {
    /*
     * 卡顿归因：这份载荷要在主线程上「反序列化 + 逐 clip 映射 + 逐 note 建对象」。
     * 工程越大这一下越久，而它恰好发生在用户松手的那一刻 —— 出问题时日志里必须
     * 能回答「主线程当时在干什么」。
     */
    markUiAction("timeline.applySnapshot");

    // ⓪ **载荷规约**：把任意形状的后端载荷规约成补丁（见 `timelinePatch`）。
    // 形状不对就整份丢弃 —— 半铺（轨道换了、片段没换）比不铺更难查，
    // 而 `undefined.map` 抛在 Immer 的 produce 内部会让手势深度永远减不回来。
    const patch = readTimelinePatch(timeline);
    if (patch === null) {
        emitEditTelemetry("warn", "snapshot.rejected", {
            reason: describeRejectedPayload(timeline),
        });
        return;
    }

    const revision = patch.revision;

    // ① 手势会话期间：只推迟，不落地。
    // 先做一次**会话自愈**：卡死的手势会话必须在下一份快照到达时被强制收尾，
    // 否则深度永远停在 1、所有快照被无限推迟、时间轴再也不更新（"程序死了"）。
    const expiry = expireStaleGesture(state);
    if (expiry.expired) {
        emitEditTelemetry("warn", "gesture.expired", {
            kind: expiry.kind ?? "none",
            droppedDeferred: expiry.droppedDeferred,
            reason: state._gestureAbortReason ?? "unknown",
        });
    }
    if (!opts?.force && isGestureActive(state)) {
        const replaced = deferSnapshot(state, { revision, payload: timeline });
        emitEditTelemetry("debug", "snapshot.deferred", {
            revision: revision ?? -1,
            gestureKind: state._gestureKind ?? "none",
            depth: state._gestureDepth,
            replaced,
        });
        return;
    }

    // ② 版本号仲裁：旧快照直接丢弃（这就是「迟到的旧回包不能覆盖新状态」）。
    if (revision != null) {
        if (revision < state.timelineRevision) {
            emitEditTelemetry("warn", "snapshot.dropped", {
                revision,
                currentRevision: state.timelineRevision,
                reason: "stale-revision",
            });
            return;
        }
        state.timelineRevision = revision;
    } else if (
        // ③ 兼容分支：旧后端不带版本号时，退回「最近一次编辑请求」的单槽比对。
        opts?.requestId != null &&
        state._latestEditRequestId != null &&
        state._latestEditRequestId !== opts.requestId
    ) {
        emitEditTelemetry("debug", "snapshot.dropped", {
            revision: -1,
            currentRevision: state.timelineRevision,
            reason: "stale-request-id",
        });
        return;
    }

    // 补丁没有 `tracks` = 这次载荷与轨道无关：保留现有轨道（旧实现会 `undefined.map`）。
    if (patch.tracks !== undefined) {
        applyTimelineTracksOnly(
            state,
            patch.tracks,
            opts?.preserveSelection ? undefined : patch.selectedTrackId,
        );
    } else if (patch.selectedTrackId !== undefined && !opts?.preserveSelection) {
        state.selectedTrackId = patch.selectedTrackId;
    }

    // 静音检测预览覆盖层锚定在旧时间线上，任何全量快照应用即失效。
    // 请求 id 必须随之作废：否则在途分析的 fulfilled 只比对 id（ id 未变），
    // 会把按**旧剪辑布局**算出的静音段重新画回时间线（甚至画到切除后的新剪辑上）
    // —— 与 `setSilencePreview` 手动清空时的口径一致。
    state.silencePreviewSegments = null;
    state._silencePreviewRequestId = null;

    // 旧 clips 的 id 索引：playback_rate 缺失时的回退查询需要 O(1) 命中，
    // 否则 per-clip find 会让千级 clip 工程的全量快照应用退化为 O(n²)。
    const oldClipsById = new Map(state.clips.map((c) => [c.id, c]));

    // 补丁没有 `clips` = 这次载荷与片段无关：保留现有片段，连 `clipPitchRanges`
    // 都不动（旧实现在这里整份铺，缺字段时会把音高范围清空）。
    const parseClipPayload = (clip: TimelineClip) => {
        // 【active take 只查一次】下面对 active take 的六个字段读取共享同一次
        // `takes.find`：此前每处都内联同一条表达式，其中两条还挂在逐 span 的
        // `.map()` 里 —— 每个快照应用（每次编辑 / 撤销 / 保存回包 / 导入）都是
        // O(clips × (6·takes + 2·spans·takes)) 次闭包调用，千级 clip 工程
        // （片段带数百 span）每次应用要空转上百万次 find。与下方
        // clipFormantStatus 剪枝的 O(n²)→O(n) 是同一类问题。
        const activeTake = clip.takes?.find(
            (take) => take.id === (clip.active_take_id ?? clip.takes?.[0]?.id),
        );
        const parsed = {
            id: clip.id,
            origin: clip.origin,
            trackId: clip.track_id,
            name: clip.name,
            startSec: Number(clip.start_sec ?? 0),
            lengthSec: Math.max(0.0, Number(clip.length_sec ?? 1)),
            color: normalizeClipColor(clip.color),
            sourcePath: clip.source_path,
            sourcePathRelative: clip.source_path_relative,
            durationSec: Number(clip.duration_sec ?? 0) || undefined,
            durationFrames: clip.duration_frames,
            sourceSampleRate: clip.source_sample_rate,
            // Take 级增益（active take 投影）。
            gain: clampTakeGain(Number(clip.gain ?? 1)),
            // Item 级增益（时间轴旋钮）。后端未提供时按 1.0 —— 注意 0 是合法静音值，
            // 不能用 `|| 1` 兜底。
            clip_gain: clampGain(Number(clip.clip_gain ?? 1)),
            muted: Boolean(clip.muted),
            // Allow negative sourceStartSec to represent leading silence (slip-edit past source start).
            sourceStartSec: Number(clip.source_start_sec ?? 0) || 0,
            sourceEndSec: (() => {
                const raw = Number(clip.source_end_sec);
                // 仅当字段**缺失/非法**时才回退默认值。
                // 注意两点：
                // 1. 不得 Math.max(0, …)：倒放 Clip 的消费窗口锚定 se，
                //    se<0（整窗在媒体下方的静音段）是合法状态 —— 钳零会把
                //    分割出的静音段凭空拉回媒体域；
                // 2. 不得把 se==0 当作"到媒体末尾"的旧哨兵改写为 duration：
                //    该哨兵语义已在后端 open_project 迁移中展开为真实时长，
                //    此处的二次改写会摧毁合法的 0/负值窗口。
                if (!Number.isFinite(raw)) {
                    return (
                        Number(clip.duration_sec ?? 0) || Math.max(0, Number(clip.length_sec ?? 1))
                    );
                }
                return raw;
            })(),
            playbackRate:
                clip.playback_rate != null
                    ? clamp(Number(clip.playback_rate), 0.1, 10)
                    : (oldClipsById.get(clip.id)?.playbackRate ?? 1),
            clipPlaybackRate: clamp(Number(clip.clip_playback_rate ?? 1) || 1, 0.1, 10),
            reversed: Boolean(clip.reversed),
            channelMode: normalizeChannelMode(clip.channel_mode),
            sourceChannels:
                Number.isFinite(Number(clip.source_channels)) && Number(clip.source_channels) > 0
                    ? Number(clip.source_channels)
                    : undefined,
            loopEnabled: Boolean(clip.loop_enabled),
            hostMedia: typeof clip.host_media === "string" ? clip.host_media : undefined,
            hostMediaReason:
                typeof clip.host_media_reason === "string" ? clip.host_media_reason : undefined,
            // SnapOffset（吸附偏移）：旧工程缺失时自动补齐为 0。
            snapOffsetSec: Math.max(0, Number(clip.snap_offset_sec ?? 0) || 0),
            fadeInSec: Math.max(0, Number(clip.fade_in_sec ?? 0)),
            hostFades: clip.host_fades,
            fadeOutSec: Math.max(0, Number(clip.fade_out_sec ?? 0)),
            // 后端未提供形状字段时（极旧开发版载荷），与新建默认一致取快起。
            fadeInShape: Number.isFinite(Number(clip.fade_in_shape))
                ? Number(clip.fade_in_shape)
                : 1,
            fadeOutShape: Number.isFinite(Number(clip.fade_out_shape))
                ? Number(clip.fade_out_shape)
                : 1,
            fadeInDir: Math.min(1, Math.max(-1, Number(clip.fade_in_dir ?? 0) || 0)),
            fadeOutDir: Math.min(1, Math.max(-1, Number(clip.fade_out_dir ?? 0) || 0)),
            // S 轴没有 kernel 字段（REAPER ≥7.81 独有），从宿主读数装饰里取；
            // legacy 宿主与独立 App 没有这根轴 ⇒ 0。
            fadeInS:
                clip.host_fades?.curve_mode === "continuous"
                    ? Math.min(1, Math.max(-1, Number(clip.host_fades.in_s ?? 0) || 0))
                    : 0,
            fadeOutS:
                clip.host_fades?.curve_mode === "continuous"
                    ? Math.min(1, Math.max(-1, Number(clip.host_fades.out_s ?? 0) || 0))
                    : 0,
            autoFadeInSec: Math.max(0, Number(clip.auto_fade_in_sec ?? 0) || 0),
            autoFadeOutSec: Math.max(0, Number(clip.auto_fade_out_sec ?? 0) || 0),
            formantMorph: clip.formant_morph
                ? {
                      enabled: Boolean(clip.formant_morph.enabled),
                      targetF1Hz: Number(clip.formant_morph.target_f1_hz ?? 800),
                      targetF2Hz: Number(clip.formant_morph.target_f2_hz ?? 1400),
                      strength: Number(clip.formant_morph.strength ?? 0.5),
                  }
                : undefined,
            midiNoteCount: clip.midi_note_count,
            midiNoteData: clip.midi_note_data?.map(
                (n: {
                    start_sec: number;
                    end_sec: number;
                    note: number;
                    velocity: number;
                    channel?: number;
                }) => ({
                    startSec: n.start_sec,
                    endSec: n.end_sec,
                    note: n.note,
                    velocity: n.velocity,
                    channel: n.channel ?? 0,
                }),
            ),
            midiFillGaps: clip.midi_fill_gaps ?? false,
            midiTakeNoteData: (() => {
                const raw = clip.midi_take_note_data;
                const previousClip = oldClipsById.get(clip.id);
                /*
                 * 【内容哈希没变 ⇒ 直接复用上一份音符数组】
                 *
                 * 每份快照都会把 midi_take_note_data 逐音符映射成新对象（下面是
                 * raw.map）。一条 115 s 的 MIDI Take 有几千枚音符，而**快照的频率
                 * 由手势决定**：Slip / 拉伸 / 交叉淡化每一帧都会推一次时间线，
                 * 快照一旦落地就是几千个对象的分配 + 一次全量几何重建。
                 *
                 * 更贵的是**引用身份**：pitchCurve.getCachedMidiCurve 用
                 * WeakMap<notes 数组, ...> 做缓存键、clipFacts 与
                 * buildMidiClipPreview 也都按音符数组的引用判等价。每次映射出新
                 * 数组 ⇒ 这些缓存**永远不命中**，于是每帧都要把整条片段的音符几何
                 * 重算一遍。复用同一个数组之后，只要窗口没变就真的是零成本。
                 *
                 * 判据只用**内容哈希**（后端在 take 内容变化时必然换它）加一条
                 * 长度校验，不比较任何时间线字段 —— 移动 / Slip / 变速都不改变音符
                 * 内容，因此都不该让缓存失效。
                 */
                if (
                    raw &&
                    previousClip?.midiTakeNoteData != null &&
                    clip.midi_take_content_hash != null &&
                    previousClip.midiTakeContentHash === clip.midi_take_content_hash &&
                    previousClip.midiTakeNoteData.length === raw.length
                ) {
                    return previousClip.midiTakeNoteData;
                }
                if (raw) {
                    return raw.map(
                        (n: {
                            start_sec: number;
                            end_sec: number;
                            note: number;
                            velocity: number;
                            channel?: number;
                            muted?: boolean;
                            release_velocity?: number;
                        }) => ({
                            startSec: n.start_sec,
                            endSec: n.end_sec,
                            note: n.note,
                            velocity: n.velocity,
                            channel: n.channel ?? 0,
                            muted: n.muted ?? false,
                            releaseVelocity: n.release_velocity ?? 0,
                        }),
                    );
                }
                const previous = oldClipsById.get(clip.id);
                if (
                    clip.midi_take_content_hash != null &&
                    previous?.midiTakeContentHash != null &&
                    clip.midi_take_content_hash !== previous.midiTakeContentHash
                ) {
                    // hash 变了：旧音符属于上一版内容，绝不能借 lite 载荷继续画。
                    return undefined;
                }
                return previous?.midiTakeNoteData;
            })(),
            midiTakeNoteCount: clip.midi_take_note_count,
            midiTakeLengthSec: clip.midi_take_length_sec,
            midiContentKind: clip.midi_content_kind,
            midiPitchSource: normalizePitchSourceState(clip.midi_pitch_source),
            midiPitchReference: normalizeMidiPitchReference(clip.midi_pitch_reference),
            midiTakeContentHash: clip.midi_take_content_hash,
            midiSourcePath: clip.midi_source_path,
            midiPreviewEnabled: clip.midi_preview_enabled,
            midiPreviewGainDb: clip.midi_monitor_gain_db,
            syllableSpansSec: activeTake?.syllable_spans_sec?.map(([startSec, endSec], index) => ({
                startSec,
                endSec,
                note: activeTake?.syllable_notes?.[index] ?? null,
                eventId:
                    activeTake?.syllable_event_ids?.[index] ??
                    `${startSec.toFixed(9)}:${endSec.toFixed(9)}`,
            })),
            syllableNotes: activeTake?.syllable_notes,
            syllableEventIds: activeTake?.syllable_event_ids,
            syllableAnalysisWindowSec: (activeTake?.syllable_analysis_window_sec ?? null) as
                [number, number] | undefined,
            gameBlockBaseline: (() => {
                const source = activeTake?.game_block_baseline;
                return source
                    ? {
                          revision: source.revision,
                          algorithm: source.algorithm,
                          algorithmVersion: source.algorithm_version,
                          sourceSpansSec: source.source_spans_sec?.map((span) => ({
                              startSec: span.start_sec,
                              endSec: span.end_sec,
                              note: span.midi_note ?? null,
                              eventId: span.event_id,
                          })),
                          analyzedWindowSec: source.analyzed_window_sec,
                      }
                    : undefined;
            })(),
            groupId: clip.group_id ?? undefined,
        };

        const takes = parseClipTakes(clip, parsed, oldClipsById.get(clip.id));
        return {
            ...parsed,
            takes,
            activeTakeId:
                clip.active_take_id && takes.some((take) => take.id === clip.active_take_id)
                    ? clip.active_take_id
                    : (takes[0]?.id ?? `${clip.id}_take_1`),
        };
    };

    if (patch.clips !== undefined) {
        const parsed = patch.clips.map(parseClipPayload);
        const scope = patch.scopeClipIds;
        if (scope === undefined) {
            state.clips = parsed;
        } else {
            /*
             * **作用域载荷 = 按 id 合并**。
             *
             * 【为什么不能整份替换】作用域载荷只描述「这次被改的那几条」，整份替换
             * 会把工程里其余片段全部删掉 —— 而且它走的是最高频的路径（每次批量编辑
             * 都回作用域载荷），所以这个错误会在第一次使用时就把工程清空。
             *
             * 【为什么未命中的条目必须保持引用】时间轴每帧都会比较 clip 对象：换成
             * 新对象会让那一条的预览与折线全部重算，等于把「只改两条」重新放大成
             * 「整条时间线重建」。
             */
            const byId = new Map(parsed.map((clip) => [clip.id, clip] as const));
            const consumed = new Set<string>();
            const merged = state.clips.map((clip) => {
                const next = byId.get(clip.id);
                if (next === undefined) return clip;
                consumed.add(clip.id);
                return next;
            });
            for (const clip of parsed) {
                if (!consumed.has(clip.id)) merged.push(clip);
            }
            state.clips = merged;
        }
    }
    // 剪枝孤儿条目：先建一次 Set（O(clips)），逐条 O(1) 查询 —— `.some()` 内层
    // 线性扫描是 O(entries × clips)，本函数在每个编辑 / 撤销 / 保存回包上都会跑，
    // 千级 clip 下那是每次数百万次比较。
    const availableClipIds = new Set(state.clips.map((clip) => clip.id));
    /*
     * 片段集合变了 ⇒ 顺手回收 MIDI 预览的两份缓存（事实层 + 几何层）。
     * 片段被删掉之后没人会再读它的事实；不回收的话一个长会话会留下几百条死条目。
     * 放在这里而不是"每次渲染时顺手清"：这是唯一一个"集合真的变了"的事件。
     */
    pruneMidiClipCaches(availableClipIds);
    state.clipFormantStatus = Object.fromEntries(
        Object.entries(state.clipFormantStatus).filter(([clipId]) => availableClipIds.has(clipId)),
    ) as Record<string, "ready" | "rebuilding" | "failed">;
    state.clipFormantAnalysis = Object.fromEntries(
        Object.entries(state.clipFormantAnalysis).filter(([clipId]) =>
            availableClipIds.has(clipId),
        ),
    );
    if (
        state.clipFormantToolWindow.clipId &&
        !availableClipIds.has(state.clipFormantToolWindow.clipId)
    ) {
        state.clipFormantToolWindow.open = false;
        state.clipFormantToolWindow.clipId = null;
    }

    if (patch.selectedClipId !== undefined && !opts?.preserveSelection) {
        state.selectedClipId = patch.selectedClipId;
    }
    // 与 Tempo Map 变化点一致的 BPM 范围（10-960）。
    if (patch.bpm !== undefined) state.bpm = clamp(patch.bpm, 10, 960);
    // 播放头归传输层（轮询 / seek / stop_audio / 显式跳转）所有。编辑命令
    // 返回的全量快照携带的 playhead_sec 是编辑未触及的旧值（播放期间停留
    // 在本次播放的起始位置），无条件采纳会让光标跳回起点——尤其在播放中
    // 编辑、或引擎等待重渲染短暂报告未播放时。只有显式 opt-in 的
    // 工程生命周期载入流程才采纳。需要移动光标的操作（如粘贴跳转
    // pasteEndSec）在本函数之后显式设置，不受影响。
    if (opts?.adoptPlayhead) {
        state.playheadSec = Math.max(0, Number(patch.playheadSec ?? 0));
    }
    if (patch.projectSec !== undefined) {
        state.projectSec = Math.max(4, patch.projectSec);
    }
    if (patch.disabledGroupIds !== undefined) {
        state.disabledGroupIds = [...patch.disabledGroupIds];
    }

    const project = patch.project as
        | {
              name?: string;
              path?: string | null;
              dirty?: boolean;
              recent?: string[];
              notes_markdown?: string;
              base_scale?: string;
              use_custom_scale?: boolean;
              custom_scale?: {
                  id?: string;
                  name?: string;
                  notes?: number[];
              } | null;
              beats_per_bar?: number;
              time_signature_denominator?: number;
              grid_size?: string;
              stretch_algorithm_override?: StretchAlgorithmOption | null;
              hifigan_mel_stretch_override?: boolean | null;
              save_undo_history?: boolean;
          }
        | undefined;
    if (project) {
        const nextBaseScaleRaw = String(project.base_scale ?? state.project.baseScale);
        const nextBaseScale = (SCALE_KEYS as readonly string[]).includes(nextBaseScaleRaw)
            ? (nextBaseScaleRaw as typeof state.project.baseScale)
            : "C";
        const nextBeatsPerBar = clamp(
            Number(project.beats_per_bar ?? state.project.beatsPerBar),
            1,
            32,
        );
        const nextTimeSignatureDenominator = (TEMPO_DENOMINATORS as readonly number[]).includes(
            Number(project.time_signature_denominator),
        )
            ? Number(project.time_signature_denominator)
            : clampDenominator(state.project.timeSignatureDenominator);
        const nextGridSizeRaw = String(project.grid_size ?? state.project.gridSize);
        const nextGridSize = VALID_GRID_SIZES.has(nextGridSizeRaw as GridSize)
            ? (nextGridSizeRaw as GridSize)
            : "1/4";

        state.project = {
            name: String(project.name ?? state.project.name ?? "Untitled"),
            path: project.path === undefined ? state.project.path : (project.path ?? null),
            dirty: Boolean(project.dirty),
            recent: Array.isArray(project.recent) ? project.recent : state.project.recent,
            // 记事本：只有**该步本身是记事本编辑**时后端才会带回文本。
            //
            // 早期实现在每次撤销/重做都用 `project.notes_markdown` 覆盖前端值，
            // 而后端只在保存时才看到记事本 —— 于是"记事本有内容时为任意操作
            // 撤销都会清空它"。现在后端在 `HistoryRecord` 上记录了每步的记事
            // 本（`None` = 与记事本无关的一步），撤销/重做据此**只在确实跨过
            // 记事本编辑时才改**。
            //
            // 不跨记事本编辑时保留前端现场值：那正是用户正在编辑的内容。
            notesMarkdown:
                // 撤销/重做时后端在载荷顶层带回**目标那一步**的记事本内容
                // （后端把它记在 HistoryRecord 上）。没有带回就绝不覆盖前端
                // 现场值 —— 早期实现一律用 `project.notes_markdown` 覆盖，
                // 而后端只在保存时看到记事本，于是"记事本有内容时为任意操作
                // 撤销都会清空它"。
                patch.notesMarkdown !== undefined
                    ? patch.notesMarkdown
                    : opts?.preserveProjectNotes === false
                      ? String(project.notes_markdown ?? "")
                      : state.project.notesMarkdown,
            baseScale: nextBaseScale,
            useCustomScale: Boolean(project.use_custom_scale),
            customScale: project.custom_scale
                ? sanitizeCustomScalePreset(project.custom_scale)
                : null,
            beatsPerBar: nextBeatsPerBar,
            timeSignatureDenominator: nextTimeSignatureDenominator,
            gridSize: nextGridSize,
            stretchAlgorithmOverride:
                project.stretch_algorithm_override === undefined
                    ? state.project.stretchAlgorithmOverride
                    : (project.stretch_algorithm_override ?? null),
            hifiganMelStretchOverride:
                project.hifigan_mel_stretch_override === undefined
                    ? state.project.hifiganMelStretchOverride
                    : (project.hifigan_mel_stretch_override ?? null),
            saveUndoHistory:
                project.save_undo_history === undefined
                    ? state.project.saveUndoHistory
                    : Boolean(project.save_undo_history),
        };
        state.beats = nextBeatsPerBar;
        state.grid = nextGridSize;
    }

    // Tempo Map（后端载荷始终带 tempo_map 字段；旧后端无此字段时保持现值）。
    // 在工程元数据之后解析：初始点缺失时用工程音阶物化（初始点即工程基准记录）。
    const rawTempoMap = patch.tempoMap;
    if (rawTempoMap !== undefined) {
        const projectScale: ScaleLike | null =
            state.project.useCustomScale && state.project.customScale
                ? state.project.customScale.notes
                : state.project.baseScale;
        state.tempoMap = fromBackendTempoMap(rawTempoMap, state.bpm, state.beats || 4, {
            projectScale: projectScale ?? undefined,
            projectScaleName: state.project.useCustomScale
                ? (state.project.customScale?.name ?? undefined)
                : undefined,
            projectDenominator: state.project.timeSignatureDenominator,
        });
        if (state.tempoMap) {
            // 0 位置点与工程基准 BPM/拍号保持一致（后端同步保证）。
            const first = state.tempoMap.points[0];
            state.bpm = clamp(first.bpm, 10, 960);
            const firstSig = first.timeSignature ?? { numerator: 4, denominator: 4 };
            state.beats = Math.min(32, Math.max(1, Math.round(firstSig.numerator)));
            state.project.timeSignatureDenominator = clampDenominator(firstSig.denominator);
        }
    }

    // availableClipIds 已在上方 formant 剪枝处构建（同一次剪枝共用），此处直接复用。
    // 清理已删除 clip 的音高曲线数据，避免 PianoRoll 残留已删除 clip 的 detectedPitchCurve
    for (const clipId of Object.keys(state.clipPitchCurves)) {
        if (!availableClipIds.has(clipId)) {
            delete state.clipPitchCurves[clipId];
        }
    }
    // 清理已删除 clip 的多选 ID，避免删除轨道组后残留无效的 clip 引用
    if (state.multiSelectedClipIds.length > 0) {
        state.multiSelectedClipIds = state.multiSelectedClipIds.filter((id) =>
            availableClipIds.has(id),
        );
    }

    if (patch.clips !== undefined) {
        const nextPitchRanges: Record<string, { min: number; max: number }> = {};
        for (const clip of patch.clips) {
            nextPitchRanges[clip.id] = clip.pitch_range ?? { min: -24, max: 24 };
        }
        // 作用域载荷只带被改的那几条：整份替换会把其余片段的音高范围清空。
        state.clipPitchRanges =
            patch.scopeClipIds !== undefined
                ? { ...state.clipPitchRanges, ...nextPitchRanges }
                : nextPitchRanges;
    }

    /*
     * 只有**参数模型**真的变化时才推进 paramsEpoch。
     *
     * 旧实现把"任何时间线刷新"都当成参数变化，于是播放头/选中项之外的一次
     * 无参数刷新也会让参数编辑器重取整窗（现场同一窗口每秒 6 次）。
     * 载荷不带 params_revision（旧后端 / 合成载荷）时保持旧行为：宁可多取一次，
     * 也不能让"改了却不显示"发生。
     */
    const paramsRevision = patch.paramsRevision;
    if (shouldAdvanceParamsEpoch(paramsRevision, state.lastParamsRevision)) {
        state.paramsEpoch = (Number(state.paramsEpoch) || 0) + 1;
        state.lastParamsRevision = paramsRevision ?? undefined;
    }
}

export function upsertImportedClip(
    state: SessionState,
    audioPath: string,
    meta?: {
        durationSec?: number;
        pitchRange?: { min: number; max: number };
    },
) {
    const existing = state.clips.find((clip) => clip.sourcePath === audioPath);
    if (existing) {
        state.selectedClipId = existing.id;
        if (meta?.pitchRange) {
            state.clipPitchRanges[existing.id] = meta.pitchRange;
        }
        return;
    }

    const targetTrackId = state.tracks[0]?.id ?? "track_imported";
    if (!state.tracks[0]) {
        state.tracks.push({
            id: targetTrackId,
            name: "Imported",
            muted: false,
            solo: false,
            volume: 1,

            composeEnabled: false,
            pitchAnalysisAlgo: "nsf_hifigan_onnx",
        });
    }

    const maxEndSec = state.clips.reduce(
        (maxSec, clip) => Math.max(maxSec, clip.startSec + clip.lengthSec),
        0,
    );
    const startSec = Math.max(0, Math.ceil(maxEndSec));
    const newClipId = importedClipId(audioPath);
    const lengthSec = Math.max(1, meta?.durationSec ?? 4);
    state.clips.push({
        id: newClipId,
        trackId: targetTrackId,
        name: basenameFromPath(audioPath),
        startSec,
        lengthSec,
        color: "emerald",
        sourcePath: audioPath,
        durationSec: meta?.durationSec,
        gain: 1,
        muted: false,
        sourceStartSec: 0,
        sourceEndSec: meta?.durationSec ?? lengthSec,
        playbackRate: 1,
        reversed: false,
        // 乐观创建的导入 Clip：Loop 跟随"为新的音频块启用循环"设置
        //（默认开启；后端权威载荷返回后会覆盖该值）。
        loopEnabled: state.loopNewClipsEnabled !== false,
        channelMode: 0,
        sourceChannels: undefined,
        snapOffsetSec: 0,
        fadeInSec: 0,
        fadeOutSec: 0,
        // 新建默认曲线 = 快起（REAPER Fast Start；dir 锚点 0）。
        fadeInShape: 1,
        fadeOutShape: 1,
        fadeInDir: 0,
        fadeOutDir: 0,
    });
    state.selectedClipId = newClipId;
    // 新建片段的落点也是**意图**：宿主拥有光标时，插件不能把光标搬到这里。
    intentPlayheadSec(state, startSec);
    state.clipPitchRanges[newClipId] = meta?.pitchRange ?? {
        min: -24,
        max: 24,
    };
    // 导入后自动扩展工程边界
    const clipEnd = startSec + lengthSec;
    if (clipEnd > state.projectSec) {
        state.projectSec = Math.ceil(clipEnd);
    }
}
