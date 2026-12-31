import type {
    HistoryStateResult,
    TimelineResult,
    TrackSummaryResult,
    TempoMapPayload,
    SilenceDetectOptionsPayload,
    SilenceAnalyzeResult,
    RemoveSilenceResult,
} from "../../types/api";
import type { LinkedParamCurves } from "../../features/session/sessionTypes";
import type { GainPreviewTarget } from "../../features/session/gainAudition";

import { invoke } from "../invoke";
import type { ClipTemplate } from "../../features/session/sessionTypes";
import { normalizeParamBlockEditSet } from "../../components/layout/pianoRoll/paramBlockTypes";

export interface SourceFileChange {
    clip_id: string;
    clip_name: string;
    source_path: string;
    /** "deleted" | "modified" */
    change: string;
}

export interface CheckSourceFilesChangedResult {
    changed: SourceFileChange[];
}

/** `add_track_tree` 的返回：时间轴快照 + 新建轨道 id（按输入下标）。 */
export interface AddTrackTreeResult {
    /** 后端 `TimelineStatePayload`（`ok` / `tracks` / `clips` …）。 */
    timeline?: TimelineResult;
    createdTrackIds?: string[];
}

export interface SourceFileMatchCandidate {
    path: string;
    exact_hash: boolean;
}

export interface SearchSourceFileMatchesResult {
    matches: Record<string, SourceFileMatchCandidate[]>;
}

/**
 * 假立体声扫描的逐 Take 明细（后端 `FakeStereoScanEntry`）。
 *
 * ★ 字段名必须与后端序列化**逐字一致**（`rename_all = "snake_case"`）。写成
 * camelCase 时读到的是 `undefined`，再被 `?? 0` 兜底 —— 界面于是把"原因未知"
 * 显示成一句具体但**虚假**的解释。这类错误没有编译期信号，后端有
 * `models::tests::fake_stereo_scan_payload_wire_keys_are_pinned` 钉住键名。
 */
export interface FakeStereoScanEntry {
    clip_id: string;
    take_id: string;
    name: string;
    /**
     * 判定原因：`mono` / `fakeStereo` / `trueStereo` / `pending` /
     * `policyOff` / `forcedMono` / `noSource`（后端 `ChannelScanOutcome::as_str`）。
     */
    verdict: string;
    /** 本次实际写入的声道模式（缺省 = 未改动）。 */
    applied_mode?: number;
    /**
     * 判定为真立体声时的诊断证据：超差样本占比（0..1）。
     *
     * `0.0001` 表示万分之一的样本超差（很可能只是编解码残留，放宽容差就能
     * 折叠）；`0.4` 表示四成样本超差（确实是立体声）。
     */
    violating_ratio?: number;
    /** 判定为真立体声时观测到的最大绝对差（满幅为 1）。 */
    max_abs_diff?: number;
}

/**
 * 扫描候选的筛选去向（后端 `FakeStereoScanEligibility`）。
 *
 * `scanned === 0` 时用它解释**为什么**一个候选都没有：选区与工程对不上、选中的
 * 音频块确实没有音频源、还是全都被用户显式设置过声道模式。没有这份统计，三种
 * 情况在界面上长得一模一样，用户只能看到"这个功能什么都不做"。
 *
 * 字段名与后端 `snake_case` 序列化逐字一致（见 `FakeStereoScanEntry` 的说明）。
 */
export interface FakeStereoScanEligibility {
    /** 命中筛选条件的 Clip 数。 */
    matched_clips: number;
    /** 这些 Clip 里被检查的 Take 总数。 */
    takes_seen: number;
    /** 因没有音频源而跳过。 */
    skipped_no_source: number;
    /** 因用户已显式设置过声道模式而跳过（只有自动扫描会跳过）。 */
    skipped_user_seal: number;
    /** 带着用户设置、但被这次显式命令纳入判定的 Take 数。 */
    overrode_user_seal: number;
}

/** 假立体声扫描结果（后端 `FakeStereoScanPayload`）。 */
export interface FakeStereoScanResult {
    ok: boolean;
    /** 被检查的 Take 数。 */
    scanned: number;
    /** 被折叠（dryRun 时为"将会被折叠"）的 Take 数。 */
    converted: number;
    /**
     * 本次**没能得出结论**的 Take 数（源缺失 / 不可解码 / 覆盖不完整）。
     *
     * 与"单声道、无事可做"不同：这些 Take 记着"待重试"，下次打开工程会自动
     * 再判一次。
     */
    pending: number;
    entries: FakeStereoScanEntry[];
    /** 待重试的源文件路径（去重）。 */
    pending_files?: string[];
    /** 候选筛选的去向统计。 */
    eligibility: FakeStereoScanEligibility;
}

/**
 * Clip 源共振峰分析结果（analyze_clip_formants）。
 * 与后端 commands/formant.rs 的 ClipFormantAnalysisPayload 一一对应。
 */
export interface ClipFormantAnalysisResult {
    ok: boolean;
    /** 统计源 F1（检出帧中位数，Hz；无检出为 0） */
    sourceF1Hz: number;
    /** 统计源 F2（Hz；无检出为 0） */
    sourceF2Hz: number;
    /** 稀疏轨迹 [t_norm, f1_hz, f2_hz]，按时间升序，≤64 点 */
    track: Array<[number, number, number]>;
    /** 检出候选的分析帧占比 [0,1] */
    voicedRatio: number;
    /** 诊断消息："source_too_short" / "no_voiced_frames" */
    message: string | null;
}

export interface ParamBlockViewReply {
    ok: boolean;
    editRevision: number;
    layoutKey: string;
    framePeriodMs: number;
    blocks: import("../../components/layout/pianoRoll/paramBlockTypes").ProjectedParamBlock[];
    orphanCount: number;
    analysisPending: boolean;
    curveRevision: number;
    edits: import("../../components/layout/pianoRoll/paramBlockTypes").ParamBlockEditSet;
}

export interface ClipSyllableAnalysisResult {
    ok: boolean;
    clipId: string;
    takeId: string;
    /** 只有失败（取消 / 身份过期 / 模型不可用）才有：空分析是成功，不是错误。 */
    error?: string;
    /** 源域 [start, end]；空数组 = 尚无结果 / 回退整段。 */
    sourceSpansSec: Array<{ startSec: number; endSec: number }>;
    /** Parallel array of source notes; one entry per span. */
    sourceNotes: Array<number | null>;
    /** Stable full-source event ids; one entry per span. */
    sourceEventIds?: string[];
    /** Source-domain window covered by this analysis. */
    analyzedWindowSec: [number, number];
    algorithm: string;
    algorithmVersion: number;
    analyzed: boolean;
    rootTrackId?: string;
    blockLayout?: import("../../components/layout/pianoRoll/paramBlockTypes").ParamBlockView;
}

export const timelineApi = {
    // Undo/Redo (backend-authoritative)
    // 【一条命令，两个方向】后端不再按命令名区分"撤到哪"，只按 `delta` 走一格。
    // 这一下该由插件撤还是宿主撤，是后端按"这一步是谁的"决定的（见
    // `EditorClient` 的分流），前端无权也不该猜。
    undoTimeline: () => invoke<TimelineResult>("history_step", -1),
    redoTimeline: () => invoke<TimelineResult>("history_step", 1),

    // Undo grouping: all commands between begin/end share a single undo entry
    beginUndoGroup: (label?: string) =>
        label === undefined
            ? invoke<TimelineResult>("begin_undo_group")
            : invoke<TimelineResult>("begin_undo_group", label),
    endUndoGroup: () => invoke<{ ok: boolean }>("end_undo_group"),

    /** 跳到「操作记录」中的某个状态（双击条目）。 */
    setHistoryPosition: (position: number) => invoke<TimelineResult>("history_seek", position),

    /** 撤销/重做可用性 + 操作记录：挂载时同步一次，此后由 history_state 事件驱动。 */
    getHistoryState: () => invoke<HistoryStateResult>("get_history_state"),

    getTimelineState: () => invoke<TimelineResult>("get_timeline_state"),

    /** Capture：只重置本地编排层（字段编辑/墓碑/额外片段），保留本地 MIDI 与轨道。 */
    resetCaptureArrangement: () => invoke<TimelineResult>("reset_capture_arrangement"),

    // Gain audition (transient; never writes timeline/undo)
    setGainPreview: (payload: {
        gestureId: string;
        seq: number;
        targets: readonly GainPreviewTarget[];
    }) => invoke<void>("set_gain_preview", payload),

    clearGainPreview: (payload: { gestureId: string }) =>
        invoke<void>("clear_gain_preview", payload),

    // Transport
    setTransport: (payload: { playheadSec?: number; bpm?: number }) =>
        invoke<{ ok: boolean; playhead_sec?: number; bpm?: number }>(
            "set_transport",
            payload.playheadSec,
            payload.bpm,
        ),

    setProjectLength: (projectSec: number) =>
        invoke<TimelineResult>("set_project_length", projectSec),

    // Tempo Map
    setTimelineTempoMap: (tempoMap: TempoMapPayload | null) =>
        invoke<TimelineResult>("set_timeline_tempo_map", tempoMap),

    // Import
    importAudioItem: (
        audioPath: string,
        trackId?: string | null,
        startSec?: number,
        mediaAudioStreamIndex?: number,
    ) =>
        invoke<TimelineResult>(
            "import_audio_item",
            audioPath,
            trackId,
            startSec,
            mediaAudioStreamIndex,
        ),

    importAudioBytes: (
        fileName: string,
        base64Data: string,
        trackId?: string | null,
        startSec?: number,
    ) => invoke<TimelineResult>("import_audio_bytes", fileName, base64Data, trackId, startSec),

    // Tracks
    addTrack: (name?: string) => invoke<TimelineResult>("add_track", name),

    /**
     * 新建一条**宿主**轨道（插件专属）。
     *
     * 独立 App 没有这个概念（它只有 `add_track`，建的是自己的轨道），所以这条只在
     * 插件模式下调用；调用前先判 `canCreateHostTracks()`。
     *
     * 新建的轨道**没有音频**：要让这个 HiFiShifter 实例有内容，需要再往它导入音频。
     */
    createHostTrack: () => invoke<TimelineResult>("create_host_track"),

    addTrackNested: (payload: { name?: string; parentTrackId?: string | null; index?: number }) =>
        invoke<TimelineResult>(
            "add_track",
            payload.name,
            payload.parentTrackId ?? null,
            payload.index,
        ),

    /**
     * 批量建出一整棵轨道子树（目录导入的"为每个文件夹创建轨道组"）。
     *
     * 【为什么需要它】`add_track` 每次都跑 `normalize_track_vec`（重排整个 Vec、
     * 重写全部 order），而它的孤儿修复要求父轨道先存在 —— 前端只能串行 await N 次，
     * 每次拿回一份全量时间轴快照。建 48 条轨道因此是 48 次全量快照往返。批量命令在
     * 整棵树建完后只归一化一次，往返降到 1 次。
     *
     * @param nodes `parentIndex` 是**本次调用内**的下标；父必须排在子之前（DFS 先序）。
     * @returns 时间轴快照 + 新建轨道 id（按输入下标）—— 调用方据此把媒体文件导到
     *   对应的子轨道上。
     */
    addTrackTree: (payload: {
        nodes: { name: string; parentIndex: number | null }[];
        insertIndex?: number | null;
    }) => invoke<AddTrackTreeResult>("add_track_tree", payload.nodes, payload.insertIndex ?? null),

    removeTrack: (trackId: string) => invoke<TimelineResult>("remove_track", trackId),

    duplicateTrack: (
        trackId: string,
        placement?: { parentTrackId?: string | null; targetIndex?: number },
    ) =>
        invoke<TimelineResult>(
            "duplicate_track",
            trackId,
            placement?.parentTrackId ?? null,
            placement?.targetIndex,
        ),

    moveTrack: (payload: { trackId: string; targetIndex: number; parentTrackId?: string | null }) =>
        invoke<TimelineResult>(
            "move_track",
            payload.trackId,
            payload.targetIndex,
            payload.parentTrackId ?? null,
        ),

    setTrackState: (payload: {
        trackId: string;
        muted?: boolean;
        solo?: boolean;
        volume?: number;
        composeEnabled?: boolean;
        pitchAnalysisAlgo?: string;
        color?: string;
        name?: string;
        /** 手势结束时随权威提交一起清掉同名试听帧。 */
        previewGestureId?: string;
    }) =>
        invoke<TimelineResult>(
            "set_track_state",
            payload.trackId,
            payload.muted,
            payload.solo,
            payload.volume,
            payload.composeEnabled,
            payload.pitchAnalysisAlgo,
            payload.color,
            payload.name,
            payload.previewGestureId,
        ),

    selectTrack: (trackId: string) => invoke<TimelineResult>("select_track", trackId),

    getTrackSummary: (trackId?: string) => invoke<TrackSummaryResult>("get_track_summary", trackId),

    // Clips
    addClip: (payload: {
        trackId?: string;
        name?: string;
        startSec?: number;
        lengthSec?: number;
        sourcePath?: string;
    }) =>
        invoke<TimelineResult>(
            "add_clip",
            payload.trackId,
            payload.name,
            payload.startSec,
            payload.lengthSec,
            payload.sourcePath,
        ),

    createClipsBulk: (payload: { templates: ClipTemplate[]; selectCreatedClips?: boolean }) =>
        invoke<TimelineResult>("create_clips_bulk", payload),

    removeClip: (clipId: string) => invoke<TimelineResult>("remove_clip", clipId),

    removeClips: (clipIds: string[]) => invoke<TimelineResult>("remove_clips", clipIds),

    // 【为什么没有 moveLinkedParams】「锁定参数线」是**持续有效的偏好**，由后端在
    // 真正决定曲线位置的地方现读设置（独立 App 是 `move_clips` 的命令边界，插件是
    // `ParameterAtlas` 的投影）。随命令捎带一份快照，必然得到两个来源 —— 而这一维
    // 曾经因为「放在批次层、后端按每条 move 去读」而**永远**读不到。
    moveClip: (payload: { clipId: string; startSec: number; trackId?: string }) =>
        invoke<TimelineResult>("move_clip", payload.clipId, payload.startSec, payload.trackId),

    moveClips: (payload: {
        moves: Array<{
            clipId: string;
            startSec: number;
            trackId?: string;
            /**
             * 自动交叉淡化目标值（与几何**同一次命令**落盘）。
             * 见 autoCrossfade.ts 的 computeAutoCrossfadePatch：一次手势一条命令。
             */
            autoFadeInSec?: number;
            autoFadeOutSec?: number;
        }>;
    }) => invoke<TimelineResult>("move_clips", payload.moves),

    getClipLinkedParams: (clipId: string) =>
        invoke<{ ok: boolean; linkedParams?: LinkedParamCurves }>("get_clip_linked_params", clipId),

    applyClipLinkedParams: (payload: { clipId: string; linkedParams: LinkedParamCurves }) =>
        invoke<TimelineResult>("apply_clip_linked_params", payload.clipId, payload.linkedParams),

    setClipState: (payload: {
        clipId: string;
        name?: string;
        startSec?: number;
        lengthSec?: number;
        /** Take 级增益（take 属性面板；REAPER 的 take `D_VOL`）。 */
        takeGain?: number;
        muted?: boolean;
        sourceStartSec?: number;
        sourceEndSec?: number;
        playbackRate?: number;
        clipPlaybackRate?: number;
        reversed?: boolean;
        loopEnabled?: boolean;
        snapOffsetSec?: number;
        fadeInSec?: number;
        fadeOutSec?: number;
        fadeInShape?: number;
        fadeOutShape?: number;
        fadeInDir?: number;
        fadeOutDir?: number;
        autoFadeInSec?: number;
        autoFadeOutSec?: number;
        color?: string;
        formantMorph?: {
            enabled: boolean;
            targetF1Hz: number;
            targetF2Hz: number;
            strength: number;
        };
        /** 是否创建 undo checkpoint，默认为 true */
        checkpoint?: boolean;
        /** 淡入 S 轴（REAPER ≥7.81 `D_FADEINDIR2_NEW`）。旧宿主写入会被后端拒绝。 */
        fadeInS?: number;
        /** 淡出 S 轴（语义同 fadeInS）。 */
        fadeOutS?: number;
        /** Item 级增益（时间轴旋钮写的那一层；REAPER 的 `D_VOL`）。 */
        itemGain?: number;
    }) =>
        invoke<TimelineResult>(
            "set_clip_state",
            payload.clipId,
            payload.name,
            payload.startSec,
            payload.lengthSec,
            payload.takeGain,
            payload.muted,
            payload.sourceStartSec,
            payload.sourceEndSec,
            payload.playbackRate,
            payload.clipPlaybackRate,
            payload.reversed,
            payload.loopEnabled,
            payload.snapOffsetSec,
            payload.fadeInSec,
            payload.fadeOutSec,
            payload.fadeInShape,
            payload.fadeOutShape,
            payload.fadeInDir,
            payload.fadeOutDir,
            payload.autoFadeInSec,
            payload.autoFadeOutSec,
            payload.color,
            payload.formantMorph,
            payload.checkpoint,
            payload.fadeInS,
            payload.fadeOutS,
            payload.itemGain,
        ),

    /**
     * 分析 clip 源音频的共振峰（统计 F1/F2 + 稀疏轨迹）。
     * 用于共振峰工具窗口的"源点 → 目标点"可视化。
     */
    analyzeClipFormants: (clipId: string) =>
        invoke<ClipFormantAnalysisResult>("analyze_clip_formants", clipId),

    getClipSyllableSpans: (clipId: string) =>
        invoke<ClipSyllableAnalysisResult>("get_clip_syllable_spans", clipId),

    analyzeClipSyllables: (clipId: string) =>
        invoke<ClipSyllableAnalysisResult>("analyze_clip_syllables", clipId),

    /**
     * 一次 IPC 分析整批 Clip。返回顺序与输入一致；后端按源文件分组、合并
     * 推理窗口，因此 52 条共享同一份源的 Clip 只解码/推理一次。
     */
    analyzeClipSyllablesBatch: async (clipIds: readonly string[]) => {
        if (clipIds.length === 0) return [];
        const reply = await invoke<{ results: ClipSyllableAnalysisResult[] }>(
            "analyze_clip_syllables",
            [...clipIds],
        );
        return reply.results;
    },

    /** 让在飞的音节分析在下一次检查点停下（层关闭 / 切根时调用）。 */
    cancelClipSyllableAnalysis: () => invoke<{ ok: boolean }>("cancel_clip_syllable_analysis"),

    getParamBlockView: async (rootTrackId: string) => {
        const reply = await invoke<ParamBlockViewReply>("get_param_block_view", rootTrackId);
        return {
            view: {
                schemaVersion: 1 as const,
                rootTrackId,
                editRevision: reply.editRevision,
                layoutKey: reply.layoutKey,
                framePeriodMs: reply.framePeriodMs,
                blocks: reply.blocks ?? [],
                orphanCount: reply.orphanCount ?? 0,
                analysisPending: reply.analysisPending ?? false,
            },
            edits: normalizeParamBlockEditSet(reply.edits),
            curveRevision: reply.curveRevision ?? 0,
        };
    },

    setParamBlockEdits: async (input: {
        rootTrackId: string;
        expectedEditRevision: number;
        edits: readonly import("../../components/layout/pianoRoll/paramBlockTypes").UserParamBlock[];
        checkpoint?: boolean;
        curvePatches?: readonly { param: string; startFrame: number; values: readonly number[] }[];
        expectedCurveRevision?: number;
        expectedGeometryRevision?: number;
        expectedGeometrySignature?: string;
    }) => {
        const reply = await invoke<ParamBlockViewReply>("set_param_block_edits", input);
        return {
            view: {
                schemaVersion: 1 as const,
                rootTrackId: input.rootTrackId,
                editRevision: reply.editRevision,
                layoutKey: reply.layoutKey,
                framePeriodMs: reply.framePeriodMs,
                blocks: reply.blocks ?? [],
                orphanCount: reply.orphanCount ?? 0,
                analysisPending: reply.analysisPending ?? false,
            },
            edits: normalizeParamBlockEditSet(reply.edits),
            curveRevision: reply.curveRevision ?? 0,
        };
    },

    restoreGameParamBlocks: async (input: {
        rootTrackId: string;
        ranges: readonly { readonly startFrame: number; readonly frameCount: number }[];
        checkpoint?: boolean;
    }) => {
        const reply = await invoke<ParamBlockViewReply>("restore_game_param_blocks", input);
        return {
            view: {
                schemaVersion: 1 as const,
                rootTrackId: input.rootTrackId,
                editRevision: reply.editRevision,
                layoutKey: reply.layoutKey,
                framePeriodMs: reply.framePeriodMs,
                blocks: reply.blocks ?? [],
                orphanCount: reply.orphanCount ?? 0,
                analysisPending: reply.analysisPending ?? false,
            },
            edits: normalizeParamBlockEditSet(reply.edits),
            curveRevision: reply.curveRevision ?? 0,
        };
    },

    setClipsStateBulk: (payload: {
        updates: Array<{
            clipId: string;
            /** Take 级增益（take 面板）。 */
            takeGain?: number;
            /** Item 级增益（时间轴旋钮；REAPER 的 `D_VOL`）。 */
            itemGain?: number;
            muted?: boolean;
            startSec?: number;
            lengthSec?: number;
            sourceStartSec?: number;
            sourceEndSec?: number;
            snapOffsetSec?: number;
            clipPlaybackRate?: number;
            fadeInSec?: number;
            fadeOutSec?: number;
            fadeInShape?: number;
            fadeInDir?: number;
            fadeOutShape?: number;
            fadeOutDir?: number;
            /** S 轴（REAPER ≥7.81 独有；旧宿主写入会被后端拒绝）。 */
            fadeInS?: number;
            fadeOutS?: number;
            autoFadeInSec?: number;
            autoFadeOutSec?: number;
            /** 倒放开关（后端 ClipStatePatch 支持，必须与乐观更新字段一致）。 */
            reversed?: boolean;
            /** Loop（循环源）开关。 */
            loopEnabled?: boolean;
            /** 声道模式 0..=4（对齐 REAPER CHANMODE）。 */
            channelMode?: number;
        }>;
        checkpoint?: boolean;
        /** 手势结束时随权威提交一起清掉同名试听帧。 */
        previewGestureId?: string;
    }) =>
        invoke<TimelineResult>(
            "set_clips_state_bulk",
            payload.updates,
            payload.checkpoint,
            payload.previewGestureId,
        ),

    setClipActiveTake: (payload: { clipId: string; takeId: string; checkpoint?: boolean }) =>
        invoke<TimelineResult>(
            "set_clip_active_take",
            payload.clipId,
            payload.takeId,
            payload.checkpoint,
        ),

    cycleClipTakes: (payload: { clipIds: string[]; direction?: number; checkpoint?: boolean }) =>
        invoke<TimelineResult>(
            "cycle_clip_takes",
            payload.clipIds,
            payload.direction,
            payload.checkpoint,
        ),

    packClipsIntoTakes: (payload: { clipIds: string[]; checkpoint?: boolean }) =>
        invoke<TimelineResult>("pack_clips_into_takes", payload.clipIds, payload.checkpoint),

    explodeClipTakes: (payload: { clipId: string; checkpoint?: boolean }) =>
        invoke<TimelineResult>("explode_clip_takes", payload.clipId, payload.checkpoint),

    duplicateClipTake: (payload: { clipId: string; takeId: string; checkpoint?: boolean }) =>
        invoke<TimelineResult>(
            "duplicate_clip_take",
            payload.clipId,
            payload.takeId,
            payload.checkpoint,
        ),

    removeClipTake: (payload: { clipId: string; takeId: string; checkpoint?: boolean }) =>
        invoke<TimelineResult>(
            "remove_clip_take",
            payload.clipId,
            payload.takeId,
            payload.checkpoint,
        ),

    renameClipTake: (payload: {
        clipId: string;
        takeId: string;
        name: string;
        checkpoint?: boolean;
    }) =>
        invoke<TimelineResult>(
            "rename_clip_take",
            payload.clipId,
            payload.takeId,
            payload.name,
            payload.checkpoint,
        ),

    setClipTakeReversed: (payload: {
        clipId: string;
        takeId: string;
        reversed: boolean;
        checkpoint?: boolean;
    }) =>
        invoke<TimelineResult>(
            "set_clip_take_reversed",
            payload.clipId,
            payload.takeId,
            payload.reversed,
            payload.checkpoint,
        ),

    setClipTakeChannelMode: (payload: {
        clipId: string;
        takeId: string;
        /** 0..=4，对齐 REAPER CHANMODE（0 正常 / 1 交换 / 2 混合 / 3 仅左 / 4 仅右） */
        channelMode: number;
        checkpoint?: boolean;
    }) =>
        invoke<TimelineResult>(
            "set_clip_take_channel_mode",
            payload.clipId,
            payload.takeId,
            payload.channelMode,
            payload.checkpoint,
        ),

    /**
     * 扫描并（可选）把"假立体声"Take 折叠为单声道。
     *
     * `clipIds` 缺省 = 整个工程；`dryRun` 只报告不修改（供先看结果再确认）。
     */
    scanAndConvertFakeStereo: (payload?: { clipIds?: string[]; dryRun?: boolean }) =>
        invoke<FakeStereoScanResult>(
            "scan_and_convert_fake_stereo",
            payload?.clipIds,
            payload?.dryRun,
        ),

    addClipTakeFromMedia: (payload: {
        clipId: string;
        sourcePath: string;
        name?: string;
        checkpoint?: boolean;
    }) =>
        invoke<TimelineResult>(
            "add_clip_take_from_media",
            payload.clipId,
            payload.sourcePath,
            payload.name,
            payload.checkpoint,
        ),

    importMediaFilesAsTakes: (payload: {
        paths: string[];
        trackId?: string | null;
        startSec?: number;
    }) =>
        invoke<TimelineResult>(
            "import_media_files_as_takes",
            payload.paths,
            payload.trackId,
            payload.startSec,
        ),

    duplicateClipsBulk: (payload: {
        sourceClipIds: string[];
        deltaSec: number;
        trackMode: Record<string, unknown>;
        copyLinkedParams?: boolean;
        selectCreatedClips?: boolean;
        applyAutoCrossfade?: boolean;
        placeOnSelectedTrack?: boolean;
        renameCopies?: boolean;
    }) => invoke<TimelineResult>("duplicate_clips_bulk", payload),

    replaceClipSource: (payload: {
        clipIds: string[];
        newSourcePath: string;
        replaceSameSource?: boolean;
    }) =>
        invoke<TimelineResult>(
            "replace_clip_source",
            payload.clipIds,
            payload.newSourcePath,
            payload.replaceSameSource,
        ),

    splitClip: (clipId: string, splitSec: number) =>
        invoke<TimelineResult>("split_clip", clipId, splitSec),

    splitClipsAt: (clipIds: string[], splitSec: number) =>
        invoke<TimelineResult>("split_clips_at", clipIds, splitSec),

    closeTrackGaps: (trackId: string, fromSec: number) =>
        invoke<TimelineResult>("close_track_gaps", trackId, fromSec),

    analyzeClipSilence: (clipIds: string[], options: SilenceDetectOptionsPayload) =>
        invoke<SilenceAnalyzeResult>("analyze_clip_silence", clipIds, options),

    removeClipSilence: (clipIds: string[], options: SilenceDetectOptionsPayload) =>
        invoke<RemoveSilenceResult>("remove_clip_silence", clipIds, options),

    glueClips: (clipIds: string[]) => invoke<TimelineResult>("glue_clips", clipIds),

    groupClips: (clipIds: string[]) => invoke<TimelineResult>("group_clips", clipIds),

    ungroupClips: (clipIds: string[]) => invoke<TimelineResult>("ungroup_clips", clipIds),

    toggleGroupDisabled: (groupId: string) =>
        invoke<TimelineResult>("toggle_group_disabled", groupId),

    convertClipsToPitchReference: (clipIds: string[]) =>
        invoke<TimelineResult>("convert_clips_to_pitch_reference", clipIds),

    updatePitchReference: (clipIds: string[]) =>
        invoke<TimelineResult>("update_pitch_reference", clipIds),

    selectClip: (clipId: string | null) => invoke<TimelineResult>("select_clip", clipId),

    // Native cross-process timeline clipboard (backend system clipboard)
    copyTimelineClips: (clipIds: string[]) =>
        invoke<{ ok: boolean; error?: string; kind?: "clips" | "tracks" }>(
            "copy_timeline_clips",
            clipIds,
        ),

    copyTimelineTracks: (trackIds: string[]) =>
        invoke<{ ok: boolean; error?: string; kind?: "clips" | "tracks" }>(
            "copy_timeline_tracks",
            trackIds,
        ),

    pasteTimelineClipboard: (mode?: "selected" | "new_tracks") =>
        invoke<
            TimelineResult & {
                error?: string;
                sourceProject?: string;
                importedTrackCount?: number;
                importedClipCount?: number;
            }
        >("paste_timeline_clipboard", mode),

    hasTimelineClipboard: () =>
        invoke<{
            ok: boolean;
            available?: boolean;
            kind?: "clips" | "tracks" | "project" | "reaper";
            clipCount?: number;
            trackCount?: number;
            sourceProject?: string;
        }>("has_timeline_clipboard"),

    // 剪贴板载荷类型探测（粘贴内容路由依据）：后端缓存优先，未变化时
    // 不打开系统剪贴板。kind："clips" | "tracks" | "project" | "param" | null。
    clipboardKind: () => invoke<{ ok: boolean; kind: string | null }>("clipboard_kind"),

    hasReaperClipboard: () => invoke<{ ok: boolean; available?: boolean }>("has_reaper_clipboard"),

    /// 在指定文件夹及其子文件夹中搜索候选源文件。
    /// searchMode 为 "file_name"（精准文件名）或 "extension_hash"（文件扩展名 + 哈希）。
    searchSourceFileReplacements: (
        folderPath: string,
        clipIds: string[],
        searchMode: "file_name" | "extension_hash",
    ) =>
        invoke<SearchSourceFileMatchesResult>(
            "search_source_file_replacements",
            folderPath,
            clipIds,
            searchMode,
        ),

    /// 检查所有已导入的媒体源文件是否被外部修改或删除。
    /// 前端在窗口重新获得焦点时调用此方法。
    checkSourceFilesChanged: () =>
        invoke<CheckSourceFilesChangedResult>("check_source_files_changed"),
};
