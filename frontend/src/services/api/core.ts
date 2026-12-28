import type {
    BenchmarkResult,
    DmlAdapterList,
    GpuEnumerationResult,
    ModelConfigResult,
    OnnxDiagnosticResult,
    OnnxStatusResult,
    PitchMidiExportProgressPayload,
    PitchProgressPayload,
    SyllableAnalysisProgressPayload,
    PlaybackStateResult,
    ProcessAudioResult,
    RuntimeInfo,
    SynthesizeResult,
    VslibStatusResult,
} from "../../types/api";

import { invoke } from "../invoke";

export interface AdvancedSeparatedTarget {
    kind: "root" | "sub";
    trackId: string;
}

/**
 * REAPER Take 音高互转的可选项。
 *
 * 【`tolerant` 为什么必须显式给】单条片段（时间轴右键）走**严格**模式：映射不到宿主
 * take 就报错 —— 用户点的是那一条，静默跳过等于什么都没发生。批量作用域（当前轨道 /
 * 选区内 / 全部）走宽容模式：一条对不上不该让整批 500 条失败，跳过的由回执里的
 * `unresolved` 如实回报。
 */
export interface PitchBridgeOptions {
    tolerant?: boolean;
}

// ── 渲染缓存（持久化合成结果）───────────────────────────────────────────────

/** 清理作用域：全部 / 当前工程 / 超期 / 其它采样率。 */
export type RenderCacheClearScope = "all" | "currentProject" | "olderThan" | "otherSampleRates";

/** 渲染缓存统计（与后端 `render_cache::CacheStats` 对应）。 */
export interface RenderCacheStats {
    ok: boolean;
    enabled: boolean;
    /** 生效的缓存目录（自定义目录不可写时已回退系统目录）。 */
    dir: string;
    writable: boolean;
    totalBytes: number;
    entries: number;
    byKind: Array<{ kind: string; entries: number; bytes: number }>;
    /** 本次会话命中次数（内存 + 磁盘）。 */
    sessionHits: number;
    sessionMisses: number;
    sessionStored: number;
    sessionWriteErrors: number;
    /** 通过落盘准入、已投递写盘的条目数。 */
    sessionAccepted: number;
    maxSizeBytes: number;
    maxAgeDays: number;
}

/** 导出文件格式（与后端 crate::encode::OutputFormat 的 serde 小写序列化一致）。 */
export type ExportFormat = "wav" | "mp3" | "flac";
export type WavBitDepth = "i16" | "i24" | "f32";
export type FlacBitDepth = "i16" | "i24";
export type DitherMode = "none" | "tpdf";
export type ChannelMode = "stereo" | "mono";

/** MP3 码率模式：CBR 固定码率，或 VBR 质量档（LAME/ffmpeg 式 -q:a 0..9）。 */
export type Mp3BitrateMode =
    { mode: "cbr"; bitrateKbps: number } | { mode: "vbr"; qualityIndex: number };

export interface Mp3Tags {
    title?: string | null;
    artist?: string | null;
    album?: string | null;
    comment?: string | null;
}

export interface WavEncodeOptions {
    bitDepth: WavBitDepth;
}

export interface Mp3EncodeOptions {
    mode: Mp3BitrateMode;
    tags?: Mp3Tags;
}

export interface FlacEncodeOptions {
    bitDepth: FlacBitDepth;
    compressionLevel: number;
}

/** 完整导出编码参数包（与后端 crate::encode::OutputSpec 对应）。 */
export interface ExportEncoderSpec {
    format: ExportFormat;
    channelMode: ChannelMode;
    dither: DitherMode;
    wav: WavEncodeOptions;
    mp3: Mp3EncodeOptions;
    flac: FlacEncodeOptions;
}

export interface AdvancedExportRequest {
    mode: "project" | "separated";
    range: {
        kind: "all" | "custom";
        startSec?: number;
        endSec?: number;
    };
    projectOutputDir?: string;
    projectFileName?: string;
    projectOutputPath?: string;
    separatedOutputDir?: string;
    separatedNamePattern?: string;
    separatedTargets?: AdvancedSeparatedTarget[];
    overwriteExistingPaths?: string[];
    skipExistingPaths?: string[];
    sampleRate?: number;
    /** 旧协议字段：仅在未提供 format 时生效（WAV 位深）。 */
    bitDepth?: 16 | 24 | 32;
    /** 输出格式；缺省时按旧协议走 bitDepth → WAV。 */
    format?: ExportFormat;
    /** 完整编码参数包；缺省时其余参数取持久化设置。 */
    encoder?: ExportEncoderSpec;
}

export interface ExportAudioPlanItem {
    trackId?: string | null;
    path: string;
}

export interface ExportAudioPlan {
    ok: boolean;
    mode: "project" | "separated";
    targets: ExportAudioPlanItem[];
    existingPaths: string[];
}

export interface ExportAudioDefaults {
    ok: boolean;
    projectName: string;
    documentsDir: string;
    projectOutputDir: string;
    projectFileName: string;
    separatedOutputDir: string;
    separatedFileName: string;
    sampleRate: number;
    bitDepth: 16 | 24 | 32;
    /** 持久化的输出格式（"wav" | "mp3" | "flac"）。 */
    format: ExportFormat;
    /** 持久化的完整编码参数包。 */
    encoder: ExportEncoderSpec;
}

export interface QuickExportSelectedClipsRequest {
    clipIds: string[];
    outputDir: string;
    fileName: string;
    /** 可选输出格式；缺省时使用持久化设置中的格式。 */
    format?: ExportFormat;
}

export const coreApi = {
    ping: () => invoke<{ ok: boolean; message: string }>("ping"),
    getRuntimeInfo: () => invoke<RuntimeInfo>("get_runtime_info"),
    /** 关于对话框数据：commit 为 null 表示非 git 构建；repoUrl 为 null 表示
     *  上游不是 GitHub（前端回退固定链接）。 */
    getAboutInfo: () =>
        invoke<{
            version: string;
            commit?: string | null;
            commitShort?: string | null;
            dirty?: boolean;
            repoUrl?: string | null;
        }>("get_about_info"),
    getPlaybackState: () => invoke<PlaybackStateResult>("get_playback_state"),

    setUiLocale: (locale: string) =>
        invoke<{ ok: boolean; locale?: string }>("set_ui_locale", locale),

    openAudioDialog: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>("open_audio_dialog"),

    openAudioDialogMultiple: () =>
        invoke<{ ok: boolean; canceled?: boolean; paths?: string[] }>("open_audio_dialog_multi"),

    openAudioDialogForSource: (sourcePath: string, dialogTitle: string) =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>(
            "open_audio_dialog_for_source",
            sourcePath,
            dialogTitle,
        ),

    pickOutputPath: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>("pick_output_path"),

    closeWindow: () => invoke<{ ok: boolean }>("close_window"),

    openMidiDialog: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>("open_midi_dialog"),

    pickMidiOutputPath: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>("pick_midi_output_path"),

    clearWaveformCache: () =>
        invoke<{
            ok: boolean;
            removed_files: number;
            removed_bytes: number;
            dir: string;
        }>("clear_waveform_cache"),

    // ── 渲染缓存（持久化合成结果）───────────────────────────────────────────
    /** 缓存统计：占用 / 条目 / 分类 / 本次会话命中率。 */
    getRenderCacheStats: () => invoke<RenderCacheStats>("get_render_cache_stats"),
    /** 清理渲染缓存（只删磁盘文件，不影响正在播放的内存缓存）。 */
    clearRenderCache: (scope: RenderCacheClearScope, days?: number) =>
        invoke<{ ok: boolean; removedFiles?: number; removedBytes?: number; error?: string }>(
            "clear_render_cache",
            scope,
            days,
        ),
    /** 在系统文件管理器中打开渲染缓存目录。 */
    openRenderCacheDir: () =>
        invoke<{ ok: boolean; path?: string; error?: string }>("open_render_cache_dir"),
    /** 在系统文件管理器中定位导出产物：选中所有已渲染文件（无文件时打开目标文件夹）。 */
    revealExportPaths: (paths: string[]) =>
        invoke<{ ok: boolean; count?: number; path?: string; error?: string }>(
            "reveal_export_paths",
            paths,
        ),
    /**
     * 把已导出的文件交给用户选定的位置（移动端：系统"保存到"对话框）。
     *
     * 【为什么是"导出之后再选位置"】导出按路径写盘，无法直接写 SAF 的
     * `content://`；倒过来做只需一次文件到文件的拷贝，而且拷贝发生在导出**成功
     * 之后** —— 不会出现"用户选好了位置、导出却失败，目标处留下一个空文件"。
     * 桌面上后端直接返回 `skipped: true`（桌面本来就有保存对话框）。
     */
    saveOutputToLocation: (path: string) =>
        invoke<{
            ok: boolean;
            canceled?: boolean;
            skipped?: boolean;
            name?: string;
            error?: string;
        }>("save_output_to_location", path),

    // Model / processing
    loadDefaultModel: () => invoke<ModelConfigResult>("load_default_model"),
    loadModel: (modelDir: string) => invoke<ModelConfigResult>("load_model", modelDir),
    processAudio: (audioPath: string) => invoke<ProcessAudioResult>("process_audio", audioPath),

    setPitchShift: (semitones: number) =>
        invoke<{ ok: boolean; pitch_shift?: number; frames?: number }>(
            "set_pitch_shift",
            semitones,
        ),

    synthesize: () => invoke<SynthesizeResult>("synthesize"),

    saveSynthesized: (outputPath: string) =>
        invoke<{
            ok: boolean;
            path?: string;
            sample_rate?: number;
            num_samples?: number;
        }>("save_synthesized", outputPath),

    saveSeparated: (outputDir: string) =>
        invoke<{
            ok: boolean;
            count?: number;
            output_dir?: string;
            tracks?: Array<{
                track_id: string;
                name: string;
                path?: string;
                ok: boolean;
                error?: string;
            }>;
        }>("save_separated", outputDir),

    exportAudioAdvanced: (request: AdvancedExportRequest) =>
        invoke<{
            ok: boolean;
            mode?: "project" | "separated";
            path?: string;
            format?: string;
            output_dir?: string;
            count?: number;
            cancelled?: boolean;
            error?: string;
            /** 分轨导出：每个目标的产物（path / ok / error 等）。 */
            tracks?: Array<{ path?: string; ok?: boolean; error?: string; name?: string }>;
        }>("export_audio_advanced", request),

    cancelExportAudio: () => invoke<{ ok: boolean; active?: boolean }>("cancel_export_audio"),

    /**
     * REAPER take 音高 → HiFiShifter 音高参数线（一次性**复制**）。
     *
     * 【为什么不改宿主侧】take 音高是源级属性，插件渲染出来的音频在它之后 —— 两边
     * 永远不会同时处理，所以转换不需要"从 REAPER 搬走"任何东西（宿主侧一个字节都不改）。
     *
     * 【为什么回执里要带 framesSkipped】没有音高分析的帧不会被写（那会让"无声"
     * 变成"有音高"）。这个数让界面能说清"有一部分没转"，而不是假装全成功。
     */
    importHostTakePitch: (clipIds: string[], options?: PitchBridgeOptions) =>
        invoke<{
            ok: boolean;
            clips?: number;
            /** 真的被转换的片段数（跳过的、没有 Take 音高的都不计）。 */
            clipsConverted?: number;
            framesWritten?: number;
            framesSkipped?: number;
            /** 无法转换的片段 id：没有直接绑定的宿主 take、或未知片段。 */
            unresolved?: string[];
            error?: string;
        }>("import_host_take_pitch", clipIds, options),

    /**
     * HiFiShifter 音高参数线 → REAPER take 音高包络（一次性**复制**）。
     *
     * 【为什么不顺手清空 HFS 曲线】take 音高只在插件被旁路 / 移除时作用于那段音频，
     * 与插件渲染的结果互不叠加；清空只会让用户"转换完就听不见音高了"。
     * 唯一被归零的是宿主 item 的音高偏移（`D_PITCH`）—— 让包络成为 REAPER 侧
     * 唯一的音高来源（见「转换为 REAPER Take 音高包络需重置 Item 音高偏移」）。
     */
    exportHostTakePitch: (clipIds: string[], options?: PitchBridgeOptions) =>
        invoke<{
            ok: boolean;
            clips?: number;
            /** 真的被转换的片段数（没有音高分析因而跳过的都不计）。 */
            clipsConverted?: number;
            pointsWritten?: number;
            unresolved?: string[];
            error?: string;
        }>("export_host_take_pitch", clipIds, options),

    getExportAudioDefaults: () => invoke<ExportAudioDefaults>("get_export_audio_defaults"),

    previewExportAudioPlan: (request: AdvancedExportRequest) =>
        invoke<ExportAudioPlan>("preview_export_audio_plan", request),

    quickExportSelectedClips: (request: QuickExportSelectedClipsRequest) =>
        invoke<{
            ok: boolean;
            path?: string;
            sample_rate?: number;
            num_samples?: number;
            duration_sec?: number;
            error?: string;
        }>("quick_export_selected_clips", request),

    /**
     * 从**引擎当前播放位置**开始播放（无参）。
     *
     * 【为什么不再接收起播点】起播点只有一个权威：引擎的绝对位置。前端把
     * Redux 镜像传回来会把轮询外推误差固化进每次播放 —— 那正是"按播放后光标
     * 先跳一下"的来源。定位请走 `setTransport({ playheadSec })`。
     */
    playOriginal: () =>
        invoke<{ ok: boolean; playing?: string; start_sec?: number; noop?: boolean }>(
            "play_original",
        ),

    /** 引擎确在播放时返回精确停止位置（stopped_at_sec），否则为 null。 */
    stopAudio: () => invoke<{ ok: boolean; stopped_at_sec?: number | null }>("stop_audio"),

    /** 设置节拍器（开关 / 音量 / 细分模式 / 重音 / 音色），并按新模式重建响点表。 */
    setMetronome: (payload: {
        enabled: boolean;
        gain: number;
        mode: string;
        accent: boolean;
        sound: string;
    }) =>
        invoke<{ ok: boolean }>(
            "set_metronome",
            payload.enabled,
            payload.gain,
            payload.mode,
            payload.accent,
            payload.sound,
        ),

    // Pitch analysis progress
    getPitchAnalysisProgress: () =>
        invoke<PitchProgressPayload | null>("get_pitch_analysis_progress"),

    getSyllableAnalysisProgress: () =>
        invoke<SyllableAnalysisProgressPayload | null>("get_syllable_analysis_progress"),

    getPitchMidiExportProgress: () =>
        invoke<PitchMidiExportProgressPayload>("get_pitch_midi_export_progress"),
    cancelPitchMidiExport: () => invoke<{ ok: boolean }>("cancel_pitch_midi_export"),

    // ONNX status and diagnostics
    getOnnxStatus: () => invoke<OnnxStatusResult>("get_onnx_status"),
    // vslib availability — drives whether the algorithm list offers vslib at all.
    getVslibStatus: () => invoke<VslibStatusResult>("get_vslib_status"),
    getOnnxDiagnostic: () => invoke<OnnxDiagnosticResult>("get_onnx_diagnostic"),
    runVocoderBenchmark: () => invoke<BenchmarkResult>("run_vocoder_benchmark"),
    getGpuDevices: () => invoke<GpuEnumerationResult>("get_gpu_devices"),
    getDmlAdapters: () => invoke<DmlAdapterList>("get_dml_adapters"),

    // Background pre-render
    startBackgroundRender: () =>
        invoke<{ ok: boolean; skipped?: boolean; rendering?: number }>("start_background_render"),
    cancelBackgroundRender: () =>
        invoke<{ ok: boolean; wasActive?: boolean }>("cancel_background_render"),
};
