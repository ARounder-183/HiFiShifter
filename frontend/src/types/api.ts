// ARA宿主UI载荷可附只读淡化轴；独立App不生成这些字段，音频仍由宿主淡化。
export interface HostFadeMetadata {
    curve_mode: "continuous" | "legacy" | "unknown" | "hifishifter";
    in_curvature: number;
    out_curvature: number;
    in_s: number;
    out_s: number;
}

export interface RuntimeInfo {
    ok: true;
    device: string;
    model_loaded: boolean;
    audio_loaded: boolean;
    has_synthesized: boolean;
    is_playing?: boolean;
    playback_target?: string | null;
    timeline?: TimelineState;
    /**
     * Backend the live vocoder session actually runs on: "CoreML", "WebGPU",
     * "DirectML", "CPU", or "" while no session has been built yet.
     * This reflects runtime reality, not the compiled-in default.
     */
    gpuBackend: string;
}

export interface TimelineTrack {
    id: string;
    /** 轨道来源：宿主轨或插件自有轨（运行时账本，非持久化字段）。 */
    track_origin?: "host" | "local";
    name: string;
    parent_id?: string | null;
    depth?: number;
    child_track_ids?: string[];
    muted: boolean;
    solo: boolean;
    volume: number;

    compose_enabled: boolean;
    pitch_analysis_algo: string;
    color: string;
}

export interface TimelineClipTake {
    id: string;
    name: string;
    /** Take 级增益（take 属性面板）。与 `TimelineClip.clip_gain` 相乘得到可听增益。 */
    gain: number;
    source_path?: string;
    source_path_relative?: string;
    duration_sec?: number;
    duration_frames?: number;
    source_sample_rate?: number;
    source_start_sec: number;
    source_end_sec: number;
    playback_rate: number;
    reversed: boolean;
    loop_enabled: boolean;
    /** 声道模式：0..=4 对齐 REAPER CHANMODE（0 正常 / 1 交换 / 2 混合 / 3 仅左 / 4 仅右） */
    channel_mode?: number;
    source_channels?: number;
    midi_note_data?: Array<{
        start_sec: number;
        end_sec: number;
        note: number;
        velocity: number;
        channel?: number;
        muted?: boolean;
        release_velocity?: number;
    }>;
    midi_fill_gaps?: boolean;
    midi_content_kind?: "midi_take" | "pitch_reference";
    /**
     * 音高来源的**派生规则**（与内容种类正交，见 features/midiEditor/pitchSource）。
     *
     * `null` / 缺省 = 不是来源。旧后端与旧插件回布尔，读的时候一并归一化。
     */
    midi_pitch_source?:
        { channels?: number; flatten?: "highest" | "lowest"; fill_gaps?: boolean } | boolean | null;
    /** 「取自 MIDI 片段」的出处（缺省 = 音高线来自本 take 自己的音符）。 */
    midi_pitch_reference?: {
        clip_id: string;
        take_id?: string;
        source_name?: string;
    } | null;
    midi_take_note_count?: number;
    midi_take_length_sec?: number;
    midi_take_note_data?: Array<{
        start_sec: number;
        end_sec: number;
        note: number;
        velocity: number;
        channel?: number;
        muted?: boolean;
        release_velocity?: number;
    }>;
    midi_preview_enabled?: boolean;
    midi_monitor_gain_db?: number;
    midi_take_content_hash?: string;
    /** MIDI 内容的源文件路径（仅文件导入的 Take 有值；供「按轨道拆分」重读）。 */
    midi_source_path?: string;
    /** 源域音节区间 [start_sec, end_sec]；缺省表示尚未分析。 */
    syllable_spans_sec?: Array<[number, number]>;
    /** 与 syllable_spans_sec 平行的源音符（MIDI）；null 表示该段无音高。 */
    syllable_notes?: Array<number | null>;
    /** 本次分析实际覆盖的源域窗口 [start_sec, end_sec]。 */
    syllable_analysis_window_sec?: [number, number] | null;
    /** Stable full-source event ids parallel to syllable_spans_sec. */
    syllable_event_ids?: string[];
    /** Frozen GAME full-source baseline. */
    game_block_baseline?: {
        revision?: number;
        algorithm?: string;
        algorithm_version?: number;
        source_spans_sec?: Array<{
            start_sec: number;
            end_sec: number;
            midi_note?: number | null;
            event_id?: string;
        }>;
        analyzed_window_sec?: [number, number];
    };
    /**
     * 宿主的非线性拉伸标记（REAPER stretch markers）。非空表示该 take 的源时间
     * 映射不是一条直线 —— 插件**不**渲染它，只用于把分割/拖边显式置为只读。
     */
    stretch_markers?: unknown[];
    /** Take 级包络（VOLENV/PANENV/MUTEENV）。插件不渲染 take 包络。 */
    envelopes?: unknown;
}

export interface TimelineClip {
    id: string;
    /** 片段来源：宿主音频/MIDI 或插件自有音频/MIDI（运行时账本）。 */
    origin?: "host_audio" | "host_midi" | "local_audio" | "local_midi";
    group_id?: string;
    track_id: string;
    name: string;
    start_sec: number;
    length_sec: number;
    color: string;
    takes?: TimelineClipTake[];
    active_take_id?: string;
    /** Item 级增益（时间轴旋钮写的那一层；REAPER 的 `D_VOL`）。缺省按 1.0。 */
    clip_gain?: number;
    source_path?: string;
    source_path_relative?: string;
    duration_sec?: number;
    duration_frames?: number; // 精确frame总数
    source_sample_rate?: number; // 源文件采样率
    waveform_preview?: number[] | { l: number[]; r: number[] } | { min: number[]; max: number[] };
    pitch_range?: {
        min: number;
        max: number;
    };
    /** Take 层增益（active take 投影）；**不是** Clip/item 增益。 */
    gain?: number;
    muted?: boolean;
    source_start_sec?: number;
    source_end_sec?: number;
    playback_rate?: number;
    /** Clip 级播放倍率；实际速率 = clip_playback_rate × active take playback_rate。 */
    clip_playback_rate?: number;
    reversed?: boolean;
    /** 声道模式（active take 投影）：0..=4 对齐 REAPER CHANMODE。 */
    channel_mode?: number;
    source_channels?: number;
    /** Loop（循环源）：超出源媒体区间时按周期回绕产生循环内容。 */
    loop_enabled?: boolean;
    /**
     * 宿主媒体状态（仅插件模式产生）：`ready` / `pending` / `unavailable` / `reversed`。
     *
     * 缺省 = 本次响应没带该字段，消费端沿用上次已知值或按 `source_path` 推断。
     */
    host_media?: string;
    /**
     * `host_media === "unavailable"` 时的原因码（仅插件模式产生）：
     * `take_switched` / `unclaimed` / `folder_parent` / `awaiting_region`。
     * 缺省 = 未给或未知，消费端退回通用文案。
     */
    host_media_reason?: string;
    /** 吸附偏移（秒）：相对 Clip 起点的偏移，默认 0；旧工程缺失时补齐为 0。 */
    snap_offset_sec?: number;
    fade_in_sec?: number;
    host_fades?: HostFadeMetadata;
    fade_out_sec?: number;
    /** REAPER 浮点形状 id（整数 0..6 七预设；小数变体透传保存）。 */
    fade_in_shape?: number;
    fade_out_shape?: number;
    /** 曲率（REAPER D_FADEINDIR/OUTDIR），范围 [-1, 1]。 */
    fade_in_dir?: number;
    fade_out_dir?: number;
    /** 自动交叉淡化长度（秒），与手动 fade 分离存储。 */
    auto_fade_in_sec?: number;
    auto_fade_out_sec?: number;
    formant_morph?: {
        enabled: boolean;
        target_f1_hz: number;
        target_f2_hz: number;
        strength: number;
    };
    midi_note_count?: number;
    midi_content_kind?: "midi_take" | "pitch_reference";
    /**
     * 音高来源的**派生规则**（与内容种类正交，见 features/midiEditor/pitchSource）。
     *
     * `null` / 缺省 = 不是来源。旧后端与旧插件回布尔，读的时候一并归一化。
     */
    midi_pitch_source?:
        { channels?: number; flatten?: "highest" | "lowest"; fill_gaps?: boolean } | boolean | null;
    /** 「取自 MIDI 片段」的出处（缺省 = 音高线来自本 take 自己的音符）。 */
    midi_pitch_reference?: {
        clip_id: string;
        take_id?: string;
        source_name?: string;
    } | null;
    midi_take_note_count?: number;
    midi_take_length_sec?: number;
    midi_take_note_data?: Array<{
        start_sec: number;
        end_sec: number;
        note: number;
        velocity: number;
        channel?: number;
        muted?: boolean;
        release_velocity?: number;
    }>;
    midi_preview_enabled?: boolean;
    midi_monitor_gain_db?: number;
    midi_take_content_hash?: string;
    /** MIDI 内容的源文件路径（仅文件导入的 Take 有值；供「按轨道拆分」重读）。 */
    midi_source_path?: string;
    midi_note_data?: Array<{
        start_sec: number;
        end_sec: number;
        note: number;
        velocity: number;
        channel?: number;
        muted?: boolean;
        release_velocity?: number;
    }>;
    midi_fill_gaps?: boolean;
    /** 源域音节区间 [start_sec, end_sec]；缺省表示尚未分析。 */
    syllable_spans_sec?: Array<[number, number]>;
    syllable_notes?: Array<number | null>;
    syllable_analysis_window_sec?: [number, number] | null;
    /** Stable full-source event ids parallel to syllable_spans_sec. */
    syllable_event_ids?: string[];
    /** Frozen GAME full-source baseline. */
    game_block_baseline?: {
        revision?: number;
        algorithm?: string;
        algorithm_version?: number;
        source_spans_sec?: Array<{
            start_sec: number;
            end_sec: number;
            midi_note?: number | null;
            event_id?: string;
        }>;
        analyzed_window_sec?: [number, number];
    };
}

// ProjectMeta 保留导出：`selectClipRemote`（features/session/thunks）的导出
// 类型引用它，sdk 声明发射（tsconfig.sdk.json）要求该名字可从本模块命名。
export interface ProjectMeta {
    name: string;
    path?: string | null;
    dirty: boolean;
    recent: string[];
    notes_markdown?: string;
    /** 保存本工程时是否一并写出 UNDO 操作记录数据（工程级开关）。 */
    save_undo_history?: boolean;
    base_scale?: string;
    use_custom_scale?: boolean;
    custom_scale?: {
        id: string;
        name: string;
        notes: number[];
    } | null;
    beats_per_bar?: number;
    /** 工程基准拍号分母（1/2/4/8/16/32）。 */
    time_signature_denominator?: number;
    grid_size?: string;
    stretch_algorithm_override?: "linear" | "signalsmith" | "soundtouch" | null;
    hifigan_mel_stretch_override?: boolean | null;
}

/**
 * 宿主音频是否已经到达插件（REAPER / ARA）。
 *
 * 【为什么是分类而不是布尔】"插件挂在轨道组父轨上"与"宿主还没分配区域"在用户侧是
 * 两种处境，处置方式不同：前者是用法问题、要给具体指引，后者只是等待。把两者压成
 * 一个布尔，界面就只能给出一句对谁都不准的泛泛提示。
 *
 * 后端只给**语言无关**的分类名，文案按 catalog 本地化（与 `hostLinkApi.hostLinkErrorText`
 * 同一原则）。
 *
 * 【措辞红线】不得表述为"ARA 规范不支持跨轨"：ARA 2.0 规范**允许**一个实例服务多个
 * region sequence，是 **REAPER 选择按轨道管理 ARA 实例**。
 *
 * 【为什么没有"宿主不受支持"这一类】那类提示整体删除了。ARA-only 宿主
 *（Studio One / Cubase / Nuendo / Logic …）本来就正常工作：时间线有内容、音频能出、
 * 参数能调，只读的只有片段几何写回，而那由能力位门控（`hostCapabilities`），不需要
 * 横幅。而"既不提供原生扩展、也不提供 ARA"的宿主根本拿不到文档，插件报的是
 * `ARA_NOT_BOUND` 那条终态错误，不会表现为"空白时间线 + 一条猜错方向的横幅"。
 */
export type HostAudioState =
    | "ready"
    /**
     * 本代次的实例还在陆续创建：宿主正在把这条轨的 region 交给我们。
     *
     * 【为什么要与 `awaiting_regions` / `awaiting_binding` 分开】加载窗口里界面该写的是
     * "正在接入 k/n"，而不是一句无限期的"等待宿主音频"。三者的事实各不相同：这一态是
     * **宿主还在建实例**（REAPER 按 playback region 建，参考工程 52 个），
     * `awaiting_regions` 是实例到齐了但一条 region 都没给，`awaiting_binding` 是 region
     * 到了而我们还没解出绑定。
     */
    | "connecting"
    | "awaiting_regions"
    | "folder_parent_without_regions"
    /**
     * 宿主**分配了** region，但还没有一条解出绑定 —— 我们这边还没算完。
     *
     * 【为什么必须与 `unmatched_regions` 分开】症状相同（片段没有内容），处置却相反：
     * 这一态是**暂缓**（下一次几何求解会补上），那一态是**对不上**（求解跑过、覆盖了
     * 当前全部分配，一条也没成）。
     */
    | "awaiting_binding"
    /**
     * 宿主**分配了** region，但没有一条能绑到唯一宿主 item。
     *
     * 【为什么与 `folder_parent_without_regions` 分开】症状相同（片段是空的），事实不同：
     * 那一态是"一个 region 都没拿到"，这一态是"拿到了，但按几何唯一匹配对不上"
     * （folder 父轨的 FX 会拿到整组 region，而候选 item 数少于 region 数）。
     */
    | "unmatched_regions"
    /** region 已分配，但宿主还没开启样本访问。 */
    | "awaiting_samples_access"
    /** 宿主开启了访问，但样本读取失败（终态）。 */
    | "source_read_failed"
    | "region_rejected"
    /**
     * 绑定与音频通路都正常，但上一次保存的参数/曲线没能合并进来。
     *
     * 【为什么要单独一态】用户看到的是"设置没回来"，而不是"没有声音"。它可行动
     * （重载插件会丢掉的设置已经丢了），但此前的界面完全不提这件事。
     */
    | "restore_unresolved"
    /**
     * 本实例没有可用的 ARA renderer / 文档绑定。
     *
     * 【为什么必须与 `awaiting_regions` 分开】后者是"继续等会来"，这一态是
     * bind 失败或旧文档仍占着实例 —— 再等也不会来，必须给用户一个可行动结论。
     */
    | "not_bound";

export interface HostAudioPayload {
    state: HostAudioState;
    /** 尚未被任何已分配 region 认领的片段数（"还在等音频"的片段数）。 */
    waiting_clips: number;
    /**
     * 距这份读数上一次**写下**的毫秒数。
     *
     * 【为什么必须进载荷】"读数停摆"与"读数说在等"在界面上完全同形：前者是插件没在跑，
     * 后者是宿主还没给。没有这个数，一份几十分钟前的读数会被当成当前事实一直显示下去。
     * 缺省 = 旧后端不带该字段（视为不陈旧）。
     */
    age_ms?: number;
    /**
     * 接入进度（只对 `connecting` 有意义）。
     *
     * 【为什么带三个数】`connecting` 只说"在接入"，它不回答"接到哪了"。`created` 是
     * 已创建的实例数，`assigned` 是宿主已分配的 region 数，`bound` 是已解出绑定的条数。
     */
    progress?: {
        created: number;
        assigned: number;
        bound: number;
    };
    /**
     * 宿主给了、但插件**无法映射**而被跳过的 playback region 数（MIDI / 零长度 item…）。
     *
     * 缺省 = 旧后端不带该字段（视为 0）。>0 时 `HostAudioNotice` 给一条提示，
     * 否则这些片段在插件里**静默消失**，用户以为内容丢了。
     */
    skipped_clips?: number;
    /**
     * 落在自己素材之外、因此**只出静音**的片段数（I9 的降级）。
     *
     * 【为什么必须报】这些片段**是显示的**（有名字、有几何、能拖），只是没有内容 ——
     * 与"渲染失败"在界面上完全同形。缺省 = 旧后端不带该字段（视为 0）。
     */
    degenerate_clips?: number;
    /**
     * 真故障档（`region_rejected` / `source_read_failed`）的真因；其余档不带。
     *
     * 缺省 = 旧后端或正常中间态（视为无真因）。
     */
    reason?: string | null;
    /**
     * 参数/曲线的恢复读数（后端 `ara_restore` 的镜像）。
     *
     * 【为什么要镜像到这里】恢复失败的用户可见症状与宿主音频是两件事（片段有内容、
     * 能播，丢的是参数），但它出现在同一屏上。镜像之后 `HostAudioNotice` 一处就能
     * 同时给出两边的真因，不必让 App 再订阅一次 TimelineState 里的大字段。
     *
     * 缺省 = 本实例没有可报的恢复事实。
     */
    restore?: TimelineState["ara_restore"] | null;
}

export interface TimelineState {
    tracks: TimelineTrack[];
    clips: TimelineClip[];
    selected_track_id: string | null;
    selected_clip_id: string | null;
    bpm: number;
    playhead_sec: number;
    project_sec?: number;
    project?: ProjectMeta;
    missing_files?: string[];
    skipped_files?: string[];
    disabled_group_ids?: string[];
    /** Tempo Map 数据（null = 无 Tempo Map）。 */
    tempo_map?: TempoMapPayload;
    /**
     * 宿主音频读数（仅插件模式产生；独立 App 不带该字段）。
     *
     * 缺省 = 本次响应与宿主音频状态无关，消费端沿用上一次已知值。
     */
    host_audio?: HostAudioPayload;
    /** 本实例的 ARA 绑定读数（诊断/提示用；旧后端缺省）。 */
    ara_binding?: {
        bound: boolean;
        bound_once: boolean;
        document_alive?: boolean;
        native_host?: boolean;
        bound_document_id?: number | null;
        closed?: boolean;
        renderers?: number;
        reason?: string;
    };
    /** 参数/曲线的恢复结果（`pending` 不是失败，`pending_reason` 说明在等什么）。 */
    ara_restore?: {
        status: "never" | "pending" | "applied" | "failed";
        applied_generation: number;
        pending_reason?: string | null;
        error?: string | null;
    };
    /**
     * 撤销 / 重做**跨过记事本编辑**时带回的那一步的记事本内容。
     *
     * 缺省 = 本次跳转与记事本无关，前端必须保留当前记事本（不得清空）。
     */
    notes_markdown?: string;
    /**
     * 本次 `clips` 的**作用域**：只描述这些 id，其余片段保持原值。
     *
     * 缺省 = 全量（整份替换）。有值时前端必须按 id 合并 —— 否则一次「改两条
     * 片段」的回包会把工程里其余片段全删掉。
     */
    scope_clip_ids?: string[];
}

/** Tempo Map 变化点（后端 camelCase 载荷，与 `TempoPointPayload` 对应）。 */
export interface TempoPointPayload {
    id: string;
    positionSec: number;
    bpm: number;
    /** 拍号分子；null 表示“跟随之前的拍号”（0 位置初始点必须显式）。 */
    numerator: number | null;
    /** 拍号分母；null 表示“跟随之前的拍号”。 */
    denominator: number | null;
    scale: {
        key?: string | null;
        name?: string | null;
        notes?: number[] | null;
    } | null;
}

/**
 * 后端 Tempo Map 载荷：变化点的“裸数组”（null = 无 Tempo Map）。
 *
 * 与后端 `TimelineStatePayload.tempo_map: Option<Vec<TempoPointPayload>>` 及
 * `set_timeline_tempo_map` 命令参数一一对应 —— 注意是数组本身，
 * 不是 `{ points: [...] }` 包装对象。
 */
export type TempoMapPayload = TempoPointPayload[] | null;

// ─── 静音检测（Silence Detection）─────────────────────────────────────────

export interface SilenceDetectOptionsPayload {
    method: string;
    thresholdDb: number;
    adaptive: boolean;
    minSilenceMs: number;
    minSoundMs: number;
    paddingMs: number;
    cutFadeMs: number;
    action: string;
    deleteSilentClips: boolean;
    syncAllTakes: boolean;
}

// 仅作为 ClipSilenceReport.regions 的元素类型使用，不导出。
interface SilenceRegion {
    startSec: number;
    endSec: number;
}

export interface ClipSilenceReport {
    clipId: string;
    ok: boolean;
    message?: string | null;
    fullySilent: boolean;
    totalSilentSec: number;
    regions: SilenceRegion[];
}

export interface SilenceAnalyzeResult {
    ok: boolean;
    reports: ClipSilenceReport[];
}

export interface RemoveSilenceResult {
    ok: boolean;
    timeline: TimelineResult;
    reports: ClipSilenceReport[];
    keptClipIds: string[];
    removedClipIds: string[];
}

export interface TimelineResult {
    /** 撤销/重做遇到空栈时后端返回 `false`：前端不套用任何快照（静默失败）。 */
    ok: boolean;
    tracks: TimelineTrack[];
    clips: TimelineClip[];
    created_clip_ids?: string[];
    created_track_ids?: string[];
    /**
     * 宿主**已经建好 item、但 ARA 还没认领**的那一次导入。
     *
     * 【为什么要带回来】回执的成功判据是「item 存在」；`import_pending` 只回答
     * 「要不要先画占位」。三者一起让前端把回执与随后的 `import_ready` 事件对上，
     * 而不必按位置猜是哪一次导入。
     */
    imported_item?: string;
    imported_clip_id?: string;
    import_pending?: boolean;
    selected_track_id: string | null;
    selected_clip_id: string | null;
    bpm: number;
    playhead_sec: number;
    project_sec?: number;
    project?: ProjectMeta;
    missing_files?: string[];
    skipped_files?: string[];
    disabled_group_ids?: string[];
    tempo_map?: TempoMapPayload;
    /** `open_project` 专用：工程文件版本高于当前程序，等待用户确认。 */
    project_version_too_new?: boolean;
    project_file_version?: number;
    current_project_file_version?: number;
    /**
     * 撤销 / 重做栈深度。只有与历史直接相关的响应（撤销 / 重做 /
     * begin_undo_group / get_history_state）携带；其余命令为 undefined，
     * 前端沿用最近一次已知值（深度变化另有 `history_state` 事件广播）。
     */
    undo_depth?: number;
    redo_depth?: number;
    /**
     * 撤销 / 重做**跨过记事本编辑**时带回的那一步的记事本内容。
     *
     * 缺省（undefined）= 本次跳转与记事本无关，前端必须保留当前记事本
     * （不得清空）；只有撤销 / 重做 / 历史跳转会带它。
     */
    notes_markdown?: string;
    /**
     * 撤销 / 重做 / 历史跳转**越过「边缘拉伸」步**时带回的、应当恢复的参数
     * 编辑器选区（`[[startFrame, frameCount], …]`，**帧**单位）。
     *
     * 缺省（undefined）= 这一步与选区无关，前端**不得**改动当前选区；
     * `[]` = 当时确实没有选区（要清空）。两者的区别是语义必需：拉伸前有可能
     * 本来就没有选区。与 `notes_markdown` 同一套路 —— 谁记得谁负责带回。
     *
     * 单位与选区的内部单位一致（工程级帧栅格），因此恢复结果与 BPM 无关。
     */
    param_selection_restore?: [number, number][] | null;
}

/** 「操作记录」中的一条状态（`history_state` 事件 / `get_history_state`）。 */
export interface HistoryRecordSummary {
    /**
     * 产生该状态的操作标识。含义**取决于 `backend`**：
     * - `local`：op key（前端按 `history_op_<label>` 本地化）；
     * - `reaper`：宿主自己的可读字符串（前端原样显示，不再加前缀）。
     * `null` = 初始状态（「初始化状态」行）。
     */
    label: string | null;
    /**
     * 该状态形成时刻（Unix 毫秒）；`null` = 未知。
     *
     * 宿主（REAPER）的撤销栈不提供时间戳，只有本插件创建的条目才有记录 ——
     * 未知时前端**隐藏**时间列，而不是渲染 `new Date(0)`（1970）。
     */
    atMs: number | null;
    /**
     * 记录来自哪一个撤销栈：`"local"`（插件自管）或 `"host"`（宿主权威）。
     * 缺省按 `"local"` 处理（独立 App / 旧后端）。
     */
    backend?: "local" | "host";
    /** 操作来源：`"human"`（默认）/ `"agent"`（MCP）/ `"import"`。 */
    source?: "human" | "agent" | "import";
    /** Agent 批次的简短标签（来自 `hfs_edit.label`），仅用于展示。 */
    detailLabel?: string | null;
}

/**
 * 撤销/重做可用性 + 「操作记录」。
 *
 * `position` 即当前所处状态下标，同时也是可撤销步数（`undoDepth`）；
 * `records` 覆盖全部状态（含当前位置之后的重做部分与初始状态行）。
 */
export interface HistoryStateResult {
    ok: boolean;
    /** 记录来源；缺省 `"local"`。见 [`HistoryRecordSummary.backend`]。 */
    backend?: "local" | "host";
    position: number;
    undoDepth: number;
    redoDepth: number;
    records: HistoryRecordSummary[];
}

export interface TrackSummaryResult {
    ok: true;
    track_id: string;
    clip_count: number;
    waveform_preview: number[];
    pitch_range: {
        min: number;
        max: number;
    };
}

export interface ModelConfigResult {
    ok: true;
    config: {
        audio_sample_rate: number;
        audio_num_mel_bins: number;
        hop_size: number;
        fmin: number;
        fmax: number;
    };
}

export interface ProcessAudioResult {
    ok: true;
    audio: {
        path: string;
        sample_rate: number;
        duration_sec: number;
    };
    feature: {
        mel_shape: number[];
        f0_frames: number;
        segment_count: number;
        segments_preview: number[][];
        waveform_preview: number[];
        pitch_range: {
            min: number;
            max: number;
        };
    };
    timeline?: TimelineState;
}

export interface SynthesizeResult {
    ok: true;
    sample_rate: number;
    num_samples: number;
    duration_sec: number;
}

export interface PlaybackStateResult {
    ok: true;
    is_playing: boolean;
    /** "传输层原地等待渲染"：is_playing=true 但引擎位置冻结（等待后台渲染
     * 完成后自动开始/继续播放）。旧后端不带此字段。 */
    waiting_for_render?: boolean;
    target: string | null;
    base_sec: number;
    position_sec: number;
    /** 最近一次起播点（引擎 worker 按命令序解析，停止 / 暂停后保留）。旧后端与插件不带此字段。 */
    play_start_sec?: number;
    duration_sec: number;
}

export interface WaveformPeaksSegmentPayload {
    ok: boolean;
    min: number[];
    max: number[];
}

export type ParamReferenceKind = "source_curve" | "default_value";

export interface ParamFramesPayload {
    ok: boolean;
    root_track_id: string;
    param: string;
    frame_period_ms: number;
    start_frame: number;
    orig: number[];
    edit: number[];
    /** 与 orig/edit 逐帧对齐的显式编辑位图（PFB2）。 */
    edited?: boolean[];
    authority_revision?: number;
    geometry_signature?: string;
    baseline_revision?: number;
    geometry_revision?: number;
    /**
     * 二进制编码的曲线数据（Base64）。`paramsApi.getParamFrames` 默认请求二进制
     * 并在 API 层解码成 `orig`/`edit`，正常情况下调用方不会见到该字段有值。
     * 协议见 `pianoRoll/paramFramesBinaryCodec.ts`。
     */
    binary?: string | null;
    reference_kind: ParamReferenceKind;

    analysis_pending?: boolean;
    /**
     * 原线三态（仅 pitch 携带）。
     *
     * 【为什么需要它】`analysis_pending` 只回答"重组装还在跑吗"，而"手上这条
     * 属于哪份布局"是另一个结论：`stale` = 来自上一份布局（照常画、降透明度、
     * 后端也照常渲染）、`absent` = 这条根真的还没有原线（画空）。旧后端缺省，
     * 前端按 `ready` 处理。
     */
    orig_state?: "absent" | "stale" | "ready";
    analysis_progress?: number;

    pitch_edit_user_modified?: boolean;
    pitch_edit_backend_available?: boolean;

    /**
     * 动态（DYN）的「未画」位图（仅请求带 `withSentinel=true` 时返回）。
     *
     * `true` = 该帧没有用户数据（哨兵），`edit` 里是解析后的基线值。批量操作
     * 写回时据此把未画帧**原样写回哨兵**（`DYN_FOLLOW_ORIG`），避免把"沿用
     * 原声"物化成显式目标电平（基线重分析后不再跟随、响度漂移）。
     */
    edit_sentinel?: boolean[];
    /**
     * 本次 `orig`（DYN 原声基线）**所依据的 clip 几何**的溯源键（仅 dyn 返回）。
     *
     * 拖拽期间后端几何被冻结 ⇒ 这个键恒定，返回的基线一律对应"按下之前"的几何，
     * 参数编辑器据此在本地把基线搬到新位置；提交写回后端后键必变 ⇒ 「键变了」就是
     * 「这份基线已经反映新几何」的**事实**判据（详见 `LoudnessSnapshot.baselineKey`）。
     */
    dyn_orig_key?: string | null;
}

export interface PitchProgressPayload {
    rootTrackId: string;
    progress: number;
    etaSeconds?: number;
    /** 当前正在分析的 clip 名称 */
    currentClipName?: string | null;
    /** 已完成的 clip 数量 */
    completedClips?: number;
    /** 需要分析的 clip 总数 */
    totalClips?: number;
}

/** 参数块（音符）分析进度；与音高原线批次分开，便于显示 GAME / VAD 来源。 */
export interface SyllableAnalysisProgressPayload {
    active: boolean;
    clipId: string;
    clipName: string;
    progress: number;
    stage: string;
    algorithm: string;
    message?: string | null;
    /** 批量分析时已完成的 Clip 数。 */
    completedClips?: number;
    /** 批量分析时请求的 Clip 总数。 */
    totalClips?: number;
}

/** 音高线导出的分段策略；旧请求缺省时后端按 auto 处理。 */
export type PitchMidiSegmentationMode = "auto" | "legacy";

export interface PitchMidiExportTrack {
    trackId: string;
    rootTrackId: string;
    name: string;
    startSec: number;
    endSec: number;
    clipId?: string;
}

export interface PitchMidiExportRequest {
    outputPath: string;
    tracks: PitchMidiExportTrack[];
    bpm: number;
    beatsPerBar: number;
    baseScale: string;
    projectScaleNotes: number[];
    segmentationMode?: PitchMidiSegmentationMode;
    /** 将连续滑音导出为弯音轮；缺省不启用，且不输出任何弯音轮事件。 */
    exportSlidesAsPitchBend?: boolean;
    /** 将导出区域移到 MIDI 时间轴 0 点；缺省关闭，保持工程绝对时间位置。 */
    moveExportRegionToStart?: boolean;
}

export interface PitchMidiExportWarningPayload {
    code: string;
    message: string;
}

export interface PitchMidiExportProgressPayload {
    active: boolean;
    stage: string;
    completedWindows: number;
    totalWindows: number;
    message?: string | null;
}

export interface PitchMidiExportPreviewTrackPayload {
    name: string;
    startSec: number;
    endSec: number;
    audioCoveredSec: number;
    audioUncoveredSec: number;
    gameWindowCount: number;
}

export interface PitchMidiExportPreviewPayload {
    ok: boolean;
    gameAvailable: boolean;
    gameUnavailableReason?: string | null;
    totalSec: number;
    audioCoveredSec: number;
    audioUncoveredSec: number;
    gameWindowCount: number;
    gameUnitCount: number;
    legacyUnitCount: number;
    tracks: PitchMidiExportPreviewTrackPayload[];
}

export interface PitchMidiExportResultPayload {
    ok: boolean;
    error?: string;
    outputPath?: string;
    noteCount?: number;
    gameNoteCount?: number;
    legacyNoteCount?: number;
    gameWindowCount?: number;
    fallbackRangeCount?: number;
    warnings?: PitchMidiExportWarningPayload[];
    elapsedMs?: number;
}

export interface OnnxStatusResult {
    compiled: boolean;
    available: boolean;
    error: string | null;
    ep_choice: string;
}

/**
 * vslib 可用性（`get_vslib_status`）。
 *
 * 供算法列表按能力过滤：`available === false` 时前端隐藏 vslib 选项 ——
 * 否则用户选中它只会静默回退到别的算法。
 */
export interface VslibStatusResult {
    compiled: boolean;
    available: boolean;
    version: number | null;
    error: string | null;
}

export interface OnnxDiagnosticResult {
    compiled: boolean;
    available: boolean;
    error: string | null;
    ep_choice: string;
    active_ep?: string;
    onnx_version?: string;
    providers?: string[];
    gpuDiagnostic?: GpuDiagnostic | null;
}

// 以下 GPU / DML 诊断载荷类型仅被本文件内的聚合类型（OnnxDiagnosticResult、
// GpuEnumerationResult、DmlAdapterList、BenchmarkResult）引用，模块外无引用，
// 因此不再导出。
interface GpuDiagnostic {
    availableProviders: string[];
    selectedEp: string;
    gpuDeviceId: number;
    gpuSmokeTestPassed: boolean;
    gpuSmokeTestError?: string | null;
    ortBuildInfo: string;
    gpuDllStatus: [string, boolean][];
}

/** Info about a single GPU device. */
interface GpuDeviceInfo {
    deviceId: number;
    name: string;
    memoryMb: number;
    computeMajor: number;
    computeMinor: number;
}

export interface GpuEnumerationResult {
    devices: GpuDeviceInfo[];
    note?: string | null;
}

/** DirectML-compatible GPU adapter info from DXGI enumeration. */
interface DmlAdapterInfo {
    deviceId: number;
    name: string;
    dedicatedVideoMemoryMb: number;
    sharedSystemMemoryMb: number;
    vendorId: number;
    deviceIdPci: number;
}

export interface DmlAdapterList {
    adapters: DmlAdapterInfo[];
    note?: string | null;
}

export interface BenchmarkResult {
    cpuMedianMs: number;
    cpuRtFactor: number;
    /** WebGPU inference time (ms), null if unavailable or failed. */
    gpuMedianMs?: number | null;
    /** WebGPU real-time factor (inference time ÷ audio duration; < 1 = faster than real-time). */
    gpuRtFactor?: number | null;
    /** Display name of the GPU backend ("CoreML", "WebGPU", ...). */
    gpuBackendName?: string | null;
    /** Detailed error message when the GPU benchmark could not complete. */
    gpuError?: string | null;
    /** DirectML GPU inference time (ms), null if unavailable or failed. */
    dmlMedianMs?: number | null;
    /** DirectML GPU real-time factor (inference time ÷ audio duration; < 1 = faster than real-time). */
    dmlRtFactor?: number | null;
    /** DirectML 没能给出数字时的具体原因（会话回退到 CPU / 推理超时等）。 */
    dmlError?: string | null;
    benchmarkSamples: number;
    /** True when WebGPU EP was available for the GPU benchmark. */
    gpuAvailable: boolean;
    /** True when DirectML EP was available for the benchmark. */
    dmlAvailable: boolean;
    /** GPU device ID that was used. */
    gpuDeviceId: number;
    /** All execution providers available in the ONNX Runtime DLL. */
    availableProviders: string[];
    /** ORT build info string for debugging. */
    ortBuildInfo: string;
    /** All GPUs discovered (name, memory, device ID). */
    gpuDevices: GpuDeviceInfo[];
    /** All DirectML-capable DXGI adapters (deviceId → name), sorted by VRAM desc. */
    dmlAdapters?: DmlAdapterInfo[];
}

// ─── Processor param descriptors ────────────────────────────────────────────

// 仅作为 ProcessorParamDescriptor.kind 使用，不导出。
type ParamKindDto =
    | {
          type: "automation_curve";
          unit: string;
          default_value: number;
          min_value: number;
          max_value: number;
      }
    | {
          type: "static_enum";
          options: [string, number][];
          default_value: number;
      };

export interface ProcessorParamDescriptor {
    id: string;
    display_name: string;
    group: string;
    kind: ParamKindDto;
}

export interface StaticParamValuePayload {
    ok: boolean;
    root_track_id: string;
    param: string;
    value: number;
}
