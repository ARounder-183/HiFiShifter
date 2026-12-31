use crate::midi_import::MidiNoteEvent;
use crate::project::CustomScale;
use crate::state::ClipFormantMorph;
use crate::time_stretch::UserStretchAlgorithm;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct PitchRange {
    pub min: f32,
    pub max: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ProjectMetaPayload {
    pub name: String,
    pub path: Option<String>,
    pub dirty: bool,
    pub recent: Vec<String>,
    pub notes_markdown: String,
    pub base_scale: String,
    pub use_custom_scale: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub custom_scale: Option<CustomScale>,
    pub beats_per_bar: u32,
    pub time_signature_denominator: u32,
    pub grid_size: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stretch_algorithm_override: Option<UserStretchAlgorithm>,
    /// 保存本工程时是否一并写出 UNDO 操作记录数据（工程级开关）。
    pub save_undo_history: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hifigan_mel_stretch_override: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct TimelineTrack {
    pub id: String,
    pub name: String,
    pub parent_id: Option<String>,
    pub depth: Option<u32>,
    pub child_track_ids: Option<Vec<String>>,
    pub muted: bool,
    pub solo: bool,
    pub volume: f32,

    pub compose_enabled: bool,
    pub pitch_analysis_algo: String,

    /// 轨道主题色，hex 字符串，如 "#4f8ef7"
    #[serde(default)]
    pub color: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct TimelineClipTake {
    pub id: String,
    #[serde(default)]
    pub name: String,
    pub gain: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_path_relative: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_sec: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_frames: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_sample_rate: Option<u32>,
    pub source_start_sec: f64,
    pub source_end_sec: f64,
    pub playback_rate: f32,
    pub reversed: bool,
    pub loop_enabled: bool,
    /// 声道模式：0..=4 对齐 REAPER CHANMODE（0 正常 / 1 交换 / 2 混合 / 3 仅左 / 4 仅右）。
    pub channel_mode: i32,
    /// 源文件声道数（未知时 None；前端波形带数/徽章兜底用）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_channels: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_note_data: Option<Vec<MidiNoteEvent>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_fill_gaps: Option<bool>,
    /// MIDI **内容种类**（`midi_take` / `pitch_reference`）；不是角色。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_content_kind: Option<String>,
    /// 音高来源的**派生规则**（I20）。`None` = 不是来源；与内容种类正交。
    ///
    /// 【为什么发规则而不是布尔】前端要自己画派生线（时间轴 body、参数编辑器），
    /// 而"画成什么样"由 `channels` / `flatten` / `fill_gaps` 三个字段决定。
    /// 发规则（3 个标量）比发结果（压平后上万段）小三个数量级。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_pitch_source: Option<crate::midi_take::PitchSourceState>,
    /// 「取自 MIDI 片段」的出处（`None` = 音高线来自本 take 自己的音符）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_pitch_reference: Option<MidiPitchReferencePayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_take_note_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_take_length_sec: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_take_note_data: Option<Vec<MidiNoteEvent>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_preview_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_preview_gain_db: Option<f32>,
    /// MIDI 内容哈希（短字符串）。lite 载荷也携带，编辑器据此判断缓存是否失效；
    /// 完整内容仍走 `get_midi_take` 按需读取，不进入常规载荷。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_take_content_hash: Option<String>,
    /// 源域音节区间；前端据此派生参数块，不重复做时间映射。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub syllable_spans_sec: Option<Vec<[f64; 2]>>,
    /// Parallel array of representative MIDI notes for `syllable_spans_sec`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub syllable_notes: Option<Vec<Option<f32>>>,
    /// Source window actually covered by the persisted analysis.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub syllable_analysis_window_sec: Option<[f64; 2]>,
    /// Stable full-source event ids parallel to `syllable_spans_sec`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub syllable_event_ids: Option<Vec<String>>,
    /// Frozen GAME full-source baseline; lite payloads must carry it too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_block_baseline: Option<crate::param_blocks::GameBlockBaseline>,
}

impl TimelineClipTake {
    /// 转换 Take 投影；`include_midi` 只控制 MIDI 音符是否随载荷下发。
    ///
    /// 参数块的音节区间不是 MIDI 内容，lite 轮询也必须携带；否则前端每次
    /// 常规刷新都会看到“尚未分析”，再触发一次慢车道分析。
    pub fn from_take(take: &crate::state::ClipTake, include_midi: bool) -> Self {
        Self {
            id: take.id.clone(),
            name: take.name.clone(),
            gain: take.gain,
            source_path: take.source_path.clone(),
            source_path_relative: take.source_path_relative.clone(),
            duration_sec: take.duration_sec,
            duration_frames: take.duration_frames,
            source_sample_rate: take.source_sample_rate,
            source_start_sec: take.source_start_sec,
            source_end_sec: take.source_end_sec,
            playback_rate: take.playback_rate,
            reversed: take.reversed,
            loop_enabled: take.loop_enabled,
            channel_mode: crate::channel_mode::TakeChannelMode::normalize_raw(take.channel_mode),
            source_channels: take.source_channels,
            midi_note_data: if include_midi {
                take.midi_note_data.clone()
            } else {
                None
            },
            midi_fill_gaps: if take.midi_note_data.is_some() {
                Some(take.midi_fill_gaps)
            } else {
                None
            },
            midi_content_kind: take.midi_content_kind().map(|kind| match kind {
                crate::state::MidiContentKind::MidiTake => "midi_take".to_string(),
                crate::state::MidiContentKind::PitchReference => "pitch_reference".to_string(),
            }),
            midi_pitch_source: take.midi_take.as_ref().map(|data| data.pitch_source),
            // 单个 take 不知道自己被哪条片段引用，因此名字留空；片段级载荷
            // （`state::payload`）会把它解析成源片段名。
            midi_pitch_reference: take
                .midi_take
                .as_ref()
                .and_then(|data| data.pitch_reference())
                .and_then(|target| MidiPitchReferencePayload::from_target(target, None)),
            midi_take_note_count: take.midi_take.as_ref().map(|data| data.notes.len()),
            midi_take_length_sec: take
                .midi_take
                .as_ref()
                .map(|data| data.effective_length_sec()),
            midi_take_note_data: if include_midi {
                take.midi_take.as_ref().map(|data| data.notes.clone())
            } else {
                None
            },
            midi_preview_enabled: take.midi_take.as_ref().map(|data| data.preview.enabled),
            midi_preview_gain_db: take.midi_take.as_ref().map(|data| data.preview.gain_db),
            // 空串 = "还没有哈希"（工程文件不落盘缓存键），映射成 None 让前端走兜底判据。
            // 见 state/payload.rs 同一字段的说明。
            midi_take_content_hash: take
                .midi_take
                .as_ref()
                .map(|data| data.content_hash.clone())
                .filter(|hash| !hash.is_empty()),
            // 音节区间是参数块的前端输入，不是 MIDI 内容。它必须在 lite
            // 轮询里照常下发，否则插件/App 的常规刷新会把刚写回的缓存
            // 当成“尚未分析”，触发无限重分析（编辑器表现为卡死）。
            syllable_spans_sec: take.syllable_analysis.as_ref().map(|a| {
                a.source_spans_sec
                    .iter()
                    .map(|span| [span.start_sec, span.end_sec])
                    .collect()
            }),
            syllable_notes: take.syllable_analysis.as_ref().map(|a| {
                a.source_spans_sec
                    .iter()
                    .map(|span| span.midi_note)
                    .collect()
            }),
            syllable_analysis_window_sec: take
                .syllable_analysis
                .as_ref()
                .map(|a| a.analyzed_window_sec),
            syllable_event_ids: take.syllable_analysis.as_ref().map(|a| {
                a.source_spans_sec
                    .iter()
                    .map(|span| {
                        span.event_id.clone().unwrap_or_else(|| {
                            crate::pitch_analysis::source_event_id(span.start_sec, span.end_sec)
                        })
                    })
                    .collect()
            }),
            game_block_baseline: take.game_block_baseline.clone(),
        }
    }
}

impl From<&crate::state::ClipTake> for TimelineClipTake {
    fn from(take: &crate::state::ClipTake) -> Self {
        Self::from_take(take, true)
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct TimelineClip {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
    pub track_id: String,
    pub name: String,
    pub start_sec: f64,
    pub length_sec: f64,
    pub color: String,

    /// 全部 take（active take 的缓存字段不含在此，避免重复传输波形等大数据）。
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub takes: Vec<TimelineClipTake>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_take_id: Option<String>,

    pub source_path: Option<String>,
    pub source_path_relative: Option<String>,
    pub duration_sec: Option<f64>,
    pub duration_frames: Option<u64>,
    pub source_sample_rate: Option<u32>,
    pub waveform_preview: Option<Vec<f32>>,
    pub pitch_range: Option<PitchRange>,

    /// Take 级增益（active take 投影；take 属性面板编辑它）。
    pub gain: Option<f32>,
    /// Item 级增益（时间轴旋钮编辑它；REAPER 的 `D_VOL`）。
    ///
    /// 【为什么单列】REAPER 的 item 增益与 take 增益是两个旋钮。前端把两者都渲染出来
    /// 之后，屏幕上任何一个"增益读数"必须说清它是哪一层 —— 混用会显示成
    /// "旋钮在 0 dB、声音却是 −6 dB"。
    pub clip_gain: Option<f32>,
    pub muted: Option<bool>,
    pub source_start_sec: Option<f64>,
    pub source_end_sec: Option<f64>,
    pub playback_rate: Option<f32>,
    /// Clip 级播放倍率；实际速率 = clip_playback_rate × active take playback_rate。
    pub clip_playback_rate: Option<f32>,
    pub reversed: Option<bool>,
    /// 声道模式（active take 投影）：0..=4 对齐 REAPER CHANMODE。
    pub channel_mode: Option<i32>,
    /// 源文件声道数（active take 投影；未知时 None）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_channels: Option<u16>,
    /// Loop（循环源）属性：超出源媒体区间时按周期回绕产生循环内容。
    #[serde(default)]
    pub loop_enabled: bool,
    /// 吸附偏移（秒）：相对 Clip 起点的偏移，默认 0；旧工程缺失补齐为 0。
    pub snap_offset_sec: Option<f64>,
    pub fade_in_sec: Option<f64>,
    pub fade_out_sec: Option<f64>,
    /// REAPER 浮点形状 id（整数 0..6 为标准七预设；小数变体原样透传）。
    pub fade_in_shape: Option<f64>,
    pub fade_out_shape: Option<f64>,
    /// 曲率（REAPER D_FADEINDIR），范围 [-1, 1]。
    pub fade_in_dir: Option<f64>,
    pub fade_out_dir: Option<f64>,
    /// 自动交叉淡化长度（秒），与手动 fade（fade_in_sec/fade_out_sec）分离存储。
    pub auto_fade_in_sec: Option<f64>,
    pub auto_fade_out_sec: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formant_morph: Option<ClipFormantMorphPayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_note_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_note_data: Option<Vec<MidiNoteEvent>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_fill_gaps: Option<bool>,
    /// MIDI **内容种类**（`midi_take` / `pitch_reference`）；不是角色。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_content_kind: Option<String>,
    /// 音高来源的**派生规则**（I20）。`None` = 不是来源；与内容种类正交。
    ///
    /// 【为什么发规则而不是布尔】前端要自己画派生线（时间轴 body、参数编辑器），
    /// 而"画成什么样"由 `channels` / `flatten` / `fill_gaps` 三个字段决定。
    /// 发规则（3 个标量）比发结果（压平后上万段）小三个数量级。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_pitch_source: Option<crate::midi_take::PitchSourceState>,
    /// 「取自 MIDI 片段」的出处（`None` = 音高线来自本 take 自己的音符）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_pitch_reference: Option<MidiPitchReferencePayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_take_note_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_take_length_sec: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_take_note_data: Option<Vec<MidiNoteEvent>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_preview_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_preview_gain_db: Option<f32>,
    /// MIDI 内容哈希（短字符串）。lite 载荷也携带，编辑器据此判断缓存是否失效；
    /// 完整内容仍走 `get_midi_take` 按需读取，不进入常规载荷。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_take_content_hash: Option<String>,
    /// MIDI 内容的源文件路径（仅文件导入的 Take 有值）。
    ///
    /// 供「按轨道拆分」重读原始文件；剪贴板来源与旧工程没有这个字段，前端据此
    /// 隐藏拆分入口（而不是让命令在点击后报错）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_source_path: Option<String>,
}

/// 「取自 MIDI 片段」的出处（片段级载荷）。
///
/// 【为什么单独一份载荷】横幅要写「取自「Bass」」，片段头部要显示 `◇ 参考` 徽标。
/// 两者是「这条 take 的音高线来自别处」这同一个事实的两种画法，因此只有一份载荷 ——
/// 前端不该为了写一个名字去翻片段数组。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct MidiPitchReferencePayload {
    pub clip_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub take_id: Option<String>,
    /// 源片段名（解析后的显示名）。源片段已被删除时为 `None`。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_name: Option<String>,
}

impl MidiPitchReferencePayload {
    /// 由 take 上的出处构造载荷；`source_name` 由调用方解析（内核知道片段名，
    /// 单个 take 不知道自己被谁引用）。
    pub fn from_target(
        target: &crate::midi_take::PitchSourceTarget,
        source_name: Option<String>,
    ) -> Option<Self> {
        Some(Self {
            clip_id: target.clip_id()?.to_string(),
            take_id: target.take_id().map(str::to_string),
            source_name,
        })
    }
}
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct ClipFormantMorphPayload {
    pub enabled: bool,
    pub target_f1_hz: f64,
    pub target_f2_hz: f64,
    pub strength: f64,
}

impl From<&ClipFormantMorph> for ClipFormantMorphPayload {
    fn from(value: &ClipFormantMorph) -> Self {
        Self {
            enabled: value.enabled,
            target_f1_hz: value.target_f1_hz,
            target_f2_hz: value.target_f2_hz,
            strength: value.strength,
        }
    }
}

/// 源文件变更检测结果：当用户切换回窗口时，检测导入的媒体文件是否被外部替换或删除。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct SourceFileChangePayload {
    pub clip_id: String,
    pub clip_name: String,
    pub source_path: String,
    /// "deleted" | "modified"
    pub change: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct CheckSourceFilesChangedPayload {
    pub changed: Vec<SourceFileChangePayload>,
}

/// “搜索文件夹”的匹配模式。
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum SearchSourceFileMode {
    /// 精准文件名匹配：按源文件的完整文件名（含扩展名）搜索。
    #[serde(rename = "file_name")]
    ByFileName,
    /// 文件扩展名 + 哈希匹配：扫描所有相同扩展名的文件，按内容指纹匹配。
    #[serde(rename = "extension_hash")]
    ByExtensionHash,
}

/// 按文件名称搜索到的候选源文件。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct SourceFileMatchCandidatePayload {
    /// 候选文件的绝对路径。
    pub path: String,
    /// 内容指纹是否与工程记录的源文件完全一致。
    pub exact_hash: bool,
}

/// 批量搜索候选源文件的返回载荷，key 为 clip_id。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct SearchSourceFileMatchesPayload {
    pub matches: std::collections::HashMap<String, Vec<SourceFileMatchCandidatePayload>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TempoScalePayload {
    pub key: Option<String>,
    pub name: Option<String>,
    pub notes: Option<Vec<u8>>,
}

/// Tempo Map 变化点（前端载荷，camelCase；同时用于 `set_timeline_tempo_map` 命令参数）。
/// 拍号 numerator/denominator 为 null 表示“跟随之前的拍号”。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TempoPointPayload {
    pub id: String,
    pub position_sec: f64,
    pub bpm: f64,
    pub numerator: Option<u32>,
    pub denominator: Option<u32>,
    pub scale: Option<TempoScalePayload>,
}

// ─── 静音检测（Silence Detection）载荷 ───────────────────────────────────────

/// 静音检测选项（与 audio/silence_detect.rs 的 SilenceDetectOptions 一一对应）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SilenceDetectOptionsPayload {
    /// "rms"（默认）| "peak"。
    #[serde(default)]
    pub method: String,
    /// 阈值 dBFS（−96…−6）。
    #[serde(default)]
    pub threshold_db: f64,
    /// 自适应阈值（估计噪底 + 6 dB，忽略 threshold_db）。
    #[serde(default)]
    pub adaptive: bool,
    /// 最短静音时长 ms。
    #[serde(default)]
    pub min_silence_ms: f64,
    /// 最短发声时长 ms（0 = 关）。
    #[serde(default)]
    pub min_sound_ms: f64,
    /// 保留余量 ms。
    #[serde(default)]
    pub padding_ms: f64,
    /// 切口淡化 ms（0 = 关）。
    #[serde(default)]
    pub cut_fade_ms: f64,
    /// 动作："close"（切除并闭合，默认）| "keep"（仅切除保留间隙）| "split"（仅切分）。
    #[serde(default)]
    pub action: String,
    /// 全静音 Clip 是否删除。
    #[serde(default = "default_true_value")]
    pub delete_silent_clips: bool,
    /// 跨 Take 同步：true = 所有 Take 的静音并集决定切点；false = 仅活跃 Take。
    #[serde(default)]
    pub sync_all_takes: bool,
}

fn default_true_value() -> bool {
    true
}

/// 单个静音区间（时间线绝对秒锚定）。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SilenceRegionPayload {
    pub start_sec: f64,
    pub end_sec: f64,
}

/// 单个 Clip 的静音分析报告。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClipSilenceReportPayload {
    pub clip_id: String,
    pub ok: bool,
    /// 跳过 / 失败原因："no_audio_source" | "source_missing" | 其他后端消息。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    pub fully_silent: bool,
    pub total_silent_sec: f64,
    pub regions: Vec<SilenceRegionPayload>,
}

/// `analyze_clip_silence`（干跑预览）结果。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SilenceAnalyzeResultPayload {
    pub ok: bool,
    pub reports: Vec<ClipSilenceReportPayload>,
}

/// `remove_clip_silence`（执行切除）结果：整包时间线快照 + 报告 + 选区线索。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoveSilenceResultPayload {
    pub ok: bool,
    pub timeline: TimelineStatePayload,
    pub reports: Vec<ClipSilenceReportPayload>,
    /// 处理后仍存在的片段 id（供前端恢复选区）。
    pub kept_clip_ids: Vec<String>,
    pub removed_clip_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct TimelineStatePayload {
    pub ok: bool,
    pub tracks: Vec<TimelineTrack>,
    pub clips: Vec<TimelineClip>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_clip_ids: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub created_track_ids: Option<Vec<String>>,
    pub selected_track_id: Option<String>,
    pub selected_clip_id: Option<String>,
    pub bpm: f64,
    pub playhead_sec: f64,
    pub project_sec: Option<f64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<ProjectMetaPayload>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub missing_files: Option<Vec<String>>,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disabled_group_ids: Vec<String>,

    /// Tempo Map（None = 无 Tempo Map）。始终序列化该字段，保证前端能区分“无 Tempo Map”。
    #[serde(default)]
    pub tempo_map: Option<Vec<TempoPointPayload>>,

    /// 撤销栈深度（当前可撤销的步数）。
    ///
    /// 仅由与历史直接相关的响应填充：`undo_timeline` / `redo_timeline` /
    /// `begin_undo_group` / `get_history_state`。其余命令保持 `None`，前端
    /// 沿用最近一次已知值；深度变化另有 `history_state` 事件广播（每次
    /// 打点 / 清空历史都会发出），前端据此置灰「撤销 / 重做」菜单项。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub undo_depth: Option<usize>,

    /// 重做栈深度（当前可重做的步数）。语义同 `undo_depth`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redo_depth: Option<usize>,

    /// 撤销/重做目标那一步的记事本内容。
    ///
    /// 记事本不在 `TimelineState` 里（它在 `ProjectState`），所以必须单独
    /// 带回，否则前端无从恢复它。`None`（与记事本无关的响应）表示前端沿用
    /// 现有值。只有 `undo_timeline` / `redo_timeline` /
    /// `set_history_position` 会填它。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes_markdown: Option<String>,

    /// 撤销/重做/跳转后**应当恢复的参数编辑器选区**（`[[startFrame, frameCount], …]`，
    /// **帧**单位）。
    ///
    /// 来自被跨越的那一步自己记录的选区快照（`HistoryRecord::param_selection`），
    /// 与 `notes_markdown` 同一套路：只有「边缘拉伸」这类同时改变选区的步骤才有，
    /// 其余情况为 `None` —— 前端收到 `None` 时**不动**用户当前的选区。
    ///
    /// 单位是工程级帧栅格（`frame_period_ms` 常量），与 BPM / Tempo Map 无关，
    /// 因此恢复出来的选区不会因为期间改过 BPM 而落到别的时间上。
    ///
    /// 【为什么不带空数组】空数组表示"当时确实没有选区"（要清空），与 `None`
    /// （这一步与选区无关）是两种不同的语义，前端据此区分。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_selection_restore: Option<Vec<[f32; 2]>>,

    /// 这份载荷对应的**时间线版本号**（单调递增，见 `AppState::timeline_payload`）。
    ///
    /// 【为什么载荷要自带版本】前端同时存在「轮询取数」和「编辑回包」两条通路，
    /// 它们在 WebView 里**乱序到达**（移动端尤其明显：单线程 JS 桥 + 主线程
    /// 阻塞）。旧实现用一个全局槽 `_latestEditRequestId` 近似「谁更新」，
    /// 代价是**不同动作互相作废** —— 分割的回包会被随后一个改音量的回包
    /// 挤掉，用户看到「切了但没切」。版本号让判断退化成一次大小比较：
    /// 旧载荷丢弃、新载荷落地，与「是谁发的请求」无关。
    ///
    /// 【为什么是可选的】旧后端不填 ⇒ 前端走兼容分支；新后端多填一个没人读
    /// 的字段对旧前端也无害。字段缺省时**不得**当作 0 处理。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,

    /// 这份载荷对应的**参数模型版本**（只有参数/几何真的变化时才推进）。
    ///
    /// 【为什么与 revision 分开】revision 回答"哪份载荷更新"（每个回包都推进），
    /// params_revision 回答"参数曲线需要重取吗"。前端此前把后者等同于前者，
    /// 于是任何一次时间线刷新（包括与参数无关的）都让参数编辑器重取整窗；
    /// 现场读数 ui.fetch.repeat 同一窗口每秒 6 次。只有这份版本变化时才推进
    /// 参数 epoch，其余刷新继续走普通 revision 仲裁。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params_revision: Option<u64>,

    /// 本次载荷的**作用域**：`clips` 只描述这些 clip，其余条目保持原值。
    ///
    /// 【为什么需要它】一次「批量改两条片段」与「改整个工程」此前回同一种载荷：
    /// 整份工程、每条 clip 都带完整的 `midi_take_note_data`。一个 5 万音符的 take
    /// 序列化出来是 4–6 MB，工程里有几条就是几十 MB —— 全部要在 WebView 主线程上
    /// 反序列化并逐条映射。Slip 松手时那一下停顿就来自这里。
    ///
    /// 【为什么不是 lite 载荷】lite 会丢掉 `midi_note_data` / `waveform_preview`，
    /// 需要一整套「按 hash 回填」的兜底；作用域载荷保留**完整字段**，只是范围更小。
    ///
    /// `None` = 全量（与旧行为逐位相同）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope_clip_ids: Option<Vec<String>>,
}

/// `open_project` 的返回载荷。
///
/// 除正常时间轴状态外，还可能携带“工程文件版本高于当前程序”的确认信息。
/// 该确认信息出现时后端尚未加载工程，前端应展示警告并在用户确认后以
/// `force = true` 再次调用 `open_project`。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct OpenProjectPayload {
    #[serde(flatten)]
    pub timeline: TimelineStatePayload,
    /// 打开失败的具体原因（文件不存在/无权限/解析失败等），前端用于展示。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_version_too_new: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_file_version: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub current_project_file_version: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct RuntimeInfoPayload {
    pub ok: bool,
    pub device: String,
    pub model_loaded: bool,
    pub audio_loaded: bool,
    pub has_synthesized: bool,
    pub is_playing: Option<bool>,
    pub playback_target: Option<String>,
    pub timeline: Option<TimelineStatePayload>,
    /// Display name of the execution provider the live vocoder session is
    /// actually running on, e.g. "CoreML", "WebGPU", "DirectML" or "CPU".
    /// Empty until the first session has been built (or after an EP switch
    /// that has not been picked up by a render yet).
    pub gpu_backend: String,
    /// 构建身份（`{version, commit, commitShort, dirty, repoUrl, host}`）。
    ///
    /// 【为什么运行时状态必须带它】日志头是判断"宿主到底加载了哪个构建"的唯一权威，
    /// 而用户在界面里看不到它 —— 于是"我装了新包但还是旧行为"只能靠翻日志排除。
    /// 这一条让前端（关于对话框 / MIDI 信息对话框）能直接显示短哈希。
    pub build: serde_json::Value,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct ModelConfigPayload {
    pub ok: bool,
    pub config: ModelConfig,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct ModelConfig {
    pub audio_sample_rate: u32,
    pub audio_num_mel_bins: u32,
    pub hop_size: u32,
    pub fmin: f32,
    pub fmax: f32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct PlaybackStatePayload {
    pub ok: bool,
    pub is_playing: bool,
    /// "传输层原地等待渲染"：is_playing=true 但引擎位置冻结（等待后台渲染
    /// 完成后自动开始/继续播放）。前端轮询据此跳过时延外推、冻结播放光标。
    pub waiting_for_render: bool,
    pub target: Option<String>,
    pub base_sec: f64,
    pub position_sec: f64,
    /// 最近一次起播点（worker 按命令序解析，停止 / 暂停后保留）。
    pub play_start_sec: f64,
    pub duration_sec: f64,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamReferenceKind {
    SourceCurve,
    DefaultValue,
}

/// 原线（虚线）的三态，供前端区分"没有"、"是旧的"、"是当前布局的"。
///
/// 【为什么不能复用 analysis_pending】那个布尔回答的是"重组装还没跑完吗"，
/// 而 RC-3 之后后端有三态：真的没有原线（Absent）、手上这条是**上一份布局**
/// 装的（Stale，可画可渲染，但必须被下一轮组装替换）、以及当前布局的
/// （Ready）。前两态在"待组装"里混成同一个 true，前端于是只能二选一：
/// 要么把"没有"画成旧线，要么把"旧线"画成新线。三态让两种降级各自可辨。
///
/// 【为什么只有 pitch 带它】原线是音高专用的概念；dyn 的基线由它自己的
/// dyn_orig_key 溯源，其余参数的"虚线"是处理器默认值，不存在"旧的"这回事。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamOrigState {
    /// 这条根还没有任何原线数据 —— 前端画空。
    Absent,
    /// 曲线描述的是上一份布局：照常画（降透明度）、照常渲染。
    Stale,
    /// 曲线与当前布局一致。
    Ready,
}

impl From<crate::state::OriginalPitchState> for ParamOrigState {
    fn from(state: crate::state::OriginalPitchState) -> Self {
        match state {
            crate::state::OriginalPitchState::Absent => ParamOrigState::Absent,
            crate::state::OriginalPitchState::Ready => ParamOrigState::Ready,
            crate::state::OriginalPitchState::Stale { .. } => ParamOrigState::Stale,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct ParamFramesPayload {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geometry_signature: Option<String>,
    pub ok: bool,
    pub root_track_id: String,
    pub param: String,
    pub frame_period_ms: f64,
    pub start_frame: u32,
    pub orig: Vec<f32>,
    pub edit: Vec<f32>,
    /// 与 `orig`/`edit` 逐帧对齐的显式编辑位图（PFB2/JSON 都携带）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edited: Vec<bool>,
    #[serde(default)]
    pub authority_revision: u64,
    #[serde(default)]
    pub baseline_revision: u64,
    #[serde(default)]
    pub geometry_revision: u64,
    /// 二进制编码的曲线数据（请求带 `binary=true` 时返回）。
    ///
    /// 协议见 `commands/params.rs::encode_param_frames_binary`，与前端
    /// `paramFramesBinaryCodec.ts` 配套。启用时 `orig`/`edit` 为空。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binary: Option<String>,
    pub reference_kind: ParamReferenceKind,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub analysis_pending: Option<bool>,

    /// 原线三态（仅 pitch 携带；见 [ParamOrigState]）。
    ///
    /// 【为什么它与 analysis_pending 并存】后者是"重组装还没跑完"的**过程**读数，
    /// 前者是"手上这条属于哪份布局"的**结论**。前端要用两条不同的降级：Stale
    /// 降透明度照常画，Absent 画空。缺省（旧后端 / 非 pitch）按 Ready 处理。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub orig_state: Option<ParamOrigState>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub analysis_progress: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub pitch_edit_user_modified: Option<bool>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub pitch_edit_backend_available: Option<bool>,

    /// 动态（DYN）的「未画」位图（仅请求带 `with_sentinel=true` 时返回）。
    ///
    /// `true` = 该帧没有用户数据（哨兵 / 曲线缺失），`edit` 里是解析后的基线值。
    /// 批量操作（平滑/量化/平均/拖拽/复制粘贴）写回时据此把未画帧**原样写回
    /// 哨兵**，避免把"沿用原声"物化成显式目标电平（基线重分析后不再跟随）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edit_sentinel: Option<Vec<bool>>,

    /// 本次返回的 `orig`（DYN 原声基线）**所依据的 clip 几何**的溯源键
    /// （`build_root_dyn_key`；仅 `param == "dyn"` 且全量缓存命中时有值）。
    ///
    /// 【为什么前端需要它】拖拽期间 clip 几何只在**前端 Redux** 里乐观变化，后端
    /// 侧几何被冻结，因此这段时间返回的基线一律是"按下之前"的几何。参数编辑器
    /// 需要在本地把这份基线搬到新位置（见 `loudnessGeometryWarp`）。而"什么时候
    /// 该停止搬运"不能靠取数序号猜（提交会先 `checkpointHistory` 递增
    /// `paramsEpoch`，早于后端写入，序号水位必然错拍），只能靠**事实**：
    /// 键变了 ⇔ 这份基线反映的几何变了。于是撤下映射与快照落地可以落在同一个
    /// 渲染里，从结构上消除"松手闪一下"。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dyn_orig_key: Option<String>,

    /// 请求的 `frame_count` 被服务端上限**截断**了（返回的采样点比要的少）。
    ///
    /// 【为什么要有这个读数】后端必须有一道上限（一个 `u32` 满值的 `frame_count`
    /// 会让三个输出 Vec 按它预分配 ≈ 50 GB，分配失败即进程 abort）。但"被截断"与
    /// "这段真的没有数据"在回包里长得一模一样：两者都是"返回的点数少于我要的"。
    /// 前端据此就知道该缩小窗口 / 放大 stride，而不是把缺的那段当成静音画出来。
    #[serde(default, skip_serializing_if = "is_false")]
    pub truncated: bool,
}

/// `skip_serializing_if` 的谓词：`false` 不打进 JSON（与"旧后端不带该字段"同义）。
fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct StaticParamValuePayload {
    pub ok: bool,
    pub root_track_id: String,
    pub param: String,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct ProcessAudioPayload {
    pub ok: bool,
    pub audio: Option<ProcessedAudio>,
    pub feature: Option<AudioFeature>,
    pub timeline: Option<TimelineStatePayload>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct ProcessedAudio {
    pub path: String,
    pub sample_rate: u32,
    pub duration_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct AudioFeature {
    pub mel_shape: Option<Vec<u32>>,
    pub f0_frames: Option<u32>,
    pub segment_count: Option<u32>,
    pub segments_preview: Option<Vec<Vec<f32>>>,
    pub waveform_preview: Option<Vec<f32>>,
    pub pitch_range: Option<PitchRange>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct SynthesizePayload {
    pub ok: bool,
    pub sample_rate: u32,
    pub num_samples: u32,
    pub duration_sec: f64,
}

/// 假立体声扫描的逐 Take 明细。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct FakeStereoScanEntry {
    pub clip_id: String,
    pub take_id: String,
    pub name: String,
    /// 判定原因：`mono` / `fakeStereo` / `trueStereo` / `pending` /
    /// `policyOff` / `forcedMono` / `noSource`（见 `channel_policy::ChannelScanOutcome`）。
    pub verdict: String,
    /// 本次实际写入的声道模式（`None` = 未改动）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub applied_mode: Option<i32>,
    /// 判定为真立体声时的诊断证据：超差样本占比。
    ///
    /// 只有 `trueStereo` 才有值。`0.0001` 表示万分之一的样本超差（很可能只是
    /// 编解码残留，放宽容差就能折叠）；`0.4` 表示四成样本超差（确实是立体声）。
    /// 这是用户决定要不要调容差的唯一依据 —— 比一句"不是假立体声"有用得多。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub violating_ratio: Option<f64>,
    /// 判定为真立体声时观测到的最大绝对差（满幅为 1）。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_diff: Option<f32>,
}

/// 假立体声扫描结果。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct FakeStereoScanPayload {
    pub ok: bool,
    /// 被检查的 Take 数。
    pub scanned: usize,
    /// 实际被折叠为单声道的 Take 数（`dry_run` 时为"将会被折叠"的数量）。
    pub converted: usize,
    /// 本次**没能得出结论**的 Take 数（源缺失 / 不可解码 / 覆盖不完整）。
    ///
    /// 与"单声道、无事可做"严格区分：这些 Take 记着"待重试"，下次打开工程会
    /// 自动再判一次。
    pub pending: usize,
    pub entries: Vec<FakeStereoScanEntry>,
    /// 待重试的源文件路径（去重），供 UI 提示"这些文件这次没读到"。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pending_files: Option<Vec<String>>,
    /// 候选筛选的去向统计。`scanned == 0` 时用它解释**为什么**一个候选都没有。
    pub eligibility: FakeStereoScanEligibility,
}

/// 候选筛选的去向统计（后端 `channel_scan::ScanEligibility`）。
///
/// "0 个 Take" 有几种完全不同的成因：选区与后端对不上、选中的 Clip 确实没有
/// 音频源、全都已被用户显式设置过声道模式。没有这份统计，它们在界面上长得
/// 一模一样，用户只能看到"这个功能什么都不做"。
#[derive(Debug, Clone, Copy, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub struct FakeStereoScanEligibility {
    /// 工程里的 Clip 总数（不受选区筛选影响）。
    pub project_clips: usize,
    /// 命中筛选条件的 Clip 数。
    pub matched_clips: usize,
    /// 这些 Clip 里被检查的 Take 总数。
    pub takes_seen: usize,
    /// 因没有音频源而跳过。
    pub skipped_no_source: usize,
    /// 因用户已显式设置过声道模式而跳过（只有自动扫描会跳过）。
    pub skipped_user_seal: usize,
    /// 带着用户设置、但被这次显式命令纳入判定的 Take 数。
    pub overrode_user_seal: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 假立体声扫描载荷的**线上字段名**是前后端的硬契约，必须钉死。
    ///
    /// 教训：这两个结构带 `rename_all = "snake_case"`，而前端曾按 camelCase 读
    /// （`eligibility.matchedClips`）。字段名对不上时读到的是 `undefined`，
    /// 再被 `?? 0` 兜成 0 —— **界面会把"原因未知"显示成"选中的音频块找不到"**，
    /// 一句听起来像用户操作有误、实际完全虚假的话。这类错误没有任何编译期
    /// 信号，只能靠这里断言真实 JSON 键名。
    #[test]
    fn fake_stereo_scan_payload_wire_keys_are_pinned() {
        let payload = FakeStereoScanPayload {
            ok: true,
            scanned: 3,
            converted: 1,
            pending: 2,
            entries: vec![FakeStereoScanEntry {
                clip_id: "c1".into(),
                take_id: "t1".into(),
                name: "V".into(),
                verdict: "trueStereo".into(),
                applied_mode: Some(2),
                violating_ratio: Some(0.5),
                max_abs_diff: Some(0.1),
            }],
            pending_files: Some(vec!["a.wav".into()]),
            eligibility: FakeStereoScanEligibility {
                project_clips: 2,
                matched_clips: 1,
                takes_seen: 3,
                skipped_no_source: 1,
                skipped_user_seal: 1,
                overrode_user_seal: 0,
            },
        };
        let value = serde_json::to_value(&payload).expect("serialize");

        // 顶层：前端读 `scanned` / `converted` / `pending` / `pending_files`。
        for key in [
            "ok",
            "scanned",
            "converted",
            "pending",
            "entries",
            "pending_files",
            "eligibility",
        ] {
            assert!(value.get(key).is_some(), "载荷必须带 `{key}` 键");
        }
        assert_eq!(value["scanned"], serde_json::json!(3));
        assert_eq!(value["pending_files"], serde_json::json!(["a.wav"]));

        // 逐条明细：前端读 `max_abs_diff` / `applied_mode`（snake_case！）。
        let entry = &value["entries"][0];
        for key in [
            "clip_id",
            "take_id",
            "name",
            "verdict",
            "applied_mode",
            "violating_ratio",
            "max_abs_diff",
        ] {
            assert!(entry.get(key).is_some(), "明细必须带 `{key}` 键");
        }

        // 去向统计：前端读 `matched_clips` / `takes_seen` / `skipped_*`。
        let eligibility = &value["eligibility"];
        for key in [
            "project_clips",
            "matched_clips",
            "takes_seen",
            "skipped_no_source",
            "skipped_user_seal",
            "overrode_user_seal",
        ] {
            assert!(eligibility.get(key).is_some(), "统计必须带 `{key}` 键");
        }
    }
}
