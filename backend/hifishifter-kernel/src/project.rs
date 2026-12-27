use crate::state::{SynthPipelineKind, TimelineState};
use crate::time_stretch::UserStretchAlgorithm;
use crate::unicode_path::{
    normalize_relative_path, normalize_relative_path_nfd, normalize_text_nfc, normalize_text_nfd,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Component;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct CustomScale {
    pub id: String,
    pub name: String,
    pub notes: Vec<u8>,
}

impl CustomScale {
    pub fn normalized(&self) -> Self {
        let mut unique = std::collections::BTreeSet::new();
        for n in &self.notes {
            unique.insert(n % 12);
        }
        let mut notes: Vec<u8> = unique.into_iter().collect();
        if notes.is_empty() {
            notes = vec![0, 2, 4, 5, 7, 9, 11];
        }
        Self {
            id: if self.id.trim().is_empty() {
                "custom".to_string()
            } else {
                self.id.trim().to_string()
            },
            name: if self.name.trim().is_empty() {
                "Custom Scale".to_string()
            } else {
                self.name.trim().to_string()
            },
            notes,
        }
    }
}

// ─── 媒体注册表 ────────────────────────────────────────────────────────────────

/// 工程媒体文件注册表条目，用于追踪音频文件的路径和完整性。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MediaEntry {
    /// 唯一标识符。
    pub id: String,
    /// 导入时的原始绝对路径。
    pub original_path: String,
    /// 相对于工程文件的相对路径（保存时写入）。
    pub relative_path: String,
    /// 文件内容的 SHA-256 哈希，用于完整性校验。
    pub sha256: [u8; 32],
}

// ─── 合成配置 ──────────────────────────────────────────────────────────────────

/// 工程级合成配置。
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SynthConfig {
    /// 工程默认合成管线，`None` 时由 Track 的 `pitch_analysis_algo` 决定。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_pipeline: Option<SynthPipelineKind>,
    /// 工程级外部时间拉伸算法覆盖；`None` 表示继承全局默认值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stretch_algorithm_override: Option<UserStretchAlgorithm>,
    /// 工程级 HiFiGAN mel-stretch 开关覆盖；`None` 表示继承全局默认值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hifigan_mel_stretch_override: Option<bool>,
}

impl SynthConfig {
    fn is_default(&self) -> bool {
        self.default_pipeline.is_none()
            && self.stretch_algorithm_override.is_none()
            && self.hifigan_mel_stretch_override.is_none()
    }
}

// ─── 工程文件 ──────────────────────────────────────────────────────────────────

/// 当前程序读写的最新工程文件版本号。
///
/// 打开工程时若文件版本高于该值，必须先经用户确认后才能尝试加载。
///
/// v4：Clip Take 结构（`takes` + `active_take_id`）、`Clip.loop_enabled`
/// （Loop / 循环源属性）与 `Clip.snap_offset_sec`。v3 及更早的扁平 Clip
/// 打开时迁移为单 Take，并按"为新的音频块启用循环"设置补齐 Loop
/// （见 open_project）。
///
/// v5：`ClipTake` 新增 `channel_mode`（声道模式，0..=4 对齐 REAPER
/// CHANMODE）与 `source_channels`（源声道数）。旧工程反序列化时
/// `channel_mode` 缺省为 0（正常）、`source_channels` 缺省为 None，
/// `finalize_timeline_for_session` 阶段对越界值规范化 —— 无需数据搬移。
///
/// v5 同期还加入了记事本字段：`notes_markdown`（正文）与 `notebook_assets`
/// （附件登记表 —— 图片与 HiFiShifter 剪贴板载荷，字节以 base64 **内嵌在
/// 工程文件里**，因此工程自包含：拷走/分享/打包都不会丢图）。两者都带
/// `serde(default)`，缺省为空，旧文件照常打开。
/// 当前工程文件格式版本。
///
/// v7：参数块改为“Take 源域编辑集 + 派生视图”。
///
/// v8 有两件事同时落定：
/// 1. 增益三层归一。v7 及更早的工程只有一个增益（存在 take 上），打开时
///    一次性提升到 item 层；v8 起 normalize_takes 不再做层间搬移。
/// 2. Take 级 MIDI 内容（`ClipTake.midi_take`）成为权威；旧
///    `midi_note_data` 降为 `role=PitchReference` 的兼容镜像。加载时自动
///    把旧音高参考块迁移成 `MidiTakeData{ role: PitchReference }`，因此旧工程
///    的听感/渲染行为不变。
///
/// 【为什么 v7 不保留兼容分支】开发版从未分发给终端用户；旧的绝对帧块、
/// 合并意图与切分/伸缩记录全部删除。旧工程里的这些字段被 serde 忽略，
/// 块编辑从空集开始。
pub const CURRENT_PROJECT_FILE_VERSION: u32 = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ProjectFile {
    pub version: u32,
    pub name: String,
    /// 用户笔记；为空时省略（旧版本已容忍缺省，且空内容无可丢失信息）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub notes_markdown: String,
    /// 记事本附件登记表：图片与剪贴板载荷，**字节（base64）内嵌在这里**。
    ///
    /// 用 `BTreeMap` 而非 `HashMap`：序列化顺序稳定，工程文件在不同次保存
    /// 之间可二进制比对。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub notebook_assets: BTreeMap<String, crate::notebook_assets::NotebookAsset>,
    pub timeline: TimelineState,
    /// 工程的基础音乐参数（基准音阶/拍号/网格）始终序列化。
    /// 这些参数定义工程的语义身份，不能依赖"缺省 = 默认值"的隐式规则：
    /// 一旦未来版本调整默认值，历史文件将静默改变含义，且不利于跨版本兼容与维护。
    #[serde(default = "default_base_scale")]
    pub base_scale: String,
    #[serde(default = "default_beats_per_bar")]
    pub beats_per_bar: u32,
    /// 工程基准拍号分母（v2 新增，旧工程反序列化时默认 4）。
    #[serde(default = "default_time_signature_denominator")]
    pub time_signature_denominator: u32,
    #[serde(default = "default_grid_size")]
    pub grid_size: String,
    #[serde(default)]
    pub use_custom_scale: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_scale: Option<CustomScale>,
    /// 媒体文件注册表（v2 新增，旧工程反序列化时默认为空）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_registry: Vec<MediaEntry>,
    /// 工程级合成配置（v2 新增，旧工程反序列化时使用默认值）。
    #[serde(default, skip_serializing_if = "SynthConfig::is_default")]
    pub synth_config: SynthConfig,
    /// 保存本工程时是否一并写出 UNDO 操作记录数据。
    ///
    /// 这是**工程级**开关（与「新建工程默认值」的全局设置相互独立）：
    /// 只影响保存，打开工程时总是尝试读取 UNDO 数据。缺省（旧文件没有该
    /// 字段）= 不写出，与全局「新建工程默认值」一致（默认关闭）。
    #[serde(default)]
    pub save_undo_history: bool,
}

impl ProjectFile {
    pub fn new(
        name: String,
        timeline: TimelineState,
        base_scale: String,
        beats_per_bar: u32,
        time_signature_denominator: u32,
        grid_size: String,
    ) -> Self {
        Self {
            version: CURRENT_PROJECT_FILE_VERSION,
            name,
            notes_markdown: String::new(),
            notebook_assets: BTreeMap::new(),
            timeline,
            base_scale,
            beats_per_bar,
            time_signature_denominator,
            grid_size,
            use_custom_scale: false,
            custom_scale: None,
            media_registry: Vec::new(),
            synth_config: SynthConfig::default(),
            save_undo_history: false,
        }
    }
}

pub fn default_base_scale() -> String {
    "C".to_string()
}

fn default_beats_per_bar() -> u32 {
    4
}

fn default_time_signature_denominator() -> u32 {
    4
}

fn default_grid_size() -> String {
    "1/4".to_string()
}

// ─── 序列化 / 反序列化 ─────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct ProjectFileVersionProbe {
    #[serde(default)]
    version: Option<u32>,
}

/// 只读取工程文件头部的版本号，不解析完整时间轴。
///
/// 即使未来版本的工程文件因结构变化而无法完整反序列化，打开工程时也能
/// 先依据版本号向用户发出“可能不兼容”的警告。
pub fn read_project_file_version(bytes: &[u8]) -> Option<u32> {
    if let Ok(probe) = rmp_serde::from_slice::<ProjectFileVersionProbe>(bytes) {
        if probe.version.is_some() {
            return probe.version;
        }
    }
    serde_json::from_slice::<ProjectFileVersionProbe>(bytes)
        .ok()
        .and_then(|probe| probe.version)
}

/// Counts describing what the load-boundary migration changed in a project.
///
/// Serialized into `normalization_receipts` so the numbers an agent reads
/// explain the warning difference between the file and the normalized
/// timeline (R2-05).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct LoadMigrationReport {
    pub cleared_legacy_dense_pitch_edit_curves: usize,
    pub removed_legacy_curve_aliases: usize,
    pub removed_orphan_param_blocks: usize,
    pub retained_param_blocks: usize,
    pub migrated_legacy_gain_layers: usize,
    pub enabled_legacy_breath_separation_tracks: usize,
    pub repaired_source_windows: usize,
}

impl LoadMigrationReport {
    /// True when any load-boundary migration changed the timeline.
    pub fn changed_anything(&self) -> bool {
        self.cleared_legacy_dense_pitch_edit_curves > 0
            || self.removed_legacy_curve_aliases > 0
            || self.removed_orphan_param_blocks > 0
            || self.migrated_legacy_gain_layers > 0
            || self.enabled_legacy_breath_separation_tracks > 0
            || self.repaired_source_windows > 0
    }
}

/// 所有磁盘形态共用的加载迁移。
///
/// JSON 与 MessagePack 两条分支必须走同一套规则，否则同一种旧工程会因为保存
/// 格式不同而表现不一致。
fn apply_load_migrations(mut pf: ProjectFile) -> (ProjectFile, LoadMigrationReport) {
    let mut report = LoadMigrationReport::default();
    let blocks_before: usize = pf
        .timeline
        .params_by_root_track
        .values()
        .map(|entry| entry.param_block_edits.blocks.len())
        .sum();
    // 【顺序红线】normalize_clip_takes() 必须发生在任何
    // sync_clip_takes_from_flat() 之前。
    //
    // Clip 上的媒体字段（source_path / duration_* / loop_enabled / channel_mode…）
    // 是 active take 的**内存投影**，用 #[serde(skip_serializing)] 省略。
    // 刚从磁盘反序列化时它们全是 None；而 v7 及更早的工程把媒体只存在 takes
    // 里。先 sync 会把空投影写回 Take，抹掉 source_path、时长、Loop、声道模式，
    // 于是打开旧工程后每条 Clip 都变成"没有音频源"的无源占位 —— 界面再把它
    // 误报成"正在等待宿主完成音频分配"。
    //
    // 正确方向永远是 Take → Clip：先 normalize 物化投影，再让后续迁移读 Take。
    pf.timeline.normalize_clip_takes();
    // v8 一次性迁移：旧工程的"唯一那层增益"住在 take 上，而 v8 起旋钮编辑
    // item 层。只在这里搬一次，normalize_takes / pack / duplicate 不再搬层。
    // 必须放在 normalize 之后：v4 之前的扁平工程还没有 takes，normalize 会先
    // 由 Clip 投影物化出单 Take，迁移才看得见那个增益。
    if pf.version < 8 {
        for clip in &mut pf.timeline.clips {
            if clip.migrate_legacy_gain_split() {
                report.migrated_legacy_gain_layers += 1;
            }
        }
    }
    let aliases_before = legacy_curve_alias_count(&pf.timeline);
    pf.timeline.migrate_legacy_common_param_curves();
    report.removed_legacy_curve_aliases =
        aliases_before.saturating_sub(legacy_curve_alias_count(&pf.timeline));
    // 旧 dense 格式（pitch_edit 是 pitch_orig 的整条副本）只在这里归零一次；
    // 读路径 `ensure_params_for_root` 不再按值归一化（那会把 VocalShifter 导入
    // 的合法目标线清零）。
    let cleared_dense = pf.timeline.migrate_legacy_dense_pitch_edit();
    report.cleared_legacy_dense_pitch_edit_curves = cleared_dense;
    if cleared_dense > 0 {
        log::info!(
            "[migrate] cleared {cleared_dense} legacy dense pitch_edit curve(s) to the 0 sentinel"
        );
    }
    report.enabled_legacy_breath_separation_tracks =
        pf.timeline.migrate_legacy_breath_separation(pf.version);
    pf.timeline.restore_derived_clip_fields();
    /*
     * 一次性修复**已经落盘**的、没有合法解释的源窗口与循环周期。
     *
     * 覆盖三种状态（判据全在 `Clip::normalize_source_window`）：
     * - 跨度塌成零（所有回绕 / 平铺数学的周期归零）；
     * - Loop 窗口**内翻**（`source_end < source_start`，回绕方向整体反向）；
     * - `loop_period_sec` 退化到比一帧还小。
     *
     * 【为什么必须在 sync_clip_takes_from_flat 之前】那一步把 Clip 的投影写回
     * Take；先修 Clip 才能让修好的值一起投影过去。顺序反了会白修一次。
     *
     * 【为什么要在加载时做】这三种状态都是"拖一下就整窗卡死"的周期来源，而且已经
     * 被写进了用户工程。只在前端 Slip 与写入路径上加闸，修不了历史数据。
     */
    let repaired_windows = pf.timeline.normalize_clip_source_windows();
    report.repaired_source_windows = repaired_windows;
    if repaired_windows > 0 {
        log::warn!(
            "[migrate] repaired {repaired_windows} degenerate clip source window(s) \
             (collapsed span, inside-out loop window, or sub-frame loop period)"
        );
    }
    pf.timeline.sync_clip_takes_from_flat();
    let blocks_after: usize = pf
        .timeline
        .params_by_root_track
        .values()
        .map(|entry| entry.param_block_edits.blocks.len())
        .sum();
    report.removed_orphan_param_blocks = blocks_before.saturating_sub(blocks_after);
    report.retained_param_blocks = blocks_after;
    (pf, report)
}

/// 从字节流加载工程文件，自动检测格式。
///
/// 优先尝试 MessagePack 格式（v3），失败后 fallback 到 JSON（v1/v2 兼容）。
pub fn load_project_file(bytes: &[u8]) -> Result<ProjectFile, String> {
    load_project_file_with_report(bytes).map(|(pf, _)| pf)
}

/// Like [`load_project_file`] but also returns the load-boundary migration
/// report (see [`LoadMigrationReport`]).
pub fn load_project_file_with_report(
    bytes: &[u8],
) -> Result<(ProjectFile, LoadMigrationReport), String> {
    // 先尝试 MessagePack（新格式）
    if let Ok(pf) = rmp_serde::from_slice::<ProjectFile>(bytes) {
        return Ok(apply_load_migrations(pf));
    }
    // fallback：JSON（兼容旧工程文件）
    serde_json::from_slice(bytes)
        .map_err(|e| format!("无法解析工程文件: {}", e))
        .map(apply_load_migrations)
}

pub fn is_json_project_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("json"))
        .unwrap_or(false)
}

pub fn serialize_project_file_for_path(pf: &ProjectFile, path: &Path) -> Result<Vec<u8>, String> {
    if is_json_project_path(path) {
        // 当用户选择 .json 后缀时，按 JSON 文本保存工程。
        // 使用紧凑输出：工程文件以可移植/可读为主，不承担人工编辑的排版职责，
        // pretty-printing 会给长参数曲线文件带来成倍的缩进开销。
        return serde_json::to_vec(pf).map_err(|e| e.to_string());
    }
    rmp_serde::to_vec_named(pf).map_err(|e| e.to_string())
}

// ─── 路径处理 ──────────────────────────────────────────────────────────────────

pub fn project_name_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Untitled")
        .to_string()
}

/// Strip a Windows verbatim prefix so a canonical path and a display path
/// compare by the same components (`\\?\D:\a` and `D:\a` are the same path).
fn comparable_path(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path.to_path_buf()
}

fn compute_relative_source_path(source_path: &Path, project_path: &Path) -> Option<String> {
    // The source path may be a canonical path (verbatim on Windows) while the
    // project path is a display path (or vice versa). Normalise both sides so
    // the common prefix is comparable.
    let source_path = comparable_path(source_path);
    let project_path = comparable_path(project_path);
    let source_path = source_path.as_path();
    let project_path = project_path.as_path();
    let project_dir = project_path.parent().unwrap_or_else(|| Path::new("."));
    let base_dir_abs = if project_dir.is_absolute() {
        project_dir.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(project_dir)
    };
    let source_abs = if source_path.is_absolute() {
        source_path.to_path_buf()
    } else {
        base_dir_abs.join(source_path)
    };

    let base_components: Vec<Component<'_>> = base_dir_abs.components().collect();
    let source_components: Vec<Component<'_>> = source_abs.components().collect();

    let mut common = 0usize;
    while common < base_components.len()
        && common < source_components.len()
        && base_components[common] == source_components[common]
    {
        common += 1;
    }

    if common == 0 {
        return None;
    }

    let mut rel_parts: Vec<String> = Vec::new();

    for comp in &base_components[common..] {
        if matches!(comp, Component::Normal(_)) {
            rel_parts.push("..".to_string());
        }
    }

    for comp in &source_components[common..] {
        match comp {
            Component::Normal(part) => rel_parts.push(part.to_string_lossy().to_string()),
            Component::ParentDir => rel_parts.push("..".to_string()),
            Component::CurDir => {}
            _ => {}
        }
    }

    if rel_parts.is_empty() {
        return None;
    }

    Some(normalize_relative_path(&rel_parts.join("/")))
}

pub fn prepare_source_paths_for_save(mut tl: TimelineState, project_path: &Path) -> TimelineState {
    tl.sync_clip_takes_from_flat();
    for c in tl.clips.iter_mut() {
        for take in &mut c.takes {
            if let Some(sp) = take.source_path.clone() {
                let trimmed = sp.trim();
                if trimmed.is_empty() {
                    take.source_path_relative = None;
                } else {
                    let p = PathBuf::from(trimmed);
                    if p.is_absolute() {
                        take.source_path_relative = compute_relative_source_path(&p, project_path);
                    } else {
                        take.source_path_relative = Some(normalize_relative_path(trimmed));
                    }
                }
            } else {
                take.source_path_relative = None;
            }
        }
        // active take 的内存投影与磁盘数据保持一致。
        let active_take = c
            .active_take_id
            .as_deref()
            .and_then(|id| c.takes.iter().find(|t| t.id == id))
            .or_else(|| c.takes.first())
            .cloned();
        if let Some(take) = active_take {
            take.apply_to_clip(c);
        }
    }
    tl
}

fn curve_is_all_zero(curve: &[f32]) -> bool {
    curve.iter().all(|value| *value == 0.0)
}

/// 保存工程文件前的专门精简处理。
///
/// 与内存中的运行时 `TimelineState` 不同，落盘数据采用如下策略：
/// - 基础/语义参数（音准曲线之外的用户配置）一律原样序列化，确保自描述性
///   与跨版本兼容（见 `Track` / `Clip` / `ProjectFile` 上的 serde 注解）。
/// - 纯缓存/派生数据置空后仍以 `null`/空值落盘（字段保持存在，兼容旧版本
///   反序列化要求字段必须存在），内容由现有分析/波形管线重新生成：
///   - `waveform_preview`：波形预览缓存（前端另有 mipmap 二进制缓存）。
///   - `pitch_edit` / `pitch_orig` 的冗余副本：未编辑时二者相同，只保留 orig；
///     已编辑时 orig 仍可能作为未编辑帧的基线，因此按需保留。
///   - `tension_orig`：从未参与渲染，属于历史遗留字段。
///   - 全零曲线与空 `extra_curves`：与反序列化后的默认值语义完全一致。
///   - `project_scale_notes`：可由 `base_scale` / `custom_scale` / tempo map 重建。
pub fn prepare_timeline_for_project_save(
    mut tl: TimelineState,
    project_path: &Path,
) -> TimelineState {
    tl.sync_clip_takes_from_flat();
    for clip in &mut tl.clips {
        for take in &mut clip.takes {
            // 保存前把权威 MIDI 内容写成旧版本可读镜像：音高参考仍可被旧
            // 版本打开；普通 MIDI Take 的镜像为空（旧版本看到空片段，而不是
            // 一条错误的音高覆盖）。
            take.normalize_midi_take();
            take.waveform_preview = None;
            // 保证保存的工程中携带用于后续哈希匹配的内容指纹。
            // 已持久化或运行时刚更新的值保持不变；旧工程没有指纹时按当前
            // 磁盘文件补算一次，文件缺失则继续保持 None。
            if take.source_file_fingerprint.is_none() {
                if let Some(source_path) = take.source_path.as_deref().map(str::trim) {
                    if !source_path.is_empty() {
                        take.source_file_fingerprint =
                            crate::audio_utils::compute_file_fingerprint(Path::new(source_path));
                    }
                }
            }
        }
        let active_take = clip
            .active_take_id
            .as_deref()
            .and_then(|id| clip.takes.iter().find(|t| t.id == id))
            .or_else(|| clip.takes.first())
            .cloned();
        if let Some(take) = active_take {
            take.apply_to_clip(clip);
        }
        // 注意：duration_sec / duration_frames / source_sample_rate 是基础媒体信息，
        // 始终原样序列化（不省略），以免旧版本读取时缺少必需字段。
        if let Some(curves) = clip.extra_curves.as_mut() {
            curves.retain(|_, curve| !curve.is_empty());
            if curves.is_empty() {
                clip.extra_curves = None;
            }
        }
        if let Some(params) = clip.extra_params.as_mut() {
            if params.is_empty() {
                clip.extra_params = None;
            }
        }
    }

    for params in tl.params_by_root_track.values_mut() {
        // 派生视图不是权威，保存前必须清空；打开工程后按编辑集重建。
        params.param_block_view = None;
        if params.pitch_edit_user_modified {
            // 用户只编辑了部分帧时，orig 仍是未编辑帧的显示/导出基线，保留；
            // 全零 orig 没有信息量，直接省略。
            if curve_is_all_zero(&params.pitch_orig) {
                params.pitch_orig.clear();
            }
            if curve_is_all_zero(&params.pitch_edit) {
                params.pitch_edit.clear();
            }
        } else {
            // 未编辑时 pitch_edit 只是 pitch_orig 的同步副本，落盘一份即可。
            params.pitch_edit.clear();
            if curve_is_all_zero(&params.pitch_orig) {
                params.pitch_orig.clear();
            }
        }

        // tension_orig 目前没有任何读取路径写入非零数据，且渲染只消费
        // extra_curves / tension_edit；落盘时始终省略。
        params.tension_orig.clear();
        if curve_is_all_zero(&params.tension_edit) {
            params.tension_edit.clear();
        }

        // 空曲线与缺失 key 语义相同（都取参数默认值）。
        params.extra_curves.retain(|_, curve| !curve.is_empty());
    }
    // 精简后没有任何用户数据的 root-track 参数记录直接删除；
    // 打开工程时会按需用 ensure_params_for_root 重新创建。
    tl.params_by_root_track
        .retain(|_, params| !params.is_empty_project_data());

    // project_scale_notes 是 base_scale / custom_scale / tempo map 的派生缓存，
    // 打开工程时会重新计算（见 open_project 中的 effective_scale_notes）。
    tl.project_scale_notes.clear();

    prepare_source_paths_for_save(tl, project_path)
}

pub fn resolve_source_paths_on_open(
    mut tl: TimelineState,
    project_path: &Path,
) -> (TimelineState, Vec<String>) {
    let dir = project_path.parent().unwrap_or_else(|| Path::new("."));
    let mut missing_files = std::collections::BTreeSet::new();

    for c in tl.clips.iter_mut() {
        for take in &mut c.takes {
            let source_path_raw = take
                .source_path
                .as_ref()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty());
            let source_path_relative_raw = take
                .source_path_relative
                .as_ref()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty());

            let mut resolved_absolute: Option<String> = None;
            let mut missing_display_abs: Option<String> = None;

            // Prefer media packaged with this copy over a still-existing temporary original.
            if let Some(rel) = source_path_relative_raw.as_deref() {
                let local = Path::new(rel);
                if local.components().all(|c| {
                    matches!(
                        c,
                        std::path::Component::Normal(_) | std::path::Component::CurDir
                    )
                }) {
                    for candidate in [
                        dir.join(local),
                        dir.join(normalize_relative_path(rel)),
                        dir.join(normalize_relative_path_nfd(rel)),
                    ] {
                        if candidate.is_file() {
                            take.source_path_relative = candidate
                                .strip_prefix(dir)
                                .ok()
                                .map(|v| v.to_string_lossy().replace('\\', "/"));
                            resolved_absolute = Some(candidate.to_string_lossy().into_owned());
                            break;
                        }
                    }
                }
            }
            if let Some(sp) = source_path_raw
                .as_ref()
                .filter(|_| resolved_absolute.is_none())
            {
                // 历史绝对路径的**读时**重映射：布局迁移（见 `crate::app_paths_migrate`）
                // 把 `imported_media` 之类的素材搬走后，旧工程里的绝对路径会指向不存在的
                // 旧根。只映射 app_paths 认识的旧根（用户自己的素材路径一个字都不动），
                // 且映射后的文件必须真的存在 —— 否则保持原路径，走既有"缺失文件"流程。
                // 这里**不写回**：用户下次保存工程时路径自然更新。
                let p = crate::app_paths::remap_legacy_app_path(sp)
                    .unwrap_or_else(|| PathBuf::from(sp));
                if p.is_absolute() {
                    let p_text = p.to_string_lossy().to_string();
                    let nfc = PathBuf::from(normalize_text_nfc(&p_text));
                    let nfd = PathBuf::from(normalize_text_nfd(&p_text));
                    if p.exists() {
                        resolved_absolute = Some(p_text);
                    } else if nfc.exists() {
                        resolved_absolute = Some(nfc.to_string_lossy().to_string());
                    } else if nfd.exists() {
                        resolved_absolute = Some(nfd.to_string_lossy().to_string());
                    } else {
                        missing_display_abs = Some(p_text);
                    }
                }
            }

            if resolved_absolute.is_none() {
                if let Some(rel) = source_path_relative_raw.as_ref() {
                    let joined = dir.join(rel);
                    let nfc_rel = normalize_relative_path(rel);
                    let nfd_rel = normalize_relative_path_nfd(rel);
                    let nfc_joined = dir.join(&nfc_rel);
                    let nfd_joined = dir.join(&nfd_rel);
                    if joined.exists() {
                        resolved_absolute = Some(joined.to_string_lossy().to_string());
                    } else if nfc_joined.exists() {
                        resolved_absolute = Some(nfc_joined.to_string_lossy().to_string());
                        take.source_path_relative = Some(nfc_rel);
                    } else if nfd_joined.exists() {
                        resolved_absolute = Some(nfd_joined.to_string_lossy().to_string());
                        take.source_path_relative = Some(nfc_rel);
                    } else if missing_display_abs.is_none() {
                        missing_display_abs = Some(joined.to_string_lossy().to_string());
                    }
                }
            }

            if resolved_absolute.is_none() {
                if let Some(sp) = source_path_raw.as_ref() {
                    let p = PathBuf::from(sp);
                    if !p.is_absolute() {
                        let nfc_rel = normalize_relative_path(sp);
                        let nfd_rel = normalize_relative_path_nfd(sp);
                        let joined = dir.join(p);
                        let nfc_joined = dir.join(&nfc_rel);
                        let nfd_joined = dir.join(&nfd_rel);
                        if joined.exists() {
                            resolved_absolute = Some(joined.to_string_lossy().to_string());
                            take.source_path_relative = Some(nfc_rel);
                        } else if nfc_joined.exists() {
                            resolved_absolute = Some(nfc_joined.to_string_lossy().to_string());
                            take.source_path_relative = Some(nfc_rel);
                        } else if nfd_joined.exists() {
                            resolved_absolute = Some(nfd_joined.to_string_lossy().to_string());
                            take.source_path_relative = Some(nfc_rel);
                        } else if missing_display_abs.is_none() {
                            missing_display_abs = Some(joined.to_string_lossy().to_string());
                        }
                    }
                }
            }

            if let Some(found) = resolved_absolute {
                take.source_path = Some(found);
                if take.source_path_relative.is_none() {
                    take.source_path_relative = source_path_relative_raw;
                }
            } else if let Some(missing_abs) = missing_display_abs {
                take.source_path = Some(missing_abs.clone());
                if take.source_path_relative.is_none() {
                    take.source_path_relative = source_path_relative_raw;
                }
                missing_files.insert(missing_abs);
            }
        }
        // 把 active take 的解析结果物化到内存投影。
        let active_take = c
            .active_take_id
            .as_deref()
            .and_then(|id| c.takes.iter().find(|t| t.id == id))
            .or_else(|| c.takes.first())
            .cloned();
        if let Some(take) = active_take {
            take.apply_to_clip(c);
        }
    }

    (tl, missing_files.into_iter().collect())
}

/// 把**刚反序列化**出来的 `TimelineState` 整理成可投入会话使用的形态。
///
/// 磁盘形态（工程文件 / `-UNDO` 伴生文件）与运行时形态并不等价：
/// - `Clip` 上的媒体字段（`source_path` / `duration_frames` /
///   `source_sample_rate` / 内容指纹 / 波形预览…）是 active take 的**内存
///   投影**，以 `#[serde(skip_serializing)]` 省略，权威数据只在 `takes` 里；
/// - `source_file_mtime` / `source_file_size` 等运行时元数据是 `#[serde(skip)]`；
/// - `project_scale_notes`、空参数记录等派生/可重建数据在保存时会精简掉。
///
/// 因此任何「反序列化后直接用」的路径都必须走这里统一物化：**少了
/// `normalize_clip_takes()` 这一步，恢复出来的 Clip 就只有时间位置、没有
/// 音频**（典型症状：读取 `-UNDO` 后撤销，Clip 里的音频内容被清空）。
///
/// 工程打开与操作记录恢复共用此函数，避免两条恢复路径各自演化而漂移。
fn legacy_curve_alias_count(timeline: &crate::state::TimelineState) -> usize {
    fn count(curves: &std::collections::HashMap<String, Vec<f32>>) -> usize {
        ["hifigan_volume", "dyn_edit", "dyn_orig"]
            .iter()
            .filter(|key| curves.contains_key(**key))
            .count()
    }
    let mut total: usize = timeline
        .params_by_root_track
        .values()
        .map(|entry| count(&entry.extra_curves))
        .sum();
    for clip in &timeline.clips {
        if let Some(curves) = clip.extra_curves.as_ref() {
            total += count(curves);
        }
    }
    total
}

/// Counts describing what load-time normalization changed or preserved.
///
/// Saved as a receipt next to the normalized timeline so agents can tell why a
/// reopened project reports fewer validation warnings than the file did.
pub fn timeline_normalization_receipt(
    before: &crate::state::TimelineState,
    after: &crate::state::TimelineState,
) -> serde_json::Value {
    let blocks_before: usize = before
        .params_by_root_track
        .values()
        .map(|entry| entry.param_block_edits.blocks.len())
        .sum();
    let blocks_after: usize = after
        .params_by_root_track
        .values()
        .map(|entry| entry.param_block_edits.blocks.len())
        .sum();
    let aliases_before = legacy_curve_alias_count(before);
    let aliases_after = legacy_curve_alias_count(after);
    serde_json::json!({
        "kind": "timeline_normalization",
        "removed_legacy_curve_aliases": aliases_before.saturating_sub(aliases_after),
        "retained_legacy_curve_aliases": aliases_after,
        "removed_orphan_param_blocks": blocks_before.saturating_sub(blocks_after),
        "retained_param_blocks": blocks_after,
        "reason": if aliases_before > aliases_after || blocks_before > blocks_after {
            "load_boundary_cleanup"
        } else {
            "already_normalized"
        },
    })
}

/// Merge the load-boundary [`LoadMigrationReport`] with the finalize-boundary
/// receipt into the one receipt exposed through `normalization_receipts`.
///
/// `reason` is `load_boundary_cleanup` when any counter is non-zero and
/// `already_normalized` only when everything is zero.
pub fn load_boundary_migration_receipt(
    report: &LoadMigrationReport,
    normalization: &serde_json::Value,
) -> serde_json::Value {
    let count = |key: &str| -> usize {
        normalization
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize
    };
    let removed_legacy_curve_aliases =
        report.removed_legacy_curve_aliases + count("removed_legacy_curve_aliases");
    let removed_orphan_param_blocks =
        report.removed_orphan_param_blocks + count("removed_orphan_param_blocks");
    let retained_legacy_curve_aliases = count("retained_legacy_curve_aliases");
    let retained_param_blocks = count("retained_param_blocks");
    let changed = report.changed_anything()
        || removed_legacy_curve_aliases > 0
        || removed_orphan_param_blocks > 0;
    serde_json::json!({
        "kind": "load_boundary_migration",
        "reason": if changed {
            "load_boundary_cleanup"
        } else {
            "already_normalized"
        },
        "cleared_legacy_dense_pitch_edit_curves": report.cleared_legacy_dense_pitch_edit_curves,
        "removed_legacy_curve_aliases": removed_legacy_curve_aliases,
        "retained_legacy_curve_aliases": retained_legacy_curve_aliases,
        "removed_orphan_param_blocks": removed_orphan_param_blocks,
        "retained_param_blocks": retained_param_blocks,
        "migrated_legacy_gain_layers": report.migrated_legacy_gain_layers,
        "enabled_legacy_breath_separation_tracks": report.enabled_legacy_breath_separation_tracks,
        "repaired_source_windows": report.repaired_source_windows,
    })
}

/// Variant of [`finalize_timeline_for_session`] that also returns the
/// normalization receipt (see [`timeline_normalization_receipt`]).
pub fn finalize_timeline_for_session_with_receipt(
    timeline: crate::state::TimelineState,
    project_path: &Path,
    project_file_version: u32,
) -> (crate::state::TimelineState, Vec<String>, serde_json::Value) {
    let before = timeline.clone();
    let (after, missing) =
        finalize_timeline_for_session(timeline, project_path, project_file_version);
    let receipt = timeline_normalization_receipt(&before, &after);
    (after, missing, receipt)
}

pub fn finalize_timeline_for_session(
    timeline: crate::state::TimelineState,
    project_path: &Path,
    project_file_version: u32,
) -> (crate::state::TimelineState, Vec<String>) {
    let (mut tl, missing_files) = resolve_source_paths_on_open(timeline, project_path);

    // 旧工程兼容迁移（仅 v3 及更早）：source_end_sec == 0.0 曾表示"到源文件
    // 末尾"，新语义要求它是真实的结束时间，此处自动修正为 duration_sec 或
    // length_sec。v4+ 工程的 se 恒为真实坐标，不得改写。
    if project_file_version < 4 {
        for clip in &mut tl.clips {
            if clip.source_end_sec == 0.0 {
                clip.source_end_sec = clip.duration_sec.unwrap_or(clip.length_sec);
            }
        }
    }
    // v4 迁移：v3 及更早的工程 Clip 不携带 loop_enabled，按当前"为新的音频块
    // 启用循环"设置作为这些既有**音频** Clip 的 Loop 属性。
    if project_file_version < 4 {
        let default_loop = crate::config::loop_new_clips_default();
        for clip in &mut tl.clips {
            if clip.source_path.is_some() {
                clip.loop_enabled = default_loop;
            }
        }
    }
    // 非 Loop 存储窗口规范化（对**所有版本**生效）+ take 窗口自愈。
    for clip in &mut tl.clips {
        crate::state::normalize_nonloop_source_window(clip);
        crate::state::normalize_nonloop_all_take_windows(clip);
    }
    // 上面的规范化改的是 active take 内存投影：先写回 Take 权威数据。
    tl.sync_clip_takes_from_flat();
    // v8 一次性迁移：旧工程的“唯一那层增益”住在 take 上，而 v8 起旋钮编辑
    // item 层。只在这里搬一次，normalize_takes / pack / duplicate 不再搬层。
    if project_file_version < 8 {
        for clip in &mut tl.clips {
            clip.migrate_legacy_gain_split();
        }
    }
    // 再由 Take 物化回 Clip 投影（补齐 duration_frames / source_sample_rate /
    // 指纹 / 波形等被序列化省略的字段），并顺带完成旧 Fade 字段迁移。
    tl.normalize_clip_takes();
    tl.migrate_legacy_common_param_curves();
    // 张力/气声曲线存在但开关未开 ⇒ 自动置位开关（否则会静默失去效果，见该函数说明）。
    // 传入版本号以**只跑一次**：见该函数的 one-shot 说明。
    tl.migrate_legacy_breath_separation(project_file_version);
    // User curve storage outlives the current project window. Normalize the
    // analysis baseline to the same storage window in memory (lossless; the
    // saved file is only rewritten on the next explicit save).
    tl.normalize_curve_storage_windows();
    // 归一化轨道顺序（Vec 顺序 == 显示顺序）与 Tempo Map（排序/钳制/补 0 点）。
    tl.normalize_track_vec();
    tl.normalize_tempo_map();
    // 运行时文件元数据（外部文件变更检测）：不落盘，按当前磁盘补算。
    for clip in &mut tl.clips {
        crate::state::TimelineState::populate_clip_file_metadata(clip);
    }
    tl.sync_clip_takes_from_flat();

    // 加载边界：清掉历史上被批量伪造的"用户封印"（标着用户决定、却没有记录
    // 用户选了什么）。它们会让 Take 永久免疫于折叠，而本程序写出的每个工程都
    // 是 v5，等于折叠功能对所有保存过的工程失效 —— 必须清回"未判定"重新裁决。
    //
    // 与工程版本**无关**：判定该不该扫的依据是档案本身（谁定的、选了什么），
    // 不是版本号。这也是"版本号只用于格式迁移、不用于语义推断"的落点。
    let cleared = tl.clear_untrusted_channel_seals();
    if cleared > 0 {
        log::info!("[open_project] cleared {cleared} fabricated channel seal(s) back to undecided");
    }

    (tl, missing_files)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timeline() -> TimelineState {
        serde_json::from_value(serde_json::json!({
            "tracks": [], "clips": [], "bpm": 120.0, "project_sec": 1.0
        }))
        .unwrap()
    }

    fn project(name: &str) -> ProjectFile {
        ProjectFile::new(
            name.to_string(),
            timeline(),
            default_base_scale(),
            4,
            4,
            "1/4".to_string(),
        )
    }

    /// 版本探针两种线格式都要能读；坏字节必须报 `None` 而不是猜一个版本。
    #[test]
    fn the_version_probe_reads_both_wire_formats() {
        let pf = project("song");
        let msgpack = rmp_serde::to_vec_named(&pf).unwrap();
        let json = serde_json::to_vec(&pf).unwrap();
        assert_eq!(
            read_project_file_version(&msgpack),
            Some(CURRENT_PROJECT_FILE_VERSION)
        );
        assert_eq!(
            read_project_file_version(&json),
            Some(CURRENT_PROJECT_FILE_VERSION)
        );
        assert_eq!(read_project_file_version(b"not a project"), None);
    }

    /// 未来版本的工程体即使无法完整反序列化，也必须能先读到版本号发出警告。
    #[test]
    fn a_newer_version_is_reported_even_when_the_body_does_not_parse() {
        let json = br#"{"version":99,"unknown_future_field":{"x":1}}"#;
        assert_eq!(read_project_file_version(json), Some(99));
    }

    /// 两种线格式都要能"存了再读"回来，且语义字段不变。
    #[test]
    fn project_files_round_trip_in_both_wire_formats() {
        let mut pf = project("roundtrip");
        pf.timeline.bpm = 143.5;
        let dir = std::env::temp_dir();
        for name in ["hifishifter-roundtrip.hfs", "hifishifter-roundtrip.json"] {
            let path = dir.join(name);
            let bytes = serialize_project_file_for_path(&pf, &path).unwrap();
            let loaded = load_project_file(&bytes).unwrap();
            assert_eq!(loaded.version, CURRENT_PROJECT_FILE_VERSION);
            assert_eq!(loaded.name, "roundtrip");
            assert!((loaded.timeline.bpm - 143.5).abs() < 1e-9);
        }
    }

    /// 参数块编辑集与 GAME 基线往返；旧字段不参与新格式。
    #[test]
    fn param_block_edit_set_round_trips_and_view_is_never_persisted() {
        let mut pf = project("blocks");
        let mut clip: crate::state::Clip = serde_json::from_value(serde_json::json!({
            "id":"clip","track_id":"track","name":"clip","start_sec":0.0,"length_sec":1.0,
            "takes":[{"id":"take","name":"take","source_path":"a.wav","source_start_sec":0.0,"source_end_sec":1.0}]
        })).unwrap();
        clip.normalize_takes();
        clip.takes[0].game_block_baseline = Some(crate::param_blocks::GameBlockBaseline {
            revision: 1,
            algorithm: "game".into(),
            algorithm_version: 1,
            source_spans_sec: vec![crate::pitch_analysis::SyllableSpan {
                start_sec: 0.1,
                end_sec: 0.3,
                midi_note: None,
                event_id: Some(crate::pitch_analysis::source_event_id(0.1, 0.3)),
            }],
            analyzed_window_sec: [0.0, 0.0],
        });
        pf.timeline.clips.push(clip);
        pf.timeline.params_by_root_track.insert(
            "track".into(),
            crate::state::TrackParamsState {
                param_block_edits: crate::param_blocks::ParamBlockEditSet {
                    schema_version: 2,
                    revision: 3,
                    blocks: vec![crate::param_blocks::UserParamBlock {
                        id: "ublock:1".into(),
                        geometry: crate::param_blocks::BlockGeometry::Take {
                            members: vec![crate::param_blocks::TakeSpan {
                                clip_id: "clip".into(),
                                take_id: "take".into(),
                                cycle: 0,
                                source_start_sec: 0.1,
                                source_end_sec: 0.3,
                                syllable_id: Some("syl".into()),
                                label: crate::param_blocks::BlockLabel::Syllable,
                            }],
                        },
                        deleted: false,
                        manual: false,
                        value: None,
                        transition_out_sec: None,
                        created_seq: 1,
                        base_cover: None,
                    }],
                },
                param_block_view: Some(crate::param_blocks::ParamBlockView::empty("track", 5.0)),
                ..Default::default()
            },
        );
        let bytes = serde_json::to_vec(&pf).unwrap();
        let loaded: ProjectFile = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(loaded.version, CURRENT_PROJECT_FILE_VERSION);
        let params = &loaded.timeline.params_by_root_track["track"];
        assert_eq!(params.param_block_edits.blocks.len(), 1);
        assert_eq!(params.param_block_edits.blocks[0].id, "ublock:1");
        assert!(params.param_block_view.is_none());
        assert_eq!(
            loaded.timeline.clips[0].takes[0]
                .game_block_baseline
                .as_ref()
                .unwrap()
                .source_spans_sec[0]
                .end_sec,
            0.3
        );
    }

    #[test]
    fn json_paths_are_recognized_case_insensitively() {
        assert!(is_json_project_path(Path::new("a.json")));
        assert!(is_json_project_path(Path::new("a.JSON")));
        assert!(!is_json_project_path(Path::new("a.hfs")));
        assert!(!is_json_project_path(Path::new("noext")));
    }

    /// 工程素材目录里的素材必须按**相对路径**写进工程文件。
    ///
    /// 【为什么这条是"工程可搬走"的判据】相对路径落在工程旁边的 \`<工程名>_media\`
    /// 目录里，工程连同这个目录一起拷走就还能打开；写成绝对路径则换个目录就断。
    #[test]
    fn relative_path_is_written_for_project_media() {
        let root = std::env::temp_dir().join(format!("hfs-project-media-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("song_media")).unwrap();
        let media = root.join("song_media").join("import_abcd.wav");
        std::fs::write(&media, b"RIFF").unwrap();

        let mut tl = timeline();
        let track = tl.add_track(Some("Track".to_string()), None, None);
        tl.add_clip(
            Some(track),
            Some("take.wav".to_string()),
            Some(0.0),
            Some(1.0),
            Some(media.display().to_string()),
        );

        let prepared = prepare_source_paths_for_save(tl, &root.join("song.hshp"));
        assert_eq!(
            prepared.clips[0].takes[0].source_path_relative.as_deref(),
            Some("song_media/import_abcd.wav")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// R2-05: the load-boundary migration report must count the dense
    /// `pitch_edit` cleanup that used to vanish before the receipt was built.
    #[test]
    fn load_migration_report_counts_dense_pitch_edit_cleanup() {
        let mut pf = project("legacy");
        pf.version = 2;
        for index in 0..14 {
            let mut entry = crate::state::TrackParamsState::default();
            entry.pitch_orig = vec![1.0; 8];
            entry.pitch_edit = vec![1.0; 8];
            pf.timeline
                .params_by_root_track
                .insert(format!("root-{index}"), entry);
        }
        let (pf, report) = apply_load_migrations(pf);
        assert_eq!(report.cleared_legacy_dense_pitch_edit_curves, 14);
        assert!(report.changed_anything());
        let receipt = load_boundary_migration_receipt(
            &report,
            &serde_json::json!({
                "removed_legacy_curve_aliases": 0,
                "retained_legacy_curve_aliases": 0,
                "removed_orphan_param_blocks": 0,
                "retained_param_blocks": 0,
            }),
        );
        assert_eq!(receipt["kind"], "load_boundary_migration");
        assert_eq!(receipt["reason"], "load_boundary_cleanup");
        assert_eq!(receipt["cleared_legacy_dense_pitch_edit_curves"], 14);

        // Re-loading the normalized timeline must be an idempotent no-op.
        let bytes = serialize_project_file_for_path(&pf, Path::new("song.hshp")).unwrap();
        let (_, second) = load_project_file_with_report(&bytes).unwrap();
        assert_eq!(second, LoadMigrationReport::default());
        let receipt = load_boundary_migration_receipt(
            &second,
            &serde_json::json!({
                "removed_legacy_curve_aliases": 0,
                "retained_legacy_curve_aliases": 0,
                "removed_orphan_param_blocks": 0,
                "retained_param_blocks": 0,
            }),
        );
        assert_eq!(receipt["reason"], "already_normalized");
    }

    /// Windows canonical paths carry the verbatim prefix while the project
    /// path handed to the saver is a display path. The common prefix must
    /// still be found so a handoff copy records `media/...` (R2-04).
    #[cfg(windows)]
    #[test]
    fn relative_source_path_treats_verbatim_and_display_paths_alike() {
        assert_eq!(
            compute_relative_source_path(
                Path::new(r"\\?\D:\handoff\media\take.wav"),
                Path::new(r"D:\handoff\copy.hshp"),
            )
            .as_deref(),
            Some("media/take.wav")
        );
        assert_eq!(
            compute_relative_source_path(
                Path::new(r"D:\handoff\media\take.wav"),
                Path::new(r"\\?\D:\handoff\copy.hshp"),
            )
            .as_deref(),
            Some("media/take.wav")
        );
    }

    #[test]
    fn resolve_source_paths_matches_nfc_and_nfd_variants_without_directory_scan() {
        let root = std::env::temp_dir().join(format!("hfs-unicode-path-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("ド.wav"), b"RIFF").unwrap();

        let mut tl = timeline();
        let track = tl.add_track(Some("Track".to_string()), None, None);
        let clip_id = tl.add_clip(
            Some(track),
            Some("unicode".to_string()),
            Some(0.0),
            Some(1.0),
            None,
        );
        let clip = tl.clips.iter_mut().find(|clip| clip.id == clip_id).unwrap();
        let take = clip.takes.first_mut().unwrap();
        take.source_path = None;
        take.source_path_relative = Some("ト\u{3099}.wav".to_string());

        let (resolved, missing) = resolve_source_paths_on_open(tl, &root.join("song.hshp"));
        assert!(missing.is_empty(), "NFC/NFD 变体应当命中：{missing:?}");
        assert!(resolved.clips[0].takes[0]
            .source_path
            .as_deref()
            .unwrap_or_default()
            .ends_with("ド.wav"));
        assert_eq!(
            resolved.clips[0].takes[0].source_path_relative.as_deref(),
            Some("ド.wav")
        );

        // 不同名文件不自动匹配：没有目录扫描 / 指纹兜底。
        std::fs::write(root.join("renamed.wav"), b"RIFF").unwrap();
        let mut tl2 = timeline();
        let track2 = tl2.add_track(Some("Track".to_string()), None, None);
        let clip2 = tl2.add_clip(
            Some(track2),
            Some("missing".to_string()),
            Some(0.0),
            Some(1.0),
            None,
        );
        let take2 = tl2
            .clips
            .iter_mut()
            .find(|clip| clip.id == clip2)
            .unwrap()
            .takes
            .first_mut()
            .unwrap();
        take2.source_path = None;
        take2.source_path_relative = Some("wrong.wav".to_string());
        let (_, missing2) = resolve_source_paths_on_open(tl2, &root.join("song.hshp"));
        assert_eq!(missing2.len(), 1, "不同名文件不得被自动猜测");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn collected_copy_prefers_local_media_over_existing_original() {
        let root = std::env::temp_dir().join(format!("hfs-collected-{}", std::process::id()));
        std::fs::create_dir_all(root.join("Media")).unwrap();
        let local = root.join("Media").join("a.wav");
        let old = root.join("old.wav");
        std::fs::write(&old, b"original").unwrap();
        std::fs::write(&local, b"copy").unwrap();
        let mut tl = timeline();
        let track = tl.add_track(None, None, None);
        let id = tl.add_clip(Some(track), None, Some(0.), Some(1.), None);
        let clip = tl.clips.iter_mut().find(|c| c.id == id).unwrap();
        clip.takes[0].source_path = Some(old.to_string_lossy().to_string());
        clip.takes[0].source_path_relative = Some("Media/a.wav".into());
        let (resolved, missing) = resolve_source_paths_on_open(tl, &root.join("copy.hshp"));
        assert!(missing.is_empty());
        assert_eq!(
            std::path::Path::new(
                resolved.clips[0].takes[0]
                    .source_path
                    .as_deref()
                    .expect("resolved source path")
            ),
            local.as_path(),
            "source_path must point at the collected local media (Windows accepts both separators)"
        );
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn save_prepares_nfc_relative_paths() {
        let root = std::env::temp_dir().join(format!("hfs-unicode-save-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("media")).unwrap();
        let media = root.join("media").join("ド.wav");
        std::fs::write(&media, b"RIFF").unwrap();
        let mut tl = timeline();
        let track = tl.add_track(Some("Track".to_string()), None, None);
        tl.add_clip(
            Some(track),
            Some("unicode".to_string()),
            Some(0.0),
            Some(1.0),
            Some(media.display().to_string()),
        );
        let prepared = prepare_source_paths_for_save(tl, &root.join("song.hshp"));
        assert_eq!(
            prepared.clips[0].takes[0].source_path_relative.as_deref(),
            Some("media/ド.wav")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// 旧布局下的绝对路径必须被**读时**映射到当前布局（迁移之后老工程仍能打开）。
    #[test]
    fn a_legacy_app_path_is_remapped_when_the_project_opens() {
        let _guard = crate::test_env::guard();
        let root = std::env::temp_dir().join(format!("hfs-project-remap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("imported_media")).unwrap();
        let media = root.join("imported_media").join("take.wav");
        std::fs::write(&media, b"RIFF").unwrap();

        std::env::set_var(crate::app_paths::CONFIG_DIR_ENV, &root);
        let legacy = crate::app_paths::legacy_roots()
            .into_iter()
            .find(|legacy| legacy.to == root)
            .expect("配置旧根应当存在");

        let mut tl = timeline();
        let track = tl.add_track(Some("Track".to_string()), None, None);
        let legacy_path = legacy.from.join("imported_media").join("take.wav");
        tl.add_clip(
            Some(track),
            Some("take.wav".to_string()),
            Some(0.0),
            Some(1.0),
            Some(legacy_path.display().to_string()),
        );

        let (resolved, missing) = resolve_source_paths_on_open(tl, &root.join("song.hshp"));
        std::env::remove_var(crate::app_paths::CONFIG_DIR_ENV);

        assert!(missing.is_empty(), "素材应当已经找到：{missing:?}");
        assert_eq!(
            resolved.clips[0].source_path.as_deref(),
            Some(media.to_string_lossy().as_ref())
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// 命中旧根但新位置没有这个文件时：保持原路径（走既有缺失流程），**不要**编一个
    /// 不存在的路径出来。
    #[test]
    fn a_legacy_path_without_a_new_file_is_left_alone() {
        let _guard = crate::test_env::guard();
        let root =
            std::env::temp_dir().join(format!("hfs-project-remap-miss-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        std::env::set_var(crate::app_paths::CONFIG_DIR_ENV, &root);
        let legacy = crate::app_paths::legacy_roots()
            .into_iter()
            .find(|legacy| legacy.to == root)
            .expect("配置旧根应当存在");
        let legacy_path = legacy.from.join("imported_media").join("gone.wav");

        let mut tl = timeline();
        let track = tl.add_track(Some("Track".to_string()), None, None);
        tl.add_clip(
            Some(track),
            Some("gone.wav".to_string()),
            Some(0.0),
            Some(1.0),
            Some(legacy_path.display().to_string()),
        );

        let (resolved, missing) = resolve_source_paths_on_open(tl, &root.join("song.hshp"));
        std::env::remove_var(crate::app_paths::CONFIG_DIR_ENV);

        assert_eq!(
            resolved.clips[0].source_path.as_deref(),
            Some(legacy_path.to_string_lossy().as_ref())
        );
        assert_eq!(missing.len(), 1, "缺失文件必须照实上报");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// 用户自己的素材路径（不在任何"应用私有旧根"之下）一个字都不许动。
    ///
    /// 【为什么用临时目录当"用户素材"】它在三个平台上都是绝对路径、且一定不落在
    /// `com.arounder.hifishifter` 之下；写死 `/home/user/...` 在 Windows 上根本不是
    /// 绝对路径，测的就不是同一件事了。
    #[test]
    fn a_user_media_path_is_never_remapped() {
        let user_path = std::env::temp_dir()
            .join("hfs-user-media")
            .join("mysong.wav");
        assert_eq!(
            crate::app_paths::remap_legacy_app_path(&user_path.to_string_lossy()),
            None
        );
    }

    #[test]
    fn the_project_name_is_the_file_stem() {
        assert_eq!(project_name_from_path(Path::new("/tmp/song.hfs")), "song");
        assert_eq!(
            project_name_from_path(Path::new("C:/x/y/demo.json")),
            "demo"
        );
        assert_eq!(project_name_from_path(Path::new("noext")), "noext");
    }

    /// 自定义音阶：音符取模 12 去重排序；空值回落默认大调与占位名。
    #[test]
    fn a_custom_scale_normalizes_notes_and_defaults() {
        let scale = CustomScale {
            id: "  ".into(),
            name: "".into(),
            notes: vec![14, 2, 14, 0, 26],
        }
        .normalized();
        assert_eq!(scale.id, "custom");
        assert_eq!(scale.name, "Custom Scale");
        // 14%12=2、26%12=2 去重；排序后 [0, 2]。
        assert_eq!(scale.notes, vec![0, 2]);
        let empty = CustomScale {
            id: "id".into(),
            name: "n".into(),
            notes: vec![],
        }
        .normalized();
        assert_eq!(empty.notes, vec![0, 2, 4, 5, 7, 9, 11]);
    }
}

#[cfg(test)]
mod gain_migration_tests {
    use super::*;
    use crate::state::TimelineState;
    use std::path::Path;

    fn legacy_timeline() -> TimelineState {
        let mut tl = TimelineState::default();
        let track_id = tl.tracks[0].id.clone();
        let clip_id = tl.add_clip(
            Some(track_id),
            Some("legacy".into()),
            Some(0.0),
            Some(1.0),
            None,
        );
        let clip = tl.clips.iter_mut().find(|clip| clip.id == clip_id).unwrap();
        clip.gain = 0.5;
        clip.clip_gain = 1.0;
        clip.sync_take_from_flat();
        tl
    }

    #[test]
    fn a_v7_project_moves_its_single_gain_to_the_item_layer_once() {
        let (tl, _) = finalize_timeline_for_session(legacy_timeline(), Path::new("."), 7);
        let clip = &tl.clips[0];
        assert!((clip.clip_gain - 0.5).abs() < 1e-6);
        assert!((clip.takes[0].gain - 1.0).abs() < 1e-6);
        assert!((clip.gain - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_v8_project_keeps_take_gain_on_the_take_layer() {
        let (tl, _) = finalize_timeline_for_session(legacy_timeline(), Path::new("."), 8);
        let clip = &tl.clips[0];
        assert!((clip.clip_gain - 1.0).abs() < 1e-6);
        assert!((clip.takes[0].gain - 0.5).abs() < 1e-6);
        assert!((clip.gain - 0.5).abs() < 1e-6);
    }
}

#[cfg(test)]
mod load_migration_tests {
    use super::*;

    /// A v7 project stores media fields only inside takes; the Clip-level
    /// fields are an in-memory projection and are not serialized. Loading must
    /// materialize the projection from the takes, never the other way around.
    fn v7_project_value() -> serde_json::Value {
        serde_json::json!({
            "version": 7,
            "name": "old",
            "timeline": {
                "tracks": [{
                    "id": "track_main",
                    "name": "Main",
                    "parent_id": null,
                    "order": 0,
                    "muted": false,
                    "solo": false,
                    "volume": 1.0,
                    "compose_enabled": false,
                    "pitch_analysis_algo": "nsf_hifigan_onnx",
                    "color": "#74787e"
                }],
                "clips": [{
                    "id": "clip_1",
                    "track_id": "track_main",
                    "name": "Vocal-5-1.wav",
                    "start_sec": 0.0,
                    "length_sec": 31.798583333333333,
                    "color": "emerald",
                    "takes": [{
                        "id": "take_1",
                        "name": "Vocal-5-1.wav",
                        "gain": 1.0,
                        "source_path": "C:\\Users\\z\\Desktop\\test2\\Vocal-5-1.wav",
                        "source_path_relative": "test2/Vocal-5-1.wav",
                        "duration_sec": 31.798583333333333,
                        "duration_frames": 1526332,
                        "source_sample_rate": 48000,
                        "source_file_fingerprint": 193043913448794067_u64,
                        "waveform_preview": null,
                        "pitch_range": { "min": -24.0, "max": 24.0 },
                        "source_start_sec": 0.0,
                        "source_end_sec": 31.798583333333333,
                        "playback_rate": 1.0,
                        "reversed": false,
                        "loop_enabled": true,
                        "channel_mode": 2,
                        "source_channels": 2,
                        "channel_decision": {
                            "origin": 0,
                            "verdict": 2,
                            "fingerprint": 193043913448794067_u64,
                            "policySig": 15814786815805823004_u64,
                            "regionQ": [0, 31799]
                        }
                    }],
                    "active_take_id": "take_1",
                    "clip_playback_rate": 1.0,
                    "clip_gain": 1.0,
                    "muted": false,
                    "snap_offset_sec": 0.0,
                    "fade_in_sec": 0.0,
                    "fade_out_sec": 0.0,
                    "fade_in_shape": 1.0,
                    "fade_out_shape": 1.0,
                    "fade_in_dir": 0.0,
                    "fade_out_dir": 0.0,
                    "fade_in_s": 0.0,
                    "fade_out_s": 0.0,
                    "auto_fade_in_sec": 0.0,
                    "auto_fade_out_sec": 0.0
                }],
                "selected_track_id": "track_main",
                "selected_clip_id": "clip_1",
                "bpm": 120.0,
                "playhead_sec": 13.5,
                "project_sec": 32.0,
                "next_track_order": 1
            },
            "base_scale": "C",
            "beats_per_bar": 4,
            "time_signature_denominator": 4,
            "grid_size": "1/4",
            "use_custom_scale": false,
            "synth_config": {
                "stretch_algorithm_override": "signalsmith",
                "hifigan_mel_stretch_override": true
            },
            "save_undo_history": false
        })
    }

    #[test]
    fn a_v7_project_keeps_the_media_inside_its_takes() {
        let value = v7_project_value();
        let cases = [
            ("json", serde_json::to_vec(&value).expect("json")),
            ("msgpack", rmp_serde::to_vec_named(&value).expect("msgpack")),
        ];
        for (label, bytes) in cases {
            let pf = load_project_file(&bytes).unwrap_or_else(|e| panic!("{label}: {e}"));
            let clip = &pf.timeline.clips[0];
            let take = &clip.takes[0];
            assert_eq!(
                take.source_path.as_deref(),
                Some("C:\\Users\\z\\Desktop\\test2\\Vocal-5-1.wav"),
                "{label}: take source_path must survive loading"
            );
            assert_eq!(
                take.source_path_relative.as_deref(),
                Some("test2/Vocal-5-1.wav"),
                "{label}: relative path must survive loading"
            );
            assert_eq!(take.duration_frames, Some(1_526_332), "{label}");
            assert_eq!(take.source_sample_rate, Some(48_000), "{label}");
            assert!(take.loop_enabled, "{label}");
            assert_eq!(take.channel_mode, 2, "{label}");
            assert_eq!(take.source_channels, Some(2), "{label}");
            assert_eq!(
                clip.source_path.as_deref(),
                Some("C:\\Users\\z\\Desktop\\test2\\Vocal-5-1.wav"),
                "{label}: active take must be projected onto the clip"
            );
        }
    }

    /// Before v4 a project had no takes at all: the only gain sat on the Clip
    /// projection. Normalization must materialize that take first, otherwise
    /// the v8 hoist would silently skip it.
    #[test]
    fn a_pre_take_project_still_moves_its_gain_to_the_item_layer() {
        let value = serde_json::json!({
            "version": 3,
            "name": "legacy-flat",
            "timeline": {
                "tracks": [{
                    "id": "track_main",
                    "name": "Main",
                    "parent_id": null,
                    "order": 0,
                    "muted": false,
                    "solo": false,
                    "volume": 1.0,
                    "compose_enabled": false,
                    "pitch_analysis_algo": "nsf_hifigan_onnx",
                    "color": "#74787e"
                }],
                "clips": [{
                    "id": "clip_1",
                    "track_id": "track_main",
                    "name": "legacy.wav",
                    "start_sec": 0.0,
                    "length_sec": 2.0,
                    "color": "blue",
                    "source_path": "C:/audio/a.wav",
                    "duration_sec": 2.0,
                    "gain": 0.5,
                    "muted": false,
                    "source_start_sec": 0.0,
                    "source_end_sec": 2.0,
                    "playback_rate": 1.0,
                    "reversed": false,
                    "fade_in_sec": 0.0,
                    "fade_out_sec": 0.0
                }],
                "bpm": 120.0,
                "playhead_sec": 0.0,
                "project_sec": 32.0,
                "next_track_order": 1
            },
            "base_scale": "C",
            "beats_per_bar": 4,
            "time_signature_denominator": 4,
            "grid_size": "1/4",
            "use_custom_scale": false,
            "save_undo_history": false
        });
        let bytes = serde_json::to_vec(&value).expect("json");
        let pf = load_project_file(&bytes).expect("legacy flat project must load");
        let clip = &pf.timeline.clips[0];
        assert_eq!(clip.takes.len(), 1, "normalization must materialize a take");
        assert!((clip.clip_gain - 0.5).abs() < 1e-6);
        assert!((clip.takes[0].gain - 1.0).abs() < 1e-6);
        assert!((clip.gain - 1.0).abs() < 1e-6);
        assert_eq!(clip.takes[0].source_path.as_deref(), Some("C:/audio/a.wav"));
    }
    /// 旧 dense 副本的归零只发生在加载边界，且判据是整条曲线的形状。
    #[test]
    fn legacy_dense_pitch_edit_is_cleared_once_at_load() {
        let timeline = serde_json::from_value(serde_json::json!({
            "tracks": [], "clips": [], "bpm": 120.0, "project_sec": 1.0
        }))
        .unwrap();
        let mut pf = ProjectFile::new(
            "dense".to_string(),
            timeline,
            default_base_scale(),
            4,
            4,
            "1/4".to_string(),
        );
        let dense: Vec<f32> = (0..8).map(|i| 55.0 + i as f32).collect();
        pf.timeline.params_by_root_track.insert(
            "track".into(),
            crate::state::TrackParamsState {
                frame_period_ms: 5.0,
                pitch_orig: dense.clone(),
                pitch_edit: dense.clone(),
                pitch_edit_user_modified: true,
                ..Default::default()
            },
        );
        let bytes = serde_json::to_vec(&pf).unwrap();
        let loaded = load_project_file(&bytes).unwrap();
        let entry = &loaded.timeline.params_by_root_track["track"];
        assert!(
            entry.pitch_edit.iter().all(|value| *value == 0.0),
            "a whole-curve copy of pitch_orig is the legacy dense format"
        );
        assert!(!entry.pitch_edit_user_modified);

        // 稀疏目标（中间有 0 洞）即使某个帧等于原线也不得被清掉。
        let timeline = serde_json::from_value(serde_json::json!({
            "tracks": [], "clips": [], "bpm": 120.0, "project_sec": 1.0
        }))
        .unwrap();
        let mut sparse = ProjectFile::new(
            "sparse".to_string(),
            timeline,
            default_base_scale(),
            4,
            4,
            "1/4".to_string(),
        );
        let orig = vec![60.0f32; 8];
        let mut edit = orig.clone();
        edit[4] = 0.0;
        sparse.timeline.params_by_root_track.insert(
            "track".into(),
            crate::state::TrackParamsState {
                frame_period_ms: 5.0,
                pitch_orig: orig,
                pitch_edit: edit.clone(),
                pitch_edit_user_modified: true,
                ..Default::default()
            },
        );
        let bytes = serde_json::to_vec(&sparse).unwrap();
        let loaded = load_project_file(&bytes).unwrap();
        let entry = &loaded.timeline.params_by_root_track["track"];
        assert_eq!(entry.pitch_edit, edit);
        assert!(entry.pitch_edit_user_modified);
    }
}
