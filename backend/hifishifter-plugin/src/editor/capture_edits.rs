//! Capture 形态的用户编辑：随 VST3 组件 state 一起存取的载荷。
//!
//! # 为什么需要一份独立载荷
//!
//! ARA 形态的编辑权威是 `DocumentSession::edits`（一份 `EditState`），而 Capture
//! **没有文档** —— 用户的曲线直接活在本会话的 `TimelineState` 上（见
//! `SessionBacking::Capture` 的注释）。`EditState` 的字段（`atlas` / `authorities` /
//! `copy_seeds` / `fades`）全部按 **ARA 身份**（region key、persistentID）索引，
//! Capture 里那些身份根本不存在；硬套会让恢复走一整套"对不上就静默丢失"的路径。
//!
//! 所以这里只带**用户真正拥有的那一部分时间线**：曲线、音阶、Tempo Map、私有分组
//! 开关、以及轨道级的可编辑设置。**不带几何**（`clips` / 轨道集合）—— 几何由捕获
//! 存储重新投影：素材变了，几何就必须跟着变；把旧几何恢复回来会让片段指向不存在的音频。
//!
//! # 为什么是 JSON
//!
//! 与 Capture 清单同一口径：它是几十 KB 的元数据，需要能被诊断工具读。
//! 二进制只换来"多写一个解析器"。

use hifishifter_kernel::state::model::{PitchAnalysisAlgo, TempoPointData, TrackParamsState};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::io::{Read, Write};

/// 压缩载荷的魔数；解码时据此区分 JSON 与 deflate。
const COMPRESS_MAGIC: &[u8; 4] = b"HFSZ";
/// 超过这个大小才压缩：小载荷压缩后的头部/CPU 开销不划算。
const COMPRESS_THRESHOLD: usize = 1024 * 1024;

/// 一条轨道里属于用户的设置。
///
/// 【为什么只挑这几个字段】其余字段（`id` / `order` / `parent_id`）是**投影**产出的
/// 几何，恢复它们等于让投影与存档打架。`compose_enabled` 与 `pitch_analysis_algo`
/// 会改变渲染结果，`muted` / `solo` / `volume` / `name` / `color` 是用户直接编辑的
/// 呈现与混音状态 —— 两类都必须跟着工程走。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CaptureTrackSettings {
    #[serde(default)]
    pub compose_enabled: bool,
    #[serde(default)]
    pub pitch_analysis_algo: PitchAnalysisAlgo,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default = "default_volume")]
    pub volume: f32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub color: String,
}

fn default_volume() -> f32 {
    1.0
}

/// Capture 会话里"属于用户"的那一份时间线。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct CaptureEdits {
    /// 载荷版本：1 = 旧版（无 local）；2 = 本地时间线 + 用户内容。
    #[serde(default)]
    pub schema: u32,
    /// 插件自有时间线（轨道 / 本地 MIDI / Capture 本地音频编排）。
    #[serde(
        default,
        skip_serializing_if = "crate::editor::local_timeline::LocalTimeline::is_empty"
    )]
    pub local: crate::editor::local_timeline::LocalTimeline,
    /// 根轨道 id → 曲线（含 `pitch_edit` 与全部自动化曲线）。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params_by_root_track: BTreeMap<String, TrackParamsState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub project_scale_notes: Vec<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tempo_map: Option<Vec<TempoPointData>>,
    #[serde(default, skip_serializing_if = "HashSet::is_empty")]
    pub disabled_group_ids: HashSet<String>,
    /// 轨道 id → 用户设置。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub track_settings: BTreeMap<String, CaptureTrackSettings>,
    /// Clip/Take → 音节分析缓存。
    ///
    /// 键是**稳定身份**（不含会话命名空间）；值里是源域区间。手动合并记录要
    /// 靠它校核成员是否仍存在，因此不能只存曲线。
    #[serde(
        default,
        with = "crate::state_channel::take_syllable_map",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub take_syllables:
        BTreeMap<CaptureTakeKey, hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis>,
    /// 根轨 → Take 源域参数块编辑集。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub param_block_edits: BTreeMap<String, hifishifter_kernel::param_blocks::ParamBlockEditSet>,
    /// Take → GAME 初始分段基线。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub game_block_baselines:
        BTreeMap<CaptureTakeKey, hifishifter_kernel::param_blocks::GameBlockBaseline>,
    /// 插件**自有**的本地 MIDI 片段。
    ///
    /// 【为什么可以放进 CaptureEdits】它的原则是"不存几何，因为几何由捕获存储重投影"。
    /// MIDI 片段不是捕获产物，没有别的几何来源 —— 它本来就必须由这份载荷保存。
    /// 这是该原则的**唯一例外**。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub midi_clips: Vec<CaptureMidiClip>,
}

/// 插件自有的本地 MIDI 片段（Capture 没有宿主 MIDI item 概念）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CaptureMidiClip {
    /// 稳定 id（不含会话命名空间）：`capture-midi-<uuid>`。
    pub id: String,
    /// 稳定轨道 id（`capture-midi-track-<uuid>` 或现有 capture 轨）。
    pub track_id: String,
    pub name: String,
    pub start_sec: f64,
    pub length_sec: f64,
    pub take: hifishifter_kernel::midi_take::MidiTakeData,
}

/// 本地 MIDI 片段 id 前缀（`capture()` 只收这一族）。
pub(crate) const CAPTURE_MIDI_CLIP_PREFIX: &str = "capture-midi-";
/// 本地 MIDI 轨 id 前缀。
pub(crate) const CAPTURE_MIDI_TRACK_PREFIX: &str = "capture-midi-track-";

pub(crate) type CaptureTakeKey = crate::state_channel::TakeSyllableKey;

impl CaptureEdits {
    pub(crate) fn encode(&self) -> Result<Vec<u8>, String> {
        self.local.validate_budget()?;
        let json =
            serde_json::to_vec(self).map_err(|error| format!("capture edits encode: {error}"))?;
        if json.len() <= COMPRESS_THRESHOLD {
            return Ok(json);
        }
        let mut encoder = flate2::write::DeflateEncoder::new(
            Vec::with_capacity(json.len() / 3),
            flate2::Compression::fast(),
        );
        encoder
            .write_all(&json)
            .map_err(|error| format!("capture edits compress: {error}"))?;
        let compressed = encoder
            .finish()
            .map_err(|error| format!("capture edits compress: {error}"))?;
        if compressed.len() >= json.len() {
            return Ok(json);
        }
        log::info!(
            "[capture] edits payload compressed {} -> {} byte(s)",
            json.len(),
            compressed.len()
        );
        let mut out = Vec::with_capacity(COMPRESS_MAGIC.len() + compressed.len());
        out.extend_from_slice(COMPRESS_MAGIC);
        out.extend_from_slice(&compressed);
        Ok(out)
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        let json = if bytes.starts_with(COMPRESS_MAGIC) {
            let mut decoder = flate2::read::DeflateDecoder::new(&bytes[COMPRESS_MAGIC.len()..]);
            let mut out = Vec::new();
            decoder
                .read_to_end(&mut out)
                .map_err(|error| format!("capture edits decompress: {error}"))?;
            out
        } else {
            bytes.to_vec()
        };
        let mut edits: Self = serde_json::from_slice(&json)
            .map_err(|error| format!("capture edits decode: {error}"))?;
        // 【为什么解码时就归一化】旧版本把会话命名空间写进了键。解码是唯一能
        // 同时覆盖"新会话读取旧载荷"与"旧会话读取旧载荷"的位置。
        edits.stabilize();
        Ok(edits)
    }

    /// 去掉所有会话命名空间前缀，得到与进程/会话无关的稳定键。
    pub(crate) fn stabilize(&mut self) {
        self.local.stabilize("");
        stabilize_map(&mut self.params_by_root_track);
        stabilize_map(&mut self.track_settings);
        stabilize_map(&mut self.param_block_edits);
        let old = std::mem::take(&mut self.take_syllables);
        for (key, analysis) in old {
            self.take_syllables.insert(
                CaptureTakeKey {
                    clip_id: strip_session_namespace(&key.clip_id).to_owned(),
                    take_id: strip_session_namespace(&key.take_id).to_owned(),
                },
                analysis,
            );
        }
        let old = std::mem::take(&mut self.game_block_baselines);
        for (key, baseline) in old {
            self.game_block_baselines.insert(
                CaptureTakeKey {
                    clip_id: strip_session_namespace(&key.clip_id).to_owned(),
                    take_id: strip_session_namespace(&key.take_id).to_owned(),
                },
                baseline,
            );
        }
        for clip in &mut self.midi_clips {
            clip.id = strip_session_namespace(&clip.id).to_owned();
            clip.track_id = strip_session_namespace(&clip.track_id).to_owned();
        }
        self.migrate_legacy();
        self.local.normalize_schema();
    }

    /// 旧版 `midi_clips` / `track_settings` → v2 `local`。幂等：迁移后旧字段清空。
    fn migrate_legacy(&mut self) {
        for clip in self.midi_clips.drain(..) {
            if self
                .local
                .midi_clips
                .iter()
                .any(|existing| existing.id == clip.id)
            {
                continue;
            }
            self.local
                .midi_clips
                .push(crate::editor::local_timeline::LocalMidiClip {
                    id: clip.id,
                    track_id: clip.track_id,
                    name: clip.name,
                    start_sec: clip.start_sec,
                    length_sec: clip.length_sec,
                    take: clip.take,
                    state: Default::default(),
                });
        }
        let old = std::mem::take(&mut self.track_settings);
        for (index, (id, settings)) in old.into_iter().enumerate() {
            if self.local.tracks.iter().any(|track| track.id == id) {
                continue;
            }
            self.local
                .tracks
                .push(crate::editor::local_timeline::LocalTrack {
                    id,
                    name: settings.name,
                    parent_id: None,
                    order: index as i32,
                    muted: settings.muted,
                    solo: settings.solo,
                    volume: settings.volume,
                    compose_enabled: settings.compose_enabled,
                    pitch_analysis_algo: settings.pitch_analysis_algo,
                    color: settings.color,
                });
        }
    }

    /// 把稳定键绑定到**当前会话**的命名空间。
    ///
    /// 【为什么必须做】`load_capture_timeline` 会把投影时间线的 id 改写成当前
    /// 命名空间；载荷里的键如果不跟着改，`kept.get(root)` 永远 miss，曲线被静默丢弃。
    pub(crate) fn bind_to_namespace(&mut self, namespace: &str) {
        self.migrate_legacy();
        self.local.bind_to_namespace(namespace);
        bind_map(&mut self.params_by_root_track, namespace);
        bind_map(&mut self.track_settings, namespace);
        bind_map(&mut self.param_block_edits, namespace);
        let old = std::mem::take(&mut self.take_syllables);
        for (key, analysis) in old {
            self.take_syllables.insert(
                CaptureTakeKey {
                    clip_id: bind_key(&key.clip_id, namespace),
                    // `rewrite_ids` 只改写 clip / track / params 键；Capture 的 take id
                    // 由投影生成且跨会话稳定，不能跟 clip 一起加前缀。
                    take_id: key.take_id,
                },
                analysis,
            );
        }
        let old = std::mem::take(&mut self.game_block_baselines);
        for (key, baseline) in old {
            self.game_block_baselines.insert(
                CaptureTakeKey {
                    clip_id: bind_key(&key.clip_id, namespace),
                    take_id: key.take_id,
                },
                baseline,
            );
        }
        for clip in &mut self.midi_clips {
            clip.id = bind_key(&clip.id, namespace);
            clip.track_id = bind_key(&clip.track_id, namespace);
        }
        // `disabled_group_ids` 不是轨道 id，`rewrite_ids` 从不改写它们 —— 保持原样。
    }
}

/// 从一条时间线抽出用户内容。`namespace` 是当前会话的临时前缀，写盘前剥掉。
pub(crate) fn capture(
    timeline: &hifishifter_kernel::state::TimelineState,
    namespace: &str,
) -> CaptureEdits {
    let mut params_by_root_track = BTreeMap::new();
    for (root, params) in &timeline.params_by_root_track {
        if let Some(compact) = compact_params(params) {
            params_by_root_track.insert(root.clone(), compact);
        }
    }
    let mut edits = CaptureEdits {
        params_by_root_track,
        project_scale_notes: timeline.project_scale_notes.clone(),
        tempo_map: timeline.tempo_map.clone(),
        disabled_group_ids: timeline.disabled_group_ids.clone(),
        track_settings: timeline
            .tracks
            .iter()
            .map(|track| {
                (
                    track.id.clone(),
                    CaptureTrackSettings {
                        compose_enabled: track.compose_enabled,
                        pitch_analysis_algo: track.pitch_analysis_algo.clone(),
                        muted: track.muted,
                        solo: track.solo,
                        volume: track.volume,
                        name: track.name.clone(),
                        color: track.color.clone(),
                    },
                )
            })
            .collect(),
        take_syllables: timeline
            .clips
            .iter()
            .flat_map(|clip| {
                clip.takes.iter().filter_map(move |take| {
                    take.syllable_analysis.clone().map(|analysis| {
                        (
                            CaptureTakeKey {
                                clip_id: clip.id.clone(),
                                take_id: take.id.clone(),
                            },
                            analysis,
                        )
                    })
                })
            })
            .collect(),
        param_block_edits: timeline
            .params_by_root_track
            .iter()
            .filter(|(_, params)| !params.param_block_edits.is_empty())
            .map(|(root, params)| (root.clone(), params.param_block_edits.clone()))
            .collect(),
        game_block_baselines: timeline
            .clips
            .iter()
            .flat_map(|clip| {
                clip.takes.iter().filter_map(move |take| {
                    take.game_block_baseline.clone().map(|baseline| {
                        (
                            CaptureTakeKey {
                                clip_id: clip.id.clone(),
                                take_id: take.id.clone(),
                            },
                            baseline,
                        )
                    })
                })
            })
            .collect(),
        // v2 写出只写 local；旧 midi_clips 字段只用于读取旧载荷。
        midi_clips: Vec::new(),
        schema: 2,
        local: crate::editor::local_timeline::LocalTimeline::default(),
    };
    // 轨道与本地 MIDI 从 live 时间线抽出；Capture 的本地音频编排由会话另行注入。
    edits.local = crate::editor::local_timeline::extract_local_layer(
        timeline,
        namespace,
        crate::editor::local_timeline::CaptureArrangement::default(),
    );
    // 先按当前命名空间精确剥离，再用通用模式兜住历史载荷。
    strip_namespace_map(&mut edits.params_by_root_track, namespace);
    strip_namespace_map(&mut edits.track_settings, namespace);
    strip_namespace_map(&mut edits.param_block_edits, namespace);
    let old = std::mem::take(&mut edits.take_syllables);
    for (key, analysis) in old {
        edits.take_syllables.insert(
            CaptureTakeKey {
                clip_id: strip_exact_namespace(&key.clip_id, namespace),
                take_id: strip_exact_namespace(&key.take_id, namespace),
            },
            analysis,
        );
    }
    for clip in &mut edits.midi_clips {
        clip.id = strip_exact_namespace(&clip.id, namespace);
        clip.track_id = strip_exact_namespace(&clip.track_id, namespace);
    }
    edits.stabilize();
    edits
}

/// 只保留**用户数据**：分析产物（`pitch_orig` / `tension_orig` / `dyn_orig`）全部丢弃，
/// 未编辑的默认曲线也丢弃。
///
/// 【为什么派生数组不能存】它们由源 PCM 重新分析得到，长工程里比用户曲线大一个数量级；
/// 组件 state 有 64 MiB 硬上限，把它们塞进去会让保存直接失败。
/// 只剥离**分析派生**的数组，保留一切用户可编辑曲线（含"标记缺失的旧载荷"）。
///
/// 【为什么与 compact_params 分开】`compact_params` 会按
/// `pitch_edit_user_modified` 丢弃未编辑的 `pitch_edit` —— 那个标记在第 9 代之前
/// 的载荷里**不存在**，用它判"这条曲线是不是用户数据"会把旧工程的手绘音高整条删掉。
/// 存档写出与旧载荷迁移都必须走这一条。
pub(crate) fn strip_derived_curves(params: &TrackParamsState) -> TrackParamsState {
    let mut stripped = params.clone();
    stripped.pitch_orig.clear();
    stripped.tension_orig.clear();
    stripped.dyn_orig.clear();
    stripped.pitch_orig_key = None;
    stripped.dyn_orig_key = None;
    stripped.dyn_orig_source_key = None;
    stripped.pending_pitch_offset = None;
    stripped.param_block_edits = Default::default();
    stripped.param_block_view = None;
    sanitize_curve(&mut stripped.pitch_edit);
    sanitize_curve(&mut stripped.tension_edit);
    for curve in stripped.extra_curves.values_mut() {
        sanitize_curve(curve);
    }
    stripped.extra_curves.retain(|_, curve| !curve.is_empty());
    for value in stripped.extra_params.values_mut() {
        if !value.is_finite() {
            *value = 0.0;
        }
    }
    stripped
}

/// 存档里的参数表：只留**用户设置**，所有曲线都不写。
///
/// # 为什么连用户曲线也不写
///
/// 用户曲线的唯一权威是 `target.authority`（工程时间的稀疏 run）。显示数组是它的
/// **视图缓存**：写进存档，读回来就会被当成"用户编辑"—— 那正是"存档一次、参数线
/// 回退一次"的来源。存档里同时带两份时，两份谁赢取决于读出顺序，而不是用户。
///
/// 分析基线（`pitch_orig` / `dyn_orig` / `tension_orig`）同理：它们由源 PCM 重新
/// 分析得到，长工程里比用户曲线大一个数量级。
///
/// 【为什么必须显式清空而不是"让它空着"】旧载荷里这两个数组可能装了 19,300 个
/// 默认值（96.5 秒 ÷ 5 毫秒）。"没编辑过"在存档里的表示是**没有 run**，不是
/// "一万九千个 `-1.0`"。
pub(crate) fn persisted_params(
    params: &TrackParamsState,
    keep_analysis_baseline: bool,
) -> TrackParamsState {
    let mut persisted = if keep_analysis_baseline {
        // 【为什么有编辑时要留分析基线】`pitch_orig` / `dyn_orig` 是渲染"原始值"
        // 的参照：冷恢复时渲染层要把`pitch_edit`（绝对音高）折成"相对原始音高的
        // 偏移"。丢掉它，恢复出来的曲线没有参照系，渲染会退回源 PCM 的原始音高 ——
        // 真机表现是"工程重开，画的音高线整条不生效"。它们只有一轨、只在有编辑
        // 时才写，代价是一份工程几 KB，而不是"什么都没编辑也写 251 KB"。
        let mut keep = params.clone();
        keep.pitch_edit.clear();
        keep.tension_edit.clear();
        keep.extra_curves.clear();
        keep.pitch_edit_user_modified = false;
        keep
    } else {
        strip_derived_curves(params)
    };
    persisted.pitch_edit.clear();
    persisted.tension_edit.clear();
    persisted.extra_curves.clear();
    persisted.pitch_edit_user_modified = false;
    persisted
}

pub(crate) fn compact_params(params: &TrackParamsState) -> Option<TrackParamsState> {
    let mut compact = params.clone();
    compact.pitch_orig.clear();
    compact.tension_orig.clear();
    compact.dyn_orig.clear();
    compact.pitch_orig_key = None;
    compact.dyn_orig_key = None;
    compact.dyn_orig_source_key = None;
    compact.pending_pitch_offset = None;
    compact.param_block_edits = Default::default();
    compact.param_block_view = None;
    sanitize_curve(&mut compact.pitch_edit);
    sanitize_curve(&mut compact.tension_edit);
    for curve in compact.extra_curves.values_mut() {
        sanitize_curve(curve);
    }
    compact.extra_curves.retain(|_, curve| !curve.is_empty());
    for value in compact.extra_params.values_mut() {
        if !value.is_finite() {
            *value = 0.0;
        }
    }
    // `pitch_edit_user_modified` 为假 ⇒ 曲线是分析派生的默认值，恢复时会重建。
    if !params.pitch_edit_user_modified {
        compact.pitch_edit.clear();
    }
    // tension 没有 user_modified 标志：默认值是 0.0（见 `state::model` 的 resize）。
    if compact.tension_edit.iter().all(|value| *value == 0.0) {
        compact.tension_edit.clear();
    }
    (!compact.is_empty_project_data()).then_some(compact)
}

/// 非有限样本会让 `serde_json` 写成 `null`，恢复端按 `Vec<f32>` 解析失败。
/// 在写盘前清洗，把"一次分析异常"降级成"几个样本归零"。
fn sanitize_curve(curve: &mut [f32]) {
    for sample in curve.iter_mut() {
        if !sample.is_finite() {
            *sample = 0.0;
        }
    }
}

fn strip_namespace_map<V>(map: &mut BTreeMap<String, V>, namespace: &str) {
    if namespace.is_empty() {
        return;
    }
    let old = std::mem::take(map);
    for (key, value) in old {
        let stable = key.strip_prefix(namespace).unwrap_or(&key).to_owned();
        map.insert(stable, value);
    }
}

fn strip_exact_namespace(key: &str, namespace: &str) -> String {
    if namespace.is_empty() {
        return key.to_owned();
    }
    key.strip_prefix(namespace).unwrap_or(key).to_owned()
}

fn stabilize_map<V>(map: &mut BTreeMap<String, V>) {
    if map.is_empty() {
        return;
    }
    let old = std::mem::take(map);
    for (key, value) in old {
        map.insert(strip_session_namespace(&key).to_owned(), value);
    }
}

fn bind_map<V>(map: &mut BTreeMap<String, V>, namespace: &str) {
    if map.is_empty() || namespace.is_empty() {
        return;
    }
    let old = std::mem::take(map);
    for (key, value) in old {
        map.insert(
            format!("{namespace}{}", strip_session_namespace(&key)),
            value,
        );
    }
}

fn bind_key(key: &str, namespace: &str) -> String {
    if namespace.is_empty() {
        return key.to_owned();
    }
    format!("{namespace}{}", strip_session_namespace(key))
}

/// `hfs-ui-{pid}-{n}-{rest}` → `{rest}`；不是这个形状时原样返回。
///
/// 【为什么不用 `split('-')`】轨道 id 本身可能含 `-`；`splitn(3)` 只吃掉两个数字段，
/// 其余（含连字符）完整保留。
pub(crate) fn strip_session_namespace(key: &str) -> &str {
    let Some(rest) = key.strip_prefix("hfs-ui-") else {
        return key;
    };
    let mut parts = rest.splitn(3, '-');
    let pid = parts.next().unwrap_or_default();
    let seq = parts.next().unwrap_or_default();
    let Some(tail) = parts.next() else {
        return key;
    };
    let numeric =
        |value: &str| !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit());
    if numeric(pid) && numeric(seq) {
        tail
    } else {
        key
    }
}

/// 把用户内容叠回一条时间线（**只覆盖**载荷里带的键）。
///
/// 【为什么是"叠加"而不是"替换"】调用点有两处：恢复（存档里的值覆盖投影的默认值）
/// 与重新加载（保留用户当前编辑）。两处都要求"载荷里没有的东西保持原样" ——
/// 替换会让一次恢复把投影刚建立的轨道集合清空。
///
/// 【为什么只有测试在用】生产路径必须让曲线经过 `ensure_params_for_root` 的规整，
/// 所以它调用 [`apply_project_state`] 并把曲线并进 `kept`（见
/// `EditorSession::load_capture_timeline`）。这里保留完整版本，供往返测试断言
/// "两部分合起来就是全部用户内容"。
#[cfg(test)]
pub(crate) fn apply(timeline: &mut hifishifter_kernel::state::TimelineState, edits: &CaptureEdits) {
    for (root, params) in &edits.params_by_root_track {
        timeline
            .params_by_root_track
            .insert(root.clone(), params.clone());
    }
    apply_project_state(timeline, edits);
}

/// 只叠"曲线以外"的用户内容（音阶 / Tempo Map / 私有分组 / 轨道设置）。
///
/// 【为什么要与曲线分开】`load_capture_timeline` 必须让曲线经过
/// `ensure_params_for_root` 的规整（按工程长度取目标帧数、清掉对不上的原线缓存）。
/// 若在那里直接 `insert` 恢复的曲线，它就绕过了规整 —— 长度对不上时界面会画出一条
/// 超出工程末尾的曲线。所以那条路径把曲线并进 `kept`，只用本函数叠其余字段。
pub(crate) fn apply_project_state(
    timeline: &mut hifishifter_kernel::state::TimelineState,
    edits: &CaptureEdits,
) {
    if !edits.project_scale_notes.is_empty() {
        timeline.project_scale_notes = edits.project_scale_notes.clone();
    }
    if edits.tempo_map.is_some() {
        timeline.tempo_map = edits.tempo_map.clone();
    }
    timeline
        .disabled_group_ids
        .extend(edits.disabled_group_ids.iter().cloned());
    for (key, analysis) in &edits.take_syllables {
        let Some(clip) = timeline
            .clips
            .iter_mut()
            .find(|clip| clip.id == key.clip_id)
        else {
            continue;
        };
        let Some(take) = clip.takes.iter_mut().find(|take| take.id == key.take_id) else {
            continue;
        };
        take.syllable_analysis = Some(analysis.clone());
    }
    // 合并/切开意图按根恢复。即使当前根还没有曲线条目也先落在这里，
    // 随后的 `ensure_params_for_root` 会保留这些用户意图。
    for (root, block_edits) in &edits.param_block_edits {
        let entry = timeline
            .params_by_root_track
            .entry(root.clone())
            .or_default();
        entry.param_block_edits = block_edits.clone();
        entry.param_block_view = None;
    }
    for (key, baseline) in &edits.game_block_baselines {
        let Some(clip) = timeline
            .clips
            .iter_mut()
            .find(|clip| clip.id == key.clip_id)
        else {
            continue;
        };
        let Some(take) = clip.takes.iter_mut().find(|take| take.id == key.take_id) else {
            continue;
        };
        take.game_block_baseline = Some(baseline.clone());
    }
    for track in &mut timeline.tracks {
        let Some(settings) = edits.track_settings.get(&track.id) else {
            continue;
        };
        track.compose_enabled = settings.compose_enabled;
        track.pitch_analysis_algo = settings.pitch_analysis_algo.clone();
        track.muted = settings.muted;
        track.solo = settings.solo;
        track.volume = settings.volume;
        if !settings.name.is_empty() {
            track.name = settings.name.clone();
        }
        if !settings.color.is_empty() {
            track.color = settings.color.clone();
        }
    }
}

/// 把 CaptureEdits 里的本地 MIDI 片段叠回时间线（缺轨就建）。
///
/// 【为什么在 `load_capture_timeline` 里每次重建都要调】Capture 的时间线每次从捕获
/// 存储整份重建；本地 MIDI 片段不在捕获存储里，不叠就消失。
pub(crate) fn apply_capture_midi_clips(
    timeline: &mut hifishifter_kernel::state::TimelineState,
    edits: &CaptureEdits,
) {
    for clip in &edits.midi_clips {
        if !timeline
            .tracks
            .iter()
            .any(|track| track.id == clip.track_id)
        {
            let track: Option<hifishifter_kernel::state::Track> =
                serde_json::from_value(serde_json::json!({
                    "id": clip.track_id,
                    "name": clip.track_id,
                    "order": timeline.tracks.len() as i32,
                    "compose_enabled": true,
                }))
                .ok();
            if let Some(track) = track {
                timeline.tracks.push(track);
            }
        }
        if timeline.clips.iter().any(|existing| existing.id == clip.id) {
            continue;
        }
        let new_id = timeline.add_clip(
            Some(clip.track_id.clone()),
            Some(clip.name.clone()),
            Some(clip.start_sec),
            Some(clip.length_sec.max(0.01)),
            None,
        );
        if let Some(created) = timeline.clips.iter_mut().find(|c| c.id == new_id) {
            created.id = clip.id.clone();
            created.set_midi_take(clip.take.clone());
            created.source_path = None;
            created.source_path_relative = None;
            created.color = "blue".to_string();
        }
        if timeline.selected_clip_id.as_deref() == Some(new_id.as_str()) {
            timeline.selected_clip_id = Some(clip.id.clone());
        }
        timeline.project_sec = timeline.project_sec.max(clip.start_sec + clip.length_sec);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hifishifter_kernel::state::TimelineState;

    fn timeline_with_curve() -> TimelineState {
        let mut timeline = TimelineState::default();
        timeline.tracks.clear();
        timeline.tracks.push(hifishifter_kernel::state::Track {
            id: "capture-track".into(),
            name: "Capture".into(),
            parent_id: None,
            order: 0,
            muted: false,
            solo: false,
            volume: 1.0,
            compose_enabled: true,
            pitch_analysis_algo: Default::default(),
            color: String::new(),
        });
        let mut params = TrackParamsState::default();
        params.pitch_edit = vec![60.0, 62.0];
        params.pitch_edit_user_modified = true;
        timeline
            .params_by_root_track
            .insert("capture-track".into(), params);
        timeline
    }

    /// **往返：曲线必须原样回来。**
    ///
    /// 【为什么这是回归测试】非 ARA 宿主里"保存工程后重开，参数全丢"的根因就是
    /// 组件 state 从来没序列化过这份数据。这条钉住两端。
    #[test]
    fn a_curve_round_trips_through_the_payload() {
        let timeline = timeline_with_curve();
        let bytes = capture(&timeline, "").encode().unwrap();
        let restored = CaptureEdits::decode(&bytes).unwrap();
        let mut target = TimelineState::default();
        target.tracks = timeline.tracks.clone();
        apply(&mut target, &restored);
        assert_eq!(
            target.params_by_root_track["capture-track"].pitch_edit,
            vec![60.0, 62.0]
        );
        assert!(target.params_by_root_track["capture-track"].pitch_edit_user_modified);
    }

    /// **曲线必须跨会话命名空间存活。**
    ///
    /// 【为什么这是回归测试】`CaptureEdits` 的键曾经带 `hfs-ui-{pid}-{n}-` 前缀；
    /// 重开工程后新会话的前缀不同，`load_capture_timeline` 的 `kept.get(root)`
    /// 永远 miss，曲线被静默丢弃 —— 用户看到的就是"完全未编辑"。
    #[test]
    fn curves_survive_a_new_session_namespace() {
        let mut timeline = timeline_with_curve();
        let old_key = "hfs-ui-1234-1-capture-track".to_string();
        timeline.tracks[0].id = old_key.clone();
        let params = timeline
            .params_by_root_track
            .remove("capture-track")
            .unwrap();
        timeline.params_by_root_track.insert(old_key, params);

        let bytes = capture(&timeline, "hfs-ui-1234-1-").encode().unwrap();
        let mut restored = CaptureEdits::decode(&bytes).unwrap();
        assert!(
            restored.params_by_root_track.contains_key("capture-track"),
            "载荷必须写稳定键"
        );

        restored.bind_to_namespace("hfs-ui-1234-2-");
        assert!(
            restored
                .params_by_root_track
                .contains_key("hfs-ui-1234-2-capture-track"),
            "恢复时必须绑定到当前会话的命名空间"
        );
    }

    /// **旧载荷里的命名空间前缀在解码时被剥掉。**
    #[test]
    fn legacy_namespaced_keys_are_normalized_on_decode() {
        let mut payload = CaptureEdits::default();
        payload.params_by_root_track.insert(
            "hfs-ui-9-9-capture-track".into(),
            TrackParamsState::default(),
        );
        let decoded = CaptureEdits::decode(&payload.encode().unwrap()).unwrap();
        assert!(decoded.params_by_root_track.contains_key("capture-track"));
    }

    /// **派生分析数组不落盘。**
    #[test]
    fn derived_analysis_arrays_are_not_persisted() {
        let mut timeline = timeline_with_curve();
        let params = timeline
            .params_by_root_track
            .get_mut("capture-track")
            .unwrap();
        params.pitch_orig = vec![60.0; 1024];
        params.tension_orig = vec![0.5; 1024];
        // 只有派生数据、没有用户编辑的轨道：整条记录都不该落盘。
        let mut derived_only = TrackParamsState::default();
        derived_only.pitch_orig = vec![60.0; 1024];
        timeline
            .params_by_root_track
            .insert("derived-only".into(), derived_only);

        let edits = capture(&timeline, "");
        let stored = &edits.params_by_root_track["capture-track"];
        assert!(stored.pitch_orig.is_empty(), "pitch_orig 是分析产物");
        assert!(stored.tension_orig.is_empty(), "tension_orig 是分析产物");
        assert_eq!(
            stored.pitch_edit,
            vec![60.0, 62.0],
            "用户编辑的曲线必须保留"
        );
        assert!(
            !edits.params_by_root_track.contains_key("derived-only"),
            "只有派生数据的轨道不该落盘"
        );
    }

    /// **非有限样本在写盘前被清洗。**
    #[test]
    fn non_finite_curve_samples_are_sanitized() {
        let mut timeline = timeline_with_curve();
        let params = timeline
            .params_by_root_track
            .get_mut("capture-track")
            .unwrap();
        params.pitch_edit = vec![f32::NAN, f32::INFINITY, 62.0];
        params.pitch_edit_user_modified = true;
        let edits = capture(&timeline, "");
        let stored = &edits.params_by_root_track["capture-track"].pitch_edit;
        assert!(stored.iter().all(|value| value.is_finite()));
        assert_eq!(stored[2], 62.0);
        // 清洗后的载荷必须能真正往返（NaN 写成 null 会让恢复端解析失败）。
        let bytes = edits.encode().unwrap();
        CaptureEdits::decode(&bytes).unwrap();
    }

    /// **大载荷压缩后仍能原样恢复。**
    #[test]
    fn a_large_payload_is_compressed_and_round_trips() {
        let mut timeline = timeline_with_curve();
        let params = timeline
            .params_by_root_track
            .get_mut("capture-track")
            .unwrap();
        params.pitch_edit = (0..400_000)
            .map(|index| 60.0 + index as f32 * 0.0001)
            .collect();
        params.pitch_edit_user_modified = true;
        let bytes = capture(&timeline, "").encode().unwrap();
        assert!(
            bytes.starts_with(COMPRESS_MAGIC),
            "超过 1 MiB 的载荷必须压缩"
        );
        let restored = CaptureEdits::decode(&bytes).unwrap();
        let curve = &restored.params_by_root_track["capture-track"].pitch_edit;
        assert_eq!(curve.len(), 400_000);
        assert!((curve[399_999] - (60.0 + 399_999.0 * 0.0001)).abs() < 1e-3);
    }

    /// **应用是叠加，不是替换。**
    ///
    /// 【为什么必须钉住】`load_capture_timeline` 在重新投影之后应用载荷；若它把
    /// `params_by_root_track` 整体替换，投影刚建立的其它轨道曲线会被静默清掉。
    #[test]
    fn applying_a_payload_keeps_keys_it_does_not_mention() {
        let mut timeline = timeline_with_curve();
        let mut other = TrackParamsState::default();
        other.pitch_edit = vec![40.0];
        timeline
            .params_by_root_track
            .insert("another-track".into(), other);

        let mut payload_source = TimelineState::default();
        let mut only = TrackParamsState::default();
        only.pitch_edit = vec![70.0];
        only.pitch_edit_user_modified = true;
        payload_source
            .params_by_root_track
            .insert("capture-track".into(), only);

        apply(&mut timeline, &capture(&payload_source, ""));
        assert_eq!(
            timeline.params_by_root_track["capture-track"].pitch_edit,
            vec![70.0],
            "载荷里带的键必须被覆盖"
        );
        assert_eq!(
            timeline.params_by_root_track["another-track"].pitch_edit,
            vec![40.0],
            "载荷里没带的键必须保持原样"
        );
    }

    /// 空载荷仍然可以往返：它只是一段没有键的 JSON，不是错误。
    #[test]
    fn an_empty_payload_round_trips() {
        let edits = CaptureEdits::default();
        let restored = CaptureEdits::decode(&edits.encode().unwrap()).unwrap();
        assert!(restored.params_by_root_track.is_empty());
        assert!(restored.track_settings.is_empty());
    }

    /// **Capture 的音节缓存与手动合并记录必须一起保存。**
    #[test]
    fn syllable_cache_and_manual_block_intents_round_trip() {
        let mut timeline = timeline_with_curve();
        let analysis = hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
            algorithm: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM.into(),
            algorithm_version: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
            source_digest: "digest".into(),
            source_spans_sec: vec![
                hifishifter_kernel::pitch_analysis::SyllableSpan {
                    start_sec: 0.1,
                    end_sec: 0.3,
                    midi_note: None,
                    event_id: None,
                },
                hifishifter_kernel::pitch_analysis::SyllableSpan {
                    start_sec: 0.3,
                    end_sec: 0.6,
                    midi_note: None,
                    event_id: None,
                },
            ],
            analyzed_window_sec: [0.0, 0.0],
        };
        let take: hifishifter_kernel::state::ClipTake = serde_json::from_value(serde_json::json!({
        "id": "take",
        "name": "take",
        "syllable_analysis": analysis,
        }))
        .unwrap();
        timeline.clips.push(
            serde_json::from_value(serde_json::json!({
                "id": "clip",
                "track_id": "capture-track",
                "name": "clip",
                "start_sec": 0.0,
                "length_sec": 1.0,
                "takes": [take],
                "active_take_id": "take",
            }))
            .unwrap(),
        );
        let members = [(0.1, 0.3), (0.3, 0.6)]
            .into_iter()
            .enumerate()
            .map(
                |(index, (start_sec, end_sec))| hifishifter_kernel::param_blocks::TakeSpan {
                    clip_id: "clip".into(),
                    take_id: "take".into(),
                    cycle: 0,
                    source_start_sec: start_sec,
                    source_end_sec: end_sec,
                    syllable_id: Some(format!("syl-{index}")),
                    label: hifishifter_kernel::param_blocks::BlockLabel::Syllable,
                },
            )
            .collect::<Vec<_>>();
        timeline
            .params_by_root_track
            .get_mut("capture-track")
            .unwrap()
            .param_block_edits = hifishifter_kernel::param_blocks::ParamBlockEditSet {
            schema_version: 2,
            revision: 1,
            blocks: vec![hifishifter_kernel::param_blocks::UserParamBlock {
                id: "merged".into(),
                geometry: hifishifter_kernel::param_blocks::BlockGeometry::Take { members },
                deleted: false,
                manual: false,
                value: None,
                transition_out_sec: None,
                created_seq: 1,
                base_cover: None,
            }],
        };

        let bytes = capture(&timeline, "").encode().unwrap();
        let restored = CaptureEdits::decode(&bytes).unwrap();
        assert_eq!(
            restored.take_syllables[&CaptureTakeKey {
                clip_id: "clip".into(),
                take_id: "take".into(),
            }],
            analysis
        );
        assert_eq!(
            restored.param_block_edits["capture-track"].blocks.len(),
            1,
            "参数块编辑集必须随载荷保存"
        );

        let mut target = TimelineState::default();
        target.tracks = timeline.tracks.clone();
        // Capture geometry comes from the freshly projected capture store, not
        // from the edits payload. Model that here so syllable-cache seeding has
        // the Clip/Take identities it is designed to match.
        target.clips = timeline.clips.clone();
        apply(&mut target, &restored);
        assert_eq!(target.clips[0].takes[0].syllable_analysis, Some(analysis));
        assert_eq!(
            target.params_by_root_track["capture-track"]
                .param_block_edits
                .blocks
                .len(),
            1
        );
    }

    /// 旧载荷缺省：音节缓存与合并意图不存在时解码为空白，不破坏曲线。
    #[test]
    fn old_capture_payload_without_block_fields_still_decodes() {
        let legacy = serde_json::json!({
            "params_by_root_track": {
                "capture-track": {
                    "pitch_edit": [60.0, 62.0],
                    "pitch_edit_user_modified": true
                }
            }
        });
        let restored = CaptureEdits::decode(&serde_json::to_vec(&legacy).unwrap()).unwrap();
        assert_eq!(restored.take_syllables.len(), 0);
        assert_eq!(restored.param_block_edits.len(), 0);
    }

    /// **真实命名空间下，Capture 的 Take 身份必须保持稳定。**
    ///
    /// `rewrite_ids` 只给 clip / track / params 键加前缀，Take id 不动；
    /// 这里钉住同一口径，避免重开后音节缓存全部 miss。
    #[test]
    fn take_syllable_keys_bind_only_the_clip_side_to_the_session_namespace() {
        let mut payload = CaptureEdits::default();
        payload.take_syllables.insert(
            CaptureTakeKey {
                clip_id: "capture-clip-1-0".into(),
                take_id: "capture-clip-1-0_take_1".into(),
            },
            hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
                algorithm: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM.into(),
                algorithm_version: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
                source_digest: "digest".into(),
                source_spans_sec: vec![hifishifter_kernel::pitch_analysis::SyllableSpan {
                    start_sec: 0.0,
                    end_sec: 0.5,
                    midi_note: None,
                    event_id: None,
                }],
                analyzed_window_sec: [0.0, 0.0],
            },
        );
        payload.bind_to_namespace("hfs-ui-1234-2-");
        let key = payload.take_syllables.keys().next().unwrap();
        assert_eq!(key.clip_id, "hfs-ui-1234-2-capture-clip-1-0");
        assert_eq!(key.take_id, "capture-clip-1-0_take_1");
    }

    fn midi_take() -> hifishifter_kernel::midi_take::MidiTakeData {
        let mut data = hifishifter_kernel::midi_take::MidiTakeData::default();
        data.notes
            .push(hifishifter_kernel::midi_import::MidiNoteEvent {
                start_sec: 0.0,
                end_sec: 0.5,
                note: 60.0,
                velocity: 100,
                channel: 0,
                muted: false,
                release_velocity: 0,
            });
        data.length_sec = 1.0;
        data
    }

    fn timeline_with_local_midi_clip(namespace: &str) -> TimelineState {
        let mut timeline = TimelineState::default();
        let track = timeline.add_track(Some("MIDI".into()), None, None);
        let clip_id =
            timeline.add_clip(Some(track), Some("MIDI".into()), Some(0.0), Some(1.0), None);
        let stable_clip = format!("{namespace}{CAPTURE_MIDI_CLIP_PREFIX}abc");
        if let Some(clip) = timeline.clips.iter_mut().find(|clip| clip.id == clip_id) {
            clip.id = stable_clip;
            clip.set_midi_take(midi_take());
        }
        if timeline.selected_clip_id.as_deref() == Some(clip_id.as_str()) {
            timeline.selected_clip_id = Some(format!("{namespace}{CAPTURE_MIDI_CLIP_PREFIX}abc"));
        }
        timeline
    }

    /// **本地 MIDI 片段必须随 CaptureEdits 往返。**
    ///
    /// 【为什么是回归】`capture()` 只收 `capture-midi-*` 一族（编辑器时间线里的 id
    /// 带 `hfs-ui-…-` 前缀，必须先剥）；漏掉任何一步，重开工程后片段就消失。
    #[test]
    fn local_midi_clips_round_trip_through_capture_edits() {
        let namespace = "hfs-ui-1234-1-";
        let timeline = timeline_with_local_midi_clip(namespace);
        let edits = capture(&timeline, namespace);
        assert_eq!(
            edits.local.midi_clips.len(),
            1,
            "带命名空间的 id 也必须被收进来"
        );
        assert_eq!(edits.local.midi_clips[0].id, "capture-midi-abc");
        assert!(!edits.local.midi_clips[0].track_id.starts_with("hfs-ui-"));
        assert_eq!(edits.local.midi_clips[0].take.notes.len(), 1);

        // 编码 → 解码：稳定 id（无命名空间）保真。
        let decoded = CaptureEdits::decode(&edits.encode().unwrap()).unwrap();
        assert_eq!(decoded.local.midi_clips.len(), 1);
        assert_eq!(decoded.local.midi_clips[0].id, "capture-midi-abc");

        // 绑定到新会话命名空间：clip / 轨道 id 都补前缀。
        let mut bound = decoded.clone();
        bound.bind_to_namespace("hfs-ui-9999-2-");
        assert_eq!(
            bound.local.midi_clips[0].id,
            "hfs-ui-9999-2-capture-midi-abc"
        );
        assert!(bound.local.midi_clips[0]
            .track_id
            .starts_with("hfs-ui-9999-2-"));

        // 叠回重建的时间线：片段带 midi_take 出现，重复叠加不产生第二条。
        let mut rebuilt = TimelineState::default();
        let mut origins = crate::editor::origins::TimelineOrigins::default();
        crate::editor::local_timeline::present_local_layer(
            &mut rebuilt,
            &bound.local,
            "hfs-ui-9999-2-",
            &mut origins,
        );
        assert_eq!(rebuilt.clips.len(), 1);
        assert_eq!(rebuilt.clips[0].id, "hfs-ui-9999-2-capture-midi-abc");
        assert!(rebuilt.clips[0].is_midi_take());
        assert_eq!(rebuilt.clips[0].midi_take.as_ref().unwrap().notes.len(), 1);
        assert!(rebuilt
            .tracks
            .iter()
            .any(|track| track.id == bound.local.midi_clips[0].track_id));
        crate::editor::local_timeline::present_local_layer(
            &mut rebuilt,
            &bound.local,
            "hfs-ui-9999-2-",
            &mut origins,
        );
        assert_eq!(rebuilt.clips.len(), 1, "重复叠加必须是幂等的");
    }

    /// 非 `capture-midi-*` 的 MIDI 片段（例如宿主 MIDI item 的投影）不进这份载荷。
    #[test]
    fn only_capture_owned_midi_clips_are_persisted() {
        let mut timeline = TimelineState::default();
        let track = timeline.add_track(Some("Host".into()), None, None);
        let clip_id =
            timeline.add_clip(Some(track), Some("host".into()), Some(0.0), Some(1.0), None);
        if let Some(clip) = timeline.clips.iter_mut().find(|clip| clip.id == clip_id) {
            clip.set_midi_take(midi_take());
        }
        let edits = capture(&timeline, "hfs-ui-1234-1-");
        assert!(edits.local.midi_clips.is_empty());
        assert!(edits.midi_clips.is_empty());
    }
}
