// pitch_analysis — 音高分析主模块
// 工具函数、类型定义、公开 API。
// 核心分析流水线见 analysis.rs，调度逻辑见 schedule.rs。

use crate::state::{Clip, PitchAnalysisAlgo, TimelineState};
use serde::Serialize;
use std::path::Path;

pub mod analysis;
pub mod dyn_analysis;
pub mod ensure;
pub mod schedule;
pub mod syllable;

// 公开 API — 供 crate 内其他模块使用
pub use ensure::{ensure_ready_for_root, ensure_ready_for_roots, ReadyStatus};
pub use schedule::maybe_schedule_pitch_orig;

// DYN（动态）原声电平基线的组装入口。
pub use dyn_analysis::{assemble_dyn_orig_for_engine, maybe_schedule_dyn_orig};
pub use syllable::{
    analysis_window_status, cancel_syllable_analysis, estimate_syllable_spans,
    fill_spans_without_merging, normalize_source_spans, resume_syllable_analysis, source_event_id,
    syllable_analysis_cancelled, SyllableConfig, SyllableSpan, TakeSyllableAnalysis,
    SYLLABLE_ALGORITHM, SYLLABLE_ALGORITHM_VERSION,
};

pub fn hz_to_midi(hz: f64) -> f32 {
    if !(hz.is_finite() && hz > 1e-6) {
        return 0.0;
    }
    // 利用对数公式抹除浮点除法
    // 69.0 - 12.0 * log2(440.0) ≈ -36.3763165622959
    let midi = 12.0 * hz.log2() - 36.3763165622959;
    if midi.is_finite() {
        midi as f32
    } else {
        0.0
    }
}

pub fn quantize_i64(x: f64, scale: f64) -> i64 {
    if !x.is_finite() {
        return 0;
    }
    (x * scale).round() as i64
}

pub fn quantize_u32(x: f64, scale: f64) -> u32 {
    if !x.is_finite() {
        return 0;
    }
    let v = (x * scale).round();
    if v <= 0.0 {
        0
    } else if v > (u32::MAX as f64) {
        u32::MAX
    } else {
        v as u32
    }
}

pub fn file_sig(path: &Path) -> (u64, u64) {
    // (len_bytes, modified_ms_since_epoch)
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(_) => return (0, 0),
    };
    let len = meta.len();
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    (len, mtime_ms)
}

/// clip id 的**布局身份**：剥掉宿主/命名空间前缀，只留 ARA 标签之后的部分。
///
/// 【为什么必须剥】同一份布局在两份时间线里 id 不同：文档是 `ara-item-{guid}`，
/// 编辑器是 `hfs-ui-{pid}-{n}-ara-item-{guid}`。布局键若直接哈希 id，两份时间线
/// 会算出不同的键 —— 文档刚发布的基线在编辑器侧立刻被判"布局变了"，于是每帧
/// 重建一次；反之亦然。按标签后缀取键（与 `workspace::host_item_guid` 同一手法）
/// 让两边得到同一个键。
fn clip_layout_identity(clip_id: &str) -> &str {
    for tag in ["ara-item-", "ara-region-", "ara-clip-"] {
        if let Some(index) = clip_id.rfind(tag) {
            return &clip_id[index + tag.len()..];
        }
    }
    clip_id
}

/// 参与原线 / 电平分析的 clip **投影** —— 全仓唯一的成员判据。
///
/// 【为什么必须只有一个】缓存键（[build_root_pitch_key] / [build_root_pitch_layout_key]）
/// 与组装（assemble_pitch_orig_from_cache）必须消费**同一个集合**。它们此前各写一份
/// 筛选：组装跳过 muted 与"无源且无音高参考"，键什么都不跳 —— 于是"显示层多一条无源
/// 占位"就足以让两份投影算出两个键，而那个键只有一个槽位。表现是空闲态每秒 4.5 次
/// INVALIDATE、每秒 300 行 [pitch:trim]、CPU 满载（现场 2026-12-12 18:28–18:31）。
///
/// 成员判据只有三条，每一条都对应"这条 clip 会不会往根数组里写一个值"：
/// 1. 没被静音（静音 ⇒ 组装直接跳过它，它的那一段是 0）；
/// 2. 属于本根（含子轨）；
/// 3. 有可分析的内容：要么有源（音频 clip），要么有音高参考（MIDI 音高参考块）。
///    两者都没有的 clip 谁都产不出东西 —— 它只能是占位。
///
/// 【为什么占位必须被排除】占位（无源、无音高参考）在组装里恒被跳过，在键里却会被
/// 哈希成 (no_source)。只要它出现在一份投影里而不在另一份里（例如显示层有、分析层
/// 没有），两份键就永久不同 —— 而它们写的是同一个槽位。
pub fn pitch_source_projection<'a>(
    tl: &'a TimelineState,
    root_track_id: &'a str,
) -> impl Iterator<Item = &'a Clip> + 'a {
    tl.clips.iter().filter(move |clip| {
        !clip.muted
            && tl.resolve_root_track_id(&clip.track_id).as_deref() == Some(root_track_id)
            && (clip.source_path.is_some() || clip.has_pitch_source())
    })
}

/// [pitch_source_projection] 中**有音频**的那些 —— 原声电平（DYN）基线只认它们。
///
/// 【为什么是派生而不是另写一份】电平基线要读 PCM，所以"有音高参考但没源"的 MIDI clip
/// 对它必须缺席（否则它永远缓存未命中，基线永远"部分就绪"）。但"哪些 clip 属于本根、
/// 哪些被静音"这一半判据必须与音高投影**同一份** —— 两份各写一遍时，静音开关会让两条
/// 曲线一个更新一个不更新。
pub fn audible_source_projection<'a>(
    tl: &'a TimelineState,
    root_track_id: &'a str,
) -> impl Iterator<Item = &'a Clip> + 'a {
    pitch_source_projection(tl, root_track_id).filter(|clip| clip.source_path.is_some())
}

/// “是否需要从内容缓存重新组装根数组”，绝不用于判断“是否需要重跑音频分析”。
/// 投影指纹：**只用于诊断**（"两份投影是不是同一个集合"）。
///
/// 【为什么需要它】`[INVALIDATE]` 只说"键变了"，回答不了"为什么变"。而现场那两类原因
/// 在读数上完全不同：clip 集合变了（显示 52 / 分析 50 —— 投影不一致）与同一条 clip 的
/// 几何变了（真实编辑）。指纹只哈希**参与组装的 clip 身份**（已剥掉命名空间前缀），
/// 于是"52 vs 50"在日志里一眼可见，而且两份投影只要集合相同，指纹就相同。
pub fn projection_fingerprint(tl: &TimelineState, root_track_id: &str) -> u64 {
    let mut hasher = blake3::Hasher::new();
    let mut ids: Vec<&str> = pitch_source_projection(tl, root_track_id)
        .map(|clip| clip_layout_identity(&clip.id))
        .collect();
    ids.sort_unstable();
    for id in ids {
        hasher.update(id.as_bytes());
        hasher.update(&[0]);
    }
    let digest = hasher.finalize();
    let mut head = [0_u8; 8];
    head.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(head)
}

pub fn build_root_pitch_layout_key(tl: &TimelineState, root_track_id: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"pitch_root_layout_v1");
    hasher.update(&quantize_u32(tl.frame_period_ms(), 1000.0).to_le_bytes());
    // 【成员判据与组装同一份】见 [pitch_source_projection]：无源占位在组装里恒被跳过，
    // 若它出现在布局键里，"占位出现/消失"就会让根数组每轮重建一次。
    let mut clips: Vec<&Clip> = pitch_source_projection(tl, root_track_id).collect();
    clips.sort_by(|a, b| {
        a.start_sec
            .total_cmp(&b.start_sec)
            .then_with(|| clip_layout_identity(&a.id).cmp(clip_layout_identity(&b.id)))
    });
    for clip in clips {
        hasher.update(clip_layout_identity(&clip.id).as_bytes());
        hasher.update(&quantize_u32(clip.start_sec, 1000.0).to_le_bytes());
        hasher.update(&quantize_u32(clip.length_sec, 1000.0).to_le_bytes());
        hasher.update(&quantize_u32(clip.playback_rate as f64, 10000.0).to_le_bytes());
        hasher.update(&quantize_i64(clip.source_start_sec, 1000.0).to_le_bytes());
        hasher.update(&quantize_u32(clip.source_end_sec, 1000.0).to_le_bytes());
        hasher.update(&[u8::from(clip.muted)]);
        hasher.update(&[u8::from(clip.loop_enabled)]);
        hasher.update(&[u8::from(clip.reversed)]);
    }
    hasher.finalize().to_hex().to_string()
}

pub fn build_root_pitch_key(tl: &TimelineState, root_track_id: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"pitch_orig_v3_content");
    hasher.update(&quantize_u32(tl.frame_period_ms(), 1000.0).to_le_bytes());

    let (compose, algo) = tl
        .tracks
        .iter()
        .find(|t| t.id == root_track_id)
        .map(|t| (t.compose_enabled, t.pitch_analysis_algo.clone()))
        .unwrap_or((false, PitchAnalysisAlgo::default()));
    hasher.update(&[u8::from(compose)]);
    hasher.update(algo.effective().id().as_bytes());
    if matches!(
        algo.effective(),
        PitchAnalysisAlgo::WorldDll | PitchAnalysisAlgo::NsfHifiganOnnx
    ) {
        hasher.update(&[u8::from(crate::fcpe_onnx::is_available())]);
    }

    // 内容集合按（工程起点、源路径、源窗口）排序，但**不写入**工程位置。
    // 移动 / 分割 / 裁剪因此不会让分析缓存失效；重新组装由布局键负责。
    // 【成员判据与组装同一份】见 [pitch_source_projection]。这条一致性就是"两份投影
    // 算出同一个键"的结构性保证：任何一份多出/少掉一条无源占位，都不再影响键。
    let mut clips: Vec<&Clip> = pitch_source_projection(tl, root_track_id).collect();
    // 【排序键也必须是内容身份】此前按 `source_path` 排序 —— 而它是视图相关的
    // （渲染视图里是 ARA 源的 persistentID，编辑器视图里是物化副本路径）。两条视图
    // 因此可能排出不同的顺序，进而算出不同的根键，同一个槽位被两份投影轮流写。
    let sort_token = |clip: &Clip| -> String {
        clip.resolved_content_identity()
            .map(|identity| identity.token().to_owned())
            .or_else(|| clip.source_path.clone())
            .unwrap_or_default()
    };
    clips.sort_by(|a, b| {
        sort_token(a)
            .cmp(&sort_token(b))
            .then_with(|| a.source_start_sec.total_cmp(&b.source_start_sec))
            .then_with(|| a.source_end_sec.total_cmp(&b.source_end_sec))
            .then_with(|| clip_layout_identity(&a.id).cmp(clip_layout_identity(&b.id)))
    });
    for clip in clips {
        hasher.update(&quantize_i64(clip.source_start_sec, 1000.0).to_le_bytes());
        hasher.update(&quantize_u32(clip.source_end_sec, 1000.0).to_le_bytes());
        hasher.update(&[u8::from(clip.loop_enabled)]);
        hasher.update(&[u8::from(clip.reversed)]);
        if let Some(notes) = clip.pitch_source_notes() {
            for note in &notes {
                hasher.update(&quantize_u32(note.start_sec, 1000.0).to_le_bytes());
                hasher.update(&quantize_u32(note.end_sec, 1000.0).to_le_bytes());
                hasher.update(&quantize_i64(note.note as f64, 10000.0).to_le_bytes());
                hasher.update(&[note.velocity, note.channel]);
            }
        }
        // 【内容身份优先】见 [`crate::state::ClipContentIdentity`]：它是唯一一份
        // 视图无关的内容身份（渲染视图与编辑器视图读到的值相同）。缺失时退回
        // 路径 + 文件签名 —— 那条路径只服务"没有发布方"的老工程与外部拖入。
        if let Some(identity) = clip.resolved_content_identity() {
            hasher.update(b"(identity)");
            hasher.update(identity.token().as_bytes());
            // 【代次从注册表读】见 `pitch_clip::content_generation`：它是唯一权威。
            hasher.update(&crate::pitch_clip::content_generation(identity.token()).to_le_bytes());
        } else if let Some(content_id) = clip.content_id.as_deref() {
            hasher.update(b"(content)");
            hasher.update(content_id.as_bytes());
        } else if let Some(sp) = clip.source_path.as_deref() {
            hasher.update(sp.as_bytes());
            let (len, mtime) = file_sig(Path::new(sp));
            hasher.update(&len.to_le_bytes());
            hasher.update(&mtime.to_le_bytes());
            hasher.update(&clip.source_file_fingerprint.unwrap_or(0).to_le_bytes());
        } else {
            hasher.update(b"(no_source)");
        }
    }
    hasher.finalize().to_hex().to_string()
}

/// 一次 `pitch_orig` 装配任务的最小描述。
///
/// 只携带调用方真正需要的两项：目标根轨道，以及本次装配对应的缓存 key。
///
/// 【历史】它曾额外携带 `timeline`（根子树快照）以及 `frame_period_ms` /
/// `target_frames` / `algo`。前三者只被已经删除的旧分析流水线读取，`timeline` 更是
/// 让每次 `maybe_schedule_pitch_orig` 都白克隆一份完整 `TimelineState` —— 而该函数
/// 在时间线编辑路径上有数十个调用点。这些都随旧流水线一并移除。
#[derive(Debug, Clone)]
pub struct PitchJob {
    pub root_track_id: String,
    pub key: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PitchOrigUpdatedEvent {
    pub root_track_id: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PitchOrigAnalysisStartedEvent {
    pub root_track_id: String,
    pub key: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PitchOrigAnalysisProgressEvent {
    pub root_track_id: String,
    pub progress: f32,
    /// 当前正在分析?clip 名称（None 表示未知或已完成?
    pub current_clip_name: Option<String>,
    /// 已完成的 clip 数量
    pub completed_clips: u32,
    /// 需要分析的 clip 总数
    pub total_clips: u32,
}

/// 音节 / 音符分块分析进度（独立于音高原线批次）。
///
/// 前端状态栏只显示这一个快照；`algorithm` 让用户与诊断能看出当前是
/// GAME 模型还是 VAD 回退，不再把两种质量完全不同的结果混为一谈。
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SyllableAnalysisProgress {
    pub active: bool,
    pub clip_id: String,
    pub clip_name: String,
    pub progress: f32,
    pub stage: String,
    pub algorithm: String,
    pub message: Option<String>,
    /// 批量分析时已完成的 Clip 数；单条分析为 None。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_clips: Option<u32>,
    /// 批量分析时请求的 Clip 总数；单条分析为 None。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_clips: Option<u32>,
}

fn syllable_progress_slot() -> &'static std::sync::Mutex<Option<SyllableAnalysisProgress>> {
    static SLOT: std::sync::OnceLock<std::sync::Mutex<Option<SyllableAnalysisProgress>>> =
        std::sync::OnceLock::new();
    SLOT.get_or_init(|| std::sync::Mutex::new(None))
}

pub fn set_syllable_analysis_progress(progress: Option<SyllableAnalysisProgress>) {
    if let Ok(mut slot) = syllable_progress_slot().lock() {
        *slot = progress;
    }
}

pub fn syllable_analysis_progress() -> Option<SyllableAnalysisProgress> {
    syllable_progress_slot()
        .lock()
        .ok()
        .and_then(|slot| slot.clone())
}

pub fn resample_curve_linear(values: &[f32], out_len: usize) -> Vec<f32> {
    if out_len == 0 {
        return vec![];
    }
    if values.is_empty() {
        return vec![0.0; out_len];
    }
    if values.len() == out_len {
        return values.to_vec();
    }
    if values.len() == 1 {
        return vec![values[0]; out_len];
    }
    if out_len == 1 {
        return vec![values[0]];
    }

    let in_len = values.len();
    let scale = (in_len - 1) as f64 / (out_len - 1) as f64;

    // 使用迭代器直接分配并写入，消灭 vec![0.0] 造成的额外 memset
    (0..out_len)
        .map(|of| {
            let t_in = (of as f64) * scale;
            let i0 = t_in.floor() as usize;
            let i1 = (i0 + 1).min(in_len - 1);
            let frac = (t_in - (i0 as f64)) as f32;
            let a = values[i0];
            let b = values[i1];
            a + (b - a) * frac
        })
        .collect()
}

// Task 3.6: PitchProgressPayload for frontend API
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PitchProgressPayload {
    pub root_track_id: String,
    pub progress: f32,
    pub eta_seconds: Option<f64>,
    /// 当前正在分析?clip 名称
    pub current_clip_name: Option<String>,
    /// 已完成的 clip 数量
    pub completed_clips: u32,
    /// 需要分析的 clip 总数
    pub total_clips: u32,
}

impl From<&PitchOrigAnalysisProgressEvent> for PitchProgressPayload {
    fn from(event: &PitchOrigAnalysisProgressEvent) -> Self {
        Self {
            root_track_id: event.root_track_id.clone(),
            progress: event.progress,
            eta_seconds: None,
            current_clip_name: event.current_clip_name.clone(),
            completed_clips: event.completed_clips,
            total_clips: event.total_clips,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::TrackParamsState;

    fn timeline(clips: serde_json::Value) -> TimelineState {
        let mut timeline = TimelineState::default();
        timeline.tracks = serde_json::from_value(serde_json::json!([
            {"id":"root","name":"root","order":0,"compose_enabled":true,
             "pitch_analysis_algo":"nsf_hifigan_onnx"}
        ]))
        .expect("root track");
        timeline.clips = serde_json::from_value(clips).expect("clips");
        timeline
            .params_by_root_track
            .insert("root".into(), TrackParamsState::default());
        timeline
    }

    /// 一条**可分析**的音频 clip：有源、有源窗口。
    fn audio_clip(index: usize) -> serde_json::Value {
        serde_json::json!({
            "id": format!("ara-item-a{index}"),
            "track_id": "root",
            "name": "clip",
            "start_sec": index as f64,
            "length_sec": 0.5,
            "source_path": "C:/hifishifter-tests/projection/take.wav",
            "takes": [{
                "id": format!("t{index}"),
                "source_start_sec": index as f64,
                "source_end_sec": index as f64 + 0.5,
            }],
        })
    }

    /// 一条**无源占位**：宿主 item 存在，但没有任何 region 认领它。
    fn placeholder_clip(index: usize) -> serde_json::Value {
        serde_json::json!({
            "id": format!("ara-item-p{index}"),
            "track_id": "root",
            "name": "placeholder",
            "start_sec": 100.0 + index as f64,
            "length_sec": 0.5,
            "takes": [{"id": format!("tp{index}")}],
        })
    }

    /// 一条 MIDI 音高参考块：没有源，但有音符 —— 它会往根数组里写值。
    fn pitch_reference_clip(index: usize) -> serde_json::Value {
        serde_json::json!({
            "id": format!("ara-item-m{index}"),
            "track_id": "root",
            "name": "reference",
            "start_sec": index as f64,
            "length_sec": 0.5,
            "takes": [{
                "id": format!("tm{index}"),
                "midi_note_data": [{
                    "startSec": 0.0, "endSec": 0.4, "note": 60,
                    "velocity": 100, "channel": 0,
                }],
            }],
        })
    }

    /// **I5：无源占位不参与投影，因此不改变任何一个键。**
    ///
    /// 【为什么这是本轮最关键的回归】现场（REAPER 52 item）里恰好有 2 条 item 拿不到
    /// region：显示时间线有 52 条 clip，分析时间线按 clip_ids 过滤后只有 50 条。旧键
    /// 把"无源占位"也哈希成 (no_source)，于是两份投影算出两个键 —— 而它们写的是
    /// 同一个 pitch_orig_key 槽位。表现是空闲态每秒 4.5 次 INVALIDATE + 每秒 300 行
    /// [pitch:trim] + 一轮接一轮的重渲染。
    #[test]
    fn a_placeholder_clip_does_not_change_the_pitch_key() {
        let audible: Vec<serde_json::Value> = (0..6).map(audio_clip).collect();
        let without_placeholders = timeline(serde_json::Value::Array(audible.clone()));
        let mut with_placeholders = audible;
        with_placeholders.push(placeholder_clip(0));
        with_placeholders.push(placeholder_clip(1));
        let with = timeline(serde_json::Value::Array(with_placeholders));

        assert_eq!(
            build_root_pitch_key(&without_placeholders, "root"),
            build_root_pitch_key(&with, "root"),
            "占位不得进入内容键：两份投影必须算出同一个键"
        );
        assert_eq!(
            build_root_pitch_layout_key(&without_placeholders, "root"),
            build_root_pitch_layout_key(&with, "root"),
            "布局键同理：占位出现/消失不该让根数组重建"
        );
        assert_eq!(pitch_source_projection(&with, "root").count(), 6);
        assert_eq!(
            projection_fingerprint(&without_placeholders, "root"),
            projection_fingerprint(&with, "root"),
            "投影指纹只认参与组装的 clip"
        );
    }

    /// **静音改变成员 ⇒ 必须改变键**（否则"静音了但曲线还在"）。
    #[test]
    fn muting_a_clip_removes_it_from_the_projection_and_changes_the_key() {
        let mut clips: Vec<serde_json::Value> = (0..4).map(audio_clip).collect();
        let before = timeline(serde_json::Value::Array(clips.clone()));
        clips[1]["muted"] = serde_json::json!(true);
        let after = timeline(serde_json::Value::Array(clips));
        assert_ne!(
            build_root_pitch_key(&before, "root"),
            build_root_pitch_key(&after, "root"),
            "静音改变成员集合 ⇒ 键必须变，否则组装不会重跑"
        );
        assert_eq!(pitch_source_projection(&after, "root").count(), 3);
    }

    /// **有音高参考但没有源的 clip 仍然属于投影**（它会写值，不是占位）。
    #[test]
    fn a_pitch_reference_clip_without_a_source_stays_in_the_projection() {
        let mut clips: Vec<serde_json::Value> = (0..3).map(audio_clip).collect();
        let plain = timeline(serde_json::Value::Array(clips.clone()));
        clips.push(pitch_reference_clip(9));
        let with_reference = timeline(serde_json::Value::Array(clips));

        assert_eq!(pitch_source_projection(&with_reference, "root").count(), 4);
        assert_ne!(
            build_root_pitch_key(&plain, "root"),
            build_root_pitch_key(&with_reference, "root"),
            "音高参考块的内容进键 ⇒ 加一条必须改变键"
        );
    }

    /// **键对 clip 数组顺序不敏感**（排序发生在哈希之前）。
    #[test]
    fn the_content_key_is_independent_of_the_clip_array_order() {
        let clips: Vec<serde_json::Value> = (0..5).map(audio_clip).collect();
        let forward = timeline(serde_json::Value::Array(clips.clone()));
        let mut reversed_clips = clips;
        reversed_clips.reverse();
        let reversed = timeline(serde_json::Value::Array(reversed_clips));
        assert_eq!(
            build_root_pitch_key(&forward, "root"),
            build_root_pitch_key(&reversed, "root")
        );
    }
}
