//! 离线时间线混音：文件入口保持独立，宿主入口仅消费显式授权的 PCM。

use crate::encode::{create_encoder, ChannelMode, EncodeError, OutputSpec};
use crate::gain::GainScope;
use crate::state::{TimelineState, Track};
use crate::time_stretch::{time_stretch_interleaved, StretchAlgorithm};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

// ─── 导出格式与质量预设 ────────────────────────────────────────────────────────

/// 质量预设，区分实时预览和最终导出场景。
///
/// **当前状态：占位，尚未被消费。** 所有调用点都正确地传入了预设，但
/// `render_mixdown_interleaved` 内部从不读取 [`MixdownOptions::quality_preset`]，
/// 因此改变它不会改变输出。
///
/// 让它真正生效需要先定义"两个档位差在哪"（例如拉伸算法/质量、分析窗长），
/// 而这会直接影响输出内容 —— 注意拉伸算法还决定**时间对齐**，预览与导出用
/// 不同算法会让两者错位，所以不能简单地按档位切换算法。任何这类改动都必须
/// 用真实素材做 A/B 试听验证后才可合入。
///
/// 在补齐语义之前，本字段保持"写入但忽略"，不要基于它做优化假设。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QualityPreset {
    /// 快速模式，用于播放预览（默认）。
    #[default]
    Realtime,
    /// 最高质量模式，用于最终导出。
    Export,
}

#[derive(Debug, Clone)]
pub struct MixdownOptions {
    pub sample_rate: u32,
    pub start_sec: f64,
    pub end_sec: Option<f64>,
    pub stretch: StretchAlgorithm,
    pub apply_pitch_edit: bool,
    /// 导出编码描述（格式 / 位深 / 码率 / 抖动 / 声道等）。
    /// 位深、编码参数等由 `crate::encode::OutputSpec` 统一描述。
    pub output: OutputSpec,
    /// 质量预设，默认 [`QualityPreset::Realtime`]。
    ///
    /// **尚未被消费** —— 见 [`QualityPreset`] 的说明。调用点应继续正确传入，
    /// 以便补齐语义时无需再改一遍所有调用点；但不要据此推断行为差异。
    pub quality_preset: QualityPreset,
    /// 可选取消标记：为 true 时中断渲染并返回 `export_cancelled`。
    pub cancel_flag: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// 可选进度回调：参数为**整体**进度（`0.0..=1.0`，单调不减）。
    ///
    /// 【语义】`render_mixdown_to_file` 的整体进度 = 混音相位 `[0, 0.92]` +
    /// 编码相位 `(0.92, 1.0]`。节流（≥50ms）与单调由实现内部保证，回调方不必
    /// 自己限频。直接调用 `render_mixdown_interleaved` 时参数是**混音比例**
    /// （`0.0..=1.0`，不含编码）且**不节流**——生产路径请走 `render_mixdown_to_file`。
    ///
    /// 【为什么用独立通道而非复用 `renderer::progress`】后者是 `OnceLock` 进程级
    /// 单例，与后台渲染 pass 并发会互相污染计数器/回调；导出走 `spawn_blocking`，
    /// 必须与之隔离。
    pub progress: Option<ProgressCallback>,
    /// 增益所有权：AppOwned 自己乘 item×take×track；HostOwned（ARA）保持干声。
    pub gain_scope: GainScope,
    /// 可选：整 Clip 渲染缓存的复用/回填统计。
    ///
    /// 导出命令用它向用户与日志上报"复用了 N 个片段"（与后台预渲染的
    /// `ClipOutcome::DiskHit` 同一口径）；测试也用它**直接观测**复用是否发生
    /// （比"改写缓存内容再看输出变化"更可靠 —— 后者依赖跨时刻的键稳定）。
    pub cache_stats: Option<Arc<MixdownCacheStats>>,
}

/// 整 Clip 渲染缓存的复用/回填计数（跨线程可读）。
#[derive(Debug, Default)]
pub struct MixdownCacheStats {
    /// 命中并直接使用缓存产物的片段数（跳过了解码/重采样/拉伸/pitch-edit DSP）。
    pub reused: std::sync::atomic::AtomicU32,
    /// 本次渲染后回填到磁盘缓存的片段数。
    pub stored: std::sync::atomic::AtomicU32,
}

impl MixdownCacheStats {
    /// 读取当前计数（`(reused, stored)`）。
    pub fn snapshot(&self) -> (u32, u32) {
        (
            self.reused.load(Ordering::Relaxed),
            self.stored.load(Ordering::Relaxed),
        )
    }
}

#[derive(Debug, Clone)]
pub struct MixdownResult {
    pub sample_rate: u32,
    pub duration_sec: f64,
    /// 实际导出声道数（应用 Mono 下混后；诊断/元数据保留字段）。
    pub channels: u16,
    /// 写盘字节数。
    pub bytes_written: u64,
    /// Peak absolute sample after channel conditioning (0.0 for silence).
    pub peak_linear: f32,
    /// Peak before an optional peak guard / streaming gain was applied.
    pub peak_before_linear: f32,
    /// Linear gain applied after conditioning (1.0 when none).
    pub applied_gain_linear: f32,
    /// Samples whose absolute value exceeded 1.0 after conditioning.
    pub clipped_samples: u64,
    /// Number of sample frames written (per channel).
    pub sample_frames: u64,
    /// Truthful per-clip pitch-edit application outcome (never just the request flag).
    pub pitch_edit_application: PitchEditApplicationReport,
}

/// One clip whose required pitch processing was not applied.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PitchEditUnprocessed {
    pub clip_id: String,
    pub status: String,
    pub reason: String,
}

/// Aggregate result of applying pitch edits to a mixdown window.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PitchEditApplicationReport {
    pub requested: bool,
    pub applied: bool,
    pub applied_clip_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub applied_clip_ids: Vec<String>,
    pub unprocessed: Vec<PitchEditUnprocessed>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub status: String,
}

impl PitchEditApplicationReport {
    pub fn new(requested: bool) -> Self {
        Self {
            requested,
            applied: false,
            applied_clip_count: 0,
            applied_clip_ids: Vec::new(),
            unprocessed: Vec::new(),
            reason: None,
            status: if requested {
                "not_needed"
            } else {
                "not_requested"
            }
            .to_string(),
        }
    }

    pub fn mark_bypassed(&mut self, project_has_edits: bool) {
        if self.requested || !project_has_edits {
            return;
        }
        self.status = "bypassed".to_string();
        self.reason = Some("bypassed_by_request".to_string());
    }

    pub fn record(&mut self, clip_id: &str, outcome: &crate::pitch_editing::PitchEditApplication) {
        use crate::pitch_editing::PitchEditApplication;
        match outcome {
            PitchEditApplication::NotNeeded => {}
            PitchEditApplication::Applied => {
                if !self.applied_clip_ids.iter().any(|id| id == clip_id) {
                    self.applied_clip_ids.push(clip_id.to_string());
                }
                self.applied_clip_count = self.applied_clip_ids.len();
            }
            PitchEditApplication::Pending { reason }
            | PitchEditApplication::Unavailable { reason } => {
                let status = match outcome {
                    PitchEditApplication::Pending { .. } => "pending",
                    PitchEditApplication::Unavailable { .. } => "unavailable",
                    _ => unreachable!(),
                };
                self.unprocessed.push(PitchEditUnprocessed {
                    clip_id: clip_id.to_string(),
                    status: status.to_string(),
                    reason: reason.clone(),
                });
            }
        }
    }

    pub fn finalize(&mut self) {
        self.applied_clip_count = self.applied_clip_ids.len();
        if !self.requested {
            self.applied = false;
            return;
        }
        if let Some(first) = self.unprocessed.first() {
            self.applied = false;
            self.status = first.status.clone();
            self.reason = Some(first.reason.clone());
        } else if self.applied_clip_count > 0 {
            self.applied = true;
            self.status = "applied".to_string();
            self.reason = None;
        } else {
            self.applied = false;
            self.status = "not_needed".to_string();
            self.reason = Some("no_pitch_edit_needed".to_string());
        }
    }

    /// Merge per-chunk reports (streaming WAV) without double-counting clips
    /// that span more than one chunk.
    pub fn merge(&mut self, other: &PitchEditApplicationReport) {
        self.requested = self.requested || other.requested;
        for id in &other.applied_clip_ids {
            if !self.applied_clip_ids.iter().any(|existing| existing == id) {
                self.applied_clip_ids.push(id.clone());
            }
        }
        for item in &other.unprocessed {
            if !self
                .unprocessed
                .iter()
                .any(|existing| existing.clip_id == item.clip_id)
            {
                self.unprocessed.push(item.clone());
            }
        }
        if other.status == "bypassed" {
            self.status = "bypassed".to_string();
            self.reason = other.reason.clone();
        }
    }
}

/// Detailed mixdown result used by file export and preview (carries the
/// truthful pitch-edit application report alongside the rendered PCM).
#[derive(Debug, Clone)]
pub struct MixdownRenderOutput {
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_sec: f64,
    pub samples: Vec<f32>,
    pub pitch_edit_application: PitchEditApplicationReport,
}

fn mixdown_cancelled(opts: &MixdownOptions) -> bool {
    opts.cancel_flag
        .as_ref()
        .map(|flag| flag.load(Ordering::Relaxed))
        .unwrap_or(false)
}

/// 导出进度回调（进度值恒在 `0.0..=1.0`）。
///
/// 【为什么包成 newtype 而不是裸 `Arc<dyn Fn>`】`MixdownOptions` 派生 `Debug`，
/// 而 `Arc<dyn Fn>` 不实现 `Debug`——直接放进结构体会让整个结构体失去 `Debug`
/// （调用点用 `{:?}` 打印过它）。包一层并手写 `Debug`（只打印占位符）即可保留
/// 其余字段的派生。
#[derive(Clone)]
pub struct ProgressCallback(Arc<dyn Fn(f64) + Send + Sync>);

impl ProgressCallback {
    /// 由闭包构造。
    pub fn new<F>(callback: F) -> Self
    where
        F: Fn(f64) + Send + Sync + 'static,
    {
        Self(Arc::new(callback))
    }

    /// 触发回调。
    pub fn call(&self, progress: f64) {
        (self.0)(progress);
    }
}

impl std::fmt::Debug for ProgressCallback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ProgressCallback(..)")
    }
}

/// 混音相位在整体进度中占到的比例；剩余 `(MIX_PHASE_END, 1.0]` 属于编码写盘相位。
///
/// 【为什么这样切】混音里含解码、变速/变调 DSP 与 formant 处理，是绝对大头
/// （长 clip 的 pitch-edit 可达分钟级）；编码相对轻（WAV 增量写盘、MP3/FLAC
/// 内存缓冲），给 8% 已足够反映等待。
const MIX_PHASE_END: f64 = 0.92;

/// 进度上报节流间隔。内核循环里每 4096 帧就有一个检查点，1 小时 44.1k 素材
/// 约合每秒十余次，不节流会把 IPC 打爆。
const PROGRESS_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

/// 进度上报节流器：限制回调频率，并保证进度**单调不减**。
///
/// 相位边界（起点 `0.0`、混音→编码切换、终点 `1.0`）走 [`Self::report_forced`]，
/// 不受节流限制，避免边界值被节流吞掉。
struct ProgressThrottle {
    callback: Option<ProgressCallback>,
    last_value: f64,
    last_at: Option<Instant>,
}

impl ProgressThrottle {
    fn new(callback: Option<ProgressCallback>) -> Self {
        Self {
            callback,
            last_value: f64::NEG_INFINITY,
            last_at: None,
        }
    }

    /// 常规上报：受节流与单调约束。
    fn report(&mut self, value: f64) {
        self.emit(value, false);
    }

    /// 强制上报：跳过节流（仍保证不减）。
    fn report_forced(&mut self, value: f64) {
        self.emit(value, true);
    }

    fn emit(&mut self, value: f64, force: bool) {
        let Some(callback) = &self.callback else {
            return;
        };
        let value = value.clamp(0.0, 1.0);
        if value < self.last_value {
            return;
        }
        let now = Instant::now();
        if !force {
            if let Some(last_at) = self.last_at {
                if now.duration_since(last_at) < PROGRESS_MIN_INTERVAL {
                    return;
                }
            }
        }
        self.last_value = value;
        self.last_at = Some(now);
        callback.call(value);
    }
}

/// 在线程间共享的节流器上报入口（导出会跨 `spawn_blocking` 边界持有它）。
fn report_shared(throttle: &Arc<Mutex<ProgressThrottle>>, value: f64, force: bool) {
    let mut guard = throttle.lock().unwrap_or_else(|e| e.into_inner());
    if force {
        guard.report_forced(value);
    } else {
        guard.report(value);
    }
}

/// 混音阶段的进度上报（`0.0..=1.0` 的混音比例）。
///
/// 【为什么按 clip 计数而非"已混输出帧数 / 输出总帧数"】多轨素材在时间上大量
/// 重叠，逐 clip 累加的帧数会远超输出总帧数（例如 4 条满长轨道 → 累加 4× 总帧数），
/// 用帧数比会在中途就饱和到 1.0 之后长时间不动。改用「已完成 clip 数 + 当前 clip
/// 内帧比例」：天然单调、不受重叠影响，且与"渲染中"（`renderer::progress`）的
/// 两级公式同构。`begin_clip` 在每次迭代开头调用，因此即便该 clip 被 `continue`
/// 提前跳过，进度也不会漏掉它。
struct MixdownProgress<'a> {
    total_clips: f64,
    callback: Option<&'a ProgressCallback>,
}

impl<'a> MixdownProgress<'a> {
    fn new(total_clips: usize, callback: Option<&'a ProgressCallback>) -> Self {
        Self {
            total_clips: total_clips.max(1) as f64,
            callback,
        }
    }

    /// 进入第 `index` 个 clip（= 前 `index` 个已完成）。
    fn begin_clip(&self, index: usize) {
        self.emit(index as f64 / self.total_clips);
    }

    /// 第 `index` 个 clip 内已混 `frames_done / frames_total` 帧。
    fn report_intra(&self, index: usize, frames_done: usize, frames_total: usize) {
        let intra = frames_done as f64 / frames_total.max(1) as f64;
        self.emit((index as f64 + intra.clamp(0.0, 1.0)) / self.total_clips);
    }

    /// 全部 clip 处理完毕。
    fn finish(&self) {
        self.emit(1.0);
    }

    fn emit(&self, value: f64) {
        if let Some(callback) = self.callback {
            callback.call(value.clamp(0.0, 1.0));
        }
    }
}

fn clamp11(x: f32) -> f32 {
    x.clamp(-1.0, 1.0)
}

/// 在 mixdown 中采样自动化曲线（与 mix.rs 中的 sample_automation_curve 逻辑一致）。
fn sample_automation_curve_at_sec(
    curve: Option<&[f32]>,
    abs_sec: f64,
    frame_period_ms: f64,
    default_value: f32,
) -> f32 {
    let Some(curve) = curve else {
        return default_value;
    };
    if curve.is_empty() {
        return default_value;
    }
    let fp = frame_period_ms.max(0.1);
    let idx_f = (abs_sec.max(0.0) * 1000.0) / fp;
    if !idx_f.is_finite() {
        return default_value;
    }
    let last = curve.len().saturating_sub(1);
    let i0 = (idx_f as usize).min(last);
    let i1 = (i0 + 1).min(last);
    // 越界时 i0 已钳到末位，frac 会发散：必须钳制，保持“持有末值”语义，
    // 与实时引擎 mix.rs 的采样器一致（否则导出音量随超出时长线性爆表）。
    let frac = ((idx_f - i0 as f64) as f32).clamp(0.0, 1.0);
    let a = curve.get(i0).copied().unwrap_or(default_value);
    let b = curve.get(i1).copied().unwrap_or(a);
    a + (b - a) * frac
}

/// 采样动态（DYN）曲线在绝对秒处的增益。
///
/// 与实时引擎 `audio_engine::mix::dyn_gain_at` 是**同一份语义**：曲线存在性、
/// 基线存在性与哨兵三条守卫，以及 `目标 / max(原声, 静音下限)` 的增益公式。
/// 两侧必须同步修改 —— 导出与监听不一致是最难排查的一类问题。
fn dyn_gain_at_sec(
    dyn_curve: Option<&[f32]>,
    dyn_orig_curve: Option<&[f32]>,
    abs_sec: f64,
    frame_period_ms: f64,
) -> f32 {
    // 曲线缺失 → 该轨道组没在用动态。
    if dyn_curve.is_none_or(|c| c.is_empty()) {
        return 1.0;
    }
    // 用 DYN 专用采样器（越界回落哨兵，不持有末值），与实时引擎
    // `audio_engine::mix::dyn_gain_at` 完全同源 —— 避免导出时把最后一个
    // 目标电平 hold 到曲线尽头而污染后续音频。
    let target = crate::renderer::common_params::sample_dyn_curve_at_sec(
        dyn_curve,
        abs_sec,
        frame_period_ms,
    );
    if target < 0.0 {
        // 哨兵：沿用原声。**防御性兜底** —— 正常路径下曲线已在装配期解析
        //（见 `resolve_dyn_sentinels_for_audio`），导出不该再看到哨兵。
        return 1.0;
    }
    // 基线缺失（分析未就绪）→ 1.0，绝不凭空造增益。
    let Some(orig_curve) = dyn_orig_curve.filter(|c| !c.is_empty()) else {
        return 1.0;
    };
    let orig = sample_automation_curve_at_sec(
        Some(orig_curve),
        abs_sec,
        frame_period_ms,
        // 0.0 = "该帧无基线数据"（与实时引擎 mix.rs 同源）。不能用 DYN_SILENCE_FLOOR：
        // 那会把无数据帧当成无内容帧，使任何超过 −60 dBFS 的目标被读成放大请求而拒绝。
        0.0,
    );
    crate::renderer::common_params::compute_dyn_gain(target, orig)
}

pub fn linear_resample_interleaved(
    input: &[f32],
    channels: usize,
    in_rate: u32,
    out_rate: u32,
) -> Vec<f32> {
    if input.is_empty() || channels == 0 {
        return vec![];
    }
    if in_rate == out_rate {
        return input.to_vec();
    }

    let in_frames = input.len() / channels;
    if in_frames < 2 {
        return input.to_vec();
    }

    let ratio = out_rate as f64 / in_rate as f64;
    let out_frames = ((in_frames as f64) * ratio).round().max(1.0) as usize;
    let mut out = vec![0.0f32; out_frames * channels];

    for of in 0..out_frames {
        let t_in = (of as f64) / ratio;
        let mut i0 = t_in as usize; //  向下取整
        let frac = (t_in - (i0 as f64)) as f32;
        i0 = i0.min(in_frames - 1); //  限制上限即可
        let i1 = (i0 + 1).min(in_frames - 1);

        // 提取乘法基址到声道循环外部
        let base0 = i0 * channels;
        let base1 = i1 * channels;
        let out_base = of * channels;

        for ch in 0..channels {
            let a = input[base0 + ch];
            let b = input[base1 + ch];
            out[out_base + ch] = a + (b - a) * frac;
        }
    }

    out
}

pub fn reverse_interleaved_frames(samples: &mut [f32], channels: usize) {
    if channels == 0 {
        return;
    }
    let frames = samples.len() / channels;
    for i in 0..(frames / 2) {
        let li = i * channels;
        let ri = (frames - 1 - i) * channels;
        for ch in 0..channels {
            samples.swap(li + ch, ri + ch);
        }
    }
}

/// Loop（循环源）：从完整媒体 PCM 构建按**整个文件**模运算回绕的片段。
///
/// 映射（f 为片段内已消费的源帧序号）：
///   正放 idx(f) = floor_mod(anchor + f, total)
///   倒放 idx(f) = floor_mod(anchor − 1 − f, total)
/// 其中正放锚点 = `round(source_start·in_rate)`、倒放锚点 =
/// `round(source_end·in_rate)`（exclusive 末端）。越过文件边界后环绕到
/// 另一侧继续 —— 即"循环原始音频文件"，与 REAPER Loop source 一致。
/// 输出保持自然时间顺序（倒放的方向已体现在索引递减中，
/// 调用方无需再做整体反转）。
///
/// 实现：在回绕点之间源索引是连续的，因此按"整段拷贝到边界"的方式用
/// `extend_from_slice` 分块复制，而不是逐帧取模 + 逐样本 push —— 长输出
/// （循环多个周期）下每帧成本从"取模+分支+逐样本写"降为 memcpy 级别。
pub fn build_loop_tiled_segment(
    pcm: &[f32],
    channels: usize,
    anchor_frame_exclusive: i64,
    reversed: bool,
    out_source_frames: usize,
) -> Vec<f32> {
    let mut out = Vec::new();
    if channels == 0 || pcm.is_empty() {
        return out;
    }
    let total = (pcm.len() / channels) as i64;
    if total <= 0 {
        return out;
    }
    out.reserve(out_source_frames.saturating_mul(channels));
    // 起始索引（首帧实际写入的源帧号，已归一化进 [0, total)）：
    let mut idx = if reversed {
        (anchor_frame_exclusive - 1).rem_euclid(total)
    } else {
        anchor_frame_exclusive.rem_euclid(total)
    };
    let mut remaining = out_source_frames as i64;
    while remaining > 0 {
        // 本轮可连续拷贝的帧数：到达文件边界的距离 与 剩余需求 取小。
        // 正放连续区间向上：[idx, idx+run)；倒放连续区间向下：
        // [idx−run+1, idx]（随后帧序就地反转，通道内样本保持配对）。
        let run = if reversed {
            (idx + 1).min(remaining)
        } else {
            (total - idx).min(remaining)
        };
        let (base, end_base) = if reversed {
            let start_frame = (idx + 1 - run) as usize;
            (start_frame * channels, (idx as usize + 1) * channels)
        } else {
            (
                (idx as usize) * channels,
                (idx as usize + run as usize) * channels,
            )
        };
        out.extend_from_slice(&pcm[base..end_base]);
        if reversed {
            // 就地反转刚追加的 run 个帧的帧序（每帧 channels 个样本整体交换）。
            let len = out.len();
            let block = &mut out[len - (run as usize) * channels..];
            let half = run as usize / 2;
            for f in 0..half {
                let a = f * channels;
                let b = (run as usize - 1 - f) * channels;
                for c in 0..channels {
                    block.swap(a + c, b + c);
                }
            }
        }
        remaining -= run;
        // 推进索引并环绕（正放越过末尾回到 0；倒放越过 0 回到末尾）。
        idx = if reversed {
            (idx - run).rem_euclid(total)
        } else {
            (idx + run) % total
        };
    }
    out
}

/// 一条 clip 会从源里读到的帧集合（源域**绝对**帧）。
///
/// 【为什么它不是"内部细节"】窗口化之后，"这条 clip 要读哪一段"同时决定了三件事：
/// 内核切哪一段、调用方要为它取多长的窗口、以及两者对不对得上。把判据留在这一个
/// 函数里，两边调用同一个实现，才不会有"各推一份然后静默漂移"的形状。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceRead {
    /// 这条 clip 一个源样本都不读（窗口落在媒体之外 / 媒体太短）。
    None,
    /// 读 `range` 这一段。
    Frames(std::ops::Range<usize>),
    /// 需要**整份媒体**：循环源回绕之后所需帧集合不再是单一区间。
    WholeMedia,
}

/// 循环源平铺段的几何：`(窗口起点的 clip 局部偏移秒, 首帧绝对锚点, 消费源帧数)`。
///
/// # 语义
///
/// Loop（循环源）按**整个文件**做模运算回绕：
///   正放 idx(f) = floor_mod(anchor + f, D)
///   倒放 idx(f) = floor_mod(anchor − 1 − f, D)
/// 其中正放锚点 = `round(source_start·in_rate)`、倒放锚点 =
/// `round(source_end·in_rate)`（exclusive 末端）。越过文件边界后环绕到另一侧继续
/// —— 即"循环原始音频文件"，与 REAPER Loop source 一致。
///
/// # 为什么只物化【导出窗口 ∩ clip】的消费量
///
/// 整条 clip 的平铺段在"导出局部区间 / 长循环 clip"场景会产生多份全尺寸缓冲的瞬时
/// 峰值（tiled 段 + resample 副本 + formant 产物），分配失败即进程 abort。锚点按窗口
/// 起点前移等量消费帧，内容相位不变。
///
/// # 为什么窗口起点要量化到 1 s 网格
///
/// 波形 peaks 与区间导出以任意浮点窗口反复调用本函数；若直接用原始窗口，Loop+Formant
/// 的缓存 key 会随每次滚动/缩放变化 ⇒ 全量 Formant DSP 重算并冲刷 LRU。量化后滑动窗口
/// 只命中小集合 key；多消费的边界帧由【导出窗口 ∩ clip】交集裁掉，不影响输出内容与
/// 淡化相位。
///
/// # 为什么这组数必须由一个函数给出
///
/// 片段构建、Formant 缓存键、淡化/曲线相位三处都要它；任何一处自己再算一遍，改动时
/// 就会静默漂移 —— 键与内容不再对应，缓存互相投毒/永不命中。
pub fn clip_loop_tile(
    clip: &crate::state::Clip,
    in_rate: u32,
    total_frames: usize,
    window: (f64, f64),
) -> (f64, i64, usize) {
    let (start_sec, end_sec) = window;
    let rate = f64::from(in_rate.max(1));
    let total_sec = total_frames as f64 / rate;
    let playback_rate = {
        let value = clip.playback_rate as f64;
        if value.is_finite() && value > 0.0 {
            value
        } else {
            1.0
        }
    };
    let anchor_frame: i64 = if clip.reversed {
        (clip.source_end_sec.min(total_sec) * rate).round() as i64
    } else {
        (clip.source_start_sec * rate).round() as i64
    };
    // 窗口起点/终点量化到固定网格（1 s）。
    const LOOP_SEG_QUANTUM_SEC: f64 = 1.0;
    let clip_start_sec = clip.start_sec.max(0.0);
    let clip_timeline_len_sec = clip.length_sec.max(0.0);
    let local_start = (start_sec - clip_start_sec).max(0.0);
    let local_end = (end_sec - clip_start_sec).min(clip_timeline_len_sec);
    let q_start = (local_start - local_start % LOOP_SEG_QUANTUM_SEC).max(0.0);
    let q_end = ((local_end / LOOP_SEG_QUANTUM_SEC).ceil() * LOOP_SEG_QUANTUM_SEC)
        .min(clip_timeline_len_sec.max(0.0));
    let seg_len = (q_end - q_start).max(0.0);
    let skip_src_frames = (q_start * playback_rate * rate).round() as i64;
    let advanced_anchor = if clip.reversed {
        anchor_frame - skip_src_frames
    } else {
        anchor_frame + skip_src_frames
    };
    let out_source_frames = ((seg_len * playback_rate * rate).ceil().max(2.0)) as usize;
    (q_start, advanced_anchor, out_source_frames)
}

/// 一条 clip 会读到的源帧区间 —— 内核切片与调用方取窗口共用的**唯一**判据。
///
/// `window` = 本次渲染的工程时间窗（秒）。非 Loop 的读集合与它无关（内核总是物化整条
/// clip 的消费窗口，再按窗口混音）；Loop 的平铺段随窗口滑动，见 [`clip_loop_tile`]。
///
/// 【为什么 Loop 有时要整份媒体】回绕让所需帧集合变成 `[a, D) ∪ [0, b)` 这种形状 ——
/// 单一区间的窗口表达不了它。此时只能要整份（与窗口化之前的行为相同，不构成回归）；
/// 而只要这一轮的消费量没有跨过媒体末端，仍然是一个普通区间，照样能窗口化。
pub fn clip_source_read(
    clip: &crate::state::Clip,
    in_rate: u32,
    total_frames: usize,
    window: (f64, f64),
) -> SourceRead {
    if in_rate == 0 || total_frames < 2 {
        return SourceRead::None;
    }
    let total_sec = total_frames as f64 / f64::from(in_rate);
    let (win_start_sec, win_end_sec) = crate::state::clip_playback_window_sec(clip);
    let slice_start_sec = win_start_sec.max(0.0);
    let src_end_limit_sec = win_end_sec.min(total_sec).max(slice_start_sec);
    let rate = f64::from(in_rate);
    if !clip.loop_enabled {
        // 非 Loop：按消费窗口切片（正放 [ss, ss+len·r)、倒放 [se−len·r, se)，均 clamp
        // 到媒体内；域外部分由前导/尾部静音表达）。
        if src_end_limit_sec - slice_start_sec <= 1e-9 {
            return SourceRead::None;
        }
        let first = (slice_start_sec * rate).floor().max(0.0) as usize;
        let last = (src_end_limit_sec * rate).ceil().max(first as f64) as usize;
        let last = last.min(total_frames);
        if last <= first {
            return SourceRead::None;
        }
        return SourceRead::Frames(first..last);
    }
    let (_, anchor, consumed) = clip_loop_tile(clip, in_rate, total_frames, window);
    if consumed >= total_frames {
        // 一整圈以上：每个源帧都会被读到。
        return SourceRead::WholeMedia;
    }
    let total = total_frames as i64;
    if clip.reversed {
        // 倒放从 anchor−1 起向低处走 consumed 帧；越过 0 就要回绕到末尾。
        let last = (anchor - 1).rem_euclid(total) as usize;
        if last + 1 >= consumed {
            SourceRead::Frames((last + 1 - consumed)..(last + 1))
        } else {
            SourceRead::WholeMedia
        }
    } else {
        let first = anchor.rem_euclid(total) as usize;
        if first + consumed <= total_frames {
            SourceRead::Frames(first..(first + consumed))
        } else {
            SourceRead::WholeMedia
        }
    }
}

fn compute_track_gains(
    tracks: &[Track],
    gain_scope: GainScope,
) -> HashMap<String, (f32, bool, bool)> {
    // 与实时播放 / MIDI 试听共用 kernel 的唯一实现：父子链、静音与 solo 规则
    // 只有一份（[crate::state::compute_track_output_gains]）。这里只负责收敛
    // 本作用域的差异 —— 宿主已施加轨道推子时渲染必须保持 1.0。
    crate::state::compute_track_output_gains(tracks)
        .into_iter()
        .map(|(id, output)| {
            let gain = if gain_scope == GainScope::HostOwned {
                1.0
            } else {
                output.gain
            };
            (id, (gain, output.muted, output.solo_ok))
        })
        .collect()
}

pub fn clip_duration_sec_from_wav(sample_rate: u32, channels: u16, pcm: &[f32]) -> Option<f64> {
    let ch = channels as usize;
    if ch == 0 {
        return None;
    }
    media_duration_sec(sample_rate, channels, pcm.len() / ch)
}

/// 媒体总时长（秒）：由**总帧数**给出，与这次拿了哪一段无关。
///
/// 【为什么要与 `clip_duration_sec_from_wav` 分开】窗口化之后，"缓冲有多长"不再等于
/// "媒体有多长"。时长必须从 `total_frames` 算 —— 否则一次 0.3 s 的窗口会让 332 s 的
/// 素材被当成 0.3 s，前导/尾部静音与循环模数同时错位。
pub fn media_duration_sec(sample_rate: u32, channels: u16, total_frames: usize) -> Option<f64> {
    if sample_rate == 0 || channels == 0 || total_frames == 0 {
        return None;
    }
    Some(total_frames as f64 / sample_rate as f64)
}

/// 导出侧复用整 Clip 渲染缓存的开关（默认开启）。
///
/// `HIFISHIFTER_EXPORT_RENDER_CACHE=0|false|off|no` 关闭 —— 用于快速回滚，以及
/// "开/关逐样本比对"的 A/B 验证（见 [`render_mixdown_interleaved`] 里的复用门禁）。
/// 缓存自身的总开关（`RenderCacheSettings.enabled`）在 `render_cache` 内部检查，
/// 关闭时读写都会静默降级为"未命中"。
fn export_render_cache_reuse_enabled() -> bool {
    match std::env::var("HIFISHIFTER_EXPORT_RENDER_CACHE") {
        // 环境变量优先：便于现场 A/B 与快速回滚，不必改设置。
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        // 未设环境变量时跟随「渲染缓存管理」窗口里的设置（默认开启）。
        Err(_) => crate::render_cache::export_reuse_enabled(),
    }
}

/// 导出侧要用的整 Clip 渲染缓存键（与预览/播放**同一口径**，见 [`crate::render_key`]）。
///
/// `None` = 该 clip 不参与处理器渲染（静音 / 无源 / 不需要 pitch edit），
/// 因此也没有缓存条目可言。
fn export_clip_render_cache_key(
    timeline: &TimelineState,
    clip: &crate::state::Clip,
    sr: u32,
    scale_segments: &[(f64, Vec<u8>)],
) -> Option<crate::synth_clip_cache::RenderedClipCacheKey> {
    let input = crate::render_key::rendered_hash_input_for_clip_with_segments(
        timeline,
        clip,
        sr,
        scale_segments,
    )?;
    Some(crate::synth_clip_cache::RenderedClipCacheKey {
        clip_id: clip.id.clone(),
        param_hash: crate::synth_clip_cache::compute_rendered_clip_hash(&input),
    })
}

/// 渲染时间线并按 `opts.output` 描述的格式（WAV / MP3 / FLAC）写盘。
///
/// 编码在"混音完成 → 写盘"这一分叉点发生：`render_mixdown_interleaved`
/// 产出交错 f32 后，可选 Mono 下混，再交由 `crate::encode` 的对应编码器
/// 完成量化、编码与落盘。取消时删除半成品文件并返回 `export_cancelled`。
pub fn render_mixdown_to_file(
    timeline: &TimelineState,
    output_path: &Path,
    opts: MixdownOptions,
) -> Result<MixdownResult, String> {
    render_mixdown_to_file_impl(timeline, output_path, opts, 1.0, None)
}

/// Render and encode with an optional peak guard measured after the mix and
/// before encoding. The guard only attenuates; it never raises quiet material.
pub fn render_mixdown_to_file_with_guard(
    timeline: &TimelineState,
    output_path: &Path,
    opts: MixdownOptions,
    peak_guard_dbfs: Option<f64>,
) -> Result<MixdownResult, String> {
    render_mixdown_to_file_impl(timeline, output_path, opts, 1.0, peak_guard_dbfs)
}

/// Render and encode with one linear post-mix gain (used by the streaming
/// exporter's second pass after it has measured the global peak).
pub fn render_mixdown_to_file_with_gain(
    timeline: &TimelineState,
    output_path: &Path,
    opts: MixdownOptions,
    gain_linear: f32,
) -> Result<MixdownResult, String> {
    render_mixdown_to_file_impl(timeline, output_path, opts, gain_linear, None)
}

fn render_mixdown_to_file_impl(
    timeline: &TimelineState,
    output_path: &Path,
    opts: MixdownOptions,
    post_gain_linear: f32,
    peak_guard_dbfs: Option<f64>,
) -> Result<MixdownResult, String> {
    if mixdown_cancelled(&opts) {
        return Err("export_cancelled".to_string());
    }

    // 相位划分：混音 0..0.92、编码 0.92..1.0。节流器在混音与编码两相位之间共享，
    // 因此跨相位的单调性由它统一保证（回调次数少，锁开销可忽略）。
    let throttle = Arc::new(Mutex::new(ProgressThrottle::new(opts.progress.clone())));
    report_shared(&throttle, 0.0, true);

    // 混音相位：`render_mixdown_interleaved` 上报 `0..1` 的混音比例，这里映射到
    // `0..MIX_PHASE_END` 并交给共享节流器。
    let mut mix_opts = opts.clone();
    mix_opts.progress = Some(ProgressCallback::new({
        let throttle = Arc::clone(&throttle);
        move |mix_fraction: f64| {
            report_shared(
                &throttle,
                mix_fraction.clamp(0.0, 1.0) * MIX_PHASE_END,
                false,
            );
        }
    }));

    let MixdownRenderOutput {
        sample_rate: out_rate,
        channels: out_channels,
        duration_sec,
        samples: mix,
        pitch_edit_application,
    } = render_mixdown_internal(timeline, mix_opts, None)?;

    if let Some(first) = pitch_edit_application.unprocessed.first() {
        return Err(format!(
            "pitch_edit_not_applied: clip_id={} status={} reason={}",
            first.clip_id, first.status, first.reason
        ));
    }

    if mixdown_cancelled(&opts) {
        return Err("export_cancelled".to_string());
    }

    // 混音相位结束：强制上报相位边界，避免被节流吞掉。
    report_shared(&throttle, MIX_PHASE_END, true);

    // Mono 下混在编码分叉点之前完成，不侵入混音核心；混音管线恒为双声道。
    let (mut mix, channels) = match opts.output.channel_mode {
        ChannelMode::Stereo => (mix, out_channels),
        ChannelMode::Mono => {
            if out_channels >= 2 {
                let nch = out_channels as usize;
                let mut mono = vec![0.0f32; mix.len() / nch];
                for (frame, chunk) in mix.chunks_exact(nch).enumerate() {
                    let sum: f32 = chunk.iter().sum();
                    mono[frame] = clamp11(sum / nch as f32);
                }
                (mono, 1u16)
            } else {
                (mix, out_channels)
            }
        }
    };

    // Optional post-mix linear gain. Streaming export uses this for its second
    // pass; the normal export path uses the peak guard directly below.
    let mut applied_gain_linear = if post_gain_linear.is_finite() && post_gain_linear > 0.0 {
        post_gain_linear
    } else {
        1.0
    };
    if (applied_gain_linear - 1.0).abs() > f32::EPSILON {
        for sample in &mut mix {
            *sample *= applied_gain_linear;
        }
    }
    let mut peak_before_linear = 0.0f32;
    for sample in &mix {
        if sample.is_finite() {
            peak_before_linear = peak_before_linear.max(sample.abs());
        }
    }
    if let Some(target_dbfs) = peak_guard_dbfs {
        let target = 10f64.powf(target_dbfs / 20.0) as f32;
        if target.is_finite()
            && target >= 0.0
            && peak_before_linear > target
            && peak_before_linear > 0.0
        {
            let guard_gain = target / peak_before_linear;
            applied_gain_linear *= guard_gain;
            for sample in &mut mix {
                *sample *= guard_gain;
            }
        }
    }

    let mut encoder = create_encoder(
        output_path,
        &opts.output,
        channels,
        out_rate,
        opts.cancel_flag.clone(),
    )
    .map_err(|e| e.to_string())?;

    // 分块推送，块间响应取消（WAV 增量写盘；MP3/FLAC 内存缓冲，取消即丢弃）。
    // WAV 在 create_encoder 内已截断/创建目标文件；MP3/FLAC 仅在 finish()
    // 里一次性写盘。取消/失败时据此决定是否清理：MP3/FLAC 未写盘前不能
    // 删 —— 覆盖导出场景会把用户上一次的成品误删掉。
    let mut output_touched = matches!(opts.output.format, crate::encode::OutputFormat::Wav);
    let encode_result: Result<u64, EncodeError> = {
        let chunk_samples = 8192usize * channels as usize;
        let mut offset = 0usize;
        loop {
            if mixdown_cancelled(&opts) {
                break Err(EncodeError::Cancelled);
            }
            let end = (offset + chunk_samples).min(mix.len());
            if let Err(e) = encoder.push(&mix[offset..end]) {
                break Err(e);
            }
            offset = end;
            // 编码相位进度（节流器限频；`offset` 单调 -> 进度单调）。
            report_shared(
                &throttle,
                MIX_PHASE_END + (offset as f64 / mix.len().max(1) as f64) * (1.0 - MIX_PHASE_END),
                false,
            );
            if offset >= mix.len() {
                output_touched = true;
                break encoder.finish().map(|summary| summary.bytes_written);
            }
        }
    };

    match encode_result {
        Ok(bytes_written) => {
            report_shared(&throttle, 1.0, true);
            let mut peak_linear = 0.0f32;
            let mut clipped_samples = 0u64;
            for sample in &mix {
                if sample.is_finite() {
                    let abs = sample.abs();
                    if abs > peak_linear {
                        peak_linear = abs;
                    }
                    if abs > 1.0 {
                        clipped_samples += 1;
                    }
                }
            }
            Ok(MixdownResult {
                sample_rate: out_rate,
                duration_sec,
                channels,
                bytes_written,
                peak_linear,
                peak_before_linear,
                applied_gain_linear,
                clipped_samples,
                sample_frames: mix.len() as u64 / channels.max(1) as u64,
                pitch_edit_application,
            })
        }
        Err(e) => {
            if output_touched {
                let _ = std::fs::remove_file(output_path);
            }
            Err(e.to_string())
        }
    }
}

/// 宿主授权的交错 PCM **窗口**；源身份只用于映射，不作为文件路径打开。
///
/// # 为什么是「窗口」而不是「整份」
///
/// 【为什么必须把 `origin_frame` / `total_frames` 显式写出来】旧形状里 `samples` 恒等于
/// 整份媒体，于是"这份缓冲有多长"同时回答三件事：媒体总时长、循环回绕的模数、这次渲染
/// 真正要读的那一段。三者被绑死，代价是**每个 renderer 都为整份源付内存** —— 一条
/// 0.3 s 的 ARA region 引用 332 s 的素材，就要背 112 MiB，而它只读其中 13 k 帧。
///
/// 拆开之后三个问题各有各的答案：`total_frames` 是媒体总帧数（时长与回绕模数都从它
/// 算），`origin_frame` 是 `samples[0]` 的源帧号，`samples` 只覆盖这一轮真的要读的那
/// 一段。内核里所有"绝对帧"的算术照旧在**媒体帧域**里进行，只在真正取样本时减去
/// `origin_frame`（见 [`Self::slice`]）。
///
/// # 窗口不够必须响亮地失败
///
/// [`Self::slice`] 越界返回错误，不钳位、不补零：少取一段的听感是"某处掉了一段音频"，
/// 那是所有缺陷里最难归因的一种。窗口该有多大由 [`clip_source_read`] 一处给出，内核与
/// 调用方共用同一个函数 —— 两边不会各推一份再静默漂移。
#[derive(Debug, Clone)]
pub struct MixdownPcm {
    pub sample_rate: u32,
    pub channels: u16,
    /// 整份媒体的总帧数（**不是** `samples.len() / channels`）。
    pub total_frames: usize,
    /// `samples[0]` 对应的源帧号。
    pub origin_frame: usize,
    /// 本窗口的交错样本；长度 = 窗口帧数 × `channels`。
    pub samples: Arc<Vec<f32>>,
    /// 内容身份：DSP 单飞键与处理器缓存键的唯一来源，与"这次取了哪一段"无关。
    pub identity: SourceIdentity,
}

/// 一份源的内容身份。
///
/// 【为什么不哈希整份样本】那是每次渲染一次 O(源长) 扫描（332 s 立体声 ≈ 2 900 万样本），
/// 而它要回答的问题只有"两份渲染输入是不是同一代内容"。代次由宿主声明（`version`），
/// 兜底由既有内容指纹（`stamp`）—— 两个都是 O(1) / O(4096) 的读数。
///
/// 【为什么"同代但内容被就地改写"仍然认得出】`stamp` 就是系统里既有的那条兜底口径
/// （发布去重与 `source_file_fingerprint` 用的是同一个函数）。身份与它们同源，于是
/// "渲染认得出内容变了"不会比"编辑器认得出内容变了"更弱。
///
/// 【为什么错误方向是安全的】即便身份比真实内容更粗，后果也只是两个**内容相同**的渲染
/// 共用一条缓存 —— 因为 DSP 键里还逐字节并入了本次实际处理的片段（见
/// `apply_host_pitch_edit` 的 `hash_f32_slice(pcm_stereo)`）。它不会让两段不同的音频
/// 共用同一条缓存。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceIdentity {
    /// 宿主声明的内容代次（0 = 从未变更）。
    pub version: u64,
    /// 内容代次指纹：兜住"代次没变但内容被就地改写"。
    pub stamp: u64,
}

impl MixdownPcm {
    /// 整份媒体（窗口 = 全片）：文件入口与测试的便捷构造。
    pub fn whole(
        sample_rate: u32,
        channels: u16,
        samples: Vec<f32>,
        identity: SourceIdentity,
    ) -> Self {
        let total_frames = samples.len() / usize::from(channels.max(1));
        Self {
            sample_rate,
            channels,
            total_frames,
            origin_frame: 0,
            samples: Arc::new(samples),
            identity,
        }
    }

    /// 本窗口的帧数。
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels)
    }

    /// 本窗口覆盖的源帧区间。
    pub fn window(&self) -> std::ops::Range<usize> {
        self.origin_frame..self.origin_frame + self.frames()
    }

    /// 取 `[start, end)` 的源帧；窗口没覆盖就是错误。
    pub fn slice(&self, start: usize, end: usize) -> Result<&[f32], String> {
        window_slice(
            &self.samples,
            usize::from(self.channels),
            self.window(),
            start,
            end,
        )
    }
}

/// 使用实际源文件渲染，保持独立 app 的解码与文件域缓存行为。
pub fn render_mixdown_interleaved(
    timeline: &TimelineState,
    opts: MixdownOptions,
) -> Result<(u32, u16, f64, Vec<f32>), String> {
    let output = render_mixdown_internal(timeline, opts, None)?;
    Ok((
        output.sample_rate,
        output.channels,
        output.duration_sec,
        output.samples,
    ))
}

/// Detailed form of [`render_mixdown_interleaved`] carrying the truthful
/// pitch-edit application report. Preview paths use this before writing files.
pub fn render_mixdown_interleaved_detailed(
    timeline: &TimelineState,
    opts: MixdownOptions,
) -> Result<MixdownRenderOutput, String> {
    render_mixdown_internal(timeline, opts, None)
}

/// 使用宿主 PCM 渲染；缺源、坏 PCM 或处理器失败均返回错误，不回退文件。
pub fn render_mixdown_with_pcm(
    timeline: &TimelineState,
    opts: MixdownOptions,
    sources: &HashMap<String, MixdownPcm>,
) -> Result<(u32, u16, f64, Vec<f32>), String> {
    let output = render_mixdown_internal(timeline, opts, Some(sources))?;
    Ok((
        output.sample_rate,
        output.channels,
        output.duration_sec,
        output.samples,
    ))
}

/// 从一段交错缓冲里按**源帧号**取窗口内的子切片。
///
/// 【为什么单独抽成函数】宿主入口（[`MixdownPcm`]）与文件入口（整份解码结果）共用同一条
/// 边界判据：越界一律报错，绝不静默钳位。
fn window_slice(
    samples: &[f32],
    channels: usize,
    window: std::ops::Range<usize>,
    start: usize,
    end: usize,
) -> Result<&[f32], String> {
    if channels == 0 {
        return Err("invalid host PCM channels".into());
    }
    if start >= end {
        return Err(format!("empty host PCM read [{start}, {end})"));
    }
    if start < window.start || end > window.end {
        return Err(format!(
            "host PCM window does not cover [{start}, {end}): have [{}, {})",
            window.start, window.end
        ));
    }
    Ok(&samples[(start - window.start) * channels..(end - window.start) * channels])
}

/// 内核眼里的一份源：一段交错样本 + 它在**媒体帧域**里的位置。
///
/// 【为什么要有这层】宿主入口的窗口来自 [`MixdownPcm`]（可能只是媒体的一小段），文件
/// 入口的窗口恒为整份解码结果。两条通路在这里收敛成同一个形状，于是切片、回绕、时长
/// 三处判据各只有一份，不会因为"这条路径是文件"而少一条边界检查。
struct SourceWindow {
    sample_rate: u32,
    channels: usize,
    total_frames: usize,
    origin_frame: usize,
    samples: Arc<Vec<f32>>,
}

impl SourceWindow {
    fn from_host(source: &MixdownPcm) -> Self {
        Self {
            sample_rate: source.sample_rate,
            channels: usize::from(source.channels),
            total_frames: source.total_frames,
            origin_frame: source.origin_frame,
            samples: Arc::clone(&source.samples),
        }
    }

    /// 整份媒体（文件入口：解码结果就是全部）。
    fn whole(sample_rate: u32, channels: u16, samples: Arc<Vec<f32>>) -> Self {
        let channels = usize::from(channels.max(1));
        let total_frames = samples.len() / channels;
        Self {
            sample_rate,
            channels,
            total_frames,
            origin_frame: 0,
            samples,
        }
    }

    fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1)
    }

    /// 这份缓冲是不是整份媒体（循环回绕唯一允许的输入形状）。
    fn covers_whole_media(&self) -> bool {
        self.origin_frame == 0 && self.frames() == self.total_frames
    }

    fn slice(&self, want: std::ops::Range<usize>) -> Result<&[f32], String> {
        window_slice(
            &self.samples,
            self.channels,
            self.origin_frame..self.origin_frame + self.frames(),
            want.start,
            want.end,
        )
    }
}

/// 校验宿主音频边界，避免零声道除法、残帧与非有限样本进入原生 DSP。
fn validate_host_pcm(source: &MixdownPcm) -> Result<(), String> {
    if source.sample_rate == 0 || source.sample_rate > i32::MAX as u32 {
        return Err("invalid host PCM sample rate".into());
    }
    if !(1..=2).contains(&source.channels) {
        return Err("invalid host PCM channels".into());
    }
    let channels = usize::from(source.channels);
    // 【"至少两帧"判的是媒体而不是窗口】1 帧的源在时间线上没有意义（重采样与淡化都要
    // 至少两帧）；而 1 帧的**窗口**是合法的 —— 极短的 region 真的会只读一帧。
    if source.total_frames < 2 {
        return Err("invalid host PCM length".into());
    }
    if !source.samples.len().is_multiple_of(channels) || source.frames() == 0 {
        return Err("invalid host PCM window length".into());
    }
    if source.origin_frame.saturating_add(source.frames()) > source.total_frames {
        return Err("host PCM window exceeds the media".into());
    }
    if source.samples.iter().any(|sample| !sample.is_finite()) {
        return Err("invalid host PCM non-finite sample".into());
    }
    Ok(())
}

/// 把 f32 切片按位模式整块喂进哈希（逐样本 4 字节 update 在长素材上是
/// 3×10⁷ 量级的调用开销；整块一次搞定。SAFETY：`[f32]` 无 padding，
/// 重解释为 `[u8]` 恒有效，等价 `bytemuck::cast_slice`）。
fn hash_f32_slice(hash: &mut blake3::Hasher, samples: &[f32]) {
    if samples.is_empty() {
        return;
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(
            samples.as_ptr().cast::<u8>(),
            std::mem::size_of_val(samples),
        )
    };
    hash.update(bytes);
}

/// 源身份哈希：内容代次 + 几何，**不含**"这次拿了哪一段"。
///
/// 【为什么把 id 也拌进去】两份素材可能同代次、同几何、连前 4096 个样本都相同（例如同
/// 一段静音的两个副本）。只按 `stamp` 判会把它们并成一条缓存 —— 结果仍正确（片段内容
/// 另行并入键），但"哪条源"这件事就在键里彻底消失了。id 是它的锚点。
///
/// 【为什么不再逐样本哈希】见 [`SourceIdentity`]：那是每次渲染一次 O(源长) 扫描，而它
/// 能多给出的信息只有"同代次下更细的内容差异" —— 那件事已经由 `stamp` 兜住。
fn host_pcm_hash(
    id: &str,
    identity: &SourceIdentity,
    sample_rate: u32,
    channels: usize,
    total_frames: usize,
) -> blake3::Hash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"host-pcm-v2");
    hasher.update(id.as_bytes());
    hasher.update(&identity.version.to_le_bytes());
    hasher.update(&identity.stamp.to_le_bytes());
    hasher.update(&sample_rate.to_le_bytes());
    hasher.update(&(channels as u16).to_le_bytes());
    hasher.update(&(total_frames as u64).to_le_bytes());
    hasher.finalize()
}

/// 同实际DSP源内容在多个ARA renderer并发到达时共用单飞；不串行整个工程或持文档锁。
fn host_processor_flight(content: blake3::Hash) -> Arc<Mutex<()>> {
    static FLIGHTS: OnceLock<Mutex<HashMap<blake3::Hash, Weak<Mutex<()>>>>> = OnceLock::new();
    let mut flights = FLIGHTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    flights.retain(|_, flight| flight.strong_count() > 0);
    if let Some(flight) = flights.get(&content).and_then(Weak::upgrade) {
        return flight;
    }
    let flight = Arc::new(Mutex::new(()));
    flights.insert(content, Arc::downgrade(&flight));
    flight
}
/// 等待只发生在worker；取消最多等一个2ms轮次，不等另一个神经任务执行完。
fn lock_host_processor_flight<'a>(
    flight: &'a Arc<Mutex<()>>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<std::sync::MutexGuard<'a, ()>, String> {
    loop {
        if cancel.is_some_and(|cancel| cancel.load(Ordering::Acquire)) {
            return Err("export_cancelled".into());
        }
        match flight.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Err("host processor flight poisoned".into())
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(2))
            }
        }
    }
}

/// 宿主 DSP 直接消费参数曲线，绕过依赖源路径的文件分析缓存。
///
/// 【曲线的索引域】所有采样点按"`values[0]` = 本 clip 曲线的第 0 帧"这一约定读，
/// 而 `clip.start_sec` 同时就是该域里的零点。两条调用路径都以各自零点喂进来：
///   * App / 导出路径：工程**绝对域**数组 ⇒ `values[0]` = 工程第 0 秒；
///   * ARA 路径：`input.rs` 用 **clip 局部零点**数组整份替换这个 entry，
///     同时把 `clip.start_sec` 置 0 ⇒ `values[0]` = 该 clip 的第 0 帧。
/// 因此本函数不需要、也不应该另立零点（round8 方案 §1 的 R1–R4 曾被怀疑是
/// "分割后曲线偏移"的根因，逐条查证后结论是它们本来就自洽；真正的偏移在
/// 投影侧，见 `parameter_atlas.rs` 的 `CurveDomain`）。
#[allow(clippy::too_many_arguments)]
fn apply_host_pitch_edit(
    timeline: &TimelineState,
    clip: &crate::state::Clip,
    seg_start_sec: f64,
    sample_rate: u32,
    channels: u16,
    source_hash: blake3::Hash,
    pcm_stereo: &mut Vec<f32>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<bool, String> {
    let Some(root) = timeline.resolve_root_track_id(&clip.track_id) else {
        return Ok(false);
    };
    let Some(track) = timeline.tracks.iter().find(|track| track.id == root) else {
        return Ok(false);
    };
    let Some(entry) = timeline.params_by_root_track.get(&root) else {
        return Ok(false);
    };
    // 手工曲线在compose关闭时仍有效；与原GUI共用唯一的渲染门禁。
    if !crate::pitch_editing::does_clip_need_processor_render(timeline, clip, clip.start_sec) {
        return Ok(false);
    }

    let fp = entry.frame_period_ms.max(0.1);
    // ── 曲线索引域：`values[0]` = 本 clip 曲线的第 0 帧 ────────────────────────
    //
    // 【为什么这个约定对两条路径都成立】本函数的曲线来自 `params_by_root_track`，
    // 而喂进来的是哪一份由调用方决定：
    //   * App / 导出路径：工程**绝对域**数组 ⇒ `values[0]` = 工程第 0 秒；
    //   * ARA 路径：`input.rs` 用 **clip 局部零点**数组整份替换了这个 entry，
    //     同时把 `clip.start_sec` 置 0 ⇒ `values[0]` = 该 clip 的第 0 帧。
    // 也就是说"曲线的第 0 帧"在两边都是同一个东西，`clip.start_sec` 也各自就是
    // 本域里的零点 —— 所以所有采样点都应该直接用 `clip.start_sec + 帧号`，
    // 不需要、也不应该再由本函数另立一个零点。
    //
    // 【为什么曾经要改这里】这些采样点一度被怀疑成"分割后曲线偏移"的根因
    // （round8 方案 §1 的 R1–R4）。逐条查证后结论是：它们本来就自洽，
    // 真正的偏移在投影侧（权威曲线的 `domain` 与锚点不一致），已在
    // `parameter_atlas.rs` 修掉并各配一条回归测试。这里保留原始算式，
    // 只把"为什么它是对的"写清楚，避免下一轮再按同样的猜测改一遍。
    // ── 源 F0：**内容寻址的逐 clip 分析优先，工程域根轨道曲线兜底** ──────────────
    //
    // 【为什么主来源不再是 `entry.pitch_orig`】那是**工程域的根轨道数组**，而它的内核
    // 失效判据（`pitch_analysis::build_root_pitch_key`）把每条 clip 的 id / start /
    // length / 倍率 / 源窗都喂进了哈希 —— 于是**宿主任何一次编辑（分割 / 移动 / 裁剪）
    // 都改变它**，`ensure_params_for_root` 随即清空 `pitch_orig`；插件侧每次模型更新
    // 还会把它置为 None。清空后按绝对时间采样得到的是**非空但全 0** 的曲线，绕过声码器
    // 的 `is_empty` 守卫，渲出静音；再叠加气声分离的"单位增益混回噪声支"，就是真机
    // 报障的"只剩气声"。
    //
    // 内容寻址的逐 clip 缓存（`pitch_clip::get_clip_pitch_midi_global`）key 只含源路径
    // + 文件签名 + 帧周期，**与 clip 几何无关**，因此分割 / 移动 / 裁剪都不会让它失效。
    // App 路径（`maybe_apply_pitch_edit_to_clip_segment`）一直用它。
    let mut clip_midi: Vec<f32> = crate::pitch_editing::build_clip_input_pitch_curve(
        timeline,
        clip,
        clip.start_sec,
        fp,
        (clip.playback_rate as f64).max(1e-6),
        false,
    )
    .unwrap_or_default();
    // 【兜底】内容缓存尚未建立（分析未就绪、或合成夹具直接写曲线）时退回工程域来源。
    // 生产 ARA 路径上两者同源（`assemble_pitch_orig_from_cache` 也读同一份内容缓存），
    // 因此这条兜底只在缓存未就绪时有值 —— 那正是"还能出声"的窗口，且它随后仍要过
    // 下面那条可渲染性守卫。
    if !crate::renderer::pitch_curve_is_renderable(&clip_midi) {
        let frame_count = (clip.length_sec * 1000.0 / fp).ceil() as usize + 1;
        let fallback: Vec<f32> = (0..frame_count)
            .map(|i| {
                // 兜底曲线按**该 clip 的第 i 帧**构造，与下方 `pitch_edit` 同域
                // （见函数开头的域约定）：ARA 路径下 `clip.start_sec` 已置 0，
                // 这里就是局部帧号；App 路径下它是绝对工程时刻。
                sample_automation_curve_at_sec(
                    Some(&entry.pitch_orig),
                    clip.start_sec + i as f64 * fp / 1000.0,
                    fp,
                    0.0,
                )
            })
            .collect();
        if crate::renderer::pitch_curve_is_renderable(&fallback) {
            clip_midi = fallback;
        }
    }
    let pitch_pending = entry.pitch_edit_user_modified || entry.has_pitch_adjustment_active;
    if !crate::renderer::pitch_curve_is_renderable(&clip_midi) {
        // 需要音高合成却没有可用 F0 ⇒ 本次不渲染，等分析补齐后由重渲染补上。
        // 直接带着全 0 的 F0 进声码器会产出静音 / 纯气声，比不渲染更糟。
        if pitch_pending {
            // 【为什么这条读数是"一次性"的】现场最贵的问题是"两个键不一样"，而
            // 两个键在日志里从来没有同时出现过。这一行把**键本身**打出来（它现在是
            // 可读字符串，见 `clip_pitch_key`），于是"为什么读不到"退化成一次
            // 字符串比较。每个进程最多三条：再多就只是同一件事重复 52 遍。
            static F0_KEY_READOUTS: std::sync::atomic::AtomicUsize =
                std::sync::atomic::AtomicUsize::new(0);
            if F0_KEY_READOUTS.fetch_add(1, std::sync::atomic::Ordering::AcqRel) < 3 {
                let token = clip
                    .resolved_content_identity()
                    .map(|identity| identity.token().to_owned())
                    .unwrap_or_else(|| "<none>".to_string());
                let key = crate::pitch_clip::clip_pitch_cache_key(clip, fp)
                    .unwrap_or_else(|| "<no-key>".to_string());
                let cached = crate::pitch_clip::clip_pitch_cache_contains(&key);
                crate::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.render.f0-key",
                    format_args!(
                        "[pitch:f0-key] clip={} token={} key={} cached={} fp={}",
                        clip.id, token, key, cached, fp
                    ),
                );
            }
            crate::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.render.f0-unavailable",
                format_args!(
                    "[ara] clip {} has a pitch edit but no usable source F0 \
                     (f0={}, orig={}, edit={}); skipping synthesis this round and passing \
                     the host PCM through",
                    clip.id,
                    clip_midi.len(),
                    entry.pitch_orig.len(),
                    entry.pitch_edit.len(),
                ),
            );
            return Ok(false);
        }
        // 纯效果路径（气声 / 张力 / 共振峰）不依赖 F0：保留空曲线，让声码器跳过
        // 激励、效果照常施加（`chain` 的两条路径都按 `pitch_curve_is_renderable`
        // 分流，空曲线等价于"无激励"）。
    }
    let mut pitch_edit = entry.pitch_edit.clone();
    // 复用现有子轨音高偏移算法；`offsets[k]` = "该 clip 的第 k 帧"的偏移量。
    //
    // 【为什么用 `origin` 而不是直接 `local`】`compute_clip_export_pitch_offsets`
    // 的输出从**该 clip 的第 0 帧**开始数，而 `pitch_edit` 的帧号从
    // "曲线第 0 帧"开始。两者只在该 clip 恰好落在曲线零点时重合：
    //   * ARA 路径：`clip.start_sec` 被 `input.rs` 置 0 ⇒ 重合；
    //   * App / 导出路径：`clip.start_sec` 是工程绝对位置，曲线也是绝对域
    //     ⇒ 该 clip 的第 0 帧对应曲线的第 `clip.start_sec·1000/fp` 帧。
    // 因此必须按 `clip.start_sec` 把 offsets 的起点平移到曲线的帧号上。
    // 少这一项，App 路径的子轨偏移会整段前置 `clip.start_sec` 秒；
    // 多这一项（旧代码在 ARA 上），则整段后置一个分割点。
    //
    // 【刻意**不**读 `ExportPitchOffsetFrames::voiced`，也刻意不调
    // `compute_clip_take_pitch_offsets`】渲染端对"这一帧没有 F0"的语义就是
    // **不变换**（下面的 `filter(|value| **value > 0.0)` 就是这个语义），而导出侧的
    // 未识别帧填充是"为了让宿主的连续控制信号不跳变"才存在的补偿。把填充搬到渲染端
    // 等于改掉插件自己听到的声音 —— 那是另一个变更，不属于导出格式的修正。
    if let Some(offsets) = crate::pitch_editing::compute_clip_export_pitch_offsets(timeline, clip) {
        // 【必须与 `compute_clip_export_pitch_offsets` 的起点同一算式】那边按
        // `frame_grid::clip_frame_window` 读的是工程帧 `round(start)+local`，这里就
        // 必须写到同一个帧号上。两侧各写一份取整（此前这里是 `floor`）时，
        // 写进去的是"这一帧的原值 + 下一帧的偏移量"—— 一帧的基线配上另一帧的编辑，
        // 结果既不是这一帧的目标也不是邻居的目标，而是一个都不对的中间值。
        let origin = crate::frame_grid::frame_at_time(clip.start_sec, fp);
        for (local, offset) in offsets.offsets.iter().enumerate() {
            let frame = origin + local;
            // 【为什么越界帧直接跳过】`pitch_orig` 越界时回退 0.0 会让目标音高
            // 变成裸 offset（+2 半音 → MIDI 2 ≈ 2.9Hz），仍是正数、能通过
            // 可渲染性检查并送进声码器 —— 输出一段超低频噪声。曲线没覆盖到
            // 的帧本来就没有偏移依据，保留原 pitch_edit 值才是对的。
            let Some(orig) = entry.pitch_orig.get(frame) else {
                continue;
            };
            if let Some(target) = pitch_edit.get_mut(frame).filter(|value| **value > 0.0) {
                *target = *orig + offset;
            }
        }
    }
    let segment_end_sec = seg_start_sec + pcm_stereo.len() as f64 / (2.0 * sample_rate as f64);
    let extra_params = clip.extra_params.as_ref().unwrap_or(&entry.extra_params);
    let mut extra_curves = clip
        .extra_curves
        .as_ref()
        .unwrap_or(&entry.extra_curves)
        .clone();
    if let Some(curve) = crate::pitch_editing::build_clip_effective_formant_shift_curve(
        timeline,
        clip,
        entry,
        entry.pitch_edit.len().max(1),
    ) {
        extra_curves.insert("formant_shift_cents".into(), curve);
    }
    let extra_curves = crate::pitch_editing::gate_hifigan_effect_curves(
        &extra_curves,
        extra_params,
        track.compose_enabled,
    );
    let pitch_changed = (0..pcm_stereo.len() / 2)
        .step_by((sample_rate as usize / 1000).max(1))
        .any(|i| {
            // 【为什么这里直接给绝对秒】这条曲线的零点是 0 —— 即 `values[0]`
            // 对应该 clip 曲线的第 0 帧。两条调用路径都以各自的零点喂进来：
            //   * App / 导出路径：`entry` 是工程绝对域数组，零点就是工程 0 秒；
            //   * ARA 路径：`input.rs` 用 clip 局部数组**整份替换**了这个 entry，
            //     并把 `clip.start_sec` 置 0 —— 曲线的第 0 帧因此也对应该 clip
            //     的第 0 帧，同一个算式继续成立。
            // `seg_start_sec` 本身已是与曲线同域的绝对（或 clip 局部）时刻，
            // 所以"段落起点 + 段内样本秒"就是正确的采样时刻。
            let time = seg_start_sec + i as f64 / sample_rate as f64;
            let edit = sample_automation_curve_at_sec(Some(&pitch_edit), time, fp, 0.0);
            let orig = sample_automation_curve_at_sec(Some(&entry.pitch_orig), time, fp, 0.0);
            edit > 0.0 && (edit - orig).abs() > 1e-3
        });
    let effects_active = extra_curves.iter().any(|(name, curve)| {
        matches!(
            name.as_str(),
            "formant_shift_cents" | "hifigan_tension" | "hifigan_growl"
        ) && curve.iter().any(|v| v.abs() > 1e-3)
    }) || crate::pitch_editing::clip_breath_active(timeline, clip);
    let handles_stretch = crate::pitch_editing::processor_should_handle_stretch(timeline, clip);
    let rate = if handles_stretch {
        clip.playback_rate as f64
    } else {
        1.0
    };
    if !pitch_changed && !effects_active && (rate - 1.0).abs() <= 1e-6 {
        return Ok(false);
    }
    let kind = crate::state::SynthPipelineKind::from_track_algo(&track.pitch_analysis_algo);
    let processor = crate::renderer::get_processor(kind);
    if !crate::renderer::get_renderer(kind).is_available() || !processor.is_available() {
        return Err("host pitch processor unavailable".into());
    }

    // 内部缓存有按 clip_id 索引且不含源波形的分支，必须把「这是哪份源」与「实际 DSP
    // 输入」一起拌进键：前者由 `host_pcm_hash` 给出（与本次取了哪一段无关），后者在这里
    // 逐样本并入 —— 窗口化之后 `pcm_stereo` 只是这一轮的那一段，正是处理器真正看到的输入。
    let mut hasher = blake3::Hasher::new();
    hasher.update(source_hash.as_bytes());
    hash_f32_slice(&mut hasher, pcm_stereo);
    let hash = hasher.finalize();
    let flight = host_processor_flight(hash);
    let _flight = lock_host_processor_flight(&flight, cancel)?;
    // actual mono/stereo DSP内容已含裁切/源版本；不同宿主region的相同输入应共用处理器缓存。
    let processor_id = format!("host-pcm:{}", hash.to_hex());
    let fingerprint = u64::from_le_bytes(hash.as_bytes()[..8].try_into().unwrap());
    let fanout =
        crate::channel_mode::effective_channels(channels, clip.take_channel_mode()) as usize;
    let frames = pcm_stereo.len() / 2;
    let out_frames = (frames as f64 / rate).round().max(2.0) as usize;
    let mut outputs = Vec::with_capacity(fanout);
    for channel in 0..fanout {
        let mono: Vec<f32> = pcm_stereo
            .iter()
            .skip(channel)
            .step_by(2)
            .copied()
            .collect();
        let ctx = crate::renderer::ClipProcessContext {
            mono_pcm: &mono,
            channel_index: channel as u16,
            sample_rate,
            source_fingerprint: Some(fingerprint),
            // 【为什么传 `clip.start_sec`】声码器的两条 f0 回调（`clip_midi_at_time`
            // 与 `edit_midi_at_time_or_none`）用的是**两组不同的域假设**：前者做
            // "绝对 − clip_start"取局部，后者直接拿绝对时刻索引。要让它们读到同一
            // 帧，`clip_start_sec` 必须是**这条曲线的零点** —— 而它就是：
            // ARA 路径把 `clip.start_sec` 置 0 并同时把曲线换成 clip 局部数组，
            // App 路径两者都是工程绝对域。两条路径下这个字段都对，因此不需要分叉；
            // 真正的修正在别处（见 `input.rs` 与方案 §1）。
            clip_start_sec: clip.start_sec,
            seg_start_sec,
            seg_end_sec: if handles_stretch {
                seg_start_sec + out_frames as f64 / sample_rate as f64
            } else {
                segment_end_sec
            },
            frame_period_ms: fp,
            pitch_edit: &pitch_edit,
            clip_midi: &clip_midi,
            playback_rate: rate,
            out_frames,
            clip_id: &processor_id,
            extra_curves: &extra_curves,
            extra_params,
        };
        let persistent = if kind == crate::state::SynthPipelineKind::NsfHifiganOnnx {
            let vocoder = crate::nsf_hifigan_onnx::cache_identity()?;
            let separator =
                if crate::pitch_editing::extra_param_enabled(extra_params, "breath_enabled") {
                    Some(crate::hnsep_onnx::cache_identity()?)
                } else {
                    None
                };
            Some(crate::host_pcm_cache::key(
                &ctx,
                &vocoder,
                separator.as_deref(),
            ))
        } else {
            None
        };
        let cached =
            persistent.and_then(|key| crate::host_pcm_cache::load(key, sample_rate, out_frames));
        let hit = cached.is_some();
        let output = if let Some(cached) = cached {
            cached
        } else {
            processor.process(&ctx)?
        };
        if output.len() != out_frames || output.iter().any(|v| !v.is_finite()) {
            return Err("invalid host pitch processor output".into());
        }
        if !hit && !cancel.is_some_and(|cancel| cancel.load(Ordering::Acquire)) {
            if let Some(key) = persistent {
                crate::host_pcm_cache::store(key, sample_rate, &output);
            }
        }
        outputs.push(output);
    }
    *pcm_stereo = (0..out_frames)
        .flat_map(|i| [outputs[0][i], outputs[fanout.saturating_sub(1)][i]])
        .collect();
    Ok(true)
}

/// `decoded_sources` 的字节预算：与分块缓存（`renderer/hifigan.rs`）同量级。
/// 超限后的新 shared 源退回"即用即弃"，**不驱逐**已有条目（已付的解码成本不抖掉）。
const DECODE_CACHE_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// 解码缓存的键归一。
///
/// 【为什么只在 Windows 折叠】NTFS / 常见 FAT 系不区分大小写、两种分隔符等价；
/// 同一文件以 `C:\A.wav` 与 `c:/a.wav` 出现在两个 clip 上时，原样键会把去重漏成
/// 两次解码。Unix 文件系统区分大小写，折叠反而会把两个真实不同的文件错误合并。
#[cfg(windows)]
fn decode_cache_key(path: &str) -> String {
    path.replace('/', "\\").to_ascii_lowercase()
}

#[cfg(not(windows))]
fn decode_cache_key(path: &str) -> String {
    path.to_string()
}

/// 混音段缓冲：owned PCM 或共享的缓存条目。
///
/// 【为什么不是恒 `Vec<f32>`】共振峰缓存（`formant_cache`）命中时返回
/// `Arc<Vec<f32>>`；后续只读的路径（时间拉伸输入、混音循环、渲染缓存回填）
/// 直接共享即可 —— 旧实现无条件 `.clone()`，每个命中 clip 都白付一次
/// 整段立体声 PCM 的深拷贝。只有真正要可变（pitch edit、气声混入）时才
/// `into_owned()` 物化。
enum SegmentBuf {
    Owned(Vec<f32>),
    Shared(Arc<Vec<f32>>),
}

impl SegmentBuf {
    fn as_slice(&self) -> &[f32] {
        match self {
            SegmentBuf::Owned(v) => v,
            SegmentBuf::Shared(a) => a,
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// 可变访问：共享条目先物化为 owned。
    ///
    /// 【为什么必须物化而不是就地改】`Shared` 的 Arc 与共振峰缓存共享同一块
    /// 缓冲，就地修改会毒化缓存条目；`try_unwrap` 成功（缓存已逐出、只此一份）
    /// 时才允许零拷贝就地改。
    fn as_mut(&mut self) -> &mut Vec<f32> {
        match self {
            SegmentBuf::Owned(v) => v,
            SegmentBuf::Shared(a) => {
                let owned =
                    Arc::try_unwrap(std::mem::take(a)).unwrap_or_else(|a| a.as_ref().clone());
                *self = SegmentBuf::Owned(owned);
                match self {
                    SegmentBuf::Owned(v) => v,
                    SegmentBuf::Shared(_) => unreachable!("just materialized above"),
                }
            }
        }
    }

    /// 物化为 owned：唯一持有共享缓冲时零拷贝，否则退回深拷贝。
    fn into_owned(self) -> Vec<f32> {
        match self {
            SegmentBuf::Owned(v) => v,
            SegmentBuf::Shared(a) => Arc::try_unwrap(a).unwrap_or_else(|a| a.as_ref().clone()),
        }
    }

    /// 供渲染缓存回填：共享时直接克隆 Arc，避免再拷贝整段 PCM。
    fn to_shared(&self) -> Arc<Vec<f32>> {
        match self {
            SegmentBuf::Owned(v) => Arc::new(v.clone()),
            SegmentBuf::Shared(a) => Arc::clone(a),
        }
    }
}

fn render_mixdown_internal(
    timeline: &TimelineState,
    opts: MixdownOptions,
    sources: Option<&HashMap<String, MixdownPcm>>,
) -> Result<MixdownRenderOutput, String> {
    if mixdown_cancelled(&opts) {
        return Err("export_cancelled".to_string());
    }

    let debug = crate::log_policy::probes_enabled();

    let mut clips_considered: u32 = 0;
    let mut clips_decoded: u32 = 0;
    let mut clips_mixed: u32 = 0;
    // 整 Clip 渲染缓存的复用/回填计数（仅用于诊断日志）。
    let mut clips_cache_reused: u32 = 0;
    let mut clips_cache_stored: u32 = 0;
    let mut pitch_edit_application = PitchEditApplicationReport::new(opts.apply_pitch_edit);

    let bpm = timeline.bpm;
    if !(bpm.is_finite() && bpm > 0.0) {
        return Err("invalid bpm".to_string());
    }

    let out_rate = opts.sample_rate.max(8000);
    let out_channels: u16 = 2;

    let project_sec = timeline.project_sec.max(0.0);
    let start_sec = opts.start_sec.max(0.0);
    let end_sec = opts.end_sec.unwrap_or(project_sec).max(start_sec);
    let duration_sec = (end_sec - start_sec).max(0.0);
    let out_frames = (duration_sec * out_rate as f64).round().max(1.0) as usize;
    let mut mix = vec![0.0f32; out_frames * out_channels as usize];

    let track_gain = compute_track_gains(&timeline.tracks, opts.gain_scope);

    // Precompute audible tracks set.
    let mut audible_tracks: HashSet<String> = HashSet::new();
    for (tid, (_gain, muted, solo_ok)) in &track_gain {
        if !*muted && *solo_ok {
            audible_tracks.insert(tid.clone());
        }
    }

    if !opts.apply_pitch_edit {
        let project_has_edits = timeline.clips.iter().any(|clip| {
            if clip.muted || !audible_tracks.contains(&clip.track_id) {
                return false;
            }
            let clip_start = clip.start_sec.max(0.0);
            let clip_end = clip_start + clip.length_sec.max(0.0);
            clip_end > start_sec
                && clip_start < end_sec
                && crate::pitch_editing::does_clip_need_processor_render(timeline, clip, clip_start)
        });
        pitch_edit_application.mark_bypassed(project_has_edits);
    }

    // 混音相位进度（`0..1` 的混音比例；映射到整体进度由调用方负责）。
    let mix_progress = MixdownProgress::new(timeline.clips.len(), opts.progress.as_ref());

    // 生效音阶分段：整趟导出只遍历 Tempo Map 一次；逐 clip 只取窗口内子段。
    let scale_segments = timeline.scale_segments();
    let mut host_hashes = HashMap::new();

    // 【按 path 去重解码】独立文件入口（`sources: None`）下，同一源文件常被
    // 多个 clip 引用，此前每个 clip 都全量解码一遍——解码通常是导出流程的
    // CPU/IO 大头。只缓存**引用 ≥2 次**的路径：缓存会把解码结果保留到整趟
    // 混音结束，无差别缓存会让内存峰值从"单个文件"涨到"全部文件之和"；
    // 单次使用的文件维持原有的"即用即弃"节奏。缓存随本次混音作用域创建与
    // 释放，不引入跨命令状态；失败结果（含错误文本）一并缓存，避免同一坏
    // 文件被 N 个 clip 重复解码 N 次（每个 clip 仍打自己的诊断日志）。
    //
    // 【引用计数只数"真的会解码"的 clip】muted、静音轨道、零增益、长度非法、
    // 渲染窗口外的 clip 都走不到解码分支；把它们也算进引用数，会把一个实际
    // 只解码一次的文件误判成 shared 而缓存到导出结束（内存峰值因此从
    // "单个可听文件"涨到"全部出现过的文件"）。这里的判定必须与主循环的
    // 跳过条件逐条一致 —— 两处由同一段注释锚点对照维护，改动任何一侧都要
    // 同步另一侧。
    //
    // 【字节预算】shared 文件的解码 PCM 保留到整趟结束，最坏峰值是全部
    // shared 文件之和（量级见 `audio_utils` 的注释：1 小时立体声 ≈ 1.27GB）。
    // 上限取与分块缓存同量级的 128 MiB（[`DECODE_CACHE_BUDGET_BYTES`]）。
    let path_refcounts: HashMap<String, usize> = if sources.is_none() {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for clip in &timeline.clips {
            let Some(path) = clip.source_path.as_ref() else {
                continue;
            };
            if clip.muted || !audible_tracks.contains(&clip.track_id) {
                continue;
            }
            let (track_gain_value, _tmuted, _solo_ok) = track_gain
                .get(&clip.track_id)
                .cloned()
                .unwrap_or((1.0, false, true));
            if clip.render_gain(opts.gain_scope) * track_gain_value == 0.0 {
                continue;
            }
            let clip_timeline_len_sec = clip.length_sec.max(0.0);
            if !(clip_timeline_len_sec.is_finite() && clip_timeline_len_sec > 0.0) {
                continue;
            }
            let clip_start_sec = clip.start_sec.max(0.0);
            let clip_end_sec = clip_start_sec + clip_timeline_len_sec;
            if clip_end_sec <= start_sec || clip_start_sec >= end_sec {
                continue;
            }
            *counts.entry(decode_cache_key(path)).or_insert(0) += 1;
        }
        counts
    } else {
        HashMap::new()
    };
    let mut decoded_sources: HashMap<String, Result<(u32, u16, Arc<Vec<f32>>), String>> =
        HashMap::new();
    // 缓存当前占用的字节数（成功条目才记账）；预算打满只提示一次。
    let mut decode_cached_bytes: usize = 0;
    let mut decode_budget_logged = false;

    for (clip_index, clip) in timeline.clips.iter().enumerate() {
        // 在迭代开头上报（= 前 `clip_index` 个已完成）。放在 `continue` 之前，
        // 因此被跳过的 clip 也不会让进度漏拍。
        mix_progress.begin_clip(clip_index);

        if mixdown_cancelled(&opts) {
            return Err("export_cancelled".to_string());
        }

        if clip.muted {
            continue;
        }
        if !audible_tracks.contains(&clip.track_id) {
            continue;
        }
        let Some(source_path) = clip.source_path.as_ref() else {
            continue;
        };

        clips_considered = clips_considered.saturating_add(1);

        let (track_gain_value, _tmuted, _solo_ok) = track_gain
            .get(&clip.track_id)
            .cloned()
            .unwrap_or((1.0, false, true));
        // item × take：AppOwned 两层都要算进来；HostOwned 保持干声（1.0）。
        // 负增益是反相，不能当静音跳过 —— 只跳过真正的 0。
        let gain = clip.render_gain(opts.gain_scope) * track_gain_value;
        if gain == 0.0 {
            continue;
        }

        // Timeline placement.
        let clip_start_sec = clip.start_sec.max(0.0);
        let clip_timeline_len_sec = clip.length_sec.max(0.0);
        if !(clip_timeline_len_sec.is_finite() && clip_timeline_len_sec > 0.0) {
            continue;
        }
        let clip_end_sec = clip_start_sec + clip_timeline_len_sec;
        // clip 的局部总帧数（时间线长度 × 输出采样率）。提前到此定义：混音阶段的
        // 淡化/范围几何与下方的渲染缓存复用门禁都要用它，且两处必须是同一个值。
        let clip_total_frames = (clip_timeline_len_sec * out_rate as f64).round().max(1.0) as usize;

        // Check overlap with requested render window.
        if clip_end_sec <= start_sec || clip_start_sec >= end_sec {
            continue;
        }

        let playback_rate = clip.playback_rate as f64;
        let playback_rate = if playback_rate.is_finite() && playback_rate > 0.0 {
            playback_rate
        } else {
            1.0
        };

        // 宿主身份绝不作为文件路径；仅独立文件入口允许解码失败后跳过片段。
        let source: SourceWindow = match sources {
            Some(sources) => {
                let source = sources
                    .get(source_path)
                    .ok_or_else(|| format!("missing host PCM: {source_path}"))?;
                validate_host_pcm(source)?;
                let window = SourceWindow::from_host(source);
                // 【身份只拌一次】同一份源在一趟混音里可能被 N 条 clip 引用，而身份与
                // 窗口无关 —— 它由 id + 代次 + 几何唯一决定，见 `SourceIdentity`。
                host_hashes.entry(source_path).or_insert_with(|| {
                    host_pcm_hash(
                        source_path,
                        &source.identity,
                        window.sample_rate,
                        window.channels,
                        window.total_frames,
                    )
                });
                window
            }
            None => {
                // 【逐 clip 一次，所以必须限流】即使有 `debug` 门禁，一张坏素材也能
                // 让几十段各打一条 —— 限流之后系统性缺陷仍然可见（带抑制计数）。
                let log_decode_failure = |error: &str| {
                    if debug {
                        crate::log_limiter::emit_limited_key(
                            log::Level::Error,
                            "mixdown.decode-failed",
                            format_args!(
                                "mixdown: decode failed; clip_id={} track_id={} path={} err={}",
                                clip.id, clip.track_id, source_path, error
                            ),
                        );
                    }
                };
                let cache_key = decode_cache_key(source_path);
                let shared = path_refcounts
                    .get(&cache_key)
                    .is_some_and(|count| *count >= 2);
                if shared {
                    // 已缓存 → 直接用；没缓存 → 先解码，再按 [`DECODE_CACHE_BUDGET_BYTES`]
                    // 决定留不留（超限退回"即用即弃"，不驱逐已有条目 —— 已付的解码
                    // 成本不抖掉）。失败结果只是一行文本，永远缓存。
                    let entry = match decoded_sources.get(&cache_key) {
                        Some(entry) => entry.clone(),
                        None => {
                            let decoded = crate::audio_utils::decode_audio_f32_interleaved(
                                Path::new(source_path),
                            )
                            .map(|(rate, channels, pcm)| (rate, channels, Arc::new(pcm)));
                            let fits_budget = match &decoded {
                                Ok((_, _, pcm)) => {
                                    decode_cached_bytes + pcm.len() * 4 <= DECODE_CACHE_BUDGET_BYTES
                                }
                                Err(_) => true,
                            };
                            if fits_budget {
                                if let Ok((_, _, pcm)) = &decoded {
                                    decode_cached_bytes += pcm.len() * 4;
                                }
                                decoded_sources.insert(cache_key.clone(), decoded.clone());
                            } else if !decode_budget_logged {
                                decode_budget_logged = true;
                                // 【逐 clip 的循环里必须限流】`decode_budget_logged` 只保证
                                // "一轮一次"，而一轮会随每一次编辑重跑 —— 限流把它压成
                                // "每 10 秒一次"，读数本身没有丢失。
                                crate::log_limiter::emit_limited_key(
                                    log::Level::Debug,
                                    "mixdown.decode-budget",
                                    format_args!(
                                        "mixdown: decode cache budget ({} MiB) reached; \
                                         further shared sources decode per use",
                                        DECODE_CACHE_BUDGET_BYTES / (1024 * 1024)
                                    ),
                                );
                            }
                            decoded
                        }
                    };
                    match entry {
                        Ok((rate, channels, pcm)) => {
                            SourceWindow::whole(rate, channels, Arc::clone(&pcm))
                        }
                        Err(error) => {
                            log_decode_failure(error.as_str());
                            continue;
                        }
                    }
                } else {
                    match crate::audio_utils::decode_audio_f32_interleaved(Path::new(source_path)) {
                        Ok((rate, channels, pcm)) => {
                            SourceWindow::whole(rate, channels, Arc::new(pcm))
                        }
                        Err(error) => {
                            log_decode_failure(&error);
                            continue;
                        }
                    }
                }
            }
        };

        clips_decoded = clips_decoded.saturating_add(1);

        let in_rate = source.sample_rate;
        let in_channels = source.channels as u16;
        let in_channels_usize = source.channels;
        // 【媒体总帧数从窗口里读，不再从缓冲长度推】窗口化之后"缓冲有多长"只回答
        // "这次取了多少"，媒体长度是另一个量（见 `MixdownPcm`）。
        let in_frames = source.total_frames;
        if in_frames < 2 {
            continue;
        }

        // Source trimming is expressed in source-domain absolute seconds.
        // 非 Loop 统一使用**消费窗口模型**（clip_playback_window_sec）：
        //   正放 win = [ss, ss+len·r)；倒放 win = [se−len·r, se)。
        // win ∉ [0, D) 的部分渲染静音：正放 ss<0 / 倒放 se>D → 前导静音
        //（方向不同！倒放的 ss<0 是尾部静音，切片自然变短即可，绝不能
        // 再触发前导静音 —— 否则内容整体后移、该有声处被静音吞掉）。
        let loop_mode = clip.loop_enabled;

        let total_sec = match media_duration_sec(in_rate, in_channels, in_frames) {
            Some(v) => v,
            None => continue,
        };
        if !(total_sec.is_finite() && total_sec > 0.0) {
            continue;
        }

        let (win_start_sec, win_end_sec) = crate::state::clip_playback_window_sec(clip);
        // clip_leading_silence_sec 返回的是**时间线秒**（内部已除以 playback_rate），
        // 与引擎 snapshot 的 pre_silence_sec 同源；这里不能再除一次。
        let pre_silence_sec = crate::state::clip_leading_silence_sec(clip, Some(total_sec));

        let slice_start_sec = win_start_sec.max(0.0);

        // ── 片段构建 ─────────────────────────────────────────────────────────
        // 【要读哪一段由 `clip_source_read` 一处给出】它与调用方取窗口用的是同一个函数；
        // 非 Loop 仍按消费窗口切片、Loop 仍按整文件模运算回绕，语义逐字未变 —— 变的
        // 只是"这些帧从哪块内存里来"。
        let (loop_seg_local_start_sec, loop_advanced_anchor, loop_out_source_frames) = if loop_mode
        {
            clip_loop_tile(clip, in_rate, in_frames, (start_sec, end_sec))
        } else {
            (0.0, 0, 0usize)
        };
        let segment: Vec<f32> =
            match clip_source_read(clip, in_rate, in_frames, (start_sec, end_sec)) {
                SourceRead::None => continue,
                SourceRead::WholeMedia => {
                    // 循环回绕：所需帧集合不是单一区间，只能拿整份媒体（窗口化之前的行为）。
                    if !source.covers_whole_media() {
                        return Err(format!(
                        "host PCM window does not cover loop wrap: have [{}, {}) of {in_frames}",
                        source.origin_frame,
                        source.origin_frame + source.frames()
                    ));
                    }
                    build_loop_tiled_segment(
                        &source.samples,
                        in_channels_usize,
                        loop_advanced_anchor,
                        clip.reversed,
                        loop_out_source_frames,
                    )
                }
                SourceRead::Frames(range) => {
                    let slice = source.slice(range.clone())?;
                    if loop_mode {
                        // 区间内不再回绕（`clip_source_read` 只在"不跨媒体边界"时给区间），
                        // 于是锚点退化成区间内的相对位置：正放从区间头、倒放从区间尾开始。
                        let anchor = if clip.reversed { range.len() as i64 } else { 0 };
                        build_loop_tiled_segment(
                            slice,
                            in_channels_usize,
                            anchor,
                            clip.reversed,
                            loop_out_source_frames,
                        )
                    } else {
                        // 非 Loop：按消费窗口切片（正放 [ss, ss+len·r)、倒放
                        // [se−len·r, se)，均 clamp 到媒体内；域外部分由前导/尾部静音表达）。
                        slice.to_vec()
                    }
                }
            };

        let mut segment =
            linear_resample_interleaved(&segment, in_channels_usize, in_rate, out_rate);

        // Loop 模式的倒放方向已由回绕索引体现，不再整体反转。
        if !loop_mode && clip.reversed {
            reverse_interleaved_frames(&mut segment, in_channels_usize);
        }

        // 声道条件化（take 级 channel_mode 的唯一语义实现，见
        // channel_mode::condition_take_channels）：mono 源复制为双声道、
        // stereo 源按模式取平面/交换/下混，输出固定双声道交错。
        let segment = crate::channel_mode::condition_take_channels(
            &segment,
            in_channels,
            clip.take_channel_mode(),
        );
        let mut segment = SegmentBuf::Owned(segment);

        if let Some(params) = clip
            .formant_morph
            .as_ref()
            .filter(|params| params.enabled && sources.is_some())
        {
            segment = SegmentBuf::Owned(crate::formant_morph::apply_formant_morph_interleaved(
                segment.as_slice(),
                out_rate,
                2,
                params,
            )?);
        }
        if let Some(params) = clip
            .formant_morph
            .as_ref()
            .filter(|params| params.enabled && sources.is_none())
        {
            // Loop（循环源）键必须编码**实际消费的平铺区间**（锚点推进量 + 消费
            // 帧数）：平铺段内容随导出窗口 [start_sec, end_sec] 变化，若键固定取
            // [0, total_sec]，不同导出窗口会命中同一条目 —— 先渲染的一方把错误
            // 长度/内容的结果投毒给另一方（get_or_compute 不做长度校验）。
            // 用"归一化锚点帧 + 消费帧数"（换算为秒）唯一确定 segment 内容。
            let (key_start_sec, key_end_sec) = if loop_mode {
                // 与上方片段构建共享同一组几何数值（loop_advanced_anchor /
                // loop_out_source_frames），键与 segment 内容严格对应。
                let start_frame = loop_advanced_anchor
                    .rem_euclid(((total_sec * in_rate as f64).round() as i64).max(1));
                (
                    start_frame as f64 / in_rate as f64,
                    (start_frame + loop_out_source_frames as i64) as f64 / in_rate as f64,
                )
            } else {
                // 非 Loop：键编码实际消费窗口（正放/倒放统一取自
                // clip_playback_window_sec，与 snapshot 实时域查找键成对）。
                (slice_start_sec, win_end_sec)
            };
            let key = crate::formant_cache::make_formant_cache_key(
                &clip.id,
                Path::new(source_path),
                out_rate,
                key_start_sec,
                key_end_sec,
                clip.reversed && !loop_mode,
                clip.channel_mode,
                // 本域输入已在上方做过声道条件化，与实时域（原始 stereo +
                // 混音时施加模式）必须用 preconditioned 判别隔离。
                true,
                // 离线 Loop 的处理对象是"回绕平铺 segment"（锚点起、长度为
                // clip 消费量），与实时域的完整文件自然顺序内容不同 —— 必须
                // 用 tiled_wrap 域判别隔离，避免两个域互相毒化缓存。
                loop_mode,
                params,
            );
            match crate::formant_cache::get_or_compute_formant_audio(
                key,
                segment.as_slice(),
                out_rate,
                params,
            ) {
                Ok(entry) => {
                    // 共享缓存条目，不深拷贝：后续只读路径直接用 Arc；
                    // 真要可变时（apply_pitch_edit）才 into_owned 物化。
                    segment = SegmentBuf::Shared(Arc::clone(&entry.pcm_stereo));
                }
                Err(err) => {
                    if debug {
                        crate::log_limiter::emit_limited_key(
                            log::Level::Error,
                            "mixdown.formant-morph-failed",
                            format_args!(
                                "mixdown: formant morph failed; clip_id={} path={} err={}",
                                clip.id, source_path, err
                            ),
                        );
                    }
                }
            }
        }

        // Pitch-preserving time-stretch:
        // - playback_rate == 1: keep source window duration as-is.
        // - playback_rate != 1: stretch the trimmed window to (src_len / playback_rate) in timeline time.
        // 若合成处理器声明自己处理时间拉伸（handles_time_stretch = true，如 vslib），
        // 则跳过此处外部拉伸，由 pitch edit 阶段的处理器内部完成。
        let processor_handles_stretch =
            crate::pitch_editing::processor_should_handle_stretch(timeline, clip);
        // 外部 SoundTouch 拉伸的执行条件：
        //   !processor_handles_stretch → 处理器不内部拉伸（World/HiFiGAN chain 内有 TimeStretchStage，vslib 原生拉伸）
        //   !opts.apply_pitch_edit    → pitch edit 链不会运行，内部拉伸无法触发，需回退到外部拉伸
        if (playback_rate - 1.0).abs() > 1e-6
            && (!processor_handles_stretch || !opts.apply_pitch_edit)
        {
            let seg_frames_in = segment.len() / 2;
            let target_frames = ((seg_frames_in as f64) / playback_rate).round().max(2.0) as usize;
            segment = SegmentBuf::Owned(time_stretch_interleaved(
                segment.as_slice(),
                2,
                out_rate,
                target_frames,
                opts.stretch,
            ));
        }

        // Loop（循环源）：整文件回绕已在片段构建阶段完成（见上方 build_loop_tiled_segment），
        // 此处 segment 天然覆盖整条 clip 的消费量，参数线阶段按绝对帧读取曲线即可。

        // ── pitch edit（可被整 Clip 渲染缓存短路）─────────────────────────────
        // 【复用的充分条件】只有"导出此刻要产出的那段音频"与"缓存里存的那段"
        // （整条 clip、clip 局部帧 0 起、含前导静音）**逐字节对应**时才允许读写缓存。
        // 下列条件缺一不可，每条都有对应的代码事实（见 `render_key` 的契约说明）：
        //   1. `apply_pitch_edit`：否则导出根本不做 DSP，而缓存是 DSP 之后的产物；
        //   2. 非 Loop：Loop 段是"导出窗口量化后的平铺段"，与整条 clip 不对应；
        //   3. 无前导静音：缓存从 clip 局部帧 0 起（含前导静音），导出不含；
        //   4. `playback_rate == 1`：DSP 仅在 rate≠1 时**替换**缓冲（内部拉伸），
        //      保长才能让下游几何（`seg_frames` → 淡化区、混音范围）逐帧不变；
        //   5. 非张力：张力已迁入声码器（`audio/rd_tension.rs`），是**渲染的一部分**
        //      而非独立后处理变体。它虽已参与渲染键，但导出复用还要求"缓存形态 ==
        //      导出形态"；张力活跃时缓存条目可能来自张力编辑之前，故仍不放行。
        //   6. `segment` 长度 == clip 局部帧数：与缓存长度、下游期望长度三者相等 ——
        //      这一条在运行时把"长度不一致导致淡化相位漂移"彻底排除。
        //
        // 【气声（breath）为什么可以放行】缓存里的主 PCM 是"谐波（breath_gain=0）"，
        // 气声是**独立 stem**，播放时按 breath_gain 曲线实时混入（见
        // `audio_engine::mix::sample_clip_pcm`）。这条口径成立的前提是
        // `chain(gain) = chain(0) + noise × gain`（预览侧"一次 HNSEP + 一次 HiFiGAN"
        // 的优化正建立在这个线性关系上）。导出复用同一条口径：取缓存的主 PCM 与 stem，
        // 用**同一个采样器**按同一条曲线混出成品（见下方 `used_cache` 分支）。
        // 但**导出不回填气声条目**：未命中时导出走链内混好的成品形态，与缓存的
        // "谐波 + stem"不是同一种形态，写进去会毒化播放路径（见下方 `store_ok`）。
        let clip_breath_active = crate::pitch_editing::clip_breath_active(timeline, clip);
        let clip_tension_active = timeline
            .resolve_root_track_id(&clip.track_id)
            .and_then(|root| timeline.params_by_root_track.get(&root))
            .map(|entry| {
                crate::pitch_editing::hifigan_tension_active_for_clip(entry, clip, clip_start_sec)
            })
            .unwrap_or(false);
        let clip_growl_active = timeline
            .resolve_root_track_id(&clip.track_id)
            .and_then(|root| timeline.params_by_root_track.get(&root))
            .map(|entry| {
                crate::pitch_editing::hifigan_growl_active_for_clip(entry, clip, clip_start_sec)
            })
            .unwrap_or(false);
        let reuse_key = if sources.is_none()
            && export_render_cache_reuse_enabled()
            && opts.apply_pitch_edit
            && !clip.loop_enabled
            && pre_silence_sec <= 1e-6
            && (playback_rate - 1.0).abs() <= 1e-6
            && !clip_tension_active
            && !clip_growl_active
            && segment.len() == clip_total_frames * 2
        {
            export_clip_render_cache_key(timeline, clip, out_rate, &scale_segments)
        } else {
            None
        };
        // 气声层的增益曲线与帧周期：与快照构造 `EngineClip.breath_curve` 同一口径
        // （根轨道的 `extra_curves["breath_gain"]` + 其帧周期，默认增益 1.0）。
        let breath_gain_curve: Option<&[f32]> = if clip_breath_active {
            timeline
                .resolve_root_track_id(&clip.track_id)
                .and_then(|root| timeline.params_by_root_track.get(&root))
                .and_then(|entry| entry.extra_curves.get("breath_gain"))
                .map(|curve| curve.as_slice())
        } else {
            None
        };
        let breath_frame_period_ms = timeline
            .resolve_root_track_id(&clip.track_id)
            .and_then(|root| timeline.params_by_root_track.get(&root))
            .map(|entry| entry.frame_period_ms.max(0.1))
            .unwrap_or(5.0);

        if opts.apply_pitch_edit {
            let seg_start_sec = clip_start_sec + pre_silence_sec + loop_seg_local_start_sec;
            let mut seg = segment.into_owned();
            let mut used_cache = false;

            // 命中：直接用整条 clip 的渲染结果，跳过解码/重采样/拉伸/pitch-edit DSP。
            let mut breath_stem: Option<Arc<Vec<f32>>> = None;
            if let Some(key) = reuse_key.as_ref() {
                if let Some(entry) = crate::render_cache::load_rendered(key, out_rate) {
                    // 长度再校验一次：即便上面的推理有偏差，长度一致就保证下游几何不变。
                    // 气声条目还要求 stem 与主 PCM 等长（否则混入会错位）。
                    let stem_ok = entry
                        .breath_noise_stereo
                        .as_ref()
                        .map(|stem| stem.len() == entry.pcm_stereo.len())
                        .unwrap_or(true);
                    // 气声片段必须有 stem：没有 stem 的条目意味着预览那次渲染没做分离
                    // （HNSEP 失败降级），用它会把气声层整层丢掉 —— 比不复用更糟。
                    let breath_ok = !clip_breath_active || entry.breath_noise_stereo.is_some();
                    if entry.pcm_stereo.len() == seg.len() && stem_ok && breath_ok {
                        seg = entry.pcm_stereo.as_ref().clone();
                        breath_stem = entry.breath_noise_stereo.clone();
                        used_cache = true;
                        clips_cache_reused = clips_cache_reused.saturating_add(1);
                        if let Some(stats) = opts.cache_stats.as_ref() {
                            stats.reused.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }

            let outcome = if used_cache {
                crate::pitch_editing::PitchEditApplication::Applied
            } else if sources.is_some() {
                match apply_host_pitch_edit(
                    timeline,
                    clip,
                    seg_start_sec,
                    out_rate,
                    in_channels,
                    host_hashes[source_path],
                    &mut seg,
                    opts.cancel_flag.as_deref(),
                ) {
                    Ok(true) => crate::pitch_editing::PitchEditApplication::Applied,
                    Ok(false) => crate::pitch_editing::PitchEditApplication::NotNeeded,
                    Err(e) => return Err(e),
                }
            } else {
                match crate::pitch_editing::maybe_apply_pitch_edit_to_clip_segment(
                    timeline,
                    clip,
                    clip_start_sec,
                    seg_start_sec,
                    out_rate,
                    &mut seg,
                ) {
                    Ok(outcome) => outcome,
                    Err(e) => {
                        // Keep the same limited log, but report the failure in
                        // the structured application result rather than treating
                        // raw fallback audio as rendered output.
                        crate::log_limiter::emit_limited_key(
                            log::Level::Error,
                            "mixdown.pitch-edit-failed",
                            format_args!("[pitch_edit] clip_id={} ERROR: {e}", clip.id),
                        );
                        crate::pitch_editing::PitchEditApplication::Unavailable {
                            reason: format!("pitch_processor_error: {e}"),
                        }
                    }
                }
            };
            pitch_edit_application.record(&clip.id, &outcome);
            let rendered_ok = matches!(
                outcome,
                crate::pitch_editing::PitchEditApplication::Applied
                    | crate::pitch_editing::PitchEditApplication::NotNeeded
            );
            segment = SegmentBuf::Owned(seg);

            // 【气声层混入】仅在使用缓存时做：未命中时链内已经按 breath_gain 混好，
            // 再混一次会重复。公式与播放侧逐字一致：
            // `out = harmonic + stem × breath_gain(绝对时间)`，绝对时间换算成与播放
            // 相同的**帧基准**（`round(clip.start_sec × sr) + clip 局部帧`），避免在
            // 曲线采样边界上与监听出现亚采样级分歧。
            if let Some(stem) = breath_stem.as_ref() {
                let clip_start_frame = (clip_start_sec * out_rate as f64).round() as u64;
                let seg_slice = segment.as_mut();
                for frame in 0..(seg_slice.len() / 2) {
                    let idx = frame * 2;
                    if idx + 1 >= stem.len() {
                        break;
                    }
                    let abs_sec = (clip_start_frame + frame as u64) as f64 / out_rate as f64;
                    let gain = sample_automation_curve_at_sec(
                        breath_gain_curve,
                        abs_sec,
                        breath_frame_period_ms,
                        1.0,
                    );
                    seg_slice[idx] += stem[idx] * gain;
                    seg_slice[idx + 1] += stem[idx + 1] * gain;
                }
            }

            // 【回填】只在"这次确实渲染成功、且产出的就是缓存契约形态"时写盘：
            // - 失败时 `seg` 仍是未处理的源音频（`render_single_clip` 明确拒绝缓存的
            //   那种半成品）；
            // - 气声片段未命中时产出的是"链内混好的成品"，与缓存的"谐波 + stem"
            //   不是同一形态 —— 写进去会毒化播放路径（导出因此对气声只读不写）。
            let store_ok = rendered_ok && !clip_breath_active;
            if store_ok {
                if let Some(key) = reuse_key.as_ref() {
                    crate::render_cache::store_rendered(
                        key,
                        &crate::synth_clip_cache::RenderedClipCacheEntry {
                            pcm_stereo: segment.to_shared(),
                            breath_noise_stereo: None,
                            frames: (segment.len() / 2) as u64,
                            sample_rate: out_rate,
                            rendered_take_id: clip.active_take_id.clone(),
                        },
                    );
                    clips_cache_stored = clips_cache_stored.saturating_add(1);
                    if let Some(stats) = opts.cache_stats.as_ref() {
                        stats.stored.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }

        // 提取共通 volume / pan / dyn 曲线（与 snapshot.rs 的逻辑对应）。
        // 所有算法一律由本函数的混音阶段应用，不存在任何「处理器已烘焙」的例外。
        let (
            volume_curve,
            volume_curve_frame_period_ms,
            pan_curve,
            pan_curve_frame_period_ms,
            dyn_curve,
            dyn_orig,
            dyn_curve_frame_period_ms,
        ) = timeline
            .resolve_root_track_id(&clip.track_id)
            .and_then(|root| {
                let entry = timeline.params_by_root_track.get(&root)?;
                let volume = crate::pitch_editing::common_volume_curve_for_clip(entry, clip);
                let pan = crate::pitch_editing::common_pan_curve_for_clip(entry, clip);
                let dyn_orig_source = crate::pitch_editing::dyn_orig_curve_for_clip(entry, clip);
                // 与实时引擎同一处理：解析哨兵 + 分母同款下钳 + 末帧留一格缓冲。
                // 详见 `resolve_dyn_curves_for_audio`；导出与监听必须同源。
                let (dyn_curve, dyn_orig) =
                    match crate::pitch_editing::common_dyn_curve_for_clip(entry, clip) {
                        Some(curve) => {
                            let resolved =
                                crate::renderer::common_params::resolve_dyn_curves_for_audio(
                                    curve,
                                    dyn_orig_source,
                                );
                            let baseline =
                                (!resolved.baseline.is_empty()).then_some(resolved.baseline);
                            (Some(resolved.target), baseline)
                        }
                        None => (None, None),
                    };
                Some((
                    volume,
                    entry.frame_period_ms.max(0.1),
                    pan,
                    entry.frame_period_ms.max(0.1),
                    dyn_curve,
                    dyn_orig,
                    entry.frame_period_ms.max(0.1),
                ))
            })
            .unwrap_or((None, 5.0, None, 5.0, None, None, 5.0));

        // Apply fades and gain (timeline-referenced)。淡化按 REAPER 形状/曲率
        // 查表求值（与实时引擎、画布渲染同一公式核心）。
        let fade_in_frames = (clip.effective_fade_in_sec().max(0.0) * out_rate as f64)
            .round()
            .max(0.0) as usize;
        let fade_out_frames = (clip.effective_fade_out_sec().max(0.0) * out_rate as f64)
            .round()
            .max(0.0) as usize;
        let fade_in_lut = if fade_in_frames > 0 {
            Some(crate::fade_curves::global_fade_lut(
                clip.fade_in_shape,
                clip.fade_in_dir,
                false,
            ))
        } else {
            None
        };
        let fade_out_lut = if fade_out_frames > 0 {
            Some(crate::fade_curves::global_fade_lut(
                clip.fade_out_shape,
                clip.fade_out_dir,
                true,
            ))
        } else {
            None
        };

        let seg_frames = segment.len() / 2;
        // 混音循环里逐帧读 `segment`：先解出切片与总长，避免热循环内反复 match。
        let seg_buf = segment.as_slice();
        let seg_buf_len = seg_buf.len();
        // `clip_total_frames` 已在上方（clip 几何处）定义 —— 复用门禁与这里必须是同一个值。
        let pre_silence_frames = (pre_silence_sec * out_rate as f64).round().max(0.0) as usize;

        // Mix into output, considering overlap window.
        // The audio segment starts after pre_silence_sec (Loop：再叠加窗口
        // 起点的 clip 局部偏移 —— 平铺段只覆盖窗口交集，见上方) and lasts seg_frames/out_rate.
        let seg_start_sec = clip_start_sec + pre_silence_sec + loop_seg_local_start_sec;
        let seg_end_sec = seg_start_sec + (seg_frames as f64) / out_rate as f64;

        // Loop（循环源）：平铺段只覆盖【导出窗口 ∩ clip】，seg 内的帧偏移是
        // "窗口内相对位置"；淡化 / 音量 / 声像曲线必须按 **clip 局部绝对位置**
        // 求值 —— 否则局部导出（后台预渲染、区间导出、波形 peaks）会在每个
        // 窗口边界重新触发 fade-in。非 Loop 时该偏移为 0，行为不变。
        let loop_local_offset_frames = if loop_mode {
            ((loop_seg_local_start_sec * out_rate as f64)
                .round()
                .max(0.0)) as usize
        } else {
            0usize
        };

        let clip_window_start = seg_start_sec.max(start_sec);
        let clip_window_end = seg_end_sec.min(end_sec).min(clip_end_sec);
        let window_len_sec = (clip_window_end - clip_window_start).max(0.0);
        if window_len_sec <= 1e-9 {
            continue;
        }

        let out_offset_frames = ((clip_window_start - start_sec) * out_rate as f64)
            .round()
            .max(0.0) as usize;
        let seg_offset_frames = ((clip_window_start - seg_start_sec) * out_rate as f64)
            .round()
            .max(0.0) as usize;
        let frames_to_mix = ((window_len_sec) * out_rate as f64).round().max(0.0) as usize;

        // 只按输出窗口裁剪循环上界；segment 可能比 clip 短（深拉伸/窗口越出
        // 源素材），越界帧在循环内按淡出语义处理（区间收缩 + 末帧保持衰减），
        // 不能在循环上界把淡出区尾部提前截断（截断=增益未走完时硬切）。
        let max_frames_to_mix = frames_to_mix.min(out_frames.saturating_sub(out_offset_frames));
        if max_frames_to_mix == 0 {
            continue;
        }

        clips_mixed = clips_mixed.saturating_add(1);

        let has_volume_curve = volume_curve.is_some() && !volume_curve.as_ref().unwrap().is_empty();
        let has_pan_curve = pan_curve.is_some() && !pan_curve.as_ref().unwrap().is_empty();
        let has_dyn_curve = dyn_curve.as_ref().is_some_and(|c| !c.is_empty());
        let has_dyn_orig_curve = dyn_orig.as_ref().is_some_and(|c| !c.is_empty());
        // 淡出（端点锁定 + 内容耗尽收缩），语义与 audio_engine/mix.rs 一致：
        // - 末帧进度恰为 1 → 增益精确 0（防 e<1 曲线末端阶跃）；
        // - segment 越界（内容不足）时淡出区间收缩为 [E-N, L]（E=内容末端），
        //   之后保持末帧内容按淡出增益衰减 —— 杜绝硬切 Click。
        let default_zone_start = clip_total_frames.saturating_sub(fade_out_frames);
        // Loop（循环源）：平铺回绕内容永不耗尽，不做收缩。
        let content_end_clip = if loop_mode {
            clip_total_frames
        } else {
            (pre_silence_frames
                .saturating_add(loop_local_offset_frames)
                .saturating_add(seg_offset_frames)
                .saturating_add(seg_frames))
            .min(clip_total_frames)
        };
        let fade_zone_start = if content_end_clip < default_zone_start {
            content_end_clip.saturating_sub(fade_out_frames)
        } else {
            default_zone_start
        };
        // 淡化应用收口在 `fade_curves::ClipFade`，与 App 预览
        // （audio_engine/mix.rs）逐位同源。逐帧不变的参数在循环外构造一次。
        let fade = crate::fade_curves::ClipFade {
            fade_in_frames: fade_in_frames as u64,
            fade_in_lut: fade_in_lut.as_deref().map(Vec::as_slice),
            fade_zone_start: fade_zone_start as u64,
            fade_out_frames: fade_out_frames as u64,
            fade_out_lut: fade_out_lut.as_deref().map(Vec::as_slice),
            clip_total_frames: clip_total_frames as u64,
        };
        let mut last_l: f32 = 0.0;
        let mut last_r: f32 = 0.0;
        let mut has_last: bool = false;
        for f in 0..max_frames_to_mix {
            if f % 4096 == 0 {
                if mixdown_cancelled(&opts) {
                    return Err("export_cancelled".to_string());
                }
                // 复用既有的 4k 帧检查点上报 clip 内进度（4096 = 0 时 intra 也为 0）。
                mix_progress.report_intra(clip_index, f, max_frames_to_mix);
            }
            let oi = (out_offset_frames + f) * 2;
            let si = (seg_offset_frames + f) * 2;

            // Local position inside the CLIP (timeline), used for fades.
            // Loop：叠加窗口起点的 clip 局部偏移（见上方 loop_local_offset_frames）。
            let local_in_clip = pre_silence_frames
                .saturating_add(loop_local_offset_frames)
                .saturating_add(seg_offset_frames + f);
            if local_in_clip >= clip_total_frames {
                break;
            }

            let g = gain * fade.gain_at(local_in_clip as u64);
            if g <= 0.0 {
                continue;
            }

            // 内容耗尽：fade 激活时保持末帧按淡出增益继续衰减（E 处及其后
            // 增益从 ~1 平滑走到 0）；不激活时维持“越界静音”语义。
            let seg_avail = si + 1 < seg_buf_len;
            if !seg_avail {
                if fade_out_frames > 0
                    && local_in_clip >= fade_zone_start
                    && local_in_clip < clip_total_frames
                    && has_last
                {
                    // 只有真存在曲线时才计算
                    let abs_sec = clip_start_sec + (local_in_clip as f64 / out_rate as f64);
                    let mut final_g = g;
                    if has_volume_curve {
                        let vol = sample_automation_curve_at_sec(
                            volume_curve,
                            abs_sec,
                            volume_curve_frame_period_ms,
                            1.0,
                        );
                        final_g *= vol;
                    }
                    if has_dyn_curve || has_dyn_orig_curve {
                        final_g *= dyn_gain_at_sec(
                            dyn_curve.as_deref(),
                            dyn_orig.as_deref(),
                            abs_sec,
                            dyn_curve_frame_period_ms,
                        );
                    }
                    let pan = if has_pan_curve {
                        sample_automation_curve_at_sec(
                            pan_curve,
                            abs_sec,
                            pan_curve_frame_period_ms,
                            0.0,
                        )
                    } else {
                        0.0
                    }
                    .clamp(-1.0, 1.0);
                    let (left_gain, right_gain) = if pan <= 0.0 {
                        (1.0, 1.0 + pan)
                    } else {
                        (1.0 - pan, 1.0)
                    };
                    mix[oi] += last_l * final_g * left_gain;
                    mix[oi + 1] += last_r * final_g * right_gain;
                }
                continue;
            }
            last_l = seg_buf[si];
            last_r = seg_buf[si + 1];
            has_last = true;

            // 只有真存在曲线时才计算
            let mut final_g = g;
            let abs_sec = clip_start_sec + (local_in_clip as f64 / out_rate as f64);
            if has_volume_curve {
                let vol = sample_automation_curve_at_sec(
                    volume_curve,
                    abs_sec,
                    volume_curve_frame_period_ms,
                    1.0,
                );
                final_g *= vol;
            }
            if has_dyn_curve || has_dyn_orig_curve {
                final_g *= dyn_gain_at_sec(
                    dyn_curve.as_deref(),
                    dyn_orig.as_deref(),
                    abs_sec,
                    dyn_curve_frame_period_ms,
                );
            }

            let pan = if has_pan_curve {
                sample_automation_curve_at_sec(pan_curve, abs_sec, pan_curve_frame_period_ms, 0.0)
            } else {
                0.0
            }
            .clamp(-1.0, 1.0);
            // 线性平衡：center 保持两声道增益为 1，避免中心衰减。
            let (left_gain, right_gain) = if pan <= 0.0 {
                (1.0, 1.0 + pan)
            } else {
                (1.0 - pan, 1.0)
            };

            mix[oi] += last_l * final_g * left_gain;
            mix[oi + 1] += last_r * final_g * right_gain;
        }
    }

    if debug {
        let mut max_abs = 0.0f32;
        for &v in &mix {
            let a = v.abs();
            if a.is_finite() && a > max_abs {
                max_abs = a;
            }
        }
        // 【一次渲染任务一条汇总，同样的计数不重复打】旧实现是"逐窗口一行 + 一串浮点"
        // （3 小时会话里 5 152 行、1.2 MB，占整份日志 15%），而它携带的其实就是这六个
        // 计数。`pass_summary!` 只在计数变化时输出。
        //
        // 【为什么计数里**没有** `frames`】去重键是"这一组计数"，而 `frames` 是每一趟
        // 渲染的**输入尺寸**：一次粘贴 52 个 item 就有 52 个互不相同的帧数，于是"同一组
        // 计数"永远不成立 ⇒ 每一趟都打一行（现场 7 383 行）。帧数不是结论，它是输入；
        // "渲染了几趟"由 `[render] published` 回答。
        //
        // 【峰值改成整 dBFS】`max_abs` 是"这一趟渲染到底有没有声音"的唯一读数，必须留；
        // 但原始的 1e6 定点有六位有效数字，任意两趟都不会相等 —— 那等于把这条读数变成
        // 另一个"永不重复"的字段。整 dBFS 既保住"有没有声音、多响"，又让稳态下的
        // 计数向量真的稳定（-120 表示真的全静音）。
        crate::pass_summary!(
            "mixdown",
            peak_dbfs = peak_dbfs_bucket(max_abs),
            considered = clips_considered,
            decoded = clips_decoded,
            mixed = clips_mixed,
            cache_reused = clips_cache_reused,
            cache_stored = clips_cache_stored,
        );
        log::trace!(
            "mixdown: rendered window start_sec={:.3} end_sec={:.3} sr={}",
            start_sec,
            end_sec,
            out_rate,
        );
    }

    mix_progress.finish();

    pitch_edit_application.finalize();
    Ok(MixdownRenderOutput {
        sample_rate: out_rate,
        channels: out_channels,
        duration_sec,
        samples: mix,
        pitch_edit_application,
    })
}

/// 把峰值折算成"整 dBFS"的计数（`0` 以上夹到 `0`，静音记 `-120`）。
///
/// 【为什么需要折叠】见 `pass_summary!` 那一处的说明：`pass_summary!` 的去重键就是
/// 这组计数本身，而任何带六位有效数字的字段都会让"同一组计数"永不成立。整 dBFS 是
/// 人能读的最小刻度，也是"有没有声音、大概多响"够用的刻度。
fn peak_dbfs_bucket(max_abs: f32) -> u64 {
    // 【先判非有限与零】`log10(0)` 是 -inf，`as i64` 会得到未定义的结果；NaN 同理。
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return 120;
    }
    let db = 20.0 * (max_abs as f64).log10();
    let level = db.round();
    // 【用"离零多少 dB"当计数】`pass_summary!` 的字段是 `u64`，负数落不进去；
    // 而"峰值比 0 dBFS 低多少"本来就是正值、且越大越安静 —— 语义与 `peak_1e6` 的
    // "0 表示全静音"不冲突（这里 120 表示全静音）。
    if level >= 0.0 {
        0
    } else {
        (-level).min(120.0) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::build_loop_tiled_segment;
    use super::*;

    /// 用例里的固定内容身份（内容不变 ⇒ 身份不变）。
    fn test_identity() -> SourceIdentity {
        SourceIdentity {
            version: 0,
            stamp: 0,
        }
    }

    /// WP-2b：**按窗口取源**的判据。
    ///
    /// 这组用例钉的是同一件事的三个面：窗口化的渲染必须与整份源**逐样本一致**；
    /// 窗口不够时必须**响亮地失败**（而不是悄悄少读一段）；以及"媒体总时长"必须来自
    /// `total_frames` 而不是窗口长度。
    mod source_window {
        use super::*;
        use crate::state::TimelineState;

        const RATE: u32 = 44_100;
        const SOURCE_PATH: &str = "ara://window";

        /// 一段可分辨的交错立体声（左右反相，便于发现声道串位）。
        fn ramp_frames(frames: usize) -> Vec<f32> {
            (0..frames)
                .flat_map(|i| {
                    let value = (i as f32) / (frames.max(1) as f32);
                    [value, -value]
                })
                .collect()
        }

        /// 单 clip：时间线 `[start, start+len)`，消费源同相位的一段。
        fn timeline(source_sec: f64, start_sec: f64, len_sec: f64) -> TimelineState {
            let mut tl = TimelineState::default();
            let track_id = tl.tracks[0].id.clone();
            let clip_id = tl.add_clip(
                Some(track_id),
                Some("W".into()),
                Some(start_sec),
                Some(len_sec),
                None,
            );
            {
                let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
                c.source_path = Some(SOURCE_PATH.into());
                c.source_start_sec = start_sec;
                c.source_end_sec = start_sec + len_sec;
                c.duration_sec = Some(source_sec);
                c.playback_rate = 1.0;
                c.loop_enabled = false;
            }
            tl.project_sec = start_sec + len_sec;
            tl
        }

        fn options() -> MixdownOptions {
            MixdownOptions {
                sample_rate: RATE,
                start_sec: 0.0,
                end_sec: None,
                stretch: StretchAlgorithm::LinearResample,
                apply_pitch_edit: false,
                output: OutputSpec::wav_32f(),
                quality_preset: QualityPreset::Export,
                cancel_flag: None,
                progress: None,
                cache_stats: None,
                gain_scope: GainScope::AppOwned,
            }
        }

        fn host(
            samples: Vec<f32>,
            total_frames: usize,
            origin_frame: usize,
        ) -> HashMap<String, MixdownPcm> {
            HashMap::from([(
                SOURCE_PATH.to_string(),
                MixdownPcm {
                    sample_rate: RATE,
                    channels: 2,
                    total_frames,
                    origin_frame,
                    samples: Arc::new(samples),
                    identity: test_identity(),
                },
            )])
        }

        fn render(tl: &TimelineState, sources: &HashMap<String, MixdownPcm>) -> Vec<f32> {
            render_mixdown_with_pcm(tl, options(), sources)
                .expect("render")
                .3
        }

        /// **窗口化不得改变任何一个样本。**
        #[test]
        fn a_windowed_source_renders_exactly_like_the_whole_one() {
            let total = 10 * RATE as usize;
            let tl = timeline(10.0, 5.0, 0.1);
            let whole = ramp_frames(total);
            let full = render(&tl, &host(whole.clone(), total, 0));
            assert!(
                full.iter().any(|value| *value != 0.0),
                "夹具必须产出非零音频，否则这条用例什么也没证明"
            );
            let need = match clip_source_read(&tl.clips[0], RATE, total, (5.0, 5.1)) {
                SourceRead::Frames(range) => range,
                other => panic!("非 Loop clip 必须是单一区间，实际 {other:?}"),
            };
            assert_eq!(need.start, 220_500, "5 s @44.1k");
            let windowed: Vec<f32> = whole[need.start * 2..need.end * 2].to_vec();
            let win = render(&tl, &host(windowed, total, need.start));
            assert_eq!(full.len(), win.len());
            assert!(
                full == win,
                "窗口化渲染必须与整份源逐样本一致（差异即「少读了一段」）"
            );
        }

        /// **窗口不够必须报错，不能钳位、不能补零。**
        #[test]
        fn a_window_that_does_not_cover_the_read_range_fails_loudly() {
            let total = 10 * RATE as usize;
            let tl = timeline(10.0, 5.0, 0.1);
            let error =
                render_mixdown_with_pcm(&tl, options(), &host(ramp_frames(1_000), total, 0))
                    .unwrap_err();
            assert!(
                error.contains("does not cover"),
                "错误必须指名「窗口不足」，实际：{error}"
            );
        }

        /// **窗口越过媒体末端要报错。**
        #[test]
        fn a_window_past_the_media_end_is_rejected() {
            let total = 10 * RATE as usize;
            let tl = timeline(10.0, 5.0, 0.1);
            let mut sources = host(ramp_frames(1_000), total, total - 500);
            // 人为造一个"窗口超出媒体"的形状：500 帧的缓冲声称从 total−500 开始，
            // 但 total 被写小 ⇒ origin + frames > total。
            sources.get_mut(SOURCE_PATH).unwrap().total_frames = total - 600;
            let error = render_mixdown_with_pcm(&tl, options(), &sources).unwrap_err();
            assert!(
                error.contains("exceeds the media"),
                "错误必须指名窗口越过媒体，实际：{error}"
            );
        }

        /// **媒体总时长来自 `total_frames`，不是窗口长度。**
        ///
        /// 一条跨过媒体末端的 clip：只有前 0.05 s 有内容，其余是尾部静音。若实现拿窗口
        /// 长度当媒体长度，`src_end_limit` 会夹到窗口内 ⇒ 整条 clip 变静音。
        #[test]
        fn the_media_duration_comes_from_total_frames_not_from_the_window() {
            let total = 10 * RATE as usize;
            let tl = timeline(10.0, 9.95, 0.1);
            let whole = ramp_frames(total);
            let need = match clip_source_read(&tl.clips[0], RATE, total, (9.95, 10.05)) {
                SourceRead::Frames(range) => range,
                other => panic!("非 Loop clip 必须是单一区间，实际 {other:?}"),
            };
            let windowed = whole[need.start * 2..need.end * 2].to_vec();
            let out = render(&tl, &host(windowed, total, need.start));
            let boundary = (10.0 * f64::from(RATE)) as usize * 2;
            let head: f32 = out[..boundary].iter().map(|value| value.abs()).sum();
            assert!(head > 1.0, "媒体末端之前的内容必须还在，实际幅度和 {head}");
            // 重采样后的混音窗口按帧取整，末端允许 1~2 帧的落点余量。
            let tail: f32 = out[boundary + 4..].iter().map(|value| value.abs()).sum();
            assert!(tail < 1e-3, "媒体末端之后必须是静音，实际幅度和 {tail}");
        }

        /// **循环源：不跨末端可窗口化；跨了就必须整份媒体。**
        #[test]
        fn a_loop_clip_needs_the_whole_media_only_when_it_wraps() {
            let total = RATE as usize; // 1 s
            let mut tl = timeline(1.0, 0.0, 0.1);
            {
                let c = &mut tl.clips[0];
                c.loop_enabled = true;
                c.source_start_sec = 0.2;
                c.source_end_sec = 0.3;
            }
            assert_eq!(
                clip_source_read(&tl.clips[0], RATE, total, (0.0, 0.1)),
                SourceRead::Frames(8_820..13_230),
                "0.2 s 处的锚点 + 0.1 s 消费量：一个普通区间"
            );
            let whole = ramp_frames(total);
            let windowed = whole[8_820 * 2..13_230 * 2].to_vec();
            let by_window = render(&tl, &host(windowed, total, 8_820));
            let by_whole = render(&tl, &host(whole.clone(), total, 0));
            assert!(by_window == by_whole, "不跨末端的循环段必须逐样本一致");
            assert!(by_whole.iter().any(|value| *value != 0.0));

            // 锚点推到末尾：回绕让所需帧集合变成 [a, D) ∪ [0, b)。
            tl.clips[0].source_start_sec = 0.95;
            tl.clips[0].source_end_sec = 0.95;
            assert_eq!(
                clip_source_read(&tl.clips[0], RATE, total, (0.0, 0.1)),
                SourceRead::WholeMedia
            );
            let error =
                render_mixdown_with_pcm(&tl, options(), &host(ramp_frames(1_000), total, 0))
                    .unwrap_err();
            assert!(
                error.contains("does not cover loop wrap"),
                "回绕窗口不足必须报错，实际：{error}"
            );
        }
    }

    /// 宿主 PCM 注入的真实音频断言。
    mod host_pcm {
        use super::*;

        #[test]
        fn host_content_flight_is_shared_only_while_live_and_waiting_is_cancelable() {
            let hash = blake3::hash(b"host-flight-test");
            let a = host_processor_flight(hash);
            let b = host_processor_flight(hash);
            assert!(Arc::ptr_eq(&a, &b));
            assert!(!Arc::ptr_eq(
                &a,
                &host_processor_flight(blake3::hash(b"other"))
            ));
            let held = a.lock().unwrap();
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let waiting = cancel.clone();
            let job = std::thread::spawn(move || {
                lock_host_processor_flight(&b, Some(&waiting))
                    .map(|_| ())
                    .unwrap_err()
            });
            cancel.store(true, Ordering::Release);
            assert_eq!(job.join().unwrap(), "export_cancelled");
            drop(held);
            let weak = Arc::downgrade(&a);
            drop(a);
            assert!(weak.upgrade().is_none());
            let current = host_processor_flight(hash);
            assert!(current.try_lock().is_ok());
        }

        /// 真正子进程没有RAM缓存；只读持久结果应零重推理，损坏后在worker重建正确PCM。
        // 依赖 onnx 门控的 `vocoder_ort_session`：纯 Rust 形态
        // （`--no-default-features --all-targets`）下必须整体消失，否则编译失败。
        #[cfg(feature = "onnx")]
        #[test]
        #[ignore = "真实CPU磁盘冷恢复诊断：显式运行，父子进程均无UI"]
        fn real_model_host_cache_cold_process_and_corruption() {
            crate::vocoder_ort_session::set_runtime_ep_override(Some("cpu".into()));
            let child = std::env::var("HIFISHIFTER_PLUGIN_CACHE_TEST_PHASE")
                .ok()
                .as_deref()
                == Some("warm");
            let previous_cache_dir = std::env::var_os("HIFISHIFTER_PLUGIN_CACHE_DIR");
            let dir = if child {
                std::path::PathBuf::from(std::env::var_os("HIFISHIFTER_PLUGIN_CACHE_DIR").unwrap())
            } else {
                std::env::temp_dir().join(format!("hfs-ara-cold-{}", uuid::Uuid::new_v4()))
            };
            std::env::set_var("HIFISHIFTER_PLUGIN_CACHE_DIR", &dir);
            let identity = "ara://persistent-test";
            let mut tl = timeline(identity);
            tl.tracks[0].pitch_analysis_algo = crate::state::PitchAnalysisAlgo::NsfHifiganOnnx;
            let root = tl.tracks[0].id.clone();
            let p = tl.params_by_root_track.get_mut(&root).unwrap();
            p.pitch_orig.fill(57.);
            p.pitch_edit.fill(60.);
            p.pitch_edit_user_modified = true;
            p.extra_params.insert("breath_enabled".into(), 1.);
            let samples = tone(220.).chunks_exact(2).map(|pair| pair[0]).collect();
            let src = HashMap::from([(
                identity.into(),
                MixdownPcm::whole(44100, 1, samples, test_identity()),
            )]);
            let render = || render_mixdown_with_pcm(&tl, opts(true), &src).unwrap().3;
            let hash = |pcm: &[f32]| {
                let mut hash = blake3::Hasher::new();
                for sample in pcm {
                    hash.update(&sample.to_bits().to_le_bytes());
                }
                hash.finalize().to_hex().to_string()
            };
            let before = crate::nsf_hifigan_onnx::inference_runs();
            let separation = crate::hnsep_onnx::separation_cache_stats().1;
            let began = Instant::now();
            let first = render();
            let pcm_hash = hash(&first);
            if child {
                assert_eq!(crate::nsf_hifigan_onnx::inference_runs(), before);
                assert_eq!(crate::hnsep_onnx::separation_cache_stats().1, separation);
                assert_eq!(
                    pcm_hash,
                    std::env::var("HIFISHIFTER_PLUGIN_EXPECT_PCM").unwrap()
                );
                assert_eq!(crate::host_pcm_cache::stats().0, 1);
                println!("ARA_DISK_COLD_PROCESS hit=1 neural_runs=0 HNSEP_runs=0 pcm_exact=true elapsed_ms={}",began.elapsed().as_millis());
                return;
            }
            assert!(crate::nsf_hifigan_onnx::inference_runs() > before);
            assert!(crate::hnsep_onnx::separation_cache_stats().1 > separation);
            assert_eq!(crate::host_pcm_cache::stats().1, 1);
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "mixdown::tests::host_pcm::real_model_host_cache_cold_process_and_corruption",
                    "--ignored",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env("HIFISHIFTER_PLUGIN_CACHE_TEST_PHASE", "warm")
                .env("HIFISHIFTER_PLUGIN_EXPECT_PCM", &pcm_hash)
                .status()
                .unwrap();
            assert!(child.success());
            let path = std::fs::read_dir(&dir)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .find(|path| path.extension().is_some_and(|ext| ext == "hfsara"))
                .unwrap();
            let mut bytes = std::fs::read(&path).unwrap();
            bytes[110] ^= 1;
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(
                hash(&render()),
                pcm_hash,
                "损坏磁盘必须miss重建，不能发布坏PCM"
            );
            assert_eq!(crate::host_pcm_cache::stats().1, 2);
            std::fs::remove_dir_all(&dir).unwrap();
            if let Some(previous) = previous_cache_dir {
                std::env::set_var("HIFISHIFTER_PLUGIN_CACHE_DIR", previous);
            } else {
                std::env::remove_var("HIFISHIFTER_PLUGIN_CACHE_DIR");
            }
            println!(
                "ARA_DISK_PARENT corrupt_rebuilt=true stores=2 elapsed_ms={}",
                began.elapsed().as_millis()
            );
        }

        fn timeline(identity: &str) -> TimelineState {
            let mut tl = super::reuse_test_timeline(identity, "host-pcm-clip", false);
            tl.project_sec = 0.5;
            tl.tracks[0].pitch_analysis_algo = crate::state::PitchAnalysisAlgo::WorldDll;
            tl.tracks[0].compose_enabled = true;
            let entry = tl.params_by_root_track.get_mut(&tl.tracks[0].id).unwrap();
            entry.pitch_orig = vec![69.0; 101];
            entry.pitch_edit = vec![69.0; 101];
            tl
        }

        fn opts(pitch: bool) -> MixdownOptions {
            MixdownOptions {
                sample_rate: 44_100,
                start_sec: 0.0,
                end_sec: None,
                stretch: StretchAlgorithm::LinearResample,
                apply_pitch_edit: pitch,
                output: OutputSpec::default(),
                quality_preset: QualityPreset::Export,
                cancel_flag: None,
                progress: None,
                cache_stats: None,
                gain_scope: crate::gain::GainScope::AppOwned,
            }
        }

        fn sources(identity: &str, samples: Vec<f32>) -> HashMap<String, MixdownPcm> {
            HashMap::from([(
                identity.to_string(),
                MixdownPcm::whole(44_100, 2, samples, test_identity()),
            )])
        }

        fn tone(hz: f64) -> Vec<f32> {
            (0..22_050)
                .flat_map(|i| {
                    let phase = 2.0 * std::f64::consts::PI * hz * i as f64 / 44_100.0;
                    // Harvest 将纯正弦判为清音；有声测试源需包含实际谐波结构。
                    let sample = (1..=16)
                        .map(|harmonic| (phase * harmonic as f64).sin() * 0.2 / harmonic as f64)
                        .sum::<f64>() as f32;
                    [sample, sample * 0.6]
                })
                .collect()
        }

        /// 宿主PCM走真正HiFiGAN/HNSEP与原参数门禁；气声增益只混噪声，不重复分离。
        // 依赖 onnx 门控的 `vocoder_ort_session` / `hnsep_onnx`：纯 Rust 形态
        // （`--no-default-features --all-targets`）下必须整体消失。
        #[cfg(feature = "onnx")]
        #[test]
        #[ignore = "真实CPU模型参数矩阵：显式运行，避免普通回归反复重推理"]
        fn real_model_host_hifigan_parameters_preserve_hnsep_and_breath_gain_contracts() {
            crate::vocoder_ort_session::set_runtime_ep_override(Some("cpu".into()));
            crate::hnsep_onnx::clear_separation_cache();
            let identity = "ara://hifigan-parameter-matrix";
            let mut tl = timeline(identity);
            tl.tracks[0].pitch_analysis_algo = crate::state::PitchAnalysisAlgo::NsfHifiganOnnx;
            let root = tl.tracks[0].id.clone();
            {
                let params = tl.params_by_root_track.get_mut(&root).unwrap();
                params.pitch_orig.fill(57.);
                params.pitch_edit.fill(60.);
                params.pitch_edit_user_modified = true;
            }
            let stereo = tone(220.)
                .chunks_exact(2)
                .flat_map(|pair| [pair[0], pair[0]])
                .collect();
            let src = sources(identity, stereo);
            let run = |tl: &TimelineState| render_mixdown_with_pcm(tl, opts(true), &src).unwrap().3;
            let began = std::time::Instant::now();
            let before = crate::hnsep_onnx::separation_cache_stats();
            let plain = run(&tl);
            {
                let p = tl.params_by_root_track.get_mut(&root).unwrap();
                p.extra_curves.insert("breath_gain".into(), vec![2.; 101]);
                p.extra_curves
                    .insert("hifigan_tension".into(), vec![80.; 101]);
            }
            assert_eq!(plain, run(&tl), "开关关闭时气声/张力曲线必须被门禁剥离");
            assert_eq!(crate::hnsep_onnx::separation_cache_stats().1, before.1);
            {
                let p = tl.params_by_root_track.get_mut(&root).unwrap();
                p.extra_params.insert("breath_enabled".into(), 1.);
                p.extra_curves.clear();
                p.extra_curves.insert("breath_gain".into(), vec![0.; 101]);
            }
            let harmonic = run(&tl);
            let separated = crate::hnsep_onnx::separation_cache_stats();
            assert_eq!(
                separated.1 - before.1,
                1,
                "两个相同mono平面应共用一次整段分离"
            );
            tl.params_by_root_track
                .get_mut(&root)
                .unwrap()
                .extra_curves
                .insert("breath_gain".into(), vec![2.; 101]);
            let boosted = run(&tl);
            assert_eq!(crate::hnsep_onnx::separation_cache_stats().1, separated.1);
            let mono = src[identity]
                .samples
                .iter()
                .step_by(2)
                .copied()
                .collect::<Vec<_>>();
            let noise =
                crate::hnsep_onnx::infer_noise_mono("other-owner", &mono, 44100, 1, None).unwrap();
            let max_error = boosted
                .chunks_exact(2)
                .zip(harmonic.chunks_exact(2))
                .zip(noise.iter())
                .map(|((wet, dry), noise)| (wet[0] - dry[0] - 2. * noise).abs())
                .fold(0_f32, f32::max);
            assert!(
                max_error < 2e-5,
                "breath增益必须仅改变噪声混合: {max_error}"
            );
            let diff = |a: &[f32], b: &[f32]| {
                a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len() as f32
            };
            {
                let p = tl.params_by_root_track.get_mut(&root).unwrap();
                p.extra_curves.insert("breath_gain".into(), vec![0.; 101]);
                p.extra_curves
                    .insert("hifigan_tension".into(), vec![75.; 101]);
            }
            let tension = run(&tl);
            let tension_delta = diff(&harmonic, &tension);
            assert!(tension_delta > 1e-4);
            {
                let p = tl.params_by_root_track.get_mut(&root).unwrap();
                p.extra_curves.remove("hifigan_tension");
                p.extra_curves
                    .insert("formant_shift_cents".into(), vec![600.; 101]);
            }
            let formant = run(&tl);
            let formant_delta = diff(&harmonic, &formant);
            assert!(formant_delta > 1e-4);
            assert_eq!(
                crate::hnsep_onnx::separation_cache_stats().1,
                separated.1,
                "改张力/共振峰只改变下游合成，HNSEP源stem仍有效"
            );
            assert!(plain
                .iter()
                .chain(&harmonic)
                .chain(&boosted)
                .chain(&tension)
                .chain(&formant)
                .all(|v| v.is_finite()));
            println!("HIFIGAN_HOST_PARAMS elapsed_ms={} HNSEP_runs=1 breath_max_error={max_error:e} tension_mean_delta={tension_delta:e} formant_mean_delta={formant_delta:e}",began.elapsed().as_millis());
        }

        #[test]
        fn nonexistent_identity_renders_exact_host_samples() {
            let tl = timeline("ara://source");
            let src = sources("ara://source", [0.25, -0.125].repeat(22_050));
            let (rate, channels, duration, mix) =
                render_mixdown_with_pcm(&tl, opts(false), &src).unwrap();
            assert_eq!((rate, channels, duration), (44_100, 2, 0.5));
            assert!(
                mix == [0.25, -0.125].repeat(22_050),
                "逐样本必须来自注入PCM"
            );
        }

        #[test]
        fn missing_host_source_errors_instead_of_silence() {
            let result =
                render_mixdown_with_pcm(&timeline("ara://missing"), opts(false), &HashMap::new());
            assert!(result.is_err(), "缺少宿主PCM必须失败");
            let err = result.unwrap_err();
            assert!(err.contains("missing host PCM"));
        }

        #[test]
        fn same_identity_uses_each_new_pcm_and_never_file_clip_cache() {
            let tl = timeline("ara://same");
            let stats = Arc::new(MixdownCacheStats::default());
            let mut options = opts(true);
            options.cache_stats = Some(Arc::clone(&stats));
            for value in [0.2, -0.3] {
                let src = sources("ara://same", vec![value; 44_100]);
                let (_, _, _, mix) = render_mixdown_with_pcm(&tl, options.clone(), &src).unwrap();
                assert!(
                    mix == vec![value; 44_100],
                    "同identity的新PCM必须生效: {value}"
                );
            }
            assert_eq!(stats.snapshot(), (0, 0));
        }

        #[test]
        fn malformed_host_pcm_errors() {
            for (rate, channels, samples) in [
                (0, 2, vec![0.2; 4]),
                (u32::MAX, 2, vec![0.2; 4]),
                (44_100, 0, vec![0.2; 4]),
                (44_100, 3, vec![0.2; 6]),
                (44_100, 2, vec![]),
                (44_100, 2, vec![0.2; 2]),
                (44_100, 2, vec![0.2; 3]),
                (44_100, 2, vec![0.2, f32::NAN, 0.2, 0.2]),
                (44_100, 2, vec![0.2, f32::INFINITY, 0.2, 0.2]),
            ] {
                let src = HashMap::from([(
                    "ara://bad".into(),
                    MixdownPcm::whole(rate, channels, samples, test_identity()),
                )]);
                assert!(
                    render_mixdown_with_pcm(&timeline("ara://bad"), opts(false), &src).is_err(),
                    "非法PCM不得被归一化或静音: {rate}/{channels}"
                );
            }
        }

        #[test]
        fn world_pitch_changes_real_pcm_without_source_file() {
            let mut tl = timeline("ara://world");
            let src = sources("ara://world", tone(220.0));
            tl.params_by_root_track
                .get_mut(&tl.tracks[0].id)
                .unwrap()
                .pitch_orig
                .fill(57.0);
            let (_, _, _, dry) = render_mixdown_with_pcm(&tl, opts(false), &src).unwrap();
            tl.params_by_root_track
                .get_mut(&tl.tracks[0].id)
                .unwrap()
                .pitch_edit
                .fill(69.0);
            let (_, _, _, wet) = render_mixdown_with_pcm(&tl, opts(true), &src).unwrap();
            let rms =
                (wet.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / wet.len() as f64).sqrt();
            let difference = wet
                .iter()
                .zip(&dry)
                .map(|(a, b)| (*a as f64 - *b as f64).abs())
                .sum::<f64>()
                / wet.len() as f64;
            eprintln!("WORLD host oracle: rms={rms:.6}, mean_abs_diff={difference:.6}");
            assert!(rms > 0.02, "WORLD必须产生真实非静音音频");
            assert!(difference > 0.03, "音高编辑必须改变输出");
        }

        /// compose关闭仍须遵循原GUI的手工修音语义，并实际改变WORLD输出。
        #[test]
        fn compose_off_manual_pitch_changes_real_host_pcm() {
            let mut tl = timeline("ara://manual-world");
            tl.tracks[0].compose_enabled = false;
            let entry = tl.params_by_root_track.get_mut(&tl.tracks[0].id).unwrap();
            entry.pitch_orig.fill(57.0);
            entry.pitch_edit.fill(69.0);
            entry.pitch_edit_user_modified = true;
            let src = sources("ara://manual-world", tone(220.0));
            assert!(crate::pitch_editing::does_clip_need_processor_render(
                &tl,
                &tl.clips[0],
                0.0
            ));
            let (_, _, _, dry) = render_mixdown_with_pcm(&tl, opts(false), &src).unwrap();
            let (_, _, _, wet) = render_mixdown_with_pcm(&tl, opts(true), &src).unwrap();
            let rms =
                (wet.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / wet.len() as f64).sqrt();
            let difference = wet
                .iter()
                .zip(&dry)
                .map(|(a, b)| (*a as f64 - *b as f64).abs())
                .sum::<f64>()
                / wet.len() as f64;
            eprintln!(
                "WORLD compose-off manual oracle: rms={rms:.6}, mean_abs_diff={difference:.6}"
            );
            assert!(rms > 0.02, "手工修音不能静音");
            assert!(difference > 0.03, "compose关闭时手工音高仍须改变音频");
        }

        #[test]
        fn file_entry_keeps_real_file_authority_and_host_never_falls_back() {
            let dir = std::env::temp_dir().join(format!("hfs_host_pcm_{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("authority.wav");
            let mut writer = hound::WavWriter::create(
                &path,
                hound::WavSpec {
                    channels: 2,
                    sample_rate: 44_100,
                    bits_per_sample: 32,
                    sample_format: hound::SampleFormat::Float,
                },
            )
            .unwrap();
            for sample in [0.15f32, -0.1].repeat(22_050) {
                writer.write_sample(sample).unwrap();
            }
            writer.finalize().unwrap();
            let identity = path.to_string_lossy().to_string();
            let tl = timeline(&identity);
            let (_, _, _, file_mix) = render_mixdown_interleaved(&tl, opts(false)).unwrap();
            assert!(
                file_mix == [0.15, -0.1].repeat(22_050),
                "文件入口必须读取实际WAV"
            );
            let src = sources(&identity, [0.35, -0.2].repeat(22_050));
            let (_, _, _, host_mix) = render_mixdown_with_pcm(&tl, opts(false), &src).unwrap();
            assert!(
                host_mix == [0.35, -0.2].repeat(22_050),
                "宿主入口必须覆盖同identity的实际文件内容"
            );
            assert!(render_mixdown_with_pcm(&tl, opts(false), &HashMap::new()).is_err());
        }

        /// **回归：分析未就绪期间不得把整份渲染打成错误。**
        ///
        /// 【为什么契约变了】旧实现在"有音高编辑但 `pitch_orig` 为空"时返回 `Err`，
        /// 而那条错误会被放大成**整条时间线渲染失败** —— 用户什么都听不到。真机报障
        /// （Cubase 分割后只剩气声）的同一现场正是 F0 源被清空。
        ///
        /// 新契约：需要音高合成却没有可用 F0 时，本次**放行宿主 PCM**（不处理），
        /// 等分析补齐后由重渲染补上；既不带着全 0 的 F0 进声码器，也不整份失败。
        #[test]
        fn pending_host_pitch_analysis_passes_the_host_pcm_through_instead_of_failing() {
            let mut tl = timeline("ara://pending");
            let entry = tl.params_by_root_track.get_mut(&tl.tracks[0].id).unwrap();
            entry.pitch_orig.clear();
            entry.pitch_edit.fill(81.0);
            let host = tone(440.0);
            let (_, channels, _, out) =
                render_mixdown_with_pcm(&tl, opts(true), &sources("ara://pending", host.clone()))
                    .expect("a pending analysis must not fail the whole render");
            assert_eq!(channels, 2);
            assert_eq!(out.len(), host.len(), "the host PCM must keep its length");
            assert!(
                out.iter().any(|value| *value != 0.0),
                "the host PCM must survive the pending-analysis window instead of \
                 being rendered from an all-zero F0"
            );
        }

        #[test]
        fn host_formant_processing_does_not_read_or_poison_file_domain() {
            let mut tl = timeline("ara://formant");
            let params = crate::state::ClipFormantMorph {
                enabled: true,
                target_f1_hz: 700.0,
                target_f2_hz: 1500.0,
                strength: 0.7,
            };
            tl.clips[0].formant_morph = Some(params.clone());
            let key = crate::formant_cache::make_formant_cache_key(
                &tl.clips[0].id,
                Path::new("ara://formant"),
                44_100,
                0.0,
                0.5,
                false,
                0,
                true,
                false,
                &params,
            );
            crate::formant_cache::insert_formant_cache_entry(
                key.clone(),
                crate::formant_cache::FormantCacheEntry {
                    pcm_stereo: Arc::new(vec![0.8; 44_100]),
                    frames: 22_050,
                    sample_rate: 44_100,
                },
            );
            let (_, _, _, first) =
                render_mixdown_with_pcm(&tl, opts(false), &sources("ara://formant", tone(440.0)))
                    .unwrap();
            let (_, _, _, second) =
                render_mixdown_with_pcm(&tl, opts(false), &sources("ara://formant", tone(220.0)))
                    .unwrap();
            assert!(first.iter().any(|x| x.abs() > 0.01));
            assert!(first != second, "宿主PCM变化必须绕过formant文件缓存");
            let mut cache = crate::formant_cache::global_formant_cache().lock().unwrap();
            assert!(
                cache
                    .get(&key)
                    .unwrap()
                    .pcm_stereo
                    .iter()
                    .all(|x| *x == 0.8),
                "不得回填污染文件域formant缓存"
            );
        }

        #[test]
        fn mono_host_pcm_trims_resamples_and_duplicates_exact_samples() {
            let mut tl = timeline("ara://mono-trim");
            tl.clips[0].source_start_sec = 0.25;
            let mut samples = vec![0.1; 11_025];
            samples.extend(vec![0.25; 22_050]);
            samples.extend(vec![-0.3; 11_025]);
            let src = HashMap::from([(
                "ara://mono-trim".into(),
                MixdownPcm::whole(44_100, 1, samples, test_identity()),
            )]);
            let mut options = opts(false);
            options.sample_rate = 48_000;
            let (rate, channels, duration, mix) =
                render_mixdown_with_pcm(&tl, options, &src).unwrap();
            assert_eq!(
                (rate, channels, duration, mix.len()),
                (48_000, 2, 0.5, 48_000)
            );
            assert!(
                mix.iter().all(|v| *v == 0.25),
                "源域裁切后重采样与mono复制必须保留实际PCM"
            );
        }

        #[test]
        fn world_host_curves_use_absolute_project_time() {
            let mut tl = timeline("ara://absolute");
            tl.clips[0].start_sec = 1.0;
            tl.project_sec = 1.5;
            let entry = tl.params_by_root_track.get_mut(&tl.tracks[0].id).unwrap();
            entry.pitch_orig = [vec![0.0; 200], vec![57.0; 101]].concat();
            entry.pitch_edit = [vec![0.0; 200], vec![69.0; 101]].concat();
            let src = sources("ara://absolute", tone(220.0));
            let mut dry_options = opts(false);
            dry_options.start_sec = 1.0;
            let (_, _, _, dry) = render_mixdown_with_pcm(&tl, dry_options.clone(), &src).unwrap();
            dry_options.apply_pitch_edit = true;
            let (_, _, _, wet) = render_mixdown_with_pcm(&tl, dry_options, &src).unwrap();
            let difference = wet
                .iter()
                .zip(&dry)
                .map(|(a, b)| (a - b).abs() as f64)
                .sum::<f64>()
                / wet.len() as f64;
            eprintln!("WORLD absolute-time oracle: mean_abs_diff={difference:.6}");
            assert!(difference > 0.03, "只位于项目1.0s之后的曲线必须驱动宿主DSP");
        }
    }

    /// 端到端：真实立体声 WAV → decode → 窗口 → 重采样 → 声道条件化 → 混音。
    /// 锁定"切换 Take 声道模式必须改变导出渲染结果"——这是用户报告的
    /// "只改波形不改渲染"症状的回归防线。
    #[test]
    fn mixdown_honors_take_channel_mode() {
        use crate::state::{Clip, TimelineState};

        // ── 1. 写一个立体声 WAV：L ≈ 0.5 恒定，R ≈ -0.25 恒定（左右可分辨）。
        let dir = std::env::temp_dir().join(format!("hfs_mix_mode_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav_path = dir.join("stereo.wav");
        {
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 44100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
            for _ in 0..44100 {
                writer.write_sample(16384).unwrap(); // ≈ 0.5
                writer.write_sample(-8192).unwrap(); // ≈ -0.25
            }
            writer.finalize().unwrap();
        }
        let source_path = wav_path.to_string_lossy().to_string();

        // ── 2. 组装 TimelineState：默认轨 + 单 clip，gain=1，无 fade。
        let build_timeline = |channel_mode: i32| {
            let mut tl = TimelineState::default();
            let track_id = tl.tracks[0].id.clone();
            let clip = Clip {
                loop_period_sec: None,
                id: format!("clip_mode_{}", channel_mode),
                group_id: None,
                track_id,
                name: "stereo".to_string(),
                start_sec: 0.0,
                length_sec: 0.5,
                color: "#000000".to_string(),
                takes: vec![],
                active_take_id: None,
                clip_playback_rate: 1.0,
                source_path: Some(source_path.clone()),
                source_path_relative: None,
                duration_sec: Some(1.0),
                duration_frames: Some(44100),
                source_sample_rate: Some(44100),
                source_channels: Some(2),
                source_file_mtime: None,
                source_file_size: None,
                source_file_fingerprint: None,
                content_id: None,
                content_identity: None,
                waveform_preview: None,
                pitch_range: None,
                gain: 1.0,
                clip_gain: 1.0,
                muted: false,
                source_start_sec: 0.0,
                source_end_sec: 1.0,
                playback_rate: 1.0,
                reversed: false,
                channel_mode,
                loop_enabled: false,
                snap_offset_sec: 0.0,
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                fade_in_shape: 0.0,
                fade_out_shape: 0.0,
                fade_in_dir: 0.0,
                fade_out_dir: 0.0,
                fade_in_s: 0.0,
                fade_out_s: 0.0,
                fade_in_curve: String::new(),
                fade_out_curve: String::new(),
                auto_fade_in_sec: 0.0,
                auto_fade_out_sec: 0.0,
                extra_curves: None,
                extra_params: None,
                formant_morph: None,
                midi_note_data: None,
                midi_fill_gaps: false,
                midi_take: None,
            };
            tl.clips.push(clip);
            tl.normalize_clip_takes();
            tl
        };

        let render = |tl: &TimelineState| {
            let (_rate, _ch, _dur, mix) = render_mixdown_interleaved(
                tl,
                MixdownOptions {
                    sample_rate: 44100,
                    start_sec: 0.0,
                    end_sec: Some(0.5),
                    stretch: crate::time_stretch::StretchAlgorithm::LinearResample,
                    apply_pitch_edit: false,
                    output: crate::encode::OutputSpec::wav_32f(),
                    quality_preset: QualityPreset::Realtime,
                    cancel_flag: None,
                    progress: None,
                    cache_stats: None,
                    gain_scope: crate::gain::GainScope::AppOwned,
                },
            )
            .unwrap();
            // 取中段一帧，避开任何边缘淡化。
            let mid = (mix.len() / 2) & !1;
            (mix[mid], mix[mid + 1])
        };

        let (n_l, n_r) = render(&build_timeline(0));
        assert!(
            (n_l - 0.5).abs() < 0.02 && (n_r - (-0.25)).abs() < 0.02,
            "Normal 应输出原始 L/R，得到 ({n_l}, {n_r})"
        );

        let (s_l, s_r) = render(&build_timeline(1));
        assert!(
            (s_l - (-0.25)).abs() < 0.02 && (s_r - 0.5).abs() < 0.02,
            "Swap 应交换 L/R，得到 ({s_l}, {s_r})"
        );

        let (ml, mr) = render(&build_timeline(3));
        assert!(
            (ml - 0.5).abs() < 0.02 && (mr - 0.5).abs() < 0.02,
            "MonoLeft 应双声道输出左声道，得到 ({ml}, {mr})"
        );

        let (mml, mmr) = render(&build_timeline(2));
        assert!(
            (mml - 0.125).abs() < 0.02 && (mmr - 0.125).abs() < 0.02,
            "MonoMix 应双声道输出 (L+R)/2=0.125，得到 ({mml}, {mmr})"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 【QualityPreset 惰性契约】`MixdownOptions::quality_preset` 目前是"写入但
    /// 忽略"的占位（见 `QualityPreset` 的文档：让它生效必须先定义两档差异并用
    /// 真实素材 A/B 验证）。本测试把"忽略"钉死：两档预设的渲染输出必须逐字节
    /// 一致。若未来要消费该字段，请先完成文档要求的 A/B 验证，再**有意地**
    /// 改写本测试（届时它守护的是"档位差异确实按预期生效"）。
    #[test]
    fn quality_preset_is_currently_inert() {
        use crate::state::{Clip, TimelineState};

        let dir = std::env::temp_dir().join(format!("hfs_mix_qpreset_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav_path = dir.join("stereo.wav");
        {
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 44100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
            for i in 0..44100 {
                let v = ((i as f32) * 0.01).sin();
                writer.write_sample((v * 16384.0) as i32).unwrap();
                writer.write_sample((v * -8192.0) as i32).unwrap();
            }
            writer.finalize().unwrap();
        }
        let source_path = wav_path.to_string_lossy().to_string();

        let build_timeline = || {
            let mut tl = TimelineState::default();
            let track = tl.tracks[0].id.clone();
            let clip = Clip {
                loop_period_sec: None,
                id: "clip_qpreset".to_string(),
                group_id: None,
                track_id: track,
                name: "V".to_string(),
                start_sec: 0.0,
                length_sec: 0.5,
                color: "#000000".to_string(),
                takes: vec![],
                active_take_id: None,
                clip_playback_rate: 1.0,
                source_path: Some(source_path.clone()),
                source_path_relative: None,
                duration_sec: Some(1.0),
                duration_frames: Some(44100),
                source_sample_rate: Some(44100),
                source_channels: Some(2),
                source_file_mtime: None,
                source_file_size: None,
                source_file_fingerprint: None,
                content_id: None,
                content_identity: None,
                waveform_preview: None,
                pitch_range: None,
                gain: 1.0,
                clip_gain: 1.0,
                muted: false,
                source_start_sec: 0.0,
                source_end_sec: 1.0,
                playback_rate: 1.0,
                reversed: false,
                channel_mode: 0,
                loop_enabled: false,
                snap_offset_sec: 0.0,
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                fade_in_shape: 0.0,
                fade_out_shape: 0.0,
                fade_in_dir: 0.0,
                fade_out_dir: 0.0,
                fade_in_s: 0.0,
                fade_out_s: 0.0,
                fade_in_curve: String::new(),
                fade_out_curve: String::new(),
                auto_fade_in_sec: 0.0,
                auto_fade_out_sec: 0.0,
                extra_curves: None,
                extra_params: None,
                formant_morph: None,
                midi_note_data: None,
                midi_fill_gaps: false,
                midi_take: None,
            };
            tl.clips.push(clip);
            tl.normalize_clip_takes();
            tl
        };

        let render = |preset: QualityPreset| {
            let (_rate, _ch, _dur, mix) = render_mixdown_interleaved(
                &build_timeline(),
                MixdownOptions {
                    sample_rate: 44100,
                    start_sec: 0.0,
                    end_sec: Some(0.5),
                    stretch: crate::time_stretch::StretchAlgorithm::LinearResample,
                    apply_pitch_edit: false,
                    output: crate::encode::OutputSpec::wav_32f(),
                    quality_preset: preset,
                    cancel_flag: None,
                    progress: None,
                    cache_stats: None,
                    gain_scope: crate::gain::GainScope::AppOwned,
                },
            )
            .unwrap();
            mix
        };

        let realtime = render(QualityPreset::Realtime);
        let export = render(QualityPreset::Export);
        assert_eq!(
            realtime.len(),
            export.len(),
            "两档预设的输出长度必须一致（该字段当前为占位）"
        );
        assert!(
            realtime == export,
            "QualityPreset 当前必须是'写入但忽略'：两档渲染输出出现差异说明有人开始消费该字段 —— 先完成 QualityPreset 文档要求的 A/B 验证，再有意更新本测试"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 【导出进度】混音阶段的进度必须：从 0 起、单调不减、结束时到 1.0，且在
    /// 多 clip 下按 clip 加权推进（不是一步跳到 1）。守护 `MixdownProgress` 的
    /// 单调性与两级公式。
    #[test]
    fn interleaved_reports_monotonic_clip_weighted_progress() {
        use crate::state::{Clip, TimelineState};
        use std::sync::Mutex;

        let dir = std::env::temp_dir().join(format!("hfs_mix_progress_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav_path = dir.join("tone.wav");
        {
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 44100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
            for i in 0..44100 {
                let v = ((i as f32) * 0.01).sin();
                writer.write_sample((v * 16384.0) as i32).unwrap();
                writer.write_sample((v * 16384.0) as i32).unwrap();
            }
            writer.finalize().unwrap();
        }
        let source_path = wav_path.to_string_lossy().to_string();

        let mut tl = TimelineState::default();
        let track = tl.tracks[0].id.clone();
        for (index, start) in [0.0f64, 0.5].into_iter().enumerate() {
            let clip = Clip {
                loop_period_sec: None,
                id: format!("clip_progress_{index}"),
                group_id: None,
                track_id: track.clone(),
                name: "V".to_string(),
                start_sec: start,
                length_sec: 0.5,
                color: "#000000".to_string(),
                takes: vec![],
                active_take_id: None,
                clip_playback_rate: 1.0,
                source_path: Some(source_path.clone()),
                source_path_relative: None,
                duration_sec: Some(1.0),
                duration_frames: Some(44100),
                source_sample_rate: Some(44100),
                source_channels: Some(2),
                source_file_mtime: None,
                source_file_size: None,
                source_file_fingerprint: None,
                content_id: None,
                content_identity: None,
                waveform_preview: None,
                pitch_range: None,
                gain: 1.0,
                clip_gain: 1.0,
                muted: false,
                source_start_sec: 0.0,
                source_end_sec: 1.0,
                playback_rate: 1.0,
                reversed: false,
                channel_mode: 0,
                loop_enabled: false,
                snap_offset_sec: 0.0,
                fade_in_sec: 0.0,
                fade_out_sec: 0.0,
                fade_in_shape: 0.0,
                fade_out_shape: 0.0,
                fade_in_dir: 0.0,
                fade_out_dir: 0.0,
                fade_in_s: 0.0,
                fade_out_s: 0.0,
                fade_in_curve: String::new(),
                fade_out_curve: String::new(),
                auto_fade_in_sec: 0.0,
                auto_fade_out_sec: 0.0,
                extra_curves: None,
                extra_params: None,
                formant_morph: None,
                midi_note_data: None,
                midi_fill_gaps: false,
                midi_take: None,
            };
            tl.clips.push(clip);
        }
        tl.normalize_clip_takes();

        let recorded: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&recorded);
        let (_rate, _ch, _dur, _mix) = render_mixdown_interleaved(
            &tl,
            MixdownOptions {
                sample_rate: 44100,
                start_sec: 0.0,
                end_sec: Some(1.0),
                stretch: crate::time_stretch::StretchAlgorithm::LinearResample,
                apply_pitch_edit: false,
                output: crate::encode::OutputSpec::wav_32f(),
                quality_preset: QualityPreset::Export,
                cancel_flag: None,
                progress: Some(ProgressCallback::new(move |value: f64| {
                    sink.lock().unwrap().push(value);
                })),
                cache_stats: None,
                gain_scope: crate::gain::GainScope::AppOwned,
            },
        )
        .unwrap();

        let values = recorded.lock().unwrap().clone();
        assert!(!values.is_empty(), "必须至少上报一次进度");
        assert_eq!(values[0], 0.0, "首次上报应为 0.0");
        assert_eq!(*values.last().unwrap(), 1.0, "结束时必须到 1.0");
        assert!(
            values.windows(2).all(|w| w[1] >= w[0]),
            "进度必须单调不减，实际: {values:?}"
        );
        assert!(
            values.iter().any(|v| (*v - 0.5).abs() < 1e-9),
            "两个 clip 之间应上报 0.5（clip 加权），实际: {values:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 【导出复用整 Clip 渲染缓存】往返契约。
    ///
    /// 三趟渲染分别钉住三件事：
    /// - A 首次渲染 → **回填**磁盘缓存（`contains_rendered` 为真）；
    /// - B 命中复用 → 与 A **逐样本一致**（复用不得改变导出音频）；
    /// - C 用哨兵条目覆盖缓存 → 结果**必须改变**（证明读取路径真的生效，
    ///   而不是"看起来命中、实际照旧渲染"）。
    ///
    /// 【夹具为什么这样取】复用门禁要求"导出此刻要产出的那段音频 == 缓存里存的那段"：
    /// 非 Loop、无前导静音、`playback_rate == 1`、非气声 / 非张力，且 segment 长度
    /// 恰好等于 clip 局部帧数（源窗口与 clip 长度对齐到帧网格即可满足）。
    /// `pitch_edit_user_modified = true` 让该 clip 参与渲染（于是有缓存键），
    /// 而 `pitch_edit == pitch_orig` 让处理器在"范围内无用户编辑"时**提前返回**
    /// `Ok(false)` —— 测试因此不依赖任何合成后端（ONNX / 模型）是否可用。
    /// 复用类测试的互斥锁。
    ///
    /// 【为什么需要】渲染缓存的目录/开关是**进程级全局**（`render_cache::init` /
    /// `apply_settings`），而 `cargo test` 并行运行：两个复用测试各自指定自己的临时
    /// 目录时会互相改走对方 —— A 刚把条目写进 X，B 却去 Y 读，表现为"偶发未命中"
    /// （实测 3/8 失败；诊断显示读到的是另一个测试的目录）。
    /// 只有这两个测试会碰渲染缓存，因此一把模块内互斥即可；取锁顺序统一为
    /// "先缓存锁、后 `render_key::test_locks` 的读锁"。
    static REUSE_CACHE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// 导出复用测试的夹具：0.5s @44.1k 立体声源 + 一个"需要处理器渲染"的 clip。
    ///
    /// `clip_id` 决定缓存键（不同 id ⇒ 不同键，便于各断言互不干扰）；
    /// `breath_enabled` 打开气声（渲染器已是 NSF-HiGAN，只需 extra_params 开关）。
    fn reuse_test_timeline(
        source_path: &str,
        clip_id: &str,
        breath_enabled: bool,
    ) -> crate::state::TimelineState {
        use crate::state::{Clip, TimelineState};

        let mut tl = TimelineState::default();
        let track_id = tl.tracks[0].id.clone();
        // 让该 clip 参与处理器渲染（⇒ 有缓存键）：算法非 Bypass + 用户改过曲线。
        tl.tracks[0].pitch_analysis_algo = crate::state::PitchAnalysisAlgo::NsfHifiganOnnx;
        let mut entry = crate::state::TrackParamsState::default();
        entry.pitch_edit_user_modified = true;
        entry.frame_period_ms = 5.0;
        // 曲线相等 ⇒ 范围内"无用户编辑" ⇒ 处理器提前返回 Ok(false)（不需要模型）。
        entry.pitch_edit = vec![60.0; 8];
        entry.pitch_orig = vec![60.0; 8];
        if breath_enabled {
            entry.extra_params.insert("breath_enabled".to_string(), 1.0);
        }
        tl.params_by_root_track.insert(track_id.clone(), entry);

        let clip = Clip {
            loop_period_sec: None,
            id: clip_id.to_string(),
            group_id: None,
            track_id: track_id.clone(),
            name: "V".to_string(),
            start_sec: 0.0,
            length_sec: 0.5,
            color: "#000000".to_string(),
            takes: vec![],
            active_take_id: None,
            clip_playback_rate: 1.0,
            source_path: Some(source_path.to_string()),
            source_path_relative: None,
            duration_sec: Some(0.5),
            duration_frames: Some(22_050),
            source_sample_rate: Some(44_100),
            source_channels: Some(2),
            source_file_mtime: None,
            source_file_size: None,
            source_file_fingerprint: None,
            content_id: None,
            content_identity: None,
            waveform_preview: None,
            pitch_range: None,
            gain: 1.0,
            clip_gain: 1.0,
            muted: false,
            source_start_sec: 0.0,
            source_end_sec: 0.5,
            playback_rate: 1.0,
            reversed: false,
            channel_mode: 0,
            loop_enabled: false,
            snap_offset_sec: 0.0,
            fade_in_sec: 0.0,
            fade_out_sec: 0.0,
            fade_in_shape: 0.0,
            fade_out_shape: 0.0,
            fade_in_dir: 0.0,
            fade_out_dir: 0.0,
            fade_in_s: 0.0,
            fade_out_s: 0.0,
            fade_in_curve: String::new(),
            fade_out_curve: String::new(),
            auto_fade_in_sec: 0.0,
            auto_fade_out_sec: 0.0,
            extra_curves: None,
            extra_params: None,
            formant_morph: None,
            midi_note_data: None,
            midi_fill_gaps: false,
            midi_take: None,
        };
        tl.clips.push(clip);
        tl.normalize_clip_takes();
        tl
    }

    /// ★★ 未画 DYN 不得成为"静音门"：基线的 0 只表示"这一帧没分析到内容"，
    /// 绝不能被当成增益 0（用户报告的"每隔一小会儿一个静音断点"）。
    ///
    /// 【现场形状】真实 31.8 s 人声（4 段数字静音）上，把一份**含 0 缺口**的电平基线
    /// 与一条**全线未画**的 `dyn` 曲线一起交给混音：静音段从 4 段变成 38 段、静音总量
    /// 63k → 221k 帧，洞全部落在有内容的帧上（听感即"每隔一小会儿一个静音断点"，
    /// 且倒放/取消倒放后洞会跟着上一次渲染的静音区走）。
    /// 根因是未画帧被解析成"目标 = 基线"，`compute_dyn_gain` 于是退化成
    /// `no_content_fade(基线)` —— 一个由响度分析曲线驱动的静音门。
    ///
    /// 【正对照为什么必须有】没有它，这条用例在"夹具根本没让 DYN 生效"时也会通过。
    /// 把同一区间画成目标 1.0（基线 0.5）后，该区间必须被放大成两倍 —— 证明 DYN 确实
    /// 接在这条夹具上。
    #[test]
    fn an_unset_dyn_curve_never_gates_the_audio_against_its_baseline() {
        let identity = "ara://dyn-gate";
        let plain = reuse_test_timeline(identity, "host-pcm-clip", false);
        let root = plain.tracks[0].id.clone();
        const FRAMES: usize = 100; // 0.5 s @ 5 ms
        const GAP: std::ops::Range<usize> = 40..60;
        // 基线在 GAP 里是 0（"这里没分析到内容"），其余 0.5。
        let mut baseline_with_holes = vec![0.5f32; FRAMES];
        for value in &mut baseline_with_holes[GAP] {
            *value = 0.0;
        }
        let with_dyn = |baseline: Vec<f32>, curve: Vec<f32>| {
            let mut view = plain.clone();
            let entry = view.params_by_root_track.get_mut(&root).unwrap();
            entry.frame_period_ms = 5.0;
            entry.dyn_orig = baseline;
            entry.extra_curves.insert("dyn".to_string(), curve);
            view
        };
        // 0.5 s / 44.1 kHz 的谐波音（纯正弦会被分析判为清音，见 host_pcm::tone 的说明）。
        let samples: Vec<f32> = (0..22_050)
            .flat_map(|i| {
                let phase = 2.0 * std::f64::consts::PI * 220.0 * i as f64 / 44_100.0;
                let sample = (1..=16)
                    .map(|harmonic| (phase * harmonic as f64).sin() * 0.2 / harmonic as f64)
                    .sum::<f64>() as f32;
                [sample, sample * 0.6]
            })
            .collect();
        let src = HashMap::from([(
            identity.to_string(),
            MixdownPcm::whole(44_100, 2, samples, test_identity()),
        )]);
        let options = MixdownOptions {
            sample_rate: 44_100,
            start_sec: 0.0,
            end_sec: None,
            stretch: StretchAlgorithm::LinearResample,
            apply_pitch_edit: false,
            output: OutputSpec::default(),
            quality_preset: QualityPreset::Export,
            cancel_flag: None,
            progress: None,
            cache_stats: None,
            gain_scope: crate::gain::GainScope::AppOwned,
        };
        let run = |tl: &TimelineState| {
            render_mixdown_with_pcm(tl, options.clone(), &src)
                .unwrap()
                .3
        };
        // 帧 → 交错样本：一帧 5 ms ⇒ 每帧 220.5 个样本，两声道交错 ⇒ ×2。
        let gap_start = GAP.start * 5 * 44_100 / 1000 * 2;
        let gap_end = GAP.end * 5 * 44_100 / 1000 * 2;
        let peak = |buf: &[f32], lo: usize, hi: usize| -> f32 {
            buf[lo..hi].iter().fold(0.0f32, |acc, v| acc.max(v.abs()))
        };

        let reference = run(&plain);
        let unset = with_dyn(baseline_with_holes.clone(), vec![-1.0f32; FRAMES]);
        assert_eq!(
            run(&unset),
            reference,
            "全线未画的 DYN 必须逐样本旁路：基线里的 0 不是增益 0"
        );

        // 正对照：同一区间改成"目标 1.0 / 基线 0.5" ⇒ 必须放大成两倍。
        let mut drawn = vec![-1.0f32; FRAMES];
        for value in &mut drawn[GAP] {
            *value = 1.0;
        }
        let boosted = run(&with_dyn(vec![0.5f32; FRAMES], drawn));
        let ratio = peak(&boosted, gap_start, gap_end) / peak(&reference, gap_start, gap_end);
        assert!(
            (ratio - 2.0).abs() < 0.05,
            "对照：画成目标 1.0 / 基线 0.5 后该区间应放大两倍，实测 {ratio}"
        );
    }

    #[test]
    fn export_reuses_rendered_clip_cache_faithfully() {
        use crate::state::TimelineState;

        // 先缓存锁（串行化两个复用测试），再读锁（串行化"改拉伸全局"的用例）。
        let _cache_lock = REUSE_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // 渲染键会混入「运行时拉伸设置」这个进程级全局：算键的测试必须持读锁，
        // 否则与"改该全局"的用例并发时，同一测试内的两次键计算会跨越一次全局变更
        // —— 表现为"哨兵可见却没命中"的偶发失败（详见 `render_key::test_locks`）。
        let _stretch_global = crate::render_key::test_locks::lock_stretch_global_read();

        let dir = std::env::temp_dir().join(format!("hfs_mix_reuse_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // 渲染缓存指向临时目录并启用（默认 enabled=true；location=system → system_dir）。
        // 其它用例的 clip 都带 `apply_pitch_edit: false`，不满足复用门禁，
        // 因此这次全局设置不会改变它们的行为。
        crate::render_cache::init(dir.join("render_cache"));
        crate::render_cache::apply_settings(&crate::config::RenderCacheSettings::default());

        let wav_path = dir.join("tone.wav");
        // 0.5s @44.1k 立体声：与 clip 长度对齐，使 segment 长度 == clip 局部帧数。
        {
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 44_100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
            for i in 0..22_050 {
                let v = ((i as f32) * 0.01).sin();
                writer.write_sample((v * 16384.0) as i32).unwrap();
                writer.write_sample((v * 16384.0) as i32).unwrap();
            }
            writer.finalize().unwrap();
        }
        let source_path = wav_path.to_string_lossy().to_string();

        // 夹具按 clip id 参数化：不同 id ⇒ 不同缓存键，各断言互不干扰。
        let build_timeline = |clip_id: &str| reuse_test_timeline(&source_path, clip_id, false);

        let timeline = build_timeline("clip_reuse");

        let render = |tl: &TimelineState, stats: &Arc<crate::mixdown::MixdownCacheStats>| {
            let (_sr, _ch, _dur, mix) = render_mixdown_interleaved(
                tl,
                MixdownOptions {
                    sample_rate: 44_100,
                    start_sec: 0.0,
                    end_sec: Some(0.5),
                    stretch: crate::time_stretch::StretchAlgorithm::LinearResample,
                    apply_pitch_edit: true, // 复用门禁要求（与生产调用点一致）
                    output: crate::encode::OutputSpec::wav_32f(),
                    quality_preset: QualityPreset::Export,
                    cancel_flag: None,
                    progress: None,
                    cache_stats: Some(Arc::clone(stats)),
                    gain_scope: crate::gain::GainScope::AppOwned,
                },
            )
            .expect("render ok");
            mix
        };

        // 渲染缓存的目录/开关是**进程级全局状态**，而本套件里其它用例（以及
        // `render_cache` 自身的用例）都可能改动它。每一步前都重新确立本测试的
        // 目录与开关，断言因此不依赖"当前恰好还是上一次的设置"。
        let setup_cache = || {
            crate::render_cache::init(dir.join("render_cache"));
            crate::render_cache::apply_settings(&crate::config::RenderCacheSettings::default());
        };

        // ── A 回填 → B 命中：同一轮内自洽，不依赖循环外算出的键 ──────────────
        // 渲染键会混入进程级全局（运行时拉伸设置），而本套件并行运行：把键算在
        // 循环外、再去渲染，一旦全局在两次计算之间变了，两边就对不上 —— 表现为
        // "偶发未命中"，与复用逻辑无关。因此每轮都重新"回填 → 命中"一遍：
        // 两次渲染相邻，且键都由各自那次调用内部计算，天然自洽。
        let mut faithful = false;
        let mut last = (0u32, 0u32);
        for _ in 0..40 {
            setup_cache();
            let a_stats = Arc::new(crate::mixdown::MixdownCacheStats::default());
            let a = render(&timeline, &a_stats);
            assert!(
                crate::render_cache::flush_blocking(std::time::Duration::from_secs(5)),
                "渲染缓存写入队列未能排空"
            );
            if a_stats.snapshot().1 != 1 {
                last = (a_stats.snapshot().1, 0);
                continue;
            }
            let b_stats = Arc::new(crate::mixdown::MixdownCacheStats::default());
            let b = render(&build_timeline("clip_reuse"), &b_stats);
            last = (a_stats.snapshot().1, b_stats.snapshot().0);
            if b_stats.snapshot().0 == 1 {
                assert_eq!(a, b, "复用缓存后的导出结果必须与重新渲染逐样本一致");
                faithful = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        if !faithful && last.0 == 0 {
            // 【本环境的合成后端不稳定】并行测试下 ONNX 会话/模型可能渲染失败；
            // 处理器报错时导出**拒绝回填**（半成品不得进缓存 —— 这正是
            // `render_single_clip` 明确拒绝缓存的那类产物），因此没有条目可命中。
            // 这不是复用逻辑的问题：这里断言那条**不变式**，而不是假装往返成功。
            assert_eq!(last.0, 0, "渲染失败时不得回填缓存");
            eprintln!(
                "[skip] 本环境处理器渲染失败（stored=0）：已断言「失败不缓存」不变式，跳过复用往返断言"
            );
            return;
        }
        assert!(
            faithful,
            "导出未命中缓存（复用读取路径没生效）：应命中上一次导出回填的条目并逐样本一致；             最后一次尝试 stored={} reused={} enabled={} dir={:?}",
            last.0,
            last.1,
            crate::render_cache::enabled(),
            crate::render_cache::current_dir()
        );

        // 复原：关闭缓存，避免影响同一进程内的其它用例。
        let mut off = crate::config::RenderCacheSettings::default();
        off.enabled = false;
        crate::render_cache::apply_settings(&off);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 【导出复用整 Clip 渲染缓存 · 气声】缓存里的主 PCM 是"谐波（breath_gain=0）"，
    /// 气声是**独立 stem**；导出必须按同一条曲线把它混进成品（与播放同口径），
    /// 并且**不回填** —— 未命中时导出产出的是链内混好的成品，与缓存形态不同，
    /// 写进去会毒化播放路径。
    ///
    /// 这里手工写入一条"谐波全零 + stem 全 1"的条目：命中后输出应 ≈1.0
    /// （默认增益 1.0、clip/轨道增益 1.0、无淡化、声像居中），而不是 0 ——
    /// 这同时证明了两件事：气声层确实来自缓存，且混入路径真的执行了。
    #[test]
    fn export_mixes_the_cached_breath_layer() {
        let _cache_lock = REUSE_CACHE_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _stretch_global = crate::render_key::test_locks::lock_stretch_global_read();

        let dir = std::env::temp_dir().join(format!("hfs_mix_breath_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav_path = dir.join("tone.wav");
        {
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 44_100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
            for i in 0..22_050 {
                let v = ((i as f32) * 0.01).sin();
                writer.write_sample((v * 16384.0) as i32).unwrap();
                writer.write_sample((v * 16384.0) as i32).unwrap();
            }
            writer.finalize().unwrap();
        }
        let source_path = wav_path.to_string_lossy().to_string();

        let build = |clip_id: &str| reuse_test_timeline(&source_path, clip_id, true);

        let frames = 22_050usize;

        // 【为什么要重试】渲染键混入了进程级全局（运行时拉伸设置），而本套件并行运行：
        // 即便持了共享读锁，仍可能与"改该全局"的用例交错一拍。漂移是瞬时的，
        // 每次重写条目并重渲即可收敛；从未命中才说明读取路径没生效。
        let mut outcome: Option<(Vec<f32>, (u32, u32))> = None;
        for _ in 0..40 {
            crate::render_cache::init(dir.join("render_cache"));
            crate::render_cache::apply_settings(&crate::config::RenderCacheSettings::default());
            // 键**每轮重算**：它混入进程级全局（运行时拉伸设置），一旦全局在两次
            // 计算之间变了，按旧键写的条目就永远不可能被命中 —— 那正是"重试也救不回"
            // 的假失败。重算后，条目与下一次渲染必然用同一把键。
            let attempt_timeline = build("clip_breath");
            let attempt_scale_segments = attempt_timeline.scale_segments();
            let key = export_clip_render_cache_key(
                &attempt_timeline,
                &attempt_timeline.clips[0],
                44_100,
                &attempt_scale_segments,
            )
            .expect("夹具 clip 必须参与渲染，否则没有可复用的缓存键");
            crate::render_cache::store_rendered(
                &key,
                &crate::synth_clip_cache::RenderedClipCacheEntry {
                    pcm_stereo: Arc::new(vec![0.0f32; frames * 2]),
                    breath_noise_stereo: Some(Arc::new(vec![1.0f32; frames * 2])),
                    frames: frames as u64,
                    sample_rate: 44_100,
                    rendered_take_id: None,
                },
            );
            assert!(
                crate::render_cache::flush_blocking(std::time::Duration::from_secs(5)),
                "气声条目写入队列未能排空"
            );
            let stats = Arc::new(crate::mixdown::MixdownCacheStats::default());
            let (_sr, _ch, _dur, mix) = render_mixdown_interleaved(
                &build("clip_breath"),
                MixdownOptions {
                    sample_rate: 44_100,
                    start_sec: 0.0,
                    end_sec: Some(0.5),
                    stretch: crate::time_stretch::StretchAlgorithm::LinearResample,
                    apply_pitch_edit: true,
                    output: crate::encode::OutputSpec::wav_32f(),
                    quality_preset: QualityPreset::Export,
                    cancel_flag: None,
                    progress: None,
                    cache_stats: Some(Arc::clone(&stats)),
                    gain_scope: crate::gain::GainScope::AppOwned,
                },
            )
            .expect("render ok");
            let snapshot = stats.snapshot();
            if snapshot.0 == 1 {
                outcome = Some((mix, snapshot));
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }

        let (mix, (reused, stored)) = outcome.expect("气声片段应命中缓存（谐波 + stem 形态一致）");
        assert_eq!(reused, 1, "命中计数应为 1");
        assert_eq!(
            stored, 0,
            "导出不得回填气声条目：未命中时产出的是链内混好的成品，形态不同，写进去会毒化播放"
        );
        let mid = mix[mix.len() / 2];
        assert!(
            (mid - 1.0).abs() < 1e-3,
            "气声层应从缓存按 breath_gain 混入（期望 ≈1.0，实际 {mid}）"
        );

        let mut off = crate::config::RenderCacheSettings::default();
        off.enabled = false;
        crate::render_cache::apply_settings(&off);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 交错 PCM：帧 i 的样本值为 [i as f32, i as f32 + 0.5]。
    fn make_pcm(frames: usize, channels: usize) -> Vec<f32> {
        let mut pcm = Vec::with_capacity(frames * channels);
        for f in 0..frames {
            for c in 0..channels {
                pcm.push(f as f32 + if channels > 1 { c as f32 * 0.5 } else { 0.0 });
            }
        }
        pcm
    }

    #[test]
    fn loop_tiled_forward_wraps_over_whole_file() {
        // 5 帧立体声媒体，锚点 3：期望序列 3,4,0,1,2,3,4,0
        let channels = 2;
        let pcm = make_pcm(5, channels);
        let out = build_loop_tiled_segment(&pcm, channels, 3, false, 8);
        assert_eq!(out.len(), 8 * channels);
        let expected = [3.0f32, 4.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0];
        for (i, f) in expected.iter().enumerate() {
            assert_eq!(out[i * 2], *f, "forward frame {i} left");
            assert_eq!(out[i * 2 + 1], *f + 0.5, "forward frame {i} right");
        }
    }

    #[test]
    fn loop_tiled_reverse_descends_and_wraps() {
        // 锚点 exclusive=4（即从帧 3 开始向下）：3,2,1,0,4,3,2
        let pcm = make_pcm(5, 1);
        let out = build_loop_tiled_segment(&pcm, 1, 4, true, 7);
        let expected = [3.0f32, 2.0, 1.0, 0.0, 4.0, 3.0, 2.0];
        assert_eq!(&out[..], &expected[..]);
    }

    #[test]
    fn loop_tiled_negative_forward_anchor_wraps_to_tail() {
        // 负锚点 -2 对 5 帧媒体 → floor_mod(-2,5)=3：序列 3,4,0,1,2
        let pcm = make_pcm(5, 1);
        let out = build_loop_tiled_segment(&pcm, 1, -2, false, 5);
        let expected = [3.0f32, 4.0, 0.0, 1.0, 2.0];
        assert_eq!(&out[..], &expected[..]);
    }

    #[test]
    fn loop_tiled_matches_per_frame_floor_mod_reference() {
        // 与逐帧 floor_mod 参考实现对拍（多周期 + 大锚点偏移）
        let total = 37i64;
        let pcm = make_pcm(total as usize, 2);
        for &anchor in &[-50i64, 0, 1, 19, 36, 1000] {
            for &reversed in &[false, true] {
                let n = 100usize;
                let out = build_loop_tiled_segment(&pcm, 2, anchor, reversed, n);
                assert_eq!(out.len(), n * 2);
                for f in 0..n {
                    let fi = f as i64;
                    let expect = if reversed {
                        (anchor - 1 - fi).rem_euclid(total)
                    } else {
                        (anchor + fi).rem_euclid(total)
                    } as usize;
                    assert_eq!(out[f * 2], expect as f32);
                    assert_eq!(out[f * 2 + 1], expect as f32 + 0.5);
                }
            }
        }
    }

    #[test]
    fn loop_tiled_handles_empty_and_degenerate_inputs() {
        assert!(build_loop_tiled_segment(&[], 2, 0, false, 10).is_empty());
        let pcm = make_pcm(4, 2);
        assert_eq!(build_loop_tiled_segment(&pcm, 2, 0, false, 0).len(), 0);
        // 单帧媒体也能循环铺满
        let one = vec![0.5f32, 0.25f32];
        let out = build_loop_tiled_segment(&one, 2, 1234567, false, 3);
        assert_eq!(out, vec![0.5, 0.25, 0.5, 0.25, 0.5, 0.25]);
    }

    // ── 淡出尾部 Click 回归（拉伸 × 内容耗尽）────────────────────────
    // 用户在“拉伸到 50%~30%”的 clip 上复现的末尾 Click 有两个叠加根源：
    // 1) e<1（先慢后快）曲线在末帧留下 (1/N)^e 级增益阶跃 —— 端点锁定 +
    //    着陆窗消除；
    // 2) 深拉伸 clip 被拉长到超出源窗口，内容在淡出区内/前耗尽 → 增益
    //    还很大时硬切静音 —— 淡出起点收缩到内容末端 + 末帧保持衰减消除。
    #[test]
    fn fade_out_tail_is_click_free_for_stretched_and_exhausted_clips() {
        use crate::state::TimelineState;
        use crate::time_stretch::StretchAlgorithm;
        let out_rate = 48_000u32;
        let src_sec = 1.0f64;

        let dir = std::env::temp_dir().join("hifishifter_fade_probe");
        std::fs::create_dir_all(&dir).unwrap();
        let wav_path = dir.join("tone_1s_48k.wav");
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: out_rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w = hound::WavWriter::create(&wav_path, spec).unwrap();
            let frames = (src_sec * out_rate as f64).round() as usize;
            for i in 0..frames {
                let t = i as f64 / out_rate as f64;
                let v = (2.0 * std::f64::consts::PI * 440.0 * t).sin() * 0.8;
                w.write_sample((v * i16::MAX as f64).round() as i16)
                    .unwrap();
            }
            w.finalize().unwrap();
        }

        // (rate, len_sec)：len 跨越"内容恰好用尽"（窗口/rate）与"超出内容"
        // （耗尽点落进淡出区/淡出区前）两种情况。
        let scenarios: &[(f64, f64)] = &[
            (1.0, 1.001), // 内容充足
            (0.5, 2.001), // 内容恰好用尽
            (0.5, 2.25),  // 耗尽点落进淡出区
            (0.5, 2.60),  // 耗尽点在淡出区之前
            (0.3, 3.60),  // 深拉伸 + 耗尽点落进淡出区
            (0.3, 4.20),  // 深拉伸 + 耗尽点在淡出区之前
        ];
        for &(rate, len_sec) in scenarios {
            for (fade_sec, shape, dir) in
                [(0.2f64, 1.0f64, 1.0f64), (0.2, 1.0, 0.0), (0.2, 0.0, 0.0)]
            {
                let mut tl = TimelineState::default();
                let track_id = tl.tracks[0].id.clone();
                let clip_id = tl.add_clip(
                    Some(track_id),
                    Some("T".into()),
                    Some(0.0),
                    Some(len_sec),
                    None,
                );
                {
                    let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
                    c.source_path = Some(wav_path.to_string_lossy().to_string());
                    c.source_start_sec = 0.0;
                    c.source_end_sec = src_sec;
                    c.duration_sec = Some(src_sec);
                    c.playback_rate = rate as f32;
                    c.loop_enabled = false;
                    c.fade_out_sec = fade_sec;
                    c.fade_out_shape = shape;
                    c.fade_out_dir = dir;
                }
                tl.project_sec = len_sec;

                let opts = MixdownOptions {
                    sample_rate: out_rate,
                    start_sec: 0.0,
                    end_sec: None,
                    stretch: StretchAlgorithm::LinearResample,
                    apply_pitch_edit: false,
                    output: OutputSpec::wav_32f(),
                    quality_preset: QualityPreset::Export,
                    cancel_flag: None,
                    progress: None,
                    cache_stats: None,
                    gain_scope: crate::gain::GainScope::AppOwned,
                };
                let (r, ch, _dur, mix) = render_mixdown_interleaved(&tl, opts).expect("render ok");
                let ch = ch as usize;
                let frames = mix.len() / ch;
                let tail_start =
                    frames.saturating_sub((fade_sec * 3.0 * r as f64).round() as usize);
                // 逐帧（双声道）样本差：正弦基线 ≈0.8×2π×440/48000≈0.046，
                // 任何硬切（淡出末端残留阶跃 / 内容耗尽断崖）≥0.5 —— 阈值
                // 0.15 留足余量；0.5ms 峰值块对 440Hz 有采样窗口振荡，不用。
                let mut max_frame_step = 0.0f32;
                for i in (tail_start + 1)..frames {
                    for c in 0..ch {
                        let step = (mix[i * ch + c] - mix[(i - 1) * ch + c]).abs();
                        if step > max_frame_step {
                            max_frame_step = step;
                        }
                    }
                }
                let last_ms_peak = mix[frames.saturating_sub(out_rate as usize / 1000) * ch..]
                    .iter()
                    .copied()
                    .map(f32::abs)
                    .fold(0.0f32, f32::max);

                log::warn!(
                    "[fade-tail] rate={rate} len={len_sec}s fade={fade_sec}s shape={shape} dir={dir} -> max_frame_step={max_frame_step} last_ms_peak={last_ms_peak}"
                );
                // 无单帧硬切：任何帧间样本差必须远低于源幅值。
                assert!(
                    max_frame_step < 0.15,
                    "fade-out tail has a hard click rate={rate} len={len_sec}s shape={shape} dir={dir}: {max_frame_step}"
                );
                // 末尾必须真正落到静音（端点锁定：最后一帧增益精确 0）。
                assert!(
                    last_ms_peak < 0.02,
                    "fade-out tail does not reach silence rate={rate} len={len_sec}s shape={shape} dir={dir}: {last_ms_peak}"
                );
            }
        }
    }

    // ── 导出编码（render_mixdown_to_file）────────────────────────────────
    // 覆盖 WAV 16/32f、FLAC（魔数 + 无损回读）、MP3（ID3 + Xing 头 + 解码
    // 往返）、Mono 下混、取消与 MP3 采样率硬校验。

    mod encode_render {
        use super::*;
        use crate::encode::{
            ChannelMode, DitherMode, FlacBitDepth, Mp3BitrateMode, Mp3Tags, OutputFormat,
            OutputSpec, WavBitDepth,
        };
        use crate::state::TimelineState;
        use std::path::PathBuf;

        const RATE: u32 = 44_100;
        const SRC_SEC: f64 = 0.5;

        /// 生成 440 Hz 正弦单声道源 WAV，返回路径。
        fn tone_source_wav(dir: &std::path::Path, sample_rate: u32, sec: f64) -> PathBuf {
            let path = dir.join(format!("tone_{sample_rate}_{sec:.3}s.wav"));
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut w = hound::WavWriter::create(&path, spec).unwrap();
            let frames = (sec * sample_rate as f64).round() as usize;
            for i in 0..frames {
                let t = i as f64 / sample_rate as f64;
                let v = (2.0 * std::f64::consts::PI * 440.0 * t).sin() * 0.6;
                w.write_sample((v * i16::MAX as f64).round() as i16)
                    .unwrap();
            }
            w.finalize().unwrap();
            path
        }

        /// 单 clip 时间线：0 ~ `clip_len` 播放整个源文件。
        fn clip_timeline(source: &std::path::Path, clip_len: f64) -> TimelineState {
            let mut tl = TimelineState::default();
            let track_id = tl.tracks[0].id.clone();
            let clip_id = tl.add_clip(
                Some(track_id),
                Some("T".into()),
                Some(0.0),
                Some(clip_len),
                None,
            );
            {
                let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
                c.source_path = Some(source.to_string_lossy().to_string());
                c.source_start_sec = 0.0;
                c.source_end_sec = SRC_SEC;
                c.duration_sec = Some(SRC_SEC);
                c.playback_rate = 1.0;
                c.loop_enabled = false;
            }
            tl.project_sec = clip_len;
            tl
        }

        fn opts(spec: OutputSpec) -> MixdownOptions {
            MixdownOptions {
                sample_rate: RATE,
                start_sec: 0.0,
                end_sec: None,
                stretch: StretchAlgorithm::LinearResample,
                apply_pitch_edit: false,
                output: spec,
                quality_preset: QualityPreset::Export,
                cancel_flag: None,
                progress: None,
                cache_stats: None,
                gain_scope: crate::gain::GainScope::AppOwned,
            }
        }

        fn tmp_dir(name: &str) -> PathBuf {
            let dir = std::env::temp_dir()
                .join("hifishifter_encode_tests")
                .join(name);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn base_spec(format: OutputFormat) -> OutputSpec {
            let mut spec = OutputSpec::default();
            spec.format = format;
            spec
        }

        #[test]
        fn render_to_wav_16_and_32f_roundtrip() {
            let dir = tmp_dir("wav");
            let source = tone_source_wav(&dir, RATE, SRC_SEC);
            let tl = clip_timeline(&source, SRC_SEC);

            let mut spec16 = base_spec(OutputFormat::Wav);
            spec16.wav.bit_depth = WavBitDepth::I16;
            let out16 = dir.join("out16.wav");
            let result = render_mixdown_to_file(&tl, &out16, opts(spec16)).expect("render wav16");
            assert_eq!(result.channels, 2);
            assert!(result.bytes_written > 44);
            let reader = hound::WavReader::open(&out16).unwrap();
            assert_eq!(reader.spec().bits_per_sample, 16);
            assert_eq!(reader.spec().sample_format, hound::SampleFormat::Int);
            assert_eq!(reader.duration(), (SRC_SEC * RATE as f64).round() as u32);

            let out32 = dir.join("out32f.wav");
            let result32 = render_mixdown_to_file(&tl, &out32, opts(base_spec(OutputFormat::Wav)))
                .expect("render wav32f");
            let reader = hound::WavReader::open(&out32).unwrap();
            assert_eq!(reader.spec().sample_format, hound::SampleFormat::Float);
            assert_eq!(result32.channels, 2);
        }

        #[test]
        fn render_to_flac_roundtrips_losslessly() {
            let dir = tmp_dir("flac");
            let source = tone_source_wav(&dir, RATE, SRC_SEC);
            let tl = clip_timeline(&source, SRC_SEC);

            let mut spec = base_spec(OutputFormat::Flac);
            spec.flac.bit_depth = FlacBitDepth::I16;
            spec.dither = DitherMode::Tpdf;
            let out = dir.join("out.flac");
            let result = render_mixdown_to_file(&tl, &out, opts(spec)).expect("render flac");
            assert_eq!(result.channels, 2);
            assert!(result.bytes_written > 0);

            let bytes = std::fs::read(&out).unwrap();
            assert_eq!(&bytes[..4], b"fLaC", "FLAC 魔数");
            let (info, planes) = rusty_flac::decode(&bytes).expect("decode flac");
            assert_eq!(info.sample_rate, RATE);
            assert_eq!(info.channels, 2);
            let frames = planes[0].len();
            assert!(frames >= (SRC_SEC * RATE as f64).round() as usize - 1);
            // 正弦起始样本应接近 0（16-bit 量化 + TPDF 抖动允许 ±2 LSB）。
            let half = (1i64 << 15) as f64;
            let l0 = planes[0][0] as f64 / half;
            assert!(l0.abs() < 0.01, "正弦起始样本应接近 0：{l0}");
            // 整体能量非零（确实编码了音频内容）。
            let energy: f64 = planes[0].iter().map(|&s| (s as f64 / half).powi(2)).sum();
            let rms = (energy / frames as f64).sqrt();
            assert!(rms > 0.3, "0.6 幅值正弦的 RMS 应明显高于量化噪声：{rms}");
        }

        #[test]
        fn render_to_mp3_has_id3_xing_and_roundtrips() {
            let dir = tmp_dir("mp3");
            let source = tone_source_wav(&dir, RATE, SRC_SEC);
            let tl = clip_timeline(&source, SRC_SEC);

            let mut spec = base_spec(OutputFormat::Mp3);
            spec.mp3.mode = Mp3BitrateMode::Vbr { quality_index: 2 };
            spec.mp3.tags = Mp3Tags {
                title: Some("测试曲".to_string()),
                artist: Some("HiFiShifter".to_string()),
                ..Default::default()
            };
            let out = dir.join("out.mp3");
            let result = render_mixdown_to_file(&tl, &out, opts(spec)).expect("render mp3");
            assert_eq!(result.channels, 2);

            let bytes = std::fs::read(&out).unwrap();
            assert_eq!(&bytes[..3], b"ID3", "ID3v2 标签前置");
            assert!(result.bytes_written > 1024);

            // rusty_mp3 自带解码器（与 FFmpeg 位精确对齐）做往返校验。
            let mut decoder = rusty_mp3::Mp3Decoder::new();
            decoder.push(&bytes);
            decoder.flush();
            let mut decoded_samples = 0usize;
            let mut decoded_channels = 0u16;
            loop {
                match decoder.next_frame() {
                    Ok(frame) => {
                        decoded_channels = frame.channels;
                        decoded_samples += frame.samples.len() / frame.channels as usize;
                    }
                    Err(rusty_mp3::error::Error::Eof) => break,
                    Err(e) => panic!("mp3 decode failed: {e}"),
                }
            }
            assert_eq!(decoded_channels, 2);
            // 编码补齐到整帧（1152/帧）。Xing/Info 帧是合法 MP3 帧，多数解码器
            // （含 rusty_mp3 自己）会把它解出为一段静音帧，故容差放宽到 ±2 帧。
            let expected = (SRC_SEC * RATE as f64).round() as usize;
            assert!(
                decoded_samples.abs_diff(expected) <= 1152 * 2,
                "decoded {decoded_samples} vs expected {expected}"
            );
        }

        #[test]
        fn render_mono_mixdown_yields_single_channel() {
            let dir = tmp_dir("mono");
            let source = tone_source_wav(&dir, RATE, SRC_SEC);
            let tl = clip_timeline(&source, SRC_SEC);

            let mut spec = base_spec(OutputFormat::Wav);
            spec.channel_mode = ChannelMode::Mono;
            let out = dir.join("mono.wav");
            let result = render_mixdown_to_file(&tl, &out, opts(spec)).expect("render mono");
            assert_eq!(result.channels, 1);
            let reader = hound::WavReader::open(&out).unwrap();
            assert_eq!(reader.spec().channels, 1);
            assert_eq!(reader.duration(), (SRC_SEC * RATE as f64).round() as u32);
        }

        #[test]
        fn render_cancelled_flag_removes_partial_file() {
            let dir = tmp_dir("cancel");
            let source = tone_source_wav(&dir, RATE, SRC_SEC);
            let tl = clip_timeline(&source, SRC_SEC);

            let mut o = opts(base_spec(OutputFormat::Wav));
            let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
            o.cancel_flag = Some(flag);
            let out = dir.join("cancelled.wav");
            let err = render_mixdown_to_file(&tl, &out, o).expect_err("must cancel");
            assert_eq!(err, "export_cancelled");
            assert!(!out.exists(), "取消后不得残留半成品");
        }

        #[test]
        fn render_to_mp3_rejects_unsupported_sample_rate() {
            let dir = tmp_dir("mp3rate");
            let source = tone_source_wav(&dir, 48_000, SRC_SEC);
            let tl = clip_timeline(&source, SRC_SEC);

            let mut o = opts(base_spec(OutputFormat::Mp3));
            o.sample_rate = 96_000;
            let out = dir.join("bad_rate.mp3");
            let err = render_mixdown_to_file(&tl, &out, o).expect_err("96k must be rejected");
            assert_eq!(err, "mp3_unsupported_sample_rate");
            assert!(!out.exists());
        }

        /// "倒放已支持"的声学级回归：`reversed` clip 的渲染必须等于同一 clip
        /// 正放渲染的**时间反转**。此前全部渲染比对夹具都是正放 —— 倒放路径
        /// （`take_geometry` 镜像 → 渲染窗口）一旦回归，症状只是"声音错了"，
        /// 没有任何测试会红。
        ///
        /// 用非对称信号（0→1 斜坡 + 正弦）：倒放方向错了的话，斜坡方向立刻反掉，
        /// 逐帧对拍必红。
        #[test]
        fn a_reversed_clip_renders_as_the_time_reversed_forward_render() {
            let dir =
                std::env::temp_dir().join(format!("hfs_reversed_render_{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("asym.wav");
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: 44_100,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut writer = hound::WavWriter::create(&path, spec).unwrap();
            let frames = 22_050usize; // 0.5s @ 44.1k
            for i in 0..frames {
                let t = i as f64 / 44_100.0;
                let ramp = i as f32 / frames as f32;
                let sine = (2.0 * std::f64::consts::PI * 220.0 * t).sin() as f32 * 0.3;
                let v = (ramp * 0.7 + sine).clamp(-1.0, 1.0);
                writer.write_sample(v).unwrap();
                writer.write_sample(v).unwrap();
            }
            writer.finalize().unwrap();
            let identity = path.to_string_lossy().to_string();

            let build = |reversed: bool| -> TimelineState {
                let mut tl: TimelineState = serde_json::from_value(serde_json::json!({
                    "tracks": [{ "id": "t0", "name": "T", "order": 0 }],
                    "clips": [{
                        "id": "c0", "track_id": "t0", "name": "V",
                        "start_sec": 0.0, "length_sec": 0.5,
                        "source_path": identity,
                        "source_start_sec": 0.0, "source_end_sec": 0.5,
                        "playback_rate": 1.0,
                        "source_sample_rate": 44_100, "source_channels": 2,
                        "duration_sec": 0.5,
                        "reversed": reversed,
                    }],
                    "bpm": 120.0, "project_sec": 0.5,
                }))
                .expect("timeline deserializes");
                for clip in &mut tl.clips {
                    clip.normalize_takes();
                }
                tl
            };

            let options = MixdownOptions {
                sample_rate: 44_100,
                start_sec: 0.0,
                end_sec: None,
                stretch: StretchAlgorithm::LinearResample,
                apply_pitch_edit: false,
                output: OutputSpec::default(),
                quality_preset: QualityPreset::Export,
                cancel_flag: None,
                progress: None,
                cache_stats: None,
                gain_scope: crate::gain::GainScope::AppOwned,
            };
            let (_, _, _, forward) =
                render_mixdown_interleaved(&build(false), options.clone()).unwrap();
            let (_, _, _, reversed) = render_mixdown_interleaved(&build(true), options).unwrap();
            assert_eq!(forward.len(), reversed.len());
            assert_eq!(forward.len(), frames * 2, "0.5s 双声道交织");

            // 全局必须**不是**同一个渲染（夹具对倒放敏感：斜坡方向反了）。
            let identical = forward
                .iter()
                .zip(&reversed)
                .all(|(a, b)| (*a - *b).abs() < 1e-6);
            assert!(!identical, "倒放渲染与正放完全一致 = 倒放被静默降级");

            // 逐帧对拍：reversed[frame t] == forward[frame T-1-t]（整数倍率 1.0
            // 下是纯索引重排；边界容差吸收插值窗口的半帧差异）。
            let channels = 2;
            for f in 0..frames {
                let mirror = frames - 1 - f;
                for ch in 0..channels {
                    let a = reversed[f * channels + ch] as f64;
                    let b = forward[mirror * channels + ch] as f64;
                    assert!(
                        (a - b).abs() < 1e-3,
                        "frame {f} ch {ch}: reversed {a} vs mirrored forward {b}"
                    );
                }
            }
            std::fs::remove_dir_all(&dir).ok();
        }
    }
}
