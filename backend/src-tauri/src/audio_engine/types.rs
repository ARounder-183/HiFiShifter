//! 设备层（cpal 流 / 快照）内部使用的数据类型。
//!
//! 【与内核的边界】命令词汇表（`EngineCommand` / `StretchKey` / `AudioKey`）已搬到
//! `hifishifter-kernel`：内核 worker 要往这边投递命令，而内核不认识 Tauri，所以
//! 那些类型必须是**纯数据**。这里只再导出，`crate::audio_engine::types::EngineCommand`
//! 与模块内 `super::types::EngineCommand` 的路径都保持不变。
//!
//! 留在本文件的都是**设备层专有**的：`StretchJob`（带着 emit 用的 AppHandle）、
//! `EngineClip` / `EngineSnapshot` / `ResampledStereo` / `TrackMeterValue`。

pub(crate) use hifishifter_kernel::engine_command::{AudioKey, EngineCommand, StretchKey};

use std::sync::Arc;

use hifishifter_kernel::renderer::common_params::AudioDynCurves;

use crate::time_stretch::StretchAlgorithm;

/// 试听帧能覆盖的 clip 上限。超过时 RT 侧退化为“直接使用快照增益”，
/// 绝不在音频线程扩容（见 LiveGainRampState）。
pub(crate) const MAX_LIVE_GAIN_CLIPS: usize = 8192;

#[derive(Debug, Clone)]
pub(crate) struct StretchJob {
    pub(crate) key: StretchKey,
    pub(crate) algorithm: StretchAlgorithm,
    pub(crate) source_start_sec: f64,
    pub(crate) source_end_sec: f64,
    pub(crate) playback_rate: f64,
    /// clip 名称，用于向前端推送拉伸进度信息
    pub(crate) clip_name: String,
    /// Tauri app handle，用于 emit 事件
    pub(crate) app_handle: Option<Arc<tauri::AppHandle>>,
}

#[derive(Debug, Clone)]
pub struct AudioEngineStateSnapshot {
    pub is_playing: bool,
    /// "传输层原地等待渲染"：is_playing=true 但位置冻结（等待后台渲染完成
    /// 后自动开始/继续播放）。前端轮询据此跳过时延外推、冻结播放光标。
    pub waiting_for_render: bool,
    pub target: Option<String>,
    pub base_sec: f64,
    pub position_sec: f64,
    /// 最近一次起播点（worker 按命令序解析，停止 / 暂停后保留）。
    pub play_start_sec: f64,
    pub duration_sec: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TrackMeterValue {
    pub(crate) peak_linear: f32,
    pub(crate) max_peak_linear: f32,
    pub(crate) clipped: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct ResampledStereo {
    pub(crate) sample_rate: u32,
    pub(crate) frames: usize,
    // interleaved stereo f32 in [-1, 1]
    pub(crate) pcm: Arc<Vec<f32>>,
}

impl ResampledStereo {
    /// Approximate heap footprint of the interleaved PCM buffer.
    pub(crate) fn pcm_bytes(&self) -> u64 {
        self.pcm.len() as u64 * std::mem::size_of::<f32>() as u64
    }
}

#[derive(Debug, Clone)]
pub(crate) struct EngineClip {
    pub(crate) clip_id: String,
    pub(crate) track_id: String,

    pub(crate) start_frame: u64,
    pub(crate) length_frames: u64,

    // Source PCM is always stereo and resampled to engine rate.
    pub(crate) src: ResampledStereo,

    // Source loop bounds in frames (end is exclusive).
    // For timeline clips we repeat within [src_start_frame, src_end_frame).
    // For file playback we do not repeat and treat src_end_frame as a hard end.
    pub(crate) src_start_frame: u64,
    pub(crate) src_end_frame: u64,
    pub(crate) reversed: bool,
    pub(crate) playback_rate: f64,

    /// Take 级声道模式（0..=4，对齐 REAPER CHANMODE）。
    /// 仅作用于**源 PCM 采样路径**（`sample_clip_pcm` 的 `src` 分支）：
    /// 合成 clip 的 `rendered_pcm` 已在渲染期条件化，不得二次施加。
    pub(crate) channel_mode: crate::channel_mode::TakeChannelMode,

    // Local (timeline) frame offset applied before sampling the source.
    // Negative values mean leading silence (i.e. slip-edit past the source start).
    pub(crate) local_src_offset_frames: i64,

    pub(crate) repeat: bool,

    /// Loop（循环源）模式：对**整个 src 缓冲**（完整媒体文件）做模运算回绕。
    ///
    /// `Some(anchor)` 时，消费帧数 `src_frame` 的采样位置为
    /// `floor_mod(anchor ± src_frame, src.frames)`（正放 +、倒放 −）。
    /// 锚点是 Clip 进入媒体的起点：正放 = `source_start_sec`，
    /// 倒放 = `source_end_sec`（与既有非 Loop 倒放"从末端向下播放"的约定一致，
    /// 使启用 Loop 的瞬间可见内容保持连续）。此时
    /// `src_start_frame / src_end_frame` 不参与回绕数学。
    ///
    /// `None` 保持旧语义：越界静音（`repeat` 仅作为兼容开关保留）。
    pub(crate) loop_anchor_frame: Option<i64>,

    pub(crate) fade_in_frames: u64,
    pub(crate) fade_out_frames: u64,
    /// 形状化淡化的增益查表（含两端点，FADE_LUT_SIZE+1 项）。
    /// None 时退化为旧线性渐变（长度为 0 的淡化不会进入混音分支）。
    pub(crate) fade_in_lut: Option<Arc<Vec<f32>>>,
    pub(crate) fade_out_lut: Option<Arc<Vec<f32>>>,
    /// 已按 GainScope 预乘的增益：AppOwned = item × take × 轨道链；
    /// HostOwned = 1.0。热路径只乘淡化，不再解析增益层。
    pub(crate) gain: f32,

    /// 预渲染后的 stereo interleaved PCM（优先级最高）。
    /// 当有 pitch edit 时，由后台线程预渲染并填充。
    /// 长度 = clip_length_frames * 2（stereo），采样从 local frame 0 开始。
    pub(crate) rendered_pcm: Option<Arc<Vec<f32>>>,

    /// 可选的独立气声 stem；存在时在 audio callback 中按当前曲线实时混音。
    pub(crate) breath_noise_pcm: Option<Arc<Vec<f32>>>,
    pub(crate) breath_curve: Option<Arc<Vec<f32>>>,
    pub(crate) breath_curve_frame_period_ms: f64,

    /// 可选的 volume 曲线；存在时在 audio callback / mixdown 中逐帧乘到最终输出上。
    pub(crate) volume_curve: Option<Arc<Vec<f32>>>,
    pub(crate) volume_curve_frame_period_ms: f64,

    /// 可选的 pan 曲线；存在时在 audio callback / mixdown 中逐帧应用到左右声道。
    pub(crate) pan_curve: Option<Arc<Vec<f32>>>,
    pub(crate) pan_curve_frame_period_ms: f64,

    /// 可选的动态（DYN）目标电平曲线；与 `dyn_orig_curve` 一起在 audio callback /
    /// mixdown 中求出逐帧增益 `目标/原声`（见 `common_params::compute_dyn_gain`）。
    ///
    /// **进入引擎前哨兵已被解析成真实目标电平**
    /// （`common_params::resolve_dyn_sentinels_for_audio`）：引擎逐 PCM 样本在
    /// 相邻帧之间插值，含负哨兵的曲线会在"哨兵 ↔ 已画"交界扫过 0（0 = 画静音），
    /// 产生一帧宽的掉音跌落。解析后本曲线不再含负值，未画帧的增益仍恒为 1。
    pub(crate) dyn_curve: Option<Arc<Vec<f32>>>,
    /// 原声电平基线（轨道级派生数据）。缺失（None 或空）时动态增益恒为 1.0。
    pub(crate) dyn_orig_curve: Option<Arc<Vec<f32>>>,
    pub(crate) dyn_curve_frame_period_ms: f64,

    /// 该 clip 是否需要 pitch 合成。
    /// - true：需要合成；若 rendered_pcm 为 None，则静音等待渲染完成。
    /// - false：无需合成；直接回退到源 PCM 播放。
    pub(crate) needs_synthesis: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct EngineSnapshot {
    pub(crate) sample_rate: u32,
    pub(crate) duration_frames: u64,
    pub(crate) track_ids: Arc<Vec<String>>,
    pub(crate) clips: Arc<Vec<EngineClip>>,
    /// 仅用于编辑参考的 MIDI 试听；独立 App 的播放混音会叠加它，导出/混音不会。
    pub(crate) midi_preview: Arc<hifishifter_kernel::midi_preview::MidiPreviewSchedule>,
}

impl EngineSnapshot {
    pub(crate) fn empty(sample_rate: u32) -> Self {
        Self {
            sample_rate,
            duration_frames: 0,
            track_ids: Arc::new(vec![]),
            clips: Arc::new(vec![]),
            midi_preview: Arc::new(
                hifishifter_kernel::midi_preview::MidiPreviewSchedule::default(),
            ),
        }
    }
}

/// 一次拖动期间的瞬时增益帧。
///
/// 【为什么按 clip 索引存绝对增益】音频回调只做一次数组索引；不需要在 RT 线程
/// 解析层、查字符串或算 ratio。snapshot 用来做 Arc::ptr_eq：快照换代后旧帧
/// 自动失效，不会把旧手势的增益套到新快照上。
pub(crate) struct LiveGainFrame {
    pub(crate) snapshot: Arc<EngineSnapshot>,
    /// 长度 = snapshot.clips.len()；NaN = 不覆盖，使用 clip.gain。
    pub(crate) gains: Arc<Vec<f32>>,
    /// 已解析的 DYN 目标/基线（item/take 改变会改变 dyn_orig）。
    pub(crate) dyn_curves: Arc<Vec<Option<Arc<AudioDynCurves>>>>,
    /// 淡化覆盖；None = 使用 clip 自带 fade。
    pub(crate) fades: Arc<Vec<Option<LiveFade>>>,
    /// 音量自动化覆盖；None = 使用 clip.volume_curve。
    pub(crate) volume_curves: Arc<Vec<Option<Arc<LiveCurve>>>>,
}

impl LiveGainFrame {
    pub(crate) fn empty(snapshot: Arc<EngineSnapshot>) -> Self {
        Self {
            snapshot,
            gains: Arc::new(Vec::new()),
            dyn_curves: Arc::new(Vec::new()),
            fades: Arc::new(Vec::new()),
            volume_curves: Arc::new(Vec::new()),
        }
    }
}

#[derive(Clone)]
pub(crate) struct LiveFade {
    pub(crate) fade_in_frames: u64,
    pub(crate) fade_in_lut: Option<Arc<Vec<f32>>>,
    pub(crate) fade_out_frames: u64,
    pub(crate) fade_out_lut: Option<Arc<Vec<f32>>>,
}

#[derive(Clone)]
pub(crate) struct LiveCurve {
    pub(crate) curve: Arc<Vec<f32>>,
    pub(crate) frame_period_ms: f64,
}

/// RT 侧 5ms 线性斜坡状态。
///
/// 【为什么预分配】音频线程不得分配。current/step/remaining 在流创建时一次性
/// 建到 MAX_LIVE_GAIN_CLIPS；工程 clip 数超过容量时 enabled=false，直接使用
/// 目标值（宁可没有斜坡，也不在 RT 线程扩容）。
pub(crate) struct LiveGainRampState {
    pub(crate) current: Vec<f32>,
    pub(crate) step: Vec<f32>,
    pub(crate) remaining: Vec<u16>,
    pub(crate) snapshot_ptr: usize,
    pub(crate) enabled: bool,
}

impl Default for LiveGainRampState {
    fn default() -> Self {
        Self {
            current: vec![0.0; MAX_LIVE_GAIN_CLIPS],
            step: vec![0.0; MAX_LIVE_GAIN_CLIPS],
            remaining: vec![0; MAX_LIVE_GAIN_CLIPS],
            snapshot_ptr: 0,
            enabled: true,
        }
    }
}
