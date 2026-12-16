use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use arc_swap::ArcSwap;

use super::metronome::MetronomeRt;
use super::metronome::MetronomeVoices;
use super::types::EngineClip;
use super::types::EngineSnapshot;
use super::types::LiveCurve;
use super::types::LiveGainFrame;
use super::types::LiveGainRampState;
use super::util::clamp11;

/// 快照切换时新旧渲染的交叉淡化时长（毫秒）。
///
/// 【为什么按时间而不是固定帧数】固定 256 帧在 44.1k 只有 5.8ms，在 48k 更短。
/// 新旧渲染之间可能存在直流 / 相位 / 增益差（编辑后重渲染必然如此），太短的
/// 淡化遮不住，残留台阶就是咔哒。20ms 足以把这类差异摊平，又短到听不出
/// "两段叠在一起"。
const SNAPSHOT_XFADE_MS: f32 = 20.0;

/// 冻结（等待渲染）时的淡出、以及恢复出声时的淡入时长（毫秒）。
///
/// 未就绪时若硬切到数字静音，就是一次教科书式的爆音 —— 而这恰恰是"每 6s
/// 一次杂音"里最响的那一类。用一小段淡出把**已经播出的内容**收尾，恢复时
/// 再用同样长度淡入。
const WAIT_RAMP_MS: f32 = 5.0;

/// 拖动静态增益时的线性斜坡时长（毫秒）。
///
/// 与 WAIT_RAMP_MS 同量级：足够消除阶跃，又短到听不出“滞后”。跨音频块精确
/// 保持总时长（见 LiveGainRampState::gain_at）。
const LIVE_GAIN_RAMP_MS: f32 = 5.0;

/// 毫秒 → 帧数（至少 1 帧，避免斜坡长度为 0 时退化成硬切）。
#[inline]
fn ms_to_frames(ms: f32, sample_rate: u32) -> usize {
    ((ms / 1000.0) * sample_rate.max(1) as f32).round().max(1.0) as usize
}

/// Unsigned 16-bit silence level (0x8000), keeping the waveform centered.
// u16 输出格式的静音样本（f32 0.0 → i16/u16 中点）。pub 供 engine.rs 的
// panic 恢复路径复用，保证与正常静音同值（32767 会产生 1 LSB 阶跃）。
pub(crate) const U16_SILENCE: u16 = 32768;

/// Map a [-1, 1] sample to unsigned 16-bit with 0x8000 as the zero point.
#[inline]
fn f32_to_u16(v: f32) -> u16 {
    ((v * 32768.0) + 32768.0).round().clamp(0.0, 65535.0) as u16
}

#[derive(Default)]
pub(crate) struct SnapshotTransitionState {
    current_snapshot: Option<Arc<EngineSnapshot>>,
    fade_from_snapshot: Option<Arc<EngineSnapshot>>,
    fade_remaining_frames: usize,
    /// 本次交叉淡化的**总**帧数（按采样率换算），`fade_remaining_frames` 的初值。
    fade_total_frames: usize,
    /// 冻结前最后一个"就绪"块的尾部样本（立体声交错）。
    ///
    /// 【为什么要留这一小段】冻结时不能硬切到静音。把刚播出的尾部按斜坡收到 0
    /// 一次，是标准的"停止去咔哒"手法；它**不是**播放陈旧内容 —— 位置不推进、
    /// 也绝不使用编辑前的旧快照。见 `mix_into_scratch_stereo` 的冻结分支。
    hold_tail: Vec<f32>,
    /// `hold_tail` 是否有效（false 时冻结直接输出静音）。
    hold_valid: bool,
    /// 恢复淡入已完成的帧数。
    resume_done_frames: usize,
    /// 恢复淡入的总帧数（0 表示当前不在恢复中）。
    resume_total_frames: usize,
}

/// RT-local per-track meter scratch. Lives entirely inside the audio
/// callback thread: `track_peaks` holds the running max amplitude per
/// track slot (index = `snap.track_ids` position) for the current block.
#[derive(Default)]
pub(crate) struct TrackMeterScratch {
    track_peaks: Vec<f32>,
}

impl TrackMeterScratch {
    fn reset(&mut self, track_count: usize) {
        if self.track_peaks.len() < track_count {
            // Grows only when the project gains tracks; rare and bounded.
            self.track_peaks.resize(track_count, 0.0);
        }
        for p in self.track_peaks.iter_mut() {
            *p = 0.0;
        }
    }
}

/// RT 侧登记、meter 线程输出的故障码。
///
/// 【为什么要有它】cpal 的流错误回调与 `catch_unwind` 的 panic 分支都在**音频
/// 线程**上执行。若在那里直接 `log::error!`，就会取全局日志限流锁、再取 stderr
/// 锁并写管道 —— 而这条路恰好在音频已经出问题时才会走，tee 线程一旦阻塞、
/// 管道写满，音频线程就被拖住，把一次故障放大成一次卡死。因此回调里**只写一个
/// 原子量**，字符串与 I/O 全部留给 meter 线程（它本就是为此存在的，见本模块
/// 顶部对 `TrackMeterBus` 的说明）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RtFault {
    /// f32 流的音频回调 panic。
    PanicF32,
    /// i16 流的音频回调 panic。
    PanicI16,
    /// u16 流的音频回调 panic。
    PanicU16,
    /// cpal 上报的流错误。
    StreamError,
}

impl RtFault {
    fn code(self) -> u64 {
        match self {
            Self::PanicF32 => 1,
            Self::PanicI16 => 2,
            Self::PanicU16 => 3,
            Self::StreamError => 4,
        }
    }

    fn from_code(raw: u64) -> Option<Self> {
        match raw {
            1 => Some(Self::PanicF32),
            2 => Some(Self::PanicI16),
            3 => Some(Self::PanicU16),
            4 => Some(Self::StreamError),
            _ => None,
        }
    }

    /// meter 线程上的日志文本。
    pub(crate) fn log_message(self) -> &'static str {
        match self {
            Self::PanicF32 => "AudioEngine: panic in audio callback (f32); silencing output",
            Self::PanicI16 => "AudioEngine: panic in audio callback (i16); silencing output",
            Self::PanicU16 => "AudioEngine: panic in audio callback (u16); silencing output",
            Self::StreamError => "AudioEngine: stream error reported by the audio backend",
        }
    }
}

/// Lock-free handoff of per-track block peaks from the audio callback to
/// the meter thread. The RT side only writes fixed atomic slots (no locks,
/// no allocation); the meter thread polls `generation` and publishes the
/// values into the shared `meter_state` map, keeping stderr logging and
/// map rebuilds off the RT thread.
pub(crate) struct TrackMeterBus {
    /// f32 bits of each track slot's latest block peak.
    slots: Vec<AtomicU32>,
    generation: AtomicU64,
    /// Position of the block that entered "transport waiting for render"
    /// （原地等待后台渲染：位置冻结、静音输出，0 = none）。
    /// Drained + logged by the meter thread.
    transport_wait_pos: AtomicU64,
    /// Position of the last block that rendered silence while a clip was
    /// still pending synthesis. Debug aid, drained by the meter thread.
    pending_pos: AtomicU64,
    /// RT 侧登记的故障码（0 = 无）；见 [`RtFault`]。Drained + logged by the
    /// meter thread.
    rt_fault: AtomicU64,
}

impl TrackMeterBus {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            slots: (0..capacity).map(|_| AtomicU32::new(0)).collect(),
            generation: AtomicU64::new(0),
            transport_wait_pos: AtomicU64::new(0),
            pending_pos: AtomicU64::new(0),
            rt_fault: AtomicU64::new(0),
        }
    }

    /// RT 侧：登记一次故障。**不分配、不加锁、不写 I/O** —— 只有一次原子写。
    pub(crate) fn record_rt_fault(&self, fault: RtFault) {
        self.rt_fault.store(fault.code(), Ordering::Relaxed);
    }

    /// meter 线程：取走故障码（取走即清零，同一次故障只记一条日志）。
    pub(crate) fn take_rt_fault(&self) -> Option<RtFault> {
        RtFault::from_code(self.rt_fault.swap(0, Ordering::Relaxed))
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    pub(crate) fn slot_peak(&self, slot: usize) -> f32 {
        f32::from_bits(
            self.slots
                .get(slot)
                .map(|s| s.load(Ordering::Relaxed))
                .unwrap_or(0),
        )
    }

    /// Drain the recorded transport-wait position (0 if none recorded).
    pub(crate) fn take_transport_wait_pos(&self) -> u64 {
        self.transport_wait_pos.swap(0, Ordering::Relaxed)
    }

    /// Drain the recorded pending-clip position (0 if none recorded).
    pub(crate) fn take_pending_pos(&self) -> u64 {
        self.pending_pos.swap(0, Ordering::Relaxed)
    }

    /// RT side: publish one block of per-track peaks (0.0 for silent slots).
    fn publish_block(&self, peaks: &[f32], track_count: usize) {
        for (slot, peak) in peaks.iter().take(track_count).enumerate() {
            if let Some(s) = self.slots.get(slot) {
                s.store(peak.to_bits(), Ordering::Relaxed);
            }
        }
        for slot in peaks.len()..track_count {
            if let Some(s) = self.slots.get(slot) {
                s.store(0.0f32.to_bits(), Ordering::Relaxed);
            }
        }
        self.generation.fetch_add(1, Ordering::Relaxed);
    }
}

/// 在绝对帧处采样一条自动化曲线。
///
/// **越界语义 = hold-last**（保持末值）。这是渲染侧
/// `renderer::chain::sample_curve_at_abs_sec` 的对照实现：两者处理同一条
/// `breath_gain` 曲线（预览走本函数、导出走 chain 的那个），越界语义必须一致，
/// 否则会出现"预览保持末值、导出弹回默认增益"的分裂听感。
/// 由 `renderer::chain` 的一致性测试跨模块调用，故为 `pub(crate)`。
pub(crate) fn sample_automation_curve(
    curve: Option<&[f32]>,
    abs_frame: u64,
    sample_rate: u32,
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
    let abs_sec = abs_frame as f64 / sample_rate.max(1) as f64;
    let idx_f = (abs_sec * 1000.0) / fp;
    if !idx_f.is_finite() {
        return default_value;
    }
    let i0 = (idx_f.floor().max(0.0) as usize).min(curve.len().saturating_sub(1));
    let i1 = (i0 + 1).min(curve.len().saturating_sub(1));
    let frac = (idx_f - i0 as f64).clamp(0.0, 1.0) as f32;
    let a = curve.get(i0).copied().unwrap_or(default_value);
    let b = curve.get(i1).copied().unwrap_or(a);
    a + (b - a) * frac
}

/// 线性平衡式声像：center 保持两声道均为 1.0，硬左/硬右时关闭对侧声道。
#[inline]
fn pan_gains(pan: f32) -> (f32, f32) {
    let pan = pan.clamp(-1.0, 1.0);
    if pan <= 0.0 {
        (1.0, 1.0 + pan)
    } else {
        (1.0 - pan, 1.0)
    }
}

/// 采样动态（DYN）曲线在绝对帧处的增益。
///
/// 语义：`增益 = 目标电平 / max(原声电平, 静音下限)`（两者同处倍率域），
/// 并带三类保护 ——
/// - **曲线不存在** → 1.0（该轨道组根本没在用动态）；
/// - **原声基线不存在**（分析未就绪）→ 1.0，绝不凭空造增益；
/// - 原声低于静音下限 → 分母钳到下限，增益**有界**（不放大无内容帧）；衰减/
///   静音照常生效（见 `compute_dyn_gain`）；
/// - 目标为 `DYN_FOLLOW_ORIG` 哨兵 → 1.0（**防御性兜底**：正常路径下曲线已在
///   装配期解析（见 `resolve_dyn_sentinels_for_audio`），引擎不该再看到哨兵）。
///
/// 采样规则与 volume/pan 完全一致（`sample_automation_curve`，越界钳制到末值），
/// 保证三者在同一时间轴上对齐。
#[inline]
fn dyn_gain_at(
    clip: &EngineClip,
    abs_frame: u64,
    live: Option<&hifishifter_kernel::renderer::common_params::AudioDynCurves>,
) -> f32 {
    let (target_curve, orig_curve) = match live {
        Some(curves) if !curves.target.is_empty() => (
            Some(curves.target.as_slice()),
            Some(curves.baseline.as_slice()),
        ),
        Some(_) => return 1.0,
        None => (
            clip.dyn_curve.as_deref().map(|v| v.as_slice()),
            clip.dyn_orig_curve.as_deref().map(|v| v.as_slice()),
        ),
    };
    if target_curve.is_none_or(|c| c.is_empty()) {
        return 1.0;
    }
    // 用 DYN 专用采样器：越界回落到"沿用原声"哨兵，而不是持有末值 ——
    // 否则用户画的最后一个目标电平会被 hold 到曲线尽头，对后续所有音频
    // 逐帧强加同一个目标电平（末点污染）。
    let target = crate::renderer::common_params::sample_dyn_curve_at_frame(
        target_curve,
        abs_frame,
        clip.src.sample_rate,
        clip.dyn_curve_frame_period_ms,
    );
    // 哨兵：沿用原声，不做任何改变（无需再采样原声曲线）。
    if target < 0.0 {
        return 1.0;
    }
    // 基线缺失（或空曲线）时不得推导增益：采样器的兜底默认值只是占位，
    // 拿它去算 目标 / 兜底 会产生一个凭空的增益（曾表现为 max gain）。
    let Some(orig_curve) = orig_curve.filter(|c| !c.is_empty()) else {
        return 1.0;
    };
    let orig = sample_automation_curve(
        Some(orig_curve),
        abs_frame,
        clip.src.sample_rate,
        clip.dyn_curve_frame_period_ms,
        // 0.0 = "该帧无基线数据"（与 DYN_FOLLOW_ORIG 同名不同域：这是分母侧）。
        // 不能用 DYN_SILENCE_FLOOR：那会让"无数据帧"被当成无内容帧，于是任何
        // 超过 −60 dBFS 的目标都被读成放大请求而被拒绝 —— 曲线在基线缺口处
        // 会静默失效。
        0.0,
    );
    crate::renderer::common_params::compute_dyn_gain(target, orig)
}

/// 对一帧 PCM 应用共通音量/声像/动态自动化。
#[cfg(test)]
#[inline]
fn apply_mix_automation(clip: &EngineClip, abs_frame: u64, l: f32, r: f32) -> (f32, f32) {
    apply_mix_automation_with_live(clip, abs_frame, l, r, None, None)
}

#[inline]
fn apply_mix_automation_with_live(
    clip: &EngineClip,
    abs_frame: u64,
    l: f32,
    r: f32,
    live_dyn: Option<&hifishifter_kernel::renderer::common_params::AudioDynCurves>,
    live_volume: Option<&LiveCurve>,
) -> (f32, f32) {
    let vol = match live_volume {
        Some(curve) => sample_automation_curve(
            Some(curve.curve.as_slice()),
            abs_frame,
            clip.src.sample_rate,
            curve.frame_period_ms,
            1.0,
        ),
        None => sample_automation_curve(
            clip.volume_curve.as_deref().map(|v| v.as_slice()),
            abs_frame,
            clip.src.sample_rate,
            clip.volume_curve_frame_period_ms,
            1.0,
        ),
    };
    let pan = sample_automation_curve(
        clip.pan_curve.as_deref().map(|v| v.as_slice()),
        abs_frame,
        clip.src.sample_rate,
        clip.pan_curve_frame_period_ms,
        0.0,
    );
    let dyn_gain = dyn_gain_at(clip, abs_frame, live_dyn);
    let (left_gain, right_gain) = pan_gains(pan);
    let gain = vol * dyn_gain;
    (l * gain * left_gain, r * gain * right_gain)
}

/// Take 声道模式的实时采样映射（与离线 `condition_take_channels` 语义一致）。
/// 仅用于**源 PCM** 读取路径；Swap/MonoLeft/MonoRight 是纯平面选择，
/// MonoMix 为每样本一次加法 —— 均为零分配。
fn apply_take_channel_mode(
    left: f32,
    right: f32,
    mode: crate::channel_mode::TakeChannelMode,
) -> (f32, f32) {
    match mode {
        crate::channel_mode::TakeChannelMode::Normal => (left, right),
        crate::channel_mode::TakeChannelMode::Swap => (right, left),
        crate::channel_mode::TakeChannelMode::MonoMix => {
            let v = (left + right) * 0.5;
            (v, v)
        }
        crate::channel_mode::TakeChannelMode::MonoLeft => (left, left),
        crate::channel_mode::TakeChannelMode::MonoRight => (right, right),
    }
}

/// 采样 clip 在 local 帧处的原始 PCM（不含 gain/fade，但含 volume/pan 自动化）。
/// 返回 None 表示该帧应静音（越界、leading silence 等）。
#[cfg(test)]
#[inline]
fn sample_clip_pcm(clip: &EngineClip, local: u64, local_adj: f64) -> Option<(f32, f32)> {
    sample_clip_pcm_with_live(clip, local, local_adj, None, None)
}

#[inline]
fn sample_clip_pcm_with_live(
    clip: &EngineClip,
    local: u64,
    local_adj: f64,
    live_dyn: Option<&hifishifter_kernel::renderer::common_params::AudioDynCurves>,
    live_volume: Option<&LiveCurve>,
) -> Option<(f32, f32)> {
    let abs_frame = clip.start_frame.saturating_add(local);
    let raw = if let Some(ref rendered) = clip.rendered_pcm {
        let idx = (local as usize) * 2;
        if idx + 1 >= rendered.len() {
            // rendered_pcm 存在但越界时返回静音
            None
        } else {
            let mut left = rendered[idx];
            let mut right = rendered[idx + 1];
            if let Some(ref breath_noise) = clip.breath_noise_pcm {
                if idx + 1 < breath_noise.len() {
                    let gain = sample_automation_curve(
                        clip.breath_curve.as_deref().map(|v| v.as_slice()),
                        abs_frame,
                        clip.src.sample_rate,
                        clip.breath_curve_frame_period_ms,
                        1.0,
                    );
                    left += breath_noise[idx] * gain;
                    right += breath_noise[idx + 1] * gain;
                }
            }
            Some((left, right))
        }
    } else {
        // 若该 clip 需要合成（pitch edit）但尚未渲染完成，按调用约定渲染分支
        // 已经返回；此处仅处理“无需合成，直接采样源 PCM”的路径。
        let src_frame_f = local_adj * clip.playback_rate;
        let src_frame = src_frame_f.round();

        // ── Loop（循环源）：对整个媒体缓冲做模运算回绕 ─────────────────────
        // 语义：src(t) = floor_mod(anchor ± t·rate, D)。正放从 source_start
        // 向上、倒放从 source_end 向下；越过文件边界后环绕到另一侧继续 ——
        // 即"循环原始音频文件"（对齐 REAPER 的 Loop source 行为）。
        if let Some(anchor) = clip.loop_anchor_frame {
            let total = clip.src.frames.max(1) as i64;
            let idx_i = if clip.reversed {
                anchor - src_frame as i64
            } else {
                anchor + src_frame as i64
            };
            let idx = idx_i.rem_euclid(total) as usize;
            let base = idx * 2;
            if base + 1 < clip.src.pcm.len() {
                Some(apply_take_channel_mode(
                    clip.src.pcm[base],
                    clip.src.pcm[base + 1],
                    clip.channel_mode,
                ))
            } else {
                None
            }
        } else {
            let src_frame_u = if src_frame >= 0.0 {
                src_frame as u64
            } else {
                0
            };
            let range = clip.src_end_frame.saturating_sub(clip.src_start_frame);
            if range == 0 {
                return None;
            }
            let src_abs = if clip.reversed {
                if src_frame_u >= range {
                    clip.src_end_frame
                } else {
                    clip.src_end_frame
                        .saturating_sub(1)
                        .saturating_sub(src_frame_u)
                }
            } else {
                src_frame_u.saturating_add(clip.src_start_frame)
            };
            if src_abs >= clip.src_end_frame {
                if clip.repeat {
                    let src_off = src_frame_u % range;
                    let looped = if clip.reversed {
                        clip.src_end_frame.saturating_sub(1).saturating_sub(src_off)
                    } else {
                        clip.src_start_frame + src_off
                    };
                    let idx = (looped as usize) * 2;
                    if idx + 1 < clip.src.pcm.len() {
                        Some(apply_take_channel_mode(
                            clip.src.pcm[idx],
                            clip.src.pcm[idx + 1],
                            clip.channel_mode,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                let idx = (src_abs as usize) * 2;
                if idx + 1 < clip.src.pcm.len() {
                    Some(apply_take_channel_mode(
                        clip.src.pcm[idx],
                        clip.src.pcm[idx + 1],
                        clip.channel_mode,
                    ))
                } else {
                    None
                }
            }
        }
    };

    raw.map(|(left, right)| {
        apply_mix_automation_with_live(clip, abs_frame, left, right, live_dyn, live_volume)
    })
}

/// RT 侧一次试听帧播放所需的借用。
pub(crate) struct LiveGainPlayback<'a> {
    pub(crate) frame: &'a LiveGainFrame,
    pub(crate) ramp: &'a mut LiveGainRampState,
}

impl LiveGainRampState {
    /// 快照换代：把 current 重置成新快照的权威增益。只在 worker 发布新快照后
    /// 的第一块发生，且不做任何分配。
    fn prepare(&mut self, snap: &EngineSnapshot) {
        let ptr = snap as *const EngineSnapshot as usize;
        if ptr == self.snapshot_ptr {
            return;
        }
        self.snapshot_ptr = ptr;
        if snap.clips.len() > self.current.len() {
            self.enabled = false;
            return;
        }
        self.enabled = true;
        for (index, clip) in snap.clips.iter().enumerate() {
            self.current[index] = clip.gain;
            self.step[index] = 0.0;
            self.remaining[index] = 0;
        }
        for index in snap.clips.len()..self.current.len() {
            self.remaining[index] = 0;
        }
    }

    /// 推进一帧并返回本帧实际使用的增益。
    ///
    /// 【中途换目标的语义】斜坡进行中（remaining > 0）来的新目标**不打断**当前段：
    /// 先走完手头这段 5ms（落到旧目标），下一帧再从那里对新目标起一段。于是目标
    /// 变化的生效延迟最多一段 5ms —— 拖动试听下不可闻；remaining 跨块保留，总时长
    /// 不会因为分块而被拉长。
    #[inline]
    fn gain_at(&mut self, index: usize, target: f32, sample_rate: u32) -> f32 {
        if !self.enabled || index >= self.current.len() {
            return target;
        }
        if self.remaining[index] == 0 {
            let current = self.current[index];
            if target == current {
                return target;
            }
            let frames = ms_to_frames(LIVE_GAIN_RAMP_MS, sample_rate).min(u16::MAX as usize);
            self.remaining[index] = frames.max(1) as u16;
            self.step[index] = (target - current) / frames.max(1) as f32;
        }
        self.current[index] += self.step[index];
        self.remaining[index] = self.remaining[index].saturating_sub(1);
        if self.remaining[index] == 0 {
            self.current[index] = target;
        }
        self.current[index]
    }
}

#[cfg(test)]
pub(crate) fn mix_snapshot_clips_into_scratch(
    frames: usize,
    snap: &EngineSnapshot,
    pos0: u64,
    pos1: u64,
    scratch: &mut [f32],
    meter: Option<&mut TrackMeterScratch>,
) {
    mix_snapshot_clips_into_scratch_with_live(frames, snap, pos0, pos1, scratch, meter, None);
}

fn mix_snapshot_clips_into_scratch_with_live(
    _frames: usize,
    snap: &EngineSnapshot,
    pos0: u64,
    pos1: u64,
    scratch: &mut [f32],
    meter: Option<&mut TrackMeterScratch>,
    live: Option<LiveGainPlayback<'_>>,
) {
    let (live_frame, mut live_ramp) = match live {
        Some(live) => (Some(live.frame), Some(live.ramp)),
        None => (None, None),
    };
    if let Some(ramp) = live_ramp.as_deref_mut() {
        ramp.prepare(snap);
    }
    let mut meter = meter;
    let has_meter = meter.is_some();

    for (clip_index, clip) in snap.clips.iter().enumerate() {
        let clip_start = clip.start_frame;
        let clip_end = clip.start_frame.saturating_add(clip.length_frames);
        if clip_end <= pos0 || clip_start >= pos1 {
            continue;
        }

        let overlap_start = clip_start.max(pos0);
        let overlap_end = clip_end.min(pos1);
        if overlap_end <= overlap_start {
            continue;
        }

        // Meter slot lookup happens once per clip (not per frame); it only
        // costs a few short string compares against snap.track_ids.
        let meter_slot = if has_meter {
            snap.track_ids.iter().position(|id| id == &clip.track_id)
        } else {
            None
        };
        if let (Some(m), Some(slot)) = (meter.as_deref_mut(), meter_slot) {
            if m.track_peaks.len() <= slot {
                m.track_peaks.resize(slot + 1, 0.0);
            }
        }

        let out_off = (overlap_start - pos0) as usize;
        let clip_off = overlap_start - clip_start;
        let mix_frames = (overlap_end - overlap_start) as usize;

        let live_gain_target = live_frame
            .and_then(|frame| frame.gains.get(clip_index))
            .copied()
            .filter(|gain| gain.is_finite())
            .unwrap_or(clip.gain);
        let live_dyn = live_frame
            .and_then(|frame| frame.dyn_curves.get(clip_index))
            .and_then(|curves| curves.as_deref());
        let live_volume = live_frame
            .and_then(|frame| frame.volume_curves.get(clip_index))
            .and_then(|curve| curve.as_deref());
        let live_fade = live_frame
            .and_then(|frame| frame.fades.get(clip_index))
            .and_then(|fade| fade.as_ref());

        // 淡出（端点锁定 + 内容耗尽收缩）：
        // - 端点锁定：N 帧区间的最后一帧（clip 末帧）进度恰为 1 → 增益精确
        //   0。旧公式 `1-remain/N` 让末帧进度停在 1-1/N，对“先慢后快”
        //   曲线（e<1）留下 (1/N)^e 级增益阶跃 → Click。
        // - 内容耗尽：深拉伸（播放速率 0.3~0.5）的 clip 被拉长到超出源窗口
        //   时，源内容会在淡出区之前/内部耗尽（sample_clip_pcm 返回 None）。
        //   若直接静音，会在增益还很大时硬切（与曲线形状无关）。处理：
        //   淡出区间收缩为 [E-N, L]（E=内容末端），内容末端之后按淡出增益
        //   保持末帧衰减 —— 全程无阶跃。
        let fade_in_frames = live_fade
            .map(|fade| fade.fade_in_frames)
            .unwrap_or(clip.fade_in_frames);
        let fade_out_frames = live_fade
            .map(|fade| fade.fade_out_frames)
            .unwrap_or(clip.fade_out_frames);
        let default_zone_start = clip.length_frames.saturating_sub(fade_out_frames);
        let content_end = clip_content_end_frame(clip);
        let fade_zone_start = match content_end {
            Some(end) if end < default_zone_start => end.saturating_sub(fade_out_frames),
            _ => default_zone_start,
        };
        // 淡化应用收口在内核 fade_curves::ClipFade（帧中心淡入、端点锁定淡出、
        // 内容耗尽收缩），与导出（mixdown.rs）逐位同源 —— "预览 ≠ 导出"那类漂移
        // 在这里结构上不可能再发生。逐帧不变的参数在循环外构造一次。
        let fade_in_lut = live_fade
            .and_then(|fade| fade.fade_in_lut.as_deref())
            .map(|lut| lut.as_slice())
            .or(clip.fade_in_lut.as_deref().map(|lut| lut.as_slice()));
        let fade_out_lut = live_fade
            .and_then(|fade| fade.fade_out_lut.as_deref())
            .map(|lut| lut.as_slice())
            .or(clip.fade_out_lut.as_deref().map(|lut| lut.as_slice()));
        let fade = crate::fade_curves::ClipFade {
            fade_in_frames,
            fade_in_lut,
            fade_zone_start,
            fade_out_frames,
            fade_out_lut,
            clip_total_frames: clip.length_frames,
        };
        let mut last_l: f32 = 0.0;
        let mut last_r: f32 = 0.0;
        let mut has_last: bool = false;

        for f in 0..mix_frames {
            let local = clip_off + f as u64;

            let local_i64 = if local > i64::MAX as u64 {
                continue;
            } else {
                local as i64
            };
            let local_adj_i64 = local_i64.saturating_add(clip.local_src_offset_frames);
            if local_adj_i64 < 0 {
                continue;
            }
            let local_adj = local_adj_i64 as f64;

            let base_gain = match live_ramp.as_deref_mut() {
                Some(ramp) => ramp.gain_at(clip_index, live_gain_target, snap.sample_rate),
                None => live_gain_target,
            };
            let g = base_gain * fade.gain_at(local);
            if g == 0.0 {
                continue;
            }

            let oi = (out_off + f) * 2;
            let Some((l, r)) =
                sample_clip_pcm_with_live(clip, local, local_adj, live_dyn, live_volume)
            else {
                // 内容耗尽：淡出激活时保持末帧内容按淡出增益继续衰减（E
                // 处及其后增益从 ~1 平滑走到 0），杜绝“增益还很大时内容
                // 硬切”的 Click。淡出未激活时维持越界静音语义。
                // 【判据必须与 fade_zone_start 同源】两者都读**生效**淡出
                // （`fade_out_frames`，含实时拖拽覆盖）。此前这里读持久
                // `clip.fade_out_frames`，实时把淡出拖到 0 时会以满增益保持
                // 末帧（恒定偏移），实时拖出淡出而持久为 0 时会在增益高位
                // 硬切（Click）。
                if fade_out_frames > 0
                    && local >= fade_zone_start
                    && local < clip.length_frames
                    && has_last
                {
                    let mixed_l = last_l * g;
                    let mixed_r = last_r * g;
                    scratch[oi] += mixed_l;
                    scratch[oi + 1] += mixed_r;
                    if let (Some(m), Some(slot)) = (meter.as_deref_mut(), meter_slot) {
                        let peak = &mut m.track_peaks[slot];
                        let l_abs = mixed_l.abs();
                        let r_abs = mixed_r.abs();
                        if l_abs > *peak {
                            *peak = l_abs;
                        }
                        if r_abs > *peak {
                            *peak = r_abs;
                        }
                    }
                }
                continue;
            };
            last_l = l;
            last_r = r;
            has_last = true;
            let mixed_l = l * g;
            let mixed_r = r * g;
            scratch[oi] += mixed_l;
            scratch[oi + 1] += mixed_r;
            if let (Some(m), Some(slot)) = (meter.as_deref_mut(), meter_slot) {
                let peak = &mut m.track_peaks[slot];
                let l_abs = mixed_l.abs();
                let r_abs = mixed_r.abs();
                if l_abs > *peak {
                    *peak = l_abs;
                }
                if r_abs > *peak {
                    *peak = r_abs;
                }
            }
        }
    }
}

/// 估算 clip 内容末端（输出帧域，第一个"无内容"帧；deep-stretch 等造成
/// 内容不足时 < clip.length_frames）。`None` = 内容不会在此 clip 内耗尽
/// （repeat / Loop 回绕 / 内容覆盖整条 clip）。
fn clip_content_end_frame(clip: &EngineClip) -> Option<u64> {
    if clip.repeat {
        return None;
    }
    if clip.loop_anchor_frame.is_some() {
        return None;
    }
    if let Some(pcm) = clip.rendered_pcm.as_ref() {
        // 合成（pitch edit）clip：渲染缓冲即内容源。
        return Some((pcm.len() / 2) as u64);
    }
    let window = clip.src_end_frame.saturating_sub(clip.src_start_frame);
    if window == 0 {
        return Some(0);
    }
    let rate = if clip.playback_rate.is_finite() && clip.playback_rate > 0.0 {
        clip.playback_rate
    } else {
        1.0
    };
    // 映射：src_frame = round((local + offset) * rate)，内容为 src 域 [0, window)。
    // 首个越界帧 ≈ window/rate - offset（±1 帧误差由主循环 hold 兜底）。
    // offset 为负（前导静音，snapshot 的既有约定）时内容末端应后移 |offset|。
    let end = ((window as f64) / rate).floor() as u64;
    let offset = clip.local_src_offset_frames;
    Some(if offset >= 0 {
        end.saturating_sub(offset as u64)
    } else {
        end.saturating_add(offset.unsigned_abs())
    })
}

fn snapshot_has_pending_clip(snap: &EngineSnapshot, pos0: u64, pos1: u64) -> bool {
    snap.clips.iter().any(|clip| {
        // 0 增益是合法静音（试听可以从 0 拉起来），不得因为“未渲染”把
        // 传输层卡进 play_start_wait。真正需要等的是会出声的 clip。
        if clip.gain == 0.0 || !clip.needs_synthesis || clip.rendered_pcm.is_some() {
            return false;
        }
        let clip_end = clip.start_frame.saturating_add(clip.length_frames);
        clip.start_frame < pos1 && clip_end > pos0
    })
}

fn render_snapshot_window(
    frames: usize,
    snap: &EngineSnapshot,
    pos0: u64,
    pos1: u64,
    scratch: &mut Vec<f32>,
    meter: Option<&mut TrackMeterScratch>,
) -> bool {
    render_snapshot_window_with_live(frames, snap, pos0, pos1, scratch, meter, None)
}

fn render_snapshot_window_with_live(
    frames: usize,
    snap: &EngineSnapshot,
    pos0: u64,
    pos1: u64,
    scratch: &mut Vec<f32>,
    meter: Option<&mut TrackMeterScratch>,
    live: Option<LiveGainPlayback<'_>>,
) -> bool {
    if scratch.len() == frames * 2 {
        scratch.fill(0.0);
    } else {
        scratch.clear();
        scratch.resize(frames * 2, 0.0);
    }

    if snapshot_has_pending_clip(snap, pos0, pos1) {
        return false;
    }

    mix_snapshot_clips_into_scratch_with_live(
        frames,
        snap,
        pos0,
        pos1,
        scratch.as_mut_slice(),
        meter,
        live,
    );
    // 试听只叠加在实时播放混音上；导出/离线路径不经过本函数（二者直接读 PCM）。
    hifishifter_kernel::midi_preview::mix_into_interleaved(
        scratch.as_mut_slice(),
        &snap.midi_preview,
        pos0,
        pos1,
        snap.sample_rate,
    );
    true
}
fn blend_snapshot_windows_in_place(
    current_and_out: &mut [f32],
    from: &[f32],
    fade_remaining_frames: usize,
    fade_total_frames: usize,
) {
    let total = fade_total_frames.max(1);
    let already_blended = total.saturating_sub(fade_remaining_frames);
    let frames = (current_and_out.len() / 2).min(from.len() / 2);

    for frame in 0..frames {
        let t = ((already_blended + frame + 1).min(total) as f32) / total as f32;
        let from_gain = 1.0 - t;
        let to_gain = t;
        let base = frame * 2;
        // 在 current_and_out 内部完成读取与复写
        current_and_out[base] = from[base] * from_gain + current_and_out[base] * to_gain;
        current_and_out[base + 1] =
            from[base + 1] * from_gain + current_and_out[base + 1] * to_gain;
    }
}

/// 记住一个就绪块的尾部 `ramp_frames` 帧，供冻结时淡出收尾。
fn record_hold_tail(scratch: &[f32], hold: &mut Vec<f32>, ramp_frames: usize) {
    let frames = scratch.len() / 2;
    let n = frames.min(ramp_frames);
    hold.clear();
    hold.extend_from_slice(&scratch[(frames - n) * 2..]);
}

/// 冻结时把上一块的尾部按线性斜坡收到 0，写进本块（本块原本已清零）。
///
/// `hold` 比块短时，斜坡只覆盖开头部分，其余保持静音 —— 那正是想要的：
/// 淡出结束后就是静音。
fn apply_hold_tail_fade_out(scratch: &mut [f32], hold: &[f32], valid: bool) {
    if !valid {
        return;
    }
    let frames = scratch.len() / 2;
    let hold_frames = hold.len() / 2;
    let n = frames.min(hold_frames);
    if n == 0 {
        return;
    }
    // 取 `hold` 的**末尾** n 帧（最接近冻结时刻的内容）。
    let src_base = (hold_frames - n) * 2;
    for f in 0..n {
        let t = (f as f32 + 0.5) / n as f32;
        let g = 1.0 - t;
        let src = src_base + f * 2;
        scratch[f * 2] = hold[src] * g;
        scratch[f * 2 + 1] = hold[src + 1] * g;
    }
}

/// 冻结恢复后，按斜坡把本块从 0 拉到 1。
///
/// `done` 是此前已完成的帧数，`total` 是斜坡总长。返回更新后的 `done`。
fn apply_resume_fade_in(scratch: &mut [f32], done: usize, total: usize) -> usize {
    if total == 0 {
        return 0;
    }
    let frames = scratch.len() / 2;
    let mut cursor = done;
    for f in 0..frames {
        let g = ((cursor + 1).min(total) as f32) / total as f32;
        scratch[f * 2] *= g;
        scratch[f * 2 + 1] *= g;
        cursor = cursor.saturating_add(1);
    }
    if cursor >= total {
        0
    } else {
        cursor
    }
}

fn advance_playback_position(
    frames: usize,
    is_playing: &AtomicBool,
    position_frames: &AtomicU64,
    duration_frames: &AtomicU64,
) {
    let pos0 = position_frames.load(Ordering::Relaxed);
    let new_pos = pos0.saturating_add(frames as u64);
    position_frames.store(new_pos, Ordering::Relaxed);

    let dur = duration_frames.load(Ordering::Relaxed);
    if dur > 0 && new_pos >= dur {
        is_playing.store(false, Ordering::Relaxed);
    }
}

/// Outcome of one callback block, consumed by the RT-side meter publish.
/// Blocks muted while waiting on a pending render carry zeroed peaks, so
/// publishing them keeps the meters at silence for the duration.
pub(crate) struct BlockRender {
    snapshot: Arc<EngineSnapshot>,
}

fn mix_into_scratch_stereo(
    frames: usize,
    snapshot: &Arc<ArcSwap<EngineSnapshot>>,
    live_gain: &Arc<ArcSwap<LiveGainFrame>>,
    live_ramp: &mut LiveGainRampState,
    is_playing: &AtomicBool,
    play_start_wait: &AtomicBool,
    position_frames: &AtomicU64,
    duration_frames: &AtomicU64,
    scratch: &mut Vec<f32>,
    scratch_fade_from: &mut Vec<f32>,
    transition: &mut SnapshotTransitionState,
    meter: &mut TrackMeterScratch,
    bus: &TrackMeterBus,
    metro: &MetronomeRt,
    metro_voices: &mut MetronomeVoices,
) -> Option<BlockRender> {
    if scratch.len() == frames * 2 {
        scratch.fill(0.0);
    } else {
        scratch.clear();
        scratch.resize(frames * 2, 0.0);
    }

    // 【诊断期间必须静音】见 hifishifter_kernel::diagnostics_busy 的模块说明。
    //
    // 零已经在上面的 fill/resize 里写过，这里只补上位置推进 —— **不停钟**：播放头
    // 照常走，用户看到的是"没有声音"而不是"卡住了"。推进必须走同一条
    // advance_playback_position，否则诊断结束后位置会跳。
    if hifishifter_kernel::diagnostics_busy::active() {
        if is_playing.load(Ordering::Relaxed) {
            advance_playback_position(frames, is_playing, position_frames, duration_frames);
        }
        return None;
    }

    if !is_playing.load(Ordering::Relaxed) {
        return None;
    }

    let snap = snapshot.load_full();
    let pos0 = position_frames.load(Ordering::Relaxed);
    let pos1 = pos0.saturating_add(frames as u64);

    let snap_ptr = Arc::as_ptr(&snap) as usize;
    let current_ptr = transition
        .current_snapshot
        .as_ref()
        .map(|current| Arc::as_ptr(current) as usize)
        .unwrap_or(0);
    if current_ptr != 0 && current_ptr != snap_ptr {
        transition.fade_from_snapshot = transition.current_snapshot.take();
        // 淡化长度按**时间**换算（见 `SNAPSHOT_XFADE_MS`），而不是固定帧数：
        // 固定 256 帧在不同设备采样率下时长不同，且在 48k 下更短。
        transition.fade_total_frames = ms_to_frames(SNAPSHOT_XFADE_MS, snap.sample_rate);
        transition.fade_remaining_frames = transition.fade_total_frames;
    }
    transition.current_snapshot = Some(snap.clone());

    meter.reset(snap.track_ids.len());
    // 试听帧只在它引用的快照仍是当前快照时生效。Arc::ptr_eq 比“按 id 查表”
    // 便宜，而且天然阻止旧手势的帧套到换代后的新快照上。
    let live_frame = live_gain.load_full();
    let live = if Arc::ptr_eq(&live_frame.snapshot, &snap) {
        Some(LiveGainPlayback {
            frame: &live_frame,
            ramp: live_ramp,
        })
    } else {
        None
    };
    let current_ready = render_snapshot_window_with_live(
        frames,
        &snap,
        pos0,
        pos1,
        scratch,
        Some(&mut *meter),
        live,
    );

    // ── 原地等待渲染（Case A + Case B 统一）──────────────────────────────
    // 引擎快照是唯一真相，本回调是其**纯函数**：
    //   - 窗口未就绪（覆盖该位置的 Clip 尚在渲染）→ 冻结：保持 is_playing、
    //     不推进位置、静音输出，并丢弃 xfade 来源，等待期间绝不播放编辑前的
    //     陈旧内容；
    //   - 窗口就绪 → 正常推进并出声。
    // 因此等待的解除无需任何主动信号：渲染线程把结果发布给引擎
    // （`RenderedClipsChanged`）→ worker 换入新快照 → 本判定在下一个音频块
    // 自动通过，播放随之开始/继续 —— 既等价于"关闭后台预渲染时先渲染完再
    // 起播"，又无需阻塞、无需用户手动重按播放。
    if !current_ready {
        play_start_wait.store(true, Ordering::Relaxed);
        transition.fade_from_snapshot = None;
        transition.fade_remaining_frames = 0;
        // 【绝不硬切到数字静音】`scratch` 此刻已是全零（未就绪窗口不会混音），
        // 直接返回就是一次满幅跳变 → 爆音。这里把**上一块已播出的尾部**按
        // 5ms 斜坡收到 0 再返回；恢复出声时由 `apply_resume_fade_in` 对称淡入。
        //
        // 【这不是"播放陈旧内容"】只重放刚播过的那几毫秒并把它收到 0，是标准的
        // "停止去咔哒"手法：位置不推进，也绝不使用编辑前的旧快照 —— 那才是本
        // 分支注释所禁止的事。
        let ramp = ms_to_frames(WAIT_RAMP_MS, snap.sample_rate);
        apply_hold_tail_fade_out(scratch, &transition.hold_tail, transition.hold_valid);
        transition.hold_valid = false;
        transition.resume_total_frames = ramp;
        transition.resume_done_frames = 0;
        // stderr I/O must stay off the RT thread: report via the meter thread
        // (diagnostics only — the resume is driven by the render threads).
        bus.transport_wait_pos.store(pos0, Ordering::Relaxed);
        bus.pending_pos.store(pos0, Ordering::Relaxed);
        return Some(BlockRender { snapshot: snap });
    }
    play_start_wait.store(false, Ordering::Relaxed);

    // 到达此处 current_ready 必为 true（未就绪窗口已在上方冻结早退）。
    // 旧实现"fade-from 快照就绪而当前快照未就绪时播陈旧内容推进"的分支随
    // 无条件冻结的引入而不可达，已删除：等待期间绝不播放编辑前的陈旧内容。

    if let Some(from_snapshot) = transition.fade_from_snapshot.as_ref() {
        let from_ready =
            render_snapshot_window(frames, from_snapshot, pos0, pos1, scratch_fade_from, None);
        if from_ready && transition.fade_remaining_frames > 0 {
            // 直接就地混合，删掉极其耗时的 scratch.clone()
            blend_snapshot_windows_in_place(
                scratch.as_mut_slice(),
                scratch_fade_from.as_slice(),
                transition.fade_remaining_frames,
                transition.fade_total_frames,
            );
            transition.fade_remaining_frames =
                transition.fade_remaining_frames.saturating_sub(frames);
        }
        if !from_ready || transition.fade_remaining_frames == 0 {
            // fade-from 未就绪（陈旧内容绝不参与出声）或交叉淡化已完成：
            // 结束过渡，后续块按当前快照推进。
            transition.fade_from_snapshot = None;
            transition.fade_remaining_frames = 0;
        }
    }

    // 冻结恢复后的淡入：必须**在**交叉淡化之后，否则会被淡化重新拉回非零电平。
    if transition.resume_total_frames > 0 {
        let done = apply_resume_fade_in(
            scratch.as_mut_slice(),
            transition.resume_done_frames,
            transition.resume_total_frames,
        );
        transition.resume_done_frames = done;
        if done == 0 {
            // 斜坡走完：清掉总长，否则下一个块会从 0 再淡入一次。
            transition.resume_total_frames = 0;
        }
    }

    // 节拍器与实际出声的块同步叠加：未播放 / 冻结等待的静音块已在上方早退，
    // 到达此处必然出声。
    metro_voices.mix(scratch, metro, pos0, pos1, snap.sample_rate);

    // 记住本块尾部，供下一次冻结时淡出收尾。
    record_hold_tail(
        scratch.as_slice(),
        &mut transition.hold_tail,
        ms_to_frames(WAIT_RAMP_MS, snap.sample_rate),
    );
    transition.hold_valid = true;

    // 写出前的最后一道防线：净化 NaN / ±Inf 并夹到 [-1,1]。
    //
    // 【为什么必须在这里】`clamp11` 用的是 `f32::clamp`，遇 NaN 返回 NaN
    // （不 panic、也不净化）。实时输出路径上只要有一个 NaN 泄漏到设备缓冲，
    // 就是一次满量程爆音；声码器的 STFT/ISTFT 与 ONNX 推理都存在产生 NaN 的
    // 路径。放在混音之后、节拍器之后，覆盖全部三种输出格式（f32/i16/u16）。
    crate::seam::sanitize_finite_in_place(scratch.as_mut_slice());

    advance_playback_position(frames, is_playing, position_frames, duration_frames);
    Some(BlockRender { snapshot: snap })
}

pub(crate) fn render_callback_f32(
    data: &mut [f32],
    out_channels: usize,
    snapshot: &Arc<ArcSwap<EngineSnapshot>>,
    live_gain: &Arc<ArcSwap<LiveGainFrame>>,
    live_ramp: &mut LiveGainRampState,
    is_playing: &AtomicBool,
    play_start_wait: &AtomicBool,
    position_frames: &AtomicU64,
    duration_frames: &AtomicU64,
    scratch: &mut Vec<f32>,
    scratch_fade_from: &mut Vec<f32>,
    transition: &mut SnapshotTransitionState,
    meter_scratch: &mut TrackMeterScratch,
    meter_bus: &TrackMeterBus,
    metro: &MetronomeRt,
    metro_voices: &mut MetronomeVoices,
) {
    let frames = if out_channels == 0 {
        0
    } else {
        data.len() / out_channels
    };
    if frames == 0 {
        return;
    }

    let was_playing = is_playing.load(Ordering::Relaxed);
    if !was_playing {
        data.fill(0.0);
        return;
    }

    let block = mix_into_scratch_stereo(
        frames,
        snapshot,
        live_gain,
        live_ramp,
        is_playing,
        play_start_wait,
        position_frames,
        duration_frames,
        scratch,
        scratch_fade_from,
        transition,
        &mut *meter_scratch,
        meter_bus,
        metro,
        metro_voices,
    );
    if let Some(block) = block.as_ref() {
        // Publish per-track peaks so meters always mirror the output. The
        // peaks were zeroed by reset() inside mix_into_scratch_stereo before
        // mixing, so a block muted while waiting on a pending render
        // publishes zeros here — do NOT reset again or real peaks are lost.
        meter_bus.publish_block(&meter_scratch.track_peaks, block.snapshot.track_ids.len());
    }

    for f in 0..frames {
        let l = clamp11(scratch[f * 2]);
        let r = clamp11(scratch[f * 2 + 1]);
        if out_channels == 1 {
            data[f] = (l + r) * 0.5;
        } else {
            let base = f * out_channels;
            data[base] = l;
            data[base + 1] = r;
            for ch in 2..out_channels {
                data[base + ch] = 0.0;
            }
        }
    }
}

pub(crate) fn render_callback_i16(
    data: &mut [i16],
    out_channels: usize,
    snapshot: &Arc<ArcSwap<EngineSnapshot>>,
    live_gain: &Arc<ArcSwap<LiveGainFrame>>,
    live_ramp: &mut LiveGainRampState,
    is_playing: &AtomicBool,
    play_start_wait: &AtomicBool,
    position_frames: &AtomicU64,
    duration_frames: &AtomicU64,
    scratch: &mut Vec<f32>,
    scratch_fade_from: &mut Vec<f32>,
    transition: &mut SnapshotTransitionState,
    meter_scratch: &mut TrackMeterScratch,
    meter_bus: &TrackMeterBus,
    metro: &MetronomeRt,
    metro_voices: &mut MetronomeVoices,
) {
    let frames = if out_channels == 0 {
        0
    } else {
        data.len() / out_channels
    };
    if frames == 0 {
        return;
    }

    if !is_playing.load(Ordering::Relaxed) {
        data.fill(0);
        return;
    }

    let block = mix_into_scratch_stereo(
        frames,
        snapshot,
        live_gain,
        live_ramp,
        is_playing,
        play_start_wait,
        position_frames,
        duration_frames,
        scratch,
        scratch_fade_from,
        transition,
        &mut *meter_scratch,
        meter_bus,
        metro,
        metro_voices,
    );
    if let Some(block) = block.as_ref() {
        // Publish per-track peaks so meters always mirror the output. The
        // peaks were zeroed by reset() inside mix_into_scratch_stereo before
        // mixing, so a block muted while waiting on a pending render
        // publishes zeros here — do NOT reset again or real peaks are lost.
        meter_bus.publish_block(&meter_scratch.track_peaks, block.snapshot.track_ids.len());
    }

    for f in 0..frames {
        let l = clamp11(scratch[f * 2]);
        let r = clamp11(scratch[f * 2 + 1]);
        if out_channels == 1 {
            let v = clamp11((l + r) * 0.5);
            data[f] = (v * i16::MAX as f32).round() as i16;
        } else {
            let base = f * out_channels;
            data[base] = (l * i16::MAX as f32).round() as i16;
            data[base + 1] = (r * i16::MAX as f32).round() as i16;
            for ch in 2..out_channels {
                data[base + ch] = 0;
            }
        }
    }
}

pub(crate) fn render_callback_u16(
    data: &mut [u16],
    out_channels: usize,
    snapshot: &Arc<ArcSwap<EngineSnapshot>>,
    live_gain: &Arc<ArcSwap<LiveGainFrame>>,
    live_ramp: &mut LiveGainRampState,
    is_playing: &AtomicBool,
    play_start_wait: &AtomicBool,
    position_frames: &AtomicU64,
    duration_frames: &AtomicU64,
    scratch: &mut Vec<f32>,
    scratch_fade_from: &mut Vec<f32>,
    transition: &mut SnapshotTransitionState,
    meter_scratch: &mut TrackMeterScratch,
    meter_bus: &TrackMeterBus,
    metro: &MetronomeRt,
    metro_voices: &mut MetronomeVoices,
) {
    let frames = if out_channels == 0 {
        0
    } else {
        data.len() / out_channels
    };
    if frames == 0 {
        return;
    }

    if !is_playing.load(Ordering::Relaxed) {
        // 与正常静音路径同一常量（32768）：panic 恢复路径若用 u16::MAX/2
        // （=32767）会在切换瞬间产生 1 LSB 的可闻阶跃。
        data.fill(U16_SILENCE);
        return;
    }

    let block = mix_into_scratch_stereo(
        frames,
        snapshot,
        live_gain,
        live_ramp,
        is_playing,
        play_start_wait,
        position_frames,
        duration_frames,
        scratch,
        scratch_fade_from,
        transition,
        &mut *meter_scratch,
        meter_bus,
        metro,
        metro_voices,
    );
    if let Some(block) = block.as_ref() {
        // Publish per-track peaks so meters always mirror the output. The
        // peaks were zeroed by reset() inside mix_into_scratch_stereo before
        // mixing, so a block muted while waiting on a pending render
        // publishes zeros here — do NOT reset again or real peaks are lost.
        meter_bus.publish_block(&meter_scratch.track_peaks, block.snapshot.track_ids.len());
    }

    for f in 0..frames {
        let l = clamp11(scratch[f * 2]);
        let r = clamp11(scratch[f * 2 + 1]);
        if out_channels == 1 {
            let v = clamp11((l + r) * 0.5);
            data[f] = f32_to_u16(v);
        } else {
            let base = f * out_channels;
            data[base] = f32_to_u16(l);
            data[base + 1] = f32_to_u16(r);
            for ch in 2..out_channels {
                data[base + ch] = U16_SILENCE;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{apply_mix_automation, sample_automation_curve};
    use crate::audio_engine::types::{
        EngineClip, EngineSnapshot, LiveGainRampState, ResampledStereo,
    };
    use std::sync::Arc;

    #[test]
    fn sample_clip_pcm_applies_take_channel_mode() {
        // 源 PCM：帧 i = [L=i/4, R=-i/4]（左右可分辨）。
        let mut pcm = Vec::new();
        for i in 0..4 {
            let f = i as f32;
            pcm.push(f / 4.0);
            pcm.push(-f / 4.0);
        }
        let mut clip = clip_with_dyn(None, None);
        clip.src = ResampledStereo {
            sample_rate: 44_100,
            frames: 4,
            pcm: Arc::new(pcm),
        };

        // Normal：原样。
        clip.channel_mode = crate::channel_mode::TakeChannelMode::Normal;
        let (l, r) = super::sample_clip_pcm(&clip, 2, 2.0).unwrap();
        assert!((l - 0.5).abs() < 1e-6 && (r - (-0.5)).abs() < 1e-6);

        // Swap：平面互换。
        clip.channel_mode = crate::channel_mode::TakeChannelMode::Swap;
        let (l, r) = super::sample_clip_pcm(&clip, 2, 2.0).unwrap();
        assert!((l - (-0.5)).abs() < 1e-6 && (r - 0.5).abs() < 1e-6);

        // MonoLeft：左平面复制。
        clip.channel_mode = crate::channel_mode::TakeChannelMode::MonoLeft;
        let (l, r) = super::sample_clip_pcm(&clip, 2, 2.0).unwrap();
        assert!((l - 0.5).abs() < 1e-6 && (r - 0.5).abs() < 1e-6);

        // MonoRight：右平面复制。
        clip.channel_mode = crate::channel_mode::TakeChannelMode::MonoRight;
        let (l, r) = super::sample_clip_pcm(&clip, 2, 2.0).unwrap();
        assert!((l - (-0.5)).abs() < 1e-6 && (r - (-0.5)).abs() < 1e-6);

        // MonoMix：两平面均值。
        clip.channel_mode = crate::channel_mode::TakeChannelMode::MonoMix;
        let (l, r) = super::sample_clip_pcm(&clip, 2, 2.0).unwrap();
        assert!(l.abs() < 1e-6 && r.abs() < 1e-6);
    }

    fn clip_with_curves(volume_curve: Option<Vec<f32>>) -> EngineClip {
        let mut clip = clip_with_dyn(None, None);
        clip.volume_curve = volume_curve.map(Arc::new);
        clip
    }

    /// 构造一个只关心动态曲线的 clip（其余曲线全为 None）。
    fn clip_with_dyn(dyn_curve: Option<Vec<f32>>, dyn_orig: Option<Vec<f32>>) -> EngineClip {
        let pcm = Arc::new(vec![1.0f32; 8]);
        EngineClip {
            clip_id: "clip-a".to_string(),
            track_id: "track-a".to_string(),
            start_frame: 0,
            length_frames: 4,
            src: ResampledStereo {
                sample_rate: 44_100,
                frames: 4,
                pcm,
            },
            src_start_frame: 0,
            src_end_frame: 4,
            reversed: false,
            channel_mode: crate::channel_mode::TakeChannelMode::Normal,
            playback_rate: 1.0,
            local_src_offset_frames: 0,
            repeat: false,
            loop_anchor_frame: None,
            fade_in_frames: 0,
            fade_out_frames: 0,
            fade_in_lut: None,
            fade_out_lut: None,
            gain: 1.0,
            rendered_pcm: None,
            breath_noise_pcm: None,
            breath_curve: None,
            breath_curve_frame_period_ms: 5.0,
            volume_curve: None,
            volume_curve_frame_period_ms: 5.0,
            pan_curve: None,
            pan_curve_frame_period_ms: 5.0,
            dyn_curve: dyn_curve.map(Arc::new),
            dyn_orig_curve: dyn_orig.map(Arc::new),
            dyn_curve_frame_period_ms: 5.0,
            needs_synthesis: false,
        }
    }

    #[test]
    fn volume_curve_scales_mixed_output() {
        // 曲线第 0 帧为 0.5：0 号样本必须被压到一半。
        let clip = clip_with_curves(Some(vec![0.5f32]));
        let (l, r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!((l - 0.5).abs() < 1e-6, "left got {l}");
        assert!((r - 0.5).abs() < 1e-6, "right got {r}");
    }

    #[test]
    fn missing_volume_curve_is_unity() {
        let clip = clip_with_curves(None);
        let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!((l - 1.0).abs() < 1e-6, "left got {l}");
    }

    #[test]
    fn volume_curve_samples_at_timeline_absolute_frame() {
        // 曲线按**绝对时间**索引：fp=5ms → 每秒 200 帧。
        // 断言采样索引随绝对时间线性推进（而非 clip 局部时间）。
        let curve = vec![0.0f32, 1.0, 2.0, 3.0, 4.0];
        let at =
            |abs_frame: u64| sample_automation_curve(Some(&curve), abs_frame, 44_100, 5.0, 1.0);
        assert!(at(0) < 1e-6, "abs 0s reads curve frame 0");
        // 1ms = 44.1 样本 → 曲线帧 0.2
        assert!((at(44) - 0.2).abs() < 0.05, "got {}", at(44));
        // 5ms = 220.5 样本 → 曲线帧 1
        assert!((at(220) - 1.0).abs() < 0.05, "got {}", at(220));
        // 曲线末尾之后保持末值（不回落到 default）
        assert!((at(44_100) - 4.0).abs() < 1e-6, "got {}", at(44_100));
    }

    #[test]
    fn dyn_gain_is_target_over_original() {
        // 目标 0.5 / 原声 1.0 → 增益 0.5。
        let clip = clip_with_dyn(Some(vec![0.5f32]), Some(vec![1.0f32]));
        let (l, r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!((l - 0.5).abs() < 1e-6, "left got {l}");
        assert!((r - 0.5).abs() < 1e-6, "right got {r}");
    }

    #[test]
    fn dyn_gain_boosts_quiet_frames() {
        // 原声只有 0.25、目标 1.0 → +12 dB（×4），这是"抬安静段"的核心场景。
        let clip = clip_with_dyn(Some(vec![1.0f32]), Some(vec![0.25f32]));
        let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!((l - 4.0).abs() < 1e-6, "left got {l}");
    }

    /// ★ 回归：真实素材的安静段必须被提升到**用户画的目标**（门限曾是 −26 dBFS、
    /// 上限曾仅 ×4，两者叠加使安静段"怎么编辑都提不上去"）。
    #[test]
    fn dyn_gain_boosts_very_quiet_content() {
        // −40 dBFS（0.01）画目标 −4.7 dBFS（0.582）→ 需 ×58.2，必须精确兑现。
        let clip = clip_with_dyn(Some(vec![0.582f32]), Some(vec![0.01f32]));
        let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!(
            (l - 58.2).abs() < 0.1,
            "安静段必须被精确提升到目标（×58.2），实测 {l}"
        );

        // −55 dBFS（0.00178）→ 需 ×327，同样必须兑现（上限只是数值兜底）。
        let clip = clip_with_dyn(Some(vec![0.582f32]), Some(vec![0.00178f32]));
        let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!((l - 327.0).abs() < 1.0, "实测 {l}");

        // 上限的确切位置：从下限兑现到值域顶端。
        assert_eq!(
            crate::renderer::common_params::DYN_MAX_GAIN,
            1.0 / crate::renderer::common_params::DYN_SILENCE_FLOOR
        );
    }

    #[test]
    fn dyn_follow_orig_sentinel_is_unity() {
        // 哨兵（负值）= 沿用原声 → 增益 1.0，即便原声很小。
        let clip = clip_with_dyn(
            Some(vec![crate::renderer::common_params::DYN_FOLLOW_ORIG]),
            Some(vec![0.0001f32]),
        );
        let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!((l - 1.0).abs() < 1e-6, "left got {l}");
    }

    /// ★ 相邻点交界咔哒声回归（三类不连续一起钉住）。
    ///
    /// 这是最常见的编辑形态（在一条连续曲线的**中途**画一段），因此交界在整条
    /// 轨道上成对出现。引擎逐 PCM 样本在相邻帧之间线性插值，而存储形态的动态
    /// 曲线对未画帧存的是 `DYN_FOLLOW_ORIG`（−1）哨兵 —— 一个**非数值**。把它
    /// 交给插值会制造三类不连续（详见 `resolve_dyn_curves_for_audio`）：
    ///
    /// ① 穿过 0 → 掉到静音（0 = 画静音）；② 分子/分母下钳速率不一致 → 先冲高
    /// 再塌陷；③ 曲线末尾之外回落哨兵 → 增益硬跳（用户报告的"前帧已编辑、后帧
    /// 未编辑"就是它：动态数组的长度 = 最后写入帧 + 1，笔画结尾的下一帧即数组
    /// 之外）。
    ///
    /// 未解析的曲线必须出现①的跌落（解析存在的理由）；解析后必须：不跌落、
    /// 过交界**单调**（不得冲高再塌陷）、且正常基线下相邻样本变化极小。
    #[test]
    fn dyn_sentinel_boundary_must_stay_continuous() {
        use crate::renderer::common_params::{resolve_dyn_curves_for_audio, DYN_FOLLOW_ORIG};

        // 44.1 kHz + 5 ms 帧周期 ⇒ 一帧 ≈ 220.5 个样本。
        let last_sample = 662u64;
        let gain_at = |clip: &EngineClip, frame: u64| apply_mix_automation(clip, frame, 1.0, 1.0).0;
        let gains_of = |stored: &[f32], baseline: &[f32]| -> Vec<f32> {
            let r = resolve_dyn_curves_for_audio(stored, Some(baseline));
            let clip = clip_with_dyn(Some(r.target), Some(r.baseline));
            (0..=last_sample).map(|f| gain_at(&clip, f)).collect()
        };

        // ① 未解析（存储形态直接交给引擎）：出现"掉到静音"的跌落。
        let raw = clip_with_dyn(Some(vec![0.5, DYN_FOLLOW_ORIG]), Some(vec![0.1, 0.1]));
        let raw_min = (0..=last_sample)
            .map(|f| gain_at(&raw, f))
            .fold(f32::INFINITY, f32::min);
        assert!(
            raw_min < 0.05,
            "未解析的哨兵曲线在交界处本应出现掉音跌落（这正是咔哒声的根因），实测最小增益 {raw_min}"
        );

        // ② 解析后，交界两侧都必须满足"不跌落 + 单调"。
        // 覆盖：编辑→未编辑（正常基线）、编辑→未编辑（后帧静音）、
        //       编辑延续到曲线末尾之外（③的场景）。
        let cases: Vec<(&str, Vec<f32>, Vec<f32>, bool)> = vec![
            (
                "编辑→未编辑（正常基线）",
                vec![DYN_FOLLOW_ORIG, 0.5, DYN_FOLLOW_ORIG],
                vec![0.1, 0.1, 0.1],
                true,
            ),
            (
                "编辑→未编辑（后帧静音）",
                vec![DYN_FOLLOW_ORIG, 0.5, DYN_FOLLOW_ORIG],
                vec![0.1, 0.1, 0.0],
                false,
            ),
            (
                "编辑延到曲线末尾之外",
                vec![DYN_FOLLOW_ORIG, 0.5],
                vec![0.1, 0.1],
                true,
            ),
        ];
        for (label, stored, baseline, expect_smooth) in cases {
            let gains = gains_of(&stored, &baseline);
            assert!(
                (gains[0] - 1.0).abs() < 1e-6,
                "{label}：未画帧增益仍应为 1，实测 {}",
                gains[0]
            );
            if expect_smooth {
                // 基线有内容：交界处不得跌落。
                let min_gain = gains.iter().cloned().fold(f32::INFINITY, f32::min);
                assert!(min_gain > 0.5, "{label}：不得跌落，实测最小增益 {min_gain}");
            } else {
                // 基线是静音（无内容）：**收尾那一格**应当是单调淡出到静音 ——
                // 而不是旧的"先掉到 0 再弹回"。逐样本单调即可区分两者。
                // （只取收尾格：起始格是编辑的起笔，本来就应当上升。）
                let tail: Vec<f32> = gains[220..=441].to_vec();
                // ① 不得"冲高再塌陷"：峰值只允许比起点高一个可忽略的量
                //    （旧实现会先多涨 ≈20% 再崩，那是下钳折点的特征）。
                let tail_max = tail.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                assert!(
                    tail_max <= tail[0] + 0.05,
                    "{label}：无内容收尾不得冲高，起点 {} 峰值 {tail_max}",
                    tail[0]
                );
                // ② 粗粒度上必须单调不增（真正的淡出）。取每 22 个样本一点：
                //    分母穿过下限时增益会有一个很窄的"拐点"（母数与分母同向趋零，
                //    见 DYN_SILENCE_FLOOR 的说明，修复前就存在），但**整体形状**
                //    必须是单调下降 —— 旧实现的"先冲高 20% 再崩"会在这里露馅。
                let coarse: Vec<f32> = tail.iter().step_by(22).cloned().collect();
                for pair in coarse.windows(2) {
                    assert!(
                        pair[1] <= pair[0] + 0.05,
                        "{label}：无内容收尾必须整体单调淡出，实测 {} → {}",
                        pair[0],
                        pair[1]
                    );
                }
                // ③ 末态是静音（无内容 ⇒ 不再放大噪声底）—— 见下方统一断言。
            }
            if expect_smooth {
                // 基线有内容：收尾必须回到未画帧的增益 1，且相邻样本变化极小。
                let tail: Vec<f32> = gains[220..=441].to_vec();
                let tail_max = tail.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                assert!(
                    tail_max <= tail[0] + 0.1,
                    "{label}：收尾不得冲高，起点 {} 峰值 {tail_max}",
                    tail[0]
                );
                assert!(
                    (tail[tail.len() - 1] - 1.0).abs() < 1e-3,
                    "{label}：收尾应回到未画帧的增益 1，实测 {}",
                    tail[tail.len() - 1]
                );
                let max_jump = gains
                    .windows(2)
                    .map(|p| (p[1] - p[0]).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_jump < 0.05,
                    "{label}：解析后相邻样本增益变化应极小，实测 {max_jump}"
                );
            } else {
                // 基线是静音（无内容）：收尾淡出到静音 —— 末态是 0（不再放大噪声底），
                // 整体形状单调下降（见上面的粗粒度断言）。
                let tail: Vec<f32> = gains[220..=441].to_vec();
                assert!(
                    *tail.last().unwrap() < 1e-3,
                    "{label}：无内容收尾末态应为静音，实测 {}",
                    tail[tail.len() - 1]
                );
            }
        }

        // ③ 末尾之外：留的那一格让"编辑收尾"有一格过渡，增益因此不再硬跳。
        let with_tail = gains_of(&[DYN_FOLLOW_ORIG, 0.5], &[0.1, 0.1]);
        let jumps_after_end: f32 = with_tail[441..]
            .windows(2)
            .map(|p| (p[1] - p[0]).abs())
            .fold(0.0, f32::max);
        assert!(
            jumps_after_end < 0.05,
            "曲线末尾之外不得出现增益硬跳，实测 {jumps_after_end}"
        );
    }

    #[test]
    fn dyn_missing_orig_curve_is_unity() {
        // 分析未就绪（无基线）时不得放大：增益必须是 1.0，而不是 目标/兜底。
        let clip = clip_with_dyn(Some(vec![1.0f32]), None);
        let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!((l - 1.0).abs() < 1e-6, "left got {l}");
    }

    /// ★★ 端到端守卫（此前缺失）：**经过装配期**（`resolve_dyn_curves_for_audio`）之后，
    /// −90 dB 原声处拉高动态仍必须不可闻。
    ///
    /// 为什么必须有这一条：单测若自己构造 clip（直接给原始基线），就绕过了装配期 ——
    /// 而"装配期把基线预先下钳到下限"正好会让 `compute_dyn_gain` 的**无内容淡出**
    /// 失效（淡出(max(原声,下限)) 恒为 1）⇒ 音频端继续 ×1000 放大噪声底，而预览端
    /// 用原始基线算所以看起来是对的。那种分叉只有经过装配期的测试才能拦住。
    #[test]
    fn dyn_gain_stays_inaudible_at_dither_level_through_assembly() {
        use crate::renderer::common_params::{resolve_dyn_curves_for_audio, DYN_FOLLOW_ORIG};

        let dither = 10f32.powf(-90.0 / 20.0);
        for target in [0.25f32, 0.5, 1.0] {
            // 用户把 −90 dB 处的动态拉高：存储曲线里该帧是已画值，其余未画。
            let stored = vec![DYN_FOLLOW_ORIG, target, DYN_FOLLOW_ORIG];
            let baseline = vec![dither, dither, dither];
            let r = resolve_dyn_curves_for_audio(&stored, Some(&baseline));
            let clip = clip_with_dyn(Some(r.target), Some(r.baseline));
            // 第 1 帧（已画）与相邻帧（未画）都要检查。
            for frame in [0u64, 220, 441] {
                let gain = apply_mix_automation(&clip, frame, 1.0, 1.0).0;
                let out_db = 20.0 * (dither * gain).max(1e-12).log10();
                assert!(
                    out_db < -60.0,
                    "目标 {target} / 样本 {frame}：−90 dB 处输出电平 {out_db:.1} dBFS 应低于 −60 dBFS"
                );
            }
        }
    }

    /// ★ 无内容帧不得把噪声底放大成可闻嘶声（用户报告：原声 ≈ −90 dB 处拉高动态）。
    ///
    /// 旧实现把下限之下的增益固定为 `目标/下限`（可达 ×1000）—— 分母"界定无内容"
    /// 的初衷是**有界**，但 −90 dB 抖动 ×500 仍会把噪声底抬到 −36 dBFS（清楚可闻）。
    /// 现行实现按 smoothstep 淡出，输出电平随原声一并下降。
    #[test]
    fn dyn_gain_fades_out_contentless_noise_floor() {
        // −90 dB（16bit 抖动量级）原声，用户把目标拉高：
        for target in [0.25f32, 0.5, 1.0] {
            let clip = clip_with_dyn(Some(vec![target]), Some(vec![3.162_277_7e-5]));
            let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
            // `l` 就是该帧的"输出电平/原声"之比乘上输入 1.0，即增益；
            // 我们真正关心的是**输出电平** = 原声 × 增益。
            let out_db = 20.0 * (3.162_277_7e-5 * l).max(1e-12).log10();
            assert!(
                out_db < -60.0,
                "目标 {target} 时 −90 dB 处的输出电平 {out_db:.1} dBFS 应低于 −60 dBFS"
            );
        }
        // 有内容处不受影响：−40 dBFS 的轻声照常兑现目标（×50 → 0.5）。
        let quiet = 10f32.powf(-40.0 / 20.0);
        let clip = clip_with_dyn(Some(vec![0.5]), Some(vec![quiet]));
        let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!(
            (l - 0.5 / quiet).abs() < 0.5,
            "轻声处应照常放大到目标，实测增益 {l}"
        );
    }

    #[test]
    fn dyn_and_volume_multiply() {
        // 两个参数是独立乘性增益：0.5（音量）× 2.0（动态）= 1.0。
        let mut clip = clip_with_dyn(Some(vec![1.0f32]), Some(vec![0.5f32]));
        clip.volume_curve = Some(Arc::new(vec![0.5f32]));
        clip.volume_curve_frame_period_ms = 5.0;
        let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!((l - 1.0).abs() < 1e-6, "left got {l}");
    }

    /// 末点污染回归：曲线越界后必须回落到"沿用原声"，而不是持有末值。
    ///
    /// 用户只在开头画了一个目标电平 2.0，后续所有音频都不该被它影响。
    /// 若采样器持有末值，越界帧会持续算 `2.0 / dyn_orig(帧)`，
    /// 把整段后续音频强行拉到同一个目标电平 —— 这是历史上共振峰参数
    /// 出现过的同类 bug（见 `renderer/chain.rs::sample_curve_at_abs_sec`）。
    #[test]
    fn dyn_curve_beyond_last_point_does_not_pollute() {
        // 曲线只有 1 帧：第 0 帧目标 2.0。
        let clip = clip_with_dyn(Some(vec![2.0f32]), Some(vec![1.0f32]));
        // 第 0 帧（曲线内）：2.0 / 1.0 = ×2。
        let (l, _r) = apply_mix_automation(&clip, 0, 1.0, 1.0);
        assert!((l - 2.0).abs() < 1e-6, "曲线内应生效，got {l}");
        // 越界帧：曲线只有 1 帧 = 5ms = 220.5 采样 @44.1k，
        // 因此 >221 帧才算真正越界。
        for frame in [221u64, 300, 1_000, 44_100] {
            let (l, _r) = apply_mix_automation(&clip, frame, 1.0, 1.0);
            assert!((l - 1.0).abs() < 1e-6, "帧 {frame} 被末点污染，got {l}");
        }
    }

    /// 末元素自身的保持区间仍应生效：`[len-1, len)` 内取末值。
    ///
    /// 与共振峰修复的边界约定一致（chain.rs 的测试同样断言了这一点）：
    /// 越界判定是 `idx >= len`，不是 `idx > len-1`。
    #[test]
    fn dyn_curve_last_element_holds_within_its_own_frame() {
        // 曲线 4 帧，末值 2.0；帧周期 5ms → 末点覆盖 [15ms, 20ms)。
        let clip = clip_with_dyn(Some(vec![1.0f32, 1.0, 1.0, 2.0]), Some(vec![1.0f32; 4]));
        let sr = clip.src.sample_rate;
        // 末点处（含插值邻域）应接近 2.0：曲线是 [1,1,1,2]，故 idx 3.0 处
        // 恰为 2.0，而 idx 2.5~3.0 之间是 1→2 的插值过渡。
        let (l, _r) = apply_mix_automation(&clip, (0.015 * sr as f64) as u64, 1.0, 1.0);
        assert!((l - 2.0).abs() < 0.05, "末点处应生效，got {l}");
        // idx 3.5 → 17.5ms（保持区间内，无下一元素可插值 → 恒为末值 2.0）
        let (l, _r) = apply_mix_automation(&clip, (0.0175 * sr as f64) as u64, 1.0, 1.0);
        assert!((l - 2.0).abs() < 1e-6, "末点保持区间内应生效，got {l}");
        // idx 4.5 → 22.5ms（越界）→ no-op
        let (l, _r) = apply_mix_automation(&clip, (0.0225 * sr as f64) as u64, 1.0, 1.0);
        assert!((l - 1.0).abs() < 1e-6, "越界后不得污染，got {l}");
    }

    /// 冻结时的淡出必须从"上一块尾部"起步并收到 0 —— 硬切到静音就是爆音。
    #[test]
    fn hold_tail_fade_out_ramps_to_silence_without_a_step() {
        let frames = 16usize;
        // 上一块：恒定 1.0
        let prev = vec![1.0f32; frames * 2];
        let mut hold = Vec::new();
        super::record_hold_tail(&prev, &mut hold, 8);
        assert_eq!(hold.len(), 8 * 2, "只保留尾部 8 帧");

        let mut scratch = vec![0.0f32; frames * 2];
        super::apply_hold_tail_fade_out(&mut scratch, &hold, true);

        // 首样本接近 1（不是 0），末样本接近 0：整段是斜坡而非台阶。
        assert!(
            scratch[0] > 0.9,
            "淡出必须从已播出的电平起步: {}",
            scratch[0]
        );
        assert!(scratch[7 * 2].abs() < 0.2, "斜坡末端应接近 0");
        // 斜坡之后保持静音
        assert!(scratch[8 * 2..].iter().all(|v| *v == 0.0));
        // 单调淡出
        for f in 0..7 {
            assert!(scratch[f * 2] >= scratch[(f + 1) * 2]);
        }
    }

    /// 无历史（首次冻结）时不得写入任何东西 —— scratch 已是静音。
    #[test]
    fn hold_tail_is_ignored_when_invalid() {
        let mut scratch = vec![0.0f32; 8];
        super::apply_hold_tail_fade_out(&mut scratch, &[1.0, 1.0], false);
        assert!(scratch.iter().all(|v| *v == 0.0));
    }

    /// 恢复淡入从 0 爬到 1，并在斜坡走完后返回 0（调用方据此清除状态，
    /// 否则下一个块会再从 0 淡入一次）。
    #[test]
    fn resume_fade_in_ramps_up_then_reports_completion() {
        let total = 8usize;
        let mut scratch = vec![1.0f32; 4 * 2];
        let done = super::apply_resume_fade_in(&mut scratch, 0, total);
        assert_eq!(done, 4, "斜坡尚未走完");
        assert!(scratch[0] < 0.2, "首样本必须从接近静音起步: {}", scratch[0]);
        assert!(scratch[3 * 2] > scratch[0]);

        let mut scratch2 = vec![1.0f32; 4 * 2];
        let done2 = super::apply_resume_fade_in(&mut scratch2, 4, total);
        assert_eq!(done2, 0, "走完必须报 0");
        assert!((scratch2[3 * 2] - 1.0).abs() < 1e-6);
    }

    /// 交叉淡化总长按采样率换算，不再是与采样率无关的固定 256 帧。
    #[test]
    fn crossfade_length_scales_with_sample_rate() {
        assert_eq!(super::ms_to_frames(super::SNAPSHOT_XFADE_MS, 44_100), 882);
        assert_eq!(super::ms_to_frames(super::SNAPSHOT_XFADE_MS, 48_000), 960);
        // 极端输入不得产生 0 长度斜坡（那会退化成硬切）
        assert!(super::ms_to_frames(0.0, 44_100) >= 1);
    }

    /// 设备块比淡化区更长时，淡化必须**在块内**单调走完，而不是一次跳变。
    #[test]
    fn snapshot_crossfade_is_monotonic_within_one_block() {
        let total = 8usize;
        let frames = 16usize;
        let mut cur = vec![1.0f32; frames * 2];
        let from = vec![0.0f32; frames * 2];
        super::blend_snapshot_windows_in_place(&mut cur, &from, total, total);
        for f in 0..total - 1 {
            assert!(
                cur[f * 2] <= cur[(f + 1) * 2] + 1e-6,
                "淡化区必须单调: f={f}"
            );
        }
        assert!(
            (cur[(total + 1) * 2] - 1.0).abs() < 1e-6,
            "淡化区之后保持新值"
        );
    }

    /// 5ms 试听斜坡：跨块总时长精确、逐帧单调、无阶跃。
    #[test]
    fn live_gain_ramp_reaches_target_in_five_ms_without_steps() {
        let mut clip = clip_with_dyn(None, None);
        clip.gain = 1.0;
        let snap = EngineSnapshot {
            sample_rate: 48_000,
            duration_frames: 0,
            track_ids: Arc::new(vec!["t".to_string()]),
            clips: Arc::new(vec![clip]),
            midi_preview: Arc::new(
                hifishifter_kernel::midi_preview::MidiPreviewSchedule::default(),
            ),
        };
        let mut ramp = LiveGainRampState::default();
        ramp.prepare(&snap);
        let frames = super::ms_to_frames(super::LIVE_GAIN_RAMP_MS, 48_000);
        let mut previous = 1.0f32;
        for _ in 0..frames {
            let gain = ramp.gain_at(0, 0.5, 48_000);
            assert!(gain <= previous + 1e-6, "斜坡必须单调下降");
            assert!((gain - previous).abs() <= 0.5 / frames as f32 + 1e-5);
            previous = gain;
        }
        assert!((previous - 0.5).abs() < 1e-6, "5ms 后必须精确到目标");
        assert_eq!(ramp.gain_at(0, 0.5, 48_000), 0.5, "稳态零额外斜坡");
    }

    /// App 实时路径的分配门禁。
    ///
    /// `render_callback_f32`（实时音频回调）每帧走到
    /// `mix_snapshot_clips_into_scratch`，而淡化收口后这里多了一次跨 crate 的
    /// `ClipFade::gain_at` 调用。插件侧的 RT 路径有 `test_allocator` 兜底，App 侧
    /// 此前一条断言都没有（`measure_peak_alloc` 长期是死代码）。这里用真实的
    /// 淡入/淡出 LUT 走一遍，把"实时混音零分配"钉住。
    ///
    /// 【必须串行】`measure_peak_alloc` 的计数器是进程级的；CI 与本地的工作区
    /// 测试都以 `--test-threads=1` 运行（见 `.github/workflows/build.yml`）。
    #[test]
    fn mixing_a_faded_clip_on_the_audio_thread_does_not_allocate() {
        let mut clip = clip_with_dyn(None, None);
        clip.length_frames = 64;
        clip.src = ResampledStereo {
            sample_rate: 44_100,
            frames: 64,
            pcm: Arc::new(vec![0.5f32; 64 * 2]),
        };
        clip.src_end_frame = 64;
        clip.fade_in_frames = 16;
        clip.fade_out_frames = 16;
        clip.fade_in_lut = Some(crate::fade_curves::global_fade_lut(0.0, 0.0, false));
        clip.fade_out_lut = Some(crate::fade_curves::global_fade_lut(0.0, 0.0, true));
        let snap = EngineSnapshot {
            sample_rate: 44_100,
            duration_frames: 64,
            track_ids: Arc::new(vec!["track-a".to_string()]),
            clips: Arc::new(vec![clip]),
            midi_preview: Arc::new(
                hifishifter_kernel::midi_preview::MidiPreviewSchedule::default(),
            ),
        };

        let mut scratch = vec![0.0f32; 64 * 2];
        // 预热一次：排除首次触碰（惰性初始化等）的一次性分配。
        super::mix_snapshot_clips_into_scratch(64, &snap, 0, 64, &mut scratch, None);

        let (_, peak) = crate::alloc_probe::measure_peak_alloc(|| {
            super::mix_snapshot_clips_into_scratch(64, &snap, 0, 64, &mut scratch, None);
        });
        assert_eq!(peak, 0, "App 实时混音路径分配了 {peak} 字节");

        // 顺带确认这条路径真的产出了非静音（否则"零分配"可能只是空跑）。
        assert!(scratch.iter().any(|v| v.abs() > 1e-6), "混音结果不应全静音");
    }
}
