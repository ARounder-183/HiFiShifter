//! Host-neutral single-clip rendering core.
//!
//! The App background worker and the headless readiness barrier both call this
//! function; only scheduling, caching and event delivery differ by host.

use serde::Serialize;
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Why one clip is not render-ready yet.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ClipRenderBlocker {
    pub clip_id: String,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// The single render-readiness projection shared by wait-ready, validate and
/// every offline render/preview/compare path.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RenderReadiness {
    pub ready: bool,
    /// All in-scope audible clips (needed or not) considered by this projection.
    pub evaluated_clips: usize,
    pub required_clips: Vec<String>,
    pub ready_clips: usize,
    pub pending_clips: Vec<ClipRenderBlocker>,
    pub failed_clips: Vec<ClipRenderBlocker>,
}

/// One clip that a synchronous render pass failed to prepare.
#[derive(Debug, Clone, Serialize)]
pub struct ClipRenderFailure {
    pub clip_id: String,
    pub error: String,
}

/// Result of a synchronous clip-render pass (headless) or a scheduling call
/// (the App returns an empty report and lets its worker converge).
#[derive(Debug, Clone, Default, Serialize)]
pub struct ClipRenderReport {
    pub rendered: usize,
    pub reused: usize,
    pub failed: Vec<ClipRenderFailure>,
    pub elapsed_ms: u64,
}

/// Whether a clip is audible under the shared track mute/solo rules.
fn clip_is_audible(timeline: &crate::state::TimelineState, clip: &crate::state::Clip) -> bool {
    if clip.muted {
        return false;
    }
    let gains = crate::state::compute_track_output_gains(&timeline.tracks);
    gains
        .get(&clip.track_id)
        .is_some_and(|output| !output.muted && output.solo_ok)
}

fn clip_in_scope(
    clip: &crate::state::Clip,
    clip_filter: Option<&HashSet<String>>,
    track_filter: Option<&HashSet<String>>,
    window: Option<(f64, f64)>,
) -> bool {
    if clip_filter.is_some_and(|ids| !ids.contains(&clip.id)) {
        return false;
    }
    if track_filter.is_some_and(|ids| !ids.contains(&clip.track_id)) {
        return false;
    }
    if let Some((start, end)) = window {
        if clip.start_sec >= end || clip.start_sec + clip.length_sec <= start {
            return false;
        }
    }
    true
}

/// Evaluate readiness for every audible clip that still needs processor render.
///
/// This is deliberately the only place that turns the global per-clip state
/// machine into a readiness answer. `hfs_wait_ready`, offline render preflight
/// and tests all call this function.
pub fn render_readiness(
    timeline: &crate::state::TimelineState,
    clip_filter: Option<&HashSet<String>>,
    track_filter: Option<&HashSet<String>>,
    window: Option<(f64, f64)>,
) -> RenderReadiness {
    let manager = crate::clip_rendering_state::global_clip_rendering_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut out = RenderReadiness::default();
    for clip in &timeline.clips {
        if !clip_in_scope(clip, clip_filter, track_filter, window)
            || !clip_is_audible(timeline, clip)
        {
            continue;
        }
        out.evaluated_clips += 1;
        if !crate::pitch_editing::does_clip_need_processor_render(
            timeline,
            clip,
            clip.start_sec.max(0.0),
        ) {
            continue;
        }
        out.required_clips.push(clip.id.clone());
        match manager
            .get_state(&clip.id)
            .map(|info| (&info.state, info.error.clone()))
        {
            Some((crate::clip_rendering_state::ClipRenderingState::Ready, _)) => {
                out.ready_clips += 1;
            }
            Some((crate::clip_rendering_state::ClipRenderingState::Failed, error)) => {
                out.failed_clips.push(ClipRenderBlocker {
                    clip_id: clip.id.clone(),
                    reason: "failed".to_string(),
                    error,
                });
            }
            Some((crate::clip_rendering_state::ClipRenderingState::Rendering, _)) => {
                out.pending_clips.push(ClipRenderBlocker {
                    clip_id: clip.id.clone(),
                    reason: "rendering".to_string(),
                    error: None,
                });
            }
            Some((crate::clip_rendering_state::ClipRenderingState::Pending, _)) => {
                out.pending_clips.push(ClipRenderBlocker {
                    clip_id: clip.id.clone(),
                    reason: "pending".to_string(),
                    error: None,
                });
            }
            None => out.pending_clips.push(ClipRenderBlocker {
                clip_id: clip.id.clone(),
                reason: "not_queued".to_string(),
                error: None,
            }),
        }
    }
    out.ready = out.pending_clips.is_empty() && out.failed_clips.is_empty();
    out
}

/// Build the shared render-cache key for one clip.
pub fn rendered_cache_key_for_clip(
    timeline: &crate::state::TimelineState,
    clip: &crate::state::Clip,
    sample_rate: u32,
) -> Option<crate::synth_clip_cache::RenderedClipCacheKey> {
    let scale_segments = timeline.scale_segments();
    rendered_cache_key_for_clip_with_segments(timeline, clip, sample_rate, &scale_segments)
}

/// [`rendered_cache_key_for_clip`] 的复用版本：循环里已有 `scale_segments()` 时用，
/// 避免逐 clip 重新遍历 Tempo Map。
pub fn rendered_cache_key_for_clip_with_segments(
    timeline: &crate::state::TimelineState,
    clip: &crate::state::Clip,
    sample_rate: u32,
    scale_segments: &[(f64, Vec<u8>)],
) -> Option<crate::synth_clip_cache::RenderedClipCacheKey> {
    let input = crate::render_key::rendered_hash_input_for_clip_with_segments(
        timeline,
        clip,
        sample_rate,
        scale_segments,
    )?;
    Some(crate::synth_clip_cache::RenderedClipCacheKey {
        clip_id: clip.id.clone(),
        param_hash: crate::synth_clip_cache::compute_rendered_clip_hash(&input),
    })
}

/// Synchronously render every audible clip that needs processor output.
///
/// Used by the headless host. The App worker shares [`render_single_clip`] and
/// the same cache-key construction, but schedules the work on its render thread.
pub fn render_pending_clips(
    timeline: &crate::state::TimelineState,
    sample_rate: u32,
    cancel: Option<&AtomicBool>,
) -> ClipRenderReport {
    let started = Instant::now();
    let mut report = ClipRenderReport::default();
    let cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Acquire));
    let scale_segments = timeline.scale_segments();
    for clip in &timeline.clips {
        if cancelled() {
            report.failed.push(ClipRenderFailure {
                clip_id: clip.id.clone(),
                error: CLIP_RENDER_CANCELLED_ERR.to_string(),
            });
            break;
        }
        if !clip_is_audible(timeline, clip)
            || !crate::pitch_editing::does_clip_need_processor_render(
                timeline,
                clip,
                clip.start_sec.max(0.0),
            )
        {
            continue;
        }
        let Some(key) =
            rendered_cache_key_for_clip_with_segments(timeline, clip, sample_rate, &scale_segments)
        else {
            continue;
        };
        let memory_hit = {
            let cache = crate::synth_clip_cache::global_rendered_clip_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache.contains_key(&key)
        };
        if memory_hit {
            crate::synth_clip_cache::register_pending_rendered_key(&clip.id, key);
            let mut manager = crate::clip_rendering_state::global_clip_rendering_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            manager.set_state(
                &clip.id,
                crate::clip_rendering_state::ClipRenderingState::Ready,
                1.0,
                None,
            );
            report.reused += 1;
            continue;
        }
        // Disk cache reuse mirrors the App worker. A missing/corrupt entry is
        // simply a cache miss; correctness never depends on the disk cache.
        if let Some(entry) = crate::render_cache::load_rendered(&key, sample_rate) {
            {
                let mut cache = crate::synth_clip_cache::global_rendered_clip_cache()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                cache.insert(key.clone(), entry);
            }
            crate::synth_clip_cache::register_pending_rendered_key(&clip.id, key);
            let mut manager = crate::clip_rendering_state::global_clip_rendering_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            manager.set_state(
                &clip.id,
                crate::clip_rendering_state::ClipRenderingState::Ready,
                1.0,
                None,
            );
            report.reused += 1;
            continue;
        }
        {
            let mut manager = crate::clip_rendering_state::global_clip_rendering_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            manager.set_state(
                &clip.id,
                crate::clip_rendering_state::ClipRenderingState::Rendering,
                0.0,
                None,
            );
        }
        match render_single_clip(timeline, clip, sample_rate, &cancelled) {
            Ok(output) => {
                let entry = crate::synth_clip_cache::RenderedClipCacheEntry {
                    pcm_stereo: std::sync::Arc::new(output.rendered_stereo),
                    breath_noise_stereo: output.breath_noise_stereo.map(std::sync::Arc::new),
                    frames: 0,
                    sample_rate,
                    rendered_take_id: clip.active_take_id.clone(),
                };
                let mut entry = entry;
                entry.frames = entry.pcm_stereo.len() as u64 / 2;
                crate::render_cache::store_rendered(&key, &entry);
                {
                    let mut cache = crate::synth_clip_cache::global_rendered_clip_cache()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    cache.insert(key.clone(), entry);
                }
                crate::synth_clip_cache::register_pending_rendered_key(&clip.id, key);
                let mut manager = crate::clip_rendering_state::global_clip_rendering_state()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                manager.set_state(
                    &clip.id,
                    crate::clip_rendering_state::ClipRenderingState::Ready,
                    1.0,
                    None,
                );
                report.rendered += 1;
            }
            Err(error) => {
                {
                    let mut manager = crate::clip_rendering_state::global_clip_rendering_state()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    manager.set_state(
                        &clip.id,
                        crate::clip_rendering_state::ClipRenderingState::Failed,
                        0.0,
                        Some(error.clone()),
                    );
                }
                report.failed.push(ClipRenderFailure {
                    clip_id: clip.id.clone(),
                    error,
                });
            }
        }
    }
    report.elapsed_ms = started.elapsed().as_millis() as u64;
    report
}

/// Cancellation sentinel returned when a render pass is interrupted.
pub const CLIP_RENDER_CANCELLED_ERR: &str = "bg_render_cancelled";

/// Complete stereo PCM for one rendered clip, plus the optional breath stem.
pub struct RenderedClipOutput {
    pub rendered_stereo: Vec<f32>,
    pub breath_noise_stereo: Option<Vec<f32>>,
}
pub fn render_single_clip(
    timeline: &crate::state::TimelineState,
    clip: &crate::state::Clip,
    out_rate: u32,
    cancel: &dyn Fn() -> bool,
) -> Result<RenderedClipOutput, String> {
    let source_path = clip
        .source_path
        .as_deref()
        .ok_or_else(|| "clip has no source_path".to_string())?;

    let debug = crate::log_policy::probes_enabled();

    // 阶段日志：渲染进度永久卡 0% 时，日志要能直接指出卡在哪一步。
    //
    // 分级原则：**每渲染一个 clip 记一行**是默认级别的上限 —— `stage=begin` 恰好
    // 提供"当前在渲染谁"，卡住时最后一行就是卡住的那个 clip。更细的子阶段耗时
    //（解码 / 处理器 / HNSEP，且按声道扇出会重复）属于跟踪级信息，放到
    // `the "high" log verbosity` 下；异常慢的 clip 另有
    // `[bg_render] clip N/M was slow` 告警兜底（见 `SLOW_CLIP_WARN_THRESHOLD`）。
    let stage_started = std::time::Instant::now();
    // 【为什么是 Info】每个渲染 clip 一行：按默认 Warn 级这会把用户日志轮转
    // 塞满常规进度打点。慢块告警（SLOW_CLIP_WARN_THRESHOLD）另有 warn 兜底。
    log::info!(
        "[render] stage=begin clip_id={} rate={:.6} len_sec={:.3}",
        clip.id,
        clip.playback_rate,
        clip.length_sec
    );

    // 1. 解码源文件
    let (in_rate, in_channels, pcm) =
        crate::audio_utils::decode_audio_f32_interleaved(std::path::Path::new(source_path))?;
    let in_channels_usize = in_channels as usize;
    let in_frames = pcm.len() / in_channels_usize;
    if in_frames < 2 {
        return Err("source audio too short".to_string());
    }
    if cancel() {
        return Err(CLIP_RENDER_CANCELLED_ERR.to_string());
    }

    // 2. 源裁剪
    let playback_rate = {
        let r = clip.playback_rate as f64;
        if r.is_finite() && r > 0.0 {
            r
        } else {
            1.0
        }
    };
    let source_end_sec = clip.source_end_sec;

    let total_sec = crate::mixdown::clip_duration_sec_from_wav(in_rate, in_channels, &pcm)
        .ok_or_else(|| "cannot determine clip duration".to_string())?;
    if !(total_sec.is_finite() && total_sec > 0.0) {
        return Err("invalid clip duration".to_string());
    }

    // ── 片段构建 ─────────────────────────────────────────────────────────────
    // 非 Loop 统一使用**消费窗口模型**（clip_playback_window_sec，与 mixdown /
    // 实时 snapshot 一致）：
    //   正放 win = [ss, ss+len·r)；倒放 win = [se−len·r, se)。
    // win ∉ [0, D) 的部分渲染静音；前导静音按消费方向取值（正放看窗口起点、
    // 倒放看窗口终点越过媒体末端），绝不能把倒放的负窗口下沿误当前导静音。
    // Loop（循环源）：从完整媒体按整文件模运算回绕生成片段
    //   正放 idx(f) = floor_mod(source_start + f, D_frames)
    //   倒放 idx(f) = floor_mod(source_end − 1 − f, D_frames)
    // 负的 source_start 是环绕锚点而非 leading silence。
    let loop_mode = clip.loop_enabled;
    let (win_start_sec, win_end_sec) = crate::state::clip_playback_window_sec(clip);
    // 注意：clip_leading_silence_sec 内部已除以 playback_rate（state.rs:151-163），
    // 这里不能再除一次 —— 双重除法会把前导静音放大/缩小 1/rate 倍，
    // 使播放预渲染与 mixdown 导出、实时引擎三者不一致。
    let pre_silence_sec = crate::state::clip_leading_silence_sec(clip, Some(total_sec));
    let slice_start_sec = win_start_sec.max(0.0);
    let src_end_limit_sec = win_end_sec.min(total_sec).max(slice_start_sec);
    if !loop_mode && src_end_limit_sec - slice_start_sec <= 1e-9 {
        return Err("trimmed clip too short".to_string());
    }

    let anchor_frame: i64 = if clip.reversed {
        // 倒放末端只 clamp 到媒体时长（不能用含 `.max(source_start)` 的
        // src_end_limit_sec —— Loop 下 split 的"环绕窗口"会推错锚点）。
        (source_end_sec.min(total_sec) * in_rate as f64).round() as i64
    } else {
        // 负锚点合法：floor_mod 会环绕到文件末尾一侧。
        // 必须用**原始** source_start_sec（可为负），与实时引擎的
        // rem_euclid 回绕保持一致（clamp 到 0 会导致离线/实时内容错位）。
        (clip.source_start_sec * in_rate as f64).round() as i64
    };
    let segment: Vec<f32> = if loop_mode {
        let out_source_frames = ((clip.length_sec.max(0.0) * playback_rate * in_rate as f64)
            .ceil()
            .max(2.0)) as usize;
        crate::mixdown::build_loop_tiled_segment(
            &pcm,
            in_channels_usize,
            anchor_frame,
            clip.reversed,
            out_source_frames,
        )
    } else {
        // 3. 切片（非 Loop：消费窗口 clamp 到媒体内）
        let src_i0 = (slice_start_sec * in_rate as f64).floor().max(0.0) as usize;
        let src_i1 = ((src_end_limit_sec * in_rate as f64)
            .ceil()
            .max(src_i0 as f64) as usize)
            .min(in_frames);
        if src_i1 <= src_i0 + 1 {
            return Err("source slice too short".to_string());
        }
        pcm[(src_i0 * in_channels_usize)..(src_i1 * in_channels_usize)].to_vec()
    };

    let mut segment =
        crate::mixdown::linear_resample_interleaved(&segment, in_channels_usize, in_rate, out_rate);

    // Loop 模式的倒放方向已由回绕索引体现，不再整体反转。
    if !loop_mode && clip.reversed {
        crate::mixdown::reverse_interleaved_frames(&mut segment, in_channels_usize);
    }

    // 4. 声道条件化（take 级 channel_mode 的唯一语义实现，与 mixdown 一致）：
    //    mono 源复制为双声道、stereo 源按模式取平面/交换/下混。
    let segment = crate::channel_mode::condition_take_channels(
        &segment,
        in_channels,
        clip.take_channel_mode(),
    );
    let mut segment = segment;

    if cancel() {
        return Err(CLIP_RENDER_CANCELLED_ERR.to_string());
    }

    if let Some(params) = clip.formant_morph.as_ref().filter(|params| params.enabled) {
        // Loop（循环源）键必须编码**实际消费的平铺区间**（与 mixdown 的键公式
        // 完全一致 —— 本函数无导出窗口，skip=0、consumed=整条 clip 消费量）。
        // 若固定取 [0, total_sec]，本函数与 mixdown 各导出窗口的内容会共享
        // 同一条目互相投毒（get_or_compute 不校验长度/内容）。
        let (key_start_sec, key_end_sec) = if loop_mode {
            let total_frames = ((total_sec * in_rate as f64).round() as i64).max(1);
            let consumed_frames = ((clip.length_sec.max(0.0) * playback_rate * in_rate as f64)
                .ceil()
                .max(2.0)) as i64;
            let start_frame = anchor_frame.rem_euclid(total_frames);
            (
                start_frame as f64 / in_rate as f64,
                (start_frame + consumed_frames) as f64 / in_rate as f64,
            )
        } else {
            // 非 Loop：键编码实际消费窗口（与 mixdown / snapshot 成对）。
            (slice_start_sec, win_end_sec)
        };
        let key = crate::formant_cache::make_formant_cache_key(
            &clip.id,
            std::path::Path::new(source_path),
            out_rate,
            key_start_sec,
            key_end_sec,
            clip.reversed && !loop_mode,
            clip.channel_mode,
            // 本域输入已在上方做过声道条件化，与实时域（原始 stereo +
            // 混音时施加模式）必须用 preconditioned 判别隔离。
            true,
            // 离线 Loop 的处理对象是"回绕平铺 segment"，与实时域（完整文件
            // 自然顺序）不同 —— 用 tiled_wrap 域判别隔离，避免互相毒化缓存。
            loop_mode,
            params,
        );
        match crate::formant_cache::get_or_compute_formant_audio(key, &segment, out_rate, params) {
            Ok(entry) => {
                crate::formant_cache::formant_debug_log(format!(
                    "render_single_clip using formant clip_id={} frames={} diff={:.8}",
                    clip.id,
                    entry.frames,
                    crate::formant_cache::average_abs_diff(&segment, entry.pcm_stereo.as_ref())
                ));
                segment = entry.pcm_stereo.as_ref().clone();
            }
            Err(error) => {
                crate::formant_cache::formant_debug_log(format!(
                    "render_single_clip formant error clip_id={} error={}",
                    clip.id, error
                ));
            }
        }
    }

    // 5. 时间拉伸（playback_rate != 1）
    // 若合成处理器声明自己处理时间拉伸（handles_time_stretch = true），
    // 则跳过此处的时间拉伸，由处理器在 pitch edit 阶段通过 ClipProcessContext.playback_rate 内部完成。
    let processor_handles_stretch =
        crate::pitch_editing::processor_should_handle_stretch(timeline, clip);
    if (playback_rate - 1.0).abs() > 1e-6 && !processor_handles_stretch {
        let seg_frames_in = segment.len() / 2;
        let target_frames = ((seg_frames_in as f64) / playback_rate).round().max(2.0) as usize;
        segment = crate::time_stretch::time_stretch_interleaved(
            &segment,
            2,
            out_rate,
            target_frames,
            crate::time_stretch::resolved_external_stretch_algorithm(),
        );
    }

    // Loop（循环源）：整文件回绕已在片段构建阶段完成（见上方
    // build_loop_tiled_segment）—— segment 天然覆盖整条 clip 的消费量，
    // 参数线阶段按绝对帧读取当前曲线即可，无需额外平铺。

    if cancel() {
        return Err(CLIP_RENDER_CANCELLED_ERR.to_string());
    }

    let clip_start_sec = clip.start_sec.max(0.0);
    let seg_start_sec = clip_start_sec + pre_silence_sec;
    let clip_timeline_frames = (clip.length_sec.max(0.0) * out_rate as f64)
        .round()
        .max(1.0) as usize;
    let clip_stereo_len = clip_timeline_frames * 2;

    let clip_root = timeline.resolve_root_track_id(&clip.track_id);
    let root_params = clip_root
        .as_ref()
        .and_then(|root| timeline.params_by_root_track.get(root));
    // 气声（HNSEP 分离 + noise stem）只由 NSF-HiGAN 渲染器消费：快照混音
    // （renderer_id == "nsf_hifigan_onnx" 才挂 breath_curve）与
    // track_requests_extra_processing 均按渲染器种类门控。轨道切换算法
    // （如 HiFiGAN → WORLD）不会清空 extra_params，这里若不门控，残留的
    // breath_enabled 会让 WORLD/vslib 渲染白跑一次 HNSEP 推理 —— 其 noise
    // stem 在混音侧永远不会被使用（World 声码器本身也不消费气声参数）。
    //
    // 判据的唯一实现见 `clip_breath_active`：导出侧的渲染缓存复用门禁共用它，
    // 两处必须同口径（漏判会让导出把"谐波 + 独立噪声 stem"的缓存产物当成品复用）。
    let breath_enabled = crate::pitch_editing::clip_breath_active(timeline, clip);
    let frame_period_ms = root_params
        .map(|entry| entry.frame_period_ms.max(0.1))
        .unwrap_or(5.0);
    let curve_len = (((clip_start_sec + clip.length_sec.max(0.0)) * 1000.0) / frame_period_ms)
        .ceil()
        .max(0.0) as usize
        + 2;

    let render_variant = |clip_variant: &crate::state::Clip| -> Result<Vec<f32>, String> {
        let mut rendered = segment.clone();
        if debug {
            log::warn!(
                "[render] stage=processor_begin clip_id={} elapsed_ms={}",
                clip_variant.id,
                stage_started.elapsed().as_millis()
            );
        }
        match crate::pitch_editing::maybe_apply_pitch_edit_to_clip_segment(
            timeline,
            clip_variant,
            clip_start_sec,
            seg_start_sec,
            out_rate,
            &mut rendered,
        ) {
            Ok(crate::pitch_editing::PitchEditApplication::Applied) => {
                if debug {
                    log::warn!(
                        "render_single_clip: pitch_edit applied to clip_id={}",
                        clip_variant.id
                    );
                }
            }
            Ok(crate::pitch_editing::PitchEditApplication::NotNeeded) => {}
            Ok(crate::pitch_editing::PitchEditApplication::Pending { reason }) => {
                return Err(format!(
                    "pitch analysis pending for clip_id={}: {reason}",
                    clip_variant.id
                ));
            }
            Ok(crate::pitch_editing::PitchEditApplication::Unavailable { reason }) => {
                return Err(format!(
                    "pitch processor unavailable for clip_id={}: {reason}",
                    clip_variant.id
                ));
            }
            Err(e) => {
                // ★ 处理器失败绝不能降级为"未处理的原始音频"：旧实现只打日志，
                // 于是 rendered 保持 source 原始内容，随后被当作渲染结果写入
                // 缓存并播放 —— 用户听到"完全没有任何算法参数的音频"，且该错误
                // 结果会被长期缓存。这里返回错误：本次 Clip 渲染失败、不写缓存，
                // 传输层继续原地等待，后续请求会重试（会话恢复后即成功）。
                return Err(format!(
                    "pitch processor failed for clip_id={}: {e}",
                    clip_variant.id
                ));
            }
        }

        if pre_silence_sec > 1e-6 {
            let pre_frames = (pre_silence_sec * out_rate as f64).round().max(0.0) as usize;
            let mut with_silence = vec![0.0f32; pre_frames * 2];
            with_silence.extend_from_slice(&rendered);
            rendered = with_silence;
        }

        // Loop（循环源）：平铺已提前到参数线阶段之前完成（见上方），
        // 此处的输入已经覆盖整条 clip，只需对齐长度。
        //
        // 【为什么不是裸 truncate / resize】声码器返回的帧数与
        // `length_sec × sr` 存在舍入差，裸 `truncate` 会在**非过零点**切断，
        // 裸 `resize(0.0)` 会让内容末端直接接上数字静音 —— 两者都是台阶（咔哒），
        // 且每个 clip 边界都会发生。复用内核唯一的收尾实现：先在边界前做
        // ~5ms 线性收尾，让切点落在 ≈0 上。
        let ramp = ((0.005 * out_rate as f64).round() as usize).max(2) * 2;
        crate::seam::smooth_tail_then_align(&mut rendered, clip_stereo_len, ramp);

        Ok(rendered)
    };

    if !breath_enabled {
        if cancel() {
            return Err(CLIP_RENDER_CANCELLED_ERR.to_string());
        }
        return Ok(RenderedClipOutput {
            rendered_stereo: render_variant(clip)?,
            breath_noise_stereo: None,
        });
    }

    let mut merged_extra_params = root_params
        .map(|entry| entry.extra_params.clone())
        .unwrap_or_default();
    if let Some(extra_params) = clip.extra_params.as_ref() {
        merged_extra_params.extend(extra_params.clone());
    }
    merged_extra_params.insert("breath_enabled".to_string(), 1.0);

    let mut merged_extra_curves = root_params
        .map(|entry| entry.extra_curves.clone())
        .unwrap_or_default();
    if let Some(extra_curves) = clip.extra_curves.as_ref() {
        merged_extra_curves.extend(extra_curves.clone());
    }

    // ── 构造 BreathNoiseCache key（显式排除 formant_shift_cents）──
    let breath_noise_cache_key = {
        let clip_root = timeline.resolve_root_track_id(&clip.track_id);
        let entry = clip_root
            .as_ref()
            .and_then(|root| timeline.params_by_root_track.get(root));
        let track = clip_root
            .as_ref()
            .and_then(|root| timeline.tracks.iter().find(|t| &t.id == root));
        match (entry, track) {
            (Some(entry), Some(track)) => {
                let kind =
                    crate::state::SynthPipelineKind::from_track_algo(&track.pitch_analysis_algo);
                let renderer_id = crate::renderer::get_renderer(kind).id();
                // 逐 clip 的窗口内音阶签名（只有子轨度数差依赖它；其余 clip 为空串）。
                let scale_signature = crate::render_key::clip_scale_signature(timeline, clip);
                let hash_input = crate::render_key::build_rendered_hash_input(
                    clip,
                    entry,
                    renderer_id,
                    out_rate,
                    None,
                    track.compose_enabled,
                    scale_signature,
                );
                let param_hash = crate::synth_clip_cache::compute_breath_noise_hash(&hash_input);
                Some(crate::synth_clip_cache::BreathNoiseCacheKey {
                    clip_id: clip.id.clone(),
                    param_hash,
                })
            }
            _ => None,
        }
    };

    // ── 尝试从 BreathNoiseCache 中命中已有的 noise stem ──────────────────
    //
    // 长度安全：缓存的 noise 是按"上次渲染时的 timeline 长度（含 playback_rate）"
    // 生成的。理论上 BreathNoiseCacheKey 已通过 `start_frame/end_frame/playback_rate`
    // 区分不同长度，但在拉伸时序竞态、参数 round-trip 等极端场景下，仍可能拿到
    // 与当前 harmonic_only 长度不一致的旧 noise。若直接复用并按 `min(...)`
    // 截短 harmonic_only, 会把当前帧的尾部 PCM 截掉, 导致开启气声后拉伸时
    // clip 后半段静音 (Bug 修复, 2026-06-30)。
    //
    // 因此命中时必须验证长度严格一致；不一致则视为未命中, 走完整的双 render
    // miss 路径重新生成 noise。
    let cached_noise = breath_noise_cache_key.as_ref().and_then(|key| {
        {
            let mut cache = crate::synth_clip_cache::global_breath_noise_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(key) {
                return Some(entry.noise_stereo.clone());
            }
        }
        // 【持久化缓存读回】独立噪声 stem：内存未命中时回退磁盘（渲染线程内）。
        // 命中即回填内存缓存，省掉一次 HNSEP 分离推理。
        if !crate::render_cache::enabled() {
            return None;
        }
        let loaded = crate::render_cache::load_noise(key, out_rate)?;
        let noise = loaded.noise_stereo.clone();
        {
            let mut cache = crate::synth_clip_cache::global_breath_noise_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache.insert(key.clone(), loaded);
        }
        Some(noise)
    });

    if let Some(cached_noise_arc) = cached_noise {
        // BreathNoiseCache 命中：仅需渲染 harmonic_only（1 次 HNSEP + 1 次 HiFiGAN），
        // noise stem 直接复用缓存。
        if debug {
            log::warn!(
                "render_single_clip: breath_noise_cache HIT for clip_id={}, skipping second render_variant",
                clip.id
            );
        }

        let mut harmonic_only_clip = clip.clone();
        let mut harmonic_curves = merged_extra_curves.clone();
        harmonic_curves.insert("breath_gain".to_string(), vec![0.0; curve_len]);
        harmonic_only_clip.extra_params = Some(merged_extra_params.clone());
        harmonic_only_clip.extra_curves = Some(harmonic_curves);
        if cancel() {
            return Err(CLIP_RENDER_CANCELLED_ERR.to_string());
        }
        let harmonic_only = render_variant(&harmonic_only_clip)?;

        if harmonic_only.len() == cached_noise_arc.len() {
            // 长度严格一致：放心复用缓存
            let breath_noise_stereo = cached_noise_arc.as_slice().to_vec();
            return Ok(RenderedClipOutput {
                rendered_stereo: harmonic_only,
                breath_noise_stereo: Some(breath_noise_stereo),
            });
        }

        // 长度不一致：丢弃缓存, 走完整的双 render miss 路径重新生成 noise。
        if debug {
            log::warn!(
                "render_single_clip: breath_noise_cache STALE for clip_id={} (harmonic_len={} cached_noise_len={}), \
                 invalidating and falling back to full 2-pass render",
                clip.id,
                harmonic_only.len(),
                cached_noise_arc.len()
            );
        }
        if breath_noise_cache_key.is_some() {
            let mut cache = crate::synth_clip_cache::global_breath_noise_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache.invalidate(&clip.id);
        }
        // fall through to miss path 下方
    }

    // ── BreathNoiseCache 未命中（或长度不匹配已失效）：单次 HNSEP + 单次 HiFiGAN ──
    //
    // 优化（2026-07-18）：消除双重 render_variant。
    // 旧代码：两次完整 render_variant（harmonic_only + unity_breath）→ 2x HNSEP + 2x HiFiGAN。
    // 新代码：一次 HNSEP 分离 → 一次 HiFiGAN → noise = HNSEP_noise（无需第二次 HiFiGAN）。
    //
    // 原理：unity_mix = hifigan(harmonic) + noise×1.0, harmonic_only = hifigan(harmonic) + noise×0.0
    //       → unity_mix = harmonic_only + noise_stereo
    //       → breath_noise_stereo = noise_stereo
    // 直接使用 HNSEP 的 noise 输出作为 breath_noise，省去第二次完整的 ProcessorChain + HiFiGAN。
    if debug {
        log::warn!(
            "render_single_clip: breath_noise_cache MISS for clip_id={}, optimized 1-pass render",
            clip.id
        );
    }

    // Step 1+2: 按有效声道数逐声道分离并预填 HNSEP 缓存。
    // - 等效单声道：对 (L+R)/2 下混分离一次，缓存键 channel 0 —— 与既有
    //   1-pass 优化完全一致（后续 render_variant 的链内分离命中缓存）。
    // - 真立体声：L/R 平面各自分离并预填各自声道位的缓存键（链内逐声道
    //   命中），噪声 stem 取两声道 noise 交错 —— 保证气声层也是真立体声。
    let fanout_channels = crate::channel_mode::effective_channels(
        clip.source_channels.unwrap_or(1).max(1),
        clip.take_channel_mode(),
    ) as usize;
    let noise_planes: Vec<std::sync::Arc<Vec<f32>>> = {
        if cancel() {
            return Err(CLIP_RENDER_CANCELLED_ERR.to_string());
        }
        // HNSEP 分离失败（模型缺失/推理错误）时降级为非 breath 渲染：外层已因
        // 气声跳过外部拉伸，硬错误会让整条 clip 无声等待，比"没有气声"严重得多。
        if debug {
            log::warn!(
                "[render] stage=hnsep_begin clip_id={} channels={fanout_channels} elapsed_ms={}",
                clip.id,
                stage_started.elapsed().as_millis()
            );
        }
        let extract_plane = |plane: usize| -> Vec<f32> {
            segment
                .chunks_exact(2)
                .map(|ch| ch[plane])
                .collect::<Vec<f32>>()
        };
        let mixdown_mono: Vec<f32> = segment
            .chunks_exact(2)
            .map(|ch| (ch[0] + ch[1]) * 0.5f32)
            .collect();
        let channels_mono: Vec<Vec<f32>> = if fanout_channels <= 1 {
            vec![mixdown_mono]
        } else {
            vec![extract_plane(0), extract_plane(1)]
        };
        let mut planes = Vec::with_capacity(channels_mono.len());
        for (ch_idx, ch_mono) in channels_mono.iter().enumerate() {
            let model_samples =
                ((ch_mono.len() as f64) * 44_100.0 / out_rate.max(1) as f64).ceil() as usize;
            let chunks = crate::hnsep_chunk::plan_chunks(model_samples);
            let estimated_peak_bytes = chunks
                .iter()
                .map(|chunk| {
                    crate::hnsep_resources::estimated_working_bytes(
                        chunk.input_end - chunk.input_start,
                        44_100,
                    )
                    .unwrap_or(u64::MAX)
                })
                .max()
                .unwrap_or(0);
            log::warn!(
                "[hnsep] clip_len_sec={:.3} hnsep_chunks={} estimated_peak_bytes={} clip_id={} channel={ch_idx}",
                clip.length_sec,
                chunks.len(),
                estimated_peak_bytes,
                clip.id
            );
            match crate::hnsep_onnx::infer_noise_mono(
                &clip.id,
                ch_mono,
                out_rate,
                ch_idx as u16,
                clip.source_file_fingerprint,
            ) {
                Ok(noise) => planes.push(noise),
                Err(e) => {
                    log::warn!(
                        "render_single_clip: HNSEP failed for clip_id={} channel={ch_idx}, falling back to non-breath render: {e}",
                        clip.id
                    );
                    return Ok(RenderedClipOutput {
                        rendered_stereo: render_variant(clip)?,
                        breath_noise_stereo: None,
                    });
                }
            }
        }
        planes
    };

    // Step 3: Render harmonic_only through ProcessorChain (HNSEP cache hits → HiFiGAN only)
    let mut harmonic_only_clip = clip.clone();
    let mut harmonic_curves = merged_extra_curves.clone();
    harmonic_curves.insert("breath_gain".to_string(), vec![0.0; curve_len]);
    harmonic_only_clip.extra_params = Some(merged_extra_params.clone());
    harmonic_only_clip.extra_curves = Some(harmonic_curves);
    if cancel() {
        return Err(CLIP_RENDER_CANCELLED_ERR.to_string());
    }
    let harmonic_only = render_variant(&harmonic_only_clip)?;

    // Step 4: Convert noise stem(s) to stereo, matching harmonic_only length.
    // 等效单声道 → 对齐后复制双声道；真立体声 → 两声道分别对齐后交错。
    let out_len = harmonic_only.len();
    let out_frames = out_len / 2;
    let noise_stereo: Vec<f32> = {
        // 时间拉伸若由处理器内部完成（mel 域），谐波输出是**时间轴**长度，
        // 而 HNSEP 的噪声 stem 仍是**源速率**长度。必须对齐后再转立体声；
        // 对齐必须用与谐波一致的拉伸算法 —— 线性重采样会把气声的谱包络
        // 按 1/rate 缩放（慢放变闷、快放混叠），听感即"气声没有被正确拉伸"。
        let stretch_algo = crate::time_stretch::resolved_external_stretch_algorithm();
        let aligned: Vec<Vec<f32>> = noise_planes
            .iter()
            .map(|plane| {
                crate::renderer::chain::align_noise_stem_to_len(
                    plane.as_slice(),
                    out_rate,
                    out_frames,
                    stretch_algo,
                )
            })
            .collect();
        let mut stereo = Vec::with_capacity(out_len);
        if aligned.len() <= 1 {
            // Duplicate each mono sample to L/R channels
            if let Some(aligned_mono) = aligned.first() {
                for &s in aligned_mono.iter().take(out_frames) {
                    stereo.push(s);
                    stereo.push(s);
                }
            }
        } else {
            for f in 0..out_frames {
                stereo.push(aligned[0].get(f).copied().unwrap_or(0.0));
                stereo.push(aligned[1].get(f).copied().unwrap_or(0.0));
            }
        }
        // 长度兜底（重采样在极小输入下可能少一帧）。与谐波支同样做收尾对齐 ——
        // 裸截断/补零会让气声层在一个采样点处消失或接上静音，同样是不连续。
        let ramp = ((0.005 * out_rate as f64).round() as usize).max(2) * 2;
        crate::seam::smooth_tail_then_align(&mut stereo, out_len, ramp);
        stereo
    };
    let breath_noise_stereo = noise_stereo;

    // 将 noise stem 存入 BreathNoiseCache，后续 formant 编辑时可直接复用
    if let Some(key) = breath_noise_cache_key {
        let entry = crate::synth_clip_cache::BreathNoiseCacheEntry {
            noise_stereo: std::sync::Arc::new(breath_noise_stereo.clone()),
            frames: (breath_noise_stereo.len() / 2) as u64,
            sample_rate: out_rate,
        };
        // 【持久化】噪声 stem 异步落盘：formant 变化时可跨会话复用，省一次 HNSEP。
        crate::render_cache::store_noise(&key, &entry);
        let mut cache = crate::synth_clip_cache::global_breath_noise_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache.insert(key, entry);
    }

    Ok(RenderedClipOutput {
        rendered_stereo: harmonic_only,
        breath_noise_stereo: Some(breath_noise_stereo),
    })
}
