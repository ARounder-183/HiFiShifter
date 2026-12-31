//! Bounded offline phrase preview mixdown and deterministic acoustic QA metrics (`hfs_render_preview`).
//!
//! Enables multimodal and verification Agents to render a <= 30s time window (optionally
//! isolating specific tracks without mutating the live project), inspect objective audio
//! metrics (peak/RMS dBFS, clipping, dropouts, clip-boundary clicks), and listen to the
//! result from local `.wav` files. Preview output is always written atomically to local
//! WAV files with a manifest; no base64/inline audio is ever returned.

use super::{
    draft::{self, Failure},
    path_safety,
    workspace::{self, PreviewJob},
};
use crate::control::{McpControl, McpSession};
use crate::host::EditorHost;
use hifishifter_kernel::state::TimelineState;
use hifishifter_mcp::{
    AuditionVersionRole, ComparePreviewRequest, RenderPreviewRequest, MAX_COMPARE_GROUPS,
    MAX_COMPARE_TOTAL_PCM_BYTES, MAX_EXPORT_PCM_BYTES,
};
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    fs,
    io::BufWriter,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub const MAX_PREVIEW_DURATION_SEC: f64 = 30.0;
pub const REEL_GAP_MS: u64 = 250;
pub const PREVIEW_MANIFEST_SCHEMA: &str = "hfs-preview-manifest-v1";

pub fn execute_render_preview(
    state: &dyn EditorHost,
    session: &McpSession,
    control: &McpControl,
    snapshot: &TimelineState,
    revision: &str,
    request: RenderPreviewRequest,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new("MCP_CANCELLED", "preview cancelled"));
    }
    let started = Instant::now();
    check_expected_revision(request.expected_revision.as_deref(), revision)?;
    draft::finite(request.start_sec, 0.0, 86400.0, "start_sec")?;
    draft::finite(request.end_sec, 0.0, 86400.0, "end_sec")?;
    let span = request.end_sec - request.start_sec;
    if span <= 0.0 || span > MAX_PREVIEW_DURATION_SEC {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            format!(
                "preview window (end_sec - start_sec) must be in (0, {MAX_PREVIEW_DURATION_SEC}] seconds"
            ),
        ));
    }
    let sample_rate = request.sample_rate.unwrap_or(44_100);
    if !(8_000..=96_000).contains(&sample_rate) {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "sample_rate must be in 8000..=96000",
        ));
    }
    if request.workspace.is_some() && request.output_wav_path.is_some() {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "workspace and output_wav_path are mutually exclusive",
        ));
    }
    let mut warnings: Vec<Value> = Vec::new();
    if request.include_audio == Some(true) {
        warnings.push(crate::render_guard::warning(
            "INCLUDE_AUDIO_IGNORED_LOCAL_FILES_ONLY",
            json!({}),
        ));
    }
    let explicit_output = request
        .output_wav_path
        .as_deref()
        .map(|raw| {
            validate_output_wav_path(raw)?;
            path_safety::ensure_allowed_output(
                state,
                control,
                raw,
                "output_wav_path",
                request.overwrite == Some(true),
            )
        })
        .transpose()?;
    ensure_pcm_budget(
        request.start_sec,
        request.end_sec,
        sample_rate,
        "render_preview",
    )?;
    let apply_pitch_edit = request.apply_pitch_edit.unwrap_or(true);

    let mut preview_tl = snapshot.clone();

    let (effective_track_ids, excluded_tracks) = match &request.track_selection {
        Some(_) => {
            let (ids, excluded) = resolve_track_selection(
                snapshot,
                request.track_ids.as_deref().unwrap_or_default(),
                request.track_selection.as_ref(),
            )?;
            (Some(ids), excluded)
        }
        None => (request.track_ids.clone(), Vec::new()),
    };

    if let Some(filter_ids) = &effective_track_ids {
        if filter_ids.is_empty() {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "track_ids must be non-empty when provided (omit to mix all active tracks)",
            ));
        }
        let mut keep = HashSet::new();
        for id in filter_ids {
            if !preview_tl.tracks.iter().any(|t| t.id == *id) {
                return Err(Failure::new("TRACK_NOT_FOUND", id.clone()));
            }
            keep.insert(id.clone());
            // Include child tracks when a root/parent track is requested.
            for t in &preview_tl.tracks {
                if preview_tl.resolve_root_track_id(&t.id).as_deref() == Some(id.as_str()) {
                    keep.insert(t.id.clone());
                }
            }
            // Keep ancestor chain unmuted so root-track mix routing remains intact.
            let mut cur = preview_tl
                .tracks
                .iter()
                .find(|t| t.id == *id)
                .and_then(|t| t.parent_id.clone());
            while let Some(pid) = cur {
                keep.insert(pid.clone());
                cur = preview_tl
                    .tracks
                    .iter()
                    .find(|t| t.id == pid)
                    .and_then(|t| t.parent_id.clone());
            }
        }
        for track in &mut preview_tl.tracks {
            track.solo = false;
            track.muted = !keep.contains(&track.id);
        }
        // If only a specific child track was requested, mute sibling clips outside `filter_ids`
        // unless its root track itself was explicitly requested.
        let requested_exact: HashSet<&str> = filter_ids.iter().map(String::as_str).collect();
        let any_root_requested = filter_ids.iter().any(|id| {
            preview_tl
                .tracks
                .iter()
                .any(|t| t.id == *id && t.parent_id.is_none())
        });
        if !any_root_requested {
            for clip in &mut preview_tl.clips {
                if !requested_exact.contains(clip.track_id.as_str()) {
                    clip.muted = true;
                }
            }
        }
    }

    let mut participating_tracks: Vec<String> = preview_tl
        .tracks
        .iter()
        .filter(|track| !track.muted)
        .map(|track| track.id.clone())
        .collect();
    participating_tracks.sort();
    let participating_track_details = participating_track_details(snapshot, &participating_tracks);

    if apply_pitch_edit {
        crate::render_guard::require_render_ready(
            &preview_tl,
            Some((request.start_sec, request.end_sec)),
        )?;
    }

    let boundary_times = collect_window_boundaries(&preview_tl, request.start_sec, request.end_sec);
    let cache_stats = Arc::new(crate::mixdown::MixdownCacheStats::default());
    let opts = crate::mixdown::MixdownOptions {
        sample_rate,
        start_sec: request.start_sec,
        end_sec: Some(request.end_sec),
        stretch: crate::time_stretch::resolved_external_stretch_algorithm(),
        apply_pitch_edit,
        output: crate::encode::OutputSpec::wav_32f(),
        quality_preset: crate::mixdown::QualityPreset::Realtime,
        cancel_flag: cancel.cloned(),
        progress: None,
        gain_scope: hifishifter_kernel::gain::GainScope::AppOwned,
        cache_stats: Some(cache_stats.clone()),
    };

    let mixdown = crate::mixdown::render_mixdown_interleaved_detailed(&preview_tl, opts)
        .map_err(|e| Failure::new("PREVIEW_RENDER_FAILED", e))?;
    let out_rate = mixdown.sample_rate;
    let out_channels = mixdown.channels;
    let duration_sec = mixdown.duration_sec;
    let mut interleaved = mixdown.samples;
    let pitch_edit_application = mixdown.pitch_edit_application;

    let mut midi_monitor_included = false;
    let mut midi_monitor_clip_ids: Vec<String> = Vec::new();
    if request.include_midi_monitor == Some(true) {
        let schedule =
            hifishifter_kernel::midi_preview::MidiPreviewSchedule::from_timeline(&preview_tl);
        if !schedule.is_empty() {
            let frames = interleaved.len() / out_channels.max(1) as usize;
            let mut scratch = vec![0.0f32; frames.saturating_mul(2)];
            let start_frame = (request.start_sec.max(0.0) * out_rate as f64).round() as u64;
            let end_frame = start_frame.saturating_add(frames as u64);
            hifishifter_kernel::midi_preview::mix_into_interleaved(
                &mut scratch,
                &schedule,
                start_frame,
                end_frame,
                out_rate,
            );
            if out_channels == 2 {
                for (target, sample) in interleaved.iter_mut().zip(scratch) {
                    *target += sample;
                }
            } else if out_channels == 1 {
                for (index, target) in interleaved.iter_mut().enumerate() {
                    let left = scratch.get(index * 2).copied().unwrap_or(0.0);
                    let right = scratch.get(index * 2 + 1).copied().unwrap_or(0.0);
                    *target += (left + right) * 0.5;
                }
            }
            midi_monitor_included = true;
            midi_monitor_clip_ids = schedule
                .clips
                .iter()
                .map(|clip| clip.clip_id.clone())
                .collect();
        }
    }

    let metrics = compute_acoustic_metrics(
        &interleaved,
        out_rate,
        out_channels,
        request.start_sec,
        &boundary_times,
    );
    let mut output_warnings = crate::render_guard::output_warnings(
        &pitch_edit_application,
        metrics["peak_linear"].as_f64().unwrap_or(0.0),
        metrics["clipped_samples"].as_u64().unwrap_or(0),
    );
    output_warnings.extend(warnings);
    let warnings = output_warnings;

    let (reused, stored) = cache_stats.snapshot();
    let mut job: Option<PreviewJob> = if explicit_output.is_none() {
        Some(workspace::prepare_job(
            control,
            session,
            request.workspace.as_ref(),
        )?)
    } else {
        None
    };
    let target_path = match (&explicit_output, job.as_ref()) {
        (Some(path), _) => path.io().to_path_buf(),
        (None, Some(job)) => job.job_dir.join("preview.wav"),
        (None, None) => {
            return Err(Failure::new(
                "SAVE_FAILED",
                "preview output location is unavailable",
            ));
        }
    };
    let overwrite = explicit_output.is_some() && request.overwrite == Some(true);
    let written = write_wav_atomic(
        &target_path,
        &interleaved,
        out_rate,
        out_channels,
        overwrite,
    )?;

    let mut workspace_value = Value::Null;
    let mut manifest_path_value: Option<String> = None;
    if let Some(job) = job.as_mut() {
        let manifest = json!({
            "schema": PREVIEW_MANIFEST_SCHEMA,
            "version": 1,
            "kind": "render_preview",
            "revision": revision,
            "instance_id": control.instance_id,
            "request_id": job.request_id.clone(),
            "created_at_unix_ms": now_unix_ms(),
            "window": {
                "start_sec": request.start_sec,
                "end_sec": request.end_sec,
                "duration_sec": duration_sec,
                "sample_rate": out_rate,
                "channels": out_channels,
            },
            "start_sec": request.start_sec,
            "end_sec": request.end_sec,
            "sample_rate": out_rate,
            "channels": out_channels,
            "apply_pitch_edit": apply_pitch_edit,
            "include_midi_monitor": midi_monitor_included,
            "midi_monitor_clip_ids": midi_monitor_clip_ids,
            "local_file": true,
            "files": [{
                "path": workspace::path_string(&written.path),
                "bytes": written.bytes,
                "sha256": written.sha256.as_str(),
                "frames": written.frames,
                "sample_rate": out_rate,
                "channels": out_channels,
                "group_id": Value::Null,
            }],
        });
        workspace::write_json_atomic(&job.job_dir, &job.manifest_path, &manifest)?;
        job.commit();
        workspace_value = json!({
            "directory": job.directory.clone(),
            "job_dir": workspace::path_string(&job.job_dir),
            "manifest_path": workspace::path_string(&job.manifest_path),
            "request_id": job.request_id.clone(),
        });
        manifest_path_value = Some(workspace::path_string(&job.manifest_path));
    }

    Ok(json!({
        "ok": true,
        "revision": revision,
        "start_sec": request.start_sec,
        "end_sec": request.end_sec,
        "duration_sec": duration_sec,
        "render_elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
        "sample_rate": out_rate,
        "channels": out_channels,
        "apply_pitch_edit": apply_pitch_edit,
        "pitch_edit_application": pitch_edit_application,
        "include_midi_monitor": midi_monitor_included,
        "midi_monitor_clip_ids": midi_monitor_clip_ids,
        "output_wav_path": workspace::path_string(&written.path),
        "bytes_written": written.bytes,
        "sha256": written.sha256,
        "frames": written.frames,
        "sample_format": "wav_float32",
        "local_file": true,
        "manifest_path": manifest_path_value,
        "workspace": workspace_value,
        "warnings": warnings,
        "participating_tracks": participating_tracks,
        "participating_track_details": participating_track_details,
        "excluded_tracks": excluded_tracks,
        "cache_stats": { "reused_clips": reused, "stored_clips": stored },
        "metrics": metrics,
    }))
}

pub fn write_preview_wav(
    temp: &tempfile::NamedTempFile,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<(), Failure> {
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::new(BufWriter::new(temp.as_file()), spec)
        .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    for &sample in samples {
        writer
            .write_sample(if sample.is_finite() { sample } else { 0.0 })
            .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    }
    writer
        .finalize()
        .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))
}

fn check_expected_revision(expected: Option<&str>, revision: &str) -> Result<(), Failure> {
    if let Some(expected) = expected {
        if expected != revision {
            return Err(Failure::new(
                "REVISION_CONFLICT",
                format!(
                    "expected_revision '{expected}' does not match current revision '{revision}'"
                ),
            )
            .with_details(json!({
                "expected_revision": expected,
                "current_revision": revision,
            })));
        }
    }
    Ok(())
}

pub fn pcm_budget_bytes(
    start_sec: f64,
    end_sec: f64,
    sample_rate: u32,
    context: &str,
) -> Result<(u64, u64), Failure> {
    let frames = ((end_sec - start_sec).max(0.0) * sample_rate as f64).ceil();
    if !frames.is_finite() || frames > u64::MAX as f64 {
        return Err(Failure::new(
            "MCP_RESOURCE_LIMIT",
            format!("{context}: requested frame count is not representable"),
        )
        .with_details(json!({ "reason": "invalid_frame_count" })));
    }
    let frames = frames as u64;
    let requested_bytes = frames
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<f32>() as u64);
    Ok((frames, requested_bytes))
}

pub fn ensure_pcm_budget(
    start_sec: f64,
    end_sec: f64,
    sample_rate: u32,
    context: &str,
) -> Result<(u64, u64), Failure> {
    let (frames, requested_bytes) = pcm_budget_bytes(start_sec, end_sec, sample_rate, context)?;
    if requested_bytes > MAX_EXPORT_PCM_BYTES {
        return Err(Failure::new(
            "MCP_RESOURCE_LIMIT",
            format!(
                "{context}: requested PCM {requested_bytes} bytes exceeds the {MAX_EXPORT_PCM_BYTES} byte budget"
            ),
        )
        .with_details(json!({
            "reason": "render_pcm_budget_exceeded",
            "requested_frames": frames,
            "requested_bytes": requested_bytes,
            "limit_bytes": MAX_EXPORT_PCM_BYTES,
            "sample_rate": sample_rate,
            "next_action": "Shorten the window, lower the sample rate, or export in smaller sections."
        })));
    }
    Ok((frames, requested_bytes))
}

fn validate_output_wav_path(raw: &str) -> Result<PathBuf, Failure> {
    let path = Path::new(raw);
    let is_wav = path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"));
    if raw.trim().is_empty() || !path.is_absolute() || !is_wav || path.file_name().is_none() {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "output_wav_path must be an absolute .wav path",
        ));
    }
    Ok(path.to_path_buf())
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

struct WrittenWav {
    path: PathBuf,
    bytes: u64,
    sha256: String,
    frames: u64,
}

/// Write one float32 WAV through a same-directory temp file, fsync, then publish.
fn write_wav_atomic(
    target: &Path,
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    overwrite: bool,
) -> Result<WrittenWav, Failure> {
    let parent = target
        .parent()
        .ok_or_else(|| Failure::new("SAVE_FAILED", "missing parent directory"))?;
    fs::create_dir_all(parent).map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    let temp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    write_preview_wav(&temp, samples, sample_rate, channels)?;
    temp.as_file()
        .sync_all()
        .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    let mut file = temp
        .as_file()
        .try_clone()
        .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    let (bytes, sha256) = path_safety::file_length_and_sha(&mut file)?;
    if overwrite {
        temp.persist(target)
            .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    } else {
        temp.persist_noclobber(target)
            .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    }
    let channel_count = usize::from(channels.max(1));
    let frames = (samples.len() / channel_count) as u64;
    Ok(WrittenWav {
        path: target.to_path_buf(),
        bytes,
        sha256,
        frames,
    })
}

/// Remove only files created by a failed request (never rewritten user files).
struct CreatedFilesGuard {
    paths: Vec<PathBuf>,
    keep: bool,
}

impl CreatedFilesGuard {
    fn new() -> Self {
        Self {
            paths: Vec::new(),
            keep: false,
        }
    }

    fn commit(&mut self) {
        self.keep = true;
    }
}

impl Drop for CreatedFilesGuard {
    fn drop(&mut self) {
        if !self.keep {
            for path in &self.paths {
                let _ = fs::remove_file(path);
            }
        }
    }
}

/// Concatenated compare reel: groups in request order, 250 ms of silence between them.
#[cfg(test)]
pub struct ReelAssembly {
    pub samples: Vec<f32>,
    pub start_frames: Vec<u64>,
    pub gap_frames: u64,
    pub total_frames: u64,
}

fn reel_gap_frames(sample_rate: u32) -> u64 {
    (f64::from(sample_rate) * REEL_GAP_MS as f64 / 1000.0)
        .round()
        .max(0.0) as u64
}

#[cfg(test)]
pub fn assemble_reel(groups: &[&[f32]], sample_rate: u32, channels: u16) -> ReelAssembly {
    let channels = channels.max(1);
    let gap_frames = reel_gap_frames(sample_rate);
    let gap_samples = (gap_frames as usize).saturating_mul(usize::from(channels));
    let mut samples = Vec::new();
    let mut start_frames = Vec::with_capacity(groups.len());
    let mut cursor = 0u64;
    for (index, group) in groups.iter().enumerate() {
        start_frames.push(cursor);
        samples.extend_from_slice(group);
        let group_frames = (group.len() / usize::from(channels)) as u64;
        cursor += group_frames;
        if index + 1 < groups.len() {
            samples.resize(samples.len() + gap_samples, 0.0f32);
            cursor += gap_frames;
        }
    }
    ReelAssembly {
        samples,
        start_frames,
        gap_frames,
        total_frames: cursor,
    }
}

pub fn collect_window_boundaries(
    tl: &TimelineState,
    start_sec: f64,
    end_sec: f64,
) -> Vec<(String, &'static str, f64)> {
    let mut out = Vec::new();
    for clip in &tl.clips {
        if clip.muted {
            continue;
        }
        if clip.start_sec > start_sec + 0.005 && clip.start_sec < end_sec - 0.005 {
            out.push((clip.id.clone(), "clip_start", clip.start_sec));
        }
        let clip_end = clip.start_sec + clip.length_sec;
        if clip_end > start_sec + 0.005 && clip_end < end_sec - 0.005 {
            out.push((clip.id.clone(), "clip_end", clip_end));
        }
    }
    out
}

fn linear_to_dbfs(v: f64) -> f64 {
    if v <= 1e-9 {
        -180.0
    } else {
        20.0 * v.log10()
    }
}

pub fn compute_acoustic_metrics(
    interleaved: &[f32],
    sample_rate: u32,
    channels: u16,
    window_start_sec: f64,
    boundaries: &[(String, &'static str, f64)],
) -> Value {
    let ch = (channels.max(1)) as usize;
    let total_frames = interleaved.len() / ch;
    let mut peak = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut clipped_samples = 0usize;
    let mut non_finite_samples = 0usize;

    let mut mono = Vec::with_capacity(total_frames);
    for frame in interleaved.chunks_exact(ch) {
        let mut mono_acc = 0.0f64;
        for &s in frame {
            if !s.is_finite() {
                non_finite_samples += 1;
                continue;
            }
            let a = (s as f64).abs();
            if a > peak {
                peak = a;
            }
            if a > 1.0 {
                clipped_samples += 1;
            }
            sum_sq += (s as f64) * (s as f64);
            mono_acc += s as f64;
        }
        mono.push((mono_acc / ch as f64) as f32);
    }

    let rms = if !interleaved.is_empty() {
        (sum_sq / interleaved.len() as f64).sqrt()
    } else {
        0.0
    };

    // 20ms window activity & internal dropout detection (>= 40ms silent hole between active regions).
    let win_frames = ((sample_rate as usize) / 50).max(1);
    let active_thresh = 10f64.powf(-55.0 / 20.0); // -55 dBFS
    let mut win_active = Vec::new();
    for chunk in mono.chunks(win_frames) {
        let w_rms = (chunk.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
            / chunk.len().max(1) as f64)
            .sqrt();
        win_active.push(w_rms >= active_thresh);
    }
    let active_count = win_active.iter().filter(|&&a| a).count();
    let active_ratio = if win_active.is_empty() {
        0.0
    } else {
        active_count as f64 / win_active.len() as f64
    };

    let mut silent_dropouts = 0usize;
    if let (Some(first_act), Some(last_act)) = (
        win_active.iter().position(|&a| a),
        win_active.iter().rposition(|&a| a),
    ) {
        let mut run = 0usize;
        for &is_act in &win_active[first_act..=last_act] {
            if !is_act {
                run += 1;
            } else {
                if run >= 2 {
                    silent_dropouts += 1;
                }
                run = 0;
            }
        }
    }

    let radius = ((sample_rate as f64) * 0.005).round() as usize; // +-5ms click window
    let boundary_checks: Vec<Value> = boundaries
        .iter()
        .map(|(clip_id, kind, sec)| {
            let center = ((*sec - window_start_sec) * sample_rate as f64).round() as isize;
            let lo = (center - radius as isize).max(1) as usize;
            let hi = ((center + radius as isize) as usize).min(mono.len());
            let mut max_step = 0.0f64;
            if hi > lo {
                for idx in lo..hi {
                    let step = (mono[idx] as f64 - mono[idx - 1] as f64).abs();
                    if step > max_step {
                        max_step = step;
                    }
                }
            }
            json!({
                "clip_id": clip_id,
                "kind": kind,
                "position_sec": sec,
                "max_sample_step": max_step,
                "click_suspect": max_step > 0.35,
            })
        })
        .collect();

    json!({
        "peak_linear": peak,
        "peak_dbfs": linear_to_dbfs(peak),
        "rms_dbfs": linear_to_dbfs(rms),
        "clipped_samples": clipped_samples,
        "non_finite_samples": non_finite_samples,
        "active_window_ratio": active_ratio,
        "internal_silent_dropout_count": silent_dropouts,
        "boundary_checks": boundary_checks,
    })
}

/// Render one bounded preview window from a caller-owned timeline snapshot.
/// Used by `hfs_compare_preview` for each reference/existing/candidate group
/// without mutating the live project or transport.
pub struct RenderedPreviewWindow {
    pub interleaved: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_sec: f64,
    pub metrics: Value,
    pub pitch_edit_application: crate::mixdown::PitchEditApplicationReport,
}

pub fn render_preview_window(
    timeline: &TimelineState,
    start_sec: f64,
    end_sec: f64,
    sample_rate: u32,
    apply_pitch_edit: bool,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<RenderedPreviewWindow, Failure> {
    let boundary_times = collect_window_boundaries(timeline, start_sec, end_sec);
    let cache_stats = Arc::new(crate::mixdown::MixdownCacheStats::default());
    let opts = crate::mixdown::MixdownOptions {
        sample_rate,
        start_sec,
        end_sec: Some(end_sec),
        stretch: crate::time_stretch::resolved_external_stretch_algorithm(),
        apply_pitch_edit,
        output: crate::encode::OutputSpec::wav_32f(),
        quality_preset: crate::mixdown::QualityPreset::Realtime,
        cancel_flag: cancel.cloned(),
        progress: None,
        gain_scope: hifishifter_kernel::gain::GainScope::AppOwned,
        cache_stats: Some(cache_stats),
    };
    let mixdown = crate::mixdown::render_mixdown_interleaved_detailed(timeline, opts)
        .map_err(|e| Failure::new("PREVIEW_RENDER_FAILED", e))?;
    let out_rate = mixdown.sample_rate;
    let out_channels = mixdown.channels;
    let duration_sec = mixdown.duration_sec;
    let interleaved = mixdown.samples;
    let metrics = compute_acoustic_metrics(
        &interleaved,
        out_rate,
        out_channels,
        start_sec,
        &boundary_times,
    );
    Ok(RenderedPreviewWindow {
        interleaved,
        sample_rate: out_rate,
        channels: out_channels,
        duration_sec,
        metrics,
        pitch_edit_application: mixdown.pitch_edit_application,
    })
}

/// Resolve a `track_selection` policy into the concrete root track ids to
/// isolate. Returns the ids plus the excluded tracks with a stable reason.
pub fn resolve_track_selection(
    timeline: &TimelineState,
    requested: &[String],
    selection: Option<&hifishifter_mcp::TrackSelectionSpec>,
) -> Result<(Vec<String>, Vec<Value>), Failure> {
    let Some(selection) = selection else {
        if requested.is_empty() {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "track_ids must contain at least one explicit track",
            ));
        }
        return Ok((requested.to_vec(), Vec::new()));
    };
    let include_muted = selection.include_muted.unwrap_or(false);
    let gains = hifishifter_kernel::state::compute_track_output_gains(&timeline.tracks);
    let mut excluded: Vec<Value> = Vec::new();
    if selection.scope == hifishifter_mcp::TrackSelectionScope::Ids {
        if requested.is_empty() {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "track_selection.scope=ids requires a non-empty track_ids list",
            ));
        }
        let mut ids = Vec::new();
        for id in requested {
            if !timeline.tracks.iter().any(|track| track.id == *id) {
                return Err(Failure::new("TRACK_NOT_FOUND", id.clone()));
            }
            let gain = gains.get(id);
            if !include_muted && gain.is_some_and(|gain| gain.muted) {
                excluded.push(json!({ "id": id, "reason": "muted" }));
                continue;
            }
            if !include_muted && gain.is_some_and(|gain| !gain.solo_ok) {
                excluded.push(json!({ "id": id, "reason": "not_soloed" }));
                continue;
            }
            ids.push(id.clone());
        }
        return Ok((ids, excluded));
    }
    let mut roots: Vec<String> = timeline
        .tracks
        .iter()
        .filter(|track| track.parent_id.is_none())
        .filter(|track| {
            timeline.clips.iter().any(|clip| {
                timeline.resolve_root_track_id(&clip.track_id).as_deref() == Some(track.id.as_str())
            })
        })
        .map(|track| track.id.clone())
        .collect();
    roots.sort();
    // `scope: "all"` is every clip-owning root track (matching the enum and
    // the CLI `--tracks all` expansion); only `scope: "audible"` applies the
    // mute/solo filter. `include_muted` widens `audible` to the same full set.
    if selection.scope == hifishifter_mcp::TrackSelectionScope::Audible && !include_muted {
        roots.retain(|id| {
            let gain = gains.get(id);
            let audible = gain.is_some_and(|gain| !gain.muted && gain.solo_ok);
            if audible {
                true
            } else {
                excluded.push(json!({
                    "id": id,
                    "reason": if gain.is_some_and(|gain| gain.muted) { "muted" } else { "not_soloed" },
                }));
                false
            }
        });
    }
    Ok((roots, excluded))
}

/// Per-track participation details for render/export/preview results.
pub fn participating_track_details(
    timeline: &TimelineState,
    participating: &[String],
) -> Vec<Value> {
    participating
        .iter()
        .filter_map(|id| {
            let track = timeline.tracks.iter().find(|track| track.id == *id)?;
            let has_audio = timeline
                .clips
                .iter()
                .any(|clip| clip.track_id == track.id && !clip.muted && clip.length_sec > 0.0);
            Some(json!({
                "id": track.id,
                "name": track.name,
                "root_id": timeline.resolve_root_track_id(&track.id),
                "role": if track.parent_id.is_none() { "root" } else { "child" },
                "compose_enabled": track.compose_enabled,
                "muted": track.muted,
                "contributes_audio": has_audio,
            }))
        })
        .collect()
}

/// Keep only the requested track set (including children of a requested root)
/// in an offscreen preview timeline. The live project is never modified.
pub fn isolate_preview_tracks(
    timeline: &mut TimelineState,
    filter_ids: &[String],
) -> Result<Vec<String>, Failure> {
    if filter_ids.is_empty() {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "track_ids must be non-empty when provided",
        ));
    }
    let mut keep = HashSet::new();
    for id in filter_ids {
        if !timeline.tracks.iter().any(|t| t.id == *id) {
            return Err(Failure::new("TRACK_NOT_FOUND", id.clone()));
        }
        keep.insert(id.clone());
        for t in &timeline.tracks {
            if timeline.resolve_root_track_id(&t.id).as_deref() == Some(id.as_str()) {
                keep.insert(t.id.clone());
            }
        }
        let mut cur = timeline
            .tracks
            .iter()
            .find(|t| t.id == *id)
            .and_then(|t| t.parent_id.clone());
        while let Some(pid) = cur {
            keep.insert(pid.clone());
            cur = timeline
                .tracks
                .iter()
                .find(|t| t.id == pid)
                .and_then(|t| t.parent_id.clone());
        }
    }
    for track in &mut timeline.tracks {
        track.solo = false;
        track.muted = !keep.contains(&track.id);
    }
    let requested_exact: HashSet<&str> = filter_ids.iter().map(String::as_str).collect();
    let any_root_requested = filter_ids.iter().any(|id| {
        timeline
            .tracks
            .iter()
            .any(|t| t.id == *id && t.parent_id.is_none())
    });
    if !any_root_requested {
        for clip in &mut timeline.clips {
            if !requested_exact.contains(clip.track_id.as_str()) {
                clip.muted = true;
            }
        }
    }
    let mut out: Vec<String> = timeline
        .tracks
        .iter()
        .filter(|t| !t.muted)
        .map(|t| t.id.clone())
        .collect();
    out.sort();
    Ok(out)
}

/// Render reference/existing/candidate groups against one frozen project
/// snapshot. `apply_plan` lets the caller project a stored syllable plan onto
/// a cloned timeline without touching the live project.
struct StreamingReelWriter {
    temp: tempfile::NamedTempFile,
    writer: Option<hound::WavWriter<BufWriter<fs::File>>>,
    sample_rate: u32,
    channels: u16,
    gap_frames: u64,
    total_frames: u64,
    groups_written: usize,
    start_frames: Vec<u64>,
}

impl StreamingReelWriter {
    fn new(job_dir: &Path, sample_rate: u32, channels: u16) -> Result<Self, Failure> {
        let temp = tempfile::NamedTempFile::new_in(job_dir)
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        let file = temp
            .as_file()
            .try_clone()
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        let spec = hound::WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let writer = hound::WavWriter::new(BufWriter::new(file), spec)
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        Ok(Self {
            temp,
            writer: Some(writer),
            sample_rate,
            channels: channels.max(1),
            gap_frames: reel_gap_frames(sample_rate),
            total_frames: 0,
            groups_written: 0,
            start_frames: Vec::new(),
        })
    }

    fn push_group(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
        channels: u16,
    ) -> Result<u64, Failure> {
        if sample_rate != self.sample_rate || channels != self.channels {
            return Err(Failure::new(
                "PREVIEW_RENDER_FAILED",
                "compare groups rendered with different sample rates or channels; cannot build reel",
            ));
        }
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| Failure::new("SAVE_FAILED", "reel writer already finished"))?;
        if self.groups_written > 0 {
            let zeros = self.gap_frames.saturating_mul(u64::from(self.channels));
            for _ in 0..zeros {
                writer
                    .write_sample(0.0f32)
                    .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
            }
            self.total_frames = self.total_frames.saturating_add(self.gap_frames);
        }
        let start = self.total_frames;
        self.start_frames.push(start);
        let frames = (samples.len() / usize::from(self.channels)) as u64;
        for &sample in samples {
            writer
                .write_sample(if sample.is_finite() { sample } else { 0.0 })
                .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        }
        self.total_frames = self.total_frames.saturating_add(frames);
        self.groups_written += 1;
        Ok(start)
    }

    fn finish(mut self, target: &Path) -> Result<WrittenWav, Failure> {
        let writer = self
            .writer
            .take()
            .ok_or_else(|| Failure::new("SAVE_FAILED", "reel writer missing"))?;
        writer
            .finalize()
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        self.temp
            .as_file()
            .sync_all()
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        let mut file = self
            .temp
            .as_file()
            .try_clone()
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        let (bytes, sha256) = path_safety::file_length_and_sha(&mut file)?;
        let frames = self.total_frames;
        self.temp
            .persist(target)
            .map_err(|error| Failure::new("SAVE_FAILED", error.error.to_string()))?;
        Ok(WrittenWav {
            path: target.to_path_buf(),
            bytes,
            sha256,
            frames,
        })
    }
}

/// Role label used in an audition packet. Explicit group roles win; otherwise
/// the conventional group ids (reference / existing / candidate) are accepted.
fn audition_role_for(request: &ComparePreviewRequest, group_id: &str) -> &'static str {
    if let Some(group) = request
        .groups
        .iter()
        .find(|group| group.group_id == group_id)
    {
        if let Some(role) = group.role {
            return match role {
                AuditionVersionRole::Reference => "reference",
                AuditionVersionRole::Existing => "existing",
                AuditionVersionRole::Candidate => "candidate",
            };
        }
    }
    match group_id {
        "reference" => "reference",
        "existing" => "existing",
        "candidate" => "candidate",
        _ => "other",
    }
}

#[allow(clippy::too_many_arguments)]
fn audition_packet_value(
    request: &ComparePreviewRequest,
    groups: &[Value],
    revision: &str,
    start_sec: f64,
    end_sec: f64,
    sample_rate: u32,
    channels: u16,
    loudness_match: bool,
) -> Value {
    let versions: Vec<Value> = groups
        .iter()
        .map(|group| {
            let group_id = group
                .get("group_id")
                .and_then(Value::as_str)
                .unwrap_or_default();
            json!({
                "group_id": group_id,
                "role": audition_role_for(request, group_id),
                "label": group.get("label").cloned().unwrap_or(Value::Null),
                "plan_id": group.get("plan_id").cloned().unwrap_or(Value::Null),
                "track_ids": group.get("track_ids").cloned().unwrap_or_else(|| json!([])),
                "path": group.get("path").cloned().unwrap_or(Value::Null),
                "sha256": group.get("sha256").cloned().unwrap_or(Value::Null),
                "bytes": group.get("bytes").cloned().unwrap_or(Value::Null),
                "frames": group.get("frames").cloned().unwrap_or(Value::Null),
                "duration_sec": group.get("duration_sec").cloned().unwrap_or(Value::Null),
                "raw_metrics": group.get("raw_metrics").cloned().unwrap_or(Value::Null),
                "loudness_match": group.get("loudness_match").cloned().unwrap_or(Value::Null),
                "pitch_edit_application": group.get("pitch_edit_application").cloned().unwrap_or(Value::Null),
                "reel_start_frame": group.get("reel_start_frame").cloned().unwrap_or(Value::Null),
                "warnings": group.get("warnings").cloned().unwrap_or_else(|| json!([]))
            })
        })
        .collect();

    let context = request.audition_packet.as_ref();
    let heard_ids: Vec<String> = context
        .and_then(|packet| packet.heard_group_ids.clone())
        .unwrap_or_default();
    let needs_human_ids: Vec<String> = context
        .and_then(|packet| packet.needs_human_group_ids.clone())
        .unwrap_or_else(|| {
            groups
                .iter()
                .filter_map(|group| {
                    group
                        .get("group_id")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .filter(|group_id| !heard_ids.iter().any(|heard| heard == group_id))
                .collect()
        });
    let heard_by_agent = context
        .and_then(|packet| packet.heard_by_agent)
        .unwrap_or(!heard_ids.is_empty());

    json!({
        "schema": hifishifter_mcp::AUDITION_PACKET_SCHEMA,
        "revision": revision,
        "snapshot": {
            "same_snapshot": true,
            "same_time_origin": true,
            "time_origin_sec": start_sec
        },
        "window": {
            "start_sec": start_sec,
            "end_sec": end_sec,
            "requested_start_sec": request.start_sec,
            "requested_end_sec": request.end_sec,
            "padding_before_sec": request.padding_before_sec.unwrap_or(0.0),
            "padding_after_sec": request.padding_after_sec.unwrap_or(0.0)
        },
        "sample_rate": sample_rate,
        "channels": channels,
        "loudness_match": loudness_match,
        "local_file_only": true,
        "versions": versions,
        "change_summary": context.and_then(|packet| packet.change_summary.clone()),
        "unchanged": context.map(|packet| packet.unchanged.clone()).unwrap_or_default(),
        "heard_by_agent": heard_by_agent,
        "heard_group_ids": heard_ids,
        "needs_human_group_ids": needs_human_ids,
        "agent_report_only": true,
        "notes": context.and_then(|packet| packet.notes.clone())
    })
}

/// Render reference/existing/candidate groups against one frozen project
/// snapshot. PCM for each group is written and released before the next group
/// is rendered; the optional reel is streamed directly to disk.
#[allow(clippy::too_many_arguments)]
pub fn execute_compare_preview_with_plan<F>(
    state: &dyn EditorHost,
    session: &McpSession,
    control: &McpControl,
    snapshot: &TimelineState,
    revision: &str,
    request: ComparePreviewRequest,
    cancel: Option<&Arc<AtomicBool>>,
    mut apply_plan: F,
) -> Result<Value, Failure>
where
    F: FnMut(&str) -> Result<TimelineState, Failure>,
{
    check_expected_revision(request.expected_revision.as_deref(), revision)?;
    draft::finite(request.start_sec, 0.0, 86400.0, "start_sec")?;
    draft::finite(request.end_sec, 0.0, 86400.0, "end_sec")?;
    let padding_before = request.padding_before_sec.unwrap_or(0.0);
    let padding_after = request.padding_after_sec.unwrap_or(0.0);
    for (value, name) in [
        (padding_before, "padding_before_sec"),
        (padding_after, "padding_after_sec"),
    ] {
        if !value.is_finite() || !(0.0..=30.0).contains(&value) {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                format!("{name} must be finite and in [0, 30]"),
            ));
        }
    }
    let start_sec = (request.start_sec - padding_before).max(0.0);
    let end_sec = request.end_sec + padding_after;
    let span = end_sec - start_sec;
    if !(span > 0.0 && span <= MAX_PREVIEW_DURATION_SEC) {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            format!(
                "compare window (including padding) must be in (0, {MAX_PREVIEW_DURATION_SEC}] seconds"
            ),
        ));
    }
    let sample_rate = request.sample_rate.unwrap_or(44_100);
    if !(8_000..=96_000).contains(&sample_rate) {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "sample_rate must be in 8000..=96000",
        ));
    }
    if request.workspace.is_some() && request.output_wav_path.is_some() {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "workspace and output_wav_path are mutually exclusive",
        ));
    }
    let mut warnings: Vec<Value> = Vec::new();
    if request.include_audio == Some(true) {
        warnings.push(crate::render_guard::warning(
            "INCLUDE_AUDIO_IGNORED_LOCAL_FILES_ONLY",
            json!({}),
        ));
    }

    let base_tl = snapshot.clone();
    type CompareGroupSpec = (String, Option<String>, Option<Vec<String>>, Option<String>);
    let mut specs: Vec<CompareGroupSpec> = Vec::new();
    for group in &request.groups {
        specs.push((
            group.group_id.clone(),
            group.label.clone(),
            group.track_ids.clone(),
            group.plan_id.clone(),
        ));
    }
    if specs.is_empty() {
        if let Some(ids) = &request.reference_track_ids {
            specs.push((
                "reference".into(),
                Some("reference".into()),
                Some(ids.clone()),
                None,
            ));
        }
        if let Some(ids) = &request.existing_track_ids {
            specs.push((
                "existing".into(),
                Some("existing".into()),
                Some(ids.clone()),
                None,
            ));
        }
        if let Some(plan_id) = &request.plan_id {
            specs.push((
                "candidate".into(),
                Some("candidate".into()),
                None,
                Some(plan_id.clone()),
            ));
        }
        if specs.is_empty() {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "provide groups, reference/existing track IDs, or plan_id",
            ));
        }
    }
    if specs.len() > MAX_COMPARE_GROUPS {
        return Err(Failure::new(
            "MCP_RESOURCE_LIMIT",
            format!(
                "compare groups count {} exceeds the {MAX_COMPARE_GROUPS} group budget",
                specs.len()
            ),
        )
        .with_details(json!({
            "reason": "compare_group_budget_exceeded",
            "requested_groups": specs.len(),
            "limit_groups": MAX_COMPARE_GROUPS
        })));
    }
    let (frames, group_bytes) =
        ensure_pcm_budget(start_sec, end_sec, sample_rate, "compare_preview")?;
    let requested_total = group_bytes.saturating_mul(specs.len() as u64);
    if requested_total > MAX_COMPARE_TOTAL_PCM_BYTES {
        return Err(Failure::new(
            "MCP_RESOURCE_LIMIT",
            format!(
                "compare preview total PCM {requested_total} bytes exceeds the {MAX_COMPARE_TOTAL_PCM_BYTES} byte budget"
            ),
        )
        .with_details(json!({
            "reason": "compare_total_pcm_budget_exceeded",
            "requested_groups": specs.len(),
            "requested_frames_per_group": frames,
            "requested_bytes": requested_total,
            "limit_bytes": MAX_COMPARE_TOTAL_PCM_BYTES
        })));
    }

    let mut seen_group_ids = HashSet::new();
    for (group_id, ..) in &specs {
        if group_id.trim().is_empty() {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "group_id must be non-empty",
            ));
        }
        if !seen_group_ids.insert(group_id.clone()) {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                format!("duplicate group_id '{group_id}'"),
            ));
        }
    }
    if let Some(packet) = &request.audition_packet {
        if packet
            .change_summary
            .as_deref()
            .is_some_and(|text| text.len() > 4096)
        {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "audition_packet.change_summary must be at most 4096 bytes",
            ));
        }
        if packet
            .notes
            .as_deref()
            .is_some_and(|text| text.len() > 4096)
        {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "audition_packet.notes must be at most 4096 bytes",
            ));
        }
        for (field, ids) in [
            ("heard_group_ids", &packet.heard_group_ids),
            ("needs_human_group_ids", &packet.needs_human_group_ids),
        ] {
            let Some(ids) = ids else { continue };
            if ids.len() > MAX_COMPARE_GROUPS {
                return Err(Failure::new(
                    "INVALID_ARGUMENT",
                    format!("audition_packet.{field} lists more groups than the compare budget"),
                ));
            }
            for id in ids {
                if !seen_group_ids.contains(id) {
                    let mut available_group_ids: Vec<String> =
                        seen_group_ids.iter().cloned().collect();
                    available_group_ids.sort();
                    return Err(Failure::new(
                        "INVALID_ARGUMENT",
                        format!("audition_packet.{field} names unknown group_id '{id}'"),
                    )
                    .with_details(json!({
                        "reason": "audition_group_unknown",
                        "field": field,
                        "group_id": id,
                        "available_group_ids": available_group_ids
                    })));
                }
            }
        }
    }

    // Preflight every group before creating output files. The plan projection
    // is read-only, so checking here cannot consume a stored plan.
    for spec in &specs {
        let mut group_tl = match spec.3.as_deref() {
            Some(plan_id) => apply_plan(plan_id)?,
            None => base_tl.clone(),
        };
        if let Some(ids) = spec.2.as_deref() {
            isolate_preview_tracks(&mut group_tl, ids)?;
        }
        crate::render_guard::require_render_ready(&group_tl, Some((start_sec, end_sec)))?;
    }

    let overwrite = request.overwrite == Some(true);
    let explicit_output = request
        .output_wav_path
        .as_deref()
        .map(|raw| {
            validate_output_wav_path(raw)?;
            path_safety::ensure_allowed_output(state, control, raw, "output_wav_path", overwrite)
        })
        .transpose()?;
    let mut explicit_targets: Option<Vec<PathBuf>> = None;
    if let Some(base_path) = &explicit_output {
        let targets = if specs.len() == 1 {
            vec![base_path.io().to_path_buf()]
        } else {
            let parent = base_path
                .io()
                .parent()
                .ok_or_else(|| Failure::new("SAVE_FAILED", "missing parent directory"))?;
            let stem = base_path
                .io()
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or_else(|| {
                    Failure::new(
                        "INVALID_ARGUMENT",
                        "output_wav_path must have a .wav file name",
                    )
                })?;
            let mut targets = Vec::with_capacity(specs.len());
            for (group_id, ..) in &specs {
                let safe = workspace::sanitize_component(
                    group_id,
                    "group",
                    workspace::MAX_COMPONENT_CHARS,
                );
                targets.push(parent.join(format!("{stem}__{safe}.wav")));
            }
            targets
        };
        let mut seen_targets = HashSet::new();
        for target in &targets {
            let key = workspace::path_string(target).to_lowercase();
            if !seen_targets.insert(key) {
                return Err(Failure::new(
                    "INVALID_ARGUMENT",
                    format!(
                        "group IDs map to the same output file '{}'",
                        target.display()
                    ),
                ));
            }
            path_safety::ensure_allowed_output(
                state,
                control,
                &path_safety::path_string(target),
                "output_wav_path",
                overwrite,
            )?;
        }
        explicit_targets = Some(targets);
    }

    let mut job: Option<PreviewJob> = if explicit_targets.is_none() {
        Some(workspace::prepare_job(
            control,
            session,
            request.workspace.as_ref(),
        )?)
    } else {
        None
    };
    let targets: Vec<PathBuf> = match (&explicit_targets, job.as_ref()) {
        (Some(targets), _) => targets.clone(),
        (None, Some(job)) => (0..specs.len())
            .map(|index| job.job_dir.join(format!("{:02}.wav", index + 1)))
            .collect(),
        (None, None) => {
            return Err(Failure::new(
                "SAVE_FAILED",
                "preview output location is unavailable",
            ));
        }
    };
    let reel_requested = job.as_ref().is_some_and(|job| job.reel);

    let mut render_spec = |spec: &(String, Option<String>, Option<Vec<String>>, Option<String>)|
     -> Result<(Vec<String>, RenderedPreviewWindow), Failure> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(Failure::new("MCP_CANCELLED", "compare preview cancelled"));
        }
        let (_group_id, _label, track_ids, plan_id) = spec;
        let mut group_tl = match plan_id {
            Some(plan_id) => apply_plan(plan_id)?,
            None => base_tl.clone(),
        };
        let participating = match track_ids {
            Some(ids) => isolate_preview_tracks(&mut group_tl, ids)?,
            None => {
                let mut ids: Vec<String> = group_tl
                    .tracks
                    .iter()
                    .filter(|t| !t.muted)
                    .map(|t| t.id.clone())
                    .collect();
                ids.sort();
                ids
            }
        };
        crate::render_guard::require_render_ready(&group_tl, Some((start_sec, end_sec)))?;
        let window = render_preview_window(&group_tl, start_sec, end_sec, sample_rate, true, cancel)?;
        Ok((participating, window))
    };

    // The loudness target comes from the first explicit "reference" group, or
    // otherwise the first group. Render it once, then stream every group to
    // disk and drop its PCM before rendering the next.
    let reference_index = specs
        .iter()
        .position(|(group_id, ..)| group_id == "reference")
        .unwrap_or(0);
    let (reference_participating, reference_window) = render_spec(&specs[reference_index])?;
    let target_rms = reference_window
        .metrics
        .get("rms_dbfs")
        .and_then(Value::as_f64)
        .map(|db| 10f64.powf(db / 20.0))
        .unwrap_or(0.0);
    let channels = reference_window.channels;
    let actual_sample_rate = reference_window.sample_rate;
    let loudness_match = request.loudness_match.unwrap_or(false);
    let mut reel_writer = if reel_requested {
        Some(StreamingReelWriter::new(
            &job.as_ref().expect("reel job").job_dir,
            actual_sample_rate,
            channels,
        )?)
    } else {
        None
    };

    let mut explicit_cleanup = CreatedFilesGuard::new();
    let mut groups = Vec::with_capacity(specs.len());
    let mut manifest_files = Vec::with_capacity(specs.len());
    let mut reference_window = Some(reference_window);
    let mut reference_participating = Some(reference_participating);
    for (index, spec) in specs.iter().enumerate() {
        let (mut participating, mut window) = if index == reference_index {
            (
                reference_participating.take().unwrap_or_default(),
                reference_window
                    .take()
                    .expect("reference window renders once"),
            )
        } else {
            render_spec(spec)?
        };
        if participating.is_empty() {
            participating.sort();
        }
        let raw_metrics = window.metrics.clone();
        let raw_rms = raw_metrics
            .get("rms_dbfs")
            .and_then(Value::as_f64)
            .map(|db| 10f64.powf(db / 20.0))
            .unwrap_or(0.0);
        let match_gain = if loudness_match && raw_rms > 1e-9 && target_rms > 1e-9 {
            (target_rms / raw_rms).clamp(0.05, 20.0)
        } else {
            1.0
        };
        let mut match_gain_db = 0.0;
        if (match_gain - 1.0).abs() > 1e-12 {
            match_gain_db = 20.0 * match_gain.log10();
            for sample in &mut window.interleaved {
                *sample = (*sample as f64 * match_gain) as f32;
            }
        }
        let mut matched_peak = 0.0f64;
        let mut matched_clipped = 0usize;
        for &sample in &window.interleaved {
            let abs = (sample as f64).abs();
            if abs > matched_peak {
                matched_peak = abs;
            }
            if abs > 1.0 {
                matched_clipped += 1;
            }
        }

        let target = &targets[index];
        let existed_before = target.exists();
        let written = write_wav_atomic(
            target,
            &window.interleaved,
            window.sample_rate,
            window.channels,
            overwrite && explicit_targets.is_some(),
        )?;
        if explicit_targets.is_some() && !existed_before {
            explicit_cleanup.paths.push(target.clone());
        }
        let reel_start_frame = if let Some(writer) = reel_writer.as_mut() {
            Some(writer.push_group(&window.interleaved, window.sample_rate, window.channels)?)
        } else {
            None
        };
        let loudness_match_value = json!({
            "target_rms": target_rms,
            "match_gain_linear": match_gain,
            "match_gain_db": match_gain_db,
            "matched_peak_linear": matched_peak,
            "matched_clipped_samples": matched_clipped,
        });
        let group_warnings = crate::render_guard::output_warnings(
            &window.pitch_edit_application,
            window
                .metrics
                .get("peak_linear")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            window
                .metrics
                .get("clipped_samples")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        );
        warnings.extend(group_warnings.clone());
        let group_value = json!({
            "group_id": &spec.0,
            "label": &spec.1,
            "plan_id": &spec.3,
            "track_ids": &participating,
            "duration_sec": window.duration_sec,
            "sample_rate": window.sample_rate,
            "channels": window.channels,
            "frames": written.frames,
            "raw_metrics": &raw_metrics,
            "loudness_match": loudness_match_value,
            "path": workspace::path_string(&written.path),
            "bytes": written.bytes,
            "sha256": written.sha256,
            "reel_start_frame": reel_start_frame,
            "pitch_edit_application": &window.pitch_edit_application,
            "warnings": group_warnings,
        });
        manifest_files.push(group_value.clone());
        groups.push(group_value);
        // window (and its PCM Vec) is dropped here before the next render.
    }

    let audition_packet = audition_packet_value(
        &request,
        &groups,
        revision,
        start_sec,
        end_sec,
        actual_sample_rate,
        channels,
        loudness_match,
    );

    let reel_written: Option<WrittenWav> =
        if let (Some(job), Some(writer)) = (job.as_ref(), reel_writer.take()) {
            Some(writer.finish(&job.job_dir.join("reel.wav"))?)
        } else {
            None
        };
    let reel_frames = reel_written.as_ref().map(|written| written.frames);

    let mut job_dir_value: Option<String> = None;
    let mut manifest_path_value: Option<String> = None;
    let mut request_id_value: Option<String> = None;
    if let Some(job) = job.as_mut() {
        let reel_value = match &reel_written {
            Some(written) => json!({
                "path": workspace::path_string(&written.path),
                "bytes": written.bytes,
                "sha256": written.sha256,
                "frames": written.frames,
                "sample_rate": actual_sample_rate,
                "channels": channels,
                "gap_ms": REEL_GAP_MS,
                "gap_frames": reel_gap_frames(actual_sample_rate),
            }),
            None => Value::Null,
        };
        let manifest = json!({
            "schema": PREVIEW_MANIFEST_SCHEMA,
            "version": 1,
            "kind": "compare_preview",
            "revision": revision,
            "instance_id": control.instance_id,
            "request_id": job.request_id.clone(),
            "created_at_unix_ms": now_unix_ms(),
            "window": {
                "start_sec": start_sec,
                "end_sec": end_sec,
                "requested_start_sec": request.start_sec,
                "requested_end_sec": request.end_sec,
                "padding_before_sec": padding_before,
                "padding_after_sec": padding_after,
                "duration_sec": end_sec - start_sec,
            },
            "start_sec": request.start_sec,
            "end_sec": request.end_sec,
            "padded_start_sec": start_sec,
            "padded_end_sec": end_sec,
            "sample_rate": actual_sample_rate,
            "channels": channels,
            "apply_pitch_edit": true,
            "loudness_match": loudness_match,
            "local_file": true,
            "reel_gap_ms": REEL_GAP_MS,
            "reel": reel_value,
            "files": &manifest_files,
            "audition_packet": &audition_packet,
        });
        workspace::write_json_atomic(&job.job_dir, &job.manifest_path, &manifest)?;
        job.commit();
        request_id_value = job.request_id.clone();
        job_dir_value = Some(workspace::path_string(&job.job_dir));
        manifest_path_value = Some(workspace::path_string(&job.manifest_path));
    }
    explicit_cleanup.commit();

    let reel_path = reel_written
        .as_ref()
        .map(|written| workspace::path_string(&written.path));
    Ok(json!({
        "ok": true,
        "revision": revision,
        "request_id": request_id_value,
        "manifest_path": manifest_path_value,
        "job_dir": job_dir_value,
        "start_sec": request.start_sec,
        "end_sec": request.end_sec,
        "padded_start_sec": start_sec,
        "padded_end_sec": end_sec,
        "sample_rate": sample_rate,
        "loudness_match": loudness_match,
        "local_file": true,
        "reel_path": reel_path,
        "reel_frames": reel_frames,
        "reel_gap_ms": REEL_GAP_MS,
        "warnings": warnings,
        "groups": groups,
        "audition_packet": audition_packet,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn allow_dir(control: &McpControl, dir: &Path) {
        let canonical = fs::canonicalize(dir).unwrap();
        control.set_permissions(crate::McpPermissions {
            file_roots: vec![canonical],
            ..Default::default()
        });
    }

    #[test]
    fn expected_revision_guard_reports_conflict() {
        assert!(check_expected_revision(None, "rev-1").is_ok());
        assert!(check_expected_revision(Some("rev-1"), "rev-1").is_ok());
        let failure = check_expected_revision(Some("rev-0"), "rev-1").unwrap_err();
        assert_eq!(failure.code, "REVISION_CONFLICT");
        let details = failure.details.unwrap();
        assert_eq!(details["expected_revision"], "rev-0");
        assert_eq!(details["current_revision"], "rev-1");
    }

    #[test]
    fn wav_writer_records_bytes_digest_frames_and_never_clobbers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("preview.wav");
        let samples = [0.0f32, 0.25, -0.5, 0.75];
        let first = write_wav_atomic(&path, &samples, 48_000, 2, false).unwrap();
        assert_eq!(first.path, path);
        assert_eq!(first.frames, 2);
        assert_eq!(first.bytes, fs::metadata(&path).unwrap().len());
        assert_eq!(first.sha256.len(), 64);
        assert_eq!(
            first.sha256,
            hifishifter_mcp::voicebank::sha256_file(&path).unwrap()
        );
        let original = fs::read(&path).unwrap();
        let refused = match write_wav_atomic(&path, &[1.0, 1.0], 48_000, 2, false) {
            Ok(_) => panic!("must refuse an existing file without overwrite"),
            Err(error) => error,
        };
        assert_eq!(refused.code, "SAVE_FAILED");
        assert_eq!(fs::read(&path).unwrap(), original);
        let replaced = write_wav_atomic(&path, &[0.5, 0.5], 44_100, 2, true).unwrap();
        assert_eq!(replaced.frames, 1);
        assert!(replaced.bytes > 0);
    }

    #[test]
    fn reel_concatenates_in_order_with_250ms_silence_and_offsets() {
        let group_a = [0.1f32; 8]; // 4 stereo frames
        let group_b = [0.2f32; 6]; // 3 stereo frames
        let reel = assemble_reel(&[&group_a[..], &group_b[..]], 1_000, 2);
        assert_eq!(reel.gap_frames, 250);
        assert_eq!(reel.start_frames, vec![0, 254]);
        assert_eq!(reel.total_frames, 257);
        assert_eq!(reel.samples.len(), 257 * 2);
        assert_eq!(&reel.samples[..8], &group_a[..]);
        assert!(reel.samples[8..8 + 250 * 2]
            .iter()
            .all(|sample| *sample == 0.0));
        let b_start = (4 + 250) * 2;
        assert_eq!(&reel.samples[b_start..b_start + 6], &group_b[..]);
        assert_eq!(reel.samples.len(), b_start + 6);

        let single = assemble_reel(&[&group_a[..]], 1_000, 2);
        assert_eq!(single.start_frames, vec![0]);
        assert_eq!(single.total_frames, 4);
        assert_eq!(single.samples.len(), 8);
    }

    #[test]
    fn render_preview_writes_local_wav_and_never_returns_audio_base64() {
        let state = crate::document::DocumentRuntime::default();
        let control = McpControl::default();
        let session = control.default_session();
        let dir = tempfile::tempdir().unwrap();
        allow_dir(&control, dir.path());
        let (snapshot, _revision) = crate::editor::snapshot_and_stamp(&state, &control.instance_id);
        let request: RenderPreviewRequest = serde_json::from_value(json!({
            "start_sec": 0.0,
            "end_sec": 0.1,
            "sample_rate": 8000,
            "apply_pitch_edit": false,
            "include_audio": true,
            "workspace": {
                "directory": dir.path().to_string_lossy(),
                "request_id": "render 测试"
            }
        }))
        .unwrap();
        let rendered = execute_render_preview(
            &state,
            &session,
            &control,
            &snapshot,
            "rev-render",
            request,
            None,
        )
        .unwrap();
        assert_eq!(rendered["ok"], true);
        assert!(rendered.get("audio_base64").is_none());
        assert_eq!(rendered["local_file"], true);
        assert_eq!(rendered["sample_format"], "wav_float32");
        assert_eq!(
            rendered["warnings"],
            json!([{
                "code": "INCLUDE_AUDIO_IGNORED_LOCAL_FILES_ONLY",
                "severity": "warning",
                "details": {}
            }])
        );
        let wav_path = rendered["output_wav_path"].as_str().unwrap();
        let bytes = fs::read(wav_path).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(rendered["bytes_written"], json!(bytes.len() as u64));
        assert_eq!(
            rendered["sha256"],
            json!(hifishifter_mcp::voicebank::sha256_bytes(&bytes))
        );
        assert!(rendered["frames"].as_u64().unwrap() > 0);
        assert_eq!(rendered["workspace"]["request_id"], "render 测试");
        let manifest_path = rendered["workspace"]["manifest_path"].as_str().unwrap();
        let manifest: Value = serde_json::from_slice(&fs::read(manifest_path).unwrap()).unwrap();
        assert_eq!(manifest["schema"], "hfs-preview-manifest-v1");
        assert_eq!(manifest["version"], 1);
        assert_eq!(manifest["revision"], "rev-render");
        assert_eq!(manifest["sample_rate"], 8000);
        assert_eq!(manifest["channels"], 2);
        assert_eq!(manifest["files"][0]["path"], wav_path);
        assert_eq!(manifest["files"][0]["bytes"], rendered["bytes_written"]);
        assert_eq!(manifest["files"][0]["sha256"], rendered["sha256"]);
        assert_eq!(manifest["files"][0]["frames"], rendered["frames"]);
        assert_eq!(manifest["files"][0]["group_id"], Value::Null);
        assert!(manifest.get("audio_base64").is_none());

        let conflict: RenderPreviewRequest = serde_json::from_value(json!({
            "start_sec": 0.0,
            "end_sec": 0.1,
            "output_wav_path": dir.path().join("single.wav").to_string_lossy(),
            "workspace": { "directory": dir.path().to_string_lossy() }
        }))
        .unwrap();
        let failure = execute_render_preview(
            &state,
            &session,
            &control,
            &snapshot,
            "rev-render",
            conflict,
            None,
        )
        .unwrap_err();
        assert_eq!(failure.code, "INVALID_ARGUMENT");
    }

    #[test]
    fn compare_preview_writes_ordered_groups_manifest_and_reel() {
        let state = crate::document::DocumentRuntime::default();
        let control = McpControl::default();
        let session = control.default_session();
        let dir = tempfile::tempdir().unwrap();
        allow_dir(&control, dir.path());
        let (snapshot, _revision) = crate::editor::snapshot_and_stamp(&state, &control.instance_id);
        let request: ComparePreviewRequest = serde_json::from_value(json!({
            "start_sec": 0.0,
            "end_sec": 0.1,
            "sample_rate": 8000,
            "include_audio": true,
            "loudness_match": false,
            "workspace": {
                "directory": dir.path().to_string_lossy(),
                "request_id": "round 01",
                "reel": true
            },
            "groups": [
                { "group_id": "reference", "label": "原唱" },
                { "group_id": "C1" },
                { "group_id": "C2" }
            ]
        }))
        .unwrap();
        let compared = execute_compare_preview_with_plan(
            &state,
            &session,
            &control,
            &snapshot,
            "rev-compare",
            request,
            None,
            |_plan_id: &str| -> Result<TimelineState, Failure> {
                Err(Failure::new("PLAN_STALE", "no plans in this test"))
            },
        )
        .unwrap();
        assert_eq!(compared["ok"], true);
        assert!(compared.get("audio_base64").is_none());
        assert_eq!(compared["local_file"], true);
        assert_eq!(compared["reel_gap_ms"], 250);
        assert_eq!(
            compared["warnings"],
            json!([{
                "code": "INCLUDE_AUDIO_IGNORED_LOCAL_FILES_ONLY",
                "severity": "warning",
                "details": {}
            }])
        );
        assert_eq!(compared["request_id"], "round 01");
        let groups = compared["groups"].as_array().unwrap();
        assert_eq!(groups.len(), 3);
        let ids: Vec<&str> = groups
            .iter()
            .map(|group| group["group_id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["reference", "C1", "C2"]);
        for group in groups {
            assert!(group.get("audio_base64").is_none());
            assert_eq!(group["frames"], 800);
            assert_eq!(group["sample_rate"], 8000);
            assert_eq!(group["channels"], 2);
            assert_eq!(
                group["bytes"],
                json!(fs::read(group["path"].as_str().unwrap()).unwrap().len() as u64)
            );
            assert!(group["sha256"].as_str().unwrap().len() == 64);
        }
        assert_eq!(groups[0]["reel_start_frame"], 0);
        assert_eq!(groups[1]["reel_start_frame"], 2_800);
        assert_eq!(groups[2]["reel_start_frame"], 5_600);
        assert_eq!(compared["reel_frames"], 6_400);
        let job_dir = compared["job_dir"].as_str().unwrap();
        assert_eq!(
            groups[0]["path"],
            json!(workspace::path_string(&Path::new(job_dir).join("01.wav")))
        );
        let reel_path = compared["reel_path"].as_str().unwrap();
        let expected_reel = workspace::path_string(&Path::new(job_dir).join("reel.wav"));
        assert_eq!(reel_path, expected_reel.as_str());
        let reel_reader = hound::WavReader::open(reel_path).unwrap();
        assert_eq!(reel_reader.spec().sample_rate, 8000);
        assert_eq!(reel_reader.spec().channels, 2);
        assert_eq!(reel_reader.spec().sample_format, hound::SampleFormat::Float);
        assert_eq!(reel_reader.into_samples::<f32>().count() as u64, 6_400 * 2);

        let manifest_path = compared["manifest_path"].as_str().unwrap();
        let manifest: Value = serde_json::from_slice(&fs::read(manifest_path).unwrap()).unwrap();
        assert_eq!(manifest["schema"], "hfs-preview-manifest-v1");
        assert_eq!(manifest["kind"], "compare_preview");
        assert_eq!(manifest["revision"], "rev-compare");
        assert_eq!(manifest["request_id"], "round 01");
        assert_eq!(manifest["files"].as_array().unwrap().len(), 3);
        for (index, group) in groups.iter().enumerate() {
            assert_eq!(manifest["files"][index]["group_id"], group["group_id"]);
            assert_eq!(manifest["files"][index]["path"], group["path"]);
            assert_eq!(manifest["files"][index]["sha256"], group["sha256"]);
            assert_eq!(
                manifest["files"][index]["reel_start_frame"],
                group["reel_start_frame"]
            );
        }
        assert_eq!(manifest["reel"]["path"], reel_path);
        assert_eq!(manifest["reel"]["frames"], 6_400);
        assert_eq!(manifest["reel"]["gap_ms"], 250);
        assert_eq!(manifest["reel"]["gap_frames"], 2_000);
        assert!(manifest.get("audio_base64").is_none());

        let packet = &compared["audition_packet"];
        assert_eq!(packet["schema"], "hifs-audition-packet/1");
        assert_eq!(packet["revision"], "rev-compare");
        assert_eq!(packet["snapshot"]["same_snapshot"], true);
        assert_eq!(packet["snapshot"]["same_time_origin"], true);
        assert_eq!(packet["local_file_only"], true);
        assert_eq!(packet["heard_by_agent"], false);
        assert_eq!(
            packet["needs_human_group_ids"],
            json!(["reference", "C1", "C2"])
        );
        let versions = packet["versions"].as_array().unwrap();
        assert_eq!(versions.len(), 3);
        assert_eq!(versions[0]["role"], "reference");
        assert_eq!(versions[1]["role"], "other");
        assert_eq!(versions[2]["role"], "other");
        assert_eq!(versions[0]["path"], groups[0]["path"]);
        assert_eq!(versions[1]["track_ids"], groups[1]["track_ids"]);
        assert_eq!(manifest["audition_packet"], *packet);
    }

    #[test]
    fn compare_preview_audition_packet_reports_heard_and_unheard_groups() {
        let state = crate::document::DocumentRuntime::default();
        let control = McpControl::default();
        let session = control.default_session();
        let dir = tempfile::tempdir().unwrap();
        allow_dir(&control, dir.path());
        let (snapshot, _revision) = crate::editor::snapshot_and_stamp(&state, &control.instance_id);
        let request: ComparePreviewRequest = serde_json::from_value(json!({
            "start_sec": 0.0,
            "end_sec": 0.1,
            "sample_rate": 8000,
            "groups": [
                { "group_id": "original", "role": "reference" },
                { "group_id": "candidate_a", "role": "candidate" },
                { "group_id": "candidate_b", "role": "candidate" }
            ],
            "audition_packet": {
                "change_summary": "Replaced the second syllable with candidate A.",
                "unchanged": ["tracks outside the window", "reference track"],
                "heard_by_agent": true,
                "heard_group_ids": ["original", "candidate_a"],
                "needs_human_group_ids": ["candidate_b"],
                "notes": "Agent heard both local WAVs before the human review."
            }
        }))
        .unwrap();
        let compared = execute_compare_preview_with_plan(
            &state,
            &session,
            &control,
            &snapshot,
            "rev-audition",
            request,
            None,
            |_plan_id: &str| -> Result<TimelineState, Failure> {
                Err(Failure::new("PLAN_STALE", "no plans in this test"))
            },
        )
        .unwrap();
        let packet = &compared["audition_packet"];
        assert_eq!(packet["heard_by_agent"], true);
        assert_eq!(
            packet["heard_group_ids"],
            json!(["original", "candidate_a"])
        );
        assert_eq!(packet["needs_human_group_ids"], json!(["candidate_b"]));
        assert_eq!(packet["agent_report_only"], true);
        assert_eq!(
            packet["change_summary"],
            "Replaced the second syllable with candidate A."
        );
        assert_eq!(packet["versions"][0]["role"], "reference");
        assert_eq!(packet["versions"][1]["role"], "candidate");
    }

    #[test]
    fn compare_preview_audition_packet_rejects_unknown_group_ids() {
        let state = crate::document::DocumentRuntime::default();
        let control = McpControl::default();
        let session = control.default_session();
        let (snapshot, _revision) = crate::editor::snapshot_and_stamp(&state, &control.instance_id);
        let request: ComparePreviewRequest = serde_json::from_value(json!({
            "start_sec": 0.0,
            "end_sec": 0.1,
            "groups": [{ "group_id": "reference" }],
            "audition_packet": { "heard_group_ids": ["missing"] }
        }))
        .unwrap();
        let failure = execute_compare_preview_with_plan(
            &state,
            &session,
            &control,
            &snapshot,
            "rev-audition",
            request,
            None,
            |_plan_id: &str| -> Result<TimelineState, Failure> {
                Err(Failure::new("PLAN_STALE", "no plans in this test"))
            },
        )
        .unwrap_err();
        assert_eq!(failure.code, "INVALID_ARGUMENT");
        assert_eq!(failure.details.unwrap()["reason"], "audition_group_unknown");
    }
}
