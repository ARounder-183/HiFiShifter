//! Plug-in MCP render preview, audio export, MIDI export and the per-session
//! local workspace.
//!
//! Long-running renders run on a blocking worker, never on the editor actor or
//! the host UI/audio thread. One process-wide permit makes concurrency = 1 and
//! the request cancellation token is bridged into the kernel's AtomicBool flag.

use super::backend::{
    call_command, call_command_with_timeout, command_error_value, resolve_target,
};
use super::path_policy;
use super::{Shared, TargetPermissions};
use hifishifter_kernel::encode::{
    ChannelMode, DitherMode, FlacBitDepth, Mp3BitrateMode, OutputFormat, OutputSpec, WavBitDepth,
};
use hifishifter_mcp::contract::*;
use hifishifter_mcp::McpErrorCode;
use hifishifter_mcp_edit::draft::Failure;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

use crate::editor::session::EditorSession;
use crate::render::input::RenderInput;

pub(crate) const MAX_PREVIEW_DURATION_SEC: f64 = 30.0;
pub(crate) const MAX_COMPONENT_CHARS: usize = 48;
pub(crate) const PREVIEW_MANIFEST_SCHEMA: &str = "hfs-preview-manifest-v1";

// ── frozen render snapshots ─────────────────────────────────────────────────

struct PreparedRender {
    input: RenderInput,
    revision: String,
    protected_paths: Vec<String>,
}

static SNAPSHOTS: OnceLock<Mutex<HashMap<u64, PreparedRender>>> = OnceLock::new();
static NEXT_SNAPSHOT: AtomicU64 = AtomicU64::new(1);

fn snapshots() -> &'static Mutex<HashMap<u64, PreparedRender>> {
    SNAPSHOTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Actor-side entry point: freeze the render input and return its handle.
/// Called from editor::commands::dispatch on the actor thread.
pub(crate) fn capture_snapshot(session: &EditorSession) -> Result<Value, String> {
    for _ in 0..3 {
        let before = session.mcp_revision();
        let input = crate::editor::session::mcp_render::capture_render_input(session)?;
        let protected = crate::editor::session::mcp_render::protected_source_paths(session);
        let after = session.mcp_revision();
        if before != after {
            continue;
        }
        let mut map = snapshots()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if map.len() >= 8 {
            return Err(
                "too many prepared render snapshots; retry after the current render finishes"
                    .into(),
            );
        }
        let id = NEXT_SNAPSHOT.fetch_add(1, Ordering::Relaxed);
        map.insert(
            id,
            PreparedRender {
                input,
                revision: after.clone(),
                protected_paths: protected,
            },
        );
        return Ok(json!({"ok": true, "snapshot_id": id, "revision": after}));
    }
    Err("the document changed while preparing the render snapshot; retry".into())
}

fn take_snapshot(id: u64) -> Option<PreparedRender> {
    snapshots()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .remove(&id)
}

// ── small value helpers ─────────────────────────────────────────────────────

fn failure(code: McpErrorCode, message: impl Into<String>, details: Value) -> Value {
    json!({
        "ok": false,
        "code": code.as_str(),
        "message": message.into(),
        "details": details,
    })
}

fn from_policy(error: Failure) -> Value {
    error.value()
}

fn revision_conflict(expected: &str, current: &str) -> Value {
    failure(
        McpErrorCode::RevisionConflict,
        format!("expected_revision '{expected}' does not match the current revision '{current}'"),
        json!({
            "expected_revision": expected,
            "current_revision": current,
            "retryable": true,
            "next_action": "Call hfs_get_context and retry with the fresh revision."
        }),
    )
}

fn cancelled_value() -> Value {
    failure(
        McpErrorCode::McpCancelled,
        "the preview/export was cancelled before it was published",
        json!({"retryable": true}),
    )
}

fn invalid_argument(field: &str, message: impl Into<String>) -> Value {
    failure(
        McpErrorCode::InvalidArgument,
        message,
        json!({"field": field, "retryable": false}),
    )
}

fn snapshot_for(session: &EditorSession) -> Result<PreparedRender, Value> {
    let value = call_command(session, "mcp_capture_render_snapshot", json!({})).map_err(|error| {
        failure(
            McpErrorCode::EditorTaskFailed,
            format!("could not freeze the render snapshot: {error}"),
            json!({"retryable": true, "next_action": "Wait for the host model to settle, then retry."}),
        )
    })?;
    let id = value
        .get("snapshot_id")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            failure(
                McpErrorCode::EditorTaskFailed,
                "the render snapshot reply was malformed",
                json!({"retryable": true}),
            )
        })?;
    take_snapshot(id).ok_or_else(|| {
        failure(
            McpErrorCode::EditorTaskFailed,
            "the render snapshot is no longer available",
            json!({"retryable": true}),
        )
    })
}

fn same_path(left: &Path, right: &Path) -> bool {
    let left = path_policy::path_string(left);
    let right = path_policy::path_string(right);
    #[cfg(windows)]
    {
        left.eq_ignore_ascii_case(&right)
    }
    #[cfg(not(windows))]
    {
        left == right
    }
}

/// Refuse to overwrite a local source media file referenced by the document.
fn ensure_not_protected(protected: &[String], candidate: &Path) -> Result<(), Failure> {
    for raw in protected {
        if let Ok(path) = path_policy::canonical_candidate(raw) {
            if same_path(&path, candidate) {
                return Err(Failure::new(
                    "MCP_OVERWRITE_DENIED",
                    format!(
                        "MCP refuses to overwrite a document source media file: '{}'",
                        path_policy::path_string(candidate)
                    ),
                )
                .with_details(json!({
                    "path": path_policy::path_string(candidate),
                    "reason": "protected_source_media"
                })));
            }
        }
    }
    Ok(())
}

// ── workspace ───────────────────────────────────────────────────────────────

pub(crate) fn workspace_status(shared: &Shared, session_id: &str) -> Value {
    let configured = shared.workspace(session_id);
    let root = configured.clone().unwrap_or_else(path_policy::private_root);
    let preview = root.join("previews");
    let waveform = root.join("waveforms");
    json!({
        "ok": true,
        "surface": "plugin",
        "configured": configured.is_some(),
        "path": configured.as_ref().map(|path| path_policy::path_string(path)),
        "effective_root": path_policy::path_string(&root),
        "preview_dir": path_policy::path_string(&preview),
        "waveform_dir": path_policy::path_string(&waveform),
        "undoable": false,
        "local_file_only": true,
        "note": "Per-MCP-session local output workspace. It never changes the document or its undo history."
    })
}

/// hfs_set_workspace: set, clear or read the per-MCP-session local workspace.
pub(crate) fn workspace_value(
    shared: &Arc<Shared>,
    session_id: &str,
    request: WorkspaceRequest,
) -> Value {
    if request.clear == Some(true) && request.path.is_some() {
        return invalid_argument(
            "path",
            "workspace path and clear=true are mutually exclusive",
        );
    }
    if let Some(raw) = request.path.as_deref() {
        let permissions = match resolve_target(shared, session_id) {
            Ok((target, _)) => shared.permissions(&target.target_id),
            Err(value) => return value,
        };
        match path_policy::ensure_allowed_directory(&permissions, raw, "workspace") {
            Ok(path) => shared.set_workspace(session_id, Some(path)),
            Err(error) => return from_policy(error),
        }
    } else if request.clear == Some(true) {
        shared.set_workspace(session_id, None);
    }
    workspace_status(shared, session_id)
}

// ── shared validation helpers ───────────────────────────────────────────────

fn check_time_range(start_sec: f64, end_sec: f64, max_duration: Option<f64>) -> Result<(), Value> {
    for (value, field) in [(start_sec, "start_sec"), (end_sec, "end_sec")] {
        if !value.is_finite() || !(0.0..=86_400.0).contains(&value) {
            return Err(invalid_argument(
                field,
                format!("{field} must be finite and in [0, 86400]"),
            ));
        }
    }
    let span = end_sec - start_sec;
    if span <= 0.0 {
        return Err(invalid_argument("end_sec", "end_sec must exceed start_sec"));
    }
    if let Some(max) = max_duration {
        if span > max {
            return Err(invalid_argument(
                "end_sec",
                format!("window (end_sec - start_sec) must be in (0, {max}] seconds"),
            ));
        }
    }
    Ok(())
}

fn check_sample_rate(sample_rate: u32) -> Result<(), Value> {
    if (8_000..=96_000).contains(&sample_rate) {
        Ok(())
    } else {
        Err(invalid_argument(
            "sample_rate",
            "sample_rate must be in 8000..=96000",
        ))
    }
}

/// Reserve the process-wide render slot. Returns None when another render or
/// export is already in flight (concurrency = 1 across the host process).
fn try_render_permit(shared: &Arc<Shared>) -> Option<RenderPermit> {
    shared
        .render_busy
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .ok()
        .map(|_| RenderPermit {
            shared: shared.clone(),
        })
}

pub(crate) struct RenderPermit {
    shared: Arc<Shared>,
}

impl Drop for RenderPermit {
    fn drop(&mut self) {
        self.shared.render_busy.store(false, Ordering::Release);
    }
}

fn render_busy_value() -> Value {
    failure(
        McpErrorCode::McpBusy,
        "another preview or export is already running in this host process",
        json!({
            "retryable": true,
            "next_action": "Wait for the active preview/export to finish, then retry."
        }),
    )
}

fn pcm_budget(span_sec: f64, sample_rate: u32, context: &str) -> Result<u64, Value> {
    let frames = (span_sec * sample_rate as f64).ceil();
    if !frames.is_finite() || frames < 0.0 || frames > u64::MAX as f64 {
        return Err(failure(
            McpErrorCode::McpResourceLimit,
            format!("{context}: requested frame count is not representable"),
            json!({"reason": "invalid_frame_count"}),
        ));
    }
    let frames = frames as u64;
    let bytes = frames
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<f32>() as u64);
    if bytes > MAX_EXPORT_PCM_BYTES {
        return Err(failure(
            McpErrorCode::McpResourceLimit,
            format!(
                "{context}: requested PCM {bytes} bytes exceeds the {MAX_EXPORT_PCM_BYTES} byte budget"
            ),
            json!({
                "reason": "render_pcm_budget_exceeded",
                "requested_frames": frames,
                "requested_bytes": bytes,
                "limit_bytes": MAX_EXPORT_PCM_BYTES,
                "sample_rate": sample_rate,
                "next_action": "Shorten the window, lower the sample rate, or export in smaller sections."
            }),
        ));
    }
    Ok(frames)
}

/// Isolate an explicit track set on the frozen timeline (same semantics as the
/// App preview: requesting a root includes its descendants; requesting only a
/// child excludes sibling clips). Only the render snapshot is changed.
fn isolate_tracks(
    input: &mut RenderInput,
    filter: &[String],
    namespace: &str,
) -> Result<(), Failure> {
    // MCP-facing ids (from get_timeline_state_lite) carry the editor namespace;
    // the frozen render timeline uses the bare document ids.
    let normalized: Vec<String> = filter
        .iter()
        .map(|id| id.strip_prefix(namespace).unwrap_or(id).to_string())
        .collect();
    let filter: &[String] = &normalized;
    if filter.is_empty() {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "track_ids must be non-empty when provided (omit to mix all active tracks)",
        ));
    }
    if filter.len() > MAX_ID_ARRAY_ITEMS {
        return Err(Failure::new(
            "MCP_RESOURCE_LIMIT",
            format!("track_ids exceeds the {MAX_ID_ARRAY_ITEMS} item budget"),
        ));
    }
    let mut seen = HashSet::new();
    let filter: Vec<String> = filter
        .iter()
        .filter(|id| seen.insert((*id).clone()))
        .cloned()
        .collect();
    let Some(timeline) = input.timeline.as_mut() else {
        return Err(Failure::new(
            "MCP_UNSUPPORTED_IN_PLUGIN",
            "track selection needs a mapped host timeline in this document",
        )
        .with_details(json!({"reason": "no_mapped_timeline"})));
    };
    for id in &filter {
        if !timeline.tracks.iter().any(|track| track.id == *id) {
            return Err(
                Failure::new("TRACK_NOT_FOUND", format!("unknown track '{id}'"))
                    .with_details(json!({"track_id": id})),
            );
        }
    }
    let mut keep: HashSet<String> = filter.iter().cloned().collect();
    for track in &timeline.tracks {
        if let Some(root) = timeline.resolve_root_track_id(&track.id) {
            if filter.iter().any(|id| *id == root) {
                keep.insert(track.id.clone());
            }
        }
    }
    for id in &filter {
        let mut cur = timeline
            .tracks
            .iter()
            .find(|track| track.id == *id)
            .and_then(|track| track.parent_id.clone());
        while let Some(parent) = cur {
            keep.insert(parent.clone());
            cur = timeline
                .tracks
                .iter()
                .find(|track| track.id == parent)
                .and_then(|track| track.parent_id.clone());
        }
    }
    let any_root_requested = filter.iter().any(|id| {
        timeline
            .tracks
            .iter()
            .any(|track| &track.id == id && track.parent_id.is_none())
    });
    let clip_tracks: HashSet<String> = if any_root_requested {
        keep.clone()
    } else {
        filter.iter().cloned().collect()
    };
    timeline
        .clips
        .retain(|clip| clip_tracks.contains(&clip.track_id));
    for track in &mut timeline.tracks {
        track.solo = false;
        track.muted = !keep.contains(&track.id);
    }
    Ok(())
}

// ── output spec / encoder helpers ───────────────────────────────────────────

fn format_from_extension(path: &Path) -> Option<AudioExportFormat> {
    let ext = path.extension().and_then(|ext| ext.to_str())?;
    match ext.to_ascii_lowercase().as_str() {
        "wav" => Some(AudioExportFormat::Wav),
        "mp3" => Some(AudioExportFormat::Mp3),
        "flac" => Some(AudioExportFormat::Flac),
        _ => None,
    }
}

fn validate_audio_output_path(
    raw: &str,
    requested_format: Option<AudioExportFormat>,
) -> Result<(PathBuf, AudioExportFormat), Failure> {
    let path = Path::new(raw);
    if !path.is_absolute() {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "output_path must be an absolute .wav, .mp3 or .flac path",
        ));
    }
    let inferred = format_from_extension(path).ok_or_else(|| {
        Failure::new(
            "INVALID_ARGUMENT",
            "output_path must end in .wav, .mp3 or .flac",
        )
    })?;
    if let Some(requested) = requested_format {
        if requested != inferred {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "output_path extension and format disagree",
            )
            .with_details(json!({
                "path": raw,
                "format": requested,
                "extension": inferred,
                "next_action": "Use a matching extension or omit format so it is inferred from the path."
            })));
        }
    }
    Ok((path.to_path_buf(), inferred))
}

fn build_output_spec(
    format: AudioExportFormat,
    quality: Option<&AudioExportQuality>,
) -> Result<OutputSpec, Failure> {
    let mut spec = OutputSpec::default();
    spec.format = match format {
        AudioExportFormat::Wav => OutputFormat::Wav,
        AudioExportFormat::Mp3 => OutputFormat::Mp3,
        AudioExportFormat::Flac => OutputFormat::Flac,
    };
    let Some(quality) = quality else {
        return Ok(spec);
    };
    if let Some(depth) = quality.bit_depth {
        match (format, depth) {
            (AudioExportFormat::Wav, AudioExportBitDepth::I16) => {
                spec.wav.bit_depth = WavBitDepth::I16
            }
            (AudioExportFormat::Wav, AudioExportBitDepth::I24) => {
                spec.wav.bit_depth = WavBitDepth::I24
            }
            (AudioExportFormat::Wav, AudioExportBitDepth::F32) => {
                spec.wav.bit_depth = WavBitDepth::F32
            }
            (AudioExportFormat::Flac, AudioExportBitDepth::I16) => {
                spec.flac.bit_depth = FlacBitDepth::I16
            }
            (AudioExportFormat::Flac, AudioExportBitDepth::I24) => {
                spec.flac.bit_depth = FlacBitDepth::I24
            }
            (AudioExportFormat::Flac, AudioExportBitDepth::F32) => {
                return Err(Failure::new(
                    "INVALID_ARGUMENT",
                    "FLAC export supports i16 or i24 bit depth, not f32",
                ))
            }
            (AudioExportFormat::Mp3, _) => {
                return Err(Failure::new(
                    "INVALID_ARGUMENT",
                    "bit_depth is not applicable to MP3 export",
                ))
            }
        }
    }
    if let Some(dither) = quality.dither {
        spec.dither = match dither {
            AudioExportDither::None => DitherMode::None,
            AudioExportDither::Tpdf => DitherMode::Tpdf,
        };
    }
    if let Some(channel_mode) = quality.channel_mode {
        spec.channel_mode = match channel_mode {
            AudioExportChannelMode::Stereo => ChannelMode::Stereo,
            AudioExportChannelMode::Mono => ChannelMode::Mono,
        };
    }
    if let Some(mp3) = &quality.mp3_bitrate {
        if format != AudioExportFormat::Mp3 {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "mp3_bitrate is only valid for MP3 export",
            ));
        }
        spec.mp3.mode = match mp3 {
            Mp3BitrateModeSpec::Cbr { bitrate_kbps } => Mp3BitrateMode::Cbr {
                bitrate_kbps: *bitrate_kbps,
            },
            Mp3BitrateModeSpec::Vbr { quality_index } => Mp3BitrateMode::Vbr {
                quality_index: *quality_index,
            },
        };
    }
    if let Some(level) = quality.flac_compression_level {
        if format != AudioExportFormat::Flac {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "flac_compression_level is only valid for FLAC export",
            ));
        }
        if level > 8 {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "flac_compression_level must be in 0..=8",
            ));
        }
        spec.flac.compression_level = level;
    }
    Ok(spec)
}

struct TempPathGuard {
    path: PathBuf,
    keep: bool,
}

impl TempPathGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, keep: false }
    }
    fn keep(mut self) {
        self.keep = true;
    }
}

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Encode interleaved samples to a same-directory temporary file, then publish
/// atomically. Returns (bytes, sha256, frames).
fn encode_and_publish(
    target: &Path,
    samples: &[f32],
    channels: u16,
    sample_rate: u32,
    spec: &OutputSpec,
    overwrite: bool,
    cancel: Arc<AtomicBool>,
) -> Result<(u64, String, u64), Failure> {
    let parent = target
        .parent()
        .ok_or_else(|| Failure::new("SAVE_FAILED", "missing parent directory"))?;
    fs::create_dir_all(parent).map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let temp = path_policy::temp_path_in(parent)?;
    let guard = TempPathGuard::new(temp.clone());
    let mut encoder = hifishifter_kernel::encode::create_encoder(
        &temp,
        spec,
        channels,
        sample_rate,
        Some(cancel),
    )
    .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let chunk = 8192usize * usize::from(channels.max(1));
    for block in samples.chunks(chunk) {
        encoder
            .push(block)
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    }
    encoder
        .finish()
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&temp)
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    file.sync_all()
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let (bytes, sha) = path_policy::file_length_and_sha(&mut file)?;
    path_policy::publish_temp_path(&temp, target, overwrite)?;
    guard.keep();
    Ok((
        bytes,
        sha,
        (samples.len() / usize::from(channels.max(1))) as u64,
    ))
}

// ── preview metrics ─────────────────────────────────────────────────────────

fn linear_to_dbfs(value: f64) -> f64 {
    if value <= 1e-9 {
        -180.0
    } else {
        20.0 * value.log10()
    }
}

fn compute_metrics(samples: &[f32], sample_rate: u32, channels: u16) -> Value {
    let ch = channels.max(1) as usize;
    let total_frames = samples.len() / ch;
    let mut peak = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut clipped = 0usize;
    let mut non_finite = 0usize;
    let mut mono = Vec::with_capacity(total_frames);
    for frame in samples.chunks_exact(ch) {
        let mut acc = 0.0f64;
        for &sample in frame {
            if !sample.is_finite() {
                non_finite += 1;
                continue;
            }
            let abs = (sample as f64).abs();
            if abs > peak {
                peak = abs;
            }
            if abs > 1.0 {
                clipped += 1;
            }
            sum_sq += (sample as f64) * (sample as f64);
            acc += sample as f64;
        }
        mono.push((acc / ch as f64) as f32);
    }
    let rms = if samples.is_empty() {
        0.0
    } else {
        (sum_sq / samples.len() as f64).sqrt()
    };
    let win_frames = ((sample_rate as usize) / 50).max(1);
    let active_threshold = 10f64.powf(-55.0 / 20.0);
    let mut active = Vec::new();
    for chunk in mono.chunks(win_frames) {
        let window_rms = (chunk
            .iter()
            .map(|&value| (value as f64) * (value as f64))
            .sum::<f64>()
            / chunk.len().max(1) as f64)
            .sqrt();
        active.push(window_rms >= active_threshold);
    }
    let active_ratio = if active.is_empty() {
        0.0
    } else {
        active.iter().filter(|&&value| value).count() as f64 / active.len() as f64
    };
    let mut dropouts = 0usize;
    if let (Some(first), Some(last)) = (
        active.iter().position(|&value| value),
        active.iter().rposition(|&value| value),
    ) {
        let mut run = 0usize;
        for &is_active in &active[first..=last] {
            if !is_active {
                run += 1;
            } else {
                if run >= 2 {
                    dropouts += 1;
                }
                run = 0;
            }
        }
    }
    json!({
        "peak_linear": peak,
        "peak_dbfs": linear_to_dbfs(peak),
        "rms_dbfs": linear_to_dbfs(rms),
        "clipped_samples": clipped,
        "non_finite_samples": non_finite,
        "active_window_ratio": active_ratio,
        "internal_silent_dropout_count": dropouts,
        "boundary_checks": [],
        "note": "boundary_checks are not computed on the plug-in surface in v1"
    })
}

// ── preview jobs ────────────────────────────────────────────────────────────

struct PreviewJob {
    directory: String,
    job_dir: PathBuf,
    manifest_path: PathBuf,
    request_id: Option<String>,
    keep: bool,
}

impl PreviewJob {
    fn commit(&mut self) {
        self.keep = true;
    }
}

impl Drop for PreviewJob {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.job_dir);
        }
    }
}

fn unique_token() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    format!(
        "{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

fn sanitize_component(input: &str, fallback: &str, max_chars: usize) -> String {
    let max_chars = max_chars.max(1);
    let mut out = String::new();
    for ch in input.chars().take(max_chars) {
        let safe =
            !ch.is_control() && !matches!(ch, '/' | '\\' | '<' | '>' | ':' | '"' | '|' | '?' | '*');
        out.push(if safe { ch } else { '_' });
    }
    let trimmed = out.trim().trim_end_matches(['.', ' ']);
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return fallback.to_string();
    }
    let stem = trimmed
        .split('.')
        .next()
        .unwrap_or(trimmed)
        .trim()
        .to_ascii_uppercase();
    let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || matches!(
            stem.strip_prefix("COM").or_else(|| stem.strip_prefix("LPT")),
            Some(rest) if matches!(rest, "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9")
        );
    if reserved {
        format!("_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

fn create_job_dir(base: &Path, request_id: Option<&str>) -> Result<PathBuf, Failure> {
    let stem = request_id
        .map(|id| sanitize_component(id, "", MAX_COMPONENT_CHARS))
        .filter(|name| !name.is_empty())
        .unwrap_or_else(unique_token);
    let candidate = base.join(format!("job-{stem}"));
    match fs::create_dir(&candidate) {
        Ok(()) => return Ok(candidate),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => {
            return Err(Failure::new(
                "SAVE_FAILED",
                format!(
                    "cannot create preview job directory '{}': {error}",
                    candidate.display()
                ),
            ));
        }
    }
    let unique = base.join(format!("job-{stem}-{}", unique_token()));
    fs::create_dir(&unique).map_err(|error| {
        Failure::new(
            "SAVE_FAILED",
            format!(
                "cannot create preview job directory '{}': {error}",
                unique.display()
            ),
        )
    })?;
    Ok(unique)
}

fn prepare_preview_job(
    shared: &Shared,
    session_id: &str,
    permissions: &TargetPermissions,
    workspace: Option<&PreviewWorkspace>,
) -> Result<PreviewJob, Failure> {
    let (base, request_id) = match workspace {
        Some(workspace) => {
            let canonical = path_policy::ensure_allowed_directory(
                permissions,
                &workspace.directory,
                "workspace.directory",
            )?;
            let request_id = workspace
                .request_id
                .clone()
                .filter(|id| !id.trim().is_empty());
            (canonical, request_id)
        }
        None => {
            let root = shared
                .workspace(session_id)
                .unwrap_or_else(path_policy::private_root);
            let dir = root.join("previews");
            fs::create_dir_all(&dir).map_err(|error| {
                Failure::new(
                    "SAVE_FAILED",
                    format!(
                        "cannot create preview directory '{}': {error}",
                        dir.display()
                    ),
                )
            })?;
            path_policy::reject_symlink_metadata(&dir)?;
            let canonical = fs::canonicalize(&dir).map_err(|error| {
                Failure::new(
                    "SAVE_FAILED",
                    format!(
                        "cannot resolve preview directory '{}': {error}",
                        dir.display()
                    ),
                )
            })?;
            (canonical, None)
        }
    };
    let job_dir = create_job_dir(&base, request_id.as_deref())?;
    let manifest_path = job_dir.join("manifest.json");
    Ok(PreviewJob {
        directory: path_policy::path_string(&base),
        job_dir,
        manifest_path,
        request_id,
        keep: false,
    })
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn write_json_atomic(target: &Path, value: &Value) -> Result<(), Failure> {
    let parent = target
        .parent()
        .ok_or_else(|| Failure::new("SAVE_FAILED", "missing parent directory"))?;
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|error| Failure::new("SERIALIZATION_FAILED", error.to_string()))?;
    let temp = path_policy::temp_path_in(parent)?;
    let guard = TempPathGuard::new(temp.clone());
    fs::write(&temp, &bytes).map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    path_policy::publish_temp_path(&temp, target, true)?;
    guard.keep();
    Ok(())
}

// ── hfs_render_preview ──────────────────────────────────────────────────────

fn is_wav_path(raw: &str) -> bool {
    let path = Path::new(raw);
    path.is_absolute()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
}

pub(crate) async fn render_preview_value(
    shared: &Arc<Shared>,
    session_id: &str,
    cancel: CancellationToken,
    request: RenderPreviewRequest,
) -> Value {
    let started = Instant::now();
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let permissions = shared.permissions(&target.target_id);
    if request.track_selection.is_some() {
        return failure(
            McpErrorCode::McpUnsupportedInPlugin,
            "hfs_render_preview field 'track_selection' is not supported by the plug-in surface: explicit track selection policies are App/CLI-only; pass track_ids",
            json!({"field": "track_selection", "reason": "explicit track selection policies are App/CLI-only; pass track_ids", "surface": "plugin", "retryable": false}),
        );
    }
    let current = target.session.mcp_revision();
    if let Some(expected) = request.expected_revision.as_deref() {
        if expected != current {
            return revision_conflict(expected, &current);
        }
    }
    if let Err(value) = check_time_range(
        request.start_sec,
        request.end_sec,
        Some(MAX_PREVIEW_DURATION_SEC),
    ) {
        return value;
    }
    let sample_rate = request.sample_rate.unwrap_or(44_100);
    if let Err(value) = check_sample_rate(sample_rate) {
        return value;
    }
    if request.workspace.is_some() && request.output_wav_path.is_some() {
        return invalid_argument(
            "workspace",
            "workspace and output_wav_path are mutually exclusive",
        );
    }
    let mut warnings: Vec<&'static str> = Vec::new();
    if request.include_audio == Some(true) {
        warnings.push("include_audio_ignored_local_files_only");
    }
    let overwrite = request.overwrite == Some(true);
    let explicit_output = match request.output_wav_path.as_deref() {
        Some(raw) => {
            if !is_wav_path(raw) {
                return invalid_argument(
                    "output_wav_path",
                    "output_wav_path must be an absolute .wav path",
                );
            }
            match path_policy::ensure_allowed_output(
                &permissions,
                raw,
                "output_wav_path",
                overwrite,
            ) {
                Ok(path) => Some(path),
                Err(error) => return from_policy(error),
            }
        }
        None => None,
    };
    if let Err(value) = pcm_budget(
        request.end_sec - request.start_sec,
        sample_rate,
        "render_preview",
    ) {
        return value;
    }
    let _permit = match try_render_permit(shared) {
        Some(permit) => permit,
        None => return render_busy_value(),
    };
    if cancel.is_cancelled() {
        return cancelled_value();
    }
    let prepared = match snapshot_for(&target.session) {
        Ok(prepared) => prepared,
        Err(value) => return value,
    };
    if let Some(expected) = request.expected_revision.as_deref() {
        if prepared.revision != expected {
            return revision_conflict(expected, &prepared.revision);
        }
    }
    if let Some(path) = explicit_output.as_deref() {
        if let Err(error) = ensure_not_protected(&prepared.protected_paths, path) {
            return from_policy(error);
        }
    }
    let mut input = prepared.input;
    if let Some(filter) = request.track_ids.as_deref() {
        if let Err(error) = isolate_tracks(&mut input, filter, &target.session.namespace) {
            return from_policy(error);
        }
    }
    let apply_pitch_edit = request.apply_pitch_edit.unwrap_or(true);
    let include_midi_monitor = request.include_midi_monitor == Some(true);
    let start_sec = request.start_sec;
    let end_sec = request.end_sec;
    let revision = prepared.revision.clone();
    let cancel_flag = Arc::new(AtomicBool::new(cancel.is_cancelled()));
    let watcher = {
        let flag = cancel_flag.clone();
        let token = cancel.clone();
        tokio::spawn(async move {
            token.cancelled().await;
            flag.store(true, Ordering::Release);
        })
    };
    let render_flag = cancel_flag.clone();
    let joined = tokio::task::spawn_blocking(move || -> Result<(Vec<f32>, u16, bool), String> {
        if render_flag.load(Ordering::Acquire) {
            return Err("cancelled".into());
        }
        let (channels, mut samples) = input.render_window_interleaved(
            start_sec,
            end_sec,
            sample_rate,
            apply_pitch_edit,
            render_flag.clone(),
        )?;
        let mut midi_monitor = false;
        if include_midi_monitor {
            if let Some(timeline) = input.timeline.as_ref() {
                let schedule =
                    hifishifter_kernel::midi_preview::MidiPreviewSchedule::from_timeline(timeline);
                if !schedule.is_empty() {
                    let frames = samples.len() / usize::from(channels.max(1));
                    let mut scratch = vec![0.0f32; frames.saturating_mul(2)];
                    let start_frame = (start_sec.max(0.0) * sample_rate as f64).round() as u64;
                    let end_frame = start_frame.saturating_add(frames as u64);
                    hifishifter_kernel::midi_preview::mix_into_interleaved(
                        &mut scratch,
                        &schedule,
                        start_frame,
                        end_frame,
                        sample_rate,
                    );
                    for (target, sample) in samples.iter_mut().zip(scratch) {
                        *target += sample;
                    }
                    midi_monitor = true;
                }
            }
        }
        Ok((samples, channels, midi_monitor))
    })
    .await;
    watcher.abort();
    let (samples, channels, midi_monitor_included) = match joined {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            if cancel.is_cancelled() {
                return cancelled_value();
            }
            return failure(
                McpErrorCode::PreviewRenderFailed,
                format!("preview render failed: {error}"),
                json!({"retryable": true}),
            );
        }
        Err(error) => {
            return failure(
                McpErrorCode::PreviewRenderFailed,
                format!("preview render task failed: {error}"),
                json!({"retryable": true}),
            )
        }
    };
    if cancel.is_cancelled() {
        return cancelled_value();
    }
    let metrics = compute_metrics(&samples, sample_rate, channels);

    let mut job = if explicit_output.is_none() {
        match prepare_preview_job(shared, session_id, &permissions, request.workspace.as_ref()) {
            Ok(job) => Some(job),
            Err(error) => return from_policy(error),
        }
    } else {
        None
    };
    let target_path = match (&explicit_output, job.as_ref()) {
        (Some(path), _) => path.clone(),
        (None, Some(job)) => job.job_dir.join("preview.wav"),
        (None, None) => {
            return failure(
                McpErrorCode::SaveFailed,
                "preview output location is unavailable",
                json!({}),
            )
        }
    };
    let publish_overwrite = explicit_output.is_some() && overwrite;
    let (bytes, sha, frames) = match encode_and_publish(
        &target_path,
        &samples,
        channels,
        sample_rate,
        &OutputSpec::wav_32f(),
        publish_overwrite,
        cancel_flag.clone(),
    ) {
        Ok(value) => value,
        Err(error) => return from_policy(error),
    };

    let mut workspace_value = Value::Null;
    let mut manifest_path_value: Option<String> = None;
    if let Some(job) = job.as_mut() {
        let manifest = json!({
            "schema": PREVIEW_MANIFEST_SCHEMA,
            "version": 1,
            "kind": "render_preview",
            "surface": "plugin",
            "revision": revision,
            "target_id": target.target_id,
            "request_id": job.request_id.clone(),
            "created_at_unix_ms": now_unix_ms(),
            "window": {
                "start_sec": request.start_sec,
                "end_sec": request.end_sec,
                "duration_sec": request.end_sec - request.start_sec,
                "sample_rate": sample_rate,
                "channels": channels,
            },
            "start_sec": request.start_sec,
            "end_sec": request.end_sec,
            "sample_rate": sample_rate,
            "channels": channels,
            "apply_pitch_edit": apply_pitch_edit,
            "include_midi_monitor": midi_monitor_included,
            "local_file": true,
            "files": [{
                "path": path_policy::path_string(&target_path),
                "bytes": bytes,
                "sha256": sha,
                "frames": frames,
                "sample_rate": sample_rate,
                "channels": channels,
                "group_id": Value::Null,
            }],
        });
        if let Err(error) = write_json_atomic(&job.manifest_path, &manifest) {
            return from_policy(error);
        }
        job.commit();
        workspace_value = json!({
            "directory": job.directory.clone(),
            "job_dir": path_policy::path_string(&job.job_dir),
            "manifest_path": path_policy::path_string(&job.manifest_path),
            "request_id": job.request_id.clone(),
        });
        manifest_path_value = Some(path_policy::path_string(&job.manifest_path));
    }

    json!({
        "ok": true,
        "surface": "plugin",
        "revision": revision,
        "start_sec": request.start_sec,
        "end_sec": request.end_sec,
        "duration_sec": request.end_sec - request.start_sec,
        "render_elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
        "sample_rate": sample_rate,
        "channels": channels,
        "apply_pitch_edit": apply_pitch_edit,
        "include_midi_monitor": midi_monitor_included,
        "output_wav_path": path_policy::path_string(&target_path),
        "bytes_written": bytes,
        "sha256": sha,
        "frames": frames,
        "sample_format": "wav_float32",
        "local_file": true,
        "manifest_path": manifest_path_value,
        "workspace": workspace_value,
        "warnings": warnings,
        "metrics": metrics,
        "scope_note": "The preview covers this HiFiShifter document's mapped timeline, not the whole DAW project."
    })
}

// ── hfs_export_audio ────────────────────────────────────────────────────────

fn unsupported_export_field(field: &str, reason: &str) -> Value {
    failure(
        McpErrorCode::McpUnsupportedInPlugin,
        format!(
            "hfs_export_audio field '{field}' is not supported by the plug-in surface: {reason}"
        ),
        json!({"field": field, "reason": reason, "surface": "plugin", "retryable": false}),
    )
}

pub(crate) async fn export_audio_value(
    shared: &Arc<Shared>,
    session_id: &str,
    cancel: CancellationToken,
    request: ExportAudioRequest,
) -> Value {
    let started = Instant::now();
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let permissions = shared.permissions(&target.target_id);
    for (present, field, reason) in [
        (
            request.split_tracks_dir.is_some(),
            "split_tracks_dir",
            "split-track export is not available in the plug-in",
        ),
        (
            request.collect_media_dir.is_some(),
            "collect_media_dir",
            "media collection is not available in the plug-in",
        ),
        (
            request.project_copy_path.is_some(),
            "project_copy_path",
            "the plug-in has no .hshp project copy",
        ),
        (
            request.library_id.is_some() || request.phrase_ids.is_some(),
            "library_id/phrase_ids",
            "voicebank workflows are App-only",
        ),
    ] {
        if present {
            return unsupported_export_field(field, reason);
        }
    }
    if request.track_selection.is_some() {
        return unsupported_export_field(
            "track_selection",
            "explicit track selection policies are App/CLI-only; pass explicit track_ids in the plug-in",
        );
    }
    if request.track_ids.is_empty() {
        return invalid_argument(
            "track_ids",
            "track_ids must contain at least one explicit track",
        );
    }
    if let Err(value) = check_time_range(request.start_sec, request.end_sec, None) {
        return value;
    }
    let sample_rate = request.sample_rate.unwrap_or(44_100);
    if let Err(value) = check_sample_rate(sample_rate) {
        return value;
    }
    if let Some(target) = request.peak_guard_dbfs {
        if !target.is_finite() || !(-60.0..=0.0).contains(&target) {
            return invalid_argument(
                "peak_guard_dbfs",
                "peak_guard_dbfs must be finite and in -60..=0",
            );
        }
    }
    let (output_path, export_format) =
        match validate_audio_output_path(&request.output_path, request.format) {
            Ok(value) => value,
            Err(error) => return from_policy(error),
        };
    if export_format == AudioExportFormat::Mp3
        && !hifishifter_kernel::encode::MP3_SAMPLE_RATES.contains(&sample_rate)
    {
        return invalid_argument(
            "sample_rate",
            format!(
                "MP3 export does not support {sample_rate} Hz; use one of {:?}",
                hifishifter_kernel::encode::MP3_SAMPLE_RATES
            ),
        );
    }
    let spec = match build_output_spec(export_format, request.quality.as_ref()) {
        Ok(spec) => spec,
        Err(error) => return from_policy(error),
    };
    let overwrite = request.overwrite == Some(true);
    let output = match path_policy::ensure_allowed_output(
        &permissions,
        &output_path.to_string_lossy(),
        "output_path",
        overwrite,
    ) {
        Ok(path) => path,
        Err(error) => return from_policy(error),
    };
    if let Err(value) = pcm_budget(
        request.end_sec - request.start_sec,
        sample_rate,
        "export_audio",
    ) {
        return value;
    }
    let current = target.session.mcp_revision();
    if let Some(expected) = request.expected_revision.as_deref() {
        if expected != current {
            return revision_conflict(expected, &current);
        }
    }
    let _permit = match try_render_permit(shared) {
        Some(permit) => permit,
        None => return render_busy_value(),
    };
    if cancel.is_cancelled() {
        return cancelled_value();
    }
    let prepared = match snapshot_for(&target.session) {
        Ok(prepared) => prepared,
        Err(value) => return value,
    };
    if let Some(expected) = request.expected_revision.as_deref() {
        if prepared.revision != expected {
            return revision_conflict(expected, &prepared.revision);
        }
    }
    if let Err(error) = ensure_not_protected(&prepared.protected_paths, &output) {
        return from_policy(error);
    }
    let mut input = prepared.input;
    if let Err(error) = isolate_tracks(&mut input, &request.track_ids, &target.session.namespace) {
        return from_policy(error);
    }
    let apply_pitch_edit = request.apply_pitch_edit.unwrap_or(true);
    let start_sec = request.start_sec;
    let end_sec = request.end_sec;
    let revision = prepared.revision.clone();
    let cancel_flag = Arc::new(AtomicBool::new(cancel.is_cancelled()));
    let watcher = {
        let flag = cancel_flag.clone();
        let token = cancel.clone();
        tokio::spawn(async move {
            token.cancelled().await;
            flag.store(true, Ordering::Release);
        })
    };
    let render_flag = cancel_flag.clone();
    let joined = tokio::task::spawn_blocking(move || -> Result<(Vec<f32>, u16), String> {
        if render_flag.load(Ordering::Acquire) {
            return Err("cancelled".into());
        }
        input
            .render_window_interleaved(
                start_sec,
                end_sec,
                sample_rate,
                apply_pitch_edit,
                render_flag.clone(),
            )
            .map(|(channels, samples)| (samples, channels))
    })
    .await;
    watcher.abort();
    let (mut samples, channels) = match joined {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            if cancel.is_cancelled() {
                return cancelled_value();
            }
            return failure(
                McpErrorCode::PreviewRenderFailed,
                format!("audio export render failed: {error}"),
                json!({"retryable": true}),
            );
        }
        Err(error) => {
            return failure(
                McpErrorCode::PreviewRenderFailed,
                format!("audio export task failed: {error}"),
                json!({"retryable": true}),
            )
        }
    };
    if cancel.is_cancelled() {
        return cancelled_value();
    }
    let peak_guard_before = request
        .peak_guard_dbfs
        .map(|_| compute_metrics(&samples, sample_rate, channels));
    if let (Some(target_dbfs), Some(before)) = (request.peak_guard_dbfs, peak_guard_before.as_ref())
    {
        let peak_before = before["peak_linear"].as_f64().unwrap_or(0.0);
        let target = 10f64.powf(target_dbfs / 20.0);
        if peak_before > target && peak_before > 0.0 {
            let gain = target / peak_before;
            for sample in &mut samples {
                *sample = ((*sample as f64) * gain) as f32;
            }
        }
    }
    let (bytes, sha, frames) = match encode_and_publish(
        &output,
        &samples,
        channels,
        sample_rate,
        &spec,
        overwrite,
        cancel_flag.clone(),
    ) {
        Ok(value) => value,
        Err(error) => return from_policy(error),
    };
    let metrics = compute_metrics(&samples, sample_rate, channels);
    let format_name = match export_format {
        AudioExportFormat::Wav => "wav",
        AudioExportFormat::Mp3 => "mp3",
        AudioExportFormat::Flac => "flac",
    };
    let mut track_ids: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    for id in &request.track_ids {
        if seen.insert(id.clone()) {
            track_ids.push(id.clone());
        }
    }
    let peak_guard = request.peak_guard_dbfs.map(|target_dbfs| {
        let before = peak_guard_before
            .as_ref()
            .expect("peak_guard_before exists when peak_guard_dbfs is set");
        let before_peak = before["peak_linear"].as_f64().unwrap_or(0.0);
        let after_peak = metrics["peak_linear"].as_f64().unwrap_or(0.0);
        let gain = if before_peak > 0.0 {
            after_peak / before_peak
        } else {
            1.0
        };
        json!({
            "target_dbfs": target_dbfs,
            "peak_before_dbfs": before["peak_dbfs"],
            "peak_after_dbfs": metrics["peak_dbfs"],
            "applied_gain_db": if gain > 0.0 { 20.0 * gain.log10() } else { 0.0 },
            "clipped_after": metrics["clipped_samples"],
        })
    });
    let mut result = json!({
        "ok": true,
        "surface": "plugin",
        "snapshot_revision": revision,
        "start_sec": request.start_sec,
        "end_sec": request.end_sec,
        "sample_rate": sample_rate,
        "format": format_name,
        "quality": request.quality,
        "duration_sec": request.end_sec - request.start_sec,
        "output_path": path_policy::path_string(&output),
        "bytes_written": bytes,
        "sha256": sha,
        "participating_tracks": track_ids,
        "peak_linear": metrics["peak_linear"],
        "peak_dbfs": metrics["peak_dbfs"],
        "clipped_samples": metrics["clipped_samples"],
        "sample_frames_exported": frames,
        "apply_pitch_edit": apply_pitch_edit,
        "render_elapsed_ms": started.elapsed().as_secs_f64() * 1000.0,
        "scope_note": "The export covers only this HiFiShifter document's mapped timeline, not the whole DAW project."
    });
    if let Some(receipt) = peak_guard {
        result["peak_guard"] = receipt;
    }
    result
}

// ── hfs_export_midi ─────────────────────────────────────────────────────────

pub(crate) async fn export_midi_value(
    shared: &Arc<Shared>,
    session_id: &str,
    request: ExportMidiRequest,
) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let permissions = shared.permissions(&target.target_id);
    let overwrite = request.overwrite.unwrap_or(false);
    let output = match path_policy::ensure_allowed_output(
        &permissions,
        &request.output_path,
        "output_path",
        overwrite,
    ) {
        Ok(path) => path,
        Err(error) => return from_policy(error),
    };
    let extension_ok = output
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mid") || ext.eq_ignore_ascii_case("midi"));
    if !extension_ok {
        return invalid_argument(
            "output_path",
            "output_path must be an absolute .mid or .midi path",
        );
    }
    let current = target.session.mcp_revision();
    if let Some(expected) = request.expected_revision.as_deref() {
        if expected != current {
            return revision_conflict(expected, &current);
        }
    }
    let args = json!({
        "clipId": request.clip_id,
        "takeId": request.take_id,
        "noteIndices": request.note_indices,
    });
    let reply = match call_command(&target.session, "mcp_build_midi_export", args) {
        Ok(value) => value,
        Err(error) => {
            return failure(
                McpErrorCode::EditorTaskFailed,
                format!("MIDI export failed in the plug-in editor: {error}"),
                json!({"retryable": false}),
            )
        }
    };
    if reply.get("ok").and_then(Value::as_bool) == Some(false) {
        return reply;
    }
    let revision = reply
        .get("revision")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if let Some(expected) = request.expected_revision.as_deref() {
        if revision != expected {
            return revision_conflict(expected, &revision);
        }
    }
    let encoded = reply
        .get("bytes_base64")
        .and_then(Value::as_str)
        .unwrap_or_default();
    use base64::Engine as _;
    let bytes = match base64::engine::general_purpose::STANDARD.decode(encoded) {
        Ok(bytes) => bytes,
        Err(error) => {
            return failure(
                McpErrorCode::EditorTaskFailed,
                format!("MIDI export reply could not be decoded: {error}"),
                json!({"retryable": true}),
            )
        }
    };
    let (written, total_bytes, sha) = match path_policy::write_bytes_atomic(
        &permissions,
        &request.output_path,
        "output_path",
        &bytes,
        overwrite,
    ) {
        Ok(value) => value,
        Err(error) => return from_policy(error),
    };
    json!({
        "ok": true,
        "surface": "plugin",
        "snapshot_revision": revision,
        "clip_id": reply["clip_id"],
        "take_id": reply["take_id"],
        "output_path": path_policy::path_string(&written),
        "bytes_written": total_bytes,
        "sha256": sha,
        "note_count": reply["note_count"],
        "expression_count": reply["expression_count"],
        "start_sec": reply["start_sec"],
        "end_sec": reply["end_sec"],
        "selected_note_indices": request.note_indices,
    })
}

// ── pitch-line MIDI export (GAME-backed pitch-curve export) ────────────────

const PITCH_MIDI_EXPORT_COMMAND_TIMEOUT: std::time::Duration =
    std::time::Duration::from_secs(30 * 60);

struct TempMidiPath {
    path: PathBuf,
}

impl Drop for TempMidiPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn temporary_pitch_midi_path(parent: &Path) -> Result<TempMidiPath, Failure> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    for _ in 0..32 {
        let path = parent.join(format!(
            ".hfs-pitch-midi-{}-{}.mid",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(_) => return Ok(TempMidiPath { path }),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(Failure::new(
                    McpErrorCode::SaveFailed.as_str(),
                    error.to_string(),
                ))
            }
        }
    }
    Err(Failure::new(
        McpErrorCode::SaveFailed.as_str(),
        "could not allocate a temporary MIDI path",
    ))
}

fn validate_pitch_midi_tracks(tracks: &[PitchMidiExportTrack]) -> Result<(), Value> {
    if tracks.is_empty() {
        return Err(invalid_argument(
            "tracks",
            "tracks must contain at least one export range",
        ));
    }
    if tracks.len() > 4096 {
        return Err(failure(
            McpErrorCode::McpResourceLimit,
            "tracks exceeds the item budget (max 4096 ranges)",
            json!({"field": "tracks", "requested": tracks.len(), "limit": 4096}),
        ));
    }
    for (index, track) in tracks.iter().enumerate() {
        if track.track_id.trim().is_empty() || track.root_track_id.trim().is_empty() {
            return Err(invalid_argument(
                &format!("tracks[{index}]"),
                "tracks entries need both track_id and root_track_id",
            ));
        }
        if !track.start_sec.is_finite()
            || !track.end_sec.is_finite()
            || track.start_sec < 0.0
            || track.end_sec <= track.start_sec
        {
            return Err(invalid_argument(
                &format!("tracks[{index}]"),
                "tracks entries must have finite 0 <= start_sec < end_sec",
            ));
        }
    }
    Ok(())
}

fn pitch_midi_tracks_json(tracks: &[PitchMidiExportTrack]) -> Vec<Value> {
    tracks
        .iter()
        .map(|track| {
            json!({
                "trackId": track.track_id,
                "rootTrackId": track.root_track_id,
                "name": track.name.clone().unwrap_or_else(|| track.track_id.clone()),
                "startSec": track.start_sec,
                "endSec": track.end_sec,
                "clipId": track.clip_id,
            })
        })
        .collect()
}

fn pitch_midi_export_error_value(error: &str) -> Value {
    match error {
        "cancelled" => cancelled_value(),
        "pitch_midi_export_busy" => failure(
            McpErrorCode::McpBusy,
            "another pitch MIDI export is already running",
            json!({"retryable": true}),
        ),
        "no_pitch_data" => failure(
            McpErrorCode::PitchUnavailable,
            "the requested ranges contain no pitch data to export",
            json!({"retryable": false}),
        ),
        other => failure(
            McpErrorCode::EditorTaskFailed,
            format!("pitch MIDI export failed: {other}"),
            json!({"retryable": false}),
        ),
    }
}

pub(crate) async fn preview_pitch_midi_export_value(
    shared: &Arc<Shared>,
    session_id: &str,
    request: PreviewPitchMidiExportRequest,
) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    if let Err(value) = validate_pitch_midi_tracks(&request.tracks) {
        return value;
    }
    let args = json!({ "tracks": pitch_midi_tracks_json(&request.tracks) });
    let preview = match call_command(&target.session, "preview_pitch_midi_export", args) {
        Ok(value) => value,
        Err(error) => return command_error_value("hfs_preview_pitch_midi_export", error),
    };
    let tracks: Vec<Value> = preview
        .get("tracks")
        .and_then(Value::as_array)
        .map(|tracks| {
            tracks
                .iter()
                .map(|track| {
                    json!({
                        "name": track.get("name").cloned().unwrap_or(Value::Null),
                        "start_sec": track.get("startSec").cloned().unwrap_or(Value::Null),
                        "end_sec": track.get("endSec").cloned().unwrap_or(Value::Null),
                        "audio_covered_sec": track.get("audioCoveredSec").cloned().unwrap_or(Value::Null),
                        "audio_uncovered_sec": track.get("audioUncoveredSec").cloned().unwrap_or(Value::Null),
                        "game_window_count": track.get("gameWindowCount").cloned().unwrap_or(Value::Null),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    json!({
        "ok": true,
        "surface": "plugin",
        "snapshot_revision": target.session.mcp_revision(),
        "game_available": preview.get("gameAvailable").cloned().unwrap_or(json!(false)),
        "game_unavailable_reason": preview.get("gameUnavailableReason").cloned().unwrap_or(Value::Null),
        "total_sec": preview.get("totalSec").cloned().unwrap_or(json!(0.0)),
        "audio_covered_sec": preview.get("audioCoveredSec").cloned().unwrap_or(json!(0.0)),
        "audio_uncovered_sec": preview.get("audioUncoveredSec").cloned().unwrap_or(json!(0.0)),
        "game_window_count": preview.get("gameWindowCount").cloned().unwrap_or(json!(0)),
        "game_unit_count": preview.get("gameUnitCount").cloned().unwrap_or(json!(0)),
        "legacy_unit_count": preview.get("legacyUnitCount").cloned().unwrap_or(json!(0)),
        "tracks": tracks,
    })
}

pub(crate) async fn export_pitch_midi_value(
    shared: &Arc<Shared>,
    session_id: &str,
    cancel: CancellationToken,
    request: ExportPitchMidiRequest,
) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let permissions = shared.permissions(&target.target_id);
    let overwrite = request.overwrite.unwrap_or(false);
    let output = match path_policy::ensure_allowed_output(
        &permissions,
        &request.output_path,
        "output_path",
        overwrite,
    ) {
        Ok(path) => path,
        Err(error) => return from_policy(error),
    };
    let extension_ok = output
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mid") || ext.eq_ignore_ascii_case("midi"));
    if !extension_ok {
        return invalid_argument(
            "output_path",
            "output_path must be an absolute .mid or .midi path",
        );
    }
    let current = target.session.mcp_revision();
    if let Some(expected) = request.expected_revision.as_deref() {
        if expected != current {
            return revision_conflict(expected, &current);
        }
    }
    if let Err(value) = validate_pitch_midi_tracks(&request.tracks) {
        return value;
    }
    let timeline = match call_command(&target.session, "get_timeline_state_lite", json!({})) {
        Ok(value) => value,
        Err(error) => return command_error_value("hfs_export_pitch_midi", error),
    };
    let bpm = timeline.get("bpm").and_then(Value::as_f64).unwrap_or(120.0);
    let meta = match call_command(&target.session, "get_project_meta", json!({})) {
        Ok(value) => value,
        Err(error) => return command_error_value("hfs_export_pitch_midi", error),
    };
    let base_scale = meta
        .get("base_scale")
        .and_then(Value::as_str)
        .unwrap_or("C")
        .to_string();
    let beats_per_bar = meta
        .get("beats_per_bar")
        .and_then(Value::as_u64)
        .unwrap_or(4) as u32;
    let project_scale_notes =
        hifishifter_kernel::state::scale_notes_for_key(&base_scale).unwrap_or_default();
    let parent = match output.parent() {
        Some(parent) => parent,
        None => return invalid_argument("output_path", "output_path has no parent directory"),
    };
    let temp = match temporary_pitch_midi_path(parent) {
        Ok(temp) => temp,
        Err(error) => return from_policy(error),
    };
    let args = json!({
        "outputPath": path_policy::path_string(&temp.path),
        "tracks": pitch_midi_tracks_json(&request.tracks),
        "bpm": bpm,
        "beatsPerBar": beats_per_bar,
        "baseScale": base_scale,
        "projectScaleNotes": project_scale_notes,
        "segmentationMode": request.segmentation_mode,
        "exportSlidesAsPitchBend": request.export_slides_as_pitch_bend,
        "moveExportRegionToStart": request.move_export_region_to_start,
    });
    let session_for_export = target.session.clone();
    let cancel_watch = cancel.clone();
    let session_for_cancel = target.session.clone();
    let watcher = tokio::spawn(async move {
        cancel_watch.cancelled().await;
        if let Ok(reply) = session_for_cancel.submit_external("cancel_pitch_midi_export", json!({}))
        {
            let _ = reply.recv_timeout(std::time::Duration::from_secs(2));
        }
    });
    let joined = tokio::task::spawn_blocking(move || {
        call_command_with_timeout(
            &session_for_export,
            "export_pitch_to_midi",
            args,
            PITCH_MIDI_EXPORT_COMMAND_TIMEOUT,
        )
    })
    .await;
    watcher.abort();
    let value = match joined {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => {
            if cancel.is_cancelled() {
                return cancelled_value();
            }
            return failure(
                McpErrorCode::EditorTaskFailed,
                format!("pitch MIDI export failed in the plug-in editor: {error}"),
                json!({"retryable": false}),
            );
        }
        Err(error) => {
            return failure(
                McpErrorCode::EditorTaskFailed,
                format!("pitch MIDI export task failed: {error}"),
                json!({"retryable": true}),
            )
        }
    };
    if cancel.is_cancelled() {
        return cancelled_value();
    }
    if value.get("ok").and_then(Value::as_bool) != Some(true) {
        let error = value
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("pitch_midi_export_failed");
        return pitch_midi_export_error_value(error);
    }
    let bytes = match fs::read(&temp.path) {
        Ok(bytes) => bytes,
        Err(error) => {
            return failure(
                McpErrorCode::SaveFailed,
                format!("could not read the exported pitch MIDI: {error}"),
                json!({"retryable": false}),
            )
        }
    };
    let (written, total_bytes, sha) = match path_policy::write_bytes_atomic(
        &permissions,
        &request.output_path,
        "output_path",
        &bytes,
        overwrite,
    ) {
        Ok(value) => value,
        Err(error) => return from_policy(error),
    };
    json!({
        "ok": true,
        "surface": "plugin",
        "snapshot_revision": current,
        "output_path": path_policy::path_string(&written),
        "bytes_written": total_bytes,
        "sha256": sha,
        "note_count": value.get("noteCount").cloned().unwrap_or(json!(0)),
        "game_note_count": value.get("gameNoteCount").cloned().unwrap_or(json!(0)),
        "legacy_note_count": value.get("legacyNoteCount").cloned().unwrap_or(json!(0)),
        "game_window_count": value.get("gameWindowCount").cloned().unwrap_or(json!(0)),
        "fallback_range_count": value.get("fallbackRangeCount").cloned().unwrap_or(json!(0)),
        "warnings": value.get("warnings").cloned().unwrap_or(json!([])),
        "elapsed_ms": value.get("elapsedMs").cloned().unwrap_or(json!(0)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_timeline() -> hifishifter_kernel::state::TimelineState {
        serde_json::from_value(json!({
            "tracks": [
                {"id": "root", "name": "root", "order": 0},
                {"id": "child", "name": "child", "order": 1, "parent_id": "root"},
                {"id": "other", "name": "other", "order": 2}
            ],
            "clips": [
                {"id": "a", "track_id": "root", "name": "a", "start_sec": 0.0, "length_sec": 0.1,
                 "takes": [{"id": "ta", "source_path": "ara://a", "source_start_sec": 0.0, "source_end_sec": 0.1}]},
                {"id": "b", "track_id": "child", "name": "b", "start_sec": 0.0, "length_sec": 0.1,
                 "takes": [{"id": "tb", "source_path": "ara://b", "source_start_sec": 0.0, "source_end_sec": 0.1}]},
                {"id": "c", "track_id": "other", "name": "c", "start_sec": 0.0, "length_sec": 0.1,
                 "takes": [{"id": "tc", "source_path": "ara://c", "source_start_sec": 0.0, "source_end_sec": 0.1}]}
            ],
            "bpm": 120.0, "project_sec": 1.0
        }))
        .unwrap()
    }

    fn render_input(timeline: hifishifter_kernel::state::TimelineState) -> RenderInput {
        RenderInput {
            timeline: Some(timeline),
            regions: Vec::new(),
            sources: HashMap::new(),
            project_sample_rate: Some(44100.0),
            clip_parameters: std::collections::BTreeMap::new(),
            window: None,
            gain_scope: hifishifter_kernel::gain::GainScope::HostOwned,
        }
    }

    #[test]
    fn track_filter_keeps_descendants_for_a_root_and_excludes_siblings_for_a_child() {
        let mut input = render_input(fixture_timeline());
        isolate_tracks(&mut input, &["root".to_string()], "").unwrap();
        let timeline = input.timeline.as_ref().unwrap();
        let ids: Vec<&str> = timeline.clips.iter().map(|clip| clip.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["a", "b"],
            "a requested root includes its child clip"
        );
        let other = timeline
            .tracks
            .iter()
            .find(|track| track.id == "other")
            .unwrap();
        assert!(other.muted);

        let mut input = render_input(fixture_timeline());
        isolate_tracks(&mut input, &["child".to_string()], "").unwrap();
        let timeline = input.timeline.as_ref().unwrap();
        let ids: Vec<&str> = timeline.clips.iter().map(|clip| clip.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["b"],
            "a child request excludes its parent/sibling clips"
        );
        let root = timeline
            .tracks
            .iter()
            .find(|track| track.id == "root")
            .unwrap();
        assert!(!root.muted, "the parent chain stays unmuted for routing");
    }

    #[test]
    fn track_filter_reports_unknown_tracks_and_requires_a_mapped_timeline() {
        let mut input = render_input(fixture_timeline());
        let error = isolate_tracks(&mut input, &["missing".to_string()], "").unwrap_err();
        assert_eq!(error.code, "TRACK_NOT_FOUND");
        let mut input = render_input(fixture_timeline());
        let error = isolate_tracks(&mut input, &[], "").unwrap_err();
        assert_eq!(error.code, "INVALID_ARGUMENT");
        let mut input = render_input(fixture_timeline());
        input.timeline = None;
        let error = isolate_tracks(&mut input, &["root".to_string()], "").unwrap_err();
        assert_eq!(error.code, "MCP_UNSUPPORTED_IN_PLUGIN");
    }

    #[test]
    fn export_quality_is_validated_against_the_format() {
        let quality = AudioExportQuality {
            mp3_bitrate: Some(Mp3BitrateModeSpec::Cbr { bitrate_kbps: 128 }),
            ..Default::default()
        };
        assert_eq!(
            build_output_spec(AudioExportFormat::Wav, Some(&quality))
                .unwrap_err()
                .code,
            "INVALID_ARGUMENT"
        );
        assert!(build_output_spec(AudioExportFormat::Mp3, Some(&quality)).is_ok());
        let flac = AudioExportQuality {
            bit_depth: Some(AudioExportBitDepth::F32),
            ..Default::default()
        };
        assert_eq!(
            build_output_spec(AudioExportFormat::Flac, Some(&flac))
                .unwrap_err()
                .code,
            "INVALID_ARGUMENT"
        );
        let wav = build_output_spec(AudioExportFormat::Wav, None).unwrap();
        assert_eq!(wav.format, OutputFormat::Wav);
    }

    #[test]
    fn preview_metrics_report_peak_rms_and_clipping() {
        let samples = [0.5f32, 0.5, 0.0, 1.5, -0.5, -0.5];
        let metrics = compute_metrics(&samples, 44_100, 2);
        assert_eq!(metrics["clipped_samples"], 1);
        assert_eq!(metrics["non_finite_samples"], 0);
        let peak = metrics["peak_linear"].as_f64().unwrap();
        assert!((peak - 1.5).abs() < 1e-9);
        assert!(metrics["peak_dbfs"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn reset_does_not_release_a_live_render_permit() {
        let shared = Arc::new(Shared::default());
        let permit = try_render_permit(&shared).expect("first permit");
        assert!(try_render_permit(&shared).is_none(), "concurrency is one");
        // Disabling the Hub resets session state while a cancelled render may
        // still be winding down; the live permit must keep owning the slot.
        shared.reset();
        assert!(
            try_render_permit(&shared).is_none(),
            "reset must not clear a live render permit"
        );
        drop(permit);
        let permit = try_render_permit(&shared).expect("permit after drop");
        drop(permit);
    }

    #[test]
    fn preview_job_names_sanitize_request_ids_and_stay_in_the_base() {
        let dir = tempfile::tempdir().unwrap();
        let shared = Shared::default();
        let permissions = TargetPermissions {
            file_roots: vec![dir.path().to_string_lossy().into_owned()],
            ..Default::default()
        };
        let workspace = PreviewWorkspace {
            directory: dir.path().to_string_lossy().into_owned(),
            request_id: Some("../escape".into()),
            reel: Some(false),
        };
        let first = prepare_preview_job(&shared, "s", &permissions, Some(&workspace)).unwrap();
        let second = prepare_preview_job(&shared, "s", &permissions, Some(&workspace)).unwrap();
        assert_eq!(
            first.job_dir.parent(),
            Some(fs::canonicalize(dir.path()).unwrap().as_path())
        );
        assert_ne!(first.job_dir, second.job_dir);
        let name = first
            .job_dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(!name.contains('/') && !name.contains('\\'));
        let first_path = first.job_dir.clone();
        drop(first);
        assert!(
            !first_path.exists(),
            "uncommitted preview job is cleaned up"
        );
    }

    #[test]
    fn snapshot_capture_returns_a_revision_and_a_single_use_handle() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        let value = capture_snapshot(&editor).unwrap();
        assert_eq!(value["ok"], true, "{value}");
        let id = value["snapshot_id"].as_u64().unwrap();
        let prepared = take_snapshot(id).unwrap();
        assert_eq!(prepared.revision, value["revision"]);
        assert!(take_snapshot(id).is_none());
        model.session().close();
    }

    #[test]
    fn preview_render_writes_a_local_wav_and_manifest_in_an_authorized_workspace() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        let document_id = model.session().id;
        let dir = tempfile::tempdir().unwrap();
        let shared = Arc::new(Shared::default());
        let target_id = super::super::targets::target_id_for(document_id);
        shared.set_permissions(
            &target_id,
            TargetPermissions {
                file_roots: vec![dir.path().to_string_lossy().into_owned()],
                ..Default::default()
            },
        );
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let value = runtime.block_on(render_preview_value(
            &shared,
            "mcp-preview-test",
            CancellationToken::new(),
            RenderPreviewRequest {
                start_sec: 0.0,
                end_sec: 0.01,
                expected_revision: None,
                track_ids: None,
                track_selection: None,
                sample_rate: None,
                apply_pitch_edit: Some(false),
                output_wav_path: None,
                include_audio: None,
                workspace: Some(PreviewWorkspace {
                    directory: dir.path().to_string_lossy().into_owned(),
                    request_id: Some("preview-test".into()),
                    reel: None,
                }),
                overwrite: None,
                include_midi_monitor: None,
            },
        ));
        assert_eq!(value["ok"], true, "{value}");
        let wav = value["output_wav_path"].as_str().unwrap();
        assert!(Path::new(wav).is_file());
        assert!(Path::new(value["manifest_path"].as_str().unwrap()).is_file());
        assert_eq!(value["local_file"], true);
        assert_eq!(value["sample_rate"], 44_100);
        assert_eq!(value["surface"], "plugin");
        model.session().close();
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap()
    }

    fn shared_with_root(document_id: u64, dir: &Path) -> Arc<Shared> {
        let shared = Arc::new(Shared::default());
        let target_id = super::super::targets::target_id_for(document_id);
        shared.set_permissions(
            &target_id,
            TargetPermissions {
                file_roots: vec![dir.to_string_lossy().into_owned()],
                ..Default::default()
            },
        );
        shared
    }

    #[test]
    fn export_audio_writes_an_authorized_wav_for_the_explicit_track() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        let dir = tempfile::tempdir().unwrap();
        let shared = shared_with_root(model.session().id, dir.path());
        let track_id = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .tracks[0]
            .id
            .clone();
        let output = dir.path().join("mix.wav");
        let request = ExportAudioRequest {
            output_path: output.to_string_lossy().into_owned(),
            start_sec: 0.0,
            end_sec: 0.01,
            track_ids: vec![track_id],
            split_tracks_dir: None,
            sample_rate: None,
            apply_pitch_edit: Some(false),
            overwrite: None,
            collect_media_dir: None,
            expected_revision: None,
            library_id: None,
            phrase_ids: None,
            project_copy_path: None,
            format: Some(AudioExportFormat::Wav),
            quality: None,
            track_selection: None,
            peak_guard_dbfs: None,
        };
        let value = runtime().block_on(export_audio_value(
            &shared,
            "mcp-export-audio-test",
            CancellationToken::new(),
            request,
        ));
        assert_eq!(value["ok"], true, "{value}");
        assert!(output.is_file(), "export must write the authorized output");
        assert_eq!(value["format"], "wav");
        assert_eq!(value["sample_rate"], 44_100);
        assert!(value["bytes_written"].as_u64().unwrap() > 0);
        model.session().close();
    }

    #[test]
    fn export_audio_rejects_split_export_as_unsupported_in_plugin() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        let dir = tempfile::tempdir().unwrap();
        let shared = shared_with_root(model.session().id, dir.path());
        let request = ExportAudioRequest {
            output_path: dir.path().join("mix.wav").to_string_lossy().into_owned(),
            start_sec: 0.0,
            end_sec: 0.01,
            track_ids: vec!["track".into()],
            split_tracks_dir: Some(dir.path().to_string_lossy().into_owned()),
            sample_rate: None,
            apply_pitch_edit: None,
            overwrite: None,
            collect_media_dir: None,
            expected_revision: None,
            library_id: None,
            phrase_ids: None,
            project_copy_path: None,
            format: None,
            quality: None,
            track_selection: None,
            peak_guard_dbfs: None,
        };
        let value = runtime().block_on(export_audio_value(
            &shared,
            "mcp-export-audio-test",
            CancellationToken::new(),
            request,
        ));
        assert_eq!(value["ok"], false, "{value}");
        assert_eq!(value["code"], "MCP_UNSUPPORTED_IN_PLUGIN");
        assert!(!dir.path().join("mix.wav").exists());
        model.session().close();
    }

    #[test]
    fn export_audio_rejects_track_selection_as_unsupported_in_plugin() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        let dir = tempfile::tempdir().unwrap();
        let shared = shared_with_root(model.session().id, dir.path());
        let request = ExportAudioRequest {
            output_path: dir.path().join("mix.wav").to_string_lossy().into_owned(),
            start_sec: 0.0,
            end_sec: 0.01,
            track_ids: Vec::new(),
            split_tracks_dir: None,
            sample_rate: None,
            apply_pitch_edit: None,
            overwrite: None,
            collect_media_dir: None,
            expected_revision: None,
            library_id: None,
            phrase_ids: None,
            project_copy_path: None,
            format: None,
            quality: None,
            track_selection: Some(TrackSelectionSpec {
                scope: TrackSelectionScope::Audible,
                include_muted: None,
            }),
            peak_guard_dbfs: None,
        };
        let value = runtime().block_on(export_audio_value(
            &shared,
            "mcp-export-audio-test",
            CancellationToken::new(),
            request,
        ));
        assert_eq!(value["ok"], false, "{value}");
        assert_eq!(value["code"], "MCP_UNSUPPORTED_IN_PLUGIN");
        assert_eq!(value["details"]["field"], "track_selection");
        assert!(!dir.path().join("mix.wav").exists());
        model.session().close();
    }

    #[test]
    fn preview_render_rejects_track_selection_as_unsupported_in_plugin() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        let dir = tempfile::tempdir().unwrap();
        let shared = shared_with_root(model.session().id, dir.path());
        let value = runtime().block_on(render_preview_value(
            &shared,
            "mcp-preview-test",
            CancellationToken::new(),
            RenderPreviewRequest {
                start_sec: 0.0,
                end_sec: 0.01,
                expected_revision: None,
                track_ids: None,
                track_selection: Some(TrackSelectionSpec {
                    scope: TrackSelectionScope::Audible,
                    include_muted: None,
                }),
                sample_rate: None,
                apply_pitch_edit: Some(false),
                output_wav_path: None,
                include_audio: None,
                workspace: None,
                overwrite: None,
                include_midi_monitor: None,
            },
        ));
        assert_eq!(value["ok"], false, "{value}");
        assert_eq!(value["code"], "MCP_UNSUPPORTED_IN_PLUGIN");
        assert_eq!(value["details"]["field"], "track_selection");
        model.session().close();
    }

    #[test]
    fn export_midi_writes_authorized_mid_bytes_and_reports_a_receipt() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        editor.ensure_loaded(false).unwrap();
        let clip_id = {
            let mut timeline = editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let take = &mut timeline.clips[0].takes[0];
            take.midi_take = Some(hifishifter_kernel::midi_take::MidiTakeData {
                notes: vec![hifishifter_kernel::midi_import::MidiNoteEvent {
                    start_sec: 0.0,
                    end_sec: 0.05,
                    note: 60.0,
                    velocity: 96,
                    channel: 0,
                    muted: false,
                    release_velocity: 0,
                }],
                length_sec: 0.05,
                ..Default::default()
            });
            timeline.clips[0].id.clone()
        };
        let dir = tempfile::tempdir().unwrap();
        let shared = shared_with_root(model.session().id, dir.path());
        let output = dir.path().join("take.mid");
        let value = runtime().block_on(export_midi_value(
            &shared,
            "mcp-export-midi-test",
            ExportMidiRequest {
                clip_id,
                take_id: None,
                note_indices: None,
                output_path: output.to_string_lossy().into_owned(),
                overwrite: None,
                expected_revision: None,
            },
        ));
        assert_eq!(value["ok"], true, "{value}");
        assert_eq!(value["note_count"], 1);
        let bytes = fs::read(&output).unwrap();
        assert!(bytes.starts_with(b"MThd"), "must be a Standard MIDI File");
        assert_eq!(value["bytes_written"], bytes.len() as u64);
        model.session().close();
    }

    #[test]
    fn export_pitch_midi_writes_a_receipt_and_preview_reports_coverage() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        let (root_id, root_name) = {
            let mut timeline = editor
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let root = timeline
                .tracks
                .iter()
                .find(|track| track.parent_id.is_none())
                .expect("root track")
                .id
                .clone();
            let name = timeline
                .tracks
                .iter()
                .find(|track| track.id == root)
                .map(|track| track.name.clone())
                .unwrap_or_else(|| "Lead".into());
            timeline.ensure_params_for_root(&root);
            if let Some(params) = timeline.params_by_root_track.get_mut(&root) {
                params.pitch_orig = vec![60.0; 200];
                params.pitch_edit = vec![60.0; 200];
            }
            (root, name)
        };
        let dir = tempfile::tempdir().unwrap();
        let shared = shared_with_root(model.session().id, dir.path());
        let runtime = runtime();
        let track = PitchMidiExportTrack {
            track_id: root_id.clone(),
            root_track_id: root_id.clone(),
            name: Some(root_name),
            start_sec: 0.0,
            end_sec: 1.0,
            clip_id: None,
        };
        let preview = runtime.block_on(preview_pitch_midi_export_value(
            &shared,
            "mcp-pitch-midi-test",
            PreviewPitchMidiExportRequest {
                tracks: vec![track.clone()],
            },
        ));
        assert_eq!(preview["ok"], true, "{preview}");
        assert_eq!(preview["audio_covered_sec"], 0.0);
        assert_eq!(preview["legacy_unit_count"], 1);
        let output = dir.path().join("pitch.mid");
        let value = runtime.block_on(export_pitch_midi_value(
            &shared,
            "mcp-pitch-midi-test",
            CancellationToken::new(),
            ExportPitchMidiRequest {
                tracks: vec![track],
                output_path: output.to_string_lossy().into_owned(),
                segmentation_mode: PitchMidiSegmentationMode::Auto,
                export_slides_as_pitch_bend: false,
                move_export_region_to_start: false,
                overwrite: None,
                expected_revision: None,
            },
        ));
        assert_eq!(value["ok"], true, "{value}");
        assert!(value["note_count"].as_u64().unwrap() >= 1, "{value}");
        let bytes = fs::read(&output).unwrap();
        assert!(bytes.starts_with(b"MThd"), "must be a Standard MIDI File");
        assert_eq!(value["bytes_written"], bytes.len() as u64);
        model.session().close();
    }

    #[test]
    fn workspace_set_clear_and_outside_root_are_enforced() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        let dir = tempfile::tempdir().unwrap();
        let shared = shared_with_root(model.session().id, dir.path());
        let sub = dir.path().join("work");
        let value = workspace_value(
            &shared,
            "mcp-workspace-test",
            WorkspaceRequest {
                path: Some(sub.to_string_lossy().into_owned()),
                clear: None,
            },
        );
        assert_eq!(value["ok"], true, "{value}");
        assert_eq!(value["configured"], true);
        assert!(shared.workspace("mcp-workspace-test").is_some());
        let cleared = workspace_value(
            &shared,
            "mcp-workspace-test",
            WorkspaceRequest {
                path: None,
                clear: Some(true),
            },
        );
        assert_eq!(cleared["configured"], false);
        assert!(shared.workspace("mcp-workspace-test").is_none());

        let outside = std::env::temp_dir().join("hfs-plugin-mcp-workspace-outside");
        let denied = workspace_value(
            &shared,
            "mcp-workspace-test",
            WorkspaceRequest {
                path: Some(outside.to_string_lossy().into_owned()),
                clear: None,
            },
        );
        assert_eq!(denied["code"], "MCP_PATH_NOT_ALLOWED", "{denied}");
        model.session().close();
    }

    #[test]
    fn preview_accepts_the_mcp_namespaced_track_id_for_track_filtering() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        let track_id = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .tracks[0]
            .id
            .clone();
        let dir = tempfile::tempdir().unwrap();
        let shared = shared_with_root(model.session().id, dir.path());
        let value = runtime().block_on(render_preview_value(
            &shared,
            "mcp-preview-test",
            CancellationToken::new(),
            RenderPreviewRequest {
                start_sec: 0.0,
                end_sec: 0.01,
                expected_revision: None,
                track_ids: Some(vec![track_id]),
                track_selection: None,
                sample_rate: None,
                apply_pitch_edit: Some(false),
                output_wav_path: Some(
                    dir.path()
                        .join("preview.wav")
                        .to_string_lossy()
                        .into_owned(),
                ),
                include_audio: None,
                workspace: None,
                overwrite: None,
                include_midi_monitor: None,
            },
        ));
        assert_eq!(value["ok"], true, "{value}");
        model.session().close();
    }
}
