//! Timeline validation — pure, read-only structural and media checks.
//!
//! This module is the shared implementation behind `hfs validate` and the
//! `hfs_validate` MCP tool. It never mutates the timeline and never repairs
//! anything: callers get a deterministic list of findings and decide.
//!
//! Determinism: findings are emitted in a fixed order (tracks → clips → takes →
//! curves → tempo map → project), so repeated runs on the same state always
//! produce byte-identical JSON.

use crate::state::TimelineState;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Upper bound for any timeline time value (24 h) — mirrors the MCP contract.
pub const MAX_TIMELINE_SEC: f64 = 86_400.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Error,
    Warning,
}

impl Severity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationFinding {
    pub severity: Severity,
    pub code: String,
    pub message: String,
    /// JSON-pointer-like location, e.g. `tracks[2].parent_id` or `clips[7].takes[0].source_path`.
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ValidationSummary {
    pub tracks: usize,
    pub clips: usize,
    pub takes: usize,
    pub duration_sec: f64,
    pub missing_media: usize,
    pub errors: usize,
    pub warnings: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationReport {
    pub ok: bool,
    pub summary: ValidationSummary,
    pub findings: Vec<ValidationFinding>,
}

#[derive(Debug, Clone, Default)]
pub struct ValidationOptions {
    /// Treat warnings as errors (the caller still sees the original severity).
    pub strict: bool,
    /// Probe each referenced media file's header for existence and duration.
    pub check_media: bool,
    /// Compare the recorded `source_file_fingerprint` against the file on disk.
    pub check_hashes: bool,
}

impl ValidationReport {
    /// Build the report from an already-ordered finding list.
    pub fn from_findings(
        findings: Vec<ValidationFinding>,
        summary: ValidationSummary,
        strict: bool,
    ) -> Self {
        let errors = findings
            .iter()
            .filter(|f| f.severity == Severity::Error)
            .count();
        let warnings = findings
            .iter()
            .filter(|f| f.severity == Severity::Warning)
            .count();
        let ok = errors == 0 && (!strict || warnings == 0);
        let mut summary = summary;
        summary.errors = errors;
        summary.warnings = warnings;
        Self {
            ok,
            summary,
            findings,
        }
    }
}

/// Validate a timeline without media probing (the default; no I/O).
pub fn validate_timeline(timeline: &TimelineState) -> ValidationReport {
    validate_timeline_with(timeline, &ValidationOptions::default())
}

/// Validate a timeline, optionally probing media files.
pub fn validate_timeline_with(
    timeline: &TimelineState,
    options: &ValidationOptions,
) -> ValidationReport {
    let mut findings = Vec::new();
    let mut missing_media = 0usize;

    validate_tracks(timeline, &mut findings);
    validate_clips(timeline, options, &mut findings, &mut missing_media);
    validate_curves(timeline, &mut findings);
    validate_tempo_map(timeline, &mut findings);
    validate_project(timeline, &mut findings);

    let summary = ValidationSummary {
        tracks: timeline.tracks.len(),
        clips: timeline.clips.len(),
        takes: timeline.clips.iter().map(|c| c.takes.len().max(1)).sum(),
        duration_sec: latest_clip_end_sec(timeline),
        missing_media,
        errors: 0,
        warnings: 0,
    };
    ValidationReport::from_findings(findings, summary, options.strict)
}

fn push_error(
    findings: &mut Vec<ValidationFinding>,
    code: &str,
    message: impl Into<String>,
    path: impl Into<String>,
    object_id: Option<&str>,
) {
    findings.push(ValidationFinding {
        severity: Severity::Error,
        code: code.to_owned(),
        message: message.into(),
        path: path.into(),
        object_id: object_id.map(str::to_owned),
        details: None,
    });
}

fn push_warning(
    findings: &mut Vec<ValidationFinding>,
    code: &str,
    message: impl Into<String>,
    path: impl Into<String>,
    object_id: Option<&str>,
) {
    findings.push(ValidationFinding {
        severity: Severity::Warning,
        code: code.to_owned(),
        message: message.into(),
        path: path.into(),
        object_id: object_id.map(str::to_owned),
        details: None,
    });
}

/// End of the last clip in project seconds (the value the App uses for
/// "project length" defaults). Returns 0 for an empty timeline.
pub fn latest_clip_end_sec(timeline: &TimelineState) -> f64 {
    timeline
        .clips
        .iter()
        .map(|clip| clip.start_sec + clip.length_sec)
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::max)
}

fn validate_tracks(timeline: &TimelineState, findings: &mut Vec<ValidationFinding>) {
    let mut seen: HashMap<&str, usize> = HashMap::new();
    for (index, track) in timeline.tracks.iter().enumerate() {
        if track.id.trim().is_empty() {
            push_error(
                findings,
                "TRACK_ID_EMPTY",
                "track id is empty",
                format!("tracks[{index}].id"),
                None,
            );
        }
        if let Some(first) = seen.insert(track.id.as_str(), index) {
            push_error(
                findings,
                "TRACK_ID_DUPLICATE",
                format!(
                    "track id '{}' is used by tracks[{first}] and tracks[{index}]",
                    track.id
                ),
                format!("tracks[{index}].id"),
                Some(&track.id),
            );
        }
        if track.name.trim().is_empty() {
            push_warning(
                findings,
                "TRACK_NAME_EMPTY",
                "track name is empty",
                format!("tracks[{index}].name"),
                Some(&track.id),
            );
        }
        if !track.volume.is_finite() {
            push_error(
                findings,
                "TRACK_VOLUME_INVALID",
                "track volume is not finite",
                format!("tracks[{index}].volume"),
                Some(&track.id),
            );
        }
        if let Some(parent) = track.parent_id.as_deref() {
            if parent == track.id {
                push_error(
                    findings,
                    "TRACK_PARENT_SELF",
                    "track is its own parent",
                    format!("tracks[{index}].parent_id"),
                    Some(&track.id),
                );
            } else if !timeline.tracks.iter().any(|t| t.id == parent) {
                push_error(
                    findings,
                    "TRACK_PARENT_MISSING",
                    format!("parent track '{parent}' does not exist"),
                    format!("tracks[{index}].parent_id"),
                    Some(&track.id),
                );
            }
        }
    }

    // Cycle detection: walk each parent chain with a visited set.
    for (index, track) in timeline.tracks.iter().enumerate() {
        let mut cursor = track.parent_id.as_deref();
        let mut visited: HashSet<&str> = HashSet::new();
        visited.insert(track.id.as_str());
        while let Some(parent) = cursor {
            if !visited.insert(parent) {
                push_error(
                    findings,
                    "TRACK_PARENT_CYCLE",
                    format!("track hierarchy cycle reaches '{}'", parent),
                    format!("tracks[{index}].parent_id"),
                    Some(&track.id),
                );
                break;
            }
            cursor = timeline
                .tracks
                .iter()
                .find(|t| t.id == parent)
                .and_then(|t| t.parent_id.as_deref());
        }
    }

    // Orphan params blocks: params_by_root_track must name a real root track.
    for key in timeline.params_by_root_track.keys() {
        if !timeline.tracks.iter().any(|t| t.id == *key) {
            push_warning(
                findings,
                "PARAMS_ORPHAN_ROOT",
                format!("parameter block for unknown root track '{key}'"),
                "params_by_root_track",
                Some(key),
            );
        }
    }
}

fn validate_clips(
    timeline: &TimelineState,
    options: &ValidationOptions,
    findings: &mut Vec<ValidationFinding>,
    missing_media: &mut usize,
) {
    let track_ids: HashSet<&str> = timeline.tracks.iter().map(|t| t.id.as_str()).collect();
    let mut seen_clip_ids: HashMap<&str, usize> = HashMap::new();

    for (index, clip) in timeline.clips.iter().enumerate() {
        if clip.id.trim().is_empty() {
            push_error(
                findings,
                "CLIP_ID_EMPTY",
                "clip id is empty",
                format!("clips[{index}].id"),
                None,
            );
        }
        if let Some(first) = seen_clip_ids.insert(clip.id.as_str(), index) {
            push_error(
                findings,
                "CLIP_ID_DUPLICATE",
                format!(
                    "clip id '{}' is used by clips[{first}] and clips[{index}]",
                    clip.id
                ),
                format!("clips[{index}].id"),
                Some(&clip.id),
            );
        }
        if !track_ids.contains(clip.track_id.as_str()) {
            push_error(
                findings,
                "CLIP_TRACK_MISSING",
                format!("clip track '{}' does not exist", clip.track_id),
                format!("clips[{index}].track_id"),
                Some(&clip.id),
            );
        }
        if !clip.start_sec.is_finite() || clip.start_sec < 0.0 {
            push_error(
                findings,
                "CLIP_START_INVALID",
                "clip start_sec must be finite and >= 0",
                format!("clips[{index}].start_sec"),
                Some(&clip.id),
            );
        }
        if !clip.length_sec.is_finite() || clip.length_sec <= 0.0 {
            push_error(
                findings,
                "CLIP_LENGTH_INVALID",
                "clip length_sec must be finite and > 0",
                format!("clips[{index}].length_sec"),
                Some(&clip.id),
            );
        }
        if clip.start_sec + clip.length_sec > MAX_TIMELINE_SEC {
            push_error(
                findings,
                "CLIP_BEYOND_MAX_TIME",
                "clip ends beyond the 24h timeline limit",
                format!("clips[{index}]"),
                Some(&clip.id),
            );
        }
        if !clip.clip_playback_rate.is_finite()
            || clip.clip_playback_rate < 0.1
            || clip.clip_playback_rate > 10.0
        {
            push_error(
                findings,
                "CLIP_PLAYBACK_RATE_RANGE",
                "clip playback rate is outside 0.1..10.0",
                format!("clips[{index}].clip_playback_rate"),
                Some(&clip.id),
            );
        }

        if clip.takes.is_empty() {
            // Legacy clips without a take array are still legal: the flat fields
            // are the active take projection.
            validate_take_projection(
                timeline,
                clip,
                index,
                None,
                options,
                findings,
                missing_media,
            );
        } else {
            let mut take_ids: HashSet<&str> = HashSet::new();
            for (take_index, take) in clip.takes.iter().enumerate() {
                if take.id.trim().is_empty() {
                    push_error(
                        findings,
                        "TAKE_ID_EMPTY",
                        "take id is empty",
                        format!("clips[{index}].takes[{take_index}].id"),
                        Some(&clip.id),
                    );
                }
                if !take_ids.insert(take.id.as_str()) {
                    push_error(
                        findings,
                        "TAKE_ID_DUPLICATE",
                        format!("duplicate take id '{}'", take.id),
                        format!("clips[{index}].takes[{take_index}].id"),
                        Some(&clip.id),
                    );
                }
                if !take.playback_rate.is_finite()
                    || take.playback_rate < 0.1
                    || take.playback_rate > 10.0
                {
                    push_error(
                        findings,
                        "TAKE_PLAYBACK_RATE_RANGE",
                        "take playback rate is outside 0.1..10.0",
                        format!("clips[{index}].takes[{take_index}].playback_rate"),
                        Some(&clip.id),
                    );
                }
                if !take.source_start_sec.is_finite() || take.source_start_sec < 0.0 {
                    push_error(
                        findings,
                        "TAKE_SOURCE_WINDOW_INVALID",
                        "take source_start_sec must be finite and >= 0",
                        format!("clips[{index}].takes[{take_index}].source_start_sec"),
                        Some(&clip.id),
                    );
                }
                if !take.source_end_sec.is_finite() || take.source_end_sec < take.source_start_sec {
                    push_error(
                        findings,
                        "TAKE_SOURCE_WINDOW_INVALID",
                        "take source_end_sec must be finite and >= source_start_sec",
                        format!("clips[{index}].takes[{take_index}].source_end_sec"),
                        Some(&clip.id),
                    );
                }
            }
            match clip.active_take_id.as_deref() {
                None => push_error(
                    findings,
                    "CLIP_ACTIVE_TAKE_MISSING",
                    "clip has takes but no active_take_id",
                    format!("clips[{index}].active_take_id"),
                    Some(&clip.id),
                ),
                Some(active) if !clip.takes.iter().any(|t| t.id == active) => push_error(
                    findings,
                    "CLIP_ACTIVE_TAKE_MISSING",
                    format!("active_take_id '{active}' does not exist in this clip's takes"),
                    format!("clips[{index}].active_take_id"),
                    Some(&clip.id),
                ),
                _ => {}
            }
            // R2-07: every take's media window must be valid, not just the
            // active one — switching takes must not surface a hidden failure.
            for take in &clip.takes {
                validate_take_media(
                    timeline,
                    clip,
                    index,
                    take,
                    options,
                    findings,
                    missing_media,
                );
            }
        }

        if let Some(take) = &clip.midi_take {
            validate_midi_take(take, index, clip, findings);
        }
    }
}

/// Legacy projection check for clips that predate the take array.
fn validate_take_projection(
    timeline: &TimelineState,
    clip: &crate::state::Clip,
    index: usize,
    _take_index: Option<usize>,
    options: &ValidationOptions,
    findings: &mut Vec<ValidationFinding>,
    missing_media: &mut usize,
) {
    if let Some(path) = clip.source_path.as_deref() {
        if path.trim().is_empty() {
            push_warning(
                findings,
                "MEDIA_SOURCE_EMPTY",
                "clip source path is empty",
                format!("clips[{index}].source_path"),
                Some(&clip.id),
            );
        } else if options.check_media {
            check_media_file(path, clip, index, None, options, findings, missing_media);
        }
    }
    let _ = timeline;
}

fn validate_take_media(
    timeline: &TimelineState,
    clip: &crate::state::Clip,
    index: usize,
    take: &crate::state::ClipTake,
    options: &ValidationOptions,
    findings: &mut Vec<ValidationFinding>,
    missing_media: &mut usize,
) {
    if take.midi_take.is_some() {
        return;
    }
    let Some(path) = take.source_path.as_deref() else {
        push_warning(
            findings,
            "MEDIA_SOURCE_EMPTY",
            "take has no source_path",
            format!(
                "clips[{index}].takes[{}].source_path",
                take_index_of(clip, take)
            ),
            Some(&clip.id),
        );
        return;
    };
    if path.trim().is_empty() {
        push_warning(
            findings,
            "MEDIA_SOURCE_EMPTY",
            "take source_path is empty",
            format!(
                "clips[{index}].takes[{}].source_path",
                take_index_of(clip, take)
            ),
            Some(&clip.id),
        );
        return;
    }
    if options.check_media {
        check_media_file(
            path,
            clip,
            index,
            Some(take),
            options,
            findings,
            missing_media,
        );
    }
    let _ = timeline;
}

fn take_index_of(clip: &crate::state::Clip, take: &crate::state::ClipTake) -> usize {
    clip.takes
        .iter()
        .position(|t| std::ptr::eq(t, take))
        .unwrap_or(0)
}

fn check_media_file(
    path: &str,
    clip: &crate::state::Clip,
    index: usize,
    take: Option<&crate::state::ClipTake>,
    options: &ValidationOptions,
    findings: &mut Vec<ValidationFinding>,
    missing_media: &mut usize,
) {
    let where_path = match take {
        Some(t) => format!(
            "clips[{index}].takes[{}].source_path",
            take_index_of(clip, t)
        ),
        None => format!("clips[{index}].source_path"),
    };
    let file = std::path::Path::new(path);
    if !file.exists() {
        *missing_media += 1;
        push_error(
            findings,
            "MEDIA_MISSING",
            format!("audio file not found: {path}"),
            where_path.clone(),
            Some(&clip.id),
        );
        return;
    }
    let Some(info) = crate::audio_utils::try_read_audio_header_only(file) else {
        push_error(
            findings,
            "MEDIA_UNREADABLE",
            format!("cannot read audio header: {path}"),
            where_path.clone(),
            Some(&clip.id),
        );
        return;
    };
    if let Some(take) = take {
        if take.source_end_sec > info.duration_sec + 1e-3 {
            push_error(
                findings,
                "MEDIA_WINDOW_OUT_OF_RANGE",
                format!(
                    "source window end {} exceeds media duration {}",
                    take.source_end_sec, info.duration_sec
                ),
                where_path.clone(),
                Some(&clip.id),
            );
        }
        if options.check_hashes {
            if let Some(recorded) = take.source_file_fingerprint {
                if let Some(actual) = crate::audio_utils::compute_file_fingerprint(file) {
                    if actual != recorded {
                        push_error(
                            findings,
                            "MEDIA_HASH_MISMATCH",
                            "source file fingerprint does not match the recorded fingerprint",
                            where_path.clone(),
                            Some(&clip.id),
                        );
                    }
                }
            }
        }
    }
}

fn validate_curves(timeline: &TimelineState, findings: &mut Vec<ValidationFinding>) {
    for (root, params) in &timeline.params_by_root_track {
        let path = format!("params_by_root_track[{root}]");
        let pairs: [(&str, &Vec<f32>, &Vec<f32>); 2] = [
            ("pitch", &params.pitch_orig, &params.pitch_edit),
            ("tension", &params.tension_orig, &params.tension_edit),
        ];
        for (name, orig, edit) in pairs {
            if !orig.is_empty() && !edit.is_empty() && orig.len() != edit.len() {
                // Storage-window normalization (load boundary / next write)
                // pads the analysis baseline to the user curve; it is not a
                // user-fixable data error. Keep a diagnostic warning instead
                // of blocking for_render_ready.
                push_warning(
                    findings,
                    "CURVE_WINDOW_NORMALIZED",
                    format!(
                        "{name}_orig has {} frames but {name}_edit has {}; the baseline will be normalized to the user-curve storage window",
                        orig.len(),
                        edit.len()
                    ),
                    format!("{path}.{name}_edit"),
                    Some(root),
                );
            }
            for (label, values) in [("orig", orig), ("edit", edit)] {
                if values.iter().any(|v| !v.is_finite()) {
                    push_error(
                        findings,
                        "CURVE_VALUE_NOT_FINITE",
                        format!("{name}_{label} contains NaN or infinite values"),
                        format!("{path}.{name}_{label}"),
                        Some(root),
                    );
                }
            }
        }
        for (name, curve) in &params.extra_curves {
            if curve.iter().any(|v| !v.is_finite()) {
                push_error(
                    findings,
                    "CURVE_VALUE_NOT_FINITE",
                    format!("curve '{name}' contains NaN or infinite values"),
                    format!("{path}.extra_curves[{name}]"),
                    Some(root),
                );
            }
        }
        for (name, value) in &params.extra_params {
            if !value.is_finite() {
                push_error(
                    findings,
                    "PARAM_VALUE_NOT_FINITE",
                    format!("static parameter '{name}' is not finite"),
                    format!("{path}.extra_params[{name}]"),
                    Some(root),
                );
            }
        }
        if !params.frame_period_ms.is_finite() || params.frame_period_ms <= 0.0 {
            push_error(
                findings,
                "FRAME_PERIOD_INVALID",
                "frame_period_ms must be finite and > 0",
                format!("{path}.frame_period_ms"),
                Some(root),
            );
        }
    }
}

fn validate_tempo_map(timeline: &TimelineState, findings: &mut Vec<ValidationFinding>) {
    if !timeline.bpm.is_finite() || timeline.bpm <= 0.0 {
        push_error(
            findings,
            "BPM_INVALID",
            "timeline bpm must be finite and > 0",
            "bpm",
            None,
        );
    }
    let Some(points) = timeline.tempo_map.as_ref() else {
        return;
    };
    if points.is_empty() {
        push_warning(
            findings,
            "TEMPO_MAP_EMPTY",
            "tempo_map is present but empty",
            "tempo_map",
            None,
        );
        return;
    }
    if (points[0].position_sec).abs() > 1e-6 {
        push_error(
            findings,
            "TEMPO_MAP_FIRST_NOT_ZERO",
            "tempo map must start at 0 seconds",
            "tempo_map[0].position_sec",
            None,
        );
    }
    let mut previous = f64::NEG_INFINITY;
    for (index, point) in points.iter().enumerate() {
        if !point.position_sec.is_finite() || point.position_sec < 0.0 {
            push_error(
                findings,
                "TEMPO_MAP_POSITION_INVALID",
                "tempo point position must be finite and >= 0",
                format!("tempo_map[{index}].position_sec"),
                None,
            );
        }
        if point.position_sec <= previous {
            push_error(
                findings,
                "TEMPO_MAP_NOT_SORTED",
                "tempo map positions must be strictly increasing",
                format!("tempo_map[{index}].position_sec"),
                None,
            );
        }
        previous = point.position_sec;
        if !point.bpm.is_finite() || point.bpm < 10.0 || point.bpm > 960.0 {
            push_error(
                findings,
                "TEMPO_MAP_BPM_RANGE",
                "tempo point bpm must be within 10..960",
                format!("tempo_map[{index}].bpm"),
                None,
            );
        }
        if let Some(n) = point.numerator {
            if !(1..=32).contains(&n) {
                push_error(
                    findings,
                    "TEMPO_MAP_TIME_SIGNATURE_INVALID",
                    "numerator must be within 1..32",
                    format!("tempo_map[{index}].numerator"),
                    None,
                );
            }
        }
        if let Some(d) = point.denominator {
            if !matches!(d, 1 | 2 | 4 | 8 | 16 | 32) {
                push_error(
                    findings,
                    "TEMPO_MAP_TIME_SIGNATURE_INVALID",
                    "denominator must be a power of two in 1..32",
                    format!("tempo_map[{index}].denominator"),
                    None,
                );
            }
        }
        if let Some(scale) = &point.scale {
            if let Some(notes) = &scale.notes {
                if notes.iter().any(|n| *n >= 12) {
                    push_error(
                        findings,
                        "SCALE_NOTE_INVALID",
                        "scale notes must be in 0..11",
                        format!("tempo_map[{index}].scale.notes"),
                        None,
                    );
                }
            }
        }
    }
}

fn validate_project(timeline: &TimelineState, findings: &mut Vec<ValidationFinding>) {
    if !timeline.project_sec.is_finite() || timeline.project_sec < 0.0 {
        push_error(
            findings,
            "PROJECT_LENGTH_INVALID",
            "project_sec must be finite and >= 0",
            "project_sec",
            None,
        );
    }
    let end = latest_clip_end_sec(timeline);
    if timeline.project_sec + 1e-6 < end {
        push_warning(
            findings,
            "PROJECT_LENGTH_SHORTER_THAN_CLIPS",
            format!(
                "project_sec {} is shorter than the last clip end {end}",
                timeline.project_sec
            ),
            "project_sec",
            None,
        );
    }
    if timeline.project_sec > MAX_TIMELINE_SEC {
        push_error(
            findings,
            "PROJECT_LENGTH_TOO_LONG",
            "project_sec exceeds the 24h limit",
            "project_sec",
            None,
        );
    }
}

fn validate_midi_take(
    take: &crate::midi_take::MidiTakeData,
    clip_index: usize,
    clip: &crate::state::Clip,
    findings: &mut Vec<ValidationFinding>,
) {
    if !take.length_sec.is_finite() || take.length_sec < 0.0 {
        push_error(
            findings,
            "MIDI_TAKE_LENGTH_INVALID",
            "MIDI take length must be finite and >= 0",
            format!("clips[{clip_index}].midi_take.length_sec"),
            Some(&clip.id),
        );
    }
    for (note_index, note) in take.notes.iter().enumerate() {
        if !note.start_sec.is_finite()
            || !note.end_sec.is_finite()
            || note.start_sec < 0.0
            || note.end_sec < note.start_sec
        {
            push_error(
                findings,
                "MIDI_NOTE_TIME_INVALID",
                "MIDI note time range is invalid",
                format!("clips[{clip_index}].midi_take.notes[{note_index}]"),
                Some(&clip.id),
            );
        }
        if note.end_sec > take.length_sec + 1e-6 {
            push_warning(
                findings,
                "MIDI_NOTE_BEYOND_LENGTH",
                "MIDI note ends beyond the take length",
                format!("clips[{clip_index}].midi_take.notes[{note_index}]"),
                Some(&clip.id),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_wav(path: &std::path::Path, seconds: f32) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 44_100,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for _ in 0..(44_100.0 * seconds) as u32 {
            writer.write_sample(0i16).unwrap();
        }
        writer.finalize().unwrap();
    }

    /// R2-07: an inactive take's out-of-range window must not hide behind the
    /// active take; the finding path names the exact take.
    #[test]
    fn every_take_window_is_validated_not_only_the_active_one() {
        let dir = std::env::temp_dir().join(format!("hfs-validation-takes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("one-second.wav");
        write_wav(&wav, 1.0);

        let mut tl = TimelineState::default();
        let track = tl.tracks[0].id.clone();
        let clip_id = tl.add_clip(
            Some(track),
            Some("Multi".into()),
            Some(0.0),
            Some(1.0),
            Some(wav.to_string_lossy().to_string()),
        );
        {
            let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
            let mut short = clip.active_take().clone();
            short.id = "short-take".into();
            short.source_start_sec = 0.0;
            short.source_end_sec = 5.0;
            clip.add_take(short);
        }
        let report = validate_timeline_with(
            &tl,
            &ValidationOptions {
                check_media: true,
                ..Default::default()
            },
        );
        let finding = report
            .findings
            .iter()
            .find(|f| f.code == "MEDIA_WINDOW_OUT_OF_RANGE")
            .expect("inactive take window must be reported");
        assert_eq!(finding.path, "clips[0].takes[1].source_path");
        assert_eq!(finding.object_id.as_deref(), Some(clip_id.as_str()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
