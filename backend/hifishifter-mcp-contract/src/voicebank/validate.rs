//! Full v1 publish validation: in-memory contract semantics, manifest/marks
//! consistency, relative-path containment/symlink checks, WAV metadata and
//! full-file SHA-256 verification. All problems are collected in one pass.

use super::issue::{ValidationIssue, VoicebankErrorCode, VoicebankIssueCode};
use super::types::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

pub const TIME_EPS: f64 = 1e-9;

/// Complete validation result of one `voicebank.json` and all referenced files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryValidationReport {
    pub ok: bool,
    pub manifest_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    pub issues: Vec<ValidationIssue>,
}

/// Read-only WAV metadata derived from the actual published media file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WavInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
    pub duration_sec: f64,
}

/// Streaming SHA-256 of the complete file bytes, lowercase 64-char hex.
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

/// SHA-256 of bytes, lowercase 64-char hex.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_lower(&hasher.finalize())
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

pub fn is_valid_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .as_bytes()
            .iter()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

/// Read sample rate/channels/per-channel frames from a WAV file.
/// Read sample rate / channels / frames from any locally decodable audio file.
///
/// WAV keeps the tolerant hound fast path; other containers (FLAC/OGG/MP3 ...)
/// are probed through symphonia using the same header-only codec parameters as
/// the kernel media layer so arrangement planning accepts every importable
/// format.
pub fn read_audio_info(path: &Path) -> Result<WavInfo, String> {
    if let Ok(info) = read_wav_info(path) {
        return Ok(info);
    }
    read_audio_info_symphonia(path)
}

fn read_audio_info_symphonia(path: &Path) -> Result<WavInfo, String> {
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    let file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|value| value.to_str()) {
        hint.with_extension(ext);
    }
    let format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|error| format!("symphonia probe failed: {error}"))?;
    let track = format
        .default_track(TrackType::Audio)
        .or_else(|| {
            format
                .tracks()
                .iter()
                .find(|track| track.track_type() == Some(TrackType::Audio))
        })
        .ok_or_else(|| "no audio stream".to_string())?;
    let params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or_else(|| "selected track is not audio".to_string())?;
    let sample_rate = params.sample_rate.unwrap_or(0);
    let channels = params
        .channels
        .as_ref()
        .map(|channels| channels.count())
        .unwrap_or(1)
        .max(1)
        .min(u16::MAX as usize) as u16;
    if sample_rate == 0 {
        return Err("audio has zero sample rate".into());
    }
    let duration_sec = match (track.time_base, track.duration) {
        (Some(time_base), Some(duration)) => time_base
            .calc_duration(duration)
            .map(|time| time.as_secs_f64())
            .unwrap_or(0.0),
        _ => 0.0,
    };
    let duration_sec = if duration_sec > 0.0 {
        duration_sec
    } else {
        track
            .num_frames
            .map(|frames| frames as f64 / sample_rate as f64)
            .unwrap_or(0.0)
    };
    let frames = (duration_sec * sample_rate as f64).round().max(0.0) as u64;
    Ok(WavInfo {
        sample_rate,
        channels,
        frames,
        duration_sec,
    })
}

pub fn read_wav_info(path: &Path) -> Result<WavInfo, String> {
    let reader = hound::WavReader::open(path).map_err(|error| error.to_string())?;
    let spec = reader.spec();
    if spec.channels == 0 {
        return Err("WAV has zero channels".into());
    }
    if spec.sample_rate == 0 {
        return Err("WAV has zero sample rate".into());
    }
    let frames = reader.duration() as u64;
    let duration_sec = frames as f64 / spec.sample_rate as f64;
    Ok(WavInfo {
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        frames,
        duration_sec,
    })
}

/// Expected companion marks path for a published WAV path.
pub fn expected_marks_rel_path(wav_rel_path: &str) -> Option<String> {
    let lower = wav_rel_path.to_ascii_lowercase();
    if !lower.ends_with(".wav") {
        return None;
    }
    let stem = &wav_rel_path[..wav_rel_path.len() - 4];
    if stem.is_empty() {
        return None;
    }
    Some(format!("{stem}.marks.json"))
}

fn category_for(code: VoicebankIssueCode) -> VoicebankErrorCode {
    match code {
        VoicebankIssueCode::MediaHashMismatch => VoicebankErrorCode::MediaHashMismatch,
        VoicebankIssueCode::InvalidPhoneReference
        | VoicebankIssueCode::DuplicatePhoneReference
        | VoicebankIssueCode::PhoneReferenceNotOrdered
        | VoicebankIssueCode::PhoneOutsideSyllable
        | VoicebankIssueCode::EmptyPhoneList
        | VoicebankIssueCode::AnchorNotInNucleus
        | VoicebankIssueCode::StableRegionInvalid
        | VoicebankIssueCode::StableRegionNotInNucleus
        | VoicebankIssueCode::StableRegionOverlap
        | VoicebankIssueCode::InvalidTransitionReference
        | VoicebankIssueCode::TransitionKindMismatch
        | VoicebankIssueCode::TransitionNotAdjacent
        | VoicebankIssueCode::TransitionBoundaryOutOfRange
        | VoicebankIssueCode::InvalidTagScope => VoicebankErrorCode::MarkReferenceInvalid,
        VoicebankIssueCode::ConfirmedRequiresProducer
        | VoicebankIssueCode::ReviewPermissionDenied
        | VoicebankIssueCode::AuditRequired => VoicebankErrorCode::ReviewRequired,
        VoicebankIssueCode::RevisionConflict => VoicebankErrorCode::RevisionConflict,
        VoicebankIssueCode::PlanConflict => VoicebankErrorCode::InvalidArgument,
        _ => VoicebankErrorCode::VoicebankSchemaInvalid,
    }
}

fn issue(
    issues: &mut Vec<ValidationIssue>,
    code: VoicebankIssueCode,
    file: &str,
    phrase_id: Option<&str>,
    field_path: impl Into<String>,
    message: impl Into<String>,
) {
    issues.push(ValidationIssue::new(
        code,
        category_for(code),
        file,
        phrase_id.map(str::to_owned),
        field_path,
        message,
    ));
}

fn check_span_problem(start: f64, end: f64, duration: f64) -> Option<(VoicebankIssueCode, String)> {
    if !start.is_finite() || !end.is_finite() {
        return Some((
            VoicebankIssueCode::TimeNotFinite,
            "time endpoints must be finite".into(),
        ));
    }
    if start < -TIME_EPS {
        return Some((
            VoicebankIssueCode::InvalidSpan,
            format!("start {start} must be >= 0"),
        ));
    }
    if end <= start {
        return Some((
            VoicebankIssueCode::InvalidSpan,
            format!("end {end} must be greater than start {start}"),
        ));
    }
    if end > duration + TIME_EPS {
        return Some((
            VoicebankIssueCode::InvalidSpan,
            format!("end {end} exceeds phrase duration {duration}"),
        ));
    }
    None
}

/// Validate relative-path syntax. Returns `(issue_code, message)`.
pub(crate) fn check_relative_path(rel: &str) -> Result<(), (VoicebankIssueCode, String)> {
    if rel.is_empty() {
        return Err((
            VoicebankIssueCode::InvalidPath,
            "relative path must not be empty".into(),
        ));
    }
    if rel.contains('\0') {
        return Err((
            VoicebankIssueCode::InvalidPath,
            "relative path must not contain NUL".into(),
        ));
    }
    if rel.contains('\\') {
        return Err((
            VoicebankIssueCode::InvalidPath,
            "relative path must use forward slashes".into(),
        ));
    }
    if rel.contains(':') {
        return Err((
            VoicebankIssueCode::PathEscape,
            "drive letters / stream paths are not allowed in bank paths".into(),
        ));
    }
    if rel.starts_with('/') {
        return Err((
            VoicebankIssueCode::PathEscape,
            "absolute paths are not allowed; path must be relative to the bank root".into(),
        ));
    }
    for segment in rel.split('/') {
        if segment.is_empty() {
            return Err((
                VoicebankIssueCode::InvalidPath,
                "relative path must not contain empty segments".into(),
            ));
        }
        if segment == "." {
            return Err((
                VoicebankIssueCode::InvalidPath,
                "relative path must not contain '.' segments".into(),
            ));
        }
        if segment == ".." {
            return Err((
                VoicebankIssueCode::PathEscape,
                "relative path must not contain '..' segments".into(),
            ));
        }
    }
    Ok(())
}

fn check_wav_marks_paths(
    wav_rel: &str,
    marks_rel: &str,
    issues: &mut Vec<ValidationIssue>,
    file: &str,
    phrase_id: Option<&str>,
    field_base: &str,
) {
    let wav_field = format!("{field_base}wav_rel_path");
    let marks_field = format!("{field_base}marks_rel_path");
    let wav_ok = match check_relative_path(wav_rel) {
        Ok(()) => true,
        Err((code, message)) => {
            issue(issues, code, file, phrase_id, wav_field.clone(), message);
            false
        }
    };
    if wav_ok {
        let lower = wav_rel.to_ascii_lowercase();
        if !lower.ends_with(".wav") {
            issue(
                issues,
                VoicebankIssueCode::InvalidPath,
                file,
                phrase_id,
                wav_field.clone(),
                format!("WAV path '{wav_rel}' must end with .wav"),
            );
        } else if wav_rel[..wav_rel.len() - 4].is_empty() {
            issue(
                issues,
                VoicebankIssueCode::InvalidPath,
                file,
                phrase_id,
                wav_field.clone(),
                "WAV path must include a file stem",
            );
        }
    }
    let marks_ok = match check_relative_path(marks_rel) {
        Ok(()) => true,
        Err((code, message)) => {
            issue(issues, code, file, phrase_id, marks_field.clone(), message);
            false
        }
    };
    if marks_ok {
        let lower = marks_rel.to_ascii_lowercase();
        if !lower.ends_with(".marks.json") {
            issue(
                issues,
                VoicebankIssueCode::InvalidPath,
                file,
                phrase_id,
                marks_field.clone(),
                format!("marks path '{marks_rel}' must end with .marks.json"),
            );
        }
    }
    if wav_ok && marks_ok {
        match expected_marks_rel_path(wav_rel) {
            Some(expected) if expected.eq_ignore_ascii_case(marks_rel) => {}
            Some(expected) => issue(
                issues,
                VoicebankIssueCode::MarksPathMismatch,
                file,
                phrase_id,
                marks_field,
                format!(
                    "marks_rel_path '{marks_rel}' must be the companion of wav_rel_path '{wav_rel}' ('{expected}')"
                ),
            ),
            None => {}
        }
    }
}

fn check_sha_format(
    value: &str,
    issues: &mut Vec<ValidationIssue>,
    file: &str,
    phrase_id: Option<&str>,
    field_path: &str,
) {
    if !is_valid_sha256_hex(value) {
        issue(
            issues,
            VoicebankIssueCode::InvalidHashFormat,
            file,
            phrase_id,
            field_path,
            format!("content_sha256 must be 64 lowercase hexadecimal characters, got '{value}'"),
        );
    }
}

impl VoicebankManifest {
    /// Collect all structural and contract issues of the manifest itself.
    pub fn collect_issues(&self, manifest_file: &str) -> Vec<ValidationIssue> {
        let mut issues = Vec::new();
        if self.schema_version != VOICEBANK_SCHEMA_VERSION {
            issue(
                &mut issues,
                VoicebankIssueCode::UnsupportedSchemaVersion,
                manifest_file,
                None,
                "schema_version",
                format!(
                    "unsupported voicebank schema_version {} (expected {})",
                    self.schema_version, VOICEBANK_SCHEMA_VERSION
                ),
            );
        }
        if self.library_id.trim().is_empty() {
            issue(
                &mut issues,
                VoicebankIssueCode::EmptyField,
                manifest_file,
                None,
                "library_id",
                "library_id must be non-empty",
            );
        }
        if self.name.trim().is_empty() {
            issue(
                &mut issues,
                VoicebankIssueCode::EmptyField,
                manifest_file,
                None,
                "name",
                "name must be non-empty",
            );
        }
        if self.default_language.trim().is_empty() {
            issue(
                &mut issues,
                VoicebankIssueCode::EmptyField,
                manifest_file,
                None,
                "default_language",
                "default_language must be non-empty",
            );
        }
        if self
            .singer
            .as_deref()
            .is_some_and(|value| value.trim().is_empty())
        {
            issue(
                &mut issues,
                VoicebankIssueCode::EmptyField,
                manifest_file,
                None,
                "singer",
                "singer must be omitted or non-empty",
            );
        }
        if self
            .aligner_revision
            .as_deref()
            .is_some_and(|value| value.trim().is_empty())
        {
            issue(
                &mut issues,
                VoicebankIssueCode::EmptyField,
                manifest_file,
                None,
                "aligner_revision",
                "aligner_revision must be omitted or non-empty",
            );
        }
        let mut seen_phrase_ids: HashSet<&str> = HashSet::new();
        for (index, entry) in self.phrases.iter().enumerate() {
            let phrase = if entry.phrase_id.trim().is_empty() {
                None
            } else {
                Some(entry.phrase_id.as_str())
            };
            let base = format!("phrases[{index}].");
            if entry.phrase_id.trim().is_empty() {
                issue(
                    &mut issues,
                    VoicebankIssueCode::EmptyField,
                    manifest_file,
                    None,
                    format!("phrases[{index}].phrase_id"),
                    "phrase_id must be non-empty",
                );
            } else if !seen_phrase_ids.insert(entry.phrase_id.as_str()) {
                issue(
                    &mut issues,
                    VoicebankIssueCode::DuplicatePhraseId,
                    manifest_file,
                    phrase,
                    format!("phrases[{index}].phrase_id"),
                    format!("duplicate phrase_id '{}'", entry.phrase_id),
                );
            }
            check_wav_marks_paths(
                &entry.wav_rel_path,
                &entry.marks_rel_path,
                &mut issues,
                manifest_file,
                phrase,
                &base,
            );
            check_sha_format(
                &entry.content_sha256,
                &mut issues,
                manifest_file,
                phrase,
                &format!("phrases[{index}].content_sha256"),
            );
            if !entry.duration_sec.is_finite() || entry.duration_sec <= 0.0 {
                issue(
                    &mut issues,
                    if entry.duration_sec.is_finite() {
                        VoicebankIssueCode::InvalidSpan
                    } else {
                        VoicebankIssueCode::TimeNotFinite
                    },
                    manifest_file,
                    phrase,
                    format!("phrases[{index}].duration_sec"),
                    format!(
                        "invalid duration_sec {} for '{}'",
                        entry.duration_sec, entry.phrase_id
                    ),
                );
            }
            for (tag_index, tag) in entry.tags.iter().enumerate() {
                if tag.trim().is_empty() {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::EmptyField,
                        manifest_file,
                        phrase,
                        format!("phrases[{index}].tags[{tag_index}]"),
                        "index tag must be non-empty",
                    );
                }
            }
        }
        issues
    }

    /// Legacy helper: first validation issue as a string, or `Ok(())`.
    pub fn validate(&self) -> Result<(), String> {
        let issues = self.collect_issues("voicebank.json");
        match issues.first() {
            Some(first) => Err(first.message.clone()),
            None => Ok(()),
        }
    }
}

struct PhoneInfo<'a> {
    index: usize,
    start: f64,
    end: f64,
    role: PhoneRole,
    #[allow(dead_code)]
    label: &'a str,
}

impl PhraseMarks {
    /// Collect all structural, coordinate and layer-semantic issues for one phrase.
    pub fn collect_issues(&self, marks_file: &str) -> Vec<ValidationIssue> {
        let mut issues = Vec::new();
        let phrase_opt = if self.phrase_id.trim().is_empty() {
            None
        } else {
            Some(self.phrase_id.as_str())
        };
        if self.schema_version != VOICEBANK_SCHEMA_VERSION {
            issue(
                &mut issues,
                VoicebankIssueCode::UnsupportedSchemaVersion,
                marks_file,
                phrase_opt,
                "schema_version",
                format!(
                    "unsupported marks schema_version {} (expected {})",
                    self.schema_version, VOICEBANK_SCHEMA_VERSION
                ),
            );
        }
        if self.phrase_id.trim().is_empty() {
            issue(
                &mut issues,
                VoicebankIssueCode::EmptyField,
                marks_file,
                None,
                "phrase_id",
                "phrase_id must be non-empty",
            );
        }
        match check_relative_path(&self.wav_rel_path) {
            Ok(()) => {
                if !self.wav_rel_path.to_ascii_lowercase().ends_with(".wav") {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::InvalidPath,
                        marks_file,
                        phrase_opt,
                        "wav_rel_path",
                        format!("WAV path '{}' must end with .wav", self.wav_rel_path),
                    );
                }
            }
            Err((code, message)) => {
                issue(
                    &mut issues,
                    code,
                    marks_file,
                    phrase_opt,
                    "wav_rel_path",
                    message,
                );
            }
        }
        check_sha_format(
            &self.content_sha256,
            &mut issues,
            marks_file,
            phrase_opt,
            "content_sha256",
        );
        if self.sample_rate == 0 {
            issue(
                &mut issues,
                VoicebankIssueCode::InvalidSpan,
                marks_file,
                phrase_opt,
                "sample_rate",
                "sample_rate must be positive",
            );
        }
        if !self.duration_sec.is_finite() || self.duration_sec <= 0.0 {
            issue(
                &mut issues,
                if self.duration_sec.is_finite() {
                    VoicebankIssueCode::InvalidSpan
                } else {
                    VoicebankIssueCode::TimeNotFinite
                },
                marks_file,
                phrase_opt,
                "duration_sec",
                "duration_sec must be finite and positive",
            );
        }
        if self.language.trim().is_empty() {
            issue(
                &mut issues,
                VoicebankIssueCode::EmptyField,
                marks_file,
                phrase_opt,
                "language",
                "language must be non-empty",
            );
        }

        let mut phone_map: HashMap<&str, PhoneInfo<'_>> = HashMap::new();
        let mut prev_phone_start: Option<f64> = None;
        let mut prev_phone_end: Option<f64> = None;
        for (index, phone) in self.phones.iter().enumerate() {
            let base = format!("phones[{index}].");
            if phone.id.trim().is_empty() {
                issue(
                    &mut issues,
                    VoicebankIssueCode::EmptyField,
                    marks_file,
                    phrase_opt,
                    format!("phones[{index}].id"),
                    "phone id must be non-empty",
                );
            } else if phone_map.contains_key(phone.id.as_str()) {
                issue(
                    &mut issues,
                    VoicebankIssueCode::DuplicateLayerId,
                    marks_file,
                    phrase_opt,
                    format!("phones[{index}].id"),
                    format!("duplicate phone id '{}'", phone.id),
                );
            } else {
                phone_map.insert(
                    phone.id.as_str(),
                    PhoneInfo {
                        index,
                        start: phone.start_sec,
                        end: phone.end_sec,
                        role: phone.role,
                        label: &phone.label,
                    },
                );
            }
            if phone.label.trim().is_empty() {
                issue(
                    &mut issues,
                    VoicebankIssueCode::EmptyField,
                    marks_file,
                    phrase_opt,
                    format!("phones[{index}].label"),
                    format!("phone '{}' label must be non-empty", phone.id),
                );
            }
            if let Some((code, message)) =
                check_span_problem(phone.start_sec, phone.end_sec, self.duration_sec)
            {
                issue(
                    &mut issues,
                    code,
                    marks_file,
                    phrase_opt,
                    format!("phones[{index}]"),
                    format!("phone '{}': {message}", phone.id),
                );
            }
            if phone.start_sec.is_finite() && phone.end_sec.is_finite() {
                if let Some(prev_start) = prev_phone_start {
                    if phone.start_sec < prev_start - TIME_EPS {
                        issue(
                            &mut issues,
                            VoicebankIssueCode::PhoneNotOrdered,
                            marks_file,
                            phrase_opt,
                            format!("phones[{index}].start_sec"),
                            format!(
                                "phone '{}' starts at {} before previous phone start {}",
                                phone.id, phone.start_sec, prev_start
                            ),
                        );
                    }
                }
                if let Some(prev_end) = prev_phone_end {
                    if phone.start_sec < prev_end - TIME_EPS {
                        issue(
                            &mut issues,
                            VoicebankIssueCode::PhoneOverlap,
                            marks_file,
                            phrase_opt,
                            format!("phones[{index}].start_sec"),
                            format!(
                                "phone '{}' starts at {} before previous phone ends at {}",
                                phone.id, phone.start_sec, prev_end
                            ),
                        );
                    }
                }
                prev_phone_start = Some(phone.start_sec);
                prev_phone_end = Some(phone.end_sec);
            }
            if let Some(confidence) = phone.confidence {
                if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::ConfidenceOutOfRange,
                        marks_file,
                        phrase_opt,
                        format!("phones[{index}].confidence"),
                        format!(
                            "phone '{}' confidence {confidence} must be in 0..=1",
                            phone.id
                        ),
                    );
                }
            }
            let _ = base;
        }

        let mut syllable_ids: HashSet<&str> = HashSet::new();
        for (index, syllable) in self.syllables.iter().enumerate() {
            let field_base = format!("syllables[{index}]");
            if syllable.id.trim().is_empty() {
                issue(
                    &mut issues,
                    VoicebankIssueCode::EmptyField,
                    marks_file,
                    phrase_opt,
                    format!("{field_base}.id"),
                    "syllable id must be non-empty",
                );
            } else if !syllable_ids.insert(syllable.id.as_str()) {
                issue(
                    &mut issues,
                    VoicebankIssueCode::DuplicateLayerId,
                    marks_file,
                    phrase_opt,
                    format!("{field_base}.id"),
                    format!("duplicate syllable id '{}'", syllable.id),
                );
            }
            if syllable.reading.trim().is_empty() {
                issue(
                    &mut issues,
                    VoicebankIssueCode::EmptyField,
                    marks_file,
                    phrase_opt,
                    format!("{field_base}.reading"),
                    format!("syllable '{}' reading must be non-empty", syllable.id),
                );
            }
            if let Some((code, message)) =
                check_span_problem(syllable.start_sec, syllable.end_sec, self.duration_sec)
            {
                issue(
                    &mut issues,
                    code,
                    marks_file,
                    phrase_opt,
                    field_base.clone(),
                    format!("syllable '{}': {message}", syllable.id),
                );
            }
            if syllable.phone_ids.is_empty() {
                issue(
                    &mut issues,
                    VoicebankIssueCode::EmptyPhoneList,
                    marks_file,
                    phrase_opt,
                    format!("{field_base}.phone_ids"),
                    format!(
                        "syllable '{}' must reference at least one phone",
                        syllable.id
                    ),
                );
            }
            let mut seen_refs: HashSet<&str> = HashSet::new();
            let mut prev_phone_index: Option<usize> = None;
            let mut nucleus_phones: Vec<&PhoneInfo<'_>> = Vec::new();
            for (ref_index, phone_id) in syllable.phone_ids.iter().enumerate() {
                let ref_path = format!("{field_base}.phone_ids[{ref_index}]");
                if !seen_refs.insert(phone_id.as_str()) {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::DuplicatePhoneReference,
                        marks_file,
                        phrase_opt,
                        &ref_path,
                        format!(
                            "syllable '{}' references phone '{}' more than once",
                            syllable.id, phone_id
                        ),
                    );
                    continue;
                }
                let Some(phone) = phone_map.get(phone_id.as_str()) else {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::InvalidPhoneReference,
                        marks_file,
                        phrase_opt,
                        &ref_path,
                        format!(
                            "syllable '{}' references unknown phone_id '{}'",
                            syllable.id, phone_id
                        ),
                    );
                    continue;
                };
                if let Some(prev_index) = prev_phone_index {
                    if phone.index <= prev_index {
                        issue(
                            &mut issues,
                            VoicebankIssueCode::PhoneReferenceNotOrdered,
                            marks_file,
                            phrase_opt,
                            &ref_path,
                            format!(
                                "syllable '{}' phone_ids must follow phrase phone order",
                                syllable.id
                            ),
                        );
                    }
                }
                prev_phone_index = Some(phone.index);
                if phone.start.is_finite()
                    && phone.end.is_finite()
                    && syllable.start_sec.is_finite()
                    && syllable.end_sec.is_finite()
                    && (phone.start < syllable.start_sec - TIME_EPS
                        || phone.end > syllable.end_sec + TIME_EPS)
                {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::PhoneOutsideSyllable,
                        marks_file,
                        phrase_opt,
                        &ref_path,
                        format!(
                            "phone '{}' [{}, {}) lies outside syllable '{}' [{}, {})",
                            phone_id,
                            phone.start,
                            phone.end,
                            syllable.id,
                            syllable.start_sec,
                            syllable.end_sec
                        ),
                    );
                }
                if phone.role == PhoneRole::Nucleus {
                    nucleus_phones.push(phone);
                }
            }

            if let Some(anchor) = syllable.vowel_onset_sec {
                if !anchor.is_finite() {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::TimeNotFinite,
                        marks_file,
                        phrase_opt,
                        format!("{field_base}.vowel_onset_sec"),
                        format!("syllable '{}' vowel_onset_sec must be finite", syllable.id),
                    );
                } else {
                    let inside_syllable = syllable.start_sec.is_finite()
                        && syllable.end_sec.is_finite()
                        && anchor >= syllable.start_sec - TIME_EPS
                        && anchor <= syllable.end_sec + TIME_EPS;
                    let inside_nucleus = nucleus_phones.iter().any(|phone| {
                        phone.start.is_finite()
                            && phone.end.is_finite()
                            && anchor >= phone.start - TIME_EPS
                            && anchor < phone.end
                    });
                    if !inside_syllable || !inside_nucleus {
                        issue(
                            &mut issues,
                            VoicebankIssueCode::AnchorNotInNucleus,
                            marks_file,
                            phrase_opt,
                            format!("{field_base}.vowel_onset_sec"),
                            format!(
                                "syllable '{}' vowel_onset_sec {anchor} must lie inside a referenced nucleus phone within the syllable",
                                syllable.id
                            ),
                        );
                    }
                }
            }

            let mut valid_regions: Vec<(usize, f64, f64)> = Vec::new();
            for (region_index, region) in syllable.stable_vowel_regions_sec.iter().enumerate() {
                let [start, end] = *region;
                let path = format!("{field_base}.stable_vowel_regions_sec[{region_index}]");
                if !start.is_finite() || !end.is_finite() {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::TimeNotFinite,
                        marks_file,
                        phrase_opt,
                        &path,
                        format!("stable region [{start}, {end}) must be finite"),
                    );
                    continue;
                }
                if start < -TIME_EPS || end <= start || end > self.duration_sec + TIME_EPS {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::StableRegionInvalid,
                        marks_file,
                        phrase_opt,
                        &path,
                        format!(
                            "stable region [{start}, {end}) for syllable '{}' must be 0 <= start < end <= {}",
                            syllable.id, self.duration_sec
                        ),
                    );
                    continue;
                }
                valid_regions.push((region_index, start, end));
                let inside_nucleus = nucleus_phones.iter().any(|phone| {
                    phone.start.is_finite()
                        && phone.end.is_finite()
                        && start >= phone.start - TIME_EPS
                        && end <= phone.end + TIME_EPS
                });
                if !inside_nucleus {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::StableRegionNotInNucleus,
                        marks_file,
                        phrase_opt,
                        &path,
                        format!(
                            "stable region [{start}, {end}) for syllable '{}' must lie inside a referenced nucleus phone",
                            syllable.id
                        ),
                    );
                }
            }
            valid_regions.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.total_cmp(&b.2)));
            for pair in valid_regions.windows(2) {
                let (prev_index, _, prev_end) = pair[0];
                let (curr_index, curr_start, _) = pair[1];
                if curr_start < prev_end - TIME_EPS {
                    let _ = prev_index;
                    issue(
                        &mut issues,
                        VoicebankIssueCode::StableRegionOverlap,
                        marks_file,
                        phrase_opt,
                        format!("{field_base}.stable_vowel_regions_sec[{curr_index}]"),
                        format!(
                            "stable regions of syllable '{}' overlap: [{prev_end}] vs start {curr_start}",
                            syllable.id
                        ),
                    );
                }
            }
            if let Some(f0) = syllable.f0_median_midi {
                if !f0.is_finite() {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::InvalidPitch,
                        marks_file,
                        phrase_opt,
                        format!("{field_base}.f0_median_midi"),
                        format!("syllable '{}' f0_median_midi must be finite", syllable.id),
                    );
                }
            }
        }

        let mut ordered_syllables: Vec<(usize, &str, f64)> = self
            .syllables
            .iter()
            .enumerate()
            .map(|(index, syllable)| (index, syllable.id.as_str(), syllable.start_sec))
            .collect();
        ordered_syllables.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        let mut syllable_position: HashMap<&str, usize> = HashMap::new();
        for (position, (_, id, _)) in ordered_syllables.iter().enumerate() {
            syllable_position.entry(*id).or_insert(position);
        }

        let mut transition_ids: HashSet<&str> = HashSet::new();
        for (index, transition) in self.transitions.iter().enumerate() {
            let base = format!("transitions[{index}]");
            if transition.id.trim().is_empty() {
                issue(
                    &mut issues,
                    VoicebankIssueCode::EmptyField,
                    marks_file,
                    phrase_opt,
                    format!("{base}.id"),
                    "transition id must be non-empty",
                );
            } else if !transition_ids.insert(transition.id.as_str()) {
                issue(
                    &mut issues,
                    VoicebankIssueCode::DuplicateLayerId,
                    marks_file,
                    phrase_opt,
                    format!("{base}.id"),
                    format!("duplicate transition id '{}'", transition.id),
                );
            }
            if transition.reading.trim().is_empty() {
                issue(
                    &mut issues,
                    VoicebankIssueCode::EmptyField,
                    marks_file,
                    phrase_opt,
                    format!("{base}.reading"),
                    format!("transition '{}' reading must be non-empty", transition.id),
                );
            }
            if let Some((code, message)) =
                check_span_problem(transition.start_sec, transition.end_sec, self.duration_sec)
            {
                issue(
                    &mut issues,
                    code,
                    marks_file,
                    phrase_opt,
                    base.clone(),
                    format!("transition '{}': {message}", transition.id),
                );
            }
            if !transition.boundary_sec.is_finite()
                || (transition.start_sec.is_finite()
                    && transition.end_sec.is_finite()
                    && (transition.boundary_sec < transition.start_sec - TIME_EPS
                        || transition.boundary_sec > transition.end_sec + TIME_EPS))
            {
                issue(
                    &mut issues,
                    VoicebankIssueCode::TransitionBoundaryOutOfRange,
                    marks_file,
                    phrase_opt,
                    format!("{base}.boundary_sec"),
                    format!(
                        "transition '{}' boundary_sec {} must lie inside [{}, {})",
                        transition.id,
                        transition.boundary_sec,
                        transition.start_sec,
                        transition.end_sec
                    ),
                );
            }
            if !syllable_ids.contains(transition.from_syllable_id.as_str()) {
                issue(
                    &mut issues,
                    VoicebankIssueCode::InvalidTransitionReference,
                    marks_file,
                    phrase_opt,
                    format!("{base}.from_syllable_id"),
                    format!(
                        "transition '{}' references unknown from_syllable_id '{}'",
                        transition.id, transition.from_syllable_id
                    ),
                );
            }
            if let Some(to_id) = &transition.to_syllable_id {
                if !syllable_ids.contains(to_id.as_str()) {
                    issue(
                        &mut issues,
                        VoicebankIssueCode::InvalidTransitionReference,
                        marks_file,
                        phrase_opt,
                        format!("{base}.to_syllable_id"),
                        format!(
                            "transition '{}' references unknown to_syllable_id '{}'",
                            transition.id, to_id
                        ),
                    );
                }
            }
            match transition.kind {
                TransitionKind::CrossSyllableVc | TransitionKind::Vv => {
                    let Some(to_id) = transition.to_syllable_id.as_deref() else {
                        issue(
                            &mut issues,
                            VoicebankIssueCode::TransitionKindMismatch,
                            marks_file,
                            phrase_opt,
                            format!("{base}.to_syllable_id"),
                            format!(
                                "transition '{}' kind {} requires to_syllable_id",
                                transition.id,
                                transition.kind.as_str()
                            ),
                        );
                        continue;
                    };
                    if let (Some(&from_pos), Some(&to_pos)) = (
                        syllable_position.get(transition.from_syllable_id.as_str()),
                        syllable_position.get(to_id),
                    ) {
                        if to_pos != from_pos + 1 {
                            issue(
                                &mut issues,
                                VoicebankIssueCode::TransitionNotAdjacent,
                                marks_file,
                                phrase_opt,
                                format!("{base}.to_syllable_id"),
                                format!(
                                    "transition '{}' must reference the syllable immediately after '{}' (got '{}')",
                                    transition.id, transition.from_syllable_id, to_id
                                ),
                            );
                        }
                    }
                }
                TransitionKind::IntraSyllableVc => {
                    if let Some(to_id) = transition.to_syllable_id.as_deref() {
                        issue(
                            &mut issues,
                            VoicebankIssueCode::TransitionKindMismatch,
                            marks_file,
                            phrase_opt,
                            format!("{base}.to_syllable_id"),
                            format!(
                                "intra_syllable_vc transition '{}' must not set to_syllable_id ('{to_id}')",
                                transition.id
                            ),
                        );
                    }
                }
            }
        }

        for (index, tag) in self.tags.iter().enumerate() {
            let base = format!("tags[{index}]");
            if tag.tag.trim().is_empty() {
                issue(
                    &mut issues,
                    VoicebankIssueCode::EmptyField,
                    marks_file,
                    phrase_opt,
                    format!("{base}.tag"),
                    "tag name must be non-empty",
                );
            }
            match &tag.scope {
                TagScope::Phrase => {}
                TagScope::Syllable { syllable_id } => {
                    if !syllable_ids.contains(syllable_id.as_str()) {
                        issue(
                            &mut issues,
                            VoicebankIssueCode::InvalidTagScope,
                            marks_file,
                            phrase_opt,
                            format!("{base}.scope.syllable_id"),
                            format!("tag references unknown syllable '{syllable_id}'"),
                        );
                    }
                }
                TagScope::Span { start_sec, end_sec } => {
                    if let Some((code, message)) =
                        check_span_problem(*start_sec, *end_sec, self.duration_sec)
                    {
                        let code = match code {
                            VoicebankIssueCode::TimeNotFinite => VoicebankIssueCode::TimeNotFinite,
                            _ => VoicebankIssueCode::InvalidSpan,
                        };
                        issue(
                            &mut issues,
                            code,
                            marks_file,
                            phrase_opt,
                            format!("{base}.scope"),
                            format!("tag span: {message}"),
                        );
                    }
                }
            }
        }
        issues
    }

    /// Legacy helper: first validation issue as a string, or `Ok(())`.
    pub fn validate(&self) -> Result<(), String> {
        let issues = self.collect_issues("marks.json");
        match issues.first() {
            Some(first) => Err(first.message.clone()),
            None => Ok(()),
        }
    }

    /// Check index/marks consistency fields (phrase_id, wav path, hash,
    /// duration, phrase-level review_state).
    pub fn validate_against_index(
        &self,
        entry: &PhraseIndexEntry,
        manifest_file: &str,
        marks_file: &str,
        manifest_index: Option<usize>,
    ) -> Vec<ValidationIssue> {
        let mut issues = Vec::new();
        let phrase_opt = if entry.phrase_id.trim().is_empty() {
            None
        } else {
            Some(entry.phrase_id.as_str())
        };
        let base = match manifest_index {
            Some(index) => format!("phrases[{index}]."),
            None => "phrases[].".to_string(),
        };
        let mut mismatch = |field: &str, manifest_value: String, marks_value: String| {
            issue(
                &mut issues,
                VoicebankIssueCode::ManifestMarksMismatch,
                manifest_file,
                phrase_opt,
                format!("{base}{field}"),
                format!(
                    "index {field} ({manifest_value}) does not match {marks_file} ({marks_value})"
                ),
            );
        };
        if entry.phrase_id != self.phrase_id {
            mismatch(
                "phrase_id",
                format!("'{}'", entry.phrase_id),
                format!("'{}'", self.phrase_id),
            );
        }
        if entry.wav_rel_path != self.wav_rel_path {
            mismatch(
                "wav_rel_path",
                format!("'{}'", entry.wav_rel_path),
                format!("'{}'", self.wav_rel_path),
            );
        }
        if entry.content_sha256 != self.content_sha256 {
            mismatch(
                "content_sha256",
                format!("'{}'", entry.content_sha256),
                format!("'{}'", self.content_sha256),
            );
        }
        let duration_tolerance = 1e-9
            * entry
                .duration_sec
                .abs()
                .max(self.duration_sec.abs())
                .max(1.0);
        if (entry.duration_sec - self.duration_sec).abs() > duration_tolerance
            || !entry.duration_sec.is_finite()
            || !self.duration_sec.is_finite()
        {
            mismatch(
                "duration_sec",
                entry.duration_sec.to_string(),
                self.duration_sec.to_string(),
            );
        }
        if entry.review_state != self.review_state {
            mismatch(
                "review_state",
                format!("{:?}", entry.review_state),
                format!("{:?}", self.review_state),
            );
        }
        issues
    }
}

// ---------------------------------------------------------------------------
// Filesystem validation and safe path resolution
// ---------------------------------------------------------------------------

pub(crate) fn is_linklike(metadata: &std::fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return true;
        }
    }
    false
}

/// Resolve a bank-relative asset path, rejecting traversal and symlinks.
pub(crate) fn resolve_bank_asset(
    root: &Path,
    rel: &str,
) -> Result<PathBuf, (VoicebankIssueCode, String)> {
    check_relative_path(rel)?;
    let mut current = root.to_path_buf();
    let segments: Vec<&str> = rel.split('/').collect();
    for (index, segment) in segments.iter().enumerate() {
        current.push(segment);
        let metadata = match std::fs::symlink_metadata(&current) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err((
                    VoicebankIssueCode::FileNotFound,
                    format!("bank asset '{rel}' does not exist"),
                ));
            }
            Err(error) => {
                return Err((
                    VoicebankIssueCode::FileReadError,
                    format!("cannot inspect bank asset '{rel}': {error}"),
                ));
            }
        };
        if is_linklike(&metadata) {
            return Err((
                VoicebankIssueCode::SymlinkNotAllowed,
                format!("bank asset '{rel}' must not traverse or be a symlink"),
            ));
        }
        let is_last = index + 1 == segments.len();
        if is_last {
            if !metadata.is_file() {
                return Err((
                    VoicebankIssueCode::FileNotRegular,
                    format!("bank asset '{rel}' is not a regular file"),
                ));
            }
        } else if !metadata.is_dir() {
            return Err((
                VoicebankIssueCode::FileNotRegular,
                format!("bank asset '{rel}' has a non-directory path component"),
            ));
        }
    }
    let canonical = std::fs::canonicalize(&current).map_err(|error| {
        (
            VoicebankIssueCode::FileReadError,
            format!("cannot resolve bank asset '{rel}': {error}"),
        )
    })?;
    if !canonical.starts_with(root) {
        return Err((
            VoicebankIssueCode::PathEscape,
            format!("bank asset '{rel}' resolves outside the bank root"),
        ));
    }
    Ok(canonical)
}

const MANIFEST_KEYS: &[&str] = &[
    "schema_version",
    "library_id",
    "name",
    "singer",
    "default_language",
    "aligner_revision",
    "phrases",
];
const ENTRY_KEYS: &[&str] = &[
    "phrase_id",
    "wav_rel_path",
    "marks_rel_path",
    "content_sha256",
    "duration_sec",
    "lyric_summary",
    "review_state",
    "tags",
];
const MARKS_KEYS: &[&str] = &[
    "schema_version",
    "phrase_id",
    "wav_rel_path",
    "content_sha256",
    "sample_rate",
    "duration_sec",
    "language",
    "lyric",
    "review_state",
    "phones",
    "syllables",
    "transitions",
    "tags",
];
const PHONE_KEYS: &[&str] = &[
    "id",
    "label",
    "start_sec",
    "end_sec",
    "role",
    "provenance",
    "confidence",
];
const SYLLABLE_KEYS: &[&str] = &[
    "id",
    "reading",
    "start_sec",
    "end_sec",
    "phone_ids",
    "vowel_onset_sec",
    "stable_vowel_regions_sec",
    "f0_median_midi",
    "review_state",
    "provenance",
];
const TRANSITION_KEYS: &[&str] = &[
    "id",
    "reading",
    "kind",
    "from_syllable_id",
    "to_syllable_id",
    "start_sec",
    "boundary_sec",
    "end_sec",
    "review_state",
    "provenance",
];
const TAG_KEYS: &[&str] = &["tag", "scope", "provenance"];
const SCOPE_KEYS: &[&str] = &["kind", "syllable_id", "start_sec", "end_sec"];

fn strip_unknown_fields(
    object: &mut serde_json::Map<String, Value>,
    allowed: &[&str],
    file: &str,
    phrase_id: Option<&str>,
    base_path: &str,
    issues: &mut Vec<ValidationIssue>,
) {
    let keys: Vec<String> = object.keys().cloned().collect();
    for key in keys {
        if allowed.contains(&key.as_str()) {
            continue;
        }
        let path = if base_path.is_empty() {
            key.clone()
        } else {
            format!("{base_path}.{key}")
        };
        issue(
            issues,
            VoicebankIssueCode::UnknownField,
            file,
            phrase_id,
            &path,
            format!("unknown field '{key}' is rejected by voicebank v1"),
        );
        object.remove(&key);
    }
}

fn precheck_manifest_value(value: &mut Value, file: &str, issues: &mut Vec<ValidationIssue>) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    strip_unknown_fields(object, MANIFEST_KEYS, file, None, "", issues);
    if let Some(phrases) = object.get_mut("phrases").and_then(Value::as_array_mut) {
        for (index, entry) in phrases.iter_mut().enumerate() {
            let Some(entry_obj) = entry.as_object_mut() else {
                continue;
            };
            let phrase_id = entry_obj
                .get("phrase_id")
                .and_then(Value::as_str)
                .map(str::to_owned);
            strip_unknown_fields(
                entry_obj,
                ENTRY_KEYS,
                file,
                phrase_id.as_deref(),
                &format!("phrases[{index}]"),
                issues,
            );
        }
    }
}

fn precheck_marks_value(
    value: &mut Value,
    file: &str,
    phrase_id: Option<&str>,
    issues: &mut Vec<ValidationIssue>,
) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    let effective_phrase = object
        .get("phrase_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| phrase_id.map(str::to_owned));
    strip_unknown_fields(
        object,
        MARKS_KEYS,
        file,
        effective_phrase.as_deref(),
        "",
        issues,
    );
    if let Some(phones) = object.get_mut("phones").and_then(Value::as_array_mut) {
        for (index, phone) in phones.iter_mut().enumerate() {
            if let Some(phone_obj) = phone.as_object_mut() {
                strip_unknown_fields(
                    phone_obj,
                    PHONE_KEYS,
                    file,
                    effective_phrase.as_deref(),
                    &format!("phones[{index}]"),
                    issues,
                );
            }
        }
    }
    if let Some(syllables) = object.get_mut("syllables").and_then(Value::as_array_mut) {
        for (index, syllable) in syllables.iter_mut().enumerate() {
            if let Some(syllable_obj) = syllable.as_object_mut() {
                strip_unknown_fields(
                    syllable_obj,
                    SYLLABLE_KEYS,
                    file,
                    effective_phrase.as_deref(),
                    &format!("syllables[{index}]"),
                    issues,
                );
            }
        }
    }
    if let Some(transitions) = object.get_mut("transitions").and_then(Value::as_array_mut) {
        for (index, transition) in transitions.iter_mut().enumerate() {
            if let Some(transition_obj) = transition.as_object_mut() {
                strip_unknown_fields(
                    transition_obj,
                    TRANSITION_KEYS,
                    file,
                    effective_phrase.as_deref(),
                    &format!("transitions[{index}]"),
                    issues,
                );
            }
        }
    }
    if let Some(tags) = object.get_mut("tags").and_then(Value::as_array_mut) {
        for (index, tag) in tags.iter_mut().enumerate() {
            let Some(tag_obj) = tag.as_object_mut() else {
                continue;
            };
            strip_unknown_fields(
                tag_obj,
                TAG_KEYS,
                file,
                effective_phrase.as_deref(),
                &format!("tags[{index}]"),
                issues,
            );
            if let Some(scope_obj) = tag_obj.get_mut("scope").and_then(Value::as_object_mut) {
                strip_unknown_fields(
                    scope_obj,
                    SCOPE_KEYS,
                    file,
                    effective_phrase.as_deref(),
                    &format!("tags[{index}].scope"),
                    issues,
                );
            }
        }
    }
}

fn parse_json_value(
    bytes: &[u8],
    file: &str,
    phrase_id: Option<&str>,
    issues: &mut Vec<ValidationIssue>,
) -> Option<Value> {
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    match serde_json::from_slice::<Value>(bytes) {
        Ok(value) => Some(value),
        Err(error) => {
            issue(
                issues,
                VoicebankIssueCode::InvalidJson,
                file,
                phrase_id,
                "$",
                format!("invalid JSON: {error}"),
            );
            None
        }
    }
}

pub(crate) struct InspectedLibrary {
    pub root: PathBuf,
    pub manifest_path: PathBuf,
    pub manifest: VoicebankManifest,
    pub marks: BTreeMap<String, PhraseMarks>,
    pub marks_paths: BTreeMap<String, PathBuf>,
    pub wav_infos: BTreeMap<String, WavInfo>,
    pub wav_paths: BTreeMap<String, PathBuf>,
}

/// Inspect a bank directory and return both the full issue report and, when
/// completely valid, the parsed files needed to build a loaded library.
pub(crate) fn inspect_library(
    manifest_path: &Path,
) -> (LibraryValidationReport, Option<InspectedLibrary>) {
    let mut issues: Vec<ValidationIssue> = Vec::new();
    let manifest_display = manifest_path.display().to_string();
    let canonical_manifest = match std::fs::canonicalize(manifest_path) {
        Ok(path) => path,
        Err(error) => {
            issue(
                &mut issues,
                VoicebankIssueCode::FileNotFound,
                &manifest_display,
                None,
                "$",
                format!("cannot open voicebank manifest: {error}"),
            );
            return (
                LibraryValidationReport {
                    ok: false,
                    manifest_path: manifest_display,
                    root: None,
                    issues,
                },
                None,
            );
        }
    };
    let manifest_meta = match std::fs::metadata(&canonical_manifest) {
        Ok(metadata) => metadata,
        Err(error) => {
            issue(
                &mut issues,
                VoicebankIssueCode::FileReadError,
                &manifest_display,
                None,
                "$",
                format!("cannot inspect voicebank manifest: {error}"),
            );
            return (
                LibraryValidationReport {
                    ok: false,
                    manifest_path: manifest_display,
                    root: None,
                    issues,
                },
                None,
            );
        }
    };
    if !manifest_meta.is_file() {
        issue(
            &mut issues,
            VoicebankIssueCode::FileNotRegular,
            &manifest_display,
            None,
            "$",
            "voicebank manifest path is not a regular file",
        );
        return (
            LibraryValidationReport {
                ok: false,
                manifest_path: manifest_display,
                root: None,
                issues,
            },
            None,
        );
    }
    let manifest_file = canonical_manifest
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "voicebank.json".into());
    let Some(root) = canonical_manifest.parent().map(Path::to_path_buf) else {
        issue(
            &mut issues,
            VoicebankIssueCode::InvalidPath,
            &manifest_file,
            None,
            "$",
            "voicebank manifest has no parent directory",
        );
        return (
            LibraryValidationReport {
                ok: false,
                manifest_path: manifest_display,
                root: None,
                issues,
            },
            None,
        );
    };
    let root_display = root.display().to_string();

    let manifest_bytes = match std::fs::read(&canonical_manifest) {
        Ok(bytes) => Some(bytes),
        Err(error) => {
            issue(
                &mut issues,
                VoicebankIssueCode::FileReadError,
                &manifest_file,
                None,
                "$",
                format!("cannot read manifest: {error}"),
            );
            None
        }
    };
    let mut manifest: Option<VoicebankManifest> = None;
    if let Some(bytes) = manifest_bytes {
        if let Some(mut value) = parse_json_value(&bytes, &manifest_file, None, &mut issues) {
            precheck_manifest_value(&mut value, &manifest_file, &mut issues);
            match serde_json::from_value::<VoicebankManifest>(value) {
                Ok(parsed) => {
                    issues.extend(parsed.collect_issues(&manifest_file));
                    manifest = Some(parsed);
                }
                Err(error) => issue(
                    &mut issues,
                    VoicebankIssueCode::SchemaInvalid,
                    &manifest_file,
                    None,
                    "$",
                    format!("manifest does not match v1 schema: {error}"),
                ),
            }
        }
    }

    let mut marks_map: BTreeMap<String, PhraseMarks> = BTreeMap::new();
    let mut marks_paths: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut wav_infos: BTreeMap<String, WavInfo> = BTreeMap::new();
    let mut wav_paths: BTreeMap<String, PathBuf> = BTreeMap::new();

    if let Some(manifest_ref) = manifest.as_ref() {
        for (index, entry) in manifest_ref.phrases.iter().enumerate() {
            let phrase_id = entry.phrase_id.clone();
            let phrase_opt = if phrase_id.trim().is_empty() {
                None
            } else {
                Some(phrase_id.as_str())
            };
            let mut marks_data: Option<PhraseMarks> = None;
            let mut marks_path_opt: Option<PathBuf> = None;

            if check_relative_path(&entry.marks_rel_path).is_ok() {
                match resolve_bank_asset(&root, &entry.marks_rel_path) {
                    Ok(marks_path) => {
                        marks_path_opt = Some(marks_path.clone());
                        match std::fs::read(&marks_path) {
                            Ok(bytes) => {
                                if let Some(mut value) = parse_json_value(
                                    &bytes,
                                    &entry.marks_rel_path,
                                    phrase_opt,
                                    &mut issues,
                                ) {
                                    precheck_marks_value(
                                        &mut value,
                                        &entry.marks_rel_path,
                                        phrase_opt,
                                        &mut issues,
                                    );
                                    match serde_json::from_value::<PhraseMarks>(value) {
                                        Ok(parsed) => {
                                            issues.extend(
                                                parsed.collect_issues(&entry.marks_rel_path),
                                            );
                                            issues.extend(parsed.validate_against_index(
                                                entry,
                                                &manifest_file,
                                                &entry.marks_rel_path,
                                                Some(index),
                                            ));
                                            marks_data = Some(parsed);
                                        }
                                        Err(error) => issue(
                                            &mut issues,
                                            VoicebankIssueCode::SchemaInvalid,
                                            &entry.marks_rel_path,
                                            phrase_opt,
                                            "$",
                                            format!("marks do not match v1 schema: {error}"),
                                        ),
                                    }
                                }
                            }
                            Err(error) => issue(
                                &mut issues,
                                VoicebankIssueCode::FileReadError,
                                &entry.marks_rel_path,
                                phrase_opt,
                                "$",
                                format!("cannot read marks file: {error}"),
                            ),
                        }
                    }
                    Err((code, message)) => issue(
                        &mut issues,
                        code,
                        &manifest_file,
                        phrase_opt,
                        format!("phrases[{index}].marks_rel_path"),
                        message,
                    ),
                }
            }

            let mut wav_path_opt: Option<PathBuf> = None;
            let mut wav_info_opt: Option<WavInfo> = None;
            if check_relative_path(&entry.wav_rel_path).is_ok() {
                match resolve_bank_asset(&root, &entry.wav_rel_path) {
                    Ok(wav_path) => {
                        wav_path_opt = Some(wav_path.clone());
                        let actual_hash = match sha256_file(&wav_path) {
                            Ok(hash) => {
                                if entry.content_sha256 != hash {
                                    issue(
                                        &mut issues,
                                        VoicebankIssueCode::MediaHashMismatch,
                                        &manifest_file,
                                        phrase_opt,
                                        format!("phrases[{index}].content_sha256"),
                                        format!(
                                            "WAV '{}' SHA-256 is {} but manifest says {}",
                                            entry.wav_rel_path, hash, entry.content_sha256
                                        ),
                                    );
                                }
                                if let Some(marks) = marks_data.as_ref() {
                                    if marks.content_sha256 != hash {
                                        issue(
                                            &mut issues,
                                            VoicebankIssueCode::MediaHashMismatch,
                                            &entry.marks_rel_path,
                                            phrase_opt,
                                            "content_sha256",
                                            format!(
                                                "WAV '{}' SHA-256 is {} but marks say {}",
                                                entry.wav_rel_path, hash, marks.content_sha256
                                            ),
                                        );
                                    }
                                }
                                Some(hash)
                            }
                            Err(error) => {
                                issue(
                                    &mut issues,
                                    VoicebankIssueCode::FileReadError,
                                    &entry.wav_rel_path,
                                    phrase_opt,
                                    "$",
                                    format!("cannot hash WAV file: {error}"),
                                );
                                None
                            }
                        };
                        let _ = actual_hash;
                        match read_wav_info(&wav_path) {
                            Ok(wav) => {
                                if wav.frames == 0 {
                                    issue(
                                        &mut issues,
                                        VoicebankIssueCode::WavInvalid,
                                        &entry.wav_rel_path,
                                        phrase_opt,
                                        "$",
                                        "WAV contains zero audio frames",
                                    );
                                }
                                let tolerance = if wav.sample_rate > 0 {
                                    1.0 / wav.sample_rate as f64 + 1e-9
                                } else {
                                    0.0
                                };
                                if entry.duration_sec.is_finite()
                                    && entry.duration_sec > 0.0
                                    && (entry.duration_sec - wav.duration_sec).abs() > tolerance
                                {
                                    issue(
                                        &mut issues,
                                        VoicebankIssueCode::DurationMismatch,
                                        &manifest_file,
                                        phrase_opt,
                                        format!("phrases[{index}].duration_sec"),
                                        format!(
                                            "WAV '{}' duration is {}s ({} frames / {} Hz) but manifest says {}s",
                                            entry.wav_rel_path,
                                            wav.duration_sec,
                                            wav.frames,
                                            wav.sample_rate,
                                            entry.duration_sec
                                        ),
                                    );
                                }
                                if let Some(marks) = marks_data.as_ref() {
                                    if marks.sample_rate != wav.sample_rate {
                                        issue(
                                            &mut issues,
                                            VoicebankIssueCode::SampleRateMismatch,
                                            &entry.marks_rel_path,
                                            phrase_opt,
                                            "sample_rate",
                                            format!(
                                                "WAV '{}' sample rate is {} but marks say {}",
                                                entry.wav_rel_path,
                                                wav.sample_rate,
                                                marks.sample_rate
                                            ),
                                        );
                                    }
                                    if marks.duration_sec.is_finite()
                                        && marks.duration_sec > 0.0
                                        && (marks.duration_sec - wav.duration_sec).abs() > tolerance
                                    {
                                        issue(
                                            &mut issues,
                                            VoicebankIssueCode::DurationMismatch,
                                            &entry.marks_rel_path,
                                            phrase_opt,
                                            "duration_sec",
                                            format!(
                                                "WAV '{}' duration is {}s ({} frames / {} Hz) but marks say {}s",
                                                entry.wav_rel_path,
                                                wav.duration_sec,
                                                wav.frames,
                                                wav.sample_rate,
                                                marks.duration_sec
                                            ),
                                        );
                                    }
                                }
                                wav_info_opt = Some(wav);
                            }
                            Err(error) => issue(
                                &mut issues,
                                VoicebankIssueCode::WavInvalid,
                                &entry.wav_rel_path,
                                phrase_opt,
                                "$",
                                format!("cannot read WAV metadata: {error}"),
                            ),
                        }
                    }
                    Err((code, message)) => issue(
                        &mut issues,
                        code,
                        &manifest_file,
                        phrase_opt,
                        format!("phrases[{index}].wav_rel_path"),
                        message,
                    ),
                }
            }

            if let Some(marks) = marks_data {
                marks_map.insert(phrase_id.clone(), marks);
                if let Some(path) = marks_path_opt {
                    marks_paths.insert(phrase_id.clone(), path);
                }
            } else {
                // Still remember the resolved path if it existed so error
                // reporting about later failures can be complete.
                if let Some(path) = marks_path_opt {
                    marks_paths.insert(phrase_id.clone(), path);
                }
            }
            if let Some(wav) = wav_info_opt {
                wav_infos.insert(phrase_id.clone(), wav);
            }
            if let Some(path) = wav_path_opt {
                wav_paths.insert(phrase_id.clone(), path);
            }
        }
    }

    let ok = issues.is_empty();
    let report = LibraryValidationReport {
        ok,
        manifest_path: manifest_display,
        root: Some(root_display),
        issues,
    };
    let inspected = if ok {
        manifest.map(|manifest| InspectedLibrary {
            root,
            manifest_path: canonical_manifest,
            manifest,
            marks: marks_map,
            marks_paths,
            wav_infos,
            wav_paths,
        })
    } else {
        None
    };
    (report, inspected)
}

/// Validate a v1 voicebank manifest and every referenced marks/WAV file.
/// Accumulates all issues (structural, path, hash, duration, reference semantics).
pub fn validate_library(manifest_path: &Path) -> LibraryValidationReport {
    inspect_library(manifest_path).0
}
