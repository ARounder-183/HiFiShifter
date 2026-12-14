//! Read-only v1 syllable arrangement planning. Plans bind the library revision,
//! project revision/scope, root track and media hashes; they can be converted
//! to `hfs_edit` `Operation`s and revalidated before `apply_syllable_plan`.

use super::issue::{VoicebankError, VoicebankErrorCode};
use super::library::{make_candidate_id, Candidate, LibraryQuery, LoadedLibrary, LoadedPhrase};
use super::types::*;
use super::validate::{sha256_file, TIME_EPS};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const DEFAULT_PLAN_FADE_SEC: f64 = 0.012;
pub const MIN_PLAYBACK_RATE: f64 = 0.05;
pub const MAX_PLAYBACK_RATE: f64 = 20.0;
pub const MIN_SEGMENT_LENGTH_SEC: f64 = 0.001;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanUnitInput {
    pub unit_id: String,
    pub candidate_id: String,
    /// Project-time vowel anchor (`A`) (or transition boundary anchor).
    pub anchor_sec: f64,
    /// Project-time release end (`E`).
    pub end_sec: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable_vowel_region_sec: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_pitch_midi: Option<f32>,
    /// Trial plans allow `auto_draft` by default; NeedsReview/Disabled are
    /// always rejected. Set `Some(false)` to require confirmed candidates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_unconfirmed_auto: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanSyllablesInput {
    pub library_id: String,
    pub library_revision: String,
    pub root_track_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_scope: Option<Value>,
    pub units: Vec<PlanUnitInput>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanPartRole {
    Whole,
    Head,
    Vowel,
    Tail,
    Transition,
}

impl PlanPartRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::Head => "head",
            Self::Vowel => "vowel",
            Self::Tail => "tail",
            Self::Transition => "transition",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanPart {
    pub role: PlanPartRole,
    pub phrase_id: String,
    pub object_id: String,
    pub candidate_id: String,
    pub media_rel_path: String,
    pub content_sha256: String,
    pub source_start_sec: f64,
    pub source_end_sec: f64,
    pub source_window_sec: [f64; 2],
    pub project_start_sec: f64,
    pub project_end_sec: f64,
    pub project_window_sec: [f64; 2],
    pub length_sec: f64,
    pub playback_rate: f64,
    pub gain: f64,
    pub fade_in_sec: f64,
    pub fade_out_sec: f64,
    pub source_fade_in_sec: f64,
    pub source_fade_out_sec: f64,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanOverlap {
    pub left_part_index: usize,
    pub right_part_index: usize,
    pub left_role: PlanPartRole,
    pub right_role: PlanPartRole,
    pub project_overlap_sec: f64,
    pub source_overlap_sec: f64,
    pub fade_out_sec: f64,
    pub fade_in_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanConflict {
    pub code: String,
    pub category: VoicebankErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_index: Option<usize>,
    /// Prospective index in the flattened `operations` array.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_index: Option<usize>,
    pub field_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanAlternative {
    pub code: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable_region_sec: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playback_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_window_sec: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_window_sec: Option<[f64; 2]>,
    pub feasible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanClipPatch {
    pub name: String,
    pub fade_in_sec: f64,
    pub fade_out_sec: f64,
    pub auto_fade_in_sec: f64,
    pub auto_fade_out_sec: f64,
    pub gain: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanOperation {
    ImportClip {
        unit_id: String,
        unit_index: usize,
        candidate_index: usize,
        candidate_id: String,
        part_index: usize,
        part_role: PlanPartRole,
        client_id: String,
        track_id: String,
        path: String,
        media_rel_path: String,
        content_sha256: String,
        start_sec: f64,
        source_start_sec: f64,
        length_sec: f64,
        playback_rate: f64,
        gain: f64,
    },
    PatchClip {
        unit_id: String,
        unit_index: usize,
        candidate_index: usize,
        candidate_id: String,
        part_index: usize,
        part_role: PlanPartRole,
        clip_id: String,
        track_id: String,
        patch: PlanClipPatch,
    },
    TransformCurve {
        unit_id: String,
        unit_index: usize,
        candidate_index: usize,
        candidate_id: String,
        track_id: String,
        param: String,
        start_sec: f64,
        end_sec: f64,
        target_pitch_midi: f32,
        transform: String,
    },
}

impl PlanOperation {
    /// Convert one plan operation to the concrete `hfs_edit` operation.
    pub fn to_edit_operation(&self) -> crate::contract::Operation {
        use crate::contract::{ClipPatch, CurveTransform, Operation};
        match self {
            PlanOperation::ImportClip {
                client_id,
                track_id,
                path,
                start_sec,
                source_start_sec,
                length_sec,
                playback_rate,
                ..
            } => Operation::ImportClip {
                client_id: client_id.clone(),
                track_id: track_id.clone(),
                path: path.clone(),
                start_sec: *start_sec,
                source_start_sec: Some(*source_start_sec),
                length_sec: Some(*length_sec),
                playback_rate: Some(*playback_rate as f32),
            },
            PlanOperation::PatchClip { clip_id, patch, .. } => Operation::PatchClip {
                clip_id: clip_id.clone(),
                patch: ClipPatch {
                    name: Some(patch.name.clone()),
                    fade_in_sec: Some(patch.fade_in_sec),
                    fade_out_sec: Some(patch.fade_out_sec),
                    auto_fade_in_sec: Some(patch.auto_fade_in_sec),
                    auto_fade_out_sec: Some(patch.auto_fade_out_sec),
                    gain: Some(patch.gain),
                    ..Default::default()
                },
            },
            PlanOperation::TransformCurve {
                track_id,
                param,
                start_sec,
                end_sec,
                target_pitch_midi,
                ..
            } => Operation::TransformCurve {
                track_id: track_id.clone(),
                param: param.clone(),
                start_sec: *start_sec,
                end_sec: *end_sec,
                transform: CurveTransform::ShiftToNote {
                    target_midi: *target_pitch_midi,
                },
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnitPlan {
    pub unit_id: String,
    pub unit_index: usize,
    pub requested_candidate_id: String,
    pub candidate_id: String,
    pub candidate_index: usize,
    pub phrase_id: String,
    pub object_id: String,
    pub candidate_kind: CandidateKind,
    pub reading: String,
    pub media_rel_path: String,
    pub content_sha256: String,
    pub review_state: ReviewState,
    pub effective_review_state: ReviewState,
    pub anchor_sec: f64,
    pub end_sec: f64,
    pub project_start_sec: f64,
    pub project_end_sec: f64,
    pub duration_sec: f64,
    pub source_f0_median_midi: Option<f32>,
    pub target_pitch_midi: Option<f32>,
    pub gain: f64,
    pub parts: Vec<PlanPart>,
    pub overlaps: Vec<PlanOverlap>,
    pub operation_indices: Vec<usize>,
    pub alternatives: Vec<PlanAlternative>,
    pub conflicts: Vec<PlanConflict>,
    pub notes: Vec<String>,
    pub ok: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanSyllablesOutput {
    pub plan_id: String,
    pub ok: bool,
    pub library_id: String,
    pub library_revision: String,
    pub root_track_id: String,
    pub expected_revision: Option<String>,
    pub expected_scope: Option<Value>,
    pub input_units: Vec<PlanUnitInput>,
    pub units: Vec<UnitPlan>,
    pub operations: Vec<PlanOperation>,
    pub conflicts: Vec<PlanConflict>,
    pub media_hashes: BTreeMap<String, String>,
}

impl PlanSyllablesOutput {
    /// Convert all operations to `hfs_edit` operations in plan order.
    pub fn edit_operations(&self) -> Vec<crate::contract::Operation> {
        self.operations
            .iter()
            .map(PlanOperation::to_edit_operation)
            .collect()
    }

    /// Convert a failed plan into a structured `VoicebankError`.
    pub fn to_error(&self) -> Option<VoicebankError> {
        if self.ok && self.conflicts.is_empty() {
            return None;
        }
        let first = self.conflicts.first();
        let code = first
            .map(|conflict| conflict.category)
            .unwrap_or(VoicebankErrorCode::InvalidArgument);
        let message = first
            .map(|conflict| conflict.message.clone())
            .unwrap_or_else(|| "plan contains conflicts".into());
        let mut error = VoicebankError::new(code, message);
        if let Some(conflict) = first {
            if let Some(unit_id) = &conflict.unit_id {
                error = error.with_object(unit_id.clone());
            }
        }
        error = error.with_details(json!({
            "conflicts": self.conflicts,
            "plan_id": self.plan_id,
        }));
        Some(error)
    }

    pub fn input(&self) -> PlanSyllablesInput {
        PlanSyllablesInput {
            library_id: self.library_id.clone(),
            library_revision: self.library_revision.clone(),
            root_track_id: self.root_track_id.clone(),
            expected_revision: self.expected_revision.clone(),
            expected_scope: self.expected_scope.clone(),
            units: self.input_units.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MediaState {
    Verified,
    Mismatch,
}

fn finite_or_zero(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

fn conflict(
    code: &str,
    category: VoicebankErrorCode,
    message: impl Into<String>,
    unit: Option<&PlanUnitInput>,
    unit_index: Option<usize>,
    operation_index: Option<usize>,
    field_path: impl Into<String>,
    details: Option<Value>,
) -> PlanConflict {
    PlanConflict {
        code: code.to_owned(),
        category,
        message: message.into(),
        unit_id: unit.map(|input| input.unit_id.clone()),
        unit_index,
        candidate_id: unit.map(|input| input.candidate_id.clone()),
        candidate_index: unit_index,
        operation_index,
        field_path: field_path.into(),
        details,
    }
}

fn make_window_part(
    role: PlanPartRole,
    phrase: &LoadedPhrase,
    candidate: &Candidate,
    source_start_sec: f64,
    project_start_sec: f64,
    length_sec: f64,
    playback_rate: f64,
    gain: f64,
    fade_in_sec: f64,
    fade_out_sec: f64,
) -> PlanPart {
    let source_end_sec = source_start_sec + length_sec * playback_rate;
    let project_end_sec = project_start_sec + length_sec;
    let reading = if candidate.reading.trim().is_empty() {
        candidate.object_id.as_str()
    } else {
        candidate.reading.trim()
    };
    PlanPart {
        role,
        phrase_id: candidate.phrase_id.clone(),
        object_id: candidate.object_id.clone(),
        candidate_id: candidate.candidate_id.clone(),
        media_rel_path: phrase.entry.wav_rel_path.clone(),
        content_sha256: phrase.entry.content_sha256.clone(),
        source_start_sec,
        source_end_sec,
        source_window_sec: [source_start_sec, source_end_sec],
        project_start_sec,
        project_end_sec,
        project_window_sec: [project_start_sec, project_end_sec],
        length_sec,
        playback_rate,
        gain,
        fade_in_sec,
        fade_out_sec,
        source_fade_in_sec: fade_in_sec * playback_rate,
        source_fade_out_sec: fade_out_sec * playback_rate,
        name: format!("{reading} · {}", role.as_str()),
    }
}

fn compute_overlaps(parts: &[PlanPart]) -> Vec<PlanOverlap> {
    let mut overlaps = Vec::new();
    for left in 0..parts.len() {
        for right in (left + 1)..parts.len() {
            let project_overlap = parts[left].project_end_sec - parts[right].project_start_sec;
            let source_overlap = parts[left].source_end_sec - parts[right].source_start_sec;
            let project_overlap = project_overlap.max(0.0);
            let source_overlap = source_overlap.max(0.0);
            if project_overlap > TIME_EPS || source_overlap > TIME_EPS {
                overlaps.push(PlanOverlap {
                    left_part_index: left,
                    right_part_index: right,
                    left_role: parts[left].role,
                    right_role: parts[right].role,
                    project_overlap_sec: project_overlap,
                    source_overlap_sec: source_overlap,
                    fade_out_sec: parts[left].fade_out_sec,
                    fade_in_sec: parts[right].fade_in_sec,
                });
            }
        }
    }
    overlaps
}

fn plan_client_id(unit_index: usize, part_index: usize, role: PlanPartRole) -> String {
    format!("vb_u{unit_index}_{part_index}_{}", role.as_str())
}

fn build_part_operations(
    unit: &PlanUnitInput,
    unit_index: usize,
    candidate: &Candidate,
    phrase: &LoadedPhrase,
    track_id: &str,
    parts: &[PlanPart],
) -> Vec<PlanOperation> {
    let mut operations = Vec::new();
    for (part_index, part) in parts.iter().enumerate() {
        let client_id = plan_client_id(unit_index, part_index, part.role);
        operations.push(PlanOperation::ImportClip {
            unit_id: unit.unit_id.clone(),
            unit_index,
            candidate_index: unit_index,
            candidate_id: candidate.candidate_id.clone(),
            part_index,
            part_role: part.role,
            client_id: client_id.clone(),
            track_id: track_id.to_owned(),
            path: phrase.wav_path.to_string_lossy().to_string(),
            media_rel_path: part.media_rel_path.clone(),
            content_sha256: part.content_sha256.clone(),
            start_sec: part.project_start_sec,
            source_start_sec: part.source_start_sec,
            length_sec: part.length_sec,
            playback_rate: part.playback_rate,
            gain: part.gain,
        });
        operations.push(PlanOperation::PatchClip {
            unit_id: unit.unit_id.clone(),
            unit_index,
            candidate_index: unit_index,
            candidate_id: candidate.candidate_id.clone(),
            part_index,
            part_role: part.role,
            clip_id: client_id,
            track_id: track_id.to_owned(),
            patch: PlanClipPatch {
                name: part.name.clone(),
                fade_in_sec: part.fade_in_sec,
                fade_out_sec: part.fade_out_sec,
                auto_fade_in_sec: 0.0,
                auto_fade_out_sec: 0.0,
                gain: part.gain as f32,
            },
        });
    }
    operations
}

fn nucleus_end_containing(candidate: &Candidate, anchor: f64) -> Option<f64> {
    candidate
        .phones
        .iter()
        .find(|phone| {
            phone.role == PhoneRole::Nucleus
                && phone.start_sec.is_finite()
                && phone.end_sec.is_finite()
                && anchor >= phone.start_sec - TIME_EPS
                && anchor < phone.end_sec
        })
        .map(|phone| phone.end_sec)
}

fn feasible_regions(candidate: &Candidate, anchor: f64) -> Vec<[f64; 2]> {
    let Some(nucleus_end) = nucleus_end_containing(candidate, anchor) else {
        return Vec::new();
    };
    candidate
        .stable_vowel_regions_sec
        .iter()
        .copied()
        .filter(|region| {
            let [start, end] = *region;
            start.is_finite()
                && end.is_finite()
                && start >= anchor - TIME_EPS
                && end > start
                && end <= nucleus_end + TIME_EPS
        })
        .collect()
}

fn region_alternatives(
    candidate: &Candidate,
    source_anchor: f64,
    project_anchor: f64,
    end: f64,
    selected: Option<[f64; 2]>,
) -> Vec<PlanAlternative> {
    let mut alternatives = Vec::new();
    for region in feasible_regions(candidate, source_anchor) {
        if selected.is_some_and(|chosen| {
            (chosen[0] - region[0]).abs() <= TIME_EPS && (chosen[1] - region[1]).abs() <= TIME_EPS
        }) {
            continue;
        }
        alternatives.push(PlanAlternative {
            code: "USE_STABLE_REGION".into(),
            description: format!(
                "stretch stable region [{:.3}, {:.3})s of {}",
                region[0], region[1], candidate.candidate_id
            ),
            candidate_id: Some(candidate.candidate_id.clone()),
            anchor_sec: Some(project_anchor),
            end_sec: Some(end),
            stable_region_sec: Some(region),
            playback_rate: None,
            source_window_sec: None,
            project_window_sec: None,
            feasible: true,
            reason: Some("another stable vowel region lies inside the anchor nucleus".into()),
        });
    }
    alternatives
}

fn trim_tail_alternative(candidate: &Candidate, anchor: f64, end: f64) -> Option<PlanAlternative> {
    let vowel_onset = candidate.vowel_onset_sec?;
    let start = candidate.start_sec;
    let source_end = candidate.end_sec;
    if !(vowel_onset > start && end > anchor && anchor > 0.0) {
        return None;
    }
    let trim_end = vowel_onset + (end - anchor);
    if !trim_end.is_finite() || trim_end > source_end + TIME_EPS || trim_end <= start + TIME_EPS {
        return None;
    }
    let project_start = anchor - (vowel_onset - start);
    if project_start < -TIME_EPS {
        return None;
    }
    let length = trim_end - start;
    Some(PlanAlternative {
        code: "TRIM_TAIL_ORIGINAL_SPEED".into(),
        description: format!(
            "keep original-speed head/vowel and trim release tail at source {:.3}s (rate 1.0)",
            trim_end
        ),
        candidate_id: Some(candidate.candidate_id.clone()),
        anchor_sec: Some(anchor),
        end_sec: Some(end),
        stable_region_sec: None,
        playback_rate: Some(1.0),
        source_window_sec: Some([start, trim_end]),
        project_window_sec: Some([project_start, project_start + length]),
        feasible: true,
        reason: Some(
            "target is shorter than natural duration; trim tail instead of stretching the vowel"
                .into(),
        ),
    })
}

fn swap_candidate_alternatives(
    library: &LoadedLibrary,
    candidate: &Candidate,
    allow_auto: bool,
    require_stable: bool,
    max_head: Option<f64>,
) -> Vec<PlanAlternative> {
    if candidate.kind == CandidateKind::Phrase || candidate.reading.trim().is_empty() {
        return Vec::new();
    }
    let kind = match candidate.kind {
        CandidateKind::Syllable => Some(QueryKind::Syllable),
        CandidateKind::Transition => Some(QueryKind::Transition),
        CandidateKind::Phrase => None,
    };
    let mut query = LibraryQuery {
        reading: Some(candidate.reading.clone()),
        kind,
        allow_unconfirmed_auto: allow_auto,
        ..Default::default()
    };
    query.limit = Some(8);
    let Ok(result) = library.query(&query) else {
        return Vec::new();
    };
    let mut alternatives = Vec::new();
    for other in result.candidates {
        if other.candidate_id == candidate.candidate_id {
            continue;
        }
        if require_stable && other.stable_vowel_regions_sec.is_empty() {
            continue;
        }
        if let Some(max_head) = max_head {
            let Some(vowel_onset) = other.vowel_onset_sec else {
                continue;
            };
            let head = vowel_onset - other.start_sec;
            if head > max_head + TIME_EPS {
                continue;
            }
        }
        alternatives.push(PlanAlternative {
            code: "SWAP_CANDIDATE".into(),
            description: format!("swap to {} ({})", other.candidate_id, other.reading.trim()),
            stable_region_sec: other.stable_vowel_regions_sec.first().copied(),
            candidate_id: Some(other.candidate_id.clone()),
            anchor_sec: None,
            end_sec: None,
            playback_rate: None,
            source_window_sec: None,
            project_window_sec: None,
            feasible: true,
            reason: Some(format!(
                "same reading alternative; effective_review_state={:?}",
                other.effective_review_state
            )),
        });
        if alternatives.len() >= 3 {
            break;
        }
    }
    alternatives
}

fn resolve_transition_selector(
    library: &LoadedLibrary,
    candidate: &Candidate,
    selector: &str,
) -> Result<Candidate, String> {
    if let Some((phrase, transition_candidate)) = library.find_phrase_by_candidate_id(selector) {
        if transition_candidate.kind == CandidateKind::Transition {
            if phrase.entry.phrase_id != candidate.phrase_id {
                return Err(format!(
                    "transition candidate '{selector}' belongs to phrase '{}' not '{}'",
                    phrase.entry.phrase_id, candidate.phrase_id
                ));
            }
            return Ok(transition_candidate);
        }
    }
    let Some(phrase) = library.phrase(&candidate.phrase_id) else {
        return Err(format!("phrase '{}' not found", candidate.phrase_id));
    };
    if phrase
        .marks
        .transitions
        .iter()
        .any(|transition| transition.id == selector)
    {
        let id = make_candidate_id(&phrase.entry.phrase_id, CandidateKind::Transition, selector);
        if let Some(candidate) = library.candidate_by_id(&id) {
            return Ok(candidate);
        }
    }
    let normalized = selector.trim().to_ascii_lowercase();
    let matches: Vec<&TransitionSegment> = phrase
        .marks
        .transitions
        .iter()
        .filter(|transition| transition.reading.trim().to_ascii_lowercase() == normalized)
        .collect();
    match matches.len() {
        0 => Err(format!(
            "transition '{selector}' not found in phrase '{}'",
            phrase.entry.phrase_id
        )),
        1 => {
            let id = make_candidate_id(
                &phrase.entry.phrase_id,
                CandidateKind::Transition,
                &matches[0].id,
            );
            library
                .candidate_by_id(&id)
                .ok_or_else(|| format!("transition candidate '{id}' could not be built"))
        }
        _ => Err(format!(
            "transition selector '{selector}' is ambiguous in phrase '{}' (matches {})",
            phrase.entry.phrase_id,
            matches
                .iter()
                .map(|transition| transition.id.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

fn verify_media(phrase: &LoadedPhrase, cache: &mut HashMap<String, MediaState>) -> MediaState {
    if let Some(state) = cache.get(&phrase.entry.phrase_id) {
        return *state;
    }
    let state = match sha256_file(&phrase.wav_path) {
        Ok(hash) if hash == phrase.entry.content_sha256 => MediaState::Verified,
        _ => MediaState::Mismatch,
    };
    cache.insert(phrase.entry.phrase_id.clone(), state);
    state
}

fn check_part_constraints(
    unit: &PlanUnitInput,
    unit_index: usize,
    candidate: &Candidate,
    phrase: &LoadedPhrase,
    part_index: usize,
    part: &PlanPart,
    base_operation_index: usize,
) -> Vec<PlanConflict> {
    let mut conflicts = Vec::new();
    let prospective_op = Some(base_operation_index + part_index * 2);
    let field = format!("unit[{}].parts[{}]", unit_index, part_index);
    let values = [
        part.source_start_sec,
        part.source_end_sec,
        part.project_start_sec,
        part.project_end_sec,
        part.length_sec,
        part.playback_rate,
        part.fade_in_sec,
        part.fade_out_sec,
        part.gain,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        conflicts.push(conflict(
            "NON_FINITE_PLAN_VALUE",
            VoicebankErrorCode::InvalidArgument,
            format!("part '{}' contains a non-finite value", part.role.as_str()),
            Some(unit),
            Some(unit_index),
            prospective_op,
            format!("{field}.window"),
            None,
        ));
        return conflicts;
    }
    if part.project_start_sec < -TIME_EPS {
        let deficit = -part.project_start_sec;
        conflicts.push(conflict(
            "INSUFFICIENT_PREROLL",
            VoicebankErrorCode::InsufficientPreroll,
            format!(
                "part '{}' starts at project {:.4}s before project time 0 (deficit {:.4}s); move target right or swap to a shorter onset candidate",
                part.role.as_str(),
                part.project_start_sec,
                deficit
            ),
            Some(unit),
            Some(unit_index),
            prospective_op,
            format!("{field}.project_start_sec"),
            Some(json!({
                "project_start_sec": part.project_start_sec,
                "min_anchor_shift_sec": deficit,
            })),
        ));
    }
    if part.playback_rate < MIN_PLAYBACK_RATE - TIME_EPS
        || part.playback_rate > MAX_PLAYBACK_RATE + TIME_EPS
    {
        conflicts.push(conflict(
            "PLAYBACK_RATE_OUT_OF_RANGE",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "part '{}' playback rate {:.4} is outside allowed [{}, {}]; choose another sample or stable region",
                part.role.as_str(),
                part.playback_rate,
                MIN_PLAYBACK_RATE,
                MAX_PLAYBACK_RATE
            ),
            Some(unit),
            Some(unit_index),
            prospective_op,
            format!("{field}.playback_rate"),
            Some(json!({ "playback_rate": part.playback_rate })),
        ));
    }
    if part.length_sec + TIME_EPS < MIN_SEGMENT_LENGTH_SEC
        || part.length_sec + TIME_EPS < part.fade_in_sec + part.fade_out_sec
    {
        conflicts.push(conflict(
            "SEGMENT_TOO_SHORT",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "part '{}' length {:.4}s is shorter than minimum {:.3}s or its fades ({:.4}s); reduce fade length or swap candidate",
                part.role.as_str(),
                part.length_sec,
                MIN_SEGMENT_LENGTH_SEC,
                part.fade_in_sec + part.fade_out_sec
            ),
            Some(unit),
            Some(unit_index),
            prospective_op,
            format!("{field}.length_sec"),
            Some(json!({ "length_sec": part.length_sec })),
        ));
    }
    if part.source_start_sec < -TIME_EPS
        || part.source_end_sec <= part.source_start_sec
        || part.source_end_sec > phrase.marks.duration_sec + 1e-7
    {
        conflicts.push(conflict(
            "SOURCE_OVERFLOW",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "part '{}' source window [{:.4}, {:.4}) exceeds phrase duration {:.4}s of '{}'",
                part.role.as_str(),
                part.source_start_sec,
                part.source_end_sec,
                phrase.marks.duration_sec,
                candidate.phrase_id
            ),
            Some(unit),
            Some(unit_index),
            prospective_op,
            format!("{field}.source_window_sec"),
            Some(json!({
                "source_start_sec": part.source_start_sec,
                "source_end_sec": part.source_end_sec,
                "duration_sec": phrase.marks.duration_sec,
            })),
        ));
    }
    conflicts
}

fn base_unit_fields(
    unit: &PlanUnitInput,
    unit_index: usize,
    candidate: Option<&Candidate>,
) -> UnitPlan {
    UnitPlan {
        unit_id: unit.unit_id.clone(),
        unit_index,
        requested_candidate_id: unit.candidate_id.clone(),
        candidate_id: candidate
            .map(|candidate| candidate.candidate_id.clone())
            .unwrap_or_else(|| unit.candidate_id.clone()),
        candidate_index: unit_index,
        phrase_id: candidate
            .map(|candidate| candidate.phrase_id.clone())
            .unwrap_or_default(),
        object_id: candidate
            .map(|candidate| candidate.object_id.clone())
            .unwrap_or_default(),
        candidate_kind: candidate
            .map(|candidate| candidate.kind)
            .unwrap_or(CandidateKind::Syllable),
        reading: candidate
            .map(|candidate| candidate.reading.clone())
            .unwrap_or_default(),
        media_rel_path: candidate
            .map(|candidate| candidate.wav_rel_path.clone())
            .unwrap_or_default(),
        content_sha256: candidate
            .map(|candidate| candidate.content_sha256.clone())
            .unwrap_or_default(),
        review_state: candidate
            .map(|candidate| candidate.review_state)
            .unwrap_or(ReviewState::AutoDraft),
        effective_review_state: candidate
            .map(|candidate| candidate.effective_review_state)
            .unwrap_or(ReviewState::AutoDraft),
        anchor_sec: finite_or_zero(unit.anchor_sec),
        end_sec: finite_or_zero(unit.end_sec),
        project_start_sec: 0.0,
        project_end_sec: finite_or_zero(unit.end_sec),
        duration_sec: 0.0,
        source_f0_median_midi: candidate.and_then(|candidate| candidate.f0_median_midi),
        target_pitch_midi: unit.target_pitch_midi.filter(|value| value.is_finite()),
        gain: unit
            .gain
            .filter(|value| value.is_finite() && *value >= 0.0)
            .map(f64::from)
            .unwrap_or(1.0),
        parts: Vec::new(),
        overlaps: Vec::new(),
        operation_indices: Vec::new(),
        alternatives: Vec::new(),
        conflicts: Vec::new(),
        notes: Vec::new(),
        ok: false,
    }
}

fn plan_unit(
    library: &LoadedLibrary,
    input: &PlanSyllablesInput,
    unit: &PlanUnitInput,
    unit_index: usize,
    base_operation_index: usize,
    media_cache: &mut HashMap<String, MediaState>,
    global_conflicts: &mut Vec<PlanConflict>,
    global_operations: &mut Vec<PlanOperation>,
    media_hashes: &mut BTreeMap<String, String>,
) -> UnitPlan {
    let mut unit_plan = base_unit_fields(unit, unit_index, None);
    let mut conflicts: Vec<PlanConflict> = Vec::new();
    let mut local_operations: Vec<PlanOperation> = Vec::new();
    let mut alternatives: Vec<PlanAlternative> = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    if unit.unit_id.trim().is_empty() {
        conflicts.push(conflict(
            "EMPTY_UNIT_ID",
            VoicebankErrorCode::InvalidArgument,
            "unit_id must be non-empty",
            Some(unit),
            Some(unit_index),
            None,
            "unit_id",
            None,
        ));
    }
    if !unit.anchor_sec.is_finite() || !unit.end_sec.is_finite() {
        conflicts.push(conflict(
            "INVALID_UNIT_WINDOW",
            VoicebankErrorCode::InvalidArgument,
            "anchor_sec and end_sec must be finite project seconds",
            Some(unit),
            Some(unit_index),
            None,
            "anchor_sec/end_sec",
            None,
        ));
    } else if unit.end_sec <= unit.anchor_sec {
        conflicts.push(conflict(
            "INVALID_UNIT_WINDOW",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "end_sec {:.4} must be greater than anchor_sec {:.4}",
                unit.end_sec, unit.anchor_sec
            ),
            Some(unit),
            Some(unit_index),
            None,
            "end_sec",
            None,
        ));
    }
    let mut fade_sec = unit.fade_sec.unwrap_or(DEFAULT_PLAN_FADE_SEC);
    if !fade_sec.is_finite() || fade_sec <= 0.0 {
        conflicts.push(conflict(
            "INVALID_FADE",
            VoicebankErrorCode::InvalidArgument,
            format!("fade_sec {fade_sec} must be finite and positive"),
            Some(unit),
            Some(unit_index),
            None,
            "fade_sec",
            None,
        ));
        fade_sec = DEFAULT_PLAN_FADE_SEC;
    }
    let gain = match unit.gain {
        Some(value) if !value.is_finite() || value < 0.0 => {
            conflicts.push(conflict(
                "INVALID_GAIN",
                VoicebankErrorCode::InvalidArgument,
                format!("gain {value} must be finite and >= 0"),
                Some(unit),
                Some(unit_index),
                None,
                "gain",
                None,
            ));
            1.0
        }
        Some(value) => f64::from(value),
        None => 1.0,
    };
    if let Some(target) = unit.target_pitch_midi {
        if !target.is_finite() || !(0.0..=127.0).contains(&target) {
            conflicts.push(conflict(
                "INVALID_TARGET_PITCH",
                VoicebankErrorCode::InvalidArgument,
                format!("target_pitch_midi {target} must be finite and within 0..=127"),
                Some(unit),
                Some(unit_index),
                None,
                "target_pitch_midi",
                None,
            ));
        }
    }
    unit_plan.gain = gain;

    let Some((phrase, candidate)) = library.find_phrase_by_candidate_id(&unit.candidate_id) else {
        conflicts.push(conflict(
            "CANDIDATE_NOT_FOUND",
            VoicebankErrorCode::CandidateNotFound,
            format!(
                "candidate '{}' not found in library '{}'",
                unit.candidate_id, input.library_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            "candidate_id",
            None,
        ));
        unit_plan.conflicts = conflicts.clone();
        unit_plan.alternatives = alternatives;
        unit_plan.notes = notes;
        global_conflicts.extend(conflicts);
        return unit_plan;
    };
    unit_plan = base_unit_fields(unit, unit_index, Some(&candidate));
    unit_plan.gain = gain;

    media_hashes.insert(
        phrase.entry.phrase_id.clone(),
        phrase.entry.content_sha256.clone(),
    );
    if candidate.content_sha256 != phrase.entry.content_sha256 {
        conflicts.push(conflict(
            "MEDIA_HASH_MISMATCH",
            VoicebankErrorCode::MediaHashMismatch,
            format!(
                "candidate media hash does not match phrase '{}'",
                phrase.entry.phrase_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            "content_sha256",
            Some(json!({
                "candidate_content_sha256": candidate.content_sha256,
                "phrase_content_sha256": phrase.entry.content_sha256,
            })),
        ));
    } else if verify_media(phrase, media_cache) == MediaState::Mismatch {
        conflicts.push(conflict(
            "MEDIA_HASH_MISMATCH",
            VoicebankErrorCode::MediaHashMismatch,
            format!(
                "media file '{}' SHA-256 no longer matches content_sha256 '{}'",
                phrase.entry.wav_rel_path, phrase.entry.content_sha256
            ),
            Some(unit),
            Some(unit_index),
            None,
            "content_sha256",
            Some(json!({
                "wav_rel_path": phrase.entry.wav_rel_path,
                "expected_content_sha256": phrase.entry.content_sha256,
            })),
        ));
    }

    let allow_auto = unit.allow_unconfirmed_auto.unwrap_or(true);
    match candidate.effective_review_state {
        ReviewState::Confirmed => {}
        ReviewState::AutoDraft => {
            if !allow_auto {
                conflicts.push(conflict(
                    "REVIEW_REQUIRED",
                    VoicebankErrorCode::ReviewRequired,
                    format!(
                        "candidate '{}' is auto_draft and allow_unconfirmed_auto is false",
                        candidate.candidate_id
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    "candidate_id",
                    Some(json!({ "effective_review_state": "auto_draft" })),
                ));
            } else {
                notes.push("candidate is auto_draft; allowed as an explicit trial plan".into());
            }
        }
        ReviewState::NeedsReview => conflicts.push(conflict(
            "REVIEW_REQUIRED",
            VoicebankErrorCode::ReviewRequired,
            format!(
                "candidate '{}' is needs_review and excluded from arrangement plans",
                candidate.candidate_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            "candidate_id",
            Some(json!({ "effective_review_state": "needs_review" })),
        )),
        ReviewState::Disabled => conflicts.push(conflict(
            "REVIEW_REQUIRED",
            VoicebankErrorCode::ReviewRequired,
            format!(
                "candidate '{}' is disabled and excluded from arrangement plans",
                candidate.candidate_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            "candidate_id",
            Some(json!({ "effective_review_state": "disabled" })),
        )),
    }

    match candidate.kind {
        CandidateKind::Phrase => {
            conflicts.push(conflict(
                "UNSUPPORTED_CANDIDATE_KIND",
                VoicebankErrorCode::InvalidArgument,
                "phrase-level candidates cannot be planned as a syllable unit; select a syllable or transition candidate",
                Some(unit),
                Some(unit_index),
                None,
                "candidate_id",
                None,
            ));
        }
        CandidateKind::Syllable => {
            plan_syllable_geometry(
                library,
                input,
                unit,
                unit_index,
                base_operation_index,
                &phrase,
                &candidate,
                fade_sec,
                gain,
                &mut unit_plan,
                &mut conflicts,
                &mut alternatives,
                &mut notes,
                &mut local_operations,
                media_cache,
                media_hashes,
            );
        }
        CandidateKind::Transition => {
            plan_transition_geometry(
                input,
                unit,
                unit_index,
                base_operation_index,
                &phrase,
                &candidate,
                gain,
                &mut unit_plan,
                &mut conflicts,
                &mut alternatives,
                &mut notes,
                &mut local_operations,
            );
        }
    }

    if conflicts.is_empty() {
        unit_plan.operation_indices = (0..local_operations.len())
            .map(|offset| base_operation_index + offset)
            .collect();
        global_operations.extend(local_operations);
        unit_plan.ok = true;
    }
    unit_plan.overlaps = compute_overlaps(&unit_plan.parts);
    unit_plan.conflicts = conflicts.clone();
    unit_plan.alternatives = alternatives;
    unit_plan.notes = notes;
    global_conflicts.extend(conflicts);
    unit_plan
}

#[allow(clippy::too_many_arguments)]
fn plan_syllable_geometry(
    library: &LoadedLibrary,
    input: &PlanSyllablesInput,
    unit: &PlanUnitInput,
    unit_index: usize,
    base_operation_index: usize,
    phrase: &LoadedPhrase,
    candidate: &Candidate,
    fade_sec: f64,
    gain: f64,
    unit_plan: &mut UnitPlan,
    conflicts: &mut Vec<PlanConflict>,
    alternatives: &mut Vec<PlanAlternative>,
    notes: &mut Vec<String>,
    local_operations: &mut Vec<PlanOperation>,
    media_cache: &mut HashMap<String, MediaState>,
    media_hashes: &mut BTreeMap<String, String>,
) {
    let allow_auto = unit.allow_unconfirmed_auto.unwrap_or(true);
    let Some(vowel_onset) = candidate.vowel_onset_sec else {
        conflicts.push(conflict(
            "NO_VOWEL_ANCHOR",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "candidate '{}' has no vowel_onset_sec; consonant/breath events must be used at original speed without vowel alignment",
                candidate.candidate_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            "candidate_id",
            None,
        ));
        alternatives.extend(swap_candidate_alternatives(
            library, candidate, allow_auto, false, None,
        ));
        return;
    };
    if !unit.anchor_sec.is_finite() || !unit.end_sec.is_finite() || unit.end_sec <= unit.anchor_sec
    {
        return;
    }
    if nucleus_end_containing(candidate, vowel_onset).is_none() {
        conflicts.push(conflict(
            "INVALID_VOWEL_ANCHOR",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "candidate '{}' vowel_onset_sec {:.4} does not belong to a nucleus phone",
                candidate.candidate_id, vowel_onset
            ),
            Some(unit),
            Some(unit_index),
            None,
            "candidate_id",
            None,
        ));
        return;
    }
    let source_start = candidate.start_sec;
    let source_end = candidate.end_sec;
    let anchor = unit.anchor_sec;
    let end = unit.end_sec;
    let project_start = anchor - (vowel_onset - source_start);
    if project_start < -TIME_EPS {
        let deficit = -project_start;
        alternatives.push(PlanAlternative {
            code: "MOVE_TARGET_RIGHT".into(),
            description: format!(
                "move target right by {:.4}s so project start becomes 0 (anchor {:.4}s, end {:.4}s)",
                deficit,
                anchor + deficit,
                end + deficit
            ),
            candidate_id: Some(candidate.candidate_id.clone()),
            anchor_sec: Some(anchor + deficit),
            end_sec: Some(end + deficit),
            stable_region_sec: unit.stable_vowel_region_sec,
            playback_rate: None,
            source_window_sec: None,
            project_window_sec: None,
            feasible: true,
            reason: Some("shift the whole unit right to satisfy project time 0".into()),
        });
        let max_head = anchor;
        alternatives.extend(swap_candidate_alternatives(
            library,
            candidate,
            allow_auto,
            false,
            Some(max_head),
        ));
    }
    let delta = (end - anchor) - (source_end - vowel_onset);
    let mut used_region: Option<[f64; 2]> = None;
    let mut planned_parts: Option<Vec<PlanPart>> = None;
    if delta.abs() < 1e-9 {
        notes.push(
            "target duration matches natural syllable; keeping original speed whole clip".into(),
        );
        planned_parts = Some(vec![make_window_part(
            PlanPartRole::Whole,
            phrase,
            candidate,
            source_start,
            project_start,
            source_end - source_start,
            1.0,
            gain,
            0.0,
            0.0,
        )]);
    } else {
        let feasible = feasible_regions(candidate, vowel_onset);
        let selected_region = if let Some(explicit) = unit.stable_vowel_region_sec {
            let [left, right] = explicit;
            let valid = left.is_finite()
                && right.is_finite()
                && left >= vowel_onset - TIME_EPS
                && right > left
                && right
                    <= nucleus_end_containing(candidate, vowel_onset).unwrap_or(f64::NEG_INFINITY)
                        + TIME_EPS;
            if !valid {
                conflicts.push(conflict(
                    "INVALID_STABLE_REGION",
                    VoicebankErrorCode::NoStableRegion,
                    format!(
                        "stable_vowel_region_sec [{left}, {right}) must satisfy anchor <= left < right <= nucleus end inside candidate '{}'",
                        candidate.candidate_id
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    "stable_vowel_region_sec",
                    Some(json!({ "stable_vowel_region_sec": explicit })),
                ));
                None
            } else {
                Some(explicit)
            }
        } else if let Some(region) = feasible.first().copied() {
            Some(region)
        } else {
            let message = if candidate.stable_vowel_regions_sec.is_empty() {
                format!(
                    "candidate '{}' has no stable_vowel_regions_sec; cannot stretch vowel",
                    candidate.candidate_id
                )
            } else {
                format!(
                    "candidate '{}' has no stable vowel region inside its anchor nucleus after the vowel onset",
                    candidate.candidate_id
                )
            };
            conflicts.push(conflict(
                "NO_STABLE_REGION",
                VoicebankErrorCode::NoStableRegion,
                message,
                Some(unit),
                Some(unit_index),
                None,
                "stable_vowel_region_sec",
                Some(json!({
                    "natural_duration_sec": source_end - source_start,
                    "requested_duration_sec": end - anchor,
                    "available_regions": candidate.stable_vowel_regions_sec,
                })),
            ));
            None
        };
        if let Some(region) = selected_region {
            used_region = Some(region);
            let [left, right] = region;
            let body = (right - left) + delta;
            if body <= TIME_EPS {
                conflicts.push(conflict(
                    "TARGET_DURATION_TOO_SHORT",
                    VoicebankErrorCode::InvalidArgument,
                    format!(
                        "fixed attack and release exceed target duration (stable body {:.4}s <= 0); trim tail at original speed or swap candidate",
                        body
                    ),
                    Some(unit),
                    Some(unit_index),
                    Some(base_operation_index),
                    "end_sec",
                    Some(json!({ "body_sec": body })),
                ));
            } else {
                let join = anchor + (left - vowel_onset);
                let fade = fade_sec.min(body / 4.0).min((right - left) / 4.0);
                if fade + TIME_EPS < fade_sec {
                    notes.push(format!(
                        "fade clamped from {:.4}s to {:.4}s by stable body/region length",
                        fade_sec, fade
                    ));
                }
                let rate = (right - left) / body;
                if !rate.is_finite()
                    || rate < MIN_PLAYBACK_RATE - TIME_EPS
                    || rate > MAX_PLAYBACK_RATE + TIME_EPS
                {
                    conflicts.push(conflict(
                        "PLAYBACK_RATE_OUT_OF_RANGE",
                        VoicebankErrorCode::InvalidArgument,
                        format!(
                            "required playback rate {:.4} is outside allowed [{}, {}]; choose another sample or stable region",
                            rate, MIN_PLAYBACK_RATE, MAX_PLAYBACK_RATE
                        ),
                        Some(unit),
                        Some(unit_index),
                        Some(base_operation_index),
                        "end_sec",
                        Some(json!({
                            "playback_rate": rate,
                            "stable_region_sec": region,
                            "body_sec": body,
                        })),
                    ));
                } else {
                    let head = make_window_part(
                        PlanPartRole::Head,
                        phrase,
                        candidate,
                        source_start,
                        project_start,
                        left - source_start + fade,
                        1.0,
                        gain,
                        0.0,
                        fade,
                    );
                    let vowel = make_window_part(
                        PlanPartRole::Vowel,
                        phrase,
                        candidate,
                        left,
                        join,
                        body,
                        rate,
                        gain,
                        fade,
                        fade,
                    );
                    let tail = make_window_part(
                        PlanPartRole::Tail,
                        phrase,
                        candidate,
                        right - fade,
                        join + body - fade,
                        source_end - right + fade,
                        1.0,
                        gain,
                        fade,
                        0.0,
                    );
                    planned_parts = Some(vec![head, vowel, tail]);
                }
            }
        }
    }
    let Some(parts) = planned_parts else {
        add_syllable_alternatives(
            library,
            candidate,
            anchor,
            end,
            delta,
            allow_auto,
            used_region,
            alternatives,
        );
        return;
    };
    unit_plan.project_start_sec = finite_or_zero(project_start);
    unit_plan.project_end_sec = finite_or_zero(end);
    unit_plan.duration_sec = finite_or_zero(end - project_start);
    unit_plan.parts = parts;

    // Optional natural transition attached to a syllable unit.
    if let Some(selector) = &unit.transition {
        match resolve_transition_selector(library, candidate, selector) {
            Ok(transition_candidate) => {
                let Some(other_phrase) = library.phrase(&transition_candidate.phrase_id) else {
                    conflicts.push(conflict(
                        "TRANSITION_NOT_FOUND",
                        VoicebankErrorCode::MarkReferenceInvalid,
                        format!(
                            "transition phrase '{}' not found",
                            transition_candidate.phrase_id
                        ),
                        Some(unit),
                        Some(unit_index),
                        None,
                        "transition",
                        None,
                    ));
                    return;
                };
                let Some(boundary) = transition_candidate.boundary_sec else {
                    conflicts.push(conflict(
                        "TRANSITION_BOUNDARY_INVALID",
                        VoicebankErrorCode::MarkReferenceInvalid,
                        format!(
                            "transition candidate '{}' has no boundary_sec",
                            transition_candidate.candidate_id
                        ),
                        Some(unit),
                        Some(unit_index),
                        None,
                        "transition",
                        None,
                    ));
                    return;
                };
                media_hashes.insert(
                    other_phrase.entry.phrase_id.clone(),
                    other_phrase.entry.content_sha256.clone(),
                );
                if verify_media(other_phrase, media_cache) == MediaState::Mismatch {
                    conflicts.push(conflict(
                        "MEDIA_HASH_MISMATCH",
                        VoicebankErrorCode::MediaHashMismatch,
                        format!(
                            "transition media '{}' SHA-256 no longer matches content_sha256",
                            other_phrase.entry.wav_rel_path
                        ),
                        Some(unit),
                        Some(unit_index),
                        None,
                        "transition",
                        None,
                    ));
                }
                let project_start = anchor - (boundary - transition_candidate.start_sec);
                let part_index = unit_plan.parts.len();
                let part = make_window_part(
                    PlanPartRole::Transition,
                    other_phrase,
                    &transition_candidate,
                    transition_candidate.start_sec,
                    project_start,
                    transition_candidate.end_sec - transition_candidate.start_sec,
                    1.0,
                    gain,
                    0.0,
                    0.0,
                );
                let part_conflicts = check_part_constraints(
                    unit,
                    unit_index,
                    &transition_candidate,
                    other_phrase,
                    part_index,
                    &part,
                    base_operation_index,
                );
                if !part_conflicts.is_empty() {
                    conflicts.extend(part_conflicts);
                }
                unit_plan.parts.push(part);
                notes.push(format!(
                    "natural transition '{}' added at original speed aligned to vowel anchor by boundary_sec",
                    transition_candidate.candidate_id
                ));
            }
            Err(message) => {
                conflicts.push(conflict(
                    "TRANSITION_NOT_FOUND",
                    VoicebankErrorCode::MarkReferenceInvalid,
                    message,
                    Some(unit),
                    Some(unit_index),
                    None,
                    "transition",
                    None,
                ));
            }
        }
    }

    // Validate constraints for all main parts (except transition which was
    // validated above against its own base index; re-checking is harmless if
    // we keep operation indexes consistent).
    for (part_index, part) in unit_plan.parts.iter().enumerate() {
        if part.role == PlanPartRole::Transition {
            continue;
        }
        let part_conflicts = check_part_constraints(
            unit,
            unit_index,
            candidate,
            phrase,
            part_index,
            part,
            base_operation_index,
        );
        conflicts.extend(part_conflicts);
    }

    if !conflicts.is_empty() {
        add_syllable_alternatives(
            library,
            candidate,
            anchor,
            end,
            delta,
            allow_auto,
            used_region,
            alternatives,
        );
        return;
    }

    local_operations.extend(build_part_operations(
        unit,
        unit_index,
        candidate,
        phrase,
        &input.root_track_id,
        &unit_plan.parts,
    ));
    if let Some(target_pitch) = unit.target_pitch_midi.filter(|value| value.is_finite()) {
        let main_start = unit_plan
            .parts
            .iter()
            .filter(|part| part.role != PlanPartRole::Transition)
            .map(|part| part.project_start_sec)
            .fold(f64::INFINITY, f64::min);
        let main_end = unit_plan
            .parts
            .iter()
            .filter(|part| part.role != PlanPartRole::Transition)
            .map(|part| part.project_end_sec)
            .fold(f64::NEG_INFINITY, f64::max);
        if main_start.is_finite() && main_end.is_finite() && main_end > main_start {
            local_operations.push(PlanOperation::TransformCurve {
                unit_id: unit.unit_id.clone(),
                unit_index,
                candidate_index: unit_index,
                candidate_id: candidate.candidate_id.clone(),
                track_id: input.root_track_id.clone(),
                param: "pitch".into(),
                start_sec: main_start,
                end_sec: main_end,
                target_pitch_midi: target_pitch,
                transform: "shift_to_note".into(),
            });
        }
    }
    add_syllable_alternatives(
        library,
        candidate,
        anchor,
        end,
        delta,
        allow_auto,
        used_region,
        alternatives,
    );
}

fn add_syllable_alternatives(
    library: &LoadedLibrary,
    candidate: &Candidate,
    anchor: f64,
    end: f64,
    delta: f64,
    allow_auto: bool,
    used_region: Option<[f64; 2]>,
    alternatives: &mut Vec<PlanAlternative>,
) {
    let source_anchor = candidate.vowel_onset_sec.unwrap_or(anchor);
    alternatives.extend(region_alternatives(
        candidate,
        source_anchor,
        anchor,
        end,
        used_region,
    ));
    if delta < 0.0 || candidate.stable_vowel_regions_sec.is_empty() {
        if let Some(trim) = trim_tail_alternative(candidate, anchor, end) {
            if !alternatives
                .iter()
                .any(|alternative| alternative.code == "TRIM_TAIL_ORIGINAL_SPEED")
            {
                alternatives.push(trim);
            }
        }
    }
    let swaps = swap_candidate_alternatives(library, candidate, allow_auto, delta != 0.0, None);
    for swap in swaps {
        if !alternatives.iter().any(|existing| {
            existing.code == "SWAP_CANDIDATE" && existing.candidate_id == swap.candidate_id
        }) {
            alternatives.push(swap);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_transition_geometry(
    input: &PlanSyllablesInput,
    unit: &PlanUnitInput,
    unit_index: usize,
    base_operation_index: usize,
    phrase: &LoadedPhrase,
    candidate: &Candidate,
    gain: f64,
    unit_plan: &mut UnitPlan,
    conflicts: &mut Vec<PlanConflict>,
    alternatives: &mut Vec<PlanAlternative>,
    notes: &mut Vec<String>,
    local_operations: &mut Vec<PlanOperation>,
) {
    let Some(boundary) = candidate.boundary_sec else {
        conflicts.push(conflict(
            "TRANSITION_BOUNDARY_INVALID",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "transition candidate '{}' has no boundary_sec",
                candidate.candidate_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            "candidate_id",
            None,
        ));
        return;
    };
    if !unit.anchor_sec.is_finite() || !unit.end_sec.is_finite() {
        return;
    }
    if unit.end_sec <= unit.anchor_sec {
        return;
    }
    let source_start = candidate.start_sec;
    let source_end = candidate.end_sec;
    let anchor = unit.anchor_sec;
    let end = unit.end_sec;
    let project_start = anchor - (boundary - source_start);
    if project_start < -TIME_EPS {
        let deficit = -project_start;
        alternatives.push(PlanAlternative {
            code: "MOVE_TARGET_RIGHT".into(),
            description: format!(
                "move target right by {:.4}s (anchor {:.4}s, end {:.4}s)",
                deficit,
                anchor + deficit,
                end + deficit
            ),
            candidate_id: Some(candidate.candidate_id.clone()),
            anchor_sec: Some(anchor + deficit),
            end_sec: Some(end + deficit),
            stable_region_sec: None,
            playback_rate: Some(1.0),
            source_window_sec: None,
            project_window_sec: None,
            feasible: true,
            reason: Some("shift transition right to satisfy project time 0".into()),
        });
    }
    let required_source_end = boundary + (end - anchor);
    if !required_source_end.is_finite() || required_source_end > source_end + 1e-7 {
        let natural_end = anchor + (source_end - boundary);
        conflicts.push(conflict(
            "NO_STABLE_REGION",
            VoicebankErrorCode::NoStableRegion,
            format!(
                "transition target length needs source end {:.4}s beyond transition window [{:.4}, {:.4}) and transitions have no stable region",
                required_source_end, source_start, source_end
            ),
            Some(unit),
            Some(unit_index),
            None,
            "end_sec",
            Some(json!({ "natural_project_end_sec": natural_end })),
        ));
        alternatives.push(PlanAlternative {
            code: "USE_NATURAL_TRANSITION_END".into(),
            description: format!(
                "keep transition at original speed and end at natural project time {:.4}s",
                natural_end
            ),
            candidate_id: Some(candidate.candidate_id.clone()),
            anchor_sec: Some(anchor),
            end_sec: Some(natural_end),
            stable_region_sec: None,
            playback_rate: Some(1.0),
            source_window_sec: Some([source_start, source_end]),
            project_window_sec: Some([project_start, natural_end]),
            feasible: true,
            reason: Some("transitions are original-speed windows with no stable region".into()),
        });
        return;
    }
    let length = required_source_end - source_start;
    let part = make_window_part(
        PlanPartRole::Whole,
        phrase,
        candidate,
        source_start,
        project_start,
        length,
        1.0,
        gain,
        0.0,
        0.0,
    );
    let part_conflicts = check_part_constraints(
        unit,
        unit_index,
        candidate,
        phrase,
        0,
        &part,
        base_operation_index,
    );
    if !part_conflicts.is_empty() {
        conflicts.extend(part_conflicts);
        return;
    }
    unit_plan.project_start_sec = finite_or_zero(project_start);
    unit_plan.project_end_sec = finite_or_zero(end);
    unit_plan.duration_sec = finite_or_zero(end - project_start);
    unit_plan.parts = vec![part];
    notes.push(
        "transition candidate planned at original speed with boundary aligned to anchor_sec".into(),
    );
    local_operations.extend(build_part_operations(
        unit,
        unit_index,
        candidate,
        phrase,
        &input.root_track_id,
        &unit_plan.parts,
    ));
}

fn plan_id_material(
    input: &PlanSyllablesInput,
    resolved: &[(String, String, Option<String>)],
) -> String {
    #[derive(Serialize)]
    struct Material<'a> {
        schema: &'static str,
        library_id: &'a str,
        library_revision: &'a str,
        root_track_id: &'a str,
        expected_revision: &'a Option<String>,
        expected_scope: &'a Option<Value>,
        units: Vec<MaterialUnit<'a>>,
    }
    #[derive(Serialize)]
    struct MaterialUnit<'a> {
        unit_id: &'a str,
        requested_candidate_id: &'a str,
        resolved_candidate_id: Option<&'a str>,
        content_sha256: Option<&'a str>,
        anchor_sec: f64,
        end_sec: f64,
        stable_vowel_region_sec: Option<[f64; 2]>,
        transition: Option<&'a str>,
        fade_sec: Option<f64>,
        gain: Option<f32>,
        target_pitch_midi: Option<f32>,
        allow_unconfirmed_auto: Option<bool>,
    }
    let units = input
        .units
        .iter()
        .enumerate()
        .map(|(index, unit)| {
            let (resolved_id, content_sha256) = resolved
                .get(index)
                .map(|(_, resolved_id, content)| {
                    (
                        Some(resolved_id.as_str()).filter(|value| !value.is_empty()),
                        content.as_deref(),
                    )
                })
                .unwrap_or((None, None));
            MaterialUnit {
                unit_id: &unit.unit_id,
                requested_candidate_id: &unit.candidate_id,
                resolved_candidate_id: resolved_id,
                content_sha256,
                anchor_sec: unit.anchor_sec,
                end_sec: unit.end_sec,
                stable_vowel_region_sec: unit.stable_vowel_region_sec,
                transition: unit.transition.as_deref(),
                fade_sec: unit.fade_sec,
                gain: unit.gain,
                target_pitch_midi: unit.target_pitch_midi,
                allow_unconfirmed_auto: unit.allow_unconfirmed_auto,
            }
        })
        .collect();
    let material = Material {
        schema: "hifi-voicebank-plan-v1",
        library_id: &input.library_id,
        library_revision: &input.library_revision,
        root_track_id: &input.root_track_id,
        expected_revision: &input.expected_revision,
        expected_scope: &input.expected_scope,
        units,
    };
    let serialized = serde_json::to_vec(&material).unwrap_or_default();
    let mut bytes = Vec::with_capacity(serialized.len() + 32);
    bytes.extend_from_slice(b"hifi-voicebank-plan-v1\0");
    bytes.extend_from_slice(&serialized);
    format!("plan-vb1-{}", super::validate::sha256_bytes(&bytes))
}

/// Build a read-only arrangement plan. All unit anomalies are collected in
/// `conflicts` (and mirrored on each unit); `ok` is true only when there are none.
pub fn plan_syllables(library: &LoadedLibrary, input: &PlanSyllablesInput) -> PlanSyllablesOutput {
    let mut global_conflicts: Vec<PlanConflict> = Vec::new();
    if input.library_id != library.manifest.library_id {
        global_conflicts.push(conflict(
            "PLAN_LIBRARY_ID_MISMATCH",
            VoicebankErrorCode::PlanStale,
            format!(
                "plan requests library_id '{}' but loaded library is '{}'",
                input.library_id, library.manifest.library_id
            ),
            None,
            None,
            None,
            "library_id",
            None,
        ));
    }
    if input.library_revision != library.library_revision {
        global_conflicts.push(conflict(
            "PLAN_LIBRARY_REVISION_MISMATCH",
            VoicebankErrorCode::PlanStale,
            format!(
                "plan requests library_revision '{}' but loaded library revision is '{}'",
                input.library_revision, library.library_revision
            ),
            None,
            None,
            None,
            "library_revision",
            Some(json!({
                "expected_library_revision": input.library_revision,
                "current_library_revision": library.library_revision,
            })),
        ));
    }
    if input.root_track_id.trim().is_empty() {
        global_conflicts.push(conflict(
            "EMPTY_ROOT_TRACK_ID",
            VoicebankErrorCode::InvalidArgument,
            "root_track_id must be non-empty",
            None,
            None,
            None,
            "root_track_id",
            None,
        ));
    }

    let mut units_out = Vec::new();
    let mut operations: Vec<PlanOperation> = Vec::new();
    let mut media_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut media_cache: HashMap<String, MediaState> = HashMap::new();
    let mut resolved_meta: Vec<(String, String, Option<String>)> = Vec::new();
    let mut seen_unit_ids: HashSet<String> = HashSet::new();
    for (unit_index, unit) in input.units.iter().enumerate() {
        if !unit.unit_id.trim().is_empty() && !seen_unit_ids.insert(unit.unit_id.clone()) {
            global_conflicts.push(conflict(
                "DUPLICATE_UNIT_ID",
                VoicebankErrorCode::InvalidArgument,
                format!("duplicate unit_id '{}'", unit.unit_id),
                Some(unit),
                Some(unit_index),
                None,
                "unit_id",
                None,
            ));
        }
        let base_operation_index = operations.len();
        let resolved = library
            .find_phrase_by_candidate_id(&unit.candidate_id)
            .map(|(_, candidate)| candidate);
        resolved_meta.push((
            unit.candidate_id.clone(),
            resolved
                .as_ref()
                .map(|candidate| candidate.candidate_id.clone())
                .unwrap_or_default(),
            resolved
                .as_ref()
                .map(|candidate| candidate.content_sha256.clone()),
        ));
        let unit_plan = plan_unit(
            library,
            input,
            unit,
            unit_index,
            base_operation_index,
            &mut media_cache,
            &mut global_conflicts,
            &mut operations,
            &mut media_hashes,
        );
        units_out.push(unit_plan);
    }
    let plan_id = plan_id_material(input, &resolved_meta);
    let ok = global_conflicts.is_empty() && units_out.iter().all(|unit| unit.ok);
    PlanSyllablesOutput {
        plan_id,
        ok,
        library_id: input.library_id.clone(),
        library_revision: input.library_revision.clone(),
        root_track_id: input.root_track_id.clone(),
        expected_revision: input.expected_revision.clone(),
        expected_scope: input.expected_scope.clone(),
        input_units: input.units.clone(),
        units: units_out,
        operations,
        conflicts: global_conflicts,
        media_hashes,
    }
}

/// Like [`plan_syllables`] but returns the structured error when the plan has
/// conflicts (with all conflicts in `details.conflicts`).
pub fn plan_syllables_checked(
    library: &LoadedLibrary,
    input: &PlanSyllablesInput,
) -> Result<PlanSyllablesOutput, VoicebankError> {
    let output = plan_syllables(library, input);
    if let Some(error) = output.to_error() {
        return Err(error);
    }
    Ok(output)
}

/// Recompute a plan from its own embedded input against the loaded library.
pub fn recompute_plan(library: &LoadedLibrary, plan: &PlanSyllablesOutput) -> PlanSyllablesOutput {
    plan_syllables(library, &plan.input())
}

fn stale_error(message: impl Into<String>, details: Value) -> VoicebankError {
    VoicebankError::new(VoicebankErrorCode::PlanStale, message).with_details(details)
}

fn media_mismatch_error(message: impl Into<String>, details: Value) -> VoicebankError {
    VoicebankError::new(VoicebankErrorCode::MediaHashMismatch, message).with_details(details)
}

/// Apply-time revalidation: checks library identity/revision, project
/// revision/scope binding, media hashes, plan validity and exact recomputation
/// (`plan_id` + operations) before `apply_syllable_plan` expands operations.
pub fn revalidate_plan_for_apply(
    library: &LoadedLibrary,
    plan: &PlanSyllablesOutput,
    current_project_revision: Option<&str>,
    current_project_scope: Option<&Value>,
) -> Result<(), VoicebankError> {
    if plan.library_id != library.manifest.library_id {
        return Err(stale_error(
            format!(
                "plan library_id '{}' does not match loaded library '{}'",
                plan.library_id, library.manifest.library_id
            ),
            json!({
                "plan_library_id": plan.library_id,
                "current_library_id": library.manifest.library_id,
            }),
        ));
    }
    if plan.library_revision != library.library_revision {
        return Err(stale_error(
            format!(
                "plan library_revision '{}' does not match current library revision '{}'",
                plan.library_revision, library.library_revision
            ),
            json!({
                "plan_library_revision": plan.library_revision,
                "current_library_revision": library.library_revision,
            }),
        ));
    }
    if !plan.ok || !plan.conflicts.is_empty() {
        return Err(VoicebankError::new(
            VoicebankErrorCode::InvalidArgument,
            "plan contains conflicts and cannot be applied",
        )
        .with_details(json!({ "conflicts": plan.conflicts })));
    }
    if let Some(expected) = &plan.expected_revision {
        match current_project_revision {
            Some(current) if current == expected => {}
            Some(current) => {
                return Err(stale_error(
                    format!(
                        "project revision changed: plan expected '{}' but current is '{}'",
                        expected, current
                    ),
                    json!({
                        "expected_revision": expected,
                        "current_revision": current,
                        "kind": "expected_revision",
                    }),
                ));
            }
            None => {
                return Err(stale_error(
                    "plan is bound to expected_revision but no current project revision was supplied",
                    json!({
                        "expected_revision": expected,
                        "current_revision": Value::Null,
                        "kind": "expected_revision",
                    }),
                ));
            }
        }
    }
    if let Some(expected_scope) = &plan.expected_scope {
        match current_project_scope {
            Some(current) if current == expected_scope => {}
            Some(current) => {
                return Err(stale_error(
                    "project scope revision changed since plan creation",
                    json!({
                        "expected_scope": expected_scope,
                        "current_scope": current,
                        "kind": "expected_scope",
                    }),
                ));
            }
            None => {
                return Err(stale_error(
                    "plan is bound to expected_scope but no current project scope was supplied",
                    json!({
                        "expected_scope": expected_scope,
                        "current_scope": Value::Null,
                        "kind": "expected_scope",
                    }),
                ));
            }
        }
    }
    // Verify media hashes referenced by the plan still match both the loaded
    // library metadata and the actual bytes on disk.
    let mut verified: HashMap<String, String> = HashMap::new();
    for (phrase_id, expected_hash) in &plan.media_hashes {
        let Some(phrase) = library.phrase(phrase_id) else {
            return Err(stale_error(
                format!("plan references phrase '{phrase_id}' missing from loaded library"),
                json!({ "phrase_id": phrase_id }),
            ));
        };
        if &phrase.entry.content_sha256 != expected_hash {
            return Err(media_mismatch_error(
                format!(
                    "plan media hash for phrase '{phrase_id}' differs from loaded library index"
                ),
                json!({
                    "phrase_id": phrase_id,
                    "plan_content_sha256": expected_hash,
                    "library_content_sha256": phrase.entry.content_sha256,
                    "wav_rel_path": phrase.entry.wav_rel_path,
                }),
            ));
        }
        let actual = match sha256_file(&phrase.wav_path) {
            Ok(hash) => hash,
            Err(error) => {
                return Err(media_mismatch_error(
                    format!("cannot hash media for phrase '{phrase_id}': {error}"),
                    json!({
                        "phrase_id": phrase_id,
                        "wav_rel_path": phrase.entry.wav_rel_path,
                    }),
                ));
            }
        };
        verified.insert(phrase_id.clone(), actual.clone());
        if &actual != expected_hash {
            return Err(media_mismatch_error(
                format!(
                    "media file '{}' SHA-256 {} differs from plan hash {}",
                    phrase.entry.wav_rel_path, actual, expected_hash
                ),
                json!({
                    "phrase_id": phrase_id,
                    "wav_rel_path": phrase.entry.wav_rel_path,
                    "plan_content_sha256": expected_hash,
                    "actual_content_sha256": actual,
                }),
            ));
        }
    }
    for unit in &plan.units {
        for part in &unit.parts {
            let Some(actual) = verified.get(&part.phrase_id) else {
                return Err(stale_error(
                    format!(
                        "plan part references phrase '{}' that is not in media_hashes",
                        part.phrase_id
                    ),
                    json!({ "phrase_id": part.phrase_id, "unit_id": unit.unit_id }),
                ));
            };
            if actual != &part.content_sha256 {
                return Err(media_mismatch_error(
                    format!(
                        "plan part media hash for phrase '{}' does not match verified media",
                        part.phrase_id
                    ),
                    json!({
                        "phrase_id": part.phrase_id,
                        "unit_id": unit.unit_id,
                        "part_content_sha256": part.content_sha256,
                        "actual_content_sha256": actual,
                    }),
                ));
            }
        }
    }
    let recomputed = recompute_plan(library, plan);
    if !recomputed.ok || !recomputed.conflicts.is_empty() {
        return Err(stale_error(
            "recomputed plan contains conflicts against the current library",
            json!({
                "plan_id": plan.plan_id,
                "recomputed_plan_id": recomputed.plan_id,
                "conflicts": recomputed.conflicts,
            }),
        ));
    }
    if recomputed.plan_id != plan.plan_id {
        return Err(stale_error(
            format!(
                "plan_id mismatch: supplied '{}' but recomputed '{}'",
                plan.plan_id, recomputed.plan_id
            ),
            json!({
                "plan_id": plan.plan_id,
                "recomputed_plan_id": recomputed.plan_id,
            }),
        ));
    }
    let supplied_ops = serde_json::to_value(&plan.operations).unwrap_or(Value::Null);
    let recomputed_ops = serde_json::to_value(&recomputed.operations).unwrap_or(Value::Null);
    if supplied_ops != recomputed_ops {
        return Err(stale_error(
            "plan operations differ from recomputation against the current library",
            json!({
                "plan_id": plan.plan_id,
                "recomputed_plan_id": recomputed.plan_id,
            }),
        ));
    }
    if recomputed.media_hashes != plan.media_hashes
        || recomputed.root_track_id != plan.root_track_id
        || recomputed.expected_revision != plan.expected_revision
        || recomputed.expected_scope != plan.expected_scope
    {
        return Err(stale_error(
            "plan binding metadata differs from recomputation",
            json!({
                "plan_id": plan.plan_id,
                "recomputed_plan_id": recomputed.plan_id,
            }),
        ));
    }
    if plan.units.iter().any(|unit| !unit.ok) {
        return Err(VoicebankError::new(
            VoicebankErrorCode::InvalidArgument,
            "plan contains failed units",
        ));
    }
    Ok(())
}

impl From<&crate::contract::SyllablePlanUnit> for PlanUnitInput {
    fn from(unit: &crate::contract::SyllablePlanUnit) -> Self {
        Self {
            unit_id: unit.unit_id.clone(),
            candidate_id: unit.candidate_id.clone(),
            anchor_sec: unit.anchor_sec,
            end_sec: unit.end_sec,
            stable_vowel_region_sec: unit.stable_vowel_region_sec,
            transition: unit.transition.clone(),
            fade_sec: unit.fade_sec,
            gain: unit.gain,
            target_pitch_midi: unit.target_pitch_midi,
            allow_unconfirmed_auto: None,
        }
    }
}

impl From<&crate::contract::PlanSyllablesRequest> for PlanSyllablesInput {
    fn from(request: &crate::contract::PlanSyllablesRequest) -> Self {
        Self {
            library_id: request.library_id.clone(),
            library_revision: request.library_revision.clone(),
            root_track_id: request.root_track_id.clone(),
            expected_revision: request.expected_revision.clone(),
            expected_scope: request
                .expected_scope
                .as_ref()
                .and_then(|scope| serde_json::to_value(scope).ok()),
            units: request.units.iter().map(PlanUnitInput::from).collect(),
        }
    }
}
