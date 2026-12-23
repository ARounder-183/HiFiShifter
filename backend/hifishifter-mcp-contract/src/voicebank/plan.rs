//! Read-only v1 syllable arrangement planning. Plans bind the library revision,
//! project revision/scope, root track and media hashes; they can be converted
//! to `hfs_edit` `Operation`s and revalidated before `apply_syllable_plan`.

use super::issue::{VoicebankError, VoicebankErrorCode};
use super::library::{make_candidate_id, Candidate, LibraryQuery, LoadedLibrary, LoadedPhrase};
use super::types::*;
use super::validate::{sha256_file, TIME_EPS};
use crate::contract::{
    CurveAnchor, NormalizeSpec, PlanSeamOverride, PlanSyllableMode, SyllablePlanSeams,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};

pub const DEFAULT_PLAN_FADE_SEC: f64 = 0.012;
/// Kept as exported aliases for voicebank callers; the authoritative values
/// live in the MCP edit contract so plan validation and hfs_edit share them.
pub const MIN_PLAYBACK_RATE: f64 = crate::contract::PLAYBACK_RATE_MIN;
pub const MAX_PLAYBACK_RATE: f64 = crate::contract::PLAYBACK_RATE_MAX;
pub const MIN_SEGMENT_LENGTH_SEC: f64 = 0.001;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanUnitInput {
    /// Explicit media cuts. No phonetic splitting, automatic fades or stretching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragments: Option<Vec<crate::contract::VoiceFragment>>,
    /// Per-parameter contours on this unit's root track, in absolute project seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expression: Option<std::collections::BTreeMap<String, Vec<crate::contract::CurveAnchor>>>,

    pub unit_id: String,
    pub candidate_id: String,
    /// Optional display text for this unit; echoed for audit only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lyric: Option<String>,
    /// Project-time vowel anchor (`A`) (or transition boundary anchor).
    pub anchor_sec: f64,
    /// Project-time release end (`E`).
    pub end_sec: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable_vowel_region_sec: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition: Option<String>,
    /// Planning mode: cv (default), vcv, or cvvc.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<PlanSyllableMode>,
    /// Previous nucleus label required by vcv / cvvc.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_vowel: Option<String>,
    /// Canonical transition candidate ID used by vcv / cvvc.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_candidate_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_sec: Option<f64>,
    /// Independent outer (left) fade. Overrides `fade_sec` for the left edge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_in_sec: Option<f64>,
    /// Independent outer (right) fade. Overrides `fade_sec` for the right edge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_out_sec: Option<f64>,
    /// Per-edge and per-role seam/fade overrides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seams: Option<SyllablePlanSeams>,
    /// Complete F0 control-point contour in absolute project seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_contour: Option<Vec<CurveAnchor>>,
    /// Optional placement-time normalization computed once over the full phrase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalize: Option<NormalizeSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_pitch_midi: Option<f32>,
    /// Trial plans allow `auto_draft` by default; NeedsReview/Disabled are
    /// always rejected. Set `Some(false)` to require confirmed candidates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_unconfirmed_auto: Option<bool>,
}

/// Old clip ids bound to one planned unit that must be removed before its
/// regenerated parts are imported.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanReplaceClips {
    pub unit_id: String,
    pub clip_ids: Vec<String>,
}

/// Server-enriched replacement request used by the planning core. The public
/// MCP request only carries `source_plan_id` and `unit_ids`; the app layer
/// resolves the applied plan's unit -> part -> clip binding into `old_clips`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanReplaceInput {
    pub source_plan_id: String,
    pub unit_ids: Vec<String>,
    #[serde(default)]
    pub old_clips: Vec<PlanReplaceClips>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replace: Option<PlanReplaceInput>,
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
    Vc,
}

impl PlanPartRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::Head => "head",
            Self::Vowel => "vowel",
            Self::Tail => "tail",
            Self::Transition => "transition",
            Self::Vc => "vc",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanPart {
    pub role: PlanPartRole,
    #[serde(default)]
    pub part_index: usize,
    #[serde(default)]
    pub client_id: String,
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
    #[serde(default = "default_fade_shape")]
    pub fade_in_shape: f64,
    #[serde(default = "default_fade_shape")]
    pub fade_out_shape: f64,
    pub source_fade_in_sec: f64,
    pub source_fade_out_sec: f64,
    pub name: String,
}

fn default_fade_shape() -> f64 {
    1.0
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
    #[serde(default = "default_fade_shape")]
    pub fade_in_shape: f64,
    #[serde(default = "default_fade_shape")]
    pub fade_out_shape: f64,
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
    /// Complete pitch contour drawn as one `Contour` curve transform.
    TransformContour {
        unit_id: String,
        unit_index: usize,
        candidate_index: usize,
        candidate_id: String,
        track_id: String,
        param: String,
        start_sec: f64,
        end_sec: f64,
        points: Vec<CurveAnchor>,
    },
    /// Remove an already-applied clip bound to a unit being replaced.
    RemoveClip {
        unit_id: String,
        unit_index: usize,
        clip_id: String,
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
                normalize: None,
            },
            PlanOperation::PatchClip { clip_id, patch, .. } => Operation::PatchClip {
                clip_id: clip_id.clone(),
                patch: ClipPatch {
                    name: Some(patch.name.clone()),
                    fade_in_sec: Some(patch.fade_in_sec),
                    fade_out_sec: Some(patch.fade_out_sec),
                    fade_in_shape: Some(patch.fade_in_shape),
                    fade_out_shape: Some(patch.fade_out_shape),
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
                include_unvoiced: false,
            },
            PlanOperation::TransformContour {
                track_id,
                param,
                start_sec,
                end_sec,
                points,
                ..
            } => Operation::TransformCurve {
                track_id: track_id.clone(),
                param: param.clone(),
                start_sec: *start_sec,
                end_sec: *end_sec,
                transform: CurveTransform::Contour {
                    points: points.clone(),
                },
                include_unvoiced: false,
            },
            PlanOperation::RemoveClip { clip_id, .. } => Operation::RemoveClip {
                clip_id: clip_id.clone(),
            },
        }
    }
}

fn default_plan_mode() -> PlanSyllableMode {
    PlanSyllableMode::Cv
}

/// Handoff geometry between the previous vowel / VC bridge and the target
/// syllable for CV, VCV, and CVVC placements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanHandoff {
    pub mode: PlanSyllableMode,
    pub vowel_anchor_sec: f64,
    pub target_start_sec: f64,
    pub target_end_sec: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_window_sec: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_vowel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_candidate_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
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
    /// Optional caller-supplied display lyric echoed from the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lyric: Option<String>,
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
    /// Echo of the validated complete pitch contour used for this unit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_contour: Option<Vec<CurveAnchor>>,
    /// Requested placement-time normalization specification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalize: Option<NormalizeSpec>,
    /// Normalization receipt (measured values, resolved target and applied gain).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalization: Option<Value>,
    /// Already-applied clip ids removed before this unit's regenerated parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replaced_clip_ids: Vec<String>,
    /// Effective planning mode (cv when omitted).
    #[serde(default = "default_plan_mode")]
    pub mode: PlanSyllableMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_vowel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_candidate_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff: Option<PlanHandoff>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replace: Option<PlanReplaceInput>,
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
            replace: self.replace.clone(),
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

#[allow(clippy::too_many_arguments)]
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

/// The planning layer only needs a bounded source window and its media identity.
#[derive(Clone)]
struct PartMedia {
    phrase_id: String,
    object_id: String,
    candidate_id: String,
    wav_rel_path: String,
    content_sha256: String,
    reading: String,
    start_sec: f64,
    end_sec: f64,
}

impl PartMedia {
    fn from_candidate(phrase: &LoadedPhrase, c: &Candidate) -> Self {
        Self {
            phrase_id: c.phrase_id.clone(),
            object_id: c.object_id.clone(),
            candidate_id: c.candidate_id.clone(),
            wav_rel_path: phrase.entry.wav_rel_path.clone(),
            content_sha256: phrase.entry.content_sha256.clone(),
            reading: c.reading.clone(),
            start_sec: c.start_sec,
            end_sec: c.end_sec,
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn make_window_part(
    role: PlanPartRole,
    media: PartMedia,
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
    let reading = if media.reading.trim().is_empty() {
        media.object_id.as_str()
    } else {
        media.reading.trim()
    };
    let name = format!("{reading} · {}", role.as_str());
    PlanPart {
        role,
        part_index: 0,
        client_id: String::new(),
        phrase_id: media.phrase_id,
        object_id: media.object_id,
        candidate_id: media.candidate_id,
        media_rel_path: media.wav_rel_path,
        content_sha256: media.content_sha256,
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
        fade_in_shape: 1.0,
        fade_out_shape: 1.0,
        source_fade_in_sec: fade_in_sec * playback_rate,
        source_fade_out_sec: fade_out_sec * playback_rate,
        name,
    }
}

fn compute_overlaps(parts: &[PlanPart]) -> Vec<PlanOverlap> {
    let mut overlaps = Vec::new();
    for left in 0..parts.len() {
        for right in (left + 1)..parts.len() {
            let project_overlap = parts[left]
                .project_end_sec
                .min(parts[right].project_end_sec)
                - parts[left]
                    .project_start_sec
                    .max(parts[right].project_start_sec);
            let source_overlap = if parts[left].media_rel_path == parts[right].media_rel_path {
                parts[left].source_end_sec.min(parts[right].source_end_sec)
                    - parts[left]
                        .source_start_sec
                        .max(parts[right].source_start_sec)
            } else {
                0.
            };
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
    path: &std::path::Path,
    track_id: &str,
    parts: &[PlanPart],
) -> Vec<PlanOperation> {
    let mut operations = Vec::new();
    for part in parts {
        let part_index = part.part_index;
        let client_id = part.client_id.clone();
        operations.push(PlanOperation::ImportClip {
            unit_id: unit.unit_id.clone(),
            unit_index,
            candidate_index: unit_index,
            candidate_id: part.candidate_id.clone(),
            part_index,
            part_role: part.role,
            client_id: client_id.clone(),
            track_id: track_id.to_owned(),
            path: path.to_string_lossy().to_string(),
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
            candidate_id: part.candidate_id.clone(),
            part_index,
            part_role: part.role,
            clip_id: client_id,
            track_id: track_id.to_owned(),
            patch: PlanClipPatch {
                name: part.name.clone(),
                fade_in_sec: part.fade_in_sec,
                fade_out_sec: part.fade_out_sec,
                fade_in_shape: part.fade_in_shape,
                fade_out_shape: part.fade_out_shape,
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
    duration_sec: f64,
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
        || part.source_end_sec > duration_sec + 1e-7
    {
        conflicts.push(conflict(
            "SOURCE_OVERFLOW",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "part '{}' source window [{:.4}, {:.4}) exceeds media duration {:.4}s of '{}'",
                part.role.as_str(),
                part.source_start_sec,
                part.source_end_sec,
                duration_sec,
                part.phrase_id
            ),
            Some(unit),
            Some(unit_index),
            prospective_op,
            format!("{field}.source_window_sec"),
            Some(json!({
                "source_start_sec": part.source_start_sec,
                "source_end_sec": part.source_end_sec,
                "duration_sec": duration_sec,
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
        lyric: unit.lyric.clone(),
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
        pitch_contour: None,
        normalize: unit.normalize.clone(),
        normalization: None,
        replaced_clip_ids: Vec::new(),
        mode: unit.mode.unwrap_or(PlanSyllableMode::Cv),
        previous_vowel: unit.previous_vowel.clone(),
        transition_candidate_id: unit.transition_candidate_id.clone(),
        handoff: None,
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

/// Resolved fade inputs for one unit after validation/sanitization.
#[derive(Debug, Clone)]
struct FadeSettings {
    /// Internal head/vowel/tail overlap fade (default 0.012s, clamped by the
    /// stable body/region in the three-part split).
    default_fade_sec: f64,
    /// Validated explicit `unit.fade_sec` (used as whole-clip edge fade).
    raw_fade_sec: Option<f64>,
    fade_in_sec: Option<f64>,
    fade_out_sec: Option<f64>,
    seams: Option<SyllablePlanSeams>,
}

impl FadeSettings {
    fn whole_fades(&self) -> (f64, f64) {
        (
            self.fade_in_sec.or(self.raw_fade_sec).unwrap_or(0.0),
            self.fade_out_sec.or(self.raw_fade_sec).unwrap_or(0.0),
        )
    }
}

fn sanitize_seam_value(
    unit: &PlanUnitInput,
    unit_index: usize,
    field_path: String,
    value: Option<f64>,
    conflicts: &mut Vec<PlanConflict>,
) -> Option<f64> {
    match value {
        Some(value) if !value.is_finite() || value < 0.0 => {
            conflicts.push(conflict(
                "INVALID_FADE",
                VoicebankErrorCode::InvalidArgument,
                format!("{field_path} {value} must be finite and >= 0"),
                Some(unit),
                Some(unit_index),
                None,
                field_path,
                None,
            ));
            None
        }
        other => other,
    }
}

fn sanitize_seam_override(
    unit: &PlanUnitInput,
    unit_index: usize,
    role: &str,
    source: &PlanSeamOverride,
    conflicts: &mut Vec<PlanConflict>,
) -> PlanSeamOverride {
    let base = format!("unit[{unit_index}].seams.{role}");
    let sanitize_fade = |field: &str, value: Option<f64>, conflicts: &mut Vec<PlanConflict>| {
        sanitize_seam_value(
            unit,
            unit_index,
            format!("{base}.{field}"),
            value,
            conflicts,
        )
    };
    PlanSeamOverride {
        fade_sec: sanitize_fade("fade_sec", source.fade_sec, conflicts),
        fade_in_sec: sanitize_fade("fade_in_sec", source.fade_in_sec, conflicts),
        fade_out_sec: sanitize_fade("fade_out_sec", source.fade_out_sec, conflicts),
        shape: sanitize_fade("shape", source.shape, conflicts),
        fade_in_shape: sanitize_fade("fade_in_shape", source.fade_in_shape, conflicts),
        fade_out_shape: sanitize_fade("fade_out_shape", source.fade_out_shape, conflicts),
    }
}

fn sanitize_seams(
    unit: &PlanUnitInput,
    unit_index: usize,
    seams: &Option<SyllablePlanSeams>,
    conflicts: &mut Vec<PlanConflict>,
) -> Option<SyllablePlanSeams> {
    let seams = seams.as_ref()?;
    Some(SyllablePlanSeams {
        left: seams
            .left
            .as_ref()
            .map(|source| sanitize_seam_override(unit, unit_index, "left", source, conflicts)),
        right: seams
            .right
            .as_ref()
            .map(|source| sanitize_seam_override(unit, unit_index, "right", source, conflicts)),
        head: seams
            .head
            .as_ref()
            .map(|source| sanitize_seam_override(unit, unit_index, "head", source, conflicts)),
        vowel: seams
            .vowel
            .as_ref()
            .map(|source| sanitize_seam_override(unit, unit_index, "vowel", source, conflicts)),
        tail: seams
            .tail
            .as_ref()
            .map(|source| sanitize_seam_override(unit, unit_index, "tail", source, conflicts)),
        transition: seams.transition.as_ref().map(|source| {
            sanitize_seam_override(unit, unit_index, "transition", source, conflicts)
        }),
        vc: seams
            .vc
            .as_ref()
            .map(|source| sanitize_seam_override(unit, unit_index, "vc", source, conflicts)),
    })
}

fn is_neighbour_role(role: PlanPartRole) -> bool {
    matches!(role, PlanPartRole::Transition | PlanPartRole::Vc)
}

fn finalize_parts(unit_index: usize, parts: &mut [PlanPart]) {
    for (part_index, part) in parts.iter_mut().enumerate() {
        part.part_index = part_index;
        part.client_id = plan_client_id(unit_index, part_index, part.role);
    }
}

fn apply_seams(seams: &Option<SyllablePlanSeams>, parts: &mut [PlanPart]) {
    let Some(seams) = seams else {
        return;
    };
    let first_main = parts.iter().position(|part| !is_neighbour_role(part.role));
    let last_main = parts.iter().rposition(|part| !is_neighbour_role(part.role));
    if let (Some(index), Some(source)) = (first_main, seams.left.as_ref()) {
        if let Some(fade) = source.fade_in_sec.or(source.fade_sec) {
            parts[index].fade_in_sec = fade;
        }
        if let Some(shape) = source.fade_in_shape.or(source.shape) {
            parts[index].fade_in_shape = shape;
        }
    }
    if let (Some(index), Some(source)) = (last_main, seams.right.as_ref()) {
        if let Some(fade) = source.fade_out_sec.or(source.fade_sec) {
            parts[index].fade_out_sec = fade;
        }
        if let Some(shape) = source.fade_out_shape.or(source.shape) {
            parts[index].fade_out_shape = shape;
        }
    }
    let role_overrides = [
        (PlanPartRole::Head, seams.head.as_ref()),
        (PlanPartRole::Vowel, seams.vowel.as_ref()),
        (PlanPartRole::Tail, seams.tail.as_ref()),
        (PlanPartRole::Transition, seams.transition.as_ref()),
        (PlanPartRole::Vc, seams.vc.as_ref()),
    ];
    for (role, source) in role_overrides {
        let Some(source) = source else { continue };
        for part in parts.iter_mut().filter(|part| part.role == role) {
            if let Some(fade) = source.fade_in_sec.or(source.fade_sec) {
                part.fade_in_sec = fade;
            }
            if let Some(fade) = source.fade_out_sec.or(source.fade_sec) {
                part.fade_out_sec = fade;
            }
            if let Some(shape) = source.fade_in_shape.or(source.shape) {
                part.fade_in_shape = shape;
            }
            if let Some(shape) = source.fade_out_shape.or(source.shape) {
                part.fade_out_shape = shape;
            }
        }
    }
    for part in parts {
        part.source_fade_in_sec = part.fade_in_sec * part.playback_rate;
        part.source_fade_out_sec = part.fade_out_sec * part.playback_rate;
    }
}

fn apply_unit_normalization(
    sources: PlanSources,
    unit: &PlanUnitInput,
    unit_index: usize,
    unit_plan: &mut UnitPlan,
    conflicts: &mut Vec<PlanConflict>,
) {
    let Some(spec) = &unit.normalize else {
        return;
    };
    let mut windows: Vec<(&std::path::Path, f64, f64)> = Vec::with_capacity(unit_plan.parts.len());
    for part in &unit_plan.parts {
        let Some((path, _)) = sources.path_and_duration(&part.candidate_id) else {
            let message = format!(
                "normalize: part candidate '{}' is missing from the loaded library",
                part.candidate_id
            );
            conflicts.push(conflict(
                "NORMALIZATION_FAILED",
                VoicebankErrorCode::InvalidArgument,
                format!("normalization failed: {message}"),
                Some(unit),
                Some(unit_index),
                None,
                "normalize",
                Some(json!({ "error": message })),
            ));
            return;
        };
        windows.push((path, part.source_start_sec, part.source_end_sec));
    }
    match crate::normalize::normalize_windows(&windows, spec, "normalize") {
        Ok(outcome) => {
            let normalization_gain = f64::from(outcome.gain);
            let unit_gain = unit_plan.gain;
            for part in &mut unit_plan.parts {
                part.gain *= normalization_gain;
            }
            let mut details = outcome.details;
            if let Some(object) = details.as_object_mut() {
                object.insert("scope".into(), json!("unit_parts_union"));
                object.insert("unit_gain".into(), json!(unit_gain));
                object.insert(
                    "applied_normalization_gain".into(),
                    json!(normalization_gain),
                );
            }
            unit_plan.normalization = Some(details);
        }
        Err(message) => conflicts.push(conflict(
            "NORMALIZATION_FAILED",
            VoicebankErrorCode::InvalidArgument,
            format!("normalization failed: {message}"),
            Some(unit),
            Some(unit_index),
            None,
            "normalize",
            Some(json!({ "error": message })),
        )),
    }
}

fn main_pitch_window(parts: &[PlanPart]) -> Option<(f64, f64)> {
    let mut main_start = f64::INFINITY;
    let mut main_end = f64::NEG_INFINITY;
    for part in parts.iter().filter(|part| !is_neighbour_role(part.role)) {
        if part.project_start_sec.is_finite() {
            main_start = main_start.min(part.project_start_sec);
        }
        if part.project_end_sec.is_finite() {
            main_end = main_end.max(part.project_end_sec);
        }
    }
    (main_start.is_finite() && main_end.is_finite() && main_end > main_start)
        .then_some((main_start, main_end))
}

const MAX_PITCH_CONTOUR_POINTS: usize = 512;
const PITCH_CONTOUR_TIME_TOLERANCE_SEC: f64 = 1e-3;

fn validate_pitch_contour(
    unit: &PlanUnitInput,
    unit_index: usize,
    main_window_sec: Option<(f64, f64)>,
    points: &[CurveAnchor],
) -> Vec<PlanConflict> {
    let mut conflicts = Vec::new();
    if points.len() < 2 || points.len() > MAX_PITCH_CONTOUR_POINTS {
        conflicts.push(conflict(
            "PITCH_CONTOUR_INVALID",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "pitch_contour must contain between 2 and {MAX_PITCH_CONTOUR_POINTS} points; got {}",
                points.len()
            ),
            Some(unit),
            Some(unit_index),
            None,
            "pitch_contour",
            Some(json!({ "point_count": points.len() })),
        ));
        return conflicts;
    }
    let mut previous_time: Option<f64> = None;
    for (point_index, point) in points.iter().enumerate() {
        if !point.time_sec.is_finite() {
            conflicts.push(conflict(
                "PITCH_CONTOUR_INVALID",
                VoicebankErrorCode::InvalidArgument,
                format!("pitch_contour[{point_index}].time_sec must be finite"),
                Some(unit),
                Some(unit_index),
                None,
                format!("pitch_contour[{point_index}].time_sec"),
                None,
            ));
        } else {
            if let Some(previous) = previous_time {
                if point.time_sec <= previous {
                    conflicts.push(conflict(
                        "PITCH_CONTOUR_INVALID",
                        VoicebankErrorCode::InvalidArgument,
                        format!(
                            "pitch_contour[{point_index}].time_sec {} must be strictly greater than previous point time {previous}",
                            point.time_sec
                        ),
                        Some(unit),
                        Some(unit_index),
                        None,
                        format!("pitch_contour[{point_index}].time_sec"),
                        Some(json!({
                            "previous_time_sec": previous,
                            "time_sec": point.time_sec,
                        })),
                    ));
                }
            }
            previous_time = Some(point.time_sec);
        }
        if !point.value.is_finite() || !(0.0..=127.0).contains(&point.value) {
            conflicts.push(conflict(
                "PITCH_CONTOUR_INVALID",
                VoicebankErrorCode::InvalidArgument,
                format!(
                    "pitch_contour[{point_index}].value {} must be finite and within 0..=127",
                    point.value
                ),
                Some(unit),
                Some(unit_index),
                None,
                format!("pitch_contour[{point_index}].value"),
                Some(json!({ "value": point.value })),
            ));
        }
    }
    if let Some((main_start, main_end)) = main_window_sec {
        let first = &points[0];
        if first.time_sec.is_finite()
            && (first.time_sec - main_start).abs() > PITCH_CONTOUR_TIME_TOLERANCE_SEC
        {
            conflicts.push(conflict(
                "PITCH_CONTOUR_RANGE_MISMATCH",
                VoicebankErrorCode::InvalidArgument,
                format!(
                    "pitch_contour[0].time_sec {} must match main unit window start {main_start:.6} within {PITCH_CONTOUR_TIME_TOLERANCE_SEC}",
                    first.time_sec
                ),
                Some(unit),
                Some(unit_index),
                None,
                "pitch_contour[0].time_sec",
                Some(json!({
                    "expected_sec": main_start,
                    "actual_sec": first.time_sec,
                })),
            ));
        }
        let last_index = points.len() - 1;
        let last = &points[last_index];
        if last.time_sec.is_finite()
            && (last.time_sec - main_end).abs() > PITCH_CONTOUR_TIME_TOLERANCE_SEC
        {
            conflicts.push(conflict(
                "PITCH_CONTOUR_RANGE_MISMATCH",
                VoicebankErrorCode::InvalidArgument,
                format!(
                    "pitch_contour[{last_index}].time_sec {} must match main unit window end {main_end:.6} within {PITCH_CONTOUR_TIME_TOLERANCE_SEC}",
                    last.time_sec
                ),
                Some(unit),
                Some(unit_index),
                None,
                format!("pitch_contour[{last_index}].time_sec"),
                Some(json!({
                    "expected_sec": main_end,
                    "actual_sec": last.time_sec,
                })),
            ));
        }
    }
    conflicts
}

fn plan_mode_name(mode: PlanSyllableMode) -> &'static str {
    match mode {
        PlanSyllableMode::Cv => "cv",
        PlanSyllableMode::Vcv => "vcv",
        PlanSyllableMode::Cvvc => "cvvc",
    }
}

fn normalized_phone_label(value: &str) -> String {
    value.trim().to_ascii_lowercase()
}

/// Validate mode/field combinations that do not depend on the resolved
/// candidate. CV is the default; VCV/CVVC require explicit mode selection.
fn validate_mode_fields(
    unit: &PlanUnitInput,
    unit_index: usize,
    conflicts: &mut Vec<PlanConflict>,
) {
    match unit.mode {
        Some(PlanSyllableMode::Cv) => {
            for (field, present) in [
                ("previous_vowel", unit.previous_vowel.is_some()),
                (
                    "transition_candidate_id",
                    unit.transition_candidate_id.is_some(),
                ),
                ("transition", unit.transition.is_some()),
            ] {
                if present {
                    conflicts.push(conflict(
                        "MODE_CONFLICTS",
                        VoicebankErrorCode::InvalidArgument,
                        format!(
                            "mode 'cv' cannot be combined with {field}; omit {field} or select mode 'vcv'/'cvvc'"
                        ),
                        Some(unit),
                        Some(unit_index),
                        None,
                        field,
                        None,
                    ));
                }
            }
        }
        None => {
            for field in [
                ("previous_vowel", unit.previous_vowel.is_some()),
                (
                    "transition_candidate_id",
                    unit.transition_candidate_id.is_some(),
                ),
            ] {
                if field.1 {
                    conflicts.push(conflict(
                        "MODE_REQUIRED",
                        VoicebankErrorCode::InvalidArgument,
                        format!(
                            "{} requires an explicit mode; set mode=\"vcv\" or mode=\"cvvc\"",
                            field.0
                        ),
                        Some(unit),
                        Some(unit_index),
                        None,
                        field.0,
                        None,
                    ));
                }
            }
        }
        Some(PlanSyllableMode::Vcv) | Some(PlanSyllableMode::Cvvc) => {}
    }
}

fn check_transition_candidate_review(
    unit: &PlanUnitInput,
    unit_index: usize,
    candidate: &Candidate,
    field_path: &str,
    allow_auto: bool,
    conflicts: &mut Vec<PlanConflict>,
    notes: &mut Vec<String>,
) {
    match candidate.effective_review_state {
        ReviewState::Confirmed => {}
        ReviewState::AutoDraft => {
            if !allow_auto {
                conflicts.push(conflict(
                    "REVIEW_REQUIRED",
                    VoicebankErrorCode::ReviewRequired,
                    format!(
                        "transition candidate '{}' is auto_draft and allow_unconfirmed_auto is false",
                        candidate.candidate_id
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    field_path,
                    Some(json!({ "effective_review_state": "auto_draft" })),
                ));
            } else {
                notes.push(format!(
                    "transition candidate '{}' is auto_draft; allowed as an explicit trial plan",
                    candidate.candidate_id
                ));
            }
        }
        ReviewState::NeedsReview => conflicts.push(conflict(
            "REVIEW_REQUIRED",
            VoicebankErrorCode::ReviewRequired,
            format!(
                "transition candidate '{}' is needs_review and excluded from arrangement plans",
                candidate.candidate_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({ "effective_review_state": "needs_review" })),
        )),
        ReviewState::Disabled => conflicts.push(conflict(
            "REVIEW_REQUIRED",
            VoicebankErrorCode::ReviewRequired,
            format!(
                "transition candidate '{}' is disabled and excluded from arrangement plans",
                candidate.candidate_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({ "effective_review_state": "disabled" })),
        )),
    }
}

fn resolve_mode_transition<'a>(
    library: &'a LoadedLibrary,
    target_candidate: &Candidate,
    unit: &PlanUnitInput,
) -> Result<(&'a LoadedPhrase, Candidate, &'static str), (&'static str, String, &'static str)> {
    let (selector, field_path) = if let Some(value) = unit
        .transition_candidate_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        (value, "transition_candidate_id")
    } else if let Some(value) = unit
        .transition
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        (value, "transition")
    } else {
        return Err((
            "TRANSITION_NOT_FOUND",
            "mode vcv/cvvc requires transition_candidate_id (or a legacy transition selector within the target phrase)".into(),
            "transition_candidate_id",
        ));
    };
    if let Some((phrase, transition_candidate)) = library.find_phrase_by_candidate_id(selector) {
        if transition_candidate.kind != CandidateKind::Transition {
            return Err((
                "INVALID_TRANSITION_CANDIDATE",
                format!(
                    "candidate '{}' is not a transition candidate",
                    transition_candidate.candidate_id
                ),
                field_path,
            ));
        }
        return Ok((phrase, transition_candidate, field_path));
    }
    match resolve_transition_selector(library, target_candidate, selector) {
        Ok(candidate) => {
            let Some(phrase) = library.phrase(&candidate.phrase_id) else {
                return Err((
                    "TRANSITION_NOT_FOUND",
                    format!(
                        "transition phrase '{}' could not be loaded",
                        candidate.phrase_id
                    ),
                    field_path,
                ));
            };
            Ok((phrase, candidate, field_path))
        }
        Err(message) => Err(("TRANSITION_NOT_FOUND", message, field_path)),
    }
}

struct ModeTransitionInfo<'a> {
    phrase: &'a LoadedPhrase,
    candidate: Candidate,
    field_path: &'static str,
    boundary_sec: f64,
    right_sec: f64,
    target_onset_end_sec: f64,
}

#[allow(clippy::too_many_arguments)]
fn resolve_and_validate_mode_transition<'a>(
    library: &'a LoadedLibrary,
    target_phrase: &LoadedPhrase,
    target_candidate: &Candidate,
    mode: PlanSyllableMode,
    unit: &PlanUnitInput,
    unit_index: usize,
    allow_auto: bool,
    conflicts: &mut Vec<PlanConflict>,
    notes: &mut Vec<String>,
    media_cache: &mut HashMap<String, MediaState>,
    media_hashes: &mut BTreeMap<String, String>,
) -> Option<ModeTransitionInfo<'a>> {
    let (transition_phrase, transition_candidate, field_path) =
        match resolve_mode_transition(library, target_candidate, unit) {
            Ok(resolved) => resolved,
            Err((code, message, field_path)) => {
                conflicts.push(conflict(
                    code,
                    VoicebankErrorCode::MarkReferenceInvalid,
                    message,
                    Some(unit),
                    Some(unit_index),
                    None,
                    field_path,
                    None,
                ));
                return None;
            }
        };
    media_hashes.insert(
        transition_phrase.entry.phrase_id.clone(),
        transition_phrase.entry.content_sha256.clone(),
    );
    if transition_candidate.content_sha256 != transition_phrase.entry.content_sha256 {
        conflicts.push(conflict(
            "MEDIA_HASH_MISMATCH",
            VoicebankErrorCode::MediaHashMismatch,
            format!(
                "transition candidate media hash does not match phrase '{}'",
                transition_phrase.entry.phrase_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({
                "candidate_content_sha256": transition_candidate.content_sha256,
                "phrase_content_sha256": transition_phrase.entry.content_sha256,
            })),
        ));
    } else if verify_media(transition_phrase, media_cache) == MediaState::Mismatch {
        conflicts.push(conflict(
            "MEDIA_HASH_MISMATCH",
            VoicebankErrorCode::MediaHashMismatch,
            format!(
                "transition media file '{}' SHA-256 no longer matches content_sha256 '{}'",
                transition_phrase.entry.wav_rel_path, transition_phrase.entry.content_sha256
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({
                "wav_rel_path": transition_phrase.entry.wav_rel_path,
                "expected_content_sha256": transition_phrase.entry.content_sha256,
            })),
        ));
    }
    check_transition_candidate_review(
        unit,
        unit_index,
        &transition_candidate,
        field_path,
        allow_auto,
        conflicts,
        notes,
    );
    if transition_candidate.kind != CandidateKind::Transition {
        conflicts.push(conflict(
            "INVALID_TRANSITION_CANDIDATE",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "candidate '{}' is not a transition candidate",
                transition_candidate.candidate_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            None,
        ));
        return None;
    }
    if transition_candidate.transition_kind != Some(TransitionKind::CrossSyllableVc) {
        conflicts.push(conflict(
            "TRANSITION_KIND_MISMATCH",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "mode {} requires a cross_syllable_vc transition; candidate '{}' has kind {:?}",
                plan_mode_name(mode),
                transition_candidate.candidate_id,
                transition_candidate
                    .transition_kind
                    .map(|kind| kind.as_str())
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({
                "transition_kind": transition_candidate.transition_kind.map(|kind| kind.as_str()),
            })),
        ));
        return None;
    }
    let Some(boundary) = transition_candidate
        .boundary_sec
        .filter(|value| value.is_finite())
    else {
        conflicts.push(conflict(
            "TRANSITION_BOUNDARY_INVALID",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "transition candidate '{}' has no finite boundary_sec",
                transition_candidate.candidate_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            None,
        ));
        return None;
    };

    let same_phrase = transition_phrase.entry.phrase_id == target_phrase.entry.phrase_id;
    if mode == PlanSyllableMode::Vcv && !same_phrase {
        conflicts.push(conflict(
            "TRANSITION_PHRASE_MISMATCH",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "mode vcv requires a transition from the target phrase '{}'; candidate '{}' belongs to '{}'",
                target_phrase.entry.phrase_id,
                transition_candidate.candidate_id,
                transition_phrase.entry.phrase_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({
                "target_phrase_id": target_phrase.entry.phrase_id,
                "transition_phrase_id": transition_phrase.entry.phrase_id,
            })),
        ));
        return None;
    }
    let syllables = &transition_phrase.marks.syllables;
    let from_index = syllables.iter().position(|syllable| {
        syllable.id.as_str()
            == transition_candidate
                .from_syllable_id
                .as_deref()
                .unwrap_or("")
    });
    let to_id = transition_candidate.to_syllable_id.as_deref();
    let to_index = to_id.and_then(|id| syllables.iter().position(|syllable| syllable.id == id));
    let adjacent = matches!((from_index, to_index), (Some(from), Some(to)) if to == from + 1);
    if !adjacent {
        conflicts.push(conflict(
            "TRANSITION_NOT_ADJACENT",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "transition candidate '{}' must link adjacent syllables in phrase '{}' (from '{}', to {:?})",
                transition_candidate.candidate_id,
                transition_phrase.entry.phrase_id,
                transition_candidate
                    .from_syllable_id
                    .as_deref()
                    .unwrap_or(""),
                transition_candidate.to_syllable_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({
                "from_syllable_id": transition_candidate.from_syllable_id,
                "to_syllable_id": transition_candidate.to_syllable_id,
            })),
        ));
        return None;
    }
    if (mode == PlanSyllableMode::Vcv || same_phrase)
        && to_id != Some(target_candidate.object_id.as_str())
    {
        conflicts.push(conflict(
            "TRANSITION_NOT_ADJACENT",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "transition candidate '{}' leads to syllable '{}' rather than target syllable '{}'",
                transition_candidate.candidate_id,
                transition_candidate
                    .to_syllable_id
                    .as_deref()
                    .unwrap_or("<none>"),
                target_candidate.object_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({
                "expected_to_syllable_id": target_candidate.object_id,
                "actual_to_syllable_id": transition_candidate.to_syllable_id,
            })),
        ));
        return None;
    }

    let Some(previous_vowel_raw) = unit
        .previous_vowel
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        conflicts.push(conflict(
            "PREVIOUS_VOWEL_REQUIRED",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "mode {} requires a non-empty previous_vowel",
                plan_mode_name(mode)
            ),
            Some(unit),
            Some(unit_index),
            None,
            "previous_vowel",
            None,
        ));
        return None;
    };
    let Some(previous_syllable) = transition_phrase.marks.syllables.iter().find(|syllable| {
        syllable.id.as_str()
            == transition_candidate
                .from_syllable_id
                .as_deref()
                .unwrap_or("")
    }) else {
        conflicts.push(conflict(
            "PREVIOUS_VOWEL_MISMATCH",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "previous syllable '{}' is missing from transition phrase '{}'",
                transition_candidate
                    .from_syllable_id
                    .as_deref()
                    .unwrap_or(""),
                transition_phrase.entry.phrase_id
            ),
            Some(unit),
            Some(unit_index),
            None,
            "previous_vowel",
            None,
        ));
        return None;
    };
    let previous_requested = normalized_phone_label(previous_vowel_raw);
    let previous_syllable_phones: Vec<&PhoneSegment> = previous_syllable
        .phone_ids
        .iter()
        .filter_map(|phone_id| {
            transition_phrase
                .marks
                .phones
                .iter()
                .find(|phone| phone.id == *phone_id)
        })
        .collect();
    let previous_nuclei: Vec<&PhoneSegment> = previous_syllable_phones
        .into_iter()
        .filter(|phone| phone.role == PhoneRole::Nucleus)
        .collect();
    let available_nuclei: Vec<&str> = previous_nuclei
        .iter()
        .map(|phone| phone.label.as_str())
        .collect();
    let matching_nuclei: Vec<&PhoneSegment> = previous_nuclei
        .iter()
        .copied()
        .filter(|phone| normalized_phone_label(&phone.label) == previous_requested)
        .collect();
    if matching_nuclei.is_empty() {
        conflicts.push(conflict(
            "PREVIOUS_VOWEL_MISMATCH",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "previous_vowel '{}' does not match a nucleus phone of previous syllable '{}' ({:?})",
                previous_vowel_raw, previous_syllable.id, available_nuclei
            ),
            Some(unit),
            Some(unit_index),
            None,
            "previous_vowel",
            Some(json!({
                "requested": previous_vowel_raw,
                "available_nuclei": available_nuclei,
            })),
        ));
        return None;
    }
    let Some(previous_nucleus) = matching_nuclei.iter().copied().find(|phone| {
        phone.start_sec.is_finite()
            && phone.end_sec.is_finite()
            && phone.start_sec <= transition_candidate.start_sec + TIME_EPS
            && transition_candidate.start_sec < phone.end_sec
    }) else {
        conflicts.push(conflict(
            "PREVIOUS_VOWEL_MISMATCH",
            VoicebankErrorCode::InvalidArgument,
            format!(
                "transition start {:.6}s is not inside previous nucleus '{}' of '{}'",
                transition_candidate.start_sec, previous_vowel_raw, previous_syllable.id
            ),
            Some(unit),
            Some(unit_index),
            None,
            "previous_vowel",
            Some(json!({
                "transition_start_sec": transition_candidate.start_sec,
                "previous_nucleus_windows_sec": matching_nuclei.iter().map(|phone| [phone.start_sec, phone.end_sec]).collect::<Vec<_>>(),
            })),
        ));
        return None;
    };

    let tolerance = 1.0 / f64::from(transition_phrase.marks.sample_rate.max(1));
    let consonant = transition_candidate
        .phones
        .iter()
        .find(|phone| {
            phone.role == PhoneRole::Onset
                && phone.start_sec >= previous_nucleus.end_sec - tolerance
        })
        .or_else(|| {
            transition_candidate
                .phones
                .iter()
                .find(|phone| phone.role == PhoneRole::Onset)
        })
        .map(|phone| (phone.label.clone(), phone.start_sec, phone.end_sec))
        .or_else(|| {
            transition_phrase
                .marks
                .phones
                .iter()
                .find(|phone| {
                    phone.role == PhoneRole::Onset
                        && phone.start_sec >= previous_nucleus.end_sec - tolerance
                })
                .map(|phone| (phone.label.clone(), phone.start_sec, phone.end_sec))
        });
    let Some((consonant_label, consonant_start, consonant_end)) = consonant else {
        conflicts.push(conflict(
            "TRANSITION_ONSET_MISMATCH",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "transition candidate '{}' has no onset consonant after previous vowel '{}'",
                transition_candidate.candidate_id, previous_vowel_raw
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            None,
        ));
        return None;
    };
    if (boundary - consonant_start).abs() > tolerance
        || (boundary - previous_nucleus.end_sec).abs() > tolerance
        || boundary < transition_candidate.start_sec - tolerance
        || boundary > transition_candidate.end_sec + tolerance
    {
        conflicts.push(conflict(
            "TRANSITION_BOUNDARY_INVALID",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "transition boundary {:.6}s must align with consonant '{}' start {:.6}s and previous vowel end {:.6}s within {:.6}s",
                boundary, consonant_label, consonant_start, previous_nucleus.end_sec, tolerance
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({
                "boundary_sec": boundary,
                "consonant_label": consonant_label,
                "consonant_start_sec": consonant_start,
                "previous_vowel_end_sec": previous_nucleus.end_sec,
                "tolerance_sec": tolerance,
            })),
        ));
        return None;
    }
    let right = transition_candidate.end_sec.min(consonant_end);
    if !right.is_finite() || right <= boundary {
        conflicts.push(conflict(
            "TRANSITION_BOUNDARY_INVALID",
            VoicebankErrorCode::MarkReferenceInvalid,
            format!(
                "transition candidate '{}' has no usable consonant span after boundary {:.6}s (right {:.6}s)",
                transition_candidate.candidate_id, boundary, right
            ),
            Some(unit),
            Some(unit_index),
            None,
            field_path,
            Some(json!({
                "boundary_sec": boundary,
                "right_sec": right,
                "transition_end_sec": transition_candidate.end_sec,
                "consonant_end_sec": consonant_end,
            })),
        ));
        return None;
    }

    let target_onset_end_sec = match mode {
        PlanSyllableMode::Vcv => {
            let Some(first) = target_candidate.phones.first() else {
                conflicts.push(conflict(
                    "TRANSITION_ONSET_MISMATCH",
                    VoicebankErrorCode::MarkReferenceInvalid,
                    format!(
                        "target candidate '{}' has no phones to match transition consonant '{}'",
                        target_candidate.candidate_id, consonant_label
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    field_path,
                    None,
                ));
                return None;
            };
            if first.role != PhoneRole::Onset
                || normalized_phone_label(&first.label) != normalized_phone_label(&consonant_label)
            {
                conflicts.push(conflict(
                    "TRANSITION_ONSET_MISMATCH",
                    VoicebankErrorCode::MarkReferenceInvalid,
                    format!(
                        "target candidate '{}' first phone is '{}' ({:?}) but transition consonant is '{}'",
                        target_candidate.candidate_id,
                        first.label,
                        first.role,
                        consonant_label
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    field_path,
                    Some(json!({
                        "transition_consonant": consonant_label,
                        "target_onset": first.label,
                    })),
                ));
                return None;
            }
            if !first.end_sec.is_finite() || first.end_sec <= first.start_sec {
                conflicts.push(conflict(
                    "TRANSITION_ONSET_MISMATCH",
                    VoicebankErrorCode::MarkReferenceInvalid,
                    format!(
                        "target onset phone '{}' has an invalid window [{}, {})",
                        first.label, first.start_sec, first.end_sec
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    field_path,
                    None,
                ));
                return None;
            }
            first.end_sec
        }
        PlanSyllableMode::Cvvc => {
            let Some(target_onset) = target_candidate
                .phones
                .iter()
                .find(|phone| phone.role == PhoneRole::Onset)
            else {
                conflicts.push(conflict(
                    "NO_TARGET_ONSET",
                    VoicebankErrorCode::InvalidArgument,
                    format!(
                        "mode cvvc requires target candidate '{}' to have an onset phone",
                        target_candidate.candidate_id
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    "candidate_id",
                    None,
                ));
                return None;
            };
            if normalized_phone_label(&target_onset.label)
                != normalized_phone_label(&consonant_label)
            {
                conflicts.push(conflict(
                    "TRANSITION_ONSET_MISMATCH",
                    VoicebankErrorCode::MarkReferenceInvalid,
                    format!(
                        "target candidate '{}' onset is '{}' but transition consonant is '{}'",
                        target_candidate.candidate_id, target_onset.label, consonant_label
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    field_path,
                    Some(json!({
                        "transition_consonant": consonant_label,
                        "target_onset": target_onset.label,
                    })),
                ));
                return None;
            }
            if !target_onset.end_sec.is_finite() || target_onset.end_sec <= target_onset.start_sec {
                conflicts.push(conflict(
                    "TRANSITION_ONSET_MISMATCH",
                    VoicebankErrorCode::MarkReferenceInvalid,
                    format!(
                        "target onset phone '{}' has an invalid window [{}, {})",
                        target_onset.label, target_onset.start_sec, target_onset.end_sec
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    field_path,
                    None,
                ));
                return None;
            }
            target_onset.end_sec
        }
        PlanSyllableMode::Cv => return None,
    };
    Some(ModeTransitionInfo {
        phrase: transition_phrase,
        candidate: transition_candidate,
        field_path,
        boundary_sec: boundary,
        right_sec: right,
        target_onset_end_sec,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_unit(
    sources: PlanSources,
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
    let mut raw_fade_sec = unit.fade_sec;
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
        raw_fade_sec = None;
    }
    let mut sanitize_unit_fade = |field: &str, value: Option<f64>| -> Option<f64> {
        match value {
            Some(value) if !value.is_finite() || value < 0.0 => {
                conflicts.push(conflict(
                    "INVALID_FADE",
                    VoicebankErrorCode::InvalidArgument,
                    format!("{field} {value} must be finite and >= 0"),
                    Some(unit),
                    Some(unit_index),
                    None,
                    field,
                    None,
                ));
                None
            }
            other => other,
        }
    };
    let fade_in_sec = sanitize_unit_fade("fade_in_sec", unit.fade_in_sec);
    let fade_out_sec = sanitize_unit_fade("fade_out_sec", unit.fade_out_sec);
    let seams = sanitize_seams(unit, unit_index, &unit.seams, &mut conflicts);
    let fade_settings = FadeSettings {
        default_fade_sec: fade_sec,
        raw_fade_sec,
        fade_in_sec,
        fade_out_sec,
        seams,
    };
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
    if unit.pitch_contour.is_some()
        && unit
            .target_pitch_midi
            .is_some_and(|target| target.is_finite())
    {
        conflicts.push(conflict(
            "CONFLICTING_PITCH_TARGETS",
            VoicebankErrorCode::InvalidArgument,
            "pitch_contour and target_pitch_midi are mutually exclusive",
            Some(unit),
            Some(unit_index),
            None,
            "pitch_contour",
            None,
        ));
    }
    validate_mode_fields(unit, unit_index, &mut conflicts);
    unit_plan.gain = gain;

    let allow_auto = unit.allow_unconfirmed_auto.unwrap_or(true);
    let bank_unit = if let PlanSources::Bank(library) = sources {
        let Some((phrase, candidate)) = library.find_phrase_by_candidate_id(&unit.candidate_id)
        else {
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

        Some((library, phrase, candidate))
    } else {
        None
    };

    if let Some(fragments) = &unit.fragments {
        // Caller selects every cut. No inferred split, phoneme or fade.
        let bad = |field: &str, msg: &str| {
            conflict(
                "INVALID_FRAGMENT",
                VoicebankErrorCode::InvalidArgument,
                msg,
                Some(unit),
                Some(unit_index),
                None,
                field,
                None,
            )
        };
        if fragments.is_empty()
            || fragments.len() > 128
            || unit.mode.is_some()
            || unit.transition.is_some()
            || unit.stable_vowel_region_sec.is_some()
            || unit.seams.is_some()
            || unit.fade_sec.is_some()
            || unit.fade_in_sec.is_some()
            || unit.fade_out_sec.is_some()
        {
            conflicts.push(bad(
                "fragments",
                "supply 1..128 explicit cuts; omit automatic geometry and put fades on the cuts",
            ));
        } else {
            for (idx, f) in fragments.iter().enumerate() {
                let id = f.candidate_id.as_deref().unwrap_or(&unit.candidate_id);
                let field = format!("fragments[{idx}]");
                let media = match sources {
                    PlanSources::Files(files) => {
                        let Some(file) = files.get(id) else {
                            conflicts.push(bad(&field, "unknown WAV source"));
                            continue;
                        };
                        file.clone()
                    }
                    PlanSources::Bank(library) => {
                        let Some((ph, c)) = library.find_phrase_by_candidate_id(id) else {
                            conflicts.push(bad(&field, "unknown fragment candidate"));
                            continue;
                        };
                        if !matches!(c.effective_review_state, ReviewState::Confirmed)
                            && !(allow_auto && c.effective_review_state == ReviewState::AutoDraft)
                        {
                            conflicts.push(conflict(
                                "REVIEW_REQUIRED",
                                VoicebankErrorCode::ReviewRequired,
                                "fragment candidate not approved",
                                Some(unit),
                                Some(unit_index),
                                None,
                                field,
                                None,
                            ));
                            continue;
                        }
                        if verify_media(ph, media_cache) == MediaState::Mismatch {
                            conflicts.push(conflict(
                                "MEDIA_HASH_MISMATCH",
                                VoicebankErrorCode::MediaHashMismatch,
                                "fragment media changed",
                                Some(unit),
                                Some(unit_index),
                                None,
                                field,
                                None,
                            ));
                            continue;
                        }
                        media_hashes.insert(c.phrase_id.clone(), c.content_sha256.clone());
                        PartMedia::from_candidate(ph, &c)
                    }
                };
                let [l, r] = f.source_window_sec;
                let rate = f.playback_rate.unwrap_or(1.);
                let mult = f.gain.unwrap_or(1.);
                let (fi, fo) = (f.fade_in_sec.unwrap_or(0.), f.fade_out_sec.unwrap_or(0.));
                let (si, so) = (
                    f.fade_in_shape.unwrap_or(1.),
                    f.fade_out_shape.unwrap_or(1.),
                );
                if !l.is_finite()
                    || !r.is_finite()
                    || !rate.is_finite()
                    || l < media.start_sec - 1e-7
                    || r > media.end_sec + 1e-7
                    || r <= l
                    || rate <= 0.
                    || [mult, fi, fo, si, so]
                        .iter()
                        .any(|v| !v.is_finite() || *v < 0.)
                    || (f.start_sec.is_some() && f.gap_sec.is_some())
                {
                    conflicts.push(bad(&field,"check source bounds, rate, gain, fades and mutually exclusive start_sec/gap_sec"));
                    continue;
                }
                let start = f.start_sec.unwrap_or_else(|| {
                    unit_plan
                        .parts
                        .last()
                        .map_or(unit.anchor_sec, |p| p.project_end_sec)
                        + f.gap_sec.unwrap_or(0.)
                });
                let name = f.name.clone().unwrap_or_else(|| media.reading.clone());
                let mut p = make_window_part(
                    PlanPartRole::Whole,
                    media,
                    l,
                    start,
                    (r - l) / rate,
                    rate,
                    gain * mult,
                    fi,
                    fo,
                );
                p.name = name;
                p.fade_in_shape = si;
                p.fade_out_shape = so;
                unit_plan.parts.push(p);
            }
            finalize_parts(unit_index, &mut unit_plan.parts);
            if let Some((start, end)) = main_pitch_window(&unit_plan.parts) {
                unit_plan.project_start_sec = start;
                unit_plan.duration_sec = end - start;
                if (end - unit.end_sec).abs() > 1e-5 || start > unit.anchor_sec + 1e-5 {
                    conflicts.push(bad(
                        "end_sec",
                        "anchor must lie within fragment span and end must equal the last edge",
                    ));
                }
                if conflicts.is_empty() {
                    apply_unit_normalization(
                        sources,
                        unit,
                        unit_index,
                        &mut unit_plan,
                        &mut conflicts,
                    );
                    for (idx, part) in unit_plan.parts.iter().enumerate() {
                        if let Some((path, duration)) =
                            sources.path_and_duration(&part.candidate_id)
                        {
                            conflicts.extend(check_part_constraints(
                                unit,
                                unit_index,
                                duration,
                                idx,
                                part,
                                base_operation_index,
                            ));
                            local_operations.extend(build_part_operations(
                                unit,
                                unit_index,
                                path,
                                &input.root_track_id,
                                std::slice::from_ref(part),
                            ));
                        }
                    }
                    if let Some(target_pitch_midi) = unit.target_pitch_midi {
                        local_operations.push(PlanOperation::TransformCurve {
                            unit_id: unit.unit_id.clone(),
                            unit_index,
                            candidate_index: unit_index,
                            candidate_id: unit.candidate_id.clone(),
                            track_id: input.root_track_id.clone(),
                            param: "pitch".into(),
                            start_sec: start,
                            end_sec: end,
                            target_pitch_midi,
                            transform: "shift_to_note".into(),
                        });
                    }
                }
            }
        }
    } else if let Some((library, phrase, candidate)) = bank_unit {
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
                    phrase,
                    &candidate,
                    &fade_settings,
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
                if unit.mode.unwrap_or(PlanSyllableMode::Cv) != PlanSyllableMode::Cv {
                    conflicts.push(conflict(
                    "MODE_REQUIRES_SYLLABLE",
                    VoicebankErrorCode::InvalidArgument,
                    format!(
                        "mode '{}' requires a syllable candidate; transition candidates are planned as CV",
                        plan_mode_name(unit.mode.unwrap_or(PlanSyllableMode::Cv))
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    "mode",
                    None,
                ));
                }
                plan_transition_geometry(
                    library,
                    input,
                    unit,
                    unit_index,
                    base_operation_index,
                    phrase,
                    &candidate,
                    &fade_settings,
                    gain,
                    &mut unit_plan,
                    &mut conflicts,
                    &mut alternatives,
                    &mut notes,
                    &mut local_operations,
                );
            }
        }
    }
    if let Some(curves) = &unit.expression {
        for (param, points) in curves {
            if param == "pitch"
                || param.trim().is_empty()
                || !(2..=512).contains(&points.len())
                || points.windows(2).any(|p| p[0].time_sec >= p[1].time_sec)
                || points.iter().any(|p| {
                    !p.value.is_finite()
                        || !p.time_sec.is_finite()
                        || p.time_sec < unit_plan.project_start_sec - 1e-6
                        || p.time_sec > unit_plan.project_end_sec + 1e-6
                })
            {
                conflicts.push(conflict(
                    "INVALID_EXPRESSION",
                    VoicebankErrorCode::InvalidArgument,
                    "use 2..512 increasing points within the unit and pitch_contour for pitch",
                    Some(unit),
                    Some(unit_index),
                    None,
                    "expression",
                    None,
                ));
                continue;
            }
            local_operations.push(PlanOperation::TransformContour {
                unit_id: unit.unit_id.clone(),
                unit_index,
                candidate_index: unit_index,
                candidate_id: unit.candidate_id.clone(),
                track_id: input.root_track_id.clone(),
                param: param.clone(),
                start_sec: points[0].time_sec,
                end_sec: points[points.len() - 1].time_sec,
                points: points.clone(),
            });
        }
    }
    if let Some(points) = &unit.pitch_contour {
        let main_window_sec = main_pitch_window(&unit_plan.parts);
        let contour_conflicts = validate_pitch_contour(unit, unit_index, main_window_sec, points);
        if contour_conflicts.is_empty() {
            if let Some((main_start, main_end)) = main_window_sec {
                local_operations.push(PlanOperation::TransformContour {
                    unit_id: unit.unit_id.clone(),
                    unit_index,
                    candidate_index: unit_index,
                    candidate_id: unit_plan.candidate_id.clone(),
                    track_id: input.root_track_id.clone(),
                    param: "pitch".into(),
                    start_sec: main_start,
                    end_sec: main_end,
                    points: points.clone(),
                });
                unit_plan.pitch_contour = Some(points.clone());
            }
        } else {
            conflicts.extend(contour_conflicts);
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
    fade_settings: &FadeSettings,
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
    let mode = unit.mode.unwrap_or(PlanSyllableMode::Cv);
    let mode_transition = if matches!(mode, PlanSyllableMode::Vcv | PlanSyllableMode::Cvvc) {
        match resolve_and_validate_mode_transition(
            library,
            phrase,
            candidate,
            mode,
            unit,
            unit_index,
            allow_auto,
            conflicts,
            notes,
            media_cache,
            media_hashes,
        ) {
            Some(info) => Some(info),
            None => return,
        }
    } else {
        None
    };
    let anchor = unit.anchor_sec;
    let end = unit.end_sec;
    let source_end = candidate.end_sec;
    let target_project_start = anchor - (vowel_onset - candidate.start_sec);
    let mut source_start = candidate.start_sec;
    let mut project_start = target_project_start;
    if mode == PlanSyllableMode::Vcv {
        let info = mode_transition
            .as_ref()
            .expect("validated vcv transition info");
        source_start = info.candidate.start_sec;
        project_start = anchor - (vowel_onset - source_start);
    }
    let target_start_sec = project_start + (candidate.start_sec - source_start);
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
    let mut outer_in = 0.0;
    let mut outer_out = 0.0;
    let mut incoming: Option<f64> = None;
    let mut vc_start: Option<f64> = None;
    if matches!(mode, PlanSyllableMode::Vcv | PlanSyllableMode::Cvvc) {
        if mode == PlanSyllableMode::Cvvc {
            let info = mode_transition
                .as_ref()
                .expect("validated cvvc transition info");
            let boundary = info.boundary_sec;
            let transition_start = info.candidate.start_sec;
            let boundary_left = boundary - transition_start;
            if !boundary_left.is_finite() || boundary_left <= 0.0 {
                conflicts.push(conflict(
                    "TRANSITION_BOUNDARY_INVALID",
                    VoicebankErrorCode::MarkReferenceInvalid,
                    format!(
                        "transition boundary {:.6}s must be after transition start {:.6}s",
                        boundary, transition_start
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    info.field_path,
                    None,
                ));
                return;
            }
            let target_onset_duration = info.target_onset_end_sec - candidate.start_sec;
            let incoming_value = fade_settings
                .default_fade_sec
                .min(info.right_sec - boundary)
                .min(target_onset_duration / 2.0)
                .min((anchor - candidate.start_sec) / 2.0);
            if !incoming_value.is_finite() || incoming_value < 0.001 {
                conflicts.push(conflict(
                    "INSUFFICIENT_VC_OVERLAP",
                    VoicebankErrorCode::InvalidArgument,
                    format!(
                        "vc overlap {incoming_value:.6}s is below the 0.001s minimum; consonant span, fade_sec or target window is too short"
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    info.field_path,
                    Some(json!({
                        "incoming_sec": incoming_value,
                        "boundary_sec": boundary,
                        "right_sec": info.right_sec,
                        "target_onset_end_sec": info.target_onset_end_sec,
                        "target_start_sec": candidate.start_sec,
                        "anchor_sec": anchor,
                        "fade_sec": fade_settings.default_fade_sec,
                    })),
                ));
                return;
            }
            let vc_start_value = target_project_start - boundary_left;
            if vc_start_value < 0.0 {
                let deficit = -vc_start_value;
                conflicts.push(conflict(
                    "INSUFFICIENT_PREROLL",
                    VoicebankErrorCode::InsufficientPreroll,
                    format!(
                        "vc bridge starts at project {:.4}s before project time 0 (deficit {:.4}s); move target right or trim the transition",
                        vc_start_value, deficit
                    ),
                    Some(unit),
                    Some(unit_index),
                    None,
                    "anchor_sec",
                    Some(json!({
                        "vc_start_sec": vc_start_value,
                        "min_anchor_shift_sec": deficit,
                    })),
                ));
                alternatives.push(PlanAlternative {
                    code: "MOVE_TARGET_RIGHT".into(),
                    description: format!(
                        "move target right by {:.4}s so the VC bridge starts at project 0 (anchor {:.4}s, end {:.4}s)",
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
                    reason: Some("shift the unit right to fit the VC bridge pre-roll".into()),
                });
                return;
            }
            incoming = Some(incoming_value);
            vc_start = Some(vc_start_value);
        }
        let total = end - vc_start.unwrap_or(project_start);
        outer_in = fade_settings
            .fade_in_sec
            .unwrap_or_else(|| 0.006_f64.min(total / 8.0));
        outer_out = fade_settings
            .fade_out_sec
            .unwrap_or_else(|| 0.018_f64.min(total / 6.0));
    }
    let vc_part: Option<PlanPart> = if mode == PlanSyllableMode::Cvvc {
        let info = mode_transition
            .as_ref()
            .expect("validated cvvc transition info");
        let boundary = info.boundary_sec;
        let transition_start = info.candidate.start_sec;
        let boundary_left = boundary - transition_start;
        let incoming_value = incoming.expect("computed cvvc incoming overlap");
        let vc_fade_in = outer_in.min(boundary_left / 2.0);
        Some(make_window_part(
            PlanPartRole::Vc,
            PartMedia::from_candidate(info.phrase, &info.candidate),
            transition_start,
            vc_start.expect("computed cvvc vc start"),
            boundary_left + incoming_value,
            1.0,
            gain,
            vc_fade_in,
            incoming_value,
        ))
    } else {
        None
    };
    let mut used_region: Option<[f64; 2]> = None;
    let mut planned_parts: Option<Vec<PlanPart>> = None;
    if delta.abs() < 1e-9 {
        notes.push(
            "target duration matches natural syllable; keeping original speed whole clip".into(),
        );
        let (whole_fade_in, whole_fade_out) = match mode {
            PlanSyllableMode::Cv => fade_settings.whole_fades(),
            PlanSyllableMode::Vcv => (outer_in, outer_out),
            PlanSyllableMode::Cvvc => (incoming.unwrap_or(0.0), outer_out),
        };
        planned_parts = Some(vec![make_window_part(
            PlanPartRole::Whole,
            PartMedia::from_candidate(phrase, candidate),
            source_start,
            project_start,
            source_end - source_start,
            1.0,
            gain,
            whole_fade_in,
            whole_fade_out,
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
                let fade = fade_settings
                    .default_fade_sec
                    .min(body / 4.0)
                    .min((right - left) / 4.0);
                if fade + TIME_EPS < fade_settings.default_fade_sec {
                    notes.push(format!(
                        "fade clamped from {:.4}s to {:.4}s by stable body/region length",
                        fade_settings.default_fade_sec, fade
                    ));
                }
                let rate = (right - left) / body;
                if !rate.is_finite()
                    || !(MIN_PLAYBACK_RATE - TIME_EPS..=MAX_PLAYBACK_RATE + TIME_EPS)
                        .contains(&rate)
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
                    let head_fade_in = match mode {
                        PlanSyllableMode::Cv => fade_settings.fade_in_sec.unwrap_or(0.0),
                        PlanSyllableMode::Vcv => outer_in,
                        PlanSyllableMode::Cvvc => incoming.unwrap_or(0.0),
                    };
                    let tail_fade_out = match mode {
                        PlanSyllableMode::Cv => fade_settings.fade_out_sec.unwrap_or(0.0),
                        PlanSyllableMode::Vcv | PlanSyllableMode::Cvvc => outer_out,
                    };
                    let head = make_window_part(
                        PlanPartRole::Head,
                        PartMedia::from_candidate(phrase, candidate),
                        source_start,
                        project_start,
                        left - source_start + fade,
                        1.0,
                        gain,
                        head_fade_in,
                        fade,
                    );
                    let vowel = make_window_part(
                        PlanPartRole::Vowel,
                        PartMedia::from_candidate(phrase, candidate),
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
                        PartMedia::from_candidate(phrase, candidate),
                        right - fade,
                        join + body - fade,
                        source_end - right + fade,
                        1.0,
                        gain,
                        fade,
                        tail_fade_out,
                    );
                    planned_parts = Some(vec![head, vowel, tail]);
                }
            }
        }
    }
    let Some(mut parts) = planned_parts else {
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
    if let Some(vc_part) = vc_part {
        parts.insert(0, vc_part);
    }
    let unit_start = if mode == PlanSyllableMode::Cvvc {
        vc_start.unwrap_or(project_start)
    } else {
        project_start
    };
    unit_plan.project_start_sec = finite_or_zero(unit_start);
    unit_plan.project_end_sec = finite_or_zero(end);
    unit_plan.duration_sec = finite_or_zero(end - unit_start);
    unit_plan.parts = parts;
    let handoff = match mode {
        PlanSyllableMode::Cv => PlanHandoff {
            mode: PlanSyllableMode::Cv,
            vowel_anchor_sec: anchor,
            target_start_sec,
            target_end_sec: end,
            boundary_sec: None,
            previous_window_sec: None,
            previous_vowel: None,
            transition_candidate_id: None,
            fallback_reason: None,
        },
        PlanSyllableMode::Vcv => {
            let info = mode_transition
                .as_ref()
                .expect("validated vcv transition info");
            let boundary_project = project_start + (info.boundary_sec - source_start);
            PlanHandoff {
                mode: PlanSyllableMode::Vcv,
                vowel_anchor_sec: anchor,
                target_start_sec,
                target_end_sec: end,
                boundary_sec: Some(boundary_project),
                previous_window_sec: Some([project_start, boundary_project]),
                previous_vowel: unit.previous_vowel.clone(),
                transition_candidate_id: Some(info.candidate.candidate_id.clone()),
                fallback_reason: None,
            }
        }
        PlanSyllableMode::Cvvc => {
            let info = mode_transition
                .as_ref()
                .expect("validated cvvc transition info");
            let vc_start_value = vc_start.expect("computed cvvc vc start");
            let incoming_value = incoming.expect("computed cvvc incoming overlap");
            PlanHandoff {
                mode: PlanSyllableMode::Cvvc,
                vowel_anchor_sec: anchor,
                target_start_sec,
                target_end_sec: end,
                boundary_sec: Some(target_start_sec),
                previous_window_sec: Some([vc_start_value, target_start_sec + incoming_value]),
                previous_vowel: unit.previous_vowel.clone(),
                transition_candidate_id: Some(info.candidate.candidate_id.clone()),
                fallback_reason: None,
            }
        }
    };
    unit_plan.handoff = Some(handoff);

    // Optional natural transition attached to a syllable unit.
    if let Some(selector) = unit.transition.as_ref().filter(|_| unit.mode.is_none()) {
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
                let part = make_window_part(
                    PlanPartRole::Transition,
                    PartMedia::from_candidate(other_phrase, &transition_candidate),
                    transition_candidate.start_sec,
                    project_start,
                    transition_candidate.end_sec - transition_candidate.start_sec,
                    1.0,
                    gain,
                    0.0,
                    0.0,
                );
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

    finalize_parts(unit_index, &mut unit_plan.parts);
    apply_seams(&fade_settings.seams, &mut unit_plan.parts);
    apply_unit_normalization(
        PlanSources::Bank(library),
        unit,
        unit_index,
        unit_plan,
        conflicts,
    );

    // Validate constraints after final fades and normalization so seam
    // overrides and the normalized gain are what gets checked/emitted.
    for (part_index, part) in unit_plan.parts.iter().enumerate() {
        if is_neighbour_role(part.role) {
            if let Some((transition_phrase, _)) =
                library.find_phrase_by_candidate_id(&part.candidate_id)
            {
                let part_conflicts = check_part_constraints(
                    unit,
                    unit_index,
                    transition_phrase.marks.duration_sec,
                    part_index,
                    part,
                    base_operation_index,
                );
                conflicts.extend(part_conflicts);
            }
            continue;
        }
        let part_conflicts = check_part_constraints(
            unit,
            unit_index,
            phrase.marks.duration_sec,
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
        &phrase.wav_path,
        &input.root_track_id,
        &unit_plan.parts,
    ));
    if let Some(target_pitch) = unit.target_pitch_midi.filter(|value| value.is_finite()) {
        if let Some((main_start, main_end)) = main_pitch_window(&unit_plan.parts) {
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

#[allow(clippy::too_many_arguments)]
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
    library: &LoadedLibrary,
    input: &PlanSyllablesInput,
    unit: &PlanUnitInput,
    unit_index: usize,
    base_operation_index: usize,
    phrase: &LoadedPhrase,
    candidate: &Candidate,
    fade_settings: &FadeSettings,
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
    let (whole_fade_in, whole_fade_out) = fade_settings.whole_fades();
    let part = make_window_part(
        PlanPartRole::Whole,
        PartMedia::from_candidate(phrase, candidate),
        source_start,
        project_start,
        length,
        1.0,
        gain,
        whole_fade_in,
        whole_fade_out,
    );
    unit_plan.project_start_sec = finite_or_zero(project_start);
    unit_plan.project_end_sec = finite_or_zero(end);
    unit_plan.duration_sec = finite_or_zero(end - project_start);
    unit_plan.parts = vec![part];
    unit_plan.handoff = Some(PlanHandoff {
        mode: PlanSyllableMode::Cv,
        vowel_anchor_sec: anchor,
        target_start_sec: project_start,
        target_end_sec: end,
        boundary_sec: None,
        previous_window_sec: None,
        previous_vowel: None,
        transition_candidate_id: None,
        fallback_reason: None,
    });
    finalize_parts(unit_index, &mut unit_plan.parts);
    apply_seams(&fade_settings.seams, &mut unit_plan.parts);
    apply_unit_normalization(
        PlanSources::Bank(library),
        unit,
        unit_index,
        unit_plan,
        conflicts,
    );
    let part_conflicts = check_part_constraints(
        unit,
        unit_index,
        phrase.marks.duration_sec,
        0,
        &unit_plan.parts[0],
        base_operation_index,
    );
    if !part_conflicts.is_empty() {
        conflicts.extend(part_conflicts);
        return;
    }
    notes.push(
        "transition candidate planned at original speed with boundary aligned to anchor_sec".into(),
    );
    local_operations.extend(build_part_operations(
        unit,
        unit_index,
        &phrase.wav_path,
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
        replace: Option<&'a PlanReplaceInput>,
        units: Vec<MaterialUnit<'a>>,
    }
    #[derive(Serialize)]
    struct MaterialUnit<'a> {
        fragments: &'a Option<Vec<crate::contract::VoiceFragment>>,
        expression: &'a Option<BTreeMap<String, Vec<CurveAnchor>>>,
        unit_id: &'a str,
        requested_candidate_id: &'a str,
        resolved_candidate_id: Option<&'a str>,
        content_sha256: Option<&'a str>,
        anchor_sec: f64,
        end_sec: f64,
        stable_vowel_region_sec: Option<[f64; 2]>,
        transition: Option<&'a str>,
        mode: Option<PlanSyllableMode>,
        previous_vowel: Option<&'a str>,
        transition_candidate_id: Option<&'a str>,
        fade_sec: Option<f64>,
        fade_in_sec: Option<f64>,
        fade_out_sec: Option<f64>,
        seams: Option<&'a SyllablePlanSeams>,
        pitch_contour: Option<&'a Vec<CurveAnchor>>,
        normalize: Option<&'a NormalizeSpec>,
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
                fragments: &unit.fragments,
                expression: &unit.expression,
                unit_id: &unit.unit_id,
                requested_candidate_id: &unit.candidate_id,
                resolved_candidate_id: resolved_id,
                content_sha256,
                anchor_sec: unit.anchor_sec,
                end_sec: unit.end_sec,
                stable_vowel_region_sec: unit.stable_vowel_region_sec,
                transition: unit.transition.as_deref(),
                mode: unit.mode,
                previous_vowel: unit.previous_vowel.as_deref(),
                transition_candidate_id: unit.transition_candidate_id.as_deref(),
                fade_sec: unit.fade_sec,
                fade_in_sec: unit.fade_in_sec,
                fade_out_sec: unit.fade_out_sec,
                seams: unit.seams.as_ref(),
                pitch_contour: unit.pitch_contour.as_ref(),
                normalize: unit.normalize.as_ref(),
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
        replace: input.replace.as_ref(),
        units,
    };
    let serialized = serde_json::to_vec(&material).unwrap_or_default();
    let mut bytes = Vec::with_capacity(serialized.len() + 32);
    bytes.extend_from_slice(b"hifi-voicebank-plan-v1\0");
    bytes.extend_from_slice(&serialized);
    format!("plan-vb1-{}", super::validate::sha256_bytes(&bytes))
}

fn validate_replace_input(input: &PlanSyllablesInput, conflicts: &mut Vec<PlanConflict>) -> bool {
    let Some(replace) = &input.replace else {
        return true;
    };
    let conflict_count_before = conflicts.len();
    if replace.unit_ids.is_empty() {
        conflicts.push(conflict(
            "REPLACE_UNIT_MISMATCH",
            VoicebankErrorCode::InvalidArgument,
            "replace.unit_ids must contain at least one unit_id",
            None,
            None,
            None,
            "replace.unit_ids",
            Some(json!({ "unit_ids": replace.unit_ids })),
        ));
    }
    let mut seen_replace_ids = HashSet::new();
    for unit_id in &replace.unit_ids {
        if !seen_replace_ids.insert(unit_id.as_str()) {
            conflicts.push(conflict(
                "REPLACE_UNIT_MISMATCH",
                VoicebankErrorCode::InvalidArgument,
                format!("replace.unit_ids contains duplicate unit_id '{unit_id}'"),
                None,
                None,
                None,
                "replace.unit_ids",
                Some(json!({ "duplicate_unit_id": unit_id })),
            ));
        }
    }
    let input_unit_ids: HashSet<&str> = input
        .units
        .iter()
        .map(|unit| unit.unit_id.as_str())
        .collect();
    for unit_id in &replace.unit_ids {
        if !input_unit_ids.contains(unit_id.as_str()) {
            conflicts.push(conflict(
                "REPLACE_UNIT_MISMATCH",
                VoicebankErrorCode::InvalidArgument,
                format!(
                    "replace.unit_ids references unit_id '{unit_id}' that is not present in units"
                ),
                None,
                None,
                None,
                "replace.unit_ids",
                Some(json!({ "unknown_unit_id": unit_id })),
            ));
        }
    }
    for unit in &input.units {
        if !seen_replace_ids.contains(unit.unit_id.as_str()) {
            conflicts.push(conflict(
                "REPLACE_UNIT_MISMATCH",
                VoicebankErrorCode::InvalidArgument,
                format!(
                    "replace.unit_ids must include every planned unit_id; missing '{}'",
                    unit.unit_id
                ),
                Some(unit),
                None,
                None,
                "replace.unit_ids",
                Some(json!({ "missing_unit_id": unit.unit_id })),
            ));
        }
    }
    conflicts.len() == conflict_count_before
}

/// Build a read-only arrangement plan. All unit anomalies are collected in
/// `conflicts` (and mirrored on each unit); `ok` is true only when there are none.
pub fn plan_syllables(library: &LoadedLibrary, input: &PlanSyllablesInput) -> PlanSyllablesOutput {
    plan_units(PlanSources::Bank(library), input)
}

/// Build an explicit plan without constructing a manifest or assigning review states.
/// Fragment source keys in this internal representation are absolute file paths.
/// The public contract accepts paths only through ArrangementFragment.
pub fn plan_arrangement(input: &PlanSyllablesInput) -> Result<PlanSyllablesOutput, VoicebankError> {
    let invalid = |msg: &str| VoicebankError::new(VoicebankErrorCode::InvalidArgument, msg);
    if input.units.is_empty() || input.units.len() > 128 {
        return Err(invalid("provide 1..128 arrangement units"));
    }
    let mut files = BTreeMap::new();
    let mut cost = 0;
    for (i, unit) in input.units.iter().enumerate() {
        let cuts = unit.fragments.as_deref().unwrap_or_default();
        if cuts.is_empty() || cuts.len() > 128 {
            return Err(invalid("each unit needs 1..128 fragments"));
        }
        cost += 2 * cuts.len()
            + usize::from(unit.target_pitch_midi.is_some() || unit.pitch_contour.is_some())
            + unit.expression.as_ref().map_or(0, BTreeMap::len);
        if cost > 256 {
            return Err(invalid("arrangement exceeds the 256 operation edit budget"));
        }
        for (j, cut) in cuts.iter().enumerate() {
            let [left, right] = cut.source_window_sec;
            let rate = cut.playback_rate.unwrap_or(1.);
            if !(MIN_PLAYBACK_RATE..=MAX_PLAYBACK_RATE).contains(&rate)
                || !left.is_finite()
                || !right.is_finite()
                || left < 0.0
                || right <= left
                || cut.start_sec.is_some_and(|v| !v.is_finite() || v < 0.)
                || cut
                    .gap_sec
                    .is_some_and(|v| !v.is_finite() || cut.start_sec.is_some())
            {
                return Err(invalid(&format!(
                    "invalid source window, rate or placement at units[{i}].fragments[{j}]"
                )));
            }

            if j == 0
                && cut.start_sec.is_none()
                && !unit.anchor_sec.is_finite()
                && (i == 0 || cut.gap_sec.is_none())
            {
                return Err(invalid("provide start_sec or unit anchor_sec for the first cut, or gap_sec after a previous unit"));
            }
            let id = cut
                .candidate_id
                .as_ref()
                .ok_or_else(|| invalid("missing fragment path"))?;
            if files.contains_key(id) {
                continue;
            }
            let path = std::path::Path::new(id);
            if !path.is_absolute() || !path.is_file() {
                return Err(invalid(
                    "path must be an existing absolute decodable audio file",
                ));
            }
            let info = super::validate::read_audio_info(path)
                .map_err(|e| invalid(&format!("cannot read audio {id}: {e}")))?;
            let hash = sha256_file(path).map_err(|e| {
                VoicebankError::new(
                    VoicebankErrorCode::IoError,
                    format!("cannot hash {id}: {e}"),
                )
            })?;
            files.insert(
                id.clone(),
                PartMedia {
                    phrase_id: String::new(),
                    object_id: String::new(),
                    candidate_id: id.clone(),
                    wav_rel_path: id.clone(),
                    content_sha256: hash,
                    reading: path
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                    start_sec: 0.,
                    end_sec: info.duration_sec,
                },
            );
        }
    }
    let output = plan_units(PlanSources::Files(&files), input);
    if output.operations.len() > 256 {
        return Err(invalid("arrangement exceeds the 256 operation edit budget"));
    }
    Ok(output)
}

/// Recheck every distinct source including secondary cuts, even when only previewing.
pub fn verify_arrangement_media(plan: &PlanSyllablesOutput) -> Result<(), VoicebankError> {
    for (path, expected) in &plan.media_hashes {
        let actual = sha256_file(std::path::Path::new(path)).ok();
        if actual.as_ref() != Some(expected) {
            return Err(media_mismatch_error(
                "WAV changed or no longer available",
                json!({"path":path,"expected":expected,"actual":actual}),
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum PlanSources<'a> {
    Bank(&'a LoadedLibrary),
    Files(&'a BTreeMap<String, PartMedia>),
}

impl<'a> PlanSources<'a> {
    fn path_and_duration(self, id: &str) -> Option<(&'a std::path::Path, f64)> {
        match self {
            Self::Bank(lib) => lib
                .find_phrase_by_candidate_id(id)
                .map(|(ph, _)| (ph.wav_path.as_path(), ph.marks.duration_sec)),
            Self::Files(files) => files
                .get(id)
                .map(|file| (std::path::Path::new(&file.wav_rel_path), file.end_sec)),
        }
    }
}

fn plan_units(sources: PlanSources, input: &PlanSyllablesInput) -> PlanSyllablesOutput {
    // Resolve omitted edges once; stored plans carry the same absolute geometry on replay.
    let mut resolved_input = input.clone();
    let mut previous = None;
    for unit in &mut resolved_input.units {
        if let Some(fragments) = &mut unit.fragments {
            let mut end = f64::NEG_INFINITY;
            let mut first = f64::INFINITY;
            for (i, f) in fragments.iter_mut().enumerate() {
                if i == 0 && f.start_sec.is_none() && f.gap_sec.is_some() {
                    if let Some(prev) = previous {
                        f.start_sec = Some(prev + f.gap_sec.take().unwrap_or(0.));
                    } else {
                        f.start_sec = Some(f64::NAN);
                    }
                }
                let start = f.start_sec.unwrap_or(if i == 0 {
                    unit.anchor_sec
                } else {
                    previous.unwrap_or(f64::NAN) + f.gap_sec.unwrap_or(0.)
                });
                let stop = start
                    + (f.source_window_sec[1] - f.source_window_sec[0])
                        / f.playback_rate.unwrap_or(1.);
                first = first.min(start);
                end = end.max(stop);
                previous = Some(stop);
            }
            if unit.anchor_sec.is_nan() {
                unit.anchor_sec = first;
            }
            if unit.end_sec.is_nan() {
                unit.end_sec = end;
            }
        }
        previous = Some(unit.end_sec);
    }
    let input = &resolved_input;
    let mut global_conflicts: Vec<PlanConflict> = Vec::new();
    if let PlanSources::Bank(library) = sources {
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
    let replace_removals_enabled = validate_replace_input(input, &mut global_conflicts);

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
        let remove_clip_ids: Vec<String> = if replace_removals_enabled {
            input
                .replace
                .as_ref()
                .map(|replace| {
                    replace
                        .old_clips
                        .iter()
                        .filter(|entry| entry.unit_id == unit.unit_id)
                        .flat_map(|entry| entry.clip_ids.iter().cloned())
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let removals: Vec<PlanOperation> = remove_clip_ids
            .iter()
            .map(|clip_id| PlanOperation::RemoveClip {
                unit_id: unit.unit_id.clone(),
                unit_index,
                clip_id: clip_id.clone(),
            })
            .collect();
        let operation_start = operations.len();
        let base_operation_index = operation_start + removals.len();
        if let PlanSources::Bank(library) = sources {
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
        }
        let mut unit_plan = plan_unit(
            sources,
            input,
            unit,
            unit_index,
            base_operation_index,
            &mut media_cache,
            &mut global_conflicts,
            &mut operations,
            &mut media_hashes,
        );
        if unit_plan.ok {
            let local_operations = operations.split_off(operation_start);
            unit_plan.replaced_clip_ids = remove_clip_ids;
            operations.extend(removals);
            operations.extend(local_operations);
        }
        units_out.push(unit_plan);
    }
    let plan_id = match sources {
        PlanSources::Bank(_) => plan_id_material(input, &resolved_meta),
        PlanSources::Files(files) => {
            media_hashes.extend(
                files
                    .iter()
                    .map(|(path, f)| (path.clone(), f.content_sha256.clone())),
            );
            let bytes = serde_json::to_vec(&(input, &media_hashes)).unwrap_or_default();
            format!("plan-wav-{}", super::validate::sha256_bytes(&bytes))
        }
    };
    let ok = global_conflicts.is_empty() && units_out.iter().all(|unit| unit.ok);
    PlanSyllablesOutput {
        plan_id,
        ok,
        library_id: input.library_id.clone(),
        library_revision: input.library_revision.clone(),
        root_track_id: input.root_track_id.clone(),
        expected_revision: input.expected_revision.clone(),
        expected_scope: input.expected_scope.clone(),
        replace: input.replace.clone(),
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
        || recomputed.replace != plan.replace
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
            fragments: unit.fragments.clone(),
            expression: unit.expression.clone(),
            unit_id: unit.unit_id.clone(),
            candidate_id: unit.candidate_id.clone(),
            lyric: unit.lyric.clone(),
            anchor_sec: unit.anchor_sec.unwrap_or(f64::NAN),
            end_sec: unit.end_sec.unwrap_or(f64::NAN),
            stable_vowel_region_sec: unit.stable_vowel_region_sec,
            transition: unit.transition.clone(),
            mode: unit.mode,
            previous_vowel: unit.previous_vowel.clone(),
            transition_candidate_id: unit.transition_candidate_id.clone(),
            fade_sec: unit.fade_sec,
            fade_in_sec: unit.fade_in_sec,
            fade_out_sec: unit.fade_out_sec,
            seams: unit.seams.clone(),
            pitch_contour: unit.pitch_contour.clone(),
            normalize: unit.normalize.clone(),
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
            replace: request.replace.as_ref().map(|replace| PlanReplaceInput {
                source_plan_id: replace.source_plan_id.clone(),
                unit_ids: replace.unit_ids.clone(),
                old_clips: Vec::new(),
            }),
            units: request.units.iter().map(PlanUnitInput::from).collect(),
        }
    }
}
