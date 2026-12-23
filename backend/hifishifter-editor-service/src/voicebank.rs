//! App-level voicebank MCP state and handlers.
//!
//! The schema/library implementation lives in `hifishifter_mcp::voicebank`
//! so both the App UI commands and MCP use one validation/indexing core.
//! This module only keeps session registries (opened libraries and plans)
//! and adapts them to the MCP request/response shapes.

use super::{
    draft::{self, Failure},
    editor::{self, stamp},
    path_safety, preview, scope,
};
use crate::host::EditorHost;
use hifishifter_kernel::state::TimelineState;
use hifishifter_mcp::voicebank::*;
use hifishifter_mcp::{
    ComparePreviewRequest, EditScope, McpErrorCode, Operation, PlanSyllablesRequest,
    VoicebankOpenRequest, VoicebankQueryKind, VoicebankQueryRequest, VoicebankReviewRequest,
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Arc},
};

/// A library opened in this App/MCP session. Files are re-read and re-hashed
/// for queries/reviews; the handle pins the revision reported by `open`.
#[derive(Debug, Clone)]
pub struct LibraryHandle {
    pub manifest_path: PathBuf,
    pub library_revision: String,
}

/// Both plan kinds bind a project snapshot. Only bank plans have a manifest.
#[derive(Debug, Clone)]
pub struct StoredPlan {
    pub manifest_path: Option<PathBuf>,
    pub scope: Option<EditScope>,
    pub output: PlanSyllablesOutput,
}

#[derive(Debug, Clone)]
pub struct AppliedUnit {
    /// Resolved input used by the latest applied plan for this unit.
    pub input: PlanUnitInput,
    /// Clips currently owned by the unit (oldest first).
    pub clip_ids: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct AppliedPlan {
    pub library_id: Option<String>,
    pub root_track_id: String,
    pub units: HashMap<String, AppliedUnit>,
}

#[derive(Default)]
pub struct VoicebankRegistry {
    pub libraries: HashMap<String, LibraryHandle>,
    pub plans: HashMap<String, StoredPlan>,
    /// Reference-pitch plans use their own typed operations and preview path.
    pub reference_pitch_plans: HashMap<String, crate::reference_pitch::StoredReferencePitchPlan>,
    /// Server-side bindings recorded only after a plan was successfully applied.
    /// `replace` reads these; clients never have to guess from query indexes.
    pub applied: HashMap<String, AppliedPlan>,
}

impl VoicebankRegistry {
    pub fn library(&self, library_id: &str) -> Result<&LibraryHandle, Failure> {
        self.libraries.get(library_id).ok_or_else(|| {
            Failure::new(
                "INVALID_ARGUMENT",
                format!("voicebank library_id '{library_id}' is not open; call hfs_voicebank_open first"),
            )
        })
    }
}

fn map_error_code(code: VoicebankErrorCode) -> &'static str {
    match code {
        VoicebankErrorCode::VoicebankSchemaInvalid => McpErrorCode::VoicebankSchemaInvalid.as_str(),
        VoicebankErrorCode::MediaHashMismatch => McpErrorCode::MediaHashMismatch.as_str(),
        VoicebankErrorCode::MarkReferenceInvalid => McpErrorCode::MarkReferenceInvalid.as_str(),
        VoicebankErrorCode::ReviewRequired => McpErrorCode::ReviewRequired.as_str(),
        VoicebankErrorCode::InsufficientPreroll => McpErrorCode::InsufficientPreroll.as_str(),
        VoicebankErrorCode::NoStableRegion => McpErrorCode::NoStableRegion.as_str(),
        VoicebankErrorCode::PlanStale => McpErrorCode::PlanStale.as_str(),
        VoicebankErrorCode::RevisionConflict => McpErrorCode::RevisionConflict.as_str(),
        VoicebankErrorCode::IdempotencyConflict => McpErrorCode::IdempotencyConflict.as_str(),
        VoicebankErrorCode::InvalidArgument => McpErrorCode::InvalidArgument.as_str(),
        VoicebankErrorCode::PhraseNotFound => McpErrorCode::PhraseNotFound.as_str(),
        VoicebankErrorCode::CandidateNotFound => McpErrorCode::CandidateNotFound.as_str(),
        VoicebankErrorCode::IoError => McpErrorCode::IoError.as_str(),
    }
}

pub fn failure(error: VoicebankError) -> Failure {
    let code = map_error_code(error.code);
    let mut details = serde_json::Map::new();
    if !error.issues.is_empty() {
        details.insert(
            "issues".into(),
            serde_json::to_value(&error.issues).unwrap_or(Value::Null),
        );
    }
    if let Some(object) = error.object {
        details.insert("object".into(), json!(object));
    }
    if let Some(more) = error.details {
        if let Value::Object(map) = more {
            details.extend(map);
        } else {
            details.insert("details".into(), more);
        }
    }
    let mut failure = Failure::new(code, error.message);
    if !details.is_empty() {
        failure = failure.with_details(Value::Object(details));
    }
    failure
}

fn registry_manifest_path(host: &dyn EditorHost, library_id: &str) -> Result<PathBuf, Failure> {
    let session = host.session();
    let registry = session
        .voicebank
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    Ok(registry.library(library_id)?.manifest_path.clone())
}

fn update_library_revision(host: &dyn EditorHost, library_id: &str, revision: &str) {
    let session = host.session();
    let mut registry = session
        .voicebank
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some(handle) = registry.libraries.get_mut(library_id) {
        handle.library_revision = revision.to_owned();
    }
}

fn audit_targets(unit: &PlanUnitInput) -> impl Iterator<Item = (&str, bool)> {
    std::iter::once(&unit.candidate_id)
        .chain(unit.transition_candidate_id.iter())
        .chain(
            unit.fragments
                .iter()
                .flatten()
                .filter_map(|f| f.candidate_id.as_ref()),
        )
        .map(move |id| (id.as_str(), unit.allow_unconfirmed_auto.unwrap_or(false)))
}

/// Only App/Producer path records are trusted listening evidence. MCP callers
/// always write `agent_self_report` records, which are recorded for traceability
/// but never unlock `allow_unconfirmed_auto`.
fn is_trusted_listening_audit(record: &ReviewAuditRecord) -> bool {
    record.origin.as_deref() == Some(AUDIT_ORIGIN_PRODUCER_UI)
        && record.actor == Some(ReviewActor::Producer)
}

/// Auto-draft trials are allowed only against the current library revision with
/// a matching trusted listening audit record covering the candidate window.
fn ensure_auto_draft_audits<'a>(
    library: &LoadedLibrary,
    manifest_path: &Path,
    units: impl IntoIterator<Item = (&'a str, bool)>,
) -> Result<(), Failure> {
    let audit = read_review_audit(manifest_path).unwrap_or_default();
    let mut missing = Vec::new();
    let mut affected_phrase_ids = Vec::new();
    for (candidate_id, allow_auto) in units {
        if !allow_auto {
            continue;
        }
        let Some(candidate) = library.candidate_by_id(candidate_id) else {
            continue;
        };
        if candidate.effective_review_state != ReviewState::AutoDraft {
            continue;
        }
        let covered = audit.iter().any(|record| {
            if record.phrase_id != candidate.phrase_id || !is_trusted_listening_audit(record) {
                return false;
            }
            let current =
                record.source_version.as_deref() == Some(library.library_revision.as_str());
            let covers = record.time_window_sec.is_some_and(|w| {
                w[0] <= candidate.start_sec + 1e-6 && w[1] >= candidate.end_sec - 1e-6
            });
            if record.object_id == candidate.object_id && candidate.kind != CandidateKind::Phrase {
                return current
                    && (covers || record.time_window_sec.is_none())
                    && !matches!(
                        record.result.as_deref(),
                        Some("failed" | "rejected" | "needs_review")
                    );
            }
            if record.object_id != candidate.phrase_id
                || !covers
                || record.result.as_deref() != Some("passed")
                || !matches!(
                    record.method.as_deref(),
                    Some("model_listening" | "listening")
                )
            {
                return false;
            }
            if record.source_version.is_some() {
                return current;
            }
            // Legacy phrase reviews bind the actual pair of media + marks, not just a phrase id.
            record.wav_sha256.as_ref() == Some(&candidate.content_sha256)
                && library.phrase(&candidate.phrase_id).is_some_and(|p| {
                    record.marks_sha256.as_ref().is_some_and(|digest| {
                        sha256_file(&p.marks_path).is_ok_and(|v| v == *digest)
                    })
                })
        });
        if !covered {
            if !affected_phrase_ids.contains(&candidate.phrase_id) {
                affected_phrase_ids.push(candidate.phrase_id.clone());
            }
            missing.push(json!({
                "phrase_id": candidate.phrase_id,
                "candidate_id": candidate.candidate_id,
                "object_id": candidate.object_id,
                "required_source_version": library.library_revision,
                "reason": "missing_or_stale_auto_draft_audit",
            }));
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    Err(Failure::new(
        McpErrorCode::ReviewRequired.as_str(),
        "auto_draft trial requires a current model/listening audit record for the affected phrase",
    )
    .with_details(json!({
        "affected_phrase_ids": affected_phrase_ids,
        "missing": missing,
    })))
}

fn load_fresh(
    host: &dyn EditorHost,
    library_id: &str,
) -> Result<(LibraryHandle, LoadedLibrary), Failure> {
    let manifest_path = registry_manifest_path(host, library_id)?;
    let library = load_library(&manifest_path).map_err(failure)?;
    let revision = library.library_revision.clone();
    update_library_revision(host, library_id, &revision);
    Ok((
        LibraryHandle {
            manifest_path,
            library_revision: revision,
        },
        library,
    ))
}

/// Open/validate a v1 manifest and register it in this MCP session.
pub fn execute_open(
    host: &dyn EditorHost,
    request: VoicebankOpenRequest,
) -> Result<Value, Failure> {
    let state = host;
    let control = host.control();
    let manifest_path =
        path_safety::ensure_allowed_read(state, control, &request.manifest_path, "manifest_path")?;
    if manifest_path.io().file_name().and_then(|name| name.to_str()) != Some("voicebank.json") {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "manifest_path must point to a voicebank.json file",
        ));
    }
    let library = load_library(manifest_path.io()).map_err(failure)?;
    let validate_only = request.validate_only.unwrap_or(false);
    if !validate_only {
        let session = host.session();
        let mut registry = session
            .voicebank
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        registry.libraries.insert(
            library.manifest.library_id.clone(),
            LibraryHandle {
                manifest_path: manifest_path.io().to_path_buf(),
                library_revision: library.library_revision.clone(),
            },
        );
    }
    let mut value = serde_json::to_value(library.summary()).map_err(|error| {
        Failure::new(
            McpErrorCode::SerializationFailed.as_str(),
            error.to_string(),
        )
    })?;
    if let Some(object) = value.as_object_mut() {
        object.insert("ok".into(), json!(true));
        object.insert(
            "manifest_path".into(),
            json!(manifest_path.display()),
        );
        object.insert("validate_only".into(), json!(validate_only));
        object.insert("issues".into(), json!([]));
    }
    Ok(value)
}

/// Query a previously opened library by phrase/reading/context/pitch/state.
pub fn execute_query(
    host: &dyn EditorHost,
    request: VoicebankQueryRequest,
) -> Result<Value, Failure> {
    let library_id = request.library_id.clone();
    let (_, library) = load_fresh(host, &library_id)?;
    let query = LibraryQuery::from(&request);
    let result = library.query(&query).map_err(failure)?;
    let has_complete_syllable = request.reading.as_deref().is_some_and(|reading| {
        result.candidates.iter().any(|candidate| {
            candidate.kind == CandidateKind::Syllable
                && candidate.reading.eq_ignore_ascii_case(reading.trim())
        })
    });
    let cross_sample_recommendations = if !has_complete_syllable
        && matches!(&request.kind, None | Some(VoicebankQueryKind::Syllable))
    {
        cross_sample_recommendations(&library, &request, &query)
    } else {
        Vec::new()
    };
    let mut value = serde_json::to_value(&result).map_err(|error| {
        Failure::new(
            McpErrorCode::SerializationFailed.as_str(),
            error.to_string(),
        )
    })?;
    if let Some(object) = value.as_object_mut() {
        object.insert("ok".into(), json!(true));
        object.insert("library_id".into(), json!(library_id));
        object.insert("library_revision".into(), json!(library.library_revision));
        if !cross_sample_recommendations.is_empty() {
            object.insert(
                "cross_sample_recommendations".into(),
                json!(cross_sample_recommendations),
            );
        }
        if let Some(phrase_id) = &request.phrase_id {
            if let Some(phrase) = library.phrase_view(phrase_id) {
                object.insert(
                    "phrase".into(),
                    serde_json::to_value(phrase).unwrap_or(Value::Null),
                );
            }
        }
    }
    Ok(value)
}

fn normalize_phone_label(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

fn split_reading_vowel(reading: &str) -> Option<(String, String)> {
    let normalized = reading.trim().to_ascii_lowercase();
    let vowel_index = normalized.find(['a', 'e', 'i', 'o', 'u'])?;
    let onset = normalized[..vowel_index].to_string();
    let vowel = normalized[vowel_index..].to_string();
    if onset.is_empty() || vowel.is_empty() {
        return None;
    }
    Some((onset, vowel))
}

fn cross_sample_recommendations(
    library: &LoadedLibrary,
    request: &VoicebankQueryRequest,
    base_query: &LibraryQuery,
) -> Vec<Value> {
    let Some(reading) = request.reading.as_deref() else {
        return Vec::new();
    };
    let Some((onset, vowel)) = split_reading_vowel(reading) else {
        return Vec::new();
    };
    let allow_auto = request.allow_unconfirmed_auto.unwrap_or(false);
    let mut onset_query = LibraryQuery::default();
    onset_query.kind = Some(QueryKind::Onset);
    onset_query.allow_unconfirmed_auto = allow_auto;
    onset_query.tags = base_query.tags.clone();
    onset_query.pitch_min_midi = base_query.pitch_min_midi;
    onset_query.pitch_max_midi = base_query.pitch_max_midi;
    onset_query.duration_min_sec = base_query.duration_min_sec;
    onset_query.duration_max_sec = base_query.duration_max_sec;
    onset_query.limit = Some(200);
    let Some(onset_result) = library.query(&onset_query).ok() else {
        return Vec::new();
    };
    let mut onset_choice: Option<(Candidate, [f64; 2])> = None;
    for candidate in onset_result.candidates {
        if candidate
            .vowels
            .iter()
            .any(|candidate_vowel| normalize_phone_label(candidate_vowel) == vowel)
        {
            continue;
        }
        let onset_phones: Vec<_> = candidate
            .phones
            .iter()
            .filter(|phone| {
                phone.role == PhoneRole::Onset && normalize_phone_label(&phone.label) == onset
            })
            .collect();
        if onset_phones.is_empty() {
            continue;
        }
        let start = onset_phones
            .iter()
            .map(|phone| phone.start_sec)
            .fold(f64::INFINITY, f64::min);
        let end = onset_phones
            .iter()
            .map(|phone| phone.end_sec)
            .fold(f64::NEG_INFINITY, f64::max);
        if start.is_finite() && end.is_finite() && end > start {
            onset_choice = Some((candidate, [start, end]));
            break;
        }
    }
    let Some((onset_candidate, onset_window)) = onset_choice else {
        return Vec::new();
    };
    let mut vowel_query = LibraryQuery::default();
    vowel_query.kind = Some(QueryKind::Vowel);
    vowel_query.vowel = Some(vowel.clone());
    vowel_query.allow_unconfirmed_auto = allow_auto;
    vowel_query.tags = base_query.tags.clone();
    vowel_query.pitch_min_midi = base_query.pitch_min_midi;
    vowel_query.pitch_max_midi = base_query.pitch_max_midi;
    vowel_query.duration_min_sec = base_query.duration_min_sec;
    vowel_query.duration_max_sec = base_query.duration_max_sec;
    vowel_query.limit = Some(200);
    let Some(vowel_result) = library.query(&vowel_query).ok() else {
        return Vec::new();
    };
    let mut vowel_choice: Option<(Candidate, [f64; 2], bool)> = None;
    for candidate in vowel_result.candidates {
        if candidate.candidate_id == onset_candidate.candidate_id {
            continue;
        }
        let stable = candidate.stable_vowel_regions_sec.first().copied();
        let window = stable
            .or_else(|| {
                let nucleus: Vec<_> = candidate
                    .phones
                    .iter()
                    .filter(|phone| phone.role == PhoneRole::Nucleus)
                    .collect();
                let start = nucleus
                    .iter()
                    .map(|phone| phone.start_sec)
                    .fold(f64::INFINITY, f64::min);
                let end = nucleus
                    .iter()
                    .map(|phone| phone.end_sec)
                    .fold(f64::NEG_INFINITY, f64::max);
                (start.is_finite() && end.is_finite() && end > start).then_some([start, end])
            })
            .or_else(|| {
                (candidate.end_sec > candidate.start_sec)
                    .then_some([candidate.start_sec, candidate.end_sec])
            });
        if let Some(window) = window {
            vowel_choice = Some((candidate, window, stable.is_some()));
            break;
        }
    }
    let Some((vowel_candidate, vowel_window, stable_vowel_region)) = vowel_choice else {
        return Vec::new();
    };
    vec![json!({
        "reading": reading,
        "missing_complete_cv": true,
        "onset": {
            "candidate_id": onset_candidate.candidate_id,
            "phrase_id": onset_candidate.phrase_id,
            "object_id": onset_candidate.object_id,
            "reading": onset_candidate.reading,
            "phone_label": onset,
            "source_window_sec": onset_window,
        },
        "vowel": {
            "candidate_id": vowel_candidate.candidate_id,
            "phrase_id": vowel_candidate.phrase_id,
            "object_id": vowel_candidate.object_id,
            "reading": vowel_candidate.reading,
            "vowel": vowel,
            "source_window_sec": vowel_window,
            "stable_vowel_region_sec": vowel_window,
            "from_stable_region": stable_vowel_region,
        },
        "warning": "没有完整 CV 候选：这是两个独立源窗的跨样建议。请复听字头释放与元音泄漏（例如 /e/ 残留），再决定是否使用。",
        "two_source_windows": true,
    })]
}

/// Read the review queue / one phrase, or atomically publish a mark patch.
/// MCP always uses the Agent actor and may never write `confirmed` or `manual`.
pub fn execute_review(
    host: &dyn EditorHost,
    request: VoicebankReviewRequest,
) -> Result<Value, Failure> {
    let library_id = request.library_id.clone();
    let manifest_path = registry_manifest_path(host, &library_id)?;
    if request.patch.is_some() {
        let publish =
            ReviewPublishRequest::from_contract(&request, ReviewActor::Agent).map_err(failure)?;
        let outcome = publish_review_update(&manifest_path, &publish).map_err(failure)?;
        update_library_revision(host, &library_id, &outcome.library_revision);
        let mut value = serde_json::to_value(&outcome).map_err(|error| {
            Failure::new(
                McpErrorCode::SerializationFailed.as_str(),
                error.to_string(),
            )
        })?;
        if let Some(object) = value.as_object_mut() {
            object.insert("ok".into(), json!(true));
            object.insert("library_id".into(), json!(library_id));
        }
        return Ok(value);
    }

    let library = load_library(&manifest_path).map_err(failure)?;
    update_library_revision(host, &library_id, &library.library_revision);
    if let Some(phrase_id) = &request.phrase_id {
        let phrase = library.phrase(phrase_id).cloned().ok_or_else(|| {
            failure(VoicebankError::new(
                VoicebankErrorCode::PhraseNotFound,
                format!("phrase '{phrase_id}' not found"),
            ))
        })?;
        let audit: Vec<_> = read_review_audit(&manifest_path)
            .map_err(failure)?
            .into_iter()
            .filter(|record| record.phrase_id == *phrase_id)
            .collect();
        let sources: Vec<_> = read_review_sources(&manifest_path)
            .unwrap_or_default()
            .into_iter()
            .filter(|record| {
                record.get("phrase_id").and_then(Value::as_str) == Some(phrase_id.as_str())
            })
            .collect();
        return Ok(json!({
            "ok": true,
            "library_id": library_id,
            "library_revision": library.library_revision,
            "phrase": phrase.view(),
            "marks": phrase.marks,
            "audit": audit,
            "sources": sources,
        }));
    }
    let query = ReviewQueueQuery {
        pending_only: request.pending_only.unwrap_or(true),
        limit: request.limit,
        offset: request.offset.unwrap_or(0),
    };
    let page = library.review_queue(&query);
    Ok(json!({
        "ok": true,
        "library_id": library_id,
        "library_revision": library.library_revision,
        "queue": page,
    }))
}

/// Build a read-only plan, validate project CAS + scope, and retain the
/// resulting plan for `apply_syllable_plan` / `compare_preview`.
fn contract_unit_to_plan_input(unit: &hifishifter_mcp::SyllablePlanUnit) -> PlanUnitInput {
    unit.into()
}

pub fn execute_plan(
    host: &dyn EditorHost,
    request: PlanSyllablesRequest,
) -> Result<Value, Failure> {
    execute_plan_inner(host, request, PlanKind::Bank)
}

#[derive(Clone, Copy, PartialEq)]
enum PlanKind {
    Bank,
    Arrangement,
}

pub fn execute_arrangement(
    host: &dyn EditorHost,
    request: hifishifter_mcp::PlanArrangementRequest,
) -> Result<Value, Failure> {
    use hifishifter_mcp::{SyllablePlanUnit, VoiceFragment};
    // Only this adapter maps file paths to explicit cut keys. Bank requests
    // always resolve their keys through the opened library and its audit rules.
    let units = request
        .units
        .into_iter()
        .map(|unit| SyllablePlanUnit {
            unit_id: unit.unit_id,
            fragments: Some(
                unit.fragments
                    .into_iter()
                    .map(|cut| VoiceFragment {
                        candidate_id: Some(cut.path),
                        source_window_sec: cut.source_window_sec,
                        start_sec: cut.start_sec,
                        gap_sec: cut.gap_sec,
                        playback_rate: cut.playback_rate,
                        name: cut.name,
                        gain: cut.gain,
                        fade_in_sec: cut.fade_in_sec,
                        fade_out_sec: cut.fade_out_sec,
                        fade_in_shape: cut.fade_in_shape,
                        fade_out_shape: cut.fade_out_shape,
                    })
                    .collect(),
            ),
            anchor_sec: unit.anchor_sec,
            end_sec: unit.end_sec,
            normalize: unit.normalize,
            gain: unit.gain,
            expression: unit.expression,
            pitch_contour: unit.pitch_contour,
            target_pitch_midi: unit.target_pitch_midi,
            ..Default::default()
        })
        .collect();
    execute_plan_inner(
        host,
        PlanSyllablesRequest {
            root_track_id: request.root_track_id,
            expected_revision: request.expected_revision,
            expected_scope: request.expected_scope,
            replace: request.replace,
            append_from_plan_id: request.append_from_plan_id,
            units,
            library_id: String::new(),
            library_revision: String::new(),
            allow_unconfirmed_auto: None,
        },
        PlanKind::Arrangement,
    )
}

fn execute_plan_inner(
    host: &dyn EditorHost,
    request: PlanSyllablesRequest,
    kind: PlanKind,
) -> Result<Value, Failure> {
    if request.units.is_empty() {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "at least one unit is required",
        ));
    }
    let state = host;
    let control = host.control();
    let session = host.session();
    let instance = &control.instance_id;
    if request.expected_revision.is_none() && request.expected_scope.is_none() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "provide either expected_revision or expected_scope",
        ));
    }
    let snapshot = {
        let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(expected) = &request.expected_revision {
            if stamp(state, &tl, instance) != *expected {
                return Err(Failure::new(
                    McpErrorCode::RevisionConflict.as_str(),
                    "The project changed. Read current context and retry with a new idempotency key.",
                ));
            }
        }
        if let Some(scope_req) = &request.expected_scope {
            let live = scope::compute_scope_revisions(state, &tl, instance);
            scope::check_scope_matches(&live, scope_req)?;
        }
        tl.clone()
    };
    let is_root = snapshot
        .tracks
        .iter()
        .any(|track| track.id == request.root_track_id && track.parent_id.is_none());
    if !is_root {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            format!(
                "root_track_id '{}' is not an existing root track",
                request.root_track_id
            ),
        ));
    }
    let library_id = (kind == PlanKind::Bank).then_some(request.library_id.clone());
    let bank = library_id
        .as_deref()
        .map(|id| load_fresh(host, id))
        .transpose()?;
    let manifest_path = bank
        .as_ref()
        .map(|(handle, _)| handle.manifest_path.clone());
    let allow_auto = request.allow_unconfirmed_auto.unwrap_or(false);
    let mut input = PlanSyllablesInput {
        library_id: request.library_id.clone(),
        library_revision: request.library_revision.clone(),
        root_track_id: request.root_track_id.clone(),
        expected_revision: request.expected_revision.clone(),
        expected_scope: request
            .expected_scope
            .as_ref()
            .and_then(|scope| serde_json::to_value(scope).ok()),
        units: Vec::new(),
        replace: None,
    };
    if let Some(prefix_id) = &request.append_from_plan_id {
        let registry = session.voicebank.lock().unwrap_or_else(|e| e.into_inner());
        let prefix = registry
            .plans
            .get(prefix_id)
            .ok_or_else(|| Failure::new("PLAN_STALE", "prefix plan unavailable"))?;
        if registry.applied.contains_key(prefix_id)
            || prefix.output.replace.is_some()
            || request.replace.is_some()
            || prefix.manifest_path != manifest_path
            || prefix.output.library_revision != input.library_revision
            || prefix.output.root_track_id != input.root_track_id
            || prefix.output.expected_revision != input.expected_revision
            || prefix.output.expected_scope != input.expected_scope
        {
            return Err(Failure::new("PLAN_STALE","append requires an unapplied prefix on the same library, root and project revision"));
        }
        let prefix = prefix.output.clone();
        drop(registry);
        if kind == PlanKind::Arrangement {
            verify_arrangement_media(&prefix).map_err(failure)?;
        }
        input.units = prefix.input_units;
    }
    if let Some(replace_req) = &request.replace {
        if replace_req.unit_ids.is_empty() {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "replace.unit_ids must be non-empty",
            ));
        }
        let applied = {
            let registry = session
                .voicebank
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            registry.applied.get(&replace_req.source_plan_id).cloned()
        }
        .ok_or_else(|| {
            Failure::new(
                McpErrorCode::PlanStale.as_str(),
                format!(
                    "replace source plan '{}' has not been applied in this MCP session",
                    replace_req.source_plan_id
                ),
            )
            .with_details(json!({
                "source_plan_id": replace_req.source_plan_id,
                "reason": "source_plan_not_applied",
                "hint": "apply the plan first with hfs_edit or plan fresh units without replace",
            }))
        })?;
        if applied.library_id != library_id || applied.root_track_id != request.root_track_id {
            return Err(Failure::new(
                McpErrorCode::PlanStale.as_str(),
                "replace source plan belongs to a different library or root track",
            )
            .with_details(json!({
                "source_plan_id": replace_req.source_plan_id,
                "source_library_id": applied.library_id,
                "source_root_track_id": applied.root_track_id,
                "requested_library_id": request.library_id,
                "requested_root_track_id": request.root_track_id,
            })));
        }
        let requested_ids: std::collections::HashSet<&str> =
            replace_req.unit_ids.iter().map(String::as_str).collect();
        let mut seen_requested = std::collections::HashSet::new();
        if requested_ids.len() != replace_req.unit_ids.len()
            || request.units.len() != replace_req.unit_ids.len()
            || request.units.iter().any(|unit| {
                !requested_ids.contains(unit.unit_id.as_str())
                    || !seen_requested.insert(unit.unit_id.as_str())
            })
        {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "replace.unit_ids must list each replaced unit exactly once, and units must contain exactly those unit_ids",
            )
            .with_details(json!({
                "replace_unit_ids": replace_req.unit_ids,
                "units_unit_ids": request.units.iter().map(|unit| unit.unit_id.clone()).collect::<Vec<_>>(),
            })));
        }
        let mut old_clips = Vec::new();
        for unit in &request.units {
            let applied_unit = applied.units.get(&unit.unit_id).ok_or_else(|| {
                Failure::new(
                    McpErrorCode::PlanStale.as_str(),
                    format!(
                        "unit '{}' has no applied binding in source plan '{}'",
                        unit.unit_id, replace_req.source_plan_id
                    ),
                )
                .with_details(json!({
                    "source_plan_id": replace_req.source_plan_id,
                    "unit_id": unit.unit_id,
                    "applied_unit_ids": applied.units.keys().cloned().collect::<Vec<_>>(),
                }))
            })?;
            let missing_clips: Vec<String> = applied_unit
                .clip_ids
                .iter()
                .filter(|clip_id| {
                    !snapshot
                        .clips
                        .iter()
                        .any(|clip| &clip.id == *clip_id && clip.track_id == request.root_track_id)
                })
                .cloned()
                .collect();
            if !missing_clips.is_empty() {
                return Err(Failure::new(
                    McpErrorCode::PlanStale.as_str(),
                    format!(
                        "applied clips for unit '{}' are no longer in the timeline; plan fresh units instead of replacing stale bindings",
                        unit.unit_id
                    ),
                )
                .with_details(json!({
                    "source_plan_id": replace_req.source_plan_id,
                    "unit_id": unit.unit_id,
                    "missing_clip_ids": missing_clips,
                    "reason": "applied_binding_stale",
                })));
            }
            let mut resolved = applied_unit.input.clone();
            if let Some(anchor) = unit.anchor_sec {
                if (anchor - resolved.anchor_sec).abs() > 1e-4 {
                    return Err(Failure::new(
                        McpErrorCode::InvalidArgument.as_str(),
                        format!(
                            "anchor_sec is locked during replace for unit '{}'; omit it or pass the applied value {}",
                            unit.unit_id, resolved.anchor_sec
                        ),
                    )
                    .with_details(json!({
                        "field": "anchor_sec", "unit_id": unit.unit_id,
                        "applied": resolved.anchor_sec, "requested": anchor,
                        "reason": "anchor_locked_on_replace",
                    })));
                }
            }
            if let Some(end) = unit.end_sec {
                if (end - resolved.end_sec).abs() > 1e-4 {
                    return Err(Failure::new(
                        McpErrorCode::InvalidArgument.as_str(),
                        format!(
                            "end_sec is locked during replace for unit '{}'; omit it or pass the applied value {}",
                            unit.unit_id, resolved.end_sec
                        ),
                    )
                    .with_details(json!({
                        "field": "end_sec", "unit_id": unit.unit_id,
                        "applied": resolved.end_sec, "requested": end,
                        "reason": "end_locked_on_replace",
                    })));
                }
            }
            if resolved.candidate_id != unit.candidate_id {
                resolved.stable_vowel_region_sec = None;
            }
            resolved.candidate_id = unit.candidate_id.clone();
            resolved.fragments = unit.fragments.clone();
            if unit.expression.is_some() {
                resolved.expression = unit.expression.clone();
            }
            if unit.pitch_contour.is_some() {
                resolved.target_pitch_midi = None;
            }
            if unit.target_pitch_midi.is_some() {
                resolved.pitch_contour = None;
            }
            resolved.stable_vowel_region_sec = unit
                .stable_vowel_region_sec
                .or(resolved.stable_vowel_region_sec);
            if let Some(value) = &unit.transition {
                resolved.transition = Some(value.clone());
            }
            if let Some(mode) = unit.mode {
                resolved.mode = Some(mode);
                if mode == hifishifter_mcp::PlanSyllableMode::Cv {
                    resolved.previous_vowel = None;
                    resolved.transition_candidate_id = None;
                    resolved.transition = None;
                }
            }
            if let Some(value) = &unit.previous_vowel {
                resolved.previous_vowel = Some(value.clone());
            }
            if let Some(value) = &unit.transition_candidate_id {
                resolved.transition_candidate_id = Some(value.clone());
            }
            if let Some(value) = unit.fade_sec {
                resolved.fade_sec = Some(value);
            }
            if let Some(value) = unit.fade_in_sec {
                resolved.fade_in_sec = Some(value);
            }
            if let Some(value) = unit.fade_out_sec {
                resolved.fade_out_sec = Some(value);
            }
            if let Some(value) = &unit.seams {
                resolved.seams = Some(value.clone());
            }
            if let Some(value) = &unit.pitch_contour {
                resolved.pitch_contour = Some(value.clone());
            }
            if let Some(value) = &unit.normalize {
                resolved.normalize = Some(value.clone());
            }
            if let Some(value) = unit.gain {
                resolved.gain = Some(value);
            }
            if let Some(value) = unit.target_pitch_midi {
                resolved.target_pitch_midi = Some(value);
            }
            old_clips.push(PlanReplaceClips {
                unit_id: unit.unit_id.clone(),
                clip_ids: applied_unit.clip_ids.clone(),
            });
            input.units.push(resolved);
        }
        input.replace = Some(PlanReplaceInput {
            source_plan_id: replace_req.source_plan_id.clone(),
            unit_ids: replace_req.unit_ids.clone(),
            old_clips,
        });
    } else {
        input
            .units
            .extend(request.units.iter().map(contract_unit_to_plan_input));
    }
    for unit in &mut input.units {
        unit.allow_unconfirmed_auto = Some(allow_auto);
    }
    let output = if let Some((handle, library)) = bank {
        ensure_auto_draft_audits(
            &library,
            &handle.manifest_path,
            input.units.iter().flat_map(audit_targets),
        )?;
        plan_syllables(&library, &input)
    } else {
        plan_arrangement(&input).map_err(failure)?
    };
    if !output.ok {
        let error = output.to_error().unwrap_or_else(|| {
            VoicebankError::new(
                VoicebankErrorCode::InvalidArgument,
                "voicebank plan contains conflicts",
            )
        });
        let mut failure = failure(error);
        let mut details = failure
            .details
            .take()
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        details.insert(
            "plan".into(),
            if kind == PlanKind::Arrangement {
                arrangement_response(&output)
            } else {
                serde_json::to_value(&output).unwrap_or(Value::Null)
            },
        );
        return Err(failure.with_details(Value::Object(details)));
    }
    if kind == PlanKind::Arrangement {
        // Validate kernel bounds, parameter gates and expanded operations on a disposable draft.
        draft::apply(
            snapshot.clone(),
            &output.edit_operations(),
            state.ui_settings().lock_param_lines,
            state,
        )?;
    }
    if let Some(scope_req) = &request.expected_scope {
        let operations = output.edit_operations();
        scope::validate_operations_fit_scope(&snapshot, scope_req, &operations)?;
    }
    {
        let mut registry = session
            .voicebank
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        registry.plans.insert(
            output.plan_id.clone(),
            StoredPlan {
                manifest_path,
                scope: request.expected_scope.clone(),
                output: output.clone(),
            },
        );
    }
    if kind == PlanKind::Arrangement {
        return Ok(arrangement_response(&output));
    }
    let mut value = serde_json::to_value(&output).map_err(|error| {
        Failure::new(
            McpErrorCode::SerializationFailed.as_str(),
            error.to_string(),
        )
    })?;
    if let Some(object) = value.as_object_mut() {
        // The plan itself is valid; `plan_ok` mirrors the core's `ok` flag.
        object.insert("ok".into(), json!(true));
        object.insert("plan_ok".into(), json!(output.ok));
    }
    Ok(value)
}

/// Keep library-only fields (candidate and review state in particular) off the file API.
fn arrangement_response(plan: &PlanSyllablesOutput) -> Value {
    let units = plan.units.iter().map(|unit| {
        let parts = unit.parts.iter().map(|part| {
            json!({
                "part_index": part.part_index, "client_id": part.client_id, "name": part.name,
                "path": part.media_rel_path, "content_sha256": part.content_sha256,
                "source_window_sec": part.source_window_sec, "project_window_sec": part.project_window_sec,
                "playback_rate": part.playback_rate, "gain": part.gain,
                "fade_in_sec": part.fade_in_sec, "fade_out_sec": part.fade_out_sec,
                "fade_in_shape": part.fade_in_shape, "fade_out_shape": part.fade_out_shape
            })
        }).collect::<Vec<_>>();
        json!({
            "unit_id": unit.unit_id, "anchor_sec": unit.anchor_sec, "end_sec": unit.end_sec,
            "parts": parts, "normalization": unit.normalization, "overlaps": unit.overlaps,
            "replaced_clip_ids": unit.replaced_clip_ids
        })
    }).collect::<Vec<_>>();
    let media: Vec<Value> = plan
        .media_hashes
        .keys()
        .map(|path| {
            let file = Path::new(path);
            let format = file
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.to_ascii_lowercase())
                .unwrap_or_default();
            match hifishifter_kernel::audio_utils::try_read_audio_header_only(file) {
                Some(info) => json!({
                    "path": path,
                    "format": format,
                    "sample_rate": info.sample_rate,
                    "channels": info.channels,
                    "duration_sec": info.duration_sec,
                }),
                None => json!({ "path": path, "format": format }),
            }
        })
        .collect();
    json!({
        "ok": plan.ok, "plan_ok": plan.ok, "plan_id": plan.plan_id, "root_track_id": plan.root_track_id,
        "expected_revision": plan.expected_revision, "expected_scope": plan.expected_scope,
        "units": units, "operations": plan.edit_operations(), "conflicts": plan.conflicts,
        "media": media
    })
}

fn verify_plan_scope(
    host: &dyn EditorHost,
    snapshot: &TimelineState,
    plan: &StoredPlan,
) -> Result<Option<Value>, Failure> {
    let Some(scope_req) = &plan.scope else {
        return Ok(None);
    };
    let control = host.control();
    let live = scope::compute_scope_revisions(host, snapshot, &control.instance_id);
    scope::check_scope_matches(&live, scope_req)?;
    Ok(Some(serde_json::to_value(scope_req).unwrap_or(Value::Null)))
}

fn verify_stored_plan(
    host: &dyn EditorHost,
    snapshot: &TimelineState,
    plan: &StoredPlan,
) -> Result<(), Failure> {
    let scope_value = verify_plan_scope(host, snapshot, plan)?;
    let revision = stamp(host, snapshot, &host.control().instance_id);
    if let Some(path) = &plan.manifest_path {
        let library = load_library(path).map_err(failure)?;
        ensure_auto_draft_audits(
            &library,
            path,
            plan.output.input_units.iter().flat_map(audit_targets),
        )?;
        revalidate_plan_for_apply(
            &library,
            &plan.output,
            Some(&revision),
            scope_value.as_ref(),
        )
        .map_err(failure)
    } else {
        if plan
            .output
            .expected_revision
            .as_ref()
            .is_some_and(|r| r != &revision)
        {
            return Err(Failure::new(
                "PLAN_STALE",
                "project changed since arrangement planning",
            ));
        }
        verify_arrangement_media(&plan.output).map_err(failure)
    }
}

/// Apply a stored plan to a cloned timeline for compare-preview/apply paths.
pub fn timeline_for_plan(
    host: &dyn EditorHost,
    snapshot: &TimelineState,
    plan_id: &str,
) -> Result<(TimelineState, StoredPlan, Vec<Operation>), Failure> {
    let plan = {
        let session = host.session();
        let registry = session
            .voicebank
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        registry.plans.get(plan_id).cloned()
    }
    .ok_or_else(|| {
        Failure::new(
            McpErrorCode::PlanStale.as_str(),
            format!("plan '{plan_id}' was not found in this session"),
        )
    })?;
    verify_stored_plan(host, snapshot, &plan)?;
    let operations = plan.output.edit_operations();
    let applied = draft::apply(
        snapshot.clone(),
        &operations,
        host.ui_settings().lock_param_lines,
        host,
    )?
    .0;
    Ok((applied, plan, operations))
}

/// Resolve a plan group for `hfs_compare_preview` against a frozen snapshot.
pub fn execute_compare_preview(
    host: &dyn EditorHost,
    request: ComparePreviewRequest,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    let state = host;
    let control = host.control();
    let (snapshot, revision) = editor::snapshot_and_stamp(state, &control.instance_id);
    let session = host.session();
    preview::execute_compare_preview_with_plan(
        state,
        &session,
        control,
        &snapshot,
        &revision,
        request,
        cancel,
        |plan_id| {
            if let Some(timeline) = crate::reference_pitch::timeline_for_plan_if_present(
                host, &snapshot, &revision, plan_id,
            )? {
                return Ok(timeline);
            }
            timeline_for_plan(host, &snapshot, plan_id).map(|(timeline, _, _)| timeline)
        },
    )
}

/// Per-part binding returned by either plan operation.
#[derive(Debug, Clone)]
pub struct PlanApplyPart {
    pub role: PlanPartRole,
    pub part_index: usize,
    pub client_id: String,
    pub source_window_sec: [f64; 2],
    pub project_window_sec: [f64; 2],
    pub playback_rate: f64,
    pub gain: f64,
    pub fade_in_sec: f64,
    pub fade_out_sec: f64,
    pub fade_in_shape: f64,
    pub fade_out_shape: f64,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct PlanApplyBinding {
    pub plan_id: String,
    pub library_id: Option<String>,
    pub root_track_id: String,
    pub replace_source_plan_id: Option<String>,
    pub unit_id: String,
    pub input: PlanUnitInput,
    pub candidate_id: String,
    pub anchor_sec: f64,
    pub end_sec: f64,
    pub parts: Vec<PlanApplyPart>,
    pub overlaps: Vec<PlanOverlap>,
}

/// Revalidate and expand plans before scope checking and draft execution.
pub fn expand_edit_operations(
    host: &dyn EditorHost,
    snapshot: &TimelineState,
    operations: &[Operation],
) -> Result<(Vec<Operation>, Vec<PlanApplyBinding>), Failure> {
    let mut out = Vec::with_capacity(operations.len());
    let mut bindings = Vec::new();
    let session = host.session();
    for operation in operations {
        match operation {
            Operation::ApplySyllablePlan { plan_id, .. }
            | Operation::ApplyArrangementPlan { plan_id } => {
                let plan = {
                    let registry = session
                        .voicebank
                        .lock()
                        .unwrap_or_else(|error| error.into_inner());
                    registry.plans.get(plan_id).cloned()
                }
                .ok_or_else(|| {
                    Failure::new(
                        McpErrorCode::PlanStale.as_str(),
                        format!("plan '{plan_id}' was not found in this session"),
                    )
                })?;
                match (operation, &plan.manifest_path) {
                    (
                        Operation::ApplySyllablePlan {
                            library_revision, ..
                        },
                        Some(_),
                    ) if library_revision == &plan.output.library_revision => {}
                    (Operation::ApplyArrangementPlan { .. }, None) => {}
                    _ => {
                        return Err(Failure::new(
                            "PLAN_STALE",
                            "plan kind or library revision does not match",
                        ))
                    }
                }
                verify_stored_plan(host, snapshot, &plan)?;
                let plan_operations = plan.output.edit_operations();
                let replace_source_plan_id = plan
                    .output
                    .replace
                    .as_ref()
                    .map(|replace| replace.source_plan_id.clone());
                for (unit_index, unit) in plan.output.units.iter().enumerate() {
                    let input = plan
                        .output
                        .input_units
                        .get(unit_index)
                        .cloned()
                        .unwrap_or_else(|| PlanUnitInput {
                            fragments: None,
                            expression: None,
                            unit_id: unit.unit_id.clone(),
                            candidate_id: unit.requested_candidate_id.clone(),
                            lyric: unit.lyric.clone(),
                            anchor_sec: unit.anchor_sec,
                            end_sec: unit.end_sec,
                            stable_vowel_region_sec: None,
                            transition: None,
                            mode: Some(unit.mode),
                            previous_vowel: unit.previous_vowel.clone(),
                            transition_candidate_id: unit.transition_candidate_id.clone(),
                            fade_sec: None,
                            fade_in_sec: None,
                            fade_out_sec: None,
                            seams: None,
                            pitch_contour: None,
                            normalize: None,
                            gain: None,
                            target_pitch_midi: unit.target_pitch_midi,
                            allow_unconfirmed_auto: None,
                        });
                    bindings.push(PlanApplyBinding {
                        plan_id: plan.output.plan_id.clone(),
                        library_id: plan
                            .manifest_path
                            .as_ref()
                            .map(|_| plan.output.library_id.clone()),
                        root_track_id: plan.output.root_track_id.clone(),
                        replace_source_plan_id: replace_source_plan_id.clone(),
                        unit_id: unit.unit_id.clone(),
                        input,
                        candidate_id: unit.candidate_id.clone(),
                        anchor_sec: unit.anchor_sec,
                        end_sec: unit.end_sec,
                        parts: unit
                            .parts
                            .iter()
                            .map(|part| PlanApplyPart {
                                role: part.role,
                                part_index: part.part_index,
                                client_id: part.client_id.clone(),
                                source_window_sec: part.source_window_sec,
                                project_window_sec: part.project_window_sec,
                                playback_rate: part.playback_rate,
                                gain: part.gain,
                                fade_in_sec: part.fade_in_sec,
                                fade_out_sec: part.fade_out_sec,
                                fade_in_shape: part.fade_in_shape,
                                fade_out_shape: part.fade_out_shape,
                                name: part.name.clone(),
                            })
                            .collect(),
                        overlaps: unit.overlaps.clone(),
                    });
                }
                out.extend(plan_operations);
            }
            other => out.push(other.clone()),
        }
    }
    Ok((out, bindings))
}

/// Build the `unit_id -> clip/take IDs` response section after draft apply.
pub fn apply_bindings(
    timeline: &TimelineState,
    created_ids: &Value,
    bindings: &[PlanApplyBinding],
) -> Vec<Value> {
    bindings
        .iter()
        .map(|binding| {
            let mut clip_ids: Vec<String> = Vec::new();
            let mut parts_out: Vec<Value> = Vec::new();
            for part in &binding.parts {
                let clip_id = created_ids
                    .get(&part.client_id)
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let clip = clip_id.as_ref().and_then(|clip_id| {
                    timeline.clips.iter().find(|clip| clip.id == *clip_id)
                });
                if let Some(clip_id) = &clip_id {
                    clip_ids.push(clip_id.clone());
                }
                let source_window = clip
                    .map(|clip| {
                        let (start, end) = hifishifter_kernel::state::clip_playback_window_sec(clip);
                        [start, end]
                    })
                    .unwrap_or(part.source_window_sec);
                let project_window = clip
                    .map(|clip| [clip.start_sec, clip.start_sec + clip.length_sec])
                    .unwrap_or(part.project_window_sec);
                parts_out.push(json!({
                    "role": part.role.as_str(),
                    "part_index": part.part_index,
                    "client_id": part.client_id,
                    "clip_id": clip_id,
                    "take_id": clip.and_then(|clip| clip.active_take_id.clone()),
                    "source_start_sec": source_window[0],
                    "source_end_sec": source_window[1],
                    "source_window_sec": source_window,
                    "project_start_sec": project_window[0],
                    "project_end_sec": project_window[1],
                    "project_window_sec": project_window,
                    "length_sec": clip.map(|clip| clip.length_sec).unwrap_or(project_window[1] - project_window[0]),
                    "playback_rate": clip.map(|clip| f64::from(clip.playback_rate)).unwrap_or(part.playback_rate),
                    "gain": clip.map(|clip| f64::from(clip.gain)).unwrap_or(part.gain),
                    "fade_in_sec": clip.map(|clip| clip.fade_in_sec).unwrap_or(part.fade_in_sec),
                    "fade_out_sec": clip.map(|clip| clip.fade_out_sec).unwrap_or(part.fade_out_sec),
                    "fade_in_shape": clip.map(|clip| clip.fade_in_shape).unwrap_or(part.fade_in_shape),
                    "fade_out_shape": clip.map(|clip| clip.fade_out_shape).unwrap_or(part.fade_out_shape),
                    "name": part.name,
                }));
            }
            let take_ids: Vec<String> = parts_out
                .iter()
                .filter_map(|part| part["take_id"].as_str().map(str::to_owned))
                .collect();
            let overlaps = serde_json::to_value(&binding.overlaps).unwrap_or(Value::Null);
            json!({
                "plan_id": binding.plan_id,
                "unit_id": binding.unit_id,
                "candidate_id": binding.candidate_id,
                "anchor_sec": binding.anchor_sec,
                "end_sec": binding.end_sec,
                "clip_ids": clip_ids,
                "take_ids": take_ids,
                "parts": parts_out,
                "overlaps": overlaps.clone(),
                "seams": overlaps,
            })
        })
        .collect()
}

/// Persist applied unit → part → clip/take bindings after a successful commit.
pub fn record_applied(
    host: &dyn EditorHost,
    bindings: &[PlanApplyBinding],
    units: &[Value],
) {
    if bindings.is_empty() {
        return;
    }
    let session = host.session();
    let mut registry = session
        .voicebank
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for (binding, value) in bindings.iter().zip(units) {
        let clip_ids: Vec<String> = value["clip_ids"]
            .as_array()
            .map(|ids| {
                ids.iter()
                    .filter_map(|id| id.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let applied_unit = AppliedUnit {
            input: binding.input.clone(),
            clip_ids,
        };
        let mut targets = vec![binding.plan_id.clone()];
        if let Some(source) = &binding.replace_source_plan_id {
            targets.push(source.clone());
        }
        for plan_id in targets {
            let plan = registry.applied.entry(plan_id).or_default();
            plan.library_id = binding.library_id.clone();
            plan.root_track_id = binding.root_track_id.clone();
            plan.units
                .insert(binding.unit_id.clone(), applied_unit.clone());
        }
    }
}

/// Used by P1 phrase query/wait; the library and project binding are handled
/// by the caller.
pub fn library_for_query(
    host: &dyn EditorHost,
    library_id: &str,
) -> Result<(LibraryHandle, LoadedLibrary), Failure> {
    load_fresh(host, library_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contract_unit_conversion_preserves_native_planning_mode_fields() {
        let unit = hifishifter_mcp::SyllablePlanUnit {
            fragments: None,
            expression: None,
            unit_id: "u1".into(),
            candidate_id: "line01::syllable::s2".into(),
            lyric: Some("か".into()),
            anchor_sec: Some(2.0),
            end_sec: Some(2.39),
            stable_vowel_region_sec: None,
            transition: None,
            mode: Some(hifishifter_mcp::PlanSyllableMode::Vcv),
            previous_vowel: Some("a".into()),
            transition_candidate_id: Some("line01::transition::tr1".into()),
            fade_sec: None,
            fade_in_sec: None,
            fade_out_sec: None,
            seams: None,
            pitch_contour: None,
            normalize: None,
            gain: None,
            target_pitch_midi: None,
        };
        let input = contract_unit_to_plan_input(&unit);
        assert_eq!(input.mode, Some(hifishifter_mcp::PlanSyllableMode::Vcv));
        assert_eq!(input.previous_vowel.as_deref(), Some("a"));
        assert_eq!(input.lyric.as_deref(), Some("か"));
        assert_eq!(
            input.transition_candidate_id.as_deref(),
            Some("line01::transition::tr1")
        );
    }
}
