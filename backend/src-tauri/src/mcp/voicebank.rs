//! App-level voicebank MCP state and handlers.
//!
//! The schema/library implementation lives in `hifishifter_mcp::voicebank`
//! so both the App UI commands and MCP use one validation/indexing core.
//! This module only keeps session registries (opened libraries and plans)
//! and adapts them to the MCP request/response shapes.

use super::{
    draft::{self, Failure},
    editor::{current_revision, stamp},
    host::McpRuntimeHost,
    preview, scope,
};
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
};

/// A library opened in this App/MCP session. Files are re-read and re-hashed
/// for queries/reviews; the handle pins the revision reported by `open`.
#[derive(Debug, Clone)]
pub(super) struct LibraryHandle {
    pub manifest_path: PathBuf,
    pub library_revision: String,
}

/// A plan created by `hfs_plan_syllables`, bound to the library and project
/// versions it was computed against.
#[derive(Debug, Clone)]
pub(super) struct StoredPlan {
    pub manifest_path: PathBuf,
    pub scope: Option<EditScope>,
    pub output: PlanSyllablesOutput,
}

#[derive(Default)]
pub(super) struct VoicebankRegistry {
    pub libraries: HashMap<String, LibraryHandle>,
    pub plans: HashMap<String, StoredPlan>,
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

pub(super) fn failure(error: VoicebankError) -> Failure {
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

fn registry_manifest_path(host: &dyn McpRuntimeHost, library_id: &str) -> Result<PathBuf, Failure> {
    let control = host.control();
    let registry = control
        .voicebank
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    Ok(registry.library(library_id)?.manifest_path.clone())
}

fn update_library_revision(host: &dyn McpRuntimeHost, library_id: &str, revision: &str) {
    let control = host.control();
    let mut registry = control
        .voicebank
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if let Some(handle) = registry.libraries.get_mut(library_id) {
        handle.library_revision = revision.to_owned();
    }
}

/// Auto-draft trials are allowed only against the current library revision with
/// a matching model/listening audit record covering the candidate window.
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
            record.phrase_id == candidate.phrase_id
                && record.object_id == candidate.object_id
                && record.source_version.as_deref() == Some(library.library_revision.as_str())
                && record.time_window_sec.is_none_or(|window| {
                    window[0] <= candidate.start_sec + 1e-6 && window[1] >= candidate.end_sec - 1e-6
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
    host: &dyn McpRuntimeHost,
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
pub(super) fn execute_open(
    host: &dyn McpRuntimeHost,
    request: VoicebankOpenRequest,
) -> Result<Value, Failure> {
    let raw = PathBuf::from(&request.manifest_path);
    if !raw.is_absolute() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "manifest_path must be an absolute path to voicebank.json",
        ));
    }
    let manifest_path = raw.canonicalize().map_err(|error| {
        Failure::new(
            McpErrorCode::IoError.as_str(),
            format!("cannot resolve manifest_path: {error}"),
        )
    })?;
    if manifest_path.file_name().and_then(|name| name.to_str()) != Some("voicebank.json") {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "manifest_path must point to a voicebank.json file",
        ));
    }
    let library = load_library(&manifest_path).map_err(failure)?;
    let validate_only = request.validate_only.unwrap_or(false);
    if !validate_only {
        let control = host.control();
        let mut registry = control
            .voicebank
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        registry.libraries.insert(
            library.manifest.library_id.clone(),
            LibraryHandle {
                manifest_path: manifest_path.clone(),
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
            json!(manifest_path.to_string_lossy()),
        );
        object.insert("validate_only".into(), json!(validate_only));
        object.insert("issues".into(), json!([]));
    }
    Ok(value)
}

/// Query a previously opened library by phrase/reading/context/pitch/state.
pub(super) fn execute_query(
    host: &dyn McpRuntimeHost,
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
    let vowel_index = normalized.find(|ch: char| matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u'))?;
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
pub(super) fn execute_review(
    host: &dyn McpRuntimeHost,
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
pub(super) fn execute_plan(
    host: &dyn McpRuntimeHost,
    request: PlanSyllablesRequest,
) -> Result<Value, Failure> {
    let state = host.state();
    let control = host.control();
    let instance = &control.instance_id;
    if request.expected_revision.is_none() && request.expected_scope.is_none() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "provide either expected_revision or expected_scope",
        ));
    }
    let snapshot = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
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
    let library_id = request.library_id.clone();
    let (handle, library) = load_fresh(host, &library_id)?;
    let allow_auto = request.allow_unconfirmed_auto.unwrap_or(false);
    let mut input: PlanSyllablesInput = (&request).into();
    for unit in &mut input.units {
        unit.allow_unconfirmed_auto = Some(allow_auto);
    }
    ensure_auto_draft_audits(
        &library,
        &handle.manifest_path,
        input.units.iter().map(|unit| {
            (
                unit.candidate_id.as_str(),
                unit.allow_unconfirmed_auto.unwrap_or(false),
            )
        }),
    )?;
    let output = plan_syllables(&library, &input);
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
            serde_json::to_value(&output).unwrap_or(Value::Null),
        );
        return Err(failure.with_details(Value::Object(details)));
    }
    if let Some(scope_req) = &request.expected_scope {
        let operations = output.edit_operations();
        scope::validate_operations_fit_scope(&snapshot, scope_req, &operations)?;
    }
    {
        let mut registry = control
            .voicebank
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        registry.plans.insert(
            output.plan_id.clone(),
            StoredPlan {
                manifest_path: handle.manifest_path,
                scope: request.expected_scope.clone(),
                output: output.clone(),
            },
        );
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

fn verify_plan_scope(
    host: &dyn McpRuntimeHost,
    snapshot: &TimelineState,
    plan: &StoredPlan,
) -> Result<Option<Value>, Failure> {
    let Some(scope_req) = &plan.scope else {
        return Ok(None);
    };
    let control = host.control();
    let live = scope::compute_scope_revisions(host.state(), snapshot, &control.instance_id);
    scope::check_scope_matches(&live, scope_req)?;
    Ok(Some(serde_json::to_value(scope_req).unwrap_or(Value::Null)))
}

/// Apply a stored plan to a cloned timeline for compare-preview/apply paths.
pub(super) fn timeline_for_plan(
    host: &dyn McpRuntimeHost,
    snapshot: &TimelineState,
    plan_id: &str,
) -> Result<(TimelineState, StoredPlan, Vec<Operation>), Failure> {
    let plan = {
        let control = host.control();
        let registry = control
            .voicebank
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        registry.plans.get(plan_id).cloned()
    }
    .ok_or_else(|| {
        Failure::new(
            McpErrorCode::PlanStale.as_str(),
            format!("voicebank plan '{plan_id}' was not found in this session"),
        )
    })?;
    let library = load_library(&plan.manifest_path).map_err(failure)?;
    ensure_auto_draft_audits(
        &library,
        &plan.manifest_path,
        plan.output.input_units.iter().map(|unit| {
            (
                unit.candidate_id.as_str(),
                unit.allow_unconfirmed_auto.unwrap_or(false),
            )
        }),
    )?;
    let scope_value = verify_plan_scope(host, snapshot, &plan)?;
    let revision = current_revision(host.state(), &host.control().instance_id);
    revalidate_plan_for_apply(
        &library,
        &plan.output,
        Some(&revision),
        scope_value.as_ref(),
    )
    .map_err(failure)?;
    let operations = plan.output.edit_operations();
    let applied = draft::apply(
        snapshot.clone(),
        &operations,
        host.state().ui_settings_snapshot().lock_param_lines,
    )?
    .0;
    Ok((applied, plan, operations))
}

/// Resolve a plan group for `hfs_compare_preview` against a frozen snapshot.
pub(super) fn execute_compare_preview(
    host: &dyn McpRuntimeHost,
    request: ComparePreviewRequest,
) -> Result<Value, Failure> {
    let state = host.state();
    let control = host.control();
    let snapshot = state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let revision = current_revision(state, &control.instance_id);
    preview::execute_compare_preview_with_plan(state, &revision, request, |plan_id| {
        timeline_for_plan(host, &snapshot, plan_id).map(|(timeline, _, _)| timeline)
    })
}

/// Binding returned by `hfs_edit` for ApplySyllablePlan operations.
#[derive(Debug, Clone)]
pub(super) struct PlanApplyBinding {
    pub plan_id: String,
    pub unit_id: String,
    pub client_ids: Vec<String>,
    pub overlaps: Vec<PlanOverlap>,
}

/// Expand `ApplySyllablePlan` operations before scope validation and draft
/// execution. The plan is revalidated against the current library/project.
pub(super) fn expand_edit_operations(
    host: &dyn McpRuntimeHost,
    snapshot: &TimelineState,
    operations: &[Operation],
) -> Result<(Vec<Operation>, Vec<PlanApplyBinding>), Failure> {
    let mut out = Vec::with_capacity(operations.len());
    let mut bindings = Vec::new();
    let state = host.state();
    let control = host.control();
    for operation in operations {
        match operation {
            Operation::ApplySyllablePlan {
                plan_id,
                library_revision,
            } => {
                let plan = {
                    let registry = control
                        .voicebank
                        .lock()
                        .unwrap_or_else(|error| error.into_inner());
                    registry.plans.get(plan_id).cloned()
                }
                .ok_or_else(|| {
                    Failure::new(
                        McpErrorCode::PlanStale.as_str(),
                        format!("voicebank plan '{plan_id}' was not found in this session"),
                    )
                })?;
                if &plan.output.library_revision != library_revision {
                    return Err(Failure::new(
                        McpErrorCode::PlanStale.as_str(),
                        format!(
                            "plan library_revision '{}' does not match request library_revision '{}'",
                            plan.output.library_revision, library_revision
                        ),
                    ));
                }
                let library = load_library(&plan.manifest_path).map_err(failure)?;
                ensure_auto_draft_audits(
                    &library,
                    &plan.manifest_path,
                    plan.output.input_units.iter().map(|unit| {
                        (
                            unit.candidate_id.as_str(),
                            unit.allow_unconfirmed_auto.unwrap_or(false),
                        )
                    }),
                )?;
                let scope_value = verify_plan_scope(host, snapshot, &plan)?;
                let revision = stamp(state, snapshot, &control.instance_id);
                revalidate_plan_for_apply(
                    &library,
                    &plan.output,
                    Some(&revision),
                    scope_value.as_ref(),
                )
                .map_err(failure)?;
                let plan_operations = plan.output.edit_operations();
                let mut per_unit: HashMap<String, Vec<String>> = HashMap::new();
                for plan_op in &plan.output.operations {
                    if let PlanOperation::ImportClip {
                        unit_id, client_id, ..
                    } = plan_op
                    {
                        per_unit
                            .entry(unit_id.clone())
                            .or_default()
                            .push(client_id.clone());
                    }
                }
                for unit in &plan.output.units {
                    bindings.push(PlanApplyBinding {
                        plan_id: plan.output.plan_id.clone(),
                        unit_id: unit.unit_id.clone(),
                        client_ids: per_unit.remove(&unit.unit_id).unwrap_or_default(),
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
pub(super) fn apply_bindings(
    timeline: &TimelineState,
    created_ids: &Value,
    bindings: &[PlanApplyBinding],
) -> Vec<Value> {
    bindings
        .iter()
        .map(|binding| {
            let clip_ids: Vec<String> = binding
                .client_ids
                .iter()
                .filter_map(|client_id| {
                    created_ids
                        .get(client_id)
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .collect();
            let take_ids: Vec<String> = clip_ids
                .iter()
                .filter_map(|clip_id| {
                    timeline
                        .clips
                        .iter()
                        .find(|clip| clip.id == *clip_id)
                        .and_then(|clip| clip.active_take_id.clone())
                })
                .collect();
            let overlaps = serde_json::to_value(&binding.overlaps).unwrap_or(Value::Null);
            json!({
                "plan_id": binding.plan_id,
                "unit_id": binding.unit_id,
                "clip_ids": clip_ids,
                "take_ids": take_ids,
                "overlaps": overlaps.clone(),
                "seams": overlaps,
            })
        })
        .collect()
}

/// Used by P1 phrase query/wait; the library and project binding are handled
/// by the caller.
pub(super) fn library_for_query(
    host: &dyn McpRuntimeHost,
    library_id: &str,
) -> Result<(LibraryHandle, LoadedLibrary), Failure> {
    load_fresh(host, library_id)
}
