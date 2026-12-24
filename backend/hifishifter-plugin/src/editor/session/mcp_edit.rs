//! `hfs_edit` on the plug-in MCP surface: validate the whole batch on an
//! isolated draft, then commit through the same parameter-authority and
//! workspace-edit paths the UI commands use.
//!
//! The write surface covers edits that live in HiFiShifter's own data:
//! parameter curves, static parameters and track mix state. Geometry, MIDI
//! notes and project tempo belong to the DAW host; those operations fail the
//! whole batch with `MCP_HOST_CAPABILITY_UNAVAILABLE` before anything is
//! written (never a partial apply).

use super::*;
use crate::mcp::targets::TargetKind;
use hifishifter_mcp::contract::{
    EditRequest, HistoryAction, HistoryRequest, McpErrorCode, NotebookAction, NotebookRequest,
    Operation, SettingsChange, SettingsRequest,
};
use hifishifter_mcp_edit::draft::{self, EditSurface, Failure};

const MAX_OPERATIONS: usize = 256;

/// Result shape used by the plug-in MCP adapter.
fn failure(code: McpErrorCode, message: impl Into<String>, details: Value) -> Value {
    json!({"ok": false, "code": code.as_str(), "message": message.into(), "details": details})
}

fn failure_from(error: Failure) -> Value {
    let mut value = json!({"ok": false, "code": error.code, "message": error.message});
    if let Some(details) = error.details {
        value["details"] = details;
    }
    value
}

fn operation_kind(operation: &Operation) -> String {
    serde_json::to_value(operation)
        .ok()
        .and_then(|value| value.get("kind").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| "unknown".to_owned())
}

fn host_capability_failure(index: usize, kind: &str, capability: &str, reason: &str) -> Value {
    failure(
        McpErrorCode::McpHostCapabilityUnavailable,
        format!(
            "{kind} needs a DAW host capability that the plug-in MCP surface does not expose ({capability})"
        ),
        json!({
            "operation": kind,
            "index": index,
            "capability": capability,
            "reason": reason,
            "retryable": false,
            "next_action": "Do this in the plug-in UI, or send only operations listed as supported by hfs_get_edit_capabilities."
        }),
    )
}

/// `None` = the operation is part of the plug-in write surface for this target kind.
pub(crate) fn operation_support_failure(
    index: usize,
    operation: &Operation,
    kind: TargetKind,
) -> Option<Value> {
    let capture = matches!(kind, TargetKind::Capture);
    let kind_name = operation_kind(operation);
    let unsupported = |capability: &str, reason: &str| -> Option<Value> {
        if capture {
            Some(failure(
                McpErrorCode::McpHostCapabilityUnavailable,
                format!("{kind_name} is not writable on a Capture target ({capability})"),
                json!({
                    "operation": kind_name,
                    "index": index,
                    "capability": capability,
                    "reason": reason,
                    "retryable": false,
                    "next_action": "Send only operations listed as supported by hfs_get_edit_capabilities."
                }),
            ))
        } else {
            Some(host_capability_failure(
                index, &kind_name, capability, reason,
            ))
        }
    };
    match operation {
        Operation::WriteCurve { .. }
        | Operation::RestoreCurve { .. }
        | Operation::TransformCurve { .. }
        | Operation::SetStatic { .. } => None,
        Operation::PatchTrack { patch, .. } => {
            if (patch.name.is_some() || patch.color.is_some()) && !capture {
                return unsupported(
                    "host_track_metadata",
                    "track name and colour belong to the DAW host on the plug-in surface",
                );
            }
            None
        }
        Operation::CreateTrack { .. }
        | Operation::MoveTrack { .. }
        | Operation::DuplicateTrack { .. }
        | Operation::RemoveTrack { .. }
        | Operation::ImportClip { .. }
        | Operation::ImportCandidateTakes { .. }
        | Operation::PatchClip { .. }
        | Operation::MoveClip { .. }
        | Operation::SplitClip { .. }
        | Operation::RemoveClip { .. }
        | Operation::SetActiveTake { .. }
        | Operation::RenameTake { .. }
        | Operation::DuplicateTake { .. }
        | Operation::RemoveTake { .. }
        | Operation::PackTakes { .. }
        | Operation::ExplodeTakes { .. }
        | Operation::DuplicateClips { .. }
        | Operation::GroupClips { .. }
        | Operation::GlueClips { .. }
        | Operation::CloseTrackGaps { .. }
        | Operation::ReplaceClipSource { .. }
        | Operation::SetClipTakeReversed { .. }
        | Operation::SetClipTakeChannelMode { .. }
        | Operation::SplitMidiClipTracks { .. } => unsupported(
            "host_geometry_write",
            if capture {
                "Capture geometry (clip and track structure, take state) is derived from the capture store and cannot be persisted"
            } else {
                "clip and track structure, geometry and take state belong to the DAW host on the plug-in surface"
            },
        ),
        Operation::CreateMidiClip { .. }
        | Operation::EditMidiTake { .. }
        | Operation::SetMidiPitchSource { .. }
        | Operation::QuantizeMidiTake { .. }
        | Operation::TransposeMidiTake { .. }
        | Operation::LegatoMidiTake { .. }
        | Operation::ImportMidiTake { .. }
        | Operation::ReplaceMidiTake { .. }
        | Operation::SetMidiPreview { .. }
        | Operation::AttachMidiPitchSource { .. }
        | Operation::BakeMidiPitchSource { .. } => unsupported(
            "host_midi_write",
            "MIDI clip and take edits are performed by the DAW host on the plug-in surface",
        ),
        Operation::SetTempo { .. } => {
            if capture {
                None
            } else {
                unsupported(
                    "host_tempo_write",
                    "tempo and time signature are host-authoritative inside a DAW project",
                )
            }
        }
        Operation::SetProjectLength { .. } => unsupported(
            "host_project_length",
            "the project length follows the DAW host item layout",
        ),
        Operation::SetParamBlocks { .. } => {
            if capture {
                None
            } else {
                unsupported(
                    "param_block_layout",
                    "parameter block layouts are not exposed on the plug-in MCP surface in this version",
                )
            }
        }
        Operation::RemoveClipSilence { .. } | Operation::ScanFakeStereo { .. } => unsupported(
            "silence_analysis",
            "the silence detector and fake-stereo scanner are App-only services",
        ),
        Operation::ApplySyllablePlan { .. } | Operation::ApplyArrangementPlan { .. } => {
            Some(failure(
                McpErrorCode::McpUnsupportedInPlugin,
                format!("{kind_name} is an App-only voicebank workflow"),
                json!({"operation": kind_name, "index": index, "surface": "plugin", "retryable": false}),
            ))
        }
    }
}

struct CurveChange {
    root: String,
    param: String,
    start: usize,
    values: Vec<f32>,
}

fn push_curve_changes(
    out: &mut Vec<CurveChange>,
    root: &str,
    param: &str,
    old: &[f32],
    new: &[f32],
) {
    let len = old.len().max(new.len());
    let differs = |index: usize| {
        old.get(index).map(|value| value.to_bits()) != new.get(index).map(|value| value.to_bits())
    };
    let mut index = 0;
    while index < len {
        if !differs(index) {
            index += 1;
            continue;
        }
        let start = index;
        while index < len && differs(index) {
            index += 1;
        }
        let values: Vec<f32> = (start..index)
            .map(|at| new.get(at).copied().unwrap_or(0.0))
            .collect();
        out.push(CurveChange {
            root: root.to_owned(),
            param: param.to_owned(),
            start,
            values,
        });
    }
}

/// Contiguous changed frame ranges per (root, parameter).
fn curve_changes(before: &TimelineState, after: &TimelineState) -> Vec<CurveChange> {
    let mut out = Vec::new();
    for (root, new_params) in &after.params_by_root_track {
        let Some(old_params) = before.params_by_root_track.get(root) else {
            continue;
        };
        push_curve_changes(
            &mut out,
            root,
            "pitch",
            &old_params.pitch_edit,
            &new_params.pitch_edit,
        );
        push_curve_changes(
            &mut out,
            root,
            "tension",
            &old_params.tension_edit,
            &new_params.tension_edit,
        );
        let keys: std::collections::BTreeSet<&String> = old_params
            .extra_curves
            .keys()
            .chain(new_params.extra_curves.keys())
            .collect();
        for key in keys {
            let old = old_params
                .extra_curves
                .get(key)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let new = new_params
                .extra_curves
                .get(key)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            push_curve_changes(&mut out, root, key, old, new);
        }
    }
    out
}

const TRACK_WRITABLE: [&str; 5] = [
    "volume",
    "muted",
    "solo",
    "compose_enabled",
    "pitch_analysis_algo",
];

const PARAMS_WRITABLE: [&str; 6] = [
    "pitch_edit",
    "tension_edit",
    "extra_curves",
    "extra_params",
    "pitch_edit_user_modified",
    "param_block_view",
];

/// Capture can additionally persist track name/colour and parameter block edits
/// (both live in CaptureTrackSettings / param_block_edits and round-trip through
/// the component state).
const CAPTURE_TRACK_WRITABLE: [&str; 7] = [
    "volume",
    "muted",
    "solo",
    "compose_enabled",
    "pitch_analysis_algo",
    "name",
    "color",
];

const CAPTURE_PARAMS_WRITABLE: [&str; 7] = [
    "pitch_edit",
    "tension_edit",
    "extra_curves",
    "extra_params",
    "pitch_edit_user_modified",
    "param_block_view",
    "param_block_edits",
];

/// Capture-only top-level fields: `set_tempo` writes bpm and the tempo map.
const CAPTURE_TOPLEVEL_WRITABLE: [&str; 2] = ["bpm", "tempo_map"];

fn unsupported_delta(field: &str) -> Failure {
    Failure::new(
        McpErrorCode::McpHostCapabilityUnavailable.as_str(),
        format!("the edit would change {field}, which is not writable on the plug-in MCP surface"),
    )
    .with_details(json!({
        "field": field,
        "retryable": false,
        "next_action": "Use operations listed as supported by hfs_get_edit_capabilities.",
    }))
}

fn strip_keys(value: &mut Value, keys: &[&str]) {
    if let Some(object) = value.as_object_mut() {
        for key in keys {
            object.remove(*key);
        }
    }
}

/// Reject any draft delta outside the fields the plug-in can commit.
///
/// This is the last line of defence: even if a future draft operation slips
/// through the operation allow-list, it cannot silently change host-owned
/// geometry or tempo through the plug-in write path.
fn validate_candidate_delta(
    before: &TimelineState,
    after: &TimelineState,
    kind: TargetKind,
) -> Result<(), Failure> {
    let capture = matches!(kind, TargetKind::Capture);
    let before_value = serde_json::to_value(before).map_err(|error| invalid_json(error))?;
    let after_value = serde_json::to_value(after).map_err(|error| invalid_json(error))?;
    let mut a = before_value.clone();
    let mut b = after_value.clone();
    for value in [&mut a, &mut b] {
        strip_keys(value, &["tracks", "clips", "params_by_root_track"]);
        if capture {
            strip_keys(value, &CAPTURE_TOPLEVEL_WRITABLE);
        }
    }
    if a != b {
        let key = a
            .as_object()
            .and_then(|object| {
                object
                    .keys()
                    .find(|key| a.get(*key) != b.get(*key))
                    .cloned()
            })
            .unwrap_or_else(|| "timeline".to_owned());
        return Err(unsupported_delta(&key));
    }
    let before_tracks = before_value.get("tracks").and_then(Value::as_array);
    let after_tracks = after_value.get("tracks").and_then(Value::as_array);
    let (Some(before_tracks), Some(after_tracks)) = (before_tracks, after_tracks) else {
        return Err(unsupported_delta("tracks"));
    };
    if before_tracks.len() != after_tracks.len() {
        return Err(unsupported_delta("tracks"));
    }
    let track_writable: &[&str] = if capture {
        &CAPTURE_TRACK_WRITABLE
    } else {
        &TRACK_WRITABLE
    };
    for (old, new) in before_tracks.iter().zip(after_tracks.iter()) {
        let mut old = old.clone();
        let mut new = new.clone();
        strip_keys(&mut old, track_writable);
        strip_keys(&mut new, track_writable);
        if old != new {
            return Err(unsupported_delta("tracks"));
        }
    }
    if before_value.get("clips") != after_value.get("clips") {
        return Err(unsupported_delta("clips"));
    }
    for (track, new_track) in after.tracks.iter().zip(before.tracks.iter()) {
        if track.pitch_analysis_algo != new_track.pitch_analysis_algo
            && matches!(
                track.pitch_analysis_algo,
                PitchAnalysisAlgo::VocalShifterVslib | PitchAnalysisAlgo::Unknown
            )
        {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "algorithm unavailable in plugin mode",
            ));
        }
    }
    let before_params = before_value
        .get("params_by_root_track")
        .and_then(Value::as_object);
    let after_params = after_value
        .get("params_by_root_track")
        .and_then(Value::as_object);
    match (before_params, after_params) {
        (None, None) => Ok(()),
        (Some(before_params), Some(after_params)) => {
            let keys: std::collections::BTreeSet<&String> =
                before_params.keys().chain(after_params.keys()).collect();
            let params_writable: &[&str] = if capture {
                &CAPTURE_PARAMS_WRITABLE
            } else {
                &PARAMS_WRITABLE
            };
            for key in keys {
                let mut old = before_params.get(key).cloned().unwrap_or(Value::Null);
                let mut new = after_params.get(key).cloned().unwrap_or(Value::Null);
                strip_keys(&mut old, params_writable);
                strip_keys(&mut new, params_writable);
                if old != new {
                    return Err(unsupported_delta("params_by_root_track"));
                }
            }
            Ok(())
        }
        _ => Err(unsupported_delta("params_by_root_track")),
    }
}

fn invalid_json(error: serde_json::Error) -> Failure {
    Failure::new(
        McpErrorCode::SerializationFailed.as_str(),
        error.to_string(),
    )
}

fn revision_conflict(current: &str) -> Value {
    failure(
        McpErrorCode::RevisionConflict,
        "the document changed since the revision this request was validated against",
        json!({
            "current_revision": current,
            "retryable": true,
            "next_action": "Call hfs_get_context, re-read the state, and send the new revision."
        }),
    )
}

struct NoHooks;
impl EditSurface for NoHooks {}

impl EditorSession {
    /// Emit an event to every attached editor view (used by the in-process MCP
    /// Hub for `mcp_status_changed` / `mcp_activity_changed` /
    /// `mcp_agent_edit_applied`).
    pub(crate) fn emit_mcp_hub_event(&self, event: &str, payload: Value) {
        self.emit(event, payload);
    }

    /// Ask the attached WebView to read or update the editor view state.
    pub fn emit_mcp_view_request(&self, request_id: &str, request: Value) {
        self.emit(
            "mcp_view_request",
            json!({"request_id": request_id, "request": request}),
        );
    }

    /// Execute one MCP `hfs_edit` batch on the actor thread.
    pub(crate) fn apply_mcp_edit(&self, request: EditRequest) -> Value {
        let current = self.mcp_revision();
        if request.idempotency_key.is_empty() || request.idempotency_key.len() > 128 {
            return failure(
                McpErrorCode::InvalidArgument,
                "idempotency_key must contain 1..128 characters",
                json!({}),
            );
        }
        if request.expected_scope.is_some() {
            return failure(
                McpErrorCode::McpUnsupportedInPlugin,
                "expected_scope is not available on the plug-in surface",
                json!({
                    "field": "expected_scope",
                    "scope_cas": false,
                    "next_action": "Send expected_revision from hfs_get_context; per-root scope CAS is not offered by the plug-in."
                }),
            );
        }
        let Some(expected) = request.expected_revision.as_deref() else {
            return failure(
                McpErrorCode::InvalidArgument,
                "expected_revision is required on the plug-in surface",
                json!({
                    "field": "expected_revision",
                    "next_action": "Read hfs_get_context.revision and send it as expected_revision."
                }),
            );
        };
        if expected != current {
            return revision_conflict(&current);
        }
        if self.gesture_open() {
            return failure(
                McpErrorCode::McpBusy,
                "another undo gesture is open in this document",
                json!({
                    "retryable": true,
                    "next_action": "Wait for the current edit gesture to finish, then retry with the current revision."
                }),
            );
        }
        if request.operations.is_empty() || request.operations.len() > MAX_OPERATIONS {
            return failure(
                McpErrorCode::InvalidArgument,
                format!("operations must contain 1..{MAX_OPERATIONS} entries"),
                json!({}),
            );
        }
        let capture = self.is_capture();
        if !capture && self.document().is_none() {
            return failure(
                McpErrorCode::McpTargetGone,
                "the target has no live ARA document to edit",
                json!({"retryable": false}),
            );
        }
        let target_kind = if capture {
            TargetKind::Capture
        } else {
            TargetKind::AraDocument
        };
        for (index, operation) in request.operations.iter().enumerate() {
            if let Some(value) = operation_support_failure(index, operation, target_kind) {
                return value;
            }
        }
        let snapshot = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone();
        let (candidate, created, normalization_receipts, operation_receipts) =
            match draft::apply(snapshot.clone(), &request.operations, false, &NoHooks) {
                Ok(value) => value,
                Err(error) => return failure_from(error),
            };
        if let Err(error) = validate_candidate_delta(&snapshot, &candidate, target_kind) {
            return failure_from(error);
        }
        if timeline_fingerprint(&snapshot) == timeline_fingerprint(&candidate) {
            return json!({
                "ok": true,
                "committed": false,
                "revision": current,
                "surface": "plugin",
                "scope_revisions": Value::Null,
                "scope_cas": false,
                "created_ids": created,
                "operation_receipts": operation_receipts,
                "normalization_receipts": normalization_receipts,
                "replayed": false,
            });
        }
        let label = request
            .label
            .clone()
            .filter(|label| !label.trim().is_empty())
            .unwrap_or_else(|| "mcp_edit".to_owned());
        if capture {
            return self.commit_capture_mcp_edit(
                &snapshot,
                candidate,
                &label,
                created,
                operation_receipts,
                normalization_receipts,
            );
        }
        let document = self.document().expect("document checked above");
        let changes = curve_changes(&snapshot, &candidate);
        let edits_before = document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .clone();
        let param_history_before = document.param_history.lock_or_recover().clone();
        let history_before = self.history.lock_or_recover().clone();

        self.checkpoint_authority_step_with_source(
            &label,
            hifishifter_kernel::state::HistorySource::Agent,
            Some(label.clone()),
        );
        for change in &changes {
            let host_root = change
                .root
                .strip_prefix(&self.namespace)
                .unwrap_or(&change.root)
                .to_owned();
            if let Err(error) = document.write_authority_range(
                &host_root,
                &change.param,
                change.start as u32,
                &change.values,
                None,
                false,
            ) {
                self.restore_mcp_edit_state(&edits_before, &param_history_before, &history_before);
                return failure(
                    McpErrorCode::EditorTaskFailed,
                    format!("parameter write rejected: {error}"),
                    json!({"retryable": true, "next_action": "Re-read hfs_get_context and retry."}),
                );
            }
        }
        if !changes.is_empty() {
            self.note_authority_step();
        }
        if let Err(error) = self.submit_workspace_edit(&candidate) {
            self.restore_mcp_edit_state(&edits_before, &param_history_before, &history_before);
            let replayable = crate::editor::errors::is_replayable_edit_conflict(&error);
            return failure(
                if replayable {
                    McpErrorCode::RevisionConflict
                } else {
                    McpErrorCode::EditorTaskFailed
                },
                format!("the edit was not applied: {error}"),
                json!({
                    "retryable": true,
                    "current_revision": self.mcp_revision(),
                    "next_action": "Call hfs_get_context, re-read the state and retry."
                }),
            );
        }
        {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            *timeline = candidate;
        }
        self.refresh_display_from_document();
        self.mark_dirty();
        self.request_render();
        self.emit_history_state();
        self.notify_timeline();
        let revision = self.mcp_revision();
        json!({
            "ok": true,
            "committed": true,
            "revision": revision,
            "surface": "plugin",
            "scope_revisions": Value::Null,
            "scope_cas": false,
            "created_ids": created,
            "created_track_ids": [],
            "created_clip_ids": [],
            "operation_receipts": operation_receipts,
            "normalization_receipts": normalization_receipts,
            "write_receipts": [],
            "midi_receipts": [],
            "replayed": false,
            "view_sync_pending": true,
            "render_state": "check hfs_query(kind=render) or hfs_wait_ready",
        })
    }

    /// Commit a validated Capture edit batch to the Capture session's own
    /// timeline and local (TimelineHistory) undo stack.
    ///
    /// The Capture `TimelineState` is the authority (there is no
    /// `DocumentSession`): the candidate is installed with a single swap, the
    /// history step is recorded with `HistorySource::Agent` and the label, and
    /// no ARA-only path (`document.edits`, `param_history`, authority range,
    /// `submit_workspace_edit`) is touched. Everything that can fail is
    /// validated before this function runs, so there is no partial apply and no
    /// post-checkpoint failure path to roll back.
    fn commit_capture_mcp_edit(
        &self,
        snapshot: &TimelineState,
        candidate: TimelineState,
        label: &str,
        created: Value,
        operation_receipts: Vec<Value>,
        normalization_receipts: Vec<Value>,
    ) -> Value {
        {
            let mut history = self.history.lock_or_recover();
            hifishifter_kernel::editor::history::checkpoint_with_source(
                &mut history,
                snapshot,
                label.to_owned(),
                hifishifter_kernel::state::HistorySource::Agent,
                Some(label.to_owned()),
                || None,
            );
        }
        {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            *timeline = candidate;
        }
        self.mark_dirty();
        self.publish_timeline_derived();
        self.request_render();
        self.emit_history_state();
        self.notify_timeline();
        let revision = self.mcp_revision();
        json!({
            "ok": true,
            "committed": true,
            "revision": revision,
            "surface": "plugin",
            "scope_revisions": Value::Null,
            "scope_cas": false,
            "created_ids": created,
            "created_track_ids": [],
            "created_clip_ids": [],
            "operation_receipts": operation_receipts,
            "normalization_receipts": normalization_receipts,
            "write_receipts": [],
            "midi_receipts": [],
            "replayed": false,
            "view_sync_pending": true,
            "render_state": "check hfs_query(kind=render) or hfs_wait_ready",
        })
    }

    /// Undo/redo on the plug-in's local history stack. When the DAW owns the
    /// undo stack (NativeHost), the request is rejected with a capability error
    /// rather than touching an unrelated host step.
    pub(crate) fn apply_mcp_history(&self, request: HistoryRequest) -> Value {
        let current = self.mcp_revision();
        if request.expected_revision != current {
            return revision_conflict(&current);
        }
        if self.host_history_enabled() {
            return failure(
                McpErrorCode::McpHostCapabilityUnavailable,
                "this document's undo stack belongs to the DAW host",
                json!({
                    "capability": "host_history_write",
                    "retryable": false,
                    "next_action": "Undo or redo from the DAW's own history UI or shortcut."
                }),
            );
        }
        if request.action.is_some() == request.position.is_some() {
            return failure(
                McpErrorCode::InvalidArgument,
                "hfs_history requires exactly one of action or position",
                json!({ "reason": "history_selector_required" }),
            );
        }
        if let Some(position) = request.position {
            return self.apply_mcp_history_position(&request, position);
        }
        let undo = matches!(request.action, Some(HistoryAction::Undo));
        let (step, position_before) = {
            let history = self.history.lock_or_recover();
            let position_before = history.position;
            let (step, exists) = if undo {
                (
                    history.records.get(history.position).cloned(),
                    history.position > 0,
                )
            } else {
                let target = history.position + 1;
                (
                    history.records.get(target).cloned(),
                    target < history.records.len(),
                )
            };
            if !exists {
                return failure(
                    McpErrorCode::HistoryEmpty,
                    if undo {
                        "nothing to undo"
                    } else {
                        "nothing to redo"
                    },
                    json!({"retryable": false}),
                );
            }
            (step, position_before)
        };
        let source = step
            .as_ref()
            .map(|record| record.source)
            .unwrap_or(hifishifter_kernel::state::HistorySource::Human);
        if source != hifishifter_kernel::state::HistorySource::Agent
            && !request.allow_human_undo.unwrap_or(false)
        {
            return failure(
                McpErrorCode::HumanEditWouldBeUndone,
                "this history step was created by a human or import, not by an Agent; ask the user and pass allow_human_undo=true only after explicit confirmation",
                json!({
                    "source": source.as_str(),
                    "detail_label": step.as_ref().and_then(|record| record.detail_label.clone()),
                    "at_ms": step.as_ref().map(|record| record.at_ms),
                    "allow_human_undo": false,
                    "next_action": "Show this step to the user; retry with allow_human_undo=true only if they explicitly approve."
                }),
            );
        }
        let delta = if undo { -1 } else { 1 };
        if let Err(error) =
            crate::editor::commands::dispatch(self, "history_step", json!({"delta": delta}))
        {
            return failure(
                McpErrorCode::EditorTaskFailed,
                format!("history step failed: {error}"),
                json!({"retryable": false}),
            );
        }
        if self.history.lock_or_recover().position == position_before {
            return failure(
                McpErrorCode::HistoryEmpty,
                "the history step could not be applied",
                json!({"retryable": false}),
            );
        }
        json!({
            "ok": true,
            "surface": "plugin",
            "revision": self.mcp_revision(),
            "action": if undo { "undo" } else { "redo" },
            "undone_step": {
                "source": source.as_str(),
                "detail_label": step.as_ref().and_then(|record| record.detail_label.clone()),
                "at_ms": step.as_ref().map(|record| record.at_ms),
            },
            "history": crate::editor::commands::history_state(self),
        })
    }

    /// Jump to an absolute history position on the plug-in's local stack.
    fn apply_mcp_history_position(&self, request: &HistoryRequest, position: usize) -> Value {
        let (source, detail_label, at_ms) = {
            let history = self.history.lock_or_recover();
            let current_position = history.position;
            let record_count = history.records.len();
            if position >= record_count || position == current_position {
                let out_of_range = position >= record_count;
                return failure(
                    McpErrorCode::HistoryPositionInvalid,
                    if out_of_range {
                        "the requested history position is out of range"
                    } else {
                        "the requested history position is already current"
                    },
                    json!({
                        "target_position": position,
                        "current_position": current_position,
                        "record_count": record_count,
                        "reason": if out_of_range { "out_of_range" } else { "already_current" },
                    }),
                );
            }
            let record = history.records.get(position);
            (
                record
                    .map(|record| record.source)
                    .unwrap_or(hifishifter_kernel::state::HistorySource::Human),
                record.and_then(|record| record.detail_label.clone()),
                record.map(|record| record.at_ms),
            )
        };
        if source != hifishifter_kernel::state::HistorySource::Agent
            && !request.allow_human_undo.unwrap_or(false)
        {
            return failure(
                McpErrorCode::HumanEditWouldBeUndone,
                "this history step was created by a human or import, not by an Agent; ask the user and pass allow_human_undo=true only after explicit confirmation",
                json!({
                    "source": source.as_str(),
                    "detail_label": detail_label,
                    "at_ms": at_ms,
                    "allow_human_undo": false,
                    "next_action": "Show this step to the user; retry with allow_human_undo=true only if they explicitly approve."
                }),
            );
        }
        if let Err(error) = crate::editor::commands::dispatch(
            self,
            "history_seek",
            json!({ "position": position }),
        ) {
            return failure(
                McpErrorCode::EditorTaskFailed,
                format!("history seek failed: {error}"),
                json!({ "retryable": false }),
            );
        }
        if self.history.lock_or_recover().position != position {
            return failure(
                McpErrorCode::HistorySnapshotMissing,
                "the requested history state has no materialized snapshot",
                json!({ "target_position": position, "retryable": false }),
            );
        }
        json!({
            "ok": true,
            "surface": "plugin",
            "revision": self.mcp_revision(),
            "action": "jump",
            "position": position,
            "undone_step": {
                "source": source.as_str(),
                "detail_label": detail_label,
                "at_ms": at_ms,
            },
            "history": crate::editor::commands::history_state(self),
        })
    }

    /// Read or update the project-owned stretch settings on the actor thread.
    pub(crate) fn apply_mcp_settings(&self, request: SettingsRequest) -> Value {
        let current = self.mcp_revision();
        if let SettingsChange::SetProjectStretch {
            expected_revision,
            algorithm_override,
            hifigan_mel_stretch_override,
        } = request.change
        {
            if expected_revision != current {
                return revision_conflict(&current);
            }
            let args = json!({
                "stretchAlgorithmOverride": algorithm_override,
                "hifiganMelStretchOverride": hifigan_mel_stretch_override,
            });
            if let Err(error) =
                crate::editor::commands::dispatch(self, "set_project_stretch_settings", args)
            {
                return failure(
                    McpErrorCode::EditorTaskFailed,
                    format!("stretch settings were not applied: {error}"),
                    json!({"retryable": true}),
                );
            }
            self.mark_metadata_dirty();
            self.notify_timeline();
        }
        let meta = match crate::editor::commands::dispatch(self, "get_project_meta", json!({})) {
            Ok(value) => value,
            Err(error) => {
                return failure(
                    McpErrorCode::EditorTaskFailed,
                    format!("project settings are unavailable: {error}"),
                    json!({"retryable": true}),
                )
            }
        };
        let runtime = hifishifter_kernel::time_stretch::current_runtime_stretch_settings();
        json!({
            "ok": true,
            "surface": "plugin",
            "revision": self.mcp_revision(),
            "data": {
                "scope": "project",
                "effective_stretch_algorithm": runtime.effective_algorithm(),
                "effective_hifigan_mel_stretch": runtime.effective_hifigan_mel_stretch(),
                "project": meta,
            },
            "undoable": false,
            "app_preferences": Value::Null,
        })
    }

    /// Non-destructive fenced Agent sections in the plug-in project notebook.
    pub(crate) fn apply_mcp_notebook(&self, request: NotebookRequest) -> Value {
        match request.action {
            NotebookAction::Read => {
                let markdown = self.project.lock_or_recover().notes_markdown.clone();
                json!({
                    "ok": true,
                    "surface": "plugin",
                    "revision": self.mcp_revision(),
                    "markdown": markdown,
                    "byte_len": markdown.len(),
                    "agent_sections": hifishifter_mcp_edit::notebook::list_agent_sections(&markdown),
                })
            }
            NotebookAction::UpsertAgentSection {
                expected_revision,
                section_id,
                title,
                markdown_body,
            } => {
                let current = self.mcp_revision();
                if expected_revision
                    .as_deref()
                    .is_some_and(|expected| expected != current)
                {
                    return revision_conflict(&current);
                }
                let existing = self.project.lock_or_recover().notes_markdown.clone();
                let updated = match hifishifter_mcp_edit::notebook::upsert_fenced_section(
                    &existing,
                    &section_id,
                    &title,
                    &markdown_body,
                ) {
                    Ok(value) => value,
                    Err(error) => return failure_from(error),
                };
                if let Err(error) = crate::editor::notebook::store().set_notes(&updated) {
                    return failure(
                        McpErrorCode::EditorTaskFailed,
                        format!("notebook write failed: {error}"),
                        json!({"retryable": true}),
                    );
                }
                self.project.lock_or_recover().notes_markdown = updated.clone();
                self.mark_metadata_dirty();
                self.notify_timeline();
                json!({
                    "ok": true,
                    "surface": "plugin",
                    "revision": self.mcp_revision(),
                    "section_id": section_id,
                    "byte_len": updated.len(),
                    "agent_sections": hifishifter_mcp_edit::notebook::list_agent_sections(&updated),
                })
            }
            NotebookAction::RemoveAgentSection {
                expected_revision,
                section_id,
            } => {
                let current = self.mcp_revision();
                if expected_revision
                    .as_deref()
                    .is_some_and(|expected| expected != current)
                {
                    return revision_conflict(&current);
                }
                let existing = self.project.lock_or_recover().notes_markdown.clone();
                let (updated, removed) = match hifishifter_mcp_edit::notebook::remove_fenced_section(
                    &existing,
                    &section_id,
                ) {
                    Ok(value) => value,
                    Err(error) => return failure_from(error),
                };
                if removed {
                    if let Err(error) = crate::editor::notebook::store().set_notes(&updated) {
                        return failure(
                            McpErrorCode::EditorTaskFailed,
                            format!("notebook write failed: {error}"),
                            json!({"retryable": true}),
                        );
                    }
                    self.project.lock_or_recover().notes_markdown = updated.clone();
                    self.mark_metadata_dirty();
                    self.notify_timeline();
                }
                json!({
                    "ok": true,
                    "surface": "plugin",
                    "removed": removed,
                    "revision": self.mcp_revision(),
                    "section_id": section_id,
                    "agent_sections": hifishifter_mcp_edit::notebook::list_agent_sections(&updated),
                })
            }
        }
    }

    fn restore_mcp_edit_state(
        &self,
        edits_before: &crate::state_channel::EditState,
        param_history_before: &crate::render::param_history::ParamHistory,
        history_before: &TimelineHistory,
    ) {
        if let Some(document) = self.document() {
            *document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits) = edits_before.clone();
            *document.param_history.lock_or_recover() = param_history_before.clone();
        }
        *self.history.lock_or_recover() = history_before.clone();
    }
}
