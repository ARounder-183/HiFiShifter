//! Core App MCP request executor (`EditorRequest` -> structured JSON response).
//!
//! Operates against [`EditorHost`] so production (the Tauri AppHandle) and
//! headless tests (`HeadlessMcpHost`) share the exact same CAS, scoped-CAS,
//! idempotency ledger, readiness barrier, acoustic preview, and notebook logic.

use super::{
    draft::{self, Draft, Failure},
    export, notebook, path_safety, preview, scope, voicebank, waveform, workspace,
};
use crate::control::{discovery_dir, AuditEntry, LedgerRecord, McpControl, LEDGER_TTL};
use crate::host::EditorHost;
use hifishifter_kernel::{
    editor::params,
    state::{HistoryOp, TimelineState},
};
use hifishifter_mcp::*;
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

fn app_preferences(state: &dyn EditorHost, control: &McpControl) -> Value {
    let ui = state.ui_settings();
    json!({
        "mcp": {
            "token_enabled": control.token_enabled(),
            "start_on_launch": control.start_on_launch(),
            "preferred_port": control.preferred_port(),
            "permissions": control.permissions_value(),
        },
        "ui": {
            "auto_crossfade": ui.auto_crossfade,
            "split_transition_enabled": ui.split_transition_enabled,
            "split_transition_mode": ui.split_transition_mode,
            "split_transition_duration_sec": ui.split_transition_duration_sec,
            "split_transition_duration_percent": ui.split_transition_duration_percent,
            "split_transition_curve": ui.split_transition_curve,
            "lock_param_lines": ui.lock_param_lines,
            "save_undo_history_by_default": ui.save_undo_history_by_default,
            "ripple_enabled": ui.ripple_enabled,
            "ripple_mode": ui.ripple_mode,
        }
    })
}

fn settings(state: &dyn EditorHost) -> Value {
    let runtime = hifishifter_kernel::time_stretch::current_runtime_stretch_settings();
    let silence_detect =
        serde_json::to_value(&state.ui_settings().silence_detect_options).unwrap_or(Value::Null);
    json!({
        "scope": "project/app",
        "effective_stretch_algorithm": runtime.effective_algorithm(),
        "effective_hifigan_mel_stretch": runtime.effective_hifigan_mel_stretch(),
        "silence_detect": silence_detect,
        "project": state.project_meta_payload()
    })
}

pub fn stamp_from_parts(
    instance: &str,
    timeline_version: u64,
    param_curve_revision: u64,
    fingerprint: u64,
    project_settings: &Value,
) -> String {
    let config = blake3::hash(project_settings.to_string().as_bytes());
    format!(
        "{instance}:{timeline_version}:{param_curve_revision}:{fingerprint:016x}:{}",
        &config.to_hex()[..16]
    )
}

pub fn stamp(state: &dyn EditorHost, tl: &TimelineState, instance: &str) -> String {
    if let Some(revision) = state.content_revision(tl) {
        return revision;
    }
    stamp_from_parts(
        instance,
        state.timeline_version(),
        state.param_curve_revision(),
        hifishifter_kernel::state::timeline_edit_fingerprint(tl),
        &settings(state),
    )
}

pub fn current_revision(state: &dyn EditorHost, instance: &str) -> String {
    let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
    stamp(state, &tl, instance)
}

/// Clone the timeline and compute its revision under the same lock. Every
/// preview/compare/export flow that claims to render a snapshot must use this
/// one source; no later step may re-read the live timeline.
pub fn snapshot_and_stamp(state: &dyn EditorHost, instance: &str) -> (TimelineState, String) {
    let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
    let snapshot = tl.clone();
    let revision = stamp(state, &tl, instance);
    (snapshot, revision)
}

fn conflict() -> Failure {
    Failure::new(
        McpErrorCode::RevisionConflict.as_str(),
        "The project changed. Read current context and retry with a new idempotency key.",
    )
}

fn encode<T: serde::Serialize>(value: T) -> Result<Value, Failure> {
    serde_json::to_value(value)
        .map_err(|e| Failure::new(McpErrorCode::SerializationFailed.as_str(), e.to_string()))
}

fn resolved_created_id(created: &Value, id: &str) -> String {
    created
        .get(id)
        .and_then(Value::as_str)
        .unwrap_or(id)
        .to_owned()
}

/// Read requested playback rates back from the candidate timeline before the
/// batch is committed. This makes a native clamp visible in the same receipt
/// instead of leaving plan/readback reconciliation to the client.
fn playback_rate_receipts(
    timeline: &TimelineState,
    created: &Value,
    operations: &[Operation],
) -> Vec<Value> {
    let mut receipts = Vec::new();
    for operation in operations {
        let (requested, clip_id, fallback_track) = match operation {
            Operation::ImportClip {
                client_id,
                track_id,
                playback_rate: Some(requested),
                ..
            } => (
                *requested,
                resolved_created_id(created, client_id),
                track_id.as_str(),
            ),
            Operation::ImportCandidateTakes {
                client_id,
                track_id,
                candidates,
                ..
            } => {
                let Some(requested) = candidates
                    .iter()
                    .find_map(|candidate| candidate.playback_rate)
                else {
                    continue;
                };
                (
                    requested,
                    resolved_created_id(created, client_id),
                    track_id.as_str(),
                )
            }
            Operation::PatchClip {
                clip_id,
                patch:
                    ClipPatch {
                        playback_rate: Some(requested),
                        ..
                    },
            } => (*requested, resolved_created_id(created, clip_id), ""),
            _ => continue,
        };
        let clip = timeline.clips.iter().find(|clip| clip.id == clip_id);
        receipts.push(draft::rate_receipt(
            requested,
            clip,
            &clip_id,
            fallback_track,
        ));
    }
    receipts
}

const CLIP_PROJECTION_FIELDS: &[&str] = &[
    "id",
    "group_id",
    "track_id",
    "name",
    "start_sec",
    "length_sec",
    "color",
    "takes",
    "active_take_id",
    "source_path",
    "source_path_relative",
    "duration_sec",
    "duration_frames",
    "source_sample_rate",
    "waveform_preview",
    "pitch_range",
    "gain",
    "clip_gain",
    "muted",
    "source_start_sec",
    "source_end_sec",
    "playback_rate",
    "clip_playback_rate",
    "reversed",
    "channel_mode",
    "source_channels",
    "loop_enabled",
    "snap_offset_sec",
    "fade_in_sec",
    "fade_out_sec",
    "fade_in_shape",
    "fade_out_shape",
    "fade_in_dir",
    "fade_out_dir",
    "auto_fade_in_sec",
    "auto_fade_out_sec",
    "waveform_preview_file",
    "waveform_preview_url",
    "waveform_preview_json_file",
    "waveform_preview_json_url",
    "waveform_preview_summary",
    "formant_morph",
    "midi_note_count",
    "midi_note_data",
    "midi_fill_gaps",
    "midi_content_kind",
    "midi_pitch_source",
    "midi_pitch_reference",
    "midi_take_note_count",
    "midi_take_length_sec",
    "midi_take_content_hash",
    "midi_preview_enabled",
    "midi_preview_gain_db",
    "midi_source_path",
];

fn query_target_root(snapshot: &TimelineState, q: &QueryRequest) -> Option<String> {
    let candidate = q.root_track_id.as_deref().or(q.track_id.as_deref())?;
    snapshot
        .resolve_root_track_id(candidate)
        .filter(|root| snapshot.tracks.iter().any(|track| track.id == *root))
}

fn query_contract_failure(
    snapshot: &TimelineState,
    q: &QueryRequest,
    missing: &[&str],
    param: Option<&str>,
    note: &str,
) -> Failure {
    let kind = q.kind.as_str();
    let target_root = query_target_root(snapshot, q);
    let track_placeholder = target_root
        .clone()
        .unwrap_or_else(|| "<root_track_id>".into());
    let example = match q.kind {
        QueryKind::Curve => json!({
            "kind": "curve",
            "track_id": track_placeholder,
            "param": param.unwrap_or("pitch"),
            "start_frame": 0,
            "frame_count": 100
        }),
        QueryKind::Static => json!({
            "kind": "static",
            "track_id": track_placeholder,
            "param": param.unwrap_or("<param from hfs_get_edit_capabilities>")
        }),
        QueryKind::ParamBlocks => json!({
            "kind": "param_blocks",
            "track_id": track_placeholder
        }),
        QueryKind::Phrases => json!({
            "kind": "phrases",
            "library_id": "<library_id from hfs_voicebank_open>",
            "phrase_ids": ["line01"],
            "root_track_id": track_placeholder
        }),
        QueryKind::MidiTake | QueryKind::MidiNotes | QueryKind::MidiExpression => json!({
            "kind": kind,
            "clip_id": "<clip_id from hfs_query(kind=clips)>",
            "offset": 0,
            "limit": 100
        }),
        QueryKind::MidiFile => json!({
            "kind": "midi_file",
            "path": "<absolute .mid path inside an authorized file root>"
        }),
        _ => json!({ "kind": kind }),
    };
    let message = match q.kind {
        QueryKind::MidiTake | QueryKind::MidiNotes | QueryKind::MidiExpression => format!(
            "kind={kind} is missing required field(s): {}; pass clip_id from hfs_query(kind=clips), optional take_id, and optional offset/limit",
            missing.join(", ")
        ),
        QueryKind::MidiFile => format!(
            "kind=midi_file is missing required field(s): {}; pass path to an absolute .mid/.midi file inside an authorized file root",
            missing.join(", ")
        ),
        QueryKind::Phrases => format!(
            "kind=phrases is missing required field(s): {}; pass library_id from hfs_voicebank_open, optional phrase_ids and root_track_id",
            missing.join(", ")
        ),
        _ => format!(
            "kind={kind} is missing required field(s): {}; pass track_id (or root_track_id as an alias for a root track); target root track: {}",
            missing.join(", "),
            target_root
                .as_deref()
                .unwrap_or("<not provided / not resolvable>")
        ),
    };
    Failure::new("INVALID_ARGUMENT", message).with_details(json!({
        "kind": kind,
        "missing_fields": missing,
        "target_root_track_id": target_root,
        "provided_root_track_id": q.root_track_id,
        "provided_track_id": q.track_id,
        "example": example,
        "note": note,
        "retryable": false,
        "next_action": "Copy details.example, replace the placeholders, and call hfs_query again.",
    }))
}

/// Validate optional `kind`-specific fields at the MCP boundary, returning
/// actionable details instead of a bare "track_id required" message.
fn check_id_array_budget(field: &str, ids: &[String]) -> Result<(), Failure> {
    if ids.len() > MAX_ID_ARRAY_ITEMS {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            format!(
                "{field} count {} exceeds the {MAX_ID_ARRAY_ITEMS} item budget",
                ids.len()
            ),
        )
        .with_details(json!({
            "reason": "id_array_budget_exceeded",
            "field": field,
            "requested": ids.len(),
            "limit": MAX_ID_ARRAY_ITEMS
        })));
    }
    Ok(())
}

fn dedupe_preserving_order(ids: &mut Vec<String>) {
    let mut seen = HashSet::new();
    ids.retain(|id| seen.insert(id.clone()));
}

fn validate_query_request(snapshot: &TimelineState, q: &QueryRequest) -> Result<(), Failure> {
    if let Some(ids) = &q.phrase_ids {
        check_id_array_budget("phrase_ids", ids)?;
    }
    if q.fields.is_some() && !matches!(&q.kind, QueryKind::Clips) {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "fields projection is only supported for hfs_query(kind=clips)",
        )
        .with_details(json!({
            "kind": q.kind.as_str(),
            "field": "fields",
            "reason": "unsupported_for_kind",
            "example": { "kind": "clips", "include_waveform": false, "fields": ["id", "source_start_sec", "source_end_sec", "takes", "gain", "fade_in_sec", "fade_out_sec"] }
        })));
    }
    if q.include_waveform.is_some() && !matches!(&q.kind, QueryKind::Clips) {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "include_waveform is only supported for hfs_query(kind=clips)",
        )
        .with_details(json!({
            "kind": q.kind.as_str(),
            "field": "include_waveform",
            "reason": "unsupported_for_kind"
        })));
    }
    match q.kind {
        QueryKind::Curve => {
            let mut missing = Vec::new();
            if q.track_id
                .as_deref()
                .or(q.root_track_id.as_deref())
                .is_none_or(str::is_empty)
            {
                missing.push("track_id");
            }
            if q.param.as_deref().is_none_or(str::is_empty) {
                missing.push("param");
            }
            if !missing.is_empty() {
                return Err(query_contract_failure(
                    snapshot,
                    q,
                    &missing,
                    q.param.as_deref(),
                    "hfs_query(kind=curve) takes track_id (canonical) or root_track_id (alias for a root track), plus param. Call hfs_get_edit_capabilities first; check data.edited, data.analysis_pending and data.compose_enabled.",
                ));
            }
        }
        QueryKind::Static => {
            let mut missing = Vec::new();
            if q.track_id
                .as_deref()
                .or(q.root_track_id.as_deref())
                .is_none_or(str::is_empty)
            {
                missing.push("track_id");
            }
            if q.param.as_deref().is_none_or(str::is_empty) {
                missing.push("param");
            }
            if !missing.is_empty() {
                return Err(query_contract_failure(
                    snapshot,
                    q,
                    &missing,
                    q.param.as_deref(),
                    "hfs_query(kind=static) requires track_id and param from hfs_get_edit_capabilities.",
                ));
            }
        }
        QueryKind::ParamBlocks => {
            if q.track_id
                .as_deref()
                .or(q.root_track_id.as_deref())
                .is_none_or(str::is_empty)
            {
                return Err(query_contract_failure(
                    snapshot,
                    q,
                    &["track_id"],
                    None,
                    "hfs_query(kind=param_blocks) takes track_id (root or child); read layout before editing.",
                ));
            }
        }
        QueryKind::MidiTake | QueryKind::MidiNotes | QueryKind::MidiExpression => {
            if q.clip_id.as_deref().is_none_or(str::is_empty) {
                return Err(query_contract_failure(
                    snapshot,
                    q,
                    &["clip_id"],
                    None,
                    "hfs_query(kind=midi_take|midi_notes|midi_expression) requires clip_id; \
                     pass take_id to address a non-active take, or omit it for the active take. \
                     Read content_hash from midi_take / midi_notes before editing.",
                ));
            }
        }
        QueryKind::Phrases => {
            if q.library_id.as_deref().is_none_or(str::is_empty) {
                return Err(query_contract_failure(
                    snapshot,
                    q,
                    &["library_id"],
                    None,
                    "Open the voicebank first; kind=phrases uses library_id, while root_track_id only selects the F0/Compose root.",
                ));
            }
        }
        QueryKind::MidiFile => {
            if q.path.as_deref().is_none_or(|path| path.trim().is_empty()) {
                return Err(query_contract_failure(
                    snapshot,
                    q,
                    &["path"],
                    None,
                    "hfs_query(kind=midi_file) requires an absolute path to a local .mid/.midi file inside a user-authorized file root. It returns a summary only; import it with hfs_edit import_midi_take.",
                ));
            }
        }
        QueryKind::Clips => {
            if let Some(fields) = &q.fields {
                if fields.is_empty() || fields.len() > 128 {
                    return Err(Failure::new(
                        "INVALID_ARGUMENT",
                        "fields must contain 1..128 clip field names",
                    )
                    .with_details(json!({
                        "kind": "clips",
                        "field": "fields",
                        "available_fields": CLIP_PROJECTION_FIELDS,
                    })));
                }
                let unknown: Vec<&str> = fields
                    .iter()
                    .filter(|field| !CLIP_PROJECTION_FIELDS.contains(&field.as_str()))
                    .map(String::as_str)
                    .collect();
                if !unknown.is_empty() {
                    return Err(Failure::new(
                        "INVALID_ARGUMENT",
                        format!(
                            "unknown clip projection field(s): {}; available fields are listed in details.available_fields",
                            unknown.join(", ")
                        ),
                    )
                    .with_details(json!({
                        "kind": "clips",
                        "unknown_fields": unknown,
                        "available_fields": CLIP_PROJECTION_FIELDS,
                        "example": {
                            "kind": "clips",
                            "include_waveform": false,
                            "fields": ["id", "source_path", "source_start_sec", "source_end_sec", "fade_in_sec", "fade_out_sec", "takes", "gain", "playback_rate"]
                        }
                    })));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Runtime MIDI contract returned by hfs_get_edit_capabilities. Kept as a
/// separate value so the outer capabilities json! macro stays within the
/// default macro recursion limit.
fn midi_contract_documentation() -> Value {
    json!({

                    "time_domain": "take_source_seconds",
                    "notes": "Note/expression times are seconds inside the take source content, not project seconds. clip.start_sec is placement; clip.length_sec is the item rectangle. set_length changes MIDI content length (loop period), not clip.length_sec — use patch_clip to resize the clip. MIDI is data only: audition monitoring is not part of hfs_render_preview / export.",
                    "query_kinds": ["midi_take", "midi_notes", "midi_expression", "midi_file"],
                    "query_fields": {"clip_id": "required", "take_id": "optional; omit for active take", "offset": "page offset", "limit": "page size, default 100, max 500"},
                    "midi_file_query": {"kind": "midi_file", "path": "required absolute .mid/.midi path inside a user-authorized file root", "returns": "file size, track summaries, note count, duration, tempo/time-signature/key counts and a bounded tempo preview; note arrays are never inlined"},
                    "content_hash_cas": "Read data.content_hash from midi_take / midi_notes / midi_expression. edit_midi_take and set_midi_pitch_source require expected_content_hash; a stale value returns MIDI_CONTENT_CONFLICT without mutation.",
                    "edit_operations": ["create_midi_clip", "edit_midi_take", "set_midi_pitch_source", "quantize_midi_take", "transpose_midi_take", "legato_midi_take", "import_midi_take", "replace_midi_take", "set_midi_preview", "attach_midi_pitch_source", "bake_midi_pitch_source"],
                    "edit_midi_take_op_kinds": ["insert_notes", "remove_notes", "update_notes", "replace_notes", "set_expression", "set_length", "set_name"],
                    "transform_ops": {"quantize_midi_take": "grid_sec, target=start|end|both, strength=0..1 (default 1), optional selection indices", "transpose_midi_take": "semitones (integer chromatic steps), optional selection", "legato_midi_take": "mode={type:next_note|next_note_overlap(with overlap_sec)|fixed_length(with length_sec)}, optional selection"},
                    "indices": "remove_notes/update_notes indices refer to the same normalized note snapshot that produced expected_content_hash. index is the global index shown by hfs_query(kind=midi_notes), not the page offset. update_notes replaces the complete note; replace_notes is mutually exclusive with insert/remove/update notes. New notes are normalized and sorted after each patch.",
                    "defaults": {"clip_name": "MIDI", "pitch_source_enabled_by_create": "presence of pitch_source", "take_id_omitted": "active take"},
                    "file_workflow": {
                        "import": "import_midi_take: client_id, path, track_id, start_sec and the REQUIRED explicit as_pitch_source boolean (false = data only); optional track_indices, merge_tracks (default true), note_bpm_mode (midi|project|specified), specified_bpm, close_leading_gap, name. Returns created_clip_ids and a midi_receipt per operation. Files must live in an authorized file root.",
                        "replace": "replace_midi_take: clip_id, optional take_id, expected_content_hash and path; optional track_indices, merge_tracks, note_bpm_mode, specified_bpm, close_leading_gap, name. Keeps the target take's pitch_source and preview settings; a stale hash returns MIDI_CONTENT_CONFLICT and writes nothing.",
                        "export": "hfs_export_midi: clip_id, optional take_id, note_indices (global note indices), expected_revision, output_path (.mid/.midi inside an authorized file root), overwrite. Writes atomically and returns bytes_written, sha256, note_count, start_sec, end_sec, snapshot_revision; never edits the project or undo history."
                    },
                    "pitch_midi_export": {
                        "tools": ["hfs_preview_pitch_midi_export", "hfs_export_pitch_midi"],
                        "note": "Exports edited pitch curves (parameter frames), NOT MIDI takes: use hfs_export_midi for a MIDI take. Both tools are read-only. tracks entries are the same shape as the App export dialog (track_id, root_track_id, optional name, start_sec, end_sec, optional clip_id); audio coverage and GAME windows are derived from the timeline snapshot.",
                        "preview": "hfs_preview_pitch_midi_export: tracks[] only. Returns total/audio_covered/audio_uncovered seconds, game_window_count, game_unit_count, legacy_unit_count and per-track coverage without reading audio or running inference.",
                        "export": "hfs_export_pitch_midi: tracks[], output_path (.mid/.midi inside an authorized root), optional segmentation_mode (auto default | legacy), export_slides_as_pitch_bend (default false), move_export_region_to_start (default false), overwrite, expected_revision. Returns note_count, game_note_count, legacy_note_count, game_window_count, fallback_range_count, warnings, bytes_written, sha256, snapshot_revision. Read-only: never edits the project, undo history or dirty state.",
                        "warnings": ["GAME_MODEL_UNAVAILABLE", "GAME_ANALYSIS_FAILED", "GAME_EMPTY_SEGMENTATION", "GAME_SKIPPED_PITCH_SOURCE", "GAME_PITCH_RANGE_CLAMPED"]
                    },
                    "preview_and_pitch_source": {
                        "set_midi_preview": "clip_id, enabled, optional take_id, gain_db, timbre (triangle|saw|soft_sine), polyphony, channels; affects GUI audition only, never rendered WAV output",
                        "attach_midi_pitch_source": "clip_id (target audio clip), source_clip_id (MIDI take with pitch_source.enabled), optional take_id, options {channels, flatten, fill_gaps}; one undo step",
                        "bake_midi_pitch_source": "source_clip_id, optional take_id, expected_content_hash, target (same_track|new_track_above|new_track_below), name; creates a new clip/track and returns created_clip_ids/created_track_ids in its receipt"
                    },
                    "budgets": {
                        "ops_per_edit_midi_take": MIDI_MAX_OPS_PER_EDIT,
                        "notes_per_hfs_edit_batch": MIDI_MAX_NOTES_PER_EDIT,
                        "expression_events_per_hfs_edit_batch": MIDI_MAX_EXPRESSION_EVENTS_PER_EDIT,
                        "expression_json_bytes_per_hfs_edit_batch": MIDI_MAX_EXPRESSION_BYTES_PER_EDIT,
                        "notes_per_midi_file": MAX_MIDI_NOTES_PER_FILE,
                        "expression_events_per_midi_file": MAX_MIDI_EXPRESSION_PER_FILE,
                        "tracks_per_midi_file": MAX_MIDI_TRACKS,
                        "midi_file_bytes": MAX_MIDI_FILE_BYTES,
                        "query_limit_default": 100,
                        "query_limit_max": 500
                    },
                    "pitch_source": {
                        "enabled": "optional bool; toggling keeps options and notes",
                        "options": {"channels": "u16 bit mask; bit i = channel i; 0xFFFF = all", "flatten": "highest|lowest", "fill_gaps": "bool"},
                        "keep_indices": "optional normalized note index list; notes not listed are muted (content_hash changes); out-of-range rejects"
                    },
                    "clips_query": "hfs_query(kind=clips) strips inline midi_note_data and midi_take_note_data; use midi_notes / midi_expression for paged note- or event-level reads.",
                    "example_create": {"kind": "create_midi_clip", "client_id": "lead-midi", "track_id": "<track_id>", "start_sec": 0.0, "length_sec": 4.0, "name": "Lead", "notes": [{"start_sec": 0.0, "end_sec": 0.5, "note": 60.0, "velocity": 100, "channel": 0}]},
                    "example_edit": {"kind": "edit_midi_take", "clip_id": "<clip_id>", "expected_content_hash": "<content_hash>", "ops": [{"kind": "insert_notes", "notes": [{"start_sec": 1.0, "end_sec": 1.5, "note": 62.0, "velocity": 100, "channel": 0}]}]}
    })
}

/// The `query_contracts` block of `hfs_get_edit_capabilities`, shared with
/// `hifs describe --query-kind` so both stay on one source of truth.
pub fn query_contracts_documentation() -> Value {
    json!({
        "beat_position":{"example":{"kind":"beat_position","project_start_sec":2.0,"project_end_sec":2.5},"notes":"1-based bar/beat and zero-based fractional beat; duration in quarter_notes and whole_notes"},
        "curve": {
            "required_fields": ["track_id", "param"],
            "optional_fields": ["start_frame", "frame_count"],
            "field_notes": {
                "track_id": "Root or child track ID (canonical).",
                "param": "Parameter ID from hfs_get_edit_capabilities for this track.",
                "root_track_id": "Accepted as an alias for track_id when track_id is omitted (root tracks only). hfs_wait_ready uses the same spelling."
            },
            "accepted_aliases": { "root_track_id": "track_id" },
            "example": {
                "kind": "curve",
                "track_id": "<root_track_id>",
                "param": "pitch",
                "start_frame": 0,
                "frame_count": 100
            },
            "always_present_response_fields": ["orig", "edit", "edited", "analysis_pending", "compose_enabled", "empty_reason"],
            "notes": "Check hfs_get_edit_capabilities.parameters[].writable/disabled_reason before writing. compose_disabled does not remove the edited key: it is always an empty array. When track_id is omitted, root_track_id is used as the track alias."
        },
        "static": {
            "required_fields": ["track_id", "param"],
            "accepted_aliases": { "root_track_id": "track_id" },
            "example": { "kind": "static", "track_id": "<track_id>", "param": "<static param from capabilities>" }
        },
        "param_blocks": {
            "required_fields": ["track_id"],
            "accepted_aliases": { "root_track_id": "track_id" },
            "example": { "kind": "param_blocks", "track_id": "<root_or_child_track_id>" }
        },
        "phrases": {
            "required_fields": ["library_id"],
            "optional_fields": ["phrase_ids", "root_track_id", "reference_track_id", "project_start_sec", "project_end_sec"],
            "example": {
                "kind": "phrases",
                "library_id": "<library_id>",
                "phrase_ids": ["line01"],
                "root_track_id": "<root_track_id>"
            },
            "notes": "root_track_id selects the F0/Compose root for phrase checks; other kinds also accept it as a track_id alias."
        },
        "clips_projection": {
            "optional_fields": ["include_waveform", "fields"],
            "example": {
                "kind": "clips",
                "fields": ["id", "source_path", "source_start_sec", "source_end_sec", "takes", "gain", "fade_in_sec", "fade_out_sec", "playback_rate"]
            },
            "notes": "By default waveform_preview is NOT inlined: each clip with a cached waveform gets waveform_preview_file (local SVG path), waveform_preview_json_file, a file:// url and waveform_preview_summary. Pass include_waveform=true to opt in to the legacy inline float array (large). fields always retains id and returns only id plus requested clip keys. MIDI note arrays are always stripped from clip listings (use kind=midi_notes/midi_expression)."
        },
        "midi_take": {
            "required_fields": ["clip_id"],
            "optional_fields": ["take_id"],
            "example": {"kind": "midi_take", "clip_id": "<clip_id>", "take_id": "<optional_take_id>"},
            "notes": "Returns MIDI take metadata, counts, content_hash, pitch_source rules/target, preview settings and expression_round_trip. Notes/expression arrays are never inlined here; page them with kind=midi_notes / midi_expression."
        },
        "midi_notes": {
            "required_fields": ["clip_id"],
            "optional_fields": ["take_id", "offset", "limit"],
            "example": {"kind": "midi_notes", "clip_id": "<clip_id>", "offset": 0, "limit": 100},
            "notes": "Paged normalized notes: each entry carries its global index in the take snapshot (the same index used by edit_midi_take remove_notes/update_notes and set_midi_pitch_source keep_indices). total/returned/has_more and content_hash are always present."
        },
        "midi_expression": {
            "required_fields": ["clip_id"],
            "optional_fields": ["take_id", "offset", "limit"],
            "example": {"kind": "midi_expression", "clip_id": "<clip_id>", "offset": 0, "limit": 100},
            "notes": "Paged CC / pitch-bend / program-change / aftertouch / SysEx / meta / raw expression events. Use the returned content_hash before a whole-table set_expression edit."
        },
        "midi_file": {
            "required_fields": ["path"],
            "example": {"kind": "midi_file", "path": "<absolute .mid/.midi path inside an authorized file root>"},
            "notes": "Read-only Standard MIDI File summary: file size, track summaries with per-track note counts/min/max note/length, total note count, duration, tempo/time-signature/key counts and a bounded tempo preview. It never inlines note arrays. The path must resolve inside a user-authorized MCP file root (or the App-private MCP root); outside paths return MCP_PATH_NOT_ALLOWED. File, track, note and expression-event budgets return MCP_RESOURCE_LIMIT with details.reason=midi_budget_exceeded. Import the file with hfs_edit import_midi_take."
        }
    })
}

fn wait_contracts_documentation() -> Value {
    json!({
        "common": {
            "required_fields": ["targets"],
            "optional_fields": ["track_ids", "clip_ids", "root_track_id", "trigger_analysis", "timeout_ms", "library_id", "phrase_ids", "project_start_sec", "project_end_sec", "reference_track_id"],
            "response_fields": ["ok", "ready", "timed_out", "elapsed_ms", "revision", "status"],
            "notes": "hfs_wait_ready does not take expected_revision. Call it after reading the desired revision inside the same edit workflow; phrase targets use root_track_id, clip_render/pitch_analysis also accept track_ids."
        },
        "clip_render": {
            "optional_fields": ["track_ids", "clip_ids", "timeout_ms"],
            "example": { "targets": ["clip_render"], "track_ids": ["<root_track_id>"], "timeout_ms": 8000 },
            "notes": "status.clip_render lists ready_clips/pending_clips/failed_clips and auto_background_render. timed_out with pending clips means the background render has not completed; check failed_clips separately."
        },
        "pitch_analysis": {
            "root_track_field": "root_track_id",
            "example": { "targets": ["pitch_analysis"], "root_track_id": "<root_track_id>", "timeout_ms": 8000 }
        },
        "phrases": {
            "required_fields": ["library_id", "phrase_ids"],
            "optional_fields": ["root_track_id", "reference_track_id", "project_start_sec", "project_end_sec"],
            "example": { "targets": ["clip_render"], "library_id": "<library_id>", "phrase_ids": ["line01"], "root_track_id": "<root_track_id>", "timeout_ms": 8000 }
        }
    })
}

pub fn execute_with_host(host: &dyn EditorHost, request: EditorRequest) -> Value {
    execute_with_host_cancel(host, None, request)
}

pub fn execute_with_host_cancel(
    host: &dyn EditorHost,
    cancel: Option<Arc<AtomicBool>>,
    request: EditorRequest,
) -> Value {
    match block_on(run(host, cancel.as_ref(), request)) {
        Ok(value) => value,
        Err(error) => error.value(),
    }
}

/// Async entry used for `hfs_wait_ready`, whose polling loop awaits a Tokio
/// timer instead of parking a blocking worker thread.
pub async fn execute_request_async(
    host: &dyn EditorHost,
    cancel: Option<Arc<AtomicBool>>,
    request: EditorRequest,
) -> Value {
    match run(host, cancel.as_ref(), request).await {
        Ok(value) => value,
        Err(error) => error.value(),
    }
}

/// Minimal single-future executor for the synchronous API surface (tests and
/// non-wait spawn_blocking callers). Production wait requests use the async
/// entry above and a real Tokio timer.
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::task::{Context as TaskContext, Poll, Wake, Waker};
    struct ThreadWaker(std::thread::Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut context = TaskContext::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => std::thread::park(),
        }
    }
}

/// Sleep helper for the wait barrier. Inside a Tokio runtime this is a true
/// async timer; the synchronous test/legacy path falls back to a thread sleep.
async fn wait_sleep(ms: u64) {
    if tokio::runtime::Handle::try_current().is_ok() {
        tokio::time::sleep(Duration::from_millis(ms)).await;
    } else {
        std::thread::sleep(Duration::from_millis(ms));
    }
}

fn view_request_is_write(view: &ViewRequest) -> bool {
    view.selected_track_id.is_some()
        || view.selected_clip_id.is_some()
        || view.active_param.is_some()
        || view.reference_root_track_ids.is_some()
        || view.tool_mode.is_some()
        || view.focus_start_sec.is_some()
        || view.focus_end_sec.is_some()
        || view.seek_playhead.is_some()
}

/// Enforce the user's explicit MCP permission switches before any handler can
/// validate inputs, mutate state, or write files. Read-only requests are always
/// allowed; edits require `edit_project`, while selection/transport changes
/// require `control_ui`.
fn permission_gate(control: &McpControl, request: &EditorRequest) -> Result<(), Failure> {
    let permissions = control.permissions_snapshot();
    let requires_edit = match request {
        EditorRequest::Edit(_) | EditorRequest::History(_) => true,
        EditorRequest::Notebook(request) => !matches!(request.action, NotebookAction::Read),
        EditorRequest::Settings(request) => !matches!(request.change, SettingsChange::Read),
        EditorRequest::VoicebankReview(request) => {
            request.patch.is_some() || request.audit.is_some()
        }
        EditorRequest::Project(request) => !matches!(request.action, ProjectAction::Status),
        _ => false,
    };
    if requires_edit && !permissions.edit_project {
        return Err(Failure::new(
            McpErrorCode::McpReadOnly.as_str(),
            format!(
                "{} is blocked because the MCP connection is read-only; enable 'Allow editing the project' in Options > Agent MCP",
                request.tool_name()
            ),
        )
        .with_details(json!({
            "permission": "edit_project",
            "tool": request.tool_name(),
            "read_only": true,
            "retryable": false,
            "current_permissions": control.permissions_value(),
            "next_action": "Ask the user to enable 'Allow editing the project' under Options > Agent MCP, then retry with a fresh revision."
        })));
    }
    let requires_ui = match request {
        EditorRequest::Transport(_) => true,
        EditorRequest::View(view) => view_request_is_write(view),
        _ => false,
    };
    if requires_ui && !permissions.control_ui {
        return Err(Failure::new(
            McpErrorCode::McpUiControlDisabled.as_str(),
            format!(
                "{} is blocked because UI control is disabled; enable 'Allow controlling playback/selection' in Options > Agent MCP",
                request.tool_name()
            ),
        )
        .with_details(json!({
            "permission": "control_ui",
            "tool": request.tool_name(),
            "retryable": false,
            "current_permissions": control.permissions_value(),
            "next_action": "Ask the user to enable 'Allow controlling playback/selection' under Options > Agent MCP, then retry."
        })));
    }
    Ok(())
}

fn cancelled() -> Failure {
    Failure::new(
        McpErrorCode::McpCancelled.as_str(),
        "the MCP request was cancelled before it could commit",
    )
}

fn capability_unavailable_failure(tool: &str) -> Failure {
    Failure::new(
        McpErrorCode::McpHostCapabilityUnavailable.as_str(),
        format!("{tool} is not available on the headless surface"),
    )
    .with_details(json!({
        "surface": "headless",
        "capability": tool,
        "next_action": "Use a GUI App MCP connection for view/transport operations."
    }))
}

fn check_cancelled(cancel: Option<&Arc<AtomicBool>>) -> Result<(), Failure> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        Err(cancelled())
    } else {
        Ok(())
    }
}

pub async fn run(
    host: &dyn EditorHost,
    cancel: Option<&Arc<AtomicBool>>,
    request: EditorRequest,
) -> Result<Value, Failure> {
    let state = host;
    let control = host.control();
    let session = control.session(host.session_id());
    let instance = &control.instance_id;
    permission_gate(control, &request)?;

    if !host.has_gui_view() {
        match &request {
            EditorRequest::View(_) => {
                return Err(capability_unavailable_failure("hfs_editor_view"));
            }
            EditorRequest::Transport(_) => {
                return Err(capability_unavailable_failure("hfs_transport"));
            }
            _ => {}
        }
    }

    match request {
        EditorRequest::Context => {
            let (revision, scopes) = {
                let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
                (
                    stamp(state, &tl, instance),
                    scope::compute_scope_revisions(state, &tl, instance),
                )
            };
            let seen = control
                .view_revision
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let is_headless = state.surface() == hifishifter_mcp::McpSurface::Headless;
            let target = if is_headless {
                json!({
                    "target_id": "headless:active",
                    "name": "HiFiShifter headless project",
                    "kind": "headless-project",
                    "view_attached": false,
                    "is_bound": true
                })
            } else {
                json!({
                    "target_id": "app",
                    "name": "HiFiShifter App — current project",
                    "kind": "app-project",
                    "view_attached": true,
                    "is_bound": true
                })
            };
            let history = state.history_state_json();
            let history_context = json!({
                "position": history.get("position").cloned().unwrap_or(Value::Null),
                "undo_depth": history.get("undoDepth").cloned().unwrap_or(Value::Null),
                "redo_depth": history.get("redoDepth").cloned().unwrap_or(Value::Null),
                "can_undo_agent": history.get("canUndoAgent").cloned().unwrap_or(json!(false)),
                "can_redo_agent": history.get("canRedoAgent").cloned().unwrap_or(json!(false)),
                "scope": "session",
                "session_id": session.id,
            });
            let mut context_value = json!({
                "ok": true,
                "instance_id": instance,
                "surface": if is_headless { "headless" } else { "app" },
                "target": target,
                "session_id": session.id,
                "session": control.session_meta(&session),
                "permissions": control.permissions_value(),
                "activity": control.activity_snapshot(),
                "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
                "guide_root": host.guide_root(),
                "guide_topics": hifishifter_mcp::guide::guide_topics(),
                "revision": revision,
                "scope_revisions": scopes.to_json(),
                "gui_revision": seen,
                "view_sync_pending": seen.as_ref() != Some(&revision),
                "settings": settings(state),
                "app_preferences": app_preferences(state, control),
                "frame_period_ms": 5.0,
                "algorithm_status": state.onnx_status(),
                "discovery_dir": discovery_dir().map(|p| path_safety::path_string(&p)),
                "workspace": workspace::status(control, &session),
                "preview_transport": "local_wav_files_only",
                "history": history_context,
                "next_actions": [
                    "hfs_get_edit_capabilities",
                    "hfs_query",
                    "hfs_edit",
                    "hfs_wait_ready",
                    "hfs_render_preview",
                    "hfs_notebook"
                ]
            });
            if let Some(headless) = state.headless_context() {
                context_value["headless"] = headless;
            }
            Ok(context_value)
        }
        EditorRequest::Workspace(request) => workspace::execute(control, &session, &request),
        EditorRequest::Capabilities(target) => {
            let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
            let scopes = scope::compute_scope_revisions(state, &tl, instance);
            let tracks: Vec<_> = tl
                .tracks
                .iter()
                .filter(|t| target.track_id.as_ref().is_none_or(|id| *id == t.id))
                .collect();
            if target.track_id.is_some() && tracks.is_empty() {
                return Err(Failure::new(
                    McpErrorCode::TrackNotFound.as_str(),
                    "unknown target track",
                ));
            }
            let mut entries = Vec::new();
            for track in tracks {
                let root = tl.resolve_root_track_id(&track.id).ok_or_else(|| {
                    Failure::new(McpErrorCode::InvalidHierarchy.as_str(), "invalid root")
                })?;
                let owner = tl.tracks.iter().find(|t| t.id == root).ok_or_else(|| {
                    Failure::new(McpErrorCode::TrackNotFound.as_str(), "missing root")
                })?;
                let kind = hifishifter_kernel::state::SynthPipelineKind::from_track_algo(
                    &owner.pitch_analysis_algo,
                );
                let mut names: Vec<String> =
                    hifishifter_kernel::renderer::all_param_descriptors(kind)
                        .into_iter()
                        .map(|p| p.id.into())
                        .collect();
                names.insert(0, "pitch".into());
                if track.parent_id.is_some() {
                    for prefix in [
                        "child_pitch_offset_cents@",
                        "child_pitch_offset_degrees@",
                        "child_formant_offset_cents@",
                    ] {
                        names.push(format!("{prefix}{}", track.id));
                    }
                }
                let descriptors: Vec<Value> = names
                    .iter()
                    .map(|name| draft::parameter(&tl, &track.id, name, false))
                    .collect::<Result<_, _>>()?;
                entries.push(json!({
                    "track": track,
                    "root_track_id": root,
                    "track_scope_revision": scopes.track_revisions.get(&root),
                    "effective_algorithm": owner.pitch_analysis_algo.id(),
                    "parameters": descriptors,
                }));
            }
            if target.summary == Some(true) {
                let summary_tracks: Vec<Value> = entries
                    .iter()
                    .map(|entry| {
                        let track = entry.get("track");
                        json!({
                            "id": track.and_then(|t| t.get("id")).cloned().unwrap_or(Value::Null),
                            "name": track.and_then(|t| t.get("name")).cloned().unwrap_or(Value::Null),
                            "parent_id": track.and_then(|t| t.get("parent_id")).cloned().unwrap_or(Value::Null),
                            "root_track_id": entry.get("root_track_id").cloned().unwrap_or(Value::Null),
                            "effective_algorithm": entry.get("effective_algorithm").cloned().unwrap_or(Value::Null),
                            "parameter_count": entry.get("parameters").and_then(Value::as_array).map(Vec::len).unwrap_or(0),
                        })
                    })
                    .collect();
                return Ok(json!({
                    "ok": true,
                    "summary": true,
                    "revision": stamp(state, &tl, instance),
                    "scope_revisions": scopes.to_json(),
                    "tracks": summary_tracks,
                    "algorithms": ["nsf_hifigan_onnx", "world_dll", "vslib", "none"],
                    "workspace": workspace::status(control, &session),
                    "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
                    "full_contracts": "Call hfs_get_edit_capabilities without summary=true for parameter descriptors, MIDI contracts, plan contracts, preview/query/wait contracts.",
                }));
            }
            let mut capabilities = json!({
                "ok": true,
                "revision": stamp(state, &tl, instance),
                "scope_revisions": scopes.to_json(),
                "tracks": entries,
                "algorithms": ["nsf_hifigan_onnx", "world_dll", "vslib", "none"],
                "track_properties": {
                    "volume": {
                        "unit": "linear_gain",
                        "min": hifishifter_kernel::gain::GAIN_MIN,
                        "max": hifishifter_kernel::gain::GAIN_MAX
                    },
                    "algorithm": { "scope": "root_track_effective" },
                    "compose_enabled": { "scope": "root_track_effective" }
                },
                "playback_rate_range": {
                    "min": PLAYBACK_RATE_MIN,
                    "max": PLAYBACK_RATE_MAX,
                    "source": "kernel TimelineState::patch_clip_state; shared by manual edits, hfs_edit and both plan tools"
                },
                "workspace": workspace::status(control, &session),
                "preview_contracts": {
                    "transport": "local_wav_files_only",
                    "no_inline_audio": true,
                    "request_fields": ["workspace", "output_wav_path", "expected_revision", "overwrite"],
                    "workspace_example": {
                        "directory": "E:/work/listen",
                        "request_id": "line07-round03",
                        "reel": false
                    },
                    "response_fields": ["output_wav_path", "bytes_written", "sha256", "frames", "manifest_path", "groups[].path", "groups[].frames", "groups[].sha256", "groups[].reel_start_frame", "reel_path"],
                    "notes": "hfs_render_preview and hfs_compare_preview always write local WAV files. include_audio is accepted only for backward compatibility and ignored; audio_base64/audio content blocks are never returned. workspace and output_wav_path are mutually exclusive. A workspace job gets a fresh server-named directory with manifest.json; reel=true concatenates compare groups in request order with 250 ms silence."
                },
                "normalize_contract": {
                    "fields": ["import_clip.normalize", "import_candidate_takes.candidates[].normalize", "hfs_plan_syllables.units[].normalize", "hfs_plan_arrangement.units[].normalize"],
                    "mode": ["peak", "rms"],
                    "defaults": { "mode": "peak", "target_dbfs_peak": -1.0, "target_dbfs_rms": -18.0, "max_gain": 16.0, "allow_attenuation": true },
                    "example": { "normalize": { "mode": "peak", "target_dbfs": -1.0, "max_gain": 12.0 } },
                    "notes": "ImportClip/CandidateTakes measure the exact placed source window. A planned unit measures the union of that unit's part source windows once (for example the whole k/a syllable, not k and a separately) and shares that single gain across all parts. Explicit placement gain is multiplied after normalization. Receipts are returned in hfs_edit.normalization_receipts or plan units[].normalization (scope=unit_parts_union, source_windows)."
                },
                "midi_contract": midi_contract_documentation(),
                "plan_contracts": {
                    "fine_tuning_fields": ["fade_sec", "fade_in_sec", "fade_out_sec", "seams", "pitch_contour", "normalize","fragments","expression"],
                    "fragments":"Explicit cuts from one or more candidates. Specify source_window_sec and either start_sec or signed gap_sec from preceding end. No inferred fades or splits. Use expression for writable parameter curves and append_from_plan_id for an unapplied prefix.",
                    "modes": {
                        "field": "mode",
                        "values": ["cv", "vcv", "cvvc"],
                        "default": "cv",
                        "related_fields": ["previous_vowel", "transition_candidate_id", "transition"],
                        "notes": "cv plans the target syllable [consonant+vowel]. vcv requires previous_vowel + a cross_syllable_vc transition from the same phrase adjacent to the target, extends the source window back to the previous vowel, and preserves that previous vowel/consonant at original speed. cvvc uses a VC bridge (may be cross-phrase via transition_candidate_id) aligned to the target consonant boundary, plus the CV target; the bridge overlaps the target by a short fade-in. Output units[].handoff reports mode, boundary_sec, vowel_anchor_sec, target_start_sec, target_end_sec, previous_window_sec, previous_vowel, transition_candidate_id. Part roles add vc (left neighbour bridge). Legacy `transition` without mode keeps the old natural-transition attachment."
                    },
                    "seams": { "fields": ["left", "right", "head", "vowel", "tail", "transition", "vc"], "override_fields": ["fade_sec", "fade_in_sec", "fade_out_sec", "shape", "fade_in_shape", "fade_out_shape"] },
                    "pitch_contour": { "type": "CurveAnchor[]", "time_unit": "absolute_project_seconds", "requires": "first and last point time match the unit main window; mutually exclusive with target_pitch_midi" },
                    "parts": "units[].parts[] include role, part_index, client_id, windows/rate/gain/fades; hfs_edit syllable_plan_units[].parts[] add clip_id/take_id after apply. Neighbour roles (transition/vc) are excluded from the target main pitch window.",
                    "replace": { "request": { "replace": { "source_plan_id": "<applied plan id>", "unit_ids": ["unit-a"] } }, "requires": "source plan successfully applied in this session; units contains exactly the replace unit_ids, candidate_id changed, anchor_sec/end_sec optional (locked), unit gain/curves/neighbour clips preserved, stale bindings return PLAN_STALE" }
                },
                "query_contracts": query_contracts_documentation(),
                "wait_contracts": wait_contracts_documentation(),
                "algorithm_status": {
                    "hifigan": state.onnx_status(),
                    "vslib": state.vslib_status()
                },
                "time_unit": "project_seconds",
                "curve_frame_period_ms": tl.frame_period_ms(),
                "settings": settings(state),
            });
            capabilities["arrangement_contract"] = json!({
                "tool":"hfs_plan_arrangement","apply":"apply_arrangement_plan","receipt":"arrangement_plan_units",
                "source":"absolute local WAV path and source_window_sec per fragment, no library required",
                "timing":"start_sec in project seconds or signed gap_sec relative to previous end; duration = source span / playback_rate",
                "preview":"hfs_compare_preview groups[].plan_id",
                "replace":"same root, applied source_plan_id, same unit_ids and anchor/end",
                "limits":{"operations":256,"fragments_per_unit":128}
            });
            Ok(capabilities)
        }
        EditorRequest::Query(q) => {
            let snapshot = state
                .timeline()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let revision = stamp(state, &snapshot, instance);
            validate_query_request(&snapshot, &q)?;
            let offset = q.offset.unwrap_or(0);
            let limit = q.limit.unwrap_or(100).clamp(1, 500);
            let mut query_meta: Option<Value> = None;
            let data = match q.kind {
                QueryKind::BeatPosition => {
                    let start = q.project_start_sec.unwrap_or(snapshot.playhead_sec);
                    let end = q.project_end_sec.unwrap_or(start);
                    draft::finite(start, 0., 86400., "project_start_sec")?;
                    draft::finite(end, start, 86400., "project_end_sec")?;
                    let (a, x) = beat_position(&snapshot, start);
                    let (b, y) = beat_position(&snapshot, end);
                    json!({"start":a,"end":b,"quarter_notes":y-x,"whole_notes":(y-x)/4.0})
                }
                QueryKind::Timeline => {
                    let mut v = snapshot.to_payload_lite();
                    v.clips = v.clips.into_iter().skip(offset).take(limit).collect();
                    encode(v)?
                }
                QueryKind::Tracks => encode(
                    snapshot
                        .tracks
                        .iter()
                        .filter(|t| q.track_id.as_ref().is_none_or(|id| *id == t.id))
                        .skip(offset)
                        .take(limit)
                        .collect::<Vec<_>>(),
                )?,
                QueryKind::Clips => {
                    let include_waveform = q.include_waveform == Some(true);
                    let mut payload = snapshot.to_payload();
                    if !include_waveform {
                        for clip in &mut payload.clips {
                            clip.waveform_preview = None;
                        }
                    }
                    // MIDI note arrays can be megabytes per take; never inline them
                    // in the clip listing. Use kind=midi_notes/midi_expression
                    // (paged, max 500) for note-level reads.
                    for clip in &mut payload.clips {
                        clip.midi_note_data = None;
                        for take in &mut clip.takes {
                            take.midi_note_data = None;
                            take.midi_take_note_data = None;
                        }
                    }
                    let clips: Vec<_> = payload
                        .clips
                        .into_iter()
                        .filter(|c| {
                            q.track_id.as_ref().is_none_or(|id| *id == c.track_id)
                                && q.clip_id.as_ref().is_none_or(|id| *id == c.id)
                        })
                        .skip(offset)
                        .take(limit)
                        .collect();
                    let mut values = encode(clips)?.as_array().cloned().unwrap_or_default();
                    let waveform_dir = if include_waveform {
                        None
                    } else {
                        Some(workspace::waveform_dir(control, &session)?)
                    };
                    if !include_waveform {
                        for clip in &mut values {
                            let Some(object) = clip.as_object_mut() else {
                                continue;
                            };
                            let clip_id = object
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned();
                            object.insert("waveform_preview".into(), Value::Null);
                            let preview = snapshot
                                .clips
                                .iter()
                                .find(|clip| clip.id == clip_id)
                                .and_then(|clip| clip.waveform_preview.as_ref());
                            if let (Some(dir), Some(preview)) = (waveform_dir.as_deref(), preview) {
                                let artifact =
                                    waveform::write_waveform_artifact(dir, &clip_id, preview)
                                        .map_err(|error| {
                                            Failure::new(McpErrorCode::SaveFailed.as_str(), error)
                                        })?;
                                object.insert(
                                    "waveform_preview_file".into(),
                                    artifact["path"].clone(),
                                );
                                object
                                    .insert("waveform_preview_url".into(), artifact["url"].clone());
                                object.insert(
                                    "waveform_preview_json_file".into(),
                                    artifact["json_path"].clone(),
                                );
                                object.insert(
                                    "waveform_preview_json_url".into(),
                                    artifact["json_url"].clone(),
                                );
                                object.insert(
                                    "waveform_preview_summary".into(),
                                    artifact["summary"].clone(),
                                );
                            }
                        }
                    }
                    if let Some(fields) = &q.fields {
                        for clip in &mut values {
                            let Some(object) = clip.as_object() else {
                                continue;
                            };
                            let mut projected = serde_json::Map::new();
                            // `id` is always retained so each result row is addressable.
                            projected.insert(
                                "id".into(),
                                object.get("id").cloned().unwrap_or(Value::Null),
                            );
                            for field in fields {
                                if field == "id" || projected.contains_key(field) {
                                    continue;
                                }
                                projected.insert(
                                    field.clone(),
                                    object.get(field).cloned().unwrap_or(Value::Null),
                                );
                            }
                            *clip = Value::Object(projected);
                        }
                    }
                    query_meta = Some(json!({
                        "waveform_preview_storage": if include_waveform { "inline" } else { "local_file" },
                        "include_waveform": include_waveform,
                        "waveform_dir": waveform_dir.map(|dir| path_safety::path_string(&dir)),
                        "notes": if include_waveform { "Legacy inline waveform arrays requested." } else { "waveform_preview is null; open waveform_preview_file (SVG) or read waveform_preview_json_file." }
                    }));
                    Value::Array(values)
                }
                QueryKind::MidiTake => {
                    let clip_id = q.clip_id.as_deref().unwrap_or_default();
                    super::midi::query_take(&snapshot, clip_id, q.take_id.as_deref())?
                }
                QueryKind::MidiNotes => {
                    let clip_id = q.clip_id.as_deref().unwrap_or_default();
                    super::midi::query_notes(
                        &snapshot,
                        clip_id,
                        q.take_id.as_deref(),
                        offset,
                        limit,
                    )?
                }
                QueryKind::MidiExpression => {
                    let clip_id = q.clip_id.as_deref().unwrap_or_default();
                    super::midi::query_expression(
                        &snapshot,
                        clip_id,
                        q.take_id.as_deref(),
                        offset,
                        limit,
                    )?
                }
                QueryKind::MidiFile => {
                    let raw = q.path.as_deref().unwrap_or_default();
                    let path = path_safety::ensure_allowed_read(state, control, raw, "path")?;
                    let parsed = super::midi::parse_midi_for_mcp(path.io(), snapshot.bpm)?;
                    let file_size = std::fs::metadata(path.io())
                        .map(|meta| meta.len())
                        .unwrap_or(0);
                    let end_sec = parsed
                        .tracks
                        .iter()
                        .map(|track| track.length_sec)
                        .fold(0.0f64, f64::max);
                    let tempo_events: Vec<Value> = parsed
                        .tempo_events
                        .iter()
                        .take(256)
                        .map(|(tick, us_per_quarter)| json!({"tick": tick, "microseconds_per_quarter": us_per_quarter}))
                        .collect();
                    let track_expression: Vec<(usize, usize)> = parsed
                        .track_data
                        .iter()
                        .map(|track| {
                            let cc = track
                                .expression
                                .iter()
                                .filter(|event| {
                                    matches!(
                                        event.kind,
                                        hifishifter_kernel::midi_take::MidiExpressionKind::ControlChange { .. }
                                    )
                                })
                                .count();
                            (track.expression.len(), cc)
                        })
                        .collect();
                    let expression_event_count: usize =
                        track_expression.iter().map(|(total, _)| *total).sum();
                    let control_change_count: usize =
                        track_expression.iter().map(|(_, cc)| *cc).sum();
                    let mut tracks_value =
                        serde_json::to_value(&parsed.tracks).unwrap_or(Value::Null);
                    if let Some(tracks) = tracks_value.as_array_mut() {
                        for (index, track) in tracks.iter_mut().enumerate() {
                            let (total, cc) =
                                track_expression.get(index).copied().unwrap_or((0, 0));
                            if let Some(object) = track.as_object_mut() {
                                object.insert("expression_event_count".into(), json!(total));
                                object.insert("control_change_count".into(), json!(cc));
                            }
                        }
                    }
                    json!({
                        "path": path.display(),
                        "file_size_bytes": file_size,
                        "track_count": parsed.tracks.len(),
                        "note_count": parsed.track_data.iter().map(|track| track.notes.len()).sum::<usize>(),
                        "initial_bpm": parsed.initial_bpm,
                        "has_tempo": parsed.has_tempo,
                        "duration_sec": end_sec,
                        "ticks_per_beat": parsed.ticks_per_beat,
                        "is_smpte": parsed.is_smpte,
                        "tempo_event_count": parsed.tempo_events.len(),
                        "time_signature_event_count": parsed.time_signature_events.len(),
                        "key_signature_event_count": parsed.key_signature_events.len(),
                        "expression_event_count": expression_event_count,
                        "control_change_count": control_change_count,
                        "tempo_events_preview": tempo_events,
                        "tracks": tracks_value,
                        "notes_omitted": "Use hfs_edit import_midi_take to import, then hfs_query(kind=midi_notes) for paged notes."
                    })
                }
                QueryKind::Curve => {
                    let id = q
                        .track_id
                        .as_deref()
                        .or(q.root_track_id.as_deref())
                        .ok_or_else(|| {
                            Failure::new(
                                McpErrorCode::InvalidArgument.as_str(),
                                "track_id required",
                            )
                        })?;
                    let param = q.param.as_ref().ok_or_else(|| {
                        Failure::new(McpErrorCode::InvalidArgument.as_str(), "param required")
                    })?;
                    draft::parameter(&snapshot, id, param, false)?;
                    let count = q.frame_count.unwrap_or(200);
                    if count == 0 || count > 20000 {
                        return Err(Failure::new(
                            McpErrorCode::InvalidArgument.as_str(),
                            "frame_count must be 1..20000",
                        ));
                    }
                    let payload = params::get_param_frames(
                        &Draft::new(snapshot.clone()),
                        id.to_owned(),
                        param.clone(),
                        q.start_frame.unwrap_or(0),
                        count,
                        None,
                        Some(false),
                        Some(true),
                    );
                    let mut value = encode(payload)?;
                    let root_track_id = value
                        .get("root_track_id")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .or_else(|| snapshot.resolve_root_track_id(id));
                    let compose_enabled = root_track_id
                        .as_deref()
                        .and_then(|root| snapshot.tracks.iter().find(|track| track.id == root))
                        .is_some_and(|track| track.compose_enabled);
                    let object = value.as_object_mut().ok_or_else(|| {
                        Failure::new(
                            McpErrorCode::SerializationFailed.as_str(),
                            "curve query serialization failed",
                        )
                    })?;
                    for field in ["orig", "edit", "edited"] {
                        if !object.contains_key(field) {
                            object.insert(field.into(), json!([]));
                        }
                    }
                    let pending = object
                        .get("analysis_pending")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let ok = object.get("ok").and_then(Value::as_bool).unwrap_or(true);
                    let empty = object
                        .get("orig")
                        .and_then(Value::as_array)
                        .is_some_and(Vec::is_empty)
                        && object
                            .get("edit")
                            .and_then(Value::as_array)
                            .is_some_and(Vec::is_empty);
                    let empty_reason = if !ok {
                        Some("param_read_failed")
                    } else if param == "pitch" && !compose_enabled {
                        Some("compose_disabled")
                    } else if pending {
                        Some("pitch_analysis_pending")
                    } else if empty {
                        Some("empty_curve_range")
                    } else {
                        None
                    };
                    object.insert("analysis_pending".into(), json!(pending));
                    object.insert("compose_enabled".into(), json!(compose_enabled));
                    object.insert("target_track_id".into(), json!(id));
                    object.insert(
                        "track_id_alias_used".into(),
                        json!(q.track_id.is_none() && q.root_track_id.is_some()),
                    );
                    object.insert("empty_reason".into(), json!(empty_reason));
                    value
                }
                QueryKind::Static => {
                    let id = q
                        .track_id
                        .clone()
                        .or(q.root_track_id.clone())
                        .ok_or_else(|| {
                            Failure::new(
                                McpErrorCode::InvalidArgument.as_str(),
                                "track_id required",
                            )
                        })?;
                    let param = q.param.ok_or_else(|| {
                        Failure::new(McpErrorCode::InvalidArgument.as_str(), "param required")
                    })?;
                    draft::parameter(&snapshot, &id, &param, false)?;
                    encode(params::get_static_param(&Draft::new(snapshot), id, param))?
                }
                QueryKind::ParamBlocks => {
                    let id = q
                        .track_id
                        .clone()
                        .or(q.root_track_id.clone())
                        .ok_or_else(|| {
                            Failure::new(
                                McpErrorCode::InvalidArgument.as_str(),
                                "track_id required",
                            )
                        })?;
                    let root = snapshot
                        .resolve_root_track_id(&id)
                        .ok_or_else(|| Failure::new(McpErrorCode::TrackNotFound.as_str(), id))?;
                    let layout = snapshot
                        .params_by_root_track
                        .get(&root)
                        .map(|p| p.param_block_edits.clone())
                        .unwrap_or_default();
                    let view = hifishifter_kernel::param_blocks::compose_param_block_view(
                        &snapshot,
                        &root,
                        &layout,
                        snapshot.frame_period_ms(),
                    )
                    .map_err(|error| {
                        Failure::new(McpErrorCode::ParamBlockInvalid.as_str(), error)
                    })?;
                    json!({ "root_track_id": root, "layout": layout, "view": view })
                }
                QueryKind::Settings => settings(state),
                QueryKind::Playback => host.playback_state()?,
                QueryKind::History => {
                    let mut history = state.history_state_json();
                    if let Some(object) = history.as_object_mut() {
                        object
                            .entry("scope".to_string())
                            .or_insert_with(|| json!("session"));
                        object
                            .entry("session_id".to_string())
                            .or_insert_with(|| json!(host.session_id()));
                    }
                    history
                }
                QueryKind::Render => {
                    build_render_status(state, &snapshot, q.clip_id.as_deref(), offset, limit)
                }
                QueryKind::Notebook => {
                    let p = state.project().lock().unwrap_or_else(|e| e.into_inner());
                    json!({
                        "markdown": p.notes_markdown,
                        "byte_len": p.notes_markdown.len(),
                        "agent_sections": notebook::list_agent_sections(&p.notes_markdown),
                    })
                }
                QueryKind::Ledger => {
                    let (items, total_retained) = {
                        let audit = control.audit.lock().unwrap_or_else(|e| e.into_inner());
                        let items: Vec<_> = audit
                            .iter()
                            .rev()
                            .skip(offset)
                            .take(limit)
                            .cloned()
                            .collect();
                        (items, audit.len())
                    };
                    let idempotency_ledger: Vec<Value> = {
                        let ledger = control.ledger.lock().unwrap_or_else(|e| e.into_inner());
                        ledger
                            .iter()
                            .rev()
                            .map(|entry| {
                                json!({
                                    "idempotency_key": entry.key,
                                    "session_id": entry.session_id,
                                    "age_sec": entry.created_at.elapsed().as_secs(),
                                })
                            })
                            .collect()
                    };
                    json!({
                        "total_retained": total_retained,
                        "entries": items,
                        "idempotency_ledger": idempotency_ledger,
                    })
                }
                QueryKind::Phrases => {
                    let library_id = q.library_id.as_ref().ok_or_else(|| {
                        Failure::new(
                            McpErrorCode::InvalidArgument.as_str(),
                            "library_id required for kind=phrases",
                        )
                    })?;
                    let (handle, library) = voicebank::library_for_query(host, library_id)?;
                    let mut phrase_ids: Vec<String> = match &q.phrase_ids {
                        Some(ids) => ids.clone(),
                        None => library
                            .manifest
                            .phrases
                            .iter()
                            .map(|entry| entry.phrase_id.clone())
                            .collect(),
                    };
                    dedupe_preserving_order(&mut phrase_ids);
                    let window = match (q.project_start_sec, q.project_end_sec) {
                        (Some(start), Some(end)) if end > start => Some((start, end)),
                        (Some(_), Some(_)) => {
                            return Err(Failure::new(
                                McpErrorCode::InvalidArgument.as_str(),
                                "project_end_sec must exceed project_start_sec",
                            ));
                        }
                        (Some(start), None) => Some((start, f64::INFINITY)),
                        (None, Some(end)) => Some((f64::NEG_INFINITY, end)),
                        (None, None) => None,
                    };
                    let library_root = handle
                        .manifest_path
                        .parent()
                        .map(|root| root.to_path_buf())
                        .unwrap_or_default();
                    let gui_sync_pending = control
                        .view_revision
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        != Some(&revision);
                    let mut phrases = Vec::new();
                    for phrase_id in phrase_ids {
                        let Some(loaded) = library.phrase(&phrase_id) else {
                            phrases.push(json!({
                                "phrase_id": phrase_id,
                                "error": { "code": "PHRASE_NOT_FOUND", "message": "phrase not found" }
                            }));
                            continue;
                        };
                        let wav_abs = library_root.join(&loaded.entry.wav_rel_path);
                        let matching_clips: Vec<_> = snapshot
                            .clips
                            .iter()
                            .filter(|clip| {
                                clip.source_path.as_deref().is_some_and(|path| {
                                    std::path::Path::new(path).canonicalize().ok().is_some_and(
                                        |resolved| {
                                            resolved
                                                == wav_abs
                                                    .canonicalize()
                                                    .unwrap_or_else(|_| wav_abs.clone())
                                        },
                                    )
                                })
                            })
                            .filter(|clip| {
                                window.is_none_or(|(start, end)| {
                                    clip.start_sec < end && clip.start_sec + clip.length_sec > start
                                })
                            })
                            .collect();
                        let instances: Vec<Value> = matching_clips
                            .iter()
                            .map(|clip| {
                                let root_track = snapshot
                                    .resolve_root_track_id(&clip.track_id)
                                    .unwrap_or_else(|| clip.track_id.clone());
                                let rate = clip.playback_rate as f64;
                                let syllables: Vec<Value> = loaded
                                    .marks
                                    .syllables
                                    .iter()
                                    .map(|syllable| {
                                        let source_vowel_onset = syllable
                                            .vowel_onset_sec
                                            .unwrap_or(syllable.start_sec);
                                        let project_vowel_onset =
                                            if !clip.reversed && !clip.loop_enabled && rate.abs() > 1e-9
                                            {
                                                Some(
                                                    clip.start_sec
                                                        + (source_vowel_onset
                                                            - clip.source_start_sec)
                                                            / rate,
                                                )
                                            } else {
                                                None
                                            };
                                        json!({
                                            "syllable_id": syllable.id,
                                            "reading": syllable.reading,
                                            "source_start_sec": syllable.start_sec,
                                            "source_end_sec": syllable.end_sec,
                                            "source_vowel_onset_sec": syllable.vowel_onset_sec,
                                            "project_vowel_onset_sec": project_vowel_onset,
                                            "beat": project_vowel_onset.map(|time| time * snapshot.bpm / 60.0),
                                            "vowel_onset_offset_sec": syllable.vowel_onset_sec.map(|onset| onset - syllable.start_sec),
                                            "vowel_deviation_sec": syllable.vowel_onset_sec.map(|onset| onset - syllable.start_sec),
                                        })
                                    })
                                    .collect();
                                json!({
                                    "clip_id": clip.id,
                                    "track_id": clip.track_id,
                                    "root_track_id": root_track,
                                    "project_window_sec": [clip.start_sec, clip.start_sec + clip.length_sec],
                                    "source_window_sec": [clip.source_start_sec, clip.source_end_sec],
                                    "project_start_sec": clip.start_sec,
                                    "project_end_sec": clip.start_sec + clip.length_sec,
                                    "source_start_sec": clip.source_start_sec,
                                    "source_end_sec": clip.source_end_sec,
                                    "beat_start": clip.start_sec * snapshot.bpm / 60.0,
                                    "beat_end": (clip.start_sec + clip.length_sec) * snapshot.bpm / 60.0,
                                    "playback_rate": clip.playback_rate,
                                    "syllables": syllables,
                                })
                            })
                            .collect();
                        let audio_peak = audio_prefix_peak(&wav_abs);
                        let audio_silent = audio_peak.is_some_and(|peak| peak <= 1e-7);
                        let root_track_id = q.root_track_id.clone().or_else(|| {
                            matching_clips
                                .first()
                                .and_then(|clip| snapshot.resolve_root_track_id(&clip.track_id))
                        });
                        let summary_window = window
                            .filter(|(start, end)| start.is_finite() && end.is_finite())
                            .or_else(|| {
                                let start = matching_clips
                                    .iter()
                                    .map(|clip| clip.start_sec)
                                    .fold(f64::INFINITY, f64::min);
                                let end = matching_clips
                                    .iter()
                                    .map(|clip| clip.start_sec + clip.length_sec)
                                    .fold(f64::NEG_INFINITY, f64::max);
                                (start.is_finite() && end.is_finite() && end > start)
                                    .then_some((start, end))
                            })
                            .or_else(|| {
                                let end = snapshot.project_sec.max(4.0);
                                (end > 0.0).then_some((0.0, end))
                            });
                        let pitch_summary = match (&root_track_id, summary_window) {
                            (Some(root_track_id), Some((start, end))) => {
                                Some(summarize_pitch_window(&snapshot, root_track_id, start, end))
                            }
                            _ => None,
                        };
                        let reference_pitch_summary = match (&q.reference_track_id, summary_window)
                        {
                            (Some(reference_track_id), Some((start, end))) => Some(
                                summarize_pitch_window(&snapshot, reference_track_id, start, end),
                            ),
                            _ => None,
                        };
                        let mut pending_reasons: Vec<String> = Vec::new();
                        if audio_silent {
                            pending_reasons.push("audio_silent".into());
                        }
                        if matching_clips.is_empty() {
                            pending_reasons.push("no_project_instance".into());
                        }
                        if gui_sync_pending {
                            pending_reasons.push("gui_sync_pending".into());
                        }
                        if let Some(summary) = &pitch_summary {
                            if let Some(reasons) =
                                summary.get("pending_reasons").and_then(Value::as_array)
                            {
                                for reason in reasons {
                                    if let Some(reason) = reason.as_str() {
                                        if !pending_reasons.iter().any(|item| item == reason) {
                                            pending_reasons.push(reason.to_owned());
                                        }
                                    }
                                }
                            }
                        }
                        phrases.push(json!({
                            "phrase": loaded.view(),
                            "phrase_id": phrase_id,
                            "lyric": loaded.marks.lyric.clone(),
                            "audio_peak_linear": audio_peak,
                            "audio_silent": audio_silent,
                            "instances": instances,
                            "pitch_summary": pitch_summary,
                            "reference_pitch_summary": reference_pitch_summary,
                            "valid_frames": pitch_summary
                                .as_ref()
                                .and_then(|summary| summary.get("valid_frames"))
                                .cloned()
                                .unwrap_or(Value::Null),
                            "f0_summary": pitch_summary
                                .as_ref()
                                .and_then(|summary| summary.get("f0_summary"))
                                .cloned()
                                .unwrap_or(Value::Null),
                            "pending_reasons": pending_reasons,
                            "frame_data_available": true,
                            "wait_ready": {
                                "root_track_id": q.root_track_id,
                                "reference_track_id": q.reference_track_id,
                            },
                        }));
                    }
                    json!({
                        "library_id": library_id,
                        "library_revision": library.library_revision,
                        "project_window_sec": window.map(|(start, end)| json!([start, end])),
                        "phrases": phrases,
                    })
                }
            };
            let mut response = json!({
                "ok": true,
                "revision": revision,
                "offset": offset,
                "limit": limit,
                "data": data
            });
            if let Some(meta) = query_meta {
                response["meta"] = meta;
            }
            Ok(response)
        }
        EditorRequest::Edit(request) => execute_edit(host, request, cancel),
        EditorRequest::History(request) => {
            let allow_human_undo = request.allow_human_undo.unwrap_or(false);
            // Exactly one selector: `action` (undo/redo) or `position` (jump).
            if request.action.is_some() == request.position.is_some() {
                return Err(Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    "hfs_history requires exactly one of action or position",
                )
                .with_details(json!({
                    "reason": "history_selector_required",
                    "action_present": request.action.is_some(),
                    "position_present": request.position.is_some(),
                })));
            }
            let (target, intent, step, action_label) = {
                let history = state
                    .timeline_history()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                match (request.action, request.position) {
                    (Some(HistoryAction::Undo), None) => {
                        let target = history.position.checked_sub(1).ok_or_else(|| {
                            Failure::new(McpErrorCode::HistoryEmpty.as_str(), "nothing to undo")
                        })?;
                        let step = history.records.get(history.position).cloned();
                        (
                            target,
                            hifishifter_kernel::state::HistoryJumpIntent::Undo,
                            step,
                            "undo",
                        )
                    }
                    (Some(HistoryAction::Redo), None) => {
                        let target = history.position + 1;
                        if target >= history.records.len() {
                            return Err(Failure::new(
                                McpErrorCode::HistoryEmpty.as_str(),
                                "nothing to redo",
                            ));
                        }
                        let step = history.records.get(target).cloned();
                        (
                            target,
                            hifishifter_kernel::state::HistoryJumpIntent::Redo,
                            step,
                            "redo",
                        )
                    }
                    (None, Some(position)) => {
                        let current_position = history.position;
                        let record_count = history.records.len();
                        if position >= record_count || position == current_position {
                            let out_of_range = position >= record_count;
                            return Err(Failure::new(
                                McpErrorCode::HistoryPositionInvalid.as_str(),
                                if out_of_range {
                                    "the requested history position is out of range"
                                } else {
                                    "the requested history position is already current"
                                },
                            )
                            .with_details(json!({
                                "target_position": position,
                                "current_position": current_position,
                                "record_count": record_count,
                                "reason": if out_of_range { "out_of_range" } else { "already_current" },
                            })));
                        }
                        let step = history.records.get(position).cloned();
                        (
                            position,
                            hifishifter_kernel::state::HistoryJumpIntent::Jump,
                            step,
                            "jump",
                        )
                    }
                    _ => {
                        return Err(Failure::new(
                            McpErrorCode::InvalidArgument.as_str(),
                            "hfs_history requires exactly one of action or position",
                        ));
                    }
                }
            };
            let step_source = step
                .as_ref()
                .map(|record| record.source)
                .unwrap_or(hifishifter_kernel::state::HistorySource::Human);
            if step_source != hifishifter_kernel::state::HistorySource::Agent && !allow_human_undo {
                return Err(Failure::new(
                    McpErrorCode::HumanEditWouldBeUndone.as_str(),
                    "this history step was created by a human or import, not by an Agent; ask the user and pass allow_human_undo=true only after explicit confirmation",
                )
                .with_details(json!({
                    "source": step_source.as_str(),
                    "detail_label": step.as_ref().and_then(|record| record.detail_label.clone()),
                    "at_ms": step.as_ref().map(|record| record.at_ms),
                    "allow_human_undo": false,
                    "next_action": "Show this step to the user; retry with allow_human_undo=true only if they explicitly approve."
                })));
            }
            let outcome = state.set_history_position_guarded(
                target,
                intent,
                Some((&request.expected_revision, instance)),
            );
            let rev = match outcome {
                crate::host::HistoryJumpOutcome::Applied { revision } => revision,
                crate::host::HistoryJumpOutcome::RevisionConflict { expected, current } => {
                    return Err(Failure::new(
                        McpErrorCode::RevisionConflict.as_str(),
                        "The project changed. Read current context and retry with a new idempotency key.",
                    )
                    .with_details(json!({
                        "expected_revision": expected,
                        "current_revision": current,
                    })));
                }
                crate::host::HistoryJumpOutcome::Empty => {
                    return Err(Failure::new(
                        McpErrorCode::HistoryEmpty.as_str(),
                        "the history has no states to undo or redo",
                    ));
                }
                crate::host::HistoryJumpOutcome::InvalidPosition => {
                    return Err(Failure::new(
                        McpErrorCode::HistoryPositionInvalid.as_str(),
                        "the requested history position is out of range or is already current",
                    )
                    .with_details(json!({
                        "target_position": target,
                        "action": action_label,
                    })));
                }
                crate::host::HistoryJumpOutcome::SnapshotMissing => {
                    return Err(Failure::new(
                        McpErrorCode::HistorySnapshotMissing.as_str(),
                        "the requested history state has no materialized snapshot",
                    )
                    .with_details(json!({ "target_position": target })));
                }
            };
            host.notify_project_changed(&rev);
            Ok(json!({
                "ok": true,
                "revision": rev,
                "undone_step": {
                    "source": step_source.as_str(),
                    "detail_label": step.as_ref().and_then(|record| record.detail_label.clone()),
                    "at_ms": step.as_ref().map(|record| record.at_ms),
                },
                "history": state.history_state_json()
            }))
        }
        EditorRequest::Transport(request) => {
            if let Some(position) = request.position_sec {
                draft::finite(position, 0.0, 86400.0, "position_sec")?;
            }
            Ok(host.transport(&request))
        }
        EditorRequest::Save(request) => {
            let (_, snapshot_revision) = snapshot_and_stamp(state, instance);
            if snapshot_revision != request.expected_revision {
                return Err(conflict());
            }
            let path = Path::new(&request.path);
            if !path.is_absolute() || path.extension().and_then(|s| s.to_str()) != Some("hshp") {
                return Err(Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    "an absolute .hshp path is required",
                ));
            }
            // The display name belongs to project state, not to the target file
            // name: a snapshot copy must not rename the project (R2-03).
            let name = state
                .project()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .name
                .clone();
            let mut snapshot = state.build_project_file_snapshot(path, &name);
            snapshot.save_undo_history = false;
            if current_revision(state, instance) != request.expected_revision {
                return Err(conflict());
            }
            let bytes =
                hifishifter_kernel::project::serialize_project_file_for_path(&snapshot, path)
                    .map_err(|e| Failure::new(McpErrorCode::SaveFailed.as_str(), e))?;
            let (written_path, _, _) = path_safety::write_bytes_atomic(
                state,
                control,
                &request.path,
                "project copy path",
                &bytes,
                false,
            )?;
            let (active_project_path, active_project_dirty) = {
                let project = state.project().lock().unwrap_or_else(|e| e.into_inner());
                (project.path.clone(), project.dirty)
            };
            Ok(json!({
                "ok": true,
                "path": written_path.display(),
                "saved_revision": request.expected_revision,
                "current_revision": current_revision(state, instance),
                "mode": "snapshot_copy",
                "includes_undo_history": false,
                "active_project_path": active_project_path,
                "active_project_dirty": active_project_dirty,
                "next_action": "A project copy was saved. The active project path and dirty state did not change; open the copy or use the App's Save action to save the active project."
            }))
        }
        EditorRequest::Settings(request) => {
            if let SettingsChange::SetProjectStretch {
                expected_revision,
                algorithm_override,
                hifigan_mel_stretch_override,
            } = request.change
            {
                let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
                if stamp(state, &tl, instance) != expected_revision {
                    return Err(conflict());
                }
                let algorithm = algorithm_override.map(|a| match a {
                    StretchAlgorithm::Signalsmith => {
                        hifishifter_kernel::time_stretch::UserStretchAlgorithm::Signalsmith
                    }
                    StretchAlgorithm::Soundtouch => {
                        hifishifter_kernel::time_stretch::UserStretchAlgorithm::Soundtouch
                    }
                    StretchAlgorithm::Linear => {
                        hifishifter_kernel::time_stretch::UserStretchAlgorithm::Linear
                    }
                });
                {
                    let mut p = state.project().lock().unwrap_or_else(|e| e.into_inner());
                    p.stretch_algorithm_override = algorithm;
                    p.hifigan_mel_stretch_override = hifigan_mel_stretch_override;
                }
                hifishifter_kernel::time_stretch::update_project_stretch_overrides(
                    algorithm,
                    hifigan_mel_stretch_override,
                );
                for clip in &tl.clips {
                    hifishifter_kernel::synth_clip_cache::invalidate_clip_all_caches(&clip.id);
                }
                state.audio_engine_update_timeline(&tl);
                drop(tl);
                state.mark_project_dirty();
                let rev = current_revision(state, instance);
                host.notify_project_changed(&rev);
            }
            Ok(json!({
                "ok": true,
                "revision": current_revision(state, instance),
                "data": settings(state),
                "app_preferences": app_preferences(state, control),
                "undoable": false
            }))
        }
        EditorRequest::View(request) => {
            if let Some(s) = request.focus_start_sec {
                draft::finite(s, 0.0, 86400.0, "focus_start_sec")?;
            }
            if let Some(e) = request.focus_end_sec {
                draft::finite(e, 0.0, 86400.0, "focus_end_sec")?;
            }
            if let (Some(s), Some(e)) = (request.focus_start_sec, request.focus_end_sec) {
                if e <= s {
                    return Err(Failure::new(
                        McpErrorCode::InvalidArgument.as_str(),
                        "focus_end_sec must exceed focus_start_sec",
                    ));
                }
            }
            {
                let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
                if let Some(id) = &request.selected_track_id {
                    if !tl.tracks.iter().any(|t| t.id == *id) {
                        return Err(Failure::new(McpErrorCode::TrackNotFound.as_str(), id));
                    }
                }
                if let Some(id) = &request.selected_clip_id {
                    if !tl.clips.iter().any(|c| c.id == *id) {
                        return Err(Failure::new(McpErrorCode::ClipNotFound.as_str(), id));
                    }
                }
                if let Some(param) = &request.active_param {
                    let id = request
                        .selected_track_id
                        .as_ref()
                        .or(tl.selected_track_id.as_ref())
                        .ok_or_else(|| {
                            Failure::new(
                                McpErrorCode::TrackNotFound.as_str(),
                                "select a track first",
                            )
                        })?;
                    draft::parameter(&tl, id, param, false)?;
                }
                if let Some(ids) = &request.reference_root_track_ids {
                    if ids.len() > 1000
                        || ids.iter().any(|id| {
                            !tl.tracks
                                .iter()
                                .any(|t| t.id == *id && t.parent_id.is_none())
                        })
                    {
                        return Err(Failure::new(
                            McpErrorCode::InvalidArgument.as_str(),
                            "reference tracks must be root tracks",
                        ));
                    }
                }
            }
            Ok(host.request_view(request))
        }
        EditorRequest::Wait(request) => execute_wait(host, request, cancel).await,
        EditorRequest::Validate(request) => crate::validate::execute_validate(host, &request),
        EditorRequest::RenderPreview(request) => {
            let (snapshot, rev) = snapshot_and_stamp(state, instance);
            preview::execute_render_preview(
                state, &session, control, &snapshot, &rev, request, cancel,
            )
        }
        EditorRequest::Notebook(request) => execute_notebook(host, request),
        EditorRequest::VoicebankOpen(request) => voicebank::execute_open(host, request),
        EditorRequest::VoicebankQuery(request) => voicebank::execute_query(host, request),
        EditorRequest::PlanArrangement(request) => voicebank::execute_arrangement(host, request),
        EditorRequest::PlanSyllables(request) => voicebank::execute_plan(host, request),
        EditorRequest::PlanReferencePitch(request) => {
            crate::reference_pitch::execute(host, request)
        }
        EditorRequest::ComparePreview(request) => {
            voicebank::execute_compare_preview(host, request, cancel)
        }
        EditorRequest::ExportAudio(request) => export::execute_export(host, request, cancel),
        EditorRequest::ExportMidi(request) => export::execute_export_midi(host, request, cancel),
        EditorRequest::ExportPitchMidi(request) => {
            export::execute_export_pitch_midi(host, request, cancel)
        }
        EditorRequest::PreviewPitchMidiExport(request) => {
            export::execute_preview_pitch_midi_export(host, request)
        }
        EditorRequest::Guide(request) => {
            if let Some(format) = request.format.as_deref() {
                if !format.eq_ignore_ascii_case("markdown") && !format.eq_ignore_ascii_case("md") {
                    return Err(Failure::new(
                        McpErrorCode::InvalidArgument.as_str(),
                        "hfs_get_guide supports format=markdown only",
                    )
                    .with_details(json!({ "supported_formats": ["markdown"] })));
                }
            }
            let doc = hifishifter_mcp::guide::guide_document(&request.topic).ok_or_else(|| {
                Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    format!("unknown guide topic '{}'", request.topic),
                )
                .with_details(json!({
                    "topic": request.topic,
                    "available_topics": hifishifter_mcp::guide::guide_topics(),
                    "next_action": "Call hfs_get_guide with one of details.available_topics"
                }))
            })?;
            Ok(json!({
                "ok": true,
                "topic": doc.topic,
                "title": doc.title,
                "format": "markdown",
                "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
                "guide_root": host.guide_root(),
                "resource_uri": format!("hifishifter://guide/{}", doc.topic),
                "markdown": doc.markdown,
                "script_note": "Relative script paths in the guide resolve below guide_root when the App resources are installed."
            }))
        }
        EditorRequest::VoicebankReview(request) => voicebank::execute_review(host, request),
        EditorRequest::Project(request) => match request.action {
            ProjectAction::Status => {
                let state = host;
                let control = host.control();
                Ok(json!({
                    "ok": true,
                    "action": "status",
                    "project": state.project_meta_payload(),
                    "revision": current_revision(state, &control.instance_id),
                }))
            }
            action => host.project_action(&action),
        },
        EditorRequest::ListTargets(_) => {
            let permissions = control.permissions_value();
            let revision = current_revision(state, instance);
            Ok(json!({
                "ok": true,
                "surface": "app",
                "targets": [{
                    "target_id": "app",
                    "name": "HiFiShifter App — current project",
                    "kind": "app-project",
                    "surface": "app",
                    "view_attached": true,
                    "is_bound": true,
                    "permissions": permissions,
                    "revision": revision,
                    "capabilities_summary": {
                        "edit": permissions["edit_project"],
                        "control_ui": permissions["control_ui"],
                        "files": permissions["file_roots"]
                    }
                }],
                "selected_by": "sole",
                "note": "The standalone App serves exactly one target. hfs_use_target accepts only target_id=\"app\" or null."
            }))
        }
        EditorRequest::UseTarget(request) => match request.target_id.as_deref() {
            None => Ok(json!({
                "ok": true,
                "surface": "app",
                "bound_target": null,
                "note": "The App has exactly one target; the next context call may select it automatically."
            })),
            Some("app") => Ok(json!({
                "ok": true,
                "surface": "app",
                "bound_target": "app",
                "note": "The App serves exactly one target."
            })),
            Some(other) => Err(Failure::new(
                McpErrorCode::McpTargetGone.as_str(),
                format!("unknown or closed App target: {other}"),
            )
            .with_details(json!({
                "requested_target_id": other,
                "available_target_ids": ["app"],
                "retryable": false,
                "next_action": "Call hfs_list_targets and pass a target_id from the list."
            }))),
        },
    }
}

fn execute_edit(
    host: &dyn EditorHost,
    request: EditRequest,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    let state = host;
    let control = host.control();
    let instance = &control.instance_id;
    let session_id = host.session_id().to_owned();
    check_cancelled(cancel)?;

    if request.idempotency_key.is_empty() || request.idempotency_key.len() > 128 {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "idempotency_key must contain 1..128 characters",
        ));
    }
    if request.expected_revision.is_none() && request.expected_scope.is_none() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "provide either expected_revision or expected_scope",
        ));
    }
    let hash = blake3::hash(
        serde_json::to_vec(&request)
            .map_err(|e| Failure::new(McpErrorCode::InvalidArgument.as_str(), e.to_string()))?
            .as_slice(),
    )
    .to_hex()
    .to_string();

    // Serializes MCP retries; human edits are protected independently by timeline CAS / scoped CAS.
    let mut ledger = control.ledger.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    ledger.retain(|entry| now.duration_since(entry.created_at) <= LEDGER_TTL);
    if let Some(previous_entry) = ledger
        .iter()
        .find(|entry| entry.key == request.idempotency_key)
    {
        if previous_entry.request_hash != hash {
            return Err(Failure::new(
                McpErrorCode::IdempotencyConflict.as_str(),
                "key was already used with a different request",
            ));
        }
        let mut result = previous_entry.value.clone();
        result["replayed"] = json!(true);
        return Ok(result);
    }

    let snapshot = {
        let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(expected_rev) = &request.expected_revision {
            if stamp(state, &tl, instance) != *expected_rev {
                return Err(conflict());
            }
        }
        if let Some(expected_scope) = &request.expected_scope {
            let live_scopes = scope::compute_scope_revisions(state, &tl, instance);
            scope::check_scope_matches(&live_scopes, expected_scope)?;
        }
        tl.clone()
    };

    let (mut expanded_operations, plan_bindings) =
        voicebank::expand_edit_operations(host, &snapshot, &request.operations)?;
    for operation in &mut expanded_operations {
        match operation {
            Operation::ImportMidiTake { path, .. } | Operation::ReplaceMidiTake { path, .. } => {
                let allowed = path_safety::ensure_allowed_read(state, control, path, "path")?;
                *path = allowed.display().to_string();
            }
            Operation::ReplaceClipSource {
                new_source_path, ..
            } => {
                let allowed = path_safety::ensure_allowed_read(
                    state,
                    control,
                    new_source_path,
                    "new_source_path",
                )?;
                *new_source_path = allowed.display().to_string();
            }
            _ => {}
        }
    }
    if let Some(expected_scope) = &request.expected_scope {
        scope::validate_operations_fit_scope(&snapshot, expected_scope, &expanded_operations)?;
    }

    let (candidate, created, normalization_receipts, operation_receipts) = draft::apply(
        snapshot.clone(),
        &expanded_operations,
        state.ui_settings().lock_param_lines,
        state,
    )?;
    let write_receipts = playback_rate_receipts(&candidate, &created, &expanded_operations);
    let midi_receipts =
        super::midi::receipts(&snapshot, &candidate, &created, &expanded_operations);
    let applied_units = voicebank::apply_bindings(&candidate, &created, &plan_bindings);
    // R13: created ids must reflect what the commit actually put in the live
    // timeline. A scoped splice can drop candidate-only objects (e.g. items
    // outside the scope subtree), so they are recomputed from the committed
    // diff below instead of from the pre-splice candidate.
    let created_tracks: Vec<String>;
    let created_clips: Vec<String>;
    let roots: Vec<String>;
    let committed;
    {
        let mut tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(expected_rev) = &request.expected_revision {
            if stamp(state, &tl, instance) != *expected_rev {
                return Err(conflict());
            }
        }
        if let Some(expected_scope) = &request.expected_scope {
            let live_scopes = scope::compute_scope_revisions(state, &tl, instance);
            scope::check_scope_matches(&live_scopes, expected_scope)?;
        }

        let before_fp = hifishifter_kernel::state::timeline_fingerprint(&tl);
        let mut next_live = tl.clone();
        if let Some(expected_scope) = &request.expected_scope {
            scope::splice_scoped_candidate_into_live(
                &mut next_live,
                &snapshot,
                candidate,
                expected_scope,
            );
        } else {
            let mut full = candidate;
            // Transport/selection may have changed while the draft was being decoded.
            full.playhead_sec = tl.playhead_sec;
            full.selected_track_id = tl
                .selected_track_id
                .clone()
                .filter(|id| full.tracks.iter().any(|t| t.id == *id));
            full.selected_clip_id = tl
                .selected_clip_id
                .clone()
                .filter(|id| full.clips.iter().any(|c| c.id == *id));
            next_live = full;
        }

        let before_track_ids: HashSet<String> = tl.tracks.iter().map(|t| t.id.clone()).collect();
        let before_clip_ids: HashSet<String> = tl.clips.iter().map(|c| c.id.clone()).collect();
        created_tracks = next_live
            .tracks
            .iter()
            .filter(|t| !before_track_ids.contains(&t.id))
            .map(|t| t.id.clone())
            .collect();
        created_clips = next_live
            .clips
            .iter()
            .filter(|c| !before_clip_ids.contains(&c.id))
            .map(|c| c.id.clone())
            .collect();

        committed = hifishifter_kernel::state::timeline_fingerprint(&next_live) != before_fp;
        if committed {
            check_cancelled(cancel)?;
            if state.suppress_checkpoints() {
                return Err(Failure::new(
                    McpErrorCode::EditorBusy.as_str(),
                    "A GUI undo group is active; finish the current gesture before retrying",
                ));
            }
            state.checkpoint_timeline_with_source(
                &tl,
                HistoryOp::Batch,
                hifishifter_kernel::state::HistorySource::Agent,
                request.label.clone(),
            );
            *tl = next_live;
            {
                let mut rendering =
                    hifishifter_kernel::clip_rendering_state::global_clip_rendering_state()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                for clip in &tl.clips {
                    if hifishifter_kernel::pitch_editing::does_clip_need_processor_render(
                        &tl,
                        clip,
                        clip.start_sec,
                    ) {
                        rendering.set_state(
                            &clip.id,
                            hifishifter_kernel::clip_rendering_state::ClipRenderingState::Pending,
                            0.0,
                            None,
                        );
                    } else {
                        rendering.remove_state(&clip.id);
                    }
                }
            }
            let mut project = state.project().lock().unwrap_or_else(|e| e.into_inner());
            state.sync_project_record_from_tempo_map(&mut tl, &mut project);
        }
        roots = tl
            .tracks
            .iter()
            .filter(|t| t.parent_id.is_none())
            .map(|t| t.id.clone())
            .collect();
        state.audio_engine_update_timeline(&tl);
    }

    // Post-commit analysis is part of the same commit boundary. In headless
    // it runs synchronously and may migrate/pad curves; the authoritative
    // revision must therefore be computed after it, never before it.
    let (new_rev, new_scopes) = if committed {
        hifishifter_kernel::hnsep_onnx::clear_separation_cache();
        for root in &roots {
            host.schedule_pitch_analysis(root);
        }
        let (rev, scopes) = {
            let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
            (
                stamp(state, &tl, instance),
                scope::compute_scope_revisions(state, &tl, instance),
            )
        };
        host.notify_project_changed(&rev);
        (rev, scopes)
    } else {
        let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
        (
            stamp(state, &tl, instance),
            scope::compute_scope_revisions(state, &tl, instance),
        )
    };
    if committed {
        let seq = control
            .next_audit_seq
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        let kind_summary = request
            .operations
            .iter()
            .filter_map(|operation| {
                serde_json::to_value(operation)
                    .ok()
                    .and_then(|value| value.get("kind").and_then(Value::as_str).map(str::to_owned))
            })
            .collect::<Vec<_>>();
        control.record_audit(AuditEntry {
            sequence: seq,
            timestamp_unix_ms: hifishifter_mcp::discovery::now_unix_ms(),
            idempotency_key: request.idempotency_key.clone(),
            label: request.label.clone(),
            operation_count: request.operations.len(),
            revision: new_rev.clone(),
            created_track_ids: created_tracks.clone(),
            created_clip_ids: created_clips.clone(),
            session_id: session_id.clone(),
            tool: "hfs_edit".to_owned(),
            kind_summary,
            code: None,
            duration_ms: 0,
            output_paths: Vec::new(),
        });
    }
    if committed {
        voicebank::record_applied(host, &plan_bindings, &applied_units);
    }
    let mut arrangement_plan_units = Vec::new();
    let mut bank_units = Vec::new();
    for (mut unit, binding) in applied_units.into_iter().zip(&plan_bindings) {
        if binding.library_id.is_some() {
            bank_units.push(unit);
        } else {
            if let Some(obj) = unit.as_object_mut() {
                obj.remove("candidate_id");
            }
            arrangement_plan_units.push(unit);
        }
    }
    let result = json!({
        "ok": true,
        "committed": committed,
        "revision": new_rev,
        "scope_revisions": new_scopes.to_json(),
        "created_ids": created,
        "created_track_ids": created_tracks,
        "created_clip_ids": created_clips,
        "syllable_plan_units": bank_units,
        "arrangement_plan_units": arrangement_plan_units,
        "write_receipts": write_receipts,
        "midi_receipts": midi_receipts,
        "normalization_receipts": normalization_receipts,
        "operation_receipts": operation_receipts,
        "view_sync_pending": committed,
        "render_state": "check_app_status",
        "replayed": false,
    });
    ledger.push_back(LedgerRecord {
        key: request.idempotency_key,
        request_hash: hash,
        value: result.clone(),
        session_id,
        created_at: Instant::now(),
    });
    Ok(result)
}

fn summarize_pitch_window(
    snapshot: &TimelineState,
    root_track_id: &str,
    start_sec: f64,
    end_sec: f64,
) -> Value {
    let Some(track) = snapshot
        .tracks
        .iter()
        .find(|track| track.id == root_track_id)
    else {
        return json!({
            "root_track_id": root_track_id,
            "window_sec": [start_sec, end_sec],
            "valid_frames": 0,
            "f0_summary": null,
            "pending_reasons": ["root_track_missing"],
        });
    };
    let mut pending_reasons: Vec<&'static str> = Vec::new();
    if !track.compose_enabled {
        pending_reasons.push("compose_disabled");
    }
    if !start_sec.is_finite() || !end_sec.is_finite() || end_sec <= start_sec {
        pending_reasons.push("invalid_project_window");
        return json!({
            "root_track_id": root_track_id,
            "window_sec": [start_sec, end_sec],
            "valid_frames": 0,
            "f0_summary": null,
            "compose_enabled": track.compose_enabled,
            "pending_reasons": pending_reasons,
        });
    }
    let frame_period_ms = snapshot.frame_period_ms().max(1.0);
    let start_frame = ((start_sec.max(0.0) * 1000.0) / frame_period_ms).floor() as u32;
    let end_frame = ((end_sec.max(0.0) * 1000.0) / frame_period_ms).ceil() as u32;
    let requested_frames = end_frame.saturating_sub(start_frame).max(1);
    let frame_count = requested_frames.min(20_000);
    let draft = Draft::new(snapshot.clone());
    let frames = params::get_param_frames(
        &draft,
        root_track_id.to_owned(),
        "pitch".into(),
        start_frame,
        frame_count,
        None,
        Some(false),
        Some(true),
    );
    if frames.analysis_pending == Some(true) {
        pending_reasons.push("pitch_analysis_pending");
    }
    if frames.pitch_edit_backend_available == Some(false) {
        pending_reasons.push("pitch_backend_unavailable");
    }
    if !frames.ok {
        pending_reasons.push("param_read_failed");
    }
    let values: Vec<f32> = if frames.edit.iter().any(|v| v.is_finite() && *v > 0.0) {
        frames.edit.clone()
    } else {
        frames.orig.clone()
    };
    let mut f0: Vec<f32> = values
        .into_iter()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    let valid_frames = f0.len();
    f0.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let f0_summary = if f0.is_empty() {
        Value::Null
    } else {
        json!({
            "min_midi": f0[0],
            "median_midi": f0[f0.len() / 2],
            "max_midi": f0[f0.len() - 1],
        })
    };
    if valid_frames == 0 && !pending_reasons.contains(&"pitch_analysis_pending") {
        pending_reasons.push("no_valid_pitch_frames");
    }
    json!({
        "root_track_id": root_track_id,
        "window_sec": [start_sec, end_sec],
        "frame_period_ms": frames.frame_period_ms,
        "start_frame": frames.start_frame,
        "requested_frames": requested_frames,
        "frame_count": frames.orig.len(),
        "valid_frames": valid_frames,
        "f0_summary": f0_summary,
        "analysis_pending": frames.analysis_pending,
        "analysis_progress": frames.analysis_progress,
        "pitch_backend_available": frames.pitch_edit_backend_available,
        "compose_enabled": track.compose_enabled,
        "pending_reasons": pending_reasons,
    })
}

fn audio_prefix_peak(path: &Path) -> Option<f64> {
    let (_, _, samples) =
        hifishifter_kernel::media::decode_media_audio_prefix_f32(path, None, 44_100 * 10).ok()?;
    Some(
        samples
            .into_iter()
            .filter(|sample| sample.is_finite())
            .map(|sample| sample.abs() as f64)
            .fold(0.0, f64::max),
    )
}

/// Count quarter notes continuously across speed changes. A meter change
/// starts a new bar, even if the previous bar was incomplete.
pub fn beat_position(tl: &hifishifter_kernel::state::TimelineState, t: f64) -> (Value, f64) {
    // Pickup / bar offset: the first complete bar starts at `bar_offset_sec`.
    // Everything before it is the pickup (bar 1 beat 1 before the offset is
    // clamped: a negative delta never advances the beat index).
    let offset = if tl.bar_offset_sec.is_finite() {
        tl.bar_offset_sec.max(0.0)
    } else {
        0.0
    };
    let mut bpm = tl.bpm;
    let mut n = 4u32;
    let mut d = 4u32;
    for point in tl
        .tempo_map
        .iter()
        .flatten()
        .take_while(|p| p.position_sec <= offset)
    {
        bpm = point.bpm;
        n = point.numerator.unwrap_or(n);
        d = point.denominator.unwrap_or(d);
    }
    let mut pos = offset;
    let (mut bar, mut quarters, mut since) = (1u64, 0.0, 0.0);
    for point in tl
        .tempo_map
        .iter()
        .flatten()
        .take_while(|p| p.position_sec <= t)
        .filter(|p| p.position_sec > offset)
    {
        let delta = (point.position_sec - pos) * bpm / 60.;
        quarters += delta;
        since += delta;
        let meter = (point.numerator.unwrap_or(n), point.denominator.unwrap_or(d));
        if meter != (n, d) {
            bar += ((since * d as f64 / (4. * n as f64)) - 1e-9).ceil().max(0.) as u64;
            since = 0.;
            (n, d) = meter;
        }
        pos = point.position_sec;
        bpm = point.bpm;
    }
    let delta = (t - pos).max(0.0) * bpm / 60.;
    quarters += delta;
    let beats = (since + delta) * d as f64 / 4.;
    let index = (beats + 1e-9).floor() as u64;
    (
        json!({"sec":t,"bar":bar+index/n as u64,"beat":1+index%n as u64,"fraction":(beats-index as f64).max(0.),"bpm":bpm,"numerator":n,"denominator":d,"bar_offset_sec":offset,"pickup_beats":tl.pickup_beats}),
        quarters,
    )
}

async fn execute_wait(
    host: &dyn EditorHost,
    mut request: WaitRequest,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    check_cancelled(cancel)?;
    if let Some(ids) = request.track_ids.as_mut() {
        check_id_array_budget("track_ids", ids)?;
        dedupe_preserving_order(ids);
    }
    if let Some(ids) = request.clip_ids.as_mut() {
        check_id_array_budget("clip_ids", ids)?;
        dedupe_preserving_order(ids);
    }
    if let Some(ids) = request.phrase_ids.as_mut() {
        check_id_array_budget("phrase_ids", ids)?;
        dedupe_preserving_order(ids);
    }
    if request.targets.is_empty() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "targets must be non-empty",
        ));
    }
    if request.targets.contains(&WaitTarget::GuiView) && !host.has_gui_view() {
        return Err(capability_unavailable_failure("gui_view"));
    }
    let state = host;
    let control = host.control();
    let instance = &control.instance_id;
    let timeout_ms = request.timeout_ms.unwrap_or(5_000).min(30_000);

    // Validate requested track/clip IDs up front and optionally kick off pitch analysis.
    let target_roots: Vec<String> = {
        let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(root_id) = &request.root_track_id {
            if !tl
                .tracks
                .iter()
                .any(|t| t.id == *root_id && t.parent_id.is_none())
            {
                return Err(Failure::new(
                    McpErrorCode::TrackNotFound.as_str(),
                    root_id.clone(),
                ));
            }
            vec![root_id.clone()]
        } else if let Some(tids) = &request.track_ids {
            let mut roots = Vec::new();
            for tid in tids {
                let root = tl.resolve_root_track_id(tid).ok_or_else(|| {
                    Failure::new(McpErrorCode::TrackNotFound.as_str(), tid.clone())
                })?;
                if !roots.contains(&root) {
                    roots.push(root);
                }
            }
            roots
        } else {
            tl.tracks
                .iter()
                .filter(|t| t.parent_id.is_none() && t.compose_enabled)
                .map(|t| t.id.clone())
                .collect()
        }
    };
    if let Some(reference) = &request.reference_track_id {
        let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
        if !tl.tracks.iter().any(|t| t.id == *reference) {
            return Err(Failure::new(
                McpErrorCode::TrackNotFound.as_str(),
                reference.clone(),
            ));
        }
    }
    let phrase_library = match (&request.library_id, &request.phrase_ids) {
        (Some(library_id), Some(_)) => {
            let (handle, library) = voicebank::library_for_query(host, library_id)?;
            let library_root = handle
                .manifest_path
                .parent()
                .map(std::path::Path::to_path_buf)
                .unwrap_or_default();
            let mut audio_silent = HashMap::new();
            if let Some(ids) = &request.phrase_ids {
                for phrase_id in ids {
                    if let Some(loaded) = library.phrase(phrase_id) {
                        let wav_abs = library_root.join(&loaded.entry.wav_rel_path);
                        audio_silent.insert(
                            phrase_id.clone(),
                            audio_prefix_peak(&wav_abs).is_some_and(|peak| peak <= 1e-7),
                        );
                    }
                }
            }
            Some((handle, library, audio_silent))
        }
        _ => None,
    };
    if let Some(cids) = &request.clip_ids {
        let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
        for cid in cids {
            if !tl.clips.iter().any(|c| c.id == *cid) {
                return Err(Failure::new(
                    McpErrorCode::ClipNotFound.as_str(),
                    cid.clone(),
                ));
            }
        }
    }
    if request.targets.contains(&WaitTarget::PitchAnalysis)
        && request.trigger_analysis.unwrap_or(true)
    {
        for root in &target_roots {
            host.schedule_pitch_analysis(root);
        }
        host.request_clip_pitch_analysis();
    }

    let started = Instant::now();
    let deadline = started + Duration::from_millis(timeout_ms);
    let mut retried = false;
    let mut render_rendered_now = 0usize;
    let mut render_reused = 0usize;
    let mut render_elapsed_ms = 0u64;
    loop {
        let mut snapshot = state
            .timeline()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut rev = stamp(state, &snapshot, instance);

        let mut all_ready = true;
        let mut status = json!({});

        if request.targets.contains(&WaitTarget::PitchAnalysis) {
            let mut pending_roots = Vec::new();
            for root in &target_roots {
                // Use the same read-side assembly as `get_param_frames`, but on the
                // live timeline: a private Draft would publish only a discarded copy
                // and could report ready before the next hfs_query sees the curve.
                if hifishifter_kernel::pitch_analysis::maybe_schedule_pitch_orig(
                    state.timeline(),
                    root,
                ) {
                    pending_roots.push(root.clone());
                }
            }
            // Assembly above may have just published the live root curve. Refresh
            // the snapshot and revision so ready=true describes exactly this state.
            snapshot = state
                .timeline()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            rev = stamp(state, &snapshot, instance);
            let ready = pending_roots.is_empty();
            if !ready {
                all_ready = false;
            }
            status["pitch_analysis"] = json!({
                "ready": ready,
                "checked_root_tracks": target_roots,
                "pending_root_tracks": pending_roots,
            });
        }

        if request.targets.contains(&WaitTarget::ClipRender) {
            let auto_bg = state.ui_settings().auto_background_render
                || state.surface() == hifishifter_mcp::McpSurface::Headless;
            let allowed_tracks: Option<HashSet<String>> = request.track_ids.as_ref().map(|tids| {
                let mut s = HashSet::new();
                for tid in tids {
                    if let Some(r) = snapshot.resolve_root_track_id(tid) {
                        s.extend(scope::subtree_track_ids(&snapshot, &r));
                    }
                }
                s
            });
            let clip_filter: Option<HashSet<String>> = request
                .clip_ids
                .as_ref()
                .map(|ids| ids.iter().cloned().collect());
            let readiness = hifishifter_kernel::clip_render::render_readiness(
                &snapshot,
                clip_filter.as_ref(),
                allowed_tracks.as_ref(),
                None,
            );
            let pending_clips: Vec<String> = readiness
                .pending_clips
                .iter()
                .map(|blocker| blocker.clip_id.clone())
                .collect();
            let failed_clips: Vec<Value> = readiness
                .failed_clips
                .iter()
                .map(|blocker| {
                    json!({
                        "clip_id": blocker.clip_id,
                        "error": blocker.error,
                    })
                })
                .collect();
            let blockers: Vec<Value> = readiness
                .pending_clips
                .iter()
                .map(|blocker| {
                    json!({
                        "clip_id": blocker.clip_id,
                        "reason": if !auto_bg { "background_disabled" } else { blocker.reason.as_str() },
                    })
                })
                .collect();
            let ready_clips = readiness.ready_clips
                + readiness
                    .evaluated_clips
                    .saturating_sub(readiness.required_clips.len());
            if !readiness.ready {
                all_ready = false;
            }
            status["clip_render"] = json!({
                "ready": readiness.ready,
                "blockers": blockers,
                "recovery": if !failed_clips.is_empty() {
                    "inspect_failed_clip_media_and_algorithm"
                } else if pending_clips.is_empty() {
                    "none"
                } else if !auto_bg {
                    "enable_background_render_or_render_preview"
                } else {
                    "check_pitch_analysis_then_retry_or_render_preview"
                },
                "ready_clips": ready_clips,
                "pending_clips": pending_clips,
                "failed_clips": failed_clips,
                "auto_background_render": auto_bg,
                "rendered_now": render_rendered_now,
                "reused": render_reused,
                "elapsed_ms": render_elapsed_ms,
            });
            if !pending_clips.is_empty()
                && auto_bg
                && !retried
                && request.trigger_analysis.unwrap_or(true)
                && failed_clips.is_empty()
            {
                retried = true;
                match host.ensure_render(cancel.map(|flag| flag.as_ref())) {
                    Ok(report) => {
                        render_rendered_now += report.rendered;
                        render_reused += report.reused;
                        render_elapsed_ms += report.elapsed_ms;
                        // `ensure_render` is synchronous on the headless host and
                        // can run for tens of seconds. The readiness snapshot above
                        // predates that work: re-enter the loop and re-project the
                        // state the render actually produced. Deciding from the
                        // pre-render snapshot is what turned a completed render
                        // into `timed_out: true` once the wait budget expired
                        // during the work. `retried` keeps this to one pass; the
                        // wait budget never vetoes work that already finished.
                        continue;
                    }
                    Err(failure) => return Err(failure),
                }
            }
        }

        let gui_sync_pending = control
            .view_revision
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            != Some(&rev);
        if let (Some(phrase_ids), Some((handle, library, audio_silent))) =
            (&request.phrase_ids, phrase_library.as_ref())
        {
            let library_root = handle
                .manifest_path
                .parent()
                .map(std::path::Path::to_path_buf)
                .unwrap_or_default();
            let manager = hifishifter_kernel::clip_rendering_state::global_clip_rendering_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut phrase_statuses = Vec::new();
            let mut any_pending = false;
            let mut any_failed = false;
            for phrase_id in phrase_ids {
                let Some(loaded) = library.phrase(phrase_id) else {
                    phrase_statuses.push(json!({
                        "phrase_id": phrase_id,
                        "ready": false,
                        "pending_clips": [],
                        "failed_clips": [],
                        "missing": true,
                        "error": { "code": "PHRASE_NOT_FOUND", "message": "phrase not found" },
                    }));
                    any_failed = true;
                    continue;
                };
                let wav_abs = library_root.join(&loaded.entry.wav_rel_path);
                let clips: Vec<_> = snapshot
                    .clips
                    .iter()
                    .filter(|clip| {
                        clip.source_path.as_deref().is_some_and(|path| {
                            std::path::Path::new(path)
                                .canonicalize()
                                .ok()
                                .is_some_and(|resolved| {
                                    resolved
                                        == wav_abs
                                            .canonicalize()
                                            .unwrap_or_else(|_| wav_abs.clone())
                                })
                        })
                    })
                    .collect();
                let mut pending_clips = Vec::new();
                let mut failed_clips = Vec::new();
                let mut ready_clips = 0usize;
                for clip in &clips {
                    let needed = hifishifter_kernel::pitch_editing::does_clip_need_processor_render(
                        &snapshot,
                        clip,
                        clip.start_sec,
                    );
                    if !needed {
                        ready_clips += 1;
                        continue;
                    }
                    match manager.get_state(&clip.id).map(|info| &info.state) {
                        Some(
                            hifishifter_kernel::clip_rendering_state::ClipRenderingState::Ready,
                        ) => ready_clips += 1,
                        Some(
                            hifishifter_kernel::clip_rendering_state::ClipRenderingState::Failed,
                        ) => failed_clips.push(clip.id.clone()),
                        _ => pending_clips.push(clip.id.clone()),
                    }
                }
                if !pending_clips.is_empty() {
                    any_pending = true;
                }
                if !failed_clips.is_empty() {
                    any_failed = true;
                }
                let root_for_phrase = request.root_track_id.clone().or_else(|| {
                    clips
                        .first()
                        .and_then(|clip| snapshot.resolve_root_track_id(&clip.track_id))
                });
                let phrase_window = match (request.project_start_sec, request.project_end_sec) {
                    (Some(start), Some(end)) if end > start => Some((start, end)),
                    _ => {
                        let start = clips
                            .iter()
                            .map(|clip| clip.start_sec)
                            .fold(f64::INFINITY, f64::min);
                        let end = clips
                            .iter()
                            .map(|clip| clip.start_sec + clip.length_sec)
                            .fold(f64::NEG_INFINITY, f64::max);
                        (start.is_finite() && end.is_finite() && end > start)
                            .then_some((start, end))
                    }
                };
                let pitch_summary = match (&root_for_phrase, phrase_window) {
                    (Some(root_track_id), Some((start, end))) => {
                        Some(summarize_pitch_window(&snapshot, root_track_id, start, end))
                    }
                    _ => None,
                };
                let reference_pitch_summary =
                    match (&request.reference_track_id, phrase_window) {
                        (Some(reference_track_id), Some((start, end))) => Some(
                            summarize_pitch_window(&snapshot, reference_track_id, start, end),
                        ),
                        _ => None,
                    };
                let mut pending_reasons: Vec<String> = Vec::new();
                if clips.is_empty() {
                    pending_reasons.push("no_project_instance".into());
                }
                if clips.iter().any(|clip| clip.muted) {
                    pending_reasons.push("clip_muted".into());
                }
                let phrase_audio_silent = audio_silent.get(phrase_id).copied().unwrap_or(false);
                if phrase_audio_silent {
                    pending_reasons.push("audio_silent".into());
                }
                if gui_sync_pending {
                    pending_reasons.push("gui_sync_pending".into());
                }
                if let Some(summary) = &pitch_summary {
                    if let Some(reasons) = summary.get("pending_reasons").and_then(Value::as_array)
                    {
                        for reason in reasons {
                            if let Some(reason) = reason.as_str() {
                                if !pending_reasons.iter().any(|item| item == reason) {
                                    pending_reasons.push(reason.to_owned());
                                }
                            }
                        }
                    }
                }
                phrase_statuses.push(json!({
                    "phrase_id": phrase_id,
                    "reading": loaded.marks.syllables.first().map(|s| s.reading.clone()),
                    "source_frames": loaded.wav.frames,
                    "source_sec": [0.0, loaded.entry.duration_sec],
                    "ready": pending_clips.is_empty() && failed_clips.is_empty(),
                    "ready_clips": ready_clips,
                    "pending_clips": pending_clips,
                    "failed_clips": failed_clips,
                    "track_ids": clips.iter().map(|c| c.track_id.clone()).collect::<Vec<_>>(),
                    "match_count": clips.len(),
                    "audio_silent": phrase_audio_silent,
                    "pitch_summary": pitch_summary,
                    "reference_pitch_summary": reference_pitch_summary,
                    "valid_frames": pitch_summary
                        .as_ref()
                        .and_then(|summary| summary.get("valid_frames"))
                        .cloned()
                        .unwrap_or(Value::Null),
                    "f0_summary": pitch_summary
                        .as_ref()
                        .and_then(|summary| summary.get("f0_summary"))
                        .cloned()
                        .unwrap_or(Value::Null),
                    "pending_reasons": pending_reasons,
                }));
            }
            if any_pending {
                all_ready = false;
            }
            // Terminal failure settles the wait immediately, matching ClipRender.
            if any_failed {
                status["phrases_terminal_failure"] = json!(true);
            }
            status["phrases"] = json!({
                "library_id": library.manifest.library_id,
                "library_revision": library.library_revision,
                "root_track_id": request.root_track_id,
                "reference_track_id": request.reference_track_id,
                "project_window_sec": [
                    request.project_start_sec,
                    request.project_end_sec
                ],
                "ready": !any_pending && !any_failed,
                "items": phrase_statuses,
            });
        }

        if request.targets.contains(&WaitTarget::GuiView) {
            let seen = control
                .view_revision
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let gui_ready = seen.as_ref() == Some(&rev);
            if !gui_ready {
                all_ready = false;
            }
            status["gui_view"] = json!({
                "ready": gui_ready,
                "gui_revision": seen,
                "expected_revision": rev,
            });
        }

        let render_aborted = status
            .get("clip_render")
            .and_then(|v| v.get("failed_clips"))
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty());

        if all_ready
            || render_aborted
            || status
                .get("phrases_terminal_failure")
                .and_then(Value::as_bool)
                == Some(true)
            || Instant::now() >= deadline
        {
            let timed_out = !all_ready && !render_aborted;
            return Ok(json!({
                "ok": true,
                "ready": all_ready && !render_aborted,
                "timed_out": timed_out,
                "timeout_code": if timed_out { Some("WAIT_TIMEOUT") } else { None },
                "elapsed_ms": started.elapsed().as_millis() as u64,
                "revision": rev,
                "status": status,
            }));
        }
        check_cancelled(cancel)?;
        wait_sleep(20).await;
    }
}

fn execute_notebook(host: &dyn EditorHost, request: NotebookRequest) -> Result<Value, Failure> {
    let state = host;
    let instance = &host.control().instance_id;
    match request.action {
        NotebookAction::Read => {
            let rev = current_revision(state, instance);
            let p = state.project().lock().unwrap_or_else(|e| e.into_inner());
            Ok(json!({
                "ok": true,
                "revision": rev,
                "markdown": p.notes_markdown,
                "byte_len": p.notes_markdown.len(),
                "agent_sections": notebook::list_agent_sections(&p.notes_markdown),
            }))
        }
        NotebookAction::UpsertAgentSection {
            expected_revision,
            section_id,
            title,
            markdown_body,
        } => {
            {
                let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
                if let Some(expected) = &expected_revision {
                    if stamp(state, &tl, instance) != *expected {
                        return Err(conflict());
                    }
                }
                let mut p = state.project().lock().unwrap_or_else(|e| e.into_inner());
                let updated = notebook::upsert_fenced_section(
                    &p.notes_markdown,
                    &section_id,
                    &title,
                    &markdown_body,
                )?;
                p.notes_markdown = updated;
                p.notes_history_sealed = true;
                p.dirty = true;
            }
            state.mark_project_dirty();
            let rev = current_revision(state, instance);
            host.notify_notebook_changed(&rev);
            let p = state.project().lock().unwrap_or_else(|e| e.into_inner());
            Ok(json!({
                "ok": true,
                "revision": rev,
                "section_id": section_id,
                "byte_len": p.notes_markdown.len(),
                "agent_sections": notebook::list_agent_sections(&p.notes_markdown),
            }))
        }
        NotebookAction::RemoveAgentSection {
            expected_revision,
            section_id,
        } => {
            let removed;
            {
                let tl = state.timeline().lock().unwrap_or_else(|e| e.into_inner());
                if let Some(expected) = &expected_revision {
                    if stamp(state, &tl, instance) != *expected {
                        return Err(conflict());
                    }
                }
                let mut p = state.project().lock().unwrap_or_else(|e| e.into_inner());
                let (updated, did_remove) =
                    notebook::remove_fenced_section(&p.notes_markdown, &section_id)?;
                removed = did_remove;
                if removed {
                    p.notes_markdown = updated;
                    p.notes_history_sealed = true;
                    p.dirty = true;
                }
            }
            if removed {
                state.mark_project_dirty();
            }
            let rev = current_revision(state, instance);
            if removed {
                host.notify_notebook_changed(&rev);
            }
            Ok(json!({
                "ok": true,
                "removed": removed,
                "revision": rev,
                "section_id": section_id,
            }))
        }
    }
}

fn build_render_status(
    state: &dyn EditorHost,
    snapshot: &TimelineState,
    clip_filter: Option<&str>,
    offset: usize,
    limit: usize,
) -> Value {
    let manager = hifishifter_kernel::clip_rendering_state::global_clip_rendering_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let clips: Vec<Value> = snapshot
        .clips
        .iter()
        .filter(|c| clip_filter.is_none_or(|id| id == c.id))
        .skip(offset)
        .take(limit)
        .map(|clip| {
            let required = hifishifter_kernel::pitch_editing::does_clip_need_processor_render(
                snapshot,
                clip,
                clip.start_sec,
            );
            let info = manager.get_state(&clip.id);
            json!({
                "clip_id": clip.id,
                "processing_required": required,
                "state": if required {
                    info.map(|i| json!(i.state)).unwrap_or(json!("NotObserved"))
                } else {
                    json!("NotRequired")
                },
                "progress": info.map(|i| i.progress),
                "error": info.and_then(|i| i.error.as_ref()),
            })
        })
        .collect();
    json!({
        "clips": clips,
        "algorithm_status": state.onnx_status(),
        "auto_background_render": state.ui_settings().auto_background_render,
    })
}

pub fn revision_for_history(state: &dyn EditorHost, tl: &TimelineState, instance: &str) -> String {
    stamp(state, tl, instance)
}

#[cfg(test)]
mod wait_ready_tests {
    use super::*;
    use crate::document::DocumentRuntime;
    use crate::host::{EditorHost, HistoryJumpOutcome};
    use hifishifter_kernel::clip_render::ClipRenderReport;
    use hifishifter_kernel::config::UiSettings;
    use hifishifter_kernel::models::ProjectMetaPayload;
    use hifishifter_kernel::project::ProjectFile;
    use hifishifter_kernel::state::{
        HistoryJumpIntent, HistoryOp, HistorySource, ProjectState, TimelineHistory, TimelineState,
    };
    use hifishifter_mcp::{McpSurface, ProjectAction, TransportRequest, ViewRequest};
    use std::sync::atomic::AtomicUsize;
    use std::sync::Mutex;

    /// A headless-like host whose `ensure_render` takes time and only then
    /// marks the clip Ready — the shape of the real synchronous render.
    struct SyncRenderHost {
        document: DocumentRuntime,
        clip_id: String,
        ensure_render_calls: AtomicUsize,
    }

    impl SyncRenderHost {
        fn new(clip_id: &str) -> Self {
            Self {
                document: DocumentRuntime::default(),
                clip_id: clip_id.to_string(),
                ensure_render_calls: AtomicUsize::new(0),
            }
        }
    }

    impl EditorHost for SyncRenderHost {
        fn timeline(&self) -> &Mutex<TimelineState> {
            EditorHost::timeline(&self.document)
        }
        fn timeline_history(&self) -> &Mutex<TimelineHistory> {
            EditorHost::timeline_history(&self.document)
        }
        fn project(&self) -> &Mutex<ProjectState> {
            EditorHost::project(&self.document)
        }
        fn ui_settings(&self) -> Arc<UiSettings> {
            EditorHost::ui_settings(&self.document)
        }
        fn project_meta_payload(&self) -> ProjectMetaPayload {
            EditorHost::project_meta_payload(&self.document)
        }
        fn timeline_version(&self) -> u64 {
            EditorHost::timeline_version(&self.document)
        }
        fn param_curve_revision(&self) -> u64 {
            EditorHost::param_curve_revision(&self.document)
        }
        fn bump_timeline_version(&self) -> u64 {
            EditorHost::bump_timeline_version(&self.document)
        }
        fn mark_project_dirty(&self) {
            EditorHost::mark_project_dirty(&self.document)
        }
        fn history_state_json(&self) -> Value {
            EditorHost::history_state_json(&self.document)
        }
        fn set_history_position_guarded(
            &self,
            target: usize,
            intent: HistoryJumpIntent,
            expected: Option<(&str, &str)>,
        ) -> HistoryJumpOutcome {
            EditorHost::set_history_position_guarded(&self.document, target, intent, expected)
        }
        fn checkpoint_timeline_with_source(
            &self,
            snapshot: &TimelineState,
            op: HistoryOp,
            source: HistorySource,
            detail_label: Option<String>,
        ) {
            EditorHost::checkpoint_timeline_with_source(
                &self.document,
                snapshot,
                op,
                source,
                detail_label,
            )
        }
        fn suppress_checkpoints(&self) -> bool {
            EditorHost::suppress_checkpoints(&self.document)
        }
        fn sync_project_record_from_tempo_map(&self, tl: &mut TimelineState, p: &mut ProjectState) {
            EditorHost::sync_project_record_from_tempo_map(&self.document, tl, p)
        }
        fn control(&self) -> &McpControl {
            EditorHost::control(&self.document)
        }
        fn session_id(&self) -> &str {
            EditorHost::session_id(&self.document)
        }
        fn notify_project_changed(&self, revision: &str) {
            EditorHost::notify_project_changed(&self.document, revision)
        }
        fn notify_notebook_changed(&self, revision: &str) {
            EditorHost::notify_notebook_changed(&self.document, revision)
        }
        fn schedule_pitch_analysis(&self, _root_track_id: &str) {}
        fn request_clip_pitch_analysis(&self) {}
        fn request_view(&self, request: ViewRequest) -> Value {
            EditorHost::request_view(&self.document, request)
        }
        fn transport(&self, request: &TransportRequest) -> Value {
            EditorHost::transport(&self.document, request)
        }
        fn playback_state(&self) -> Result<Value, Failure> {
            EditorHost::playback_state(&self.document)
        }
        fn project_action(&self, action: &ProjectAction) -> Result<Value, Failure> {
            EditorHost::project_action(&self.document, action)
        }
        fn onnx_status(&self) -> Value {
            EditorHost::onnx_status(&self.document)
        }
        fn vslib_status(&self) -> Value {
            EditorHost::vslib_status(&self.document)
        }
        fn build_project_file_snapshot(&self, path: &std::path::Path, name: &str) -> ProjectFile {
            EditorHost::build_project_file_snapshot(&self.document, path, name)
        }
        fn surface(&self) -> McpSurface {
            McpSurface::Headless
        }
        fn has_gui_view(&self) -> bool {
            false
        }
        fn ensure_render(
            &self,
            _cancel: Option<&std::sync::atomic::AtomicBool>,
        ) -> Result<ClipRenderReport, Failure> {
            self.ensure_render_calls.fetch_add(1, Ordering::SeqCst);
            // The real synchronous render takes far longer than the wait budget.
            std::thread::sleep(std::time::Duration::from_millis(20));
            let mut manager =
                hifishifter_kernel::clip_rendering_state::global_clip_rendering_state()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
            manager.set_state(
                &self.clip_id,
                hifishifter_kernel::clip_rendering_state::ClipRenderingState::Ready,
                1.0,
                None,
            );
            Ok(ClipRenderReport {
                rendered: 1,
                reused: 0,
                failed: Vec::new(),
                elapsed_ms: 20,
            })
        }
    }

    fn render_needed_timeline(clip_id: &str) -> TimelineState {
        serde_json::from_value(json!({
            "bpm": 120.0,
            "project_sec": 2.0,
            "tracks": [{
                "id": "root", "name": "Voice", "order": 0,
                "compose_enabled": true,
                "pitch_analysis_algo": "nsf_hifigan_onnx"
            }],
            "clips": [{
                "id": clip_id, "track_id": "root", "name": "Clip",
                "start_sec": 0.0, "length_sec": 1.0,
                "source_path": "a.wav", "source_start_sec": 0.0, "source_end_sec": 1.0,
                "takes": [{"id": "take-1", "name": "Take", "source_path": "a.wav",
                           "source_start_sec": 0.0, "source_end_sec": 1.0}],
                "active_take_id": "take-1"
            }],
            "params_by_root_track": {
                "root": {
                    "frame_period_ms": 5.0,
                    "pitch_edit": vec![60.0; 64],
                    "pitch_edit_user_modified": true
                }
            }
        }))
        .expect("render-needed timeline fixture")
    }

    /// Regression: a synchronous `ensure_render` that completes after the wait
    /// budget expired must be reported as ready — never `timed_out: true` with
    /// the pre-render readiness snapshot. This is the R2-01 false negative.
    #[test]
    fn wait_ready_reprojects_readiness_after_synchronous_render() {
        let clip_id = format!("wait-ready-clip-{}", uuid::Uuid::new_v4());
        {
            let mut manager =
                hifishifter_kernel::clip_rendering_state::global_clip_rendering_state()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
            manager.set_state(
                &clip_id,
                hifishifter_kernel::clip_rendering_state::ClipRenderingState::Pending,
                0.0,
                None,
            );
        }
        let host = SyncRenderHost::new(&clip_id);
        *host
            .document
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = render_needed_timeline(&clip_id);
        let request: WaitRequest = serde_json::from_value(json!({
            "targets": ["clip_render"],
            "timeout_ms": 1
        }))
        .unwrap();
        let value = block_on(execute_wait(&host, request, None)).expect("wait result");
        assert_eq!(host.ensure_render_calls.load(Ordering::SeqCst), 1);
        assert_eq!(value["ready"], json!(true), "{value}");
        assert_eq!(value["timed_out"], json!(false), "{value}");
        assert_eq!(
            value["status"]["clip_render"]["ready"],
            json!(true),
            "{value}"
        );
        assert_eq!(
            value["status"]["clip_render"]["pending_clips"],
            json!([]),
            "{value}"
        );
        assert_eq!(
            value["status"]["clip_render"]["rendered_now"],
            json!(1),
            "{value}"
        );
    }
}
