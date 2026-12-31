//! `EditorBackend` implementation for the plug-in MCP Hub.
//!
//! Requests are mapped to the same plugin command dispatch the UI uses
//! (`get_timeline_state_lite`, `get_param_frames`, ...) through the external
//! request path. The v1 surface is read-only; every other tool returns a
//! structured `MCP_UNSUPPORTED_IN_PLUGIN` error.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hifishifter_mcp::contract::*;
use hifishifter_mcp::guide;
use hifishifter_mcp::EditorBackend;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::targets::{self, Target, TargetKind};
use super::{Shared, TargetPermissions};

const COMMAND_TIMEOUT: Duration = Duration::from_secs(15);

pub(crate) struct PluginBackend {
    shared: Arc<Shared>,
}

impl PluginBackend {
    pub(crate) fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }
}

/// A host undo block held across one MCP edit. The anchor is added only after
/// the edit actually committed, so rejected/no-op batches never create an empty
/// host undo step. `finish_request` runs from Drop on every error path.
struct HostUndoGuard {
    document: Arc<crate::render::document::DocumentSession>,
    id: u64,
}

impl HostUndoGuard {
    fn begin(target: &Target, label: &str) -> Result<Option<Self>, String> {
        let Some(document) = target.session.document() else {
            return Ok(None);
        };
        let Some(host) = target.owner.project_history_host() else {
            return Ok(None);
        };
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        document.host_undo.set_label(&format!("Agent {label}"));
        let alive = document.clone();
        document
            .host_undo
            .begin_request("hfs-mcp", id, true, false, false, &host, &|| {
                alive.is_alive()
            })?;
        Ok(Some(Self { document, id }))
    }

    fn mark_anchor(&self) {
        self.document.host_undo.mark_active_anchor();
    }
}

impl Drop for HostUndoGuard {
    fn drop(&mut self) {
        self.document.host_undo.finish_request("hfs-mcp", self.id);
    }
}

impl EditorBackend for PluginBackend {
    fn surface(&self) -> McpSurface {
        McpSurface::Plugin
    }

    fn execute(&self, request: EditorRequest) -> Pin<Box<dyn Future<Output = Value> + Send>> {
        self.execute_for_session("", CancellationToken::new(), request)
    }

    fn execute_for_session(
        &self,
        session_id: &str,
        cancel: CancellationToken,
        request: EditorRequest,
    ) -> Pin<Box<dyn Future<Output = Value> + Send>> {
        let shared = self.shared.clone();
        let session_id = session_id.to_owned();
        Box::pin(async move {
            let tool = request.tool_name().to_owned();
            let phase = request.activity_phase().to_owned();
            let label = request.label().map(str::to_owned);
            let call_id = match shared.try_begin_call(&session_id, &tool, &phase, label.clone()) {
                Ok(call_id) => call_id,
                Err(error) => return error,
            };
            super::hub::notify_activity_changed();
            let outcome = handle(&shared, &session_id, cancel, request).await;
            let ok = outcome.get("ok").and_then(Value::as_bool) != Some(false);
            let code = outcome
                .get("code")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let revision = outcome
                .get("revision")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let duration_ms = outcome.get("duration_ms").and_then(Value::as_u64);
            let output_paths = hifishifter_mcp::activity::result_output_paths(&outcome);
            shared.finish_call(call_id, ok, code, duration_ms, revision, output_paths);
            super::hub::notify_activity_changed();
            if ok
                && tool == "hfs_edit"
                && outcome.get("committed").and_then(Value::as_bool) == Some(true)
            {
                let history_backend = super::hub::history_backend_for_binding(&shared, &session_id);
                super::hub::notify_agent_edit_applied(
                    &label,
                    &outcome,
                    &session_id,
                    history_backend,
                );
            }
            outcome
        })
    }

    fn session_opened(&self, session_id: &str) {
        self.shared.session_opened(session_id);
        super::hub::notify_activity_changed();
        super::hub::broadcast_status();
    }

    fn session_closed(&self, session_id: &str) {
        self.shared.clear_session(session_id);
        super::hub::notify_activity_changed();
        super::hub::broadcast_status();
    }
}

fn failure(code: McpErrorCode, message: impl Into<String>, details: Value) -> Value {
    json!({
        "ok": false,
        "code": code.as_str(),
        "message": message.into(),
        "details": details,
    })
}

fn unavailable_tool(tool: &str, reason: &str) -> Value {
    failure(
        McpErrorCode::McpUnsupportedInPlugin,
        format!("{tool} is not supported by the plug-in MCP surface in this version: {reason}"),
        json!({
            "tool": tool,
            "surface": "plugin",
            "retryable": false,
            "next_action": "Read hfs_get_context.tool_availability and use only tools listed as supported."
        }),
    )
}

/// Operations the plug-in MCP surface can commit without the DAW host, per
/// target kind. This list must match `operation_support_failure` exactly.
const ARA_EDIT_OPERATIONS: [&str; 5] = [
    "write_curve",
    "restore_curve",
    "transform_curve",
    "set_static",
    "patch_track",
];

const CAPTURE_EDIT_OPERATIONS: [&str; 7] = [
    "write_curve",
    "restore_curve",
    "transform_curve",
    "set_static",
    "patch_track",
    "set_tempo",
    "set_param_blocks",
];

fn edit_operations_for(kind: TargetKind) -> &'static [&'static str] {
    match kind {
        TargetKind::AraDocument => &ARA_EDIT_OPERATIONS,
        TargetKind::Capture => &CAPTURE_EDIT_OPERATIONS,
    }
}

fn edit_note(kind: TargetKind) -> &'static str {
    match kind {
        TargetKind::AraDocument => {
            "After the user grants edit_document for this target: curves, static parameters and track mix state are writable. Host-owned geometry, MIDI, tempo and project-length operations fail the whole batch with MCP_HOST_CAPABILITY_UNAVAILABLE."
        }
        TargetKind::Capture => {
            "After the user grants edit_document for this Capture target: curves, static parameters, track mix/metadata, tempo and parameter-block edits are writable. Clip/track geometry, MIDI and project-length operations fail the whole batch with MCP_HOST_CAPABILITY_UNAVAILABLE."
        }
    }
}

fn tool_availability(kind: TargetKind, transport_control: bool, local_history: bool) -> Value {
    let supported = |extra: Value| -> Value {
        let mut object = json!({"supported": true});
        if let (Some(map), Some(extra_map)) = (object.as_object_mut(), extra.as_object()) {
            for (key, value) in extra_map {
                map.insert(key.clone(), value.clone());
            }
        }
        object
    };
    let unsupported = |reason: &str| -> Value {
        json!({
            "supported": false,
            "code": McpErrorCode::McpUnsupportedInPlugin.as_str(),
            "reason": reason
        })
    };
    json!({
        "hfs_get_context": supported(json!({})),
        "hfs_list_targets": supported(json!({})),
        "hfs_use_target": supported(json!({})),
        "hfs_get_edit_capabilities": supported(json!({"summary": true})),
        "hfs_query": supported(json!({"kinds": ["timeline","tracks","clips","playback","settings","history","render","notebook","curve","static","midi_take"]})),
        "hfs_get_guide": supported(json!({})),
        "hfs_wait_ready": supported(json!({"targets": ["pitch_analysis","clip_render"]})),
        "hfs_edit": supported(json!({
            "operations": edit_operations_for(kind),
            "permission": "edit_document",
            "expected_revision_required": true,
            "expected_scope_supported": false,
            "note": edit_note(kind)
        })),
        "hfs_history": supported(json!({
            "permission": "edit_document",
            "local_history_only": local_history,
            "available": true,
            "note": if local_history {
                "Undo/redo Agent steps on this local-history target."
            } else {
                "This target's undo stack belongs to the DAW host and returns MCP_HOST_CAPABILITY_UNAVAILABLE; use the DAW's own undo."
            }
        })),
        "hfs_transport": supported(json!({
            "permission": "control_ui",
            "requires_host_capability": "transport_control",
            "available": transport_control,
            "actions": ["play", "stop", "seek"],
            "reason": if transport_control { Value::Null } else { json!("this host does not expose transport_control") }
        })),
        "hfs_save_project": unsupported("the plug-in has no .hshp project; save the DAW project instead"),
        "hfs_project": unsupported("project lifecycle belongs to the DAW host"),
        "hfs_set_workspace": supported(json!({
            "note": "Per-MCP-session local output workspace inside an authorized file root or the plug-in private output directory. Files only; never edits the target."
        })),
        "hfs_settings": supported(json!({
            "permission_for_writes": "edit_document",
            "writes": ["set_project_stretch"]
        })),
        "hfs_editor_view": supported(json!({
            "permission_for_writes": "control_ui",
            "requires_view_attached": true
        })),
        "hfs_render_preview": supported(json!({
            "max_duration_sec": 30,
            "permission_for_files": ["file_roots", "allow_overwrite"],
            "note": "Bounded <=30 s WAV preview of this target's mapped timeline, written locally to an authorized path or a workspace job directory. One render at a time; cancellable."
        })),
        "hfs_notebook": supported(json!({
            "permission_for_writes": "edit_document"
        })),
        "hfs_voicebank_open": unsupported("voicebank is an App-only workflow"),
        "hfs_voicebank_query": unsupported("voicebank is an App-only workflow"),
        "hfs_plan_syllables": unsupported("voicebank planning is an App-only workflow"),
        "hfs_plan_reference_pitch": unsupported("reference pitch planning is an App-only workflow"),
        "hfs_plan_arrangement": unsupported("arrangement planning is an App-only workflow"),
        "hfs_compare_preview": unsupported("preview compare is an App-only workflow"),
        "hfs_export_audio": supported(json!({
            "permission_for_files": ["file_roots", "allow_overwrite"],
            "formats": ["wav", "mp3", "flac"],
            "note": "Exports this target's mapped timeline (explicit track_ids) to an authorized local path. Split-track export, media collection, project copy and voicebank fields are rejected as MCP_UNSUPPORTED_IN_PLUGIN."
        })),
        "hfs_voicebank_review": unsupported("voicebank review is an App-only workflow"),
        "hfs_export_midi": supported(json!({
            "permission_for_files": ["file_roots", "allow_overwrite"],
            "note": "Exports one MIDI take (optionally selected note_indices) to an authorized .mid/.midi path."
        })),
        "hfs_export_pitch_midi": supported(json!({
            "permission_for_files": ["file_roots", "allow_overwrite"],
            "note": "Exports edited pitch curves (pitch-line, not a MIDI take) with GAME-backed smart segmentation; read-only for the project."
        })),
        "hfs_preview_pitch_midi_export": supported(json!({
            "note": "Read-only preview of pitch-line MIDI export coverage and GAME window count; no audio read or inference."
        }))
    })
}

fn target_summary(shared: &Shared, target: &Target) -> Value {
    let bootstrap = crate::editor::bootstrap_capabilities(Some(&target.owner), "mcp");
    let permissions = shared.permissions(&target.target_id);
    json!({
        "target_id": target.target_id,
        "name": target.display_name(),
        "kind": target.kind().as_str(),
        "surface": "plugin",
        "host_kind": bootstrap.get("hostKind").cloned().unwrap_or(json!("ara_only")),
        "view_attached": target.owner.view_attached(),
        "permissions": permissions.to_json(),
        "revision": target.session.mcp_revision(),
        "document_id": target.document_id(),
        "capabilities_summary": {
            "edit": permissions.edit_document,
            "control_ui": permissions.control_ui,
            "files": permissions.file_roots,
            "history_backend": bootstrap.get("historyBackend").cloned().unwrap_or(json!("local")),
            "transport_control": bootstrap.get("transportControl").cloned().unwrap_or(json!(false)),
        },
        "bound_sessions": shared.bound_sessions(&target.target_id),
    })
}

fn target_info(shared: &Shared, target: &Target, bound: bool) -> Value {
    let mut value = target_summary(shared, target);
    if let Some(object) = value.as_object_mut() {
        object.insert("is_bound".into(), json!(bound));
    }
    value
}

fn list_targets_value(shared: &Shared, session_id: &str) -> Value {
    let bound = shared.binding(session_id);
    let targets = targets::list();
    let items: Vec<Value> = targets
        .iter()
        .map(|target| {
            target_info(
                shared,
                target,
                bound.as_deref() == Some(target.target_id.as_str()),
            )
        })
        .collect();
    json!({
        "ok": true,
        "surface": "plugin",
        "targets": items,
        "bound_target_id": bound,
        "note": "A target is a live HiFiShifter editing session: an ARA document or a Capture session. When more than one target exists, call hfs_use_target; nothing is selected automatically."
    })
}

fn use_target_value(shared: &Shared, session_id: &str, request: UseTargetRequest) -> Value {
    let Some(target_id) = request.target_id else {
        shared.bind(session_id, None);
        return json!({"ok": true, "surface": "plugin", "bound_target_id": null});
    };
    let targets = targets::list();
    if let Some(target) = targets.iter().find(|target| target.target_id == target_id) {
        shared.bind(session_id, Some(target.target_id.clone()));
        json!({
            "ok": true,
            "surface": "plugin",
            "bound_target_id": target.target_id,
            "target": target_info(shared, target, true)
        })
    } else {
        failure(
            McpErrorCode::McpTargetGone,
            "the requested target is not a live editing session in this host process",
            json!({
                "requested_target_id": target_id,
                "available_target_ids": targets.iter().map(|target| target.target_id.clone()).collect::<Vec<_>>(),
                "retryable": false,
                "next_action": "Call hfs_list_targets and bind a live target with hfs_use_target."
            }),
        )
    }
}

/// Resolve the session's target. Unbound sessions auto-bind only when there is
/// exactly one target; more than one returns MCP_TARGET_REQUIRED with candidates.
pub(crate) fn resolve_target(
    shared: &Shared,
    session_id: &str,
) -> Result<(Target, &'static str), Value> {
    let targets = targets::list();
    if let Some(bound) = shared.binding(session_id) {
        if let Some(target) = targets.iter().find(|target| target.target_id == bound) {
            return Ok((target.clone(), "bound"));
        }
        shared.clear_session(session_id);
        return Err(failure(
            McpErrorCode::McpTargetGone,
            "the target bound to this MCP session is no longer available",
            json!({
                "target_id": bound,
                "retryable": false,
                "next_action": "Call hfs_list_targets and bind a live target with hfs_use_target."
            }),
        ));
    }
    match targets.len() {
        0 => Err(failure(
            McpErrorCode::McpTargetGone,
            "no HiFiShifter editing targets (ARA document or Capture session) are currently available in this host process",
            json!({
                "retryable": true,
                "next_action": "Open a HiFiShifter editor or finish a capture, then call hfs_list_targets again."
            }),
        )),
        1 => {
            let target = targets.into_iter().next().expect("length checked");
            shared.bind(session_id, Some(target.target_id.clone()));
            Ok((target, "sole"))
        }
        _ => Err(failure(
            McpErrorCode::McpTargetRequired,
            "more than one target exists; call hfs_use_target with a target_id for this MCP session",
            json!({
                "candidates": targets.iter().map(|target| target_summary(shared, target)).collect::<Vec<_>>(),
                "retryable": false,
                "next_action": "Call hfs_use_target with one of details.candidates[].target_id."
            }),
        )),
    }
}

fn unwrap_command_response(response: Value) -> Result<Value, String> {
    if response.get("ok").and_then(Value::as_bool) == Some(true) {
        Ok(response.get("value").cloned().unwrap_or(Value::Null))
    } else {
        Err(response
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("plugin command failed")
            .to_owned())
    }
}

/// Run one plugin command through the external request path and wait for its reply.
pub(crate) fn call_command(
    session: &crate::editor::session::EditorSession,
    command: &str,
    args: Value,
) -> Result<Value, String> {
    call_command_with_timeout(session, command, args, COMMAND_TIMEOUT)
}

/// Same as [`call_command`] with an explicit wait budget. Long-running slow-lane
/// exports (pitch-line MIDI with GAME inference) outlive the default 15 s.
pub(crate) fn call_command_with_timeout(
    session: &crate::editor::session::EditorSession,
    command: &str,
    args: Value,
    timeout: Duration,
) -> Result<Value, String> {
    let reply = session.submit_external(command, args)?;
    let response = reply.recv_timeout(timeout).map_err(|_| {
        format!(
            "plugin command {command} did not reply within {} ms",
            timeout.as_millis()
        )
    })?;
    unwrap_command_response(response)
}

pub(crate) fn command_error_value(tool: &str, error: String) -> Value {
    failure(
        McpErrorCode::EditorTaskFailed,
        format!("{tool} failed in the plug-in editor: {error}"),
        json!({"tool": tool, "retryable": false, "next_action": "Call hfs_get_context to inspect the editor state and revision."}),
    )
}

async fn handle(
    shared: &Arc<Shared>,
    session_id: &str,
    cancel: CancellationToken,
    request: EditorRequest,
) -> Value {
    if cancel.is_cancelled() {
        return failure(
            McpErrorCode::McpCancelled,
            "the MCP request was cancelled before it could run",
            json!({"retryable": true}),
        );
    }
    match request {
        EditorRequest::ListTargets(_) => list_targets_value(shared, session_id),
        EditorRequest::UseTarget(request) => use_target_value(shared, session_id, request),
        EditorRequest::Context => context_value(shared, session_id).await,
        EditorRequest::Guide(request) => guide_value(shared, session_id, request),
        EditorRequest::Capabilities(request) => {
            capabilities_value(shared, session_id, request).await
        }
        EditorRequest::Query(request) => query_value(shared, session_id, request).await,
        EditorRequest::Wait(request) => wait_value(shared, session_id, request, cancel).await,
        EditorRequest::Edit(request) => edit_value(shared, session_id, cancel, request).await,
        EditorRequest::History(request) => history_value(shared, session_id, request).await,
        EditorRequest::Settings(request) => settings_value(shared, session_id, request).await,
        EditorRequest::Notebook(request) => notebook_value(shared, session_id, request).await,
        EditorRequest::Transport(request) => transport_value(shared, session_id, request).await,
        EditorRequest::View(request) => view_value(shared, session_id, request).await,
        EditorRequest::Workspace(request) => {
            super::render::workspace_value(shared, session_id, request)
        }
        EditorRequest::RenderPreview(request) => {
            super::render::render_preview_value(shared, session_id, cancel, request).await
        }
        EditorRequest::ExportAudio(request) => {
            super::render::export_audio_value(shared, session_id, cancel, request).await
        }
        EditorRequest::ExportMidi(request) => {
            super::render::export_midi_value(shared, session_id, request).await
        }
        EditorRequest::ExportPitchMidi(request) => {
            super::render::export_pitch_midi_value(shared, session_id, cancel, request).await
        }
        EditorRequest::PreviewPitchMidiExport(request) => {
            super::render::preview_pitch_midi_export_value(shared, session_id, request).await
        }
        other => unavailable_tool(
            other.tool_name(),
            "this tool is not part of the plug-in v1 surface",
        ),
    }
}

async fn context_value(shared: &Arc<Shared>, session_id: &str) -> Value {
    let (target, selected_by) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let permissions = shared.permissions(&target.target_id);
    let bootstrap = crate::editor::bootstrap_capabilities(Some(&target.owner), "mcp");
    let kind = target.kind();
    let transport_control = bootstrap
        .get("transportControl")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let history_backend = bootstrap
        .get("historyBackend")
        .and_then(Value::as_str)
        .unwrap_or("local")
        .to_owned();
    let state = match call_command(&target.session, "plugin_get_apply_state", json!({})) {
        Ok(state) => state,
        Err(error) => command_error_value("plugin_get_apply_state", error),
    };
    json!({
        "ok": true,
        "surface": "plugin",
        "target": target_info(shared, &target, true),
        "selected_by": selected_by,
        "session_id": session_id,
        "revision": target.session.mcp_revision(),
        "scope_revisions": Value::Null,
        "scope_cas": false,
        "permissions": permissions.to_json(),
        "host_kind": bootstrap.get("hostKind").cloned().unwrap_or(json!("ara_only")),
        "host_capabilities": bootstrap.get("hostCapabilities").cloned().unwrap_or(json!({})),
        "transport_control": bootstrap.get("transportControl").cloned().unwrap_or(json!(false)),
        "history_backend": bootstrap.get("historyBackend").cloned().unwrap_or(json!("local")),
        "state": state,
        "guide_version": guide::GUIDE_VERSION,
        "guide_topics": guide::guide_topics(),
        "tool_availability": tool_availability(kind, transport_control, history_backend == "local"),
        "target_kind": kind.as_str(),
        "workspace": super::render::workspace_status(shared, session_id),
        "scope_note": "The plug-in surface has no per-root-track scope revisions in v1; expected_scope is unsupported. Use whole-document expected_revision for writes.",
        "next_actions": ["hfs_get_guide", "hfs_query", "hfs_get_edit_capabilities"]
    })
}

fn guide_value(shared: &Shared, session_id: &str, request: GuideRequest) -> Value {
    if let Some(format) = request.format.as_deref() {
        if !format.eq_ignore_ascii_case("markdown") && !format.eq_ignore_ascii_case("md") {
            return failure(
                McpErrorCode::InvalidArgument,
                "hfs_get_guide supports format=markdown only",
                json!({"supported_formats": ["markdown"]}),
            );
        }
    }
    let doc = if request.topic == "start" {
        Some(guide::plugin_start_document())
    } else {
        guide::guide_document(&request.topic)
    };
    let Some(doc) = doc else {
        return failure(
            McpErrorCode::InvalidArgument,
            format!("unknown guide topic '{}'", request.topic),
            json!({
                "topic": request.topic,
                "available_topics": guide::guide_topics(),
                "next_action": "Call hfs_get_guide with one of details.available_topics"
            }),
        );
    };
    let _ = shared;
    let _ = session_id;
    json!({
        "ok": true,
        "surface": "plugin",
        "topic": doc.topic,
        "title": doc.title,
        "format": "markdown",
        "guide_version": guide::GUIDE_VERSION,
        "resource_uri": format!("hifishifter://guide/{}", doc.topic),
        "markdown": doc.markdown,
        "note": "The plug-in surface may not support every tool mentioned in general workflow guides; check hfs_get_context.tool_availability."
    })
}

async fn capabilities_value(
    shared: &Arc<Shared>,
    session_id: &str,
    request: TargetRequest,
) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let timeline = match call_command(&target.session, "get_timeline_state_lite", json!({})) {
        Ok(value) => value,
        Err(error) => return command_error_value("hfs_get_edit_capabilities", error),
    };
    let all_tracks = timeline
        .get("tracks")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let tracks: Vec<Value> = all_tracks
        .iter()
        .filter(|track| {
            request
                .track_id
                .as_deref()
                .is_none_or(|wanted| track.get("id").and_then(Value::as_str) == Some(wanted))
        })
        .map(|track| {
            json!({
                "id": track.get("id").cloned().unwrap_or(Value::Null),
                "name": track.get("name").cloned().unwrap_or(Value::Null),
                "parent_id": track.get("parent_id").cloned().unwrap_or(Value::Null),
                "pitch_analysis_algo": track.get("pitch_analysis_algo").cloned().unwrap_or(Value::Null),
                "volume": track.get("volume").cloned().unwrap_or(Value::Null),
                "muted": track.get("muted").cloned().unwrap_or(Value::Null),
                "solo": track.get("solo").cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    if request.track_id.is_some() && tracks.is_empty() {
        return failure(
            McpErrorCode::TrackNotFound,
            "unknown target track",
            json!({"track_id": request.track_id, "retryable": false}),
        );
    }
    let bootstrap = crate::editor::bootstrap_capabilities(Some(&target.owner), "mcp");
    let kind = target.kind();
    let transport_control = bootstrap
        .get("transportControl")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let history_backend = bootstrap
        .get("historyBackend")
        .and_then(Value::as_str)
        .unwrap_or("local")
        .to_owned();
    let mut notes: Vec<&str> = vec![match kind {
        TargetKind::AraDocument => "hfs_edit commits curve, static parameter and track mix edits after the user grants edit_document for this target; every write requires expected_revision and an idempotency_key.",
        TargetKind::Capture => "hfs_edit commits curve, static parameter, track mix/metadata, tempo and parameter-block edits after the user grants edit_document for this Capture target; every write requires expected_revision and an idempotency_key.",
    }];
    notes.push(match kind {
        TargetKind::AraDocument => "Host-owned geometry, MIDI, tempo and project-length operations fail the whole batch with MCP_HOST_CAPABILITY_UNAVAILABLE.",
        TargetKind::Capture => "Capture geometry (clips/tracks), MIDI and project-length operations fail the whole batch with MCP_HOST_CAPABILITY_UNAVAILABLE.",
    });
    notes.push("Per-root-track scope revisions are not available on this surface; scope_revisions is null and expected_scope is rejected.");
    notes.push("Parameter descriptors are not expanded here in v1; query curves/static values with hfs_query(kind=curve|static).");
    let mut value = json!({
        "ok": true,
        "surface": "plugin",
        "revision": target.session.mcp_revision(),
        "scope_revisions": Value::Null,
        "scope_cas": false,
        "tracks": tracks,
        "track_count": all_tracks.len(),
        "host_kind": bootstrap.get("hostKind").cloned().unwrap_or(json!("ara_only")),
        "host_capabilities": bootstrap.get("hostCapabilities").cloned().unwrap_or(json!({})),
        "target_kind": kind.as_str(),
        "tool_availability": tool_availability(kind, transport_control, history_backend == "local"),
        "edit_supported": true,
        "edit_operations": edit_operations_for(kind),
        "edit_requires_permission": "edit_document",
        "notes": notes
    });
    if request.summary == Some(true) {
        if let Some(object) = value.as_object_mut() {
            object.insert("summary".into(), json!(true));
            object.insert("tracks".into(), json!(tracks.iter().map(|track| json!({
                "id": track.get("id").cloned().unwrap_or(Value::Null),
                "name": track.get("name").cloned().unwrap_or(Value::Null),
                "parent_id": track.get("parent_id").cloned().unwrap_or(Value::Null),
                "pitch_analysis_algo": track.get("pitch_analysis_algo").cloned().unwrap_or(Value::Null),
            })).collect::<Vec<_>>()));
        }
    }
    value
}

async fn query_value(shared: &Arc<Shared>, session_id: &str, request: QueryRequest) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let session = &target.session;
    let kind = request.kind.as_str();
    let revision = session.mcp_revision();
    let wrap = |data: Value| -> Value {
        json!({
            "ok": true,
            "surface": "plugin",
            "kind": kind,
            "revision": revision,
            "data": data,
        })
    };
    match request.kind {
        QueryKind::Timeline => match call_command(session, "get_timeline_state_lite", json!({})) {
            Ok(timeline) => wrap(timeline),
            Err(error) => command_error_value("hfs_query(timeline)", error),
        },
        QueryKind::Tracks | QueryKind::Clips => {
            let field = if matches!(request.kind, QueryKind::Tracks) {
                "tracks"
            } else {
                "clips"
            };
            match call_command(session, "get_timeline_state_lite", json!({})) {
                Ok(timeline) => {
                    let mut items = timeline
                        .get(field)
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default();
                    let offset = request.offset.unwrap_or(0);
                    if offset > 0 {
                        items = items.into_iter().skip(offset).collect();
                    }
                    if let Some(limit) = request.limit {
                        items.truncate(limit);
                    }
                    wrap(
                        json!({field: items, "total": timeline.get(field).and_then(Value::as_array).map(Vec::len).unwrap_or(0), "offset": offset}),
                    )
                }
                Err(error) => command_error_value("hfs_query", error),
            }
        }
        QueryKind::Playback => match call_command(session, "get_playback_state", json!({})) {
            Ok(value) => wrap(value),
            Err(error) => command_error_value("hfs_query(playback)", error),
        },
        QueryKind::Settings | QueryKind::Notebook => {
            match call_command(session, "get_project_meta", json!({})) {
                Ok(meta) => {
                    if matches!(request.kind, QueryKind::Notebook) {
                        wrap(
                            json!({"notes_markdown": meta.get("notes_markdown").cloned().unwrap_or(Value::Null)}),
                        )
                    } else {
                        wrap(meta)
                    }
                }
                Err(error) => command_error_value("hfs_query", error),
            }
        }
        QueryKind::History => match call_command(session, "get_history_state", json!({})) {
            Ok(value) => wrap(value),
            Err(error) => command_error_value("hfs_query(history)", error),
        },
        QueryKind::Render => match call_command(session, "plugin_get_apply_state", json!({})) {
            Ok(value) => wrap(value),
            Err(error) => command_error_value("hfs_query(render)", error),
        },
        QueryKind::Curve => {
            let Some(track_id) = request.track_id.clone().or(request.root_track_id.clone()) else {
                return failure(
                    McpErrorCode::InvalidArgument,
                    "hfs_query(kind=curve) requires track_id",
                    json!({"field": "track_id", "retryable": false}),
                );
            };
            let Some(param) = request.param.clone() else {
                return failure(
                    McpErrorCode::InvalidArgument,
                    "hfs_query(kind=curve) requires param",
                    json!({"field": "param", "retryable": false}),
                );
            };
            let start_frame = request.start_frame.unwrap_or(0);
            let frame_count = request.frame_count.unwrap_or(256).min(4096);
            match call_command(
                session,
                "get_param_frames",
                json!({
                    "trackId": track_id,
                    "param": param,
                    "startFrame": start_frame,
                    "frameCount": frame_count,
                }),
            ) {
                Ok(value) => wrap(value),
                Err(error) => command_error_value("hfs_query(curve)", error),
            }
        }
        QueryKind::Static => {
            let Some(track_id) = request.track_id.clone().or(request.root_track_id.clone()) else {
                return failure(
                    McpErrorCode::InvalidArgument,
                    "hfs_query(kind=static) requires track_id",
                    json!({"field": "track_id", "retryable": false}),
                );
            };
            let Some(param) = request.param.clone() else {
                return failure(
                    McpErrorCode::InvalidArgument,
                    "hfs_query(kind=static) requires param",
                    json!({"field": "param", "retryable": false}),
                );
            };
            match call_command(
                session,
                "get_static_param",
                json!({"trackId": track_id, "param": param}),
            ) {
                Ok(value) => wrap(value),
                Err(error) => command_error_value("hfs_query(static)", error),
            }
        }
        QueryKind::MidiTake => {
            let Some(clip_id) = request.clip_id.clone() else {
                return failure(
                    McpErrorCode::InvalidArgument,
                    "hfs_query(kind=midi_take) requires clip_id",
                    json!({"field": "clip_id", "retryable": false}),
                );
            };
            match call_command(
                session,
                "get_midi_take",
                json!({"clipId": clip_id, "takeId": request.take_id}),
            ) {
                Ok(value) => wrap(value),
                Err(error) => command_error_value("hfs_query(midi_take)", error),
            }
        }
        other => failure(
            McpErrorCode::McpUnsupportedInPlugin,
            format!(
                "hfs_query(kind={}) is not supported by the plug-in MCP surface in this version",
                other.as_str()
            ),
            json!({
                "kind": other.as_str(),
                "supported_kinds": ["timeline","tracks","clips","playback","settings","history","render","notebook","curve","static","midi_take"],
                "retryable": false,
            }),
        ),
    }
}

fn invalid_edit_argument(field: &str, message: &str) -> Value {
    failure(
        McpErrorCode::InvalidArgument,
        message,
        json!({"field": field, "retryable": false}),
    )
}

/// Pure request/permission validation for `hfs_edit` (before any target work).
fn edit_precheck(permissions: &TargetPermissions, request: &EditRequest) -> Option<Value> {
    if !permissions.edit_document {
        return Some(failure(
            McpErrorCode::McpReadOnly,
            "the user has not granted document editing for this target",
            json!({
                "permission": "edit_document",
                "retryable": false,
                "next_action": "The user must enable document editing for this target in the plug-in MCP dialog."
            }),
        ));
    }
    if request.idempotency_key.is_empty() || request.idempotency_key.len() > 128 {
        return Some(invalid_edit_argument(
            "idempotency_key",
            "idempotency_key must contain 1..128 characters",
        ));
    }
    if request.expected_revision.is_none() {
        return Some(invalid_edit_argument(
            "expected_revision",
            "expected_revision is required on the plug-in surface (expected_scope is not supported)",
        ));
    }
    if request.expected_scope.is_some() {
        return Some(failure(
            McpErrorCode::McpUnsupportedInPlugin,
            "expected_scope is not available on the plug-in surface",
            json!({
                "field": "expected_scope",
                "scope_cas": false,
                "next_action": "Use expected_revision from hfs_get_context."
            }),
        ));
    }
    if request.operations.is_empty() || request.operations.len() > 256 {
        return Some(invalid_edit_argument(
            "operations",
            "operations must contain 1..256 entries",
        ));
    }
    None
}

async fn edit_value(
    shared: &Arc<Shared>,
    session_id: &str,
    cancel: CancellationToken,
    request: EditRequest,
) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let permissions = shared.permissions(&target.target_id);
    if let Some(value) = edit_precheck(&permissions, &request) {
        let mut value = value;
        if value.get("code").and_then(Value::as_str) == Some(McpErrorCode::McpReadOnly.as_str()) {
            value["details"]["target_id"] = json!(target.target_id);
        }
        return value;
    }
    let hash = match serde_json::to_vec(&request) {
        Ok(bytes) => blake3::hash(&bytes).to_hex().to_string(),
        Err(error) => {
            return failure(
                McpErrorCode::SerializationFailed,
                format!("cannot hash the edit request: {error}"),
                json!({}),
            )
        }
    };
    let _gate = shared.edit_gate().await;
    {
        let mut ledger = shared.ledger();
        ledger.prune(Instant::now());
        if let Some(previous) =
            ledger.lookup(session_id, &target.target_id, &request.idempotency_key)
        {
            if previous.request_hash != hash {
                return failure(
                    McpErrorCode::IdempotencyConflict,
                    "idempotency_key was already used with a different request",
                    json!({"idempotency_key": request.idempotency_key, "retryable": false}),
                );
            }
            let mut value = previous.value.clone();
            value["replayed"] = json!(true);
            return value;
        }
    }
    if cancel.is_cancelled() {
        return failure(
            McpErrorCode::McpCancelled,
            "the edit was cancelled before it reached the target",
            json!({"retryable": true}),
        );
    }
    let args = match serde_json::to_value(&request) {
        Ok(value) => value,
        Err(error) => {
            return failure(
                McpErrorCode::SerializationFailed,
                error.to_string(),
                json!({}),
            )
        }
    };
    let label = request
        .label
        .clone()
        .filter(|label| !label.trim().is_empty())
        .unwrap_or_else(|| "mcp_edit".to_owned());
    let undo_guard = match HostUndoGuard::begin(&target, &label) {
        Ok(value) => value,
        Err(error) => {
            return failure(
                McpErrorCode::EditorTaskFailed,
                format!("cannot open a DAW undo step for this edit: {error}"),
                json!({
                    "retryable": true,
                    "next_action": "Retry after the DAW finishes its current undo operation, or undo the change from the DAW history."
                }),
            )
        }
    };
    let value = match call_command(&target.session, "plugin_mcp_edit", args) {
        Ok(value) => value,
        Err(error) => return command_error_value("hfs_edit", error),
    };
    if value.get("ok").and_then(Value::as_bool) == Some(true)
        && value.get("committed").and_then(Value::as_bool) == Some(true)
    {
        if let Some(guard) = &undo_guard {
            guard.mark_anchor();
        }
    }
    drop(undo_guard);
    if value.get("ok").and_then(Value::as_bool) == Some(true) {
        shared.ledger().record(super::EditLedgerEntry {
            session_id: session_id.to_owned(),
            target_id: target.target_id.clone(),
            key: request.idempotency_key.clone(),
            request_hash: hash,
            value: value.clone(),
            created_at: Instant::now(),
        });
    }
    value
}

fn permission_failure(
    permission: &str,
    code: McpErrorCode,
    target_id: &str,
    message: &str,
    next_action: &str,
) -> Value {
    failure(
        code,
        message,
        json!({
            "permission": permission,
            "target_id": target_id,
            "retryable": false,
            "next_action": next_action,
        }),
    )
}

fn request_json<T: serde::Serialize>(request: &T, tool: &str) -> Result<Value, Value> {
    serde_json::to_value(request).map_err(|error| {
        failure(
            McpErrorCode::SerializationFailed,
            format!("{tool} request could not be serialized: {error}"),
            json!({}),
        )
    })
}

async fn history_value(shared: &Arc<Shared>, session_id: &str, request: HistoryRequest) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    if !shared.permissions(&target.target_id).edit_document {
        return permission_failure(
            "edit_document",
            McpErrorCode::McpReadOnly,
            &target.target_id,
            "the user has not granted document editing for this target",
            "The user must enable document editing for this target in the plug-in MCP dialog.",
        );
    }
    let args = match request_json(&request, "hfs_history") {
        Ok(value) => value,
        Err(value) => return value,
    };
    match call_command(&target.session, "plugin_mcp_history", args) {
        Ok(value) => value,
        Err(error) => command_error_value("hfs_history", error),
    }
}

async fn settings_value(shared: &Arc<Shared>, session_id: &str, request: SettingsRequest) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let is_read = matches!(&request.change, SettingsChange::Read);
    if !is_read && !shared.permissions(&target.target_id).edit_document {
        return permission_failure(
            "edit_document",
            McpErrorCode::McpReadOnly,
            &target.target_id,
            "the user has not granted document editing for this target",
            "The user must enable document editing for this target in the plug-in MCP dialog.",
        );
    }
    let args = match request_json(&request, "hfs_settings") {
        Ok(value) => value,
        Err(value) => return value,
    };
    match call_command(&target.session, "plugin_mcp_settings", args) {
        Ok(value) => value,
        Err(error) => command_error_value("hfs_settings", error),
    }
}

async fn notebook_value(shared: &Arc<Shared>, session_id: &str, request: NotebookRequest) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    let is_read = matches!(&request.action, NotebookAction::Read);
    if !is_read && !shared.permissions(&target.target_id).edit_document {
        return permission_failure(
            "edit_document",
            McpErrorCode::McpReadOnly,
            &target.target_id,
            "the user has not granted document editing for this target",
            "The user must enable document editing for this target in the plug-in MCP dialog.",
        );
    }
    let args = match request_json(&request, "hfs_notebook") {
        Ok(value) => value,
        Err(value) => return value,
    };
    match call_command(&target.session, "plugin_mcp_notebook", args) {
        Ok(value) => value,
        Err(error) => command_error_value("hfs_notebook", error),
    }
}

fn host_playback_failure(error: String) -> Value {
    failure(
        McpErrorCode::EditorTaskFailed,
        format!("the DAW host rejected the playback request: {error}"),
        json!({
            "retryable": true,
            "next_action": "Try the DAW transport controls; the host may have revoked or delayed the ARA playback lease."
        }),
    )
}

async fn transport_value(
    shared: &Arc<Shared>,
    session_id: &str,
    request: TransportRequest,
) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    if !shared.permissions(&target.target_id).control_ui {
        return permission_failure(
            "control_ui",
            McpErrorCode::McpUiControlDisabled,
            &target.target_id,
            "the user has not granted selection and playback control for this target",
            "The user must enable selection and playback control for this target in the plug-in MCP dialog.",
        );
    }
    if let Some(position) = request.position_sec {
        if !position.is_finite() || !(0.0..=86_400.0).contains(&position) {
            return failure(
                McpErrorCode::InvalidArgument,
                "position_sec must be finite and within 0..=86400",
                json!({"field": "position_sec", "retryable": false}),
            );
        }
    }
    let bootstrap = crate::editor::bootstrap_capabilities(Some(&target.owner), "mcp");
    if bootstrap.get("transportControl").and_then(Value::as_bool) != Some(true) {
        return failure(
            McpErrorCode::McpHostCapabilityUnavailable,
            "the DAW host does not expose ARA playback control for this target",
            json!({
                "capability": "transport_control",
                "retryable": false,
                "next_action": "Use the DAW transport controls."
            }),
        );
    }
    let Some(playback) = target.owner.host_playback() else {
        return failure(
            McpErrorCode::McpHostCapabilityUnavailable,
            "the DAW host has not granted an ARA playback request lease for this target",
            json!({
                "capability": "transport_control",
                "retryable": true,
                "next_action": "Use the DAW transport controls, or retry after the host publishes a playback lease."
            }),
        );
    };
    let clock = target.owner.host_clock();
    let action = match &request.action {
        TransportAction::Play => "play",
        TransportAction::Stop => "stop",
        TransportAction::Seek => "seek",
    };
    let queued = match request.action {
        TransportAction::Play => {
            if let Some(position) = request.position_sec {
                if let Some(clock) = &clock {
                    clock.request_seek(position);
                }
                // 【优先原生 SetEditCurPos2】ARA 的 SetPosition 在 REAPER 停止态会起播
                // （与 GUI 的 set_transport 同一条路，见 client.rs）。
                match target.owner.seek_edit_cursor_native(position) {
                    Ok(true) => {}
                    Ok(false) => {
                        if let Err(error) = crate::editor::host_threads::request_host_playback(
                            &playback,
                            crate::editor::host_threads::PlaybackRequest::SetPosition(position),
                        ) {
                            return host_playback_failure(error);
                        }
                    }
                    Err(error) => return host_playback_failure(error),
                }
                target.owner.refresh_host_transport();
                if let Err(error) = call_command(
                    &target.session,
                    "set_transport",
                    json!({"playheadSec": position}),
                ) {
                    return command_error_value("hfs_transport", error);
                }
            }
            match crate::editor::host_threads::request_host_playback(
                &playback,
                crate::editor::host_threads::PlaybackRequest::Start,
            ) {
                Ok(queued) => queued,
                Err(error) => return host_playback_failure(error),
            }
        }
        TransportAction::Stop => {
            let position = clock.as_ref().map(|clock| clock.read().0).unwrap_or(0.0);
            match crate::editor::host_threads::request_host_playback(
                &playback,
                crate::editor::host_threads::PlaybackRequest::StopAtPosition(position),
            ) {
                Ok(queued) => queued,
                Err(error) => return host_playback_failure(error),
            }
        }
        TransportAction::Seek => {
            let Some(position) = request.position_sec else {
                return failure(
                    McpErrorCode::InvalidArgument,
                    "hfs_transport(action=seek) requires position_sec",
                    json!({"field": "position_sec", "retryable": false}),
                );
            };
            if let Some(clock) = &clock {
                clock.request_seek(position);
            }
            let queued = match target.owner.seek_edit_cursor_native(position) {
                Ok(true) => true,
                Ok(false) => match crate::editor::host_threads::request_host_playback(
                    &playback,
                    crate::editor::host_threads::PlaybackRequest::SetPosition(position),
                ) {
                    Ok(queued) => queued,
                    Err(error) => return host_playback_failure(error),
                },
                Err(error) => return host_playback_failure(error),
            };
            target.owner.refresh_host_transport();
            if let Err(error) = call_command(
                &target.session,
                "set_transport",
                json!({"playheadSec": position}),
            ) {
                return command_error_value("hfs_transport", error);
            }
            queued
        }
    };
    let playback_state =
        call_command(&target.session, "get_playback_state", json!({})).unwrap_or(Value::Null);
    json!({
        "ok": true,
        "surface": "plugin",
        "action": action,
        "queued": queued,
        "position_sec": request.position_sec,
        "revision": target.session.mcp_revision(),
        "playback": playback_state,
        "note": "The DAW host executes queued ARA playback requests; poll hfs_query(kind=playback) for the settled position."
    })
}

fn view_request_is_write(request: &ViewRequest) -> bool {
    request.selected_track_id.is_some()
        || request.selected_clip_id.is_some()
        || request.active_param.is_some()
        || request.reference_root_track_ids.is_some()
        || request.tool_mode.is_some()
        || request.focus_start_sec.is_some()
        || request.focus_end_sec.is_some()
        || request.seek_playhead.is_some()
}

async fn view_value(shared: &Arc<Shared>, session_id: &str, request: ViewRequest) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    if view_request_is_write(&request) && !shared.permissions(&target.target_id).control_ui {
        return permission_failure(
            "control_ui",
            McpErrorCode::McpUiControlDisabled,
            &target.target_id,
            "the user has not granted selection and playback control for this target",
            "The user must enable selection and playback control for this target in the plug-in MCP dialog.",
        );
    }
    for (field, value) in [
        ("focus_start_sec", request.focus_start_sec),
        ("focus_end_sec", request.focus_end_sec),
    ] {
        if let Some(value) = value {
            if !value.is_finite() || !(0.0..=86_400.0).contains(&value) {
                return failure(
                    McpErrorCode::InvalidArgument,
                    format!("{field} must be finite and within 0..=86400"),
                    json!({"field": field, "retryable": false}),
                );
            }
        }
    }
    if let (Some(start), Some(end)) = (request.focus_start_sec, request.focus_end_sec) {
        if end <= start {
            return failure(
                McpErrorCode::InvalidArgument,
                "focus_end_sec must exceed focus_start_sec",
                json!({"field": "focus_end_sec", "retryable": false}),
            );
        }
    }
    if !target.owner.view_attached() {
        return failure(
            McpErrorCode::ViewUnavailable,
            "no HiFiShifter editor view is attached to this target",
            json!({
                "target_id": target.target_id,
                "retryable": true,
                "next_action": "Open the HiFiShifter editor window for this target, then retry hfs_editor_view."
            }),
        );
    }
    let mut request_value = match serde_json::to_value(&request) {
        Ok(Value::Object(mut object)) => {
            object.retain(|_, value| !value.is_null());
            Value::Object(object)
        }
        Ok(value) => value,
        Err(error) => {
            return failure(
                McpErrorCode::SerializationFailed,
                format!("hfs_editor_view request could not be serialized: {error}"),
                json!({}),
            )
        }
    };
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let request_id = format!(
        "plugin-view-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let Some(receiver) = shared.register_view_request(request_id.clone()) else {
        return failure(
            McpErrorCode::ViewBusy,
            "the editor already has the maximum number of pending view requests",
            json!({"retryable": true}),
        );
    };
    target
        .session
        .emit_mcp_view_request(&request_id, std::mem::take(&mut request_value));
    let outcome = tokio::time::timeout(Duration::from_secs(5), receiver).await;
    shared.cancel_view_request(&request_id);
    match outcome {
        Ok(Ok(mut value)) => {
            if let Some(object) = value.as_object_mut() {
                object.insert("surface".into(), json!("plugin"));
                object.insert("revision".into(), json!(target.session.mcp_revision()));
            }
            value
        }
        Ok(Err(_)) => failure(
            McpErrorCode::ViewUnavailable,
            "the editor view dropped the pending request",
            json!({"retryable": true}),
        ),
        Err(_) => failure(
            McpErrorCode::ViewUnavailable,
            "the editor view did not acknowledge the request within 5 seconds",
            json!({"retryable": true}),
        ),
    }
}

async fn wait_value(
    shared: &Arc<Shared>,
    session_id: &str,
    request: WaitRequest,
    cancel: CancellationToken,
) -> Value {
    let (target, _) = match resolve_target(shared, session_id) {
        Ok(value) => value,
        Err(value) => return value,
    };
    if request
        .targets
        .iter()
        .any(|target| matches!(target, WaitTarget::GuiView))
    {
        return failure(
            McpErrorCode::McpUnsupportedInPlugin,
            "hfs_wait_ready(gui_view) is an App-only target; the plug-in has no synced GUI view state",
            json!({"target": "gui_view", "retryable": false}),
        );
    }
    let timeout_ms = request.timeout_ms.unwrap_or(5000).min(30_000);
    let started = Instant::now();
    loop {
        let state = match call_command(&target.session, "plugin_get_apply_state", json!({})) {
            Ok(value) => value,
            Err(error) => return command_error_value("hfs_wait_ready", error),
        };
        let pending = state
            .get("pending")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let analysis_pending = state
            .get("analysis_pending")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let ready = request.targets.iter().all(|target| match target {
            WaitTarget::PitchAnalysis => !analysis_pending,
            WaitTarget::ClipRender => !pending,
            WaitTarget::GuiView => false,
        });
        if ready {
            return json!({
                "ok": true,
                "surface": "plugin",
                "ready": true,
                "waited_ms": started.elapsed().as_millis() as u64,
                "state": state,
                "revision": target.session.mcp_revision(),
            });
        }
        if started.elapsed().as_millis() as u64 >= timeout_ms {
            return failure(
                McpErrorCode::WaitTimeout,
                "the plug-in editor did not reach the requested ready state before the timeout",
                json!({
                    "timeout_ms": timeout_ms,
                    "state": state,
                    "retryable": true,
                    "next_action": "Call hfs_wait_ready again with a longer timeout, or read hfs_query(kind=render)."
                }),
            );
        }
        if cancel.is_cancelled() {
            return failure(
                McpErrorCode::McpCancelled,
                "hfs_wait_ready was cancelled",
                json!({"retryable": true}),
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capture_owner_for_backend_test() -> Arc<crate::render::extension::ExtensionOwner> {
        let owner = Arc::new(crate::render::extension::ExtensionOwner::default());
        owner.set_setup_sample_rate(48_000.0);
        owner.note_binding_window_closed_without_ara();
        owner
    }

    fn block_on<F: Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime")
            .block_on(future)
    }

    fn backend() -> PluginBackend {
        PluginBackend::new(Arc::new(Shared::default()))
    }

    fn request(backend: &PluginBackend, request: EditorRequest) -> Value {
        block_on(backend.execute_for_session("test-session", CancellationToken::new(), request))
    }

    #[test]
    fn list_targets_works_without_any_live_document() {
        let value = request(
            &backend(),
            EditorRequest::ListTargets(ListTargetsRequest::default()),
        );
        assert_eq!(value["ok"], true);
        assert_eq!(value["surface"], "plugin");
        assert!(value["targets"].is_array());
    }

    #[test]
    fn context_without_a_target_reports_mcp_target_gone() {
        let value = request(&backend(), EditorRequest::Context);
        if value["ok"] == true {
            // A leaked owner from another test would be a target; the error path
            // is what this test pins. Skip when the process has a live document.
            return;
        }
        assert_eq!(value["code"], "MCP_TARGET_GONE");
        assert_eq!(value["details"]["retryable"], true);
    }

    #[test]
    fn edit_without_a_live_target_reports_target_gone() {
        let edit = EditRequest {
            expected_revision: Some("plugin:0:0:0:0:0:0:0:0".into()),
            expected_scope: None,
            idempotency_key: "k".into(),
            label: None,
            operations: Vec::new(),
        };
        let value = request(&backend(), EditorRequest::Edit(edit));
        if value["ok"] == true {
            // A leaked owner from another test would be a target.
            return;
        }
        assert_eq!(value["code"], "MCP_TARGET_GONE");
    }

    #[test]
    fn plugin_start_guide_is_surface_specific() {
        let value = request(
            &backend(),
            EditorRequest::Guide(GuideRequest {
                topic: "start".into(),
                format: None,
            }),
        );
        assert_eq!(value["ok"], true);
        assert_eq!(value["surface"], "plugin");
        let markdown = value["markdown"].as_str().unwrap_or_default();
        assert!(markdown.contains("hfs_list_targets"), "{markdown}");
        assert!(markdown.contains("MCP_TARGET_REQUIRED"), "{markdown}");
        assert!(markdown.contains("默认只读"), "{markdown}");
    }

    #[test]
    fn capture_context_reports_capture_kind_and_target_availability() {
        let shared = Arc::new(Shared::default());
        let backend = PluginBackend::new(shared.clone());
        let owner = capture_owner_for_backend_test();
        let _lease = crate::editor::routing::RouteLease::new(&owner);
        let session = owner.editor_session().expect("capture session");
        let target_id = session.mcp_target_id().expect("capture target id");
        shared.bind("test-session", Some(target_id));
        let value = request(&backend, EditorRequest::Context);
        assert_eq!(value["ok"], true, "{value}");
        assert_eq!(value["target_kind"], "capture");
        assert_eq!(value["host_kind"], "capture");
        assert_eq!(value["history_backend"], "local");
        assert_eq!(value["transport_control"], false);
        assert_eq!(
            value["tool_availability"]["hfs_transport"]["available"],
            false
        );
        assert_eq!(
            value["tool_availability"]["hfs_history"]["local_history_only"],
            true
        );
        let operations = value["tool_availability"]["hfs_edit"]["operations"]
            .as_array()
            .expect("capture edit operations");
        assert!(operations.iter().any(|op| op == "set_tempo"));
        assert!(!operations.iter().any(|op| op == "move_clip"));
        assert_eq!(value["selected_by"], "bound");
        session.close();
    }

    #[test]
    fn tool_availability_marks_edit_supported_and_project_unsupported() {
        let availability = tool_availability(TargetKind::AraDocument, true, true);
        assert_eq!(availability["hfs_edit"]["supported"], true);
        let operations = availability["hfs_edit"]["operations"]
            .as_array()
            .expect("edit operations");
        assert!(operations.iter().any(|op| op == "write_curve"));
        assert!(operations.iter().any(|op| op == "patch_track"));
        assert!(!operations.iter().any(|op| op == "move_clip"));
        assert_eq!(availability["hfs_query"]["supported"], true);
        assert_eq!(availability["hfs_list_targets"]["supported"], true);
        assert_eq!(availability["hfs_project"]["supported"], false);
        assert_eq!(availability["hfs_export_pitch_midi"]["supported"], true);
        assert_eq!(
            availability["hfs_preview_pitch_midi_export"]["supported"],
            true
        );
    }

    #[test]
    fn host_owned_operations_fail_with_capability_unavailable() {
        let value = crate::editor::session::mcp_edit::operation_support_failure(
            0,
            &Operation::MoveClip {
                clip_id: "clip".into(),
                track_id: None,
                start_sec: 1.0,
            },
            TargetKind::AraDocument,
        )
        .expect("move_clip must be rejected");
        assert_eq!(value["code"], "MCP_HOST_CAPABILITY_UNAVAILABLE");
        assert_eq!(value["details"]["operation"], "move_clip");
        assert_eq!(value["details"]["capability"], "host_geometry_write");
        assert_eq!(value["details"]["index"], 0);

        let value = crate::editor::session::mcp_edit::operation_support_failure(
            1,
            &Operation::PatchTrack {
                track_id: "track".into(),
                patch: TrackPatch {
                    name: Some("renamed".into()),
                    ..Default::default()
                },
            },
            TargetKind::AraDocument,
        )
        .expect("track rename must be rejected");
        assert_eq!(value["code"], "MCP_HOST_CAPABILITY_UNAVAILABLE");

        assert!(crate::editor::session::mcp_edit::operation_support_failure(
            0,
            &Operation::PatchTrack {
                track_id: "track".into(),
                patch: TrackPatch {
                    muted: Some(true),
                    ..Default::default()
                },
            },
            TargetKind::AraDocument,
        )
        .is_none());

        // Capture additionally allows track metadata, tempo and parameter blocks
        // that the ARA surface must keep rejecting.
        assert!(crate::editor::session::mcp_edit::operation_support_failure(
            0,
            &Operation::PatchTrack {
                track_id: "track".into(),
                patch: TrackPatch {
                    name: Some("renamed".into()),
                    ..Default::default()
                },
            },
            TargetKind::Capture,
        )
        .is_none());
        assert!(crate::editor::session::mcp_edit::operation_support_failure(
            0,
            &Operation::SetTempo {
                points: vec![],
                bar_offset_sec: None,
                pickup_beats: None
            },
            TargetKind::Capture,
        )
        .is_none());
        assert!(crate::editor::session::mcp_edit::operation_support_failure(
            0,
            &Operation::SetTempo {
                points: vec![],
                bar_offset_sec: None,
                pickup_beats: None
            },
            TargetKind::AraDocument,
        )
        .is_some());
        let geometry = crate::editor::session::mcp_edit::operation_support_failure(
            0,
            &Operation::MoveClip {
                clip_id: "clip".into(),
                track_id: None,
                start_sec: 1.0,
            },
            TargetKind::Capture,
        )
        .expect("Capture geometry is still rejected");
        assert_eq!(geometry["code"], "MCP_HOST_CAPABILITY_UNAVAILABLE");
    }

    #[test]
    fn capture_tool_availability_is_local_history_and_has_no_transport() {
        let availability = tool_availability(TargetKind::Capture, false, true);
        assert_eq!(availability["hfs_transport"]["available"], false);
        assert_eq!(availability["hfs_history"]["local_history_only"], true);
        assert_eq!(availability["hfs_edit"]["expected_scope_supported"], false);
        let operations = availability["hfs_edit"]["operations"]
            .as_array()
            .expect("capture edit operations");
        assert!(operations.iter().any(|op| op == "set_tempo"));
        assert!(operations.iter().any(|op| op == "set_param_blocks"));
        assert!(!operations.iter().any(|op| op == "move_clip"));
    }

    #[test]
    fn edit_ledger_is_scoped_to_session_and_target_and_conflicts_on_hash() {
        let shared = Shared::default();
        shared.ledger().record(super::super::EditLedgerEntry {
            session_id: "s1".into(),
            target_id: "doc:1:1".into(),
            key: "k".into(),
            request_hash: "h1".into(),
            value: serde_json::json!({"ok": true}),
            created_at: Instant::now(),
        });
        assert!(shared.ledger().lookup("s1", "doc:1:1", "k").is_some());
        assert!(shared.ledger().lookup("s2", "doc:1:1", "k").is_none());
        assert!(shared.ledger().lookup("s1", "doc:1:2", "k").is_none());
        shared.reset();
        assert!(shared.ledger().lookup("s1", "doc:1:1", "k").is_none());
    }

    #[test]
    fn use_target_unknown_id_returns_target_gone() {
        let value = request(
            &backend(),
            EditorRequest::UseTarget(UseTargetRequest {
                target_id: Some("doc:0:999999".into()),
            }),
        );
        assert_eq!(value["ok"], false);
        assert_eq!(value["code"], "MCP_TARGET_GONE");
    }

    #[test]
    fn use_target_null_unbinds_without_error() {
        let value = request(
            &backend(),
            EditorRequest::UseTarget(UseTargetRequest { target_id: None }),
        );
        assert_eq!(value["ok"], true);
        assert!(value["bound_target_id"].is_null());
    }

    fn edit_request() -> EditRequest {
        EditRequest {
            expected_revision: Some("plugin:1:2:3:4:5:6:7:8".into()),
            expected_scope: None,
            idempotency_key: "key".into(),
            label: None,
            operations: vec![Operation::SetStatic {
                track_id: "track".into(),
                param: "hifigan_volume".into(),
                value: 0.5,
            }],
        }
    }

    #[test]
    fn edit_precheck_requires_document_permission() {
        let request = edit_request();
        let value = edit_precheck(&TargetPermissions::default(), &request).unwrap();
        assert_eq!(value["code"], "MCP_READ_ONLY");
        assert_eq!(value["details"]["permission"], "edit_document");
        let granted = TargetPermissions {
            edit_document: true,
            ..Default::default()
        };
        assert!(edit_precheck(&granted, &request).is_none());
    }

    #[test]
    fn edit_precheck_requires_revision_and_rejects_scope() {
        let granted = TargetPermissions {
            edit_document: true,
            ..Default::default()
        };
        let mut request = edit_request();
        request.expected_revision = None;
        let value = edit_precheck(&granted, &request).unwrap();
        assert_eq!(value["code"], "INVALID_ARGUMENT");
        assert_eq!(value["details"]["field"], "expected_revision");

        let mut request = edit_request();
        request.expected_scope = Some(EditScope::IsolatedNewTracks {
            tempo_revision: "t".into(),
        });
        let value = edit_precheck(&granted, &request).unwrap();
        assert_eq!(value["code"], "MCP_UNSUPPORTED_IN_PLUGIN");

        let mut request = edit_request();
        request.idempotency_key = String::new();
        assert_eq!(
            edit_precheck(&granted, &request).unwrap()["details"]["field"],
            "idempotency_key"
        );

        let mut request = edit_request();
        request.operations.clear();
        assert_eq!(
            edit_precheck(&granted, &request).unwrap()["details"]["field"],
            "operations"
        );
    }
}
