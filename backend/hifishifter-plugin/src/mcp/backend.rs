//! `EditorBackend` implementation for the plug-in MCP Hub.
//!
//! Requests are mapped to the same plugin command dispatch the UI uses
//! (`get_timeline_state_lite`, `get_param_frames`, ...) through the external
//! request path. The v1 surface is read-only; every other tool returns a
//! structured `MCP_UNSUPPORTED_IN_PLUGIN` error.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hifishifter_mcp::contract::*;
use hifishifter_mcp::guide;
use hifishifter_mcp::EditorBackend;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::targets::{self, Target};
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
        Box::pin(async move { handle(&shared, &session_id, cancel, request).await })
    }

    fn session_closed(&self, session_id: &str) {
        self.shared.clear_session(session_id);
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

fn tool_availability() -> Value {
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
            "operations": EDIT_OPERATIONS,
            "permission": "edit_document",
            "expected_revision_required": true,
            "expected_scope_supported": false,
            "note": "After the user grants edit_document for this document: curves, static parameters and track mix state are writable. Host-owned geometry, MIDI, tempo and project-length operations fail the whole batch with MCP_HOST_CAPABILITY_UNAVAILABLE."
        })),
        "hfs_history": unsupported("host/local history writes are not exposed in this version"),
        "hfs_transport": unsupported("transport control is not exposed in this version"),
        "hfs_save_project": unsupported("the plug-in has no .hshp project; save the DAW project instead"),
        "hfs_project": unsupported("project lifecycle belongs to the DAW host"),
        "hfs_set_workspace": unsupported("per-session file workspaces are not exposed in this version"),
        "hfs_settings": unsupported("settings writes are not exposed in this version"),
        "hfs_editor_view": unsupported("editor view control is not exposed in this version"),
        "hfs_render_preview": unsupported("offline preview rendering is not exposed in this version"),
        "hfs_notebook": unsupported("notebook writes are not exposed in this version"),
        "hfs_voicebank_open": unsupported("voicebank is an App-only workflow"),
        "hfs_voicebank_query": unsupported("voicebank is an App-only workflow"),
        "hfs_plan_syllables": unsupported("voicebank planning is an App-only workflow"),
        "hfs_plan_arrangement": unsupported("arrangement planning is an App-only workflow"),
        "hfs_compare_preview": unsupported("preview compare is an App-only workflow"),
        "hfs_export_audio": unsupported("audio export is not exposed in this version"),
        "hfs_voicebank_review": unsupported("voicebank review is an App-only workflow"),
        "hfs_export_midi": unsupported("MIDI export is not exposed in this version")
    })
}

fn target_kind(target: &Target) -> &'static str {
    if target.session.is_capture() {
        "capture"
    } else {
        "ara-document"
    }
}

fn target_summary(shared: &Shared, target: &Target) -> Value {
    let bootstrap = crate::editor::bootstrap_capabilities(Some(&target.owner), "mcp");
    json!({
        "target_id": target.target_id,
        "name": format!("HiFiShifter document {}", target.document_id),
        "kind": target_kind(target),
        "surface": "plugin",
        "host_kind": bootstrap.get("hostKind").cloned().unwrap_or(json!("ara_only")),
        "view_attached": target.owner.view_attached(),
        "permissions": shared.permissions(&target.target_id).to_json(),
        "revision": target.session.mcp_revision(),
        "document_id": target.document_id,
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
        "note": "A target is a live HiFiShifter document with an editor session. When more than one target exists, call hfs_use_target; nothing is selected automatically."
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
            "the requested target is not a live document in this host process",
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
fn resolve_target(shared: &Shared, session_id: &str) -> Result<(Target, &'static str), Value> {
    let targets = targets::list();
    if let Some(bound) = shared.binding(session_id) {
        if let Some(target) = targets.iter().find(|target| target.target_id == bound) {
            return Ok((target.clone(), "bound"));
        }
        shared.clear_session(session_id);
        return Err(failure(
            McpErrorCode::McpTargetGone,
            "the document target bound to this MCP session is no longer available",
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
            "no HiFiShifter document targets are currently available in this host process",
            json!({
                "retryable": true,
                "next_action": "Open a HiFiShifter editor for a document, then call hfs_list_targets again."
            }),
        )),
        1 => {
            let target = targets.into_iter().next().expect("length checked");
            shared.bind(session_id, Some(target.target_id.clone()));
            Ok((target, "sole"))
        }
        _ => Err(failure(
            McpErrorCode::McpTargetRequired,
            "more than one document target exists; call hfs_use_target with a target_id for this MCP session",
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
fn call_command(
    session: &crate::editor::session::EditorSession,
    command: &str,
    args: Value,
) -> Result<Value, String> {
    let reply = session.submit_external(command, args)?;
    let response = reply.recv_timeout(COMMAND_TIMEOUT).map_err(|_| {
        format!(
            "plugin command {command} did not reply within {} ms",
            COMMAND_TIMEOUT.as_millis()
        )
    })?;
    unwrap_command_response(response)
}

fn command_error_value(tool: &str, error: String) -> Value {
    failure(
        McpErrorCode::EditorTaskFailed,
        format!("{tool} failed in the plug-in editor: {error}"),
        json!({"tool": tool, "retryable": false, "next_action": "Call hfs_get_context to inspect the editor state and revision."}),
    )
}

fn plugin_guide_topics() -> Vec<&'static str> {
    vec![
        "start",
        "project-edit",
        "midi",
        "beat-transcription",
        "audition-delivery",
        "voicebank",
        "voicebank-production",
    ]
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
        "guide_topics": plugin_guide_topics(),
        "tool_availability": tool_availability(),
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
                "available_topics": plugin_guide_topics(),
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
        "tool_availability": tool_availability(),
        "edit_supported": true,
        "edit_operations": EDIT_OPERATIONS,
        "edit_requires_permission": "edit_document",
        "notes": [
            "hfs_edit commits curve, static parameter and track mix edits after the user grants edit_document for this document; every write requires expected_revision and an idempotency_key.",
            "Host-owned geometry, MIDI, tempo and project-length operations fail the whole batch with MCP_HOST_CAPABILITY_UNAVAILABLE.",
            "Per-root-track scope revisions are not available on this surface; scope_revisions is null and expected_scope is rejected.",
            "Parameter descriptors are not expanded here in v1; query curves/static values with hfs_query(kind=curve|static)."
        ]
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

/// Operations the plug-in MCP surface can commit without the DAW host.
const EDIT_OPERATIONS: [&str; 5] = [
    "write_curve",
    "restore_curve",
    "transform_curve",
    "set_static",
    "patch_track",
];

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
                "next_action": "The user must enable document editing for this document in the plug-in MCP dialog."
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
            "the edit was cancelled before it reached the document",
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
    let value = match call_command(&target.session, "plugin_mcp_edit", args) {
        Ok(value) => value,
        Err(error) => return command_error_value("hfs_edit", error),
    };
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
        assert!(markdown.contains("read-only"), "{markdown}");
    }

    #[test]
    fn tool_availability_marks_edit_supported_and_project_unsupported() {
        let availability = tool_availability();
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
        )
        .is_none());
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
