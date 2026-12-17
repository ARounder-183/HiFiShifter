//! Runtime host abstraction decoupling the MCP state machine from `tauri::AppHandle`.
//!
//! Production executes against [`TauriRuntimeHost`], while deterministic end-to-end
//! tests execute the exact same `editor::execute_with_host` state machine against
//! [`HeadlessMcpHost`] without spawning a WebView window.

use super::{draft::Failure, McpControl};
use crate::state::AppState;
use hifishifter_mcp::{ProjectAction, TransportAction, TransportRequest, ViewRequest};
use serde_json::{json, Value};
use tauri::{Emitter, Manager};

pub(super) trait McpRuntimeHost: Sync {
    fn state(&self) -> &AppState;
    fn control(&self) -> &McpControl;
    fn session_id(&self) -> &str {
        super::DEFAULT_SESSION_ID
    }
    fn guide_root(&self) -> Option<String> {
        None
    }
    fn session(&self) -> std::sync::Arc<super::McpSession> {
        self.control().session(self.session_id())
    }
    fn notify_project_changed(&self, revision: &str);
    fn notify_notebook_changed(&self, revision: &str);
    fn schedule_pitch_analysis(&self, root_track_id: &str);
    /// Submit missing per-clip analysis jobs to the audio worker (not just
    /// synchronous cache-to-root assembly). Used by the wait barrier's opt-in
    /// `trigger_analysis`; ordinary edits already enqueue via UpdateTimeline.
    fn request_clip_pitch_analysis(&self);
    fn ensure_render(&self) {}
    fn request_view(&self, request: ViewRequest) -> Value;
    fn transport(&self, request: &TransportRequest) -> Value;
    fn playback_state(&self) -> Result<Value, Failure>;
    /// Execute an active-project lifecycle action. The default implementation
    /// is for lightweight test hosts; the App host overrides it.
    fn project_action(&self, _action: &ProjectAction) -> Result<Value, Failure> {
        Err(Failure::new(
            "INVALID_ARGUMENT",
            "project lifecycle actions are unavailable in this host",
        ))
    }
}

pub(super) struct TauriRuntimeHost<'a> {
    pub app: &'a tauri::AppHandle,
    pub session_id: &'a str,
}

impl<'a> TauriRuntimeHost<'a> {
    pub(super) fn new(app: &'a tauri::AppHandle, session_id: &'a str) -> Self {
        Self { app, session_id }
    }
}

impl McpRuntimeHost for TauriRuntimeHost<'_> {
    fn state(&self) -> &AppState {
        self.app.state::<AppState>().inner()
    }

    fn control(&self) -> &McpControl {
        self.app.state::<McpControl>().inner()
    }

    fn session_id(&self) -> &str {
        self.session_id
    }

    fn guide_root(&self) -> Option<String> {
        super::guide_root(self.app)
    }

    fn notify_project_changed(&self, revision: &str) {
        let _ = self
            .app
            .emit("mcp_project_changed", json!({ "revision": revision }));
        crate::commands::playback::request_background_render(self.app);
        let _ = super::sync_discovery_record(self.state(), self.control());
    }

    fn notify_notebook_changed(&self, revision: &str) {
        let _ = self.app.emit(
            "mcp_project_changed",
            json!({ "revision": revision, "notebook": true }),
        );
        let _ = super::sync_discovery_record(self.state(), self.control());
    }

    fn ensure_render(&self) {
        crate::commands::playback::ensure_render_pass_running(self.app);
    }
    fn schedule_pitch_analysis(&self, root_track_id: &str) {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&self.state().timeline, root_track_id);
    }

    fn request_clip_pitch_analysis(&self) {
        self.state().audio_engine.schedule_pitch_analysis();
    }

    fn request_view(&self, request: ViewRequest) -> Value {
        super::request_view(self.app, request)
    }

    fn transport(&self, request: &TransportRequest) -> Value {
        match request.action {
            TransportAction::Play => {
                if let Some(position) = request.position_sec {
                    let seeked = crate::commands::core_commands::set_transport(
                        self.app.state(),
                        Some(position),
                        None,
                    );
                    if seeked.get("ok").and_then(Value::as_bool) == Some(false) {
                        return seeked;
                    }
                }
                crate::commands::playback_commands::play_original(self.app.state())
            }
            TransportAction::Stop => {
                crate::commands::playback_commands::stop_audio(self.app.state())
            }
            TransportAction::Seek => crate::commands::core_commands::set_transport(
                self.app.state(),
                request.position_sec,
                None,
            ),
        }
    }

    fn playback_state(&self) -> Result<Value, Failure> {
        serde_json::to_value(crate::commands::playback_commands::get_playback_state(
            self.app.state(),
        ))
        .map_err(|e| Failure::new("SERIALIZATION_FAILED", e.to_string()))
    }

    fn project_action(&self, action: &ProjectAction) -> Result<Value, Failure> {
        let window = self
            .app
            .get_webview_window("main")
            .map(|webview| webview.as_ref().window())
            .ok_or_else(|| {
                Failure::new(
                    "MCP_UNAVAILABLE",
                    "the main HiFiShifter window is unavailable",
                )
            })?;
        let dirty = {
            let state = self.app.state::<crate::state::AppState>();
            let project = state.project.lock().unwrap_or_else(|e| e.into_inner());
            project.dirty
        };
        let require_clean = |discard: Option<bool>| -> Result<(), Failure> {
            if dirty && discard != Some(true) {
                return Err(Failure::new(
                    hifishifter_mcp::McpErrorCode::ProjectDirty.as_str(),
                    "the active project has unsaved changes; pass discard_unsaved=true only after explicit user confirmation",
                )
                .with_details(json!({
                    "reason": "unsaved_changes",
                    "next_action": "Save the active project first, or ask the user before retrying with discard_unsaved=true."
                })));
            }
            Ok(())
        };
        match action {
            ProjectAction::Status => {
                let state = self.app.state::<crate::state::AppState>();
                Ok(json!({
                    "ok": true,
                    "action": "status",
                    "project": state.project_meta_payload(),
                    "revision": super::editor::current_revision(
                        &state,
                        &self.control().instance_id,
                    ),
                }))
            }
            ProjectAction::New { discard_unsaved } => {
                require_clean(*discard_unsaved)?;
                let state = self.app.state::<crate::state::AppState>();
                let payload = crate::commands::project::new_project(state, window);
                let revision = super::editor::current_revision(
                    &self.app.state::<crate::state::AppState>(),
                    &self.control().instance_id,
                );
                self.notify_project_changed(&revision);
                Ok(json!({
                    "ok": true,
                    "action": "new",
                    "revision": revision,
                    "project": self.app.state::<crate::state::AppState>().project_meta_payload(),
                    "timeline_ok": payload.ok,
                }))
            }
            ProjectAction::Open {
                path,
                force,
                discard_unsaved,
            } => {
                require_clean(*discard_unsaved)?;
                let state = self.app.state::<crate::state::AppState>();
                let control = self.control();
                let allowed =
                    super::path_safety::ensure_allowed_read(&state, control, path, "project path")?;
                let payload = crate::commands::project::open_project(
                    self.app.state::<crate::state::AppState>(),
                    window,
                    super::path_safety::path_string(&allowed),
                    *force,
                );
                if let Some(error) = payload.error {
                    return Err(Failure::new(
                        hifishifter_mcp::McpErrorCode::IoError.as_str(),
                        format!("open project failed: {error}"),
                    ));
                }
                if payload.project_version_too_new == Some(true) {
                    return Err(Failure::new(
                        hifishifter_mcp::McpErrorCode::RevisionConflict.as_str(),
                        "project file is newer than this App; open it in the App or retry with force=true after explicit user confirmation",
                    )
                    .with_details(json!({
                        "project_file_version": payload.project_file_version,
                        "current_project_file_version": payload.current_project_file_version,
                        "next_action": "Ask the user to confirm opening a newer project version, then retry with force=true."
                    })));
                }
                let revision = super::editor::current_revision(
                    &self.app.state::<crate::state::AppState>(),
                    &self.control().instance_id,
                );
                self.notify_project_changed(&revision);
                Ok(json!({
                    "ok": true,
                    "action": "open",
                    "revision": revision,
                    "path": super::path_safety::path_string(&allowed),
                    "project": self.app.state::<crate::state::AppState>().project_meta_payload(),
                    "missing_files": payload.timeline.missing_files,
                }))
            }
            ProjectAction::Save => {
                let state = self.app.state::<crate::state::AppState>();
                let has_path = state
                    .project
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .path
                    .is_some();
                if !has_path {
                    return Err(Failure::new(
                        hifishifter_mcp::McpErrorCode::InvalidArgument.as_str(),
                        "the active project has no path yet; use save_as with an explicit authorized path",
                    )
                    .with_details(json!({
                        "reason": "no_active_project_path",
                        "next_action": "Call hfs_project with action=save_as and an absolute .hshp path inside an authorized folder."
                    })));
                }
                let result = crate::commands::project::save_project(
                    self.app,
                    self.app.state::<crate::state::AppState>(),
                    window,
                    None,
                );
                if result.get("ok").and_then(Value::as_bool) != Some(true) {
                    return Err(project_value_failure("save project", &result));
                }
                let revision = super::editor::current_revision(
                    &self.app.state::<crate::state::AppState>(),
                    &self.control().instance_id,
                );
                self.notify_project_changed(&revision);
                Ok(json!({
                    "ok": true,
                    "action": "save",
                    "revision": revision,
                    "path": result.get("path").cloned().unwrap_or(Value::Null),
                    "project": self.app.state::<crate::state::AppState>().project_meta_payload(),
                }))
            }
            ProjectAction::SaveAs { path, overwrite } => {
                let overwrite = overwrite.unwrap_or(false);
                let state = self.app.state::<crate::state::AppState>();
                let control = self.control();
                let allowed = super::path_safety::ensure_allowed_output(
                    &state,
                    control,
                    path,
                    "project path",
                    overwrite,
                )?;
                let result = crate::commands::project::save_project_to_path(
                    self.app.state::<crate::state::AppState>(),
                    window,
                    super::path_safety::path_string(&allowed),
                    None,
                    Some(overwrite),
                    None,
                );
                if result.get("ok").and_then(Value::as_bool) != Some(true) {
                    return Err(project_value_failure("save project as", &result));
                }
                let revision = super::editor::current_revision(
                    &self.app.state::<crate::state::AppState>(),
                    &self.control().instance_id,
                );
                self.notify_project_changed(&revision);
                Ok(json!({
                    "ok": true,
                    "action": "save_as",
                    "revision": revision,
                    "path": super::path_safety::path_string(&allowed),
                    "project": self.app.state::<crate::state::AppState>().project_meta_payload(),
                }))
            }
            ProjectAction::Import {
                path,
                place_at_playhead,
                import_tempo_map,
            } => {
                let state = self.app.state::<crate::state::AppState>();
                let control = self.control();
                let allowed =
                    super::path_safety::ensure_allowed_read(&state, control, path, "project path")?;
                let result = crate::commands::project_import::import_project(
                    self.app.state::<crate::state::AppState>(),
                    window,
                    super::path_safety::path_string(&allowed),
                    *place_at_playhead,
                    *import_tempo_map,
                    hifishifter_kernel::state::HistorySource::Agent,
                    Some("MCP project import".to_owned()),
                );
                if result.get("ok").and_then(Value::as_bool) != Some(true) {
                    return Err(project_value_failure("import project", &result));
                }
                let revision = super::editor::current_revision(
                    &self.app.state::<crate::state::AppState>(),
                    &self.control().instance_id,
                );
                self.notify_project_changed(&revision);
                Ok(json!({
                    "ok": true,
                    "action": "import",
                    "revision": revision,
                    "path": super::path_safety::path_string(&allowed),
                    "imported_track_count": result.get("importedTrackCount").cloned().unwrap_or(Value::Null),
                    "imported_clip_count": result.get("importedClipCount").cloned().unwrap_or(Value::Null),
                    "project": self.app.state::<crate::state::AppState>().project_meta_payload(),
                }))
            }
            ProjectAction::Close { discard_unsaved } => {
                require_clean(*discard_unsaved)?;
                let state = self.app.state::<crate::state::AppState>();
                let payload = crate::commands::project::new_project(state, window);
                let revision = super::editor::current_revision(
                    &self.app.state::<crate::state::AppState>(),
                    &self.control().instance_id,
                );
                self.notify_project_changed(&revision);
                Ok(json!({
                    "ok": true,
                    "action": "close",
                    "revision": revision,
                    "project": self.app.state::<crate::state::AppState>().project_meta_payload(),
                    "timeline_ok": payload.ok,
                }))
            }
        }
    }
}

fn project_value_failure(operation: &str, value: &Value) -> Failure {
    let message = value
        .get("error")
        .and_then(Value::as_str)
        .or_else(|| value.get("message").and_then(Value::as_str))
        .unwrap_or("project operation failed");
    Failure::new(
        hifishifter_mcp::McpErrorCode::SaveFailed.as_str(),
        format!("{operation} failed: {message}"),
    )
    .with_details(value.clone())
}

#[cfg(test)]
pub(super) struct HeadlessMcpHost {
    pub app_state: AppState,
    pub mcp_control: McpControl,
    pub session_id: String,
    pub notifications: std::sync::Mutex<Vec<String>>,
    pub scheduled_roots: std::sync::Mutex<Vec<String>>,
    pub clip_pitch_schedule_requests: std::sync::atomic::AtomicUsize,
    pub last_view: std::sync::Mutex<Value>,
}

#[cfg(test)]
impl Default for HeadlessMcpHost {
    fn default() -> Self {
        Self {
            app_state: AppState::default(),
            mcp_control: McpControl::default(),
            session_id: super::DEFAULT_SESSION_ID.to_owned(),
            notifications: std::sync::Mutex::new(Vec::new()),
            scheduled_roots: std::sync::Mutex::new(Vec::new()),
            clip_pitch_schedule_requests: std::sync::atomic::AtomicUsize::new(0),
            last_view: std::sync::Mutex::new(json!({
                "ok": true,
                "selected_track_id": "track_main",
                "selected_clip_id": null,
                "active_param": "pitch",
                "reference_root_track_ids": [],
                "tool_mode": "select",
                "focus_start_sec": null,
                "focus_end_sec": null,
            })),
        }
    }
}

#[cfg(test)]
impl McpRuntimeHost for HeadlessMcpHost {
    fn state(&self) -> &AppState {
        &self.app_state
    }

    fn control(&self) -> &McpControl {
        &self.mcp_control
    }

    fn session_id(&self) -> &str {
        &self.session_id
    }

    fn notify_project_changed(&self, revision: &str) {
        self.notifications
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(revision.to_string());
    }

    fn notify_notebook_changed(&self, revision: &str) {
        self.notifications
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(format!("notebook:{revision}"));
    }

    fn schedule_pitch_analysis(&self, root_track_id: &str) {
        self.scheduled_roots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(root_track_id.to_string());
    }

    fn request_clip_pitch_analysis(&self) {
        self.clip_pitch_schedule_requests
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    fn request_view(&self, request: ViewRequest) -> Value {
        let mut view = self.last_view.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(id) = request.selected_track_id {
            view["selected_track_id"] = json!(id);
            self.app_state
                .timeline
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .selected_track_id = view["selected_track_id"].as_str().map(str::to_owned);
        }
        if let Some(id) = request.selected_clip_id {
            view["selected_clip_id"] = json!(id);
            self.app_state
                .timeline
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .selected_clip_id = view["selected_clip_id"].as_str().map(str::to_owned);
        }
        if let Some(param) = request.active_param {
            view["active_param"] = json!(param);
        }
        if let Some(refs) = request.reference_root_track_ids {
            view["reference_root_track_ids"] = json!(refs);
        }
        if let Some(mode) = request.tool_mode {
            view["tool_mode"] = json!(mode);
        }
        if let Some(s) = request.focus_start_sec {
            view["focus_start_sec"] = json!(s);
            if request.seek_playhead == Some(true) {
                self.app_state
                    .timeline
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .playhead_sec = s;
            }
        }
        if let Some(e) = request.focus_end_sec {
            view["focus_end_sec"] = json!(e);
        }
        view.clone()
    }

    fn transport(&self, request: &TransportRequest) -> Value {
        let mut tl = self
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = request.position_sec {
            tl.playhead_sec = pos;
        }
        json!({
            "ok": true,
            "playing": matches!(request.action, TransportAction::Play),
            "playhead_sec": tl.playhead_sec,
        })
    }

    fn playback_state(&self) -> Result<Value, Failure> {
        let tl = self
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Ok(json!({
            "is_playing": false,
            "playhead_sec": tl.playhead_sec,
        }))
    }
}
