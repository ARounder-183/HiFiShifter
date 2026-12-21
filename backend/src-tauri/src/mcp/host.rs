//! App-side `EditorHost` adapter: bridges the shared editor service to
//! `AppState` and the Tauri event loop. The headless crate implements the same
//! trait without Tauri.

use super::draft::Failure;
use hifishifter_editor_service::control::McpControl;
use hifishifter_editor_service::host::{EditorHost, HistoryJumpOutcome};
use hifishifter_kernel::config::UiSettings;
use hifishifter_kernel::models::ProjectMetaPayload;
use hifishifter_kernel::project::ProjectFile;
use hifishifter_kernel::state::{
    HistoryJumpIntent, HistoryOp, HistorySource, ProjectState, TimelineHistory, TimelineState,
};
use hifishifter_mcp::{ProjectAction, TransportAction, TransportRequest, ViewRequest};
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::path::Path;
use tauri::{Emitter, Manager};

pub(crate) struct TauriRuntimeHost<'a> {
    pub app: &'a tauri::AppHandle,
    pub session_id: &'a str,
}

impl<'a> TauriRuntimeHost<'a> {
    pub(crate) fn new(app: &'a tauri::AppHandle, session_id: &'a str) -> Self {
        Self { app, session_id }
    }

    fn app_state(&self) -> &crate::state::AppState {
        self.app.state::<crate::state::AppState>().inner()
    }
}

impl EditorHost for TauriRuntimeHost<'_> {
    fn timeline(&self) -> &Mutex<TimelineState> {
        &self.app_state().timeline
    }
    fn timeline_history(&self) -> &Mutex<TimelineHistory> {
        &self.app_state().timeline_history
    }
    fn project(&self) -> &Mutex<ProjectState> {
        &self.app_state().project
    }
    fn ui_settings(&self) -> Arc<UiSettings> {
        self.app_state().ui_settings_snapshot()
    }
    fn project_meta_payload(&self) -> ProjectMetaPayload {
        self.app_state().project_meta_payload()
    }
    fn timeline_version(&self) -> u64 {
        self.app_state().timeline_version.load(Ordering::Acquire)
    }
    fn param_curve_revision(&self) -> u64 {
        self.app_state().param_curve_revision.load(Ordering::Acquire)
    }
    fn bump_timeline_version(&self) -> u64 {
        self.app_state().bump_timeline_version()
    }
    fn mark_project_dirty(&self) {
        self.app_state().mark_project_dirty_and_retitle();
    }
    fn history_state_json(&self) -> Value {
        self.app_state().history_state_json()
    }
    fn set_history_position_guarded(
        &self,
        target: usize,
        intent: HistoryJumpIntent,
        expected: Option<(&str, &str)>,
    ) -> HistoryJumpOutcome {
        let (_payload, outcome) = self
            .app_state()
            .set_history_position_guarded(target, intent, expected);
        match outcome {
            HistoryJumpOutcome::Applied { .. } => HistoryJumpOutcome::Applied {
                revision: super::editor::current_revision(
                    self,
                    &self.control().instance_id,
                ),
            },
            other => other,
        }
    }
    fn checkpoint_timeline_with_source(
        &self,
        snapshot: &TimelineState,
        op: HistoryOp,
        source: HistorySource,
        detail_label: Option<String>,
    ) {
        self.app_state()
            .checkpoint_timeline_with_source(snapshot, op, source, detail_label);
    }
    fn suppress_checkpoints(&self) -> bool {
        self.app_state().suppress_checkpoints.load(Ordering::Acquire)
    }
    fn sync_project_record_from_tempo_map(&self, tl: &mut TimelineState, p: &mut ProjectState) {
        self.app_state().sync_project_record_from_tempo_map(tl, p);
    }
    fn audio_engine_update_timeline(&self, tl: &TimelineState) {
        self.app_state().audio_engine.update_timeline(tl.clone());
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
        let _ = super::sync_discovery_record(self.app_state(), self.control());
    }
    fn notify_notebook_changed(&self, revision: &str) {
        let _ = self.app.emit(
            "mcp_project_changed",
            json!({ "revision": revision, "notebook": true }),
        );
        let _ = super::sync_discovery_record(self.app_state(), self.control());
    }
    fn ensure_render(
        &self,
        _cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<hifishifter_kernel::clip_render::ClipRenderReport, Failure> {
        crate::commands::playback::ensure_render_pass_running(self.app);
        Ok(hifishifter_kernel::clip_render::ClipRenderReport::default())
    }
    fn schedule_pitch_analysis(&self, root_track_id: &str) {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&self.app_state().timeline, root_track_id);
    }
    fn request_clip_pitch_analysis(&self) {
        self.app_state().audio_engine.schedule_pitch_analysis();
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
    fn onnx_status(&self) -> Value {
        serde_json::to_value(crate::commands::onnx_status_commands::get_onnx_status())
            .unwrap_or(Value::Null)
    }
    fn vslib_status(&self) -> Value {
        serde_json::to_value(crate::commands::onnx_status_commands::get_vslib_status())
            .unwrap_or(Value::Null)
    }
    fn build_project_file_snapshot(&self, path: &Path, name: &str) -> ProjectFile {
        crate::commands::project::build_project_file_snapshot(self.app_state(), path, name)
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
                    "revision": super::editor::current_revision(self, &self.control().instance_id,
                    ),
                }))
            }
            ProjectAction::New { discard_unsaved } => {
                require_clean(*discard_unsaved)?;
                let state = self.app.state::<crate::state::AppState>();
                let payload = crate::commands::project::new_project(state, window);
                let revision = super::editor::current_revision(self, &self.control().instance_id,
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
                let control = self.control();
                let allowed =
                    super::path_safety::ensure_allowed_read(self, control, path, "project path")?;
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
                let revision = super::editor::current_revision(self, &self.control().instance_id,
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
            ProjectAction::Rename { name } => {
                let name = name.trim();
                if name.is_empty() || name.chars().count() > 200 {
                    return Err(Failure::new(
                        hifishifter_mcp::McpErrorCode::InvalidArgument.as_str(),
                        "project name must contain 1..200 characters",
                    ));
                }
                let state = self.app.state::<crate::state::AppState>();
                {
                    let mut project = state.project.lock().unwrap_or_else(|e| e.into_inner());
                    project.name = name.to_string();
                }
                state.mark_project_dirty_and_retitle();
                let revision = super::editor::current_revision(self, &self.control().instance_id);
                self.notify_project_changed(&revision);
                Ok(json!({
                    "ok": true,
                    "action": "rename",
                    "revision": revision,
                    "project": state.project_meta_payload(),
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
                let revision = super::editor::current_revision(self, &self.control().instance_id,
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
                let control = self.control();
                let allowed = super::path_safety::ensure_allowed_output(self, control,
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
                let revision = super::editor::current_revision(self, &self.control().instance_id,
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
                let control = self.control();
                let allowed =
                    super::path_safety::ensure_allowed_read(self, control, path, "project path")?;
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
                let revision = super::editor::current_revision(self, &self.control().instance_id,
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
                let revision = super::editor::current_revision(self, &self.control().instance_id,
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
pub(crate) struct HeadlessMcpHost {
    pub app_state: crate::state::AppState,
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
            app_state: crate::state::AppState::default(),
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
impl EditorHost for HeadlessMcpHost {
    fn timeline(&self) -> &Mutex<TimelineState> {
        &self.app_state.timeline
    }
    fn timeline_history(&self) -> &Mutex<TimelineHistory> {
        &self.app_state.timeline_history
    }
    fn project(&self) -> &Mutex<ProjectState> {
        &self.app_state.project
    }
    fn ui_settings(&self) -> Arc<UiSettings> {
        self.app_state.ui_settings_snapshot()
    }
    fn project_meta_payload(&self) -> ProjectMetaPayload {
        self.app_state.project_meta_payload()
    }
    fn timeline_version(&self) -> u64 {
        self.app_state.timeline_version.load(Ordering::Acquire)
    }
    fn param_curve_revision(&self) -> u64 {
        self.app_state.param_curve_revision.load(Ordering::Acquire)
    }
    fn bump_timeline_version(&self) -> u64 {
        self.app_state.bump_timeline_version()
    }
    fn mark_project_dirty(&self) {
        self.app_state.mark_project_dirty_and_retitle();
    }
    fn history_state_json(&self) -> Value {
        self.app_state.history_state_json()
    }
    fn set_history_position_guarded(
        &self,
        target: usize,
        intent: HistoryJumpIntent,
        expected: Option<(&str, &str)>,
    ) -> HistoryJumpOutcome {
        let (_payload, outcome) = self
            .app_state
            .set_history_position_guarded(target, intent, expected);
        match outcome {
            HistoryJumpOutcome::Applied { .. } => HistoryJumpOutcome::Applied {
                revision: super::editor::current_revision(
                    self,
                    &self.mcp_control.instance_id,
                ),
            },
            other => other,
        }
    }
    fn checkpoint_timeline_with_source(
        &self,
        snapshot: &TimelineState,
        op: HistoryOp,
        source: HistorySource,
        detail_label: Option<String>,
    ) {
        self.app_state
            .checkpoint_timeline_with_source(snapshot, op, source, detail_label);
    }
    fn suppress_checkpoints(&self) -> bool {
        self.app_state.suppress_checkpoints.load(Ordering::Acquire)
    }
    fn sync_project_record_from_tempo_map(&self, tl: &mut TimelineState, p: &mut ProjectState) {
        self.app_state.sync_project_record_from_tempo_map(tl, p);
    }
    fn audio_engine_update_timeline(&self, tl: &TimelineState) {
        self.app_state.audio_engine.update_timeline(tl.clone());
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
    fn project_action(&self, _action: &ProjectAction) -> Result<Value, Failure> {
        Err(Failure::new(
            "INVALID_ARGUMENT",
            "project lifecycle actions are unavailable in this host",
        ))
    }
    fn onnx_status(&self) -> Value {
        serde_json::to_value(crate::commands::onnx_status_commands::get_onnx_status())
            .unwrap_or(Value::Null)
    }
    fn vslib_status(&self) -> Value {
        serde_json::to_value(crate::commands::onnx_status_commands::get_vslib_status())
            .unwrap_or(Value::Null)
    }
    fn build_project_file_snapshot(&self, path: &Path, name: &str) -> ProjectFile {
        crate::commands::project::build_project_file_snapshot(&self.app_state, path, name)
    }
}
