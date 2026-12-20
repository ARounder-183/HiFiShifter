//! The headless document session: one project, one timeline, one McpControl.
//!
//! `HeadlessSession` implements the shared `EditorHost` (document + project
//! lifecycle) and is the only place headless differs from the App: no window,
//! no audio device, no Tauri events, content-derived revisions.

use crate::config::HeadlessConfig;
use hifishifter_editor_service::document::DocumentRuntime;
use hifishifter_editor_service::draft::Failure;
use hifishifter_editor_service::host::{EditorHost, HistoryJumpOutcome};
use hifishifter_editor_service::McpControl;
use hifishifter_kernel::config::UiSettings;
use hifishifter_kernel::models::ProjectMetaPayload;
use hifishifter_kernel::project::{
    finalize_timeline_for_session, load_project_file, read_project_file_version,
    serialize_project_file_for_path, ProjectFile, CURRENT_PROJECT_FILE_VERSION,
};
use hifishifter_kernel::state::{
    HistoryJumpIntent, HistoryOp, HistorySource, ProjectState, TimelineHistory, TimelineState,
};
use hifishifter_mcp::{
    EditorRequest, McpErrorCode, McpSurface, ProjectAction, TransportRequest, ViewRequest,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// One headless document session.
pub struct HeadlessSession {
    pub document: DocumentRuntime,
    pub config: HeadlessConfig,
    pub project_path: Mutex<Option<PathBuf>>,
    pub project_sha256: Mutex<Option<String>>,
    pub missing_files: Mutex<Vec<String>>,
    pub dirty: AtomicBool,
    pub temp_dir: Option<PathBuf>,
}

impl HeadlessSession {
    pub fn new(config: HeadlessConfig) -> Self {
        let mut document = DocumentRuntime::default();
        document.control.set_permissions(config.permissions());
        document.ui_settings = Arc::new(load_ui_settings(&config));
        Self {
            document,
            config,
            project_path: Mutex::new(None),
            project_sha256: Mutex::new(None),
            missing_files: Mutex::new(Vec::new()),
            dirty: AtomicBool::new(false),
            temp_dir: None,
        }
    }

    pub fn with_temp_dir(mut self, temp_dir: Option<PathBuf>) -> Self {
        self.temp_dir = temp_dir;
        self
    }

    /// Content-derived, cross-process-stable revision: `hfs1:<16 hex>`.
    pub fn revision(&self) -> String {
        let tl = self.document.timeline.lock().unwrap_or_else(|e| e.into_inner());
        Self::revision_for(&tl)
    }

    /// Revision for an already-locked timeline snapshot (never re-locks).
    pub fn revision_for(tl: &TimelineState) -> String {
        let fingerprint = hifishifter_kernel::state::timeline_edit_fingerprint(tl);
        let runtime = hifishifter_kernel::time_stretch::current_runtime_stretch_settings();
        let settings = json!({
            "stretch": runtime.effective_algorithm(),
            "mel": runtime.effective_hifigan_mel_stretch(),
        });
        let digest = blake3::hash(format!("{fingerprint}\0{settings}").as_bytes());
        format!("hfs1:{}", &digest.to_hex()[..16])
    }

    pub fn current_project_path(&self) -> Option<PathBuf> {
        self.project_path.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    pub fn missing_files(&self) -> Vec<String> {
        self.missing_files.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn session_id(&self) -> &str {
        &self.document.session_id
    }

    /// Load a project file using the App's pure open steps.
    pub fn open(&self, path: &Path, force: bool) -> Result<Value, Failure> {
        let bytes = std::fs::read(path).map_err(|error| {
            Failure::new(
                McpErrorCode::IoError.as_str(),
                format!("cannot read project file '{}': {error}", path.display()),
            )
        })?;
        let version = read_project_file_version(&bytes).unwrap_or(0);
        if version > CURRENT_PROJECT_FILE_VERSION && !force {
            return Err(Failure::new(
                McpErrorCode::ProjectVersionTooNew.as_str(),
                format!(
                    "project file version {version} is newer than this build's {CURRENT_PROJECT_FILE_VERSION}; confirm before opening"
                ),
            )
            .with_details(json!({
                "project_file_version": version,
                "current_project_file_version": CURRENT_PROJECT_FILE_VERSION,
                "next_action": "Ask the user to confirm opening a newer project version, then retry with force=true."
            })));
        }
        let pf = load_project_file(&bytes).map_err(|error| {
            Failure::new(McpErrorCode::ProjectInvalid.as_str(), error)
        })?;
        let (mut timeline, missing) = finalize_timeline_for_session(pf.timeline, path, pf.version);

        let mut project = self.document.project.lock().unwrap_or_else(|e| e.into_inner());
        project.name = pf.name.clone();
        project.path = Some(path.to_string_lossy().to_string());
        project.dirty = false;
        project.notes_markdown = pf.notes_markdown.clone();
        project.base_scale = pf.base_scale.clone();
        project.use_custom_scale = pf.use_custom_scale;
        project.custom_scale = pf.custom_scale.clone();
        project.beats_per_bar = pf.beats_per_bar;
        project.time_signature_denominator = pf.time_signature_denominator;
        project.grid_size = pf.grid_size.clone();
        project.stretch_algorithm_override = pf.synth_config.stretch_algorithm_override;
        project.hifigan_mel_stretch_override = pf.synth_config.hifigan_mel_stretch_override;
        project.save_undo_history = pf.save_undo_history;
        timeline.project_scale_notes = effective_scale_notes(
            &project.base_scale,
            project.use_custom_scale,
            project.custom_scale.as_ref(),
        );
        self.document.sync_project_record_from_tempo_map(&mut timeline, &mut project);
        drop(project);

        *self.document.timeline.lock().unwrap_or_else(|e| e.into_inner()) = timeline;
        *self.document.timeline_history.lock().unwrap_or_else(|e| e.into_inner()) =
            TimelineHistory::default();
        *self.project_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.to_path_buf());
        *self.project_sha256.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(hifishifter_editor_service::path_safety::sha256_bytes(&bytes));
        *self.missing_files.lock().unwrap_or_else(|e| e.into_inner()) = missing.clone();
        self.dirty.store(false, Ordering::Release);
        self.document.bump_timeline_version();

        Ok(json!({
            "ok": true,
            "action": "open",
            "path": path.to_string_lossy(),
            "name": pf.name,
            "project_file_version": pf.version,
            "revision": self.revision(),
            "missing_files": missing,
        }))
    }

    /// Save the active project to its current path.
    pub fn save(&self) -> Result<Value, Failure> {
        let Some(path) = self.current_project_path() else {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "the active project has no path yet; use save_as with an explicit path",
            ));
        };
        self.save_to(&path, true)
    }

    /// Save the active project to an explicit path (becomes the active path).
    pub fn save_as(&self, path: &Path, overwrite: bool) -> Result<Value, Failure> {
        self.save_to(path, overwrite)
    }

    fn save_to(&self, path: &Path, overwrite: bool) -> Result<Value, Failure> {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Untitled")
            .to_string();
        let pf = EditorHost::build_project_file_snapshot(self, path, &name);
        let bytes = serialize_project_file_for_path(&pf, path)
            .map_err(|e| Failure::new(McpErrorCode::SaveFailed.as_str(), e))?;
        let path_text = path.to_string_lossy().to_string();
        let same_as_current = self
            .current_project_path()
            .map(|current| same_path(&current, path))
            .unwrap_or(false);

        if same_as_current {
            // Saving the active project is an explicit overwrite; still verify the
            // file-level CAS recorded at open time.
            let expected = self.project_sha256.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some(expected) = expected {
                if let Ok(current) = std::fs::read(path) {
                    if hifishifter_editor_service::path_safety::sha256_bytes(&current) != expected {
                        return Err(Failure::new(
                            McpErrorCode::RevisionConflict.as_str(),
                            "the project file changed on disk since it was opened; re-open it or retry with force",
                        )
                        .with_details(json!({ "path": path_text, "reason": "file_changed_on_disk" })));
                    }
                }
            }
            write_atomic(path, &bytes)?;
        } else {
            hifishifter_editor_service::path_safety::write_bytes_atomic(
                self,
                &self.document.control,
                &path_text,
                "project path",
                &bytes,
                overwrite,
            )?;
        }

        {
            let mut project = self.document.project.lock().unwrap_or_else(|e| e.into_inner());
            project.path = Some(path_text.clone());
            project.name = name;
            project.dirty = false;
        }
        *self.project_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.to_path_buf());
        *self.project_sha256.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(hifishifter_editor_service::path_safety::sha256_bytes(&bytes));
        self.dirty.store(false, Ordering::Release);
        Ok(json!({
            "ok": true,
            "action": "save",
            "path": path_text,
            "bytes": bytes.len(),
            "sha256": hifishifter_editor_service::path_safety::sha256_bytes(&bytes),
            "revision": self.revision(),
        }))
    }

    /// Replace the active document with a blank project (optionally saved to a path).
    pub fn new_project(&self, path: Option<&Path>, name: Option<&str>) -> Result<Value, Failure> {
        let name = name
            .map(str::to_owned)
            .or_else(|| path.and_then(|p| p.file_stem()).and_then(|s| s.to_str()).map(str::to_owned))
            .unwrap_or_else(|| "Untitled".to_string());
        *self.document.timeline.lock().unwrap_or_else(|e| e.into_inner()) = TimelineState::default();
        *self.document.timeline_history.lock().unwrap_or_else(|e| e.into_inner()) =
            TimelineHistory::default();
        {
            let mut project = self.document.project.lock().unwrap_or_else(|e| e.into_inner());
            *project = ProjectState::default();
            project.name = name.clone();
        }
        *self.project_path.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.project_sha256.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.dirty.store(false, Ordering::Release);
        self.document.bump_timeline_version();
        if let Some(path) = path {
            return self.save_as(path, self.config.overwrite);
        }
        Ok(json!({ "ok": true, "action": "new", "name": name, "revision": self.revision() }))
    }

    /// Create a blank project at `path` with explicit initial values.
    ///
    /// This is the `hfs project new` convenience path: unlike a plain
    /// `new_project(Some(path))` it can set the initial tempo, project length,
    /// base scale and beats-per-bar before the first save.
    pub fn new_project_with(
        &self,
        path: &Path,
        name: Option<&str>,
        bpm: Option<f64>,
        project_sec: Option<f64>,
        base_scale: Option<&str>,
        beats_per_bar: Option<u32>,
    ) -> Result<Value, Failure> {
        self.new_project(None, name)?;
        let normalized_scale = base_scale.map(hifishifter_kernel::state::normalize_scale_key);
        {
            let mut tl = self.document.timeline.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bpm) = bpm { tl.bpm = bpm; }
            if let Some(sec) = project_sec { tl.set_project_length(sec); }
            if let Some(scale) = normalized_scale.as_deref() {
                tl.project_scale_notes = effective_scale_notes(scale, false, None);
            }
        }
        {
            let mut project = self.document.project.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(scale) = normalized_scale { project.base_scale = scale; }
            if let Some(beats) = beats_per_bar { project.beats_per_bar = beats; }
        }
        let file_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Untitled")
            .to_string();
        let mut pf = EditorHost::build_project_file_snapshot(self, path, &file_name);
        // build_project_file_snapshot derives project_sec from clip content; an
        // explicit --project-sec must survive the initial save.
        if let Some(sec) = project_sec {
            pf.timeline.project_sec = sec.max(4.0);
        }
        let bytes = serialize_project_file_for_path(&pf, path)
            .map_err(|e| Failure::new(McpErrorCode::SaveFailed.as_str(), e))?;
        let path_text = path.to_string_lossy().to_string();
        hifishifter_editor_service::path_safety::write_bytes_atomic(
            self,
            &self.document.control,
            &path_text,
            "project path",
            &bytes,
            self.config.overwrite,
        )?;
        {
            let mut project = self.document.project.lock().unwrap_or_else(|e| e.into_inner());
            project.path = Some(path_text.clone());
            project.name = file_name;
            project.dirty = false;
        }
        *self.project_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.to_path_buf());
        *self.project_sha256.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(hifishifter_editor_service::path_safety::sha256_bytes(&bytes));
        self.dirty.store(false, Ordering::Release);
        Ok(json!({
            "ok": true,
            "action": "save",
            "path": path_text,
            "bytes": bytes.len(),
            "sha256": hifishifter_editor_service::path_safety::sha256_bytes(&bytes),
            "revision": self.revision(),
        }))
    }

    /// Execute one shared `EditorRequest` synchronously.
    pub fn execute(&self, request: EditorRequest) -> Value {
        hifishifter_editor_service::editor::execute_with_host_cancel(self, None, request)
    }

    /// Synchronous readiness barrier (headless has no background scheduler).
    pub fn ensure_ready(&self, roots: &[String]) -> Value {
        let status = hifishifter_kernel::pitch_analysis::ensure_ready_for_roots(
            &self.document.timeline,
            roots,
            None,
        );
        serde_json::to_value(status).unwrap_or(Value::Null)
    }
}

fn load_ui_settings(config: &HeadlessConfig) -> UiSettings {
    if config.isolated {
        return UiSettings::default();
    }
    match hifishifter_kernel::app_paths::config_dir() {
        Some(dir) => hifishifter_kernel::config::load_ui_settings(&dir),
        None => UiSettings::default(),
    }
}

fn effective_scale_notes(
    base_scale: &str,
    use_custom_scale: bool,
    custom_scale: Option<&hifishifter_kernel::project::CustomScale>,
) -> Vec<u8> {
    if use_custom_scale {
        if let Some(custom) = custom_scale {
            let normalized = custom.normalized();
            if !normalized.notes.is_empty() {
                return normalized.notes;
            }
        }
    }
    hifishifter_kernel::state::scale_notes_for_key(base_scale)
        .unwrap_or_else(|| vec![0, 2, 4, 5, 7, 9, 11])
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Atomic same-directory write (used for explicit save of the active project).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), Failure> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let mut temp = tempfile::NamedTempFile::new_in(parent)
        .map_err(|e| Failure::new(McpErrorCode::SaveFailed.as_str(), e.to_string()))?;
    use std::io::Write;
    temp.write_all(bytes)
        .map_err(|e| Failure::new(McpErrorCode::SaveFailed.as_str(), e.to_string()))?;
    temp.as_file()
        .sync_all()
        .map_err(|e| Failure::new(McpErrorCode::SaveFailed.as_str(), e.to_string()))?;
    temp.persist(path)
        .map_err(|e| Failure::new(McpErrorCode::SaveFailed.as_str(), e.error.to_string()))?;
    Ok(())
}

impl EditorHost for HeadlessSession {
    fn timeline(&self) -> &Mutex<TimelineState> {
        &self.document.timeline
    }
    fn timeline_history(&self) -> &Mutex<TimelineHistory> {
        &self.document.timeline_history
    }
    fn project(&self) -> &Mutex<ProjectState> {
        &self.document.project
    }
    fn ui_settings(&self) -> Arc<UiSettings> {
        self.document.ui_settings.clone()
    }
    fn project_meta_payload(&self) -> ProjectMetaPayload {
        self.document.project_meta_payload()
    }
    fn timeline_version(&self) -> u64 {
        self.document.timeline_version.load(Ordering::Acquire)
    }
    fn param_curve_revision(&self) -> u64 {
        self.document.param_curve_revision.load(Ordering::Acquire)
    }
    fn bump_timeline_version(&self) -> u64 {
        self.document.bump_timeline_version()
    }
    fn mark_project_dirty(&self) {
        self.document.mark_project_dirty();
        self.dirty.store(true, Ordering::Release);
    }
    fn history_state_json(&self) -> Value {
        self.document.history_state_json()
    }
    fn set_history_position_guarded(
        &self,
        target: usize,
        intent: HistoryJumpIntent,
        expected: Option<(&str, &str)>,
    ) -> HistoryJumpOutcome {
        self.document.set_history_position_guarded(target, intent, expected)
    }
    fn checkpoint_timeline_with_source(
        &self,
        snapshot: &TimelineState,
        op: HistoryOp,
        source: HistorySource,
        detail_label: Option<String>,
    ) {
        self.document
            .checkpoint_timeline_with_source(snapshot, op, source, detail_label)
    }
    fn suppress_checkpoints(&self) -> bool {
        self.document.suppress_checkpoints.load(Ordering::Acquire)
    }
    fn sync_project_record_from_tempo_map(&self, tl: &mut TimelineState, p: &mut ProjectState) {
        self.document.sync_project_record_from_tempo_map(tl, p)
    }
    fn control(&self) -> &McpControl {
        &self.document.control
    }
    fn session_id(&self) -> &str {
        &self.document.session_id
    }
    fn notify_project_changed(&self, _revision: &str) {}
    fn notify_notebook_changed(&self, _revision: &str) {}
    fn schedule_pitch_analysis(&self, root_track_id: &str) {
        let _ = hifishifter_kernel::pitch_analysis::ensure_ready_for_roots(
            &self.document.timeline,
            &[root_track_id.to_string()],
            None,
        );
    }
    fn request_clip_pitch_analysis(&self) {}
    fn request_view(&self, _request: ViewRequest) -> Value {
        json!({
            "ok": false,
            "code": McpErrorCode::McpHostCapabilityUnavailable.as_str(),
            "message": "hfs_editor_view is not available on the headless surface",
            "details": { "surface": "headless" }
        })
    }
    fn transport(&self, _request: &TransportRequest) -> Value {
        json!({
            "ok": false,
            "code": McpErrorCode::McpHostCapabilityUnavailable.as_str(),
            "message": "hfs_transport is not available on the headless surface",
            "details": { "surface": "headless" }
        })
    }
    fn playback_state(&self) -> Result<Value, Failure> {
        Ok(json!({ "ok": true, "is_playing": false, "position_sec": 0.0, "surface": "headless" }))
    }
    fn project_action(&self, action: &ProjectAction) -> Result<Value, Failure> {
        match action {
            ProjectAction::Status => Ok(json!({
                "ok": true,
                "action": "status",
                "project": self.document.project_meta_payload(),
                "revision": self.revision(),
            })),
            ProjectAction::New { discard_unsaved } => {
                self.require_clean(*discard_unsaved)?;
                self.new_project(None, None)
            }
            ProjectAction::Open { path, force, discard_unsaved } => {
                self.require_clean(*discard_unsaved)?;
                let allowed = hifishifter_editor_service::path_safety::ensure_allowed_read(
                    self,
                    &self.document.control,
                    path,
                    "project path",
                )?;
                self.open(&allowed, force.unwrap_or(false))
            }
            ProjectAction::Save => self.save(),
            ProjectAction::SaveAs { path, overwrite } => {
                let allowed = hifishifter_editor_service::path_safety::ensure_allowed_output(
                    self,
                    &self.document.control,
                    path,
                    "project path",
                    overwrite.unwrap_or(false),
                )?;
                self.save_as(&allowed, overwrite.unwrap_or(false))
            }
            ProjectAction::Import { .. } => Err(Failure::new(
                McpErrorCode::McpHostCapabilityUnavailable.as_str(),
                "hfs_project import is not available on the headless surface",
            )),
            ProjectAction::Close { discard_unsaved } => {
                self.require_clean(*discard_unsaved)?;
                self.new_project(None, None)
            }
        }
    }
    fn onnx_status(&self) -> Value {
        json!({
            "compiled": hifishifter_kernel::nsf_hifigan_onnx::compiled(),
            "available": hifishifter_kernel::nsf_hifigan_onnx::is_available(),
            "error": hifishifter_kernel::nsf_hifigan_onnx::model_load_error(),
            "epChoice": hifishifter_kernel::nsf_hifigan_onnx::ep_choice(),
        })
    }
    fn vslib_status(&self) -> Value {
        #[cfg(all(feature = "vslib", target_os = "windows", target_arch = "x86_64"))]
        {
            let version = hifishifter_kernel::vslib::probe();
            json!({
                "compiled": true,
                "available": version.is_some(),
                "version": version,
                "error": if version.is_some() { Value::Null } else { json!("vslib: VslibGetVersion did not return a valid version") },
            })
        }
        #[cfg(not(all(feature = "vslib", target_os = "windows", target_arch = "x86_64")))]
        {
            json!({
                "compiled": false,
                "available": false,
                "version": Value::Null,
                "error": if cfg!(feature = "vslib") { "vslib: only available on Windows x86_64" } else { "vslib: feature not enabled" },
            })
        }
    }
    fn build_project_file_snapshot(&self, path: &Path, name: &str) -> ProjectFile {
        EditorHost::build_project_file_snapshot(&self.document, path, name)
    }
    fn surface(&self) -> McpSurface {
        McpSurface::Headless
    }
    fn has_gui_view(&self) -> bool {
        false
    }
    fn content_revision(&self, tl: &TimelineState) -> Option<String> {
        Some(Self::revision_for(tl))
    }
    fn headless_context(&self) -> Option<Value> {
        Some(json!({
            "project_path": self.current_project_path().map(|p| p.to_string_lossy().to_string()),
            "session_id": self.document.session_id,
            "temp_dir": self.temp_dir.as_ref().map(|p| p.to_string_lossy().to_string()),
            "prepare": "sync",
            "models": crate::models::status_value(),
        }))
    }
}

impl HeadlessSession {
    fn require_clean(&self, discard_unsaved: Option<bool>) -> Result<(), Failure> {
        if self.dirty.load(Ordering::Acquire) && discard_unsaved != Some(true) {
            return Err(Failure::new(
                McpErrorCode::ProjectDirty.as_str(),
                "the active project has unsaved changes; pass discard_unsaved=true only after explicit user confirmation",
            )
            .with_details(json!({ "reason": "unsaved_changes" })));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hifishifter_mcp::{EditRequest, Operation, ValidateRequest};

    fn config(dir: &Path) -> HeadlessConfig {
        HeadlessConfig { workspace: dir.to_path_buf(), ..HeadlessConfig::default() }
    }

    #[test]
    fn revision_is_content_derived_and_stable() {
        let dir = tempfile::tempdir().unwrap();
        let a = HeadlessSession::new(config(dir.path()));
        let b = HeadlessSession::new(config(dir.path()));
        assert_eq!(a.revision(), b.revision());
        let before = a.revision();
        assert!(before.starts_with("hfs1:"));
        assert_eq!(before.len(), "hfs1:".len() + 16);
        assert!(before["hfs1:".len()..].chars().all(|c| c.is_ascii_hexdigit()));
        let result = a.execute(EditorRequest::Edit(EditRequest {
            expected_revision: Some(before.clone()),
            expected_scope: None,
            idempotency_key: "rev-test".into(),
            label: None,
            operations: vec![Operation::CreateTrack {
                client_id: "c1".into(),
                name: "New Track".into(),
                parent_id: None,
                index: None,
            }],
        }));
        assert_eq!(result["ok"], json!(true), "{result}");
        assert_ne!(a.revision(), before);
    }

    #[test]
    fn save_as_refuses_existing_target_without_overwrite() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        session.new_project(None, Some("x")).unwrap();
        let target = dir.path().join("existing.hshp");
        std::fs::write(&target, b"not a project").unwrap();
        let failure = session.save_as(&target, false).unwrap_err();
        assert_eq!(failure.code, "MCP_OVERWRITE_DENIED");
        let mut overwrite = config(dir.path());
        overwrite.overwrite = true;
        let session = HeadlessSession::new(overwrite);
        session.new_project(None, Some("x")).unwrap();
        let saved = session.save_as(&target, true).unwrap();
        assert_eq!(saved["ok"], json!(true));
    }

    #[test]
    fn new_project_with_applies_options() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        let path = dir.path().join("opts.hshp");
        session
            .new_project_with(&path, Some("opts"), Some(90.0), Some(120.0), Some("D"), Some(3))
            .unwrap();
        let reloaded = HeadlessSession::new(config(dir.path()));
        reloaded.open(&path, false).unwrap();
        let tl = reloaded.document.timeline.lock().unwrap();
        assert_eq!(tl.bpm, 90.0);
        assert_eq!(tl.project_sec, 120.0);
        drop(tl);
        let p = reloaded.document.project.lock().unwrap();
        assert_eq!(p.base_scale, "D");
        assert_eq!(p.beats_per_bar, 3);
    }

    #[test]
    fn save_reopen_preserves_edit_revision() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        session.new_project(None, Some("p")).unwrap();
        let before = session.revision();
        let result = session.execute(EditorRequest::Edit(EditRequest {
            expected_revision: Some(before.clone()),
            expected_scope: None,
            idempotency_key: "k1".into(),
            label: None,
            operations: vec![Operation::CreateTrack {
                client_id: "c1".into(),
                name: "New Track".into(),
                parent_id: None,
                index: None,
            }],
        }));
        assert_eq!(result["ok"], json!(true), "{result}");
        let path = dir.path().join("p.hshp");
        session.save_as(&path, false).unwrap();
        let after_edit = session.revision();
        let reloaded = HeadlessSession::new(config(dir.path()));
        reloaded.open(&path, false).unwrap();
        assert_eq!(after_edit, reloaded.revision());
    }

    #[test]
    fn validate_reports_ok_for_new_project() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        session.new_project(None, Some("validate")).unwrap();
        let report = hifishifter_editor_service::validate::execute_validate(&session, &ValidateRequest::default()).unwrap();
        assert_eq!(report["ok"], json!(true));
        assert_eq!(report["summary"]["errors"], json!(0));
        assert_eq!(report["findings"].as_array().unwrap().len(), 0);
        assert_eq!(report["for_render_ready"].as_bool(), None);
    }

    #[test]
    fn validate_for_render_rejects_empty_timeline() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        session.new_project(None, Some("validate")).unwrap();
        let request = ValidateRequest { for_render: Some(true), ..ValidateRequest::default() };
        let report = hifishifter_editor_service::validate::execute_validate(&session, &request).unwrap();
        assert_eq!(report["ok"], json!(false));
        assert_eq!(report["for_render_ready"], json!(false));
    }
}
