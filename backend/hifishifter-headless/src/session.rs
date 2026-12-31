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
    finalize_timeline_for_session_with_receipt, load_boundary_migration_receipt,
    load_project_file_with_report, read_project_file_version, serialize_project_file_for_path,
    ProjectFile, CURRENT_PROJECT_FILE_VERSION,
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
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// One headless document session.
pub struct HeadlessSession {
    pub document: DocumentRuntime,
    pub config: HeadlessConfig,
    pub project_path: Mutex<Option<PathBuf>>,
    pub project_sha256: Mutex<Option<String>>,
    pub missing_files: Mutex<Vec<String>>,
    pub dirty: AtomicBool,
    /// Whether a project is active in this session.
    ///
    /// A fresh `HeadlessSession` has a default timeline but no project: the
    /// one-shot CLI creates the session without opening anything. Opening,
    /// creating or saving a project makes it active; closing it replaces it
    /// with a blank active project (matching the App's always-open document).
    pub active_project: AtomicBool,
    /// Receipts from the load-boundary normalization run that produced this session.
    pub normalization_receipts: Mutex<Vec<Value>>,
}

impl HeadlessSession {
    pub fn new(config: HeadlessConfig) -> Self {
        let document = DocumentRuntime {
            revision_override: Some(Arc::new(Self::revision_for)),
            ui_settings: Arc::new(load_ui_settings(&config)),
            ..DocumentRuntime::default()
        };
        document.control.set_permissions(config.permissions());
        Self {
            document,
            config,
            project_path: Mutex::new(None),
            project_sha256: Mutex::new(None),
            missing_files: Mutex::new(Vec::new()),
            dirty: AtomicBool::new(false),
            active_project: AtomicBool::new(false),
            normalization_receipts: Mutex::new(Vec::new()),
        }
    }

    /// Content-derived, cross-process-stable revision: `hifs1:<16 hex>`.
    pub fn revision(&self) -> String {
        let tl = self
            .document
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        Self::revision_for(&tl)
    }

    /// Revision for an already-locked timeline snapshot (never re-locks).
    ///
    /// The fingerprint covers the timeline; the settings digest covers the
    /// audio-affecting process settings (stretch algorithm, mel stretch,
    /// channel import policy, unvoiced pitch policy) so that the same timeline
    /// under different settings gets a different revision.
    pub fn revision_for(tl: &TimelineState) -> String {
        let fingerprint = hifishifter_kernel::state::timeline_edit_fingerprint(tl);
        let digest = Self::settings_digest();
        let hash = blake3::hash(format!("{fingerprint}\0{digest}").as_bytes());
        format!("hifs1:{}", &hash.to_hex()[..16])
    }

    /// Stable digest of the audio-affecting settings (16 hex chars).
    ///
    /// Pure UI fields (theme, zoom, snap display) never participate. The
    /// values come from the process-level state that `ui_settings_apply::apply`
    /// filled from UiSettings, so it equals the App's effective settings.
    pub fn settings_digest() -> String {
        let runtime = hifishifter_kernel::time_stretch::current_runtime_stretch_settings();
        let policy = hifishifter_kernel::config::channel_import_policy();
        let unvoiced = hifishifter_kernel::config::unvoiced_pitch_policy();
        Self::settings_digest_of(&runtime, &policy, unvoiced)
    }

    /// Pure digest helper (exposed for tests).
    pub fn settings_digest_of(
        runtime: &hifishifter_kernel::time_stretch::RuntimeStretchSettings,
        policy: &hifishifter_kernel::config::ChannelImportPolicy,
        unvoiced: hifishifter_kernel::pitch_bridge::UnvoicedFill,
    ) -> String {
        let material = json!({
            "stretch": runtime.effective_algorithm(),
            "mel": runtime.effective_hifigan_mel_stretch(),
            "channel_import_policy": serde_json::to_value(policy).unwrap_or(Value::Null),
            "unvoiced_pitch_policy": unvoiced.as_name(),
        });
        let digest = blake3::hash(material.to_string().as_bytes());
        digest.to_hex()[..16].to_string()
    }

    pub fn current_project_path(&self) -> Option<PathBuf> {
        self.project_path
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    pub fn missing_files(&self) -> Vec<String> {
        self.missing_files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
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
        let (pf, migration_report) = load_project_file_with_report(&bytes)
            .map_err(|error| Failure::new(McpErrorCode::ProjectInvalid.as_str(), error))?;
        let (mut timeline, missing, normalization_receipt) =
            finalize_timeline_for_session_with_receipt(pf.timeline, path, pf.version);
        let normalization_receipt =
            load_boundary_migration_receipt(&migration_report, &normalization_receipt);
        *self
            .normalization_receipts
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = vec![normalization_receipt];

        let mut project = self
            .document
            .project
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        project.name = pf.name.clone();
        project.path = Some(hifishifter_editor_service::path_safety::path_string(path));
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
        self.document
            .sync_project_record_from_tempo_map(&mut timeline, &mut project);
        drop(project);
        // The project's stretch overrides live in the process-level runtime
        // settings (the App syncs the same way when it opens a project).
        hifishifter_kernel::time_stretch::update_project_stretch_overrides(
            pf.synth_config.stretch_algorithm_override,
            pf.synth_config.hifigan_mel_stretch_override,
        );

        *self
            .document
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = timeline;
        *self
            .document
            .timeline_history
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = TimelineHistory::default();
        *self.project_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.to_path_buf());
        *self
            .project_sha256
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(
            hifishifter_editor_service::path_safety::sha256_bytes(&bytes),
        );
        *self.missing_files.lock().unwrap_or_else(|e| e.into_inner()) = missing.clone();
        self.dirty.store(false, Ordering::Release);
        self.active_project.store(true, Ordering::Release);
        self.document.bump_timeline_version();

        Ok(json!({
            "ok": true,
            "action": "open",
            "path": hifishifter_editor_service::path_safety::path_string(path),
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
        self.save_to(
            &hifishifter_editor_service::path_safety::ResolvedPath::from_io(path),
            true,
        )
    }

    /// Save the active project to an explicit path (becomes the active path).
    pub fn save_as(&self, path: &Path, overwrite: bool) -> Result<Value, Failure> {
        let resolved = hifishifter_editor_service::path_safety::canonical_candidate(
            &hifishifter_editor_service::path_safety::path_string(path),
        )?;
        self.save_to(&resolved, overwrite)
    }

    fn save_to(
        &self,
        path: &hifishifter_editor_service::path_safety::ResolvedPath,
        overwrite: bool,
    ) -> Result<Value, Failure> {
        // Saving never renames the project: the display name is ProjectState
        // state, not a function of the destination file name (R2-03).
        let name = self
            .document
            .project
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .name
            .clone();
        let pf = EditorHost::build_project_file_snapshot(self, path.io(), &name);
        let bytes = serialize_project_file_for_path(&pf, path.io())
            .map_err(|e| Failure::new(McpErrorCode::SaveFailed.as_str(), e))?;
        let path_text = path.display().to_string();
        let same_as_current = self
            .current_project_path()
            .map(|current| same_path(&current, path.io()))
            .unwrap_or(false);

        if same_as_current {
            // Saving the active project is an explicit overwrite; still verify the
            // file-level CAS recorded at open time.
            let expected = self
                .project_sha256
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(expected) = expected {
                if let Ok(current) = std::fs::read(path.io()) {
                    if hifishifter_editor_service::path_safety::sha256_bytes(&current) != expected {
                        return Err(Failure::new(
                            McpErrorCode::RevisionConflict.as_str(),
                            "the project file changed on disk since it was opened; re-open it or retry with force",
                        )
                        .with_details(json!({ "path": path_text, "reason": "file_changed_on_disk" })));
                    }
                }
            }
            write_atomic(path.io(), &bytes)?;
        } else {
            hifishifter_editor_service::path_safety::write_bytes_atomic_resolved(
                self,
                &self.document.control,
                path,
                "project path",
                &bytes,
                overwrite,
            )?;
        }

        {
            let mut project = self
                .document
                .project
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            project.path = Some(path_text.clone());
            project.dirty = false;
        }
        *self.project_path.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(path.io().to_path_buf());
        *self
            .project_sha256
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(
            hifishifter_editor_service::path_safety::sha256_bytes(&bytes),
        );
        self.dirty.store(false, Ordering::Release);
        self.active_project.store(true, Ordering::Release);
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
            .or_else(|| {
                path.and_then(|p| p.file_stem())
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "Untitled".to_string());
        *self
            .document
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = TimelineState::default();
        *self
            .document
            .timeline_history
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = TimelineHistory::default();
        {
            let mut project = self
                .document
                .project
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *project = ProjectState::default();
            project.name = name.clone();
        }
        hifishifter_kernel::time_stretch::update_project_stretch_overrides(None, None);
        *self.project_path.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self
            .project_sha256
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        self.dirty.store(false, Ordering::Release);
        self.active_project.store(true, Ordering::Release);
        self.document.bump_timeline_version();
        if let Some(path) = path {
            return self.save_as(path, self.config.overwrite);
        }
        Ok(json!({ "ok": true, "action": "new", "name": name, "revision": self.revision() }))
    }

    /// Create a blank project at `path` with explicit initial values.
    ///
    /// This is the `hifs project new` convenience path: unlike a plain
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
            let mut tl = self
                .document
                .timeline
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(bpm) = bpm {
                tl.bpm = bpm;
            }
            if let Some(sec) = project_sec {
                tl.set_project_length(sec);
            }
            if let Some(scale) = normalized_scale.as_deref() {
                tl.project_scale_notes = effective_scale_notes(scale, false, None);
            }
        }
        {
            let mut project = self
                .document
                .project
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(scale) = normalized_scale {
                project.base_scale = scale;
            }
            if let Some(beats) = beats_per_bar {
                project.beats_per_bar = beats;
            }
        }
        // The name chosen by new_project (explicit or its path-stem default) is
        // authoritative for the first save as well (R2-03).
        let name = self
            .document
            .project
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .name
            .clone();
        let mut pf = EditorHost::build_project_file_snapshot(self, path, &name);
        // build_project_file_snapshot derives project_sec from clip content; an
        // explicit --project-sec must survive the initial save.
        if let Some(sec) = project_sec {
            pf.timeline.project_sec = sec.max(4.0);
        }
        let bytes = serialize_project_file_for_path(&pf, path)
            .map_err(|e| Failure::new(McpErrorCode::SaveFailed.as_str(), e))?;
        let path_text = hifishifter_editor_service::path_safety::path_string(path);
        hifishifter_editor_service::path_safety::write_bytes_atomic(
            self,
            &self.document.control,
            &path_text,
            "project path",
            &bytes,
            self.config.overwrite,
        )?;
        {
            let mut project = self
                .document
                .project
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            project.path = Some(path_text.clone());
            project.dirty = false;
        }
        *self.project_path.lock().unwrap_or_else(|e| e.into_inner()) = Some(path.to_path_buf());
        *self
            .project_sha256
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(
            hifishifter_editor_service::path_safety::sha256_bytes(&bytes),
        );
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
        self.execute_with_cancel(request, None)
    }

    /// Execute one request with an optional cooperative cancellation flag.
    pub fn execute_with_cancel(
        &self,
        request: EditorRequest,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Value {
        hifishifter_editor_service::editor::execute_with_host_cancel(self, cancel, request)
    }

    /// Allow (or revoke) overwrite permission for this session's remaining requests.
    ///
    /// The CLI single-command model treats "the user wrote --overwrite or the
    /// request says overwrite:true" as the authorization; this is how that
    /// decision reaches the permission snapshot created at session construction.
    pub fn set_overwrite_allowed(&self, allowed: bool) {
        let mut permissions = self.document.control.permissions_snapshot();
        if permissions.allow_overwrite != allowed {
            permissions.allow_overwrite = allowed;
            self.document.control.set_permissions(permissions);
        }
    }

    /// Add the parent directories of explicit output paths to this session's
    /// writable roots (the same rule `--output` uses via config.allow_write).
    pub fn authorize_output_paths(&self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        let mut permissions = self.document.control.permissions_snapshot();
        let mut changed = false;
        for path in paths {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    permissions.file_roots.push(parent.to_path_buf());
                    changed = true;
                }
            }
        }
        if changed {
            permissions.file_roots.sort();
            permissions.file_roots.dedup();
            self.document.control.set_permissions(permissions);
        }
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

/// Process-wide Ctrl-C flag. The flag is installed once per process; the
/// per-request watchdog below also polls it, so Ctrl-C reaches the same
/// cooperative cancellation points as `--timeout`.
static PROCESS_CANCEL: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// Install the Ctrl-C listener. Returns the shared flag; idempotent.
pub fn install_process_cancel() -> Arc<AtomicBool> {
    PROCESS_CANCEL
        .get_or_init(|| {
            let flag = Arc::new(AtomicBool::new(false));
            let flag_for_signal = flag.clone();
            std::thread::spawn(move || {
                let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    return;
                };
                if runtime.block_on(tokio::signal::ctrl_c()).is_ok() {
                    flag_for_signal.store(true, Ordering::SeqCst);
                }
            });
            flag
        })
        .clone()
}

pub fn process_cancel_flag() -> Option<Arc<AtomicBool>> {
    PROCESS_CANCEL.get().cloned()
}

/// Run one request with a cooperative watchdog timeout.
///
/// `timeout_secs == 0` means unlimited. The watchdog sets the shared
/// cancellation flag that the editor service checks at its cancellation
/// points; a request that never reaches one completes normally. Ctrl-C sets
/// the same flag through `install_process_cancel`.
pub fn execute_with_timeout(
    session: &HeadlessSession,
    request: EditorRequest,
    timeout_secs: u64,
) -> Value {
    log::debug!("execute request (timeout_secs={timeout_secs})");
    let process_cancel = process_cancel_flag();
    if timeout_secs == 0 && process_cancel.is_none() {
        return session.execute(request);
    }
    let flag = Arc::new(AtomicBool::new(false));
    let flag_for_watchdog = flag.clone();
    let process_cancel_for_watchdog = process_cancel.clone();
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        let deadline =
            (timeout_secs > 0).then(|| Instant::now() + Duration::from_secs(timeout_secs));
        loop {
            if rx.recv_timeout(Duration::from_millis(25)).is_ok() {
                return;
            }
            if process_cancel_for_watchdog
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            {
                flag_for_watchdog.store(true, Ordering::Release);
                return;
            }
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                flag_for_watchdog.store(true, Ordering::Release);
                return;
            }
        }
    });
    let mut result = session.execute_with_cancel(request, Some(flag.clone()));
    let _ = tx.send(());
    let _ = watchdog.join();
    if result.get("ok").and_then(Value::as_bool) == Some(false)
        && result.get("code").and_then(Value::as_str) == Some("MCP_CANCELLED")
        && flag.load(Ordering::Acquire)
    {
        let interrupted = process_cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire));
        if let Some(object) = result.as_object_mut() {
            let details = object.entry("details").or_insert_with(|| json!({}));
            if !details.is_object() {
                *details = json!({});
            }
            if let Some(map) = details.as_object_mut() {
                map.insert(
                    "reason".into(),
                    json!(if interrupted { "signal" } else { "timeout" }),
                );
                if !interrupted {
                    map.insert("timeout_secs".into(), json!(timeout_secs));
                }
            }
        }
    }
    log::debug!(
        "request finished: ok={}",
        result.get("ok").and_then(Value::as_bool).unwrap_or(false)
    );
    result
}

/// Provenance summary attached to render / batch results: which settings
/// digest and which model version produced the output.
pub fn provenance_value(config: &HeadlessConfig) -> Value {
    let models = crate::models::status_value();
    json!({
        "settings_digest": HeadlessSession::settings_digest(),
        "models_version": models.get("version").cloned().unwrap_or(Value::Null),
        "models_source": models.get("source").cloned().unwrap_or(Value::Null),
        "models_status": models.get("status").cloned().unwrap_or(Value::Null),
        "isolated": config.isolated,
    })
}

/// Load UiSettings the same way the App does, including the normalization
/// steps that keep hand-edited config values from leaking into the runtime.
pub fn load_ui_settings(config: &HeadlessConfig) -> UiSettings {
    let mut settings = if config.isolated {
        UiSettings::default()
    } else {
        match hifishifter_kernel::app_paths::config_dir() {
            Some(dir) => hifishifter_kernel::config::load_ui_settings(&dir),
            None => UiSettings::default(),
        }
    };
    settings.normalize_split_transition();
    settings.normalize_time_display();
    settings.render_cache = settings.render_cache.normalized();
    settings.channel_import_policy = settings.channel_import_policy.normalized();
    // Headless has no App gesture to prepare note blocks, and the GUI's
    // last-used method is not part of the project file. Use the deterministic
    // RMS detector unless the operation explicitly names a method.
    settings.silence_detect_options.method = "rms".to_string();
    settings
}

/// Apply UiSettings to the process-level consumers once per process.
///
/// `hifs` calls this before any session exists: ORT sessions, the global
/// stretch defaults, the import policies and the render cache are process-wide
/// singletons, so this is the only place a headless process may set them.
pub fn init_ui_settings(config: &HeadlessConfig) -> UiSettings {
    let settings = load_ui_settings(config);
    static APPLIED: OnceLock<()> = OnceLock::new();
    APPLIED.get_or_init(|| {
        hifishifter_kernel::ui_settings_apply::apply(&settings);
    });
    settings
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

/// Status payload for the ONNX vocoder backend.
///
/// Same shape as the App's `get_onnx_status` payload and
/// `hfs_get_edit_capabilities.algorithm_status.hifigan`. Shared by
/// `EditorHost::onnx_status` and `hifs describe --check.runtime`.
pub fn onnx_status_payload() -> Value {
    json!({
        "compiled": hifishifter_kernel::nsf_hifigan_onnx::compiled(),
        "available": hifishifter_kernel::nsf_hifigan_onnx::is_available(),
        "error": hifishifter_kernel::nsf_hifigan_onnx::model_load_error(),
        "epChoice": hifishifter_kernel::nsf_hifigan_onnx::ep_choice(),
    })
}

/// Status payload for the VsLib vocoder backend (same shape the App reports).
pub fn vslib_status_payload() -> Value {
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

impl EditorHost for HeadlessSession {
    fn has_active_project(&self) -> bool {
        self.active_project.load(Ordering::Acquire)
    }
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
        self.document
            .set_history_position_guarded(target, intent, expected)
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
    fn ensure_render(
        &self,
        cancel: Option<&AtomicBool>,
    ) -> Result<hifishifter_kernel::clip_render::ClipRenderReport, Failure> {
        // The headless process has no event loop or audio worker. Converge the
        // same pitch-analysis barrier synchronously, then run the same clip
        // renderer the App worker uses. No synthetic "queued" state is ever
        // reported to the caller: every pending clip becomes ready or failed.
        let roots: Vec<String> = {
            let tl = self
                .document
                .timeline
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut roots = Vec::new();
            for clip in &tl.clips {
                if hifishifter_kernel::pitch_editing::does_clip_need_processor_render(
                    &tl,
                    clip,
                    clip.start_sec.max(0.0),
                ) {
                    if let Some(root) = tl.resolve_root_track_id(&clip.track_id) {
                        if !roots.contains(&root) {
                            roots.push(root);
                        }
                    }
                }
            }
            roots
        };
        if !roots.is_empty() {
            let _ = hifishifter_kernel::pitch_analysis::ensure_ready_for_roots(
                &self.document.timeline,
                &roots,
                cancel,
            );
        }
        let snapshot = self
            .document
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Ok(hifishifter_kernel::clip_render::render_pending_clips(
            &snapshot, 44_100, cancel,
        ))
    }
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
            ProjectAction::Open {
                path,
                force,
                discard_unsaved,
            } => {
                self.require_clean(*discard_unsaved)?;
                let allowed = hifishifter_editor_service::path_safety::ensure_allowed_read(
                    self,
                    &self.document.control,
                    path,
                    "project path",
                )?;
                self.open(allowed.io(), force.unwrap_or(false))
            }
            ProjectAction::Save => self.save(),
            ProjectAction::Rename { name } => {
                let name = name.trim();
                if name.is_empty() || name.chars().count() > 200 {
                    return Err(Failure::new(
                        McpErrorCode::InvalidArgument.as_str(),
                        "project name must contain 1..200 characters",
                    ));
                }
                {
                    let mut project = self
                        .document
                        .project
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    project.name = name.to_string();
                }
                self.document.mark_project_dirty();
                self.dirty.store(true, Ordering::Release);
                Ok(json!({
                    "ok": true,
                    "action": "rename",
                    "revision": self.revision(),
                    "project": self.document.project_meta_payload(),
                }))
            }
            ProjectAction::SaveAs { path, overwrite } => {
                let allowed = hifishifter_editor_service::path_safety::ensure_allowed_output(
                    self,
                    &self.document.control,
                    path,
                    "project path",
                    overwrite.unwrap_or(false),
                )?;
                self.save_to(&allowed, overwrite.unwrap_or(false))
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
        onnx_status_payload()
    }
    fn vslib_status(&self) -> Value {
        vslib_status_payload()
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
            "project_path": self.current_project_path().map(|p| hifishifter_editor_service::path_safety::path_string(&p)),
            "session_id": self.document.session_id,
            "temp_dir": Value::Null,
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
    use hifishifter_mcp::{EditRequest, HistoryAction, HistoryRequest, Operation, ValidateRequest};

    fn config(dir: &Path) -> HeadlessConfig {
        HeadlessConfig {
            workspace: dir.to_path_buf(),
            ..HeadlessConfig::default()
        }
    }

    #[test]
    fn settings_digest_tracks_audio_settings_only() {
        use hifishifter_kernel::pitch_bridge::UnvoicedFill;
        use hifishifter_kernel::time_stretch::{RuntimeStretchSettings, UserStretchAlgorithm};
        let base = RuntimeStretchSettings::default();
        let soundtouch = RuntimeStretchSettings {
            default_algorithm: UserStretchAlgorithm::Soundtouch,
            ..base
        };
        let policy = hifishifter_kernel::config::ChannelImportPolicy::default();
        let digest = HeadlessSession::settings_digest_of(&base, &policy, UnvoicedFill::default());
        assert_eq!(digest.len(), 16);
        assert_eq!(
            digest,
            HeadlessSession::settings_digest_of(&base, &policy, UnvoicedFill::default())
        );
        assert_ne!(
            digest,
            HeadlessSession::settings_digest_of(&soundtouch, &policy, UnvoicedFill::default())
        );
        assert_ne!(
            digest,
            HeadlessSession::settings_digest_of(&base, &policy, UnvoicedFill::Dry)
        );
    }

    #[test]
    fn revision_is_content_derived_and_stable() {
        let dir = tempfile::tempdir().unwrap();
        let a = HeadlessSession::new(config(dir.path()));
        let b = HeadlessSession::new(config(dir.path()));
        assert_eq!(a.revision(), b.revision());
        let before = a.revision();
        assert!(before.starts_with("hifs1:"));
        assert_eq!(before.len(), "hifs1:".len() + 16);
        assert!(before["hifs1:".len()..]
            .chars()
            .all(|c| c.is_ascii_hexdigit()));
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
                compose_enabled: None,
                muted: None,
                solo: None,
                volume: None,
                color: None,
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
            .new_project_with(
                &path,
                Some("opts"),
                Some(90.0),
                Some(120.0),
                Some("D"),
                Some(3),
            )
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
                compose_enabled: None,
                muted: None,
                solo: None,
                volume: None,
                color: None,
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
        let report = hifishifter_editor_service::validate::execute_validate(
            &session,
            &ValidateRequest::default(),
        )
        .unwrap();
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
        let request = ValidateRequest {
            for_render: Some(true),
            ..ValidateRequest::default()
        };
        let report =
            hifishifter_editor_service::validate::execute_validate(&session, &request).unwrap();
        assert_eq!(report["ok"], json!(false));
        assert_eq!(report["for_render_ready"], json!(false));
    }

    #[test]
    fn validate_without_active_project_is_a_structured_invalid_argument() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        for for_render in [None, Some(true)] {
            let request = ValidateRequest {
                for_render,
                ..ValidateRequest::default()
            };
            let failure =
                hifishifter_editor_service::validate::execute_validate(&session, &request)
                    .unwrap_err();
            assert_eq!(failure.code, "INVALID_ARGUMENT");
            let details = failure.details.as_ref().expect("details");
            assert_eq!(details["reason"], json!("no_active_project"), "{details}");
            assert!(
                details["next_action"]
                    .as_str()
                    .is_some_and(|text| !text.is_empty()),
                "{details}"
            );
        }
        // Creating a project makes the same request read the live timeline again.
        session.new_project(None, Some("validate")).unwrap();
        let report = hifishifter_editor_service::validate::execute_validate(
            &session,
            &ValidateRequest::default(),
        )
        .unwrap();
        assert_eq!(report["ok"], json!(true));
    }

    #[test]
    fn wait_request_clears_curve_analysis_pending() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        session.new_project(None, Some("wait")).unwrap();
        let wav = dir.path().join("tone.wav");
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 44100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&wav, spec).unwrap();
            for i in 0..44100u32 {
                let t = i as f32 / 44100.0;
                let value = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.2;
                writer
                    .write_sample((value * i16::MAX as f32) as i16)
                    .unwrap();
            }
            writer.finalize().unwrap();
        }
        let operations: Vec<hifishifter_mcp::Operation> = serde_json::from_value(json!([
            {"kind": "create_track", "client_id": "voice", "name": "Voice"},
            {"kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": wav.to_string_lossy(), "start_sec": 0.0},
            {"kind": "patch_track", "track_id": "voice", "patch": {"compose_enabled": true}}
        ]))
        .unwrap();
        let edited = session.execute(EditorRequest::Edit(EditRequest {
            expected_revision: Some(session.revision()),
            expected_scope: None,
            idempotency_key: "wait-ready-test".into(),
            label: None,
            operations,
        }));
        assert_eq!(edited["ok"], json!(true), "{edited}");
        let track_id = edited["created_track_ids"][0].as_str().unwrap().to_string();

        // A fresh process reloads the saved project: the derived analysis keys are
        // in-memory only, so the reloaded session reports the curve as pending again.
        let path = dir.path().join("wait.hshp");
        session.save_as(&path, false).unwrap();
        // A new process starts with an empty in-process pitch cache.
        hifishifter_kernel::pitch_clip::clear_pitch_analysis_state();
        let reloaded = HeadlessSession::new(config(dir.path()));
        reloaded.open(&path, false).unwrap();

        let query = || -> EditorRequest {
            EditorRequest::Query(
                serde_json::from_value(
                    json!({"kind": "curve", "track_id": track_id, "param": "pitch"}),
                )
                .unwrap(),
            )
        };
        let pending = reloaded.execute(query());
        assert_eq!(
            pending["data"]["analysis_pending"],
            json!(true),
            "{pending}"
        );
        let waited = reloaded.execute(EditorRequest::Wait(
            serde_json::from_value(json!({
                "targets": ["pitch_analysis"],
                "track_ids": [track_id],
                "timeout_ms": 30000
            }))
            .unwrap(),
        ));
        assert_eq!(waited["ok"], json!(true), "{waited}");
        assert_eq!(waited["ready"], json!(true), "{waited}");
        let cleared = reloaded.execute(query());
        assert_eq!(
            cleared["data"]["analysis_pending"],
            json!(false),
            "{cleared}"
        );
    }

    #[test]
    fn rename_survives_save_save_as_and_snapshot_copy() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        session.new_project(None, Some("before")).unwrap();
        let renamed = session.execute(EditorRequest::Project(hifishifter_mcp::ProjectRequest {
            action: hifishifter_mcp::ProjectAction::Rename {
                name: "Voice 交付定稿".into(),
            },
        }));
        assert_eq!(renamed["ok"], json!(true), "{renamed}");

        let path = dir.path().join("final.hshp");
        session.save_as(&path, false).unwrap();
        let reloaded = HeadlessSession::new(config(dir.path()));
        reloaded.open(&path, false).unwrap();
        assert_eq!(
            reloaded.document.project.lock().unwrap().name,
            "Voice 交付定稿"
        );

        // hfs_save_project snapshot copy must keep the display name, not "copy".
        let copy = dir.path().join("copy.hshp");
        let saved = reloaded.execute(EditorRequest::Save(hifishifter_mcp::SaveRequest {
            expected_revision: reloaded.revision(),
            path: copy.to_string_lossy().to_string(),
        }));
        assert_eq!(saved["ok"], json!(true), "{saved}");
        let copied = HeadlessSession::new(config(dir.path()));
        copied.open(&copy, false).unwrap();
        assert_eq!(
            copied.document.project.lock().unwrap().name,
            "Voice 交付定稿"
        );
    }

    #[test]
    fn edit_revision_matches_context_and_history_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        session
            .new_project(None, Some("revision-contract"))
            .unwrap();
        let wav = dir.path().join("tone.wav");
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 44_100,
                bits_per_sample: 16,
                sample_format: hound::SampleFormat::Int,
            };
            let mut writer = hound::WavWriter::create(&wav, spec).unwrap();
            for i in 0..8_820u32 {
                let value = (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 44_100.0).sin() * 0.2;
                writer
                    .write_sample((value * i16::MAX as f32) as i16)
                    .unwrap();
            }
            writer.finalize().unwrap();
        }
        let setup_operations: Vec<Operation> = serde_json::from_value(json!([
            {"kind": "create_track", "client_id": "t", "name": "T"},
            {"kind": "import_clip", "client_id": "c", "track_id": "t", "path": wav.to_string_lossy(), "start_sec": 0.0},
            {"kind": "patch_track", "track_id": "t", "patch": {"compose_enabled": true, "algorithm": "world_dll"}}
        ]))
        .unwrap();
        let setup = EditorRequest::Edit(EditRequest {
            expected_revision: Some(session.revision()),
            expected_scope: None,
            idempotency_key: "revision-setup".into(),
            label: None,
            operations: setup_operations,
        });
        let setup_result = session.execute(setup);
        assert_eq!(setup_result["ok"], json!(true), "{setup_result}");
        let track_id = setup_result["created_track_ids"][0]
            .as_str()
            .unwrap()
            .to_string();
        let context = session.execute(EditorRequest::Context);
        assert_eq!(context["revision"], setup_result["revision"]);
        let expected = context["revision"].as_str().unwrap().to_string();
        let curve_operations: Vec<Operation> = serde_json::from_value(json!([{
            "kind": "write_curve",
            "track_id": track_id,
            "param": "pitch",
            "start_frame": 0,
            "values": vec![62.0_f32; 40]
        }]))
        .unwrap();
        let curve_edit = EditorRequest::Edit(EditRequest {
            expected_revision: Some(expected),
            expected_scope: None,
            idempotency_key: "revision-curve".into(),
            label: None,
            operations: curve_operations,
        });
        let edited = session.execute(curve_edit);
        assert_eq!(edited["ok"], json!(true), "{edited}");
        let edited_revision = edited["revision"].as_str().unwrap().to_string();
        let after_edit = session.execute(EditorRequest::Context);
        assert_eq!(
            after_edit["revision"], edited["revision"],
            "one authoritative revision per commit"
        );
        assert!(after_edit["history"]["undo_depth"].as_u64().unwrap() >= 1);

        let undo = EditorRequest::History(HistoryRequest {
            expected_revision: edited_revision.clone(),
            action: Some(HistoryAction::Undo),
            position: None,
            allow_human_undo: None,
        });
        let undone = session.execute(undo);
        assert_eq!(undone["ok"], json!(true), "{undone}");
        let undo_revision = undone["revision"].as_str().unwrap().to_string();
        assert_eq!(
            session.execute(EditorRequest::Context)["revision"],
            undone["revision"]
        );
        let redo = EditorRequest::History(HistoryRequest {
            expected_revision: undo_revision,
            action: Some(HistoryAction::Redo),
            position: None,
            allow_human_undo: None,
        });
        let redone = session.execute(redo);
        assert_eq!(redone["ok"], json!(true), "{redone}");
        assert_eq!(redone["revision"], json!(edited_revision));
    }

    #[test]
    fn history_position_jump_uses_the_query_position_and_reports_typed_errors() {
        let dir = tempfile::tempdir().unwrap();
        let session = HeadlessSession::new(config(dir.path()));
        session.new_project(None, Some("history-position")).unwrap();

        let edit = |key: &str, name: &str| -> Value {
            let operations: Vec<Operation> = serde_json::from_value(json!([
                {"kind": "create_track", "client_id": key, "name": name}
            ]))
            .unwrap();
            session.execute(EditorRequest::Edit(EditRequest {
                expected_revision: Some(session.revision()),
                expected_scope: None,
                idempotency_key: key.into(),
                label: None,
                operations,
            }))
        };
        let first = edit("hist-1", "A");
        assert_eq!(first["ok"], json!(true), "{first}");
        let second = edit("hist-2", "B");
        assert_eq!(second["ok"], json!(true), "{second}");
        let revision = second["revision"].as_str().unwrap().to_string();

        let history = session.execute(EditorRequest::Query(
            serde_json::from_value(json!({"kind": "history"})).unwrap(),
        ));
        let position = history["data"]["position"].as_u64().unwrap() as usize;
        assert_eq!(position, 2, "{history}");

        let jump = |target: usize, allow_human_undo: Option<bool>| {
            session.execute(EditorRequest::History(HistoryRequest {
                expected_revision: revision.clone(),
                action: None,
                position: Some(target),
                allow_human_undo,
            }))
        };

        let out_of_range = jump(999, None);
        assert_eq!(
            out_of_range["code"], "HISTORY_POSITION_INVALID",
            "{out_of_range}"
        );
        assert_eq!(out_of_range["details"]["target_position"], 999);
        assert_eq!(out_of_range["details"]["current_position"], 2);

        let already_current = jump(2, None);
        assert_eq!(
            already_current["code"], "HISTORY_POSITION_INVALID",
            "{already_current}"
        );
        assert_eq!(already_current["details"]["reason"], "already_current");

        let jumped = jump(1, None);
        assert_eq!(jumped["ok"], json!(true), "{jumped}");
        let jumped_revision = jumped["revision"].as_str().unwrap().to_string();
        let after = session.execute(EditorRequest::Query(
            serde_json::from_value(json!({"kind": "history"})).unwrap(),
        ));
        assert_eq!(after["data"]["position"], json!(1));

        // Jumping to the initial (human) record keeps the source protection.
        let human = session.execute(EditorRequest::History(HistoryRequest {
            expected_revision: jumped_revision.clone(),
            action: None,
            position: Some(0),
            allow_human_undo: None,
        }));
        assert_eq!(human["code"], "HUMAN_EDIT_WOULD_BE_UNDONE", "{human}");

        let allowed = session.execute(EditorRequest::History(HistoryRequest {
            expected_revision: jumped_revision.clone(),
            action: None,
            position: Some(0),
            allow_human_undo: Some(true),
        }));
        assert_eq!(allowed["ok"], json!(true), "{allowed}");

        // Both selectors or neither is an argument error, not a silent pick.
        let neither = session.execute(EditorRequest::History(HistoryRequest {
            expected_revision: jumped_revision.clone(),
            action: None,
            position: None,
            allow_human_undo: None,
        }));
        assert_eq!(neither["code"], "INVALID_ARGUMENT", "{neither}");
        let both = session.execute(EditorRequest::History(HistoryRequest {
            expected_revision: jumped_revision,
            action: Some(HistoryAction::Undo),
            position: Some(0),
            allow_human_undo: None,
        }));
        assert_eq!(both["code"], "INVALID_ARGUMENT", "{both}");
    }
}
