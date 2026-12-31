//! App-owned MCP lifecycle, discovery lease registration, session state and GUI view bridge.
//! Disabled by default unless `--enable-mcp` is passed; never loads a second project.

mod app_editor;
mod host;

mod editor;

pub(crate) use hifishifter_editor_service::control::{
    app_executable_path, discovery_dir, McpControl, McpPermissions, Running, DEFAULT_SESSION_ID,
};
pub(crate) use hifishifter_editor_service::{draft, path_safety};

const DISCOVERY_HEARTBEAT: Duration = Duration::from_secs(15);
const DISCOVERY_LEASE_TTL_MS: u64 = 45_000;

use hifishifter_mcp::agent_view::GuideSource;
use hifishifter_mcp::{
    discovery::{self, InstanceKind, InstanceRecord},
    server::ServerAuth,
    EditorBackend, EditorRequest,
};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tauri::{Emitter, Manager};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
struct GuidePaths {
    source: GuideSource,
    resource_dir: Option<PathBuf>,
    guide_root: Option<PathBuf>,
    doc_path: Option<PathBuf>,
    api_reference_path: Option<PathBuf>,
}

/// A source checkout may fall back to the repository docs, but only in debug builds or
/// when an operator explicitly opts in. Release packages must be judged by their own
/// resource directory: a compile-time `CARGO_MANIFEST_DIR` path on the build machine is
/// not part of the shipped product and used to mask missing packaging.
fn repo_docs_fallback_allowed_with(debug_build: bool, env_value: Option<&str>) -> bool {
    debug_build || env_value == Some("1")
}

fn repo_docs_fallback_allowed() -> bool {
    let env_value = std::env::var_os("HIFISHIFTER_ALLOW_REPO_DOCS")
        .map(|value| value.to_string_lossy().into_owned());
    repo_docs_fallback_allowed_with(cfg!(debug_assertions), env_value.as_deref())
}

/// Pure path resolver behind `guide_root` and `guide_info`.
///
/// `resource_dir` is Tauri's `app.path().resource_dir()`; `repo_root` is the source
/// checkout root used only when `allow_repo` is true. Keeping the decision pure lets tests
/// cover resource-only, repo-fallback and missing layouts without constructing an AppHandle.
fn resolve_guide_paths(
    resource_dir: Option<&Path>,
    repo_root: Option<&Path>,
    allow_repo: bool,
) -> GuidePaths {
    let resource_doc = resource_dir.map(|root| root.join("docs").join("mcp.md"));
    let resource_api = resource_dir.map(|root| root.join("docs").join("mcp-api-reference.md"));
    let resource_guide = resource_dir.map(|root| root.join("skills").join("hfs-use"));
    let repo_doc = repo_root.map(|root| root.join("docs").join("mcp.md"));
    let repo_api = repo_root.map(|root| root.join("docs").join("mcp-api-reference.md"));
    let repo_guide = repo_root.map(|root| root.join("skills").join("hfs-use"));

    let pick_file = |resource: Option<&PathBuf>, repo: Option<&PathBuf>| -> Option<PathBuf> {
        if let Some(path) = resource.filter(|path| path.is_file()) {
            return Some(path.clone());
        }
        if allow_repo {
            if let Some(path) = repo.filter(|path| path.is_file()) {
                return Some(path.clone());
            }
        }
        None
    };
    let pick_dir = |resource: Option<&PathBuf>, repo: Option<&PathBuf>| -> Option<PathBuf> {
        if let Some(path) = resource.filter(|path| path.is_dir()) {
            return Some(path.clone());
        }
        if allow_repo {
            if let Some(path) = repo.filter(|path| path.is_dir()) {
                return Some(path.clone());
            }
        }
        None
    };

    let resource_complete = resource_doc.as_ref().is_some_and(|path| path.is_file())
        && resource_api.as_ref().is_some_and(|path| path.is_file())
        && resource_guide.as_ref().is_some_and(|path| path.is_dir());
    let repo_complete = allow_repo
        && repo_doc.as_ref().is_some_and(|path| path.is_file())
        && repo_api.as_ref().is_some_and(|path| path.is_file())
        && repo_guide.as_ref().is_some_and(|path| path.is_dir());
    let source = if resource_complete {
        GuideSource::Resource
    } else if repo_complete {
        GuideSource::Repo
    } else {
        GuideSource::Missing
    };

    GuidePaths {
        source,
        resource_dir: resource_dir.map(Path::to_path_buf),
        guide_root: pick_dir(resource_guide.as_ref(), repo_guide.as_ref()),
        doc_path: pick_file(resource_doc.as_ref(), repo_doc.as_ref()),
        api_reference_path: pick_file(resource_api.as_ref(), repo_api.as_ref()),
    }
}

fn app_guide_paths(app: &tauri::AppHandle) -> GuidePaths {
    let resource_dir = app.path().resource_dir().ok();
    // Dev builds fall back to the source tree; shipped builds use Tauri's
    // resource_dir and never bake the build-machine path into the binary.
    let repo_root = cfg!(debug_assertions).then(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
    });
    resolve_guide_paths(
        resource_dir.as_deref(),
        repo_root.as_deref(),
        repo_docs_fallback_allowed(),
    )
}

/// Locate the bundled skill scripts/documentation root. Packaged builds use Tauri's
/// resource directory; only debug builds (or an explicit opt-in) may see the source tree.
pub(super) fn guide_root(app: &tauri::AppHandle) -> Option<String> {
    app_guide_paths(app)
        .guide_root
        .as_ref()
        .map(|path| path_safety::path_string(path))
}

pub(super) fn sync_discovery_record(
    state: &crate::state::AppState,
    control: &McpControl,
) -> Result<(), String> {
    let Some(dir) = discovery_dir() else {
        return Err("app local data directory unavailable".into());
    };
    let (endpoint, port, auth_token) = {
        let guard = control.running.lock().unwrap_or_else(|e| e.into_inner());
        let Some(r) = guard.as_ref() else {
            return Ok(());
        };
        (
            r.endpoint.clone(),
            r.port,
            if r.auth_required {
                Some(r.auth_token.clone())
            } else {
                None
            },
        )
    };
    let (project_name, project_path) = {
        let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        (p.name.clone(), p.path.clone())
    };
    let project_path = project_path.map(|path| {
        std::fs::canonicalize(&path)
            .unwrap_or_else(|_| PathBuf::from(path))
            .to_string_lossy()
            .to_string()
    });
    let record = InstanceRecord {
        instance_id: control.instance_id.clone(),
        pid: std::process::id(),
        endpoint,
        port,
        project_name,
        project_path,
        updated_at_unix_ms: discovery::now_unix_ms(),
        auth_token,
        handshake: "hifishifter-mcp-v1".to_owned(),
        lease_ttl_ms: DISCOVERY_LEASE_TTL_MS,
        kind: InstanceKind::App,
        documents: Vec::new(),
        host: None,
        app_executable: app_executable_path().map(|path| path.to_string_lossy().to_string()),
    };
    discovery::write_instance_record(&dir, &record).map(|_| ())
}

fn emit_status(app: &tauri::AppHandle, control: &McpControl) {
    let _ = app.emit("mcp_status_changed", control.status());
}

fn settings_from_control(control: &McpControl) -> crate::config::McpSettings {
    let permissions = control.permissions_snapshot();
    crate::config::McpSettings {
        token_enabled: control.token_enabled(),
        // Owned by the plug-in process. write_mcp_settings updates App fields
        // field-by-field and never writes this value.
        plugin_token_enabled: false,
        start_on_launch: control.start_on_launch(),
        preferred_port: control.preferred_port(),
        permissions: crate::config::McpPermissionSettings {
            edit_project: permissions.edit_project,
            control_ui: permissions.control_ui,
            allow_overwrite: permissions.allow_overwrite,
            file_roots: permissions
                .file_roots
                .iter()
                .map(|root| path_safety::path_string(root))
                .collect(),
        },
    }
}

fn write_mcp_settings(dir: &std::path::Path, mcp: &crate::config::McpSettings) {
    // `plugin_token_enabled` belongs to the plug-in Hub; the App must not
    // clobber it with its in-memory App preferences.
    hifishifter_kernel::config::update_ui_settings_with(dir, |mut ui| {
        ui.mcp.token_enabled = mcp.token_enabled;
        ui.mcp.start_on_launch = mcp.start_on_launch;
        ui.mcp.preferred_port = mcp.preferred_port;
        ui.mcp.permissions = mcp.permissions.clone();
        ui
    });
}

fn persist_control_settings(app: &tauri::AppHandle, control: &McpControl) {
    let state = app.state::<crate::state::AppState>();
    let Some(dir) = state.config_dir.get() else {
        log::warn!(
            "MCP preferences changed but the config directory is unavailable; they will not persist"
        );
        return;
    };
    write_mcp_settings(dir, &settings_from_control(control));
}

/// Load MCP preferences from app_config.json at startup.
///
/// Missing/deleted authorized roots are dropped from the live snapshot instead
/// of failing the whole startup; they stay in the config for the user to see
/// and remove when the drive is reconnected.
pub(crate) fn initialize_from_preferences(app: &tauri::AppHandle) {
    let state = app.state::<crate::state::AppState>();
    let Some(dir) = state.config_dir.get() else {
        return;
    };
    let settings = hifishifter_kernel::config::load_ui_settings(dir).mcp;
    let control = app.state::<McpControl>();
    control.set_token_enabled(settings.token_enabled);
    control.set_start_on_launch(settings.start_on_launch);
    control.set_preferred_port(settings.preferred_port);
    let mut roots = Vec::new();
    for raw in &settings.permissions.file_roots {
        match path_safety::canonical_candidate(raw) {
            Ok(root) if root.io().is_dir() => {
                let root = root.into_io();
                if !roots.contains(&root) {
                    roots.push(root);
                }
            }
            Ok(_) => log::warn!("MCP allowed folder does not exist, ignoring at startup: {raw}"),
            Err(failure) => log::warn!(
                "MCP allowed folder is no longer valid, ignoring at startup: {raw} ({})",
                failure.value()
            ),
        }
    }
    control.set_permissions(McpPermissions {
        edit_project: settings.permissions.edit_project,
        control_ui: settings.permissions.control_ui,
        allow_overwrite: settings.permissions.allow_overwrite,
        file_roots: roots,
        ..Default::default()
    });
}

pub(crate) fn set_enabled(app: &tauri::AppHandle, enabled: bool) -> Value {
    // Prefer the user's configured port (default 39393) so a client's saved URL
    // survives a normal restart. `set_enabled_with_port` falls back to an
    // ephemeral loopback port when the preferred port is occupied.
    let port = app.state::<McpControl>().preferred_port();
    set_enabled_with_port(app, enabled, port)
}

pub(crate) fn set_enabled_with_port(
    app: &tauri::AppHandle,
    enabled: bool,
    requested_port: Option<u16>,
) -> Value {
    let control = app.state::<McpControl>();
    if !enabled {
        control.stop();
        emit_status(app, &control);
        return control.status();
    }
    let mut guard = control.running.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        drop(guard);
        return control.status();
    }
    let (listener, address) = match hifishifter_mcp::server::bind_local(requested_port.unwrap_or(0))
    {
        Ok(value) => value,
        Err(first_error) if requested_port.unwrap_or(0) != 0 => {
            match hifishifter_mcp::server::bind_local(0) {
                Ok(value) => value,
                Err(_) => {
                    return json!({
                        "ok": false,
                        "code": "MCP_BIND_FAILED",
                        "message": format!(
                            "Cannot bind 127.0.0.1:{}: {first_error}; automatic port selection also failed",
                            requested_port.unwrap_or(0)
                        )
                    });
                }
            }
        }
        Err(error) => {
            return json!({
                "ok": false,
                "code": "MCP_BIND_FAILED",
                "message": format!("Cannot bind 127.0.0.1:{}: {error}", requested_port.unwrap_or(0))
            });
        }
    };
    let actual_port = address.port();
    let endpoint = format!("http://{address}/mcp");
    let auth_required = control.token_enabled();
    let auth = if auth_required {
        match ServerAuth::generate() {
            Ok(auth) => auth,
            Err(error) => {
                return json!({
                    "ok": false,
                    "code": "MCP_TOKEN_FAILED",
                    "message": format!("Cannot generate an MCP access token: {error}")
                });
            }
        }
    } else {
        ServerAuth::disabled()
    };
    let auth_token = auth.token().to_owned();
    let cancel = CancellationToken::new();
    let generation = control.next_generation.fetch_add(1, Ordering::Relaxed) + 1;
    *guard = Some(Running {
        endpoint,
        port: actual_port,
        cancel: cancel.clone(),
        auth_token: auth_token.clone(),
        auth_required,
        generation,
    });
    drop(guard);
    if let Err(error) = sync_discovery_record(&app.state::<crate::state::AppState>(), &control) {
        log::warn!("MCP discovery lease write failed: {error}");
    }
    let handle = app.clone();
    let server_cancel = cancel.clone();
    tauri::async_runtime::spawn(async move {
        let backend = Arc::new(AppBackend(handle.clone()));
        if let Err(error) =
            hifishifter_mcp::server::serve(listener, backend, auth, server_cancel).await
        {
            log::error!("MCP server stopped: {error}");
            let control = handle.state::<McpControl>();
            if control.stop_if_generation(generation) {
                emit_status(&handle, &control);
                let _ = handle.emit(
                    "mcp_status_changed",
                    json!({ "enabled": false, "code": "MCP_SERVER_FAILED", "message": error }),
                );
            }
        }
    });
    let heartbeat_handle = app.clone();
    let heartbeat_cancel = cancel.child_token();
    tauri::async_runtime::spawn(async move {
        let mut ticker = tokio::time::interval(DISCOVERY_HEARTBEAT);
        loop {
            tokio::select! {
                _ = heartbeat_cancel.cancelled() => break,
                _ = ticker.tick() => {
                    let control = heartbeat_handle.state::<McpControl>();
                    if let Err(error) = sync_discovery_record(&heartbeat_handle.state::<crate::state::AppState>(), &control) {
                        log::warn!("MCP discovery heartbeat failed: {error}");
                    }
                }
            }
        }
    });
    emit_status(app, &control);
    control.status()
}

/// Parse `--enable-mcp` and `--mcp-port=<u16|auto>` startup CLI flags.
pub(crate) fn maybe_start_from_args<I, S>(app: &tauri::AppHandle, args: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let control = app.state::<McpControl>();
    let mut enable = false;
    let mut port: Option<u16> = control.preferred_port();
    for raw in args {
        let s = raw.as_ref().trim();
        if s == "--enable-mcp" {
            enable = true;
        } else if let Some(val) = s.strip_prefix("--mcp-port=") {
            enable = true;
            if val.eq_ignore_ascii_case("auto") || val == "0" {
                port = None;
            } else if let Ok(parsed) = val.parse::<u16>() {
                port = Some(parsed);
            }
        }
    }
    let start_on_launch = control.start_on_launch();
    if enable || start_on_launch {
        let status = set_enabled_with_port(app, true, port);
        if status.get("ok").and_then(Value::as_bool) == Some(true) {
            log::info!(
                "MCP enabled at startup ({}) at {}",
                if enable { "CLI" } else { "preference" },
                status["endpoint"].as_str().unwrap_or_default()
            );
        } else {
            log::warn!("MCP startup failed: {status}");
        }
    }
}

struct AppBackend(tauri::AppHandle);
impl EditorBackend for AppBackend {
    fn execute(
        &self,
        request: EditorRequest,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Value> + Send>> {
        self.execute_for_session(DEFAULT_SESSION_ID, CancellationToken::new(), request)
    }

    fn execute_for_session(
        &self,
        session_id: &str,
        cancel: CancellationToken,
        request: EditorRequest,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Value> + Send>> {
        let app = self.0.clone();
        let session_id = session_id.to_owned();
        Box::pin(async move {
            let tool = request.tool_name().to_owned();
            let phase = request.activity_phase().to_owned();
            let label = request.label().map(str::to_owned);
            let control = app.state::<McpControl>();
            let cancel_flag = Arc::new(AtomicBool::new(cancel.is_cancelled()));
            let flag_for_watch = cancel_flag.clone();
            let watch_cancel = cancel.clone();
            let watcher = tauri::async_runtime::spawn(async move {
                watch_cancel.cancelled().await;
                flag_for_watch.store(true, Ordering::SeqCst);
            });
            let call_id = match control.try_begin_call(
                &session_id,
                &tool,
                &phase,
                label.clone(),
                cancel_flag.clone(),
            ) {
                Ok(call_id) => call_id,
                Err(error) => {
                    watcher.abort();
                    return error;
                }
            };
            let _ = app.emit("mcp_activity_changed", control.activity_snapshot());

            let is_wait = matches!(request, EditorRequest::Wait(_));
            let app_for_task = app.clone();
            let session_for_task = session_id.clone();
            let flag_for_task = cancel_flag.clone();
            let joined = if is_wait {
                // hfs_wait_ready awaits a Tokio timer; never park a blocking worker.
                tauri::async_runtime::spawn(async move {
                    app_editor::execute_session_async(
                        &app_for_task,
                        &session_for_task,
                        flag_for_task,
                        request,
                    )
                    .await
                })
                .await
            } else {
                tauri::async_runtime::spawn_blocking(move || {
                    app_editor::execute_session(
                        &app_for_task,
                        &session_for_task,
                        flag_for_task,
                        request,
                    )
                })
                .await
            };
            watcher.abort();

            let outcome = match joined {
                Ok(value) => value,
                Err(error) => json!({
                    "ok": false,
                    "code": hifishifter_mcp::McpErrorCode::EditorTaskFailed.as_str(),
                    "message": error.to_string()
                }),
            };
            let ok = outcome.get("ok").and_then(Value::as_bool) != Some(false);
            let code = outcome
                .get("code")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let revision = outcome
                .get("revision")
                .or_else(|| outcome.get("snapshot_revision"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            let duration_ms = outcome.get("duration_ms").and_then(Value::as_u64);
            let output_paths = hifishifter_mcp::activity::result_output_paths(&outcome);
            let record = control.finish_call(
                call_id,
                ok,
                code.clone(),
                duration_ms,
                revision,
                output_paths,
            );
            let _ = app.emit("mcp_activity_changed", control.activity_snapshot());
            if !ok {
                log::warn!(
                    "MCP tool {} failed: {}",
                    tool,
                    code.as_deref().unwrap_or("UNKNOWN")
                );
            }
            if tool == "hfs_edit"
                && ok
                && outcome.get("committed").and_then(Value::as_bool) == Some(true)
            {
                let _ = app.emit(
                    "mcp_agent_edit_applied",
                    json!({
                        "label": label,
                        "revision": record.as_ref().and_then(|r| r.get("revision")).cloned().unwrap_or(Value::Null),
                        "session_id": session_id,
                    }),
                );
            }
            outcome
        })
    }

    fn session_opened(&self, session_id: &str) {
        self.0.state::<McpControl>().session_opened(session_id);
        let _ = self.0.emit(
            "mcp_activity_changed",
            self.0.state::<McpControl>().activity_snapshot(),
        );
    }

    fn session_closed(&self, session_id: &str) {
        self.0.state::<McpControl>().session_closed(session_id);
        let _ = self.0.emit(
            "mcp_activity_changed",
            self.0.state::<McpControl>().activity_snapshot(),
        );
    }
}

/// Apply a permission patch. Omitted fields keep their current value so two
/// rapid switches in the dialog can never overwrite each other with a stale
/// full snapshot.
pub(crate) fn update_permissions(
    app: &tauri::AppHandle,
    edit_project: Option<bool>,
    control_ui: Option<bool>,
    allow_overwrite: Option<bool>,
    file_roots: Option<Vec<String>>,
) -> Value {
    let control = app.state::<McpControl>();
    let current = control.permissions_snapshot();
    let mut next = McpPermissions {
        edit_project: edit_project.unwrap_or(current.edit_project),
        control_ui: control_ui.unwrap_or(current.control_ui),
        allow_overwrite: allow_overwrite.unwrap_or(current.allow_overwrite),
        file_roots: current.file_roots,
        read_only_roots: current.read_only_roots,
    };
    if let Some(raw_roots) = file_roots {
        let mut roots = Vec::new();
        for raw in raw_roots {
            // This command is only callable from the App settings dialog: picking a
            // folder is the user's authorization act, so it must not require the
            // folder to already be inside an authorized root.
            match path_safety::authorize_user_directory(&raw) {
                Ok(root) => {
                    let root = root.into_io();
                    if !roots.contains(&root) {
                        roots.push(root);
                    }
                }
                Err(failure) => return failure.value(),
            }
        }
        next.file_roots = roots;
    }
    control.set_permissions(next);
    persist_control_settings(app, &control);
    emit_status(app, &control);
    control.status()
}

/// Persist the two non-permission MCP preferences. When the token requirement
/// changes while the server is running, restart it on the same port so the
/// change takes effect immediately. The UI tells the user to re-copy config.
/// Apply a preference patch. Omitted fields keep their current value.
/// `preferred_port = Some(0)` clears the preference (automatic port).
pub(crate) fn update_preferences(
    app: &tauri::AppHandle,
    token_enabled: Option<bool>,
    start_on_launch: Option<bool>,
    preferred_port: Option<u16>,
) -> Value {
    let control = app.state::<McpControl>();
    let previous_token_enabled = control.token_enabled();
    let previous_port = control.preferred_port();
    let next_token_enabled = token_enabled.unwrap_or(previous_token_enabled);
    let next_start_on_launch = start_on_launch.unwrap_or_else(|| control.start_on_launch());
    let next_port = match preferred_port {
        Some(0) => None,
        Some(port) => Some(port),
        None => previous_port,
    };
    control.set_token_enabled(next_token_enabled);
    control.set_start_on_launch(next_start_on_launch);
    control.set_preferred_port(next_port);
    persist_control_settings(app, &control);
    if previous_token_enabled != next_token_enabled || previous_port != next_port {
        let running_port = {
            let guard = control.running.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|running| running.port)
        };
        if running_port.is_some() {
            control.stop();
            let next = set_enabled_with_port(app, true, next_port);
            if next.get("ok").and_then(Value::as_bool) != Some(true) {
                log::warn!("MCP restart after preference change failed: {next}");
            }
            return next;
        }
    }
    emit_status(app, &control);
    control.status()
}

/// Real MCP initialize handshake for the dialog's "Test connection" button.
/// This validates HTTP routing, Host policy, optional bearer auth and the MCP
/// protocol response instead of merely opening a TCP socket.
pub(crate) fn test_connection(app: &tauri::AppHandle) -> Value {
    let control = app.state::<McpControl>();
    let (port, token) = {
        let guard = control.running.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(running) => (
                running.port,
                running.auth_required.then(|| running.auth_token.clone()),
            ),
            None => {
                return json!({
                    "ok": false,
                    "code": "MCP_DISABLED",
                    "message": "MCP is not enabled"
                })
            }
        }
    };
    hifishifter_mcp::server::probe_local_initialize(
        port,
        token.as_deref(),
        Duration::from_millis(1500),
    )
}

/// Paths for the embedded guide and docs so the dialog can open them locally.
pub(crate) fn guide_info(app: &tauri::AppHandle) -> Value {
    let paths = app_guide_paths(app);
    let mut info = hifishifter_mcp::agent_view::GuideInfo::new("app", paths.source);
    info.resource_dir = paths
        .resource_dir
        .as_ref()
        .map(|p| path_safety::path_string(p));
    info.guide_root = paths
        .guide_root
        .as_ref()
        .map(|p| path_safety::path_string(p));
    info.doc_path = paths.doc_path.as_ref().map(|p| path_safety::path_string(p));
    info.api_reference_path = paths
        .api_reference_path
        .as_ref()
        .map(|p| path_safety::path_string(p));
    info.topics = hifishifter_mcp::guide::guide_topics()
        .into_iter()
        .map(str::to_owned)
        .collect();
    info.to_value()
}

pub(crate) fn refresh_view(app: &tauri::AppHandle) -> Value {
    app_editor::view_snapshot(app)
}

pub(crate) fn acknowledge_view(app: &tauri::AppHandle, revision: String) -> Value {
    if revision.len() > 256 {
        return json!({ "ok": false });
    }
    *app.state::<McpControl>()
        .view_revision
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(revision);
    json!({ "ok": true })
}

pub(crate) fn revision_for_history(
    state: &crate::state::AppState,
    tl: &crate::state::TimelineState,
    instance: &str,
) -> String {
    let runtime = hifishifter_kernel::time_stretch::current_runtime_stretch_settings();
    // [Why silence_detect is here] This settings object must match editor-service's `settings()`
    // byte for byte: `stamp_from_parts` hashes it into the revision. When that function gained
    // `silence_detect`, this copy did not, so every history jump compared two different
    // revisions and reported REVISION_CONFLICT for a revision the edit had just returned.
    let silence_detect = serde_json::to_value(&state.ui_settings_snapshot().silence_detect_options)
        .unwrap_or(serde_json::Value::Null);
    let settings = json!({
        "scope": "project/app",
        "effective_stretch_algorithm": runtime.effective_algorithm(),
        "effective_hifigan_mel_stretch": runtime.effective_hifigan_mel_stretch(),
        "silence_detect": silence_detect,
        "project": state.project_meta_payload()
    });
    editor::stamp_from_parts(
        instance,
        state
            .timeline_version
            .load(std::sync::atomic::Ordering::Acquire),
        state
            .param_curve_revision
            .load(std::sync::atomic::Ordering::Acquire),
        hifishifter_kernel::state::timeline_edit_fingerprint(tl),
        &settings,
    )
}

pub(crate) fn request_view(app: &tauri::AppHandle, request: hifishifter_mcp::ViewRequest) -> Value {
    let control = app.state::<McpControl>();
    let id = uuid::Uuid::new_v4().to_string();
    let (send, receive) = std::sync::mpsc::channel();
    {
        let mut pending = control
            .view_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if pending.len() >= 8 {
            return json!({ "ok": false, "code": "VIEW_BUSY" });
        }
        pending.insert(id.clone(), send);
    }
    if app
        .emit(
            "mcp_view_request",
            json!({ "request_id": id, "request": request }),
        )
        .is_err()
    {
        control
            .view_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id);
        return json!({ "ok": false, "code": "VIEW_UNAVAILABLE" });
    }
    let result = receive
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap_or_else(|_| {
            json!({
                "ok": false,
                "code": "VIEW_UNAVAILABLE",
                "message": "The App editor did not acknowledge this request"
            })
        });
    control
        .view_requests
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&id);
    result
}

pub(crate) fn reply_view(app: &tauri::AppHandle, request_id: String, result: Value) -> Value {
    let pending = app
        .state::<McpControl>()
        .view_requests
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&request_id);
    json!({ "ok": pending.is_some_and(|send| send.send(result).is_ok()) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_status_reports_token_off_and_manual_start() {
        let status = McpControl::default().status();
        assert_eq!(status["token_enabled"], false);
        assert_eq!(status["auth_required"], false);
        assert_eq!(status["start_on_launch"], false);
        assert_eq!(status["capabilities"]["token_preference"], true);
        assert_eq!(status["capabilities"]["startup_preferences"], true);
        assert_eq!(status["capabilities"]["port_preference"], true);
        assert_eq!(status["capabilities"]["multiple_targets"], false);
    }

    #[test]
    fn mcp_preferences_round_trip_through_app_config() {
        let dir = tempfile::tempdir().unwrap();
        let settings = crate::config::McpSettings {
            token_enabled: true,
            plugin_token_enabled: false,
            start_on_launch: true,
            preferred_port: Some(40123),
            permissions: crate::config::McpPermissionSettings {
                edit_project: true,
                control_ui: false,
                allow_overwrite: true,
                file_roots: vec!["C:\\audio".to_string()],
            },
        };
        write_mcp_settings(dir.path(), &settings);
        let loaded = hifishifter_kernel::config::load_ui_settings(dir.path()).mcp;
        assert_eq!(loaded, settings);
    }

    #[test]
    fn app_preferences_never_overwrite_the_plugin_token_preference() {
        let dir = tempfile::tempdir().unwrap();
        hifishifter_kernel::config::update_ui_settings_with(dir.path(), |mut ui| {
            ui.mcp.plugin_token_enabled = true;
            ui
        });
        let settings = crate::config::McpSettings {
            token_enabled: false,
            plugin_token_enabled: false,
            start_on_launch: true,
            preferred_port: Some(40124),
            permissions: crate::config::McpPermissionSettings::default(),
        };
        write_mcp_settings(dir.path(), &settings);
        let loaded = hifishifter_kernel::config::load_ui_settings(dir.path()).mcp;
        assert!(loaded.plugin_token_enabled);
        assert_eq!(loaded.token_enabled, false);
        assert!(loaded.start_on_launch);
    }

    #[test]
    fn user_selected_folder_can_be_added_outside_existing_roots() {
        let dir = tempfile::tempdir().unwrap();
        let child = dir.path().join("new-authorized-root");
        let resolved = path_safety::authorize_user_directory(child.to_str().unwrap()).unwrap();
        assert!(resolved.io().is_dir());
        assert_eq!(
            resolved.io(),
            std::fs::canonicalize(&child).unwrap().as_path()
        );
    }

    #[test]
    fn finish_call_persists_a_rotating_call_audit_line() {
        let control = McpControl::default();
        let call_id = control
            .try_begin_call(
                "audit-test-session",
                "hfs_test_audit",
                "connected",
                Some("audit label".into()),
                Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
        let record = control
            .finish_call(
                call_id,
                false,
                Some("MCP_READ_ONLY".into()),
                Some(7),
                None,
                Vec::new(),
            )
            .unwrap();
        assert_eq!(record["tool"], "hfs_test_audit");
        assert_eq!(record["code"], "MCP_READ_ONLY");
        assert_eq!(record["ok"], false);
        assert_eq!(record["duration_ms"], 7);
        assert!(control
            .recent_operations()
            .iter()
            .any(|entry| entry["tool"] == "hfs_test_audit"));

        let path = hifishifter_kernel::app_paths::local_data_dir()
            .unwrap()
            .join("mcp")
            .join("calls.jsonl");
        let contents = std::fs::read_to_string(&path).unwrap();
        let found = contents
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .any(|entry| {
                entry["tool"] == "hfs_test_audit"
                    && entry["session_id"] == "audit-test-session"
                    && entry["code"] == "MCP_READ_ONLY"
                    && entry["duration_ms"] == 7
            });
        assert!(found, "durable call audit must record failures and denials");
    }

    fn write_doc(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, b"doc").unwrap();
    }

    fn make_guide_tree(root: &Path) {
        write_doc(&root.join("docs").join("mcp.md"));
        write_doc(&root.join("docs").join("mcp-api-reference.md"));
        write_doc(&root.join("skills").join("hfs-use").join("SKILL.md"));
    }

    #[test]
    fn guide_paths_prefer_the_resource_bundle_over_a_checkout() {
        let dir = tempfile::tempdir().unwrap();
        let resource = dir.path().join("resources");
        let repo = dir.path().join("repo");
        make_guide_tree(&resource);
        make_guide_tree(&repo);
        let paths = resolve_guide_paths(Some(&resource), Some(&repo), true);
        let expected_doc = resource.join("docs").join("mcp.md");
        let expected_guide = resource.join("skills").join("hfs-use");
        assert_eq!(paths.source, GuideSource::Resource);
        assert_eq!(paths.doc_path.as_deref(), Some(expected_doc.as_path()));
        assert_eq!(paths.guide_root.as_deref(), Some(expected_guide.as_path()));
        assert_eq!(paths.resource_dir.as_deref(), Some(resource.as_path()));
    }

    #[test]
    fn guide_paths_do_not_fall_back_to_the_repo_without_opt_in() {
        let dir = tempfile::tempdir().unwrap();
        let resource = dir.path().join("empty-resources");
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&resource).unwrap();
        make_guide_tree(&repo);
        let blocked = resolve_guide_paths(Some(&resource), Some(&repo), false);
        assert_eq!(blocked.source, GuideSource::Missing);
        assert!(blocked.doc_path.is_none());
        assert!(blocked.guide_root.is_none());
        assert_eq!(blocked.resource_dir.as_deref(), Some(resource.as_path()));

        let allowed = resolve_guide_paths(Some(&resource), Some(&repo), true);
        let expected_doc = repo.join("docs").join("mcp.md");
        assert_eq!(allowed.source, GuideSource::Repo);
        assert_eq!(allowed.doc_path.as_deref(), Some(expected_doc.as_path()));
    }

    #[test]
    fn guide_paths_report_missing_when_no_bundle_exists() {
        let paths = resolve_guide_paths(None, None, false);
        assert_eq!(paths.source, GuideSource::Missing);
        assert!(paths.resource_dir.is_none());
        assert!(paths.doc_path.is_none());
        assert!(paths.api_reference_path.is_none());
        assert!(paths.guide_root.is_none());
    }

    #[test]
    fn repo_docs_fallback_requires_debug_or_explicit_opt_in() {
        assert!(repo_docs_fallback_allowed_with(true, None));
        assert!(!repo_docs_fallback_allowed_with(false, None));
        assert!(repo_docs_fallback_allowed_with(false, Some("1")));
        assert!(!repo_docs_fallback_allowed_with(false, Some("0")));
    }
}
