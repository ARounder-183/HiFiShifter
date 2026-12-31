//! Process-wide lifecycle for the plug-in MCP Hub.
//!
//! One HTTP server serves the whole DAW host process. Enabling is explicit,
//! optionally generates a fresh 256-bit bearer token, binds 127.0.0.1:0 and
//! starts a dedicated background runtime; disabling cancels it and clears all
//! session bindings and document permissions. Only the token preference is
//! persisted (in the shared ui.mcp settings); permissions are session-scoped.

use std::collections::HashSet;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hifishifter_mcp::discovery::{self, InstanceDocument, InstanceKind, InstanceRecord};
use hifishifter_mcp::server::{self, ServerAuth};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::backend::PluginBackend;
use super::targets;
use super::{PermissionsPatch, Shared};

/// How often a running Hub refreshes its discovery lease.
const DISCOVERY_HEARTBEAT: Duration = Duration::from_secs(15);
/// A lease older than this is ignored by hifishifter_mcp::discovery.
const DISCOVERY_LEASE_TTL_MS: u64 = 45_000;

struct RunningHub {
    port: u16,
    /// `None` when the user turned the optional access token off.
    token: Option<String>,
    cancel: CancellationToken,
    thread: Option<std::thread::JoinHandle<()>>,
    /// File-name stem of this Hub's discovery lease; unique per enable().
    instance_id: String,
}

static SHARED: OnceLock<Arc<Shared>> = OnceLock::new();
static HUB: OnceLock<Mutex<Option<RunningHub>>> = OnceLock::new();

fn shared() -> &'static Arc<Shared> {
    SHARED.get_or_init(|| Arc::new(Shared::default()))
}

fn hub() -> &'static Mutex<Option<RunningHub>> {
    HUB.get_or_init(|| Mutex::new(None))
}

fn lock_hub() -> std::sync::MutexGuard<'static, Option<RunningHub>> {
    hub().lock().unwrap_or_else(|error| error.into_inner())
}

/// The same per-user registry directory the App writes its leases to.
fn discovery_dir() -> Option<PathBuf> {
    hifishifter_kernel::app_paths::local_data_dir().map(|root| root.join("mcp").join("instances"))
}

fn next_instance_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!(
        "plugin-{}-{nanos:x}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

fn document_records(live: &[targets::Target]) -> Vec<InstanceDocument> {
    live.iter()
        .map(|target| {
            let bootstrap = crate::editor::bootstrap_capabilities(Some(&target.owner), "mcp");
            InstanceDocument {
                target_id: target.target_id.clone(),
                name: target.display_name(),
                kind: target.kind().as_str().to_owned(),
                host_kind: bootstrap
                    .get("hostKind")
                    .and_then(Value::as_str)
                    .unwrap_or("ara_only")
                    .to_owned(),
                revision: Some(target.session.mcp_revision()),
                view_attached: target.owner.view_attached(),
            }
        })
        .collect()
}

/// Human-readable DAW host description.
///
/// Many hosts (for example VEGAS) never report an application name through the
/// plug-in API; fall back to the host process executable name so the lease and
/// dialog still say *which* process owns the Hub.
fn host_label(live: &[targets::Target]) -> String {
    if let Some(target) = live.first() {
        match (
            target.owner.host_app_name(),
            target.owner.host_app_version(),
        ) {
            (Some(name), Some(version)) if !version.is_empty() => {
                return format!("{name} {version}");
            }
            (Some(name), _) => return name,
            _ => {}
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|path| {
            path.file_stem()
                .map(|stem| stem.to_string_lossy().to_string())
        })
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "Host".to_owned())
}

fn build_instance_record(instance_id: &str, port: u16, token: Option<&str>) -> InstanceRecord {
    let live = targets::list();
    InstanceRecord {
        instance_id: instance_id.to_owned(),
        pid: std::process::id(),
        endpoint: format!("http://127.0.0.1:{port}/mcp"),
        port,
        project_name: "HiFiShifter plug-in host".to_owned(),
        project_path: None,
        updated_at_unix_ms: discovery::now_unix_ms(),
        auth_token: token.map(str::to_owned),
        handshake: "hifishifter-mcp-v1".to_owned(),
        lease_ttl_ms: DISCOVERY_LEASE_TTL_MS,
        kind: InstanceKind::PluginHost,
        documents: document_records(&live),
        host: Some(host_label(&live)),
        app_executable: None,
    }
}

/// Rewrite this Hub's lease if (and only if) it is still the current Hub.
///
/// The check and the write share the HUB lock with disable(), so a heartbeat
/// that raced with disabling can never re-create a removed lease.
fn refresh_discovery(instance_id: &str) {
    let Some(dir) = discovery_dir() else {
        return;
    };
    let guard = lock_hub();
    let Some(running) = guard
        .as_ref()
        .filter(|running| running.instance_id == instance_id)
    else {
        return;
    };
    let record = build_instance_record(instance_id, running.port, running.token.as_deref());
    if let Err(error) = discovery::write_instance_record(&dir, &record) {
        crate::log_line(&format!(
            "[mcp] plug-in discovery lease could not be written: {error}"
        ));
    }
}

/// Immediately rewrite the discovery lease after a target appears or closes.
///
/// The refresh runs on a short-lived helper thread: session creation / close
/// happens on host threads that may hold unrelated locks, and the lease write
/// itself takes the Hub lock. 15 s heartbeat remains the fallback.
pub(crate) fn notify_targets_changed() {
    let instance_id = {
        let guard = lock_hub();
        guard.as_ref().map(|running| running.instance_id.clone())
    };
    let _ = std::thread::Builder::new()
        .name("hfs-mcp-lease-now".into())
        .spawn(move || {
            if let Some(instance_id) = instance_id {
                refresh_discovery(&instance_id);
            }
            // The target list is part of the dialog state: every open editor
            // view must learn that a target appeared or closed, even when the
            // Hub is currently disabled. Skip the expensive status snapshot
            // when no view is attached (unit tests and headless hosts).
            if targets::list()
                .iter()
                .any(|target| target.owner.view_attached())
            {
                broadcast_status();
            }
        });
}

fn spawn_discovery_heartbeat(instance_id: String, cancel: CancellationToken) {
    let _ = std::thread::Builder::new()
        .name("hfs-mcp-hub-lease".into())
        .spawn(move || {
            const STEP: Duration = Duration::from_millis(250);
            let mut elapsed = Duration::ZERO;
            while !cancel.is_cancelled() {
                std::thread::sleep(STEP);
                if cancel.is_cancelled() {
                    break;
                }
                elapsed += STEP;
                if elapsed >= DISCOVERY_HEARTBEAT {
                    elapsed = Duration::ZERO;
                    refresh_discovery(&instance_id);
                }
            }
        });
}

/// Send an event to every view attached to every live target session.
pub(crate) fn broadcast_event(event: &str, payload: &Value) {
    for target in targets::list() {
        target.session.emit_mcp_hub_event(event, payload.clone());
    }
}

/// Re-publish the dialog status to every live editor view, tailored per
/// session so `current_target_id` / `is_current` match the receiving editor.
///
/// Build the base snapshot once; the previous implementation rebuilt the full
/// target list and all target status rows for every recipient (O(n²)).
pub(crate) fn broadcast_status() {
    let base = status();
    for target in targets::list() {
        let value = decorate_status_with_current(base.clone(), target.session.mcp_target_id());
        target
            .session
            .emit_mcp_hub_event("mcp_status_changed", value);
    }
}

fn decorate_status_with_current(mut status: Value, current: Option<String>) -> Value {
    if let Some(current) = current {
        status["current_target_id"] = json!(current);
        if let Some(targets) = status.get_mut("targets").and_then(Value::as_array_mut) {
            for target in targets {
                target["is_current"] = json!(
                    target.get("target_id").and_then(Value::as_str) == Some(current.as_str())
                );
            }
        }
    }
    status
}

pub(crate) fn activity_snapshot() -> Value {
    shared().activity_snapshot()
}

pub(crate) fn notify_activity_changed() {
    let snapshot = activity_snapshot();
    broadcast_event("mcp_activity_changed", &snapshot);
}

/// History backend ("host" or "local") of the target a session is bound to.
pub(crate) fn history_backend_for_binding(shared: &Shared, session_id: &str) -> String {
    let Some(target_id) = shared.binding(session_id) else {
        return "local".to_owned();
    };
    let Some(target) = targets::find(&target_id) else {
        return "local".to_owned();
    };
    crate::editor::bootstrap_capabilities(Some(&target.owner), "mcp")
        .get("historyBackend")
        .and_then(Value::as_str)
        .unwrap_or("local")
        .to_owned()
}

/// Broadcast the App-compatible "the Agent changed the document" event so the
/// plugin UI can show its toast (with an Undo action only when local history
/// makes an Agent-only undo possible).
pub(crate) fn notify_agent_edit_applied(
    label: &Option<String>,
    outcome: &Value,
    session_id: &str,
    history_backend: String,
) {
    let payload = json!({
        "label": label,
        "revision": outcome.get("revision").cloned().unwrap_or(Value::Null),
        "session_id": session_id,
        "history_backend": history_backend,
    });
    broadcast_event("mcp_agent_edit_applied", &payload);
}

/// Start the Hub if it is not already running. Returns the UI status snapshot.
pub fn enable() -> Result<Value, String> {
    let mut guard = lock_hub();
    if guard.is_some() {
        drop(guard);
        return Ok(status());
    }
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|error| format!("cannot bind the plug-in MCP listener: {error}"))?;
    let port = listener
        .local_addr()
        .map_err(|error| format!("cannot read the plug-in MCP listener address: {error}"))?
        .port();
    let auth = if token_enabled() {
        ServerAuth::generate().map_err(|error| format!("MCP_TOKEN_FAILED: {error}"))?
    } else {
        ServerAuth::disabled()
    };
    let token = auth.is_required().then(|| auth.token().to_owned());
    let cancel = CancellationToken::new();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .thread_name("hfs-mcp-hub")
        .build()
        .map_err(|error| format!("cannot create the plug-in MCP runtime: {error}"))?;
    let backend = Arc::new(PluginBackend::new(shared().clone()));
    let thread_cancel = cancel.clone();
    let thread = std::thread::Builder::new()
        .name("hfs-mcp-hub-net".into())
        .spawn(move || {
            runtime.block_on(async move {
                if let Err(error) = server::serve(listener, backend, auth, thread_cancel).await {
                    crate::log_line(&format!("[mcp] plug-in hub server stopped: {error}"));
                }
            });
        })
        .map_err(|error| format!("cannot spawn the plug-in MCP thread: {error}"))?;
    let instance_id = next_instance_id();
    let heartbeat_cancel = cancel.clone();
    *guard = Some(RunningHub {
        port,
        token,
        cancel,
        thread: Some(thread),
        instance_id: instance_id.clone(),
    });
    drop(guard);
    refresh_discovery(&instance_id);
    spawn_discovery_heartbeat(instance_id, heartbeat_cancel);
    broadcast_status();
    Ok(status())
}

/// Stop the Hub and clear every session binding and document permission.
/// The thread join happens on a detached helper thread, never on the caller.
pub fn disable() -> Value {
    let mut guard = lock_hub();
    if let Some(mut running) = guard.take() {
        running.cancel.cancel();
        if let Some(dir) = discovery_dir() {
            discovery::remove_instance_record(&dir, &running.instance_id);
        }
        if let Some(thread) = running.thread.take() {
            let _ = std::thread::Builder::new()
                .name("hfs-mcp-hub-join".into())
                .spawn(move || {
                    let _ = thread.join();
                });
        }
        shared().reset();
    }
    drop(guard);
    broadcast_status();
    status()
}

/// Stop the Hub for module unload and wait (bounded) for its network thread.
///
/// `disable()` detaches the join helper because it runs on the host UI thread.
/// Module unload cannot detach: the server thread still executes code in this
/// module. This variant removes the lease immediately and waits up to
/// `timeout` for the server thread to finish; it returns false when the thread
/// did not stop in time.
pub fn shutdown_for_module_unload(timeout: Duration) -> bool {
    let running = {
        let mut guard = lock_hub();
        let Some(running) = guard.take() else {
            return true;
        };
        running.cancel.cancel();
        if let Some(dir) = discovery_dir() {
            discovery::remove_instance_record(&dir, &running.instance_id);
        }
        shared().reset();
        running
    };
    let Some(thread) = running.thread else {
        return true;
    };
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if thread.is_finished() {
            let _ = thread.join();
            return true;
        }
        if std::time::Instant::now() >= deadline {
            crate::log_line("[mcp] plug-in MCP Hub thread did not stop before module unload");
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn target_status_json(target: &targets::Target, is_current: bool) -> Value {
    let bootstrap = crate::editor::bootstrap_capabilities(Some(&target.owner), "mcp");
    let permissions = shared().permissions(&target.target_id);
    let history_backend = bootstrap
        .get("historyBackend")
        .cloned()
        .unwrap_or(json!("local"));
    let transport_control = bootstrap
        .get("transportControl")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let summary = hifishifter_mcp::agent_view::AgentAccessTargetSummary {
        target_id: target.target_id.clone(),
        name: target.display_name(),
        kind: target.kind().as_str().to_owned(),
        host_kind: bootstrap
            .get("hostKind")
            .and_then(Value::as_str)
            .unwrap_or("ara_only")
            .to_owned(),
        view_attached: target.owner.view_attached(),
        revision: Some(target.session.mcp_revision()),
        document_id: target.document_id(),
    };
    let mut value = serde_json::to_value(summary).unwrap_or_else(|_| json!({}));
    if let Some(object) = value.as_object_mut() {
        object.insert("permissions".into(), permissions.to_json());
        object.insert(
            "capabilities_summary".into(),
            json!({
                "edit": permissions.edit_document,
                "control_ui": permissions.control_ui,
                "files": permissions.file_roots,
                "history_backend": history_backend,
                "transport_control": transport_control,
            }),
        );
        object.insert(
            "bound_sessions".into(),
            json!(shared().bound_sessions(&target.target_id)),
        );
        object.insert("is_current".into(), json!(is_current));
    }
    value
}
/// Absolute path of the bridge binary shipped inside this plug-in's own
/// resource root. The plug-in must not depend on a separately installed App.
fn bridge_path_in(resource_dir: &std::path::Path) -> PathBuf {
    resource_dir.join("bin").join(if cfg!(windows) {
        "hfs-mcp-bridge.exe"
    } else {
        "hfs-mcp-bridge"
    })
}

fn client_config_http(endpoint: &str, token: Option<&str>) -> Value {
    hifishifter_mcp::agent_view::http_client_config("HiFiShifter-Plugin", endpoint, token, true)
}

/// Copy-ready stdio configuration for the bridge bundled with this plug-in.
/// Returns `None` when the bundle has no bridge (the dialog disables the
/// button instead of inventing a path to another product).
fn client_config_stdio() -> Option<Value> {
    let resource_dir = hifishifter_plugin_core::resource_root::resources_dir().ok()?;
    let bridge = bridge_path_in(&resource_dir);
    if !bridge.is_file() {
        return None;
    }
    Some(hifishifter_mcp::agent_view::stdio_client_config(
        "HiFiShifter-Plugin",
        &bridge.to_string_lossy(),
        &["--mcp-plugin"],
    ))
}

/// Whether the user preference asks the plug-in Hub to require a bearer token.
pub fn token_enabled() -> bool {
    crate::settings_store::settings().mcp.plugin_token_enabled
}

/// Persist the plug-in token preference. A running Hub is restarted so the
/// preference takes effect immediately (the token is rotated when enabled).
pub fn set_token_enabled(enabled: bool) -> Result<Value, String> {
    let was_running = lock_hub().is_some();
    crate::settings_store::save_settings_patch(&json!({
        "mcp": { "pluginTokenEnabled": enabled }
    }))?;
    if was_running {
        disable();
        enable()?;
    } else {
        broadcast_status();
    }
    Ok(status())
}

/// Status snapshot for the settings dialog. The bearer token itself is only
/// present in `client_config.headers`, never as a top-level field or in a lease.
pub fn status() -> Value {
    let guard = lock_hub();
    let live = targets::list();
    let live_ids: HashSet<String> = live.iter().map(|t| t.target_id.clone()).collect();
    shared().retain_permissions(&live_ids);
    let activity = shared().activity_snapshot();
    let recent = shared().recent_operations();
    let token_enabled = token_enabled();
    let targets: Vec<Value> = live
        .iter()
        .map(|target| target_status_json(target, false))
        .collect();
    let host = host_label(&live);
    let capabilities = hifishifter_mcp::agent_view::AgentAccessCapabilities::plugin().to_value();
    match guard.as_ref() {
        Some(running) => {
            let endpoint = format!("http://127.0.0.1:{}/mcp", running.port);
            let auth_required = running.token.is_some();
            let stdio = client_config_stdio();
            json!({
                "ok": true,
                "surface": "plugin",
                "enabled": true,
                "port": running.port,
                "endpoint": endpoint,
                "token_enabled": token_enabled,
                "auth_required": auth_required,
                "targets": targets,
                "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
                "pid": std::process::id(),
                "host": host,
                "activity": activity,
                "recent_operations": recent,
                "client_config": client_config_http(&endpoint, running.token.as_deref()),
                "client_config_stdio": stdio,
                "capabilities": capabilities,
            })
        }
        None => json!({
            "ok": true,
            "surface": "plugin",
            "enabled": false,
            "port": Value::Null,
            "endpoint": Value::Null,
            "token_enabled": token_enabled,
            "auth_required": false,
            "targets": targets,
            "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
            "pid": std::process::id(),
            "host": host,
            "activity": activity,
            "recent_operations": recent,
            "client_config": Value::Null,
            "client_config_stdio": Value::Null,
            "capabilities": capabilities,
        }),
    }
}

/// Decorate the base status with the calling session's target selection so the
/// dialog marks the right `is_current` row and the permissions section never
/// disappears right after `plugin_mcp_enable`.
pub fn status_for_session(session: Option<&crate::editor::session::EditorSession>) -> Value {
    let current = session.and_then(|session| session.mcp_target_id());
    decorate_status_with_current(status(), current)
}

/// Quick-start guide and the optional on-disk bundle for the plug-in MCP dialog.
///
/// The plug-in always has the embedded Markdown hfs_get_guide(topic="start") returns.
/// Since the same docs bundle is now staged into the plug-in resource root, the dialog can
/// also open the local `docs/mcp.md` when present. `source` says which one the paths describe.
pub fn guide_info() -> Value {
    let doc = hifishifter_mcp::guide::plugin_start_document();
    let resource_dir = hifishifter_plugin_core::resource_root::resources_dir().ok();
    let doc_path = resource_dir
        .as_ref()
        .map(|dir| dir.join("docs").join("mcp.md"))
        .filter(|path| path.is_file());
    let guide_root = resource_dir
        .as_ref()
        .map(|dir| dir.join("skills").join("hfs-use"))
        .filter(|path| path.is_dir());
    let source = if doc_path.is_some() {
        hifishifter_mcp::agent_view::GuideSource::Resource
    } else {
        hifishifter_mcp::agent_view::GuideSource::Embedded
    };
    let mut info = hifishifter_mcp::agent_view::GuideInfo::new("plugin", source);
    info.resource_dir = resource_dir
        .as_ref()
        .map(|path| path.to_string_lossy().into_owned());
    info.guide_root = guide_root.map(|path| path.to_string_lossy().into_owned());
    info.doc_path = doc_path.map(|path| path.to_string_lossy().into_owned());
    info.markdown = Some(doc.markdown.to_owned());
    info.topics = hifishifter_mcp::guide::guide_topics()
        .into_iter()
        .map(str::to_owned)
        .collect();
    info.note = Some(
        "The plug-in surface may not support every tool mentioned in general workflow guides; check hfs_get_context.tool_availability."
            .to_owned(),
    );
    info.to_value()
}

/// Open the bundled local MCP guide with the OS default application.
pub fn open_docs() -> Result<Value, String> {
    let resource_dir = hifishifter_plugin_core::resource_root::resources_dir()
        .map_err(|error| format!("MCP docs are not bundled with this plug-in: {error}"))?;
    let doc = resource_dir.join("docs").join("mcp.md");
    if !doc.is_file() {
        return Err("MCP docs are not bundled with this plug-in".to_owned());
    }
    crate::editor::open_path_with_default_app(&doc)?;
    Ok(json!({
        "ok": true,
        "doc_path": doc.to_string_lossy().into_owned(),
    }))
}

/// Update the permissions of one live target. Only fields present in the patch
/// change; everything starts read-only.
pub fn set_permissions_for_target(
    target_id: &str,
    patch: PermissionsPatch,
) -> Result<Value, String> {
    let target = targets::find(target_id)
        .ok_or_else(|| "the requested target has no live plug-in editor session".to_owned())?;
    let mut permissions = shared().permissions(&target.target_id);
    if let Some(value) = patch.edit_document {
        permissions.edit_document = value;
    }
    if let Some(value) = patch.control_ui {
        permissions.control_ui = value;
    }
    if let Some(value) = patch.allow_overwrite {
        permissions.allow_overwrite = value;
    }
    if let Some(roots) = patch.file_roots {
        permissions.file_roots = roots;
    }
    shared().set_permissions(&target.target_id, permissions.clone());
    broadcast_status();
    Ok(json!({
        "ok": true,
        "surface": "plugin",
        "target_id": target.target_id,
        "permissions": permissions.to_json(),
    }))
}

/// Run a real MCP initialize probe against this Hub and return its result.
/// This is the same probe and timeout the App's test button uses, so the two
/// surfaces report one connection-test shape.
pub fn test_connection() -> Value {
    let (port, token) = {
        let guard = lock_hub();
        match guard.as_ref() {
            Some(running) => (running.port, running.token.clone()),
            None => {
                return json!({
                    "ok": false,
                    "code": "MCP_NOT_ENABLED",
                    "message": "enable the plug-in MCP Hub before testing the connection"
                });
            }
        }
    };
    server::probe_local_initialize(port, token.as_deref(), Duration::from_millis(1500))
}

/// Complete one pending editor-view request from the WebView bridge.
pub fn reply_view(request_id: &str, result: Value) -> Value {
    shared().reply_view(request_id, result)
}

/// The bearer token is no longer a top-level status field: it is only in the
/// copy-ready client configuration.
#[cfg(test)]
fn status_token(status: &Value) -> String {
    status["client_config"]["mcpServers"]["HiFiShifter-Plugin"]["headers"]["Authorization"]
        .as_str()
        .expect("authorization header")
        .strip_prefix("Bearer ")
        .expect("bearer prefix")
        .to_owned()
}

#[cfg(test)]
fn reset_settings(token_enabled: bool) {
    crate::settings_store::test_support::reset();
    crate::settings_store::save_settings_patch(&json!({
        "mcp": { "pluginTokenEnabled": token_enabled }
    }))
    .expect("plugin settings");
}

#[cfg(test)]
mod tests {
    use super::super::TargetPermissions;
    use super::*;

    #[test]
    fn enable_disable_rotates_token_and_clears_state() {
        reset_settings(true);
        let first = enable().expect("enable hub");
        assert_eq!(first["enabled"], true);
        assert!(
            first.get("token").is_none(),
            "status must not expose the token"
        );
        let token1 = status_token(&first);
        assert_eq!(token1.len(), 64);
        assert!(first["endpoint"]
            .as_str()
            .expect("endpoint")
            .starts_with("http://127.0.0.1:"));
        shared().bind("session", Some("doc:1:1".into()));
        shared().set_permissions(
            "doc:1:1",
            TargetPermissions {
                edit_document: true,
                ..Default::default()
            },
        );
        let stopped = disable();
        assert_eq!(stopped["enabled"], false);
        assert_eq!(shared().binding("session"), None);
        assert_eq!(
            shared().permissions("doc:1:1"),
            TargetPermissions::default()
        );
        let second = enable().expect("re-enable hub");
        let token2 = status_token(&second);
        assert_ne!(token1, token2);
        assert_eq!(second["token_enabled"], true);
        assert_eq!(second["auth_required"], true);
        disable();
    }

    #[test]
    fn default_token_off_allows_initialize_without_authorization_and_keeps_lease_tokenless() {
        reset_settings(false);
        let status = enable().expect("enable hub");
        assert_eq!(status["token_enabled"], false);
        assert_eq!(status["auth_required"], false);
        assert!(status["client_config"]["mcpServers"]["HiFiShifter-Plugin"]
            .get("headers")
            .is_none());
        let port = status["port"].as_u64().expect("port") as u16;
        let ok = hifishifter_mcp::server::probe_local_initialize(
            port,
            None,
            std::time::Duration::from_secs(5),
        );
        assert_eq!(ok["ok"], true, "{ok}");
        if let Some(dir) = discovery_dir() {
            let instance_id = {
                let guard = lock_hub();
                guard.as_ref().expect("running hub").instance_id.clone()
            };
            let record = discovery::list_instance_records(&dir)
                .into_iter()
                .find(|record| record.instance_id == instance_id)
                .expect("plugin-host lease");
            assert_eq!(record.auth_token, None);
        }
        disable();
    }

    #[test]
    fn set_token_enabled_restarts_the_hub_and_rotates_the_token() {
        reset_settings(false);
        let first = enable().expect("enable hub");
        assert_eq!(first["auth_required"], false);
        let enabled = set_token_enabled(true).expect("enable token");
        assert_eq!(enabled["token_enabled"], true);
        assert_eq!(enabled["auth_required"], true);
        let token = status_token(&enabled);
        assert_eq!(token.len(), 64);
        let port = enabled["port"].as_u64().expect("port") as u16;
        let ok = hifishifter_mcp::server::probe_local_initialize(
            port,
            Some(&token),
            std::time::Duration::from_secs(5),
        );
        assert_eq!(ok["ok"], true, "{ok}");
        let denied = hifishifter_mcp::server::probe_local_initialize(
            port,
            None,
            std::time::Duration::from_secs(5),
        );
        assert_eq!(denied["ok"], false, "{denied}");
        let disabled = set_token_enabled(false).expect("disable token");
        assert_eq!(disabled["token_enabled"], false);
        assert_eq!(disabled["auth_required"], false);
        disable();
    }

    #[test]
    fn bridge_path_is_owned_by_the_plugin_resources() {
        let path = bridge_path_in(std::path::Path::new("plugin-resources"));
        assert!(
            path.ends_with(std::path::Path::new("plugin-resources").join("bin").join(
                if cfg!(windows) {
                    "hfs-mcp-bridge.exe"
                } else {
                    "hfs-mcp-bridge"
                }
            ))
        );
    }

    #[test]
    fn status_exposes_activity_and_both_client_configurations() {
        reset_settings(false);
        let _ = disable();
        let status = enable().expect("enable hub");
        assert!(status["activity"].is_object(), "{status}");
        assert!(status["activity"]["connected_sessions"].is_u64());
        assert!(status["activity"].get("mode").is_none());
        assert!(status.get("token").is_none());
        assert!(status.get("connection_test").is_none());
        assert!(status["recent_operations"].is_array());
        assert!(status["client_config"]["mcpServers"].is_object());
        assert!(status["host"].is_string());
        assert_eq!(status["capabilities"]["token_preference"], true);
        assert_eq!(status["capabilities"]["startup_preferences"], false);
        assert_eq!(status["capabilities"]["port_preference"], false);
        assert_eq!(status["capabilities"]["multiple_targets"], true);
        assert!(status.get("token_required").is_none());
        assert!(status.get("stdio_config_hint").is_none());
        assert!(status.get("app_executable").is_none());
        assert!(status.get("note").is_none());
        disable();
    }
}

#[cfg(test)]
fn capture_owner_for_hub_test() -> Arc<crate::render::extension::ExtensionOwner> {
    let owner = Arc::new(crate::render::extension::ExtensionOwner::default());
    owner.set_setup_sample_rate(48_000.0);
    owner.note_binding_window_closed_without_ara();
    owner
}

#[test]
fn guide_info_returns_embedded_start_markdown_without_a_fake_path() {
    let info = guide_info();
    assert_eq!(info["ok"], true);
    assert_eq!(info["surface"], "plugin");
    assert_eq!(info["guide_version"], hifishifter_mcp::guide::GUIDE_VERSION);
    assert!(info["markdown"]
        .as_str()
        .is_some_and(|markdown| markdown.contains("hfs_list_targets")));
    assert!(info["doc_path"].is_null());
    assert!(matches!(
        info["source"].as_str(),
        Some("embedded" | "resource")
    ));
    assert!(info["topics"]
        .as_array()
        .is_some_and(|topics| !topics.is_empty()));
}

#[test]
fn status_for_session_keeps_the_capture_current_target_and_is_current_row() {
    let _ = disable();
    let owner = capture_owner_for_hub_test();
    let _lease = crate::editor::routing::RouteLease::new(&owner);
    let session = owner.editor_session().expect("capture session");
    let status = status_for_session(Some(&session));
    let expected = session.mcp_target_id().expect("capture target id");
    assert_eq!(status["current_target_id"], json!(expected));
    let row = status["targets"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["target_id"] == json!(expected))
        .expect("capture target row");
    assert_eq!(row["is_current"], true);
    assert_eq!(row["kind"], "capture");
    assert_eq!(row["document_id"], Value::Null);
    assert!(row["capabilities_summary"].is_object());
    assert!(row["bound_sessions"].is_u64());
    session.close();
    disable();
}

#[test]
fn set_permissions_for_target_authorizes_only_that_target_and_drops_it_when_closed() {
    use crate::mcp::TargetPermissions;
    let _ = disable();
    let owner_a = capture_owner_for_hub_test();
    let _lease_a = crate::editor::routing::RouteLease::new(&owner_a);
    let session_a = owner_a.editor_session().expect("capture session a");
    let target_a = session_a.mcp_target_id().expect("capture target a");
    let owner_b = capture_owner_for_hub_test();
    let _lease_b = crate::editor::routing::RouteLease::new(&owner_b);
    let session_b = owner_b.editor_session().expect("capture session b");
    let target_b = session_b.mcp_target_id().expect("capture target b");
    assert_eq!(
        shared().permissions(&target_a),
        TargetPermissions::default()
    );
    let updated = set_permissions_for_target(
        &target_a,
        PermissionsPatch {
            edit_document: Some(true),
            ..Default::default()
        },
    )
    .expect("authorize capture target");
    assert_eq!(updated["permissions"]["edit_document"], true);
    assert!(shared().permissions(&target_a).edit_document);
    assert!(!shared().permissions(&target_b).edit_document);
    session_a.close();
    let _ = status();
    assert_eq!(
        shared().permissions(&target_a),
        TargetPermissions::default(),
        "permissions for a closed target must not survive"
    );
    assert!(set_permissions_for_target("capture:0:999999", PermissionsPatch::default()).is_err());
    session_b.close();
    disable();
}

#[test]
fn a_new_capture_target_is_refreshed_into_the_lease_immediately() {
    reset_settings(false);
    let _ = disable();
    let owner = capture_owner_for_hub_test();
    let _lease = crate::editor::routing::RouteLease::new(&owner);
    let _status = enable().expect("enable hub");
    let Some(dir) = discovery_dir() else {
        disable();
        return;
    };
    let instance_id = {
        let guard = lock_hub();
        guard.as_ref().expect("running hub").instance_id.clone()
    };
    let lease_documents = |instance_id: &str| -> Vec<InstanceDocument> {
        discovery::list_instance_records(&dir)
            .into_iter()
            .find(|record| record.instance_id == instance_id)
            .map(|record| record.documents)
            .unwrap_or_default()
    };
    assert!(lease_documents(&instance_id).is_empty());
    let session = owner.editor_session().expect("capture session");
    let expected = session.mcp_target_id().unwrap();
    let deadline = std::time::Instant::now() + Duration::from_millis(500);
    while std::time::Instant::now() < deadline
        && !lease_documents(&instance_id)
            .iter()
            .any(|document| document.target_id == expected)
    {
        std::thread::sleep(Duration::from_millis(10));
    }
    let documents = lease_documents(&instance_id);
    let document = documents
        .iter()
        .find(|document| document.target_id == expected)
        .expect("capture target must be in the lease right after the session exists");
    assert_eq!(document.kind, "capture");
    assert!(document.name.starts_with("Capture "));
    session.close();
    let deadline = std::time::Instant::now() + Duration::from_millis(500);
    while std::time::Instant::now() < deadline
        && lease_documents(&instance_id)
            .iter()
            .any(|document| document.target_id == expected)
    {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        !lease_documents(&instance_id)
            .iter()
            .any(|document| document.target_id == expected),
        "a closed Capture session must leave the lease"
    );
    disable();
}

#[test]
fn hub_accepts_a_real_mcp_initialize_with_its_token_and_rejects_missing_token() {
    reset_settings(true);
    let status = enable().expect("enable hub");
    let port = status["port"].as_u64().expect("port") as u16;
    let token = status_token(&status);
    let ok = hifishifter_mcp::server::probe_local_initialize(
        port,
        Some(&token),
        std::time::Duration::from_secs(5),
    );
    assert_eq!(ok["ok"], true, "{ok}");
    let denied = hifishifter_mcp::server::probe_local_initialize(
        port,
        None,
        std::time::Duration::from_secs(5),
    );
    assert_eq!(denied["ok"], false, "{denied}");
    disable();
}

#[test]
fn enable_publishes_a_plugin_host_lease_and_disable_removes_it() {
    reset_settings(true);
    let _ = disable();
    let status = enable().expect("enable hub");
    let Some(dir) = discovery_dir() else {
        disable();
        return;
    };
    let instance_id = {
        let guard = lock_hub();
        guard.as_ref().expect("running hub").instance_id.clone()
    };
    let records = discovery::list_instance_records(&dir);
    let record = records
        .iter()
        .find(|record| record.instance_id == instance_id)
        .expect("plugin-host discovery lease");
    assert_eq!(record.kind, InstanceKind::PluginHost);
    assert_eq!(record.port, status["port"].as_u64().expect("port") as u16);
    assert_eq!(
        record.endpoint,
        status["endpoint"].as_str().expect("endpoint")
    );
    assert_eq!(
        record.auth_token.as_deref(),
        Some(status_token(&status).as_str())
    );
    assert_eq!(record.handshake, "hifishifter-mcp-v1");
    assert_eq!(record.lease_ttl_ms, DISCOVERY_LEASE_TTL_MS);
    assert_eq!(record.documents.len(), targets::list().len());
    let expected_host = host_label(&targets::list());
    assert_eq!(record.host.as_deref(), Some(expected_host.as_str()));
    assert!(!record
        .endpoint
        .contains(record.auth_token.as_deref().unwrap_or("")));

    disable();
    assert!(discovery::list_instance_records(&dir)
        .iter()
        .all(|record| record.instance_id != instance_id));
}

#[test]
fn module_unload_shutdown_stops_the_hub_and_removes_its_lease() {
    reset_settings(false);
    let _ = disable();
    enable().expect("enable hub");
    let Some(dir) = discovery_dir() else {
        disable();
        return;
    };
    let instance_id = {
        let guard = lock_hub();
        guard.as_ref().expect("running hub").instance_id.clone()
    };
    assert!(discovery::record_path(&dir, &instance_id).exists());

    assert!(shutdown_for_module_unload(Duration::from_secs(5)));
    assert_eq!(status()["enabled"], false);
    assert!(!discovery::record_path(&dir, &instance_id).exists());
    assert!(lock_hub().is_none());
    assert!(shutdown_for_module_unload(Duration::from_secs(5)));
}
