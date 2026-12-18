//! Process-wide lifecycle for the plug-in MCP Hub.
//!
//! One HTTP server serves the whole DAW host process. Enabling is explicit,
//! generates a fresh 256-bit bearer token, binds 127.0.0.1:0 and starts a
//! dedicated background runtime; disabling cancels it and clears all session
//! bindings and document permissions. Nothing is persisted across restarts.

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
use super::{PermissionsPatch, Shared, TargetPermissions};

/// How often a running Hub refreshes its discovery lease.
const DISCOVERY_HEARTBEAT: Duration = Duration::from_secs(15);
/// A lease older than this is ignored by hifishifter_mcp::discovery.
const DISCOVERY_LEASE_TTL_MS: u64 = 45_000;

struct RunningHub {
    port: u16,
    token: String,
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
                name: format!("HiFiShifter document {}", target.document_id),
                kind: if target.session.is_capture() {
                    "capture"
                } else {
                    "ara-document"
                }
                .to_owned(),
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

fn host_label(live: &[targets::Target]) -> String {
    let Some(target) = live.first() else {
        return "Host".to_owned();
    };
    match (
        target.owner.host_app_name(),
        target.owner.host_app_version(),
    ) {
        (Some(name), Some(version)) if !version.is_empty() => format!("{name} {version}"),
        (Some(name), _) => name,
        (None, _) => "Host".to_owned(),
    }
}

fn build_instance_record(instance_id: &str, port: u16, token: &str) -> InstanceRecord {
    let live = targets::list();
    InstanceRecord {
        instance_id: instance_id.to_owned(),
        pid: std::process::id(),
        endpoint: format!("http://127.0.0.1:{port}/mcp"),
        port,
        project_name: "HiFiShifter plug-in host".to_owned(),
        project_path: None,
        updated_at_unix_ms: discovery::now_unix_ms(),
        auth_token: Some(token.to_owned()),
        handshake: "hifishifter-mcp-v1".to_owned(),
        lease_ttl_ms: DISCOVERY_LEASE_TTL_MS,
        kind: InstanceKind::PluginHost,
        documents: document_records(&live),
        host: Some(host_label(&live)),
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
    let record = build_instance_record(instance_id, running.port, &running.token);
    if let Err(error) = discovery::write_instance_record(&dir, &record) {
        crate::log_line(&format!(
            "[mcp] plug-in discovery lease could not be written: {error}"
        ));
    }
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
    let auth = ServerAuth::generate();
    let token = auth.token().to_owned();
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
    status()
}

/// Status snapshot for the settings dialog. Includes the token so the local UI
/// can copy a connection configuration; MCP tool responses never contain it.
pub fn status() -> Value {
    let guard = lock_hub();
    let targets: Vec<Value> = targets::list()
        .iter()
        .map(|target| {
            let bootstrap = crate::editor::bootstrap_capabilities(Some(&target.owner), "mcp");
            json!({
                "target_id": target.target_id,
                "name": format!("HiFiShifter document {}", target.document_id),
                "kind": if target.session.is_capture() { "capture" } else { "ara-document" },
                "host_kind": bootstrap.get("hostKind").cloned().unwrap_or(json!("ara_only")),
                "view_attached": target.owner.view_attached(),
                "permissions": shared().permissions(&target.target_id).to_json(),
                "revision": target.session.mcp_revision(),
            })
        })
        .collect();
    match guard.as_ref() {
        Some(running) => json!({
            "ok": true,
            "surface": "plugin",
            "enabled": true,
            "port": running.port,
            "endpoint": format!("http://127.0.0.1:{}/mcp", running.port),
            "token": running.token,
            "token_required": true,
            "targets": targets,
            "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
            "pid": std::process::id(),
            "note": "One Hub per DAW host process. The token is rotated every time the Hub is enabled. Permissions are per document and in-memory only."
        }),
        None => json!({
            "ok": true,
            "surface": "plugin",
            "enabled": false,
            "port": Value::Null,
            "endpoint": Value::Null,
            "token": Value::Null,
            "token_required": true,
            "targets": targets,
            "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
            "pid": std::process::id(),
        }),
    }
}

/// Update the permissions of one live document. Only fields present in the patch
/// change; everything starts read-only.
pub fn set_permissions(document_id: u64, patch: PermissionsPatch) -> Result<Value, String> {
    let target_id = targets::target_id_for(document_id);
    let target = targets::find(&target_id)
        .ok_or_else(|| "the current document has no live plug-in editor session".to_owned())?;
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
    Ok(json!({
        "ok": true,
        "surface": "plugin",
        "target_id": target.target_id,
        "permissions": permissions.to_json(),
    }))
}

/// Current permissions for one live document (defaults to read-only).
pub fn permissions_for_document(document_id: u64) -> TargetPermissions {
    shared().permissions(&targets::target_id_for(document_id))
}

/// Complete one pending editor-view request from the WebView bridge.
pub fn reply_view(request_id: &str, result: Value) -> Value {
    shared().reply_view(request_id, result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enable_disable_rotates_token_and_clears_state() {
        let first = enable().expect("enable hub");
        assert_eq!(first["enabled"], true);
        let token1 = first["token"].as_str().expect("token").to_owned();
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
        let token2 = second["token"].as_str().expect("token").to_owned();
        assert_ne!(token1, token2);
        assert_eq!(second["token_required"], true);
        disable();
    }
}

#[test]
fn hub_accepts_a_real_mcp_initialize_with_its_token_and_rejects_missing_token() {
    let status = enable().expect("enable hub");
    let port = status["port"].as_u64().expect("port") as u16;
    let token = status["token"].as_str().expect("token").to_owned();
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
    assert_eq!(record.auth_token.as_deref(), status["token"].as_str());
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
