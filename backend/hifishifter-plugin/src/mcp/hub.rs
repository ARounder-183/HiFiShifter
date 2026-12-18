//! Process-wide lifecycle for the plug-in MCP Hub.
//!
//! One HTTP server serves the whole DAW host process. Enabling is explicit,
//! generates a fresh 256-bit bearer token, binds 127.0.0.1:0 and starts a
//! dedicated background runtime; disabling cancels it and clears all session
//! bindings and document permissions. Nothing is persisted across restarts.

use std::net::TcpListener;
use std::sync::{Arc, Mutex, OnceLock};

use hifishifter_mcp::server::{self, ServerAuth};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::backend::PluginBackend;
use super::targets;
use super::{PermissionsPatch, Shared, TargetPermissions};

struct RunningHub {
    port: u16,
    token: String,
    cancel: CancellationToken,
    thread: Option<std::thread::JoinHandle<()>>,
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
    *guard = Some(RunningHub {
        port,
        token,
        cancel,
        thread: Some(thread),
    });
    drop(guard);
    Ok(status())
}

/// Stop the Hub and clear every session binding and document permission.
/// The thread join happens on a detached helper thread, never on the caller.
pub fn disable() -> Value {
    let mut guard = lock_hub();
    if let Some(mut running) = guard.take() {
        running.cancel.cancel();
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
