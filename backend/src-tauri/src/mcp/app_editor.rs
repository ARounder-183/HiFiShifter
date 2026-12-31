//! App-side entry points that bind the shared editor service to the Tauri host.

use super::host::TauriRuntimeHost;
use hifishifter_editor_service::EditorHost;
use hifishifter_mcp::EditorRequest;
use serde_json::Value;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub(crate) fn view_snapshot(app: &tauri::AppHandle) -> Value {
    let host = TauriRuntimeHost::new(app, super::DEFAULT_SESSION_ID);
    let control = host.control();
    let tl = host.timeline().lock().unwrap_or_else(|e| e.into_inner());
    let revision = hifishifter_editor_service::editor::stamp(&host, &tl, &control.instance_id);
    let mut timeline = tl.to_payload();
    timeline.project = Some(host.project_meta_payload());
    serde_json::json!({ "ok": true, "revision": revision, "timeline": timeline })
}

pub(crate) fn execute_session(
    app: &tauri::AppHandle,
    session_id: &str,
    cancel: Arc<AtomicBool>,
    request: EditorRequest,
) -> Value {
    let host = TauriRuntimeHost::new(app, session_id);
    hifishifter_editor_service::editor::execute_with_host_cancel(&host, Some(cancel), request)
}

pub(crate) async fn execute_session_async(
    app: &tauri::AppHandle,
    session_id: &str,
    cancel: Arc<AtomicBool>,
    request: EditorRequest,
) -> Value {
    let host = TauriRuntimeHost::new(app, session_id);
    hifishifter_editor_service::editor::execute_request_async(&host, Some(cancel), request).await
}
