//! `EditorBackend` implementation for `hifs mcp`.

use crate::session::HeadlessSession;
use hifishifter_mcp::{EditorBackend, EditorRequest, McpSurface};
use serde_json::json;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

pub struct HeadlessBackend {
    pub session: Arc<HeadlessSession>,
}

impl HeadlessBackend {
    pub fn new(session: Arc<HeadlessSession>) -> Self {
        Self { session }
    }
}

impl EditorBackend for HeadlessBackend {
    fn execute(
        &self,
        request: EditorRequest,
    ) -> Pin<Box<dyn Future<Output = serde_json::Value> + Send>> {
        self.execute_for_session("default", CancellationToken::new(), request)
    }

    fn execute_for_session(
        &self,
        _session_id: &str,
        cancel: CancellationToken,
        request: EditorRequest,
    ) -> Pin<Box<dyn Future<Output = serde_json::Value> + Send>> {
        let session = self.session.clone();
        Box::pin(async move {
            let flag = Arc::new(AtomicBool::new(cancel.is_cancelled()));
            let flag_watcher = flag.clone();
            let token = cancel.clone();
            let watcher = tokio::spawn(async move {
                token.cancelled().await;
                flag_watcher.store(true, Ordering::Release);
            });
            let result = tokio::task::spawn_blocking(move || {
                hifishifter_editor_service::editor::execute_with_host_cancel(
                    &*session,
                    Some(flag),
                    request,
                )
            })
            .await;
            watcher.abort();
            result.unwrap_or_else(|error| {
                json!({
                    "ok": false,
                    "code": "EDITOR_TASK_FAILED",
                    "message": error.to_string()
                })
            })
        })
    }

    fn surface(&self) -> McpSurface {
        McpSurface::Headless
    }
}
