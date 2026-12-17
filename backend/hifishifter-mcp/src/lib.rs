//! Protocol boundary. The App implements `EditorBackend`; this crate never owns a project copy.
pub mod contract;
pub mod discovery;
pub mod guide;
pub mod normalize;
pub mod server;
pub mod stdio;
pub mod voicebank;

pub use contract::*;
use std::{future::Future, pin::Pin};
use tokio_util::sync::CancellationToken;

pub trait EditorBackend: Send + Sync + 'static {
    fn execute(
        &self,
        request: EditorRequest,
    ) -> Pin<Box<dyn Future<Output = serde_json::Value> + Send>>;

    /// Execute one tool call with its MCP session identity and cancellation token.
    /// Existing lightweight backends only need to implement `execute`; the App
    /// override uses the session for workspace/voicebank isolation and passes the
    /// token into long-running render/export/edit work.
    fn execute_for_session(
        &self,
        _session_id: &str,
        _cancel: CancellationToken,
        request: EditorRequest,
    ) -> Pin<Box<dyn Future<Output = serde_json::Value> + Send>> {
        self.execute(request)
    }

    /// Notification that a new MCP transport session has been created.
    fn session_opened(&self, _session_id: &str) {}
    /// Notification that a transport session has ended.
    fn session_closed(&self, _session_id: &str) {}
}
