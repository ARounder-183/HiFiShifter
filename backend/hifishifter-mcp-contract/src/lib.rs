//! Shared protocol contract for the HiFiShifter MCP server and its host backends.
//!
//! This crate deliberately has no HTTP, Tauri or audio dependency: the standalone
//! App, the plugin Hub and the stdio proxy all share these types and the
//! `EditorBackend` trait without pulling the transport stack into plugin code.

pub mod activity;
pub mod agent_contract;
pub mod agent_view;
pub mod contract;
pub mod guide;
pub mod normalize;
pub mod voicebank;

pub use agent_contract::*;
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

    /// Which surface this backend serves (controls server instructions).
    fn surface(&self) -> McpSurface {
        McpSurface::App
    }

    /// Notification that a new MCP transport session has been created.
    fn session_opened(&self, _session_id: &str) {}
    /// Notification that a transport session has ended.
    fn session_closed(&self, _session_id: &str) {}
}
