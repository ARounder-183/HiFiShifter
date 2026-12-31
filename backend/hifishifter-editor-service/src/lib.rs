//! Tauri-free MCP editor service shared by the App and the headless `hifs` CLI.
//!
//! Everything below `editor.rs` is the exact same `hfs_*` tool executor the App
//! has always used; the App and the headless runtime only differ in their
//! [`EditorHost`] implementation (GUI/audio callbacks vs a plain document).

pub mod control;
pub mod document;
pub mod draft;
pub mod editor;
pub mod export;
pub mod host;
pub mod midi;
pub mod notebook;
pub mod path_safety;
pub mod preview;
pub mod reference_pitch;
pub mod render_guard;
pub mod scope;
pub mod validate;
pub mod voicebank;
pub mod waveform;
pub mod workspace;

pub use control::{AuditEntry, McpControl, McpPermissions, McpSession};
pub use document::DocumentRuntime;
pub use host::{EditorHost, HistoryJumpOutcome, ReadyTarget};

// The moved modules used to say `crate::state::...`, `crate::config::...`,
// `crate::mixdown::...` etc. when they lived inside the App crate. Re-export
// the same kernel modules here so the moved code keeps those paths.
pub use hifishifter_kernel::{channel_policy, config, encode, mixdown, state, time_stretch};

/// Execute one `EditorRequest` synchronously against any host.
pub fn execute_request(
    host: &dyn EditorHost,
    request: hifishifter_mcp::EditorRequest,
) -> serde_json::Value {
    editor::execute_with_host_cancel(host, None, request)
}
