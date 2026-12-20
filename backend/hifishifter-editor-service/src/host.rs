//! The host boundary the shared MCP editor service runs against.
//!
//! The App and the headless process both implement [`EditorHost`]: the App
//! forwards to `AppState` + Tauri events, the headless runtime owns its own
//! document state and has no event loop. Everything below this trait is shared.

use crate::control::McpControl;
use crate::draft::Failure;
use hifishifter_kernel::config::UiSettings;
use hifishifter_kernel::models::ProjectMetaPayload;
use hifishifter_kernel::project::ProjectFile;
use hifishifter_kernel::state::{
    HistoryJumpIntent, HistoryOp, HistorySource, ProjectState, TimelineHistory, TimelineState,
};
use hifishifter_mcp::{ProjectAction, TransportRequest, ViewRequest};
use serde_json::Value;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Result of a guarded history jump: the App returns a full timeline payload,
/// the executor only needs to know whether the jump was accepted.
#[derive(Debug, Clone, Copy, Default)]
pub struct HistoryJumpOutcome {
    pub ok: bool,
}

/// Which readiness barrier a host should satisfy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadyTarget {
    PitchAnalysis,
    ClipRender,
    GuiView,
}

/// Host services the shared editor service depends on.
///
/// Accessors mirror the small slice of `AppState` the MCP executor actually
/// reads; callbacks are the host-side effects (events, analysis scheduling,
/// project lifecycle) that differ between the App and headless.
pub trait EditorHost: Send + Sync {
    // ── Document state ────────────────────────────────────────────────
    fn timeline(&self) -> &Mutex<TimelineState>;
    fn timeline_history(&self) -> &Mutex<TimelineHistory>;
    fn project(&self) -> &Mutex<ProjectState>;
    fn ui_settings(&self) -> Arc<UiSettings>;
    fn project_meta_payload(&self) -> ProjectMetaPayload;
    fn timeline_version(&self) -> u64;
    fn param_curve_revision(&self) -> u64;
    fn bump_timeline_version(&self) -> u64;
    fn mark_project_dirty(&self);
    fn history_state_json(&self) -> Value;
    fn set_history_position_guarded(
        &self,
        target: usize,
        intent: HistoryJumpIntent,
        expected: Option<(&str, &str)>,
    ) -> HistoryJumpOutcome;
    fn checkpoint_timeline_with_source(
        &self,
        snapshot: &TimelineState,
        op: HistoryOp,
        source: HistorySource,
        detail_label: Option<String>,
    );
    fn suppress_checkpoints(&self) -> bool;
    fn sync_project_record_from_tempo_map(&self, tl: &mut TimelineState, p: &mut ProjectState);
    /// App-side audio engine snapshot update. Headless has no audio device.
    fn audio_engine_update_timeline(&self, _tl: &TimelineState) {}

    // ── Shared control state ──────────────────────────────────────────
    fn control(&self) -> &McpControl;
    fn session_id(&self) -> &str;
    fn session(&self) -> Arc<crate::control::McpSession> {
        self.control().session(self.session_id())
    }
    fn guide_root(&self) -> Option<String> {
        None
    }

    // ── Host callbacks ────────────────────────────────────────────────
    fn notify_project_changed(&self, revision: &str);
    fn notify_notebook_changed(&self, revision: &str);
    fn schedule_pitch_analysis(&self, root_track_id: &str);
    fn request_clip_pitch_analysis(&self);
    fn ensure_render(&self) {}
    fn request_view(&self, request: ViewRequest) -> Value;
    fn transport(&self, request: &TransportRequest) -> Value;
    fn playback_state(&self) -> Result<Value, Failure>;
    fn project_action(&self, action: &ProjectAction) -> Result<Value, Failure>;

    // ── Platform status / snapshots ───────────────────────────────────
    /// `get_onnx_status` payload (camelCase, same shape the App sends).
    fn onnx_status(&self) -> Value;
    /// `get_vslib_status` payload.
    fn vslib_status(&self) -> Value;
    /// Snapshot used when writing a project copy / export project_copy_path.
    fn build_project_file_snapshot(&self, path: &Path, name: &str) -> ProjectFile;

    // ── Surface identity / headless hooks ─────────────────────────────
    /// Which surface this host serves (drives `hfs_get_context.surface`).
    fn surface(&self) -> hifishifter_mcp::McpSurface {
        hifishifter_mcp::McpSurface::App
    }
    /// Whether this host has a GUI view channel (`hfs_editor_view`, gui_view wait).
    fn has_gui_view(&self) -> bool {
        true
    }
    /// Optional content-derived revision override (headless `hfs1:...`).
    fn content_revision(&self, _tl: &TimelineState) -> Option<String> {
        None
    }
    /// Extra `hfs_get_context.headless` block for the headless surface.
    fn headless_context(&self) -> Option<Value> {
        None
    }
}
