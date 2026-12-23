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

/// Result of a guarded history jump, preserving the reason a jump was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistoryJumpOutcome {
    /// The jump committed; `revision` is the post-jump authoritative revision.
    Applied { revision: String },
    /// The caller's expected revision did not match the live timeline.
    RevisionConflict { expected: String, current: String },
    /// There is no history state to move from/to.
    Empty,
    /// The target index is out of range or is already the current position.
    InvalidPosition,
    /// The target record exists but has no materialized snapshot.
    SnapshotMissing,
}

impl HistoryJumpOutcome {
    pub fn applied_revision(&self) -> Option<&str> {
        match self {
            Self::Applied { revision } => Some(revision),
            _ => None,
        }
    }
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
    /// Whether this host currently has a project document the user can inspect.
    ///
    /// The App always has an active (possibly untitled) project. A headless
    /// session only has one after a project is opened, created or saved.
    fn has_active_project(&self) -> bool {
        true
    }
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
    /// Ensure this host can make pending clip renders progress. The default is
    /// a structured capability failure — a host that does not implement render
    /// must never look like a host whose render is merely pending.
    fn ensure_render(
        &self,
        _cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<hifishifter_kernel::clip_render::ClipRenderReport, Failure> {
        Err(Failure::new(
            hifishifter_mcp::McpErrorCode::McpHostCapabilityUnavailable.as_str(),
            "this host cannot schedule clip rendering",
        )
        .with_details(serde_json::json!({
            "capability": "clip_render",
            "next_action": "Use a host that supports clip rendering (the App or the headless hifs surface)."
        })))
    }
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
    /// Optional content-derived revision override (headless `hifs1:...`).
    fn content_revision(&self, _tl: &TimelineState) -> Option<String> {
        None
    }
    /// Extra `hfs_get_context.headless` block for the headless surface.
    fn headless_context(&self) -> Option<Value> {
        None
    }
}
