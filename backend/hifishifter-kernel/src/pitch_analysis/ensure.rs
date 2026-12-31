//! Synchronous readiness barrier for hosts without an event loop (headless).
//!
//! The App relies on a background audio worker plus UI events to finish pitch
//! analysis. A headless process has neither: `ensure_ready` must block until the
//! same per-clip analysis and root-curve assembly have actually converged.
//!
//! This module is the single synchronous orchestration: submit the same scoped
//! clip jobs, join them, then run the same cache-to-root assembly until the root
//! curve is published. It never changes the App's asynchronous semantics.

use crate::state::TimelineState;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};

/// Result of one `ensure_ready` call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReadyStatus {
    /// True when every requested root's original pitch curve is published.
    pub ready: bool,
    /// Root track ids that are still waiting for analysis after the barrier.
    #[serde(default)]
    pub pending: Vec<String>,
    /// Clip ids whose analysis was attempted but could not produce a curve.
    #[serde(default)]
    pub failed_clips: Vec<String>,
    /// Machine-readable reason when `ready` is false (`model_unavailable`, `cancelled`, `timeout`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// How many schedule → join → assemble rounds one barrier may run.
const MAX_ROUNDS: u32 = 4;

/// Synchronous `ensure_ready` for one root track.
pub fn ensure_ready_for_root(
    timeline: &Mutex<TimelineState>,
    root_track_id: &str,
    cancel: Option<&AtomicBool>,
) -> ReadyStatus {
    ensure_ready_for_roots(timeline, &[root_track_id.to_string()], cancel)
}

/// Synchronous `ensure_ready` for an explicit set of root tracks.
///
/// An empty `roots` list means "every root track that has Compose enabled".
pub fn ensure_ready_for_roots(
    timeline: &Mutex<TimelineState>,
    roots: &[String],
    cancel: Option<&AtomicBool>,
) -> ReadyStatus {
    let selected: Vec<String> = {
        let tl = timeline.lock().unwrap_or_else(|e| e.into_inner());
        if roots.is_empty() {
            tl.tracks
                .iter()
                .filter(|t| t.parent_id.is_none() && t.compose_enabled)
                .map(|t| t.id.clone())
                .collect()
        } else {
            roots.to_vec()
        }
    };

    if selected.is_empty() {
        return ReadyStatus {
            ready: true,
            ..Default::default()
        };
    }

    if cancelled(cancel) {
        return ReadyStatus {
            ready: false,
            pending: selected,
            failed_clips: Vec::new(),
            reason: Some("cancelled".into()),
        };
    }

    // FCPE is the only producer of pitch curves. If it is not available, do not
    // pretend to converge: report a structured model-unavailable status instead
    // of spinning forever.
    if !crate::fcpe_onnx::is_available() {
        let needs_analysis = {
            let tl = timeline.lock().unwrap_or_else(|e| e.into_inner());
            selected
                .iter()
                .any(|root| root_needs_pitch_analysis(&tl, root))
        };
        if needs_analysis {
            return ReadyStatus {
                ready: false,
                pending: selected,
                failed_clips: Vec::new(),
                reason: Some("model_unavailable".into()),
            };
        }
    }

    let mut pending: Vec<String> = selected.clone();
    let mut rounds = 0u32;
    while rounds < MAX_ROUNDS && !pending.is_empty() {
        if cancelled(cancel) {
            return ReadyStatus {
                ready: false,
                pending,
                failed_clips: Vec::new(),
                reason: Some("cancelled".into()),
            };
        }
        rounds += 1;

        // Submit the same scoped per-clip jobs the App submits. The channel is a
        // private sink: headless has no audio engine to rebuild snapshots, and
        // the job code ignores send failures.
        let snapshot = timeline.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let (tx, _rx) = mpsc::channel();
        let scope_cancel = Arc::new(AtomicBool::new(cancelled(cancel)));
        let handles =
            crate::pitch_clip::schedule_clip_pitch_jobs_scoped(&snapshot, &tx, scope_cancel);
        for handle in handles {
            let _ = handle.join();
        }

        pending.clear();
        for root in &selected {
            if crate::pitch_analysis::maybe_schedule_pitch_orig(timeline, root) {
                pending.push(root.clone());
            }
        }

        if !pending.is_empty() && rounds < MAX_ROUNDS {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    // A pending root whose clips can no longer produce a curve is a *failed*
    // clip, not an infinite wait: mirror the App's "unproducible" negative
    // memory so the barrier terminates with a truthful status.
    let mut failed_clips = Vec::new();
    if !pending.is_empty() {
        let tl = timeline.lock().unwrap_or_else(|e| e.into_inner());
        let fp = tl.frame_period_ms();
        for root in &pending {
            for clip in tl
                .clips
                .iter()
                .filter(|c| tl.resolve_root_track_id(&c.track_id).as_deref() == Some(root.as_str()))
            {
                if !crate::pitch_clip::clip_pitch_analysis_can_be_produced(&tl, clip, fp) {
                    failed_clips.push(clip.id.clone());
                }
            }
        }
    }

    let ready = pending.is_empty();
    let reason = if ready {
        None
    } else if failed_clips.is_empty() {
        Some("timeout".into())
    } else {
        Some("analysis_failed".into())
    };

    ReadyStatus {
        ready,
        pending,
        failed_clips,
        reason,
    }
}

/// True when at least one clip under `root` still needs a processor render
/// (which is the same predicate the App's wait barrier uses to gate readiness).
fn root_needs_pitch_analysis(tl: &TimelineState, root: &str) -> bool {
    tl.clips
        .iter()
        .filter(|c| tl.resolve_root_track_id(&c.track_id).as_deref() == Some(root))
        .any(|clip| crate::pitch_editing::does_clip_need_processor_render(tl, clip, clip.start_sec))
}

fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
}
