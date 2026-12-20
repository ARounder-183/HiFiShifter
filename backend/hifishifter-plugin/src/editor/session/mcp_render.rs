//! MCP render/export snapshot capture (plug-in surface).
//!
//! The snapshot is frozen on the actor thread (the same place as the UI export
//! input assembly) and handed to a worker through `crate::mcp::render`, so a
//! long preview/export never blocks the actor or the host UI/audio threads.

use super::*;
use crate::render::input::RenderInput;

/// Freeze the render input for the current session. Mirrors the input assembly
/// of `commands::export_audio_to_file`.
pub(crate) fn capture_render_input(session: &EditorSession) -> Result<RenderInput, String> {
    if session.is_capture() {
        let owner = session.capture_owner().ok_or("the Capture host is gone")?;
        let (_, _, _, input) = owner
            .capture_render_input(true)?
            .ok_or("the editor session is still loading; try again in a moment")?;
        Ok(input)
    } else {
        let document = session.document().ok_or("the ARA document is closed")?;
        let owner = document
            .renderer_owners()
            .into_iter()
            .next()
            .ok_or("no ARA instance is bound to this document yet")?;
        let edits = document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .clone();
        // The MCP surface always renders from the kernel timeline (it needs a
        // timeline for track filtering and preview metrics), so request the
        // kernel path explicitly instead of the plain-region fast path.
        Ok(owner.ara_render_input(&document, &edits, true)?.1)
    }
}

/// Local source paths referenced by the timeline. They are never valid MCP
/// output targets (the same rule as the App's `ensure_not_protected`).
pub(crate) fn protected_source_paths(session: &EditorSession) -> Vec<String> {
    let timeline = session
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clone();
    let mut out = Vec::new();
    for clip in &timeline.clips {
        if let Some(path) = clip.source_path.as_deref() {
            if !path.trim().is_empty() {
                out.push(path.to_owned());
            }
        }
        for take in &clip.takes {
            if let Some(path) = take.source_path.as_deref() {
                if !path.trim().is_empty() {
                    out.push(path.to_owned());
                }
            }
        }
        if let Some(take) = &clip.midi_take {
            if !take.source_path.trim().is_empty() {
                out.push(take.source_path.clone());
            }
        }
    }
    out
}
