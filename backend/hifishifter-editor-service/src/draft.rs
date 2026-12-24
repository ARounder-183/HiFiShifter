//! App-side adapter for the shared `hfs_edit` planner.
//!
//! The pure validation/planning code lives in `hifishifter-mcp-edit` and is shared
//! with the plug-in Hub. This module only supplies the App's host services
//! (silence analysis and fake-stereo scanning) and re-exports the planner API so
//! existing `super::draft::*` call sites keep working unchanged.

pub use hifishifter_mcp_edit::draft::{
    finite, parameter, rate_receipt, Draft, EditSurface, Failure,
};

use crate::host::EditorHost;
use hifishifter_kernel::state::TimelineState;
use hifishifter_mcp::Operation;
use serde_json::{json, Value};

struct AppEditSurface<'a> {
    state: &'a dyn EditorHost,
}

impl EditSurface for AppEditSurface<'_> {
    fn silence_detect_options(&self) -> Option<hifishifter_kernel::config::SilenceDetectSettings> {
        Some(
            self.state
                .ui_settings()
                .silence_detect_options
                .clone(),
        )
    }

    fn analyze_clips_silence(
        &self,
        timeline: &TimelineState,
        clip_ids: &[String],
        options: &hifishifter_kernel::models::SilenceDetectOptionsPayload,
    ) -> Option<Vec<hifishifter_kernel::models::ClipSilenceReportPayload>> {
        Some(hifishifter_kernel::silence_detect::analyze_clips_for_timeline(
            timeline, clip_ids, options,
        ))
    }

    fn scan_fake_stereo(
        &self,
        timeline: &mut TimelineState,
        clip_ids: Option<&[String]>,
        is_dry_run: bool,
    ) -> Option<std::result::Result<Value, Failure>> {
        Some(scan_fake_stereo(timeline, clip_ids, is_dry_run))
    }
}

/// Fake-stereo scan on a disposable draft. `dry_run` (the default) only reports.
fn scan_fake_stereo(
    timeline: &mut TimelineState,
    clip_ids: Option<&[String]>,
    is_dry_run: bool,
) -> Result<Value, Failure> {
    let snapshot = timeline.clone();
    let policy = crate::config::channel_import_policy().for_explicit_scan();
    let filter: Option<std::collections::HashSet<String>> =
        clip_ids.map(|ids| ids.iter().cloned().collect());
    let selection = hifishifter_kernel::channel_scan::collect_targets(
        &snapshot,
        filter.as_ref(),
        &policy,
        true,
        false,
    );
    let scanned = selection.targets.len();
    let planned = hifishifter_kernel::channel_scan::plan(selection.targets, &policy, true);
    let entries: Vec<Value> = planned
        .iter()
        .map(|item| {
            let will_change_mode = snapshot
                .clips
                .iter()
                .find(|clip| clip.id == item.target.clip_id)
                .map(|clip| {
                    if clip.takes.is_empty() {
                        let take = crate::state::ClipTake::from_clip(clip);
                        crate::channel_policy::resolution_changes_mode(&take, item.resolution)
                    } else {
                        clip.takes
                            .iter()
                            .find(|take| take.id == item.target.take_id)
                            .map(|take| {
                                crate::channel_policy::resolution_changes_mode(
                                    take,
                                    item.resolution,
                                )
                            })
                            .unwrap_or(false)
                    }
                })
                .unwrap_or(false);
            json!({
                "clip_id": item.target.clip_id,
                "take_id": item.target.take_id,
                "name": item.target.name,
                "outcome": item.outcome.as_str(),
                "will_change_mode": will_change_mode,
            })
        })
        .collect();
    let applied = if is_dry_run {
        Vec::new()
    } else {
        let mut applied = Vec::new();
        for item in &planned {
            let Some(clip) = timeline
                .clips
                .iter_mut()
                .find(|clip| clip.id == item.target.clip_id)
            else {
                continue;
            };
            if clip.takes.is_empty() {
                clip.sync_take_from_flat();
            }
            let is_active = clip.active_take_id.as_deref() == Some(item.target.take_id.as_str());
            let Some(take) = clip
                .takes
                .iter_mut()
                .find(|take| take.id == item.target.take_id)
            else {
                continue;
            };
            let result = crate::channel_policy::apply_resolution(take, item.resolution);
            if result.mode_changed {
                applied.push(json!({
                    "clip_id": item.target.clip_id,
                    "take_id": item.target.take_id,
                    "channel_mode": item.resolution.mode,
                }));
            }
            if is_active {
                let materialized = clip
                    .takes
                    .iter()
                    .find(|take| take.id == item.target.take_id)
                    .cloned();
                if let Some(take) = materialized {
                    take.apply_to_clip(clip);
                }
            }
        }
        applied
    };
    Ok(json!({
        "kind": "scan_fake_stereo",
        "scanned": scanned,
        "dry_run": is_dry_run,
        "entries": entries,
        "applied": applied,
    }))
}

#[cfg(test)]
#[path = "draft_app_tests.rs"]
mod tests;

pub fn apply(
    timeline: TimelineState,
    operations: &[Operation],
    move_linked: bool,
    state: &dyn EditorHost,
) -> Result<(TimelineState, Value, Vec<Value>, Vec<Value>), Failure> {
    hifishifter_mcp_edit::draft::apply(timeline, operations, move_linked, &AppEditSurface { state })
}
