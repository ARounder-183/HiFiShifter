//! Typed, read-only reference-pitch planning.
//!
//! Given two root tracks and one frame-aligned time window, build an auditable
//! plan that copies a reference pitch curve either completely (`contour`) or
//! only its center while keeping the target's own shape (`center`). The plan
//! never touches the project; it returns the exact `write_curve` operations, a
//! per-run change summary, difference statistics and an audition hint.
//!
//! The same validated plan id is registered in the MCP session so
//! `hfs_compare_preview` can render a candidate group from it without writing
//! the project first.

use crate::draft::{self, Draft, Failure};
use crate::editor;
use crate::host::EditorHost;
use hifishifter_kernel::editor::params;
use hifishifter_kernel::state::TimelineState;
use hifishifter_mcp::{
    McpErrorCode, Operation, PlanReferencePitchRequest, ReferencePitchMatchMode,
};
use serde_json::{json, Value};

/// At 5 ms frames this is a 100 second window. Larger requests are rejected
/// with a structured limit error instead of allocating an unbounded curve.
pub const MAX_REFERENCE_PITCH_FRAMES: usize = 20_000;
/// The default acceptance tolerance (in cents) reported by a plan.
pub const DEFAULT_TOLERANCE_CENTS: f32 = 1.0;

/// A plan registered in the current MCP session for compare-preview.
#[derive(Debug, Clone)]
pub struct StoredReferencePitchPlan {
    pub plan_id: String,
    /// Revision the plan was derived from. A preview against another revision
    /// is rejected as stale.
    pub revision: String,
    pub operations: Vec<Operation>,
}

struct FrameInput<'a> {
    target_orig: &'a [f32],
    target_edit: &'a [f32],
    reference_orig: &'a [f32],
    reference_edit: &'a [f32],
}

#[derive(Debug, Clone)]
struct ComputedPlan {
    proposals: Vec<Option<f32>>,
    comparable: Vec<usize>,
    target_voiced: usize,
    reference_voiced: usize,
    center_runs: Vec<CenterRun>,
}

#[derive(Debug, Clone)]
struct CenterRun {
    start: usize,
    end: usize,
    reference_median_midi: f32,
    target_median_midi: f32,
    shift_cents: f32,
    compared_frames: usize,
}

fn median(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        Some((values[middle - 1] + values[middle]) / 2.0)
    } else {
        Some(values[middle])
    }
}

fn voiced(orig: &[f32], index: usize) -> bool {
    orig.get(index)
        .copied()
        .is_some_and(|value| value.is_finite() && value > 0.0)
}

fn voiced_frame(orig: &[f32], edit: &[f32], index: usize) -> bool {
    let value = effective(edit, orig, index);
    value.is_finite() && value > 0.0
}

fn effective(edit: &[f32], orig: &[f32], index: usize) -> f32 {
    let value = edit.get(index).copied().unwrap_or(0.0);
    if value == 0.0 && voiced(orig, index) {
        orig.get(index).copied().unwrap_or(0.0)
    } else {
        value
    }
}

fn percentile_summary(values: &mut [f32]) -> Value {
    if values.is_empty() {
        return json!({
            "frames": 0,
            "mean_abs_cents": 0.0,
            "median_abs_cents": 0.0,
            "max_abs_cents": 0.0
        });
    }
    let frames = values.len();
    let total: f64 = values.iter().map(|value| (*value as f64).abs()).sum();
    let max = values
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f32, f32::max);
    let mut absolute: Vec<f32> = values.iter().map(|value| value.abs()).collect();
    let median_absolute = median(&mut absolute).unwrap_or(0.0);
    json!({
        "frames": frames,
        "mean_abs_cents": total / frames as f64,
        "median_abs_cents": median_absolute,
        "max_abs_cents": max
    })
}

fn compute(value: &FrameInput<'_>, mode: ReferencePitchMatchMode) -> ComputedPlan {
    let frames = value.target_orig.len().min(value.target_edit.len());
    let frames = frames
        .min(value.reference_orig.len())
        .min(value.reference_edit.len());
    let mut proposals = vec![None; frames];
    let mut comparable = Vec::new();
    let mut target_voiced = 0usize;
    let mut reference_voiced = 0usize;
    let mut center_runs = Vec::new();

    for index in 0..frames {
        let t_voiced = voiced_frame(value.target_orig, value.target_edit, index);
        let r_voiced = voiced_frame(value.reference_orig, value.reference_edit, index);
        if t_voiced {
            target_voiced += 1;
        }
        if r_voiced {
            reference_voiced += 1;
        }
        if t_voiced && r_voiced {
            comparable.push(index);
        }
    }

    match mode {
        ReferencePitchMatchMode::Contour => {
            for &index in &comparable {
                proposals[index] =
                    Some(effective(value.reference_edit, value.reference_orig, index));
            }
        }
        ReferencePitchMatchMode::Center => {
            let mut start = 0usize;
            while start < frames {
                if !voiced_frame(value.target_orig, value.target_edit, start) {
                    start += 1;
                    continue;
                }
                let mut end = start + 1;
                while end < frames && voiced_frame(value.target_orig, value.target_edit, end) {
                    end += 1;
                }
                let mut target_pitch = Vec::new();
                let mut reference_pitch = Vec::new();
                for index in start..end {
                    target_pitch.push(effective(value.target_edit, value.target_orig, index));
                    if voiced_frame(value.reference_orig, value.reference_edit, index) {
                        reference_pitch.push(effective(
                            value.reference_edit,
                            value.reference_orig,
                            index,
                        ));
                    }
                }
                if let (Some(target_center), Some(reference_center)) =
                    (median(&mut target_pitch), median(&mut reference_pitch))
                {
                    let shift = reference_center - target_center;
                    if shift.is_finite() {
                        for (offset, slot) in proposals[start..end].iter_mut().enumerate() {
                            let index = start + offset;
                            *slot = Some(
                                effective(value.target_edit, value.target_orig, index) + shift,
                            );
                        }
                        center_runs.push(CenterRun {
                            start,
                            end,
                            reference_median_midi: reference_center,
                            target_median_midi: target_center,
                            shift_cents: shift * 100.0,
                            compared_frames: reference_pitch.len(),
                        });
                    }
                }
                start = end;
            }
        }
    }

    ComputedPlan {
        proposals,
        comparable,
        target_voiced,
        reference_voiced,
        center_runs,
    }
}

fn build_plan(
    request: &PlanReferencePitchRequest,
    revision: &str,
    frame_period_ms: f64,
    start_frame: u32,
    frame_count: usize,
    input: &FrameInput<'_>,
) -> Result<(Value, Vec<Operation>, StoredReferencePitchPlan), Failure> {
    let tolerance = request.tolerance_cents.unwrap_or(DEFAULT_TOLERANCE_CENTS);
    if !tolerance.is_finite() || !(0.0..=1200.0).contains(&tolerance) {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "tolerance_cents must be finite and in [0, 1200]",
        )
        .with_details(json!({
            "reason": "reference_pitch_tolerance_out_of_range",
            "tolerance_cents": tolerance,
            "min": 0.0,
            "max": 1200.0
        })));
    }

    let computed = compute(input, request.mode);
    if computed.comparable.is_empty() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "target and reference share no voiced pitch frames in this window",
        )
        .with_details(json!({
            "reason": "reference_pitch_no_overlapping_voiced_frames",
            "target_voiced_frames": computed.target_voiced,
            "reference_voiced_frames": computed.reference_voiced,
            "window_frame_count": frame_count
        })));
    }
    for (index, proposal) in computed.proposals.iter().enumerate() {
        if let Some(value) = proposal {
            if !value.is_finite() || *value < 1.0 || *value > 127.0 {
                return Err(Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    "reference pitch plan would write a value outside the pitch range [1, 127]",
                )
                .with_details(json!({
                    "reason": "reference_pitch_value_out_of_range",
                    "frame": start_frame + index as u32,
                    "value_midi": value
                })));
            }
        }
    }

    let mut changed_mask = vec![false; frame_count];
    let mut changed = 0usize;
    let mut before_abs = Vec::with_capacity(computed.comparable.len());
    let mut after_abs = Vec::with_capacity(computed.comparable.len());
    let mut within_before = 0usize;
    let mut within_after = 0usize;

    for (index, changed_slot) in changed_mask.iter_mut().enumerate() {
        let current = effective(input.target_edit, input.target_orig, index);
        if let Some(proposal) = computed.proposals.get(index).and_then(|value| *value) {
            if (proposal - current).abs() > 1e-4 {
                *changed_slot = true;
                changed += 1;
            }
        }
    }
    for &index in &computed.comparable {
        let reference = effective(input.reference_edit, input.reference_orig, index);
        let before = (effective(input.target_edit, input.target_orig, index) - reference) * 100.0;
        let after_value = computed.proposals[index]
            .unwrap_or_else(|| effective(input.target_edit, input.target_orig, index));
        let after = (after_value - reference) * 100.0;
        before_abs.push(before);
        after_abs.push(after);
        if before.abs() <= tolerance {
            within_before += 1;
        }
        if after.abs() <= tolerance {
            within_after += 1;
        }
    }

    let mut operations: Vec<Operation> = Vec::new();
    let mut index = 0usize;
    let mut segment_json = Vec::new();
    while index < frame_count {
        if !changed_mask[index] {
            index += 1;
            continue;
        }
        let start = index;
        while index < frame_count && changed_mask[index] {
            index += 1;
        }
        let end = index;
        let mut values = Vec::with_capacity(end - start);
        for position in start..end {
            let proposal = computed.proposals[position]
                .unwrap_or_else(|| effective(input.target_edit, input.target_orig, position));
            values.push(proposal);
        }
        let min_value = values.iter().copied().fold(f32::INFINITY, f32::min);
        let max_value = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        operations.push(Operation::WriteCurve {
            track_id: request.target_track_id.clone(),
            param: "pitch".to_string(),
            start_frame: start_frame + start as u32,
            values,
        });
        let first = computed.proposals[start].unwrap_or(0.0);
        let last = computed.proposals[end - 1].unwrap_or(0.0);
        segment_json.push(json!({
            "start_frame": start_frame + start as u32,
            "end_frame": start_frame + end as u32,
            "frame_count": end - start,
            "start_sec": (start_frame as f64 + start as f64) * frame_period_ms / 1000.0,
            "end_sec": (start_frame as f64 + end as f64) * frame_period_ms / 1000.0,
            "first_value_midi": first,
            "last_value_midi": last,
            "min_value_midi": min_value,
            "max_value_midi": max_value,
            "delta_from_previous_cents": (first - effective(input.target_edit, input.target_orig, start)) * 100.0
        }));
    }

    let referenced = serde_json::to_string(&operations).unwrap_or_default();
    let plan_hash = blake3::hash(
        format!(
            "hifs-reference-pitch-plan-v1|{revision}|{}|{}|{}|{}|{:?}|{}",
            request.target_track_id,
            request.reference_track_id,
            start_frame,
            frame_count,
            request.mode,
            referenced
        )
        .as_bytes(),
    )
    .to_hex()
    .to_string();
    let plan_id = format!("plan-refpitch-{plan_hash}");

    let mut before_for_summary = before_abs.clone();
    let mut after_for_summary = after_abs.clone();
    let target_voiced = computed.target_voiced;
    let reference_voiced = computed.reference_voiced;
    let comparable_frames = computed.comparable.len();
    let unchanged_frames = frame_count.saturating_sub(changed);
    let center_shift = computed
        .center_runs
        .iter()
        .map(|run| {
            json!({
                "start_frame": start_frame + run.start as u32,
                "end_frame": start_frame + run.end as u32,
                "frame_count": run.end - run.start,
                "compared_frames": run.compared_frames,
                "target_median_midi": run.target_median_midi,
                "reference_median_midi": run.reference_median_midi,
                "shift_cents": run.shift_cents
            })
        })
        .collect::<Vec<_>>();

    let aligned_start_sec = start_frame as f64 * frame_period_ms / 1000.0;
    let aligned_end_sec = (start_frame as f64 + frame_count as f64) * frame_period_ms / 1000.0;
    let value = json!({
        "ok": true,
        "schema": hifishifter_mcp::REFERENCE_PITCH_PLAN_SCHEMA,
        "plan_id": plan_id,
        "plan_kind": "reference_pitch",
        "revision": revision,
        "target_track_id": request.target_track_id,
        "reference_track_id": request.reference_track_id,
        "mode": request.mode,
        "frame_period_ms": frame_period_ms,
        "window": {
            "requested_start_sec": request.start_sec,
            "requested_end_sec": request.end_sec,
            "start_frame": start_frame,
            "end_frame": start_frame + frame_count as u32,
            "frame_count": frame_count,
            "aligned_start_sec": aligned_start_sec,
            "aligned_end_sec": aligned_end_sec
        },
        "tolerance_cents": tolerance,
        "stats": {
            "target_voiced_frames": target_voiced,
            "reference_voiced_frames": reference_voiced,
            "comparable_voiced_frames": comparable_frames,
            "changed_frames": changed,
            "unchanged_frames": unchanged_frames,
            "skipped_reference_unvoiced_frames": target_voiced.saturating_sub(comparable_frames),
            "skipped_target_unvoiced_frames": reference_voiced.saturating_sub(comparable_frames),
            "within_tolerance_before": within_before,
            "within_tolerance_after": within_after,
            "difference_before": percentile_summary(&mut before_for_summary),
            "difference_after": percentile_summary(&mut after_for_summary)
        },
        "center_shifts": center_shift,
        "segments": segment_json,
        "operations": operations,
        "unchanged_scope": {
            "outside_window_frames": true,
            "other_params": true,
            "other_root_tracks": true,
            "reference_track": true,
            "source_media": true
        },
        "acceptance": {
            "mode": request.mode,
            "tolerance_cents": tolerance,
            "checks": [
                "all comparable voiced frames are within tolerance after applying operations",
                "frames outside the window and all other parameters are unchanged",
                "the reference track, other root tracks and source media are unchanged"
            ]
        },
        "audition": {
            "window_sec": [request.start_sec, request.end_sec],
            "same_snapshot_revision": revision,
            "reference_group": { "group_id": "reference", "track_ids": [request.reference_track_id] },
            "existing_group": { "group_id": "existing", "track_ids": [request.target_track_id] },
            "candidate_group": { "group_id": "candidate", "plan_id": plan_id, "track_ids": [request.target_track_id] },
            "note": "Call hfs_compare_preview with these three groups and a workspace to write local WAVs; never treat a preview path as proof that audio was heard."
        }
    });

    let stored = StoredReferencePitchPlan {
        plan_id: plan_id.clone(),
        revision: revision.to_string(),
        operations: operations.clone(),
    };
    Ok((value, operations, stored))
}

/// Execute one `hfs_plan_reference_pitch` request.
pub fn execute(
    host: &dyn EditorHost,
    request: PlanReferencePitchRequest,
) -> Result<Value, Failure> {
    if !request.start_sec.is_finite()
        || !request.end_sec.is_finite()
        || request.start_sec < 0.0
        || request.end_sec > 86_400.0
    {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "start_sec and end_sec must be finite and in [0, 86400]",
        ));
    }
    if request.end_sec <= request.start_sec {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "end_sec must exceed start_sec",
        ));
    }
    if request.target_track_id == request.reference_track_id {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "target_track_id and reference_track_id must differ",
        )
        .with_details(json!({ "reason": "reference_pitch_same_track" })));
    }

    let control = host.control();
    let (snapshot, revision) = editor::snapshot_and_stamp(host, &control.instance_id);
    if let Some(expected) = &request.expected_revision {
        if expected != &revision {
            return Err(Failure::new(
                McpErrorCode::RevisionConflict.as_str(),
                "The project changed. Read current context and retry with a new idempotency key.",
            )
            .with_details(json!({
                "reason": "revision_conflict",
                "expected_revision": expected,
                "current_revision": revision
            })));
        }
    }

    for (label, id) in [
        ("target_track_id", &request.target_track_id),
        ("reference_track_id", &request.reference_track_id),
    ] {
        if !snapshot.tracks.iter().any(|track| &track.id == id) {
            return Err(Failure::new(
                McpErrorCode::TrackNotFound.as_str(),
                format!("{label} '{id}' was not found"),
            )
            .with_details(json!({ "field": label, "track_id": id })));
        }
        if snapshot.resolve_root_track_id(id).as_deref() != Some(id.as_str()) {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                format!("{label} must be a root track"),
            )
            .with_details(json!({
                "field": label,
                "track_id": id,
                "reason": "reference_pitch_non_root_track"
            })));
        }
        let compose_enabled = snapshot
            .tracks
            .iter()
            .find(|track| &track.id == id)
            .is_some_and(|track| track.compose_enabled);
        if !compose_enabled {
            return Err(Failure::new(
                McpErrorCode::ParamDisabled.as_str(),
                format!("{label} does not have compose enabled"),
            )
            .with_details(json!({
                "field": label,
                "track_id": id,
                "reason": "compose_disabled",
                "next_action": "Enable compose_enabled on the root track before reading its pitch curve"
            })));
        }
    }

    let frame_period_ms = snapshot.frame_period_ms();
    let frame_period_sec = frame_period_ms / 1000.0;
    let start_frame = (request.start_sec / frame_period_sec).floor();
    let end_frame = (request.end_sec / frame_period_sec).ceil();
    if !start_frame.is_finite() || !end_frame.is_finite() || end_frame <= start_frame {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "window does not cover at least one parameter frame",
        ));
    }
    let start_frame = start_frame as u32;
    let end_frame = end_frame as u32;
    let frame_count = end_frame.saturating_sub(start_frame) as usize;
    if frame_count == 0 {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "window does not cover at least one parameter frame",
        ));
    }
    if frame_count > MAX_REFERENCE_PITCH_FRAMES {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            "reference pitch window exceeds the per-plan frame budget",
        )
        .with_details(json!({
            "reason": "reference_pitch_window_frame_budget",
            "requested_frames": frame_count,
            "limit_frames": MAX_REFERENCE_PITCH_FRAMES
        })));
    }
    let frame_count_u32 = frame_count as u32;

    let target_payload = params::get_param_frames(
        &Draft::new(snapshot.clone()),
        request.target_track_id.clone(),
        "pitch".to_string(),
        start_frame,
        frame_count_u32,
        None,
        Some(false),
        Some(true),
    );
    let reference_payload = params::get_param_frames(
        &Draft::new(snapshot.clone()),
        request.reference_track_id.clone(),
        "pitch".to_string(),
        start_frame,
        frame_count_u32,
        None,
        Some(false),
        Some(true),
    );
    for (label, payload) in [
        ("target", &target_payload),
        ("reference", &reference_payload),
    ] {
        if !payload.ok {
            return Err(Failure::new(
                McpErrorCode::PitchUnavailable.as_str(),
                format!("cannot read {label} pitch curve"),
            )
            .with_details(json!({ "field": label })));
        }
        if payload.analysis_pending == Some(true) {
            return Err(Failure::new(
                McpErrorCode::AnalysisPending.as_str(),
                format!("{label} pitch analysis is pending"),
            )
            .with_details(json!({
                "field": label,
                "next_action": "Call hfs_wait_ready with target=pitch-analysis and retry"
            })));
        }
        if payload.orig.len() < frame_count || payload.edit.len() < frame_count {
            return Err(Failure::new(
                McpErrorCode::PitchUnavailable.as_str(),
                format!("{label} pitch curve returned fewer frames than requested"),
            )
            .with_details(json!({
                "field": label,
                "requested_frames": frame_count,
                "returned_orig_frames": payload.orig.len(),
                "returned_edit_frames": payload.edit.len()
            })));
        }
    }

    let input = FrameInput {
        target_orig: &target_payload.orig[..frame_count],
        target_edit: &target_payload.edit[..frame_count],
        reference_orig: &reference_payload.orig[..frame_count],
        reference_edit: &reference_payload.edit[..frame_count],
    };
    let (value, _operations, stored) = build_plan(
        &request,
        &revision,
        frame_period_ms,
        start_frame,
        frame_count,
        &input,
    )?;

    {
        let session = host.session();
        let mut registry = session
            .voicebank
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        registry
            .reference_pitch_plans
            .insert(stored.plan_id.clone(), stored);
    }
    Ok(value)
}

/// Return the projected timeline for a stored reference-pitch plan, if the id
/// names one. Returns Ok(None) when the id is not a reference plan so callers
/// can fall back to the syllable/arrangement plan registry.
pub fn timeline_for_plan_if_present(
    host: &dyn EditorHost,
    snapshot: &TimelineState,
    revision: &str,
    plan_id: &str,
) -> Result<Option<TimelineState>, Failure> {
    let stored = {
        let session = host.session();
        let registry = session
            .voicebank
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        registry.reference_pitch_plans.get(plan_id).cloned()
    };
    let Some(stored) = stored else {
        return Ok(None);
    };
    if stored.revision != revision {
        return Err(Failure::new(
            McpErrorCode::PlanStale.as_str(),
            "project changed since reference pitch planning",
        )
        .with_details(json!({
            "reason": "reference_pitch_plan_stale",
            "plan_id": plan_id,
            "planned_revision": stored.revision,
            "current_revision": revision
        })));
    }
    let applied = draft::apply(
        snapshot.clone(),
        &stored.operations,
        host.ui_settings().lock_param_lines,
        host,
    )?
    .0;
    Ok(Some(applied))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input<'a>(target: &'a [f32], reference: &'a [f32]) -> FrameInput<'a> {
        FrameInput {
            target_orig: target,
            target_edit: target,
            reference_orig: reference,
            reference_edit: reference,
        }
    }

    #[test]
    fn contour_copies_only_where_both_sides_are_voiced() {
        let target = [60.0, 60.0, 60.0, 0.0, 60.0];
        let reference = [62.0, 62.0, 62.0, 62.0, 0.0];
        let computed = compute(
            &input(&target, &reference),
            ReferencePitchMatchMode::Contour,
        );
        assert_eq!(computed.comparable, vec![0, 1, 2]);
        assert_eq!(computed.proposals[0], Some(62.0));
        assert_eq!(computed.proposals[3], None);
        assert_eq!(computed.proposals[4], None);
    }

    #[test]
    fn center_keeps_the_target_shape_instead_of_copying_the_curve() {
        let target = [60.0, 62.0, 64.0, 0.0];
        let reference = [58.0, 56.0, 54.0, 0.0];
        let computed = compute(&input(&target, &reference), ReferencePitchMatchMode::Center);
        assert_eq!(computed.proposals[0], Some(54.0));
        assert_eq!(computed.proposals[1], Some(56.0));
        assert_eq!(computed.proposals[2], Some(58.0));
        assert_eq!(computed.proposals[3], None);
        assert_eq!(computed.center_runs.len(), 1);
        assert!((computed.center_runs[0].shift_cents + 600.0).abs() < 1e-3);
    }

    #[test]
    fn median_handles_even_lengths() {
        let mut values = [1.0, 4.0, 2.0, 3.0];
        assert_eq!(median(&mut values), Some(2.5));
    }

    #[test]
    fn execute_returns_operations_and_registers_a_preview_plan() {
        use crate::document::DocumentRuntime;
        use crate::host::EditorHost;
        use hifishifter_kernel::state::TrackParamsState;

        let state = DocumentRuntime::default();
        let (target, reference) = {
            let mut tl = state.timeline().lock().unwrap();
            tl.project_sec = 2.0;
            let target = tl.add_track(Some("Target".into()), None, None);
            let reference = tl.add_track(Some("Reference".into()), None, None);
            tl.set_track_state(&target, None, None, None, Some(true), None, None, None);
            tl.set_track_state(&reference, None, None, None, Some(true), None, None, None);
            let mut target_params = TrackParamsState::default();
            target_params.pitch_orig = (0..100)
                .map(|index| if index < 50 { 60.0 } else { 0.0 })
                .collect();
            target_params.pitch_edit = target_params.pitch_orig.clone();
            let mut reference_params = TrackParamsState::default();
            reference_params.pitch_orig = (0..100)
                .map(|index| if index < 50 { 62.0 } else { 0.0 })
                .collect();
            reference_params.pitch_edit = reference_params.pitch_orig.clone();
            tl.params_by_root_track
                .insert(target.clone(), target_params);
            tl.params_by_root_track
                .insert(reference.clone(), reference_params);
            (target, reference)
        };
        let request: PlanReferencePitchRequest = serde_json::from_value(json!({
            "target_track_id": target,
            "reference_track_id": reference,
            "start_sec": 0.0,
            "end_sec": 0.5,
            "mode": "contour"
        }))
        .unwrap();
        let plan = execute(&state, request).unwrap();
        assert_eq!(plan["ok"], true);
        assert_eq!(plan["schema"], "hifs-reference-pitch-plan/1");
        assert_eq!(plan["stats"]["comparable_voiced_frames"], 50);
        assert_eq!(plan["stats"]["changed_frames"], 50);
        assert_eq!(plan["operations"][0]["kind"], "write_curve");
        assert_eq!(plan["operations"][0]["track_id"], target);
        assert_eq!(plan["operations"][0]["values"][0], 62.0);
        let plan_id = plan["plan_id"].as_str().unwrap();
        assert!(plan_id.starts_with("plan-refpitch-"));
        let preview = timeline_for_plan_if_present(
            &state,
            &state.timeline().lock().unwrap().clone(),
            plan["revision"].as_str().unwrap(),
            plan_id,
        )
        .unwrap()
        .unwrap();
        let params = preview.params_by_root_track.get(&target).unwrap();
        assert_eq!(params.pitch_edit[0], 62.0);
        assert_eq!(params.pitch_edit[49], 62.0);
        assert_eq!(params.pitch_edit[50], 0.0);

        let dir = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(dir.path()).unwrap();
        state
            .control()
            .set_permissions(crate::control::McpPermissions {
                file_roots: vec![root],
                ..Default::default()
            });
        let compare: hifishifter_mcp::ComparePreviewRequest = serde_json::from_value(json!({
            "start_sec": 0.0,
            "end_sec": 0.2,
            "sample_rate": 8000,
            "groups": [
                { "group_id": "reference", "track_ids": [reference] },
                { "group_id": "candidate", "plan_id": plan_id, "track_ids": [target] }
            ],
            "workspace": { "directory": dir.path().to_string_lossy() }
        }))
        .unwrap();
        let compared = crate::voicebank::execute_compare_preview(&state, compare, None).unwrap();
        assert_eq!(compared["ok"], true);
        let versions = compared["audition_packet"]["versions"].as_array().unwrap();
        assert_eq!(versions.len(), 2);
        assert_eq!(versions[1]["role"], "candidate");
        assert_eq!(versions[1]["plan_id"], plan_id);
    }
}
