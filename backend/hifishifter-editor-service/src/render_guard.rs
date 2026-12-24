//! Shared render preflight and structured output warnings.

use crate::draft::Failure;
use hifishifter_kernel::mixdown::PitchEditApplicationReport;
use hifishifter_kernel::state::TimelineState;
use hifishifter_mcp::McpErrorCode;
use serde_json::{json, Value};

/// Refuse to render when any audible clip still needs processor output that
/// has not been produced. The same `render_readiness` projection powers
/// wait-ready and validate.
pub fn require_render_ready(
    timeline: &TimelineState,
    window: Option<(f64, f64)>,
) -> Result<(), Failure> {
    let readiness =
        hifishifter_kernel::clip_render::render_readiness(timeline, None, None, window);
    if readiness.ready {
        return Ok(());
    }
    let mut details = serde_json::to_value(&readiness).unwrap_or_else(|_| json!({}));
    if let Some(object) = details.as_object_mut() {
        object.insert(
            "remedies".to_string(),
            json!([{
                "kind": "wait_ready",
                "summary": "Wait for clip rendering, then retry the same render.",
                "command": "hifs wait-ready --target clip-render --timeout 30000",
            }]),
        );
        object.insert(
            "next_action".to_string(),
            json!("Call hfs_wait_ready with targets [\"clip_render\"] (or `hifs wait-ready --target clip-render`) and retry after ready=true."),
        );
    }
    Err(Failure::new(
        McpErrorCode::RenderNotReady.as_str(),
        "pitch processing is required but one or more clips are not render-ready; no output was written",
    )
    .with_details(details))
}

/// Structured warning entries shared by export, preview and compare results.
pub fn output_warnings(
    report: &PitchEditApplicationReport,
    peak_linear: f64,
    clipped_samples: u64,
) -> Vec<Value> {
    let mut warnings = Vec::new();
    if clipped_samples > 0 {
        warnings.push(json!({
            "code": "OUTPUT_CLIPPED",
            "severity": "warning",
            "details": {
                "clipped_samples": clipped_samples,
                "peak_dbfs": if peak_linear > 0.0 { Some(20.0 * peak_linear.log10()) } else { None },
            }
        }));
    }
    if report.requested == false && report.status == "bypassed" {
        warnings.push(json!({
            "code": "PITCH_EDIT_BYPASSED_BY_REQUEST",
            "severity": "warning",
            "details": {
                "reason": "apply_pitch_edit=false",
                "unprocessed_clip_count": report.unprocessed.len(),
            }
        }));
    }
    warnings
}

/// Structured warning for the legacy preview flag, replacing bare strings.
pub fn warning(code: &str, details: Value) -> Value {
    json!({ "code": code, "severity": "warning", "details": details })
}
