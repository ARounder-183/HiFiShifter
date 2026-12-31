//! Validate on an isolated timeline, then commit with compare-and-swap under the live timeline lock.
use hifishifter_kernel::{
    config::SilenceDetectSettings,
    editor::{params, ParamHost},
    models::{ClipSilenceReportPayload, SilenceDetectOptionsPayload},
    state::*,
};
use hifishifter_mcp_contract::{
    CurveAnchor, CurveSegmentShape, CurveTransform, MidiEditOpSpec, Operation, Remedy, TrackPatch,
    MIDI_MAX_EXPRESSION_BYTES_PER_EDIT, MIDI_MAX_NAME_BYTES, MIDI_MAX_OPS_PER_EDIT,
    PLAYBACK_RATE_MAX, PLAYBACK_RATE_MIN,
};
use serde_json::{json, Value};
use std::{collections::HashMap, path::Path, sync::Mutex};

#[derive(Debug)]
pub struct Failure {
    pub code: &'static str,
    pub message: String,
    pub details: Option<serde_json::Value>,
}
impl Failure {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: None,
        }
    }
    pub fn with_details(mut self, details: serde_json::Value) -> Self {
        // Keep builders composable: a later `with_reason` / `with_remedies`
        // must not erase context that an earlier validator already attached.
        match (&mut self.details, details) {
            (Some(Value::Object(existing)), Value::Object(extra)) => {
                existing.extend(extra);
            }
            (_, details) => self.details = Some(details),
        }
        self
    }
    /// Attach the stable, machine-readable reason for this failure.
    pub fn with_reason(self, reason: impl Into<String>) -> Self {
        self.with_details(json!({ "reason": reason.into() }))
    }
    /// Attach the complete remedy list. An empty vector is still serialized as
    /// an explicit array so callers never have to distinguish absent from none.
    pub fn with_remedies(self, remedies: Vec<Remedy>) -> Self {
        self.with_details(json!({ "remedies": remedies }))
    }
    pub fn with_remedy(self, remedy: Remedy) -> Self {
        self.with_remedies(vec![remedy])
    }
    /// Fill the original-request index into pure insertion remedies. This is
    /// context the validator that discovered the problem cannot know.
    pub fn with_operation_index(mut self, index: usize) -> Self {
        if let Some(Value::Object(details)) = &mut self.details {
            if let Some(remedies) = details.get_mut("remedies").and_then(Value::as_array_mut) {
                for remedy in remedies {
                    let is_insertion = remedy.get("kind").and_then(Value::as_str)
                        == Some("insert_operations_before");
                    if is_insertion && remedy.get("operation_index").is_none_or(Value::is_null) {
                        remedy["operation_index"] = json!(index);
                    }
                }
            }
        }
        self
    }
    pub fn value(&self) -> Value {
        let mut value = json!({"ok":false,"code":self.code,"message":self.message});
        if let Some(details) = &self.details {
            let mut details = details.clone();
            if let Value::Object(map) = &mut details {
                if map.get("reason").and_then(Value::as_str).is_none() {
                    map.insert("reason".into(), json!(failure_reason(self.code)));
                }
                if !map.contains_key("remedies") {
                    map.insert(
                        "remedies".into(),
                        json!(default_failure_remedies(self.code)),
                    );
                }
            }
            value["details"] = details;
        } else {
            let mut details = json!({});
            details["reason"] = json!(failure_reason(self.code));
            details["remedies"] = json!(default_failure_remedies(self.code));
            value["details"] = details;
        }
        value
    }
}

/// Stable fallback reason for failure codes whose every instance is the same
/// class of problem. Validators may always provide a more specific reason.
fn default_failure_reason(code: &str) -> Option<&'static str> {
    match code {
        "MCP_PATH_NOT_ALLOWED" => Some("path_not_allowed"),
        "MCP_OVERWRITE_DENIED" => Some("overwrite_denied"),
        "PARAM_NOT_SUPPORTED" => Some("param_not_supported"),
        _ => None,
    }
}

/// Every serialized failure carries a non-empty `details.reason`: a validator's
/// specific reason wins, then the code-level default, then the lowercased code.
/// A future code that forgets its own reason still produces a stable value.
fn failure_reason(code: &str) -> String {
    default_failure_reason(code)
        .map(str::to_owned)
        .unwrap_or_else(|| code.to_ascii_lowercase())
}

/// Generic next step for failures raised outside the edit planner. The
/// specific validator still attaches its own context; this only guarantees
/// that every serialized failure carries an explicit remedy array.
fn default_failure_remedies(code: &str) -> Vec<Remedy> {
    match code {
        "MCP_PATH_NOT_ALLOWED" => vec![Remedy::ask_user(
            "path.ask-user.authorize-root",
            "Choose an absolute path inside an authorized root, or ask the user to authorize this folder.",
        )],
        "MCP_OVERWRITE_DENIED" => vec![Remedy::ask_user(
            "output.ask-user.overwrite-or-new-path",
            "Choose a new output path, or ask the user to explicitly allow overwriting this file.",
        )],
        _ => Vec::new(),
    }
}
type Result<T> = std::result::Result<T, Failure>;
fn invalid(message: impl Into<String>) -> Failure {
    Failure::new("INVALID_ARGUMENT", message)
}
pub fn finite(value: f64, min: f64, max: f64, field: &str) -> Result<()> {
    if value.is_finite() && value >= min && value <= max {
        Ok(())
    } else {
        Err(
            invalid(format!("{field} must be finite and in [{min}, {max}]")).with_details(json!({
                "reason": "value_out_of_range",
                "field": field,
                "value": if value.is_finite() { json!(value) } else { Value::Null },
                "min": min,
                "max": max,
            })),
        )
    }
}

fn validate_playback_rate(value: f64, field: &str) -> Result<f32> {
    if value.is_finite() && (PLAYBACK_RATE_MIN..=PLAYBACK_RATE_MAX).contains(&value) {
        return Ok(value as f32);
    }
    let requested = if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    };
    Err(Failure::new(
        "INVALID_ARGUMENT",
        format!(
            "{field} must be finite and in [{PLAYBACK_RATE_MIN}, {PLAYBACK_RATE_MAX}] \
             (the native clip playback_rate range); requested {value}; no value was written"
        ),
    )
    .with_details(json!({
        "field": field,
        "requested": requested,
        "actual": null,
        "min": PLAYBACK_RATE_MIN,
        "max": PLAYBACK_RATE_MAX,
        "effective_source": "kernel TimelineState::patch_clip_state / clip.playback_rate",
        "range_source": "hifishifter_mcp_contract::contract::PLAYBACK_RATE_MIN..PLAYBACK_RATE_MAX",
        "reason": "playback_rate_out_of_range",
        "suggestion": "choose a rate within the native range or select another source window/candidate"
    })))
}

/// One requested-vs-readback record for an explicit playback_rate write.
pub fn rate_receipt(requested: f32, clip: Option<&Clip>, clip_id: &str, track_id: &str) -> Value {
    let actual = clip.map(|clip| clip.playback_rate);
    let matches = actual.is_some_and(|actual| {
        actual.is_finite()
            && requested.is_finite()
            && (actual - requested).abs() <= requested.abs().max(1.0) * 2e-6
    });
    json!({
        "field": "clip.playback_rate",
        "clip_id": clip_id,
        "track_id": clip.map(|clip| clip.track_id.clone()).unwrap_or_else(|| track_id.to_owned()),
        "requested": requested,
        "actual": actual,
        "matches_request": matches,
        "effective_source": "readback from timeline clip after applying the edit batch",
        "source_window_sec": clip.map(|clip| [clip.source_start_sec, clip.source_end_sec]),
        "reason": if matches { "readback_match" } else { "kernel_clamped_or_missing" },
    })
}

pub struct Draft {
    pub timeline: Mutex<TimelineState>,
}
impl ParamHost for Draft {
    fn timeline(&self) -> &Mutex<TimelineState> {
        &self.timeline
    }
    fn checkpoint_timeline(&self, _: &TimelineState, _: HistoryOp) {}
    fn mark_dirty(&self) {}
    fn publish_timeline(&self, _: TimelineState) {}
}
impl Draft {
    pub fn new(timeline: TimelineState) -> Self {
        Self {
            timeline: Mutex::new(timeline),
        }
    }
}
fn lock(draft: &Draft) -> std::sync::MutexGuard<'_, TimelineState> {
    draft.timeline.lock().unwrap_or_else(|e| e.into_inner())
}
fn track(tl: &TimelineState, id: &str) -> Result<()> {
    if tl.tracks.iter().any(|t| t.id == id) {
        Ok(())
    } else {
        Err(Failure::new("TRACK_NOT_FOUND", id))
    }
}
fn clip(tl: &TimelineState, id: &str) -> Result<()> {
    if tl.clips.iter().any(|c| c.id == id) {
        Ok(())
    } else {
        Err(Failure::new("CLIP_NOT_FOUND", id))
    }
}
fn resolve(ids: &HashMap<String, String>, id: &str) -> String {
    ids.get(id).cloned().unwrap_or_else(|| id.into())
}
fn alias(ids: &mut HashMap<String, String>, name: &str, id: String) -> Result<()> {
    if name.is_empty() || name.len() > 128 || ids.contains_key(name) {
        return Err(invalid(
            "client_id must be nonempty and unique within the batch",
        ));
    }
    ids.insert(name.into(), id);
    Ok(())
}
fn check_reply(reply: Value) -> Result<()> {
    if reply["ok"] == true {
        Ok(())
    } else {
        Err(invalid(
            reply["error"].as_str().unwrap_or("parameter edit rejected"),
        ))
    }
}

/// Parameter availability is shared by discovery and every read/write path.
pub fn parameter(tl: &TimelineState, track_id: &str, param: &str, writing: bool) -> Result<Value> {
    parameter_at(tl, track_id, param, writing, None, None)
}

/// Same validator with optional operation position for remedy insertion hints.
fn parameter_at(
    tl: &TimelineState,
    track_id: &str,
    param: &str,
    writing: bool,
    operation_index: Option<usize>,
    aliases: Option<&HashMap<String, String>>,
) -> Result<Value> {
    track(tl, track_id)?;
    let root = tl
        .resolve_root_track_id(track_id)
        .ok_or_else(|| invalid("invalid track hierarchy"))?;
    let owner = tl
        .tracks
        .iter()
        .find(|t| t.id == root)
        .ok_or_else(|| invalid("missing root"))?;
    let mut descriptor = if param == "pitch" {
        json!({"id":"pitch","kind":"curve","unit":"midi","min":1.0,"max":127.0,"default":null})
    } else if let Some((prefix, min, max, unit)) = [
        ("child_pitch_offset_cents@", -2400.0, 2400.0, "cents"),
        ("child_pitch_offset_degrees@", -14.0, 14.0, "scale_steps"),
        ("child_formant_offset_cents@", -2400.0, 2400.0, "cents"),
    ]
    .into_iter()
    .find(|(prefix, _, _, _)| param.starts_with(prefix))
    {
        let child = &param[prefix.len()..];
        if child != track_id
            || !tl
                .tracks
                .iter()
                .any(|t| t.id == child && t.parent_id.is_some())
        {
            return Err(invalid("child offset must target its own child track"));
        }
        json!({"id":param,"kind":"curve","unit":unit,"min":min,"max":max,"default":0})
    } else {
        let kind = SynthPipelineKind::from_track_algo(&owner.pitch_analysis_algo);
        let p = hifishifter_kernel::renderer::all_param_descriptors(kind)
            .into_iter()
            .find(|p| p.id == param)
            .ok_or_else(|| {
                Failure::new("PARAM_NOT_SUPPORTED", param)
                    .with_details(json!({ "param": param, "track_id": track_id }))
                    .with_reason("param_not_supported")
                    .with_remedies(vec![Remedy::fix_argument(
                        "param.unknown.use-capabilities",
                        "Use a parameter id returned by hfs_get_edit_capabilities for this track.",
                        "param",
                        None,
                    )])
            })?;
        match p.kind {
            hifishifter_kernel::renderer::ParamKind::AutomationCurve {
                unit,
                default_value,
                min_value,
                max_value,
            } => {
                json!({"id":p.id,"kind":"curve","unit":unit,"default":default_value,"min":min_value,"max":max_value})
            }
            hifishifter_kernel::renderer::ParamKind::StaticEnum {
                options,
                default_value,
            } => json!({"id":p.id,"kind":"static","default":default_value,"options":options}),
        }
    };
    let is_mix = matches!(param, "volume" | "pan" | "dyn");
    let separation = tl
        .params_by_root_track
        .get(&root)
        .and_then(|p| p.extra_params.get("breath_enabled"))
        .copied()
        .unwrap_or(0.0)
        > 0.5;
    let disabled = if !is_mix && !owner.compose_enabled {
        Some("compose_disabled")
    } else if matches!(param, "breath_gain" | "hifigan_tension" | "hifigan_growl") && !separation {
        Some("harmonic_separation_disabled")
    } else {
        None
    };
    descriptor["root_track_id"] = json!(root);
    descriptor["owner_track_id"] = json!(root);
    descriptor["target_track_id"] = json!(track_id);
    descriptor["scope"] = json!("root_track");
    descriptor["readable"] = json!(true);
    descriptor["active"] = json!(disabled.is_none());
    descriptor["writable"] = json!(disabled.is_none() || descriptor["kind"] == "static");
    descriptor["disabled_reason"] = json!(disabled);
    let remedy_target = aliases
        .and_then(|map| {
            map.iter()
                .find(|(_, id)| id.as_str() == root.as_str())
                .map(|(alias, _)| alias.clone())
        })
        .unwrap_or_else(|| root.clone());
    let remedies: Vec<Remedy> = disabled
        .map(|reason| vec![disabled_parameter_remedy(reason, &remedy_target)])
        .unwrap_or_default();
    if disabled.is_some() {
        descriptor["remedies"] = json!(remedies);
    }
    if writing && disabled.is_some() && descriptor["kind"] != "static" {
        let reason = disabled.unwrap_or("disabled");
        let mut details = json!({
            "track_id": track_id,
            "root_track_id": root,
            "param": param,
            "disabled_reason": reason,
        });
        if let Some(index) = operation_index {
            details["operation_index"] = json!(index);
        }
        let mut failure = Failure::new("PARAM_DISABLED", reason)
            .with_details(details)
            .with_reason(reason)
            .with_remedies(remedies);
        if let Some(index) = operation_index {
            failure = failure.with_operation_index(index);
        }
        return Err(failure);
    }
    Ok(descriptor)
}

/// The same remedy appears in capability descriptors and write failures.
/// It is built at the point that already knows the exact disabled switch.
fn disabled_parameter_remedy(disabled: &str, root: &str) -> Remedy {
    match disabled {
        "compose_disabled" => Remedy::insert_operations_before(
            "param.compose_disabled.enable-compose",
            "Enable compose on the root track, then retry the same operation.",
            vec![Operation::PatchTrack {
                track_id: root.to_string(),
                patch: TrackPatch {
                    compose_enabled: Some(true),
                    ..Default::default()
                },
            }],
        ),
        "harmonic_separation_disabled" => Remedy::insert_operations_before(
            "param.harmonic_separation_disabled.enable-breath",
            "Enable harmonic separation on the root track (breath_enabled), then retry the same operation.",
            vec![Operation::SetStatic {
                track_id: root.to_string(),
                param: "breath_enabled".to_string(),
                value: 1.0,
            }],
        ),
        _ => Remedy::ask_user(
            "param.disabled.ask-user",
            "Ask the user which setting to change before retrying this parameter write.",
        ),
    }
}

fn values_allowed(descriptor: &Value, values: &[f32]) -> Result<()> {
    if descriptor["kind"] != "curve" {
        return Err(invalid("parameter is static, use set_static"));
    }
    let min = descriptor["min"].as_f64().unwrap_or(0.0);
    let max = descriptor["max"].as_f64().unwrap_or(0.0);
    for &v in values {
        finite(v as f64, min, max, "curve value")
            .map_err(|failure| failure.with_reason("curve_value_out_of_range"))?;
    }
    Ok(())
}

/// Host services the pure planner cannot provide on its own.
///
/// The App implements all three hooks. The plug-in surface has no silence
/// detector or fake-stereo scanner and keeps the default `None`, which makes
/// the two App-only operations fail the whole batch with a structured
/// `MCP_UNSUPPORTED_IN_PLUGIN` error instead of partially applying it.
pub trait EditSurface {
    /// UI defaults for `remove_clip_silence`; `None` = operation unavailable.
    fn silence_detect_options(&self) -> Option<SilenceDetectSettings> {
        None
    }

    /// Silence analysis on the draft snapshot (no lock, no mutation).
    fn analyze_clips_silence(
        &self,
        _timeline: &TimelineState,
        _clip_ids: &[String],
        _options: &SilenceDetectOptionsPayload,
    ) -> Option<Vec<ClipSilenceReportPayload>> {
        None
    }

    /// Fake-stereo scan/apply on the draft. Returns the operation receipt.
    fn scan_fake_stereo(
        &self,
        _timeline: &mut TimelineState,
        _clip_ids: Option<&[String]>,
        _dry_run: bool,
    ) -> Option<std::result::Result<Value, Failure>> {
        None
    }
}

/// A surface without any App-only services: those operations are rejected.
pub struct NoEditSurface;
impl EditSurface for NoEditSurface {}

pub fn unsupported_operation(operation: &str) -> Failure {
    Failure::new(
        hifishifter_mcp_contract::McpErrorCode::McpUnsupportedInPlugin.as_str(),
        format!("{operation} is not available on this MCP surface"),
    )
    .with_details(json!({
        "operation": operation,
        "surface": "plugin",
        "retryable": false,
        "next_action": "Use hfs_get_edit_capabilities to see the operations supported by this surface."
    }))
}

pub fn apply(
    timeline: TimelineState,
    operations: &[Operation],
    move_linked: bool,
    surface: &dyn EditSurface,
) -> Result<(TimelineState, Value, Vec<Value>, Vec<Value>)> {
    if operations.is_empty() || operations.len() > 256 {
        return Err(invalid("operations must contain 1..256 entries"));
    }
    let fp = timeline.frame_period_ms();
    let total: usize = operations
        .iter()
        .map(|op| match op {
            Operation::WriteCurve { values, .. } => values.len(),
            Operation::RestoreCurve { frame_count, .. } => *frame_count as usize,
            Operation::TransformCurve {
                start_sec, end_sec, ..
            } => (((end_sec - start_sec).max(0.0) * 1000.0 / fp).ceil() as usize).min(200_001),
            _ => 0,
        })
        .sum();
    if total > 200_000 {
        return Err(invalid("curve write budget exceeded (200000 samples)"));
    }
    let mut midi_notes = 0usize;
    let mut midi_expression_events = 0usize;
    let mut midi_expression_bytes = 0usize;
    for operation in operations {
        match operation {
            Operation::CreateMidiClip {
                notes, expression, ..
            } => {
                midi_notes = midi_notes.saturating_add(notes.len());
                midi_expression_events = midi_expression_events.saturating_add(expression.len());
                midi_expression_bytes = midi_expression_bytes
                    .saturating_add(serde_json::to_vec(expression).map_or(usize::MAX, |v| v.len()));
            }
            Operation::EditMidiTake { ops, .. } => {
                if ops.is_empty() || ops.len() > MIDI_MAX_OPS_PER_EDIT {
                    return Err(invalid(format!(
                        "edit_midi_take ops must contain 1..{MIDI_MAX_OPS_PER_EDIT} entries"
                    )));
                }
                for op in ops {
                    match op {
                        MidiEditOpSpec::InsertNotes { notes }
                        | MidiEditOpSpec::ReplaceNotes { notes } => {
                            midi_notes = midi_notes.saturating_add(notes.len());
                        }
                        MidiEditOpSpec::UpdateNotes { updates } => {
                            midi_notes = midi_notes.saturating_add(updates.len());
                        }
                        MidiEditOpSpec::RemoveNotes { indices } => {
                            midi_notes = midi_notes.saturating_add(indices.len());
                        }
                        MidiEditOpSpec::SetExpression { expression } => {
                            midi_expression_events =
                                midi_expression_events.saturating_add(expression.len());
                            midi_expression_bytes = midi_expression_bytes.saturating_add(
                                serde_json::to_vec(expression).map_or(usize::MAX, |v| v.len()),
                            );
                        }
                        MidiEditOpSpec::SetLength { .. } | MidiEditOpSpec::SetName { .. } => {}
                    }
                }
            }
            _ => {}
        }
    }
    super::midi::check_note_and_expression_budget(midi_notes, midi_expression_events)?;
    if midi_expression_bytes > MIDI_MAX_EXPRESSION_BYTES_PER_EDIT {
        return Err(Failure::new(
            hifishifter_mcp_contract::McpErrorCode::McpResourceLimit.as_str(),
            format!(
            "MIDI expression write budget exceeded ({midi_expression_bytes} bytes > {MIDI_MAX_EXPRESSION_BYTES_PER_EDIT})"
        ))
        .with_details(json!({
            "reason": "midi_budget_exceeded",
            "scope": "expression_bytes",
            "requested": midi_expression_bytes,
            "limit": MIDI_MAX_EXPRESSION_BYTES_PER_EDIT,
        })));
    }
    let draft = Draft::new(timeline);
    let mut ids = HashMap::new();
    let mut normalization_receipts: Vec<Value> = Vec::new();
    let mut operation_receipts: Vec<Value> = Vec::new();
    for (operation_index, operation) in operations.iter().enumerate() {
        match operation {
            Operation::CreateTrack {
                client_id,
                name,
                parent_id,
                index,
                compose_enabled,
                muted,
                solo,
                volume,
                color,
            } => {
                let mut tl = lock(&draft);
                let parent = parent_id.as_ref().map(|id| resolve(&ids, id));
                if let Some(id) = &parent {
                    track(&tl, id)?;
                }
                if name.is_empty() || name.len() > 512 {
                    return Err(invalid("invalid track name"));
                }
                if let Some(v) = volume {
                    finite(
                        *v as f64,
                        0.0,
                        hifishifter_kernel::gain::GAIN_MAX as f64,
                        "track volume",
                    )?;
                }
                let id = tl.add_track(Some(name.clone()), parent, *index);
                tl.set_track_state(
                    &id,
                    *muted,
                    *solo,
                    *volume,
                    *compose_enabled,
                    None,
                    color.clone(),
                    None,
                );
                alias(&mut ids, client_id, id)?;
            }
            Operation::PatchTrack { track_id, patch } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, track_id);
                track(&tl, &id)?;
                if let Some(v) = patch.volume {
                    finite(
                        v as f64,
                        0.0,
                        hifishifter_kernel::gain::GAIN_MAX as f64,
                        "track volume",
                    )?;
                }
                if let Some(a) = &patch.algorithm {
                    if !matches!(
                        a.as_str(),
                        "nsf_hifigan_onnx" | "world_dll" | "vslib" | "none"
                    ) {
                        return Err(invalid("unknown algorithm ID"));
                    }
                }
                tl.set_track_state(
                    &id,
                    patch.muted,
                    patch.solo,
                    patch.volume,
                    patch.compose_enabled,
                    patch.algorithm.as_deref().map(PitchAnalysisAlgo::from_id),
                    patch.color.clone(),
                    patch.name.clone(),
                );
            }
            Operation::MoveTrack {
                track_id,
                parent_id,
                index,
            } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, track_id);
                track(&tl, &id)?;
                let parent = parent_id.as_ref().map(|id| resolve(&ids, id));
                let mut ancestor = parent.clone();
                while let Some(a) = ancestor {
                    track(&tl, &a)?;
                    if a == id {
                        return Err(invalid("track hierarchy cycle"));
                    }
                    ancestor = tl
                        .tracks
                        .iter()
                        .find(|t| t.id == a)
                        .and_then(|t| t.parent_id.clone());
                }
                tl.move_track(&id, *index, parent);
            }
            Operation::DuplicateTrack { track_id } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, track_id);
                track(&tl, &id)?;
                tl.duplicate_track(&id);
            }
            Operation::RemoveTrack { track_id } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, track_id);
                track(&tl, &id)?;
                tl.remove_track(&id);
            }
            Operation::ImportClip {
                client_id,
                track_id,
                path,
                start_sec,
                source_start_sec,
                length_sec,
                playback_rate,
                normalize,
            } => {
                finite(*start_sec, 0.0, 86400.0, "start_sec")?;
                let path = Path::new(path);
                if !path.is_absolute() || !path.is_file() {
                    return Err(invalid("audio path must be an existing absolute file"));
                }
                let info = hifishifter_kernel::audio_utils::try_read_audio_header_only(path)
                    .ok_or_else(|| invalid("audio file cannot be decoded"))?;
                let source = source_start_sec.unwrap_or(0.0);
                finite(source, 0.0, info.duration_sec, "source_start_sec")?;
                let rate = match playback_rate {
                    Some(rate) => validate_playback_rate(*rate as f64, "playback_rate")?,
                    None => 1.0_f32,
                };
                let length = length_sec.unwrap_or((info.duration_sec - source) / rate as f64);
                finite(length, 0.000001, 86400.0, "length_sec")?;
                if source + length * rate as f64 > info.duration_sec + 1e-6 {
                    return Err(invalid("source window exceeds file duration"));
                }
                let normalization = match normalize {
                    Some(spec) => Some(
                        hifishifter_mcp_contract::normalize::normalize_window(
                            path,
                            source,
                            source + length * rate as f64,
                            spec,
                            "normalize",
                        )
                        .map_err(invalid)?,
                    ),
                    None => None,
                };
                let mut tl = lock(&draft);
                let target = resolve(&ids, track_id);
                track(&tl, &target)?;
                let id = tl.add_clip(
                    Some(target),
                    None,
                    Some(*start_sec),
                    Some(length),
                    Some(path.to_string_lossy().into_owned()),
                );
                tl.patch_clip_state(
                    &id,
                    ClipStatePatch {
                        length_sec: Some(length),
                        source_start_sec: Some(source),
                        playback_rate: Some(rate),
                        item_gain: normalization.as_ref().map(|outcome| outcome.gain),
                        loop_enabled: Some(false),
                        ..Default::default()
                    },
                );
                if let Some(outcome) = normalization {
                    normalization_receipts.push(json!({
                        "client_id": client_id,
                        "clip_id": id,
                        "candidate_index": null,
                        "applied_gain": outcome.gain,
                        "details": outcome.details,
                    }));
                }
                alias(&mut ids, client_id, id)?;
            }
            Operation::ImportCandidateTakes {
                client_id,
                track_id,
                start_sec,
                candidates,
            } => {
                finite(*start_sec, 0.0, 86400.0, "start_sec")?;
                if candidates.is_empty() || candidates.len() > 16 {
                    return Err(invalid("candidates must contain 1..16 entries"));
                }
                let mut prepared = Vec::with_capacity(candidates.len());
                for cand in candidates {
                    let path = Path::new(&cand.path);
                    if !path.is_absolute() || !path.is_file() {
                        return Err(invalid(
                            "candidate audio path must be an existing absolute file",
                        ));
                    }
                    let info = hifishifter_kernel::audio_utils::try_read_audio_header_only(path)
                        .ok_or_else(|| invalid("candidate audio file cannot be decoded"))?;
                    let source = cand.source_start_sec.unwrap_or(0.0);
                    finite(source, 0.0, info.duration_sec, "source_start_sec")?;
                    let rate = match cand.playback_rate {
                        Some(rate) => {
                            validate_playback_rate(rate as f64, "candidate.playback_rate")?
                        }
                        None => 1.0_f32,
                    };
                    let length = cand
                        .length_sec
                        .unwrap_or((info.duration_sec - source) / rate as f64);
                    finite(length, 0.000001, 86400.0, "length_sec")?;
                    if source + length * rate as f64 > info.duration_sec + 1e-6 {
                        return Err(invalid("candidate source window exceeds file duration"));
                    }
                    if let Some(g) = cand.gain {
                        finite(
                            g as f64,
                            0.0,
                            hifishifter_kernel::gain::GAIN_MAX as f64,
                            "candidate gain",
                        )?;
                    }
                    let normalization = match &cand.normalize {
                        Some(spec) => Some(
                            hifishifter_mcp_contract::normalize::normalize_window(
                                path,
                                source,
                                source + length * rate as f64,
                                spec,
                                "candidates.normalize",
                            )
                            .map_err(invalid)?,
                        ),
                        None => None,
                    };
                    let combined_gain = match (&normalization, cand.gain) {
                        (Some(outcome), Some(gain)) => {
                            let combined = f64::from(outcome.gain) * f64::from(gain);
                            if !combined.is_finite()
                                || combined > f64::from(hifishifter_kernel::gain::GAIN_MAX)
                            {
                                return Err(invalid(
                                    "candidate gain multiplied by normalization gain exceeds the native gain range",
                                ));
                            }
                            Some(combined as f32)
                        }
                        (Some(outcome), None) => Some(outcome.gain),
                        (None, gain) => gain,
                    };
                    prepared.push((
                        path.to_string_lossy().into_owned(),
                        cand.name.clone(),
                        source,
                        length,
                        rate,
                        combined_gain,
                        normalization.map(|outcome| {
                            json!({
                                "applied_gain": outcome.gain,
                                "requested_gain": cand.gain,
                                "details": outcome.details,
                            })
                        }),
                    ));
                }
                let mut prepared_normalizations: Vec<Option<Value>> = Vec::new();
                let mut tl = lock(&draft);
                let target = resolve(&ids, track_id);
                track(&tl, &target)?;
                let mut staged_ids = Vec::with_capacity(prepared.len());
                let mut custom_names = Vec::with_capacity(prepared.len());
                for (path_str, custom_name, source, length, rate, gain, normalization) in prepared {
                    prepared_normalizations.push(normalization);
                    let cid = tl.add_clip(
                        Some(target.clone()),
                        custom_name.clone(),
                        Some(*start_sec),
                        Some(length),
                        Some(path_str),
                    );
                    tl.patch_clip_state(
                        &cid,
                        ClipStatePatch {
                            name: custom_name.clone(),
                            length_sec: Some(length),
                            source_start_sec: Some(source),
                            playback_rate: Some(rate),
                            take_gain: gain,
                            loop_enabled: Some(false),
                            ..Default::default()
                        },
                    );
                    staged_ids.push(cid);
                    custom_names.push(custom_name);
                }
                let final_id = if staged_ids.len() == 1 {
                    let single_id = staged_ids.remove(0);
                    if let Some(Some(label)) = custom_names.first() {
                        if let Some(c) = tl.clips.iter_mut().find(|c| c.id == single_id) {
                            let tid = c.active_take().id.clone();
                            let _ = c.rename_take(&tid, label);
                        }
                    }
                    single_id
                } else {
                    let packed_id = tl
                        .pack_clips_into_takes(&staged_ids)
                        .ok_or_else(|| invalid("failed to pack candidate takes"))?;
                    if let Some(c) = tl.clips.iter_mut().find(|c| c.id == packed_id) {
                        let take_ids: Vec<String> = c.takes.iter().map(|t| t.id.clone()).collect();
                        for (tid, maybe_name) in take_ids.into_iter().zip(custom_names) {
                            if let Some(label) = maybe_name {
                                let _ = c.rename_take(&tid, &label);
                            }
                        }
                    }
                    packed_id
                };
                for (candidate_index, normalization) in
                    prepared_normalizations.into_iter().enumerate()
                {
                    if let Some(value) = normalization {
                        let take_id = tl
                            .clips
                            .iter()
                            .find(|clip| clip.id == final_id)
                            .and_then(|clip| clip.takes.get(candidate_index))
                            .map(|take| take.id.clone());
                        normalization_receipts.push(json!({
                            "client_id": client_id,
                            "clip_id": final_id,
                            "take_id": take_id,
                            "candidate_index": candidate_index,
                            "applied_gain": value["applied_gain"],
                            "requested_gain": value["requested_gain"],
                            "details": value["details"],
                        }));
                    }
                }
                alias(&mut ids, client_id, final_id)?;
            }
            Operation::PatchClip { clip_id, patch } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, clip_id);
                clip(&tl, &id)?;
                for (v, name) in [
                    (patch.start_sec, "start_sec"),
                    (patch.source_start_sec, "source_start_sec"),
                    (patch.fade_in_sec, "fade_in_sec"),
                    (patch.fade_out_sec, "fade_out_sec"),
                    (patch.auto_fade_in_sec, "auto_fade_in_sec"),
                    (patch.auto_fade_out_sec, "auto_fade_out_sec"),
                ] {
                    if let Some(v) = v {
                        finite(v, 0.0, 86400.0, name)?;
                    }
                }
                if let Some(v) = patch.length_sec {
                    finite(v, 0.000001, 86400.0, "length_sec")?;
                }
                if let Some(v) = patch.playback_rate {
                    validate_playback_rate(v as f64, "playback_rate")?;
                }
                for v in [patch.gain, patch.item_gain].into_iter().flatten() {
                    finite(
                        v as f64,
                        0.0,
                        hifishifter_kernel::gain::GAIN_MAX as f64,
                        "gain",
                    )?;
                }
                tl.patch_clip_state(
                    &id,
                    ClipStatePatch {
                        name: patch.name.clone(),
                        start_sec: patch.start_sec,
                        length_sec: patch.length_sec,
                        source_start_sec: patch.source_start_sec,
                        playback_rate: patch.playback_rate,
                        take_gain: patch.gain,
                        item_gain: patch.item_gain,
                        muted: patch.muted,
                        reversed: patch.reversed,
                        loop_enabled: patch.loop_enabled,
                        color: patch.color.clone(),
                        fade_in_sec: patch.fade_in_sec,
                        fade_out_sec: patch.fade_out_sec,
                        fade_in_shape: patch.fade_in_shape,
                        fade_out_shape: patch.fade_out_shape,
                        fade_in_dir: patch.fade_in_dir,
                        fade_out_dir: patch.fade_out_dir,
                        auto_fade_in_sec: patch.auto_fade_in_sec,
                        auto_fade_out_sec: patch.auto_fade_out_sec,
                        ..Default::default()
                    },
                );
            }
            Operation::MoveClip {
                clip_id,
                track_id,
                start_sec,
            } => {
                finite(*start_sec, 0.0, 86400.0, "start_sec")?;
                let mut tl = lock(&draft);
                let id = resolve(&ids, clip_id);
                clip(&tl, &id)?;
                let target = track_id.as_ref().map(|t| resolve(&ids, t));
                if let Some(t) = &target {
                    track(&tl, t)?;
                }
                tl.move_clips(
                    &[MoveClipPayload {
                        clip_id: id,
                        start_sec: *start_sec,
                        track_id: target,
                        ..Default::default()
                    }],
                    move_linked,
                );
            }
            Operation::SplitClip { clip_id, at_sec } => {
                finite(*at_sec, 0.0, 86400.0, "at_sec")?;
                let mut tl = lock(&draft);
                let id = resolve(&ids, clip_id);
                clip(&tl, &id)?;
                if tl.split_clip(&id, *at_sec).is_none() {
                    return Err(invalid("split must lie inside the clip"));
                }
            }
            Operation::RemoveClip { clip_id } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, clip_id);
                clip(&tl, &id)?;
                tl.remove_clips(&[id]);
            }
            Operation::SetActiveTake { clip_id, take_id } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, clip_id);
                clip(&tl, &id)?;
                let c = tl
                    .clips
                    .iter_mut()
                    .find(|c| c.id == id)
                    .ok_or_else(|| invalid("missing clip"))?;
                if !c.takes.iter().any(|t| t.id == *take_id) {
                    return Err(invalid("unknown take ID"));
                }
                c.switch_active_take(take_id).map_err(invalid)?;
            }
            Operation::RenameTake {
                clip_id,
                take_id,
                name,
            } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, clip_id);
                clip(&tl, &id)?;
                tl.clips
                    .iter_mut()
                    .find(|c| c.id == id)
                    .ok_or_else(|| invalid("missing clip"))?
                    .rename_take(take_id, name)
                    .map_err(invalid)?;
            }
            Operation::DuplicateTake { clip_id, take_id } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, clip_id);
                clip(&tl, &id)?;
                let c = tl
                    .clips
                    .iter_mut()
                    .find(|c| c.id == id)
                    .ok_or_else(|| invalid("missing clip"))?;
                c.sync_take_from_flat();
                let mut take = c
                    .take(take_id)
                    .cloned()
                    .ok_or_else(|| invalid("unknown take"))?;
                take.id = uuid::Uuid::new_v4().to_string();
                c.add_take(take);
            }
            Operation::RemoveTake { clip_id, take_id } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, clip_id);
                clip(&tl, &id)?;
                tl.clips
                    .iter_mut()
                    .find(|c| c.id == id)
                    .ok_or_else(|| invalid("missing clip"))?
                    .remove_take(take_id)
                    .map_err(invalid)?;
            }
            Operation::PackTakes { clip_ids } => {
                let mut tl = lock(&draft);
                let targets: Vec<String> = clip_ids.iter().map(|id| resolve(&ids, id)).collect();
                for id in &targets {
                    clip(&tl, id)?;
                }
                if targets.len() < 2 || tl.pack_clips_into_takes(&targets).is_none() {
                    return Err(invalid("clips cannot be packed into takes"));
                }
            }
            Operation::ExplodeTakes { clip_id } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, clip_id);
                clip(&tl, &id)?;
                tl.explode_clip_takes(&id);
            }
            Operation::DuplicateClips {
                clip_ids,
                delta_sec,
                target_track_id,
            } => {
                finite(*delta_sec, -86400.0, 86400.0, "delta_sec")?;
                let mut tl = lock(&draft);
                let targets: Vec<String> = clip_ids.iter().map(|id| resolve(&ids, id)).collect();
                if targets.is_empty() || targets.len() > 1000 {
                    return Err(invalid("clip_ids must contain 1..1000 items"));
                }
                for id in &targets {
                    clip(&tl, id)?;
                    if tl
                        .clips
                        .iter()
                        .find(|c| c.id == *id)
                        .is_some_and(|c| c.start_sec + delta_sec < 0.0)
                    {
                        return Err(invalid("duplicate would start before zero"));
                    }
                }
                let track_mode = match target_track_id {
                    Some(track_id) => {
                        let target = resolve(&ids, track_id);
                        track(&tl, &target)?;
                        let mut mapping = HashMap::new();
                        for id in &targets {
                            if let Some(source) = tl.clips.iter().find(|clip| clip.id == *id) {
                                mapping.insert(source.track_id.clone(), target.clone());
                            }
                        }
                        DuplicateClipsTrackMode::ExplicitMapping { mapping }
                    }
                    None => DuplicateClipsTrackMode::SameTrack,
                };
                tl.duplicate_clips_bulk(&DuplicateClipsBulkPayload {
                    source_clip_ids: targets,
                    delta_sec: *delta_sec,
                    track_mode,
                    copy_linked_params: true,
                    select_created_clips: false,
                    apply_auto_crossfade: false,
                    place_on_selected_track: false,
                    rename_copies: Some(false),
                });
            }
            Operation::GroupClips { clip_ids, grouped } => {
                let mut tl = lock(&draft);
                let targets: Vec<String> = clip_ids.iter().map(|id| resolve(&ids, id)).collect();
                for id in &targets {
                    clip(&tl, id)?;
                }
                if *grouped {
                    tl.group_clips(&targets);
                } else {
                    tl.ungroup_clips(&targets);
                }
            }
            Operation::WriteCurve {
                track_id,
                param,
                start_frame,
                values,
            } => {
                let id = resolve(&ids, track_id);
                let d = parameter_at(
                    &lock(&draft),
                    &id,
                    param,
                    true,
                    Some(operation_index),
                    Some(&ids),
                )?;
                values_allowed(&d, values)?;
                curve_bounds(&draft, *start_frame, values.len())?;
                let frame_count = values.len();
                let fp = lock(&draft).frame_period_ms();
                check_reply(params::set_param_frames_with_present(
                    &draft,
                    id.clone(),
                    param.clone(),
                    *start_frame,
                    values.clone(),
                    Some(vec![true; frame_count]),
                    Some(false),
                ))?;
                let end_frame = start_frame.saturating_add(frame_count as u32);
                operation_receipts.push(json!({
                    "kind": "curve_write",
                    "operation": "write_curve",
                    "track_id": id,
                    "param": param,
                    "start_frame": start_frame,
                    "frame_count": frame_count,
                    "end_frame": end_frame,
                    "range_sec": [
                        f64::from(*start_frame) * fp / 1000.0,
                        f64::from(end_frame) * fp / 1000.0,
                    ],
                    "written_frames": frame_count,
                    "skipped_unvoiced_frames": 0,
                    "frame_period_ms": fp,
                }));
            }
            Operation::RestoreCurve {
                track_id,
                param,
                start_frame,
                frame_count,
            } => {
                let id = resolve(&ids, track_id);
                parameter_at(
                    &lock(&draft),
                    &id,
                    param,
                    false,
                    Some(operation_index),
                    Some(&ids),
                )?;
                curve_bounds(&draft, *start_frame, *frame_count as usize)?;
                check_reply(params::restore_param_frames(
                    &draft,
                    id,
                    param.clone(),
                    *start_frame,
                    *frame_count,
                    Some(false),
                ))?;
            }
            Operation::SetStatic {
                track_id,
                param,
                value,
            } => {
                let id = resolve(&ids, track_id);
                let d = parameter_at(
                    &lock(&draft),
                    &id,
                    param,
                    true,
                    Some(operation_index),
                    Some(&ids),
                )?;
                if d["kind"] != "static"
                    || !d["options"].as_array().is_some_and(|options| {
                        options.iter().any(|o| o[1].as_f64() == Some(*value))
                    })
                {
                    return Err(invalid("invalid static enum option"));
                }
                check_reply(params::set_static_param(
                    &draft,
                    id,
                    param.clone(),
                    *value,
                    Some(false),
                ))?;
            }
            Operation::TransformCurve {
                track_id,
                param,
                start_sec,
                end_sec,
                transform,
                include_unvoiced,
            } => {
                let receipt = transform_curve(
                    &draft,
                    &resolve(&ids, track_id),
                    param,
                    *start_sec,
                    *end_sec,
                    transform,
                    *include_unvoiced,
                    operation_index,
                    &ids,
                )?;
                operation_receipts.push(receipt);
            }
            Operation::SetTempo {
                points,
                bar_offset_sec,
                pickup_beats,
            } => {
                if let Some(offset) = bar_offset_sec {
                    finite(*offset, 0.0, 86400.0, "bar_offset_sec")?;
                }
                if let Some(beats) = pickup_beats {
                    finite(*beats, 0.0, 1024.0, "pickup_beats")?;
                }
                if points.is_empty() || points.len() > 10000 || points[0].position_sec != 0.0 {
                    return Err(invalid("tempo points must start at second 0"));
                }
                let mut previous = -1.0;
                for p in points {
                    finite(p.position_sec, 0.0, 86400.0, "tempo position")?;
                    finite(p.bpm, 10.0, 960.0, "bpm")?;
                    if p.position_sec <= previous {
                        return Err(invalid("tempo points must be strictly ordered"));
                    }
                    previous = p.position_sec;
                    if p.numerator.is_some_and(|n| n == 0 || n > 32)
                        || p.denominator
                            .is_some_and(|d| ![1, 2, 4, 8, 16, 32].contains(&d))
                    {
                        return Err(invalid("invalid time signature"));
                    }
                    if let Some(scale) = &p.scale {
                        if scale.key.is_none() && scale.name.is_none() && scale.notes.is_none() {
                            return Err(invalid("tempo scale must specify key, name or notes"));
                        }
                        if let Some(notes) = &scale.notes {
                            if notes.is_empty() || notes.iter().any(|&n| n > 11) {
                                return Err(invalid(
                                    "scale notes must be non-empty pitch classes in 0..=11",
                                ));
                            }
                        }
                    }
                }
                let mut tl = lock(&draft);
                let existing_points = tl.tempo_map.clone().unwrap_or_default();
                tl.tempo_map = Some(
                    points
                        .iter()
                        .map(|p| {
                            let resolved_scale = if p.clear_scale == Some(true) {
                                None
                            } else if let Some(spec) = &p.scale {
                                let mut clean_notes = spec.notes.clone();
                                if let Some(ns) = &mut clean_notes {
                                    ns.sort_unstable();
                                    ns.dedup();
                                }
                                Some(TempoScaleData {
                                    key: spec.key.clone(),
                                    name: spec.name.clone(),
                                    notes: clean_notes,
                                })
                            } else {
                                existing_points
                                    .iter()
                                    .find(|old| (old.position_sec - p.position_sec).abs() <= 1e-6)
                                    .and_then(|old| old.scale.clone())
                            };
                            TempoPointData {
                                id: uuid::Uuid::new_v4().to_string(),
                                position_sec: p.position_sec,
                                bpm: p.bpm,
                                numerator: p.numerator,
                                denominator: p.denominator,
                                scale: resolved_scale,
                            }
                        })
                        .collect(),
                );
                tl.bpm = points[0].bpm;
                tl.normalize_tempo_map();
                if let Some(offset) = bar_offset_sec {
                    tl.bar_offset_sec = *offset;
                }
                if let Some(beats) = pickup_beats {
                    tl.pickup_beats = *beats;
                }
            }
            Operation::SetProjectLength { seconds } => {
                finite(*seconds, 0.01, 86400.0, "seconds")?;
                let mut tl = lock(&draft);
                let user_curve_frames = |timeline: &TimelineState| {
                    timeline
                        .params_by_root_track
                        .values()
                        .map(|params| params.pitch_edit.len().max(params.tension_edit.len()))
                        .max()
                        .unwrap_or(0)
                };
                let before_frames = user_curve_frames(&tl);
                tl.set_project_length(*seconds);
                let after_frames = user_curve_frames(&tl);
                drop(tl);
                operation_receipts.push(json!({
                    "kind": "set_project_length",
                    "operation": "set_project_length",
                    "requested_seconds": seconds,
                    "curve_window": {
                        "before_frames": before_frames,
                        "after_frames": after_frames,
                        "user_curve_truncated": after_frames < before_frames,
                    },
                }));
            }
            Operation::SetParamBlocks { track_id, layout } => {
                let mut tl = lock(&draft);
                let id = resolve(&ids, track_id);
                track(&tl, &id)?;
                let root = tl
                    .resolve_root_track_id(&id)
                    .ok_or_else(|| invalid("invalid root"))?;
                let requested: hifishifter_kernel::param_blocks::ParamBlockEditSet =
                    serde_json::from_value(layout.clone()).map_err(|e| invalid(e.to_string()))?;
                requested.validate().map_err(invalid)?;
                let entry = tl.params_by_root_track.entry(root).or_default();
                if requested.revision != entry.param_block_edits.revision {
                    return Err(invalid("parameter block edit revision changed"));
                }
                let mut next = requested;
                next.revision = entry.param_block_edits.revision.saturating_add(1);
                entry.param_block_edits = next;
                entry.param_block_view = None;
            }
            Operation::CreateMidiClip {
                client_id,
                track_id,
                start_sec,
                length_sec,
                name,
                notes,
                expression,
                pitch_source,
            } => {
                finite(*start_sec, 0.0, 86400.0, "start_sec")?;
                finite(*length_sec, 0.01, 86400.0, "length_sec")?;
                let track_id = resolve(&ids, track_id);
                let mut tl = lock(&draft);
                track(&tl, &track_id)?;
                let resolved_name = name.clone().unwrap_or_else(|| "MIDI".to_string());
                if resolved_name.len() > MIDI_MAX_NAME_BYTES {
                    return Err(
                        invalid("create_midi_clip name exceeds 512 bytes").with_details(json!({
                            "field": "name",
                            "bytes": resolved_name.len(),
                            "max_bytes": MIDI_MAX_NAME_BYTES,
                        })),
                    );
                }
                let notes = notes
                    .iter()
                    .map(super::midi::note_from_spec)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let expression = expression
                    .iter()
                    .map(super::midi::expression_from_spec)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let pitch_options = pitch_source.as_ref().map(super::midi::options_from_spec);
                let previous_selected_clip = tl.selected_clip_id.clone();
                let clip_id = tl
                    .create_midi_clip(
                        Some(track_id),
                        *start_sec,
                        *length_sec,
                        resolved_name,
                        pitch_options,
                        Some(MidiTakeInit { notes, expression }),
                    )
                    .map_err(|error| invalid(format!("create_midi_clip rejected: {error}")))?;
                // Creating a clip is an edit of the project, not of the user's GUI selection.
                tl.selected_clip_id = previous_selected_clip;
                tl.sync_clip_takes_from_flat();
                alias(&mut ids, client_id, clip_id)?;
            }
            Operation::EditMidiTake {
                clip_id,
                take_id,
                expected_content_hash,
                ops,
            } => {
                if expected_content_hash.trim().is_empty() || expected_content_hash.len() > 256 {
                    return Err(invalid(
                        "edit_midi_take.expected_content_hash must be the non-empty content_hash \
                         returned by hfs_query(kind=midi_take|midi_notes|midi_expression)",
                    ));
                }
                let clip_id = resolve(&ids, clip_id);
                let mut tl = lock(&draft);
                super::midi::select_midi_take(&tl, &clip_id, take_id.as_deref())?;
                let snapshot = tl
                    .midi_take_snapshot(&clip_id, take_id.as_deref())
                    .map_err(|error| invalid(format!("MIDI take snapshot failed: {error}")))?;
                if snapshot.content_hash != *expected_content_hash {
                    return Err(Failure::new(
                        "MIDI_CONTENT_CONFLICT",
                        "the MIDI take content changed since the hash was read; re-read it and retry",
                    )
                    .with_details(json!({
                        "clip_id": clip_id,
                        "take_id": snapshot.take_id,
                        "expected_content_hash": expected_content_hash,
                        "current_content_hash": snapshot.content_hash,
                    })));
                }
                let patch = super::midi::edit_patch_from_spec(expected_content_hash.clone(), ops)?;
                tl.edit_midi_take(&clip_id, take_id.as_deref(), patch)
                    .map_err(|error| invalid(format!("edit_midi_take rejected: {error}")))?;
                tl.sync_clip_takes_from_flat();
            }
            Operation::SetMidiPitchSource {
                clip_id,
                take_id,
                expected_content_hash,
                enabled,
                options,
                keep_indices,
            } => {
                if expected_content_hash.trim().is_empty() || expected_content_hash.len() > 256 {
                    return Err(invalid(
                        "set_midi_pitch_source.expected_content_hash must be the non-empty \
                         content_hash returned by hfs_query(kind=midi_take)",
                    ));
                }
                if enabled.is_none() && options.is_none() && keep_indices.is_none() {
                    return Err(invalid(
                        "set_midi_pitch_source needs at least one of enabled, options, keep_indices",
                    ));
                }
                let clip_id = resolve(&ids, clip_id);
                let mut tl = lock(&draft);
                super::midi::select_midi_take(&tl, &clip_id, take_id.as_deref())?;
                let snapshot = tl
                    .midi_take_snapshot(&clip_id, take_id.as_deref())
                    .map_err(|error| invalid(format!("MIDI take snapshot failed: {error}")))?;
                if snapshot.content_hash != *expected_content_hash {
                    return Err(Failure::new(
                        "MIDI_CONTENT_CONFLICT",
                        "the MIDI take content changed since the hash was read; re-read it and retry",
                    )
                    .with_details(json!({
                        "clip_id": clip_id,
                        "take_id": snapshot.take_id,
                        "expected_content_hash": expected_content_hash,
                        "current_content_hash": snapshot.content_hash,
                    })));
                }
                let update = PitchSourceUpdate {
                    enabled: *enabled,
                    options: options.as_ref().map(super::midi::options_from_spec),
                    keep_indices: keep_indices.clone(),
                    expected_content_hash: Some(expected_content_hash.clone()),
                };
                tl.set_midi_pitch_source(&clip_id, take_id.as_deref(), update)
                    .map_err(|error| invalid(format!("set_midi_pitch_source rejected: {error}")))?;
                tl.sync_clip_takes_from_flat();
            }
            Operation::QuantizeMidiTake {
                clip_id,
                take_id,
                expected_content_hash,
                grid_sec,
                target,
                strength,
                selection,
            } => {
                if !grid_sec.is_finite() || *grid_sec <= 1e-9 {
                    return Err(invalid(
                        "quantize_midi_take.grid_sec must be finite and > 0",
                    ));
                }
                let strength = strength.unwrap_or(1.0);
                if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
                    return Err(invalid(
                        "quantize_midi_take.strength must be finite and in [0, 1]",
                    ));
                }
                let clip_id = resolve(&ids, clip_id);
                let mut tl = lock(&draft);
                let snapshot = super::midi::snapshot_with_hash(
                    &tl,
                    &clip_id,
                    take_id.as_deref(),
                    expected_content_hash,
                )?;
                let target = match target {
                    hifishifter_mcp_contract::MidiQuantizeTargetSpec::Start => {
                        hifishifter_kernel::midi_edit::QuantizeTarget::Start
                    }
                    hifishifter_mcp_contract::MidiQuantizeTargetSpec::End => {
                        hifishifter_kernel::midi_edit::QuantizeTarget::End
                    }
                    hifishifter_mcp_contract::MidiQuantizeTargetSpec::Both => {
                        hifishifter_kernel::midi_edit::QuantizeTarget::Both
                    }
                };
                let notes = hifishifter_kernel::midi_edit::quantize_notes(
                    &snapshot.data,
                    *grid_sec,
                    target,
                    strength,
                    selection.as_deref(),
                )
                .map_err(|error| invalid(format!("quantize_midi_take rejected: {error}")))?;
                let patch = hifishifter_kernel::midi_edit::MidiEditPatch {
                    expected_hash: expected_content_hash.clone(),
                    ops: vec![hifishifter_kernel::midi_edit::MidiEditOp::ReplaceNotes { notes }],
                    step: Some(hifishifter_kernel::midi_edit::MidiEditStep::Quantize),
                };
                tl.edit_midi_take(&clip_id, take_id.as_deref(), patch)
                    .map_err(|error| invalid(format!("quantize_midi_take rejected: {error}")))?;
                tl.sync_clip_takes_from_flat();
            }
            Operation::TransposeMidiTake {
                clip_id,
                take_id,
                expected_content_hash,
                semitones,
                selection,
            } => {
                let clip_id = resolve(&ids, clip_id);
                let mut tl = lock(&draft);
                let snapshot = super::midi::snapshot_with_hash(
                    &tl,
                    &clip_id,
                    take_id.as_deref(),
                    expected_content_hash,
                )?;
                let notes = hifishifter_kernel::midi_edit::transpose_notes(
                    &snapshot.data,
                    *semitones,
                    selection.as_deref(),
                )
                .map_err(|error| invalid(format!("transpose_midi_take rejected: {error}")))?;
                let patch = hifishifter_kernel::midi_edit::MidiEditPatch {
                    expected_hash: expected_content_hash.clone(),
                    ops: vec![hifishifter_kernel::midi_edit::MidiEditOp::ReplaceNotes { notes }],
                    step: Some(hifishifter_kernel::midi_edit::MidiEditStep::Transform),
                };
                tl.edit_midi_take(&clip_id, take_id.as_deref(), patch)
                    .map_err(|error| invalid(format!("transpose_midi_take rejected: {error}")))?;
                tl.sync_clip_takes_from_flat();
            }
            Operation::LegatoMidiTake {
                clip_id,
                take_id,
                expected_content_hash,
                mode,
                selection,
            } => {
                let clip_id = resolve(&ids, clip_id);
                let mut tl = lock(&draft);
                let snapshot = super::midi::snapshot_with_hash(
                    &tl,
                    &clip_id,
                    take_id.as_deref(),
                    expected_content_hash,
                )?;
                let mode = match mode {
                    hifishifter_mcp_contract::MidiLegatoModeSpec::NextNote => {
                        hifishifter_kernel::midi_edit::LegatoMode::NextNote
                    }
                    hifishifter_mcp_contract::MidiLegatoModeSpec::NextNoteOverlap {
                        overlap_sec,
                    } => hifishifter_kernel::midi_edit::LegatoMode::NextNoteOverlap {
                        overlap_sec: *overlap_sec,
                    },
                    hifishifter_mcp_contract::MidiLegatoModeSpec::FixedLength { length_sec } => {
                        hifishifter_kernel::midi_edit::LegatoMode::FixedLength {
                            length_sec: *length_sec,
                        }
                    }
                };
                let notes = hifishifter_kernel::midi_edit::legato_notes(
                    &snapshot.data,
                    mode,
                    selection.as_deref(),
                )
                .map_err(|error| invalid(format!("legato_midi_take rejected: {error}")))?;
                let patch = hifishifter_kernel::midi_edit::MidiEditPatch {
                    expected_hash: expected_content_hash.clone(),
                    ops: vec![hifishifter_kernel::midi_edit::MidiEditOp::ReplaceNotes { notes }],
                    step: Some(hifishifter_kernel::midi_edit::MidiEditStep::Transform),
                };
                tl.edit_midi_take(&clip_id, take_id.as_deref(), patch)
                    .map_err(|error| invalid(format!("legato_midi_take rejected: {error}")))?;
                tl.sync_clip_takes_from_flat();
            }
            Operation::ImportMidiTake {
                client_id,
                path,
                track_id,
                start_sec,
                track_indices,
                merge_tracks,
                note_bpm_mode,
                specified_bpm,
                close_leading_gap,
                as_pitch_source,
                name,
            } => {
                finite(*start_sec, 0.0, 86400.0, "start_sec")?;
                let target_track = resolve(&ids, track_id);
                let mut tl = lock(&draft);
                track(&tl, &target_track)?;
                let parsed = super::midi::parse_midi_for_mcp(Path::new(path), tl.bpm)?;
                let takes = super::midi::prepare_imported_takes(
                    &parsed,
                    track_indices,
                    merge_tracks.unwrap_or(true),
                    *note_bpm_mode,
                    *specified_bpm,
                    tl.bpm,
                    close_leading_gap.unwrap_or(*as_pitch_source),
                    *as_pitch_source,
                    name.as_deref(),
                    path,
                )?;
                let mut first_clip_id = None;
                let mut current_track = target_track;
                for (position, data) in takes.into_iter().enumerate() {
                    if position > 0 {
                        current_track = tl.add_track(Some(data.name.clone()), None, None);
                    }
                    let length = data.effective_length_sec().max(0.1);
                    let clip_id = tl.add_clip(
                        Some(current_track.clone()),
                        Some(data.name.clone()),
                        Some(*start_sec),
                        Some(length),
                        None,
                    );
                    if let Some(clip) = tl.clips.iter_mut().find(|clip| clip.id == clip_id) {
                        clip.set_midi_take(data.clone());
                        clip.pitch_range = Some(hifishifter_kernel::models::PitchRange {
                            min: data.notes.iter().fold(127.0f32, |m, note| m.min(note.note)),
                            max: data.notes.iter().fold(0.0f32, |m, note| m.max(note.note)),
                        });
                        clip.color = if data.pitch_source.enabled {
                            "cyan".to_string()
                        } else {
                            "blue".to_string()
                        };
                        clip.source_path = None;
                        clip.source_path_relative = None;
                    }
                    if first_clip_id.is_none() {
                        first_clip_id = Some(clip_id);
                    }
                }
                let first_clip_id =
                    first_clip_id.ok_or_else(|| invalid("no MIDI tracks imported"))?;
                alias(&mut ids, client_id, first_clip_id)?;
                tl.sync_clip_takes_from_flat();
            }
            Operation::ReplaceMidiTake {
                clip_id,
                take_id,
                expected_content_hash,
                path,
                track_indices,
                merge_tracks,
                note_bpm_mode,
                specified_bpm,
                close_leading_gap,
                name,
            } => {
                let clip_id = resolve(&ids, clip_id);
                let mut tl = lock(&draft);
                let snapshot = super::midi::snapshot_with_hash(
                    &tl,
                    &clip_id,
                    take_id.as_deref(),
                    expected_content_hash,
                )?;
                let parsed = super::midi::parse_midi_for_mcp(Path::new(path), tl.bpm)?;
                let takes = super::midi::prepare_imported_takes(
                    &parsed,
                    track_indices,
                    merge_tracks.unwrap_or(true),
                    *note_bpm_mode,
                    *specified_bpm,
                    tl.bpm,
                    close_leading_gap.unwrap_or(false),
                    false,
                    name.as_deref(),
                    path,
                )?;
                let mut replacement = takes
                    .into_iter()
                    .next()
                    .ok_or_else(|| invalid("selected MIDI tracks contain no notes"))?;
                replacement.pitch_source = snapshot.data.pitch_source;
                replacement.preview = snapshot.data.preview;
                if name.is_none() {
                    replacement.name = snapshot.data.name.clone();
                }
                let length = replacement.effective_length_sec().max(0.1);
                if let Some(clip) = tl.clips.iter_mut().find(|clip| clip.id == clip_id) {
                    clip.set_midi_take(replacement.clone());
                    clip.length_sec = length;
                    clip.source_start_sec = 0.0;
                    clip.source_end_sec = length;
                    clip.playback_rate = 1.0;
                    clip.clip_playback_rate = 1.0;
                    clip.reversed = false;
                    clip.pitch_range = Some(hifishifter_kernel::models::PitchRange {
                        min: replacement
                            .notes
                            .iter()
                            .fold(127.0f32, |m, note| m.min(note.note)),
                        max: replacement
                            .notes
                            .iter()
                            .fold(0.0f32, |m, note| m.max(note.note)),
                    });
                } else {
                    return Err(invalid("replace_midi_take clip disappeared"));
                }
                tl.sync_clip_takes_from_flat();
            }
            Operation::SetMidiPreview {
                clip_id,
                take_id,
                enabled,
                gain_db,
                timbre,
                polyphony,
                channels,
            } => {
                let clip_id = resolve(&ids, clip_id);
                let mut tl = lock(&draft);
                super::midi::select_midi_take(&tl, &clip_id, take_id.as_deref())?;
                let patch = hifishifter_kernel::midi_take::MidiPreviewPatch {
                    enabled: Some(*enabled),
                    gain_db: gain_db.filter(|gain| gain.is_finite()),
                    timbre: timbre.map(|value| match value {
                        hifishifter_mcp_contract::MidiPreviewTimbreSpec::Triangle => {
                            hifishifter_kernel::midi_take::MidiPreviewTimbre::Triangle
                        }
                        hifishifter_mcp_contract::MidiPreviewTimbreSpec::Saw => {
                            hifishifter_kernel::midi_take::MidiPreviewTimbre::Saw
                        }
                        hifishifter_mcp_contract::MidiPreviewTimbreSpec::SoftSine => {
                            hifishifter_kernel::midi_take::MidiPreviewTimbre::SoftSine
                        }
                    }),
                    polyphony: polyphony.map(|value| value.clamp(1, 64)),
                    channels: *channels,
                };
                tl.set_midi_preview_patch(&clip_id, take_id.as_deref(), patch)
                    .map_err(|error| invalid(format!("set_midi_preview rejected: {error}")))?;
                tl.sync_clip_takes_from_flat();
            }
            Operation::AttachMidiPitchSource {
                clip_id,
                source_clip_id,
                take_id,
                options,
            } => {
                let clip_id = resolve(&ids, clip_id);
                let source_clip_id = resolve(&ids, source_clip_id);
                let mut tl = lock(&draft);
                let request = AttachPitchSourceRequest {
                    clip_id,
                    source_clip_id,
                    take_id: take_id.clone(),
                    options: options.as_ref().map(super::midi::options_from_spec),
                };
                tl.validate_attach_midi_pitch_source(&request)
                    .map_err(|error| {
                        invalid(format!("attach_midi_pitch_source rejected: {error}"))
                    })?;
                tl.attach_midi_pitch_source(
                    &request.clip_id,
                    &request.source_clip_id,
                    request.take_id.as_deref(),
                    request.options.unwrap_or_default(),
                )
                .map_err(|error| invalid(format!("attach_midi_pitch_source rejected: {error}")))?;
                tl.sync_clip_takes_from_flat();
            }
            Operation::BakeMidiPitchSource {
                source_clip_id,
                take_id,
                expected_content_hash,
                target,
                name,
            } => {
                let source_clip_id = resolve(&ids, source_clip_id);
                let mut tl = lock(&draft);
                let target = match target
                    .unwrap_or(hifishifter_mcp_contract::MidiBakeTargetSpec::NewTrackBelow)
                {
                    hifishifter_mcp_contract::MidiBakeTargetSpec::SameTrack => {
                        hifishifter_kernel::state::BakeTarget::SameTrack
                    }
                    hifishifter_mcp_contract::MidiBakeTargetSpec::NewTrackAbove => {
                        hifishifter_kernel::state::BakeTarget::NewTrackAbove
                    }
                    hifishifter_mcp_contract::MidiBakeTargetSpec::NewTrackBelow => {
                        hifishifter_kernel::state::BakeTarget::NewTrackBelow
                    }
                };
                let request = BakePitchSourceRequest {
                    source_clip_id,
                    take_id: take_id.clone(),
                    target,
                    name: name.clone(),
                    expected_content_hash: expected_content_hash.clone(),
                };
                tl.validate_bake_midi_pitch_source(&request)
                    .map_err(|error| {
                        invalid(format!("bake_midi_pitch_source rejected: {error}"))
                    })?;
                tl.bake_midi_pitch_source(&request, name.as_deref().unwrap_or("Pitch Source"))
                    .map_err(|error| {
                        invalid(format!("bake_midi_pitch_source rejected: {error}"))
                    })?;
                tl.sync_clip_takes_from_flat();
            }
            Operation::GlueClips { clip_ids } => {
                if clip_ids.len() < 2 || clip_ids.len() > 256 {
                    return Err(invalid("glue_clips clip_ids must contain 2..256 entries"));
                }
                let resolved_ids: Vec<String> =
                    clip_ids.iter().map(|id| resolve(&ids, id)).collect();
                let mut unique = std::collections::HashSet::new();
                if resolved_ids.iter().any(|id| !unique.insert(id.clone())) {
                    return Err(invalid("glue_clips clip_ids must be distinct"));
                }
                let mut tl = lock(&draft);
                let mut glue_track: Option<String> = None;
                for id in &resolved_ids {
                    clip(&tl, id)?;
                    let found_track = tl
                        .clips
                        .iter()
                        .find(|clip| clip.id == *id)
                        .map(|clip| clip.track_id.clone())
                        .unwrap_or_default();
                    if let Some(expected) = &glue_track {
                        if &found_track != expected {
                            return Err(invalid(
                                "glue_clips requires all clips to be on the same track",
                            ));
                        }
                    } else {
                        glue_track = Some(found_track);
                    }
                }
                tl.glue_clips(&resolved_ids);
            }
            Operation::CloseTrackGaps { track_id, from_sec } => {
                let track_id = resolve(&ids, track_id);
                finite(*from_sec, 0.0, 86400.0, "from_sec")?;
                let mut tl = lock(&draft);
                track(&tl, &track_id)?;
                let moves = tl.close_track_gaps_moves(&track_id, *from_sec);
                if !moves.is_empty() {
                    tl.move_clips(&moves, move_linked);
                }
            }
            Operation::ReplaceClipSource {
                clip_ids,
                new_source_path,
                replace_same_source,
            } => {
                if clip_ids.is_empty() || clip_ids.len() > 256 {
                    return Err(invalid(
                        "replace_clip_source clip_ids must contain 1..256 entries",
                    ));
                }
                let resolved_ids: Vec<String> =
                    clip_ids.iter().map(|id| resolve(&ids, id)).collect();
                let mut tl = lock(&draft);
                for id in &resolved_ids {
                    clip(&tl, id)?;
                }
                tl.replace_clip_sources(
                    &resolved_ids,
                    new_source_path,
                    replace_same_source.unwrap_or(false),
                );
            }
            Operation::SetClipTakeReversed {
                clip_id,
                take_id,
                reversed,
            } => {
                let clip_id = resolve(&ids, clip_id);
                let mut tl = lock(&draft);
                clip(&tl, &clip_id)?;
                let Some(clip_ref) = tl.clips.iter().find(|clip| clip.id == clip_id) else {
                    return Err(Failure::new("CLIP_NOT_FOUND", clip_id));
                };
                if clip_ref.take(take_id).is_none() {
                    return Err(Failure::new("TAKE_NOT_FOUND", take_id.clone()));
                }
                tl.set_clip_take_reversed(&clip_id, take_id, *reversed)
                    .map_err(|error| {
                        invalid(format!("set_clip_take_reversed rejected: {error}"))
                    })?;
            }
            Operation::SetClipTakeChannelMode {
                clip_id,
                take_id,
                channel_mode,
            } => {
                if !(0..=4).contains(channel_mode) {
                    return Err(invalid(
                        "channel_mode must be 0 (normal), 1 (swap), 2 (mono mix), 3 (mono left) or 4 (mono right)",
                    ));
                }
                let clip_id = resolve(&ids, clip_id);
                let mut tl = lock(&draft);
                clip(&tl, &clip_id)?;
                let Some(clip_ref) = tl.clips.iter().find(|clip| clip.id == clip_id) else {
                    return Err(Failure::new("CLIP_NOT_FOUND", clip_id));
                };
                if clip_ref.take(take_id).is_none() {
                    return Err(Failure::new("TAKE_NOT_FOUND", take_id.clone()));
                }
                tl.set_clip_take_channel_mode(&clip_id, take_id, *channel_mode)
                    .map_err(|error| {
                        invalid(format!("set_clip_take_channel_mode rejected: {error}"))
                    })?;
            }
            Operation::RemoveClipSilence { clip_ids, options } => {
                if clip_ids.is_empty() || clip_ids.len() > 256 {
                    return Err(invalid(
                        "remove_clip_silence clip_ids must contain 1..256 entries",
                    ));
                }
                let resolved_ids: Vec<String> =
                    clip_ids.iter().map(|id| resolve(&ids, id)).collect();
                let snapshot = lock(&draft).clone();
                for id in &resolved_ids {
                    if !snapshot.clips.iter().any(|clip| clip.id == *id) {
                        return Err(Failure::new("CLIP_NOT_FOUND", id.clone()));
                    }
                }
                let Some(defaults) = surface.silence_detect_options() else {
                    return Err(unsupported_operation("remove_clip_silence"));
                };
                let payload = SilenceDetectOptionsPayload {
                    method: options.method.clone().unwrap_or(defaults.method),
                    threshold_db: options.threshold_db.unwrap_or(defaults.threshold_db),
                    adaptive: options.adaptive.unwrap_or(defaults.adaptive),
                    min_silence_ms: options.min_silence_ms.unwrap_or(defaults.min_silence_ms),
                    min_sound_ms: options.min_sound_ms.unwrap_or(defaults.min_sound_ms),
                    padding_ms: options.padding_ms.unwrap_or(defaults.padding_ms),
                    cut_fade_ms: options.cut_fade_ms.unwrap_or(defaults.cut_fade_ms),
                    action: options.action.clone().unwrap_or(defaults.action),
                    delete_silent_clips: options
                        .delete_silent_clips
                        .unwrap_or(defaults.delete_silent_clips),
                    sync_all_takes: options.sync_all_takes.unwrap_or(defaults.sync_all_takes),
                };
                if !matches!(payload.method.as_str(), "rms" | "peak" | "note_blocks") {
                    return Err(invalid(
                        "remove_clip_silence method must be rms, peak or note_blocks",
                    ));
                }
                if !matches!(payload.action.as_str(), "close" | "keep" | "split") {
                    return Err(invalid(
                        "remove_clip_silence action must be close, keep or split",
                    ));
                }
                if !(0.0..=2000.0).contains(&payload.min_silence_ms)
                    || !(0.0..=500.0).contains(&payload.min_sound_ms)
                    || !(0.0..=200.0).contains(&payload.padding_ms)
                    || !(0.0..=100.0).contains(&payload.cut_fade_ms)
                {
                    return Err(invalid(
                        "remove_clip_silence timing options are outside the supported range",
                    ));
                }
                let Some(reports) =
                    surface.analyze_clips_silence(&snapshot, &resolved_ids, &payload)
                else {
                    return Err(unsupported_operation("remove_clip_silence"));
                };
                let reports_ok = reports.iter().filter(|report| report.ok).count();
                let reports_failed = reports.len().saturating_sub(reports_ok);
                let effective_options = serde_json::to_value(&payload).unwrap_or(Value::Null);
                if reports_failed > 0 {
                    let reason = reports
                        .iter()
                        .find_map(|report| report.message.as_deref())
                        .unwrap_or("silence_analysis_failed")
                        .to_string();
                    let note_blocks = reason.starts_with("note_blocks");
                    let mut details = json!({
                        "operation": "remove_clip_silence",
                        "operation_index": operation_index,
                        "reason": reason,
                        "effective_options": effective_options,
                        "reports_ok": reports_ok,
                        "reports_failed": reports_failed,
                        "reports": reports,
                    });
                    let mut remedies = Vec::new();
                    if note_blocks {
                        details["argument_path"] = json!(format!(
                            "arguments.operations[{operation_index}].options.method"
                        ));
                        details["suggested_value"] = json!("rms");
                        remedies.push(Remedy::fix_argument(
                            "silence.note-blocks.use-rms",
                            "Set options.method to \"rms\" (decodes the audio) and re-run the edit.",
                            format!("arguments.operations[{operation_index}].options.method"),
                            Some(json!("rms")),
                        ));
                        remedies.push(Remedy::fix_argument(
                            "silence.note-blocks.use-peak",
                            "Set options.method to \"peak\" (decodes the audio) and re-run the edit.",
                            format!("arguments.operations[{operation_index}].options.method"),
                            Some(json!("peak")),
                        ));
                        remedies.push(Remedy::ask_user(
                            "silence.note-blocks.generate-in-app",
                            "Open the project in the App and generate note blocks for the clips, then retry with method \"note_blocks\".",
                        ));
                    } else {
                        remedies.push(Remedy::ask_user(
                            "silence.analysis-failed.ask-user",
                            "Inspect the per-clip report messages, fix the missing source or decoder issue, then retry.",
                        ));
                    }
                    return Err(Failure::new(
                        hifishifter_mcp_contract::McpErrorCode::PreflightBlocked.as_str(),
                        format!(
                            "remove_clip_silence blocked: {reports_failed} of {} clip report(s) failed",
                            reports.len()
                        ),
                    )
                    .with_details(details)
                    .with_remedies(remedies));
                }
                let per_clip: Vec<(String, Vec<(f64, f64)>)> = reports
                    .iter()
                    .filter(|report| report.ok && !report.regions.is_empty())
                    .map(|report| {
                        (
                            report.clip_id.clone(),
                            report
                                .regions
                                .iter()
                                .map(|region| (region.start_sec, region.end_sec))
                                .collect(),
                        )
                    })
                    .collect();
                if per_clip.is_empty() {
                    operation_receipts.push(json!({
                        "kind": "remove_clip_silence",
                        "clip_ids": resolved_ids,
                        "effective_options": effective_options,
                        "reports_ok": reports_ok,
                        "reports_failed": reports_failed,
                        "reports": reports,
                        "committed": false,
                        "reason": "no_silence_detected",
                    }));
                    continue;
                }
                operation_receipts.push(json!({
                    "kind": "remove_clip_silence",
                    "clip_ids": resolved_ids,
                    "effective_options": effective_options,
                    "reports_ok": reports_ok,
                    "reports_failed": reports_failed,
                    "reports": reports,
                    "committed": true,
                    "applied_clip_count": per_clip.len(),
                }));
                let action = match payload.action.as_str() {
                    "keep" => SilenceRemovalAction::Keep,
                    "split" => SilenceRemovalAction::Split,
                    _ => SilenceRemovalAction::Close,
                };
                let mut tl = lock(&draft);
                tl.apply_silence_removal(
                    &per_clip,
                    action,
                    payload.delete_silent_clips,
                    payload.cut_fade_ms.max(0.0) / 1000.0,
                    move_linked,
                );
            }
            Operation::ScanFakeStereo { clip_ids, dry_run } => {
                let is_dry_run = dry_run.unwrap_or(true);
                let mut tl = lock(&draft);
                match surface.scan_fake_stereo(&mut tl, clip_ids.as_deref(), is_dry_run) {
                    Some(Ok(receipt)) => operation_receipts.push(receipt),
                    Some(Err(error)) => return Err(error),
                    None => return Err(unsupported_operation("scan_fake_stereo")),
                }
            }
            Operation::SplitMidiClipTracks {
                clip_id,
                track_indices,
            } => {
                let clip_id = resolve(&ids, clip_id);
                let (source_path, start_sec, track_id, clip_name, pitch_source, project_bpm) = {
                    let tl = lock(&draft);
                    let Some(clip) = tl.clips.iter().find(|clip| clip.id == clip_id) else {
                        return Err(Failure::new("CLIP_NOT_FOUND", clip_id));
                    };
                    let Some(take) = clip.midi_take.as_ref() else {
                        return Err(Failure::new("NOT_A_MIDI_TAKE", "clip has no MIDI take"));
                    };
                    if take.source_path.trim().is_empty() {
                        return Err(invalid(
                            "split_midi_clip_tracks requires the original .mid source_path",
                        ));
                    }
                    (
                        take.source_path.clone(),
                        clip.start_sec,
                        clip.track_id.clone(),
                        clip.name.clone(),
                        take.pitch_source,
                        tl.bpm,
                    )
                };
                let parsed = hifishifter_kernel::midi_import::parse_midi_file(
                    Path::new(&source_path),
                    Some(project_bpm),
                )
                .map_err(|error| invalid(format!("MIDI parse failed: {error}")))?;
                let indices: Vec<usize> = if track_indices.is_empty() {
                    (0..parsed.track_data.len()).collect()
                } else {
                    track_indices
                        .iter()
                        .copied()
                        .filter(|index| *index < parsed.track_data.len())
                        .collect()
                };
                if indices.is_empty() {
                    return Err(invalid("no MIDI source tracks selected"));
                }
                let mut tl = lock(&draft);
                let mut created_clip_ids = Vec::new();
                let mut current_track_id = Some(track_id);
                for (position, index) in indices.iter().enumerate() {
                    let mut data = parsed.track_data[*index].clone();
                    if data.notes.is_empty() {
                        continue;
                    }
                    data.pitch_source = pitch_source;
                    data.preview.enabled = !pitch_source.enabled;
                    let track_label = if data.name.trim().is_empty() {
                        clip_name.clone()
                    } else {
                        format!("{} - {}", clip_name, data.name)
                    };
                    if position > 0 {
                        current_track_id =
                            Some(tl.add_track(Some(track_label.clone()), None, None));
                    }
                    let length = data.effective_length_sec().max(0.1);
                    let new_clip_id = tl.add_clip(
                        current_track_id.clone(),
                        Some(track_label),
                        Some(start_sec),
                        Some(length),
                        None,
                    );
                    if let Some(new_clip) = tl.clips.iter_mut().find(|clip| clip.id == new_clip_id)
                    {
                        new_clip.pitch_range = Some(hifishifter_kernel::models::PitchRange {
                            min: data.notes.iter().fold(127.0f32, |m, note| m.min(note.note)),
                            max: data.notes.iter().fold(0.0f32, |m, note| m.max(note.note)),
                        });
                        new_clip.color = if pitch_source.enabled {
                            "cyan".to_owned()
                        } else {
                            "blue".to_owned()
                        };
                        new_clip.source_path = None;
                        new_clip.source_path_relative = None;
                        new_clip.set_midi_take(data);
                    }
                    created_clip_ids.push(new_clip_id);
                }
                if created_clip_ids.is_empty() {
                    return Err(invalid("no notes found in selected MIDI tracks"));
                }
                tl.clips.retain(|clip| clip.id != clip_id);
                if tl.selected_clip_id.as_deref() == Some(clip_id.as_str()) {
                    tl.selected_clip_id = created_clip_ids.first().cloned();
                }
                tl.sync_clip_takes_from_flat();
            }
            Operation::ApplySyllablePlan { .. } | Operation::ApplyArrangementPlan { .. } => {
                return Err(invalid(
                    "plan operations must be expanded by the App MCP adapter before execution",
                ));
            }
        }
    }
    let result = draft
        .timeline
        .into_inner()
        .unwrap_or_else(|e| e.into_inner());
    Ok((
        result,
        json!(ids),
        normalization_receipts,
        operation_receipts,
    ))
}

fn curve_bounds(draft: &Draft, start: u32, count: usize) -> Result<()> {
    let tl = lock(draft);
    let max = tl.target_param_frames(tl.frame_period_ms());
    if count == 0
        || count > 200_000
        || (start as usize)
            .checked_add(count)
            .is_none_or(|end| end > max)
    {
        return Err(invalid("curve range exceeds project or sample budget"));
    }
    Ok(())
}
/// A pitch transform needs at least one voiced source frame in the window.
///
/// The context fields let an agent point at the exact range. When
/// `suggest_include_unvoiced` is true the first remedy is a machine-applicable
/// `fix_argument` that lets the same transform write every frame; `ask_user`
/// stays as the fallback. `ShiftToNote` cannot use that escape hatch because it
/// still needs a voiced median, so it passes `false`.
fn pitch_unavailable_failure(
    track_id: &str,
    param: &str,
    start: f64,
    end: f64,
    operation_index: usize,
    suggest_include_unvoiced: bool,
) -> Failure {
    let argument_path = format!("arguments.operations[{operation_index}].include_unvoiced");
    let mut details = json!({
        "track_id": track_id,
        "param": param,
        "start_sec": start,
        "end_sec": end,
        "operation_index": operation_index,
    });
    let mut remedies = Vec::new();
    if suggest_include_unvoiced {
        details["argument_path"] = json!(argument_path);
        details["suggested_value"] = json!(true);
        remedies.push(Remedy::fix_argument(
            "pitch.no-voiced-source.include-unvoiced",
            "Allow this pitch transform to write every frame, including unvoiced frames, then re-run the preflight.",
            argument_path,
            Some(json!(true)),
        ));
    }
    remedies.push(Remedy::ask_user(
        "pitch.no-voiced-source.skip-or-replace",
        "Ask the user whether to skip this range or replace its source before retrying.",
    ));
    Failure::new("PITCH_UNAVAILABLE", "no voiced source pitch in range")
        .with_reason("no_voiced_source_pitch")
        .with_details(details)
        .with_remedies(remedies)
}

#[allow(clippy::too_many_arguments)]
fn transform_curve(
    draft: &Draft,
    id: &str,
    param: &str,
    start: f64,
    end: f64,
    transform: &CurveTransform,
    include_unvoiced: bool,
    operation_index: usize,
    aliases: &HashMap<String, String>,
) -> Result<Value> {
    finite(start, 0.0, 86400.0, "start_sec")?;
    finite(end, 0.0, 86400.0, "end_sec")?;
    if end <= start {
        return Err(invalid("end_sec must exceed start_sec"));
    }
    if include_unvoiced && param != "pitch" {
        return Err(invalid("include_unvoiced only applies to pitch")
            .with_reason("include_unvoiced_only_applies_to_pitch")
            .with_details(json!({
                "argument_path": format!("arguments.operations[{operation_index}].include_unvoiced"),
                "param": param,
                "suggested_value": false,
            })));
    }
    let descriptor = parameter_at(
        &lock(draft),
        id,
        param,
        true,
        Some(operation_index),
        Some(aliases),
    )?;
    if param == "pitch" {
        let mut detached = lock(draft);
        let root = detached
            .resolve_root_track_id(id)
            .ok_or_else(|| invalid("unknown pitch track"))?;
        if detached.clips.iter().any(|c| {
            c.source_path.is_some()
                && c.start_sec < end
                && c.start_sec + c.length_sec > start
                && detached.resolve_root_track_id(&c.track_id).as_deref() == Some(root.as_str())
        }) {
            hifishifter_kernel::pitch_clip::prepare_draft_pitch(&mut detached, &root);
        }
    }
    let fp = lock(draft).frame_period_ms();
    let first = (start * 1000.0 / fp).ceil() as u32;
    let last = (end * 1000.0 / fp).ceil() as u32;
    let count = last.saturating_sub(first);
    curve_bounds(draft, first, count as usize)?;
    let frames = params::get_param_frames(
        draft,
        id.into(),
        param.into(),
        first,
        count,
        None,
        Some(false),
        Some(true),
    );
    if frames.analysis_pending == Some(true) {
        return Err(Failure::new(
            "ANALYSIS_PENDING",
            "source analysis has not finished; query the curve again after App analysis completes",
        ));
    }
    if !frames.ok || frames.edit.len() != count as usize {
        return Err(Failure::new("ANALYSIS_PENDING", "curve data is not ready"));
    }
    let pitch = param == "pitch";
    let mut values = frames.edit.clone();
    let mut present = vec![true; values.len()];
    let mut voiced: Vec<f32> = frames
        .orig
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    voiced.sort_by(f32::total_cmp);
    let median = voiced.get(voiced.len() / 2).copied();
    let total_span_sec = (values.len() as f64) * (fp / 1000.0);
    if let CurveTransform::Vibrato {
        rate_hz,
        depth,
        phase_deg,
        attack_sec,
        release_sec,
    } = transform
    {
        finite(*rate_hz as f64, 0.1, 30.0, "rate_hz")?;
        let depth_max = if param == "pitch" { 12.0 } else { 2400.0 };
        finite(*depth as f64, 0.0, depth_max, "depth")?;
        if let Some(ph) = phase_deg {
            finite(*ph as f64, -3600.0, 3600.0, "phase_deg")?;
        }
        if let Some(att) = attack_sec {
            finite(*att as f64, 0.0, 60.0, "attack_sec")?;
        }
        if let Some(rel) = release_sec {
            finite(*rel as f64, 0.0, 60.0, "release_sec")?;
        }
    }
    if let CurveTransform::Smooth { window_frames } = transform {
        if *window_frames == 0 || *window_frames > 201 {
            return Err(invalid("window_frames must be in 1..=201"));
        }
    }
    if let CurveTransform::Contour { points } = transform {
        if !(2..=256).contains(&points.len()) {
            return Err(invalid("contour points must contain 2..=256 anchors"));
        }
        let frame_sec = fp / 1000.0;
        if (points[0].time_sec - start).abs() > frame_sec
            || (points[points.len() - 1].time_sec - end).abs() > frame_sec
        {
            return Err(invalid(
                "contour endpoints must match start_sec and end_sec",
            ));
        }
        let mut previous = start - frame_sec;
        for point in points {
            finite(point.time_sec, start - 1e-9, end + 1e-9, "contour time_sec")?;
            if point.time_sec <= previous {
                return Err(invalid("contour points must be strictly time-ordered"));
            }
            finite(
                point.value as f64,
                -1_000_000.0,
                1_000_000.0,
                "contour value",
            )?;
            previous = point.time_sec;
        }
    }

    let source_edit = values.clone();
    for i in 0..values.len() {
        if pitch && !include_unvoiced && frames.orig.get(i).copied().unwrap_or(0.0) <= 0.0 {
            values[i] = 0.0;
            present[i] = false;
            continue;
        }
        let t_norm = i as f32 / (values.len().saturating_sub(1).max(1) as f32);
        values[i] = match transform {
            CurveTransform::Set { value } => *value,
            CurveTransform::Ramp { from, to } => from + (to - from) * t_norm,
            CurveTransform::HermiteTransition { from, to } => {
                let smooth_t = t_norm * t_norm * (3.0 - 2.0 * t_norm);
                from + (to - from) * smooth_t
            }
            CurveTransform::Contour { points } => {
                let at_sec = (first + i as u32) as f64 * (fp / 1000.0);
                contour_value(points, at_sec)
            }
            CurveTransform::Shift { amount } => values[i] + amount,
            CurveTransform::ShiftToNote { target_midi } => {
                if !pitch {
                    return Err(invalid("shift_to_note requires pitch"));
                }
                frames.orig[i] + target_midi
                    - median.ok_or_else(|| {
                        pitch_unavailable_failure(id, param, start, end, operation_index, false)
                    })?
            }
            CurveTransform::FlattenToNote { target_midi } => {
                if !pitch {
                    return Err(invalid("flatten_to_note requires pitch"));
                }
                *target_midi
            }
            CurveTransform::Vibrato {
                rate_hz,
                depth,
                phase_deg,
                attack_sec,
                release_sec,
            } => {
                let local_sec = (i as f64) * (fp / 1000.0);
                let rem_sec = (total_span_sec - local_sec).max(0.0);
                let att_env = match attack_sec {
                    Some(a) if *a > 1e-6 => (local_sec / (*a as f64)).clamp(0.0, 1.0),
                    _ => 1.0,
                };
                let rel_env = match release_sec {
                    Some(r) if *r > 1e-6 => (rem_sec / (*r as f64)).clamp(0.0, 1.0),
                    _ => 1.0,
                };
                let phase_rad = (phase_deg.unwrap_or(0.0) as f64).to_radians()
                    + std::f64::consts::TAU * (*rate_hz as f64) * local_sec;
                source_edit[i] + ((*depth as f64) * att_env * rel_env * phase_rad.sin()) as f32
            }
            CurveTransform::Smooth { window_frames } => {
                let half = (*window_frames as usize) / 2;
                let lo = i.saturating_sub(half);
                let hi = (i + half).min(source_edit.len().saturating_sub(1));
                let mut acc = 0.0f64;
                let mut n = 0usize;
                for (j, &sample) in source_edit.iter().enumerate().take(hi + 1).skip(lo) {
                    if pitch
                        && !include_unvoiced
                        && frames.orig.get(j).copied().unwrap_or(0.0) <= 0.0
                    {
                        continue;
                    }
                    if sample.is_finite() {
                        acc += sample as f64;
                        n += 1;
                    }
                }
                if n > 0 {
                    (acc / n as f64) as f32
                } else {
                    source_edit[i]
                }
            }
        };
    }
    if pitch && voiced.is_empty() && !include_unvoiced {
        return Err(pitch_unavailable_failure(
            id,
            param,
            start,
            end,
            operation_index,
            true,
        ));
    }
    let checked: Vec<f32> = values
        .iter()
        .zip(&present)
        .filter_map(|(v, p)| p.then_some(*v))
        .collect();
    values_allowed(&descriptor, &checked)?;
    let written_frames = present.iter().filter(|present| **present).count();
    let skipped_unvoiced_frames = present.len() - written_frames;
    check_reply(params::set_param_frames_with_present(
        draft,
        id.into(),
        param.into(),
        first,
        values,
        Some(present),
        Some(false),
    ))?;
    let transform_mode = serde_json::to_value(transform)
        .ok()
        .and_then(|value| value.get("mode").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_default();
    let end_frame = first + count;
    Ok(json!({
        "kind": "curve_transform",
        "operation": "transform_curve",
        "transform_mode": transform_mode,
        "track_id": id,
        "param": param,
        "start_frame": first,
        "frame_count": count,
        "end_frame": end_frame,
        "range_sec": [
            f64::from(first) * fp / 1000.0,
            f64::from(end_frame) * fp / 1000.0,
        ],
        "written_frames": written_frames,
        "skipped_unvoiced_frames": skipped_unvoiced_frames,
        "frame_period_ms": fp,
    }))
}

fn contour_value(points: &[CurveAnchor], time_sec: f64) -> f32 {
    let Some(segment) = points.windows(2).find(|pair| time_sec <= pair[1].time_sec) else {
        return points.last().map_or(0.0, |point| point.value);
    };
    let left = &segment[0];
    let right = &segment[1];
    let t = ((time_sec - left.time_sec) / (right.time_sec - left.time_sec)).clamp(0.0, 1.0) as f32;
    let shaped_t = match left.shape_to_next.unwrap_or(CurveSegmentShape::SmoothStep) {
        CurveSegmentShape::Linear => t,
        CurveSegmentShape::SmoothStep => t * t * (3.0 - 2.0 * t),
    };
    left.value + (right.value - left.value) * shaped_t
}

#[cfg(test)]
#[path = "draft_tests.rs"]
mod tests;
