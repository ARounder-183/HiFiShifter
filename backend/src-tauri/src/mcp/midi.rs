//! MIDI-specific MCP adapter helpers.
//!
//! The MCP contract uses snake_case DTOs and content-hash guarded edits; the
//! kernel uses its own edit types. Keep the conversion and validation here so
//! `draft.rs`/`editor.rs` do not hand-match raw JSON.

use super::draft::Failure;
use hifishifter_kernel::{
    midi_edit::{MidiEditOp, MidiEditPatch, MidiNoteUpdate},
    midi_import::MidiNoteEvent,
    midi_take::{
        MidiExpressionEvent, MidiExpressionKind, MidiFlattenMode, MidiTakeData, PitchSourceOptions,
    },
    state::{Clip, ClipTake, TimelineState},
};
use hifishifter_mcp::{
    McpErrorCode, MidiEditOpSpec, MidiExpressionEventSpec, MidiExpressionKindSpec,
    MidiFlattenModeSpec, MidiNoteBpmModeSpec, MidiNoteSpec, MidiNoteUpdateSpec,
    MidiPitchSourceOptionsSpec, MAX_MIDI_EXPRESSION_PER_FILE, MAX_MIDI_FILE_BYTES,
    MAX_MIDI_NOTES_PER_FILE, MAX_MIDI_TRACKS, MIDI_MAX_EXPRESSION_EVENTS_PER_EDIT,
    MIDI_MAX_NAME_BYTES, MIDI_MAX_NOTES_PER_EDIT, MIDI_MAX_SEC,
};
use serde_json::{json, Value};
use std::{fs, path::Path};

fn invalid(message: impl Into<String>) -> Failure {
    Failure::new(McpErrorCode::InvalidArgument.as_str(), message)
}

/// Resolve one MIDI take without going through the command layer.
pub(super) fn select_midi_take<'a>(
    timeline: &'a TimelineState,
    clip_id: &str,
    take_id: Option<&str>,
) -> Result<(&'a Clip, &'a ClipTake, &'a MidiTakeData), Failure> {
    let clip = timeline
        .clips
        .iter()
        .find(|clip| clip.id == clip_id)
        .ok_or_else(|| {
            Failure::new(
                McpErrorCode::ClipNotFound.as_str(),
                format!("clip '{clip_id}' not found"),
            )
        })?;
    let take = match take_id.filter(|id| !id.is_empty()) {
        Some(id) => clip
            .takes
            .iter()
            .find(|take| take.id == id)
            .ok_or_else(|| {
                Failure::new(
                    McpErrorCode::TakeNotFound.as_str(),
                    format!("take '{id}' not found in clip '{clip_id}'"),
                )
            })?,
        None => clip
            .takes
            .get(
                clip.active_take_index()
                    .min(clip.takes.len().saturating_sub(1)),
            )
            .ok_or_else(|| {
                Failure::new(
                    McpErrorCode::TakeNotFound.as_str(),
                    format!("clip '{clip_id}' has no take"),
                )
            })?,
    };
    let data = take.midi_take.as_ref().ok_or_else(|| {
        Failure::new(
            McpErrorCode::NotAMidiTake.as_str(),
            format!("take '{}' is not a MIDI take", take.id),
        )
    })?;
    Ok((clip, take, data))
}

fn take_snapshot(
    timeline: &TimelineState,
    clip_id: &str,
    take_id: Option<&str>,
) -> Result<hifishifter_kernel::state::MidiTakeSnapshot, Failure> {
    // Pre-validate so a missing clip/take/non-MIDI take gets the correct code
    // without classifying the kernel's String error.
    select_midi_take(timeline, clip_id, take_id)?;
    timeline
        .midi_take_snapshot(clip_id, take_id)
        .map_err(|error| {
            Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                format!("MIDI take snapshot failed: {error}"),
            )
        })
}

/// Snapshot plus content-hash compare-and-swap. A mismatch is returned as
/// `MIDI_CONTENT_CONFLICT` with the current hash so the caller can re-read.
pub(super) fn snapshot_with_hash(
    timeline: &TimelineState,
    clip_id: &str,
    take_id: Option<&str>,
    expected_content_hash: &str,
) -> Result<hifishifter_kernel::state::MidiTakeSnapshot, Failure> {
    let snapshot = take_snapshot(timeline, clip_id, take_id)?;
    if snapshot.content_hash != expected_content_hash {
        return Err(Failure::new(
            McpErrorCode::MidiContentConflict.as_str(),
            "the MIDI take content changed since the hash was read; re-read it and retry",
        )
        .with_details(json!({
            "clip_id": clip_id,
            "take_id": snapshot.take_id,
            "expected_content_hash": expected_content_hash,
            "current_content_hash": snapshot.content_hash,
        })));
    }
    Ok(snapshot)
}

/// `hfs_query(kind="midi_take")`: metadata only, never an unbounded note array.
pub(super) fn query_take(
    timeline: &TimelineState,
    clip_id: &str,
    take_id: Option<&str>,
) -> Result<Value, Failure> {
    let (clip, take, _) = select_midi_take(timeline, clip_id, take_id)?;
    let snapshot = take_snapshot(timeline, clip_id, take_id)?;
    let data = &snapshot.data;
    Ok(json!({
        "clip_id": snapshot.clip_id,
        "track_id": clip.track_id,
        "take_id": snapshot.take_id,
        "is_active": clip.takes.get(clip.active_take_index()).is_some_and(|active| active.id == take.id),
        "name": data.name,
        "content_hash": snapshot.content_hash,
        "length_sec": data.length_sec,
        "note_count": data.notes.len(),
        "expression_count": data.expression.len(),
        "pitch_source_note_count": snapshot.pitch_source_notes.len(),
        "pitch_source": data.pitch_source,
        "pitch_target": data.pitch_target,
        "preview": data.preview,
        "expression_round_trip": snapshot.expression_round_trip,
        "source_bpm": data.source_bpm,
        "ticks_per_beat": data.ticks_per_beat,
        "pitch_bend_ranges": data.pitch_bend_ranges,
        "source_path": data.source_path,
        "tempo_map_count": data.tempo_map.len(),
        "time_signature_count": data.time_signatures.len(),
        "key_signature_count": data.key_signatures.len(),
    }))
}

/// `hfs_query(kind="midi_notes")`: a page of normalized notes. The `index`
/// field is the global note index used by `edit_midi_take` / `keep_indices`.
pub(super) fn query_notes(
    timeline: &TimelineState,
    clip_id: &str,
    take_id: Option<&str>,
    offset: usize,
    limit: usize,
) -> Result<Value, Failure> {
    let snapshot = take_snapshot(timeline, clip_id, take_id)?;
    let total = snapshot.data.notes.len();
    let start = offset.min(total);
    let end = start.saturating_add(limit).min(total);
    let notes: Vec<Value> = snapshot.data.notes[start..end]
        .iter()
        .enumerate()
        .map(|(relative, note)| {
            let mut value = serde_json::to_value(note).unwrap_or(Value::Null);
            if let Some(object) = value.as_object_mut() {
                object.insert("index".into(), json!(start + relative));
            }
            value
        })
        .collect();
    Ok(json!({
        "clip_id": snapshot.clip_id,
        "take_id": snapshot.take_id,
        "content_hash": snapshot.content_hash,
        "total": total,
        "offset": offset,
        "returned": notes.len(),
        "has_more": end < total,
        "notes": notes,
    }))
}

/// `hfs_query(kind="midi_expression")`: a page of expression/CC events.
pub(super) fn query_expression(
    timeline: &TimelineState,
    clip_id: &str,
    take_id: Option<&str>,
    offset: usize,
    limit: usize,
) -> Result<Value, Failure> {
    let snapshot = take_snapshot(timeline, clip_id, take_id)?;
    let total = snapshot.data.expression.len();
    let start = offset.min(total);
    let end = start.saturating_add(limit).min(total);
    let events: Vec<Value> = snapshot.data.expression[start..end]
        .iter()
        .enumerate()
        .map(|(relative, event)| {
            let mut value = serde_json::to_value(event).unwrap_or(Value::Null);
            if let Some(object) = value.as_object_mut() {
                object.insert("index".into(), json!(start + relative));
            }
            value
        })
        .collect();
    Ok(json!({
        "clip_id": snapshot.clip_id,
        "take_id": snapshot.take_id,
        "content_hash": snapshot.content_hash,
        "total": total,
        "offset": offset,
        "returned": events.len(),
        "has_more": end < total,
        "events": events,
    }))
}

fn note_field_error(field: &str, reason: &str, value: Value) -> Failure {
    invalid(format!("midi note field '{field}' {reason}"))
        .with_details(json!({"field": field, "reason": reason, "value": value}))
}

pub(super) fn note_from_spec(spec: &MidiNoteSpec) -> Result<MidiNoteEvent, Failure> {
    if !spec.start_sec.is_finite() || spec.start_sec < 0.0 {
        return Err(note_field_error(
            "start_sec",
            "must be finite and >= 0 (take source-domain seconds)",
            json!(spec.start_sec),
        ));
    }
    if !spec.end_sec.is_finite() || spec.end_sec <= spec.start_sec {
        return Err(note_field_error(
            "end_sec",
            "must be finite and greater than start_sec",
            json!(spec.end_sec),
        ));
    }
    if spec.end_sec > MIDI_MAX_SEC {
        return Err(note_field_error(
            "end_sec",
            "exceeds the 86400 second MIDI take limit",
            json!(spec.end_sec),
        ));
    }
    if !spec.note.is_finite() || !(0.0..=127.0).contains(&spec.note) {
        return Err(note_field_error(
            "note",
            "must be finite and in [0, 127]",
            json!(spec.note),
        ));
    }
    if spec.velocity > 127 {
        return Err(note_field_error(
            "velocity",
            "must be in [0, 127]",
            json!(spec.velocity),
        ));
    }
    if spec.channel >= 16 {
        return Err(note_field_error(
            "channel",
            "must be in [0, 15]",
            json!(spec.channel),
        ));
    }
    if spec.release_velocity > 127 {
        return Err(note_field_error(
            "release_velocity",
            "must be in [0, 127]",
            json!(spec.release_velocity),
        ));
    }
    Ok(MidiNoteEvent {
        start_sec: spec.start_sec,
        end_sec: spec.end_sec,
        note: spec.note,
        velocity: spec.velocity,
        channel: spec.channel,
        muted: spec.muted,
        release_velocity: spec.release_velocity,
    })
}

fn expression_field_error(field: &str, reason: &str, value: Value) -> Failure {
    invalid(format!("midi expression field '{field}' {reason}"))
        .with_details(json!({"field": field, "reason": reason, "value": value}))
}

pub(super) fn expression_from_spec(
    spec: &MidiExpressionEventSpec,
) -> Result<MidiExpressionEvent, Failure> {
    if !spec.time_sec.is_finite() || spec.time_sec < 0.0 || spec.time_sec > MIDI_MAX_SEC {
        return Err(expression_field_error(
            "time_sec",
            "must be finite and in [0, 86400] (take source-domain seconds)",
            json!(spec.time_sec),
        ));
    }
    let kind = match &spec.kind {
        MidiExpressionKindSpec::ControlChange {
            channel,
            controller,
            value,
        } => {
            if *channel >= 16 || *controller > 127 || *value > 127 {
                return Err(expression_field_error(
                    "kind.control_change",
                    "requires channel 0..15, controller 0..127, value 0..127",
                    json!(spec.kind),
                ));
            }
            MidiExpressionKind::ControlChange {
                channel: *channel,
                controller: *controller,
                value: *value,
            }
        }
        MidiExpressionKindSpec::PitchBend { channel, value } => {
            if *channel >= 16 || !(-8192..=8191).contains(value) {
                return Err(expression_field_error(
                    "kind.pitch_bend",
                    "requires channel 0..15 and value -8192..8191",
                    json!(spec.kind),
                ));
            }
            MidiExpressionKind::PitchBend {
                channel: *channel,
                value: *value,
            }
        }
        MidiExpressionKindSpec::ProgramChange { channel, program } => {
            if *channel >= 16 || *program > 127 {
                return Err(expression_field_error(
                    "kind.program_change",
                    "requires channel 0..15 and program 0..127",
                    json!(spec.kind),
                ));
            }
            MidiExpressionKind::ProgramChange {
                channel: *channel,
                program: *program,
            }
        }
        MidiExpressionKindSpec::ChannelAftertouch { channel, value } => {
            if *channel >= 16 || *value > 127 {
                return Err(expression_field_error(
                    "kind.channel_aftertouch",
                    "requires channel 0..15 and value 0..127",
                    json!(spec.kind),
                ));
            }
            MidiExpressionKind::ChannelAftertouch {
                channel: *channel,
                value: *value,
            }
        }
        MidiExpressionKindSpec::PolyAftertouch {
            channel,
            key,
            value,
        } => {
            if *channel >= 16 || *key > 127 || *value > 127 {
                return Err(expression_field_error(
                    "kind.poly_aftertouch",
                    "requires channel 0..15 and key/value 0..127",
                    json!(spec.kind),
                ));
            }
            MidiExpressionKind::PolyAftertouch {
                channel: *channel,
                key: *key,
                value: *value,
            }
        }
        MidiExpressionKindSpec::SysEx { data } => {
            if data.len() > 65_536 {
                return Err(expression_field_error(
                    "kind.sysex.data",
                    "must contain at most 65536 bytes",
                    json!(data.len()),
                ));
            }
            MidiExpressionKind::SysEx { data: data.clone() }
        }
        MidiExpressionKindSpec::Meta { kind, data } => {
            if data.len() > 65_536 {
                return Err(expression_field_error(
                    "kind.meta.data",
                    "must contain at most 65536 bytes",
                    json!(data.len()),
                ));
            }
            MidiExpressionKind::Meta {
                kind: *kind,
                data: data.clone(),
            }
        }
        MidiExpressionKindSpec::Raw { data } => {
            if data.len() > 65_536 {
                return Err(expression_field_error(
                    "kind.raw.data",
                    "must contain at most 65536 bytes",
                    json!(data.len()),
                ));
            }
            MidiExpressionKind::Raw { data: data.clone() }
        }
    };
    Ok(MidiExpressionEvent {
        time_sec: spec.time_sec,
        kind,
    })
}

fn note_update_from_spec(spec: &MidiNoteUpdateSpec) -> Result<MidiNoteUpdate, Failure> {
    Ok(MidiNoteUpdate {
        index: spec.index,
        note: note_from_spec(&spec.note)?,
    })
}

/// Convert the public snake_case edit ops into the kernel patch type.
pub(super) fn edit_patch_from_spec(
    expected_content_hash: String,
    ops: &[MidiEditOpSpec],
) -> Result<MidiEditPatch, Failure> {
    let mut converted = Vec::with_capacity(ops.len());
    for op in ops {
        let op = match op {
            MidiEditOpSpec::InsertNotes { notes } => MidiEditOp::InsertNotes {
                notes: notes
                    .iter()
                    .map(note_from_spec)
                    .collect::<Result<Vec<_>, _>>()?,
            },
            MidiEditOpSpec::RemoveNotes { indices } => MidiEditOp::RemoveNotes {
                indices: indices.clone(),
            },
            MidiEditOpSpec::UpdateNotes { updates } => MidiEditOp::UpdateNotes {
                updates: updates
                    .iter()
                    .map(note_update_from_spec)
                    .collect::<Result<Vec<_>, _>>()?,
            },
            MidiEditOpSpec::ReplaceNotes { notes } => MidiEditOp::ReplaceNotes {
                notes: notes
                    .iter()
                    .map(note_from_spec)
                    .collect::<Result<Vec<_>, _>>()?,
            },
            MidiEditOpSpec::SetExpression { expression } => MidiEditOp::SetExpression {
                expression: expression
                    .iter()
                    .map(expression_from_spec)
                    .collect::<Result<Vec<_>, _>>()?,
            },
            MidiEditOpSpec::SetLength { length_sec } => {
                if !length_sec.is_finite() || *length_sec < 0.0 || *length_sec > MIDI_MAX_SEC {
                    return Err(
                        invalid("set_length.length_sec must be finite and in [0, 86400]")
                            .with_details(json!({
                                "field": "length_sec",
                                "value": length_sec,
                            })),
                    );
                }
                MidiEditOp::SetLength {
                    length_sec: *length_sec,
                }
            }
            MidiEditOpSpec::SetName { name } => {
                if name.len() > MIDI_MAX_NAME_BYTES {
                    return Err(
                        invalid("set_name.name exceeds 512 bytes").with_details(json!({
                            "field": "name",
                            "bytes": name.len(),
                            "max_bytes": MIDI_MAX_NAME_BYTES,
                        })),
                    );
                }
                MidiEditOp::SetName { name: name.clone() }
            }
        };
        converted.push(op);
    }
    Ok(MidiEditPatch {
        expected_hash: expected_content_hash,
        ops: converted,
        step: None,
    })
}

pub(super) fn options_from_spec(spec: &MidiPitchSourceOptionsSpec) -> PitchSourceOptions {
    PitchSourceOptions {
        channels: spec.channels,
        flatten: match spec.flatten {
            MidiFlattenModeSpec::Highest => MidiFlattenMode::Highest,
            MidiFlattenModeSpec::Lowest => MidiFlattenMode::Lowest,
        },
        fill_gaps: spec.fill_gaps,
    }
}

/// Parse a local .mid file with explicit MCP budgets. The parser itself has
/// conservative limits; these checks also map over-budget files to the stable
/// resource code before any project mutation.
pub(super) fn parse_midi_for_mcp(
    path: &Path,
    project_bpm: f64,
) -> Result<hifishifter_kernel::midi_import::MidiParseResult, Failure> {
    let metadata = fs::metadata(path).map_err(|error| {
        Failure::new(
            McpErrorCode::IoError.as_str(),
            format!("cannot read MIDI file '{}': {error}", path.display()),
        )
    })?;
    if metadata.len() > MAX_MIDI_FILE_BYTES {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            format!(
                "MIDI file is {} bytes; the MCP limit is {MAX_MIDI_FILE_BYTES} bytes",
                metadata.len()
            ),
        )
        .with_details(json!({
            "reason": "midi_budget_exceeded",
            "scope": "file_bytes",
            "requested": metadata.len(),
            "limit": MAX_MIDI_FILE_BYTES
        })));
    }
    let parsed = hifishifter_kernel::midi_import::parse_midi_file(path, Some(project_bpm))
        .map_err(|error| {
            // The kernel parser returns stable sentinel strings for its budget
            // refusals; compare exactly instead of substring classification.
            let budget = matches!(
                error.as_str(),
                "midi_too_large"
                    | "midi_track_budget_exceeded"
                    | "midi_event_budget_exceeded"
                    | "midi_note_budget_exceeded"
            );
            let code = if budget {
                McpErrorCode::McpResourceLimit.as_str()
            } else {
                McpErrorCode::InvalidArgument.as_str()
            };
            Failure::new(code, format!("cannot parse MIDI file: {error}")).with_details(json!({
                "reason": if budget { "midi_budget_exceeded" } else { "invalid_midi_file" }
            }))
        })?;
    if parsed.tracks.len() > MAX_MIDI_TRACKS {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            format!("MIDI track count exceeds {MAX_MIDI_TRACKS}"),
        )
        .with_details(json!({
            "reason": "midi_budget_exceeded",
            "scope": "tracks",
            "requested": parsed.tracks.len(),
            "limit": MAX_MIDI_TRACKS
        })));
    }
    let note_count: usize = parsed.track_data.iter().map(|data| data.notes.len()).sum();
    if note_count > MAX_MIDI_NOTES_PER_FILE {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            format!("MIDI note count {note_count} exceeds {MAX_MIDI_NOTES_PER_FILE}"),
        )
        .with_details(json!({
            "reason": "midi_budget_exceeded",
            "scope": "notes",
            "requested": note_count,
            "limit": MAX_MIDI_NOTES_PER_FILE
        })));
    }
    let expression_count: usize = parsed
        .track_data
        .iter()
        .map(|data| data.expression.len())
        .sum();
    if expression_count > MAX_MIDI_EXPRESSION_PER_FILE {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            format!(
                "MIDI expression event count {expression_count} exceeds {MAX_MIDI_EXPRESSION_PER_FILE}"
            ),
        )
        .with_details(json!({
            "reason": "midi_budget_exceeded",
            "scope": "expression_events",
            "requested": expression_count,
            "limit": MAX_MIDI_EXPRESSION_PER_FILE
        })));
    }
    Ok(parsed)
}

/// Turn a parsed .mid into MidiTakeData values using the same time scaling and
/// merge semantics as the GUI importer. `merge` follows the caller's explicit
/// option; when false only the first non-empty selected track is used.
pub(super) fn prepare_imported_takes(
    parsed: &hifishifter_kernel::midi_import::MidiParseResult,
    track_indices: &[usize],
    merge: bool,
    note_bpm_mode: Option<MidiNoteBpmModeSpec>,
    specified_bpm: Option<f64>,
    project_bpm: f64,
    close_leading_gap: bool,
    as_pitch_source: bool,
    name: Option<&str>,
    source_path: &str,
) -> Result<Vec<MidiTakeData>, Failure> {
    let indices: Vec<usize> = if track_indices.is_empty() {
        (0..parsed.track_data.len()).collect()
    } else {
        let mut out = Vec::new();
        for index in track_indices {
            if *index >= parsed.track_data.len() {
                return Err(Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    format!(
                        "track_indices contains {index}, but the file has {} tracks",
                        parsed.track_data.len()
                    ),
                ));
            }
            if !out.contains(index) {
                out.push(*index);
            }
        }
        out
    };
    if indices.is_empty() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "no MIDI tracks selected",
        ));
    }
    let target_bpm = match note_bpm_mode.unwrap_or(MidiNoteBpmModeSpec::Midi) {
        MidiNoteBpmModeSpec::Midi => None,
        MidiNoteBpmModeSpec::Project => Some(project_bpm),
        MidiNoteBpmModeSpec::Specified => specified_bpm.filter(|bpm| bpm.is_finite() && *bpm > 0.0),
    };
    if matches!(note_bpm_mode, Some(MidiNoteBpmModeSpec::Specified)) && target_bpm.is_none() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "note_bpm_mode=specified requires a finite specified_bpm > 0",
        ));
    }
    let scale: Option<f64> = target_bpm.and_then(|target| {
        let factor = parsed.initial_bpm / target;
        (factor.is_finite() && factor > 0.0).then_some(factor)
    });
    let mut selected: Vec<MidiTakeData> = indices
        .iter()
        .filter_map(|index| parsed.track_data.get(*index).cloned())
        .filter(|data| !data.notes.is_empty() || data.length_sec > 0.0)
        .collect();
    if selected.is_empty() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "selected MIDI tracks contain no notes",
        ));
    }
    if let Some(factor) = scale {
        for data in &mut selected {
            data.scale_time(factor);
        }
    }
    let stem = Path::new(source_path)
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("MIDI")
        .to_string();
    if merge {
        let mut merged = MidiTakeData::default();
        for data in &selected {
            merged.merge_from(data, 0.0);
        }
        if merged.notes.is_empty() {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "selected MIDI tracks contain no notes",
            ));
        }
        if close_leading_gap {
            merged.trim_leading_silence();
        }
        merged.name = name.map(str::to_owned).unwrap_or(stem);
        merged.source_path = source_path.to_owned();
        merged.pitch_source = if as_pitch_source {
            hifishifter_kernel::midi_take::PitchSourceState::enabled_with(
                PitchSourceOptions::default(),
            )
        } else {
            Default::default()
        };
        merged.preview.enabled = !as_pitch_source;
        merged.refresh_hash();
        selected = vec![merged];
    } else {
        let mut out = Vec::with_capacity(selected.len());
        for (position, mut data) in selected.into_iter().enumerate() {
            if close_leading_gap {
                data.trim_leading_silence();
            }
            data.source_path = source_path.to_owned();
            data.pitch_source = if as_pitch_source {
                hifishifter_kernel::midi_take::PitchSourceState::enabled_with(
                    PitchSourceOptions::default(),
                )
            } else {
                Default::default()
            };
            data.preview.enabled = !as_pitch_source;
            if let Some(name) = name {
                data.name = if position == 0 {
                    name.to_owned()
                } else if data.name.trim().is_empty() {
                    format!("{name} {}", position + 1)
                } else {
                    format!("{name} - {}", data.name)
                };
            } else if data.name.trim().is_empty() {
                data.name = if position == 0 {
                    stem.clone()
                } else {
                    format!("{stem} {}", position + 1)
                };
            }
            data.refresh_hash();
            out.push(data);
        }
        selected = out;
    }
    // Import/replace write the same take content into a draft; enforce the
    // per-edit write budget before any project mutation. Parsing a large .mid
    // for a read-only summary is still allowed up to MAX_MIDI_NOTES_PER_FILE.
    let imported_notes: usize = selected.iter().map(|data| data.notes.len()).sum();
    let imported_events: usize = selected.iter().map(|data| data.expression.len()).sum();
    check_note_and_expression_budget(imported_notes, imported_events)?;
    Ok(selected)
}

/// Validate the note-only budget before touching the candidate timeline.
pub(super) fn check_note_and_expression_budget(notes: usize, events: usize) -> Result<(), Failure> {
    if notes > MIDI_MAX_NOTES_PER_EDIT {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            format!("MIDI note write budget exceeded ({notes} > {MIDI_MAX_NOTES_PER_EDIT})"),
        )
        .with_details(json!({
            "reason": "midi_budget_exceeded",
            "scope": "notes",
            "requested": notes,
            "limit": MIDI_MAX_NOTES_PER_EDIT,
        })));
    }
    if events > MIDI_MAX_EXPRESSION_EVENTS_PER_EDIT {
        return Err(Failure::new(McpErrorCode::McpResourceLimit.as_str(), format!(
            "MIDI expression write budget exceeded ({events} > {MIDI_MAX_EXPRESSION_EVENTS_PER_EDIT})"
        ))
        .with_details(json!({
            "reason": "midi_budget_exceeded",
            "scope": "expression_events",
            "requested": events,
            "limit": MIDI_MAX_EXPRESSION_EVENTS_PER_EDIT,
        })));
    }
    Ok(())
}

/// Read one clip/take snapshot for a receipt. Missing data is represented by
/// `null` fields rather than failing an already-committed edit.
fn receipt_state(timeline: &TimelineState, clip_id: &str, take_id: Option<&str>) -> Value {
    let Some(clip) = timeline.clips.iter().find(|clip| clip.id == clip_id) else {
        return json!({"clip_found": false});
    };
    let take = match take_id.filter(|id| !id.is_empty()) {
        Some(id) => clip.takes.iter().find(|take| take.id == id),
        None => clip.takes.get(clip.active_take_index()),
    };
    let Some(take) = take else {
        return json!({"clip_found": true, "take_found": false});
    };
    let Some(data) = take.midi_take.as_ref() else {
        return json!({
            "clip_found": true,
            "take_found": true,
            "is_midi_take": false,
            "take_id": take.id,
        });
    };
    json!({
        "clip_found": true,
        "take_found": true,
        "is_midi_take": true,
        "clip_id": clip.id,
        "take_id": take.id,
        "content_hash": data.content_hash,
        "name": data.name,
        "note_count": data.notes.len(),
        "expression_count": data.expression.len(),
        "length_sec": data.length_sec,
        "pitch_source": data.pitch_source,
        "pitch_source_note_count": data.pitch_source_notes().map(|notes| notes.len()),
        "preview": data.preview,
    })
}

/// Collect per-operation `midi_receipts` after a successful draft application.
pub(super) fn receipts(
    before: &TimelineState,
    after: &TimelineState,
    created: &Value,
    operations: &[hifishifter_mcp::Operation],
) -> Vec<Value> {
    use hifishifter_mcp::Operation;
    let mut receipts = Vec::new();
    let new_clip_ids: Vec<String> = after
        .clips
        .iter()
        .filter(|clip| !before.clips.iter().any(|old| old.id == clip.id))
        .map(|clip| clip.id.clone())
        .collect();
    let new_track_ids: Vec<String> = after
        .tracks
        .iter()
        .filter(|track| !before.tracks.iter().any(|old| old.id == track.id))
        .map(|track| track.id.clone())
        .collect();
    for (operation_index, operation) in operations.iter().enumerate() {
        let (kind, client_id, clip_id, take_id) = match operation {
            Operation::CreateMidiClip { client_id, .. } => {
                let Some(clip_id) = created.get(client_id).and_then(Value::as_str) else {
                    continue;
                };
                (
                    "create_midi_clip",
                    Some(client_id.clone()),
                    clip_id.to_owned(),
                    None,
                )
            }
            Operation::EditMidiTake {
                clip_id, take_id, ..
            } => ("edit_midi_take", None, clip_id.clone(), take_id.clone()),
            Operation::SetMidiPitchSource {
                clip_id, take_id, ..
            } => (
                "set_midi_pitch_source",
                None,
                clip_id.clone(),
                take_id.clone(),
            ),
            Operation::QuantizeMidiTake {
                clip_id, take_id, ..
            } => ("quantize_midi_take", None, clip_id.clone(), take_id.clone()),
            Operation::TransposeMidiTake {
                clip_id, take_id, ..
            } => (
                "transpose_midi_take",
                None,
                clip_id.clone(),
                take_id.clone(),
            ),
            Operation::LegatoMidiTake {
                clip_id, take_id, ..
            } => ("legato_midi_take", None, clip_id.clone(), take_id.clone()),
            Operation::ImportMidiTake { client_id, .. } => {
                let Some(clip_id) = created.get(client_id).and_then(Value::as_str) else {
                    continue;
                };
                (
                    "import_midi_take",
                    Some(client_id.clone()),
                    clip_id.to_owned(),
                    None,
                )
            }
            Operation::ReplaceMidiTake {
                clip_id, take_id, ..
            } => ("replace_midi_take", None, clip_id.clone(), take_id.clone()),
            Operation::SetMidiPreview {
                clip_id, take_id, ..
            } => ("set_midi_preview", None, clip_id.clone(), take_id.clone()),
            Operation::AttachMidiPitchSource { clip_id, .. } => {
                ("attach_midi_pitch_source", None, clip_id.clone(), None)
            }
            Operation::BakeMidiPitchSource { .. } => {
                let Some(clip_id) = new_clip_ids.first() else {
                    continue;
                };
                ("bake_midi_pitch_source", None, clip_id.clone(), None)
            }
            _ => continue,
        };
        let resolved_clip_id = if client_id.is_some() {
            created
                .get(&clip_id)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or(clip_id)
        } else {
            clip_id
        };
        let before_state = receipt_state(before, &resolved_clip_id, take_id.as_deref());
        let after_state = receipt_state(after, &resolved_clip_id, take_id.as_deref());
        let previous_hash = before_state
            .get("content_hash")
            .cloned()
            .unwrap_or(Value::Null);
        let after_hash = after_state
            .get("content_hash")
            .cloned()
            .unwrap_or(Value::Null);
        let content_changed = if previous_hash.is_null() {
            !after_hash.is_null()
        } else {
            previous_hash != after_hash
        };
        let mut receipt = json!({
            "operation_index": operation_index,
            "kind": kind,
            "client_id": client_id,
            "clip_id": resolved_clip_id,
            "take_id": after_state.get("take_id").cloned().unwrap_or(Value::Null),
            "previous_content_hash": previous_hash,
            "content_hash": after_hash,
            "name": after_state.get("name").cloned().unwrap_or(Value::Null),
            "note_count": after_state.get("note_count").cloned().unwrap_or(Value::Null),
            "expression_count": after_state.get("expression_count").cloned().unwrap_or(Value::Null),
            "length_sec": after_state.get("length_sec").cloned().unwrap_or(Value::Null),
            "pitch_source": after_state.get("pitch_source").cloned().unwrap_or(Value::Null),
            "pitch_source_note_count": after_state.get("pitch_source_note_count").cloned().unwrap_or(Value::Null),
            "preview": after_state.get("preview").cloned().unwrap_or(Value::Null),
            "content_changed": content_changed,
        });
        match operation {
            Operation::ImportMidiTake { .. } => {
                receipt["created_clip_ids"] = json!(new_clip_ids);
            }
            Operation::BakeMidiPitchSource { .. } => {
                receipt["created_clip_ids"] = json!(new_clip_ids);
                receipt["created_track_ids"] = json!(new_track_ids);
            }
            _ => {}
        }
        receipts.push(receipt);
    }
    receipts
}
