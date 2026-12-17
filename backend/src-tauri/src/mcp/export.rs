//! Fixed-snapshot audio export, project copy and MIDI export for MCP Agents.

use super::{
    draft::Failure,
    editor::{current_revision, snapshot_and_stamp},
    host::McpRuntimeHost,
    midi, path_safety, preview, voicebank,
};
use hifishifter_kernel::state::TimelineState;
use hifishifter_mcp::{ExportAudioRequest, ExportMidiRequest, McpErrorCode, MAX_ID_ARRAY_ITEMS};
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

fn copy_media_paths(
    state: &crate::state::AppState,
    control: &super::McpControl,
    sources: impl IntoIterator<Item = String>,
    directory: &Path,
    mapping: &mut HashMap<String, String>,
) -> Result<Vec<Value>, Failure> {
    let mut copied = Vec::new();
    for source in sources {
        if mapping.contains_key(&source) {
            continue;
        }
        let source_path = PathBuf::from(&source);
        if !source_path.is_file() {
            continue;
        }
        let file_name = source_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("media.wav");
        let mut dest = directory.join(file_name);
        let mut suffix = 1u32;
        while dest.exists() {
            let stem = Path::new(file_name)
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("media");
            let ext = Path::new(file_name)
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or("wav");
            dest = directory.join(format!("{stem}_{suffix}.{ext}"));
            suffix += 1;
        }
        path_safety::ensure_allowed_output(
            state,
            control,
            &path_safety::path_string(&dest),
            "collected media",
            false,
        )?;
        let mut source_file = fs::File::open(&source_path).map_err(|error| {
            Failure::new(
                McpErrorCode::IoError.as_str(),
                format!("cannot open media '{}': {error}", source_path.display()),
            )
        })?;
        let parent = dest.parent().ok_or_else(|| {
            Failure::new(
                McpErrorCode::SaveFailed.as_str(),
                "media destination has no parent",
            )
        })?;
        let mut temp = tempfile::NamedTempFile::new_in(parent)
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        std::io::copy(&mut source_file, temp.as_file_mut())
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        temp.as_file()
            .sync_all()
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        temp.persist_noclobber(&dest)
            .map_err(|error| Failure::new("SAVE_FAILED", error.error.to_string()))?;
        let dest_string = dest.to_string_lossy().to_string();
        mapping.insert(source.clone(), dest_string.clone());
        copied.push(json!({
            "source_path": source,
            "copied_path": dest_string,
        }));
    }
    Ok(copied)
}

fn validate_output_path(raw: &str, overwrite: bool) -> Result<PathBuf, Failure> {
    let path = Path::new(raw);
    if !path.is_absolute()
        || path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_none_or(|ext| !ext.eq_ignore_ascii_case("wav"))
    {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "output_path must be an absolute .wav path",
        ));
    }
    let _ = overwrite;
    Ok(path.to_path_buf())
}

fn wav_peak_summary(path: &Path) -> Result<(f64, u64, u64), String> {
    let mut reader = hound::WavReader::open(path).map_err(|error| error.to_string())?;
    let spec = reader.spec();
    let mut peak = 0.0f64;
    let mut clipped = 0u64;
    let mut samples = 0u64;
    if spec.sample_format == hound::SampleFormat::Float {
        for sample in reader.samples::<f32>() {
            let value = sample.map_err(|error| error.to_string())? as f64;
            samples += 1;
            let abs = value.abs();
            if abs > peak {
                peak = abs;
            }
            if abs > 1.0 {
                clipped += 1;
            }
        }
    } else {
        let scale = if spec.bits_per_sample == 0 {
            1.0
        } else {
            (1u64 << (spec.bits_per_sample - 1)) as f64
        };
        for sample in reader.samples::<i32>() {
            let value = sample.map_err(|error| error.to_string())? as f64 / scale;
            samples += 1;
            let abs = value.abs();
            if abs > peak {
                peak = abs;
            }
            if abs > 1.0 {
                clipped += 1;
            }
        }
    }
    Ok((peak, clipped, samples))
}

fn missing_media(timeline: &TimelineState) -> Vec<String> {
    let mut out = BTreeSet::new();
    for clip in &timeline.clips {
        if clip.muted {
            continue;
        }
        let Some(source) = clip.source_path.as_deref() else {
            out.insert("<missing source_path>".to_owned());
            continue;
        };
        if !Path::new(source).is_file() {
            out.insert(source.to_owned());
        }
    }
    out.into_iter().collect()
}

struct RenderedWav {
    path: PathBuf,
    bytes: u64,
    sha256: String,
    peak: f64,
    clipped: u64,
    samples: u64,
}

fn render_wav_atomic(
    state: &crate::state::AppState,
    control: &super::McpControl,
    timeline: &TimelineState,
    output: &Path,
    start_sec: f64,
    end_sec: f64,
    sample_rate: u32,
    apply_pitch_edit: bool,
    overwrite: bool,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<RenderedWav, Failure> {
    let raw = path_safety::path_string(output);
    let target =
        path_safety::ensure_allowed_output(state, control, &raw, "output_path", overwrite)?;
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new(
            "MCP_CANCELLED",
            "export cancelled before render",
        ));
    }
    let parent = target
        .parent()
        .ok_or_else(|| Failure::new("SAVE_FAILED", "missing parent directory"))?;
    let temp = tempfile::Builder::new()
        .prefix(".hfs-export-")
        .suffix(".wav")
        .tempfile_in(parent)
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let temp_path = temp.into_temp_path();
    let _ = fs::remove_file(&temp_path);

    let opts = crate::mixdown::MixdownOptions {
        sample_rate,
        start_sec,
        end_sec: Some(end_sec),
        stretch: crate::time_stretch::resolved_external_stretch_algorithm(),
        apply_pitch_edit,
        output: crate::encode::OutputSpec::wav_32f(),
        quality_preset: crate::mixdown::QualityPreset::Export,
        cancel_flag: cancel.cloned(),
        progress: None,
        gain_scope: hifishifter_kernel::gain::GainScope::AppOwned,
        cache_stats: None,
    };
    if let Err(error) = crate::mixdown::render_mixdown_to_file(timeline, &temp_path, opts) {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(Failure::new(
                "MCP_CANCELLED",
                "export cancelled during render",
            ));
        }
        return Err(Failure::new(
            McpErrorCode::SaveFailed.as_str(),
            format!("long audio export failed: {error}"),
        ));
    }
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&temp_path)
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    file.sync_all()
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let (bytes, sha256) = path_safety::file_length_and_sha(&mut file)?;
    let (peak, clipped, samples) =
        wav_peak_summary(&temp_path).map_err(|error| Failure::new("SAVE_FAILED", error))?;
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new(
            "MCP_CANCELLED",
            "export cancelled before publish",
        ));
    }
    path_safety::publish_temp_path(state, &target, temp_path, overwrite)?;
    Ok(RenderedWav {
        path: target,
        bytes,
        sha256,
        peak,
        clipped,
        samples,
    })
}

fn selected_media_sources(timeline: &TimelineState) -> Vec<String> {
    let mut sources = BTreeSet::new();
    for clip in &timeline.clips {
        if clip.muted {
            continue;
        }
        if let Some(source) = &clip.source_path {
            sources.insert(source.clone());
        }
    }
    sources.into_iter().collect()
}

fn project_media_sources(timeline: &TimelineState) -> Vec<String> {
    let mut sources = BTreeSet::new();
    for clip in &timeline.clips {
        if let Some(source) = &clip.source_path {
            if !source.trim().is_empty() {
                sources.insert(source.clone());
            }
        }
        for take in &clip.takes {
            if let Some(source) = &take.source_path {
                if !source.trim().is_empty() {
                    sources.insert(source.clone());
                }
            }
        }
    }
    sources.into_iter().collect()
}

fn validate_project_copy_path(raw: &str) -> Result<PathBuf, Failure> {
    let path = PathBuf::from(raw);
    if !path.is_absolute()
        || path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_none_or(|ext| !ext.eq_ignore_ascii_case("hshp"))
    {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "project_copy_path must be an absolute .hshp path",
        ));
    }
    Ok(path)
}

fn write_project_copy(
    state: &crate::state::AppState,
    control: &super::McpControl,
    copy_path: &Path,
    media_map: &HashMap<String, String>,
) -> Result<(), Failure> {
    let name = copy_path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("Project");
    let mut pf = crate::commands::project::build_project_file_snapshot(state, copy_path, name);
    pf.save_undo_history = false;
    for clip in &mut pf.timeline.clips {
        if let Some(source) = clip.source_path.as_mut() {
            if let Some(copied) = media_map.get(source.as_str()) {
                *source = copied.clone();
            }
        }
        for take in &mut clip.takes {
            if let Some(source) = take.source_path.as_mut() {
                if let Some(copied) = media_map.get(source.as_str()) {
                    *source = copied.clone();
                }
            }
        }
    }
    pf.timeline =
        hifishifter_kernel::project::prepare_timeline_for_project_save(pf.timeline, copy_path);
    let bytes = hifishifter_kernel::project::serialize_project_file_for_path(&pf, copy_path)
        .map_err(|error| Failure::new(McpErrorCode::SaveFailed.as_str(), error))?;
    path_safety::write_bytes_atomic(
        state,
        control,
        &copy_path.to_string_lossy(),
        "project_copy_path",
        &bytes,
        false,
    )?;
    Ok(())
}

pub(super) fn execute_export(
    host: &dyn McpRuntimeHost,
    request: ExportAudioRequest,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    if request.track_ids.is_empty() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "track_ids must contain at least one explicit track",
        ));
    }
    if request.track_ids.len() > MAX_ID_ARRAY_ITEMS {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            format!(
                "track_ids count {} exceeds the {MAX_ID_ARRAY_ITEMS} item budget",
                request.track_ids.len()
            ),
        )
        .with_details(json!({
            "reason": "id_array_budget_exceeded",
            "requested": request.track_ids.len(),
            "limit": MAX_ID_ARRAY_ITEMS
        })));
    }
    if request
        .phrase_ids
        .as_ref()
        .is_some_and(|ids| ids.len() > MAX_ID_ARRAY_ITEMS)
    {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            "phrase_ids exceeds budget",
        ));
    }
    let mut seen_tracks = HashSet::new();
    let track_ids: Vec<String> = request
        .track_ids
        .iter()
        .filter(|id| seen_tracks.insert((*id).clone()))
        .cloned()
        .collect();
    for (value, name) in [
        (request.start_sec, "start_sec"),
        (request.end_sec, "end_sec"),
    ] {
        if !value.is_finite() || !(0.0..=86400.0).contains(&value) {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                format!("{name} must be finite and in [0, 86400]"),
            ));
        }
    }
    if request.end_sec <= request.start_sec {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "end_sec must exceed start_sec",
        ));
    }
    let sample_rate = request.sample_rate.unwrap_or(44_100);
    if !(8_000..=96_000).contains(&sample_rate) {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "sample_rate must be in 8000..=96000",
        ));
    }
    preview::ensure_pcm_budget(
        request.start_sec,
        request.end_sec,
        sample_rate,
        "export_audio",
    )?;
    let state = host.state();
    let control = host.control();
    let instance = &control.instance_id;
    let (snapshot, revision) = snapshot_and_stamp(state, instance);
    if let Some(expected) = &request.expected_revision {
        if revision != *expected {
            return Err(Failure::new(
                McpErrorCode::RevisionConflict.as_str(),
                "The project changed; fixed-snapshot export refused. Read context and retry.",
            )
            .with_details(json!({ "current_revision": revision })));
        }
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new(
            "MCP_CANCELLED",
            "export cancelled before snapshot setup",
        ));
    }
    let overwrite = request.overwrite == Some(true);
    let output_raw = validate_output_path(&request.output_path, overwrite)?;
    let output = path_safety::ensure_allowed_output(
        state,
        control,
        &output_raw.to_string_lossy(),
        "output_path",
        overwrite,
    )?;
    let project_copy_path = match &request.project_copy_path {
        Some(raw) => Some(validate_project_copy_path(raw)?),
        None => None,
    };
    if let Some(copy_path) = &project_copy_path {
        let copy = path_safety::ensure_allowed_output(
            state,
            control,
            &copy_path.to_string_lossy(),
            "project_copy_path",
            false,
        )?;
        if copy != *copy_path {
            // canonical form is used for all subsequent writes
        }
    }
    let apply_pitch_edit = request.apply_pitch_edit.unwrap_or(true);
    let mut selected = snapshot.clone();
    let participating = preview::isolate_preview_tracks(&mut selected, &track_ids)?;
    let missing = missing_media(&selected);
    let split_dir = match &request.split_tracks_dir {
        Some(raw) => Some(path_safety::ensure_allowed_directory(
            control,
            raw,
            "split_tracks_dir",
        )?),
        None => None,
    };
    let mut media_map = HashMap::new();
    let mut collected = Vec::new();
    if let Some(raw) = &request.collect_media_dir {
        let dir = path_safety::ensure_allowed_directory(control, raw, "collect_media_dir")?;
        collected.extend(copy_media_paths(
            state,
            control,
            selected_media_sources(&selected),
            &dir,
            &mut media_map,
        )?);
    }
    let mut project_media_dir = None;
    if let Some(copy_path) = &project_copy_path {
        let media_dir = match &request.collect_media_dir {
            Some(raw) => path_safety::ensure_allowed_directory(control, raw, "collect_media_dir")?,
            None => {
                let stem = copy_path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("project");
                let dir = copy_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(format!("{stem}_media"));
                path_safety::ensure_allowed_directory(
                    control,
                    &dir.to_string_lossy(),
                    "project media directory",
                )?
            }
        };
        collected.extend(copy_media_paths(
            state,
            control,
            project_media_sources(&snapshot),
            &media_dir,
            &mut media_map,
        )?);
        project_media_dir = Some(media_dir);
    }

    let rendered = render_wav_atomic(
        state,
        control,
        &selected,
        &output,
        request.start_sec,
        request.end_sec,
        sample_rate,
        apply_pitch_edit,
        overwrite,
        cancel,
    )?;
    let mut split_files = Vec::new();
    if let Some(dir) = split_dir {
        let mut track_ids_for_split: Vec<String> = snapshot
            .tracks
            .iter()
            .filter(|track| {
                track_ids.contains(&track.id)
                    || (track.parent_id.is_some()
                        && snapshot
                            .resolve_root_track_id(&track.id)
                            .is_some_and(|root| track_ids.contains(&root)))
            })
            .map(|track| track.id.clone())
            .collect();
        track_ids_for_split.sort();
        if track_ids_for_split.len() > MAX_ID_ARRAY_ITEMS {
            return Err(Failure::new(
                McpErrorCode::McpResourceLimit.as_str(),
                "split track count exceeds budget",
            ));
        }
        for (index, track_id) in track_ids_for_split.iter().enumerate() {
            let mut one = snapshot.clone();
            preview::isolate_preview_tracks(&mut one, std::slice::from_ref(track_id))?;
            for clip in &mut one.clips {
                if clip.track_id != *track_id {
                    clip.muted = true;
                }
            }
            let safe: String = track_id
                .chars()
                .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
                .collect();
            let path = dir.join(format!("{index:02}_{safe}.wav"));
            let rendered = render_wav_atomic(
                state,
                control,
                &one,
                &path,
                request.start_sec,
                request.end_sec,
                sample_rate,
                apply_pitch_edit,
                overwrite,
                cancel,
            )?;
            split_files.push(json!({
                "track_id": track_id,
                "output_path": path_safety::path_string(&rendered.path),
                "bytes": rendered.bytes,
                "sha256": rendered.sha256,
            }));
        }
    }
    let last_clip = selected
        .clips
        .iter()
        .filter(|clip| {
            clip.start_sec < request.end_sec && clip.start_sec + clip.length_sec > request.start_sec
        })
        .max_by(|a, b| {
            (a.start_sec + a.length_sec)
                .partial_cmp(&(b.start_sec + b.length_sec))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|clip| {
            json!({
                "clip_id": clip.id,
                "name": clip.name,
                "end_sec": clip.start_sec + clip.length_sec,
            })
        });
    let last_word = match (&request.library_id, &request.phrase_ids) {
        (Some(library_id), Some(phrase_ids)) if !phrase_ids.is_empty() => {
            last_word_from_library(host, library_id, phrase_ids)
        }
        _ => None,
    };
    let project_copy = if let Some(copy_path) = &project_copy_path {
        if current_revision(state, instance) != revision {
            return Err(Failure::new(
                McpErrorCode::RevisionConflict.as_str(),
                "project changed while exporting; project copy refused",
            ));
        }
        write_project_copy(state, control, copy_path, &media_map)?;
        Some(json!({
            "path": path_safety::path_string(copy_path),
            "media_dir": project_media_dir.as_ref().map(|dir| path_safety::path_string(dir)),
            "snapshot_revision": revision,
        }))
    } else {
        None
    };
    Ok(json!({
        "ok": true,
        "snapshot_revision": revision,
        "start_sec": request.start_sec,
        "end_sec": request.end_sec,
        "sample_rate": sample_rate,
        "duration_sec": request.end_sec - request.start_sec,
        "output_path": path_safety::path_string(&rendered.path),
        "bytes_written": rendered.bytes,
        "sha256": rendered.sha256,
        "participating_tracks": participating,
        "split_files": split_files,
        "missing_media": missing,
        "collected_media": collected,
        "peak_linear": rendered.peak,
        "peak_dbfs": if rendered.peak > 0.0 { Some(20.0 * rendered.peak.log10()) } else { None },
        "clipped_samples": rendered.clipped,
        "sample_frames_exported": rendered.samples,
        "last_word": last_word,
        "last_clip": last_clip,
        "apply_pitch_edit": apply_pitch_edit,
        "project_copy": project_copy,
    }))
}

fn last_word_from_library(
    host: &dyn McpRuntimeHost,
    library_id: &str,
    phrase_ids: &[String],
) -> Option<String> {
    let (_, library) = voicebank::library_for_query(host, library_id).ok()?;
    for phrase_id in phrase_ids.iter().rev() {
        let loaded = library.phrase(phrase_id)?;
        if let Some(last) = loaded.marks.syllables.last() {
            return Some(last.reading.clone());
        }
        if let Some(lyric) = &loaded.marks.lyric {
            if let Some(last) = lyric.chars().last() {
                return Some(last.to_string());
            }
        }
    }
    None
}

pub(super) fn execute_export_midi(
    host: &dyn McpRuntimeHost,
    request: ExportMidiRequest,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    let state = host.state();
    let control = host.control();
    let instance = &control.instance_id;
    let (snapshot, revision) = snapshot_and_stamp(state, instance);
    if let Some(expected) = &request.expected_revision {
        if revision != *expected {
            return Err(Failure::new(
                McpErrorCode::RevisionConflict.as_str(),
                "The project changed; export refused before reading the MIDI take.",
            )
            .with_details(json!({ "current_revision": revision })));
        }
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new("MCP_CANCELLED", "MIDI export cancelled"));
    }
    let (clip, take, data) =
        midi::select_midi_take(&snapshot, &request.clip_id, request.take_id.as_deref())?;
    let mut export_data = data.clone();
    if let Some(indices) = &request.note_indices {
        if indices.is_empty() {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "note_indices must not be empty when provided",
            ));
        }
        if indices.len() > MAX_ID_ARRAY_ITEMS {
            return Err(Failure::new(
                McpErrorCode::McpResourceLimit.as_str(),
                "note_indices exceeds the item budget",
            ));
        }
        let mut picked = Vec::new();
        for index in indices {
            if *index >= data.notes.len() {
                return Err(Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    format!("note index {index} is out of range (len {})", data.notes.len()),
                )
                .with_details(json!({
                    "index": index,
                    "note_count": data.notes.len(),
                    "next_action": "Read hfs_query(kind=midi_notes) and use its global index values."
                })));
            }
            if !picked.contains(index) {
                picked.push(*index);
            }
        }
        picked.sort_unstable();
        export_data.notes = picked
            .iter()
            .filter_map(|index| data.notes.get(*index).cloned())
            .collect();
        export_data.refresh_hash();
    }
    let output = path_safety::ensure_allowed_output(
        state,
        control,
        &request.output_path,
        "output_path",
        request.overwrite.unwrap_or(false),
    )?;
    let ext = output
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default();
    if !ext.eq_ignore_ascii_case("mid") && !ext.eq_ignore_ascii_case("midi") {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "output_path must be an absolute .mid or .midi path",
        ));
    }
    let bytes = hifishifter_kernel::midi_export::build_midi_take_bytes(&export_data, snapshot.bpm)
        .map_err(|error| Failure::new(McpErrorCode::SaveFailed.as_str(), error))?;
    let (written, total_bytes, sha256) = path_safety::write_bytes_atomic(
        state,
        control,
        &request.output_path,
        "output_path",
        &bytes,
        request.overwrite.unwrap_or(false),
    )?;
    let start = export_data
        .notes
        .iter()
        .map(|note| note.start_sec)
        .fold(f64::INFINITY, f64::min);
    let end = export_data
        .notes
        .iter()
        .map(|note| note.end_sec)
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(json!({
        "ok": true,
        "snapshot_revision": revision,
        "clip_id": clip.id,
        "take_id": take.id,
        "output_path": path_safety::path_string(&written),
        "bytes_written": total_bytes,
        "sha256": sha256,
        "note_count": export_data.notes.len(),
        "expression_count": export_data.expression.len(),
        "start_sec": if start.is_finite() { Some(start) } else { None },
        "end_sec": if end.is_finite() { Some(end) } else { None },
        "selected_note_indices": request.note_indices,
    }))
}
