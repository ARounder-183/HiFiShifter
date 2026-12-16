//! P2 fixed-snapshot long audio export for MCP Agents.

use super::{
    draft::Failure,
    editor::{current_revision, stamp},
    host::McpRuntimeHost,
    preview::isolate_preview_tracks,
    voicebank,
};
use hifishifter_kernel::state::TimelineState;
use hifishifter_mcp::{ExportAudioRequest, McpErrorCode};
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashMap},
    fs,
    io::Write,
    path::{Path, PathBuf},
};

fn copy_media_paths(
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
        fs::copy(&source_path, &dest).map_err(|error| {
            Failure::new(
                McpErrorCode::IoError.as_str(),
                format!("cannot copy media '{}': {error}", source_path.display()),
            )
        })?;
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
    if path.exists() && !overwrite {
        return Err(Failure::new(
            McpErrorCode::SaveFailed.as_str(),
            "output_path already exists; pass overwrite=true or choose a new path",
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            Failure::new(
                McpErrorCode::IoError.as_str(),
                format!("cannot create output directory: {error}"),
            )
        })?;
    }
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

fn render_wav(
    timeline: &TimelineState,
    output: &Path,
    start_sec: f64,
    end_sec: f64,
    sample_rate: u32,
    apply_pitch_edit: bool,
) -> Result<(), Failure> {
    let opts = crate::mixdown::MixdownOptions {
        sample_rate,
        start_sec,
        end_sec: Some(end_sec),
        stretch: crate::time_stretch::resolved_external_stretch_algorithm(),
        apply_pitch_edit,
        output: crate::encode::OutputSpec::wav_32f(),
        quality_preset: crate::mixdown::QualityPreset::Export,
        cancel_flag: None,
        progress: None,
        gain_scope: hifishifter_kernel::gain::GainScope::AppOwned,
        cache_stats: None,
    };
    crate::mixdown::render_mixdown_to_file(timeline, output, opts).map_err(|error| {
        Failure::new(
            McpErrorCode::SaveFailed.as_str(),
            format!("long audio export failed: {error}"),
        )
    })?;
    Ok(())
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

fn media_directory(raw: &str) -> Result<PathBuf, Failure> {
    let dir = PathBuf::from(raw);
    if !dir.is_absolute() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "collect_media_dir must be an absolute directory",
        ));
    }
    fs::create_dir_all(&dir).map_err(|error| {
        Failure::new(
            McpErrorCode::IoError.as_str(),
            format!("cannot create media directory: {error}"),
        )
    })?;
    Ok(dir)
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

fn validate_project_copy_path(raw: &str, overwrite: bool) -> Result<PathBuf, Failure> {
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
    if path.exists() && !overwrite {
        return Err(Failure::new(
            McpErrorCode::SaveFailed.as_str(),
            "project_copy_path already exists; pass overwrite=true or choose a new path",
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            Failure::new(
                McpErrorCode::SaveFailed.as_str(),
                format!("cannot create project copy directory: {error}"),
            )
        })?;
    }
    Ok(path)
}

fn write_project_copy(
    state: &crate::state::AppState,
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
    let parent = copy_path.parent().ok_or_else(|| {
        Failure::new(
            McpErrorCode::SaveFailed.as_str(),
            "project copy path has no parent directory",
        )
    })?;
    let mut file = tempfile::NamedTempFile::new_in(parent)
        .map_err(|error| Failure::new(McpErrorCode::SaveFailed.as_str(), error.to_string()))?;
    file.write_all(&bytes)
        .and_then(|_| file.as_file().sync_all())
        .map_err(|error| Failure::new(McpErrorCode::SaveFailed.as_str(), error.to_string()))?;
    file.persist(copy_path)
        .map_err(|error| Failure::new(McpErrorCode::SaveFailed.as_str(), error.to_string()))?;
    Ok(())
}

pub(super) fn execute_export(
    host: &dyn McpRuntimeHost,
    request: ExportAudioRequest,
) -> Result<Value, Failure> {
    if request.track_ids.is_empty() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "track_ids must contain at least one explicit track",
        ));
    }
    for (value, name) in [
        (request.start_sec, "start_sec"),
        (request.end_sec, "end_sec"),
    ] {
        if !value.is_finite() || value < 0.0 || value > 86400.0 {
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
    let state = host.state();
    let control = host.control();
    let instance = &control.instance_id;
    let snapshot = state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let revision = current_revision(state, instance);
    if let Some(expected) = &request.expected_revision {
        if stamp(state, &snapshot, instance) != *expected {
            return Err(Failure::new(
                McpErrorCode::RevisionConflict.as_str(),
                "The project changed; fixed-snapshot export refused. Read context and retry.",
            ));
        }
    }
    let output = validate_output_path(&request.output_path, request.overwrite == Some(true))?;
    let project_copy_path = match &request.project_copy_path {
        Some(raw) => Some(validate_project_copy_path(
            raw,
            request.overwrite == Some(true),
        )?),
        None => None,
    };
    let apply_pitch_edit = request.apply_pitch_edit.unwrap_or(true);
    let mut selected = snapshot.clone();
    let participating = isolate_preview_tracks(&mut selected, &request.track_ids)?;
    let missing = missing_media(&selected);
    let split_dir = match &request.split_tracks_dir {
        Some(raw) => {
            let dir = PathBuf::from(raw);
            if !dir.is_absolute() {
                return Err(Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    "split_tracks_dir must be an absolute directory",
                ));
            }
            fs::create_dir_all(&dir).map_err(|error| {
                Failure::new(
                    McpErrorCode::IoError.as_str(),
                    format!("cannot create split directory: {error}"),
                )
            })?;
            Some(dir)
        }
        None => None,
    };
    let mut media_map = HashMap::new();
    let mut collected = Vec::new();
    if let Some(raw) = &request.collect_media_dir {
        let dir = media_directory(raw)?;
        collected.extend(copy_media_paths(
            selected_media_sources(&selected),
            &dir,
            &mut media_map,
        )?);
    }
    let mut project_media_dir = None;
    if let Some(copy_path) = &project_copy_path {
        let media_dir = match &request.collect_media_dir {
            Some(raw) => media_directory(raw)?,
            None => {
                let stem = copy_path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("project");
                let dir = copy_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(format!("{stem}_media"));
                fs::create_dir_all(&dir).map_err(|error| {
                    Failure::new(
                        McpErrorCode::IoError.as_str(),
                        format!("cannot create project media directory: {error}"),
                    )
                })?;
                dir
            }
        };
        collected.extend(copy_media_paths(
            project_media_sources(&snapshot),
            &media_dir,
            &mut media_map,
        )?);
        project_media_dir = Some(media_dir);
    }
    render_wav(
        &selected,
        &output,
        request.start_sec,
        request.end_sec,
        sample_rate,
        apply_pitch_edit,
    )?;
    let (peak, clipped, samples) =
        wav_peak_summary(&output).map_err(|error| Failure::new("SAVE_FAILED", error))?;
    let mut split_files = Vec::new();
    if let Some(dir) = split_dir {
        let mut track_ids: Vec<String> = snapshot
            .tracks
            .iter()
            .filter(|track| {
                request.track_ids.contains(&track.id)
                    || (track.parent_id.is_some()
                        && snapshot
                            .resolve_root_track_id(&track.id)
                            .is_some_and(|root| request.track_ids.contains(&root)))
            })
            .map(|track| track.id.clone())
            .collect();
        track_ids.sort();
        for (index, track_id) in track_ids.iter().enumerate() {
            let mut one = snapshot.clone();
            isolate_preview_tracks(&mut one, std::slice::from_ref(track_id))?;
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
            render_wav(
                &one,
                &path,
                request.start_sec,
                request.end_sec,
                sample_rate,
                apply_pitch_edit,
            )?;
            split_files.push(json!({
                "track_id": track_id,
                "output_path": path.to_string_lossy(),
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
        let live = state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if stamp(state, &live, instance) != stamp(state, &snapshot, instance) {
            return Err(Failure::new(
                McpErrorCode::RevisionConflict.as_str(),
                "project changed while exporting; project copy refused",
            ));
        }
        write_project_copy(state, copy_path, &media_map)?;
        Some(json!({
            "path": copy_path.to_string_lossy(),
            "media_dir": project_media_dir.as_ref().map(|dir| dir.to_string_lossy().to_string()),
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
        "output_path": output.to_string_lossy(),
        "participating_tracks": participating,
        "split_files": split_files,
        "missing_media": missing,
        "collected_media": collected,
        "peak_linear": peak,
        "peak_dbfs": if peak > 0.0 { Some(20.0 * peak.log10()) } else { None },
        "clipped_samples": clipped,
        "sample_frames_exported": samples,
        "last_word": last_word,
        "last_clip": last_clip,
        "apply_pitch_edit": apply_pitch_edit,
        "project_copy": project_copy,
    }))
}
