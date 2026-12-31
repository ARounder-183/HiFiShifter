//! Fixed-snapshot audio export, project copy and MIDI export for MCP Agents.

use super::{
    draft::Failure,
    editor::{current_revision, snapshot_and_stamp},
    midi, path_safety, preview, voicebank,
};
use crate::host::EditorHost;
use hifishifter_kernel::state::TimelineState;
use hifishifter_mcp::{
    AudioExportBitDepth, AudioExportChannelMode, AudioExportDither, AudioExportFormat,
    AudioExportQuality, ExportAudioRequest, ExportMidiRequest, ExportPitchMidiRequest,
    McpErrorCode, Mp3BitrateModeSpec, PitchMidiExportTrack,
    PitchMidiSegmentationMode as ContractPitchMidiSegmentationMode, PreviewPitchMidiExportRequest,
    MAX_EXPORT_PCM_BYTES, MAX_ID_ARRAY_ITEMS,
};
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
    state: &dyn EditorHost,
    control: &super::McpControl,
    sources: impl IntoIterator<Item = String>,
    directory: &path_safety::ResolvedPath,
    mapping: &mut HashMap<String, String>,
    overwrite: bool,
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
        let dest_is_taken = |candidate: &Path, mapping: &HashMap<String, String>| {
            mapping
                .values()
                .any(|value| value == &path_safety::path_string(candidate))
        };
        let mut dest = directory.io().join(file_name);
        if (!overwrite && dest.exists()) || dest_is_taken(&dest, mapping) {
            let stem = Path::new(file_name)
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("media");
            let ext = Path::new(file_name)
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or("wav");
            let mut suffix = 1u32;
            loop {
                dest = directory.io().join(format!("{stem}_{suffix}.{ext}"));
                if !dest_is_taken(&dest, mapping) && (overwrite || !dest.exists()) {
                    break;
                }
                suffix += 1;
            }
        }
        path_safety::ensure_allowed_output(
            state,
            control,
            &path_safety::path_string(&dest),
            "collected media",
            overwrite,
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
        if overwrite {
            temp.persist(&dest)
                .map_err(|error| Failure::new("SAVE_FAILED", error.error.to_string()))?;
        } else {
            temp.persist_noclobber(&dest)
                .map_err(|error| Failure::new("SAVE_FAILED", error.error.to_string()))?;
        }
        let dest_string = path_safety::path_string(&dest);
        mapping.insert(source.clone(), dest_string.clone());
        copied.push(json!({
            "source_path": source,
            "copied_path": dest_string,
        }));
    }
    Ok(copied)
}

fn format_from_extension(path: &Path) -> Option<AudioExportFormat> {
    let ext = path.extension().and_then(|ext| ext.to_str())?;
    match ext.to_ascii_lowercase().as_str() {
        "wav" => Some(AudioExportFormat::Wav),
        "mp3" => Some(AudioExportFormat::Mp3),
        "flac" => Some(AudioExportFormat::Flac),
        _ => None,
    }
}

fn validate_output_path(
    raw: &str,
    requested_format: Option<AudioExportFormat>,
) -> Result<(PathBuf, AudioExportFormat), Failure> {
    let path = Path::new(raw);
    if !path.is_absolute() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "output_path must be an absolute .wav, .mp3 or .flac path",
        ));
    }
    let inferred = format_from_extension(path).ok_or_else(|| {
        Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "output_path must end in .wav, .mp3 or .flac",
        )
    })?;
    if let Some(requested) = requested_format {
        if requested != inferred {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "output_path extension and format disagree",
            )
            .with_details(json!({
                "path": raw,
                "format": requested,
                "extension": inferred,
                "next_action": "Use a matching extension or omit format so it is inferred from the path."
            })));
        }
    }
    Ok((path.to_path_buf(), inferred))
}

fn build_output_spec(
    format: AudioExportFormat,
    quality: Option<&AudioExportQuality>,
) -> Result<crate::encode::OutputSpec, Failure> {
    let mut spec = crate::encode::OutputSpec {
        format: match format {
            AudioExportFormat::Wav => crate::encode::OutputFormat::Wav,
            AudioExportFormat::Mp3 => crate::encode::OutputFormat::Mp3,
            AudioExportFormat::Flac => crate::encode::OutputFormat::Flac,
        },
        ..crate::encode::OutputSpec::default()
    };
    let Some(quality) = quality else {
        return Ok(spec);
    };
    if let Some(depth) = quality.bit_depth {
        match (format, depth) {
            (AudioExportFormat::Wav, AudioExportBitDepth::I16) => {
                spec.wav.bit_depth = crate::encode::WavBitDepth::I16
            }
            (AudioExportFormat::Wav, AudioExportBitDepth::I24) => {
                spec.wav.bit_depth = crate::encode::WavBitDepth::I24
            }
            (AudioExportFormat::Wav, AudioExportBitDepth::F32) => {
                spec.wav.bit_depth = crate::encode::WavBitDepth::F32
            }
            (AudioExportFormat::Flac, AudioExportBitDepth::I16) => {
                spec.flac.bit_depth = crate::encode::FlacBitDepth::I16
            }
            (AudioExportFormat::Flac, AudioExportBitDepth::I24) => {
                spec.flac.bit_depth = crate::encode::FlacBitDepth::I24
            }
            (AudioExportFormat::Flac, AudioExportBitDepth::F32) => {
                return Err(Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    "FLAC export supports i16 or i24 bit depth, not f32",
                ))
            }
            (AudioExportFormat::Mp3, _) => {
                return Err(Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    "bit_depth is not applicable to MP3 export",
                ))
            }
        }
    }
    if let Some(dither) = quality.dither {
        spec.dither = match dither {
            AudioExportDither::None => crate::encode::DitherMode::None,
            AudioExportDither::Tpdf => crate::encode::DitherMode::Tpdf,
        };
    }
    if let Some(channel_mode) = quality.channel_mode {
        spec.channel_mode = match channel_mode {
            AudioExportChannelMode::Stereo => crate::encode::ChannelMode::Stereo,
            AudioExportChannelMode::Mono => crate::encode::ChannelMode::Mono,
        };
    }
    if let Some(mp3) = &quality.mp3_bitrate {
        if format != AudioExportFormat::Mp3 {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "mp3_bitrate is only valid for MP3 export",
            ));
        }
        spec.mp3.mode = match mp3 {
            Mp3BitrateModeSpec::Cbr { bitrate_kbps } => crate::encode::Mp3BitrateMode::Cbr {
                bitrate_kbps: *bitrate_kbps,
            },
            Mp3BitrateModeSpec::Vbr { quality_index } => crate::encode::Mp3BitrateMode::Vbr {
                quality_index: *quality_index,
            },
        };
    }
    if let Some(level) = quality.flac_compression_level {
        if format != AudioExportFormat::Flac {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "flac_compression_level is only valid for FLAC export",
            ));
        }
        if level > 8 {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "flac_compression_level must be in 0..=8",
            ));
        }
        spec.flac.compression_level = level;
    }
    Ok(spec)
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
    path: path_safety::ResolvedPath,
    bytes: u64,
    sha256: String,
    channels: u16,
    peak: f64,
    peak_before: f64,
    applied_gain: f64,
    clipped: u64,
    samples: u64,
    pitch_edit_application: crate::mixdown::PitchEditApplicationReport,
}

fn linear_to_dbfs(peak: f64) -> Option<f64> {
    (peak > 0.0).then(|| 20.0 * peak.log10())
}

fn peak_guard_receipt(target_dbfs: f64, rendered: &RenderedWav) -> Value {
    json!({
        "target_dbfs": target_dbfs,
        "peak_before_dbfs": linear_to_dbfs(rendered.peak_before),
        "peak_after_dbfs": linear_to_dbfs(rendered.peak),
        "applied_gain_db": if rendered.applied_gain > 0.0 {
            20.0 * rendered.applied_gain.log10()
        } else {
            0.0
        },
        "clipped_after": rendered.clipped,
    })
}

fn wav_should_stream(format: AudioExportFormat, requested_bytes: u64) -> bool {
    format == AudioExportFormat::Wav && requested_bytes > MAX_EXPORT_PCM_BYTES
}

#[allow(clippy::too_many_arguments)]
fn render_audio_atomic(
    state: &dyn EditorHost,
    timeline: &TimelineState,
    target: &path_safety::ResolvedPath,
    start_sec: f64,
    end_sec: f64,
    sample_rate: u32,
    apply_pitch_edit: bool,
    overwrite: bool,
    format: AudioExportFormat,
    output_spec: &crate::encode::OutputSpec,
    peak_guard_dbfs: Option<f64>,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<RenderedWav, Failure> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new(
            "MCP_CANCELLED",
            "export cancelled before render",
        ));
    }
    if format == AudioExportFormat::Wav {
        let (_, requested_bytes) =
            preview::pcm_budget_bytes(start_sec, end_sec, sample_rate, "export_audio")?;
        if wav_should_stream(format, requested_bytes) {
            return render_wav_streaming_target(
                state,
                target,
                timeline,
                start_sec,
                end_sec,
                sample_rate,
                apply_pitch_edit,
                overwrite,
                output_spec,
                peak_guard_dbfs,
                cancel,
            );
        }
    }
    let parent = target
        .io()
        .parent()
        .ok_or_else(|| Failure::new("SAVE_FAILED", "missing parent directory"))?;
    let temp = tempfile::Builder::new()
        .prefix(".hfs-export-")
        .suffix(&format!(".{}", format.extension()))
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
        output: output_spec.clone(),
        quality_preset: crate::mixdown::QualityPreset::Export,
        cancel_flag: cancel.cloned(),
        progress: None,
        gain_scope: hifishifter_kernel::gain::GainScope::AppOwned,
        cache_stats: None,
    };
    let mix_result = match crate::mixdown::render_mixdown_to_file_with_guard(
        timeline,
        &temp_path,
        opts,
        peak_guard_dbfs,
    ) {
        Ok(result) => result,
        Err(error) => {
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
    };
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&temp_path)
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    file.sync_all()
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let (bytes, sha256) = path_safety::file_length_and_sha(&mut file)?;
    let peak = mix_result.peak_linear as f64;
    let peak_before = mix_result.peak_before_linear as f64;
    let applied_gain = mix_result.applied_gain_linear as f64;
    let clipped = mix_result.clipped_samples;
    let samples = mix_result.sample_frames;
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new(
            "MCP_CANCELLED",
            "export cancelled before publish",
        ));
    }
    path_safety::publish_temp_path(state, target.io(), temp_path, overwrite)?;
    Ok(RenderedWav {
        path: target.clone(),
        bytes,
        sha256,
        channels: mix_result.channels,
        peak,
        peak_before,
        applied_gain,
        clipped,
        samples,
        pitch_edit_application: mix_result.pitch_edit_application,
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
    state: &dyn EditorHost,
    control: &super::McpControl,
    copy_path: &path_safety::ResolvedPath,
    media_map: &HashMap<String, String>,
    overwrite: bool,
) -> Result<(), Failure> {
    // Keep the project's display name; the copy's file name is not a name (R2-03).
    let name = state
        .project()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .name
        .clone();
    let mut pf = state.build_project_file_snapshot(copy_path.io(), &name);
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
        hifishifter_kernel::project::prepare_timeline_for_project_save(pf.timeline, copy_path.io());
    let bytes = hifishifter_kernel::project::serialize_project_file_for_path(&pf, copy_path.io())
        .map_err(|error| Failure::new(McpErrorCode::SaveFailed.as_str(), error))?;
    path_safety::write_bytes_atomic_resolved(
        state,
        control,
        copy_path,
        "project_copy_path",
        &bytes,
        overwrite,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_wav_streaming_target(
    state: &dyn EditorHost,
    target: &path_safety::ResolvedPath,
    timeline: &TimelineState,
    start_sec: f64,
    end_sec: f64,
    sample_rate: u32,
    apply_pitch_edit: bool,
    overwrite: bool,
    output_spec: &crate::encode::OutputSpec,
    peak_guard_dbfs: Option<f64>,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<RenderedWav, Failure> {
    let parent = target
        .io()
        .parent()
        .ok_or_else(|| Failure::new("SAVE_FAILED", "missing parent directory"))?;
    let total_frames =
        preview::pcm_budget_bytes(start_sec, end_sec, sample_rate, "export_audio")?.0;
    let final_spec = output_spec.clone();
    let channels = if final_spec.channel_mode == crate::encode::ChannelMode::Mono {
        1u16
    } else {
        2u16
    };
    let mut chunk_spec = build_output_spec(AudioExportFormat::Wav, None)?;
    chunk_spec.channel_mode = final_spec.channel_mode;
    // Keep each chunk's float PCM comfortably below the ordinary 512 MiB
    // budget; the final file can then be arbitrarily long.
    let max_chunk_bytes = 64u64 * 1024 * 1024;
    let chunk_frames = (max_chunk_bytes / (channels as u64 * 4)).max(sample_rate as u64);

    // Peak guard needs the global peak before the first encoded byte. The
    // streaming path is already a chunked two-pass-friendly renderer: measure
    // each chunk first, then encode the same chunks with one global gain.
    let mut peak_before = 0.0f32;
    let mut gain = 1.0f32;
    if let Some(target_dbfs) = peak_guard_dbfs {
        let mut position = 0u64;
        while position < total_frames {
            if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Err(Failure::new(
                    "MCP_CANCELLED",
                    "export cancelled during streaming peak scan",
                ));
            }
            let end_frame = (position + chunk_frames).min(total_frames);
            let chunk_start_sec = start_sec + position as f64 / sample_rate as f64;
            let chunk_end_sec = start_sec + end_frame as f64 / sample_rate as f64;
            let chunk_temp = tempfile::Builder::new()
                .prefix(".hfs-export-peak-")
                .suffix(".wav")
                .tempfile_in(parent)
                .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
            let chunk_path = chunk_temp.into_temp_path();
            let _ = fs::remove_file(&chunk_path);
            let opts = crate::mixdown::MixdownOptions {
                sample_rate,
                start_sec: chunk_start_sec,
                end_sec: Some(chunk_end_sec),
                stretch: crate::time_stretch::resolved_external_stretch_algorithm(),
                apply_pitch_edit,
                output: chunk_spec.clone(),
                quality_preset: crate::mixdown::QualityPreset::Export,
                cancel_flag: cancel.cloned(),
                progress: None,
                gain_scope: hifishifter_kernel::gain::GainScope::AppOwned,
                cache_stats: None,
            };
            let chunk_result =
                crate::mixdown::render_mixdown_to_file_with_gain(timeline, &chunk_path, opts, 1.0)
                    .map_err(|error| {
                        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                            Failure::new(
                                "MCP_CANCELLED",
                                "export cancelled during streaming peak scan",
                            )
                        } else {
                            Failure::new(
                                McpErrorCode::SaveFailed.as_str(),
                                format!("long audio export peak scan failed: {error}"),
                            )
                        }
                    })?;
            peak_before = peak_before.max(chunk_result.peak_linear);
            position = end_frame;
        }
        let target = 10f64.powf(target_dbfs / 20.0) as f32;
        if target.is_finite() && target >= 0.0 && peak_before > target && peak_before > 0.0 {
            gain = target / peak_before;
        }
    }

    let temp = tempfile::Builder::new()
        .prefix(".hfs-export-")
        .suffix(".wav")
        .tempfile_in(parent)
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let temp_path = temp.into_temp_path();
    let _ = fs::remove_file(&temp_path);
    let mut encoder = crate::encode::create_encoder(
        &temp_path,
        &final_spec,
        channels,
        sample_rate,
        cancel.cloned(),
    )
    .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;

    let mut peak = 0.0f32;
    let mut clipped = 0u64;
    let mut pitch_edit_application =
        crate::mixdown::PitchEditApplicationReport::new(apply_pitch_edit);
    let mut position = 0u64;
    while position < total_frames {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(Failure::new(
                "MCP_CANCELLED",
                "export cancelled during streaming render",
            ));
        }
        let end_frame = (position + chunk_frames).min(total_frames);
        let chunk_start_sec = start_sec + position as f64 / sample_rate as f64;
        let chunk_end_sec = start_sec + end_frame as f64 / sample_rate as f64;
        let chunk_temp = tempfile::Builder::new()
            .prefix(".hfs-export-chunk-")
            .suffix(".wav")
            .tempfile_in(parent)
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        let chunk_path = chunk_temp.into_temp_path();
        let _ = fs::remove_file(&chunk_path);
        let opts = crate::mixdown::MixdownOptions {
            sample_rate,
            start_sec: chunk_start_sec,
            end_sec: Some(chunk_end_sec),
            stretch: crate::time_stretch::resolved_external_stretch_algorithm(),
            apply_pitch_edit,
            output: chunk_spec.clone(),
            quality_preset: crate::mixdown::QualityPreset::Export,
            cancel_flag: cancel.cloned(),
            progress: None,
            gain_scope: hifishifter_kernel::gain::GainScope::AppOwned,
            cache_stats: None,
        };
        let chunk_result =
            crate::mixdown::render_mixdown_to_file_with_gain(timeline, &chunk_path, opts, gain)
                .map_err(|error| {
                    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        Failure::new("MCP_CANCELLED", "export cancelled during streaming render")
                    } else {
                        Failure::new(
                            McpErrorCode::SaveFailed.as_str(),
                            format!("long audio export chunk failed: {error}"),
                        )
                    }
                })?;
        pitch_edit_application.merge(&chunk_result.pitch_edit_application);
        if chunk_result.sample_rate != sample_rate || chunk_result.channels != channels {
            return Err(Failure::new(
                McpErrorCode::SaveFailed.as_str(),
                "streaming chunk sample rate/channel layout changed unexpectedly",
            ));
        }
        let mut reader = hound::WavReader::open(&chunk_path)
            .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        let mut buffer: Vec<f32> = Vec::with_capacity(8192 * channels as usize);
        for sample in reader.samples::<f32>() {
            let value = sample.map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
            let value = if value.is_finite() { value } else { 0.0 };
            let abs = value.abs();
            if abs > peak {
                peak = abs;
            }
            if abs > 1.0 {
                clipped += 1;
            }
            buffer.push(value);
            if buffer.len() >= 8192 * channels as usize {
                encoder
                    .push(&buffer)
                    .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
                buffer.clear();
            }
        }
        if !buffer.is_empty() {
            encoder
                .push(&buffer)
                .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
        }
        position = end_frame;
    }
    if peak_guard_dbfs.is_none() {
        peak_before = peak;
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new(
            "MCP_CANCELLED",
            "export cancelled before publish",
        ));
    }
    encoder
        .finish()
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&temp_path)
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    file.sync_all()
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let (bytes, sha256) = path_safety::file_length_and_sha(&mut file)?;
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new(
            "MCP_CANCELLED",
            "export cancelled before publish",
        ));
    }
    path_safety::publish_temp_path(state, target.io(), temp_path, overwrite)?;
    pitch_edit_application.finalize();
    Ok(RenderedWav {
        path: target.clone(),
        bytes,
        sha256,
        channels,
        peak: peak as f64,
        peak_before: peak_before as f64,
        applied_gain: gain as f64,
        clipped,
        samples: total_frames,
        pitch_edit_application,
    })
}

#[derive(Debug, Clone)]
pub struct ExportAudioPlan {
    pub snapshot_revision: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub sample_rate: u32,
    pub format: AudioExportFormat,
    pub apply_pitch_edit: bool,
    pub track_ids: Vec<String>,
    pub excluded_tracks: Vec<Value>,
    pub missing_media: Vec<String>,
    pub frames: u64,
    pub estimated_bytes: Option<u64>,
    pub output_path: String,
    pub split_paths: Vec<String>,
    pub overwrite: bool,
    pub warnings: Vec<Value>,
    pub(crate) output: path_safety::ResolvedPath,
    pub(crate) project_copy_path: Option<path_safety::ResolvedPath>,
    pub(crate) split_dir: Option<path_safety::ResolvedPath>,
    pub(crate) collect_media_dir: Option<path_safety::ResolvedPath>,
    pub(crate) project_media_dir: Option<path_safety::ResolvedPath>,
    pub(crate) split_targets: Vec<(String, path_safety::ResolvedPath)>,
    pub(crate) selected: TimelineState,
    pub(crate) snapshot: TimelineState,
    pub(crate) participating: Vec<String>,
    pub(crate) output_spec: crate::encode::OutputSpec,
    pub(crate) request: ExportAudioRequest,
}

impl ExportAudioPlan {
    /// A serializable summary for the batch preflight step. Internal handles
    /// (resolved paths, cloned timelines) stay in the Rust value.
    pub fn summary(&self) -> Value {
        json!({
            "snapshot_revision": self.snapshot_revision,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "sample_rate": self.sample_rate,
            "format": self.format,
            "apply_pitch_edit": self.apply_pitch_edit,
            "track_ids": self.track_ids,
            "excluded_tracks": self.excluded_tracks,
            "missing_media": self.missing_media,
            "frames": self.frames,
            "estimated_bytes": self.estimated_bytes,
            "output_path": self.output_path,
            "split_paths": self.split_paths,
            "overwrite": self.overwrite,
            "warnings": self.warnings,
        })
    }
}

fn estimated_wav_bytes(frames: u64, spec: &crate::encode::OutputSpec) -> u64 {
    let channels = match spec.channel_mode {
        crate::encode::ChannelMode::Mono => 1u64,
        crate::encode::ChannelMode::Stereo => 2u64,
    };
    let bytes_per_sample = match spec.wav.bit_depth {
        crate::encode::WavBitDepth::I16 => 2u64,
        crate::encode::WavBitDepth::I24 => 3u64,
        crate::encode::WavBitDepth::F32 => 4u64,
    };
    frames
        .saturating_mul(channels)
        .saturating_mul(bytes_per_sample)
        .saturating_add(44)
}

/// The pure, side-effect-free export planner shared by execution and
/// `hifs batch --check`. The protected-path set defaults to the timeline's
/// source media; execution passes the active project path as well.
pub fn plan_export_audio(
    timeline: &TimelineState,
    revision: &str,
    permissions: &crate::McpPermissions,
    request: &ExportAudioRequest,
) -> Result<ExportAudioPlan, Failure> {
    let protected = path_safety::protected_paths_from_timeline(timeline, None);
    plan_export_audio_with_protected(timeline, revision, permissions, &protected, request, false)
}

/// Planner entry used by callers that already have the active project path.
/// `assume_render_ready` is the explicit batch-preflight assumption: it skips
/// only the readiness guard, never any request, path or budget validation.
pub fn plan_export_audio_with_protected(
    timeline: &TimelineState,
    revision: &str,
    permissions: &crate::McpPermissions,
    protected_paths: &[PathBuf],
    request: &ExportAudioRequest,
    assume_render_ready: bool,
) -> Result<ExportAudioPlan, Failure> {
    if let Some(target) = request.peak_guard_dbfs {
        if !target.is_finite() || !(-60.0..=0.0).contains(&target) {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                "peak_guard_dbfs must be finite and in -60..=0",
            )
            .with_details(json!({
                "reason": "peak_guard_out_of_range",
                "peak_guard_dbfs": target,
                "allowed": [-60.0, 0.0],
            })));
        }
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
    let overwrite = request.overwrite == Some(true);
    let (output_raw, export_format) = validate_output_path(&request.output_path, request.format)?;
    if export_format == AudioExportFormat::Mp3
        && !hifishifter_kernel::encode::MP3_SAMPLE_RATES.contains(&sample_rate)
    {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            format!(
                "MP3 export does not support {sample_rate} Hz; use one of {:?}",
                hifishifter_kernel::encode::MP3_SAMPLE_RATES
            ),
        )
        .with_details(json!({
            "reason": "mp3_unsupported_sample_rate",
            "sample_rate": sample_rate,
            "supported_sample_rates": hifishifter_kernel::encode::MP3_SAMPLE_RATES
        })));
    }
    let (frames, requested_pcm_bytes) = preview::pcm_budget_bytes(
        request.start_sec,
        request.end_sec,
        sample_rate,
        "export_audio",
    )?;
    if export_format != AudioExportFormat::Wav || requested_pcm_bytes <= MAX_EXPORT_PCM_BYTES {
        preview::ensure_pcm_budget(
            request.start_sec,
            request.end_sec,
            sample_rate,
            "export_audio",
        )?;
    }
    if let Some(expected) = &request.expected_revision {
        if revision != expected {
            return Err(Failure::new(
                McpErrorCode::RevisionConflict.as_str(),
                "The project changed; fixed-snapshot export refused. Read context and retry.",
            )
            .with_details(json!({ "current_revision": revision })));
        }
    }
    let output = path_safety::check_allowed_output(
        permissions,
        protected_paths,
        &path_safety::path_string(&output_raw),
        "output_path",
        overwrite,
    )?;
    let project_copy_path = match &request.project_copy_path {
        Some(raw) => {
            let path = validate_project_copy_path(raw)?;
            Some(path_safety::check_allowed_output(
                permissions,
                protected_paths,
                &path_safety::path_string(&path),
                "project_copy_path",
                overwrite,
            )?)
        }
        None => None,
    };
    let apply_pitch_edit = request.apply_pitch_edit.unwrap_or(true);
    let (effective_track_ids, excluded_tracks) =
        preview::resolve_track_selection(timeline, &track_ids, request.track_selection.as_ref())?;
    let track_ids = effective_track_ids;
    let mut selected = timeline.clone();
    let participating = preview::isolate_preview_tracks(&mut selected, &track_ids)?;
    let missing = missing_media(&selected);
    if apply_pitch_edit && !assume_render_ready {
        crate::render_guard::require_render_ready(
            &selected,
            Some((request.start_sec, request.end_sec)),
        )?;
    }
    let split_dir = match &request.split_tracks_dir {
        Some(raw) => Some(path_safety::check_allowed_directory(
            permissions,
            raw,
            "split_tracks_dir",
        )?),
        None => None,
    };
    let collect_media_dir = match &request.collect_media_dir {
        Some(raw) => Some(path_safety::check_allowed_directory(
            permissions,
            raw,
            "collect_media_dir",
        )?),
        None => None,
    };
    let project_media_dir = if let Some(copy_path) = &project_copy_path {
        if let Some(dir) = &collect_media_dir {
            Some(dir.clone())
        } else {
            let stem = copy_path
                .io()
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("project");
            let dir = copy_path
                .io()
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(format!("{stem}_media"));
            Some(path_safety::check_allowed_directory(
                permissions,
                &path_safety::path_string(&dir),
                "project media directory",
            )?)
        }
    } else {
        None
    };
    let mut split_paths = Vec::new();
    let mut split_targets = Vec::new();
    if let Some(dir) = &split_dir {
        let mut track_ids_for_split: Vec<String> = timeline
            .tracks
            .iter()
            .filter(|track| {
                track_ids.contains(&track.id)
                    || (track.parent_id.is_some()
                        && timeline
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
            let safe: String = track_id
                .chars()
                .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
                .collect();
            let path = dir
                .io()
                .join(format!("{index:02}_{safe}.{}", export_format.extension()));
            let target = path_safety::check_allowed_output(
                permissions,
                protected_paths,
                &path_safety::path_string(&path),
                "output_path",
                overwrite,
            )?;
            split_paths.push(target.display().to_string());
            split_targets.push((track_id.clone(), target));
        }
    }
    let output_spec = build_output_spec(export_format, request.quality.as_ref())?;
    let estimated_bytes = (export_format == AudioExportFormat::Wav)
        .then(|| estimated_wav_bytes(frames, &output_spec));
    Ok(ExportAudioPlan {
        snapshot_revision: revision.to_string(),
        start_sec: request.start_sec,
        end_sec: request.end_sec,
        sample_rate,
        format: export_format,
        apply_pitch_edit,
        track_ids,
        excluded_tracks,
        missing_media: missing,
        frames,
        estimated_bytes,
        output_path: output.display().to_string(),
        split_paths,
        overwrite,
        warnings: Vec::new(),
        output,
        project_copy_path,
        split_dir,
        collect_media_dir,
        project_media_dir,
        split_targets,
        selected,
        snapshot: timeline.clone(),
        participating,
        output_spec,
        request: request.clone(),
    })
}

fn ensure_plan_directory(path: &path_safety::ResolvedPath, label: &str) -> Result<(), Failure> {
    fs::create_dir_all(path.io()).map_err(|error| {
        Failure::new(
            McpErrorCode::IoError.as_str(),
            format!("cannot create {label} '{}': {error}", path.display()),
        )
    })
}

fn ensure_plan_parent(path: &path_safety::ResolvedPath, label: &str) -> Result<(), Failure> {
    if let Some(parent) = path.io().parent() {
        fs::create_dir_all(parent).map_err(|error| {
            Failure::new(
                McpErrorCode::IoError.as_str(),
                format!(
                    "cannot create {label} parent '{}': {error}",
                    path_safety::path_string(parent)
                ),
            )
        })?;
    }
    Ok(())
}

pub fn execute_export(
    host: &dyn EditorHost,
    request: ExportAudioRequest,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    let state = host;
    let control = host.control();
    let instance = &control.instance_id;
    let (snapshot, revision) = snapshot_and_stamp(state, instance);
    let permissions = control.permissions_snapshot();
    let protected = path_safety::protected_paths(state);
    let plan = plan_export_audio_with_protected(
        &snapshot,
        &revision,
        &permissions,
        &protected,
        &request,
        false,
    )?;
    execute_export_plan(host, plan, cancel)
}

fn execute_export_plan(
    host: &dyn EditorHost,
    plan: ExportAudioPlan,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    let state = host;
    let control = host.control();
    let instance = &control.instance_id;

    if let Some(dir) = &plan.split_dir {
        ensure_plan_directory(dir, "split_tracks_dir")?;
    }
    if let Some(dir) = &plan.collect_media_dir {
        ensure_plan_directory(dir, "collect_media_dir")?;
    }
    if let Some(dir) = &plan.project_media_dir {
        ensure_plan_directory(dir, "project media directory")?;
    }
    ensure_plan_parent(&plan.output, "output_path")?;

    let mut media_map = HashMap::new();
    let mut collected = Vec::new();
    if let Some(dir) = &plan.collect_media_dir {
        collected.extend(copy_media_paths(
            state,
            control,
            selected_media_sources(&plan.selected),
            dir,
            &mut media_map,
            plan.overwrite,
        )?);
    }
    if plan.project_copy_path.is_some() {
        let media_dir = plan.project_media_dir.as_ref().ok_or_else(|| {
            Failure::new(
                McpErrorCode::SaveFailed.as_str(),
                "project copy plan is missing its media directory",
            )
        })?;
        collected.extend(copy_media_paths(
            state,
            control,
            project_media_sources(&plan.snapshot),
            media_dir,
            &mut media_map,
            plan.overwrite,
        )?);
    }

    let rendered = render_audio_atomic(
        state,
        &plan.selected,
        &plan.output,
        plan.start_sec,
        plan.end_sec,
        plan.sample_rate,
        plan.apply_pitch_edit,
        plan.overwrite,
        plan.format,
        &plan.output_spec,
        plan.request.peak_guard_dbfs,
        cancel,
    )?;
    let mut split_files = Vec::new();
    for (track_id, target) in &plan.split_targets {
        let mut one = plan.snapshot.clone();
        preview::isolate_preview_tracks(&mut one, std::slice::from_ref(track_id))?;
        for clip in &mut one.clips {
            if clip.track_id != *track_id {
                clip.muted = true;
            }
        }
        let rendered = render_audio_atomic(
            state,
            &one,
            target,
            plan.start_sec,
            plan.end_sec,
            plan.sample_rate,
            plan.apply_pitch_edit,
            plan.overwrite,
            plan.format,
            &plan.output_spec,
            plan.request.peak_guard_dbfs,
            cancel,
        )?;
        split_files.push(json!({
            "track_id": track_id,
            "output_path": rendered.path.display(),
            "bytes": rendered.bytes,
            "sha256": rendered.sha256,
            "format": plan.format,
            "sample_rate": plan.sample_rate,
            "channels": rendered.channels,
            "frames": rendered.samples,
            "pitch_edit_application": rendered.pitch_edit_application,
            "warnings": crate::render_guard::output_warnings(
                &rendered.pitch_edit_application,
                rendered.peak,
                rendered.clipped,
            ),
        }));
    }
    let last_clip = plan
        .selected
        .clips
        .iter()
        .filter(|clip| {
            clip.start_sec < plan.end_sec && clip.start_sec + clip.length_sec > plan.start_sec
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
    let last_word = match (&plan.request.library_id, &plan.request.phrase_ids) {
        (Some(library_id), Some(phrase_ids)) if !phrase_ids.is_empty() => {
            last_word_from_library(host, library_id, phrase_ids)
        }
        _ => None,
    };
    let project_copy = if let Some(copy_path) = &plan.project_copy_path {
        if current_revision(state, instance) != plan.snapshot_revision {
            return Err(Failure::new(
                McpErrorCode::RevisionConflict.as_str(),
                "project changed while exporting; project copy refused",
            ));
        }
        write_project_copy(state, control, copy_path, &media_map, plan.overwrite)?;
        Some(json!({
            "path": copy_path.display(),
            "media_dir": plan.project_media_dir.as_ref().map(|dir| dir.display().to_string()),
            "snapshot_revision": plan.snapshot_revision,
        }))
    } else {
        None
    };
    let warnings = crate::render_guard::output_warnings(
        &rendered.pitch_edit_application,
        rendered.peak,
        rendered.clipped,
    );
    let peak_guard = plan
        .request
        .peak_guard_dbfs
        .map(|target_dbfs| peak_guard_receipt(target_dbfs, &rendered));
    let mut result = json!({
        "ok": true,
        "snapshot_revision": plan.snapshot_revision,
        "start_sec": plan.start_sec,
        "end_sec": plan.end_sec,
        "sample_rate": plan.sample_rate,
        "channels": rendered.channels,
        "format": plan.format,
        "quality": plan.request.quality,
        "duration_sec": plan.end_sec - plan.start_sec,
        "output_path": rendered.path.display(),
        "bytes_written": rendered.bytes,
        "sha256": rendered.sha256,
        "participating_tracks": plan.participating,
        "participating_track_details": preview::participating_track_details(&plan.snapshot, &plan.participating),
        "excluded_tracks": plan.excluded_tracks,
        "split_files": split_files,
        "missing_media": plan.missing_media,
        "collected_media": collected,
        "peak_linear": rendered.peak,
        "peak_dbfs": if rendered.peak > 0.0 { Some(20.0 * rendered.peak.log10()) } else { None },
        "clipped_samples": rendered.clipped,
        "sample_frames_exported": rendered.samples,
        "frames": rendered.samples,
        "last_word": last_word,
        "last_clip": last_clip,
        "apply_pitch_edit": plan.apply_pitch_edit,
        "pitch_edit_application": rendered.pitch_edit_application,
        "warnings": warnings,
        "project_copy": project_copy,
    });
    if let Some(receipt) = peak_guard {
        result["peak_guard"] = receipt;
    }
    Ok(result)
}

fn last_word_from_library(
    host: &dyn EditorHost,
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

pub fn execute_export_midi(
    host: &dyn EditorHost,
    request: ExportMidiRequest,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    let state = host;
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
        .io()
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
    let (written, total_bytes, sha256) = path_safety::write_bytes_atomic_resolved(
        state,
        control,
        &output,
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
        "output_path": written.display(),
        "bytes_written": total_bytes,
        "sha256": sha256,
        "note_count": export_data.notes.len(),
        "expression_count": export_data.expression.len(),
        "start_sec": if start.is_finite() { Some(start) } else { None },
        "end_sec": if end.is_finite() { Some(end) } else { None },
        "selected_note_indices": request.note_indices,
    }))
}

// ── Pitch-line MIDI export (GAME-backed pitch-curve export) ──────────────────

const PITCH_MIDI_TRACK_BUDGET: usize = 4096;

fn pitch_midi_export_track_name(timeline: &TimelineState, track: &PitchMidiExportTrack) -> String {
    track
        .name
        .clone()
        .filter(|name| !name.trim().is_empty())
        .or_else(|| {
            timeline
                .tracks
                .iter()
                .find(|candidate| candidate.id == track.track_id)
                .map(|candidate| candidate.name.clone())
        })
        .unwrap_or_else(|| "Track".to_string())
}

fn validate_pitch_midi_export_tracks(tracks: &[PitchMidiExportTrack]) -> Result<(), Failure> {
    if tracks.is_empty() {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "tracks must contain at least one export range",
        )
        .with_details(json!({
            "field": "tracks",
            "next_action": "Read hfs_query(kind=clips) and pass one entry per range."
        })));
    }
    if tracks.len() > PITCH_MIDI_TRACK_BUDGET {
        return Err(Failure::new(
            McpErrorCode::McpResourceLimit.as_str(),
            "tracks exceeds the item budget (max 4096 ranges)",
        )
        .with_details(json!({
            "field": "tracks",
            "requested": tracks.len(),
            "limit": PITCH_MIDI_TRACK_BUDGET,
        })));
    }
    for (index, track) in tracks.iter().enumerate() {
        if track.track_id.trim().is_empty() || track.root_track_id.trim().is_empty() {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                format!("tracks[{index}] needs both track_id and root_track_id"),
            )
            .with_details(json!({ "field": format!("tracks[{index}]") })));
        }
        if !track.start_sec.is_finite()
            || !track.end_sec.is_finite()
            || track.start_sec < 0.0
            || track.end_sec <= track.start_sec
        {
            return Err(Failure::new(
                McpErrorCode::InvalidArgument.as_str(),
                format!("tracks[{index}] must have finite 0 <= start_sec < end_sec"),
            )
            .with_details(json!({ "field": format!("tracks[{index}]") })));
        }
    }
    Ok(())
}

fn kernel_pitch_midi_tracks(
    timeline: &TimelineState,
    tracks: &[PitchMidiExportTrack],
) -> Vec<hifishifter_kernel::midi_export::MidiExportTrackEntry> {
    tracks
        .iter()
        .map(
            |track| hifishifter_kernel::midi_export::MidiExportTrackEntry {
                track_id: track.track_id.clone(),
                root_track_id: track.root_track_id.clone(),
                name: pitch_midi_export_track_name(timeline, track),
                start_sec: track.start_sec,
                end_sec: track.end_sec,
                clip_id: track.clip_id.clone(),
            },
        )
        .collect()
}

fn pitch_midi_export_failure(error: &str) -> Failure {
    match error {
        "cancelled" => Failure::new("MCP_CANCELLED", "pitch MIDI export cancelled"),
        "pitch_midi_export_busy" => Failure::new(
            McpErrorCode::McpBusy.as_str(),
            "another pitch MIDI export is already running",
        )
        .with_details(json!({ "retryable": true })),
        "no_pitch_data" => Failure::new(
            McpErrorCode::PitchUnavailable.as_str(),
            "the requested ranges contain no pitch data to export",
        ),
        other => {
            if let Some(detail) = other.strip_prefix("io_error: ") {
                return Failure::new(
                    McpErrorCode::SaveFailed.as_str(),
                    format!("pitch MIDI export could not write the output: {detail}"),
                );
            }
            if let Some(detail) = other.strip_prefix("midi_write_error: ") {
                return Failure::new(
                    McpErrorCode::SaveFailed.as_str(),
                    format!("pitch MIDI encoding failed: {detail}"),
                );
            }
            Failure::new(McpErrorCode::EditorTaskFailed.as_str(), other.to_owned())
        }
    }
}

/// Export edited pitch curves (not a MIDI take) with GAME-backed note
/// boundaries. Read-only: never edits the project, undo history or dirty state.
pub fn execute_export_pitch_midi(
    host: &dyn EditorHost,
    request: ExportPitchMidiRequest,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<Value, Failure> {
    let state = host;
    let control = host.control();
    let instance = &control.instance_id;
    let (snapshot, revision) = snapshot_and_stamp(state, instance);
    if let Some(expected) = &request.expected_revision {
        if revision != *expected {
            return Err(Failure::new(
                McpErrorCode::RevisionConflict.as_str(),
                "The project changed; export refused before reading the pitch curve.",
            )
            .with_details(json!({ "current_revision": revision })));
        }
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new("MCP_CANCELLED", "pitch MIDI export cancelled"));
    }
    validate_pitch_midi_export_tracks(&request.tracks)?;
    let output = path_safety::ensure_allowed_output(
        state,
        control,
        &request.output_path,
        "output_path",
        request.overwrite.unwrap_or(false),
    )?;
    let ext = output
        .io()
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default();
    if !ext.eq_ignore_ascii_case("mid") && !ext.eq_ignore_ascii_case("midi") {
        return Err(Failure::new(
            McpErrorCode::InvalidArgument.as_str(),
            "output_path must be an absolute .mid or .midi path",
        ));
    }

    let meta = state.project_meta_payload();
    let segmentation_mode = match request.segmentation_mode {
        ContractPitchMidiSegmentationMode::Auto => {
            hifishifter_kernel::midi_export::PitchMidiSegmentationMode::Auto
        }
        ContractPitchMidiSegmentationMode::Legacy => {
            hifishifter_kernel::midi_export::PitchMidiSegmentationMode::Legacy
        }
    };
    let project_scale_notes = if snapshot.project_scale_notes.is_empty() {
        hifishifter_kernel::state::scale_notes_for_key(&meta.base_scale).unwrap_or_default()
    } else {
        snapshot.project_scale_notes.clone()
    };

    let parent = output
        .io()
        .parent()
        .ok_or_else(|| Failure::new("SAVE_FAILED", "output path has no parent directory"))?;
    let temp = tempfile::Builder::new()
        .prefix(".hfs-pitch-midi-")
        .suffix(".mid")
        .tempfile_in(parent)
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let temp_path = temp.into_temp_path();
    let _ = fs::remove_file(&temp_path);

    let kernel_request = hifishifter_kernel::midi_export::MidiExportRequest {
        output_path: path_safety::path_string(&temp_path),
        tracks: kernel_pitch_midi_tracks(&snapshot, &request.tracks),
        bpm: snapshot.bpm,
        beats_per_bar: meta.beats_per_bar,
        base_scale: meta.base_scale.clone(),
        project_scale_notes,
        segmentation_mode,
        export_slides_as_pitch_bend: request.export_slides_as_pitch_bend,
        move_export_region_to_start: request.move_export_region_to_start,
    };
    let cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Acquire));
    let outcome = hifishifter_kernel::midi_export::export_pitch_to_midi_with_cancel(
        &snapshot,
        kernel_request,
        &cancelled,
    );
    if outcome.get("ok").and_then(Value::as_bool) != Some(true) {
        let error = outcome
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("pitch_midi_export_failed");
        return Err(pitch_midi_export_failure(error));
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Failure::new("MCP_CANCELLED", "pitch MIDI export cancelled"));
    }
    let mut file = fs::File::open(&temp_path)
        .map_err(|error| Failure::new("SAVE_FAILED", error.to_string()))?;
    let (bytes_written, sha256) = path_safety::file_length_and_sha(&mut file)?;
    path_safety::publish_temp_path(
        state,
        output.io(),
        temp_path,
        request.overwrite.unwrap_or(false),
    )?;

    let warnings = outcome
        .get("warnings")
        .cloned()
        .unwrap_or_else(|| json!([]));
    Ok(json!({
        "ok": true,
        "snapshot_revision": revision,
        "output_path": output.display(),
        "bytes_written": bytes_written,
        "sha256": sha256,
        "note_count": outcome.get("noteCount").cloned().unwrap_or(json!(0)),
        "game_note_count": outcome.get("gameNoteCount").cloned().unwrap_or(json!(0)),
        "legacy_note_count": outcome.get("legacyNoteCount").cloned().unwrap_or(json!(0)),
        "game_window_count": outcome.get("gameWindowCount").cloned().unwrap_or(json!(0)),
        "fallback_range_count": outcome.get("fallbackRangeCount").cloned().unwrap_or(json!(0)),
        "warnings": warnings,
        "elapsed_ms": outcome.get("elapsedMs").cloned().unwrap_or(json!(0)),
        "segmentation_mode": match request.segmentation_mode {
            ContractPitchMidiSegmentationMode::Auto => "auto",
            ContractPitchMidiSegmentationMode::Legacy => "legacy",
        },
        "export_slides_as_pitch_bend": request.export_slides_as_pitch_bend,
        "move_export_region_to_start": request.move_export_region_to_start,
    }))
}

/// Read-only preview: coverage and GAME window counts, no audio read or inference.
pub fn execute_preview_pitch_midi_export(
    host: &dyn EditorHost,
    request: PreviewPitchMidiExportRequest,
) -> Result<Value, Failure> {
    let state = host;
    let control = host.control();
    let instance = &control.instance_id;
    let (snapshot, revision) = snapshot_and_stamp(state, instance);
    validate_pitch_midi_export_tracks(&request.tracks)?;
    let entries = kernel_pitch_midi_tracks(&snapshot, &request.tracks);
    let preview =
        hifishifter_kernel::pitch_midi_export::preview_pitch_midi_export(&snapshot, &entries);
    let tracks: Vec<Value> = preview
        .tracks
        .iter()
        .map(|track| {
            json!({
                "name": track.name,
                "start_sec": track.start_sec,
                "end_sec": track.end_sec,
                "audio_covered_sec": track.audio_covered_sec,
                "audio_uncovered_sec": track.audio_uncovered_sec,
                "game_window_count": track.game_window_count,
            })
        })
        .collect();
    Ok(json!({
        "ok": true,
        "snapshot_revision": revision,
        "game_available": preview.game_available,
        "game_unavailable_reason": preview.game_unavailable_reason,
        "total_sec": preview.total_sec,
        "audio_covered_sec": preview.audio_covered_sec,
        "audio_uncovered_sec": preview.audio_uncovered_sec,
        "game_window_count": preview.game_window_count,
        "game_unit_count": preview.game_unit_count,
        "legacy_unit_count": preview.legacy_unit_count,
        "tracks": tracks,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_format_must_match_the_output_extension() {
        let directory = std::env::temp_dir();
        let wav = directory.join("mcp-export-contract.wav");
        let (_, format) =
            validate_output_path(&wav.to_string_lossy(), Some(AudioExportFormat::Wav)).unwrap();
        assert_eq!(format, AudioExportFormat::Wav);
        assert_eq!(
            validate_output_path(&wav.to_string_lossy(), Some(AudioExportFormat::Mp3))
                .unwrap_err()
                .code,
            "INVALID_ARGUMENT"
        );
        assert_eq!(
            validate_output_path(
                &directory.join("mcp-export-contract.ogg").to_string_lossy(),
                None
            )
            .unwrap_err()
            .code,
            "INVALID_ARGUMENT"
        );
        assert_eq!(
            validate_output_path("relative.wav", None).unwrap_err().code,
            "INVALID_ARGUMENT"
        );
    }

    #[test]
    fn export_quality_fields_are_validated_against_the_selected_format() {
        let quality = AudioExportQuality {
            mp3_bitrate: Some(Mp3BitrateModeSpec::Cbr { bitrate_kbps: 128 }),
            ..Default::default()
        };
        assert_eq!(
            build_output_spec(AudioExportFormat::Wav, Some(&quality))
                .unwrap_err()
                .code,
            "INVALID_ARGUMENT"
        );
        assert!(build_output_spec(AudioExportFormat::Mp3, Some(&quality)).is_ok());

        let flac_quality = AudioExportQuality {
            bit_depth: Some(AudioExportBitDepth::F32),
            ..Default::default()
        };
        assert_eq!(
            build_output_spec(AudioExportFormat::Flac, Some(&flac_quality))
                .unwrap_err()
                .code,
            "INVALID_ARGUMENT"
        );
        assert_eq!(
            build_output_spec(
                AudioExportFormat::Flac,
                Some(&AudioExportQuality {
                    flac_compression_level: Some(9),
                    ..Default::default()
                })
            )
            .unwrap_err()
            .code,
            "INVALID_ARGUMENT"
        );
        assert_eq!(
            build_output_spec(
                AudioExportFormat::Mp3,
                Some(&AudioExportQuality {
                    bit_depth: Some(AudioExportBitDepth::I16),
                    ..Default::default()
                })
            )
            .unwrap_err()
            .code,
            "INVALID_ARGUMENT"
        );
    }

    fn pitch_export_request(output: &std::path::Path) -> hifishifter_mcp::ExportPitchMidiRequest {
        hifishifter_mcp::ExportPitchMidiRequest {
            tracks: vec![hifishifter_mcp::PitchMidiExportTrack {
                track_id: "track_main".into(),
                root_track_id: "track_main".into(),
                name: Some("Lead".into()),
                start_sec: 0.0,
                end_sec: 1.0,
                clip_id: None,
            }],
            output_path: output.to_string_lossy().into_owned(),
            segmentation_mode: hifishifter_mcp::PitchMidiSegmentationMode::Auto,
            export_slides_as_pitch_bend: false,
            move_export_region_to_start: false,
            overwrite: None,
            expected_revision: None,
        }
    }

    fn pitch_export_state(dir: &std::path::Path) -> crate::document::DocumentRuntime {
        let state = crate::document::DocumentRuntime::default();
        {
            let mut timeline = state.timeline.lock().unwrap();
            let root = timeline.tracks[0].id.clone();
            timeline.ensure_params_for_root(&root);
            let params = timeline.params_by_root_track.get_mut(&root).unwrap();
            params.pitch_orig = vec![60.0; 200];
            params.pitch_edit = vec![60.0; 200];
        }
        state.control.set_permissions(crate::McpPermissions {
            file_roots: vec![dir.to_path_buf()],
            ..Default::default()
        });
        state
    }

    #[test]
    fn pitch_midi_export_writes_a_file_and_reports_note_counts() {
        let dir = tempfile::tempdir().unwrap();
        let state = pitch_export_state(dir.path());
        let output = dir.path().join("pitch.mid");
        let value = execute_export_pitch_midi(&state, pitch_export_request(&output), None).unwrap();
        assert_eq!(value["ok"], true);
        assert!(value["note_count"].as_u64().unwrap() >= 1);
        assert!(output.exists());
        assert!(value["sha256"].as_str().is_some_and(|sha| !sha.is_empty()));
        assert!(value["bytes_written"].as_u64().unwrap() > 0);
        assert!(value["snapshot_revision"].as_str().is_some());
    }

    #[test]
    fn pitch_midi_export_rejects_missing_tracks_bad_range_and_bad_extension() {
        let dir = tempfile::tempdir().unwrap();
        let state = pitch_export_state(dir.path());
        let mut request = pitch_export_request(&dir.path().join("pitch.mid"));
        request.tracks.clear();
        assert_eq!(
            execute_export_pitch_midi(&state, request, None)
                .unwrap_err()
                .code,
            "INVALID_ARGUMENT"
        );
        let mut request = pitch_export_request(&dir.path().join("pitch.mid"));
        request.tracks[0].end_sec = 0.0;
        assert_eq!(
            execute_export_pitch_midi(&state, request, None)
                .unwrap_err()
                .code,
            "INVALID_ARGUMENT"
        );
        let mut request = pitch_export_request(&dir.path().join("pitch.wav"));
        request.tracks[0].end_sec = 1.0;
        assert_eq!(
            execute_export_pitch_midi(&state, request, None)
                .unwrap_err()
                .code,
            "INVALID_ARGUMENT"
        );
    }

    #[test]
    fn preview_pitch_midi_export_reports_coverage_without_writing() {
        let dir = tempfile::tempdir().unwrap();
        let state = pitch_export_state(dir.path());
        let request = hifishifter_mcp::PreviewPitchMidiExportRequest {
            tracks: pitch_export_request(&dir.path().join("pitch.mid")).tracks,
        };
        let value = execute_preview_pitch_midi_export(&state, request).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["audio_covered_sec"], 0.0);
        assert_eq!(value["audio_uncovered_sec"], 1.0);
        assert_eq!(value["legacy_unit_count"], 1);
        assert!(!dir.path().join("pitch.mid").exists());
    }

    #[test]
    fn wav_streaming_decision_uses_the_pcm_budget_and_format() {
        assert!(!wav_should_stream(
            AudioExportFormat::Wav,
            MAX_EXPORT_PCM_BYTES
        ));
        assert!(wav_should_stream(
            AudioExportFormat::Wav,
            MAX_EXPORT_PCM_BYTES + 1
        ));
        assert!(!wav_should_stream(
            AudioExportFormat::Mp3,
            MAX_EXPORT_PCM_BYTES + 1
        ));
    }

    #[test]
    fn project_copy_keeps_the_project_display_name() {
        let dir = tempfile::tempdir().unwrap();
        let state = crate::document::DocumentRuntime::default();
        state.project.lock().unwrap().name = "Voice 交付定稿".to_string();
        state.control.set_permissions(crate::McpPermissions {
            file_roots: vec![dir.path().to_path_buf()],
            ..Default::default()
        });
        let copy = dir.path().join("final.hshp");
        let resolved = path_safety::ensure_allowed_output(
            &state,
            &state.control,
            &copy.to_string_lossy(),
            "project_copy_path",
            false,
        )
        .unwrap();
        write_project_copy(&state, &state.control, &resolved, &HashMap::new(), false).unwrap();
        let bytes = std::fs::read(&copy).unwrap();
        let pf = hifishifter_kernel::project::load_project_file(&bytes).unwrap();
        assert_eq!(pf.name, "Voice 交付定稿");
    }

    #[test]
    fn project_copy_records_relative_media_paths_without_verbatim_prefixes() {
        let dir = tempfile::tempdir().unwrap();
        let handoff = dir.path().join("handoff");
        let media_dir = handoff.join("media");
        std::fs::create_dir_all(&media_dir).unwrap();
        let media = media_dir.join("take.wav");
        std::fs::write(&media, b"RIFF....").unwrap();

        let state = crate::document::DocumentRuntime::default();
        {
            let mut timeline = state.timeline.lock().unwrap();
            let track = timeline.add_track(Some("Voice".to_string()), None, None);
            timeline.add_clip(
                Some(track),
                Some("take".to_string()),
                Some(0.0),
                Some(1.0),
                Some(media.to_string_lossy().to_string()),
            );
        }
        state.control.set_permissions(crate::McpPermissions {
            file_roots: vec![dir.path().to_path_buf()],
            ..Default::default()
        });

        let copy = handoff.join("copy.hshp");
        std::fs::create_dir_all(copy.parent().unwrap()).unwrap();
        let resolved = path_safety::ensure_allowed_output(
            &state,
            &state.control,
            &copy.to_string_lossy(),
            "project_copy_path",
            false,
        )
        .unwrap();
        let mut media_map = HashMap::new();
        media_map.insert(
            media.to_string_lossy().to_string(),
            path_safety::path_string(&media),
        );
        write_project_copy(&state, &state.control, &resolved, &media_map, false).unwrap();

        let pf =
            hifishifter_kernel::project::load_project_file(&std::fs::read(&copy).unwrap()).unwrap();
        let take = &pf.timeline.clips[0].takes[0];
        assert_eq!(take.source_path_relative.as_deref(), Some("media/take.wav"));
        assert!(
            !take
                .source_path
                .as_deref()
                .unwrap_or_default()
                .contains("\\\\?\\"),
            "project copy leaked a verbatim path: {:?}",
            take.source_path
        );
    }
}
