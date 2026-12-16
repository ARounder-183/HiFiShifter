//! Voicebank files are independent of project state. Only `import` touches the timeline.
//!
//! The v1 schema, validation, library loading and review publishing live in
//! `hifishifter_mcp::voicebank` so the App UI commands and MCP tools share one
//! authoritative implementation.
use crate::state::AppState;
use hifishifter_mcp::voicebank::{
    compute_library_revision, load_library, publish_review_update, read_wav_info, sha256_file,
    MarksPatch, PhraseIndexEntry, PhraseMarks, ReviewActor, ReviewPublishRequest, VoicebankError,
    VoicebankManifest,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::{Path, PathBuf},
};
use tauri::State;

fn format_error(error: &VoicebankError) -> String {
    let mut message = format!("{}: {}", error.code.as_str(), error.message);
    if !error.issues.is_empty() {
        message.push('\n');
        for issue in &error.issues {
            message.push_str(&format!(
                "{}:{}: {} ({})\n",
                issue.file,
                issue.field_path,
                issue.message,
                issue.code.as_str()
            ));
        }
    }
    message
}

fn is_wav(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("wav"))
}

/// Canonicalize a directory and reject non-directories or encoded escapes.
fn canonical_directory(directory: String) -> Result<PathBuf, String> {
    let root = Path::new(&directory)
        .canonicalize()
        .map_err(|error| error.to_string())?;
    if !root.is_dir() {
        return Err("请选择音源库文件夹".into());
    }
    Ok(root)
}

fn manifest_path_for(root: &Path) -> PathBuf {
    root.join("voicebank.json")
}

fn manifest_json(manifest: &VoicebankManifest) -> Value {
    serde_json::to_value(manifest).unwrap_or(Value::Null)
}

fn loaded_library_to_json(root: &Path, manifest_path: &Path) -> Result<Value, VoicebankError> {
    let library = load_library(manifest_path)?;
    let mut files = Vec::with_capacity(library.manifest.phrases.len());
    for entry in &library.manifest.phrases {
        let loaded = library.phrases.get(&entry.phrase_id);
        files.push(json!({
            "index": entry,
            "wav_path": root.join(&entry.wav_rel_path).to_string_lossy(),
            "document": loaded.map(|p| p.marks.clone()),
            "error": Value::Null,
        }));
    }
    Ok(json!({
        "directory": root.to_string_lossy(),
        "manifest": manifest_json(&library.manifest),
        "manifest_path": manifest_path.to_string_lossy(),
        "library_revision": library.library_revision,
        "files": files,
        "errors": [],
    }))
}

fn walk_files(root: &Path, current: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(current).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let ty = entry.file_type().map_err(|error| error.to_string())?;
        if ty.is_symlink() {
            continue;
        }
        let path = entry.path();
        if path.strip_prefix(root).ok().is_some_and(|relative| {
            relative
                .components()
                .next()
                .is_some_and(|part| part.as_os_str() == "review")
        }) {
            continue;
        }
        if ty.is_dir() {
            walk_files(root, &path, out)?;
        } else if ty.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

fn fallback_scan(root: &Path) -> Result<Value, String> {
    let mut all = Vec::new();
    walk_files(root, root, &mut all)?;
    all.sort();

    let mut files = Vec::new();
    let mut errors = Vec::new();
    let mut marks_by_phrase = BTreeMap::new();
    let mut indexes = Vec::new();

    for wav_path in all.iter().filter(|path| is_wav(path)) {
        let relative = wav_path
            .strip_prefix(root)
            .map_err(|error| error.to_string())?
            .to_string_lossy()
            .replace('\\', "/");
        let marks_path = wav_path.with_extension("marks.json");
        let marks_rel = marks_path
            .strip_prefix(root)
            .map_err(|error| error.to_string())?
            .to_string_lossy()
            .replace('\\', "/");
        let wav_rel = relative.clone();
        let wav_info = read_wav_info(wav_path).ok();
        let digest = sha256_file(wav_path).ok();
        let mut file_error: Option<String> = None;
        let mut document: Option<PhraseMarks> = None;

        if marks_path.is_file() {
            match fs::read(&marks_path)
                .map_err(|error| error.to_string())
                .and_then(|bytes| {
                    serde_json::from_slice::<PhraseMarks>(&bytes).map_err(|error| error.to_string())
                }) {
                Ok(marks) => {
                    let mut problems = Vec::new();
                    if let Err(error) = marks.validate() {
                        problems.push(error);
                    }
                    if let Some(info) = &wav_info {
                        if marks.sample_rate != info.sample_rate {
                            problems.push(format!(
                                "sample_rate {} != WAV {}",
                                marks.sample_rate, info.sample_rate
                            ));
                        }
                        let actual_duration =
                            info.frames as f64 / f64::from(info.sample_rate.max(1));
                        if (marks.duration_sec - actual_duration).abs()
                            > 1.0 / f64::from(info.sample_rate.max(1)) + 1e-6
                        {
                            problems.push(format!(
                                "duration_sec {} != WAV {}",
                                marks.duration_sec, actual_duration
                            ));
                        }
                    } else {
                        problems.push("cannot decode WAV header".into());
                    }
                    if let Some(digest) = &digest {
                        if marks.content_sha256 != *digest {
                            problems.push("content_sha256 does not match WAV bytes".into());
                        }
                    } else {
                        problems.push("cannot hash WAV file".into());
                    }
                    if marks.wav_rel_path != wav_rel {
                        problems.push(format!(
                            "wav_rel_path '{}' does not match '{}'",
                            marks.wav_rel_path, wav_rel
                        ));
                    }
                    if problems.is_empty() {
                        document = Some(marks.clone());
                        marks_by_phrase.insert(marks.phrase_id.clone(), marks.clone());
                    } else {
                        file_error = Some(problems.join("; "));
                    }
                }
                Err(error) => file_error = Some(error),
            }
        } else {
            file_error = Some(format!("缺少标记文件 {marks_rel}"));
        }

        let (phrase_id, wav_rel_path, content_sha256, duration_sec, lyric, review_state, tags) =
            if let Some(marks) = &document {
                (
                    marks.phrase_id.clone(),
                    marks.wav_rel_path.clone(),
                    marks.content_sha256.clone(),
                    marks.duration_sec,
                    marks.lyric.clone(),
                    marks.review_state,
                    marks
                        .tags
                        .iter()
                        .map(|tag| tag.tag.clone())
                        .collect::<HashSet<_>>()
                        .into_iter()
                        .collect::<Vec<_>>(),
                )
            } else {
                let default_phrase_id = wav_path
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().to_string())
                    .unwrap_or_else(|| wav_rel.clone());
                let duration = wav_info
                    .as_ref()
                    .map(|info| info.frames as f64 / f64::from(info.sample_rate.max(1)))
                    .unwrap_or(0.0);
                (
                    default_phrase_id,
                    wav_rel.clone(),
                    digest.unwrap_or_default(),
                    duration,
                    None,
                    Default::default(),
                    Vec::new(),
                )
            };
        // Prefer the marks document's identity when it parsed but failed a
        // consistency check (e.g. stale hash), so the user can locate it.
        let (phrase_id, tags) = match &document {
            Some(marks) => (
                marks.phrase_id.clone(),
                marks
                    .tags
                    .iter()
                    .map(|tag| tag.tag.clone())
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect::<Vec<_>>(),
            ),
            None => (phrase_id, tags),
        };
        let index = PhraseIndexEntry {
            phrase_id: phrase_id.clone(),
            wav_rel_path,
            marks_rel_path: marks_rel,
            content_sha256,
            duration_sec,
            lyric_summary: lyric,
            review_state,
            tags,
        };
        if let Some(error) = &file_error {
            errors.push(format!("{wav_rel}: {error}"));
        }
        indexes.push(index.clone());
        files.push(json!({
            "index": index,
            "wav_path": wav_path.to_string_lossy(),
            "document": document,
            "error": file_error,
        }));
    }

    // Orphan marks files should be reported rather than silently ignored.
    for marks_path in all.iter().filter(|path| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".marks.json"))
    }) {
        let wav_path = PathBuf::from(
            marks_path
                .to_string_lossy()
                .trim_end_matches(".marks.json")
                .to_string()
                + ".wav",
        );
        if !wav_path.is_file() {
            let relative = marks_path
                .strip_prefix(root)
                .map_err(|error| error.to_string())?
                .to_string_lossy()
                .replace('\\', "/");
            errors.push(format!("{relative}: 缺少对应 WAV 文件"));
        }
    }

    let name = root
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "Voicebank".into());
    let synthetic = VoicebankManifest {
        schema_version: 1,
        library_id: format!("scan-{name}"),
        name,
        singer: None,
        default_language: "und".into(),
        aligner_revision: None,
        phrases: indexes,
    };
    let revision = compute_library_revision(&synthetic, &marks_by_phrase);
    Ok(json!({
        "directory": root.to_string_lossy(),
        "manifest": Value::Null,
        "manifest_path": Value::Null,
        "library_revision": revision,
        "files": files,
        "errors": errors,
    }))
}

pub(super) fn scan(directory: String) -> Result<Value, String> {
    let root = canonical_directory(directory)?;
    let manifest_path = manifest_path_for(&root);
    if manifest_path.is_file() {
        match load_library(&manifest_path) {
            Ok(_) => {
                loaded_library_to_json(&root, &manifest_path).map_err(|error| format_error(&error))
            }
            Err(error) => {
                let manifest = fs::read(&manifest_path)
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<VoicebankManifest>(&bytes).ok())
                    .and_then(|manifest| serde_json::to_value(manifest).ok())
                    .unwrap_or(Value::Null);
                let messages: Vec<String> = if error.issues.is_empty() {
                    vec![format_error(&error)]
                } else {
                    error
                        .issues
                        .iter()
                        .map(|issue| {
                            format!(
                                "{}:{}: {} ({})",
                                issue.file,
                                issue.field_path,
                                issue.message,
                                issue.code.as_str()
                            )
                        })
                        .collect()
                };
                Ok(json!({
                    "directory": root.to_string_lossy(),
                    "manifest": manifest,
                    "manifest_path": manifest_path.to_string_lossy(),
                    "library_revision": "",
                    "files": [],
                    "errors": messages,
                }))
            }
        }
    } else {
        fallback_scan(&root)
    }
}

fn patch_from_document(document: &PhraseMarks) -> MarksPatch {
    MarksPatch {
        review_state: Some(document.review_state),
        language: Some(document.language.clone()),
        lyric: document.lyric.clone(),
        phones: Some(document.phones.clone()),
        syllables: Some(document.syllables.clone()),
        transitions: Some(document.transitions.clone()),
        tags: Some(document.tags.clone()),
    }
}

pub(super) fn save(
    directory: String,
    phrase_id: String,
    document: PhraseMarks,
    expected_library_revision: String,
) -> Result<Value, String> {
    let root = canonical_directory(directory)?;
    let manifest_path = manifest_path_for(&root);
    if !manifest_path.is_file() {
        return Err("音源库缺少 voicebank.json，请先用制备工具生成 v1 库".into());
    }
    if document.phrase_id != phrase_id {
        return Err(format!(
            "phrase_id mismatch: request '{}' document '{}'",
            phrase_id, document.phrase_id
        ));
    }
    let request = ReviewPublishRequest {
        expected_library_revision,
        phrase_id: phrase_id.clone(),
        actor: ReviewActor::Producer,
        patch: patch_from_document(&document),
        source: None,
        audit: Vec::new(),
    };
    let outcome =
        publish_review_update(&manifest_path, &request).map_err(|error| format_error(&error))?;
    let manifest = fs::read(&manifest_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<VoicebankManifest>(&bytes).ok());
    let index_entry = manifest
        .as_ref()
        .and_then(|manifest| {
            manifest
                .phrases
                .iter()
                .find(|entry| entry.phrase_id == phrase_id)
        })
        .cloned();
    Ok(json!({
        "library_revision": outcome.library_revision,
        "document": outcome.marks,
        "manifest": manifest,
        "index_entry": index_entry,
    }))
}

pub(super) fn audio(path: String) -> Result<Value, String> {
    let path = Path::new(&path);
    let header = crate::audio_utils::try_read_audio_header_only(path).ok_or("无法读取音频")?;
    // Phrase buffers are bounded; an accidental full song never allocates unbounded PCM.
    if header.duration_sec > 180.0 {
        return Err("句段超过 180 秒，请先用制备工具断句".into());
    }
    let (sample_rate, channels, samples) = crate::media::decode_media_audio_prefix_f32(
        path,
        None,
        (header.duration_sec * header.sample_rate as f64).ceil() as usize + 1,
    )?;
    use base64::Engine;
    let bytes: Vec<u8> = samples.iter().flat_map(|f| f.to_le_bytes()).collect();
    Ok(
        json!({"sampleRate": sample_rate, "channels": channels, "pcmBase64": base64::engine::general_purpose::STANDARD.encode(bytes)}),
    )
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportPart {
    path: String,
    start: f64,
    end: f64,
    offset: f64,
    fade_in: f64,
    fade_out: f64,
}

pub(super) fn import(
    state: State<'_, AppState>,
    parts: Vec<ImportPart>,
    track_id: Option<String>,
    target: f64,
    advance: bool,
    previous_clip_id: Option<String>,
    advance_to: Option<f64>,
) -> Result<crate::models::TimelineStatePayload, String> {
    if parts.is_empty() || parts.len() > 16 || !target.is_finite() || target < 0.0 {
        return Err("无效的放置请求".into());
    }
    let mut decisions = vec![];
    for part in &parts {
        let p = Path::new(&part.path);
        let h = crate::audio_utils::try_read_audio_header_only(p).ok_or("源音频不可用")?;
        if ![
            part.start,
            part.end,
            part.offset,
            part.fade_in,
            part.fade_out,
        ]
        .iter()
        .all(|v| v.is_finite())
            || part.start < 0.0
            || part.end <= part.start
            || part.end > h.duration_sec + 1e-4
            || part.fade_in < 0.0
            || part.fade_out < 0.0
            || target + part.offset < -1e-6
        {
            return Err("截取范围越界；请将光标移到起音之后，或校准标记".into());
        }
        decisions.push(crate::channel_policy::precompute_decision(
            Some(p),
            Some(h.channels),
            None,
            &crate::config::channel_import_policy(),
        ));
    }
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    if track_id
        .as_ref()
        .is_some_and(|id| !tl.tracks.iter().any(|t| &t.id == id))
    {
        return Err("目标轨道已不存在".into());
    }
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMedia);
    let mut track = track_id;
    let mut ids = vec![];
    let mut end = target;
    for (part, decision) in parts.iter().zip(decisions) {
        // Only an untouched, immediately preceding source window may be extended.
        // This preserves natural ka -> at -> ta without replaying the shared vowel/onset.
        if parts.len() == 1 {
            if let Some(c) = tl.clips.iter_mut().find(|c| {
                Some(&c.id) == previous_clip_id.as_ref()
                    && track.as_ref().is_none_or(|t| &c.track_id == t)
                    && c.source_path.as_deref() == Some(part.path.as_str())
                    && !c.reversed
                    && (c.playback_rate - 1.0).abs() < 1e-6
                    && (target - c.start_sec - c.length_sec).abs() < 0.025
                    && part.start >= c.source_start_sec
                    && part.start <= c.source_end_sec + 0.002
                    && part.end > c.source_end_sec
            }) {
                c.source_end_sec = part.end;
                c.length_sec = part.end - c.source_start_sec;
                c.fade_out_sec = part.fade_out.min(c.length_sec / 2.0);
                c.sync_take_from_flat();
                end = c.start_sec + c.length_sec;
                track = Some(c.track_id.clone());
                ids.push(c.id.clone());
                continue;
            }
        }
        let id = tl.import_audio_item(
            &part.path,
            track.clone(),
            Some((target + part.offset).max(0.0)),
            decision,
            None,
        );
        if let Some(c) = tl.clips.iter_mut().find(|c| c.id == id) {
            c.source_start_sec = part.start;
            c.source_end_sec = part.end;
            c.length_sec = part.end - part.start;
            c.fade_in_sec = part.fade_in.min(c.length_sec / 2.0);
            c.fade_out_sec = part.fade_out.min(c.length_sec / 2.0);
            c.snap_offset_sec = (-part.offset).max(0.0).min(c.length_sec);
            c.loop_enabled = false;
            c.sync_take_from_flat();
            track = Some(c.track_id.clone());
            end = end.max(c.start_sec + c.length_sec);
        }
        ids.push(id);
    }
    tl.selected_clip_id = ids.first().cloned();
    tl.selected_track_id = track;
    if advance {
        tl.playhead_sec = advance_to
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(end);
    }
    tl.project_sec = tl.project_sec.max(end);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = tl.to_payload();
    payload.created_clip_ids = Some(ids);
    payload.project = Some(state.project_meta_payload());
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_scan_finds_v1_marks_and_hash() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        fs::create_dir_all(root.join("phrases")).unwrap();
        let wav = root.join("phrases/line01.wav");
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 44_100,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav, spec).unwrap();
        for _ in 0..4410 {
            writer.write_sample(0i16).unwrap();
        }
        writer.finalize().unwrap();
        let digest = sha256_file(&wav).unwrap();
        let marks = PhraseMarks {
            schema_version: 1,
            phrase_id: "line01".into(),
            wav_rel_path: "phrases/line01.wav".into(),
            content_sha256: digest,
            sample_rate: 44_100,
            duration_sec: 0.1,
            language: "ja".into(),
            lyric: None,
            review_state: Default::default(),
            phones: vec![],
            syllables: vec![],
            transitions: vec![],
            tags: vec![],
        };
        fs::write(
            root.join("phrases/line01.marks.json"),
            serde_json::to_vec_pretty(&marks).unwrap(),
        )
        .unwrap();
        let result = fallback_scan(root).unwrap();
        assert_eq!(result["files"].as_array().unwrap().len(), 1);
        assert_eq!(result["files"][0]["index"]["phrase_id"], "line01");
        assert!(result["files"][0]["error"].is_null());
    }
}
