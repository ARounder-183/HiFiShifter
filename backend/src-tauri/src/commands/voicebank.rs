//! Voicebank files are independent of project state. Only `import` touches the timeline.
use crate::state::AppState;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};
use tauri::State;

fn contained(root: &Path, relative: &str) -> Result<PathBuf, String> {
    let path = root
        .join(relative)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !path.starts_with(root) || !path.is_file() {
        return Err("音源路径越界或不存在".into());
    }
    Ok(path)
}

fn validate(doc: &Value) -> Result<(), String> {
    let duration = doc["duration"]
        .as_f64()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("无效的音频时长")?;
    if doc["version"] != 1 {
        return Err("不支持的标记版本".into());
    }
    let phones = doc["phones"].as_array().ok_or("缺少音素")?;
    let syllables = doc["syllables"].as_array().ok_or("缺少音节")?;
    let mut ids = HashSet::new();
    let mut last = 0.0;
    for p in phones {
        let start = p["start"].as_f64().ok_or("无效的音素起点")?;
        let end = p["end"].as_f64().ok_or("无效的音素终点")?;
        let id = p["id"].as_str().ok_or("缺少音素 ID")?;
        if !start.is_finite()
            || !end.is_finite()
            || start < last - 1e-6
            || end <= start
            || end > duration + 1e-6
            || !ids.insert(id)
        {
            return Err("音素区间越界、重叠或 ID 重复".into());
        }
        if !matches!(
            p["role"].as_str(),
            Some("onset" | "nucleus" | "coda" | "breath")
        ) {
            return Err("无效音素角色".into());
        }
        last = end;
    }
    let mut covered = HashSet::new();
    for s in syllables {
        let members = s["phones"].as_array().ok_or("缺少音节音素")?;
        if members.is_empty() {
            return Err("音节不能为空".into());
        }
        for member in members {
            let id = member.as_str().ok_or("无效音素引用")?;
            if !ids.contains(id) || !covered.insert(id) {
                return Err("无效或重复的音节音素引用".into());
            }
        }
    }
    if covered.len() != ids.len() {
        return Err("存在不属于任何音节的音素".into());
    }
    for s in syllables {
        if let Some(anchor) = s["vowelAnchor"].as_f64() {
            let members = s["phones"].as_array().unwrap();
            let first = phones.iter().find(|p| p["id"] == members[0]).unwrap();
            let last = phones
                .iter()
                .find(|p| p["id"] == members[members.len() - 1])
                .unwrap();
            if !anchor.is_finite()
                || anchor < first["start"].as_f64().unwrap()
                || anchor > last["end"].as_f64().unwrap()
            {
                return Err("元音锚点不在音节内".into());
            }
        }
    }
    Ok(())
}

pub(super) fn scan(directory: String) -> Result<Value, String> {
    let root = Path::new(&directory)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !root.is_dir() {
        return Err("请选择音源库文件夹".into());
    }
    let mut pending = vec![root.clone()];
    let mut files = vec![];
    let mut errors = vec![];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            if entry.file_type().map_err(|e| e.to_string())?.is_symlink() {
                continue;
            }
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if !path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
            {
                continue;
            }
            let relative = path
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            let marks = path.with_extension("marks.json");
            let document = if marks.exists() {
                match fs::read(&marks)
                    .map_err(|e| e.to_string())
                    .and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|e| e.to_string()))
                    .and_then(|v| {
                        validate(&v)?;
                        Ok(v)
                    }) {
                    Ok(v) => Some(v),
                    Err(e) => {
                        errors.push(format!("{relative}: {e}"));
                        None
                    }
                }
            } else {
                None
            };
            files.push(
                json!({"relative": relative, "path": path.to_string_lossy(), "document": document}),
            );
            if files.len() > 20000 {
                return Err("音源库超过 20000 句，请按录音批次打开".into());
            }
        }
    }
    files.sort_by(|a, b| a["relative"].as_str().cmp(&b["relative"].as_str()));
    Ok(json!({"directory": root.to_string_lossy(), "files": files, "errors": errors}))
}

pub(super) fn save(
    directory: String,
    relative: String,
    mut document: Value,
    revision: u64,
) -> Result<Value, String> {
    static WRITER: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _writer = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    let root = Path::new(&directory)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let audio = contained(&root, &relative)?;
    if !audio
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        return Err("只支持 WAV 配套标记".into());
    }
    let marks = audio.with_extension("marks.json");
    if marks.is_symlink() {
        return Err("标记文件不能是符号链接".into());
    }
    if marks.exists() {
        let old: Value = serde_json::from_slice(&fs::read(&marks).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if old["revision"].as_u64().unwrap_or(0) != revision {
            return Err("标记已被其他窗口或工具修改，请重新打开音源库后再编辑".into());
        }
    }
    validate(&document)?;
    let header = crate::audio_utils::try_read_audio_header_only(&audio).ok_or("无法读取源音频")?;
    if (document["duration"].as_f64().unwrap() - header.duration_sec).abs() > 0.01 {
        return Err("标记时长与 WAV 不一致，请重新制备".into());
    }
    document["revision"] = json!(revision + 1);
    document["source"] = json!("manual");
    let temp = marks.with_extension(format!("{}.tmp", uuid::Uuid::new_v4()));
    fs::write(
        &temp,
        serde_json::to_vec_pretty(&document).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if let Err(e) = fs::rename(&temp, &marks) {
        let _ = fs::remove_file(temp);
        return Err(e.to_string());
    }
    Ok(document)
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
    fn rejects_overlap_and_missing_membership() {
        let mut d = json!({"version":1,"duration":1,"phones":[{"id":"a","start":0,"end":0.6,"role":"nucleus"},{"id":"t","start":0.5,"end":0.8,"role":"onset"}],"syllables":[{"phones":["a","t"]}]});
        assert!(validate(&d).is_err());
        d["phones"][1]["start"] = json!(0.6);
        assert!(validate(&d).is_ok());
        d["syllables"][0]["phones"] = json!(["a"]);
        assert!(validate(&d).is_err());
    }

    #[test]
    fn accepts_breath_and_unnamed_intervals_during_manual_editing() {
        let mut d = json!({"version":1,"duration":1,"phones":[
            {"id":"br","label":"br","start":0,"end":0.2,"role":"breath"},
            {"id":"merged","label":"","start":0.2,"end":1,"role":"nucleus"}
        ],"syllables":[{"phones":["br"],"vowelAnchor":0},{"phones":["merged"],"vowelAnchor":0.2}]});
        assert!(validate(&d).is_ok());
        d["phones"][0]["role"] = json!("unknown");
        assert!(validate(&d).is_err());
    }
}
