//! 插件自有时间线的编辑服务：只改 Local* 片段与本地轨，不触碰宿主。

use crate::editor::local_timeline::{
    self, LOCAL_AUDIO_CLIP_PREFIX, LOCAL_MIDI_CLIP_PREFIX, LOCAL_TRACK_PREFIX,
};
use crate::editor::origins::{ClipOrigin, TrackOrigin};
use crate::editor::session::EditorSession;
use crate::sync::MutexExt;
use hifishifter_kernel::editor::ParamHost;
use hifishifter_kernel::state::model::{
    BulkClipStatePatch, ClipStatePatch, DuplicateClipsBulkPayload, HistoryOp, MoveClipPayload,
};
use hifishifter_kernel::state::TimelineState;
use serde_json::{json, Value};

/// 一条命令是否由本模块接管。
pub(crate) fn is_local_clip_command(command: &str) -> bool {
    matches!(
        command,
        "move_clip"
            | "move_clips"
            | "set_clip_state"
            | "set_clips_state_bulk"
            | "split_clip"
            | "split_clips_at"
            | "remove_clip"
            | "remove_clips"
            | "duplicate_clips_bulk"
            | "copy_timeline_clips"
            | "paste_timeline_clipboard"
            | "has_timeline_clipboard"
    )
}

/// 本命令涉及的 clip id；`None` = 不针对具体片段（例如粘贴）。
pub(crate) fn clip_ids_for_command(command: &str, input: &Value) -> Option<Vec<String>> {
    let strings = |value: &Value| -> Vec<String> {
        value
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    };
    let from_objects = |value: &Value, key: &str| -> Vec<String> {
        value
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item[key].as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default()
    };
    match command {
        "move_clip" | "set_clip_state" | "split_clip" | "remove_clip" => Some(
            input["clipId"]
                .as_str()
                .map(str::to_owned)
                .into_iter()
                .collect(),
        ),
        "move_clips" => Some(from_objects(&input["moves"], "clipId")),
        "set_clips_state_bulk" => Some(from_objects(&input["updates"], "clipId")),
        "split_clips_at" | "remove_clips" | "copy_timeline_clips" => {
            Some(strings(&input["clipIds"]))
        }
        "duplicate_clips_bulk" => Some(strings(&input["payload"]["sourceClipIds"])),
        _ => None,
    }
}

/// 执行一条本地片段/轨道命令。返回 `None` 表示这条命令不属于本地编辑。
pub(crate) fn dispatch(
    session: &EditorSession,
    command: &str,
    input: Value,
) -> Result<Option<Value>, String> {
    match command {
        "move_clip" | "move_clips" => {
            let moves: Vec<MoveClipPayload> = if command == "move_clip" {
                vec![MoveClipPayload {
                    clip_id: input["clipId"].as_str().ok_or("clipId missing")?.to_owned(),
                    start_sec: input["startSec"].as_f64().unwrap_or(0.0),
                    track_id: input["trackId"].as_str().map(str::to_owned),
                    auto_fade_in_sec: input["autoFadeInSec"].as_f64(),
                    auto_fade_out_sec: input["autoFadeOutSec"].as_f64(),
                }]
            } else {
                serde_json::from_value(input["moves"].clone())
                    .map_err(|error| format!("invalid move payload: {error}"))?
            };
            edit_clips(
                session,
                HistoryOp::MoveClip,
                input["checkpoint"].as_bool().unwrap_or(true),
                |timeline| {
                    timeline.move_clips(&moves, !crate::settings_store::lock_param_lines());
                    Ok(())
                },
            )
        }
        "set_clip_state" => {
            let clip_id = input["clipId"].as_str().ok_or("clipId missing")?.to_owned();
            let patch: ClipStatePatch = serde_json::from_value(input.clone())
                .map_err(|error| format!("invalid clip state patch: {error}"))?;
            validate_local_patch(session, &clip_id, &patch)?;
            edit_clips(
                session,
                HistoryOp::EditClip,
                input["checkpoint"].as_bool().unwrap_or(true),
                |timeline| {
                    timeline.patch_clip_state(&clip_id, patch.clone());
                    Ok(())
                },
            )
        }
        "set_clips_state_bulk" => {
            let updates: Vec<BulkClipStatePatch> = serde_json::from_value(input["updates"].clone())
                .map_err(|error| format!("invalid bulk clip state: {error}"))?;
            for update in &updates {
                validate_local_patch(session, &update.clip_id, &update.patch)?;
            }
            edit_clips(
                session,
                HistoryOp::EditClip,
                input["checkpoint"].as_bool().unwrap_or(true),
                |timeline| {
                    for update in &updates {
                        timeline.patch_clip_state(&update.clip_id, update.patch.clone());
                    }
                    Ok(())
                },
            )
        }
        "split_clip" => {
            let clip_id = input["clipId"].as_str().ok_or("clipId missing")?.to_owned();
            let split_sec = input["splitSec"].as_f64().ok_or("splitSec missing")?;
            edit_clips(
                session,
                HistoryOp::SplitClip,
                input["checkpoint"].as_bool().unwrap_or(true),
                |timeline| {
                    split_local(session, timeline, &clip_id, split_sec)?;
                    Ok(())
                },
            )
        }
        "split_clips_at" => {
            let clip_ids: Vec<String> =
                serde_json::from_value(input["clipIds"].clone()).unwrap_or_default();
            let split_sec = input["splitSec"].as_f64().ok_or("splitSec missing")?;
            edit_clips(
                session,
                HistoryOp::SplitClip,
                input["checkpoint"].as_bool().unwrap_or(true),
                |timeline| {
                    for clip_id in &clip_ids {
                        if timeline.clips.iter().any(|clip| clip.id == *clip_id) {
                            split_local(session, timeline, clip_id, split_sec)?;
                        }
                    }
                    Ok(())
                },
            )
        }
        "remove_clip" => {
            let clip_id = input["clipId"].as_str().ok_or("clipId missing")?.to_owned();
            edit_clips(
                session,
                HistoryOp::RemoveClip,
                input["checkpoint"].as_bool().unwrap_or(true),
                |timeline| {
                    timeline.remove_clips(&[clip_id]);
                    Ok(())
                },
            )
        }
        "remove_clips" => {
            let clip_ids: Vec<String> =
                serde_json::from_value(input["clipIds"].clone()).unwrap_or_default();
            edit_clips(
                session,
                HistoryOp::RemoveClip,
                input["checkpoint"].as_bool().unwrap_or(true),
                |timeline| {
                    timeline.remove_clips(&clip_ids);
                    Ok(())
                },
            )
        }
        "duplicate_clips_bulk" => {
            let payload: DuplicateClipsBulkPayload =
                serde_json::from_value(input["payload"].clone())
                    .map_err(|error| format!("invalid duplicate payload: {error}"))?;
            edit_clips(
                session,
                HistoryOp::DuplicateClips,
                input["checkpoint"].as_bool().unwrap_or(true),
                |timeline| {
                    let created = timeline.duplicate_clips_bulk(&payload);
                    for id in created {
                        rename_local_id(session, timeline, &id);
                    }
                    Ok(())
                },
            )
        }
        "copy_timeline_clips" => {
            let ids: Vec<String> =
                serde_json::from_value(input["clipIds"].clone()).unwrap_or_default();
            let timeline = session
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let clips = ids
                .iter()
                .filter_map(|id| timeline.clips.iter().find(|clip| &clip.id == id).cloned())
                .collect::<Vec<_>>();
            if clips.is_empty() {
                return Err("no clips selected".into());
            }
            *session.local_clipboard.lock_or_recover() = Some(clips);
            Ok(Some(json!({"ok": true, "count": ids.len()})))
        }
        "has_timeline_clipboard" => {
            let available = session.local_clipboard.lock_or_recover().is_some();
            Ok(Some(json!({"ok": true, "available": available})))
        }
        "paste_timeline_clipboard" => {
            let Some(clips) = session.local_clipboard.lock_or_recover().clone() else {
                return Err("clipboard is empty".into());
            };
            edit_clips(session, HistoryOp::PasteObjects, true, |timeline| {
                let origin = clips
                    .iter()
                    .map(|clip| clip.start_sec)
                    .fold(f64::INFINITY, f64::min);
                let target_start = timeline.playhead_sec.max(0.0);
                let track_id = timeline.selected_track_id.clone();
                for source in &clips {
                    let mut clip = source.clone();
                    clip.id = format!(
                        "{}{}{}",
                        session.namespace,
                        if clip.midi_take.is_some() {
                            LOCAL_MIDI_CLIP_PREFIX
                        } else {
                            LOCAL_AUDIO_CLIP_PREFIX
                        },
                        hifishifter_kernel::state::new_id("c")
                    );
                    clip.start_sec = target_start + (source.start_sec - origin).max(0.0);
                    if let Some(track_id) = &track_id {
                        if timeline.tracks.iter().any(|track| &track.id == track_id) {
                            clip.track_id = track_id.clone();
                        }
                    }
                    timeline.clips.push(clip);
                }
                Ok(())
            })
        }
        _ => Ok(None),
    }
}

fn split_local(
    session: &EditorSession,
    timeline: &mut TimelineState,
    clip_id: &str,
    split_sec: f64,
) -> Result<(), String> {
    let Some(right) = timeline.split_clip(clip_id, split_sec) else {
        return Err("cannot split clip at this position".into());
    };
    rename_local_id(session, timeline, &right);
    Ok(())
}

/// 让新生成的片段带上本地身份前缀；Capture 编排/ARA 本地层都按前缀识别。
fn rename_local_id(session: &EditorSession, timeline: &mut TimelineState, clip_id: &str) {
    let Some(source) = timeline
        .clips
        .iter()
        .find(|clip| clip.id == clip_id)
        .cloned()
    else {
        return;
    };
    let prefix = if source.midi_take.is_some() {
        LOCAL_MIDI_CLIP_PREFIX
    } else {
        LOCAL_AUDIO_CLIP_PREFIX
    };
    let new_id = format!(
        "{}{}{}",
        session.namespace,
        prefix,
        hifishifter_kernel::state::new_id("c")
    );
    if let Some(clip) = timeline.clips.iter_mut().find(|clip| clip.id == clip_id) {
        clip.id = new_id.clone();
    }
    if timeline.selected_clip_id.as_deref() == Some(clip_id) {
        timeline.selected_clip_id = Some(new_id);
    }
}

fn validate_local_patch(
    session: &EditorSession,
    clip_id: &str,
    patch: &ClipStatePatch,
) -> Result<(), String> {
    let origin = session.clip_origin(clip_id);
    if origin.is_none() && !session.is_capture() {
        return Err("clip_not_found".into());
    }
    if origin == Some(ClipOrigin::LocalAudio)
        && (patch.reversed.is_some()
            || patch.loop_enabled.is_some()
            || patch.playback_rate.is_some()
            || patch.clip_playback_rate.is_some()
            || patch.channel_mode.is_some()
            || patch.host_group_id.is_some())
    {
        return Err("capture_audio_edit_unsupported".into());
    }
    Ok(())
}

fn edit_clips(
    session: &EditorSession,
    op: HistoryOp,
    checkpoint: bool,
    mutate: impl FnOnce(&mut TimelineState) -> Result<(), String>,
) -> Result<Option<Value>, String> {
    let mut timeline = session
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let before = timeline.clone();
    mutate(&mut timeline)?;
    if checkpoint {
        session.record_local_history_checkpoint(&before, op.key());
    }
    session.mark_dirty();
    if session.is_capture() {
        let mut arrangement = session.capture_arrangement.lock_or_recover();
        local_timeline::sync_capture_arrangement(
            &before,
            &timeline,
            &session.namespace,
            &mut arrangement,
        );
        let mut origins = session.origins.lock_or_recover();
        origins.seed(&timeline, ClipOrigin::LocalAudio, TrackOrigin::Local);
        for clip in &timeline.clips {
            if clip.midi_take.is_some() {
                origins.mark_clip(&clip.id, ClipOrigin::LocalMidi);
            }
        }
        origins.prune(&timeline);
        let snapshot = timeline.clone();
        drop(timeline);
        session.publish_timeline(snapshot);
    } else {
        {
            let mut origins = session.origins.lock_or_recover();
            for track in &timeline.tracks {
                if track.id.contains(LOCAL_TRACK_PREFIX) {
                    origins.mark_track(&track.id, TrackOrigin::Local);
                }
            }
            for clip in &timeline.clips {
                if clip.midi_take.is_some() {
                    origins.mark_clip(&clip.id, ClipOrigin::LocalMidi);
                }
            }
            origins.prune(&timeline);
        }
        let snapshot = timeline.clone();
        drop(timeline);
        session.persist_local_layer(&snapshot);
        session.publish_timeline_derived();
        session.request_render();
        session.notify_timeline();
    }
    Ok(Some(json!({"ok": true})))
}

/// 添加一条插件自有轨道。
pub(crate) fn add_local_track(
    session: &EditorSession,
    name: Option<String>,
    parent: Option<String>,
    index: Option<usize>,
    checkpoint: bool,
) -> Result<Value, String> {
    let mut timeline = session
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let before = timeline.clone();
    let id = format!(
        "{}{}{}",
        session.namespace,
        LOCAL_TRACK_PREFIX,
        hifishifter_kernel::state::new_id("t")
    );
    let order = index
        .unwrap_or(timeline.tracks.len())
        .min(timeline.tracks.len()) as i32;
    let mut track = serde_json::from_value::<hifishifter_kernel::state::Track>(json!({
        "id": id,
        "name": name.unwrap_or_else(|| "Local".into()),
        "order": order,
        "compose_enabled": true,
    }))
    .map_err(|error| error.to_string())?;
    if let Some(parent) = &parent {
        if !timeline.tracks.iter().any(|item| &item.id == parent) {
            return Err("parent track not found".into());
        }
        track.parent_id = Some(parent.clone());
    }
    timeline.tracks.push(track);
    timeline.tracks.sort_by_key(|item| item.order);
    for (position, item) in timeline.tracks.iter_mut().enumerate() {
        item.order = position as i32;
    }
    if checkpoint {
        session.record_local_history_checkpoint(&before, HistoryOp::AddTrack.key());
    }
    {
        let mut origins = session.origins.lock_or_recover();
        origins.mark_track(&id, TrackOrigin::Local);
    }
    let snapshot = timeline.clone();
    drop(timeline);
    session.mark_dirty();
    if session.is_capture() {
        session.publish_timeline(snapshot);
    } else {
        session.persist_local_layer(&snapshot);
        session.publish_timeline_derived();
        session.request_render();
        session.notify_timeline();
    }
    Ok(json!({"ok": true, "created_track_ids": [id]}))
}

/// 删除一条本地轨：子轨提升到父级，本地片段一并移除。
pub(crate) fn remove_local_track(session: &EditorSession, track_id: &str) -> Result<Value, String> {
    let mut timeline = session
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
    let Some(track) = timeline
        .tracks
        .iter()
        .find(|item| item.id == track_id)
        .cloned()
    else {
        return Err("track not found".into());
    };
    let origin = session.origins.lock_or_recover().track(track_id);
    if origin != Some(TrackOrigin::Local) && !session.is_capture() {
        return Err("host tracks cannot be removed from the plug-in".into());
    }
    let before = timeline.clone();
    let parent = track.parent_id.clone();
    for item in &mut timeline.tracks {
        if item.parent_id.as_deref() == Some(track_id) {
            item.parent_id = parent.clone();
        }
    }
    timeline.tracks.retain(|item| item.id != track_id);
    timeline.clips.retain(|clip| clip.track_id != track_id);
    session.record_local_history_checkpoint(&before, HistoryOp::RemoveTrack.key());
    {
        let mut origins = session.origins.lock_or_recover();
        if session.is_capture() {
            origins.seed(&timeline, ClipOrigin::LocalAudio, TrackOrigin::Local);
        } else {
            origins.prune(&timeline);
        }
    }
    let snapshot = timeline.clone();
    drop(timeline);
    session.mark_dirty();
    if session.is_capture() {
        session.publish_timeline(snapshot);
    } else {
        session.persist_local_layer(&snapshot);
        session.publish_timeline_derived();
        session.request_render();
        session.notify_timeline();
    }
    Ok(json!({"ok": true}))
}
