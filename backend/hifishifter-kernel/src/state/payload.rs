//! `TimelineState` 的 **序列化投表层**：`to_payload` / `to_payload_lite` 与
//! 派生字段的恢复。
//!
//! 【为什么单独一个文件】投表层是内核与前端/插件之间的契约边界（整图往返的
//! 瘦身就在这里）。方法从 `model.rs` 的巨型 `impl` 块机械搬家而来 —— 零行为
//! 变化；类型真值仍在 [`super::model`]。

use super::model::*;
use crate::models::{TimelineClip, TimelineStatePayload};

impl TimelineState {
    pub fn to_payload(&self) -> TimelineStatePayload {
        let tracks_payload = build_track_payload(&self.tracks);
        let clips_payload = self
            .clips
            .iter()
            .map(|c| TimelineClip {
                id: c.id.clone(),
                group_id: c.group_id.clone(),
                track_id: c.track_id.clone(),
                name: c.name.clone(),
                start_sec: c.start_sec,
                length_sec: c.length_sec,
                color: c.color.clone(),
                takes: c
                    .takes
                    .iter()
                    .map(crate::models::TimelineClipTake::from)
                    .collect(),
                active_take_id: c.active_take_id.clone(),
                source_path: c.source_path.clone(),
                source_path_relative: c.source_path_relative.clone(),
                duration_sec: c.duration_sec,
                duration_frames: c.duration_frames,
                source_sample_rate: c.source_sample_rate,
                waveform_preview: c.waveform_preview.clone(),
                pitch_range: c.pitch_range.clone(),
                gain: Some(c.gain),
                clip_gain: Some(c.clip_gain),
                muted: Some(c.muted),
                source_start_sec: Some(c.source_start_sec),
                source_end_sec: Some(c.source_end_sec),
                playback_rate: Some(c.playback_rate),
                clip_playback_rate: Some(c.clip_playback_rate),
                reversed: Some(c.reversed),
                channel_mode: Some(c.channel_mode),
                source_channels: c.source_channels,
                loop_enabled: c.loop_enabled,
                snap_offset_sec: Some(c.snap_offset_sec),
                fade_in_sec: Some(c.fade_in_sec),
                fade_out_sec: Some(c.fade_out_sec),
                fade_in_shape: Some(c.fade_in_shape),
                fade_out_shape: Some(c.fade_out_shape),
                fade_in_dir: Some(c.fade_in_dir),
                fade_out_dir: Some(c.fade_out_dir),
                auto_fade_in_sec: Some(c.auto_fade_in_sec),
                auto_fade_out_sec: Some(c.auto_fade_out_sec),
                formant_morph: c
                    .formant_morph
                    .as_ref()
                    .map(crate::models::ClipFormantMorphPayload::from),
                midi_note_count: c.midi_note_data.as_ref().map(|n| n.len()),
                midi_note_data: c.midi_note_data.clone(),
                midi_content_kind: c.midi_content_kind().map(|kind| match kind {
                    crate::state::MidiContentKind::MidiTake => "midi_take".to_string(),
                    crate::state::MidiContentKind::PitchReference => "pitch_reference".to_string(),
                }),
                midi_pitch_source: c.midi_take.as_ref().map(|data| data.has_pitch_source()),
                midi_take_note_count: c.midi_take.as_ref().map(|data| data.notes.len()),
                midi_take_length_sec: c.midi_take.as_ref().map(|data| data.effective_length_sec()),
                midi_take_note_data: c.midi_take.as_ref().map(|data| data.notes.clone()),
                midi_preview_enabled: c.midi_take.as_ref().map(|data| data.preview.enabled),
                midi_preview_gain_db: c.midi_take.as_ref().map(|data| data.preview.gain_db),
                // 【为什么还留着 `filter`】工程文件里没有这个哈希（它是运行时缓存键，不落盘），
                // 于是"刚打开工程、还没编辑过"这一态下 `content_hash` 是空串。空串在这里
                // 唯一正确的含义就是"**暂时没有**哈希"，映射成 `None` 让前端退回"音符数 + 角色"
                // 的兜底判据；写成 `Some("")` 只会让前端多打一条"哈希缺失"的告警。
                //
                // 缺陷不是它藏起来的：插件侧真正的病根是**清单轮次之后哈希仍是空的**
                // （`workspace` 的 take 投影过了一次 JSON 往返却没重算），那一处已经补上
                // `refresh_hash()`。此后凡是"宿主读回来的"与"写进去的"内容都带规范哈希。
                midi_take_content_hash: c
                    .midi_take
                    .as_ref()
                    .map(|data| data.content_hash.clone())
                    .filter(|hash| !hash.is_empty()),
                midi_source_path: c
                    .midi_take
                    .as_ref()
                    .map(|data| data.source_path.clone())
                    .filter(|path| !path.is_empty()),

                midi_fill_gaps: if c.midi_note_data.is_some() {
                    Some(c.midi_fill_gaps)
                } else {
                    None
                },
            })
            .collect::<Vec<_>>();

        TimelineStatePayload {
            ok: true,
            tracks: tracks_payload,
            clips: clips_payload,
            created_clip_ids: None,
            created_track_ids: None,
            selected_track_id: self.selected_track_id.clone(),
            selected_clip_id: self.selected_clip_id.clone(),
            bpm: self.bpm,
            playhead_sec: self.playhead_sec,
            project_sec: Some(self.project_sec),
            project: None,
            missing_files: None,
            tempo_map: self.tempo_map_payload(),
            disabled_group_ids: {
                let mut ids: Vec<String> = self.disabled_group_ids.iter().cloned().collect();
                ids.sort();
                ids
            },
            // 历史深度由命令层按需填充（见 AppState::history_depths）：
            // TimelineState 本身不持有历史，通用载荷保持 None。
            undo_depth: None,
            redo_depth: None,
            notes_markdown: None,
            param_selection_restore: None,
            // 版本号由命令层（`AppState::timeline_payload`）填：内核不认识
            // 「现在是第几版」，保持 None，由 serde 省略该字段。
            revision: None,
        }
    }

    /// Lightweight version of `to_payload()` for regular frontend polls.
    ///
    /// Skips expensive per-clip fields (waveform_preview, pitch_range, midi_note_data)
    /// that the frontend caches separately. Reduces clone+serialize cost for
    /// projects with many clips.
    pub fn to_payload_lite(&self) -> TimelineStatePayload {
        let tracks_payload = build_track_payload(&self.tracks);
        let clips_payload = self
            .clips
            .iter()
            .map(|c| TimelineClip {
                id: c.id.clone(),
                group_id: c.group_id.clone(),
                track_id: c.track_id.clone(),
                name: c.name.clone(),
                start_sec: c.start_sec,
                length_sec: c.length_sec,
                color: c.color.clone(),
                // lite 轮询同样剥离 take 级 midi_note_data（顶层已剥离，
                // 每个 take 再带一份完整音符数组会让轮询载荷随 take 数膨胀）。
                takes: c
                    .takes
                    .iter()
                    .map(|t| crate::models::TimelineClipTake::from_take(t, false))
                    .collect(),
                active_take_id: c.active_take_id.clone(),
                source_path: c.source_path.clone(),
                source_path_relative: c.source_path_relative.clone(),
                duration_sec: c.duration_sec,
                duration_frames: c.duration_frames,
                source_sample_rate: c.source_sample_rate,
                waveform_preview: None, // skip — frontend caches separately
                pitch_range: None,      // skip — frontend caches separately
                gain: Some(c.gain),
                clip_gain: Some(c.clip_gain),
                muted: Some(c.muted),
                source_start_sec: Some(c.source_start_sec),
                source_end_sec: Some(c.source_end_sec),
                playback_rate: Some(c.playback_rate),
                clip_playback_rate: Some(c.clip_playback_rate),
                reversed: Some(c.reversed),
                channel_mode: Some(c.channel_mode),
                source_channels: c.source_channels,
                loop_enabled: c.loop_enabled,
                snap_offset_sec: Some(c.snap_offset_sec),
                fade_in_sec: Some(c.fade_in_sec),
                fade_out_sec: Some(c.fade_out_sec),
                fade_in_shape: Some(c.fade_in_shape),
                fade_out_shape: Some(c.fade_out_shape),
                fade_in_dir: Some(c.fade_in_dir),
                fade_out_dir: Some(c.fade_out_dir),
                auto_fade_in_sec: Some(c.auto_fade_in_sec),
                auto_fade_out_sec: Some(c.auto_fade_out_sec),
                formant_morph: c
                    .formant_morph
                    .as_ref()
                    .map(crate::models::ClipFormantMorphPayload::from),
                midi_note_count: c.midi_note_data.as_ref().map(|n| n.len()),
                midi_note_data: None, // skip — frontend caches separately
                midi_content_kind: c.midi_content_kind().map(|kind| match kind {
                    crate::state::MidiContentKind::MidiTake => "midi_take".to_string(),
                    crate::state::MidiContentKind::PitchReference => "pitch_reference".to_string(),
                }),
                midi_pitch_source: c.midi_take.as_ref().map(|data| data.has_pitch_source()),
                midi_take_note_count: c.midi_take.as_ref().map(|data| data.notes.len()),
                midi_take_length_sec: c.midi_take.as_ref().map(|data| data.effective_length_sec()),
                midi_take_note_data: None, // skip — 由内容哈希按需加载,
                midi_preview_enabled: c.midi_take.as_ref().map(|data| data.preview.enabled),
                midi_preview_gain_db: c.midi_take.as_ref().map(|data| data.preview.gain_db),
                // 【为什么还留着 `filter`】工程文件里没有这个哈希（它是运行时缓存键，不落盘），
                // 于是"刚打开工程、还没编辑过"这一态下 `content_hash` 是空串。空串在这里
                // 唯一正确的含义就是"**暂时没有**哈希"，映射成 `None` 让前端退回"音符数 + 角色"
                // 的兜底判据；写成 `Some("")` 只会让前端多打一条"哈希缺失"的告警。
                //
                // 缺陷不是它藏起来的：插件侧真正的病根是**清单轮次之后哈希仍是空的**
                // （`workspace` 的 take 投影过了一次 JSON 往返却没重算），那一处已经补上
                // `refresh_hash()`。此后凡是"宿主读回来的"与"写进去的"内容都带规范哈希。
                midi_take_content_hash: c
                    .midi_take
                    .as_ref()
                    .map(|data| data.content_hash.clone())
                    .filter(|hash| !hash.is_empty()),
                midi_source_path: c
                    .midi_take
                    .as_ref()
                    .map(|data| data.source_path.clone())
                    .filter(|path| !path.is_empty()),

                midi_fill_gaps: if c.midi_note_data.is_some() {
                    Some(c.midi_fill_gaps)
                } else {
                    None
                },
            })
            .collect::<Vec<_>>();

        TimelineStatePayload {
            ok: true,
            tracks: tracks_payload,
            clips: clips_payload,
            created_clip_ids: None,
            created_track_ids: None,
            selected_track_id: self.selected_track_id.clone(),
            selected_clip_id: self.selected_clip_id.clone(),
            bpm: self.bpm,
            playhead_sec: self.playhead_sec,
            project_sec: Some(self.project_sec),
            project: None,
            missing_files: None,
            tempo_map: self.tempo_map_payload(),
            disabled_group_ids: {
                let mut ids: Vec<String> = self.disabled_group_ids.iter().cloned().collect();
                ids.sort();
                ids
            },
            // 历史深度由命令层按需填充（见 AppState::history_depths）：
            // TimelineState 本身不持有历史，通用载荷保持 None。
            undo_depth: None,
            redo_depth: None,
            notes_markdown: None,
            param_selection_restore: None,
            // 版本号由命令层（`AppState::timeline_payload`）填：内核不认识
            // 「现在是第几版」，保持 None，由 serde 省略该字段。
            revision: None,
        }
    }

    /// 从 `duration_frames` / `source_sample_rate` 重建被省略的 `duration_sec`。
    ///
    /// 工程文件保存时会省略可精确推导的 `duration_sec`，这里在加载/导入时
    /// 恢复它，保证所有读取路径看到的仍是完整 Clip。
    pub fn restore_derived_clip_fields(&mut self) {
        for clip in &mut self.clips {
            if clip.duration_sec.is_some() {
                continue;
            }
            if let (Some(frames), Some(sample_rate)) =
                (clip.duration_frames, clip.source_sample_rate)
            {
                if sample_rate > 0 {
                    clip.duration_sec = Some(frames as f64 / sample_rate as f64);
                }
            }
        }
    }

    /// 根据 clip 的 source_path 从磁盘读取文件元数据 + 内容指纹，
    /// 填充 `source_file_size`、`source_file_mtime`、`source_file_fingerprint`。
    ///
    /// 内容指纹优先保留工程文件中已持久化的值：它代表“用于匹配的原始文件
    /// 哈希”。仅当工程中没有保存指纹时，才用当前磁盘文件计算一次。
    pub fn populate_clip_file_metadata(clip: &mut Clip) {
        for take in &mut clip.takes {
            let Some(ref source_path) = take.source_path else {
                continue;
            };
            let p = std::path::Path::new(source_path);
            if !p.exists() {
                continue;
            }
            if let Ok(meta) = std::fs::metadata(p) {
                take.source_file_size = Some(meta.len());
                take.source_file_mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs());
            }
            if take.source_file_fingerprint.is_none() {
                if let Some(fp) = crate::audio_utils::compute_file_fingerprint(p) {
                    take.source_file_fingerprint = Some(fp);
                }
            }
            // 源声道数回填：v5 之前的工程 take 未记录该值；header 探测
            // O(1)（WAV 走 hound 头，其余走容器探测），仅在缺失时执行。
            if take.source_channels.is_none() {
                if let Some(info) = crate::audio_utils::try_read_audio_header_only(p) {
                    if info.channels > 0 {
                        take.source_channels = Some(info.channels);
                    }
                }
            }
        }
        let take: ClipTake = clip.active_take().clone();
        take.apply_to_clip(clip);
    }
}
