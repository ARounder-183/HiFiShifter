//! `TimelineState` 的 **序列化投表层**：`to_payload` / `to_payload_lite` 与
//! 派生字段的恢复。
//!
//! 【为什么单独一个文件】投表层是内核与前端/插件之间的契约边界（整图往返的
//! 瘦身就在这里）。方法从 `model.rs` 的巨型 `impl` 块机械搬家而来 —— 零行为
//! 变化；类型真值仍在 [`super::model`]。

use super::model::*;
use crate::models::{TimelineClip, TimelineStatePayload};

impl TimelineState {
    /// 一条 clip 的**完整**载荷投影（全量与作用域载荷共用）。
    ///
    /// 【为什么抽出来】作用域载荷必须是「同一份 clip 描述，只是范围更小」。
    /// 两处各写一遍映射，迟早会有一边漏掉新字段 —— 而漏掉的那一边恰好是
    /// 高频路径（每次编辑都走作用域载荷），症状是「编辑之后某个字段不动了」。
    pub(crate) fn clip_payload(&self, c: &Clip) -> TimelineClip {
        TimelineClip {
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
            midi_pitch_source: c.midi_take.as_ref().map(|data| data.pitch_source),
            // 出处带源片段名：横幅要写「取自「Bass」」，前端不该为此翻片段数组。
            midi_pitch_reference: c
                .midi_take
                .as_ref()
                .and_then(|data| data.pitch_reference())
                .and_then(|target| {
                    let name = target
                        .clip_id()
                        .and_then(|id| self.clips.iter().find(|clip| clip.id == id))
                        .map(|clip| clip.name.clone());
                    crate::models::MidiPitchReferencePayload::from_target(target, name)
                }),
            midi_take_note_count: c.midi_take.as_ref().map(|data| data.notes.len()),
            midi_take_length_sec: c.midi_take.as_ref().map(|data| data.effective_length_sec()),
            midi_take_note_data: c.midi_take.as_ref().map(|data| data.notes.clone()),
            midi_preview_enabled: c.midi_take.as_ref().map(|data| data.preview.enabled),
            midi_preview_gain_db: c.midi_take.as_ref().map(|data| data.preview.gain_db),
            // 【为什么还留着 `filter`】工程文件里没有这个哈希（它是运行时缓存键，不落盘），
            // 于是"刚打开工程、还没编辑过"这一态下 `content_hash` 是空串。空串在这里
            // 唯一正确的含义就是"**暂时没有**哈希"，映射成 `None` 让前端退回"音符数 + 角色"
            // 的兜底判据；写成 `Some("")` 只会让前端多打一条"哈希缺失"的告警。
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
        }
    }
    pub fn to_payload(&self) -> TimelineStatePayload {
        let tracks_payload = build_track_payload(&self.tracks);
        let clips_payload = self
            .clips
            .iter()
            .map(|c| self.clip_payload(c))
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
            params_revision: None,
            scope_clip_ids: None,
        }
    }

    /// **作用域载荷**：`clips` 只描述 `clip_ids` 里那些片段，其余条目保持原值。
    ///
    /// 【为什么不是「全量 + 前端过滤」】载荷是在 WebView 主线程上反序列化的：
    /// 一条 5 万音符的 take 序列化出来是 4–6 MB。工程里有几条这样的 take，
    /// 每一次「改两条片段」都要搬几十 MB —— 而用户只是拖了一下。
    ///
    /// 【为什么 `tracks` 仍然是全量】轨道数组只有几十条、每条几十字节，
    /// 省略它反而需要一个新的「缺省 = 不变」契约；范围更小、回归面更小。
    pub fn to_payload_scoped(&self, clip_ids: &[String]) -> TimelineStatePayload {
        let mut payload = self.to_payload();
        let wanted: std::collections::HashSet<&str> =
            clip_ids.iter().map(|id| id.as_str()).collect();
        payload.clips = self
            .clips
            .iter()
            .filter(|c| wanted.contains(c.id.as_str()))
            .map(|c| self.clip_payload(c))
            .collect();
        payload.scope_clip_ids = Some(clip_ids.to_vec());
        payload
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
                midi_pitch_source: c.midi_take.as_ref().map(|data| data.pitch_source),
                // 出处带源片段名：横幅要写「取自「Bass」」，前端不该为此翻片段数组。
                midi_pitch_reference: c
                    .midi_take
                    .as_ref()
                    .and_then(|data| data.pitch_reference())
                    .and_then(|target| {
                        let name = target
                            .clip_id()
                            .and_then(|id| self.clips.iter().find(|clip| clip.id == id))
                            .map(|clip| clip.name.clone());
                        crate::models::MidiPitchReferencePayload::from_target(target, name)
                    }),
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
            params_revision: None,
            scope_clip_ids: None,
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

#[cfg(test)]
mod scoped_payload_tests {
    use super::*;

    fn timeline_with_three_clips() -> (TimelineState, Vec<String>) {
        let mut state = TimelineState::default();
        let track = state.tracks[0].id.clone();
        let mut ids = Vec::new();
        for index in 0..3 {
            let id = state
                .create_midi_clip(
                    Some(track.clone()),
                    index as f64 * 8.0,
                    4.0,
                    format!("clip-{index}"),
                    None,
                    None,
                )
                .unwrap();
            ids.push(id);
        }
        (state, ids)
    }

    /// **作用域载荷只缩范围，不缩字段**。
    ///
    /// 【为什么这条测试值得存在】作用域载荷的全部价值在于「同一条 clip 的同一份
    /// 描述，只是条数更少」。一旦它漏掉某个字段，症状是「编辑之后那个字段停在
    /// 旧值」——而它恰好是最常走的那条路径（每次批量编辑都走作用域载荷），
    /// 所以漏一个字段就等于那个字段永远不更新。判据因此是**逐字段相等**：把同一
    /// 条 clip 在两种载荷里的 JSON 直接比对。
    #[test]
    fn scoped_payload_carries_the_same_clip_as_the_full_one() {
        let (state, ids) = timeline_with_three_clips();
        let full = state.to_payload();
        assert_eq!(full.clips.len(), 3);
        assert!(full.scope_clip_ids.is_none(), "全量载荷不得声明作用域");

        let scoped = state.to_payload_scoped(&[ids[1].clone()]);
        assert_eq!(scoped.clips.len(), 1, "只回被点名的片段");
        assert_eq!(scoped.clips[0].id, ids[1]);
        assert_eq!(scoped.scope_clip_ids, Some(vec![ids[1].clone()]));

        let full_entry = full.clips.iter().find(|c| c.id == ids[1]).unwrap();
        let full_json = serde_json::to_value(full_entry).unwrap();
        let scoped_json = serde_json::to_value(&scoped.clips[0]).unwrap();
        assert_eq!(scoped_json, full_json, "作用域条目必须与全量条目逐字段相同");
    }

    /// 未知 id 不 panic、也不凭空造条目：`clips` 为空，作用域照常声明。
    #[test]
    fn scoped_payload_ignores_unknown_ids() {
        let (state, _) = timeline_with_three_clips();
        let scoped = state.to_payload_scoped(&["does-not-exist".to_string()]);
        assert!(scoped.clips.is_empty());
        assert_eq!(
            scoped.scope_clip_ids,
            Some(vec!["does-not-exist".to_string()])
        );
        // 轨道仍是全量：省略它需要一个新的「缺省 = 不变」契约，收益不值得。
        assert_eq!(scoped.tracks.len(), state.tracks.len());
    }

    /// 序列化之后 `scope_clip_ids` 用 snake_case 出现在 JSON 里（前端按这个键读）。
    #[test]
    fn scope_is_serialised_as_snake_case() {
        let (state, ids) = timeline_with_three_clips();
        let scoped = state.to_payload_scoped(&ids);
        let json = serde_json::to_value(&scoped).unwrap();
        assert!(json.get("scope_clip_ids").is_some());
        let full = serde_json::to_value(state.to_payload()).unwrap();
        assert!(full.get("scope_clip_ids").is_none(), "全量载荷不得带该键");
    }
}
