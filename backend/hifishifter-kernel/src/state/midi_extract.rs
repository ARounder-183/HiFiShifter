//! 从一条 MIDI Take 的**一部分**提取音高参考片段（F-11 / M-01 / M-02）。
//!
//! # 为什么"提取"不是"转换"
//!
//! 角色（[`MidiTakeRole`]）是 **take 级**属性：把整条 take 改成音高参考，会把用户
//! 没选中的音符也一起变成参考线。用户的诉求是"把这段贝斯变成参考"，而不是"把整条
//! 16 通道的曲子压成一条折线"。因此提取**创建新片段**，源内容默认不动。
//!
//! # 为什么时间基必须原样复制
//!
//! 新片段复制源的 `start_sec / length_sec / source_start_sec / source_end_sec /
//! playback_rate / clip_playback_rate / reversed / loop_*`。这样参考曲线与源音符在
//! **工程时间**上逐帧对齐；任何"重新按工程域铺一遍音符"的换算都会在 rate ≠ 1 或
//! 倒放的片段上错位。
//!
//! # 为什么移动模式仍然是一个撤销步
//!
//! 创建 N 条片段 + 从源删除音符发生在同一次命令里，命令层只落一个 checkpoint。
//! 用户按一次撤销就能完整回到提取之前。

use super::model::*;
use crate::midi_import::MidiNoteEvent;
use crate::midi_take::{
    MidiExpressionKind, MidiFlattenMode, MidiTakeData, MidiTakeRole, PitchReferenceOptions,
};
use serde::{Deserialize, Serialize};

/// 提取哪些音符。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", tag = "kind")]
pub enum MidiExtractScope {
    /// 按**下标**（编辑器里的选区）。
    Selection { indices: Vec<usize> },
    /// 按**通道**（0..15）。
    Channels { channels: Vec<u8> },
}

/// 新片段放在哪里。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MidiExtractTarget {
    SameTrack,
    NewTrackAbove,
    NewTrackBelow,
}

/// 一次提取请求。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MidiPitchReferenceExtractRequest {
    pub source_clip_id: String,
    #[serde(default)]
    pub take_id: Option<String>,
    pub scope: MidiExtractScope,
    /// 按通道提取时，是否每个通道各建一条（`true`）还是合并成一条（`false`）。
    #[serde(default)]
    pub per_channel: bool,
    pub target: MidiExtractTarget,
    /// 压平 / 填隙选项；`flatten` 在按通道模式里被逐组覆盖为 `Channel(n)`。
    #[serde(default)]
    pub options: PitchReferenceOptions,
    /// 用户给定的名字（只在"只有一组"时生效）。
    #[serde(default)]
    pub name: Option<String>,
    /// 移动模式：从源 take 删除被提取的音符。
    #[serde(default)]
    pub remove_from_source: bool,
    /// 内容哈希 CAS：源 take 在对话框打开后被编辑过则拒绝。
    #[serde(default)]
    pub expected_content_hash: String,
}

/// 提取结果。
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MidiExtractOutcome {
    pub created_clip_ids: Vec<String>,
    pub created_track_ids: Vec<String>,
    pub removed_note_count: usize,
}

/// 一个输出组：一条新片段的内容来源。
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractGroup {
    /// 这个组覆盖的通道（用于过滤控制器事件）。
    pub channels: Vec<u8>,
    /// 源 take 里的音符下标（升序）。
    pub note_indices: Vec<usize>,
    pub name: String,
    pub flatten: MidiFlattenMode,
}

fn channel_set(channels: impl Iterator<Item = u8>) -> Vec<u8> {
    let mut out: Vec<u8> = channels.map(|channel| channel.min(15)).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// 名字：单组用请求名，多组用模板（`<base> · CH <n>`）。
fn group_name(requested: Option<&str>, fallback: &str, channel: Option<u8>) -> String {
    let base = requested.map(str::trim).filter(|name| !name.is_empty()).unwrap_or(fallback);
    match channel {
        Some(channel) => format!("{base} · CH {}", channel + 1),
        None => base.to_string(),
    }
}

/// 校验压平方式与组内通道是否自洽。
fn resolve_flatten(flatten: MidiFlattenMode, channels: &[u8]) -> Result<MidiFlattenMode, String> {
    if let MidiFlattenMode::Channel(want) = flatten {
        let want = want.min(15);
        if !channels.contains(&want) {
            return Err("midi_extract_channel_empty".into());
        }
        return Ok(MidiFlattenMode::Channel(want));
    }
    Ok(flatten)
}

///
/// 把一次请求折成"要建哪几条片段、每条包含哪些音符"。
///
/// 纯函数：不读时间线、不建轨道、不写文件。所有"用户到底要什么"的判定都在这里，
/// 因此可以在不构造 `TimelineState` 的情况下逐条单测。
pub fn plan_extract_groups(
    data: &MidiTakeData,
    scope: &MidiExtractScope,
    per_channel: bool,
    flatten: MidiFlattenMode,
    name: Option<&str>,
    fallback_name: &str,
) -> Result<Vec<ExtractGroup>, String> {
    let notes = &data.notes;
    match scope {
        MidiExtractScope::Selection { indices } => {
            if indices.iter().any(|index| *index >= notes.len()) {
                return Err("midi_extract_invalid_index".into());
            }
            let mut picked: Vec<usize> = indices.clone();
            picked.sort_unstable();
            picked.dedup();
            if picked.is_empty() {
                return Err("midi_extract_empty".into());
            }
            let channels = channel_set(picked.iter().map(|index| notes[*index].channel));
            let flatten = resolve_flatten(flatten, &channels)?;
            Ok(vec![ExtractGroup {
                channels,
                note_indices: picked,
                name: group_name(name, fallback_name, None),
                flatten,
            }])
        }
        MidiExtractScope::Channels { channels } => {
            let wanted = channel_set(channels.iter().copied());
            if wanted.is_empty() {
                return Err("midi_extract_empty".into());
            }
            if per_channel {
                let mut groups = Vec::new();
                for channel in &wanted {
                    let picked: Vec<usize> = notes
                        .iter()
                        .enumerate()
                        .filter(|(_, note)| note.channel.min(15) == *channel)
                        .map(|(index, _)| index)
                        .collect();
                    if picked.is_empty() {
                        // 空通道不建片段：一条没有音符的参考线没有任何意义。
                        continue;
                    }
                    groups.push(ExtractGroup {
                        channels: vec![*channel],
                        note_indices: picked,
                        name: group_name(name, fallback_name, Some(*channel)),
                        flatten: MidiFlattenMode::Channel(*channel),
                    });
                }
                if groups.is_empty() {
                    return Err("midi_extract_empty".into());
                }
                Ok(groups)
            } else {
                let picked: Vec<usize> = notes
                    .iter()
                    .enumerate()
                    .filter(|(_, note)| wanted.contains(&note.channel.min(15)))
                    .map(|(index, _)| index)
                    .collect();
                if picked.is_empty() {
                    return Err("midi_extract_empty".into());
                }
                let flatten = resolve_flatten(flatten, &wanted)?;
                Ok(vec![ExtractGroup {
                    channels: wanted,
                    note_indices: picked,
                    name: group_name(name, fallback_name, None),
                    flatten,
                }])
            }
        }
    }
}

/// 事件属于哪个通道（`sys_ex` / `meta` 没有通道）。
fn expression_channel(kind: &MidiExpressionKind) -> Option<u8> {
    match kind {
        MidiExpressionKind::ControlChange { channel, .. }
        | MidiExpressionKind::PitchBend { channel, .. }
        | MidiExpressionKind::ProgramChange { channel, .. }
        | MidiExpressionKind::ChannelAftertouch { channel, .. }
        | MidiExpressionKind::PolyAftertouch { channel, .. } => Some((*channel).min(15)),
        MidiExpressionKind::SysEx { .. } | MidiExpressionKind::Meta { .. } => None,
    }
}

///
/// 保留"属于这个组"的控制器事件。
///
/// 【为什么保留而不是清空】音高参考不消费 expression，但用户随时可能把角色切回
/// MIDI Take；那时原来的 CC / 弯音还在，才谈得上"内容完整"。只按通道与时间范围
/// 裁剪，不做任何语义改写。
fn filter_expression(
    source: &[crate::midi_take::MidiExpressionEvent],
    channels: &[u8],
    start_sec: f64,
    end_sec: f64,
) -> Vec<crate::midi_take::MidiExpressionEvent> {
    source
        .iter()
        .filter(|event| {
            if event.time_sec < start_sec - 1e-6 || event.time_sec > end_sec + 1e-6 {
                return false;
            }
            match expression_channel(&event.kind) {
                Some(channel) => channels.contains(&channel),
                // 系统消息不属于任何通道：整组保留（它们不参与 flatten）。
                None => true,
            }
        })
        .cloned()
        .collect()
}

impl TimelineState {
    /// 某个轨道在**同级**中的位置（`add_track` 的 `index` 语义）。
    fn sibling_index_of(&self, track_id: &str) -> Option<(usize, Option<String>)> {
        let track = self.tracks.iter().find(|track| track.id == track_id)?;
        let mut siblings: Vec<&Track> = self
            .tracks
            .iter()
            .filter(|other| other.parent_id == track.parent_id)
            .collect();
        siblings.sort_by_key(|other| other.order);
        let position = siblings
            .iter()
            .position(|other| other.id == track_id)?;
        Some((position, track.parent_id.clone()))
    }

    ///
    /// 提取音高参考片段。
    ///
    /// 返回新建的 clip / track id；调用方负责 checkpoint、`sync_clip_takes_from_flat`
    /// 与载荷刷新（见命令层）。
    pub fn extract_midi_pitch_reference(
        &mut self,
        request: &MidiPitchReferenceExtractRequest,
        fallback_name: &str,
    ) -> Result<MidiExtractOutcome, String> {
        // ① 源 clip / take
        let source_index = self
            .clips
            .iter()
            .position(|clip| clip.id == request.source_clip_id)
            .ok_or_else(|| format!("clip_not_found: {}", request.source_clip_id))?;
        let source = self.clips[source_index].clone();
        let take_index = match request.take_id.as_deref().filter(|id| !id.is_empty()) {
            Some(id) => source
                .takes
                .iter()
                .position(|take| take.id == id)
                .ok_or_else(|| format!("take_not_found: {id}"))?,
            None => source.active_take_index(),
        };
        let source_take = source
            .takes
            .get(take_index)
            .ok_or_else(|| "take_not_found".to_string())?;
        let data = source_take
            .midi_take
            .as_ref()
            .ok_or_else(|| "not_a_midi_take".to_string())?
            .clone();

        // ② 内容哈希 CAS：对话框打开之后源被编辑过就拒绝，绝不按旧下标删错音符。
        if !request.expected_content_hash.is_empty()
            && data.content_hash != request.expected_content_hash
        {
            return Err("midi_extract_stale".into());
        }

        // ③ 输出组
        let groups = plan_extract_groups(
            &data,
            &request.scope,
            request.per_channel,
            request.options.flatten,
            request.name.as_deref(),
            fallback_name,
        )?;

        // ④ 目标轨道
        let mut created_track_ids: Vec<String> = Vec::new();
        let mut created_clip_ids: Vec<String> = Vec::new();
        let mut removed: Vec<usize> = Vec::new();

        for group in &groups {
            let track_id = match request.target {
                MidiExtractTarget::SameTrack => source.track_id.clone(),
                MidiExtractTarget::NewTrackAbove | MidiExtractTarget::NewTrackBelow => {
                    let above = matches!(request.target, MidiExtractTarget::NewTrackAbove);
                    let (position, parent) = self
                        .sibling_index_of(&source.track_id)
                        .unwrap_or((0, None));
                    let index = if above { position } else { position + 1 };
                    let id = self.add_track(Some(group.name.clone()), parent, Some(index));
                    created_track_ids.push(id.clone());
                    id
                }
            };

            // ⑤ 克隆片段外壳（时间基原样复制）+ 只装这一组的音符
            let clip_id = self.add_clip(
                Some(track_id),
                Some(group.name.clone()),
                Some(source.start_sec),
                Some(source.length_sec),
                None,
            );
            let mut notes: Vec<MidiNoteEvent> = group
                .note_indices
                .iter()
                .filter_map(|index| data.notes.get(*index).cloned())
                .collect();
            notes.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
            let start_sec = notes
                .iter()
                .map(|note| note.start_sec)
                .fold(f64::INFINITY, f64::min);
            let end_sec = notes
                .iter()
                .map(|note| note.end_sec)
                .fold(f64::NEG_INFINITY, f64::max);

            let mut next = data.clone();
            next.role = MidiTakeRole::PitchReference;
            next.notes = notes;
            next.expression = if start_sec.is_finite() && end_sec.is_finite() {
                filter_expression(&data.expression, &group.channels, start_sec, end_sec)
            } else {
                Vec::new()
            };
            next.pitch_reference = PitchReferenceOptions {
                fill_gaps: request.options.fill_gaps,
                flatten: group.flatten,
            };
            // 参考不发声：试听与角色是两根正交的轴，新建的参考默认静音。
            next.preview.enabled = false;
            next.name = group.name.clone();
            next.refresh_hash();

            if let Some(clip) = self.clips.iter_mut().find(|clip| clip.id == clip_id) {
                clip.color = "cyan".to_string();
                clip.pitch_range = None;
                /*
                 * 【顺序是承重的】`set_midi_take` 会走 `take.apply_to_clip`，把 take 自己
                 * 的窗口字段写回 clip —— 先写窗口再 `set_midi_take` 会被它覆盖成 0。
                 * 因此先装内容，再把窗口逐项盖上去。
                 */
                clip.set_midi_take(next);
                clip.source_start_sec = source.source_start_sec;
                clip.source_end_sec = source.source_end_sec;
                clip.playback_rate = source.playback_rate;
                clip.clip_playback_rate = source.clip_playback_rate;
                clip.reversed = source.reversed;
                clip.loop_enabled = source.loop_enabled;
                clip.loop_period_sec = source.loop_period_sec;
                clip.snap_offset_sec = source.snap_offset_sec;
            }
            created_clip_ids.push(clip_id);
            removed.extend(group.note_indices.iter().copied());
        }

        // ⑥ 移动模式：从源 take 删除被提取的音符（同一个 checkpoint）。
        let mut removed_note_count = 0usize;
        if request.remove_from_source {
            removed.sort_unstable();
            removed.dedup();
            removed_note_count = removed.len();
            let mut remaining = data.clone();
            let keep: Vec<MidiNoteEvent> = remaining
                .notes
                .iter()
                .enumerate()
                .filter(|(index, _)| removed.binary_search(index).is_err())
                .map(|(_, note)| note.clone())
                .collect();
            remaining.notes = keep;
            // 空内容也保留 take：提取之后片段凭空消失比留下一条空 take 更吓人。
            remaining.refresh_hash();
            if let Some(clip) = self.clips.get_mut(source_index) {
                if let Some(take) = clip.takes.get_mut(take_index) {
                    take.set_midi_take(remaining);
                    let take = take.clone();
                    take.apply_to_clip(clip);
                }
            }
        }

        if let Some(first) = created_clip_ids.first() {
            self.selected_clip_id = Some(first.clone());
        }
        Ok(MidiExtractOutcome {
            created_clip_ids,
            created_track_ids,
            removed_note_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(start: f64, end: f64, pitch: f32, channel: u8) -> MidiNoteEvent {
        MidiNoteEvent {
            start_sec: start,
            end_sec: end,
            note: pitch,
            velocity: 100,
            channel,
            muted: false,
            release_velocity: 0,
        }
    }

    /// 一条 4 音符的源片段（通道 0 / 0 / 2 / 2）。
    fn state_with_source() -> (TimelineState, String) {
        let mut state = TimelineState::default();
        let track = state.tracks[0].id.clone();
        let clip = state
            .create_midi_clip(Some(track), 0.0, 4.0, "Bass".into(), MidiTakeRole::MidiTake)
            .unwrap();
        let data = MidiTakeData::new_midi_take(
            vec![
                note(0.0, 0.5, 40.0, 0),
                note(0.5, 1.0, 43.0, 0),
                note(1.0, 1.5, 45.0, 2),
                note(1.5, 2.0, 48.0, 2),
            ],
            4.0,
            "Bass".into(),
        );
        state
            .clips
            .iter_mut()
            .find(|entry| entry.id == clip)
            .unwrap()
            .set_midi_take(data);
        (state, clip)
    }

    fn request(
        clip: &str,
        hash: &str,
        scope: MidiExtractScope,
        per_channel: bool,
    ) -> MidiPitchReferenceExtractRequest {
        MidiPitchReferenceExtractRequest {
            source_clip_id: clip.to_string(),
            take_id: None,
            scope,
            per_channel,
            target: MidiExtractTarget::NewTrackBelow,
            options: PitchReferenceOptions::default(),
            name: None,
            remove_from_source: false,
            expected_content_hash: hash.to_string(),
        }
    }

    fn hash_of(state: &TimelineState, clip: &str) -> String {
        state.midi_take_snapshot(clip, None).unwrap().content_hash
    }

    #[test]
    fn extract_selection_creates_one_pitch_reference_clip() {
        let (mut state, clip) = state_with_source();
        let hash = hash_of(&state, &clip);
        let outcome = state
            .extract_midi_pitch_reference(
                &request(&clip, &hash, MidiExtractScope::Selection { indices: vec![0, 1] }, false),
                "Pitch Reference",
            )
            .unwrap();
        assert_eq!(outcome.created_clip_ids.len(), 1);
        assert_eq!(outcome.created_track_ids.len(), 1);

        let created = &outcome.created_clip_ids[0];
        let snapshot = state.midi_take_snapshot(created, None).unwrap();
        assert_eq!(snapshot.role, MidiTakeRole::PitchReference);
        assert_eq!(snapshot.data.notes.len(), 2);
        assert!(!snapshot.data.preview.enabled, "参考不发声");
        // 源不变。
        let source = state.midi_take_snapshot(&clip, None).unwrap();
        assert_eq!(source.data.notes.len(), 4);
        assert_eq!(source.role, MidiTakeRole::MidiTake);
    }

    #[test]
    fn extract_channels_creates_one_clip_per_channel() {
        let (mut state, clip) = state_with_source();
        let hash = hash_of(&state, &clip);
        let outcome = state
            .extract_midi_pitch_reference(
                &request(
                    &clip,
                    &hash,
                    MidiExtractScope::Channels {
                        channels: vec![0, 2],
                    },
                    true,
                ),
                "Pitch Reference",
            )
            .unwrap();
        assert_eq!(outcome.created_clip_ids.len(), 2);
        assert_eq!(outcome.created_track_ids.len(), 2);
        for (index, id) in outcome.created_clip_ids.iter().enumerate() {
            let snapshot = state.midi_take_snapshot(id, None).unwrap();
            assert_eq!(snapshot.data.notes.len(), 2);
            assert_eq!(
                snapshot.data.pitch_reference.flatten,
                MidiFlattenMode::Channel(if index == 0 { 0 } else { 2 })
            );
            assert!(snapshot.data.notes.iter().all(|entry| entry.channel == if index == 0 { 0 } else { 2 }));
        }
    }

    #[test]
    fn extract_move_removes_notes_from_source() {
        let (mut state, clip) = state_with_source();
        let hash = hash_of(&state, &clip);
        let mut req = request(
            &clip,
            &hash,
            MidiExtractScope::Selection { indices: vec![0, 1] },
            false,
        );
        req.remove_from_source = true;
        let outcome = state
            .extract_midi_pitch_reference(&req, "Pitch Reference")
            .unwrap();
        assert_eq!(outcome.removed_note_count, 2);
        let source = state.midi_take_snapshot(&clip, None).unwrap();
        assert_eq!(source.data.notes.len(), 2, "源只剩未提取的两枚");
        assert_eq!(source.data.notes[0].note, 45.0);
        let created = state
            .midi_take_snapshot(&outcome.created_clip_ids[0], None)
            .unwrap();
        assert_eq!(created.data.notes.len(), 2);
    }

    #[test]
    fn extract_rejects_a_stale_hash() {
        let (mut state, clip) = state_with_source();
        let error = state
            .extract_midi_pitch_reference(
                &request(
                    &clip,
                    "not-the-hash",
                    MidiExtractScope::Selection { indices: vec![0] },
                    false,
                ),
                "Pitch Reference",
            )
            .unwrap_err();
        assert_eq!(error, "midi_extract_stale");
        assert_eq!(state.clips.len(), 1, "失败不建任何片段");
    }

    #[test]
    fn extract_clones_the_clip_window() {
        let (mut state, clip) = state_with_source();
        {
            let source = state
                .clips
                .iter_mut()
                .find(|entry| entry.id == clip)
                .unwrap();
            source.source_start_sec = 2.0;
            source.playback_rate = 2.0;
            source.reversed = true;
            source.loop_enabled = true;
            source.loop_period_sec = Some(1.5);
            source.snap_offset_sec = 0.25;
        }
        let hash = hash_of(&state, &clip);
        let outcome = state
            .extract_midi_pitch_reference(
                &request(&clip, &hash, MidiExtractScope::Selection { indices: vec![0] }, false),
                "Pitch Reference",
            )
            .unwrap();
        let source = state.clips.iter().find(|entry| entry.id == clip).unwrap();
        let created = state
            .clips
            .iter()
            .find(|entry| entry.id == outcome.created_clip_ids[0])
            .unwrap();
        assert_eq!(created.start_sec, source.start_sec);
        assert_eq!(created.length_sec, source.length_sec);
        assert_eq!(created.source_start_sec, source.source_start_sec);
        assert_eq!(created.source_end_sec, source.source_end_sec);
        assert_eq!(created.playback_rate, source.playback_rate);
        assert_eq!(created.clip_playback_rate, source.clip_playback_rate);
        assert_eq!(created.reversed, source.reversed);
        assert_eq!(created.loop_enabled, source.loop_enabled);
        assert_eq!(created.loop_period_sec, source.loop_period_sec);
        assert_eq!(created.snap_offset_sec, source.snap_offset_sec);
    }

    #[test]
    fn plan_rejects_an_empty_selection() {
        let (state, clip) = state_with_source();
        let data = state
            .midi_take_snapshot(&clip, None)
            .unwrap()
            .data;
        assert_eq!(
            plan_extract_groups(
                &data,
                &MidiExtractScope::Selection { indices: vec![] },
                false,
                MidiFlattenMode::Highest,
                None,
                "Pitch Reference"
            )
            .unwrap_err(),
            "midi_extract_empty"
        );
    }

    #[test]
    fn plan_rejects_a_channel_that_is_not_in_the_group() {
        let (state, clip) = state_with_source();
        let data = state
            .midi_take_snapshot(&clip, None)
            .unwrap()
            .data;
        assert_eq!(
            plan_extract_groups(
                &data,
                &MidiExtractScope::Selection { indices: vec![0, 1] },
                false,
                MidiFlattenMode::Channel(2),
                None,
                "Pitch Reference"
            )
            .unwrap_err(),
            "midi_extract_channel_empty"
        );
    }

    #[test]
    fn plan_skips_channels_without_notes() {
        let (state, clip) = state_with_source();
        let data = state
            .midi_take_snapshot(&clip, None)
            .unwrap()
            .data;
        let groups = plan_extract_groups(
            &data,
            &MidiExtractScope::Channels {
                channels: vec![0, 2, 9],
            },
            true,
            MidiFlattenMode::Highest,
            None,
            "Pitch Reference",
        )
        .unwrap();
        assert_eq!(groups.len(), 2, "通道 9 没有音符，不建空参考");
        assert_eq!(groups[0].flatten, MidiFlattenMode::Channel(0));
        assert_eq!(groups[1].name, "Pitch Reference · CH 3");
    }

    #[test]
    fn plan_uses_the_requested_name_for_a_single_group() {
        let (state, clip) = state_with_source();
        let data = state
            .midi_take_snapshot(&clip, None)
            .unwrap()
            .data;
        let groups = plan_extract_groups(
            &data,
            &MidiExtractScope::Selection { indices: vec![2] },
            false,
            MidiFlattenMode::Lowest,
            Some("Lead ref"),
            "Pitch Reference",
        )
        .unwrap();
        assert_eq!(groups[0].name, "Lead ref");
        assert_eq!(groups[0].flatten, MidiFlattenMode::Lowest);
    }

    #[test]
    fn plan_rejects_an_out_of_range_index() {
        let (state, clip) = state_with_source();
        let data = state
            .midi_take_snapshot(&clip, None)
            .unwrap()
            .data;
        assert_eq!(
            plan_extract_groups(
                &data,
                &MidiExtractScope::Selection { indices: vec![99] },
                false,
                MidiFlattenMode::Highest,
                None,
                "Pitch Reference"
            )
            .unwrap_err(),
            "midi_extract_invalid_index"
        );
    }
}
