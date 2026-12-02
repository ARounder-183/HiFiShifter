//! `TimelineState` 的 **MIDI 编辑命令层**。
//!
//! 纯编辑原语在 [`crate::midi_edit`]；这里负责“找到哪条 Take、应用 patch、
//! 写回 active 投影与旧镜像、返回新快照”。独立 App 与插件命令层都调用这一层，
//! 于是“编辑 MIDI”在两个形态里是同一条数据路径。

use super::model::*;
use crate::midi_edit::{apply_patch, MidiEditPatch};
use crate::midi_take::{ExpressionRoundTrip, MidiTakeData, MidiTakeRole};
use serde::Serialize;

/// 编辑器加载所需的完整 MIDI 快照。
///
/// 常规时间线载荷只带音符数组（用于画块），不带 expression / tempo map；编辑器
/// 需要完整内容，因此单独提供一份按需读取的快照。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MidiTakeSnapshot {
    pub clip_id: String,
    pub take_id: String,
    pub role: MidiTakeRole,
    pub content_hash: String,
    /// 控制器事件能否无损写回（独立 App 恒为 `Full`；插件按内容判定）。
    pub expression_round_trip: ExpressionRoundTrip,
    pub data: MidiTakeData,
}

impl TimelineState {
    /// 读取某个 Clip/Take 的完整 MIDI 内容。`take_id` 为空时取 active take。
    pub fn midi_take_snapshot(
        &self,
        clip_id: &str,
        take_id: Option<&str>,
    ) -> Result<MidiTakeSnapshot, String> {
        let clip = self
            .clips
            .iter()
            .find(|clip| clip.id == clip_id)
            .ok_or_else(|| format!("clip_not_found: {clip_id}"))?;
        let take = match take_id.filter(|id| !id.is_empty()) {
            Some(id) => clip
                .takes
                .iter()
                .find(|take| take.id == id)
                .ok_or_else(|| format!("take_not_found: {id}"))?,
            None => clip
                .takes
                .get(clip.active_take_index())
                .ok_or_else(|| "take_not_found".to_string())?,
        };
        let data = take
            .midi_take
            .as_ref()
            .ok_or_else(|| "not_a_midi_take".to_string())?
            .clone();
        let mut data = data;
        // 工程文件加载后的 content_hash 是空的（它不落盘）；编辑器需要一个
        // 稳定的 CAS 基准，因此只在“没有宿主哈希”时补算。
        if data.content_hash.is_empty() {
            data.refresh_hash();
        }
        Ok(MidiTakeSnapshot {
            clip_id: clip.id.clone(),
            take_id: take.id.clone(),
            role: data.role,
            content_hash: data.content_hash.clone(),
            // 独立 App 的写回走 `apply_patch`，sys_ex / meta 原样保留。
            expression_round_trip: ExpressionRoundTrip::Full,
            data,
        })
    }

    /// 应用一次编辑 patch，写回权威 Take 与 active 投影。
    ///
    /// 返回新的完整数据（含新哈希）。调用方负责撤销检查点与载荷刷新。
    pub fn edit_midi_take(
        &mut self,
        clip_id: &str,
        take_id: Option<&str>,
        patch: MidiEditPatch,
    ) -> Result<MidiTakeData, String> {
        let clip = self
            .clips
            .iter_mut()
            .find(|clip| clip.id == clip_id)
            .ok_or_else(|| format!("clip_not_found: {clip_id}"))?;
        let is_active = {
            let active = clip.active_take_index();
            match take_id.filter(|id| !id.is_empty()) {
                Some(id) => clip
                    .takes
                    .iter()
                    .position(|take| take.id == id)
                    .map(|index| (index, index == active))
                    .ok_or_else(|| format!("take_not_found: {id}"))?,
                None => (active, true),
            }
        };
        let (take_index, is_active) = is_active;
        let take = clip
            .takes
            .get_mut(take_index)
            .ok_or_else(|| "take_not_found".to_string())?;
        let current = take
            .midi_take
            .as_ref()
            .ok_or_else(|| "not_a_midi_take".to_string())?
            .clone();
        let next = apply_patch(&current, &patch)?;
        take.set_midi_take(next.clone());
        if is_active {
            let take = take.clone();
            take.apply_to_clip(clip);
        }
        Ok(next)
    }

    /// 新建一个空白 MIDI Clip。
    ///
    /// 空内容仍是 MIDI Take：`length_sec` 由用户给定并保留，不因“没有音符”变成 0。
    /// 返回值是新建 Clip 的 id。
    pub fn create_midi_clip(
        &mut self,
        track_id: Option<String>,
        start_sec: f64,
        length_sec: f64,
        name: String,
        role: MidiTakeRole,
    ) -> Result<String, String> {
        if !start_sec.is_finite() || start_sec < 0.0 {
            return Err("invalid_start_sec".into());
        }
        if !length_sec.is_finite() || length_sec <= 0.0 {
            return Err("invalid_length_sec".into());
        }
        let length = length_sec.clamp(0.01, 86_400.0);
        let data = MidiTakeData::new_midi_take(Vec::new(), length, name.clone());
        let mut data = data;
        data.role = role;
        data.preview.enabled = role == MidiTakeRole::MidiTake;
        data.refresh_hash();
        let clip_id = self.add_clip(
            track_id,
            Some(if name.trim().is_empty() {
                "MIDI".to_string()
            } else {
                name
            }),
            Some(start_sec),
            Some(length),
            None,
        );
        if let Some(clip) = self.clips.iter_mut().find(|clip| clip.id == clip_id) {
            clip.set_midi_take(data);
            clip.color = if role == MidiTakeRole::PitchReference {
                "cyan".to_string()
            } else {
                "blue".to_string()
            };
            clip.source_path = None;
            clip.source_path_relative = None;
            clip.pitch_range = None;
        }
        self.selected_clip_id = Some(clip_id.clone());
        Ok(clip_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi_edit::MidiEditOp;
    use crate::midi_import::MidiNoteEvent;
    use crate::midi_take::{MidiFlattenMode, PitchReferenceOptions};

    fn state_with_clip() -> (TimelineState, String) {
        let mut state = TimelineState::default();
        let track = state.tracks[0].id.clone();
        let clip = state
            .create_midi_clip(Some(track), 0.0, 4.0, "Guide".into(), MidiTakeRole::MidiTake)
            .unwrap();
        (state, clip)
    }

    fn note(start: f64, end: f64, pitch: f32) -> MidiNoteEvent {
        MidiNoteEvent {
            start_sec: start,
            end_sec: end,
            note: pitch,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        }
    }

    #[test]
    fn empty_clip_is_still_a_midi_take_with_length() {
        let (state, clip) = state_with_clip();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(snapshot.data.notes.is_empty());
        assert_eq!(snapshot.data.length_sec, 4.0);
        assert_eq!(snapshot.role, MidiTakeRole::MidiTake);
        assert!(!snapshot.content_hash.is_empty());
    }

    #[test]
    fn edit_is_cas_guarded_and_updates_the_active_projection() {
        let (mut state, clip) = state_with_clip();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        let patch = MidiEditPatch {
            expected_hash: snapshot.content_hash.clone(),
            ops: vec![MidiEditOp::InsertNotes {
                notes: vec![note(0.5, 1.0, 60.0)],
            }],
        };
        let next = state.edit_midi_take(&clip, None, patch).unwrap();
        assert_eq!(next.notes.len(), 1);
        let clip_ref = state.clips.iter().find(|c| c.id == clip).unwrap();
        assert_eq!(clip_ref.midi_take.as_ref().unwrap().notes.len(), 1);
        assert_eq!(clip_ref.midi_display_notes().unwrap().len(), 1);

        let stale = state.edit_midi_take(
            &clip,
            None,
            MidiEditPatch {
                expected_hash: snapshot.content_hash,
                ops: vec![MidiEditOp::SetLength { length_sec: 8.0 }],
            },
        );
        assert_eq!(stale.unwrap_err(), "midi_take_conflict");
    }

    #[test]
    fn pitch_reference_edit_keeps_role_and_legacy_mirror() {
        let (mut state, clip) = state_with_clip();
        state
            .set_midi_take_role(&clip, None, MidiTakeRole::PitchReference, None)
            .unwrap();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        let next = state
            .edit_midi_take(
                &clip,
                None,
                MidiEditPatch {
                    expected_hash: snapshot.content_hash,
                    ops: vec![MidiEditOp::InsertNotes {
                        notes: vec![note(0.0, 1.0, 60.0)],
                    }],
                },
            )
            .unwrap();
        assert_eq!(next.role, MidiTakeRole::PitchReference);
        let clip_ref = state.clips.iter().find(|c| c.id == clip).unwrap();
        assert!(clip_ref.midi_note_data.is_some());
        assert_eq!(clip_ref.midi_note_data.as_ref().unwrap().len(), 1);
    }

    /// **编辑 take 的内容长度不会移动片段边界（I14）。**
    ///
    /// 【为什么钉这一条】旧实现里 `Clip.length_sec` 与 `MidiTakeData.length_sec` 是
    /// 两个互不投影的数：末端手柄改后者，时间轴画前者，于是"拖了没反应"。
    /// 现在两者各归其位 —— take 长度是**内容**长度，片段长度只有 `patch_clip_state`
    /// 能改。
    #[test]
    fn editing_a_take_never_moves_the_item_boundary() {
        let (mut state, clip) = state_with_clip();
        let before = state
            .clips
            .iter()
            .find(|c| c.id == clip)
            .unwrap()
            .length_sec;
        assert_eq!(before, 4.0);

        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        let next = state
            .edit_midi_take(
                &clip,
                None,
                MidiEditPatch {
                    expected_hash: snapshot.content_hash,
                    ops: vec![MidiEditOp::SetLength { length_sec: 8.0 }],
                },
            )
            .unwrap();
        assert_eq!(next.length_sec, 8.0, "内容长度可以被改");

        let clip_ref = state.clips.iter().find(|c| c.id == clip).unwrap();
        assert_eq!(
            clip_ref.length_sec, before,
            "片段边界不跟着 take 的内容长度走"
        );
    }

    /// **改片段长度不会动 take 的内容长度。**
    #[test]
    fn patching_the_item_boundary_never_touches_the_content_length() {
        let (mut state, clip) = state_with_clip();
        let take_before = state
            .midi_take_snapshot(&clip, None)
            .unwrap()
            .data
            .length_sec;

        state.set_clip_state(&clip, Some(12.0), None, None, None, None, None, None, None, None);

        let clip_ref = state.clips.iter().find(|c| c.id == clip).unwrap();
        assert_eq!(clip_ref.length_sec, 12.0);
        let take_after = state
            .midi_take_snapshot(&clip, None)
            .unwrap()
            .data
            .length_sec;
        assert_eq!(take_after, take_before, "片段长度不是内容长度");
    }

    /// **角色切换可以顺带写入音高参考选项，且 `None` 不会重置已有选项。**
    ///
    /// 【为什么钉这一条】"转成音高参考"与"选好压平方式"是一次用户操作：
    /// 若第二条命令才写选项，中间态会出现"角色已转、曲线却没变"的闪烁；
    /// 而如果 `None` 会重置选项，从时间轴右键转换就会把用户选的 Channel 3 抹掉。
    #[test]
    fn role_change_can_carry_pitch_reference_options() {
        let (mut state, clip) = state_with_clip();
        state
            .set_midi_take_role(
                &clip,
                None,
                MidiTakeRole::PitchReference,
                Some(PitchReferenceOptions {
                    fill_gaps: true,
                    flatten: MidiFlattenMode::Channel(2),
                }),
            )
            .unwrap();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(snapshot.data.pitch_reference.fill_gaps);
        assert_eq!(
            snapshot.data.pitch_reference.flatten,
            MidiFlattenMode::Channel(2)
        );

        // 只改角色：选项必须原样保留。
        state
            .set_midi_take_role(&clip, None, MidiTakeRole::PitchReference, None)
            .unwrap();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        assert_eq!(
            snapshot.data.pitch_reference.flatten,
            MidiFlattenMode::Channel(2)
        );
    }

    /// **回归：宿主令牌不能当 CAS 基准。**
    ///
    /// 【现场】插件里每一次 `edit_midi_take` 都报 `midi_take_conflict`。
    /// 根因：宿主读回时把 `MIDI_GetHash` 的字符串写进了 `content_hash`，而前端手里的
    /// `expectedHash` 是 blake3（`content_hash` 是 `skip_serializing`，任何一次 JSON
    /// 往返都会清空它，随后被 `refresh_hash()` 补成 blake3）。两者**永远不等**。
    #[test]
    fn a_host_token_is_never_a_valid_cas_baseline() {
        let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0)], 4.0, "x".into());
        let canonical = data.content_hash.clone();
        data.content_hash = "0f0f0f0f0f0f0f0f".into();
        let patch = MidiEditPatch {
            expected_hash: canonical.clone(),
            ops: Vec::new(),
        };
        assert_eq!(
            crate::midi_edit::apply_patch(&data, &patch).unwrap_err(),
            "midi_take_conflict",
            "把宿主令牌当 CAS 基准 ⇒ 确定性冲突（旧实现的每一次编辑）"
        );
        data.content_hash = canonical;
        assert!(
            crate::midi_edit::apply_patch(&data, &patch).is_ok(),
            "同一个 patch 在规范哈希上必须通过"
        );
    }
    /// **回归：清单轮次之后的第一笔编辑必须成功。**
    ///
    /// 走的是真实链路：内容过一次 JSON 往返（`workspace` 的 take 投影）→ 写进时间线
    /// → 取编辑器用的快照 → 用快照的哈希做 CAS。
    #[test]
    fn editing_after_a_serialization_round_trip_does_not_conflict() {
        let (mut state, clip) = state_with_clip();
        // ① 造一份"宿主读回来"的内容，并把 content_hash 写成宿主的令牌形态。
        let mut host_data =
            MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0)], 4.0, "x".into());
        host_data.content_hash = "0f0f0f0f0f0f0f0f".into();

        // ② 过一次 JSON 往返：`content_hash` 不落盘，必被清空。
        let json = serde_json::to_value(&host_data).unwrap();
        assert!(
            json.get("content_hash").is_none(),
            "content_hash 是运行时缓存键，不该跨序列化边界"
        );
        let restored: MidiTakeData = serde_json::from_value(json).unwrap();
        assert!(restored.content_hash.is_empty());

        // ③ 写进时间线（`set_midi_take` 重算）→ 快照给出编辑器用的 expectedHash。
        state
            .clips
            .iter_mut()
            .find(|c| c.id == clip)
            .unwrap()
            .set_midi_take(restored);
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        assert_eq!(snapshot.content_hash.len(), 64, "快照给的必须是规范哈希");

        // ④ 用快照的哈希做 CAS：必须成功。
        let next = state
            .edit_midi_take(
                &clip,
                None,
                MidiEditPatch {
                    expected_hash: snapshot.content_hash,
                    ops: vec![MidiEditOp::InsertNotes {
                        notes: vec![note(2.0, 3.0, 64.0)],
                    }],
                },
            )
            .expect("清单轮次之后的第一笔编辑必须成功");
        assert_eq!(next.notes.len(), 2);
    }
    /// **回归：宿主把音符删光之后，时间线必须是 0 个音符。**
    ///
    /// 【现场】用户删光音符后画布永远停在删除前 —— 因为"读不到"被当成了"沿用上一轮"。
    /// 空快照是一个**值**，必须原样落到投影上。
    #[test]
    fn an_empty_host_snapshot_clears_the_timeline_content() {
        let (mut state, clip) = state_with_clip();
        state
            .clips
            .iter_mut()
            .find(|c| c.id == clip)
            .unwrap()
            .set_midi_take(MidiTakeData::new_midi_take(
                vec![note(0.0, 1.0, 60.0), note(1.0, 2.0, 62.0)],
                4.0,
                "x".into(),
            ));
        assert_eq!(
            state
                .midi_take_snapshot(&clip, None)
                .unwrap()
                .data
                .notes
                .len(),
            2
        );

        let empty = MidiTakeData::new_midi_take(Vec::new(), 4.0, "x".into());
        state
            .clips
            .iter_mut()
            .find(|c| c.id == clip)
            .unwrap()
            .set_midi_take(empty);
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(snapshot.data.notes.is_empty(), "空就是空");
        assert!(!snapshot.content_hash.is_empty(), "空内容也有规范哈希");
    }
}
