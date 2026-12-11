//! `TimelineState` 的 **MIDI 编辑命令层**。
//!
//! 纯编辑原语在 [`crate::midi_edit`]；这里负责“找到哪条 Take、应用 patch、
//! 写回 active 投影与旧镜像、返回新快照”。独立 App 与插件命令层都调用这一层，
//! 于是“编辑 MIDI”在两个形态里是同一条数据路径。

use super::model::*;
use crate::midi_edit::{apply_patch, MidiEditPatch};
use crate::midi_import::MidiNoteEvent;
use crate::midi_take::{
    ExpressionRoundTrip, MidiExpressionEvent, MidiTakeData, PitchSourceOptions, PitchSourceState,
};
use serde::{Deserialize, Serialize};

/// 设置音高来源的一次请求（I20）。
///
/// 【为什么"来源"与"只让哪几枚参与"在同一条命令里】用户按一次菜单项，撤销也
/// 应当只有一步。拆成两条 IPC 就会得到两个撤销步，而中间态是"来源已开、其余
/// 音符还没静音" —— 那一刻派生线是整条 take 的，不是用户选的那几枚。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PitchSourceUpdate {
    /// 开关的补丁；`None` = 不改开关。
    ///
    /// 【为什么开关与规则要分开传】关掉来源只应翻这一位，规则必须原样留下。
    /// 合成一个可空字段时，"关掉"与"忘掉规则"是同一次写入 —— 重开就只能重新猜。
    #[serde(default)]
    pub enabled: Option<bool>,
    /// 规则的补丁；`None` = 不改规则。
    #[serde(default)]
    pub options: Option<PitchSourceOptions>,
    /// `Some(indices)` ⇒ 只让这些音符参与派生，其余静音。
    #[serde(default)]
    pub keep_indices: Option<Vec<usize>>,
    /// 内容哈希 CAS：菜单打开之后内容被改过就拒绝，绝不按旧下标静音错音符。
    #[serde(default)]
    pub expected_content_hash: Option<String>,
}

/// 空编辑器**第一次写入**时随创建命令一起交给内核的内容。
///
/// 【为什么不是"先建片段、再写内容"】那是把**一个**用户动作拆成两个命令，于是
/// 操作记录里出现两条：「新建片段」+「编辑 MIDI 数据」。而用户只做了一个动作 ——
/// 画下第一枚音符。物化是**实现细节**，它不该出现在撤销栈里。
///
/// 把内容放进创建命令之后，"建片段"与"写第一笔内容"是同一次状态变更，只经过
/// **一个** `checkpoint_timeline`，因此只有一条撤销记录。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct MidiTakeInit {
    pub notes: Vec<MidiNoteEvent>,
    pub expression: Vec<MidiExpressionEvent>,
}

/// 烘焙出的新片段放在哪里。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BakeTarget {
    SameTrack,
    NewTrackAbove,
    #[default]
    NewTrackBelow,
}

/// 把音高来源**烘焙**成一条独立片段。
///
/// 【为什么要这个入口】派生线是内容的函数：改源音符它就会变。想把它固定下来
/// （例如当作另一条轨道的静态参考）就要物化一份。它不是默认路径 —— 默认是
/// "原地当来源"，因为那才是一份数据。
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BakePitchSourceRequest {
    pub source_clip_id: String,
    #[serde(default)]
    pub take_id: Option<String>,
    #[serde(default)]
    pub target: BakeTarget,
    #[serde(default)]
    pub name: Option<String>,
    /// 内容哈希 CAS：对话框打开之后源被改过就拒绝（否则烘焙的是旧内容）。
    #[serde(default)]
    pub expected_content_hash: String,
}

/// 烘焙结果。
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BakePitchSourceOutcome {
    pub created_clip_ids: Vec<String>,
    pub created_track_ids: Vec<String>,
    pub note_count: usize,
}

/// 「取自 MIDI 片段」的结果。
///
/// 【为什么把音符数带回来】这个动作的结果在画布之外（另一条片段的声音变了），
/// 而横幅只说明「现在取自谁」。读数气泡要写「已作为音高参考 · 12 枚音符」，
/// 那个 12 必须是这次真正写进去的数目，不能让前端再数一遍。
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AttachPitchSourceOutcome {
    pub note_count: usize,
    pub source_name: String,
}

/// 「取自 MIDI 片段」的一次请求（独立 App 的时间轴片段菜单）。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AttachPitchSourceRequest {
    /// 目标片段（人声）。它的 active take 接收音符。
    pub clip_id: String,
    /// 源片段（MIDI）。
    pub source_clip_id: String,
    /// 源片段的哪条 take；空 = active take。
    pub take_id: Option<String>,
    /// 参考规则；`None` = 默认规则（全部通道 / 最高音）。
    pub options: Option<PitchSourceOptions>,
}

/// 编辑器加载所需的完整 MIDI 快照。
///
/// 常规时间线载荷只带音符数组（用于画块），不带 expression / tempo map；编辑器
/// 需要完整内容，因此单独提供一份按需读取的快照。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MidiTakeSnapshot {
    pub clip_id: String,
    pub take_id: String,
    /// 音高来源的状态（开关 + 规则）。派生规则，**不是**内容（I20）。
    pub pitch_source: PitchSourceState,
    /// 已经压平的派生行。
    ///
    /// 【为什么放进快照】卷帘要画派生线、设置对话框要预览、时间轴要画曲线，
    /// 三处都需要同一份结果。内核算一次（[`MidiTakeData::flatten_with`] 是唯一
    /// 实现），前端拿现成的 —— 否则就是第二份压平算法（I20）。
    pub pitch_source_notes: Vec<MidiNoteEvent>,
    pub content_hash: String,
    /// 控制器事件能否无损写回（独立 App 恒为 `Full`；插件按内容判定）。
    pub expression_round_trip: ExpressionRoundTrip,
    pub data: MidiTakeData,
}

impl TimelineState {
    /// 定位一条 take 的 MIDI 内容（只读）。`take_id` 为空时取 active take。
    fn midi_take_content(
        &self,
        clip_id: &str,
        take_id: Option<&str>,
    ) -> Result<&MidiTakeData, String> {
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
        take.midi_take
            .as_ref()
            .ok_or_else(|| "not_a_midi_take".to_string())
    }

    /// 校验一次音高来源修改**是否会成功**（不改任何状态）。
    ///
    /// 【为什么要单独一个入口】命令层必须在 `checkpoint_timeline` **之前**知道
    /// 这次写入会不会失败 —— 否则 CAS 冲突也会留下一个"什么都没发生"的撤销步
    /// （用户按 Ctrl+Z 会先撤掉空气）。判据必须与
    /// [`Self::set_midi_pitch_source`] 完全一致，否则会出现"校验通过、写入失败"
    /// 的空步，或"校验失败、其实能写"的死路。
    pub fn validate_midi_pitch_source(
        &self,
        clip_id: &str,
        take_id: Option<&str>,
        update: &crate::state::PitchSourceUpdate,
    ) -> Result<(), String> {
        let data = self.midi_take_content(clip_id, take_id)?;
        if let Some(expected) = update
            .expected_content_hash
            .as_deref()
            .filter(|hash| !hash.is_empty())
        {
            if data.content_hash != expected {
                return Err("midi_pitch_source_stale".into());
            }
        }
        if let Some(keep) = update.keep_indices.as_deref() {
            if keep.iter().any(|index| *index >= data.notes.len()) {
                return Err("midi_pitch_source_invalid_index".into());
            }
        }
        Ok(())
    }

    /// 校验一次"烘焙音高来源"是否会成功（不改任何状态）。
    ///
    /// 判据与 [`Self::bake_midi_pitch_source`] 逐条对应：来源缺失 / 内容哈希过期 /
    /// 派生行为空。三条都在 `checkpoint_timeline` 之前跑完。
    pub fn validate_bake_midi_pitch_source(
        &self,
        request: &BakePitchSourceRequest,
    ) -> Result<(), String> {
        let data = self.midi_take_content(&request.source_clip_id, request.take_id.as_deref())?;
        if !data.pitch_source.enabled {
            return Err("midi_pitch_source_missing".to_string());
        }
        let options = data.pitch_source.options;
        if !request.expected_content_hash.is_empty()
            && data.content_hash != request.expected_content_hash
        {
            return Err("midi_pitch_source_stale".into());
        }
        if data.flatten_with(options).is_empty() {
            return Err("midi_pitch_source_empty".into());
        }
        Ok(())
    }

    /// 校验一次「取自 MIDI 片段」是否会成功（不改任何状态）。
    ///
    /// 三条前置，全部在 `checkpoint_timeline` 之前跑完：目标片段存在、源片段存在、
    /// 源 take 真的是 MIDI 内容。判据必须与
    /// [`Self::attach_midi_pitch_source`] 逐条一致，否则会出现「校验通过、写入失败」
    /// 的空撤销步。
    ///
    /// 【为什么不要求目标已经有 MIDI take】那正是这个入口的用途：一条只有音频的
    /// 人声片段本来就没有 MIDI take，挂上参考才第一次有内容。要求它先有内容，
    /// 等于要求用户先手工做一遍他正想做的事。
    pub fn validate_attach_midi_pitch_source(
        &self,
        request: &AttachPitchSourceRequest,
    ) -> Result<(), String> {
        if request.clip_id == request.source_clip_id {
            return Err("midi_pitch_reference_self".into());
        }
        self.midi_take_content(&request.source_clip_id, request.take_id.as_deref())?;
        let target = self
            .clips
            .iter()
            .find(|clip| clip.id == request.clip_id)
            .ok_or_else(|| format!("clip_not_found: {}", request.clip_id))?;
        if target.takes.get(target.active_take_index()).is_none() {
            return Err("take_not_found".into());
        }
        Ok(())
    }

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
        let pitch_source = data.pitch_source;
        let pitch_source_notes = data.pitch_source_notes().unwrap_or_default();
        Ok(MidiTakeSnapshot {
            clip_id: clip.id.clone(),
            take_id: take.id.clone(),
            pitch_source,
            pitch_source_notes,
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
    /// `pitch_source = PitchSourceState::enabled_with(..)` 表示“建出来就是音高来源”（默认关试听）。
    /// 返回值是新建 Clip 的 id。
    pub fn create_midi_clip(
        &mut self,
        track_id: Option<String>,
        start_sec: f64,
        length_sec: f64,
        name: String,
        pitch_source: Option<PitchSourceOptions>,
        init: Option<MidiTakeInit>,
    ) -> Result<String, String> {
        if !start_sec.is_finite() || start_sec < 0.0 {
            return Err("invalid_start_sec".into());
        }
        if !length_sec.is_finite() || length_sec <= 0.0 {
            return Err("invalid_length_sec".into());
        }
        let length = length_sec.clamp(0.01, 86_400.0);
        let init = init.unwrap_or_default();
        let mut data = MidiTakeData::new_midi_take(init.notes, length, name.clone());
        /*
         * 【为什么在填完 expression 之后再 normalize 一次】`new_midi_take` 只整理了
         * 音符；事件表是随后填进去的，同样要过滤非法值、按时间排序。而 `normalize()`
         * 会顺手把 `length_sec` 重算成 `max(显式长度, 最后一个音符末端)` —— 这正是
         * "内容长度是结果，不是墙"：第一枚音符画在草稿长度之外时，片段跟着它长，
         * 而不是把音符截掉。
         */
        data.expression = init.expression;
        data.normalize();
        // 参数是"建出来就是来源"的便捷形状：Some = 启用并带上规则。
        data.pitch_source = match pitch_source {
            Some(options) => PitchSourceState::enabled_with(options),
            None => PitchSourceState::default(),
        };
        data.preview.enabled = !data.pitch_source.enabled;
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
            clip.color = if pitch_source.is_some() {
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

    /// 某个轨道在**同级**中的位置（`add_track` 的 `index` 语义）。
    fn sibling_index_of(&self, track_id: &str) -> Option<(usize, Option<String>)> {
        let track = self.tracks.iter().find(|track| track.id == track_id)?;
        let mut siblings: Vec<&Track> = self
            .tracks
            .iter()
            .filter(|other| other.parent_id == track.parent_id)
            .collect();
        siblings.sort_by_key(|other| other.order);
        let position = siblings.iter().position(|other| other.id == track_id)?;
        Some((position, track.parent_id.clone()))
    }

    /// 把音高来源**烘焙**成一条独立片段。
    ///
    /// 新片段的内容 = 当前的派生行，并且它**自己也是来源**（同样的规则）——
    /// 于是"烘焙出来的参考线"与"源 take 的参考线"在时间轴上完全重合，用户不会
    /// 看到两条不同高度的曲线。
    ///
    /// 窗口字段原样复制：任何"重新按工程域铺一遍音符"的换算都会在 rate ≠ 1 或
    /// 倒放的片段上错位。
    pub fn bake_midi_pitch_source(
        &mut self,
        request: &BakePitchSourceRequest,
        fallback_name: &str,
    ) -> Result<BakePitchSourceOutcome, String> {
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
        if !data.pitch_source.enabled {
            return Err("midi_pitch_source_missing".to_string());
        }
        let options = data.pitch_source.options;
        if !request.expected_content_hash.is_empty()
            && data.content_hash != request.expected_content_hash
        {
            return Err("midi_pitch_source_stale".into());
        }
        let notes = data.flatten_with(options);
        if notes.is_empty() {
            return Err("midi_pitch_source_empty".into());
        }
        let name = request
            .name
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                if source.name.trim().is_empty() {
                    fallback_name.to_string()
                } else {
                    format!("{} · {}", source.name, fallback_name)
                }
            });

        let mut created_track_ids: Vec<String> = Vec::new();
        let track_id = match request.target {
            BakeTarget::SameTrack => source.track_id.clone(),
            BakeTarget::NewTrackAbove | BakeTarget::NewTrackBelow => {
                let above = matches!(request.target, BakeTarget::NewTrackAbove);
                let (position, parent) =
                    self.sibling_index_of(&source.track_id).unwrap_or((0, None));
                let index = if above { position } else { position + 1 };
                let id = self.add_track(Some(name.clone()), parent, Some(index));
                created_track_ids.push(id.clone());
                id
            }
        };

        let clip_id = self.add_clip(
            Some(track_id),
            Some(name.clone()),
            Some(source.start_sec),
            Some(source.length_sec),
            None,
        );
        let mut next = MidiTakeData::new_midi_take(notes.clone(), source.length_sec, name);
        next.pitch_source = PitchSourceState::enabled_with(options);
        next.preview.enabled = false;
        next.source_bpm = data.source_bpm;
        next.ticks_per_beat = data.ticks_per_beat;
        next.refresh_hash();
        if let Some(clip) = self.clips.iter_mut().find(|clip| clip.id == clip_id) {
            clip.color = "cyan".to_string();
            /*
             * 【顺序是承重的】`set_midi_take` 会走 `take.apply_to_clip`，把 take 自己的
             * 窗口字段写回 clip —— 先写窗口再 `set_midi_take` 会被它覆盖成 0。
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
        self.selected_clip_id = Some(clip_id.clone());
        Ok(BakePitchSourceOutcome {
            created_clip_ids: vec![clip_id],
            created_track_ids,
            note_count: notes.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi_edit::MidiEditOp;
    use crate::midi_take::{MidiFlattenMode, PitchSourceOptions};

    fn state_with_clip() -> (TimelineState, String) {
        let mut state = TimelineState::default();
        let track = state.tracks[0].id.clone();
        let clip = state
            .create_midi_clip(Some(track), 0.0, 4.0, "Guide".into(), None, None)
            .unwrap();
        (state, clip)
    }

    fn update(options: Option<PitchSourceOptions>) -> PitchSourceUpdate {
        // 旧测试的口径：Some = 打开并给出规则，None = 关掉（规则保留）。
        PitchSourceUpdate {
            enabled: Some(options.is_some()),
            options,
            keep_indices: None,
            expected_content_hash: None,
        }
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
        assert!(!snapshot.pitch_source.enabled);
        assert!(snapshot.pitch_source_notes.is_empty());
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
            ..Default::default()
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
                ..Default::default()
            },
        );
        assert_eq!(stale.unwrap_err(), "midi_take_conflict");
    }

    /// 一条 take 既是内容又是来源：编辑音符不会掉出来源，来源也不会吞掉音符。
    #[test]
    fn a_pitch_source_still_accepts_edits_and_keeps_its_derivation() {
        let (mut state, clip) = state_with_clip();
        state
            .set_midi_pitch_source(&clip, None, update(Some(PitchSourceOptions::default())))
            .unwrap();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(snapshot.pitch_source.enabled);
        let next = state
            .edit_midi_take(
                &clip,
                None,
                MidiEditPatch {
                    expected_hash: snapshot.content_hash,
                    ops: vec![MidiEditOp::InsertNotes {
                        notes: vec![note(0.0, 1.0, 60.0)],
                    }],
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(next.notes.len(), 1);
        assert!(next.has_pitch_source(), "编辑内容不该关掉来源");
        let clip_ref = state.clips.iter().find(|c| c.id == clip).unwrap();
        assert!(clip_ref.midi_note_data.is_some(), "旧镜像必须跟着来源走");
        assert_eq!(clip_ref.midi_note_data.as_ref().unwrap().len(), 1);
    }

    /// 派生行随快照一起给出，且只包含来源掩码里的通道。
    #[test]
    fn the_snapshot_carries_the_derived_line() {
        let (mut state, clip) = state_with_clip();
        {
            let clip_ref = state.clips.iter_mut().find(|c| c.id == clip).unwrap();
            let mut data = MidiTakeData::new_midi_take(
                vec![note(0.0, 1.0, 60.0), note(0.0, 1.0, 72.0)],
                4.0,
                "x".into(),
            );
            data.notes[1].channel = 3;
            clip_ref.set_midi_take(data);
        }
        state
            .set_midi_pitch_source(
                &clip,
                None,
                update(Some(PitchSourceOptions {
                    channels: 1 << 3,
                    ..PitchSourceOptions::default()
                })),
            )
            .unwrap();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(!snapshot.pitch_source_notes.is_empty());
        assert!(snapshot
            .pitch_source_notes
            .iter()
            .all(|event| event.channel == 3));
        assert!(snapshot
            .pitch_source_notes
            .iter()
            .all(|event| (event.note - 72.0).abs() < 1e-6));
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
                    ..Default::default()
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

        state.set_clip_state(
            &clip,
            Some(12.0),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );

        let clip_ref = state.clips.iter().find(|c| c.id == clip).unwrap();
        assert_eq!(clip_ref.length_sec, 12.0);
        let take_after = state
            .midi_take_snapshot(&clip, None)
            .unwrap()
            .data
            .length_sec;
        assert_eq!(take_after, take_before, "片段长度不是内容长度");
    }

    /// **来源选项是补丁语义：只传部分字段不重置其余。**
    ///
    /// 【为什么钉这一条】"打开来源"与"选好压平方式"常常是两次操作：若第二次
    /// 只写 flatten 而把掩码重置成全部通道，用户选的通道就静默丢了。
    #[test]
    fn pitch_source_options_round_trip_through_the_snapshot() {
        let (mut state, clip) = state_with_clip();
        state
            .set_midi_pitch_source(
                &clip,
                None,
                update(Some(PitchSourceOptions {
                    channels: 1 << 2,
                    flatten: MidiFlattenMode::Lowest,
                    fill_gaps: true,
                })),
            )
            .unwrap();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        let source = snapshot.pitch_source.options;
        assert_eq!(source.channels, 1 << 2);
        assert_eq!(source.flatten, MidiFlattenMode::Lowest);
        assert!(source.fill_gaps);

        // 关掉来源：内容一个音符都不少。
        state
            .set_midi_pitch_source(&clip, None, update(None))
            .unwrap();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(!snapshot.pitch_source.enabled);
        assert!(snapshot.pitch_source_notes.is_empty());
        assert!(state
            .clips
            .iter()
            .find(|c| c.id == clip)
            .unwrap()
            .midi_take
            .is_some());
    }

    /// **"仅以选中音符为来源"用静音表达，且与来源同一个撤销步。**
    #[test]
    fn keeping_only_some_notes_mutes_the_rest() {
        let (mut state, clip) = state_with_clip();
        {
            let clip_ref = state.clips.iter_mut().find(|c| c.id == clip).unwrap();
            clip_ref.set_midi_take(MidiTakeData::new_midi_take(
                vec![
                    note(0.0, 1.0, 60.0),
                    note(1.0, 2.0, 62.0),
                    note(2.0, 3.0, 64.0),
                ],
                4.0,
                "x".into(),
            ));
        }
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        state
            .set_midi_pitch_source(
                &clip,
                None,
                PitchSourceUpdate {
                    enabled: Some(true),
                    options: Some(PitchSourceOptions::default()),
                    keep_indices: Some(vec![0, 2]),
                    expected_content_hash: Some(snapshot.content_hash.clone()),
                },
            )
            .unwrap();
        let next = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(next.pitch_source.enabled);
        assert_eq!(next.data.notes.len(), 3, "静音不是删除");
        assert_eq!(
            next.data.notes.iter().filter(|n| n.muted).count(),
            1,
            "只有没被选中的那一枚被静音"
        );
        assert_eq!(
            next.pitch_source_notes
                .iter()
                .map(|n| n.note)
                .collect::<Vec<_>>(),
            vec![60.0, 64.0],
            "派生行只走没被静音的那两枚"
        );
    }

    /// 陈旧的内容哈希必须**整笔拒绝**，且不留下半套静音。
    #[test]
    fn a_stale_hash_rejects_the_whole_update() {
        let (mut state, clip) = state_with_clip();
        {
            let clip_ref = state.clips.iter_mut().find(|c| c.id == clip).unwrap();
            clip_ref.set_midi_take(MidiTakeData::new_midi_take(
                vec![note(0.0, 1.0, 60.0), note(1.0, 2.0, 62.0)],
                4.0,
                "x".into(),
            ));
        }
        let error = state
            .set_midi_pitch_source(
                &clip,
                None,
                PitchSourceUpdate {
                    enabled: Some(true),
                    options: Some(PitchSourceOptions::default()),
                    keep_indices: Some(vec![0]),
                    expected_content_hash: Some("not-the-hash".into()),
                },
            )
            .unwrap_err();
        assert_eq!(error, "midi_pitch_source_stale");
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(!snapshot.pitch_source.enabled, "失败的更新不得留下来源");
        assert!(
            snapshot.data.notes.iter().all(|note| !note.muted),
            "失败的更新不得留下静音"
        );
    }

    /// 越界下标拒绝（而不是静默把整条 take 静音）。
    #[test]
    fn an_out_of_range_keep_index_is_rejected() {
        let (mut state, clip) = state_with_clip();
        {
            let clip_ref = state.clips.iter_mut().find(|c| c.id == clip).unwrap();
            clip_ref.set_midi_take(MidiTakeData::new_midi_take(
                vec![note(0.0, 1.0, 60.0)],
                4.0,
                "x".into(),
            ));
        }
        let error = state
            .set_midi_pitch_source(
                &clip,
                None,
                PitchSourceUpdate {
                    enabled: Some(true),
                    options: Some(PitchSourceOptions::default()),
                    keep_indices: Some(vec![9]),
                    expected_content_hash: None,
                },
            )
            .unwrap_err();
        assert_eq!(error, "midi_pitch_source_invalid_index");
    }

    /// **烘焙**：新片段的内容 = 派生行，窗口原样复制，且它自己也是来源。
    #[test]
    fn baking_writes_the_derived_line_into_a_new_clip() {
        let (mut state, clip) = state_with_clip();
        {
            let clip_ref = state.clips.iter_mut().find(|c| c.id == clip).unwrap();
            clip_ref.set_midi_take(MidiTakeData::new_midi_take(
                vec![note(0.0, 1.0, 60.0), note(0.0, 1.0, 72.0)],
                4.0,
                "x".into(),
            ));
            clip_ref.source_start_sec = 1.0;
            clip_ref.playback_rate = 2.0;
        }
        state
            .set_midi_pitch_source(&clip, None, update(Some(PitchSourceOptions::default())))
            .unwrap();
        let snapshot = state.midi_take_snapshot(&clip, None).unwrap();
        let outcome = state
            .bake_midi_pitch_source(
                &BakePitchSourceRequest {
                    source_clip_id: clip.clone(),
                    take_id: None,
                    target: BakeTarget::NewTrackBelow,
                    name: Some("Guide".into()),
                    expected_content_hash: snapshot.content_hash.clone(),
                },
                "Pitch Source",
            )
            .unwrap();
        assert_eq!(outcome.created_clip_ids.len(), 1);
        assert_eq!(outcome.created_track_ids.len(), 1);
        let baked = state
            .midi_take_snapshot(&outcome.created_clip_ids[0], None)
            .unwrap();
        assert_eq!(baked.data.name, "Guide");
        assert!(baked.pitch_source.enabled, "烘焙出来的片段自己也是来源");
        assert!(
            baked
                .data
                .notes
                .iter()
                .all(|note| (note.note - 72.0).abs() < 1e-6),
            "内容 = 派生行（取最高音）"
        );
        let source = state.clips.iter().find(|c| c.id == clip).unwrap();
        let created = state
            .clips
            .iter()
            .find(|c| c.id == outcome.created_clip_ids[0])
            .unwrap();
        assert_eq!(created.source_start_sec, source.source_start_sec);
        assert_eq!(created.playback_rate, source.playback_rate);
        assert_eq!(created.length_sec, source.length_sec);
    }

    /// 不是来源就无从烘焙（错误码与"空派生行"分开）。
    #[test]
    fn baking_a_take_that_is_not_a_source_is_an_error() {
        let (mut state, clip) = state_with_clip();
        let error = state
            .bake_midi_pitch_source(
                &BakePitchSourceRequest {
                    source_clip_id: clip,
                    take_id: None,
                    target: BakeTarget::SameTrack,
                    name: None,
                    expected_content_hash: String::new(),
                },
                "Pitch Source",
            )
            .unwrap_err();
        assert_eq!(error, "midi_pitch_source_missing");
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
            ..Default::default()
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
                    ..Default::default()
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

    /// 校验入口与写入入口必须**报同一条错**。
    ///
    /// 【为什么这条比"撤销步数"更重要】命令层把 `checkpoint_timeline` 放在
    /// `validate_*` 之后。整条不变量的正确性完全依赖"校验说不行 ⇒ 写入也不行"。
    /// 一旦两者分叉，用户要么拿到一个空撤销步（校验放过、写入失败），要么被
    /// 挡在一条其实能成功的命令外面（校验失败、写入能行）。这里逐条对齐三种失败。
    #[test]
    fn pitch_source_validation_matches_the_write() {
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
        let cases = [
            PitchSourceUpdate {
                enabled: Some(true),
                options: Some(PitchSourceOptions::default()),
                keep_indices: None,
                expected_content_hash: Some("not-the-hash".into()),
            },
            PitchSourceUpdate {
                enabled: Some(true),
                options: Some(PitchSourceOptions::default()),
                keep_indices: Some(vec![9]),
                expected_content_hash: None,
            },
        ];
        for case in cases {
            let validated = state
                .validate_midi_pitch_source(&clip, None, &case)
                .unwrap_err();
            let written = state.set_midi_pitch_source(&clip, None, case).unwrap_err();
            assert_eq!(validated, written);
        }
        let missing = state.validate_midi_pitch_source("nope", None, &update(None));
        assert_eq!(missing.unwrap_err(), "clip_not_found: nope");
    }

    /// 烘焙的三条失败同样"校验先行、报同一条错"。
    #[test]
    fn bake_validation_matches_the_write() {
        let (mut state, clip) = state_with_clip();
        let request = |hash: &str| BakePitchSourceRequest {
            source_clip_id: clip.clone(),
            take_id: None,
            target: BakeTarget::NewTrackBelow,
            name: None,
            expected_content_hash: hash.to_string(),
        };
        // ① 根本不是来源。
        let not_a_source = request("");
        assert_eq!(
            state
                .validate_bake_midi_pitch_source(&not_a_source)
                .unwrap_err(),
            state
                .bake_midi_pitch_source(&not_a_source, "Pitch Source")
                .unwrap_err()
        );
        // ② 是来源但派生行为空（一枚音符都没有）。
        state
            .set_midi_pitch_source(&clip, None, update(Some(PitchSourceOptions::default())))
            .unwrap();
        let empty = request("");
        assert_eq!(
            state.validate_bake_midi_pitch_source(&empty).unwrap_err(),
            state
                .bake_midi_pitch_source(&empty, "Pitch Source")
                .unwrap_err()
        );
        // ③ 内容哈希过期。
        {
            let clip_ref = state.clips.iter_mut().find(|c| c.id == clip).unwrap();
            let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0)], 4.0, "x".into());
            data.pitch_source = PitchSourceState::enabled_with(PitchSourceOptions::default());
            clip_ref.set_midi_take(data);
        }
        let stale = request("not-the-hash");
        assert_eq!(
            state.validate_bake_midi_pitch_source(&stale).unwrap_err(),
            state
                .bake_midi_pitch_source(&stale, "Pitch Source")
                .unwrap_err()
        );
    }

    /// **开关不是内容**（I-06 / I-07）。
    ///
    /// 只翻 `enabled` 时：`content_hash` 不变、音符一个都没动、规则原样保留。
    /// 这条测试挡的是"关闭来源顺手清空规则"的回归 —— 它会让重开时只能重新猜。
    #[test]
    fn toggling_the_source_is_reversible_and_never_touches_content() {
        let (mut state, clip) = state_with_clip();
        {
            let clip_ref = state.clips.iter_mut().find(|c| c.id == clip).unwrap();
            clip_ref.set_midi_take(MidiTakeData::new_midi_take(
                vec![note(0.0, 1.0, 60.0), note(1.0, 2.0, 64.0)],
                4.0,
                "x".into(),
            ));
        }
        let before = state.midi_take_snapshot(&clip, None).unwrap();
        // 夹具里的音符在通道 0，掩码必须覆盖它（否则派生行本来就是空的）。
        let options = PitchSourceOptions {
            channels: 0xffff,
            flatten: MidiFlattenMode::Lowest,
            fill_gaps: true,
        };
        state
            .set_midi_pitch_source(
                &clip,
                None,
                PitchSourceUpdate {
                    enabled: Some(true),
                    options: Some(options),
                    keep_indices: None,
                    expected_content_hash: None,
                },
            )
            .unwrap();
        let enabled = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(enabled.pitch_source.enabled);
        assert_eq!(enabled.pitch_source.options, options);
        assert_eq!(
            enabled.content_hash, before.content_hash,
            "打开来源不是内容变更"
        );
        assert!(!enabled.pitch_source_notes.is_empty());

        state
            .set_midi_pitch_source(
                &clip,
                None,
                PitchSourceUpdate {
                    enabled: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        let disabled = state.midi_take_snapshot(&clip, None).unwrap();
        assert!(!disabled.pitch_source.enabled);
        assert_eq!(disabled.pitch_source.options, options, "关闭不得丢掉规则");
        assert_eq!(
            disabled.content_hash, before.content_hash,
            "关闭来源不是内容变更"
        );
        assert!(disabled.pitch_source_notes.is_empty());
        assert_eq!(
            disabled.data.notes, before.data.notes,
            "关闭来源不改动任何音符"
        );

        // 再打开：规则仍是同一份，派生行逐字段相同。
        state
            .set_midi_pitch_source(
                &clip,
                None,
                PitchSourceUpdate {
                    enabled: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
        let reopened = state.midi_take_snapshot(&clip, None).unwrap();
        assert_eq!(reopened.pitch_source.options, options);
        assert_eq!(reopened.pitch_source_notes, enabled.pitch_source_notes);
    }

    // ── 取自 MIDI 片段（§3.4 / I707） ──

    /// 造一条「只有音频、没有 MIDI」的人声片段（挂参考之前它就是这种形状）。
    fn state_with_a_vocal_target() -> (TimelineState, String, String) {
        let mut state = TimelineState::default();
        let track = state.tracks[0].id.clone();
        let source = state
            .create_midi_clip(Some(track.clone()), 8.0, 4.0, "Bass".into(), None, None)
            .unwrap();
        let target = state.add_clip(
            Some(track),
            Some("Vocal".into()),
            Some(0.0),
            Some(4.0),
            None,
        );
        (state, target, source)
    }

    fn fill(notes: Vec<MidiNoteEvent>) -> MidiEditPatch {
        MidiEditPatch {
            expected_hash: String::new(),
            ops: vec![MidiEditOp::InsertNotes { notes }],
            ..Default::default()
        }
    }

    #[test]
    fn attach_writes_the_target_take_itself() {
        let (mut state, target, source) = state_with_a_vocal_target();
        state
            .edit_midi_take(&source, None, fill(vec![note(0.0, 1.0, 48.0)]))
            .unwrap();
        let outcome = state
            .attach_midi_pitch_source(&target, &source, None, PitchSourceOptions::default())
            .unwrap();
        assert_eq!(outcome.note_count, 1);
        assert_eq!(outcome.source_name, "Bass");
        let clip = state.clips.iter().find(|c| c.id == target).unwrap();
        let data = clip.midi_take.as_ref().expect("目标 take 必须拿到内容");
        assert_eq!(data.notes.len(), 1, "音符写进目标 take 自己（I707）");
        assert!(data.pitch_source.enabled, "挂上参考就等于打开来源");
        assert!(!data.preview.enabled, "参考不是用来听的");
        assert_eq!(data.name, "参考 · Bass");
        assert_eq!(
            data.pitch_target,
            crate::midi_take::PitchSourceTarget::Clip {
                clip_id: source.clone(),
                take_id: None,
            }
        );
        // 不新建片段 / 轨道 / take。
        assert_eq!(state.clips.len(), 2);
        assert_eq!(clip.takes.len(), 1);
        // 片段的兼容镜像也跟着来源走（时间轴画曲线读它）。
        assert_eq!(clip.midi_note_data.as_ref().map(Vec::len), Some(1));
    }

    #[test]
    fn attach_refuses_a_source_that_is_not_a_midi_take() {
        let (mut state, target, source) = state_with_a_vocal_target();
        // 把源片段的 MIDI 内容清掉：它变成一条「只有音频」的片段。
        if let Some(clip) = state.clips.iter_mut().find(|clip| clip.id == source) {
            clip.clear_midi_take();
        }
        let request = crate::state::AttachPitchSourceRequest {
            clip_id: target,
            source_clip_id: source,
            take_id: None,
            options: None,
        };
        assert_eq!(
            state
                .validate_attach_midi_pitch_source(&request)
                .unwrap_err(),
            "not_a_midi_take"
        );
        assert_eq!(
            state
                .attach_midi_pitch_source(
                    &request.clip_id,
                    &request.source_clip_id,
                    None,
                    PitchSourceOptions::default(),
                )
                .unwrap_err(),
            "not_a_midi_take"
        );
    }

    #[test]
    fn attach_refuses_the_same_clip_and_a_missing_clip() {
        let (state, target, _source) = state_with_a_vocal_target();
        let same = crate::state::AttachPitchSourceRequest {
            clip_id: target.clone(),
            source_clip_id: target.clone(),
            take_id: None,
            options: None,
        };
        assert_eq!(
            state.validate_attach_midi_pitch_source(&same).unwrap_err(),
            "midi_pitch_reference_self"
        );
        let missing = crate::state::AttachPitchSourceRequest {
            clip_id: "nope".into(),
            source_clip_id: "also-nope".into(),
            take_id: None,
            options: None,
        };
        assert!(state
            .validate_attach_midi_pitch_source(&missing)
            .unwrap_err()
            .starts_with("clip_not_found"));
    }

    #[test]
    fn attach_keeps_an_explicit_source_window() {
        let (mut state, target, source) = state_with_a_vocal_target();
        state
            .edit_midi_take(&source, None, fill(vec![note(0.0, 8.0, 48.0)]))
            .unwrap();
        /*
         * 人声片段：**有音频源**、窗口是显式的 1.0 → 3.0（与 MIDI 的 8 秒内容长度无关）。
         *
         * 【为什么必须写在 take 上】`set_midi_take` 只碰 take，随后 `apply_to_clip`
         * 把 take 的窗口投影回片段；只改 `clip` 会被这次投影覆盖 —— 那正是「源窗口
         * 只有一个写入口」的纪律。
         */
        if let Some(clip) = state.clips.iter_mut().find(|clip| clip.id == target) {
            let index = clip.active_take_index();
            if let Some(take) = clip.takes.get_mut(index) {
                take.source_path = Some("E:/virtual/vocal.wav".into());
                take.source_start_sec = 1.0;
                take.source_end_sec = 3.0;
            }
            let active = clip.active_take().clone();
            active.apply_to_clip(clip);
        }
        state
            .attach_midi_pitch_source(&target, &source, None, PitchSourceOptions::default())
            .unwrap();
        let clip = state.clips.iter().find(|c| c.id == target).unwrap();
        assert_eq!(clip.source_start_sec, 1.0);
        assert_eq!(clip.source_end_sec, 3.0, "显式源窗口不得被内容长度覆盖");
        assert_eq!(clip.source_path.as_deref(), Some("E:/virtual/vocal.wav"));
    }

    #[test]
    fn a_dangling_reference_falls_back_to_its_own_notes() {
        let (mut state, target, source) = state_with_a_vocal_target();
        state
            .edit_midi_take(&source, None, fill(vec![note(0.0, 1.0, 48.0)]))
            .unwrap();
        state
            .attach_midi_pitch_source(&target, &source, None, PitchSourceOptions::default())
            .unwrap();
        state.remove_clips(&[source]);
        // 音符是用户看得见、可撤销的内容：删源不该删掉它。
        let clip = state.clips.iter().find(|c| c.id == target).unwrap();
        let data = clip.midi_take.as_ref().unwrap();
        assert_eq!(data.notes.len(), 1);
        assert!(
            data.pitch_reference().is_none(),
            "源片段没了，出处必须回落成自己的音符"
        );
        assert!(data.pitch_source.enabled, "回落不关闭来源");
    }

    #[test]
    fn project_pitch_references_repairs_a_reference_whose_take_disappeared() {
        let (mut state, target, source) = state_with_a_vocal_target();
        state
            .edit_midi_take(&source, None, fill(vec![note(0.0, 1.0, 48.0)]))
            .unwrap();
        let source_take = state
            .clips
            .iter()
            .find(|clip| clip.id == source)
            .unwrap()
            .takes[0]
            .id
            .clone();
        state
            .attach_midi_pitch_source(
                &target,
                &source,
                Some(&source_take),
                PitchSourceOptions::default(),
            )
            .unwrap();
        assert_eq!(state.project_pitch_references(), 0, "出处仍然有效");
        // 把源 take 的 MIDI 内容清掉 ⇒ 出处指向一条不再是 MIDI 的 take。
        if let Some(clip) = state.clips.iter_mut().find(|clip| clip.id == source) {
            clip.clear_midi_take();
        }
        assert_eq!(state.project_pitch_references(), 1);
        let clip = state.clips.iter().find(|c| c.id == target).unwrap();
        assert!(clip.midi_take.as_ref().unwrap().pitch_reference().is_none());
    }
}
/// 设置音高来源的一次**完整请求**。
///
/// 前端只发这一种形状：clipId / takeId / update / keepIndices / expectedContentHash。
/// 独立 App 与插件共用它，避免“前端发 update、后端读 pitchSource”这种
/// ok:true 的空操作再次出现。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct MidiPitchSourceRequest {
    pub clip_id: String,
    pub take_id: Option<String>,
    pub update: PitchSourceUpdate,
    pub keep_indices: Option<Vec<usize>>,
    pub expected_content_hash: Option<String>,
}

impl MidiPitchSourceRequest {
    /// 顶层 keepIndices / expectedContentHash 优先于 update 里的同名字段。
    pub fn into_update(self) -> PitchSourceUpdate {
        let mut update = self.update;
        if self.keep_indices.is_some() {
            update.keep_indices = self.keep_indices;
        }
        if self.expected_content_hash.is_some() {
            update.expected_content_hash = self.expected_content_hash;
        }
        update
    }
}
