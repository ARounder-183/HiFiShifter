//! MIDI Take 的**编辑原语**。
//!
//! 这一层只做纯函数：输入一份 [`MidiTakeData`]、一个 [`MidiEditPatch`]，输出
//! 一份新的 [`MidiTakeData`]。它不碰时间线、不碰宿主、不碰撤销栈 —— 因此独立
//! App 与 ARA 插件可以共用同一套音符编辑语义（插入 / 删除 / 更新 / 替换 /
//! 量化 / 移调 / 连奏），而“一次手势 = 一次历史”由命令层负责。
//!
//! ## 为什么用 patch 而不是“整份数据写回”
//!
//! 编辑器打开期间宿主或另一扇窗口可能已经改过这份 MIDI。整份写回会静默覆盖
//! 那些改动；patch 携带 `expected_hash`，应用前校验内容哈希，冲突时明确失败
//! （`midi_take_conflict`），调用方刷新后再让用户重做。
//!
//! ## 索引语义
//!
//! `RemoveNotes` / `UpdateNotes` 的下标相对于 **expected_hash 对应的已排序快照**
//! （[`MidiTakeData::normalize`] 之后的顺序）。一次 patch 里所有下标都按同一份
//! 快照解释，不随前一个操作改变 —— 这正是前端拖拽多个音符时最不容易出错的口径。

use crate::midi_import::MidiNoteEvent;
use crate::midi_take::{MidiExpressionEvent, MidiTakeData};
use serde::{Deserialize, Serialize};

/// 一次编辑的**语义种类**：只用于撤销历史的名字，不参与编辑本身。
///
/// ## 为什么由前端给
///
/// “这一步是量化还是移调”只有发起命令的那一层知道：patch 里的 op 都是
/// `ReplaceNotes`，量化、移调、连奏、力度、表情在数据形状上**一模一样**。
/// 后端无法从 op 反推语义，也不该猜 —— 猜错的代价是撤销列表里出现错误的操作名。
///
/// ## 为什么 `Option`
///
/// 老前端（以及内核自己的测试）不带这个字段。缺省 = 未标注，命令层按
/// `EditMidiNotes` 记账 —— 与加入这个字段之前的行为完全一致，因此这是一个
/// **向后兼容**的加法，不需要迁移历史记录。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MidiEditStep {
    /// 画 / 删 / 拖音符（未标注时的默认种类）。
    Notes,
    /// 改力度。
    Velocity,
    /// 改表情（CC）曲线。
    Expression,
    /// 变换类：移调、连奏、人性化、时值伸缩、和弦印章。
    Transform,
    /// 量化。
    Quantize,
    /// 把 take 标成 / 取消人声音高线来源。
    PitchSource,
}

impl MidiEditStep {
    /// 语言无关的历史 key 后缀（前端按 `history_op_<key>` 本地化）。
    pub fn history_key(self) -> &'static str {
        match self {
            MidiEditStep::Notes => "edit_midi_notes",
            MidiEditStep::Velocity => "edit_midi_velocity",
            MidiEditStep::Expression => "edit_midi_expression",
            MidiEditStep::Transform => "edit_midi_transform",
            MidiEditStep::Quantize => "edit_midi_quantize",
            MidiEditStep::PitchSource => "edit_midi_pitch_source",
        }
    }
}

/// 一次编辑提交。
///
/// 【为什么 derive `Default`】测试里构造"只关心 ops 的那一份"时写
/// `MidiEditPatch { expected_hash, ops, ..Default::default() }` —— 之后再给这个
/// 结构体加字段（比如这里的 `step`），六个测试构造点不用各改一遍。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MidiEditPatch {
    /// 提交者看到的内容哈希。空串 = 不校验（仅限内部/测试调用）。
    #[serde(default)]
    pub expected_hash: String,
    #[serde(default)]
    pub ops: Vec<MidiEditOp>,
    /// 这一步的种类；缺省 = 未标注（命令层按 `EditMidiNotes` 记账）。
    ///
    /// 序列化时省略 —— 这样"没有种类"的 patch 与加字段之前**逐字节相同**，
    /// 任何做快照比对的地方都不会因为多出一个 `null` 而失败。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<MidiEditStep>,
}

/// 一条编辑操作。
///
/// 【字段名契约】变体名是 `snake_case`，变体内的字段名是 `camelCase` —— 这两个
/// 名字空间由 serde 的两个**不同**属性控制：`rename_all` 只作用于**变体名**，
/// 字段名要靠 `rename_all_fields`。少写后者时，只有字段名含下划线的变体
/// （当前是 `SetLength { length_sec }`）会拒绝前端发来的 `lengthSec`，而错误
/// 发生在反序列化阶段、被命令层包装成 `invalid_patch`，看起来像"什么都没发生"。
/// 这条契约由 `tests/midi_edit_op_json.rs` 逐变体钉住，改字段名必须同时改那个测试。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(
    tag = "type",
    rename_all = "snake_case",
    rename_all_fields = "camelCase"
)]
pub enum MidiEditOp {
    /// 追加音符（不改变已有音符）。
    InsertNotes { notes: Vec<MidiNoteEvent> },
    /// 按下标删除音符。
    RemoveNotes { indices: Vec<usize> },
    /// 按下标替换音符的完整字段。
    UpdateNotes { updates: Vec<MidiNoteUpdate> },
    /// 整表替换。与其它音符操作互斥。
    ReplaceNotes { notes: Vec<MidiNoteEvent> },
    /// 整表替换表情/控制事件。
    SetExpression {
        expression: Vec<MidiExpressionEvent>,
    },
    /// 显式设置 **take 的内容长度**（源域秒）。
    ///
    /// 这是「内容长度」唯一的写入口。它写的是 `MidiTakeData.length_sec` ——
    /// **不是** `clip.length_sec`：内容长度是内容事实（循环周期 / 内容总长），
    /// 片段长度是放置事实（时间轴上的矩形宽度）。改内容长度不移动片段边界，
    /// 改片段长度也不改内容长度；两者只在 Loop 播放窗口里通过
    /// `clip_playback_window_sec` 发生关系。
    ///
    /// 【为什么低于内容末端会被抬高】`MidiTakeData::normalize` 把内容长度收敛到
    /// `max(显式内容长度, 最后一个音符末端)`。允许更短会造出「内容长度 4 秒、
    /// 却有一个 12 秒的音符」的 take：Loop 周期 4 秒，12 秒的音符永远落在循环外，
    /// 试听里听不到，而画布上它明明在。
    ///
    /// 【两个键名都收】`rename_all_fields` 让序列化只发 `lengthSec`；`alias`
    /// 让旧调用方（插件、脚本、缓存的补丁）继续能发 `length_sec`。
    SetLength {
        #[serde(alias = "length_sec")]
        length_sec: f64,
    },
    /// 设置内容名称。
    SetName { name: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MidiNoteUpdate {
    pub index: usize,
    pub note: MidiNoteEvent,
}

/// 量化目标。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantizeTarget {
    Start,
    End,
    Both,
}

/// 连奏模式。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LegatoMode {
    /// 终点延伸到下一个音符的起点，不留重叠。
    NextNote,
    /// 终点延伸到下一个音符的起点并叠加固定重叠。
    NextNoteOverlap { overlap_sec: f64 },
    /// 每个音符改成固定长度。
    FixedLength { length_sec: f64 },
}

const MAX_NOTES: usize = 1_000_000;
const MAX_OPS: usize = 100_000;

/// 校验 patch 的形状与规模。失败时不修改任何数据。
pub fn validate_patch(patch: &MidiEditPatch) -> Result<(), String> {
    if patch.expected_hash.len() > 256 {
        return Err("invalid_patch: expected_hash too long".into());
    }
    if patch.ops.len() > MAX_OPS {
        return Err("invalid_patch: too many operations".into());
    }
    let mut total_notes = 0usize;
    let mut replace_count = 0usize;
    for op in &patch.ops {
        match op {
            MidiEditOp::InsertNotes { notes } | MidiEditOp::ReplaceNotes { notes } => {
                total_notes = total_notes.saturating_add(notes.len());
                if matches!(op, MidiEditOp::ReplaceNotes { .. }) {
                    replace_count += 1;
                }
                for note in notes {
                    validate_note(note)?;
                }
            }
            MidiEditOp::UpdateNotes { updates } => {
                total_notes = total_notes.saturating_add(updates.len());
                for update in updates {
                    validate_note(&update.note)?;
                }
            }
            MidiEditOp::RemoveNotes { indices } => {
                total_notes = total_notes.saturating_add(indices.len());
            }
            MidiEditOp::SetExpression { expression } => {
                if expression.len() > MAX_NOTES {
                    return Err("invalid_patch: too many expression events".into());
                }
                for event in expression {
                    if !event.time_sec.is_finite() || event.time_sec < 0.0 {
                        return Err("invalid_patch: expression event time".into());
                    }
                }
            }
            MidiEditOp::SetLength { length_sec } => {
                if !length_sec.is_finite() || *length_sec < 0.0 {
                    return Err("invalid_patch: length_sec".into());
                }
            }
            MidiEditOp::SetName { name } => {
                if name.len() > 512 {
                    return Err("invalid_patch: name too long".into());
                }
            }
        }
    }
    if total_notes > MAX_NOTES {
        return Err("invalid_patch: note budget exceeded".into());
    }
    if replace_count > 1 {
        return Err("invalid_patch: replace_notes appears more than once".into());
    }
    Ok(())
}

fn validate_note(note: &MidiNoteEvent) -> Result<(), String> {
    if !note.start_sec.is_finite()
        || !note.end_sec.is_finite()
        || note.start_sec < 0.0
        || note.end_sec <= note.start_sec
    {
        return Err("invalid_patch: note time".into());
    }
    if !note.note.is_finite() || !(0.0..=127.0).contains(&note.note) {
        return Err("invalid_patch: note pitch".into());
    }
    if note.channel >= 16 || note.velocity > 127 || note.release_velocity > 127 {
        return Err("invalid_patch: note fields".into());
    }
    Ok(())
}

/// 应用一次 patch。
///
/// 顺序：校验 patch → 校验内容哈希 → 归一化输入 → 按下标读取原始快照 →
/// 应用操作 → 归一化输出 → 重算内容哈希。任何一步失败都不返回部分结果。
pub fn apply_patch(data: &MidiTakeData, patch: &MidiEditPatch) -> Result<MidiTakeData, String> {
    validate_patch(patch)?;

    let mut base = data.clone();
    base.normalize();
    if base.content_hash.is_empty() {
        base.refresh_hash();
    }
    if !patch.expected_hash.is_empty() && base.content_hash != patch.expected_hash {
        return Err("midi_take_conflict".into());
    }

    let original = base.notes.clone();
    let mut remove: Vec<usize> = Vec::new();
    let mut updates: Vec<MidiNoteUpdate> = Vec::new();
    let mut inserts: Vec<MidiNoteEvent> = Vec::new();
    let mut replacement: Option<Vec<MidiNoteEvent>> = None;
    let mut expression: Option<Vec<MidiExpressionEvent>> = None;
    let mut length: Option<f64> = None;
    let mut name: Option<String> = None;

    for op in &patch.ops {
        match op {
            MidiEditOp::InsertNotes { notes } => inserts.extend(notes.iter().copied()),
            MidiEditOp::RemoveNotes { indices } => remove.extend(indices.iter().copied()),
            MidiEditOp::UpdateNotes { updates: list } => updates.extend(list.iter().cloned()),
            MidiEditOp::ReplaceNotes { notes } => replacement = Some(notes.clone()),
            MidiEditOp::SetExpression { expression: events } => expression = Some(events.clone()),
            MidiEditOp::SetLength { length_sec } => length = Some(*length_sec),
            MidiEditOp::SetName { name: value } => name = Some(value.clone()),
        }
    }

    let has_note_mutation = !remove.is_empty() || !updates.is_empty() || !inserts.is_empty();
    if replacement.is_some() && has_note_mutation {
        return Err("invalid_patch: replace_notes is exclusive".into());
    }

    let mut next = base.clone();
    if let Some(notes) = replacement {
        next.notes = notes;
    } else {
        let mut removed = vec![false; original.len()];
        for index in remove {
            if index >= original.len() {
                return Err(format!("invalid_patch: note index {index} out of range"));
            }
            removed[index] = true;
        }
        let mut replaced: Vec<Option<MidiNoteEvent>> = vec![None; original.len()];
        for update in updates {
            if update.index >= original.len() {
                return Err(format!(
                    "invalid_patch: note index {} out of range",
                    update.index
                ));
            }
            replaced[update.index] = Some(update.note);
        }
        let mut notes = Vec::with_capacity(original.len() + inserts.len());
        for (index, note) in original.iter().enumerate() {
            if removed[index] {
                continue;
            }
            notes.push(replaced[index].unwrap_or(*note));
        }
        notes.extend(inserts);
        next.notes = notes;
    }

    if let Some(events) = expression {
        next.expression = events;
    }
    if let Some(value) = length {
        next.length_sec = value;
    }
    if let Some(value) = name {
        next.name = value;
    }

    next.normalize();
    next.refresh_hash();
    Ok(next)
}

/// 量化音符。`selection` 为 `None` 时作用于全部音符。
pub fn quantize_notes(
    data: &MidiTakeData,
    grid_sec: f64,
    target: QuantizeTarget,
    strength: f64,
    selection: Option<&[usize]>,
) -> Result<Vec<MidiNoteEvent>, String> {
    if !grid_sec.is_finite() || grid_sec <= 1e-9 {
        return Err("invalid_quantize_grid".into());
    }
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err("invalid_quantize_strength".into());
    }
    let mut notes = data.notes.clone();
    let selected = selection_set(selection, notes.len())?;
    let quantize = |value: f64| (value / grid_sec).round() * grid_sec;
    for index in selected {
        let note = &mut notes[index];
        let old_start = note.start_sec;
        let old_end = note.end_sec;
        if matches!(target, QuantizeTarget::Start | QuantizeTarget::Both) {
            let q = quantize(old_start);
            note.start_sec = old_start + (q - old_start) * strength;
        }
        if matches!(target, QuantizeTarget::End | QuantizeTarget::Both) {
            let q = quantize(old_end);
            note.end_sec = old_end + (q - old_end) * strength;
        }
        if note.end_sec <= note.start_sec + 1e-6 {
            if target == QuantizeTarget::End {
                note.end_sec = note.start_sec + 1e-6;
            } else {
                note.start_sec = (note.end_sec - 1e-6).max(0.0);
            }
        }
    }
    notes.sort_by(note_order);
    Ok(notes)
}

/// 半音移调。越界时整笔拒绝（而不是逐个 clamp —— 那会把旋律压成平线）。
pub fn transpose_notes(
    data: &MidiTakeData,
    semitones: i32,
    selection: Option<&[usize]>,
) -> Result<Vec<MidiNoteEvent>, String> {
    let mut notes = data.notes.clone();
    let selected = selection_set(selection, notes.len())?;
    for &index in &selected {
        let note = &mut notes[index];
        let value = note.note + semitones as f32;
        if !(0.0..=127.0).contains(&value) {
            return Err("transpose_out_of_range".into());
        }
        note.note = value;
    }
    notes.sort_by(note_order);
    Ok(notes)
}

/// 按音阶度数移调。`scale_notes` 是半音集合（0..11）。
pub fn transpose_notes_by_scale(
    data: &MidiTakeData,
    steps: i32,
    scale_notes: &[u8],
    selection: Option<&[usize]>,
) -> Result<Vec<MidiNoteEvent>, String> {
    let mut notes = data.notes.clone();
    let selected = selection_set(selection, notes.len())?;
    for &index in &selected {
        let note = &mut notes[index];
        let value = crate::pitch_editing::transpose_midi_by_scale_steps(
            note.note as f64,
            steps as f64,
            scale_notes,
        );
        if !(value.is_finite() && (0.0..=127.0).contains(&value)) {
            return Err("transpose_out_of_range".into());
        }
        note.note = value as f32;
    }
    notes.sort_by(note_order);
    Ok(notes)
}

/// 连奏。`selection` 只处理选中音符；未选中的音符作为“下一个音符”的参照。
pub fn legato_notes(
    data: &MidiTakeData,
    mode: LegatoMode,
    selection: Option<&[usize]>,
) -> Result<Vec<MidiNoteEvent>, String> {
    let mut notes = data.notes.clone();
    let selected = selection_set(selection, notes.len())?;
    let mut next_starts: Vec<f64> = notes.iter().map(|note| note.start_sec).collect();
    next_starts.sort_by(f64::total_cmp);
    for &index in &selected {
        let start = notes[index].start_sec;
        match mode {
            LegatoMode::NextNote | LegatoMode::NextNoteOverlap { .. } => {
                let next = next_starts
                    .iter()
                    .copied()
                    .find(|candidate| *candidate > start + 1e-9);
                let Some(next) = next else {
                    continue;
                };
                let overlap = match mode {
                    LegatoMode::NextNoteOverlap { overlap_sec } => {
                        if !overlap_sec.is_finite() || overlap_sec < 0.0 {
                            return Err("invalid_legato_overlap".into());
                        }
                        overlap_sec
                    }
                    _ => 0.0,
                };
                notes[index].end_sec = (next + overlap).max(start + 1e-6);
            }
            LegatoMode::FixedLength { length_sec } => {
                if !length_sec.is_finite() || length_sec <= 0.0 {
                    return Err("invalid_legato_length".into());
                }
                notes[index].end_sec = start + length_sec;
            }
        }
    }
    notes.sort_by(note_order);
    Ok(notes)
}

fn selection_set(selection: Option<&[usize]>, len: usize) -> Result<Vec<usize>, String> {
    match selection {
        None => Ok((0..len).collect()),
        Some(indices) => {
            let mut out = Vec::with_capacity(indices.len());
            for &index in indices {
                if index >= len {
                    return Err(format!("invalid_selection: index {index} out of range"));
                }
                if !out.contains(&index) {
                    out.push(index);
                }
            }
            Ok(out)
        }
    }
}

fn note_order(a: &MidiNoteEvent, b: &MidiNoteEvent) -> std::cmp::Ordering {
    a.start_sec
        .total_cmp(&b.start_sec)
        .then_with(|| a.note.total_cmp(&b.note))
        .then_with(|| a.channel.cmp(&b.channel))
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn data(notes: Vec<MidiNoteEvent>) -> MidiTakeData {
        MidiTakeData::new_midi_take(notes, 4.0, "test".into())
    }

    fn patch(ops: Vec<MidiEditOp>) -> MidiEditPatch {
        MidiEditPatch {
            expected_hash: String::new(),
            ops,
            step: None,
        }
    }

    // ── 种类字段 ──

    #[test]
    fn patch_step_round_trips_through_json() {
        let patch: MidiEditPatch =
            serde_json::from_str(r#"{"expectedHash":"","ops":[],"step":"quantize"}"#).unwrap();
        assert_eq!(patch.step, Some(MidiEditStep::Quantize));
    }

    #[test]
    fn a_patch_without_step_still_deserializes() {
        // 老前端 / 内核测试不带这个字段 —— 必须仍然能解析，否则这是一次破坏性变更。
        let patch: MidiEditPatch = serde_json::from_str(r#"{"expectedHash":"","ops":[]}"#).unwrap();
        assert_eq!(patch.step, None);
    }

    #[test]
    fn a_patch_without_step_serializes_without_the_field() {
        // 省略而不是 `null`：让"未标注"的 patch 与加字段之前逐字节相同。
        let json = serde_json::to_string(&patch(Vec::new())).unwrap();
        assert!(!json.contains("step"), "{json}");
    }

    #[test]
    fn every_step_maps_to_its_own_history_key() {
        let steps = [
            MidiEditStep::Notes,
            MidiEditStep::Velocity,
            MidiEditStep::Expression,
            MidiEditStep::Transform,
            MidiEditStep::Quantize,
            MidiEditStep::PitchSource,
        ];
        let mut keys: Vec<&str> = steps.iter().map(|step| step.history_key()).collect();
        let total = keys.len();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), total, "两个种类共用了同一个历史 key");
        // 与旧的兜底 key 区分开：`edit_midi` 只属于历史记录里已有的步骤。
        assert!(!keys.contains(&"edit_midi"));
    }

    #[test]
    fn unknown_step_names_are_rejected() {
        // 拼错种类名必须响亮地失败，而不是静默当成 Notes。
        let parsed: Result<MidiEditPatch, _> =
            serde_json::from_str(r#"{"expectedHash":"","ops":[],"step":"qantize"}"#);
        assert!(parsed.is_err());
    }

    #[test]
    fn insert_and_remove_are_applied_against_the_original_snapshot() {
        let base = data(vec![note(0.0, 1.0, 60.0), note(2.0, 3.0, 62.0)]);
        let next = apply_patch(
            &base,
            &patch(vec![
                MidiEditOp::RemoveNotes { indices: vec![0] },
                MidiEditOp::InsertNotes {
                    notes: vec![note(4.0, 5.0, 64.0)],
                },
            ]),
        )
        .unwrap();
        assert_eq!(next.notes.len(), 2);
        assert_eq!(next.notes[0].note, 62.0);
        assert_eq!(next.notes[1].note, 64.0);
    }

    #[test]
    fn update_uses_full_note_replacement() {
        let base = data(vec![note(0.0, 1.0, 60.0)]);
        let mut updated = note(0.5, 1.5, 67.0);
        updated.velocity = 42;
        let next = apply_patch(
            &base,
            &patch(vec![MidiEditOp::UpdateNotes {
                updates: vec![MidiNoteUpdate {
                    index: 0,
                    note: updated,
                }],
            }]),
        )
        .unwrap();
        assert_eq!(next.notes[0].note, 67.0);
        assert_eq!(next.notes[0].velocity, 42);
    }

    #[test]
    fn replace_notes_is_exclusive() {
        let base = data(vec![note(0.0, 1.0, 60.0)]);
        let error = apply_patch(
            &base,
            &patch(vec![
                MidiEditOp::ReplaceNotes {
                    notes: vec![note(0.0, 1.0, 62.0)],
                },
                MidiEditOp::RemoveNotes { indices: vec![0] },
            ]),
        )
        .unwrap_err();
        assert_eq!(error, "invalid_patch: replace_notes is exclusive");
    }

    #[test]
    fn hash_conflict_is_reported() {
        let base = data(vec![note(0.0, 1.0, 60.0)]);
        let mut wrong = patch(vec![MidiEditOp::SetLength { length_sec: 8.0 }]);
        wrong.expected_hash = "not-the-hash".into();
        assert_eq!(
            apply_patch(&base, &wrong).unwrap_err(),
            "midi_take_conflict"
        );
    }

    #[test]
    fn out_of_range_index_is_rejected_without_mutation() {
        let base = data(vec![note(0.0, 1.0, 60.0)]);
        let error = apply_patch(
            &base,
            &patch(vec![MidiEditOp::RemoveNotes { indices: vec![3] }]),
        )
        .unwrap_err();
        assert!(error.contains("out of range"));
    }

    /// 内容长度 = max(显式内容长度, 内容末端)：收短到内容末端之下会被抬回来。
    ///
    /// 【为什么不允许更短】更短的内容长度 = 更短的循环周期。一个 3 秒的音符落在
    /// 1 秒的循环里，就永远只能听到第一秒，剩下的两秒在画布上却还在 ——
    /// 「看不见的截断」比「不能收得更短」糟糕得多。
    #[test]
    fn set_length_below_the_content_end_is_raised_to_the_content_end() {
        let base = data(vec![note(0.0, 3.0, 60.0)]);
        let next = apply_patch(
            &base,
            &patch(vec![MidiEditOp::SetLength { length_sec: 1.0 }]),
        )
        .unwrap();
        assert_eq!(next.length_sec, 3.0);
    }

    /// 内容长度可以比内容更长（尾部静音 / 循环留白），而且这是唯一能变长的路径。
    #[test]
    fn set_length_above_the_content_end_is_kept() {
        let base = data(vec![note(0.0, 3.0, 60.0)]);
        let next = apply_patch(
            &base,
            &patch(vec![MidiEditOp::SetLength { length_sec: 8.0 }]),
        )
        .unwrap();
        assert_eq!(next.length_sec, 8.0);
        assert_eq!(next.notes.len(), 1);
    }

    /// 写入一个更远的音符会把内容长度一起抬起来（同一次 patch，无需第二次调用）。
    #[test]
    fn inserting_a_far_note_raises_the_length() {
        let base = data(vec![note(0.0, 1.0, 60.0)]);
        let before = base.length_sec;
        assert!(before < 11.0, "夹具的内容长度必须短于新音符末端");
        let next = apply_patch(
            &base,
            &patch(vec![MidiEditOp::InsertNotes {
                notes: vec![note(9.0, 11.0, 64.0)],
            }]),
        )
        .unwrap();
        assert_eq!(next.length_sec, 11.0);
    }

    #[test]
    fn quantize_start_end_and_strength() {
        let base = data(vec![note(0.12, 0.58, 60.0)]);
        let notes = quantize_notes(&base, 0.25, QuantizeTarget::Both, 1.0, None).unwrap();
        assert!((notes[0].start_sec - 0.0).abs() < 1e-9);
        assert!((notes[0].end_sec - 0.5).abs() < 1e-9);
        let half = quantize_notes(&base, 0.25, QuantizeTarget::Start, 0.5, None).unwrap();
        assert!((half[0].start_sec - 0.06).abs() < 1e-9);
    }

    #[test]
    fn transpose_rejects_out_of_range() {
        let base = data(vec![note(0.0, 1.0, 120.0)]);
        assert_eq!(
            transpose_notes(&base, 12, None).unwrap_err(),
            "transpose_out_of_range"
        );
    }

    #[test]
    fn legato_extends_to_next_start() {
        let base = data(vec![note(0.0, 0.2, 60.0), note(1.0, 1.5, 62.0)]);
        let notes = legato_notes(&base, LegatoMode::NextNote, Some(&[0])).unwrap();
        assert!((notes[0].end_sec - 1.0).abs() < 1e-9);
        assert!((notes[1].end_sec - 1.5).abs() < 1e-9);
    }
}
