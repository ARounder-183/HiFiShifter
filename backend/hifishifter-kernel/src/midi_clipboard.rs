//! 选区 ↔ 系统剪贴板的 SMF 往返。
//!
//! 只做两件纯事：把选区编码成 Standard MIDI File 字节、把字节解析回
//! `MidiTakeData`。剪贴板读写由 `hifishifter_clipboard` 负责，命令层只做搬运。
//!
//! 【为什么时间要归零】粘贴的锚点由用户决定；若把原始绝对时间带进 SMF，
//! 在别的工程/别的片段里粘出来会落在很远的未来。选区复制必须相对起点。

use std::collections::BTreeSet;

use crate::midi_export::build_midi_take_bytes;
use crate::midi_import::parse_midi_bytes;
use crate::midi_take::{
    MidiExpressionEvent, MidiPreviewSettings, MidiTakeData, PitchSourceState, PitchSourceTarget,
};

/// 把选中的音符（与区间内的控制器事件）编码成 SMF 字节。
pub fn selection_to_smf(
    data: &MidiTakeData,
    indices: &[usize],
    fallback_bpm: f64,
) -> Result<Vec<u8>, String> {
    let wanted: BTreeSet<usize> = indices.iter().copied().collect();
    let mut notes = Vec::new();
    for (index, note) in data.notes.iter().enumerate() {
        if wanted.contains(&index) {
            notes.push(*note);
        }
    }
    if notes.is_empty() {
        return Err("midi_selection_empty".into());
    }
    let min_start = notes
        .iter()
        .map(|note| note.start_sec)
        .fold(f64::INFINITY, f64::min);
    let min_start = if min_start.is_finite() {
        min_start
    } else {
        0.0
    };
    for note in &mut notes {
        note.start_sec = (note.start_sec - min_start).max(0.0);
        note.end_sec = (note.end_sec - min_start).max(note.start_sec + 1e-4);
    }
    let max_end = notes.iter().map(|note| note.end_sec).fold(0.0f64, f64::max);
    let expression: Vec<MidiExpressionEvent> = data
        .expression
        .iter()
        .filter(|event| event.time_sec >= min_start && event.time_sec <= min_start + max_end)
        .map(|event| MidiExpressionEvent {
            time_sec: (event.time_sec - min_start).max(0.0),
            kind: event.kind.clone(),
        })
        .collect();
    let take = MidiTakeData {
        pitch_source: PitchSourceState::default(),
        pitch_target: PitchSourceTarget::default(),
        legacy_role: None,
        legacy_pitch_reference: None,
        notes,
        expression,
        length_sec: max_end,
        source_bpm: data.source_bpm,
        ticks_per_beat: data.ticks_per_beat,
        pitch_bend_ranges: data.pitch_bend_ranges,
        tempo_map: Vec::new(),
        time_signatures: Vec::new(),
        key_signatures: Vec::new(),
        name: String::new(),
        source_path: String::new(),
        content_hash: String::new(),
        preview: MidiPreviewSettings::default(),
    };
    build_midi_take_bytes(
        &take,
        if data.source_bpm > 0.0 {
            data.source_bpm
        } else {
            fallback_bpm
        },
    )
}

/// 把剪贴板里的 SMF 字节解析成一条可粘贴的 take 数据。
pub fn parse_smf_to_take(bytes: &[u8], fallback_bpm: f64) -> Result<MidiTakeData, String> {
    let parsed = parse_midi_bytes(bytes, Some(fallback_bpm))?;
    let mut notes = Vec::new();
    let mut expression = Vec::new();
    for track in parsed.track_data {
        notes.extend(track.notes);
        expression.extend(track.expression);
    }
    if notes.is_empty() && expression.is_empty() {
        return Err("midi_smf_empty".into());
    }
    notes.sort_by(|a, b| {
        a.start_sec
            .partial_cmp(&b.start_sec)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.note
                    .partial_cmp(&b.note)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    let length_sec = notes.iter().map(|note| note.end_sec).fold(0.0f64, f64::max);
    let mut take = MidiTakeData {
        pitch_source: PitchSourceState::default(),
        pitch_target: PitchSourceTarget::default(),
        legacy_role: None,
        legacy_pitch_reference: None,
        notes,
        expression,
        length_sec,
        source_bpm: parsed.initial_bpm,
        ticks_per_beat: parsed.ticks_per_beat.round().clamp(1.0, u16::MAX as f64) as u16,
        pitch_bend_ranges: [2.0; 16],
        tempo_map: Vec::new(),
        time_signatures: Vec::new(),
        key_signatures: Vec::new(),
        name: String::new(),
        source_path: String::new(),
        content_hash: String::new(),
        preview: MidiPreviewSettings::default(),
    };
    take.normalize();
    Ok(take)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi_import::MidiNoteEvent;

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
    fn selection_round_trips_through_smf() {
        let mut data = MidiTakeData {
            pitch_source: PitchSourceState::default(),
            pitch_target: PitchSourceTarget::default(),
            legacy_role: None,
            legacy_pitch_reference: None,
            notes: vec![note(2.0, 2.5, 60.0), note(3.0, 3.25, 64.0)],
            expression: Vec::new(),
            length_sec: 4.0,
            source_bpm: 120.0,
            ticks_per_beat: 960,
            pitch_bend_ranges: [2.0; 16],
            tempo_map: Vec::new(),
            time_signatures: Vec::new(),
            key_signatures: Vec::new(),
            name: String::new(),
            source_path: String::new(),
            content_hash: String::new(),
            preview: MidiPreviewSettings::default(),
        };
        data.refresh_hash();
        let bytes = selection_to_smf(&data, &[0, 1], 120.0).expect("encode");
        let parsed = parse_smf_to_take(&bytes, 120.0).expect("decode");
        assert_eq!(parsed.notes.len(), 2);
        // 时间归零：第一枚从 0 开始。
        assert!(parsed.notes[0].start_sec.abs() < 1e-6);
        assert!((parsed.notes[1].start_sec - 1.0).abs() < 0.02);
    }

    #[test]
    fn empty_selection_is_an_error_not_an_empty_file() {
        let data = MidiTakeData {
            pitch_source: PitchSourceState::default(),
            pitch_target: PitchSourceTarget::default(),
            legacy_role: None,
            legacy_pitch_reference: None,
            notes: vec![note(0.0, 1.0, 60.0)],
            expression: Vec::new(),
            length_sec: 1.0,
            source_bpm: 120.0,
            ticks_per_beat: 960,
            pitch_bend_ranges: [2.0; 16],
            tempo_map: Vec::new(),
            time_signatures: Vec::new(),
            key_signatures: Vec::new(),
            name: String::new(),
            source_path: String::new(),
            content_hash: String::new(),
            preview: MidiPreviewSettings::default(),
        };
        assert_eq!(
            selection_to_smf(&data, &[], 120.0).unwrap_err(),
            "midi_selection_empty"
        );
    }
}
