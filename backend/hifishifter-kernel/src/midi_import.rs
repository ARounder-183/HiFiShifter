// MIDI 文件解析模块。
//
// 使用 midly crate 解析标准 MIDI 文件（.mid / .midi），
// 提取轨道信息和音符事件，用于导入到 pitch_edit。
//
// 弯音轮支持（per MIDI 1.0 Specification）：
// - Pitch Bend Change (EnH): 14-bit 分辨率，中心 8192 / 00H 40H，范围 0-16383
// - Pitch Bend Sensitivity: RPN 00 00，默认 ±2 半音，可通过 CC 101/100 → CC 6/38 调整
// - 弯音轮偏移在解析时直接烘焙到音符音高中：弯音轮事件会即时切分当前正在发声的音符，
//   使每段音符携带正确的弯音轮偏移后的音高值，无需额外参数存储。

use std::fs;
use std::path::Path;

use midly::{MetaMessage, MidiMessage, Smf, TrackEventKind};
use serde::{Deserialize, Serialize};

/// 单个 MIDI 轨道的摘要信息
#[derive(Debug, Clone, serde::Serialize)]
pub struct MidiTrackInfo {
    /// 轨道索引（从 0 开始）
    pub index: usize,
    /// 轨道名称（从 Meta 事件中提取，可能为空）
    pub name: String,
    /// 该轨道中的音符数量
    pub note_count: usize,
    /// 最低音高 (MIDI note number)
    pub min_note: u8,
    /// 最高音高 (MIDI note number)
    pub max_note: u8,
    pub channel_mask: u16,
    pub has_pitch_bend: bool,
    pub has_cc: bool,
    pub has_sysex: bool,
    pub program: Option<u8>,
    pub length_sec: f64,
    pub tempo_event_count: usize,
    pub time_signature_count: usize,
    pub key_signature_count: usize,
}

/// 单个音符事件
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MidiNoteEvent {
    /// 起始时间（秒）
    #[serde(alias = "startSec")]
    pub start_sec: f64,
    /// 结束时间（秒）
    #[serde(alias = "endSec")]
    pub end_sec: f64,
    /// MIDI note number (0.0-127.0)，已包含弯音轮偏移
    pub note: f32,
    /// 力度 (0-127)
    #[serde(alias = "velocity")]
    pub velocity: u8,
    /// MIDI 通道 (0-15)
    #[serde(alias = "channel")]
    pub channel: u8,
    /// 音符是否静音（宿主/文件里的 mute 标记）。
    #[serde(default)]
    pub muted: bool,
    /// Note Off 力度；文件没有时为 0。
    #[serde(default)]
    pub release_velocity: u8,
}

/// MIDI 文件解析结果
pub struct MidiParseResult {
    pub tracks: Vec<MidiTrackInfo>,
    /// 每个轨道的音符事件列表（旧音高路径：弯音已烘焙、复调已切分）
    pub track_notes: Vec<Vec<MidiNoteEvent>>,
    /// 每个轨道的完整 MIDI Take 数据（新路径：名义音高 + 表情/控制事件）
    pub track_data: Vec<crate::midi_take::MidiTakeData>,
    /// MIDI 初始 BPM（第一个 Tempo 事件的 BPM，或回退默认值）
    pub initial_bpm: f64,
    /// MIDI 文件是否包含实际的 Tempo 事件（非回退值）
    pub has_tempo: bool,
    /// 全局 Tempo 事件：(abs_tick, 微秒/拍)。
    pub tempo_events: Vec<(u64, f64)>,
    /// 全局拍号事件：(abs_tick, 分子, 分母)。
    pub time_signature_events: Vec<(u64, u32, u32)>,
    /// 全局音阶（调号）事件：(abs_tick, 升降号数 -7..=7)。
    pub key_signature_events: Vec<(u64, i8, bool)>,
    /// 每四分音符 tick 数（SMTPE 时为每秒 tick 数）。
    pub ticks_per_beat: f64,
    pub is_smpte: bool,
}

/// 将弯音轮原始值和弯音灵敏度转换为半音偏移量。
#[inline]
fn raw_pb_to_semitones(raw: i16, range_semitones: f32) -> f32 {
    (raw as f32 - 8192.0) / 8192.0 * range_semitones
}

/// 在弯音轮事件发生时，切分当前通道上所有正在发声的音符。
///
/// 对于每个在该通道上正在发声的音符，关闭当前段（用旧的弯音轮偏移写入音高），
/// 并立即以当前时间开启新段。这样弯音轮的连续变化被正确地反映到音符数据中。
fn split_active_notes_on_channel(
    active_notes: &mut [Option<(f64, u8, u8)>; 128],
    notes: &mut Vec<MidiNoteEvent>,
    channel: u8,
    split_time_sec: f64,
    channel_pb: &[i16; 16],
    channel_bend_range: &[f32; 16],
) {
    for note_idx in 0..128u8 {
        if let Some((start_sec, velocity, note_ch)) = active_notes[note_idx as usize] {
            if note_ch == channel && start_sec < split_time_sec {
                let pb_semitones = raw_pb_to_semitones(
                    channel_pb[channel as usize],
                    channel_bend_range[channel as usize],
                );
                let adjusted_note = (note_idx as f32 + pb_semitones).clamp(0.0, 127.0);
                notes.push(MidiNoteEvent {
                    start_sec,
                    end_sec: split_time_sec,
                    note: adjusted_note,
                    velocity,
                    channel: note_ch,
                    muted: false,
                    release_velocity: 0,
                });
                // 开启新段（从当前时间继续）
                active_notes[note_idx as usize] = Some((split_time_sec, velocity, note_ch));
            }
        }
    }
}

/// 解析 MIDI 文件，返回轨道信息和音符事件。
///
/// `fallback_bpm`：当 MIDI 文件不包含 Tempo 事件时，使用此值作为
/// 默认 BPM。传 `None` 则沿用 120 BPM 默认值。
pub fn parse_midi_file(path: &Path, fallback_bpm: Option<f64>) -> Result<MidiParseResult, String> {
    let data = fs::read(path).map_err(|e| format!("io_error: {}", e))?;
    parse_midi_data(&data, fallback_bpm)
}

/// 从字节数据解析 MIDI，返回轨道信息和音符事件。
///
/// `fallback_bpm`：当 MIDI 数据本身不包含 Tempo 事件时，使用此值作为
/// 默认 BPM（而非硬编码 120）。传 `None` 则沿用 120 BPM 默认值。
pub fn parse_midi_bytes(data: &[u8], fallback_bpm: Option<f64>) -> Result<MidiParseResult, String> {
    parse_midi_data(data, fallback_bpm)
}

fn parse_midi_data(data: &[u8], fallback_bpm: Option<f64>) -> Result<MidiParseResult, String> {
    const MAX_MIDI_BYTES: usize = 64 * 1024 * 1024;
    const MAX_TRACKS: usize = 256;
    const MAX_EVENTS: usize = 1_000_000;
    const MAX_NOTES_PER_TRACK: usize = 200_000;
    if data.len() > MAX_MIDI_BYTES {
        return Err("midi_too_large".to_string());
    }
    let smf = Smf::parse(data).map_err(|e| format!("midi_parse_error: {}", e))?;
    if smf.tracks.len() > MAX_TRACKS {
        return Err("midi_track_budget_exceeded".to_string());
    }
    let event_count: usize = smf.tracks.iter().map(|track| track.len()).sum();
    if event_count > MAX_EVENTS {
        return Err("midi_event_budget_exceeded".to_string());
    }

    // 解析 tempo map（用于将 tick 转换为秒）
    let ticks_per_beat = match smf.header.timing {
        midly::Timing::Metrical(tpb) => tpb.as_int() as f64,
        midly::Timing::Timecode(fps, sub) => {
            let fps_val = match fps.as_int() {
                24 => 24.0,
                25 => 25.0,
                29 => 29.97,
                30 => 30.0,
                other => other as f64,
            };
            fps_val * sub as f64
        }
    };

    // 收集全局 tempo 事件
    let mut tempo_events: Vec<(u64, f64)> = Vec::new(); // (abs_tick, microseconds_per_beat)
    for track in &smf.tracks {
        let mut abs_tick: u64 = 0;
        for event in track {
            abs_tick += event.delta.as_int() as u64;
            if let TrackEventKind::Meta(MetaMessage::Tempo(tempo)) = event.kind {
                tempo_events.push((abs_tick, tempo.as_int() as f64));
            }
        }
    }

    // 收集全局拍号事件（FF 58 04 nn dd cc bb）。
    // 注意：MIDI 规格中 dd 是“2 的指数”（2^dd = 以几分音符为一拍），
    // 例：dd=2 → 四分音符（分母 4）。midly 的 TimeSignature 第二个字段
    // 就是原始指数字节，需要转换成实际分母值。
    let mut time_signature_events: Vec<(u64, u32, u32)> = Vec::new();
    // 收集全局音阶/调号事件（FF 59 02 sf mi）
    let mut key_signature_events: Vec<(u64, i8, bool)> = Vec::new();
    for track in &smf.tracks {
        let mut abs_tick: u64 = 0;
        for event in track {
            abs_tick += event.delta.as_int() as u64;
            match event.kind {
                TrackEventKind::Meta(MetaMessage::TimeSignature(num, den_pow2, _cc, _bb)) => {
                    let denominator = (2u32)
                        .checked_pow(den_pow2 as u32)
                        .filter(|d| matches!(d, 1 | 2 | 4 | 8 | 16 | 32))
                        .unwrap_or(4);
                    time_signature_events.push((abs_tick, num as u32, denominator));
                }
                TrackEventKind::Meta(MetaMessage::KeySignature(sf, mi)) => {
                    key_signature_events.push((abs_tick, sf, mi));
                }
                _ => {}
            }
        }
    }
    time_signature_events.sort_by_key(|&(tick, _, _)| tick);
    key_signature_events.sort_by_key(|&(tick, _, _)| tick);

    let has_tempo = !tempo_events.is_empty();

    // 如果没有 tempo 事件，使用 fallback_bpm 或默认 120 BPM
    if !has_tempo {
        let us_per_beat = match fallback_bpm {
            Some(bpm) if bpm > 0.0 && bpm.is_finite() => 60_000_000.0 / bpm,
            _ => 500_000.0, // 120 BPM
        };
        tempo_events.push((0, us_per_beat));
    }
    tempo_events.sort_by_key(|&(tick, _)| tick);

    // 提取初始 BPM
    let initial_bpm = {
        let first_us = tempo_events.first().map(|&(_, us)| us).unwrap_or(500_000.0);
        if first_us > 0.0 && first_us.is_finite() {
            60_000_000.0 / first_us
        } else {
            120.0
        }
    };

    let is_smpte = matches!(smf.header.timing, midly::Timing::Timecode(_, _));

    let track_count = smf.tracks.len();
    let mut all_tracks = Vec::with_capacity(track_count);
    let mut all_track_notes = Vec::with_capacity(track_count);

    for (track_idx, track) in smf.tracks.iter().enumerate() {
        let mut track_name = String::new();
        let mut notes: Vec<MidiNoteEvent> = Vec::new();

        // 记录正在发声的音符: 索引即 key -> (start_sec, velocity, channel)
        let mut active_notes: [Option<(f64, u8, u8)>; 128] = [None; 128];
        let mut abs_tick: u64 = 0;

        // ── 每通道弯音轮状态 ──
        // 当前弯音轮原始值 (0-16383, 8192=中心)
        let mut channel_pb: [i16; 16] = [8192; 16];
        // 每通道弯音灵敏度（半音），默认 ±2 半音，可通过 RPN 00 00 修改
        let mut channel_bend_range: [f32; 16] = [2.0; 16];
        // RPN 参数号选择状态
        let mut rpn_msb: [u8; 16] = [0x7F; 16];
        let mut rpn_lsb: [u8; 16] = [0x7F; 16];
        // 暂存的 Data Entry LSB（cents 部分）
        let mut pending_bend_range_cents: [Option<f32>; 16] = [None; 16];

        for event in track {
            abs_tick += event.delta.as_int() as u64;

            match event.kind {
                TrackEventKind::Meta(MetaMessage::TrackName(name_bytes)) => {
                    if track_name.is_empty() {
                        track_name = String::from_utf8_lossy(name_bytes).into_owned();
                    }
                }
                TrackEventKind::Midi { channel, message } => {
                    let ch = channel.as_int();
                    match message {
                        MidiMessage::NoteOn { key, vel } => {
                            let raw_note = key.as_int() as f32;
                            let velocity = vel.as_int();
                            let current_sec =
                                tick_to_sec(abs_tick, ticks_per_beat, &tempo_events, is_smpte);

                            if velocity == 0 {
                                // NoteOn with velocity 0 等同于 NoteOff
                                if let Some((start_sec, start_vel, note_ch)) =
                                    active_notes[raw_note as usize].take()
                                {
                                    let pb_semitones = raw_pb_to_semitones(
                                        channel_pb[note_ch as usize],
                                        channel_bend_range[note_ch as usize],
                                    );
                                    let adjusted_note = (raw_note + pb_semitones).clamp(0.0, 127.0);
                                    notes.push(MidiNoteEvent {
                                        start_sec,
                                        end_sec: current_sec,
                                        note: adjusted_note,
                                        velocity: start_vel,
                                        channel: note_ch,
                                        muted: false,
                                        release_velocity: 0,
                                    });
                                }
                            } else {
                                // 如果已有同音高的音符在发声，先关闭它
                                if let Some((start_sec, start_vel, prev_ch)) =
                                    active_notes[raw_note as usize].take()
                                {
                                    let pb_semitones = raw_pb_to_semitones(
                                        channel_pb[prev_ch as usize],
                                        channel_bend_range[prev_ch as usize],
                                    );
                                    let adjusted_note = (raw_note + pb_semitones).clamp(0.0, 127.0);
                                    notes.push(MidiNoteEvent {
                                        start_sec,
                                        end_sec: current_sec,
                                        note: adjusted_note,
                                        velocity: start_vel,
                                        channel: prev_ch,
                                        muted: false,
                                        release_velocity: 0,
                                    });
                                }
                                active_notes[raw_note as usize] = Some((current_sec, velocity, ch));
                            }
                        }
                        MidiMessage::NoteOff { key, .. } => {
                            let note = key.as_int();
                            if let Some((start_sec, start_vel, note_ch)) =
                                active_notes[note as usize].take()
                            {
                                let end_sec =
                                    tick_to_sec(abs_tick, ticks_per_beat, &tempo_events, is_smpte);
                                let pb_semitones = raw_pb_to_semitones(
                                    channel_pb[note_ch as usize],
                                    channel_bend_range[note_ch as usize],
                                );
                                let adjusted_note = (note as f32 + pb_semitones).clamp(0.0, 127.0);
                                notes.push(MidiNoteEvent {
                                    start_sec,
                                    end_sec,
                                    note: adjusted_note,
                                    velocity: start_vel,
                                    channel: note_ch,
                                    muted: false,
                                    release_velocity: 0,
                                });
                            }
                        }
                        MidiMessage::PitchBend { bend } => {
                            let current_sec =
                                tick_to_sec(abs_tick, ticks_per_beat, &tempo_events, is_smpte);
                            // 切分当前通道上所有正在发声的音符（让已发声的部分用旧弯音值关闭，
                            // 并在当前时间开启新段）
                            split_active_notes_on_channel(
                                &mut active_notes,
                                &mut notes,
                                ch,
                                current_sec,
                                &channel_pb,
                                &channel_bend_range,
                            );
                            // 更新弯音轮值
                            let raw = bend.0.as_int() as i16;
                            channel_pb[ch as usize] = raw;
                        }
                        MidiMessage::Controller { controller, value } => {
                            let ctrl = controller.as_int();
                            let val = value.as_int();
                            match ctrl {
                                // RPN MSB (CC 101)
                                101 => {
                                    rpn_msb[ch as usize] = val;
                                }
                                // RPN LSB (CC 100)
                                100 => {
                                    rpn_lsb[ch as usize] = val;
                                }
                                // Data Entry MSB (CC 6)
                                6 => {
                                    if rpn_msb[ch as usize] == 0 && rpn_lsb[ch as usize] == 0 {
                                        let semitones = val as f32;
                                        let cents =
                                            pending_bend_range_cents[ch as usize].unwrap_or(0.0);
                                        channel_bend_range[ch as usize] =
                                            (semitones + cents / 100.0).max(0.0);
                                        pending_bend_range_cents[ch as usize] = None;
                                    }
                                }
                                // Data Entry LSB (CC 38)
                                38 if rpn_msb[ch as usize] == 0 && rpn_lsb[ch as usize] == 0 => {
                                    pending_bend_range_cents[ch as usize] = Some(val as f32);
                                    let current_msb = channel_bend_range[ch as usize].trunc();
                                    channel_bend_range[ch as usize] =
                                        (current_msb + val as f32 / 100.0).max(0.0);
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        // 关闭所有未结束的音符（在轨道末尾）
        let end_sec = tick_to_sec(abs_tick, ticks_per_beat, &tempo_events, is_smpte);
        for (note_idx, note_data) in active_notes.iter().enumerate() {
            if let Some((start_sec, velocity, ch)) = *note_data {
                let pb_semitones =
                    raw_pb_to_semitones(channel_pb[ch as usize], channel_bend_range[ch as usize]);
                let adjusted_note = (note_idx as f32 + pb_semitones).clamp(0.0, 127.0);
                notes.push(MidiNoteEvent {
                    start_sec,
                    end_sec,
                    note: adjusted_note,
                    velocity,
                    channel: ch,
                    muted: false,
                    release_velocity: 0,
                });
            }
        }

        // 按起始时间排序
        notes.sort_by(|a, b| {
            a.start_sec
                .partial_cmp(&b.start_sec)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let note_count = notes.len();
        if note_count > MAX_NOTES_PER_TRACK {
            return Err("midi_note_budget_exceeded".to_string());
        }
        let (min_note, max_note) = if notes.is_empty() {
            (0.0f32, 0.0f32)
        } else {
            notes
                .iter()
                .fold((127.0f32, 0.0f32), |(curr_min, curr_max), n| {
                    (curr_min.min(n.note), curr_max.max(n.note))
                })
        };

        all_tracks.push(MidiTrackInfo {
            index: track_idx,
            name: track_name,
            note_count,
            min_note: min_note as u8,
            max_note: max_note as u8,
            channel_mask: 0,
            has_pitch_bend: false,
            has_cc: false,
            has_sysex: false,
            program: None,
            length_sec: end_sec.max(0.0),
            tempo_event_count: 0,
            time_signature_count: 0,
            key_signature_count: 0,
        });
        all_track_notes.push(notes);
    }

    let track_data = build_track_data(
        &smf,
        ticks_per_beat,
        is_smpte,
        &tempo_events,
        initial_bpm,
        &time_signature_events,
        &key_signature_events,
    );
    for (info, data) in all_tracks.iter_mut().zip(&track_data) {
        let mut channel_mask = 0u16;
        for note in &data.notes {
            channel_mask |= 1u16 << note.channel.min(15);
        }
        info.channel_mask = channel_mask;
        info.has_pitch_bend = data.expression.iter().any(|event| {
            matches!(
                event.kind,
                crate::midi_take::MidiExpressionKind::PitchBend { .. }
            )
        });
        info.has_cc = data.expression.iter().any(|event| {
            matches!(
                event.kind,
                crate::midi_take::MidiExpressionKind::ControlChange { .. }
            )
        });
        info.has_sysex = data.expression.iter().any(|event| {
            matches!(
                event.kind,
                crate::midi_take::MidiExpressionKind::SysEx { .. }
            )
        });
        info.program = data.expression.iter().find_map(|event| match event.kind {
            crate::midi_take::MidiExpressionKind::ProgramChange { program, .. } => Some(program),
            _ => None,
        });
        info.length_sec = data.effective_length_sec();
        info.tempo_event_count = data.tempo_map.len();
        info.time_signature_count = data.time_signatures.len();
        info.key_signature_count = data.key_signatures.len();
    }
    Ok(MidiParseResult {
        tracks: all_tracks,
        track_notes: all_track_notes,
        track_data,
        initial_bpm,
        has_tempo,
        tempo_events,
        time_signature_events,
        key_signature_events,
        ticks_per_beat,
        is_smpte,
    })
}

/// 把一条轨道解析成完整的 MIDI Take 数据（名义音高 + 表情/控制事件）。
///
/// 与上面的旧解析器**并行存在**：旧解析器把弯音烘焙进音符并按弯音切分，供
/// 音高参考路径使用；本函数保留名义音高与原始表情，供 MIDI Take 路径使用。
/// 两条路径共享同一个 tick→秒换算，因此导入后时间轴完全一致。
fn build_track_data(
    smf: &Smf,
    ticks_per_beat: f64,
    is_smpte: bool,
    tempo_events: &[(u64, f64)],
    initial_bpm: f64,
    time_signature_events: &[(u64, u32, u32)],
    key_signature_events: &[(u64, i8, bool)],
) -> Vec<crate::midi_take::MidiTakeData> {
    use crate::midi_take::{
        MidiExpressionEvent, MidiExpressionKind, MidiKeySignatureEvent, MidiTakeData,
        MidiTempoEvent, MidiTimeSignatureEvent, PitchSourceState, PitchSourceTarget,
    };

    let to_sec = |tick: u64| tick_to_sec(tick, ticks_per_beat, tempo_events, is_smpte);
    let tempo_map: Vec<MidiTempoEvent> = tempo_events
        .iter()
        .filter_map(|&(tick, us)| {
            if us > 0.0 && us.is_finite() {
                Some(MidiTempoEvent {
                    time_sec: to_sec(tick),
                    bpm: (60_000_000.0 / us).clamp(10.0, 960.0),
                })
            } else {
                None
            }
        })
        .collect();
    let time_signatures: Vec<MidiTimeSignatureEvent> = time_signature_events
        .iter()
        .map(|&(tick, numerator, denominator)| MidiTimeSignatureEvent {
            time_sec: to_sec(tick),
            numerator,
            denominator,
        })
        .collect();
    let key_signatures: Vec<MidiKeySignatureEvent> = key_signature_events
        .iter()
        .map(|&(tick, sharps_flats, minor)| MidiKeySignatureEvent {
            time_sec: to_sec(tick),
            sharps_flats,
            minor,
        })
        .collect();

    smf.tracks
        .iter()
        .enumerate()
        .map(|(track_index, track)| {
            let mut name = format!("MIDI {}", track_index + 1);
            let mut notes: Vec<MidiNoteEvent> = Vec::new();
            // 每个 (channel,key) 一个栈：同一音高重叠时 NoteOff 先关闭最早的一个。
            let mut active: Vec<Vec<(f64, u8)>> = vec![Vec::new(); 16 * 128];
            let mut expression: Vec<MidiExpressionEvent> = Vec::new();
            let mut bend_ranges = [2.0f32; 16];
            let mut rpn_msb = [0x7Fu8; 16];
            let mut rpn_lsb = [0x7Fu8; 16];
            let mut pending_cents = [0.0f32; 16];
            let mut abs_tick = 0u64;
            let mut last_event_tick = 0u64;

            for event in track {
                abs_tick += event.delta.as_int() as u64;
                last_event_tick = last_event_tick.max(abs_tick);
                let now = to_sec(abs_tick);
                match event.kind {
                    TrackEventKind::Meta(meta) => match meta {
                        MetaMessage::TrackName(bytes) => {
                            let decoded = String::from_utf8_lossy(bytes).trim().to_string();
                            if !decoded.is_empty() {
                                name = decoded;
                            }
                        }
                        MetaMessage::Tempo(_)
                        | MetaMessage::TimeSignature(..)
                        | MetaMessage::KeySignature(..)
                        | MetaMessage::EndOfTrack => {}
                        other => {
                            if let Some((kind, data)) = meta_to_expression(other) {
                                expression.push(MidiExpressionEvent {
                                    time_sec: now,
                                    kind: MidiExpressionKind::Meta { kind, data },
                                });
                            }
                        }
                    },
                    TrackEventKind::SysEx(data) => {
                        expression.push(MidiExpressionEvent {
                            time_sec: now,
                            kind: MidiExpressionKind::SysEx {
                                data: data.to_vec(),
                            },
                        });
                    }
                    TrackEventKind::Escape(data) => {
                        expression.push(MidiExpressionEvent {
                            time_sec: now,
                            kind: MidiExpressionKind::SysEx {
                                data: [vec![0xF7], data.to_vec()].concat(),
                            },
                        });
                    }
                    TrackEventKind::Midi { channel, message } => {
                        let ch = channel.as_int();
                        match message {
                            MidiMessage::NoteOn { key, vel } => {
                                let key = key.as_int();
                                if vel.as_int() == 0 {
                                    if let Some((start, velocity)) =
                                        close_note(&mut active, ch, key)
                                    {
                                        notes.push(MidiNoteEvent {
                                            start_sec: start,
                                            end_sec: now,
                                            note: key as f32,
                                            velocity,
                                            channel: ch,
                                            muted: false,
                                            release_velocity: 0,
                                        });
                                    }
                                } else {
                                    active[(ch as usize) * 128 + key as usize]
                                        .push((now, vel.as_int()));
                                }
                            }
                            MidiMessage::NoteOff { key, vel } => {
                                let key = key.as_int();
                                if let Some((start, velocity)) = close_note(&mut active, ch, key) {
                                    notes.push(MidiNoteEvent {
                                        start_sec: start,
                                        end_sec: now,
                                        note: key as f32,
                                        velocity,
                                        channel: ch,
                                        muted: false,
                                        release_velocity: vel.as_int(),
                                    });
                                }
                            }
                            MidiMessage::PitchBend { bend } => {
                                expression.push(MidiExpressionEvent {
                                    time_sec: now,
                                    kind: MidiExpressionKind::PitchBend {
                                        channel: ch,
                                        value: (bend.0.as_int() as i32 - 8192).clamp(-8192, 8191)
                                            as i16,
                                    },
                                });
                            }
                            MidiMessage::Controller { controller, value } => {
                                let cc = controller.as_int();
                                let val = value.as_int();
                                expression.push(MidiExpressionEvent {
                                    time_sec: now,
                                    kind: MidiExpressionKind::ControlChange {
                                        channel: ch,
                                        controller: cc,
                                        value: val,
                                    },
                                });
                                match cc {
                                    101 => rpn_msb[ch as usize] = val,
                                    100 => rpn_lsb[ch as usize] = val,
                                    6 if rpn_msb[ch as usize] == 0 && rpn_lsb[ch as usize] == 0 => {
                                        bend_ranges[ch as usize] = (val as f32
                                            + pending_cents[ch as usize])
                                            .clamp(0.0, 96.0);
                                        pending_cents[ch as usize] = 0.0;
                                    }
                                    38 if rpn_msb[ch as usize] == 0
                                        && rpn_lsb[ch as usize] == 0 =>
                                    {
                                        pending_cents[ch as usize] = val as f32 / 100.0;
                                    }
                                    _ => {}
                                }
                            }
                            MidiMessage::ProgramChange { program } => {
                                expression.push(MidiExpressionEvent {
                                    time_sec: now,
                                    kind: MidiExpressionKind::ProgramChange {
                                        channel: ch,
                                        program: program.as_int(),
                                    },
                                });
                            }
                            MidiMessage::ChannelAftertouch { vel } => {
                                expression.push(MidiExpressionEvent {
                                    time_sec: now,
                                    kind: MidiExpressionKind::ChannelAftertouch {
                                        channel: ch,
                                        value: vel.as_int(),
                                    },
                                });
                            }
                            MidiMessage::Aftertouch { key, vel } => {
                                expression.push(MidiExpressionEvent {
                                    time_sec: now,
                                    kind: MidiExpressionKind::PolyAftertouch {
                                        channel: ch,
                                        key: key.as_int(),
                                        value: vel.as_int(),
                                    },
                                });
                            }
                        }
                    }
                }
            }

            let end_sec = to_sec(last_event_tick);
            for (slot, stack) in active.iter_mut().enumerate() {
                for (start, velocity) in stack.drain(..) {
                    notes.push(MidiNoteEvent {
                        start_sec: start,
                        end_sec: end_sec.max(start),
                        note: (slot % 128) as f32,
                        velocity,
                        channel: (slot / 128) as u8,
                        muted: false,
                        release_velocity: 0,
                    });
                }
            }
            notes.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
            let mut data = MidiTakeData {
                pitch_source: PitchSourceState::default(),
                pitch_target: PitchSourceTarget::default(),
                legacy_role: None,
                legacy_pitch_reference: None,
                notes,
                expression,
                length_sec: end_sec.max(0.0),
                source_bpm: initial_bpm,
                ticks_per_beat: if is_smpte {
                    0
                } else {
                    ticks_per_beat.round() as u16
                },
                pitch_bend_ranges: bend_ranges,
                tempo_map: tempo_map.clone(),
                time_signatures: time_signatures.clone(),
                key_signatures: key_signatures.clone(),
                name,
                source_path: String::new(),
                content_hash: String::new(),
                preview: crate::midi_take::MidiPreviewSettings::default(),
            };
            data.normalize();
            data.refresh_hash();
            data
        })
        .collect()
}

fn close_note(active: &mut [Vec<(f64, u8)>], channel: u8, key: u8) -> Option<(f64, u8)> {
    let slot = (channel as usize) * 128 + key as usize;
    let stack = active.get_mut(slot)?;
    if stack.is_empty() {
        None
    } else {
        Some(stack.remove(0))
    }
}

fn meta_to_expression(meta: MetaMessage<'_>) -> Option<(u8, Vec<u8>)> {
    match meta {
        MetaMessage::Text(bytes) => Some((0x01, bytes.to_vec())),
        MetaMessage::Copyright(bytes) => Some((0x02, bytes.to_vec())),
        MetaMessage::TrackName(_) => None,
        MetaMessage::InstrumentName(bytes) => Some((0x04, bytes.to_vec())),
        MetaMessage::Lyric(bytes) => Some((0x05, bytes.to_vec())),
        MetaMessage::Marker(bytes) => Some((0x06, bytes.to_vec())),
        MetaMessage::CuePoint(bytes) => Some((0x07, bytes.to_vec())),
        MetaMessage::ProgramName(bytes) => Some((0x08, bytes.to_vec())),
        MetaMessage::DeviceName(bytes) => Some((0x09, bytes.to_vec())),
        MetaMessage::MidiChannel(ch) => Some((0x20, vec![ch.as_int()])),
        MetaMessage::MidiPort(port) => Some((0x21, vec![port.as_int()])),
        MetaMessage::SequencerSpecific(bytes) => Some((0x7F, bytes.to_vec())),
        MetaMessage::Unknown(kind, bytes) => Some((kind, bytes.to_vec())),
        _ => None,
    }
}

/// 将 MIDI 调号（升降号数 -7..=7）映射为 HiFiShifter 内置音阶键名。
fn key_signature_to_scale_key(sf: i8) -> Option<String> {
    let key = match sf {
        0 => "C",
        1 => "G",
        2 => "D",
        3 => "A",
        4 => "E",
        5 => "B",
        6 => "Gb", // F# → Gb
        7 => "Db", // C# → Db
        -1 => "F",
        -2 => "Bb",
        -3 => "Eb",
        -4 => "Ab",
        -5 => "Db",
        -6 => "Gb",
        -7 => "B", // Cb → B
        _ => return None,
    };
    Some(key.to_string())
}

/// 由 MIDI 事件构建 Tempo Map 变化点列表（时间锚定，秒）。
///
/// - `import_tempo` / `import_time_signature` / `import_key_signature` 控制导入哪些参数；
/// - 事件时间用 MIDI 自身的 Tempo 事件积分换算为秒；
/// - 返回的列表已按位置升序，第一个点位于 0（始终存在）；
/// - 仅当存在“0 之后的实际变化”时返回 Some（否则 None，交由调用方按工程基准处理）。
#[allow(clippy::too_many_arguments)]
pub fn build_tempo_map_points_from_midi(
    result: &MidiParseResult,
    import_tempo: bool,
    import_time_signature: bool,
    import_key_signature: bool,
    fallback_bpm: f64,
    fallback_beats_per_bar: u32,
    fallback_denominator: u32,
) -> Option<Vec<crate::state::TempoPointData>> {
    // 收集事件（位置为秒；跳过被关闭的导入类型）。
    struct Event {
        sec: f64,
        bpm: Option<f64>,
        numerator: Option<u32>,
        denominator: Option<u32>,
        scale_key: Option<String>,
    }
    let to_sec = |tick: u64| -> f64 {
        tick_to_sec(
            tick,
            result.ticks_per_beat,
            &result.tempo_events,
            result.is_smpte,
        )
    };

    let mut events: Vec<Event> = Vec::new();
    if import_tempo {
        for &(tick, us_per_beat) in &result.tempo_events {
            // 【为什么要钳到 10..960】`us_per_beat > 0 && is_finite` 挡不住
            // `1e-300` 这种畸形值：算出的 bpm ≈ 6e303，导出时
            // `60_000_000 / bpm` 变成 0，写出一个 0 us/beat 的 tempo 事件
            // （DAW 里就是除零 / 冻结）。项目支持的 BPM 区间与导出端
            // `fallback_bpm.clamp(10, 960)` 一致，这里从入口就收住。
            if us_per_beat > 0.0 && us_per_beat.is_finite() {
                let bpm = (60_000_000.0 / us_per_beat).clamp(10.0, 960.0);
                events.push(Event {
                    sec: to_sec(tick),
                    bpm: Some(bpm),
                    numerator: None,
                    denominator: None,
                    scale_key: None,
                });
            }
        }
    }
    if import_time_signature {
        for &(tick, num, den) in &result.time_signature_events {
            events.push(Event {
                sec: to_sec(tick),
                bpm: None,
                numerator: Some(num.clamp(1, 32)),
                denominator: Some(if matches!(den, 1 | 2 | 4 | 8 | 16 | 32) {
                    den
                } else {
                    4
                }),
                scale_key: None,
            });
        }
    }
    if import_key_signature {
        for &(tick, sf, _minor) in &result.key_signature_events {
            if let Some(key) = key_signature_to_scale_key(sf) {
                events.push(Event {
                    sec: to_sec(tick),
                    bpm: None,
                    numerator: None,
                    denominator: None,
                    scale_key: Some(key),
                });
            }
        }
    }
    events.sort_by(|a, b| {
        a.sec
            .partial_cmp(&b.sec)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // 逐事件合并到变化点（同一位置合并多个参数）。
    let mut merged: Vec<Event> = Vec::new();
    for event in events {
        let sec = event.sec.max(0.0);
        if let Some(last) = merged.last_mut() {
            if (last.sec - sec).abs() < 1e-6 {
                last.bpm = event.bpm.or(last.bpm);
                last.numerator = event.numerator.or(last.numerator);
                last.denominator = event.denominator.or(last.denominator);
                last.scale_key = event.scale_key.or_else(|| last.scale_key.clone());
                continue;
            }
        }
        merged.push(event);
    }

    if merged.is_empty() {
        return None;
    }

    // 计算每个位置生效的参数（向前继承；无前值用 fallback）。
    let mut current_bpm = fallback_bpm.clamp(10.0, 960.0);
    let mut current_num = fallback_beats_per_bar.clamp(1, 32);
    let mut current_den: u32 = if matches!(fallback_denominator, 1 | 2 | 4 | 8 | 16 | 32) {
        fallback_denominator
    } else {
        4
    };

    let mut points: Vec<crate::state::TempoPointData> = Vec::new();
    for (index, event) in merged.iter().enumerate() {
        if let Some(bpm) = event.bpm {
            current_bpm = bpm.clamp(10.0, 960.0);
        }
        if let Some(num) = event.numerator {
            current_num = num;
        }
        if let Some(den) = event.denominator {
            current_den = den;
        }
        points.push(crate::state::TempoPointData {
            id: format!("midi_tp_{index}"),
            position_sec: event.sec,
            bpm: current_bpm,
            numerator: Some(current_num),
            denominator: Some(current_den),
            scale: event
                .scale_key
                .as_ref()
                .map(|key| crate::state::TempoScaleData {
                    key: Some(key.clone()),
                    name: None,
                    notes: None,
                }),
        });
    }

    // 确保 0 位置点存在。
    if points
        .first()
        .map(|p| p.position_sec > 1e-9)
        .unwrap_or(false)
    {
        points.insert(
            0,
            crate::state::TempoPointData {
                id: "midi_tp_0".to_string(),
                position_sec: 0.0,
                bpm: fallback_bpm.clamp(10.0, 960.0),
                numerator: Some(fallback_beats_per_bar.clamp(1, 32)),
                denominator: Some(if matches!(fallback_denominator, 1 | 2 | 4 | 8 | 16 | 32) {
                    fallback_denominator
                } else {
                    4
                }),
                scale: None,
            },
        );
    }

    // 始终返回列表（至少包含 0 位置点）；调用方判断是否存在“0 之后的实际变化”。
    Some(points)
}

/// 在写入 MIDI 音符之前，清除 pitch_edit 中将被音符覆盖的帧范围。
///
/// 这确保已有的 pitch 编辑不会阻止新导入的 MIDI 音符（例如旧的高音不会阻挡新的低音）。
/// "最高音优先"规则仍然适用于同一批次内重叠的音符。
pub fn clear_pitch_edit_range_for_notes(
    notes: &[MidiNoteEvent],
    frame_period_ms: f64,
    pitch_edit: &mut [f32],
    offset_sec: f64,
) {
    if frame_period_ms <= 0.0 || !frame_period_ms.is_finite() || notes.is_empty() {
        return;
    }
    let total_frames = pitch_edit.len();
    let mut min_frame = usize::MAX;
    let mut max_frame = 0usize;

    for note in notes {
        let start_sec = note.start_sec + offset_sec;
        let end_sec = note.end_sec + offset_sec;
        if start_sec < 0.0 || !start_sec.is_finite() || !end_sec.is_finite() {
            continue;
        }
        let sf = ((start_sec * 1000.0) / frame_period_ms).round() as usize;
        let ef = (((end_sec * 1000.0) / frame_period_ms).round() as usize).min(total_frames);
        if sf < total_frames {
            min_frame = min_frame.min(sf);
            max_frame = max_frame.max(ef);
        }
    }

    if min_frame < max_frame && max_frame <= total_frames {
        for frame in min_frame..max_frame {
            pitch_edit[frame] = 0.0;
        }
    }
}

/// 将 MIDI 音符事件写入 pitch_edit 帧数组。
///
/// - `notes`: 要写入的音符事件列表（已按时间排序）
/// - `frame_period_ms`: 每帧的时间间隔（毫秒）
/// - `pitch_edit`: 目标 pitch_edit 帧数组（就地修改）
/// - `offset_sec`: 时间偏移量（秒）
///
/// 采用阶梯式写入：音符持续期间内所有帧直接设为该音符的 note number。
/// 音符之间的间隙保持原有值不变。
/// 重叠音符时取最高音。
/// 弯音轮偏移已在解析阶段直接写入 note 值中。
///
/// 返回写入的帧数量。
pub fn write_notes_to_pitch_edit(
    notes: &[MidiNoteEvent],
    frame_period_ms: f64,
    pitch_edit: &mut [f32],
    offset_sec: f64,
) -> usize {
    if frame_period_ms <= 0.0 || !frame_period_ms.is_finite() {
        return 0;
    }

    let mut touched = 0usize;
    let total_frames = pitch_edit.len();

    for note in notes {
        let start_sec = note.start_sec + offset_sec;
        let end_sec = note.end_sec + offset_sec;

        if start_sec < 0.0 || !start_sec.is_finite() || !end_sec.is_finite() {
            continue;
        }

        let start_frame = ((start_sec * 1000.0) / frame_period_ms).round() as usize;
        let end_frame = ((end_sec * 1000.0) / frame_period_ms).round() as usize;

        if start_frame >= total_frames {
            continue;
        }

        let end_frame = end_frame.min(total_frames);
        let note_value = note.note;

        for frame in start_frame..end_frame {
            let current = pitch_edit[frame];
            if note_value > current || current <= 0.0 {
                pitch_edit[frame] = note_value;
                touched += 1;
            }
        }
    }

    touched
}

/// 填充 pitch_edit 中音符之间的空隙。
///
/// 从第一个非零帧到最后一个非零帧，将值为 0 的帧用前一个非零值填充。
/// 不填充第一个音符之前和最后一个音符之后的区域。
/// 返回填充的帧数量。
pub fn fill_gaps_in_pitch_edit(pitch_edit: &mut [f32]) -> usize {
    let total_frames = pitch_edit.len();
    if total_frames == 0 {
        return 0;
    }

    // 找到第一个非零帧
    let first_nonzero = match pitch_edit.iter().position(|&v| v > 0.0) {
        Some(pos) => pos,
        None => return 0,
    };

    // 找到最后一个非零帧
    let last_nonzero = match pitch_edit.iter().rposition(|&v| v > 0.0) {
        Some(pos) => pos,
        None => return 0,
    };

    if first_nonzero >= last_nonzero {
        return 0;
    }

    let mut filled = 0usize;
    let mut last_pitch: f32 = 0.0;

    for frame in first_nonzero..=last_nonzero {
        let current = pitch_edit[frame];
        if current > 0.0 {
            last_pitch = current;
        } else if last_pitch > 0.0 {
            pitch_edit[frame] = last_pitch;
            filled += 1;
        }
    }

    filled
}

/// 将 MIDI tick 转换为秒。
fn tick_to_sec(tick: u64, ticks_per_beat: f64, tempo_events: &[(u64, f64)], is_smpte: bool) -> f64 {
    if is_smpte {
        return tick as f64 / ticks_per_beat;
    }

    let mut sec = 0.0;
    let mut last_tick: u64 = 0;
    let mut current_tempo: f64 = 500_000.0; // 默认 120 BPM

    for &(tempo_tick, tempo_us) in tempo_events {
        if tempo_tick >= tick {
            break;
        }
        let delta_ticks = tempo_tick.saturating_sub(last_tick) as f64;
        sec += (delta_ticks / ticks_per_beat) * (current_tempo / 1_000_000.0);
        last_tick = tempo_tick;
        current_tempo = tempo_us;
    }

    let delta_ticks = tick.saturating_sub(last_tick) as f64;
    sec += (delta_ticks / ticks_per_beat) * (current_tempo / 1_000_000.0);

    sec
}

/// 将 MIDI 轨道的音符按音高拆分为不重叠的组。
///
/// 检测在时间上重叠的音符，将其拆分到不同的组中，
/// 使得每个组内部的音符在时间轴上互不重叠。
/// 音高高的音符优先分配到编号较小的组。
///
/// 返回一个 Vec，每个元素是一组不重叠的音符。
pub fn split_notes_into_non_overlapping_groups(notes: &[MidiNoteEvent]) -> Vec<Vec<MidiNoteEvent>> {
    if notes.is_empty() {
        return vec![];
    }

    // 按起始时间排序，起始时间相同时按音高降序（高音在前）
    let mut sorted: Vec<&MidiNoteEvent> = notes.iter().collect();
    sorted.sort_by(|a, b| {
        a.start_sec
            .partial_cmp(&b.start_sec)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.note
                    .partial_cmp(&a.note)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let mut groups: Vec<Vec<MidiNoteEvent>> = vec![];
    let mut group_end_times: Vec<f64> = vec![];

    for note in sorted {
        let mut placed = false;
        // 尝试放入已有的组（不重叠即可放入）
        for (gi, &end_time) in group_end_times.iter().enumerate() {
            if note.start_sec >= end_time - 1e-9 {
                groups[gi].push(*note);
                group_end_times[gi] = group_end_times[gi].max(note.end_sec);
                placed = true;
                break;
            }
        }
        if !placed {
            // 创建新组
            groups.push(vec![*note]);
            group_end_times.push(note.end_sec);
        }
    }

    groups
}

// ── 文件摘要（拖放伪影用）────────────────────────────────────────────────

/// 一个 MIDI 文件的**摘要**：落成片段之后它有多长、有多大。
///
/// 【为什么不是"整份音符"】拖放伪影只要一个宽度。把 `track_notes` 全送到前端，
/// 一次拖拽要传几百 KB 的 JSON —— 而伪影在指针移动时每秒重画几十次。
///
/// 【为什么 `duration_sec` 是 `end - start`】导入默认 `close_leading_gap = true`
/// （见 `import_midi_as_clip`）：片段长度就是内容跨度，不是"文件末事件的时间"。
/// 伪影若按后者画，用户会看到"放下去之后变短了"。
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MidiFileSummary {
    /// 第一枚音符的起点（秒）。
    pub content_start_sec: f64,
    /// 最后一枚音符的终点（秒）。
    pub content_end_sec: f64,
    /// 导入之后片段的长度。
    pub duration_sec: f64,
    /// 有音符的轨道数（= 能导入的轨道数）。
    pub track_count: usize,
    pub note_count: usize,
    /// 文件里的初始 BPM（没有 Tempo 事件时是回退值）。
    pub initial_bpm: f64,
}

impl MidiParseResult {
    /// 这份解析结果落成**一个片段**时的跨度与规模。
    pub fn summary(&self) -> MidiFileSummary {
        let mut start = f64::INFINITY;
        let mut end = f64::NEG_INFINITY;
        let mut note_count = 0usize;
        let mut track_count = 0usize;
        for track in &self.track_notes {
            if track.is_empty() {
                continue;
            }
            track_count += 1;
            for note in track {
                note_count += 1;
                start = start.min(note.start_sec);
                end = end.max(note.end_sec);
            }
        }
        if note_count == 0 {
            return MidiFileSummary {
                content_start_sec: 0.0,
                content_end_sec: 0.0,
                duration_sec: 0.0,
                track_count: 0,
                note_count: 0,
                initial_bpm: self.initial_bpm,
            };
        }
        /*
         * 【为什么至少 0.1 秒】与 `import_midi_as_clip` 的 `length_sec` 逐字一致：
         * 零长度片段在时间轴上不可见、也抓不住。
         */
        MidiFileSummary {
            content_start_sec: start,
            content_end_sec: end,
            duration_sec: (end - start).max(0.1),
            track_count,
            note_count,
            initial_bpm: self.initial_bpm,
        }
    }
}

/// 摘要缓存的容量。
const MIDI_SUMMARY_CACHE_MAX: usize = 8;

/// 缓存键：`(路径, mtime 毫秒, 字节数)`。
type MidiSummaryCacheKey = (String, u64, u64);

fn midi_summary_cache(
) -> &'static std::sync::Mutex<std::collections::VecDeque<(MidiSummaryCacheKey, MidiFileSummary)>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::VecDeque<(MidiSummaryCacheKey, MidiFileSummary)>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::VecDeque::new()))
}

/// 读一个 MIDI 文件的摘要（带 `(path, mtime, size)` 的 8 项 LRU 缓存）。
///
/// 【为什么键里有 mtime 与 size】拖拽期间同一个文件会被问几十次，而摘要不会变；
/// 但用户完全可能在两次拖拽之间重新导出一份同名文件。键里带上它们之后，
/// "文件变了"自然失效 —— 不需要任何"清缓存"入口，也就不会有人忘了清。
pub fn midi_file_summary(
    path: &Path,
    fallback_bpm: Option<f64>,
) -> Result<MidiFileSummary, String> {
    let metadata = fs::metadata(path).map_err(|error| format!("io_error: {}", error))?;
    let mtime_ms = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0);
    let key: MidiSummaryCacheKey = (path.to_string_lossy().to_string(), mtime_ms, metadata.len());
    {
        let mut cache = midi_summary_cache()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(index) = cache.iter().position(|(cached, _)| *cached == key) {
            // 命中即提到队尾：这八项的顺序是"最近用过"，不是"最近写过"。
            let (cached_key, cached) = cache.remove(index).expect("index from position");
            let summary = cached.clone();
            cache.push_back((cached_key, cached));
            return Ok(summary);
        }
    }
    let summary = parse_midi_file(path, fallback_bpm)?.summary();
    {
        let mut cache = midi_summary_cache()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        cache.push_back((key, summary.clone()));
        while cache.len() > MIDI_SUMMARY_CACHE_MAX {
            cache.pop_front();
        }
    }
    Ok(summary)
}

/// 摘要的 IPC 载荷：`{ ok: true, ...summary }`。
///
/// 【为什么形状在核心里】独立 App 与插件是两条 IPC 通道，而前端只认一种形状。
/// 各写一份 `json!({...})` 就是两份会漂移的字段名。
pub fn midi_file_summary_payload(summary: MidiFileSummary) -> serde_json::Value {
    match serde_json::to_value(summary) {
        Ok(serde_json::Value::Object(mut fields)) => {
            fields.insert("ok".to_string(), serde_json::Value::Bool(true));
            serde_json::Value::Object(fields)
        }
        _ => serde_json::json!({"ok": false, "error": "summary_serialize_failed"}),
    }
}

#[cfg(test)]
mod summary_tests {
    use super::*;

    fn note(start_sec: f64, end_sec: f64) -> MidiNoteEvent {
        MidiNoteEvent {
            start_sec,
            end_sec,
            note: 60.0,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        }
    }

    /// 只填摘要用得到的字段：其余字段在这三条断言里不参与计算。
    fn parsed(tracks: Vec<Vec<MidiNoteEvent>>) -> MidiParseResult {
        MidiParseResult {
            tracks: vec![],
            track_notes: tracks,
            track_data: vec![],
            initial_bpm: 120.0,
            has_tempo: false,
            tempo_events: vec![],
            time_signature_events: vec![],
            key_signature_events: vec![],
            ticks_per_beat: 480.0,
            is_smpte: false,
        }
    }

    #[test]
    fn summary_of_an_empty_file_is_zero() {
        let summary = parsed(vec![vec![], vec![]]).summary();
        assert_eq!(summary.note_count, 0);
        assert_eq!(summary.track_count, 0);
        assert_eq!(summary.duration_sec, 0.0);
    }

    /// 前导空隙：跨度是 `末音符终点 - 首音符起点`，不是"文件末事件的时间"。
    /// 导入默认 `close_leading_gap`，片段落地之后就是 6 秒 —— 伪影必须画 6 秒。
    #[test]
    fn summary_measures_the_content_span_not_the_file_end() {
        let summary = parsed(vec![vec![note(2.0, 5.0), note(6.0, 8.0)]]).summary();
        assert_eq!(summary.content_start_sec, 2.0);
        assert_eq!(summary.content_end_sec, 8.0);
        assert_eq!(summary.duration_sec, 6.0);
    }

    /// 多轨：合并之后的跨度横跨所有轨道的音符；只有带音符的轨道算"能导入的轨道"。
    #[test]
    fn summary_spans_every_track_with_notes() {
        let summary = parsed(vec![vec![note(1.0, 2.0)], vec![], vec![note(3.0, 9.0)]]).summary();
        assert_eq!(summary.track_count, 2);
        assert_eq!(summary.note_count, 2);
        assert_eq!(summary.duration_sec, 8.0);
    }

    /// 零长度文件给 0.1 秒：与 `import_midi_as_clip` 的 `length_sec` 逐字一致。
    #[test]
    fn summary_never_returns_a_zero_length_clip() {
        let summary = parsed(vec![vec![note(4.0, 4.0)]]).summary();
        assert_eq!(summary.duration_sec, 0.1);
    }
}
