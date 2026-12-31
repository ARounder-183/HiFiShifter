//! 把编辑后的音高曲线导出为 MIDI 文件（SMF）。
//!
//! 【为什么在内核】整条链路是纯粹的变换：读时间线里的音高数据 → 写文件。它不碰
//! 任何宿主 API、不碰 Tauri，于是独立 App 与 ARA 插件可以共用同一份实现 —— 插件里
//! "把编辑好的音高导出成 MIDI"因此不需要任何宿主写接口。
//!
//! 【入口为什么收时间线而不是 AppState】早先的签名要 `&AppState`，只为在内部
//! `lock()` 一次再 clone。收 `&TimelineState` 让调用方决定怎么拿快照，本模块就与
//! 应用状态彻底解耦（插件侧的快照来自它自己的会话）。
use crate::pitch_clip;
use crate::pitch_editing::transpose_midi_by_scale_steps;
use crate::state::TimelineState;

use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::midi_take::{MidiExpressionKind, MidiTakeData};

/// 直接导出 MIDI Take（复调/通道/力度/CC/弯音/tempo/拍号/调号），不经过
/// “音高曲线压成单线”。
///
/// 【与音高曲线导出的分工】这里导出的是 **Take 的原样内容**：音符仍按
/// `data.notes` 写，不压平、不量化；表情事件按时间写入；tempo/拍号/调号写入
/// conductor 轨道。这样“导入 → 修正 → 导出”才是真正的往返。
pub fn export_midi_take_to_file(
    data: &MidiTakeData,
    output_path: &Path,
    fallback_bpm: f64,
) -> Result<(), String> {
    let bytes = build_midi_take_bytes(data, fallback_bpm)?;
    fs::write(output_path, bytes).map_err(|e| e.to_string())
}

/// 与 [export_midi_take_to_file] 同源，但把 SMF 留在内存里。
///
/// 【为什么要有】"复制 MIDI 到系统剪贴板"要的正是这串字节，而它必须和"导出
/// MIDI 文件"逐字节一致 —— 两处各写一遍编码器，迟早会出现"导出的能往返、
/// 复制的不能"。这里只把落盘换成 Vec<u8>。
pub fn build_midi_take_bytes(data: &MidiTakeData, fallback_bpm: f64) -> Result<Vec<u8>, String> {
    let bpm = if data.source_bpm.is_finite() && data.source_bpm > 0.0 {
        data.source_bpm
    } else if fallback_bpm.is_finite() && fallback_bpm > 0.0 {
        fallback_bpm
    } else {
        120.0
    };
    // 【时基】优先沿用原始文件的 PPQ；SMPTE 时基在导入时已经换算成秒，这里
    // 只能按拍号时基写出（不伪造 SMPTE 头）。
    let ticks_per_beat = if data.ticks_per_beat > 0 {
        data.ticks_per_beat
    } else {
        480
    };
    let converter = TakeTickConverter::new(data, bpm, ticks_per_beat);

    let mut conductor: Vec<(u64, u8, TrackEventKind<'static>)> = Vec::new();
    let has_conductor = !data.tempo_map.is_empty()
        || !data.time_signatures.is_empty()
        || !data.key_signatures.is_empty();

    // conductor：tempo / time signature / key signature
    if !data.tempo_map.is_empty() {
        for point in &data.tempo_map {
            if !point.bpm.is_finite() || point.bpm <= 0.0 {
                continue;
            }
            conductor.push((
                converter.sec_to_tick(point.time_sec),
                1,
                TrackEventKind::Meta(MetaMessage::Tempo(midly::num::u24::new(tempo_us_per_beat(
                    point.bpm,
                )))),
            ));
        }
    } else {
        conductor.push((
            0,
            1,
            TrackEventKind::Meta(MetaMessage::Tempo(midly::num::u24::new(tempo_us_per_beat(
                bpm,
            )))),
        ));
    }
    for signature in &data.time_signatures {
        let numerator = signature.numerator.clamp(1, 32) as u8;
        let denominator = denominator_to_midi_pow2(signature.denominator);
        conductor.push((
            converter.sec_to_tick(signature.time_sec),
            1,
            TrackEventKind::Meta(MetaMessage::TimeSignature(numerator, denominator, 24, 8)),
        ));
    }
    for signature in &data.key_signatures {
        conductor.push((
            converter.sec_to_tick(signature.time_sec),
            1,
            TrackEventKind::Meta(MetaMessage::KeySignature(
                signature.sharps_flats.clamp(-7, 7),
                signature.minor,
            )),
        ));
    }

    // music：notes + expression
    let mut music: Vec<(u64, u8, TrackEventKind<'static>)> = Vec::new();
    for note in &data.notes {
        if note.muted || note.end_sec <= note.start_sec {
            continue;
        }
        let channel = midly::num::u4::new(note.channel.min(15));
        let key = midly::num::u7::new(note.note.round().clamp(0.0, 127.0) as u8);
        let velocity = midly::num::u7::new(note.velocity.min(127));
        music.push((
            converter.sec_to_tick(note.start_sec),
            2,
            TrackEventKind::Midi {
                channel,
                message: MidiMessage::NoteOn { key, vel: velocity },
            },
        ));
        music.push((
            converter.sec_to_tick(note.end_sec),
            0,
            TrackEventKind::Midi {
                channel,
                message: MidiMessage::NoteOff {
                    key,
                    vel: midly::num::u7::new(note.release_velocity.min(127)),
                },
            },
        ));
    }
    for event in &data.expression {
        let tick = converter.sec_to_tick(event.time_sec);
        match &event.kind {
            MidiExpressionKind::ControlChange {
                channel,
                controller,
                value,
            } => music.push((
                tick,
                2,
                TrackEventKind::Midi {
                    channel: midly::num::u4::new((*channel).min(15)),
                    message: MidiMessage::Controller {
                        controller: midly::num::u7::new(*controller & 0x7F),
                        value: midly::num::u7::new(*value & 0x7F),
                    },
                },
            )),
            MidiExpressionKind::PitchBend { channel, value } => music.push((
                tick,
                2,
                TrackEventKind::Midi {
                    channel: midly::num::u4::new((*channel).min(15)),
                    message: MidiMessage::PitchBend {
                        bend: midly::PitchBend(midly::num::u14::new(
                            (*value as i32 + 8192).clamp(0, 16383) as u16,
                        )),
                    },
                },
            )),
            MidiExpressionKind::ProgramChange { channel, program } => music.push((
                tick,
                2,
                TrackEventKind::Midi {
                    channel: midly::num::u4::new((*channel).min(15)),
                    message: MidiMessage::ProgramChange {
                        program: midly::num::u7::new(*program & 0x7F),
                    },
                },
            )),
            MidiExpressionKind::ChannelAftertouch { channel, value } => music.push((
                tick,
                2,
                TrackEventKind::Midi {
                    channel: midly::num::u4::new((*channel).min(15)),
                    message: MidiMessage::ChannelAftertouch {
                        vel: midly::num::u7::new(*value & 0x7F),
                    },
                },
            )),
            MidiExpressionKind::PolyAftertouch {
                channel,
                key,
                value,
            } => music.push((
                tick,
                2,
                TrackEventKind::Midi {
                    channel: midly::num::u4::new((*channel).min(15)),
                    message: MidiMessage::Aftertouch {
                        key: midly::num::u7::new(*key & 0x7F),
                        vel: midly::num::u7::new(*value & 0x7F),
                    },
                },
            )),
            // SysEx / Meta 需要 static 切片；只接受 64 KiB 以内的事件，避免
            // 恶意文件把导出变成无界泄漏。
            MidiExpressionKind::SysEx { data: bytes } if bytes.len() <= 64 * 1024 => {
                let leaked: &'static [u8] = Box::leak(bytes.clone().into_boxed_slice());
                music.push((tick, 2, TrackEventKind::SysEx(leaked)));
            }
            MidiExpressionKind::Meta { kind, data: bytes } if bytes.len() <= 64 * 1024 => {
                let leaked: &'static [u8] = Box::leak(bytes.clone().into_boxed_slice());
                music.push((
                    tick,
                    2,
                    TrackEventKind::Meta(MetaMessage::Unknown(*kind, leaked)),
                ));
            }
            _ => {}
        }
    }

    if !has_conductor {
        // 没有 tempo map 时 conductor 轨道不单独存在：把默认速度写进唯一的
        // music 轨道，否则消费方会按 120 BPM 解释这份文件。
        music.push((
            0,
            1,
            TrackEventKind::Meta(MetaMessage::Tempo(midly::num::u24::new(tempo_us_per_beat(
                bpm,
            )))),
        ));
    }

    let conductor_track = if has_conductor {
        Some(build_track("Conductor", conductor)?)
    } else {
        None
    };
    let music_track = build_track(
        if data.name.trim().is_empty() {
            "MIDI"
        } else {
            data.name.as_str()
        },
        music,
    )?;

    let (format, tracks) = match conductor_track {
        Some(conductor) => (Format::Parallel, vec![conductor, music_track]),
        None => (Format::SingleTrack, vec![music_track]),
    };
    let smf = Smf {
        header: Header::new(
            format,
            Timing::Metrical(midly::num::u15::new(ticks_per_beat)),
        ),
        tracks,
    };
    let mut bytes = Vec::new();
    smf.write(&mut bytes).map_err(|e| e.to_string())?;
    Ok(bytes)
}

/// Take 的秒→tick 转换器（Tempo Map 感知）。
///
/// 与 TempoTickConverter 的区别只在数据来源：编辑器导出的 MIDI Take 自带
/// tempo_map，不需要时间线。两者都按“分段积分”换算，避免变速工程里
/// 音符越到后面偏得越多。
struct TakeTickConverter {
    points: Vec<(f64, f64)>,
    cumulative_ticks: Vec<f64>,
    ticks_per_beat: f64,
}

impl TakeTickConverter {
    fn new(data: &MidiTakeData, fallback_bpm: f64, ticks_per_beat: u16) -> Self {
        let mut points: Vec<(f64, f64)> = data
            .tempo_map
            .iter()
            .filter(|point| point.time_sec.is_finite() && point.bpm.is_finite() && point.bpm > 0.0)
            .map(|point| (point.time_sec.max(0.0), point.bpm.clamp(10.0, 960.0)))
            .collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        if points.is_empty() || points[0].0 > 1e-9 {
            points.insert(0, (0.0, fallback_bpm.clamp(10.0, 960.0)));
        }
        let mut cumulative_ticks = Vec::with_capacity(points.len());
        let mut cumulative = 0.0f64;
        cumulative_ticks.push(cumulative);
        for pair in points.windows(2) {
            cumulative +=
                (pair[1].0 - pair[0].0).max(0.0) * (pair[0].1 / 60.0) * ticks_per_beat as f64;
            cumulative_ticks.push(cumulative);
        }
        Self {
            points,
            cumulative_ticks,
            ticks_per_beat: ticks_per_beat as f64,
        }
    }

    fn sec_to_tick(&self, sec: f64) -> u64 {
        let sec = sec.max(0.0);
        let index = self.points.partition_point(|&(time, _)| time < sec);
        let (base_ticks, last_sec, bpm) = if index == 0 {
            (0.0, 0.0, self.points[0].1)
        } else {
            let (time, bpm) = self.points[index - 1];
            (self.cumulative_ticks[index - 1], time, bpm)
        };
        (base_ticks + (sec - last_sec).max(0.0) * (bpm / 60.0) * self.ticks_per_beat).round() as u64
    }
}

fn build_track(
    name: &str,
    mut events: Vec<(u64, u8, TrackEventKind<'static>)>,
) -> Result<Vec<TrackEvent<'static>>, String> {
    let name: &'static [u8] = Box::leak(name.as_bytes().to_vec().into_boxed_slice());
    events.push((0, 1, TrackEventKind::Meta(MetaMessage::TrackName(name))));
    events.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut track = Vec::with_capacity(events.len() + 1);
    let mut previous = 0u64;
    for (tick, _priority, kind) in events {
        let delta = tick.saturating_sub(previous);
        previous = tick;
        track.push(TrackEvent {
            delta: delta_u28(delta),
            kind,
        });
    }
    track.push(TrackEvent {
        delta: delta_u28(0),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    Ok(track)
}

// ── 请求数据结构 ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct MidiExportTrackEntry {
    #[serde(alias = "trackId")]
    pub track_id: String,
    #[serde(alias = "rootTrackId")]
    pub root_track_id: String,
    pub name: String,
    #[serde(alias = "startSec")]
    pub start_sec: f64,
    #[serde(alias = "endSec")]
    pub end_sec: f64,
    /// 当 track 级音高数据不可用时的 fallback clip ID（非 Compose 轨道）
    #[serde(alias = "clipId", default)]
    pub clip_id: Option<String>,
}

/// 音高线导出时的音符分段策略。缺省为 `Auto`，旧客户端不传也会获得 GAME 改进。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PitchMidiSegmentationMode {
    #[default]
    Auto,
    /// 显式逃生门：完全沿用旧版曲线扫描，不读取音频。
    Legacy,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MidiExportRequest {
    #[serde(alias = "outputPath")]
    pub output_path: String,
    pub tracks: Vec<MidiExportTrackEntry>,
    pub bpm: f64,
    #[serde(alias = "beatsPerBar")]
    pub beats_per_bar: u32,
    #[serde(alias = "baseScale")]
    pub base_scale: String,
    #[serde(alias = "projectScaleNotes")]
    pub project_scale_notes: Vec<u8>,
    #[serde(default, alias = "segmentationMode")]
    pub segmentation_mode: PitchMidiSegmentationMode,
    /// 是否用弯音轮表示音高曲线（含连续滑音，默认关闭）。
    /// 关闭时导出不写任何 PitchBend，也不写 Pitch Bend Sensitivity RPN。
    #[serde(default, alias = "exportSlidesAsPitchBend")]
    pub export_slides_as_pitch_bend: bool,
    /// 是否把导出区域整体平移到 MIDI 时间轴 0 点（默认关闭）。
    ///
    /// 关闭时保持现有语义：音符位于工程绝对时间位置。开启时以所有导出范围的
    /// 最早起点为 0，并把区域内生效的 Tempo Map 重定基到该起点（见
    /// `region_tempo_map`）。
    #[serde(default, alias = "moveExportRegionToStart")]
    pub move_export_region_to_start: bool,
}

// ── 内部结构 ──────────────────────────────────────────────────────────────────

const TICKS_PER_BEAT: u16 = 480;
const DEFAULT_VELOCITY: u8 = 100;
const LEGACY_PITCH_BEND_RANGE_SEMITONES: u8 = 2;
const MAX_PITCH_BEND_RANGE_SEMITONES: u8 = 24;
const GM_LEAD_1_SQUARE: u8 = 80; // General MIDI Program: Lead 1 (Square)
const CHILD_CENTS_PREFIX: &str = "child_pitch_offset_cents@";
const CHILD_DEGREES_PREFIX: &str = "child_pitch_offset_degrees@";

fn delta_u28(t: u64) -> midly::num::u28 {
    midly::num::u28::new(t.min(0x0FFF_FFFF) as u32)
}

/// BPM → MIDI `us_per_beat`（u24 范围）。
///
/// 【为什么统一在这里钳制】Tempo Map 的 bpm 可以来自用户导入的工程；一个极大但
/// 有限的 bpm 会让 `60_000_000 / bpm` 得到 0，写出非法的 0 us/beat tempo 事件
/// （宿主解析时除零）。钳到项目支持的 10..960、并保证结果至少为 1。
fn tempo_us_per_beat(bpm: f64) -> u32 {
    let safe_bpm = if bpm.is_finite() {
        bpm.clamp(10.0, 960.0)
    } else {
        120.0
    };
    let micros = (60_000_000.0 / safe_bpm).round() as u32;
    micros.clamp(1, 16_777_215)
}

// ── 通道分配 ──────────────────────────────────────────────────────────────────

fn assign_channels(track_count: usize) -> Vec<u8> {
    const MELODIC: [u8; 15] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15];
    (0..track_count)
        .map(|i| MELODIC[i % MELODIC.len()])
        .collect()
}

// ── Scale → KeySignature ─────────────────────────────────────────────────────

fn scale_to_key_signature(base_scale: &str) -> (i8, bool) {
    match base_scale {
        "C" => (0, false),
        "G" => (1, false),
        "D" => (2, false),
        "A" => (3, false),
        "E" => (4, false),
        "B" => (5, false),
        "F#" => (6, false),
        "C#" => (7, false),
        "F" => (-1, false),
        "Bb" => (-2, false),
        "Eb" => (-3, false),
        "Ab" => (-4, false),
        "Db" => (-5, false),
        "Gb" => (-6, false),
        "Cb" => (-7, false),
        "Am" => (0, true),
        "Em" => (1, true),
        "Bm" => (2, true),
        "F#m" => (3, true),
        "C#m" => (4, true),
        "G#m" => (5, true),
        "D#m" => (6, true),
        "A#m" => (7, true),
        "Dm" => (-1, true),
        "Gm" => (-2, true),
        "Cm" => (-3, true),
        "Fm" => (-4, true),
        "Bbm" => (-5, true),
        "Ebm" => (-6, true),
        "Abm" => (-7, true),
        _ => (0, false),
    }
}

// ── 音分 → 弯音轮 raw 值 ─────────────────────────────────────────────────────

fn cents_to_bend_raw(cents_diff: f32, range_cents: f32) -> u16 {
    let range_cents = range_cents.max(1.0);
    let raw = (cents_diff / range_cents * 8192.0 + 8192.0).round() as i32;
    raw.clamp(0, 16383) as u16
}

// ── Pitch 曲线 → MIDI 轨道事件（滑音合并 + 弯音轮） ──────────────────────────

/// 单个候选音符允许的音高跨度（半音）。超过就断开当前候选。
///
/// 这是"滑音合并"的粒度，**不是**弯音轮量程（后者见 `PITCH_BEND_RANGE_CENTS`，
/// 是 ±200 分 = ±2 半音）。两者曾被注释混为一谈，读的时候容易误解。
///
/// 请求开启 `export_slides_as_pitch_bend` 时这条限制不生效：连续滑音留在
/// 同一个候选内，用弯音轮跟随整条曲线（量程由 `pitch_bend_range_semitones`
/// 按候选的实际跨度计算）。
const MAX_NOTE_SPAN_SEMITONES: f32 = 1.0;
/// 最小音符时长（毫秒），短于此值的音符会被丢弃。
///
/// ⚠ 前端 `features/vibrato/vibratoPitch.ts::MIN_NOTE_MS` 是同一门槛的镜像
/// （那边用它决定"加颤音时哪些连续有声段算一个音符"）。改动其一必须同步另一处，
/// 否则"导出里有这个音、加颤音时却当它不存在"会成为很难归因的不一致。
const MIN_NOTE_DURATION_MS: f64 = 100.0;
/// 平滑窗口大小（帧数），用于减少逐帧抖动。
const SMOOTH_WINDOW: usize = 3;
/// 稳定性检测：音分阈值。|pitch - round(pitch)| * 100 < 此值 → 视为稳定。
const STABLE_CENTS_THRESHOLD: f32 = 10.0;
/// 稳定性检测：需要连续多少帧稳定才触发切分。
const STABILITY_FRAMES: usize = 8;

/// 单个候选音符的来源。GAME 只借边界，音高和弯音仍来自当前音高曲线。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CandidateOrigin {
    Game,
    Legacy,
}

/// 一段将被写入 MIDI 的候选音符。`pitches` 是仅在本候选范围内平滑后的音高，
/// 因此相邻候选之间不会互相污染（GAME 边界是硬边界）。
#[derive(Debug, Clone)]
pub(crate) struct NoteCandidate {
    pub start_idx: usize,
    pub end_idx: usize,
    pub min_pitch: f32,
    pub max_pitch: f32,
    pub origin: CandidateOrigin,
    pub(crate) pitches: Vec<f32>,
}

impl NoteCandidate {
    /// 候选音符的基准半音（写进 NoteOn 的 key）。
    ///
    /// 用候选内正音高帧的「主音高」（半音直方图的最高票）而不是
    /// `(min_pitch + max_pitch) / 2`：候选里只要有一帧音高分析毛刺（八度
    /// 跌落 / 换音过渡 / 清音边界），min 就把中点拉走，整颗音符跟着跑调。
    pub(crate) fn base_semitone(&self) -> u8 {
        dominant_semitone(&self.pitches).unwrap_or_else(|| {
            ((self.min_pitch + self.max_pitch) / 2.0)
                .round()
                .clamp(0.0, 127.0) as u8
        })
    }
}

/// 候选内「唱得最久的半音」：每个正音高帧向最近的半音投一票，返回票数最高
/// 的一个；票数并列时取离候选音高中位数最近的那个。
fn dominant_semitone(pitches: &[f32]) -> Option<u8> {
    let mut counts = [0u32; 128];
    let mut voiced = 0usize;
    for &pitch in pitches {
        if pitch.is_finite() && pitch > 0.0 {
            counts[pitch.round().clamp(0.0, 127.0) as usize] += 1;
            voiced += 1;
        }
    }
    if voiced == 0 {
        return None;
    }
    let mut positive: Vec<f32> = pitches
        .iter()
        .copied()
        .filter(|pitch| pitch.is_finite() && *pitch > 0.0)
        .collect();
    positive.sort_by(f32::total_cmp);
    let median = positive[positive.len() / 2];
    let max_count = counts.iter().copied().max().unwrap_or(0);
    let mut best: Option<usize> = None;
    for (semitone, &count) in counts.iter().enumerate() {
        if count != max_count {
            continue;
        }
        best = Some(match best {
            None => semitone,
            Some(current) => {
                if (semitone as f32 - median).abs() < (current as f32 - median).abs() {
                    semitone
                } else {
                    current
                }
            }
        });
    }
    best.map(|semitone| semitone as u8)
}

/// 在候选范围内做与旧路径相同的 3 帧移动平均并计算 min/max。
///
/// 平滑只消费 `values[start_idx..end_idx]`，不会跨过 GAME 边界取邻居。没有
/// 任何正音高帧时返回 `None`（空候选不产生音符）。
pub(crate) fn candidate_for_range(
    values: &[f32],
    start_idx: usize,
    end_idx: usize,
    origin: CandidateOrigin,
) -> Option<NoteCandidate> {
    if start_idx >= end_idx || end_idx > values.len() {
        return None;
    }
    let smoothed = smooth_curve(&values[start_idx..end_idx], SMOOTH_WINDOW);
    let mut min_pitch = f32::INFINITY;
    let mut max_pitch = f32::NEG_INFINITY;
    for &pitch in &smoothed {
        if pitch.is_finite() && pitch > 0.0 {
            min_pitch = min_pitch.min(pitch);
            max_pitch = max_pitch.max(pitch);
        }
    }
    if !min_pitch.is_finite() {
        return None;
    }
    Some(NoteCandidate {
        start_idx,
        end_idx,
        min_pitch,
        max_pitch,
        origin,
        pitches: smoothed,
    })
}

/// 旧算法 Phase 1-2：平滑 + 扫描阈值，返回纯候选。
///
/// `start_index` 是传入切片在整条导出曲线中的起始下标；候选下标会加回它。
/// 传入的切片本身就是硬边界：平滑与扫描都只在这段切片里进行。
#[cfg(test)]
pub(crate) fn collect_legacy_candidates(
    pitch_values: &[f32],
    frame_period_ms: f64,
    start_index: usize,
) -> Vec<NoteCandidate> {
    collect_legacy_candidates_with_options(pitch_values, frame_period_ms, start_index, false)
}

/// 同上，但可选择把连续滑音保留在一个候选内（`export_slides_as_pitch_bend`）。
///
/// 开启后不再按 [`MAX_NOTE_SPAN_SEMITONES`] 切断候选：跨多个半音的连续滑音成为
/// 同一个音符，音高变化交给 `pitch_bend_range_semitones` / `emit_note_events`
/// 的弯音轮表达。稳定半音处的切分保持不变，因此滑音终点仍会开始下一个音符。
pub(crate) fn collect_legacy_candidates_with_options(
    pitch_values: &[f32],
    frame_period_ms: f64,
    start_index: usize,
    export_slides_as_pitch_bend: bool,
) -> Vec<NoteCandidate> {
    if pitch_values.is_empty() {
        return Vec::new();
    }
    let fp = frame_period_ms.max(1e-6);
    let n = pitch_values.len();
    let smoothed = smooth_curve(pitch_values, SMOOTH_WINDOW);
    let mut candidates: Vec<NoteCandidate> = Vec::new();
    let mut i: usize = 0;

    while i < n {
        // 跳过静音帧
        let p = smoothed[i];
        if !p.is_finite() || p <= 0.0 {
            i += 1;
            continue;
        }

        // 开始一个新的候选
        let cand_start = i;
        let mut cand_min = p;
        let mut cand_max = p;
        let mut stable_count: usize = 0;
        let mut stable_semi: Option<u8> = None;

        i += 1;
        while i < n {
            let cur = smoothed[i];
            if !cur.is_finite() || cur <= 0.0 {
                // 静音 → 结束候选
                break;
            }

            // 检查音高跨度。开启「滑音导出为弯音轮」后不在这里切断：
            // 连续滑音留在同一个候选里，由弯音轮跟随整条曲线。
            let new_min = cand_min.min(cur);
            let new_max = cand_max.max(cur);
            if !export_slides_as_pitch_bend && new_max - new_min > MAX_NOTE_SPAN_SEMITONES {
                break;
            }

            // 稳定性检测
            let cur_semi = cur.round();
            let cur_cents = (cur - cur_semi).abs() * 100.0;
            if cur_cents < STABLE_CENTS_THRESHOLD {
                let cur_semi_u8 = (cur_semi as i32).clamp(0, 127) as u8;
                if stable_semi == Some(cur_semi_u8) {
                    stable_count += 1;
                    if stable_count >= STABILITY_FRAMES {
                        // 检查稳定半音是否与当前候选的基准不同
                        let current_base = ((cand_min + cand_max) / 2.0).round();
                        if (cur_semi - current_base).abs() >= 1.0 {
                            // 在新半音处稳定 → 回到稳定开始帧，结束候选
                            let rollback = stable_count.saturating_sub(1);
                            i = i.saturating_sub(rollback);
                            break;
                        }
                    }
                } else {
                    stable_semi = Some(cur_semi_u8);
                    stable_count = 1;
                }
            } else {
                stable_count = 0;
                stable_semi = None;
            }

            cand_min = new_min;
            cand_max = new_max;
            i += 1;
        }

        let end_idx = i;
        let dur_ms = (end_idx - cand_start) as f64 * fp;
        if dur_ms >= MIN_NOTE_DURATION_MS {
            candidates.push(NoteCandidate {
                start_idx: start_index + cand_start,
                end_idx: start_index + end_idx,
                min_pitch: cand_min,
                max_pitch: cand_max,
                origin: CandidateOrigin::Legacy,
                pitches: smoothed[cand_start..end_idx].to_vec(),
            });
        }
    }

    candidates
}

/// 一条轨道上所有候选需要的弯音轮量程（半音）以及是否触顶钳制。
pub(crate) fn pitch_bend_range_semitones(candidates: &[NoteCandidate]) -> (u8, bool) {
    let mut deviations: Vec<f32> = Vec::new();
    for candidate in candidates {
        let base = candidate.base_semitone() as f32;
        for &pitch in &candidate.pitches {
            if pitch.is_finite() && pitch > 0.0 {
                deviations.push((pitch - base).abs() * 100.0);
            }
        }
    }
    // 取 95 分位而不是绝对最大值：清音边界 / 换音过渡处常有单帧音高毛刺
    // （例如 24 这种八度跌落）。用 max 会把整条轨道的弯音量程顶到 24 半音
    // 上限并报 GAME_PITCH_RANGE_CLAMPED；分位之外的极少数帧交给弯音钳位。
    deviations.sort_by(f32::total_cmp);
    let max_abs_cents = if deviations.is_empty() {
        0.0
    } else {
        deviations[((deviations.len() - 1) as f32 * 0.95).floor() as usize]
    };
    let required = (max_abs_cents / 100.0).ceil();
    let required = if required.is_finite() {
        required.max(0.0) as u32
    } else {
        0
    };
    let clamped = required > MAX_PITCH_BEND_RANGE_SEMITONES as u32;
    let semitones = required
        .min(MAX_PITCH_BEND_RANGE_SEMITONES as u32)
        .max(LEGACY_PITCH_BEND_RANGE_SEMITONES as u32) as u8;
    (semitones, clamped)
}

/// 将候选音符转成 MIDI 轨道事件（Program、RPN、NoteOn/Off、逐帧弯音）。
///
/// `emit_pitch_bend` 为 `false` 时只输出音符事件：不写 PitchBend，也不写
/// Pitch Bend Sensitivity 的 RPN。导出选项未启用时，调用方必须传 `false`。
pub(crate) fn emit_note_events(
    candidates: &[NoteCandidate],
    frame_period_ms: f64,
    start_sec: f64,
    channel: u8,
    tick_converter: &TempoTickConverter,
    emit_pitch_bend: bool,
) -> Vec<TrackEvent<'static>> {
    let fp = frame_period_ms.max(1e-6);
    let mut events: Vec<(u64, TrackEvent<'static>)> = Vec::new();

    // Program Change: Lead 1 (Square) at tick 0
    events.push((
        0,
        TrackEvent {
            delta: delta_u28(0),
            kind: TrackEventKind::Midi {
                channel: midly::num::u4::new(channel),
                message: MidiMessage::ProgramChange {
                    program: midly::num::u7::new(GM_LEAD_1_SQUARE),
                },
            },
        },
    ));

    let has_pitch_bend = emit_pitch_bend
        && candidates.iter().any(|candidate| {
            let span = candidate.max_pitch - candidate.min_pitch;
            span > 0.01
                || candidate
                    .pitches
                    .iter()
                    .any(|&p| p > 0.0 && (p - p.round()).abs() * 100.0 > 0.5)
        });
    let (bend_semitones, _) = pitch_bend_range_semitones(candidates);
    let bend_range_cents = bend_semitones as f32 * 100.0;

    // RPN: Pitch Bend Sensitivity
    if has_pitch_bend {
        let cc = |ctrl: u8, val: u8| TrackEvent {
            delta: delta_u28(0),
            kind: TrackEventKind::Midi {
                channel: midly::num::u4::new(channel),
                message: MidiMessage::Controller {
                    controller: midly::num::u7::new(ctrl),
                    value: midly::num::u7::new(val),
                },
            },
        };
        events.push((0, cc(101, 0)));
        events.push((0, cc(100, 0)));
        events.push((0, cc(6, bend_semitones)));
        events.push((0, cc(38, 0)));
    }

    for candidate in candidates {
        let base_semi = candidate.base_semitone();
        let note_start_sec = start_sec + candidate.start_idx as f64 * fp / 1000.0;
        let note_end_sec = start_sec + candidate.end_idx as f64 * fp / 1000.0;
        let start_tick = tick_converter.sec_to_ticks(note_start_sec);
        let end_tick = tick_converter.sec_to_ticks(note_end_sec);

        events.push((
            start_tick,
            TrackEvent {
                delta: delta_u28(0),
                kind: TrackEventKind::Midi {
                    channel: midly::num::u4::new(channel),
                    message: MidiMessage::NoteOn {
                        key: midly::num::u7::new(base_semi),
                        vel: midly::num::u7::new(DEFAULT_VELOCITY),
                    },
                },
            },
        ));
        events.push((
            end_tick,
            TrackEvent {
                delta: delta_u28(0),
                kind: TrackEventKind::Midi {
                    channel: midly::num::u4::new(channel),
                    message: MidiMessage::NoteOff {
                        key: midly::num::u7::new(base_semi),
                        vel: midly::num::u7::new(0),
                    },
                },
            },
        ));

        if has_pitch_bend {
            let mut last_bend_raw: Option<u16> = None;
            for (offset, &pitch) in candidate.pitches.iter().enumerate() {
                if !pitch.is_finite() || pitch <= 0.0 {
                    continue;
                }
                let cents_diff = (pitch - base_semi as f32) * 100.0;
                let cents_clamped = cents_diff.clamp(-bend_range_cents, bend_range_cents);
                let bend_raw = cents_to_bend_raw(cents_clamped, bend_range_cents);
                if last_bend_raw != Some(bend_raw) {
                    last_bend_raw = Some(bend_raw);
                    let fi = candidate.start_idx + offset;
                    let t = start_sec + fi as f64 * fp / 1000.0;
                    let tick = tick_converter.sec_to_ticks(t);
                    events.push((
                        tick,
                        TrackEvent {
                            delta: delta_u28(0),
                            kind: TrackEventKind::Midi {
                                channel: midly::num::u4::new(channel),
                                message: MidiMessage::PitchBend {
                                    bend: midly::PitchBend(midly::num::u14::new(bend_raw)),
                                },
                            },
                        },
                    ));
                }
            }
        }
    }

    // 排序 + delta 编码
    events.sort_by_key(|(tick, _)| *tick);
    let mut result: Vec<TrackEvent<'static>> = Vec::with_capacity(events.len() + 1);
    let mut prev_tick: u64 = 0;
    for (tick, mut ev) in events {
        let delta = tick.saturating_sub(prev_tick);
        prev_tick = tick;
        ev.delta = delta_u28(delta);
        result.push(ev);
    }
    result
}

/// 移动平均平滑，减少逐帧抖动。
fn smooth_curve(values: &[f32], window: usize) -> Vec<f32> {
    if values.is_empty() || window <= 1 {
        return values.to_vec();
    }
    let half = window / 2;
    let n = values.len();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let start = i.saturating_sub(half);
        let end = (i + half + 1).min(n);
        let slice = &values[start..end];
        let mut sum: f32 = 0.0;
        let mut count: usize = 0;
        for &v in slice {
            if v.is_finite() && v > 0.0 {
                sum += v;
                count += 1;
            }
        }
        // 仅对原本有声音的帧做平滑，静音帧保持静音
        out[i] = if values[i] > 0.0 && count > 0 {
            sum / count as f32
        } else {
            values[i]
        };
    }
    out
}

// ── Conductor Track ──────────────────────────────────────────────────────────

/// Tempo Map 感知的 秒→tick 转换器（积分各段 BPM）。
///
/// 构建时一次性积分各段 BPM 得到每个变化点处的累计 tick 数（O(n)），
/// 之后每次查询用二分查找定位所在段（O(log n)），避免在逐帧弯音导出
/// 等热点路径中退化为 O(points × frames)。
///
/// 【为什么是 `pub`】REAPER 工程导出（app 侧 `import/reaper_export.rs`）也用同一套
/// QN 换算 —— 原生 REAPER 的 `POSITION` / `LENGTH` / `ENVSEG` 都按 Tempo Map 积分，
/// 而不是"秒 × 固定 BPM"。两份实现会直接导致变速工程的包络错位。
pub struct TempoTickConverter {
    /// (sec, bpm)，按 sec 升序，首点位于 0。
    points: Vec<(f64, f64)>,
    /// cumulative_ticks[i] = 从 0 到 points[i].sec 的累计 tick 数。
    cumulative_ticks: Vec<f64>,
}

impl TempoTickConverter {
    pub fn new(timeline: &crate::state::TimelineState, fallback_bpm: f64) -> Self {
        let mut points: Vec<(f64, f64)> = Vec::new();
        if let Some(map) = timeline.tempo_map.as_ref() {
            for p in map {
                points.push((p.position_sec.max(0.0), p.bpm.clamp(10.0, 960.0)));
            }
        }
        points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        if points.is_empty() || points[0].0 > 1e-9 {
            points.insert(0, (0.0, fallback_bpm.clamp(10.0, 960.0)));
        }

        let mut cumulative_ticks = Vec::with_capacity(points.len());
        let mut cumulative = 0.0f64;
        cumulative_ticks.push(cumulative);
        let mut last_sec = points[0].0;
        let mut last_bpm = points[0].1;
        for &(point_sec, point_bpm) in points.iter().skip(1) {
            cumulative +=
                (point_sec - last_sec).max(0.0) * (last_bpm / 60.0) * TICKS_PER_BEAT as f64;
            cumulative_ticks.push(cumulative);
            last_sec = point_sec;
            last_bpm = point_bpm;
        }

        Self {
            points,
            cumulative_ticks,
        }
    }

    fn sec_to_ticks(&self, sec: f64) -> u64 {
        let sec = sec.max(0.0);
        // 最后一个 position_sec < sec 的点：其 bpm 作用于 (points[idx-1].sec, sec)。
        let idx = self
            .points
            .partition_point(|&(point_sec, _)| point_sec < sec);
        let (base_ticks, last_sec, bpm) = if idx == 0 {
            (0.0, 0.0, self.points[0].1)
        } else {
            let (last_sec, bpm) = self.points[idx - 1];
            (self.cumulative_ticks[idx - 1], last_sec, bpm)
        };
        (base_ticks + (sec - last_sec).max(0.0) * (bpm / 60.0) * TICKS_PER_BEAT as f64).round()
            as u64
    }

    /// Tempo Map 感知的 秒→四分音符（QN）换算（不取整，与 `sec_to_ticks`
    /// 同源积分）。REAPER 剪贴板的 ENVSEG `SEG_RANGE` QN 字段用此换算——
    /// 原生数据在变速工程下按 Tempo Map 积分（秒 × 常量 BPM 的线性换算
    /// 会产生节拍网格错位）。
    pub fn sec_to_qn(&self, sec: f64) -> f64 {
        let sec = sec.max(0.0);
        let idx = self
            .points
            .partition_point(|&(point_sec, _)| point_sec < sec);
        let (base_qn, last_sec, bpm) = if idx == 0 {
            (0.0, 0.0, self.points[0].1)
        } else {
            let (last_sec, bpm) = self.points[idx - 1];
            (
                self.cumulative_ticks[idx - 1] / TICKS_PER_BEAT as f64,
                last_sec,
                bpm,
            )
        };
        base_qn + (sec - last_sec).max(0.0) * (bpm / 60.0)
    }
}

/// 导出区域（所有 track 条目的并集）的 `[start, end]`（秒）。
///
/// 多个条目（多选 clip / 多个选区段）共用同一条 MIDI 时间轴：最早起点是
/// 整个 MIDI 的 0 点，最晚终点用于截断区域外的 Tempo Map 变化点。
fn export_region_window(tracks: &[MidiExportTrackEntry]) -> Option<(f64, f64)> {
    let mut start = f64::INFINITY;
    let mut end = f64::NEG_INFINITY;
    for entry in tracks {
        if entry.start_sec.is_finite() && entry.end_sec.is_finite() {
            start = start.min(entry.start_sec.max(0.0));
            end = end.max(entry.end_sec);
        }
    }
    (start.is_finite() && end.is_finite() && end > start).then_some((start, end))
}

fn scale_data_is_effective(scale: &crate::state::TempoScaleData) -> bool {
    scale.key.is_some() || scale.notes.as_ref().is_some_and(|notes| !notes.is_empty())
}

/// 取 anchor（含）之前最近一个真正生效的音阶覆盖。
fn effective_scale_at(
    map: &[crate::state::TempoPointData],
    anchor: Option<usize>,
) -> Option<crate::state::TempoScaleData> {
    let anchor = anchor?;
    map[..=anchor]
        .iter()
        .rev()
        .filter_map(|point| point.scale.as_ref())
        .find(|scale| scale_data_is_effective(scale))
        .cloned()
}

/// 把整份 Tempo Map 截取到 `[start_sec, end_sec)` 并平移到 0。
///
/// 【为什么不能只把音符减掉 start】HiFiShifter 的 Tempo Map 点是**时间锚定**
/// （绝对秒），MIDI 的时间轴却是 tick：音符位移后，如果还沿用工程原点起算的
/// 积分，tick 位置与 BPM 变速点全部对不上。这里按区域起点重建一份局部时间基准：
/// - 0 点写入区域起点「生效」的 BPM / 拍号 / 音阶（不一定有显式变化点）；
/// - 区域内的显式变化点按 `position_sec - start_sec` 平移保留；
/// - 区域外（含正好在终点）的点不再写出，避免把整段工程尾部的速度点拖进来。
///
/// 返回 `None` 表示没有可用的 Tempo Map（调用方继续走无 map 的常量 BPM 路径）。
fn region_tempo_map(
    timeline: &TimelineState,
    start_sec: f64,
    end_sec: f64,
    fallback_bpm: f64,
    fallback_beats_per_bar: u32,
) -> Option<Vec<crate::state::TempoPointData>> {
    let map = timeline.tempo_map.as_deref()?;
    if map.is_empty() {
        return None;
    }
    let start_sec = start_sec.max(0.0);
    let anchor = map
        .iter()
        .rposition(|point| point.position_sec <= start_sec + 1e-9);
    let (num, den) = match anchor {
        Some(index) => TimelineState::effective_time_signature_at(map, index),
        None => (fallback_beats_per_bar.clamp(1, 32), 4),
    };
    let raw_bpm = anchor.map(|index| map[index].bpm).unwrap_or(fallback_bpm);
    let bpm = if raw_bpm.is_finite() {
        raw_bpm.clamp(10.0, 960.0)
    } else {
        fallback_bpm.clamp(10.0, 960.0)
    };
    let mut points = vec![crate::state::TempoPointData {
        id: "region_tp_0".to_string(),
        position_sec: 0.0,
        bpm,
        numerator: Some(num),
        denominator: Some(den),
        scale: effective_scale_at(map, anchor),
    }];
    for point in map {
        if point.position_sec <= start_sec + 1e-9 {
            continue;
        }
        if point.position_sec >= end_sec - 1e-9 {
            break;
        }
        let mut shifted = point.clone();
        shifted.id = format!("region_tp_{}", points.len());
        shifted.position_sec = (point.position_sec - start_sec).max(0.0);
        points.push(shifted);
    }
    Some(points)
}

/// 由 Tempo Map 构建 Conductor 轨道（变速/变拍/变调全部写入 meta 事件）。
fn make_conductor_track(
    timeline: &crate::state::TimelineState,
    fallback_bpm: f64,
    fallback_beats_per_bar: u32,
    fallback_base_scale: &str,
) -> Vec<TrackEvent<'static>> {
    let converter = TempoTickConverter::new(timeline, fallback_bpm);

    let mut events: Vec<TrackEvent<'static>> = vec![TrackEvent {
        delta: delta_u28(0),
        kind: TrackEventKind::Meta(MetaMessage::TrackName(b"Conductor")),
    }];

    let mut last_tick: u64 = 0;
    let mut push_meta =
        |events: &mut Vec<TrackEvent<'static>>, tick: u64, kind: midly::MetaMessage<'static>| {
            events.push(TrackEvent {
                delta: delta_u28(tick.saturating_sub(last_tick)),
                kind: TrackEventKind::Meta(kind),
            });
            last_tick = tick;
        };

    let Some(map) = timeline.tempo_map.as_ref() else {
        // 与 TempoTickConverter::new 的钳制保持一致（10-960）。
        let fallback_bpm = fallback_bpm.clamp(10.0, 960.0);
        let initial_tempo_us = tempo_us_per_beat(fallback_bpm);
        let (sharps_flats, major_minor) = scale_to_key_signature(fallback_base_scale);
        push_meta(
            &mut events,
            0,
            MetaMessage::Tempo(midly::num::u24::new(initial_tempo_us)),
        );
        push_meta(
            &mut events,
            0,
            MetaMessage::TimeSignature(fallback_beats_per_bar.clamp(1, 32) as u8, 2, 24, 8),
        );
        push_meta(
            &mut events,
            0,
            MetaMessage::KeySignature(sharps_flats, major_minor),
        );
        events.push(TrackEvent {
            delta: delta_u28(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        });
        return events;
    };

    // 0 位置点：初始速度 / 拍号 / 调号。
    let first = &map[0];
    let (first_num, first_den) = crate::state::TimelineState::effective_time_signature_at(map, 0);
    let initial_tempo_us = tempo_us_per_beat(first.bpm);
    push_meta(
        &mut events,
        0,
        MetaMessage::Tempo(midly::num::u24::new(initial_tempo_us)),
    );
    push_meta(
        &mut events,
        0,
        MetaMessage::TimeSignature(
            first_num.clamp(1, 32) as u8,
            denominator_to_midi_pow2(first_den),
            24,
            8,
        ),
    );
    let mut prev_scale: Option<String> = None;
    if let Some(scale) = first.scale.as_ref() {
        if let Some(key) = scale.key.as_deref() {
            let (sf, mi) = scale_to_key_signature(key);
            push_meta(&mut events, 0, MetaMessage::KeySignature(sf, mi));
            prev_scale = Some(key.to_string());
        }
    }
    // 初始点音阶为“跟随工程音阶”（null）时，回退写入工程的调号，
    // 否则消费方（DAW）会按默认 C 大调理解整首乐曲。
    if prev_scale.is_none() {
        let (sf, mi) = scale_to_key_signature(fallback_base_scale);
        push_meta(&mut events, 0, MetaMessage::KeySignature(sf, mi));
    }

    let mut prev_bpm = first.bpm;
    let mut prev_num = first_num;
    let mut prev_den = first_den;

    for (index, point) in map.iter().enumerate().skip(1) {
        let tick = converter.sec_to_ticks(point.position_sec);
        if (point.bpm - prev_bpm).abs() > 1e-9 {
            let us = tempo_us_per_beat(point.bpm);
            push_meta(
                &mut events,
                tick,
                MetaMessage::Tempo(midly::num::u24::new(us)),
            );
            prev_bpm = point.bpm;
        }
        // 拍号跟随之前的拍号时解析为实际生效值；仅在实际值变化时写入。
        let (eff_num, eff_den) =
            crate::state::TimelineState::effective_time_signature_at(map, index);
        if eff_num != prev_num || eff_den != prev_den {
            push_meta(
                &mut events,
                tick,
                MetaMessage::TimeSignature(
                    eff_num.clamp(1, 32) as u8,
                    denominator_to_midi_pow2(eff_den),
                    24,
                    8,
                ),
            );
            prev_num = eff_num;
            prev_den = eff_den;
        }
        let scale_key = point.scale.as_ref().and_then(|s| s.key.clone());
        if scale_key != prev_scale {
            if let Some(key) = scale_key.as_deref() {
                let (sf, mi) = scale_to_key_signature(key);
                push_meta(&mut events, tick, MetaMessage::KeySignature(sf, mi));
            }
            prev_scale = scale_key;
        }
    }

    events.push(TrackEvent {
        delta: delta_u28(0),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    events
}

/// 拍号分母 → MIDI TimeSignature 的 2 的指数（4 → 2 表示四分音符）。
fn denominator_to_midi_pow2(denominator: u32) -> u8 {
    match denominator {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        16 => 4,
        32 => 5,
        _ => 2,
    }
}

// ── 读取 pitch（含子轨偏移） ─────────────────────────────────────────────────

fn read_pitch_for_track(
    timeline: &crate::state::TimelineState,
    entry: &MidiExportTrackEntry,
) -> Result<(Vec<f32>, f64, f64), String> {
    let root_id = &entry.root_track_id;
    let params = timeline
        .params_by_root_track
        .get(root_id)
        .ok_or_else(|| format!("no_params_for_root: {root_id}"))?;

    let fp = params.frame_period_ms.max(1e-6);
    let start_frame = (entry.start_sec * 1000.0 / fp).floor() as usize;
    let end_frame = (entry.end_sec * 1000.0 / fp).ceil() as usize;
    let frame_count = end_frame.saturating_sub(start_frame);

    if frame_count == 0 {
        return Err("empty_range".into());
    }

    // 读取主音高（与 get_param_frames 逻辑一致：edit==0 && orig!=0 → orig）
    let mut pitch: Vec<f32> = Vec::with_capacity(frame_count);
    for i in 0..frame_count {
        let idx = start_frame + i;
        let o = params.pitch_orig.get(idx).copied().unwrap_or(0.0);
        let e_raw = params.pitch_edit.get(idx).copied().unwrap_or(0.0);
        let v = if e_raw == 0.0 && o != 0.0 { o } else { e_raw };
        pitch.push(v);
    }

    // 如果是子轨，应用子轨音高偏移（Tempo Map 感知：按帧时刻解析生效音阶）
    if entry.track_id != entry.root_track_id {
        let cents_key = format!("{CHILD_CENTS_PREFIX}{}", entry.track_id);
        let degrees_key = format!("{CHILD_DEGREES_PREFIX}{}", entry.track_id);

        let cents_curve = params.extra_curves.get(&cents_key);
        let degrees_curve = params.extra_curves.get(&degrees_key);
        let scale_segments = timeline.scale_segments();
        let mut cursor = crate::pitch_editing::ScaleSegmentsCursor::new(&scale_segments);

        for i in 0..frame_count {
            let frame_idx = start_frame + i;

            let cents_offset = cents_curve
                .and_then(|c| c.get(frame_idx).copied())
                .unwrap_or(0.0) as f64;
            let degree_offset = degrees_curve
                .and_then(|c| c.get(frame_idx).copied())
                .unwrap_or(0.0) as f64;

            if cents_offset.abs() > 1e-9 || degree_offset.abs() > 1e-9 {
                let v = pitch[i] as f64 + cents_offset / 100.0;
                let scale_notes = cursor.notes_at((frame_idx as f64) * fp / 1000.0);
                let v = transpose_midi_by_scale_steps(v, degree_offset, scale_notes);
                pitch[i] = v as f32;
            }
        }
    }

    let origin_sec = start_frame as f64 * fp / 1000.0;
    Ok((pitch, fp, origin_sec))
}

// ── 从单个 clip 读取音高（非 Compose 轨道的 fallback） ────────────────────────

const EXPORT_FRAME_PERIOD_MS: f64 = 5.0;

/// 当 track 级 `TrackParamsState` 不可用时，直接从 clip 的 FCPE 缓存
/// （或 MIDI note data）计算该 clip 在时间线区间上的音高曲线。
fn read_pitch_for_clip(
    timeline: &TimelineState,
    entry: &MidiExportTrackEntry,
) -> Result<(Vec<f32>, f64), String> {
    let clip_id = entry
        .clip_id
        .as_ref()
        .ok_or_else(|| "no_clip_id_for_fallback".to_string())?;
    let clip = timeline
        .clips
        .iter()
        .find(|c| c.id == *clip_id)
        .ok_or_else(|| format!("clip_not_found: {clip_id}"))?;

    let fp = EXPORT_FRAME_PERIOD_MS.max(1e-6);
    let clip_len = clip.length_sec.max(0.0);
    let target_frames = ((clip_len * 1000.0) / fp).round().max(1.0) as usize;

    // ── 音高参考路径（普通 MIDI Take 不走单线导出） ──
    if let Some(notes) = clip.pitch_source_notes() {
        let mut midi_curve = vec![0.0f32; target_frames];

        let pr = clip.playback_rate as f64;
        let pr_valid = if pr.is_finite() && pr > 0.0 { pr } else { 1.0 };
        // 消费窗口（非 Loop 倒放锚定 se：win=[se−len·r, se]）——
        // 与引擎 emit / assemble 的窗口模型一致。
        let src_end = if clip.source_end_sec > 0.0 {
            clip.source_end_sec
        } else {
            notes
                .iter()
                .map(|n| n.end_sec)
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(clip_len)
                .max(clip_len)
        };
        let src_start = if !clip.loop_enabled && clip.reversed {
            src_end - clip_len * pr_valid
        } else {
            clip.source_start_sec
        };
        let src_total_len = src_end - src_start;

        for note in &notes {
            // Loop（循环源）：按媒体时长 D 的锚点回绕放置音符（与实时引擎 /
            // assemble 的放置算法一致）。不能用窗口比较过滤可见性 —— split
            // 产生的"环绕窗口"（start > end）会把所有音符误判为越界。
            if let Some(placement) =
                crate::state::place_note_occurrence_in_loop(clip, note.start_sec, note.end_sec, fp)
            {
                let note_value = note.note;
                for (write_start, write_end) in placement.write_ranges(target_frames) {
                    for frame in write_start..write_end {
                        let current = midi_curve[frame];
                        if note_value > current || current <= 0.0 {
                            midi_curve[frame] = note_value;
                        }
                    }
                }
                continue;
            }

            if note.end_sec <= src_start || note.start_sec >= src_end {
                continue;
            }
            let rel_start = (note.start_sec - src_start).max(0.0);
            let rel_end = (note.end_sec - src_start).min(src_total_len);
            if rel_end <= rel_start {
                continue;
            }
            let (eff_start, eff_end) = if clip.reversed {
                (
                    (src_total_len - rel_end).max(0.0),
                    (src_total_len - rel_start).min(src_total_len),
                )
            } else {
                (rel_start, rel_end)
            };
            if eff_end <= eff_start {
                continue;
            }
            let note_start_frame = ((eff_start / pr_valid * 1000.0) / fp).round() as usize;
            let note_end_frame = ((eff_end / pr_valid * 1000.0) / fp).round() as usize;
            let write_end = note_end_frame.min(target_frames);
            if note_start_frame < write_end {
                let note_value = note.note;
                for frame in note_start_frame..write_end {
                    let current = midi_curve[frame];
                    if note_value > current || current <= 0.0 {
                        midi_curve[frame] = note_value;
                    }
                }
            }
        }

        if clip.midi_fill_gaps && target_frames > 0 {
            let first = midi_curve.iter().position(|&v| v > 0.0);
            let last = midi_curve.iter().rposition(|&v| v > 0.0);
            if let (Some(f), Some(l)) = (first, last) {
                if f < l {
                    let mut last_pitch: f32 = 0.0;
                    for i in f..=l {
                        let current = midi_curve[i];
                        if current > 0.0 {
                            last_pitch = current;
                        } else if last_pitch > 0.0 {
                            midi_curve[i] = last_pitch;
                        }
                    }
                }
            }
        }

        return Ok((midi_curve, fp));
    }

    // ── 音频 clip 路径：按需运行 FCPE ──
    let full_midi = pitch_clip::compute_clip_pitch_midi(clip, fp)
        .ok_or_else(|| format!("fcpe_failed_for_clip: {clip_id}"))?;

    let pr = clip.playback_rate as f64;
    let pr = if pr.is_finite() && pr > 0.0 { pr } else { 1.0 };

    // 非 Loop 倒放：传入真实消费窗口 [se−len·r, se]（输出在下方整体反转）。
    let (trim_src_start, trim_src_end) = crate::state::clip_pitch_trim_window_sec(clip);
    let mut curve = pitch_clip::trim_and_resample_midi(
        &full_midi,
        fp,
        trim_src_start,
        trim_src_end,
        pr,
        clip_len,
        clip.loop_enabled,
        crate::state::clip_source_media_duration_sec(clip),
        clip.reversed && clip.loop_enabled,
    );

    if clip.reversed && !clip.loop_enabled && !curve.is_empty() {
        // 非 Loop 倒放：曲线整体反转（既有约定）。
        // Loop 模式的倒放方向已在 trim_and_resample_midi 内部按
        // "从 source_end 向下环绕"处理，无需再反转。
        curve.reverse();
    }

    Ok((curve, fp))
}

// ── 选择音高来源 ─────────────────────────────────────────────────────────────

/// 选择导出用的音高数据来源。
///
/// - Compose 轨道：优先使用 track 级曲线（包含 pitch_edit、子轨偏移等）。
/// - 非 Compose 轨道：track 级曲线通常只是全零占位，因此当请求带有
///   `clip_id` 时，自动退回 clip 级读取：MIDI clip 直接展开音符，音频 clip
///   按需运行 FCPE。这样用户无需手动开启 Compose 也能完成导出。
#[cfg(test)]
fn read_pitch_for_export(
    timeline: &TimelineState,
    entry: &MidiExportTrackEntry,
) -> Result<(Vec<f32>, f64), String> {
    read_pitch_for_export_with_basis(timeline, entry)
        .map(|read| (read.values, read.frame_period_ms))
}

/// 与 [read_pitch_for_export] 同一优先级，但把读取依据与真实原点一起带出来。
/// 新导出管线需要据此决定音频单元（track 级与 clip 级覆盖范围不同），并避免
/// 把帧对齐前的 `entry.start_sec` 当作曲线第 0 帧的时间。
/// 是否优先尝试 clip 级音高读取（与旧导出优先级一致，不触发 FCPE）。
pub(crate) fn prefers_clip_pitch_source(
    timeline: &TimelineState,
    entry: &MidiExportTrackEntry,
) -> bool {
    let compose_enabled = timeline
        .tracks
        .iter()
        .find(|track| track.id == entry.root_track_id)
        .map(|track| track.compose_enabled)
        .unwrap_or(false);
    let track_has_pitch = timeline
        .params_by_root_track
        .get(&entry.root_track_id)
        .map(|params| {
            params.pitch_orig.iter().any(|value| *value > 0.0)
                || params.pitch_edit.iter().any(|value| *value > 0.0)
        })
        .unwrap_or(false);
    entry.clip_id.is_some() && (!compose_enabled || !track_has_pitch)
}

pub(crate) fn read_pitch_for_export_with_basis(
    timeline: &TimelineState,
    entry: &MidiExportTrackEntry,
) -> Result<crate::pitch_midi_export::PitchCurveRead, String> {
    use crate::pitch_midi_export::{PitchBasis, PitchCurveRead};

    if prefers_clip_pitch_source(timeline, entry) {
        // clip 级读取失败时继续尝试 track 级数据，避免丢失已有的音高编辑
        // （因此这里刻意只处理 `Ok`，失败落到下面的 track 级路径）。
        if let Ok((values, frame_period_ms)) = read_pitch_for_clip(timeline, entry) {
            let clip_id = entry.clip_id.clone().unwrap_or_default();
            let from_midi_notes = timeline
                .clips
                .iter()
                .find(|clip| clip.id == clip_id)
                .and_then(|clip| clip.pitch_source_notes())
                .is_some();
            let basis = if from_midi_notes {
                PitchBasis::ClipMidiNotes { clip_id }
            } else {
                PitchBasis::ClipAudio { clip_id }
            };
            return Ok(PitchCurveRead {
                values,
                frame_period_ms,
                origin_sec: entry.start_sec,
                basis,
            });
        }
    }

    let (values, frame_period_ms, origin_sec) = read_pitch_for_track(timeline, entry)?;
    Ok(PitchCurveRead {
        values,
        frame_period_ms,
        origin_sec,
        basis: PitchBasis::TrackCurve,
    })
}

// ── 主入口 ────────────────────────────────────────────────────────────────────

/// 轨道名驻留：`midly` 的 `TrackEvent` 要求 `'static` 借用，无法直接借用局部
/// 字符串。按名字驻留后，每个**不同**名字在进程内只泄漏一次 —— 否则每次导出都
/// `Box::leak` 一遍，泄漏量随导出次数无界增长。
fn intern_track_name(name: &str) -> &'static [u8] {
    static INTERNED: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashSet<&'static [u8]>>,
    > = std::sync::OnceLock::new();
    let set = INTERNED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.get(name.as_bytes()) {
        return existing;
    }
    let leaked: &'static [u8] = Box::leak(name.as_bytes().to_vec().into_boxed_slice());
    guard.insert(leaked);
    leaked
}

/// 把一条时间线快照里的音高曲线导出成 MIDI 文件。
///
/// 【调用方必须先克隆一份时间线】导出可能触发 FCPE 音高分析（长素材可达数分钟）；
/// 在持有时间线锁的情况下跑完，会冻结全部命令与 UI 轮询。签名收 `&TimelineState`
/// 正是为了让这条纪律落在调用点上，而不是藏在本函数内部。
pub fn export_pitch_to_midi(
    timeline: &TimelineState,
    request: MidiExportRequest,
) -> serde_json::Value {
    export_pitch_to_midi_with_cancel(timeline, request, &|| false)
}

/// [`export_pitch_to_midi`] with an extra host-provided cancellation probe.
/// The App dialog uses only the process-global flag; the MCP/CLI surfaces pass
/// their request cancellation flag here so a cancelled request stops the GAME
/// inference instead of waiting for the whole export to finish.
pub fn export_pitch_to_midi_with_cancel(
    timeline: &TimelineState,
    request: MidiExportRequest,
    external_cancel: &dyn Fn() -> bool,
) -> serde_json::Value {
    let started = std::time::Instant::now();
    let _export_run = match crate::pitch_midi_export::begin_pitch_midi_export() {
        Ok(run) => run,
        Err(error) => return serde_json::json!({"ok": false, "error": error}),
    };
    let mut timeline = timeline.clone();
    let computed = match crate::pitch_midi_export::compute_pitch_midi_candidates_with_cancel(
        &timeline,
        &request.tracks,
        request.segmentation_mode,
        request.export_slides_as_pitch_bend,
        external_cancel,
    ) {
        Ok(computed) => computed,
        Err(error) => {
            return serde_json::json!({"ok": false, "error": error});
        }
    };

    // 「把导出区域移到 MIDI 开头」：只改写本次导出的时间基准，不改工程数据。
    // Tempo Map 是时间锚定的（绝对秒）；必须连同区域内的变化点一起重定基，
    // 否则音符移了、tick 与 BPM 变速点仍按工程原点积分，时序会全部错位。
    let mut shift_sec = 0.0;
    if request.move_export_region_to_start {
        if let Some((region_start, region_end)) = export_region_window(&request.tracks) {
            shift_sec = region_start;
            if timeline.tempo_map.is_some() {
                timeline.tempo_map = region_tempo_map(
                    &timeline,
                    region_start,
                    region_end,
                    request.bpm,
                    request.beats_per_bar,
                );
            }
        }
    }

    let channels = assign_channels(request.tracks.len());
    let mut midi_tracks: Vec<Vec<TrackEvent<'static>>> =
        Vec::with_capacity(request.tracks.len() + 1);

    // Track 0: Conductor（Tempo Map 感知：变速/变拍/变调写入 meta 事件）
    midi_tracks.push(make_conductor_track(
        &timeline,
        request.bpm,
        request.beats_per_bar,
        &request.base_scale,
    ));
    let tick_converter = TempoTickConverter::new(&timeline, request.bpm);

    let mut any_pitch_data = false;
    let mut note_count = 0usize;

    for (idx, entry) in request.tracks.iter().enumerate() {
        let channel = channels[idx];
        let name_bytes: &'static [u8] = intern_track_name(&entry.name);
        let mut events = vec![TrackEvent {
            delta: delta_u28(0),
            kind: TrackEventKind::Meta(MetaMessage::TrackName(name_bytes)),
        }];
        if let Some(track_candidates) = computed.tracks.get(idx).and_then(Option::as_ref) {
            any_pitch_data = any_pitch_data || track_candidates.has_pitch;
            if track_candidates.has_pitch {
                note_count += track_candidates.candidates.len();
                events.extend(emit_note_events(
                    &track_candidates.candidates,
                    track_candidates.frame_period_ms,
                    track_candidates.origin_sec - shift_sec,
                    channel,
                    &tick_converter,
                    request.export_slides_as_pitch_bend,
                ));
            }
        }
        events.push(TrackEvent {
            delta: delta_u28(0),
            kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
        });
        midi_tracks.push(events);
    }

    if !any_pitch_data {
        let all_no_pitch = request.tracks.iter().all(|entry| {
            timeline
                .params_by_root_track
                .get(&entry.root_track_id)
                .map(|p| {
                    !p.pitch_edit.iter().any(|v| *v > 0.0) && !p.pitch_orig.iter().any(|v| *v > 0.0)
                })
                .unwrap_or(true)
        });
        if all_no_pitch {
            return serde_json::json!({"ok": false, "error": "no_pitch_data"});
        }
    }

    crate::pitch_midi_export::set_pitch_midi_export_encoding_stage();
    let smf = Smf {
        header: Header::new(
            Format::Parallel,
            Timing::Metrical(midly::num::u15::new(TICKS_PER_BEAT)),
        ),
        tracks: midi_tracks,
    };

    let mut file = match fs::File::create(&request.output_path) {
        Ok(f) => f,
        Err(e) => {
            return serde_json::json!({"ok": false, "error": format!("io_error: {}", e)});
        }
    };

    match smf.write_std(&mut file) {
        Ok(_) => {
            let _ = file.flush();
            serde_json::json!({
                "ok": true,
                "outputPath": request.output_path,
                "noteCount": note_count,
                "gameNoteCount": computed.game_note_count,
                "legacyNoteCount": computed.legacy_note_count,
                "gameWindowCount": computed.game_window_count,
                "fallbackRangeCount": computed.fallback_range_count,
                "warnings": computed.warnings,
                "elapsedMs": started.elapsed().as_millis() as u64,
            })
        }
        Err(e) => {
            serde_json::json!({"ok": false, "error": format!("midi_write_error: {}", e)})
        }
    }
}
#[cfg(test)]
mod tests {
    use super::TempoTickConverter;
    use crate::midi_take::PitchSourceState;
    use crate::state::{TempoPointData, TimelineState};

    fn point(id: &str, position_sec: f64, bpm: f64) -> TempoPointData {
        TempoPointData {
            id: id.to_string(),
            position_sec,
            bpm,
            numerator: Some(4),
            denominator: Some(4),
            scale: None,
        }
    }

    fn converter_with(points: &[TempoPointData], fallback_bpm: f64) -> TempoTickConverter {
        let mut timeline = TimelineState::default();
        timeline.tempo_map = Some(points.to_vec());
        TempoTickConverter::new(&timeline, fallback_bpm)
    }

    #[test]
    fn fallback_converts_at_constant_tempo() {
        let converter = TempoTickConverter::new(&TimelineState::default(), 90.0);
        // 90 BPM = 1.5 beat/s × 480 ticks/beat = 720 ticks/s。
        assert_eq!(converter.sec_to_ticks(0.0), 0);
        assert_eq!(converter.sec_to_ticks(1.0), 720);
        assert_eq!(converter.sec_to_ticks(2.5), 1_800);
        assert_eq!(converter.sec_to_ticks(-5.0), 0);
    }

    #[test]
    fn integrates_each_segment_at_its_own_bpm() {
        let points = [
            point("a", 0.0, 120.0),
            point("b", 10.0, 60.0),
            point("c", 20.0, 180.0),
        ];
        let converter = converter_with(&points, 120.0);
        assert_eq!(converter.sec_to_ticks(0.0), 0);
        // 变化点边界处仍按前一段的 BPM 计算。
        assert_eq!(converter.sec_to_ticks(10.0), 9_600);
        assert_eq!(converter.sec_to_ticks(15.0), 12_000);
        assert_eq!(converter.sec_to_ticks(20.0), 14_400);
        assert_eq!(converter.sec_to_ticks(21.0), 15_840);
    }

    #[test]
    fn sorts_points_before_integration() {
        let points = [
            point("c", 20.0, 180.0),
            point("b", 10.0, 60.0),
            point("a", 0.0, 120.0),
        ];
        let converter = converter_with(&points, 120.0);
        assert_eq!(converter.sec_to_ticks(15.0), 12_000);
        assert_eq!(converter.sec_to_ticks(21.0), 15_840);
    }

    #[test]
    fn duplicate_positions_keep_the_last_bpm_after_the_boundary() {
        let points = [
            point("a", 0.0, 120.0),
            point("b", 10.0, 60.0),
            point("b2", 10.0, 180.0),
            point("c", 20.0, 120.0),
        ];
        let converter = converter_with(&points, 120.0);
        assert_eq!(converter.sec_to_ticks(10.0), 9_600);
        assert_eq!(converter.sec_to_ticks(15.0), 16_800);
        assert_eq!(converter.sec_to_ticks(21.0), 24_960);
    }

    #[test]
    fn inserts_fallback_point_when_map_does_not_start_at_zero() {
        let points = [point("a", 5.0, 120.0)];
        let converter = converter_with(&points, 90.0);
        assert_eq!(converter.sec_to_ticks(4.0), 2_880);
        assert_eq!(converter.sec_to_ticks(5.0), 3_600);
        assert_eq!(converter.sec_to_ticks(6.0), 4_560);
    }

    #[test]
    fn non_compose_export_reads_midi_clip_fallback() {
        use super::{read_pitch_for_export, MidiExportTrackEntry, EXPORT_FRAME_PERIOD_MS};
        use crate::midi_import::MidiNoteEvent;

        let mut timeline = TimelineState::default();
        let root_id = timeline.tracks[0].id.clone();
        timeline.ensure_params_for_root(&root_id);
        assert!(timeline.params_by_root_track.contains_key(&root_id));

        let clip_id = timeline.add_clip(
            Some(root_id.clone()),
            Some("MIDI Clip".to_string()),
            Some(0.0),
            Some(2.0),
            None,
        );
        if let Some(clip) = timeline.clips.iter_mut().find(|clip| clip.id == clip_id) {
            clip.midi_note_data = Some(vec![MidiNoteEvent {
                start_sec: 0.5,
                end_sec: 1.0,
                note: 60.0,
                velocity: 100,
                channel: 0,
                muted: false,
                release_velocity: 0,
            }]);
        }

        let entry = MidiExportTrackEntry {
            track_id: root_id.clone(),
            root_track_id: root_id,
            name: "MIDI Clip".to_string(),
            start_sec: 0.0,
            end_sec: 2.0,
            clip_id: Some(clip_id),
        };

        // 即使 Compose 关闭且 track 级曲线为空，也应自动走 clip 级读取。
        let (pitch, fp) = read_pitch_for_export(&timeline, &entry).expect("clip fallback export");
        assert_eq!(fp, EXPORT_FRAME_PERIOD_MS);
        assert!(pitch.iter().any(|value| *value > 0.0));
    }

    /// "复制 MIDI 到剪贴板" 与 "导出 .mid" 必须逐字节同源。
    ///
    /// 钉三件事：字节能被 midly 解析回来；音符数一致；tempo/拍号/调号在
    /// conductor 轨道里（Format 1），而不是被压进唯一轨道。
    #[test]
    fn build_midi_take_bytes_round_trips_through_midly() {
        let notes = vec![
            crate::midi_import::MidiNoteEvent {
                start_sec: 0.0,
                end_sec: 0.5,
                note: 60.0,
                velocity: 100,
                channel: 0,
                muted: false,
                release_velocity: 0,
            },
            crate::midi_import::MidiNoteEvent {
                start_sec: 0.5,
                end_sec: 1.0,
                note: 64.0,
                velocity: 90,
                channel: 0,
                muted: false,
                release_velocity: 0,
            },
        ];
        let mut data = crate::midi_take::MidiTakeData::from_legacy_notes(notes, false, "T".into());
        data.pitch_source = PitchSourceState::default();
        data.source_bpm = 120.0;
        data.ticks_per_beat = 480;
        data.length_sec = 1.0;
        data.tempo_map = vec![crate::midi_take::MidiTempoEvent {
            time_sec: 0.0,
            bpm: 120.0,
        }];
        data.time_signatures = vec![crate::midi_take::MidiTimeSignatureEvent {
            time_sec: 0.0,
            numerator: 3,
            denominator: 4,
        }];
        data.key_signatures = vec![crate::midi_take::MidiKeySignatureEvent {
            time_sec: 0.0,
            sharps_flats: -3,
            minor: true,
        }];

        let bytes = super::build_midi_take_bytes(&data, 120.0).expect("encode");
        let smf = midly::Smf::parse(&bytes).expect("parse");
        assert_eq!(smf.header.format, midly::Format::Parallel);
        assert_eq!(smf.tracks.len(), 2);

        let mut note_on = 0;
        let mut tempos = 0;
        let mut time_sigs = 0;
        let mut key_sigs = 0;
        for track in &smf.tracks {
            for event in track {
                match event.kind {
                    midly::TrackEventKind::Midi {
                        message: midly::MidiMessage::NoteOn { vel, .. },
                        ..
                    } if vel.as_int() > 0 => note_on += 1,
                    midly::TrackEventKind::Meta(midly::MetaMessage::Tempo(_)) => tempos += 1,
                    midly::TrackEventKind::Meta(midly::MetaMessage::TimeSignature(..)) => {
                        time_sigs += 1
                    }
                    midly::TrackEventKind::Meta(midly::MetaMessage::KeySignature(sf, minor)) => {
                        assert_eq!(sf, -3);
                        assert!(minor);
                        key_sigs += 1;
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(note_on, 2);
        assert_eq!(tempos, 1);
        assert_eq!(time_sigs, 1);
        assert_eq!(key_sigs, 1);
    }

    // ── Characterization fixtures for the pitch-curve export path ───────────

    fn event_snapshot(events: &[midly::TrackEvent<'static>]) -> serde_json::Value {
        use midly::{MidiMessage, TrackEventKind};
        let mut tick = 0u64;
        let mut out = Vec::with_capacity(events.len());
        for event in events {
            tick += event.delta.as_int() as u64;
            let body = match &event.kind {
                TrackEventKind::Midi { channel, message } => match message {
                    MidiMessage::ProgramChange { program } => serde_json::json!({
                        "t": tick, "type": "program", "channel": channel.as_int(), "program": program.as_int()
                    }),
                    MidiMessage::Controller { controller, value } => serde_json::json!({
                        "t": tick, "type": "cc", "channel": channel.as_int(),
                        "controller": controller.as_int(), "value": value.as_int()
                    }),
                    MidiMessage::NoteOn { key, vel } => serde_json::json!({
                        "t": tick, "type": "note_on", "channel": channel.as_int(),
                        "key": key.as_int(), "vel": vel.as_int()
                    }),
                    MidiMessage::NoteOff { key, vel } => serde_json::json!({
                        "t": tick, "type": "note_off", "channel": channel.as_int(),
                        "key": key.as_int(), "vel": vel.as_int()
                    }),
                    MidiMessage::PitchBend { bend } => serde_json::json!({
                        "t": tick, "type": "pitch_bend", "channel": channel.as_int(),
                        "bend": bend.0.as_int()
                    }),
                    _ => serde_json::json!({"t": tick, "type": "other"}),
                },
                _ => serde_json::json!({"t": tick, "type": "other"}),
            };
            out.push(body);
        }
        serde_json::Value::Array(out)
    }

    fn export_curve_fixture(values: &[f32]) -> serde_json::Value {
        let timeline = TimelineState::default();
        let converter = TempoTickConverter::new(&timeline, 120.0);
        let candidates = super::collect_legacy_candidates(values, 5.0, 0);
        // 这些 golden 冻结的是「开启弯音轮」路径的完整事件流；默认关闭路径
        // 不写 PitchBend/RPN，由 emit_note_events_without_pitch_bend_writes_only_notes 覆盖。
        let events = super::emit_note_events(&candidates, 5.0, 0.0, 0, &converter, true);
        event_snapshot(&events)
    }

    #[test]
    fn legacy_candidate_slices_keep_global_indices_and_local_smoothing() {
        use super::{collect_legacy_candidates, CandidateOrigin};
        let candidates = collect_legacy_candidates(&[60.0f32; 20], 5.0, 7);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].start_idx, 7);
        assert_eq!(candidates[0].end_idx, 27);
        assert_eq!(candidates[0].origin, CandidateOrigin::Legacy);
        assert_eq!(candidates[0].pitches.len(), 20);
        assert!(candidates[0].pitches.iter().all(|value| *value == 60.0));
        // A candidate generated from a range smooths only that range.
        let narrowed = super::candidate_for_range(
            &[50.0f32, 60.0, 60.0, 60.0, 40.0],
            1,
            4,
            CandidateOrigin::Game,
        )
        .expect("candidate");
        assert_eq!(narrowed.start_idx, 1);
        assert_eq!(narrowed.end_idx, 4);
        assert!(narrowed.pitches.iter().all(|value| *value == 60.0));
        assert_eq!(narrowed.min_pitch, 60.0);
        assert_eq!(narrowed.max_pitch, 60.0);
    }

    #[test]
    fn base_semitone_follows_the_dominant_pitch_not_the_span_midpoint() {
        use super::{candidate_for_range, CandidateOrigin};
        // 60 上唱 40 帧 + 清音边界一帧 24 的八度跌落（FCPE 的典型毛刺）。
        // 旧的 (min + max) / 2 = 42 会把整颗音符写跑调；主音高应是 60。
        let mut values = vec![60.0f32; 40];
        values.push(24.0);
        let candidate = candidate_for_range(&values, 0, values.len(), CandidateOrigin::Game)
            .expect("candidate");
        assert!(
            candidate.min_pitch < 50.0,
            "outlier must still reach min_pitch"
        );
        assert_ne!(
            ((candidate.min_pitch + candidate.max_pitch) / 2.0).round(),
            60.0,
            "the old midpoint rule is the bug being fixed"
        );
        assert_eq!(candidate.base_semitone(), 60);
    }

    #[test]
    fn pitch_bend_range_ignores_a_single_frame_outlier() {
        use super::{candidate_for_range, pitch_bend_range_semitones, CandidateOrigin};
        let mut values = vec![60.0f32; 40];
        values.push(24.0);
        let candidate = candidate_for_range(&values, 0, values.len(), CandidateOrigin::Game)
            .expect("candidate");
        // 42 / 48 两帧毛刺不该把整条轨道顶到 24 半音上限。
        assert_eq!(pitch_bend_range_semitones(&[candidate]), (2, false));
    }

    #[test]
    fn slide_bend_option_keeps_a_wide_glide_in_one_candidate() {
        use super::{collect_legacy_candidates, collect_legacy_candidates_with_options};
        let mut values = vec![60.0f32; 20];
        values.extend((1..=200).map(|i| 60.0 + i as f32 * 0.04));
        values.extend(std::iter::repeat_n(68.0, 20));

        let split = collect_legacy_candidates(&values, 5.0, 0);
        assert!(
            split.len() > 2,
            "default segmentation splits the glide into {} candidates",
            split.len()
        );

        let merged = collect_legacy_candidates_with_options(&values, 5.0, 0, true);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].start_idx, 0);
        assert_eq!(merged[0].end_idx, merged[1].start_idx);
        assert!(merged[1].start_idx >= 200);
        assert!(merged[0].max_pitch - merged[0].min_pitch > 7.0);
        // 主音高取直方图最高票（这条斜坡的 60/68 两端并列 → 取离中位数最近的 60），
        // 量程按 |pitch - base| 的 95 分位算 → 8 个半音。
        assert_eq!(super::pitch_bend_range_semitones(&merged), (8, false));
    }

    #[test]
    fn emit_note_events_without_pitch_bend_writes_only_notes() {
        let wide = super::candidate_for_range(
            &[60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0],
            0,
            7,
            super::CandidateOrigin::Game,
        )
        .expect("wide candidate");
        let converter = TempoTickConverter::new(&TimelineState::default(), 120.0);
        let disabled =
            super::emit_note_events(std::slice::from_ref(&wide), 5.0, 0.0, 0, &converter, false);
        assert!(disabled.iter().any(|event| matches!(
            event.kind,
            midly::TrackEventKind::Midi {
                message: midly::MidiMessage::NoteOn { .. },
                ..
            }
        )));
        assert!(
            disabled.iter().all(|event| !matches!(
                event.kind,
                midly::TrackEventKind::Midi {
                    message: midly::MidiMessage::PitchBend { .. }
                        | midly::MidiMessage::Controller { .. },
                    ..
                }
            )),
            "disabled pitch bend must not emit PitchBend or RPN controllers"
        );

        let enabled = super::emit_note_events(&[wide], 5.0, 0.0, 0, &converter, true);
        assert!(enabled.iter().any(|event| matches!(
            event.kind,
            midly::TrackEventKind::Midi {
                message: midly::MidiMessage::PitchBend { .. },
                ..
            }
        )));
        assert!(enabled.iter().any(|event| matches!(
            event.kind,
            midly::TrackEventKind::Midi {
                message: midly::MidiMessage::Controller { .. },
                ..
            }
        )));
    }

    #[test]
    fn characterization_golden_fixtures() {
        let pattern = [60.0f32, 60.1, 60.2, 60.1, 60.0, 59.9, 59.8, 59.9];
        let mut two_notes = vec![60.0f32; 30];
        two_notes.extend(std::iter::repeat_n(0.0, 20));
        two_notes.extend(std::iter::repeat_n(64.0, 30));
        let cases: [(&str, Vec<f32>); 6] = [
            ("single_tone", vec![60.0f32; 40]),
            (
                "vibrato",
                pattern.iter().copied().cycle().take(192).collect(),
            ),
            ("glide", (0..60).map(|i| 60.0 + i as f32 * 0.02).collect()),
            ("two_notes", two_notes),
            ("same_pitch", vec![60.0f32; 100]),
            ("short_note", vec![60.0f32; 10]),
        ];
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/midi_export");
        for (name, values) in cases {
            let actual = export_curve_fixture(&values);
            let raw = std::fs::read_to_string(dir.join(format!("{name}.json")))
                .unwrap_or_else(|error| panic!("read golden {name}: {error}"));
            let expected: serde_json::Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(actual, expected, "characterization fixture {name} changed");
        }
    }

    #[test]
    fn track_pitch_read_exposes_the_frame_aligned_origin() {
        use super::{read_pitch_for_track, MidiExportTrackEntry};
        let mut timeline = TimelineState::default();
        let root = timeline.tracks[0].id.clone();
        timeline.ensure_params_for_root(&root);
        if let Some(params) = timeline.params_by_root_track.get_mut(&root) {
            params.pitch_orig = vec![60.0; 32];
            params.pitch_edit = vec![0.0; 32];
        }
        let entry = MidiExportTrackEntry {
            track_id: root.clone(),
            root_track_id: root,
            name: "Lead".into(),
            start_sec: 0.007,
            end_sec: 0.100,
            clip_id: None,
        };
        let (_, frame_period_ms, origin_sec) = read_pitch_for_track(&timeline, &entry).unwrap();
        assert_eq!(frame_period_ms, 5.0);
        assert!((origin_sec - 0.005).abs() < 1e-12);
    }

    #[test]
    fn old_export_requests_default_to_auto_segmentation() {
        let request: super::MidiExportRequest = serde_json::from_value(serde_json::json!({
            "outputPath": "out.mid",
            "tracks": [],
            "bpm": 120.0,
            "beatsPerBar": 4,
            "baseScale": "C",
            "projectScaleNotes": []
        }))
        .unwrap();
        assert_eq!(
            request.segmentation_mode,
            super::PitchMidiSegmentationMode::Auto
        );
        assert!(!request.export_slides_as_pitch_bend);
        assert!(!request.move_export_region_to_start);
        let explicit: super::MidiExportRequest = serde_json::from_value(serde_json::json!({
            "outputPath": "out.mid",
            "tracks": [],
            "bpm": 120.0,
            "beatsPerBar": 4,
            "baseScale": "C",
            "projectScaleNotes": [],
            "segmentationMode": "legacy",
            "exportSlidesAsPitchBend": true,
            "moveExportRegionToStart": true
        }))
        .unwrap();
        assert_eq!(
            explicit.segmentation_mode,
            super::PitchMidiSegmentationMode::Legacy
        );
        assert!(explicit.export_slides_as_pitch_bend);
        assert!(explicit.move_export_region_to_start);
    }

    #[test]
    fn export_region_window_spans_all_track_entries() {
        let entry = |start_sec, end_sec| super::MidiExportTrackEntry {
            track_id: "t".into(),
            root_track_id: "t".into(),
            name: "Lead".into(),
            start_sec,
            end_sec,
            clip_id: None,
        };
        assert_eq!(
            super::export_region_window(&[entry(2.0, 3.0), entry(0.5, 1.0)]),
            Some((0.5, 3.0))
        );
        assert_eq!(super::export_region_window(&[]), None);
        assert_eq!(super::export_region_window(&[entry(1.0, 1.0)]), None);
    }

    fn shift_timeline_with_pitch() -> (TimelineState, String) {
        let mut timeline = TimelineState::default();
        let root = timeline.tracks[0].id.clone();
        timeline.ensure_params_for_root(&root);
        if let Some(params) = timeline.params_by_root_track.get_mut(&root) {
            params.pitch_orig = vec![60.0; 800];
            params.pitch_edit = vec![0.0; 800];
        }
        (timeline, root)
    }

    fn parse_shift_fixture(
        path: &std::path::Path,
    ) -> (
        Vec<(u64, u32)>,
        Vec<(u64, u8, u8)>,
        Vec<(u64, i8, bool)>,
        Vec<(usize, u64, u8)>,
        Vec<(usize, u64, u8)>,
    ) {
        let bytes = std::fs::read(path).expect("read midi");
        let smf = midly::Smf::parse(&bytes).expect("parse midi");
        let mut tempos = Vec::new();
        let mut time_signatures = Vec::new();
        let mut key_signatures = Vec::new();
        let mut notes = Vec::new();
        let mut note_offs = Vec::new();
        for (index, track) in smf.tracks.iter().enumerate() {
            let mut tick = 0u64;
            for event in track {
                tick += event.delta.as_int() as u64;
                match &event.kind {
                    midly::TrackEventKind::Meta(midly::MetaMessage::Tempo(us)) => {
                        tempos.push((tick, us.as_int()));
                    }
                    midly::TrackEventKind::Meta(midly::MetaMessage::TimeSignature(
                        numerator,
                        denominator,
                        ..,
                    )) => {
                        time_signatures.push((tick, *numerator, *denominator));
                    }
                    midly::TrackEventKind::Meta(midly::MetaMessage::KeySignature(sf, minor)) => {
                        key_signatures.push((tick, *sf, *minor));
                    }
                    midly::TrackEventKind::Midi {
                        message: midly::MidiMessage::NoteOn { key, vel },
                        ..
                    } if vel.as_int() > 0 => {
                        notes.push((index, tick, key.as_int()));
                    }
                    midly::TrackEventKind::Midi {
                        message: midly::MidiMessage::NoteOff { key, .. },
                        ..
                    } => {
                        note_offs.push((index, tick, key.as_int()));
                    }
                    _ => {}
                }
            }
        }
        (tempos, time_signatures, key_signatures, notes, note_offs)
    }

    #[test]
    fn move_region_to_start_rebases_notes_and_the_region_tempo_map() {
        let (timeline, root) = shift_timeline_with_pitch();
        let mut timeline = timeline;
        timeline.tempo_map = Some(vec![
            TempoPointData {
                id: "p0".into(),
                position_sec: 0.0,
                bpm: 120.0,
                numerator: Some(4),
                denominator: Some(4),
                scale: None,
            },
            TempoPointData {
                id: "p1".into(),
                position_sec: 0.5,
                bpm: 60.0,
                numerator: Some(3),
                denominator: Some(4),
                scale: Some(crate::state::TempoScaleData {
                    key: Some("G".into()),
                    name: None,
                    notes: None,
                }),
            },
            TempoPointData {
                id: "p2".into(),
                position_sec: 1.5,
                bpm: 240.0,
                numerator: Some(5),
                denominator: Some(8),
                scale: None,
            },
            TempoPointData {
                id: "p3".into(),
                position_sec: 2.5,
                bpm: 180.0,
                numerator: Some(4),
                denominator: Some(4),
                scale: None,
            },
        ]);
        let dir = std::env::temp_dir().join(format!("hfs-pitch-midi-shift-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let make_request =
            |file: &str, move_export_region_to_start: bool| super::MidiExportRequest {
                output_path: dir.join(file).to_string_lossy().to_string(),
                tracks: vec![super::MidiExportTrackEntry {
                    track_id: root.clone(),
                    root_track_id: root.clone(),
                    name: "Lead".into(),
                    start_sec: 1.0,
                    end_sec: 2.0,
                    clip_id: None,
                }],
                bpm: 120.0,
                beats_per_bar: 4,
                base_scale: "C".into(),
                project_scale_notes: vec![],
                segmentation_mode: super::PitchMidiSegmentationMode::Legacy,
                export_slides_as_pitch_bend: false,
                move_export_region_to_start,
            };

        let shifted = super::export_pitch_to_midi(&timeline, make_request("shifted.mid", true));
        assert_eq!(shifted["ok"], true, "{shifted}");
        let (tempos, time_signatures, key_signatures, notes, note_offs) =
            parse_shift_fixture(&dir.join("shifted.mid"));
        // 区域起点生效的 60 BPM / 3/4 / G 大调成为 tick 0 的初始状态；
        // 1.5s 的 240 BPM / 5/8 平移到 0.5s，按 60 BPM 积分到 tick 240。
        assert_eq!(tempos, vec![(0, 1_000_000), (240, 250_000)]);
        assert_eq!(time_signatures, vec![(0, 3, 2), (240, 5, 3)]);
        assert_eq!(key_signatures, vec![(0, 1, false)]);
        // 区域外的 2.5s 变化点（180 BPM）不写出。
        assert_eq!(notes, vec![(1, 0, 60)]);
        // 1.0s 的收尾按新基准积分：0.5s @60BPM → 240 tick，再 0.5s @240BPM → +960。
        assert_eq!(note_offs, vec![(1, 1200, 60)]);

        let absolute = super::export_pitch_to_midi(&timeline, make_request("absolute.mid", false));
        assert_eq!(absolute["ok"], true, "{absolute}");
        let (tempos, _, _, notes, note_offs) = parse_shift_fixture(&dir.join("absolute.mid"));
        // 关闭选项：保持工程绝对时间 —— 1.0s 处是 720 tick，完整 Tempo Map 照旧。
        assert_eq!(notes, vec![(1, 720, 60)]);
        assert_eq!(note_offs, vec![(1, 1920, 60)]);
        assert_eq!(tempos.len(), 4);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn move_region_to_start_without_tempo_map_starts_from_zero_at_fallback_bpm() {
        let (mut timeline, root) = shift_timeline_with_pitch();
        timeline.tempo_map = None;
        let dir =
            std::env::temp_dir().join(format!("hfs-pitch-midi-shift-nomap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let request = super::MidiExportRequest {
            output_path: dir.join("shifted.mid").to_string_lossy().to_string(),
            tracks: vec![super::MidiExportTrackEntry {
                track_id: root.clone(),
                root_track_id: root,
                name: "Lead".into(),
                start_sec: 1.0,
                end_sec: 1.5,
                clip_id: None,
            }],
            bpm: 120.0,
            beats_per_bar: 4,
            base_scale: "C".into(),
            project_scale_notes: vec![],
            segmentation_mode: super::PitchMidiSegmentationMode::Legacy,
            export_slides_as_pitch_bend: false,
            move_export_region_to_start: true,
        };
        let result = super::export_pitch_to_midi(&timeline, request);
        assert_eq!(result["ok"], true, "{result}");
        let (tempos, _, _, notes, note_offs) = parse_shift_fixture(&dir.join("shifted.mid"));
        assert_eq!(tempos, vec![(0, 500_000)]);
        assert_eq!(notes, vec![(1, 0, 60)]);
        assert_eq!(note_offs, vec![(1, 480, 60)]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
