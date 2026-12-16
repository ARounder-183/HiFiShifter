//! MIDI 试听：只用于编辑参考的轻量合成。
//!
//! 这里没有采样器、没有 GM 还原、没有外部插件调用。它只回答一个问题：
//! “这一段 MIDI 大致是什么旋律/和声？”因此合成器故意保持极简（正弦/三角/锯齿），
//! 默认低音量，并且与 mixdown、导出、渲染缓存完全隔离。
//!
//! 合成是无状态的：第 n 帧的相位由“该帧相对音符起点的秒数”直接求出，
//! 不保存振荡器/包络状态。这样 seek、loop、块边界都不会留下尾音或爆音，
//! 也满足音频线程“无分配、无锁”的要求。

use crate::fade_curves::{global_fade_lut, sample_fade_lut, FADE_LUT_SIZE};
use crate::midi_take::{MidiExpressionKind, MidiPreviewTimbre, MidiTakeData};
use crate::state::{clip_loop_period_sec, clip_playback_window_sec, TimelineState};
use std::sync::Arc;

#[derive(Debug, Clone, Default)]
pub struct MidiPreviewSchedule {
    pub clips: Vec<MidiPreviewClip>,
}

#[derive(Debug, Clone)]
pub struct MidiPreviewClip {
    pub clip_id: String,
    /// 工程时间轴起点（秒）。
    pub start_sec: f64,
    pub length_sec: f64,
    /// 源域消费窗口与方向。
    pub source_start_sec: f64,
    pub source_end_sec: f64,
    pub playback_rate: f64,
    pub reversed: bool,
    pub loop_enabled: bool,
    pub loop_period_sec: Option<f64>,
    pub notes: Vec<PreviewNote>,
    pub settings: crate::midi_take::MidiPreviewSettings,
    /// Clip 的 item × take 增益，再乘轨道父链增益。
    pub gain: f32,
    /// 有效淡入/淡出（自动交叉淡化优先，与音频渲染同口径）。
    pub fade_in_sec: f64,
    pub fade_out_sec: f64,
    pub fade_in_lut: Option<Arc<Vec<f32>>>,
    pub fade_out_lut: Option<Arc<Vec<f32>>>,
}

#[derive(Debug, Clone)]
pub struct PreviewNote {
    pub start_sec: f64,
    pub end_sec: f64,
    pub note: f32,
    pub velocity: u8,
    pub channel: u8,
    /// 同一通道的弯音事件，时间已换算为相对音符播放起点的秒数。
    ///
    /// 正放时从 start_sec 计；倒放时从 end_sec 计。Loop 下按回绕周期取模，
    /// 因此跨过循环边界的音符也能拿到正确的前一圈弯音状态。
    pub bends: Vec<(f64, f32)>,
    /// 音符起点处已经生效的弯音值（没有事件时为 0）。
    pub initial_bend: f32,
}

impl MidiPreviewSchedule {
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty()
    }

    /// 从时间线收集启用试听的 MIDI Take。
    ///
    /// 只读 role 无关：音高参考也可以试听，但默认关闭；普通 MIDI Take 默认开启。
    /// 这里同时消费 Clip 的 item/take 增益、静音、轨道父链静音/solo、有效淡变、
    /// Loop/倒放/速率/裁剪窗口。MIDI Take 因此不是一套“旁路参数”，而是与音频
    /// Clip 共用同一组时间轴属性。
    pub fn from_timeline(timeline: &TimelineState) -> Self {
        let track_outputs = crate::state::compute_track_output_gains(&timeline.tracks);
        let mut clips = Vec::new();
        for clip in &timeline.clips {
            if clip.muted {
                continue;
            }
            let Some(data) = clip.midi_take.as_ref() else {
                continue;
            };
            if !data.preview.enabled || data.notes.is_empty() {
                continue;
            }
            let track_output = track_outputs.get(&clip.track_id).copied().unwrap_or(
                crate::state::TrackOutputGain {
                    gain: 1.0,
                    muted: false,
                    solo_ok: true,
                },
            );
            if track_output.muted || !track_output.solo_ok {
                continue;
            }
            let gain = crate::gain::clamp_gain(clip.audible_gain() * track_output.gain);
            if gain <= 0.0 {
                continue;
            }
            let length = clip.length_sec.max(0.0);
            if !(length.is_finite() && length > 1e-9) {
                continue;
            }
            let rate = if clip.playback_rate.is_finite() && clip.playback_rate > 1e-6 {
                clip.playback_rate as f64
            } else {
                1.0
            };
            let (source_start_sec, source_end_sec) = clip_playback_window_sec(clip);
            let loop_period_sec = clip
                .loop_enabled
                .then(|| clip_loop_period_sec(clip))
                .flatten()
                .or_else(|| {
                    clip.loop_enabled
                        .then_some((source_end_sec - source_start_sec).abs())
                })
                .filter(|value| value.is_finite() && *value > 1e-9);
            let loop_enabled = clip.loop_enabled && loop_period_sec.is_some();
            let fade_in_sec = clip.effective_fade_in_sec().clamp(0.0, length);
            let fade_out_sec = clip.effective_fade_out_sec().clamp(0.0, length);
            let fade_in_lut = (fade_in_sec > 1e-9)
                .then(|| global_fade_lut(clip.fade_in_shape, clip.fade_in_dir, false));
            let fade_out_lut = (fade_out_sec > 1e-9)
                .then(|| global_fade_lut(clip.fade_out_shape, clip.fade_out_dir, true));
            // 通道掩码只影响试听：音符本身仍留在 data.notes 里，编辑器照常显示。
            let notes = data
                .notes
                .iter()
                .filter(|note| !note.muted && data.preview.channel_enabled(note.channel))
                .map(|note| {
                    let (bends, initial_bend) =
                        preview_bends(data, note, clip.reversed, loop_period_sec);
                    PreviewNote {
                        start_sec: note.start_sec,
                        end_sec: note.end_sec,
                        note: note.note,
                        velocity: note.velocity,
                        channel: note.channel,
                        bends,
                        initial_bend,
                    }
                })
                .collect();
            clips.push(MidiPreviewClip {
                clip_id: clip.id.clone(),
                start_sec: clip.start_sec.max(0.0),
                length_sec: length,
                source_start_sec,
                source_end_sec,
                playback_rate: rate,
                reversed: clip.reversed,
                loop_enabled,
                loop_period_sec,
                notes,
                settings: data.preview,
                gain,
                fade_in_sec,
                fade_out_sec,
                fade_in_lut,
                fade_out_lut,
            });
        }
        Self { clips }
    }
}

/// 把一条音符的表情事件换算到“相对音符播放起点”的坐标系。
fn preview_bends(
    data: &MidiTakeData,
    note: &crate::midi_import::MidiNoteEvent,
    reversed: bool,
    cycle: Option<f64>,
) -> (Vec<(f64, f32)>, f32) {
    let channel = note.channel.min(15);
    let range = data.pitch_bend_ranges[channel as usize];
    let note_len = (note.end_sec - note.start_sec).max(0.0);
    let semitones = |value: i16| -> f32 { (value as f32 / 8192.0 * range).clamp(-96.0, 96.0) };
    let mut bends = Vec::new();
    for event in &data.expression {
        let MidiExpressionKind::PitchBend {
            channel: event_channel,
            value,
        } = event.kind
        else {
            continue;
        };
        if event_channel != channel {
            continue;
        }
        let offset = if reversed {
            note.end_sec - event.time_sec
        } else {
            event.time_sec - note.start_sec
        };
        let offset = match cycle {
            Some(cycle) => offset.rem_euclid(cycle),
            None => offset,
        };
        if offset >= -1e-9 && offset <= note_len + 1e-9 {
            bends.push((offset.max(0.0), semitones(value)));
        }
    }
    bends.sort_by(|a, b| a.0.total_cmp(&b.0));
    // 起点处已生效的弯音：正放取音符起点之前最近的一条；倒放取音符终点之前
    // 最近的一条（倒放从终点开始向下读源）。Loop 下若没有“之前”的事件，
    // 取整圈最后一条，避免循环接缝处弯音突然归零。
    let reference = if reversed {
        note.end_sec
    } else {
        note.start_sec
    };
    let before = data
        .expression
        .iter()
        .filter(|event| event.time_sec <= reference + 1e-9)
        .filter_map(|event| match event.kind {
            MidiExpressionKind::PitchBend {
                channel: event_channel,
                value,
            } if event_channel == channel => Some(semitones(value)),
            _ => None,
        })
        // `next_back` 从尾部起跳；`last` 在 DoubleEndedIterator 上会扫完整条链。
        .next_back();
    let initial_bend = before.unwrap_or_else(|| {
        if cycle.is_some() {
            data.expression
                .iter()
                .filter_map(|event| match event.kind {
                    MidiExpressionKind::PitchBend {
                        channel: event_channel,
                        value,
                    } if event_channel == channel => Some(semitones(value)),
                    _ => None,
                })
                .next_back()
                .unwrap_or(0.0)
        } else {
            0.0
        }
    });
    (bends, initial_bend)
}

#[inline]
fn midi_freq(note: f32) -> f32 {
    440.0 * 2.0_f32.powf((note - 69.0) / 12.0)
}

#[inline]
fn gain_from_db(db: f32) -> f32 {
    if db.is_finite() {
        10.0_f32.powf(db / 20.0)
    } else {
        0.0
    }
}

/// 源域时间映射（与音频 clip 的 Loop/倒放/速率语义同构）。
fn source_time(clip: &MidiPreviewClip, local_sec: f64) -> Option<f64> {
    let rate = clip.playback_rate.max(1e-6);
    if let Some(total) = clip
        .loop_period_sec
        .filter(|value| value.is_finite() && *value > 1e-9)
        .filter(|_| clip.loop_enabled)
    {
        let anchored = if clip.reversed {
            // 与音频路径 / place_note_occurrence_in_loop 同约定：倒放锚点先
            // clamp 到内容总时长，再做 floor_mod；否则超界 source_end 会让
            // 试听与时间轴音符块错开一个固定相位。
            clip.source_end_sec.min(total) - local_sec * rate
        } else {
            clip.source_start_sec + local_sec * rate
        };
        return Some(anchored.rem_euclid(total));
    }
    let span = (clip.source_end_sec - clip.source_start_sec).abs().max(0.0);
    if span <= 1e-9 {
        return None;
    }
    let rel = (local_sec * rate).min(span);
    Some(if clip.reversed {
        clip.source_end_sec - rel
    } else {
        clip.source_start_sec + rel
    })
}

/// 一条音符在某一帧的年龄，**两个域各一份**。
///
/// 【为什么必须分开】`clip.playback_rate` 是「源时间 → 工程时间」的映射：
/// rate = 2 表示源域 2 秒的内容在工程域 1 秒内播完。
///
/// - 振荡器相位与 ADSR 是**真实听到的时间**，只能用 `play_age`；
/// - 弯音事件的 offset 存在源域（`MidiExpressionEvent::time_sec`），
///   查表只能用 `source_age`。
///
/// 旧实现只有一个「源域年龄」，并且把它直接乘进了相位：rate = 2 时相位每
/// 真实秒前进 2 秒 ⇒ 频率翻倍（听上去高八度），rate = 0.5 时低八度。用户拉伸
/// 片段本意是改时间映射，却被顺手变了调 —— 这正是本轮要修的。
#[derive(Debug, Clone, Copy)]
struct NoteAge {
    /// 源域年龄：用于查弯音事件（bends 的 offset 是源域秒）。
    source_age: f64,
    /// 真实播放年龄：用于相位与 ADSR。
    play_age: f64,
    /// 真实播放时长：用于 release 与年龄夹取。
    play_length: f64,
}

/// 当前源位置落在这条音符内部的“播放年龄”；不在音符内返回 None。
///
/// Loop 使用圆周距离而不是简单的区间包含：一个横跨回绕边界的音符
/// （例如 9..11 秒、周期 10 秒）在下一圈开头仍应继续响，而不是被边界截断。
fn note_age(clip: &MidiPreviewClip, src_sec: f64, note: &PreviewNote) -> Option<NoteAge> {
    let len = note.end_sec - note.start_sec;
    if !(len > 1e-9) {
        return None;
    }
    let rate = clip.playback_rate.max(1e-6);
    let source_age = if clip.loop_enabled {
        let cycle = clip.loop_period_sec?;
        if !(cycle > 1e-9) {
            return None;
        }
        let age = if clip.reversed {
            (note.end_sec - src_sec).rem_euclid(cycle)
        } else {
            (src_sec - note.start_sec).rem_euclid(cycle)
        };
        if age < len || len >= cycle - 1e-9 {
            age
        } else {
            return None;
        }
    } else {
        let age = if clip.reversed {
            note.end_sec - src_sec
        } else {
            src_sec - note.start_sec
        };
        if age < 0.0 || age >= len {
            return None;
        }
        age
    };
    Some(NoteAge {
        source_age,
        play_age: source_age / rate,
        play_length: len / rate,
    })
}

fn voice_sample(note: &PreviewNote, age: NoteAge, timbre: MidiPreviewTimbre) -> f32 {
    let length = age.play_length.max(1e-6);
    let play_age = age.play_age.clamp(0.0, length);
    let remain = (length - play_age).max(0.0);
    // ADSR：5ms attack、60ms decay -> 0.7、末 30ms release。全部由时间直接求值。
    let attack = (play_age / 0.005).min(1.0) as f32;
    let decay = if play_age < 0.065 {
        1.0 - 0.3 * ((play_age - 0.005).max(0.0) / 0.06) as f32
    } else {
        0.7
    };
    let release = (remain / 0.03).min(1.0) as f32;
    let env = attack * decay * release;
    let velocity = (note.velocity as f32 / 127.0).max(0.02);
    // 弯音表在**源域**：事件时间是源域秒，不能拿真实播放年龄去比。
    let bend = note
        .bends
        .iter()
        .take_while(|(time, _)| *time <= age.source_age + 1e-9)
        .last()
        .map(|(_, semitones)| *semitones)
        .unwrap_or(note.initial_bend);
    let freq = midi_freq(note.note + bend);
    // 相位在**真实播放域**：拉伸只改时长，不改音高。
    let phase = std::f64::consts::TAU * freq as f64 * play_age;
    let wave = match timbre {
        MidiPreviewTimbre::SoftSine => phase.sin() as f32,
        MidiPreviewTimbre::Triangle => (2.0 / std::f64::consts::PI * phase.sin().asin()) as f32,
        MidiPreviewTimbre::Saw => {
            let x = phase / std::f64::consts::TAU;
            (2.0 * (x - (x + 0.5).floor())) as f32
        }
    };
    (wave * env * velocity * 0.25).clamp(-1.0, 1.0)
}

/// Clip 有效淡变在局部秒处的增益。
fn clip_fade_gain(clip: &MidiPreviewClip, local_sec: f64, sample_rate: u32) -> f32 {
    let mut gain = 1.0f32;
    let frame = 1.0 / sample_rate.max(1) as f64;
    if clip.fade_in_sec > 1e-9 && local_sec < clip.fade_in_sec {
        let progress = ((local_sec + frame) / clip.fade_in_sec).clamp(0.0, 1.0);
        gain *= match clip.fade_in_lut.as_deref() {
            Some(lut) => sample_fade_lut(lut, progress * FADE_LUT_SIZE as f64),
            None => progress as f32,
        };
    }
    if clip.fade_out_sec > 1e-9 {
        let zone_start = (clip.length_sec - clip.fade_out_sec).max(0.0);
        if local_sec >= zone_start {
            let progress = ((local_sec - zone_start + frame) / clip.fade_out_sec).clamp(0.0, 1.0);
            gain *= match clip.fade_out_lut.as_deref() {
                Some(lut) => sample_fade_lut(lut, progress * FADE_LUT_SIZE as f64),
                None => 1.0 - progress as f32,
            };
        }
    }
    gain
}

/// 单帧的试听样本（所有 Clip 共用，避免 interleaved/planar 两条路径各写一份）。
fn frame_sample(clip: &MidiPreviewClip, local_sec: f64, sample_rate: u32) -> f32 {
    let fade_gain = clip_fade_gain(clip, local_sec, sample_rate);
    if fade_gain <= 0.0 {
        return 0.0;
    }
    let Some(src) = source_time(clip, local_sec) else {
        return 0.0;
    };
    let mut sample = 0.0f32;
    let mut voices = 0u16;
    for note in &clip.notes {
        if voices >= clip.settings.polyphony.max(1) {
            break;
        }
        if let Some(age) = note_age(clip, src, note) {
            voices = voices.saturating_add(1);
            sample += voice_sample(note, age, clip.settings.timbre);
        }
    }
    sample * fade_gain
}

/// 把一个立体声 interleaved 块叠加试听。pos0/pos1 是工程帧。
pub fn mix_into_interleaved(
    scratch: &mut [f32],
    schedule: &MidiPreviewSchedule,
    pos0: u64,
    pos1: u64,
    sample_rate: u32,
) {
    if schedule.is_empty() || sample_rate == 0 || pos1 <= pos0 {
        return;
    }
    let sr = sample_rate as f64;
    let frames = (pos1 - pos0) as usize;
    if scratch.len() < frames * 2 {
        return;
    }
    for clip in &schedule.clips {
        let start = (clip.start_sec * sr).round() as u64;
        let end = ((clip.start_sec + clip.length_sec) * sr).round() as u64;
        let overlap_start = start.max(pos0);
        let overlap_end = end.min(pos1);
        if overlap_end <= overlap_start {
            continue;
        }
        let gain = gain_from_db(clip.settings.gain_db) * clip.gain;
        if gain <= 0.0 {
            continue;
        }
        for frame in overlap_start..overlap_end {
            let local = (frame - start) as f64 / sr;
            let sample = frame_sample(clip, local, sample_rate);
            if sample == 0.0 {
                continue;
            }
            let idx = (frame - pos0) as usize * 2;
            if idx + 1 < scratch.len() {
                scratch[idx] += sample * gain;
                scratch[idx + 1] += sample * gain;
            }
        }
    }
}

/// 插件输出面：直接写前两个声道平面。planes 可为单声道。
pub fn mix_into_planar(
    planes: [*mut f32; 2],
    frames: usize,
    schedule: &MidiPreviewSchedule,
    pos0: u64,
    pos1: u64,
    sample_rate: u32,
) {
    if schedule.is_empty() || sample_rate == 0 || frames == 0 || pos1 <= pos0 {
        return;
    }
    let sr = sample_rate as f64;
    for clip in &schedule.clips {
        let start = (clip.start_sec * sr).round() as u64;
        let end = ((clip.start_sec + clip.length_sec) * sr).round() as u64;
        let overlap_start = start.max(pos0);
        let overlap_end = end.min(pos1);
        if overlap_end <= overlap_start {
            continue;
        }
        let gain = gain_from_db(clip.settings.gain_db) * clip.gain;
        if gain <= 0.0 {
            continue;
        }
        for frame in overlap_start..overlap_end {
            let local = (frame - start) as f64 / sr;
            let sample = frame_sample(clip, local, sample_rate);
            if sample == 0.0 {
                continue;
            }
            let out = (frame - pos0) as usize;
            if out >= frames {
                continue;
            }
            for plane in planes.iter().filter(|plane| !plane.is_null()) {
                // SAFETY: 调用方保证每个非空平面至少可写 frames 帧。
                unsafe {
                    *plane.add(out) += sample * gain;
                }
            }
        }
    }
}

/// 从单个 MIDI Take 构建一条独立试听轨（预览编辑器/测试用）。
pub fn clip_from_take(
    clip_id: String,
    start_sec: f64,
    length_sec: f64,
    data: &MidiTakeData,
) -> Option<MidiPreviewClip> {
    if !data.preview.enabled || data.notes.is_empty() {
        return None;
    }
    let content_length = data.effective_length_sec().max(length_sec).max(0.1);
    Some(MidiPreviewClip {
        clip_id,
        start_sec,
        length_sec,
        source_start_sec: 0.0,
        source_end_sec: content_length,
        playback_rate: 1.0,
        reversed: false,
        loop_enabled: false,
        loop_period_sec: Some(content_length),
        notes: data
            .notes
            .iter()
            // 与时间线试听同一套通道掩码：编辑器里听到的与播放时听到的必须是同一批音符。
            .filter(|note| !note.muted && data.preview.channel_enabled(note.channel))
            .map(|note| {
                // 【与时间线试听同一套弯音语义】只读模式/测试会走这个入口；如果这里
                // 丢掉 expression，同一份数据在编辑器试听与时间线试听里会差一条弯音。
                let (bends, initial_bend) = preview_bends(data, note, false, Some(content_length));
                PreviewNote {
                    start_sec: note.start_sec,
                    end_sec: note.end_sec,
                    note: note.note,
                    velocity: note.velocity,
                    channel: note.channel,
                    bends,
                    initial_bend,
                }
            })
            .collect(),
        settings: data.preview,
        gain: 1.0,
        fade_in_sec: 0.0,
        fade_out_sec: 0.0,
        fade_in_lut: None,
        fade_out_lut: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi_import::MidiNoteEvent;
    use crate::midi_take::{MidiTakeData, PitchSourceState};

    fn note() -> MidiNoteEvent {
        MidiNoteEvent {
            start_sec: 0.0,
            end_sec: 0.2,
            note: 69.0,
            velocity: 127,
            channel: 0,
            muted: false,
            release_velocity: 0,
        }
    }

    fn clip_for(data: &MidiTakeData) -> MidiPreviewClip {
        let mut clip = clip_from_take("c".into(), 0.0, 1.0, data).unwrap();
        clip.settings.enabled = true;
        clip
    }

    #[test]
    fn preview_mixes_only_when_enabled() {
        let mut data = MidiTakeData::new_midi_take(vec![note()], 1.0, "x".into());
        data.preview.enabled = true;
        let schedule = MidiPreviewSchedule {
            clips: vec![clip_for(&data)],
        };
        let mut out = vec![0.0f32; 4800];
        mix_into_interleaved(&mut out, &schedule, 0, 2400, 48_000);
        assert!(out.iter().any(|v| v.abs() > 1e-6));
        data.preview.enabled = false;
        assert!(clip_from_take("c".into(), 0.0, 1.0, &data).is_none());
    }

    #[test]
    fn preview_is_silent_before_the_note() {
        let mut data = MidiTakeData::new_midi_take(vec![note()], 1.0, "x".into());
        data.preview.enabled = true;
        let schedule = MidiPreviewSchedule {
            clips: vec![clip_from_take("c".into(), 1.0, 1.0, &data).unwrap()],
        };
        let mut out = vec![0.0f32; 4800];
        mix_into_interleaved(&mut out, &schedule, 0, 2400, 48_000);
        assert!(out.iter().all(|v| v.abs() < 1e-9));
    }

    /// 通道掩码只影响试听：被关掉的通道不出声，但音符本身仍在数据里。
    #[test]
    fn preview_channel_mask_silences_only_the_masked_channel() {
        let mut data = MidiTakeData::new_midi_take(vec![note()], 1.0, "x".into());
        data.preview.enabled = true;
        data.preview.channels = 0xffff;
        assert_eq!(
            clip_from_take("c".into(), 0.0, 1.0, &data)
                .expect("audible")
                .notes
                .len(),
            1
        );
        data.preview.channels = 0xfffe; // 关掉通道 0
        assert!(
            clip_from_take("c".into(), 0.0, 1.0, &data)
                .expect("clip still exists")
                .notes
                .is_empty(),
            "masked channel must not reach the mixer"
        );
        assert_eq!(data.notes.len(), 1, "the note itself must survive");
    }

    #[test]
    fn preview_respects_clip_gain_and_mute() {
        let mut data = MidiTakeData::new_midi_take(vec![note()], 1.0, "x".into());
        data.preview.enabled = true;
        let mut clip = clip_for(&data);
        clip.gain = 0.0;
        let schedule = MidiPreviewSchedule { clips: vec![clip] };
        let mut out = vec![0.0f32; 4800];
        mix_into_interleaved(&mut out, &schedule, 0, 2400, 48_000);
        assert!(out.iter().all(|v| v.abs() < 1e-9));
    }

    #[test]
    fn preview_loop_repeats_notes_and_carries_across_the_wrap() {
        let note = MidiNoteEvent {
            start_sec: 0.0,
            end_sec: 0.1,
            note: 60.0,
            velocity: 127,
            channel: 0,
            muted: false,
            release_velocity: 0,
        };
        let mut data = MidiTakeData::new_midi_take(vec![note], 0.2, "x".into());
        data.preview.enabled = true;
        let mut clip = clip_for(&data);
        clip.length_sec = 0.6;
        clip.loop_enabled = true;
        clip.loop_period_sec = Some(0.2);
        clip.source_start_sec = 0.0;
        clip.source_end_sec = 0.2;
        let schedule = MidiPreviewSchedule { clips: vec![clip] };
        let mut out = vec![0.0f32; 28_800];
        mix_into_interleaved(&mut out, &schedule, 0, 14_400, 48_000);
        let first = out[..4_800].iter().any(|v| v.abs() > 1e-6);
        let second = out[4_800..9_600].iter().any(|v| v.abs() > 1e-6);
        assert!(first && second, "each loop cycle must sound");
    }

    /// 用过零点的间隔中位数估计基频（单音正弦足够）。
    ///
    /// 【为什么是间隔中位数】计数法在 1 秒窗口里只有 ±1 个周期的分辨率，
    /// 而我们要分辨的是「有没有翻八度」（220 / 440 / 880Hz），间隔中位数
    /// 在小数帧上插值，误差远小于 2Hz。
    fn estimate_frequency(samples: &[f32], sample_rate: f64) -> f64 {
        let mut crossings: Vec<f64> = Vec::new();
        for index in 1..samples.len() {
            let previous = samples[index - 1] as f64;
            let current = samples[index] as f64;
            if previous <= 0.0 && current > 0.0 {
                let fraction = (0.0 - previous) / (current - previous);
                crossings.push(index as f64 - 1.0 + fraction);
            }
        }
        assert!(crossings.len() > 8, "过零点太少，无法估计频率");
        let mut periods: Vec<f64> = crossings.windows(2).map(|pair| pair[1] - pair[0]).collect();
        periods.sort_by(f64::total_cmp);
        let median = periods[periods.len() / 2];
        sample_rate / median
    }

    fn sustained_note(seconds: f64) -> MidiNoteEvent {
        MidiNoteEvent {
            start_sec: 0.0,
            end_sec: seconds,
            note: 69.0,
            velocity: 127,
            channel: 0,
            muted: false,
            release_velocity: 0,
        }
    }

    /// **拉伸片段不改变试听音高。**
    ///
    /// 【为什么这是硬要求】`clip.playback_rate` 是「源时间 → 工程时间」的映射。
    /// 用户 Alt+拖片段边缘把 4 秒的内容拉成 8 秒，期待的是「同样的音，慢一倍」；
    /// 旧实现把源域年龄直接乘进相位，于是听到的是低八度。
    #[test]
    fn the_preview_pitch_is_independent_of_the_playback_rate() {
        for rate in [0.5_f64, 1.0, 2.0] {
            let mut data = MidiTakeData::new_midi_take(vec![sustained_note(4.0)], 4.0, "x".into());
            data.preview.enabled = true;
            data.preview.gain_db = 0.0;
            let mut clip = clip_for(&data);
            clip.length_sec = 4.0 / rate;
            clip.source_start_sec = 0.0;
            clip.source_end_sec = 4.0;
            clip.playback_rate = rate;
            let schedule = MidiPreviewSchedule { clips: vec![clip] };
            let frames = 48_000usize;
            let mut out = vec![0.0f32; frames * 2];
            mix_into_interleaved(&mut out, &schedule, 0, frames as u64, 48_000);
            let mono: Vec<f32> = out.chunks(2).map(|pair| pair[0]).collect();
            let frequency = estimate_frequency(&mono, 48_000.0);
            assert!(
                (frequency - 440.0).abs() < 2.0,
                "rate={rate} 时基频 {frequency:.2}Hz 偏离 440Hz：拉伸不该变调"
            );
        }
    }

    /// 拉伸改变的是**时长**：rate = 2 时 1 秒的音符只响 0.5 秒。
    #[test]
    fn the_preview_duration_follows_the_playback_rate() {
        for (rate, sounding_at_sec, silent_at_sec) in [
            (1.0_f64, 0.5_f64, 1.2_f64),
            (2.0, 0.25, 0.7),
            (0.5, 0.5, 2.4),
        ] {
            let mut data = MidiTakeData::new_midi_take(vec![sustained_note(1.0)], 1.0, "x".into());
            data.preview.enabled = true;
            data.preview.gain_db = 0.0;
            let mut clip = clip_for(&data);
            clip.length_sec = 3.0;
            clip.source_start_sec = 0.0;
            clip.source_end_sec = 1.0;
            clip.playback_rate = rate;
            let schedule = MidiPreviewSchedule { clips: vec![clip] };
            let frames = 3 * 48_000usize;
            let mut out = vec![0.0f32; frames * 2];
            mix_into_interleaved(&mut out, &schedule, 0, frames as u64, 48_000);
            let mono: Vec<f32> = out.chunks(2).map(|pair| pair[0]).collect();
            let at = |sec: f64| (sec * 48_000.0) as usize;
            let sounding = &mono[at(sounding_at_sec)..at(sounding_at_sec) + 480];
            assert!(
                sounding.iter().any(|value| value.abs() > 1e-3),
                "rate={rate} 时 {sounding_at_sec}s 处应当还在响"
            );
            let silent = &mono[at(silent_at_sec)..at(silent_at_sec) + 480];
            assert!(
                silent.iter().all(|value| value.abs() < 1e-6),
                "rate={rate} 时 {silent_at_sec}s 处应当已经静音"
            );
        }
    }

    /// 弯音查表用源域年龄、相位用真实播放年龄 —— 两者不能混。
    #[test]
    fn the_note_age_splits_the_source_and_the_play_domain() {
        let mut data = MidiTakeData::new_midi_take(vec![note()], 1.0, "x".into());
        data.preview.enabled = true;
        let mut clip = clip_for(&data);
        clip.playback_rate = 2.0;
        clip.source_start_sec = 0.0;
        clip.source_end_sec = 1.0;
        let preview_note = clip.notes[0].clone();
        let age = note_age(&clip, 0.1, &preview_note).expect("note is sounding");
        assert!((age.source_age - 0.1).abs() < 1e-9, "源域年龄");
        assert!(
            (age.play_age - 0.05).abs() < 1e-9,
            "真实播放年龄 = 源域 / rate"
        );
        assert!(
            (age.play_length - 0.1).abs() < 1e-9,
            "真实播放时长 = 源域 / rate"
        );
    }

    /// 弯音在 rate ≠ 1 时仍落在正确的**真实**时间点。
    ///
    /// 源域 0.1 秒处的弯音，在 rate = 2 时应当在 0.05 秒被听到 —— 相位不变调
    /// 不代表包络 / 事件不跟着时间映射走。
    #[test]
    fn a_pitch_bend_lands_on_the_real_playback_time() {
        let mut data = MidiTakeData::new_midi_take(vec![sustained_note(1.0)], 1.0, "x".into());
        data.preview.enabled = true;
        data.expression.push(crate::midi_take::MidiExpressionEvent {
            time_sec: 0.1,
            kind: crate::midi_take::MidiExpressionKind::PitchBend {
                channel: 0,
                value: 4096,
            },
        });
        let mut clip = clip_for(&data);
        clip.playback_rate = 2.0;
        clip.source_start_sec = 0.0;
        clip.source_end_sec = 1.0;
        let preview_note = clip.notes[0].clone();
        // 真实 0.04 秒 = 源域 0.08 秒（弯音之前）。
        let before = note_age(&clip, 0.08, &preview_note).expect("sounding");
        assert!(
            before.source_age < 0.1,
            "弯音事件在源域 0.1 秒，源域 0.08 秒时还不该生效"
        );
        // 真实 0.06 秒 = 源域 0.12 秒（弯音之后）。
        let after = note_age(&clip, 0.12, &preview_note).expect("sounding");
        assert!(after.source_age > 0.1);
    }

    #[test]
    fn preview_fade_is_applied() {
        let mut data = MidiTakeData::new_midi_take(vec![note()], 1.0, "x".into());
        data.preview.enabled = true;
        let mut clip = clip_for(&data);
        clip.fade_in_sec = 1.0;
        clip.fade_in_lut = Some(global_fade_lut(0.0, 0.0, false));
        let schedule = MidiPreviewSchedule { clips: vec![clip] };
        let mut out = vec![0.0f32; 4800];
        mix_into_interleaved(&mut out, &schedule, 0, 2400, 48_000);
        assert!(out.iter().any(|v| v.abs() > 1e-6));
    }

    #[test]
    fn pitch_source_does_not_change_preview_eligibility() {
        let mut data = MidiTakeData::new_midi_take(vec![note()], 1.0, "x".into());
        data.pitch_source =
            PitchSourceState::enabled_with(crate::midi_take::PitchSourceOptions::default());
        data.preview.enabled = true;
        assert!(clip_from_take("c".into(), 0.0, 1.0, &data).is_some());
    }
    /// **MIDI-only 工程的试听必须真的出声。**
    ///
    /// 【为什么这条必须存在】`RenderOutcome::Silence` 只描述**音频快照**：MIDI-only
    /// 时间线没有可发布的音频，10 秒看门狗因此不该报错（已修）。但"静音"这个词很容易
    /// 被读成"整条链路都不出声"—— 而试听是**独立混音路径**（`render_block` 在非
    /// Offline 流里调 `mix_into_planar`）。这条用例把"时间线 → 计划 → 输出缓冲"
    /// 整条链钉住：只要有一个音符可听，输出就必须非零。
    #[test]
    fn midi_only_preview_is_audible() {
        let mut timeline = crate::state::TimelineState::default();
        let mut data = MidiTakeData::new_midi_take(vec![note()], 0.5, "x".into());
        data.preview.enabled = true;
        data.preview.gain_db = 0.0;
        let clip_id = timeline.add_clip(
            Some("track_main".to_string()),
            Some("midi".to_string()),
            Some(0.0),
            Some(0.5),
            None,
        );
        let clip = timeline
            .clips
            .iter_mut()
            .find(|clip| clip.id == clip_id)
            .unwrap();
        clip.set_midi_take(data);

        let schedule = MidiPreviewSchedule::from_timeline(&timeline);
        assert!(
            !schedule.is_empty(),
            "MIDI-only 时间线必须产出非空试听计划（否则播放时一片静音）"
        );

        let frames = 4800usize;
        let mut left = vec![0.0f32; frames];
        let mut right = vec![0.0f32; frames];
        mix_into_planar(
            [left.as_mut_ptr(), right.as_mut_ptr()],
            frames,
            &schedule,
            0,
            frames as u64,
            48_000,
        );
        assert!(
            left.iter()
                .chain(right.iter())
                .any(|sample| sample.abs() > 1e-6),
            "试听输出必须非零：Silence 只描述音频快照，不是预览"
        );
    }

    #[test]
    fn timeline_schedule_uses_clip_and_track_parameters() {
        let mut timeline = crate::state::TimelineState::default();
        let mut data = MidiTakeData::new_midi_take(vec![note()], 0.2, "x".into());
        data.preview.enabled = true;
        data.preview.gain_db = 0.0;
        let clip_id = timeline.add_clip(
            Some("track_main".to_string()),
            Some("midi".to_string()),
            Some(0.0),
            Some(0.6),
            None,
        );
        let clip = timeline
            .clips
            .iter_mut()
            .find(|clip| clip.id == clip_id)
            .unwrap();
        clip.set_midi_take(data);
        clip.loop_enabled = true;
        clip.source_end_sec = 0.2;
        clip.clip_gain = 0.5;
        timeline.tracks[0].volume = 0.5;
        let schedule = MidiPreviewSchedule::from_timeline(&timeline);
        assert_eq!(schedule.clips.len(), 1);
        assert!((schedule.clips[0].gain - 0.25).abs() < 1e-6);
        assert!(schedule.clips[0].loop_enabled);
        assert_eq!(schedule.clips[0].loop_period_sec, Some(0.2));

        timeline.tracks[0].muted = true;
        assert!(MidiPreviewSchedule::from_timeline(&timeline).is_empty());
    }
}
