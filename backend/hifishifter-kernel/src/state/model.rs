//! 时间线**数据模型**：轨道、clip、take、参数曲线、Tempo Map、撤销历史。
//!
//! 【与 `app.rs` 的边界】这里只有纯数据与它们的算法 —— 不持有 Tauri 句柄、
//! 不持有音频设备句柄、不碰文件系统之外的宿主状态。运行时容器 `AppState`
//! 在 `app.rs` 里。
//!
//! 【为什么要切这一刀】实测：从 `mixdown` 出发的依赖闭包会因为旧 `state.rs`
//! （模型与容器混在一起）而卷进 `project` / `notebook_assets` / `hfspeaks_v2` /
//! `temp_manager` / `media` / `recording`，共 43 模块 / 2.57 MB。切出容器之后，
//! 内核闭包才第一次可测，这一层也才能整体搬进 `hifishifter-kernel`。
//!
//! 【文件布局】本文件承载全部类型真值（struct/enum/自由函数/serde 约定）；
//! `impl TimelineState` 的方法按域住在兄弟文件里（Rust 允许同一类型跨文件
//! `impl`，挂载清单见 `mod.rs`）：`clips.rs`（Clip 命令）、`takes.rs`
//! （Take 命令）、`params.rs`（参数线命令）、`tracks.rs`（轨道命令）、
//! `tempo.rs`（Tempo/工程时轴）、`payload.rs`（序列化投表）、
//! `source_files.rs`（源文件完整性）。行为测试在兄弟 `*_tests.rs`。

use crate::midi_import::MidiNoteEvent;
use crate::midi_take::MidiTakeData;
use crate::models::{PitchRange, TimelineTrack};
use crate::project::CustomScale;
use crate::time_stretch::UserStretchAlgorithm;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use uuid::Uuid;

pub(super) fn default_frame_period_ms() -> f64 {
    5.0
}

fn default_project_scale_notes() -> Vec<u8> {
    vec![0, 2, 4, 5, 7, 9, 11]
}

fn default_formant_target_f1_hz() -> f64 {
    800.0
}

fn default_formant_target_f2_hz() -> f64 {
    1400.0
}

fn default_formant_strength() -> f64 {
    0.50
}

fn default_gain() -> f32 {
    1.0
}

fn default_playback_rate() -> f32 {
    1.0
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Clip 源媒体的总时长（秒）：优先 `duration_frames / source_sample_rate`，
/// 回退 `duration_sec`；均不可用时返回 None。
///
/// Loop（循环源）模式的回绕周期即该值 —— "循环原始音频文件"。
///
/// 纯音高参考块（Pitch Reference Clip，无源媒体）的内容时长 = 音符内容的
/// 最大结束时间 —— 使其循环逻辑与普通媒体 Clip **完全一致**：Loop 回绕
/// 整个音符内容（而非窗口跨度），窗口之外的部分为静音/无音高。
pub fn clip_source_media_duration_sec(clip: &Clip) -> Option<f64> {
    // 纯 MIDI Clip 没有音频元数据；MIDI 内容的 length_sec 是权威回绕周期，
    // 不能让陈旧的 duration_sec/duration_frames（来自旧 take/宿主 item 长度）抢先。
    if clip.source_path.is_none() {
        if let Some(data) = clip.midi_take.as_ref() {
            let length = data.effective_length_sec();
            if length.is_finite() && length > 0.0 {
                return Some(length);
            }
        }
    }
    if let (Some(frames), Some(sample_rate)) = (clip.duration_frames, clip.source_sample_rate) {
        if sample_rate > 0 && frames > 0 {
            return Some(frames as f64 / sample_rate as f64);
        }
    }
    if let Some(duration) = clip.duration_sec.filter(|d| d.is_finite() && *d > 0.0) {
        return Some(duration);
    }
    if let Some(data) = clip.midi_take.as_ref() {
        let length = data.effective_length_sec();
        if length.is_finite() && length > 0.0 {
            return Some(length);
        }
    }
    if let Some(notes) = clip.midi_note_data.as_ref() {
        let max_end = notes.iter().map(|n| n.end_sec).fold(0.0f64, f64::max);
        if max_end.is_finite() && max_end > 0.0 {
            return Some(max_end);
        }
    }
    None
}

/// Loop（循环源）回绕周期的统一取值（秒）：媒体时长已知时取媒体时长，
/// 否则退化为 `max(source_end, source_start)`（兜底仍为非负、有限的键值）。
///
/// 拉伸缓存的**生产者**（schedule_stretch_jobs 的 StretchJob）与**消费者**
/// （build_snapshot 的换入查找）必须使用同一函数 —— 此前两处回退链不一致
/// （一边 `duration_sec.unwrap_or(max(end,start))` 且不过滤非有限值，
/// 另一边 `clip_source_media_duration_sec(...).unwrap_or(source_end)`），
/// 在元数据缺失/异常时会生成互不匹配的缓存键，导致拉伸结果永远无法命中。
pub fn clip_loop_wrap_total_sec(clip: &Clip) -> f64 {
    clip_loop_period_sec(clip)
        .unwrap_or_else(|| clip.source_end_sec.max(clip.source_start_sec))
        .max(0.0)
}

/// 循环回绕周期的**唯一**取值：优先宿主读数（[`Clip::loop_period_sec`]），
/// 其次媒体总时长。
///
/// 【为什么需要宿主读数这一层】REAPER 的循环源回绕的是 take 的**可播放区间**：
/// 有 SOURCE SECTION 时是 section 长度，没有时才是整份媒体。内核只按媒体时长
/// 回绕，于是"带 SECTION 的循环 take"周期偏大 —— 用户听到的是逐圈漂移的相位，
/// 而波形看不出来。装配器把 section 长度写进 `loop_period_sec`，音频
/// （[`clip_loop_wrap_total_sec`]）与音高曲线（[`clip_loop_cycle_span_sec`]）
/// 就都从这一个入口取周期，不会再出现"音频与曲线各算一份、逐圈漂移"。
///
/// 返回 `None` = 周期未知（宿主没给 section、媒体时长也读不到）—— 调用方
/// 保留自己的历史回退，**不要**把它当成零。
pub fn clip_loop_period_sec(clip: &Clip) -> Option<f64> {
    clip.loop_period_sec
        .filter(|value| value.is_finite() && *value > 1e-9)
        .or_else(|| clip_source_media_duration_sec(clip))
}

/// 非 Loop 正放 Clip 的**派生源终点**（REAPER 派生窗口模型）：
/// se' = source_start + length×rate。
///
/// 消费区间为 [source_start, se')，落在媒体之外的部分渲染为静音
/// （右缘延伸的尾部静音 / REAPER 左延伸的前导静音）。存储的
/// `source_end_sec` 在循环开关、历史数据等场景下可能与长度脱钩 ——
/// 所有切片/窗口消费点都应使用本函数取**有效**终点，避免陈旧窗口
/// 冻结静音区或截断音频。Loop（回绕锚点语义）与倒放（反向锚点）
/// 保持存储字段不变。
pub fn clip_effective_source_end_sec(clip: &Clip) -> f64 {
    if !clip.loop_enabled && !clip.reversed {
        clip.source_start_sec + clip.length_sec.max(0.0) * clip.playback_rate as f64
    } else {
        clip.source_end_sec
    }
}

/// 非 Loop Clip 的**实际消费窗口**（源域秒，方向无关的统一模型）：
///
///   正放 win = [source_start, source_start + length×rate)
///   倒放 win = [source_end − length×rate, source_end)
///
/// 消费方向：正放自 win 起点升、倒放自 win 终点降；win 落在媒体
/// [0, D) 之外的部分渲染为静音 —— 倒放的 `source_end > D` 产生前导
/// 静音、窗口下探 <0 产生尾部静音（与正放 `source_start < 0` 的前导
/// 静音对称）。倒放的 `source_start` 只是历史/编辑字段，**不参与**
/// 消费数学 —— 音频切片、波形取窗、音高曲线必须全部使用本函数，
/// 否则编辑器写入的域外锚点会让内容错位（波形与音频对不上、该有声
/// 处被静音吞掉）。
///
/// Loop（回绕锚点语义）不适用本模型 —— 返回原始存储窗口，调用方须
/// 自行走锚点回绕分支。
#[allow(clippy::needless_return)]
pub fn clip_playback_window_sec(clip: &Clip) -> (f64, f64) {
    let rate = if clip.playback_rate.is_finite() && clip.playback_rate > 1e-6 {
        clip.playback_rate as f64
    } else {
        1.0
    };
    let span = clip.length_sec.max(0.0) * rate;
    if clip.loop_enabled {
        return (clip.source_start_sec, clip.source_end_sec);
    }
    if clip.reversed {
        let end = clip.source_end_sec;
        (end - span, end)
    } else {
        let start = clip.source_start_sec;
        (start, start + span)
    }
}

/// 非 Loop Clip 消费方向的**前导静音**（时间线秒）：
///   正放：窗口起点越过媒体起点（source_start < 0）→ 前导静音；
///   倒放：窗口终点越过媒体末端（source_end > D）→ 前导静音。
/// `media_total_sec` = 解码媒体总时长（秒）；未知时传 None（按无前导
/// 静音处理）。尾部静音无需显式表达 —— 切片自然短于 clip 长度。
/// Loop 的负 source_start 是环绕锚点，不产生前导静音（返回 0）。
pub fn clip_leading_silence_sec(clip: &Clip, media_total_sec: Option<f64>) -> f64 {
    if clip.loop_enabled {
        return 0.0;
    }
    let rate = if clip.playback_rate.is_finite() && clip.playback_rate > 1e-6 {
        clip.playback_rate as f64
    } else {
        1.0
    };
    if clip.reversed {
        let d = media_total_sec.filter(|v| v.is_finite() && *v > 0.0);
        match d {
            Some(d) => (clip.source_end_sec - d).max(0.0) / rate,
            None => 0.0,
        }
    } else {
        (-clip_playback_window_sec(clip).0).max(0.0) / rate
    }
}

/// `trim_and_resample_midi` 的源窗口实参（非 Loop 倒放专用重定向）：
///
/// 该函数内部始终按"升序窗口 → 输出再由调用方翻转"的方式处理非 Loop
/// 曲线，因此倒放 Clip 必须传入真实消费窗口 `[se−len·r, se]`（而非存储
/// 的 `[ss, se]`），否则陈旧/延伸过的窗口会把曲线拉伸到错误区域。其余
/// 模式原样透传 `(source_start, source_end)`。
pub fn clip_pitch_trim_window_sec(clip: &Clip) -> (f64, f64) {
    if !clip.loop_enabled && clip.reversed {
        let (win_start, win_end) = clip_playback_window_sec(clip);
        (win_start, win_end)
    } else {
        (clip.source_start_sec, clip.source_end_sec)
    }
}

/// 音符重映射所需的**源域上下文**：`(src_start, src_end, loop_cycle)`。
///
/// `loop_cycle = Some((周期D, 正放锚点, 倒放锚点末端))`，None = 非 Loop。
///
/// 【为什么必须是共享函数】写 `midi_note_data` 的路径有两条
/// （`convert_clips_to_pitch_reference` 与
/// `update_pitch_reference_from_track_params`），它们必须与
/// `build_fallback_pitch_from_midi`、`remap_midi_note_times`、
/// `place_note_occurrence_in_loop` 使用**逐字段一致**的坐标系 —— 否则
/// 音符会被写进另一个域，渲染端按窗口求交时整体错位。此前这段计算内联在
/// `update_pitch_reference_from_track_params` 里，转换路径只能自己重写一份
/// （并且写错了，见不变式 PN）。
pub(crate) fn midi_remap_context(clip: &Clip) -> (f64, f64, Option<(f64, f64, f64)>) {
    let src_end = if clip.source_end_sec > 0.0 {
        clip.source_end_sec
    } else {
        clip.length_sec
    };
    // 消费窗口（非 Loop 倒放锚定 se：win=[se−len·r, se]，可为负，域外为静音）
    // —— fallback 曲线与 remap 写回共用同一坐标系。
    let src_start = if !clip.loop_enabled && clip.reversed {
        let r = if clip.playback_rate.is_finite() && clip.playback_rate > 1e-6 {
            clip.playback_rate as f64
        } else {
            1.0
        };
        src_end - clip.length_sec.max(0.0) * r
    } else {
        clip.source_start_sec
    };
    // 倒放锚点 clamp 规则与 place_note_occurrence_in_loop 一致：周期来自媒体
    // 时长时 clamp 到媒体时长；周期退化为窗口跨度时保持原始 source_end
    //（否则 slip 窗口的倒放相位被错误平移）。
    let media_total = clip_source_media_duration_sec(clip).filter(|d| *d > 1e-9);
    let loop_cycle = clip_loop_cycle_span_sec(clip).map(|cycle| {
        (
            cycle,
            clip.source_start_sec,
            match media_total {
                Some(d) => clip.source_end_sec.min(d),
                None => clip.source_end_sec,
            }
            .max(0.0),
        )
    });
    (src_start, src_end, loop_cycle)
}

/// 非 Loop Clip 存储字段的**加载期规范化**：使存储窗口 == 消费窗口。
///
///   正放：source_end := source_start + len·r
///   倒放：source_start := source_end − len·r
///
/// 与所有消费端的派生值逐字段一致，功能零变化；作用是让历史版本写入的
/// 陈旧/发散字段不再保留在工程数据里（避免误导任何直接读原始字段的
/// 路径，如 REAPER 导出、上下文菜单显示等）。Loop 的字段承载锚点相位，
/// 不适用本规范化。
pub fn normalize_nonloop_source_window(clip: &mut Clip) {
    if clip.loop_enabled {
        return;
    }
    let rate = if clip.playback_rate.is_finite() && clip.playback_rate > 1e-6 {
        clip.playback_rate as f64
    } else {
        1.0
    };
    let span = clip.length_sec.max(0.0) * rate;
    if clip.reversed {
        clip.source_start_sec = clip.source_end_sec - span;
    } else {
        // A take may be shorter than its container clip (candidate takes of
        // different durations packed together, R2-07). Keep a stored window
        // that is valid for the media; only derive when it is not.
        let window_valid = clip_source_media_duration_sec(clip).is_some_and(|duration| {
            clip.source_end_sec.is_finite()
                && clip.source_end_sec >= clip.source_start_sec
                && clip.source_end_sec <= duration + 1e-3
        });
        if !window_valid {
            clip.source_end_sec = clip.source_start_sec + span;
        }
    }
}

/// 对 Clip 的**全部 Take** 应用非 Loop 存储窗口规范化。
///
/// 与 `normalize_nonloop_source_window` 同一不变式（存储窗口 == 消费窗口），
/// 但每个 Take 的消费速率是组合速率（clip 倍率 × take 速率）。作用：打开
/// 工程时自愈 inactive take 的陈旧/发散源窗口 —— 消费端虽按派生模型不受
/// 影响，但原始字段会流向前端 take-lane 显示与 REAPER 导出的 SECTION 计算，
/// 保留陈旧值会造成显示/导出与实际可听内容脱节。Loop take 的字段承载锚点
/// 相位，不触碰。
pub fn normalize_nonloop_all_take_windows(clip: &mut Clip) {
    let clip_rate = if clip.clip_playback_rate.is_finite() && clip.clip_playback_rate > 1e-6 {
        clip.clip_playback_rate as f64
    } else {
        1.0
    };
    for take in &mut clip.takes {
        if take.loop_enabled {
            continue;
        }
        let take_rate = if take.playback_rate.is_finite() && take.playback_rate > 1e-6 {
            take.playback_rate as f64
        } else {
            1.0
        };
        let span = clip.length_sec.max(0.0) * clip_rate * take_rate;
        if take.reversed {
            take.source_start_sec = take.source_end_sec - span;
        } else {
            // A take may be shorter than its container clip (candidate takes
            // of different durations packed together, R2-07). Keep a stored
            // window that is valid for its media; only derive when it is not.
            let window_valid = clip_take_media_duration_sec(take).is_some_and(|duration| {
                take.source_end_sec.is_finite()
                    && take.source_end_sec >= take.source_start_sec
                    && take.source_end_sec <= duration + 1e-3
            });
            if !window_valid {
                take.source_end_sec = take.source_start_sec + span;
            }
        }
    }
}

/// Loop（循环源）下**音符内容**的回绕周期（源域秒）。
///
/// 音频 clip 的实际声音按整个媒体时长 D 回绕（mix / snapshot / mixdown 的
/// 锚点数学），因此其派生音符（音高编辑回写的 `midi_note_data`）也必须按
/// D 平铺才能与音频保持同相位。音高参考块（Pitch Reference，无源媒体）
/// 与普通媒体 Clip 完全一致：D = 音符内容总时长（最大结束时间），回绕
/// 整个内容；仅当连音符内容都无法确定时才退化为窗口跨度。
///
/// 返回 `None` 表示未启用 Loop 或周期无效 —— 调用方应走非循环路径。
pub fn clip_loop_cycle_span_sec(clip: &Clip) -> Option<f64> {
    if !clip.loop_enabled {
        return None;
    }
    // 【与音频同源】周期只从 [`clip_loop_period_sec`] 取，两处各算一份会让
    // 音高曲线与音频逐圈漂开（听得出、看不出）。
    let span = clip_loop_period_sec(clip)
        .unwrap_or_else(|| (clip.source_end_sec - clip.source_start_sec).abs());
    if span.is_finite() && span > 1e-9 {
        Some(span)
    } else {
        None
    }
}

/// Loop（循环源）下单个音符事件映射到时间线帧坐标的出现位置。
///
/// 与音频渲染的 floor_mod 锚点回绕逐帧一致：
///   正放 s(u) = floor_mod(source_start + u, D)，u 为已消费源秒；
///   倒放 s(u) = floor_mod(min(source_end, D) − u, D)。
/// 音符 [n0, n1) 在每个周期内恰好占据一段连续区间：
///   正放首现于 u₀ = (n0 − source_start) mod D；
///   倒放首现于 u₀ = (min(source_end,D) − n1) mod D。
/// 当 D 等于窗口跨度且音符落在窗口内时，本函数与既有的"窗口内相对偏移 +
/// 镜像"算法完全等价（严格泛化，不改变既有用例）。
///
/// 返回 `(首个出现的起始帧, 单次出现长度帧, 重复周期帧)`；`None` 表示
/// 未启用 Loop、周期无效或音符为空 —— 调用方走非循环路径。
pub struct LoopNotePlacement {
    pub first_start_frame: usize,
    pub len_frames: usize,
    pub cycle_frames: usize,
}

impl LoopNotePlacement {
    /// 片段内**全部**出现位置（相对片段起点的帧区间，左闭右开，已裁到
    /// `[0, total_frames)`）。
    ///
    /// 【为什么第一段可能从 0 开始，而不是从 `first_start_frame` 开始】判据是
    /// **源位置落在音符内部就发声** —— 与试听（`midi_preview::note_age` 的
    /// "年龄 ∈ [0, 长度)"）同一把尺子。于是当 `first + len` 越过一个周期时，
    /// **上一圈**那次出现仍有尾音压在片段起点之后，它必须被写出来。
    ///
    /// 漏掉它的症状极其具体：把片段左缘向右修剪一点点，恰好落在"刚被越过"的
    /// 那一段里的音符会**整块从预览 / 渲染 / 导出里消失**，而试听照常在响。
    /// 只补 `k = -1` 这一圈就够：更早的圈次都结束在它之前。
    ///
    /// 【为什么是迭代器】四个调用点（音高回退曲线、实时引擎、MIDI 导出、分析
    /// 调度）都要"平铺 + 逐帧取最大"，而它们此前各写了一份平铺循环 —— 于是
    /// 这条判据要改四次，漏一次就是一条表面与声音不一致。收口到这里之后，
    /// "怎么平铺"只剩一个实现。
    pub fn write_ranges(&self, total_frames: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let cycle = (self.cycle_frames as i64).max(1);
        let first = self.first_start_frame as i64;
        let len = self.len_frames as i64;
        let total = total_frames as i64;
        // 上一圈那次出现压在片段起点之后的长度（> 0 才需要补）。
        let lead = (first + len - cycle).max(0);
        let from = if lead > 0 { -1 } else { 0 };
        // 起点已经越过片段末端之后不会再有任何可见区间。
        let to = if total <= 0 { 0 } else { total / cycle + 1 };
        (from..=to).filter_map(move |k| {
            let raw_start = k * cycle + first;
            let raw_end = raw_start + len;
            if raw_end <= 0 || raw_start >= total {
                return None;
            }
            let start = raw_start.max(0) as usize;
            let end = raw_end.min(total) as usize;
            (end > start).then_some((start, end))
        })
    }
}

/// `place_note_occurrence_in_loop` 的原始参数核心：供无法直接持有 `&Clip`
/// 的调用方（如 `build_fallback_pitch_from_midi`）复用同一套锚点数学。
/// 返回 `(首个出现的起始帧, 单次出现长度帧, 重复周期帧)`。
pub fn place_note_occurrence_frames(
    reversed: bool,
    playback_rate: f64,
    frame_period_ms: f64,
    fwd_anchor_sec: f64,
    rev_anchor_end_sec: f64,
    cycle_src_sec: f64,
    note_start_sec: f64,
    note_end_sec: f64,
) -> Option<LoopNotePlacement> {
    if !(cycle_src_sec.is_finite() && cycle_src_sec > 1e-9) {
        return None;
    }
    let len_sec = note_end_sec - note_start_sec;
    if !(len_sec > 1e-9) {
        return None;
    }
    let rate = if playback_rate.is_finite() && playback_rate > 1e-6 {
        playback_rate
    } else {
        1.0
    };
    let fp = frame_period_ms.max(0.1);
    // 源域秒 → 时间线帧：sec / rate 秒的时间线时长 → ×1000/fp 帧。
    let to_frames = |source_sec: f64| -> usize {
        (((source_sec / rate) * 1000.0 / fp).round().max(0.0)) as usize
    };
    let u0 = if reversed {
        (rev_anchor_end_sec - note_end_sec).rem_euclid(cycle_src_sec)
    } else {
        // 正放锚点取**原始** source_start（可为负），与音频回绕保持一致。
        (note_start_sec - fwd_anchor_sec).rem_euclid(cycle_src_sec)
    };
    /*
     * 【为什么退化周期返回 None 而不是 `max(1)`】周期小到不足一帧时，`max(1)` 会
     * 把它变成一个**看起来完全合法**的 1 帧周期，于是下游的
     * `while cycle_offset < total_frames` 会转 `total_frames` 轮 —— 一条 115 秒的
     * 片段（23 042 帧）乘以音符数就是天文数字，而日志里一个异常都没有。
     *
     * 返回 None 让调用方走非循环路径：**少画几枚音符**是可见且可解释的退化，
     * 而"卡死 23 秒"不是。
     */
    let cycle_frames = to_frames(cycle_src_sec);
    if cycle_frames == 0 {
        debug_eprintln!(
            "[loop] degenerate cycle {cycle_src_sec:.9}s (< 1 frame at {fp:.2}ms) — refusing to tile"
        );
        return None;
    }
    Some(LoopNotePlacement {
        first_start_frame: to_frames(u0),
        len_frames: to_frames(len_sec),
        cycle_frames,
    })
}

pub fn place_note_occurrence_in_loop(
    clip: &Clip,
    note_start_sec: f64,
    note_end_sec: f64,
    frame_period_ms: f64,
) -> Option<LoopNotePlacement> {
    // 周期来源决定倒放锚点的 clamp 规则：
    // - 周期 = 媒体时长（已知元数据）：锚点 clamp 到媒体时长（与音频渲染的
    //   min(source_end, D) 一致，防止异常超界 source_end 错相位）；
    // - 周期退化为窗口跨度（纯 MIDI / 无元数据）：**不能**用跨度 clamp ——
    //   窗口 [2,7] 的跨度 5 < end=7 会把倒放锚点从 7 改写成 5，使所有音符
    //   相位平移 ss=2s。此时保持原始 source_end（窗口 exclusive 末端）。
    let media_total = clip_source_media_duration_sec(clip).filter(|d| *d > 1e-9);
    let cycle_src_sec = clip_loop_cycle_span_sec(clip)?;
    // 倒放锚点与音频路径（mix/snapshot/mixdown）同约定：min(source_end, D)
    // 后**不做** max(0) —— 负 source_end（slip/split + Loop 组合可达）由
    // rem_euclid 统一环绕，避免音符域与音频域出现恒定相位差。
    let rev_anchor_end = match media_total {
        Some(d) => clip.source_end_sec.min(d),
        None => clip.source_end_sec,
    };
    place_note_occurrence_frames(
        clip.reversed,
        clip.playback_rate as f64,
        frame_period_ms,
        // 正放锚点：原始 source_start（可为负，floor_mod 环绕）。
        clip.source_start_sec,
        rev_anchor_end,
        cycle_src_sec,
        note_start_sec,
        note_end_sec,
    )
}

/// 把区间 `[start, end)` 按模 `modulus` 的回绕边界拆分成若干不跨界的子区间，
/// 每个子区间以"周期内相位"坐标返回（值域 `[0, modulus)`）。
///
/// 用于 Loop（循环源）把超出一个循环周期的内容（如 MIDI 音符时间）
/// 回绕映射回源窗口，并在回绕边界处拆分跨越边界的音符。
pub(super) fn split_range_into_periods(start: f64, end: f64, modulus: f64) -> Vec<(f64, f64)> {
    let mut segs: Vec<(f64, f64)> = Vec::new();
    if !(end > start) || !(modulus > 1e-9) || !start.is_finite() || !end.is_finite() {
        return segs;
    }
    let mut cursor = start;
    let mut guard = 0usize;
    while cursor < end - 1e-9 && guard < 1_000_000 {
        guard += 1;
        let phase = cursor.rem_euclid(modulus);
        let dist_to_boundary = modulus - phase;
        let seg_end = (cursor + dist_to_boundary).min(end);
        if seg_end - cursor > 1e-9 {
            segs.push((phase, phase + (seg_end - cursor)));
        }
        cursor = seg_end;
        if dist_to_boundary <= 1e-12 {
            break;
        }
    }
    segs
}

fn is_default_frame_period(value: &f64) -> bool {
    *value == default_frame_period_ms()
}

fn btree_map_string_track_params_is_empty(value: &BTreeMap<String, TrackParamsState>) -> bool {
    value.is_empty()
}

fn hash_set_string_is_empty(value: &HashSet<String>) -> bool {
    value.is_empty()
}

/// 内置音阶键名 → 音级集合（未知键名返回 None）。
pub fn scale_notes_for_key(scale: &str) -> Option<Vec<u8>> {
    let notes = match scale {
        "C" => vec![0, 2, 4, 5, 7, 9, 11],
        "Db" => vec![1, 3, 5, 6, 8, 10, 0],
        "D" => vec![2, 4, 6, 7, 9, 11, 1],
        "Eb" => vec![3, 5, 7, 8, 10, 0, 2],
        "E" => vec![4, 6, 8, 9, 11, 1, 3],
        "F" => vec![5, 7, 9, 10, 0, 2, 4],
        "Gb" => vec![6, 8, 10, 11, 1, 3, 5],
        "G" => vec![7, 9, 11, 0, 2, 4, 6],
        "Ab" => vec![8, 10, 0, 1, 3, 5, 7],
        "A" => vec![9, 11, 1, 2, 4, 6, 8],
        "Bb" => vec![10, 0, 2, 3, 5, 7, 9],
        "B" => vec![11, 1, 3, 4, 6, 8, 10],
        _ => return None,
    };
    Some(notes)
}

/// 全部内置音阶键名（与 scale_notes_for_key 对应）。
pub const SCALE_KEYS: [&str; 12] = [
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
];

/// 归一化音阶键名：白名单外一律回落 `C`。
///
/// 【为什么在这里】独立 App 的命令层与 ARA 插件此前各抄了一份 12 键清单，
/// 改一处就会让两边接受的取值分叉。这里与 [`SCALE_KEYS`] 是同一份。
pub fn normalize_scale_key(raw: &str) -> String {
    if SCALE_KEYS.contains(&raw) {
        raw.to_string()
    } else {
        "C".to_string()
    }
}

/// 由音级集合反查内置音阶键名（归一化后完全一致才匹配）。
pub fn key_for_scale_notes(notes: &[u8]) -> Option<String> {
    let mut normalized: Vec<u8> = notes.iter().map(|v| v % 12).collect();
    normalized.sort_unstable();
    normalized.dedup();
    for key in SCALE_KEYS {
        if let Some(n) = scale_notes_for_key(key) {
            let mut m: Vec<u8> = n.iter().map(|v| v % 12).collect();
            m.sort_unstable();
            m.dedup();
            if m == normalized {
                return Some(key.to_string());
            }
        }
    }
    None
}

/// 工程音阶 → Tempo Map 初始点音阶数据（初始点即工程基准记录，含自定义音阶名）。
pub fn tempo_scale_data_from_project(p: &ProjectState) -> TempoScaleData {
    if p.use_custom_scale {
        if let Some(custom) = p.custom_scale.as_ref() {
            return TempoScaleData {
                key: None,
                name: Some(custom.name.clone()),
                notes: Some(custom.notes.clone()),
            };
        }
    }
    TempoScaleData {
        key: Some(p.base_scale.clone()),
        name: None,
        notes: None,
    }
}

/// 插件自有的音乐上下文 + 宿主读数 → 时间线的音阶投影。
///
/// 【为什么需要这个纯函数】插件的 `TimelineState` 每次 ARA 重新认领都会被整体重建
/// （`ara::mapping::ara_document_to_timeline` 只带 tracks/clips/bpm/project_sec），
/// 于是 `project_scale_notes` 与 `tempo_map` 都退回默认值。插件自有的音阶必须在
/// 每次重建后**重新播种**，本函数就是那份播种的纯函数形式 —— 放在内核里是为了
/// 可独立单测，不必起一个 ARA 文档。
///
/// 返回 `(project_scale_notes, tempo_map)`：
/// - `project_scale_notes` 总是有效（工程基准音阶，含自定义音阶）；
/// - `tempo_map` 只在存在音阶变化点时给出。没有变化点就没有"随时间变化的音阶"，
///   返回 `None` 让时间线保持无 Tempo Map 的原状（与插件此前行为一致）。
///
/// 点的 `bpm` / 拍号取**宿主读数**（插件只有一个标量，如实填同一组值）；
/// 音阶取插件自有的变化点。宿主权威字段不来自调用方之外的任何地方。
pub fn plugin_musical_projection(
    musical: &crate::config::PluginMusicalContext,
    host_bpm: f64,
    host_numerator: u32,
    host_denominator: u32,
) -> (Vec<u8>, Option<Vec<TempoPointData>>) {
    let base_notes = if musical.use_custom_scale {
        musical
            .custom_scale
            .as_ref()
            .map(|custom| custom.normalized().notes)
            .filter(|notes| !notes.is_empty())
            .unwrap_or_else(|| {
                scale_notes_for_key(&musical.base_scale).unwrap_or_else(default_project_scale_notes)
            })
    } else {
        scale_notes_for_key(&musical.base_scale).unwrap_or_else(default_project_scale_notes)
    };
    let base_scale = TempoScaleData {
        key: key_for_scale_notes(&base_notes),
        name: None,
        notes: Some(base_notes.clone()),
    };
    // 单一实现：宿主 map / 插件 map / 音阶点 → Tempo Map 的全部规则在
    // `compose_plugin_tempo_map` 里。这里只是"没有宿主 map、没有插件 map"的特例。
    let map = compose_plugin_tempo_map(
        None,
        None,
        &musical.scale_points,
        &base_scale,
        host_bpm,
        host_numerator,
        host_denominator,
    );
    (base_notes, map)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PitchAnalysisAlgo {
    WorldDll,
    #[default]
    NsfHifiganOnnx,
    #[serde(rename = "vslib")]
    VocalShifterVslib,
    None,
    /// 工程里存着一个**本构建不认识**的算法名。
    ///
    /// 它只是反序列化的兜底变体（`#[serde(other)]`）：来自更早/更新的版本，
    /// 或手改坏的工程。它不代表"没有算法"——真正的执行语义由 [`Self::effective`]
    /// 统一决定（回退到默认算法），任何"按算法分支"的地方都必须先过那一层。
    #[serde(other)]
    Unknown,
}

impl PitchAnalysisAlgo {
    /// 算法在**前后端之间以及工程文件里**的规范 id。
    ///
    /// 与 `#[serde(rename_all = "snake_case")]` 的取值逐字一致
    ///（`VocalShifterVslib` 另有显式 `rename = "vslib"`），前端 `PITCH_ALGO_IDS`
    /// 用的也是这一组。收成一处是因为该映射此前在 `algo_name` 与轨道序列化的
    /// 内联 `match` 里各写了一遍。
    pub fn id(&self) -> &'static str {
        match self {
            Self::WorldDll => "world_dll",
            Self::NsfHifiganOnnx => "nsf_hifigan_onnx",
            Self::VocalShifterVslib => "vslib",
            Self::None => "none",
            Self::Unknown => "unknown",
        }
    }

    /// 解析规范 id（容忍历史别名）。无法识别的字符串归入 [`Self::Unknown`]
    /// 而**不是**直接给默认值——先把"不认识"这件事记下来，回退口径交给
    /// [`Self::effective`] 一处决定。
    pub fn from_id(id: &str) -> Self {
        match id {
            "world_dll" | "world" => Self::WorldDll,
            "nsf_hifigan_onnx" | "nsf_hifigan" | "onnx" => Self::NsfHifiganOnnx,
            "vslib" | "vocalshifter_vslib" => Self::VocalShifterVslib,
            "none" => Self::None,
            _ => Self::Unknown,
        }
    }

    /// 本构建**实际执行**的算法：未知算法回退到工程默认算法（`#[default]`）。
    ///
    /// 【为什么不是 WORLD】`Unknown` 只是"本构建不认识的字符串"。把它当成 WORLD
    /// 会让工程静默换一种声音，而前端下拉按同一规则回退到 nsf-hifigan
    ///（见 `pitchAlgoOptions.ts` 的 `resolveEffectivePitchAlgo`）——界面写着
    /// nsf-hifigan、引擎跑 WORLD，两边对不上。
    ///
    /// 渲染键、参数表、pitch edit 链路都必须经过这里，否则同一条轨道会在不同层
    /// 被当成不同算法。
    pub fn effective(&self) -> Self {
        match self {
            Self::Unknown => Self::default(),
            other => other.clone(),
        }
    }
}

/// 合成链路类型，独立于 PitchAnalysisAlgo，面向声码器选择。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SynthPipelineKind {
    WorldVocoder,
    NsfHifiganOnnx,
    /// VocalShifter vslib 原生声码器（仅限 Windows，需 vslib feature）。
    #[cfg(feature = "vslib")]
    VocalShifterVslib,
}

impl SynthPipelineKind {
    /// 从 Track 的分析算法推断合成链路类型。
    ///
    /// 先经 [`PitchAnalysisAlgo::effective`] 归一，未知算法因此按工程默认算法
    /// 处理（见该方法文档）。
    ///
    /// 【为什么穷举每个变体、不留 `_`】这里此前是 `_ => WorldVocoder`：`Unknown`
    /// 被静默当成 WORLD，而新增算法变体也不会触发编译错误 —— "不认识的算法渲染
    /// 成 WORLD"正是这样漏出去的。穷举之后，任何新变体都必须在此显式表态。
    pub fn from_track_algo(algo: &PitchAnalysisAlgo) -> Self {
        match algo.effective() {
            // `effective()` 已把 `Unknown` 归一为默认算法；此处列出只为穷举。
            PitchAnalysisAlgo::NsfHifiganOnnx | PitchAnalysisAlgo::Unknown => Self::NsfHifiganOnnx,
            #[cfg(feature = "vslib")]
            PitchAnalysisAlgo::VocalShifterVslib => Self::VocalShifterVslib,
            // WORLD，以及 `None`（pitch edit 侧判为 Bypass）：`None` 的 clip 不会
            // 进入处理器渲染路径（见 `does_clip_need_processor_render`），这里的
            // kind 只影响渲染键与参数表，沿用既有的 WORLD 映射。
            PitchAnalysisAlgo::WorldDll | PitchAnalysisAlgo::None => Self::WorldVocoder,
            // vslib 变体在本构建中不存在（feature 关闭）：pitch edit 侧判为 Bypass，
            // 不会走处理器渲染，这里同样只影响参数表。
            #[cfg(not(feature = "vslib"))]
            PitchAnalysisAlgo::VocalShifterVslib => Self::WorldVocoder,
        }
    }
}

/// 把 `HashMap` 按**键排序**写成 JSON 对象。
///
/// 【为什么必须排序】`TrackParamsState` 的**编码字节**是一等公民：插件用
/// `restore_digest`（`EditState::encode` 的哈希）回答"这份载荷与在线状态是否相同"，
/// 而这个问题决定一次宿主撤销回放要不要覆盖在线权威。`HashMap` 的迭代顺序由每个
/// 实例各自的随机种子决定，同一份内容可以排出两串不同的字节 —— 那样一来
/// "相同的载荷"时而相等、时而不等，一次**回退**就会被判成一次**前进**。
/// 排序之后，同一份内容永远得到同一串字节，摘要才配当判据。
///
/// 【为什么不换成 `BTreeMap`】这些表的键集只有几个（声码器静态参数 / 自动化曲线），
/// 类型在渲染链路里被大量 `&HashMap` 签名引用；换类型是一次纯粹的波及面扩大，
/// 而"写出字节要确定"只需要改编码这一处。
fn serialize_sorted_map<S, V>(map: &HashMap<String, V>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
    V: Serialize,
{
    use serde::ser::SerializeMap as _;
    let mut state = serializer.serialize_map(Some(map.len()))?;
    let mut keys = map.keys().collect::<Vec<_>>();
    keys.sort_unstable();
    for key in keys {
        state.serialize_entry(key, &map[key])?;
    }
    state.end()
}

fn deserialize_sorted_map<'de, D, V>(deserializer: D) -> Result<HashMap<String, V>, D::Error>
where
    D: serde::Deserializer<'de>,
    V: Deserialize<'de>,
{
    HashMap::<String, V>::deserialize(deserializer)
}

/// `extra_params` 的确定性编码（见 `serialize_sorted_map`）。
pub(crate) mod sorted_f64_map {
    use super::*;

    pub fn serialize<S: serde::Serializer>(
        map: &HashMap<String, f64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serialize_sorted_map(map, serializer)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<HashMap<String, f64>, D::Error> {
        deserialize_sorted_map(deserializer)
    }
}

/// `extra_curves` 的确定性编码（见 `serialize_sorted_map`）。
pub(crate) mod sorted_curve_map {
    use super::*;

    pub fn serialize<S: serde::Serializer>(
        map: &HashMap<String, Vec<f32>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serialize_sorted_map(map, serializer)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<HashMap<String, Vec<f32>>, D::Error> {
        deserialize_sorted_map(deserializer)
    }
}

/// 原线（`pitch_orig`）的状态。
///
/// 【三态是**推导**的，不是存储的】见 `crate::editor::pitch_ledger`：状态只由
/// (曲线, 内容键, 布局键, 当前布局) 四个输入决定。它曾经是一个字段
/// （`TrackParamsState` 上曾经有一个三态字段），而那个字段没有任何一个生产者负责维护 ——
/// 显示合成每轮把它重置成 `Absent`，于是前端一条虚线都画不出来。
///
/// `Absent` 才允许让渲染门禁等，`Stale` 必须照常绘制、照常渲染（带降级标记），
/// 只是下一轮组装会替换它。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OriginalPitchState {
    /// 这条根真的还没有任何原线数据（从未组装成功过）。
    #[default]
    Absent,
    /// 曲线与当前布局一致。
    Ready,
    /// 曲线描述的是**上一份**布局：可以画、可以渲染，但必须被下一轮组装替换。
    Stale {
        /// 进入 Stale 的时刻（进程内单调毫秒，仅诊断用）。
        since_ms: u64,
    },
}

impl OriginalPitchState {
    pub fn is_stale(self) -> bool {
        matches!(self, Self::Stale { .. })
    }
}

/// 进程内单调毫秒（只用于"等了多久"这类读数，不参与任何判定）。
pub fn monotonic_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TrackParamsState {
    #[serde(
        default = "default_frame_period_ms",
        skip_serializing_if = "is_default_frame_period"
    )]
    pub frame_period_ms: f64,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pitch_orig: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pitch_edit: Vec<f32>,

    #[serde(default, skip_serializing_if = "is_false")]
    pub pitch_edit_user_modified: bool,

    /// 是否有活跃的音高参考块（非静音 MIDI clip）在此轨道组中
    #[serde(skip)]
    pub has_pitch_adjustment_active: bool,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tension_orig: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tension_edit: Vec<f32>,

    #[serde(skip)]
    pub pitch_orig_key: Option<String>,
    /// 根布局键：只回答“这些内容切片摆在哪些工程窗口”。布局变化触发**重新组装**，
    /// 不触发重新分析（分析缓存按内容键复用）。
    #[serde(skip)]
    pub pitch_layout_key: Option<String>,

    /// 写 `pitch_orig_key` 的那一方，当时的**投影指纹**
    /// （`pitch_analysis::projection_fingerprint`：只哈希参与组装的 clip 身份）。
    ///
    /// 【为什么要记它】"文档算出的键与本投影算出的键不同"有两种成因，处置相反：
    ///   * **投影分叉**（两份时间线的 clip 集合不同，例如一条 region 暂时挂不上
    ///     item）—— 这一轮的键本来就不可比，丢键只会把"还没对齐"记成"要重组装"，
    ///     而重组装永远等不到输入，界面把原线画成"未组装"的半透明状态；
    ///   * **真实几何变化**（用户移动了 clip）—— 键必须变，丢键是对的。
    /// 指纹是唯一能分开两者的读数：集合相同 ⇒ 指纹相同。
    #[serde(skip)]
    pub pitch_projection_fingerprint: Option<u64>,

    /// 原线"等待重新组装"的起点（进程内单调毫秒，`None` = 不等）。
    ///
    /// 【为什么要有界】`pitch_orig_key` 被丢弃之后，界面把原线画成"未组装"的半透明
    /// 状态 —— 那是对的，前提是这次等待会结束。而它等的输入正是"组装跑完一轮"，
    /// 一旦组装因为别的原因（region 挂不上 item、清单不完整）迟迟不收敛，等待就变成
    /// 永久：用户看到"移动 clip 之后原线再也不更新"，而日志里只有一条被限流的
    /// `key-mismatch`。
    ///
    /// 有界之后，超预算的那一侧选择**显示一份旧原线**（保留旧键），因为"线是旧的"
    /// 远比"线整条变灰"更接近用户的事实。
    #[serde(skip)]
    pub pitch_orig_pending_since_ms: Option<u64>,

    /// 由 Reaper 导入产生的待应用音高偏移（半音）。
    /// 当 pitch_orig 分析完成后，pitch_edit = pitch_orig + 此偏移。
    #[serde(skip)]
    pub pending_pitch_offset: Option<Vec<f32>>,

    /// 自动化曲线（key = ParamDescriptor::id）。
    /// 多数曲线是声码器专属的；`volume` / `pan` / `dyn` 是所有算法共通的
    /// 混音级参数，切换算法时保留同一条曲线。缺失 key = 使用参数默认值。
    #[serde(
        default,
        with = "sorted_curve_map",
        skip_serializing_if = "HashMap::is_empty"
    )]
    pub extra_curves: HashMap<String, Vec<f32>>,

    /// 原声电平基线（DYN 的 `*DYN`）：逐帧原声电平，**绝对倍率**
    ///（1.0 = 数字满量程 = 0 dBFS，0.5 = −6 dBFS）。
    ///
    /// 与 `pitch_orig` 同性质的**派生数据**：由后台响度分析从源音频算出，
    /// 因此不落盘（打开工程后自动重建），其失效判定复用 `dyn_orig_key`。
    ///
    /// 【锚点必须是绝对的】基线不做任何归一化 —— 一旦除以"本组最响段落"，
    /// 倍率就失去了绝对意义，与 DAW 电平表的读数对不上（见
    /// `pitch_analysis/dyn_analysis.rs` 文件头）。
    #[serde(skip)]
    pub dyn_orig: Vec<f32>,

    /// 原声电平基线的缓存键（= `build_root_dyn_key`），分析完成后写入。
    ///
    /// 【与 `dyn_orig_source_key` 的分工】本字段是**缓存有效性**标记：只有全量命中
    /// 才写入，未写时下次调用会重新组装（见 `assemble_and_store`）。因此它**不能**
    /// 用来回答"这份基线是哪份几何算出来的"——部分命中时它是空的，但基线数据是存在的。
    #[serde(skip)]
    pub dyn_orig_key: Option<String>,

    /// 当前 `dyn_orig` **实际依据的几何**键（每次组装都写入，与是否全量命中无关）。
    ///
    /// 【为什么需要它】参数编辑器在拖拽期间把这份基线本地搬到新位置，需要知道
    /// "什么时候该停"——判据是"后端返回的基线所依据的几何变了"（键变 ⇔ 几何变）。
    /// 用取数序号猜会错拍：提交会先 `checkpointHistory` 递增 `paramsEpoch`（早于
    /// 后端写入），而取数序号在**发出**时就推进，水位必然与"数据反映哪份几何"错位。
    #[serde(skip)]
    pub dyn_orig_source_key: Option<String>,

    /// 上一次组装只命中了**部分** clip 的缓存（曲线因此没有更新）。
    ///
    /// 【为什么要与"内容未分析"分开】两者在界面上都表现为"这条线还没好"，但处置
    /// 完全不同：前者只差一次缓存落地（曲线保持上一版是**正确**的），后者根本没有
    /// 可画的数据。合成一个布尔就会导致"部分命中时把曲线写成 0"那种闪烁。
    #[serde(skip)]
    pub pitch_assembly_partial: bool,

    /// 声码器专属静态参数（key = ParamDescriptor::id，值为枚举整数转 f64）。
    /// 例："synth_mode" = 1.0（SYNTHMODE_MF）、"breath_enabled" = 1.0（气声分离开关）。
    ///
    /// 【它是"轨道设置"，不是"曲线视图"】这些值不参与帧网格、不随 clip 几何变化，
    /// 与 `compose_enabled` / `pitch_analysis_algo` 同类。显示合成（`RootBaseline`）
    /// 必须把它们**原样搬运**到输出数组上，否则每一次合成都会把它们抹掉 ——
    /// 那正是"气声 / 张力 / 怒音完全无效"的根因（`gate_hifigan_effect_curves`
    /// 读不到 `breath_enabled`，于是把三条曲线一起剥离）。
    #[serde(
        default,
        with = "sorted_f64_map",
        skip_serializing_if = "HashMap::is_empty"
    )]
    pub extra_params: HashMap<String, f64>,

    /// 客户端**显式删除**的静态参数键。
    ///
    /// 【为什么需要第三态】提交侧的合并语义是"送来的键覆盖、没提到的键保留"，
    /// 它挡住了"只提交一部分根 / 一部分键就把别的设置抹掉"，代价是"删掉一个键"
    /// 失去了表达方式。这一份补上那一态：只有删除时才非空，正常提交不占一个字节。
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub extra_params_removed: BTreeSet<String>,

    /// 参数块的唯一用户编辑权威：Take 源域声明式块。
    ///
    /// 【为什么不存绝对帧】Slip / 移动 / 伸缩 / 倒放 / Loop 都会改变源域到
    /// 工程时间的映射；绝对帧会把“块”钉死在旧位置上。这里只存源域锚点与
    /// 用户意图，显示区间由 `param_blocks::compose` 派生。
    #[serde(
        default,
        skip_serializing_if = "crate::param_blocks::ParamBlockEditSet::is_empty"
    )]
    pub param_block_edits: crate::param_blocks::ParamBlockEditSet,
    /// 最近一次合成的派生视图。**不持久化**：打开工程后按编辑集重建。
    #[serde(skip)]
    pub param_block_view: Option<crate::param_blocks::ParamBlockView>,
}

impl TrackParamsState {
    /// 保存工程文件时，没有任何用户数据需要持久化的状态。
    ///
    /// 全零/空的 pitch、tension 和自动化曲线在反序列化后与默认状态语义一致，
    /// 因此整条 root-track 参数记录都可以省略。
    pub fn is_empty_project_data(&self) -> bool {
        self.pitch_orig.is_empty()
            && self.pitch_edit.is_empty()
            && !self.pitch_edit_user_modified
            && self.tension_orig.is_empty()
            && self.tension_edit.is_empty()
            && self.extra_curves.is_empty()
            && self.extra_params.is_empty()
            && self.param_block_edits.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct LinkedParamCurvesPayload {
    #[serde(
        default = "default_frame_period_ms",
        skip_serializing_if = "is_default_frame_period"
    )]
    pub frame_period_ms: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pitch_edit: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tension_edit: Vec<f32>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub extra_curves: HashMap<String, Vec<f32>>,
}

/// 单个剪辑拉伸前后的几何范围（秒），用于"锁定参数线"的时域映射。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StretchLinkedRangeSec {
    pub old_start_sec: f64,
    pub old_length_sec: f64,
    pub new_start_sec: f64,
    pub new_length_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ClipFormantMorph {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_formant_target_f1_hz")]
    pub target_f1_hz: f64,
    #[serde(default = "default_formant_target_f2_hz")]
    pub target_f2_hz: f64,
    #[serde(default = "default_formant_strength")]
    pub strength: f64,
}

impl Default for ClipFormantMorph {
    fn default() -> Self {
        Self {
            enabled: false,
            target_f1_hz: default_formant_target_f1_hz(),
            target_f2_hz: default_formant_target_f2_hz(),
            strength: default_formant_strength(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct MoveClipPayload {
    pub clip_id: String,
    pub start_sec: f64,
    #[serde(default)]
    pub track_id: Option<String>,
    /// 自动交叉淡化的目标值（与几何**同一次命令**落盘）。
    ///
    /// 此前自动淡化写回是几何提交之后的第二条命令（checkpoint:false）：它靠
    /// 「下一个打点会把快照一起拍下来」的隐式约定进撤销栈，时序一变就漏。
    /// 把目标值并进 move 的载荷之后，几何与 auto fade 是同一个 checkpoint。
    #[serde(default)]
    pub auto_fade_in_sec: Option<f64>,
    #[serde(default)]
    pub auto_fade_out_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BulkClipStatePatch {
    pub clip_id: String,
    #[serde(flatten)]
    pub patch: ClipStatePatch,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DuplicateClipsTrackMode {
    SameTrack,
    OffsetTracks { offset: i32 },
    ExplicitMapping { mapping: HashMap<String, String> },
    NewTracks,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DuplicateClipsBulkPayload {
    pub source_clip_ids: Vec<String>,
    pub delta_sec: f64,
    pub track_mode: DuplicateClipsTrackMode,
    #[serde(default)]
    pub copy_linked_params: bool,
    #[serde(default)]
    pub select_created_clips: bool,
    #[serde(default)]
    pub apply_auto_crossfade: bool,
    #[serde(default)]
    pub place_on_selected_track: bool,
    pub rename_copies: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CreateClipTemplatePayload {
    pub track_id: String,
    pub name: String,
    pub start_sec: f64,
    pub length_sec: f64,
    #[serde(default)]
    pub source_clip_id: Option<String>,
    pub source_path: Option<String>,
    pub gain: Option<f32>,
    /// Item 层增益（时间轴旋钮 / REAPER item D_VOL）；旧字段 gain 是 take 层。
    #[serde(default)]
    pub clip_gain: Option<f32>,
    pub muted: Option<bool>,
    pub source_start_sec: Option<f64>,
    pub source_end_sec: Option<f64>,
    pub playback_rate: Option<f32>,
    pub reversed: Option<bool>,
    #[serde(default)]
    pub loop_enabled: Option<bool>,
    #[serde(default)]
    pub snap_offset_sec: Option<f64>,
    pub fade_in_sec: Option<f64>,
    pub fade_out_sec: Option<f64>,
    pub fade_in_shape: Option<f64>,
    pub fade_out_shape: Option<f64>,
    pub fade_in_dir: Option<f64>,
    pub fade_out_dir: Option<f64>,
    #[serde(default)]
    pub auto_fade_in_sec: Option<f64>,
    #[serde(default)]
    pub auto_fade_out_sec: Option<f64>,
    pub linked_params: Option<LinkedParamCurvesPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub midi_note_data: Option<Vec<MidiNoteEvent>>,
    #[serde(default)]
    pub midi_fill_gaps: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CreateClipsBulkPayload {
    pub templates: Vec<CreateClipTemplatePayload>,
    #[serde(default)]
    pub select_created_clips: bool,
}

/// Take 级拉伸标记（Phase 1 仅持久化/导入导出，引擎消费在后续阶段接入）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipStretchMarker {
    pub offset_sec: f64,
    pub position_sec: f64,
    pub velocity_change: f64,
}

/// Take 级包络集合（Phase 1 仅预留结构，曲线按 Take 绑定）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipTakeEnvelopeSet {
    pub frame_period_ms: f64,
    pub curves: BTreeMap<String, Vec<f32>>,
}

/// 一段媒体内容的**唯一身份**。
///
/// 【为什么是值对象，而不是"从 Clip 上现读三个字段"】内容键此前由三处各自从
/// `Clip` 上现读 `source_path` / `content_id` / `source_file_fingerprint` 拼出来。
/// 而那三个字段是**视图相关**的：同一份素材在两条路径上会被改写成不同的东西 ——
///   * 编辑器/分析视图：`source_path` 是物化出来的分析副本路径
///     （`…/sources/source-{blake3}.wav`），`source_file_fingerprint` 是内容代次；
///   * 渲染视图：`source_path` 是 **ARA 源的 persistentID**（不是文件路径），
///     指纹为 `None`。
/// 于是同一个内容在两条路径上算出两个缓存键，而缓存只有一个槽位：分析把结果写在
/// 键 A 下，渲染拿着键 B 去读 —— **写成功、读不到**。现场表现是每条 Clip 每一轮
/// 都报 `no usable source F0 (f0=0)`，用户听到的是"参数线画好了，声音没变"。
///
/// 修法不是"把三个字段对齐"，而是**让键只能从一份身份算出来**：本类型只在
/// "发布内容"的那几处构造（ARA 装配、Capture 发布、文件导入），随后作为
/// `Clip` 的普通字段随克隆一起流动。任何视图都能读它，任何视图都改不动它 ——
/// 第二个键在结构上不再可能存在。
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ClipContentIdentity {
    /// 稳定内容标识：`ara://{source persistentID}` / `capture://{take}` /
    /// `file://{路径}`。**跨会话稳定**，且与"这一轮拿不拿得到 PCM"无关。
    token: String,
}

impl ClipContentIdentity {
    /// ARA 音频源。`source_id` 是 `AudioSource.persistentID`（**不是**文件路径）。
    pub fn for_ara_source(source_id: &str) -> Self {
        Self {
            token: format!("ara://{source_id}"),
        }
    }

    /// Capture 的 take。
    pub fn for_capture(take_id: &str) -> Self {
        Self {
            token: format!("capture://{take_id}"),
        }
    }

    /// 真实文件（App / 外部拖入 / 导入）。
    pub fn for_file(path: &str) -> Self {
        Self {
            token: format!("file://{path}"),
        }
    }

    /// 发布方已经给出稳定令牌时的构造点（`Clip::content_id` 的既有约定）。
    pub fn from_published_token(token: &str) -> Self {
        Self {
            token: token.to_owned(),
        }
    }

    pub fn token(&self) -> &str {
        &self.token
    }

    /// 这条身份的路径部分（`file://` 才有；其余返回 `None`）。
    pub fn file_path(&self) -> Option<&str> {
        self.token.strip_prefix("file://")
    }
}

/// Clip 的内容层：对齐 REAPER Take / VEGAS Take。
///
/// 磁盘工程中这是媒体相关字段的唯一权威来源；`Clip` 上的同名字段是
/// active take 的内存投影，通过 `normalize_takes()` 物化，并在工程保存时
/// 以 `#[serde(skip_serializing)]` 省略。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipTake {
    pub id: String,
    #[serde(default)]
    pub name: String,

    /// Take 级音量倍率（REAPER TAKEVOLPAN[0]；旧工程的 Clip.gain 迁移到此处）。
    #[serde(default = "default_gain")]
    pub gain: f32,

    // ── 媒体引用与元数据 ──
    #[serde(default)]
    pub source_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path_relative: Option<String>,
    #[serde(default)]
    pub duration_sec: Option<f64>,
    #[serde(default)]
    pub duration_frames: Option<u64>,
    #[serde(default)]
    pub source_sample_rate: Option<u32>,
    /// 源文件内容指纹（随工程持久化，用于外部文件变更检测与重匹配）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_file_fingerprint: Option<u64>,
    /// 运行时文件元数据（不持久化），用于本会话的外部文件变更检测。
    #[serde(skip)]
    pub source_file_mtime: Option<u64>,
    #[serde(skip)]
    pub source_file_size: Option<u64>,
    /// 内容身份：由**发布方**给出的、跨会话稳定的内容标识。
    ///
    /// 【为什么必须有它】分析缓存的键此前哈希的是 `source_path` + 文件元数据，而
    /// Capture 的素材是**会话私有的临时文件**：路径形如
    /// `<localdata>/pcm/hfs-ui-{pid}-{N}-/sources/source-{blake3}.wav`，其中 `N` 是
    /// 每个 `EditorSession` 自增的序号，会话 Drop 时整个目录被删。于是**同一份音频
    /// 换一个会话就换一个键** ⇒ 缓存全 miss ⇒ 整份重分析。现场表现就是"每次播放都
    /// 重新分析音高、参数线闪一下"。
    ///
    /// 取值约定：Capture 写 `capture://{take}`，ARA 写源的 `persistentID`，
    /// 普通文件写 `file://{规范化路径}`。缺失时（老工程、外部拖入）退回
    /// `source_path` + 文件元数据 —— 行为与改动前一致。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_id: Option<String>,

    /// 内容身份（权威值；见 [`ClipContentIdentity`]）。
    ///
    /// 【为什么与 `content_id` 并存而不是替换它】`content_id` 是既有工程格式的一部分，
    /// 也是 Capture 指纹表的键；本字段是它的**结构化超集**（令牌 + 代次）。两者由同一批
    /// 发布点一起写，`content_id` 只是"令牌的字符串形式"。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_identity: Option<ClipContentIdentity>,

    /// 波形预览与音高范围缓存（保存前由 `prepare_timeline_for_project_save` 清空）。
    #[serde(default)]
    pub waveform_preview: Option<Vec<f32>>,
    #[serde(default)]
    pub pitch_range: Option<PitchRange>,

    // ── 内容编辑参数 ──
    #[serde(alias = "trim_start_sec", default)]
    pub source_start_sec: f64,
    #[serde(alias = "trim_end_sec", default)]
    pub source_end_sec: f64,
    #[serde(default = "default_playback_rate")]
    pub playback_rate: f32,
    #[serde(default)]
    pub reversed: bool,
    #[serde(default)]
    pub loop_enabled: bool,

    /// 声道模式：0..=4，数值对齐 REAPER `CHANMODE`
    /// （0=正常 1=交换左右 2=混合单声道 3=仅左 4=仅右）。
    /// 语义实现唯一收敛在 [`crate::channel_mode`]；越界值在加载边界规范化为 0。
    #[serde(default)]
    pub channel_mode: i32,
    /// 源文件声道数（导入时由 header 探针记录；`None` = 未知，渲染期由
    /// 峰值头/解码结果回填内存投影，不强制回写工程）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_channels: Option<u16>,
    /// 声道判定档案（谁定的 / 定的什么 / 结论还有效吗）。
    ///
    /// 取代旧实现「工程版本号 < 5 ⇒ 无权威来源」的代理判据：`None` = 从未
    /// 判定或结论已失效（可被自动扫描改写），[`crate::channel_decision::ORIGIN_USER`]
    /// = 用户显式决定（自动扫描永不触碰）。语义见 [`crate::channel_decision`]。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel_decision: Option<crate::channel_decision::ChannelDecisionRecord>,

    // ── MIDI 内容（无音频源时） ──
    /// 音高线：音符事件列表（音高参考块 / MIDI 块的内容层）。
    ///
    /// **不变式 PN —— 音符是 Take 的媒体内容，坐标位于源域。**
    /// 它跨越 `[0, D)`，其中 `D = clip_take_media_duration_sec(take)`
    /// （纯音高参考块即"音符最大结束时间"，见 `clip_source_media_duration_sec`）；
    /// 可见的那一段由消费窗口 `[source_start_sec, source_end_sec)` 选出 ——
    /// 与选出音频的是同一个窗口。
    ///
    /// 因此**任何分割 / 修剪 / 变速都不得改写音符**：改的只能是窗口。
    /// 对一个音频 Clip 分割时改的是窗口、媒体文件一个字节都不动，音高参考块
    /// 必须与之同构。凡是写音符的路径，都必须写出源域坐标
    /// （见 `remap_midi_note_times` 与 `midi_remap_context`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub midi_note_data: Option<Vec<MidiNoteEvent>>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub midi_fill_gaps: bool,

    /// MIDI 内容的**权威**。None = 音频 Take（或旧音高参考镜像）。
    ///
    /// 不能与 `midi_note_data` 同时作为权威：旧字段只是本字段 role=PitchReference
    /// 时的兼容镜像。所有写入必须走 `set_midi_take` / `set_pitch_reference_notes`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub midi_take: Option<MidiTakeData>,

    /// 源域音节边界估计（可选附加字段；旧工程缺省为空）。
    ///
    /// 这是**可重算缓存**：源文件或算法版本变化时可整体重算。但它与纯显示缓存
    /// 不同 —— 用户手动合并引用了其中的稳定音节 ID，保存后应立刻可恢复，
    /// 因此不能像波形预览那样在落盘前清空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub syllable_analysis: Option<crate::pitch_analysis::TakeSyllableAnalysis>,

    /// GAME 初始分段基线（源域快照）。
    ///
    /// 【与 syllable_analysis 的分工】后者是“当前分析结果”，会被重分析整体替换；
    /// 本字段只在 GAME 第一次成功时写入，之后只有用户显式“刷新 GAME 基准”才改。
    /// “还原 GAME 分段”从本字段生成用户块，因此当前分析变化不会破坏还原结果。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub game_block_baseline: Option<crate::param_blocks::GameBlockBaseline>,

    // ── Take 级拉伸标记 / 包络（预留，Phase 2 起消费） ──
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stretch_markers: Vec<ClipStretchMarker>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub envelopes: Option<ClipTakeEnvelopeSet>,
}

/// 一条 Clip / Take 的 MIDI **内容种类**。
///
/// 【为什么不是“角色”】角色是互斥的：一条 take 要么是内容、要么是参考。而
/// “这条贝斯既是我要编辑的 MIDI，也是人声音高线的来源”是最常见的需求。
/// 音高来源因此搬到 `MidiTakeData::pitch_source` 上，成为一个**可选派生**；
/// 这里只剩“有没有 MIDI 内容”这一件事。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidiContentKind {
    /// 有权威 MIDI 内容（可编辑、可试听、可导出）。
    MidiTake,
    /// 只有旧版本的 `midi_note_data` 镜像（迁移前的纯音高参考块）。
    PitchReference,
}

impl ClipTake {
    /// 该 Take 是否**作为音高来源**覆盖原声（I20 的唯一判据）。
    ///
    /// 旧数据（只有 `midi_note_data`、没有 `midi_take`）按旧语义视为音高来源；
    /// 新 MIDI Take 只有在 `pitch_source.is_some()` 时才覆盖原声。
    pub fn has_pitch_source(&self) -> bool {
        match self.midi_take.as_ref() {
            Some(data) => data.has_pitch_source(),
            None => self.midi_note_data.is_some(),
        }
    }

    /// 这条 Take 有没有权威 MIDI 内容（与“是不是来源”正交）。
    pub fn is_midi_take(&self) -> bool {
        self.midi_take.is_some()
    }

    pub fn midi_content_kind(&self) -> Option<MidiContentKind> {
        self.midi_take
            .as_ref()
            .map(|_| MidiContentKind::MidiTake)
            .or_else(|| {
                self.midi_note_data
                    .as_ref()
                    .map(|_| MidiContentKind::PitchReference)
            })
    }

    pub fn midi_content(&self) -> Option<&MidiTakeData> {
        self.midi_take.as_ref()
    }

    /// 音高来源的派生行：只对“作为来源”的 Take 返回，且已经按选项压平。
    pub fn pitch_source_notes(&self) -> Option<Vec<MidiNoteEvent>> {
        if let Some(data) = self.midi_take.as_ref() {
            return data.pitch_source_notes();
        }
        self.midi_note_data.clone()
    }

    /// 时间轴/钢琴卷帘显示用的音符：角色无关，保留复调。
    pub fn midi_display_notes(&self) -> Option<&[MidiNoteEvent]> {
        self.midi_take
            .as_ref()
            .map(|data| data.notes.as_slice())
            .or(self.midi_note_data.as_deref())
    }

    pub fn midi_content_length_sec(&self) -> Option<f64> {
        self.midi_take
            .as_ref()
            .map(MidiTakeData::effective_length_sec)
            .filter(|length| length.is_finite() && *length > 1e-9)
            .or_else(|| {
                self.midi_note_data.as_ref().and_then(|notes| {
                    let end = notes.iter().map(|n| n.end_sec).fold(0.0f64, f64::max);
                    (end.is_finite() && end > 0.0).then_some(end)
                })
            })
    }

    /// 把权威 MIDI 内容与旧镜像整理到唯一自洽的状态。
    ///
    /// - `midi_take` 缺失、旧镜像存在 ⇒ 迁移为 `role=PitchReference`；
    /// - `role=PitchReference` ⇒ 写回旧镜像（旧的音高组装路径仍可读）；
    /// - `role=MidiTake` ⇒ 旧镜像必须清空，旧版本因此看不到“错误的音高覆盖”。
    pub fn normalize_midi_take(&mut self) {
        if let Some(mut data) = self.midi_take.take() {
            data.normalize();
            if data.content_hash.is_empty() {
                data.refresh_hash();
            }
            self.midi_take = Some(data);
        } else if let Some(notes) = self.midi_note_data.clone() {
            self.midi_take = Some(MidiTakeData::from_legacy_notes(
                notes,
                self.midi_fill_gaps,
                self.name.clone(),
            ));
        }
        self.sync_legacy_midi_mirror();
    }

    /// 写兼容镜像。只允许本函数与 `set_midi_take` 改这两个字段。
    pub fn sync_legacy_midi_mirror(&mut self) {
        match self.midi_take.as_ref() {
            Some(data) if data.has_pitch_source() => {
                self.midi_note_data = data.legacy_mirror_notes();
                self.midi_fill_gaps = data.pitch_source.options.fill_gaps;
            }
            Some(_) => {
                self.midi_note_data = None;
                self.midi_fill_gaps = false;
            }
            None => {}
        }
    }

    pub fn set_midi_take(&mut self, mut data: MidiTakeData) {
        data.normalize();
        data.refresh_hash();
        let content_length = data.effective_length_sec();
        /*
         * 【为什么要在覆盖之前取旧内容长度】source_end_sec 有两种身份：
         *
         * 1. **派生投影** —— 它等于旧 take 的内容长度（新建 / 导入 / 改内容长度时由本
         *    函数写入）。
         * 2. **显式窗口** —— Slip / 倒放 / Loop 把锚点写进去之后，它不再等于内容长度。
         *
         * 只有第 1 种才应该在内容长度变化时跟着走。判据是「旧 source_end 是否恰好
         * 等于旧内容长度」：显式写窗口的路径一定会让它偏离内容长度，所以这个等式
         * 成立就说明它只是内容长度的一个投影。
         *
         * 【不修会怎样】用户把内容长度从 4 秒改成 8 秒，source_end_sec 仍停在 4 秒；
         * Loop 的 clip_playback_window_sec / resolveMidiClipWindow 继续读旧窗口，
         * 于是「内容长度显示 8 秒、实际还在 4 秒里循环」，画布上的音符与听到的声音错位。
         */
        let previous_length = self
            .midi_take
            .as_ref()
            .map(MidiTakeData::effective_length_sec);
        let source_end_was_derived = previous_length
            .map(|length| (self.source_end_sec - length).abs() <= 1e-9)
            .unwrap_or(false);
        self.midi_take = Some(data);
        // 纯 MIDI Take 的 duration_sec 是内容长度投影，不是音频文件时长。
        // 它与 midi_take.length_sec 同源，供 Loop 周期与前端内容时长读取；
        // 有源媒体的音高参考/转换路径保留原音频元数据。
        if self.source_path.is_none() && content_length.is_finite() && content_length > 0.0 {
            self.duration_sec = Some(content_length);
            self.duration_frames = None;
            self.source_sample_rate = None;
            /*
             * 纯 MIDI Take 的源域终点默认就是内容长度：旧数据/空窗口若留着
             * 0 或旧 item 长度，倒放 Loop 的锚点会把整段相位折错。
             *
             * 【但只在**窗口为空**时补】Slip / 倒放 / Loop 的锚点是编辑命令
             * 显式写进去的。无条件覆盖会把它们抹平 —— 症状只在「滑完再改一个
             * 音符」时出现：窗口整体跳回内容长度，而用户以为自己只是改了个音高。
             * 同一份「源窗口只有一个写入口」的纪律见 `slipWindow.derivesSourceEnd`。
             */
            if source_end_was_derived
                || !self.source_end_sec.is_finite()
                || self.source_end_sec.abs() <= 1e-9
            {
                self.source_end_sec = content_length;
            }
        }
        self.sync_legacy_midi_mirror();
    }

    pub fn clear_midi_take(&mut self) {
        self.midi_take = None;
        self.midi_note_data = None;
        self.midi_fill_gaps = false;
    }

    pub fn set_pitch_reference_notes(&mut self, notes: Vec<MidiNoteEvent>, fill_gaps: bool) {
        let data = MidiTakeData::from_legacy_notes(notes, fill_gaps, self.name.clone());
        self.set_midi_take(data);
    }
}
impl ClipTake {
    /// 从 Clip 的 active-take 内存投影生成一个 Take。
    ///
    /// - takes 为空（旧工程 / 新建扁平 Clip）：`clip.playback_rate` 就是原
    ///   Take 的速率；
    /// - takes 非空：`clip.playback_rate` 是 Item×Take 的有效投影，反除
    ///   Item 速率以保留 Take 自身速率。
    pub fn from_clip(clip: &Clip) -> Self {
        let playback_rate = if clip.takes.is_empty() {
            clip.playback_rate
        } else {
            let clip_rate = if clip.clip_playback_rate.is_finite() && clip.clip_playback_rate > 1e-6
            {
                clip.clip_playback_rate
            } else {
                1.0
            };
            clip.playback_rate / clip_rate
        };
        Self {
            id: format!("{}_take_1", clip.id),
            name: if clip.takes.is_empty() {
                clip.name.clone()
            } else {
                clip.active_take().name.clone()
            },
            gain: crate::gain::clamp_take_gain(clip.gain),
            source_path: clip.source_path.clone(),
            source_path_relative: clip.source_path_relative.clone(),
            duration_sec: clip.duration_sec,
            duration_frames: clip.duration_frames,
            source_sample_rate: clip.source_sample_rate,
            content_id: clip.content_id.clone(),
            content_identity: clip.content_identity.clone(),
            source_file_fingerprint: clip.source_file_fingerprint,
            source_file_mtime: clip.source_file_mtime,
            source_file_size: clip.source_file_size,
            waveform_preview: clip.waveform_preview.clone(),
            pitch_range: clip.pitch_range.clone(),
            source_start_sec: clip.source_start_sec,
            source_end_sec: clip.source_end_sec,
            playback_rate,
            reversed: clip.reversed,
            loop_enabled: clip.loop_enabled,
            channel_mode: crate::channel_mode::TakeChannelMode::normalize_raw(clip.channel_mode),
            source_channels: clip.source_channels,
            // 投影里没有判定档案（它是 Take 的权威数据，不是可投影的媒体字段）：
            // 由 `sync_take_from_flat` 显式继承既有 Take 的档案，避免被抹掉。
            channel_decision: None,
            midi_note_data: clip.midi_note_data.clone(),
            midi_fill_gaps: clip.midi_fill_gaps,
            midi_take: clip.midi_take.clone(),
            syllable_analysis: None,
            game_block_baseline: None,
            stretch_markers: Vec::new(),
            envelopes: None,
        }
    }

    /// 把该 Take 的内容写入 Clip 的 active-take 内存投影。
    /// `Clip.playback_rate` 始终保存 Clip×Take 的有效播放倍率。
    pub fn apply_to_clip(&self, clip: &mut Clip) {
        let clip_rate = if clip.clip_playback_rate.is_finite() && clip.clip_playback_rate > 1e-6 {
            clip.clip_playback_rate
        } else {
            1.0
        };
        clip.gain = crate::gain::clamp_take_gain(self.gain);
        clip.source_path = self.source_path.clone();
        clip.source_path_relative = self.source_path_relative.clone();
        clip.duration_sec = self.duration_sec;
        clip.duration_frames = self.duration_frames;
        clip.source_sample_rate = self.source_sample_rate;
        clip.source_file_fingerprint = self.source_file_fingerprint;
        clip.source_file_mtime = self.source_file_mtime;
        clip.source_file_size = self.source_file_size;
        // 【内容身份跟着 take 走】分析缓存的键读的是 clip 上的这一项（见
        // `Clip::content_id`）；不投影的话它永远停在 None，键又退回私有路径。
        clip.content_id = self.content_id.clone();
        // 【take 没有身份时不得把已知身份抹掉】老工程的 take 里没有这一项，
        // 而扁平投影上可能已经由 `synthesize_content_identity` 补齐过一份 ——
        // 无条件覆盖会让内容键在"装载一次"之后又变回 `None`（= 不再分析）。
        let from_take = self.content_identity.clone();
        clip.content_identity = from_take.or_else(|| clip.content_identity.take());
        clip.waveform_preview = self.waveform_preview.clone();
        clip.pitch_range = self.pitch_range.clone();
        clip.source_start_sec = self.source_start_sec;
        clip.source_end_sec = self.source_end_sec;
        clip.playback_rate = clip_rate * self.playback_rate;
        clip.reversed = self.reversed;
        clip.loop_enabled = self.loop_enabled;
        clip.channel_mode = crate::channel_mode::TakeChannelMode::normalize_raw(self.channel_mode);
        clip.source_channels = self.source_channels;
        clip.midi_note_data = self.midi_note_data.clone();
        clip.midi_fill_gaps = self.midi_fill_gaps;
        clip.midi_take = self.midi_take.clone();
    }
}

/// Take 自身媒体内容的总时长；Loop 回绕周期优先使用该值。
pub(super) fn clip_take_media_duration_sec(take: &ClipTake) -> Option<f64> {
    // 纯 MIDI Take 的内容长度是权威；duration_sec/duration_frames 可能来自旧音频 take。
    if take.source_path.is_none() {
        if let Some(data) = take.midi_take.as_ref() {
            let length = data.effective_length_sec();
            if length.is_finite() && length > 0.0 {
                return Some(length);
            }
        }
    }
    if let (Some(frames), Some(sample_rate)) = (take.duration_frames, take.source_sample_rate) {
        if sample_rate > 0 && frames > 0 {
            return Some(frames as f64 / sample_rate as f64);
        }
    }
    if let Some(duration) = take.duration_sec.filter(|d| d.is_finite() && *d > 0.0) {
        return Some(duration);
    }
    if let Some(notes) = take.midi_note_data.as_ref() {
        let max_end = notes.iter().map(|n| n.end_sec).fold(0.0f64, f64::max);
        if max_end.is_finite() && max_end > 0.0 {
            return Some(max_end);
        }
    }
    None
}

/// 方向翻转（正放 ↔ 倒放）时保持**消费内容**不变的源窗口/锚点换算。
///
/// 非 Loop 的消费窗口正放为 `[ss, ss+span)`、倒放为 `[se−span, se)`，翻转
/// 方向必须以**翻转前的消费窗口**为准推导新方向的锚点字段 —— 派生窗口
/// 模型下非锚定方向的存储字段不参与消费数学、可能是陈旧值，直接翻转布尔
/// 会让消费内容跳变（如裁剪过的 Clip 倒放后播到陈旧 se 所指的文件末段）：
///
///   - 翻为倒放：`se := ss + span`（原正放消费窗口的终点成为倒放锚点）；
///   - 翻为正放：`ss := se − span`（原倒放消费窗口的起点成为正放锚点）。
///
/// Loop 的字段承载回绕锚点（引擎正放自 `mod(ss, D)` 升、倒放自 `mod(se, D)`
/// 降），换算同样以原方向的消费区间为准：
///
///   - 翻为倒放：原正放自锚点升 span 秒，消费终点为 `ss + span`；倒放自
///     锚点**下降**，故新锚 = `mod(ss + span, D)` —— 直接取 `mod(ss, D)`
///     会从原正放的起点降奏，播到锚点下方的另一段内容；
///   - 翻为正放：原倒放自锚点降 span 秒，消费起点为 `se − span`；正放自
///     锚点**上升**，故新锚 = `mod(se − span, D)`。
///
/// Loop 锚点按整文件回绕归一 —— 引擎对倒放锚先 `min(se, D)` 再 rem_euclid，
/// 存储 se 必须已落在 [0, D) 内，否则超界锚点被钳到 D 会错相。媒体时长未知
/// 时退化为原始字段直算（引擎侧 rem_euclid 仍会回绕）。
///
/// `span_sec` = length × clip_rate × take_rate（该 Take 的组合消费速率）。
pub fn flip_direction_source_window(
    flip_to_reversed: bool,
    loop_enabled: bool,
    span_sec: f64,
    media_total_sec: Option<f64>,
    source_start_sec: &mut f64,
    source_end_sec: &mut f64,
) {
    if loop_enabled {
        match media_total_sec {
            Some(d) if d.is_finite() && d > 1e-9 => {
                if flip_to_reversed {
                    *source_end_sec = (*source_start_sec + span_sec).rem_euclid(d);
                } else {
                    *source_start_sec = (*source_end_sec - span_sec).rem_euclid(d);
                }
            }
            _ => {
                if flip_to_reversed {
                    *source_end_sec = *source_start_sec + span_sec;
                } else {
                    *source_start_sec = *source_end_sec - span_sec;
                }
            }
        }
        return;
    }
    if flip_to_reversed {
        *source_end_sec = *source_start_sec + span_sec;
    } else {
        *source_start_sec = *source_end_sec - span_sec;
    }
}

/// [`flip_direction_source_window`] 的 Take 便捷封装：span 按该 Take 的
/// 组合消费速率（clip_rate × take.playback_rate）计算。在改写
/// `take.reversed` **之前**调用 —— 内部按“翻转前方向”读取消费窗口。
pub fn flip_take_playback_direction(take: &mut ClipTake, length_sec: f64, clip_rate: f64) {
    let take_rate = if take.playback_rate.is_finite() && take.playback_rate > 1e-6 {
        take.playback_rate as f64
    } else {
        1.0
    };
    let clip_rate = if clip_rate.is_finite() && clip_rate > 1e-6 {
        clip_rate
    } else {
        1.0
    };
    let span = length_sec.max(0.0) * clip_rate * take_rate;
    let media_total = clip_take_media_duration_sec(take);
    flip_direction_source_window(
        !take.reversed,
        take.loop_enabled,
        span,
        media_total,
        &mut take.source_start_sec,
        &mut take.source_end_sec,
    );
}

/// 对单个 Take 应用分割几何。
///
/// `clip_rate` 是 Clip 级倍率；每个 Take 的实际消费速率为
/// `clip_rate × take.playback_rate`。**只改消费窗口**（源域 `[source_start,
/// source_end)` 与 Loop 锚点），不改任何媒体内容；该函数总是执行，不受
/// "同步编辑所有 Take"设置影响。
///
/// 音高线（`midi_note_data`）同样属于"媒体内容"，因此这里**不触碰**它 ——
/// 见函数末尾的说明与不变式 PN。
pub(super) fn split_clip_take_window(
    take: &mut ClipTake,
    clip_rate: f64,
    left_len_sec: f64,
    right_len_sec: f64,
    is_right_side: bool,
) {
    // 先快照原始窗口：左右两侧必须都从同一个原始 Take 推导，
    // 不能在处理同一份字段时把左侧结果当作右侧输入。
    let orig_start = take.source_start_sec;
    let orig_end = take.source_end_sec;
    let take_rate = if take.playback_rate.is_finite() && take.playback_rate > 1e-6 {
        take.playback_rate as f64
    } else {
        1.0
    };
    let rate = (clip_rate.max(1e-6) * take_rate).max(1e-6);

    if take.loop_enabled {
        // 与旧版 Clip 分割完全一致：
        // - 左段保留原锚点与窗口，仅由容器长度截短；
        // - 右段锚点按左段消费量对完整媒体时长回绕。
        if is_right_side {
            let media_total =
                clip_take_media_duration_sec(take).unwrap_or_else(|| orig_end.max(orig_start));
            if media_total.is_finite() && media_total > 1e-9 {
                let mut consumed = left_len_sec * rate;
                consumed %= media_total;
                if consumed < 0.0 {
                    consumed += media_total;
                }
                if take.reversed {
                    let wrapped = (orig_end - consumed).rem_euclid(media_total);
                    take.source_end_sec = if wrapped <= 0.0 { media_total } else { wrapped };
                } else {
                    take.source_start_sec = (orig_start + consumed).rem_euclid(media_total);
                }
            }
        }
        // 左侧 Loop：不修改 source 窗口。
    } else if take.reversed {
        // 倒放消费窗口 [se−len·r, se)，锚定原始 se。
        if is_right_side {
            let new_end = orig_end - left_len_sec * rate;
            take.source_start_sec = new_end - right_len_sec * rate;
            take.source_end_sec = new_end;
        } else {
            take.source_start_sec = orig_end - left_len_sec * rate;
            take.source_end_sec = orig_end;
        }
    } else {
        // 正放派生窗口 [ss, ss+len·r)。
        if is_right_side {
            take.source_start_sec = orig_start + left_len_sec * rate;
            take.source_end_sec = take.source_start_sec + right_len_sec * rate;
        } else {
            take.source_start_sec = orig_start;
            take.source_end_sec = orig_start + left_len_sec * rate;
        }
    }

    // ── 音高线（MIDI 音符）**刻意不动** ──────────────────────────────────
    //
    // 不变式 PN（详见 `ClipTake::midi_note_data` 的文档）：音符是 Take 的
    // **媒体内容**，坐标位于源域；可见的那一段由上面的消费窗口选出 —— 与
    // 选出音频的是同一个窗口。
    //
    // 所以分割**只能改窗口，不能改音符**。旧实现在这里把音符平移到时间线
    // 域（右段 `-= left_len`）并裁剪/丢弃越界音符，与同一函数前半段按源域
    // 派生的窗口坐标系不一致：右段的音符整体落在自己的窗口之外，音高线
    // 直接消失；Loop 下 `place_note_occurrence_in_loop` 的锚点回绕也随之
    // 错相。此外内容时长 D（纯音高参考块 = 音符最大结束时间）会随裁剪变化，
    // 分割一次就把 Loop 周期永久改一次；胶合也无法还原。
    //
    // 交给下游的窗口求交即可：`generateMidiCurveFromNotes`（前端）、
    // `assemble_pitch_orig_from_cache` 的 MIDI 路径、`midi_export` 都按
    // 「音符 ∩ 消费窗口」取可见内容 —— 这正是本函数前半段已经为音频做好的事。
}

/// 批量建轨道的一项请求（`add_track_tree` 的输入）。
///
/// 【为什么父用下标而不是 id】调用方在建之前不可能知道新轨道的 id；用下标描述整棵
/// 树，一次调用就能描述完。代价：**父必须排在子之前**（DFS 先序）。
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackTreeNode {
    pub name: String,
    /// 父节点在**本次调用内**的下标；`None` = 根轨道。
    #[serde(default)]
    pub parent_index: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Track {
    pub id: String,
    pub name: String,
    /// 轨道分组父级；`None` 表示根轨道。始终序列化以兼容旧版本读取。
    #[serde(default)]
    pub parent_id: Option<String>,
    pub order: i32,
    /// 轨道音量/静音/独奏/合成开关/分析算法等基础参数属于工程语义内容，
    /// 始终序列化，避免依赖"缺省 = 默认值"的隐式规则（默认值可能在跨版本间变化）。
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default = "default_gain")]
    pub volume: f32,

    #[serde(default)]
    pub compose_enabled: bool,

    #[serde(default)]
    pub pitch_analysis_algo: PitchAnalysisAlgo,

    /// 轨道主题色，hex 字符串，如 "#4f8ef7"
    #[serde(default)]
    pub color: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Clip {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
    pub track_id: String,
    pub name: String,
    pub start_sec: f64,
    pub length_sec: f64,
    #[serde(default = "default_clip_color")]
    pub color: String,

    /// Take 集合：磁盘工程中媒体相关字段的权威来源。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub takes: Vec<ClipTake>,
    /// 当前活跃 take；旧工程反序列化后由 `normalize_takes()` 补齐。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_take_id: Option<String>,
    /// Clip 级播放倍率（对标 REAPER 的 Item 拉伸）。实际消费速率为
    /// `clip_playback_rate × active_take.playback_rate`。
    #[serde(default = "default_playback_rate")]
    pub clip_playback_rate: f32,

    // ────────────────────────────────────────────────────────────────────────
    // 以下媒体/内容字段是 active take 的内存投影：运行时兼容既有消费者，
    // 磁盘序列化已用 `skip_serializing` 省略（权威数据只保存在 `takes` 中）。
    // 修改后必须调用 `sync_take_from_flat()`；加载后调用 `normalize_takes()`。
    // ────────────────────────────────────────────────────────────────────────
    #[serde(default, skip_serializing)]
    pub source_path: Option<String>,
    #[serde(default, skip_serializing)]
    pub source_path_relative: Option<String>,
    #[serde(default, skip_serializing)]
    pub duration_sec: Option<f64>,
    #[serde(default, skip_serializing)]
    pub duration_frames: Option<u64>,
    #[serde(default, skip_serializing)]
    pub source_sample_rate: Option<u32>,
    /// 文件导入时的 mtime（Unix 时间戳，秒），用于检测外部文件替换/删除。
    /// 仅在程序运行期间有效，不持久化到工程文件。
    #[serde(skip)]
    pub source_file_mtime: Option<u64>,
    /// 源文件大小（字节），与 mtime 一起作为第一层元数据比对。
    /// 仅在程序运行期间有效，不持久化到工程文件。
    #[serde(skip)]
    pub source_file_size: Option<u64>,
    /// 源文件内容指纹（active take 投影；权威值保存在对应 `ClipTake`）。
    #[serde(default, skip_serializing)]
    pub source_file_fingerprint: Option<u64>,
    /// 内容身份（active take 投影；权威值保存在对应 `ClipTake`）。
    ///
    /// 【为什么分析缓存的键要读它】见 `ClipTake::content_id`：Capture 的素材是会话
    /// 私有临时文件，路径里的命名空间每个会话都不同。把路径拌进内容键，等于"每开
    /// 一次窗口就把整份音频重分析一遍"。
    ///
    /// 【为什么它必须能被序列化】会话侧的时间线是**经 JSON 重建**的（GUI 命名空间、
    /// 素材路径重写都在那条路上）。`skip_serializing` 的字段会在重建时丢掉，于是键又
    /// 退回私有路径 —— 那正是本轮要消灭的行为。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_id: Option<String>,
    /// 内容身份（active take 投影；权威值保存在对应 `ClipTake`）。
    ///
    /// 【为什么它必须参与序列化】与 `content_id` 同一条理由：会话侧的时间线是**经 JSON
    /// 重建**的，`skip_serializing` 的字段会在重建时丢掉，键又退回私有路径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_identity: Option<ClipContentIdentity>,
    /// 波形预览（active take 投影，保存前清空）。
    #[serde(default, skip_serializing)]
    pub waveform_preview: Option<Vec<f32>>,
    #[serde(default, skip_serializing)]
    pub pitch_range: Option<PitchRange>,

    /// Take 级增益（active take 投影；权威值在 `ClipTake::gain`）。
    ///
    /// 与 `clip_gain` 相乘得到可听增益，见 [`Clip::audible_gain`]。
    #[serde(default = "default_gain", skip_serializing)]
    pub gain: f32,
    /// **Item 级增益**（REAPER 的 `D_VOL` / `VOLPAN[0]`）。
    ///
    /// 【为什么必须单独一层】REAPER 的 item 增益与 take 增益是两个独立量，用户在时间轴
    /// 旋钮上拧的是 **item** 增益。此前本模型只有 take 一层，于是这里拧出来的值在导出
    /// 时被写进 `TAKEVOLPAN`，回到 REAPER 里看 item 旋钮仍是 0 dB —— 两层信息在
    /// 导入时被乘成一个数，导出时只能猜一层。
    ///
    /// 【为什么不与 `gain` 合并】合并就回到上面那个问题：item 与 take 是**两个**旋钮，
    /// 合成一个数之后无论导出到哪一层都会与用户的另一层设置对不上。
    #[serde(default = "default_gain")]
    pub clip_gain: f32,
    /// 片段级静音：**该片段不贡献任何输出**。
    ///
    /// 它不是一个“音频静音开关”，而是内容级门禁，按角色解释：
    /// - 音频 Clip：不参与播放/导出；
    /// - 音高参考块：不覆盖原始音高线（旧版语义原样保留）；
    /// - 普通 MIDI Take：不产生试听声音。
    ///
    /// 因此不需要迁移旧工程的静音含义，也不需要第二个 muted 属性；角色已经
    /// 是“输出是什么”的唯一判据。
    #[serde(default)]
    pub muted: bool,
    #[serde(alias = "trim_start_sec", default, skip_serializing)]
    pub source_start_sec: f64,
    #[serde(alias = "trim_end_sec", default, skip_serializing)]
    pub source_end_sec: f64,
    #[serde(default = "default_playback_rate", skip_serializing)]
    pub playback_rate: f32,
    #[serde(default, skip_serializing)]
    pub reversed: bool,
    /// 声道模式（active take 投影；0..=4 对齐 REAPER CHANMODE，
    /// 语义见 [`crate::channel_mode`]）。
    #[serde(default, skip_serializing)]
    pub channel_mode: i32,
    /// 源文件声道数（active take 投影；`None` = 导入时未记录）。
    #[serde(default, skip_serializing)]
    pub source_channels: Option<u16>,
    /// Loop（循环源）属性，对齐 REAPER / VEGAS 的 item LOOP 语义：
    ///
    /// 启用后对**整个原始媒体文件**做模运算回绕（"循环原始音频文件"）：
    ///   正放 src(t) = floor_mod(source_start + t·rate, D)
    ///   倒放 src(t) = floor_mod(source_end   − t·rate, D)
    /// 其中 D = 完整媒体时长。例：媒体 10s、锚点 2s 时，clip 的
    /// [0,8) 对应源 2~10s，[8,18) 对应源 0~10s，以此类推。
    ///
    /// - 延伸/裁短等操作不受源媒体长度限制；向左延伸会回退锚点并环绕；
    /// - 该字段随工程文件持久化；旧版本工程缺失时按"为新的音频块启用循环"
    ///   设置迁移（见 open_project 的 v4 迁移逻辑）。
    #[serde(default, skip_serializing)]
    pub loop_enabled: bool,
    /// 吸附偏移（秒）：相对 Clip 起点的偏移，默认 0。与倒放无关 ——
    /// 倒放时它依然表示"距 Clip 起点偏移 X"的位置。
    /// 对标 REAPER / VEGAS 的 item snap offset；旧工程缺失时按 0 补齐。
    #[serde(default)]
    pub snap_offset_sec: f64,
    #[serde(default)]
    pub fade_in_sec: f64,
    #[serde(default)]
    pub fade_out_sec: f64,
    /// 淡入曲线类型（旧版命名枚举；仅作读取兼容保留，不再序列化写出）。
    #[serde(default = "default_fade_curve", skip_serializing)]
    pub fade_in_curve: String,
    /// 淡出曲线类型（旧版命名枚举；仅作读取兼容保留，不再序列化写出）。
    #[serde(default = "default_fade_curve", skip_serializing)]
    pub fade_out_curve: String,
    /// 淡入形状：REAPER 的浮点形状 id（整数 0..6 为标准七预设：
    /// 0=线性、1/2=轻微凸/凹、3/4=陡峭凸/凹、5/6=轻微/锐利 S；
    /// 小数变体（如 1.1、5.1）为 REAPER 扩展编码，原样透传保存。
    /// 对标 REAPER FADEIN 行首槽位）。默认 0（线性）。
    #[serde(default)]
    pub fade_in_shape: f64,
    /// 淡出形状（语义同 [`Clip::fade_in_shape`]）。
    #[serde(default)]
    pub fade_out_shape: f64,
    /// 淡入曲率，对标 REAPER `D_FADEINDIR`，范围 [-1, 1]；默认 0。
    #[serde(default)]
    pub fade_in_dir: f64,
    /// 淡出曲率，对标 REAPER `D_FADEOUTDIR`，范围 [-1, 1]；默认 0。
    #[serde(default)]
    pub fade_out_dir: f64,
    /// 淡入 S 参数（REAPER ≥7.81 的 `D_FADEINDIR2_NEW`），范围 [-1, 1]；默认 0。
    ///
    /// 与 [`Clip::fade_in_dir`] 一起构成宿主**连续两轴**的权威状态，由
    /// [`crate::fade_curves::fade_gain_axes`] 求值。独立 App 与旧轴宿主恒为 0
    /// （没有这根轴）。此前它只存在于 [`ClipStatePatch`]，于是独立 App 的 S 写入被
    /// 静默丢弃、插件也无法把"未变的 S"与"改了的 S"区分开。
    #[serde(default)]
    pub fade_in_s: f64,
    /// 淡出 S 参数（语义同 [`Clip::fade_in_s`]）。
    #[serde(default)]
    pub fade_out_s: f64,

    /// 自动交叉淡化长度（秒，由剪辑重叠派生；**不覆盖手动 fade**）。
    ///
    /// 对齐 REAPER 的存储方式：手动 fade（`fade_in_sec` / `fade_out_sec`）始终保留，
    /// 自动交叉淡化独立记录在 `auto_fade_*_sec`。渲染/显示使用“有效 fade”：
    /// `auto_fade_*_sec > 0` 时用自动值，否则用手动值。分离后自动值归 0，
    /// 手动 fade 自然恢复。
    ///
    /// 旧版本工程没有这两个字段（serde default = 0），有效 fade = 手动值，完全兼容。
    #[serde(default)]
    pub auto_fade_in_sec: f64,
    #[serde(default)]
    pub auto_fade_out_sec: f64,

    /// Clip 级别的声码器曲线覆盖（None = 使用 Track 级别的 extra_curves）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_curves: Option<HashMap<String, Vec<f32>>>,

    /// Clip 级别的声码器静态参数覆盖（None = 使用 Track 级别的 extra_params）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_params: Option<HashMap<String, f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formant_morph: Option<ClipFormantMorph>,

    /// MIDI 音符数据（active take 投影；仅用于 MIDI clip，无音频源）。
    ///
    /// 坐标语义见 [`ClipTake::midi_note_data`] 的不变式 PN：**源域**坐标，
    /// 由消费窗口选出可见段。**不是**"相对 clip 起点"的局部坐标 ——
    /// 只有当 `source_start_sec == 0` 且速率为 1 时两者才恰好重合。
    #[serde(default, skip_serializing)]
    pub midi_note_data: Option<Vec<MidiNoteEvent>>,

    /// 是否在 pitch_orig 组装时填补 MIDI 音符之间的空隙（旧镜像）。
    #[serde(default, skip_serializing)]
    pub midi_fill_gaps: bool,

    /// MIDI Take 的 active-take 投影（不落盘；权威在 `ClipTake.midi_take`）。
    #[serde(default, skip_serializing)]
    pub midi_take: Option<MidiTakeData>,

    /// 循环**回绕周期**（源域秒）；`None` = 按媒体总时长（历史行为）。
    ///
    /// 【它解决什么】内核的 Loop 数学按**整份媒体**取模，而 REAPER 的循环源回绕的是
    /// take 的**可播放区间**：有 SOURCE SECTION 时是 section 长度。少了这个字段，
    /// "带 SECTION 的循环 take"每一圈的相位都比宿主偏一点 —— 听得出、看不出。
    ///
    /// 【为什么是一个新字段而不是改语义】`None` 时两个既有取值函数的行为**逐位不变**
    /// （见 [`clip_loop_period_sec`]），因此旧工程、独立 App 导入、纯 MIDI clip 全部
    /// 不受影响；只有装配器明确知道 section 长度时才填它。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_period_sec: Option<f64>,
}

/// 旧命名曲线枚举 → （REAPER 浮点形状 id, 曲率）。
///
/// 仅用于读取兼容迁移（v3 与早期开发版 v4 工程里的
/// `fade_in_curve`/`fade_out_curve` 字符串）。旧曲线只影响渲染装饰，
/// 音频引擎从未应用过，因此近似映射不构成听感回退：
/// - linear → 形状 0（线性）
/// - exponential（t² 起伏偏晚）→ 形状 2（轻微凹）
/// - logarithmic（√t 起伏偏早）→ 形状 1（轻微凸）
/// - sine / scurve（对称平滑）→ 形状 5（轻微 S）
pub fn legacy_curve_to_fade_spec(curve: &str) -> (f64, f64) {
    match curve {
        "exponential" => (2.0, 0.0),
        "logarithmic" => (1.0, 0.0),
        "sine" | "scurve" => (5.0, 0.0),
        _ => (0.0, 0.0),
    }
}

/// 把可能带负号的曲率夹紧到 REAPER 允许的范围 [-1, 1]。
pub fn clamp_fade_dir(dir: f64) -> f64 {
    dir.clamp(-1.0, 1.0)
}

/// 新版“分割过渡淡化曲线”预设 id → （形状 id, 淡入默认曲率, 淡出默认曲率）。
///
/// id 与前端 `reaperFade.ts` 的 `FADE_PRESETS` / `DEFAULT_FADE_DIR_BY_SHAPE`
/// 对应（四元组顺序：shape / dir-in / dir-out）。`"keep"`（分割后保留原
/// Clip 曲线，不修改）由调用方在转换前拦截为 `curve=None`，本函数只认
/// 预设 id；未知值返回 None（调用方按“不修改”处理）。
pub fn split_transition_curve_spec(curve: &str) -> Option<(f64, f64, f64)> {
    match curve {
        "linear" => Some((0.0, 0.0, 0.0)),
        "convexSlight" => Some((1.0, 0.0, 0.0)),
        "lateSlight" => Some((2.0, 1.0, -1.0)),
        "convexSharp" => Some((3.0, -1.0, 1.0)),
        "lateSharp" => Some((4.0, 1.0, -1.0)),
        "sSlight" => Some((5.0, 0.0, 0.0)),
        "sSharp" => Some((6.0, 0.0, 0.0)),
        _ => None,
    }
}

impl Clip {
    fn active_take_mut(&mut self) -> Option<&mut ClipTake> {
        if self.takes.is_empty() {
            self.sync_take_from_flat();
        }
        let index = self
            .active_take_index()
            .min(self.takes.len().saturating_sub(1));
        self.takes.get_mut(index)
    }

    fn active_take_ref(&self) -> Option<&ClipTake> {
        self.takes.get(self.active_take_index())
    }

    /// 内容身份的**唯一写入口**：同时写扁平投影与 active take。
    ///
    /// 【为什么必须有这一个方法】身份是"同一事实只有一份"的那一份：只写扁平投影
    /// 会在下一次 `sync_take_from_flat()` 被 take 的空值盖回去，只写 take 会让
    /// 读扁平投影的消费者（内容键、渲染键、摘要）看到旧值。两条路径都必须经过这里。
    pub fn set_content_identity(&mut self, identity: ClipContentIdentity) {
        self.content_identity = Some(identity.clone());
        let index = self
            .active_take_index()
            .min(self.takes.len().saturating_sub(1));
        if let Some(take) = self.takes.get_mut(index) {
            take.content_identity = Some(identity);
        }
    }

    /// 这条 clip 的**内容身份**：发布方写的优先；没有时按它的媒体引用兜底合成。
    ///
    /// 【为什么兜底必须存在】"没有身份"在本轮之后意味着"不分析、不渲染音高"。
    /// 让一条老工程 / 外部拖入的片段因为少一个字段就永久失去参数线，比兜底更糟。
    /// 兜底同时也是一条**读数**：它一旦真的被用到，就说明某个发布点漏了 —— 见下面
    /// 那条限流 DEBUG。
    ///
    /// 【为什么兜底不等于"在键里现读"】兜底在装载边界（[Self::normalize_takes]）已经
    /// 把结果**写进字段**，此后再走这里就是直接读字段。只有"从没经过装载边界"的
    /// 调用方才会走到合成分支，而那条路径上不存在第二份视图。
    pub fn resolved_content_identity(&self) -> Option<ClipContentIdentity> {
        if let Some(identity) = self.content_identity.as_ref() {
            return Some(identity.clone());
        }
        let derived = self.synthesize_content_identity();
        if derived.is_some() {
            crate::log_limiter::emit_limited_key(
                log::Level::Debug,
                &format!("pitch.identity.derived.{}", self.id),
                format_args!(
                    "[pitch] clip {} carries no published content identity; deriving one from its                      media reference (a publish point is missing)",
                    self.id
                ),
            );
        }
        derived
    }

    /// 内容身份的**兜底合成**：发布方没给时按"这条 clip 引用的内容"合成一次。
    ///
    /// 【为什么允许兜底，却禁止在键里现读】兜底只在**装载边界**（[Self::normalize_takes]）
    /// 跑一次，结果写进 clip 本身，此后所有视图读到的都是同一份值。而"在键里现读"
    /// 是每个视图各自读一次**自己那一份**字段（渲染视图的 `source_path` 是 ARA 源的
    /// persistentID，编辑器视图是物化分析副本的路径）—— 那才是"同一个内容两个键"的来源。
    fn synthesize_content_identity(&self) -> Option<ClipContentIdentity> {
        if let Some(content_id) = self.content_id.as_deref().filter(|id| !id.is_empty()) {
            return Some(ClipContentIdentity::from_published_token(content_id));
        }
        let path = self
            .source_path
            .as_deref()
            .filter(|path| !path.is_empty())?;
        Some(ClipContentIdentity::for_file(path))
    }

    pub fn has_pitch_source(&self) -> bool {
        self.active_take_ref()
            .is_some_and(ClipTake::has_pitch_source)
            || (self.midi_note_data.is_some() && !self.is_midi_take())
    }

    pub fn is_midi_take(&self) -> bool {
        self.active_take_ref().is_some_and(ClipTake::is_midi_take)
    }

    pub fn midi_content_kind(&self) -> Option<MidiContentKind> {
        self.active_take_ref()
            .and_then(ClipTake::midi_content_kind)
            .or_else(|| {
                self.midi_note_data
                    .as_ref()
                    .map(|_| MidiContentKind::PitchReference)
            })
    }

    pub fn pitch_source_notes(&self) -> Option<Vec<MidiNoteEvent>> {
        self.active_take_ref()
            .and_then(ClipTake::pitch_source_notes)
            .or_else(|| self.midi_note_data.clone())
    }

    pub fn midi_display_notes(&self) -> Option<&[MidiNoteEvent]> {
        self.active_take_ref()
            .and_then(ClipTake::midi_display_notes)
            .or(self.midi_note_data.as_deref())
    }

    pub fn midi_content_length_sec(&self) -> Option<f64> {
        self.active_take_ref()
            .and_then(ClipTake::midi_content_length_sec)
            .or_else(|| {
                self.midi_note_data.as_ref().and_then(|notes| {
                    let end = notes.iter().map(|note| note.end_sec).fold(0.0f64, f64::max);
                    (end.is_finite() && end > 0.0).then_some(end)
                })
            })
    }

    /// 权威 MIDI 内容的唯一写入口（**Clip 层**）。写完整投影与兼容镜像，避免三处状态漂移。
    ///
    /// 【它与 `ClipTake::set_midi_take` 的分工（D-15）】权威数据住在 Take 上，
    /// 因此**全部语义**（规范化、内容哈希、纯 MIDI Take 的 `duration_sec` 投影、
    /// 以及"只在窗口为空时补 `source_end_sec`"这条纪律）都在
    /// `ClipTake::set_midi_take` 里，本函数只做三件事：确保有 Take、委派、把结果
    /// 投影回 Clip。
    ///
    /// 两个同名函数曾经各自演化过一次：窗口纪律只加在 Take 那份上，于是从 Clip
    /// 入口写进来的内容会把 Slip 写下的锚点抹平。把分工写在这里，是因为**名字
    /// 相同而语义不同**的函数在 review 里看不出来 —— 只有注释能。
    pub fn set_midi_take(&mut self, data: MidiTakeData) {
        if self.takes.is_empty() {
            self.sync_take_from_flat();
        }
        let take_id = self
            .active_take_id
            .clone()
            .or_else(|| self.takes.first().map(|take| take.id.clone()));
        if let Some(take_id) = take_id {
            if let Some(take) = self.takes.iter_mut().find(|take| take.id == take_id) {
                take.set_midi_take(data);
                let take = take.clone();
                take.apply_to_clip(self);
            }
        }
    }

    pub fn set_pitch_reference_notes(&mut self, notes: Vec<MidiNoteEvent>, fill_gaps: bool) {
        if self.takes.is_empty() {
            self.sync_take_from_flat();
        }
        let take_id = self
            .active_take_id
            .clone()
            .or_else(|| self.takes.first().map(|take| take.id.clone()));
        if let Some(take_id) = take_id {
            if let Some(take) = self.takes.iter_mut().find(|take| take.id == take_id) {
                take.set_pitch_reference_notes(notes, fill_gaps);
                let take = take.clone();
                take.apply_to_clip(self);
            }
        }
    }

    pub fn clear_midi_take(&mut self) {
        if let Some(take) = self.active_take_mut() {
            take.clear_midi_take();
            let take = take.clone();
            take.apply_to_clip(self);
        }
    }

    pub fn sync_legacy_midi_mirror(&mut self) {
        for take in &mut self.takes {
            take.sync_legacy_midi_mirror();
        }
        if let Some(take) = self.takes.get(self.active_take_index()).cloned() {
            take.apply_to_clip(self);
        }
    }
    /// 该片段当前**可听**的线性增益（item × take）。
    ///
    /// 【为什么要一个入口】两层增益相乘这件事若散落在渲染、混音、导出、波形各处，
    /// 漏乘一处的表现是"某个环节声音大了/小了一半"，而这类偏差在单测里几乎看不出来。
    /// 统一走这里，谁要增益谁调它。
    pub fn item_gain(&self) -> f32 {
        crate::gain::clamp_gain(self.clip_gain)
    }

    /// Active take 层（REAPER take D_VOL）。**保号**：负值是极性反转。
    pub fn take_gain(&self) -> f32 {
        crate::gain::clamp_take_gain(self.gain)
    }

    /// 可听增益（AppOwned）：item × take，保留极性。
    ///
    /// 两层各自钳制；乘积只做防溢出钳制（±GAIN_PRODUCT_MAX），不再压回单层上限。
    /// 非有限乘积回退 1.0，避免一个坏字段把整段变成 NaN。
    pub fn audible_gain(&self) -> f32 {
        let product = self.item_gain() * self.take_gain();
        if !product.is_finite() {
            1.0
        } else {
            product.clamp(
                -crate::gain::GAIN_PRODUCT_MAX,
                crate::gain::GAIN_PRODUCT_MAX,
            )
        }
    }

    /// 波形/表头用的幅度：可听增益的绝对值。
    pub fn audible_gain_abs(&self) -> f32 {
        self.audible_gain().abs()
    }

    /// 按所有权作用域给出渲染增益。
    ///
    /// HostOwned（ARA）下 item / take / track 全由宿主施加，本进程必须返回 1.0；
    /// 显示仍读 item_gain / take_gain，二者互不影响。
    pub fn render_gain(&self, scope: crate::gain::GainScope) -> f32 {
        match scope {
            crate::gain::GainScope::AppOwned => self.audible_gain(),
            crate::gain::GainScope::HostOwned => 1.0,
        }
    }

    /// 给本 Clip 的 Take 盖"用户显式设置声道模式"的封印。
    ///
    /// `all_takes` 为真时覆盖全部 Take（跟随"同步编辑所有 Take"设置），否则只盖
    /// active take。自动声道扫描会跳过带此封印的 Take。
    ///
    /// 每枚封印都记下**该 Take 当时的模式**（`chosen_mode`）—— 这是封印可信的
    /// 凭据（见 `ChannelDecisionRecord::is_trusted_user_seal`）。
    pub fn seal_user_channel_mode(&mut self, all_takes: bool) {
        let active_id = self.active_take_id.clone();
        for take in self.takes.iter_mut() {
            let is_active = active_id.as_deref() == Some(take.id.as_str());
            if all_takes || is_active {
                take.channel_decision = Some(crate::channel_decision::ChannelDecisionRecord::user(
                    take.channel_mode,
                ));
            }
        }
    }
    /// 读取期兼容：把旧命名曲线字符串换算成 (shape, dir)。
    ///
    /// 规则：字符串为空（VocalShifter 导入等哨兵）或新字段已由工程文件显式
    /// 提供且非默认时不动 —— 这里的实现采用"空字符串才视为未设置"的策略，
    /// 因为 `#[serde(default)]` 无法区分"缺省 0"与"显式 0"，而旧数据里
    /// 只要写过淡变就必然带有非空曲线字符串。
    pub fn reconcile_legacy_fade_fields(&mut self) {
        let (in_shape, in_dir) = legacy_curve_to_fade_spec(&self.fade_in_curve);
        if !self.fade_in_curve.is_empty() {
            self.fade_in_shape = in_shape;
            self.fade_in_dir = in_dir;
            self.fade_in_curve.clear();
        }
        let (out_shape, out_dir) = legacy_curve_to_fade_spec(&self.fade_out_curve);
        if !self.fade_out_curve.is_empty() {
            self.fade_out_shape = out_shape;
            self.fade_out_dir = out_dir;
            self.fade_out_curve.clear();
        }
        self.fade_in_dir = clamp_fade_dir(self.fade_in_dir);
        self.fade_out_dir = clamp_fade_dir(self.fade_out_dir);
    }

    /// 有效淡入长度：自动交叉淡化启用时用自动值，否则用手动值。
    pub fn effective_fade_in_sec(&self) -> f64 {
        if self.auto_fade_in_sec > 0.0 {
            self.auto_fade_in_sec
        } else {
            self.fade_in_sec
        }
    }

    /// 有效淡出长度：自动交叉淡化启用时用自动值，否则用手动值。
    pub fn effective_fade_out_sec(&self) -> f64 {
        if self.auto_fade_out_sec > 0.0 {
            self.auto_fade_out_sec
        } else {
            self.fade_out_sec
        }
    }

    /// 当前活跃 take 的下标；takes 为空时返回 0（调用方应先 `normalize_takes()`）。
    pub fn active_take_index(&self) -> usize {
        self.active_take_id
            .as_deref()
            .and_then(|id| self.takes.iter().position(|t| t.id == id))
            .unwrap_or(0)
    }

    /// 当前活跃 take。调用前必须保证 takes 非空（反序列化/构造边界统一调用
    /// `normalize_takes()`）。
    pub fn active_take(&self) -> &ClipTake {
        assert!(
            !self.takes.is_empty(),
            "active_take() on empty takes — normalize_takes() must run at load/construct boundaries"
        );
        let idx = self.active_take_index().min(self.takes.len() - 1);
        &self.takes[idx]
    }

    pub fn take(&self, take_id: &str) -> Option<&ClipTake> {
        self.takes.iter().find(|t| t.id == take_id)
    }

    /// 修复**塌陷**的源窗口（跨度 ≤ 1e-9，或任一端非有限）。
    ///
    /// 【为什么只修塌陷，不按派生公式重写】非 Loop 正放的 `source_end_sec` 确实
    /// 等于 `source_start + length × rate`，但 **Loop 与倒放的 `source_end_sec` 是
    /// 独立锚点** —— 它与派生值不相等是合法且必要的（"带 SECTION 的循环 take"
    /// 与"倒放前导静音"都靠这个差值表达）。无条件重写会把锚点语义整条抹掉，
    /// 而那正是上一轮 `set_midi_take` 踩过的坑。
    ///
    /// 塌陷则是**没有任何合法解释**的状态：跨度是所有 Loop / 回绕 / 平铺数学的
    /// 周期来源，归零之后一条 115 秒的片段会被放大 23 042 倍。
    ///
    /// @returns 是否改动（调用方据此打一行日志并重新同步 Take 投影）。
    pub fn normalize_source_window(&mut self) -> bool {
        /// 比一帧（5 ms）还小三个数量级的周期没有任何可显示的解释。
        ///
        /// 【为什么它必须被清掉，而不是留着】`loop_period_sec` 是所有回绕 /
        /// 平铺数学的周期来源，而消费端按「每个源片段 ceil(跨度 / 周期) 块」展开。
        /// 1e-7 s 的周期配一条 257 s 的片段就是每音符 2.5e6 块 —— 实测（前端
        /// `paramBlockComposition.degenerateLoop.test.ts`）200 音符就把 JS 堆撑到
        /// 4 GB 并 OOM，用户看到的是"按住 Alt 拖一下 MIDI Take，整个窗口死掉"。
        /// 清成 `None` 让推导链回落到内容时长 / 窗口跨度，两者都必然 > 一帧。
        const LOOP_PERIOD_MIN_SEC: f64 = 1e-6;
        let mut changed = false;
        if let Some(period) = self.loop_period_sec {
            if !period.is_finite() || period <= LOOP_PERIOD_MIN_SEC {
                self.loop_period_sec = None;
                changed = true;
            }
        }
        let start = self.source_start_sec;
        let end = self.source_end_sec;
        let finite = start.is_finite() && end.is_finite();
        /*
         * 两种没有合法解释的状态：
         * - **塌陷**：跨度 ≤ 1e-9（周期归零，一条 115 s 的片段被放大 23 042 倍）；
         * - **内翻**：Loop 窗口 `end < start`。Loop 的 `[start, end)` 就是存储的
         *   回绕窗口本身，倒过来之后跨度是负数，回绕数学整体反向。现场记录里
         *   确有这种片段（`window=[-54.855,-170.066) span=-115.211 loop=true`），
         *   而旧守卫只看 `|end - start|`，内翻的绝对值是正的，于是被当成健康。
         *
         * 倒放**不在此列**：倒放的 `source_start = source_end − 跨度`，恒有
         * `start < end`，不存在内翻写法。
         */
        let inside_out = finite && self.loop_enabled && end < start - 1e-9;
        if finite && !inside_out && (end - start).abs() > 1e-9 {
            return changed;
        }
        let rate = if self.playback_rate.is_finite() && self.playback_rate > 1e-6 {
            self.playback_rate as f64
        } else {
            1.0
        };
        // 与前端 `clipSourceWindow.MIN_SPAN_SEC` 同一口径：零长度片段也要有正跨度。
        let consumed = (self.length_sec.max(0.0) * rate).max(1e-6);
        let repaired_start = if start.is_finite() { start } else { 0.0 };
        let repaired_end = if self.loop_enabled {
            // Loop：优先用一个完整回绕周期（与音频/曲线读的是同一个 D）。
            match clip_source_media_duration_sec(self) {
                Some(duration) if duration.is_finite() && duration > 1e-9 => {
                    repaired_start + duration
                }
                _ => repaired_start + consumed,
            }
        } else {
            repaired_start + consumed
        };
        self.source_start_sec = repaired_start;
        self.source_end_sec = repaired_end;
        changed = true;
        changed
    }

    /// 把 active-take 内存投影写回 `takes` 中的对应条目；takes 为空时
    /// 由投影生成一个 Take。用于旧工程反序列化与运行时字段修改后的同步。
    pub fn sync_take_from_flat(&mut self) {
        let mut projection = ClipTake::from_clip(self);
        if self.takes.is_empty() {
            projection.normalize_midi_take();
            self.active_take_id = Some(projection.id.clone());
            self.takes.push(projection);
            return;
        }
        let idx = self.active_take_index().min(self.takes.len() - 1);
        let existing = self.takes[idx].clone();
        projection.id = existing.id.clone();
        projection.name = existing.name.clone();
        projection.stretch_markers = existing.stretch_markers;
        projection.envelopes = existing.envelopes;
        // 音节分析是 Take 的权威数据，不在 Clip 投影里。必须显式继承，
        // 否则每次 sync（加载 / 保存 / 拖动）都会把它抹掉，重开工程就丢块。
        projection.syllable_analysis = existing.syllable_analysis;
        projection.game_block_baseline = existing.game_block_baseline;
        // 判定档案是 Take 的权威数据，不在投影里：必须显式继承，否则每一次
        // `sync_clip_takes_from_flat()`（加载/编辑/保存路径上到处都是）都会把
        // 它抹成 None，折叠结论随之丢失并反复重判。
        projection.channel_decision = existing.channel_decision;
        if existing.source_file_mtime.is_some() {
            projection.source_file_mtime = existing.source_file_mtime;
        }
        if existing.source_file_size.is_some() {
            projection.source_file_size = existing.source_file_size;
        }
        if projection.source_file_fingerprint.is_none() {
            projection.source_file_fingerprint = existing.source_file_fingerprint;
        }
        if projection.content_id.is_none() {
            projection.content_id = existing.content_id;
        }
        // 【身份同一条纪律】投影里没有身份时继承既有权威 —— 否则每一次
        // `sync_clip_takes_from_flat()` 都会把发布方给的身份抹成 None，
        // 内容键随即退回"现读路径"，两个视图又算出两个键。
        if projection.content_identity.is_none() {
            projection.content_identity = existing.content_identity;
        }
        // MIDI 内容不在扁平投影里时就继承既有权威（见 `ClipTake::midi_take`）。
        // 否则每次 audio 字段 sync 都会把刚导入的 MIDI 擦掉。
        if projection.midi_take.is_none() {
            projection.midi_take = existing.midi_take;
        }
        projection.normalize_midi_take();
        self.active_take_id = Some(existing.id);
        self.takes[idx] = projection;
    }

    /// 统一规范化：旧工程（无 takes）由投影生成单 Take；新工程（有 takes）
    /// 把 active take 物化到投影。任何加载/合并/构造边界都应调用。
    pub fn normalize_takes(&mut self) {
        // 【兜底身份必须补在投影之前】`ClipTake::from_clip` 会把它搬进 take，
        // 之后所有视图读到的都是这一份 —— 见 `synthesize_content_identity`。
        if self.content_identity.is_none() {
            if let Some(identity) = self.synthesize_content_identity() {
                // 【两个投影一起写】只写扁平投影会让 take 永远停在 `None`，而
                // `inherit_media` / 工程保存读的是 take —— 一次装配继承就会把身份丢掉。
                self.set_content_identity(identity);
            }
        }
        // 声道模式原始值先规范化（越界 → Normal），再物化投影。
        for take in &mut self.takes {
            take.channel_mode =
                crate::channel_mode::TakeChannelMode::normalize_raw(take.channel_mode);
            take.normalize_midi_take();
        }
        if self.takes.is_empty() {
            self.sync_take_from_flat();
            return;
        }
        let idx = self.active_take_index().min(self.takes.len() - 1);
        let take = self.takes[idx].clone();
        self.active_take_id = Some(take.id.clone());
        take.apply_to_clip(self);
    }

    /// 把旧工程“唯一那层增益”提升到 item 层（一次性迁移，幂等）。
    ///
    /// 【为什么必须做】在 item / take 拆成两层之前，工程里只有一个增益，而且存在
    /// **take** 上。旋钮从此编辑 item 层 —— 不提升的话，用户打开旧工程会看到旋钮
    /// 停在 0 dB，却仍然听见当初那个 −6 dB，两边对不上。
    ///
    /// 【判据】只有"item 层仍是 1.0 且所有 take 增益彼此相同"时才提升：把 G 搬到
    /// item、把各 take 置 1，可听增益 `clip_gain × take.gain` **逐位不变**。
    /// 多 take 各自不同时无法用一个数代表整组，原样保留。
    pub fn migrate_legacy_gain_split(&mut self) -> bool {
        if self.takes.is_empty() || (self.clip_gain - 1.0).abs() > f32::EPSILON {
            return false;
        }
        let first = self.takes[0].gain;
        if !self
            .takes
            .iter()
            .all(|take| (take.gain - first).abs() < 1e-6)
        {
            return false;
        }
        if (first - 1.0).abs() < 1e-6 {
            return false;
        }
        self.clip_gain = crate::gain::clamp_gain(first);
        for take in &mut self.takes {
            take.gain = 1.0;
        }
        self.gain = 1.0;
        true
    }

    /// 活跃 take 的声道模式（takes 为空时按 Normal；不依赖投影物化）。
    pub fn take_channel_mode(&self) -> crate::channel_mode::TakeChannelMode {
        crate::channel_mode::TakeChannelMode::from_raw(self.channel_mode)
    }

    /// 活跃 take 的源声道数（未记录时 `None`）。
    pub fn take_source_channels(&self) -> Option<u16> {
        self.source_channels
    }

    /// 清空波形预览缓存（active 投影 + 全部 Take）。
    ///
    /// 片段导出/跨进程剪贴板在序列化前调用：只清投影不够 —— `takes` 是
    /// 磁盘权威，残留的 Take 预览会在下一次 normalize/sync 时回流，
    /// 且会随片段载荷一起序列化（体积膨胀）。
    pub fn clear_waveform_preview_caches(&mut self) {
        self.waveform_preview = None;
        for take in &mut self.takes {
            take.waveform_preview = None;
        }
    }

    /// 切换 active take，并把选中 take 物化到内存投影。
    pub fn switch_active_take(&mut self, take_id: &str) -> Result<(), String> {
        if self.takes.is_empty() {
            self.sync_take_from_flat();
        }
        let idx = self
            .takes
            .iter()
            .position(|t| t.id == take_id)
            .ok_or_else(|| format!("take not found: {}", take_id))?;
        self.active_take_id = Some(self.takes[idx].id.clone());
        let take = self.takes[idx].clone();
        take.apply_to_clip(self);
        Ok(())
    }

    /// 循环切换 active take。单 take 时为 no-op。
    pub fn cycle_active_take(&mut self, direction: i32) -> bool {
        if self.takes.len() <= 1 {
            return false;
        }
        let current = self.active_take_index();
        let next = if direction >= 0 {
            (current + 1) % self.takes.len()
        } else {
            (current + self.takes.len() - 1) % self.takes.len()
        };
        let next_id = self.takes[next].id.clone();
        self.active_take_id = Some(next_id.clone());
        if let Some(take) = self.take(&next_id).cloned() {
            take.apply_to_clip(self);
        }
        true
    }

    /// 为复制/粘贴/跨工程合并生成全新的 take id，并保持 active 指向。
    pub fn remap_take_ids(&mut self) {
        let old_active = self.active_take_id.clone();
        let mut new_active = None;
        for take in &mut self.takes {
            let old_id = take.id.clone();
            let new_id = new_id("take");
            if old_active.as_deref() == Some(old_id.as_str()) {
                new_active = Some(new_id.clone());
            }
            take.id = new_id;
        }
        if let Some(active) = new_active {
            self.active_take_id = Some(active);
        } else if !self.takes.is_empty() {
            self.active_take_id = Some(self.takes[0].id.clone());
        }
    }

    /// 追加一个 Take；返回其 id。
    pub fn add_take(&mut self, take: ClipTake) -> String {
        let id = if take.id.is_empty() {
            new_id("take")
        } else {
            take.id.clone()
        };
        let mut take = take;
        take.id = id.clone();
        self.takes.push(take);
        id
    }

    /// 删除 Take；最后一个 Take 不可删除。删除 active take 时自动切到第一个。
    pub fn remove_take(&mut self, take_id: &str) -> Result<(), String> {
        if self.takes.len() <= 1 {
            return Err("cannot remove the last take".to_string());
        }
        let idx = self
            .takes
            .iter()
            .position(|t| t.id == take_id)
            .ok_or_else(|| format!("take not found: {}", take_id))?;
        let removing_active = self.active_take_id.as_deref() == Some(take_id);
        self.takes.remove(idx);
        if removing_active {
            let first_id = self.takes[0].id.clone();
            self.switch_active_take(&first_id)?;
        }
        Ok(())
    }

    /// 重命名 Take。
    pub fn rename_take(&mut self, take_id: &str, name: &str) -> Result<(), String> {
        let found = self
            .takes
            .iter_mut()
            .find(|t| t.id == take_id)
            .ok_or_else(|| format!("take not found: {}", take_id))?;
        found.name = name.trim().to_string();
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClipStatePatch {
    pub name: Option<String>,
    pub start_sec: Option<f64>,
    pub length_sec: Option<f64>,
    /// **Take 级**增益（take 属性面板用；REAPER 的 take `D_VOL`）。
    ///
    /// 【为什么名字里必须带 `take`】它此前叫裸 `gain`，而前端的"时间轴行内编辑/双击
    /// 复位"把 **item** 层的值发在这个键上 —— 写入层与显示层从此错位。现场的表现是
    /// 一对镜像读数：`gain=4.0 expected 1.0` 与 `gain=1.0 expected 4.0`（+12 dB 与
    /// 0 dB 各错一次）。字段名自己说明层，这类错位在写代码时就看得见。
    ///
    /// 【`alias = "gain"` 只服务旧前端/旧工程】新代码一律发 `takeGain`；别名存在的
    /// 意义是"不因为一次改名把已经保存的载荷读丢"，不是"裸 gain 也可以继续用"。
    #[serde(default, alias = "gain")]
    pub take_gain: Option<f32>,
    /// **Item 级增益**（时间轴旋钮用；REAPER 的 `D_VOL`）。
    ///
    /// 与 `take_gain` 分开：两者在 REAPER 里是两个旋钮，合成一个数就再也分不回去。
    pub item_gain: Option<f32>,
    pub muted: Option<bool>,
    pub source_start_sec: Option<f64>,
    pub source_end_sec: Option<f64>,
    pub playback_rate: Option<f32>,
    /// Clip 级播放倍率；修饰键拉伸修改的是这一层，不改动 Take 自身速率。
    pub clip_playback_rate: Option<f32>,
    pub reversed: Option<bool>,
    #[serde(default)]
    pub loop_enabled: Option<bool>,
    pub snap_offset_sec: Option<f64>,
    pub fade_in_sec: Option<f64>,
    pub fade_out_sec: Option<f64>,
    pub fade_in_shape: Option<f64>,
    pub fade_out_shape: Option<f64>,
    /// 淡变曲率。**落哪个宿主字段取决于宿主版本**：REAPER ≤ 7.80 写
    /// `D_FADEINDIR`，≥ 7.81 写 `D_FADEINDIR_NEW`（区间标注见官方头文件
    /// `sdk/reaper_plugin_functions.h`）。独立 App 用的是它自己的曲率轴。
    pub fade_in_dir: Option<f64>,
    pub fade_out_dir: Option<f64>,
    /// 淡变 S 参数。只对 REAPER ≥ 7.81 有意义（`D_FADEINDIR2_NEW`）；
    /// 旧宿主与独立 App 没有这个概念，写入会被**明确拒绝**而不是静默丢弃。
    #[serde(default)]
    pub fade_in_s: Option<f64>,
    #[serde(default)]
    pub fade_out_s: Option<f64>,
    pub auto_fade_in_sec: Option<f64>,
    pub auto_fade_out_sec: Option<f64>,
    pub color: Option<String>,
    pub formant_morph: Option<ClipFormantMorph>,
    /// 声道模式（0..=4，对齐 REAPER CHANMODE；语义见 [`crate::channel_mode`]）。
    ///
    /// 与 gain / reversed / loop_enabled 同属**内容级**属性，因此也参与
    /// "同步编辑所有 Take"（全局设置 [`crate::config::sync_edits_across_takes`]）。
    #[serde(default)]
    pub channel_mode: Option<i32>,
    /// 插件宿主适配的REAPER item I_GROUPID；独立App不会填此字段。
    #[serde(default, rename = "hostGroupId")]
    pub host_group_id: Option<i32>,
}

/// Tempo Map 变化点携带的音阶覆盖数据（None = 跟随工程音阶）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TempoScaleData {
    /// 内置音阶键名（如 "C"、"Db"）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// 自定义音阶名称。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// 自定义音阶音级集合（0-11）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<Vec<u8>>,
}

/// Tempo Map 变化点（时间锚定：position_sec 绝对秒）。
/// 拍号为 None 表示“跟随之前的拍号”（0 位置初始点必须显式携带拍号）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TempoPointData {
    pub id: String,
    pub position_sec: f64,
    pub bpm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerator: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denominator: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<TempoScaleData>,
}

/// 宿主提供的**完整** tempo map 与拍号（REAPER 原生 markers / ARA musical context）。
///
/// 【为什么放在内核】它要参与 `compose_plugin_tempo_map` 这个纯函数（可独立单测），
/// 而插件的 ARA 读取与 REAPER 读取共用同一份结构 —— 两份同形类型必然漂移。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HostTempoMap {
    /// `(位置秒, BPM)`，按位置升序。
    pub tempo: Vec<(f64, f64)>,
    /// `(位置秒, 分子, 分母)`，按位置升序。
    pub meter: Vec<(f64, u32, u32)>,
}

impl HostTempoMap {
    /// 指定时刻的 BPM（取不晚于该时刻的最后一个点；早于第一个点则取第一个）。
    pub fn bpm_at(&self, position_sec: f64) -> Option<f64> {
        self.tempo
            .iter()
            .rev()
            .find(|(at, _)| *at <= position_sec + 1e-9)
            .or_else(|| self.tempo.first())
            .map(|(_, bpm)| *bpm)
    }

    /// 指定时刻的拍号（同上口径）。
    pub fn meter_at(&self, position_sec: f64) -> Option<(u32, u32)> {
        self.meter
            .iter()
            .rev()
            .find(|(at, _, _)| *at <= position_sec + 1e-9)
            .or_else(|| self.meter.first())
            .map(|(_, numerator, denominator)| (*numerator, *denominator))
    }

    /// 是否含任何可用读数。
    pub fn is_empty(&self) -> bool {
        self.tempo.is_empty() && self.meter.is_empty()
    }
}

/// 速度权威：谁说了算。
///
/// 【为什么是运行时读数而不是静态能力位】宿主改 tempo map 会翻转它（加了 tempo
/// marker / 删了 / ARA musical context 到达），需要随 `plugin_bootstrap_changed`
/// 重发；而能力位是启动时的一次性快照。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TempoAuthority {
    /// 宿主有完整的 tempo map → BPM / 拍号 / tempo map 由宿主决定（只读）。
    HostMap,
    /// 宿主没有 tempo map → 插件自管（可编辑、可存）。
    PluginOwned,
}

impl TempoAuthority {
    pub const fn as_str(self) -> &'static str {
        match self {
            TempoAuthority::HostMap => "host_map",
            TempoAuthority::PluginOwned => "plugin",
        }
    }
}

/// 把宿主 tempo map / 插件自管 tempo map 与插件音阶点合成一条 Tempo Map。
///
/// - `host`：宿主提供的完整 tempo map（REAPER markers / ARA musical context）；
/// - `plugin_map`：宿主没有 tempo map 时插件自管的 map（EditState / CaptureEdits）；
/// - `scale_points`：插件自有的音阶变化点（全局设置）；
/// - `base_scale`：0 位置初始点的工程基准音阶记录；
/// - `fallback_*`：宿主单点读数（种子）。
///
/// 【为什么是纯函数】它参与 projection 哈希，必须可独立单测；确定性 id 也在这里
/// 统一分配（随机 id 会让"内容没变"的两次投影哈希不同 → 每轮整体重载）。
///
/// 返回 `None` = 没有任何 map（时间线回到全局 bpm）。
pub fn compose_plugin_tempo_map(
    host: Option<&HostTempoMap>,
    plugin_map: Option<&[TempoPointData]>,
    scale_points: &[crate::config::PluginScalePoint],
    base_scale: &TempoScaleData,
    fallback_bpm: f64,
    fallback_numerator: u32,
    fallback_denominator: u32,
) -> Option<Vec<TempoPointData>> {
    let bpm = if fallback_bpm.is_finite() && fallback_bpm > 0.0 {
        fallback_bpm
    } else {
        120.0
    };
    let numerator = fallback_numerator.clamp(1, 32);
    let denominator = if matches!(fallback_denominator, 1 | 2 | 4 | 8 | 16 | 32) {
        fallback_denominator
    } else {
        4
    };
    let clamp_den = |value: u32| -> u32 {
        if matches!(value, 1 | 2 | 4 | 8 | 16 | 32) {
            value
        } else {
            4
        }
    };

    // ── 1. 骨架：宿主 map 优先；其次插件自管 map ──
    let mut points: Vec<TempoPointData> = Vec::new();
    if let Some(host) = host.filter(|map| !map.is_empty()) {
        let mut positions: Vec<f64> = host
            .tempo
            .iter()
            .map(|(sec, _)| *sec)
            .chain(host.meter.iter().map(|(sec, _, _)| *sec))
            .filter(|sec| sec.is_finite())
            .map(|sec| sec.max(0.0))
            .collect();
        positions.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        positions.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        if positions.first().is_none_or(|sec| *sec > 1e-9) {
            positions.insert(0, 0.0);
        }
        for (index, position) in positions.into_iter().enumerate() {
            let point_bpm = host
                .bpm_at(position)
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(bpm);
            let (point_numerator, point_denominator) =
                host.meter_at(position).unwrap_or((numerator, denominator));
            points.push(TempoPointData {
                id: format!("plugin-tempo-{index}"),
                position_sec: position,
                bpm: point_bpm.clamp(10.0, 960.0),
                numerator: Some(point_numerator.clamp(1, 32)),
                denominator: Some(clamp_den(point_denominator)),
                scale: None,
            });
        }
    } else if let Some(map) = plugin_map.filter(|map| !map.is_empty()) {
        points = map.to_vec();
        points.sort_by(|a, b| {
            a.position_sec
                .partial_cmp(&b.position_sec)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        points.dedup_by(|a, b| (a.position_sec - b.position_sec).abs() < 1e-6);
        if points.first().is_none_or(|point| point.position_sec > 1e-9) {
            let first = points.first().cloned();
            points.insert(
                0,
                TempoPointData {
                    id: "plugin-tempo-0".to_string(),
                    position_sec: 0.0,
                    bpm: first.as_ref().map(|p| p.bpm).unwrap_or(bpm),
                    numerator: Some(
                        first
                            .as_ref()
                            .and_then(|p| p.numerator)
                            .unwrap_or(numerator),
                    ),
                    denominator: Some(
                        first
                            .as_ref()
                            .and_then(|p| p.denominator)
                            .map(clamp_den)
                            .unwrap_or(denominator),
                    ),
                    scale: None,
                },
            );
        }
        points[0].position_sec = 0.0;
        if points[0].numerator.is_none() || points[0].denominator.is_none() {
            points[0].numerator = Some(points[0].numerator.unwrap_or(numerator));
            points[0].denominator = Some(points[0].denominator.unwrap_or(denominator));
        }
    }

    // ── 2. 音阶点：同位置写 scale；不在就插一个新点（bpm / 拍号取该位置的生效值）──
    let mut scales: Vec<(f64, TempoScaleData)> = scale_points
        .iter()
        .filter_map(|point| {
            let point = point.normalized()?;
            Some((
                point.position_sec,
                TempoScaleData {
                    key: point.key,
                    name: point.name,
                    notes: point.notes,
                },
            ))
        })
        .collect();
    scales.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    scales.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);

    if points.is_empty() && scales.is_empty() {
        return None;
    }

    if points.is_empty() {
        points.push(TempoPointData {
            id: "plugin-tempo-0".to_string(),
            position_sec: 0.0,
            bpm,
            numerator: Some(numerator),
            denominator: Some(denominator),
            scale: Some(base_scale.clone()),
        });
    } else if points[0].scale.is_none()
        && scales.first().is_none_or(|(position, _)| *position > 1e-9)
    {
        // 0 位置初始点即工程基准记录：没有音阶覆盖时携带工程基准音阶。
        points[0].scale = Some(base_scale.clone());
    }

    // 生效值查询（骨架是阶梯函数：取不晚于该位置的最后一个点）。
    fn effective_bpm(points: &[TempoPointData], position: f64) -> Option<f64> {
        points
            .iter()
            .rev()
            .find(|point| point.position_sec <= position + 1e-9)
            .or_else(|| points.first())
            .map(|point| point.bpm)
    }
    fn effective_meter(points: &[TempoPointData], position: f64) -> Option<(u32, u32)> {
        let mut carry: Option<(u32, u32)> = None;
        for point in points {
            if point.position_sec > position + 1e-9 {
                break;
            }
            if let (Some(n), Some(d)) = (point.numerator, point.denominator) {
                carry = Some((n, d));
            }
        }
        carry.or_else(|| {
            points
                .iter()
                .find_map(|point| match (point.numerator, point.denominator) {
                    (Some(n), Some(d)) => Some((n, d)),
                    _ => None,
                })
        })
    }

    for (position, scale) in scales {
        if let Some(point) = points
            .iter_mut()
            .find(|point| (point.position_sec - position).abs() < 1e-6)
        {
            point.scale = Some(scale);
        } else {
            let point_bpm = effective_bpm(&points, position).unwrap_or(bpm);
            let (point_numerator, point_denominator) =
                effective_meter(&points, position).unwrap_or((numerator, denominator));
            points.push(TempoPointData {
                id: String::new(),
                position_sec: position.max(0.0),
                bpm: point_bpm,
                numerator: Some(point_numerator.clamp(1, 32)),
                denominator: Some(clamp_den(point_denominator)),
                scale: Some(scale),
            });
        }
    }

    points.sort_by(|a, b| {
        a.position_sec
            .partial_cmp(&b.position_sec)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    points.dedup_by(|a, b| (a.position_sec - b.position_sec).abs() < 1e-6);
    for (index, point) in points.iter_mut().enumerate() {
        if point.id.is_empty() || point.id.starts_with("plugin-tempo-") {
            point.id = format!("plugin-tempo-{index}");
        }
    }
    Some(points)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineState {
    pub tracks: Vec<Track>,
    pub clips: Vec<Clip>,
    #[serde(default)]
    pub selected_track_id: Option<String>,
    #[serde(default)]
    pub selected_clip_id: Option<String>,
    pub bpm: f64,
    /// Seconds before the first complete bar (pickup / lead-in offset). 0 = none.
    #[serde(default)]
    pub bar_offset_sec: f64,
    /// Beats in the pickup before the first complete bar. 0 = none.
    #[serde(default)]
    pub pickup_beats: f64,
    #[serde(default)]
    pub playhead_sec: f64,
    pub project_sec: f64,

    #[serde(
        default,
        skip_serializing_if = "btree_map_string_track_params_is_empty"
    )]
    pub params_by_root_track: BTreeMap<String, TrackParamsState>,

    #[serde(
        default = "default_project_scale_notes",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub project_scale_notes: Vec<u8>,

    /// Tempo Map（None = 无 Tempo Map，使用全局 BPM/拍号/音阶）。
    /// 点按 position_sec 升序；第一个点必须位于 0。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tempo_map: Option<Vec<TempoPointData>>,

    #[serde(default = "default_next_track_order")]
    pub next_track_order: i32,

    #[serde(default, skip_serializing_if = "hash_set_string_is_empty")]
    pub disabled_group_ids: HashSet<String>,
}

/// 时间线的**内容指纹**：只要 GUI 会看到的量变了，它就变。
///
/// 【它解决什么】\`plugin_host_changed\` 会让前端重取整份时间线（实测单条 1.9 MB）。
/// 此前每条通知都无条件推进 \`host_version\`，于是"宿主里什么都没变"也会触发一次全量
/// 往返；而重取本身又会推动上游再走一遍 —— 环一旦闭合就停不下来（实测 2~4 份整图
/// 每秒，页面堆冲到 1 GB 以上，状态栏一直闪"加载中"）。
///
/// 指纹只回答一个问题：**这份时间线与上一份相比，用户能看出区别吗**。
/// 看不出 ⇒ 不通知：前端手上那份就是最新的。
///
/// 【覆盖范围】id、几何、轨道结构、take 列表、参数数组、音阶与速度。刻意**不**包含
/// \`selected_*\` 与 \`playhead_sec\` —— 那是纯交互状态，选择事件与
/// \`get_playback_state\` 已经各有一条通道；把它们并进来会让"点一下片段"也触发一次
/// 整图重取。
///
/// 【为什么是 FNV-1a】这里要回答的是"这两份**几乎一样**的图有没有区别"，所以需要
/// 对"相邻两次只有一两个字节不同"敏感、又足够快（每次通知都要算一遍）。密码学哈希
/// 在这里只多花时间。
///
/// 【为什么有渲染指纹变体】同一份指纹喂两个读者，而它们对"键"的敏感度不同：
/// 前端看得到键的 presence（`pitch_orig_key` 为空的根，参数线画成半透明 —— 用户
/// 可见），渲染器不读键（渲染输入是曲线本身）。渲染指纹因此排除那两个 presence
/// 位：一次键的 None↔Some 抖动（失配一轮的 INVALIDATE、重载清键再组装）不改任何
/// 曲线值，却会让含位的指纹推进 ⇒ 排一轮输出完全相同的重渲染 ⇒ 状态栏"渲染中"
/// 随每次播放/重载闪（REAPER 23:40:34 实测：起播一拍之内两轮整段 mixdown，
/// max_abs 逐位相同）。曲线内容变化仍然推进 —— 真重算不会被漏。
pub fn timeline_render_fingerprint(timeline: &TimelineState) -> u64 {
    timeline_fingerprint_impl(timeline, false, false)
}

pub fn timeline_fingerprint(timeline: &TimelineState) -> u64 {
    timeline_fingerprint_impl(timeline, true, false)
}

/// User-authored timeline content, independent of asynchronous baseline analysis.
pub fn timeline_edit_fingerprint(timeline: &TimelineState) -> u64 {
    timeline_fingerprint_impl(timeline, false, true)
}
fn timeline_fingerprint_impl(
    timeline: &TimelineState,
    key_presence: bool,
    edits_only: bool,
) -> u64 {
    struct Hasher(u64);
    impl Hasher {
        fn bytes(&mut self, bytes: &[u8]) {
            for byte in bytes {
                self.0 ^= u64::from(*byte);
                self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        fn u64(&mut self, value: u64) {
            self.bytes(&value.to_le_bytes());
        }
        fn f64(&mut self, value: f64) {
            // 非有限值全部折成同一个哨兵：它们对用户是同一件事（"没有值"），
            // 而 NaN 的位模式有几十种，逐位比会让指纹在无变化时抖动。
            self.u64(if value.is_finite() {
                value.to_bits()
            } else {
                u64::MAX
            });
        }
        fn flag(&mut self, value: bool) {
            self.u64(u64::from(value));
        }
        fn text(&mut self, value: &str) {
            self.u64(value.len() as u64);
            self.bytes(value.as_bytes());
        }
        fn maybe(&mut self, value: Option<&str>) {
            self.text(value.unwrap_or(""));
        }
        fn curve(&mut self, values: &[f32]) {
            self.u64(values.len() as u64);
            for value in values {
                self.u64(u64::from(value.to_bits()));
            }
        }
    }
    let mut h = Hasher(0xcbf2_9ce4_8422_2325);
    h.u64(timeline.tracks.len() as u64);
    for track in &timeline.tracks {
        h.text(&track.id);
        h.text(&track.name);
        h.u64(track.order as u64);
        h.maybe(track.parent_id.as_deref());
        h.flag(track.muted);
        h.flag(track.solo);
        h.f64(f64::from(track.volume));
        h.flag(track.compose_enabled);
        h.text(track.pitch_analysis_algo.id());
        h.text(&track.color);
    }
    h.u64(timeline.clips.len() as u64);
    for clip in &timeline.clips {
        h.text(&clip.id);
        h.text(&clip.track_id);
        h.text(&clip.name);
        h.f64(clip.start_sec);
        h.f64(clip.length_sec);
        h.f64(clip.source_start_sec);
        h.f64(clip.source_end_sec);
        h.f64(f64::from(clip.playback_rate));
        h.f64(f64::from(clip.clip_playback_rate));
        h.flag(clip.reversed);
        h.flag(clip.loop_enabled);
        h.flag(clip.muted);
        h.f64(clip.loop_period_sec.unwrap_or(f64::NAN));
        h.u64(clip.channel_mode as u64);
        h.f64(f64::from(clip.gain));
        h.f64(f64::from(clip.clip_gain));
        h.f64(clip.fade_in_sec);
        h.f64(clip.fade_out_sec);
        h.f64(clip.fade_in_shape);
        h.f64(clip.fade_out_shape);
        h.f64(clip.fade_in_dir);
        h.f64(clip.fade_out_dir);
        h.f64(clip.fade_in_s);
        h.f64(clip.fade_out_s);
        h.f64(clip.snap_offset_sec);
        h.maybe(clip.group_id.as_deref());
        h.maybe(clip.source_path.as_deref());
        h.maybe(clip.active_take_id.as_deref());
        h.maybe(clip.midi_content_kind().map(|kind| match kind {
            MidiContentKind::MidiTake => "midi_take",
            MidiContentKind::PitchReference => "pitch_reference",
        }));
        h.flag(clip.has_pitch_source());
        h.u64(clip.midi_display_notes().map_or(0, |notes| notes.len()) as u64);
        h.f64(clip.midi_content_length_sec().unwrap_or(f64::NAN));
        h.flag(
            clip.midi_take
                .as_ref()
                .is_some_and(|data| data.preview.enabled),
        );
        h.u64(clip.takes.len() as u64);
        for take in &clip.takes {
            h.text(&take.id);
            h.text(&take.name);
            h.maybe(take.source_path.as_deref());
            h.f64(take.source_start_sec);
            h.f64(take.source_end_sec);
            h.f64(f64::from(take.playback_rate));
            h.flag(take.reversed);
            h.flag(take.loop_enabled);
            h.u64(take.channel_mode as u64);
            // MIDI Take 的内容与状态全部参与指纹：`content_hash` 覆盖
            // notes / expression / length / 源 BPM / tick / 各条地图，其余
            // 不在哈希里的状态（来源规则、出处、名字、预览、弯音范围）单独
            // 写入。只哈希“有没有 MIDI / 几条音符”会让只改力度、音高、通道
            // 或来源规则的编辑拿不到新 revision（MCP 的 committed 也会判 false）。
            if let Some(data) = take.midi_take.as_ref() {
                h.text(&data.content_hash);
                h.text(&serde_json::to_string(&data.pitch_source).unwrap_or_default());
                h.text(&serde_json::to_string(&data.pitch_target).unwrap_or_default());
                h.text(&data.name);
                h.text(&data.source_path);
                h.u64(data.pitch_bend_ranges.len() as u64);
                for value in data.pitch_bend_ranges {
                    h.u64(u64::from(value.to_bits()));
                }
                h.text(&serde_json::to_string(&data.preview).unwrap_or_default());
            } else if let Some(notes) = take.midi_note_data.as_ref() {
                // 旧工程的兼容镜像（尚未迁移成 MidiTakeData 的边界态）。
                h.text(&serde_json::to_string(notes).unwrap_or_default());
                h.flag(take.midi_fill_gaps);
            }
        }
    }
    // 【选择必须进指纹】插件里没有单独的选择事件通道 —— 宿主改选区时 GUI 能拿到的
    // 唯一信号就是 `plugin_host_changed`。把它排除在外，用户点一下片段界面就会停在
    // 旧选区上。`playhead_sec` 则**不进**：它由 `get_playback_state` 单独送，且每帧
    // 都在变。
    if !edits_only {
        h.maybe(timeline.selected_track_id.as_deref());
        h.maybe(timeline.selected_clip_id.as_deref());
    }
    h.f64(timeline.bpm);
    h.f64(timeline.bar_offset_sec);
    h.f64(timeline.pickup_beats);
    h.f64(timeline.project_sec);
    h.u64(timeline.project_scale_notes.len() as u64);
    h.bytes(&timeline.project_scale_notes);
    h.u64(timeline.tempo_map.as_ref().map_or(0, Vec::len) as u64);
    for point in timeline.tempo_map.iter().flatten() {
        h.text(&point.id);
        h.f64(point.position_sec);
        h.f64(point.bpm);
        h.u64(u64::from(point.numerator.unwrap_or(0)));
        h.u64(u64::from(point.denominator.unwrap_or(0)));
        h.u64(u64::from(point.scale.is_some()));
        if let Some(scale) = &point.scale {
            h.maybe(scale.key.as_deref());
            h.maybe(scale.name.as_deref());
            h.u64(scale.notes.as_ref().map_or(0, Vec::len) as u64);
            for note in scale.notes.iter().flatten() {
                h.u64(u64::from(*note));
            }
        }
    }
    let mut disabled_groups: Vec<&String> = timeline.disabled_group_ids.iter().collect();
    disabled_groups.sort();
    h.u64(disabled_groups.len() as u64);
    for id in disabled_groups {
        h.text(id);
    }
    if !edits_only {
        h.u64(timeline.params_by_root_track.len() as u64);
    }
    for (root, params) in &timeline.params_by_root_track {
        let active_pitch = params
            .pitch_edit
            .iter()
            .rposition(|v| *v != 0.)
            .map_or(0, |i| i + 1);
        let active_tension = params
            .tension_edit
            .iter()
            .rposition(|v| *v != 0.)
            .map_or(0, |i| i + 1);
        if edits_only {
            if active_pitch == 0
                && active_tension == 0
                && params.extra_params.is_empty()
                && params.extra_curves.is_empty()
                && params.param_block_edits.is_empty()
                && params.extra_params_removed.is_empty()
            {
                continue;
            }
            h.text(root);
            // frame_period_ms affects how every user curve maps to seconds.
            h.f64(params.frame_period_ms);
            h.curve(&params.pitch_edit[..active_pitch]);
            h.curve(&params.tension_edit[..active_tension]);
            let sorted: std::collections::BTreeMap<_, _> = params.extra_params.iter().collect();
            for (key, value) in sorted {
                h.text(key);
                h.f64(*value);
            }
            let mut removed: Vec<&String> = params.extra_params_removed.iter().collect();
            removed.sort();
            h.u64(removed.len() as u64);
            for key in removed {
                h.text(key);
            }
            // The edit-set `revision` is a monotonic concurrency token that a
            // history jump deliberately advances (see `set_history_position_guarded`);
            // only the block content is user-authored state worth fingerprinting.
            let block_edits = serde_json::to_value(&params.param_block_edits)
                .map(|mut value| {
                    if let Some(map) = value.as_object_mut() {
                        map.remove("revision");
                    }
                    value
                })
                .unwrap_or(serde_json::Value::Null);
            h.text(&serde_json::to_string(&block_edits).unwrap_or_default());
        } else {
            h.text(root);
            h.f64(params.frame_period_ms);
            h.flag(params.pitch_edit_user_modified);
            h.curve(&params.pitch_edit);
            // 【原线必须进指纹】`pitch_orig` / `dyn_orig` 是用户在参数编辑器里真正
            // 看到的那条线，而 `plugin_host_changed` 是"分析算完了、界面该重取"的唯一
            // 通用信号。以前只哈希 `pitch_edit`：分析把 `pitch_orig` 从全 0 填成真值后
            // 指纹纹丝不动 ⇒ 前端永远不重取 ⇒ 用户看到一片空白，直到他自己画一笔
            // （那次写入改了 `pitch_edit` 才顺带触发一次重取）。这正是"捕获完毕后没有
            // 立即展示原始音高线、必须手动画线才开始分析"的成因之一。
            h.curve(&params.pitch_orig);
            h.curve(&params.dyn_orig);
            // 【键的 presence 只进"GUI 看得到"的那份指纹】参数线透明度跟着它走（见
            // `timeline_render_fingerprint` 的说明）；渲染输入不含键，渲染指纹跳过。
            if key_presence {
                h.flag(params.pitch_orig_key.is_some());
                h.flag(params.dyn_orig_key.is_some());
            }
        }
        if !edits_only {
            h.curve(&params.tension_edit);
        }
        let mut keys: Vec<&String> = params.extra_curves.keys().collect();
        keys.sort();
        h.u64(keys.len() as u64);
        for key in keys {
            h.text(key);
            h.curve(&params.extra_curves[key]);
        }
    }
    h.0
}

/// Deserialization default (older project files lack the field): the next
/// track order starts at 1, matching `TimelineState::default()`.
fn default_next_track_order() -> i32 {
    1
}

// `pub(crate)`：`app.rs` 的 `AppState::history_depths` 要按同一个上限算深度。
pub const MAX_UNDO_HISTORY: usize = 100;

/// 一次可撤销操作的类型（「操作记录」窗口的条目描述）。
///
/// 历史里只存语言无关的 key，由前端按 `history_op_<key>` 本地化 ——
/// 后端不持有 UI 文案，与工程文件、设备信息同一原则。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryOp {
    // ── 音频块 ──
    ImportMedia,
    AddClip,
    RemoveClip,
    MoveClip,
    EditClip,
    ReplaceClipSource,
    SplitClip,
    GlueClip,
    CloseGaps,
    PitchReference,
    DuplicateClips,
    ApplyLinkedParams,
    GroupClips,
    UngroupClips,
    ToggleGroupDisabled,
    PasteObjects,
    DeleteSilence,
    // ── Take ──
    TakeSwitch,
    TakePack,
    TakeExplode,
    TakeDuplicate,
    TakeRemove,
    TakeRename,
    TakeReverse,
    TakeChannelMode,
    TakeAddMedia,
    // ── 轨道 ──
    AddTrack,
    RemoveTrack,
    DuplicateTrack,
    MoveTrack,
    EditTrack,
    // ── 工程 ──
    EditProjectLength,
    EditTempo,
    EditProjectSettings,
    ImportProject,
    /// 编辑记事本（工程备注）。
    EditNotes,
    // ── 参数 / MIDI ──
    ParamCurve,
    ParamRestore,
    ParamStatic,
    ParamStretch,
    ParamPaste,
    /// 参数块的合并 / 解合并。
    ParamBlockEdit,
    ImportMidi,
    /// 早期的"编辑 MIDI 数据"。
    ///
    /// 【为什么保留】历史记录里**已经存在**这类步骤（老工程文件里就写着
    /// `edit_midi`）。删掉变体等于让老工程读不出来 —— 撤销列表是持久化的，
    /// 不是内存状态。新代码不再产生它。
    EditMidi,
    /// 画 / 删 / 拖音符。
    EditMidiNotes,
    /// 改力度。
    EditMidiVelocity,
    /// 改表情（CC）曲线。
    EditMidiExpression,
    /// 变换：移调 / 连奏 / 人性化 / 时值伸缩 / 和弦印章。
    EditMidiTransform,
    /// 量化。
    EditMidiQuantize,
    /// 人声音高线来源的开关。
    EditMidiPitchSource,
    /// REAPER take 音高包络 → HiFiShifter 参数线（一次性迁移）。
    HostPitchImport,
    /// HiFiShifter 参数线 → REAPER take 音高包络（一次性迁移）。
    HostPitchExport,
    ImportVocalShifter,
    // ── 其它 ──
    Recording,
    /// 重置 Capture 的本地编排（回到捕获存储的默认投影）。
    ResetCapture,
    /// 批量操作（`begin_undo_group` 包裹的一组命令）。
    Batch,
}

impl HistoryOp {
    /// 语言无关的操作 key（前端按 `history_op_<key>` 本地化）。
    ///
    /// **新增变体时必须同步在全部五个语系补 `history_op_<key>`**
    /// （`frontend/src/i18n/{en-US,zh-CN,zh-TW,ja-JP,ko-KR}.ts`）。
    /// 漏补不会报错：`UndoHistoryPanel.labelOf` 查不到键时会静默回落到这个裸
    /// key，用户在撤销列表里看到的是 `take_channel_mode` 这样的标识符。
    /// 该缺陷已实际发生过一次（`TakeChannelMode` 上线时）。
    /// 前端 `src/i18n/historyOpLabels.test.ts` 会扫描本函数并对缺失键报红。
    pub fn key(self) -> &'static str {
        match self {
            HistoryOp::ImportMedia => "import_media",
            HistoryOp::AddClip => "add_clip",
            HistoryOp::RemoveClip => "remove_clip",
            HistoryOp::MoveClip => "move_clip",
            HistoryOp::EditClip => "edit_clip",
            HistoryOp::ReplaceClipSource => "replace_clip_source",
            HistoryOp::SplitClip => "split_clip",
            HistoryOp::GlueClip => "glue_clip",
            HistoryOp::CloseGaps => "close_gaps",
            HistoryOp::PitchReference => "pitch_reference",
            HistoryOp::DuplicateClips => "duplicate_clips",
            HistoryOp::ApplyLinkedParams => "apply_linked_params",
            HistoryOp::GroupClips => "group_clips",
            HistoryOp::UngroupClips => "ungroup_clips",
            HistoryOp::ToggleGroupDisabled => "toggle_group_disabled",
            HistoryOp::PasteObjects => "paste_objects",
            HistoryOp::DeleteSilence => "delete_silence",
            HistoryOp::TakeSwitch => "take_switch",
            HistoryOp::TakePack => "take_pack",
            HistoryOp::TakeExplode => "take_explode",
            HistoryOp::TakeDuplicate => "take_duplicate",
            HistoryOp::TakeRemove => "take_remove",
            HistoryOp::TakeRename => "take_rename",
            HistoryOp::TakeReverse => "take_reverse",
            HistoryOp::TakeChannelMode => "take_channel_mode",
            HistoryOp::TakeAddMedia => "take_add_media",
            HistoryOp::AddTrack => "add_track",
            HistoryOp::RemoveTrack => "remove_track",
            HistoryOp::DuplicateTrack => "duplicate_track",
            HistoryOp::MoveTrack => "move_track",
            HistoryOp::EditTrack => "edit_track",
            HistoryOp::EditProjectLength => "edit_project_length",
            HistoryOp::EditTempo => "edit_tempo",
            HistoryOp::EditProjectSettings => "edit_project_settings",
            HistoryOp::ImportProject => "import_project",
            HistoryOp::EditNotes => "edit_notes",
            HistoryOp::ParamCurve => "param_curve",
            HistoryOp::ParamRestore => "param_restore",
            HistoryOp::ParamStatic => "param_static",
            HistoryOp::ParamStretch => "param_stretch",
            HistoryOp::ParamPaste => "param_paste",
            HistoryOp::ParamBlockEdit => "param_block_edit",
            HistoryOp::ImportMidi => "import_midi",
            HistoryOp::EditMidi => "edit_midi",
            HistoryOp::EditMidiNotes => "edit_midi_notes",
            HistoryOp::EditMidiVelocity => "edit_midi_velocity",
            HistoryOp::EditMidiExpression => "edit_midi_expression",
            HistoryOp::EditMidiTransform => "edit_midi_transform",
            HistoryOp::EditMidiQuantize => "edit_midi_quantize",
            HistoryOp::EditMidiPitchSource => "edit_midi_pitch_source",
            HistoryOp::HostPitchImport => "host_pitch_import",
            HistoryOp::HostPitchExport => "host_pitch_export",
            HistoryOp::ImportVocalShifter => "import_vocalshifter",
            HistoryOp::Recording => "recording",
            HistoryOp::ResetCapture => "reset_capture",
            HistoryOp::Batch => "batch",
        }
    }
}

/// 参数编辑器「边缘拉伸」手势带来的选区变化。
///
/// 拉伸既改曲线（产生一个 `ParamCurve` 步）又改选区范围，而选区是纯前端概念
/// （不在 `TimelineState` 里），因此选区快照必须**随产生它的那一步**记录 ——
/// 与 {@link HistoryRecord::notes_markdown} 同一套路（那里的注释已说明"前端拿
/// 后端当前值覆盖"为什么不行）。
///
/// 【为什么不放在前端按撤销深度索引】那种记账需要前端回答"我这一步是第几步"，
/// 而它只有一个由事件异步推进的深度镜像：镜像滞后、检查点被抑制、以及"新检查点
/// 丢弃重做分支"时的裁剪，都会让位置对不上 —— 表现是"撤销后曲线回来了、选区却
/// 没回到拉伸前"。记在记录上之后，撤销/重做只需无脑套用载荷带回的那一份，不再
/// 存在任何位置推断。
///
/// 【单位是参数帧】每一对是 `[startFrame, frameCount]`（半开区间，与前端
/// `ParamSelection` / `get_param_frames` 的契约同形）。帧栅格是工程级常量
/// （`frame_period_ms` 恒为 5.0），因此快照与 BPM / Tempo Map 无关：先拉伸、
/// 再改 BPM、然后撤销，恢复出来的仍是拉伸前的同一段帧。
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParamSelectionStep {
    /// 拉伸前的选区（撤销该步时恢复）。空向量 = 当时没有选区。
    pub before: Vec<[f32; 2]>,
    /// 拉伸后的选区（重做该步时恢复）。
    pub after: Vec<[f32; 2]>,
}

/// 历史跳转的**意图**：决定带回目标步骤的哪一侧选区快照。
///
/// 撤销与重做看着对称，但要恢复的是**被跨越的那一步**的两端：撤销一步是回到它
/// 之前的样子（`before`），重做是回到它之后的样子（`after`）。而任意跳转
/// （「操作记录」窗口双击）问的是"第 N 个状态长什么样"：该位置自己记录的
/// `after` 优先，否则看下一步的 `before`（那正是"还没做这一步"时的样子）。
///
/// 【为什么不能让后端自己猜】撤销/重做时"目标位置"两侧都可能带快照（连续两次
/// 拉伸即如此），语义完全由调用意图决定 —— 交给调用方显式声明最省事也最难写错。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryJumpIntent {
    /// 撤销：恢复被撤销那一步（`target + 1`）的 `before`。
    Undo,
    /// 重做：恢复被重做那一步（`target`）的 `after`。
    Redo,
    /// 任意跳转：优先目标位置自己的 `after`，否则下一步的 `before`。
    Jump,
}

/// 求出"跳到 `target` 之后应当恢复的参数编辑器选区"。
///
/// 返回 `None` = 该步骤与选区无关（调用方/前端不得改动选区）；`Some(vec![])`
/// = 当时确实没有选区（要清空）。这一区分是**语义必需**的：拉伸前可能本来
/// 就没有选区。
// `pub(crate)`：`app.rs` 的 `AppState` 在撤销/重做时要重建选区注记（拆分后共享）。
pub fn param_selection_restore_for(
    h: &TimelineHistory,
    target: usize,
    intent: HistoryJumpIntent,
) -> Option<Vec<[f32; 2]>> {
    let step_at = |position: usize| -> Option<&ParamSelectionStep> {
        h.records
            .get(position)
            .and_then(|r| r.param_selection.as_ref())
    };
    match intent {
        HistoryJumpIntent::Undo => step_at(target + 1).map(|s| s.before.clone()),
        HistoryJumpIntent::Redo => step_at(target).map(|s| s.after.clone()),
        HistoryJumpIntent::Jump => step_at(target)
            .map(|s| s.after.clone())
            .or_else(|| step_at(target + 1).map(|s| s.before.clone())),
    }
}

/// Who produced a history step. Agent-originated steps are the only ones MCP may
/// undo/redo by default; human and imported steps require explicit confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistorySource {
    #[default]
    Human,
    Agent,
    Import,
}

impl HistorySource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Agent => "agent",
            Self::Import => "import",
        }
    }
}

/// 「操作记录」中的一条状态。
#[derive(Debug, Clone)]
pub struct HistoryRecord {
    /// 产生该状态的操作 key；`None` = 初始状态（「初始化状态」行）。
    pub label: Option<String>,
    /// 该状态形成时刻（Unix 毫秒）。
    pub at_ms: u64,
    /// 该状态快照。
    ///
    /// `None` = 尚未补齐：只有**当前所处位置**的记录允许为空 —— 那一刻它
    /// 就是实时时间线本身，无需再克隆一份；离开该位置（打点 / 跳转）时用
    /// 实时时间线补齐。其余位置的记录必然持有快照。
    pub state: Option<TimelineState>,
    /// 该状态下的记事本内容。
    ///
    /// 记事本不在 `TimelineState` 里（它在 `ProjectState`），因此必须随快照
    /// 一起记录，否则撤销/重做无从恢复它 —— 早期实现正是没有这层记录，
    /// 前端只能拿"后端当前值"覆盖，于是"记事本有内容时，为任意操作执行
    /// 撤销都会清空它"。
    ///
    /// **打点时补齐**：新记录的该项为 `None`，在离开该位置（下一次打点 /
    /// 跳转）时用**当时的**记事本补齐 —— 那一刻它就是状态 N 的记事本。
    /// 于是每一条记录都携带自己那个状态的记事本，撤销/重做只需无脑套用。
    pub notes_markdown: Option<String>,
    /// 该步（若是「边缘拉伸」）带来的选区变化；其它步骤恒为 `None`。
    ///
    /// `None` = 这一步与选区无关 —— 撤销/重做它时**不得**动用户的选区
    /// （前端只看载荷里有没有带回选区，见 `TimelineStatePayload`）。
    ///
    /// 【与 `state` 同样的惰性补齐时机】由前端在曲线回写成功后显式登记
    /// （`record_param_selection_step`）：那一刻新步已经被追加、位置指向它，
    /// 因此不需要任何位置推断。位置被**复用**（新检查点丢弃重做分支）时该项
    /// 必须清空 —— 旧分支的选区快照不属于新步。
    pub param_selection: Option<ParamSelectionStep>,
    /// Who created this step. Legacy records deserialize as `Human`.
    pub source: HistorySource,
    /// Optional human-readable detail (for example an Agent's edit label).
    #[allow(dead_code)]
    pub detail_label: Option<String>,
}

/// 撤销历史：一条线性的「状态链」+ 当前位置。
///
/// 取代旧的双栈（undo / redo）模型：旧模型回答不了「第 k 步是什么状态」
/// （任意跳转）与「每一步叫什么、发生在何时」（操作记录窗口）这两个问题。
/// 单链 + 下标的模型让撤销、重做与任意跳转共用同一入口
/// （`set_history_position`），新操作只需在当前位置之后追加；
/// 当前位置之后的剩余记录天然就是「可重做」的部分。
#[derive(Debug, Clone, Default)]
pub struct TimelineHistory {
    /// `records[0]` = 初始状态；`records[i]` = 第 i 步操作之后的状态。
    pub records: Vec<HistoryRecord>,
    /// 当前所处下标（`records[position]` 即当前状态）。
    pub position: usize,
    /// 历史起点时刻（新建 / 打开工程清空历史时记录）：初始状态行的时间。
    pub started_at_ms: u64,
}

/// 由历史结构读出（可撤销步数, 可重做步数）。
// `pub(crate)`：`app.rs` 的 `AppState::history_depths` 也要用（拆分后两个模块共享）。
pub fn history_depths_of(h: &TimelineHistory) -> (usize, usize) {
    (
        h.position,
        h.records.len().saturating_sub(1).saturating_sub(h.position),
    )
}

/// 当前时刻（Unix 毫秒，UTC 基准），用于「操作记录」的时间列与 `-UNDO`
/// 伴生文件。展示端的时区转换只在前端做。
pub fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct ProjectState {
    pub name: String,
    pub path: Option<String>,
    pub dirty: bool,
    pub recent: Vec<String>,
    pub notes_markdown: String,
    /// 记事本附件登记表（图片 / 剪贴板载荷）。
    ///
    /// 字节以 base64 **内嵌在工程文件里**，不再有旁挂目录 —— 见
    /// `crate::notebook_assets` 的模块注释。
    pub notebook_assets: crate::notebook_assets::NotebookAssetMap,
    /// 记事本编辑的撤销分节闸门：置位后，下一次「编辑记事本」写入不再并入
    /// 前沿那一步，而是另起一步（由 `seal_project_notes_history` 触发）。
    pub notes_history_sealed: bool,
    pub base_scale: String,
    pub use_custom_scale: bool,
    pub custom_scale: Option<CustomScale>,
    pub beats_per_bar: u32,
    /// 工程基准拍号分母（1/2/4/8/16/32）。
    pub time_signature_denominator: u32,
    pub grid_size: String,
    pub stretch_algorithm_override: Option<UserStretchAlgorithm>,
    pub hifigan_mel_stretch_override: Option<bool>,
    /// 保存本工程时是否一并写出 UNDO 操作记录数据（工程级设置）。
    ///
    /// 新建工程时取全局默认（`UiSettings::save_undo_history_by_default`），
    /// 之后由工程文件持久化；打开工程时总是尝试读取 UNDO 数据，与本开关无关。
    pub save_undo_history: bool,
    pub allow_close: bool,
}

impl Default for ProjectState {
    fn default() -> Self {
        Self {
            name: "Untitled".to_string(),
            path: None,
            dirty: false,
            recent: Vec::new(),
            notes_markdown: String::new(),
            notebook_assets: crate::notebook_assets::NotebookAssetMap::new(),
            notes_history_sealed: false,
            base_scale: "C".to_string(),
            use_custom_scale: false,
            custom_scale: None,
            beats_per_bar: 4,
            time_signature_denominator: 4,
            grid_size: "1/4".to_string(),
            stretch_algorithm_override: None,
            hifigan_mel_stretch_override: None,
            save_undo_history: false,
            allow_close: false,
        }
    }
}

impl Default for TimelineState {
    fn default() -> Self {
        let track_id = "track_main".to_string();
        Self {
            tracks: vec![Track {
                id: track_id.clone(),
                name: "Main".to_string(),
                parent_id: None,
                order: 0,
                muted: false,
                solo: false,
                volume: 1.0,

                compose_enabled: false,
                pitch_analysis_algo: PitchAnalysisAlgo::default(),
                color: track_palette_color(0),
            }],
            clips: vec![],
            selected_track_id: Some(track_id),
            selected_clip_id: None,
            bpm: 120.0,
            bar_offset_sec: 0.0,
            pickup_beats: 0.0,
            playhead_sec: 0.0,
            project_sec: 32.0, // 64 beats @ 120 BPM = 32 sec

            params_by_root_track: BTreeMap::new(),
            project_scale_notes: default_project_scale_notes(),
            tempo_map: None,
            next_track_order: 1,
            disabled_group_ids: HashSet::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitTransitionMode {
    FadeOnly,
    ExtendOverlap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitTransitionDurationUnit {
    Seconds,
    Percent,
}

/// 分割过渡选项，由全局 UI 设置解析而来，并在 `split_clip_with_transition` 中使用。
#[derive(Debug, Clone)]
pub struct SplitTransitionOptions {
    pub enabled: bool,
    pub mode: SplitTransitionMode,
    pub duration_unit: SplitTransitionDurationUnit,
    pub duration_sec: f64,
    pub duration_percent: f64,
    pub curve: Option<String>,
    /// 延伸重叠模式下，是否同时为重叠区域设置淡入淡出。
    pub overlap_fades: bool,
}

/// 波纹编辑（自动跟进）模式，对应 REAPER 的 Ripple Editing。
///
/// - `Off`：关闭。编辑只影响被编辑对象本身，后续剪辑保持原位（默认，与 REAPER 默认一致）。
/// - `Track`：仅被编辑剪辑所在轨道上的后续剪辑一起平移（对应 REAPER“per selected track”）。
/// - `All`：所有轨道上位于编辑点之后的剪辑一起平移，保持多轨内容时间对齐（对应 REAPER“all tracks”）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RippleMode {
    Off,
    Track,
    All,
}

impl RippleMode {
    /// 从持久化字符串解析；未知值回退为 `Off`。
    ///
    /// 【为什么不叫 `from_str`】那会与 `std::str::FromStr::from_str` 同名
    /// （`clippy::should_implement_trait`）。本函数返回 `Self` 而不是 `Result`，
    /// 语义上就不是 `FromStr`（"解析失败"在这里被刻意定义为回退到 `Off`），
    /// 因此改名而不是实现 trait。
    pub fn from_persisted(value: &str) -> Self {
        match value {
            "track" => Self::Track,
            "all" => Self::All,
            _ => Self::Off,
        }
    }
}

pub fn new_id(prefix: &str) -> String {
    format!("{}_{}", prefix, Uuid::new_v4().simple())
}

const TRACK_COLOR_PALETTE: &[&str] = &[
    "#74787e", // 灰（初始 Main 轨道色；也是整条轮转的起点）
    "#4a8fd1", // 蓝
    "#7b6bc4", // 紫
    "#43a875", // 绿
    "#cf6f2e", // 橙
    "#f087b5", // 粉
    "#b845a5", // 洋红
    "#f0d25e", // 黄
    "#d94f4a", // 红
];

pub(super) fn track_palette_color(index: usize) -> String {
    TRACK_COLOR_PALETTE[index % TRACK_COLOR_PALETTE.len()].to_string()
}

pub(super) fn default_clip_color() -> String {
    "emerald".to_string()
}

/// Deserialization default for `fade_in_curve`/`fade_out_curve`.
///
/// Must be the empty string: `reconcile_legacy_fade_fields` treats an empty
/// curve string as "not set" (see [`Clip::reconcile_legacy_fade_fields`]).
/// If old projects lacking the field defaulted to a named curve such as
/// "sine", the legacy migration would wrongly overwrite the new shape/dir
/// model (e.g. 1.1 → 5.0 on load). Real legacy data carries non-empty curve
/// strings in the file, and engine/import construction sites
/// (audio_engine, pitch_editing, ...) write literal strings, never going
/// through this default.
fn default_fade_curve() -> String {
    String::new()
}

/// 静音切除的动作模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SilenceRemovalAction {
    /// 切除静音并闭合：删除静音段后同 Clip 内片段左移首尾相接。
    Close,
    /// 仅切除：删除静音段，保留间隙。
    Keep,
    /// 仅切分：只在静音边界切分，静音段保留为独立片段。
    Split,
}

/// [`TimelineState::apply_silence_removal`] 的结果。
#[derive(Debug, Default)]
pub struct SilenceRemovalOutcome {
    /// 处理后仍然存在的（发声）片段 id，供前端恢复选区。
    pub kept_clip_ids: Vec<String>,
    /// 被删除的片段 id（全静音 Clip 或被切除的静音段）。
    pub removed_clip_ids: Vec<String>,
    /// 发生几何变化的根轨道（用于调度音高重分析）。
    pub touched_root_track_ids: std::collections::HashSet<String>,
}

/// 检查所需的 take 元数据快照（锁内克隆，磁盘 IO 在锁外进行）。
///
/// 【为什么在 model 而不是 app】它的消费者是 `TimelineState::source_file_check_list`
/// 与 `TimelineState` 侧的比对逻辑 —— 是模型自己的能力，不是运行时容器的。
pub struct SourceFileCheckItem {
    pub clip_id: String,
    pub clip_name: String,
    pub source_path: String,
    pub source_file_mtime: Option<u64>,
    pub source_file_size: Option<u64>,
    pub source_file_fingerprint: Option<u64>,
}

pub(super) fn build_track_payload(tracks: &[Track]) -> Vec<TimelineTrack> {
    // Group by parent and keep stable ordering by `order`.
    let mut by_parent: HashMap<Option<String>, Vec<Track>> = HashMap::new();
    for t in tracks.iter().cloned() {
        by_parent.entry(t.parent_id.clone()).or_default().push(t);
    }
    for v in by_parent.values_mut() {
        v.sort_by_key(|t| t.order);
    }

    // Roots in order.
    let roots = by_parent.get(&None).cloned().unwrap_or_else(Vec::new);

    let mut out: Vec<TimelineTrack> = Vec::with_capacity(tracks.len());

    fn dfs(
        t: &Track,
        depth: u32,
        by_parent: &HashMap<Option<String>, Vec<Track>>,
        out: &mut Vec<TimelineTrack>,
    ) {
        let children = by_parent
            .get(&Some(t.id.clone()))
            .cloned()
            .unwrap_or_else(Vec::new);
        let child_ids = children.iter().map(|c| c.id.clone()).collect::<Vec<_>>();

        out.push(TimelineTrack {
            id: t.id.clone(),
            name: t.name.clone(),
            parent_id: t.parent_id.clone(),
            depth: Some(depth),
            child_track_ids: Some(child_ids),
            muted: t.muted,
            solo: t.solo,
            volume: t.volume,
            compose_enabled: t.compose_enabled,
            pitch_analysis_algo: t.pitch_analysis_algo.id().to_string(),
            color: t.color.clone(),
        });

        for c in children {
            dfs(&c, depth + 1, by_parent, out);
        }
    }

    for r in roots {
        dfs(&r, 0, &by_parent, &mut out);
    }

    // Any orphans (missing parent) appended.
    if out.len() != tracks.len() {
        let mut seen: BTreeMap<String, bool> = BTreeMap::new();
        for t in &out {
            seen.insert(t.id.clone(), true);
        }
        for t in tracks {
            if !seen.contains_key(&t.id) {
                out.push(TimelineTrack {
                    id: t.id.clone(),
                    name: t.name.clone(),
                    parent_id: t.parent_id.clone(),
                    depth: Some(0),
                    child_track_ids: Some(vec![]),
                    muted: t.muted,
                    solo: t.solo,
                    volume: t.volume,
                    compose_enabled: t.compose_enabled,
                    pitch_analysis_algo: t.pitch_analysis_algo.id().to_string(),
                    color: t.color.clone(),
                });
            }
        }
    }

    out
}

/// 关闭间隙的**纯**计算：只需要片段的 `(id, start, length)`。
///
/// 【为什么把算法抽出来】同一个决定有两个调用点：一是 actor（持着时间线），二是宿主
/// UI 线程（只能读一份**锁自由**的片段索引 —— 它绝不能去取 actor 的时间线锁，那正是
/// "宿主线程不取 GUI 锁"这条不变量的落点）。算法留一份，两条路才不可能分叉。
///
/// 语义与 [`TimelineState::close_track_gaps_moves`] 逐字相同（见那里的说明）。
pub fn close_track_gaps_moves_from(
    clips: &[(String, f64, f64)],
    from_sec: f64,
) -> Vec<MoveClipPayload> {
    let from_ok = from_sec.is_finite();
    // 稳定排序：按 start 升序，同起点保持现有顺序。
    let mut ordered = clips.to_vec();
    ordered.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut moves: Vec<MoveClipPayload> = Vec::new();
    // cursor：已就位内容（含未受影响部分）的最大尾端，即下一个带间隙 Clip 的对齐目标；
    // 初值 0 = 工程最开头。
    let mut cursor = 0.0f64;
    // 前一个 Clip 的原始尾端（判定原始间距）与其位移（重叠跟随者继承同一位移）。
    let mut prev_end = f64::NEG_INFINITY;
    let mut prev_delta = 0.0f64;
    for (id, start_sec, length_sec) in ordered {
        let end = start_sec + length_sec;
        if !from_ok || start_sec <= from_sec {
            // 点击位置之前（或恰好包含点击位置）的 Clip：不动，只推进游标。
            cursor = cursor.max(end);
            prev_end = end;
            prev_delta = 0.0;
            continue;
        }
        let orig_gap = start_sec - prev_end;
        let delta = if !prev_end.is_finite() || orig_gap > 1e-9 {
            cursor - start_sec
        } else {
            prev_delta
        };
        if delta.abs() > 1e-9 {
            let target = (start_sec + delta).max(0.0);
            moves.push(MoveClipPayload {
                clip_id: id,
                start_sec: target,
                track_id: None,
                ..Default::default()
            });
            prev_delta = target - start_sec;
        } else {
            prev_delta = 0.0;
        }
        cursor = cursor.max(start_sec + delta + length_sec);
        prev_end = end;
    }
    moves
}

#[cfg(test)]
mod midi_take_window_tests {
    use super::*;
    use crate::midi_import::MidiNoteEvent;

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

    fn take_with_window(start: f64, end: f64) -> ClipTake {
        let clip: Clip = serde_json::from_value(serde_json::json!({
            "id": "clip",
            "track_id": "track",
            "name": "clip",
            "start_sec": 0.0,
            "length_sec": 4.0,
            "source_start_sec": 0.0,
            "source_end_sec": 0.0,
        }))
        .expect("最小 clip fixture 必须能反序列化");
        let mut take = ClipTake::from_clip(&clip);
        // 窗口在反序列化之后直接写：JSON 表达不了 NaN，而「非有限窗口」正是
        // 本组用例要覆盖的一种输入。
        take.source_start_sec = start;
        take.source_end_sec = end;
        take.source_path = None;
        take.source_start_sec = start;
        take.source_end_sec = end;
        take
    }

    /// **`set_midi_take` 不得覆盖调用方显式设置的源窗口**（I-S6）。
    ///
    /// 【为什么这条测试值得存在】Slip 写进去的锚点（含倒放 / Loop 的相位）
    /// 只在「下一次改一个音符」时才暴露：`set_midi_take` 会把 `source_end_sec`
    /// 无条件改写成内容长度，于是整条片段的窗口跳回去，而用户以为自己只是改了个
    /// 音高。症状不崩、不报错，只是「窗口自己动了」。
    #[test]
    fn set_midi_take_does_not_overwrite_an_explicit_window() {
        let mut take = take_with_window(-2.0, 115.2);
        take.set_midi_take(MidiTakeData::new_midi_take(
            vec![note(0.0, 4.0)],
            4.0,
            "take".to_string(),
        ));
        assert!((take.source_start_sec + 2.0).abs() < 1e-9, "起点不得被改写");
        assert!((take.source_end_sec - 115.2).abs() < 1e-9, "终点不得被改写");
    }

    /// 内容长度变化时，**派生出来的**窗口跟着走（否则 Loop 还在旧周期里）。
    ///
    /// 【为什么这条与上一条不矛盾】上一条守的是「显式写过的窗口」；这一条守的是
    /// 「只是内容长度投影的窗口」。两者的判据是「旧 source_end 是否恰好等于旧内容长度」。
    #[test]
    fn set_midi_take_moves_a_derived_window_with_the_length() {
        let mut take = take_with_window(0.0, 0.0);
        take.set_midi_take(MidiTakeData::new_midi_take(
            vec![note(0.0, 4.0)],
            4.0,
            "take".to_string(),
        ));
        assert!((take.source_end_sec - 4.0).abs() < 1e-9);

        take.set_midi_take(MidiTakeData::new_midi_take(
            vec![note(0.0, 8.0)],
            8.0,
            "take".to_string(),
        ));
        assert!(
            (take.source_end_sec - 8.0).abs() < 1e-9,
            "派生的窗口必须跟着内容长度走，否则 Loop 周期还停在 4 秒"
        );
    }

    /// 窗口**为空**时仍然补默认值：旧工程 / 新建 take 的起点必须能自洽。
    #[test]
    fn set_midi_take_fills_an_empty_window() {
        let mut take = take_with_window(0.0, 0.0);
        take.set_midi_take(MidiTakeData::new_midi_take(
            vec![note(0.0, 4.0)],
            4.0,
            "take".to_string(),
        ));
        assert!(
            (take.source_end_sec - 4.0).abs() < 1e-9,
            "空窗口必须被补成内容长度"
        );
        assert!(take.duration_sec.is_some());
    }

    /// 非有限的窗口同样视为「没有窗口」，必须补默认值而不是把 NaN 留在状态里。
    #[test]
    fn set_midi_take_repairs_a_non_finite_window() {
        let mut take = take_with_window(0.0, f64::NAN);
        take.set_midi_take(MidiTakeData::new_midi_take(
            vec![note(0.0, 4.0)],
            4.0,
            "take".to_string(),
        ));
        assert!(take.source_end_sec.is_finite());
        assert!((take.source_end_sec - 4.0).abs() < 1e-9);
    }
}
