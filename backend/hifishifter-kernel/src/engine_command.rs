//! 内核与设备层之间的命令词汇表。
//!
//! 【为什么在内核里】内核 worker（音高分析、渲染调度）需要向设备层投递命令，
//! 而设备层（cpal 流、`audio_engine/engine.rs`）是宿主相关的、不进内核。
//! 命令本身是**纯数据**，所以它属于内核：这样内核既不需要认识 cpal，也不需要认识 Tauri。
//!
//! 【为什么没有 `SetAppHandle`】那个变体曾把 `tauri::AppHandle` 塞进命令通道，
//! 使整个枚举无法离开 app 层。现在 engine worker 需要的句柄改从
//! `app_events::app_handle()` 取（它已经是进程级出口），命令通道回到纯数据。

use crate::metronome::{MetronomeClick, MetronomeConfig};
use crate::state::TimelineState;
use crate::time_stretch::UserStretchAlgorithm;
use std::path::PathBuf;
use std::sync::Arc;

/// 解码缓存键：源路径 + 目标采样率。
pub type AudioKey = (PathBuf, u32);

/// 拉伸任务键。
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StretchKey {
    pub path: PathBuf,
    pub out_rate: u32,
    pub algorithm: UserStretchAlgorithm,
    /// 保留字段以兼容 `Hash`，固定为 0。
    pub bpm_q: u32,
    pub trim_start_q: i64,
    pub trim_end_q: i64,
    pub playback_rate_q: u32,
}

/// 一次增益试听要覆盖的目标层。
///
/// 【为什么不是 delta】试听帧最终按 clip 索引存**绝对可听增益**，0 / 负 take
/// 都能被直接表达；delta 在 0 与反相处没有定义。
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    // `rename_all` only renames the enum variants; struct-variant fields need
    // their own rename rule. The frontend payloads use camelCase (`clipId`,
    // `fadeInSec`, `trackId`, `paramId`, `volumeCurveWindow`, ...), so without
    // this every live audition request failed deserialization with
    // "missing field `clip_id`" while the frontend swallowed the error.
    rename_all_fields = "camelCase"
)]
pub enum GainPreviewTarget {
    Clip {
        clip_id: String,
        #[serde(default)]
        item_gain: Option<f32>,
        #[serde(default)]
        take_gain: Option<f32>,
        /// 淡化长度（秒）；None = 沿用快照。
        #[serde(default)]
        fade_in_sec: Option<f64>,
        #[serde(default)]
        fade_out_sec: Option<f64>,
        #[serde(default)]
        fade_in_shape: Option<f64>,
        #[serde(default)]
        fade_in_dir: Option<f64>,
        #[serde(default)]
        fade_out_shape: Option<f64>,
        #[serde(default)]
        fade_out_dir: Option<f64>,
        /// 音量自动化窗口（clip 级覆盖）。
        #[serde(default)]
        volume_curve_window: Option<VolumeCurveWindow>,
    },
    Track {
        track_id: String,
        volume: f32,
    },
    /// 根轨道的参数曲线窗口（音量自动化是轨道级参数，不是逐 clip 的）。
    TrackCurve {
        track_id: String,
        param_id: String,
        window: VolumeCurveWindow,
    },
}

/// 参数曲线的一段窗口覆盖（绝对工程帧）。
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VolumeCurveWindow {
    pub start_frame: usize,
    #[serde(default = "default_curve_stride")]
    pub stride: usize,
    pub values: Vec<f32>,
}

fn default_curve_stride() -> usize {
    1
}

/// 内核与设备层之间的命令。**纯数据**，不含任何宿主句柄。
pub enum EngineCommand {
    UpdateTimeline(TimelineState),
    SeekSec {
        sec: f64,
    },
    /// 从绝对秒开始播放时间线（seek + set_playing 原子化）。
    ///
    /// `sec = None` 表示"从引擎**在命令序里的真实位置**起播"：位置在 worker
    /// 应用完此前所有命令（SeekSec / UpdateTimeline…）之后才解析。IPC 线程
    /// 直接读原子拿到的是未应用命令之前的旧值 —— 队列里还有 SeekSec 时，
    /// 按旧值起播既覆盖掉那次 seek，又把光标拖回去。调用方负责确认当前
    /// 会话目标是时间线（文件预览的 base 是文件域偏移，不含这个语义）。
    PlayFrom {
        sec: Option<f64>,
    },
    SetPlaying {
        playing: bool,
        target: Option<String>,
    },
    PlayFile {
        path: PathBuf,
        offset_sec: f64,
        target: String,
    },
    /// 系统默认输出设备（或它的默认格式）发生变化；worker 自己重新查询 cpal。
    ///
    /// `force` = 跳过"身份没变就不重建"的判等，强制重建一次流。
    /// RT 侧 `err_fn`（`RtFault::StreamError`）与切换失败后的重试都用它 ——
    /// 设备被拔出后的回退设备可能与旧身份完全相同，按身份判等会永远不重建，
    /// 表现为"界面在播、实际永久静音"。
    DefaultOutputDeviceChanged {
        force: bool,
    },
    StretchReady {
        key: StretchKey,
    },
    AudioReady {
        key: AudioKey,
    },
    /// clip pitch MIDI 异步预计算完成，触发 snapshot rebuild。
    ClipPitchReady {
        clip_id: String,
    },
    /// 请求 worker 侧为「动态（DYN）」提交后台分析任务。
    ///
    /// 为什么需要它：`schedule_clip_pitch_jobs` 需要 worker 持有的 sender，
    /// 命令层拿不到；而动态是**混音级**参数，未开启合成的轨道同样需要它，
    /// 因此不能挂在 pitch（受 compose_enabled 门控）的调度上。
    ScheduleDynLevelAnalysis,
    /// 请求 worker 按当前时间线提交缺失的逐 clip 音高分析任务。
    ///
    /// MCP 的 `hfs_wait_ready(trigger_analysis=true)` 需要启动真实的分析任务，
    /// 而不只是同步组装已有缓存（逐 clip 分析需要 worker 持有的命令 sender）。
    SchedulePitchAnalysis,
    /// 拖动增益时的瞬时试听帧：不取时间线锁、不写 undo、不重建大快照。
    SetGainPreview {
        gesture_id: String,
        seq: u64,
        targets: Vec<GainPreviewTarget>,
    },
    /// 手势结束/取消：只清同名试听，迟到 clear 不会误伤新手势。
    ClearGainPreview {
        gesture_id: String,
    },
    /// 使指定源路径的解码缓存和拉伸缓存失效（源文件被替换时调用）。
    EvictSourcePath {
        path: String,
    },
    /// 更新节拍器配置（开关 / 音量 / 细分模式 / 重音 / 音色）。
    SetMetronome {
        config: MetronomeConfig,
    },
    /// 换入节拍器响点表（命令层按工程 Tempo Map + 网格预展开）。
    SetMetronomeSchedule {
        clicks: Arc<Vec<MetronomeClick>>,
    },
    /// 渲染结果已变更（**发送方是渲染线程**）：每处理完一个 Clip（写入缓存
    /// 或命中缓存并注册 key）后立即发送，worker 据此按当前 last_timeline
    /// 重建快照。
    ///
    /// 这是"原地等待渲染"解除的**唯一**机制，取代了此前依赖
    /// RT 上报 → 观察线程轮询比对 → 触发重建的被动链（任一环节漏掉都会让
    /// 等待永久悬空）。推送模型下：产出者发布 → worker 换入新快照 → RT
    /// 回调下一块自动重新判定（就绪即前进），不存在观测窗口与时序竞态。
    RenderedClipsChanged,
    Stop,
    Shutdown,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 命令必须能跨线程投递给 device worker。
    ///
    /// 【为什么钉住】`EngineCommand` 是内核 → 设备层的唯一通道，而设备层在另一条线程上。
    /// 一旦某个变体塞进 `Rc` / 裸指针这类非 `Send` 的东西，整个通道就断了。
    #[test]
    fn commands_are_send() {
        fn assert_send<T: Send>() {}
        assert_send::<EngineCommand>();
    }

    /// Frontend `GainAudition` payloads use camelCase field names. The serde
    /// contract must accept them; `rename_all` on the enum alone only covers
    /// variant names, not struct-variant fields.
    #[test]
    fn gain_preview_targets_accept_frontend_camel_case_payloads() {
        let clip: GainPreviewTarget = serde_json::from_value(serde_json::json!({
            "kind": "clip",
            "clipId": "clip-1",
            "itemGain": 0.5,
            "fadeInSec": 0.1,
            "fadeOutSec": 0.2,
            "fadeInShape": 1.0,
            "fadeInDir": 0.25,
            "volumeCurveWindow": {
                "startFrame": 10,
                "stride": 2,
                "values": [0.5, 0.75]
            }
        }))
        .expect("clip target must deserialize");
        match clip {
            GainPreviewTarget::Clip {
                clip_id,
                item_gain,
                fade_in_sec,
                fade_out_sec,
                volume_curve_window,
                ..
            } => {
                assert_eq!(clip_id, "clip-1");
                assert_eq!(item_gain, Some(0.5));
                assert_eq!(fade_in_sec, Some(0.1));
                assert_eq!(fade_out_sec, Some(0.2));
                let window = volume_curve_window.expect("curve window");
                assert_eq!(window.start_frame, 10);
                assert_eq!(window.stride, 2);
                assert_eq!(window.values, vec![0.5, 0.75]);
            }
            other => panic!("unexpected target: {other:?}"),
        }

        let track: GainPreviewTarget = serde_json::from_value(serde_json::json!({
            "kind": "track",
            "trackId": "track-1",
            "volume": 0.25
        }))
        .expect("track target must deserialize");
        match track {
            GainPreviewTarget::Track { track_id, volume } => {
                assert_eq!(track_id, "track-1");
                assert_eq!(volume, 0.25);
            }
            other => panic!("unexpected target: {other:?}"),
        }

        let curve: GainPreviewTarget = serde_json::from_value(serde_json::json!({
            "kind": "trackCurve",
            "trackId": "track-1",
            "paramId": "volume",
            "window": { "startFrame": 0, "values": [1.0] }
        }))
        .expect("track curve target must deserialize");
        match curve {
            GainPreviewTarget::TrackCurve {
                track_id,
                param_id,
                window,
            } => {
                assert_eq!(track_id, "track-1");
                assert_eq!(param_id, "volume");
                assert_eq!(window.values, vec![1.0]);
                assert_eq!(window.stride, 1);
            }
            other => panic!("unexpected target: {other:?}"),
        }
    }
}
