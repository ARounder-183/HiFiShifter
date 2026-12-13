//! 独立app与插件共享的原编辑命令；平台只适配undo、dirty与音频发布副作用。
pub mod assembly;
pub mod capabilities;
pub mod clipboard_paste;
pub mod history;
pub mod host;
pub mod host_pcm;
pub mod host_timeline;
pub mod midi_import;
pub mod param_authority;
pub mod param_edit;
pub mod param_geometry;
pub mod params;
pub mod pitch_ledger;
pub mod selection;
pub mod settings;
pub mod waveform;
use crate::state::{HistoryOp, TimelineState};
pub use selection::{ParamSelectionWindow, SelectionFrameRange};
use std::sync::Mutex;

/// 互转选区段，保持原Tauri命令JSON形状和帧语义。
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConvertRange {
    pub start_frame: u32,
    pub frame_count: u32,
}

/// 一次参数写入的**显式意图**：范围来自命令本身，不依赖旧几何的整份数组差分。
///
/// ARA 插件用它把"用户确实写了哪几帧"记进会话；独立 App 可以忽略（默认 no-op）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamEditIntent {
    SetFrames {
        track_id: String,
        param: String,
        start_frame: usize,
        frame_count: usize,
    },
    RestoreFrames {
        track_id: String,
        param: String,
        start_frame: usize,
        frame_count: usize,
    },
}

/// 原参数命令所需的最小运行时边界；不包含Tauri、窗口或设备句柄。
pub trait ParamHost {
    fn timeline(&self) -> &Mutex<TimelineState>;
    fn checkpoint_timeline(&self, timeline: &TimelineState, operation: HistoryOp);
    /// 即使checkpoint=false的成功尾块也必须标记编辑代次与dirty。
    fn mark_dirty(&self);
    /// 独立app更新设备快照；插件只排后台自动渲染，不能在这里跑设备/推理。
    fn publish_timeline(&self, timeline: TimelineState);
    /// 记录一笔显式参数写入意图；默认实现供独立 App 忽略。
    fn note_param_edit(&self, _intent: ParamEditIntent) {}

    /// 参数权威是否在时间线**之外**（ARA 插件），而不是时间线本身（独立 App / Capture）。
    ///
    /// 【为什么需要一条显式能力位】导入类命令要在"写权威"与"写时间线数组"之间二选一，
    /// 而两条路的**撤销点**压在不同地方（权威的撤销点要再取一次时间线锁，因此不能在
    /// 持锁时压）。没有这条判据就只能先试写一次 —— 那会在失败时留下一个不该有的撤销步。
    fn uses_param_authority(&self) -> bool {
        false
    }

    /// 插件权威读入口。返回 Some 时内核不再读/写整条显示数组。
    ///
    /// 独立 App 保持 None，走原有 project-frame 数组语义；ARA 插件实现这一组方法。
    fn read_authority_frames(
        &self,
        _track_id: &str,
        _param: &str,
        _start_frame: u32,
        _frame_count: u32,
        _stride: Option<u32>,
        _with_sentinel: Option<bool>,
        _binary: Option<bool>,
    ) -> Option<Result<crate::models::ParamFramesPayload, String>> {
        None
    }

    fn write_authority_frames(
        &self,
        _track_id: &str,
        _param: &str,
        _start_frame: u32,
        _values: &[f32],
        _present: Option<&[bool]>,
        _checkpoint: bool,
    ) -> Option<Result<serde_json::Value, String>> {
        None
    }

    fn restore_authority_frames(
        &self,
        _track_id: &str,
        _param: &str,
        _start_frame: u32,
        _frame_count: u32,
        _checkpoint: bool,
    ) -> Option<Result<serde_json::Value, String>> {
        None
    }

    /// 当前权威 revision（插件用于在 UI 载荷里给前端水位）。
    fn authority_revision(&self) -> u64 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Host {
        timeline: Mutex<TimelineState>,
        history: Mutex<Vec<TimelineState>>,
        published: Mutex<Option<TimelineState>>,
        dirty: AtomicBool,
    }
    impl ParamHost for Host {
        fn timeline(&self) -> &Mutex<TimelineState> {
            &self.timeline
        }
        fn checkpoint_timeline(&self, timeline: &TimelineState, _operation: HistoryOp) {
            self.history.lock().unwrap().push(timeline.clone());
        }
        fn mark_dirty(&self) {
            self.dirty.store(true, Ordering::Release);
        }
        fn publish_timeline(&self, timeline: TimelineState) {
            *self.published.lock().unwrap() = Some(timeline);
        }
    }
    fn host() -> Host {
        let timeline = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"track","name":"shared editor","order":0,"pitch_analysis_algo":"none"}],
            "clips":[],"bpm":120,"project_sec":1
        }))
        .unwrap();
        Host {
            timeline: Mutex::new(timeline),
            history: Mutex::new(vec![]),
            published: Mutex::new(None),
            dirty: AtomicBool::new(false),
        }
    }
    #[test]
    fn present_false_never_materializes_a_pitch_target() {
        let host = host();
        assert_eq!(
            params::set_param_frames_with_present(
                &host,
                "track".into(),
                "pitch".into(),
                0,
                vec![60.0, 61.0, 62.0],
                Some(vec![true, false, true]),
                Some(false),
            )["ok"],
            true
        );
        {
            let timeline = host.timeline.lock().unwrap();
            let pitch = &timeline.params_by_root_track["track"].pitch_edit;
            assert_eq!(&pitch[..3], &[60.0, 0.0, 62.0]);
            assert!(timeline.params_by_root_track["track"].pitch_edit_user_modified);
        }
        assert_eq!(
            params::set_param_frames_with_present(
                &host,
                "track".into(),
                "pitch".into(),
                0,
                vec![0.0, 0.0, 0.0],
                Some(vec![false, false, false]),
                Some(false),
            )["ok"],
            true
        );
        let timeline = host.timeline.lock().unwrap();
        let entry = &timeline.params_by_root_track["track"];
        assert_eq!(&entry.pitch_edit[..3], &[0.0, 0.0, 0.0]);
        assert!(!entry.pitch_edit_user_modified);
    }

    /// 缺少非checkpoint副作用会使最后一笔无法自动应用；既有undo步数不能被增加。
    #[test]
    fn noncheckpoint_tail_updates_curve_and_publication_without_extra_undo() {
        let host = host();
        assert_eq!(
            params::set_param_frames(
                &host,
                "track".into(),
                "pitch".into(),
                0,
                vec![60.],
                Some(true)
            )["ok"],
            true
        );
        host.dirty.store(false, Ordering::Release);
        assert_eq!(
            params::set_param_frames(
                &host,
                "track".into(),
                "pitch".into(),
                1,
                vec![64.],
                Some(false)
            )["ok"],
            true
        );
        assert!(host.dirty.load(Ordering::Acquire));
        assert_eq!(host.history.lock().unwrap().len(), 1);
        assert_eq!(
            &host.timeline.lock().unwrap().params_by_root_track["track"].pitch_edit[..2],
            &[60., 64.]
        );
        assert_eq!(
            &host
                .published
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .params_by_root_track["track"]
                .pitch_edit[..2],
            &[60., 64.]
        );
    }
    /// ★ 没有 clip 覆盖的范围，动态参数线（orig/edit）都落在 0。
    ///
    /// 0 = 静音 = 这段范围的实际电平。旧实现回落到描述符默认值 1.0（0 dBFS），
    /// 于是空白区在动态面板上是一条凭空的满电平曲线。
    #[test]
    fn dyn_parameter_line_is_silent_where_no_clip_covers() {
        let host = host();
        let payload =
            params::get_param_frames(&host, "track".into(), "dyn".into(), 0, 8, None, None, None);
        assert!(payload.ok);
        assert_eq!(payload.orig, vec![0.0; 8], "无 clip 覆盖时原始值必须是 0");
        assert_eq!(
            payload.edit,
            vec![0.0; 8],
            "未画帧解析出的目标电平也必须是 0"
        );
        assert!(payload.edited.iter().all(|flag| !flag));
    }

    /// 平滑/恢复/静态写入必须经过同一共享命令，不因平台hook换掉原参数结果。
    #[test]
    fn static_parameters_and_restore_share_original_command_semantics() {
        let host = host();
        assert_eq!(
            params::set_static_param(
                &host,
                "track".into(),
                "test_parameter".into(),
                0.75,
                Some(false)
            )["ok"],
            true
        );
        let value = params::get_static_param(&host, "track".into(), "test_parameter".into());
        assert!(value.ok);
        assert_eq!(value.value, 0.75);
        assert!(host.history.lock().unwrap().is_empty());
        params::set_param_frames(
            &host,
            "track".into(),
            "pitch".into(),
            0,
            vec![60.],
            Some(false),
        );
        let result =
            params::restore_param_frames(&host, "track".into(), "pitch".into(), 0, 1, Some(false));
        assert_eq!(result["ok"], true);
        let timeline = host.timeline.lock().unwrap();
        let curve = &timeline.params_by_root_track["track"];
        assert_eq!(curve.pitch_edit[0], curve.pitch_orig[0]);
    }
}
