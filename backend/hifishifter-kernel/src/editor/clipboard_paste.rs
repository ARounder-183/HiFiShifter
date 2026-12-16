//! 外部剪贴板锚点 → 一次区间写入的规划。
//!
//! 【为什么需要一个规划层】VocalShifter 剪贴板是**离散锚点**（每个采样点一行），
//! 而参数权威的唯一写入口是**连续区间 + present 位图**（见 ParamAuthority::write_range）。
//! 把"锚点 + 选区 + 补帧"翻译成"哪一帧写什么"的规则如果由每个调用方各写一遍，
//! 就会出现"App 粘出来是连续的、插件粘出来是锯齿的"这种只在用户那里才看得见的差异。
//!
//! 本模块只做纯计算，不碰时间线、不碰宿主，因此两端可以共用同一份语义，
//! 也可以用最直接的方式把每一条契约钉成测试。

use super::ParamSelectionWindow;
use std::collections::BTreeMap;

/// 一个锚点：时间（源域秒）+ 目标值 + 是否被用户禁用（禁用 = 恢复原值）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastePoint {
    pub time_sec: f64,
    pub value: f32,
    pub disabled: bool,
}

/// 一次粘贴要写入的帧窗口。
///
/// values/present 等长，且从 start_frame 开始连续；present=false 的帧表示
/// "回到基线（原始值）"，不是"写 0"。
#[derive(Debug, Clone, PartialEq)]
pub struct PastePlan {
    pub start_frame: usize,
    pub values: Vec<f32>,
    pub present: Vec<bool>,
    /// 落在锚点上的帧数（含被禁用的锚点：它们同样是一次有意的写入）。
    pub updated: usize,
    /// 由相邻启用锚点线性补出来的帧数。
    pub filled: usize,
}

impl PastePlan {
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// 把锚点映射成计划。
///
/// 语义（与 App 的 VocalShifter 粘贴逐条对齐）：
/// 1. 选区存在时，剪贴板最小时间对齐到**首段起点**；
/// 2. 多选区时只写落在任一段内的帧，**断层保持原值**；
/// 3. disabled 点恢复原值（present=false）；
/// 4. 相邻 enabled 锚点之间线性补帧，且不跨断层补帧；
/// 5. 同一帧有多个锚点时，后一个点胜（文件顺序即时间顺序）。
pub fn plan_paste(
    points: &[PastePoint],
    frame_period_ms: f64,
    window: &ParamSelectionWindow,
    max_frames: usize,
) -> PastePlan {
    let empty = PastePlan {
        start_frame: 0,
        values: Vec::new(),
        present: Vec::new(),
        updated: 0,
        filled: 0,
    };
    if !frame_period_ms.is_finite() || frame_period_ms <= 0.0 || max_frames == 0 {
        return empty;
    }

    // 偏移基准：剪贴板里最早的可读时间 → 选区首段起点。
    let min_time = points
        .iter()
        .filter(|point| point.time_sec.is_finite() && point.time_sec >= 0.0)
        .map(|point| point.time_sec)
        .fold(f64::MAX, f64::min);
    let origin = window.origin().unwrap_or(0) as isize;
    let offset_frames = if min_time < f64::MAX {
        let raw = (min_time * 1000.0) / frame_period_ms;
        if raw.is_finite() && raw >= 0.0 && raw <= isize::MAX as f64 {
            origin.saturating_sub(raw.round() as isize)
        } else {
            origin
        }
    } else {
        origin
    };

    // 同一帧保留最后一个锚点；BTreeMap 同时给出有序遍历。
    let mut anchors: BTreeMap<usize, (bool, f32)> = BTreeMap::new();
    for point in points {
        if !point.time_sec.is_finite() || point.time_sec < 0.0 {
            continue;
        }
        let idx_f = (point.time_sec * 1000.0) / frame_period_ms;
        if !idx_f.is_finite() || idx_f < 0.0 {
            continue;
        }
        let Some(idx) = (idx_f.round() as isize)
            .checked_add(offset_frames)
            .and_then(|index| usize::try_from(index).ok())
        else {
            continue;
        };
        if idx >= max_frames || !window.allows(idx) {
            continue;
        }
        anchors.insert(idx, (point.disabled, point.value));
    }
    if anchors.is_empty() {
        return empty;
    }

    let start = *anchors.keys().next().unwrap();
    let end = *anchors.keys().next_back().unwrap();
    let mut values = vec![0.0f32; end - start + 1];
    let mut present = vec![false; end - start + 1];
    let mut updated = 0usize;
    for (index, (disabled, value)) in &anchors {
        let slot = index - start;
        values[slot] = *value;
        present[slot] = !*disabled;
        updated += 1;
    }

    let mut filled = 0usize;
    let ordered: Vec<(usize, bool, f32)> = anchors
        .iter()
        .map(|(index, (disabled, value))| (*index, *disabled, *value))
        .collect();
    for pair in ordered.windows(2) {
        let (left_index, left_disabled, left_value) = pair[0];
        let (right_index, right_disabled, right_value) = pair[1];
        if left_disabled || right_disabled || right_index <= left_index + 1 {
            continue;
        }
        if !(left_value.is_finite()
            && right_value.is_finite()
            && left_value > 0.0
            && right_value > 0.0)
        {
            continue;
        }
        let span = (right_index - left_index) as f32;
        for index in (left_index + 1)..right_index {
            if !window.allows(index) {
                continue;
            }
            let t = (index - left_index) as f32 / span;
            values[index - start] = left_value + (right_value - left_value) * t;
            present[index - start] = true;
            filled += 1;
        }
    }

    PastePlan {
        start_frame: start,
        values,
        present,
        updated,
        filled,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::SelectionFrameRange;

    fn window(ranges: &[(usize, usize)]) -> ParamSelectionWindow {
        ParamSelectionWindow::new(
            Some(
                ranges
                    .iter()
                    .map(|(start_frame, frame_count)| SelectionFrameRange {
                        start_frame: *start_frame,
                        frame_count: *frame_count,
                    })
                    .collect(),
            ),
            None,
            None,
        )
    }

    fn point(time_sec: f64, value: f32) -> PastePoint {
        PastePoint {
            time_sec,
            value,
            disabled: false,
        }
    }

    #[test]
    fn adjacent_enabled_anchors_are_linearly_filled() {
        // 10 ms 一帧：0 s / 50 ms 两个锚点 → 6 帧，中间 4 帧线性补。
        let plan = plan_paste(
            &[point(0.0, 60.0), point(0.05, 70.0)],
            10.0,
            &ParamSelectionWindow::default(),
            100,
        );
        assert_eq!(plan.start_frame, 0);
        assert_eq!(plan.values.len(), 6);
        assert!(plan.present.iter().all(|present| *present));
        assert_eq!(plan.updated, 2);
        assert_eq!(plan.filled, 4);
        assert!((plan.values[2] - 64.0).abs() < 1e-3);
    }

    #[test]
    fn a_disabled_point_keeps_the_original_value() {
        let plan = plan_paste(
            &[
                point(0.0, 60.0),
                PastePoint {
                    time_sec: 0.02,
                    value: 0.0,
                    disabled: true,
                },
                point(0.04, 64.0),
            ],
            10.0,
            &ParamSelectionWindow::default(),
            100,
        );
        assert_eq!(plan.updated, 3);
        assert!(!plan.present[2], "disabled 帧必须回到基线，而不是写 0");
        assert_eq!(plan.filled, 0, "禁用点两侧不得补帧");
    }

    #[test]
    fn a_paste_respects_multi_range_gaps() {
        // 选区 [0,3) ∪ [10,13)：4 ms 一帧，锚点 0/12 ms。
        let plan = plan_paste(
            &[point(0.0, 60.0), point(0.048, 72.0)],
            4.0,
            &window(&[(0, 3), (10, 3)]),
            100,
        );
        assert_eq!(plan.start_frame, 0);
        assert_eq!(plan.values.len(), 13);
        assert!(plan.present[..3].iter().all(|present| *present));
        assert!(
            plan.present[3..10].iter().all(|present| !*present),
            "断层必须保持原值"
        );
        assert!(plan.present[10..13].iter().all(|present| *present));
        // 两段内各补两帧；断层 3..10 内的插值帧一个都不许写。
        assert_eq!(plan.filled, 4, "只在两段内补帧，断层内不补");
    }

    #[test]
    fn the_first_point_aligns_to_the_selection_start() {
        // 锚点从 1.0 s 开始；选区首段从第 500 帧开始 → 第一个点落在 500。
        let plan = plan_paste(
            &[point(1.0, 60.0), point(1.05, 70.0)],
            10.0,
            &window(&[(500, 100)]),
            10_000,
        );
        assert_eq!(plan.start_frame, 500);
        assert_eq!(plan.values.len(), 6);
    }

    #[test]
    fn points_outside_every_range_are_dropped() {
        let plan = plan_paste(
            &[point(0.0, 60.0), point(0.5, 70.0)],
            10.0,
            &window(&[(0, 5)]),
            100,
        );
        assert_eq!(plan.start_frame, 0);
        assert_eq!(plan.values.len(), 1);
        assert_eq!(plan.updated, 1);
    }

    #[test]
    fn an_empty_input_produces_no_write() {
        assert!(plan_paste(&[], 10.0, &ParamSelectionWindow::default(), 100).is_empty());
        assert!(plan_paste(
            &[point(0.0, 60.0)],
            0.0,
            &ParamSelectionWindow::default(),
            100
        )
        .is_empty());
    }
}
