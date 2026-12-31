//! `TimelineState` 的 **Tempo/工程时轴层**：Tempo Map 归一化、拍号解析、音阶
//! 分段、工程时长与参数帧数推算。
//!
//! 【为什么单独一个文件】Tempo Map 与音阶的读写是自洽的小域。方法从 `model.rs`
//! 的巨型 `impl` 块机械搬家而来 —— 零行为变化；类型真值仍在 [`super::model`]。

use super::model::*;

impl TimelineState {
    pub fn frame_period_ms(&self) -> f64 {
        default_frame_period_ms()
    }

    pub fn project_duration_sec(&self) -> f64 {
        self.project_sec.max(0.0)
    }

    pub fn ensure_project_end_sec(&mut self, end_sec: f64) {
        if !(end_sec.is_finite()) {
            return;
        }
        // Only extend; never shrink automatically.
        // Use ceil so the ruler/grid has room for the full clip.
        let target = end_sec.max(4.0).ceil();
        if target > self.project_sec {
            self.project_sec = target;
        }
    }

    // ─── Tempo Map ────────────────────────────────────────────────

    /// 序列化 Tempo Map 供前端载荷使用（None = 无 Tempo Map）。
    pub(super) fn tempo_map_payload(&self) -> Option<Vec<crate::models::TempoPointPayload>> {
        self.tempo_map.as_ref().map(|points| {
            points
                .iter()
                .map(|p| crate::models::TempoPointPayload {
                    id: p.id.clone(),
                    position_sec: p.position_sec,
                    bpm: p.bpm,
                    numerator: p.numerator,
                    denominator: p.denominator,
                    scale: p.scale.as_ref().map(|s| crate::models::TempoScalePayload {
                        key: s.key.clone(),
                        name: s.name.clone(),
                        notes: s.notes.clone(),
                    }),
                })
                .collect()
        })
    }

    /// 规范化 Tempo Map：排序、钳制、确保首点位于 0；无有效点返回 None。
    /// 0 位置初始点即工程基准记录，必须显式携带拍号（缺失时按 4/4 物化）。
    pub fn normalize_tempo_map(&mut self) {
        let Some(points) = self.tempo_map.take() else {
            return;
        };
        let mut valid: Vec<TempoPointData> = Vec::new();
        for mut p in points {
            if p.id.trim().is_empty() {
                continue;
            }
            p.position_sec = p.position_sec.max(0.0);
            p.bpm = p.bpm.clamp(10.0, 960.0);
            p.numerator = p.numerator.map(|n| n.clamp(1, 32));
            p.denominator = match p.denominator {
                Some(d) if matches!(d, 1 | 2 | 4 | 8 | 16 | 32) => Some(d),
                Some(_) => Some(4),
                None => None,
            };
            valid.push(p);
        }
        // 先排序再去重：若在排序前去重，输入乱序时相邻的重复点（如 [2,5,2]）
        // 会同时保留，破坏“位置严格递增”的不变量（下游二分查找/积分依赖它）。
        valid.sort_by(|a, b| {
            a.position_sec
                .partial_cmp(&b.position_sec)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        valid.dedup_by(|a, b| (a.position_sec - b.position_sec).abs() < 1e-6);
        if valid.is_empty() {
            self.tempo_map = None;
            return;
        }
        if valid[0].position_sec > 1e-9 {
            valid.insert(
                0,
                TempoPointData {
                    id: new_id("tp"),
                    position_sec: 0.0,
                    bpm: self.bpm,
                    numerator: Some(4),
                    denominator: Some(4),
                    // 初始点即工程基准记录：携带工程音阶（内置键反查，否则保留音级集合）。
                    scale: Some(TempoScaleData {
                        key: key_for_scale_notes(&self.project_scale_notes),
                        name: None,
                        notes: Some(self.project_scale_notes.clone()),
                    }),
                },
            );
        }
        valid[0].position_sec = 0.0;
        // 初始点必须显式携带拍号（工程基准记录不存在“之前”可跟随）。
        if valid[0].numerator.is_none() || valid[0].denominator.is_none() {
            valid[0].numerator = Some(valid[0].numerator.unwrap_or(4));
            valid[0].denominator = Some(valid[0].denominator.unwrap_or(4));
        }
        self.tempo_map = Some(valid);
    }

    /// 下标处变化点的生效拍号（跟随之前的拍号时向前解析为实际值）。
    /// 0 位置初始点由规范化保证显式携带拍号，因此任何下标都有确定值。
    pub fn effective_time_signature_at(points: &[TempoPointData], index: usize) -> (u32, u32) {
        let mut carry: (u32, u32) = (4, 4);
        for (i, point) in points.iter().enumerate() {
            if let (Some(n), Some(d)) = (point.numerator, point.denominator) {
                carry = (n.clamp(1, 32), d);
            }
            if i >= index {
                break;
            }
        }
        carry
    }

    /// 逐段生效音阶（(段起始秒, 音级集合)，按时间升序；首段从 0 开始）。
    /// 供逐帧渲染路径使用（帧时间单调递增，可用游标快速查询）。
    pub fn scale_segments(&self) -> Vec<(f64, Vec<u8>)> {
        let Some(points) = self.tempo_map.as_ref() else {
            return vec![(0.0, self.project_scale_notes.clone())];
        };
        let mut segments: Vec<(f64, Vec<u8>)> = Vec::new();
        let mut current: Option<Vec<u8>> = None;
        let mut last_sec = 0.0f64;
        for point in points {
            let sec = point.position_sec.max(last_sec);
            if sec > last_sec + 1e-9 {
                let notes = current
                    .clone()
                    .unwrap_or_else(|| self.project_scale_notes.clone());
                segments.push((last_sec, notes));
            }
            last_sec = sec;
            if let Some(scale) = point.scale.as_ref() {
                if let Some(key) = scale.key.as_deref() {
                    if let Some(notes) = scale_notes_for_key(key) {
                        current = Some(notes);
                    }
                }
                if let Some(notes) = scale.notes.as_ref() {
                    let mut normalized: Vec<u8> = notes.iter().map(|v| v % 12).collect();
                    normalized.sort_unstable();
                    normalized.dedup();
                    if !normalized.is_empty() {
                        current = Some(normalized);
                    }
                }
            }
        }
        let notes = current.unwrap_or_else(|| self.project_scale_notes.clone());
        if segments.is_empty() || (segments.last().map(|(sec, _)| *sec) < Some(last_sec)) {
            segments.push((last_sec, notes));
        }
        segments
    }

    /// 渲染相关的“生效音阶”签名（**全工程**，仅用于诊断 / 便宜门 / 测试）。
    ///
    /// 【不得再作为渲染键输入】渲染键只混入逐 clip 的窗口内签名
    /// （`render_key::clip_scale_signature`）：全工程签名进键会让改一次音阶就
    /// 把每个 clip 的渲染键一起改掉（全量重渲染）。这里保留全工程签名用于
    /// `scale_changed_clip_ids` 的便宜门与诊断。
    ///
    /// 该签名基于 `scale_segments()` 的实际生效音阶，并压缩相邻相同音阶段。
    /// 与只统计“显式音阶变化点”不同，因此：
    /// - 创建 / 清除只含“初始点 = 工程基准”的 Tempo Map 不会产生签名变化；
    /// - 移动只有 BPM / 拍号、没有音阶变化的变化点不会产生签名变化；
    /// - 音阶键、音级集合、音阶生效位置或工程基准音阶变化时签名会变化。
    pub fn render_scale_signature(&self) -> String {
        let mut segments: Vec<String> = Vec::new();
        let mut last_notes: Option<Vec<u8>> = None;
        for (sec, notes) in self.scale_segments() {
            if last_notes.as_ref() == Some(&notes) {
                continue;
            }
            let notes_text = notes
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(",");
            segments.push(format!("{:.6}:{}", sec, notes_text));
            last_notes = Some(notes);
        }
        segments.join("|")
    }

    /// 帧窗口 [start_frame, end_frame) 内实际生效音阶的规范化签名。
    ///
    /// 与 `render_scale_signature()` 同一套编码（`{秒:.6}:{音级集合}`、`|` 分隔、
    /// 相邻同音阶折叠），但时间轴改成相对窗口起点，且**只看窗口内**：
    /// - 覆盖窗口起点的那一段必须入签（它决定窗口起点的音阶，位置点可能在窗口外）；
    /// - 之后只收段起点落在 `(start_sec, last_sec]` 内的段（与
    ///   `ScaleSegmentsCursor::notes_at` 的 `sec <= time + 1e-9` 同判据）；
    /// - 窗口外（含末尾之后）的音阶变化点不改变签名；
    /// - 空窗口（`end_frame <= start_frame`）返回 `""`。
    ///
    /// 【为什么参数是帧而不是秒】渲染端取音阶的算式是
    /// `sec = frame_idx as f64 * fp / 1000.0`（`apply_child_pitch_offset_to_midi`
    /// 的调用点逐帧传整数帧号）。用 `clip.start_sec` 算窗口边界会在「clip 起点不在
    /// 帧栅格上」时与渲染端差半帧。
    pub fn render_scale_signature_for_frame_window(
        &self,
        start_frame: usize,
        end_frame: usize,
        frame_period_ms: f64,
    ) -> String {
        let segs = self.scale_segments();
        render_scale_signature_for_frame_window_of(&segs, start_frame, end_frame, frame_period_ms)
    }

    pub fn set_project_length(&mut self, project_sec: f64) {
        if project_sec.is_finite() {
            self.project_sec = project_sec.max(4.0);
        }
    }
}

/// [`TimelineState::render_scale_signature_for_frame_window`] 的纯函数版本：
/// 调用方已经持有 `scale_segments()` 时复用，避免逐 clip 重新遍历 Tempo Map。
pub fn render_scale_signature_for_frame_window_of(
    segs: &[(f64, Vec<u8>)],
    start_frame: usize,
    end_frame: usize,
    frame_period_ms: f64,
) -> String {
    if end_frame <= start_frame || segs.is_empty() {
        return String::new();
    }
    let start = crate::frame_grid::time_at_frame(start_frame, frame_period_ms);
    let last = crate::frame_grid::time_at_frame(end_frame.saturating_sub(1), frame_period_ms);
    let mut idx = 0usize;
    while idx + 1 < segs.len() && segs[idx + 1].0 <= start + 1e-9 {
        idx += 1;
    }

    fn emit_segment<'a>(
        out: &mut String,
        last_notes: &mut Option<&'a [u8]>,
        rel_sec: f64,
        notes: &'a [u8],
    ) {
        if *last_notes == Some(notes) {
            return;
        }
        if !out.is_empty() {
            out.push('|');
        }
        let notes_text = notes
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(",");
        out.push_str(&format!("{:.6}:{}", rel_sec, notes_text));
        *last_notes = Some(notes);
    }

    let mut out = String::new();
    let mut last_notes: Option<&[u8]> = None;
    emit_segment(&mut out, &mut last_notes, 0.0, &segs[idx].1);
    for (sec, notes) in &segs[idx + 1..] {
        if *sec > last + 1e-9 {
            break;
        }
        emit_segment(&mut out, &mut last_notes, sec - start, notes);
    }
    out
}
