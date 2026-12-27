//! `TimelineState` 的 **参数线命令层**：linked param curves 的读写、区间裁剪、
//! 拉伸重采样、clip ↔ root track 之间的提取/回写，以及旧版参数曲线的迁移。
//!
//! 【为什么单独一个文件】参数线是内核最热的编辑路径（三层模型与不变量见
//! `docs/param-blocks.md`）。方法从 `model.rs` 的巨型 `impl` 块机械搬家而来
//! —— 零行为变化；类型真值仍在 [`super::model`]。

use super::model::*;

/// `HFS_PITCH_KEY_INVALIDATE_ON_READ=1`：恢复"读参数时比较缓存键"的旧行为。
///
/// 【为什么留这个开关】失效点从读路径搬到写路径之后，唯一的失败模式是"某个写者忘了
/// 调用失效"—— 表现是"改了不生效"。打开这个开关就能立刻区分"写者漏了"与"别的原因"：
/// 如果打开后问题消失，那就是漏了一处写者。
fn read_path_key_invalidation_enabled() -> bool {
    std::env::var("HFS_PITCH_KEY_INVALIDATE_ON_READ")
        .ok()
        .is_some_and(|raw| matches!(raw.trim(), "1" | "true" | "TRUE" | "True"))
}

/// Pad/trim one `(orig, edit)` pair to the same storage window without ever
/// shrinking user-authored frames. `edit` only grows; `orig` is a cache and is
/// made exactly as long as the window (padding with the no-value sentinel 0).
fn normalize_curve_pair(orig: &mut Vec<f32>, edit: &mut Vec<f32>, target: usize) {
    if edit.len() < target {
        edit.resize(target, 0.0);
    }
    let storage_target = target.max(edit.len());
    orig.resize(storage_target, 0.0);
}

impl TimelineState {
    /// 投影变了（clip 集合 / 几何 / 源身份 / 方向 / Loop）⇒ 原线缓存作废。
    ///
    /// 【为什么必须在**写者**身上】读路径（GUI 每帧取参数）做失效，等于让"读一次"变成
    /// "可能重算一次"：任何一次投影不一致都会变成每秒数次的整轨重组装。写者知道自己
    /// 改了什么，读路径不知道 —— 判据必须放在知道事实的那一侧。
    ///
    /// 判据本身仍是**同一份键**（[crate::pitch_analysis::build_root_pitch_key] /
    /// `build_root_pitch_layout_key`）：写者不必自己描述"我改了什么"，只要问一句
    /// "现在算出来的键还是我记着的那个吗"。这既不会漏（任何进键的字段变了都会失配），
    /// 也不会误伤（键没变就不动 —— 键只由参与组装的字段构成，与显示层无关）。
    ///
    /// 返回被作废的根数量（读数用）。
    pub fn invalidate_pitch_caches_for_projection_change(&mut self) -> usize {
        let roots: Vec<String> = self.params_by_root_track.keys().cloned().collect();
        let mut invalidated = 0usize;
        for root in roots {
            // 【为什么早退只看内容键】内容键为空 = 这条根从来没有组装成功过，没什么可
            // 作废，下一轮 `build_pitch_job` 会照常组装。早退还省掉两次全量哈希 ——
            // 本函数在每次装配发布时都会跑，真正昂贵的是"每次装配都白算一遍"的那些轮次。
            //
            // 【为什么**不**看布局键】布局键为空是另一回事：它可能只是"上一轮已经作废过、
            // 还没重装"，但**内容**仍可能在这一轮变了（换素材 / 换分析算法）。那种情况下
            // 内容键必须被清掉，否则一条描述着别的素材的曲线会被当成这份内容的原线。
            if self
                .params_by_root_track
                .get(&root)
                .is_none_or(|entry| entry.pitch_orig_key.is_none())
            {
                continue;
            }
            let content = crate::pitch_analysis::build_root_pitch_key(self, &root);
            let layout = crate::pitch_analysis::build_root_pitch_layout_key(self, &root);
            let Some(entry) = self.params_by_root_track.get_mut(&root) else {
                continue;
            };
            let content_changed = entry.pitch_orig_key.as_deref() != Some(content.as_str());
            let layout_changed = entry.pitch_layout_key.as_deref() != Some(layout.as_str());
            if !content_changed && !layout_changed {
                continue;
            }
            // 【计数只记一次状态迁移】"布局键被清空"是一个**状态**，不是一次事件：同一次
            // 布局变化之后每轮装配都会再问一遍「键还是那个吗」，答「不是」并不代表又
            // 发生了一次变化。上面那条早退（布局键已经为空 ⇒ 跳过）就是这条计数的实现：
            // 计数若跟着键走，读数会变成每轮一次。
            if content_changed {
                if entry.pitch_orig_key.is_some() {
                    invalidated += 1;
                }
                // 内容真的变了：旧曲线描述的是**另一份内容**，不能当降级结果继续用。
                // 清内容键 ⇒ 推导出来的状态就是 `Absent`（见 `pitch_ledger`）。
                entry.pitch_orig_key = None;
            } else if entry.pitch_layout_key.is_some() {
                // 纯布局变化：曲线留着（它是同一份内容的），只丢布局键。
                // 【计数判据是"布局键还在不在"】它回答的是"这次是不是一次状态迁移"，
                // 而不是"这一轮有没有发现失配" —— 后者每轮都成立。
                invalidated += 1;
            }
            crate::editor::pitch_ledger::invalidate_layout(entry);
        }
        if invalidated > 0 && crate::log_policy::probes_enabled() {
            // 【为什么带上投影指纹】"哪个根的键变了"回答不了"为什么变"。clip 数与
            // 前 8 字节哈希能一眼分开"clip 集合变了（52 vs 50）"与"同一条 clip 的
            // 几何变了"—— 前者是投影不一致，后者是真实编辑。
            let roots: Vec<String> = self.params_by_root_track.keys().cloned().collect();
            for root in roots {
                log::debug!(
                    "state: [INVALIDATE] root_track={root} projection clips={} fingerprint={:016x}",
                    crate::pitch_analysis::pitch_source_projection(self, &root).count(),
                    crate::pitch_analysis::projection_fingerprint(self, &root)
                );
            }
        }
        invalidated
    }
}

impl TimelineState {
    fn linked_param_frame_len(linked_params: &LinkedParamCurvesPayload) -> usize {
        let mut frame_len = linked_params
            .pitch_edit
            .len()
            .max(linked_params.tension_edit.len());
        for curve in linked_params.extra_curves.values() {
            frame_len = frame_len.max(curve.len());
        }
        frame_len.max(1)
    }

    fn clear_curve_range(
        curve: &mut Vec<f32>,
        required_len: usize,
        start_frame: usize,
        end_frame: usize,
        default_value: f32,
    ) {
        if curve.len() < required_len {
            curve.resize(required_len, default_value);
        }
        let start = start_frame.min(curve.len());
        let end = end_frame.min(curve.len());
        if start >= end {
            return;
        }
        for value in &mut curve[start..end] {
            *value = default_value;
        }
    }

    fn write_curve_range(
        curve: &mut Vec<f32>,
        required_len: usize,
        start_frame: usize,
        values: &[f32],
        default_value: f32,
    ) {
        if curve.len() < required_len {
            curve.resize(required_len, default_value);
        }
        for (offset, value) in values.iter().copied().enumerate() {
            let idx = start_frame.saturating_add(offset);
            if idx >= curve.len() {
                break;
            }
            curve[idx] = value;
        }
    }

    pub fn extract_linked_params_from_root_range(
        &mut self,
        root_track_id: &str,
        start_sec: f64,
        length_sec: f64,
    ) -> Option<LinkedParamCurvesPayload> {
        self.ensure_params_for_root(root_track_id);
        let frame_period_ms = self.frame_period_ms().max(0.1);
        // 【抽取用**定位**窗口】搬走的就是这个片段自己的那几帧 —— 与组装侧写入的
        // 窗口逐帧相同。用覆盖窗口会多带一帧邻居的数据，粘贴后变成 1 帧串音。
        let (start_frame, end_frame) =
            crate::frame_grid::clip_frame_window(start_sec, length_sec, frame_period_ms);
        let kind = self.root_track_kind(root_track_id);
        let entry = self.params_by_root_track.get(root_track_id)?;

        // ⚠ 必须用带填充的切片，禁止 `get(start..end)`：
        // extra_curves 不是工程长度 —— set_param_frames 只把它增长到最后一次
        // 写入的帧，`ensure_params_for_root` 也不补齐它们。因此当剪辑范围
        // 超出曲线数组末尾（即剪辑包含该参数的最后一个有效点、其后全是
        // 默认值）时，`get()` 返回 None → 提取出空曲线 → 移动/复制时旧范围
        // 被清除而新范围什么都没写，用户数据被整体销毁（表现为"被初始化"）。
        // pitch/tension 始终保持工程长度所以未受影响；这里统一改为
        // 不足处补参考值（pitch/tension 补 0，extra 补参数默认值）。
        let frame_count = end_frame.saturating_sub(start_frame);
        // 【T11：搬的是**编辑**，不是显示数组】显示数组里未编辑的帧等于 pitch_orig，
        // 直接整段搬走会把**旧的**原始值带到新位置（用户看到"移动之后原始线还是旧的"）。
        // 先提取编辑曲线，再按"未编辑 = 默认值"渲染成 payload，接收侧才有机会用
        // **目标位置自己的**原始值填满那些帧。
        let edits = crate::editor::param_edit::extract_edit_curves(entry);
        let dense = |key: &str, pad_value: f32| -> Vec<f32> {
            let mut values = vec![pad_value; frame_count];
            if let Some(curve) = edits.get(key) {
                for (offset, value) in values.iter_mut().enumerate() {
                    if let Some(sample) = curve.value_at((start_frame + offset) as f64, key) {
                        *value = sample;
                    }
                }
            }
            values
        };
        let pitch_edit = if entry.pitch_edit_user_modified {
            dense("pitch_edit", 0.0)
        } else {
            Vec::new()
        };
        let tension_edit = dense("tension_edit", 0.0);
        let extra_curves = entry
            .extra_curves
            .keys()
            .map(|param| {
                let key = format!("extra:{param}");
                let default_value =
                    crate::renderer::common_params::automation_curve_pad_value(kind, param);
                (param.clone(), dense(&key, default_value))
            })
            .collect();

        Some(LinkedParamCurvesPayload {
            frame_period_ms,
            pitch_edit,
            tension_edit,
            extra_curves,
        })
    }

    pub(super) fn clear_linked_params_in_root_range(
        &mut self,
        root_track_id: &str,
        start_sec: f64,
        length_sec: f64,
        clear_pitch: bool,
        extra_curve_keys: Option<&[String]>,
    ) {
        self.ensure_params_for_root(root_track_id);
        let frame_period_ms = self.frame_period_ms().max(0.1);
        // 【清空用**覆盖**窗口】宁可多清一帧，也不能留下片段自己最后一帧的残渣
        // （用户看到的是"移动之后旧位置还有一小截曲线删不掉"）。见
        // `frame_grid::clip_frame_cover` 的说明：覆盖终点与定位终点会各差一帧。
        let (start_frame, end_frame) =
            crate::frame_grid::clip_frame_cover(start_sec, length_sec, frame_period_ms);
        let kind = self.root_track_kind(root_track_id);
        let Some(entry) = self.params_by_root_track.get_mut(root_track_id) else {
            return;
        };

        let required_len = entry.pitch_edit.len().max(end_frame);
        if clear_pitch {
            Self::clear_curve_range(
                &mut entry.pitch_edit,
                required_len,
                start_frame,
                end_frame,
                0.0,
            );
        }
        Self::clear_curve_range(
            &mut entry.tension_edit,
            required_len,
            start_frame,
            end_frame,
            0.0,
        );

        let keys = extra_curve_keys
            .map(|keys| keys.to_vec())
            .unwrap_or_else(|| entry.extra_curves.keys().cloned().collect());
        for key in keys {
            let default_value =
                crate::renderer::common_params::automation_curve_pad_value(kind, &key);
            let curve = entry
                .extra_curves
                .entry(key)
                .or_insert_with(|| vec![default_value; required_len]);
            Self::clear_curve_range(curve, required_len, start_frame, end_frame, default_value);
        }

        if clear_pitch {
            entry.pitch_edit_user_modified = entry.pitch_edit.iter().any(|value| *value > 0.0);
        }
    }

    pub fn apply_linked_params_to_root_range(
        &mut self,
        root_track_id: &str,
        start_sec: f64,
        linked_params: &LinkedParamCurvesPayload,
    ) {
        self.ensure_params_for_root(root_track_id);
        let frame_period_ms = self.frame_period_ms().max(0.1);
        // 与 `extract_linked_params_from_root_range` 的起点同一算式：抽取与写回
        // 必须落在同一个帧号上，否则"移动片段"会把参数线整体挪一帧。
        let start_frame = crate::frame_grid::frame_at_time(start_sec, frame_period_ms);
        let frame_len = Self::linked_param_frame_len(linked_params);
        let end_frame = start_frame.saturating_add(frame_len);
        let kind = self.root_track_kind(root_track_id);
        let has_pitch = !linked_params.pitch_edit.is_empty();

        // 粘贴/导入带 pitch_edit 的曲线时，目标根轨道必须进入合成模式，
        // 否则后续异步 pitch_orig 分析会跳过该轨道，声码器也会直接返回原声。
        if has_pitch {
            if let Some(track) = self
                .tracks
                .iter_mut()
                .find(|track| track.id == root_track_id)
            {
                track.compose_enabled = true;
            }
        }

        let target_existing_keys = self
            .params_by_root_track
            .get(root_track_id)
            .map(|entry| entry.extra_curves.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default();

        let Some(entry) = self.params_by_root_track.get_mut(root_track_id) else {
            return;
        };

        let required_len = entry.pitch_edit.len().max(end_frame);
        if has_pitch {
            // 先清空目标窗口，再只写 payload 中的显式目标；0 保持 0。
            // 未编辑帧的显示回退由读取侧按 pitch_orig 完成。
            Self::clear_curve_range(
                &mut entry.pitch_edit,
                required_len,
                start_frame,
                end_frame,
                0.0,
            );
        }
        Self::clear_curve_range(
            &mut entry.tension_edit,
            required_len,
            start_frame,
            end_frame,
            0.0,
        );
        if has_pitch {
            Self::write_curve_range(
                &mut entry.pitch_edit,
                required_len,
                start_frame,
                &linked_params.pitch_edit,
                0.0,
            );
            entry.pitch_edit_user_modified = entry.pitch_edit.iter().any(|value| *value > 0.0);
        }
        Self::write_curve_range(
            &mut entry.tension_edit,
            required_len,
            start_frame,
            &linked_params.tension_edit,
            0.0,
        );

        let mut all_keys = target_existing_keys;
        for key in linked_params.extra_curves.keys() {
            if !all_keys.iter().any(|existing| existing == key) {
                all_keys.push(key.clone());
            }
        }
        for key in &all_keys {
            let default_value =
                crate::renderer::common_params::automation_curve_pad_value(kind, key);
            let curve = entry
                .extra_curves
                .entry(key.clone())
                .or_insert_with(|| vec![default_value; required_len]);
            Self::clear_curve_range(curve, required_len, start_frame, end_frame, default_value);
        }
        for (key, values) in &linked_params.extra_curves {
            let default_value =
                crate::renderer::common_params::automation_curve_pad_value(kind, key);
            let curve = entry
                .extra_curves
                .entry(key.clone())
                .or_insert_with(|| vec![default_value; required_len]);
            Self::write_curve_range(curve, required_len, start_frame, values, default_value);
        }

        if has_pitch {
            entry.pitch_edit_user_modified = true;
        }
    }

    pub fn extract_clip_linked_params(
        &mut self,
        clip_id: &str,
    ) -> Option<LinkedParamCurvesPayload> {
        let clip = self.clips.iter().find(|clip| clip.id == clip_id)?;
        let root_track_id = self.resolve_root_track_id(&clip.track_id)?;
        self.extract_linked_params_from_root_range(&root_track_id, clip.start_sec, clip.length_sec)
    }

    pub fn apply_linked_params_to_clip(
        &mut self,
        clip_id: &str,
        linked_params: &LinkedParamCurvesPayload,
    ) -> bool {
        let Some(clip) = self.clips.iter().find(|clip| clip.id == clip_id) else {
            return false;
        };
        let Some(root_track_id) = self.resolve_root_track_id(&clip.track_id) else {
            return false;
        };
        self.apply_linked_params_to_root_range(&root_track_id, clip.start_sec, linked_params);
        true
    }

    /// 把旧范围内的曲线段取出（不足处补 pad 值），与 get_param_frames 的
    /// 越界回退语义一致。
    fn curve_slice(curve: &[f32], start: usize, count: usize, pad: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(count);
        for offset in 0..count {
            out.push(
                curve
                    .get(start.saturating_add(offset))
                    .copied()
                    .unwrap_or(pad),
            );
        }
        out
    }

    /// 线性时域重采样。`pitch_zero_semantics` 时 0 视为"无声帧"，
    /// 不跨 0 插值（与前端旧 stretchLinkedParams 的行为逐位一致）。
    fn resample_curve(values: &[f32], target_len: usize, pitch_zero_semantics: bool) -> Vec<f32> {
        let mut out = vec![0.0f32; target_len];
        if values.is_empty() || target_len == 0 {
            return out;
        }
        let old_max_idx = values.len() - 1;
        let new_max_idx: f32 = if target_len > 1 {
            (target_len - 1) as f32
        } else {
            1.0
        };
        let ratio = old_max_idx as f32 / new_max_idx;
        for (i, slot) in out.iter_mut().enumerate() {
            let old_idxf = i as f32 * ratio;
            let lo = (old_idxf as usize).min(old_max_idx);
            let hi = if lo < old_max_idx {
                lo + 1
            } else {
                old_max_idx
            };
            let frac = old_idxf - lo as f32;
            let lo_val = values[lo];
            let hi_val = values[hi];
            *slot = if pitch_zero_semantics {
                if lo_val == 0.0 {
                    // lo 无声 ⇒ 结果无声（与 hi 同时无声的分支合并：二者等价）。
                    0.0
                } else if hi_val == 0.0 {
                    if frac < 0.5 {
                        lo_val
                    } else {
                        0.0
                    }
                } else {
                    lo_val + (hi_val - lo_val) * frac
                }
            } else {
                lo_val + (hi_val - lo_val) * frac
            };
        }
        out
    }

    /// 计算"旧范围中不被任何新范围覆盖"的帧段（闭区间），用于恢复参考值。
    /// 与前端旧 subtractIntervals 的批量语义一致：先写全部新范围，再恢复
    /// 未被覆盖的旧帧，避免相邻剪辑的恢复互相擦除新写入的值。
    fn uncovered_old_segments(mappings: &[(usize, usize, usize, usize)]) -> Vec<(usize, usize)> {
        // (old_start, old_count, new_start, new_count)
        let mut segments: Vec<(usize, usize)> = Vec::new();
        for &(old_start, old_count, _, _) in mappings {
            let old_end = old_start.saturating_add(old_count).saturating_sub(1);
            let mut excluded: Vec<(usize, usize)> = mappings
                .iter()
                .map(|&(_, _, new_start, new_count)| {
                    (
                        new_start,
                        new_start.saturating_add(new_count).saturating_sub(1),
                    )
                })
                .filter(|&(s, e)| e >= old_start && s <= old_end)
                .collect();
            excluded.sort_unstable();
            let mut cursor = old_start;
            for (s, e) in excluded {
                if cursor > old_end {
                    break;
                }
                if s > cursor {
                    let end = (s - 1).min(old_end);
                    if end >= cursor {
                        segments.push((cursor, end));
                    }
                }
                cursor = cursor.max(e.saturating_add(1));
            }
            if cursor <= old_end {
                segments.push((cursor, old_end));
            }
        }
        segments
    }

    /// "锁定参数线"：剪辑拉伸后把旧范围内的参数曲线时域映射到新范围。
    ///
    /// 支持该剪辑范围涉及到的**所有**参数曲线——无论参数是否在 UI 中被
    /// 激活、是否有描述符、是否已有用户数据：
    /// - `pitch`：仅当用户手动编辑过时映射（否则由后端按剪辑几何重建）；
    /// - `tension`：始终映射；
    /// - `extra_curves`：映射所有已存在的曲线（volume/pan/气声/子轨道偏移等）。
    ///
    /// 批量语义：先写全部新范围，再把不被任何新范围覆盖的旧范围帧恢复为
    /// 参考值（pitch → pitch_orig；tension/extra → 参数默认值）。
    pub fn stretch_linked_params_in_root_range(
        &mut self,
        root_track_id: &str,
        mappings: &[StretchLinkedRangeSec],
    ) {
        if mappings.is_empty() {
            return;
        }
        self.ensure_params_for_root(root_track_id);
        let fp = self.frame_period_ms().max(0.1);

        // 秒 → 帧；跳过几何没有变化的映射。
        let mut frame_mappings: Vec<(usize, usize, usize, usize)> = Vec::new();
        for m in mappings {
            let (old_start_sec, old_len, new_start_sec, new_len) = (
                m.old_start_sec,
                m.old_length_sec,
                m.new_start_sec,
                m.new_length_sec,
            );
            if !old_len.is_finite() || !new_len.is_finite() {
                continue;
            }
            let old_start = (old_start_sec.max(0.0) * 1000.0 / fp).round() as usize;
            let old_end =
                ((old_start_sec.max(0.0) + old_len.max(0.0)) * 1000.0 / fp).round() as usize;
            let new_start = (new_start_sec.max(0.0) * 1000.0 / fp).round() as usize;
            let new_end =
                ((new_start_sec.max(0.0) + new_len.max(0.0)) * 1000.0 / fp).round() as usize;
            let old_count = old_end.saturating_sub(old_start).max(1);
            let new_count = new_end.saturating_sub(new_start).max(1);
            if old_start == new_start && old_count == new_count {
                continue;
            }
            frame_mappings.push((old_start, old_count, new_start, new_count));
        }
        if frame_mappings.is_empty() {
            return;
        }

        let max_new_end = frame_mappings
            .iter()
            .map(|&(_, _, new_start, new_count)| new_start.saturating_add(new_count))
            .max()
            .unwrap_or(0);
        let kind = self.root_track_kind(root_track_id);
        let pitch_user_modified = self
            .params_by_root_track
            .get(root_track_id)
            .map(|entry| entry.pitch_edit_user_modified)
            .unwrap_or(false);

        let Some(entry) = self.params_by_root_track.get_mut(root_track_id) else {
            return;
        };

        // 写入前先取出旧范围快照，避免写/读互相覆盖。
        // 【T11：重采样的是**编辑层**】显示数组里未编辑的帧等于旧 `pitch_orig`；
        // 把它一起重采样会把旧原始值拉到新位置。这里只取编辑，未编辑帧留 0。
        let pitch_sources: Vec<Vec<f32>> = if pitch_user_modified {
            let edits = crate::editor::param_edit::extract_edit_curves(entry);
            frame_mappings
                .iter()
                .map(|&(old_start, old_count, _, _)| {
                    let mut values = vec![0.0; old_count];
                    if let Some(curve) = edits.get("pitch_edit") {
                        for (offset, value) in values.iter_mut().enumerate() {
                            if let Some(sample) =
                                curve.value_at((old_start + offset) as f64, "pitch_edit")
                            {
                                *value = sample;
                            }
                        }
                    }
                    values
                })
                .collect()
        } else {
            Vec::new()
        };
        let tension_sources: Vec<Vec<f32>> = frame_mappings
            .iter()
            .map(|&(old_start, old_count, _, _)| {
                Self::curve_slice(&entry.tension_edit, old_start, old_count, 0.0)
            })
            .collect();
        let extra_keys: Vec<String> = entry.extra_curves.keys().cloned().collect();
        let extra_sources: Vec<(String, f32, Vec<Vec<f32>>)> = extra_keys
            .iter()
            .map(|key| {
                let default_value =
                    crate::renderer::common_params::automation_curve_pad_value(kind, key);
                let slices = frame_mappings
                    .iter()
                    .map(|&(old_start, old_count, _, _)| {
                        entry
                            .extra_curves
                            .get(key)
                            .map(|curve| {
                                Self::curve_slice(curve, old_start, old_count, default_value)
                            })
                            .unwrap_or_default()
                    })
                    .collect();
                (key.clone(), default_value, slices)
            })
            .collect();

        let required_len = entry
            .pitch_edit
            .len()
            .max(entry.tension_edit.len())
            .max(max_new_end);

        // 写入阶段：先把所有新范围写满，恢复阶段才不会擦掉新值。
        if pitch_user_modified {
            if entry.pitch_edit.len() < required_len {
                entry.pitch_edit.resize(required_len, 0.0);
            }
            for (slice, &(.., new_start, new_count)) in
                pitch_sources.iter().zip(frame_mappings.iter())
            {
                let values = Self::resample_curve(slice, new_count, true);
                for (offset, value) in values.into_iter().enumerate() {
                    entry.pitch_edit[new_start.saturating_add(offset)] = value;
                }
            }
        }
        if entry.tension_edit.len() < required_len {
            entry.tension_edit.resize(required_len, 0.0);
        }
        for (slice, &(.., new_start, new_count)) in
            tension_sources.iter().zip(frame_mappings.iter())
        {
            let values = Self::resample_curve(slice, new_count, false);
            for (offset, value) in values.into_iter().enumerate() {
                entry.tension_edit[new_start.saturating_add(offset)] = value;
            }
        }
        for (key, default_value, slices) in &extra_sources {
            let curve = entry
                .extra_curves
                .entry(key.clone())
                .or_insert_with(|| vec![*default_value; required_len]);
            if curve.len() < required_len {
                curve.resize(required_len, *default_value);
            }
            // `dyn` 的 `-1` 是「沿用原声」哨兵而非数值：通用线性重采样会在它与
            // 真实目标电平之间插出一串负数 / 近 0 的中间值，被增益语义读成
            // "压平到静音"（详见 `resample_dyn_curve` 的说明）。两条路径在
            // "两端都是显式目标"时逐值相同，只在跨越哨兵处分叉。
            let is_dyn = key == crate::renderer::common_params::DYN_PARAM_ID;
            for (slice, &(.., new_start, new_count)) in slices.iter().zip(frame_mappings.iter()) {
                let values = if is_dyn {
                    crate::renderer::common_params::resample_dyn_curve(slice, new_count)
                } else {
                    Self::resample_curve(slice, new_count, false)
                };
                for (offset, value) in values.into_iter().enumerate() {
                    curve[new_start.saturating_add(offset)] = value;
                }
            }
        }

        // 新范围里"没有编辑"的帧取**目标位置**这一代分析出的原始值。
        if pitch_user_modified {
            let original = entry.pitch_orig.clone();
            for &(_, _, new_start, new_count) in &frame_mappings {
                for offset in 0..new_count {
                    let idx = new_start.saturating_add(offset);
                    if idx >= entry.pitch_edit.len() {
                        break;
                    }
                    if entry.pitch_edit[idx] == 0.0 {
                        if let Some(value) = original.get(idx).copied() {
                            entry.pitch_edit[idx] = value;
                        }
                    }
                }
            }
        }

        // 恢复阶段：旧范围中不被任何新范围覆盖的帧还原为参考值。
        let segments = Self::uncovered_old_segments(&frame_mappings);
        if pitch_user_modified {
            for (start, end) in &segments {
                for idx in *start..=*end {
                    if idx >= entry.pitch_edit.len() {
                        break;
                    }
                    entry.pitch_edit[idx] = entry.pitch_orig.get(idx).copied().unwrap_or(0.0);
                }
            }
        }
        for (start, end) in &segments {
            for idx in *start..=(*end).min(entry.tension_edit.len().saturating_sub(1)) {
                entry.tension_edit[idx] = 0.0;
            }
        }
        for (key, default_value, _) in &extra_sources {
            if let Some(curve) = entry.extra_curves.get_mut(key) {
                for (start, end) in &segments {
                    for idx in *start..=(*end).min(curve.len().saturating_sub(1)) {
                        curve[idx] = *default_value;
                    }
                }
            }
        }

        // 与 restore_param_frames 一致：恢复后重算用户编辑标记。
        // 【不能拿 e 与 orig 的差当判据】target == orig 也是合法的显式目标（导入
        // 的目标恰好等于分析原线）；0 才是「回到原线」的哨兵。
        if pitch_user_modified {
            entry.pitch_edit_user_modified = entry.pitch_edit.iter().any(|value| *value > 0.0);
        }

        // 与 apply_linked_params_to_root_range 一致：写入了用户 pitch 数据时，
        // 根轨道必须处于合成模式，否则曲线不会参与渲染。
        if pitch_user_modified {
            if let Some(track) = self
                .tracks
                .iter_mut()
                .find(|track| track.id == root_track_id)
            {
                track.compose_enabled = true;
            }
        }
    }

    pub fn target_param_frames(&self, frame_period_ms: f64) -> usize {
        let fp = frame_period_ms.max(0.1);
        let sec = self.project_duration_sec();
        let frames = (sec * 1000.0 / fp).ceil();
        if !(frames.is_finite() && frames > 0.0) {
            return 1;
        }
        (frames as usize).max(1)
    }

    /// The storage window for user curves on one root.
    ///
    /// The project length is a *view* over the curve, not its storage limit.
    /// User edits (`pitch_edit` / `tension_edit`) may outlive the current
    /// project window; analysis baselines (`*_orig`) are then padded to the
    /// same storage window instead of forcing the user data to shrink.
    pub fn curve_window_frames_for_root(&self, root_track_id: &str, frame_period_ms: f64) -> usize {
        let target = self.target_param_frames(frame_period_ms);
        self.params_by_root_track
            .get(root_track_id)
            .map(|entry| {
                target
                    .max(entry.pitch_edit.len())
                    .max(entry.tension_edit.len())
            })
            .unwrap_or(target)
    }

    /// Losslessly normalize all root curve pairs to their storage window.
    /// Called at the session-load boundary and before validation copies.
    pub fn normalize_curve_storage_windows(&mut self) {
        let fp = self.frame_period_ms();
        for root in self
            .params_by_root_track
            .keys()
            .cloned()
            .collect::<Vec<_>>()
        {
            let target = self.curve_window_frames_for_root(&root, fp);
            if let Some(entry) = self.params_by_root_track.get_mut(&root) {
                normalize_curve_pair(&mut entry.pitch_orig, &mut entry.pitch_edit, target);
                normalize_curve_pair(&mut entry.tension_orig, &mut entry.tension_edit, target);
            }
        }
    }

    /// 确保某个根的参数条目存在，并把**存储**长度补齐到当前工程长度。
    ///
    /// 【这里**不**再比较缓存键 —— 读路径必须无副作用（I7）】
    ///
    /// 此前本函数顺带做"发现键变了就清键 + 打 `[INVALIDATE]`"，而它唯一的调用者是
    /// 参数取数（GUI 每秒 6 次 × 3 个参数）。于是"读一次参数"变成"可能重算一次"：
    /// 任何一次投影不一致都会被读放大成每秒数次的整轨重组装 —— 现场 389 条
    /// `[INVALIDATE]` / 86 s，每条后面跟着 50 条 `[pitch:trim]`。
    ///
    /// 失效现在归**写者**（[Self::invalidate_pitch_caches_for_projection_change]，由
    /// 装配 / 几何 / 源内容这些**知道事实**的路径调用），而"要不要组装"的唯一判据是
    /// `pitch_analysis::analysis::build_pitch_job`（它本来就比较键与长度）。
    /// 读路径因此只剩"确保条目存在 + 只增长不截断的 resize"。
    pub fn ensure_params_for_root(&mut self, root_track_id: &str) {
        let fp = self.frame_period_ms();
        let target = self.target_param_frames(fp);

        // 【逃生阀】`HFS_PITCH_KEY_INVALIDATE_ON_READ=1` 恢复旧的读路径比较。
        // 它只用于"失效点搬家漏了一处 ⇒ 改了不生效"的现场排查：打开后行为与改动前
        // 逐字相同（代价是自激回来了）。
        let legacy_expected_key = read_path_key_invalidation_enabled()
            .then(|| crate::pitch_analysis::build_root_pitch_key(self, root_track_id));

        let entry = self
            .params_by_root_track
            .entry(root_track_id.to_string())
            .or_insert_with(|| TrackParamsState {
                frame_period_ms: fp,
                ..TrackParamsState::default()
            });

        // 旧工程使用算法专有的 `hifigan_volume`；统一迁移到共通 `volume`，
        // 保证切换算法时曲线仍然生效。
        Self::migrate_legacy_common_curves_in_entry(entry);

        entry.frame_period_ms = fp;

        // 【缓存失效 ≠ 用户数据消失】这里此前把 `pitch_orig` 与 `pitch_edit` 一起清空。
        // 而"键变了"只说明**我们手上的原线可能是旧的**，不说明用户画的那条线无效：
        // 键会因为一次素材重发布、一次采样率变化、甚至一次会话重建而变。清空之后，
        // 用户看到的是自己的曲线凭空消失，随后被重新分析的结果覆盖回一条**不一样**的
        // 曲线 —— 一次可见的闪烁 + 一次数据丢失。
        //
        // 现在只把键置 None（下次组装会重算），曲线原样保留：绘制侧按 `pitch_orig_key`
        // 是否为空决定透明度，重分析完成后被**更完整**的值替换。纪律：同一条根的
        // `pitch_edit` 只允许被"更完整"的值替换，不允许被空值替换。
        if let Some(expected_key) = legacy_expected_key.as_deref() {
            let key_changed = entry.pitch_orig_key.as_deref() != Some(expected_key);
            if key_changed && entry.pitch_orig_key.is_some() {
                // 内容键失配 ⇒ 曲线可能描述的是**另一份内容**：清内容键之后推导出来
                // 的状态就是 `Absent`（见 `crate::editor::pitch_ledger`）。
                entry.pitch_orig_key = None;
                log::warn!(
                    "state: [INVALIDATE] invalidated the original-pitch cache key for root_track={} \
                     (read-path comparison forced by HFS_PITCH_KEY_INVALIDATE_ON_READ, \
                     curves preserved, user_modified={})",
                    root_track_id,
                    entry.pitch_edit_user_modified
                );
            }
        }

        // 【存储窗口 ≠ 工程窗口】`target` 只是工程长度对应的帧数。用户曲线
        // 可能因为历史编辑保留更长的尾部；分析基线必须跟着同一存储窗口补齐，
        // 绝不能反过来把用户帧截短。`normalize_curve_pair` 只让 edit 增长，
        // orig 则精确对齐存储窗口（0 = 无值哨兵）。
        normalize_curve_pair(&mut entry.pitch_orig, &mut entry.pitch_edit, target);
        normalize_curve_pair(&mut entry.tension_orig, &mut entry.tension_edit, target);

        // 【读路径不得改值】旧格式的「pitch_edit = pitch_orig 全量副本」迁移已经
        // 搬到加载边界（`TimelineState::migrate_legacy_dense_pitch_edit`）。这里
        // 只允许增长数组，绝不按值做归一化 —— VocalShifter 导入恰好把两条写成
        // 同一份曲线，第一次 get_param_frames 曾因此把整条 pitch_edit 清零。
    }

    fn migrate_legacy_common_curves_in_entry(entry: &mut TrackParamsState) {
        // `hifigan_volume` → 共通 `volume`。
        if !entry.extra_curves.contains_key("volume") {
            if let Some(legacy) = entry.extra_curves.remove("hifigan_volume") {
                entry.extra_curves.insert("volume".to_string(), legacy);
            }
        } else {
            // 已存在共通曲线时，旧键不再参与渲染，直接移除避免缓存键重复计算。
            entry.extra_curves.remove("hifigan_volume");
        }
        // 旧 VocalShifter 导入曾把 `dyn_orig` / `dyn_edit` 两条曲线直接写进
        // extra_curves。现在动态由 `dyn`（目标电平）+ 后台分析出的原声基线表达，
        // 那两个旧键已无任何消费点 —— 必须删除，否则它们会继续占着
        // `extra_curves` 的键位（污染渲染缓存键，并让参数下拉多出两个幽灵参数）。
        // 数值本身没有丢失：导入时已按 `volume × dyn_edit/dyn_orig` 折算进
        // `volume` 曲线，响度不变。
        entry.extra_curves.remove("dyn_edit");
        entry.extra_curves.remove("dyn_orig");
    }

    /// 工程加载/导入时执行参数迁移：
    /// 旧版 NSF-HiFiGAN 的 `hifigan_volume` 曲线统一迁移到共通 `volume` 曲线。
    pub fn migrate_legacy_common_param_curves(&mut self) {
        for entry in self.params_by_root_track.values_mut() {
            Self::migrate_legacy_common_curves_in_entry(entry);
        }
        for clip in &mut self.clips {
            if let Some(curves) = clip.extra_curves.as_mut() {
                if !curves.contains_key("volume") {
                    if let Some(legacy) = curves.remove("hifigan_volume") {
                        curves.insert("volume".to_string(), legacy);
                    }
                } else {
                    curves.remove("hifigan_volume");
                }
                // 与轨道级同理：clip 级覆盖里的旧 dyn 键一并清除。
                curves.remove("dyn_edit");
                curves.remove("dyn_orig");
            }
        }
    }

    /// 旧格式一次性迁移：把「`pitch_edit` 是 `pitch_orig` 的全量副本」整条清成 0 哨兵。
    ///
    /// 【为什么在加载边界而不是读路径】读路径每次 `get_param_frames` 都会跑，按值
    /// 逐帧归一化会把 VocalShifter 导入的目标线（`pitch_edit == pitch_orig`）当场
    /// 清零（2026-12-16 现场）。迁移只在工程加载时跑一次。
    ///
    /// 【判据是整条曲线的形状，不是 project_file_version】v7 跨了 dense→sparse 两种
    /// 语义。只有“长度与 orig 相同、所有 orig>0 的帧逐帧相等、其余帧全 0”这一种
    /// 形状才是旧副本；sparse 的目标线（中间有 0 洞）不会被误伤 —— 哪怕 target 的
    /// 某个值恰好等于 orig。
    pub fn migrate_legacy_dense_pitch_edit(&mut self) -> usize {
        let mut cleared = 0usize;
        for entry in self.params_by_root_track.values_mut() {
            let len = entry.pitch_orig.len();
            if len == 0 || entry.pitch_edit.len() != len {
                continue;
            }
            let mut dense_copy = true;
            for i in 0..len {
                let orig = entry.pitch_orig[i];
                let edit = entry.pitch_edit[i];
                if orig.is_finite() && orig > 0.0 {
                    if !edit.is_finite() || (edit - orig).abs() > 1e-3 {
                        dense_copy = false;
                        break;
                    }
                } else if edit != 0.0 {
                    dense_copy = false;
                    break;
                }
            }
            if !dense_copy {
                continue;
            }
            entry.pitch_edit.fill(0.0);
            entry.pitch_edit_user_modified = false;
            cleared += 1;
        }
        cleared
    }

    /// 旧工程迁移：曲线非默认却未开「气声分离」时，自动置位开关。
    ///
    /// # 为什么需要这一步
    /// 在本次参数对齐之前，张力是**渲染后处理**，与 HNSEP 无关
    /// （`ensure_hifigan_tension_cache` 独立于 `breath_enabled` 调用）。
    /// 也就是说：**旧版即使开关关闭，张力曲线也照常生效**。
    ///
    /// 而现在张力改成了 Rd 声门模型（只重塑谐波支），必须经由分离；
    /// 且开关关闭时曲线会被剥离、彻底不参与合成（见
    /// `pitch_editing::gate_separation_curves`）。若不迁移，
    /// 那些「画了张力但没开开关」的工程会**静默失去张力效果** ——
    /// 用户会以为工程坏了。
    ///
    /// # 判据
    /// 曲线**偏离默认值**才算"用户真的编辑过"：
    /// - `hifigan_tension` 默认 `0.0`
    /// - `hifigan_growl` 默认 `0.0`
    /// - `breath_gain` 默认 `1.0`
    ///
    /// 刻意不用"曲线是否存在"作为判据：空曲线与全默认值曲线语义等价，
    /// 按存在性判断会让仅被物化过、实际未编辑的曲线也触发开关，
    /// 从而无端产生一次 HNSEP 分离开销。
    ///
    /// 开关**已开启**时不做任何事（保持用户既有选择）。
    /// 非有限值（NaN/Inf）不算偏离，与 `TENSION_ACTIVE_EPSILON` 的口径一致。
    ///
    /// # 必须只跑一次（`project_file_version` 门控）
    /// 本迁移是"把旧工程的开关打开"，而**不是**"保证开关是打开的"。
    /// 二者差别在于：用户可以在打开旧工程后**手动关掉**开关 —— 那是合法且被
    /// 设计支持的（关掉后曲线仍保留，只是不参与合成）。若每次打开工程都重跑，
    /// 这个手动选择会在下次打开时被静默改回"开"，张力又出现、音频又变化。
    ///
    /// 因此仅在 `project_file_version < 6`（引入本开关语义的版本）时执行；
    /// 工程一旦以 v6 保存，开关状态就完全由用户决定。
    /// **不要**改用"开关键是否存在"判断：旧工程里用户把开关关掉时该键同样
    /// 存在且为 0.0，而那恰是本迁移需要覆盖的情形。
    pub fn migrate_legacy_breath_separation(&mut self, project_file_version: u32) -> usize {
        use crate::pitch_editing::extra_param_enabled;

        // v6 起开关状态由用户全权决定，不再迁移（见上方 one-shot 说明）。
        if project_file_version >= 6 {
            return 0;
        }

        /// 曲线是否偏离默认值（全区间）。非有限值不参与判定。
        ///
        /// 阈值用与其余"曲线是否生效"判定一致的 `TENSION_ACTIVE_EPSILON`（1e-3），
        /// **不是** `f32::EPSILON`（1.19e-7）：后者会把肉眼不可见、且按全codebase
        /// 口径都算"未编辑"的极小值也判为偏离，从而无端打开开关、触发一次
        /// 昂贵的 HNSEP 渲染并改变音频。
        fn curve_edited(curve: Option<&Vec<f32>>, default_value: f32) -> bool {
            curve.is_some_and(|c| {
                c.iter().any(|v| {
                    v.is_finite()
                        && (v - default_value).abs()
                            > crate::renderer::chain::TENSION_ACTIVE_EPSILON
                })
            })
        }

        let has_edited_curves = |curves: &std::collections::HashMap<String, Vec<f32>>| {
            curve_edited(curves.get("hifigan_tension"), 0.0)
                || curve_edited(curves.get("hifigan_growl"), 0.0)
                || curve_edited(curves.get("breath_gain"), 1.0)
        };

        // ── 1. 轨道级：决定哪些 root track 需要置位 ────────────────────────
        let mut needs_switch: std::collections::HashSet<String> = std::collections::HashSet::new();

        for (root_id, entry) in self.params_by_root_track.iter() {
            if extra_param_enabled(&entry.extra_params, "breath_enabled") {
                continue; // 已开启，尊重用户选择
            }
            if has_edited_curves(&entry.extra_curves) {
                needs_switch.insert(root_id.clone());
            }
        }

        // ── 2. clip 级覆盖：clip 自带曲线时，其所属 root track 也要置位 ────
        for clip in &self.clips {
            let Some(curves) = clip.extra_curves.as_ref() else {
                continue;
            };
            if !has_edited_curves(curves) {
                continue;
            }
            if let Some(root_id) = self.resolve_root_track_id(&clip.track_id) {
                let already_on = self
                    .params_by_root_track
                    .get(&root_id)
                    .is_some_and(|e| extra_param_enabled(&e.extra_params, "breath_enabled"));
                if !already_on {
                    needs_switch.insert(root_id);
                }
            }
        }

        // ── 3. 写入 ────────────────────────────────────────────────────────
        //
        // 必须用 `entry().or_default()` 而非 `get_mut()`：只有 clip 级曲线、
        // 轨道级尚无参数记录的工程，`params_by_root_track` 里**没有**该 root 的条目，
        // `get_mut` 会返回 `None` 从而**静默跳过**写入 —— 而那正是本迁移要覆盖的
        // 场景之一（clip 自带曲线绕过轨道级设置）。
        let enabled = needs_switch.len();
        for root_id in needs_switch {
            log::info!(
                "migrate: enabling harmonic separation for root track {root_id} \
                 (legacy project has non-default breath/tension curves)"
            );
            self.params_by_root_track
                .entry(root_id)
                .or_default()
                .extra_params
                .insert("breath_enabled".to_string(), 1.0);
        }
        enabled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 一根根轨 + 两条有源的 clip。
    fn timeline() -> TimelineState {
        let mut timeline = TimelineState::default();
        timeline.tracks = serde_json::from_value(serde_json::json!([
            {"id":"root","name":"root","order":0,"compose_enabled":true,
             "pitch_analysis_algo":"nsf_hifigan_onnx"}
        ]))
        .expect("root track");
        timeline.clips = serde_json::from_value(serde_json::json!([
            {"id":"ara-item-a","track_id":"root","name":"a","start_sec":0.0,
             "length_sec":1.0,"source_path":"C:/hifishifter-tests/params/take.wav",
             "takes":[{"id":"ta","source_start_sec":0.0,"source_end_sec":1.0}]},
            {"id":"ara-item-b","track_id":"root","name":"b","start_sec":1.0,
             "length_sec":1.0,"source_path":"C:/hifishifter-tests/params/take.wav",
             "takes":[{"id":"tb","source_start_sec":1.0,"source_end_sec":2.0}]}
        ]))
        .expect("clips");
        timeline
    }

    fn seeded() -> TimelineState {
        let mut timeline = timeline();
        timeline.ensure_params_for_root("root");
        let content = crate::pitch_analysis::build_root_pitch_key(&timeline, "root");
        let layout = crate::pitch_analysis::build_root_pitch_layout_key(&timeline, "root");
        let entry = timeline
            .params_by_root_track
            .get_mut("root")
            .expect("root entry");
        entry.pitch_orig_key = Some(content);
        entry.pitch_layout_key = Some(layout);
        entry.pitch_orig = vec![1.0; 16];
        entry.pitch_edit = vec![2.0; 16];
        timeline
    }

    /// **I7：读一次参数不改任何状态。**
    ///
    /// 【为什么必须钉】旧实现把"发现键变了就清键 + 打 INVALIDATE"放在
    /// `ensure_params_for_root` 里，而它的唯一调用者是参数取数（GUI 每秒 6 次 × 3 个
    /// 参数）。于是任何一次投影不一致都会被**读**放大成每秒数次的整轨重组装 ——
    /// 现场 389 条 INVALIDATE / 86 s。
    #[test]
    fn a_thousand_param_reads_never_invalidate_the_pitch_cache() {
        let mut timeline = seeded();
        let before = timeline.params_by_root_track["root"].pitch_orig_key.clone();
        assert!(before.is_some(), "前提：键已置位");
        for _ in 0..1000 {
            timeline.ensure_params_for_root("root");
        }
        let after = &timeline.params_by_root_track["root"];
        assert_eq!(after.pitch_orig_key, before, "读路径不得清键");
        // 长度按"当前工程长度"补齐（这是**存储**，不是内容）；内容必须逐值不变。
        assert_eq!(
            after.pitch_orig.len(),
            timeline.target_param_frames(timeline.frame_period_ms())
        );
        assert_eq!(
            &after.pitch_orig[..16],
            &[1.0_f32; 16][..],
            "曲线不得被读路径改写"
        );
        assert_eq!(&after.pitch_edit[..16], &[2.0_f32; 16][..]);
    }

    /// **写路径失效：变一次、清一次、不重复计。**
    #[test]
    fn a_projection_change_invalidates_exactly_once() {
        let mut timeline = seeded();
        assert_eq!(
            timeline.invalidate_pitch_caches_for_projection_change(),
            0,
            "投影没变 ⇒ 一个字段都不动"
        );
        assert!(timeline.params_by_root_track["root"]
            .pitch_orig_key
            .is_some());

        // 移动一条 clip：布局键变（内容键不变 —— 移动不该让分析缓存失效）。
        timeline.clips[0].start_sec += 1.0;
        assert_eq!(timeline.invalidate_pitch_caches_for_projection_change(), 1);
        let entry = &timeline.params_by_root_track["root"];
        assert!(
            entry.pitch_orig_key.is_some(),
            "纯布局变化不得丢掉内容键：曲线仍然描述同一份内容，只是落在旧窗口上"
        );
        assert!(
            matches!(
                crate::editor::pitch_ledger::state_of(entry, "some-other-layout"),
                crate::state::OriginalPitchState::Stale { .. }
            ),
            "但它必须被推导成 Stale（布局键为空）"
        );
        assert!(
            entry.pitch_layout_key.is_none(),
            "布局键必须作废（下一轮重新组装）"
        );
        assert_eq!(entry.pitch_orig.len(), 16, "曲线是用户数据，必须保留");

        assert_eq!(
            timeline.invalidate_pitch_caches_for_projection_change(),
            0,
            "已经清过 ⇒ 不重复计"
        );
    }

    /// 静音改变投影成员 ⇒ 失效（否则"静音了但曲线还在"）。
    #[test]
    fn muting_a_clip_invalidates_the_projection() {
        let mut timeline = seeded();
        timeline.clips[1].muted = true;
        assert_eq!(timeline.invalidate_pitch_caches_for_projection_change(), 1);
    }

    #[test]
    fn shortening_project_length_preserves_user_curve_storage() {
        let mut timeline = TimelineState::default();
        timeline.project_sec = 0.08; // 16 frames at 5 ms
        timeline.params_by_root_track.insert(
            "track_main".to_string(),
            TrackParamsState {
                frame_period_ms: 5.0,
                pitch_orig: vec![1.0; 12],
                pitch_edit: vec![2.0; 20],
                tension_orig: vec![3.0; 12],
                tension_edit: vec![4.0; 20],
                pitch_edit_user_modified: true,
                ..Default::default()
            },
        );
        timeline.ensure_params_for_root("track_main");
        let entry = &timeline.params_by_root_track["track_main"];
        assert_eq!(entry.pitch_edit.len(), 20);
        assert_eq!(
            entry.pitch_orig.len(),
            20,
            "analysis baseline pads to the user window"
        );
        assert_eq!(&entry.pitch_orig[..12], &[1.0; 12]);
        assert!(entry.pitch_orig[12..].iter().all(|value| *value == 0.0));
        assert_eq!(entry.tension_edit.len(), 20);
        assert_eq!(entry.tension_orig.len(), 20);

        timeline.project_sec = 0.04; // shrink to 8 frames; user data must survive
        timeline.ensure_params_for_root("track_main");
        let entry = &timeline.params_by_root_track["track_main"];
        assert_eq!(entry.pitch_edit.len(), 20);
        assert_eq!(entry.pitch_orig.len(), 20);
        assert_eq!(entry.tension_edit.len(), 20);
        assert_eq!(entry.tension_orig.len(), 20);

        // A raw legacy mismatch is a normalizable diagnostic, never an error.
        let mut legacy = timeline.clone();
        legacy
            .params_by_root_track
            .get_mut("track_main")
            .unwrap()
            .pitch_orig
            .truncate(12);
        let report = crate::validation::validate_timeline(&legacy);
        assert_eq!(report.summary.errors, 0);
        assert!(report.findings.iter().any(|finding| {
            finding.code == "CURVE_WINDOW_NORMALIZED"
                && finding.severity == crate::validation::Severity::Warning
        }));
    }
}
