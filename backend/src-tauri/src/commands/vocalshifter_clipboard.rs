use crate::pitch_analysis;
use crate::state::AppState;
use crate::vocalshifter_clipboard::ClipboardFileKind;

use super::core::get_timeline_state_from_ref;
use super::param_selection_window::{ParamSelectionWindow, SelectionFrameRange};

/// 计算"剪贴板最小时间 → 选区首帧"的帧偏移。
///
/// 【为什么不能裸 `as isize`】剪贴板文件是用户可控输入：`time_sec` 哪怕通过了
/// `is_finite`，`1e300 * 1000 / frame_period_ms` 仍会溢出成 inf，`.round() as isize`
/// 饱和到 `isize::MAX`；`sel_start - min_frame` 再下溢，结果是每个点都被静默
/// 丢弃、命令却返回 `{"ok": true, "updated": 0}`。这里对换算结果再做一次有限性
/// 与范围检查，非法时按 0 帧处理（等价于"不对齐选区"，而非整批丢弃）。
fn clipboard_offset_frames(
    points: &[crate::vocalshifter_clipboard::ClipboardPitchPoint],
    frame_period_ms: f64,
    sel_start: usize,
) -> isize {
    let min_time = points
        .iter()
        .filter(|p| p.time_sec.is_finite() && p.time_sec >= 0.0)
        .map(|p| p.time_sec)
        .fold(f64::MAX, f64::min);
    let min_frame = if min_time < f64::MAX && frame_period_ms > 0.0 {
        let raw = (min_time * 1000.0) / frame_period_ms;
        if raw.is_finite() && raw >= 0.0 && raw <= isize::MAX as f64 {
            raw.round() as isize
        } else {
            0
        }
    } else {
        0
    };
    (sel_start as isize).saturating_sub(min_frame)
}

pub(super) fn paste_vocalshifter_clipboard(
    state: &AppState,
    selection_ranges: Option<Vec<SelectionFrameRange>>,
    selection_start_frame: Option<usize>,
    selection_max_frames: Option<usize>,
    active_param: Option<String>,
) -> serde_json::Value {
    let (path, kind) = match crate::vocalshifter_clipboard::find_latest() {
        Ok(found) => found,
        Err(error) => {
            log::debug!("[vocalshifter_clipboard] {}", error.detail());
            return serde_json::json!({"ok": false, "error": error.code()});
        }
    };

    let window = ParamSelectionWindow::new(
        selection_ranges,
        selection_start_frame,
        selection_max_frames,
    );

    match kind {
        ClipboardFileKind::PitchData => {
            paste_clb_pitch_data(state, &path, &window, active_param.as_deref())
        }
        ClipboardFileKind::Project => paste_vsp_project(state, &path),
    }
}

/// 粘贴 .clb 音高线数据到当前选中轨道的 pitch_edit。
/// 若提供了选区窗口，则将剪贴板数据对齐到选区首段起点，
/// 且只写入落在选区内（任一段）的帧 —— 断层保持原值。
fn paste_clb_pitch_data(
    state: &AppState,
    path: &std::path::Path,
    window: &ParamSelectionWindow,
    active_param: Option<&str>,
) -> serde_json::Value {
    let points = match crate::vocalshifter_clipboard::parse(path) {
        Ok(points) => points,
        Err(error) => {
            log::debug!("[vocalshifter_clipboard] {}", error.detail());
            return serde_json::json!({"ok": false, "error": error.code()});
        }
    };

    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());

    let Some(selected_track_id) = tl.selected_track_id.clone() else {
        return serde_json::json!({"ok": false, "error": "no_pitch_line_selected"});
    };

    let Some(root_track_id) = tl.resolve_root_track_id(&selected_track_id) else {
        return serde_json::json!({"ok": false, "error": "no_pitch_line_selected"});
    };

    tl.ensure_params_for_root(&root_track_id);
    let frame_period_ms = tl.frame_period_ms().max(0.1);

    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ParamPaste);

    let param_name = match active_param.unwrap_or("pitch") {
        // 旧版 NSF-HiFiGAN 专有参数名：按共通音量参数处理。
        "hifigan_volume" => "volume",
        other => other,
    };

    // 非 pitch 参数：委托给 vslib 参数粘贴逻辑
    if param_name != "pitch" {
        return paste_clb_vslib_param(
            state,
            &mut tl,
            &root_track_id,
            &points,
            param_name,
            window,
            frame_period_ms,
        );
    }

    let Some(entry) = tl.params_by_root_track.get_mut(&root_track_id) else {
        return serde_json::json!({"ok": false, "error": "params_missing"});
    };

    // 先把剪贴板点映射到时间线帧索引，并按帧去重（同一帧保留最后一个点）。
    let mut frame_points: std::collections::BTreeMap<usize, (bool, f32)> =
        std::collections::BTreeMap::new();

    // 若有选区约束，计算剪贴板数据中最小时间作为偏移基准
    let offset_frames = match window.origin() {
        Some(sel_start) => clipboard_offset_frames(&points, frame_period_ms, sel_start),
        None => 0isize,
    };

    for point in points {
        if !(point.time_sec.is_finite() && point.time_sec >= 0.0) {
            continue;
        }
        let idx_f = (point.time_sec * 1000.0) / frame_period_ms;
        if !(idx_f.is_finite() && idx_f >= 0.0) {
            continue;
        }
        let raw_idx = idx_f.round() as isize;
        let idx = match raw_idx.checked_add(offset_frames).and_then(|i| {
            if i >= 0 {
                Some(i as usize)
            } else {
                None
            }
        }) {
            Some(v) => v,
            None => continue,
        };
        // 超出选区范围的帧不粘贴（多选区：不落在任一段内即跳过 —— 断层保持原值）
        if !window.allows(idx) {
            continue;
        }
        if idx >= entry.pitch_edit.len() {
            continue;
        }

        let v = if point.midi_pitch.is_finite() {
            point.midi_pitch
        } else {
            0.0
        };
        let clamped = if v == 0.0 { 0.0 } else { v.clamp(1.0, 127.0) };
        frame_points.insert(idx, (point.disabled, clamped));
    }

    // 第一步：写入锚点（disabled 点恢复 orig，enabled 点写入 edit）。
    let mut touched = 0usize;
    let mut ordered: Vec<(usize, bool, f32)> = Vec::with_capacity(frame_points.len());
    for (&idx, &(disabled, pitch)) in &frame_points {
        if disabled {
            let orig = entry.pitch_orig.get(idx).copied().unwrap_or(0.0);
            entry.pitch_edit[idx] = orig;
        } else {
            entry.pitch_edit[idx] = pitch;
        }
        ordered.push((idx, disabled, pitch));
        touched += 1;
    }

    // 第二步：对相邻 enabled 锚点之间做线性补帧，避免拉伸区“漏帧→回落 orig”的锯齿。
    let mut filled = 0usize;
    for win in ordered.windows(2) {
        let (idx_a, dis_a, pitch_a) = win[0];
        let (idx_b, dis_b, pitch_b) = win[1];
        if idx_b <= idx_a + 1 {
            continue;
        }
        if dis_a || dis_b {
            continue;
        }
        if !(pitch_a.is_finite() && pitch_a > 0.0 && pitch_b.is_finite() && pitch_b > 0.0) {
            continue;
        }

        let span = (idx_b - idx_a) as f32;
        for idx in (idx_a + 1)..idx_b {
            // 断层内不补帧：跨越选区缺口的插值会把断层填平
            if !window.allows(idx) {
                continue;
            }
            let t = (idx - idx_a) as f32 / span;
            let v = pitch_a + (pitch_b - pitch_a) * t;
            entry.pitch_edit[idx] = v.clamp(1.0, 127.0);
            filled += 1;
        }
    }

    if touched > 0 || filled > 0 {
        entry.pitch_edit_user_modified = true;
    }

    state.audio_engine.update_timeline(tl.clone());

    serde_json::json!({
        "ok": true,
        "updated": touched,
        "filled": filled,
    })
}

/// 粘贴 .clb 非 pitch 参数到当前选中轨道的 extra_curves。
/// volume / pan 是所有算法共通的混音参数，因此任何可用算法都支持；
/// formant_shift_cents 支持 vslib 与 nsf-hifigan；其余曲线仅 vslib 支持。
fn paste_clb_vslib_param(
    state: &AppState,
    tl: &mut crate::state::TimelineState,
    root_track_id: &str,
    points: &[crate::vocalshifter_clipboard::ClipboardPitchPoint],
    param_name: &str,
    window: &ParamSelectionWindow,
    frame_period_ms: f64,
) -> serde_json::Value {
    use crate::state::PitchAnalysisAlgo;

    let track_algo = tl
        .tracks
        .iter()
        .find(|t| t.id == root_track_id)
        .map(|t| &t.pitch_analysis_algo);

    let is_supported = match param_name {
        // 共通音量 / 声像 / 动态在 mix 阶段应用，任何算法（包括 None 的原始音频轨道）都支持。
        "volume" | "pan" | "dyn" => true,
        "formant_shift_cents" => matches!(
            track_algo,
            Some(PitchAnalysisAlgo::VocalShifterVslib) | Some(PitchAnalysisAlgo::NsfHifiganOnnx)
        ),
        _ => matches!(track_algo, Some(PitchAnalysisAlgo::VocalShifterVslib)),
    };

    if !is_supported {
        return serde_json::json!({"ok": false, "error": "param_not_applicable"});
    }

    let entry = match tl.params_by_root_track.get_mut(root_track_id) {
        Some(e) => e,
        None => return serde_json::json!({"ok": false, "error": "params_missing"}),
    };

    let total_frames = entry.pitch_edit.len();

    // 参数默认值（`dyn` 的"无数据"值是沿用原声哨兵，见下方 val 分支）
    let default_val = match param_name {
        "volume" | "dyn" => 1.0f32,
        _ => 0.0f32,
    };

    // 确保 extra_curves 含有该参数曲线
    let curve = entry
        .extra_curves
        .entry(param_name.to_string())
        .or_insert_with(|| vec![default_val; total_frames]);

    if curve.len() < total_frames {
        curve.resize(total_frames, default_val);
    }

    // 帧偏移计算（选区首段起点为基准；无选区约束时即为整体粘贴）
    let offset_frames = match window.origin() {
        Some(sel_start) => clipboard_offset_frames(points, frame_period_ms, sel_start),
        None => 0isize,
    };

    // 映射剪贴板点到帧
    let mut frame_values: std::collections::BTreeMap<usize, f32> =
        std::collections::BTreeMap::new();

    for point in points {
        if !(point.time_sec.is_finite() && point.time_sec >= 0.0) {
            continue;
        }
        let idx_f = (point.time_sec * 1000.0) / frame_period_ms;
        if !(idx_f.is_finite() && idx_f >= 0.0) {
            continue;
        }
        let raw_idx = idx_f.round() as isize;
        let idx = match raw_idx.checked_add(offset_frames).and_then(|i| {
            if i >= 0 {
                Some(i as usize)
            } else {
                None
            }
        }) {
            Some(v) => v,
            None => continue,
        };
        if !window.allows(idx) {
            continue;
        }
        if idx >= total_frames {
            continue;
        }

        let val = match param_name {
            "formant_shift_cents" => {
                // FRM 已经是相对音分偏移，默认值为 0
                // 当点被 disabled 时，不应应用音高/共振峰偏移 -> 跳过
                if point.disabled {
                    continue;
                }
                point.formant_cents as f32
            }
            "volume" => point.volume as f32,
            "pan" => point.pan as f32,
            // VS 的 DYN 是目标电平倍率（1.0 = VS 参考电平）。**已知限制**：
            // VS 剪贴板格式只携带 dynEdit，**不带 dynOrg**（dynOrg 只存在于
            // VS 工程文件的点数据里，见 import/vocalshifter_import.rs），因此
            // 无法在此按 `dynEdit/dynOrg` 增益语义换算到本项目的归一化基线 ——
            // 直写 dyn_edit，粘贴后的响度与 VS 中的响度可能存在参考电平差。
            // 工程级导入路径无此问题（它把 dyn 增益折算进 volume，见
            // import/vocalshifter_import.rs 的 avg_dyn 换算）。
            "dyn" => point.dyn_edit as f32,
            "breathiness" => point.breathiness as f32,
            _ => continue,
        };
        frame_values.insert(idx, val);
    }

    // 写入锚点 + 线性插值填充
    let ordered: Vec<(usize, f32)> = frame_values.iter().map(|(&i, &v)| (i, v)).collect();
    let mut touched = 0usize;
    let mut filled = 0usize;

    for &(idx, val) in &ordered {
        curve[idx] = val;
        touched += 1;
    }

    for win in ordered.windows(2) {
        let (idx_a, val_a) = win[0];
        let (idx_b, val_b) = win[1];
        if idx_b <= idx_a + 1 {
            continue;
        }
        let span = (idx_b - idx_a) as f32;
        for idx in (idx_a + 1)..idx_b {
            // 断层内不补帧：跨越选区缺口的插值会把断层填平
            if !window.allows(idx) {
                continue;
            }
            let t = (idx - idx_a) as f32 / span;
            curve[idx] = val_a + (val_b - val_a) * t;
            filled += 1;
        }
    }

    state.audio_engine.update_timeline(tl.clone());

    serde_json::json!({
        "ok": true,
        "updated": touched,
        "filled": filled,
    })
}

/// 粘贴 .clb.vshp / .clb.vsp 工程文件中被选中的 Item。
fn paste_vsp_project(state: &AppState, path: &std::path::Path) -> serde_json::Value {
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(_) => {
            return serde_json::json!({"ok": false, "error": "clipboard_io_error"});
        }
    };

    let vsp_dir = path.parent().unwrap_or_else(|| std::path::Path::new("."));

    // 从当前 timeline 读取光标位置、选中轨道、轨道顺序
    let (playhead_sec, selected_track_idx, ordered_track_ids, next_track_order) = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());

        // 轨道显示顺序 = Vec 顺序（normalize_track_vec 不变式，DFS）。
        let ordered: Vec<String> = tl.tracks.iter().map(|t| t.id.clone()).collect();

        let sel_idx = tl
            .selected_track_id
            .as_ref()
            .and_then(|sel| ordered.iter().position(|id| id == sel))
            .unwrap_or(0);

        // 自动新建轨道的起始 order：order 允许稀疏，取「单调计数器」与
        // 「现有最大 order + 1」的较大值，保证新建轨道排在显示序列末尾。
        let next_track_order = tl
            .next_track_order
            .max(tl.tracks.iter().map(|t| t.order).max().unwrap_or(0) + 1);

        (tl.playhead_sec, sel_idx, ordered, next_track_order)
    };

    let mut result = match crate::vocalshifter_import::import_vsp_clipboard(
        &data,
        vsp_dir,
        playhead_sec,
        selected_track_idx,
        &ordered_track_ids,
        next_track_order,
    ) {
        Ok(r) => r,
        Err(e) => {
            return serde_json::json!({"ok": false, "error": format!("clipboard_parse_failed: {}", e)});
        }
    };

    // VocalShifter 剪贴板同样不携带声道信息 → 套用导入声道策略。
    // 判定可能解码音频，必须在取 timeline 锁之前完成。REAPER 剪贴板自带
    // CHANMODE 权威字段，不走这里。
    let converted_takes = crate::channel_policy::apply_policy_to_clips(&mut result.timeline.clips);
    if converted_takes > 0 {
        log::info!(
            "[vocalshifter_clipboard] channel policy folded {converted_takes} take(s) to mono"
        );
    }

    // 需要开启 compose_enabled 的轨道
    let tracks_needing_compose: Vec<String> = result
        .timeline
        .params_by_root_track
        .keys()
        .cloned()
        .collect();

    // 逐 take 的指纹 / 头探测是磁盘 IO：在取 timeline 锁**之前**克隆并补齐，
    // 避免持锁做 O(takes) 次 IO、冻结其他命令与 UI 轮询。
    let prepared_clips: Vec<_> = result
        .timeline
        .clips
        .iter()
        .map(|clip| {
            let mut c = clip.clone();
            crate::state::TimelineState::populate_clip_file_metadata(&mut c);
            c
        })
        .collect();

    // 应用到 AppState
    {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportVocalShifter);

        // 导入轨道合并（order 置为"现有根级数量"）+ 重写同级序号
        // （共用入口见 append_imported_tracks）。
        tl.append_imported_tracks(result.timeline.tracks.clone());

        // 合并 clips（文件元数据已在锁外补齐）
        for c in prepared_clips {
            tl.clips.push(c);
        }

        for (track_id, new_params) in &result.timeline.params_by_root_track {
            // 该根轨道的算法（决定参数默认值的解析口径）。
            let merge_kind = tl
                .tracks
                .iter()
                .find(|t| &t.id == track_id)
                .map(|t| crate::state::SynthPipelineKind::from_track_algo(&t.pitch_analysis_algo))
                .unwrap_or(crate::state::SynthPipelineKind::NsfHifiganOnnx);
            if let Some(existing) = tl.params_by_root_track.get_mut(track_id) {
                // 轨道已有用户音高 → 保留用户帧，只接纳新数据落在“尚无编辑”的帧。
                // 直接按帧覆写会把用户在相同时间范围内调好的音高替换成导入值。
                if new_params.pitch_edit_user_modified {
                    let len = existing.pitch_edit.len().max(new_params.pitch_edit.len());
                    if existing.pitch_edit.len() < len {
                        existing.pitch_edit.resize(len, 0.0);
                        existing.pitch_orig.resize(len, 0.0);
                    }
                    for (i, &v) in new_params.pitch_edit.iter().enumerate() {
                        if v <= 0.0 || i >= existing.pitch_edit.len() {
                            continue;
                        }
                        let existing_value = existing.pitch_edit[i];
                        if !(existing_value.is_finite() && existing_value.abs() > 1e-6) {
                            existing.pitch_edit[i] = v;
                        }
                    }
                    existing.pitch_edit_user_modified = true;
                }
                // 合并 extra_curves：按帧覆写非默认值（与 pitch 合并方式一致）
                for (key, new_curve) in &new_params.extra_curves {
                    // 参考值 = 「该帧无数据」的语义值：对 dyn 是沿用原声哨兵，
                    // 而不是描述符默认值 1.0（那会压平电平）。
                    let default_val =
                        crate::renderer::common_params::automation_curve_pad_value(merge_kind, key);
                    let existing_curve = existing
                        .extra_curves
                        .entry(key.clone())
                        .or_insert_with(|| vec![default_val; new_curve.len()]);
                    if existing_curve.len() < new_curve.len() {
                        existing_curve.resize(new_curve.len(), default_val);
                    }
                    for (i, &v) in new_curve.iter().enumerate() {
                        if (v - default_val).abs() > 1e-6 && i < existing_curve.len() {
                            existing_curve[i] = v;
                        }
                    }
                }
                // 合并 extra_params（覆盖已有值）
                for (key, &val) in &new_params.extra_params {
                    existing.extra_params.insert(key.clone(), val);
                }
            } else {
                tl.params_by_root_track
                    .insert(track_id.clone(), new_params.clone());
            }
        }

        // 为含音高数据的轨道开启 compose_enabled
        for track in &mut tl.tracks {
            if tracks_needing_compose.contains(&track.id) && !track.compose_enabled {
                track.compose_enabled = true;
            }
        }

        let max_end = tl
            .clips
            .iter()
            .map(|c| c.start_sec + c.length_sec)
            .fold(tl.project_sec, f64::max);
        tl.project_sec = max_end;

        state.audio_engine.update_timeline(tl.clone());

        // 为导入的 MIDI 音高参考块触发 pitch 分析
        let midi_root_tracks: Vec<String> = tl
            .clips
            .iter()
            .filter(|c| c.has_pitch_source())
            .filter_map(|c| tl.resolve_root_track_id(&c.track_id))
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .collect();
        drop(tl);
        for root_id in &midi_root_tracks {
            pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, root_id);
        }
    }

    let payload = get_timeline_state_from_ref(state);
    let mut json = serde_json::to_value(&payload).unwrap_or_default();

    // 粘贴需求 3/4：与 REAPER 剪贴板粘贴一致，前端依据 created_clip_ids
    // 完成选区整体替换与播放光标定位。导入产生的 Clip/轨道 id 全部为新生成。
    json["created_clip_ids"] = serde_json::json!(result
        .timeline
        .clips
        .iter()
        .map(|clip| clip.id.clone())
        .collect::<Vec<_>>());
    json["created_track_ids"] = serde_json::json!(result
        .timeline
        .tracks
        .iter()
        .map(|track| track.id.clone())
        .collect::<Vec<_>>());

    if !result.skipped_files.is_empty() {
        json["skipped_files"] = serde_json::json!(result.skipped_files);
    }

    json
}
