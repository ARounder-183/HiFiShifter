// VocalShifter 工程导入命令
//
// 提供两个 Tauri 命令：
// - open_vocalshifter_dialog: 打开文件选择对话框
// - import_vocalshifter_project: 解析并导入 .vshp/.vsp 工程

use crate::pitch_analysis;
use crate::state::AppState;
use crate::vocalshifter_import;
use std::path::Path;
use tauri::Window;

use super::core::get_timeline_state_from_ref;

fn update_window_title(window: &Window, name: &str, dirty: bool) {
    let suffix = if dirty { "*" } else { "" };
    let title = format!("HiFiShifter - {}{}", name, suffix);
    let _ = window.set_title(&title);
}

/// 弹出文件选择对话框，选择 .vshp / .vsp 文件。
pub(super) fn open_vocalshifter_dialog(app: &tauri::AppHandle) -> serde_json::Value {
    let picked = {
        // 等用户选文件不算主线程被占：把这段从慢命令计时里扣掉（见 ExternalWaitScope）。
        let _wait = crate::diagnostics::main_thread_beat::ExternalWaitScope::enter();
        crate::platform::dialog::FileDialog::new()
            .add_filter("VocalShifter Project", &["vshp", "vsp"])
            .set_import_target(crate::platform::paths::ImportTarget::Document)
            .pick_file(app)
    };

    match picked {
        None => serde_json::json!({"ok": true, "canceled": true}),
        Some(path) => {
            serde_json::json!({"ok": true, "canceled": false, "path": path.display().to_string()})
        }
    }
}

/// 解析 VocalShifter 工程并导入到 HiFiShifter。
///
/// 返回 JSON 对象，包含 timeline 数据。失败时 `ok=false` 并附带 `error` 字段。
/// 若有跳过的文件，附带 `skipped_files` 数组。
pub(super) fn import_vocalshifter_project(
    state: &AppState,
    window: &Window,
    vsp_path: String,
) -> serde_json::Value {
    let path = Path::new(&vsp_path);

    // 读取文件
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(_e) => {
            let mut payload = get_timeline_state_from_ref(state);
            payload.ok = false;
            let mut json = serde_json::to_value(&payload).unwrap_or_default();
            json["ok"] = serde_json::json!(false);
            json["error"] = serde_json::json!("import_read_failed");
            return json;
        }
    };

    // 获取 .vshp/.vsp 所在目录，用于解析相对路径
    let vsp_dir = path.parent().unwrap_or_else(|| Path::new("."));

    // 解析并转换
    let mut result = match vocalshifter_import::import_vsp(&data, vsp_dir) {
        Ok(r) => r,
        Err(_e) => {
            let mut payload = get_timeline_state_from_ref(state);
            payload.ok = false;
            let mut json = serde_json::to_value(&payload).unwrap_or_default();
            json["ok"] = serde_json::json!(false);
            json["error"] = serde_json::json!("import_parse_failed");
            return json;
        }
    };

    // VocalShifter 格式**不携带声道信息**，因此这里套用导入声道策略（把
    // "假立体声"折叠为单声道，使渲染退回单声道路径）。
    //
    // 判定可能解码音频，必须在取 timeline 锁之前完成 —— 该锁是所有命令与
    // UI 轮询的串行点。REAPER 导入自带 CHANMODE 权威字段，**不走这里**。
    let converted_takes = crate::channel_policy::apply_policy_to_clips(&mut result.timeline.clips);
    if converted_takes > 0 {
        log::info!("[import_vocalshifter] channel policy folded {converted_takes} take(s) to mono");
    }

    // 逐 take 的指纹 / 头探测是磁盘 IO：在取 timeline 锁**之前**完成，
    // 避免导入时持锁做 O(takes) 次 IO、冻结其他命令与 UI 轮询。
    for clip in &mut result.timeline.clips {
        crate::state::TimelineState::populate_clip_file_metadata(clip);
    }

    // 应用到 AppState —— 合并到现有工程（不替换）
    {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportVocalShifter);

        // 应用工程 BPM（如果现有工程为空或导入文件自带 BPM 非默认值则采用）
        // 与 Tempo Map 规范化一致：钳制到 10-960。
        if result.timeline.bpm != 120.0 || tl.tracks.is_empty() {
            tl.bpm = result.timeline.bpm.clamp(10.0, 960.0);
            // Tempo Map 存在时，工程 BPM 与 0 位置点保持一致。
            if let Some(points) = tl.tempo_map.as_mut() {
                if let Some(first) = points.first_mut() {
                    first.bpm = result.timeline.bpm.clamp(10.0, 960.0);
                }
            }
        }

        // 合并轨道（排在现有轨道之后）+ 重写同级序号（共用入口见
        // append_imported_tracks）。
        tl.append_imported_tracks(result.timeline.tracks);

        // 合并 clips（文件元数据已在锁外补齐）
        for clip in result.timeline.clips {
            tl.clips.push(clip);
        }

        // 合并 pitch params
        for (track_id, params) in result.timeline.params_by_root_track {
            tl.params_by_root_track.insert(track_id, params);
        }

        // 更新工程时长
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

    // 更新工程元信息
    {
        let p = &mut *state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.beats_per_bar = result.beats_per_bar.clamp(1, 32);
        update_window_title(window, &p.name, p.dirty);
    }

    let payload = get_timeline_state_from_ref(state);
    let mut json = serde_json::to_value(&payload).unwrap_or_default();

    if !result.skipped_files.is_empty() {
        json["skipped_files"] = serde_json::json!(result.skipped_files);
    }

    json
}
