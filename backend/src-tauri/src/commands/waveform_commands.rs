// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/waveform.rs。
//
// 波形命令涉及重计算（mixdown 渲染 / 音频解码 + 峰值统计）。
// 同步命令会在主线程上执行并阻塞整个 UI（窗口事件 + 其余 IPC），
// 因此这里一律改为 async + spawn_blocking，把重活卸载到阻塞线程池，
// 前端在分析期间保持可交互。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State};

#[tauri::command(rename_all = "camelCase")]
pub async fn get_root_mix_waveform_peaks_segment(
    app: tauri::AppHandle,
    track_id: String,
    start_sec: f64,
    duration_sec: f64,
    columns: usize,
) -> waveform::WaveformPeaksSegmentPayload {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        waveform::get_root_mix_waveform_peaks_segment(
            state,
            track_id,
            start_sec,
            duration_sec,
            columns,
        )
    })
    .await
    {
        Ok(result) => result,
        Err(join_error) => {
            // 任务 panic 被吞成空 payload 时必须留痕，否则诊断"为什么整段波形
            // 是空的"没有任何线索（同批其它命令都是这个口径）。
            log::error!("get_root_mix_waveform_peaks_segment join failed: {join_error}");
            waveform::WaveformPeaksSegmentPayload {
                ok: false,
                min: vec![],
                max: vec![],
            }
        }
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn get_track_mix_waveform_peaks_segment(
    app: tauri::AppHandle,
    track_id: String,
    start_sec: f64,
    duration_sec: f64,
    columns: usize,
) -> waveform::WaveformPeaksSegmentPayload {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        waveform::get_track_mix_waveform_peaks_segment(
            state,
            track_id,
            start_sec,
            duration_sec,
            columns,
        )
    })
    .await
    {
        Ok(result) => result,
        Err(join_error) => {
            log::error!("get_track_mix_waveform_peaks_segment join failed: {join_error}");
            waveform::WaveformPeaksSegmentPayload {
                ok: false,
                min: vec![],
                max: vec![],
            }
        }
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn clear_waveform_cache(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "clear_waveform_cache",
            serde_json::json!({ "ok": false, "error": "panic in command: clear_waveform_cache" }),
            || waveform::clear_waveform_cache(state),
        )
    }
}

// ── 波形 v2：二进制 mipmap ─────────────────────────────────────────────

#[tauri::command(rename_all = "camelCase")]
pub async fn get_waveform_mipmap_binary(
    app: tauri::AppHandle,
    source_path: String,
    level: u8,
) -> String {
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        waveform::get_waveform_mipmap_binary(state, source_path, level)
    })
    .await
    .unwrap_or_else(|join_error| {
        log::error!("get_waveform_mipmap_binary join failed: {join_error}");
        String::new()
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn preload_waveform_mipmap(
    app: tauri::AppHandle,
    source_path: String,
) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        waveform::preload_waveform_mipmap(state, source_path)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => serde_json::json!({ "ok": false, "error": error.to_string() }),
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn batch_get_waveform_mipmap(
    app: tauri::AppHandle,
    source_paths: Vec<String>,
    levels: Option<Vec<u8>>,
) -> std::collections::HashMap<String, [String; 3]> {
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        waveform::batch_get_waveform_mipmap(state, source_paths, levels)
    })
    .await
    .unwrap_or_else(|join_error| {
        log::error!("batch_get_waveform_mipmap join failed: {join_error}");
        std::collections::HashMap::new()
    })
}
