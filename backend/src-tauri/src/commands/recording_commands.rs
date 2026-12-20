// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/recording.rs。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State, Window};

#[tauri::command(rename_all = "camelCase")]
pub fn get_recording_settings(state: State<'_, AppState>) -> crate::config::RecordingSettings {
    common::guarded("get_recording_settings", || {
        recording::get_recording_settings(state)
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn save_recording_settings(
    state: State<'_, AppState>,
    settings: crate::config::RecordingSettings,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "save_recording_settings",
            serde_json::json!({ "ok": false, "error": "panic in command: save_recording_settings" }),
            || recording::save_recording_settings(state, settings),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_recording_devices() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_recording_devices",
            serde_json::json!({ "ok": false, "error": "panic in command: get_recording_devices" }),
            recording::get_recording_devices,
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_recording_apps() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_recording_apps",
            serde_json::json!({ "ok": false, "error": "panic in command: get_recording_apps" }),
            recording::get_recording_apps,
        )
    }
}

/// 启动录音。`recording::start` 会等待捕获流就绪（`recv_timeout` 兜底 8s），
/// 慢设备上同步命令会把 UI 主线程整段冻住 —— 放阻塞线程池，用户等待期间
/// 界面/其余 IPC 继续响应。`recording_starting` 的 CAS 互斥已保证并发安全。
#[tauri::command(rename_all = "camelCase")]
pub async fn start_recording(app: tauri::AppHandle, start_sec: f64) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        recording::start_recording(state, start_sec)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => serde_json::json!({
            "ok": false,
            "error": format!("Failed to join recording-start task: {error}"),
        }),
    }
}

/// 停止录音：join 捕获线程与写盘线程，随后智能声道策略还会**解码整段录音**做
/// 判定 —— 长录音停止时是数百 ms~秒级的阻塞工作，同样必须在阻塞线程池执行。
#[tauri::command(rename_all = "camelCase")]
pub async fn stop_recording(app: tauri::AppHandle) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        recording::stop_recording(state)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => serde_json::json!({
            "ok": false,
            "error": format!("Failed to join recording-stop task: {error}"),
        }),
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_recording_state(state: State<'_, AppState>) -> crate::recording::RecordingStatePayload {
    common::guarded("get_recording_state", || {
        recording::get_recording_state(state)
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_project_base_scale(state: State<'_, AppState>, base_scale: String) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_project_base_scale",
            serde_json::json!({ "ok": false, "error": "panic in command: set_project_base_scale" }),
            || project::set_project_base_scale(state, base_scale),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_project_custom_scale(
    state: State<'_, AppState>,
    custom_scale: crate::project::CustomScale,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_project_custom_scale",
            serde_json::json!({ "ok": false, "error": "panic in command: set_project_custom_scale" }),
            || project::set_project_custom_scale(state, custom_scale),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_project_timeline_settings(
    state: State<'_, AppState>,
    beats_per_bar: u32,
    time_signature_denominator: u32,
    grid_size: String,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_project_timeline_settings",
            serde_json::json!({ "ok": false, "error": "panic in command: set_project_timeline_settings" }),
            || {
                project::set_project_timeline_settings(
                    state,
                    beats_per_bar,
                    time_signature_denominator,
                    grid_size,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn import_project_dialog(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "import_project_dialog",
            serde_json::json!({ "ok": false, "error": "panic in command: import_project_dialog" }),
            || project_import::import_project_dialog(&app),
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("import_project_dialog task failed: {error}") })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn import_project(
    app: tauri::AppHandle,
    window: Window,
    project_path: String,
    place_at_playhead: Option<bool>,
    import_tempo_map: Option<bool>,
) -> serde_json::Value {
    // 【为什么必须异步 + 阻塞池】与 open_project 同类：读入并解析整个工程文件、
    // 每个 take 的源文件存在性检查、新 clip 的文件元数据回填（exists/metadata/
    // 指纹/头探测）—— 网络盘上可能极慢。同步命令在 WebView IPC 线程内联执行，
    // 会冻结窗口与其余 IPC。任务 panic 由 spawn_blocking 汇聚为 JoinError，
    // 等价旧 guard_command 的遏制语义。
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        project_import::import_project(
            state,
            window,
            project_path,
            place_at_playhead,
            import_tempo_map,
            hifishifter_kernel::state::HistorySource::Human,
            None,
        )
    })
    .await
    {
        Ok(result) => result,
        Err(_) => serde_json::json!({ "ok": false, "error": "panic in command: import_project" }),
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_project_stretch_settings(
    state: State<'_, AppState>,
    stretch_algorithm_override: Option<crate::time_stretch::UserStretchAlgorithm>,
    hifigan_mel_stretch_override: Option<bool>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_project_stretch_settings",
            serde_json::json!({ "ok": false, "error": "panic in command: set_project_stretch_settings" }),
            || {
                project::set_project_stretch_settings(
                    state,
                    stretch_algorithm_override,
                    hifigan_mel_stretch_override,
                )
            },
        )
    }
}
