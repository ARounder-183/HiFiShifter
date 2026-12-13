// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/diagnostics.rs。
//
// 诊断包导出涉及日志读取、zip 压缩与推理基准测试（可能数十秒），
// 放到阻塞线程池执行；输出路径选择对话框单独走同步命令（主线程）。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State};

#[tauri::command(rename_all = "camelCase")]
pub fn open_log_folder(app: tauri::AppHandle) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "open_log_folder",
            serde_json::json!({ "ok": false, "error": "panic in command: open_log_folder" }),
            || diagnostics::open_log_folder(app),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn pick_diagnostics_output_path(
    app: tauri::AppHandle,
    dialog_title: Option<String>,
) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "pick_diagnostics_output_path",
            serde_json::json!({ "ok": false, "error": "panic in command: pick_diagnostics_output_path" }),
            || diagnostics::pick_diagnostics_output_path(&app, dialog_title),
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("pick_diagnostics_output_path task failed: {error}") })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn export_diagnostics(
    app: tauri::AppHandle,
    output_path: String,
    frontend_settings: Option<serde_json::Value>,
) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        diagnostics::export_diagnostics(state, output_path, frontend_settings)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => serde_json::json!({
            "ok": false,
            "error": format!("Failed to join export task: {error}"),
        }),
    }
}

/// 视图 → 布局 → 「导出布局...」：原生保存对话框 + 后端写文件（WebView 内
/// 的 `<a download>` 被拦截，见 `commands/json_export.rs` 的模块说明）。
#[tauri::command(rename_all = "camelCase")]
pub async fn export_layout_json(app: tauri::AppHandle, json: String) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "export_layout_json",
            serde_json::json!({ "ok": false, "error": "panic in command: export_layout_json" }),
            || {
                json_export::export_json_file(
                    &app,
                    json,
                    "hifishifter-layout.json",
                    "Export layout",
                    "layout",
                )
            },
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("export_layout_json task failed: {error}") })
    })
}

/// 视图 → 外观设置 → 「导出」：把当前外观主题存成 JSON。
///
/// 与布局导出共用一个实现 —— 外观这条路径此前用的是浏览器下载，因此**完全不起作用**
/// （wry 拦截 `<a download>`）。默认文件名由前端给（主题名是用户起的，含非 ASCII）。
#[tauri::command(rename_all = "camelCase")]
pub async fn export_theme_json(
    app: tauri::AppHandle,
    json: String,
    default_file_name: String,
) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "export_theme_json",
            serde_json::json!({ "ok": false, "error": "panic in command: export_theme_json" }),
            || {
                let file_name = if default_file_name.trim().is_empty() {
                    "hifishifter-theme.json".to_string()
                } else {
                    default_file_name
                };
                json_export::export_json_file(&app, json, &file_name, "Export theme", "theme")
            },
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("export_theme_json task failed: {error}") })
    })
}

/// 前端把 invoke 失败 / 全局异常回传到后端统一日志（fire-and-forget）。
/// 颤音预设管理器 → 「导出...」：把当前预设存成 JSON。
///
/// 与布局 / 主题导出共用 `json_export::export_json_file` —— 命令名是 invoke 的
/// 稳定契约，因此**每处一个命令**（标题与日志前缀随业务变化），实现只有一份。
#[tauri::command(rename_all = "camelCase")]
pub async fn export_vibrato_presets_json(
    app: tauri::AppHandle,
    json: String,
    default_file_name: String,
) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "export_vibrato_presets_json",
            serde_json::json!({ "ok": false, "error": "panic in command: export_vibrato_presets_json" }),
            || {
                let file_name = if default_file_name.trim().is_empty() {
                    "hifishifter-vibrato-preset.json".to_string()
                } else {
                    default_file_name
                };
                json_export::export_json_file(
                    &app,
                    json,
                    &file_name,
                    "Export vibrato preset",
                    "vibrato_presets",
                )
            },
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("export_vibrato_presets_json task failed: {error}") })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn log_frontend_error(
    message: String,
    detail: Option<String>,
    level: Option<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "log_frontend_error",
            serde_json::json!({ "ok": false, "error": "panic in command: log_frontend_error" }),
            || diagnostics::log_frontend_error(message, detail, level),
        )
    }
}
