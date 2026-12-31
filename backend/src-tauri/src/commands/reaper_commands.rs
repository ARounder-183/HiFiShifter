// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/reaper.rs。
use super::*;
use crate::state::AppState;
use tauri::{State, Window};

#[tauri::command(rename_all = "camelCase")]
pub async fn open_reaper_dialog(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "open_reaper_dialog",
            serde_json::json!({ "ok": false, "error": "panic in command: open_reaper_dialog" }),
            || reaper::open_reaper_dialog(&app),
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("open_reaper_dialog task failed: {error}") })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn import_reaper_project(
    state: State<'_, AppState>,
    window: Window,
    rpp_path: String,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "import_reaper_project",
            serde_json::json!({ "ok": false, "error": "panic in command: import_reaper_project" }),
            || reaper::import_reaper_project(state.inner(), &window, rpp_path),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn paste_reaper_clipboard(
    state: State<'_, AppState>,
    selection_start_frame: Option<usize>,
    selection_max_frames: Option<usize>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "paste_reaper_clipboard",
            serde_json::json!({ "ok": false, "error": "panic in command: paste_reaper_clipboard" }),
            || {
                reaper_clipboard::paste_reaper_clipboard(
                    state.inner(),
                    selection_start_frame,
                    selection_max_frames,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn has_reaper_clipboard() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "has_reaper_clipboard",
            serde_json::json!({ "ok": false, "error": "panic in command: has_reaper_clipboard" }),
            || {
                serde_json::json!({
                    "ok": true,
                    "available": reaper_clipboard::has_reaper_clipboard(),
                })
            },
        )
    }
}
