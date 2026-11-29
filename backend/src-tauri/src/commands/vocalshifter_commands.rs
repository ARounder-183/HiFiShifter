// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/vocalshifter.rs。
use super::*;
use crate::state::AppState;
use tauri::{State, Window};

#[tauri::command(rename_all = "camelCase")]
pub async fn open_vocalshifter_dialog(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "open_vocalshifter_dialog",
            serde_json::json!({ "ok": false, "error": "panic in command: open_vocalshifter_dialog" }),
            || vocalshifter::open_vocalshifter_dialog(&app),
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("open_vocalshifter_dialog task failed: {error}") })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn import_vocalshifter_project(
    state: State<'_, AppState>,
    window: Window,
    vsp_path: String,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "import_vocalshifter_project",
            serde_json::json!({ "ok": false, "error": "panic in command: import_vocalshifter_project" }),
            || vocalshifter::import_vocalshifter_project(state.inner(), &window, vsp_path),
        )
    }
}

/// 粘贴 VocalShifter 剪贴板。
///
/// 参数编辑器的多选区经 `selectionRanges` 传入（每段 startFrame/frameCount）：
/// 数据对齐到**首段起点**，且只写入落在任一段内的帧 —— 断层保持原值。
/// 旧的单窗口参数保留兼容（等价于一个选区段）。
#[tauri::command(rename_all = "camelCase")]
pub fn paste_vocalshifter_clipboard(
    state: State<'_, AppState>,
    selection_ranges: Option<Vec<param_selection_window::SelectionFrameRange>>,
    selection_start_frame: Option<usize>,
    selection_max_frames: Option<usize>,
    active_param: Option<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "paste_vocalshifter_clipboard",
            serde_json::json!({ "ok": false, "error": "panic in command: paste_vocalshifter_clipboard" }),
            || {
                vocalshifter_clipboard::paste_vocalshifter_clipboard(
                    state.inner(),
                    selection_ranges,
                    selection_start_frame,
                    selection_max_frames,
                    active_param,
                )
            },
        )
    }
}
