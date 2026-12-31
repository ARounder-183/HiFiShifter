// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/timeline_clipboard.rs。
use super::*;
use crate::state::AppState;
use tauri::State;

#[tauri::command(rename_all = "camelCase")]
pub fn copy_timeline_clips(state: State<'_, AppState>, clip_ids: Vec<String>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "copy_timeline_clips",
            serde_json::json!({ "ok": false, "error": "panic in command: copy_timeline_clips" }),
            || timeline_clipboard::copy_timeline_clips(&state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn copy_timeline_tracks(
    state: State<'_, AppState>,
    track_ids: Vec<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "copy_timeline_tracks",
            serde_json::json!({ "ok": false, "error": "panic in command: copy_timeline_tracks" }),
            || timeline_clipboard::copy_timeline_tracks(&state, track_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn paste_timeline_clipboard(
    state: State<'_, AppState>,
    mode: Option<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "paste_timeline_clipboard",
            serde_json::json!({ "ok": false, "error": "panic in command: paste_timeline_clipboard" }),
            || timeline_clipboard::paste_timeline_clipboard(&state, mode),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn has_timeline_clipboard() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "has_timeline_clipboard",
            serde_json::json!({ "ok": false, "error": "panic in command: has_timeline_clipboard" }),
            timeline_clipboard::has_timeline_clipboard,
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn clipboard_kind() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "clipboard_kind",
            serde_json::json!({ "ok": false, "error": "panic in command: clipboard_kind" }),
            timeline_clipboard::clipboard_kind,
        )
    }
}

// 通用剪贴板命令住在 commands/clipboard.rs；注册走完整模块路径，
// 与 project_save_commands 同一形态（见 lib.rs 的 generate_handler!）。
#[tauri::command(rename_all = "camelCase")]
pub fn set_timeline_tempo_map(
    state: State<'_, AppState>,
    tempo_map: Option<Vec<crate::models::TempoPointPayload>>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_timeline_tempo_map",
            common::timeline_error_payload("panic in command: set_timeline_tempo_map"),
            || timeline::set_timeline_tempo_map(state, tempo_map),
        )
    }
}
