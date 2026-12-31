// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/notebook.rs。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State};

/// 写入一条记事本附件（图片或剪贴板载荷的字节）。
#[tauri::command(rename_all = "camelCase")]
pub fn notebook_put_asset(
    state: State<'_, AppState>,
    asset_id: String,
    kind: String,
    ext: String,
    mime: Option<String>,
    data_base64: String,
    meta: Option<serde_json::Value>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "notebook_put_asset",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_put_asset" }),
            || notebook::put_asset(state, asset_id, kind, ext, mime, data_base64, meta),
        )
    }
}

/// 读回一条附件的字节（图片渲染走这条）。
#[tauri::command(rename_all = "camelCase")]
pub fn notebook_read_asset(state: State<'_, AppState>, asset_id: String) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "notebook_read_asset",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_read_asset" }),
            || notebook::read_asset(state, asset_id),
        )
    }
}

/// 列出全部附件（附件管理器用）。
#[tauri::command(rename_all = "camelCase")]
pub fn notebook_list_assets(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "notebook_list_assets",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_list_assets" }),
            || notebook::list_assets(state),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn notebook_remove_asset(state: State<'_, AppState>, asset_id: String) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "notebook_remove_asset",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_remove_asset" }),
            || notebook::remove_asset(state, asset_id),
        )
    }
}

/// 按正文引用清理孤儿附件（保存前调用）。
#[tauri::command(rename_all = "camelCase")]
pub fn notebook_prune_assets(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "notebook_prune_assets",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_prune_assets" }),
            || notebook::prune_assets(state),
        )
    }
}

/// 把图片文件读成 base64（拖入的图片走这条）。
#[tauri::command(rename_all = "camelCase")]
pub async fn notebook_read_file_base64(path: String, max_bytes: Option<u64>) -> serde_json::Value {
    // 文件读取 + base64 编码可达数十 MB：放阻塞线程池执行，避免同步命令
    // 在主线程上冻结前端（与 import_audio_item 同模式）。
    tauri::async_runtime::spawn_blocking(move || notebook::read_file_base64(path, max_bytes))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "error": format!("notebook_read_task_failed: {error}")
            })
        })
}

/// 读出系统剪贴板里的 HiFiShifter 载荷（时间轴片段 / 参数线），供暂存。
#[tauri::command(rename_all = "camelCase")]
pub fn notebook_read_clipboard_payload() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "notebook_read_clipboard_payload",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_read_clipboard_payload" }),
            notebook::read_clipboard_payload,
        )
    }
}

/// 把暂存的载荷字节原样写回系统剪贴板。
#[tauri::command(rename_all = "camelCase")]
pub fn notebook_write_clipboard_payload(
    payload_base64: String,
    text_summary: Option<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "notebook_write_clipboard_payload",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_write_clipboard_payload" }),
            || notebook::write_clipboard_payload(payload_base64, text_summary),
        )
    }
}

/// 读系统剪贴板里的位图（截图粘贴的兜底路径）。
#[tauri::command(rename_all = "camelCase")]
pub fn notebook_read_clipboard_image() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "notebook_read_clipboard_image",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_read_clipboard_image" }),
            notebook::read_clipboard_image,
        )
    }
}

/// 关闭记事本编辑的撤销合并窗口（切模式 / 失焦 / 关面板 / 保存前调用）。
#[tauri::command(rename_all = "camelCase")]
pub fn seal_project_notes_history(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "seal_project_notes_history",
            serde_json::json!({ "ok": false, "error": "panic in command: seal_project_notes_history" }),
            || notebook::seal_notes_history(state),
        )
    }
}

/// 导出记事本正文（.md / .html）：图片以 data URI 内嵌，产物自包含。
#[tauri::command(rename_all = "camelCase")]
pub async fn notebook_export_document(
    app: tauri::AppHandle,
    suggested_name: String,
    extension: String,
    content: String,
) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        common::guard_command(
            "notebook_export_document",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_export_document" }),
            || notebook::export_document(&app, state, suggested_name, extension, content),
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("notebook_export_document task failed: {error}") })
    })
}

/// 把一条附件另存为独立文件。
#[tauri::command(rename_all = "camelCase")]
pub async fn notebook_save_asset_as(
    app: tauri::AppHandle,
    asset_id: String,
    suggested_name: Option<String>,
) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        common::guard_command(
            "notebook_save_asset_as",
            serde_json::json!({ "ok": false, "error": "panic in command: notebook_save_asset_as" }),
            || notebook::save_asset_as(&app, state, asset_id, suggested_name),
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("notebook_save_asset_as task failed: {error}") })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_auto_backup_settings(state: State<'_, AppState>) -> crate::config::AutoBackupSettings {
    common::guarded("get_auto_backup_settings", || {
        project::get_auto_backup_settings(state)
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn save_auto_backup_settings(
    state: State<'_, AppState>,
    settings: crate::config::AutoBackupSettings,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "save_auto_backup_settings",
            serde_json::json!({ "ok": false, "error": "panic in command: save_auto_backup_settings" }),
            || project::save_auto_backup_settings(state, settings),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn run_timed_auto_backup(
    app: tauri::AppHandle,
    path_template: String,
) -> serde_json::Value {
    // 【为什么必须异步 + 阻塞池】定时自动备份 = 整个 TimelineState 的深拷贝 +
    // 全量 msgpack/JSON 序列化 + fsync 落盘（大工程含 base64 笔记附件）。
    // 同步命令在 WebView IPC 线程内联执行，这是**周期性**触发的：大工程每次
    // 定时备份都会把窗口与全部 IPC 卡住一小段。与 save_project 同一设计约定；
    // 任务 panic 由 spawn_blocking 汇聚为 JoinError，等价旧 guard_command 语义。
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        project::run_timed_auto_backup(state, path_template)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => serde_json::json!({
            "ok": false,
            "error": format!("Failed to join auto backup task: {error}"),
        }),
    }
}
