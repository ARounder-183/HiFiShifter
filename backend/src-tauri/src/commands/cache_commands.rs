// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/cache.rs。
use super::*;
use crate::state::AppState;
use tauri::Manager;

/// 渲染缓存统计（占用 / 条目 / 会话命中率）。
///
/// 需要扫描缓存目录并读取文件头，放到阻塞线程池执行，避免冻结 UI 主线程。
#[tauri::command(rename_all = "camelCase")]
pub async fn get_render_cache_stats() -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(cache::get_render_cache_stats).await {
        Ok(value) => value,
        Err(e) => serde_json::json!({ "ok": false, "error": format!("{e}") }),
    }
}

/// 清理渲染缓存（`scope`：all / currentProject / olderThan / otherSampleRates）。
#[tauri::command(rename_all = "camelCase")]
pub async fn clear_render_cache(
    app: tauri::AppHandle,
    scope: String,
    days: Option<u32>,
) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<AppState>();
        cache::clear_render_cache(state, scope, days)
    })
    .await
    {
        Ok(Ok(value)) => value,
        Ok(Err(e)) => serde_json::json!({ "ok": false, "error": e }),
        Err(e) => serde_json::json!({ "ok": false, "error": format!("{e}") }),
    }
}

/// 在系统文件管理器中打开渲染缓存目录。
#[tauri::command(rename_all = "camelCase")]
pub fn open_render_cache_dir(app: tauri::AppHandle) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "open_render_cache_dir",
            serde_json::json!({ "ok": false, "error": "panic in command: open_render_cache_dir" }),
            || cache::open_render_cache_dir(app),
        )
    }
}

/// 在系统文件管理器中定位导出音频的产物（选中所有已渲染文件；无文件时打开目标文件夹）。
#[tauri::command(rename_all = "camelCase")]
pub fn reveal_export_paths(app: tauri::AppHandle, paths: Vec<String>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "reveal_export_paths",
            serde_json::json!({ "ok": false, "error": "panic in command: reveal_export_paths" }),
            || cache::reveal_export_paths(app, paths),
        )
    }
}
