// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/project.rs。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State, Window};

#[tauri::command(rename_all = "camelCase")]
pub fn close_window(window: Window) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "close_window",
            serde_json::json!({ "ok": false, "error": "panic in command: close_window" }),
            || project::close_window(window),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_project_meta(state: State<'_, AppState>) -> crate::models::ProjectMetaPayload {
    common::guarded("get_project_meta", || project::get_project_meta(state))
}

#[tauri::command(rename_all = "camelCase")]
pub fn new_project(
    state: State<'_, AppState>,
    window: Window,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "new_project",
            common::timeline_error_payload("panic in command: new_project"),
            || project::new_project(state, window),
        )
    }
}

// 长注释：系统文件对话框是阻塞调用，同步命令会让 WebView 的 IPC 线程在模态期间
// 完全停摆 —— 桌面上的症状是"弹着对话框，进度条与状态栏都不再刷新"，移动端则是
// 直接死锁。panic 守卫搬进阻塞任务内部，语义不变（panic 仍被拦成失败值）。
#[tauri::command(rename_all = "camelCase")]
pub async fn open_project_dialog(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "open_project_dialog",
            serde_json::json!({ "ok": false, "error": "panic in command: open_project_dialog" }),
            || project::open_project_dialog(&app),
        )
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("open_project_dialog task failed: {error}") })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn open_project(
    app: tauri::AppHandle,
    window: Window,
    project_path: String,
    force: Option<bool>,
) -> crate::models::OpenProjectPayload {
    // 打开工程要读整个工程文件 + 完整解析 + 逐 take 指纹/头探测 + 历史记录
    // 回填（可能数十 MB / 长撤销栈）：同步命令在主线程执行会冻结 UI，
    // 卸载到阻塞线程池（与 save_project_to_path 对称）。
    let fallback_app = app.clone();
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        project::open_project(state, window, project_path, force)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => {
            // 阻塞任务 panic：沿用既有失败语义（返回**当前**时间线 + 错误），
            // 让前端保留现有工程而不是清空。
            let state: State<'_, AppState> = fallback_app.state();
            let mut timeline = core::get_timeline_state(state);
            timeline.ok = false;
            crate::models::OpenProjectPayload {
                timeline,
                error: Some(format!("open project task failed: {error}")),
                project_version_too_new: None,
                project_file_version: None,
                current_project_file_version: None,
            }
        }
    }
}

/// 写入记事本内容并登记为一步可撤销操作（连续写入在后端按历史结构合并）。
#[tauri::command(rename_all = "camelCase")]
pub fn set_project_notes(state: State<'_, AppState>, notes_markdown: String) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_project_notes",
            serde_json::json!({ "ok": false, "error": "panic in command: set_project_notes" }),
            || project::set_project_notes(state, notes_markdown),
        )
    }
}

/// 普通保存（Ctrl+S / 菜单）。无路径时回落到「另存为」对话框。
///
/// 【为什么必须异步 + 阻塞池】普通保存不只是 JSON 落盘：无路径分支会弹
/// rfd 对话框，「另存为 .zip」会把全部引用媒体逐一压缩复制（可能数 GB）。
/// 同步命令在 WebView IPC 线程（Windows 上即 UI 主线程）内联执行，大工程
/// 保存期间窗口与其余 IPC 全部停摆 —— 与下方 `save_project_to_path` 的
/// 设计约定直接矛盾。任务 panic 由 spawn_blocking 汇聚为 JoinError，
/// 等价于旧 `guard_command` 的遏制语义。
#[tauri::command(rename_all = "camelCase")]
pub async fn save_project(
    app: tauri::AppHandle,
    window: Window,
    notes_markdown: Option<String>,
) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        project::save_project(&app, state, window, notes_markdown)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => serde_json::json!({
            "ok": false,
            "error": format!("Failed to join save task: {error}"),
        }),
    }
}

/// 列出工程库（移动端「打开工程」的入口）。
///
/// 【为什么不需要 spawn_blocking】它只读目录元数据，不解析工程内容 —— 20 个
/// 工程的列表在毫秒级返回（见 `project_library_entries` 的说明）。
/// 【为什么包守卫】同步命令在 WebView IPC 线程内联执行，panic 会越过 Win32
/// 边界 abort 整个 App（docs/thread-model.md 铁律 1）—— 目录枚举虽只做读，
/// 新增代码路径不应依赖"当前恰好不会 panic"这一事实。
#[tauri::command(rename_all = "camelCase")]
pub fn list_projects(app: tauri::AppHandle) -> serde_json::Value {
    common::guard_json_command("list_projects", || {
        let state: State<'_, AppState> = app.state();
        project::list_projects(&app, state)
    })
}
