// 命令门面（Facade）
//
// 约束：
// - `#[tauri::command]` 绝大多数留在本门面；确有领域拆分需要的模块
//   （playback / project_save_commands / clipboard）自带属性，注册时写完整模块路径；
//   `generate_handler!` 的名字仍是唯一对外契约。
// - 具体实现按领域拆分在 `backend/src-tauri/src/commands/*.rs`，并通过本文件转发调用。
// - 拆分模块中的函数请保持 `pub(super)` / `pub(crate)`，避免被当成公共 API 直接依赖。

/// 宿主链接：把一台宿主导出的**工作区**打开成一份可编辑的工程。
///
/// 【为什么不再有"连接"】工作区是磁盘上的目录，不随宿主进程生灭。
/// 旧的一组命令（`ara_list_instances` / `ara_connect` / `ara_refresh` /
/// `ara_submit` / `ara_disconnect`）在此之上多出了一整套生命周期：
/// 发现目录、心跳、令牌、单客户端上限 —— 那些都是把文件内容塞进命名管道带来的，
/// 写在文件里就都不需要了。
///
/// 全部在阻塞池上跑：它们要读/写音频文件，不能在 WebView 的消息泵上做。
#[tauri::command]
pub async fn host_link_list(directory: Option<String>) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || crate::link_bridge::list(directory))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn host_link_open(
    app: tauri::AppHandle,
    directory: String,
    force: bool,
) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || crate::link_bridge::open(&app, directory, force))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn host_link_refresh(
    app: tauri::AppHandle,
    force: bool,
) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || crate::link_bridge::refresh(&app, force))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn host_link_submit(app: tauri::AppHandle) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || crate::link_bridge::submit(&app))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn host_link_release(app: tauri::AppHandle) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || Ok(crate::link_bridge::release(&app)))
        .await
        .map_err(|e| e.to_string())?
}

#[path = "commands/cache.rs"]
mod cache;
#[path = "commands/channel_scan.rs"]
pub(crate) mod channel_scan;
#[path = "commands/clipboard.rs"]
pub(crate) mod clipboard;
#[path = "commands/common.rs"]
mod common;
#[path = "commands/core.rs"]
mod core;
#[path = "commands/diagnostics.rs"]
mod diagnostics;
#[path = "commands/dialogs.rs"]
mod dialogs;
#[path = "commands/file_browser.rs"]
mod file_browser;
#[path = "commands/json_export.rs"]
mod json_export;
#[path = "commands/log_settings.rs"]
mod log_settings;
#[path = "commands/midi.rs"]
mod midi;
pub mod render_stats;
// MIDI 导出已搬进内核（`hifishifter_kernel::midi_export`）：整条链路是纯粹的
// "读音高曲线 → 写文件"，ARA 插件侧要共用同一份实现，不能再留在 app 里。
pub(crate) use hifishifter_kernel::midi_export;
// REAPER 工程导出（`import/reaper_export.rs`）沿用同一套 Tempo Map 积分换算。
pub(crate) use hifishifter_kernel::midi_export::TempoTickConverter;
#[path = "commands/formant.rs"]
mod formant;
#[path = "commands/gain_preview.rs"]
pub(crate) mod gain_preview;
#[path = "commands/notebook.rs"]
mod notebook;
#[path = "commands/onnx_status.rs"]
mod onnx_status;
#[path = "commands/param_blocks.rs"]
mod param_blocks;
#[path = "commands/syllable.rs"]
mod syllable;
// 多选区帧窗口已搬进内核（`hifishifter_kernel::editor::selection`）：MIDI 导入在
// ARA 插件侧也要用同一套语义，不能只在 App 里成立。别名保留原模块路径，调用点不动。
pub(crate) use hifishifter_kernel::editor::selection as param_selection_window;
#[path = "commands/params.rs"]
mod params;
// 无GUI回归直接调用同一参数命令实现，避免伪造Tauri State或替换写入行为。
#[path = "commands/pitch_cache.rs"]
mod pitch_cache;
#[path = "commands/pitch_progress.rs"]
mod pitch_progress;
#[path = "commands/playback.rs"]
pub(crate) mod playback;
#[path = "commands/processor_caps.rs"]
mod processor_caps;
#[path = "commands/project.rs"]
pub(crate) mod project;
#[path = "commands/project_import.rs"]
mod project_import;
#[path = "commands/project_save_commands.rs"]
pub(crate) mod project_save_commands;
#[path = "commands/reaper.rs"]
mod reaper;
#[path = "commands/reaper_clipboard.rs"]
mod reaper_clipboard;
#[path = "commands/recording.rs"]
mod recording;
#[path = "commands/render_cancel.rs"]
pub(crate) mod render_cancel;
#[path = "commands/render_summary.rs"]
pub(crate) mod render_summary;
#[path = "commands/silence.rs"]
mod silence;
#[path = "commands/synth.rs"]
mod synth;
#[path = "commands/timeline.rs"]
mod timeline;
#[path = "commands/timeline_clipboard.rs"]
mod timeline_clipboard;
#[path = "commands/ui_settings.rs"]
mod ui_settings;
#[path = "commands/undo_history_file.rs"]
pub(crate) mod undo_history_file;
#[path = "commands/vocalshifter.rs"]
mod vocalshifter;
#[path = "commands/vocalshifter_clipboard.rs"]
mod vocalshifter_clipboard;
#[path = "commands/vslib_status.rs"]
mod vslib_status;
#[path = "commands/waveform.rs"]
mod waveform;

use crate::state::AppState;
use tauri::{Manager, State, Window};

// This is used by the window close handler (crate-internal), not a tauri command.
// pub(crate) use project::save_project_to_path_inner;

// ===================== core =====================

#[tauri::command(rename_all = "camelCase")]
pub fn ping() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "ping",
            serde_json::json!({ "ok": false, "error": "panic in command: ping" }),
            core::ping,
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_runtime_info(state: State<'_, AppState>) -> crate::models::RuntimeInfoPayload {
    common::guarded("get_runtime_info", || core::get_runtime_info(state))
}

/// 关于对话框数据（版本 / commit / 仓库链接）。
#[tauri::command(rename_all = "camelCase")]
pub fn get_about_info() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_about_info",
            serde_json::json!({ "ok": false, "error": "panic in command: get_about_info" }),
            core::get_about_info,
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn consume_startup_project_path(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "consume_startup_project_path",
            serde_json::json!({ "ok": false, "error": "panic in command: consume_startup_project_path" }),
            || core::consume_startup_project_path(state),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn mark_frontend_ready(state: State<'_, AppState>) -> serde_json::Value {
    {
        common::guard_command(
            "mark_frontend_ready",
            serde_json::json!({ "ok": false, "error": "panic in command: mark_frontend_ready" }),
            || core::mark_frontend_ready(state),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_ui_locale(state: State<'_, AppState>, locale: String) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_ui_locale",
            serde_json::json!({ "ok": false, "error": "panic in command: set_ui_locale" }),
            || core::set_ui_locale(state, locale),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_timeline_state(state: State<'_, AppState>) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_timeline_state",
            common::timeline_error_payload("panic in command: get_timeline_state"),
            || core::get_timeline_state(state),
        )
    }
}

/// Lightweight timeline state — skips waveform_preview, pitch_range, and
/// midi_note_data to reduce clone+serialize overhead.
///
/// 【当前未接线】前端轮询走的是全量 `get_timeline_state`；本命令保留作为
/// 轮询瘦身的现成入口（直接套用 lite payload 会清掉上述字段，需前端按字段
/// 合并后才能启用）。
#[tauri::command(rename_all = "camelCase")]
pub fn get_timeline_state_lite(state: State<'_, AppState>) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_timeline_state_lite",
            common::timeline_error_payload("panic in command: get_timeline_state_lite"),
            || core::get_timeline_state_lite(state),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_transport(
    state: State<'_, AppState>,
    playhead_sec: Option<f64>,
    bpm: Option<f64>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_transport",
            serde_json::json!({ "ok": false, "error": "panic in command: set_transport" }),
            || {
                // 传输命令全序化（见 AppState::transport_lock 注释）：seek（含播放/停止
                // 流程内的锚点恢复）必须与 play/stop 全序执行，否则与它们交错的 seek
                // 会把 timeline.playhead_sec 写到中间态上。
                // 经 state.inner() 取锁：guard 借用原始 'r 生命周期而非局部 State 包装，
                // 否则随后按值传入内部函数会触发 E0505。
                let _transport_order = state
                    .inner()
                    .transport_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                core::set_transport(state, playhead_sec, bpm)
            },
        )
    }
}
#[tauri::command(rename_all = "camelCase")]
pub fn undo_timeline(state: State<'_, AppState>) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "undo_timeline",
            common::timeline_error_payload("panic in command: undo_timeline"),
            || core::undo_timeline(state),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn redo_timeline(state: State<'_, AppState>) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "redo_timeline",
            common::timeline_error_payload("panic in command: redo_timeline"),
            || core::redo_timeline(state),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn begin_undo_group(
    state: State<'_, AppState>,
    label: Option<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "begin_undo_group",
            common::timeline_error_payload("panic in command: begin_undo_group"),
            || state.begin_undo_group(label),
        )
    }
}

/// 设置当前工程「保存时是否一并写出 UNDO 操作记录数据」（工程级开关）。
///
/// 全局设置（`UiSettings::save_undo_history_by_default`）只决定新工程的初值；
/// 打开工程时总是尝试读取 UNDO 数据，与本开关无关。
#[tauri::command(rename_all = "camelCase")]
pub fn set_project_save_undo_history(
    state: State<'_, AppState>,
    enabled: bool,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_project_save_undo_history",
            serde_json::json!({ "ok": false, "error": "panic in command: set_project_save_undo_history" }),
            || {
                serde_json::json!({
                    "ok": true,
                    "project": state.set_project_save_undo_history(enabled),
                })
            },
        )
    }
}

/// 跳到「操作记录」中的第 `position` 个状态（双击条目）。
///
/// 与撤销/重做共用同一入口：越界或原地不动时返回 `ok = false`，
/// 前端静默跳过、界面零变化。
#[tauri::command(rename_all = "camelCase")]
pub fn set_history_position(
    state: State<'_, AppState>,
    position: usize,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_history_position",
            common::timeline_error_payload("panic in command: set_history_position"),
            || state.set_history_position(position, crate::state::HistoryJumpIntent::Jump),
        )
    }
}

/// 登记「参数编辑器边缘拉伸」这一步带来的选区变化。
///
/// 前端在曲线回写成功之后调用（那一刻新步已追加、位置指向它），后端把它记在
/// **当前那一步**上；撤销/重做该步时随载荷带回（`param_selection_restore`），
/// 前端据此恢复选区。`ok = false` 表示当前位置不是参数曲线步（写回被抑制等），
/// 前端忽略即可。
#[tauri::command(rename_all = "camelCase")]
pub fn record_param_selection_step(
    state: State<'_, AppState>,
    before: Vec<[f32; 2]>,
    after: Vec<[f32; 2]>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "record_param_selection_step",
            serde_json::json!({ "ok": false, "error": "panic in command: record_param_selection_step" }),
            || state.record_param_selection_step(before, after),
        )
    }
}

/// 「操作记录」+ 撤销/重做可用性。
///
/// 前端挂载时同步一次；此后由 `history_state` 事件（打点 / 清空历史 /
/// 撤销 / 重做 / 跳转都会广播）保持实时，无需轮询。
#[tauri::command(rename_all = "camelCase")]
pub fn get_history_state(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_history_state",
            serde_json::json!({ "ok": false, "error": "panic in command: get_history_state" }),
            || state.history_state_json(),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn end_undo_group(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "end_undo_group",
            serde_json::json!({ "ok": false, "error": "panic in command: end_undo_group" }),
            || state.end_undo_group(),
        )
    }
}

// ===================== project =====================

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

// 【为什么这一组对话框命令必须是 async】见下方 "===================== dialogs" 的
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

// ===================== 记事本（附件 / 剪贴板暂存 / 导出） =====================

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

// ===================== recording =====================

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

// ===================== surface =====================

/// 当前形态的能力剖面。
///
/// 【为什么是一条命令而不是若干个谓词】前端在**挂载期**就需要它（决定外壳、令牌、
/// 停靠剖面），逐条查询会变成 N 次 IPC，而且必然有人在第 N 次返回之前就读到了
/// "还没有值"。一次给全，前端只需要等一次。
///
/// 【为什么没有 panic 守卫】它只读编译期常量、两张静态表与一次同步的原生查询
/// （安全区内边距），没有可失败的分支，也没有可 panic 的锁 —— 加一层守卫只会掩盖
/// "剖面算不出来"这种不可能事件。
///
/// 【为什么现在需要 `app`】`viewport.insets` 必须来自真实的 `WindowInsets`
/// （见 `platform::native` 的说明）；那是运行期事实，编译期常量给不出来。
#[tauri::command(rename_all = "camelCase")]
pub async fn get_surface_profile(app: tauri::AppHandle) -> crate::platform::SurfaceProfile {
    // 【为什么必须 async + 阻塞池】剖面里的安全区内边距要问原生桥，而
    // `run_mobile_plugin` 会阻塞调用线程、把工作排到主线程 —— 同步命令**就在**
    // 主线程上执行，等于自己等自己。见 `platform::native` 的线程约束。
    tauri::async_runtime::spawn_blocking(move || crate::platform::profile(&app))
        .await
        .unwrap_or_else(|error| {
            log::error!("get_surface_profile join failed: {error}");
            crate::platform::profile_fallback()
        })
}

/// 当前窗口的安全区内边距（CSS px）。
///
/// 【为什么与 `get_surface_profile` 分开】剖面在启动期取一次就定型（形态不会变），
/// 而内边距会随**旋转 / 分屏 / 折叠屏展开**改变。让前端在 `resize` 时只重取这四
/// 个数，比重新取一整份剖面便宜得多，也不会让"形态"这种本应稳定的东西跟着抖动。
#[tauri::command(rename_all = "camelCase")]
pub async fn get_surface_insets(app: tauri::AppHandle) -> crate::platform::native::Insets {
    tauri::async_runtime::spawn_blocking(move || crate::platform::native::insets(&app))
        .await
        .unwrap_or_default()
}

/// 按应用主题切换状态栏/导航栏图标的明暗。
///
/// 【为什么由前端驱动】"现在是深色还是浅色"是应用自己的主题（用户可在设置里选），
/// 与系统夜间模式无关；原生侧无从得知，只有渲染主题的 WebView 知道。
#[tauri::command(rename_all = "camelCase")]
pub async fn set_system_bars(app: tauri::AppHandle, dark: bool) {
    // 同 `get_surface_profile`：原生桥不能在主线程上调用。
    let _ = tauri::async_runtime::spawn_blocking(move || {
        crate::platform::native::set_system_bars(&app, dark);
    })
    .await;
}

// ===================== dialogs =====================
//
// 【为什么这一组必须是 async + spawn_blocking】系统文件对话框是**阻塞**调用：它自己
// 开一个模态消息循环，直到用户选完才返回。同步命令在 WebView 的 IPC 线程内联执行 ——
// 在 Windows 上那就是 UI 主线程；在 Android 上更是**同一个线程**（WebView 的 JS 线程
// 就是主线程）。后者是致命的：系统选择器的回调必须回到主线程，而主线程正卡在等待里，
// 于是永久死锁（社区 fork 实测）。改成 async + 阻塞池之后主线程全程可响应，而桌面的
// 行为不变 —— 对话框照样模态，只是不再挡住其余 IPC。
//
// 【为什么 `save_project` 早就是这么做的】它在无路径分支里同样会弹 rfd，且已经在
// `spawn_blocking` 里跑了很多版本。这一组只是把同一条已经验证过的路径补齐。

#[tauri::command(rename_all = "camelCase")]
pub async fn open_audio_dialog(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::open_audio_dialog(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("open_audio_dialog task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn open_audio_dialog_multi(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::open_audio_dialog_multi(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("open_audio_dialog_multi task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn open_audio_dialog_for_source(
    app: tauri::AppHandle,
    source_path: String,
    dialog_title: String,
) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        dialogs::open_audio_dialog_for_source(&app, source_path, dialog_title)
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({
            "ok": false,
            "canceled": false,
            "error": format!("open_audio_dialog_for_source task failed: {error}"),
        })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn pick_output_path(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::pick_output_path(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("pick_output_path task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn pick_directory(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::pick_directory(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("pick_directory task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn open_midi_dialog(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::open_midi_dialog(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("open_midi_dialog task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn pick_midi_output_path(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::pick_midi_output_path(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("pick_midi_output_path task failed: {error}"),
            })
        })
}

/// 打开系统文件选择器并把选中的文件读成 base64（移动端 `<input type="file">` 的替代）。
#[tauri::command(rename_all = "camelCase")]
pub async fn pick_files_bytes(
    app: tauri::AppHandle,
    extensions: Vec<String>,
    multiple: bool,
    max_bytes: Option<u64>,
) -> serde_json::Value {
    let limit = max_bytes.unwrap_or(8 * 1024 * 1024);
    tauri::async_runtime::spawn_blocking(move || {
        dialogs::pick_files_bytes(&app, extensions, multiple, limit)
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({
            "ok": false,
            "canceled": false,
            "error": format!("pick_files_bytes task failed: {error}"),
        })
    })
}

/// 把已经写好的产物交给用户选定的位置（移动端走 SAF 创建文档）。
///
/// 【为什么它必须也是 async + spawn_blocking】系统"保存到"对话框同样是阻塞调用，
/// 与上面几个命令完全同源（见本组开头的说明）。
#[tauri::command(rename_all = "camelCase")]
pub async fn save_output_to_location(app: tauri::AppHandle, path: String) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::save_output_to_location(&app, path))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("save_output_to_location task failed: {error}"),
            })
        })
}
// ===================== waveform =====================
//
// 波形命令涉及重计算（mixdown 渲染 / 音频解码 + 峰值统计）。
// 同步命令会在主线程上执行并阻塞整个 UI（窗口事件 + 其余 IPC），
// 因此这里一律改为 async + spawn_blocking，把重活卸载到阻塞线程池，
// 前端在分析期间保持可交互。

#[tauri::command(rename_all = "camelCase")]
pub async fn get_root_mix_waveform_peaks_segment(
    app: tauri::AppHandle,
    track_id: String,
    start_sec: f64,
    duration_sec: f64,
    columns: usize,
) -> self::waveform::WaveformPeaksSegmentPayload {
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
            self::waveform::WaveformPeaksSegmentPayload {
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
) -> self::waveform::WaveformPeaksSegmentPayload {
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
            self::waveform::WaveformPeaksSegmentPayload {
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

// ===================== clip formant analysis =====================
//
// 源共振峰分析涉及音频解码 + LPC 逐帧计算，走 spawn_blocking 避免阻塞 UI。

#[tauri::command(rename_all = "camelCase")]
pub async fn analyze_clip_formants(
    app: tauri::AppHandle,
    clip_id: String,
) -> Result<formant::ClipFormantAnalysisPayload, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        formant::analyze_clip_formants(state, clip_id)
    })
    .await
    .map_err(|e| e.to_string())?
}

// ===================== clip syllable analysis =====================

#[tauri::command(rename_all = "camelCase")]
pub fn get_param_block_view(
    state: State<'_, AppState>,
    root_track_id: String,
) -> Result<serde_json::Value, String> {
    common::guard_command(
        "get_param_block_view",
        Err("panic in get_param_block_view".into()),
        || param_blocks::get(&state, &root_track_id),
    )
}

#[tauri::command(rename_all = "camelCase")]
#[allow(clippy::too_many_arguments)]
pub fn set_param_block_edits(
    state: State<'_, AppState>,
    root_track_id: String,
    expected_edit_revision: u64,
    edits: Vec<hifishifter_kernel::param_blocks::UserParamBlock>,
    checkpoint: Option<bool>,
    curve_patches: Option<Vec<hifishifter_kernel::param_blocks::ParamBlockCurvePatch>>,
    expected_curve_revision: Option<u64>,
    expected_geometry_signature: Option<String>,
) -> Result<serde_json::Value, String> {
    common::guard_command(
        "set_param_block_edits",
        Err("panic in set_param_block_edits".into()),
        || {
            param_blocks::set(
                &state,
                root_track_id,
                expected_edit_revision,
                edits,
                checkpoint.unwrap_or(true),
                curve_patches.unwrap_or_default(),
                expected_curve_revision,
                expected_geometry_signature,
            )
        },
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn restore_game_param_blocks(
    state: State<'_, AppState>,
    root_track_id: String,
    ranges: Vec<hifishifter_kernel::editor::SelectionFrameRange>,
    checkpoint: Option<bool>,
) -> Result<serde_json::Value, String> {
    common::guard_command(
        "restore_game_param_blocks",
        Err("panic in restore_game_param_blocks".into()),
        || param_blocks::restore_game(&state, root_track_id, ranges, checkpoint.unwrap_or(true)),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_clip_syllable_spans(
    state: State<'_, AppState>,
    clip_id: String,
) -> Result<syllable::ClipSyllableAnalysisPayload, String> {
    common::guard_command(
        "get_clip_syllable_spans",
        Err("panic in command: get_clip_syllable_spans".to_string()),
        || syllable::get_clip_syllable_spans(state, clip_id),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub async fn analyze_clip_syllables(
    app: tauri::AppHandle,
    clip_id: String,
) -> Result<syllable::ClipSyllableAnalysisPayload, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        syllable::analyze_clip_syllables(state, clip_id)
    })
    .await
    .map_err(|e| format!("syllable analysis worker failed: {e}"))?
}

// ===================== waveform v2 (二进制 mipmap) =====================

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

// ===================== timeline =====================

#[tauri::command(rename_all = "camelCase")]
pub async fn import_audio_item(
    app: tauri::AppHandle,
    audio_path: String,
    track_id: Option<Option<String>>,
    start_sec: Option<f64>,
    media_audio_stream_index: Option<usize>,
) -> crate::models::TimelineStatePayload {
    // 导入大文件（大视频抽轨 / 大音频全量解码预览）耗时明显，
    // 卸载到阻塞线程池执行，避免同步命令在主线程上冻结前端。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::import_audio_item(
            state,
            audio_path,
            track_id,
            start_sec,
            media_audio_stream_index,
        )
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!("import task failed: {error}"))
    });
    // 同步判定对**容器**素材用的是一个很短的解码预算（导入不能卡住命令线程），
    // 长文件因此只拿到"未定论"。这里补一轮完整预算的后台扫描把它收敛掉 ——
    // 否则那个折叠要等到下次打开工程才发生。
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}
#[tauri::command(rename_all = "camelCase")]
pub async fn import_audio_bytes(
    app: tauri::AppHandle,
    file_name: String,
    base64_data: String,
    track_id: Option<Option<String>>,
    start_sec: Option<f64>,
) -> crate::models::TimelineStatePayload {
    // base64 解码 + 落盘 + 导入解析都可能较慢，同样放到阻塞线程池。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::import_audio_bytes(state, file_name, base64_data, track_id, start_sec)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!("import task failed: {error}"))
    });
    // 同 `import_audio_item`：把同步判定的短预算结论交给完整预算的后台扫描收敛。
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}
#[tauri::command(rename_all = "camelCase")]
pub fn add_track(
    state: State<'_, AppState>,
    name: Option<String>,
    parent_track_id: Option<String>,
    index: Option<usize>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "add_track",
            common::timeline_error_payload("panic in command: add_track"),
            || timeline::add_track(state, name, parent_track_id, index),
        )
    }
}

/// 批量建出一整棵轨道子树（目录导入的"为每个文件夹创建轨道组"）。
///
/// 【为什么返回 `Value` 而不是 `TimelineStatePayload`】除了时间轴快照，还要回传
/// 新建轨道的 id —— 前端要把每个媒体文件导到对应的子轨道上，而 `add_track` 系列
/// 向来不回传 id（前端只能靠"前后 id 集合求差"反推，那在批量场景里是 O(N²)）。
#[tauri::command(rename_all = "camelCase")]
pub fn add_track_tree(
    state: State<'_, AppState>,
    nodes: Vec<crate::state::TrackTreeNode>,
    insert_index: Option<usize>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "add_track_tree",
            serde_json::json!({ "ok": false, "error": "panic in command: add_track_tree" }),
            || {
                let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
                state.checkpoint_timeline(&tl, crate::state::HistoryOp::AddTrack);
                let created_track_ids = tl.add_track_tree(&nodes, insert_index);
                state.audio_engine.update_timeline(tl.clone());
                let mut payload = state.timeline_payload(&tl);
                payload.project = Some(state.project_meta_payload());
                serde_json::json!({
                    "timeline": payload,
                    "createdTrackIds": created_track_ids,
                })
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn remove_track(
    state: State<'_, AppState>,
    track_id: String,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "remove_track",
            common::timeline_error_payload("panic in command: remove_track"),
            || timeline::remove_track(state, track_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn duplicate_track(
    state: State<'_, AppState>,
    track_id: String,
    parent_track_id: Option<String>,
    target_index: Option<usize>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "duplicate_track",
            common::timeline_error_payload("panic in command: duplicate_track"),
            || timeline::duplicate_track(state, track_id, parent_track_id, target_index),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn move_track(
    state: State<'_, AppState>,
    track_id: String,
    target_index: usize,
    parent_track_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "move_track",
            common::timeline_error_payload("panic in command: move_track"),
            || timeline::move_track(state, track_id, target_index, parent_track_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_track_state(
    state: State<'_, AppState>,
    track_id: String,
    muted: Option<bool>,
    solo: Option<bool>,
    volume: Option<f32>,
    compose_enabled: Option<bool>,
    pitch_analysis_algo: Option<String>,
    color: Option<String>,
    name: Option<String>,
    preview_gesture_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_track_state",
            common::timeline_error_payload("panic in command: set_track_state"),
            || {
                timeline::set_track_state(
                    state,
                    track_id,
                    muted,
                    solo,
                    volume,
                    compose_enabled,
                    pitch_analysis_algo,
                    color,
                    name,
                    preview_gesture_id,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn select_track(
    state: State<'_, AppState>,
    track_id: String,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "select_track",
            common::timeline_error_payload("panic in command: select_track"),
            || timeline::select_track(state, track_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_project_length(
    state: State<'_, AppState>,
    project_sec: f64,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_project_length",
            common::timeline_error_payload("panic in command: set_project_length"),
            || timeline::set_project_length(state, project_sec),
        )
    }
}
#[tauri::command(rename_all = "camelCase")]
pub fn get_track_summary(
    state: State<'_, AppState>,
    track_id: Option<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_track_summary",
            serde_json::json!({ "ok": false, "error": "panic in command: get_track_summary" }),
            || timeline::get_track_summary(state, track_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn add_clip(
    app: tauri::AppHandle,
    track_id: Option<String>,
    name: Option<String>,
    start_sec: Option<f64>,
    length_sec: Option<f64>,
    source_path: Option<String>,
) -> crate::models::TimelineStatePayload {
    // 智能模式下会在**读取 timeline 锁之前**解码音频判定声道；即便是短预算，
    // 在慢盘/网络盘上也可能耗掉数百毫秒。同步命令跑在主线程会把整个前端冻住
    // （连加载动画都转不动），因此卸载到阻塞线程池 —— 与 import_audio_item
    // 同一模式。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::add_clip(state, track_id, name, start_sec, length_sec, source_path)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!("add clip task failed: {error}"))
    });
    // 判定用的是短容器预算，长素材只拿到"待定"：补一轮完整预算的后台扫描收敛。
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub async fn create_clips_bulk(
    app: tauri::AppHandle,
    payload: crate::state::CreateClipsBulkPayload,
) -> crate::models::TimelineStatePayload {
    // 同上：模板的声道判定要解码音频（按来源路径分组后解码量只与文件数成正比），
    // 但这仍是锁外的磁盘 IO，不能占着主线程。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::create_clips_bulk(state, payload)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!(
            "create clips task failed: {error}"
        ))
    });
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub fn remove_clip(
    state: State<'_, AppState>,
    clip_id: String,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "remove_clip",
            common::timeline_error_payload("panic in command: remove_clip"),
            || timeline::remove_clip(state, clip_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn remove_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "remove_clips",
            common::timeline_error_payload("panic in command: remove_clips"),
            || timeline::remove_clips(state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn move_clip(
    state: State<'_, AppState>,
    clip_id: String,
    start_sec: f64,
    track_id: Option<String>,
    move_linked_params: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "move_clip",
            common::timeline_error_payload("panic in command: move_clip"),
            || timeline::move_clip(state, clip_id, start_sec, track_id, move_linked_params),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn move_clips(
    state: State<'_, AppState>,
    moves: Vec<crate::state::MoveClipPayload>,
    move_linked_params: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "move_clips",
            common::timeline_error_payload("panic in command: move_clips"),
            || timeline::move_clips(state, moves, move_linked_params),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_clip_linked_params(state: State<'_, AppState>, clip_id: String) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_clip_linked_params",
            serde_json::json!({ "ok": false, "error": "panic in command: get_clip_linked_params" }),
            || timeline::get_clip_linked_params(state, clip_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn apply_clip_linked_params(
    state: State<'_, AppState>,
    clip_id: String,
    linked_params: crate::state::LinkedParamCurvesPayload,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "apply_clip_linked_params",
            common::timeline_error_payload("panic in command: apply_clip_linked_params"),
            || timeline::apply_clip_linked_params(state, clip_id, linked_params),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
#[allow(clippy::too_many_arguments)]
pub fn set_clip_state(
    state: State<'_, AppState>,
    clip_id: String,
    name: Option<String>,
    start_sec: Option<f64>,
    length_sec: Option<f64>,
    // 【名字必须带层】Take 级增益（take 属性面板；REAPER 的 take `D_VOL`）。
    // 此前叫裸 `gain`，而 item 级增益也走同一个字段名 —— 写入层与显示层错位，
    // 现场留下 `gain=4.0 expected 1.0` 与 `gain=1.0 expected 4.0` 这对镜像读数。
    take_gain: Option<f32>,
    muted: Option<bool>,
    source_start_sec: Option<f64>,
    source_end_sec: Option<f64>,
    playback_rate: Option<f32>,
    clip_playback_rate: Option<f32>,
    reversed: Option<bool>,
    loop_enabled: Option<bool>,
    snap_offset_sec: Option<f64>,
    fade_in_sec: Option<f64>,
    fade_out_sec: Option<f64>,
    fade_in_shape: Option<f64>,
    fade_out_shape: Option<f64>,
    fade_in_dir: Option<f64>,
    fade_out_dir: Option<f64>,
    auto_fade_in_sec: Option<f64>,
    auto_fade_out_sec: Option<f64>,
    color: Option<String>,
    formant_morph: Option<crate::state::ClipFormantMorph>,
    checkpoint: Option<bool>,
    fade_in_s: Option<f64>,
    fade_out_s: Option<f64>,
    // 【为什么追加在最后】Tauri 命令按位次映射前端的位置参数。插在中间会让其后
    // 每一个参数整体错位一格（历史已发生过同类事故）。
    item_gain: Option<f32>,
) -> crate::models::TimelineStatePayload {
    // 【panic 守卫】每次剪辑编辑的热路径（patch + 波纹推移 + 缓存失效，逻辑
    // 相当复杂）—— 同步命令在 WebView IPC 线程内联执行，panic = abort 整个
    // App。拦成 timeline 的失败 payload（错误走 missing_files，前端惯例见
    // common::timeline_error_payload 的说明）。
    common::guard_command(
        "set_clip_state",
        common::timeline_error_payload("panic in command: set_clip_state"),
        move || {
            timeline::set_clip_state(
                state,
                clip_id,
                name,
                start_sec,
                length_sec,
                take_gain,
                muted,
                source_start_sec,
                source_end_sec,
                playback_rate,
                clip_playback_rate,
                reversed,
                loop_enabled,
                snap_offset_sec,
                fade_in_sec,
                fade_out_sec,
                fade_in_shape,
                fade_out_shape,
                fade_in_dir,
                fade_out_dir,
                auto_fade_in_sec,
                auto_fade_out_sec,
                color,
                formant_morph,
                checkpoint,
                fade_in_s,
                fade_out_s,
                item_gain,
            )
        },
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_clips_state_bulk(
    state: State<'_, AppState>,
    updates: Vec<crate::state::BulkClipStatePatch>,
    checkpoint: Option<bool>,
    preview_gesture_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_clips_state_bulk",
            common::timeline_error_payload("panic in command: set_clips_state_bulk"),
            || timeline::set_clips_state_bulk(state, updates, checkpoint, preview_gesture_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_clip_active_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_clip_active_take",
            common::timeline_error_payload("panic in command: set_clip_active_take"),
            || timeline::set_clip_active_take(state, clip_id, take_id, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn cycle_clip_takes(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    direction: Option<i32>,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "cycle_clip_takes",
            common::timeline_error_payload("panic in command: cycle_clip_takes"),
            || timeline::cycle_clip_takes(state, clip_ids, direction.unwrap_or(1), checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn pack_clips_into_takes(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "pack_clips_into_takes",
            common::timeline_error_payload("panic in command: pack_clips_into_takes"),
            || timeline::pack_clips_into_takes(state, clip_ids, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn explode_clip_takes(
    state: State<'_, AppState>,
    clip_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "explode_clip_takes",
            common::timeline_error_payload("panic in command: explode_clip_takes"),
            || timeline::explode_clip_takes(state, clip_id, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn duplicate_clip_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "duplicate_clip_take",
            common::timeline_error_payload("panic in command: duplicate_clip_take"),
            || timeline::duplicate_clip_take(state, clip_id, take_id, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn remove_clip_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "remove_clip_take",
            common::timeline_error_payload("panic in command: remove_clip_take"),
            || timeline::remove_clip_take(state, clip_id, take_id, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn rename_clip_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    name: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "rename_clip_take",
            common::timeline_error_payload("panic in command: rename_clip_take"),
            || timeline::rename_clip_take(state, clip_id, take_id, name, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_clip_take_reversed(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    reversed: bool,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_clip_take_reversed",
            common::timeline_error_payload("panic in command: set_clip_take_reversed"),
            || timeline::set_clip_take_reversed(state, clip_id, take_id, reversed, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_clip_take_channel_mode(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    channel_mode: i32,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_clip_take_channel_mode",
            common::timeline_error_payload("panic in command: set_clip_take_channel_mode"),
            || {
                timeline::set_clip_take_channel_mode(
                    state,
                    clip_id,
                    take_id,
                    channel_mode,
                    checkpoint,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn scan_and_convert_fake_stereo(
    app: tauri::AppHandle,
    clip_ids: Option<Vec<String>>,
    dry_run: Option<bool>,
) -> crate::models::FakeStereoScanPayload {
    // 整工程扫描会逐 take 解码音频（数十个 take × 数 MB 的解码 + 比对），
    // 同步命令跑在主线程上会把前端整个冻住（连加载动画都转不动）。
    // 卸载到阻塞线程池执行，与 import_audio_item 同一模式。
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::scan_and_convert_fake_stereo(state, clip_ids, dry_run)
    })
    .await
    .unwrap_or_else(|error| crate::models::FakeStereoScanPayload {
        ok: false,
        scanned: 0,
        converted: 0,
        pending: 0,
        entries: Vec::new(),
        pending_files: Some(vec![format!("scan task failed: {error}")]),
        eligibility: crate::models::FakeStereoScanEligibility::default(),
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn add_clip_take_from_media(
    app: tauri::AppHandle,
    clip_id: String,
    source_path: String,
    name: Option<String>,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    // 同上：换源 / 加 take 会在锁外做声道判定（可能解码音频），卸载到阻塞线程池。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::add_clip_take_from_media(state, clip_id, source_path, name, checkpoint)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!("add take task failed: {error}"))
    });
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub async fn import_media_files_as_takes(
    app: tauri::AppHandle,
    paths: Vec<String>,
    track_id: Option<String>,
    start_sec: Option<f64>,
) -> crate::models::TimelineStatePayload {
    // 多文件导入会逐个头探测 + 声道策略判定（smart 模式下可能解码音频）：
    // 同步命令在主线程执行会冻结 UI，卸载到阻塞线程池（同 import_audio_item 系列）。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::import_media_files_as_takes(state, paths, track_id, start_sec)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!(
            "import media files task failed: {error}"
        ))
    });
    // 同 `import_audio_item`：容器素材的同步判定用的是短解码预算，长文件只拿到
    // "未定论"，这里补一轮完整预算的后台扫描把它收敛掉。
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub fn duplicate_clips_bulk(
    state: State<'_, AppState>,
    payload: crate::state::DuplicateClipsBulkPayload,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "duplicate_clips_bulk",
            common::timeline_error_payload("panic in command: duplicate_clips_bulk"),
            || timeline::duplicate_clips_bulk(state, payload),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn replace_clip_source(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    new_source_path: String,
    replace_same_source: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "replace_clip_source",
            common::timeline_error_payload("panic in command: replace_clip_source"),
            || timeline::replace_clip_source(state, clip_ids, new_source_path, replace_same_source),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn check_source_files_changed(
    app: tauri::AppHandle,
) -> crate::models::CheckSourceFilesChangedPayload {
    // 【为什么必须异步 + 阻塞池】前端在窗口每次重新聚焦时调用；实现虽然已经
    // 两段式（锁内只克隆清单、IO 在锁外），但同步命令会把 exists/metadata/
    // 指纹读取跑在 WebView IPC 线程上 —— 断连/冷缓存的网络盘上一次 exists()
    // 就能卡住数秒。卸载到阻塞线程池；panic 由 JoinError 收敛为空结果，
    // 等价旧 guard_command 的遏制语义。
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        common::guarded("check_source_files_changed", || {
            timeline::check_source_files_changed(state)
        })
    })
    .await
    {
        Ok(result) => result,
        Err(_) => {
            <crate::models::CheckSourceFilesChangedPayload as common::PanicFallback>::panic_fallback(
            )
        }
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn search_source_file_replacements(
    state: State<'_, AppState>,
    folder_path: String,
    clip_ids: Vec<String>,
    search_mode: crate::models::SearchSourceFileMode,
) -> Result<crate::models::SearchSourceFileMatchesPayload, String> {
    timeline::search_source_file_replacements(state, folder_path, clip_ids, search_mode).await
}

#[tauri::command(rename_all = "camelCase")]
pub fn split_clip(
    state: State<'_, AppState>,
    clip_id: String,
    split_sec: f64,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "split_clip",
            common::timeline_error_payload("panic in command: split_clip"),
            || timeline::split_clip(state, clip_id, split_sec),
        )
    }
}
#[tauri::command(rename_all = "camelCase")]
pub fn split_clips_at(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    split_sec: f64,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "split_clips_at",
            common::timeline_error_payload("panic in command: split_clips_at"),
            || timeline::split_clips_at(state, clip_ids, split_sec),
        )
    }
}
#[tauri::command(rename_all = "camelCase")]
pub async fn analyze_clip_silence(
    app: tauri::AppHandle,
    clip_ids: Vec<String>,
    options: crate::models::SilenceDetectOptionsPayload,
) -> crate::models::SilenceAnalyzeResultPayload {
    // 逐 Take 全文件解码 + 逐 hop 分析是重活，且设置对话框的实时预览会在
    // 每次选项变化时重新调用：走 spawn_blocking，避免阻塞 UI 命令线程
    // （与 analyze_clip_formants 同款）。JoinError（任务 panic）按
    // "无报告"干跑处理。
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        silence::analyze_clip_silence(state, clip_ids, options)
    })
    .await
    .unwrap_or(crate::models::SilenceAnalyzeResultPayload {
        ok: false,
        reports: Vec::new(),
    })
}
#[tauri::command(rename_all = "camelCase")]
pub async fn remove_clip_silence(
    app: tauri::AppHandle,
    clip_ids: Vec<String>,
    options: crate::models::SilenceDetectOptionsPayload,
) -> Result<crate::models::RemoveSilenceResultPayload, String> {
    // 同上：切除前的分析与几何变换都是重活，卸载到阻塞线程池。
    // 返回 Err（含任务 panic）时前端保持对话框打开并呈现失败。
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        silence::remove_clip_silence(state, clip_ids, options)
    })
    .await
    .map_err(|e| e.to_string())
}
#[tauri::command(rename_all = "camelCase")]
pub fn close_track_gaps(
    state: State<'_, AppState>,
    track_id: String,
    from_sec: f64,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "close_track_gaps",
            common::timeline_error_payload("panic in command: close_track_gaps"),
            || timeline::close_track_gaps(state, track_id, from_sec),
        )
    }
}
#[tauri::command(rename_all = "camelCase")]
pub fn glue_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "glue_clips",
            common::timeline_error_payload("panic in command: glue_clips"),
            || timeline::glue_clips(state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn group_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "group_clips",
            common::timeline_error_payload("panic in command: group_clips"),
            || {
                let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
                // 【先判后打点】不足两片（或全都已在同一组）时 `group_clips` 什么
                // 都不改，而 `checkpoint_timeline` 已经往撤销栈里塞了一步 —— 用户
                // 多按几次「编组」就要多按几次撤销才能回到上一步。判据与内核的
                // 实际写入条件一致：至少两片**存活且尚未同组**。
                let groupable = {
                    let live: Vec<&crate::state::Clip> = clip_ids
                        .iter()
                        .filter_map(|id| tl.clips.iter().find(|c| c.id == *id))
                        .collect();
                    let distinct_groups: std::collections::HashSet<Option<String>> =
                        live.iter().map(|c| c.group_id.clone()).collect();
                    live.len() >= 2 && distinct_groups.len() > 1
                };
                if !groupable {
                    let payload = state.timeline_payload(&tl);
                    drop(tl);
                    return payload;
                }
                state.checkpoint_timeline(&tl, crate::state::HistoryOp::GroupClips);
                tl.group_clips(&clip_ids);
                let payload = state.timeline_payload(&tl);
                drop(tl);
                payload
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn ungroup_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "ungroup_clips",
            common::timeline_error_payload("panic in command: ungroup_clips"),
            || {
                let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
                // 【先判后打点】所选片段一个都不在组里时，`ungroup_clips` 是空操作。
                let any_grouped = clip_ids.iter().any(|id| {
                    tl.clips
                        .iter()
                        .find(|c| c.id == *id)
                        .is_some_and(|c| c.group_id.is_some())
                });
                if !any_grouped {
                    let payload = state.timeline_payload(&tl);
                    drop(tl);
                    return payload;
                }
                state.checkpoint_timeline(&tl, crate::state::HistoryOp::UngroupClips);
                tl.ungroup_clips(&clip_ids);
                let payload = state.timeline_payload(&tl);
                drop(tl);
                payload
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn toggle_group_disabled(
    state: State<'_, AppState>,
    group_id: String,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "toggle_group_disabled",
            common::timeline_error_payload("panic in command: toggle_group_disabled"),
            || {
                let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
                state.checkpoint_timeline(&tl, crate::state::HistoryOp::ToggleGroupDisabled);
                tl.toggle_group_disabled(&group_id);
                let payload = state.timeline_payload(&tl);
                drop(tl);
                payload
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn convert_clips_to_pitch_reference(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "convert_clips_to_pitch_reference",
            common::timeline_error_payload("panic in command: convert_clips_to_pitch_reference"),
            || timeline::convert_clips_to_pitch_reference(state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn update_pitch_reference(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "update_pitch_reference",
            common::timeline_error_payload("panic in command: update_pitch_reference"),
            || timeline::update_pitch_reference(state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn select_clip(
    state: State<'_, AppState>,
    clip_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "select_clip",
            common::timeline_error_payload("panic in command: select_clip"),
            || timeline::select_clip(state, clip_id),
        )
    }
}

// ===================== native timeline clipboard =====================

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

// ===================== params =====================

#[tauri::command(rename_all = "camelCase")]
pub fn get_param_frames(
    state: State<'_, AppState>,
    track_id: String,
    param: String,
    start_frame: u32,
    frame_count: u32,
    stride: Option<u32>,
    binary: Option<bool>,
    with_sentinel: Option<bool>,
) -> crate::models::ParamFramesPayload {
    common::guarded("get_param_frames", || {
        params::get_param_frames(
            state,
            track_id,
            param,
            start_frame,
            frame_count,
            stride,
            binary,
            with_sentinel,
        )
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_param_frames(
    state: State<'_, AppState>,
    track_id: String,
    param: String,
    start_frame: u32,
    values: Vec<f32>,
    checkpoint: Option<bool>,
    present: Option<Vec<bool>>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_param_frames",
            serde_json::json!({ "ok": false, "error": "panic in command: set_param_frames" }),
            || {
                params::set_param_frames(
                    &state,
                    track_id,
                    param,
                    start_frame,
                    values,
                    checkpoint,
                    present,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn restore_param_frames(
    state: State<'_, AppState>,
    track_id: String,
    param: String,
    start_frame: u32,
    frame_count: u32,
    checkpoint: Option<bool>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "restore_param_frames",
            serde_json::json!({ "ok": false, "error": "panic in command: restore_param_frames" }),
            || {
                params::restore_param_frames(
                    &state,
                    track_id,
                    param,
                    start_frame,
                    frame_count,
                    checkpoint,
                )
            },
        )
    }
}

/// 互转选区段由共享编辑内核定义，独立app命令形状保持不变。
pub use hifishifter_kernel::editor::ConvertRange;

/// 音量 ↔ 动态 曲线互转（后端单事务：基线补偿换算 + 源归位 + 单撤销点）。
///
/// 语义与正确性推导见 `commands/params.rs::convert_mix_param`。前端不做任何
/// 换算 —— 逐帧基线与曲线存在性只有后端权威。
#[tauri::command(rename_all = "camelCase")]
pub fn convert_mix_param(
    state: State<'_, AppState>,
    track_id: String,
    from: String,
    ranges: Vec<ConvertRange>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "convert_mix_param",
            serde_json::json!({ "ok": false, "error": "panic in command: convert_mix_param" }),
            || params::convert_mix_param(state, track_id, from, ranges),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_static_param(
    state: State<'_, AppState>,
    track_id: String,
    param: String,
) -> crate::models::StaticParamValuePayload {
    common::guarded("get_static_param", || {
        params::get_static_param(state, track_id, param)
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_static_param(
    state: State<'_, AppState>,
    track_id: String,
    param: String,
    value: f64,
    checkpoint: Option<bool>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_static_param",
            serde_json::json!({ "ok": false, "error": "panic in command: set_static_param" }),
            || params::set_static_param(&state, track_id, param, value, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn stretch_track_linked_params(
    state: State<'_, AppState>,
    track_id: String,
    mappings: Vec<crate::state::StretchLinkedRangeSec>,
    checkpoint: Option<bool>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "stretch_track_linked_params",
            serde_json::json!({ "ok": false, "error": "panic in command: stretch_track_linked_params" }),
            || params::stretch_track_linked_params(&state, track_id, mappings, checkpoint),
        )
    }
}

// ===================== synth =====================

#[tauri::command(rename_all = "camelCase")]
pub fn load_default_model(state: State<'_, AppState>) -> crate::models::ModelConfigPayload {
    common::guarded("load_default_model", || synth::load_default_model(state))
}

#[tauri::command(rename_all = "camelCase")]
pub fn load_model(
    state: State<'_, AppState>,
    model_dir: String,
) -> crate::models::ModelConfigPayload {
    common::guarded("load_model", || synth::load_model(state, model_dir))
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_pitch_shift(semitones: f64) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_pitch_shift",
            serde_json::json!({ "ok": false, "error": "panic in command: set_pitch_shift" }),
            || synth::set_pitch_shift(semitones),
        )
    }
}

// 神经合成本身耗时可达分钟级：与 synthesize 同理放到阻塞线程池，避免同步命令
// 冻结整个 UI；spawn_blocking 的任务边界同时把 panic 收成 JoinError（不会越过
// WebView IPC 线程的 FFI 边界 abort App）。
#[tauri::command(rename_all = "camelCase")]
pub async fn process_audio(
    app: tauri::AppHandle,
    audio_path: String,
) -> crate::models::ProcessAudioPayload {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        synth::process_audio(state, audio_path)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => {
            log::error!("process_audio: join task failed: {error}");
            crate::models::ProcessAudioPayload {
                ok: false,
                audio: None,
                feature: None,
                timeline: None,
            }
        }
    }
}

// 整段 mixdown 渲染耗时可达分钟级，必须放到阻塞线程池执行；
// 同步命令会在主线程上运行并冻结整个 UI（与 export_audio_advanced 同理）。
#[tauri::command(rename_all = "camelCase")]
pub async fn synthesize(app: tauri::AppHandle) -> crate::models::SynthesizePayload {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        synth::synthesize(state)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => {
            log::error!("synthesize: join task failed: {error}");
            crate::models::SynthesizePayload {
                ok: false,
                sample_rate: 44100,
                num_samples: 0,
                duration_sec: 0.0,
            }
        }
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn save_synthesized(app: tauri::AppHandle, output_path: String) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        synth::save_synthesized(state, output_path)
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

#[tauri::command(rename_all = "camelCase")]
pub async fn save_separated(app: tauri::AppHandle, output_dir: String) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        synth::save_separated(state, output_dir)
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

#[tauri::command(rename_all = "camelCase")]
pub async fn export_audio_advanced(
    app: tauri::AppHandle,
    request: synth::ExportAudioRequest,
) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        synth::export_audio_advanced(state, request)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => serde_json::json!({
            "ok": false,
            "mode": "unknown",
            "error": format!("Failed to join export task: {error}"),
        }),
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn cancel_export_audio() -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "cancel_export_audio",
            serde_json::json!({ "ok": false, "error": "panic in command: cancel_export_audio" }),
            synth::cancel_export_audio,
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_export_audio_defaults(state: State<'_, AppState>) -> synth::ExportAudioDefaultsPayload {
    common::guarded("get_export_audio_defaults", || {
        synth::get_export_audio_defaults(state)
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn preview_export_audio_plan(
    state: State<'_, AppState>,
    request: synth::ExportAudioRequest,
) -> synth::ExportAudioPlanPayload {
    common::guarded("preview_export_audio_plan", || {
        synth::preview_export_audio_plan(state, request)
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn quick_export_selected_clips(
    app: tauri::AppHandle,
    request: synth::QuickExportSelectedClipsRequest,
) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        synth::quick_export_selected_clips(state, request)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => serde_json::json!({
            "ok": false,
            "error": format!("Failed to join quick export task: {error}"),
        }),
    }
}

// ===================== playback =====================

#[tauri::command(rename_all = "camelCase")]
pub fn set_metronome(
    state: State<'_, AppState>,
    enabled: bool,
    gain: f64,
    mode: String,
    accent: bool,
    sound: String,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_metronome",
            serde_json::json!({ "ok": false, "error": "panic in command: set_metronome" }),
            || playback::set_metronome(state, enabled, gain, mode, accent, sound),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn play_original(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "play_original",
            serde_json::json!({ "ok": false, "error": "panic in command: play_original" }),
            || {
                // 传输命令全序化（见 AppState::transport_lock 注释）：快速连续
                // 播放/暂停/停止时，Tauri 线程池的并发执行会让 stop 与 play 交错
                // （stop 杀掉刚起的播放 / play 读到写了一半的 playhead），前端状态机
                // 与引擎分裂后光标跳变。锁内工作最重的是节拍器响点表重建（毫秒级）。
                let _transport_order = state
                    .inner()
                    .transport_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                playback::play_original(state)
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn stop_audio(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "stop_audio",
            serde_json::json!({ "ok": false, "error": "panic in command: stop_audio" }),
            || {
                let _transport_order = state
                    .inner()
                    .transport_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                playback::stop_audio(state)
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_playback_state(state: State<'_, AppState>) -> crate::models::PlaybackStatePayload {
    common::guarded("get_playback_state", || {
        // 与播放/停止同一把锁：保证轮询读到的 (is_playing, base, position) 是
        // 某个传输命令完成后的完整状态，而不是 stop+play 交错的中间态。
        let _transport_order = state
            .inner()
            .transport_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        playback::get_playback_state(state)
    })
}

/// 后台预渲染：编辑操作后立即在后台开始渲染，无需等待播放。
/// 启用后，用户可在渲染进行中随时播放已渲染完成的内容。
#[tauri::command(rename_all = "camelCase")]
pub fn start_background_render(app: tauri::AppHandle) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "start_background_render",
            serde_json::json!({ "ok": false, "error": "panic in command: start_background_render" }),
            || playback::start_background_render(app),
        )
    }
}

/// 取消正在进行的后台预渲染。
#[tauri::command(rename_all = "camelCase")]
pub fn cancel_background_render(app: tauri::AppHandle) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "cancel_background_render",
            serde_json::json!({ "ok": false, "error": "panic in command: cancel_background_render" }),
            || playback::cancel_background_render(Some(&app)),
        )
    }
}

// ===================== log verbosity (Help menu) =====================

#[tauri::command(rename_all = "camelCase")]
pub fn get_log_settings() -> serde_json::Value {
    common::guard_command(
        "get_log_settings",
        serde_json::json!({ "ok": false, "error": "panic in command: get_log_settings" }),
        log_settings::get_log_settings,
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_log_settings(verbosity: String) -> serde_json::Value {
    common::guard_command(
        "set_log_settings",
        serde_json::json!({ "ok": false, "error": "panic in command: set_log_settings" }),
        || log_settings::set_log_settings(verbosity),
    )
}

// ===================== diagnostics =====================
//
// 诊断包导出涉及日志读取、zip 压缩与推理基准测试（可能数十秒），
// 放到阻塞线程池执行；输出路径选择对话框单独走同步命令（主线程）。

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

// ===================== pitch_progress =====================

#[tauri::command(rename_all = "camelCase")]
pub fn get_clip_pitch_data(state: State<'_, AppState>, clip_ids: Vec<String>) -> serde_json::Value {
    {
        common::guard_command(
            "get_clip_pitch_data",
            serde_json::json!({ "ok": false, "error": "panic in command: get_clip_pitch_data" }),
            || pitch_progress::get_clip_pitch_data(state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_pitch_analysis_progress(
    state: State<'_, AppState>,
) -> Result<Option<crate::pitch_analysis::PitchProgressPayload>, String> {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_pitch_analysis_progress",
            Err("panic in command: get_pitch_analysis_progress".to_string()),
            || pitch_progress::get_pitch_analysis_progress(state),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_syllable_analysis_progress() -> Option<crate::pitch_analysis::SyllableAnalysisProgress> {
    common::guard_command("get_syllable_analysis_progress", None, || {
        pitch_progress::get_syllable_analysis_progress()
    })
}

// ===================== onnx_status =====================

#[tauri::command(rename_all = "camelCase")]
pub fn get_onnx_status() -> onnx_status::OnnxStatusPayload {
    common::guarded("get_onnx_status", onnx_status::get_onnx_status)
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_onnx_diagnostic() -> crate::nsf_hifigan_onnx::OnnxDiagnosticInfo {
    common::guarded("get_onnx_diagnostic", || {
        onnx_status::get_onnx_diagnostic_info()
    })
}

/// vslib 是否可用 —— 供前端算法列表按能力过滤（不可用时隐藏 vslib）。
#[tauri::command(rename_all = "camelCase")]
pub fn get_vslib_status() -> vslib_status::VslibStatusPayload {
    common::guarded("get_vslib_status", vslib_status::get_vslib_status)
}

#[tauri::command(rename_all = "camelCase")]
pub async fn run_vocoder_benchmark() -> Result<crate::nsf_hifigan_onnx::BenchmarkResults, String> {
    // Offload the CPU/GPU-intensive benchmark to a blocking thread so the
    // async runtime stays responsive and the UI doesn't freeze.
    tauri::async_runtime::spawn_blocking(onnx_status::run_vocoder_benchmark)
        .await
        .map_err(|e| format!("benchmark task panicked: {e}"))?
}

/// Enumerate all GPUs via NVML (Windows) or return empty list (other platforms).
///
/// 【panic 守卫】NVML 走 `libloading` 裸 FFI（加载 nvml.dll 并 unsafe 调用）；
/// 同步命令在 IPC 线程内联执行，驱动层异常 = abort 整个 App。拦成空枚举。
#[tauri::command(rename_all = "camelCase")]
pub fn get_gpu_devices() -> crate::gpu_info::GpuEnumerationResult {
    common::guard_command(
        "get_gpu_devices",
        crate::gpu_info::GpuEnumerationResult {
            devices: vec![],
            note: Some("GPU enumeration panicked".to_string()),
        },
        onnx_status::get_gpu_devices,
    )
}

/// Enumerate DirectML-compatible GPU adapters via DXGI (Windows only).
///
/// 【panic 守卫】同 `get_gpu_devices`：DXGI 枚举同样是无 catch_unwind 的裸 FFI。
#[tauri::command(rename_all = "camelCase")]
pub fn get_dml_adapters() -> crate::dml_adapters::DmlAdapterList {
    common::guard_command(
        "get_dml_adapters",
        crate::dml_adapters::DmlAdapterList {
            adapters: vec![],
            note: Some("DML adapter enumeration panicked".to_string()),
        },
        onnx_status::get_dml_adapters,
    )
}

// ===================== file_browser =====================

/// 列出目录内容。
///
/// 【为什么是 async + spawn_blocking】读目录要逐项取元数据，成本与**条目数**成正比：
/// 实测一个两万文件的目录约需 400ms。同步命令在 Tauri 里跑在主线程上，那 400ms
/// 就是整个应用的卡死（不只是面板）。与 `search_files_recursive` 同一条理由、
/// 同一种做法。
#[tauri::command(rename_all = "camelCase")]
pub async fn list_directory(
    dir_path: String,
    options: Option<file_browser::ListDirectoryOptions>,
) -> Result<Vec<file_browser::FileEntry>, String> {
    tauri::async_runtime::spawn_blocking(move || file_browser::list_directory(dir_path, options))
        .await
        .unwrap_or_else(|error| Err(format!("list directory task failed: {error}")))
}

/// 批量查询路径的存在性与类型（拖放时判断"拖进来的是不是目录"）。
///
/// 【为什么是 async + spawn_blocking】`stat` 在慢盘 / 网络盘上可能数十毫秒一条，
/// 一次拖入二十项就是数百毫秒。同步命令会把这算在应用主线程上。
#[tauri::command(rename_all = "camelCase")]
pub async fn stat_paths(paths: Vec<String>) -> Vec<file_browser::PathStat> {
    tauri::async_runtime::spawn_blocking(move || file_browser::stat_paths(paths))
        .await
        .unwrap_or_default()
}

/// 把一个或一批目录展开成"按目录分组的媒体文件清单"。
///
/// 【为什么是 async + spawn_blocking】递归枚举一个大目录树要遍历成千上万个条目；
/// 与 `list_directory` 同一条理由 —— 同步命令跑在主线程上就是整个应用卡死。
#[tauri::command(rename_all = "camelCase")]
pub async fn collect_folder_media(
    dirs: Vec<String>,
    options: Option<file_browser::CollectFolderMediaOptions>,
) -> file_browser::FolderMediaScan {
    tauri::async_runtime::spawn_blocking(move || file_browser::collect_folder_media(dirs, options))
        .await
        .unwrap_or_else(|_| file_browser::FolderMediaScan {
            groups: Vec::new(),
            total_files: 0,
            truncated: false,
            rejected: Vec::new(),
        })
}

/// 在 `parentDir` 下新建目录，返回新目录的绝对路径。
#[tauri::command(rename_all = "camelCase")]
pub fn create_directory(
    state: State<'_, AppState>,
    parent_dir: String,
    name: String,
) -> Result<String, String> {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "create_directory",
            Err("panic in command: create_directory".to_string()),
            || {
                file_browser::create_directory(
                    parent_dir,
                    name,
                    state.config_dir.get().map(|p| p.as_path()),
                )
            },
        )
    }
}

/// 把 `path` 重命名为同目录下的 `newName`，返回新路径。
#[tauri::command(rename_all = "camelCase")]
pub fn rename_path(
    state: State<'_, AppState>,
    path: String,
    new_name: String,
) -> Result<String, String> {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "rename_path",
            Err("panic in command: rename_path".to_string()),
            || {
                file_browser::rename_path(
                    path,
                    new_name,
                    state.config_dir.get().map(|p| p.as_path()),
                )
            },
        )
    }
}

/// 把一批路径移入回收站（`permanent` 为真时永久删除）。
///
/// 【为什么是 async + spawn_blocking】移入回收站要走系统 shell 接口，删一个大目录
/// 可能耗时数秒；同步命令会把这数秒算在应用主线程上。
///
/// 【为什么返回 `Result<Value, String>` 而不是裸 `Value`】Tauri 要求 async 命令必须
/// 返回 `Result`。逐条失败仍放在 JSON 里（`ok:false` + `error`）—— 那属于"命令执行
/// 成功但结果有失败项"，不是命令本身失败；只有线程池 join 失败才走 `Err`。
#[tauri::command(rename_all = "camelCase")]
pub async fn delete_paths(
    state: State<'_, AppState>,
    paths: Vec<String>,
    permanent: bool,
) -> Result<serde_json::Value, String> {
    // `State` 不能跨线程，先把配置目录取成拥有所有权的 PathBuf。
    let config_dir = state.config_dir.get().cloned();
    tauri::async_runtime::spawn_blocking(move || {
        file_browser::delete_paths(paths, permanent, config_dir.as_deref())
    })
    .await
    .map_err(|error| format!("delete task failed: {error}"))
}

#[tauri::command(rename_all = "camelCase")]
pub async fn get_audio_file_info(file_path: String) -> Result<file_browser::AudioFileInfo, String> {
    // 【为什么不是同步命令】缺少时长元数据的媒体（MPEG-TS、部分 MKV/AVI）要
    // 遍历整条 packet 流来测量时长（与 get_media_audio_streams 同类），同步
    // 命令会在 WebView IPC 线程（即 UI 主线程）内联执行，大文件直接冻结窗口。
    // 卸载到阻塞线程池；panic 由 JoinError 收敛成 Err，不再越过 FFI 边界。
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "get_audio_file_info",
            Err("panic in command: get_audio_file_info".to_string()),
            || file_browser::get_audio_file_info(file_path),
        )
    })
    .await
    .map_err(|error| format!("audio info task failed: {error}"))?
}

#[tauri::command(rename_all = "camelCase")]
pub async fn get_media_audio_streams(
    file_path: String,
) -> Result<Vec<crate::media::MediaAudioStream>, String> {
    // 缺少时长元数据的大视频需要遍历整个 packet 流来测量时长，
    // 卸载到阻塞线程池，避免主线程卡顿。
    tauri::async_runtime::spawn_blocking(move || file_browser::list_media_audio_streams(file_path))
        .await
        .map_err(|e| format!("media stream task failed: {e}"))?
}

#[tauri::command(rename_all = "camelCase")]
pub async fn read_audio_preview(
    file_path: String,
    max_frames: Option<u32>,
) -> Result<file_browser::AudioPreviewData, String> {
    // 预览要解码音频前缀（最多约 48 万帧 ≈ 4MB PCM）：同步命令会冻结 UI，
    // 卸载到阻塞线程池（与其余解码类命令一致）。
    tauri::async_runtime::spawn_blocking(move || {
        file_browser::read_audio_preview(file_path, max_frames)
    })
    .await
    .map_err(|e| format!("read_audio_preview task failed: {e}"))?
}

#[tauri::command(rename_all = "camelCase")]
pub async fn search_files_recursive(
    dir_path: String,
    query: String,
    options: Option<crate::search::SearchOptions>,
) -> Result<Vec<file_browser::FileEntry>, String> {
    // 深层目录树的递归遍历可能耗时较长，放到阻塞线程池避免冻结主线程。
    tauri::async_runtime::spawn_blocking(move || {
        file_browser::search_files_recursive(dir_path, query, options)
    })
    .await
    .unwrap_or_else(|error| Err(format!("search task failed: {error}")))
}

/// 在系统文件管理器中定位一批路径（文件多选高亮；全是目录时打开第一个）。
///
/// 与 `reveal_export_paths` 共用同一实现 —— 后者是"导出产物"场景的入口，本命令是
/// 文件浏览器右键菜单的入口。名字不同是因为调用点想读起来是对的，行为必须一致。
#[tauri::command(rename_all = "camelCase")]
pub fn reveal_paths_in_file_manager(
    app: tauri::AppHandle,
    paths: Vec<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "reveal_paths_in_file_manager",
            serde_json::json!({ "ok": false, "error": "panic in command: reveal_paths_in_file_manager" }),
            || common::reveal_paths_in_file_manager(&app, paths, "no paths given"),
        )
    }
}

/// 用系统默认程序打开一个路径。
///
/// 【为什么拒绝应用自己的目录】那里只有本应用写下的东西（`imported_media`、
/// 渲染缓存、日志、配置）。"用默认程序打开"一旦覆盖到它们，就等于把"写文件"与
/// "执行文件"接成一条链：渲染进程先落一个文件，再让系统去开它。
#[tauri::command(rename_all = "camelCase")]
pub fn open_path_with_default_app(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    path: String,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "open_path_with_default_app",
            serde_json::json!({ "ok": false, "error": "panic in command: open_path_with_default_app" }),
            || {
                if file_browser::is_inside_app_dirs(
                    std::path::Path::new(&path),
                    state.config_dir.get().map(|p| p.as_path()),
                ) {
                    return serde_json::json!({ "ok": false, "error": "protected_path" });
                }
                common::open_path_with_default_app(&app, &path)
            },
        )
    }
}

/// 批量把文本转写成可检索的拉丁形态（拼音 / 罗马字 / 谚文分解）。
///
/// 前端在**建索引时**调用一次（快捷键面板的动作名、字体名），不在每次击键的
/// 路径上 —— 击键仍然走前端纯 JS 的索引匹配，保持即时性。
#[tauri::command(rename_all = "camelCase")]
pub fn transliterate(
    texts: Vec<String>,
    options: Option<crate::search::SearchOptions>,
) -> Vec<crate::search::TranslitResult> {
    common::guarded("transliterate", || {
        crate::search::transliterate_batch(&texts, &options.unwrap_or_default())
    })
}

// ===================== vocalshifter =====================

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

// ===================== reaper =====================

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

// ===================== cache =====================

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

// ===================== processor_caps =====================

#[tauri::command(rename_all = "camelCase")]
pub fn get_processor_params(algo: String) -> Vec<processor_caps::ParamDescriptorDto> {
    common::guarded("get_processor_params", || {
        processor_caps::get_processor_params(algo)
    })
}

// ===================== midi =====================

#[tauri::command(rename_all = "camelCase")]
pub fn get_midi_tracks(
    state: State<'_, AppState>,
    midi_path: String,
    clipboard_guid: Option<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_midi_tracks",
            serde_json::json!({ "ok": false, "error": "panic in command: get_midi_tracks" }),
            || midi::get_midi_tracks(state.inner(), midi_path, clipboard_guid),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn read_midi_clipboard_to_memory(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "read_midi_clipboard_to_memory",
            serde_json::json!({ "ok": false, "error": "panic in command: read_midi_clipboard_to_memory" }),
            || midi::read_midi_clipboard_to_memory(state.inner()),
        )
    }
}

/// 导入 MIDI 到参数线（pitch）。`selectionRanges` 为参数编辑器多选区：
/// 音符对齐首段起点，且只写入落在任一段内的帧（断层保持原值）。
#[tauri::command(rename_all = "camelCase")]
pub fn import_midi_to_pitch(
    state: State<'_, AppState>,
    midi_path: String,
    track_indices: Vec<usize>,
    selection_ranges: Option<Vec<param_selection_window::SelectionFrameRange>>,
    fill_gaps: Option<bool>,
    note_bpm_mode: Option<String>,
    specified_bpm: Option<f64>,
    import_midi_bpm_as_project: Option<bool>,
    clipboard_guid: Option<String>,
    close_leading_gap: Option<bool>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "import_midi_to_pitch",
            serde_json::json!({ "ok": false, "error": "panic in command: import_midi_to_pitch" }),
            || {
                midi::import_midi_to_pitch(
                    state.inner(),
                    midi_path,
                    track_indices,
                    selection_ranges,
                    fill_gaps,
                    note_bpm_mode,
                    specified_bpm,
                    import_midi_bpm_as_project,
                    clipboard_guid,
                    close_leading_gap,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn import_midi_as_clip(
    state: State<'_, AppState>,
    midi_path: String,
    track_indices: Vec<usize>,
    track_id: Option<String>,
    start_sec: f64,
    fill_gaps: Option<bool>,
    multi_track_merge: Option<bool>,
    note_bpm_mode: Option<String>,
    specified_bpm: Option<f64>,
    import_midi_bpm_as_project: Option<bool>,
    clipboard_guid: Option<String>,
    close_leading_gap: Option<bool>,
    import_midi_as_tempo_map: Option<bool>,
    import_midi_tempo: Option<bool>,
    import_midi_time_signature: Option<bool>,
    import_midi_key_signature: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "import_midi_as_clip",
            common::timeline_error_payload("panic in command: import_midi_as_clip"),
            || {
                midi::import_midi_as_clip(
                    state.inner(),
                    midi_path,
                    track_indices,
                    track_id,
                    start_sec,
                    fill_gaps,
                    multi_track_merge,
                    note_bpm_mode,
                    specified_bpm,
                    import_midi_bpm_as_project,
                    clipboard_guid,
                    close_leading_gap,
                    import_midi_as_tempo_map,
                    import_midi_tempo,
                    import_midi_time_signature,
                    import_midi_key_signature,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn replace_midi_clip_data(
    state: State<'_, AppState>,
    clip_id: String,
    midi_path: String,
    track_indices: Vec<usize>,
    fill_gaps: Option<bool>,
    note_bpm_mode: Option<String>,
    specified_bpm: Option<f64>,
    import_midi_bpm_as_project: Option<bool>,
    clipboard_guid: Option<String>,
    close_leading_gap: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "replace_midi_clip_data",
            common::timeline_error_payload("panic in command: replace_midi_clip_data"),
            || {
                midi::replace_midi_clip_data(
                    state.inner(),
                    clip_id,
                    midi_path,
                    track_indices,
                    fill_gaps,
                    note_bpm_mode,
                    specified_bpm,
                    import_midi_bpm_as_project,
                    clipboard_guid,
                    close_leading_gap,
                )
            },
        )
    }
}

// ===================== midi_export =====================

#[tauri::command(rename_all = "camelCase")]
pub async fn export_pitch_to_midi(
    app: tauri::AppHandle,
    request: midi_export::MidiExportRequest,
) -> serde_json::Value {
    // 音高导出可能触发 FCPE 分析（长素材数分钟）：必须在阻塞线程池执行，
    // 否则同步命令会占住主线程、冻结 UI 与其余 IPC。
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        // 快照时间线：短锁克隆后**立即释放**。导出可能触发 FCPE 音高分析（长素材
        // 可达数分钟），在锁内跑完会冻结所有命令与 UI 轮询。
        // 毒化恢复与本仓其余锁访问同一策略（见 hifishifter-plugin-core/src/sync.rs
        // 的说明）：一次 panic 不应让这条命令此后永久失败。
        let timeline = state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        midi_export::export_pitch_to_midi(&timeline, request)
    })
    .await
    {
        Ok(payload) => payload,
        Err(e) => serde_json::json!({
            "ok": false,
            "error": format!("export_pitch_to_midi join failed: {e}"),
        }),
    }
}

// ===================== ui_settings =====================

/// 读设置并下发到进程级消费方。取值与进程内值不一致时（换设备后首启等），
/// `apply` 会重建 ORT 会话（CoreML 单模型 0.4~1.2s）—— 前端挂载即调本命令，
/// 同步执行会把首帧卡在主线程上。放阻塞线程池；磁盘 JSON 很小，代价可忽略。
#[tauri::command(rename_all = "camelCase")]
pub async fn get_ui_settings(app: tauri::AppHandle) -> crate::config::UiSettings {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        ui_settings::get_ui_settings(state)
    })
    .await
    {
        Ok(result) => result,
        Err(join_error) => {
            log::error!("get_ui_settings join failed: {join_error}");
            crate::config::UiSettings::default()
        }
    }
}

/// 合并、落盘并下发设置；EP/拉伸算法变化时还会失效全部 clip 缓存、重建时间线
/// 快照与节拍器响点表 —— 同 `get_ui_settings` 的理由放阻塞线程池执行。
#[tauri::command(rename_all = "camelCase")]
pub async fn save_ui_settings(
    app: tauri::AppHandle,
    settings: serde_json::Value,
) -> serde_json::Value {
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        ui_settings::save_ui_settings(state, settings)
    })
    .await
    {
        Ok(result) => result,
        Err(join_error) => serde_json::json!({
            "ok": false,
            "error": format!("Failed to join save-settings task: {join_error}"),
        }),
    }
}

// ── 前端偏好（原 localStorage 的 `hifishifter.*` 键）──────────────────────
//
// 【为什么 App 也要走这条通道】这些偏好原先只写在 App 自己的 localStorage 里，
// 插件读不到 —— 于是"在 App 里调好的外观与快捷键"进插件就没了。两边写同一份
// 配置文件后，偏好随用户走而不是随形态走。localStorage 退化为本地缓存
// （见 frontend/src/services/uiStorage.ts）。

#[tauri::command(rename_all = "camelCase")]
pub fn ui_kv_dump(state: State<'_, AppState>) -> std::collections::BTreeMap<String, String> {
    common::guarded("ui_kv_dump", || ui_settings::ui_kv_dump(state))
}

#[tauri::command(rename_all = "camelCase")]
pub fn ui_kv_put(
    state: State<'_, AppState>,
    patch: std::collections::BTreeMap<String, String>,
) -> std::collections::BTreeMap<String, String> {
    common::guarded("ui_kv_put", || ui_settings::ui_kv_put(state, patch))
}

#[tauri::command(rename_all = "camelCase")]
pub fn ui_kv_delete(
    state: State<'_, AppState>,
    keys: Vec<String>,
) -> std::collections::BTreeMap<String, String> {
    common::guarded("ui_kv_delete", || ui_settings::ui_kv_delete(state, keys))
}
