// 命令门面（Facade）
//
// 本文件只保留三件事：
// - 模块声明：实现按域在 `commands/*.rs`，命令包装在 `commands/*_commands.rs`；
// - 宿主链接 glue：`host_link_*` 直接转 `crate::link_bridge`，没有领域模块；
// - `generate_handler!` 在 `lib.rs` 统一注册，命令名是唯一对外契约。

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

/// 互转选区段由共享编辑内核定义，独立 app 命令形状保持不变。
pub use hifishifter_kernel::editor::ConvertRange;

mod cache;
pub(crate) mod channel_scan;
pub(crate) mod clipboard;
mod common;
mod core;
mod diagnostics;
mod dialogs;
mod file_browser;
mod json_export;
mod log_settings;
mod midi;
pub mod render_stats;
// MIDI 导出已搬进内核（`hifishifter_kernel::midi_export`）：整条链路是纯粹的
// "读音高曲线 → 写文件"，ARA 插件侧要共用同一份实现，不能再留在 app 里。
pub(crate) use hifishifter_kernel::midi_export;
// REAPER 工程导出（`import/reaper_export.rs`）沿用同一套 Tempo Map 积分换算。
pub(crate) use hifishifter_kernel::midi_export::TempoTickConverter;
mod formant;
pub(crate) mod gain_preview;
mod notebook;
mod onnx_status;
mod param_blocks;
mod syllable;
// 多选区帧窗口已搬进内核（`hifishifter_kernel::editor::selection`）：MIDI 导入在
// ARA 插件侧也要用同一套语义，不能只在 App 里成立。别名保留原模块路径，调用点不动。
pub(crate) use hifishifter_kernel::editor::selection as param_selection_window;
mod params;
// 无GUI回归直接调用同一参数命令实现，避免伪造Tauri State或替换写入行为。
mod pitch_cache;
mod pitch_progress;
pub(crate) mod playback;
mod processor_caps;
pub(crate) mod project;
pub(crate) mod project_import;
pub(crate) mod project_save_commands;
mod reaper;
mod reaper_clipboard;
mod recording;
pub(crate) mod render_cancel;
pub(crate) mod render_summary;
pub(crate) mod silence;
mod synth;
mod timeline;
mod timeline_clipboard;
mod ui_settings;
pub(crate) mod undo_history_file;
mod vocalshifter;
mod vocalshifter_clipboard;
mod voicebank;
mod vslib_status;
mod waveform;

use tauri::Manager;

// 命令包装按域拆到 `commands/<domain>_commands.rs`；本门面只保留
// 模块声明、host-link glue 与对 `generate_handler!` 的导出。
pub(crate) mod cache_commands;
pub(crate) mod core_commands;
pub(crate) mod diagnostics_commands;
pub(crate) mod dialogs_commands;
pub(crate) mod file_browser_commands;
pub(crate) mod formant_commands;
pub(crate) mod log_settings_commands;
pub(crate) mod midi_commands;
pub(crate) mod midi_export_commands;
pub(crate) mod notebook_commands;
pub(crate) mod onnx_status_commands;
pub(crate) mod params_commands;
pub(crate) mod pitch_progress_commands;
pub(crate) mod playback_commands;
pub(crate) mod processor_caps_commands;
pub(crate) mod project_commands;
pub(crate) mod reaper_commands;
pub(crate) mod recording_commands;
pub(crate) mod surface_commands;
pub(crate) mod syllable_commands;
pub(crate) mod synth_commands;
pub(crate) mod timeline_clipboard_commands;
pub(crate) mod timeline_commands;
pub(crate) mod ui_settings_commands;
pub(crate) mod vocalshifter_commands;
pub(crate) mod voicebank_commands;
pub(crate) mod waveform_commands;

#[tauri::command]
pub fn get_mcp_status(app: tauri::AppHandle) -> serde_json::Value {
    common::guard_json_command("get_mcp_status", || {
        app.state::<crate::mcp::McpControl>().status()
    })
}

#[tauri::command]
pub fn set_mcp_enabled(app: tauri::AppHandle, enabled: bool) -> serde_json::Value {
    common::guard_json_command("set_mcp_enabled", || crate::mcp::set_enabled(&app, enabled))
}

#[tauri::command]
pub fn test_mcp_connection(app: tauri::AppHandle) -> serde_json::Value {
    common::guard_json_command("test_mcp_connection", || crate::mcp::test_connection(&app))
}

#[tauri::command]
pub fn get_mcp_guide_info(app: tauri::AppHandle) -> serde_json::Value {
    common::guard_json_command("get_mcp_guide_info", || crate::mcp::guide_info(&app))
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_mcp_permissions(
    app: tauri::AppHandle,
    edit_project: Option<bool>,
    control_ui: Option<bool>,
    allow_overwrite: Option<bool>,
    file_roots: Option<Vec<String>>,
) -> serde_json::Value {
    common::guard_json_command("set_mcp_permissions", || {
        crate::mcp::update_permissions(&app, edit_project, control_ui, allow_overwrite, file_roots)
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_mcp_preferences(
    app: tauri::AppHandle,
    token_enabled: Option<bool>,
    start_on_launch: Option<bool>,
    preferred_port: Option<u16>,
) -> serde_json::Value {
    common::guard_json_command("set_mcp_preferences", || {
        crate::mcp::update_preferences(&app, token_enabled, start_on_launch, preferred_port)
    })
}

#[tauri::command]
pub async fn get_mcp_view(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || crate::mcp::refresh_view(&app))
        .await
        .unwrap_or_else(|error| serde_json::json!({"ok":false,"message":error.to_string()}))
}

#[tauri::command]
pub fn acknowledge_mcp_view(app: tauri::AppHandle, revision: String) -> serde_json::Value {
    common::guard_json_command("acknowledge_mcp_view", || {
        crate::mcp::acknowledge_view(&app, revision)
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn reply_mcp_view(
    app: tauri::AppHandle,
    request_id: String,
    result: serde_json::Value,
) -> serde_json::Value {
    common::guard_json_command("reply_mcp_view", || {
        crate::mcp::reply_view(&app, request_id, result)
    })
}

// This is used by the window close handler (crate-internal), not a tauri command.
// pub(crate) use project::save_project_to_path_inner;
