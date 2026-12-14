// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/core.rs。
use super::*;
use crate::state::AppState;
use tauri::State;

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

/// 撤销 / 重做一步 —— 前端唯一的历史步进入口（与插件侧同名、同参）。
///
/// 【为什么必须有】`1b5c02dd6` 把前端全部撤销改成了 `history_step`，但独立 APP 的
/// Tauri handler 表仍只有 `undo_timeline` / `redo_timeline`：每一次 Ctrl+Z 都是
/// `Command history_step not found`。两个宿主（Tauri / plugin）必须回答同一张表。
#[tauri::command(rename_all = "camelCase")]
pub fn history_step(state: State<'_, AppState>, delta: i64) -> crate::models::TimelineStatePayload {
    {
        common::guard_command(
            "history_step",
            common::timeline_error_payload("panic in command: history_step"),
            || match delta {
                -1 => state.undo_timeline(),
                1 => state.redo_timeline(),
                _ => common::timeline_error_payload("history step delta must be non-zero"),
            },
        )
    }
}

/// 跳到「操作记录」中的第 `position` 个状态（与插件侧 `history_seek` 同参）。
#[tauri::command(rename_all = "camelCase")]
pub fn history_seek(
    state: State<'_, AppState>,
    position: usize,
) -> crate::models::TimelineStatePayload {
    {
        common::guard_command(
            "history_seek",
            common::timeline_error_payload("panic in command: history_seek"),
            || state.set_history_position(position, crate::state::HistoryJumpIntent::Jump),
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
