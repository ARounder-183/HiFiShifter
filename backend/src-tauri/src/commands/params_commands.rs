// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/params.rs。
use super::*;
use crate::state::AppState;
use tauri::State;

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
