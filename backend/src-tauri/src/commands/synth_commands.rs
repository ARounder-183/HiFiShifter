// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/synth.rs。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State};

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
