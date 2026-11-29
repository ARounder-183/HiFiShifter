// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/pitch_progress.rs。
use super::*;
use crate::state::AppState;
use tauri::State;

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
