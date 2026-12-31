// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/formant.rs。
//
// 源共振峰分析涉及音频解码 + LPC 逐帧计算，走 spawn_blocking 避免阻塞 UI。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State};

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
