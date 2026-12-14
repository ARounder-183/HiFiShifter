use super::voicebank;
use crate::state::AppState;

#[tauri::command]
pub async fn voicebank_scan(directory: String) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || voicebank::scan(directory))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn voicebank_save(
    directory: String,
    relative: String,
    document: serde_json::Value,
    revision: u64,
) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        voicebank::save(directory, relative, document, revision)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn voicebank_audio(path: String) -> Result<serde_json::Value, String> {
    tauri::async_runtime::spawn_blocking(move || voicebank::audio(path))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn voicebank_import(
    app: tauri::AppHandle,
    parts: Vec<voicebank::ImportPart>,
    track_id: Option<String>,
    target: f64,
    advance: bool,
    previous_clip_id: Option<String>,
    advance_to: Option<f64>,
) -> Result<crate::models::TimelineStatePayload, String> {
    use tauri::Manager;
    tauri::async_runtime::spawn_blocking(move || {
        voicebank::import(
            app.state::<AppState>(),
            parts,
            track_id,
            target,
            advance,
            previous_clip_id,
            advance_to,
        )
    })
    .await
    .map_err(|e| e.to_string())?
}
