// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/ui_settings.rs。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State};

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
