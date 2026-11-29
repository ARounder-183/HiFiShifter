// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/midi_export.rs。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State};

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
