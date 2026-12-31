// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/syllable.rs。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State};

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

/// 取消在飞的音节分析（层关闭 / 切换根轨时由前端调用）。
///
/// 【为什么 Tauri 也要有】前端 `timeline.ts` 在每个宿主都发 `cancel_clip_syllable_analysis`；
/// 插件侧一直有，独立 APP 没有 ⇒ `Command cancel_clip_syllable_analysis not found`。
#[tauri::command(rename_all = "camelCase")]
pub fn cancel_clip_syllable_analysis() -> serde_json::Value {
    hifishifter_kernel::pitch_analysis::cancel_syllable_analysis();
    serde_json::json!({"ok": true})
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
    clip_id: Option<String>,
    clip_ids: Option<Vec<String>>,
) -> Result<serde_json::Value, String> {
    let batched = clip_ids.is_some();
    let ids = clip_ids.unwrap_or_else(|| clip_id.into_iter().collect());
    if ids.is_empty() || ids.len() > 512 {
        return Err("clipId or clipIds (1..=512) required".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        if batched {
            let results = syllable::analyze_clip_syllables_batch(state, ids)?;
            Ok(serde_json::json!({"results": results}))
        } else {
            let reply = syllable::analyze_clip_syllables(state, ids.into_iter().next().unwrap())?;
            serde_json::to_value(reply).map_err(|error| error.to_string())
        }
    })
    .await
    .map_err(|e| format!("syllable analysis worker failed: {e}"))?
}
