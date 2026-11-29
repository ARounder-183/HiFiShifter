//! 拖动增益的瞬时试听命令。
//!
//! 【为什么独立成模块】这条通道刻意**不取 timeline 锁、不 checkpoint、不返回
//! 全量 payload**：它只把手势值投递给音频 worker。若复用 set_clip_state /
//! set_clips_state_bulk，逐帧提交会克隆整份时间线、写 undo、重建快照，UI 与
//! 音频都会被拖垮。权威提交仍然只在手势结束时发生一次。

use hifishifter_kernel::engine_command::GainPreviewTarget;
use tauri::State;

use super::common;
use crate::state::AppState;

#[tauri::command(rename_all = "camelCase")]
pub fn set_gain_preview(
    state: State<'_, AppState>,
    gesture_id: String,
    seq: u64,
    targets: Vec<GainPreviewTarget>,
) -> Result<(), String> {
    // 【为什么包守卫】同步命令在 WebView IPC 线程内联执行，panic 会越过 Win32
    // 边界 abort 整个 App（docs/thread-model.md 铁律 1）。当前投递体不 panic，
    // 但守卫是结构性的：新增代码不应依赖"恰好不会 panic"。返回 `Result<(), String>`
    // 的失败形态就是把 panic 转成该通道的普通错误字符串（guard_command 会另外
    // 把 panic 记进日志）；与 commands.rs 各处的 json! fallback 一样按急切值传入。
    common::guard_command(
        "set_gain_preview",
        Err("panic in command: set_gain_preview".to_string()),
        || {
            state
                .audio_engine
                .set_gain_preview(gesture_id, seq, targets);
            Ok(())
        },
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn clear_gain_preview(state: State<'_, AppState>, gesture_id: String) -> Result<(), String> {
    common::guard_command(
        "clear_gain_preview",
        Err("panic in command: clear_gain_preview".to_string()),
        || {
            state.audio_engine.clear_gain_preview(gesture_id);
            Ok(())
        },
    )
}
