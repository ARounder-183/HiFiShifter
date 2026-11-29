// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/playback.rs。
use super::*;
use crate::state::AppState;
use tauri::State;

#[tauri::command(rename_all = "camelCase")]
pub fn set_metronome(
    state: State<'_, AppState>,
    enabled: bool,
    gain: f64,
    mode: String,
    accent: bool,
    sound: String,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_metronome",
            serde_json::json!({ "ok": false, "error": "panic in command: set_metronome" }),
            || playback::set_metronome(state, enabled, gain, mode, accent, sound),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn play_original(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "play_original",
            serde_json::json!({ "ok": false, "error": "panic in command: play_original" }),
            || {
                // 传输命令全序化（见 AppState::transport_lock 注释）：快速连续
                // 播放/暂停/停止时，Tauri 线程池的并发执行会让 stop 与 play 交错
                // （stop 杀掉刚起的播放 / play 读到写了一半的 playhead），前端状态机
                // 与引擎分裂后光标跳变。锁内工作最重的是节拍器响点表重建（毫秒级）。
                let _transport_order = state
                    .inner()
                    .transport_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                playback::play_original(state)
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn stop_audio(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "stop_audio",
            serde_json::json!({ "ok": false, "error": "panic in command: stop_audio" }),
            || {
                let _transport_order = state
                    .inner()
                    .transport_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                playback::stop_audio(state)
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_playback_state(state: State<'_, AppState>) -> crate::models::PlaybackStatePayload {
    common::guarded("get_playback_state", || {
        // 与播放/停止同一把锁：保证轮询读到的 (is_playing, base, position) 是
        // 某个传输命令完成后的完整状态，而不是 stop+play 交错的中间态。
        let _transport_order = state
            .inner()
            .transport_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        playback::get_playback_state(state)
    })
}

/// 后台预渲染：编辑操作后立即在后台开始渲染，无需等待播放。
/// 启用后，用户可在渲染进行中随时播放已渲染完成的内容。
#[tauri::command(rename_all = "camelCase")]
pub fn start_background_render(app: tauri::AppHandle) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "start_background_render",
            serde_json::json!({ "ok": false, "error": "panic in command: start_background_render" }),
            || playback::start_background_render(app),
        )
    }
}

/// 取消正在进行的后台预渲染。
#[tauri::command(rename_all = "camelCase")]
pub fn cancel_background_render(app: tauri::AppHandle) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "cancel_background_render",
            serde_json::json!({ "ok": false, "error": "panic in command: cancel_background_render" }),
            || playback::cancel_background_render(Some(&app)),
        )
    }
}
