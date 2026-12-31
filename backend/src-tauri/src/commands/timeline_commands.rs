// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/timeline.rs。
use super::*;
use crate::state::AppState;
use tauri::{Manager, State};

#[tauri::command(rename_all = "camelCase")]
pub async fn import_audio_item(
    app: tauri::AppHandle,
    audio_path: String,
    track_id: Option<Option<String>>,
    start_sec: Option<f64>,
    media_audio_stream_index: Option<usize>,
) -> crate::models::TimelineStatePayload {
    // 导入大文件（大视频抽轨 / 大音频全量解码预览）耗时明显，
    // 卸载到阻塞线程池执行，避免同步命令在主线程上冻结前端。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::import_audio_item(
            state,
            audio_path,
            track_id,
            start_sec,
            media_audio_stream_index,
        )
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!("import task failed: {error}"))
    });
    // 同步判定对**容器**素材用的是一个很短的解码预算（导入不能卡住命令线程），
    // 长文件因此只拿到"未定论"。这里补一轮完整预算的后台扫描把它收敛掉 ——
    // 否则那个折叠要等到下次打开工程才发生。
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub async fn import_audio_bytes(
    app: tauri::AppHandle,
    file_name: String,
    base64_data: String,
    track_id: Option<Option<String>>,
    start_sec: Option<f64>,
) -> crate::models::TimelineStatePayload {
    // base64 解码 + 落盘 + 导入解析都可能较慢，同样放到阻塞线程池。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::import_audio_bytes(state, file_name, base64_data, track_id, start_sec)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!("import task failed: {error}"))
    });
    // 同 `import_audio_item`：把同步判定的短预算结论交给完整预算的后台扫描收敛。
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub fn add_track(
    state: State<'_, AppState>,
    name: Option<String>,
    parent_track_id: Option<String>,
    index: Option<usize>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "add_track",
            common::timeline_error_payload("panic in command: add_track"),
            || timeline::add_track(state, name, parent_track_id, index),
        )
    }
}

/// 批量建出一整棵轨道子树（目录导入的"为每个文件夹创建轨道组"）。
///
/// 【为什么返回 `Value` 而不是 `TimelineStatePayload`】除了时间轴快照，还要回传
/// 新建轨道的 id —— 前端要把每个媒体文件导到对应的子轨道上，而 `add_track` 系列
/// 向来不回传 id（前端只能靠"前后 id 集合求差"反推，那在批量场景里是 O(N²)）。
#[tauri::command(rename_all = "camelCase")]
pub async fn add_track_tree(
    app: tauri::AppHandle,
    nodes: Vec<crate::state::TrackTreeNode>,
    insert_index: Option<usize>,
) -> serde_json::Value {
    /*
     * 【为什么是 async + spawn_blocking】这条命令要锁时间线、整份克隆给音频引擎、
     * 再构建一份**全量**载荷（每条 clip 的完整 MIDI 音符数组都在里面）。目录导入
     * 一次建几十条轨道时，这些工作全部落在那条同时跑窗口消息泵的 IPC 线程上。
     *
     * 任务边界同时把 panic 收成 JoinError（等价于原来的 guard_command 语义）。
     */
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::AddTrack);
        let created_track_ids = tl.add_track_tree(&nodes, insert_index);
        state.audio_engine.update_timeline(tl.clone());
        let mut payload = state.timeline_payload(&tl);
        payload.project = Some(state.project_meta_payload());
        serde_json::json!({
            "timeline": payload,
            "createdTrackIds": created_track_ids,
        })
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({ "ok": false, "error": format!("add_track_tree task failed: {error}") })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn remove_track(
    state: State<'_, AppState>,
    track_id: String,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "remove_track",
            common::timeline_error_payload("panic in command: remove_track"),
            || timeline::remove_track(state, track_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn duplicate_track(
    state: State<'_, AppState>,
    track_id: String,
    parent_track_id: Option<String>,
    target_index: Option<usize>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "duplicate_track",
            common::timeline_error_payload("panic in command: duplicate_track"),
            || timeline::duplicate_track(state, track_id, parent_track_id, target_index),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn move_track(
    state: State<'_, AppState>,
    track_id: String,
    target_index: usize,
    parent_track_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "move_track",
            common::timeline_error_payload("panic in command: move_track"),
            || timeline::move_track(state, track_id, target_index, parent_track_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_track_state(
    state: State<'_, AppState>,
    track_id: String,
    muted: Option<bool>,
    solo: Option<bool>,
    volume: Option<f32>,
    compose_enabled: Option<bool>,
    pitch_analysis_algo: Option<String>,
    color: Option<String>,
    name: Option<String>,
    preview_gesture_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_track_state",
            common::timeline_error_payload("panic in command: set_track_state"),
            || {
                timeline::set_track_state(
                    state,
                    track_id,
                    muted,
                    solo,
                    volume,
                    compose_enabled,
                    pitch_analysis_algo,
                    color,
                    name,
                    preview_gesture_id,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn select_track(
    state: State<'_, AppState>,
    track_id: String,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "select_track",
            common::timeline_error_payload("panic in command: select_track"),
            || timeline::select_track(state, track_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_project_length(
    state: State<'_, AppState>,
    project_sec: f64,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_project_length",
            common::timeline_error_payload("panic in command: set_project_length"),
            || timeline::set_project_length(state, project_sec),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_track_summary(
    state: State<'_, AppState>,
    track_id: Option<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_track_summary",
            serde_json::json!({ "ok": false, "error": "panic in command: get_track_summary" }),
            || timeline::get_track_summary(state, track_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn add_clip(
    app: tauri::AppHandle,
    track_id: Option<String>,
    name: Option<String>,
    start_sec: Option<f64>,
    length_sec: Option<f64>,
    source_path: Option<String>,
) -> crate::models::TimelineStatePayload {
    // 智能模式下会在**读取 timeline 锁之前**解码音频判定声道；即便是短预算，
    // 在慢盘/网络盘上也可能耗掉数百毫秒。同步命令跑在主线程会把整个前端冻住
    // （连加载动画都转不动），因此卸载到阻塞线程池 —— 与 import_audio_item
    // 同一模式。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::add_clip(state, track_id, name, start_sec, length_sec, source_path)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!("add clip task failed: {error}"))
    });
    // 判定用的是短容器预算，长素材只拿到"待定"：补一轮完整预算的后台扫描收敛。
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub async fn create_clips_bulk(
    app: tauri::AppHandle,
    payload: crate::state::CreateClipsBulkPayload,
) -> crate::models::TimelineStatePayload {
    // 同上：模板的声道判定要解码音频（按来源路径分组后解码量只与文件数成正比），
    // 但这仍是锁外的磁盘 IO，不能占着主线程。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::create_clips_bulk(state, payload)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!(
            "create clips task failed: {error}"
        ))
    });
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub fn remove_clip(
    state: State<'_, AppState>,
    clip_id: String,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "remove_clip",
            common::timeline_error_payload("panic in command: remove_clip"),
            || timeline::remove_clip(state, clip_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn remove_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "remove_clips",
            common::timeline_error_payload("panic in command: remove_clips"),
            || timeline::remove_clips(state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn move_clip(
    state: State<'_, AppState>,
    clip_id: String,
    start_sec: f64,
    track_id: Option<String>,
    move_linked_params: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "move_clip",
            common::timeline_error_payload("panic in command: move_clip"),
            || {
                timeline::move_clip(
                    state.inner(),
                    clip_id,
                    start_sec,
                    track_id,
                    move_linked_params,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn move_clips(
    state: State<'_, AppState>,
    moves: Vec<crate::state::MoveClipPayload>,
    move_linked_params: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "move_clips",
            common::timeline_error_payload("panic in command: move_clips"),
            || timeline::move_clips(state.inner(), moves, move_linked_params),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_clip_linked_params(state: State<'_, AppState>, clip_id: String) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_clip_linked_params",
            serde_json::json!({ "ok": false, "error": "panic in command: get_clip_linked_params" }),
            || timeline::get_clip_linked_params(state, clip_id),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn apply_clip_linked_params(
    state: State<'_, AppState>,
    clip_id: String,
    linked_params: crate::state::LinkedParamCurvesPayload,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "apply_clip_linked_params",
            common::timeline_error_payload("panic in command: apply_clip_linked_params"),
            || timeline::apply_clip_linked_params(state, clip_id, linked_params),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
#[allow(clippy::too_many_arguments)]
pub fn set_clip_state(
    state: State<'_, AppState>,
    clip_id: String,
    name: Option<String>,
    start_sec: Option<f64>,
    length_sec: Option<f64>,
    // 【名字必须带层】Take 级增益（take 属性面板；REAPER 的 take `D_VOL`）。
    // 此前叫裸 `gain`，而 item 级增益也走同一个字段名 —— 写入层与显示层错位，
    // 现场留下 `gain=4.0 expected 1.0` 与 `gain=1.0 expected 4.0` 这对镜像读数。
    take_gain: Option<f32>,
    muted: Option<bool>,
    source_start_sec: Option<f64>,
    source_end_sec: Option<f64>,
    playback_rate: Option<f32>,
    clip_playback_rate: Option<f32>,
    reversed: Option<bool>,
    loop_enabled: Option<bool>,
    snap_offset_sec: Option<f64>,
    fade_in_sec: Option<f64>,
    fade_out_sec: Option<f64>,
    fade_in_shape: Option<f64>,
    fade_out_shape: Option<f64>,
    fade_in_dir: Option<f64>,
    fade_out_dir: Option<f64>,
    auto_fade_in_sec: Option<f64>,
    auto_fade_out_sec: Option<f64>,
    color: Option<String>,
    formant_morph: Option<crate::state::ClipFormantMorph>,
    checkpoint: Option<bool>,
    fade_in_s: Option<f64>,
    fade_out_s: Option<f64>,
    // 【为什么追加在最后】Tauri 命令按位次映射前端的位置参数。插在中间会让其后
    // 每一个参数整体错位一格（历史已发生过同类事故）。
    item_gain: Option<f32>,
) -> crate::models::TimelineStatePayload {
    // 【panic 守卫】每次剪辑编辑的热路径（patch + 波纹推移 + 缓存失效，逻辑
    // 相当复杂）—— 同步命令在 WebView IPC 线程内联执行，panic = abort 整个
    // App。拦成 timeline 的失败 payload（错误走 missing_files，前端惯例见
    // common::timeline_error_payload 的说明）。
    common::guard_command(
        "set_clip_state",
        common::timeline_error_payload("panic in command: set_clip_state"),
        move || {
            timeline::set_clip_state(
                state,
                clip_id,
                name,
                start_sec,
                length_sec,
                take_gain,
                muted,
                source_start_sec,
                source_end_sec,
                playback_rate,
                clip_playback_rate,
                reversed,
                loop_enabled,
                snap_offset_sec,
                fade_in_sec,
                fade_out_sec,
                fade_in_shape,
                fade_out_shape,
                fade_in_dir,
                fade_out_dir,
                auto_fade_in_sec,
                auto_fade_out_sec,
                color,
                formant_morph,
                checkpoint,
                fade_in_s,
                fade_out_s,
                item_gain,
            )
        },
    )
}

#[tauri::command(rename_all = "camelCase")]
pub async fn set_clips_state_bulk(
    app: tauri::AppHandle,
    updates: Vec<crate::state::BulkClipStatePatch>,
    checkpoint: Option<bool>,
    preview_gesture_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    /*
     * 【为什么是 async + spawn_blocking】这是 **Slip 的提交路径**：锁时间线、应用
     * N 条 patch、整份克隆给音频引擎、再构建作用域载荷。115 秒 MIDI Take 的那次
     * 崩溃里，第二次提交之后日志一行都没有了 —— 因为执行它的正是那条要写日志的
     * 线程（同步命令在 WebView IPC 线程内联执行，而那条线程就是窗口消息泵）。
     *
     * 挪到阻塞线程池之后，主线程只做 marshal。任务边界同时把 panic 收成
     * JoinError（等价于原来的 guard_command 语义）。
     *
     * 【顺序语义不变】前端逐个 await；写入仍由时间线互斥锁串行化，乱序回包由
     * 载荷的 `revision` 仲裁（见 `applyTimelineState`）。
     */
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::set_clips_state_bulk(&state, updates, checkpoint, preview_gesture_id)
    })
    .await
    .unwrap_or_else(|error| {
        common::timeline_error_payload(&format!("set_clips_state_bulk task failed: {error}"))
    })
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_clip_active_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_clip_active_take",
            common::timeline_error_payload("panic in command: set_clip_active_take"),
            || timeline::set_clip_active_take(state, clip_id, take_id, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn cycle_clip_takes(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    direction: Option<i32>,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "cycle_clip_takes",
            common::timeline_error_payload("panic in command: cycle_clip_takes"),
            || timeline::cycle_clip_takes(state, clip_ids, direction.unwrap_or(1), checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn pack_clips_into_takes(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "pack_clips_into_takes",
            common::timeline_error_payload("panic in command: pack_clips_into_takes"),
            || timeline::pack_clips_into_takes(state, clip_ids, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn explode_clip_takes(
    state: State<'_, AppState>,
    clip_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "explode_clip_takes",
            common::timeline_error_payload("panic in command: explode_clip_takes"),
            || timeline::explode_clip_takes(state, clip_id, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn duplicate_clip_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "duplicate_clip_take",
            common::timeline_error_payload("panic in command: duplicate_clip_take"),
            || timeline::duplicate_clip_take(state, clip_id, take_id, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn remove_clip_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "remove_clip_take",
            common::timeline_error_payload("panic in command: remove_clip_take"),
            || timeline::remove_clip_take(state, clip_id, take_id, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn rename_clip_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    name: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "rename_clip_take",
            common::timeline_error_payload("panic in command: rename_clip_take"),
            || timeline::rename_clip_take(state, clip_id, take_id, name, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_clip_take_reversed(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    reversed: bool,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_clip_take_reversed",
            common::timeline_error_payload("panic in command: set_clip_take_reversed"),
            || timeline::set_clip_take_reversed(state, clip_id, take_id, reversed, checkpoint),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_clip_take_channel_mode(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    channel_mode: i32,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "set_clip_take_channel_mode",
            common::timeline_error_payload("panic in command: set_clip_take_channel_mode"),
            || {
                timeline::set_clip_take_channel_mode(
                    state,
                    clip_id,
                    take_id,
                    channel_mode,
                    checkpoint,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn scan_and_convert_fake_stereo(
    app: tauri::AppHandle,
    clip_ids: Option<Vec<String>>,
    dry_run: Option<bool>,
) -> crate::models::FakeStereoScanPayload {
    // 整工程扫描会逐 take 解码音频（数十个 take × 数 MB 的解码 + 比对），
    // 同步命令跑在主线程上会把前端整个冻住（连加载动画都转不动）。
    // 卸载到阻塞线程池执行，与 import_audio_item 同一模式。
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::scan_and_convert_fake_stereo(state, clip_ids, dry_run)
    })
    .await
    .unwrap_or_else(|error| crate::models::FakeStereoScanPayload {
        ok: false,
        scanned: 0,
        converted: 0,
        pending: 0,
        entries: Vec::new(),
        pending_files: Some(vec![format!("scan task failed: {error}")]),
        eligibility: crate::models::FakeStereoScanEligibility::default(),
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn add_clip_take_from_media(
    app: tauri::AppHandle,
    clip_id: String,
    source_path: String,
    name: Option<String>,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    // 同上：换源 / 加 take 会在锁外做声道判定（可能解码音频），卸载到阻塞线程池。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::add_clip_take_from_media(state, clip_id, source_path, name, checkpoint)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!("add take task failed: {error}"))
    });
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub async fn import_media_files_as_takes(
    app: tauri::AppHandle,
    paths: Vec<String>,
    track_id: Option<String>,
    start_sec: Option<f64>,
) -> crate::models::TimelineStatePayload {
    // 多文件导入会逐个头探测 + 声道策略判定（smart 模式下可能解码音频）：
    // 同步命令在主线程执行会冻结 UI，卸载到阻塞线程池（同 import_audio_item 系列）。
    let scan_handle = app.clone();
    let payload = tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        timeline::import_media_files_as_takes(state, paths, track_id, start_sec)
    })
    .await
    .unwrap_or_else(|error| {
        // join 失败负载统一走 timeline_error_payload（created_clip_ids 等字段
        // 的取值此前与它不一致：None vs Some(vec![]) 两套并存）。
        crate::commands::common::timeline_error_payload(&format!(
            "import media files task failed: {error}"
        ))
    });
    // 同 `import_audio_item`：容器素材的同步判定用的是短解码预算，长文件只拿到
    // "未定论"，这里补一轮完整预算的后台扫描把它收敛掉。
    crate::commands::channel_scan::request_channel_scan(&scan_handle);
    payload
}

#[tauri::command(rename_all = "camelCase")]
pub fn duplicate_clips_bulk(
    state: State<'_, AppState>,
    payload: crate::state::DuplicateClipsBulkPayload,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "duplicate_clips_bulk",
            common::timeline_error_payload("panic in command: duplicate_clips_bulk"),
            || timeline::duplicate_clips_bulk(state, payload),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn replace_clip_source(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    new_source_path: String,
    replace_same_source: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "replace_clip_source",
            common::timeline_error_payload("panic in command: replace_clip_source"),
            || timeline::replace_clip_source(state, clip_ids, new_source_path, replace_same_source),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn check_source_files_changed(
    app: tauri::AppHandle,
) -> crate::models::CheckSourceFilesChangedPayload {
    // 【为什么必须异步 + 阻塞池】前端在窗口每次重新聚焦时调用；实现虽然已经
    // 两段式（锁内只克隆清单、IO 在锁外），但同步命令会把 exists/metadata/
    // 指纹读取跑在 WebView IPC 线程上 —— 断连/冷缓存的网络盘上一次 exists()
    // 就能卡住数秒。卸载到阻塞线程池；panic 由 JoinError 收敛为空结果，
    // 等价旧 guard_command 的遏制语义。
    match tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        common::guarded("check_source_files_changed", || {
            timeline::check_source_files_changed(state)
        })
    })
    .await
    {
        Ok(result) => result,
        Err(_) => {
            <crate::models::CheckSourceFilesChangedPayload as common::PanicFallback>::panic_fallback(
            )
        }
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn search_source_file_replacements(
    state: State<'_, AppState>,
    folder_path: String,
    clip_ids: Vec<String>,
    search_mode: crate::models::SearchSourceFileMode,
) -> Result<crate::models::SearchSourceFileMatchesPayload, String> {
    timeline::search_source_file_replacements(state, folder_path, clip_ids, search_mode).await
}

#[tauri::command(rename_all = "camelCase")]
pub fn split_clip(
    state: State<'_, AppState>,
    clip_id: String,
    split_sec: f64,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "split_clip",
            common::timeline_error_payload("panic in command: split_clip"),
            || timeline::split_clip(state, clip_id, split_sec),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn split_clips_at(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    split_sec: f64,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "split_clips_at",
            common::timeline_error_payload("panic in command: split_clips_at"),
            || timeline::split_clips_at(state, clip_ids, split_sec),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub async fn analyze_clip_silence(
    app: tauri::AppHandle,
    clip_ids: Vec<String>,
    options: crate::models::SilenceDetectOptionsPayload,
) -> crate::models::SilenceAnalyzeResultPayload {
    // 逐 Take 全文件解码 + 逐 hop 分析是重活，且设置对话框的实时预览会在
    // 每次选项变化时重新调用：走 spawn_blocking，避免阻塞 UI 命令线程
    // （与 analyze_clip_formants 同款）。JoinError（任务 panic）按
    // "无报告"干跑处理。
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        silence::analyze_clip_silence(state, clip_ids, options)
    })
    .await
    .unwrap_or(crate::models::SilenceAnalyzeResultPayload {
        ok: false,
        reports: Vec::new(),
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn remove_clip_silence(
    app: tauri::AppHandle,
    clip_ids: Vec<String>,
    options: crate::models::SilenceDetectOptionsPayload,
) -> Result<crate::models::RemoveSilenceResultPayload, String> {
    // 同上：切除前的分析与几何变换都是重活，卸载到阻塞线程池。
    // 返回 Err（含任务 panic）时前端保持对话框打开并呈现失败。
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        silence::remove_clip_silence(state, clip_ids, options)
    })
    .await
    .map_err(|e| e.to_string())
}

#[tauri::command(rename_all = "camelCase")]
pub fn close_track_gaps(
    state: State<'_, AppState>,
    track_id: String,
    from_sec: f64,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "close_track_gaps",
            common::timeline_error_payload("panic in command: close_track_gaps"),
            || timeline::close_track_gaps(state, track_id, from_sec),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn glue_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "glue_clips",
            common::timeline_error_payload("panic in command: glue_clips"),
            || timeline::glue_clips(state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn group_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "group_clips",
            common::timeline_error_payload("panic in command: group_clips"),
            || {
                let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
                // 【先判后打点】不足两片（或全都已在同一组）时 `group_clips` 什么
                // 都不改，而 `checkpoint_timeline` 已经往撤销栈里塞了一步 —— 用户
                // 多按几次「编组」就要多按几次撤销才能回到上一步。判据与内核的
                // 实际写入条件一致：至少两片**存活且尚未同组**。
                let groupable = {
                    let live: Vec<&crate::state::Clip> = clip_ids
                        .iter()
                        .filter_map(|id| tl.clips.iter().find(|c| c.id == *id))
                        .collect();
                    let distinct_groups: std::collections::HashSet<Option<String>> =
                        live.iter().map(|c| c.group_id.clone()).collect();
                    live.len() >= 2 && distinct_groups.len() > 1
                };
                if !groupable {
                    let payload = state.timeline_payload(&tl);
                    drop(tl);
                    return payload;
                }
                state.checkpoint_timeline(&tl, crate::state::HistoryOp::GroupClips);
                tl.group_clips(&clip_ids);
                let payload = state.timeline_payload(&tl);
                drop(tl);
                payload
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn ungroup_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "ungroup_clips",
            common::timeline_error_payload("panic in command: ungroup_clips"),
            || {
                let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
                // 【先判后打点】所选片段一个都不在组里时，`ungroup_clips` 是空操作。
                let any_grouped = clip_ids.iter().any(|id| {
                    tl.clips
                        .iter()
                        .find(|c| c.id == *id)
                        .is_some_and(|c| c.group_id.is_some())
                });
                if !any_grouped {
                    let payload = state.timeline_payload(&tl);
                    drop(tl);
                    return payload;
                }
                state.checkpoint_timeline(&tl, crate::state::HistoryOp::UngroupClips);
                tl.ungroup_clips(&clip_ids);
                let payload = state.timeline_payload(&tl);
                drop(tl);
                payload
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn toggle_group_disabled(
    state: State<'_, AppState>,
    group_id: String,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "toggle_group_disabled",
            common::timeline_error_payload("panic in command: toggle_group_disabled"),
            || {
                let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
                state.checkpoint_timeline(&tl, crate::state::HistoryOp::ToggleGroupDisabled);
                tl.toggle_group_disabled(&group_id);
                let payload = state.timeline_payload(&tl);
                drop(tl);
                payload
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn convert_clips_to_pitch_reference(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "convert_clips_to_pitch_reference",
            common::timeline_error_payload("panic in command: convert_clips_to_pitch_reference"),
            || timeline::convert_clips_to_pitch_reference(state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn update_pitch_reference(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "update_pitch_reference",
            common::timeline_error_payload("panic in command: update_pitch_reference"),
            || timeline::update_pitch_reference(state, clip_ids),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn select_clip(
    state: State<'_, AppState>,
    clip_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "select_clip",
            common::timeline_error_payload("panic in command: select_clip"),
            || timeline::select_clip(state, clip_id),
        )
    }
}
