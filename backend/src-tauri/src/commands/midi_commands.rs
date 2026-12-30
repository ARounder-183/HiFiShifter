// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/midi.rs。
use super::*;
use crate::state::AppState;
use tauri::State;

#[tauri::command(rename_all = "camelCase")]
pub fn get_midi_tracks(
    state: State<'_, AppState>,
    midi_path: String,
    clipboard_guid: Option<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "get_midi_tracks",
            serde_json::json!({ "ok": false, "error": "panic in command: get_midi_tracks" }),
            || midi::get_midi_tracks(state.inner(), midi_path, clipboard_guid),
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn read_midi_clipboard_to_memory(state: State<'_, AppState>) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "read_midi_clipboard_to_memory",
            serde_json::json!({ "ok": false, "error": "panic in command: read_midi_clipboard_to_memory" }),
            || midi::read_midi_clipboard_to_memory(state.inner()),
        )
    }
}

/// 导入 MIDI 到参数线（pitch）。`selectionRanges` 为参数编辑器多选区：
/// 音符对齐首段起点，且只写入落在任一段内的帧（断层保持原值）。
#[tauri::command(rename_all = "camelCase")]
pub fn import_midi_to_pitch(
    state: State<'_, AppState>,
    midi_path: String,
    track_indices: Vec<usize>,
    selection_ranges: Option<Vec<param_selection_window::SelectionFrameRange>>,
    fill_gaps: Option<bool>,
    note_bpm_mode: Option<String>,
    specified_bpm: Option<f64>,
    import_midi_bpm_as_project: Option<bool>,
    clipboard_guid: Option<String>,
    close_leading_gap: Option<bool>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "import_midi_to_pitch",
            serde_json::json!({ "ok": false, "error": "panic in command: import_midi_to_pitch" }),
            || {
                midi::import_midi_to_pitch(
                    state.inner(),
                    midi_path,
                    track_indices,
                    selection_ranges,
                    fill_gaps,
                    note_bpm_mode,
                    specified_bpm,
                    import_midi_bpm_as_project,
                    clipboard_guid,
                    close_leading_gap,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn import_midi_as_clip(
    state: State<'_, AppState>,
    midi_path: String,
    track_indices: Vec<usize>,
    track_id: Option<String>,
    start_sec: f64,
    fill_gaps: Option<bool>,
    multi_track_merge: Option<bool>,
    note_bpm_mode: Option<String>,
    specified_bpm: Option<f64>,
    import_midi_bpm_as_project: Option<bool>,
    clipboard_guid: Option<String>,
    close_leading_gap: Option<bool>,
    import_midi_as_tempo_map: Option<bool>,
    import_midi_tempo: Option<bool>,
    import_midi_time_signature: Option<bool>,
    import_midi_key_signature: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "import_midi_as_clip",
            common::timeline_error_payload("panic in command: import_midi_as_clip"),
            || {
                midi::import_midi_as_clip(
                    state.inner(),
                    midi_path,
                    track_indices,
                    track_id,
                    start_sec,
                    fill_gaps,
                    multi_track_merge,
                    note_bpm_mode,
                    specified_bpm,
                    import_midi_bpm_as_project,
                    clipboard_guid,
                    close_leading_gap,
                    import_midi_as_tempo_map,
                    import_midi_tempo,
                    import_midi_time_signature,
                    import_midi_key_signature,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn replace_midi_clip_data(
    state: State<'_, AppState>,
    clip_id: String,
    midi_path: String,
    track_indices: Vec<usize>,
    fill_gaps: Option<bool>,
    note_bpm_mode: Option<String>,
    specified_bpm: Option<f64>,
    import_midi_bpm_as_project: Option<bool>,
    clipboard_guid: Option<String>,
    close_leading_gap: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "replace_midi_clip_data",
            common::timeline_error_payload("panic in command: replace_midi_clip_data"),
            || {
                midi::replace_midi_clip_data(
                    state.inner(),
                    clip_id,
                    midi_path,
                    track_indices,
                    fill_gaps,
                    note_bpm_mode,
                    specified_bpm,
                    import_midi_bpm_as_project,
                    clipboard_guid,
                    close_leading_gap,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn import_midi_as_take(
    state: State<'_, AppState>,
    midi_path: String,
    track_indices: Vec<usize>,
    track_id: Option<String>,
    start_sec: f64,
    multi_track_merge: Option<bool>,
    note_bpm_mode: Option<String>,
    specified_bpm: Option<f64>,
    import_midi_bpm_as_project: Option<bool>,
    clipboard_guid: Option<String>,
    close_leading_gap: Option<bool>,
    midi_pitch_source: Option<bool>,
    import_midi_as_tempo_map: Option<bool>,
    import_midi_tempo: Option<bool>,
    import_midi_time_signature: Option<bool>,
    import_midi_key_signature: Option<bool>,
) -> crate::models::TimelineStatePayload {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "import_midi_as_take",
            common::timeline_error_payload("panic in command: import_midi_as_take"),
            || {
                midi::import_midi_as_take(
                    state.inner(),
                    midi_path,
                    track_indices,
                    track_id,
                    start_sec,
                    multi_track_merge,
                    note_bpm_mode,
                    specified_bpm,
                    import_midi_bpm_as_project,
                    clipboard_guid,
                    close_leading_gap,
                    midi_pitch_source,
                    import_midi_as_tempo_map,
                    import_midi_tempo,
                    import_midi_time_signature,
                    import_midi_key_signature,
                )
            },
        )
    }
}

#[tauri::command(rename_all = "camelCase")]
pub fn get_midi_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: Option<String>,
) -> serde_json::Value {
    common::guard_command(
        "get_midi_take",
        serde_json::json!({"ok": false, "error": "panic in command: get_midi_take"}),
        || midi::get_midi_take(state.inner(), clip_id, take_id),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn edit_midi_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: Option<String>,
    patch: serde_json::Value,
) -> serde_json::Value {
    common::guard_command(
        "edit_midi_take",
        serde_json::json!({"ok": false, "error": "panic in command: edit_midi_take"}),
        || midi::edit_midi_take(state.inner(), clip_id, take_id, patch),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn create_midi_clip(
    state: State<'_, AppState>,
    track_id: Option<String>,
    start_sec: f64,
    length_sec: f64,
    name: String,
    pitch_source: Option<bool>,
    init: Option<crate::state::MidiTakeInit>,
) -> serde_json::Value {
    common::guard_command(
        "create_midi_clip",
        serde_json::json!({"ok": false, "error": "panic in command: create_midi_clip"}),
        || {
            midi::create_midi_clip(
                state.inner(),
                track_id,
                start_sec,
                length_sec,
                name,
                pitch_source,
                init,
            )
        },
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn replace_midi_take(
    state: State<'_, AppState>,
    clip_id: String,
    midi_path: String,
    track_indices: Vec<usize>,
    note_bpm_mode: Option<String>,
    specified_bpm: Option<f64>,
    import_midi_bpm_as_project: Option<bool>,
    clipboard_guid: Option<String>,
    close_leading_gap: Option<bool>,
    multi_track_merge: Option<bool>,
) -> crate::models::TimelineStatePayload {
    common::guard_command(
        "replace_midi_take",
        common::timeline_error_payload("panic in command: replace_midi_take"),
        || {
            midi::replace_midi_take(
                state.inner(),
                clip_id,
                midi_path,
                track_indices,
                note_bpm_mode,
                specified_bpm,
                import_midi_bpm_as_project,
                clipboard_guid,
                close_leading_gap,
                multi_track_merge,
            )
        },
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn split_midi_clip_tracks(
    state: State<'_, AppState>,
    clip_id: String,
    track_indices: Vec<usize>,
) -> crate::models::TimelineStatePayload {
    common::guard_command(
        "split_midi_clip_tracks",
        common::timeline_error_payload("panic in command: split_midi_clip_tracks"),
        || midi::split_midi_clip_tracks(state.inner(), clip_id, track_indices),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn export_midi_take(
    state: State<'_, AppState>,
    clip_id: String,
    output_path: String,
    note_indices: Option<Vec<usize>>,
) -> serde_json::Value {
    common::guard_command(
        "export_midi_take",
        serde_json::json!({"ok": false, "error": "panic in command: export_midi_take"}),
        || midi::export_midi_take(state.inner(), clip_id, output_path, note_indices),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn copy_midi_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: Option<String>,
) -> serde_json::Value {
    common::guard_command(
        "copy_midi_take",
        serde_json::json!({"ok": false, "error": "panic in command: copy_midi_take"}),
        || midi::copy_midi_take(state.inner(), clip_id, take_id),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn copy_midi_notes(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: Option<String>,
    indices: Vec<usize>,
) -> serde_json::Value {
    common::guard_command(
        "copy_midi_notes",
        serde_json::json!({"ok": false, "error": "panic in command: copy_midi_notes"}),
        || midi::copy_midi_notes(state.inner(), clip_id, take_id, indices),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn paste_midi_notes(
    state: State<'_, AppState>,
    fallback_bpm: Option<f64>,
) -> serde_json::Value {
    common::guard_command(
        "paste_midi_notes",
        serde_json::json!({"ok": false, "error": "panic in command: paste_midi_notes"}),
        || midi::paste_midi_notes(state.inner(), fallback_bpm),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn read_midi_file_notes(
    state: State<'_, AppState>,
    path: String,
    fallback_bpm: Option<f64>,
) -> serde_json::Value {
    common::guard_command(
        "read_midi_file_notes",
        serde_json::json!({"ok": false, "error": "panic in command: read_midi_file_notes"}),
        || midi::read_midi_file_notes(state.inner(), path, fallback_bpm),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn read_midi_file_summary(
    state: State<'_, AppState>,
    path: String,
    fallback_bpm: Option<f64>,
) -> serde_json::Value {
    common::guard_command(
        "read_midi_file_summary",
        serde_json::json!({"ok": false, "error": "panic in command: read_midi_file_summary"}),
        || midi::read_midi_file_summary(state.inner(), path, fallback_bpm),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_midi_pitch_source(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: Option<String>,
    update: crate::state::PitchSourceUpdate,
    keep_indices: Option<Vec<usize>>,
    expected_content_hash: Option<String>,
) -> crate::models::TimelineStatePayload {
    common::guard_command(
        "set_midi_pitch_source",
        common::timeline_error_payload("panic in command: set_midi_pitch_source"),
        || {
            let request = crate::state::MidiPitchSourceRequest {
                clip_id,
                take_id,
                update,
                keep_indices,
                expected_content_hash,
            };
            midi::set_midi_pitch_source(state.inner(), request)
        },
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn attach_midi_pitch_source(
    state: State<'_, AppState>,
    clip_id: String,
    source_clip_id: String,
    take_id: Option<String>,
    options: Option<hifishifter_kernel::midi_take::PitchSourceOptions>,
) -> crate::models::TimelineStatePayload {
    common::guard_command(
        "attach_midi_pitch_source",
        common::timeline_error_payload("panic in command: attach_midi_pitch_source"),
        || midi::attach_midi_pitch_source(state.inner(), clip_id, source_clip_id, take_id, options),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn bake_midi_pitch_source(
    state: State<'_, AppState>,
    request: hifishifter_kernel::state::BakePitchSourceRequest,
) -> crate::models::TimelineStatePayload {
    common::guard_command(
        "bake_midi_pitch_source",
        common::timeline_error_payload("panic in command: bake_midi_pitch_source"),
        || midi::bake_midi_pitch_source(state.inner(), request),
    )
}

#[tauri::command(rename_all = "camelCase")]
pub fn set_midi_preview(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: Option<String>,
    enabled: bool,
    gain_db: Option<f32>,
    timbre: Option<String>,
    polyphony: Option<u16>,
    channels: Option<u16>,
) -> crate::models::TimelineStatePayload {
    common::guard_command(
        "set_midi_preview",
        common::timeline_error_payload("panic in command: set_midi_preview"),
        || {
            midi::set_midi_preview(
                state.inner(),
                clip_id,
                take_id,
                enabled,
                gain_db,
                timbre,
                polyphony,
                channels,
            )
        },
    )
}
