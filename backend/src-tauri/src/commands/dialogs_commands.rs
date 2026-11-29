// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/dialogs.rs。
//
// 【为什么这一组必须是 async + spawn_blocking】系统文件对话框是**阻塞**调用：它自己
// 开一个模态消息循环，直到用户选完才返回。同步命令在 WebView 的 IPC 线程内联执行 ——
// 在 Windows 上那就是 UI 主线程；在 Android 上更是**同一个线程**（WebView 的 JS 线程
// 就是主线程）。后者是致命的：系统选择器的回调必须回到主线程，而主线程正卡在等待里，
// 于是永久死锁（社区 fork 实测）。改成 async + 阻塞池之后主线程全程可响应，而桌面的
// 行为不变 —— 对话框照样模态，只是不再挡住其余 IPC。
//
// 【为什么 `save_project` 早就是这么做的】它在无路径分支里同样会弹 rfd，且已经在
// `spawn_blocking` 里跑了很多版本。这一组只是把同一条已经验证过的路径补齐。
use super::*;

#[tauri::command(rename_all = "camelCase")]
pub async fn open_audio_dialog(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::open_audio_dialog(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("open_audio_dialog task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn open_audio_dialog_multi(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::open_audio_dialog_multi(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("open_audio_dialog_multi task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn open_audio_dialog_for_source(
    app: tauri::AppHandle,
    source_path: String,
    dialog_title: String,
) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || {
        dialogs::open_audio_dialog_for_source(&app, source_path, dialog_title)
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({
            "ok": false,
            "canceled": false,
            "error": format!("open_audio_dialog_for_source task failed: {error}"),
        })
    })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn pick_output_path(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::pick_output_path(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("pick_output_path task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn pick_directory(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::pick_directory(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("pick_directory task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn open_midi_dialog(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::open_midi_dialog(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("open_midi_dialog task failed: {error}"),
            })
        })
}

#[tauri::command(rename_all = "camelCase")]
pub async fn pick_midi_output_path(app: tauri::AppHandle) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::pick_midi_output_path(&app))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("pick_midi_output_path task failed: {error}"),
            })
        })
}

/// 打开系统文件选择器并把选中的文件读成 base64（移动端 `<input type="file">` 的替代）。
#[tauri::command(rename_all = "camelCase")]
pub async fn pick_files_bytes(
    app: tauri::AppHandle,
    extensions: Vec<String>,
    multiple: bool,
    max_bytes: Option<u64>,
) -> serde_json::Value {
    let limit = max_bytes.unwrap_or(8 * 1024 * 1024);
    tauri::async_runtime::spawn_blocking(move || {
        dialogs::pick_files_bytes(&app, extensions, multiple, limit)
    })
    .await
    .unwrap_or_else(|error| {
        serde_json::json!({
            "ok": false,
            "canceled": false,
            "error": format!("pick_files_bytes task failed: {error}"),
        })
    })
}

/// 把已经写好的产物交给用户选定的位置（移动端走 SAF 创建文档）。
///
/// 【为什么它必须也是 async + spawn_blocking】系统"保存到"对话框同样是阻塞调用，
/// 与上面几个命令完全同源（见本组开头的说明）。
#[tauri::command(rename_all = "camelCase")]
pub async fn save_output_to_location(app: tauri::AppHandle, path: String) -> serde_json::Value {
    tauri::async_runtime::spawn_blocking(move || dialogs::save_output_to_location(&app, path))
        .await
        .unwrap_or_else(|error| {
            serde_json::json!({
                "ok": false,
                "canceled": false,
                "error": format!("save_output_to_location task failed: {error}"),
            })
        })
}
