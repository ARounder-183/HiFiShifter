// 本文件由 commands.rs 门面按域迁出：命令包装保持逐字不变，
// 具体实现仍在 commands/file_browser.rs。
use super::*;
use crate::state::AppState;
use tauri::State;

/// 列出目录内容。
///
/// 【为什么是 async + spawn_blocking】读目录要逐项取元数据，成本与**条目数**成正比：
/// 实测一个两万文件的目录约需 400ms。同步命令在 Tauri 里跑在主线程上，那 400ms
/// 就是整个应用的卡死（不只是面板）。与 `search_files_recursive` 同一条理由、
/// 同一种做法。
#[tauri::command(rename_all = "camelCase")]
pub async fn list_directory(
    dir_path: String,
    options: Option<file_browser::ListDirectoryOptions>,
) -> Result<Vec<file_browser::FileEntry>, String> {
    tauri::async_runtime::spawn_blocking(move || file_browser::list_directory(dir_path, options))
        .await
        .unwrap_or_else(|error| Err(format!("list directory task failed: {error}")))
}

/// 批量查询路径的存在性与类型（拖放时判断"拖进来的是不是目录"）。
///
/// 【为什么是 async + spawn_blocking】`stat` 在慢盘 / 网络盘上可能数十毫秒一条，
/// 一次拖入二十项就是数百毫秒。同步命令会把这算在应用主线程上。
#[tauri::command(rename_all = "camelCase")]
pub async fn stat_paths(paths: Vec<String>) -> Vec<file_browser::PathStat> {
    tauri::async_runtime::spawn_blocking(move || file_browser::stat_paths(paths))
        .await
        .unwrap_or_default()
}

/// 把一个或一批目录展开成"按目录分组的媒体文件清单"。
///
/// 【为什么是 async + spawn_blocking】递归枚举一个大目录树要遍历成千上万个条目；
/// 与 `list_directory` 同一条理由 —— 同步命令跑在主线程上就是整个应用卡死。
#[tauri::command(rename_all = "camelCase")]
pub async fn collect_folder_media(
    dirs: Vec<String>,
    options: Option<file_browser::CollectFolderMediaOptions>,
) -> file_browser::FolderMediaScan {
    tauri::async_runtime::spawn_blocking(move || file_browser::collect_folder_media(dirs, options))
        .await
        .unwrap_or_else(|_| file_browser::FolderMediaScan {
            groups: Vec::new(),
            total_files: 0,
            truncated: false,
            rejected: Vec::new(),
        })
}

/// 在 `parentDir` 下新建目录，返回新目录的绝对路径。
#[tauri::command(rename_all = "camelCase")]
pub fn create_directory(
    state: State<'_, AppState>,
    parent_dir: String,
    name: String,
) -> Result<String, String> {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "create_directory",
            Err("panic in command: create_directory".to_string()),
            || {
                file_browser::create_directory(
                    parent_dir,
                    name,
                    state.config_dir.get().map(|p| p.as_path()),
                )
            },
        )
    }
}

/// 把 `path` 重命名为同目录下的 `newName`，返回新路径。
#[tauri::command(rename_all = "camelCase")]
pub fn rename_path(
    state: State<'_, AppState>,
    path: String,
    new_name: String,
) -> Result<String, String> {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "rename_path",
            Err("panic in command: rename_path".to_string()),
            || {
                file_browser::rename_path(
                    path,
                    new_name,
                    state.config_dir.get().map(|p| p.as_path()),
                )
            },
        )
    }
}

/// 把一批路径移入回收站（`permanent` 为真时永久删除）。
///
/// 【为什么是 async + spawn_blocking】移入回收站要走系统 shell 接口，删一个大目录
/// 可能耗时数秒；同步命令会把这数秒算在应用主线程上。
///
/// 【为什么返回 `Result<Value, String>` 而不是裸 `Value`】Tauri 要求 async 命令必须
/// 返回 `Result`。逐条失败仍放在 JSON 里（`ok:false` + `error`）—— 那属于"命令执行
/// 成功但结果有失败项"，不是命令本身失败；只有线程池 join 失败才走 `Err`。
#[tauri::command(rename_all = "camelCase")]
pub async fn delete_paths(
    state: State<'_, AppState>,
    paths: Vec<String>,
    permanent: bool,
) -> Result<serde_json::Value, String> {
    // `State` 不能跨线程，先把配置目录取成拥有所有权的 PathBuf。
    let config_dir = state.config_dir.get().cloned();
    tauri::async_runtime::spawn_blocking(move || {
        file_browser::delete_paths(paths, permanent, config_dir.as_deref())
    })
    .await
    .map_err(|error| format!("delete task failed: {error}"))
}

#[tauri::command(rename_all = "camelCase")]
pub async fn get_audio_file_info(file_path: String) -> Result<file_browser::AudioFileInfo, String> {
    // 【为什么不是同步命令】缺少时长元数据的媒体（MPEG-TS、部分 MKV/AVI）要
    // 遍历整条 packet 流来测量时长（与 get_media_audio_streams 同类），同步
    // 命令会在 WebView IPC 线程（即 UI 主线程）内联执行，大文件直接冻结窗口。
    // 卸载到阻塞线程池；panic 由 JoinError 收敛成 Err，不再越过 FFI 边界。
    tauri::async_runtime::spawn_blocking(move || {
        common::guard_command(
            "get_audio_file_info",
            Err("panic in command: get_audio_file_info".to_string()),
            || file_browser::get_audio_file_info(file_path),
        )
    })
    .await
    .map_err(|error| format!("audio info task failed: {error}"))?
}

#[tauri::command(rename_all = "camelCase")]
pub async fn get_media_audio_streams(
    file_path: String,
) -> Result<Vec<crate::media::MediaAudioStream>, String> {
    // 缺少时长元数据的大视频需要遍历整个 packet 流来测量时长，
    // 卸载到阻塞线程池，避免主线程卡顿。
    tauri::async_runtime::spawn_blocking(move || file_browser::list_media_audio_streams(file_path))
        .await
        .map_err(|e| format!("media stream task failed: {e}"))?
}

#[tauri::command(rename_all = "camelCase")]
pub async fn read_audio_preview(
    file_path: String,
    max_frames: Option<u32>,
) -> Result<file_browser::AudioPreviewData, String> {
    // 预览要解码音频前缀（最多约 48 万帧 ≈ 4MB PCM）：同步命令会冻结 UI，
    // 卸载到阻塞线程池（与其余解码类命令一致）。
    tauri::async_runtime::spawn_blocking(move || {
        file_browser::read_audio_preview(file_path, max_frames)
    })
    .await
    .map_err(|e| format!("read_audio_preview task failed: {e}"))?
}

#[tauri::command(rename_all = "camelCase")]
pub async fn search_files_recursive(
    dir_path: String,
    query: String,
    options: Option<crate::search::SearchOptions>,
) -> Result<Vec<file_browser::FileEntry>, String> {
    // 深层目录树的递归遍历可能耗时较长，放到阻塞线程池避免冻结主线程。
    tauri::async_runtime::spawn_blocking(move || {
        file_browser::search_files_recursive(dir_path, query, options)
    })
    .await
    .unwrap_or_else(|error| Err(format!("search task failed: {error}")))
}

/// 在系统文件管理器中定位一批路径（文件多选高亮；全是目录时打开第一个）。
///
/// 与 `reveal_export_paths` 共用同一实现 —— 后者是"导出产物"场景的入口，本命令是
/// 文件浏览器右键菜单的入口。名字不同是因为调用点想读起来是对的，行为必须一致。
#[tauri::command(rename_all = "camelCase")]
pub fn reveal_paths_in_file_manager(
    app: tauri::AppHandle,
    paths: Vec<String>,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "reveal_paths_in_file_manager",
            serde_json::json!({ "ok": false, "error": "panic in command: reveal_paths_in_file_manager" }),
            || common::reveal_paths_in_file_manager(&app, paths, "no paths given"),
        )
    }
}

/// 用系统默认程序打开一个路径。
///
/// 【为什么拒绝应用自己的目录】那里只有本应用写下的东西（`imported_media`、
/// 渲染缓存、日志、配置）。"用默认程序打开"一旦覆盖到它们，就等于把"写文件"与
/// "执行文件"接成一条链：渲染进程先落一个文件，再让系统去开它。
#[tauri::command(rename_all = "camelCase")]
pub fn open_path_with_default_app(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    path: String,
) -> serde_json::Value {
    {
        // 【panic 守卫】同步命令在 WebView IPC 线程内联执行：panic 越过
        // Win32 消息循环的 FFI 边界 = abort 整个 App。拦成明确的失败值。
        common::guard_command(
            "open_path_with_default_app",
            serde_json::json!({ "ok": false, "error": "panic in command: open_path_with_default_app" }),
            || {
                if file_browser::is_inside_app_dirs(
                    std::path::Path::new(&path),
                    state.config_dir.get().map(|p| p.as_path()),
                ) {
                    return serde_json::json!({ "ok": false, "error": "protected_path" });
                }
                common::open_path_with_default_app(&app, &path)
            },
        )
    }
}

/// 批量把文本转写成可检索的拉丁形态（拼音 / 罗马字 / 谚文分解）。
///
/// 前端在**建索引时**调用一次（快捷键面板的动作名、字体名），不在每次击键的
/// 路径上 —— 击键仍然走前端纯 JS 的索引匹配，保持即时性。
#[tauri::command(rename_all = "camelCase")]
pub fn transliterate(
    texts: Vec<String>,
    options: Option<crate::search::SearchOptions>,
) -> Vec<crate::search::TranslitResult> {
    common::guarded("transliterate", || {
        crate::search::transliterate_batch(&texts, &options.unwrap_or_default())
    })
}
