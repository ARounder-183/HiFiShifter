use crate::project::{
    finalize_timeline_for_session, load_project_file, prepare_timeline_for_project_save,
    project_name_from_path, read_project_file_version, serialize_project_file_for_path,
    CustomScale, ProjectFile, CURRENT_PROJECT_FILE_VERSION,
};
use crate::state::AppState;
use crate::synth_clip_cache;
use crate::time_stretch::{
    update_project_stretch_overrides, update_runtime_stretch_settings, UserStretchAlgorithm,
};
use chrono::Local;
use hifishifter_kernel::unicode_path::normalize_relative_path;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use tauri::{State, Window};

/// 归一化音阶键名。清单只有一份，在 `hifishifter_kernel::state::model` 里 ——
/// 此前 App 与插件各抄了一份，改一处就会让两边接受的取值分叉。
/// 工程保存格式。格式由用户在应用内显式选择；路径扩展名只做校验/补全。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProjectSaveFormat {
    Hshp,
    Json,
    Zip,
}

impl ProjectSaveFormat {
    /// 对话框里可以一次性列出的全部保存格式（顺序即菜单顺序）。
    const ALL: [Self; 3] = [Self::Hshp, Self::Json, Self::Zip];

    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hshp" | "hsp" => Some(Self::Hshp),
            "json" => Some(Self::Json),
            "zip" => Some(Self::Zip),
            _ => None,
        }
    }

    pub(crate) fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|value| value.to_str())
            .map(|value| value.to_ascii_lowercase())
            .as_deref()
        {
            Some("json") => Self::Json,
            Some("zip") => Self::Zip,
            _ => Self::Hshp,
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Hshp => "hshp",
            Self::Json => "json",
            Self::Zip => "zip",
        }
    }

    fn filter_name(self) -> &'static str {
        match self {
            Self::Hshp => "HiFiShifter Project",
            Self::Json => "JSON Project",
            Self::Zip => "Archive Zip",
        }
    }

    fn extensions(self) -> &'static [&'static str] {
        match self {
            Self::Hshp => &["hshp", "hsp"],
            Self::Json => &["json"],
            Self::Zip => &["zip"],
        }
    }

    fn matches_extension(self, ext: &str) -> bool {
        match self {
            Self::Hshp => ext.eq_ignore_ascii_case("hshp") || ext.eq_ignore_ascii_case("hsp"),
            Self::Json => ext.eq_ignore_ascii_case("json"),
            Self::Zip => ext.eq_ignore_ascii_case("zip"),
        }
    }
}

fn supported_project_extension(ext: &str) -> bool {
    ["hshp", "hsp", "json", "zip"]
        .iter()
        .any(|value| ext.eq_ignore_ascii_case(value))
}

fn resolve_project_save_path(path: PathBuf, format: ProjectSaveFormat) -> Result<PathBuf, String> {
    let Some(ext) = path.extension().and_then(|value| value.to_str()) else {
        return Ok(path.with_extension(format.extension()));
    };
    if format.matches_extension(ext) {
        return Ok(path);
    }
    if supported_project_extension(ext) {
        return Err("format_extension_mismatch".to_string());
    }
    Err("unsupported_project_extension".to_string())
}

fn serialize_project_file_for_format(
    project_file: &ProjectFile,
    format: ProjectSaveFormat,
) -> Result<Vec<u8>, String> {
    match format {
        ProjectSaveFormat::Json => serde_json::to_vec(project_file).map_err(|e| e.to_string()),
        ProjectSaveFormat::Hshp | ProjectSaveFormat::Zip => {
            rmp_serde::to_vec_named(project_file).map_err(|e| e.to_string())
        }
    }
}

fn normalize_scale_key(raw: &str) -> String {
    hifishifter_kernel::state::model::normalize_scale_key(raw)
}

fn normalize_custom_scale(input: Option<CustomScale>) -> Option<CustomScale> {
    input.map(|s| s.normalized())
}

fn base_scale_notes(scale: &str) -> Vec<u8> {
    match normalize_scale_key(scale).as_str() {
        "C" => vec![0, 2, 4, 5, 7, 9, 11],
        "Db" => vec![1, 3, 5, 6, 8, 10, 0],
        "D" => vec![2, 4, 6, 7, 9, 11, 1],
        "Eb" => vec![3, 5, 7, 8, 10, 0, 2],
        "E" => vec![4, 6, 8, 9, 11, 1, 3],
        "F" => vec![5, 7, 9, 10, 0, 2, 4],
        "Gb" => vec![6, 8, 10, 11, 1, 3, 5],
        "G" => vec![7, 9, 11, 0, 2, 4, 6],
        "Ab" => vec![8, 10, 0, 1, 3, 5, 7],
        "A" => vec![9, 11, 1, 2, 4, 6, 8],
        "Bb" => vec![10, 0, 2, 3, 5, 7, 9],
        "B" => vec![11, 1, 3, 4, 6, 8, 10],
        _ => vec![0, 2, 4, 5, 7, 9, 11],
    }
}

fn effective_scale_notes(
    base_scale: &str,
    use_custom_scale: bool,
    custom_scale: Option<&CustomScale>,
) -> Vec<u8> {
    if use_custom_scale {
        if let Some(custom) = custom_scale {
            let normalized = custom.normalized();
            if !normalized.notes.is_empty() {
                return normalized.notes;
            }
        }
    }
    base_scale_notes(base_scale)
}

fn normalize_beats_per_bar(raw: u32) -> u32 {
    raw.clamp(1, 32)
}

/// 归一化网格取值。清单只有一份，在 `TimelineSnapSettings` 里 ——
/// 此前 App 与插件各抄了一份，改一处就会让两边接受的取值分叉。
fn normalize_grid_size(raw: &str) -> String {
    hifishifter_kernel::config::TimelineSnapSettings::normalize_grid_size(raw)
}

use super::common::ok_bool;
use super::core::{get_timeline_state, get_timeline_state_from_ref};

fn update_window_title(window: &Window, name: &str, dirty: bool) {
    let suffix = if dirty { "*" } else { "" };
    let title = format!("HiFiShifter - {}{}", name, suffix);
    let _ = window.set_title(&title);
}

fn latest_clip_end_sec(timeline: &crate::state::TimelineState) -> f64 {
    timeline
        .clips
        .iter()
        .map(|clip| (clip.start_sec + clip.length_sec).max(0.0))
        .fold(0.0_f64, f64::max)
}

fn is_zip_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("zip"))
        .unwrap_or(false)
}

fn save_recent_projects(state: &AppState) {
    let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(dir) = state.config_dir.get() {
        crate::config::save_recent(dir, &p.recent);
    }
}

fn load_auto_backup_settings(state: &AppState) -> crate::config::AutoBackupSettings {
    if let Some(config_dir) = state.config_dir.get() {
        return crate::config::load_auto_backup_settings(config_dir);
    }
    crate::config::AutoBackupSettings::default()
}

fn load_ui_stretch_defaults(state: &AppState) -> (UserStretchAlgorithm, bool) {
    if let Some(config_dir) = state.config_dir.get() {
        let settings = crate::config::load_ui_settings(config_dir);
        return (
            settings.default_stretch_algorithm,
            settings.default_hifigan_mel_stretch,
        );
    }
    (UserStretchAlgorithm::default(), true)
}

fn sync_runtime_stretch_settings(state: &AppState) {
    let (default_algorithm, default_hifigan_mel_stretch) = load_ui_stretch_defaults(state);
    let project = state.project.lock().unwrap_or_else(|e| e.into_inner());
    update_runtime_stretch_settings(
        default_algorithm,
        default_hifigan_mel_stretch,
        project.stretch_algorithm_override,
        project.hifigan_mel_stretch_override,
    );
}

fn is_hifishifter_project_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "hshp" | "hsp"))
        .unwrap_or(false)
}

fn save_on_save_backup_path(path: &Path) -> PathBuf {
    // 保留原文件名与扩展名，在其后追加 "-bak"，例如：
    // "project.hshp" -> "project.hshp-bak"
    // "project.hsp"  -> "project.hsp-bak"
    if let Some(file_name) = path.file_name().and_then(|s| s.to_str()) {
        let backup_name = format!("{}-bak", file_name);
        if let Some(parent) = path.parent() {
            return parent.join(backup_name);
        } else {
            return PathBuf::from(backup_name);
        }
    }
    // fallback: 保持兼容旧实现
    path.with_extension("hshp-bak")
}

fn rotate_existing_project_file_for_backup(path: &Path) -> Result<Option<PathBuf>, String> {
    if !path.exists() {
        return Ok(None);
    }

    let backup_path = save_on_save_backup_path(path);
    if backup_path.exists() {
        fs::remove_file(&backup_path).map_err(|e| {
            format!(
                "Failed to remove stale save backup {:?}: {}",
                backup_path, e
            )
        })?;
    }

    fs::rename(path, &backup_path).map_err(|e| {
        format!(
            "Failed to rotate existing project file {:?} to backup {:?}: {}",
            path, backup_path, e
        )
    })?;

    Ok(Some(backup_path))
}

fn restore_rotated_project_backup(backup_path: Option<&PathBuf>, project_path: &Path) {
    let Some(backup_path) = backup_path else {
        return;
    };

    if backup_path.exists() && !project_path.exists() {
        let _ = fs::rename(backup_path, project_path);
    }
}

pub(crate) fn sanitize_file_name_segment(raw: &str) -> String {
    raw.chars()
        .map(|ch| match ch {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            _ => ch,
        })
        .collect::<String>()
        .trim()
        .to_string()
}

fn resolve_documents_dir(state: &AppState) -> Option<PathBuf> {
    // 同 `commands/synth.rs`：移动端指向用户可见的目录（`platform::paths::documents_dir`）。
    if let Some(handle) = state.app_handle.get() {
        if let Some(dir) = crate::platform::paths::documents_dir(handle) {
            return Some(dir);
        }
    }

    if cfg!(target_os = "windows") {
        if let Some(profile) = std::env::var_os("USERPROFILE") {
            return Some(PathBuf::from(profile).join("Documents"));
        }
    }

    std::env::var_os("HOME").map(PathBuf::from)
}

pub(crate) fn resolve_project_folder_for_backup(state: &AppState) -> PathBuf {
    let project = state.project.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(path) = project.path.as_deref() {
        let p = PathBuf::from(path);
        if let Some(parent) = p.parent() {
            return parent.to_path_buf();
        }
    }
    resolve_documents_dir(state).unwrap_or_else(|| PathBuf::from("."))
}

pub(crate) fn resolve_project_name_for_backup(state: &AppState) -> String {
    let project = state.project.lock().unwrap_or_else(|e| e.into_inner());

    if let Some(path) = project.path.as_deref() {
        let stem = Path::new(path)
            .file_stem()
            .and_then(|value| value.to_str())
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("Untitled");
        return sanitize_file_name_segment(stem);
    }

    let name = project.name.trim();
    if name.is_empty() {
        "Untitled".to_string()
    } else {
        sanitize_file_name_segment(name)
    }
}

pub(crate) fn try_apply_time_format_with_fallback(
    template: &str,
    time: chrono::DateTime<Local>,
) -> Result<(String, bool), String> {
    let direct = std::panic::catch_unwind(|| time.format(template).to_string());
    if let Ok(value) = direct {
        return Ok((value, false));
    }

    let escaped = template.replace('%', "%%");
    let escaped_try = std::panic::catch_unwind(|| time.format(&escaped).to_string());
    if let Ok(value) = escaped_try {
        return Ok((value, true));
    }

    Err("auto_backup_invalid_time_format".to_string())
}

fn resolve_timed_backup_output_path(
    state: &AppState,
    template: &str,
    now: chrono::DateTime<Local>,
) -> Result<(PathBuf, bool), String> {
    let normalized_template = if template.trim().is_empty() {
        crate::config::AutoBackupSettings::default().timed_backup_path_template
    } else {
        template.trim().to_string()
    };

    let project_folder = resolve_project_folder_for_backup(state)
        .display()
        .to_string();
    let project_name = resolve_project_name_for_backup(state);

    let replaced = normalized_template
        .replace("<ProjectFolder>", &project_folder)
        .replace("<ProjectName>", &project_name);

    let (formatted, fallback_used) = try_apply_time_format_with_fallback(&replaced, now)?;
    let trimmed = formatted.trim();
    if trimmed.is_empty() {
        return Err("timed_backup_path_resolves_to_empty".to_string());
    }

    let mut output_path = PathBuf::from(trimmed);
    if output_path.is_relative() {
        output_path = resolve_project_folder_for_backup(state).join(output_path);
    }

    Ok((output_path, fallback_used))
}

/// 写临时文件并**刷到盘**；改名交给调用方（有的要先轮转 `.old` 再改名）。
///
/// 【为什么必须 sync_all】改名只是元数据操作：数据没刷到盘就改名，断电后可能留下
/// 一个空（或截断）的新文件 —— 而工程文件是用户的唯一资产，`.old` 回滚只在
/// "目标不存在"时才触发（见 `restore_rotated_project_backup`），空文件不在它的
/// 恢复范围内。与 host-link 工作区的 `write_bytes_atomic`（`workspace.rs`）同一纪律。
fn write_tmp_file_fsynced(tmp_path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file =
        fs::File::create(tmp_path).map_err(|e| format!("Failed to write {:?}: {}", tmp_path, e))?;
    file.write_all(bytes)
        .map_err(|e| format!("Failed to write {:?}: {}", tmp_path, e))?;
    file.sync_all()
        .map_err(|e| format!("Failed to flush {:?}: {}", tmp_path, e))?;
    Ok(())
}

fn atomic_write_project_snapshot_to_path(
    state: &AppState,
    output_path: &Path,
) -> Result<(), String> {
    let output_name = project_name_from_path(output_path);
    let project_file = build_project_file_snapshot(state, output_path, &output_name);
    let bytes = serialize_project_file_for_path(&project_file, output_path)?;

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create backup directory {:?}: {}", parent, e))?;
        }
    }

    let tmp_path = {
        let ext = output_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if ext.is_empty() {
            output_path.with_extension("tmp_save")
        } else {
            output_path.with_extension(format!("{}.tmp_save", ext))
        }
    };

    let old_path = {
        let ext = output_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if ext.is_empty() {
            output_path.with_extension("old")
        } else {
            output_path.with_extension(format!("{}.old", ext))
        }
    };

    write_tmp_file_fsynced(&tmp_path, &bytes)?;

    let had_existing_output = output_path.exists();
    if had_existing_output {
        if old_path.exists() {
            fs::remove_file(&old_path).map_err(|e| {
                format!(
                    "Failed to remove stale rollback backup {:?}: {}",
                    old_path, e
                )
            })?;
        }

        fs::rename(output_path, &old_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!(
                "Failed to move existing backup {:?} to rollback path {:?}: {}",
                output_path, old_path, e
            )
        })?;
    }

    if let Err(e) = fs::rename(&tmp_path, output_path) {
        let _ = fs::remove_file(&tmp_path);

        if had_existing_output {
            let _ = fs::rename(&old_path, output_path);
        }

        return Err(format!(
            "Failed to move temporary backup {:?} to {:?}: {}",
            tmp_path, output_path, e
        ));
    }

    if had_existing_output && old_path.exists() {
        let _ = fs::remove_file(&old_path);
    }

    Ok(())
}

/// 保存时把"当前生效的拉伸设置"固化成具体值。
///
/// 【为什么保存要固化】这两个字段在工程文件里曾是"覆盖值；None = 继承全局"。
/// 于是工程**根本不携带**渲染口径：换一台机器、换一个人的全局默认，同一份工程
/// 听到与渲染出来的都不一样。工程必须自带它的决定。
///
/// 【为什么"None 读全局"的运行时语义不一起改】旧文件与"从未保存过的新工程"里
/// 仍是 None，读时回退全局是既有行为；改它需要一次工程文件版本迁移。这里先保证
/// **任何一次保存**都会写出具体值 —— 保存过的工程从此自洽，历史文件保持原样。
fn pinned_stretch_settings(
    algorithm_override: Option<crate::time_stretch::UserStretchAlgorithm>,
    mel_override: Option<bool>,
    settings: &hifishifter_kernel::config::UiSettings,
) -> (crate::time_stretch::UserStretchAlgorithm, bool) {
    (
        algorithm_override.unwrap_or(settings.default_stretch_algorithm),
        mel_override.unwrap_or(settings.default_hifigan_mel_stretch),
    )
}

pub(crate) fn build_project_file_snapshot(
    state: &AppState,
    project_path: &Path,
    project_name: &str,
) -> ProjectFile {
    let mut tl = state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    tl.project_sec = latest_clip_end_sec(&tl).max(4.0).ceil();

    let (
        base_scale,
        use_custom_scale,
        custom_scale,
        beats_per_bar,
        time_signature_denominator,
        grid_size,
        notes_markdown,
        notebook_assets,
        stretch_algorithm_override,
        hifigan_mel_stretch_override,
        save_undo_history,
    ) = {
        let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        (
            normalize_scale_key(&p.base_scale),
            p.use_custom_scale,
            normalize_custom_scale(p.custom_scale.clone()),
            normalize_beats_per_bar(p.beats_per_bar),
            if matches!(p.time_signature_denominator, 1 | 2 | 4 | 8 | 16 | 32) {
                p.time_signature_denominator
            } else {
                4
            },
            normalize_grid_size(&p.grid_size),
            p.notes_markdown.clone(),
            p.notebook_assets.clone(),
            p.stretch_algorithm_override,
            p.hifigan_mel_stretch_override,
            p.save_undo_history,
        )
    };

    let tl_saved = prepare_timeline_for_project_save(tl, project_path);
    let mut pf = ProjectFile::new(
        project_name.to_string(),
        tl_saved,
        base_scale,
        beats_per_bar,
        time_signature_denominator,
        grid_size,
    );
    pf.use_custom_scale = use_custom_scale && custom_scale.is_some();
    pf.custom_scale = custom_scale;
    pf.notes_markdown = notes_markdown;
    pf.notebook_assets = notebook_assets;
    // ── 拉伸设置：保存时**固化成具体值** ────────────────────────────────
    //
    // 【为什么必须固化】这两个字段此前是"工程覆盖；None = 继承全局"。于是工程文件
    // 根本不携带这个决定：用户 A 做好工程发给 B，B 的全局默认不同 ⇒ 同一份工程
    // 听到的、渲染出来的都不一样。工程必须自带它的渲染口径。
    //
    // 运行时语义不变（None 仍读全局），但**任何一次保存都会把当时生效的值写进去**，
    // 于是"保存过的工程"从此自洽；未保存过的旧文件仍旧按全局回退（历史无法追溯）。
    let (pinned_algorithm, pinned_mel) = pinned_stretch_settings(
        stretch_algorithm_override,
        hifigan_mel_stretch_override,
        &state.ui_settings_snapshot(),
    );
    pf.synth_config.stretch_algorithm_override = Some(pinned_algorithm);
    pf.synth_config.hifigan_mel_stretch_override = Some(pinned_mel);
    // 工程级开关：是否随工程保存 UNDO 数据（与全局「新建工程默认值」相互独立）。
    pf.save_undo_history = save_undo_history;
    pf
}

fn unique_entry_path(desired: &str, used_paths: &mut std::collections::HashSet<String>) -> String {
    let desired = normalize_relative_path(desired);
    let path = Path::new(&desired);
    let parent = path
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let stem = path
        .file_stem()
        .and_then(|v| v.to_str())
        .unwrap_or("file")
        .to_string();
    let ext = path.extension().and_then(|v| v.to_str()).unwrap_or("");

    let mk = |index: usize| -> String {
        let filename = if index == 0 {
            if ext.is_empty() {
                stem.clone()
            } else {
                format!("{}.{}", stem, ext)
            }
        } else if ext.is_empty() {
            format!("{} ({})", stem, index)
        } else {
            format!("{} ({}).{}", stem, index, ext)
        };
        if parent.is_empty() {
            filename
        } else {
            format!("{}/{}", parent.trim_end_matches('/'), filename)
        }
    };

    let mut idx = 0usize;
    loop {
        let candidate = mk(idx);
        if used_paths.insert(candidate.clone()) {
            return candidate;
        }
        idx += 1;
    }
}

fn save_project_archive_to_zip_inner(
    state: &AppState,
    zip_path: &Path,
) -> Result<crate::models::TimelineStatePayload, String> {
    let project_name = project_name_from_path(zip_path);
    let project_entry_name = normalize_relative_path(&format!("{}.hshp", project_name));
    let archive_project_virtual_path = PathBuf::from(&project_entry_name);

    // 归档前按正文引用清理未引用条目：附件字节内嵌在工程文件里，随内嵌的
    // .hshp 一起进压缩包，不需要额外打包附件目录。
    let pruned = state.prune_notebook_assets();
    if pruned > 0 {
        log::info!("[notebook] 归档前清理了 {pruned} 条未引用附件");
    }

    let mut pf = build_project_file_snapshot(state, &archive_project_virtual_path, &project_name);

    let current_project_dir = {
        let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.path
            .as_deref()
            .map(PathBuf::from)
            .and_then(|v| v.parent().map(|x| x.to_path_buf()))
    };

    let mut used_zip_paths = std::collections::HashSet::<String>::new();
    used_zip_paths.insert(project_entry_name.clone());

    let mut source_to_entry = std::collections::HashMap::<String, String>::new();
    let mut archive_logs: Vec<String> = Vec::new();
    archive_logs.push(format!(
        "Archive started at {}",
        Local::now().format("%Y-%m-%d %H:%M:%S")
    ));
    archive_logs.push(format!("Target zip: {}", zip_path.display()));
    archive_logs.push(format!("Embedded project file: {}", project_entry_name));

    pf.timeline.sync_clip_takes_from_flat();
    for clip in pf.timeline.clips.iter_mut() {
        for take in &mut clip.takes {
            let Some(source_path) = take.source_path.clone() else {
                continue;
            };
            if source_path.trim().is_empty() {
                take.source_path = None;
                continue;
            }

            if let Some(existing) = source_to_entry.get(&source_path) {
                take.source_path_relative = Some(existing.clone());
                take.source_path = None;
                continue;
            }

            let abs_path = PathBuf::from(&source_path);
            if !abs_path.is_absolute() || !abs_path.exists() {
                // 文件缺失/非绝对路径 ⇒ 无法内嵌进压缩包，跳过即可。
                //
                // **但绝不能把 `source_path` 置空**：这个 timeline 就是写进归档的
                // 那份工程，置空等于把媒体引用彻底抹掉 —— 之后打开该归档时这些
                // Take 变成"没有音频源"，用户听不见声音、扫描也永远找不到候选。
                // 保留原路径，文件一旦回到原位即可自动恢复。
                archive_logs.push(format!(
                    "Skip missing or non-absolute source (kept as-is): {} (clip={}, take={})",
                    source_path, clip.id, take.id
                ));
                continue;
            }

            let relative_candidate = current_project_dir
                .as_ref()
                .and_then(|base_dir| abs_path.strip_prefix(base_dir).ok())
                .map(|p| p.to_string_lossy().replace('\\', "/"));

            let desired_entry_path = if let Some(rel) = relative_candidate {
                normalize_relative_path(&rel)
            } else {
                let file_name = abs_path
                    .file_name()
                    .and_then(|v| v.to_str())
                    .unwrap_or("audio.wav");
                normalize_relative_path(&format!("Archived/{}", file_name))
            };

            let unique_entry = unique_entry_path(&desired_entry_path, &mut used_zip_paths);
            if unique_entry != desired_entry_path {
                archive_logs.push(format!(
                    "Name collision resolved: {} -> {}",
                    desired_entry_path, unique_entry
                ));
            }

            source_to_entry.insert(source_path.clone(), unique_entry.clone());
            take.source_path_relative = Some(unique_entry.clone());
            take.source_path = None;
            archive_logs.push(format!(
                "Archive source: {} -> {}",
                source_path, unique_entry
            ));
        }
        let active_take = clip
            .active_take_id
            .as_deref()
            .and_then(|id| clip.takes.iter().find(|t| t.id == id))
            .or_else(|| clip.takes.first())
            .cloned();
        if let Some(take) = active_take {
            take.apply_to_clip(clip);
        }
    }

    let bytes = serialize_project_file_for_path(&pf, Path::new(&project_entry_name))?;
    // 操作记录：与内嵌工程文件同级（`<工程名>.hshp-UNDO`），一并打进压缩包
    // （设置关闭 / 无历史时为 None，静默跳过）。
    let undo_entry_name = normalize_relative_path(&format!(
        "{project_entry_name}{}",
        crate::commands::undo_history_file::UNDO_FILE_SUFFIX
    ));
    used_zip_paths.insert(undo_entry_name.clone());
    let undo_bytes = crate::commands::undo_history_file::serialize_undo_history(state);

    // 为了保证保存的原子性，先写入临时文件，成功后再重命名为最终路径。
    let tmp_path = {
        let ext = zip_path.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext.is_empty() {
            // 没有扩展名的情况，直接追加后缀
            zip_path.with_extension("tmp_save")
        } else {
            // 保留原有扩展名，并追加 .tmp_save 后缀，例如 .zip.tmp_save
            let new_ext = format!("{}.tmp_save", ext);
            zip_path.with_extension(new_ext)
        }
    };

    let write_result: Result<(), String> = (|| {
        let file = fs::File::create(&tmp_path).map_err(|e| e.to_string())?;
        let mut zip = zip::ZipWriter::new(file);

        zip.start_file(project_entry_name.clone(), crate::zip_util::options_now())
            .map_err(|e| e.to_string())?;
        zip.write_all(&bytes).map_err(|e| e.to_string())?;

        // 操作记录条目：与上面的工程文件同级，属于同一个归档。
        if let Some(undo_bytes) = undo_bytes.as_ref() {
            zip.start_file(undo_entry_name.clone(), crate::zip_util::options_now())
                .map_err(|e| e.to_string())?;
            zip.write_all(undo_bytes).map_err(|e| e.to_string())?;
        }

        let mut written_entries = std::collections::HashSet::<String>::new();
        for (source_path, zip_entry) in &source_to_entry {
            if !written_entries.insert(zip_entry.clone()) {
                continue;
            } // 使用流式写入，避免将整个文件读入内存。
            let mut src_file = fs::File::open(source_path).map_err(|e| e.to_string())?;
            // 保留媒体文件的修改时间等元数据（并允许 >4GiB 的大录音走 ZIP64）。
            zip.start_file(
                zip_entry,
                crate::zip_util::options_for_large_source(Path::new(source_path)),
            )
            .map_err(|e| e.to_string())?;
            std::io::copy(&mut src_file, &mut zip).map_err(|e| e.to_string())?;
        }

        let log_name = format!(
            "{}_{}.log",
            project_name,
            Local::now().format("%Y%m%d_%H%M%S")
        );
        if undo_bytes.is_some() {
            archive_logs.push(format!("Embedded undo history: {}", undo_entry_name));
        }
        archive_logs.push(format!(
            "Archive completed at {}",
            Local::now().format("%Y-%m-%d %H:%M:%S")
        ));
        zip.start_file(log_name.clone(), crate::zip_util::options_now())
            .map_err(|e| e.to_string())?;
        let mut log_text = archive_logs.join("\n");
        log_text.push('\n');
        zip.write_all(log_text.as_bytes())
            .map_err(|e| e.to_string())?;

        // 确保 ZipWriter 正常完成写入并刷新到底层文件。
        zip.finish().map_err(|e| e.to_string())?;
        Ok(())
    })();

    match write_result {
        Ok(()) => {
            // 写入成功后，用可回滚的方式替换最终 zip 文件，兼容 Windows 上目标已存在时
            // `fs::rename` 不能直接覆盖的问题。
            let backup_path = {
                let file_name = zip_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("archive.zip");
                zip_path.with_file_name(format!("{file_name}.replace_backup"))
            };

            let destination_existed = zip_path.exists();
            let mut backup_created = false;

            if destination_existed {
                if backup_path.exists() {
                    fs::remove_file(&backup_path).map_err(|e| {
                        format!(
                            "Failed to remove stale archive backup {:?}: {}",
                            backup_path, e
                        )
                    })?;
                }

                fs::rename(zip_path, &backup_path).map_err(|e| {
                    format!(
                        "Failed to move existing archive {:?} to backup {:?}: {}",
                        zip_path, backup_path, e
                    )
                })?;
                backup_created = true;
            }

            if let Err(rename_err) = fs::rename(&tmp_path, zip_path) {
                let _ = fs::remove_file(&tmp_path);

                if backup_created {
                    let _ = fs::remove_file(zip_path);
                    let _ = fs::rename(&backup_path, zip_path);
                }

                return Err(format!(
                    "Failed to replace archive {:?} with temporary file {:?}: {}",
                    zip_path, tmp_path, rename_err
                ));
            }

            if backup_created {
                fs::remove_file(&backup_path).map_err(|e| {
                    format!(
                        "Archive replaced, but failed to remove backup {:?}: {}",
                        backup_path, e
                    )
                })?;
            }
        }
        Err(e) => {
            // 写入失败，尝试清理临时文件，然后返回原始错误。
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
    }

    Ok(get_timeline_state_from_ref(state))
}

/// 把「未保存会话」里的导入素材搬进**工程素材目录**，并改写时间线里的绝对路径。
///
/// 【为什么必须在构造快照之前】`prepare_source_paths_for_save` 会按
/// `take.source_path` 计算 `source_path_relative`。路径不先改对，写进工程的就是指向
/// 临时会话目录（或一台机器上的绝对路径）的相对路径 —— 下次打开必然缺文件，而
/// 那时用户已经删掉了原来的会话。
///
/// 【为什么改写 take 之后还要 apply_to_clip】`Clip` 上的媒体字段是 active take 的
/// **内存投影**，而保存路径的第一步是 `sync_clip_takes_from_flat()`（投影 → take）。
/// 只改 take 不改投影，那次同步会把旧路径写回来。
///
/// 失败只记日志：素材没搬走时工程仍然保存得下来（路径留在会话目录里，文件还在），
/// 而"因为搬不动一个音频文件就拒绝保存工程"是不可接受的。
fn adopt_unsaved_media(state: &AppState, project_path: &Path) {
    let Some(session_dir) = state.import_session_dir() else {
        return;
    };
    if !session_dir.is_dir() {
        return;
    }
    let Some(target_dir) = hifishifter_kernel::media_paths::project_media_dir(project_path) else {
        return;
    };

    let moved = match hifishifter_kernel::media_paths::move_directory(&session_dir, &target_dir) {
        Ok(moved) => moved,
        Err(error) => {
            log::warn!(
                "[import] could not adopt unsaved media into {}: {error}",
                target_dir.display()
            );
            return;
        }
    };
    if moved == 0 {
        let _ = std::fs::remove_dir(&session_dir);
        return;
    }

    let mut rewritten = 0usize;
    {
        let mut timeline = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        for clip in &mut timeline.clips {
            for take in &mut clip.takes {
                let Some(source_path) = take.source_path.clone() else {
                    continue;
                };
                if let Some(rebased) = hifishifter_kernel::media_paths::rebase_path(
                    &source_path,
                    &session_dir,
                    &target_dir,
                ) {
                    take.source_path = Some(rebased);
                    rewritten += 1;
                }
            }
            let active_take = clip
                .active_take_id
                .as_deref()
                .and_then(|id| clip.takes.iter().find(|take| take.id == id))
                .or_else(|| clip.takes.first())
                .cloned();
            if let Some(take) = active_take {
                take.apply_to_clip(clip);
            }
        }
    }
    log::info!(
        "[import] adopted {moved} unsaved media file(s) into {} ({rewritten} path(s) rewritten)",
        target_dir.display()
    );
}

pub(crate) fn save_project_to_path_inner(
    state: &AppState,
    window: &Window,
    project_path: String,
    format: ProjectSaveFormat,
) -> Result<crate::models::TimelineStatePayload, String> {
    let path = resolve_project_save_path(PathBuf::from(&project_path), format)?;
    let project_path = path.display().to_string();
    let name = project_name_from_path(&path);
    // 先把未保存会话的素材收进工程素材目录：这一步会改写 take.source_path，
    // 必须在任何"按路径生成相对路径"的步骤之前。
    adopt_unsaved_media(state, &path);
    // 记事本附件：按正文引用清理未引用条目，再构建快照 —— 顺序不能反，
    // 否则登记表里还留着已被删掉的条目（字节内嵌在工程文件里，随之一起变大）。
    crate::commands::notebook::prepare_assets_for_save(state);
    // 【快照基线要在快照之前取】序列化 + fsync + rename 可能耗时数秒；期间用户的
    // 编辑（时间线打点、记事本、工程元数据）会再次置脏 —— 它们**不在已写出的
    // 文件里**。与 link_bridge::submit 同一条纪律：只有"写出去的就是现在的"才
    // 允许清 dirty，否则关闭窗口时"未保存修改"的提示被静默吞掉，编辑随进程
    // 退出丢失。基线取在快照前：基线与快照之间挤进来的编辑宁可让 dirty 多留
    // 一轮（再存一次即清），也不能误清。
    let saved_timeline_version = state.timeline_version.load(Ordering::Acquire);
    let saved_content_fingerprint = {
        let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        crate::link_bridge::project_content_fingerprint(&p)
    };
    let pf = build_project_file_snapshot(state, &path, &name);
    let bytes = serialize_project_file_for_format(&pf, format)?;

    let auto_backup_settings = load_auto_backup_settings(state);
    let rotated_backup =
        if auto_backup_settings.save_on_save_enabled && is_hifishifter_project_path(&path) {
            rotate_existing_project_file_for_backup(&path)?
        } else {
            None
        };

    // 使用原子保存，防止程序崩溃或断电导致工程文件损坏
    let tmp_path = path.with_extension("tmp_save");
    let write_result: Result<(), String> = (|| {
        write_tmp_file_fsynced(&tmp_path, &bytes)?;
        fs::rename(&tmp_path, &path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            e.to_string()
        })?;
        Ok(())
    })();

    if let Err(err) = write_result {
        restore_rotated_project_backup(rotated_backup.as_ref(), &path);
        return Err(err);
    }

    {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.name = name;
        p.path = Some(project_path.clone());
        // 【清脏的前提是快照仍然是最新内容】见上方的基线说明：代次或内容指纹
        // 在快照后前进过，就说明有编辑不在已写出的文件里 —— 保留 dirty。
        // name/path 本身不计入（保存就是要改它们，见 project_content_fingerprint）。
        let timeline_stable =
            state.timeline_version.load(Ordering::Acquire) == saved_timeline_version;
        let content_stable =
            crate::link_bridge::project_content_fingerprint(&p) == saved_content_fingerprint;
        if timeline_stable && content_stable {
            p.dirty = false;
        }
        p.recent.retain(|x| x != &project_path);
        p.recent.insert(0, project_path.clone());
        if p.recent.len() > 10 {
            p.recent.truncate(10);
        }
        update_window_title(window, &p.name, p.dirty);
    }

    // 持久化最近工程列表
    save_recent_projects(state);

    // 工程身份（缓存归属）+ "仅保存工程时落盘"模式的批量提交。
    crate::render_cache::set_current_project_id(crate::render_cache::project_id_for_path(Some(
        &project_path,
    )));
    crate::render_cache::flush_pending();

    Ok(get_timeline_state_from_ref(state))
}

pub(super) fn get_project_meta(state: State<'_, AppState>) -> crate::models::ProjectMetaPayload {
    state.project_meta_payload()
}

pub(super) fn get_auto_backup_settings(
    state: State<'_, AppState>,
) -> crate::config::AutoBackupSettings {
    load_auto_backup_settings(state.inner())
}

pub(super) fn save_auto_backup_settings(
    state: State<'_, AppState>,
    settings: crate::config::AutoBackupSettings,
) -> serde_json::Value {
    let normalized = settings.normalized();
    if let Some(config_dir) = state.config_dir.get() {
        crate::config::save_auto_backup_settings(config_dir, &normalized);
    }
    serde_json::json!({ "ok": true, "settings": normalized })
}

pub(super) fn run_timed_auto_backup(
    state: State<'_, AppState>,
    path_template: String,
) -> serde_json::Value {
    let now = Local::now();
    let (mut output_path, fallback_used) =
        match resolve_timed_backup_output_path(state.inner(), &path_template, now) {
            Ok(value) => value,
            Err(error) => {
                return serde_json::json!({ "ok": false, "error": error });
            }
        };

    if output_path.extension().is_none() {
        output_path.set_extension("hshp");
    }

    match atomic_write_project_snapshot_to_path(state.inner(), &output_path) {
        Ok(()) => serde_json::json!({
            "ok": true,
            "path": output_path.display().to_string(),
            "formatFallbackApplied": fallback_used,
        }),
        Err(error) => serde_json::json!({ "ok": false, "error": error }),
    }
}

/// 工程切换时按 clip 失效所有派生缓存。
///
/// 【为什么必须对**旧**工程的 clip 调用】这些缓存的 key 只含 clip_id（渲染参数进
/// 哈希，但 map 键本身不含工程身份），条目只在收到该 clip_id 的失效请求时才移除。
/// 切换工程后旧 clip_id 再不会出现，其渲染 PCM / 共振峰结果只能等 LRU 或字节预算
/// 压力才被动逐出 —— 长素材下整 clip 渲染 PCM 可达数百 MB。
///
/// 【为什么不用"整体清空"代替】`pending_rendered_keys` 的语义要求按需移除：一刀切
/// 清空会让传输层把已渲染的 clip 视为未渲染而重新冻结（见
/// `synth_clip_cache::invalidate_clip_all_caches` 的文档注释）。沿用既有按 clip 路径
/// 即可同时满足"清得干净"与"不误伤垫音语义"。
fn switch_safety_invalidate_clip_caches(clip_id: &str) {
    synth_clip_cache::invalidate_clip_all_caches(clip_id);
    crate::formant_cache::invalidate_formant_cache_for_clip(clip_id);
}

pub(super) fn new_project(
    state: State<'_, AppState>,
    window: Window,
) -> crate::models::TimelineStatePayload {
    // 切换/新建工程前必须中断旧工程的后台预渲染，避免旧渲染继续写入缓存。
    let _ = crate::commands::playback::cancel_background_render(state.app_handle.get());
    // 同时作废在途的声道扫描：工程文件里 clip/take id 复用是常态，旧工程的
    // 扫描线程若不拦下，会把结论写进新工程的同 id Take。
    crate::commands::channel_scan::bump_generation();
    // 音高分析缓存（音高曲线 + 逐帧电平）按源文件内容签名索引，跨工程没有语义。
    // 不清则旧工程的曲线常驻：长素材单条可达数 MB，且条目数上限 4096 —— 这是
    // "切换工程内存不释放"的主因。此调用同时递增分析代次，让在途线程放弃。
    crate::commands::pitch_cache::clear_pitch_analysis_caches();
    {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        // 旧工程的整 clip 渲染缓存也必须失效：`new_project` 此前完全不清理，
        // 而 `open_project` 只对本工程（新）的 clip id 做失效，方向是反的 ——
        // 旧 clip_id 再不会收到失效请求，其渲染 PCM 只能等 LRU 压力才逐出。
        for clip in &tl.clips {
            switch_safety_invalidate_clip_caches(&clip.id);
        }
        *tl = crate::state::TimelineState::default();
        state.audio_engine.update_timeline(tl.clone());
        // 新工程从 0 起播：引擎位置不随 update_timeline 自动归零（那是"停止"
        // 语义的一部分，已不再清零），必须显式定位。
        state.audio_engine.seek_sec(0.0);
    }
    state.clear_history();
    {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.name = "Untitled".to_string();
        p.path = None;
        p.dirty = false;
        p.notes_markdown = String::new();
        p.base_scale = "C".to_string();
        p.custom_scale = None;
        p.use_custom_scale = false;
        p.beats_per_bar = 4;
        p.grid_size = "1/4".to_string();
        p.stretch_algorithm_override = None;
        p.hifigan_mel_stretch_override = None;
        // 新工程取全局默认（默认开启）；打开工程时总是尝试读取 UNDO 数据。
        p.save_undo_history = state.ui_settings_snapshot().save_undo_history_by_default;
    }
    // 记事本附件随工程一起清空：登记表归零、落点退回暂存目录、暂存目录清空。
    // 必须在上面的锁释放之后调用（reset 内部自己加锁）。
    state.reset_notebook_assets();
    sync_runtime_stretch_settings(state.inner());
    {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        tl.project_scale_notes = base_scale_notes("C");
        state.audio_engine.update_timeline(tl.clone());
    }
    update_window_title(&window, "Untitled", false);
    // 新工程无路径 → 缓存归属为"未知"（0）：不会被"清理当前工程"误删其它工程。
    crate::render_cache::set_current_project_id(0);
    get_timeline_state(state)
}

pub(super) fn open_project_dialog(app: &tauri::AppHandle) -> serde_json::Value {
    let picked = crate::platform::dialog::FileDialog::new()
        .add_filter("HiFiShifter Project", &["hshp", "hsp"])
        .add_filter("HiFiShifter Backup Project", &["hshp-bak", "hsp-bak"])
        .add_filter("JSON Project", &["json"])
        // 工程是文档，不是素材：移动端收编进 imports/，不污染媒体面板。
        .set_import_target(crate::platform::paths::ImportTarget::Document)
        .pick_file(app);
    match picked {
        None => serde_json::json!({"ok": true, "canceled": true}),
        Some(path) => {
            serde_json::json!({"ok": true, "canceled": false, "path": path.display().to_string()})
        }
    }
}

pub(super) fn open_project(
    state: State<'_, AppState>,
    window: Window,
    project_path: String,
    force: Option<bool>,
) -> crate::models::OpenProjectPayload {
    // 打开新工程前先取消旧工程的后台预渲染，防止旧渲染在替换 timeline/清缓存
    // 期间继续执行并污染新工程的缓存。
    let _ = crate::commands::playback::cancel_background_render(state.app_handle.get());
    // 同时作废在途的声道扫描（同 new_project 的理由：clip/take id 会复用）。
    crate::commands::channel_scan::bump_generation();
    let path = PathBuf::from(&project_path);
    // 读取字节流，自动检测 MessagePack（v3）或 JSON（v1/v2 兼容）格式。
    // 读取失败不再静默当作空文件：把 io 错误带回给前端展示。
    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) => {
            let mut payload = get_timeline_state(state);
            payload.ok = false;
            return crate::models::OpenProjectPayload {
                timeline: payload,
                error: Some(format!("failed to read project file: {e}")),
                project_version_too_new: None,
                project_file_version: None,
                current_project_file_version: None,
            };
        }
    };
    // 先只读取版本号：即使未来版本工程因结构变化而无法完整解析，
    // 也能在尝试加载前给出明确的“可能不兼容”警告。
    let project_file_version = read_project_file_version(&bytes).unwrap_or(0);
    if project_file_version > CURRENT_PROJECT_FILE_VERSION && !force.unwrap_or(false) {
        let mut payload = get_timeline_state(state);
        payload.ok = true;
        return crate::models::OpenProjectPayload {
            timeline: payload,
            error: None,
            project_version_too_new: Some(true),
            project_file_version: Some(project_file_version),
            current_project_file_version: Some(CURRENT_PROJECT_FILE_VERSION),
        };
    }

    let parsed = load_project_file(&bytes);
    let Ok(mut pf) = parsed else {
        let parse_error = parsed
            .err()
            .map(|e| format!("failed to parse project file: {e}"))
            .unwrap_or_else(|| "failed to parse project file".to_string());
        let mut payload = get_timeline_state(state);
        payload.ok = false;
        return crate::models::OpenProjectPayload {
            timeline: payload,
            error: Some(parse_error),
            project_version_too_new: None,
            project_file_version: None,
            current_project_file_version: None,
        };
    };

    // 反序列化 → 会话可用：解析源路径、物化 active take 投影（音频元数据）、
    // 补齐运行时文件元数据、完成版本迁移。工程打开与 `-UNDO` 读取共用同一
    // 套规则（见 finalize_timeline_for_session），避免两条恢复路径漂移。
    let (finalized_timeline, missing_files) =
        finalize_timeline_for_session(pf.timeline, &path, pf.version);
    pf.timeline = finalized_timeline;

    // 打开工程时清除所有渲染缓存，确保旧的预渲染结果不会影响新的播放。
    // 这是修复"音高分析未完成时播放导致音高编辑不生效"问题的关键步骤。
    log::info!("[open_project] Clearing all render caches before loading project...");
    // 音高分析缓存：按源文件内容签名索引，跨工程没有语义，且单条可达数 MB。
    // 同时递增分析代次，让仍在为旧工程跑的分析线程放弃结果（否则它们会在
    // 切换之后往全局缓存里写入一条新工程永远不可达、也无人清理的条目）。
    crate::commands::pitch_cache::clear_pitch_analysis_caches();
    // hnsep 分离缓存键只含 clip_id+采样率+样本数：换工程后同 id/等长 clip
    // 会命中上一个工程的 stems，必须一并清空（低频操作，整体清空可接受）。
    crate::hnsep_onnx::clear_separation_cache();
    // 【方向】必须失效**旧**工程（`state.timeline`）的 clip，而不是即将载入的
    // `pf.timeline` 的 clip。这些缓存按 clip_id 索引且只在收到失效请求时移除；
    // 失效新工程的 id 是空操作（新 clip 尚未渲染），旧 id 则永远收不到请求。
    {
        let old_timeline = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        for clip in &old_timeline.clips {
            switch_safety_invalidate_clip_caches(&clip.id);
        }
    }

    {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        *tl = pf.timeline.clone();
        // 归一化轨道顺序（历史工程文件的 order 字段可能陈旧/冲突：
        // Vec 顺序 == 显示顺序的单一事实来源，加载即自愈）。
        tl.normalize_track_vec();
        // 规范化 Tempo Map（排序/钳制/补 0 位置点），并同步工程基准 BPM。
        tl.normalize_tempo_map();
        if let Some(points) = tl.tempo_map.as_ref() {
            if let Some(first) = points.first() {
                tl.bpm = first.bpm.clamp(10.0, 960.0);
            }
        }
        // 打开工程时为所有含 source_path 的 clip 初始化文件元数据 + 内容指纹，
        // 用于本会话中的外部文件变更检测。此数据仅在程序运行期间有效，不持久化。
        for clip in &mut tl.clips {
            crate::state::TimelineState::populate_clip_file_metadata(clip);
        }
        tl.sync_clip_takes_from_flat();
        let normalized_base_scale = normalize_scale_key(&pf.base_scale);
        let normalized_custom_scale = normalize_custom_scale(pf.custom_scale.clone());
        let normalized_use_custom_scale = pf.use_custom_scale && normalized_custom_scale.is_some();
        tl.project_scale_notes = effective_scale_notes(
            &normalized_base_scale,
            normalized_use_custom_scale,
            normalized_custom_scale.as_ref(),
        );
        // 工程文件里的播放头是"打开后应该站的位置"：投影给引擎，使
        // 「打开工程 → 直接播放」从可见光标起播（引擎是起播的唯一权威，
        // 它不认识 timeline.playhead_sec）。顺序必须 update → seek：
        // 两条命令在引擎 worker 的同一个队列里按序执行。
        let start_sec = tl.playhead_sec.max(0.0);
        state.audio_engine.update_timeline(tl.clone());
        state.audio_engine.seek_sec(start_sec);
    }
    // Tempo Map 存在时，工程基准拍号同步为 0 位置点的拍号（分子/分母）。
    let tempo_map_initial_signature = state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .tempo_map
        .as_ref()
        .and_then(|points| points.first())
        .map(|first| (first.numerator, first.denominator));
    state.clear_history();
    // 无论「保存操作记录」设置是否开启都尝试读取：存在伴生文件就恢复历史
    // （后缀大小写不敏感），读不到则静默保持「无历史」。
    // 【必须传工程自身的版本号】历史快照的版本迁移（v4→v5 的假立体声折叠）按
    // 工程版本执行，不能一律按当前版本 —— 否则恢复出的记录跳过迁移，第一次
    // 撤销会把未折叠的 take 写回时间线。
    let _ = crate::commands::undo_history_file::load_undo_history(state.inner(), &path, pf.version);
    {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.name = project_name_from_path(&path);
        p.path = Some(project_path.clone());
        p.dirty = false;
        p.notes_markdown = pf.notes_markdown;
        // 工程级开关随文件恢复（旧文件缺字段时按默认「保存」）。
        p.save_undo_history = pf.save_undo_history;
        p.base_scale = normalize_scale_key(&pf.base_scale);
        p.custom_scale = normalize_custom_scale(pf.custom_scale);
        p.use_custom_scale = pf.use_custom_scale && p.custom_scale.is_some();
        p.beats_per_bar = normalize_beats_per_bar(pf.beats_per_bar);
        p.time_signature_denominator =
            if matches!(pf.time_signature_denominator, 1 | 2 | 4 | 8 | 16 | 32) {
                pf.time_signature_denominator
            } else {
                4
            };
        if let Some((initial_numerator, initial_denominator)) = tempo_map_initial_signature {
            p.beats_per_bar = initial_numerator.unwrap_or(4).clamp(1, 32);
            p.time_signature_denominator = initial_denominator.unwrap_or(4);
        }
        p.grid_size = normalize_grid_size(&pf.grid_size);
        p.stretch_algorithm_override = pf.synth_config.stretch_algorithm_override;
        p.hifigan_mel_stretch_override = pf.synth_config.hifigan_mel_stretch_override;
        // recent list (in-memory)
        p.recent.retain(|x| x != &project_path);
        p.recent.insert(0, project_path.clone());
        if p.recent.len() > 10 {
            p.recent.truncate(10);
        }
        update_window_title(&window, &p.name, p.dirty);
    }
    // 记事本附件：装载登记表（字节随工程文件一起读入，锁已释放）。
    crate::commands::notebook::bind_assets_on_open(state.inner(), pf.notebook_assets.clone());
    // 渲染缓存的工程归属：用于"仅清理当前工程的缓存"。
    crate::render_cache::set_current_project_id(crate::render_cache::project_id_for_path(Some(
        &project_path,
    )));
    // 防御性修复旧版本工程文件可能存在的“工程音阶与 Tempo Map 初始点分叉”
    // （早期撤销路径不回写工程记录，保存的文件可能带有不一致的 base_scale）：
    // 初始点即工程基准记录，加载后以它为准同步工程记录（含 BPM/拍号/音阶）。
    {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        state.sync_project_record_from_tempo_map(&mut tl, &mut p);
    }
    sync_runtime_stretch_settings(state.inner());
    // 后台声道扫描：把"还没有权威判定档案"的 Take 折叠为单声道。放在这里而不是
    // `finalize_timeline_for_session` 里同步做，是因为同步全量解码会让大工程在
    // 打开时冻结分钟级，而任何一次读不到（文件缺失 / 网络盘未挂载）都会因为工程
    // 随即被保存成 v5 而永久漏判。扫描完成后再请求后台预渲染（折叠会失效渲染
    // 缓存，反过来做会让先渲染出来的结果全部白做）。
    if let Some(handle) = state.app_handle.get() {
        crate::commands::channel_scan::request_channel_scan(handle);
    }

    // 持久化最近工程列表
    save_recent_projects(state.inner());

    let mut payload = get_timeline_state(state);
    if !missing_files.is_empty() {
        payload.missing_files = Some(missing_files);
    }
    crate::models::OpenProjectPayload {
        timeline: payload,
        error: None,
        project_version_too_new: None,
        project_file_version: None,
        current_project_file_version: None,
    }
}

pub(super) fn save_project(
    app: &tauri::AppHandle,
    state: State<'_, AppState>,
    window: Window,
    notes_markdown: Option<String>,
) -> serde_json::Value {
    if let Some(notes_markdown) = notes_markdown {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.notes_markdown = notes_markdown;
    }
    let existing_path = {
        let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.path.clone()
    };
    if let Some(path) = existing_path {
        let format = ProjectSaveFormat::from_path(Path::new(&path));
        return save_project_to_path(
            state,
            window,
            path,
            None,
            None,
            Some(format.extension().to_string()),
        );
    }
    // 【移动端：无路径时落进工程库，不弹 SAF】
    //
    // 移动端的「保存 / 打开」此前是**不对称**的：保存写死到一个固定目录，
    // 打开却要用户自己走 SAF 找一个 `.hshp`。用户看不到那个固定目录，于是
    // 「我保存的工程去哪了」与「我该打开哪个文件」两个问题都回答不了。
    // 现在保存进库、打开看库；SAF 只留给「从设备导入…」与「导出 / 分享」。
    if crate::platform::is_mobile() {
        let dir = match crate::platform::paths::projects_dir(app) {
            Ok(dir) => dir,
            Err(error) => {
                return serde_json::json!({ "ok": false, "error": error });
            }
        };
        let name = default_project_save_name(&state);
        let path = unique_project_path(&dir, &name);
        return save_project_to_path(
            state,
            window,
            path.to_string_lossy().to_string(),
            None,
            None,
            Some(ProjectSaveFormat::Hshp.extension().to_string()),
        );
    }
    // No path yet -> Save As
    save_project_as(app, state, window, None, None)
}

/// 工程库里的一个条目（`list_projects` 的返回元素）。
///
/// 【为什么不解析工程内容】20 个几 MB 的 MessagePack 工程逐个解包要 1–2 秒，
/// 而列表只需要「名字 / 时间 / 大小」。名字取文件名、时间取 mtime —— 三个字段
/// 全部来自目录元数据，20 个工程在 200ms 内出结果。
fn project_library_entries(dir: &std::path::Path, current: Option<&str>) -> Vec<serde_json::Value> {
    let Ok(read_dir) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries: Vec<(u64, serde_json::Value)> = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_project = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("hshp"));
        if !is_project {
            continue;
        }
        let meta = entry.metadata().ok();
        let modified_ms = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let name = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_default();
        let path_text = path.to_string_lossy().to_string();
        entries.push((
            modified_ms,
            serde_json::json!({
                "path": path_text,
                "name": name,
                "modifiedAtMs": modified_ms,
                "sizeBytes": size_bytes,
                "isCurrent": current.is_some_and(|c| c == path_text),
            }),
        ));
    }
    // 最近修改的排前面：库列表的第一条应当就是用户刚保存的那个。
    entries.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    entries.into_iter().map(|(_, value)| value).collect()
}

/// 在库目录里取一个不冲突的工程路径（`名字.hshp` → `名字 (2).hshp` → …）。
fn unique_project_path(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let sanitized: String = name
        .chars()
        .map(|c| {
            if c.is_control() || "/\\:*?\"<>|".contains(c) {
                '_'
            } else {
                c
            }
        })
        .collect();
    let stem = if sanitized.trim().is_empty() {
        "Untitled".to_string()
    } else {
        sanitized.trim().to_string()
    };
    let mut candidate = dir.join(format!("{stem}.hshp"));
    let mut index = 2;
    while candidate.exists() && index < 1000 {
        candidate = dir.join(format!("{stem} ({index}).hshp"));
        index += 1;
    }
    candidate
}

/// 列出工程库（移动端的「打开工程」入口）。
///
/// 桌面也注册这条命令（无副作用）：它只是列一个目录，桌面用户看不到这个入口，
/// 但让两个形态共享同一条命令，比在 invoke 表里按形态注册要少一处分叉。
pub(super) fn list_projects(
    app: &tauri::AppHandle,
    state: State<'_, AppState>,
) -> serde_json::Value {
    let dir = match crate::platform::paths::projects_dir(app) {
        Ok(dir) => dir,
        Err(error) => {
            return serde_json::json!({ "ok": false, "error": error, "projects": [] });
        }
    };
    let current = {
        let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.path.clone()
    };
    let projects = project_library_entries(&dir, current.as_deref());
    serde_json::json!({
        "ok": true,
        "dir": dir.to_string_lossy(),
        "projects": projects,
    })
}

fn default_project_save_name(state: &AppState) -> String {
    let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
    if p.name.trim().is_empty() {
        "Untitled".to_string()
    } else {
        p.name.clone()
    }
}

/// 保存对话框的过滤器表。
///
/// `None` = 用户还没决定格式（「保存 / 另存为」）：列出全部可保存格式，最终格式由
/// 所选路径的扩展名决定。`Some(_)` = 「另存为其他格式」：只带该格式的单一过滤器。
fn project_save_filters(
    format: Option<ProjectSaveFormat>,
) -> Vec<(&'static str, &'static [&'static str])> {
    match format {
        Some(format) => vec![(format.filter_name(), format.extensions())],
        None => ProjectSaveFormat::ALL
            .iter()
            .map(|&format| (format.filter_name(), format.extensions()))
            .collect(),
    }
}

fn project_save_dialog(
    format: Option<ProjectSaveFormat>,
    default_name: &str,
) -> crate::platform::dialog::FileDialog {
    let stem = Path::new(default_name)
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("Untitled");
    let mut dialog = crate::platform::dialog::FileDialog::new();
    for (name, extensions) in project_save_filters(format) {
        dialog = dialog.add_filter(name, extensions);
    }
    let extension = format.map_or("hshp", ProjectSaveFormat::extension);
    dialog.set_file_name(format!("{}.{}", stem, extension))
}

/// 解析保存对话框的格式偏好。
///
/// 缺省（`None`）**不再**锁定成 `.hshp`：普通保存 / 另存为必须能在同一个对话框里
/// 存成任意受支持格式。macOS 的 `NSSavePanel` 没有"文件类型"下拉框，但 rfd 会把
/// 所有过滤器的扩展名合并进 `allowedFileTypes`，因此三项扩展名都可达；Windows
/// 则显示可切换的过滤器下拉。
fn resolve_save_dialog_format(raw: Option<&str>) -> Result<Option<ProjectSaveFormat>, ()> {
    match raw {
        None => Ok(None),
        Some(value) => ProjectSaveFormat::parse(value).map(Some).ok_or(()),
    }
}

pub(super) fn pick_project_save_path(
    app: &tauri::AppHandle,
    state: State<'_, AppState>,
    format: Option<String>,
    default_name: Option<String>,
) -> serde_json::Value {
    let format = match resolve_save_dialog_format(format.as_deref()) {
        Ok(format) => format,
        Err(()) => return serde_json::json!({"ok": false, "error": "unsupported_project_format"}),
    };
    let default_name = default_name
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| default_project_save_name(state.inner()));
    match project_save_dialog(format, &default_name).save_file(app) {
        None => serde_json::json!({"ok": true, "canceled": true}),
        Some(path) => serde_json::json!({
            "ok": true,
            "canceled": false,
            "path": path.display().to_string(),
        }),
    }
}

pub(super) fn save_project_as(
    app: &tauri::AppHandle,
    state: State<'_, AppState>,
    window: Window,
    format: Option<String>,
    notes_markdown: Option<String>,
) -> serde_json::Value {
    if let Some(notes_markdown) = notes_markdown {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.notes_markdown = notes_markdown;
    }
    let default_name = default_project_save_name(state.inner());
    let format = match resolve_save_dialog_format(format.as_deref()) {
        Ok(format) => format,
        Err(()) => return serde_json::json!({"ok": false, "error": "unsupported_project_format"}),
    };
    let picked = project_save_dialog(format, &default_name).save_file(app);
    match picked {
        None => serde_json::json!({"ok": true, "canceled": true}),
        Some(path) => {
            // 未预设格式时（普通保存 / 另存为）由路径扩展名决定；预设格式时保持
            // 「另存为其他格式」选定的那一项，扩展名不符会在 save_project_to_path 报错。
            let format = format.unwrap_or_else(|| ProjectSaveFormat::from_path(&path));
            save_project_to_path(
                state,
                window,
                path.display().to_string(),
                None,
                None,
                Some(format.extension().to_string()),
            )
        }
    }
}

/// 读取目标路径已有 HiFiShifter 工程文件的版本号（仅当目标确实是工程文件时）。
///
/// - 目标不存在、不是工程文件或读取失败时返回 `None`（无需覆盖警告）。
/// - ZIP 归档是打包容器而非直接的工程文件，跳过检查。
fn detect_save_target_version_conflict(path: &Path) -> Option<u32> {
    if !path.exists() {
        return None;
    }
    if is_zip_path(path) {
        return None;
    }
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    if !matches!(ext.as_deref(), Some("hshp") | Some("hsp") | Some("json")) {
        return None;
    }
    let bytes = fs::read(path).unwrap_or_default();
    if bytes.is_empty() {
        return None;
    }
    read_project_file_version(&bytes)
}

/// 保存到指定路径；若目标已存在版本不同的 HiFiShifter 工程文件，先返回
/// 版本冲突信号而不直接覆盖，由前端弹出确认窗口（force=true 表示已确认）。
pub(super) fn save_project_to_path(
    state: State<'_, AppState>,
    window: Window,
    project_path: String,
    notes_markdown: Option<String>,
    force: Option<bool>,
    format: Option<String>,
) -> serde_json::Value {
    if let Some(notes_markdown) = notes_markdown {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        p.notes_markdown = notes_markdown;
    }
    let requested_format = match format.as_deref() {
        Some(raw) => match ProjectSaveFormat::parse(raw) {
            Some(format) => format,
            None => return serde_json::json!({"ok": false, "error": "unsupported_project_format"}),
        },
        None => ProjectSaveFormat::from_path(Path::new(&project_path)),
    };
    let path = match resolve_project_save_path(PathBuf::from(&project_path), requested_format) {
        Ok(path) => path,
        Err(error) => return serde_json::json!({"ok": false, "error": error}),
    };
    let project_path = path.display().to_string();

    if requested_format != ProjectSaveFormat::Zip && !force.unwrap_or(false) {
        if let Some(existing_version) = detect_save_target_version_conflict(&path) {
            if existing_version != CURRENT_PROJECT_FILE_VERSION {
                return serde_json::json!({
                    "ok": false,
                    "canceled": false,
                    "versionConflict": true,
                    "path": project_path,
                    "format": requested_format.extension(),
                    "existingVersion": existing_version,
                    "currentVersion": CURRENT_PROJECT_FILE_VERSION,
                    "existingIsNewer": existing_version > CURRENT_PROJECT_FILE_VERSION,
                });
            }
        }
    }

    if requested_format == ProjectSaveFormat::Zip {
        match save_project_archive_to_zip_inner(state.inner(), &path) {
            Ok(timeline) => {
                // 操作记录随归档一起打包：写在压缩包内、与内嵌工程文件同级
                // （`<工程名>.hshp-UNDO`），不再另存到压缩包外面。
                return serde_json::json!({
                    "ok": true,
                    "canceled": false,
                    "path": project_path,
                    "archived": true,
                    "timeline": timeline
                });
            }
            Err(e) => {
                return serde_json::json!({"ok": false, "error": e});
            }
        }
    }

    match save_project_to_path_inner(
        state.inner(),
        &window,
        project_path.clone(),
        requested_format,
    ) {
        Ok(timeline) => {
            // 工程写成功后带出操作记录（设置未开启 / 写入失败都静默）。
            let _ = crate::commands::undo_history_file::save_undo_history(state.inner(), &path);
            serde_json::json!({"ok": true, "canceled": false, "path": project_path, "timeline": timeline })
        }
        Err(e) => serde_json::json!({"ok": false, "error": e}),
    }
}

pub(super) fn close_window(window: Window) -> serde_json::Value {
    let _ = window.close();
    ok_bool()
}

/// 写入记事本内容并登记为一步可撤销操作。
///
/// 连续写入在后端按**历史结构**合并（前沿已是「编辑记事本」步则并入，见
/// `AppState::set_notes_markdown`），不依赖任何前端时序。记事本不在时间线
/// 上，因此这里既不触碰音频引擎，也不返回时间线载荷 —— 只回工程元信息供
/// 前端同步。
pub(super) fn set_project_notes(
    state: State<'_, AppState>,
    notes_markdown: String,
) -> serde_json::Value {
    state.set_notes_markdown(notes_markdown);
    serde_json::json!({
        "ok": true,
        "project": state.project_meta_payload(),
    })
}

pub(super) fn set_project_base_scale(
    state: State<'_, AppState>,
    base_scale: String,
) -> serde_json::Value {
    let normalized = normalize_scale_key(&base_scale);
    let (name, changed, was_clean) = {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        if p.base_scale == normalized && !p.use_custom_scale {
            return serde_json::json!({ "ok": true, "base_scale": p.base_scale });
        }
        let was_clean = !p.dirty;
        p.base_scale = normalized.clone();
        p.use_custom_scale = false;
        p.dirty = true;
        (p.name.clone(), true, was_clean)
    };

    if changed && was_clean {
        if let Some(handle) = state.app_handle.get() {
            use tauri::Manager;
            if let Some(win) = handle.get_webview_window("main") {
                let title = format!("HiFiShifter - {}*", name);
                let _ = win.set_title(&title);
            }
        }
    }

    {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        // 工程音阶变化会同步到 Tempo Map 初始点：先打撤销快照，
        // 否则该 Tempo Map 变化无法撤销（与 set_timeline_tempo_map 的
        // “工程影响性变化先 checkpoint”约定一致）。
        if tl.tempo_map.is_some() {
            state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditProjectSettings);
        }
        tl.project_scale_notes = base_scale_notes(&normalized);
        // 初始点即工程基准记录：工程音阶变化同步到 Tempo Map 初始点。
        if let Some(points) = tl.tempo_map.as_mut() {
            if let Some(first) = points.first_mut() {
                first.scale = Some(crate::state::TempoScaleData {
                    key: Some(normalized.clone()),
                    name: None,
                    notes: None,
                });
            }
        }
        state.audio_engine.update_timeline(tl.clone());
        // 工程音阶变化影响子轨道“度数差”等依赖音阶的渲染（未被子轨道 Tempo Map 音阶覆盖的区域），
        // 失效所有渲染缓存并触发后台预渲染。
        for clip in &tl.clips {
            crate::synth_clip_cache::invalidate_clip_all_caches(&clip.id);
        }
    }
    if let Some(handle) = state.app_handle.get() {
        crate::commands::playback::request_background_render(handle);
    }

    let payload = state.project_meta_payload();
    serde_json::json!({ "ok": true, "project": payload })
}

pub(super) fn set_project_custom_scale(
    state: State<'_, AppState>,
    custom_scale: CustomScale,
) -> serde_json::Value {
    let normalized = custom_scale.normalized();
    let (name, changed, was_clean) = {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        let changed = p.custom_scale.as_ref().map(|s| (&s.id, &s.name, &s.notes))
            != Some((&normalized.id, &normalized.name, &normalized.notes))
            || !p.use_custom_scale;
        if !changed {
            return serde_json::json!({ "ok": true, "project": state.project_meta_payload() });
        }
        let was_clean = !p.dirty;
        p.custom_scale = Some(normalized.clone());
        p.use_custom_scale = true;
        p.dirty = true;
        (p.name.clone(), true, was_clean)
    };

    if changed && was_clean {
        if let Some(handle) = state.app_handle.get() {
            use tauri::Manager;
            if let Some(win) = handle.get_webview_window("main") {
                let title = format!("HiFiShifter - {}*", name);
                let _ = win.set_title(&title);
            }
        }
    }

    {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        // 与 set_project_base_scale 一致：Tempo Map 初始点会被改写，先打撤销快照。
        if tl.tempo_map.is_some() {
            state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditProjectSettings);
        }
        tl.project_scale_notes = normalized.notes.clone();
        // 初始点即工程基准记录：工程音阶变化同步到 Tempo Map 初始点。
        if let Some(points) = tl.tempo_map.as_mut() {
            if let Some(first) = points.first_mut() {
                first.scale = Some(crate::state::TempoScaleData {
                    key: None,
                    name: Some(normalized.name.clone()),
                    notes: Some(normalized.notes.clone()),
                });
            }
        }
        state.audio_engine.update_timeline(tl.clone());
        // 工程音阶变化影响子轨道“度数差”等依赖音阶的渲染（未被子轨道 Tempo Map 音阶覆盖的区域），
        // 失效所有渲染缓存并触发后台预渲染。
        for clip in &tl.clips {
            crate::synth_clip_cache::invalidate_clip_all_caches(&clip.id);
        }
    }
    if let Some(handle) = state.app_handle.get() {
        crate::commands::playback::request_background_render(handle);
    }

    serde_json::json!({ "ok": true, "project": state.project_meta_payload() })
}

pub(super) fn set_project_timeline_settings(
    state: State<'_, AppState>,
    beats_per_bar: u32,
    time_signature_denominator: u32,
    grid_size: String,
) -> serde_json::Value {
    let normalized_beats = normalize_beats_per_bar(beats_per_bar);
    let normalized_denominator = if matches!(time_signature_denominator, 1 | 2 | 4 | 8 | 16 | 32) {
        time_signature_denominator
    } else {
        4
    };
    let normalized_grid = normalize_grid_size(&grid_size);

    let (name, changed, was_clean) = {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        let changed = p.beats_per_bar != normalized_beats
            || p.time_signature_denominator != normalized_denominator
            || p.grid_size != normalized_grid;
        if !changed {
            return serde_json::json!({ "ok": true, "project": state.project_meta_payload() });
        }
        let was_clean = !p.dirty;
        p.beats_per_bar = normalized_beats;
        p.time_signature_denominator = normalized_denominator;
        p.grid_size = normalized_grid;
        p.dirty = true;
        (p.name.clone(), true, was_clean)
    };

    // Tempo Map 存在时，工程基准拍号变化同步到 0 位置点（保持“删除 Tempo Map 后回退一致”）。
    {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        // 初始点会被改写：先打撤销快照（工程影响性变化，与上面两个命令一致）。
        if tl.tempo_map.is_some() {
            state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditProjectSettings);
        }
        if let Some(points) = tl.tempo_map.as_mut() {
            if let Some(first) = points.first_mut() {
                first.numerator = Some(normalized_beats);
                first.denominator = Some(normalized_denominator);
            }
            state.audio_engine.update_timeline(tl.clone());
        }
    }

    // 网格 / 拍号变化影响节拍器响点表（细分步长 / 小节首位置），重建之。
    crate::commands::playback::refresh_metronome_schedule(&state);

    if changed && was_clean {
        if let Some(handle) = state.app_handle.get() {
            use tauri::Manager;
            if let Some(win) = handle.get_webview_window("main") {
                let title = format!("HiFiShifter - {}*", name);
                let _ = win.set_title(&title);
            }
        }
    }

    serde_json::json!({ "ok": true, "project": state.project_meta_payload() })
}

pub(super) fn set_project_stretch_settings(
    state: State<'_, AppState>,
    stretch_algorithm_override: Option<UserStretchAlgorithm>,
    hifigan_mel_stretch_override: Option<bool>,
) -> serde_json::Value {
    let (name, changed, was_clean) = {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        let changed = p.stretch_algorithm_override != stretch_algorithm_override
            || p.hifigan_mel_stretch_override != hifigan_mel_stretch_override;
        if !changed {
            return serde_json::json!({ "ok": true, "project": state.project_meta_payload() });
        }
        let was_clean = !p.dirty;
        p.stretch_algorithm_override = stretch_algorithm_override;
        p.hifigan_mel_stretch_override = hifigan_mel_stretch_override;
        p.dirty = true;
        (p.name.clone(), true, was_clean)
    };

    if changed && was_clean {
        if let Some(handle) = state.app_handle.get() {
            use tauri::Manager;
            if let Some(win) = handle.get_webview_window("main") {
                let title = format!("HiFiShifter - {}*", name);
                let _ = win.set_title(&title);
            }
        }
    }

    update_project_stretch_overrides(stretch_algorithm_override, hifigan_mel_stretch_override);
    {
        let timeline = state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for clip in &timeline.clips {
            crate::synth_clip_cache::invalidate_clip_all_caches(&clip.id);
        }
        state.audio_engine.update_timeline(timeline);
    }
    if let Some(handle) = state.app_handle.get() {
        crate::commands::playback::request_background_render(handle);
    }
    serde_json::json!({ "ok": true, "project": state.project_meta_payload() })
}

#[cfg(test)]
mod tests {
    use super::{
        project_save_filters, resolve_project_save_path, resolve_save_dialog_format,
        save_project_archive_to_zip_inner, ProjectSaveFormat,
    };
    use crate::state::{AppState, HistoryOp};

    #[test]
    fn explicit_save_format_validates_and_completes_extensions() {
        let path = resolve_project_save_path(
            std::path::PathBuf::from("example-project"),
            ProjectSaveFormat::Json,
        )
        .expect("extension should be added");
        assert_eq!(
            path.extension().and_then(|value| value.to_str()),
            Some("json")
        );

        assert!(resolve_project_save_path(
            std::path::PathBuf::from("example-project.hsp"),
            ProjectSaveFormat::Hshp,
        )
        .is_ok());
        assert_eq!(
            resolve_project_save_path(
                std::path::PathBuf::from("example-project.zip"),
                ProjectSaveFormat::Json,
            )
            .expect_err("format/extension mismatch"),
            "format_extension_mismatch"
        );
        assert_eq!(
            resolve_project_save_path(
                std::path::PathBuf::from("example-project.txt"),
                ProjectSaveFormat::Hshp,
            )
            .expect_err("unsupported extension"),
            "unsupported_project_extension"
        );
    }

    #[test]
    fn a_missing_save_format_offers_every_project_format() {
        // 普通保存 / 另存为不预设格式：对话框必须列出全部可保存类型。
        // macOS 的 NSSavePanel 没有"文件类型"下拉框，但 rfd 会把所有过滤器的扩展名
        // 合并进 allowedFileTypes，因此三项都可达。
        let filters = project_save_filters(None);
        assert_eq!(filters.len(), 3);
        assert_eq!(filters[0], ("HiFiShifter Project", &["hshp", "hsp"][..]));
        assert_eq!(filters[1], ("JSON Project", &["json"][..]));
        assert_eq!(filters[2], ("Archive Zip", &["zip"][..]));

        // 缺省 = 不锁定格式，最终由所选路径的扩展名决定。
        assert_eq!(resolve_save_dialog_format(None), Ok(None));
        assert_eq!(
            resolve_save_dialog_format(Some("json")),
            Ok(Some(ProjectSaveFormat::Json))
        );
        assert_eq!(
            resolve_save_dialog_format(Some(" ZIP ")),
            Ok(Some(ProjectSaveFormat::Zip))
        );
        // 未知格式仍是硬错误，不能悄悄退化成 `.hshp`。
        assert_eq!(resolve_save_dialog_format(Some("wav")), Err(()));
    }

    #[test]
    fn an_explicit_save_format_keeps_a_single_filter() {
        assert_eq!(
            project_save_filters(Some(ProjectSaveFormat::Json)),
            vec![("JSON Project", &["json"][..])]
        );
    }

    #[test]
    fn zip_archive_embeds_undo_history_next_to_the_project_file() {
        // 另存为 zip 时，操作记录必须打进压缩包内、与内嵌工程文件同级
        // （`<工程名>.hshp-UNDO`），而不是留在压缩包外面。
        let state = AppState::default();
        // 工程级开关（默认开启；显式置位以锁定语义）决定是否写出 UNDO 数据。
        {
            let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
            p.save_undo_history = true;
        }
        {
            let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
            state.checkpoint_timeline(&tl, HistoryOp::AddClip);
        }

        let dir =
            std::env::temp_dir().join(format!("hifishifter_zip_undo_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let zip_path = dir.join("My Song.zip");
        save_project_archive_to_zip_inner(&state, &zip_path).expect("archive save");

        let file = std::fs::File::open(&zip_path).expect("open zip");
        let mut archive = zip::ZipArchive::new(file).expect("zip archive");
        let names: Vec<String> = (0..archive.len())
            // zip 9 起 `ZipFile::name()` 返回 `Result<Cow<str>, ZipError>`
            // （文件名解码可能失败），不再是无条件 `&str`。
            .filter_map(|index| {
                archive
                    .by_index(index)
                    .ok()
                    .and_then(|e| e.name().ok().map(|name| name.to_string()))
            })
            .collect();
        assert!(
            names.iter().any(|name| name == "My Song.hshp"),
            "内嵌工程文件应在压缩包根: {names:?}"
        );
        assert!(
            names.iter().any(|name| name == "My Song.hshp-UNDO"),
            "操作记录应与内嵌工程文件同级: {names:?}"
        );
        assert!(
            !zip_path.with_file_name("My Song.zip-UNDO").exists(),
            "压缩包外不应再另存一份操作记录"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod stretch_pinning_tests {
    use super::pinned_stretch_settings;
    use hifishifter_kernel::config::UiSettings;
    use hifishifter_kernel::time_stretch::UserStretchAlgorithm;

    /// 显式选择必须原样写进工程文件。
    #[test]
    fn an_explicit_choice_is_written_as_is() {
        let settings = UiSettings::default();
        let (algorithm, mel) = pinned_stretch_settings(
            Some(UserStretchAlgorithm::Soundtouch),
            Some(false),
            &settings,
        );
        assert_eq!(algorithm, UserStretchAlgorithm::Soundtouch);
        assert!(!mel);
    }

    /// 没有显式选择（新工程 / 旧文件）时，保存那一刻的全局值被固化下来。
    ///
    /// 【为什么这条是核心】工程此前是"None = 继承全局"，于是文件里没有这个决定，
    /// 换台机器就换个声音。现在保存会把当时生效的值写死，工程从此自洽。
    #[test]
    fn an_inherited_value_is_pinned_at_save_time() {
        let mut settings = UiSettings::default();
        settings.default_stretch_algorithm = UserStretchAlgorithm::Linear;
        settings.default_hifigan_mel_stretch = false;

        let (algorithm, mel) = pinned_stretch_settings(None, None, &settings);
        assert_eq!(algorithm, UserStretchAlgorithm::Linear);
        assert!(!mel);

        // 固化之后即便全局再变，工程里那个值也不该跟着变。
        settings.default_stretch_algorithm = UserStretchAlgorithm::Signalsmith;
        let (again, _) = pinned_stretch_settings(Some(algorithm), Some(mel), &settings);
        assert_eq!(again, UserStretchAlgorithm::Linear);
    }
}
