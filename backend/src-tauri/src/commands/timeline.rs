use crate::state::AppState;
use crate::state::SplitTransitionDurationUnit;
use crate::state::SplitTransitionMode;
use crate::state::SplitTransitionOptions;
use base64::Engine;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use tauri::Emitter;
use tauri::Manager;
use tauri::State;
use uuid::Uuid;

use super::common::ensure_temp_dir;

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct ClipFormantStatusPayload {
    clip_id: String,
    status: String,
}

fn emit_clip_formant_status(app: &tauri::AppHandle, clip_id: &str, status: &str) {
    let _ = app.emit(
        "clip_formant_status",
        ClipFormantStatusPayload {
            clip_id: clip_id.to_string(),
            status: status.to_string(),
        },
    );
}

fn clip_formant_rebuild_needs_refresh(
    before: Option<&crate::state::Clip>,
    after: &crate::state::Clip,
) -> bool {
    let before_enabled = before
        .and_then(|clip| clip.formant_morph.as_ref())
        .map(|params| params.enabled)
        .unwrap_or(false);
    let after_enabled = after
        .formant_morph
        .as_ref()
        .map(|params| params.enabled)
        .unwrap_or(false);

    if !before_enabled && !after_enabled {
        return false;
    }

    let before_params = before.and_then(|clip| clip.formant_morph.as_ref());
    let after_params = after.formant_morph.as_ref();
    let params_changed = before_params != after_params;
    let source_changed = before
        .map(|clip| {
            clip.source_path != after.source_path
                || (clip.source_start_sec - after.source_start_sec).abs() > 1e-9
                || (clip.source_end_sec - after.source_end_sec).abs() > 1e-9
                || clip.reversed != after.reversed
        })
        .unwrap_or(after_enabled);

    params_changed || source_changed
}

fn schedule_clip_formant_rebuild(state: &AppState, clip: crate::state::Clip) {
    let Some(app) = state.app_handle.get().cloned() else {
        return;
    };
    let clip_id = clip.id.clone();
    let Some(formant) = clip.formant_morph.as_ref() else {
        crate::formant_cache::cancel_formant_rebuild_generation(&clip_id);
        return;
    };
    if !formant.enabled {
        crate::formant_cache::cancel_formant_rebuild_generation(&clip_id);
        return;
    }

    let generation = crate::formant_cache::begin_formant_rebuild_generation(&clip_id);
    if let Some(formant) = clip.formant_morph.as_ref() {
        crate::formant_cache::formant_debug_log(format!(
            "schedule rebuild clip_id={} generation={} f1={:.1} f2={:.1} strength={:.3} source={} range=[{:.3},{:.3}] reversed={}",
            clip_id,
            generation,
            formant.target_f1_hz,
            formant.target_f2_hz,
            formant.strength,
            clip.source_path.as_deref().unwrap_or(""),
            clip.source_start_sec,
            clip.source_end_sec,
            clip.reversed,
        ));
    }
    emit_clip_formant_status(&app, &clip_id, "rebuilding");

    let out_rate = state.audio_engine.sample_rate_hz().max(8_000);
    std::thread::spawn(move || {
        let result = crate::formant_cache::compute_formant_cache_entry_for_clip(&clip, out_rate);

        if !crate::formant_cache::is_current_formant_rebuild_generation(&clip_id, generation) {
            crate::formant_cache::formant_debug_log(format!(
                "discard stale rebuild clip_id={} generation={}",
                clip_id, generation
            ));
            return;
        }

        match result {
            Ok((key, entry)) => {
                crate::formant_cache::formant_debug_log(format!(
                    "rebuild ready clip_id={} generation={} frames={} sr={}",
                    clip_id, generation, entry.frames, entry.sample_rate
                ));
                crate::formant_cache::insert_formant_cache_entry(key, entry);
                emit_clip_formant_status(&app, &clip_id, "ready");
                let state = app.state::<AppState>();
                let timeline = match state.timeline.lock() {
                    Ok(guard) => guard.clone(),
                    Err(poisoned) => poisoned.into_inner().clone(),
                };
                state.audio_engine.update_timeline(timeline);
            }
            Err(error) => {
                crate::formant_cache::formant_debug_log(format!(
                    "rebuild failed clip_id={} generation={} error={}",
                    clip_id, generation, error
                ));
                emit_clip_formant_status(&app, &clip_id, "failed");
            }
        }
    });
}

// ===================== dialogs / io =====================

/// 构造 import 失败响应：ok=false + missing_files 携带错误原因（沿用既有约定）。
fn import_audio_bytes_error(message: &str) -> crate::models::TimelineStatePayload {
    let mut payload =
        crate::state::unversioned_timeline_payload(&crate::state::TimelineState::default());
    payload.ok = false;
    payload.missing_files = Some(vec![message.to_string()]);
    payload
}

/// `import_audio_bytes` 解码后的字节上限（1 GiB）。
/// `MAX_IMPORT_AUDIO_BASE64_LEN` 是对应的 base64 文本长度上限（见 import_audio_bytes）。
const MAX_IMPORT_AUDIO_BYTES: usize = 1024 * 1024 * 1024;
const MAX_IMPORT_AUDIO_BASE64_LEN: usize = MAX_IMPORT_AUDIO_BYTES / 3 * 4 + 4;

/// 导入素材的落点：工程素材目录 / 未保存会话目录（见 `hifishifter_kernel::media_paths`）。
///
/// 【为什么不用临时目录】拖放导入走 `import_audio_bytes`：浏览器只给字节流，
/// 落盘后的文件就是该 clip 的**唯一**副本。`%TEMP%/hifishifter/` 在每次启动时被清理，
/// 会让「导入 → 保存工程 → 重启」直接丢掉素材（源文件无从恢复）。
///
/// 【为什么不再放设置目录】历史实现把文件写进 `<设置目录>/imported_media/` ——
/// 设置目录里躺着几百 MB 音频，工程搬走后素材还钉在原机器上。现在的规则是：
/// 工程已保存 → `<工程目录>/<工程名>_media/`；工程未保存 → `<本地根>/unsaved/<会话>/`。
fn import_target_dir(state: &AppState) -> Option<std::path::PathBuf> {
    let project_path = state.current_project_path();
    let local_root = hifishifter_kernel::app_paths::local_data_dir();
    let session = state.import_session_id().to_string();
    let dir = hifishifter_kernel::media_paths::import_target_dir(
        project_path.as_deref(),
        local_root.as_deref(),
        &session,
    )?;
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

/// 拖放导入落盘时**不允许**出现的扩展名。
///
/// 这一串的共同点：在三个平台上"双击即执行"（或能改注册表 / 加载 DLL）。
const FORBIDDEN_IMPORT_EXTS: &[&str] = &[
    "exe", "com", "scr", "pif", "bat", "cmd", "ps1", "psm1", "vbs", "vbe", "js", "jse", "wsf",
    "wsh", "msi", "msp", "lnk", "url", "reg", "hta", "cpl", "dll", "ocx", "sys", "jar", "sh",
    "command", "desktop", "app",
];

/// 拖放导入落盘用的扩展名（只保留字母数字，最多 8 位）。
///
/// 【为什么必须收口】`file_name` 来自渲染进程，而这条命令把字节写到
/// `<config>/imported_media/import_<uuid>.<ext>` —— 一个**路径可预测**的位置。
/// 扩展名原样沿用就等于给出一条"把任意内容写成任意可执行文件"的通道
/// （`.bat` / `.exe` / `.lnk`…），而本应用还有"用默认程序打开路径"的命令，
/// 两者一串就是代码执行。危险扩展名一律降级为 `bin`：解码按**内容**探测
/// （`try_read_audio_header_only` 走 symphonia probe），不依赖扩展名。
fn import_file_extension(file_name: &str) -> String {
    let raw = Path::new(file_name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let cleaned: String = raw
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(8)
        .collect();
    if cleaned.is_empty() || FORBIDDEN_IMPORT_EXTS.contains(&cleaned.as_str()) {
        return "bin".to_string();
    }
    cleaned
}
pub(super) fn import_audio_bytes(
    state: State<'_, AppState>,
    file_name: String,
    base64_data: String,
    track_id: Option<Option<String>>,
    start_sec: Option<f64>,
) -> crate::models::TimelineStatePayload {
    if hifishifter_kernel::log_policy::probes_enabled() {
        log::warn!(
            "import_audio_bytes(file_name={}, base64_len={}, track_id={:?}, start_sec={:?})",
            file_name,
            base64_data.len(),
            track_id,
            start_sec
        );
    }
    // 长度先看，门禁在分配之前：与 notebook 模块的 `MAX_ASSET_BASE64_LEN` 同一理由，
    // base64 解码会立刻分配 3/4 的输入长度。合法的拖放音频可达数百 MB，上限给到
    // 解码后 1 GiB —— 超过它必然不是拖放误传，而是异常载荷（跑飞的渲染进程 /
    // 被篡改的 IPC 调用），不能让它决定本进程的内存分配。
    if base64_data.len() > MAX_IMPORT_AUDIO_BASE64_LEN {
        return import_audio_bytes_error("import_audio_too_large");
    }
    let engine = base64::engine::general_purpose::STANDARD;
    // 解码/写盘失败必须显式报错返回：静默降级会让用户拿到一个时长为 0、
    // 指向不存在临时文件的坏 clip，且无任何提示可排查。
    let bytes = match engine.decode(base64_data.as_bytes()) {
        Ok(b) if !b.is_empty() => b,
        Ok(_) => {
            return import_audio_bytes_error("decoded audio payload is empty");
        }
        Err(e) => {
            return import_audio_bytes_error(&format!("base64 decode failed: {e}"));
        }
    };

    let ext = import_file_extension(&file_name);
    // 落点见 `import_target_dir`：工程素材目录 / 未保存会话目录。这里的文件是 clip
    // 的唯一副本，绝不能放进启动即清理的临时目录。
    // 仅当两者都不可用（极端降级：没有工程路径、也解析不出本地数据根）时才退回临时目录。
    let path = match import_target_dir(&state) {
        Some(dir) => dir.join(format!("import_{}.{}", Uuid::new_v4().simple(), ext)),
        None => ensure_temp_dir()
            .ok()
            .unwrap_or_else(std::env::temp_dir)
            .join(format!("import_{}.{}", Uuid::new_v4().simple(), ext)),
    };

    if let Err(e) = fs::write(&path, &bytes) {
        // 文案必须说出**实际落点**：用户看到"写不进去"时，第一件想知道的就是写到哪、
        // 以及去哪儿找。顺带指出工程素材目录，是因为多半是那个位置没有写权限
        // （工程放在只读共享盘上）。
        return import_audio_bytes_error(&format!(
            "failed to write imported file to {}: {e} (imported media is stored next to the project, in the <project name>_media folder)",
            path.display()
        ));
    }

    // 与 import_audio_item 一致的可解码性校验：否则不可解码的负载会留下
    // 一个时长回退 4s、无波形的坏 clip，且其临时文件永远无人清理。
    let Some(header) = crate::audio_utils::try_read_audio_header_only(&path) else {
        let _ = fs::remove_file(&path);
        return import_audio_bytes_error(&format!(
            "media_has_no_audio_or_unsupported_codec: {}",
            path.display()
        ));
    };
    // 导入声道策略判定：必须在取 timeline 锁之前完成（可能解码音频）。
    let channel_decision = crate::channel_policy::precompute_decision(
        Some(&path),
        Some(header.channels),
        None,
        &crate::config::channel_import_policy(),
    );

    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMedia);
    let resolved_track_id: Option<String> = match track_id {
        None => None,
        Some(Some(id)) => Some(id),
        Some(None) => Some(tl.add_track(Some("Track".to_string()), None, None)),
    };

    // 磁盘名是 import_<uuid>.<ext>（避免同名覆盖），显示名用用户看到的原始文件名。
    let clip_id = tl.import_audio_item(
        &path.display().to_string(),
        resolved_track_id,
        start_sec,
        channel_decision,
        Some(file_name.as_str()),
    );
    // 只有开了 Compose 的根轨道才需要 GAME。导入完成时先入队；模型推理
    // 放到后台线程，避免把 200MB 音频的导入命令卡在推理上。
    let root_id = tl
        .clips
        .iter()
        .find(|clip| clip.id == clip_id)
        .and_then(|clip| tl.resolve_root_track_id(&clip.track_id));
    let schedule_syllables = if let Some(root_id) = root_id {
        if tl
            .tracks
            .iter()
            .any(|track| track.id == root_id && track.compose_enabled)
        {
            Some(clip_id)
        } else {
            None
        }
    } else {
        None
    };
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if let Some(clip_id) = schedule_syllables {
        crate::commands::syllable::start_clip_syllables(&state, clip_id);
    }
    payload
}

pub(super) fn import_audio_item(
    state: State<'_, AppState>,
    audio_path: String,
    track_id: Option<Option<String>>,
    start_sec: Option<f64>,
    media_audio_stream_index: Option<usize>,
) -> crate::models::TimelineStatePayload {
    if hifishifter_kernel::log_policy::probes_enabled() {
        log::warn!(
            "import_audio_item(audio_path={}, track_id={:?}, start_sec={:?}, stream={:?})",
            audio_path,
            track_id,
            start_sec,
            media_audio_stream_index
        );
    }

    // 多音轨视频：用户显式选择某条音轨时，先把该音轨抽取为源文件旁边的
    // WAV 缓存，再走普通导入流程。未指定时保留原始媒体路径，由 Symphonia
    // 在需要时直接解码默认音轨。
    let source_path = if let Some(stream_index) = media_audio_stream_index {
        if crate::media::is_video_extension(std::path::Path::new(&audio_path)) {
            match crate::media::extract_audio_stream_to_wav(
                std::path::Path::new(&audio_path),
                stream_index,
            ) {
                Ok(path) => path,
                Err(error) => {
                    let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
                    let mut payload = state.timeline_payload(&tl);
                    payload.project = Some(state.project_meta_payload());
                    payload.ok = false;
                    payload.created_clip_ids = Some(vec![]);
                    payload.missing_files = Some(vec![error]);
                    return payload;
                }
            }
        } else {
            audio_path.clone()
        }
    } else {
        audio_path.clone()
    };

    let source_meta = std::path::Path::new(&source_path);
    let header = if source_meta.exists() {
        crate::audio_utils::try_read_audio_header_only(source_meta)
    } else {
        None
    };
    if source_meta.exists() && header.is_none() {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        let mut payload = state.timeline_payload(&tl);
        payload.project = Some(state.project_meta_payload());
        payload.ok = false;
        payload.created_clip_ids = Some(vec![]);
        payload.missing_files = Some(vec![format!(
            "media_has_no_audio_or_unsupported_codec: {}",
            source_meta.display()
        )]);
        return payload;
    }

    // 导入声道策略判定：必须在取 timeline 锁之前完成（可能解码音频，
    // 而该锁是所有命令与 UI 轮询的串行点）。
    let channel_decision = crate::channel_policy::precompute_decision(
        Some(source_meta),
        header.as_ref().map(|h| h.channels),
        None,
        &crate::config::channel_import_policy(),
    );

    {
        let mut rt = state.runtime.lock().unwrap_or_else(|e| e.into_inner());
        rt.audio_loaded = true;
    }

    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMedia);
    let resolved_track_id: Option<String> = match track_id {
        None => None,
        Some(Some(id)) => Some(id),
        Some(None) => Some(tl.add_track(Some("Track".to_string()), None, None)),
    };

    // 按路径导入：显示名就是磁盘文件名，不需要额外指定。
    let clip_id = tl.import_audio_item(
        &source_path,
        resolved_track_id,
        start_sec,
        channel_decision,
        None,
    );
    let schedule_syllables = tl
        .clips
        .iter()
        .find(|clip| clip.id == clip_id)
        .and_then(|clip| tl.resolve_root_track_id(&clip.track_id))
        .filter(|root_id| {
            tl.tracks
                .iter()
                .any(|track| track.id == *root_id && track.compose_enabled)
        })
        .map(|_| clip_id);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if let Some(clip_id) = schedule_syllables {
        crate::commands::syllable::start_clip_syllables(&state, clip_id);
    }
    payload
}

// ===================== timeline CRUD =====================

pub(super) fn add_track(
    state: State<'_, AppState>,
    name: Option<String>,
    parent_track_id: Option<String>,
    index: Option<usize>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::AddTrack);
    tl.add_track(name, parent_track_id, index);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

pub(super) fn remove_track(
    state: State<'_, AppState>,
    track_id: String,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::RemoveTrack);

    // 删除前：BFS 收集将被删除的轨道 ID 及其关联的 clip ID，用于后续清理全局缓存。
    let clip_ids_to_clean = {
        let mut to_remove = vec![track_id.clone()];
        let mut idx = 0;
        while idx < to_remove.len() {
            let cur = to_remove[idx].clone();
            for child in tl
                .tracks
                .iter()
                .filter(|t| t.parent_id.as_deref() == Some(cur.as_str()))
                .map(|t| t.id.clone())
            {
                to_remove.push(child);
            }
            idx += 1;
        }
        let remove_set: std::collections::HashSet<&str> =
            to_remove.iter().map(|s| s.as_str()).collect();
        tl.clips
            .iter()
            .filter(|c| remove_set.contains(c.track_id.as_str()))
            .map(|c| c.id.clone())
            .collect::<Vec<String>>()
    };

    tl.remove_track(&track_id);
    state.audio_engine.update_timeline(tl.clone());

    // 清理被删除 clip 的全局合成缓存和渲染状态，防止内存泄漏和旧数据残留。
    for clip_id in &clip_ids_to_clean {
        crate::synth_clip_cache::invalidate_clip_all_caches(clip_id);
    }

    // 将锁的获取移到循环外部，避免 O(N) 的锁争用开销
    if let Ok(mut mgr) = crate::clip_rendering_state::global_clip_rendering_state().lock() {
        for clip_id in &clip_ids_to_clean {
            mgr.remove_state(clip_id);
        }
    }

    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

pub(super) fn duplicate_track(
    state: State<'_, AppState>,
    track_id: String,
    parent_track_id: Option<String>,
    target_index: Option<usize>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::DuplicateTrack);
    // 以 targetIndex 是否存在作为“复制拖动”放置语义的开关：
    // - Some(index)：克隆子树移动到指定位置。注意 parentTrackId 为 null
    //   （serde 反序列化为 None）代表根层级，是完全合法的放置目标，
    //   绝不能作为回退到默认行为的条件——否则所有根级拖放都会退化成
    //   “紧贴源轨道克隆”。
    // - None：未提供位置（右键菜单“克隆轨道”），保持紧贴源轨道。
    let new_track_ids = match target_index {
        Some(index) => tl.duplicate_track_to(&track_id, parent_track_id, index),
        None => tl.duplicate_track(&track_id),
    };
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.created_track_ids = Some(new_track_ids);
    payload.project = Some(state.project_meta_payload());
    payload
}

pub(super) fn move_track(
    state: State<'_, AppState>,
    track_id: String,
    target_index: usize,
    parent_track_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::MoveTrack);
    tl.move_track(&track_id, target_index, parent_track_id);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

pub(super) fn set_track_state(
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
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditTrack);
    let algo = pitch_analysis_algo
        .as_deref()
        .map(crate::state::PitchAnalysisAlgo::from_id);
    tl.set_track_state(
        &track_id,
        muted,
        solo,
        volume,
        compose_enabled,
        algo,
        color,
        name,
    );
    // 算法 / Compose 变更会改写根曲线组装键（build_root_pitch_key 的输入），
    // 但引擎内的调度判定只覆盖"clip 参数变化"——per-clip 缓存全命中时不会有
    // 任何分析完成回调来重组根曲线。这里在锁释放后补一次调度：未收敛则当场
    // 重组，让本次编辑能立刻进入渲染；已收敛则是纯键比较，无副作用。
    let root_id = tl.resolve_root_track_id(&track_id);
    state.audio_engine.update_timeline(tl.clone());
    if let Some(gesture_id) = preview_gesture_id {
        // 与 UpdateTimeline 同一条 mpsc 队列：顺序保证“先换权威快照，再清试听帧”。
        state.audio_engine.clear_gain_preview(gesture_id);
    }
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if let Some(root_id) = root_id {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    payload
}

pub(super) fn select_track(
    state: State<'_, AppState>,
    track_id: String,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    tl.select_track(&track_id);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

pub(super) fn set_project_length(
    state: State<'_, AppState>,
    project_sec: f64,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditProjectLength);
    tl.set_project_length(project_sec);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

pub(super) fn add_clip(
    state: State<'_, AppState>,
    track_id: Option<String>,
    name: Option<String>,
    start_sec: Option<f64>,
    length_sec: Option<f64>,
    source_path: Option<String>,
) -> crate::models::TimelineStatePayload {
    // 导入声道策略判定：必须在取 timeline 锁之前完成（智能模式会解码音频）。
    // 无 source_path（空白 Clip）时判定直接返回 NoSource（不写档案）。
    let channel_decision = precompute_decision_for_source(source_path.as_deref());

    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::AddClip);
    let clip_id = tl.add_clip(track_id, name, start_sec, length_sec, source_path);
    tl.apply_channel_decision_to_clip(&clip_id, channel_decision);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

/// 锁外：为一个待导入的源路径算好声道落点。
///
/// 空路径一律 `NOOP`（无源 Take 不在折叠范围内）。
///
/// 交互式口径（`precompute_decision`）：容器解码预算收到
/// [`crate::stereo_detect::IMPORT_CONTAINER_BUDGET_SEC`]，长素材返回"待定"，
/// 由随后的后台扫描带完整预算补判。
fn precompute_decision_for_source(
    source_path: Option<&str>,
) -> crate::channel_policy::ChannelResolution {
    let Some(path) = source_path.map(str::trim).filter(|p| !p.is_empty()) else {
        return crate::channel_policy::ChannelResolution::NOOP;
    };
    let policy = crate::config::channel_import_policy();
    crate::channel_policy::precompute_decision(Some(Path::new(path)), None, None, &policy)
}

pub(super) fn create_clips_bulk(
    state: State<'_, AppState>,
    payload: crate::state::CreateClipsBulkPayload,
) -> crate::models::TimelineStatePayload {
    // 锁外：为"从零按 source_path 新建"的模板预判定声道策略（**按路径分组**）。
    //
    // 带 `source_clip_id` 的模板是**复制**语义：目标会克隆源 Clip 的 Take
    // （含用户显式设定的 channel_mode），必须原样保留，不能被策略改写。
    //
    // 【为什么必须是分组的】同一素材被多个模板引用时（批量新建的常见形态），
    // 逐条判定会把解码量按引用数放大；而这条路径用户正在等待进度，是最不该
    // 浪费解码的地方。
    let policy = crate::config::channel_import_policy();
    let requests: Vec<crate::channel_policy::ScanRequest<'_>> = payload
        .templates
        .iter()
        .map(|template| {
            let path = if template.source_clip_id.is_some() {
                // 复制语义：不参与判定（占位请求，下面用 `None` 落点跳过）。
                None
            } else {
                template.source_path.as_deref()
            };
            crate::channel_policy::ScanRequest {
                source_path: path.map(str::trim).filter(|p| !p.is_empty()).map(Path::new),
                source_channels: None,
                region: None,
            }
        })
        .collect();
    let grouped = crate::channel_policy::precompute_decisions_grouped(&requests, &policy);
    let decisions: Vec<Option<crate::channel_policy::ChannelResolution>> = payload
        .templates
        .iter()
        .zip(grouped)
        .map(|(template, resolution)| {
            if template.source_clip_id.is_some() {
                None
            } else {
                Some(resolution)
            }
        })
        .collect();

    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::AddClip);
    let created_clip_ids = tl.create_clips_bulk(&payload);
    for (clip_id, decision) in created_clip_ids.iter().zip(decisions) {
        if let Some(decision) = decision {
            tl.apply_channel_decision_to_clip(clip_id, decision);
        }
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut timeline_payload = state.timeline_payload(&tl);
    timeline_payload.created_clip_ids = Some(created_clip_ids);
    timeline_payload.project = Some(state.project_meta_payload());
    timeline_payload
}

pub(super) fn remove_clip(
    state: State<'_, AppState>,
    clip_id: String,
) -> crate::models::TimelineStatePayload {
    remove_clips(state, vec![clip_id])
}

pub(super) fn remove_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    for clip_id in &clip_ids {
        crate::formant_cache::cancel_formant_rebuild_generation(clip_id);
    }
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::RemoveClip);

    // 波纹编辑：删除前的被删除剪辑信息（用于计算平移量与轨道归属）。
    let (ripple_mode, ripple_link) = ripple_settings(&state);
    let mut affected_root_tracks: HashSet<String> = HashSet::new();
    let mut origin = f64::INFINITY;
    let mut old_right_edge = f64::NEG_INFINITY;
    let mut removed_tracks: HashSet<String> = HashSet::new();
    let mut found_any = false;

    for clip_id in &clip_ids {
        if let Some(clip) = tl.clips.iter().find(|c| c.id == *clip_id) {
            found_any = true;
            origin = origin.min(clip.start_sec);
            old_right_edge = old_right_edge.max(clip.start_sec + clip.length_sec);
            removed_tracks.insert(clip.track_id.clone());
            if let Some(root_id) = tl.resolve_root_track_id(&clip.track_id) {
                affected_root_tracks.insert(root_id);
            }
        }
    }

    let edited: Vec<&str> = clip_ids.iter().map(|s| s.as_str()).collect();
    tl.remove_clips(&clip_ids);

    // 波纹编辑：删除后“收拢”时间轴——后续剪辑左移（origin - old_right_edge）。
    if ripple_mode != crate::state::RippleMode::Off && found_any {
        let delta = origin - old_right_edge;
        let affected_tracks = match ripple_mode {
            crate::state::RippleMode::All => None,
            crate::state::RippleMode::Track => Some(removed_tracks),
            crate::state::RippleMode::Off => None,
        };
        let shifted = tl.ripple_shift_clips(
            &edited,
            affected_tracks.as_ref(),
            origin,
            delta,
            ripple_link,
        );
        for clip_id in shifted {
            if let Some(clip) = tl.clips.iter().find(|c| c.id == clip_id) {
                if let Some(root_id) = tl.resolve_root_track_id(&clip.track_id) {
                    affected_root_tracks.insert(root_id);
                }
            }
        }
    }

    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    for root_id in affected_root_tracks {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    payload
}

pub(super) fn move_clip(
    state: &AppState,
    clip_id: String,
    start_sec: f64,
    track_id: Option<String>,
    move_linked_params: Option<bool>,
) -> crate::models::TimelineStatePayload {
    move_clips(
        state,
        vec![crate::state::MoveClipPayload {
            clip_id,
            start_sec,
            track_id,
            ..Default::default()
        }],
        move_linked_params,
    )
}

pub(super) fn move_clips(
    state: &AppState,
    moves: Vec<crate::state::MoveClipPayload>,
    move_linked_params: Option<bool>,
) -> crate::models::TimelineStatePayload {
    // 【为什么缺省值取**当前设置**而不是 false】「锁定参数线」是用户偏好，不是每次
    // 命令的一次性意图。前端不再传这一维（它曾经是一个会漂移的偏好快照：多选拖动
    // 时被放在批次层、后端却按每条 move 去读，于是永远回落），由后端在此现读设置，
    // 与插件侧 `ParameterAtlas::anchor_is_locked` 同一个事实源。
    let move_linked_params =
        move_linked_params.unwrap_or_else(|| state.ui_settings_snapshot().lock_param_lines);
    let payload = {
        let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::MoveClip);

        // 波纹编辑：记录被编辑剪辑的移动前状态（起点 / 右边缘 / 原轨道）。
        let (ripple_mode, ripple_link) = ripple_settings(&state);
        let mut affected_root_tracks: HashSet<String> = HashSet::new();
        let before: HashMap<String, (String, f64, f64)> = moves
            .iter()
            .filter_map(|m| {
                tl.clips.iter().find(|c| c.id == m.clip_id).map(|c| {
                    (
                        c.id.clone(),
                        (c.track_id.clone(), c.start_sec, c.length_sec),
                    )
                })
            })
            .collect();

        // 移动前轨道所属 root（换轨时旧 root 也需要重分析音高）。
        for (track_id, _, _) in before.values() {
            if let Some(root_id) = tl.resolve_root_track_id(track_id) {
                affected_root_tracks.insert(root_id);
            }
        }

        tl.move_clips(&moves, move_linked_params);

        // 自动交叉淡化的目标值随**同一次 move** 提交：几何 + auto fade 是同一个
        // checkpoint。此前它靠几何提交之后的第二条 checkpoint:false 命令，那条路
        // 在时序/宿主撤销块上有三个洞（见 autoCrossfade.ts 的说明）。
        let auto_fade_updates: Vec<crate::state::BulkClipStatePatch> = moves
            .iter()
            .filter(|m| m.auto_fade_in_sec.is_some() || m.auto_fade_out_sec.is_some())
            .map(|m| crate::state::BulkClipStatePatch {
                clip_id: m.clip_id.clone(),
                patch: crate::state::ClipStatePatch {
                    auto_fade_in_sec: m.auto_fade_in_sec,
                    auto_fade_out_sec: m.auto_fade_out_sec,
                    ..Default::default()
                },
            })
            .collect();
        if !auto_fade_updates.is_empty() {
            tl.patch_clips_state(&auto_fade_updates);
        }

        // 波纹编辑：以“编辑区右边缘的变化量”平移后续剪辑。
        if ripple_mode != crate::state::RippleMode::Off && !before.is_empty() {
            let origin = before
                .values()
                .map(|(_, s, _)| *s)
                .fold(f64::INFINITY, f64::min);
            let old_right_edge = before
                .values()
                .map(|(_, s, l)| *s + *l)
                .fold(f64::NEG_INFINITY, f64::max);
            let new_right_edge = moves
                .iter()
                .filter_map(|m| {
                    tl.clips
                        .iter()
                        .find(|c| c.id == m.clip_id)
                        .map(|c| c.start_sec + c.length_sec)
                })
                .fold(f64::NEG_INFINITY, f64::max);
            let delta = new_right_edge - old_right_edge;

            let affected_tracks = match ripple_mode {
                crate::state::RippleMode::All => None,
                crate::state::RippleMode::Track => Some(
                    before
                        .values()
                        .map(|(t, _, _)| t.clone())
                        .collect::<HashSet<String>>(),
                ),
                crate::state::RippleMode::Off => None,
            };
            let edited: Vec<&str> = before.keys().map(|s| s.as_str()).collect();
            let shifted = tl.ripple_shift_clips(
                &edited,
                affected_tracks.as_ref(),
                origin,
                delta,
                ripple_link,
            );
            for clip_id in shifted {
                if let Some(clip) = tl.clips.iter().find(|c| c.id == clip_id) {
                    if let Some(root_id) = tl.resolve_root_track_id(&clip.track_id) {
                        affected_root_tracks.insert(root_id);
                    }
                }
            }
        }

        // 移动后的新 root 也应重分析。
        for m in &moves {
            if let Some(clip) = tl.clips.iter().find(|c| c.id == m.clip_id) {
                if let Some(root_id) = tl.resolve_root_track_id(&clip.track_id) {
                    affected_root_tracks.insert(root_id);
                }
            }
        }

        state.audio_engine.update_timeline(tl.clone());
        let mut payload = state.timeline_payload(&tl);
        payload.project = Some(state.project_meta_payload());
        drop(tl);

        for root_id in affected_root_tracks {
            crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
        }
        payload
    };
    payload
}

pub(super) fn get_clip_linked_params(
    state: State<'_, AppState>,
    clip_id: String,
) -> serde_json::Value {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    match tl.extract_clip_linked_params(&clip_id) {
        Some(linked_params) => serde_json::json!({
            "ok": true,
            "linkedParams": linked_params,
        }),
        None => serde_json::json!({
            "ok": false,
            "error": "clip_not_found",
        }),
    }
}

pub(super) fn apply_clip_linked_params(
    state: State<'_, AppState>,
    clip_id: String,
    linked_params: crate::state::LinkedParamCurvesPayload,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ApplyLinkedParams);
    tl.apply_linked_params_to_clip(&clip_id, &linked_params);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

#[allow(clippy::too_many_arguments)]
pub(super) fn set_clip_state(
    state: State<'_, AppState>,
    clip_id: String,
    name: Option<String>,
    start_sec: Option<f64>,
    length_sec: Option<f64>,
    // Take 级增益（take 属性面板）。与 `item_gain` 分开：REAPER 里它们是两个
    // 旋钮，合成一个数就再也分不回去（见 `ClipStatePatch::take_gain`）。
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
    // 淡变 S 轴：REAPER ≥7.81 的宿主专有轴。独立 App 没有这根轴（它用自己的曲率
    // 轴），前端在独立模式下也不会发送，这里只做透传以保持两端命令签名一致。
    fade_in_s: Option<f64>,
    fade_out_s: Option<f64>,
    // Item 级增益（时间轴旋钮；REAPER 的 D_VOL）。追加在末尾，见命令层说明。
    item_gain: Option<f32>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let previous_clip = tl.clips.iter().find(|clip| clip.id == clip_id).cloned();
    // checkpoint 默认为 true，但可以通过传递 false 来抑制 undo checkpoint
    // 这在 undo group 内进行多次操作时很有用
    let do_checkpoint = checkpoint.unwrap_or(true);
    if do_checkpoint {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditClip);
    }
    tl.patch_clip_state(
        &clip_id,
        crate::state::ClipStatePatch {
            name,
            start_sec,
            length_sec,
            take_gain,
            item_gain,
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
            // S 参数是 REAPER 7.81+ 的宿主轴；独立 App 用自己的曲率轴，不涉及它。
            fade_in_s,
            fade_out_s,
            auto_fade_in_sec,
            auto_fade_out_sec,
            color,
            formant_morph,
            // 单 Clip 的声道模式走 `set_clip_take_channel_mode`（可靶向具体
            // Take）；批量场景走 `set_clips_state_bulk` 的 patch 字段。
            channel_mode: None,
            // 宿主item编组字段仅用于插件桥；独立App保留原有编组语义，不发送宿主group ID。
            host_group_id: None,
        },
    );
    // 波纹编辑（自动跟进）：当起点/长度改变（右边缘位移）时，平移后续剪辑。
    let mut ripple_root_track_ids: HashSet<String> = HashSet::new();
    if start_sec.is_some() || length_sec.is_some() {
        let (ripple_mode, ripple_link) = ripple_settings(&state);
        if ripple_mode != crate::state::RippleMode::Off {
            if let Some(before_clip) = previous_clip.as_ref() {
                let old_end = before_clip.start_sec + before_clip.length_sec;
                if let Some(after) = tl.clips.iter().find(|c| c.id == clip_id) {
                    let new_end = after.start_sec + after.length_sec;
                    let delta = new_end - old_end;
                    if delta.abs() > 1e-9 {
                        let affected_tracks = match ripple_mode {
                            crate::state::RippleMode::All => None,
                            crate::state::RippleMode::Track => {
                                Some(HashSet::from([before_clip.track_id.clone()]))
                            }
                            crate::state::RippleMode::Off => None,
                        };
                        let shifted = tl.ripple_shift_clips(
                            &[clip_id.as_str()],
                            affected_tracks.as_ref(),
                            before_clip.start_sec,
                            delta,
                            ripple_link,
                        );
                        for shifted_id in shifted {
                            if let Some(clip) = tl.clips.iter().find(|c| c.id == shifted_id) {
                                if let Some(root_id) = tl.resolve_root_track_id(&clip.track_id) {
                                    ripple_root_track_ids.insert(root_id);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let next_clip = tl.clips.iter().find(|clip| clip.id == clip_id).cloned();
    let root_track_id = tl
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .map(|c| c.track_id.clone())
        .and_then(|tid| tl.resolve_root_track_id(&tid));
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);

    if let Some(root_id) = root_track_id {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    for root_id in ripple_root_track_ids {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    if let Some(next_clip) = next_clip {
        if clip_formant_rebuild_needs_refresh(previous_clip.as_ref(), &next_clip) {
            schedule_clip_formant_rebuild(&state, next_clip);
        }
    }
    payload
}

pub(super) fn set_clips_state_bulk(
    state: &AppState,
    updates: Vec<crate::state::BulkClipStatePatch>,
    checkpoint: Option<bool>,
    preview_gesture_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditClip);
    } else if !state.history_step_is_open() {
        // 【硬约束】checkpoint:false 的契约是「并入当前尚未封口的那一步」。没有
        // 这么一步时若照常写入，这次改动就永远无法撤销 —— 属于静默的数据丢失。
        // 拒绝而不是悄悄补一步：补一步会让调用方以为自己在合并，撤销边界却变了。
        return crate::commands::common::timeline_error_payload(
            "checkpoint:false without an open step",
        );
    }
    // 波纹编辑（自动跟进，防御性）：批量更新可能携带起点/长度（尺寸）变更时生效。
    // 前端当前的 set_clips_state_bulk 只传 gain/muted/fades，不会触发；该路径用于覆盖
    // 未来“多选尺寸调整”类调用。每个被改尺寸的剪辑按“右边缘位移”独立平移后续剪辑。
    let resized_before: Vec<(String, String, f64, f64)> = updates
        .iter()
        .filter(|u| u.patch.start_sec.is_some() || u.patch.length_sec.is_some())
        .filter_map(|u| {
            tl.clips.iter().find(|c| c.id == u.clip_id).map(|c| {
                (
                    u.clip_id.clone(),
                    c.track_id.clone(),
                    c.start_sec,
                    c.start_sec + c.length_sec,
                )
            })
        })
        .collect();

    tl.patch_clips_state(&updates);

    // 声道模式变更改变渲染输入语义（渲染哈希 / formant 键 / HNSEP 声道位），
    // 与 `set_clip_take_channel_mode` 同口径整体失效相关缓存，并重调度分析。
    // 其余字段（gain / fade / 位置…）不影响这些缓存，跳过以免无谓重算。
    for update in &updates {
        if update.patch.channel_mode.is_some() {
            invalidate_take_related_caches(&update.clip_id);
            maybe_schedule_formant_rebuild(state, &tl, &update.clip_id);
        }
    }

    let mut root_track_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    for update in &updates {
        if let Some(clip) = tl.clips.iter().find(|c| c.id == update.clip_id) {
            if let Some(root) = tl.resolve_root_track_id(&clip.track_id) {
                root_track_ids.insert(root);
            }
        }
    }

    let (ripple_mode, ripple_link) = ripple_settings(state);
    let mut ripple_roots: HashSet<String> = HashSet::new();
    if ripple_mode != crate::state::RippleMode::Off && !resized_before.is_empty() {
        // 区域化波纹：把被批量重设尺寸的剪辑视为一个“编辑区域”，以区域最左起点
        // 为原点、区域右缘净位移为平移量，一次平移后续剪辑；避免多个成员各自波纹
        // 时后置跟随剪辑被重复平移（与 move/delete 的“单次波纹”语义一致）。
        let origin = resized_before
            .iter()
            .map(|(_, _, s, _)| *s)
            .fold(f64::INFINITY, f64::min);
        let old_right_edge = resized_before
            .iter()
            .map(|(_, _, _, e)| *e)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut new_right_edge = old_right_edge;
        for (clip_id, _, _, _) in &resized_before {
            if let Some(after) = tl.clips.iter().find(|c| c.id == *clip_id) {
                new_right_edge = new_right_edge.max(after.start_sec + after.length_sec);
            }
        }
        let delta = new_right_edge - old_right_edge;
        if delta.abs() > 1e-9 {
            let edited: Vec<&str> = resized_before
                .iter()
                .map(|(id, _, _, _)| id.as_str())
                .collect();
            let affected_tracks = match ripple_mode {
                crate::state::RippleMode::All => None,
                crate::state::RippleMode::Track => Some(
                    resized_before
                        .iter()
                        .map(|(_, track_id, _, _)| track_id.clone())
                        .collect::<HashSet<String>>(),
                ),
                crate::state::RippleMode::Off => None,
            };
            let shifted = tl.ripple_shift_clips(
                &edited,
                affected_tracks.as_ref(),
                origin,
                delta,
                ripple_link,
            );
            for shifted_id in shifted {
                if let Some(clip) = tl.clips.iter().find(|c| c.id == shifted_id) {
                    if let Some(root) = tl.resolve_root_track_id(&clip.track_id) {
                        ripple_roots.insert(root);
                    }
                }
            }
        }
    }

    state.audio_engine.update_timeline(tl.clone());
    if let Some(gesture_id) = preview_gesture_id {
        state.audio_engine.clear_gain_preview(gesture_id);
    }
    // 作用域载荷：只回被改过的那几条。Slip 松手时的整份工程回包（含每条 clip
    // 的完整 MIDI 音符数组）要在 WebView 主线程上反序列化，工程越大停顿越久。
    let touched: Vec<String> = updates.iter().map(|u| u.clip_id.clone()).collect();
    let mut payload = state.timeline_payload_scoped(&tl, &touched);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    for root in &root_track_ids {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, root);
    }
    for root in ripple_roots {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
    }
    payload
}

pub(crate) fn invalidate_take_related_caches(clip_id: &str) {
    crate::synth_clip_cache::invalidate_clip_all_caches(clip_id);
    crate::formant_cache::invalidate_formant_cache_for_clip(clip_id);
    if let Ok(mut mgr) = crate::clip_rendering_state::global_clip_rendering_state().lock() {
        mgr.remove_state(clip_id);
    }
    // HNSEP 分离缓存按 clip_id+长度哈希，无法感知 Take 切换（等长 Take 会
    // 命中旧 Take 的 harmonic/noise stem）。Take 级操作低频，整体清空重建。
    crate::hnsep_onnx::clear_separation_cache();
}

/// take 命令的统一错误载荷（可附带真实缺失文件列表）。
fn take_error_payload(
    state: &AppState,
    message: impl Into<String>,
) -> crate::models::TimelineStatePayload {
    take_error_payload_with_missing(state, message, Vec::new())
}

fn take_error_payload_with_missing(
    state: &AppState,
    message: impl Into<String>,
    missing_files: Vec<String>,
) -> crate::models::TimelineStatePayload {
    let mut payload = crate::models::TimelineStatePayload {
        ok: false,
        tracks: vec![],
        clips: vec![],
        created_clip_ids: None,
        created_track_ids: None,
        selected_track_id: None,
        selected_clip_id: None,
        bpm: 120.0,
        playhead_sec: 0.0,
        project_sec: None,
        project: None,
        missing_files: {
            let mut files = vec![message.into()];
            files.extend(missing_files);
            Some(files)
        },
        disabled_group_ids: vec![],
        tempo_map: None,
        undo_depth: None,
        redo_depth: None,
        notes_markdown: None,
        param_selection_restore: None,
        // 合成载荷（错误/占位）：不带版本号，前端不会拿它去覆盖真实状态。
        revision: None,
        params_revision: None,
        scope_clip_ids: None,
    };
    payload.project = Some(state.project_meta_payload());
    payload
}

/// 若 clip 启用了 formant morph，则在其内容变化（如切换 Take）后调度后台
/// 预重建 —— 否则下一次 snapshot 构建会在渲染线程内同步执行整段 formant
/// 计算，表现为切 take 后首次播放卡顿。
pub(crate) fn maybe_schedule_formant_rebuild(
    state: &AppState,
    tl: &crate::state::TimelineState,
    clip_id: &str,
) {
    if let Some(clip) = tl.clips.iter().find(|c| c.id == clip_id) {
        if clip.formant_morph.as_ref().is_some_and(|f| f.enabled) && clip.source_path.is_some() {
            schedule_clip_formant_rebuild(state, clip.clone());
        }
    }
}

pub(super) fn set_clip_active_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 先校验、后 checkpoint：失败路径不留“空 undo 步”。
    {
        let Some(clip) = tl.clips.iter().find(|c| c.id == clip_id) else {
            drop(tl);
            return take_error_payload(&state, format!("clip not found: {clip_id}"));
        };
        if !clip.takes.iter().any(|t| t.id == take_id) {
            drop(tl);
            return take_error_payload(&state, format!("take not found: {take_id}"));
        }
    }
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakeSwitch);
    }
    let track_id = {
        let clip = tl
            .clips
            .iter_mut()
            .find(|c| c.id == clip_id)
            .expect("clip existence verified above");
        let track_id = clip.track_id.clone();
        let switch_result = clip.switch_active_take(&take_id);
        if let Err(err) = switch_result {
            drop(tl);
            return take_error_payload(&state, err);
        }
        track_id
    };
    let root_track_id = tl.resolve_root_track_id(&track_id);

    invalidate_take_related_caches(&clip_id);
    maybe_schedule_formant_rebuild(&state, &tl, &clip_id);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);

    if let Some(root_id) = root_track_id {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    payload
}

pub(super) fn cycle_clip_takes(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    direction: i32,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let target_ids: HashSet<&str> = clip_ids.iter().map(|s| s.as_str()).collect();
    let will_change = tl
        .clips
        .iter()
        .any(|c| target_ids.contains(c.id.as_str()) && c.takes.len() > 1);
    // 全部目标都是单 take 时为 no-op：不写 checkpoint、不刷引擎。
    if will_change && checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakeSwitch);
    }
    let mut changed: Vec<(String, String)> = Vec::new();
    for clip in &mut tl.clips {
        if !target_ids.contains(clip.id.as_str()) {
            continue;
        }
        if clip.cycle_active_take(direction) {
            changed.push((clip.id.clone(), clip.track_id.clone()));
        }
    }
    if changed.is_empty() {
        // 纯 no-op（选区全是单 take）：保持既有“静默无操作”语义，
        // 不写 checkpoint、不刷新引擎，返回当前状态即可。
        let mut payload = state.timeline_payload(&tl);
        payload.project = Some(state.project_meta_payload());
        drop(tl);
        return payload;
    }
    let mut roots: HashSet<String> = HashSet::new();
    for (_, track_id) in &changed {
        if let Some(root) = tl.resolve_root_track_id(track_id) {
            roots.insert(root);
        }
    }
    let changed_ids: Vec<String> = changed.into_iter().map(|(id, _)| id).collect();
    for clip_id in &changed_ids {
        invalidate_take_related_caches(clip_id);
        maybe_schedule_formant_rebuild(&state, &tl, clip_id);
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    for root in roots {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
    }
    payload
}

pub(super) fn pack_clips_into_takes(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakePack);
    }
    let created = tl.pack_clips_into_takes(&clip_ids);
    let Some(clip_id) = created else {
        drop(tl);
        return take_error_payload(&state, "pack clips into takes failed");
    };
    invalidate_take_related_caches(&clip_id);
    // 打包产生全新 clip id：为所在 root track 重新调度音高分析，
    // 并在启用 formant morph 时预重建缓存。
    let root_track_id = tl
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .map(|c| c.track_id.clone())
        .and_then(|t| tl.resolve_root_track_id(&t));
    maybe_schedule_formant_rebuild(&state, &tl, &clip_id);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.created_clip_ids = Some(vec![clip_id]);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if let Some(root) = root_track_id {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
    }
    payload
}

pub(super) fn explode_clip_takes(
    state: State<'_, AppState>,
    clip_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakeExplode);
    }
    let created = tl.explode_clip_takes(&clip_id);
    for id in &created {
        invalidate_take_related_caches(id);
        // 新 clip 继承了源 clip 的 formant_morph：内容已随 take 物化，
        // 预重建可避免首播在渲染线程内同步计算共振峰（一次性卡顿）。
        maybe_schedule_formant_rebuild(&state, &tl, id);
    }
    // 展开产生的每个新 clip 都需要各自的音高分析调度。
    let mut roots: HashSet<String> = HashSet::new();
    for id in &created {
        if let Some(clip) = tl.clips.iter().find(|c| c.id == *id) {
            if let Some(root) = tl.resolve_root_track_id(&clip.track_id) {
                roots.insert(root);
            }
        }
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    if !created.is_empty() {
        payload.created_clip_ids = Some(created);
    }
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    for root in roots {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
    }
    payload
}

pub(super) fn duplicate_clip_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 先校验再 checkpoint。
    {
        let Some(clip) = tl.clips.iter().find(|c| c.id == clip_id) else {
            drop(tl);
            return take_error_payload(&state, format!("clip not found: {clip_id}"));
        };
        if clip.take(&take_id).is_none() {
            drop(tl);
            return take_error_payload(&state, format!("take not found: {take_id}"));
        }
    }
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakeDuplicate);
    }
    if let Some(clip) = tl.clips.iter_mut().find(|c| c.id == clip_id) {
        let source = clip
            .take(&take_id)
            .cloned()
            .expect("take existence verified above");
        let mut copy = source;
        copy.id = crate::state::new_id("take");
        copy.name = if copy.name.trim().is_empty() {
            "Take Copy".to_string()
        } else {
            format!("{} Copy", copy.name)
        };
        clip.add_take(copy);
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

pub(super) fn remove_clip_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 先校验再 checkpoint；失败必须显式反馈而不是返回 ok:true 的空操作。
    let removing_active = match tl.clips.iter().find(|c| c.id == clip_id) {
        Some(clip) => {
            if clip.takes.len() <= 1 {
                drop(tl);
                return take_error_payload(&state, "cannot remove the last take");
            }
            if !clip.takes.iter().any(|t| t.id == take_id) {
                drop(tl);
                return take_error_payload(&state, format!("take not found: {take_id}"));
            }
            clip.active_take_id.as_deref() == Some(take_id.as_str())
        }
        None => {
            drop(tl);
            return take_error_payload(&state, format!("clip not found: {clip_id}"));
        }
    };
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakeRemove);
    }
    if let Some(clip) = tl.clips.iter_mut().find(|c| c.id == clip_id) {
        // 校验已通过，唯一可能失败的是并发竞争；失败只降级为 debug 日志。
        if let Err(error) = clip.remove_take(&take_id) {
            log::debug!("[timeline] remove_take({clip_id}, {take_id}) rejected: {error}");
        }
    }
    invalidate_take_related_caches(&clip_id);
    let root_track_id = tl
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .map(|c| c.track_id.clone())
        .and_then(|t| tl.resolve_root_track_id(&t));
    // 删除 active take 会切换到首个 take：内容实际变化，需要重调度分析；
    // 删除 inactive take 不改变可听内容，跳过以免无谓重算。
    let schedule_pitch = removing_active;
    if removing_active {
        maybe_schedule_formant_rebuild(&state, &tl, &clip_id);
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if schedule_pitch {
        if let Some(root) = root_track_id {
            crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
        }
    }
    payload
}

pub(super) fn rename_clip_take(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    name: String,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    {
        let Some(clip) = tl.clips.iter().find(|c| c.id == clip_id) else {
            drop(tl);
            return take_error_payload(&state, format!("clip not found: {clip_id}"));
        };
        if clip.take(&take_id).is_none() {
            drop(tl);
            return take_error_payload(&state, format!("take not found: {take_id}"));
        }
    }
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakeRename);
    }
    if let Some(clip) = tl.clips.iter_mut().find(|c| c.id == clip_id) {
        if let Err(error) = clip.rename_take(&take_id, &name) {
            log::debug!("[timeline] rename_take({clip_id}, {take_id}) rejected: {error}");
        }
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

/// 翻转**单个 Take** 的播放方向（倒放 ↔ 正放）。
///
/// 与 Clip 级“倒放”不同：这是针对单个 Take 的内容操作，不受
/// “同步编辑所有 Take”设置影响；方向翻转时按该 Take 的消费窗口换算
/// 源窗口/Loop 锚点（见 `flip_take_playback_direction`）。
pub(super) fn set_clip_take_reversed(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    reversed: bool,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 先校验、后 checkpoint：失败路径不留“空 undo 步”。
    {
        let Some(clip) = tl.clips.iter().find(|c| c.id == clip_id) else {
            drop(tl);
            return take_error_payload(&state, format!("clip not found: {clip_id}"));
        };
        if clip.take(&take_id).is_none() {
            drop(tl);
            return take_error_payload(&state, format!("take not found: {take_id}"));
        }
    }
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakeReverse);
    }
    let flipped_active = tl
        .set_clip_take_reversed(&clip_id, &take_id, reversed)
        .unwrap_or(false);
    invalidate_take_related_caches(&clip_id);
    let root_track_id = tl
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .map(|c| c.track_id.clone())
        .and_then(|t| tl.resolve_root_track_id(&t));
    // active take 的翻转改变可听内容，需要重调度分析；inactive take 的
    // 翻转不改变当前可听内容，跳过以免无谓重算（与 remove_clip_take 同模式）。
    if flipped_active {
        maybe_schedule_formant_rebuild(&state, &tl, &clip_id);
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if flipped_active {
        if let Some(root) = root_track_id {
            crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
        }
    }
    payload
}

pub(super) fn set_clip_take_channel_mode(
    state: State<'_, AppState>,
    clip_id: String,
    take_id: String,
    channel_mode: i32,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 先校验、后 checkpoint：失败路径不留“空 undo 步”。
    {
        let Some(clip) = tl.clips.iter().find(|c| c.id == clip_id) else {
            drop(tl);
            return take_error_payload(&state, format!("clip not found: {clip_id}"));
        };
        if clip.take(&take_id).is_none() {
            drop(tl);
            return take_error_payload(&state, format!("take not found: {take_id}"));
        }
    }
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakeChannelMode);
    }
    let active_changed = tl
        .set_clip_take_channel_mode(&clip_id, &take_id, channel_mode)
        .unwrap_or(false);
    // 模式改变渲染输入语义（渲染哈希/拉伸键/formant 键均含模式），
    // 与 reversed 同口径整体失效相关缓存。
    invalidate_take_related_caches(&clip_id);
    let root_track_id = tl
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .map(|c| c.track_id.clone())
        .and_then(|t| tl.resolve_root_track_id(&t));
    // active take 的模式改变条件化后的分析输入，需要重调度分析；
    // inactive take 不改变当前可听内容，跳过以免无谓重算。
    if active_changed {
        maybe_schedule_formant_rebuild(&state, &tl, &clip_id);
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if active_changed {
        if let Some(root) = root_track_id {
            crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
        }
    }
    payload
}

/// 扫描并（可选）把"假立体声"Take 折叠为单声道。
///
/// `clip_ids = None` 表示整个工程；`dry_run = true` 只报告不修改，供 UI
/// 先展示扫描结果再让用户确认。
///
/// 与后台扫描共用 `channel_scan` 的三阶段内核（持锁快照 → 锁外判定 → 持锁
/// 写回），差别只有三点：
/// - **连已定论的 Take 也重判**（用户显式要求重新扫描，而不是补漏）；
/// - **按检测语义执行**，不受导入策略 `off`/`alwaysMono` 影响
///   （见 `ChannelImportPolicy::for_explicit_scan`）—— 前者会让命令静默失效，
///   后者会无差别折叠真立体声；
/// - **留一个撤销步**（用户的显式操作要可撤销；后台迁移不留）。
///
/// 带着**可信**用户封印的 Take（用户显式选过声道模式并记录了选择）在
/// `collect_targets` 里被排除，重扫也不会覆盖用户的选择。
pub(super) fn scan_and_convert_fake_stereo(
    state: State<'_, AppState>,
    clip_ids: Option<Vec<String>>,
    dry_run: Option<bool>,
) -> crate::models::FakeStereoScanPayload {
    let dry_run = dry_run.unwrap_or(false);
    // 显式命令：沿用用户调好的窗口/容差/目标模式，但强制"检测"语义。
    let policy = crate::config::channel_import_policy().for_explicit_scan();

    // ── 阶段 1（短暂持锁）：取候选快照 ──
    let (targets, eligibility) = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        let filter: Option<std::collections::HashSet<String>> =
            clip_ids.as_ref().map(|ids| ids.iter().cloned().collect());
        // 显式命令：用户的声道模式选择不否决本次扫描（见 `collect_targets`）。
        let selection = crate::commands::channel_scan::collect_targets(
            &tl,
            filter.as_ref(),
            &policy,
            true,
            false,
        );
        (selection.targets, selection.eligibility)
    };

    // ── 阶段 2（锁外）：判定 + 收集报告 ──
    let planned = crate::commands::channel_scan::plan(targets, &policy, true);
    let scanned = planned.len();

    // 待重试的源文件（去重）：这些不是"无事可做"，而是"这次没读到"。
    let mut pending_files: Vec<String> = Vec::new();
    let mut entries: Vec<crate::models::FakeStereoScanEntry> = Vec::with_capacity(scanned);
    for item in &planned {
        if item.outcome.is_pending() {
            if let Some(path) = item.target.source_path.as_ref() {
                if !pending_files.iter().any(|existing| existing == path) {
                    pending_files.push(path.clone());
                }
            }
        }
        let detail = item
            .detail
            .filter(|detail| detail.verdict == crate::stereo_detect::ChannelVerdict::TrueStereo);
        entries.push(crate::models::FakeStereoScanEntry {
            clip_id: item.target.clip_id.clone(),
            take_id: item.target.take_id.clone(),
            name: item.target.name.clone(),
            verdict: item.outcome.as_str().to_string(),
            applied_mode: None,
            violating_ratio: detail.map(|detail| detail.violating_ratio()),
            max_abs_diff: detail.map(|detail| detail.max_abs_diff),
        });
    }
    let pending = planned
        .iter()
        .filter(|item| item.outcome.is_pending())
        .count();
    // `dry_run` 时为"将会被折叠"的数量；实际写回路径以阶段 3 的真实改动数为准。
    let will_convert = planned
        .iter()
        .filter(|item| item.resolution.changes_mode())
        .count();

    // 逐条回填 `applied_mode`：判定说"该折叠"不等于"这次改了"（Take 可能已是
    // 目标模式，写回是 no-op），报成"已应用"会误导扫描报告。
    let fill_applied = |entries: &mut [crate::models::FakeStereoScanEntry],
                        applied: &[(String, String, i32)]| {
        for (clip_id, take_id, mode) in applied {
            if let Some(entry) = entries
                .iter_mut()
                .find(|entry| entry.clip_id == *clip_id && entry.take_id == *take_id)
            {
                entry.applied_mode = Some(*mode);
            }
        }
    };
    let payload_of = |entries: Vec<crate::models::FakeStereoScanEntry>, converted: usize| {
        crate::models::FakeStereoScanPayload {
            ok: true,
            scanned,
            converted,
            pending,
            entries,
            pending_files: if pending_files.is_empty() {
                None
            } else {
                Some(pending_files.clone())
            },
            eligibility: crate::models::FakeStereoScanEligibility {
                project_clips: eligibility.project_clips,
                matched_clips: eligibility.matched_clips,
                takes_seen: eligibility.takes_seen,
                skipped_no_source: eligibility.skipped_no_source,
                skipped_user_seal: eligibility.skipped_user_seal,
                overrode_user_seal: eligibility.overrode_user_seal,
            },
        }
    };

    // `dry_run` 到此为止：只报告，不触碰时间轴（也不产生撤销步）。
    if dry_run {
        return payload_of(entries, will_convert);
    }

    // ── 阶段 3（短暂持锁）：一次性写回，整批一个撤销步 ──
    let stats = crate::commands::channel_scan::apply_planned(&state, &planned, None, true);
    let (converted_actual, applied) = match stats {
        Some(stats) => (stats.folded, stats.applied),
        None => (0, Vec::new()),
    };
    fill_applied(&mut entries, &applied);

    // active take 的模式改变条件化后的分析输入 → 重调度音高分析（锁外）。
    // 一次持锁同时算出"哪些是 active"与它们所属的根轨，避免逐条加锁。
    let root_tracks: std::collections::HashSet<String> = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        applied
            .iter()
            .filter_map(|(clip_id, take_id, _)| {
                let clip = tl.clips.iter().find(|c| c.id == *clip_id)?;
                if clip.active_take_id.as_deref() != Some(take_id.as_str()) {
                    return None;
                }
                tl.resolve_root_track_id(&clip.track_id)
            })
            .collect()
    };
    for root in &root_tracks {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, root);
    }

    log::info!(
        "[scan_fake_stereo] scanned={scanned} converted={converted_actual} pending={pending}"
    );

    payload_of(entries, converted_actual)
}

pub(super) fn add_clip_take_from_media(
    state: State<'_, AppState>,
    clip_id: String,
    source_path: String,
    name: Option<String>,
    checkpoint: Option<bool>,
) -> crate::models::TimelineStatePayload {
    // 文件探测在锁外完成（与 import_audio_item 同模式）：header 解码在慢盘 /
    // 网络盘上会阻塞全局 timeline 锁，卡住所有命令与 UI 轮询。
    let trimmed_path = source_path.trim().to_string();
    let info = if trimmed_path.is_empty() {
        None
    } else {
        crate::audio_utils::try_read_audio_header_only(Path::new(&trimmed_path))
    };

    // 导入声道策略判定：同样在锁外完成（智能模式会解码音频）。
    let channel_decision = crate::channel_policy::precompute_decision(
        Some(Path::new(&trimmed_path)),
        info.as_ref().map(|i| i.channels),
        None,
        &crate::config::channel_import_policy(),
    );

    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let Some(_) = tl.clips.iter().find(|c| c.id == clip_id) else {
        drop(tl);
        return take_error_payload(&state, format!("clip not found: {clip_id}"));
    };
    // 读不出 header（文件缺失/不支持）时不再静默加入“死 take”：
    // 走 missing_files 反馈并放弃本次添加。
    let Some(info) = info else {
        drop(tl);
        return take_error_payload(
            &state,
            format!("unreadable or unsupported media: {trimmed_path}"),
        );
    };
    if checkpoint.unwrap_or(true) {
        state.checkpoint_timeline(&tl, crate::state::HistoryOp::TakeAddMedia);
    }

    let duration_sec = info.duration_sec;
    let duration_frames = info.total_frames;
    let source_sample_rate = info.sample_rate;
    let file_name = Path::new(&trimmed_path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "Take".to_string());
    let mut take = crate::state::ClipTake {
        content_id: None,
        content_identity: None,
        id: crate::state::new_id("take"),
        name: name.filter(|n| !n.trim().is_empty()).unwrap_or(file_name),
        gain: 1.0,
        source_path: Some(trimmed_path),
        source_path_relative: None,
        duration_sec: Some(duration_sec),
        duration_frames: Some(duration_frames),
        source_sample_rate: Some(source_sample_rate),
        source_file_fingerprint: None,
        source_file_mtime: None,
        source_file_size: None,
        waveform_preview: Some(info.waveform_preview.clone()),
        pitch_range: Some(crate::models::PitchRange {
            min: -24.0,
            max: 24.0,
        }),
        source_start_sec: 0.0,
        source_end_sec: duration_sec,
        playback_rate: 1.0,
        reversed: false,
        loop_enabled: crate::config::loop_new_clips_default(),
        channel_mode: 0,
        source_channels: if info.channels > 0 {
            Some(info.channels)
        } else {
            None
        },
        channel_decision: None,
        midi_note_data: None,
        midi_fill_gaps: false,
        syllable_analysis: None,
        game_block_baseline: None,
        stretch_markers: Vec::new(),
        envelopes: None,

        midi_take: None,
    };
    crate::channel_policy::apply_resolution(&mut take, channel_decision);
    if let Some(clip) = tl.clips.iter_mut().find(|c| c.id == clip_id) {
        clip.add_take(take);
    }
    invalidate_take_related_caches(&clip_id);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

pub(super) fn import_media_files_as_takes(
    state: State<'_, AppState>,
    paths: Vec<String>,
    track_id: Option<String>,
    start_sec: Option<f64>,
) -> crate::models::TimelineStatePayload {
    // ── 阶段 1（锁外）：全部文件探测 / header 解码 ──
    // 这些 IO 在慢盘/网络盘上可能耗时数百毫秒以上，绝不能持有全局 timeline
    // 锁执行 —— 该锁是所有命令与 UI 轮询的串行点（同文件 import_audio_item
    // 已遵循此模式，本命令此前在锁内做整段多文件解码属于回归）。
    let mut takes = Vec::<crate::state::ClipTake>::new();
    let mut missing: Vec<String> = Vec::new();
    for path in paths {
        let trimmed = path.trim().to_string();
        if trimmed.is_empty() {
            continue;
        }
        let file_path = Path::new(&trimmed);
        if !file_path.exists() {
            missing.push(trimmed.clone());
            continue;
        }
        let Some(info) = crate::audio_utils::try_read_audio_header_only(file_path) else {
            missing.push(trimmed.clone());
            continue;
        };
        let file_name = file_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "Take".to_string());
        let take = crate::state::ClipTake {
            content_id: None,
            content_identity: None,
            id: crate::state::new_id("take"),
            name: file_name.clone(),
            gain: 1.0,
            source_path: Some(trimmed.clone()),
            source_path_relative: None,
            duration_sec: Some(info.duration_sec),
            duration_frames: Some(info.total_frames),
            source_sample_rate: Some(info.sample_rate),
            source_file_fingerprint: None,
            source_file_mtime: None,
            source_file_size: None,
            waveform_preview: None,
            pitch_range: Some(crate::models::PitchRange {
                min: -24.0,
                max: 24.0,
            }),
            source_start_sec: 0.0,
            source_end_sec: info.duration_sec,
            playback_rate: 1.0,
            reversed: false,
            loop_enabled: crate::config::loop_new_clips_default(),
            channel_mode: 0,
            source_channels: if info.channels > 0 {
                Some(info.channels)
            } else {
                None
            },
            channel_decision: None,
            midi_note_data: None,
            midi_fill_gaps: false,
            syllable_analysis: None,
            game_block_baseline: None,
            stretch_markers: Vec::new(),
            envelopes: None,

            midi_take: None,
        };
        // 声道判定不在本循环里逐条做：同一文件被多次拖入时那会把解码量按引用
        // 数放大，而这条路径用户正在等进度。改为下面的**分组一次性判定**。
        takes.push(take);
    }

    // ── 阶段 1b（锁外，按路径分组）：一次性算出所有 take 的声道落点 ──
    // 与上面的 header 探测同理必须在锁外；分组让同一路径只解码一次。
    if !takes.is_empty() {
        let policy = crate::config::channel_import_policy();
        let requests: Vec<crate::channel_policy::ScanRequest<'_>> = takes
            .iter()
            .map(|take| crate::channel_policy::ScanRequest {
                source_path: take.source_path.as_deref().map(Path::new),
                source_channels: take.source_channels,
                region: None,
            })
            .collect();
        let decisions = crate::channel_policy::precompute_decisions_grouped(&requests, &policy);
        for (take, decision) in takes.iter_mut().zip(decisions) {
            crate::channel_policy::apply_resolution(take, decision);
        }
    }

    if takes.is_empty() {
        return take_error_payload_with_missing(
            &state,
            "no readable media file for takes".to_string(),
            missing,
        );
    }

    // ── 阶段 2（短暂持锁）：装配 ──
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());

    // checkpoint 在任何变更（含可能的新建轨道）之前：撤销应把本次导入
    // 产生的一切（clip + 自动新建的 track）一并回退。
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMedia);

    let target_track_id = track_id
        .filter(|id| tl.tracks.iter().any(|t| t.id == *id))
        .or_else(|| tl.selected_track_id.clone())
        .or_else(|| tl.tracks.first().map(|t| t.id.clone()))
        .unwrap_or_else(|| tl.add_track(Some("Track".to_string()), None, None));
    // 新导入的 take 需要音高分析（与其它导入路径一致），锁外调度；
    // target_track_id 随后移入 Clip，先解析根轨道。
    let root_for_pitch = tl.resolve_root_track_id(&target_track_id);
    let start = start_sec.unwrap_or(tl.playhead_sec).max(0.0);

    let length = takes
        .iter()
        .filter_map(|t| t.duration_sec)
        .fold(0.0f64, f64::max)
        .max(0.01);
    let active_take_id = Some(takes[0].id.clone());
    let clip_name = takes[0].name.clone();
    let clip_id = crate::state::new_id("clip");
    let mut clip = crate::state::Clip {
        content_id: None,
        content_identity: None,
        loop_period_sec: None,
        id: clip_id.clone(),
        takes,
        active_take_id,
        group_id: None,
        track_id: target_track_id,
        name: clip_name,
        start_sec: start,
        length_sec: length,
        color: "#4fc3f7".to_string(),
        source_path: None,
        source_path_relative: None,
        duration_sec: None,
        duration_frames: None,
        source_sample_rate: None,
        source_file_mtime: None,
        source_file_size: None,
        source_file_fingerprint: None,
        waveform_preview: None,
        pitch_range: None,
        gain: 1.0,
        clip_gain: 1.0,
        muted: false,
        source_start_sec: 0.0,
        source_end_sec: length,
        playback_rate: 1.0,
        clip_playback_rate: 1.0,
        reversed: false,
        channel_mode: 0,
        source_channels: None,
        loop_enabled: crate::config::loop_new_clips_default(),
        snap_offset_sec: 0.0,
        fade_in_sec: 0.0,
        fade_out_sec: 0.0,
        fade_in_shape: 1.0,
        fade_out_shape: 1.0,
        fade_in_dir: 0.0,
        fade_out_dir: 0.0,
        fade_in_s: 0.0,
        fade_out_s: 0.0,
        fade_in_curve: String::new(),
        fade_out_curve: String::new(),
        auto_fade_in_sec: 0.0,
        auto_fade_out_sec: 0.0,
        extra_curves: None,
        extra_params: None,
        formant_morph: None,
        midi_note_data: None,
        midi_fill_gaps: false,

        midi_take: None,
    };
    clip.normalize_takes();
    crate::state::TimelineState::populate_clip_file_metadata(&mut clip);
    tl.clips.push(clip);
    tl.ensure_project_end_sec(start + length);
    tl.selected_clip_id = Some(clip_id.clone());
    tl.playhead_sec = start;
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload.missing_files = if missing.is_empty() {
        None
    } else {
        Some(missing)
    };
    drop(tl);
    if let Some(root) = root_for_pitch {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
    }
    payload
}

pub(super) fn duplicate_clips_bulk(
    state: State<'_, AppState>,
    payload: crate::state::DuplicateClipsBulkPayload,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::DuplicateClips);
    let created_clip_ids = tl.duplicate_clips_bulk(&payload);
    state.audio_engine.update_timeline(tl.clone());
    let mut timeline_payload = state.timeline_payload(&tl);
    timeline_payload.created_clip_ids = Some(created_clip_ids);
    timeline_payload.project = Some(state.project_meta_payload());
    timeline_payload
}

pub(super) fn replace_clip_source(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    new_source_path: String,
    replace_same_source: Option<bool>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ReplaceClipSource);

    // 收集被替换 clip 的旧源路径
    let old_paths: Vec<String> = tl
        .clips
        .iter()
        .filter(|c| clip_ids.contains(&c.id) && c.source_path.is_some())
        .map(|c| c.source_path.clone().unwrap())
        .collect();

    // ★ 关键：先发送缓存失效命令到引擎，再发送 update_timeline。
    // 引擎按 FIFO 顺序处理，确保 build_snapshot 之前解码/拉伸缓存已被清空，
    // 避免 snapshot 中使用旧文件的解码数据。
    state.audio_engine.evict_source_path(&new_source_path);
    for old_path in &old_paths {
        if old_path != &new_source_path {
            state.audio_engine.evict_source_path(old_path);
        }
    }

    tl.replace_clip_sources(
        &clip_ids,
        &new_source_path,
        replace_same_source.unwrap_or(false),
    );
    state.audio_engine.update_timeline(tl.clone());

    // 使波形峰值内存缓存失效：新路径和所有旧路径都需要清理
    state.invalidate_waveform_cache_for_path(&new_source_path);
    for old_path in &old_paths {
        if old_path != &new_source_path {
            state.invalidate_waveform_cache_for_path(old_path);
        }
    }

    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    // 重链后的 Take 判定档案已在 `replace_clip_sources` 里作废（旧结论属于旧
    // 文件、旧声道数）。**必须在锁释放之后**才请求扫描：判定要解码音频，而
    // 该锁是所有命令与 UI 轮询的串行点。
    drop(tl);
    if let Some(handle) = state.app_handle.get() {
        crate::commands::channel_scan::request_channel_scan(handle);
    }
    payload
}

/// 检查所有已导入的媒体源文件是否被外部修改或删除。
/// 前端在窗口重新获得焦点时调用此命令，以便提示用户做出相应处理。
///
/// 两段式：锁内仅克隆待检查的元数据清单，存在性/元数据/指纹的磁盘 IO
/// 全部放在锁外 —— 网络盘或冷缓存上这些 IO 可能极慢，不能占着全局
/// timeline 锁。
pub(super) fn check_source_files_changed(
    state: State<'_, AppState>,
) -> crate::models::CheckSourceFilesChangedPayload {
    let items = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        tl.source_file_check_list()
    };
    crate::state::TimelineState::evaluate_source_file_changes(&items)
}

const MAX_SOURCE_MATCH_CANDIDATES_PER_CLIP: usize = 200;

/// 取路径的小写扩展名（不含点）。
fn path_extension_key(path: &Path) -> Option<String> {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.to_ascii_lowercase())
}

fn collect_source_file_match_candidates(
    dir: &Path,
    targets_by_name: &HashMap<std::ffi::OsString, Vec<(String, Option<u64>)>>,
    targets_by_extension: &HashMap<String, Vec<(String, Option<u64>)>>,
    mode: crate::models::SearchSourceFileMode,
    out: &mut HashMap<String, Vec<crate::models::SourceFileMatchCandidatePayload>>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if file_type.is_dir() {
            collect_source_file_match_candidates(
                &path,
                targets_by_name,
                targets_by_extension,
                mode,
                out,
            );
            continue;
        }
        if !file_type.is_file() {
            continue;
        }

        let expected_targets = match mode {
            crate::models::SearchSourceFileMode::ByFileName => {
                let Some(file_name) = path.file_name() else {
                    continue;
                };
                let Some(targets) = targets_by_name.get(file_name) else {
                    continue;
                };
                targets
            }
            crate::models::SearchSourceFileMode::ByExtensionHash => {
                let Some(ext) = path_extension_key(&path) else {
                    continue;
                };
                let Some(targets) = targets_by_extension.get(&ext) else {
                    continue;
                };
                targets
            }
        };

        // 同一文件只计算一次指纹；哈希逻辑与“重新捕获缺失媒体”检测完全一致。
        let actual_fingerprint = crate::audio_utils::compute_file_fingerprint(&path);
        let candidate_path = path.display().to_string();

        for (clip_id, expected_fingerprint) in expected_targets {
            let candidates = out.entry(clip_id.clone()).or_default();

            match mode {
                crate::models::SearchSourceFileMode::ByFileName => {
                    if candidates.len() >= MAX_SOURCE_MATCH_CANDIDATES_PER_CLIP {
                        continue;
                    }
                    let exact_hash = match (expected_fingerprint, actual_fingerprint) {
                        (Some(expected), Some(actual)) => *expected == actual,
                        _ => false,
                    };
                    candidates.push(crate::models::SourceFileMatchCandidatePayload {
                        path: candidate_path.clone(),
                        exact_hash,
                    });
                }
                crate::models::SearchSourceFileMode::ByExtensionHash => {
                    // 扩展名 + 哈希模式只展示内容指纹完全一致的候选。
                    let exact_hash = match (expected_fingerprint, actual_fingerprint) {
                        (Some(expected), Some(actual)) => *expected == actual,
                        _ => false,
                    };
                    if !exact_hash {
                        continue;
                    }
                    if candidates.len() >= MAX_SOURCE_MATCH_CANDIDATES_PER_CLIP {
                        continue;
                    }
                    candidates.push(crate::models::SourceFileMatchCandidatePayload {
                        path: candidate_path.clone(),
                        exact_hash: true,
                    });
                }
            }
        }
    }
}

/// 在指定文件夹及其子文件夹中搜索候选源文件。
///
/// - `ByFileName`：按源文件的完整文件名精确匹配每个候选文件，并使用与
///   “重新捕获缺失媒体”检测完全相同的 `compute_file_fingerprint` 逻辑计算
///   指纹；哈希完全一致的候选会标为 `exact_hash = true` 且排在前面。
/// - `ByExtensionHash`：遍历文件夹中所有扩展名与源文件一致的候选文件，逐个
///   计算内容指纹，只把指纹与 clip 记录的源文件指纹完全一致的候选展示出来
///   （可能较慢，适合文件被改名但内容未变的情形）。
///
/// 文件夹遍历和指纹计算放在 blocking task 中执行，避免阻塞前端 IPC 线程。
pub(super) async fn search_source_file_replacements(
    state: State<'_, AppState>,
    folder_path: String,
    clip_ids: Vec<String>,
    search_mode: crate::models::SearchSourceFileMode,
) -> Result<crate::models::SearchSourceFileMatchesPayload, String> {
    let mut targets_by_name: HashMap<std::ffi::OsString, Vec<(String, Option<u64>)>>;
    let mut targets_by_extension: HashMap<String, Vec<(String, Option<u64>)>>;
    {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        targets_by_name = HashMap::new();
        targets_by_extension = HashMap::new();
        for clip_id in clip_ids {
            let Some(clip) = tl.clips.iter().find(|clip| clip.id == clip_id) else {
                continue;
            };
            let Some(source_path) = clip
                .source_path
                .as_deref()
                .map(str::trim)
                .filter(|path| !path.is_empty())
            else {
                continue;
            };
            let source_path = Path::new(source_path);
            if let Some(file_name) = source_path.file_name() {
                targets_by_name
                    .entry(file_name.to_os_string())
                    .or_default()
                    .push((clip_id.clone(), clip.source_file_fingerprint));
            }
            if let Some(ext) = path_extension_key(source_path) {
                targets_by_extension
                    .entry(ext)
                    .or_default()
                    .push((clip_id.clone(), clip.source_file_fingerprint));
            }
        }
    }

    let folder_path = folder_path.trim().to_string();
    tauri::async_runtime::spawn_blocking(move || {
        let mut matches: HashMap<String, Vec<crate::models::SourceFileMatchCandidatePayload>> =
            targets_by_name
                .values()
                .flatten()
                .chain(targets_by_extension.values().flatten())
                .map(|(clip_id, _)| (clip_id.clone(), Vec::new()))
                .collect();
        let root = Path::new(&folder_path);
        if root.is_dir() {
            collect_source_file_match_candidates(
                root,
                &targets_by_name,
                &targets_by_extension,
                search_mode,
                &mut matches,
            );
        }
        for candidates in matches.values_mut() {
            candidates.sort_by(|left, right| {
                right
                    .exact_hash
                    .cmp(&left.exact_hash)
                    .then_with(|| left.path.cmp(&right.path))
            });
        }
        crate::models::SearchSourceFileMatchesPayload { matches }
    })
    .await
    .map_err(|error| format!("Failed to join source match search task: {error}"))
}

pub(super) fn split_clip(
    state: State<'_, AppState>,
    clip_id: String,
    split_sec: f64,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 【先判后打点】在片段边界（或片段外）分割**不改变任何字节**：
    // 旧实现先 `checkpoint_timeline` 再调用 `split_clip`，后者返回 None，
    // 于是每按一次「分割」就往撤销栈里塞一个空步 —— 用户按了五次就得多按
    // 五次撤销才能回到真正的上一步，这正是「撤销几乎不可用」的一半来源。
    // 判据只有一份：`TimelineState::can_split_at`（与前端 `splitTargets.ts`
    // 共用同一个 1e-6 边沿约定）。
    if !tl.can_split_at(&clip_id, split_sec) {
        let mut payload = state.timeline_payload(&tl);
        payload.project = Some(state.project_meta_payload());
        return payload;
    }
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::SplitClip);
    let root_track_id = tl
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .map(|c| c.track_id.clone())
        .and_then(|tid| tl.resolve_root_track_id(&tid));
    let options = split_transition_options(&state);
    // DAW 惯例：分割后选中右段（左段继承原 clip id，右段为新建 clip）。
    // 单选权威在后端这里更新；多选的精确调整由前端 fulfilled 完成。
    let right_id = tl.split_clip_with_transition(&clip_id, split_sec, &options);
    if let Some(right_id) = &right_id {
        tl.selected_clip_id = Some(right_id.clone());
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    if let Some(right_id) = &right_id {
        payload.created_clip_ids = Some(vec![right_id.clone()]);
    }
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if let Some(root_id) = root_track_id {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    payload
}

pub(super) fn split_clips_at(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    split_sec: f64,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 【先判后打点】同 `split_clip`：全部目标都切不动时直接返回当前快照，
    // 不产生撤销步。多选分割里只要**有一个**能切，就正常打点。
    let eligible: Vec<String> = clip_ids
        .iter()
        .filter(|cid| tl.can_split_at(cid, split_sec))
        .cloned()
        .collect();
    if eligible.is_empty() {
        let mut payload = state.timeline_payload(&tl);
        payload.project = Some(state.project_meta_payload());
        return payload;
    }
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::SplitClip);
    let root_ids: Vec<String> = eligible
        .iter()
        .filter_map(|cid| tl.clips.iter().find(|c| c.id == *cid))
        .map(|c| c.track_id.clone())
        .filter_map(|tid| tl.resolve_root_track_id(&tid))
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    let options = split_transition_options(&state);
    let before_ids: HashSet<String> = tl.clips.iter().map(|c| c.id.clone()).collect();
    tl.split_clips_at_with_transition(&eligible, split_sec, &options);
    // 新建的右段按创建顺序收集（分割按输入顺序处理，故与输入顺序一致）。
    let right_ids: Vec<String> = tl
        .clips
        .iter()
        .map(|c| c.id.clone())
        .filter(|id| !before_ids.contains(id))
        .collect();
    if let Some(first_right) = right_ids.first() {
        // DAW 惯例：分割后选中右段。多选的精确调整由前端 fulfilled 完成。
        tl.selected_clip_id = Some(first_right.clone());
    }
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    if !right_ids.is_empty() {
        payload.created_clip_ids = Some(right_ids);
    }
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    for root_id in root_ids {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    payload
}

/// 关闭间隙（Close Gaps）：把 `track_id` 轨道上 `from_sec`（右键点击位置）
/// 之后的所有 Clip 左移闭合相互间隙。
///
/// 与涟漪编辑共用 `move_clips` 搬运原语；参数线是否随 Clip 平移读取全局
/// “锁定参数线”设置（`ripple_settings`，与拖拽移动的 `moveLinkedParams`
/// 语义一致）。位移完全在后端计算，前端只传轨道 + 时间，保证原子性。
pub(super) fn close_track_gaps(
    state: State<'_, AppState>,
    track_id: String,
    from_sec: f64,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let moves = tl.close_track_gaps_moves(&track_id, from_sec);
    if moves.is_empty() {
        // 无需移动：不打撤销检查点，直接返回当前快照。
        let mut payload = state.timeline_payload(&tl);
        payload.project = Some(state.project_meta_payload());
        return payload;
    }
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::CloseGaps);
    let (_, link) = ripple_settings(&state);
    tl.move_clips(&moves, link);
    let root_id = tl.resolve_root_track_id(&track_id);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if let Some(root_id) = root_id {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    payload
}

/// 读取波纹编辑（自动跟进）模式与“参数线是否随剪辑一起平移”的设置。
///
/// 返回 `(模式, 是否平移参数线)`。参数线跟随开关读取全局“锁定参数线”
/// 设置，与前端拖拽移动时传入的 `moveLinkedParams` 语义保持一致。
///
/// 走 AppState 的进程内缓存：本函数在持有 timeline 锁的每个拖拽 tick 里
/// 被调用，直接读盘会在全局锁内做慢 IO。
fn ripple_settings(state: &AppState) -> (crate::state::RippleMode, bool) {
    let settings = state.ui_settings_snapshot();
    // 开关与方向是两根轴：关闭时无论方向是什么都折算成 Off。`ripple_enabled` 在
    // normalize 之后总是 `Some`，`unwrap_or(false)` 只是给"未规范化"的调用路径兜底
    // （宁可波纹不生效，也不要在配置半读成功时意外推动整轨）。
    let mode = if settings.ripple_enabled.unwrap_or(false) {
        crate::state::RippleMode::from_persisted(&settings.ripple_mode)
    } else {
        crate::state::RippleMode::Off
    };
    (mode, settings.lock_param_lines)
}

fn split_transition_options(state: &State<'_, AppState>) -> SplitTransitionOptions {
    let settings = state.ui_settings_snapshot();

    let mode = if settings.split_transition_mode == "overlap" {
        SplitTransitionMode::ExtendOverlap
    } else {
        SplitTransitionMode::FadeOnly
    };

    SplitTransitionOptions {
        enabled: settings.split_transition_enabled,
        mode,
        duration_unit: if settings.split_transition_duration_unit == "percent" {
            SplitTransitionDurationUnit::Percent
        } else {
            SplitTransitionDurationUnit::Seconds
        },
        duration_sec: settings.split_transition_duration_sec,
        duration_percent: settings.split_transition_duration_percent,
        // "keep"（默认）= 分割后保留原 Clip 的淡化曲线类型，不修改；
        // 其余为新版 REAPER 预设 id（normalize 已迁移旧命名曲线）。
        curve: if settings.split_transition_curve == "keep" {
            None
        } else {
            Some(settings.split_transition_curve.clone())
        },
        overlap_fades: settings.auto_crossfade
            || settings.split_transition_overlap_crossfade == "always",
    }
}

pub(super) fn glue_clips(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 【先判后打点】不足两片时 `glue_clips` 什么都不做，而打点已经发生 ——
    // 空操作在历史里留一步，撤销要按两次才退到真正的上一步。
    let glueable = {
        let live = clip_ids
            .iter()
            .filter(|id| tl.clips.iter().any(|c| c.id == **id))
            .count();
        live >= 2
    };
    if !glueable {
        let mut payload = state.timeline_payload(&tl);
        payload.project = Some(state.project_meta_payload());
        return payload;
    }
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::GlueClip);
    // Collect root track IDs before gluing
    let root_ids: Vec<String> = clip_ids
        .iter()
        .filter_map(|clip_id| {
            tl.clips
                .iter()
                .find(|c| c.id == *clip_id)
                .map(|c| c.track_id.clone())
                .and_then(|tid| tl.resolve_root_track_id(&tid))
        })
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    // 已知债务：glue_clips / convert_clips_to_pitch_reference 内部做整段
    // 离线混音 / 音高分析，当前在全局 timeline 锁内执行 —— 长选区会阻塞
    // 所有命令与 UI 轮询数秒。改进方向与 import_media_files_as_takes 的
    // 两阶段模式一致（锁内克隆子时间线 → 锁外渲染 → 短锁写回），属
    // 结构性重构，未随本次 take 层加固一并处理。
    tl.glue_clips(&clip_ids);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    for root_id in root_ids {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    payload
}

pub(super) fn convert_clips_to_pitch_reference(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::PitchReference);
    // 收集 root track IDs 用于后续 pitch 分析调度
    let root_ids: Vec<String> = clip_ids
        .iter()
        .filter_map(|clip_id| {
            tl.clips
                .iter()
                .find(|c| c.id == *clip_id)
                .map(|c| c.track_id.clone())
                .and_then(|tid| tl.resolve_root_track_id(&tid))
        })
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    tl.convert_clips_to_pitch_reference(&clip_ids);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    for root_id in root_ids {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    payload
}

pub(super) fn update_pitch_reference(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::PitchReference);
    // 收集 root track IDs 用于后续 pitch 分析调度
    let root_ids: Vec<String> = clip_ids
        .iter()
        .filter_map(|clip_id| {
            tl.clips
                .iter()
                .find(|c| c.id == *clip_id)
                .map(|c| c.track_id.clone())
                .and_then(|tid| tl.resolve_root_track_id(&tid))
        })
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .collect();
    tl.update_pitch_reference_from_track_params(&clip_ids);
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    for root_id in root_ids {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root_id);
    }
    payload
}

pub(super) fn select_clip(
    state: State<'_, AppState>,
    clip_id: Option<String>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    tl.select_clip(clip_id);
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

pub(super) fn get_track_summary(
    state: State<'_, AppState>,
    track_id: Option<String>,
) -> serde_json::Value {
    // Minimal placeholder summary; waveform is empty until audio pipeline is migrated.
    let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let tid = track_id
        .or_else(|| tl.selected_track_id.clone())
        .or_else(|| tl.tracks.first().map(|t| t.id.clone()))
        .unwrap_or_default();

    let clip_count = tl.clips.iter().filter(|c| c.track_id == tid).count();

    serde_json::json!({
        "ok": true,
        "track_id": tid,
        "clip_count": clip_count,
        "waveform_preview": [],
        "pitch_range": {"min": -24, "max": 24}
    })
}

/// 设置工程 Tempo Map（None = 清除）。
///
/// 前端是 Tempo Map 的唯一编辑入口；本命令：
/// - 校验并规范化变化点（排序、钳制、确保 0 位置点）；
/// - 幂等：载荷规范化后与当前 Tempo Map 完全一致时不产生撤销快照、
///   不更新引擎、不失效缓存、不触发后台预渲染；
/// - 同步工程基准 BPM / 每小节拍数（与 0 位置点一致）；
/// - 实际生效音阶发生变化时失效渲染缓存并触发后台预渲染
///   （子轨道“度数差”等依赖音阶的渲染需要重建）；Tempo / 拍号变化
///   或创建/清除仅含工程基准初始点的 Tempo Map 不会触发重渲染。
pub(super) fn set_timeline_tempo_map(
    state: State<'_, AppState>,
    tempo_map: Option<Vec<crate::models::TempoPointPayload>>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let had_map = tl.tempo_map.is_some();

    // 比较“实际生效音阶”签名（仅音阶变化才需要失效渲染缓存；
    // 创建/清除仅含工程基准初始点的 Tempo Map 不会触发重新渲染）。
    let scale_signature_before = tl.render_scale_signature();

    // 先在候选副本上应用载荷与规范化，便于与当前状态做幂等比较
    // （此时不产生撤销快照、不修改真实状态）。
    let mut incoming = tl.clone();
    incoming.tempo_map = tempo_map.map(|points| {
        points
            .into_iter()
            .map(|p| crate::state::TempoPointData {
                id: p.id,
                position_sec: p.position_sec,
                bpm: p.bpm,
                numerator: p.numerator,
                denominator: p.denominator,
                scale: p.scale.map(|s| crate::state::TempoScaleData {
                    key: s.key,
                    name: s.name,
                    notes: s.notes,
                }),
            })
            .collect()
    });
    incoming.normalize_tempo_map();

    // 首次创建 Tempo Map：初始点即工程基准记录，音阶为空时物化为工程音阶。
    if !had_map {
        if let Some(points) = incoming.tempo_map.as_mut() {
            if let Some(first) = points.first_mut() {
                if first.scale.is_none() {
                    let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
                    first.scale = Some(crate::state::tempo_scale_data_from_project(&p));
                }
            }
        }
    }

    // ★ 幂等提交：内容与当前完全一致时不产生撤销快照。
    // 典型场景：内联编辑/对话框确认时内容未修改 —— 若每次都无条件
    // checkpoint，一次编辑会产生两个撤销步，用户需要按两次撤销。
    if incoming.tempo_map == tl.tempo_map {
        let mut payload = state.timeline_payload(&tl);
        payload.project = Some(state.project_meta_payload());
        return payload;
    }

    state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditTempo);
    *tl = incoming;

    // 同步工程基准 BPM / 拍号 / 音阶（与 0 位置点一致，初始点即工程基准记录）。
    // 音阶同步回写会更新 tl.project_scale_notes，因此引擎快照必须在其后获取。
    {
        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        state.sync_project_record_from_tempo_map(&mut tl, &mut p);
    }

    let scale_signature_after = tl.render_scale_signature();

    state.audio_engine.update_timeline(tl.clone());

    let scale_changed = scale_signature_before != scale_signature_after;
    if scale_changed {
        for clip in &tl.clips {
            crate::synth_clip_cache::invalidate_clip_all_caches(&clip.id);
        }
    }

    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());

    // ★ 触发后台预渲染前必须先释放时间线锁：
    // `request_background_render` → `start_background_render` 内部会再次锁定
    // `state.timeline`（克隆时间线以收集待渲染 clip）。std Mutex 不可重入，
    // 若此处仍持有 `tl`，命令线程会在自己的锁上自我死锁，整个应用
    // “未响应”（后台预渲染开启时必现）。
    drop(tl);

    // Tempo Map 变化（BPM / 拍号）改变节拍器响点表，重建之。
    crate::commands::playback::refresh_metronome_schedule(&state);

    if scale_changed {
        if let Some(handle) = state.app_handle.get() {
            crate::commands::playback::request_background_render(handle);
        }
    }

    payload
}

#[cfg(test)]
mod tests {
    use super::import_file_extension;

    /// **不变量：拖放导入永远不会落成一个"双击即执行"的文件。**
    ///
    /// 守的是这条链：渲染进程给出 `file_name` → 我们写进路径可预测的
    /// `imported_media/` → 另一个命令可以用系统默认程序打开它。
    #[test]
    fn dropped_imports_never_land_with_an_executable_extension() {
        assert_eq!(import_file_extension("song.wav"), "wav");
        assert_eq!(import_file_extension("SONG.MP3"), "mp3");
        assert_eq!(import_file_extension("track.flac"), "flac");
        // 危险扩展名一律降级。
        for name in ["evil.bat", "evil.EXE", "evil.lnk", "evil.ps1", "evil.hta"] {
            assert_eq!(import_file_extension(name), "bin", "{name}");
        }
        // 双扩展名只看最后一段：`evil.wav.exe` 仍是可执行文件。
        assert_eq!(import_file_extension("evil.wav.exe"), "bin");
        // 没有扩展名 / 非法字符都不该原样落盘。
        assert_eq!(import_file_extension("noext"), "bin");
        assert_eq!(import_file_extension("a.b:c"), "bc");
    }

    /// 【硬约束】`checkpoint:false` 必须并入一个尚未封口的步。
    ///
    /// 没有这样的步时若照常写入，这次改动就永远撤不回来 —— `set_clips_state_bulk`
    /// 必须拒绝而不是静默改掉时间线。这条护栏把「第二条 checkpoint:false 写回」
    /// 的时序洞变成立刻可见的错误（WP-3）。
    #[test]
    fn checkpoint_false_without_an_open_step_is_rejected() {
        use super::set_clips_state_bulk;
        use crate::state::{AppState, BulkClipStatePatch, ClipStatePatch};

        let state = AppState::default();
        let clip_id = {
            let mut tl = state.timeline.lock().unwrap();
            let track_id = tl.tracks[0].id.clone();
            tl.add_clip(Some(track_id), None, Some(0.0), Some(1.0), None)
        };
        let updates = || {
            vec![BulkClipStatePatch {
                clip_id: clip_id.clone(),
                patch: ClipStatePatch {
                    fade_in_sec: Some(0.25),
                    ..Default::default()
                },
            }]
        };
        let fade_in = |state: &AppState| {
            state
                .timeline
                .lock()
                .unwrap()
                .clips
                .iter()
                .find(|c| c.id == clip_id)
                .unwrap()
                .fade_in_sec
        };

        // 还没有任何打点 → 没有可并入的步 → 拒绝，且时间线一字不改。
        let rejected = set_clips_state_bulk(&state, updates(), Some(false), None);
        assert!(!rejected.ok);
        assert_eq!(
            rejected.missing_files,
            Some(vec!["checkpoint:false without an open step".to_string()])
        );
        assert_eq!(fade_in(&state), 0.0, "被拒绝的写入不得改到时间线");

        // checkpoint:true 打开一步；之后 checkpoint:false 才是合法的「并入」。
        assert!(set_clips_state_bulk(&state, updates(), Some(true), None).ok);
        assert_eq!(fade_in(&state), 0.25);
        let merged = set_clips_state_bulk(&state, updates(), Some(false), None);
        assert!(merged.ok);

        // 撤销一次回到打点前（0.0）：证明 false 那次确实并入了同一个步，
        // 而不是自己偷偷开了一步。
        let undo = state.undo_timeline();
        assert!(undo.ok);
        assert_eq!(fade_in(&state), 0.0);
        assert_eq!(state.history_position(), 0);
    }
}

#[cfg(test)]
mod move_clip_history_tests {
    use super::*;

    #[test]
    fn one_exact_move_clip_commit_pushes_one_undo_step() {
        let state = AppState::default();
        let clip_id = {
            let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
            tl.add_track(None, None, None);
            let track_id = tl.tracks[0].id.clone();
            tl.add_clip(Some(track_id), None, Some(0.0), Some(1.0), None)
        };
        let payload = move_clip(&state, clip_id, 0.5, None, Some(false));
        assert!(payload.ok);
        let (undo, _) = state.history_depths();
        assert_eq!(
            undo, 1,
            "one exact clip move must push exactly one undo step"
        );
    }
}
