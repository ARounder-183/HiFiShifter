//! Clip 音节块的查询与按需重分析。

use crate::state::AppState;
use hifishifter_kernel::param_blocks::{merge_game_baseline, source_digest};
use hifishifter_kernel::pitch_analysis::syllable::{
    estimate_syllable_spans, SyllableConfig, TakeSyllableAnalysis, SYLLABLE_ALGORITHM,
    SYLLABLE_ALGORITHM_VERSION,
};
use hifishifter_kernel::pitch_analysis::{
    set_syllable_analysis_progress, SyllableAnalysisProgress,
};
use serde::Serialize;
use tauri::State;
use tauri::{Emitter, Manager};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SyllableSpanPayload {
    pub start_sec: f64,
    pub end_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub midi_note: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClipSyllableAnalysisPayload {
    pub ok: bool,
    pub clip_id: String,
    pub take_id: String,
    /// 分析所得源域区间；为空表示回退整段一个块。
    pub source_spans_sec: Vec<SyllableSpanPayload>,
    /// Parallel array of source notes (legacy readers only use `source_spans_sec`).
    pub source_notes: Vec<Option<f32>>,
    pub analyzed_window_sec: [f64; 2],
    pub algorithm: String,
    pub algorithm_version: u32,
    pub analyzed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root_track_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub block_layout: Option<hifishifter_kernel::param_blocks::ParamBlockView>,
}

fn payload(
    clip: &crate::state::Clip,
    take_id: &str,
    analysis: Option<&TakeSyllableAnalysis>,
    window: [f64; 2],
) -> ClipSyllableAnalysisPayload {
    let spans = analysis
        .map(|a| {
            a.source_spans_sec
                .iter()
                .map(|s| SyllableSpanPayload {
                    start_sec: s.start_sec,
                    end_sec: s.end_sec,
                    midi_note: s.midi_note,
                })
                .collect()
        })
        .unwrap_or_default();
    ClipSyllableAnalysisPayload {
        ok: true,
        clip_id: clip.id.clone(),
        take_id: take_id.to_string(),
        source_notes: analysis
            .map(|a| a.source_spans_sec.iter().map(|s| s.midi_note).collect())
            .unwrap_or_default(),
        analyzed_window_sec: analysis.map_or(window, |a| a.analyzed_window_sec),
        source_spans_sec: spans,
        algorithm: analysis
            .map(|a| a.algorithm.clone())
            .unwrap_or_else(|| SYLLABLE_ALGORITHM.to_string()),
        algorithm_version: analysis
            .map(|a| a.algorithm_version)
            .unwrap_or(SYLLABLE_ALGORITHM_VERSION),
        analyzed: analysis.is_some(),
        root_track_id: None,
        block_layout: None,
    }
}

/// 真正启动后台音节分析（由“块可见 + Compose 开启”的显式请求调用）。
pub(super) fn start_clip_syllables(state: &AppState, clip_id: String) {
    let Some(app) = state.app_handle.get().cloned() else {
        return;
    };
    tauri::async_runtime::spawn_blocking(move || {
        let state: State<'_, AppState> = app.state();
        begin_syllable_analysis_request();
        match analyze_clip_syllables_inner(state.clone(), clip_id) {
            Ok(reply) => {
                state.mark_project_dirty_and_retitle();
                emit_syllable_result(&state, &reply, true);
            }
            Err(error) => log::warn!("background syllable analysis failed: {error}"),
        }
    });
}

/// 开始一轮新的音节分析请求。
///
/// 取消是**边沿事件**（层关闭 / 切换根轨），不能粘到下一次请求上：App 的
/// `cancel_clip_syllable_analysis` 只写进程级的 `SYLLABLE_CANCELLED` 原子量，
/// 若下一次分析开始前不清掉它，GAME 就会在第一个窗口边界立刻返回
/// `analysis cancelled`，静默回退到 VAD。插件侧在批量入口调用同一个
/// `resume_syllable_analysis`；独立 App 之前只在取消时写、从不复位，于是
/// 用户切回参数块编辑模式后 GAME 识别永远“已取消”。
fn begin_syllable_analysis_request() {
    hifishifter_kernel::pitch_analysis::resume_syllable_analysis();
}

/// 音节分析会进入工程文件，必须提示保存；但不属于用户编辑，不进撤销栈。
/// 提交阶段只发一次视图更新：批量分析由调用方在整批结束后统一发。
fn emit_syllable_result(state: &AppState, reply: &ClipSyllableAnalysisPayload, publish_view: bool) {
    let source_path = state.timeline.lock().ok().and_then(|timeline| {
        timeline
            .clips
            .iter()
            .find(|clip| clip.id == reply.clip_id)
            .and_then(|clip| clip.source_path.clone())
    });
    if let Some(app) = state.app_handle.get() {
        if let Ok(mut event) = serde_json::to_value(reply) {
            event["sourcePath"] = serde_json::json!(source_path);
            let _ = app.emit("clip_syllables_updated", event);
            if publish_view {
                if let (Some(root), Some(layout)) = (&reply.root_track_id, &reply.block_layout) {
                    let _ = app.emit(
                        "param_block_view_updated",
                        serde_json::json!({"rootTrackId":root,"view":layout}),
                    );
                }
            }
        }
    }
}

/// 只读查询：没有已存分析时不会触发重新计算。
pub(super) fn get_clip_syllable_spans(
    state: State<'_, AppState>,
    clip_id: String,
) -> Result<ClipSyllableAnalysisPayload, String> {
    let tl = state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let clip = tl
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .ok_or_else(|| "clip_not_found".to_string())?;
    let take = clip.active_take();
    let fp = tl.frame_period_ms();
    let digest = source_digest(clip, fp);
    let window = hifishifter_kernel::param_blocks::projection::clip_audible_source_window(clip);
    let analysis = take
        .syllable_analysis
        .as_ref()
        .filter(|a| a.is_current_for_window(&digest, window));
    Ok(payload(clip, &take.id, analysis, [window.0, window.1]))
}

/// 显式重分析：使用现有电平 / 音高缓存；F0 缺失时仍只靠电平估计。
pub(super) fn analyze_clip_syllables(
    state: State<'_, AppState>,
    clip_id: String,
) -> Result<ClipSyllableAnalysisPayload, String> {
    begin_syllable_analysis_request();
    let reply = analyze_clip_syllables_inner(state.clone(), clip_id)?;
    state.mark_project_dirty_and_retitle();
    emit_syllable_result(&state, &reply, true);
    Ok(reply)
}

/// 一条批量分析候选 Clip 的快照身份（时间线只读克隆，提交时再对身份闸）。
struct BatchSyllableCandidate {
    index: usize,
    clip: crate::state::Clip,
    take_id: String,
    window: (f64, f64),
    digest: String,
}

fn batch_windows(candidates: &[BatchSyllableCandidate], members: &[usize]) -> Vec<(f64, f64)> {
    members
        .iter()
        .map(|index| {
            let window = candidates[*index].window;
            (window.0.min(window.1), window.0.max(window.1))
        })
        .collect()
}

fn make_take_analysis(
    spans: Vec<(f64, f64, Option<f32>)>,
    algorithm: String,
    algorithm_version: u32,
    digest: &str,
    window: (f64, f64),
) -> Option<TakeSyllableAnalysis> {
    if spans.is_empty() {
        return None;
    }
    Some(TakeSyllableAnalysis {
        algorithm,
        algorithm_version,
        source_digest: digest.to_string(),
        source_spans_sec: hifishifter_kernel::pitch_analysis::normalize_source_spans(
            spans
                .into_iter()
                .map(
                    |(start, end, note)| hifishifter_kernel::pitch_analysis::SyllableSpan {
                        start_sec: start,
                        end_sec: end,
                        midi_note: note,
                        event_id: None,
                    },
                )
                .collect(),
        ),
        analyzed_window_sec: [window.0.min(window.1), window.0.max(window.1)],
    })
}

fn record_batch_reply(
    state: &State<'_, AppState>,
    index: usize,
    reply: &ClipSyllableAnalysisPayload,
    views: &mut Vec<(String, hifishifter_kernel::param_blocks::ParamBlockView)>,
    results: &mut Vec<Option<serde_json::Value>>,
) -> Result<(), String> {
    if let (Some(root), Some(layout)) = (&reply.root_track_id, &reply.block_layout) {
        if !views.iter().any(|(known, _)| known == root) {
            views.push((root.clone(), layout.clone()));
        }
    }
    emit_syllable_result(state, reply, false);
    results[index] = Some(serde_json::to_value(reply).map_err(|error| error.to_string())?);
    Ok(())
}

fn commit_batch_candidate(
    state: &State<'_, AppState>,
    candidate: &BatchSyllableCandidate,
    frame_period_ms: f64,
    analysis: Option<TakeSyllableAnalysis>,
    views: &mut Vec<(String, hifishifter_kernel::param_blocks::ParamBlockView)>,
    results: &mut Vec<Option<serde_json::Value>>,
) -> Result<(), String> {
    let result = {
        let mut guard = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        commit_analysis_metadata(
            &mut guard,
            &candidate.clip.id,
            &candidate.take_id,
            &candidate.digest,
            frame_period_ms,
            candidate.window,
            analysis,
        )
    };
    match result {
        Ok(reply) => record_batch_reply(state, candidate.index, &reply, views, results),
        Err(error) => {
            log::warn!("batch syllable analysis failed for one clip: {error}");
            results[candidate.index] = Some(serde_json::json!({
                "clipId": candidate.clip.id,
                "analyzed": false,
                "error": error,
            }));
            Ok(())
        }
    }
}

/// Analyse a batch of clips with one command.
///
/// 【为什么按源文件分组】`analyze_source_windows` 每次调用都会把整份源解码并
/// 重采样（`decode_audio_f32_interleaved` + `prepare_mono_44k`）。52 条 Clip
/// 共享同一份 332 s 的 FLAC 时，逐条调用会把这份源解码 52 次（实测每条 ~0.3 s，
/// 光解码就 16 s），窗口也无法合并成一次推理。插件侧早已按源分组
/// （`analyze_syllables_batch`），App 侧这里补上同一份语义：一个源只解码一次，
/// 窗口先按 pad 合并再推理，结果按原窗口切回各自的 Clip。
///
/// 每条 Clip 仍各自提交、各自过身份闸；块视图每个 root 只在整批结束后发一次。
pub(super) fn analyze_clip_syllables_batch(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
) -> Result<Vec<serde_json::Value>, String> {
    // 一轮批量请求只复位一次：取消到来后循环内的后续 Clip 必须继续看到它。
    begin_syllable_analysis_request();

    let snapshot = {
        let guard = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    let fp = snapshot.frame_period_ms().max(0.1);

    let mut results: Vec<Option<serde_json::Value>> = vec![None; clip_ids.len()];
    let mut views: Vec<(String, hifishifter_kernel::param_blocks::ParamBlockView)> = Vec::new();
    let mut candidates: Vec<BatchSyllableCandidate> = Vec::new();

    for (index, clip_id) in clip_ids.iter().enumerate() {
        let Some(clip) = snapshot
            .clips
            .iter()
            .find(|clip| clip.id == *clip_id)
            .cloned()
        else {
            results[index] = Some(serde_json::json!({
                "clipId": clip_id,
                "analyzed": false,
                "error": "clip_not_found",
            }));
            continue;
        };
        let take = clip.active_take().clone();
        let window =
            hifishifter_kernel::param_blocks::projection::clip_audible_source_window(&clip);
        let digest = source_digest(&clip, fp);

        // MIDI 内容已有精确音符边界；不要用音频估计覆盖它。
        // 已有覆盖当前窗口的缓存时同样直接返回（幂等）。
        let skip = take.midi_note_data.as_ref().is_some_and(|n| !n.is_empty())
            || clip.source_path.is_none()
            || take.syllable_analysis.as_ref().is_some_and(|analysis| {
                analysis.is_current_for_window(&digest, window)
                    && !analysis.source_spans_sec.is_empty()
            });
        if skip {
            let reply = payload(
                &clip,
                &take.id,
                take.syllable_analysis.as_ref(),
                [window.0, window.1],
            );
            record_batch_reply(&state, index, &reply, &mut views, &mut results)?;
            continue;
        }
        candidates.push(BatchSyllableCandidate {
            index,
            clip,
            take_id: take.id,
            window,
            digest,
        });
    }

    if !candidates.is_empty() {
        let mut groups: std::collections::BTreeMap<String, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (candidate_index, candidate) in candidates.iter().enumerate() {
            groups
                .entry(candidate.clip.source_path.clone().unwrap_or_default())
                .or_default()
                .push(candidate_index);
        }
        let model_dir = hifishifter_kernel::game_onnx::resolve_model_dir();
        let total_windows: usize = groups
            .values()
            .map(|members| {
                hifishifter_kernel::game_onnx::merged_window_count(
                    &batch_windows(&candidates, members),
                    hifishifter_kernel::game_onnx::GAME_WINDOW_PAD_SEC,
                )
            })
            .sum::<usize>()
            .max(1);
        let mut completed_windows = 0usize;

        'groups: for (source_path, members) in &groups {
            let windows = batch_windows(&candidates, members);
            let first = &candidates[members[0]];
            let group_windows = hifishifter_kernel::game_onnx::merged_window_count(
                &windows,
                hifishifter_kernel::game_onnx::GAME_WINDOW_PAD_SEC,
            );
            let game = match model_dir.as_deref() {
                Some(dir) => hifishifter_kernel::game_onnx::analyze_source_windows(
                    std::path::Path::new(source_path),
                    dir,
                    &windows,
                    hifishifter_kernel::game_onnx::GAME_WINDOW_PAD_SEC,
                    hifishifter_kernel::game_onnx::GameInferenceConfig::default(),
                    &hifishifter_kernel::pitch_analysis::syllable_analysis_cancelled,
                    &|done, _total| {
                        let fraction =
                            (completed_windows + done) as f32 / total_windows.max(1) as f32;
                        set_syllable_analysis_progress(Some(SyllableAnalysisProgress {
                            active: true,
                            clip_id: first.clip.id.clone(),
                            clip_name: first.clip.name.clone(),
                            progress: (0.02 + 0.9 * fraction).min(0.94),
                            stage: "diffusion".into(),
                            algorithm: hifishifter_kernel::game_onnx::GAME_ALGORITHM.into(),
                            message: Some(format!(
                                "{}/{} window(s)",
                                completed_windows + done,
                                total_windows
                            )),
                            completed_clips: None,
                            total_clips: None,
                        }));
                    },
                )
                .map(Some),
                None => Ok(None),
            };
            match game {
                Ok(Some(per_window)) => {
                    for (offset, member) in members.iter().enumerate() {
                        let candidate = &candidates[*member];
                        let events = per_window.get(offset).map(Vec::as_slice).unwrap_or(&[]);
                        let spans = hifishifter_kernel::game_onnx::full_source_voiced_spans(events)
                            .into_iter()
                            .filter(|(start, end, _)| {
                                *end > candidate.window.0.min(candidate.window.1)
                                    && *start < candidate.window.0.max(candidate.window.1)
                            })
                            .map(|(start, end, note)| (start, end, Some(note)))
                            .collect();
                        let analysis = make_take_analysis(
                            spans,
                            hifishifter_kernel::game_onnx::GAME_ALGORITHM.to_string(),
                            hifishifter_kernel::game_onnx::GAME_ALGORITHM_VERSION,
                            &candidate.digest,
                            candidate.window,
                        );
                        commit_batch_candidate(
                            &state,
                            candidate,
                            fp,
                            analysis,
                            &mut views,
                            &mut results,
                        )?;
                    }
                }
                Ok(None) => {
                    for member in members {
                        let candidate = &candidates[*member];
                        let (spans, algorithm, version) = fallback_vad_spans(&candidate.clip, fp);
                        let analysis = make_take_analysis(
                            spans,
                            algorithm,
                            version,
                            &candidate.digest,
                            candidate.window,
                        );
                        commit_batch_candidate(
                            &state,
                            candidate,
                            fp,
                            analysis,
                            &mut views,
                            &mut results,
                        )?;
                    }
                }
                Err(error) => {
                    // 【取消不是降级信号】与插件侧同一语义：取消时绝不写 VAD
                    // 结果（那会把取消变成一次“成功”的假分析），也不继续解码
                    // 后续源；把剩余候选标记为带 error 的失败，交给前端在
                    // 下一次真正需要时重试。
                    if hifishifter_kernel::pitch_analysis::syllable_analysis_cancelled() {
                        log::info!("batch syllable analysis cancelled");
                        break 'groups;
                    }
                    log::warn!("GAME syllable analysis failed, falling back to VAD: {error}");
                    for member in members {
                        let candidate = &candidates[*member];
                        let (spans, algorithm, version) = fallback_vad_spans(&candidate.clip, fp);
                        let analysis = make_take_analysis(
                            spans,
                            algorithm,
                            version,
                            &candidate.digest,
                            candidate.window,
                        );
                        commit_batch_candidate(
                            &state,
                            candidate,
                            fp,
                            analysis,
                            &mut views,
                            &mut results,
                        )?;
                    }
                }
            }
            completed_windows += group_windows;
        }
        // 被取消而没有提交的候选都是真实失败（不是“成功空分析”），带 error
        // 返回，前端因此会保留重试资格。
        for candidate in &candidates {
            if results[candidate.index].is_none() {
                results[candidate.index] = Some(serde_json::json!({
                    "clipId": candidate.clip.id,
                    "analyzed": false,
                    "error": "analysis_cancelled",
                }));
            }
        }
    }

    set_syllable_analysis_progress(None);
    state.mark_project_dirty_and_retitle();
    if let Some(app) = state.app_handle.get() {
        for (root, layout) in views {
            let _ = app.emit(
                "param_block_view_updated",
                serde_json::json!({"rootTrackId":root,"view":layout}),
            );
        }
    }
    Ok(results
        .into_iter()
        .map(|result| {
            result.unwrap_or_else(|| {
                serde_json::json!({"clipId": "", "analyzed": false, "error": "analysis_missing"})
            })
        })
        .collect())
}

fn analyze_clip_syllables_inner(
    state: State<'_, AppState>,
    clip_id: String,
) -> Result<ClipSyllableAnalysisPayload, String> {
    let (tl_snapshot, clip) = {
        let guard = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        let clip = guard
            .clips
            .iter()
            .find(|c| c.id == clip_id)
            .cloned()
            .ok_or_else(|| "clip_not_found".to_string())?;
        (guard.clone(), clip)
    };
    let tl = tl_snapshot;
    let take = clip.active_take().clone();
    let window = hifishifter_kernel::param_blocks::projection::clip_audible_source_window(&clip);
    let fp = tl.frame_period_ms().max(0.1);
    let digest = source_digest(&clip, fp);

    // MIDI 内容已有精确音符边界；不要用音频估计覆盖它。
    if take.midi_note_data.as_ref().is_some_and(|n| !n.is_empty()) || clip.source_path.is_none() {
        set_syllable_analysis_progress(None);
        let window =
            hifishifter_kernel::param_blocks::projection::clip_audible_source_window(&clip);
        return Ok(payload(
            &clip,
            &take.id,
            take.syllable_analysis.as_ref(),
            [window.0, window.1],
        ));
    }
    /*
     * 幂等：时间线刷新可能在同一 Clip 上重复发起分析。已有当前缓存时
     * 直接返回，不重复加载 GAME，也不把 `active` 进度重新打回 2%。
     */
    if let Some(analysis) = take
        .syllable_analysis
        .as_ref()
        .filter(|a| a.is_current_for_window(&digest, window))
    {
        if !analysis.source_spans_sec.is_empty() {
            set_syllable_analysis_progress(None);
            return Ok(payload(
                &clip,
                &take.id,
                Some(analysis),
                [window.0, window.1],
            ));
        }
    }

    set_syllable_analysis_progress(Some(SyllableAnalysisProgress {
        active: true,
        clip_id: clip.id.clone(),
        clip_name: clip.name.clone(),
        progress: 0.02,
        stage: "decoding".into(),
        algorithm: hifishifter_kernel::game_onnx::GAME_ALGORITHM.into(),
        message: None,
        completed_clips: None,
        total_clips: None,
    }));
    /*
     * 【只分析这条 Clip 的窗口】GAME 是 100 fps 的注意力图，代价 ~ O(T²)。
     * 旧实现为整份源跑一次推理，再把结果过滤到 Clip 窗口：一条 0.23 s 的
     * Clip 因此要等 332 s 的推理。窗口化之后代价与请求的窗口成正比。
     */
    let windows = [(window.0.min(window.1), window.0.max(window.1))];
    let game = hifishifter_kernel::game_onnx::resolve_model_dir().map(|dir| {
        hifishifter_kernel::game_onnx::analyze_source_windows(
            std::path::Path::new(clip.source_path.as_deref().unwrap_or("")),
            &dir,
            &windows,
            hifishifter_kernel::game_onnx::GAME_WINDOW_PAD_SEC,
            hifishifter_kernel::game_onnx::GameInferenceConfig::default(),
            &hifishifter_kernel::pitch_analysis::syllable_analysis_cancelled,
            &|done, total| {
                let fraction = 0.02 + 0.9 * (done as f32 / total.max(1) as f32);
                set_syllable_analysis_progress(Some(SyllableAnalysisProgress {
                    active: true,
                    clip_id: clip.id.clone(),
                    clip_name: clip.name.clone(),
                    progress: fraction.min(0.94),
                    stage: "diffusion".into(),
                    algorithm: hifishifter_kernel::game_onnx::GAME_ALGORITHM.into(),
                    message: Some(format!("{done}/{total} window(s)")),
                    completed_clips: None,
                    total_clips: None,
                }));
            },
        )
        .map(|mut per_window| per_window.remove(0))
    });
    let (spans, algorithm, version) = match game {
        Some(Ok(events)) => {
            set_syllable_analysis_progress(Some(SyllableAnalysisProgress {
                active: true,
                clip_id: clip.id.clone(),
                clip_name: clip.name.clone(),
                progress: 0.94,
                stage: "projecting".into(),
                algorithm: hifishifter_kernel::game_onnx::GAME_ALGORITHM.into(),
                message: None,
                completed_clips: None,
                total_clips: None,
            }));
            (
                hifishifter_kernel::game_onnx::full_source_voiced_spans(&events)
                    .into_iter()
                    .filter(|(start, end, _)| {
                        *end > window.0.min(window.1) && *start < window.0.max(window.1)
                    })
                    .map(|(start, end, note)| (start, end, Some(note)))
                    .collect(),
                hifishifter_kernel::game_onnx::GAME_ALGORITHM.to_string(),
                hifishifter_kernel::game_onnx::GAME_ALGORITHM_VERSION,
            )
        }
        Some(Err(error)) => {
            log::warn!("GAME syllable analysis failed, falling back to VAD: {error}");
            fallback_vad_spans(&clip, fp)
        }
        None => fallback_vad_spans(&clip, fp),
    };
    let analysis = make_take_analysis(spans, algorithm, version, &digest, window);
    let result = {
        let mut guard = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        commit_analysis_metadata(
            &mut guard, &clip.id, &take.id, &digest, fp, window, analysis,
        )
    };
    set_syllable_analysis_progress(None);
    let reply = result?;
    // 音节分析会进入工程文件，必须提示保存；但不属于用户编辑，不进撤销栈。
    // Inference only owns one Take's metadata. Do not replace its frozen
    // timeline snapshot or invalidate the entire project's audio generation.
    Ok(reply)
}

fn commit_analysis_metadata(
    timeline: &mut crate::state::TimelineState,
    clip_id: &str,
    take_id: &str,
    digest: &str,
    frame_period_ms: f64,
    window: (f64, f64),
    analysis: Option<TakeSyllableAnalysis>,
) -> Result<ClipSyllableAnalysisPayload, String> {
    let clip = timeline
        .clips
        .iter_mut()
        .find(|clip| clip.id == clip_id)
        .ok_or("stale syllable analysis result: clip removed")?;
    if clip.active_take().id != take_id || source_digest(clip, frame_period_ms) != digest {
        return Err("stale syllable analysis result: source or active take changed".into());
    }
    let take = clip
        .takes
        .iter_mut()
        .find(|take| take.id == take_id)
        .ok_or("stale syllable analysis result: take removed")?;
    // An empty detector result must not wipe a previously completed cache.
    if let Some(analysis) = analysis {
        // The baseline is a source-domain snapshot: widening the analyzed
        // window appends only the newly discovered spans, preserving user
        // "restore GAME segmentation" results across reanalysis.
        if analysis.algorithm == hifishifter_kernel::game_onnx::GAME_ALGORITHM {
            merge_game_baseline(
                &mut take.game_block_baseline,
                &analysis.algorithm,
                analysis.algorithm_version,
                [window.0.min(window.1), window.0.max(window.1)],
                &analysis.source_spans_sec,
            );
        }
        take.syllable_analysis = Some(analysis);
    }
    let projected_clip = clip.clone();
    let reply_window =
        hifishifter_kernel::param_blocks::projection::clip_audible_source_window(clip);
    let mut reply = payload(
        clip,
        take_id,
        clip.active_take().syllable_analysis.as_ref(),
        [reply_window.0, reply_window.1],
    );
    if let Some(root) = timeline.resolve_root_track_id(&projected_clip.track_id) {
        let edits = timeline
            .params_by_root_track
            .get(&root)
            .map(|params| params.param_block_edits.clone())
            .unwrap_or_default();
        let view = hifishifter_kernel::param_blocks::compose_param_block_view(
            timeline,
            &root,
            &edits,
            frame_period_ms,
        )?;
        timeline.ensure_params_for_root(&root);
        timeline
            .params_by_root_track
            .get_mut(&root)
            .unwrap()
            .param_block_view = Some(view.clone());
        reply.root_track_id = Some(root);
        reply.block_layout = Some(view);
    }
    Ok(reply)
}

fn fallback_vad_spans(
    clip: &crate::state::Clip,
    fp: f64,
) -> (Vec<(f64, f64, Option<f32>)>, String, u32) {
    set_syllable_analysis_progress(Some(SyllableAnalysisProgress {
        active: true,
        clip_id: clip.id.clone(),
        clip_name: clip.name.clone(),
        progress: 0.55,
        stage: "vad_fallback".into(),
        algorithm: SYLLABLE_ALGORITHM.into(),
        message: Some("GAME model unavailable; using VAD fallback".into()),
        completed_clips: None,
        total_clips: None,
    }));
    let (level, pitch) =
        crate::pitch_clip::analyze_clip_for_syllables(clip, fp).unwrap_or_default();
    let window = hifishifter_kernel::param_blocks::projection::clip_audible_source_window(clip);
    let spans = if level.is_empty() {
        Vec::new()
    } else {
        estimate_syllable_spans(&level, &pitch, fp, SyllableConfig::default())
            .into_iter()
            .filter(|span| {
                span.end_sec > window.0.min(window.1) && span.start_sec < window.0.max(window.1)
            })
            .collect()
    };
    (
        spans
            .into_iter()
            .map(|span| (span.start_sec, span.end_sec, span.midi_note))
            .collect(),
        SYLLABLE_ALGORITHM.to_string(),
        SYLLABLE_ALGORITHM_VERSION,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timeline() -> crate::state::TimelineState {
        serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"root","name":"Root","order":0}],
            "clips":[{"id":"clip","track_id":"root","name":"Original","start_sec":0,"length_sec":1,
                "takes":[{"id":"take","source_path":"a.wav","source_start_sec":0,"source_end_sec":1}]}],
            "project_sec":2,"bpm":120
        })).unwrap()
    }

    #[test]
    fn strict_analysis_payload_always_has_a_window_and_parallel_notes() {
        let clip = timeline().clips[0].clone();
        let empty = payload(&clip, "take", None, [0.0, 1.0]);
        assert_eq!(empty.source_notes.len(), empty.source_spans_sec.len());
        assert!(!empty.analyzed);
        let analysis = TakeSyllableAnalysis {
            algorithm: "test".into(),
            algorithm_version: 1,
            source_digest: "d".into(),
            source_spans_sec: vec![hifishifter_kernel::pitch_analysis::SyllableSpan {
                start_sec: 1.0,
                end_sec: 1.4,
                midi_note: Some(64.0),
                event_id: Some(crate::pitch_analysis::source_event_id(1.0, 1.4)),
            }],
            analyzed_window_sec: [1.0, 3.0],
        };
        let reply = payload(&clip, "take", Some(&analysis), [1.0, 3.0]);
        assert_eq!(reply.source_notes, vec![Some(64.0)]);
        assert_eq!(reply.analyzed_window_sec, [1.0, 3.0]);
    }

    /// 取消只对当前这一轮有效。独立 App 曾在一次层关闭/切根之后永久停在
    /// `SYLLABLE_CANCELLED=true`，让之后的 GAME 识别全部“analysis cancelled”
    /// 并回退 VAD —— 新请求必须先复位，再进入 `analyze_clip_syllables_inner`。
    #[test]
    fn a_new_syllable_request_clears_a_stale_cancel() {
        hifishifter_kernel::pitch_analysis::cancel_syllable_analysis();
        assert!(hifishifter_kernel::pitch_analysis::syllable_analysis_cancelled());
        begin_syllable_analysis_request();
        assert!(!hifishifter_kernel::pitch_analysis::syllable_analysis_cancelled());
    }

    #[test]
    fn game_completion_preserves_edits_and_clips_added_while_inference_was_running() {
        let mut live = timeline();
        live.clips[0].normalize_takes();
        let digest = source_digest(&live.clips[0], 5.0);
        live.clips[0].name = "Edited during inference".into();
        live.clips[0].start_sec = 0.25;
        let mut added = live.clips[0].clone();
        added.id = "added-while-running".into();
        live.clips.push(added);
        live.ensure_params_for_root("root");
        live.params_by_root_track
            .get_mut("root")
            .unwrap()
            .pitch_edit[0] = 67.0;
        let analysis = TakeSyllableAnalysis {
            algorithm: hifishifter_kernel::game_onnx::GAME_ALGORITHM.into(),
            algorithm_version: hifishifter_kernel::game_onnx::GAME_ALGORITHM_VERSION,
            source_digest: digest.clone(),
            source_spans_sec: vec![hifishifter_kernel::pitch_analysis::SyllableSpan {
                start_sec: 0.0,
                end_sec: 1.0,
                midi_note: None,
                event_id: Some(crate::pitch_analysis::source_event_id(0.0, 1.0)),
            }],
            analyzed_window_sec: [0.0, 0.0],
        };
        let reply = commit_analysis_metadata(
            &mut live,
            "clip",
            "take",
            &digest,
            5.0,
            (0.0, 1.0),
            Some(analysis),
        )
        .unwrap();
        assert!(reply.analyzed);
        assert_eq!(live.clips.len(), 2);
        assert_eq!(live.clips[0].name, "Edited during inference");
        assert_eq!(live.clips[0].start_sec, 0.25);
        assert_eq!(live.params_by_root_track["root"].pitch_edit[0], 67.0);
        assert!(!commit_analysis_metadata(
            &mut live,
            "clip",
            "take",
            &digest,
            5.0,
            (0.0, 1.0),
            None,
        )
        .unwrap()
        .source_spans_sec
        .is_empty());
    }

    #[test]
    fn game_completion_rejects_changed_source_or_take() {
        let mut live = timeline();
        live.clips[0].normalize_takes();
        let digest = source_digest(&live.clips[0], 5.0);
        live.clips[0].source_path = Some("changed.wav".into());
        assert!(commit_analysis_metadata(
            &mut live,
            "clip",
            "take",
            &digest,
            5.0,
            (0.0, 1.0),
            None
        )
        .is_err());
        live.clips[0].source_path = Some("a.wav".into());
        assert!(commit_analysis_metadata(
            &mut live,
            "clip",
            "removed-take",
            &digest,
            5.0,
            (0.0, 1.0),
            None,
        )
        .is_err());
    }
}
