// 静音检测（Silence Detection）命令实现。
//
// - `analyze_clip_silence`：干跑分析，供设置对话框实时预览，不修改状态；
// - `remove_clip_silence`：执行切除——分析（不持锁）→ 一次撤销检查点内
//   完成"切分 → 删除 → 闭合 → 切边淡化"（`TimelineState::apply_silence_removal`），
//   引擎更新 + 受影响根轨道音高重分析调度。
//
// 分析在**不持有时间线锁**的情况下进行（解码是慢 IO）；命令入口先在短锁内
// 抓取所需 Clip/Take 元数据快照，再逐 Take 解码分析。

use std::collections::HashSet;

use tauri::State;

use crate::models::{
    ClipSilenceReportPayload, RemoveSilenceResultPayload, SilenceAnalyzeResultPayload,
    SilenceDetectOptionsPayload, SilenceRegionPayload, TimelineStatePayload,
};
use crate::state::{AppState, SilenceRemovalAction, TimelineState};

pub(crate) use hifishifter_kernel::silence_detect::analyze_clips_for_timeline;

fn analyze_clips(
    state: &State<'_, AppState>,
    clip_ids: &[String],
    options: &SilenceDetectOptionsPayload,
) -> Vec<ClipSilenceReportPayload> {
    let timeline = state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    analyze_clips_for_timeline(&timeline, clip_ids, options)
}

/// 静音检测（干跑）：返回每个 Clip 的静音区间报告，不修改任何状态。
pub(super) fn analyze_clip_silence(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    options: SilenceDetectOptionsPayload,
) -> SilenceAnalyzeResultPayload {
    SilenceAnalyzeResultPayload {
        ok: true,
        reports: analyze_clips(&state, &clip_ids, &options),
    }
}

/// 静音切除：分析 + 一次撤销检查点内完成"切分 → 删除 → 闭合 → 切边淡化"。
pub(super) fn remove_clip_silence(
    state: State<'_, AppState>,
    clip_ids: Vec<String>,
    options: SilenceDetectOptionsPayload,
) -> RemoveSilenceResultPayload {
    // 1) 先分析（不持锁）。
    let reports = analyze_clips(&state, &clip_ids, &options);

    let action = match options.action.as_str() {
        "keep" => SilenceRemovalAction::Keep,
        "split" => SilenceRemovalAction::Split,
        _ => SilenceRemovalAction::Close,
    };
    let link = state.ui_settings_snapshot().lock_param_lines;

    // 2) 组装待变换计划（只包含分析成功且有静音区的 Clip）。
    let per_clip: Vec<(String, Vec<(f64, f64)>)> = reports
        .iter()
        .filter(|r| r.ok && !r.regions.is_empty())
        .map(|r| {
            (
                r.clip_id.clone(),
                r.regions.iter().map(|g| (g.start_sec, g.end_sec)).collect(),
            )
        })
        .collect();

    // 3) 一次检查点内完成全部几何变换。
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::DeleteSilence);
    let outcome = tl.apply_silence_removal(
        &per_clip,
        action,
        options.delete_silent_clips,
        options.cut_fade_ms.max(0.0) / 1000.0,
        link,
    );
    state.audio_engine.update_timeline(tl.clone());
    let mut timeline_payload: TimelineStatePayload = state.timeline_payload(&tl);
    timeline_payload.project = Some(state.project_meta_payload());
    drop(tl);

    // 4) 受影响根轨道调度音高重分析。
    for root_id in &outcome.touched_root_track_ids {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, root_id);
    }

    RemoveSilenceResultPayload {
        ok: true,
        timeline: timeline_payload,
        reports,
        kept_clip_ids: outcome.kept_clip_ids,
        removed_clip_ids: outcome.removed_clip_ids,
    }
}
