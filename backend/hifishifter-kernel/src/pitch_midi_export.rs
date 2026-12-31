//! 音高线导出 MIDI 的覆盖规划、GAME 音符边界绑定与候选装配。
//!
//! 本模块只负责“音高线 → MIDI”的导出：SMF 编码仍留在 midi_export。GAME 只提供
//! voiced span 边界，音符的音高与弯音永远来自用户当前编辑后的音高曲线；GAME 的
//! midi_note 不会覆盖曲线。导出是纯读操作，不写 Take 分析、不写基线、不进撤销栈。

use crate::game_onnx::{
    self, full_source_voiced_spans, GameInferenceConfig, GameNoteEvent, GAME_ALGORITHM,
    GAME_ALGORITHM_VERSION, GAME_WINDOW_PAD_SEC,
};
use crate::midi_export::{
    self, CandidateOrigin, MidiExportTrackEntry, NoteCandidate, PitchMidiSegmentationMode,
};
use crate::note_blocks::projected_note_spans_from_source_spans;
use crate::param_blocks::projection::{project_span, ClipProjection};
use crate::param_blocks::source_digest;
use crate::param_blocks::types::{BlockLabel, TakeSpan};
use crate::state::{clip_source_media_duration_sec, Clip, ClipTake, TimelineState};
use serde::{Deserialize, Serialize};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

pub const WARNING_GAME_MODEL_UNAVAILABLE: &str = "GAME_MODEL_UNAVAILABLE";
pub const WARNING_GAME_ANALYSIS_FAILED: &str = "GAME_ANALYSIS_FAILED";
pub const WARNING_GAME_EMPTY_SEGMENTATION: &str = "GAME_EMPTY_SEGMENTATION";
pub const WARNING_GAME_SKIPPED_PITCH_SOURCE: &str = "GAME_SKIPPED_PITCH_SOURCE";
pub const WARNING_GAME_PITCH_RANGE_CLAMPED: &str = "GAME_PITCH_RANGE_CLAMPED";

const STAGE_PLANNING: &str = "planning";
const STAGE_READING: &str = "reading";
const STAGE_GAME: &str = "game";
const STAGE_ENCODING: &str = "encoding";

/// 可序列化的导出警告（非致命，导出仍可继续）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PitchMidiExportWarning {
    pub code: String,
    pub message: String,
}

/// 预览请求：只需要 tracks，不读文件、不跑 FCPE/GAME。
#[derive(Debug, Clone, Deserialize)]
pub struct PitchMidiExportPreviewRequest {
    pub tracks: Vec<MidiExportTrackEntry>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PitchMidiExportPreviewTrack {
    pub name: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub audio_covered_sec: f64,
    pub audio_uncovered_sec: f64,
    pub game_window_count: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PitchMidiExportPreview {
    pub ok: bool,
    pub game_available: bool,
    pub game_unavailable_reason: Option<String>,
    pub total_sec: f64,
    pub audio_covered_sec: f64,
    pub audio_uncovered_sec: f64,
    pub game_window_count: usize,
    pub game_unit_count: usize,
    pub legacy_unit_count: usize,
    pub tracks: Vec<PitchMidiExportPreviewTrack>,
}

/// 进程级导出进度槽；与 syllable_analysis_progress 完全独立，避免块图层串台。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PitchMidiExportProgress {
    pub active: bool,
    pub stage: String,
    pub completed_windows: u32,
    pub total_windows: u32,
    pub message: Option<String>,
}

static PITCH_MIDI_EXPORT_PROGRESS: OnceLock<Mutex<Option<PitchMidiExportProgress>>> =
    OnceLock::new();
static PITCH_MIDI_EXPORT_ACTIVE: AtomicBool = AtomicBool::new(false);
static PITCH_MIDI_EXPORT_CANCELLED: AtomicBool = AtomicBool::new(false);

fn progress_slot() -> &'static Mutex<Option<PitchMidiExportProgress>> {
    PITCH_MIDI_EXPORT_PROGRESS.get_or_init(|| Mutex::new(None))
}

/// 读取当前导出进度；无活动任务时返回 inactive 默认值。
pub fn get_pitch_midi_export_progress() -> PitchMidiExportProgress {
    progress_slot()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .clone()
        .unwrap_or_default()
}

/// 请求取消当前导出。只对活动任务生效，避免粘到下一个请求。
pub fn cancel_pitch_midi_export() {
    if PITCH_MIDI_EXPORT_ACTIVE.load(Ordering::Acquire) {
        PITCH_MIDI_EXPORT_CANCELLED.store(true, Ordering::Release);
    }
}

pub(crate) fn pitch_midi_export_cancelled() -> bool {
    PITCH_MIDI_EXPORT_CANCELLED.load(Ordering::Acquire)
}

pub(crate) fn set_pitch_midi_export_progress(
    stage: &str,
    completed_windows: usize,
    total_windows: usize,
    message: Option<String>,
) {
    let mut slot = progress_slot()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    *slot = Some(PitchMidiExportProgress {
        active: true,
        stage: stage.to_string(),
        completed_windows: completed_windows.min(u32::MAX as usize) as u32,
        total_windows: total_windows.min(u32::MAX as usize) as u32,
        message,
    });
}

pub(crate) fn set_pitch_midi_export_encoding_stage() {
    set_pitch_midi_export_progress(STAGE_ENCODING, 0, 0, None);
}

/// 单飞守卫：同一进程同一时刻只允许一个导出，避免共享取消标志互相影响。
pub(crate) struct PitchMidiExportRun {
    _private: (),
}

impl Drop for PitchMidiExportRun {
    fn drop(&mut self) {
        PITCH_MIDI_EXPORT_ACTIVE.store(false, Ordering::Release);
        PITCH_MIDI_EXPORT_CANCELLED.store(false, Ordering::Release);
        *progress_slot()
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = None;
    }
}

pub(crate) fn begin_pitch_midi_export() -> Result<PitchMidiExportRun, String> {
    if PITCH_MIDI_EXPORT_ACTIVE
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err("pitch_midi_export_busy".into());
    }
    PITCH_MIDI_EXPORT_CANCELLED.store(false, Ordering::Release);
    *progress_slot()
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = Some(PitchMidiExportProgress {
        active: true,
        stage: STAGE_PLANNING.to_string(),
        completed_windows: 0,
        total_windows: 0,
        message: None,
    });
    Ok(PitchMidiExportRun { _private: () })
}

/// 音高曲线的读取依据。ClipMidiNotes 永不接入 GAME。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PitchBasis {
    TrackCurve,
    ClipAudio { clip_id: String },
    ClipMidiNotes { clip_id: String },
}

/// 读出的曲线 + 它在工程时间轴上的真实起点。
#[derive(Debug, Clone)]
pub(crate) struct PitchCurveRead {
    pub values: Vec<f32>,
    pub frame_period_ms: f64,
    pub origin_sec: f64,
    pub basis: PitchBasis,
}

/// 一个可分析的音频 unit（某个 clip 的 active take 在工程里的可听覆盖）。
#[derive(Debug, Clone)]
pub(crate) struct AudioUnit {
    pub clip_id: String,
    pub take_id: String,
    pub source_path: String,
    pub source_digest: String,
    pub analysis_window: (f64, f64),
    pub coverage: Vec<(f64, f64)>,
}

#[derive(Debug, Clone)]
pub(crate) struct PlannedTrack {
    pub read: PitchCurveRead,
    pub units: Vec<AudioUnit>,
}

#[derive(Debug, Clone)]
pub(crate) enum GameUnitOutcome {
    Game(Vec<(f64, f64)>),
    Fallback,
}

#[derive(Debug, Clone)]
pub(crate) struct GameResolution {
    pub outcomes: Vec<Vec<GameUnitOutcome>>,
    pub warnings: Vec<PitchMidiExportWarning>,
    pub game_window_count: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct PitchMidiTrackCandidates {
    pub has_pitch: bool,
    pub frame_period_ms: f64,
    pub origin_sec: f64,
    pub candidates: Vec<NoteCandidate>,
    pub game_note_count: usize,
    pub legacy_note_count: usize,
    pub fallback_range_count: usize,
    pub bend_range_clamped: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct PitchMidiExportCandidates {
    pub tracks: Vec<Option<PitchMidiTrackCandidates>>,
    pub warnings: Vec<PitchMidiExportWarning>,
    pub game_note_count: usize,
    pub legacy_note_count: usize,
    pub fallback_range_count: usize,
    pub game_window_count: usize,
}

fn valid_interval(start: f64, end: f64) -> bool {
    start.is_finite() && end.is_finite() && end > start + 1e-9
}

fn union_ranges(mut ranges: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    ranges.retain(|&(start, end)| valid_interval(start, end));
    ranges.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = out.last_mut() {
            if start <= last.1 + 1e-9 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        out.push((start, end));
    }
    out
}

/// 把完全重叠或真正重叠的 GAME 候选去重/裁头，但保留相接的不同边界。
fn trim_overlapping_intervals(mut intervals: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    intervals.retain(|&(start, end)| valid_interval(start, end));
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut kept: Vec<(f64, f64)> = Vec::new();
    for (start, end) in intervals {
        let mut start = start;
        if let Some(last) = kept.last() {
            if (start - last.0).abs() <= 1e-9 && (end - last.1).abs() <= 1e-9 {
                continue;
            }
            if start < last.1 - 1e-9 {
                start = last.1;
            }
        }
        if end > start + 1e-9 {
            kept.push((start, end));
        }
    }
    kept
}

fn intersect_with_ranges(start: f64, end: f64, ranges: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for &(range_start, range_end) in ranges {
        let clipped_start = start.max(range_start);
        let clipped_end = end.min(range_end);
        if valid_interval(clipped_start, clipped_end) {
            out.push((clipped_start, clipped_end));
        }
    }
    out
}

fn push_warning(warnings: &mut Vec<PitchMidiExportWarning>, code: &str, message: String) {
    if warnings.iter().any(|warning| warning.code == code) {
        return;
    }
    warnings.push(PitchMidiExportWarning {
        code: code.to_string(),
        message,
    });
}

fn game_model_availability() -> Result<PathBuf, String> {
    if !cfg!(feature = "onnx") {
        return Err("GAME inference is unavailable: the onnx feature is disabled".into());
    }
    game_onnx::resolve_model_dir().ok_or_else(|| "GAME model directory was not found".into())
}

fn active_source_path<'a>(clip: &'a Clip, take: &'a ClipTake) -> Option<&'a str> {
    take.source_path
        .as_deref()
        .filter(|path| !path.trim().is_empty())
        .or_else(|| {
            clip.source_path
                .as_deref()
                .filter(|path| !path.trim().is_empty())
        })
}

fn preview_pitch_basis(timeline: &TimelineState, entry: &MidiExportTrackEntry) -> PitchBasis {
    if !midi_export::prefers_clip_pitch_source(timeline, entry) {
        return PitchBasis::TrackCurve;
    }
    let Some(clip_id) = entry.clip_id.as_deref() else {
        return PitchBasis::TrackCurve;
    };
    let Some(clip) = timeline.clips.iter().find(|clip| clip.id == clip_id) else {
        return PitchBasis::TrackCurve;
    };
    if clip.pitch_source_notes().is_some() {
        return PitchBasis::ClipMidiNotes {
            clip_id: clip.id.clone(),
        };
    }
    if clip.takes.is_empty() {
        return PitchBasis::TrackCurve;
    }
    let take = clip.active_take();
    if active_source_path(clip, take).is_some() {
        PitchBasis::ClipAudio {
            clip_id: clip.id.clone(),
        }
    } else {
        PitchBasis::TrackCurve
    }
}

/// 纯规划层：由 entry 的读取依据找出可分析的 audio unit，并算好工程覆盖区间。
/// 不读音频、不跑 FCPE、不跑 GAME。
pub(crate) fn plan_audio_units(
    timeline: &TimelineState,
    entry: &MidiExportTrackEntry,
    basis: &PitchBasis,
    frame_period_ms: f64,
) -> Vec<AudioUnit> {
    let fp = frame_period_ms.max(0.1);
    if !entry.start_sec.is_finite()
        || !entry.end_sec.is_finite()
        || entry.end_sec <= entry.start_sec + 1e-9
    {
        return Vec::new();
    }
    let digest_fp = timeline.frame_period_ms().max(0.1);
    let clips: Vec<&Clip> = match basis {
        PitchBasis::ClipMidiNotes { .. } => return Vec::new(),
        PitchBasis::ClipAudio { clip_id } => timeline
            .clips
            .iter()
            .filter(|clip| clip.id == *clip_id)
            .collect(),
        PitchBasis::TrackCurve => timeline
            .clips
            .iter()
            .filter(|clip| {
                timeline.resolve_root_track_id(&clip.track_id).as_deref()
                    == Some(entry.root_track_id.as_str())
            })
            .collect(),
    };

    let mut units = Vec::new();
    for clip in clips {
        if clip.takes.is_empty() || clip.pitch_source_notes().is_some() {
            continue;
        }
        let take = clip.active_take();
        let Some(source_path) = active_source_path(clip, take) else {
            continue;
        };
        let projection = ClipProjection::from_clip_take(clip, take);
        let audible = projection.audible_source_window();
        let media = clip_source_media_duration_sec(clip).unwrap_or(f64::INFINITY);
        let window = (audible.0.max(0.0), audible.1.min(media));
        if !valid_interval(window.0, window.1) {
            continue;
        }
        let span = TakeSpan {
            clip_id: clip.id.clone(),
            take_id: take.id.clone(),
            cycle: 0,
            source_start_sec: window.0,
            source_end_sec: window.1,
            syllable_id: None,
            label: BlockLabel::Syllable,
        };
        let mut coverage = Vec::new();
        for interval in project_span(&projection, &span, fp) {
            let start = interval.start_frame as f64 * fp / 1000.0;
            let end = interval.end_frame_exclusive as f64 * fp / 1000.0;
            let start = start.max(entry.start_sec);
            let end = end.min(entry.end_sec);
            if valid_interval(start, end) {
                coverage.push((start, end));
            }
        }
        let coverage = union_ranges(coverage);
        if coverage.is_empty() {
            continue;
        }
        units.push(AudioUnit {
            clip_id: clip.id.clone(),
            take_id: take.id.clone(),
            source_path: source_path.to_string(),
            source_digest: source_digest(clip, digest_fp),
            analysis_window: (audible.0.min(audible.1), audible.0.max(audible.1)),
            coverage,
        });
    }
    units
}

fn preview_track_basis(timeline: &TimelineState, entry: &MidiExportTrackEntry) -> PitchBasis {
    preview_pitch_basis(timeline, entry)
}

/// 只读预览：与导出同一份规划，但不读曲线 / 不跑 FCPE / 不跑 GAME。
pub fn preview_pitch_midi_export(
    timeline: &TimelineState,
    tracks: &[MidiExportTrackEntry],
) -> PitchMidiExportPreview {
    let model = game_model_availability();
    let game_available = model.is_ok();
    let game_unavailable_reason = model.err();
    let fp = timeline.frame_period_ms().max(0.1);
    let mut preview = PitchMidiExportPreview {
        ok: true,
        game_available,
        game_unavailable_reason,
        total_sec: 0.0,
        audio_covered_sec: 0.0,
        audio_uncovered_sec: 0.0,
        game_window_count: 0,
        game_unit_count: 0,
        legacy_unit_count: 0,
        tracks: Vec::with_capacity(tracks.len()),
    };
    for entry in tracks {
        let total_sec = (entry.end_sec - entry.start_sec).max(0.0);
        let basis = preview_track_basis(timeline, entry);
        let units = plan_audio_units(timeline, entry, &basis, fp);
        let windows: Vec<(f64, f64)> = units.iter().map(|unit| unit.analysis_window).collect();
        let window_count = game_onnx::merged_window_count(&windows, GAME_WINDOW_PAD_SEC);
        let coverage = union_ranges(
            units
                .iter()
                .flat_map(|unit| unit.coverage.iter().copied())
                .collect(),
        );
        let covered_sec: f64 = coverage.iter().map(|(start, end)| end - start).sum();
        let covered_sec = covered_sec.min(total_sec).max(0.0);
        let uncovered_sec = (total_sec - covered_sec).max(0.0);
        if covered_sec <= 1e-9 {
            preview.legacy_unit_count += 1;
        }
        preview.game_unit_count += units.len();
        preview.game_window_count += window_count;
        preview.total_sec += total_sec;
        preview.audio_covered_sec += covered_sec;
        preview.audio_uncovered_sec += uncovered_sec;
        preview.tracks.push(PitchMidiExportPreviewTrack {
            name: entry.name.clone(),
            start_sec: entry.start_sec,
            end_sec: entry.end_sec,
            audio_covered_sec: covered_sec,
            audio_uncovered_sec: uncovered_sec,
            game_window_count: window_count,
        });
    }
    preview
}

fn cached_game_spans(timeline: &TimelineState, unit: &AudioUnit) -> Option<Vec<(f64, f64)>> {
    let clip = timeline.clips.iter().find(|clip| clip.id == unit.clip_id)?;
    let take = clip.take(&unit.take_id)?;
    let analysis = take.syllable_analysis.as_ref()?;
    // is_current_for_window 同时接受 VAD；GAME 复用必须额外核对算法身份。
    if analysis.algorithm != GAME_ALGORITHM
        || analysis.algorithm_version != GAME_ALGORITHM_VERSION
        || !analysis.is_current_for_window(&unit.source_digest, unit.analysis_window)
    {
        return None;
    }
    let spans: Vec<(f64, f64)> = analysis
        .source_spans_sec
        .iter()
        .filter(|span| valid_interval(span.start_sec, span.end_sec))
        .map(|span| (span.start_sec, span.end_sec))
        .collect();
    if spans.is_empty() {
        None
    } else {
        Some(spans)
    }
}

fn group_windows(planned: &[Option<PlannedTrack>], members: &[(usize, usize)]) -> Vec<(f64, f64)> {
    members
        .iter()
        .map(|&(track_index, unit_index)| {
            planned[track_index].as_ref().unwrap().units[unit_index].analysis_window
        })
        .collect()
}

fn resolve_game_segments(
    timeline: &TimelineState,
    planned: &[Option<PlannedTrack>],
    external_cancel: &dyn Fn() -> bool,
) -> Result<GameResolution, String> {
    let model = game_model_availability();
    let model_dir = model.as_ref().ok().map(PathBuf::as_path);
    let cancel = || pitch_midi_export_cancelled() || external_cancel();
    let progress = |done: usize, total: usize| {
        set_pitch_midi_export_progress(STAGE_GAME, done, total, None);
    };
    let mut analyze = |source: &Path,
                       dir: &Path,
                       windows: &[(f64, f64)],
                       cancel_flag: &dyn Fn() -> bool,
                       progress_cb: &dyn Fn(usize, usize)|
     -> Result<Vec<Vec<GameNoteEvent>>, String> {
        game_onnx::analyze_source_windows(
            source,
            dir,
            windows,
            GAME_WINDOW_PAD_SEC,
            GameInferenceConfig::default(),
            cancel_flag,
            progress_cb,
        )
    };
    resolve_game_segments_with(
        timeline,
        planned,
        model_dir,
        &cancel,
        &progress,
        &mut analyze,
    )
}

fn resolve_game_segments_with(
    timeline: &TimelineState,
    planned: &[Option<PlannedTrack>],
    model_dir: Option<&Path>,
    cancel: &dyn Fn() -> bool,
    progress: &dyn Fn(usize, usize),
    analyze: &mut dyn FnMut(
        &Path,
        &Path,
        &[(f64, f64)],
        &dyn Fn() -> bool,
        &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<GameNoteEvent>>, String>,
) -> Result<GameResolution, String> {
    let mut outcomes: Vec<Vec<GameUnitOutcome>> = planned
        .iter()
        .map(|track| {
            track
                .as_ref()
                .map(|track| vec![GameUnitOutcome::Fallback; track.units.len()])
                .unwrap_or_default()
        })
        .collect();
    let mut warnings: Vec<PitchMidiExportWarning> = Vec::new();
    let mut groups: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();

    for (track_index, track) in planned.iter().enumerate() {
        let Some(track) = track else { continue };
        for (unit_index, unit) in track.units.iter().enumerate() {
            if let Some(spans) = cached_game_spans(timeline, unit) {
                outcomes[track_index][unit_index] = GameUnitOutcome::Game(spans);
            } else {
                groups
                    .entry(unit.source_path.clone())
                    .or_default()
                    .push((track_index, unit_index));
            }
        }
    }

    if groups.is_empty() {
        return Ok(GameResolution {
            outcomes,
            warnings,
            game_window_count: 0,
        });
    }
    let Some(model_dir) = model_dir else {
        push_warning(
            &mut warnings,
            WARNING_GAME_MODEL_UNAVAILABLE,
            "GAME model directory was not found; classic curve segmentation is used".into(),
        );
        return Ok(GameResolution {
            outcomes,
            warnings,
            game_window_count: 0,
        });
    };

    let group_window_counts: Vec<usize> = groups
        .values()
        .map(|members| {
            let windows = group_windows(planned, members);
            game_onnx::merged_window_count(&windows, GAME_WINDOW_PAD_SEC)
        })
        .collect();
    let total_windows: usize = group_window_counts.iter().sum();
    progress(0, total_windows);
    let completed = Cell::new(0usize);

    for (group_index, (source_path, members)) in groups.iter().enumerate() {
        if cancel() {
            return Err("cancelled".into());
        }
        let windows = group_windows(planned, members);
        let group_window_count = group_window_counts[group_index];
        let completed_before = completed.get();
        let progress_cb = |done: usize, _total: usize| {
            progress(
                completed_before + done.min(group_window_count),
                total_windows,
            );
        };
        let result = analyze(
            Path::new(source_path),
            model_dir,
            &windows,
            cancel,
            &progress_cb,
        );
        match result {
            Ok(per_window) => {
                for (offset, &(track_index, unit_index)) in members.iter().enumerate() {
                    let spans = full_source_voiced_spans(
                        per_window.get(offset).map(Vec::as_slice).unwrap_or(&[]),
                    )
                    .into_iter()
                    .filter(|(start, end, _note)| valid_interval(*start, *end))
                    .map(|(start, end, _note)| (start, end))
                    .collect::<Vec<_>>();
                    if spans.is_empty() {
                        push_warning(
                            &mut warnings,
                            WARNING_GAME_EMPTY_SEGMENTATION,
                            "GAME returned no voiced notes for an audio span; classic curve segmentation is used for that span".into(),
                        );
                    } else {
                        outcomes[track_index][unit_index] = GameUnitOutcome::Game(spans);
                    }
                }
            }
            Err(error) => {
                if cancel() {
                    return Err("cancelled".into());
                }
                push_warning(
                    &mut warnings,
                    WARNING_GAME_ANALYSIS_FAILED,
                    format!("GAME analysis failed; classic curve segmentation is used: {error}"),
                );
            }
        }
        completed.set(completed.get().saturating_add(group_window_count));
        progress(completed.get(), total_windows);
    }

    Ok(GameResolution {
        outcomes,
        warnings,
        game_window_count: total_windows,
    })
}

fn mark_claimed(
    claimed: &mut [bool],
    origin_sec: f64,
    frame_period_ms: f64,
    coverage: &[(f64, f64)],
) {
    let step = frame_period_ms.max(1e-6) / 1000.0;
    let mut range_index = 0usize;
    for (index, is_claimed) in claimed.iter_mut().enumerate() {
        let time = origin_sec + index as f64 * step;
        while range_index < coverage.len() && time >= coverage[range_index].1 - 1e-9 {
            range_index += 1;
        }
        if range_index < coverage.len()
            && time >= coverage[range_index].0 - 1e-9
            && time < coverage[range_index].1 - 1e-9
        {
            *is_claimed = true;
        }
    }
}

fn index_ranges_from_intervals(
    intervals: &[(f64, f64)],
    origin_sec: f64,
    frame_period_ms: f64,
    value_count: usize,
) -> Vec<(usize, usize)> {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let max_index = value_count as f64;
    for &(start, end) in intervals {
        let start_index = (((start - origin_sec) * 1000.0 / frame_period_ms).round())
            .clamp(0.0, max_index) as usize;
        let end_index = (((end - origin_sec) * 1000.0 / frame_period_ms).round())
            .clamp(0.0, max_index) as usize;
        if end_index > start_index {
            ranges.push((start_index, end_index));
        }
    }
    ranges.sort_by_key(|&(start, end)| (start, end));
    let mut kept: Vec<(usize, usize)> = Vec::new();
    for (start, end) in ranges {
        let mut start = start;
        if let Some(last) = kept.last() {
            if start < last.1 {
                start = last.1;
            }
        }
        if end > start {
            kept.push((start, end));
        }
    }
    kept
}

fn assemble_track_candidates(
    timeline: &TimelineState,
    entry: &MidiExportTrackEntry,
    read: &PitchCurveRead,
    units: &[AudioUnit],
    outcomes: &[GameUnitOutcome],
    mode: PitchMidiSegmentationMode,
    export_slides_as_pitch_bend: bool,
) -> PitchMidiTrackCandidates {
    let fp = read.frame_period_ms.max(1e-6);
    let values = &read.values;
    let value_count = values.len();
    let has_pitch = values.iter().any(|value| *value > 0.0);
    let mut claimed = vec![false; value_count];
    let mut game_intervals: Vec<(f64, f64)> = Vec::new();

    if mode == PitchMidiSegmentationMode::Auto {
        for (unit_index, unit) in units.iter().enumerate() {
            let Some(GameUnitOutcome::Game(spans)) = outcomes.get(unit_index) else {
                continue;
            };
            let Some(clip) = timeline.clips.iter().find(|clip| clip.id == unit.clip_id) else {
                continue;
            };
            let Some(take) = clip.take(&unit.take_id) else {
                continue;
            };
            mark_claimed(&mut claimed, read.origin_sec, fp, &unit.coverage);
            let projected = projected_note_spans_from_source_spans(clip, take, spans, fp);
            for (start, end) in projected {
                for (clipped_start, clipped_end) in
                    intersect_with_ranges(start, end, &unit.coverage)
                {
                    let clipped_start = clipped_start.max(entry.start_sec);
                    let clipped_end = clipped_end.min(entry.end_sec);
                    if valid_interval(clipped_start, clipped_end) {
                        game_intervals.push((clipped_start, clipped_end));
                    }
                }
            }
        }
    }

    let game_intervals = trim_overlapping_intervals(game_intervals);
    let index_ranges =
        index_ranges_from_intervals(&game_intervals, read.origin_sec, fp, value_count);
    let mut candidates: Vec<NoteCandidate> = Vec::new();
    for (start_index, end_index) in index_ranges {
        if let Some(candidate) =
            midi_export::candidate_for_range(values, start_index, end_index, CandidateOrigin::Game)
        {
            candidates.push(candidate);
        }
    }

    let mut fallback_range_count = 0usize;
    let mut cursor = 0usize;
    while cursor < value_count {
        if claimed[cursor] {
            cursor += 1;
            continue;
        }
        let run_start = cursor;
        while cursor < value_count && !claimed[cursor] {
            cursor += 1;
        }
        let run = &values[run_start..cursor];
        if mode == PitchMidiSegmentationMode::Auto
            && run.iter().any(|value| value.is_finite() && *value > 0.0)
        {
            fallback_range_count += 1;
        }
        let legacy = midi_export::collect_legacy_candidates_with_options(
            run,
            fp,
            run_start,
            export_slides_as_pitch_bend,
        );
        candidates.extend(legacy);
    }

    candidates.sort_by(|a, b| {
        a.start_idx
            .cmp(&b.start_idx)
            .then(a.end_idx.cmp(&b.end_idx))
    });
    let game_note_count = candidates
        .iter()
        .filter(|candidate| candidate.origin == CandidateOrigin::Game)
        .count();
    let legacy_note_count = candidates
        .iter()
        .filter(|candidate| candidate.origin == CandidateOrigin::Legacy)
        .count();
    let (_, clamped) = midi_export::pitch_bend_range_semitones(&candidates);
    // 未开启「将滑音导出为弯音轮」时完全不输出弯音轮，也就不需要量程提示。
    let bend_range_clamped = export_slides_as_pitch_bend && clamped;

    PitchMidiTrackCandidates {
        has_pitch,
        frame_period_ms: fp,
        origin_sec: read.origin_sec,
        candidates,
        game_note_count,
        legacy_note_count,
        fallback_range_count,
        bend_range_clamped,
    }
}

/// 读曲线 → 规划 → GAME 绑定 → 候选装配。host 的 export 包装只负责编码与落盘。
/// `external_cancel` 是宿主传入的额外取消探针（MCP 请求取消）；App 弹窗传恒 false
/// 的闭包，只靠进程级标志。
pub(crate) fn compute_pitch_midi_candidates_with_cancel(
    timeline: &TimelineState,
    entries: &[MidiExportTrackEntry],
    mode: PitchMidiSegmentationMode,
    export_slides_as_pitch_bend: bool,
    external_cancel: &dyn Fn() -> bool,
) -> Result<PitchMidiExportCandidates, String> {
    let cancelled = || pitch_midi_export_cancelled() || external_cancel();
    let mut planned: Vec<Option<PlannedTrack>> = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        if cancelled() {
            return Err("cancelled".into());
        }
        set_pitch_midi_export_progress(STAGE_READING, index, entries.len(), None);
        match midi_export::read_pitch_for_export_with_basis(timeline, entry) {
            Ok(read) => {
                let units = if mode == PitchMidiSegmentationMode::Auto {
                    plan_audio_units(timeline, entry, &read.basis, read.frame_period_ms)
                } else {
                    Vec::new()
                };
                planned.push(Some(PlannedTrack { read, units }));
            }
            Err(_) => planned.push(None),
        }
    }
    if cancelled() {
        return Err("cancelled".into());
    }
    let resolution = if mode == PitchMidiSegmentationMode::Auto {
        Some(resolve_game_segments(timeline, &planned, external_cancel)?)
    } else {
        None
    };
    let mut warnings: Vec<PitchMidiExportWarning> = resolution
        .as_ref()
        .map(|resolution| resolution.warnings.clone())
        .unwrap_or_default();
    let game_window_count = resolution
        .as_ref()
        .map(|resolution| resolution.game_window_count)
        .unwrap_or(0);
    let mut tracks = Vec::with_capacity(entries.len());
    let mut game_note_count = 0usize;
    let mut legacy_note_count = 0usize;
    let mut fallback_range_count = 0usize;

    for (index, entry) in entries.iter().enumerate() {
        let Some(plan) = planned.get(index).and_then(Option::as_ref) else {
            tracks.push(None);
            continue;
        };
        if mode == PitchMidiSegmentationMode::Auto
            && matches!(&plan.read.basis, PitchBasis::ClipMidiNotes { .. })
        {
            push_warning(
                &mut warnings,
                WARNING_GAME_SKIPPED_PITCH_SOURCE,
                format!(
                    "{} uses MIDI pitch notes, not audio; classic segmentation is used",
                    entry.name
                ),
            );
        }
        let outcomes = resolution
            .as_ref()
            .and_then(|resolution| resolution.outcomes.get(index))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let result = assemble_track_candidates(
            timeline,
            entry,
            &plan.read,
            &plan.units,
            outcomes,
            mode,
            export_slides_as_pitch_bend,
        );
        if result.bend_range_clamped {
            push_warning(
                &mut warnings,
                WARNING_GAME_PITCH_RANGE_CLAMPED,
                format!(
                    "{} exceeds the 24-semitone pitch bend range; the bend range was clamped",
                    entry.name
                ),
            );
        }
        game_note_count += result.game_note_count;
        legacy_note_count += result.legacy_note_count;
        fallback_range_count += result.fallback_range_count;
        tracks.push(Some(result));
    }

    Ok(PitchMidiExportCandidates {
        tracks,
        warnings,
        game_note_count,
        legacy_note_count,
        fallback_range_count,
        game_window_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::midi_export::MidiExportTrackEntry;
    use crate::midi_import::MidiNoteEvent;
    use crate::pitch_analysis::{
        SyllableSpan, TakeSyllableAnalysis, SYLLABLE_ALGORITHM, SYLLABLE_ALGORITHM_VERSION,
    };
    use serde_json::json;

    fn root_timeline() -> (TimelineState, String) {
        let mut timeline = TimelineState::default();
        let root = timeline.tracks[0].id.clone();
        timeline.ensure_params_for_root(&root);
        (timeline, root)
    }

    fn add_audio_clip(
        timeline: &mut TimelineState,
        track_id: &str,
        start: f64,
        length: f64,
        source: Option<&str>,
        media_sec: f64,
        source_start: f64,
        source_end: f64,
        rate: f32,
        reversed: bool,
        loop_enabled: bool,
    ) -> String {
        let clip_id = timeline.add_clip(
            Some(track_id.to_string()),
            Some("Clip".into()),
            Some(start),
            Some(length),
            source.map(str::to_string),
        );
        let clip = timeline
            .clips
            .iter_mut()
            .find(|clip| clip.id == clip_id)
            .expect("clip inserted");
        clip.duration_frames = Some((media_sec * 48_000.0).round() as u64);
        clip.source_sample_rate = Some(48_000);
        clip.duration_sec = Some(media_sec);
        clip.source_start_sec = source_start;
        clip.source_end_sec = source_end;
        clip.playback_rate = rate;
        clip.reversed = reversed;
        clip.loop_enabled = loop_enabled;
        clip.sync_take_from_flat();
        clip_id
    }

    fn entry(
        root: &str,
        name: &str,
        start: f64,
        end: f64,
        clip_id: Option<&str>,
    ) -> MidiExportTrackEntry {
        MidiExportTrackEntry {
            track_id: root.to_string(),
            root_track_id: root.to_string(),
            name: name.to_string(),
            start_sec: start,
            end_sec: end,
            clip_id: clip_id.map(str::to_string),
        }
    }

    fn planned_for(units: Vec<AudioUnit>) -> Vec<Option<PlannedTrack>> {
        vec![Some(PlannedTrack {
            read: PitchCurveRead {
                values: vec![60.0; 200],
                frame_period_ms: 5.0,
                origin_sec: 0.0,
                basis: PitchBasis::TrackCurve,
            },
            units,
        })]
    }

    fn unit_coverage(timeline: &TimelineState, track: &MidiExportTrackEntry) -> Vec<(f64, f64)> {
        let units = plan_audio_units(timeline, track, &PitchBasis::TrackCurve, 5.0);
        union_ranges(
            units
                .iter()
                .flat_map(|unit| unit.coverage.iter().copied())
                .collect(),
        )
    }

    #[test]
    fn audio_coverage_is_projection_driven_for_plain_rate_reverse_and_loop() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            2.0,
            3.0,
            Some("C:/missing/plain.wav"),
            20.0,
            10.0,
            13.0,
            1.0,
            false,
            false,
        );
        assert_eq!(
            unit_coverage(&timeline, &entry(&root, "Lead", 0.0, 10.0, None)),
            vec![(2.0, 5.0)]
        );
        assert_eq!(
            unit_coverage(&timeline, &entry(&root, "Lead", 2.5, 4.0, None)),
            vec![(2.5, 4.0)]
        );

        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            2.0,
            2.0,
            Some("C:/missing/rate.wav"),
            20.0,
            10.0,
            14.0,
            2.0,
            false,
            false,
        );
        assert_eq!(
            unit_coverage(&timeline, &entry(&root, "Lead", 0.0, 10.0, None)),
            vec![(2.0, 4.0)]
        );

        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            2.0,
            3.0,
            Some("C:/missing/reverse.wav"),
            12.0,
            8.0,
            12.0,
            1.0,
            true,
            false,
        );
        assert_eq!(
            unit_coverage(&timeline, &entry(&root, "Lead", 0.0, 10.0, None)),
            vec![(2.0, 5.0)]
        );

        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            5.0,
            Some("C:/missing/loop.wav"),
            2.0,
            0.0,
            2.0,
            1.0,
            false,
            true,
        );
        assert_eq!(
            unit_coverage(&timeline, &entry(&root, "Lead", 0.0, 10.0, None)),
            vec![(0.0, 5.0)]
        );
    }

    #[test]
    fn source_less_and_pitch_source_clips_do_not_produce_audio_units() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            2.0,
            None,
            2.0,
            0.0,
            2.0,
            1.0,
            false,
            false,
        );
        assert!(plan_audio_units(
            &timeline,
            &entry(&root, "Lead", 0.0, 2.0, None),
            &PitchBasis::TrackCurve,
            5.0
        )
        .is_empty());

        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            2.0,
            Some("C:/missing/pitch-source.wav"),
            2.0,
            0.0,
            2.0,
            1.0,
            false,
            false,
        );
        {
            let clip = &mut timeline.clips[0];
            clip.takes[0].midi_note_data = Some(vec![MidiNoteEvent {
                start_sec: 0.0,
                end_sec: 1.0,
                note: 60.0,
                velocity: 100,
                channel: 0,
                muted: false,
                release_velocity: 0,
            }]);
        }
        assert!(plan_audio_units(
            &timeline,
            &entry(&root, "Lead", 0.0, 2.0, None),
            &PitchBasis::TrackCurve,
            5.0
        )
        .is_empty());
    }

    #[test]
    fn preview_reports_coverage_windows_and_legacy_tracks_without_running_audio() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            2.0,
            3.0,
            Some("C:/missing/preview.wav"),
            20.0,
            10.0,
            13.0,
            1.0,
            false,
            false,
        );
        let tracks = vec![
            entry(&root, "Lead", 0.0, 10.0, None),
            entry(&root, "Empty", 10.0, 12.0, None),
        ];
        let preview = preview_pitch_midi_export(&timeline, &tracks);
        assert!(preview.ok);
        assert_eq!(preview.total_sec, 12.0);
        assert_eq!(preview.audio_covered_sec, 3.0);
        assert_eq!(preview.audio_uncovered_sec, 9.0);
        assert_eq!(preview.game_unit_count, 1);
        assert_eq!(preview.legacy_unit_count, 1);
        assert_eq!(preview.game_window_count, 1);
        assert_eq!(preview.tracks.len(), 2);
        assert_eq!(preview.tracks[0].audio_covered_sec, 3.0);
        assert_eq!(preview.tracks[1].audio_uncovered_sec, 2.0);
    }

    #[test]
    fn overlapping_game_intervals_trim_without_merging_adjacent_boundaries() {
        assert_eq!(
            trim_overlapping_intervals(vec![(0.0, 1.0), (1.0, 2.0), (0.0, 1.0)]),
            vec![(0.0, 1.0), (1.0, 2.0)]
        );
        assert_eq!(
            trim_overlapping_intervals(vec![(0.0, 1.0), (0.5, 1.5), (1.5, 2.5), (3.0, 4.0),]),
            vec![(0.0, 1.0), (1.0, 1.5), (1.5, 2.5), (3.0, 4.0)]
        );
    }

    #[test]
    fn game_span_claims_the_whole_coverage_and_keeps_its_boundary() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            1.0,
            Some("C:/missing/game.wav"),
            1.0,
            0.0,
            1.0,
            1.0,
            false,
            false,
        );
        let track_entry = entry(&root, "Lead", 0.0, 1.0, None);
        let units = plan_audio_units(&timeline, &track_entry, &PitchBasis::TrackCurve, 5.0);
        assert_eq!(units.len(), 1);
        let read = PitchCurveRead {
            values: vec![60.0; 200],
            frame_period_ms: 5.0,
            origin_sec: 0.0,
            basis: PitchBasis::TrackCurve,
        };
        let result = assemble_track_candidates(
            &timeline,
            &track_entry,
            &read,
            &units,
            &[GameUnitOutcome::Game(vec![(0.2, 0.7)])],
            PitchMidiSegmentationMode::Auto,
            false,
        );
        assert_eq!(result.game_note_count, 1);
        assert_eq!(result.legacy_note_count, 0);
        assert_eq!(result.fallback_range_count, 0);
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.candidates[0].origin, CandidateOrigin::Game);
        assert_eq!(result.candidates[0].start_idx, 40);
        assert_eq!(result.candidates[0].end_idx, 140);
    }

    #[test]
    fn game_candidates_keep_notes_shorter_than_the_legacy_threshold() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            1.0,
            Some("C:/missing/short-game.wav"),
            1.0,
            0.0,
            1.0,
            1.0,
            false,
            false,
        );
        let track_entry = entry(&root, "Lead", 0.0, 1.0, None);
        let units = plan_audio_units(&timeline, &track_entry, &PitchBasis::TrackCurve, 5.0);
        let read = PitchCurveRead {
            values: vec![60.0; 200],
            frame_period_ms: 5.0,
            origin_sec: 0.0,
            basis: PitchBasis::TrackCurve,
        };
        let result = assemble_track_candidates(
            &timeline,
            &track_entry,
            &read,
            &units,
            &[GameUnitOutcome::Game(vec![(0.01, 0.03)])],
            PitchMidiSegmentationMode::Auto,
            false,
        );
        assert_eq!(result.game_note_count, 1);
        assert_eq!(result.legacy_note_count, 0);
        assert_eq!(result.candidates[0].origin, CandidateOrigin::Game);
        assert!(result.candidates[0].end_idx - result.candidates[0].start_idx < 20);
    }

    #[test]
    fn partial_coverage_uses_game_inside_and_classic_outside_without_overlap() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            0.5,
            Some("C:/missing/partial.wav"),
            0.5,
            0.0,
            0.5,
            1.0,
            false,
            false,
        );
        let track_entry = entry(&root, "Lead", 0.0, 1.0, None);
        let units = plan_audio_units(&timeline, &track_entry, &PitchBasis::TrackCurve, 5.0);
        let read = PitchCurveRead {
            values: vec![60.0; 200],
            frame_period_ms: 5.0,
            origin_sec: 0.0,
            basis: PitchBasis::TrackCurve,
        };
        let result = assemble_track_candidates(
            &timeline,
            &track_entry,
            &read,
            &units,
            &[GameUnitOutcome::Game(vec![(0.1, 0.4)])],
            PitchMidiSegmentationMode::Auto,
            false,
        );
        assert_eq!(result.game_note_count, 1);
        assert_eq!(result.legacy_note_count, 1);
        assert_eq!(result.fallback_range_count, 1);
        assert_eq!(result.candidates.len(), 2);
        assert_eq!(result.candidates[0].origin, CandidateOrigin::Game);
        assert_eq!(
            (result.candidates[0].start_idx, result.candidates[0].end_idx),
            (20, 80)
        );
        assert_eq!(result.candidates[1].origin, CandidateOrigin::Legacy);
        assert_eq!(
            (result.candidates[1].start_idx, result.candidates[1].end_idx),
            (100, 200)
        );
    }

    #[test]
    fn game_failure_or_empty_falls_back_to_the_old_algorithm_for_the_whole_coverage() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            1.0,
            Some("C:/missing/fallback.wav"),
            1.0,
            0.0,
            1.0,
            1.0,
            false,
            false,
        );
        let track_entry = entry(&root, "Lead", 0.0, 1.0, None);
        let units = plan_audio_units(&timeline, &track_entry, &PitchBasis::TrackCurve, 5.0);
        let read = PitchCurveRead {
            values: vec![60.0; 200],
            frame_period_ms: 5.0,
            origin_sec: 0.0,
            basis: PitchBasis::TrackCurve,
        };
        let result = assemble_track_candidates(
            &timeline,
            &track_entry,
            &read,
            &units,
            &[GameUnitOutcome::Fallback],
            PitchMidiSegmentationMode::Auto,
            false,
        );
        assert_eq!(result.game_note_count, 0);
        assert_eq!(result.legacy_note_count, 1);
        assert_eq!(result.fallback_range_count, 1);
        assert_eq!(result.candidates[0].origin, CandidateOrigin::Legacy);
        assert_eq!(result.candidates[0].start_idx, 0);
        assert_eq!(result.candidates[0].end_idx, 200);

        let explicit_legacy = assemble_track_candidates(
            &timeline,
            &track_entry,
            &read,
            &units,
            &[GameUnitOutcome::Game(vec![(0.1, 0.9)])],
            PitchMidiSegmentationMode::Legacy,
            false,
        );
        assert_eq!(explicit_legacy.game_note_count, 0);
        assert_eq!(explicit_legacy.legacy_note_count, 1);
        assert_eq!(explicit_legacy.fallback_range_count, 0);
    }

    #[test]
    fn slide_bend_option_reaches_legacy_candidate_assembly() {
        let (timeline, root) = root_timeline();
        let track_entry = entry(&root, "Lead", 0.0, 1.0, None);
        let mut values = vec![60.0f32; 20];
        values.extend((1..=200).map(|i| 60.0 + i as f32 * 0.04));
        values.extend(std::iter::repeat_n(68.0, 20));
        let read = PitchCurveRead {
            values,
            frame_period_ms: 5.0,
            origin_sec: 0.0,
            basis: PitchBasis::TrackCurve,
        };
        let split = assemble_track_candidates(
            &timeline,
            &track_entry,
            &read,
            &[],
            &[],
            PitchMidiSegmentationMode::Legacy,
            false,
        );
        let merged = assemble_track_candidates(
            &timeline,
            &track_entry,
            &read,
            &[],
            &[],
            PitchMidiSegmentationMode::Legacy,
            true,
        );
        assert!(split.candidates.len() > merged.candidates.len());
        assert_eq!(merged.candidates.len(), 2);
        assert!(merged
            .candidates
            .iter()
            .all(|candidate| candidate.origin == CandidateOrigin::Legacy));
        assert_eq!(
            midi_export::pitch_bend_range_semitones(&merged.candidates).0,
            8
        );
    }

    fn resolve_ok_analyzer() -> impl FnMut(
        &Path,
        &Path,
        &[(f64, f64)],
        &dyn Fn() -> bool,
        &dyn Fn(usize, usize),
    ) -> Result<Vec<Vec<GameNoteEvent>>, String> {
        |_source, _dir, windows, _cancel, _progress| {
            Ok(windows
                .iter()
                .map(|&(start, end)| {
                    vec![GameNoteEvent {
                        start_sec: start + 0.1,
                        end_sec: end - 0.1,
                        midi_note: 60.0,
                        voiced: true,
                    }]
                })
                .collect())
        }
    }

    #[test]
    fn resolve_groups_sources_reports_windows_and_returns_game_spans() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            1.0,
            Some("C:/missing/a.wav"),
            1.0,
            0.0,
            1.0,
            1.0,
            false,
            false,
        );
        add_audio_clip(
            &mut timeline,
            &root,
            2.0,
            1.0,
            Some("C:/missing/b.wav"),
            1.0,
            0.0,
            1.0,
            1.0,
            false,
            false,
        );
        let track_entry = entry(&root, "Lead", 0.0, 4.0, None);
        let units = plan_audio_units(&timeline, &track_entry, &PitchBasis::TrackCurve, 5.0);
        assert_eq!(units.len(), 2);
        let planned = planned_for(units);
        let calls = Cell::new(0usize);
        let progress_calls = Cell::new(0usize);
        let not_cancelled = || false;
        let progress = |_done: usize, _total: usize| progress_calls.set(progress_calls.get() + 1);
        let mut analyze = |_source: &Path,
                           _dir: &Path,
                           windows: &[(f64, f64)],
                           _cancel: &dyn Fn() -> bool,
                           _progress: &dyn Fn(usize, usize)|
         -> Result<Vec<Vec<GameNoteEvent>>, String> {
            calls.set(calls.get() + 1);
            resolve_ok_analyzer()(Path::new(""), Path::new(""), windows, _cancel, _progress)
        };
        let resolution = resolve_game_segments_with(
            &timeline,
            &planned,
            Some(Path::new("fake-model")),
            &not_cancelled,
            &progress,
            &mut analyze,
        )
        .expect("resolution");
        assert_eq!(calls.get(), 2);
        assert!(progress_calls.get() >= 2);
        assert_eq!(resolution.game_window_count, 2);
        assert!(resolution.warnings.is_empty());
        assert!(matches!(
            resolution.outcomes[0][0],
            GameUnitOutcome::Game(_)
        ));
        assert!(matches!(
            resolution.outcomes[0][1],
            GameUnitOutcome::Game(_)
        ));
    }

    #[test]
    fn resolve_empty_and_error_fall_back_with_warnings_and_cancel_aborts() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            1.0,
            Some("C:/missing/empty.wav"),
            1.0,
            0.0,
            1.0,
            1.0,
            false,
            false,
        );
        let track_entry = entry(&root, "Lead", 0.0, 1.0, None);
        let units = plan_audio_units(&timeline, &track_entry, &PitchBasis::TrackCurve, 5.0);
        let planned = planned_for(units);
        let not_cancelled = || false;
        let progress = |_: usize, _: usize| {};
        let mut empty = |_s: &Path,
                         _d: &Path,
                         windows: &[(f64, f64)],
                         _c: &dyn Fn() -> bool,
                         _p: &dyn Fn(usize, usize)| {
            Ok(vec![Vec::<GameNoteEvent>::new(); windows.len()])
        };
        let resolution = resolve_game_segments_with(
            &timeline,
            &planned,
            Some(Path::new("fake-model")),
            &not_cancelled,
            &progress,
            &mut empty,
        )
        .expect("empty resolution");
        assert!(resolution
            .warnings
            .iter()
            .any(|w| w.code == WARNING_GAME_EMPTY_SEGMENTATION));
        assert!(matches!(
            resolution.outcomes[0][0],
            GameUnitOutcome::Fallback
        ));

        let mut failed =
            |_s: &Path,
             _d: &Path,
             _w: &[(f64, f64)],
             _c: &dyn Fn() -> bool,
             _p: &dyn Fn(usize, usize)| { Err("boom".to_string()) };
        let resolution = resolve_game_segments_with(
            &timeline,
            &planned,
            Some(Path::new("fake-model")),
            &not_cancelled,
            &progress,
            &mut failed,
        )
        .expect("failed resolution");
        assert!(resolution
            .warnings
            .iter()
            .any(|w| w.code == WARNING_GAME_ANALYSIS_FAILED));
        assert!(matches!(
            resolution.outcomes[0][0],
            GameUnitOutcome::Fallback
        ));

        let cancelled = Cell::new(false);
        let cancel = || cancelled.get();
        let mut canceling = |_s: &Path,
                             _d: &Path,
                             _w: &[(f64, f64)],
                             _c: &dyn Fn() -> bool,
                             _p: &dyn Fn(usize, usize)| {
            cancelled.set(true);
            Err("cancelled".to_string())
        };
        assert_eq!(
            resolve_game_segments_with(
                &timeline,
                &planned,
                Some(Path::new("fake-model")),
                &cancel,
                &progress,
                &mut canceling,
            )
            .unwrap_err(),
            "cancelled"
        );
    }

    #[test]
    fn cached_game_analysis_is_reused_but_vad_is_not() {
        let (mut timeline, root) = root_timeline();
        add_audio_clip(
            &mut timeline,
            &root,
            0.0,
            1.0,
            Some("C:/missing/cache.wav"),
            1.0,
            0.0,
            1.0,
            1.0,
            false,
            false,
        );
        let track_entry = entry(&root, "Lead", 0.0, 1.0, None);
        let units = plan_audio_units(&timeline, &track_entry, &PitchBasis::TrackCurve, 5.0);
        let unit = units[0].clone();
        let planned = planned_for(units);
        let analysis = TakeSyllableAnalysis {
            algorithm: GAME_ALGORITHM.to_string(),
            algorithm_version: GAME_ALGORITHM_VERSION,
            source_digest: unit.source_digest.clone(),
            source_spans_sec: vec![SyllableSpan {
                start_sec: 0.1,
                end_sec: 0.4,
                midi_note: Some(60.0),
                event_id: None,
            }],
            analyzed_window_sec: [unit.analysis_window.0, unit.analysis_window.1],
        };
        timeline.clips[0].takes[0].syllable_analysis = Some(analysis);
        let not_cancelled = || false;
        let progress = |_: usize, _: usize| {};
        let mut never_called = |_s: &Path,
                                _d: &Path,
                                _w: &[(f64, f64)],
                                _c: &dyn Fn() -> bool,
                                _p: &dyn Fn(usize, usize)|
         -> Result<Vec<Vec<GameNoteEvent>>, String> {
            panic!("cache hit must not run inference")
        };
        let resolution = resolve_game_segments_with(
            &timeline,
            &planned,
            None,
            &not_cancelled,
            &progress,
            &mut never_called,
        )
        .expect("cached resolution");
        assert!(resolution.warnings.is_empty());
        match &resolution.outcomes[0][0] {
            GameUnitOutcome::Game(spans) => assert_eq!(spans, &vec![(0.1, 0.4)]),
            GameUnitOutcome::Fallback => panic!("expected cached game spans"),
        }

        timeline.clips[0].takes[0]
            .syllable_analysis
            .as_mut()
            .unwrap()
            .algorithm = SYLLABLE_ALGORITHM.to_string();
        timeline.clips[0].takes[0]
            .syllable_analysis
            .as_mut()
            .unwrap()
            .algorithm_version = SYLLABLE_ALGORITHM_VERSION;
        let calls = Cell::new(0usize);
        let mut analyzer = |_s: &Path,
                            _d: &Path,
                            windows: &[(f64, f64)],
                            _c: &dyn Fn() -> bool,
                            _p: &dyn Fn(usize, usize)| {
            calls.set(calls.get() + 1);
            resolve_ok_analyzer()(Path::new(""), Path::new(""), windows, _c, _p)
        };
        let resolution = resolve_game_segments_with(
            &timeline,
            &planned,
            Some(Path::new("fake-model")),
            &not_cancelled,
            &progress,
            &mut analyzer,
        )
        .expect("vad must not satisfy the GAME cache");
        assert_eq!(calls.get(), 1);
        assert!(matches!(
            resolution.outcomes[0][0],
            GameUnitOutcome::Game(_)
        ));
    }

    #[test]
    fn export_in_legacy_and_auto_without_audio_matches_and_does_not_mutate_timeline() {
        let (mut timeline, root) = root_timeline();
        let params = timeline
            .params_by_root_track
            .get_mut(&root)
            .expect("params");
        params.pitch_orig = vec![60.0; 200];
        params.pitch_edit = vec![0.0; 200];
        let before = serde_json::to_value(&timeline).unwrap();
        let dir =
            std::env::temp_dir().join(format!("hfs-pitch-midi-export-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let legacy_path = dir.join("legacy.mid");
        let auto_path = dir.join("auto.mid");
        let make_request =
            |path: &Path, mode: PitchMidiSegmentationMode| crate::midi_export::MidiExportRequest {
                output_path: path.to_string_lossy().to_string(),
                tracks: vec![entry(&root, "Lead", 0.0, 1.0, None)],
                bpm: 120.0,
                beats_per_bar: 4,
                base_scale: "C".to_string(),
                project_scale_notes: vec![],
                segmentation_mode: mode,
                export_slides_as_pitch_bend: false,
                move_export_region_to_start: false,
            };
        let legacy = crate::midi_export::export_pitch_to_midi(
            &timeline,
            make_request(&legacy_path, PitchMidiSegmentationMode::Legacy),
        );
        let auto = crate::midi_export::export_pitch_to_midi(
            &timeline,
            make_request(&auto_path, PitchMidiSegmentationMode::Auto),
        );
        assert_eq!(legacy["ok"], true, "{legacy}");
        assert_eq!(auto["ok"], true, "{auto}");
        assert_eq!(legacy["noteCount"], 1);
        assert_eq!(legacy["legacyNoteCount"], 1);
        assert_eq!(legacy["gameNoteCount"], 0);
        assert_eq!(legacy["fallbackRangeCount"], 0);
        assert_eq!(auto["legacyNoteCount"], 1);
        assert_eq!(auto["gameNoteCount"], 0);
        assert_eq!(auto["fallbackRangeCount"], 1);
        assert_eq!(
            std::fs::read(&legacy_path).unwrap(),
            std::fs::read(&auto_path).unwrap()
        );
        assert_eq!(serde_json::to_value(&timeline).unwrap(), before);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn export_request_option_turns_a_slide_into_pitch_bend() {
        let (mut timeline, root) = root_timeline();
        let mut values = vec![60.0f32; 20];
        values.extend((1..=200).map(|i| 60.0 + i as f32 * 0.04));
        values.extend(std::iter::repeat_n(68.0, 20));
        let params = timeline
            .params_by_root_track
            .get_mut(&root)
            .expect("params");
        params.pitch_orig = values;
        params.pitch_edit = vec![0.0; 240];

        let dir = std::env::temp_dir().join(format!("hfs-pitch-midi-slide-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let make_request = |path: &Path, export_slides_as_pitch_bend: bool| {
            crate::midi_export::MidiExportRequest {
                output_path: path.to_string_lossy().to_string(),
                tracks: vec![entry(&root, "Lead", 0.0, 1.2, None)],
                bpm: 120.0,
                beats_per_bar: 4,
                base_scale: "C".to_string(),
                project_scale_notes: vec![],
                segmentation_mode: PitchMidiSegmentationMode::Legacy,
                export_slides_as_pitch_bend,
                move_export_region_to_start: false,
            }
        };
        let plain = crate::midi_export::export_pitch_to_midi(
            &timeline,
            make_request(&dir.join("plain.mid"), false),
        );
        let slide = crate::midi_export::export_pitch_to_midi(
            &timeline,
            make_request(&dir.join("slide.mid"), true),
        );
        assert_eq!(plain["ok"], true, "{plain}");
        assert_eq!(slide["ok"], true, "{slide}");
        let count_pitch_bend_events = |path: &Path| -> (usize, usize) {
            let bytes = std::fs::read(path).expect("read midi");
            let smf = midly::Smf::parse(&bytes).expect("parse midi");
            let mut pitch_bends = 0usize;
            let mut controllers = 0usize;
            for track in &smf.tracks {
                for event in track {
                    if let midly::TrackEventKind::Midi { message, .. } = &event.kind {
                        match message {
                            midly::MidiMessage::PitchBend { .. } => pitch_bends += 1,
                            midly::MidiMessage::Controller { .. } => controllers += 1,
                            _ => {}
                        }
                    }
                }
            }
            (pitch_bends, controllers)
        };
        assert_eq!(
            count_pitch_bend_events(&dir.join("plain.mid")),
            (0, 0),
            "disabled slide option must not write any pitch bend data"
        );
        let (slide_bends, slide_controllers) = count_pitch_bend_events(&dir.join("slide.mid"));
        assert!(
            slide_bends > 0,
            "enabled slide option must write pitch bends"
        );
        assert_eq!(slide_controllers, 4, "enabled option writes one RPN block");
        assert!(
            plain["noteCount"].as_u64().unwrap() > slide["noteCount"].as_u64().unwrap(),
            "slide option must reduce the note count: plain={plain} slide={slide}"
        );
        assert_eq!(slide["legacyNoteCount"], slide["noteCount"]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn wide_game_candidates_raise_the_rpn_range_and_report_clamping() {
        let wide = midi_export::candidate_for_range(
            &[60.0, 61.0, 62.0, 63.0, 64.0, 65.0, 66.0],
            0,
            7,
            CandidateOrigin::Game,
        )
        .expect("wide candidate");
        let (semitones, clamped) =
            midi_export::pitch_bend_range_semitones(std::slice::from_ref(&wide));
        assert_eq!(semitones, 4);
        assert!(!clamped);
        let converter = midi_export::TempoTickConverter::new(&TimelineState::default(), 120.0);
        let events = midi_export::emit_note_events(&[wide], 5.0, 0.0, 0, &converter, true);
        let cc6 = events
            .iter()
            .find_map(|event| match &event.kind {
                midly::TrackEventKind::Midi {
                    message: midly::MidiMessage::Controller { controller, value },
                    ..
                } if controller.as_int() == 6 => Some(value.as_int()),
                _ => None,
            })
            .expect("RPN CC6");
        assert_eq!(cc6, 4);

        let extreme = midi_export::candidate_for_range(
            &[60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
            0,
            7,
            CandidateOrigin::Game,
        )
        .expect("extreme candidate");
        assert_eq!(
            midi_export::pitch_bend_range_semitones(&[extreme]),
            (24, true)
        );
    }

    #[test]
    fn preview_request_accepts_tracks_and_serializes_camel_case() {
        let request: PitchMidiExportPreviewRequest = serde_json::from_value(json!({
            "tracks": [{
                "trackId": "t1", "rootTrackId": "t1", "name": "Lead",
                "startSec": 0.0, "endSec": 1.0
            }]
        }))
        .unwrap();
        assert_eq!(request.tracks.len(), 1);
        let progress = PitchMidiExportProgress {
            active: true,
            stage: "game".into(),
            completed_windows: 1,
            total_windows: 2,
            message: None,
        };
        let value = serde_json::to_value(progress).unwrap();
        assert_eq!(value["completedWindows"], 1);
        assert_eq!(value["totalWindows"], 2);
    }
}
