// MIDI 导入命令
//
// - get_midi_tracks: 解析 MIDI 文件并返回轨道列表（供前端轨道选择面板使用）
// - read_midi_clipboard_to_memory: 读系统剪贴板的 "Standard MIDI File" 并缓存
// - import_midi_to_pitch: 将选中的 MIDI 轨道音符写入 pitch_edit
// - import_midi_as_clip / replace_midi_clip_data: 建/改"只有音符、没有音频源"的片段
//
// 【为什么这里只剩薄适配】解析、选区窗口、写曲线三步已搬进内核
// （`hifishifter_kernel::editor::midi_import`），ARA 插件跑的是同一份实现。留在
// App 侧的只有它独有的那件事：本地 MIDI 片段 —— 插件的时间线是宿主清单的投影
// （`workspace_timeline_locked` 只保留已分配 region 的 clip），造不出本地片段。

use crate::midi_import;
use crate::state::AppState;

use super::param_selection_window::SelectionFrameRange;

// 内核 MIDI 导入命令的 App 侧适配；唯一差异是剪贴板载荷缓存归谁持有。
pub(crate) use hifishifter_kernel::editor::midi_import as shared;

impl shared::MidiImportHost for AppState {
    fn clipboard_midi(&self) -> &std::sync::Mutex<std::collections::VecDeque<(String, Vec<u8>)>> {
        &self.clipboard_midi_cache
    }
}

fn midi_log(message: impl AsRef<str>) {
    log::error!("[midi_import] {}", message.as_ref());
}

/// 把前端标注的"这一步是什么"翻译成撤销历史的条目类型。
///
/// 【为什么要翻译而不是直接存 key】`HistoryOp` 是内核的封闭枚举（前端不能凭空
/// 造一个 key 写进历史文件）；这一层只做"受控映射"，未知/缺省一律落到音符编辑。
///
/// 【为什么默认是 Notes】不带 `step` 的调用方只有两类：老前端，以及内核自己的
/// 测试。它们改的都是音符，因此默认值就是最准确的那个。
fn history_op_for(
    step: Option<hifishifter_kernel::midi_edit::MidiEditStep>,
) -> crate::state::HistoryOp {
    use hifishifter_kernel::midi_edit::MidiEditStep;
    match step {
        Some(MidiEditStep::Velocity) => crate::state::HistoryOp::EditMidiVelocity,
        Some(MidiEditStep::Expression) => crate::state::HistoryOp::EditMidiExpression,
        Some(MidiEditStep::Transform) => crate::state::HistoryOp::EditMidiTransform,
        Some(MidiEditStep::Quantize) => crate::state::HistoryOp::EditMidiQuantize,
        Some(MidiEditStep::PitchSource) => crate::state::HistoryOp::EditMidiPitchSource,
        Some(MidiEditStep::Notes) | None => crate::state::HistoryOp::EditMidiNotes,
    }
}

fn error_payload(error: &str) -> crate::models::TimelineStatePayload {
    crate::models::TimelineStatePayload {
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
        missing_files: Some(vec![error.to_string()]),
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
    }
}

/// 读取 MIDI 文件（或剪贴板缓存）并返回轨道摘要列表。
pub(super) fn get_midi_tracks(
    state: &AppState,
    midi_path: String,
    clipboard_guid: Option<String>,
) -> serde_json::Value {
    shared::get_midi_tracks(state, midi_path, clipboard_guid)
}

/// 从系统剪贴板读取 "Standard MIDI File" 格式数据，存入内存缓存并解析。
///
/// 平台读取留在 `reaper_clipboard`（App 与插件共用 `hifishifter-clipboard`），
/// 解析、GUID 与缓存全在共享内核里。
pub(super) fn read_midi_clipboard_to_memory(state: &AppState) -> serde_json::Value {
    shared::read_midi_clipboard_to_memory(
        state,
        crate::commands::reaper_clipboard::read_midi_clipboard(),
    )
}

/// 剪贴板 MIDI 载荷的消费与来源解析都在共享内核里；这里只留调用别名，
/// 免得 `import_midi_as_clip` / `replace_midi_clip_data` 到处写长路径。
use shared::{resolve_midi_source, set_project_bpm_syncing_tempo_map, take_clipboard_midi};

/// 将 MIDI 文件中指定轨道的音符写入当前选中根轨的 pitch_edit。
///
/// 语义（BPM 回退、选区对齐、多选区掩码回滚）全部在内核共享实现里；这里只把
/// Tauri 的位置参数装成请求体。
pub(super) fn import_midi_to_pitch(
    state: &AppState,
    midi_path: String,
    track_indices: Vec<usize>,
    selection_ranges: Option<Vec<SelectionFrameRange>>,
    fill_gaps: Option<bool>,
    note_bpm_mode: Option<String>,
    specified_bpm: Option<f64>,
    import_midi_bpm_as_project: Option<bool>,
    clipboard_guid: Option<String>,
    close_leading_gap: Option<bool>,
) -> serde_json::Value {
    shared::import_midi_to_pitch(
        state,
        shared::ImportMidiToPitchRequest {
            midi_path,
            track_indices,
            selection_ranges,
            fill_gaps,
            note_bpm_mode,
            specified_bpm,
            import_midi_bpm_as_project,
            clipboard_guid,
            close_leading_gap,
        },
    )
}

/// 把一条 MIDI 片段按**原始文件里的轨道**拆成多条。
///
/// 【为什么重读文件而不是按音符分组】多轨合并之后，音符没有"来自第几条轨道"
/// 的标记；而拆分要重建的不仅是音符，还有每条轨道的名字、tempo/拍号、角色。
/// 片段在 Take 上保留了 `source_path`（见 `MidiTakeData::source_path`），
/// 这里用**同一个解析器**重读 —— 结果与"当初不合并、逐轨导入"逐字相同。
///
/// 第一段留在原轨道，其余各建一条新轨道（与导入时多轨不合并的行为同构）。
pub(super) fn split_midi_clip_tracks(
    state: &AppState,
    clip_id: String,
    track_indices: Vec<usize>,
) -> crate::models::TimelineStatePayload {
    let (source_path, start_sec, track_id, clip_name, pitch_source, project_bpm) = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        let Some(clip) = tl.clips.iter().find(|clip| clip.id == clip_id) else {
            return error_payload("clip_not_found");
        };
        let Some(take) = clip.midi_take.as_ref() else {
            return error_payload("not_midi_item");
        };
        if take.source_path.trim().is_empty() {
            return error_payload("midi_split_source_missing");
        }
        (
            take.source_path.clone(),
            clip.start_sec,
            clip.track_id.clone(),
            clip.name.clone(),
            take.pitch_source,
            tl.bpm,
        )
    };

    let (parse_result, _) =
        match resolve_midi_source(state, Some(&source_path), None, Some(project_bpm)) {
            Ok(value) => value,
            Err(error) => return error_payload(&error),
        };
    let indices: Vec<usize> = if track_indices.is_empty() {
        (0..parse_result.track_data.len()).collect()
    } else {
        track_indices
            .iter()
            .copied()
            .filter(|index| *index < parse_result.track_data.len())
            .collect()
    };
    if indices.is_empty() {
        return error_payload("no_notes_in_track");
    }

    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMidi);

    let mut created_clip_ids: Vec<String> = Vec::new();
    let mut current_track_id = Some(track_id);
    for (position, &index) in indices.iter().enumerate() {
        let mut data = parse_result.track_data[index].clone();
        if data.notes.is_empty() {
            continue;
        }
        // 这里是"按轨道拆分"：新片段原样继承源 take 的来源状态（开关 + 规则）。
        data.pitch_source = pitch_source;
        data.preview.enabled = !pitch_source.enabled;
        let track_label = if data.name.trim().is_empty() {
            clip_name.clone()
        } else {
            format!("{} - {}", clip_name, data.name)
        };
        if position > 0 {
            current_track_id = Some(tl.add_track(Some(track_label.clone()), None, None));
        }
        let length = data.effective_length_sec().max(0.1);
        let new_clip_id = tl.add_clip(
            current_track_id.clone(),
            Some(track_label),
            Some(start_sec),
            Some(length),
            None,
        );
        if let Some(clip) = tl.clips.iter_mut().find(|clip| clip.id == new_clip_id) {
            clip.pitch_range = Some(crate::models::PitchRange {
                min: data.notes.iter().fold(127.0f32, |m, note| m.min(note.note)),
                max: data.notes.iter().fold(0.0f32, |m, note| m.max(note.note)),
            });
            clip.color = if pitch_source.enabled {
                "cyan".to_string()
            } else {
                "blue".to_string()
            };
            clip.source_path = None;
            clip.source_path_relative = None;
            clip.set_midi_take(data);
        }
        created_clip_ids.push(new_clip_id);
    }

    if created_clip_ids.is_empty() {
        return error_payload("no_notes_in_track");
    }
    // 拆分 = 用 N 条替换 1 条。按 id 移除，避免按位置误删刚建出的片段。
    tl.clips.retain(|clip| clip.id != clip_id);
    if tl.selected_clip_id.as_deref() == Some(clip_id.as_str()) {
        tl.selected_clip_id = created_clip_ids.first().cloned();
    }
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.created_clip_ids = Some(created_clip_ids);
    payload.project = Some(state.project_meta_payload());
    payload
}

/// 导入 MIDI 文件为时间线上的 MIDI clip（无音频源）。
///
/// 创建一个特殊的 clip，其中 `source_path` 为 None，`midi_note_data` 包含
/// 从 MIDI 文件提取的音符事件。clip 的长度由 MIDI 中最后一个音符的结束时间决定。
///
/// 返回完整的 timeline state payload，以便前端更新 Redux store。
/// 一次 MIDI tempo map 导入的**计划**（还没写任何状态）。
struct MidiTempoMapImportPlan {
    points: Option<Vec<crate::state::TempoPointData>>,
    /// 这次导入会不会真的改工程 —— 调用方据此决定要不要打撤销快照。
    will_change: bool,
}

/// 计算一次 MIDI tempo map 导入会得到什么（只读 `tl` 的现状，不写）。
///
/// 【为什么与写入分开】`checkpoint_timeline` 必须拿到**改动前**的时间线快照，而
/// 「这次导入会不会改工程」要算完才知道 —— 先算、一次快照、再写，才能保证
/// 「一次导入 = 一个撤销步」。
fn plan_midi_tempo_map_import(
    parse_result: &midi_import::MidiParseResult,
    import_midi_tempo: Option<bool>,
    import_midi_time_signature: Option<bool>,
    import_midi_key_signature: Option<bool>,
    tl: &crate::state::TimelineState,
    project_beats_per_bar: u32,
    project_time_signature_denominator: u32,
) -> MidiTempoMapImportPlan {
    let points = midi_import::build_tempo_map_points_from_midi(
        parse_result,
        import_midi_tempo.unwrap_or(true),
        import_midi_time_signature.unwrap_or(true),
        import_midi_key_signature.unwrap_or(false),
        tl.bpm,
        project_beats_per_bar,
        // 工程拍号分母透传：MIDI 无拍号事件时回退到工程基准
        // （否则 6/8 等工程会被静默重置为 6/4）。
        project_time_signature_denominator,
    );
    let will_change = match &points {
        Some(pts) => {
            let has_change = pts.iter().any(|p| p.position_sec > 1e-9) || pts.len() > 1;
            if has_change {
                true
            } else {
                // 无 0 之后的变化：工程基准值（BPM/拍号）是否与现状不同。
                pts.first()
                    .map(|first| {
                        (tl.bpm - first.bpm.clamp(10.0, 960.0)).abs() > 1e-9
                            || project_beats_per_bar != first.numerator.unwrap_or(4).clamp(1, 32)
                            || project_time_signature_denominator != first.denominator.unwrap_or(4)
                    })
                    .unwrap_or(false)
            }
        }
        None => tl.tempo_map.is_some(),
    };
    MidiTempoMapImportPlan {
        points,
        will_change,
    }
}

/// 把一份已经算好的 MIDI tempo map 导入计划写进时间线与工程（**不再打撤销点**）。
///
/// 与 `plan_midi_tempo_map_import` 成对：调用方先算计划、`checkpoint_timeline` 一次，
/// 再调本函数写入。`import_midi_as_clip`（旧路径）与 `import_midi_as_take`（统一
/// 导入路径）共用这一段 —— 速度映射的语义只能有一个实现。
fn apply_midi_tempo_map_import(
    state: &AppState,
    tl: &mut crate::state::TimelineState,
    plan: MidiTempoMapImportPlan,
) {
    // 无变化分支把 0 位置点的音阶（调号）应用到工程时可能改变工程音阶；
    // render_scale_signature 会覆盖该情况，无需单独跟踪 project_scale_changed。
    match plan.points {
        Some(points) => {
            let has_change = points.iter().any(|p| p.position_sec > 1e-9) || points.len() > 1;
            if has_change {
                tl.tempo_map = Some(points);
                tl.normalize_tempo_map();
                // 初始点即工程基准记录：音阶为空时物化为工程音阶。
                {
                    let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(first_points) = tl.tempo_map.as_mut() {
                        if let Some(first) = first_points.first_mut() {
                            if first.scale.is_none() {
                                first.scale = Some(crate::state::tempo_scale_data_from_project(&p));
                            }
                        }
                    }
                }
                // 同步工程基准 BPM / 拍号 / 音阶（含导入的调号，与
                // set_timeline_tempo_map 的双向同步约定一致）。
                {
                    let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
                    state.sync_project_record_from_tempo_map(tl, &mut p);
                }
                midi_log(format!(
                    "midi tempo map imported with {} points",
                    tl.tempo_map.as_ref().map(|p| p.len()).unwrap_or(0)
                ));
            } else {
                // 无 0 之后的变化：仅把 0 位置点的参数应用到工程基准（速度/拍号/音阶）。
                if let Some(first) = points.first() {
                    tl.bpm = first.bpm.clamp(10.0, 960.0);
                    if let Ok(mut p) = state.project.lock() {
                        p.beats_per_bar = first.numerator.unwrap_or(4).clamp(1, 32);
                        p.time_signature_denominator = first.denominator.unwrap_or(4);
                        if let Some(scale) = first.scale.as_ref() {
                            if let Some(key) = scale.key.as_deref() {
                                let key = key.to_string();
                                tl.project_scale_notes = crate::state::scale_notes_for_key(&key)
                                    .unwrap_or_else(|| vec![0, 2, 4, 5, 7, 9, 11]);
                                p.base_scale = key;
                                p.use_custom_scale = false;
                                p.custom_scale = None;
                                p.dirty = true;
                            }
                        }
                        p.dirty = true;
                    }
                    // 本分支不走 checkpoint_timeline（无撤销步），但 BPM/拍号/音阶
                    // 已写进时间线与工程：保存流程靠 timeline_version 判断「快照
                    // 之后内容有没有变」，这里不递增会让该窗口内的保存误清 dirty。
                    state.bump_timeline_version();
                }
                tl.tempo_map = None;
                midi_log("no tempo map change (initial values applied to project)");
            }
        }
        None => {
            tl.tempo_map = None;
            midi_log("no tempo map events found; cleared");
        }
    }
}

pub(super) fn import_midi_as_clip(
    state: &AppState,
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
    midi_log(format!(
        "import_midi_as_clip: path={} clipboard_guid={:?} track_indices={:?} track_id={:?} start_sec={:.3} fill_gaps={:?} multi_track_merge={:?} note_bpm_mode={:?} specified_bpm={:?} import_midi_bpm_as_project={:?} close_leading_gap={:?} import_as_tempo_map={:?} import_tempo={:?} import_ts={:?} import_key={:?}",
        midi_path, clipboard_guid, track_indices, track_id, start_sec, fill_gaps, multi_track_merge, note_bpm_mode, specified_bpm, import_midi_bpm_as_project, close_leading_gap, import_midi_as_tempo_map, import_midi_tempo, import_midi_time_signature, import_midi_key_signature
    ));

    // 先短暂锁定读取 bpm / 拍号；MIDI 磁盘解析放在锁外 —— 本命令是同步命令
    // （主线程），持锁解析会在阻塞主线程的同时冻结所有其他命令与 UI 轮询。
    let (project_bpm, project_beats_per_bar, project_time_signature_denominator) = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        let bpm = tl.bpm;
        let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        (bpm, p.beats_per_bar, p.time_signature_denominator)
    };

    let (mut parse_result, source_stem) = match resolve_midi_source(
        state,
        Some(&midi_path).filter(|s| !s.is_empty()),
        clipboard_guid.as_deref(),
        Some(project_bpm),
    ) {
        Ok((r, stem)) => (r, stem),
        Err(e) => {
            midi_log(format!("import_midi_as_clip: parse_error={}", e));
            return error_payload(&e);
        }
    };

    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());

    let file_stem = source_stem.unwrap_or_else(|| "MIDI".to_string());

    let initial_bpm = parse_result.initial_bpm;

    // ── BPM 导入与重映射 ──
    let import_as_project = import_midi_bpm_as_project.unwrap_or(false);
    if import_as_project {
        set_project_bpm_syncing_tempo_map(&mut tl, initial_bpm);
        midi_log(format!(
            "import_midi_as_clip: set_project_bpm from {project_bpm} to {initial_bpm}"
        ));
    }

    let mode = note_bpm_mode.as_deref().unwrap_or("midi");
    let target_bpm: Option<f64> = match mode {
        "project" => {
            if import_as_project {
                None // 工程 BPM 已设为 MIDI BPM，视为"MIDI 自身 BPM"
            } else {
                Some(project_bpm)
            }
        }
        "specified" => specified_bpm.filter(|&b| b > 0.0 && b.is_finite()),
        _ => None, // "midi" 模式：不重映射
    };

    // 应用 BPM 重映射到所有轨道的音符
    if let Some(tbpm) = target_bpm {
        let scale = initial_bpm / tbpm;
        midi_log(format!(
            "import_midi_as_clip: bpm_remap initial_bpm={initial_bpm:.2} target_bpm={tbpm:.2} scale={scale:.6}"
        ));
        for track_notes in &mut parse_result.track_notes {
            for note in track_notes {
                note.start_sec *= scale;
                note.end_sec *= scale;
            }
        }
    }

    // ── 导入为 Tempo Map（替换工程现有 Tempo Map） ──
    // 【一次导入 = 一个撤销步】tempo map 与建片段共用同一次快照：先算「会不会变」，
    // 在**第一次写**之前 checkpoint 一次；片段建好之后不再重复打点。
    let tempo_map_plan = import_midi_as_tempo_map.unwrap_or(false).then(|| {
        plan_midi_tempo_map_import(
            &parse_result,
            import_midi_tempo,
            import_midi_time_signature,
            import_midi_key_signature,
            &tl,
            project_beats_per_bar,
            project_time_signature_denominator,
        )
    });
    let mut tempo_checkpointed = false;
    if let Some(plan) = tempo_map_plan.as_ref() {
        if plan.will_change {
            state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMidi);
            tempo_checkpointed = true;
        }
    }
    if let Some(plan) = tempo_map_plan {
        let render_scale_signature_before = tl.render_scale_signature();
        apply_midi_tempo_map_import(state, &mut tl, plan);
        let render_scale_signature_after = tl.render_scale_signature();
        if render_scale_signature_before != render_scale_signature_after {
            for clip in &tl.clips {
                crate::synth_clip_cache::invalidate_clip_all_caches(&clip.id);
            }
            if let Some(handle) = state.app_handle.get() {
                crate::commands::playback::request_background_render(handle);
            }
        }
    }

    let fill = fill_gaps.unwrap_or(false);
    let multi = multi_track_merge.unwrap_or(true);
    let close_gap = close_leading_gap.unwrap_or(true);

    if multi {
        // ── 合并模式：将所有选中轨道的音符合并为单个 clip ──
        let notes: Vec<midi_import::MidiNoteEvent> = {
            let mut all: Vec<_> = if track_indices.is_empty() {
                parse_result.track_notes.into_iter().flatten().collect()
            } else {
                track_indices
                    .iter()
                    .filter_map(|&idx| parse_result.track_notes.get(idx))
                    .flatten()
                    .cloned()
                    .collect()
            };
            all.sort_by(|a, b| {
                a.start_sec
                    .partial_cmp(&b.start_sec)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            all
        };

        if notes.is_empty() {
            midi_log("import_midi_as_clip: no_notes");
            return error_payload("no_notes_in_track");
        }

        let last_end = notes.iter().map(|n| n.end_sec).fold(0.0f64, f64::max);

        let first_start = notes
            .iter()
            .map(|n| n.start_sec)
            .fold(f64::INFINITY, f64::min);
        let length_sec = if close_gap {
            (last_end - first_start).max(0.1)
        } else {
            last_end.max(0.1)
        };
        let normalized_notes: Vec<midi_import::MidiNoteEvent> = notes
            .into_iter()
            .map(|n| midi_import::MidiNoteEvent {
                start_sec: if close_gap {
                    n.start_sec - first_start
                } else {
                    n.start_sec
                },
                end_sec: if close_gap {
                    n.end_sec - first_start
                } else {
                    n.end_sec
                },
                note: n.note,
                velocity: n.velocity,
                channel: n.channel,
                muted: false,
                release_velocity: 0,
            })
            .collect();

        let pitch_range = {
            let min_note = normalized_notes.iter().fold(127.0f32, |m, n| m.min(n.note));
            let max_note = normalized_notes.iter().fold(0.0f32, |m, n| m.max(n.note));
            Some(crate::models::PitchRange {
                min: min_note,
                max: max_note,
            })
        };

        if !tempo_checkpointed {
            state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMidi);
        }

        let clip_id = tl.add_clip(
            track_id,
            Some(file_stem),
            Some(start_sec),
            Some(length_sec),
            None,
        );

        if let Some(clip) = tl.clips.iter_mut().find(|c| c.id == clip_id) {
            clip.set_pitch_reference_notes(normalized_notes, fill);
            clip.pitch_range = pitch_range;
            clip.color = "cyan".to_string();
            clip.source_path = None;
            clip.source_path_relative = None;
        }

        midi_log(format!(
            "import_midi_as_clip: created clip_id={} length_sec={:.3} notes={}",
            clip_id,
            length_sec,
            tl.clips
                .iter()
                .find(|c| c.id == clip_id)
                .and_then(|c| c.midi_note_data.as_ref())
                .map(|n| n.len())
                .unwrap_or(0)
        ));

        let root_track_id = tl.resolve_root_track_id(
            &tl.clips
                .iter()
                .find(|c| c.id == clip_id)
                .map(|c| c.track_id.clone())
                .unwrap_or_default(),
        );
        tl.sync_clip_takes_from_flat();
        state.audio_engine.update_timeline(tl.clone());
        let mut payload = state.timeline_payload(&tl);
        payload.created_clip_ids = Some(vec![clip_id]);
        payload.project = Some(state.project_meta_payload());
        drop(tl);
        if let Some(root) = root_track_id {
            crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
        }
        payload
    } else {
        // ── 非合并模式：每条轨道独立处理，重叠音符拆分为不同 clip ──
        let resolved_indices: Vec<usize> = if track_indices.is_empty() {
            (0..parse_result.track_notes.len()).collect()
        } else {
            track_indices
                .iter()
                .filter(|&&idx| idx < parse_result.track_notes.len())
                .copied()
                .collect()
        };

        if resolved_indices.is_empty() {
            midi_log("import_midi_as_clip: no_tracks");
            return error_payload("no_notes_in_track");
        }

        if !tempo_checkpointed {
            state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMidi);
        }

        let mut created_clip_ids: Vec<String> = vec![];
        let mut created_track_ids: Vec<String> = vec![];
        let mut current_track_id = track_id;

        for (ti, &track_idx) in resolved_indices.iter().enumerate() {
            let track_notes = &parse_result.track_notes[track_idx];
            if track_notes.is_empty() {
                continue;
            }

            let track_info = &parse_result.tracks[track_idx];
            let track_name = if track_info.name.is_empty() {
                format!("Track {}", track_idx + 1)
            } else {
                track_info.name.clone()
            };

            let groups = midi_import::split_notes_into_non_overlapping_groups(track_notes);

            for (gi, group) in groups.iter().enumerate() {
                if group.is_empty() {
                    continue;
                }

                if current_track_id.is_none() {
                    let new_id = tl.add_track(Some(file_stem.clone()), None, None);
                    created_track_ids.push(new_id.clone());
                    current_track_id = Some(new_id);
                }

                let first_start = group
                    .iter()
                    .map(|n| n.start_sec)
                    .fold(f64::INFINITY, f64::min);
                let last_end = group.iter().map(|n| n.end_sec).fold(0.0f64, f64::max);
                let normalized: Vec<midi_import::MidiNoteEvent> = group
                    .iter()
                    .map(|n| midi_import::MidiNoteEvent {
                        start_sec: if close_gap {
                            n.start_sec - first_start
                        } else {
                            n.start_sec
                        },
                        end_sec: if close_gap {
                            n.end_sec - first_start
                        } else {
                            n.end_sec
                        },
                        note: n.note,
                        velocity: n.velocity,
                        channel: n.channel,
                        muted: false,
                        release_velocity: 0,
                    })
                    .collect();

                let pitch_range = {
                    let min_note = normalized.iter().fold(127.0f32, |m, n| m.min(n.note));
                    let max_note = normalized.iter().fold(0.0f32, |m, n| m.max(n.note));
                    Some(crate::models::PitchRange {
                        min: min_note,
                        max: max_note,
                    })
                };

                let clip_name = if groups.len() > 1 {
                    format!("{} - {} #{}", file_stem, track_name, gi + 1)
                } else {
                    format!("{} - {}", file_stem, track_name)
                };

                let clip_id = tl.add_clip(
                    current_track_id.clone(),
                    Some(clip_name),
                    Some(start_sec),
                    Some(if close_gap {
                        (last_end - first_start).max(0.1)
                    } else {
                        last_end.max(0.1)
                    }),
                    None,
                );

                if let Some(clip) = tl.clips.iter_mut().find(|c| c.id == clip_id) {
                    clip.set_pitch_reference_notes(normalized, fill);
                    clip.pitch_range = pitch_range;
                    clip.color = "cyan".to_string();
                    clip.source_path = None;
                    clip.source_path_relative = None;
                }

                created_clip_ids.push(clip_id);

                if gi + 1 < groups.len() {
                    let insert_pos = current_track_id
                        .as_ref()
                        .and_then(|tid| tl.tracks.iter().position(|t| t.id == *tid))
                        .map(|pos| pos + 1);
                    let new_name = if groups.len() > 1 {
                        format!("{} - {} #{}", file_stem, track_name, gi + 2)
                    } else {
                        format!("{} - {}", file_stem, track_name)
                    };
                    let new_id = tl.add_track(Some(new_name), None, insert_pos);
                    created_track_ids.push(new_id.clone());
                    current_track_id = Some(new_id);
                }
            }

            if ti + 1 < resolved_indices.len() {
                let insert_pos = current_track_id
                    .as_ref()
                    .and_then(|tid| tl.tracks.iter().position(|t| t.id == *tid))
                    .map(|pos| pos + 1);
                let new_id = tl.add_track(Some(file_stem.clone()), None, insert_pos);
                created_track_ids.push(new_id.clone());
                current_track_id = Some(new_id);
            }
        }

        midi_log(format!(
            "import_midi_as_clip: multi_track_merge=false created_clips={} created_tracks={}",
            created_clip_ids.len(),
            created_track_ids.len()
        ));

        // Auto-group all created pitch reference clips when multi_track_merge is disabled
        if created_clip_ids.len() >= 2 {
            tl.group_clips(&created_clip_ids);
        }

        let mut root_track_ids: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for clip_id in &created_clip_ids {
            if let Some(clip) = tl.clips.iter().find(|c| c.id == *clip_id) {
                if let Some(root) = tl.resolve_root_track_id(&clip.track_id) {
                    root_track_ids.insert(root);
                }
            }
        }
        tl.sync_clip_takes_from_flat();
        state.audio_engine.update_timeline(tl.clone());
        let mut payload = state.timeline_payload(&tl);
        payload.created_clip_ids = Some(created_clip_ids);
        payload.created_track_ids = Some(created_track_ids);
        payload.project = Some(state.project_meta_payload());
        drop(tl);
        for root in &root_track_ids {
            crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, root);
        }

        if let Some(ref guid) = clipboard_guid {
            if !guid.is_empty() {
                take_clipboard_midi(state, guid);
            }
        }

        payload
    }
}

/// 替换指定 MIDI clip 的音符数据。
///
/// 导入 MIDI 为真正的 Take 级 MIDI 内容（MIDI Take 或音高参考角色）。
///
/// 与旧的 import_midi_as_clip 分开：旧路径把音符压成 pitch reference 的单线，
/// 本路径保留复调/通道/力度/弯音/CC，写进 ClipTake.midi_take。
pub(super) fn import_midi_as_take(
    state: &AppState,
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
    let (project_bpm, project_beats_per_bar, project_time_signature_denominator) = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        (tl.bpm, p.beats_per_bar, p.time_signature_denominator)
    };
    let (mut parse_result, source_stem) = match resolve_midi_source(
        state,
        Some(&midi_path).filter(|s| !s.is_empty()),
        clipboard_guid.as_deref(),
        Some(project_bpm),
    ) {
        Ok(value) => value,
        Err(error) => return error_payload(&error),
    };
    let initial_bpm = parse_result.initial_bpm;
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let import_as_project = import_midi_bpm_as_project.unwrap_or(false);
    if import_as_project {
        set_project_bpm_syncing_tempo_map(&mut tl, initial_bpm);
    }
    let target_bpm = match note_bpm_mode.as_deref().unwrap_or("midi") {
        "project" if !import_as_project => Some(project_bpm),
        "specified" => specified_bpm.filter(|b| b.is_finite() && *b > 0.0),
        _ => None,
    };
    if let Some(target) = target_bpm {
        let scale = initial_bpm / target;
        if scale.is_finite() && scale > 0.0 {
            for data in &mut parse_result.track_data {
                data.scale_time(scale);
            }
        }
    }
    /*
     * 记录来源文件：多轨合并之后，"按轨道拆分"只能重读原始文件 —— 音符本身
     * 没有轨道标记。剪贴板来源没有路径，保持空串（拆分入口据此不出现）。
     */
    let source_path = if !midi_path.is_empty() && clipboard_guid.is_none() {
        midi_path.clone()
    } else {
        String::new()
    };
    for data in &mut parse_result.track_data {
        data.source_path = source_path.clone();
    }

    /*
     * 【为什么默认**不是**音高来源】来源是一个派生规则，不是导入的副作用 ——
     * 与 `MIDI_DIRECT_IMPORT.midiPitchSource` 一致。此前缺省是 true，调用方只要
     * 漏传就回到「导入即成为音高来源」的旧行为。想要来源，用户在片段右键里打开。
     */
    let pitch_source = midi_pitch_source
        .unwrap_or(false)
        .then(crate::midi_take::PitchSourceOptions::default);
    let close_gap = close_leading_gap.unwrap_or(pitch_source.is_some());
    let merge = multi_track_merge.unwrap_or(true);
    let indices: Vec<usize> = if track_indices.is_empty() {
        (0..parse_result.track_data.len()).collect()
    } else {
        track_indices
            .iter()
            .copied()
            .filter(|index| *index < parse_result.track_data.len())
            .collect()
    };
    if indices.is_empty() {
        return error_payload("no_notes_in_track");
    }
    let file_stem = source_stem.unwrap_or_else(|| "MIDI".to_string());
    // 【一次导入 = 一个撤销步】tempo map 与建片段共用同一次快照：先算计划，
    // 在第一次写之前 checkpoint 一次，随后写 tempo map、再建片段。
    let tempo_map_plan = import_midi_as_tempo_map.unwrap_or(false).then(|| {
        plan_midi_tempo_map_import(
            &parse_result,
            import_midi_tempo,
            import_midi_time_signature,
            import_midi_key_signature,
            &tl,
            project_beats_per_bar,
            project_time_signature_denominator,
        )
    });
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMidi);
    if let Some(plan) = tempo_map_plan {
        let render_scale_signature_before = tl.render_scale_signature();
        apply_midi_tempo_map_import(state, &mut tl, plan);
        if render_scale_signature_before != tl.render_scale_signature() {
            for clip in &tl.clips {
                crate::synth_clip_cache::invalidate_clip_all_caches(&clip.id);
            }
            if let Some(handle) = state.app_handle.get() {
                crate::commands::playback::request_background_render(handle);
            }
        }
    }

    let mut created_clip_ids = Vec::new();
    let mut created_track_ids = Vec::new();
    let mut current_track_id = track_id;
    if merge {
        let mut merged = crate::midi_take::MidiTakeData::default();
        for &index in &indices {
            let data = parse_result.track_data[index].clone();
            if data.notes.is_empty() {
                continue;
            }
            merged.merge_from(&data, 0.0);
        }
        if merged.notes.is_empty() {
            return error_payload("no_notes_in_track");
        }
        if close_gap {
            merged.trim_leading_silence();
        }
        merged.pitch_source = pitch_source.map_or_else(
            Default::default,
            crate::midi_take::PitchSourceState::enabled_with,
        );
        merged.source_path = source_path.clone();
        merged.preview.enabled = pitch_source.is_none();
        let length = merged.effective_length_sec().max(0.1);
        let clip_id = tl.add_clip(
            current_track_id.clone(),
            Some(file_stem.clone()),
            Some(start_sec),
            Some(length),
            None,
        );
        if let Some(clip) = tl.clips.iter_mut().find(|clip| clip.id == clip_id) {
            clip.set_midi_take(merged.clone());
            clip.pitch_range = Some(crate::models::PitchRange {
                min: merged.notes.iter().fold(127.0f32, |m, n| m.min(n.note)),
                max: merged.notes.iter().fold(0.0f32, |m, n| m.max(n.note)),
            });
            clip.color = if pitch_source.is_some() {
                "cyan".to_string()
            } else {
                "blue".to_string()
            };
            clip.source_path = None;
            clip.source_path_relative = None;
        }
        created_clip_ids.push(clip_id);
    } else {
        for (position, &index) in indices.iter().enumerate() {
            let mut data = parse_result.track_data[index].clone();
            data.pitch_source = pitch_source.map_or_else(
                Default::default,
                crate::midi_take::PitchSourceState::enabled_with,
            );
            data.preview.enabled = pitch_source.is_none();
            if data.notes.is_empty() {
                continue;
            }
            if close_gap {
                data.trim_leading_silence();
            }
            if position > 0 {
                current_track_id = Some(tl.add_track(Some(file_stem.clone()), None, None));
                if let Some(id) = current_track_id.clone() {
                    created_track_ids.push(id);
                }
            }
            let length = data.effective_length_sec().max(0.1);
            let name = if data.name.trim().is_empty() {
                file_stem.clone()
            } else {
                format!("{} - {}", file_stem, data.name)
            };
            let clip_id = tl.add_clip(
                current_track_id.clone(),
                Some(name),
                Some(start_sec),
                Some(length),
                None,
            );
            if let Some(clip) = tl.clips.iter_mut().find(|clip| clip.id == clip_id) {
                clip.set_midi_take(data.clone());
                clip.pitch_range = Some(crate::models::PitchRange {
                    min: data.notes.iter().fold(127.0f32, |m, n| m.min(n.note)),
                    max: data.notes.iter().fold(0.0f32, |m, n| m.max(n.note)),
                });
                clip.color = if pitch_source.is_some() {
                    "cyan".to_string()
                } else {
                    "blue".to_string()
                };
                clip.source_path = None;
                clip.source_path_relative = None;
            }
            created_clip_ids.push(clip_id);
        }
    }
    if created_clip_ids.is_empty() {
        return error_payload("no_notes_in_track");
    }
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.created_clip_ids = Some(created_clip_ids);
    payload.created_track_ids = Some(created_track_ids);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if let Some(ref guid) = clipboard_guid {
        if !guid.is_empty() {
            take_clipboard_midi(state, guid);
        }
    }
    payload
}

/// 读取编辑器所需的完整 MIDI 快照（含 expression / tempo map）。
pub(super) fn get_midi_take(
    state: &AppState,
    clip_id: String,
    take_id: Option<String>,
) -> serde_json::Value {
    let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    match tl.midi_take_snapshot(&clip_id, take_id.as_deref()) {
        Ok(snapshot) => serde_json::json!({"ok": true, "snapshot": snapshot}),
        Err(error) => serde_json::json!({"ok": false, "error": error}),
    }
}

/// 提交一次 MIDI 编辑（一次手势 = 一次历史）。
///
/// 先在不改状态的前提下跑一遍纯函数 patch：失败（哈希冲突 / 下标越界）不会
/// 留下一个空的撤销步。成功后才 checkpoint，再写回。
pub(super) fn edit_midi_take(
    state: &AppState,
    clip_id: String,
    take_id: Option<String>,
    patch: serde_json::Value,
) -> serde_json::Value {
    /*
     * 【失败也要回快照】前端按"回包里有没有 snapshot"决定下一步：有快照 =
     * 内容在别处变了，可以把这笔编辑重基上去；没有快照 = 完全不知道发生了什么。
     * 曾经每条失败路径都不带快照，于是前端那个"没有快照"的分支把**所有**失败
     * 都静默丢掉了 —— 用户点确定之后既不成功、也没有任何提示。
     */
    let patch: crate::midi_edit::MidiEditPatch = match serde_json::from_value(patch) {
        Ok(patch) => patch,
        Err(error) => {
            let snapshot = {
                let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
                tl.midi_take_snapshot(&clip_id, take_id.as_deref()).ok()
            };
            return serde_json::json!({
                "ok": false,
                "error": format!("invalid_patch: {error}"),
                "snapshot": snapshot,
            });
        }
    };
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let snapshot = match tl.midi_take_snapshot(&clip_id, take_id.as_deref()) {
        Ok(snapshot) => snapshot,
        // 连快照都读不到：没有可回的内容，前端只能按错误码报错。
        Err(error) => return serde_json::json!({"ok": false, "error": error}),
    };
    if let Err(error) = crate::midi_edit::apply_patch(&snapshot.data, &patch) {
        return serde_json::json!({"ok": false, "error": error, "snapshot": snapshot});
    }
    state.checkpoint_timeline(&tl, history_op_for(patch.step));
    let data = match tl.edit_midi_take(&clip_id, take_id.as_deref(), patch) {
        Ok(data) => data,
        Err(error) => return serde_json::json!({"ok": false, "error": error, "snapshot": snapshot}),
    };
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    /*
     * 【一次提交的终态 = 读回】`edit_midi_take` 返回的 `data` 是写入后的规范化
     * 内容；再读一次快照，把 `contentHash` 与 `expressionRoundTrip` 一并交给前端。
     * 前端只认这一份，因此不会出现"写进去的"与"下一笔 CAS 基准"不一致。
     */
    let snapshot = match tl.midi_take_snapshot(&clip_id, take_id.as_deref()) {
        Ok(snapshot) => snapshot,
        Err(error) => return serde_json::json!({"ok": false, "error": error}),
    };
    /*
     * 【载荷只描述被写的那一条】这份回包此前带的是**全量**时间线：一条 5 万音符的
     * take 序列化出来是 4–6 MB，而前端只改了其中一条片段。载荷在 WebView 主线程上
     * 反序列化，所以每一次「改一枚音符」都要搬一遍整个工程 —— 用户只是拖了一下。
     *
     * 作用域载荷（`to_payload_scoped`）本来就是为这件事准备的：它只带 `clip_id`
     * 那一条，其余片段由前端按 id 合并保持引用（见 `helpersTimeline` 的
     * `scope_clip_ids` 分支）。
     */
    let mut payload = state.timeline_payload_scoped(&tl, std::slice::from_ref(&clip_id));
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    serde_json::json!({
        "ok": true,
        "data": data,
        "contentHash": snapshot.content_hash.clone(),
        "expressionRoundTrip": snapshot.expression_round_trip,
        "snapshot": snapshot,
        "payload": payload,
    })
}

/// 新建 MIDI Clip（空内容仍是 MIDI Take，长度不因无音符变成 0）。
///
/// # 为什么回包里带 `snapshot` 与 `takeId`
///
/// 这条命令也是**空编辑器的物化**入口：用户画下第一枚音符时，前端把那一笔内容
/// 放进 `init`，于是"建片段"与"写第一笔内容"是同一次状态变更、只经过一个
/// `checkpoint_timeline` —— 操作记录里因此只有**一条**「新建片段」。
///
/// 而前端接着要做的三件事（绑定到哪条 take、内容是什么、时间线怎么变）必须一次
/// 问清：`takeId` 回答第一件（新片段一定有 active take，猜 null 会让绑定键与
/// 会话缓存键错开），`snapshot` 回答第二件（省掉一次 `get_midi_take`，也省掉
/// 轮询），作用域 `payload` 回答第三件（省掉一次全量 `fetchTimeline`）。
///
/// 【为什么载荷是**作用域**的】新建片段只改了工程里的一条片段。全量载荷要序列化
/// 每一条 take 的音符（一条 5 万音符的 take 是 4–6 MB），而前端只需要按 id 合并
/// 这一条（见 `helpersTimeline` 的 `scope_clip_ids` 分支）。
pub(super) fn create_midi_clip(
    state: &AppState,
    track_id: Option<String>,
    start_sec: f64,
    length_sec: f64,
    name: String,
    pitch_source: Option<bool>,
    init: Option<crate::state::MidiTakeInit>,
) -> serde_json::Value {
    let pitch_source = pitch_source
        .unwrap_or(false)
        .then(crate::midi_take::PitchSourceOptions::default);
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::AddClip);
    let clip_id =
        match tl.create_midi_clip(track_id, start_sec, length_sec, name, pitch_source, init) {
            Ok(clip_id) => clip_id,
            Err(error) => return serde_json::json!({"ok": false, "error": error}),
        };
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    /*
     * 快照必须在 `drop(tl)` 之前读：它是"这条 take 现在是什么"的唯一权威，
     * 而前端拿它当下一笔写入的 CAS 基准。读不到就不算成功 —— 建出来的片段没有
     * 可编辑的内容，比一次明确的失败更难查。
     */
    let snapshot = match tl.midi_take_snapshot(&clip_id, None) {
        Ok(snapshot) => snapshot,
        Err(error) => return serde_json::json!({"ok": false, "error": error}),
    };
    let take_id = snapshot.take_id.clone();
    let mut payload = state.timeline_payload_scoped(&tl, std::slice::from_ref(&clip_id));
    payload.created_clip_ids = Some(vec![clip_id.clone()]);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    serde_json::json!({
        "ok": true,
        "clipId": clip_id,
        "takeId": take_id,
        "snapshot": snapshot,
        "payload": payload,
    })
}

/// 用新 MIDI 文件替换已有 MIDI Take，保留角色/试听/名称。
///
/// 与 replace_midi_clip_data 的区别：那条路径写的是旧音高参考镜像，角色会被
/// 强制成 PitchReference；本路径写 midi_take，并沿用目标 Take 的角色与试听设置。
pub(super) fn replace_midi_take(
    state: &AppState,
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
    let project_bpm = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        tl.bpm
    };
    let (mut parse_result, _stem) = match resolve_midi_source(
        state,
        Some(&midi_path).filter(|path| !path.is_empty()),
        clipboard_guid.as_deref(),
        Some(project_bpm),
    ) {
        Ok(value) => value,
        Err(error) => return error_payload(&error),
    };
    let initial_bpm = parse_result.initial_bpm;
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let import_as_project = import_midi_bpm_as_project.unwrap_or(false);
    if import_as_project {
        set_project_bpm_syncing_tempo_map(&mut tl, initial_bpm);
    }
    let target_bpm = match note_bpm_mode.as_deref().unwrap_or("midi") {
        "project" if !import_as_project => Some(project_bpm),
        "specified" => specified_bpm.filter(|bpm| bpm.is_finite() && *bpm > 0.0),
        _ => None,
    };
    if let Some(target) = target_bpm {
        let scale = initial_bpm / target;
        if scale.is_finite() && scale > 0.0 {
            for data in &mut parse_result.track_data {
                data.scale_time(scale);
            }
        }
    }
    let indices: Vec<usize> = if track_indices.is_empty() {
        (0..parse_result.track_data.len()).collect()
    } else {
        track_indices
            .iter()
            .copied()
            .filter(|index| *index < parse_result.track_data.len())
            .collect()
    };
    if indices.is_empty() {
        return error_payload("no_notes_in_track");
    }
    let merge = multi_track_merge.unwrap_or(true);
    let mut merged = crate::midi_take::MidiTakeData::default();
    for &index in &indices {
        if merge {
            merged.merge_from(&parse_result.track_data[index], 0.0);
        } else if merged.notes.is_empty() {
            merged = parse_result.track_data[index].clone();
        }
    }
    if merged.notes.is_empty() && merged.length_sec <= 0.0 {
        return error_payload("no_notes_in_track");
    }
    if close_leading_gap.unwrap_or(false) {
        merged.trim_leading_silence();
    }
    let existing = tl
        .clips
        .iter()
        .find(|clip| clip.id == clip_id)
        .and_then(|clip| clip.active_take().midi_take.clone());
    let Some(existing) = existing else {
        return error_payload("not_a_midi_take");
    };
    merged.pitch_source = existing.pitch_source;
    merged.preview = existing.preview;
    if merged.name.trim().is_empty() {
        merged.name = existing.name.clone();
    }
    let length = merged.effective_length_sec().max(0.1);
    // 语义是"从文件导入音符"，不是"编辑"—— 撤销列表里应该写「导入 MIDI」。
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMidi);
    if let Some(clip) = tl.clips.iter_mut().find(|clip| clip.id == clip_id) {
        clip.set_midi_take(merged.clone());
        clip.length_sec = length;
        clip.source_start_sec = 0.0;
        clip.source_end_sec = length;
        clip.playback_rate = 1.0;
        clip.clip_playback_rate = 1.0;
        clip.reversed = false;
        clip.pitch_range = Some(crate::models::PitchRange {
            min: merged
                .notes
                .iter()
                .fold(127.0f32, |m, note| m.min(note.note)),
            max: merged.notes.iter().fold(0.0f32, |m, note| m.max(note.note)),
        });
    } else {
        return error_payload("clip_not_found");
    }
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

/// 设置 / 取消一条 MIDI Take 的**音高来源**（I20）。写权威数据并同步旧镜像。
///
/// `update.pitch_source = None` ⇒ 关掉来源；内容一个音符都不动。
/// `update.keep_indices` ⇒ 只让这些音符参与派生（其余静音），与来源同一个撤销步。
pub(super) fn set_midi_pitch_source(
    state: &AppState,
    request: crate::state::MidiPitchSourceRequest,
) -> crate::models::TimelineStatePayload {
    let clip_id = request.clip_id.clone();
    let take_id = request.take_id.clone();
    let update = request.into_update();
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 【先校验、后 checkpoint】失败（CAS 冲突 / 下标越界）不得留下一个空的撤销步。
    if let Err(error) = tl.validate_midi_pitch_source(&clip_id, take_id.as_deref(), &update) {
        return error_payload(&error);
    }
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditMidiPitchSource);
    if let Err(error) = tl.set_midi_pitch_source(&clip_id, take_id.as_deref(), update) {
        return error_payload(&error);
    }
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

/// 「取自 MIDI 片段」：把源片段的 MIDI 内容挂到目标片段的 active take 上（§3.4）。
///
/// 【为什么是一条命令】写 take 内容、打开音高参考、刷新派生镜像必须落在**一个**
/// checkpoint 里。拆成多次 IPC 就是多个撤销步，而用户只做了一次点击。
///
/// 【为什么规则是可选的】换一条来源不该把用户调过的通道掩码与压平方式重置成出厂
/// 默认 —— 那是「我只想换个人唱」，不是「重新配置规则」。
pub(super) fn attach_midi_pitch_source(
    state: &AppState,
    clip_id: String,
    source_clip_id: String,
    take_id: Option<String>,
    options: Option<hifishifter_kernel::midi_take::PitchSourceOptions>,
) -> crate::models::TimelineStatePayload {
    let request = hifishifter_kernel::state::AttachPitchSourceRequest {
        clip_id,
        source_clip_id,
        take_id,
        options,
    };
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 【先校验、后 checkpoint】失败（片段不存在 / 源不是 MIDI）不得留下空的撤销步。
    if let Err(error) = tl.validate_attach_midi_pitch_source(&request) {
        return error_payload(&error);
    }
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditMidiPitchSource);
    let outcome = match tl.attach_midi_pitch_source(
        &request.clip_id,
        &request.source_clip_id,
        request.take_id.as_deref(),
        request.options.unwrap_or_default(),
    ) {
        Ok(outcome) => outcome,
        Err(error) => return error_payload(&error),
    };
    log::info!(
        "[midi_import] pitch reference attached: {} notes from {:?}",
        outcome.note_count,
        outcome.source_name
    );
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

///
/// 把音高来源**烘焙**成一条独立片段。
///
/// 【为什么与"原地当来源"并存】原地是默认（一份数据）；烘焙是"我现在要一份快照，
/// 之后改源不影响它"。两者都只在用户显式要求时才发生。
pub(super) fn bake_midi_pitch_source(
    state: &AppState,
    request: hifishifter_kernel::state::BakePitchSourceRequest,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 【先校验、后 checkpoint】同 `set_midi_pitch_source`：失败的烘焙不留空撤销步。
    if let Err(error) = tl.validate_bake_midi_pitch_source(&request) {
        return error_payload(&error);
    }
    // 烘焙也是"来源"这一步：用户看到的是「人声音高线来源」，而不是「编辑 MIDI」。
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::EditMidiPitchSource);
    let outcome = match tl.bake_midi_pitch_source(&request, "Pitch Source") {
        Ok(outcome) => outcome,
        Err(error) => return error_payload(&error),
    };
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload.created_clip_ids = Some(outcome.created_clip_ids);
    payload.created_track_ids = Some(outcome.created_track_ids);
    payload
}

/// 切换 MIDI Take 的试听开关（只影响监听，不进入导出/渲染）。
pub(super) fn set_midi_preview(
    state: &AppState,
    clip_id: String,
    take_id: Option<String>,
    enabled: bool,
    gain_db: Option<f32>,
    timbre: Option<String>,
    polyphony: Option<u16>,
    channels: Option<u16>,
) -> crate::models::TimelineStatePayload {
    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    // 补丁语义：只改传入字段，保留音色/复音数等未传字段。
    let patch = crate::midi_take::MidiPreviewPatch {
        enabled: Some(enabled),
        gain_db: gain_db.filter(|gain| gain.is_finite()),
        timbre: timbre.as_deref().and_then(|value| match value {
            "triangle" => Some(crate::midi_take::MidiPreviewTimbre::Triangle),
            "saw" => Some(crate::midi_take::MidiPreviewTimbre::Saw),
            "soft_sine" => Some(crate::midi_take::MidiPreviewTimbre::SoftSine),
            _ => None,
        }),
        polyphony: polyphony.map(|value| value.clamp(1, 64)),
        channels,
    };
    if let Err(error) = tl.set_midi_preview_patch(&clip_id, take_id.as_deref(), patch) {
        return error_payload(&error);
    }
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    payload
}

///
/// 直接导出某个 MIDI Take 的复调内容，不做音高曲线压平。
///
/// `note_indices = Some(..)` 时只导出这些下标（"导出选中"）：
/// tempo map / 拍号 / 调号 / 通道全部原样保留，只在轨道事件里过滤音符 ——
/// 一个只含选中音符的 .mid 仍然要能在别的 DAW 里按原来的速度播放。
pub(super) fn export_midi_take(
    state: &AppState,
    clip_id: String,
    output_path: String,
    note_indices: Option<Vec<usize>>,
) -> serde_json::Value {
    let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
    let Some(clip) = tl.clips.iter().find(|clip| clip.id == clip_id) else {
        return serde_json::json!({"ok":false,"error":"clip_not_found"});
    };
    let Some(data) = clip.midi_take.as_ref() else {
        return serde_json::json!({"ok":false,"error":"not_a_midi_take"});
    };
    let path = std::path::Path::new(&output_path);
    if !path.is_absolute() {
        return serde_json::json!({"ok":false,"error":"an absolute .mid output path is required"});
    }
    let export = match note_indices {
        None => data.clone(),
        Some(indices) => {
            let mut picked: Vec<usize> = indices
                .into_iter()
                .filter(|index| *index < data.notes.len())
                .collect();
            picked.sort_unstable();
            picked.dedup();
            if picked.is_empty() {
                return serde_json::json!({"ok":false,"error":"midi_export_empty"});
            }
            let mut filtered = data.clone();
            filtered.notes = picked
                .iter()
                .filter_map(|index| data.notes.get(*index).cloned())
                .collect();
            filtered.refresh_hash();
            filtered
        }
    };
    match crate::midi_export::export_midi_take_to_file(&export, path, tl.bpm) {
        Ok(()) => serde_json::json!({"ok":true,"path":output_path}),
        Err(error) => serde_json::json!({"ok":false,"error":error}),
    }
}

/// 把某个 MIDI Take 以 Standard MIDI File 写进系统剪贴板。
///
/// 【为什么要和导出共用编码器】"导出 .mid" 与 "复制到 DAW" 必须是同一份字节：
/// 两条路各写一遍 SMF 编码器，迟早会出现"导出的能往返、复制的不能"。这里走
/// build_midi_take_bytes —— 与 export_midi_take 逐字节同源。
///
/// 【为什么先 drop 锁再写剪贴板】写系统剪贴板可能因为外部程序独占而退避重试
/// 到 800ms 量级；攥着时间线锁等它，会让播放轮询与所有编辑一起卡住。
pub(super) fn copy_midi_take(
    state: &AppState,
    clip_id: String,
    take_id: Option<String>,
) -> serde_json::Value {
    let (bytes, notes) = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = match tl.midi_take_snapshot(&clip_id, take_id.as_deref()) {
            Ok(snapshot) => snapshot,
            Err(error) => return serde_json::json!({"ok": false, "error": error}),
        };
        let notes = snapshot.data.notes.len();
        match crate::midi_export::build_midi_take_bytes(&snapshot.data, tl.bpm) {
            Ok(bytes) => (bytes, notes),
            Err(error) => return serde_json::json!({"ok": false, "error": error}),
        }
    };
    match crate::commands::reaper_clipboard::write_midi_clipboard(&bytes) {
        Ok(()) => serde_json::json!({"ok": true, "bytes": bytes.len(), "notes": notes}),
        Err(error) => serde_json::json!({"ok": false, "error": error}),
    }
}

/// 把**选区**编码成 SMF 写进系统剪贴板。
pub(super) fn copy_midi_notes(
    state: &AppState,
    clip_id: String,
    take_id: Option<String>,
    indices: Vec<usize>,
) -> serde_json::Value {
    let (bytes, notes) = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = match tl.midi_take_snapshot(&clip_id, take_id.as_deref()) {
            Ok(snapshot) => snapshot,
            Err(error) => return serde_json::json!({"ok": false, "error": error}),
        };
        let notes = indices.len();
        match hifishifter_kernel::midi_clipboard::selection_to_smf(&snapshot.data, &indices, tl.bpm)
        {
            Ok(bytes) => (bytes, notes),
            Err(error) => return serde_json::json!({"ok": false, "error": error}),
        }
    };
    match crate::commands::reaper_clipboard::write_midi_clipboard(&bytes) {
        Ok(()) => serde_json::json!({"ok": true, "bytes": bytes.len(), "notes": notes}),
        Err(error) => serde_json::json!({"ok": false, "error": error}),
    }
}

/// 读系统剪贴板里的 SMF，解析成可粘贴的 take 数据（**不写时间线**）。
pub(super) fn paste_midi_notes(state: &AppState, fallback_bpm: Option<f64>) -> serde_json::Value {
    let bytes = match hifishifter_clipboard::read_standard_midi_file() {
        Ok(bytes) => bytes,
        Err(error) => return serde_json::json!({"ok": false, "error": error}),
    };
    let bpm = fallback_bpm
        .unwrap_or_else(|| state.timeline.lock().unwrap_or_else(|e| e.into_inner()).bpm);
    match hifishifter_kernel::midi_clipboard::parse_smf_to_take(&bytes, bpm) {
        Ok(data) => serde_json::json!({"ok": true, "data": data}),
        Err(error) => serde_json::json!({"ok": false, "error": error}),
    }
}

/// 读一个 MIDI **文件**，解析成可并入当前 take 的音符（**不写时间线**）。
///
/// 【为什么与 `paste_midi_notes` 分开】后者读的是**系统剪贴板**里的 SMF blob ——
/// 它要求用户先在别处"复制为 MIDI 文件"。而"把这个 .mid 的第二段并进来"没有入口。
/// 两者共用同一个解析器（`parse_smf_to_take`），因此"多轨合并 / 时间归零 / 通道保留"
/// 三条行为只有一份实现。
pub(super) fn read_midi_file_notes(
    state: &AppState,
    path: String,
    fallback_bpm: Option<f64>,
) -> serde_json::Value {
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) => {
            return serde_json::json!({"ok": false, "error": format!("read failed: {error}")})
        }
    };
    let bpm = fallback_bpm
        .unwrap_or_else(|| state.timeline.lock().unwrap_or_else(|e| e.into_inner()).bpm);
    match hifishifter_kernel::midi_clipboard::parse_smf_to_take(&bytes, bpm) {
        Ok(data) => serde_json::json!({"ok": true, "data": data}),
        Err(error) => serde_json::json!({"ok": false, "error": error}),
    }
}

/// 一个 MIDI 文件的**摘要**（拖放伪影只需要跨度，不要整份音符）。
///
/// 【为什么单独一条命令】伪影的宽度 = 导入之后片段的长度 = 内容跨度（导入默认
/// `close_leading_gap = true`）。为了两个数把整份音符送到前端，等于每次拖拽都
/// 传一遍几百 KB 的 JSON —— 而伪影在指针移动时每秒重画几十次。缓存在核心里
/// （按 `(path, mtime, size)`，8 项），因此同一个文件的几十次询问只解析一次。
pub(super) fn read_midi_file_summary(
    state: &AppState,
    path: String,
    fallback_bpm: Option<f64>,
) -> serde_json::Value {
    let bpm = fallback_bpm
        .unwrap_or_else(|| state.timeline.lock().unwrap_or_else(|e| e.into_inner()).bpm);
    match hifishifter_kernel::midi_import::midi_file_summary(std::path::Path::new(&path), Some(bpm))
    {
        Ok(summary) => hifishifter_kernel::midi_import::midi_file_summary_payload(summary),
        Err(error) => serde_json::json!({"ok": false, "error": error}),
    }
}

/// 从新的 MIDI 文件中解析音符，替换已有 MIDI clip 的 `midi_note_data`、
/// `midi_pitch_bends`、`pitch_range` 和时长。
///
/// 返回完整的 timeline state payload，以便前端更新 Redux store。
pub(super) fn replace_midi_clip_data(
    state: &AppState,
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
    midi_log(format!(
        "replace_midi_clip_data: clip_id={} path={} track_indices={:?} fill_gaps={:?} close_leading_gap={:?}",
        clip_id, midi_path, track_indices, fill_gaps, close_leading_gap
    ));

    // 先短暂锁定读取 bpm；MIDI 磁盘解析放在锁外（同 import_midi_to_pitch：
    // 同步命令持锁解析会冻结主线程与其他所有命令）。
    let project_bpm = {
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        tl.bpm
    };

    let (mut parse_result, _source_stem) = match resolve_midi_source(
        state,
        Some(&midi_path).filter(|s| !s.is_empty()),
        clipboard_guid.as_deref(),
        Some(project_bpm),
    ) {
        Ok((r, stem)) => (r, stem),
        Err(e) => {
            midi_log(format!("replace_midi_clip_data: parse_error={}", e));
            return error_payload(&e);
        }
    };

    let mut tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());

    let initial_bpm = parse_result.initial_bpm;

    // ── BPM 重映射 ──
    let import_as_project = import_midi_bpm_as_project.unwrap_or(false);
    if import_as_project {
        set_project_bpm_syncing_tempo_map(&mut tl, initial_bpm);
    }

    let mode = note_bpm_mode.as_deref().unwrap_or("midi");
    let target_bpm: Option<f64> = match mode {
        "project" => {
            if import_as_project {
                None
            } else {
                Some(project_bpm)
            }
        }
        "specified" => specified_bpm.filter(|&b| b > 0.0 && b.is_finite()),
        _ => None,
    };

    if let Some(tbpm) = target_bpm {
        let scale = initial_bpm / tbpm;
        for track_notes in &mut parse_result.track_notes {
            for note in track_notes {
                note.start_sec *= scale;
                note.end_sec *= scale;
            }
        }
    }

    let file_stem = _source_stem.unwrap_or_else(|| "MIDI".to_string());

    let fill = fill_gaps.unwrap_or(false);

    // 合并选中轨道的音符
    let notes: Vec<midi_import::MidiNoteEvent> = {
        let mut all: Vec<_> = if track_indices.is_empty() {
            parse_result.track_notes.into_iter().flatten().collect()
        } else {
            track_indices
                .iter()
                .filter_map(|&idx| parse_result.track_notes.get(idx))
                .flatten()
                .cloned()
                .collect()
        };
        all.sort_by(|a, b| {
            a.start_sec
                .partial_cmp(&b.start_sec)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        all
    };

    if notes.is_empty() {
        midi_log("replace_midi_clip_data: no_notes");
        return error_payload("no_notes_in_track");
    }

    let close_gap = close_leading_gap.unwrap_or(true);
    let last_end = notes.iter().map(|n| n.end_sec).fold(0.0f64, f64::max);
    let first_start = notes
        .iter()
        .map(|n| n.start_sec)
        .fold(f64::INFINITY, f64::min);
    let length_sec = if close_gap {
        (last_end - first_start).max(0.1)
    } else {
        last_end.max(0.1)
    };
    let normalized_notes: Vec<midi_import::MidiNoteEvent> = notes
        .into_iter()
        .map(|n| midi_import::MidiNoteEvent {
            start_sec: if close_gap {
                n.start_sec - first_start
            } else {
                n.start_sec
            },
            end_sec: if close_gap {
                n.end_sec - first_start
            } else {
                n.end_sec
            },
            note: n.note,
            velocity: n.velocity,
            channel: n.channel,
            muted: false,
            release_velocity: 0,
        })
        .collect();

    let pitch_range = {
        let min_note = normalized_notes.iter().fold(127.0f32, |m, n| m.min(n.note));
        let max_note = normalized_notes.iter().fold(0.0f32, |m, n| m.max(n.note));
        Some(crate::models::PitchRange {
            min: min_note,
            max: max_note,
        })
    };

    // 用文件内容整份替换 = 一次导入（不是"编辑"）。
    state.checkpoint_timeline(&tl, crate::state::HistoryOp::ImportMidi);

    // 找到目标 clip 并替换其 MIDI 数据
    if let Some(clip) = tl.clips.iter_mut().find(|c| c.id == clip_id) {
        clip.name = file_stem;
        clip.length_sec = length_sec;
        clip.set_pitch_reference_notes(normalized_notes, fill);
        clip.pitch_range = pitch_range;
        clip.source_path = None;
        clip.source_path_relative = None;
        // 内容整体换成了"新文件的正序音符 [0, length_sec]"（不变式 PN 的源域
        // 坐标），因此描述**旧内容**的消费参数必须一并归零：否则旧窗口
        // （例如 `source_start_sec = 3.0`）会与新音符错位，渲染端按窗口求交
        // 时音高线整体偏移或消失。取值与 `import_midi_as_clip` 的新建路径、
        // 以及 `glue_pitch_clips` 重新谱写音符时的做法完全一致。
        clip.source_start_sec = 0.0;
        clip.source_end_sec = length_sec;
        clip.playback_rate = 1.0;
        clip.reversed = false;
    } else {
        midi_log(format!(
            "replace_midi_clip_data: clip_not_found clip_id={}",
            clip_id
        ));
        return error_payload("clip_not_found");
    }

    midi_log(format!(
        "replace_midi_clip_data: replaced clip_id={} length_sec={:.3}",
        clip_id, length_sec
    ));

    let root_track_id = tl.resolve_root_track_id(
        &tl.clips
            .iter()
            .find(|c| c.id == clip_id)
            .map(|c| c.track_id.clone())
            .unwrap_or_default(),
    );
    tl.sync_clip_takes_from_flat();
    state.audio_engine.update_timeline(tl.clone());
    let mut payload = state.timeline_payload(&tl);
    payload.project = Some(state.project_meta_payload());
    drop(tl);
    if let Some(root) = root_track_id {
        crate::pitch_analysis::maybe_schedule_pitch_orig(&state.timeline, &root);
    }

    if let Some(ref guid) = clipboard_guid {
        if !guid.is_empty() {
            take_clipboard_midi(state, guid);
        }
    }

    payload
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::AppState;

    /// 造一个带速度/拍号变化的 MIDI 文件（用内核的 SMF 编码器，与真实导入同一份格式）。
    fn midi_file_with_tempo_map(name: &str) -> std::path::PathBuf {
        let mut data = hifishifter_kernel::midi_take::MidiTakeData::default();
        data.notes
            .push(hifishifter_kernel::midi_import::MidiNoteEvent {
                start_sec: 0.0,
                end_sec: 0.5,
                note: 60.0,
                velocity: 100,
                channel: 0,
                muted: false,
                release_velocity: 0,
            });
        data.length_sec = 4.0;
        data.source_bpm = 120.0;
        data.ticks_per_beat = 480;
        data.tempo_map = vec![
            hifishifter_kernel::midi_take::MidiTempoEvent {
                time_sec: 0.0,
                bpm: 120.0,
            },
            hifishifter_kernel::midi_take::MidiTempoEvent {
                time_sec: 2.0,
                bpm: 90.0,
            },
        ];
        data.time_signatures = vec![
            hifishifter_kernel::midi_take::MidiTimeSignatureEvent {
                time_sec: 0.0,
                numerator: 4,
                denominator: 4,
            },
            hifishifter_kernel::midi_take::MidiTimeSignatureEvent {
                time_sec: 2.0,
                numerator: 3,
                denominator: 4,
            },
        ];
        let bytes = hifishifter_kernel::midi_export::build_midi_take_bytes(&data, 120.0).unwrap();
        let path =
            std::env::temp_dir().join(format!("hfs-midi-tempo-{}-{name}.mid", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// **一次导入 = 一个撤销步**：速度映射与 MIDI 片段一起落，片段是普通 midi_take。
    #[test]
    fn import_midi_as_take_applies_the_tempo_map_in_one_undo_step() {
        let state = AppState::default();
        let path = midi_file_with_tempo_map("take");
        let payload = import_midi_as_take(
            &state,
            path.to_string_lossy().into_owned(),
            Vec::new(),
            None,
            0.0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(true),  // import_midi_as_tempo_map
            Some(true),  // import_midi_tempo
            Some(true),  // import_midi_time_signature
            Some(false), // import_midi_key_signature
        );
        std::fs::remove_file(&path).ok();
        assert!(payload.ok, "missing_files={:?}", payload.missing_files);
        let created = payload.created_clip_ids.clone().expect("created clip ids");
        assert_eq!(created.len(), 1);
        let clip = payload
            .clips
            .iter()
            .find(|clip| clip.id == created[0])
            .expect("imported clip");
        assert_eq!(clip.midi_content_kind.as_deref(), Some("midi_take"));
        assert!(
            clip.midi_pitch_source
                .as_ref()
                .is_none_or(|source| !source.enabled),
            "导入不得自动启用音高来源：{:?}",
            clip.midi_pitch_source
        );

        // tempo map 生效：0 点 120 / 4/4，2 秒处 90 / 3/4。
        let tempo_map = payload.tempo_map.as_ref().expect("tempo map imported");
        assert_eq!(tempo_map.len(), 2, "{tempo_map:?}");
        assert_eq!(tempo_map[0].bpm, 120.0);
        assert_eq!(tempo_map[0].numerator, Some(4));
        assert_eq!(tempo_map[0].denominator, Some(4));
        assert!(
            (tempo_map[1].bpm - 90.0).abs() < 0.01,
            "bpm={}",
            tempo_map[1].bpm
        );
        assert!(
            (tempo_map[1].position_sec - 2.0).abs() < 0.01,
            "pos={}",
            tempo_map[1].position_sec
        );
        assert_eq!(tempo_map[1].numerator, Some(3));
        assert_eq!(tempo_map[1].denominator, Some(4));
        assert_eq!(payload.bpm, 120.0);

        // 撤销一次就把片段与速度映射一起退回（不是两步）。
        let (undo, _) = state.history_depths();
        assert_eq!(undo, 1, "一次导入只能产生一个撤销步");
        let undone = state.undo_timeline();
        assert!(undone.ok);
        let tl = state.timeline.lock().unwrap_or_else(|e| e.into_inner());
        assert!(tl.clips.iter().all(|clip| !created.contains(&clip.id)));
        assert!(tl.tempo_map.is_none(), "速度映射必须与片段一起撤回");
    }

    /// 不传速度映射开关：不写 tempo map（同一导入的差异只有这三个开关）。
    #[test]
    fn import_midi_as_take_without_the_tempo_flag_leaves_the_map_alone() {
        let state = AppState::default();
        let path = midi_file_with_tempo_map("no-tempo");
        let payload = import_midi_as_take(
            &state,
            path.to_string_lossy().into_owned(),
            Vec::new(),
            None,
            0.0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        std::fs::remove_file(&path).ok();
        assert!(payload.ok, "missing_files={:?}", payload.missing_files);
        assert!(payload.tempo_map.is_none());
        let (undo, _) = state.history_depths();
        assert_eq!(undo, 1);
    }
}
