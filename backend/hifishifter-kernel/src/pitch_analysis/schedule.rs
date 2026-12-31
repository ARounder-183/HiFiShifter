// pitch_analysis::schedule — 缓存组装 + 调度
// assemble_pitch_orig_from_cache: 从 per-clip 缓存同步拼装整体音高线。
// maybe_schedule_pitch_orig: 对外公开的调度入口。

use super::analysis::build_pitch_job;
use super::PitchOrigUpdatedEvent;

pub fn assemble_pitch_orig_from_cache(
    tl: &crate::state::TimelineState,
    root_track_id: &str,
) -> Option<(Vec<f32>, bool, bool)> {
    let fp = tl.frame_period_ms();
    let target_frames = tl.curve_window_frames_for_root(root_track_id, fp);
    let bpm = if tl.bpm.is_finite() && tl.bpm > 0.0 {
        tl.bpm
    } else {
        120.0
    };
    let _bs = 60.0 / bpm;

    // 收集属于 root track 的所有 clip（音频 clip + **音高参考角色**的 MIDI clip）
    // 按轨道由上至下的顺序排列：上方轨道的 clip 优先于下方轨道。
    // 先收集整个轨道组内的所有轨道（任何深度），按 tl.tracks 顺序（即 UI 从上到下）排列。
    let mut group_track_ids: Vec<&str> = Vec::new();
    for track in &tl.tracks {
        if tl.resolve_root_track_id(&track.id).as_deref() == Some(root_track_id) {
            group_track_ids.push(track.id.as_str());
        }
    }

    // 按 tl.tracks 中的顺序排列轨道（即 UI 中从上到下的顺序）
    let mut ordered_track_ids: Vec<&str> = Vec::new();
    for track in &tl.tracks {
        if group_track_ids.contains(&track.id.as_str()) {
            ordered_track_ids.push(track.id.as_str());
        }
    }

    // 收集所有 clip，按轨道分组
    let mut track_clips: std::collections::HashMap<&str, Vec<&crate::state::Clip>> =
        std::collections::HashMap::new();
    let mut has_pitch_adjustment = false;
    // 【成员判据只有一份】见 [crate::pitch_analysis::pitch_source_projection]：这里此前
    // 自己写了一份筛选（跳过 muted 与"无源且无音高参考"），而缓存键写的是另一份 ——
    // 两份投影一分叉，"显示层多一条无源占位"就让键每轮翻转一次（自激渲染的根因）。
    for clip in crate::pitch_analysis::pitch_source_projection(tl, root_track_id) {
        if clip.has_pitch_source() {
            has_pitch_adjustment = true;
        }
        track_clips
            .entry(clip.track_id.as_str())
            .or_default()
            .push(clip);
    }

    let all_empty = track_clips.is_empty();
    if all_empty {
        // 没有 clip，直接返回全零曲线（视为全部命中）
        return Some((vec![0.0f32; target_frames], true, false));
    }

    let mut out = vec![0.0f32; target_frames];
    let mut all_cache_hit = true;

    // 按轨道从下到上遍历（下方轨道先写入，上方轨道后写入以覆盖）
    // 同一轨道内按 z-order 从低到高（tl.clips 顺序）写入
    let mut processed_clips = Vec::new();
    for track_id in ordered_track_ids.iter().rev() {
        if let Some(clips) = track_clips.get(track_id) {
            for clip in clips {
                processed_clips.push(*clip);
            }
        }
    }

    for clip in &processed_clips {
        // 计算 clip 在 timeline 中的起始帧（MIDI clip 和音频 clip 共用）
        let clip_start_sec = clip.start_sec.max(0.0);
        let clip_len_sec = clip.length_sec.max(0.0);
        // 【窗口只能有一个出处】导出、参考线、渲染切片都按同一份换算回读这几帧；
        // 任何一侧自己写一遍取整，整条曲线就平移一帧（见 `crate::frame_grid`）。
        let (clip_start_frame, clip_end_frame) =
            crate::frame_grid::clip_frame_window(clip_start_sec, clip_len_sec, fp);
        let clip_len_frames = clip_end_frame - clip_start_frame;

        // ── 音高参考路径：只接受 PitchReference 角色；MidiTake 在这里不可见 ──
        if let Some(notes) = clip.pitch_source_notes() {
            let pr = clip.playback_rate as f64;
            let pr_valid = if pr.is_finite() && pr > 0.0 { pr } else { 1.0 };
            // 消费窗口（非 Loop 倒放锚定 se：win=[se−len·r, se]）——
            // 与引擎 emit / 音频渲染的窗口模型一致。
            let src_end = if clip.source_end_sec > 0.0 {
                clip.source_end_sec
            } else {
                clip_len_sec
            };
            let src_start = if !clip.loop_enabled && clip.reversed {
                src_end - clip_len_sec * pr_valid
            } else {
                clip.source_start_sec
            };
            let src_total_len = src_end - src_start;

            let clip_visible_frames =
                clip_len_frames.min(target_frames.saturating_sub(clip_start_frame));

            // 收集已写入音符的帧范围（用于后续填补空隙）和音高值
            let mut note_ranges: Vec<(usize, usize, f32)> = Vec::new();

            for note in &notes {
                // Loop（循环源）：按媒体时长 D 的锚点回绕放置音符（与音频渲染
                // 的 floor_mod 映射逐帧一致；纯 MIDI clip 无媒体 → 周期退化为
                // 窗口跨度）。注意不能用 start/end 与窗口比较做可见性过滤 ——
                // split 产生的"环绕窗口"（start > end）会把所有音符误判为
                // 越界而全部丢弃。
                if let Some(placement) = crate::state::place_note_occurrence_in_loop(
                    clip,
                    note.start_sec,
                    note.end_sec,
                    fp,
                ) {
                    let note_value = note.note;
                    for (rel_start, rel_end) in placement.write_ranges(clip_visible_frames) {
                        let write_start = clip_start_frame + rel_start;
                        let write_end = clip_start_frame + rel_end;
                        for frame in write_start..write_end {
                            let current = out[frame];
                            if note_value > current || current <= 0.0 {
                                out[frame] = note_value;
                            }
                        }
                        note_ranges.push((write_start, write_end, note_value));
                    }
                    continue;
                }

                if note.end_sec <= src_start || note.start_sec >= src_end {
                    continue; // 音符在可见范围之外
                }
                let rel_start = (note.start_sec - src_start).max(0.0);
                let rel_end = (note.end_sec - src_start).min(src_end - src_start);
                if rel_end <= rel_start {
                    continue;
                }
                // 倒放时镜像音符在 source range 内的位置
                let (effective_rel_start, effective_rel_end) = if clip.reversed {
                    (
                        (src_total_len - rel_end).max(0.0),
                        (src_total_len - rel_start).min(src_total_len),
                    )
                } else {
                    (rel_start, rel_end)
                };
                if effective_rel_end <= effective_rel_start {
                    continue;
                }
                // 通过 playback_rate 缩放以支持拉伸/压缩
                let note_start_frame =
                    ((effective_rel_start / pr_valid * 1000.0) / fp).round() as usize;
                let note_end_frame =
                    ((effective_rel_end / pr_valid * 1000.0) / fp).round() as usize;
                let note_value = note.note;
                // 非 Loop：单次写入（Loop 已在上方 placement 分支处理）。
                {
                    let write_start = clip_start_frame.saturating_add(note_start_frame);
                    let write_end = clip_start_frame
                        .saturating_add(note_end_frame)
                        .min(target_frames);
                    if write_start < write_end {
                        for frame in write_start..write_end {
                            let current = out[frame];
                            if note_value > current || current <= 0.0 {
                                out[frame] = note_value;
                            }
                        }
                        note_ranges.push((write_start, write_end, note_value));
                    }
                }
            }

            // 填补音符之间的空隙（仅在 clip 区间内）
            // 使用已写入的音符帧范围精确填充，覆盖子轨音频块的原始音高值
            if clip.midi_fill_gaps && !note_ranges.is_empty() {
                note_ranges.sort_by_key(|&(s, _, _)| s);
                // 合并时间上重叠的音符范围（保留最高音高，与写入逻辑一致）
                let mut merged: Vec<(usize, usize, f32)> = Vec::new();
                for (s, e, v) in note_ranges {
                    if let Some(last) = merged.last_mut() {
                        if s < last.1 {
                            last.1 = last.1.max(e);
                            last.2 = last.2.max(v);
                            continue;
                        }
                    }
                    merged.push((s, e, v));
                }
                // 在相邻的音符范围之间填充空隙
                for w in merged.windows(2) {
                    let (_, end_prev, pitch_prev) = w[0];
                    let (start_next, _, _) = w[1];
                    if end_prev < start_next {
                        for frame in end_prev..start_next {
                            out[frame] = pitch_prev;
                        }
                    }
                }
            }

            continue; // 跳过音频缓存路径
        }

        // ── 音频 clip 路径：从缓存获取 FCPE 分析结果 ──
        let midi_curve = match crate::pitch_clip::get_clip_pitch_midi_global(clip, fp) {
            Some(c) => c,
            None => {
                all_cache_hit = false;
                continue;
            }
        };

        // 判断是否为全量源音频缓存（playback_rate == 1）
        let pr = clip.playback_rate as f64;
        let is_full_source = pr.is_finite() && pr > 0.0 && (pr - 1.0).abs() <= 1e-6;

        // is_full_source (rate==1)：消费窗口直接映射写入 out
        // !is_full_source (rate!=1)：窗口重定向 + trim/resample 后写入 out

        if is_full_source {
            // 预计算切片安全边界，消除内部循环的所有越界检查、if 判断和解包
            let write_len = clip_len_frames.min(target_frames.saturating_sub(clip_start_frame));

            if clip.loop_enabled {
                // Loop（循环源）：对整个媒体文件做模运算回绕
                // idx(i) = floor_mod(anchor ± i, N)，N = 完整媒体时长对应帧数。
                let media_total = crate::state::clip_source_media_duration_sec(clip);
                // 媒体时长未知时回退为"整条缓存曲线即回绕周期"（缓存本身就是
                // 全量源音频曲线）。此前回退值是 1 —— 所有帧都映射到第 0 帧，
                // 曲线塌缩成恒定音高；缓存为空时更会直接越界 panic。
                let n_frames = media_total
                    .map(|total| (((total * 1000.0) / fp).round() as usize).min(midi_curve.len()))
                    .filter(|n| *n > 0)
                    .unwrap_or(midi_curve.len());
                // 正放锚点用**原始** source_start_sec（可为负，floor_mod 环绕），
                // 与音频回绕（mix/snapshot/mixdown）保持一致。
                let anchor_f = ((clip.source_start_sec * 1000.0) / fp).round() as i64;
                // 倒放锚点同音频约定：min(source_end, D) 后不做 max(0)，
                // 负 source_end 由 rem_euclid 统一环绕（避免音符/音频错相）。
                let end_eff = clip
                    .source_end_sec
                    .min(media_total.unwrap_or(f64::INFINITY));
                let anchor_r = ((end_eff * 1000.0) / fp).round() as i64;
                if write_len > 0 && !midi_curve.is_empty() {
                    let n_frames = n_frames.max(1);
                    let dst_slice = &mut out[clip_start_frame..clip_start_frame + write_len];
                    for (i, dst) in dst_slice.iter_mut().enumerate() {
                        let idx_i = if clip.reversed {
                            anchor_r - 1 - i as i64
                        } else {
                            anchor_f + i as i64
                        };
                        let idx = idx_i.rem_euclid(n_frames as i64) as usize;
                        let pitch = midi_curve[idx];
                        *dst = if pitch.is_finite() && pitch > 0.0 {
                            pitch
                        } else {
                            0.0
                        };
                    }
                }
            } else {
                // 非 Loop（rate≈1）：消费窗口模型（与音频/引擎一致）——
                // 正放 win=[ss, ss+len)；倒放 win=[se−len, se)，域外静音；
                // 倒放在映射后整体翻转（前导/尾部静音自动落到正确一侧）。
                // 此前此分支既不感知倒放方向、也不感知域外静音：slip 左移
                // /trim 延伸过的 Clip 根曲线会整体错位。
                let pr_valid = if pr.is_finite() && pr > 0.0 { pr } else { 1.0 };
                let (win_start_sec, win_end_sec) = crate::state::clip_pitch_trim_window_sec(clip);
                let mut mapped = crate::pitch_clip::assemble_nonloop_pitch_from_window(
                    &midi_curve,
                    fp,
                    win_start_sec,
                    win_end_sec,
                    pr_valid,
                    clip_len_frames,
                );
                if clip.reversed {
                    mapped.reverse();
                }
                let read_len = write_len.min(mapped.len());
                if read_len > 0 {
                    let dst_slice = &mut out[clip_start_frame..clip_start_frame + read_len];
                    let src_slice = &mapped[..read_len];

                    for (dst, &pitch) in dst_slice.iter_mut().zip(src_slice.iter()) {
                        *dst = if pitch.is_finite() && pitch > 0.0 {
                            pitch
                        } else {
                            0.0
                        };
                    }
                }
            }
        } else {
            let pr_valid = if pr.is_finite() && pr > 0.0 { pr } else { 1.0 };
            // 非 Loop 倒放：传入真实消费窗口 [se−len·r, se]。
            let (trim_src_start, trim_src_end) = crate::state::clip_pitch_trim_window_sec(clip);
            let mut resampled = crate::pitch_clip::trim_and_resample_midi(
                &midi_curve,
                fp,
                trim_src_start,
                trim_src_end,
                pr_valid,
                clip_len_sec,
                clip.loop_enabled,
                crate::state::clip_source_media_duration_sec(clip),
                clip.reversed && clip.loop_enabled,
            );
            // 非 Loop 倒放：trim_and_resample_midi 按升序窗口映射（文档契约
            // "调用方在输出后整体翻转"），此处消费按**时间线帧**写入 out，
            // 必须先翻转（与 rate≈1 分支、midi_export 的处理一致）—— 否则
            // 倒放 Clip 的根曲线相对音频整体镜像。
            if clip.reversed && !clip.loop_enabled {
                resampled.reverse();
            }

            // 预计算边界并进行迭代覆盖
            let write_len = clip_len_frames.min(target_frames.saturating_sub(clip_start_frame));
            let read_len = write_len.min(resampled.len());

            if read_len > 0 {
                let dst_slice = &mut out[clip_start_frame..clip_start_frame + read_len];
                let src_slice = &resampled[..read_len];

                for (dst, &pitch) in dst_slice.iter_mut().zip(src_slice.iter()) {
                    *dst = if pitch.is_finite() && pitch > 0.0 {
                        pitch
                    } else {
                        0.0
                    };
                }
            }
        }
    }

    Some((out, all_cache_hit, has_pitch_adjustment))
}

/// Returns whether this root's original pitch curve is still unpublished.
///
/// `true` means the current content/layout has a pitch job whose per-clip cache
/// is not complete yet (or the key changed while assembling); the previous
/// curve is intentionally preserved rather than replaced with partial zeros.
/// `false` means there is nothing to assemble or the full cached result has just
/// been published into `timeline`. Callers that need the asynchronous jobs must
/// submit `schedule_clip_pitch_jobs` separately; this function is the synchronous
/// cache-to-root assembly step.
///
/// 【为什么收 `&Mutex<TimelineState>` 而不是宿主的 `AppState`】同
/// [`crate::pitch_analysis::dyn_analysis::maybe_schedule_dyn_orig`]：本函数只需要
/// "锁住时间线改它 + 通过内核出口跟宿主说话"，收 `AppState` 会把整个 app 层容器
/// （Tauri 句柄、波形缓存、录制会话……）拖进内核。
pub fn maybe_schedule_pitch_orig(
    timeline: &std::sync::Mutex<crate::state::TimelineState>,
    root_track_id: &str,
) -> bool {
    // 单次 lock 保证 build_pitch_job ?assemble ?写入 的原子性，
    // 避免多次 lock 之间 state.timeline 被前端命令修改导?key 不一致?
    let mut should_emit = false;
    let mut emit_root_track_id = String::new();
    let mut should_request_bg_render = false;
    let mut pending = false;
    {
        let mut tl = timeline.lock().unwrap_or_else(|e| e.into_inner());

        // 检查是否需要更新（compose_enabled、algo 等前置条件）
        let job = match build_pitch_job(&tl, root_track_id) {
            Some(j) => j,
            None => return false,
        };

        // 【组装只有一个入口】`crate::editor::pitch_ledger::assemble` 同时算三样：
        // 曲线、内容键、布局键。旧实现分别算三遍（而布局键还在别处被重新盖过），
        // 那正是"键是新的、曲线是旧的"这一整类缺陷的来源。
        let Some(assembly) = crate::editor::pitch_ledger::assemble(&tl, &job.root_track_id) else {
            // 内容缓存暂不可用：保留现状，下一轮再试。
            return true;
        };
        let has_pitch_adjustment = assembly.has_pitch_adjustment;
        let all_cache_hit = assembly.all_cache_hit;

        // 将组装好的曲线写回 state
        tl.ensure_params_for_root(&job.root_track_id);
        // 【键必须还是刚才那个】组装与写入在同一把锁里完成，中间没有任何写者；
        // 这条比较保留下来是因为 `ensure_params_for_root` 会补建 entry，而"补建"
        // 本身就意味着这一轮之前没有可用的曲线。
        let current_key = assembly.baseline.content_key.clone().unwrap_or_default();
        if current_key == job.key {
            if let Some(entry) = tl.params_by_root_track.get_mut(&job.root_track_id) {
                if all_cache_hit {
                    // 【只有真的换了才发事件】见 `PitchOrigUpdatedEvent`：前端收到它就会
                    // 立刻重取一次参数曲线（`forceParamFetchToken` 绕过 75 ms 去抖）。
                    // 此前这里**无条件**置 `should_emit` —— 于是"取数 → 事件 → 取数"
                    // 是一条闭合回路，只要这一轮走到全量命中，GUI 每读一次参数就会再触发
                    // 一次读。曲线是 (内容键, 布局键) 的纯函数，因此键相同就一定是同一份。
                    let changed = entry.pitch_orig_key != assembly.baseline.content_key
                        || entry.pitch_layout_key != assembly.baseline.layout_key
                        || entry.pitch_orig != assembly.baseline.curve
                        // 从"部分命中"收敛成完整的一份，是用户**看得见**的变化（虚线由
                        // 半透明转为实色），必须通知；反之它不会再产生第二条事件。
                        || entry.pitch_assembly_partial;
                    // 全部命中：曲线 + 两个键**一次写完**（唯一的写入口）。
                    crate::editor::pitch_ledger::apply_assembled_pitch(entry, &assembly.baseline);
                    entry.has_pitch_adjustment_active = has_pitch_adjustment;

                    // 应用 Reaper 导入的待定音高偏移。
                    //
                    // 【只写有偏移的帧】pitch_edit 的 0 是“没有用户目标”的唯一哨兵；
                    // 把 pitch_orig 整条复制进来会让整条根轨被当成用户编辑。
                    if entry.pitch_edit.len() < entry.pitch_orig.len() {
                        entry.pitch_edit.resize(entry.pitch_orig.len(), 0.0);
                    }
                    if let Some(offsets) = entry.pending_pitch_offset.take() {
                        let len = entry.pitch_orig.len().min(offsets.len());
                        for i in 0..len {
                            if offsets[i].abs() > 1e-6 && entry.pitch_orig[i].abs() > 1e-6 {
                                entry.pitch_edit[i] = entry.pitch_orig[i] + offsets[i];
                            }
                        }
                    }
                    entry.pitch_edit_user_modified =
                        entry.pitch_edit.iter().any(|value| *value > 0.0);
                    if changed {
                        should_emit = true;
                        emit_root_track_id = job.root_track_id.clone();
                    }
                    // 【全量命中 = 组装收敛】此时该根的 pitch_orig_key 已置位，
                    // 渲染键不再漂移。若后台预渲染因"输入未收敛"卫兵跳过了本根
                    // 的 clip（BG_RENDER_PITCH_PENDING 已置位），必须在这里补触发
                    // —— 全缓存命中的收敛不会产生任何 clip 完成回调，没有这条
                    // 补触发，卫兵跳过的 clip 永远等不到渲染（打开工程即静默
                    // 不预渲染、播放时才按需渲染）。
                    // 与 handle_clip_pitch_ready 的分流一致：仅自动渲染启用时
                    // 消费并补触发；禁用时保留标志给播放中的等待路径。
                    // 走内核的宿主出口，而不是直接够 `commands::playback`：
                    // 后者会把整条 `commands` 链（196 处 `tauri::`）拖进内核闭包。
                    should_request_bg_render = crate::host::host().auto_background_render_enabled()
                        && crate::host::host().take_pitch_pending_flag();
                } else {
                    // 【部分命中不得覆盖曲线】`assemble_pitch_orig_from_cache` 从
                    // `vec![0.0; target]` 起步，缺缓存的 clip 那一段**留 0**
                    // （见 `assemble_pitch_orig_from_cache`）。此前这一支照样把整条曲线
                    // 赋回去，于是那条线在画面上变成"这一段是 0"的平线，分析完再被覆盖
                    // 回真值 —— **一次可见的闪烁**。而调用点是 `get_param_frames`，
                    // 也就是**每次 GUI 轮询**都会发生一次。
                    //
                    // 现在的纪律：曲线只在**全量命中**时被写；部分命中只更新读数与
                    // 键，曲线保持不动。绘制侧按 `pitch_assembly_partial` 决定是否
                    // 降透明度 —— 它表达"还在等"，而不是"这里是 0"。
                    entry.has_pitch_adjustment_active = has_pitch_adjustment;
                    // 【不再把内容键清空】见 `OriginalPitchState`：`None` 只表示"真的
                    // 还没有任何原线"。这里"部分命中"有两种情形，处置完全不同：
                    //   * 已经有一份更早的完整曲线 ⇒ 保留它（画得出、渲染得出），只把
                    //     **布局键**作废，让下一轮一定会重新组装 —— 这就是 `Stale`；
                    //   * 从来没有组装成功过 ⇒ 键保持 `None`（`Absent`），门禁照常等。
                    // 旧实现一律清空内容键，于是"拉长一个 item、其中一条 clip 的分析
                    // 还没回来"会把整条根线变成"未组装"，渲染门禁跟着永久 pending。
                    if entry.pitch_orig_key.is_some() && !entry.pitch_orig.is_empty() {
                        // 曲线留着、只丢布局键 ⇒ 推导出来的状态是 `Stale`。
                        crate::editor::pitch_ledger::invalidate_layout(entry);
                    } else {
                        // 从来没有组装成功过 ⇒ 内容键保持空 ⇒ `Absent`，门禁照常等。
                        entry.pitch_orig_key = None;
                    }
                    // 当前布局还没有完整发布（哪怕是保留旧曲线的 Stale），
                    // hfs_wait_ready 不能在这一轮就报告 ready。
                    pending = true;
                    if !entry.pitch_assembly_partial {
                        entry.pitch_assembly_partial = true;
                        should_emit = true;
                        emit_root_track_id = job.root_track_id.clone();
                    }
                }
            } else {
                // Defensive: ensure_params_for_root above normally inserts the entry;
                // without a published key this root must not be reported ready.
                pending = true;
            }
        } else {
            // The timeline changed between build_pitch_job and the key re-check.
            // It cannot be called ready until the next assembly matches its key.
            pending = true;
        }
    }
    // lock 释放后再 emit，避免持锁时发事件
    if should_emit {
        // 走内核的进程级事件出口（理由同 `dyn_analysis.rs`）。
        crate::events::events().emit(
            "pitch_orig_updated",
            PitchOrigUpdatedEvent {
                root_track_id: emit_root_track_id,
            },
        );
    }
    // 锁释放后再补触发（同上：收敛后渲染键已稳定）。
    if should_request_bg_render {
        // 宿主是否在线由回调实现自己判断（未安装时静默降级）。
        crate::host::host().request_background_render();
    }

    pending
}
