//! `TimelineState` 的 **Clip 命令层**：新增、移动、删除、状态修补、批量创建/复制、
//! 分割（含过渡选项）、粘合、编组、静音区间清除、导入替换、音高参考转换。
//!
//! 【为什么单独一个文件】`state/model.rs` 曾以单个 13k 行文件同时承载类型定义与
//! 全部 `impl TimelineState` 方法，改任何一行都在上万行上下文里 review。本文件
//! 只是把 `impl TimelineState` 的 Clip 域方法搬进独立 `impl` 块（Rust 允许同一
//! 类型跨文件 `impl`）—— 纯机械搬家，零行为变化；类型真值仍在 [`super::model`]。

use super::model::*;
use crate::audio_utils::try_read_wav_info;
use crate::midi_import::MidiNoteEvent;
use crate::models::PitchRange;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use uuid::Uuid;

impl TimelineState {
    /// 新建一个 Clip（空白 / 引用已有媒体）。
    ///
    /// **本函数不做导入声道策略判定**：它在持锁状态下运行，而策略判定在智能
    /// 模式下需要解码音频。需要判定的调用方应在锁外用
    /// `crate::channel_policy::precompute_decision` 算好，再在锁内调用
    /// [`Self::apply_channel_decision_to_clip`]。
    pub fn add_clip(
        &mut self,
        track_id: Option<String>,
        name: Option<String>,
        start_sec: Option<f64>,
        length_sec: Option<f64>,
        source_path: Option<String>,
    ) -> String {
        let track_id = track_id
            .or_else(|| self.selected_track_id.clone())
            .or_else(|| self.tracks.first().map(|t| t.id.clone()))
            .unwrap_or_else(|| self.add_track(Some("Main".to_string()), None, None));

        if !self.tracks.iter().any(|t| t.id == track_id) {
            // Create missing track.
            self.tracks.push(Track {
                id: track_id.clone(),
                name: "Track".to_string(),
                parent_id: None,
                order: self.next_track_order,
                muted: false,
                solo: false,
                volume: 1.0,

                compose_enabled: false,
                pitch_analysis_algo: PitchAnalysisAlgo::default(),
                color: track_palette_color(self.tracks.len()),
            });
            // 维持"Vec 顺序 == 显示顺序"不变式（新轨道排在末尾）。
            self.normalize_track_vec();
        }

        // If this is a new clip referencing an existing audio source, inherit cached metadata
        // (duration + waveform preview) from any existing clip that already has it.
        let inherited = source_path.as_deref().and_then(|sp| {
            self.clips
                .iter()
                .find(|c| c.source_path.as_deref() == Some(sp) && c.waveform_preview.is_some())
                .map(|c| {
                    (
                        c.duration_sec,
                        c.duration_frames,
                        c.source_sample_rate,
                        c.waveform_preview.clone(),
                        c.pitch_range.clone(),
                        c.source_channels,
                    )
                })
        });

        let id = new_id("clip");
        let ss = start_sec.unwrap_or(self.playhead_sec).max(0.0);
        let ls = length_sec.unwrap_or(4.0).max(0.01);
        self.ensure_project_end_sec(ss + ls);

        // If no inherited metadata (duration / waveform) is available for this
        // source_path, try to read basic audio info and a preview from the file
        // so newly created clips (e.g. pasted ones) display waveforms.
        let mut computed_duration_sec = inherited.as_ref().and_then(|v| v.0);
        let mut computed_duration_frames = inherited.as_ref().and_then(|v| v.1);
        let mut computed_source_sr = inherited.as_ref().and_then(|v| v.2);
        let mut computed_waveform = inherited.as_ref().and_then(|v| v.3.clone());
        let mut computed_source_channels: Option<u16> = inherited.as_ref().and_then(|v| v.5);
        let mut computed_mtime: Option<u64> = None;
        let mut computed_size: Option<u64> = None;
        let mut computed_fp: Option<u64> = None;

        if computed_waveform.is_none() {
            if let Some(sp) = source_path.as_deref() {
                let p = std::path::Path::new(sp);
                if p.exists() {
                    // 记录文件元数据 + 内容指纹，用于检测外部修改
                    if let Ok(meta) = std::fs::metadata(p) {
                        computed_size = Some(meta.len());
                        computed_mtime = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                            .map(|d| d.as_secs());
                    }
                    computed_fp = crate::audio_utils::compute_file_fingerprint(p);
                    // 视频文件只做 O(1) header 探测：try_read_wav_info 会为生成
                    // preview 全量解码整条音轨，大视频导入时会造成长时间阻塞，
                    // 且该结果随后会被 import_audio_item 的元数据覆盖（纯浪费）。
                    // 波形由前端按需异步请求峰值缓存生成。
                    let info = if crate::media::is_video_extension(p) {
                        crate::audio_utils::try_read_audio_header_only(p)
                    } else {
                        crate::audio_utils::try_read_wav_info(p, 4096)
                    };
                    if let Some(info) = info {
                        computed_duration_sec = Some(info.duration_sec);
                        computed_duration_frames = Some(info.total_frames);
                        computed_source_sr = Some(info.sample_rate);
                        computed_waveform = Some(info.waveform_preview);
                        computed_source_channels = if info.channels > 0 {
                            Some(info.channels)
                        } else {
                            None
                        };
                    }
                }
            }
        }

        let clip = Clip {
            loop_period_sec: None,
            takes: vec![],
            active_take_id: None,
            id: id.clone(),
            group_id: None,
            track_id: track_id.clone(),
            name: name.unwrap_or_else(|| "Clip".to_string()),
            start_sec: ss,
            length_sec: ls,
            color: default_clip_color(),
            source_path,
            source_path_relative: None,
            duration_sec: computed_duration_sec,
            duration_frames: computed_duration_frames,
            source_sample_rate: computed_source_sr,
            source_file_mtime: computed_mtime,
            source_file_size: computed_size,
            source_file_fingerprint: computed_fp,
            content_id: None,
            content_identity: None,
            waveform_preview: computed_waveform,
            pitch_range: inherited
                .as_ref()
                .and_then(|v| v.4.clone())
                .or(Some(PitchRange {
                    min: -24.0,
                    max: 24.0,
                })),
            gain: 1.0,
            clip_gain: 1.0,
            muted: false,
            source_start_sec: 0.0,
            source_end_sec: computed_duration_sec.unwrap_or(ls),
            playback_rate: 1.0,
            clip_playback_rate: 1.0,
            reversed: false,
            channel_mode: 0,
            source_channels: computed_source_channels,
            // 新 Clip 的 Loop 属性跟随"为新的音频块启用循环"设置
            //（导入/录音/MIDI-as-clip/add_clip 等所有创建路径统一生效）。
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
        self.clips.push(clip);
        // 确保文件元数据始终被填充（包括继承 waveform 但未计算 metadata 的情况）
        if let Some(last) = self.clips.last_mut() {
            last.sync_take_from_flat();
            Self::populate_clip_file_metadata(last);
        }
        self.selected_clip_id = Some(id.clone());
        self.playhead_sec = ss;
        id
    }

    /// 把一个**锁外预先算好**的导入声道决定应用到指定 Clip 的活跃 Take。
    ///
    /// 零解码、零 IO，可安全在持锁状态下调用。返回是否发生了改变。
    /// 决定由 `crate::channel_policy::precompute_decision` 产出 —— 该函数会
    /// 解码音频，绝不能在持锁时调用。
    pub fn apply_channel_decision_to_clip(
        &mut self,
        clip_id: &str,
        resolution: crate::channel_policy::ChannelResolution,
    ) -> bool {
        let Some(clip) = self.clips.iter_mut().find(|c| c.id == clip_id) else {
            return false;
        };
        if clip.takes.is_empty() {
            clip.sync_take_from_flat();
        }
        let Some(take) = clip.takes.first_mut() else {
            return false;
        };
        if !crate::channel_policy::apply_resolution(take, resolution).mode_changed {
            return false;
        }
        // 声道模式是 active take 的内存投影，写回 Take 后必须同步投影，
        // 否则下一次 normalize/sync 会用旧值覆盖。
        let take = take.clone();
        take.apply_to_clip(clip);
        true
    }

    /// 加载边界：把**不可信的伪造用户封印**清回"未判定"。
    ///
    /// 曾经这里做的是反过来的事：`project_file_version >= 5` 时把**所有**没有
    /// 档案的 Take 批量盖成"用户决定"。那条规则有两个致命问题：
    ///
    /// 1. **本程序写出的每一个工程都是 v5**（`CURRENT_PROJECT_FILE_VERSION`），
    ///    所以它在任何保存过的工程上都会触发，把所有 Take 一次性封印成"用户
    ///    决定"，让折叠功能——无论后台扫描还是右键"扫描假立体声并转换"——
    ///    对所有工程彻底失效；
    /// 2. 它记的是"这是用户决定的"而不是"用户选了什么"，事后既无法验证也无法
    ///    解释，属于凭空捏造意图。
    ///
    /// 现在只做**清理**：`ORIGIN_USER` 但没有 `chosen_mode` 的档案就是被那条
    /// 规则伪造出来的，一律清回 `None`（= 未判定），交回扫描重新裁决。用户的
    /// 真实选择由 [`crate::channel_decision::ChannelDecisionRecord::user`] 记录，
    /// 带 `chosen_mode`，不受本函数影响。
    ///
    /// 返回被清理的档案数。
    pub fn clear_untrusted_channel_seals(&mut self) -> usize {
        let mut cleared = 0usize;
        for clip in &mut self.clips {
            for take in &mut clip.takes {
                if take.channel_decision.is_some_and(
                    crate::channel_decision::ChannelDecisionRecord::is_untrusted_user_seal,
                ) {
                    take.channel_decision = None;
                    cleared += 1;
                }
            }
        }
        cleared
    }

    /// 波纹编辑（自动跟进）：把“编辑点（origin）之后、且不属于被编辑集合的剪辑”
    /// 整体平移 `delta_sec`（秒，可正可负）。
    ///
    /// - `edited_ids`：本次编辑直接作用到的剪辑（被移动/删除/重设尺寸），排除在平移之外；
    /// - `affected_tracks`：`Some(轨道集合)` 时只平移这些轨道上的后续剪辑（Track 模式）；
    ///   `None` 表示所有轨道（All 模式）。`Off` 模式由调用方直接跳过，无需传入；
    /// - `move_linked_params`：是否把后续剪辑携带的轨道组参数线一起平移
    ///   （与普通拖拽移动的 `move_linked_params` / “锁定参数线” 语义一致）。
    ///
    /// 返回实际被平移的剪辑 id 列表（供调用方调度音高重分析）。
    #[allow(clippy::too_many_arguments)]
    pub fn ripple_shift_clips(
        &mut self,
        edited_ids: &[&str],
        affected_tracks: Option<&HashSet<String>>,
        origin: f64,
        delta_sec: f64,
        move_linked_params: bool,
    ) -> Vec<String> {
        if !delta_sec.is_finite() || delta_sec.abs() < 1e-9 {
            return Vec::new();
        }
        let edited: HashSet<&str> = edited_ids.iter().copied().collect();
        let origin_ok = origin.is_finite();

        // 收集需要平移的剪辑 id 与目标位置（所有被波及剪辑共用同一平移量）。
        let mut moves: Vec<MoveClipPayload> = Vec::new();
        let mut shifted_ids: Vec<String> = Vec::new();
        for clip in &self.clips {
            if edited.contains(clip.id.as_str()) {
                continue;
            }
            if let Some(tracks) = affected_tracks {
                if !tracks.contains(&clip.track_id) {
                    continue;
                }
            }
            if !origin_ok || clip.start_sec + 1e-9 < origin {
                continue;
            }
            let next_start = (clip.start_sec + delta_sec).max(0.0);
            moves.push(MoveClipPayload {
                clip_id: clip.id.clone(),
                start_sec: next_start,
                track_id: None,
            });
            shifted_ids.push(clip.id.clone());
        }
        if moves.is_empty() {
            return Vec::new();
        }
        self.move_clips(&moves, move_linked_params);
        shifted_ids
    }

    /// 关闭间隙（Close Gaps）：计算 `track_id` 轨道上 `from_sec` 之后所有
    /// Clip 为消除相互间隙所需的左移批量（纯计算，不修改状态）。
    ///
    /// 语义：
    /// - `from_sec` 之前的 Clip 完全不动，只推进“游标”；
    /// - 包含 `from_sec` 的 Clip 作为锚点不动（其首已在点击位置左侧）；
    /// - 第一个受影响 Clip 的头对齐到**其前最后一个 Clip 的尾**（无前一个
    ///   Clip 时对齐到工程最开头 0）；
    /// - 与前一个 Clip 存在正向间隙的 Clip 左移闭合到游标（游标 = 已就位
    ///   内容的最大尾端）；
    /// - 与前一个 Clip 原本重叠 / 紧贴的 Clip **继承前一个 Clip 的位移**，
    ///   保持原有交叠（交叉淡化）关系不被拉开或压平；游标取
    ///   `max(cursor, clip_end)` 兼容交叠群。
    ///
    /// 返回的 `MoveClipPayload` 列表可直接交给 [`TimelineState::move_clips`]
    /// （锁定参数线联动与撤销检查点由调用方决定）。
    pub fn close_track_gaps_moves(&self, track_id: &str, from_sec: f64) -> Vec<MoveClipPayload> {
        let rows = self
            .clips
            .iter()
            .filter(|clip| clip.track_id == track_id)
            .map(|clip| (clip.id.clone(), clip.start_sec, clip.length_sec))
            .collect::<Vec<_>>();
        close_track_gaps_moves_from(&rows, from_sec)
    }

    /// 应用静音切除变换：对每个 Clip 在静音边界切分（复用 [`Self::split_clip`]
    /// 的几何与分 Take 窗口切分），按动作删除静音段 / 闭合间隙 / 设置切边淡化。
    ///
    /// `per_clip`：`(clip_id, 静音区间列表)`——区间为**时间线绝对秒**锚定、
    /// 升序、已合并（由分析层产出）。锁定参数线开启时（`move_linked_params`），
    /// 闭合搬移走 [`Self::move_clips`]，静音区的曲线数据清零为参考值。
    pub fn apply_silence_removal(
        &mut self,
        per_clip: &[(String, Vec<(f64, f64)>)],
        action: SilenceRemovalAction,
        delete_silent_clips: bool,
        cut_fade_sec: f64,
        move_linked_params: bool,
    ) -> SilenceRemovalOutcome {
        let mut outcome = SilenceRemovalOutcome::default();
        let eps = 1e-4;
        for (clip_id, regions) in per_clip {
            let Some(clip) = self.clips.iter().find(|c| c.id == *clip_id) else {
                continue;
            };
            let track_id = clip.track_id.clone();
            let clip_start = clip.start_sec;
            let clip_end = clip.start_sec + clip.length_sec;
            // 防御性收敛到 Clip 范围内（分析层已保证，此处兜底）。
            let regions: Vec<(f64, f64)> = regions
                .iter()
                .map(|(s, e)| ((*s).max(clip_start), (*e).min(clip_end)))
                .filter(|(s, e)| *e - *s > eps)
                .collect();
            if regions.is_empty() {
                outcome.kept_clip_ids.push(clip_id.clone());
                continue;
            }

            // 全静音（并集覆盖整段）：整 Clip 删除或跳过。
            let fully_silent = regions.first().unwrap().0 <= clip_start + eps
                && regions.last().unwrap().1 >= clip_end - eps
                && regions.windows(2).all(|w| w[1].0 - w[0].1 <= eps);
            if fully_silent {
                if delete_silent_clips {
                    outcome.removed_clip_ids.push(clip_id.clone());
                    self.remove_clips(std::slice::from_ref(clip_id));
                } else {
                    outcome.kept_clip_ids.push(clip_id.clone());
                }
                continue;
            }

            // 切点 = 静音区边界中落在 Clip 内部的部分（升序去重）。
            let mut cuts: Vec<f64> = regions
                .iter()
                .flat_map(|(s, e)| [*s, *e])
                .filter(|t| *t > clip_start + eps && *t < clip_end - eps)
                .collect();
            cuts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

            // 切分：左段保留原 id；切点升序 → 含切点的段始终是当前最右段。
            let mut pieces: Vec<String> = Vec::new();
            let mut right_id = clip_id.clone();
            for cut in &cuts {
                match self.split_clip(&right_id, *cut) {
                    Some(new_id) => {
                        pieces.push(right_id.clone());
                        right_id = new_id;
                    }
                    None => break,
                }
            }
            pieces.push(right_id);

            // 分段几何（切分后、删除/搬移前）。
            let pieces_info: Vec<(String, f64, f64)> = pieces
                .iter()
                .filter_map(|id| {
                    self.clips
                        .iter()
                        .find(|c| c.id == *id)
                        .map(|c| (c.id.clone(), c.start_sec, c.start_sec + c.length_sec))
                })
                .collect();
            let is_silent_piece = |s: f64, e: f64| {
                regions
                    .iter()
                    .any(|(rs, re)| s >= rs - eps && e <= re + eps)
            };
            let silent_ids: Vec<String> = pieces_info
                .iter()
                .filter(|(_, s, e)| is_silent_piece(*s, *e))
                .map(|(id, _, _)| id.clone())
                .collect();
            let audible: Vec<(String, f64, f64)> = pieces_info
                .iter()
                .filter(|(_, s, e)| !is_silent_piece(*s, *e))
                .map(|(id, s, e)| (id.clone(), *s, *e))
                .collect();

            if let Some(root) = self.resolve_root_track_id(&track_id) {
                outcome.touched_root_track_ids.insert(root);
            }

            if action == SilenceRemovalAction::Split {
                // 仅切分：静音段保留为独立片段，不做淡化（交给用户手工处理）。
                for (id, _, _) in &pieces_info {
                    outcome.kept_clip_ids.push(id.clone());
                }
                continue;
            }

            if audible.is_empty() {
                // 兜底：分段后无发声段（理论上已被 fully_silent 捕获）。
                if delete_silent_clips {
                    self.remove_clips(&silent_ids);
                    outcome.removed_clip_ids.extend(silent_ids);
                } else {
                    for (id, _, _) in &pieces_info {
                        outcome.kept_clip_ids.push(id.clone());
                    }
                }
                continue;
            }

            // Close：先清空静音区的根轨道曲线数据（片段搬移前，旧窗口数据完好；
            // 搬移的 extract/apply 只覆盖片段自身窗口，清不掉静音区残留）。
            if action == SilenceRemovalAction::Close && move_linked_params {
                if let Some(root) = self.resolve_root_track_id(&track_id) {
                    let had_user_pitch = self
                        .params_by_root_track
                        .get(&root)
                        .map(|e| e.pitch_edit_user_modified)
                        .unwrap_or(false);
                    for (rs, re) in &regions {
                        self.clear_linked_params_in_root_range(
                            &root,
                            *rs,
                            re - rs,
                            had_user_pitch,
                            None,
                        );
                    }
                }
            }

            if !silent_ids.is_empty() {
                outcome.removed_clip_ids.extend(silent_ids.iter().cloned());
                self.remove_clips(&silent_ids);
            }

            // Close：同 Clip 内闭合——从原 Clip 起点开始紧凑排布发声段。
            if action == SilenceRemovalAction::Close {
                let mut moves: Vec<MoveClipPayload> = Vec::new();
                let mut cursor = clip_start;
                for (id, s, e) in &audible {
                    let len = e - s;
                    if *s > cursor + 1e-9 {
                        moves.push(MoveClipPayload {
                            clip_id: id.clone(),
                            start_sec: cursor,
                            track_id: None,
                        });
                        cursor += len;
                    } else {
                        // 已贴合 / 重叠：不动，游标取最大尾端。
                        cursor = cursor.max(*e);
                    }
                }
                if !moves.is_empty() {
                    self.move_clips(&moves, move_linked_params);
                }
            }

            // 切边淡化（按切割前的原始位置判断哪条边是切割边）。
            if cut_fade_sec > 1e-6 {
                for (id, s, _) in &audible {
                    if *s > clip_start + 1e-6 {
                        if let Some(c) = self.clips.iter_mut().find(|c| c.id == *id) {
                            c.fade_in_sec = cut_fade_sec.min(c.length_sec * 0.5);
                        }
                    }
                }
                for (id, _, e) in &audible {
                    if *e < clip_end - 1e-6 {
                        if let Some(c) = self.clips.iter_mut().find(|c| c.id == *id) {
                            c.fade_out_sec = cut_fade_sec.min(c.length_sec * 0.5);
                        }
                    }
                }
            }

            for (id, _, _) in &audible {
                outcome.kept_clip_ids.push(id.clone());
            }
        }
        outcome
    }

    /// 批量删除多个 clip，只触发一次状态变更
    pub fn remove_clips(&mut self, clip_ids: &[String]) {
        let id_set: HashSet<&str> = clip_ids.iter().map(|s| s.as_str()).collect();
        self.clips.retain(|c| !id_set.contains(c.id.as_str()));
        if let Some(ref sel) = self.selected_clip_id {
            if id_set.contains(sel.as_str()) {
                self.selected_clip_id = None;
            }
        }
        // 删掉一条 MIDI 片段会让挂在它上面的「取自」出处悬空：立刻回落成
        // 自己的音符，别让横幅继续宣称「取自 Bass」而那条片段已经不在了。
        self.project_pitch_references();
    }

    pub fn move_clips(&mut self, moves: &[MoveClipPayload], move_linked_params: bool) {
        #[derive(Debug)]
        struct LinkedMovePlan {
            old_root_track_id: String,
            old_start_sec: f64,
            clip_length_sec: f64,
            source_extra_keys: Vec<String>,
            new_root_track_id: String,
            new_start_sec: f64,
            linked_params: LinkedParamCurvesPayload,
        }

        #[derive(Debug)]
        struct MovePlan {
            clip_id: String,
            new_track_id: String,
            new_start_sec: f64,
            new_end_sec: f64,
            linked_move: Option<LinkedMovePlan>,
        }

        let mut seen_clip_ids = HashSet::new();
        let mut plans = Vec::new();

        for requested_move in moves {
            if !seen_clip_ids.insert(requested_move.clip_id.clone()) {
                continue;
            }

            let Some((old_track_id, old_start_sec, clip_length_sec)) = self
                .clips
                .iter()
                .find(|clip| clip.id == requested_move.clip_id)
                .map(|clip| {
                    (
                        clip.track_id.clone(),
                        clip.start_sec,
                        clip.length_sec.max(0.0),
                    )
                })
            else {
                continue;
            };

            let new_start_sec = requested_move.start_sec.max(0.0);
            let new_track_id = requested_move
                .track_id
                .clone()
                .filter(|track_id| self.tracks.iter().any(|track| track.id == *track_id))
                .unwrap_or_else(|| old_track_id.clone());

            let linked_move = if move_linked_params && clip_length_sec > 0.0 {
                let old_root_track_id = self.resolve_root_track_id(&old_track_id);
                let new_root_track_id = self.resolve_root_track_id(&new_track_id);
                match (old_root_track_id, new_root_track_id) {
                    (Some(old_root_track_id), Some(new_root_track_id))
                        if old_root_track_id != new_root_track_id
                            || (new_start_sec - old_start_sec).abs() > f64::EPSILON =>
                    {
                        let source_extra_keys = self
                            .params_by_root_track
                            .get(&old_root_track_id)
                            .map(|entry| entry.extra_curves.keys().cloned().collect::<Vec<_>>())
                            .unwrap_or_default();
                        self.extract_linked_params_from_root_range(
                            &old_root_track_id,
                            old_start_sec,
                            clip_length_sec,
                        )
                        .map(|linked_params| LinkedMovePlan {
                            old_root_track_id,
                            old_start_sec,
                            clip_length_sec,
                            source_extra_keys,
                            new_root_track_id,
                            new_start_sec,
                            linked_params,
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };

            plans.push(MovePlan {
                clip_id: requested_move.clip_id.clone(),
                new_track_id,
                new_start_sec,
                new_end_sec: new_start_sec + clip_length_sec,
                linked_move,
            });
        }

        for plan in &plans {
            if let Some(clip) = self.clips.iter_mut().find(|clip| clip.id == plan.clip_id) {
                clip.start_sec = plan.new_start_sec;
                clip.track_id = plan.new_track_id.clone();
            }
            self.ensure_project_end_sec(plan.new_end_sec);
        }

        let linked_moves: Vec<&LinkedMovePlan> = plans
            .iter()
            .filter_map(|plan| plan.linked_move.as_ref())
            .collect();
        for linked_move in &linked_moves {
            self.clear_linked_params_in_root_range(
                &linked_move.old_root_track_id,
                linked_move.old_start_sec,
                linked_move.clip_length_sec,
                !linked_move.linked_params.pitch_edit.is_empty(),
                Some(&linked_move.source_extra_keys),
            );
        }
        for linked_move in linked_moves {
            self.apply_linked_params_to_root_range(
                &linked_move.new_root_track_id,
                linked_move.new_start_sec,
                &linked_move.linked_params,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_clip_state(
        &mut self,
        clip_id: &str,
        length_sec: Option<f64>,
        take_gain: Option<f32>,
        muted: Option<bool>,
        source_start_sec: Option<f64>,
        source_end_sec: Option<f64>,
        playback_rate: Option<f32>,
        reversed: Option<bool>,
        fade_in_sec: Option<f64>,
        fade_out_sec: Option<f64>,
    ) {
        self.patch_clip_state(
            clip_id,
            ClipStatePatch {
                name: None,
                start_sec: None,
                length_sec,
                take_gain,
                muted,
                source_start_sec,
                source_end_sec,
                playback_rate,
                clip_playback_rate: None,
                reversed,
                loop_enabled: None,
                snap_offset_sec: None,
                fade_in_sec,
                fade_out_sec,
                fade_in_shape: None,
                fade_out_shape: None,
                fade_in_dir: None,
                fade_out_dir: None,
                fade_in_s: None,
                fade_out_s: None,
                auto_fade_in_sec: None,
                auto_fade_out_sec: None,
                color: None,
                formant_morph: None,
                channel_mode: None,
                host_group_id: None,
                item_gain: None,
            },
        );
    }

    pub fn patch_clip_state(&mut self, clip_id: &str, patch: ClipStatePatch) {
        let content_sync_patch = patch.clone();
        let mut end_sec: Option<f64> = None;
        if let Some(c) = self.clips.iter_mut().find(|c| c.id == clip_id) {
            /*
             * “同步编辑所有 Take”的源窗口是**相对**语义：需要知道编辑前的
             * flat 投影与 active Take 速率，才能把 patch 的绝对写入换算成
             * 其他 Take 的位移。
             */
            let before_source_start_sec = c.source_start_sec;
            let before_source_end_sec = c.source_end_sec;
            let before_active_take_rate = c
                .takes
                .get(c.active_take_index().min(c.takes.len().saturating_sub(1)))
                .map(|take| take.playback_rate)
                .filter(|rate| rate.is_finite() && *rate > 1e-6)
                .unwrap_or(1.0);
            if let Some(v) = patch.name {
                c.name = v;
            }
            if let Some(v) = patch.start_sec {
                c.start_sec = v.max(0.0);
            }
            if let Some(v) = patch.length_sec {
                c.length_sec = v.max(0.0);
            }
            if let Some(v) = patch.take_gain {
                // take 级：写投影，并同步进 active take（权威值在那里）。
                c.gain = crate::gain::clamp_take_gain(v);
            }
            if let Some(v) = patch.item_gain {
                c.clip_gain = crate::gain::clamp_gain(v);
            }
            if let Some(v) = patch.muted {
                c.muted = v;
            }
            if let Some(v) = patch.source_start_sec {
                if v.is_finite() {
                    // Negative values are allowed (slip-edit past the source start -> leading silence).
                    // Keep a reasonable bound to avoid accidental extreme values.
                    c.source_start_sec = v.clamp(-1_000_000.0, 1_000_000.0);
                }
            }
            if let Some(v) = patch.source_end_sec {
                // 与前端契约一致：source_end < 0 是合法状态（倒放 Clip 的消费窗口
                // 锚定 se；整窗在媒体下方的静音段）。旧实现 v.max(0.0) 会把
                // 前导静音/负窗口钳回 0，造成"拖拽时正常、后端快照回灌后跳变"。
                if v.is_finite() {
                    c.source_end_sec = v.clamp(-1_000_000.0, 1_000_000.0);
                }
            }
            if let Some(v) = patch.playback_rate {
                c.playback_rate = v.clamp(0.1, 10.0);
            }
            if let Some(v) = patch.clip_playback_rate {
                let next_clip_rate = v.clamp(0.1, 10.0);
                // Clip 级倍率变化只改乘数：以 active Take 的自身速率重算
                // 有效速率（不污染 Take 速率本身）。takes 为空（旧扁平数据）
                // 时按“有效速率 ÷ 旧倍率”还原 Take 速率。
                let old_clip_rate =
                    if c.clip_playback_rate.is_finite() && c.clip_playback_rate > 1e-6 {
                        c.clip_playback_rate
                    } else {
                        1.0
                    };
                let take_rate = if c.takes.is_empty() {
                    c.playback_rate / old_clip_rate
                } else {
                    c.active_take().playback_rate
                };
                let take_rate = if take_rate.is_finite() && take_rate > 1e-6 {
                    take_rate
                } else {
                    1.0
                };
                c.clip_playback_rate = next_clip_rate;
                c.playback_rate = next_clip_rate * take_rate;
                // 同一请求同时携带目标有效速率时以其为准 —— Take 自身速率
                // 在下方“同步编辑所有 Take”阶段按新倍率统一反推，保证
                // active / inactive take 口径一致。
                if let Some(v) = patch.playback_rate {
                    c.playback_rate = v.clamp(0.1, 10.0);
                }
            }
            if let Some(v) = patch.reversed {
                // 方向翻转（且本请求未显式指定源窗口，如右键“倒放”）时，
                // 按翻转前的消费窗口换算新方向的锚点字段 —— 派生窗口模型下
                // 非锚定方向的存储字段可能陈旧，直接翻转布尔会让消费内容
                // 跳变（裁剪过的 Clip 倒放后播到陈旧 se 所指的文件末段）。
                // 显式携带 source_start/end 的请求（粘贴/导入等）以调用方
                // 给出的窗口为准，不做换算。
                if c.reversed != v
                    && patch.source_start_sec.is_none()
                    && patch.source_end_sec.is_none()
                {
                    let rate = if c.playback_rate.is_finite() && c.playback_rate > 1e-6 {
                        c.playback_rate as f64
                    } else {
                        1.0
                    };
                    let span = c.length_sec.max(0.0) * rate;
                    let media_total = clip_source_media_duration_sec(c);
                    flip_direction_source_window(
                        v,
                        c.loop_enabled,
                        span,
                        media_total,
                        &mut c.source_start_sec,
                        &mut c.source_end_sec,
                    );
                }
                c.reversed = v;
            }
            if let Some(v) = patch.loop_enabled {
                c.loop_enabled = v;
            }
            // SnapOffset 必须落在 [0, length] 内：负值无意义，超出 Clip
            // 长度的偏移点不可见也不可吸附。trim/拉伸改写长度而未携带
            // snap_offset 时，同步下钳已有偏移 —— 否则残留 offset > length
            // 的"幻影吸附目标"（屏幕上不可见，但其它 Clip 仍会吸附到该位置）。
            match patch.snap_offset_sec {
                Some(v) if v.is_finite() => {
                    c.snap_offset_sec = v.clamp(0.0, c.length_sec.max(0.0));
                }
                _ if patch.length_sec.is_some() => {
                    c.snap_offset_sec = c.snap_offset_sec.clamp(0.0, c.length_sec.max(0.0));
                }
                _ => {}
            }
            if let Some(v) = patch.fade_in_sec {
                c.fade_in_sec = v.max(0.0);
            }
            if let Some(v) = patch.fade_out_sec {
                c.fade_out_sec = v.max(0.0);
            }
            if let Some(v) = patch.fade_in_shape {
                c.fade_in_shape = v;
            }
            if let Some(v) = patch.fade_out_shape {
                c.fade_out_shape = v;
            }
            if let Some(v) = patch.fade_in_dir {
                c.fade_in_dir = clamp_fade_dir(v);
            }
            if let Some(v) = patch.fade_out_dir {
                c.fade_out_dir = clamp_fade_dir(v);
            }
            if let Some(v) = patch.fade_in_s {
                c.fade_in_s = clamp_fade_dir(v);
            }
            if let Some(v) = patch.fade_out_s {
                c.fade_out_s = clamp_fade_dir(v);
            }
            if let Some(v) = patch.auto_fade_in_sec {
                c.auto_fade_in_sec = v.max(0.0);
            }
            if let Some(v) = patch.auto_fade_out_sec {
                c.auto_fade_out_sec = v.max(0.0);
            }
            if let Some(v) = patch.color {
                c.color = v;
            }
            if let Some(v) = patch.formant_morph {
                c.formant_morph = Some(v);
            }
            // 声道模式：先写 active 投影（与 gain/reversed 同口径，投影是
            // active take 的权威），再在下方按"同步所有 Take"决定是否扩散。
            if let Some(v) = patch.channel_mode {
                c.channel_mode = crate::channel_mode::TakeChannelMode::normalize_raw(v);
            }
            // “同步编辑所有 Take”：内容级编辑（源偏移/速率/倒放/Loop/增益/
            // 声道模式）同步到该 Clip 的全部 Take；容器级属性（位置/长度/
            // fade/颜色等）保持 Clip 级语义，不参与同步。
            //
            // 【源窗口必须按相对位移同步】patch 里的 source_start/end 是
            // active Take 的**绝对**窗口。直接把同一个数写进其他 Take，会
            // 把每条 Take 各自的素材位置与窗口长度一起抹掉 —— 用户拖一下
            // Clip 起点/长度，inactive 波形就先跳到 active 的窗口、再被后端
            // 快照拉回。这里只取 active 的“旧 → 新”位移，按每条 Take 自己的
            // 速率缩放后平移它自己的窗口。
            if crate::config::sync_edits_across_takes() {
                let clip_rate_for_sync =
                    if c.clip_playback_rate.is_finite() && c.clip_playback_rate > 1e-6 {
                        c.clip_playback_rate
                    } else {
                        1.0
                    };
                let clip_len_for_sync = c.length_sec;
                let active_reversed = c.reversed;
                let active_idx = if c.takes.is_empty() {
                    None
                } else {
                    Some(c.active_take_index().min(c.takes.len() - 1))
                };
                let source_edited = content_sync_patch.source_start_sec.is_some()
                    || content_sync_patch.source_end_sec.is_some();
                let delta_start = c.source_start_sec - before_source_start_sec;
                let delta_end = c.source_end_sec - before_source_end_sec;
                let has_start = delta_start.abs() > 1e-9;
                let has_end = delta_end.abs() > 1e-9;
                let slip = has_start && has_end;
                /*
                 * trim 的单端位移 → 被拖的是哪条时间轴边缘。
                 * true = 左缘；false = 右缘；None = 无位移 / 无源窗口编辑。
                 * 倒放下源字段与时间轴边缘镜像（与前端
                 * `resolveTrimSourceWindow` 同一映射）。
                 */
                let trim_edge_left = if source_edited && !slip {
                    if has_start {
                        Some(!active_reversed)
                    } else if has_end {
                        Some(active_reversed)
                    } else {
                        None
                    }
                } else {
                    None
                };
                for (idx, take) in c.takes.iter_mut().enumerate() {
                    // active Take 由下面的 `sync_take_from_flat` 写入权威值；
                    // 这里再翻一次方向会把它的窗口翻两遍。
                    if Some(idx) == active_idx {
                        continue;
                    }
                    let take_reversed_before = take.reversed;
                    let take_loop_before = take.loop_enabled;
                    let take_rate_before =
                        if take.playback_rate.is_finite() && take.playback_rate > 1e-6 {
                            take.playback_rate
                        } else {
                            1.0
                        };
                    if let Some(v) = content_sync_patch.take_gain {
                        take.gain = crate::gain::clamp_take_gain(v);
                    }
                    if let Some(v) = content_sync_patch.playback_rate {
                        take.playback_rate =
                            (v.clamp(0.1, 10.0) / clip_rate_for_sync).clamp(0.1, 10.0);
                    }
                    if source_edited && (has_start || has_end) {
                        let ratio = (take_rate_before / before_active_take_rate) as f64;
                        if slip {
                            take.source_start_sec += delta_start * ratio;
                            take.source_end_sec += delta_end * ratio;
                        } else if let Some(edge_left) = trim_edge_left {
                            // Loop 的右缘裁切只改长度：相位锚点决定左端内容，
                            // 动它会把左端一起带走（与前端 trim 数学同源）。
                            if !(take_loop_before && !edge_left) {
                                let delta = (if has_start { delta_start } else { delta_end })
                                    * ratio
                                    * if take_reversed_before == active_reversed {
                                        1.0
                                    } else {
                                        -1.0
                                    };
                                if edge_left {
                                    if take_reversed_before {
                                        take.source_end_sec += delta;
                                    } else {
                                        take.source_start_sec += delta;
                                    }
                                } else if take_reversed_before {
                                    take.source_start_sec += delta;
                                } else {
                                    take.source_end_sec += delta;
                                }
                            }
                        }
                        if take_loop_before {
                            if let Some(duration) = clip_take_media_duration_sec(take)
                                .filter(|duration| duration.is_finite() && *duration > 1e-9)
                            {
                                take.source_start_sec = take.source_start_sec.rem_euclid(duration);
                                take.source_end_sec = take.source_end_sec.rem_euclid(duration);
                            }
                        }
                    }
                    if let Some(v) = content_sync_patch.reversed {
                        // 与 flat 投影同口径：方向翻转时按各 Take **自身**的
                        // 组合消费速率换算源窗口/锚点，保持每个 Take 的消费
                        // 内容不变（不同 Take 速率/窗口各不相同，不能只翻布尔）。
                        if take_reversed_before != v && !source_edited {
                            flip_take_playback_direction(
                                take,
                                clip_len_for_sync,
                                clip_rate_for_sync as f64,
                            );
                        }
                        take.reversed = v;
                    }
                    if let Some(v) = content_sync_patch.loop_enabled {
                        take.loop_enabled = v;
                    }
                    if let Some(v) = content_sync_patch.channel_mode {
                        take.channel_mode = crate::channel_mode::TakeChannelMode::normalize_raw(v);
                    }
                }
            }
            /*
             * 修复塌陷的源窗口。
             *
             * 【为什么必须在 sync_take_from_flat 之前】那一步会把 Clip 的投影写回
             * Take；顺序反了就会把 Take 里的塌陷值写回 Clip，修复白做。
             *
             * 【为什么每次 patch 都查一次】它是一次浮点比较；而"什么时候会写进一个
             * 塌陷窗口"没有单一入口（set_clip_state / set_clips_state_bulk /
             * 粘贴 / 分割 / 宿主同步都走这里）。放在唯一的公共出口上，才不需要
             * 每个调用点各自记得校验。
             */
            if c.normalize_source_window() {
                log::warn!(
                    "[clip] repaired a collapsed source window: id={} window=[{:.3},{:.3})",
                    c.id,
                    c.source_start_sec,
                    c.source_end_sec
                );
            }
            // active 投影已更新，写回 Take 权威数据。
            c.sync_take_from_flat();
            // 用户显式改声道模式 ⇒ 盖"用户决定"封印，自动扫描从此不再改写它。
            // 必须在 `sync_take_from_flat` **之后**：那一步会保留既有档案，早盖
            // 会被随后的写回覆盖掉。
            if patch.channel_mode.is_some() {
                let all_takes = crate::config::sync_edits_across_takes();
                c.seal_user_channel_mode(all_takes);
            }

            end_sec = Some(c.start_sec + c.length_sec);
        }

        if let Some(v) = end_sec {
            self.ensure_project_end_sec(v);
        }
    }

    pub fn patch_clips_state(&mut self, updates: &[BulkClipStatePatch]) {
        for update in updates {
            self.patch_clip_state(&update.clip_id, update.patch.clone());
        }
    }

    /// 修复**全部**塌陷的源窗口，返回修好的条数。
    ///
    /// 【用途】打开旧工程时跑一次。崩溃现场留下的是 `[99.211, 99.211)` 这样的
    /// 零宽窗口，它已经被写进磁盘；只在前端 Slip 与写入路径上加闸，修不了
    /// **已经存下来的**那些工程。
    ///
    /// 【为什么只修 Clip 不修 Take】Clip 的窗口是 Take 的投影（见
    /// `ClipTake::apply_to_clip`），修好 Clip 之后一次 `sync_clip_takes_from_flat`
    /// 就会把它投影到 Take；反过来在迁移里两头各修一遍，反而会造出两个不同步的
    /// 值。
    pub fn normalize_clip_source_windows(&mut self) -> usize {
        let mut repaired = 0usize;
        for clip in &mut self.clips {
            if clip.normalize_source_window() {
                repaired = repaired.saturating_add(1);
            }
        }
        repaired
    }

    pub fn create_clips_bulk(&mut self, payload: &CreateClipsBulkPayload) -> Vec<String> {
        let mut created_clip_ids = Vec::with_capacity(payload.templates.len());

        for template in &payload.templates {
            let created_id = if let Some(source_clip_id) = template.source_clip_id.as_ref() {
                if let Some(source_clip) = self.clips.iter().find(|clip| clip.id == *source_clip_id)
                {
                    let mut duplicated = source_clip.clone();
                    duplicated.id = new_id("clip");
                    // 克隆后以投影为准写回 Take：运行时编辑全部发生在投影上，
                    // 若存在尚未 sync 的最新修改，normalize_takes() 会用旧 Take
                    // 数据覆盖它（如录音自动增益被回退）。
                    duplicated.sync_take_from_flat();
                    duplicated.remap_take_ids();
                    duplicated.group_id = None;
                    duplicated.track_id = template.track_id.clone();
                    duplicated.name = template.name.clone();
                    duplicated.start_sec = template.start_sec;
                    duplicated.length_sec = template.length_sec;
                    self.ensure_project_end_sec(duplicated.start_sec + duplicated.length_sec);
                    let created_id = duplicated.id.clone();
                    self.clips.push(duplicated);
                    created_id
                } else {
                    self.add_clip(
                        Some(template.track_id.clone()),
                        Some(template.name.clone()),
                        Some(template.start_sec),
                        Some(template.length_sec),
                        template.source_path.clone(),
                    )
                }
            } else {
                self.add_clip(
                    Some(template.track_id.clone()),
                    Some(template.name.clone()),
                    Some(template.start_sec),
                    Some(template.length_sec),
                    template.source_path.clone(),
                )
            };

            self.patch_clip_state(
                &created_id,
                ClipStatePatch {
                    name: Some(template.name.clone()),
                    start_sec: Some(template.start_sec),
                    length_sec: Some(template.length_sec),
                    // 模板里的 `gain` 是 take 层（`CreateClipTemplatePayload::gain`）。
                    take_gain: template.gain,
                    item_gain: template.clip_gain,
                    muted: template.muted,
                    source_start_sec: template.source_start_sec,
                    source_end_sec: template.source_end_sec,
                    playback_rate: template.playback_rate,
                    clip_playback_rate: None,
                    reversed: template.reversed,
                    loop_enabled: template.loop_enabled,
                    snap_offset_sec: template.snap_offset_sec,
                    fade_in_sec: template.fade_in_sec,
                    fade_out_sec: template.fade_out_sec,
                    fade_in_shape: template.fade_in_shape,
                    fade_out_shape: template.fade_out_shape,
                    fade_in_dir: template.fade_in_dir,
                    fade_out_dir: template.fade_out_dir,
                    // S 参数是 REAPER 7.81+ 的宿主轴，独立 App 的模板不带它。
                    fade_in_s: None,
                    fade_out_s: None,
                    auto_fade_in_sec: template.auto_fade_in_sec,
                    auto_fade_out_sec: template.auto_fade_out_sec,
                    color: None,
                    formant_morph: None,
                    // 模板不带声道模式；导入策略由命令层在锁外判定后应用
                    //（见 commands::timeline::create_clips_bulk）。
                    channel_mode: None,
                    host_group_id: None,
                },
            );

            if let Some(linked_params) = template.linked_params.as_ref() {
                self.apply_linked_params_to_clip(&created_id, linked_params);
            }

            if template.midi_note_data.is_some() || template.midi_fill_gaps.is_some() {
                if let Some(clip) = self.clips.iter_mut().find(|c| c.id == created_id) {
                    if let Some(ref midi_data) = template.midi_note_data {
                        // 写权威 MIDI 内容（旧镜像由 set_pitch_reference_notes 同步），
                        // 不能只改投影再 sync —— 那样 fill_gaps 会随结构体拷贝漂移。
                        clip.set_pitch_reference_notes(
                            midi_data.clone(),
                            template.midi_fill_gaps.unwrap_or(false),
                        );
                        clip.source_path = None;
                        clip.source_path_relative = None;
                        clip.color = "cyan".to_string();
                        clip.pitch_range = Some(PitchRange {
                            min: 0.0,
                            max: 127.0,
                        });
                    }
                }
            }

            created_clip_ids.push(created_id);
        }

        if payload.select_created_clips {
            self.selected_clip_id = created_clip_ids.first().cloned();
            if let Some(first_created_clip) = created_clip_ids
                .first()
                .and_then(|id| self.clips.iter().find(|clip| clip.id == *id))
            {
                self.selected_track_id = Some(first_created_clip.track_id.clone());
                self.playhead_sec = first_created_clip.start_sec;
            }
        }

        created_clip_ids
    }

    pub fn duplicate_clips_bulk(&mut self, payload: &DuplicateClipsBulkPayload) -> Vec<String> {
        let unique_source_ids: Vec<String> = {
            let mut seen = HashSet::new();
            payload
                .source_clip_ids
                .iter()
                .filter(|id| seen.insert((*id).clone()))
                .cloned()
                .collect()
        };
        let source_clips: Vec<Clip> = unique_source_ids
            .iter()
            .filter_map(|id| self.clips.iter().find(|clip| clip.id == *id).cloned())
            .collect();
        if source_clips.is_empty() {
            return Vec::new();
        }

        // Capture original group IDs before source_clips is consumed
        let original_group_ids: Vec<Option<String>> =
            source_clips.iter().map(|c| c.group_id.clone()).collect();

        let source_track_order = self
            .tracks
            .iter()
            .map(|track| track.id.clone())
            .collect::<Vec<_>>();
        let source_track_index_by_id = source_track_order
            .iter()
            .enumerate()
            .map(|(index, id)| (id.clone(), index))
            .collect::<HashMap<_, _>>();
        let ordered_source_track_ids = {
            let mut seen = HashSet::new();
            let mut track_ids = source_clips
                .iter()
                .filter_map(|clip| {
                    if seen.insert(clip.track_id.clone()) {
                        Some(clip.track_id.clone())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            track_ids.sort_by_key(|track_id| {
                source_track_index_by_id
                    .get(track_id)
                    .copied()
                    .unwrap_or(usize::MAX)
            });
            track_ids
        };

        let mut explicit_mapping = HashMap::new();
        if payload.place_on_selected_track {
            if let Some(selected_track_id) = self.selected_track_id.clone() {
                let track_order = self
                    .tracks
                    .iter()
                    .map(|track| track.id.clone())
                    .collect::<Vec<_>>();
                if let Some(selected_index) =
                    track_order.iter().position(|id| *id == selected_track_id)
                {
                    let needed_last_index =
                        selected_index + ordered_source_track_ids.len().saturating_sub(1);
                    while self.tracks.len() <= needed_last_index {
                        self.add_track(Some("Track".to_string()), None, None);
                    }

                    for (offset, source_track_id) in ordered_source_track_ids.iter().enumerate() {
                        if let Some(target_track) = self.tracks.get(selected_index + offset) {
                            explicit_mapping
                                .insert(source_track_id.clone(), target_track.id.clone());
                        }
                    }
                }
            }
        }

        let mut new_track_mapping = HashMap::new();
        if matches!(payload.track_mode, DuplicateClipsTrackMode::NewTracks) {
            for source_track_id in &ordered_source_track_ids {
                let new_track_id = self.add_track(Some("Track".to_string()), None, None);
                new_track_mapping.insert(source_track_id.clone(), new_track_id);
            }
        }

        // 在改动曲线之前一次性预提取全部源剪辑的联动参数线：应用某个副本的
        // 曲线会写入目标范围，若与后续源剪辑的范围重叠，串行"提取→应用"会
        // 让后续提取读到被覆盖后的值。
        let mut linked_params_by_index: Vec<Option<LinkedParamCurvesPayload>> =
            Vec::with_capacity(source_clips.len());
        for source in &source_clips {
            let linked = if payload.copy_linked_params && source.length_sec > 0.0 {
                self.resolve_root_track_id(&source.track_id)
                    .and_then(|root_track_id| {
                        self.extract_linked_params_from_root_range(
                            &root_track_id,
                            source.start_sec,
                            source.length_sec,
                        )
                    })
            } else {
                None
            };
            linked_params_by_index.push(linked);
        }

        let mut created_clip_ids = Vec::new();
        for (source_index, source) in source_clips.into_iter().enumerate() {
            let target_track_id = if let Some(mapped) = explicit_mapping.get(&source.track_id) {
                mapped.clone()
            } else {
                match &payload.track_mode {
                    DuplicateClipsTrackMode::SameTrack => source.track_id.clone(),
                    DuplicateClipsTrackMode::OffsetTracks { offset } => {
                        let source_index = source_track_index_by_id
                            .get(&source.track_id)
                            .copied()
                            .unwrap_or(0) as i32;
                        let target_index = (source_index + *offset)
                            .clamp(0, self.tracks.len().saturating_sub(1) as i32)
                            as usize;
                        self.tracks
                            .get(target_index)
                            .map(|track| track.id.clone())
                            .unwrap_or_else(|| source.track_id.clone())
                    }
                    DuplicateClipsTrackMode::ExplicitMapping { mapping } => mapping
                        .get(&source.track_id)
                        .cloned()
                        .unwrap_or_else(|| source.track_id.clone()),
                    DuplicateClipsTrackMode::NewTracks => new_track_mapping
                        .get(&source.track_id)
                        .cloned()
                        .unwrap_or_else(|| source.track_id.clone()),
                }
            };

            let new_root_track_id = self.resolve_root_track_id(&target_track_id);
            let linked_params = linked_params_by_index[source_index].take();

            let mut duplicated = source.clone();
            duplicated.id = new_id("clip");
            // 同 create_clips_bulk：克隆后以 active 投影写回 Take，
            // 避免未同步的最新投影修改被旧 Take 数据覆盖。
            duplicated.sync_take_from_flat();
            duplicated.remap_take_ids();
            duplicated.track_id = target_track_id;
            duplicated.start_sec = (duplicated.start_sec + payload.delta_sec).max(0.0);
            if payload.rename_copies.unwrap_or(true) {
                duplicated.name = format!("{} Copy", duplicated.name);
            }
            self.ensure_project_end_sec(duplicated.start_sec + duplicated.length_sec);
            created_clip_ids.push(duplicated.id.clone());
            self.clips.push(duplicated.clone());

            if let (Some(linked_params), Some(new_root_track_id)) =
                (linked_params, new_root_track_id)
            {
                self.apply_linked_params_to_root_range(
                    &new_root_track_id,
                    duplicated.start_sec,
                    &linked_params,
                );
            }
        }

        // Remap group IDs: each original group gets a new unique group ID
        // so duplicates are in independent groups from the originals.
        {
            let mut group_remap: HashMap<String, String> = HashMap::new();
            for gid in original_group_ids.iter().flatten() {
                group_remap
                    .entry(gid.clone())
                    .or_insert_with(|| Uuid::new_v4().to_string());
            }
            if !group_remap.is_empty() {
                for clip in &mut self.clips {
                    if created_clip_ids.contains(&clip.id) {
                        if let Some(ref old_gid) = clip.group_id {
                            if let Some(new_gid) = group_remap.get(old_gid) {
                                clip.group_id = Some(new_gid.clone());
                            }
                        }
                    }
                }
            }
        }

        if payload.select_created_clips {
            self.selected_clip_id = created_clip_ids.first().cloned();
            if let Some(first_created_clip) = created_clip_ids
                .first()
                .and_then(|id| self.clips.iter().find(|clip| clip.id == *id))
            {
                self.selected_track_id = Some(first_created_clip.track_id.clone());
                self.playhead_sec = first_created_clip.start_sec;
            }
        }

        created_clip_ids
    }

    /// 把 SnapOffset 按标记点的**时间线绝对位置**归属到分割后的两段之一：
    /// 包含标记点的那段继承"标记位置 − 该段起点"（重新以段起点为基准），
    /// 另一段为 0。右段优先（延伸重叠可能使右段起点越过标记点）。
    ///
    /// 调用方必须在两段的**最终几何**确定之后调用：
    /// - 普通 `split_clip`：切割边界即最终边界；
    /// - `split_clip_with_transition`："延伸重叠"会平移右段起点/延伸左段
    ///   终点，须在过渡应用后再调用。
    fn assign_snap_offset_to_split(&mut self, left_id: &str, right_id: &str, marker_pos_sec: f64) {
        let Some(l_idx) = self.clips.iter().position(|c| c.id == left_id) else {
            return;
        };
        let Some(r_idx) = self.clips.iter().position(|c| c.id == right_id) else {
            return;
        };
        let m = marker_pos_sec.max(0.0);
        let (r_start, r_len) = {
            let r = &self.clips[r_idx];
            (r.start_sec, r.length_sec)
        };
        let (l_start, l_len) = {
            let l = &self.clips[l_idx];
            (l.start_sec, l.length_sec)
        };
        if m >= r_start - 1e-9 {
            self.clips[r_idx].snap_offset_sec = (m - r_start).min(r_len.max(0.0));
            self.clips[l_idx].snap_offset_sec = 0.0;
        } else {
            self.clips[l_idx].snap_offset_sec = (m - l_start).clamp(0.0, l_len.max(0.0));
            self.clips[r_idx].snap_offset_sec = 0.0;
        }
    }

    /// 该 Clip 能否在 `split_sec` 处被切开（不修改任何状态）。
    ///
    /// 【为什么要单独成方法】分割是**命令层先判后打点**的前提：
    /// `checkpoint_timeline` 一旦执行就必然产生一个撤销步，而「在片段边界上
    /// 分割」是一个**不改变任何字节**的操作 —— 用户按十次就在历史里留下十个
    /// 空步，撤销要按十次才退回到真正的上一步。把判据抽出来之后，命令层可以
    /// 在打点之前就把这类请求挡掉（见 `commands/timeline.rs::split_clip`）。
    ///
    /// 【边沿容差必须与 `split_clip` 完全一致】这里是 `1e-6`（秒），
    /// `split_clip` 内部是同一个常数；前端 `splitTargets.ts` 的
    /// `SPLIT_EDGE_EPSILON_SEC` 也是它。三处任何一处漂移，都会出现
    /// 「前端说能切、后端说切不动」或反之 —— 因此这个判据**只允许**有这一份
    /// 后端实现，前端不得再自行推导。
    pub fn can_split_at(&self, clip_id: &str, split_sec: f64) -> bool {
        let Some(clip) = self.clips.iter().find(|c| c.id == clip_id) else {
            return false;
        };
        if !split_sec.is_finite() {
            return false;
        }
        let start = clip.start_sec;
        let end = start + clip.length_sec;
        let split = split_sec.clamp(start, end);
        split > start + 1e-6 && split < end - 1e-6
    }

    pub fn split_clip(&mut self, clip_id: &str, split_sec: f64) -> Option<String> {
        let idx = self.clips.iter().position(|c| c.id == clip_id)?;

        // 分割是 Clip 容器级操作：无论“同步编辑所有 Take”是否启用，
        // 都必须把每个 Take 的 source 窗口 / MIDI 内容切到对应侧。
        let mut left = self.clips[idx].clone();
        // 先把 active 投影中的最新修改写回对应 Take；这样既保留其它 Take，
        // 也保持旧逻辑对 active 字段直接修改的兼容行为。
        left.sync_take_from_flat();
        let start = left.start_sec;
        let end = start + left.length_sec;
        // 【NaN 必须挡在这里】`f64::clamp` 对 NaN 返回 NaN，而下面两个比较
        // 对 NaN 都是 false —— 于是 NaN 会**穿过**边沿判据，造出一段长度为
        // NaN 的 clip（几何从此全是 NaN，渲染与音频调度都读不懂）。
        // 这个入口同时被命令层（鼠标/触摸落点）与撤销重做路径复用，
        // 任何一个上游把除零/空值算成 NaN 都会走到这里，因此守在最里面。
        if !split_sec.is_finite() {
            return None;
        }
        let split = split_sec.clamp(start, end);
        if split <= start + 1e-6 || split >= end - 1e-6 {
            return None;
        }

        self.ensure_project_end_sec(end);

        let left_len = split - start;
        let right_len = end - split;
        let clip_rate = if left.clip_playback_rate.is_finite() && left.clip_playback_rate > 1e-6 {
            left.clip_playback_rate as f64
        } else {
            1.0
        };

        // 右侧也必须从分割前的同一份 Take 快照推导；
        // 绝不能从已经改写过的左侧 Take 再二次推导。
        let source_clip = left.clone();

        left.length_sec = left_len;
        for take in &mut left.takes {
            split_clip_take_window(take, clip_rate, left_len, right_len, false);
        }

        // Fade semantics on split:
        // - fade-in is anchored to the original start, so only the left clip should keep it.
        // - fade-out is anchored to the original end, so only the right clip should keep it.
        // - 切割产生的新边缘（左 clip 的右缘、右 clip 的左缘）**不继承任何淡化**，
        //   包括自动交叉淡化与手动淡化。
        left.fade_in_sec = left.fade_in_sec.min(left_len.max(0.0));
        left.fade_out_sec = 0.0;
        left.auto_fade_out_sec = 0.0;
        left.auto_fade_in_sec = left.auto_fade_in_sec.min(left_len.max(0.0));

        // SnapOffset 归属在两段最终几何确定后统一处理。
        let marker_pos_sec = start + left.snap_offset_sec;

        let mut right = source_clip.clone();
        right.id = new_id("clip");
        right.remap_take_ids();
        right.start_sec = split;
        right.length_sec = right_len;
        right.fade_in_sec = 0.0;
        right.fade_out_sec = right.fade_out_sec.min(right_len.max(0.0));
        right.auto_fade_in_sec = 0.0;
        right.auto_fade_out_sec = right.auto_fade_out_sec.min(right_len.max(0.0));
        for take in &mut right.takes {
            split_clip_take_window(take, clip_rate, left_len, right_len, true);
        }

        // Propagate group_id to the split-off right clip
        right.group_id = left.group_id.clone();

        // 把 active Take 物化到内存投影，供既有渲染/编辑消费者使用。
        left.normalize_takes();
        right.normalize_takes();
        self.clips[idx] = left;

        let right_id = right.id.clone();
        self.clips.push(right);
        self.assign_snap_offset_to_split(clip_id, &right_id, marker_pos_sec);
        Some(right_id)
    }

    /// 分割 clip，并在分割完成后根据全局“分割过渡”设置应用淡入淡出或延伸重叠。
    pub fn split_clip_with_transition(
        &mut self,
        clip_id: &str,
        split_sec: f64,
        opts: &SplitTransitionOptions,
    ) -> Option<String> {
        // 快照分割前的几何与 SnapOffset："延伸重叠"过渡会平移右段起点、
        // 延伸左段终点 —— SnapOffset 的归属必须以**过渡后的最终几何**
        // 重新计算（split_clip 内部按切割边界做的预分配会被此处覆盖）。
        let (orig_start_sec, orig_snap_offset_sec) = {
            let c = self.clips.iter().find(|c| c.id == clip_id)?;
            (c.start_sec, c.snap_offset_sec)
        };
        let right_id = self.split_clip(clip_id, split_sec)?;
        let effective_duration_sec = match opts.duration_unit {
            SplitTransitionDurationUnit::Seconds => opts.duration_sec,
            SplitTransitionDurationUnit::Percent => {
                let left_len = self
                    .clips
                    .iter()
                    .find(|c| c.id == clip_id)
                    .map(|c| c.length_sec)
                    .unwrap_or(0.0);
                let right_len = self
                    .clips
                    .iter()
                    .find(|c| c.id == right_id)
                    .map(|c| c.length_sec)
                    .unwrap_or(0.0);
                (left_len + right_len) * opts.duration_percent / 100.0
            }
        };
        /*
         * 分割过渡只服务于音频。活跃 Take 是 MIDI（MIDI Take / 旧音高参考）时，
         * 淡入淡出与延伸重叠都没有可处理的声音内容 —— 强行写入只会在 MIDI 块上
         * 留下看不见的 fade / 重叠几何，并让相邻音频块据此错误地产生交叉淡化。
         * 分割本身照常发生，只是跳过过渡处理。
         */
        let midi_involved = [Some(clip_id), Some(right_id.as_str())]
            .into_iter()
            .flatten()
            .any(|id| {
                self.clips
                    .iter()
                    .find(|clip| clip.id == id)
                    .is_some_and(|clip| clip.midi_content_kind().is_some())
            });
        if opts.enabled
            && !midi_involved
            && effective_duration_sec.is_finite()
            && effective_duration_sec > 0.0
        {
            self.apply_split_transition(clip_id, &right_id, opts, effective_duration_sec);
        }

        // SnapOffset 重算："延伸重叠"已平移右段起点/延伸左段终点 ——
        // 以最终几何按同一归属规则重新分配（覆盖 split_clip 的预分配）。
        let marker_pos_sec = orig_start_sec + orig_snap_offset_sec;
        self.assign_snap_offset_to_split(clip_id, &right_id, marker_pos_sec);
        Some(right_id)
    }

    fn apply_split_transition(
        &mut self,
        left_id: &str,
        right_id: &str,
        opts: &SplitTransitionOptions,
        duration_sec: f64,
    ) {
        let Some(left_idx) = self.clips.iter().position(|c| c.id == left_id) else {
            return;
        };
        let Some(right_idx) = self.clips.iter().position(|c| c.id == right_id) else {
            return;
        };

        let duration = duration_sec.max(0.0);
        if duration <= 0.0 {
            return;
        }

        // 仅淡入淡出模式：切割处创建的是“手动淡化”（不随重叠自动变化）。
        // 淡化曲线：opts.curve=None（“keep”）时**不修改**两段的 shape/dir，
        // 保留原 Clip 的曲线类型；否则按新版预设写入（含各侧默认曲率）。
        let set_manual_fade = |left: &mut Clip, right: &mut Clip, fade_len: f64| {
            left.fade_out_sec = fade_len.min(left.length_sec);
            right.fade_in_sec = fade_len.min(right.length_sec);
            left.auto_fade_out_sec = 0.0;
            right.auto_fade_in_sec = 0.0;
            if let Some((shape, dir_in, dir_out)) =
                opts.curve.as_deref().and_then(split_transition_curve_spec)
            {
                left.fade_out_shape = shape;
                left.fade_out_dir = dir_out;
                right.fade_in_shape = shape;
                right.fade_in_dir = dir_in;
            }
        };
        // 延伸重叠模式：重叠区的交叉淡化写入“自动交叉淡化”长度（跟随重叠，
        // 分开后自动归零、手动 fade 恢复），适配新的自动交叉淡化模型。
        let set_auto_fade = |left: &mut Clip, right: &mut Clip, fade_len: f64| {
            left.auto_fade_out_sec = fade_len.min(left.length_sec);
            right.auto_fade_in_sec = fade_len.min(right.length_sec);
            left.fade_out_sec = 0.0;
            right.fade_in_sec = 0.0;
            if let Some((shape, dir_in, dir_out)) =
                opts.curve.as_deref().and_then(split_transition_curve_spec)
            {
                left.fade_out_shape = shape;
                left.fade_out_dir = dir_out;
                right.fade_in_shape = shape;
                right.fade_in_dir = dir_in;
            }
        };

        match opts.mode {
            SplitTransitionMode::FadeOnly => {
                let (left, right) = self.clips.split_at_mut(right_idx);
                set_manual_fade(&mut left[left_idx], &mut right[0], duration);
            }
            SplitTransitionMode::ExtendOverlap => {
                // 前 clip 与后 clip 各向外延长 X，形成 2X 秒的重叠区域。
                // 源媒体可用量不再设限（产品决策：向左/向右延伸均无界）——
                // 越出源素材的部分由渲染管线按静音填充；仅保留时间轴约束
                //（后 clip 不能越过时间轴起点 0）。
                let left_rate = {
                    let left = &self.clips[left_idx];
                    if left.playback_rate.is_finite() && left.playback_rate > 0.0 {
                        left.playback_rate as f64
                    } else {
                        1.0
                    }
                };
                let left_grow = duration.max(0.0);

                let right_rate = {
                    let right = &self.clips[right_idx];
                    if right.playback_rate.is_finite() && right.playback_rate > 0.0 {
                        right.playback_rate as f64
                    } else {
                        1.0
                    }
                };
                let right_grow = duration.min(self.clips[right_idx].start_sec).max(0.0);

                let overlap_sec = left_grow + right_grow;
                if overlap_sec <= 0.0 {
                    return;
                }

                // 前 clip 末尾向后延长 left_grow，同时扩展 source 范围，
                // 保证素材内容在时间轴上的位置不变（等价于拖拽 clip 末尾）。
                // Loop（循环源）clip：延长部分由循环回绕内容填充，不改源窗口。
                // 非 Loop：正放终点/倒放起点随增长派生，越出媒体的部分为静音。
                //
                // 与 split 相同的纪律：分割过渡是 Clip 容器级操作，必须把每个
                // Take 的窗口按其自身组合速率（clip 倍率 × take 速率）做同一
                // 变换；否则切换到 inactive 倒放/Loop take 时内容会错位
                // grow×rate 秒。
                {
                    let left = &mut self.clips[left_idx];
                    let clip_rate =
                        if left.clip_playback_rate.is_finite() && left.clip_playback_rate > 1e-6 {
                            left.clip_playback_rate as f64
                        } else {
                            1.0
                        };
                    let combined = |take_rate: f32| -> f64 {
                        let tr = if take_rate.is_finite() && take_rate > 1e-6 {
                            take_rate as f64
                        } else {
                            1.0
                        };
                        clip_rate * tr
                    };
                    left.length_sec += left_grow;
                    if !left.loop_enabled {
                        if left.reversed {
                            for take in &mut left.takes {
                                take.source_start_sec -= left_grow * combined(take.playback_rate);
                            }
                            left.source_start_sec -= left_grow * left_rate;
                        } else {
                            for take in &mut left.takes {
                                take.source_end_sec += left_grow * combined(take.playback_rate);
                            }
                            left.source_end_sec += left_grow * left_rate;
                        }
                    }
                    // 源窗口写在 active 投影上，立即写回 Take 权威数据；
                    // 否则后续克隆路径（复制/粘贴/合并）会用旧 Take 窗口
                    // 覆盖这次延伸。
                    left.sync_take_from_flat();
                }

                // 后 clip 起始位置向前延长 right_grow，同时扩展 source 范围。
                {
                    let media_dur = self.source_file_duration_sec(&self.clips[right_idx]);
                    // Loop（循环源）锚点环绕：媒体时长未知时原样保留。
                    let wrap_anchor = |value: f64| -> f64 {
                        match media_dur.filter(|d| d.is_finite() && *d > 1e-9) {
                            Some(d) => {
                                let m = value % d;
                                if m < 0.0 {
                                    m + d
                                } else {
                                    m
                                }
                            }
                            None => value,
                        }
                    };
                    let right = &mut self.clips[right_idx];
                    let clip_rate = if right.clip_playback_rate.is_finite()
                        && right.clip_playback_rate > 1e-6
                    {
                        right.clip_playback_rate as f64
                    } else {
                        1.0
                    };
                    let combined = |take_rate: f32| -> f64 {
                        let tr = if take_rate.is_finite() && take_rate > 1e-6 {
                            take_rate as f64
                        } else {
                            1.0
                        };
                        clip_rate * tr
                    };
                    right.start_sec = (right.start_sec - right_grow).max(0.0);
                    right.length_sec += right_grow;
                    if right.loop_enabled {
                        // Loop：头部增长若不动源窗口，新起点会从旧相位重新消费，
                        // 内容整体后移并与左尾交叉淡化错相。锚点须按增长量沿
                        // 消费方向回退并环绕（正放减 / 倒放加），保持内容的
                        // 绝对时间线位置不变 —— 与非 Loop 分支的语义一致。
                        if right.reversed {
                            right.source_end_sec =
                                wrap_anchor(right.source_end_sec + right_grow * right_rate);
                        } else {
                            right.source_start_sec =
                                wrap_anchor(right.source_start_sec - right_grow * right_rate);
                        }
                        // 每个 Take 的回绕周期是它自己的媒体时长。
                        for take in &mut right.takes {
                            let r = combined(take.playback_rate);
                            let take_media = clip_take_media_duration_sec(take)
                                .filter(|d| d.is_finite() && *d > 1e-9);
                            let take_wrap = |value: f64| -> f64 {
                                match take_media {
                                    Some(d) => {
                                        let m = value % d;
                                        if m < 0.0 {
                                            m + d
                                        } else {
                                            m
                                        }
                                    }
                                    None => value,
                                }
                            };
                            if right.reversed {
                                take.source_end_sec =
                                    take_wrap(take.source_end_sec + right_grow * r);
                            } else {
                                take.source_start_sec =
                                    take_wrap(take.source_start_sec - right_grow * r);
                            }
                        }
                    } else if right.reversed {
                        // 倒放非 Loop：头部延伸使锚点(source_end)越过媒体时长
                        // → 前导静音，不再按媒体时长钳制。窗口起点随新锚点/
                        // 长度同步派生，保持存储字段 == 消费窗口。
                        for take in &mut right.takes {
                            let r = combined(take.playback_rate);
                            take.source_end_sec += right_grow * r;
                            take.source_start_sec = take.source_end_sec - right.length_sec * r;
                        }
                        right.source_end_sec += right_grow * right_rate;
                        right.source_start_sec =
                            right.source_end_sec - right.length_sec * right_rate;
                    } else {
                        // 正放非 Loop：头部延伸使起点向下穿越媒体起点 → 前导
                        // 静音（派生窗口），不再钳制到 0。终点同步派生，
                        // 保持存储字段 == 消费窗口。
                        for take in &mut right.takes {
                            let r = combined(take.playback_rate);
                            take.source_start_sec -= right_grow * r;
                            take.source_end_sec = take.source_start_sec + right.length_sec * r;
                        }
                        right.source_start_sec -= right_grow * right_rate;
                        right.source_end_sec =
                            right.source_start_sec + right.length_sec * right_rate;
                    }
                    // 与左侧同理：源窗口修改必须写回 Take 权威数据。
                    right.sync_take_from_flat();
                }

                if opts.overlap_fades {
                    let (left, right) = self.clips.split_at_mut(right_idx);
                    set_auto_fade(&mut left[left_idx], &mut right[0], overlap_sec);
                }
            }
        }

        if let Some(clip) = self.clips.get(left_idx) {
            self.ensure_project_end_sec(clip.start_sec + clip.length_sec);
        }
    }

    fn source_file_duration_sec(&self, clip: &Clip) -> Option<f64> {
        if let (Some(frames), Some(sample_rate)) = (clip.duration_frames, clip.source_sample_rate) {
            if sample_rate > 0 && frames > 0 {
                return Some(frames as f64 / sample_rate as f64);
            }
        }
        if let Some(duration) = clip.duration_sec {
            if duration.is_finite() && duration > 0.0 {
                return Some(duration);
            }
        }
        None
    }

    /// Split multiple clips at the same position.
    /// - Left halves keep the original group_id.
    /// - Right halves get a new group_id (per original group).
    /// - Unsplit clips in affected groups are assigned to left or right side by position.
    /// - Groups with fewer than 2 members after reassignment are dissolved.
    pub fn split_clips_at(&mut self, clip_ids: &[String], split_sec: f64) {
        self.split_clips_at_with_options(clip_ids, split_sec, None);
    }

    /// 同 `split_clips_at`，但在每个分割上应用“分割过渡”设置。
    pub fn split_clips_at_with_transition(
        &mut self,
        clip_ids: &[String],
        split_sec: f64,
        opts: &SplitTransitionOptions,
    ) {
        self.split_clips_at_with_options(clip_ids, split_sec, Some(opts));
    }

    fn split_clips_at_with_options(
        &mut self,
        clip_ids: &[String],
        split_sec: f64,
        opts: Option<&SplitTransitionOptions>,
    ) {
        // 1. Collect affected group IDs from input clips
        let affected_groups: HashSet<Option<String>> = clip_ids
            .iter()
            .filter_map(|cid| {
                self.clips
                    .iter()
                    .find(|c| c.id == *cid)
                    .map(|c| c.group_id.clone())
            })
            .collect();

        // 2. Record clip IDs before split
        let before_ids: HashSet<String> = self.clips.iter().map(|c| c.id.clone()).collect();

        // 3. Split each input clip
        for cid in clip_ids {
            if let Some(opts) = opts {
                let _ = self.split_clip_with_transition(cid, split_sec, opts);
            } else {
                let _ = self.split_clip(cid, split_sec);
            }
        }

        // 4. Identify newly created clip IDs (right halves)
        let new_ids: HashSet<String> = self
            .clips
            .iter()
            .map(|c| c.id.clone())
            .filter(|id| !before_ids.contains(id))
            .collect();

        if new_ids.is_empty() {
            return;
        }

        // 5. 仅对**确实发生了分割**的组生成右组 UUID。
        //    输入 clip 的切割点可能被 clamp 在其范围外（返回 None、无新 clip），
        //    这类组不得发生右侧迁移 —— 否则整个组会被错误地搬进一个空降的新组。
        //    判定依据：该组内出现了本次新增的 clip（右半继承原组 id，见 split_clip）。
        let mut right_group_map: HashMap<String, Option<String>> = HashMap::new();
        for gid_opt in &affected_groups {
            let Some(ref gid) = gid_opt else { continue };
            let has_actual_split = self
                .clips
                .iter()
                .any(|clip| new_ids.contains(&clip.id) && clip.group_id.as_ref() == Some(gid));
            if has_actual_split {
                right_group_map.insert(gid.clone(), Some(new_id("group")));
            }
        }

        // 6. 右侧成员迁移（仅限实际发生分割的组）：新右半必然进入新组；
        //    未被切开但完全位于切割点右侧的同组成员也迁入新组；
        //    位于左侧的成员保留原组。
        for (gid, new_gid) in &right_group_map {
            let Some(ref migrated_gid) = new_gid else {
                continue;
            };
            for clip in self.clips.iter_mut() {
                if clip.group_id.as_ref() != Some(gid) {
                    continue;
                }
                // 新右半必然进入新组；未被切开但完全位于切割点右侧的成员同样迁入。
                if new_ids.contains(&clip.id) || clip.start_sec >= split_sec - 1e-6 {
                    clip.group_id = Some(migrated_gid.clone());
                }
            }
        }

        // 7. Dissolve single-member groups（仅限本次操作涉及的组）
        // 只溶解"本次分割新建"的单成员组；用户原有的编组即使因成员迁移到
        // 右组而暂时只剩 1 个成员也不得拆散。此外必须**只扫描本次涉及**的组：
        // 连续多次 split 时，前一次调用合法保留下来的单成员原组，
        // 不能被后一次调用的全局溶解误伤。
        let protected_original_groups: HashSet<&String> = affected_groups
            .iter()
            .filter_map(|gid_opt| gid_opt.as_ref())
            .collect();
        let mut involved_groups: HashSet<&String> = protected_original_groups.clone();
        for gid in right_group_map.values().flatten() {
            involved_groups.insert(gid);
        }
        let mut group_counts: HashMap<String, usize> = HashMap::new();
        for clip in &self.clips {
            if let Some(ref gid) = clip.group_id {
                *group_counts.entry(gid.clone()).or_default() += 1;
            }
        }

        for clip in &mut self.clips {
            if let Some(ref gid) = clip.group_id {
                if !involved_groups.contains(gid) {
                    continue;
                }
                if protected_original_groups.contains(gid) {
                    continue;
                }
                if group_counts.get(gid).copied().unwrap_or(0) < 2 {
                    clip.group_id = None;
                }
            }
        }
    }

    pub fn glue_clips(&mut self, clip_ids: &[String]) {
        if clip_ids.len() < 2 {
            return;
        }
        let mut selected: Vec<Clip> = self
            .clips
            .iter()
            .filter(|c| clip_ids.contains(&c.id))
            .cloned()
            .collect();
        if selected.len() < 2 {
            return;
        }
        let track_id = selected[0].track_id.clone();
        if selected.iter().any(|c| c.track_id != track_id) {
            return;
        }
        selected.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));

        // 针对音高参考块的胶合流程
        let all_pitch = selected.iter().all(|c| c.has_pitch_source());
        if all_pitch {
            let original_ids: Vec<String> = clip_ids.to_vec();
            self.glue_pitch_clips(&selected, &original_ids);
            return;
        }

        let Some(first) = selected.first() else {
            return;
        };
        let start = first.start_sec;
        let end = selected
            .iter()
            .map(|c| c.start_sec + c.length_sec)
            .fold(start, f64::max);

        self.ensure_project_end_sec(end);

        let mut glued = first.clone();
        glued.id = new_id("clip");
        glued.group_id = None; // Glued clip starts a new identity, not part of any group
        glued.name = "Glued".to_string();
        glued.start_sec = start;
        glued.length_sec = (end - start).max(0.01);
        // Loop（循环源）：无论烘焙成功与否，胶合产物都不应再按首个片段的
        // 窗口回绕 —— 失败兜底路径会保留 first 的源窗口铺满合并跨度，
        // 若保留 loop=true 会把首段内容循环成整段（凭空捏造内容）。
        // 成功路径下方也会重置；此处提前统一关闭。
        glued.loop_enabled = false;

        // Render selected clips into one baked audio file so glue includes all selected data,
        // not only the first clip's source payload.
        let selected_id_set: HashSet<String> = selected.iter().map(|c| c.id.clone()).collect();

        let temp_glue_path = crate::temp_manager::hifishifter_temp_dir()
            .map(|dir| dir.join(format!("glue_{}.wav", Uuid::new_v4().simple())));

        if let Ok(glue_path) = temp_glue_path {
            let mut render_timeline = self.clone();
            render_timeline
                .clips
                .retain(|c| selected_id_set.contains(&c.id));

            for tr in &mut render_timeline.tracks {
                if tr.id == track_id {
                    tr.muted = false;
                    tr.solo = false;
                    tr.volume = 1.0;
                } else {
                    tr.muted = true;
                    tr.solo = false;
                    tr.volume = 0.0;
                }
            }

            let render_result = crate::mixdown::render_mixdown_to_file(
                &render_timeline,
                &glue_path,
                crate::mixdown::MixdownOptions {
                    sample_rate: 44_100,
                    start_sec: start,
                    end_sec: Some(end),
                    stretch: crate::time_stretch::resolved_external_stretch_algorithm(),
                    apply_pitch_edit: true,
                    // 胶合烘焙固定 32-bit float WAV（内部临时文件）。
                    output: crate::encode::OutputSpec::wav_32f(),
                    quality_preset: crate::mixdown::QualityPreset::Export,
                    cancel_flag: None,
                    progress: None,
                    cache_stats: None,
                    gain_scope: crate::gain::GainScope::AppOwned,
                },
            );

            if render_result.is_ok() {
                let info = try_read_wav_info(&glue_path, 4096);
                let rendered_duration_sec = info
                    .as_ref()
                    .map(|v| v.duration_sec)
                    .unwrap_or(glued.length_sec);

                glued.source_path = Some(glue_path.to_string_lossy().to_string());
                glued.duration_sec = Some(rendered_duration_sec);
                glued.duration_frames = info.as_ref().map(|v| v.total_frames);
                glued.source_sample_rate = info.as_ref().map(|v| v.sample_rate);
                glued.waveform_preview = info.map(|v| v.waveform_preview);
                glued.source_start_sec = 0.0;
                glued.source_end_sec = rendered_duration_sec;
                glued.playback_rate = 1.0;
                glued.reversed = false;
                // 胶合产物是完整烘焙的独立源文件（覆盖原循环内容），
                // Loop 属性不再有意义，重置为关闭。
                glued.loop_enabled = false;
                glued.gain = 1.0;
                glued.clip_gain = 1.0;
                glued.muted = false;
                glued.fade_in_sec = 0.0;
                glued.fade_out_sec = 0.0;
                glued.fade_in_shape = 0.0;
                glued.fade_out_shape = 0.0;
                glued.fade_in_dir = 0.0;
                glued.fade_out_dir = 0.0;
                glued.extra_curves = None;
                glued.extra_params = None;
                glued.pitch_range = Some(PitchRange {
                    min: -24.0,
                    max: 24.0,
                });
            } else {
                // 渲染失败：半成品 glue 文件没人引用，立即删除，避免泄漏。
                let _ = std::fs::remove_file(&glue_path);
            }
        }

        // 胶合产物是"烘焙出的单 Take 新 Clip"（对齐 REAPER glue 语义）：
        // 清空源 takes 集合，由当前投影重建唯一 active Take。若保留继承来的
        // inactive takes，它们会带着旧源文件的旧窗口套在合并后的新几何上，
        // 用户切一下 take 就会听到与胶合结果完全错位的原始内容。
        glued.takes.clear();
        glued.active_take_id = None;
        glued.sync_take_from_flat();
        self.clips.retain(|c| !clip_ids.contains(&c.id));
        self.clips.push(glued.clone());
        self.selected_clip_id = Some(glued.id);
    }

    /// 将选中的音频块编入同一组。
    pub fn group_clips(&mut self, clip_ids: &[String]) {
        if clip_ids.len() < 2 {
            return;
        }
        let clip_id_set: HashSet<&str> = clip_ids.iter().map(|s| s.as_str()).collect();
        let group_id = Uuid::new_v4().to_string();
        for c in &mut self.clips {
            if clip_id_set.contains(c.id.as_str()) {
                c.group_id = Some(group_id.clone());
            }
        }
    }

    /// 将选中音频块从其所属组中移除（解组）。
    /// 仅移除指定音频块的组关系，若某组剩余成员 ≤1 则自动解散该组。
    pub fn ungroup_clips(&mut self, clip_ids: &[String]) {
        let clip_id_set: HashSet<&str> = clip_ids.iter().map(|s| s.as_str()).collect();

        // 收集受影响的组 ID
        let affected_groups: HashSet<String> = self
            .clips
            .iter()
            .filter(|c| clip_id_set.contains(c.id.as_str()) && c.group_id.is_some())
            .filter_map(|c| c.group_id.clone())
            .collect();

        if affected_groups.is_empty() {
            return;
        }

        // 仅移除指定音频块的 group_id
        for c in &mut self.clips {
            if clip_id_set.contains(c.id.as_str()) {
                c.group_id = None;
            }
        }

        // 自动解散成员数 ≤1 的组
        for gid in &affected_groups {
            let count = self
                .clips
                .iter()
                .filter(|c| c.group_id.as_deref() == Some(gid.as_str()))
                .count();
            if count <= 1 {
                for c in &mut self.clips {
                    if c.group_id.as_deref() == Some(gid.as_str()) {
                        c.group_id = None;
                    }
                }
                self.disabled_group_ids.remove(gid);
            }
        }
    }

    /// 切换编组的禁用状态。返回新的状态（true = 已禁用）。
    pub fn toggle_group_disabled(&mut self, group_id: &str) -> bool {
        if self.disabled_group_ids.contains(group_id) {
            self.disabled_group_ids.remove(group_id);
            false
        } else {
            self.disabled_group_ids.insert(group_id.to_string());
            true
        }
    }

    /// 将指定的常规音频块转换为音高参考块。
    /// 获取每个音频块的原始音高数据，转换为 midi_note_data，
    /// 并清除 source_path 使其成为纯音高参考块。
    pub fn convert_clips_to_pitch_reference(&mut self, clip_ids: &[String]) {
        let fp_ms = default_frame_period_ms();
        let fp_sec = fp_ms / 1000.0;

        for clip_id in clip_ids {
            let clip = match self.clips.iter().find(|c| c.id == *clip_id) {
                Some(c) => c,
                None => continue,
            };

            // 跳过已经是音高参考块的 clip；普通 MIDI Take 有内容但不是参考。
            if clip.has_pitch_source() {
                continue;
            }

            // 【只做归属校验】内容键不再需要根轨（见 `ClipContentIdentity`），但"这条
            // clip 找不到根轨"仍然说明它不在任何可渲染的根组里 —— 不为它写音符。
            if self.resolve_root_track_id(&clip.track_id).is_none() {
                continue;
            }

            let pitch_midi: Vec<f32> =
                match crate::pitch_clip::compute_clip_pitch_midi(clip, fp_ms)
                {
                    Some(curve) if !curve.is_empty() => curve,
                    _ => continue,
                };

            // 将 pitch 曲线转换为 midiNoteData（合并相邻的相同音符）。
            //
            // 曲线是**时间线域**的（`compute_clip_pitch_midi` 返回可见区间），
            // 而音符按不变式 PN 必须存**源域**坐标 —— 因此用与
            // `update_pitch_reference_from_track_params` 完全相同的映射写回。
            // 少了这一步，带速率 / 倒放 / Loop 的音频 Clip 转换出来的音高线
            // 会落在错误的域里，渲染端按窗口求交时整体错位。
            let midi_notes = Self::pitch_curve_to_midi_notes(&pitch_midi, fp_sec, clip.length_sec);
            let (src_start, src_end, loop_cycle) = midi_remap_context(clip);
            let midi_notes = Self::remap_midi_note_times(
                midi_notes,
                clip.length_sec,
                src_start,
                src_end,
                clip.playback_rate,
                clip.reversed,
                loop_cycle,
            );

            // 更新 clip
            if let Some(clip) = self.clips.iter_mut().find(|c| c.id == *clip_id) {
                clip.set_pitch_reference_notes(midi_notes, true);
                clip.source_path = None;
                clip.source_path_relative = None;
                clip.duration_sec = None;
                clip.duration_frames = None;
                clip.waveform_preview = None;
                clip.color = "cyan".to_string();
                clip.pitch_range = Some(PitchRange {
                    min: 0.0,
                    max: 127.0,
                });
                // 音频 → MIDI 的内容替换写在投影上；必须写回 Take 权威数据，
                // 否则 Take 里残留的旧音频 source_path 会在克隆/切换时"复活"。
                clip.sync_take_from_flat();
                // 转换产物是"由当前可听内容派生的单 Take 音高参考块"
                // （与 glue 的单 Take 语义对齐）：清空源 takes 集合后由投影
                // 重建唯一 active Take。若保留继承来的 inactive 音频 take，
                // 用户切一下 take 就会把旧音频内容整体物化回来，转换静默丢失。
                clip.takes.clear();
                clip.active_take_id = None;
                clip.sync_take_from_flat();
            }
        }
    }

    /// 将所选音高参考块的 midi_note_data 更新为轨道上对应范围内的 pitch_edit 曲线。
    /// 对未编辑区域（pitch_edit 中为 0 的帧）回退到 clip 原有的 midi_note_data。
    /// 正确处理 stretch（playback_rate）和倒放（reversed）的时间映射。
    pub fn update_pitch_reference_from_track_params(&mut self, clip_ids: &[String]) {
        let fp = self.frame_period_ms();
        let fp_sec = fp / 1000.0;

        // 先收集每个 clip 的必要信息，避免同时持有不可变借用和可变借用
        struct ClipMeta {
            clip_id: String,
            root: String,
            start_sec: f64,
            length_sec: f64,
            playback_rate: f32,
            reversed: bool,
            /// Loop（循环源）回绕描述：(周期D, 正放锚点, 倒放锚点末端)；None = 非 Loop。
            loop_cycle: Option<(f64, f64, f64)>,
            src_start: f64,
            src_end: f64,
            original_midi: Option<Vec<MidiNoteEvent>>,
        }

        let clip_infos: Vec<ClipMeta> = clip_ids
            .iter()
            .filter_map(|clip_id| {
                let clip = self.clips.iter().find(|c| c.id == *clip_id)?;
                let original_midi = clip.pitch_source_notes()?;
                let root = self.resolve_root_track_id(&clip.track_id)?;
                // 源域上下文（消费窗口 + Loop 回绕描述）与转换路径共用同一份
                // 实现，保证两条写音符的路径落在同一个坐标系里。
                let (src_start, src_end, loop_cycle) = midi_remap_context(clip);
                Some(ClipMeta {
                    clip_id: clip_id.clone(),
                    root,
                    start_sec: clip.start_sec,
                    length_sec: clip.length_sec,
                    playback_rate: clip.playback_rate,
                    reversed: clip.reversed,
                    loop_cycle,
                    src_start,
                    src_end,
                    original_midi: Some(original_midi),
                })
            })
            .collect();

        for info in &clip_infos {
            // Step 1: 从 clip 原有的 midi_note_data 构建回退音高曲线
            let fallback_curve = Self::build_fallback_pitch_from_midi(
                info.length_sec,
                fp,
                info.original_midi.as_deref().unwrap_or(&[]),
                info.playback_rate,
                info.reversed,
                info.src_start,
                info.src_end,
                info.loop_cycle,
            );

            // Step 2: 同步 params 并读取 pitch_edit
            self.ensure_params_for_root(&info.root);

            let entry = match self.params_by_root_track.get(&info.root) {
                Some(e) => e,
                None => continue,
            };

            let (start_frame, end_frame) =
                crate::frame_grid::clip_frame_window(info.start_sec, info.length_sec, fp);

            let extracted: Vec<f32> = entry
                .pitch_edit
                .get(start_frame..end_frame)
                .unwrap_or(&[])
                .to_vec();

            if extracted.is_empty() {
                continue;
            }

            // Step 3: 合并 pitch_edit 与回退曲线 ——
            // 帧中 pitch_edit 值 <= 0 表示未被编辑或无效，回退到原有 midi 数据
            let merged: Vec<f32> = extracted
                .iter()
                .enumerate()
                .map(|(i, &e)| {
                    if e > 0.0 {
                        e
                    } else {
                        fallback_curve.get(i).copied().unwrap_or(0.0)
                    }
                })
                .collect();

            // Step 4: 转换为 MIDI 音符事件
            let midi_notes = Self::pitch_curve_to_midi_notes(&merged, fp_sec, info.length_sec);

            // Step 5: 根据 stretch / reverse / loop 重映射音符时间
            let remapped = Self::remap_midi_note_times(
                midi_notes,
                info.length_sec,
                info.src_start,
                info.src_end,
                info.playback_rate,
                info.reversed,
                info.loop_cycle,
            );

            // Step 6: 写回 clip，同时重新计算 pitch_range
            if let Some(clip) = self.clips.iter_mut().find(|c| c.id == info.clip_id) {
                let min_note = remapped.iter().fold(127.0f32, |m, n| m.min(n.note));
                let max_note = remapped.iter().fold(0.0f32, |m, n| m.max(n.note));
                let padding = 2.0f32;
                clip.pitch_range = Some(PitchRange {
                    min: (min_note - padding).max(0.0),
                    max: (max_note + padding).min(127.0),
                });
                clip.set_pitch_reference_notes(remapped, true);
                clip.pitch_range = Some(PitchRange {
                    min: (min_note - padding).max(0.0),
                    max: (max_note + padding).min(127.0),
                });
            }
        }

        // Step 7: 为每个受影响的 root track 立即重组 pitch_orig / pitch_edit
        let roots: std::collections::HashSet<&str> =
            clip_infos.iter().map(|info| info.root.as_str()).collect();
        for root in &roots {
            let (curve, _all_cache_hit, has_pitch_adjustment) =
                match crate::pitch_analysis::schedule::assemble_pitch_orig_from_cache(self, root) {
                    Some(v) => v,
                    None => continue,
                };

            self.ensure_params_for_root(root);
            let key = crate::pitch_analysis::build_root_pitch_key(self, root);

            let layout_key = crate::pitch_analysis::build_root_pitch_layout_key(self, root);
            if let Some(entry) = self.params_by_root_track.get_mut(*root) {
                entry.pitch_orig = curve;
                entry.pitch_orig_key = Some(key);
                entry.pitch_layout_key = Some(layout_key);
                entry.has_pitch_adjustment_active = has_pitch_adjustment;
            }
        }
    }

    /// 从 midi_note_data 构建一段 clip 时长内的回退音高曲线（单位：MIDI note number）。
    /// 时间映射与 `assemble_pitch_orig_from_cache` 中的 MIDI clip 路径保持一致。
    /// Loop（循环源）启用时，音符按媒体时长 D 的锚点回绕重复铺满整个 clip 长度
    /// （与音频渲染的 floor_mod 映射一致；纯 MIDI clip 无媒体 → D 退化为窗口跨度）。
    /// `loop_cycle = Some((周期D, 正放锚点, 倒放锚点末端))`；None 为非循环路径。
    pub(super) fn build_fallback_pitch_from_midi(
        length_sec: f64,
        fp: f64,
        midi_notes: &[MidiNoteEvent],
        playback_rate: f32,
        reversed: bool,
        src_start: f64,
        src_end: f64,
        loop_cycle: Option<(f64, f64, f64)>,
    ) -> Vec<f32> {
        let fp_sec = fp / 1000.0;
        let total_frames = ((length_sec.max(0.0) * 1000.0) / fp).ceil().max(1.0) as usize;
        let mut curve = vec![0.0f32; total_frames];
        let pr = if playback_rate.is_finite() && playback_rate > 0.0 {
            playback_rate as f64
        } else {
            1.0
        };
        let src_total = src_end - src_start;

        for note in midi_notes {
            let note_value = note.note;

            // Loop（循环源）：媒体时长锚点回绕放置（不能用窗口比较过滤可见性 ——
            // split 的环绕窗口 start > end 会把音符全部误判为越界）。
            if let Some((cycle_src_sec, fwd_anchor, rev_anchor_end)) = loop_cycle {
                if let Some(placement) = crate::state::place_note_occurrence_frames(
                    reversed,
                    playback_rate as f64,
                    fp,
                    fwd_anchor,
                    rev_anchor_end,
                    cycle_src_sec,
                    note.start_sec,
                    note.end_sec,
                ) {
                    for (write_start, write_end) in placement.write_ranges(total_frames) {
                        for f in write_start..write_end {
                            if note_value > curve[f] || curve[f] <= 0.0 {
                                curve[f] = note_value;
                            }
                        }
                    }
                    continue;
                }
            }

            let rel_start = (note.start_sec - src_start).max(0.0);
            let rel_end = (note.end_sec - src_start).min(src_total);
            if rel_end <= rel_start {
                continue;
            }

            let (eff_start, eff_end) = if reversed {
                (
                    (src_total - rel_end).max(0.0),
                    (src_total - rel_start).min(src_total),
                )
            } else {
                (rel_start, rel_end)
            };
            if eff_end <= eff_start {
                continue;
            }

            let frame_start = ((eff_start / pr) / fp_sec).round() as usize;
            let frame_end_raw = (eff_end / pr) / fp_sec;
            let frame_end_raw = frame_end_raw.round() as usize;
            {
                // 非 Loop：单次写入（Loop 已在上方 placement 分支处理）。
                let frame_end = frame_end_raw.min(total_frames);
                if frame_start < frame_end {
                    for f in frame_start..frame_end {
                        if note_value > curve[f] || curve[f] <= 0.0 {
                            curve[f] = note_value;
                        }
                    }
                }
            }
        }

        curve
    }

    /// 将 pitch_curve_to_midi_notes 输出的"提取时间"坐标重映射为 source-time 坐标，
    /// 以匹配 stretch（playback_rate）和倒放（reversed）参数。
    ///
    /// Loop（循环源）启用时（`loop_cycle = Some((周期D, 正放锚点, 倒放锚点末端))`），
    /// 提取时间按音频渲染的 floor_mod 锚点映射回**媒体文件域** `[0, D)`：
    ///   正放 s(proj) = floor_mod(source_start + proj·rate, D)
    ///   倒放 s(proj) = floor_mod(min(source_end, D) − proj·rate, D)
    /// 跨越回绕边界的音符会被拆分，保证存储坐标始终落在 [0, D) 内 —— 与
    /// assemble / emit / build_fallback 的音符放置算法使用同一坐标系。
    /// 非 Loop 保持既有窗口映射约定不变。
    fn remap_midi_note_times(
        notes: Vec<MidiNoteEvent>,
        length_sec: f64,
        src_start: f64,
        src_end: f64,
        playback_rate: f32,
        reversed: bool,
        loop_cycle: Option<(f64, f64, f64)>,
    ) -> Vec<MidiNoteEvent> {
        let mut out: Vec<MidiNoteEvent> = Vec::with_capacity(notes.len());
        // 速率净化提前：Loop 分支同样使用净化后的速率（非有限/过小的速率按
        // 1.0 处理），避免 NaN/负值把音符映射成垃圾坐标后被静默丢弃。
        let pr = if playback_rate.is_finite() && playback_rate > 0.0 {
            playback_rate as f64
        } else {
            1.0
        };

        for note in notes {
            let proj_start = note.start_sec; // 当前为提取时间（相对 clip 起点的项目时间）
            let proj_end = note.end_sec;

            if let Some((cycle, fwd_anchor, rev_anchor_end)) = loop_cycle {
                if !reversed {
                    // 正放：v = 锚点 + 消费量，直接对 D 取模得文件域坐标。
                    let v_start = proj_start * pr + fwd_anchor;
                    let v_end = proj_end * pr + fwd_anchor;
                    for (s, e) in split_range_into_periods(v_start, v_end, cycle) {
                        out.push(MidiNoteEvent {
                            start_sec: s,
                            end_sec: e,
                            ..note
                        });
                    }
                } else {
                    // 倒放：w = 倒放锚点 − 消费量，对 D 取模得文件域坐标。
                    let w_lo = rev_anchor_end - proj_end * pr;
                    let w_hi = rev_anchor_end - proj_start * pr;
                    for (s, e) in split_range_into_periods(w_lo, w_hi, cycle) {
                        out.push(MidiNoteEvent {
                            start_sec: s,
                            end_sec: e,
                            ..note
                        });
                    }
                }
                continue;
            }

            let src_total = src_end - src_start;

            let (new_start, new_end) = if reversed {
                let eff_start = (length_sec - proj_end) * pr;
                let eff_end = (length_sec - proj_start) * pr;
                let src_note_start = (src_total - eff_end).max(0.0);
                let src_note_end = (src_total - eff_start).min(src_total);
                (src_note_start + src_start, src_note_end + src_start)
            } else {
                (proj_start * pr + src_start, proj_end * pr + src_start)
            };

            out.push(MidiNoteEvent {
                start_sec: new_start,
                end_sec: new_end,
                ..note
            });
        }

        out
    }

    /// 将 pitch 曲线（Vec<f32> of MIDI note numbers）转换为 MidiNoteEvent 列表。
    /// 使用原始的浮点音高值，不进行半音量化。
    /// 相邻帧中音高差异极小时合并为一个事件。
    fn pitch_curve_to_midi_notes(
        curve: &[f32],
        frame_period_sec: f64,
        _total_length_sec: f64,
    ) -> Vec<MidiNoteEvent> {
        if curve.is_empty() {
            return vec![];
        }

        let mut notes: Vec<MidiNoteEvent> = Vec::new();
        let mut seg_start_frame: usize = 0;
        let mut current_note: f32 = curve[0];

        for i in 1..curve.len() {
            let note: f32 = curve[i];
            // 仅当音高差异大于 0.001 半音时才分段
            if (note - current_note).abs() > 0.001 {
                let start_sec = seg_start_frame as f64 * frame_period_sec;
                let end_sec = i as f64 * frame_period_sec;
                notes.push(MidiNoteEvent {
                    start_sec,
                    end_sec,
                    note: current_note,
                    velocity: 100,
                    channel: 0,
                    muted: false,
                    release_velocity: 0,
                });
                seg_start_frame = i;
                current_note = note;
            }
        }

        // 最后一段
        let end_sec = curve.len() as f64 * frame_period_sec;
        notes.push(MidiNoteEvent {
            start_sec: seg_start_frame as f64 * frame_period_sec,
            end_sec,
            note: current_note,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        });

        notes
    }

    /// 胶合音高参考块：合并多个同轨道音高参考块的 midi_note_data，
    /// 用空音高填充间隙，生成新的音高参考块。
    fn glue_pitch_clips(&mut self, selected: &[Clip], original_clip_ids: &[String]) {
        let start = selected.first().map(|c| c.start_sec).unwrap_or(0.0);
        let end = selected
            .iter()
            .map(|c| c.start_sec + c.length_sec)
            .fold(start, f64::max);
        let length = (end - start).max(0.01);

        self.ensure_project_end_sec(end);

        // 合并所有 midiNoteData，按时间偏移
        let mut merged_notes: Vec<MidiNoteEvent> = Vec::new();
        for clip in selected {
            let offset = clip.start_sec - start;
            if let Some(notes) = clip.pitch_source_notes() {
                for note in notes {
                    merged_notes.push(MidiNoteEvent {
                        start_sec: note.start_sec + offset,
                        end_sec: note.end_sec + offset,
                        note: note.note,
                        velocity: note.velocity,
                        channel: note.channel,
                        muted: note.muted,
                        release_velocity: note.release_velocity,
                    });
                }
            }
        }

        // 按 start_sec 排序
        merged_notes.sort_by(|a, b| {
            a.start_sec
                .partial_cmp(&b.start_sec)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // 填补间隙：如果两个连续音符之间存在空隙，插入 rest 音符
        let mut filled_notes: Vec<MidiNoteEvent> = Vec::new();
        let mut cursor = 0.0f64;
        for note in &merged_notes {
            if note.start_sec > cursor + 0.001 {
                // 间隙 > 1ms，插入 rest 音符
                filled_notes.push(MidiNoteEvent {
                    start_sec: cursor,
                    end_sec: note.start_sec,
                    note: 0.0, // rest
                    velocity: 0,
                    channel: 0,
                    muted: false,
                    release_velocity: 0,
                });
            }
            filled_notes.push(*note);
            cursor = note.end_sec;
        }

        // 如果末尾有剩余空间，也插入 rest
        if cursor < length - 0.001 {
            filled_notes.push(MidiNoteEvent {
                start_sec: cursor,
                end_sec: length,
                note: 0.0,
                velocity: 0,
                channel: 0,
                muted: false,
                release_velocity: 0,
            });
        }

        // 创建新的胶合音高参考块
        let mut glued = selected[0].clone();
        glued.id = new_id("clip");
        glued.name = "Glued".to_string();
        glued.start_sec = start;
        glued.length_sec = length;
        glued.set_pitch_reference_notes(filled_notes, true);
        glued.color = "cyan".to_string();
        glued.source_path = None;
        glued.source_path_relative = None;
        // 重置 source trim 和播放参数，使 midiNoteData 完整映射到 clip 时间轴
        glued.source_start_sec = 0.0;
        glued.source_end_sec = length;
        glued.playback_rate = 1.0;
        glued.reversed = false;
        // 音符已铺满整个胶合区间（含 rest），Loop 回绕不再有意义。
        glued.loop_enabled = false;
        glued.duration_sec = None;
        glued.duration_frames = None;
        glued.waveform_preview = None;
        glued.pitch_range = Some(PitchRange {
            min: 0.0,
            max: 127.0,
        });

        // 与音频 glue 一致：胶合产物是单 Take 新 Clip，清空继承的 takes 集合。
        glued.takes.clear();
        glued.active_take_id = None;
        glued.sync_take_from_flat();
        self.clips.retain(|c| !original_clip_ids.contains(&c.id));
        self.clips.push(glued.clone());
        self.selected_clip_id = Some(glued.id);
    }

    pub fn select_clip(&mut self, clip_id: Option<String>) {
        match clip_id {
            None => self.selected_clip_id = None,
            Some(id) => {
                if let Some(track_id) = self
                    .clips
                    .iter()
                    .find(|c| c.id == id)
                    .map(|c| c.track_id.clone())
                {
                    self.selected_clip_id = Some(id);
                    self.selected_track_id = Some(track_id);
                }
            }
        }
    }

    /// 导入一个媒体文件作为新 Clip。
    ///
    /// `channel_decision` 由调用方在**锁外**按导入声道策略预先算好
    /// （见 `crate::channel_policy::precompute_decision`）：本函数在持锁状态
    /// 下运行，绝不能在此解码音频。`ChannelResolution::NOOP` 表示什么都不写。
    ///
    /// `display_name` 是 clip 的**显示名**；为 `None` 时退回磁盘文件名。拖放导入
    /// 的磁盘名是 `import_<uuid>.wav`（避免同名覆盖），用户看到的却应该是
    /// `01.wav` —— 两者必须分开表达，否则每个拖进来的音频块都叫 import_xxxx。
    pub fn import_audio_item(
        &mut self,
        audio_path: &str,
        track_id: Option<String>,
        start_sec: Option<f64>,
        channel_decision: crate::channel_policy::ChannelResolution,
        display_name: Option<&str>,
    ) -> String {
        let name = display_name
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                Path::new(audio_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Audio")
                    .to_string()
            });

        let mut duration_sec: Option<f64> = None;
        let mut duration_frames: Option<u64> = None;
        let mut source_sample_rate: Option<u32> = None;
        let mut waveform_preview: Option<Vec<f32>> = None;

        // 视频文件导入只做 O(1) header 探测，不在导入线程里全量解码；
        // 波形由前端按需异步请求峰值缓存生成。
        let is_video_source = crate::media::is_video_extension(Path::new(audio_path));
        let import_info = if is_video_source {
            crate::audio_utils::try_read_audio_header_only(Path::new(audio_path))
        } else {
            crate::audio_utils::try_read_wav_info(Path::new(audio_path), 4096)
        };

        match import_info {
            Some(info) => {
                if crate::log_policy::probes_enabled() {
                    let mut max_amp = 0.0f32;
                    for &v in info.waveform_preview.iter() {
                        if v.is_finite() {
                            max_amp = max_amp.max(v.abs());
                        }
                    }
                    let head: Vec<String> = info
                        .waveform_preview
                        .iter()
                        .take(8)
                        .map(|v| format!("{:.4}", v))
                        .collect();
                    log::warn!(
                        "import_audio_item: audio_info ok: total_frames={}, sample_rate={}, duration_sec={:.6}, preview_len={}, preview_max={:.4}, preview_head=[{}]",
                        info.total_frames,
                        info.sample_rate,
                        info.duration_sec,
                        info.waveform_preview.len(),
                        max_amp,
                        head.join(", ")
                    );
                }
                duration_sec = Some(info.duration_sec);
                duration_frames = Some(info.total_frames);
                source_sample_rate = Some(info.sample_rate);
                waveform_preview = Some(info.waveform_preview);
            }
            None => {
                if crate::log_policy::probes_enabled() {
                    let exists = Path::new(audio_path).exists();
                    log::error!(
                        "import_audio_item: audio_info FAILED: path_exists={} path={}",
                        exists,
                        audio_path
                    );
                }
            }
        }

        // 使用精确的frame计算length_sec（直接用秒，不依赖BPM）
        let computed_length_sec =
            if let (Some(frames), Some(sr)) = (duration_frames, source_sample_rate) {
                frames as f64 / sr as f64
            } else {
                duration_sec.unwrap_or(4.0)
            };

        let clip_id = self.add_clip(
            track_id,
            Some(name),
            start_sec,
            Some(computed_length_sec),
            Some(audio_path.to_string()),
        );

        // DEBUG: 打印导入clip时的关键参数
        if crate::log_policy::probes_enabled() {
            log::warn!(
                "import_audio_item: clip created: clip_id={}, duration_frames={:?}, sample_rate={:?}, computed_length_sec={:.6}",
                &clip_id[..8.min(clip_id.len())],
                duration_frames,
                source_sample_rate,
                computed_length_sec
            );
        }

        if let Some(c) = self.clips.iter_mut().find(|c| c.id == clip_id) {
            c.duration_sec = duration_sec;
            c.duration_frames = duration_frames;
            c.source_sample_rate = source_sample_rate;
            c.waveform_preview = waveform_preview;
            // 文件元数据 + 内容指纹已由 add_clip → populate_clip_file_metadata 填充，
            // 此处只需确保 waveform_preview 等音频信息正确落盘即可。
            // 投影字段被直接覆盖，必须写回 Take 权威数据 —— 否则 take 里的
            // 旧元数据会在下次 normalize/sync 时回流覆盖这里的值（例如视频
            // header-only 探测与 add_clip 内完整解码结果存在差异时）。
            c.sync_take_from_flat();
            // 导入声道策略（锁外已判定）：把"假立体声"折叠为单声道，使渲染
            // 退回单声道路径；同时落下判定档案（"读不到"的记待重试，让后台
            // 扫描下次接着补）。apply_resolution 是零成本操作，不会在锁内解码。
            if let Some(take) = c.takes.first_mut() {
                if crate::channel_policy::apply_resolution(take, channel_decision).mode_changed {
                    let take = take.clone();
                    take.apply_to_clip(c);
                }
            }
        }
        clip_id
    }

    /// 将目标 Clip 的源媒体替换为新文件。
    ///
    /// 语义边界：只替换 **active take** 的媒体（经投影写入后 sync 回该 Take）；
    /// inactive takes 保留各自的旧源文件。这与"切换 take 对比不同素材"的
    /// 多 take 用法一致 —— 整体替换全部 take 属于破坏性操作，如需提供应
    /// 作为独立命令并向前端明示。
    pub fn replace_clip_sources(
        &mut self,
        clip_ids: &[String],
        new_source_path: &str,
        replace_same_source: bool,
    ) -> usize {
        if clip_ids.is_empty() || new_source_path.trim().is_empty() {
            return 0;
        }

        let target_id_set: HashSet<&str> = clip_ids.iter().map(|id| id.as_str()).collect();
        let mut old_source_set: HashSet<String> = HashSet::new();
        for clip in &self.clips {
            if target_id_set.contains(clip.id.as_str()) {
                if let Some(path) = clip.source_path.as_ref() {
                    old_source_set.insert(path.clone());
                }
            }
        }

        // 目标文件的头信息。WAV 走 hound（顺带拿到波形预览）；非 WAV 时
        // `try_read_wav_info` 只认 WAV、各项全为 None（Clip 会丢掉时长、渲染
        // 按 4 秒回退），因此再补一次 O(1) 的容器探测，与导入路径同口径。
        let wav_info = try_read_wav_info(Path::new(new_source_path), 4096);
        let container_header = if wav_info.is_some() {
            None
        } else {
            crate::audio_utils::try_read_audio_header_only(Path::new(new_source_path))
        };
        let duration_sec = wav_info
            .as_ref()
            .map(|v| v.duration_sec)
            .or_else(|| container_header.as_ref().map(|v| v.duration_sec));
        let duration_frames = wav_info
            .as_ref()
            .map(|v| v.total_frames)
            .or_else(|| container_header.as_ref().map(|v| v.total_frames));
        let source_sample_rate = wav_info
            .as_ref()
            .map(|v| v.sample_rate)
            .or_else(|| container_header.as_ref().map(|v| v.sample_rate));
        let new_channels = wav_info
            .as_ref()
            .map(|v| v.channels)
            .or_else(|| container_header.as_ref().map(|v| v.channels))
            .filter(|channels| *channels > 0);
        let waveform_preview = wav_info.map(|v| v.waveform_preview);

        // 记录新源文件的元数据 + 内容指纹
        let new_meta = std::fs::metadata(new_source_path).ok();
        let new_mtime = new_meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs());
        let new_size = new_meta.as_ref().map(|m| m.len());
        let new_fp = crate::audio_utils::compute_file_fingerprint(Path::new(new_source_path));
        if new_fp.is_none() {
            log::warn!(
                "[replace_clip_sources] WARNING: compute_file_fingerprint failed for path={} (file may be locked), keeping old fingerprint",
                new_source_path
            );
        }

        let mut changed = 0usize;
        for clip in &mut self.clips {
            let direct_match = target_id_set.contains(clip.id.as_str());
            let same_source_match = replace_same_source
                && clip
                    .source_path
                    .as_ref()
                    .map(|p| old_source_set.contains(p))
                    .unwrap_or(false);

            if !direct_match && !same_source_match {
                continue;
            }

            clip.source_path = Some(new_source_path.to_string());
            clip.source_path_relative = None;
            clip.duration_sec = duration_sec;
            clip.duration_frames = duration_frames;
            clip.source_sample_rate = source_sample_rate;
            clip.source_file_mtime = new_mtime;
            clip.source_file_size = new_size;
            // 仅在新指纹成功计算时才更新，避免因文件锁等原因丢失指纹数据
            if let Some(fp) = new_fp {
                clip.source_file_fingerprint = Some(fp);
            }
            // 声道数必须跟着换成**新文件**的：留着旧文件的声道数会经投影污染
            // 下游的 `effective_channels`，把扇出倍数算错（单声道文件按立体声
            // 跑两遍，或立体声文件只跑一遍）。
            clip.source_channels = new_channels;
            clip.waveform_preview = waveform_preview.clone();
            clip.sync_take_from_flat();
            // 判定档案必须作废：它记录的是**旧文件**的判定上下文（指纹/区间），
            // 新文件既可能不是同一个声道数，也可能不是同一个结论。清空后由
            // 可恢复扫描按当前策略重判 —— 这也是"重链媒体"这条路径此前完全
            // 绕过声道判定的修复点（旧实现让重链后的 Take 永远保持旧结论，
            // 而工程一旦存成 v5 就再没有第二次机会）。
            for take in clip.takes.iter_mut() {
                if take.source_path.as_deref() == Some(new_source_path) {
                    take.source_channels = new_channels;
                    take.channel_decision = None;
                }
            }
            changed += 1;
        }

        changed
    }
}

#[cfg(test)]
mod slip_guard_tests {
    use super::*;

    /// **非有限的源窗口必须被忽略，而不是 panic**（I-09）。
    ///
    /// 【为什么这条测试值得存在】Alt+Slip 的输入来自指针位移，合成事件 / 极端缩放
    /// 都可能送进 NaN / Inf。内核里所有 clamp 的边界都是常量，NaN 不会被 clamp
    /// 拦住 —— 只要有一条路径把它写进状态，之后每一帧的投影都会产出 NaN 坐标，
    /// 表现为「整个时间轴消失」或直接崩溃。
    #[test]
    fn a_non_finite_source_window_is_ignored_not_panicked() {
        let mut state = TimelineState::default();
        let track = state.tracks[0].id.clone();
        let clip = state
            .create_midi_clip(Some(track), 0.0, 4.0, "slip".into(), None, None)
            .unwrap();
        let (before_start, before_end) = {
            let c = state.clips.iter().find(|c| c.id == clip).unwrap();
            (c.source_start_sec, c.source_end_sec)
        };
        state.set_clip_state(
            &clip,
            None,
            None,
            None,
            Some(f64::NAN),
            Some(f64::INFINITY),
            None,
            None,
            None,
            None,
        );
        let after = state.clips.iter().find(|c| c.id == clip).unwrap();
        assert_eq!(after.source_start_sec, before_start, "NaN 不得写进窗口");
        assert_eq!(after.source_end_sec, before_end, "Inf 不得写进窗口");
        assert!(after.source_start_sec.is_finite());
        assert!(after.source_end_sec.is_finite());

        // 合法的平移仍然生效（护栏不能把正常路径一起挡掉）。
        state.set_clip_state(
            &clip,
            None,
            None,
            None,
            Some(before_start + 0.5),
            Some(before_end + 0.5),
            None,
            None,
            None,
            None,
        );
        let moved = state.clips.iter().find(|c| c.id == clip).unwrap();
        assert!((moved.source_start_sec - (before_start + 0.5)).abs() < 1e-9);
    }

    /// **把源窗口推到 ±1e6 之后，MIDI 内容与来源规则必须原样保留**（G-1）。
    ///
    /// 【为什么这条测试值得存在】报告 6 的崩溃修好之后，真正需要钉住的是**它没有
    /// 顺手改坏别的东西**。Slip 只该平移源窗口；而 MIDI Take 与音高来源都是"内容
    /// 上的可选字段"，一次越界的 clamp 若写错位置（例如写进了 take 重建路径），
    /// 症状会是"拖一下，这条 take 的 MIDI 内容没了"——它不崩、不报错，只是内容
    /// 消失，而用户的工程里已经存不回来了。
    ///
    /// 因此判据是三条：take 还在、来源还开着、窗口本身仍然有限。
    #[test]
    fn slip_with_extreme_window_keeps_the_take_intact() {
        let mut state = TimelineState::default();
        let track = state.tracks[0].id.clone();
        let clip = state
            .create_midi_clip(
                Some(track),
                0.0,
                4.0,
                "slip-midi".into(),
                Some(crate::midi_take::PitchSourceOptions::default()),
                None,
            )
            .unwrap();

        {
            let before = state.clips.iter().find(|c| c.id == clip).unwrap();
            assert!(
                before.midi_take.is_some(),
                "前提：这条片段必须带着 MIDI Take"
            );
            assert!(before.has_pitch_source(), "前提：这条片段必须已是音高来源");
        }

        for (start, end) in [
            (1_000_000.0_f64, 1_000_004.0_f64),
            (-1_000_000.0, -999_996.0),
        ] {
            state.set_clip_state(
                &clip,
                None,
                None,
                None,
                Some(start),
                Some(end),
                None,
                None,
                None,
                None,
            );
            let after = state.clips.iter().find(|c| c.id == clip).unwrap();
            assert!(after.midi_take.is_some(), "Slip 不得顺带丢掉 MIDI Take");
            assert!(after.has_pitch_source(), "Slip 不得顺带关掉音高来源");
            assert!(after.source_start_sec.is_finite());
            assert!(after.source_end_sec.is_finite());
            assert!((after.source_start_sec - start.clamp(-1_000_000.0, 1_000_000.0)).abs() < 1e-9);
        }
    }
}
