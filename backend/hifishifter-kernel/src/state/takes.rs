//! `TimelineState` 的 **Take 命令层**：take 与 flat 投影的同步、倒放、声道模式、
//! 打包（pack）与展开（explode）。
//!
//! 【为什么单独一个文件】Take 是"一个 clip 装多个版本"的域逻辑，与 Clip 的几何
//! 命令（[`super::clips`]）关注点不同。方法从 `model.rs` 的巨型 `impl` 块机械
//! 搬家而来 —— 零行为变化；类型真值仍在 [`super::model`]。

use super::model::*;
use crate::midi_take::{
    MidiPreviewPatch, MidiPreviewSettings, PitchSourceOptions, PitchSourceState, PitchSourceTarget,
};

impl TimelineState {
    /// 全部 Clip 统一规范化 Take：旧工程（takes 为空）由 active 投影生成
    /// 单 Take；新工程把 active take 物化到内存投影。
    ///
    /// 同时执行旧 Fade 曲线字段的一次性兼容迁移（v3 / 早期开发版 v4 的
    /// 命名曲线字符串 → REAPER 形状/曲率模型）。工程加载、剪贴板片段
    /// 合并等所有反序列化边界都会经过这里，确保迁移不遗漏。
    pub fn normalize_clip_takes(&mut self) {
        for clip in &mut self.clips {
            clip.reconcile_legacy_fade_fields();
            clip.normalize_takes();
        }
        // 加载/撤销边界顺手修一次悬空出处：工程文件可能来自「源片段已被删除」的
        // 那一刻（保存与删除之间没有中间态可落盘，但撤销/合并可以造出来）。
        self.project_pitch_references();
    }

    /// 把全部 Clip 的 active 投影写回对应 Take（运行时字段修改后的同步）。
    pub fn sync_clip_takes_from_flat(&mut self) {
        for clip in &mut self.clips {
            clip.sync_take_from_flat();
        }
    }

    /// 把源片段的 MIDI 内容挂到目标片段的 active take 上，并打开音高参考。
    ///
    /// 写的是**目标 take 自己**（音频 + MIDI 同一个 take）—— 与 ARA 同构。
    /// 不新建片段、不新建轨道、不新建 take（I707）。
    ///
    /// 【为什么关掉试听】参考不是用来听的：用户要的是「人声跟着这段 MIDI 的音高
    /// 线唱」，不是「再听一遍这段 MIDI」。试听开着会让人声与参考音同时响，
    /// 而用户会以为是双重播放的 bug。
    ///
    /// 【为什么名字要改成「参考 · X」】这条 take 的内容从此不是本片段自己的：
    /// 打开 MIDI 编辑器时用户必须一眼看出它从哪来，否则「我什么时候给人声画过
    /// 这些音符」就是必然的下一个问题。
    ///
    /// 【为什么源窗口不被覆盖】目标片段通常是有音频的（`source_path` 非空），
    /// `set_midi_take` 只在纯 MIDI take 上补 `source_end_sec`；人声的裁剪窗口
    /// 由它自己决定，挂一条参考不该让它跳回内容长度。
    pub fn attach_midi_pitch_source(
        &mut self,
        target_clip_id: &str,
        source_clip_id: &str,
        source_take_id: Option<&str>,
        options: PitchSourceOptions,
    ) -> Result<super::AttachPitchSourceOutcome, String> {
        let request = super::AttachPitchSourceRequest {
            clip_id: target_clip_id.to_string(),
            source_clip_id: source_clip_id.to_string(),
            take_id: source_take_id.map(str::to_string),
            options: Some(options),
        };
        // 校验先行：命令层在 checkpoint 之前会再跑一遍，这里再跑一次是为了让
        // 「直接调本方法」的调用方也拿到同一条错误。
        self.validate_attach_midi_pitch_source(&request)?;
        // 1. 读源内容（克隆）。读不到就是 not_a_midi_take —— 校验已经排除。
        let source = self
            .clips
            .iter()
            .find(|clip| clip.id == source_clip_id)
            .ok_or_else(|| format!("clip_not_found: {source_clip_id}"))?;
        let source_take = match source_take_id.filter(|id| !id.is_empty()) {
            Some(id) => source
                .takes
                .iter()
                .find(|take| take.id == id)
                .ok_or_else(|| format!("take_not_found: {id}"))?,
            None => source
                .takes
                .get(source.active_take_index())
                .ok_or_else(|| "take_not_found".to_string())?,
        };
        let mut data = source_take
            .midi_take
            .clone()
            .ok_or_else(|| "not_a_midi_take".to_string())?;
        let source_name = source.name.clone();
        // 2. 参考不是用来听的：打开来源、关掉试听。
        data.pitch_source = PitchSourceState::enabled_with(options);
        data.preview.enabled = false;
        // 3. 名字说出它的来历。
        data.name = format!("参考 · {source_name}");
        // 4. 出处：只记身份，不参与压平（压平仍只有 flatten_with 一条路）。
        data.pitch_target = PitchSourceTarget::Clip {
            clip_id: source_clip_id.to_string(),
            take_id: source_take_id
                .filter(|id| !id.is_empty())
                .map(str::to_string),
        };
        let note_count = data.notes.len();
        // 5. 写目标 take 自己。
        let clip = self
            .clips
            .iter_mut()
            .find(|clip| clip.id == target_clip_id)
            .ok_or_else(|| format!("clip_not_found: {target_clip_id}"))?;
        let index = clip.active_take_index();
        let take = clip
            .takes
            .get_mut(index)
            .ok_or_else(|| "take_not_found".to_string())?;
        take.set_midi_take(data);
        // 6. 目标 take → 片段投影。
        let active = clip.active_take().clone();
        active.apply_to_clip(clip);
        Ok(super::AttachPitchSourceOutcome {
            note_count,
            source_name,
        })
    }

    /// 把悬空的「取自 MIDI 片段」出处回落成自己的音符，返回回落条数。
    ///
    /// 【为什么需要它】出处是一个 id。源片段被删掉、源 take 被删掉、或者源 take
    /// 不再是 MIDI 内容之后，这个 id 就悬空了：横幅还会写「取自「Bass」」，
    /// 而音符其实早就是本 take 自己的了。
    ///
    /// 【为什么只改出处、不动音符】音符是用户看得见、可撤销的内容；删掉一条源
    /// 片段不该顺带删掉另一条片段的内容。回落之后人声继续按已经写进来的音符唱。
    pub fn project_pitch_references(&mut self) -> usize {
        // 先把「哪些出处仍然有效」算成 owned 集合，再统一回落 —— 这样只有一次
        // 可变借用，也不会在遍历时读到半改的状态。
        let mut midi_take_ids: std::collections::HashMap<
            String,
            std::collections::HashSet<String>,
        > = std::collections::HashMap::new();
        let mut clips_with_active_midi: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for clip in &self.clips {
            let ids: std::collections::HashSet<String> = clip
                .takes
                .iter()
                .filter(|take| take.midi_take.is_some())
                .map(|take| take.id.clone())
                .collect();
            if clip.active_take().midi_take.is_some() {
                clips_with_active_midi.insert(clip.id.clone());
            }
            midi_take_ids.insert(clip.id.clone(), ids);
        }
        let mut repaired = 0usize;
        for clip in &mut self.clips {
            let mut dirty = false;
            for take in &mut clip.takes {
                let Some(data) = take.midi_take.as_mut() else {
                    continue;
                };
                let Some(target) = data.pitch_reference() else {
                    continue;
                };
                let source_clip_id = target.clip_id().unwrap_or_default().to_string();
                let alive = match target.take_id() {
                    Some(take_id) => midi_take_ids
                        .get(&source_clip_id)
                        .is_some_and(|ids| ids.contains(take_id)),
                    None => clips_with_active_midi.contains(&source_clip_id),
                };
                if alive {
                    continue;
                }
                data.pitch_target = PitchSourceTarget::Own;
                // 出处不进 content_hash（派生规则不是内容），因此不重算哈希。
                dirty = true;
                repaired += 1;
            }
            if dirty {
                let active = clip.active_take().clone();
                active.apply_to_clip(clip);
            }
        }
        repaired
    }

    /// 修改某条 Take 的**音高来源**（I20）。独立 App 的唯一写入口；插件侧由
    /// `EditState.midi_pitch_sources` 持久化后在投影边界调用。
    ///
    /// 补丁语义：`enabled` 只翻开关，`options` 只改规则，两者互不牵连。
    /// 关掉来源时规则**原样保留**（重开不需要重新选一遍），且**内容一个音符都不动**：
    /// 派生是内容的函数，取消派生不会改写内容（旧实现「切回 MIDI Take 时音符还在」
    /// 的期待必须继续成立）。
    ///
    /// 【为什么不再同时改试听】音高来源与试听是两根正交的轴：用户可以既是来源又
    /// 要试听，也可以两者都不是。开关只改开关。
    ///
    /// 【`keep_indices` 为什么用静音表达"只要这几枚"】静音是已有的、可见的、
    /// 可撤销的、可编辑的内容属性，而 flatten 本来就跳过静音音符。用一个新的
    /// "是否参与派生"标志会造出第二个"音符是否有效"的概念，而它与静音的区别
    /// 用户永远说不清。
    pub fn set_midi_pitch_source(
        &mut self,
        clip_id: &str,
        take_id: Option<&str>,
        update: crate::state::PitchSourceUpdate,
    ) -> Result<(), String> {
        // 校验先行：命令层在 checkpoint 之前会再跑一遍（`validate_midi_pitch_source`），
        // 这里再跑一次是为了让"直接调本方法"的调用方也拿到同一条错误。
        self.validate_midi_pitch_source(clip_id, take_id, &update)?;
        let clip = self
            .clips
            .iter_mut()
            .find(|clip| clip.id == clip_id)
            .ok_or_else(|| format!("clip_not_found: {clip_id}"))?;
        let take = match take_id.filter(|id| !id.is_empty()) {
            Some(id) => clip
                .takes
                .iter_mut()
                .find(|take| take.id == id)
                .ok_or_else(|| format!("take_not_found: {id}"))?,
            None => {
                let index = clip.active_take_index();
                clip.takes
                    .get_mut(index)
                    .ok_or_else(|| "take_not_found".to_string())?
            }
        };
        let data = take
            .midi_take
            .as_mut()
            .ok_or_else(|| "not_a_midi_take".to_string())?;
        // 【CAS 必须在任何写入之前】否则"哈希不符"会在内容已经被改了一半之后才报错。
        if let Some(expected) = update
            .expected_content_hash
            .as_deref()
            .filter(|hash| !hash.is_empty())
        {
            if data.content_hash != expected {
                return Err("midi_pitch_source_stale".into());
            }
        }
        if let Some(keep) = update.keep_indices.as_deref() {
            if keep.iter().any(|index| *index >= data.notes.len()) {
                return Err("midi_pitch_source_invalid_index".into());
            }
            let wanted: std::collections::HashSet<usize> = keep.iter().copied().collect();
            for (index, note) in data.notes.iter_mut().enumerate() {
                note.muted = !wanted.contains(&index);
            }
        }
        // 【补丁语义】只改传入的字段。关掉来源不动规则，改规则不动开关 ——
        // 这正是「关掉再打开会丢掉选过的音符」的修法：开关不是规则。
        if let Some(enabled) = update.enabled {
            data.pitch_source.enabled = enabled;
        }
        if let Some(options) = update.options {
            data.pitch_source.options = options;
        }
        // 静音改了内容（它进 content_hash），因此哈希必须重算。
        data.refresh_hash();
        // 旧镜像必须跟着来源走：时间轴的旧读取路径仍靠它画曲线。
        take.sync_legacy_midi_mirror();
        let active = clip.active_take().clone();
        active.apply_to_clip(clip);
        Ok(())
    }

    /// 以**补丁语义**修改 MIDI 试听设置：只改传入字段，其余保留。
    ///
    /// 只影响监听，不参与 `pitch_orig`。
    pub fn set_midi_preview_patch(
        &mut self,
        clip_id: &str,
        take_id: Option<&str>,
        patch: MidiPreviewPatch,
    ) -> Result<(), String> {
        let clip = self
            .clips
            .iter_mut()
            .find(|clip| clip.id == clip_id)
            .ok_or_else(|| format!("clip_not_found: {clip_id}"))?;
        let take = match take_id.filter(|id| !id.is_empty()) {
            Some(id) => clip
                .takes
                .iter_mut()
                .find(|take| take.id == id)
                .ok_or_else(|| format!("take_not_found: {id}"))?,
            None => {
                let index = clip.active_take_index();
                clip.takes
                    .get_mut(index)
                    .ok_or_else(|| "take_not_found".to_string())?
            }
        };
        let data = take
            .midi_take
            .as_mut()
            .ok_or_else(|| "not_a_midi_take".to_string())?;
        patch.apply(&mut data.preview);
        let active = clip.active_take().clone();
        active.apply_to_clip(clip);
        Ok(())
    }

    /// 修改 MIDI 试听开关/音量。只影响监听，不参与 `pitch_orig`。
    pub fn set_midi_preview(
        &mut self,
        clip_id: &str,
        take_id: Option<&str>,
        settings: MidiPreviewSettings,
    ) -> Result<(), String> {
        let clip = self
            .clips
            .iter_mut()
            .find(|clip| clip.id == clip_id)
            .ok_or_else(|| format!("clip_not_found: {clip_id}"))?;
        let take = match take_id {
            Some(id) => clip
                .takes
                .iter_mut()
                .find(|take| take.id == id)
                .ok_or_else(|| format!("take_not_found: {id}"))?,
            None => {
                let index = clip.active_take_index();
                clip.takes
                    .get_mut(index)
                    .ok_or_else(|| "take_not_found".to_string())?
            }
        };
        let data = take
            .midi_take
            .as_mut()
            .ok_or_else(|| "not_a_midi_take".to_string())?;
        data.preview = settings;
        let active = clip.active_take().clone();
        active.apply_to_clip(clip);
        Ok(())
    }

    /// 翻转单个 Take 的播放方向（正放 ↔ 倒放）。
    ///
    /// 与 [`TimelineState::patch_clip_state`] 的方向翻转同口径：按翻转前的
    /// 消费窗口换算该 Take 的源窗口/Loop 锚点（span 用该 Take 的组合消费
    /// 速率），使消费内容不变。**不**受“同步编辑所有 Take”影响 —— 这是
    /// 针对单个 Take 的内容操作。
    ///
    /// 返回该 Take 是否为 active take（调用方据此决定是否需要重调度音频
    /// 分析/共振峰重建 —— inactive take 的翻转不改变当前可听内容）。
    pub fn set_clip_take_reversed(
        &mut self,
        clip_id: &str,
        take_id: &str,
        reversed: bool,
    ) -> Result<bool, String> {
        let clip = self
            .clips
            .iter_mut()
            .find(|c| c.id == clip_id)
            .ok_or_else(|| format!("clip not found: {clip_id}"))?;
        let clip_len = clip.length_sec;
        let clip_rate = clip.clip_playback_rate;
        let is_active = clip.active_take_id.as_deref() == Some(take_id);
        if is_active {
            // active take 以内存投影为消费权威：先把 flat 物化到 Take 条目，
            // 避免条目滞后的窗口被当作翻转前的消费窗口。
            clip.sync_take_from_flat();
        }
        let take = clip
            .takes
            .iter_mut()
            .find(|t| t.id == take_id)
            .ok_or_else(|| format!("take not found: {take_id}"))?;
        if take.reversed != reversed {
            flip_take_playback_direction(take, clip_len, clip_rate as f64);
            take.reversed = reversed;
        }
        if is_active {
            // active take 的翻转改变可听内容：物化到内存投影。
            let take = take.clone();
            take.apply_to_clip(clip);
        }
        Ok(is_active)
    }

    /// 设置 Take 的声道模式（0..=4，对齐 REAPER CHANMODE）。
    ///
    /// 返回该 Take 是否为 active take（active 的模式改变可听内容与渲染缓存
    /// 语义，调用方据此决定是否重调度分析/共振峰重建）。
    pub fn set_clip_take_channel_mode(
        &mut self,
        clip_id: &str,
        take_id: &str,
        channel_mode: i32,
    ) -> Result<bool, String> {
        let mode = crate::channel_mode::TakeChannelMode::from_raw(channel_mode);
        let clip = self
            .clips
            .iter_mut()
            .find(|c| c.id == clip_id)
            .ok_or_else(|| format!("clip not found: {clip_id}"))?;
        let is_active = clip.active_take_id.as_deref() == Some(take_id);
        if is_active {
            // active take 以内存投影为消费权威：先物化，避免投影中的旧模式
            // 在下方 apply_to_clip 时把新值覆盖回去。
            clip.sync_take_from_flat();
        }
        let take = clip
            .takes
            .iter_mut()
            .find(|t| t.id == take_id)
            .ok_or_else(|| format!("take not found: {take_id}"))?;
        take.channel_mode = mode.raw();
        // 用户显式设置 ⇒ 盖"用户决定"封印：自动声道扫描从此永不改写这个 Take。
        // 封印必须记下**用户选的模式**，否则它不可信、会被加载边界当作伪造档案
        // 清掉（见 `clear_untrusted_channel_seals`）。
        take.channel_decision = Some(crate::channel_decision::ChannelDecisionRecord::user(
            take.channel_mode,
        ));
        if is_active {
            let take = take.clone();
            take.apply_to_clip(clip);
        }
        Ok(is_active)
    }

    /// 把选中的多个 Clip 聚合为一个多 Take Clip。
    ///
    /// - 结果 Clip 的时间范围为所有源 Clip 的最小起点～最大终点；
    /// - 每个源 Clip 的全部 Take 都进入结果 Clip，并按源 Clip 在时间轴上的
    ///   原始位置换算 source 窗口（正放/倒放/Loop 分别处理），使内容在
    ///   时间轴上保持原对齐；
    /// - 结果 Clip 放在 `clip_ids` 第一个源 Clip 的轨道上，并删除所有源 Clip。
    pub fn pack_clips_into_takes(&mut self, clip_ids: &[String]) -> Option<String> {
        let mut sources: Vec<Clip> = Vec::new();
        for id in clip_ids {
            if let Some(clip) = self.clips.iter().find(|c| c.id == *id) {
                if !sources.iter().any(|c| c.id == clip.id) {
                    sources.push(clip.clone());
                }
            }
        }
        if sources.len() < 2 {
            return None;
        }

        let track_id = sources[0].track_id.clone();
        let start = sources
            .iter()
            .map(|c| c.start_sec)
            .fold(f64::INFINITY, f64::min)
            .max(0.0);
        let end = sources
            .iter()
            .map(|c| c.start_sec + c.length_sec)
            .fold(f64::NEG_INFINITY, f64::max)
            .max(start + 0.01);
        let length = (end - start).max(0.01);

        let mut packed_takes: Vec<ClipTake> = Vec::new();
        for source in &mut sources {
            source.normalize_takes();
            // 源 Clip 在合并区间内的本地偏移（start 为全部源的最小起点，
            // 故 delta ≥ 0）。打包后每个 Take 的内容必须仍在自己原本的
            // 时间位置出声：
            // - 非 Loop 正放：窗口 [ss,se) 整体前移 δ·rate —— 新起点
            //   ss−δ·r 使内容在 t=δ 处开始播放（负起点 = 前导静音），
            //   窗口长度保持源自身的裁剪长度，其余区段渲染静音；
            // - 非 Loop 倒放：消费锚点是 source_end，整体后移 δ·rate；
            // - Loop：回绕发生在整个媒体文件上，按锚点在 mod-D 域内
            //   平移（正放减、倒放加），容器全长由回绕铺满。
            // 注意：与 split 不同，这里**有意**不继承源 Clip 的 fade/
            // muted/snap_offset/formant 覆盖 —— 打包产物是全新的多 Take
            // 容器，这些 Item 级属性以第一个源之外的默认值起步。
            let delta = (source.start_sec - start).max(0.0);
            for take in &source.takes {
                let source_clip_rate =
                    if source.clip_playback_rate.is_finite() && source.clip_playback_rate > 1e-6 {
                        source.clip_playback_rate as f64
                    } else {
                        1.0
                    };
                let take_rate = if take.playback_rate.is_finite() && take.playback_rate > 1e-6 {
                    take.playback_rate as f64
                } else {
                    1.0
                };
                // 原 Clip 级速率并入新 Take；新 Clip 级速率归一为 1，
                // 因此时间轴消费速率保持不变。
                let rate = source_clip_rate * take_rate;
                let mut packed = take.clone();
                packed.id = new_id("take");
                if source.takes.len() > 1 {
                    packed.name = format!("{} · {}", source.name, packed.name);
                } else if !source.name.is_empty() {
                    packed.name = source.name.clone();
                }
                packed.playback_rate = (rate as f32).clamp(0.1, 10.0);
                if take.loop_enabled {
                    match clip_take_media_duration_sec(take).filter(|d| d.is_finite() && *d > 1e-9)
                    {
                        Some(media_total) => {
                            let wrap = |value: f64| -> f64 {
                                let m = value % media_total;
                                if m < 0.0 {
                                    m + media_total
                                } else {
                                    m
                                }
                            };
                            if take.reversed {
                                packed.source_end_sec = wrap(take.source_end_sec + delta * rate);
                            } else {
                                packed.source_start_sec =
                                    wrap(take.source_start_sec - delta * rate);
                            }
                        }
                        None => {
                            // 媒体时长未知：退化为不回绕的相位平移（尽力而为）。
                            if take.reversed {
                                packed.source_end_sec = take.source_end_sec + delta * rate;
                            } else {
                                packed.source_start_sec = take.source_start_sec - delta * rate;
                            }
                        }
                    }
                } else if take.reversed {
                    packed.source_end_sec = take.source_end_sec + delta * rate;
                    packed.source_start_sec = take.source_start_sec + delta * rate;
                } else {
                    packed.source_start_sec = take.source_start_sec - delta * rate;
                    packed.source_end_sec = take.source_end_sec - delta * rate;
                }
                if let Some(notes) = packed.midi_note_data.as_mut() {
                    for note in notes {
                        note.start_sec += delta;
                        note.end_sec += delta;
                    }
                }
                // 【跨 Clip 聚合必须折算 item 层】旧 take 增益与旧 Clip(item)
                // 增益在源 Clip 上是相乘关系；新容器只有 take 一层可承载，
                // 因此把 item 折进 take，并把新 Clip 的 item 层保持 1.0。
                // 源 Clip 静音时把它的 take 折成 0：内容仍在，切过去是静音，
                // 而不是“打包后突然出声”。
                let mute_fold = if source.muted { 0.0 } else { 1.0 };
                packed.gain =
                    crate::gain::clamp_take_gain(packed.gain * source.item_gain() * mute_fold);
                packed_takes.push(packed);
            }
        }
        if packed_takes.is_empty() {
            return None;
        }

        let active_take_id = Some(packed_takes[0].id.clone());
        let packed_id = new_id("clip");
        let name = sources[0].name.clone();
        let color = sources[0].color.clone();
        let mut packed = Clip {
            loop_period_sec: None,
            id: packed_id.clone(),
            group_id: None,
            track_id,
            name,
            start_sec: start,
            length_sec: length,
            color,
            takes: packed_takes,
            active_take_id,
            clip_playback_rate: 1.0,
            source_path: None,
            source_path_relative: None,
            duration_sec: None,
            duration_frames: None,
            source_sample_rate: None,
            source_file_mtime: None,
            source_file_size: None,
            source_file_fingerprint: None,
            content_id: None,
            content_identity: None,
            waveform_preview: None,
            pitch_range: None,
            gain: 1.0,
            clip_gain: 1.0,
            muted: false,
            source_start_sec: 0.0,
            source_end_sec: length,
            playback_rate: 1.0,
            reversed: false,
            channel_mode: 0,
            source_channels: None,
            loop_enabled: false,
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
        packed.normalize_takes();

        let remove: std::collections::HashSet<&str> =
            sources.iter().map(|c| c.id.as_str()).collect();
        self.clips.retain(|c| !remove.contains(c.id.as_str()));
        self.ensure_project_end_sec(start + length);
        self.clips.push(packed);
        self.selected_clip_id = Some(packed_id.clone());
        self.selected_track_id = Some(
            self.clips
                .iter()
                .find(|c| c.id == packed_id)?
                .track_id
                .clone(),
        );
        Some(packed_id)
    }

    /// 把一个多 Take Clip 展开为多个独立 Clip（每个 Take 一个），
    /// 保留原 Clip 的几何位置、长度与容器级属性。返回新 Clip id 列表。
    ///
    /// 放置采用"向下展开"：第 idx 个 Take 放到源轨道可视顺序下方第 idx 行的
    /// 轨道上（idx=0 即源轨道本身）；下方没有现成轨道时，克隆源轨道的设置
    /// （父轨道 / 算法 / 音量 / 颜色等）在可视顺序底部新建轨道，保证每个
    /// Take 独占一行，而不是全部挤在源轨道上。
    pub fn explode_clip_takes(&mut self, clip_id: &str) -> Vec<String> {
        let Some(mut source) = self.clips.iter().find(|c| c.id == clip_id).cloned() else {
            return Vec::new();
        };
        source.normalize_takes();
        let source_track_id = source.track_id.clone();
        let source_track = self
            .tracks
            .iter()
            .find(|t| t.id == source_track_id)
            .cloned();
        let mut visual_ids = self.visual_track_ids();
        let source_row = visual_ids
            .iter()
            .position(|id| *id == source_track_id)
            .unwrap_or(0);

        let mut created = Vec::new();
        for (idx, take) in source.takes.iter().enumerate() {
            // 目标行 = 源轨道下方第 idx 行；没有现成轨道则新建（克隆源轨道
            // 设置，追加到可视顺序末尾）并重算可视行表。
            let target_row = source_row + idx;
            while visual_ids.len() <= target_row {
                let Some(template) = source_track.as_ref() else {
                    break;
                };
                let track = Track {
                    id: new_id("track"),
                    name: template.name.clone(),
                    parent_id: template.parent_id.clone(),
                    order: self.next_track_order,
                    muted: template.muted,
                    solo: template.solo,
                    volume: template.volume,
                    compose_enabled: template.compose_enabled,
                    pitch_analysis_algo: template.pitch_analysis_algo.clone(),
                    color: template.color.clone(),
                };
                self.next_track_order += 1;
                self.tracks.push(track);
                // 维持"Vec 顺序 == 显示顺序"不变式（visual_track_ids 按 Vec 序）。
                self.normalize_track_vec();
                visual_ids = self.visual_track_ids();
            }
            let Some(target_track_id) = visual_ids.get(target_row).cloned() else {
                continue;
            };

            let mut clip = source.clone();
            clip.id = new_id("clip");
            clip.group_id = None;
            clip.track_id = target_track_id;
            if idx > 0 {
                clip.name = if take.name.trim().is_empty() {
                    format!("{} {}", source.name, idx + 1)
                } else {
                    take.name.clone()
                };
            }
            clip.takes = vec![take.clone()];
            clip.active_take_id = Some(take.id.clone());
            clip.normalize_takes();
            // R2-07: the exploded clip owns only this take's content span; a
            // short take must not inherit the container length (that would put
            // its source window out of range).
            let effective_rate = if clip.playback_rate.is_finite() && clip.playback_rate > 1e-6 {
                clip.playback_rate as f64
            } else {
                1.0
            };
            let span = (take.source_end_sec - take.source_start_sec).max(0.0);
            clip.length_sec = (span / effective_rate).min(source.length_sec).max(0.01);
            clip.normalize_takes();
            let id = clip.id.clone();
            self.ensure_project_end_sec(clip.start_sec + clip.length_sec);
            self.clips.push(clip);
            created.push(id);
        }
        self.clips.retain(|c| c.id != clip_id);
        if let Some(first) = created.first() {
            self.selected_clip_id = Some(first.clone());
            if let Some(clip) = self.clips.iter().find(|c| c.id == *first) {
                self.selected_track_id = Some(clip.track_id.clone());
            }
        }
        created
    }
}
