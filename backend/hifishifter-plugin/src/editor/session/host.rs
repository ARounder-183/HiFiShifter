//! `EditorSession` 的 **宿主交互域命令**：宿主选择/播放头/时钟的采纳与刷新、
//! 卡顿看门狗、capture 编辑的序列化中转与宿主写回队列。
//!
//! 【为什么单独一个文件】宿主边界纪律（什么能写回、什么诚实禁用）见
//! `docs/host-extension-boundary.md`。方法自 `session.rs` 的巨型 `impl` 块
//! 机械搬家而来 —— 会话语义不动。

use super::*;
use crate::sync::DOCUMENT_TRANSACTION;
impl EditorSession {
    pub(in crate::editor) fn move_private_track(
        &self,
        id: &str,
        index: usize,
        parent: Option<String>,
    ) -> Result<(), String> {
        let before = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone();
        if !before.tracks.iter().any(|track| track.id == id) || index > 10000 {
            return Err("unknown private track or invalid index".into());
        }
        let mut candidate = before.clone();
        candidate.move_track(id, index, parent.clone());
        if candidate
            .tracks
            .iter()
            .find(|track| track.id == id)
            .unwrap()
            .parent_id
            != parent
        {
            return Err("private track parent is missing or cyclic".into());
        }
        // Capture：轨道是本会话自己的，父子边**就是**权威（没有宿主会覆盖它）。
        // 只记一次历史并通知，不走宿主分组通道 —— 那条通道写的是宿主撤销栈。
        let Some(document) = self.document() else {
            self.checkpoint_timeline(&before, HistoryOp::MoveTrack);
            *self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = candidate;
            self.mark_dirty();
            self.request_render();
            self.schedule_analysis();
            self.notify_timeline();
            return Ok(());
        };
        let groups = crate::editor::private_groups::TrackGroups::capture(
            &candidate,
            &document.group_aliases(&self.namespace),
        )?;
        let versions = document.editor_versions()?;
        let selected = candidate
            .selected_clip_id
            .as_deref()
            .map(|id| id.strip_prefix(&self.namespace).unwrap_or(id).to_owned());
        let (_, grouped) = document.private_parameter_views(selected, Some(&groups))?;
        let revision = {
            let _transaction = document
                .transaction
                .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
            let mut edits = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
            if (
                edits.revision,
                document.revision.load(Ordering::Acquire),
                document.scope_revision.load(Ordering::Acquire),
            ) != versions
            {
                return Err("Conflict: host changed during private track grouping".into());
            }
            let revision = edits
                .revision
                .checked_add(1)
                .ok_or("edit revision exhausted")?;
            edits.groups = groups;
            edits.revision = revision;
            revision
        };
        candidate.params_by_root_track = grouped
            .params_by_root_track
            .into_iter()
            .map(|(root, params)| (format!("{}{root}", self.namespace), params))
            .collect();
        self.checkpoint_timeline(&before, HistoryOp::MoveTrack);
        *self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = candidate;
        {
            let view = document.workspace_view()?;
            let mut loaded = self.loaded.lock_or_recover();
            loaded.edit = revision;
            loaded.view = Some(view);
        }
        self.mark_dirty();
        self.request_render();
        self.schedule_analysis();
        self.notify_timeline();
        Ok(())
    }

    /// Capture 形态的 owner；ARA 形态恒为 `None`。
    pub(in crate::editor) fn capture_owner(
        &self,
    ) -> Option<Arc<crate::render::extension::ExtensionOwner>> {
        match &self.backing {
            SessionBacking::Capture(owner) => owner.upgrade(),
            SessionBacking::Ara(_) => None,
        }
    }

    /// 刷新非 ARA 的宿主 MIDI 工作区。
    ///
    /// 只读 NativeHost 的 UI 清单；不需要 DocumentSession。ARA 形态返回 `Ok(false)`
    /// （由清单投影负责），Capture 形态返回 `Ok(true)`。
    pub(crate) fn refresh_host_midi_workspace(
        &self,
        owner: &Arc<crate::render::extension::ExtensionOwner>,
    ) -> Result<bool, String> {
        // Capture 的 MIDI 一律本地；宿主 MIDI 工作区不进入 Capture 时间线。
        if self.is_capture() {
            return Ok(false);
        }
        let host = owner
            .native_host()
            .ok_or("host MIDI requires a native host")?;
        let authorized = || !owner.is_closed();
        if let Some(document) = self.document() {
            document.host_midi.refresh(&host, &authorized, &[])?;
        } else {
            self.host_midi.refresh(&host, &authorized, &[])?;
        }
        Ok(true)
    }

    /// 按 clip id 取非 ARA 的宿主 MIDI target。
    pub(crate) fn host_midi_target(&self, clip_id: &str) -> Option<crate::host::HostMidiTarget> {
        let bare = clip_id.strip_prefix(&self.namespace).unwrap_or(clip_id);
        if let Some(document) = self.document() {
            return document.host_midi.find(bare);
        }
        self.host_midi.find(bare)
    }

    /// 这条片段最近一次 MIDI 读取走的路径。
    ///
    /// 【为什么它属于会话而不是快照】内核的 `MidiTakeSnapshot.expression_round_trip`
    /// 是**能力位**，而能力位由宿主读路径决定（`EventTable` 才允许写回控制器）。
    /// 时间线里只存 `MidiTakeData`，读路径只存在于宿主清单的快照上 —— 因此
    /// `get_midi_take` 必须回到这里问一次。ARA 形态没有这条工作区，恒返回 `None`
    /// （ARA 的 take 由清单投影，能力位保持内核默认的 Full）。
    pub(crate) fn host_midi_read_path(
        &self,
        clip_id: &str,
    ) -> Option<crate::host::reaper::MidiReadPath> {
        self.host_midi_target(clip_id)
            .and_then(|target| target.snapshot)
            .map(|snapshot| snapshot.read_path)
    }

    /// 非 ARA 工作区里的**写**目标：宿主没报可写时给出与能力位同一句错误。
    ///
    /// 【为什么单独一个入口】"这个宿主有没有 MIDI 写口"（能力位）与"这条 take 可不可写"
    /// （宿主自己报的）是两件事；命令层只该看到结论，不该自己拼两个判据。
    pub(crate) fn host_midi_write_target(
        &self,
        clip_id: &str,
    ) -> Result<crate::host::HostClipTarget, String> {
        let target = self
            .host_midi_target(clip_id)
            .ok_or("host MIDI target unavailable")?;
        if !target.writable {
            return Err("host MIDI write is unavailable".into());
        }
        Ok(target.target)
    }

    /// 剪贴板里那一段 MIDI 载荷（按 GUID）。锁只覆盖一次克隆。
    ///
    /// 【为什么收成方法】宿主 UI 线程上的导入命令要读它；把锁留在会话里，命令层就只剩
    /// "要一段字节"，而这段临界区从不跨宿主回调（见 `check-host-thread-locks`）。
    pub(crate) fn clipboard_midi_payload(&self, guid: &str) -> Option<Vec<u8>> {
        let cache = self.clipboard_midi.lock_or_recover();
        cache
            .iter()
            .find(|(id, _)| id == guid)
            .map(|(_, bytes)| bytes.clone())
    }

    /// 把"这条新 item 的音高来源"种进文档编辑表。
    ///
    /// 【为什么必须同步种】宿主不保存音高来源；下一轮清单投影会用宿主快照覆盖
    /// `midi_take`，只有编辑表里先有这一条，投影才知道来源是开的。锁只覆盖一次
    /// `BTreeMap` 插入，与 `ui_index` 同级的短临界区。
    pub(crate) fn seed_midi_pitch_source(
        &self,
        item_guid: &str,
        state: hifishifter_kernel::midi_take::PitchSourceState,
    ) {
        let Some(document) = self.document() else {
            return;
        };
        document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .midi_pitch_sources
            .insert(
                crate::state_channel::midi_clip_pitch_source_key(&format!("ara-item-{item_guid}")),
                state,
            );
    }

    /// 非 ARA 工作区里的轨道写目标。
    pub(crate) fn host_midi_track_target(
        &self,
        track_id: &str,
    ) -> Option<crate::host::HostTrackTarget> {
        let bare = track_id.strip_prefix(&self.namespace).unwrap_or(track_id);
        if let Some(document) = self.document() {
            return document.host_midi.track_target(bare);
        }
        self.host_midi.track_target(bare)
    }

    /// 时间线上是否有**可保存的用户内容**（不要求 `is_loaded`）。
    ///
    /// 【为什么不能只看 `is_loaded`】`setState` 恢复后、actor 第一次加载前，时间线
    /// 可能已经被测试/恢复路径直接写入；此时 live 编辑就是权威，不能因为"还没走
    /// 加载流程"而回落到空载荷。
    pub(crate) fn has_live_capture_edits(&self) -> bool {
        let timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        !timeline.params_by_root_track.is_empty()
            || !timeline.tracks.is_empty()
            || !timeline.project_scale_notes.is_empty()
            || timeline.tempo_map.is_some()
            || !self.capture_arrangement.lock_or_recover().is_empty()
            || !timeline.disabled_group_ids.is_empty()
            || timeline.clips.iter().any(|clip| clip.is_midi_take())
            || timeline.clips.iter().any(|clip| {
                clip.takes
                    .iter()
                    .any(|take| take.syllable_analysis.is_some())
            })
    }

    /// Stable-id prefix used by the current editor session's timeline.
    pub(crate) fn link_namespace(&self) -> &str {
        &self.namespace
    }

    /// Applies the two user-owned shapes from a Capture host-link edit.
    pub(crate) fn apply_link_edits(
        &self,
        params: &std::collections::BTreeMap<String, TrackParamsState>,
        tracks: &[Track],
    ) -> Result<(), String> {
        link_edits::apply(self, params, tracks)
    }

    /// 把本会话里**属于用户**的那一部分时间线序列化出来（Capture 存档用）。
    ///
    /// 【为什么只带用户内容】几何（片段、轨道集合）由捕获存储重新投影 —— 素材变了，
    /// 几何就必须跟着变。把旧几何存回去会让片段指向不存在的音频。详见
    /// `editor::capture_edits`。
    ///
    /// 【为什么 ARA 形态也允许调用】调用方已经按形态分支；这里不做形态判断，
    /// 是为了让"存的是不是用户内容"这一条只有一个定义。
    pub(crate) fn serialize_capture_edits(&self) -> Result<Vec<u8>, String> {
        let mut edits = crate::editor::capture_edits::capture(
            &self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline),
            &self.namespace,
        );
        // 本地音频编排是会话的 live 权威；写盘前剥掉会话命名空间。
        let mut arrangement = self.capture_arrangement.lock_or_recover().clone();
        arrangement.stabilize(&self.namespace);
        edits.local.capture = arrangement;
        edits.schema = 2;
        edits.encode()
    }

    /// 会话尚未加载时间线时，序列化**恢复载荷**。
    ///
    /// 【为什么需要】`setState` 恢复出来的曲线先暂存在这里；用户重开工程后如果
    /// 没打开插件窗口就再次保存，`serialize_capture_edits()` 会读到一份空的
    /// `self.timeline`，把恢复出来的曲线覆盖成默认值。
    pub(crate) fn serialize_pending_capture_edits(&self) -> Option<Vec<u8>> {
        self.pending_capture_edits
            .lock_or_recover()
            .as_ref()
            .and_then(|edits| edits.encode().ok())
    }

    /// 暂存从组件 state 恢复出来的用户内容，等下一次时间线加载时叠上去。
    ///
    /// 【为什么只暂存、不立刻应用】`load_capture_timeline` 会用投影重建整份时间线；
    /// 在它之前写进 `self.timeline` 的内容要么被重建覆盖，要么与 `kept` 机制打架。
    /// 暂存下来、由加载路径统一叠加，是唯一不会丢失的时序。
    pub(crate) fn stash_serialized_capture_edits(&self, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        let edits = crate::editor::capture_edits::CaptureEdits::decode(bytes)?;
        *self.pending_capture_edits.lock_or_recover() = Some(edits);
        Ok(())
    }

    /// 暂存里的根轨道 id（测试用）。
    #[cfg(test)]
    pub(crate) fn staged_capture_edit_roots(&self) -> Vec<String> {
        self.pending_capture_edits
            .lock_or_recover()
            .as_ref()
            .map(|edits| edits.params_by_root_track.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// 宿主撤销栈是否在途（"宿主正在写，别插队"）。
    ///
    /// 【为什么 Capture 恒为 false】宿主撤销栈是有原生扩展 / ARA 写口的后端才有的
    /// 概念，Capture 的每一次写入都是本会话自己的。文档缺席同理不是理由：ARA 下
    /// "文档消失"意味着会话已结束，而 Capture 根本没有文档。
    pub(super) fn host_write_pending(&self) -> bool {
        match self.document() {
            Some(document) => document.host_undo.pending.load(Ordering::Acquire),
            None => !self.is_capture(),
        }
    }

    /// 把宿主的编辑器视图选择搬进时间线（A5：`notifySelection` → 插件选区）。
    ///
    /// 【为什么只在"宿主的选择变了"时才覆盖】`notifySelection` 的契约是"通知插件用户
    /// 在宿主里做了什么交互，插件按最合适的方式采纳"（`ARAInterface.h:3646-3655`），
    /// **不是**"这是唯一正确的选择" —— SDK 明说插件随时可以用自己的 UI 改内部选择。
    /// 因此这里与**上一次采纳过的**宿主选择比对：相同就不动，于是宿主重复发同一个
    /// 选择不会把用户在插件里刚点的那条抢回去。
    ///
    /// 【为什么取第一条】SDK：对象列表**按重要性排序，第一条是 focused**
    /// （`ARAInterface.h:3685-3689`）。单片段选择的插件只需第一条。
    ///
    /// 【为什么解析不出来就什么都不做】被选中的片段可能**已经销毁**（SDK 明说选中
    /// 不影响对象生命周期，`:3693-3694`），此时正确的反应是保持插件自己的选择，而不是清空。
    pub(super) fn apply_host_selection(&self, timeline: &mut TimelineState) {
        let Ok(document) = self.document().ok_or(()) else {
            return;
        };
        let focused = document.renderer_owners().into_iter().find_map(|owner| {
            let selection = owner.host_view_selection()?;
            selection
                .playback_regions()
                .iter()
                .find_map(|key| document.clip_id_for(*key as u64))
        });
        self.adopt_host_selection(timeline, focused);
    }

    /// 采纳判据本身（纯逻辑，便于测试）：只有与上次不同的选择才覆盖。
    pub(super) fn adopt_host_selection(
        &self,
        timeline: &mut TimelineState,
        observed: Option<String>,
    ) {
        let mut applied = self.host_selection.lock_or_recover();
        if *applied == observed {
            return;
        }
        *applied = observed.clone();
        if let Some(clip_id) = observed {
            log::debug!(
                "[ara] host editor selection focused clip {clip_id}; adopting it as the                  plugin selection"
            );
            timeline.selected_clip_id = Some(clip_id);
        }
    }

    /// 稳定模型变化在后台自动读取；pending曲线遇到真实冲突保留，不静默强制重载。
    pub(super) fn refresh_host(&self) {
        let Some(document) = self.document() else {
            return;
        };
        let (initialized, edit, model, scope, audio) = {
            let loaded = self.loaded.lock_or_recover();
            (
                loaded.initialized,
                loaded.edit,
                loaded.model,
                loaded.scope,
                loaded.audio,
            )
        };
        if !initialized {
            // 【T4：失败一次不得变成永久失败】`initialized` 只在 `ensure_loaded` **成功**
            // 的末尾置真。此前这里直接返回 ⇒ 冷启动第一次加载失败之后，这条路径再也
            // 什么都不做，只剩 UI 命令还在重试；窗口一关就彻底没有驱动者。
            //
            // 慢速重试（1 s）把"失败一次"降级成"暂时失败"：成功即恢复正常节奏，
            // 成功路径的行为一个字都没变。
            let due = {
                let mut next = self.initial_retry_at.lock_or_recover();
                match *next {
                    Some(at) if at > Instant::now() && !self.source_files.finished() => false,
                    _ => {
                        *next = Some(Instant::now() + Duration::from_secs(1));
                        true
                    }
                }
            };
            if due {
                if let Err(error) = self.ensure_loaded(false) {
                    if error.starts_with("Conflict") || error.starts_with("Unsupported") {
                        let changed = {
                            let mut current = self.error.lock_or_recover();
                            let changed = current.as_deref() != Some(error.as_str());
                            *current = Some(error);
                            changed
                        };
                        if changed {
                            self.emit_state();
                        }
                    }
                }
            }
            return;
        }
        *self.initial_retry_at.lock_or_recover() = None;
        // 【先收口装配，再投影】`refresh_ui_geometry` 读的是文档时间线（装配产物）；
        // 而装配是"标记 + 安全点"两段式：这一轮标记可能刚被置位、安全点还没跑。
        // 顺序反过来的话，投影会拿到**上一代**装配结果并把呈现代次推到最新 ——
        // 那一代变化从此再也等不到重画。`flush_pending_assembly` 内部用
        // `try_transaction`：拿不到事务就原样留着，下一个 tick 再来。
        document.flush_pending_assembly();
        self.refresh_ui_geometry(&document, true);
        // 原生媒体写入的短Undo窗口先回执GUI结构；音频物化留给写入收尾后的后台加载。
        if !document.host_undo.pending.load(Ordering::Acquire)
            && (document.editor_audio_revision.load(Ordering::Acquire) != audio
                || document
                    .editor_versions()
                    .is_ok_and(|versions| versions != (edit, model, scope)))
        {
            if let Err(error) = self.ensure_loaded(false) {
                if error.starts_with("Conflict") || error.starts_with("Unsupported") {
                    let changed = {
                        let mut current = self.error.lock_or_recover();
                        let changed = current.as_deref() != Some(error.as_str());
                        *current = Some(error);
                        changed
                    };
                    if changed {
                        self.emit_state();
                    }
                }
            }
        }
        // 宿主音乐上下文：**完整 tempo map 优先，单点读数只是种子**（§3.6.1）。
        // 时间线上已有 tempo_map（宿主 map 或插件自管 map 的投影）时，0 位置点就是
        // BPM / 拍号的权威；没有 map 才读 VST3 进程上下文的单点值。两者各自取锁
        // （不嵌套），最后合成一次变更通知 —— 一次回调触发两次刷新会让 GUI 做两遍工作。
        let effective_map = document.effective_host_tempo_map();
        let projected_head = if let Some(map) = effective_map.as_ref() {
            map.bpm_at(0.0).map(|bpm| (Some(bpm), map.meter_at(0.0)))
        } else {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            timeline
                .tempo_map
                .as_ref()
                .and_then(|map| map.first())
                .map(|first| (Some(first.bpm), first.numerator.zip(first.denominator)))
        };
        let (tempo_seed, meter_seed) = match projected_head {
            Some((bpm, meter)) => (
                bpm,
                meter.or_else(|| {
                    document
                        .clock
                        .time_signature()
                        .map(|(numerator, denominator)| (numerator as u32, denominator as u32))
                }),
            ),
            None => (
                document.clock.tempo(),
                document
                    .clock
                    .time_signature()
                    .map(|(numerator, denominator)| (numerator as u32, denominator as u32)),
            ),
        };
        let tempo_changed = match tempo_seed {
            Some(tempo) if tempo.is_finite() && tempo > 0.0 => {
                let mut timeline = self
                    .timeline
                    .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
                let changed = (timeline.bpm - tempo).abs() > 1e-6;
                timeline.bpm = tempo;
                changed
            }
            _ => false,
        };
        // 【为什么拍号也写进来】此前只有 BPM 被下发，拍号虽然早在 `audio_abi` 的
        // 进程上下文里解析好了，却从来没人读 —— 于是插件里的拍号永远是工程默认值，
        // 而用户改不了它（那是宿主的东西）。读出来至少让界面说的是实话。
        let meter_changed = match meter_seed {
            Some((numerator, denominator)) => {
                let mut project = self.project.lock_or_recover();
                // 与 `normalize_tempo_map` 同口径地夹取，不让宿主读数的越界值
                // 进入工程状态。
                let numerator = numerator.clamp(1, 32);
                let denominator = denominator.clamp(1, 32);
                let changed = project.beats_per_bar != numerator
                    || project.time_signature_denominator != denominator;
                project.beats_per_bar = numerator;
                project.time_signature_denominator = denominator;
                changed
            }
            None => false,
        };
        if tempo_changed || meter_changed {
            self.host_version.fetch_add(1, Ordering::AcqRel);
            self.emit(
                "plugin_host_changed",
                json!({"version":self.host_version.load(Ordering::Acquire)}),
            );
        }
        // 文档级宿主音乐读数：Tempo Map 的音阶点需要它当**宿主轴**
        // （0 位置点必须显式带拍号，每个点都要 BPM；见 `DocumentSession::host_meter`）。
        // per-view 的 `timeline.bpm` / `project.beats_per_bar` 只服务 GUI 显示，
        // 投影读的是这一份。
        //
        // 【为什么带阈值】读数每次回调都会来；不加阈值时浮点噪声会让投影缓存的键
        // 每轮都变，进而让 `workspace_projection` 变化、`ensure_loaded` 早退失效 ——
        // 变成"每次回调都整体重载"。
        {
            let mut meter = document.host_meter.lock_or_recover();
            let clock_tempo = document
                .clock
                .tempo()
                .filter(|tempo| tempo.is_finite() && *tempo > 0.0);
            let clock_meter = document
                .clock
                .time_signature()
                .map(|(numerator, denominator)| {
                    let numerator = (numerator as u32).clamp(1, 32);
                    let denominator = (denominator as u32).clamp(1, 32);
                    // 与 `normalize_tempo_map` 同口径地夹取分母，不让宿主读数的越界值
                    // 进入 Tempo Map。
                    let denominator = if matches!(denominator, 1 | 2 | 4 | 8 | 16 | 32) {
                        denominator
                    } else {
                        4
                    };
                    (numerator, denominator)
                });
            // effective map 存在时，0 位置点就是权威；只有 map 缺这个字段时才退回
            // VST3 单点种子。绝不能再用播放头处的 clock 覆盖完整 map 的 0 点。
            let map_bpm = effective_map
                .as_ref()
                .and_then(|map| map.bpm_at(0.0))
                .filter(|bpm| bpm.is_finite() && *bpm > 0.0)
                .map(|bpm| bpm.clamp(10.0, 960.0));
            let map_meter = effective_map.as_ref().and_then(|map| map.meter_at(0.0));
            match map_bpm {
                Some(bpm) => {
                    if (meter.bpm - bpm).abs() > 1e-6 {
                        meter.bpm = bpm;
                    }
                    meter.bpm_from_map = true;
                }
                None => {
                    if let Some(tempo) = clock_tempo {
                        if (meter.bpm - tempo).abs() > 1e-6 {
                            meter.bpm = tempo;
                        }
                    }
                    meter.bpm_from_map = false;
                }
            }
            match map_meter {
                Some((numerator, denominator)) => {
                    meter.numerator = numerator.clamp(1, 32);
                    meter.denominator = if matches!(denominator, 1 | 2 | 4 | 8 | 16 | 32) {
                        denominator
                    } else {
                        4
                    };
                    meter.meter_from_map = true;
                }
                None => {
                    if let Some((numerator, denominator)) = clock_meter {
                        meter.numerator = numerator;
                        meter.denominator = denominator;
                    }
                    meter.meter_from_map = false;
                }
            }
        }
        // 【T6】心跳末尾自检：卡住时必须留下一份可归因的读数。
        self.report_stuck_if_needed();
    }

    /// **T6：把"卡住了"写成一份可归因的读数。**
    ///
    /// 【为什么必须存在】这四类症状反复复发的真正原因不是某个 bug，而是**失败不可
    /// 归因**：十几条路径都能静默早退，而它们留下的现场几乎同形。这一行把每一条早退
    /// 都变成一个具名的数（verdict / region / 源 / 授权 / 发布 / 失败 / 会话 / 脏期），
    /// 下一轮不必再从位掩码与调用顺序反推。
    ///
    /// 【为什么在这里、且限流】`refresh_host` 是 actor 的心跳，与窗口开没开无关；
    /// 限流由 `emit_limited_key` 负责（同 key 只打一次），因此不会刷屏。
    fn report_stuck_if_needed(&self) {
        let Some(document) = self.document() else {
            return;
        };
        let Some(verdict) = document.input_verdict() else {
            return;
        };
        if verdict == crate::render::document::InputVerdict::Ready {
            return;
        }
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "ara.stuck",
            format_args!("[ara] stuck: {}", document.stuck_report()),
        );
    }

    pub(super) fn host_clock(&self) -> Option<Arc<crate::render::transport::TransportClock>> {
        match self.document() {
            Some(document) => Some(document.clock.clone()),
            // Capture 分支只有一处定义：owner 的 `host_clock`。会话与 owner 各写一遍
            // 同样的判断时，"Capture 读哪个时钟"会有两个答案 —— 而它只在 Capture 里出错。
            None => self.capture_owner()?.host_clock(),
        }
    }

    /// GUI读取真实宿主时钟，不驱动独立设备；未收到process上下文时保留本地查看游标。
    pub(in crate::editor) fn transport(&self) -> (f64, bool) {
        match self.host_clock() {
            Some(clock) => {
                let view = clock.read_view();
                // 【为什么 Stale 要退回本地游标】残值是"上一次观测"，不是"现在在哪"；
                // 把它当位置发出去，等于让一次时间线刷新把光标拽回一个已经过期的点。
                // 本地查看游标至少是用户自己放的位置（与"没有时钟"同一处置）。
                if view.provenance == crate::render::transport::Provenance::Stale && !view.playing {
                    return (
                        self.timeline
                            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                            .playhead_sec,
                        false,
                    );
                }
                (view.position_sec, view.playing)
            }
            None => (
                self.timeline
                    .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                    .playhead_sec,
                false,
            ),
        }
    }

    /// 新淡化轴只装饰发给原GUI的JSON，不进入算法状态、撤销历史或音频缓存键。
    pub(in crate::editor) fn decorate_host_fades(&self, payload: &mut Value) {
        if let Some(document) = self.document() {
            document.decorate_host_fades(payload, &self.namespace);
        }
    }

    /// 宿主音频读数：与 `decorate_host_fades` 同一路径，只多一个语言无关的分类字段。
    pub(in crate::editor) fn decorate_host_audio(&self, payload: &mut Value) {
        if let Some(document) = self.document() {
            document.decorate_host_audio(payload);
        }
    }

    /// 播放中位置长时间不动 ⇒ 留一份可归因的读数。
    ///
    /// 【为什么需要它】"光标卡住"有三种成因：来源停摆、来源一直在给同一个值、
    /// 前端没消费。日志里三者同形，而这一行把**来源 + 年龄 + 定位窗口**直接写出来。
    /// 限流由 `emit_limited_key` 负责，因此稳态下最多每 10 s 一行。
    pub(super) fn note_transport_stall(&self, position: f64, playing: bool) {
        if !playing {
            *self.transport_stall.lock_or_recover() = None;
            return;
        }
        let now = Instant::now();
        let stalled = {
            let mut stall = self.transport_stall.lock_or_recover();
            match stall.as_mut() {
                Some((last, since)) if (*last - position).abs() < 1e-4 => {
                    if now.duration_since(*since) < Duration::from_secs(1) {
                        false
                    } else {
                        *since = now;
                        true
                    }
                }
                _ => {
                    *stall = Some((position, now));
                    false
                }
            }
        };
        if !stalled {
            return;
        }
        if let Some(clock) = self.host_clock() {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "transport.stuck",
                format_args!(
                    "[transport] the playhead has not moved for over a second while the host is playing: {}",
                    clock.diagnostics()
                ),
            );
        }
    }

    pub(super) fn note_playhead_sample(&self, playing: bool) {
        if !playing {
            *self.playhead_gaps.lock_or_recover() = PlayheadGaps::default();
            return;
        }
        let now = Instant::now();
        let mut gaps = self.playhead_gaps.lock_or_recover();
        let Some(last) = gaps.last.replace(now) else {
            return;
        };
        let gap_ms = now.duration_since(last).as_millis().min(u32::MAX as u128) as u32;
        gaps.samples += 1;
        gaps.max_ms = gaps.max_ms.max(gap_ms);
        gaps.recent.push_back(gap_ms);
        if gaps.recent.len() > 256 {
            gaps.recent.pop_front();
        }
        if gaps.samples < 64 || now.duration_since(gaps.reported_at) < Duration::from_secs(10) {
            return;
        }
        gaps.reported_at = now;
        gaps.samples = 0;
        let mut sorted: Vec<u32> = gaps.recent.iter().copied().collect();
        sorted.sort_unstable();
        let p95 = sorted.get(sorted.len() * 95 / 100).copied().unwrap_or(0);
        let max = gaps.max_ms;
        gaps.max_ms = 0;
        drop(gaps);
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "playhead.samples",
            format_args!("[playhead] samples: gap_max={max}ms gap_p95={p95}ms"),
        );
    }
}
