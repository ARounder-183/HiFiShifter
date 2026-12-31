//! 会话生命周期、编辑目标、持久化状态通道与恢复合并。
use super::*;
use crate::sync::DOCUMENT_TRANSACTION;

/// 关块期间一次 `getState` 的耗时读数（见 `encode_state` 的说明）。
///
/// 【为什么用 RAII】`encode_state` 有十来个提前返回的分支（图未就绪、flush 超时、
/// 载荷超限……），在每一条上都写一次打点迟早会漏掉一条 —— 而漏掉的那条往往正是
/// 事故里走的那条。
struct ClosingGetState {
    started: Option<std::time::Instant>,
}

impl ClosingGetState {
    fn enter() -> Self {
        if !crate::host::reaper::undo_block_is_closing() {
            return Self { started: None };
        }
        crate::host::reaper::note_undo_get_state();
        Self {
            started: Some(std::time::Instant::now()),
        }
    }
}

impl Drop for ClosingGetState {
    fn drop(&mut self) {
        let Some(started) = self.started else {
            return;
        };
        // 【为什么是 Debug + 限流】关块时宿主可能对**每一个**组件各取一次（参考工程
        // 105 个），不节流就是每次关块 105 行。而"取了几次"已经由 `[undo] host entry
        // … get_state=N` 那条 Info 读数无条件回答了（见 `end_project_undo`）；这里是
        // 同一件事的另一半 —— **每次有多贵** —— 属于需要时才打开的基线读数。
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Debug,
            "ara.undo.get-state",
            format_args!(
                "[undo] get_state took {}ms inside the closing block",
                started.elapsed().as_millis()
            ),
        );
    }
}

impl ExtensionOwner {
    /// 当前生效的编辑后端。
    ///
    /// 【为什么不能只返回字段里的那份】字段在 `initialize` 期间写入，而那时 ARA 绑定
    /// 窗口还开着（见 `HostBackend::from_native` 的说明），所以字段里那份在
    /// "宿主会绑定 ARA"的场合是 `AraOnly`、在"宿主不会绑定"的场合**也是** `AraOnly` ——
    /// 它区分不了这两种形态。形态由 [`Self::mode`] 在窗口关闭后给出，这里据此把
    /// "无原生扩展且无 ARA" 解析成 [`crate::host::adapter::HostBackend::Capture`]。
    ///
    /// 【为什么原生扩展优先】REAPER 既有原生扩展**又**会绑定 ARA；只要字段里有
    /// `Native`，形态问题就不存在（它一定走 ARA），直接返回它。
    pub(crate) fn host_backend(&self) -> crate::host::adapter::HostBackend {
        let stored = self.host.lock_or_recover().clone();
        if let Some(backend) = stored {
            if backend.native().is_some() {
                return backend;
            }
        }
        match self.mode() {
            InstanceMode::Capture => {
                crate::host::adapter::HostBackend::Capture(crate::host::capture::CaptureHost::new())
            }
            // 【为什么 `Undetermined` 也要看素材】形态要等 `setActive` 之后 5 秒才落定，
            // 而"宿主把本插件当普通插入"的会话里用户可能从不打开窗口 —— 那时形态永远
            // 停在 `Undetermined`，按 ARA-only 准备会让 Capture 的渲染准入失败。
            // 素材存在本身就是 Capture 的证明（见 `renders`）。
            InstanceMode::Undetermined if self.capture.has_material() => {
                crate::host::adapter::HostBackend::Capture(crate::host::capture::CaptureHost::new())
            }
            // 剩下的 `Undetermined` 是"还没确定"（此时按 ARA 准备是安全的，ARA 是更丰富的
            // 形态），`Ara` 本来就是这个后端。
            InstanceMode::Undetermined | InstanceMode::Ara => {
                crate::host::adapter::HostBackend::from_native(None)
            }
        }
    }
    /// 原生宿主适配器（未绑定时 `None`）。
    ///
    /// 【为什么单独一个访问器】它是通用层唯一允许取具体 `NativeHost` 的地方 —— 所有
    /// 需要宿主扩展的操作都从这里取、并显式处理 `None`，让"这一步依赖原生扩展"写在
    /// 调用点上，而不是藏在字段类型里。`NativeHost` 自身不带品牌：它只是一组宿主扩展
    /// API 的适配器，当前实现是 REAPER，但通用层从不命名具体宿主。
    pub fn native_host(&self) -> Option<Arc<crate::host::NativeHost>> {
        self.host
            .lock_or_recover()
            .clone()
            .and_then(|backend| backend.native().cloned())
    }

    /// 尝试用宿主原生 `SetEditCurPos2` 定位编辑光标（不启动播放）。
    ///
    /// 返回 `Ok(true)` = 已定位；`Ok(false)` = 宿主没提供这个入口，调用方应退回
    /// ARA 的 `requestSetPlaybackPosition`。后者在 REAPER 上会把停止态的传输层拉起来
    /// （见 `NativeHost::set_edit_cursor` 的说明）。
    pub(crate) fn seek_edit_cursor_native(&self, position_sec: f64) -> Result<bool, String> {
        let Some(host) = self.native_host() else {
            return Ok(false);
        };
        host.set_edit_cursor(position_sec, &|| !self.is_closed())
    }
    /// **生效的**宿主能力位：唯一来源，前端只读这一份。
    ///
    /// 【为什么不能直接用 `host_backend().capabilities()`】后者按 `self.host`（本实例自己
    /// 的原生扩展）计算，而写能力实际由**本文档里任何**一个持有 project history 的实例
    /// 提供（`project_history_host` 的解析口径）。此前前端另有一组 `BootstrapFlags` 布尔，
    /// 用 `project_history_host().can_*()` 各算一遍 —— 两份判据必然漂移，而且"到底哪一份
    /// 算数"没人说得清。这里把同一口径收敛成一个值，布尔与能力位不再各说各话。
    ///
    /// 【为什么 `clip_write` 与 `undo_stack` 分开报】`has_project_history()` 等于
    /// "有撤销栈 **且** 可写片段"，前端 `canEditHostClips()` 用 `clipWrite && undoStack`
    /// 即可精确复现"没有历史 API 就不给拖拽"这条既有语义，而不是把它折进 `clip_write`。
    pub(crate) fn effective_host_capabilities(
        &self,
    ) -> hifishifter_kernel::editor::host::HostCapabilities {
        let mut caps = self.host_backend().capabilities();
        // 【Capture 形态必须自报 capture=true】前端据此显示录制引导；旧实现因为
        // native host 存在而走 Native 能力，capture 一直是 false，于是既看不到
        // 录制入口，也看不到宿主 MIDI 目标。
        if matches!(self.mode(), InstanceMode::Capture) {
            caps.capture = true;
        }
        if let Some(host) = self.project_history_host() {
            caps.clip_write = host.can_edit_clips();
            caps.split = host.can_split_clips();
            caps.item_clipboard = host.can_clipboard_items();
            caps.media_import = host.can_import_audio();
            caps.track_create = host.can_create_audio_track();
            caps.undo_stack = host.has_project_history();
            // 增益写回与几何写回共用同一束 item/take setter；轨道音量
            // 尚未接原生适配器，因此不在这里冒充可用。
            caps.clip_item_gain = host.can_edit_clips();
            caps.clip_take_gain = host.can_edit_clips();
            // 【为什么这两位也走同一个 host】它们是**结构**写回（item state chunk /
            // take 包络），判据是那束 API 在不在，而不是"能不能拖片段"。
            caps.clip_reverse = host.can_reverse_clips();
            caps.take_pitch_bridge = host.can_bridge_take_pitch();
        }
        // 【放置位置是**本实例**的事实，覆盖不得把它抹掉】上面那段读的是"文档里任一持有
        // 历史 API 的实例"—— take FX 下它可能是一个轨道 FX 实例。而下面这三项对 take FX
        // **目标对象不成立**：导入的 item 不属于本实例的 ARA 内容、新建的轨道更不属于，
        // 复制 item 还会把 `<TAKEFX>` 块整块带出去（宿主会在目标 item 上再建一个实例）。
        // 露出一个注定失败的入口，比藏起来更坏。
        if self.host_placement().is_take_fx() {
            caps.media_import = false;
            caps.track_create = false;
            caps.item_clipboard = false;
        }
        // Capture 的时间线完全属于插件：宿主 item 能力在这里不是"暂时不可用"，而是
        // 根本不适用于这条时间线。继承 NativeHost 的写口会放出必然写错对象的入口。
        if matches!(self.mode(), InstanceMode::Capture) {
            caps.capture = true;
            caps.clip_geometry = false;
            caps.clip_write = false;
            caps.split = false;
            caps.item_clipboard = false;
            caps.media_import = false;
            caps.track_create = false;
            caps.undo_stack = false;
            caps.fade_axes = false;
            caps.clip_item_gain = false;
            caps.clip_take_gain = false;
            caps.track_volume = false;
            caps.clip_reverse = false;
            caps.take_pitch_bridge = false;
            caps.midi_read = false;
            caps.midi_create = false;
            caps.midi_write = false;
            caps.midi_bake = false;
            caps.midi_split_tracks = false;
            caps.tempo_map_write = false;
        }
        caps
    }

    /// 时间线的运行形态：Capture 的时间线由插件拥有，ARA 由宿主 region 投影。
    pub(crate) fn timeline_mode(&self) -> &'static str {
        if matches!(self.mode(), InstanceMode::Capture) {
            "capture"
        } else {
            "ara"
        }
    }

    /// 宿主 MIDI 工作区是否进入当前时间线。Capture 一律本地 MIDI；ARA 仅在
    /// 宿主确实提供 MIDI item 能力时才有这一层。
    pub(crate) fn host_midi_workspace(&self) -> bool {
        matches!(self.mode(), InstanceMode::Ara)
            && self.native_host().is_some()
            && self.effective_host_capabilities().midi_create
    }
    /// 撤销历史的**权威**：宿主提供撤销栈时用宿主的，否则用插件自管的那份。
    ///
    /// 【为什么永远返回 `Some`】把"没有宿主历史"变成一个实现（`LocalHistory`）而不是
    /// 一条被跳过的分支，是 `history_step` / `history_seek`
    /// 在非 REAPER 宿主上不再静默失效的关键。只有在文档/会话都还没建起来时才退到
    /// `NullHistory`（诚实的空栈），仍然不是 `None`。
    /// 撤销历史的承载者分类（`"host"` / `"local"`），**不创建会话**。
    ///
    /// 【为什么与 `history_authority` 分开】bootstrap/健康探活只需要一个字符串；
    /// `history_authority` 在没有宿主历史时会创建编辑器会话（见其实现），
    /// 而探活必须能在会话尚未创建时回答。
    pub(crate) fn history_backend(&self) -> &'static str {
        if self.project_history_host().is_some() {
            "host"
        } else {
            "local"
        }
    }

    pub(crate) fn history_authority(
        self: &Arc<Self>,
    ) -> Arc<dyn crate::host::history::HostHistory> {
        if let Some(host) = self.project_history_host() {
            return Arc::new(crate::host::history::ProjectHistory { host });
        }
        match self.editor_session() {
            Ok(editor) => Arc::new(crate::host::history::LocalHistory {
                editor: Arc::downgrade(&editor),
            }),
            Err(_) => Arc::new(crate::host::history::NullHistory),
        }
    }
    /// 明确指定轨道须已有真实assigned item；空轨未指定时仅允许本FX的直接parent轨道。
    pub(crate) fn audio_import_target(
        &self,
        track: Option<&str>,
        authorized: &impl Fn() -> bool,
    ) -> Result<crate::host::HostTrackTarget, String> {
        if let Some(id) = track {
            let document = self.editor_document()?;
            let target = {
                document
                    .ui_tracks
                    .lock_or_recover_ranked(crate::sync::LockRank::UiTracks)
                    .values()
                    .find(|t| t.id == id)
                    .map(|t| t.target.clone())
            };
            if let Some(target) = target {
                return Ok(target);
            }
        }
        if let Some(track) = track {
            let document = self.editor_document()?;
            let clips = {
                let timeline = document
                    .timeline
                    .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
                timeline
                    .as_ref()
                    .ok_or("host timeline unavailable")?
                    .clips
                    .iter()
                    .filter(|clip| clip.track_id == track)
                    .map(|clip| clip.id.clone())
                    .collect::<Vec<_>>()
            };
            for clip in clips {
                if let Ok(target) = self.host_edit_target(&clip) {
                    return target.import_target(authorized);
                }
            }
            return Err("import track has no directly bound host region".into());
        }
        let host = self.native_host().ok_or("primary host interface missing")?;
        host.direct_track_target(authorized)
    }
    /// 同文档实际renderer唯一region边解析写对象，不能按名字/位置/源路径查item。
    pub(crate) fn host_edit_target(
        &self,
        clip_id: &str,
    ) -> Result<crate::host::HostClipTarget, String> {
        self.refresh_ui_inventory();
        let document = self.editor_document()?;
        if let Some(item) = clip_id.strip_prefix("ara-item-") {
            // 【take FX：先用强身份】`parent(2)` 就是本实例绑定的那条 take，比清单更直接
            // （清单是"上一次枚举的结论"，而宿主可能刚把 item 挪走）。解析到**同一个**
            // item 才接受，否则退回清单 —— 绝不把另一条 item 的 take 冒充成本条 clip。
            if self.host_placement().is_take_fx() {
                if let Some(host) = self.native_host() {
                    let authorized = || !self.is_closed() && document.is_alive();
                    if let Ok(target) = host.clip_target(authorized) {
                        if target.geometry.item_id == item {
                            return Ok(target);
                        }
                    }
                }
            }
            let target = document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks)
                .values()
                .flat_map(|track| &track.items)
                .find(|entry| entry.geometry.item_id == item)
                .map(|entry| entry.target.clone());
            if let Some(target) = target {
                return target.current(&|| {
                    !self.is_closed()
                        && document.is_alive()
                        && self
                            .editor_document()
                            .is_ok_and(|doc| Arc::ptr_eq(&doc, &document))
                });
            }
        }
        let key = {
            let ids = document.clip_ids.lock_or_recover();
            ids.iter()
                .find(|(_, id)| id.as_str() == clip_id)
                .map(|(key, _)| *key)
                .ok_or("unknown ARA clip identity")?
        };
        let mut target = None;
        for owner in document.renderer_owners() {
            if !owner.renders_playback()
                || !owner
                    .assigned_regions()
                    .is_ok_and(|keys| keys.as_slice() == [key])
            {
                continue;
            }
            let stamp = owner.host_query_stamp()?;
            let bound = owner
                .host_geometry()
                .map_err(GeometryFailure::into_message)?;
            if bound.region_key != key {
                return Err("host region binding changed".into());
            }
            let host = owner.native_host().ok_or("host interface missing")?;
            let next = host.clip_target(|| owner.host_query_authorized(&stamp))?;
            if target.is_some() {
                return Err("multiple host writers for one ARA clip".into());
            }
            target = Some(next);
        }
        target.ok_or_else(|| "clip has no unique directly bound host take".into())
    }
    /// 组件终止时停止实例 worker 并释放宿主适配器；不要在音频 process 调用。
    ///
    /// 【为什么与文档关闭分开】`stop_editor()` 同时服务两种语义：文档结束
    /// （组件还活着，下一份文档还会来）与组件结束（宿主适配器确实该释放）。
    /// 合并在一起会在一份文档关闭时把 REAPER 原生扩展适配器永久丢掉 ——
    /// 宿主复用处理器实例重开工程时，重绑后 `native_host()` 永远是 `None`，
    /// 于是不枚举 item、不填 `region_items`、界面停在"等待宿主音频"。
    /// 文档关闭必须走 [`Self::stop_editor_for_document`]。
    pub fn stop_editor(&self) {
        self.stop_editor_inner(false);
    }

    /// 文档结束：停止 worker、清快照与 per-document 缓存，**保留**宿主适配器。
    pub(crate) fn stop_editor_for_document(&self) {
        self.stop_editor_inner(true);
    }

    pub(super) fn stop_editor_inner(&self, keep_host: bool) {
        let document = {
            self.document
                .lock_or_recover()
                .as_ref()
                .and_then(std::sync::Weak::upgrade)
        };
        if let Some(document) = document {
            {
                let _transaction = document.transaction.lock_or_recover_named(
                    DOCUMENT_TRANSACTION,
                    crate::sync::LockRank::Transaction,
                );
                if !self.closed.swap(true, Ordering::AcqRel) {
                    document.scope_revision.fetch_add(1, Ordering::AcqRel);
                }
                self.snapshots.iter().for_each(|snapshot| snapshot.clear());
                self.forget_published();
            }
            // 不持文档事务取得views锁，避免enqueue/worker授权反向等待。
            document.revoke_editor_views();
        } else {
            self.closed.store(true, Ordering::Release);
            self.snapshots.iter().for_each(|snapshot| snapshot.clear());
            self.forget_published();
        }
        if !keep_host {
            let host = self.host.lock_or_recover().take();
            drop(host);
        }
        self.host_geometry.lock_or_recover().take();
        self.binding_report.lock_or_recover().take();
        *self.last_enumeration.lock_or_recover() = None;
        self.cancel_preparation();
        // 【为什么 take 掉而不是留在槽位里】`close()` 是终结性的；留下一个
        // `closed == true` 的队列表只会让下一次重绑再次踩到同一个死队列。
        // 重绑时 `ensure_preparation()` 会建一条新的。
        let worker = self.preparation.lock_or_recover().take();
        if let Some(worker) = worker {
            worker.close();
        }
    }

    /// 把本实例的**每份文档**缓存清到"尚未绑定"状态（宿主切换文档时用）。
    ///
    /// 【为什么不能只清 `assignments / sequences / document`】这些字段的名字都带
    /// "当前文档"的语义，但它们的读者分布在音频线程、UI 定时器与诊断包里；
    /// 留下旧文档的恢复状态、几何缓存、宿主音频读数或快照，会让新文档的第一帧
    /// 输出/第一份 UI 载荷读到上一份工程的结论。宿主适配器（`host`）**不在**
    /// 这里清 —— 它属于组件，不属于文档。
    pub(super) fn prepare_rebind_from_previous_document(&self) {
        self.snapshots.iter().for_each(|snapshot| snapshot.clear());
        self.raw_tape.clear();
        *self.prepared.lock_or_recover() = None;
        // `prepared` 清成 None 之后，"这一版发布过"也必须一起清 —— 两者是同一个
        // 事实的两半（见 `forget_published`）。
        self.forget_published();
        self.reset_restore_report();
        self.binding_report.lock_or_recover().take();
        *self.last_enumeration.lock_or_recover() = None;
        *self.last_failed_revision.lock_or_recover() = None;
        self.enumeration_backoff.store(0, Ordering::Release);
        self.host_item_muted.store(false, Ordering::Release);
        self.playback_covered.store(false, Ordering::Release);
        self.rt_last_emitted_valid.store(false, Ordering::Release);
        self.rt_last_emitted_frames.store(0, Ordering::Release);
        self.trace_wanted.store(false, Ordering::Release);
        self.trace_logged.store(false, Ordering::Release);
        self.render_wanted.store(false, Ordering::Release);
        // 【为什么不在这里清 `pending_restore`】组件 `setState` 可能先于 ARA bind
        // 到达（宿主在 setActive 之前恢复组件状态）。那份载荷属于**即将到来的**
        // 新文档，清掉等于把用户参数丢掉。旧文档遗留的载荷由下一次成功合并覆盖。
        if self.pending_restore.lock_or_recover().is_some() {
            self.note_restore_waiting("waiting for the new document graph");
        }
    }
    /// 快照被**真的**撤掉了：这一版不能再算"已经发布过"。
    ///
    /// 【为什么必须与 `prepared` 一起清】`prepared` 回答"算的是哪一版"，本标志回答
    /// "产物还在不在"。只清其中一个，版本闸就会得出"这一版算过了"或"这一版没算过"
    /// 的错误结论 —— 前者让输入恢复之后永远不重算（解除静音后没有声音），后者让
    /// 每一轮都白算一次。
    pub(crate) fn forget_published(&self) {
        self.published_once.store(false, Ordering::Release);
    }

    /// 模型撤销时立即取消待准备作业；保持worker可供后续重新授权使用。
    pub(crate) fn cancel_preparation(&self) {
        if let Some(worker) = self.preparation() {
            worker.cancel();
        }
    }
    /// 原GUI合并后台宿主准备状态，不能把冷恢复尚未准备完写成已应用。
    pub(crate) fn preparation_state(&self) -> (bool, Option<String>) {
        if self.is_editor_only() {
            if let Some(document) = self
                .document
                .lock_or_recover()
                .as_ref()
                .and_then(std::sync::Weak::upgrade)
            {
                let states = document
                    .renderer_owners()
                    .into_iter()
                    .filter(|owner| owner.renders_playback())
                    .map(|owner| owner.local_preparation_state())
                    .collect::<Vec<_>>();
                return (
                    states.iter().any(|state| state.0),
                    states.into_iter().find_map(|state| state.1),
                );
            }
        }
        self.local_preparation_state()
    }
    pub(crate) fn local_preparation_state(&self) -> (bool, Option<String>) {
        match self.preparation() {
            // 【把在途声明也算进忙闲】`wake_prepare` 从置位到真正 `request` 之间有
            // 一个很短的窗口，池化后执行器也可能刚把任务取走；只读邮箱会把这段
            // 报成"空闲"。UI 与离线等待据此判断"还要不要等"，必须保守。
            Some(worker) => {
                let (busy, error) = worker.state();
                (busy || self.prepare_inflight.load(Ordering::Acquire), error)
            }
            None => (false, None),
        }
    }
    /// 渲染器的准备状态快照（诊断包用）：模型/编辑代次、作用域与区间数。
    ///
    /// 【为什么单独抽出来】`Snapshot` 里那段诊断需要当前分配区间才能算逐输出读数；
    /// 诊断包在任意时刻被导出，不值得为它触发一次完整快照。这里只给"准备好了没有、
    /// 准备的是哪一版"，那正是排查"渲染结果陈旧"时要看的东西。
    pub(crate) fn prepared_snapshot(&self) -> Option<serde_json::Value> {
        self.prepared.lock_or_recover().as_ref().map(|version| {
            serde_json::json!({
                "model": version.model,
                "edit": version.edit,
                "epoch": version.epoch,
                "assignment": version.assignment,
                "regions": version.keys.len(),
            })
        })
    }
    /// 宿主给本 ARA 文档的可撤销播放租约（含它要求的线程）；不寻找全局 REAPER 窗口。
    ///
    /// 【为什么连线程一起返回】调用方必须把请求投递到**创建这条租约的那条线程**上
    /// （见 `render::document::PlaybackEndpoint`）。只交出句柄，调用方就只能去猜
    /// 线程，而猜错的代价是请求永远排在一个没人排空的队列里。
    pub(crate) fn host_playback(&self) -> Option<crate::render::document::PlaybackEndpoint> {
        self.document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .and_then(|document| document.playback.lock_or_recover().clone())
    }
    /// 组件释放/文档关闭前结束后台服务，避免DLL卸载后线程仍执行插件代码。
    /// 未绑定时暂存组件state；绑定后所有处理器读取同一文档的参数权威。
    // 组件state访问器保留，供未绑定路径读取（含 test-support 下的外壳测试）。
    #[cfg(any(test, feature = "test-support"))]
    pub fn edit_state(&self) -> Arc<Mutex<crate::state_channel::EditState>> {
        self.document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .map(|document| document.edits.clone())
            .unwrap_or_else(|| self.edits.clone())
    }

    /// 恢复/undo组件状态后刷新整张文档，各renderer保持原分配。
    ///
    /// 【为什么拆成两个】这个方法会在 `transaction` 之外被调用（`restore_state`），
    /// 也会在**已经持有** `transaction` 的地方被调用（`DocumentSession::prepare_renderers`
    /// 的存档合入路径）。`std::sync::Mutex` 不可重入，两条路径共用一个"自己取锁"的
    /// 实现就会自锁 —— 用户报的"重开 ARA 工程宿主未响应"正是那一次。
    ///
    /// 现在的契约：本方法是**无锁入口**，自己取 `transaction`；
    /// [`Self::refresh_document_locked`] 要求调用方已经持有它。任何未来调用点必须
    /// 显式二选一，不存在"隐含取锁"的版本。
    pub fn refresh_document(&self) {
        let document = self
            .document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade);
        if let Some(document) = document {
            let _transaction = document
                .transaction
                .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
            self.refresh_document_locked(&document);
        }
    }

    /// [`Self::refresh_document`] 的持锁版本：**调用方必须已持有** `document.transaction`。
    ///
    /// 【为什么参数是 `&DocumentSession` 而不是自己 upgrade】持锁调用方本来就有那个
    /// 引用（`prepare_renderers` 就是 `self`），传进来既省一次 Weak 升级，也让
    /// "哪份文档的锁被持有"在签名上是唯一的。
    pub(crate) fn refresh_document_locked(&self, document: &super::document::DocumentSession) {
        let owners = document.renderer_owners();
        // 【逐 owner 的循环里必须限流】与 `document.rs` / `ara.rs` 的同一条读数共用
        // 一个桶：它们是同一件事的三个调用点，分开计数只会让"到底报了几次"失真。
        for owner in &owners {
            if let Err(error) = owner.merge_pending_restore(document) {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.instance-state-unresolved",
                    format_args!("[ara] instance state unresolved: {error}"),
                );
            }
        }
        // 【只通知】同 `DocumentSession::notify_render_input_changed` 的说明：这里是
        // "宿主交回了一份要合入的状态"，不是"现在就把 53 个实例各算一遍"。
        document.notify_render_input_changed(RenderDirtyReason::ModelSettled);
    }

    /// setState只暂存本组件恢复；宿主明确分配区域且模型ready后再合入共享权威。
    pub fn restore_state(&self, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        // 容器解析对**历史格式**（裸 `EditState`）是透明的：没有魔数就整块按旧格式读。
        // 读不出来的后果是把用户已有的编辑弄丢，所以这条兼容不是可选项。
        let state = crate::component_state::ComponentState::decode(bytes)?;
        if let Some(manifest) = state.capture.as_deref() {
            match serde_json::from_slice::<serde_json::Value>(manifest) {
                // 【为什么清单失败只记日志】PCM 丢了不该让参数曲线也读不出来 ——
                // 那是两件独立的用户资产，而参数是更贵的那一份。
                Ok(value) => {
                    if let Some(origin) = value["eventOriginSamples"].as_i64() {
                        // 【组件 state 是“确认过”的事实】它可以覆盖一个暂定的
                        // origin（复制/粘贴 Event FX 时旧值必须能被纠正）。
                        // 它是否属于当前宿主读数由 HostClock 每块校验。
                        self.note_event_origin(origin, 2);
                    }
                    if let Err(error) = self.capture.restore_manifest(&value) {
                        log::warn!("[capture] manifest restore failed: {error}");
                    }
                }
                Err(error) => log::warn!("[capture] manifest is not valid JSON: {error}"),
            }
        }
        // 【Capture 的用户曲线走会话，不走 `pending_restore`】`pending_restore` 的读者
        // 是 `merge_pending_restore`，它只服务 ARA 文档；没有文档时那条路是 no-op
        // （见 `refresh_document`）。把曲线投给会话，它会在下一次时间线加载时叠上去。
        //
        // 会话可能还不存在（用户从没开过窗口）—— 那时先暂存在 owner 上，
        // `capture_session()` 创建会话时补投。
        if let Some(capture_edits) = state.capture_edits.as_deref() {
            match self.capture_session_if_initialized() {
                Some(session) => {
                    session.stash_serialized_capture_edits(capture_edits)?;
                    session.request_reload();
                }
                None => {
                    *self.pending_capture_edits.lock_or_recover() = Some(capture_edits.to_vec());
                }
            }
        }
        let mut restored = crate::state_channel::EditState::default();
        restored.restore(&state.edits)?;
        // 【G5】它到达时我们在不在一次编辑会话里（见 `EditState::arrived_in_edit_session`）。
        // 【为什么把 `document` 提到外面】下面还要问「宿主是不是在回放」，那需要同一份
        // 文档；在同一条语句里连续取锁会把 owner 的锁与文档的锁叠在一起。
        let document = self
            .document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade);
        restored.arrived_in_edit_session = document
            .as_ref()
            .is_some_and(|document| document.in_edit_session());
        // 组件通道也是“外部载荷”：只有冷启动或编辑会话（undo/redo）才可覆盖。
        // 重复的焦点切换/组件重交不能把旧数组盖到在线权威上。
        restored.from_archive = true;
        // 【G5-2：宿主是不是在回放撤销栈】参数编辑的撤销点走的是**组件状态**通道：
        // 宿主按 Ctrl+Z 时调用 `setState`，既不进 ARA 编辑会话，也不经过插件自己的
        // 撤销按钮。旧实现只认那两个条件，于是回放的载荷被降级成「只补缺」——
        // 用户画的那条根轨原样留着，撤销等于没发生。
        //
        // 判据按可证明程度排序（见 `DocumentSession::authoritative_restore`）：
        //   1. 宿主撤销游标**后退**过（REAPER 可读，最硬的证据）；
        //   2. 否则回落到「这份载荷与在线状态不同」—— 宿主交回来的东西里带着我们
        //      现在没有的内容，那就不是「把刚才那份又给一遍」。
        // 两条都拿不到时保持旧行为（只补缺），不猜。
        restored.arrived_in_host_replay = document.as_ref().is_some_and(|document| {
            document.authoritative_restore()
                || self.host_replayed_its_undo_stack(document)
                || Self::payload_changes_the_authority(document, &restored)
        });
        if restored.arrived_in_host_replay {
            // 宿主回放（Ctrl+Z 等）是权威：宿主里那份 auto fade 才是真的。
            // 本会话的 auto_fade_intent 缓存必须失效，否则 `model_auto_fades` 仍会
            // 用最后一次写下的值（常常是 0）→ 撤销后回退到第 1 步的淡入长度。
            for owner in document
                .as_ref()
                .map(|document| document.renderer_owners())
                .unwrap_or_default()
            {
                if let Some(host) = owner.native_host() {
                    host.forget_auto_fade_intents();
                }
            }
            if let Some(host) = self.native_host() {
                host.forget_auto_fade_intents();
            }
        }
        // 【T-D5】同一份载荷已经合入过就别再排队：宿主重复交回同一份存档时（重开编辑器、
        // 撤销后重做、文档重建），重放只会重复劳动，并在失败时重新点燃"没读回来"。
        // 两条判据各自的边界见 [`Self::restore_is_redundant`]。
        let duplicate = Self::restore_is_redundant(
            Self::restore_digest(&restored),
            *self.restore_applied_digest.lock_or_recover(),
            self.has_pending_restore(),
            document.as_ref(),
            || {
                document.as_ref().is_some_and(|document| {
                    Self::payload_changes_the_authority(document, &restored)
                })
            },
        );
        if duplicate {
            // 【Debug + 限流，不是 Info】它一次撤销会命中**每一个**实例（现场 51 次）。
            // Info 是会话叙事（一双手数得过来），这个频率属于高频跟踪：默认级别下
            // 不该出现，需要它时把日志级别调到 High 复现一次即可。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Debug,
                "ara.restore.duplicate",
                format_args!(
                    "[param] persisted state unchanged since the last merge; not replaying it"
                ),
            );
            self.refresh_document();
            return Ok(());
        }
        *self.pending_restore.lock_or_recover() = Some(restored);
        self.reset_restore_budget();
        self.note_restore_pending();
        self.refresh_document();
        Ok(())
    }

    /// 新载荷到达 ⇒ 等待账从头开始（否则上一份载荷用完的 10 s 会立刻压到这一份上）。
    pub(super) fn reset_restore_budget(&self) {
        self.restore_attempts.store(0, Ordering::Relaxed);
        *self.restore_progress.lock_or_recover() = RestoreProgress::default();
        *self.restore_next_attempt.lock_or_recover() = None;
    }
    /// 一份载荷的摘要（T-D5）：同一份存档重复交回时不再重放。
    ///
    /// 【为什么是"用户数据"摘要而不是 `encode()` 的字节摘要】见
    /// [`crate::state_channel::EditState::user_data_digest`]：编码后的字节里含
    /// `revision`，而我们自己每合入一次就把它 +1。用字节摘要时"这份载荷与在线状态
    /// 不同吗"**恒为真**，于是每一次 `setState` 都被当成一次权威回放 —— 宿主按一次
    /// Ctrl+Z，52 个实例各跑一次全量合入。
    ///
    /// 【为什么字段级比较不行】摘要要覆盖"用户真的改了参数"与"宿主只是把同一份又给了
    /// 一遍"这两种形状，而逐字段列一遍会随 schema 演进而漏判。
    pub(super) fn restore_digest(state: &crate::state_channel::EditState) -> Option<u64> {
        state.user_data_digest()
    }
    /// 这份载荷是不是「已经在位、再合一次只会得到同一个结果」（T-D5）。
    ///
    /// # 两条判据，作用域不同
    ///
    /// * **文档级**：这份载荷是**别的实例**刚合入的那一份，而且此后在线权威一个字节都
    ///   没动（见 [`DocumentSession::payload_already_merged`]）。
    /// * **本实例**：这份载荷就是我上次合入的那一份，而且此后**我**没有新载荷挂着、
    ///   在线权威也没有被谁改动过。
    ///
    /// # 为什么文档级那条是现场 E3 的正面处置
    ///
    /// 宿主按一次 Ctrl+Z 会把同一份组件状态交给**每一个**实例（现场 52 个）。旧实现
    /// 在这里没有任何判据 —— 摘要含 `revision`，而每合入一次就把它 +1，于是"和上次
    /// 合入的一样"恒为假。结果是 52 次全量合入 + 146 条渲染失效请求，用户看到的是
    /// "宿主卡住好久"。
    ///
    /// # 为什么必须再问一次在线状态
    ///
    /// 「和上次合入的一样」不等于「和现在的一样」：用户可能在两次 `setState` 之间画过
    /// 线，那时同一份载荷**必须**重放 —— 撤销回到那个状态就是一次真实的回退。只与
    /// 「上次合入的摘要」比，会把这次回退整个吞掉。
    ///
    /// # 为什么 `changes_authority` 是闭包
    ///
    /// 它要算一次在线权威的完整摘要（克隆 + 序列化整份 `EditState`）。只有"本实例这条
    /// 判据真的需要它"时才该付这笔钱 —— 文档级那条一旦成立就已经有结论了。
    fn restore_is_redundant(
        digest: Option<u64>,
        applied: Option<u64>,
        has_pending: bool,
        document: Option<&std::sync::Arc<super::document::DocumentSession>>,
        changes_authority: impl FnOnce() -> bool,
    ) -> bool {
        let Some(digest) = digest else {
            // 编不出摘要说明在线状态本身有问题（被半写、超预算）。那种时刻"多合一次"
            // 不会让情况更坏，交给既有的补缺路径。
            return false;
        };
        if document.is_some_and(|document| document.payload_already_merged(digest)) {
            return true;
        }
        applied == Some(digest) && !has_pending && !changes_authority()
    }
    /// 宿主是不是**刚刚把它的撤销栈往回拨**了（这次 `setState` 就是一次回放）。
    ///
    /// 【为什么问宿主而不是猜】见 `NativeHost::undo_cursor_moved_back`：游标方向是
    /// `setState` 里唯一可证的「这是回放」的证据。读不到（非 REAPER 宿主、不在宿主
    /// 线程、没有撤销 API）时返回 false，由摘要判据接手 —— 两条判据各管一半，谁也不
    /// 假装能回答另一个的问题。
    fn host_replayed_its_undo_stack(&self, document: &super::document::DocumentSession) -> bool {
        let Some(host) = self.native_host() else {
            return false;
        };
        host.undo_cursor_moved_back(&|| document.is_alive()) == Some(true)
    }
    /// 这份载荷会不会改变**参数权威**（曲线 / 参数块 / 轨道设置）。
    ///
    /// 【判据是「编码后的用户数据」】`restore_digest` 已经定义了「同一份用户数据」的
    /// 含义：它按**持久化形态**编码（显示数组被剥掉），因此一次纯几何变化、一次纯显示
    /// 刷新都不会被误判成「内容变了」。直接比两份状态，比逐字段列一遍更不容易漏。
    ///
    /// 【拿不到摘要时返回 false】编不出来说明在线状态本身有问题（被半写、超预算）；
    /// 那种时刻「多覆盖一次」不会让情况更好，交给既有的补缺路径。
    fn payload_changes_the_authority(
        document: &super::document::DocumentSession,
        payload: &crate::state_channel::EditState,
    ) -> bool {
        let Some(payload_digest) = Self::restore_digest(payload) else {
            return false;
        };
        let live = document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits);
        Self::restore_digest(&live) != Some(payload_digest)
    }
    /// 宿主图的形状摘要：**它是等待时间的唯一时钟**（T-D3）。
    ///
    /// 【为什么是摘要而不是计数】"宿主有没有动过"要一次比较得出结论。把
    /// `track_bindings` / `regions` / `region_items` 一起哈希，任何一次真实的交付
    /// 都会改变它，而我们的轮询不会 —— 于是"十秒"第一次真的是"十秒宿主没动"。
    pub(super) fn restore_signature(&self, document: &super::document::DocumentSession) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        {
            let bindings = document.track_bindings.lock_or_recover();
            for (id, members) in bindings.iter() {
                id.hash(&mut hasher);
                members.hash(&mut hasher);
            }
        }
        document.regions.lock_or_recover().len().hash(&mut hasher);
        document
            .region_items
            .lock_or_recover_ranked(crate::sync::LockRank::RegionItems)
            .len()
            .hash(&mut hasher);
        hasher.finish()
    }
    /// 是否还有一份**没合入**的持久化载荷（组件状态或 ARA 存档）。
    ///
    /// 【为什么需要这个只读问题】存档路径必须能判断"内存里的编辑是不是用户的数据"。
    /// 载荷还在 ⇒ 不是。见 `DocumentSession::has_unmerged_restore`。
    pub(crate) fn has_pending_restore(&self) -> bool {
        self.pending_restore.lock_or_recover().is_some()
    }
    /// 未合入载荷的编码形式（存档路径的兜底：宁可交回它，也不交空块）。
    pub(crate) fn pending_restore_bytes(&self) -> Option<Vec<u8>> {
        self.pending_restore
            .lock_or_recover()
            .as_ref()
            .and_then(|state| state.encode().ok())
    }
    /// 调用方持文档transaction；恢复候选集由宿主区域分配收窄，不按名称/旧序号猜测。
    ///
    /// 【为什么外面再包一层】恢复失败此前只有调用点的 `log::warn!`，用户与诊断包都
    /// 看不到"参数到底读回来没有"。包装层把结果写进 `restore_status`，四个调用点
    /// 不必各自重复这件事。
    ///
    /// 【T-D3：等待只由宿主图的变化推进】旧实现用"我们 poll 了多少次"当预算，
    /// 于是界面刷新得越快、预算烧得越快，10 秒的窗口能打印出 38.2 秒。现在只有一个
    /// 起点：图签名最后一次变化的时刻。签名不变且超过 `RESTORE_WAIT_WINDOW` 才报一次
    /// "没等到"，之后**不再重报**，直到宿主图再次变化。
    pub(in crate::render) fn merge_pending_restore(
        &self,
        document: &super::document::DocumentSession,
    ) -> Result<(), String> {
        // 【为什么要先看有没有载荷】成功路径会 `take()` 掉 pending；只有"进来时有、
        // 出去时没有"才说明这一次真的把状态合进去了。没有这个前提，一个从未收到
        // 载荷的实例也会被记成"恢复成功"。
        if !self.pending_restore.lock_or_recover().is_some() {
            return Ok(());
        }
        // 【同一份用户数据已经在位 ⇒ 消费掉它，什么都不做】见 `DocumentSession::last_merged`：
        // 宿主按一次 Ctrl+Z 会把同一份组件状态交给每一个实例，而其中**只有一个**需要
        // 真的合入。旧实现在这里没有判据（摘要含 `revision`，恒不相等），于是 52 个
        // 实例各跑一次全量合入 + 各自推进 `render_epoch`，紧接着 146 条渲染失效请求。
        //
        // 【必须**消费**掉，不能留着】留着会让下一次 `refresh_document` 再试一遍，
        // 而它永远不会成功（那份用户数据已经在位了）—— 于是"还有未合入载荷"恒为真，
        // 存档路径的守卫会让此后所有新编辑都不落盘。
        //
        // 【先取摘要，再进 `if let`】Rust 2021 的 `if let` 会把 scrutinee 的临时量
        // （这里就是 `pending_restore` 的 MutexGuard）活到整个块结束 —— 块里
        // `*self.pending_restore.lock_or_recover() = None` 的第二次取锁随即自锁
        // （`std::sync::Mutex` 不可重入）。独立的 `let` 语句让 guard 在分号处就释放。
        let queued_digest = self
            .pending_restore
            .lock_or_recover()
            .as_ref()
            .and_then(Self::restore_digest);
        if let Some(digest) = queued_digest {
            if document.payload_already_merged(digest) {
                *self.pending_restore.lock_or_recover() = None;
                self.reset_restore_budget();
                self.note_restore_applied();
                // 【同上：Debug + 限流】见 `restore_state` 里同一条读数的说明。
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Debug,
                    "ara.restore.duplicate",
                    format_args!(
                        "[param] the payload is already merged; consumed without a replay"
                    ),
                );
                return Ok(());
            }
        }
        let now = std::time::Instant::now();
        let signature = self.restore_signature(document);
        let (waited, reported, changed) = {
            let mut progress = self.restore_progress.lock_or_recover();
            let changed = progress.signature != signature;
            if progress.since.is_none() || changed {
                progress.signature = signature;
                progress.since = Some(now);
                progress.reported = false;
            }
            (
                now.duration_since(progress.since.unwrap_or(now)),
                progress.reported,
                changed,
            )
        };
        if changed {
            // 宿主动了 ⇒ 退避失效，立刻重试一次（否则"改完工程还得再等十秒"）。
            *self.restore_next_attempt.lock_or_recover() = None;
            *self.restore_pending_reason.lock_or_recover() = None;
        }
        {
            let mut next = self.restore_next_attempt.lock_or_recover();
            if let Some(at) = *next {
                if now < at {
                    return Ok(());
                }
                *next = None;
            }
        }
        self.restore_attempts.fetch_add(1, Ordering::Relaxed);
        // 摘要要在 inner 之前取：成功路径会把 pending `take()` 掉。
        let pending_digest = self
            .pending_restore
            .lock_or_recover()
            .as_ref()
            .and_then(Self::restore_digest);
        let result = self.merge_pending_restore_inner(document);
        match &result {
            Ok(()) => {
                if self.pending_restore.lock_or_recover().is_some() {
                    if waited >= RESTORE_WAIT_WINDOW && !reported {
                        let reason = self
                            .restore_pending_reason
                            .lock_or_recover()
                            .clone()
                            .unwrap_or_else(|| "waiting-for-host-model".to_owned());
                        self.note_restore_failed(&format!(
                            "the host graph has not changed for {:.1}s ({reason}); the saved payload is kept and retried every {}s",
                            waited.as_secs_f64(),
                            RESTORE_RETRY_INTERVAL.as_secs()
                        ));
                        self.restore_progress.lock_or_recover().reported = true;
                        *self.restore_next_attempt.lock_or_recover() =
                            Some(now + RESTORE_RETRY_INTERVAL);
                    } else if !reported {
                        // 仍有载荷挂着（文档未就绪 / 空轨 / 缺 fade 元数据）：不是失败，
                        // 只是还不能收口。
                        self.note_restore_pending();
                        if self.restore_pending_reason.lock_or_recover().is_none() {
                            *self.restore_pending_reason.lock_or_recover() =
                                Some("waiting-for-host-model".to_owned());
                        }
                    }
                } else {
                    self.note_restore_applied();
                    // 存档通道的读数：合入发生的时刻（诊断包里回答"到底合进去了没有"）。
                    document.note_archive_merged();
                    if let Some(digest) = pending_digest {
                        *self.restore_applied_digest.lock_or_recover() = Some(digest);
                        // 【文档级水位】同一份用户数据的第二份交付（下一个实例、下一次
                        // 组件状态重交）据此直接消费，不再合一遍。
                        document.note_payload_merged(digest);
                    }
                    self.reset_restore_budget();
                }
            }
            Err(error) => {
                self.note_restore_failed(error);
                self.restore_progress.lock_or_recover().reported = true;
                *self.restore_next_attempt.lock_or_recover() = Some(now + RESTORE_RETRY_INTERVAL);
            }
        }
        result
    }

    /// 【T18】`reconcile` 的身份失败属于"等宿主图重建"还是"真失败"。
    ///
    /// 【为什么抽成纯函数】它是本轮的**唯一判据**，而它决定用户看到"还在等"还是
    /// "没读回来" —— 那两句话的可执行动作完全相反。纯函数让六个边界可单测，
    /// 不必构造一整份 ARA 文档。
    ///
    /// 【为什么按措辞判而不是错误类型】`reconcile` 返回 `Result<(), String>`
    /// （`state_channel` 不依赖本模块的错误类型），三条身份错误都带 `identity`：
    /// "ARA edit identity missing…" / "…missing or ambiguous in rebuilt host graph" /
    /// "ARA saved edit identities are ambiguous…"。其余错误（修订号耗尽）是真失败。
    pub(crate) fn classify_restore_identity_error(error: &str) -> RestoreIdentityVerdict {
        // 【为什么是 `identit` 而不是 `identity`】`state_channel` 的三条措辞分别是
        // "identity missing"、"identity missing or ambiguous" 与
        // **"identities are ambiguous"** —— 第三条是复数，用全词会漏掉它，
        // 而那正是"两条存档记录指向同一条宿主轨"这个最需要继续等的形状。
        if error.contains("identit") {
            RestoreIdentityVerdict::AwaitingHostGraph
        } else {
            RestoreIdentityVerdict::Fatal
        }
    }
    pub(super) fn merge_pending_restore_inner(
        &self,
        document: &super::document::DocumentSession,
    ) -> Result<(), String> {
        let mut pending = self.pending_restore.lock_or_recover();
        let Some(saved) = pending.as_ref() else {
            return Ok(());
        };
        if !document.model_settled.load(Ordering::Acquire) {
            self.note_restore_waiting("document-not-ready");
            return Ok(());
        }
        // 【为什么先看 timeline】`assigned_timeline` 在时间线还没发布时会返回
        // "host timeline unavailable"；把它当失败会让正常重开过程显示
        // `RestoreUnresolved`。这里把它归为"还在等宿主收口"，并留下可读原因。
        if document
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .is_none()
        {
            self.note_restore_waiting("host-timeline-not-ready");
            return Ok(());
        }
        let plugin_tempo_map = document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .tempo_map
            .clone();
        let host = self.assigned_timeline(document, plugin_tempo_map.as_deref())?;
        if host.tracks.is_empty() {
            // 空轨组件仍能恢复私有参数分组；不借零音频scope恢复其它轨的源曲线。
            if saved.params.is_empty() && saved.tracks.is_empty() && saved.authority.is_pristine() {
                let mut edits = document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits);
                edits.groups = saved.groups.clone();
                edits.revision = edits
                    .revision
                    .checked_add(1)
                    .ok_or("edit revision exhausted")?;
                *pending = None;
            } else {
                self.note_restore_waiting("host-timeline-empty");
            }
            return Ok(());
        }
        // 【候选集只收本实例被分配的轨道】组件状态是**逐实例**的存档：它只带本实例
        // 服务的那些轨。文档级存档走 `DocumentSession::merge_archive_restore`，
        // 候选集是整份 `track_bindings` —— 两条通道的视野本来就不同。
        let allowed: BTreeSet<_> = host.tracks.iter().map(|t| t.id.clone()).collect();
        let bindings: crate::state_channel::TrackBindings = document
            .track_bindings
            .lock_or_recover()
            .iter()
            .filter(|(id, _)| allowed.contains(*id))
            .map(|(id, identity)| (id.clone(), identity.clone()))
            .collect();
        // 【合入的核心已经搬到文档上】`DocumentSession::merge_restore_locked` 是
        // **文档级**存档与**逐实例**组件状态共用的那一份实现 —— 两份实现迟早会漂移，
        // 而"漂移"在这里的代价正是"重开工程后参数没读回来"。
        match document.merge_restore_locked(saved, &host, &bindings)? {
            super::document::RestoreMerge::Merged => {
                *pending = None;
                Ok(())
            }
            super::document::RestoreMerge::Waiting(reason) => {
                self.note_restore_waiting(&reason);
                Ok(())
            }
        }
    }

    /// 保存前重新核对完整宿主图；歧义或中间编辑态不能伪装成可恢复的state。
    ///
    /// 【契约】只有"调用方给的 state stream 非法"才可能失败；**任何**图未就绪、
    /// flush 超时、reconcile 失败、fade 元数据在途、payload 超限都降级为"返回当前
    /// 可用的最佳载荷"。宿主把 `getState` 的失败当成"插件存档失败"，而那比保存一份
    /// 稍旧的快照糟得多。
    pub fn encode_state(&self) -> Result<Vec<u8>, String> {
        // 【WP-1 读数：宿主到底来取过没有】"宿主会不会把我们的曲线写进撤销点"这个问题
        // 此前只有间接证据（`[undo] snapshot scope=document` 0 条）。那一条只能证明
        // **我们那条分支**没跑 —— 而它没跑既可能是判据写错，也可能是宿主根本没来取。
        // 这里数的是后者：`getState` 在关块窗口里被调了几次。
        //
        // 【为什么在函数最开头】`Undo_EndBlock2` 的每一次回调都要计入，包括"图还没就绪"
        // 那条提前返回的分支 —— 那正是加载窗口里最常走的一条。
        //
        // 【为什么还要量耗时】"宿主来了，但它来取的那一份有多贵"是同一个问题的另一半：
        // 关块在宿主主线程上同步发生，`getState` 里多花一毫秒就是工程多冻一毫秒。
        // 计数器回答"来没来"，`ClosingGetState` 回答"来了多久"。
        let _closing = ClosingGetState::enter();
        let document = self
            .document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade);
        let (edits, capture_edits) = if let Some(document) = document {
            // 【为什么 flush 失败不再传播】actor 可能正在跑一次长合成；等 10 秒再失败
            // 会把宿主保存线程冻住，而且仍然存不下。短预算 + 用当前权威继续编码。
            // 【关块期间不做 actor flush】`Undo_EndBlock2` 会同步回调本函数来生成
            // 撤销快照。此时块之所以能关，正是因为**所有在途参数写入都已回执**
            // （`finish_if_idle` 的 `requests.is_empty()` 判据），`edits` 已经是最新。
            // 再等一次 200 ms 的 actor flush 只会在宿主主线程上白等 —— 现场那条
            // `flush before save failed ... saving the committed state` 就是它超时
            // 之后留下的，而超时意味着宿主拿到的是"可能缺最后一笔"的快照。
            //
            // 普通保存（用户按 Ctrl+S、宿主自动存档）仍然走 flush：那时没有
            // "请求已全部回执"这条保证。
            let closing_undo_block = document.host_undo.is_closing_block();
            if !closing_undo_block {
                if let Err(error) =
                    document.flush_editor_with_budget(std::time::Duration::from_millis(200))
                {
                    log::warn!(
                        "[ara] flush before save failed: {error}; saving the committed state"
                    );
                }
            }
            let _transaction = document
                .transaction
                .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
            if !document.model_settled.load(Ordering::Acquire) {
                // 【级别：正常路径，不是告警】FX 创建时宿主先 `getState` 再 `setActive`，
                // 于是**每一次正常加载**都会命中一次"图还没就绪"。写成 WARN，现场 81 条
                // 正常路径的噪声会把真正的 WARN 淹掉。
                //
                // 【为什么仍然保留一条升级】连续命中说明宿主根本没把图交给我们（或我们
                // 一直没收敛），那时用户每次保存拿到的都是上一份快照 —— 那是需要人看
                // 一眼的结论。第一次只记 Debug，跨过阈值才升成 Warn。
                const ESCALATE_AFTER: u32 = 8;
                let seen = self.save_before_ready.fetch_add(1, Ordering::AcqRel) + 1;
                if seen >= ESCALATE_AFTER {
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "ara.save.not-ready",
                        format_args!(
                            "[ara] {seen} consecutive save(s) arrived before the host graph was ready; \
                             the host keeps receiving the last good snapshot"
                        ),
                    );
                } else {
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Debug,
                        "ara.save.not-ready.early",
                        format_args!(
                            "[ara] save requested before the host graph is ready ({seen}); using the \
                             last good snapshot"
                        ),
                    );
                }
                let edits = self
                    .pending_restore
                    .lock_or_recover()
                    .as_ref()
                    .and_then(|state| state.encode().ok())
                    .or_else(|| document.archive_cache.lock_or_recover().clone())
                    .or_else(|| {
                        document
                            .edits
                            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                            .encode()
                            .ok()
                    })
                    .unwrap_or_else(default_edit_state_bytes);
                return self.wrap_component_state(edits, None);
            }
            // 【图就绪 ⇒ 连续计数清零】见上面 `save_before_ready` 的说明：
            // 只有"连续"命中才升级成 WARN，一次正常加载不该留下永久噪声。
            self.save_before_ready.store(0, Ordering::Release);
            if let Err(error) = self.merge_pending_restore(&document) {
                log::warn!("[ara] merge pending restore before save failed: {error}");
            }
            let mut local = {
                let mut edits = document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits);
                if let Err(error) = edits.reconcile(&document.track_bindings.lock_or_recover()) {
                    log::warn!(
                        "[ara] reconcile before save failed: {error}; saving the unpruned state"
                    );
                }
                edits.clone()
            };
            // 分析结果写在 live 时间线的 take 字段；`EditState` 是另一份存档权威。
            // 保存前收一次，否则本次分析永远进不了下一次 getState / ARA 存档。
            // The enclosing save already owns `document.transaction`. Re-entering
            // workspace_timeline() would wait forever on that non-recursive mutex.
            // Release the edits guard before projecting the timeline as well.
            let live_timeline = document.workspace_timeline_locked().ok();
            if let Some(timeline) = live_timeline.as_ref() {
                local.capture_take_syllables(timeline);
                local.prune_take_syllables(timeline);
            }
            // 【关块期间的载荷必须是**文档级**完整快照】见 `encode_state` 的调用方：
            // `Undo_EndBlock2` 会同步回调本函数来生成撤销快照。而权威是**文档级**的
            // （`DocumentSession.edits` 被 53 个实例共享），载荷却是**实例级**的 ——
            // 视图/编辑器形态的实例甚至没有 renderer 分配，`assigned_timeline` 的
            // `tracks` 为空 ⇒ `allowed` 为空 ⇒ 载荷里一条曲线都没有。于是宿主存下一个
            // 空撤销点，Ctrl+Z 之后参数线纹丝不动（现场 16 次
            // `block closed: nothing to flush`）。
            //
            // 普通保存仍按实例裁剪：那是 ARA 的存档契约（一个组件只拥有它被分配的轨）。
            if closing_undo_block {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Debug,
                    "undo.snapshot.scope",
                    format_args!(
                        "[undo] snapshot scope=document (the host is closing an undo block): \
                         roots={} tracks={} bindings={}",
                        local.params.len(),
                        local.tracks.len(),
                        local.bindings.len()
                    ),
                );
            } else {
                let plugin_tempo_map = document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .tempo_map
                    .clone();
                match self.assigned_timeline(&document, plugin_tempo_map.as_deref()) {
                    Ok(host) => {
                        let allowed: BTreeSet<_> =
                            host.tracks.iter().map(|t| t.id.clone()).collect();
                        local.params.retain(|id, _| allowed.contains(id));
                        local.param_block_edits.retain(|id, _| allowed.contains(id));
                        local.tracks.retain(|t| allowed.contains(&t.id));
                        let clips = host
                            .clips
                            .iter()
                            .map(|clip| clip.id.clone())
                            .collect::<BTreeSet<_>>();
                        // 【曲线按**根轨**裁剪】权威是 root 作用域的：一个组件只服务它被分配
                        // 的那些轨，所以只保留这些根上的 run。不裁剪会让一个组件把另一个组件
                        // 的参数写进自己的存档（两个组件共享同一 source/modification 身份时
                        // 尤其明显）。
                        local.authority.retain_roots(&allowed);
                        // 音节缓存按 Clip 身份裁剪：它真实持有的片段就是本组件保存时
                        // 可见的 clip 集，与 authority 的 root 作用域互相独立。
                        local.prune_take_syllable_clips(&clips);
                        if !local.fades.is_empty() {
                            let items = document.fade_items_locked(&clips);
                            // 【为什么这里不再失败】fade 元数据在途时保留整份 fade 表；
                            // 恢复端会按 clip 身份逐条 reconcile，丢几条好过整份存不下。
                            if items.is_empty() && !clips.is_empty() {
                                log::warn!(
                                "[ara] fade ownership metadata pending; saving the unpruned fades"
                            );
                            } else {
                                local.fades.retain(|item, _| items.contains(item));
                            }
                        }
                        local.bindings.retain(|id, _| allowed.contains(id));
                    }
                    Err(error) => {
                        log::warn!(
                            "[ara] assigned timeline unavailable during save: {error}; saving the \
                         full state"
                        );
                    }
                }
            }
            // 存档携带分析基线缓存：它不是编辑真相，但冷恢复渲染需要“原始值”
            // 才能计算用户曲线相对源音高的偏移。authority 仍只存显式编辑。
            for (root, base) in document.baseline_snapshot() {
                if let Some(params) = local.params.get_mut(&root) {
                    params.pitch_orig = base.pitch_orig;
                    params.dyn_orig = base.dyn_orig;
                    params.tension_orig = base.tension_orig;
                    params.pitch_orig_key = base.pitch_key;
                    params.dyn_orig_key = base.dyn_key;
                }
            }
            match local.encode() {
                Ok(bytes) => {
                    *self.last_ara_state.lock_or_recover() = Some(bytes.clone());
                    (bytes, None)
                }
                Err(error) => {
                    log::error!("[ara] state encode failed: {error}; using the last good snapshot");
                    (
                        self.last_ara_state
                            .lock_or_recover()
                            .clone()
                            .unwrap_or_else(default_edit_state_bytes),
                        None,
                    )
                }
            }
        } else if self.bound_once.load(Ordering::Acquire) {
            // 【为什么不能落到 Capture 分支】这个实例曾经绑定过 ARA，只是文档已经
            // 关闭。Capture 的 `self.edits` 从未被 ARA 写过；序列化它等于用一份空
            // 状态覆盖用户全部编辑。保留最后一份成功载荷（或尚未合入的恢复载荷）。
            let edits = self
                .last_ara_state
                .lock_or_recover()
                .clone()
                .or_else(|| {
                    self.pending_restore
                        .lock_or_recover()
                        .as_ref()
                        .and_then(|state| state.encode().ok())
                })
                .unwrap_or_else(default_edit_state_bytes);
            (edits, None)
        } else {
            // 【Capture 形态：用户曲线在会话上，不在这里】`self.edits` 从未被任何
            // Capture 生产路径写过 —— 序列化它只会得到一个语法合法、语义为空的
            // `EditState`（那正是"重开工程参数全丢"的直接原因）。真正的权威是
            // `EditorSession::timeline`，见 `editor::capture_edits`。
            //
            // `edits` 仍然写一份默认 `EditState`：`restore_state` 要能把它读回来，
            // 而 ARA 字段在 Capture 下本来就该是空的。
            let edits = self
                .pending_restore
                .lock_or_recover()
                .as_ref()
                .and_then(|state| state.encode().ok())
                .or_else(|| {
                    self.edits
                        .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                        .encode()
                        .ok()
                })
                .unwrap_or_else(default_edit_state_bytes);
            let capture_edits = self.capture_edits_for_save();
            (edits, capture_edits)
        };
        self.wrap_component_state(edits, capture_edits)
    }

    /// 保存 Capture 用户编辑：优先 live 会话，其次恢复载荷，最后 owner 暂存。
    ///
    /// 【为什么顺序不能反】live 编辑是用户刚做的事，最权威；恢复载荷是"还没合入
    /// 时间线"的存档；owner 暂存是"连会话都还没建"。反过来会让一次保存把用户刚
    /// 画的曲线覆盖成旧存档。
    pub(super) fn capture_edits_for_save(&self) -> Option<Vec<u8>> {
        match self.capture_session_if_initialized() {
            Some(session) => {
                // 【为什么不是只看 `is_loaded`】恢复后、actor 第一次加载前，时间线可能
                // 已经被写入（恢复路径/测试）；那仍是 live 权威，不能回落到空载荷。
                let live = if session.is_loaded() || session.has_live_capture_edits() {
                    if let Err(error) =
                        session.flush_with_budget(std::time::Duration::from_millis(200))
                    {
                        log::warn!(
                            "[capture] flush before save exceeded the budget: {error}; using \
                             the last committed curves"
                        );
                    }
                    match session.serialize_capture_edits() {
                        Ok(bytes) => Some(bytes),
                        Err(error) => {
                            log::error!("[capture] serialize before save failed: {error}");
                            None
                        }
                    }
                } else {
                    None
                };
                live.or_else(|| session.serialize_pending_capture_edits())
            }
            None => self.pending_capture_edits.lock_or_recover().clone(),
        }
    }

    /// 把 `EditState` 字节与 Capture 清单包成组件 state。
    ///
    /// 【为什么清单只带路径】PCM 在 sidecar 文件里（见 `capture::sidecar`）：
    /// 组件 state 的预算是 `MAX_COMPONENT_STATE`（64 MiB），而 4 分钟立体声 96 kHz 已是 184 MB，何况组件 state
    /// 会进宿主的每一次保存与撤销快照。清单是几 KB。
    pub(super) fn wrap_component_state(
        &self,
        edits: Vec<u8>,
        capture_edits: Option<Vec<u8>>,
    ) -> Result<Vec<u8>, String> {
        let mut capture = self.capture.manifest();
        // 事件起点是实例级事实，必须随组件 state 持久化：宿主下一次只报绝对域时，
        // 插件仍能把它映射回事件本地时间轴。
        if let Some(origin) = self.event_origin_samples() {
            capture["eventOriginSamples"] = serde_json::json!(origin);
        }
        let has_takes = capture["takes"]
            .as_array()
            .is_some_and(|takes| !takes.is_empty());
        // 事件起点即使还没有 take 也要持久化：下一次播放宿主可能只报绝对域。
        let has_capture_meta = has_takes || self.event_origin_samples().is_some();
        // 【为什么没有 Capture 数据时返回**裸** `EditState` 字节】两重理由：
        //
        // 1. 那些实例没有任何额外信息要存，套一层容器纯是开销；
        // 2. 更重要的是**兼容性**：此前 `encode_state` 的输出就是 `EditState` 的
        //    编码（ARA 路径下是一段 JSON）。加容器会让每一个既有消费者与既有工程
        //    都读到看不懂的东西 —— 而它们本来完全正常。
        //
        // 于是格式变成"有 Capture 数据才是容器，否则是历史格式"，而 `decode`
        // 两种都认。这条不对称是有意的：新信息需要新格式，旧信息不需要。
        let capture_edits = capture_edits.filter(|bytes| !bytes.is_empty());
        if !has_capture_meta && capture_edits.is_none() {
            return Ok(edits);
        }
        Ok(crate::component_state::ComponentState {
            edits,
            capture: has_capture_meta.then(|| capture.to_string().into_bytes()),
            capture_edits,
        }
        .encode())
    }
}

#[cfg(test)]
mod restore_identity_tests {
    use super::*;
    use std::cell::Cell;

    fn document() -> std::sync::Arc<super::super::document::DocumentSession> {
        super::super::document::DocumentSession::new(50_101)
    }

    /// 一份最小用户数据：只有一条根（组件状态本来就是按实例裁剪的，形状就该是这样）。
    fn payload() -> crate::state_channel::EditState {
        let mut payload = crate::state_channel::EditState::default();
        payload
            .authority
            .roots
            .insert("root-a".into(), Default::default());
        payload
    }

    /// **回归：同一份用户数据的第二次交付不再合入。**
    ///
    /// 【为什么这条是用户报障的原形】宿主按一次 Ctrl+Z 把同一份组件状态交给现场 52 个
    /// 实例。旧实现每次都判定"这和我现在的不一样"（摘要里含 `revision`，而每合入一次
    /// 就把它 +1），于是 52 次全量合入 + 146 条渲染失效请求 —— 用户看到的是"宿主卡住
    /// 好久"。
    #[test]
    fn the_same_payload_does_not_advance_the_edit_revision() {
        let document = document();
        let payload = payload();
        let digest = ExtensionOwner::restore_digest(&payload).expect("digest");
        let asked = Cell::new(0);
        let ask = || {
            asked.set(asked.get() + 1);
            true
        };
        // 第一次交付：还没人合入过，必须合入。
        assert!(
            !ExtensionOwner::restore_is_redundant(Some(digest), None, false, Some(&document), ask),
            "还没合入过的载荷必须合入"
        );
        // 模拟第一个实例真的合入了它。
        *document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits) = payload.clone();
        document.note_payload_merged(digest);
        let revision = document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .revision;
        // 第二个实例（自己从没合入过任何东西）拿到同一份载荷。
        assert!(
            ExtensionOwner::restore_is_redundant(Some(digest), None, false, Some(&document), ask),
            "同一份用户数据已经在位，第二个实例不该再合一次"
        );
        assert_eq!(
            document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                .revision,
            revision,
            "跳过合入不得推进权威水位"
        );
        assert_eq!(
            asked.get(),
            0,
            "文档级判据一旦成立，就不该再算一次在线权威的完整摘要"
        );
        document.close();
    }

    /// **回归：真正的撤销绝不被去重吞掉。**
    ///
    /// 【为什么必须单独钉住】去重的收益是"少算"，代价可能是"吞掉一次撤销"。用户在两
    /// 次 `setState` 之间画过线时，宿主交回的那份**旧**载荷正是撤销的目标状态 —— 水位
    /// 失配，必须重放。
    #[test]
    fn a_genuine_undo_is_never_redundant() {
        let document = document();
        let payload = payload();
        let digest = ExtensionOwner::restore_digest(&payload).expect("digest");
        // 上一次合入的正是这一份，水位是当时那一版。
        document.note_payload_merged(digest);
        // 用户此后画了一笔：权威动过，同一份载荷再合一次就是一次真实的回退。
        document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .revision += 1;
        let asked = Cell::new(0);
        assert!(
            !ExtensionOwner::restore_is_redundant(
                Some(digest),
                Some(digest),
                false,
                Some(&document),
                || {
                    asked.set(asked.get() + 1);
                    true
                },
            ),
            "权威动过之后，同一份载荷必须重放"
        );
        assert_eq!(
            asked.get(),
            1,
            "本实例这条判据必须真的问一次在线权威，否则它只是在猜"
        );
        document.close();
    }

    /// **回归：还有载荷没合入时不许跳过。**
    ///
    /// 【为什么】"上次合入的就是这一份"不等于"这一份已经在位"：中间可能挂着另一份还
    /// 没合入的载荷（宿主图还没长成），而那一份才可能是用户要的结果。跳过它等于把
    /// 用户刚做的编辑丢掉。
    #[test]
    fn a_payload_still_in_flight_is_never_skipped() {
        let document = document();
        let digest = ExtensionOwner::restore_digest(&payload()).expect("digest");
        document.note_payload_merged(digest);
        // 权威动过（水位失配），于是只剩"本实例"那条判据在起作用。
        document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .revision += 1;
        assert!(
            !ExtensionOwner::restore_is_redundant(
                Some(digest),
                Some(digest),
                true,
                Some(&document),
                || false,
            ),
            "还有载荷挂着没合入时，不许把新到的那份判成重复"
        );
        document.close();
    }

    /// **回归：pending 的组件状态与刚合入的存档是同一份用户数据时，不得自锁。**
    ///
    /// 【为什么】宿主重开工程时，组件 `setState` 先把一份载荷放进
    /// `pending_restore`（模型图还没收口，合不动）；随后文档级 ARA 存档到达并合入，
    /// `note_payload_merged` 把这份**相同摘要**记成"已经在位"。下一次
    /// `merge_pending_restore` 若在 `if let` scrutinee 里仍持有 `pending_restore` 的
    /// guard，块内的第二次 `lock_or_recover()` 就会把宿主线程锁死。
    /// 载荷必须被消费（清掉），且调用必须返回。
    #[test]
    fn a_pending_payload_equal_to_the_merged_archive_is_consumed_without_deadlock() {
        let (model, owners, _ids) = crate::editor::session::tests::workspace_fixture();
        let document = model.session();
        document.model_settled.store(false, Ordering::Release);
        let state = payload();
        owners[0].restore_state(&state.encode().unwrap()).unwrap();
        assert!(
            owners[0].has_pending_restore(),
            "模型未收口时载荷必须留在 pending 里"
        );
        let digest = {
            let pending = owners[0].pending_restore.lock_or_recover();
            ExtensionOwner::restore_digest(pending.as_ref().expect("pending")).expect("digest")
        };
        // 存档合入成功之后的水位（merge_archive_restore_locked 的 note_payload_merged）。
        document.note_payload_merged(digest);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let owner = owners[0].clone();
        let doc = document.clone();
        let worker = std::thread::spawn(move || {
            let ok = owner.merge_pending_restore(&doc).is_ok();
            let _ = done_tx.send(ok);
        });
        let done = done_rx.recv_timeout(std::time::Duration::from_secs(3));
        assert!(
            done.is_ok(),
            "merge_pending_restore 在 pending_restore 上自锁"
        );
        worker.join().unwrap();
        assert!(
            !owners[0].has_pending_restore(),
            "同一份用户数据已经在位 ⇒ pending 必须被消费掉"
        );
        document.close();
    }
}
