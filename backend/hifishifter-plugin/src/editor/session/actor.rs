//! `EditorSession` 的 **actor 生命周期与命令循环**：构造（ARA / capture 两种形态）、
//! 邮箱入队与预算内 flush、`run` 主循环、视图注销与会话关闭。
//!
//! 【为什么单独一个文件】会话 actor 曾与渲染/分析/宿主回写同住一个 11.6k 行文件。
//! 本文件只承载 actor 本体（谁活着、队列怎么排空、线程怎么退出）；域命令见
//! `render.rs` / `analysis.rs` / `host.rs` / `import.rs` / `publish.rs`。
//! 方法自 `session.rs` 的巨型 `impl` 块机械搬家而来 —— 会话语义不动。

use super::*;
impl EditorSession {
    /// 导入目标只接受当前原GUI已授权轨道；未指定时由native直接parent决定空轨首次导入。
    pub(crate) fn host_track_id(&self, id: &str) -> Result<String, String> {
        let bare = id
            .strip_prefix(&self.namespace)
            .ok_or_else(|| "import track belongs to another editor".to_owned())?;
        // 【为什么读发布快照而不是 timeline】本函数在宿主 UI 线程上被调用
        // （MIDI 新建 / 导入），而 timeline 会被 actor 在整份投影期间持有 ——
        // 在宿主线程上等它，就是"宿主未响应"。快照由清单投影发布，读它只克隆一个 Arc。
        let in_timeline = self.host_track(bare).is_some();
        // 非 ARA 的宿主轨道可能还没有任何 MIDI item，因此不在时间线投影里；
        // 工作区仍然知道它，创建 MIDI item 必须能用这条轨。
        let in_workspace = self.host_midi.track_target(bare).is_some();
        if !in_timeline && !in_workspace {
            return Err("unknown editor import track".into());
        }
        Ok(bare.to_owned())
    }

    /// 每个真实文档唯一actor；worker与会话均用weak，不形成document→actor→document循环。
    pub(crate) fn new(document: &Arc<DocumentSession>) -> Result<Arc<Self>, String> {
        Self::new_with(SessionBacking::Ara(Arc::downgrade(document)))
    }

    /// Capture 形态的会话：宿主没给 ARA，时间线来自捕获存储。
    ///
    /// 【为什么可以没有文档】Capture 的全部内容都是本插件自己录进来的：没有宿主
    /// 几何、没有宿主撤销栈、参数就是权威。文档在这里唯一的作用是"时间线从哪来"，
    /// 而那件事由 [`SessionBacking`] 回答。
    pub(crate) fn new_capture(
        owner: &Arc<crate::render::extension::ExtensionOwner>,
    ) -> Result<Arc<Self>, String> {
        Self::new_with(SessionBacking::Capture(Arc::downgrade(owner)))
    }

    fn new_with(backing: SessionBacking) -> Result<Arc<Self>, String> {
        // 【为什么这里不再做 temp sweep】`remove_dir_all` 在 Windows 上可能耗时数秒；
        // 本函数跑在宿主 UI 线程上，而它的 ARA 调用点还持有 `DocumentSession::transaction`。
        // 清扫改由会话 actor 的空闲 tick 分片执行（见 `temp_sweep::sweep_step`）。
        crate::editor::resources::initialize_models();
        // One monotonic counter feeds both the private id namespace and the
        // process-local MCP session serial: the serial is never reused, so an
        // opaque MCP revision from a closed session can never validate against
        // a new session.
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let session_serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let namespace = format!("hfs-ui-{}-{}-", std::process::id(), session_serial);
        let (queue, receiver) = mpsc::sync_channel(32);
        let (analysis_sender, analysis_updates) = mpsc::channel();
        // 【为什么从设置里播种网格】网格是 HiFiShifter 自有的编辑设置（宿主没有对应
        // 概念），存在进程级的 `settings_store` 里。`ProjectState::default()` 只带出厂
        // 值，不播种的话用户在插件里设过的网格会在换工程/重启后归零 —— 而设置本该
        // 属于用户、不属于某一个工程。
        let initial_project = {
            let settings = crate::settings_store::settings();
            let mut project = ProjectState::default();
            project.grid_size =
                hifishifter_kernel::config::TimelineSnapSettings::normalize_grid_size(
                    &settings.grid_size,
                );
            // 音阶是 HiFiShifter 自有的设置（宿主没有对应概念），必须从用户设置里
            // 播种 —— 否则用户在插件里选过的音阶会在换工程/重启后归零，而渲染缓存键
            // 与级数渲染都锚定它。
            let musical = settings.plugin_musical_context;
            project.base_scale =
                hifishifter_kernel::state::model::normalize_scale_key(&musical.base_scale);
            project.use_custom_scale = musical.use_custom_scale && musical.custom_scale.is_some();
            project.custom_scale = musical.custom_scale.map(|scale| scale.normalized());
            // 记事本正文同理：插件没有工程文件，正文存在插件自己的数据目录里
            // （见 `editor/notebook.rs`）。不在这里播种的话，`get_project_meta`
            // 会回报空正文，前端面板一片空白 —— 而磁盘上其实有内容。
            project.notes_markdown = crate::editor::notebook::store().notes();
            project
        };
        let session = Arc::new(Self {
            backing,
            timeline: EditorTimelineLock::new(TimelineState::default()),
            pending_capture_edits: Mutex::new(None),
            origins: Mutex::new(Default::default()),
            capture_arrangement: Mutex::new(Default::default()),
            local_clipboard: Mutex::new(None),
            param_intents: Mutex::new(Vec::new()),
            history: Mutex::new(Default::default()),
            last_edit_origin: AtomicU8::new(0),
            project: Mutex::new(initial_project),
            loaded: Mutex::new(Default::default()),
            session_serial,
            // 渲染用的 PCM 暂存同样搬出 `%TEMP%`：磁盘清理在会话进行中删掉这些
            // 文件会让正在进行的渲染失败。命名空间含 pid 与序号，多个宿主进程
            // 之间不会互相覆盖。
            pcm_dir: hifishifter_kernel::config_location::local_data_subdir("pcm").join(&namespace),
            source_files: Default::default(),
            namespace,
            browser_roots: Mutex::new(Vec::new()),
            clipboard_midi: Mutex::new(std::collections::VecDeque::new()),
            display_waveforms: Mutex::new(HashMap::new()),
            peaks: Mutex::new(HashMap::new()),
            queue,
            worker: Mutex::new(None),
            analysis_sender,
            analysis_updates: Mutex::new(analysis_updates),
            views: Mutex::new(HashMap::new()),
            syllable_flights: Mutex::new(HashMap::new()),
            superseded_syllables: Mutex::new(HashMap::new()),
            analysis_cancel: Arc::new(AtomicBool::new(false)),
            analysis_workers: Mutex::new(Vec::new()),
            generation: AtomicU64::new(0),
            timeline_revision: AtomicU64::new(0),
            revision_bumps_dirty: AtomicU64::new(0),
            revision_bumps_publish: AtomicU64::new(0),
            syllable_revision: AtomicU64::new(0),
            emitted_clip_pitch: Mutex::new(HashMap::new()),
            pitch_assembly_pending: Mutex::new(HashMap::new()),
            clip_pitch_emit_seq: AtomicU64::new(0),
            derived_audio_fingerprint: Mutex::new(None),
            revision_bumps_analysis: AtomicU64::new(0),
            params_revision: AtomicU64::new(1),
            last_revision_report: Mutex::new(None),
            clip_count: AtomicU64::new(0),
            ui_index: Mutex::new(Arc::new(UiIndex::default())),
            host_tracks: Mutex::new(Arc::new(Default::default())),
            analysis_abandoned: Mutex::new(std::collections::BTreeSet::new()),
            auto_pitch_write: Mutex::new(AutoPitchWrite::default()),
            suppress_auto_pitch_write: AtomicBool::new(false),
            submitted: AtomicU64::new(0),
            processed: AtomicU64::new(0),
            applied: AtomicU64::new(0),
            host_version: AtomicU64::new(0),
            notified_fingerprint: Mutex::new(None),
            host_midi: crate::host::HostMidiService::default(),
            ui_geometry_version: AtomicU64::new(0),
            ui_presentation_version: AtomicU64::new(0),
            project_duration: AtomicU64::new(0),
            error: Mutex::new(None),
            render_error: Mutex::new(None),
            render_error_code: Mutex::new(None),
            render_error_detail: Mutex::new(None),
            render_requested: AtomicBool::new(false),
            render_request_seq: AtomicU64::new(0),
            #[cfg(any(test, feature = "test-support"))]
            render_starts: AtomicU64::new(0),
            rearm_requests: AtomicU64::new(0),
            bypass_gate_logged: AtomicU8::new(0),
            playhead_gaps: Mutex::new(PlayheadGaps::default()),
            transport_stall: Mutex::new(None),
            pending_since: Mutex::new(None),
            pending_report_stage: std::sync::atomic::AtomicU8::new(0),
            render_task: Mutex::new(None),
            render_started: Mutex::new(None),
            render_announced: AtomicBool::new(false),
            render_progress_bits: AtomicU64::new(f64::NAN.to_bits()),
            render_ticket: AtomicU64::new(0),
            render_progress_ticket: AtomicU64::new(0),
            render_progress_tracked: AtomicBool::new(false),
            render_stage: AtomicU8::new(Stage::Idle.encode()),
            apply_cache: std::sync::RwLock::new(None),
            closed: AtomicBool::new(false),
            host_history: AtomicBool::new(false),
            gesture: Mutex::new(None),
            param_commit_seq: AtomicU64::new(0),
            host_selection: Mutex::new(None),
            reload_requested: AtomicBool::new(false),
            initial_retry_at: Mutex::new(None),
        });
        let weak = Arc::downgrade(&session);
        let worker = std::thread::Builder::new()
            .name("hfs-embedded-editor".into())
            .spawn(move || Self::run(weak, receiver))
            .map_err(|e| format!("create editor command worker: {e}"))?;
        *session.worker.lock_or_recover() = Some(worker);
        crate::editor::events::register(&session);
        // 【为什么创建时就发布一次】状态栏的第一拍轮询可能早于任何命令；缓存空着
        // 会答 `busy`（正确但没必要），而这一份就是真实的初始读数。
        session.publish_apply_state();
        Ok(session)
    }

    /// 本会话是否服务 Capture 形态（没有 ARA 文档）。
    pub(crate) fn is_capture(&self) -> bool {
        matches!(self.backing, SessionBacking::Capture(_))
    }

    /// Process-local monotonic session identity (never reused, never persisted).
    pub(crate) fn session_serial(&self) -> u64 {
        self.session_serial
    }

    /// Whether this session has been closed and can no longer serve commands.
    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// The MCP target id of this editor session, if it can still be a target.
    ///
    /// ARA documents keep `doc:{pid}:{document_id}`; Capture sessions use
    /// `capture:{pid}:{session_serial}`.
    pub fn mcp_target_id(&self) -> Option<String> {
        if self.is_capture() {
            Some(crate::mcp::targets::capture_target_id_for(
                self.session_serial,
            ))
        } else {
            self.document()
                .map(|document| crate::mcp::targets::target_id_for(document.id))
        }
    }

    /// 活着的 ARA 文档；Capture 形态恒为 `None`。
    pub(crate) fn document(&self) -> Option<Arc<DocumentSession>> {
        match &self.backing {
            SessionBacking::Ara(document) => document.upgrade(),
            SessionBacking::Capture(_) => None,
        }
    }

    /// 需要文档的路径用这个取；Capture 形态给出与"文档已关闭"同一句错误。
    pub(super) fn require_document(&self) -> Result<Arc<DocumentSession>, String> {
        self.document()
            .ok_or(crate::editor::errors::DOCUMENT_CLOSED.error())
    }

    /// 时间线代次（`mark_dirty` 与 `publish_timeline` 任一都推进）。
    ///
    /// 【用途】Capture 渲染的版本闸。它比 `generation` 更贴近"渲染读的东西变没变"：
    /// 任何改了时间线的路径都会推进它，包括不标脏的那些（见字段说明）。
    /// `generation` 本身不再对外暴露 —— 它留在 `pending`/`applied` 那套进度读数里，
    /// 而那套读数问的是"编辑应用了没有"，与"渲染读的东西变没变"是两件事。
    pub(crate) fn timeline_revision(&self) -> u64 {
        self.timeline_revision.load(Ordering::Acquire)
    }

    /// Opaque revision for the MCP plug-in surface. It is derived from the
    /// same atomics the editor uses for edit/host/parameter freshness; any
    /// change that could invalidate an Agent read advances it.
    pub fn mcp_revision(&self) -> String {
        // ARA keeps the historical form exactly (document id in field 2).
        // Capture includes its non-reusable session serial, so two Capture
        // sessions can never share a revision prefix and a revision from one
        // cannot validate against another.
        if self.is_capture() {
            format!(
                "plugin:{}:capture:{}:{}:{}:{}:{}:{}:{}",
                std::process::id(),
                self.session_serial,
                self.generation.load(Ordering::Acquire),
                self.applied.load(Ordering::Acquire),
                self.host_version.load(Ordering::Acquire),
                self.timeline_revision(),
                self.params_revision.load(Ordering::Acquire),
                self.ui_geometry_version.load(Ordering::Acquire),
            )
        } else {
            let document_id = self.document().map(|document| document.id).unwrap_or(0);
            format!(
                "plugin:{}:{}:{}:{}:{}:{}:{}:{}",
                std::process::id(),
                document_id,
                self.generation.load(Ordering::Acquire),
                self.applied.load(Ordering::Acquire),
                self.host_version.load(Ordering::Acquire),
                self.timeline_revision(),
                self.params_revision.load(Ordering::Acquire),
                self.ui_geometry_version.load(Ordering::Acquire),
            )
        }
    }

    /// Submit an in-process non-view request (the plug-in MCP Hub).
    ///
    /// The request goes through the same bounded FIFO or slow lane and the same
    /// `commands::dispatch` implementation as a UI request. It does not require
    /// a `view_id` or `EditorLink`, and it is never inserted into `views`.
    pub fn submit_external(&self, command: &str, args: Value) -> Result<ExternalReply, String> {
        if self.closed.load(Ordering::Acquire) {
            return Err(crate::editor::errors::FX_PROCESSOR_CLOSED.error());
        }
        if self
            .document()
            .as_ref()
            .is_some_and(|document| !document.is_alive())
        {
            return Err(crate::editor::errors::DOCUMENT_CLOSED.error());
        }
        static NEXT_EXTERNAL_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_EXTERNAL_ID.fetch_add(1, Ordering::Relaxed);
        let (reply, receiver) = mpsc::channel();
        let (events, _events_rx) = mpsc::sync_channel(1);
        let closed = Arc::new(AtomicBool::new(false));
        let sink = UiSink {
            view_id: format!("mcp-external-{id}"),
            reply,
            events,
            closed: closed.clone(),
        };
        let request = UiRequest {
            id,
            command: command.to_owned(),
            args,
            sink,
            link: None,
        };
        if crate::editor::commands::is_slow(command) {
            if request.command == "analyze_clip_syllables" {
                self.queue
                    .try_send(Job::EnqueueSyllableAnalysis(request, None))
                    .map_err(|error| format!("editor queue unavailable: {error}"))?;
            } else if request.command == "export_pitch_to_midi" {
                self.queue
                    .try_send(Job::EnqueuePitchMidiExport(request, None))
                    .map_err(|error| format!("editor queue unavailable: {error}"))?;
            } else {
                let command = request.command.clone();
                let args = request.args.clone();
                let sink = request.sink.clone();
                crate::editor::slow_lane::submit(crate::editor::slow_lane::SlowTask::reply(
                    request.id,
                    request.command,
                    sink,
                    Box::new(move || {
                        crate::editor::commands::dispatch_slow(&command, &args).unwrap_or_else(
                            || Err("command is not dispatchable on the slow lane".into()),
                        )
                    }),
                ))?;
            }
        } else {
            self.queue
                .try_send(Job::Request(request, None))
                .map_err(|error| format!("editor queue unavailable: {error}"))?;
        }
        Ok(ExternalReply { receiver, closed })
    }

    /// 【B4】把"渲染版本是被谁推进的"打成一行（非音频线程，20 ms 定时器驱动）。
    ///
    /// 【判读方式】`dirty` 是用户/命令编辑，`analysis` 是原线补齐，
    /// `publish` 是全部发布（含 analysis）。健康状态是：播放期间三者都**不涨**；
    /// 用户在画线时 `dirty` 与 `publish` 同步涨、`analysis` 不涨。
    ///
    /// 若播放期间 `analysis` 与 `publish` 同步上涨而用户没碰任何东西，
    /// 那就是"内部路径每轮都在推进版本"—— 它会经版本闸变成周期性重渲染。
    pub(crate) fn log_revision_bumps(&self) {
        let triple = (
            self.revision_bumps_dirty.load(Ordering::Relaxed),
            self.revision_bumps_publish.load(Ordering::Relaxed),
            self.revision_bumps_analysis.load(Ordering::Relaxed),
        );
        let total = self.timeline_revision.load(Ordering::Acquire);
        let mut last = self.last_revision_report.lock_or_recover();
        if *last == Some(triple) {
            return;
        }
        *last = Some(triple);
        log::warn!(
            "[capture] revision: total={total} dirty={} publish={} analysis={}",
            triple.0,
            triple.1,
            triple.2,
        );
    }

    /// 时间线是否已经加载过（Capture 的渲染要等这一份就绪才用得上用户曲线）。
    pub(crate) fn is_loaded(&self) -> bool {
        self.loaded.lock_or_recover().initialized
    }

    /// 已发布片段数；健康探活/状态栏用，不取时间线锁。
    pub(crate) fn clip_count(&self) -> u64 {
        self.clip_count.load(Ordering::Acquire)
    }

    /// 请求"下一轮 tick 重新加载时间线"。
    ///
    /// 由视图层的 `capture_*` 命令在录制结束 / 切换 take / 清空之后调用。加载要读
    /// 捕获存储并物化分析副本（文件 I/O），不能在那条 UI 线程上做。
    pub(crate) fn wake_for_source(&self) {
        let mut next = self.initial_retry_at.lock_or_recover();
        let due = Instant::now() + Duration::from_millis(20);
        *next = Some(next.map_or(due, |previous| previous.min(due)));
        let _ = self.queue.try_send(Job::Wake);
    }

    /// 有界32任务FIFO；关view取消回信，真实组件入口撤销则拒绝排队请求执行。
    ///
    /// 【为什么慢命令不在这条 FIFO 上】它跑几十秒，而这条队列是**单线程**消费的：
    /// 排一条进去，后面每一次编辑、每一次轮询、以及宿主保存的 flush 全部到期
    /// （用户看到的就是一串 `editor request N expired without a reply`）。慢命令改投
    /// [`crate::editor::slow_lane`]，回执仍经 `UiSink`，与本函数末尾那条路径完全同构。
    pub fn enqueue(&self, request: UiRequest) -> Result<(), String> {
        if self.closed.load(Ordering::Acquire) {
            return Err(crate::editor::errors::FX_PROCESSOR_CLOSED.error());
        }
        // 【为什么 Capture 允许没有文档】ARA 形态下 route 租约回答的是"这个视图属于
        // **这份文档**吗"（`EditorLink::authorize` 最后比的正是文档身份）。Capture
        // 没有文档，视图的归属由 `EditorLink` 自己的 owner 决定 —— 那条校验在
        // `webview` 建链时已经做过一次，这里不必（也无法）再比文档。
        let document = self.document();
        let lease = match (document.as_ref(), request.link.as_ref()) {
            (Some(document), Some(link)) => Some(link.authorize(document)?),
            _ => None,
        };
        if request.sink.view_id.is_empty()
            || (request.link.is_some() && request.sink.closed.load(Ordering::Acquire))
        {
            return Err(crate::editor::errors::VIEW_CLOSED_OR_UNKNOWN.error());
        }
        let mut views = self.views.lock_or_recover();
        if self.closed.load(Ordering::Acquire) {
            return Err("editor session closed".into());
        }
        if request.link.is_some()
            && views
                .get(&request.sink.view_id)
                .is_some_and(|view| !Arc::ptr_eq(&view.sink.closed, &request.sink.closed))
        {
            return Err(crate::editor::errors::VIEW_IDENTITY_MISMATCH.error());
        }
        let sink = request.sink.clone();
        let route = request.link.clone().zip(lease);
        // 播放观察不排到神经合成后面。这里只读原子缓存，不执行actor命令/host API/IO。
        // 原始view身份及同文档route授权仍与普通队列入口一致。
        if request.command == "get_playback_state" {
            if document
                .as_ref()
                .is_some_and(|document| !document.is_alive())
            {
                return Err(crate::editor::errors::DOCUMENT_CLOSED.error());
            }
            let value = self.playback_state();
            if let (Some(document), Some(link)) = (document.as_ref(), request.link.as_ref()) {
                if Some(link.authorize(document)?) != lease {
                    return Err("editor route changed".into());
                }
            }
            views.insert(
                sink.view_id.clone(),
                RegisteredView {
                    sink: sink.clone(),
                    route,
                },
            );
            sink.response(
                json!({"version":1,"viewId":sink.view_id,"id":request.id,"ok":true,"value":value}),
            );
            return Ok(());
        }
        // 慢车道：长任务不进 actor 队列（判据只有一处来源：`commands::lane`）。
        // 上面那些校验（租约、view 身份、closed）已经全部做完 —— 分流发生在它们**之后**，
        // 不绕过任何安全判据。
        if crate::editor::commands::is_slow(&request.command) {
            if request.command == "export_pitch_to_midi" {
                // 导出要读完整时间线并可能触发 FCPE/GAME。快照只能在 actor 上冻结，
                // 计算与写文件必须在慢车道，否则会堵住所有编辑与轮询。
                self.queue
                    .try_send(Job::EnqueuePitchMidiExport(request, lease))
                    .map_err(|error| format!("editor queue unavailable: {error}"))?;
            } else if request.command == "analyze_clip_syllables" {
                // 冻结时间线必须发生在 actor 上。这里先排一次内部请求，
                // 真正派发慢任务在 actor 的 EnqueueSyllableAnalysis 分支里完成。
                self.queue
                    .try_send(Job::EnqueueSyllableAnalysis(request, lease))
                    .map_err(|error| format!("editor queue unavailable: {error}"))?;
            } else {
                let command = request.command.clone();
                let args = request.args.clone();
                crate::editor::slow_lane::submit(crate::editor::slow_lane::SlowTask::reply(
                    request.id,
                    request.command,
                    sink.clone(),
                    Box::new(move || {
                        crate::editor::commands::dispatch_slow(&command, &args).unwrap_or_else(
                            || Err("command is not dispatchable on the slow lane".into()),
                        )
                    }),
                ))?;
            }
            // 与普通命令一样登记 view：`emit_state` 等事件仍要能到这个视图。
            views.insert(sink.view_id.clone(), RegisteredView { sink, route });
            return Ok(());
        }
        let mutates = crate::editor::commands::mutates_audio(&request.command);
        // 与worker的检查共用views锁；只有成功入队才登记view和推进合并票据。
        self.queue
            .try_send(Job::Request(request, lease))
            .map_err(|e| format!("editor queue unavailable: {e}"))?;
        views.insert(sink.view_id.clone(), RegisteredView { sink, route });
        if mutates {
            self.submitted.fetch_add(1, Ordering::AcqRel);
            self.cancel_render();
        }
        Ok(())
    }

    /// getState的非实时屏障：先排完已收到的尾块，不需要等音频快照才持久化曲线。
    ///
    /// 【为什么超时返回 `Err` 而不是静默 `Ok`】"flush 成功"是调用方的**前置条件**：
    /// `encode_state` 依赖已排队的编辑都已落进 timeline，撤销/恢复的测试也依赖这一点。
    /// 把超时吞掉会让调用方在**未排空**的状态上继续工作 —— 那比一次可诊断的失败糟得多。
    /// 上限从 30 s 收到 10 s：仍足以排空正常积压，又不会在异常情况下把宿主 UI 线程
    /// 卡到用户以为程序死了。
    /// 无参 flush（默认 10 s 预算）。
    ///
    /// 【为什么带 `#[cfg(test)]`】生产路径一律显式给预算（宿主保存线程、撤销收尾各有
    /// 各的上限），因此这个"取默认值"的薄包装只被测试用到。留在 lib 里会让
    /// `dead_code` 一直报它 —— 那是**测试支持代码**，不是产品 API。
    #[cfg(test)]
    pub fn flush(&self) -> Result<(), String> {
        self.flush_with_budget(Duration::from_secs(10))
    }

    /// 有预算的 flush：**不阻塞宿主保存线程**。
    ///
    /// 【为什么用 `try_send`】队列是有界 32 的同步通道；`send` 在队列满时会阻塞，
    /// 而调用点是宿主的保存线程。保存预算内排不进去就应该立即返回"没排空"，
    /// 让调用方用最后一份已提交状态继续，而不是把宿主 UI 冻住。
    pub(crate) fn flush_with_budget(&self, budget: Duration) -> Result<(), String> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        let (sender, receiver) = mpsc::channel();
        match self.queue.try_send(Job::Barrier(sender)) {
            Ok(()) => receiver
                .recv_timeout(budget)
                .map_err(|e| format!("editor flush: {e}")),
            Err(mpsc::TrySendError::Full(_)) => Err("editor queue busy".into()),
            Err(mpsc::TrySendError::Disconnected(_)) => Err("editor queue closed".into()),
        }
    }

    /// 在组件stop返回前撤销其回信/订阅；排队任务仍会独立核对原始route代次。
    pub(crate) fn revoke_closed_views(&self) {
        let document = self.document();
        self.views.lock_or_recover().retain(|_, view| {
            let valid = view.route_is_live(document.as_ref());
            if !valid {
                view.retire();
            }
            valid
        });
    }

    pub fn close(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let mut views = self.views.lock_or_recover();
            for view in views.values() {
                view.sink.closed.store(true, Ordering::Release);
            }
            views.clear();
        }
        self.analysis_cancel.store(true, Ordering::Release);
        self.source_files.cancel();
        self.fail_pending_syllable_analyses(&crate::editor::errors::DOCUMENT_CLOSED.error());
        self.cancel_render();
        self.submitted.fetch_add(1, Ordering::AcqRel);
        let _ = self.queue.send(Job::Close);
        let worker = self.worker.lock_or_recover().take();
        if let Some(worker) = worker {
            if worker.thread().id() != std::thread::current().id() {
                let _ = worker.join();
            }
        }
        let render = self.render_task.lock_or_recover().take();
        if let Some(render) = render {
            render.cancel.store(true, Ordering::Release);
            if render.worker.thread().id() != std::thread::current().id() {
                let _ = render.worker.join();
            }
        }
        // 【关会话也要收口】"这一轮还活着吗"的判据是 `render_started`，而它与
        // `render_task` 必须**同时**成立。任务已在这里被取走并 join，留下一个陈旧的
        // 开始时刻会让任何还在读快照的人（关窗过程中那 250 ms 轮询仍可能在跑）看到
        // 一个永远亮着的"渲染中"。
        self.note_render_finished();
        for worker in self.analysis_workers.lock_or_recover().drain(..) {
            let _ = worker.join();
        }
        // 旧view可继续持有已关闭actor的Arc；join之后释放分析投影/历史/波形缓存。
        *self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = Default::default();
        *self.history.lock_or_recover() = Default::default();
        self.note_edit_origin(crate::editor::session::EditOrigin::Host);
        *self.loaded.lock_or_recover() = Default::default();
        self.peaks.lock_or_recover().clear();
        // MIDI 剪贴板此前只增不减、连 close 都不清 —— 每次"读 MIDI 剪贴板"都往
        // 队列尾部追加一份字节，长会话里就是一条无界增长。
        self.clipboard_midi.lock_or_recover().clear();
        // 宿主轨道快照随会话一起作废：文档关闭会先清空 `ui_tracks`，而这份快照是它的
        // 副本 —— 不清的话，关闭之后仍会有人从这里读到已经不存在的轨道。
        *self.host_tracks.lock_or_recover() = Arc::new(Default::default());
        // The session is no longer a live target: drop it from the Hub lease.
        crate::mcp::hub::notify_targets_changed();
    }

    fn run(weak: Weak<Self>, receiver: mpsc::Receiver<Job>) {
        let mut deadline: Option<Instant> = None;
        // 自动渲染的**重试预算**状态（见 `RENDER_RETRY_BUDGET`）。`submitted` 是"用户
        // 做了新操作"的权威信号（`enqueue` 对 `mutates_audio` 命令自增它），因此用它
        // 做清零键：上限只挡住"没人操作时的空转"，不挡住正常重试。
        let retry_submitted = weak
            .upgrade()
            .map(|session| session.submitted.load(Ordering::Acquire))
            .unwrap_or(0);
        let mut retry = RetryState::new(retry_submitted);
        // The request sequence acknowledged by the render currently in flight
        // (or most recently completed). Kept by the actor so a request that
        // arrives mid-render is not mistaken for the one already being served.
        let mut acked_request_seq = 0_u64;
        loop {
            if let Some(session) = weak.upgrade() {
                if session.closed.load(Ordering::Acquire) {
                    break;
                }
                let submitted_now = session.submitted.load(Ordering::Acquire);
                if submitted_now != retry.submitted {
                    retry.submitted = submitted_now;
                    retry.rearm();
                }
                session.refresh_host();
                // 【渲染片的宣告口】见 `announce_visible_render`：渲染入口只建任务、
                // 不宣告；活过门槛的那一轮由这里补一条 `active:true`。放在循环顶部，
                // 于是"任务开始"与"宣告"之间最多隔一个空转周期（≤100 ms）。
                session.announce_visible_render();
                // 【旁通读数的心跳】三个采样点里有两个只覆盖**可见**实例（视图定时器要开
                // 窗口、模型收口要宿主改模型），而 REAPER 的播放实例两样都没有。用户按下
                // 旁通之后它的缓存可以一直停在"上一次采样时的 active"，而渲染门正是拿它
                // 做的判据 —— 用户看到的就是"旁通了还在渲染"。这里由会话 actor 补一条与
                // 窗口无关的节奏（一轮只采一个，见方法的说明）。
                if let Some(document) = session.document() {
                    document.service_host_bypass_samples();
                }
                // 【为什么补给线与自动 promote 挂在会话 actor 上】它是**周期性**维护，
                // 且必须在音频线程取用备用缓冲之前完成。此前它挂在 WebView 的 20ms
                // 定时器上 —— 于是关掉插件窗口就断录（2 粒 × 8 秒 = 24 秒后 `NoSpare`）。
                // actor 由会话创建，与窗口开没开无关；它空闲时 100ms 一轮（见循环末尾的
                // `recv_timeout`），相对 8 秒一粒的备用缓冲有两个数量级的余量。
                //
                // 【为什么还要在这里 promote】捕获会**自己**停下（到上限、备用缓冲用尽、
                // 采样率变化），而那些时刻没有任何用户动作。没有这一条，已经录好的段会
                // 一直留在捕获里：界面显示"尚未录制"、素材却在内存里，而下一次
                // `start()` 会把它们覆盖掉 —— "到点自动停"于是变成"到点丢掉"。
                if let Some(owner) = session.capture_owner() {
                    owner.capture().service();
                    // 【预览收尾】setProcessing(false) 只挂起；宿主真的不再送块时，
                    // 由这个非音频心跳在 2 秒后 promote 并释放 cursor（音频线程不读墙钟）。
                    owner.tick_preview_quiet();
                    // 【为什么原始磁带也要在这里补】它此前只在**用户动作**上发布
                    // （`capture_stop` / 清空 / 删 take 都走 `request_capture_reload`）。
                    // 而 take 还有第二条来源：宿主重开工程时从组件 state 的清单恢复
                    // （`restore_manifest`）。那种会话里没有任何用户动作，原始磁带就
                    // 一份都没有 —— 于是输出仲裁落到"透传宿主原声"：用户播放时听到的
                    // 永远是直通，而素材明明在时间轴上（用户报障）。挂在 actor 心跳上
                    // 之后，"有素材就有声音兜底"不再取决于谁碰过按钮。
                    // 幂等：素材代次没变时它只做一次原子比较。
                    owner.sync_raw_tape();
                    // 一次性诊断：宿主给了位置却从来没给过输入（见该方法的说明）。
                    owner.capture().report_missing_input_once();
                    // 宿主链接的回写监视。与补缓冲同一个理由挂在会话 actor 上：
                    // actor 由**会话**创建，与"插件窗口开没开"无关（见 `render::link::poll`）。
                    crate::render::link::poll(&owner);
                    // 【为什么这里补一次调度】音频线程发现"有素材但处理结果不是当前代次"
                    // 时只置一个原子（`ExtensionOwner::capture_stage` 的 `render_wanted`）。
                    // 真正的合成仍由本 actor 的渲染任务执行 —— 它自带在途检查、取消与
                    // 重试预算。此前合成只由用户动作触发，一次票据事故就能让它无限期
                    // 停摆，而界面照样显示素材已就绪（用户报障："永远是直通"）。
                    if owner.take_render_wanted()
                        && !session.render_requested.load(Ordering::Acquire)
                    {
                        session.request_render();
                        deadline = Some(Instant::now());
                    }
                    // 【为什么这里没有"窗口补排"】窗口渲染（`RenderInput.window`）是
                    // **ARA 文档路径**的能力（`document.rs::plan_render_window`）；
                    // Capture 的渲染输入恒为整段（`capture_render_input` 固定
                    // `window: None`），输出与播放头无关 —— 播放头位置永远不构成
                    // 重渲染的理由。这里曾有一个从窗口渲染搬来的补排信号，它把
                    // "播放头在覆盖区间之外/末端四分之一"当成要补排：工程 0 点 +
                    // take 在 33 s（ACID Pro 实测）时每个 tick 都为真 ⇒ 每 100 ms
                    // 一轮空渲染 ⇒ 状态栏常亮闪"渲染中"。过期信号的正确归宿是
                    // 删除，而不是补条件 —— 素材过期由音频线程的 `render_wanted`
                    // 闩锁与版本闸负责（上面那条 + `capture_prepare_job_inner`）。
                    // 一次性诊断：素材在、结果不在，就把这件事写进日志（按代次去重）。
                    owner.report_pending_synthesis_once();
                    // 起播窗口的块级 trace：只在音频线程标记了可疑窗口时落一次。
                    // 一次即可回答“0.7 s 是一个大块还是很多 kPlaying=0 的小块”。
                    if owner.take_trace_wanted() {
                        log::info!(
                            "[capture] suspicious start-window block trace {}",
                            owner.block_diagnostics_json(64)
                        );
                    }
                    // 【为什么这些读数挂在这里】`[capture] pass` / `[capture] clock` /
                    // `[capture] ctx` 此前只由 `ExtensionOwner::prepare()` 驱动，而
                    // VST3 宿主**在播放期间根本不会调 prepare()** —— 40 分钟的现场日志里
                    // 这三行一行都没有，于是每一轮排查都只能靠"用户再听一遍"。
                    //
                    // 会话 actor 是唯一"与窗口开没开无关、又不在音频线程上"的周期点：
                    // 它在录制结束时就存在（`arm_capture_rendering` 建它），并且每轮
                    // 都会跑。音频线程只写原子，格式化留在这里。
                    owner.log_click_report();
                    owner.log_capture_context();
                    owner.log_capture_report();
                    // 播放升起打断冻结预览的 `run end` 由音频线程存进待发槽位
                    // （`ProcessingPass::end_run` 不在 RT 线程上 format!）；这里是非
                    // 实时侧的定期读者，整行在这里补打。
                    if let Some(line) = owner.take_pending_run_end_log() {
                        log::info!("{line}");
                    }
                    owner.log_buffer_audit();
                    // 【B4】版本推进的归因。上面几行回答"输出了什么"，这一行回答
                    // "谁让它重算的" —— 后者此前只能靠猜。
                    session.log_revision_bumps();
                }
                // Capture：录制结束 / 切换 take / 清空由视图层置位（那里是 UI 线程，
                // 不能做文件 I/O）。加载在这里消费。
                if session.reload_requested.swap(false, Ordering::AcqRel) {
                    if let Err(error) = session.ensure_loaded(true) {
                        *session.error.lock_or_recover() = Some(error);
                    }
                    session.emit_state();
                }
                if let Some(render) = session.render_task.lock_or_recover().as_ref() {
                    if render.ticket != session.submitted.load(Ordering::Acquire)
                        || render.generation != session.generation.load(Ordering::Acquire)
                        || session.host_write_pending()
                    {
                        render.cancel.store(true, Ordering::Release);
                    }
                }
                if let Some((generation, ticket, cancelled, result)) = session.complete_render() {
                    // 【完成事件不再携带进度】它此前在成功时带 `progress: 1.0`，而
                    // 前端在 `active:false` 时先清高水位、随后又把这个 1.0 写回总线 ⇒
                    // 状态片在作业结束之后还亮着"100%"，直到下一次 250 ms 快照才熄。
                    // 作业结束就是"没有进度"，如实报 `null`。
                    session.emit(
                        "playback_rendering_state",
                        json!({"active":false,"progress":None::<f64>,"target":"background"}),
                    );
                    let current = !cancelled
                        && ticket == session.submitted.load(Ordering::Acquire)
                        && generation == session.generation.load(Ordering::Acquire);
                    if current {
                        match result {
                            Ok(ApplyOutcome::Published) => {
                                session.applied.store(generation, Ordering::Release);
                                // A newer request may have arrived while this render
                                // was running. Only acknowledge the request we served;
                                // leaving `render_requested` set makes the actor schedule
                                // one follow-up render for the newer request.
                                if session.render_request_seq.load(Ordering::Acquire)
                                    == acked_request_seq
                                {
                                    session.render_requested.store(false, Ordering::Release);
                                }
                                session.clear_render_error();
                                retry.rearm();
                            }
                            Ok(ApplyOutcome::Silent) => {
                                /*
                                 * 时间线上没有音频内容（只有 MIDI）。
                                 *
                                 * 【为什么写 applied】这一代确实处理完了：再重试也只会
                                 * 得到同一个静音结论，而"不写 applied"会让每一轮都重新提交
                                 * 一次渲染作业，白烧 CPU。
                                 *
                                 * 【为什么清错误】用户可能刚从"有音频"改成"只剩 MIDI"，
                                 * 上一次的 NoRenderableClip 红字必须跟着消失 —— 现在没有
                                 * 音频是**正确**的。
                                 */
                                session.applied.store(generation, Ordering::Release);
                                if session.render_request_seq.load(Ordering::Acquire)
                                    == acked_request_seq
                                {
                                    session.render_requested.store(false, Ordering::Release);
                                }
                                session.clear_render_error();
                                retry.rearm();
                            }
                            Ok(ApplyOutcome::Nothing { report }) => {
                                // 【不写 `applied`】宿主这一瞬发布的是一份空模型（拖动 clip 时
                                // 每几百毫秒一次）。写下去就等于"这一代处理完了"，而真正的内容
                                // 还没到 —— 下一轮重试才是把它接住的那只手。
                                if let Some(streak) = report {
                                    // 连续为空跨过预算（10 s）：这一次值得说给用户听。
                                    // 短句可行动，长句留给日志与 tooltip。
                                    session.note_render_error(
                                        RenderErrorCode::NoRenderableClip,
                                        "No audio reached the renderer for 10 s; the host is publishing an empty timeline",
                                        format!(
                                            "no renderable clip reached the renderer for {} ms ({} empty rounds); the host published an empty model",
                                            streak.elapsed_ms, streak.rounds
                                        ),
                                    );
                                }
                                // 【空轮按退避重试，不是 150 ms 死循环】见
                                // `DocumentSession::empty_round_retry`：宿主拖动 clip 的
                                // 那几秒里每几百毫秒一次空模型，固定 150 ms 等于每秒起
                                // 七个线程、克隆七份工作区，而每一轮都什么也发布不出来。
                                deadline = Some(Instant::now() + session.empty_round_retry());
                            }
                            Err(error) => {
                                let RenderAction::Retry(delay) = retry.classify(&session, error);
                                deadline = Some(Instant::now() + delay);
                            }
                        }
                    } else {
                        deadline = Some(Instant::now() + Duration::from_millis(150));
                    }
                    session.emit_state();
                }
                if session.refresh_analysis() {
                    // 分析有新进展 ⇒ 之前失败的前提可能已消失，重新武装重试。
                    retry.rearm();
                    deadline = Some(Instant::now() + Duration::from_millis(150));
                }
                // 「自动写入 Take 音高」的服务点：音高编辑的落点在上面那条命令分支里，
                // 此刻时间线是稳定的（见该方法的说明）。
                session.service_auto_pitch_write();
                let newer_request =
                    session.render_request_seq.load(Ordering::Acquire) != acked_request_seq;
                if deadline.is_none()
                    && (session.render_requested.load(Ordering::Acquire) || newer_request)
                    // A render already in flight owns the current request. While it
                    // runs, only a newer sequenced request deserves a deadline;
                    // otherwise the polling deadline outlives the render and starts
                    // an unrequested duplicate render after completion.
                    && (newer_request || session.render_task.lock_or_recover().is_none())
                    // 【为什么终态错误才停自动渲染】此前只要 `error` 非空就停 —— 而
                    // `Conflict: workspace scope or curves changed` 这类"宿主状态在我们
                    // 脚下变了一次"的**暂时**冲突也会被写成 error ⇒ 自动渲染永久停摆，
                    // 用户必须手动刷新。终态（panic 毒化 / 文档关闭 / 租约撤销）仍然停：
                    // 那些重放只会重复失败。
                    && session
                        .error
                        .lock_or_recover()
                        .as_deref()
                        .is_none_or(|error| crate::editor::classify_error(error) != "terminal")
                {
                    deadline = Some(Instant::now() + Duration::from_millis(150));
                }
                // 到期应用先于下一条只读轮询；持续get_playback_state不能令合成饥饿。
                if deadline.is_some_and(|d| d <= Instant::now()) {
                    let ticket = session.submitted.load(Ordering::Acquire);
                    if session.render_task.lock_or_recover().is_some()
                        || session
                            .document()
                            .is_some_and(|doc| doc.host_undo.pending.load(Ordering::Acquire))
                    {
                        deadline = Some(Instant::now() + Duration::from_millis(50));
                    } else if session.processed.load(Ordering::Acquire) < ticket {
                        // 【为什么是 `<` 而不是 `!=`】`submitted` 在 `try_send` **之后**自增，
                        // 而 worker 可能在自增前就取走并处理了该请求（`processed` 先涨）。
                        // 用 `!=` 时这个瞬时反超会被读成"还有待处理"，于是每 1ms 重试一次；
                        // 稳态下就是渲染请求风暴（或反之饿死）。语义只有"队列里还有未处理的
                        // 变更"—— 那就是 `processed < submitted`。
                        deadline = Some(Instant::now() + Duration::from_millis(1));
                    } else {
                        deadline = None;
                        let request_seq = session.render_request_seq.load(Ordering::Acquire);
                        if let Err(error) = session.start_render(ticket) {
                            session.emit("playback_rendering_state",json!({"active":false,"progress":None::<f64>,"target":"background"}));
                            let RenderAction::Retry(delay) = retry.classify(&session, error);
                            deadline = Some(Instant::now() + delay);
                            session.emit_state();
                        } else {
                            acked_request_seq = request_seq;
                        }
                    }
                }
            } else {
                break;
            }
            let mut wait = deadline
                .map(|d| d.saturating_duration_since(Instant::now()))
                .unwrap_or(Duration::from_millis(100));
            // 「自动写入 Take 音高」的到期时刻也要决定这一轮睡多久：命令处理完之后循环的
            // deadline 可能是几秒后的渲染重试，不夹住就会把自动写入拖到那之后。
            // 下限 10 ms：到期时刻已过时只是让下一轮立刻重算，不是忙等。
            if let Some(hint) = weak.upgrade().and_then(|s| s.auto_pitch_write_wait()) {
                wait = wait.min(hint.max(Duration::from_millis(10)));
            }
            match receiver.recv_timeout(wait) {
                Ok(Job::Close) => break,
                Ok(Job::Barrier(sender)) => {
                    let _ = sender.send(());
                }
                // 一次重载是"用户确实做了个动作"，因此把重试预算也重新武装：
                // 否则此前失败过的合成会因预算耗尽而拒绝这一次的新请求。
                Ok(Job::Wake) => retry.rearm(),
                Ok(Job::SyllableAnalysisBatch(completion)) => {
                    let Some(session) = weak.upgrade() else {
                        break;
                    };
                    let completion = *completion;
                    session.commit_syllable_analysis_batch(
                        completion.id,
                        &completion.sink,
                        completion.batched,
                        completion.slots,
                        completion.results.into_iter(),
                    );
                    session.emit_state();
                }
                Ok(Job::EnqueueSyllableAnalysis(request, lease)) => {
                    let Some(session) = weak.upgrade() else {
                        break;
                    };
                    if session.closed.load(Ordering::Acquire) {
                        break;
                    }
                    let response = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if let Some(link) = &request.link {
                            if let Some(document) = session.document() {
                                if Some(link.authorize(&document)?) != lease {
                                    return Err(
                                        crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                    );
                                }
                            } else if lease.is_some() {
                                return Err(
                                    crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                );
                            }
                            let views = session.views.lock_or_recover();
                            match views.get(&request.sink.view_id) {
                                Some(view)
                                    if !Arc::ptr_eq(&view.sink.closed, &request.sink.closed) =>
                                {
                                    return Err("editor view identity mismatch".into());
                                }
                                None if !request.sink.closed.load(Ordering::Acquire) => {
                                    return Err("editor view closed or unknown".into());
                                }
                                _ => {}
                            }
                        }
                        let batched = request.args.get("clipIds").is_some();
                        let clip_ids: Vec<String> = match request.args.get("clipIds") {
                            Some(Value::Array(items)) => items
                                .iter()
                                .filter_map(Value::as_str)
                                .map(str::to_owned)
                                .collect(),
                            _ => vec![request
                                .args
                                .get("clipId")
                                .and_then(Value::as_str)
                                .ok_or("clipId missing")?
                                .to_owned()],
                        };
                        if clip_ids.is_empty() || clip_ids.len() > 512 {
                            return Err("clipIds must contain 1..=512 ids".into());
                        }
                        let slots = session.begin_syllable_analysis_batch(
                            &clip_ids,
                            request.id,
                            &request.sink,
                        )?;
                        let requests = slots
                            .iter()
                            .filter_map(|slot| match slot {
                                super::SyllableBatchSlot::Request(request) => {
                                    Some(request.as_ref().clone())
                                }
                                _ => None,
                            })
                            .collect::<Vec<_>>();
                        let request_count = requests.len();
                        let total_slots = slots.len();
                        let commit_id = request.id;
                        let commit_sink = request.sink.clone();
                        let commit_session = Arc::downgrade(&session);
                        if requests.is_empty() {
                            // Every clip was already current (or already running):
                            // answer without occupying the slow lane.
                            session.commit_syllable_analysis_batch(
                                commit_id,
                                &commit_sink,
                                batched,
                                slots,
                                Vec::new().into_iter(),
                            );
                            return Ok(());
                        }
                        crate::editor::slow_lane::submit(
                            crate::editor::slow_lane::SlowTask::commit(
                                commit_id,
                                "analyze_clip_syllables".into(),
                                Box::new(move || {
                                    let results = crate::editor::commands::analyze_syllables_batch(
                                        requests,
                                        total_slots,
                                    )
                                    .into_iter()
                                    .map(|(_, result)| result)
                                    .collect::<Vec<_>>();
                                    Ok(json!({"results": results}))
                                }),
                                Box::new(move |result| {
                                    if let Some(session) = commit_session.upgrade() {
                                        let results = match result {
                                            Ok(value) => value["results"]
                                                .as_array()
                                                .map(|items| {
                                                    items
                                                        .iter()
                                                        .cloned()
                                                        .map(Ok)
                                                        .collect::<Vec<_>>()
                                                })
                                                .unwrap_or_default(),
                                            Err(error) => vec![Err(error)],
                                        };
                                        let mut results = results.into_iter();
                                        let mut completed = Vec::with_capacity(request_count);
                                        for result in results.by_ref().take(request_count) {
                                            completed.push(result);
                                        }
                                        while completed.len() < request_count {
                                            completed.push(Err("analysis_cancelled".into()));
                                        }
                                        // 计算线程绝不碰会话状态：把整批交回 actor，
                                        // 由 actor 统一过身份闸、写 Take、发视图与回执。
                                        let _ = session.queue.send(Job::SyllableAnalysisBatch(
                                            Box::new(super::SyllableAnalysisBatchCompletion {
                                                id: commit_id,
                                                sink: commit_sink,
                                                batched,
                                                slots,
                                                results: completed,
                                            }),
                                        ));
                                    }
                                }),
                            ),
                        )
                    }))
                    .unwrap_or_else(|_| Err("syllable analysis dispatch panicked".into()));
                    if let Err(error) = response {
                        // 派发失败发生在分析登记之后：必须释放 in-flight 表，
                        // 否则后续重试永远命中同一键、拿不到新请求。
                        let keys = session
                            .syllable_flights
                            .lock_or_recover()
                            .iter()
                            .filter(|(_, flight)| {
                                flight.waiters.iter().any(|waiter| {
                                    waiter.id == request.id
                                        && waiter.sink.view_id == request.sink.view_id
                                })
                            })
                            .map(|(key, _)| key.clone())
                            .collect::<Vec<_>>();
                        for key in keys {
                            session.syllable_flights.lock_or_recover().remove(&key);
                        }
                        let response = json!({
                            "version":1,
                            "viewId":request.sink.view_id,
                            "id":request.id,
                            "ok":false,
                            "errorKind":crate::editor::classify_error(&error),
                            "errorCode":crate::editor::errors::terminal_error_code(&error),
                            "error":error,
                        });
                        request.sink.response(response);
                    }
                }
                Ok(Job::EnqueuePitchMidiExport(request, lease)) => {
                    let Some(session) = weak.upgrade() else {
                        break;
                    };
                    if session.closed.load(Ordering::Acquire) {
                        break;
                    }
                    let response = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if let Some(link) = &request.link {
                            if let Some(document) = session.document() {
                                if Some(link.authorize(&document)?) != lease {
                                    return Err(
                                        crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                    );
                                }
                            } else if lease.is_some() {
                                return Err(
                                    crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                );
                            }
                            let views = session.views.lock_or_recover();
                            match views.get(&request.sink.view_id) {
                                Some(view)
                                    if !Arc::ptr_eq(&view.sink.closed, &request.sink.closed) =>
                                {
                                    return Err("editor view identity mismatch".into());
                                }
                                None if !request.sink.closed.load(Ordering::Acquire) => {
                                    return Err("editor view closed or unknown".into());
                                }
                                _ => {}
                            }
                        }
                        let export_request =
                            crate::editor::commands::pitch_midi_export_request_from_args(
                                &request.args,
                            )?;
                        // 只克隆 owned 时间线；会话锁与 &EditorSession 都不进慢车道闭包。
                        let timeline = session
                            .timeline
                            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                            .clone();
                        let sink = request.sink.clone();
                        crate::editor::slow_lane::submit(
                            crate::editor::slow_lane::SlowTask::reply(
                                request.id,
                                "export_pitch_to_midi".into(),
                                sink,
                                Box::new(move || {
                                    Ok(hifishifter_kernel::midi_export::export_pitch_to_midi(
                                        &timeline,
                                        export_request,
                                    ))
                                }),
                            ),
                        )?;
                        Ok(())
                    }))
                    .unwrap_or_else(|_| Err("pitch MIDI export dispatch panicked".into()));
                    if let Err(error) = response {
                        let response = json!({
                            "version":1,
                            "viewId":request.sink.view_id,
                            "id":request.id,
                            "ok":false,
                            "errorKind":crate::editor::classify_error(&error),
                            "errorCode":crate::editor::errors::terminal_error_code(&error),
                            "error":error,
                        });
                        request.sink.response(response);
                    }
                }
                Ok(Job::Request(request, lease)) => {
                    let Some(session) = weak.upgrade() else {
                        break;
                    };
                    if session.closed.load(Ordering::Acquire) {
                        break;
                    }
                    let before = session.generation.load(Ordering::Acquire);
                    let mutates = crate::editor::commands::mutates_audio(&request.command);
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if let Some(link) = &request.link {
                            // 【为什么 Capture 跳过租约复核】租约是"视图属于这份文档"的
                            // 凭据（`authorize` 比的是文档身份）；Capture 没有文档，
                            // 视图身份由下面的 view 表比对回答。
                            if let Some(document) = session.document() {
                                if Some(link.authorize(&document)?) != lease {
                                    return Err(
                                        crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                    );
                                }
                            } else if lease.is_some() {
                                return Err(
                                    crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                );
                            }
                            let views = session.views.lock_or_recover();
                            // view关闭仅取消回信；已入队尾笔仍持enqueue验证的身份与route代次。
                            // emit可能已移除closed view，但同名新view不能替代这次原始请求。
                            match views.get(&request.sink.view_id) {
                                Some(view)
                                    if !Arc::ptr_eq(&view.sink.closed, &request.sink.closed) =>
                                {
                                    return Err("editor view identity mismatch".into())
                                }
                                None if !request.sink.closed.load(Ordering::Acquire) => {
                                    return Err("editor view closed or unknown".into())
                                }
                                _ => {}
                            }
                        }
                        crate::editor::commands::dispatch(&session, &request.command, request.args)
                    }))
                    .unwrap_or_else(|_| Err("editor command panicked".into()));
                    if mutates {
                        session.processed.fetch_add(1, Ordering::AcqRel);
                    }
                    // 【为什么只读命令不排分析】`schedule_analysis` 要克隆整份时间线、
                    // 刷新源指纹、再走一遍 clip 候选判定 —— 而 250 ms 的状态轮询
                    // （`plugin_get_apply_state`）是只读命令，播放期间每个 poll 都会
                    // 撞上它：日志里就是那四行一组的 `schedule_clip_pitch_jobs` 周期
                    // （cache HIT → nothing to do），全是对同一份缓存的复读。
                    // 排分析的触发面没有变：真改了音频的命令照旧排；只读命令偶然
                    // 触发了重载（代次动了）也照旧排 —— 那正是需要重新看指纹的时刻。
                    if mutates || session.generation.load(Ordering::Acquire) != before {
                        session.schedule_analysis();
                    }
                    if session.generation.load(Ordering::Acquire) != before {
                        deadline = Some(Instant::now() + Duration::from_millis(150));
                    }
                    let response = match result {
                        Ok(value) => {
                            json!({"version":1,"viewId":request.sink.view_id,"id":request.id,"ok":true,"value":value})
                        }
                        Err(error) => {
                            // 【为什么每条失败都要落一行】这是 actor 上**所有**命令失败的
                            // 唯一出口，而它此前完全静默：前端只看到 `Invoke failed: …`，
                            // 插件侧没有任何原因。按命令名分桶限流（10 s 一行 + 被压掉的
                            // 条数），所以高频重试的命令不会刷屏，也不会消失。
                            //
                            // 【级别由"我方是否已处理"决定】见 `errors::is_caller_handled`：
                            // 前端有确定分支的那一类（波形降级、等待授权）不是故障，降到
                            // DEBUG —— 否则 WARN 里一半是"我们正常地告诉前端再试一次"。
                            let level = if crate::editor::errors::is_caller_handled(&error) {
                                log::Level::Debug
                            } else {
                                log::Level::Warn
                            };
                            hifishifter_kernel::log_limiter::emit_limited_key(
                                level,
                                &format!("cmd_failed:{}", request.command),
                                format_args!("[cmd] {} failed (actor): {error}", request.command),
                            );
                            // 与 `webview.rs` 的同一条协议：终态错误必须带 `errorKind`，
                            // 否则前端无法区分"稍后重试"与"会话已结束"。
                            json!({"version":1,"viewId":request.sink.view_id,"id":request.id,"ok":false,
                                "errorKind":crate::editor::classify_error(&error),
                                "errorCode":crate::editor::errors::terminal_error_code(&error),"error":error})
                        }
                    };
                    request.sink.response(response);
                    session.emit_state();
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // 【为什么在这里清扫】只有队列空闲时才删一个陈旧临时目录。一次只删
                    // 一个，命令队列在下一个 tick 就能被处理 —— 不再出现"重开工程时
                    // 同步删 838 MB，把 get_runtime_info 拖到 30 s 超时"。
                    //
                    // 【为什么测试里不跑】测试进程会扫描/删除真实用户目录，既慢又危险
                    // （删一个大的 WebView2 profile 会让测试退出卡住）。
                    #[cfg(not(test))]
                    crate::editor::temp_sweep::sweep_step();
                    // 回到顶部统一调度，不要求命令队列出现空闲间隙。
                }
            }
        }
    }

    /// 播放位置采样的节奏读数（诊断）。
    ///
    /// 【为什么在后端记】前端每次轮询都落到这条快速路径上，于是「两次采样之间隔了多久」
    /// 在这里是可测的，且与 UI 线程是否被占用**同源** —— 而那正是光标冻住的唯一成因。
    /// 放在前端记则要额外开一条 IPC，而这条通道本来就只写日志。
    ///
    /// 【为什么要打这一行】光标卡顿有三种成因：采样通道停摆、外推被夹住、纠偏策略有问题。
    /// 没有这个数，三者在日志里长得一模一样。
    /// 本会话的音频线程此刻有没有可服务的快照（见 `render_audible_stale`）。
    pub(super) fn has_serviceable_snapshot(&self) -> bool {
        if let Some(owner) = self.capture_owner() {
            return owner.has_serviceable_snapshot();
        }
        self.document().is_some_and(|document| {
            document
                .renderer_owners()
                .iter()
                .any(|owner| owner.has_serviceable_snapshot())
        })
    }

    pub(in crate::editor) fn state(&self) -> Value {
        let generation = self.generation.load(Ordering::Acquire);
        let applied = self.applied.load(Ordering::Acquire);
        let states = self
            .document()
            .map(|document| {
                document
                    .renderer_owners()
                    .into_iter()
                    .map(|owner| owner.preparation_state())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        // Host preparation is not the only host-side wait: `clear_renderers`
        // takes the model out of settled state until the host re-delivers it.
        // An already-published snapshot is stale during that window, so the
        // apply state must stay pending instead of reporting it as current.
        let host_pending = states.iter().any(|state| state.0)
            || self
                .document()
                .is_some_and(|document| !document.model_settled.load(Ordering::Acquire));
        let host_error = states.into_iter().find_map(|state| state.1);
        let analysis_pending = self.requires_analysis(
            &self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline),
        );
        // 【五个读数一次取齐】见 `RenderReadout`：进度只属于**当前作业**（没有票据 /
        // 票据过期 / `publishing` 阶段一律报 `null`），而"有没有任务"读的是**门槛
        // 之后**的那一份（见 `RENDER_VISIBLE_AFTER_MS`）—— 空轮不再占用状态栏。
        let readout = self.render_readout();
        let rendering = readout.visible;
        let render_ticket = readout.ticket;
        let render_progress = readout.progress;
        let stage = readout.stage;
        // 「你听到的是不是旧版本」：见 `RenderReadout::audible_stale`（有任务在跑，
        // **而且**音频线程此刻没有可服务的快照）。
        let audible_stale = readout.audible_stale();
        // 【为什么不是"有片段缺 source_path 就算在途"】`unavailable` 的三类成因都是终态
        // （folder 父轨 / 样本读取失败 / 超期未认领）。把它们也算作"进行中"会让应用状态
        // 永久停在 pending —— 用户对着一个永远转不完的转圈。口径交给文档侧的唯一判据
        // （`media_in_flight_items`，与 `decorate_host_media_locked` 同一套分类）。
        let inventory_pending = {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            self.document()
                .is_some_and(|document| document.media_in_flight_items(&timeline) > 0)
        };
        let pending = generation != applied
            || host_pending
            || inventory_pending
            || analysis_pending
            || rendering
            || self.render_requested.load(Ordering::Acquire);
        self.note_pending_components(
            pending,
            generation,
            applied,
            host_pending,
            inventory_pending,
            analysis_pending,
            rendering,
        );
        // 【状态栏只回答一个问题：你听到的是不是当前编辑】
        //
        // 旧实现把「内务工作」（素材物化 / 后台快照刷新）也算进 `pending`，前端于是把它
        // 显示成「正在自动应用…」—— 而用户此刻什么都没改。这句文案名不副实，而且它出现
        // 在**每次**播放开始，于是用户学会了忽略它；等到真的需要它的时候（编辑后长时间
        // 不生效）也就看不见了。
        //
        // 现在只有四个互斥读数，每一个都对应一个**用户能感知的后果**：
        //   * `preparing` —— 还没有任何可服务的输出（冷启动 / 素材尚未物化）；
        //   * `stale` —— 有输出，但它不是当前编辑（真正的"正在合成"）；
        //   * `awaiting-analysis` —— 在等音高分析，且该根真的会产出；
        //   * `current` —— 输出就是当前编辑（"已应用"，或干脆不显示）。
        let audible_state = if !self.has_serviceable_snapshot() {
            "preparing"
        } else if audible_stale {
            "stale"
        } else if analysis_pending {
            "awaiting-analysis"
        } else {
            "current"
        };
        // 【三层错误读数在这里合成一次】`self.error` 是终态（需要用户处置），
        // `render_error` 是"这一轮没落上"，`host_error` 是宿主自报的准备失败。
        // 码与长诊断只属于**渲染**那一条：另外两层的措辞本身就是给用户看的。
        let base_error = self.error.lock_or_recover().clone();
        let render_error = self.render_error.lock_or_recover().clone();
        let (error_code, error_detail) = if base_error.is_none() && render_error.is_some() {
            (
                json!(self.render_error_code.lock_or_recover().unwrap_or(0)),
                json!(self.render_error_detail.lock_or_recover().clone()),
            )
        } else {
            (Value::Null, Value::Null)
        };
        let error = base_error.or(render_error).or(host_error);
        json!({
            // 【为什么把形态放进状态快照】bootstrap 是**窗口创建那一刻**算的，而形态判定
            // 要等 `setActive` 之后 5 秒宽限期才落定 —— 于是窗口打开时读到的一律是
            // `ara_only`，前端按形态分流的地方（录制面板的自动浮出）拿不到真实答案。
            // 状态快照每 250ms 轮询一次，是现成的、不依赖时序的通道。
            "mode":if self.is_capture(){"capture"}else{"ara"},
            "generation":generation,"applied_generation":applied,"pending":pending,
            // 【为什么把"在等分析"单独报出来】它是**唯一会持续很久**的一步（几分钟素材的
            // 神经分析本来就慢），而它此前被 `pending` 一句话盖住 —— 用户无法区分
            // "卡住了"与"在正常跑"。前端据此把状态栏片分成"在分析 / 在合成 / 在应用"。
            "analysis_pending":analysis_pending,
            // `rendering_active` 是**派生状态**，前端据此点亮/熄灭"渲染中"片，而不是
            // 只靠 `playback_rendering_state` 事件流。事件用 `try_send`（队列满即丢），
            // 丢一个 `active:false` 就会让片永久亮着；快照每 250 ms 重读一次，自愈。
            "rendering_active":rendering,
            // 本次渲染的进度（0..1 或 null）。快照是权威通道：事件只做快速更新。
            // `0` 是**真读数**（"刚开始"），`null` 才是"没有进度可报"。
            "render_progress":render_progress,
            // 【进度属于哪一轮作业】前端据此把上一轮的高水位清零。它与事件里的
            // `pass` 是同一个数（作业票据），两条通道因此不会各说一套。
            "render_pass":render_ticket,
            // 作业阶段（`null` = 没有阶段可言）：preparing / synthesizing / publishing。
            "render_stage":stage,
            // 【宿主是否旁通了本 FX】三态字符串（active / bypassed / unknown）。
            // `bypassed` 时插件**故意**不渲染（宿主不会来取输出），状态栏据此说
            // "已旁通 · 不渲染"而不是"正在合成"—— 后者会让用户以为它卡住了。
            "host_bypass":self.document().map(|document| document.host_bypass().as_str()),
            // 状态栏的「渲染中」读这一个（见上面 `audible_stale` 的说明）。
            "render_audible_stale":audible_stale,
            // 【唯一驱动状态栏文案的字段】见上面 `audible_state` 的说明。
            // `pending` 仍然保留（诊断包与"卡住了"的判定要用），但**不再驱动任何文案**。
            "audible_state":audible_state,
            // 【"你的这次编辑有没有被采纳"】写回被拒 / 跳过 / 无基线 / 被保护 / 重放耗尽
            // 都在这一个读数里。§1.3 那 11 条回退路径里 9 条此前**连字符串都没有**，
            // 用户唯一能做的事是"再画一次试试"。它不驱动任何文案（那是 §3.6 的事），
            // 只让"没有被采纳"成为可查的事实。
            "edit_health":self.document().map(|document|document.edit_health_json())
                .unwrap_or(serde_json::Value::Null),
            "param_health":self.document().map(|document| {
                let authority = document.authority_snapshot();
                serde_json::json!({
                    "authorityRevision": authority.revision,
                    "roots": authority.roots.len(),
                    "runs": authority.run_count(),
                    "samples": authority.sample_count(),
                    "hash": authority.content_hash(),
                    "lastGeometry": document.last_geometry_report.lock_or_recover().as_ref().map(|report| serde_json::json!({
                        "affected": report.affected_runs,
                        "split": report.split_runs,
                        "cleared": report.cleared_runs,
                        "unknown": report.unknown,
                    })),
                })
            }).unwrap_or(serde_json::Value::Null),
            "host_version":self.host_version.load(Ordering::Acquire),
            // 【为什么要有这一位】`plugin_get_apply_state` 在没有缓存时答的是同形
            // 的 `busy` 载荷；前端据此把"还没算出来"当 transient，而不是红色错误。
            "busy":false,
            "error":error,
            // 【只增不改】短句的协议码与全量诊断。前端拿 `error` 显示单行，拿
            // `errorDetail` 做 tooltip / 报障附件 —— 状态栏主行永远只有一句可行动的话。
            "errorCode":error_code,
            "errorDetail":error_detail,
            "connected":!self.closed.load(Ordering::Acquire),
            "ready":self.loaded.lock_or_recover().initialized})
    }
}
