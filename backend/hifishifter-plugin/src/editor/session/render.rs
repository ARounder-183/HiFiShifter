//! `EditorSession` 的 **渲染域命令**：后台渲染的启动/取消/完成、重试预算与退避、
//! 工作区编辑提交（apply）、进度与错误读数。
//!
//! 【为什么单独一个文件】渲染是会话里最重的异步域（预算常量与退避策略见
//! `session.rs` 顶部的 `RENDER_RETRY_*`）。方法自 `session.rs` 的巨型 `impl`
//! 块机械搬家而来 —— 会话语义不动。

use super::*;

/// 状态栏要读的五个渲染读数（[`EditorSession::render_readout`] 的返回值）。
///
/// 【为什么是一个结构而不是五个 getter】这五个量必须来自**同一瞬**：分开读时，
/// "任务已结束"与"进度还是上一轮的"会各自被采到一次，拼出来的状态片会说
/// "渲染中 100%"。收成一个结构之后，读侧只可能拿到一份自洽的读数。
pub(super) struct RenderReadout {
    pub(super) visible: bool,
    pub(super) progress: Option<f64>,
    pub(super) stage: Option<&'static str>,
    pub(super) ticket: u64,
    /// 音频线程此刻有没有可服务的快照（`false` = 冷启动 / 素材尚未物化）。
    ///
    /// 【为什么带上它而不是只带 `audible_stale`】`audible_state` 的四档里有**两档**
    /// 由它决定（`preparing` 与 `stale`），而轮询快照必须现算 `audible_state`（见
    /// `apply_state`）—— 只给一个合成后的布尔，那边就只能猜或者再问一次。
    pub(super) serviceable: bool,
}

impl RenderReadout {
    /// 「你听到的是不是当前编辑」：有作业在跑，**而且**音频线程没有可服务的快照。
    ///
    /// 【为什么与 `visible` 分开】后者回答"后台在忙吗"，用户问的是"我听到的是不是
    /// 旧的"。一次刷新（旧快照仍可服务）在听感上什么都没发生 —— 把它显示成「渲染中」
    /// 就是本方案要消灭的那句噪音。
    pub(super) fn audible_stale(&self) -> bool {
        self.visible && !self.serviceable
    }
}

impl EditorSession {
    /// 把界面时间线还原成**音频权威**形态，供 Capture 渲染使用。
    ///
    /// 【为什么必须还原】界面上的 `source_path` 是本会话的私有分析副本路径（波形要从
    /// 磁盘读），而 `RenderInput.sources` 按**源 id** 索引 —— 不做这一步，渲染会因为
    /// "找不到素材"失败。参数曲线不受影响：它就是时间线本身。
    pub(crate) fn render_timeline(&self) -> Result<TimelineState, String> {
        self.native_timeline(
            self.timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clone(),
        )
    }

    /// 把"这次编辑还没被渲染"重新排上队（不推进任何票据）。
    ///
    /// 【为什么不是 [`Self::wake_for_source`]】那个只让 actor 立刻回去重试**加载**；
    /// 真正让渲染排上队的是 `render_requested`。两者缺一个就会有一半的情况不生效，
    /// 所以合并成一次调用 —— 分开写必然有人只写一个。
    ///
    /// 【谁需要它】宿主把本 FX 从"旁通"恢复成"活跃"时：旁通期间 `prepare_apply` 直接
    /// 返回（见那里的门），那段时间的编辑一次都没被渲染过。只让渲染输入失效不够 ——
    /// 失效只影响"下一次取音频"，而取音频由宿主驱动；用户解除旁通后若不再动任何东西，
    /// 就永远不会有新音频。
    pub(crate) fn rearm_render(&self) {
        self.request_render();
        self.rearm_requests.fetch_add(1, Ordering::AcqRel);
        let _ = self.queue.try_send(Job::Wake);
    }

    /// Mark that audio work is pending and advance its sequence first. The
    /// actor compares the sequence against the request it acknowledged so a
    /// request arriving mid-render is never cleared by that render's completion.
    pub(in crate::editor) fn request_render(&self) {
        self.render_request_seq.fetch_add(1, Ordering::AcqRel);
        self.render_requested.store(true, Ordering::Release);
    }

    /// `rearm_render` 的累计调用次数（诊断/回归读数）。
    ///
    /// 【为什么是计数而不是读 `render_requested`】那个标志是 actor 的**待办位**：渲染
    /// 一跑完就被清回 false，另一条线程上的观察者可能永远看不到它为真的一瞬。单调计数
    /// 让"有人请求过渲染"成为一个稳定的读数 —— 回归测试（`render::extension` 的清单
    /// 刷新用例）钉的就是它。
    #[cfg(any(test, feature = "test-support"))]
    // test-support 形态下本 lib 不编译 `#[cfg(test)]` 的用例模块，读数没有产品内调用方
    // —— 同 `host::reaper::geometry_tests` 的口径，压掉那个配置下的 dead_code。
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn rearm_requests(&self) -> u64 {
        self.rearm_requests.load(Ordering::Acquire)
    }

    /// 是否已有一笔渲染在排队（`render_requested` 的只读窗口）。
    ///
    /// 【为什么清单刷新需要问它】纯几何变化只推进 epoch；若**本来就有**一笔渲染在途/排队，
    /// 那次渲染的版本复核（`render_ticket_locked` 含 epoch）必然会看到新代次并按新输入
    /// 重算（不匹配时走 "automatic apply superseded" 立即重排）—— 再 rearm 一次是重复调度，
    /// 而且会在"宿主几何还没回读"的窗口里抢跑一次以旧几何为准的渲染。
    pub(crate) fn render_pending(&self) -> bool {
        self.render_requested.load(Ordering::Acquire)
    }

    pub(crate) fn request_reload(&self) {
        self.reload_requested.store(true, Ordering::Release);
        // 【为什么不再推进 `submitted`】`submitted` / `processed` 是"**用户编辑**"的账本：
        // `processed` 只在 `Job::Request` 到达且 `mutates_audio` 为真时兑付（:984），
        // 而重载既不产生 `Job::Request`、也不在 `mutates_audio` 里
        // （`commands.rs:11-31`）。推进它会让 `processed < submitted`（:912）恒真 ⇒
        // actor 每 1ms 空转一次、`start_render` 永远走不到 ⇒ 一次合成都排不出去 ⇒
        // 用户永远只听到直通（用户报障）。
        //
        // 重载的即时性改由一个**专用唤醒**保证：它只让 actor 立刻回到循环顶部，
        // 不占用任何票据。队列满时（有界 32）`try_send` 失败也没关系 ——
        // `reload_requested` 已经置位，actor 最迟在空闲的 100ms 轮询里消费它。
        let _ = self.queue.try_send(Job::Wake);
    }

    /// 新写入只设取消标记，不join或等待DSP，保证FIFO参数读写/flush始终可运行。
    pub(super) fn cancel_render(&self) {
        if let Some(render) = self.render_task.lock_or_recover().as_ref() {
            render.cancel.store(true, Ordering::Release);
        }
    }

    pub(super) fn complete_render(&self) -> Option<(u64, u64, bool, Result<ApplyOutcome, String>)> {
        let mut task = self.render_task.lock_or_recover();
        let current = task.as_ref()?;
        let result = match current.reply.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => Err("DSP worker disconnected".into()),
        };
        let current = task.take().unwrap();
        drop(task);
        // 【任务一离开容器就要收口读数】见 [`Self::render_visible`]：状态快照与
        // `state()` 读的是"这一轮还活着吗"，晚一步清就等于让一轮已经结束的作业
        // 继续占用状态栏（而下一轮往往在同一毫秒内就开始）。
        self.note_render_finished();
        // 【任务结束后必须回到"没有进度"】否则下一次渲染开始前，快照会带着上一轮
        // 的 100% 显示成"渲染中 100%"。
        //
        // 【顺序有意义】先把票据清零：仍在跑的进度回调看到"票据不是当前作业"就停手，
        // 于是不会有谁在这之后把 1.0 写回来（那正是"一直 100%"的第二个来源）。
        self.render_ticket.store(0, Ordering::Release);
        self.render_progress_ticket.store(0, Ordering::Release);
        self.render_progress_tracked.store(false, Ordering::Release);
        self.render_stage
            .store(Stage::Idle.encode(), Ordering::Release);
        self.render_progress_bits
            .store(f64::NAN.to_bits(), Ordering::Release);
        let cancelled = current.cancel.load(Ordering::Acquire);
        let _ = current.worker.join();
        Some((current.generation, current.ticket, cancelled, result))
    }

    /// 把一份时间线作为**用户编辑**提交给文档（一次尝试）。
    ///
    /// 【为什么从 `publish_timeline` 里抽出来】重放要求"同一份用户意图提交多次"，
    /// 而每次提交都必须用**当次**的基线与代次。抽成一个函数，重放循环里就只剩
    /// "取新基线 → 再交一次"这一件事。
    pub(super) fn submit_workspace_edit(&self, timeline: &TimelineState) -> Result<(), String> {
        let document = self.require_document()?;
        let groups = document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .groups
            .clone();
        let groups = if groups.is_empty() {
            None
        } else {
            Some(groups.with_processing_from(timeline, &document.group_aliases(&self.namespace))?)
        };
        let native = self.native_timeline(timeline.clone())?;
        let (edit, model, baseline) = {
            let loaded = self.loaded.lock_or_recover();
            (loaded.edit, loaded.model, loaded.view.clone())
        };
        // 【没有基线只有一种可能】这份会话还没读过工作区（窗口刚建、首帧还没到）。
        // 那不是"冲突"，是一句可行动的话：重新打开窗口即可。
        let Some(baseline) = baseline else {
            return Err(
                "Conflict: the editor has not read the workspace yet; reopen the plugin window"
                    .into(),
            );
        };
        let versions =
            document.accept_workspace_edits_with_groups(edit, model, &native, &baseline, groups)?;
        let mut loaded = self.loaded.lock_or_recover();
        loaded.edit = versions.0;
        loaded.model = versions.1;
        // 【成对写】accept 返回的就是"编辑器此刻显示的视图"的下一份基线；
        // 不存它，下一次提交的基线就落后一代（旧实现正是在这里把指针推离缓存）。
        loaded.view = Some(versions.2);
        self.param_intents.lock_or_recover().clear();
        Ok(())
    }

    /// 重新取一份"编辑器此刻读到的"工作区视图，作为下一次提交的差分基线。
    ///
    /// 【为什么必须重取而不是复用】`capture_changes` 只记录 `client` 与基线的**差异**。
    /// 拿一份过期基线重放，几何变化会被当成"用户改了参数"写回源曲线（抹平）。
    pub(super) fn refresh_baseline(&self) -> Result<(), String> {
        let document = self.require_document()?;
        let versions = document.editor_versions()?;
        let view = document.workspace_view()?;
        let mut loaded = self.loaded.lock_or_recover();
        loaded.edit = versions.0;
        loaded.model = versions.1;
        loaded.view = Some(view);
        Ok(())
    }

    /// 原线缓存组装保留在actor；只把已确认的版本票据交给DSP线程，不并发修改timeline。
    /// 后台 apply 作业的前置检查；`None` = 这一轮**故意**不排作业（宿主已旁通本 FX）。
    pub(super) fn prepare_apply(&self) -> Result<Option<(Arc<DocumentSession>, u64)>, String> {
        // 【R7：只有**终态**错误才短路自动渲染】瞬时冲突（`Conflict: …`）意味着"宿主
        // 在提交窗口里动过"，它必然收敛 —— 而 `self.error` 只在"提交成功"或
        // `ensure_loaded` 成功时被清空。于是**一次**冲突就能让音频停在旧版本，直到
        // 用户再做一次能成功的操作（用户报的"编辑之后没有声音"）。
        //
        // 现在瞬时冲突只进 `render_error`（读数），不挡渲染：旧快照仍可服务，
        // 而重放（见 `publish_timeline`）会把编辑补上。
        if let Some(error) = self.error.lock_or_recover().clone() {
            if !crate::editor::errors::is_replayable_edit_conflict(&error) {
                return Err(error);
            }
        }
        self.complete_cached_analysis();
        if let Some(error) = self.error.lock_or_recover().clone() {
            return Err(error);
        }
        // 【票据不再从这里出】它是渲染入口（`apply_workspace_edits_with_progress`）
        // 自己取的。`loaded` 的语义是"编辑器最后一次读工作区时的票据"，把它当渲染
        // 守卫等于"用户每画一笔就让下一次渲染必然 Conflict"。
        let document = self.require_document()?;
        let generation = self.generation.load(Ordering::Acquire);
        // 【旁通的门必须在这里，而不是只在 `prepare()` 里】
        //
        // `ExtensionOwner::prepare()` 挡的是**实时准备**（宿主播放时要的那份快照）。
        // 而"用户编辑落定之后"跑的是**后台 apply 作业**：
        //
        //   publish_timeline → start_render → prepare_apply →
        //   apply_workspace_edits_with_progress → render_with_progress → mix_interleaved
        //
        // 这条链**一次都没有** `prepare()`。把门只放在那里，等于"旁通了 FX，编辑完
        // 照旧渲染一整次神经合成"—— 而那正是用户报障的形状。
        //
        // 【只在"确定旁通"时跳】`Unknown` 一律照旧：那是所有非 REAPER 宿主与所有
        // 读不出读数的情况，跳过渲染会让它们静音。
        let (bypass, votes) = document.bypass_sample();
        self.log_bypass_gate(bypass, &votes);
        if bypass.is_bypassed() {
            // 【必须收口】否则 `pending` 恒真：`generation != applied` 会让状态栏
            // 永远显示"正在应用"，而实际上这一轮**故意**什么都没做。
            //
            // 【为什么 `applied = generation` 是诚实的】旁通期间宿主不读我们的输出，
            // 旧快照继续可服务；解除旁通时 `sample_host_bypass` 会把票据重新排上队
            // （见 `rearm_render`），所以这里不是在"假装成功"。
            self.applied.store(generation, Ordering::Release);
            self.render_requested.store(false, Ordering::Release);
            self.clear_render_error();
            self.emit_state();
            return Ok(None);
        }
        // 全零占位原线并非已完成的清音分析；收敛前保留旧快照及dirty代次。
        //
        // 【为什么排在旁通门之后】"要不要工作"必须先于"能不能开始"：旁通时宿主不会来
        // 取输出，分析是否收敛**不影响**这一轮的结论。把顺序倒过来，一个还没收敛的分析
        // 就会让旁通门永远走不到，而状态栏会一直显示"在分析"。
        if self.requires_analysis(
            &self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline),
        ) {
            return Err("pitch analysis pending".into());
        }
        Ok(Some((document, generation)))
    }

    /// 把"这一轮的门是怎么算出来的"写成一行 —— **只在结论变化时**写。
    ///
    /// 【为什么值得一条专用日志】用户报障是"旁通了还在渲染"，而现场日志里只能看到
    /// `writer N host bypass: active -> bypassed`（某个实例的读数变了），看不到**门**的
    /// 结论、参加投票的是谁、谁没投票。三者正好是三种不同的故障：
    ///   * 票表里没有任何 `bypassed` ⇒ 没有实例被采样到（采样通道断了）；
    ///   * 有人投 `active` ⇒ 那条轨真的还在出声（本来就不该跳过）；
    ///   * 票过期（年龄 > 5 s）⇒ 采样跟不上，读数作废（回到"照常渲染"）。
    ///
    /// 没有这一行，三种成因在日志里长得一模一样（同一个限流键、同样静默）。
    ///
    /// 【为什么按"结论变化"去重】每次用户编辑都会走到这里；按采样写就是每秒几十行，
    /// 而"门有没有变"才是要回答的问题。用 `emit_limited_key` 的返回值确认**真的写出去
    /// 了**再记账：被限流吞掉的那一次不能当成"已经报过"。
    fn log_bypass_gate(
        &self,
        verdict: crate::host::reaper::FxBypass,
        votes: &[(u64, bool, crate::host::reaper::FxBypass, Option<u64>)],
    ) {
        let decision = if verdict.is_bypassed() { 2_u8 } else { 1 };
        if self.bypass_gate_logged.load(Ordering::Acquire) == decision {
            return;
        }
        // 【为什么不再逐条列出写入者】53 个实例时那是一条约 1 KB 的行，而它要回答的
        // 只有三件事（见本函数的说明）：有没有人投票、有没有人明确说"还在出声"、
        // 票是不是过期了。三个计数就够了，再加上**第一个**说 `active` 的写入者 ——
        // 那才是"这条轨真的还在出声"的那个实例，名字本身没有别的信息量。
        let mut active = 0usize;
        let mut bypassed = 0usize;
        let mut unknown = 0usize;
        let mut first_active: Option<String> = None;
        let mut oldest_age: Option<u64> = None;
        for (writer, playback, reading, age) in votes {
            match reading {
                crate::host::reaper::FxBypass::Active => {
                    active += 1;
                    if first_active.is_none() {
                        first_active =
                            Some(format!("{writer}{}", if *playback { "p" } else { "e" }));
                    }
                }
                crate::host::reaper::FxBypass::Bypassed => bypassed += 1,
                crate::host::reaper::FxBypass::Unknown => unknown += 1,
            }
            if let Some(age) = age {
                oldest_age = Some(oldest_age.map_or(*age, |oldest: u64| oldest.max(*age)));
            }
        }
        let table = format!(
            "total={} active={active} bypassed={bypassed} unknown={unknown} oldest_age_ms={} first_active={}",
            votes.len(),
            oldest_age.map_or_else(|| "never".to_owned(), |age| age.to_string()),
            first_active.as_deref().unwrap_or("none"),
        );
        let written = hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "ara.bypass.gate",
            format_args!(
                "[ara] bypass gate: {}; writers(e/p=editor/playback)=[{}]; background job {}",
                verdict.as_str(),
                table,
                if verdict.is_bypassed() {
                    "skipped"
                } else {
                    "runs"
                }
            ),
        );
        if written {
            self.bypass_gate_logged.store(decision, Ordering::Release);
        }
    }

    pub(super) fn start_render(self: &Arc<Self>, ticket: u64) -> Result<(), String> {
        if self.is_capture() {
            return self.start_capture_render(ticket);
        }
        let Some((document, generation)) = self.prepare_apply()? else {
            // 宿主旁通了这个 FX：宿主不会来取音频，合成结果没有任何人会取用。
            // 收口已经在 `prepare_apply` 里做完（`applied = generation`）。
            return Ok(());
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let current = self.clone();
        let job_cancel = cancel.clone();
        let progress_session = self.clone();
        let progress_cancel = cancel.clone();
        // 【作业开始：票据、阶段、进度一次写全】顺序有意义 —— 先立票据再写 0%，
        // 否则读侧可能看到"上一轮的 100% + 这一轮的票据"。
        self.render_ticket.store(ticket, Ordering::Release);
        // 【这一轮有进度来源】与票据分开记：票据可以合法地等于 0（用户还没编辑过）。
        self.render_progress_tracked.store(true, Ordering::Release);
        self.render_stage
            .store(Stage::Preparing.encode(), Ordering::Release);
        self.render_progress_bits
            .store(0.0_f64.to_bits(), Ordering::Release);
        self.render_progress_ticket.store(ticket, Ordering::Release);
        let progress_last = AtomicU64::new(0);
        let progress = hifishifter_kernel::mixdown::ProgressCallback::new(move |value| {
            // 【为什么不再看 `submitted`】`submitted` 是"用户编辑的账本"，每画一笔就前进
            // 一格；而这里问的是"**我这张票据**还是当前作业吗"。此前的判据把两者混成
            // 一个，于是用户边画边渲染时，整个作业期间的回调**全部**被丢弃 ——
            // 状态栏只剩"渲染中"，一个百分比都没有（用户报障）。
            if progress_cancel.load(Ordering::Acquire)
                || progress_session.closed.load(Ordering::Acquire)
                || progress_session.render_ticket.load(Ordering::Acquire) != ticket
            {
                return;
            }
            let value = value.clamp(0.0, 1.0);
            let previous = f64::from_bits(progress_last.load(Ordering::Acquire));
            if value + 1e-6 < previous {
                return;
            }
            progress_last.store(value.to_bits(), Ordering::Release);
            // 【阶段从进度值本身读出来】`MixdownProgress::finish()` 会 `emit(1.0)`，而
            // 那之后还有发布（`publish_shared` + `record_prepared`）。于是"1.0"恰好是
            // "混音算完了、作业还没结束"这条边界 —— 不需要再加一条阶段通道，也就不会
            // 出现"两条通道各说一套"。多 owner 作业里中间那几个 owner 的 1.0 在聚合时
            // 已经折算成 (i+1)/n < 1，只有最后一个才真正跨过这条边界。
            let stage = if value >= 1.0 {
                Stage::Publishing
            } else {
                Stage::Synthesizing
            };
            progress_session
                .render_stage
                .store(stage.encode(), Ordering::Release);
            progress_session
                .render_progress_ticket
                .store(ticket, Ordering::Release);
            // 【快照与事件同源】进度事件会丢（`try_send`），快照每 250 ms 读这里，
            // 于是"事件丢了就永远看不到百分比"不再可能。
            progress_session
                .render_progress_bits
                .store(value.to_bits(), Ordering::Release);
            // 【只宣告"看得见"的作业】见 [`RENDER_VISIBLE_AFTER_MS`]：十几毫秒的空轮
            // 也会走这条回调前的路径，而它一宣告 `active:true` 就必然紧跟一条
            // `active:false` —— 状态片于是闪一下。快照里的进度值照写，事件只负责
            // "让已经点亮的状态片动起来"。
            if progress_session.render_visible() {
                progress_session.emit(
                    "playback_rendering_state",
                    json!({"active":true,"progress":value,"target":"background"}),
                );
            }
        });
        let worker = RenderTask::spawn(ticket, generation, cancel, move || {
            document.apply_workspace_edits_with_progress(
                job_cancel.clone(),
                || {
                    !job_cancel.load(Ordering::Acquire)
                        && !current.closed.load(Ordering::Acquire)
                        && current.submitted.load(Ordering::Acquire) == ticket
                        && current.generation.load(Ordering::Acquire) == generation
                        && !document.host_undo.pending.load(Ordering::Acquire)
                },
                Some(progress),
            )
        })?;
        *self.render_task.lock_or_recover() = Some(worker);
        // 【`pass` 就是作业票据】前端用它判断"这是一轮新的作业"，并把上一轮的高水位
        // 清零。没有它，一次被取消的作业留下的 60% 会挡住下一个作业的 0~59% ——
        // 用户看到的就是"卡在某个百分比不动"或"一直 100%"。
        //
        // 【为什么宣告不在这里】见 [`RENDER_VISIBLE_AFTER_MS`]：这一刻任务才刚建起来，
        // 大多数轮次会在几十毫秒内返回 `Nothing`。宣告交给 actor 的
        // `announce_visible_render`，它只在任务真的活过了门槛之后发一次。
        self.note_render_started();
        Ok(())
    }

    /// Capture 形态的渲染：把**带用户曲线的时间线**交给 owner 的 Capture 渲染准备。
    ///
    /// 【为什么参数在这里能生效】Capture 的时间线**就是**参数权威（没有宿主会重建它），
    /// 于是 `RenderInput.timeline` 里带着 `params_by_root_track`；`clip_parameters` 为空
    /// 时内核直接按时间线合成（见 `render/input.rs::mix_interleaved` 的第一支）。
    /// ARA 之所以需要参数图谱（`atlas.project_local`），是因为它的时间线每次都被宿主
    /// 重建、clip 身份由 region key 派生 —— Capture 没有那个问题。
    ///
    /// 【为什么要票据复核】渲染期间用户又改了参数 ⇒ 本次结果作废。与 ARA 的
    /// `apply_workspace_edits_with_progress` 的收尾复核同一条语义。
    fn start_capture_render(self: &Arc<Self>, ticket: u64) -> Result<(), String> {
        if let Some(error) = self.error.lock_or_recover().clone() {
            return Err(error);
        }
        self.complete_cached_analysis();
        if let Some(error) = self.error.lock_or_recover().clone() {
            return Err(error);
        }
        let Some(owner) = self.capture_owner() else {
            return Err("capture host is gone".into());
        };
        // 【空转轮在门口收掉，而不是放进去再空跑】渲染请求的来源（音频线程闩锁、
        // 重载置位）只知道"该问一次"；发布器里已经是当前版本成品时，这一轮跑下去
        // 只会发一次 `active:true` 再立刻 `active:false` —— 左下角"渲染中"闪一下
        // （ACID Pro 实测：播放头在素材之外时每 100 ms 一轮）。与 ARA 路径
        // `prepare_apply` 的旁通门同一收口方式：诚实地记"这一代已应用"，不占
        // render_task、不闪状态栏。
        //
        // 【为什么放在 requires_analysis 之前】分析是否收敛只影响"能不能开始"，
        // 而"要不要开始"先于它 —— 快照已是当前版本时，等分析收敛再空跑一遍
        // 纯属浪费；真有新编辑时版本闸本来就不会过。
        if owner.capture_render_up_to_date(owner.capture_prepare_wants_curves()) {
            self.applied
                .store(self.generation.load(Ordering::Acquire), Ordering::Release);
            self.render_requested.store(false, Ordering::Release);
            self.clear_render_error();
            self.emit_state();
            return Ok(());
        }
        if self.requires_analysis(
            &self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline),
        ) {
            return Err("pitch analysis pending".into());
        }
        let generation = self.generation.load(Ordering::Acquire);
        let cancel = Arc::new(AtomicBool::new(false));
        let current = self.clone();
        let job_cancel = cancel.clone();
        // 【Capture 这一轮**没有**进度来源】`capture_prepare_job` 不接受进度回调，
        // 于是快照必须报 `null`（"没有进度可报"）而不是一个永远不动的 0%。
        self.render_progress_tracked.store(false, Ordering::Release);
        self.render_stage
            .store(Stage::Idle.encode(), Ordering::Release);
        self.render_progress_bits
            .store(0.0_f64.to_bits(), Ordering::Release);
        let worker = RenderTask::spawn(ticket, generation, cancel, move || {
            owner.capture_prepare_job(job_cancel.clone())?;
            if current.closed.load(Ordering::Acquire) {
                return Ok(ApplyOutcome::Published);
            }
            if current.submitted.load(Ordering::Acquire) != ticket
                || current.generation.load(Ordering::Acquire) != generation
            {
                // 有更新的编辑在等着，本次结果已被后来者取代：让 actor 重新排一次。
                current.request_render();
                return Err("capture render superseded".into());
            }
            Ok(ApplyOutcome::Published)
        })?;
        *self.render_task.lock_or_recover() = Some(worker);
        self.note_render_started();
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn apply(
        &self,
        ticket: u64,
        progress: Option<hifishifter_kernel::mixdown::ProgressCallback>,
    ) -> Result<(), String> {
        let Some((document, _generation)) = self.prepare_apply()? else {
            return Ok(());
        };
        document
            .apply_workspace_edits_with_progress(
                self.analysis_cancel.clone(),
                || {
                    !self.closed.load(Ordering::Acquire)
                        && self.submitted.load(Ordering::Acquire) == ticket
                },
                progress,
            )
            .map(|_| ())
    }

    /// 这一轮渲染是否**值得**出现在状态栏上（见 [`RENDER_VISIBLE_AFTER_MS`]）。
    pub(super) fn render_visible(&self) -> bool {
        self.render_visible_for().is_some()
    }

    /// 门槛之后已经活了多久（`None` = 没有任务，或还没跨过门槛）。
    ///
    /// 【为什么要返回时长而不是布尔】宣告日志要能回答「它活了多久才被看见」—— 那个数
    /// 正是判断「该不该点亮」的唯一依据；分两次读会把同一把叶子锁取两遍，也允许
    /// 「刚跨过门槛」与「已经很久」之间插进一次翻转。
    fn render_visible_for(&self) -> Option<Duration> {
        let started = *self.render_started.lock_or_recover();
        let elapsed = started?.elapsed();
        (elapsed >= Duration::from_millis(RENDER_VISIBLE_AFTER_MS)).then_some(elapsed)
    }

    /// 空轮的下一轮重试间隔（见 `DocumentSession::empty_round_retry`）。
    ///
    /// 【为什么在会话上再包一层】判据住在文档里（它才是空轮计数的所有者），而调用方
    /// 是 actor —— 它手上只有会话。没有文档（Capture）时会话自己的重试节奏就是答案。
    pub(super) fn empty_round_retry(&self) -> Duration {
        self.document().map_or(RENDER_RETRY_INTERVAL, |document| {
            document.empty_round_retry()
        })
    }

    /// 记下"这一轮任务开始了"（任务对象入表**之后**调用）。
    pub(super) fn note_render_started(&self) {
        #[cfg(any(test, feature = "test-support"))]
        self.render_starts.fetch_add(1, Ordering::AcqRel);
        *self.render_started.lock_or_recover() = Some(Instant::now());
        self.render_announced.store(false, Ordering::Release);
    }

    /// 记下"这一轮任务结束了"（`complete_render` 取走任务**之后**调用）。
    ///
    /// 【为什么在这里打一行】状态片"闪了一下"是用户报障的原文，而它有两类完全不同的
    /// 成因：真的有一轮看得见的作业（那就该亮，用户看到的是正常工作），或者一轮短到
    /// 本该被门槛挡住的作业（那是缺陷）。只有"亮过就记一行熄灭"能把两者分开 ——
    /// 亮/灭各一行，中间夹着的时长就是答案。没亮过的轮次**一行都不写**。
    pub(super) fn note_render_finished(&self) {
        let started = self.render_started.lock_or_recover().take();
        let announced = self.render_announced.swap(false, Ordering::AcqRel);
        if let (Some(started), true) = (started, announced) {
            log::debug!(
                "[render] status chip off after {} ms (ticket={})",
                started.elapsed().as_millis(),
                self.render_ticket.load(Ordering::Acquire),
            );
        }
    }

    /// 任务活过门槛之后向视图宣告一次 `active:true`（actor 每轮调用，幂等）。
    ///
    /// 【为什么宣告要由 actor 做】渲染入口这一刻刚把任务建起来，而绝大多数轮次会在
    /// 几十毫秒内返回 `Nothing`（宿主拖动 clip 时的空模型）。在入口处宣告就是给每一
    /// 个空轮发一对 `active:true`/`active:false`，状态片随之闪烁。actor 每轮醒一次
    /// （≤100 ms），只有真的活过 [`RENDER_VISIBLE_AFTER_MS`] 的任务才值得这一条。
    pub(super) fn announce_visible_render(&self) {
        let Some(elapsed) = self.render_visible_for() else {
            return;
        };
        if self.render_announced.swap(true, Ordering::AcqRel) {
            return;
        }
        // 【亮起那一行】与 `note_render_finished` 的熄灭行成对：中间那个时长就是状态片
        // 在屏幕上停留的时间。一眼就能看出"闪了一下"（几十毫秒）与"渲染了三秒"。
        log::debug!(
            "[render] status chip lit after {} ms (ticket={} stage={})",
            elapsed.as_millis(),
            self.render_ticket.load(Ordering::Acquire),
            self.render_stage_now().as_str().unwrap_or("none"),
        );
        self.emit(
            "playback_rendering_state",
            json!({
                "active":true,
                "progress":self.visible_render_progress(true),
                "target":"background",
                "pass":self.render_ticket.load(Ordering::Acquire),
            }),
        );
    }

    /// 状态栏要读的渲染读数 —— **唯一判据**（`state()` 与 250 ms 快照共用）。
    pub(super) fn render_readout(&self) -> RenderReadout {
        let visible = self.render_visible();
        RenderReadout {
            visible,
            progress: self.visible_render_progress(visible),
            stage: self.render_stage_now().as_str(),
            ticket: self.render_ticket.load(Ordering::Acquire),
            serviceable: self.has_serviceable_snapshot(),
        }
    }

    /// 快照里该报的渲染进度（`None` = 没有可报的进度）。
    ///
    /// 【为什么抽成一个方法】它是状态栏百分比的**唯一**判据，而三条判据各自对应一条
    /// 真实故障（见下）。写成内联表达式时，测试只能把同一段逻辑复述一遍 —— 那等于
    /// 测了一份副本。
    ///
    /// 三个判据：
    ///   * `render_ticket != 0` —— Capture 的渲染没有进度回调（`capture_prepare_job`
    ///     不接受 `ProgressCallback`），票据恒为 0 ⇒ 报 `null`（"没有进度来源"），
    ///     而不是一个永远不动的 0%；
    ///   * `render_progress_ticket == render_ticket` —— 被取代的作业可能还在写，它的
    ///     读数不得冒充当前作业的；
    ///   * `stage == Synthesizing` —— 混音算完（`emit(1.0)`）到快照发布之间还有一段，
    ///     那一段报百分比就是"渲染中 100%"。
    pub(super) fn visible_render_progress(&self, rendering: bool) -> Option<f64> {
        let ticket = self.render_ticket.load(Ordering::Acquire);
        if !rendering
            || !self.render_progress_tracked.load(Ordering::Acquire)
            || self.render_stage_now() != Stage::Synthesizing
            || self.render_progress_ticket.load(Ordering::Acquire) != ticket
        {
            return None;
        }
        let value = f64::from_bits(self.render_progress_bits.load(Ordering::Acquire));
        value.is_finite().then_some(value)
    }

    pub(super) fn render_stage_now(&self) -> Stage {
        Stage::decode(self.render_stage.load(Ordering::Acquire))
    }

    /// `render_error` 的**唯一**写入口：短句进状态栏，长句进日志与 `errorDetail`。
    ///
    /// 【为什么必须只有一个入口】这条红字一闪而过是结构性的：读它的是 4 Hz 的
    /// `plugin_get_apply_state`，而那个轮询不写日志。只要还有第二处直接赋值，
    /// 新加的日志就会被绕过 —— 现场仍然只能拿到"有个红的、看不清"。
    ///
    /// 【为什么去重】同一个短句每秒会被写四次（每轮重试都写一次）。日志按"短句变了"
    /// 去重，于是"闪一下"留下一行，"一直错"也只留一行。
    pub(super) fn note_render_error(&self, code: RenderErrorCode, short: &str, detail: String) {
        let short = short_render_text(short);
        let changed = {
            let mut slot = self.render_error.lock_or_recover();
            let changed = render_error_is_new(slot.as_deref(), &short);
            *slot = Some(short.clone());
            changed
        };
        *self.render_error_code.lock_or_recover() = Some(code.code());
        *self.render_error_detail.lock_or_recover() = Some(detail.clone());
        if !changed {
            return;
        }
        // 【为什么带 gen / ticket / rendering】这条日志的唯一用途是让下一次现场回答
        // "那一刻渲染到第几代、是不是正在跑、用户停在哪一步"。只写 text 会重演
        // "知道报错但不知道为什么"。
        log::warn!(
            "[state] render-error code={} gen={} ticket={} rendering={} text={:?} detail={:?}",
            code.code(),
            self.generation.load(Ordering::Acquire),
            self.render_ticket.load(Ordering::Acquire),
            self.render_task.lock_or_recover().is_some(),
            short,
            detail,
        );
    }

    /// 清空渲染错误（同样收口：三个字段一起清，谁都不许只清一半）。
    pub(super) fn clear_render_error(&self) {
        *self.render_error.lock_or_recover() = None;
        *self.render_error_code.lock_or_recover() = None;
        *self.render_error_detail.lock_or_recover() = None;
    }
}
