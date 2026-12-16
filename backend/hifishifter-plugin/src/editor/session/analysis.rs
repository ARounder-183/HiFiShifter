//! `EditorSession` 的 **分析域命令**：音高分析调度与基线刷新、音节分析提交、
//! 参数权威代次（authority step）、自动音高写回（auto pitch write）、淡变读数。
//!
//! 【为什么单独一个文件】分析在途状态（pending）与渲染门禁的握手是会话里
//! 最精细的协调（判据见方法注释）。方法自 `session.rs` 的巨型 `impl` 块机械
//! 搬家而来 —— 会话语义不动。

use super::*;

enum BeginSyllableAnalysis {
    /// A slow-lane request was created.
    Request(Box<SyllableAnalysisRequest>),
    /// The clip already has a current analysis; the value is ready to reply.
    Current(Value),
    /// An in-flight analysis already owns this clip and this waiter joined it.
    Joined,
}

/// One settled flight, ready to be delivered to its waiters.
struct SettledSyllableFlight {
    waiters: Vec<SyllableAnalysisWaiter>,
    superseded: Vec<SyllableAnalysisWaiter>,
    response: Value,
    ok: bool,
}

fn send_superseded(waiter: &SyllableAnalysisWaiter) {
    waiter.sink.response(json!({
        "version":1,
        "viewId":waiter.sink.view_id,
        "id":waiter.id,
        "ok":false,
        "errorKind":"terminal",
        "errorCode":null,
        "error":"syllable analysis was superseded by a newer request",
    }));
}

fn stamp_response(response: &mut Value, waiter: &SyllableAnalysisWaiter) {
    if let Some(object) = response.as_object_mut() {
        object.insert("viewId".into(), json!(waiter.sink.view_id));
        object.insert("id".into(), json!(waiter.id));
    }
}

fn notify_host_changed(waiter: &SyllableAnalysisWaiter, version: u64) {
    waiter.sink.event(json!({
        "version":1,
        "viewId":waiter.sink.view_id,
        "event":"plugin_host_changed",
        "payload":{"version":version},
    }));
}

impl EditorSession {
    /// 音高和气声等处理器效果都依赖完成的原线；纯混音/禁用算法不受此门禁阻塞。
    ///
    /// 【两个条件都必须来自内核】"这一根还没收敛"用
    /// `root_pitch_assembly_pending`，"有 clip 真的需要处理器"用
    /// `does_clip_need_processor_render`。两者此前各写各的：内核的分析门禁不看手绘
    /// 曲线，而这里看 —— 关掉 `合成` 但留着手绘曲线时，门禁在等一个永远不会被调度的
    /// 分析任务，`prepare_apply` 因此永远返回 `"pitch analysis pending"`（用户报障：
    /// 关掉合成后左下角一直"渲染中"）。现在分析门禁**覆盖**渲染门禁（见
    /// `assembly_gate_open` 的不变量注释），所以"pending"一定意味着"真的有人会产出它"。
    /// 【为什么还要减去 `analysis_abandoned`】"门禁在等"只说明**有理由等**，不说明
    /// "值得无限等"。一个卡死的分析任务（后端初始化失败、worker 永久阻塞）会让渲染
    /// 永远不跑；超时之后那根被记进 `analysis_abandoned`，这里就不再为它挡住渲染 ——
    /// 降级输出（内核在缺少原线时有既定回退）永远好过一条无法被满足的等待。
    pub(super) fn requires_analysis(&self, timeline: &TimelineState) -> bool {
        let abandoned = self.analysis_abandoned.lock_or_recover();
        timeline.params_by_root_track.keys().any(|root| {
            !abandoned.contains(root)
                && hifishifter_kernel::pitch_analysis::analysis::root_pitch_assembly_pending(
                    timeline, root,
                )
                && timeline.clips.iter().any(|clip| {
                    timeline.resolve_root_track_id(&clip.track_id).as_deref() == Some(root.as_str())
                        && hifishifter_kernel::pitch_editing::does_clip_need_processor_render(
                            timeline,
                            clip,
                            clip.start_sec,
                        )
                })
        })
    }

    /// 此刻**正在等原线**的那些根（`RetryState` 的超时分支据此记账）。
    ///
    /// 【为什么取锁要分开】调用方（actor 循环）随后要写 `analysis_abandoned`，而
    /// `requires_analysis` 会在**持时间线锁**的情况下读它。两把锁的获取顺序必须处处
    /// 一致（先时间线、后 abandoned），所以这里先算完、把时间线锁放掉再交给调用方。
    pub(super) fn pending_analysis_roots(&self) -> Vec<String> {
        let timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline
            .params_by_root_track
            .keys()
            .filter(|root| {
                hifishifter_kernel::pitch_analysis::analysis::root_pitch_assembly_pending(
                    &timeline, root,
                )
            })
            .cloned()
            .collect()
    }

    /// 投影撤销项目缓存键时，源分析可能早已全量命中；由actor组装，不等GUI读取/新通知。
    /// 只消费clip分析缓存，不做神经推理；尚未齐全仍pending，用户目标曲线保持。
    pub(super) fn complete_cached_analysis(&self) {
        // 【为什么不能在这里取文档】`document()` 只被后面"把基线发布到文档"那一步需要。
        // 此前它挡在函数最前面，于是 Capture 形态（**永远没有文档**）在第一步就返回 ——
        // 下面那段 `if self.is_capture()` 是**死代码**，`pitch_orig_key` 永不置位，界面
        // 停在"正在分析音高"，60 秒后触发 `analysis_abandoned` 降级渲染。
        let roots = {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            // 首次载入尚未 get_param_frames 时也必须有根状态，否则完成通知找不到接收原线的条目。
            let active_roots = timeline
                .clips
                .iter()
                .filter_map(|clip| timeline.resolve_root_track_id(&clip.track_id))
                .collect::<std::collections::BTreeSet<_>>();
            for root in active_roots {
                timeline.ensure_params_for_root(&root);
            }
            // 【判据是布局键，不是"就绪没有"】"就绪"是一次性状态；布局一变它不会
            // 变回未就绪，基线就永远停在旧布局（移动之后旧位置留着原曲线、新位置
            // `pitch_orig = 0` ⇒ 渲染器判定"无源 F0"而直通原音）。
            timeline
                .params_by_root_track
                .keys()
                .cloned()
                .collect::<Vec<_>>()
        };
        if roots.is_empty() {
            return;
        }
        let analysis = Mutex::new(self.analysis_timeline());
        {
            let mut timeline = analysis.lock_or_recover();
            if let Some(selected) = timeline.selected_clip_id.clone() {
                if let Some(index) = timeline.clips.iter().position(|clip| clip.id == selected) {
                    let clip = timeline.clips.remove(index);
                    timeline.clips.push(clip);
                }
            }
        }
        for root in &roots {
            hifishifter_kernel::pitch_analysis::maybe_schedule_pitch_orig(&analysis, root);
            hifishifter_kernel::pitch_analysis::maybe_schedule_dyn_orig(
                &analysis,
                root,
                hifishifter_kernel::gain::GainScope::HostOwned,
            );
        }
        let params = analysis.into_inner().unwrap().params_by_root_track;
        // 【T1 / T7：分析完成只写**基线层**】旧实现把 pitch_orig / pitch_edit 直接写进
        // 显示时间线，再走"用户提交"漏斗回写文档 —— 于是"分析完成"被捕获成一次
        // 用户编辑（R5），未编辑帧被当成用户输入固化。现在它只发布基线：
        // 显示由合成产生，捕获只认编辑域的差分。
        // 【采集会话没有宿主文档】显示时间线就是权威：分析结果直接落进去，
        // 绝不能走"文档基线 + 合成"（那条路径要求一份宿主时间线）。
        if self.is_capture() {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            for root in roots {
                let Some(next) = params.get(&root) else {
                    continue;
                };
                let Some(current) = timeline.params_by_root_track.get_mut(&root) else {
                    continue;
                };
                current.pitch_orig = next.pitch_orig.clone();
                if !current.pitch_edit_user_modified {
                    current.pitch_edit = next.pitch_edit.clone();
                }
                current.pitch_orig_key = next.pitch_orig_key.clone();
                // 【布局键必须一起搬】曲线与"它属于哪一份布局"是不可分割的一对
                // （见 `pitch_ledger`）。只搬曲线会让这条根永久停在 `Stale`。
                current.pitch_layout_key = next.pitch_layout_key.clone();
                current.pitch_assembly_partial = next.pitch_assembly_partial;
                current.dyn_orig = next.dyn_orig.clone();
                current.dyn_orig_key = next.dyn_orig_key.clone();
                current.has_pitch_adjustment_active = next.has_pitch_adjustment_active;
            }
            drop(timeline);
            self.publish_timeline_derived();
            // 分析刚落地 ⇒ 这一批 clip 的曲线第一次可用了，推给前端。
            self.emit_clip_pitch_data_if_changed();
            return;
        }
        // 【基线由"分析组装者"发布，但必须带上布局键】ARA 文档时间线里的
        // `source_path` 是 ARA source 的 persistent id（不是文件路径），内容缓存按
        // 真实文件路径建键 —— 因此文档侧自己组装不出来。真正能组装的只有本会话
        // （它有清单给出的真实路径）。这里把组装结果连同布局键一起发布，文档侧的
        // `baseline_for` 才能在布局未变时直接复用、在布局变了时知道要重建。
        let mut changed = false;
        for root in &roots {
            let Some(next) = params.get(root) else {
                continue;
            };
            // 【键缺席 ⇒ 分析还没真的完成】这一轮不发布，下一轮还会再试。
            // 少了这条门，`pitch_analysis_algo = none` 的轨道也会被发布一份
            // "全 0 但非空"的基线 —— 它会让渲染器误判"这条轨有参数要处理"，
            // 从而走处理器路径并产出静音（本地回归实测）。
            if next.pitch_orig_key.is_none() && next.dyn_orig_key.is_none() {
                continue;
            }
            // 【到这里才需要文档】见函数开头：Capture 形态在上面的分支已经返回。
            let Some(document) = self.document() else {
                return;
            };
            let host_root = root
                .strip_prefix(&self.namespace)
                .unwrap_or(root)
                .to_owned();
            // 【布局键只能来自组装】见 `RootBaseline::from_params`：它原样搬运
            // `params.pitch_layout_key`，而那唯一由组装器写。这里**不再**用"从当前
            // 时间线现算一个键"去盖章 —— 那正是上一轮把"曲线是旧的"说成"就是当前
            // 布局"的那一行（`.with_layout(layout)`）。
            //
            // 没有布局键 ⇒ 这一轮组装没有收敛（部分命中）⇒ 不发布。发布一份"未知
            // 布局"的基线只会让下游把它当 `Stale`，而下一轮组装马上就会给出真的那一份。
            if next.pitch_layout_key.is_none() && next.pitch_orig_key.is_some() {
                continue;
            }
            changed |= document.publish_baseline(
                &host_root,
                hifishifter_kernel::editor::param_authority::RootBaseline::from_params(next),
            );
        }
        self.note_analysis_baseline_published(changed);
        // 原线更新之后，参考曲线的窗口覆盖可能才刚够（`build_clip_pitch_curve` 依赖
        // 内容缓存），所以这一步必须排在基线发布之后。
        self.emit_clip_pitch_data_if_changed();
    }

    /// 基线发布收尾：**只有真的发布了新基线才刷新显示；绝不在此排渲染**。
    ///
    /// 【为什么稳态必须是彻底 no-op】`complete_cached_analysis` 被渲染入口
    /// `prepare_apply` 和每次 `get_timeline_state` 的 `ensure_loaded` 反复调用。
    /// 旧实现只要"任意根有分析键"就把 `changed` 置真：既无条件 `render_requested.store(true)`
    /// 又无条件 `refresh_display_from_document()`。前者是"渲染刚结束又被排回来"的
    /// 自激循环（REAPER 空闲时状态栏一直闪「渲染中」）；后者每次都重新合成一遍
    /// workspace 视图，可能因派生读数抖动而反复推进内容指纹。
    ///
    /// 稳态下 `publish_baseline` 返回 false ⇒ 没有任何新工作，这里什么都不做。
    /// 真正的新基线走 `refresh_display_from_document` → `publish_timeline_derived`，
    /// 由后者按内容指纹推进版本并排渲染 —— 全链路只有这一处决定"要不要重算"。
    pub(super) fn note_analysis_baseline_published(&self, changed: bool) {
        if changed {
            self.revision_bumps_analysis.fetch_add(1, Ordering::Relaxed);
            // 【基线真的换了 = 参数语义变了】它包含布局变化（拉伸 / 移动 / 分割一个
            // item），而**布局变化不推进 `generation`**（那是编辑代次，还要回答
            // "工程脏不脏"）。少了这一行，前端就永远不会为一次纯几何变化重取参数，
            // 原始音高线（虚线）因此停在旧数组上 —— 症状一。
            self.params_revision.fetch_add(1, Ordering::AcqRel);
            self.refresh_display_from_document();
        }
    }

    /// 这一轮发出去的淡变最小值（`HFS_FADE_TRACE` 的读数）。
    pub(super) fn fade_readout(
        timeline: &TimelineState,
        projection: &crate::editor::workspace::FadeProjection,
    ) -> FadeReadout {
        let mut readout = FadeReadout {
            covered: projection.covered(),
            expected: projection.expected,
            clips: timeline.clips.len(),
            min_in: f64::INFINITY,
            min_out: f64::INFINITY,
            min_auto_in: f64::INFINITY,
            min_auto_out: f64::INFINITY,
        };
        for clip in &timeline.clips {
            readout.min_in = readout.min_in.min(clip.fade_in_sec);
            readout.min_out = readout.min_out.min(clip.fade_out_sec);
            readout.min_auto_in = readout.min_auto_in.min(clip.auto_fade_in_sec);
            readout.min_auto_out = readout.min_auto_out.min(clip.auto_fade_out_sec);
        }
        readout
    }

    /// 两行读数：这一轮覆盖了几条 clip、发出去的最小淡变是多少。
    ///
    /// 【为什么必须有第一行】用户说「闪了一下」，而「我们发了一帧 0」与「界面自己闪」
    /// 在日志里完全同形。这一行把「这一轮到底有没有几何」变成可读的，于是下一次现场
    /// 只需看一眼就能排除掉一半假设。
    ///
    /// 【为什么两档】全零覆盖在 ARA-only 宿主上是**常态**（那里根本没有原生几何，一条
    /// 都投不出来），把它报成 WARN 会让这些宿主每次刷新刷一行。部分覆盖才是本轮缺陷的
    /// 签名：几何明明有，却只覆盖了一部分。
    pub(super) fn emit_fade_readout(readout: FadeReadout) {
        if readout.covered < readout.expected {
            if readout.covered == 0 {
                log::debug!(
                    "[ara] fade projection: none of the {} clip(s) has host geometry this round; \
                     every clip keeps its published values",
                    readout.expected
                );
            } else {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.fade-projection",
                    format_args!(
                        "[ara] fade projection: {} of {} clip(s) have host geometry this round; \
                         the rest keep their published values",
                        readout.covered, readout.expected
                    ),
                );
            }
        }
        if readout.clips == 0 {
            return;
        }
        // 【为什么是 Debug + 限流，而不是一个独立开关】它是一块一行的跟踪点（这条路径
        // 由 20 ms 的视图定时器驱动），按仓库的四档日志策略属于 High 档的 Debug，
        // 而 High 档也必须限流 —— 一次调试会话足以烧掉整份轮转预算。验收要求「连续
        // 拖动 3 分钟零帧 0 长度」，肉眼判不了「一帧」，这条读数可以：`min_in /
        // `min_out` 在整个手势里不下降，就等价于「从来没有发布过 0」。
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Debug,
            "ara.fades",
            format_args!(
                "[ara] fades: clips={} min_in={:.3} min_out={:.3} auto={:.3}/{:.3} event=publish",
                readout.clips,
                readout.min_in,
                readout.min_out,
                readout.min_auto_in,
                readout.min_auto_out
            ),
        );
    }

    /// 音高线被改动了一次 —— 「自动写入 Take 音高」的触发入口。
    ///
    /// 【为什么只推迟到期时刻，不在这里发命令】编辑期间 `set_param_frames` 每帧一笔
    /// （`commitOncePerFrame`）：每笔都导一次，一次 3 秒的拖动会在宿主里留下上百个撤销点，
    /// 每笔还要 `SetItemStateChunk` 重建一次 item（见 `host/reaper/write.rs` 的说明）。
    /// 静默 [`AUTO_PITCH_WRITE_QUIET`] 之后才写 ⇒「一次手势 = 一次宿主写入」。
    ///
    /// 【为什么关着的时候直接返回】关闭期间攒下的待办会在用户打开开关的一瞬间被补写，而
    /// 那些编辑发生时用户并没有同意这件事（与「新增片段自动导入」同一条判据）。
    pub(super) fn note_pitch_edit(&self, track_id: &str, start_frame: u32, frame_count: u32) {
        if !hifishifter_kernel::config::reaper_auto_take_pitch_write()
            || self.suppress_auto_pitch_write.load(Ordering::Acquire)
        {
            return;
        }
        let end = start_frame.saturating_add(frame_count.max(1));
        let mut state = self.auto_pitch_write.lock_or_recover();
        if let Some(existing) = state.windows.get_mut(track_id) {
            existing.0 = existing.0.min(start_frame);
            existing.1 = existing.1.max(end);
        } else {
            state
                .windows
                .insert(track_id.to_owned(), (start_frame, end));
        }
        state.due = Some(Instant::now() + AUTO_PITCH_WRITE_QUIET);
    }

    /// 撤销 / 重做换掉了整份参数权威：不知道改了哪一段，只能按「我们写过的片段」扫一遍。
    pub(in crate::editor) fn note_pitch_edit_of_every_written_clip(&self) {
        if !hifishifter_kernel::config::reaper_auto_take_pitch_write()
            || self.suppress_auto_pitch_write.load(Ordering::Acquire)
        {
            return;
        }
        let mut state = self.auto_pitch_write.lock_or_recover();
        state.sweep = true;
        state.due = Some(Instant::now() + AUTO_PITCH_WRITE_QUIET);
    }

    /// 进入 / 离开「导入方向正在写参数线」的作用域（见字段说明）。
    pub(in crate::editor) fn set_suppress_auto_pitch_write(&self, suppress: bool) {
        self.suppress_auto_pitch_write
            .store(suppress, Ordering::Release);
    }

    /// 心跳还该睡多久：`Some` 表示「自动写入」有一个不晚于该时刻的到期点。
    ///
    /// 【为什么心跳必须知道它】命令处理完之后循环用 `deadline` 决定睡多久，而那条 deadline
    /// 可能是几秒后的渲染重试；不夹住它，一次编辑的自动写入会被拖到那之后。
    pub(super) fn auto_pitch_write_wait(&self) -> Option<Duration> {
        let state = self.auto_pitch_write.lock_or_recover();
        if !state.deferred.is_empty() {
            return Some(Duration::ZERO);
        }
        Some(state.due?.saturating_duration_since(Instant::now()))
    }

    /// 丢掉全部待办（开关关掉 / 宿主不支持 / 会话换了一份时间线）。
    ///
    /// 【为什么不动 `written`】它记的是"宿主里现在是什么"。清掉它只会让下一次打开开关时
    /// 把所有片段当成"没写过"，于是第一笔编辑就重写整个工程 —— 那正是本功能最该避免的事。
    fn clear_auto_pitch_write(&self) {
        let mut state = self.auto_pitch_write.lock_or_recover();
        state.due = None;
        state.windows.clear();
        state.sweep = false;
        state.deferred.clear();
    }

    /// 「自动写入 Take 音高」的一次服务：把「与上次写进去的包络不同」的片段写回宿主。
    ///
    /// 【为什么挂在 actor 心跳上】它是唯一「既不看窗口开没开、又不在音频线程」的周期点，而
    /// 在这里做事天然串行于所有参数写入 —— 不需要额外的并发控制。待办为空时它只付一次
    /// 加锁的代价。
    ///
    /// 四条判据，顺序即理由：
    /// 1. 开关关着 ⇒ 清空待办（关闭期间不该有残留）；
    /// 2. 没有待办 / 还没到静默期 ⇒ 返回；
    /// 3. 宿主不支持 take 包络（能力位）⇒ 清空；
    /// 4. 指纹与上次写进去的相同 ⇒ 这条片段根本不进批次（连宿主 chunk 都不读）。
    pub(super) fn service_auto_pitch_write(&self) {
        if !hifishifter_kernel::config::reaper_auto_take_pitch_write() {
            self.clear_auto_pitch_write();
            return;
        }
        {
            let state = self.auto_pitch_write.lock_or_recover();
            let due = state.due.is_some_and(|due| due <= Instant::now());
            if !due && state.deferred.is_empty() {
                return;
            }
        }
        // 只有真能读写 take 包络的宿主才做（判据与菜单 / 能力位同源）。
        let can_write = self.document().is_some_and(|document| {
            document
                .renderer_owners()
                .iter()
                .any(|owner| owner.effective_host_capabilities().take_pitch_bridge)
        });
        if !can_write {
            self.clear_auto_pitch_write();
            return;
        }
        let (mut batch, windows, sweep) = {
            let mut state = self.auto_pitch_write.lock_or_recover();
            state.due = None;
            (
                std::mem::take(&mut state.deferred),
                std::mem::take(&mut state.windows),
                std::mem::replace(&mut state.sweep, false),
            )
        };
        // 【两批要合并】上一轮剩下的（`deferred`）与这一轮新攒的窗口都是待办：只发前一批会
        // 把窗口里那几条编辑悄悄丢掉（下一次编辑之前它们再也不会被扫到）。
        if !windows.is_empty() || sweep {
            let known: std::collections::HashSet<String> =
                batch.iter().map(|(id, _)| id.clone()).collect();
            for entry in self.auto_pitch_write_candidates(&windows, sweep) {
                if !known.contains(&entry.0) {
                    batch.push(entry);
                }
            }
        }
        if batch.is_empty() {
            return;
        }
        // 单轮上限：一次粘贴几百个片段时，逐条读宿主 chunk 会把 actor 顶住好几百毫秒。
        // 剩下的留给下一轮 —— 待办本来就在，不需要在这里一次做完（每轮都在缩短，必然收敛）。
        let deferred = if batch.len() > AUTO_PITCH_WRITE_BATCH {
            batch.split_off(AUTO_PITCH_WRITE_BATCH)
        } else {
            Vec::new()
        };
        let clip_ids: Vec<String> = batch.iter().map(|(id, _)| id.clone()).collect();
        let request = json!({ "clipIds": clip_ids, "auto": true });
        // 【失败就放弃这一轮】待办已在上面取走；把失败的那批放回队列会让 actor 每 100 ms
        // 重试一次同一个必然失败的动作。下一次音高编辑会重新武装 —— 那是唯一能自愈的路径。
        let report = match crate::editor::commands::export_host_take_pitch(self, &request) {
            Ok(report) => report,
            Err(error) => {
                log::warn!("[pitch] auto take-pitch write failed: {error}");
                return;
            }
        };
        let unresolved: std::collections::HashSet<String> = report
            .get("unresolved")
            .and_then(Value::as_array)
            .map(|ids| {
                ids.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let mut written = 0usize;
        {
            let mut state = self.auto_pitch_write.lock_or_recover();
            for (id, fingerprint) in batch {
                // 【只记真的转成的】没转成的（没有唯一 take / 算不出包络 / 会删掉已有包络 /
                // take 自带 `D_PITCH`）留到下一次编辑重试：记下来就等于永久放弃它。
                if !unresolved.contains(&id) {
                    state.written.insert(id, fingerprint);
                    written += 1;
                }
            }
            state.deferred = deferred;
            // 【下一片不要挤在同一拍】留出让路间隔，渲染与 GUI 命令才有机会插进来。
            if !state.deferred.is_empty() {
                state.due = Some(Instant::now() + AUTO_PITCH_WRITE_SLICE_GAP);
            }
        }
        if written > 0 {
            // 【读数】`envelope_only` 是"只改了包络、没有重建 Item"的条数：它是
            // WP-40 的直接证据（这些条目一次 `UpdateItem` 都没调）。
            let envelope_only = report
                .get("envelopeOnly")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let item_updates = report
                .get("itemUpdates")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            log::info!(
                "[pitch] auto-wrote the take pitch envelope of {written} clip(s) (envelope_only={envelope_only}, item_updates={item_updates})"
            );
        }
    }

    /// 逐片段算「此刻会写进去的包络」指纹，挑出与上次不同的那几条。
    ///
    /// 【为什么在时间线锁内算、在锁外发命令】指纹是纯计算（读曲线 → 算偏移 → 简化断点），
    /// 而命令会去碰宿主（读 chunk / 写 chunk / `UpdateItemInProject`）—— 后者绝不能持锁。
    fn auto_pitch_write_candidates(
        &self,
        windows: &HashMap<String, (u32, u32)>,
        sweep: bool,
    ) -> Vec<(String, u64)> {
        let written = self.auto_pitch_write.lock_or_recover().written.clone();
        let timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let frame_period_ms = timeline.frame_period_ms().max(0.1);
        let policy = hifishifter_kernel::pitch_editing::take_pitch_fill_policy(frame_period_ms);
        // 轨道 id（可能是子轨）→ 根轨道：窗口是按根轨道的栅格记的。
        let mut ranges: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        for (track, range) in windows {
            let root = timeline
                .resolve_root_track_id(track)
                .unwrap_or_else(|| track.clone());
            ranges
                .entry(root)
                .or_default()
                .push((range.0 as usize, range.1 as usize));
        }
        let mut candidates = Vec::new();
        let mut live: std::collections::HashSet<String> = std::collections::HashSet::new();
        for clip in &timeline.clips {
            live.insert(clip.id.clone());
            let Some(root) = timeline.resolve_root_track_id(&clip.track_id) else {
                continue;
            };
            let involved = if sweep {
                // 撤销 / 重做：只回写我们写过的片段（没写过的没有"应该是什么"的答案）。
                written.contains_key(&clip.id)
            } else {
                let (start, end) = hifishifter_kernel::frame_grid::clip_frame_window(
                    clip.start_sec,
                    clip.length_sec,
                    frame_period_ms,
                );
                ranges.get(&root).is_some_and(|ranges| {
                    ranges.iter().any(|(from, to)| start < *to && *from < end)
                })
            };
            if !involved {
                continue;
            }
            let fingerprint =
                auto_pitch_write_fingerprint(&timeline, clip, &policy, frame_period_ms);
            if written.get(&clip.id).copied() != Some(fingerprint) {
                candidates.push((clip.id.clone(), fingerprint));
            }
        }
        drop(timeline);
        // 【自限长】被删掉的片段不该在表里越积越多。撤销让它们重现时按"没写过"重来一遍是
        // **正确**的：那条包络此刻确实与音高线不一致。
        self.auto_pitch_write
            .lock_or_recover()
            .written
            .retain(|id, _| live.contains(id));
        candidates
    }

    /// 为一次音节分析冻结 owned 快照，并把请求登记为在途。
    ///
    /// 【为什么授权判定必须在这里做】worker 不能访问 `reverse_paths` /
    /// `display_waveforms`；它拿到的路径在离开 actor 之前就必须已经通过
    /// `check_source`。之后即使授权表变化，提交闸仍会复核 Clip/Take/源身份。
    /// Freeze one batch in the caller's original order.
    ///
    /// 每条 Clip 各自冻结自己的 Take / 源窗口快照；顺序由槽位保证，提交仍逐条过身份闸。
    pub(in crate::editor) fn begin_syllable_analysis_batch(
        &self,
        clip_ids: &[String],
        id: u64,
        sink: &UiSink,
    ) -> Result<Vec<SyllableBatchSlot>, String> {
        let mut slots = Vec::with_capacity(clip_ids.len());
        for clip_id in clip_ids {
            slots.push(
                match self.begin_syllable_analysis_waiter(clip_id, id, sink, true)? {
                    BeginSyllableAnalysis::Request(request) => SyllableBatchSlot::Request(request),
                    BeginSyllableAnalysis::Current(value) => SyllableBatchSlot::Immediate(value),
                    BeginSyllableAnalysis::Joined => SyllableBatchSlot::AlreadyRunning {
                        clip_id: clip_id.clone(),
                    },
                },
            );
        }
        Ok(slots)
    }

    fn begin_syllable_analysis_waiter(
        &self,
        clip_id: &str,
        id: u64,
        sink: &UiSink,
        batch: bool,
    ) -> Result<BeginSyllableAnalysis, String> {
        let timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let clip = timeline
            .clips
            .iter()
            .find(|clip| clip.id == clip_id)
            .ok_or("clip_not_found")?;
        let take = clip.active_take();
        let key = (clip.id.clone(), take.id.clone());
        let source_path = take
            .source_path
            .clone()
            .or_else(|| clip.source_path.clone())
            .ok_or("source_not_authorized")?;
        // 音节分析要真的读这条 PCM：尚未授权在这里不能当成"再等等"——
        // worker 一旦拿到路径就会去解文件。所以只有 Ready 放行。
        match self.check_source(&source_path) {
            SourceCheck::Ready => {}
            SourceCheck::NotYetAuthorized => return Err("source_not_ready".into()),
            SourceCheck::Denied => return Err("source_not_authorized".into()),
        }
        let frame_period_ms = timeline.frame_period_ms().max(0.1);
        let source_digest = syllable_source_digest(&source_path, take, frame_period_ms);
        let audible_window = clip_audible_window(clip);
        if let Some(analysis) = take
            .syllable_analysis
            .as_ref()
            .filter(|a| a.is_current_for_window(&source_digest, audible_window))
        {
            let mut value =
                Self::syllable_reply(clip_id, &take.id, Some(analysis), audible_window)?;
            if let Some(root) = timeline.resolve_root_track_id(&clip.track_id) {
                let edits = timeline
                    .params_by_root_track
                    .get(&root)
                    .map(|params| params.param_block_edits.clone())
                    .unwrap_or_default();
                if let Ok(view) = hifishifter_kernel::param_blocks::compose_param_block_view(
                    &timeline,
                    &root,
                    &edits,
                    timeline.frame_period_ms(),
                ) {
                    value["rootTrackId"] = json!(root);
                    value["blockLayout"] = json!(view);
                }
            }
            return Ok(BeginSyllableAnalysis::Current(value));
        }
        {
            let mut flights = self.syllable_flights.lock_or_recover();
            if let Some(flight) = flights.get_mut(&key) {
                let already_waiting = flight
                    .waiters
                    .iter()
                    .any(|waiter| waiter.id == id && waiter.sink.view_id == sink.view_id);
                if already_waiting {
                    return Ok(BeginSyllableAnalysis::Joined);
                }
                // 单条请求可以挂在同源在途任务上；批量请求必须拥有自己的
                // 提交闸 —— 否则它会收到一条“单 Clip”形状的回执，而前端
                // 等的是整批的结果数组。
                if !batch
                    && flight.source_path == source_path
                    && flight.source_digest == source_digest
                {
                    flight.waiters.push(SyllableAnalysisWaiter {
                        id,
                        sink: sink.clone(),
                        batch,
                    });
                    return Ok(BeginSyllableAnalysis::Joined);
                }
                // 旧快照在途时源已换（或批量接管）：只回错误会让前端永远等
                // 不到新结果。先移除旧在途记录（其提交会因身份对不上而作废），
                // 再为当前源重新冻结一份请求，完成“最后一次请求获胜”。
                if let Some(old) = flights.remove(&key) {
                    self.superseded_syllables
                        .lock_or_recover()
                        .entry(key.clone())
                        .or_default()
                        .extend(old.waiters);
                }
            }
        }
        let (window_start, window_end) = audible_window;
        let mut snapshot = TimelineState::default();
        snapshot.bpm = timeline.bpm;
        snapshot.project_sec = timeline.project_sec;
        // 计算只需要 Clip 的几何与源；不需要整份轨道表。
        snapshot.tracks.clear();
        let mut frozen = clip.clone();
        frozen.normalize_takes();
        snapshot.clips = vec![frozen];
        let request = SyllableAnalysisRequest {
            clip_id: clip.id.clone(),
            take_id: take.id.clone(),
            source_path,
            source_digest,
            frame_period_ms,
            root_track_id: timeline
                .resolve_root_track_id(&clip.track_id)
                .unwrap_or_default(),
            source_window: (window_start.min(window_end), window_start.max(window_end)),
            snapshot,
        };
        self.syllable_flights.lock_or_recover().insert(
            key,
            SyllableAnalysisFlight {
                source_path: request.source_path.clone(),
                source_digest: request.source_digest.clone(),
                waiters: vec![SyllableAnalysisWaiter {
                    id,
                    sink: sink.clone(),
                    batch,
                }],
            },
        );
        Ok(BeginSyllableAnalysis::Request(Box::new(request)))
    }

    /// 丢弃全部在途分析的 waiter 并回一条可诊断的终态。
    ///
    /// 【为什么必须有】会话关闭、文档销毁或源授权撤销时，慢车道可能还要几十秒
    /// 才完成；前端 promise 不能等它。终态回执同时让 UI 停止自动重试。
    pub(in crate::editor) fn fail_pending_syllable_analyses(&self, error: &str) {
        let waiters = self
            .syllable_flights
            .lock_or_recover()
            .drain()
            .flat_map(|(_, flight)| flight.waiters)
            .chain(
                self.superseded_syllables
                    .lock_or_recover()
                    .drain()
                    .flat_map(|(_, waiters)| waiters),
            )
            .collect::<Vec<_>>();
        // 一个批量请求会在每条 Clip 的 flight 上各登记一份 waiter；终态只能回一次。
        let mut seen = std::collections::HashSet::new();
        let waiters = waiters
            .into_iter()
            .filter(|waiter| seen.insert((waiter.id, waiter.sink.view_id.clone())))
            .collect::<Vec<_>>();
        let kind = crate::editor::classify_error(error);
        let code = crate::editor::errors::terminal_error_code(error);
        for waiter in waiters {
            waiter.sink.response(json!({
                "version":1,
                "viewId":waiter.sink.view_id,
                "id":waiter.id,
                "ok":false,
                "errorKind":kind,
                "errorCode":code,
                "error":error,
            }));
        }
    }

    /// 提交音节分析：复核身份、补齐可见窗口、写回 active Take。
    ///
    /// 一个 Clip/Take 可以有多个 waiter（重开面板 / 重试命令），但每个请求
    /// 必须且只能收到一条终态；被后一份快照取代的 waiter 单独回“已被取代”。
    ///
    /// 这里不进入用户曲线撤销栈：分析是可重算缓存，不是用户的编辑动作。
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn commit_syllable_analysis(&self, completion: SyllableAnalysisCompletion) {
        if self.closed.load(Ordering::Acquire) {
            self.fail_pending_syllable_analyses(&crate::editor::errors::DOCUMENT_CLOSED.error());
            return;
        }
        let SyllableAnalysisCompletion { request, result } = completion;
        let Some(settled) = self.settle_syllable_flight(&request, result, true) else {
            return;
        };
        for waiter in settled.superseded {
            send_superseded(&waiter);
        }
        for waiter in settled.waiters {
            let mut response = settled.response.clone();
            stamp_response(&mut response, &waiter);
            waiter.sink.response(response);
            if settled.ok {
                notify_host_changed(&waiter, self.host_version.load(Ordering::Acquire));
            }
        }
    }

    /// Commit a whole batch. Every slot is settled through the same identity
    /// gate as a single request; the block view is composed **once per root**
    /// after all writes, and the caller gets one response with one result per
    /// requested clip.
    pub(super) fn commit_syllable_analysis_batch(
        &self,
        batch_id: u64,
        batch_sink: &UiSink,
        batched: bool,
        slots: Vec<SyllableBatchSlot>,
        mut results: std::vec::IntoIter<Result<Value, String>>,
    ) {
        if self.closed.load(Ordering::Acquire) {
            self.fail_pending_syllable_analyses(&crate::editor::errors::DOCUMENT_CLOSED.error());
            return;
        }
        let mut values = Vec::with_capacity(slots.len());
        let mut roots: Vec<(String, f64)> = Vec::new();
        // 同一批的 waiter 会挂在多条 Clip 的 flight 上；被取代的终态只能回一次。
        let mut notified_superseded = std::collections::HashSet::new();
        for slot in slots {
            let request = match slot {
                SyllableBatchSlot::Immediate(value) => {
                    values.push(value);
                    continue;
                }
                SyllableBatchSlot::AlreadyRunning { clip_id } => {
                    values.push(json!({
                        "clipId": clip_id,
                        "analyzed": false,
                        "error": "analysis_already_running",
                    }));
                    continue;
                }
                SyllableBatchSlot::Request(request) => *request,
            };
            let result = results
                .next()
                .unwrap_or_else(|| Err("analysis_missing".into()));
            let Some(settled) = self.settle_syllable_flight(&request, result, false) else {
                values.push(json!({
                    "clipId": request.clip_id,
                    "analyzed": false,
                    "error": "syllable analysis was superseded by a newer request",
                }));
                continue;
            };
            for waiter in settled.superseded {
                if notified_superseded.insert((waiter.id, waiter.sink.view_id.clone())) {
                    send_superseded(&waiter);
                }
            }
            for waiter in settled.waiters {
                if waiter.batch {
                    continue;
                }
                let mut response = settled.response.clone();
                stamp_response(&mut response, &waiter);
                waiter.sink.response(response);
                if settled.ok {
                    notify_host_changed(&waiter, self.host_version.load(Ordering::Acquire));
                }
            }
            let value = settled.response["value"].clone();
            if settled.ok {
                if let Some(root) = value["rootTrackId"].as_str() {
                    if !roots.iter().any(|(known, _)| known == root) {
                        roots.push((root.to_owned(), request.frame_period_ms));
                    }
                }
                values.push(value);
            } else {
                values.push(json!({
                    "clipId": request.clip_id,
                    "analyzed": false,
                    "error": settled.response["error"].clone(),
                }));
            }
        }
        for (root, frame_period_ms) in roots {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            match Self::publish_param_block_view_locked(&mut timeline, &root, frame_period_ms) {
                Ok(view) => {
                    drop(timeline);
                    self.emit(
                        "param_block_view_updated",
                        json!({"rootTrackId":root,"view":view}),
                    );
                }
                Err(error) => {
                    log::warn!("batch syllable analysis could not publish block view: {error}");
                }
            }
        }
        let value = if batched {
            json!({"results":values})
        } else {
            values.into_iter().next().unwrap_or(Value::Null)
        };
        batch_sink.response(json!({
            "version":1,
            "viewId":batch_sink.view_id,
            "id":batch_id,
            "ok":true,
            "value":value,
        }));
    }

    /// Remove the flight, commit the value, and build the response template.
    /// Returns None when there is no active flight (the request was superseded).
    fn settle_syllable_flight(
        &self,
        request: &SyllableAnalysisRequest,
        result: Result<Value, String>,
        publish_view: bool,
    ) -> Option<SettledSyllableFlight> {
        let key = (request.clip_id.clone(), request.take_id.clone());
        let superseded_waiters = self
            .superseded_syllables
            .lock_or_recover()
            .remove(&key)
            .unwrap_or_default();
        let flight = match self.syllable_flights.lock_or_recover().remove(&key) {
            Some(flight) => flight,
            None => {
                let stale_waiters = superseded_waiters
                    .into_iter()
                    .filter(|waiter| {
                        // 新请求的 waiter 仍在活跃 flight 里；这里只回执被替换掉
                        // 的那一批，避免同一个 id 收到两条终态。
                        !self
                            .syllable_flights
                            .lock_or_recover()
                            .get(&key)
                            .is_some_and(|active| {
                                active.waiters.iter().any(|current| {
                                    current.id == waiter.id
                                        && current.sink.view_id == waiter.sink.view_id
                                })
                            })
                    })
                    .collect::<Vec<_>>();
                return Some(SettledSyllableFlight {
                    waiters: Vec::new(),
                    superseded: stale_waiters,
                    response: json!({
                        "version":1,
                        "viewId":"", "id":0,
                        "ok":false,
                        "errorKind":"terminal",
                        "errorCode":null,
                        "error":"syllable analysis was superseded by a newer request",
                    }),
                    ok: false,
                });
            }
        };
        let outcome = match result {
            Err(error) => Err(format!("analysis_failed: {error}")),
            Ok(value) => self.commit_syllable_value_with(request, value, publish_view),
        };
        let (ok, value, error) = match outcome {
            Ok(value) => (true, value, None),
            Err(error) => (false, Value::Null, Some(error)),
        };
        // 过期身份不是"后端暂时忙"，而是这份结果已经被当前 Clip/Take 拒收。
        // 标成 terminal 以免前端持续自动重试；错误文案自身仍保留可诊断细节。
        let stale = error
            .as_deref()
            .is_some_and(|message| message.contains(STALE_SYLLABLE_ANALYSIS));
        let response = if ok {
            json!({
                "version":1,
                "viewId":"", "id":0,
                "ok":true,
                "value":value,
            })
        } else {
            let error = error.unwrap_or_else(|| "analysis_failed".into());
            let kind = if stale {
                "terminal"
            } else {
                crate::editor::classify_error(&error)
            };
            json!({
                "version":1,
                "viewId":"", "id":0,
                "ok":false,
                "errorKind":kind,
                "errorCode":crate::editor::errors::terminal_error_code(&error),
                "error":error,
            })
        };
        Some(SettledSyllableFlight {
            waiters: flight.waiters,
            superseded: superseded_waiters,
            response,
            ok,
        })
    }

    /// 校验并写入一份分析结果。任何身份变化都让结果作废，绝不覆盖新数据。
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn commit_syllable_value(
        &self,
        request: &SyllableAnalysisRequest,
        value: Value,
    ) -> Result<Value, String> {
        self.commit_syllable_value_with(request, value, true)
    }

    /// Same commit gate, optionally deferring the (expensive) block-view
    /// composition to the caller. Batch analysis commits every clip first and
    /// composes each root **once** at the end; a per-clip compose would make
    /// opening the block layer O(clips x visible blocks) again.
    pub(super) fn commit_syllable_value_with(
        &self,
        request: &SyllableAnalysisRequest,
        value: Value,
        publish_view: bool,
    ) -> Result<Value, String> {
        if self.closed.load(Ordering::Acquire) {
            return Err("editor session closed".into());
        }
        let parsed: SyllableAnalysisWorkerResult = serde_json::from_value(value)
            .map_err(|error| format!("invalid syllable analysis result: {error}"))?;
        if parsed.clip_id != request.clip_id || parsed.take_id != request.take_id {
            return Err(STALE_SYLLABLE_ANALYSIS.into());
        }
        // 空算法名/非法版本不能进工程：它会让下次 `is_current` 永远为假，
        // 前端又看到“未分析”，形成重复分析的闭环。worker 是纯计算，坏结果
        // 应在提交闸直接丢弃。
        if parsed.algorithm.is_empty()
            || parsed.algorithm_version == 0
            || parsed.source_spans_sec.len() > 20000
        {
            return Err("invalid syllable analysis result".into());
        }
        let (current_source, digest) = {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let clip = timeline
                .clips
                .iter()
                .find(|clip| clip.id == request.clip_id)
                .ok_or_else(|| format!("{STALE_SYLLABLE_ANALYSIS}: clip removed"))?;
            if clip.active_take().id != request.take_id {
                return Err(format!("{STALE_SYLLABLE_ANALYSIS}: active take changed"));
            }
            let current_source = clip
                .active_take()
                .source_path
                .as_deref()
                .or(clip.source_path.as_deref())
                .ok_or_else(|| format!("{STALE_SYLLABLE_ANALYSIS}: source removed"))?
                .to_owned();
            let digest = syllable_source_digest(
                &current_source,
                clip.active_take(),
                request.frame_period_ms,
            );
            (current_source, digest)
        };
        if current_source != request.source_path {
            return Err(format!("{STALE_SYLLABLE_ANALYSIS}: source changed"));
        }
        if digest != request.source_digest {
            return Err(format!("{STALE_SYLLABLE_ANALYSIS}: source digest changed"));
        }
        let spans = parsed.source_spans_sec.clone();
        if !parsed.analyzed || spans.is_empty() {
            // 分析没检出发声段时保留现有缓存；前端会按“无区间”回退整段。
            // 不把旧结果清空，避免一次 FCPE 缺席把已保存的块整片抹掉。
            return Self::syllable_reply(
                &request.clip_id,
                &request.take_id,
                None,
                request.source_window,
            );
        }
        let analysis = hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
            algorithm: parsed.algorithm,
            algorithm_version: parsed.algorithm_version,
            source_digest: request.source_digest.clone(),
            source_spans_sec: spans,
            analyzed_window_sec: parsed.analyzed_window_sec,
        };
        let mut timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let clip = timeline
            .clips
            .iter_mut()
            .find(|clip| clip.id == request.clip_id)
            .ok_or_else(|| format!("{STALE_SYLLABLE_ANALYSIS}: clip removed"))?;
        let take = clip
            .takes
            .iter_mut()
            .find(|take| take.id == request.take_id)
            .ok_or_else(|| format!("{STALE_SYLLABLE_ANALYSIS}: take removed"))?;
        if analysis.algorithm == hifishifter_kernel::game_onnx::GAME_ALGORITHM {
            let (a, b) = (request.source_window.0, request.source_window.1);
            hifishifter_kernel::param_blocks::merge_game_baseline(
                &mut take.game_block_baseline,
                &analysis.algorithm,
                analysis.algorithm_version,
                [a.min(b), a.max(b)],
                &analysis.source_spans_sec,
            );
        }
        take.syllable_analysis = Some(analysis.clone());
        let current_clip = clip.clone();
        let root = timeline
            .resolve_root_track_id(&current_clip.track_id)
            .unwrap_or_else(|| request.root_track_id.clone());
        let mut reply = Self::syllable_reply(
            &request.clip_id,
            &request.take_id,
            Some(&analysis),
            request.source_window,
        )?;
        reply["rootTrackId"] = json!(root);
        if publish_view {
            let view = Self::publish_param_block_view_locked(
                &mut timeline,
                &root,
                request.frame_period_ms,
            )?;
            reply["blockLayout"] = json!(view);
        }
        // Never take document.edits while holding self.timeline: workspace
        // projection uses edits -> timeline order. Keep the same lock order here
        // and update only the committed Take after releasing the timeline.
        drop(timeline);
        if let Some(document) = self.document() {
            let mut edits = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
            edits.take_syllables.insert(
                crate::state_channel::TakeSyllableKey {
                    clip_id: request
                        .clip_id
                        .strip_prefix(&self.namespace)
                        .unwrap_or(&request.clip_id)
                        .to_owned(),
                    take_id: request
                        .take_id
                        .strip_prefix(&self.namespace)
                        .unwrap_or(&request.take_id)
                        .to_owned(),
                },
                analysis.clone(),
            );
        }
        // Syllable boundaries are metadata: publish them without invalidating
        // the entire project's audio render after every completed Clip.
        self.syllable_revision.fetch_add(1, Ordering::AcqRel);
        self.mark_metadata_dirty();
        let mut event = reply.clone();
        event["sourcePath"] = json!(request.source_path);
        self.emit("clip_syllables_updated", event);
        if publish_view {
            let view = reply["blockLayout"].clone();
            if !view.is_null() {
                self.emit(
                    "param_block_view_updated",
                    json!({"rootTrackId":root,"view":view}),
                );
            }
        }
        Ok(reply)
    }

    /// Compose and store the block view for one root. The caller holds the
    /// timeline lock; batching uses this to publish exactly one view per root
    /// after every clip of the batch has been written.
    pub(super) fn publish_param_block_view_locked(
        timeline: &mut TimelineState,
        root: &str,
        frame_period_ms: f64,
    ) -> Result<Value, String> {
        let edits = timeline
            .params_by_root_track
            .get(root)
            .map(|params| params.param_block_edits.clone())
            .unwrap_or_default();
        let view = hifishifter_kernel::param_blocks::compose_param_block_view(
            timeline,
            root,
            &edits,
            frame_period_ms,
        )?;
        timeline.ensure_params_for_root(root);
        if let Some(params) = timeline.params_by_root_track.get_mut(root) {
            params.param_block_view = Some(view.clone());
        }
        Ok(json!(view))
    }

    fn syllable_reply(
        clip_id: &str,
        take_id: &str,
        analysis: Option<&hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis>,
        window: (f64, f64),
    ) -> Result<Value, String> {
        Ok(crate::editor::syllable_reply::syllable_reply_payload(
            clip_id, take_id, analysis, window,
        ))
    }

    /// 分析快照：与 `session.timeline` 的**唯一**差别是只保留本实例认领的 clip。
    ///
    /// 【为什么不再强制打开 `compose_enabled`】此前这里对手绘曲线所在的根轨强制
    /// `compose_enabled = true`，以便"关掉 Compose 也产出原线"。但
    /// `build_root_pitch_key` 把 `compose_enabled` 计入缓存键 ⇒ 分析产出的是
    /// compose=true 的键，而会话时间线算出的是 compose=false 的键，两者不符 ⇒
    /// `pitch_orig_key` 被反复清空 ⇒ 渲染门禁永远 `pending`（用户报障：关掉合成后
    /// 左下角一直"渲染中"）。现在"手绘曲线也算需要原线"这条规则落在**内核门禁**
    /// （`pitch_analysis::analysis::assembly_gate_open`）里，两个视图用同一份事实、
    /// 算出同一个键，因此不再需要这个会造成键漂移的绕过。
    pub(super) fn analysis_timeline(&self) -> TimelineState {
        let timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone();
        // 【不再按 `clip_ids` 过滤 —— 那条过滤正是自激渲染的一半】
        //
        // 旧实现只保留"被某条 region 认领"的 clip（`clip_ids` 是 region key → clip id
        // 的表）。而 `self.timeline` 本身就是**本实例的投影**：它由装配器产出，一条
        // item 一条 clip —— 认领不到 region 的 item 也在里面（它是一条无源占位）。
        // 于是两份投影的 clip 数不同（现场：显示 52 / 分析 50），而 `build_root_pitch_key`
        // 把无源占位也哈希进去 ⇒ 两份键永久不同 ⇒ 同一个 `pitch_orig_key` 槽位被两份
        // 投影轮流写 ⇒ 每次参数取数都失配 ⇒ 每次失配都整轨重组装 + 排一轮渲染。
        //
        // 现在两份投影消费**同一个集合**（"哪些 clip 参与分析"由内核的
        // `pitch_source_projection` 一处定义，无源占位在那里被排除），键因此在结构上
        // 相等，而不是"这次刚好相等"。
        // 倒放 clip **重新纳入分析**：分析读的是**正向完整源**（缓存键含源路径 + 文件
        // 签名 + 帧周期，不含消费窗口），倒放只发生在**装配期** ——
        // `pitch_analysis/schedule.rs` 与 `pitch_editing.rs` 在把曲线写入时间线帧时
        // 整体翻转。所以让倒放进分析是安全的：它读的还是同一份正向缓存，只是取窗口时
        // 镜像。此前把它排除是因为倒放被隔离（没有源可分析）；现在照常物化
        // （`ReversePolicy::Materialize`），排除反而会让它的 f0 全零 ⇒ 只剩气声。
        timeline
    }

    /// 把"这一轮变过的参考曲线"一次推给前端。
    ///
    /// 【为什么要主动推】插件此前**从不发** `clip_pitch_data`（全仓只有 App 侧有推送），
    /// 于是前端的参考线只能靠补取；补取的判据是"这条 clip 完全没有曲线"，一旦有了
    /// 一条**属于旧几何**的曲线，它就再也不补 —— 移动一次，线永久消失。App 与插件在
    /// 这件事上必须是同一份行为，判据也必须只有一份（见 `clip_pitch_data_needs_emit`）。
    ///
    /// 【为什么一次事件发全部】52 条 clip 一起移动是一个用户动作。逐条发 52 个事件，
    /// 前端要重渲染 52 次，IPC 也要多跑 52 趟；一次发完既省，也让"这次移动到底改了
    /// 什么"在日志里是一条可读的事实。
    /// 这条 clip 的参考曲线身份 `(geometry_key, emit_seq)`：与推送**共用**一个序号空间。
    ///
    /// 【为什么必须共用】补取（`get_clip_pitch_data`）与推送（`clip_pitch_data` 事件）
    /// 是同一份数据的两个通道，而前端的版本守卫只认得 `emit_seq`。补取的载荷此前
    /// **不带**这两个字段，于是：
    ///   * 一次晚到的补取可以无条件覆盖刚推送的新曲线（守卫对它完全失效）；
    ///   * 覆盖时把 `geometry_key` / `emit_seq` 一起写成 `undefined`，让**下一次**比较
    ///     也失效 —— 用户移动 / 拉伸 clip 之后参考线不更新，就是这个形状。
    ///
    /// 【规则】几何与内容都没变 ⇒ 直接复用上一次发出的身份（两次查表，零分配）；
    /// 变了 ⇒ 领一个新序号并记下来。于是补取**永远**返回当前这一代，而"这一代已经
    /// 发过"这件事也一并记在 `emitted_clip_pitch` 里 —— 下一轮推送不会重复发同一份。
    pub(crate) fn clip_pitch_emit_identity(
        &self,
        clip: &hifishifter_kernel::state::Clip,
    ) -> (u64, u64) {
        let key = hifishifter_kernel::pitch_clip::clip_pitch_emit_key(clip);
        let mut emitted = self.emitted_clip_pitch.lock_or_recover();
        if let Some(entry) = emitted.get(&clip.id) {
            if entry.key == key {
                return (key, entry.seq);
            }
        }
        let seq = self.clip_pitch_emit_seq.fetch_add(1, Ordering::AcqRel) + 1;
        emitted.insert(
            clip.id.clone(),
            crate::editor::session::EmittedClipPitch {
                key,
                seq,
                // 窗口由调用方在拿到曲线之后才知道；这里只是身份记录，窗口留给推送
                // 路径覆盖（它对同一个 id 会写入完整条目）。
                source_window: [clip.start_sec.max(0.0); 2],
            },
        );
        (key, seq)
    }

    pub(super) fn emit_clip_pitch_data_if_changed(&self) -> bool {
        let (payloads, built, unchanged, misses) = {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let fp = timeline.frame_period_ms();
            let mut previous = self.emitted_clip_pitch.lock_or_recover();
            let mut seq = self.clip_pitch_emit_seq.load(Ordering::Acquire);
            let (payloads, next, misses) =
                plan_clip_pitch_emit(&timeline, &previous, fp, &mut seq, |clip| {
                    hifishifter_kernel::pitch_clip::build_clip_pitch_curve(&timeline, clip, fp)
                });
            self.clip_pitch_emit_seq.store(seq, Ordering::Release);
            *previous = next;
            // 【三个数就把"每 clip 一行"说完了】built = 这一轮真的建出曲线并要发的；
            // unchanged = 几何与内容都没变、直接复用上次身份的；missed = 内容缓存还没好、
            // 下一轮要再试的。逐条明细在 `build_clip_pitch_curve` 的 trace 里。
            let built = payloads.len();
            let unchanged = timeline.clips.len().saturating_sub(built + misses);
            (payloads, built, unchanged, misses)
        };
        hifishifter_kernel::pass_summary!(
            "pitch:emit",
            built = built,
            unchanged = unchanged,
            missed = misses,
        );
        if payloads.is_empty() {
            return false;
        }
        let count = payloads.len();
        let value = serde_json::json!({
            "payloads": payloads
                .into_iter()
                .map(|(curve, geometry_key, emit_seq)| {
                    serde_json::json!({
                        "clip_id": curve.clip_id,
                        "curve_start_sec": curve.curve_start_sec,
                        "source_window_sec": curve.source_window_sec,
                        "midi_curve": curve.midi_curve,
                        "frame_period_ms": curve.frame_period_ms,
                        "geometry_key": geometry_key,
                        "emit_seq": emit_seq,
                    })
                })
                .collect::<Vec<_>>(),
        });
        self.emit("clip_pitch_data", value);
        log::debug!("[pitch:emit] pushed {count} clip curve(s) in one event");
        true
    }

    /// 原分析实现可取消/join；每会话持有自己的worker，不推进全局generation。
    pub(super) fn schedule_analysis(&self) {
        if self.closed.load(Ordering::Acquire) || !self.loaded.lock_or_recover().initialized {
            return;
        }
        // 【内容换代不再在这里判】见 `crate::state::ClipContentIdentity`：代次由
        // **发布方**（ARA 模型的 `content_version`、Capture 的指纹表）写进内容身份，
        // 随装配/装载一起发布。此前这里按 `clip.source_path` 去 `edit_sources` 里找
        // 对应 PCM 来推代次 —— 而这条时间线的 `source_path` 已经是**物化分析副本的
        // 文件路径**，永远查不到，于是整段逻辑从未生效；留着它只会变成"第二个代次
        // 来源"，与发布方算出的值打架。内容变了 ⇒ 身份变了 ⇒ 内容键变了 ⇒ 缓存自然
        // miss 并重分析，不需要第二处判据。
        let mut workers = self.analysis_workers.lock_or_recover();
        let mut pending = Vec::new();
        for worker in workers.drain(..) {
            if worker.is_finished() {
                let _ = worker.join();
            } else {
                pending.push(worker);
            }
        }
        pending.extend(
            hifishifter_kernel::pitch_clip::schedule_clip_pitch_jobs_scoped(
                &self.analysis_timeline(),
                &self.analysis_sender,
                self.analysis_cancel.clone(),
            ),
        );
        *workers = pending;
    }

    /// 是否有分析 worker 仍在跑。
    ///
    /// 【用途】把"分析在途（等就是了）"与"原线永远不会产出（再等也没用）"分开。
    /// 只看时间会把几分钟素材的**正常**慢分析误判成不收敛；只看这个布尔又会把
    /// "worker 刚结束、结果还在通道里"的瞬间误判成死局。两者结合才既不过早放弃、
    /// 也不无限空转。
    pub(super) fn analysis_in_flight(&self) -> bool {
        self.analysis_workers
            .lock_or_recover()
            .iter()
            .any(|worker| !worker.is_finished())
    }

    /// 原设备worker负责的ClipPitchReady现在由本实例actor接收，不创建cpal设备。
    pub(super) fn refresh_analysis(&self) -> bool {
        let updates = self
            .analysis_updates
            .lock_or_recover()
            .try_iter()
            .collect::<Vec<_>>();
        let mut roots = std::collections::BTreeSet::new();
        {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            for update in updates {
                if let hifishifter_kernel::engine_command::EngineCommand::ClipPitchReady {
                    clip_id,
                } = update
                {
                    if let Some(clip) = timeline.clips.iter().find(|c| c.id == clip_id) {
                        if let Some(root) = timeline.resolve_root_track_id(&clip.track_id) {
                            roots.insert(root);
                        }
                    }
                }
            }
            for root in &roots {
                if let Some(params) = timeline.params_by_root_track.get_mut(root) {
                    // 【"要重新组装"不再用内容键表达】见 `OriginalPitchState`：内容键
                    // 只回答"手上的曲线描述的是不是这份内容"。一条 clip 的分析刚回来
                    // 要的是**重新组装**（布局键），不是把整条根线打回"未组装"——
                    // 后者会让渲染门禁为一次纯增量更新等待整轮分析。
                    if params.pitch_orig_key.is_some() && !params.pitch_orig.is_empty() {
                        // 曲线留着、只丢布局键 ⇒ 推导出来的状态是 `Stale`。
                        hifishifter_kernel::editor::pitch_ledger::invalidate_layout(params);
                    } else {
                        // 从来没有组装成功过 ⇒ 内容键保持空 ⇒ `Absent`，门禁照常等。
                        params.pitch_orig_key = None;
                    }
                    params.dyn_orig_key = None;
                }
            }
        }
        if roots.is_empty() {
            return false;
        }
        self.complete_cached_analysis();
        // 保存冷恢复没有本地generation，原线完成仍须重应用，不能永久沿旧源F0快照。
        true
    }

    /// 插件私有、宿主表达不到的逐片段状态：音节缓存 + MIDI 角色/试听。
    ///
    /// 【为什么要合成一个入口】两者都必须在**每一次**时间线重建后重新播种，而重建
    /// 有三条路径（首次加载、音频迟到、清单几何刷新）。分开写就一定会漏一条 ——
    /// MIDI 角色的漏点正是"把 MIDI Take 转成音高参考块，刷新后又变回 MIDI Take"。
    pub(super) fn restore_plugin_clip_state(
        &self,
        edits: &crate::state_channel::EditState,
        timeline: &mut TimelineState,
    ) {
        self.restore_take_syllables(edits, timeline);
        edits.apply_midi_settings(timeline);
    }

    pub(super) fn restore_take_syllables(
        &self,
        edits: &crate::state_channel::EditState,
        timeline: &mut TimelineState,
    ) {
        let frame_period_ms = timeline.frame_period_ms();
        for clip in &mut timeline.clips {
            let canonical_id = clip.id.strip_prefix(&self.namespace).unwrap_or(&clip.id);
            let window = clip_audible_window(clip);
            for take in &mut clip.takes {
                let key = crate::state_channel::TakeSyllableKey {
                    clip_id: canonical_id.to_owned(),
                    take_id: take
                        .id
                        .strip_prefix(&self.namespace)
                        .unwrap_or(&take.id)
                        .to_owned(),
                };
                let legacy = crate::state_channel::TakeSyllableKey {
                    clip_id: clip.id.clone(),
                    take_id: take.id.clone(),
                };
                let source = take
                    .source_path
                    .as_deref()
                    .or(clip.source_path.as_deref())
                    .unwrap_or_default();
                let digest = syllable_source_digest(source, take, frame_period_ms);
                // Persisted authority first; validate source identity and window.
                take.syllable_analysis = edits
                    .take_syllables
                    .get(&key)
                    .or_else(|| edits.take_syllables.get(&legacy))
                    .or(take.syllable_analysis.as_ref())
                    .filter(|a| a.is_current_for_window(&digest, window))
                    .cloned();
            }
        }
    }

    /// 几何事务之后按新布局**立刻**重组装原线（不等 GUI 轮询）。
    ///
    /// 【为什么需要它】重组装此前只由 `get_param_frames`（前端轮询）驱动。参数面板
    /// 没打开时，移动 / 拉伸一个 item 不会更新原线 —— 用户看到"线不动"，而渲染用的
    /// 参考 F0 也停在旧布局。几何事务是"布局变了"这个事实的唯一产出点，所以组装必须
    /// 挂在它后面，而不是挂在"有人来读参数"后面。
    ///
    /// 【为什么逐根走 `refresh_analysis_baseline_for_root`】那条函数已经负责三件事：
    /// 把宿主根映射回本会话的命名空间、调用组装器、把结果发布成文档基线。再写一份
    /// 就是第二套语义。
    pub(super) fn reassemble_pitch_after_geometry(
        &self,
        roots: &std::collections::BTreeSet<String>,
    ) {
        if roots.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        for host_root in roots {
            self.refresh_analysis_baseline_for_root(host_root, "pitch");
        }
        let elapsed = started.elapsed();
        let frames = {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            timeline.target_param_frames(timeline.frame_period_ms())
        };
        // 【读数口径】正常一轮是"几十微秒到几毫秒"；超过 8 ms 说明这条根很大或缓存
        // 大面积未命中 —— 那正是下一次"移动一个 item 卡一下"要解释的东西。
        let level = if elapsed.as_millis() >= 8 {
            log::Level::Warn
        } else {
            log::Level::Debug
        };
        hifishifter_kernel::log_limiter::emit_limited_key(
            level,
            "pitch.assemble.geometry",
            format_args!(
                "[pitch:assemble] reason=geometry roots={} frames={frames} elapsed_ms={}",
                roots.len(),
                elapsed.as_millis()
            ),
        );
    }

    /// 读参数前保证分析基线已经按当前 clip 布局重组装。
    ///
    /// 内容分析按源文件缓存；移动/分割/裁剪只改布局，因此这里只做同步拼装，
    /// 不重跑 F0。拼装结果变化才发布基线（不会触发捕获）。
    pub(super) fn refresh_analysis_baseline_for_root(&self, host_root: &str, param: &str) {
        if param != "pitch" && param != "dyn" {
            return;
        }
        let preferred = format!("{}{host_root}", self.namespace);
        let root = {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            if timeline.tracks.iter().any(|track| track.id == preferred) {
                preferred
            } else if timeline.tracks.iter().any(|track| track.id == host_root) {
                host_root.to_owned()
            } else {
                return;
            }
        };
        // 【读数口径：先记"这一根的身份"，跑完再比】三个键就是这份基线的全部身份
        // （曲线是它们的纯函数）。取数路径每次都会走到这里，而下面那一步要**整份
        // 克隆** `TrackParamsState`（含各条整长曲线）再交给 `publish_baseline` 做
        // 逐帧比较 —— 稳态下那是纯白烧，且与工程长度成正比。键没变就直接返回。
        let identity = |timeline: &hifishifter_kernel::state::TimelineState| {
            timeline.params_by_root_track.get(&root).map(|params| {
                (
                    params.pitch_orig_key.clone(),
                    params.pitch_layout_key.clone(),
                    params.dyn_orig_key.clone(),
                )
            })
        };
        let before = {
            identity(
                &self
                    .timeline
                    .lock_or_recover_ranked(crate::sync::LockRank::Timeline),
            )
        };
        if param == "pitch" {
            hifishifter_kernel::pitch_analysis::maybe_schedule_pitch_orig(&self.timeline, &root);
        }
        if param == "dyn" {
            hifishifter_kernel::pitch_analysis::maybe_schedule_dyn_orig(
                &self.timeline,
                &root,
                hifishifter_kernel::gain::GainScope::HostOwned,
            );
        }
        let after = {
            identity(
                &self
                    .timeline
                    .lock_or_recover_ranked(crate::sync::LockRank::Timeline),
            )
        };
        let Some((pitch_key, layout_key, dyn_key)) = after.as_ref() else {
            return;
        };
        // 【两个条件都成立才能跳过】时间线里的基线没变 **且** 文档里已经是这一份。
        // 只比前一个会在冷恢复的第一帧出错：那时时间线的键早就对了，文档的基线表
        // 还是空的 —— 跳过这一次，`baseline_is_ready` 就永远为假，界面永久停在
        // "分析未完成"。
        let document_in_sync = self.document().is_none_or(|document| {
            document.baseline_identity_matches(
                host_root,
                pitch_key.as_deref(),
                layout_key.as_deref(),
                dyn_key.as_deref(),
            )
        });
        if before == after && document_in_sync {
            return;
        }
        // 【发布的是"分析原线 + 布局键"，不是显示数组】`params.pitch_orig` 由组装器
        // 从内容缓存组装（与用户编辑无关）；`pitch_edit` 不参与（`from_params` 不读它）。
        //
        // 【布局键不再在这里盖】上一轮这里是 `.with_layout(layout)`，而 `layout` 是
        // **从当前时间线现算**的 —— 于是"曲线是按旧布局组装的"被写成了"就是当前布局"，
        // 文档侧的 `baseline_for` 认定它已就绪，重组装永久被短路。现在键只有一个来源：
        // 组装器写进 `params.pitch_layout_key` 的那一个，`from_params` 原样搬运。
        let snapshot = {
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            timeline.params_by_root_track.get(&root).cloned()
        };
        if let (Some(params), Some(document)) = (snapshot, self.document()) {
            if params.pitch_orig_key.is_some() || params.dyn_orig_key.is_some() {
                document.publish_baseline(
                    host_root,
                    hifishifter_kernel::editor::param_authority::RootBaseline::from_params(&params),
                );
            }
        }
    }

    pub(super) fn note_authority_step(&self) {
        let Some(document) = self.document() else {
            return;
        };
        let Some(post) = document.snapshot_edit_state() else {
            return;
        };
        // 宿主模式：TimelineHistory 不参与（位置恒 0，本地快照无用）；只更新 ParamHistory。
        let position = if self.host_history_enabled() {
            None
        } else {
            Some(self.history.lock_or_recover().position)
        };
        let mut history = document.param_history.lock_or_recover();
        history.note_write(post.clone());
        if let Some(position) = position {
            history.set_local_snapshot(position, post);
        }
    }
}
/// 这一轮要推送的参考曲线：(曲线, 几何指纹, 推送序号)。
type ClipPitchPayload = (hifishifter_kernel::pitch_clip::ClipPitchCurve, u64, u64);

/// 规划一次 `clip_pitch_data` 推送。
///
/// 【为什么抽成纯函数】这条链上有两个互相独立、都会让参考线永久消失的判据：
///
///   1. **cache miss 不算发出** —— `build_clip_pitch_curve` 在内容缓存未命中时
///      返回 `None`（分析还没跑完）。旧实现无条件把指纹记成"已发"，于是等缓存
///      可用时这一轮被跳过，参考线永久空白（现场 54 条 clip 全部如此）。
///   2. **只有真的构建出来才推进身份** —— 未命中时**不**写回 `next`，下一次事件
///      会重新尝试。
///
/// 把它做成 `&TimelineState + &HashMap + 闭包` 的纯函数之后，两条判据都能被
/// 逐值断言，而不必拉起一个真实的 `EditorSession`。
fn plan_clip_pitch_emit<F>(
    timeline: &hifishifter_kernel::state::TimelineState,
    previous: &HashMap<String, crate::editor::session::EmittedClipPitch>,
    frame_period_ms: f64,
    next_seq: &mut u64,
    mut build: F,
) -> (
    Vec<ClipPitchPayload>,
    HashMap<String, crate::editor::session::EmittedClipPitch>,
    usize,
)
where
    F: FnMut(
        &hifishifter_kernel::state::Clip,
    ) -> Option<hifishifter_kernel::pitch_clip::ClipPitchCurve>,
{
    let mut payloads = Vec::new();
    let mut next = HashMap::with_capacity(timeline.clips.len());
    let mut misses = 0usize;
    for clip in &timeline.clips {
        let key = hifishifter_kernel::pitch_clip::clip_pitch_emit_key(clip);
        if let Some(entry) = previous.get(&clip.id).copied() {
            if entry.key == key {
                // 几何与内容都没变 ⇒ 不发，但身份必须留着。
                next.insert(clip.id.clone(), entry);
                continue;
            }
        }
        match build(clip) {
            Some(curve) => {
                let seq = {
                    *next_seq += 1;
                    *next_seq
                };
                next.insert(
                    clip.id.clone(),
                    crate::editor::session::EmittedClipPitch {
                        key,
                        seq,
                        source_window: curve.source_window_sec,
                    },
                );
                payloads.push((curve, key, seq));
            }
            None => {
                // 【cache miss 不算发出】见上面的说明：不写入 `next`，下一轮再试。
                misses += 1;
            }
        }
    }
    let _ = frame_period_ms;
    (payloads, next, misses)
}

#[cfg(test)]
mod clip_pitch_emit_tests {
    use super::*;
    use hifishifter_kernel::pitch_clip::ClipPitchCurve;
    use hifishifter_kernel::state::{Clip, TimelineState};

    fn clip(id: &str, start: f64, length: f64) -> Clip {
        serde_json::from_value(serde_json::json!({
            "id": id,
            "track_id": "root",
            "name": id,
            "start_sec": start,
            "length_sec": length,
        }))
        .expect("clip fixture")
    }

    fn timeline(clips: Vec<Clip>) -> TimelineState {
        serde_json::from_value(serde_json::json!({
            "tracks": [],
            "clips": clips,
            "bpm": 120.0,
            "project_sec": 60.0,
        }))
        .expect("timeline fixture")
    }

    fn curve(clip: &Clip) -> ClipPitchCurve {
        ClipPitchCurve {
            clip_id: clip.id.clone(),
            curve_start_sec: clip.start_sec,
            source_window_sec: [clip.start_sec, clip.start_sec + clip.length_sec],
            midi_curve: vec![60.0, 61.0],
            frame_period_ms: 5.0,
        }
    }

    /// **cache miss 不算发出**：第一轮构建不出来时，第二轮必须还能再试一次。
    ///
    /// 【为什么这是问题一的根因】旧实现无条件把指纹写进"已发出"表，于是分析
    /// 完成、缓存可用之后这一轮被跳过 —— 现场 54 条 clip 全部命中 cache miss，
    /// 参考线从此永久空白。
    #[test]
    fn a_cache_miss_does_not_mark_the_curve_as_sent() {
        let timeline = timeline(vec![clip("a", 0.0, 1.0)]);
        let mut seq = 0u64;
        let (payloads, next, misses) =
            plan_clip_pitch_emit(&timeline, &HashMap::new(), 5.0, &mut seq, |_| None);
        assert!(payloads.is_empty(), "构建不出来就不得发送");
        assert_eq!(misses, 1);
        assert!(
            next.is_empty(),
            "未命中不得留下身份：留下就等于宣布已经发过"
        );

        // 第二轮：缓存可用。因为上一轮没记账，这一次必须真的发出去。
        let (payloads, next, misses) =
            plan_clip_pitch_emit(&timeline, &next, 5.0, &mut seq, |clip| Some(curve(clip)));
        assert_eq!(payloads.len(), 1, "缓存可用之后必须补发");
        assert_eq!(misses, 0);
        assert_eq!(next.get("a").map(|entry| entry.seq), Some(1));
    }

    /// 几何没变 ⇒ 不重算、不发送，但身份必须原样保留。
    #[test]
    fn an_unchanged_clip_is_not_rebuilt() {
        let timeline = timeline(vec![clip("a", 0.0, 1.0)]);
        let mut seq = 7u64;
        let (_, first, _) =
            plan_clip_pitch_emit(&timeline, &HashMap::new(), 5.0, &mut seq, |clip| {
                Some(curve(clip))
            });
        let mut built = 0usize;
        let (payloads, second, _) =
            plan_clip_pitch_emit(&timeline, &first, 5.0, &mut seq, |clip| {
                built += 1;
                Some(curve(clip))
            });
        assert_eq!(built, 0, "指纹没变就不该再构建一次曲线");
        assert!(payloads.is_empty());
        assert_eq!(second.get("a"), first.get("a"));
        assert_eq!(seq, 8, "没有新载荷就不该消耗序号（首轮已经用掉 7）");
    }

    /// 52 条里只改 1 条 ⇒ 只发 1 条（不是每次全量重发）。
    #[test]
    fn only_the_changed_clip_is_pushed() {
        let clips: Vec<Clip> = (0..52)
            .map(|index| clip(&format!("c{index}"), index as f64, 1.0))
            .collect();
        let before = timeline(clips);
        let mut seq = 0u64;
        let (_, emitted, _) =
            plan_clip_pitch_emit(&before, &HashMap::new(), 5.0, &mut seq, |clip| {
                Some(curve(clip))
            });
        assert_eq!(emitted.len(), 52);

        // 只有第 7 条被拉伸。
        let mut after = before.clone();
        after.clips[7].length_sec = 2.0;
        let (payloads, next, _) =
            plan_clip_pitch_emit(&after, &emitted, 5.0, &mut seq, |clip| Some(curve(clip)));
        assert_eq!(payloads.len(), 1, "只该发变过的那一条");
        assert_eq!(payloads[0].0.clip_id, "c7");
        assert_eq!(next.len(), 52, "未变的 51 条身份必须保留");
        assert_eq!(
            next.get("c7").map(|entry| entry.source_window),
            Some([7.0, 9.0])
        );
    }

    /// 序号必须单调：同一轮里两条 clip 各拿一个不同的号。
    #[test]
    fn emit_sequence_is_monotonic_within_a_round() {
        let timeline = timeline(vec![clip("a", 0.0, 1.0), clip("b", 2.0, 1.0)]);
        let mut seq = 0u64;
        let (payloads, _, _) =
            plan_clip_pitch_emit(&timeline, &HashMap::new(), 5.0, &mut seq, |clip| {
                Some(curve(clip))
            });
        assert_eq!(payloads.len(), 2);
        assert!(
            payloads[0].2 < payloads[1].2,
            "同一轮的两条载荷序号必须递增"
        );
        assert_eq!(seq, 2);
    }
}
