//! `EditorSession` 的 **分析域命令**：音高分析调度与基线刷新、音节分析提交、
//! 参数权威代次（authority step）、自动音高写回（auto pitch write）、淡变读数。
//!
//! 【为什么单独一个文件】分析在途状态（pending）与渲染门禁的握手是会话里
//! 最精细的协调（判据见方法注释）。方法自 `session.rs` 的巨型 `impl` 块机械
//! 搬家而来 —— 会话语义不动。

use super::*;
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
        let timeline = self.timeline.lock_or_recover();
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
            let mut timeline = self.timeline.lock_or_recover();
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
        // 布局键必须取自**这一轮组装所用的**时间线：它与文档侧的键只差命名空间前缀，
        // 而 `build_root_pitch_layout_key` 已经把前缀剥掉（见 `clip_layout_identity`）。
        let layout_keys = {
            let timeline = analysis.lock_or_recover();
            roots
                .iter()
                .map(|root| {
                    (
                        root.clone(),
                        hifishifter_kernel::pitch_analysis::build_root_pitch_layout_key(
                            &timeline, root,
                        ),
                    )
                })
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let params = analysis.into_inner().unwrap().params_by_root_track;
        // 【T1 / T7：分析完成只写**基线层**】旧实现把 pitch_orig / pitch_edit 直接写进
        // 显示时间线，再走"用户提交"漏斗回写文档 —— 于是"分析完成"被捕获成一次
        // 用户编辑（R5），未编辑帧被当成用户输入固化。现在它只发布基线：
        // 显示由合成产生，捕获只认编辑域的差分。
        // 【采集会话没有宿主文档】显示时间线就是权威：分析结果直接落进去，
        // 绝不能走"文档基线 + 合成"（那条路径要求一份宿主时间线）。
        if self.is_capture() {
            let mut timeline = self.timeline.lock_or_recover();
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
            let Some(layout) = layout_keys.get(root) else {
                continue;
            };
            changed |= document.publish_baseline(
                &host_root,
                hifishifter_kernel::editor::param_authority::RootBaseline::from_params(next)
                    .with_layout(layout.clone()),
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
        }
        if written > 0 {
            log::info!("[pitch] auto-wrote the take pitch envelope of {written} clip(s)");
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
        let timeline = self.timeline.lock_or_recover();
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
    pub(in crate::editor) fn begin_syllable_analysis(
        &self,
        clip_id: &str,
        id: u64,
        sink: &UiSink,
    ) -> Result<Option<SyllableAnalysisRequest>, String> {
        let timeline = self.timeline.lock_or_recover();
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
        // 音节分析要真的读这条 PCM：**尚未授权**在这里不能当成"再等等"——
        // worker 一旦拿到路径就会去解文件。所以只有 `Ready` 放行。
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
            sink.response(
                json!({"version":1,"viewId":sink.view_id,"id":id,"ok":true,"value":value}),
            );
            return Ok(None);
        }
        {
            let mut flights = self.syllable_flights.lock_or_recover();
            if let Some(flight) = flights.get_mut(&key) {
                // 同一份源、同一分析版本才允许挂到在途任务；源换了就代表旧结果
                // 已经无意义，必须让旧提交闸失效并重新分析。
                if flight.source_path == source_path && flight.source_digest == source_digest {
                    if !flight
                        .waiters
                        .iter()
                        .any(|waiter| waiter.id == id && waiter.sink.view_id == sink.view_id)
                    {
                        flight.waiters.push(SyllableAnalysisWaiter {
                            id,
                            sink: sink.clone(),
                        });
                    }
                    return Ok(None);
                }
                // 旧快照在途时源已换：只回错误会让前端永远等不到新结果。
                // 先移除旧在途记录（其提交会因身份对不上而作废），再为当前源
                // 重新冻结一份请求，完成“最后一次请求获胜”。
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
                }],
            },
        );
        Ok(Some(request))
    }

    /// 把一次慢车道分析结果送回 actor。
    ///
    /// 【为什么走专用 Job】它是“计算完成”而不是“用户编辑”，不能借用普通请求队列
    /// 的票据推进；同时必须排在已经到达的编辑之后，提交时才能看到最新时间线。
    pub(in crate::editor) fn request_syllable_commit(
        self: &Arc<Self>,
        request: &SyllableAnalysisRequest,
        result: Result<Value, String>,
    ) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        // 队列满/会话正忙时不能把完成消息丢掉：丢掉就意味着前端那条 promise
        // 永远等不到回执。用阻塞 send 交给 actor；actor 一定在消费（不会在
        // worker 上等待自己），而慢车道串行保证这里只有一个提交者。
        let _ = self.queue.send(Job::SyllableAnalysis(Box::new(
            SyllableAnalysisCompletion {
                request: request.clone(),
                result,
            },
        )));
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
    pub(super) fn commit_syllable_analysis(&self, completion: SyllableAnalysisCompletion) {
        if self.closed.load(Ordering::Acquire) {
            self.fail_pending_syllable_analyses(&crate::editor::errors::DOCUMENT_CLOSED.error());
            return;
        }
        let SyllableAnalysisCompletion { request, result } = completion;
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
                for waiter in stale_waiters {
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
                return;
            }
        };
        let outcome = match result {
            Err(error) => Err(format!("analysis_failed: {error}")),
            Ok(value) => self.commit_syllable_value(&request, value),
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
        // 被后一份快照取代的只有“旧请求”的 waiter。当前 flight 的 waiter 才
        // 拿得到真实结果；旧 waiter 必须收到明确的终态，且不能把旧结果当成
        // 当前请求的成功。
        for waiter in superseded_waiters {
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
        // 在途表已在上方原子移除，再回执：前端收到 ok 后立刻刷新时，
        // 不会撞上旧的“正在分析”表项并被误判为新的并发请求。
        if flight.waiters.is_empty() {
            return;
        }
        let response = if ok {
            json!({
                "version":1,
                "viewId":"", "id":0,
                "ok":true,
                "value":value,
            })
        } else {
            let error = error.clone().unwrap_or_else(|| "analysis_failed".into());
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
        for waiter in flight.waiters {
            let mut response = response.clone();
            if let Some(object) = response.as_object_mut() {
                object.insert("viewId".into(), json!(waiter.sink.view_id));
                object.insert("id".into(), json!(waiter.id));
            }
            waiter.sink.response(response);
            if ok {
                waiter.sink.event(json!({
                    "version":1,
                    "viewId":waiter.sink.view_id,
                    "event":"plugin_host_changed",
                    "payload":{"version":self.host_version.load(Ordering::Acquire)},
                }));
            }
        }
    }

    /// 校验并写入一份分析结果。任何身份变化都让结果作废，绝不覆盖新数据。
    pub(super) fn commit_syllable_value(
        &self,
        request: &SyllableAnalysisRequest,
        value: Value,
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
            let timeline = self.timeline.lock_or_recover();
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
        let mut timeline = self.timeline.lock_or_recover();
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
        let edits = timeline
            .params_by_root_track
            .get(&root)
            .map(|params| params.param_block_edits.clone())
            .unwrap_or_default();
        let view = hifishifter_kernel::param_blocks::compose_param_block_view(
            &timeline,
            &root,
            &edits,
            request.frame_period_ms,
        )?;
        timeline.ensure_params_for_root(&root);
        timeline
            .params_by_root_track
            .get_mut(&root)
            .unwrap()
            .param_block_view = Some(view.clone());
        let mut reply = Self::syllable_reply(
            &request.clip_id,
            &request.take_id,
            Some(&analysis),
            request.source_window,
        )?;
        reply["rootTrackId"] = json!(root);
        reply["blockLayout"] = json!(view);
        // Never take `document.edits` while holding `self.timeline`: workspace
        // projection uses edits -> timeline order. Keep the same lock order here
        // and update only the committed Take after releasing the timeline.
        drop(timeline);
        if let Some(document) = self.document() {
            let mut edits = document.edits.lock_or_recover();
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
        let view = reply["blockLayout"].clone();
        if !view.is_null() {
            self.emit(
                "param_block_view_updated",
                json!({"rootTrackId":root,"view":view}),
            );
        }
        Ok(reply)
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
        let timeline = self.timeline.lock_or_recover().clone();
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
    pub(super) fn emit_clip_pitch_data_if_changed(&self) -> bool {
        let payloads: Vec<hifishifter_kernel::pitch_clip::ClipPitchCurve> = {
            let timeline = self.timeline.lock_or_recover();
            let fp = timeline.frame_period_ms();
            let mut previous = self.emitted_clip_pitch.lock_or_recover();
            let mut payloads = Vec::new();
            let mut next = HashMap::with_capacity(timeline.clips.len());
            for clip in &timeline.clips {
                let key = hifishifter_kernel::pitch_clip::clip_pitch_emit_key(clip);
                if previous.get(&clip.id) != Some(&key) {
                    if let Some(curve) = hifishifter_kernel::pitch_clip::build_clip_pitch_curve(
                        &timeline, clip, fp,
                    ) {
                        payloads.push(curve);
                    }
                }
                next.insert(clip.id.clone(), key);
            }
            *previous = next;
            payloads
        };
        if payloads.is_empty() {
            return false;
        }
        let count = payloads.len();
        let value = serde_json::json!({
            "payloads": payloads
                .into_iter()
                .map(|curve| {
                    serde_json::json!({
                        "clip_id": curve.clip_id,
                        "curve_start_sec": curve.curve_start_sec,
                        "source_window_sec": curve.source_window_sec,
                        "midi_curve": curve.midi_curve,
                        "frame_period_ms": curve.frame_period_ms,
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
            let mut timeline = self.timeline.lock_or_recover();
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
                    params.pitch_orig_key = None;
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
            let timeline = self.timeline.lock_or_recover();
            if timeline.tracks.iter().any(|track| track.id == preferred) {
                preferred
            } else if timeline.tracks.iter().any(|track| track.id == host_root) {
                host_root.to_owned()
            } else {
                return;
            }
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
        // 【发布的是"分析原线 + 布局键"，不是显示数组】`params.pitch_orig` 由
        // `maybe_schedule_pitch_orig` 从内容缓存组装（与用户编辑无关）；`pitch_edit`
        // 不参与（`from_params` 不读它）。布局键让文档侧的 `baseline_for` 在布局
        // 未变时直接复用、变了就重建 —— 旧实现没有这个键，于是"就绪"变成一次性状态。
        let snapshot = {
            let timeline = self.timeline.lock_or_recover();
            timeline
                .params_by_root_track
                .get(&root)
                .cloned()
                .map(|params| {
                    let layout = hifishifter_kernel::pitch_analysis::build_root_pitch_layout_key(
                        &timeline, &root,
                    );
                    (params, layout)
                })
        };
        if let (Some((params, layout)), Some(document)) = (snapshot, self.document()) {
            if params.pitch_orig_key.is_some() || params.dyn_orig_key.is_some() {
                document.publish_baseline(
                    host_root,
                    hifishifter_kernel::editor::param_authority::RootBaseline::from_params(&params)
                        .with_layout(layout),
                );
            }
        }
    }

    pub(super) fn authority_step_snapshot(
        &self,
    ) -> Option<hifishifter_kernel::editor::param_authority::ParamAuthority> {
        self.document()
            .map(|document| document.authority_snapshot())
    }

    pub(super) fn note_authority_step(&self) {
        let Some(authority) = self.authority_step_snapshot() else {
            return;
        };
        let position = self.history.lock_or_recover().position;
        self.authority_history
            .lock_or_recover()
            .insert(position, authority);
        if let Some(document) = self.document() {
            let blocks = document.edits.lock_or_recover().param_block_edits.clone();
            self.block_edit_history
                .lock_or_recover()
                .insert(position, blocks);
        }
    }
}
