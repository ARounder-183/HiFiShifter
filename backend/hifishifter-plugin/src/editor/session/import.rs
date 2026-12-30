//! `EditorSession` 的 **装载/导入域命令**：文档装配（`ensure_loaded`）、capture
//! 时间线装载、素材路径物化、ID 重写、宿主事实投影、导入就绪播报。
//!
//! 【为什么单独一个文件】装载是"宿主模型 → TimelineState"的单向累积路径
//! （判据见 `docs/host-extension-boundary.md`）。方法自 `session.rs` 的巨型
//! `impl` 块机械搬家而来 —— 会话语义不动。

use super::*;

/// "等一次组装"的预算（毫秒）。
///
/// 【为什么是 3 秒】正常的一轮组装在 20~120 ms 内完成（见 `should_defer_assembly`
/// 的既有取舍），而现场那种"永远不收敛"的形状是以**十秒**计的。3 秒足够覆盖一次
/// 正常的延迟组装，又能在用户还盯着那条线的时候就把读数翻出来。
pub(crate) const ASSEMBLY_PENDING_BUDGET_MS: u64 = 3_000;

/// 墙钟毫秒（只用于"等了多久"这类读数）。
///
/// 【为什么可以用墙钟】它只回答"这次等待是不是已经超过预算"，而超预算的后果是
/// "保留旧键、记一条 warn" —— 一次校时跳变最多让某次等待提前或延后结束一次，
/// 不会改变数据。反过来，进程内单调钟在这里不可用：它从 0 起算，于是"多久"在
/// 进程刚起来的那三秒里恒为 0，边界条件根本到不了（连测试都无法构造）。
pub(crate) fn session_now_ms() -> u64 {
    hifishifter_host_link::now_ms()
}

impl EditorSession {
    /// 把文档（宿主 id 空间）的根参数装进本会话（UI id 空间）的时间线。
    ///
    /// 【为什么必须映射而不是整份替换】文档的根键是 `track`，本会话的是
    /// `{namespace}track`（见 `rewrite_ids`）。直接赋值会让根凭空消失：分析轮次
    /// 找不到它、`pitch_orig_key` 永远是 None，界面停在"在分析"。
    pub(super) fn install_document_params(
        &self,
        timeline: &mut TimelineState,
        params: &std::collections::BTreeMap<String, TrackParamsState>,
    ) {
        let live = timeline
            .tracks
            .iter()
            .map(|track| track.id.clone())
            .collect::<std::collections::BTreeSet<_>>();
        // 【锁序：timeline → pitch_assembly_pending】后者只在这里被取，永不回头取
        // timeline，因此不存在反向路径。它也不跨任何宿主调用。
        let mut pending = self.pitch_assembly_pending.lock_or_recover();
        // 【为什么是逐根补丁而不是整表替换】合成视图只包含"这一轮算得出来"的根
        // （缺基线的根会被跳过）。整表替换会把缺席的根**直接删掉**，界面上的那条
        // 参数线随之消失 —— 用户看到的就是"切屏回来线少了一条"。
        for (root, entry) in params.iter() {
            let namespaced = format!("{}{root}", self.namespace);
            let key = if live.contains(&namespaced) {
                namespaced
            } else {
                root.clone()
            };
            if live.contains(&key) {
                // 【键必须与**本投影**算出来的一致（I6）】
                //
                // 键是"这份时间线的投影"的函数，不是曲线的属性。文档侧的键是在**另一份
                // 投影**上算出来的（曾经少几条 clip：认领不到 region 的 item 不在
                // `clip_ids` 里）。把两份投影的键放进同一个槽位轮流写，就是现场那条
                // 每秒 4.5 次的 INVALIDATE + 每秒 300 行 [pitch:trim] 的闭环。
                //
                // 现在投影只有一份（`pitch_source_projection`），两份键**在结构上**相等；
                // 这里再逐次核对一遍：相等才保留，不相等就丢弃并留一行读数。于是"两份
                // 投影又分叉了"这件事从"每轮静默重组装"变成"一条日志 + 门禁闭着等一次
                // 组装"，而下一次同类回归会在第一次报障时就被指认出来。
                //
                // 【为什么不能无条件置空】`pitch_orig_key` 的语义是"**已经组装好**的
                // 原线是哪一份"。无条件置空会让渲染门禁在两次参数取数之间一直闭着；
                // 而无条件按本投影写，又会让"还没组装过"被说成"已组装"（`pitch_orig`
                // 还是全 0，但键说它是最新的）—— 那会让渲染拿一条空原线开工。
                let mut entry = entry.clone();
                let local_content =
                    hifishifter_kernel::pitch_analysis::build_root_pitch_key(timeline, &key);
                // 【不再算"本地布局键"】它曾经在这里被盖进 `entry.pitch_layout_key`，
                // 而那份曲线是按**文档侧**的布局组装的 —— 于是组装器认为"已是最新"，
                // 移动/拉伸之后永远不再重组装。布局键只有一个来源：组装器。
                match entry.pitch_orig_key.as_deref() {
                    // 还没组装过：保持"没有"。
                    None => {
                        pending.remove(&key);
                        entry.pitch_orig_pending_since_ms = None;
                    }
                    Some(document_key) if document_key == local_content => {
                        // 【内容一致 ≠ 布局一致】内容键刻意不含工程位置（移动/拉伸不改它），
                        // 所以这条分支在**每一次几何变化之后**都会命中。上一轮在这里把
                        // `pitch_layout_key` 换成"本投影现算的布局"—— 曲线还是旧的，
                        // 键却说是新的 ⇒ `build_pitch_job` 判定"已是最新" ⇒ 唯一的重组装
                        // 路径被永久短路。现在这里**什么都不改**：布局键由组装器写，它在
                        // 这一轮之后会自己发现布局失配并重装。
                        pending.remove(&key);
                        entry.pitch_orig_pending_since_ms = None;
                    }
                    Some(document_key) => {
                        let clips = hifishifter_kernel::pitch_analysis::pitch_source_projection(
                            timeline, &key,
                        )
                        .count();
                        // 【两种失配必须分开】见 `TrackParamsState::pitch_projection_fingerprint`：
                        //   * 同一份投影、不同内容/几何 ⇒ 真的需要重组装（丢键）；
                        //   * 两份投影的 clip 集合不同 ⇒ 这一轮的键不可比。丢键会把
                        //     "还没对齐"记成"要重组装"，而重组装要等的正是那份永远等不到的
                        //     输入 —— 界面于是把原线画成"未组装"的半透明状态，用户看到的
                        //     就是"移动 clip 之后原线不更新"。
                        //
                        // 【没有指纹 ⇒ 按"同一份投影"处理】旧载荷没有这一格；对它们保持
                        // 既有行为（丢键、等一次组装），而不是猜"分叉了"。
                        let local_fingerprint =
                            hifishifter_kernel::pitch_analysis::projection_fingerprint(
                                timeline, &key,
                            );
                        let same_projection =
                            entry
                                .pitch_projection_fingerprint
                                .is_none_or(|document_fingerprint| {
                                    document_fingerprint == local_fingerprint
                                });
                        if same_projection {
                            // 【同一份投影、不同内容键 ⇒ 记"在等一次组装"，但不丢键】
                            //
                            // 旧实现在这里把两个键都置空，用"键为空"表达"要重组装"。
                            // 那让同一个字段背上了两种含义，而两种含义的下游完全相反：
                            // `get_param_frames` 把它读成"没有原线"（回空 `orig`），
                            // 渲染门禁把它读成"要等分析"（这条轨不出声）。
                            //
                            // 现在"在等"由 `pitch_orig_pending_since_ms` 单独表达；
                            // 键保留 ⇒ 线是旧的，但看得见、也能渲染 —— 与下面超预算分支
                            // 的取舍一致，只是等待的起点仍然被记下来（否则"等了多久"
                            // 无从回答）。
                            let started =
                                *pending.entry(key.clone()).or_insert_with(session_now_ms);
                            let waited = session_now_ms().saturating_sub(started);
                            if waited >= ASSEMBLY_PENDING_BUDGET_MS {
                                pending.remove(&key);
                                entry.pitch_orig_pending_since_ms = None;
                                hifishifter_kernel::log_limiter::emit_limited_key(
                                    log::Level::Warn,
                                    "ara.projection.pending-budget",
                                    format_args!(
                                        "[ara] the original-pitch assembly for root_track={key} has been \
                                         pending for {waited} ms (budget {ASSEMBLY_PENDING_BUDGET_MS} ms); the \
                                         previous key is kept so the reference line stays visible instead of \
                                         turning grey forever"
                                    ),
                                );
                            } else {
                                entry.pitch_orig_pending_since_ms = Some(started);
                                hifishifter_kernel::log_limiter::emit_limited_key(
                                    log::Level::Warn,
                                    "ara.projection.key-mismatch",
                                    format_args!(
                                        "[ara] the document and this projection disagree on the original-pitch \
                                         key for root_track={key} (clips={clips}, pending {waited} ms); the previous \
                                         key is kept so the reference line stays visible and renderable, and the \
                                         next assembly round replaces it (document={document_key:.12}… \
                                         local={local_content:.12}…)"
                                    ),
                                );
                                // 【**不丢键**】见 `RootBaseline` / I6：`pitch_orig_key`
                                // 为 `None` 只该表示"这条根真的还没有任何原线数据"。
                                // 用它表达"需要重新组装"有两个代价：
                                //   * `get_param_frames` 回一份空 `orig`，前端按"同窗口
                                //     空响应"保留旧数组 —— 于是界面与后端对"线是哪一份"
                                //     各执一词（S1 + S2）；
                                //   * 渲染门禁（`root_pitch_assembly_pending`）以"键为空"
                                //     为判据，于是这条轨在组装跑完之前完全不出声。
                                //
                                // 保留旧键的效果是"线是旧的，但看得见、也能渲染"，与超预算
                                // 分支的取舍一致。重组装不会因此被跳过：`build_pitch_job`
                                // 拿**本投影现算的**内容键与 entry 里的旧键比，两者不同就排一次
                                // 组装，与键是否为空无关。
                            }
                        } else {
                            // 【投影分叉：一个键都不写】见 `pitch_ledger`：曲线与"它属于
                            // 哪一份布局"是不可分割的一对。上一轮这里写入了
                            // `pitch_orig_key = Some(local_content)`，却没有对应的曲线 ——
                            // 比丢键更糟：丢键至少会触发一次组装，而"键在、曲线不在"
                            // 让这条根永久停在"已组装"上，界面画的是上一份布局的线。
                            //
                            // 现在保留**文档侧的**键与曲线（它们是一起组装出来的），
                            // 只记一条读数。等两份投影对齐，下一轮自然收敛。
                            pending.remove(&key);
                            entry.pitch_orig_pending_since_ms = None;
                            hifishifter_kernel::log_limiter::emit_limited_key(
                                log::Level::Warn,
                                "ara.projection.diverged",
                                format_args!(
                                    "[ara] the document and this projection cover different clips for \
                                     root_track={key} (local clips={clips}); the document key is kept \
                                     unchanged — a divergence is \"not aligned yet\", not \"needs a rebuild\", \
                                     and no key may be written without the curve it belongs to"
                                ),
                            );
                        }
                    }
                }
                timeline.params_by_root_track.insert(key, entry);
            }
        }
    }

    pub(in crate::editor) fn source_files_pending(&self) -> bool {
        self.source_files.pending()
    }

    pub(crate) fn ensure_loaded(&self, force: bool) -> Result<(), String> {
        let _startup_span =
            crate::startup::Span::new("editor.load", self.document().map_or(0, |d| d.id), 0);
        if self.is_capture() {
            return self.load_capture_timeline(force);
        }
        let document = self.require_document()?;
        // GUI清单有独立代次：粘贴/删除可以先于ARA模型回调，不能被模型缓存早退吞掉。
        if self.loaded.lock_or_recover().initialized
            && document.renderer_owners().is_empty()
            && !self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clips
                .is_empty()
        {
            return Err("Conflict: no active renderer; local curves preserved".into());
        }
        if self.loaded.lock_or_recover().initialized {
            self.refresh_ui_geometry(&document, false);
        }
        let versions = document.editor_versions()?;
        {
            let mut loaded = self.loaded.lock_or_recover();
            let audio_current =
                loaded.audio == document.editor_audio_revision.load(Ordering::Acquire);
            if loaded.initialized
                && (loaded.edit, loaded.model, loaded.scope) == versions
                && audio_current
                && !force
            {
                return Ok(());
            }
            if loaded.initialized
                && loaded.model == versions.1
                && loaded.scope == versions.2
                && audio_current
                && !force
                && loaded.view.as_ref().is_some_and(|view| {
                    document
                        .workspace_projection()
                        .is_ok_and(|now| now == view.projection)
                })
            {
                loaded.edit = versions.0;
                return Ok(());
            }
        }
        // generation 未应用不等于宿主冲突：workspace_snapshot 会把本地曲线
        // 叠加到最新宿主几何上。只有 ARA 还没有重新交付输入时才暂缓重载。
        //
        // 【为什么"会话中未就绪"不是冲突】`ready` 的语义是"ARA 是否已重新交付可用输入"，
        // 会被会话内的**真实内容变化**（几何、增删 region、源内容）按回 `false`。
        // 但那时宿主只是还没发 `endEditing` —— 这是必然收敛的**暂缓**，不是需要用户
        // 处置的冲突。此前二者共用一个 `ready`，于是用户每做一次编辑都撞一串
        // "尚未应用：Conflict: host changed"（自伤：插件自己的写回触发了它）。
        // 现在：会话中保留已有时间线，等 `endEditing` 自己收敛；只有**不在会话中**
        // 却拿不到输入，才是真正的宿主冲突。从未加载过时仍必须继续往下走，
        // 否则界面永远空白。
        if !force && !document.model_settled.load(Ordering::Acquire) {
            if document.editing_session.load(Ordering::Acquire) {
                if self.loaded.lock_or_recover().initialized {
                    return Ok(());
                }
            } else if !document.workspace_timeline()?.clips.is_empty() {
                // 【为什么不再一律返回 Conflict】宿主改完内容后可能既不发
                // `endEditing` 也不发 `notifyModelUpdates`（后台恢复、工程加载的
                // 中段）。那不是用户能处置的冲突 —— 报错只会让窗口永久停在旧读数上，
                // 而每一次后续操作都重复同一个错误。只要**我们确实观察到了**这次
                // 内容变化（`last_content_change` 有记录），就继续用最后一份已发布的
                // 时间线刷新界面（本地曲线仍叠加在上面），等宿主收口后由
                // `remap_and_log` 自然覆盖。
                //
                // 没有观察记录却拿到 `ready == false` 才是真冲突：那说明宿主声称
                // 输入不可用，而我们没有任何可归因的变化 —— 报出来，不要静默。
                // 【T2：先问"输入到底卡在哪一步"，再决定要不要报冲突】
                // `ready == false` 有三种完全不同的成因，此前共用一条 Conflict：
                //   * 宿主暂时收回了样本访问 / 还没读出 PCM（`AwaitingSamples`）——
                //     **不是冲突**，等一个 tick 就会好，报错只会让窗口停在旧读数上；
                //   * 宿主还没交付任何音频源（`AwaitingRegions`）—— 同上；
                //   * 授权在却读不出来（`Degraded`）—— 真故障，但它是**可行动**的，
                //     该由 `host_audio` 的分类说清楚，而不是一句"host changed"。
                // 只有"既没有读数、也没有观察记录"才保留原来的 Conflict 语义。
                let verdict = document.input_verdict();
                let known_cause = matches!(
                    verdict,
                    Some(
                        crate::render::document::InputVerdict::AwaitingSamples
                            | crate::render::document::InputVerdict::AwaitingRegions
                            | crate::render::document::InputVerdict::Degraded
                    )
                );
                let observed_change = document.last_content_change.lock_or_recover().is_some();
                if !observed_change && !known_cause {
                    return Err(
                        "Conflict: host changed; local curves preserved, host is not ready".into(),
                    );
                }
                let stale = document
                    .last_content_change
                    .lock_or_recover()
                    .is_none_or(|at| at.elapsed() >= crate::render::document::EDIT_SETTLE_GRACE);
                if stale {
                    static STALE_EDIT_SESSIONS: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    let total =
                        STALE_EDIT_SESSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let waited_ms = document
                        .last_content_change
                        .lock_or_recover()
                        .map_or(0, |at| at.elapsed().as_millis());
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "ara.ready.stale",
                        format_args!(
                            "[ara] the host changed the model but never closed the edit \
                             session; publishing the last timeline until it does \
                             (waited_ms={waited_ms} total={total})"
                        ),
                    );
                }
            }
        }
        let (snapshot, scope, view) = document.workspace_snapshot()?;
        let mut timeline = snapshot.timeline;
        // 快照冻结take权威；先重建扁平投影，再判断真实的倒放/组合倍率。
        for clip in &mut timeline.clips {
            clip.normalize_takes();
        }
        // 正向倍率交给原kernel保调处理，不能再把全部拉伸挡在GUI外。
        //
        // 【倒放为什么不再是整份失败，也不再隔离】倒放是**宿主**的既有状态（REAPER 的
        // `SOURCE SECTION MODE` / 负 `PLAYRATE`），用户没做错任何事；而此前这里一句
        // `any(reversed)` 就 `Err`，于是"一个片段倒放"升级成"整个插件打不开"。
        // 隔离（`ReversePolicy::Isolate`）只解决了"不打死会话"，代价是倒放片段永远
        // 渲染不出来。F-4 已判明 ARA 报的是**镜像坐标**，播种层
        // （`project_host_take_facts_locked`）据此把窗口翻回正向，内核的倒放数学
        // 自会反向取窗 —— 所以现在**照常物化**（`Materialize`），倒放片段真的会渲染。
        if timeline.target_param_frames(timeline.frame_period_ms()) > 1_000_000 {
            return Err("ARA editor parameter frame budget exceeded for project span".into());
        }
        let views: Vec<_> = snapshot
            .sources
            .iter()
            .map(|(id, pcm)| PcmView {
                persistent_id: id,
                sample_rate: pcm.sample_rate,
                planes: &pcm.planes,
            })
            .collect();
        // 内容hash决定私有分析路径；model/edit代次和项目位置不应制造新的F0缓存身份。
        let dir = self.pcm_dir.join("sources");
        let bytes: usize = snapshot
            .sources
            .iter()
            .map(|(_, pcm)| pcm.planes.iter().map(|p| p.len() * 4).sum::<usize>())
            .sum();
        let prepared = if !force && bytes > 64 * 1024 {
            let wake = self.queue.clone();
            match self.source_files.prepare(
                &snapshot.sources,
                &dir,
                crate::render::budget::global_budget().limit(),
                move || {
                    let _ = wake.try_send(Job::Wake);
                },
            )? {
                Some(paths) => Some(paths),
                None => {
                    if !self.loaded.lock_or_recover().initialized {
                        let mut metadata = timeline;
                        self.rewrite_ids(&mut metadata, true);
                        document.present_host_inventory(&mut metadata, &self.namespace);
                        self.publish_host_tracks();
                        self.project_host_facts(&mut metadata);
                        for clip in &mut metadata.clips {
                            clip.source_path = None;
                            for take in &mut clip.takes {
                                take.source_path = None;
                            }
                        }
                        metadata.selected_track_id = metadata
                            .selected_track_id
                            .or_else(|| metadata.tracks.first().map(|t| t.id.clone()));
                        self.restore_plugin_clip_state(
                            &document
                                .edits
                                .lock_or_recover_ranked(crate::sync::LockRank::Edits),
                            &mut metadata,
                        );
                        {
                            let mut loaded = self.loaded.lock_or_recover();
                            loaded.metadata_loaded = true;
                            loaded.edit = snapshot.revision;
                            loaded.model = snapshot.model_revision;
                            loaded.scope = scope;
                            loaded.audio = snapshot.audio_revision;
                            loaded.view = Some(view.clone());
                        }
                        self.clip_count
                            .store(metadata.clips.len() as u64, Ordering::Release);
                        *self
                            .timeline
                            .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = metadata;
                        for owner in document.renderer_owners() {
                            owner.startup_stage(crate::startup::Stage::Metadata);
                        }
                        self.notify_timeline();
                    }
                    return Err("source files are preparing".into());
                }
            }
        } else {
            None
        };
        let (mut timeline, reverse_paths) = if let Some(paths) = prepared {
            hifishifter_kernel::editor::host_pcm::materialize_prepared(
                timeline,
                &views,
                &dir,
                crate::render::budget::global_budget().limit(),
                hifishifter_kernel::editor::host_pcm::ReversePolicy::Materialize,
                &paths,
            )?
        } else {
            materialize_with_byte_limit(
                timeline,
                &views,
                &dir,
                crate::render::budget::global_budget().limit(),
                hifishifter_kernel::editor::host_pcm::ReversePolicy::Materialize,
            )?
        };
        // 旧状态或同URI换音频的原线不能假报就绪；已有完整clip cache由actor重新组装。
        //
        // 【为什么这里要撤销"放弃等待"】这一刻是"该为新素材重新分析"的唯一语义点：
        // 上一轮素材上卡死的分析结论不该跟着新素材走，否则新录的东西会被当成
        // "算不出来"，直接降级渲染（见 `analysis_abandoned` 的字段说明）。
        self.analysis_abandoned.lock_or_recover().clear();
        // 【T1：这里**不再**清 `pitch_orig_key`】旧实现在加载时逐根清显示层的键，
        // 那是 R1 的起点。失效判据现在归基线层：`RootBaseline::pitch_key` 与
        // `build_root_pitch_key` 同源，分析流水线每次组装都会重算它。
        // （同一源换 PCM 的失效尚未接上 —— 见 Plan §9.2 的未完成项。）
        self.rewrite_ids(&mut timeline, true);
        self.retain_display_waveforms(&mut timeline, false);
        document.present_host_inventory(&mut timeline, &self.namespace);
        document.present_host_midi_locked(&mut timeline, &self.namespace);
        {
            // 本地层先于私有分组叠加，本地轨（及其宿主子轨）才能进入分组 apply。
            let local = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                .local_timeline
                .clone();
            let mut scratch = crate::editor::origins::TimelineOrigins::default();
            crate::editor::local_timeline::present_local_layer(
                &mut timeline,
                &local,
                &self.namespace,
                &mut scratch,
            );
        }
        self.publish_host_tracks();
        document.present_private_groups(&mut timeline, &self.namespace);
        // 【必须成对】清单写的是宿主**镜像**坐标，这一步把倒放窗口翻回正向 ——
        // 少了它，界面上的倒放窗口就与真实声音不一致（见 `project_host_facts`）。
        self.project_host_facts(&mut timeline);
        Self::restore_materialized_source_paths(&mut timeline, &reverse_paths);
        self.retain_display_waveforms(&mut timeline, true);
        self.restore_plugin_clip_state(
            &document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits),
            &mut timeline,
        );
        {
            let mut origins = self.origins.lock_or_recover();
            *origins = document.origins.lock_or_recover().clone();
            let local = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                .local_timeline
                .clone();
            crate::editor::local_timeline::present_local_layer(
                &mut timeline,
                &local,
                &self.namespace,
                &mut origins,
            );
            origins.prune(&timeline);
        }
        // 音频迟到只能补齐资源，不能把用户已选中的新粘贴片段跳回首个clip。
        {
            let previous = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            if previous
                .selected_track_id
                .as_ref()
                .is_some_and(|id| timeline.tracks.iter().any(|track| &track.id == id))
            {
                timeline.selected_track_id = previous.selected_track_id.clone();
            }
            if previous
                .selected_clip_id
                .as_ref()
                .is_some_and(|id| timeline.clips.iter().any(|clip| &clip.id == id))
            {
                timeline.selected_clip_id = previous.selected_clip_id.clone();
            }
        }
        if timeline.selected_track_id.is_none() {
            timeline.selected_track_id = timeline.tracks.first().map(|t| t.id.clone());
        }
        if timeline.selected_clip_id.is_none() {
            timeline.selected_clip_id = timeline.clips.first().map(|c| c.id.clone());
        }
        self.apply_host_selection(&mut timeline);
        self.publish_duration(timeline.project_sec);
        self.publish_ui_index(&timeline);
        self.clip_count
            .store(timeline.clips.len() as u64, Ordering::Release);
        for owner in document.renderer_owners() {
            owner.startup_stage(crate::startup::Stage::Metadata);
        }
        *self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = timeline;
        {
            let loaded = self.loaded.lock_or_recover();
            if force
                || (!loaded.initialized && !loaded.metadata_loaded)
                || loaded.model != snapshot.model_revision
                || loaded.scope != scope
            {
                *self.history.lock_or_recover() = Default::default();
                self.note_edit_origin(crate::editor::session::EditOrigin::Host);
            }
        }
        *self.loaded.lock_or_recover() = Loaded {
            initialized: true,
            metadata_loaded: true,
            edit: snapshot.revision,
            model: snapshot.model_revision,
            scope,
            audio: snapshot.audio_revision,
            reverse_paths,
            view: Some(view),
        };
        *self.error.lock_or_recover() = None;
        self.clear_render_error();
        // 【不要在这里宣告"音频已应用"】`applied` 的语义是"这一代的**音频**已经发布"，
        // 而本函数只装载了编辑/时间线状态。旧实现在这里直接写 `applied = generation`，
        // 于是任何一次重载（宿主回写、焦点切换、模型回调）都会把"还没重算的音频"
        // 记成已应用 —— 自动渲染的等待循环因此提前放行，用户听到的是上一版声音。
        // 真正的写入者是渲染完成分支（见 `complete_render` 的 Ok 分支）。
        self.peaks.lock_or_recover().clear();
        // snapshot返回后UI缓存可能再次更新，强制下一轮按短事务版本同步，不能吞掉该变化。
        self.ui_geometry_version.store(0, Ordering::Release);
        self.ui_presentation_version.store(0, Ordering::Release);
        self.complete_cached_analysis();
        self.schedule_analysis();
        // 【几何/内容一变就把曲线推出去】见 `emit_clip_pitch_data_if_changed`：
        // 前端的参考线是"推来的"，不是"补来的" —— 补取只补从来没有过的那几条。
        self.emit_clip_pitch_data_if_changed();
        // 【只有 GUI 真的会看到区别时才请求合成、才通知】见 `notified_fingerprint`。
        //
        // 此前这两件事无条件做：一次"版本号动了但内容没动"的重载会既排一次合成
        // （`render_requested` ⇒ 状态栏的 `rendering=1` 永远为真 ⇒ 一直显示"加载中"）
        // 又让前端重取一份整图。而重载本身可能就是被那份重取推动的 —— 环闭合。
        if self.notify_timeline() {
            self.request_render();
        }
        Ok(())
    }

    /// Capture 形态的加载：几何来自捕获存储，参数保留本会话已编辑的曲线。
    ///
    /// 【为什么每次都重建几何】捕获存储只有"活动 take"这一个版本量，没有 ARA 那样的
    /// 多级代次。重建的代价被 `materialize` 的内容寻址摊平（同一份 PCM 直接复用已有的
    /// 分析副本，见 `host_pcm::matches_authorized_pcm`），收益是"录制结束 / 切换 take /
    /// 清空之后界面必然跟着变"—— 不需要再维护一条失效通知通道。
    ///
    /// 【为什么参数要**保留**】`params_by_root_track` 是用户在这个会话里做的编辑，而捕获
    /// 存储产出的时间线只有几何：整份替换会把曲线清掉（那正是"改了音高，一录就又没了"
    /// 那类不可见错误）。轨道身份（`capture-track`）跨 take 稳定，因此按键保留是安全的。
    fn load_capture_timeline(&self, force: bool) -> Result<(), String> {
        let owner = self.capture_owner().ok_or("capture host is gone")?;
        // 【为什么版本是"素材代次"而不是 take 号】投影跨全部 take（后录的胜出），
        // 删掉一个较早的 take 同样会改变时间线 —— 而那一刻 take 号没变。
        let version = owner.capture().revision();
        {
            let loaded = self.loaded.lock_or_recover();
            if loaded.initialized && !force && loaded.model == version {
                return Ok(());
            }
        }
        let (mut timeline, sources) = owner.capture().session_timeline();
        // 【为什么恢复载荷要并进 `kept`】它必须与"本会话已编辑的曲线"走同一条规整
        // （`ensure_params_for_root`）。直接 insert 会绕过那一步，曲线长度对不上工程时
        // 界面会画到末尾之外。存档只在工程打开时到达，此时 `kept` 为空，因此让 `kept`
        // 覆盖存档是安全的：真同时存在时，用户当前的编辑更权威。
        let mut restored = self.pending_capture_edits.lock_or_recover().take();
        // 本地层在绑定命名空间之前先取一份稳定副本：它会叠到 CaptureStore 的稳定投影上，
        // 再由 `rewrite_ids` 统一命名空间化。
        let mut stable_local = restored
            .as_ref()
            .map(|edits| edits.local.clone())
            .unwrap_or_default();
        // 【重建前先收一份 live 的本地 MIDI / 轨道 / tempo map】捕获存储每次整份重建
        // 时间线；本地层没有别的几何来源，不先收就会在"录了新 take"或重载之后消失。
        let live_edits = {
            let initialized = self.loaded.lock_or_recover().initialized;
            if initialized {
                let timeline = self
                    .timeline
                    .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
                Some(crate::editor::capture_edits::capture(
                    &timeline,
                    &self.namespace,
                ))
            } else {
                None
            }
        };
        if let Some(live) = live_edits {
            if !live.local.tracks.is_empty() {
                stable_local.tracks = live.local.tracks;
            }
            if !live.local.midi_clips.is_empty() {
                stable_local.midi_clips = live.local.midi_clips;
            }
            if live.tempo_map.is_some() {
                let target = restored.get_or_insert_with(Default::default);
                target.tempo_map = live.tempo_map;
            }
            // 编排是会话的 live 权威（含本轮本地编辑）；把它转成稳定键再叠到投影上。
            let bound = self.capture_arrangement.lock_or_recover().clone();
            if !bound.is_empty() {
                let mut tmp = crate::editor::local_timeline::LocalTimeline {
                    capture: bound,
                    ..Default::default()
                };
                tmp.stabilize(&self.namespace);
                stable_local.capture = tmp.capture;
            }
        }
        // 【为什么在这里绑定命名空间】载荷里的键是稳定的（不带 `hfs-ui-...-`），而
        // 下面 `rewrite_ids` 会把投影时间线改写成**当前会话**的命名空间。不绑定，
        // `kept.get(root)` 永远 miss —— 那正是"重开工程参数全丢"的直接原因。
        if let Some(edits) = restored.as_mut() {
            edits.bind_to_namespace(&self.namespace);
        }
        let mut kept: HashMap<String, TrackParamsState> = restored
            .as_ref()
            .map(|edits| {
                edits
                    .params_by_root_track
                    .iter()
                    .map(|(root, params)| (root.clone(), params.clone()))
                    .collect()
            })
            .unwrap_or_default();
        kept.extend(
            self.timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .params_by_root_track
                .iter()
                .map(|(root, params)| (root.clone(), params.clone())),
        );
        let views: Vec<PcmView<'_>> = sources
            .iter()
            .map(|(id, pcm)| PcmView {
                persistent_id: id,
                sample_rate: pcm.sample_rate,
                planes: &pcm.planes,
            })
            .collect();
        // 内容指纹必须在本地编排合并之前写进默认片段：CaptureClipKey 带内容代次，
        // 素材换代后旧编辑才会自动失效。
        let fingerprints = owner.capture().content_fingerprints();
        for clip in &mut timeline.clips {
            let Some(content_id) = clip.content_id.clone() else {
                continue;
            };
            let Some(stamp) = fingerprints.get(&content_id).copied() else {
                continue;
            };
            clip.source_file_fingerprint = Some(stamp);
            for token in [format!("capture://{content_id}"), content_id.clone()] {
                hifishifter_kernel::pitch_clip::note_content_generation(&token, stamp);
            }
            let identity = clip.content_identity.clone().unwrap_or_else(|| {
                hifishifter_kernel::state::ClipContentIdentity::from_published_token(&content_id)
            });
            clip.set_content_identity(identity);
        }
        // 捕获默认投影 + 用户本地编排（字段级编辑 / 墓碑 / 额外片段 / 本地轨 / 本地 MIDI）。
        crate::editor::local_timeline::apply_capture_local(
            &mut timeline,
            &mut stable_local,
            &fingerprints,
        );
        let dir = self.pcm_dir.join("sources");
        let (mut timeline, reverse_paths) = materialize_with_byte_limit(
            timeline,
            &views,
            &dir,
            crate::render::budget::global_budget().limit(),
            hifishifter_kernel::editor::host_pcm::ReversePolicy::Materialize,
        )?;
        // 先命名空间化，再按键对曲线 —— 保留的那份键已经是命名空间化的。
        self.rewrite_ids(&mut timeline, true);
        {
            let mut arrangement = stable_local.capture.clone();
            arrangement.bind_to_namespace(&self.namespace);
            *self.capture_arrangement.lock_or_recover() = arrangement;
        }
        // 本地 MIDI 已在 materialize 之前随本地层叠加。
        // 指纹与内容代次已在本地层合并前写入（见上）。
        let roots = timeline
            .clips
            .iter()
            .filter_map(|clip| timeline.resolve_root_track_id(&clip.track_id))
            .collect::<std::collections::BTreeSet<_>>();
        // 只有"当前时间线上还存在的根"的旧曲线会被带过来；被删掉的那条不留残渣。
        timeline.params_by_root_track = roots
            .iter()
            .filter_map(|root| kept.get(root).map(|params| (root.clone(), params.clone())))
            .collect();
        // 无论有没有旧曲线都要走这一步：它把曲线规整到当前工程长度的目标帧数，并按
        // 新的源清掉对不上的原线缓存（保留用户显式编辑过的那部分）。
        for root in roots {
            timeline.ensure_params_for_root(&root);
        }
        // 曲线已随 `kept` 过完规整；其余用户内容（音阶 / Tempo Map / 私有分组 /
        // 轨道设置）只在这里叠一次 —— 它们在投影里没有对应来源。
        if let Some(edits) = restored.as_ref() {
            crate::editor::capture_edits::apply_project_state(&mut timeline, edits);
        }
        // 新 take 的源内容不同 ⇒ 缓存的原线/动态谱必须失效。失效的**唯一权威**是
        // 上面 `ensure_params_for_root` 的期望键比对：键匹配（素材与布局都没变）的根
        // 键被它保留，键失配（换了 take / 动了源窗口）的根被它清空。这里此前**无条件**
        // 再清一遍 —— 把它刚刚保下来的键也毁了，而每次强制重载（VEGAS 家族每遍
        // setActive 都 setState → request_reload 走到这里）因此必然自废渲染版本：
        // 键一清指纹必变、timeline_revision 必推进，版本闸永远判"过期"，每遍重载
        // 排一轮输出逐位相同的真渲染（VEGAS 23:43:56~23:44:30 实测：30 秒 15 轮
        // mixdown，状态栏"渲染中"随每次播放闪）。
        //
        // 撤销"放弃等待"保留：素材换了时要再给分析一次机会；素材没换时清一个空集，
        // 无副作用。
        self.analysis_abandoned.lock_or_recover().clear();
        // 【速度权威】Capture 没有文档，宿主时钟只是**种子**：有插件自管 tempo map
        // （用户改过 BPM / 拍号，或导入过速度映射）时以它的 0 位置点为准；没有才用
        // clock 的单点读数 —— 且它不再每轮覆盖用户改过的值。
        let projected_tempo = timeline
            .tempo_map
            .as_ref()
            .and_then(|map| map.first())
            .map(|first| (first.bpm, first.numerator, first.denominator));
        if let Some((bpm, numerator, denominator)) = projected_tempo {
            if bpm.is_finite() && bpm > 0.0 {
                timeline.bpm = bpm.clamp(10.0, 960.0);
            }
            let mut project = self.project.lock_or_recover();
            if let Some(numerator) = numerator {
                project.beats_per_bar = numerator.clamp(1, 32);
            }
            if let Some(denominator) = denominator {
                project.time_signature_denominator = denominator;
            }
        } else if let Some(clock) = owner.clock.get() {
            if let Some(tempo) = clock.tempo() {
                if tempo.is_finite() && tempo > 0.0 {
                    timeline.bpm = tempo;
                }
            }
            if let Some((numerator, denominator)) = clock.time_signature() {
                let mut project = self.project.lock_or_recover();
                project.beats_per_bar = (numerator as u32).clamp(1, 32);
                project.time_signature_denominator = (denominator as u32).clamp(1, 32);
            }
        }
        {
            let previous = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            if previous
                .selected_track_id
                .as_ref()
                .is_some_and(|id| timeline.tracks.iter().any(|track| &track.id == id))
            {
                timeline.selected_track_id = previous.selected_track_id.clone();
            }
            if previous
                .selected_clip_id
                .as_ref()
                .is_some_and(|id| timeline.clips.iter().any(|clip| &clip.id == id))
            {
                timeline.selected_clip_id = previous.selected_clip_id.clone();
            }
            // 【为什么要带过轨道自身的设置】投影每次都重建轨道，于是"用户在轨道头上
            // 关掉了合成 / 换了分析算法"会在下一次录制或删 take 之后被静默重置 ——
            // 而那两件事都会触发一次重新加载。轨道级设置与选择同性质：它们是**用户的
            // 选择**，不属于"素材的几何"。只在同名轨道确实存在过时才带过，因此
            // "第一次创建"仍然拿到投影给的默认值（合成开启，见 `capture/timeline.rs`）。
            for track in &mut timeline.tracks {
                let Some(old) = previous.tracks.iter().find(|t| t.id == track.id) else {
                    continue;
                };
                track.compose_enabled = old.compose_enabled;
                track.pitch_analysis_algo = old.pitch_analysis_algo.clone();
                track.volume = old.volume;
                track.muted = old.muted;
                track.solo = old.solo;
            }
            // Rebuilt Takes keep only source/window-current analysis.
            let frame_period_ms = timeline.frame_period_ms();
            for clip in &mut timeline.clips {
                let window = clip_audible_window(clip);
                for take in &mut clip.takes {
                    let source = take
                        .source_path
                        .as_deref()
                        .or(clip.source_path.as_deref())
                        .unwrap_or_default();
                    let digest = syllable_source_digest(source, take, frame_period_ms);
                    let cached = take.syllable_analysis.as_ref().or_else(|| {
                        previous
                            .clips
                            .iter()
                            .find(|old| old.id == clip.id)
                            .and_then(|old| old.takes.iter().find(|old| old.id == take.id))
                            .and_then(|old| old.syllable_analysis.as_ref())
                    });
                    take.syllable_analysis = cached
                        .filter(|a| a.is_current_for_window(&digest, window))
                        .cloned();
                }
            }
        }
        if timeline.selected_track_id.is_none() {
            timeline.selected_track_id = timeline.tracks.first().map(|t| t.id.clone());
        }
        if timeline.selected_clip_id.is_none() {
            timeline.selected_clip_id = timeline.clips.first().map(|c| c.id.clone());
        }
        {
            let mut origins = self.origins.lock_or_recover();
            origins.seed(
                &timeline,
                crate::editor::origins::ClipOrigin::LocalAudio,
                crate::editor::origins::TrackOrigin::Local,
            );
            for clip in &timeline.clips {
                if clip.midi_take.is_some() || clip.midi_note_data.is_some() {
                    origins.mark_clip(&clip.id, crate::editor::origins::ClipOrigin::LocalMidi);
                }
            }
            origins.prune(&timeline);
        }
        self.publish_duration(timeline.project_sec);
        self.clip_count
            .store(timeline.clips.len() as u64, Ordering::Release);
        *self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = timeline;
        *self.loaded.lock_or_recover() = Loaded {
            initialized: true,
            metadata_loaded: true,
            edit: 0,
            model: version,
            scope: version,
            audio: version,
            reverse_paths,
            // Capture 没有宿主图集，也就没有"编辑基线"这回事（提交不走 accept 闸）。
            view: None,
        };
        *self.error.lock_or_recover() = None;
        self.clear_render_error();
        self.peaks.lock_or_recover().clear();
        self.complete_cached_analysis();
        self.schedule_analysis();
        // 【几何/内容一变就把曲线推出去】见 `emit_clip_pitch_data_if_changed`：
        // 前端的参考线是"推来的"，不是"补来的" —— 补取只补从来没有过的那几条。
        self.emit_clip_pitch_data_if_changed();
        self.request_render();
        self.host_version.fetch_add(1, Ordering::AcqRel);
        self.emit(
            "plugin_host_changed",
            json!({"version":self.host_version.load(Ordering::Acquire)}),
        );
        Ok(())
    }

    /// 波形入口只接受本会话从宿主PCM生成的路径，不能让JS任意读取本地文件。
    ///
    /// 【为什么是三个答案】这个函数此前把两种完全不同的情形压成同一个 `Err`：
    ///
    ///   * **尚未授权**：这就是我们刚导入、宿主还没建 region 的那个源。它是**瞬时**
    ///     状态，下一秒就会自己好；
    ///   * **拒绝**：这条路径与本会话任何一个宿主 item 都无关 —— 安全边界。
    ///
    /// 压成一个之后，前端只能把两种都记成"永久失败"（`failedLevels`），于是"还没轮到"
    /// 变成"永远没有波形，直到重载" —— 用户报的原话就是"重新加载以后才恢复正常"。
    /// 协议里其实早就区分开了：空载荷 = 尚未就绪（前端有 3 s 冷却 + 有界重试），
    /// 缺的只是后端用对它的那一步。
    pub(in crate::editor) fn check_source(&self, path: &str) -> SourceCheck {
        if self
            .loaded
            .lock_or_recover()
            .reverse_paths
            .contains_key(path)
            || self
                .display_waveforms
                .lock_or_recover()
                .values()
                .any(|(_, clip, _)| clip.source_path.as_deref() == Some(path))
        {
            return SourceCheck::Ready;
        }
        // 【为什么这一条不是放松安全边界】它只承认"我们自己刚为某个宿主 item 写下的
        // 路径"，而那条记录是导入命令在**宿主的 item 已经建成之后**才写的 —— 证据来自
        // 宿主，不是来自调用方。
        if self
            .document()
            .is_some_and(|document| document.pending_import_for_source(path))
        {
            // 【为什么直接 info 不套限流】门禁（`check-log-levels.py`）的规则是"Info 是
            // 叙事，不许限流"；而这里每次请求只有一行，且只在"待定导入还活着"的那几百
            // 毫秒里出现 —— 它本来就该被看见，不该被折进一条 `[throttled]` 汇总。
            log::info!("[waveform] not-yet-authorized path={path} (a pending import owns it)");
            return SourceCheck::NotYetAuthorized;
        }
        SourceCheck::Denied
    }

    /// Inventory uses document source IDs; analysis may only use the PCM files
    /// already materialized from authorized samples. Map identities back after
    /// every inventory projection, without opening any host media path.
    pub(super) fn restore_materialized_source_paths(
        timeline: &mut TimelineState,
        reverse_paths: &HashMap<String, String>,
    ) {
        let paths: HashMap<&str, &str> = reverse_paths
            .iter()
            .map(|(path, source)| (source.as_str(), path.as_str()))
            .collect();
        let restore = |source: &mut Option<String>| {
            if let Some(path) = source.as_deref().and_then(|id| paths.get(id)) {
                *source = Some((*path).to_owned());
            }
        };
        for clip in &mut timeline.clips {
            restore(&mut clip.source_path);
            for take in &mut clip.takes {
                restore(&mut take.source_path);
            }
        }
    }

    fn rewrite_ids(&self, timeline: &mut TimelineState, to_ui: bool) {
        let id = |value: &str| {
            if to_ui {
                format!("{}{value}", self.namespace)
            } else {
                value
                    .strip_prefix(&self.namespace)
                    .unwrap_or(value)
                    .to_owned()
            }
        };
        for track in &mut timeline.tracks {
            track.id = id(&track.id);
            track.parent_id = track.parent_id.as_deref().map(id);
        }
        for clip in &mut timeline.clips {
            clip.id = id(&clip.id);
            clip.track_id = id(&clip.track_id);
        }
        timeline.selected_track_id = timeline.selected_track_id.as_deref().map(id);
        timeline.selected_clip_id = timeline.selected_clip_id.as_deref().map(id);
        timeline.params_by_root_track = std::mem::take(&mut timeline.params_by_root_track)
            .into_iter()
            .map(|(key, value)| (id(&key), value))
            .collect();
    }

    /// 把**宿主事实**（方向 / 循环源 / 声道模式 / 正向源窗口）投影到编辑器时间线。
    ///
    /// 【为什么必须单独一步，且必须在 `present_host_inventory` 之后】
    /// `present_host_inventory` 写的是宿主 `D_STARTOFFS` 的**原值**（倒放时是镜像
    /// 坐标），而 `project_host_take_facts_locked` 是全仓**唯一**的镜像复原点。
    /// 此前编辑器路径只做了前者、漏了后者 —— 于是界面里的倒放窗口是镜像的、声音
    /// 却是对的（渲染路径做了复原）。用户看到的正是"倒放 Offset 逻辑不对"。
    ///
    /// 【为什么不做成"顺手在 present_host_inventory 里加一句"】那条函数还会被
    /// 别的调用点使用（增量刷新等），把两条职责焊死会让"只想刷清单"的调用方
    /// 意外触发一次事实投影。分开命名、由调用方显式成对调用，边界才清楚。
    fn project_host_facts(&self, timeline: &mut TimelineState) {
        if let Some(document) = self.document() {
            document.project_host_take_facts_locked(timeline);
        }
    }

    /// 只将已授权私有分析路径还原到ARA身份，未知路径明确失败。
    pub(super) fn native_timeline(
        &self,
        mut timeline: TimelineState,
    ) -> Result<TimelineState, String> {
        self.rewrite_ids(&mut timeline, false);
        if let Some(document) = self.document() {
            if !document.ui_tracks_snapshot().is_empty() {
                // GUI占位、名字/排序及可见总时长不进入音频权威；只取参数/轨道可编辑值。
                let mut host = document.workspace_timeline()?;
                if !document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .groups
                    .is_empty()
                {
                    let ids = host
                        .tracks
                        .iter()
                        .map(|track| track.id.clone())
                        .collect::<std::collections::BTreeSet<_>>();
                    let (mut flat, grouped) = document
                        .private_parameter_views(timeline.selected_clip_id.clone(), None)?;
                    crate::editor::private_groups::expand_parameter_changes(
                        &timeline, &grouped, &mut flat,
                    )?;
                    flat.tracks.retain(|track| ids.contains(&track.id));
                    flat.params_by_root_track.retain(|id, _| ids.contains(id));
                    flat.selected_track_id =
                        timeline.selected_track_id.filter(|id| ids.contains(id));
                    return Ok(flat);
                }
                for track in &mut host.tracks {
                    if let Some(client) = timeline.tracks.iter().find(|t| t.id == track.id) {
                        track.volume = client.volume;
                        track.muted = client.muted;
                        track.solo = client.solo;
                        track.compose_enabled = client.compose_enabled;
                        track.pitch_analysis_algo = client.pitch_analysis_algo.clone();
                    }
                }
                host.params_by_root_track = timeline
                    .params_by_root_track
                    .into_iter()
                    .filter(|(id, _)| host.tracks.iter().any(|t| &t.id == id))
                    .collect();
                host.selected_track_id = timeline
                    .selected_track_id
                    .filter(|id| host.tracks.iter().any(|t| &t.id == id));
                host.selected_clip_id = timeline
                    .selected_clip_id
                    .filter(|id| host.clips.iter().any(|clip| &clip.id == id));
                return Ok(host);
            }
        }
        // 宿主显示占位没有ARA音频授权，只提交真实活动图，不能把占位送入分析/合成。
        if let Some(document) = self.document() {
            let ids = document.clip_ids.lock_or_recover();
            timeline
                .clips
                .retain(|clip| ids.values().any(|id| id == &clip.id));
            drop(ids);
            let host = document
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            if let Some(host) = host.as_ref() {
                timeline
                    .tracks
                    .retain(|t| host.tracks.iter().any(|h| h.id == t.id));
                timeline
                    .params_by_root_track
                    .retain(|id, _| host.tracks.iter().any(|t| &t.id == id));
            }
        }
        let loaded = self.loaded.lock_or_recover();
        // Capture 的片段增益/淡变属于插件自有时间线，必须原样进入渲染；只有 ARA 的
        // 宿主 item 才由宿主施加这些层，提交参数前需要还原为干声。
        let host_owned = self.document().is_some();
        for clip in &mut timeline.clips {
            if host_owned {
                // 原GUI普通宿主fade仅装饰，参数提交还原到ARA内核域，避免二次淡化。
                clip.fade_in_sec = 0.;
                clip.fade_out_sec = 0.;
                clip.auto_fade_in_sec = 0.;
                clip.auto_fade_out_sec = 0.;
                clip.fade_in_shape = 0.;
                clip.fade_out_shape = 0.;
                clip.fade_in_dir = 0.;
                clip.fade_out_dir = 0.;
                // 宿主 item / take / track 三层增益都由宿主施加。提交参数前把三层
                // 全部还原为干声，避免同一旋钮在 ARA 合成里再乘一遍。
                clip.gain = 1.;
                clip.clip_gain = 1.;
                for take in &mut clip.takes {
                    take.gain = 1.;
                }
            }
            for path in std::iter::once(&mut clip.source_path)
                .chain(clip.takes.iter_mut().map(|t| &mut t.source_path))
            {
                let local = path.as_ref().ok_or("clip analysis source missing")?;
                *path = Some(
                    loaded
                        .reverse_paths
                        .get(local)
                        .ok_or("unknown analysis path")?
                        .clone(),
                );
            }
            clip.normalize_takes();
        }
        Ok(timeline)
    }

    /// 选region后沿当前真实doc取只读投影，防止重叠区仍显示前一素材的曲线。
    pub(in crate::editor) fn select_source_projection(&self) -> Result<(), String> {
        if self
            .error
            .lock_or_recover()
            .as_ref()
            .is_some_and(|error| error.starts_with("Conflict"))
        {
            return Ok(());
        }
        // Capture：没有"宿主的 region 参数"可投影 —— 时间线里的曲线本来就是权威，
        // 不存在"选中的那条素材另有一份曲线"这件事。
        let Some(document) = self.document() else {
            return Ok(());
        };
        let current = self.native_timeline(
            self.timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                .clone(),
        )?;
        let roots = document.selected_source_parameters(&current)?;
        let mut timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        timeline.params_by_root_track.extend(
            roots
                .into_iter()
                .map(|(root, params)| (format!("{}{root}", self.namespace), params)),
        );
        Ok(())
    }

    /// "GUI 这一轮会看到什么"的指纹：时间线内容 + 两个宿主事实代次。
    ///
    /// 【为什么把两个原子也拌进来】`get_timeline_state` 的载荷里还有宿主几何代次与
    /// 音频代次派生出来的装饰（`host_media`、`host_fades`）。它们变化时时间线本身
    /// 可能一字不改，而界面必须刷新 —— 只比时间线会把这类更新吞掉。
    pub(super) fn published_fingerprint(&self) -> u64 {
        let mut fingerprint = hifishifter_kernel::state::timeline_fingerprint(
            &self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline),
        );
        if let Some(document) = self.document() {
            fingerprint ^= document
                .ui_geometry_revision
                .load(Ordering::Acquire)
                .rotate_left(17);
            fingerprint ^= document
                .editor_audio_revision
                .load(Ordering::Acquire)
                .rotate_left(33);
        }
        fingerprint
    }

    /// 把"待定导入转正"发成一条事件。
    ///
    /// 【为什么单独一条事件】`plugin_host_changed` 只说"时间线变了"，前端无法区分
    /// "这次发布是宿主终于认领了那次导入"与"别处改了一笔"。而导入之后要做的事 ——
    /// 清 pending 状态、补一次规格化、把斜纹占位换成真 clip —— 全都挂在这一次转正上。
    pub(crate) fn announce_import_ready(
        &self,
        resolved: &[crate::render::document::ResolvedImport],
    ) {
        for entry in resolved {
            self.emit(
                "import_ready",
                json!({
                    "item": entry.item,
                    "clipId": format!("{}{}", self.namespace, entry.clip_id),
                    // `trackId` 只是诊断线索：落点来自导入时那一轮清单，宿主可能已经
                    // 换过它。前端按 clipId 定位，不按这条边。
                    "trackId": entry
                        .landed_track
                        .as_ref()
                        .map(|id| format!("{}{}", self.namespace, id)),
                    "pending": false,
                    "rounds": entry.rounds,
                    "afterMs": entry.elapsed.as_millis() as u64,
                }),
            );
        }
    }

    /// 报告"等了太久还没被认领"的导入（20 ms 视图定时器驱动；每一条只报一次）。
    ///
    /// 【为什么由定时器问、而不是由发布路径问】宿主如果一直不发布，发布路径就一次都
    /// 不会跑 —— 那正是需要通知用户的场合。定时器是唯一与宿主节奏无关的观测点。
    pub(crate) fn report_stalled_imports(&self) {
        let Some(document) = self.document() else {
            return;
        };
        for (item, elapsed) in document.take_stalled_imports(IMPORT_STALL_AFTER) {
            log::warn!(
                "[import] stalled item={item} after_ms={} reason=no-region-after-publish",
                elapsed.as_millis()
            );
            self.emit(
                "import_stalled",
                json!({"item": item, "afterMs": elapsed.as_millis() as u64, "pending": true}),
            );
        }
    }

    /// 一段 pending 持续多久之后才值得记一行。3 秒：短于它的是正常的一次应用往返。
    pub(super) const PENDING_REPORT_AFTER: std::time::Duration = std::time::Duration::from_secs(3);

    /// 是否该为这一段 pending 留一行（纯函数，便于钉住"每段只报一次"）。
    ///
    /// 【为什么需要它】`pending` 是六个分量的或，而前端只看到一句
    /// "Applying automatically..." —— 用户无法区分"在正常跑"与"卡住了"，
    /// 我们自己也一样：日志里没有任何一行说明是哪一个分量把状态按住了。
    #[allow(dead_code)]
    pub(super) fn pending_report_due(elapsed: std::time::Duration, already_reported: bool) -> bool {
        elapsed >= Self::PENDING_REPORT_AFTER && !already_reported
    }

    /// pending 持续时长 → 报告档位（0 = 不报，1 = 3 s，2 = 10 s，3 = 60 s）。
    ///
    /// 【为什么是三档】3 s 回答"这一轮在做什么"，10 s 回答"哪个分量按住了它"，
    /// 60 s 回答"它还没结束，而且没有自动收敛的迹象"。三档各自一句话，读日志时
    /// 不需要再从时间戳反推阶段。
    pub(super) fn pending_report_stage(elapsed: std::time::Duration) -> u8 {
        if elapsed >= std::time::Duration::from_secs(60) {
            3
        } else if elapsed >= std::time::Duration::from_secs(10) {
            2
        } else if elapsed >= Self::PENDING_REPORT_AFTER {
            1
        } else {
            0
        }
    }

    /// 维护 pending 计时段，并在持续过久时把**六个分量**并排打出来。
    #[allow(clippy::too_many_arguments)]
    pub(super) fn note_pending_components(
        &self,
        pending: bool,
        generation: u64,
        applied: u64,
        host: bool,
        inventory: bool,
        analysis: bool,
        rendering: bool,
    ) {
        if !pending {
            *self.pending_since.lock_or_recover() = None;
            self.pending_report_stage.store(0, Ordering::Release);
            return;
        }
        let started = {
            let mut since = self.pending_since.lock_or_recover();
            *since.get_or_insert_with(Instant::now)
        };
        let elapsed = started.elapsed();
        let stage = Self::pending_report_stage(elapsed);
        if stage == 0 || stage <= self.pending_report_stage.load(Ordering::Acquire) {
            return;
        }
        self.pending_report_stage.store(stage, Ordering::Release);
        let requested = self.render_requested.load(Ordering::Acquire);
        // 六位读数的第一位为 1 就是"卡在哪"；把它翻成一个词，日志不必再逐个位读。
        let blocked = if host {
            "host"
        } else if inventory {
            "inventory"
        } else if analysis {
            "analysis"
        } else if rendering {
            "rendering"
        } else {
            "settle"
        };
        let level = if stage >= 2 {
            log::Level::Warn
        } else {
            log::Level::Debug
        };
        // 【"在算"与"卡住"必须能分开】`blocked=analysis` 只说得出"在等分析"，说不出
        // "分析还在推进"还是"它早就停了"。这两个数就是那条分界：`assembly_pending` 是
        // 等重组的根数（会收敛到 0），`queued_updates` 是还没被消费的分析回执。
        let assembly_pending = self.pitch_assembly_pending.lock_or_recover().len();
        let queued_updates = self.analysis_updates.lock_or_recover().try_iter().count();
        // 【第三个分界：批次进度本身】上面两个数说的是"还有多少回执没消费"，而
        // `blocked=analysis` 现场最常见的那一档是**分析线程正在算**（一条 6.6 万帧的
        // clip 要几秒）。那一档里两个数都是 0，读起来与"它早就停了"完全同形。
        // 把批次进度原样带出来：`3/52` 在动就是正常，停在同一个数就是卡住。
        let analysis_progress = hifishifter_kernel::pitch_clip::get_clip_pitch_batch_progress()
            .map_or_else(
                || "none".to_owned(),
                |batch| {
                    format!(
                        "{}/{} ({:.0}%)",
                        batch.completed_clips,
                        batch.total_clips,
                        batch.progress * 100.0,
                    )
                },
            );
        hifishifter_kernel::log_limiter::emit_limited_key(
            level,
            "state.pending.stuck",
            format_args!(
                "[state] pending for {:.1}s (stage={stage}, blocked={blocked}): generation={generation} applied={applied}                  host={} inventory={} analysis={} rendering={} requested={requested} assembly_pending={assembly_pending} queued_updates={queued_updates} analysis_progress={analysis_progress}",
                elapsed.as_secs_f32(),
                u8::from(host),
                u8::from(inventory),
                u8::from(analysis),
                u8::from(rendering),
            ),
        );
    }
}
