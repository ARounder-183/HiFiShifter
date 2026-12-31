//! `EditorSession` 的 **出站发布域命令**：UI 时间线/播放头/应用状态的出站投递、
//! 显示波形保留。
//!
//! 【为什么单独一个文件】出站桥的预算/去重/最新者胜语义集中在这一层。
//! 方法自 `session.rs` 的巨型 `impl` 块机械搬家而来 —— 会话语义不动。

use super::*;

/// 显示波形缓存要连续缺席几轮**完整枚举**才算删除。
///
/// 【为什么是 3】一次结构编辑（粘贴 / 删除 / 分割）会让清单在 1–2 轮里不完整；3 轮
/// 给了重连一个明确的窗口，也让"真的删掉了"在 ~60 ms 内被回收。
pub(super) const WAVEFORM_MISS_ROUNDS: u8 = 3;
impl EditorSession {
    pub(in crate::editor) fn ui_clip_id(&self, native: &str) -> String {
        format!("{}{native}", self.namespace)
    }

    pub(in crate::editor) fn param_block_view_payload(&self, root: &str) -> Result<Value, String> {
        // 【锁序】先取时间线快照并释放，再读文档编辑集；绝不在持时间线锁时取 edits。
        let timeline = self
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .clone();
        if !timeline.tracks.iter().any(|track| track.id == root) {
            return Err("unknown root parameter line".into());
        }
        let native = root.strip_prefix(&self.namespace).unwrap_or(root);
        let edits = if let Some(document) = self.document() {
            document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                .param_block_edits
                .get(native)
                .cloned()
                .unwrap_or_default()
        } else {
            timeline
                .params_by_root_track
                .get(root)
                .map(|params| params.param_block_edits.clone())
                .unwrap_or_default()
        };
        let view = hifishifter_kernel::param_blocks::compose_param_block_view(
            &timeline,
            root,
            &edits,
            timeline.frame_period_ms(),
        )?;
        Ok(json!({
            "ok": true,
            "editRevision": view.edit_revision,
            "layoutKey": view.layout_key,
            "framePeriodMs": view.frame_period_ms,
            "blocks": view.blocks,
            "orphanCount": view.orphan_count,
            "analysisPending": view.analysis_pending,
            "curveRevision": self.authority_revision(),
            "edits": edits,
        }))
    }

    /// 重建并发布 GUI 线程可读的片段索引。
    ///
    /// 【调用点】凡是"时间线内容可能变了"的发布点。多调一次只是重建一份几百字节的
    /// 索引；漏调一次的表现是"关闭间隙算错位 / 改名说不是 active take"。
    pub(super) fn publish_ui_index(&self, timeline: &hifishifter_kernel::state::TimelineState) {
        let clips = timeline
            .clips
            .iter()
            .map(|clip| {
                let midi = clip.active_take().midi_take.as_ref();
                UiClip {
                    id: clip.id.clone(),
                    track_id: clip.track_id.clone(),
                    start_sec: clip.start_sec,
                    length_sec: clip.length_sec,
                    active_take_id: clip.active_take_id.clone(),
                    midi_pitch_source: midi.map(|data| data.pitch_source).unwrap_or_default(),
                    midi_preview: midi.map(|data| data.preview),
                }
            })
            .collect::<Vec<_>>();
        let index = UiIndex {
            clips,
            selected_track_id: timeline.selected_track_id.clone(),
            bpm: timeline.bpm,
        };
        *self.ui_index.lock_or_recover() = Arc::new(index);
    }

    /// GUI 线程可读的整份索引快照（**不会等待投影**）。
    pub(crate) fn ui_index(&self) -> Arc<UiIndex> {
        self.ui_index.lock_or_recover().clone()
    }

    /// 发布宿主轨道快照：**清单投影之后**调用（无文档时为空表）。
    ///
    /// 【为什么单独发布、不塞进 `publish_ui_index`】后者的调用频率是"派生数据变了"，
    /// 而这份快照的输入是 `document.ui_tracks` —— 它只在清单被重新投影时变。塞进
    /// 高频路径会每轮克隆一次整份清单（含 items / takes），而读者一次也用不上。
    ///
    /// 【为什么重新按 `track.id` 建键】`ui_tracks` 的主键是**宿主 GUID**，而所有调用方
    /// 手上拿的是编辑器轨道 id（`host-track-{guid}`，见 `UiTrack::id`）。照抄那张表等于
    /// 让每次查找都落空 —— 而落空的表现是"目标轨不在宿主清单里"，不是编译错误。
    pub(in crate::editor) fn publish_host_tracks(&self) {
        let tracks = match self.document() {
            Some(document) => document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks)
                .values()
                .map(|track| (track.id.clone(), track.clone()))
                .collect(),
            None => Default::default(),
        };
        *self.host_tracks.lock_or_recover() = Arc::new(tracks);
    }

    /// 宿主清单里的一条轨道（克隆返回；`None` = 这条轨不在本实例的清单里）。
    ///
    /// 【为什么按 id 查而不是给整张表】调用方只要"这条轨的写目标 / 排序"，而表本身
    /// 属于会话；给引用等于把锁活多久交给调用方（与 `with_workspace` 同一理由）。
    pub(crate) fn host_track(&self, id: &str) -> Option<crate::host::UiTrack> {
        self.host_tracks.lock_or_recover().get(id).cloned()
    }

    /// 把文档合成出来的显示数组装进本会话的时间线（**只读**，不提交任何编辑）。
    pub(super) fn refresh_display_from_document(&self) {
        let Some(document) = self.document() else {
            return;
        };
        let Ok(view) = document.workspace_view() else {
            return;
        };
        {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            self.install_document_params(&mut timeline, view.params.as_ref());
        }
        // 【票据必须一起前进】这份视图就是"编辑器此刻读到的"那一份；不同步
        // `loaded`，下一次提交的差分基线就落后一代（把宿主几何差异当成用户改动），
        // 而渲染入口也会拿到过期的 edit/model/scope。
        if let Ok(versions) = document.editor_versions() {
            let mut loaded = self.loaded.lock_or_recover();
            if loaded.initialized {
                loaded.edit = versions.0;
                loaded.model = versions.1;
                loaded.scope = versions.2;
                loaded.view = Some(view);
            }
        }
        self.publish_timeline_derived();
    }

    /// 派生发布：只让 GUI / 渲染看到新数组，**绝不**把它当成用户编辑提交。
    ///
    /// 【为什么只有**真的变了**才推进版本】本函数会被渲染入口在每一轮
    /// `complete_cached_analysis` 里调用；而 Capture 的渲染版本闸读
    /// `timeline_revision`。若在这里无条件推进，一次渲染刚结束就又把版本推高一格，
    /// 下一轮准备立刻判定"输入变了"并重渲染 —— 自激循环，状态栏会永远显示「渲染中」。
    /// 内容没变时连 `revision_bumps_publish` 也不该涨：它存在的意义正是把这种
    /// "内部路径每轮都在推进版本"从健康状态里区分出来（见 `log_revision_bumps`）。
    pub(in crate::editor) fn publish_timeline_derived(&self) {
        let (clip_count, mut fingerprint) = {
            use std::hash::{Hash, Hasher};
            let timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            let mut audio = std::collections::hash_map::DefaultHasher::new();
            // 【为什么用渲染指纹而不是 GUI 指纹】这一份指纹的唯一读者是"要不要重渲染"，
            // 而渲染输入是曲线本身，不含分析键。键的 presence 位与键字符串此前都进了
            // 这份哈希：一次 INVALIDATE（键清空又立即被缓存组装填回**同样的曲线**）或
            // 一次重载清键，都会让指纹推进 ⇒ 版本闸永远追不上 ⇒ 每次播放/重载都排一轮
            // 输出逐位相同的真渲染（REAPER 23:40:34 与 VEGAS 23:43:56~23:44:30 实测，
            // 后者 30 秒 15 轮 mixdown）。曲线内容变化仍会推进 —— 真重算不漏。
            hifishifter_kernel::state::timeline_render_fingerprint(&timeline).hash(&mut audio);
            // Baseline completion can affect audio even when an explicit pitch
            // edit stays unchanged, including Capture's derived dynamics.
            // `pitch_assembly_partial` 保留：它标记"组装还没收口"，此刻的曲线不是成品。
            let mut roots: Vec<_> = timeline.params_by_root_track.iter().collect();
            roots.sort_by_key(|(root, _)| *root);
            for (root, params) in roots {
                root.hash(&mut audio);
                params.pitch_assembly_partial.hash(&mut audio);
            }
            self.publish_ui_index(&timeline);
            (timeline.clips.len(), audio.finish())
        };
        self.clip_count.store(clip_count as u64, Ordering::Release);
        if let Some(document) = self.document() {
            fingerprint ^= document
                .editor_audio_revision
                .load(Ordering::Acquire)
                .rotate_left(31);
        }
        let changed = {
            let mut previous = self.derived_audio_fingerprint.lock_or_recover();
            if *previous == Some(fingerprint) {
                false
            } else {
                *previous = Some(fingerprint);
                true
            }
        };
        if changed {
            self.revision_bumps_publish.fetch_add(1, Ordering::Relaxed);
            self.timeline_revision.fetch_add(1, Ordering::AcqRel);
            self.request_render();
        }
        self.notify_timeline();
    }

    /// 清单结构与普通fade独立同步；ARA未ready时也通知新增/删除，不清空曲线、选择或历史。
    /// `adopt_view` 只在 `refresh_host` 这条路径上为真：那里补丁之后需要立刻换一份
    /// 基线。`ensure_loaded` 内部那次调用传 false —— 它的末尾会用快照自己的视图覆盖，
    /// 重复取一次只是白做一次投影。
    pub(in crate::editor) fn refresh_ui_geometry(
        &self,
        document: &DocumentSession,
        adopt_view: bool,
    ) {
        let version = document.ui_geometry_revision.load(Ordering::Acquire);
        let presentation = document.presentation_revision.load(Ordering::Acquire);
        // 【两个代次都要比】几何没变而内容变了（装配发布 / 源状态变化 / 宿主写回后的
        // fade 投影）恰恰是本轮要修的那一类：只看几何会让它永远等不到重画。
        if version == self.ui_geometry_version.load(Ordering::Acquire)
            && presentation == self.ui_presentation_version.load(Ordering::Acquire)
        {
            return;
        }
        // 先冻结可用fade，再合并清单；只确认开始时的代次，期间的新变化留到下一轮。
        let fades = document.ui_fade_projection().ok();
        let reverse_paths = self.loaded.lock_or_recover().reverse_paths.clone();
        // 这一轮淡变发布的读数（在时间线作用域里算，出了作用域再写日志）。
        // 【先重算音乐投影：必须在持时间线锁之前】`project_plugin_musical_context_locked`
        // 要锁 `document.edits`，而 actor 的写入路径按 `edits → timeline` 取锁 ——
        // 持编辑器时间线锁再取 edits 是反向嵌套（ABBA 死锁）。所以先在临时时间线上算
        // 出投影（不持任何时间线锁），再只持时间线锁拷两个字段。
        // 【为什么每轮都做】`set_host_tempo_map` 只写文档的槽；时间线的 `tempo_map` 由
        // 这里按缓存键重算 —— 否则宿主改速度后网格要等到下一次完整重载才动。
        let (musical_projection, local_layer) = {
            let edits = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
            let plugin_tempo_map = edits.tempo_map.clone();
            let local_layer = edits.local_timeline.clone();
            let mut scratch = hifishifter_kernel::state::TimelineState::default();
            document
                .project_plugin_musical_context_locked(&mut scratch, plugin_tempo_map.as_deref());
            (scratch, local_layer)
        };
        let mut fade_readout: Option<FadeReadout> = None;
        {
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            self.retain_display_waveforms(&mut timeline, false);
            document.present_host_inventory(&mut timeline, &self.namespace);
            document.present_host_midi_locked(&mut timeline, &self.namespace);
            {
                // 本地层先叠加，私有分组才能把本地轨作为根/父级应用。
                let mut scratch = crate::editor::origins::TimelineOrigins::default();
                crate::editor::local_timeline::present_local_layer(
                    &mut timeline,
                    &local_layer,
                    &self.namespace,
                    &mut scratch,
                );
            }
            document.present_private_groups(&mut timeline, &self.namespace);
            // 与 `ensure_loaded` 同一条不变量：清单之后必须补一次事实投影，
            // 否则增量刷新会把已经复原的正向窗口重新打回镜像。
            document.project_host_take_facts_locked(&mut timeline);
            timeline.project_scale_notes = musical_projection.project_scale_notes;
            timeline.tempo_map = musical_projection.tempo_map;
            Self::restore_materialized_source_paths(&mut timeline, &reverse_paths);
            self.retain_display_waveforms(&mut timeline, true);
            // 【补丁，不是替换】见 `FadeProjection`：只有这一轮宿主几何真的说得出来的
            // clip 在补丁里。不在里面的 clip **保持清单刚写下的宿主真值** —— 此前这里
            // 是「整份工作区时间线覆盖上来」，而那份时间线的淡变值在装配重跑之后是 0，
            // 于是宿主几何缓存一失效（一次装配发布就会让它失效），**所有** clip 的淡变
            // 包络同时闪回 0 长度。
            //
            // 【为什么不再顺手抄 muted / gain / take.gain】`present_host_inventory` 上面
            // 已经按同一个 `UiItem` 写过 muted 与 gain；而 `take.gain = clip.gain` 那一行
            // 违反 `decorate_item_gain` 的契约（take 增益是**另一个旋钮**，不该被 item
            // 增益顶替）。淡变补丁只做它自己那件事。
            if let Some(projection) = fades {
                crate::editor::workspace::apply_fade_projection(
                    &mut timeline,
                    &projection,
                    &self.namespace,
                );
                fade_readout = Some(Self::fade_readout(&timeline, &projection));
            }
            self.publish_duration(timeline.project_sec);
            self.publish_ui_index(&timeline);
        }
        // 清单刚被重写过 ⇒ 立刻发布轨道快照（宿主线程读它，不读 `ui_tracks`）。
        self.publish_host_tracks();
        // 【读数必须在释放时间线之后写】`emit_limited_key` 自己有一把锁，而这里已经
        // 踩过一次「在时间线作用域里再取一把锁」的亏（见 `sync` 的模块文档）。
        if let Some(readout) = fade_readout {
            Self::emit_fade_readout(readout);
        }
        // 宿主清单已经换成这一轮几何：先做一次参数几何事务，再读派生视图。
        // 失败时不推进版本，下一轮重试同一 delta。
        let geometry_report = match document.reconcile_parameter_geometry() {
            Ok(report) => report,
            Err(error) => {
                // 【为什么必须限流】这条路径由 20 ms 的视图定时器驱动，而"工作区轨道身份
                // 还没长成"会连续成立几百毫秒到几秒。逐轮 `warn!` 在一份现场日志里留下过
                // 3493 行同一条消息 —— 它把真正有用的那几行淹掉了，而它要表达的信息只是
                // "还在等，还没好"。改成按 key 限流之后，同一个窗口内只出现一条，并在下一条
                // 真的写出去时带上"期间被压掉了多少条"的计数（见 `emit_limited_key`）。
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.geometry.deferred",
                    format_args!("[ara] parameter geometry deferred: {error}"),
                );
                return;
            }
        };
        // 【几何变了 ⇒ 原线立刻重组装】见 `pitch_ledger`：布局键是"这份曲线属于哪一份
        // 摆放"的唯一答案，而布局刚刚变了。
        //
        // 【为什么必须在这里，而不是等 GUI 取参数】重组装此前只由 `get_param_frames`
        // （前端 20 ms 轮询）驱动。参数面板没打开时，移动/拉伸**不会**更新原线 ——
        // 用户看到的是"线不动"，而渲染用的参考 F0 也是旧的。几何事务是"布局变了"
        // 这个事实的**唯一**产出点，所以组装必须挂在它后面。
        self.reassemble_pitch_after_geometry(&geometry_report.touched_roots);
        // 【版本号必须在 adopt **成功之后**才推进】否则一次失败的 adopt 会把
        // `ui_geometry_version` 推到最新，之后每轮都早退 —— 会话永久停在旧数组上，
        // 用户看到的就是"切屏回来参数线回退"。
        // 清单与完整加载都会重建 Takes，必须用同一个恢复入口。
        {
            let edits = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
            let mut timeline = self
                .timeline
                .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
            self.restore_plugin_clip_state(&edits, &mut timeline);
            let mut origins = self.origins.lock_or_recover();
            *origins = document.origins.lock_or_recover().clone();
            crate::editor::local_timeline::present_local_layer(
                &mut timeline,
                &edits.local_timeline,
                &self.namespace,
                &mut origins,
            );
            origins.prune(&timeline);
        }
        let mut adopted = !adopt_view;
        // 【take 事实也是几何】清单改写了 clip 的方向 / Loop / 窗口 ⇒ 图集几何变了 ⇒
        // 视图（`edits.params`）必须重建，基线必须跟着换。否则下一次提交会拿
        // "旧方向下的数组"当基线 —— 那正是"改完倒放再改参数，线整体错位"的形状。
        if adopt_view {
            if let (Ok(view), Ok(versions)) =
                (document.workspace_view(), document.editor_versions())
            {
                let initialized = {
                    let mut loaded = self.loaded.lock_or_recover();
                    let initialized = loaded.initialized;
                    if initialized {
                        loaded.view = Some(view.clone());
                        loaded.edit = versions.0;
                        loaded.model = versions.1;
                        loaded.scope = versions.2;
                    }
                    initialized
                };
                if initialized {
                    // 【写点 B 的实体】视图重建了，就必须落到 **GUI 读的那份数组** 上。
                    //
                    // 少这一句，"移动 item" 只会把 clip 挪走、把曲线留在原地（用户
                    // 报的"参数线不跟随"）；而"分割"因为推进了 edit/scope、走了
                    // 整份重载，看起来又是对的 —— 两条路径在这里分叉。
                    let roots = {
                        let mut timeline = self
                            .timeline
                            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
                        // 视图里的参数**就是**这一轮的完整显示（基线 + 编辑），
                        // 因此整份装上即可 —— 但必须映射 id 空间（见 `install_document_params`）。
                        self.install_document_params(&mut timeline, view.params.as_ref());
                        timeline.params_by_root_track.len()
                    };
                    adopted = true;
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "ara.projection",
                        format_args!(
                            "[ara] projection epoch={} roots={roots}",
                            self.ui_geometry_version.load(Ordering::Acquire)
                        ),
                    );
                }
            }
        }
        if adopted {
            // 与 `ui_geometry_version` 同一条纪律：**投影成功之后**才推进，失败留给下一轮。
            // 这里重新读一次呈现代次而不是用函数开头那个快照：投影期间到来的新一代必须
            // 留到下一轮（否则那一代会被静默吞掉，界面上永远差一次更新）。
            self.ui_geometry_version.store(version, Ordering::Release);
            self.ui_presentation_version
                .store(presentation, Ordering::Release);
        }
        // 【几何变了就必须重发参考曲线】这条增量路径此前**从不**调用
        // `emit_clip_pitch_data_if_changed`：只有整份重载（`ensure_loaded`）会发。
        // 于是移动（源窗口不变）看起来正常，而拉伸 / 裁剪 / 分割（源窗口变了）之后
        // 旧曲线被前端判 stale，补取又只认"完全没有曲线"，参考线就永久消失。
        //
        // 位置必须在 `reconcile_parameter_geometry` / `install_document_params` 之后：
        // 曲线要从**新几何**的 clip 上构建。
        self.emit_clip_pitch_data_if_changed();
        self.notify_timeline();
    }

    /// mute只撤销播放分配，不撤销已经生成的显示波形；take更换/真实删除不沿旧缓存猜。
    ///
    /// 【两条纪律】
    /// 1. **缺席不是删除**：只在"本轮枚举完整"且"连续 [`WAVEFORM_MISS_ROUNDS`] 轮
    ///    缺席"时才淘汰。`ui_tracks` 会不完整（授权抖动 / folder 后代读失败 / region
    ///    尚未重发），把一次缺席当删除会让"静音一个 item 再解除"永久丢掉波形。
    /// 2. **恢复有两个来源**：缓存，以及 `edit_sources` 里那份 PCM 的身份。缓存被
    ///    淘汰、或会话重建后缓存为空，都还能从"本实例手里有这条源的采样"这一事实
    ///    恢复出波形，而不是停在"等待 REAPER 提供音频"的占位里。
    pub(super) fn retain_display_waveforms(&self, timeline: &mut TimelineState, restore: bool) {
        let Some(document) = self.document() else {
            return;
        };
        // 【先算 PCM 索引，再取 ui_tracks】锁序与 `present_host_inventory` 一致：
        // `region_items`/`edit_sources` 在前，`ui_tracks` 在后。反过来就是死锁窗口。
        let pcm_by_item: std::collections::HashMap<
            String,
            crate::editor::media_identity::PcmFacts,
        > = {
            // 两层：本轮 region → source 的边，以及**只增不减**的历史事实
            // （media_facts，与 present_host_inventory 用的是同一份）。
            let mut facts: std::collections::HashMap<
                String,
                crate::editor::media_identity::PcmFacts,
            > = document
                .media_facts
                .lock_or_recover()
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let pairs = document.item_source_pairs();
            let sources = document.edit_sources.lock_or_recover();
            pairs
                .into_iter()
                .filter_map(|(item, source)| {
                    let pcm = sources.get(&source)?;
                    Some((
                        item,
                        crate::editor::media_identity::PcmFacts {
                            source_id: source,
                            sample_rate: pcm.sample_rate,
                            channels: pcm.planes.len().max(1) as u16,
                            frames: pcm.planes.first().map(Vec::len).unwrap_or(0),
                            has_pcm: true,
                        },
                    ))
                })
                .for_each(|(item, entry)| {
                    facts.insert(item, entry);
                });
            facts
        };
        let complete = document.inventory_is_complete();
        let tracks = document.ui_tracks_snapshot();
        let mut cache = self.display_waveforms.lock_or_recover();
        let actual = tracks
            .values()
            .flat_map(|track| &track.items)
            .map(|item| {
                (
                    format!("{}ara-item-{}", self.namespace, item.geometry.item_id),
                    item.geometry.take_id.clone(),
                )
            })
            .collect::<HashMap<_, _>>();
        let before = cache.len();
        let mut evicted = 0usize;
        // 【"这一轮没看见"永远不是删除证据】见 `retain_display_waveforms` 的文档：
        // `ui_tracks` 会在授权抖动 / folder 后代读失败 / region 尚未重发时整份变空，
        // 而 `complete` 那时仍然可能是 true（它回答的是"枚举方认为覆盖了全部对象"，
        // 不是"这份清单非空"）。现场 `kept=0 evicted=52 complete=true` 就是这么来的：
        // 一次静音把所有波形清空，解除静音时只剩占位。
        //
        // 真正的删除判据只有一条：**这条 clip 已经不在时间线上了**。
        let live_ids = timeline
            .clips
            .iter()
            .map(|clip| clip.id.clone())
            .collect::<std::collections::HashSet<_>>();
        cache.retain(|id, entry| match actual.get(id) {
            // 这一轮在清单里、take 也没换 ⇒ 清零缺席计数。
            Some(take) if *take == entry.0 => {
                entry.2 = 0;
                true
            }
            // take 换了 ⇒ 旧波形是**另一条** take 的，立即丢（宁可占位，也不显示错图）。
            Some(_) => {
                evicted += 1;
                false
            }
            None => {
                if !complete {
                    // 【不完整的枚举不是删除证据】整轮跳过淘汰，也不累计。
                    entry.2 = 0;
                    return true;
                }
                if live_ids.contains(id) {
                    // 【清单缺席、但 clip 还在】静音 / 授权抖动 / 枚举抖动。
                    // 保留缓存并清零计数 —— 下一轮它很可能又出现在清单里。
                    entry.2 = 0;
                    return true;
                }
                entry.2 = entry.2.saturating_add(1);
                if entry.2 >= WAVEFORM_MISS_ROUNDS {
                    evicted += 1;
                    false
                } else {
                    true
                }
            }
        });
        let mut restored_from_pcm = 0usize;
        for clip in &mut timeline.clips {
            if !restore {
                // 采集：这一轮**在清单里**且**有源**的 clip 才是缓存候选。
                if let (Some(take), true) = (actual.get(&clip.id), clip.source_path.is_some()) {
                    cache.insert(clip.id.clone(), (take.clone(), clip.clone(), 0));
                }
                continue;
            }
            // 【T-C3：任何"这一轮丢了源"的 clip 都复用上一份显示波形，不再只限 mute】
            //
            // 【为什么】占位（"等待宿主提供音频"）与"波形稍旧"是两个量级完全不同的
            // 体验：前者让用户以为片段坏了，后者只是一次短暂的内容过期。缓存键含
            // take GUID（见上面的 `retain`），所以换了 take 绝不会复用旧波形。
            // 【恢复的判据是"这条 clip 现在没有波形"，不是"它没有源"】
            //
            // 旧判据 `source_path.is_none()` 假设"有源 ⇒ 有波形"，而波形只能来自
            // `media_facts`。解除静音时 `present_host_inventory` 会把 `source_path` 写
            // 回来（授权还在），于是这条 clip 被跳过 —— 而缓存已经被上一轮淘汰，
            // 结果就是"片段有源、没有波形"，界面停在"等待 REAPER 提供音频"的占位上。
            if !clip.waveform_preview.as_ref().is_none_or(|p| p.is_empty()) {
                continue;
            }
            if let Some((_, old, _)) = cache.get(&clip.id) {
                // 【有源就不覆盖】缓存里的路径可能比清单旧（换 take / 物化路径变了）。
                // 只补**缺**的那一格。
                if clip.source_path.is_none() {
                    clip.source_path = old.source_path.clone();
                }
                clip.duration_sec = old.duration_sec;
                clip.duration_frames = old.duration_frames;
                clip.source_sample_rate = old.source_sample_rate;
                clip.source_channels = old.source_channels;
                clip.waveform_preview = old.waveform_preview.clone();
                for current in &mut clip.takes {
                    if current.source_path.is_none() {
                        current.source_path = old.source_path.clone();
                    }
                    current.duration_sec = old.duration_sec;
                    current.duration_frames = old.duration_frames;
                    current.source_sample_rate = old.source_sample_rate;
                    current.source_channels = old.source_channels;
                    current.waveform_preview = old.waveform_preview.clone();
                }
                continue;
            }
            // 【第二来源：本实例手里的 PCM 身份】缓存淘汰 / 会话重建之后仍然成立，
            // 因为它来自 `region → audio_source → edit_sources`，是文档级事实。
            let Some(guid) = clip
                .id
                .strip_prefix(&format!("{}ara-item-", self.namespace))
            else {
                continue;
            };
            let Some(facts) = pcm_by_item.get(guid) else {
                continue;
            };
            // 【有源就不覆盖】`facts.source_id` 是 ARA 的 persistent id，不是文件路径。
            // 它只在"这条 clip 完全没有源"时才是唯一可用的身份（渲染侧认它）。
            if clip.source_path.is_none() {
                clip.source_path = Some(facts.source_id.clone());
            }
            clip.source_sample_rate = Some(facts.sample_rate);
            clip.source_channels = Some(facts.channels);
            clip.duration_frames = Some(facts.frames as u64);
            clip.duration_sec = Some(if facts.sample_rate == 0 {
                0.0
            } else {
                facts.frames as f64 / f64::from(facts.sample_rate)
            });
            for current in &mut clip.takes {
                facts.apply(current);
            }
            restored_from_pcm += 1;
        }
        // 【为什么要把"谁没有波形"打出来】这一行此前只回答"缓存里还剩几条"，
        // 而用户报的是"这个片段没有波形"。两个数字之间差的就是**名单**：
        // 有 52 条 clip、缓存 30 条，到底是哪 22 条空着，只能靠这一格说。
        // 最多 8 条 —— 再多就没人读了，而前 8 条已经足够指认"是整轨还是零星"。
        let missing = timeline
            .clips
            .iter()
            .filter(|clip| clip.waveform_preview.as_ref().is_none_or(|p| p.is_empty()))
            .map(|clip| {
                clip.id
                    .strip_prefix(&self.namespace)
                    .unwrap_or(&clip.id)
                    .to_owned()
            })
            .take(8)
            .collect::<Vec<_>>();
        let missing_total = timeline
            .clips
            .iter()
            .filter(|clip| clip.waveform_preview.as_ref().is_none_or(|p| p.is_empty()))
            .count();
        //
        // 【为什么是边沿触发】同一轮发布里这个函数会被调用两次（载荷一条、渲染一条），
        // 于是同一份读数写成两行 —— 现场读数噪声直接翻倍。按结论去重之后，只有"缓存
        // 真的变了"才写，而"变了"正是要回答的那件事。
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Debug,
            "hfs.waveform-cache",
            (
                before,
                cache.len(),
                evicted,
                restored_from_pcm,
                complete,
                missing_total,
                timeline.clips.len(),
            ),
            || {
                format!(
                    "[hfs] waveform cache: kept={} evicted={} restored_from_pcm={} complete={} missing={}/{} [{}]",
                    cache.len(),
                    evicted,
                    restored_from_pcm,
                    complete,
                    missing_total,
                    timeline.clips.len(),
                    missing.join(",")
                )
            },
        );
    }
    /// 本会话的宿主时钟：ARA 形态是文档的，Capture 形态是 owner 自己的。
    ///
    /// 【为什么必须有这一条】`transport()` 与 `playback_state()` 此前只读**文档**时钟，
    /// 而 Capture 形态没有文档 —— 于是两者恒定返回 `(0, false)`：插件 UI 的播放光标
    /// 钉在 0，且永远认为宿主没在播放。而宿主位置其实一直写着（`observe_transport` 在
    /// **每个音频块**上写 owner 的时钟），只是没有任何一条命令去读它。
    ///
    /// 【为什么 owner 的时钟在这里就一定有值】它由 `setupProcessing` 装载
    /// （见 `ExtensionOwner::arm_capture_rendering` 的调用点），而那是宿主在任何
    /// `process` 之前的确定性时刻 —— 与窗口开没开无关。
    /// 把工程时长同时写进本地原子与宿主时钟。
    ///
    /// 【为什么两处都要】`playback_state`（轮询）读本地那个；推送载荷由 GUI 线程直接从
    /// 时钟构造，它读不到会话 —— 而两条通道的载荷必须**同形**，否则前端 reducer 就会
    /// 为同一份语义写两套实现（那正是推送通道"缺 `ok` 就整条死掉"的成因）。
    pub(super) fn publish_duration(&self, seconds: f64) {
        self.project_duration
            .store(seconds.to_bits(), Ordering::Release);
        if let Some(clock) = self.host_clock() {
            clock.publish_duration(seconds);
        }
    }

    /// 只读宿主原子时钟；重合成阻塞actor时UI仍取得新鲜播放态，不借编辑timeline锁。
    ///
    /// 【为什么载荷要带 `position_source`】"位置是 0"有四种含义（见 `Provenance`），
    /// 而界面上它们都画成同一条竖线。把来源与年龄一起交出去之后，下一次现场不必再
    /// 从"光标不动"反推是宿主没给、还是我们没读。
    pub(in crate::editor) fn playback_state(&self) -> Value {
        let clock = self.host_clock();
        let view = clock.as_ref().map(|clock| clock.read_view());
        let (position, playing) =
            view.map_or((0., false), |view| (view.position_sec, view.playing));
        self.note_playhead_sample(playing);
        self.note_transport_stall(position, playing);
        let mut payload = json!({"ok":true,"is_playing":playing,"waiting_for_render":false,
            "target":if playing {Some("synthesized")} else {None},"base_sec":0.,
            "position_sec":position,"duration_sec":f64::from_bits(self.project_duration.load(Ordering::Acquire)),
            // 【为什么如实报而不是恒真】这个字段的语义是"上面那个位置来自宿主"。
            // Capture 形态下时钟来自 owner（同样是宿主写入的），因此也为真；
            // 两条都没有时它是假 —— 前端据此知道那个 0 不是"宿主在 0"。
            "host_authoritative":clock.is_some()});
        if let Some(view) = view {
            payload["position_source"] = json!(view.provenance.as_str());
            payload["position_age_ms"] = json!(view.age_ms);
            payload["seek_pending"] = json!(view.seek_pending);
            // 【两条通道共用同一个乱序判据】推送与轮询是同一份语义的两个来源；
            // 只有轮询带序号时，晚到的推送仍然能把光标拽回去。
            payload["sample_seq"] = json!(view.sample_seq);
        }
        payload
    }

    pub(in crate::editor) fn emit(&self, event: &str, payload: Value) {
        let document = self.document();
        let views = {
            // 【只筛不删】删除一条视图是 `revoke_closed_views` / `close` 的职责 ——
            // 它们删除时**同时关掉回信口**。这里顺手删掉的旧写法有两个后果：视图被
            // 静默丢弃（前端永远等一条不会来的回复，而 `enqueue`/`response` 都以为
            // 它还活着），以及"组件 stop 同步撤销"这条契约时对时错（actor 的一次
            // `emit` 与 stop 撞上就赢）。发通知的路径不该改动会话状态。
            self.views
                .lock_or_recover()
                .values()
                .filter(|view| {
                    !view.sink.closed.load(Ordering::Acquire)
                        && view.route_is_live(document.as_ref())
                })
                .map(|view| view.sink.clone())
                .collect::<Vec<_>>()
        };
        for sink in views {
            sink.event(json!({"version":1,"viewId":sink.view_id,"event":event,"payload":payload}));
        }
    }

    /// 「参数曲线需要重取吗」的当前版本（时间线载荷携带它，见字段说明）。
    ///
    /// 【为什么它住在会话上】两个写者都在会话里：曲线写入（`mark_dirty`）与基线
    /// 真的换了（`note_analysis_baseline_published`）。放在文档上会让"这条轨现在
    /// 该画哪份原线"变成跨两个对象的一致性问题，而它本来就是会话的呈现事实。
    pub(crate) fn params_revision(&self) -> u64 {
        self.params_revision.load(Ordering::Acquire)
    }

    /// 复用原GUI已订阅的刷新事件；共享选轨/曲线变化让所有视图重取同一个权威payload。
    ///
    /// 【内容没变就不通知】判据是 [`Self::published_fingerprint`]：只要用户能看出
    /// 区别的量没变，前端手上那份就是最新的 —— 再让它取一次只会多造一棵对象图。
    /// 这条判据是"通知 → 前端重取 → 重取推动上游 → 再通知"那个环的**唯一**出口。
    pub(in crate::editor) fn mark_metadata_dirty(&self) {
        // 见 `timeline_revision` 的字段说明：它是"编辑 ∪ 发布"的并集。
        self.timeline_revision.fetch_add(1, Ordering::AcqRel);
        // 【标脏走文档级名单】见 `DocumentSession::mark_host_dirty`：它遍历的正是
        // `flush_all_dirty()` 冲刷的那张表。旧实现按 `view.route` 标脏，而冲刷走
        // `live_links()` —— 两份名单只在"视图恰好登记过"时才重合，于是标记可能落在
        // 一个永远没人冲刷的对象上（症状二的成因 A）。
        if let Some(document) = self.document() {
            document.mark_host_dirty();
        }
        // 【视图那条链路仍然单独标一次】`mark_host_dirty` 只认得出"owner → 文档"这条
        // 关系；绑定还没建立（前端刚连上、还没 `bind`）时它认不出这条链路，而那一笔
        // 编辑确实发生了。多标一次是幂等的。
        let views = self.views.lock_or_recover();
        for view in views.values() {
            if let Some((link, _)) = &view.route {
                link.mark_dirty();
            }
        }
    }

    pub(in crate::editor) fn notify_timeline(&self) -> bool {
        let fingerprint = self.published_fingerprint();
        {
            let mut last = self.notified_fingerprint.lock_or_recover();
            if *last == Some(fingerprint) {
                return false;
            }
            *last = Some(fingerprint);
        }
        self.host_version.fetch_add(1, Ordering::AcqRel);
        self.emit(
            "plugin_host_changed",
            json!({"version":self.host_version.load(Ordering::Acquire)}),
        );
        true
    }

    pub(super) fn emit_state(&self) {
        let state = self.state();
        // 【顺序：先存缓存、再投递事件】事件投递可能失败（队列满 / 视图已关），
        // 而缓存是状态栏 250 ms 轮询的唯一读源 —— 它必须总是有值可答。
        self.store_apply_state(&state);
        self.emit("plugin_apply_state", state);
    }

    /// 立刻重算一次状态并放进缓存（构造、命令收尾、渲染阶段变化时调用）。
    pub(crate) fn publish_apply_state(&self) {
        let state = self.state();
        self.store_apply_state(&state);
    }

    /// 把一份算好的状态放进叶子缓存。
    fn store_apply_state(&self, state: &Value) {
        let mut cache = self
            .apply_cache
            .write()
            .unwrap_or_else(|error| error.into_inner());
        *cache = Some(std::sync::Arc::new(state.clone()));
    }

    /// 状态快照的**无锁**读源（GUI 线程用）。
    ///
    /// 【为什么是 "没有就答 busy" 而不是 "没有就现算"】现算就是回到 `state()`，
    /// 也就是回到那组会与编辑命令互锁的时间线/文档锁。宁可让前端多等一拍（它本来
    /// 就 250 ms 轮询一次），也不要在 GUI 线程上制造一次 ABBA。
    pub(crate) fn apply_state(&self) -> Value {
        let cached = self
            .apply_cache
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .clone();
        let Some(mut state) = cached.map(|state| (*state).clone()) else {
            return Self::busy_apply_state();
        };
        // 【渲染那五个读数**必须现算**】缓存里的它们只反映"上一次命令收尾那一刻"：
        // 一轮渲染在两条命令之间开始并结束时，缓存从头到尾都是 `false`；反过来，
        // 缓存若停在"正在渲染"，它会把一轮早已结束的作业一直报下去。
        //
        // 轮询方（4 Hz）问的正是"**现在**在不在渲染"，所以这五个量每次都要重读。
        // 它们是原子量 / 叶子锁上的几个数，代价与一次 `Arc` 克隆同级 —— 而其余
        // 字段（`param_health` 的整份权威快照、`edit_health`、`audible_state`）
        // 仍然只由 actor 在命令收尾算，ABBA 的那条理由没有被破坏。
        let readout = self.render_readout();
        // 【`audible_state` 必须与 `render_audible_stale` 一起现算】它是四档字符串，
        // 而其中两档由渲染读数决定（见 `state()`）：只覆盖 `render_audible_stale` 而
        // 留着缓存里的 `audible_state`，同一份载荷会自相矛盾 —— 左侧状态片读前者、
        // 右侧读后者，两句话说的不是同一件事。剩下两档（`awaiting-analysis` /
        // `current`）只需要缓存里那个 `analysis_pending`。
        let cached_analysis_pending = state
            .get("analysis_pending")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let audible_state = if !readout.serviceable {
            "preparing"
        } else if readout.audible_stale() {
            "stale"
        } else if cached_analysis_pending {
            "awaiting-analysis"
        } else {
            "current"
        };
        if let Some(object) = state.as_object_mut() {
            object.insert("rendering_active".into(), json!(readout.visible));
            object.insert("render_progress".into(), json!(readout.progress));
            object.insert("render_pass".into(), json!(readout.ticket));
            object.insert("render_stage".into(), json!(readout.stage));
            object.insert(
                "render_audible_stale".into(),
                json!(readout.audible_stale()),
            );
            object.insert("audible_state".into(), json!(audible_state));
        }
        state
    }

    /// "状态还没算出来"的同形载荷。
    ///
    /// 【为什么它是 `busy` 而不是一个错误】一个刚插上、还没有任何命令跑过的
    /// 会话**不是**故障。把它答成 Err，状态栏就会画一条红条
    /// （`尚未应用：BackendInvokeError: ...`），而用户什么都没做错。
    /// 同形载荷让前端不需要任何特判：它只多认一个 `busy` 位。
    pub(crate) fn busy_apply_state() -> Value {
        json!({
            "mode": "ara",
            "generation": 0,
            "applied_generation": 0,
            "pending": false,
            "analysis_pending": false,
            "rendering_active": false,
            "host_version": 0,
            "error": Value::Null,
            "connected": true,
            "ready": false,
            "busy": true,
        })
    }
}
