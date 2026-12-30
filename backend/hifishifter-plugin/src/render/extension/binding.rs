//! 宿主适配器绑定、region → item 几何求解、清单刷新与退避。
use super::*;
const HOST_QUERY_BUSY: &str = "host query deferred: document transaction busy";

/// 一次宿主查询的**授权票据**：它冻结了「这一轮枚举是按哪一版事实开始的」。
///
/// 【为什么把原来的四元组变成具名结构】四个分量里有两个版本号，而它们的**作用域
/// 不同**：`scope` 是文档级（只服务文档级缓存令牌：清单代次、几何缓存），
/// `assignment` 是实例级（**唯一**的授权判据）。元组让「哪个是哪个」只能靠位置记 —
/// 而那正是致命之处：旧实现把文档级的那个当授权判据，于是另一个实例的分配抖动会
/// 撤销本实例正在进行的枚举。具名之后，这类混淆在编译期就写不出来。
#[derive(Clone)]
pub(super) struct HostQueryStamp {
    pub(super) document: Arc<super::document::DocumentSession>,
    /// 文档模型代次（`DocumentSession::revision`）。
    pub(super) model: u64,
    /// **文档级**作用域版本：只用于文档级缓存令牌，**不参与本实例授权**。
    pub(super) scope: u64,
    /// **本实例** assignment 版本：唯一的实例级授权判据。
    pub(super) assignment: u64,
    /// 本实例这一轮被分配的 region key（调用方用它建几何/清单）。
    pub(super) keys: Vec<u64>,
}

impl ExtensionOwner {
    /// 登记实例的启动阶段读数（诊断时序用；VST3 外壳在组件创建时调用）。
    ///
    /// 【为什么 pub】外壳是另一个 crate（`hifishifter-vst3`），它持有
    /// `ExtensionOwner` 并在组件创建时打点；共享层内部的打点（ARA 绑定、视图等）
    /// 仍走各自模块。
    pub fn startup_stage(&self, stage: crate::startup::Stage) {
        self.startup
            .mark(stage, self.bound_document_id.load(Ordering::Acquire));
    }

    /// 组件终止独立于Arc尚存与否，旧native entry不能维持可编辑授权。
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }
    /// 已绑定且实例仍存活时的扩展实例指针。
    ///
    /// 【用途】宿主重复 `bindDocumentToExtension` 时，companion 层会先拒绝第二次绑定
    /// （`companion processor is already bound`），`ara_entry::bind` 据此**幂等复用**
    /// 既有实例而不是返回 null —— 否则宿主认为插件未绑定、插件完全无法加载。这里只
    /// 暴露"复用"所需的只读指针，**不改绑定语义**。
    ///
    /// 【为什么还需要 `_for(document)`】只检查 `is_closed()` 会漏掉更常见的一种
    /// 顺序：宿主先绑新文档、旧文档稍后才关闭。此时实例仍绑在旧文档上，
    /// `existing_binding_raw()` 会把**旧文档的扩展实例指针**交回给新文档 ——
    /// 宿主随后对新文档调用 `addPlaybackRegion`，却落在旧文档的 observer 上。
    /// 调用方必须比对文档身份；`existing_binding_raw()` 只保留给"同文档重复绑定"
    /// 的诊断/测试路径。
    pub fn existing_binding_raw(
        &self,
    ) -> Option<*const ara2_bridge::sys::ARAPlugInExtensionInstance> {
        if self.is_closed() {
            return None;
        }
        self.binding
            .lock_or_recover()
            .as_ref()
            .map(ara2_bridge::plugin::ExtensionBinding::as_raw)
    }
    /// 仅当"未关闭、且确实绑定在 `document` 上"时复用既有扩展实例。
    pub(crate) fn existing_binding_raw_for(
        &self,
        document: super::ownership::DocumentId,
    ) -> Option<*const ara2_bridge::sys::ARAPlugInExtensionInstance> {
        if self.is_closed()
            || self.bound_document_id.load(Ordering::Acquire) != document
            || self.bound_document_id.load(Ordering::Acquire) == 0
        {
            return None;
        }
        self.existing_binding_raw()
    }
    /// 当前绑定的**活**文档 id；已关闭/从未绑定为 `None`。
    pub(crate) fn bound_document_id(&self) -> Option<super::ownership::DocumentId> {
        let id = self.bound_document_id.load(Ordering::Acquire);
        (id != 0).then_some(id)
    }
    /// 是否还持有一份扩展绑定（不区分它是哪份文档）。
    pub(crate) fn has_binding(&self) -> bool {
        self.binding.lock_or_recover().is_some()
    }
    /// 本实例**是否绑定过** ARA 文档（历史事实，不随文档关闭回落）。
    ///
    /// 【为什么 ara_entry 需要它】companion 层的"already bound"既可能是"宿主重复绑定
    /// 同一文档"（幂等复用即可），也可能是"宿主重开工程、同一实例要求绑新文档"
    /// （必须复位 companion 再绑）。前者复用，后者复位 —— 两种处理不能互换：
    /// 复用会把已销毁文档的绑定交给宿主，复位则会把还在用的绑定拆掉。
    pub fn was_bound_before(&self) -> bool {
        self.bound_once.load(Ordering::Acquire)
    }
    /// 实时流此刻是否在推进（供"内容更新要不要撤渲染许可"判断）。
    pub(crate) fn realtime_flow_active(&self) -> bool {
        self.realtime_flow.load(Ordering::Acquire)
    }
    /// 读游标接缝读数（诊断线程读；音频线程只写原子）。
    ///
    /// 【为什么要有它】"起播 0.4~0.7 s 一次咔"最直接的量是"读位置跳了多少帧"。
    /// 没有这一行时，判断只能靠听感与代码推理；有了它，一次复现就能回答
    /// "跳了几次、最大多少、宿主纠正过几次"。
    pub(crate) fn seam_summary(&self) -> String {
        let geometry = &self.streams[crate::capture::recorder::ProcessStream::Realtime.index()];
        format!(
            "seam(pos={} corr={} max={} jumps={} last_jump={} counted={} cov(holes={} frames={}))",
            self.rt_last_read_position.load(Ordering::Acquire),
            self.position_corrections.load(Ordering::Relaxed),
            self.max_correction_frames.load(Ordering::Relaxed),
            geometry.jumps.load(Ordering::Acquire),
            geometry.last_jump.load(Ordering::Acquire),
            geometry.counted_blocks.load(Ordering::Acquire),
            self.tape_holes.load(Ordering::Relaxed),
            self.tape_hole_frames.load(Ordering::Relaxed),
        )
    }
    /// 记录一次 companion 绑定复位（见 [`Self::companion_reset_count`]）。
    pub(crate) fn note_companion_reset(&self) {
        self.companion_resets.fetch_add(1, Ordering::Relaxed);
    }
    /// companion 绑定复位的累计次数（诊断）。
    /// 测试与诊断用：读回某个实例槽位的 region 键表（快照；不暴露内部锁）。
    ///
    /// 【为什么不是 `pub` 字段】`assignments` 的锁与键表是协作内部状态；外壳测试
    /// 只需要"这一槽位现在认了哪些 region"这一个读数。
    /// 是否当前**没有任何** region 认领（测试断言用；全实例口径）。
    pub fn has_no_assignments(&self) -> bool {
        self.assignments.lock_or_recover().is_empty()
    }

    pub fn assignments_snapshot(&self, instance: i32) -> Vec<u64> {
        self.assignments
            .lock_or_recover()
            .get(&instance)
            .cloned()
            .unwrap_or_default()
    }

    pub fn companion_reset_count(&self) -> u64 {
        self.companion_resets.load(Ordering::Relaxed)
    }
    /// 记录"有一份持久化状态待恢复"。
    pub(crate) fn note_restore_pending(&self) {
        // 已经从"失败"进入"重试中"时保留错误原文，直到真正成功才清 ——
        // 用户看到的应当是"仍在尝试（上次失败原因：…）"。
        self.restore_status
            .store(RESTORE_PENDING, Ordering::Release);
    }
    /// 记录"仍在等一个明确的时机，不是失败"。
    ///
    /// 【为什么与 `note_restore_pending` 分开】pending 只说明"有载荷"；这一条
    /// 回答"在等什么"（时间线未发布 / 轨道为空 / fade 元数据未就绪）。
    pub(crate) fn note_restore_waiting(&self, reason: &str) {
        self.restore_status
            .store(RESTORE_PENDING, Ordering::Release);
        *self.restore_pending_reason.lock_or_recover() = Some(reason.to_owned());
    }
    /// 记录"持久化状态已成功合并"。
    pub(super) fn note_restore_applied(&self) {
        self.restore_status
            .store(RESTORE_APPLIED, Ordering::Release);
        *self.restore_error.lock_or_recover() = None;
        *self.restore_pending_reason.lock_or_recover() = None;
        self.restore_applied_generation
            .fetch_add(1, Ordering::Relaxed);
    }
    /// 记下"组件通道已经写出过一份完整状态"（见 `component_state_saved` 字段）。
    pub fn mark_component_state_saved(&self) {
        self.component_state_saved
            .store(true, std::sync::atomic::Ordering::Release);
    }
    /// 本实例的组件通道是否已经写出过完整状态。
    pub fn component_state_saved(&self) -> bool {
        self.component_state_saved
            .load(std::sync::atomic::Ordering::Acquire)
    }
    /// 记录"持久化状态合并失败"。
    pub fn note_restore_failed(&self, error: &str) {
        self.restore_status.store(RESTORE_FAILED, Ordering::Release);
        *self.restore_error.lock_or_recover() = Some(error.to_owned());
        *self.restore_pending_reason.lock_or_recover() = None;
    }
    /// 持久化状态的恢复读数：`(status, error, applied_generation)`。
    pub(crate) fn restore_report(&self) -> (u8, Option<String>, u64) {
        (
            self.restore_status.load(Ordering::Acquire),
            self.restore_error.lock_or_recover().clone(),
            self.restore_applied_generation.load(Ordering::Relaxed),
        )
    }
    /// 恢复状态的语言无关名（前端按它查 catalog；外壳的集成测试据此断言失败可见）。
    pub fn restore_status_name(&self) -> &'static str {
        match self.restore_status.load(Ordering::Acquire) {
            RESTORE_APPLIED => "applied",
            RESTORE_PENDING => "pending",
            RESTORE_FAILED => "failed",
            _ => "never",
        }
    }
    /// 恢复仍挂着时的可读原因（成功/失败/无载荷时为 `None`）。
    pub(crate) fn restore_pending_reason(&self) -> Option<String> {
        self.restore_pending_reason.lock_or_recover().clone()
    }
    /// 清空本实例的恢复读数（重绑到新文档时用）。
    pub(super) fn reset_restore_report(&self) {
        self.restore_status.store(RESTORE_NEVER, Ordering::Release);
        *self.restore_error.lock_or_recover() = None;
        *self.restore_pending_reason.lock_or_recover() = None;
        self.restore_applied_generation.store(0, Ordering::Relaxed);
    }
    /// 状态是否落在"失败"档（供 `HostAudioState` 分类）。
    pub(crate) fn restore_failed(&self) -> bool {
        self.restore_status.load(Ordering::Acquire) == RESTORE_FAILED
    }
    /// 丢掉本实例的宿主几何缓存。
    ///
    /// 【为什么写回宿主之后**必须**清】`refresh_host_geometry` 的早退判据是
    /// "缓存令牌没变 + 宿主 `GetProjectStateChangeCount` 没动"。而 fade 长度、
    /// 方向位这类**item 级**读数不推进项目 change count —— 于是写回之后的那次刷新
    /// 会命中早退，完成门（`HostEditReceipt`）读回的仍是**写前**那份几何，
    /// 一直等到重试预算耗尽，报出"clip was edited in the host but its ARA geometry
    /// has not caught up"。用户看到的则是"淡化没生效 / 自动交叉淡化没执行"。
    pub(crate) fn invalidate_host_geometry_cache(&self) {
        self.host_geometry.lock_or_recover().take();
    }

    /// 清掉**所有** renderer 实例的几何缓存（见 [Self::invalidate_host_geometry_cache]）。
    ///
    /// 【为什么不是只清自己】几何清单是**文档级**共享状态：一个实例写宿主、另一个实例
    /// 读完成门是常态（编辑器实例与播放实例并存）。只清自己那份，等于让另一个实例
    /// 继续用写前快照回答"宿主有没有跟上"。
    pub(crate) fn invalidate_all_host_geometry_caches(document: &super::document::DocumentSession) {
        for owner in document.renderer_owners() {
            owner.invalidate_host_geometry_cache();
        }
    }

    /// 宿主写回成功后的**唯一**收尾：清清单采样时刻、清几何缓存、推进呈现代次。
    ///
    /// 【为什么收敛成一个入口】此前每个写回路径各自记得清**一个**字段
    /// （`ui_inventory_stamp` 或 `ui_inventory_sampled_at`），而真正决定"完成门能不能
    /// 收口"的是**几何缓存**。三条路径各写一份的结果，就是三条都漏了同一件事。
    pub(crate) fn note_host_write_completed(document: &super::document::DocumentSession) {
        *document.ui_inventory_stamp.lock_or_recover() = None;
        *document.ui_inventory_sampled_at.lock_or_recover() = None;
        Self::invalidate_all_host_geometry_caches(document);
        document.note_presentation_changed();
    }

    pub(crate) fn editor_document(&self) -> Result<Arc<super::document::DocumentSession>, String> {
        if self.is_closed() {
            return Err(crate::editor::errors::FX_PROCESSOR_CLOSED.error());
        }
        self.document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .filter(|document| document.is_alive())
            .ok_or_else(|| {
                // "从未绑定"与"绑定过又关闭"是两件不同的事，措辞必须分开：
                // 前者在 Cubase 上重开一万次窗口也一样（宿主根本不走 ARA 路径），
                // 后者才是"会话已结束"。共用一句会把用户引向必然失败的补救动作。
                if self.bound_once.load(Ordering::Acquire) {
                    crate::editor::errors::DOCUMENT_CLOSED.error()
                } else {
                    crate::editor::errors::ARA_NOT_BOUND.error()
                }
            })
    }
    /// 记录宿主在入口自报的身份（`clap_host_t.name/version`）。只记第一次。
    ///
    /// 【为什么空名不算一次自报】宿主给空串与"没给"是同一种事实：我们仍然不知道
    /// 它叫什么。把它记下来会让后面真正带着名字的那一次被忽略。
    pub fn note_host_self_report(&self, name: Option<&str>, version: Option<&str>) {
        let name = name.unwrap_or_default().trim();
        if name.is_empty() {
            return;
        }
        let version = version.unwrap_or_default().trim().to_owned();
        let mut slot = self.host_self_report.lock_or_recover();
        if slot.is_none() {
            *slot = Some((name.to_owned(), version));
        }
    }

    /// 宿主自报身份的原样读数（未自报为 `None`）。
    pub(crate) fn host_self_report(&self) -> Option<(String, String)> {
        self.host_self_report.lock_or_recover().clone()
    }

    /// 宿主应用名：原生适配器 → 进程级探针 → 入口自报。
    ///
    /// 【为什么是这个顺序】前两者是"宿主自己回答了我们的查询"，最后一个是"宿主在入口
    /// 声明过自己是谁"。三者都是诊断事实，取第一个可用的；**绝不用于分支**。
    pub fn host_app_name(&self) -> Option<String> {
        self.host_backend()
            .app_name()
            .map(str::to_owned)
            .or_else(crate::host_identity::host_application_name)
            .or_else(|| self.host_self_report().map(|(name, _)| name))
    }

    /// 宿主应用版本（同一条来源顺序；入口自报里没有版本时返回 `None`）。
    pub fn host_app_version(&self) -> Option<String> {
        self.host_backend()
            .app_version()
            .map(str::to_owned)
            .or_else(|| {
                self.host_self_report()
                    .map(|(_, version)| version)
                    .filter(|version| !version.is_empty())
            })
    }

    /// 宿主最近一次编辑器视图选择（`notifySelection`），指针键的副本。
    ///
    /// 【为什么可以从任意线程读】`ExtensionState` 只在写入时持锁，这里读的是一份
    /// 已经拷好的值的克隆 —— 与 `assigned_regions()` 同一个口径。宿主的选择通知本身
    /// 不触发 `end_editing`，因此**不能**只在模型线程上采：那样它要等到下一次模型变化
    /// 才可见。编辑器 actor 每次 `ensure_loaded` 采一次即可。
    pub(crate) fn host_view_selection(
        &self,
    ) -> Option<ara2_bridge::plugin::ExtensionViewSelection> {
        if self.is_closed() {
            return None;
        }
        self.binding
            .lock_or_recover()
            .as_ref()
            .and_then(ara2_bridge::plugin::ExtensionBinding::view_selection)
    }
    /// 健康探活快照：**只读原子/弱引用，不创建会话、不取文档事务、不排队**。
    ///
    /// 【为什么需要它】启动探活此前用 `get_runtime_info`，而那条命令会走
    /// `editor_session()` + actor 队列。重开工程时 `EditorSession::new` 的初始化
    /// （以及曾经的同步临时目录清扫）可能远超 30 s IPC 超时，于是用户看到
    /// `Backend invoke failed: plugin:get_runtime_info`。探活只需要回答"会话还在不在、
    /// 形态是什么、有没有片段"，这些都能从原子读数得到。
    ///
    /// 【允许读什么（这条清单就是"无锁"的定义）】
    ///   * 原子：`is_closed` / `is_bound` / `bound_once` / `mode` / `is_alive`；
    ///   * `OnceLock::get`：捕获会话、文档上的编辑器会话（**不创建**）；
    ///   * 会话里的**原子**读数：`clip_count`（见 `EditorSession::clip_count` 的说明，
    ///     它由发布路径维护，不取时间线锁）；
    ///   * 两个只包一层 `Option`/`Weak` 的短锁：`self.document`、`self.host`。它们内部
    ///     只有 `clone` / `take` / 赋值，从不在持锁期间做任何 I/O、宿主调用或等待。
    ///
    /// 【绝不允许读什么】`editor.state()`、`timeline`、`render_task`、文档事务 —— 任何
    /// 一样都会让 GUI 线程与 actor 撞上 ABBA（见 `plugin_get_apply_state` 的同一条说明）。
    /// `render/extension/bound_tests.rs` 的两条用例（时间线被持锁时仍立刻回答、探活不创建
    /// 会话）钉的就是这份清单。
    pub(crate) fn health_snapshot(&self) -> serde_json::Value {
        let capture = self.capture_session_if_initialized();
        let document = self
            .document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade);
        let document_alive = document
            .as_ref()
            .is_some_and(|document| document.is_alive());
        let clip_count = capture
            .as_ref()
            .map_or(0, |session| session.clip_count())
            .max(
                document
                    .as_ref()
                    .map_or(0, |document| document.editor_clip_count()),
            );
        let mode = match self.mode() {
            InstanceMode::Ara => "ara",
            InstanceMode::Capture => "capture",
            InstanceMode::Undetermined => "undetermined",
        };
        serde_json::json!({
            "ok": true,
            "closed": self.is_closed(),
            "bound": self.is_bound(),
            "bound_once": self.bound_once.load(Ordering::Acquire),
            "mode": mode,
            "document_alive": document_alive,
            "session_initialized": capture.is_some()
                || document.as_ref().is_some_and(|document| document.editor_initialized()),
            "host_kind": self.host_backend().kind().as_str(),
            "model_available": hifishifter_kernel::world_vocoder::is_available(),
            "clip_count": clip_count,
        })
    }

    /// 本实例当前是否**真的**挂在一份活的 ARA 文档上。
    ///
    /// 与 `bound_once` 的区别：那个是"曾经绑定过"的单调历史，这个是"此刻有效"。
    /// 诊断（"宿主是否走了 ARA 路径"）要的是后者。
    pub fn is_ara_bound(&self) -> bool {
        self.document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|document| document.is_alive())
    }

    /// 本实例此刻能不能提供**编辑会话**。
    ///
    /// 【为什么不是 `is_ara_bound`】编辑命令的语义只有一套，而能服务它的会话有两种：
    /// 绑定过 ARA ⇒ 文档上那份（同文档多实例共享）；从未绑定 ⇒ 本实例自己的 Capture
    /// 会话（见 `editor_session`）。此前外壳拿 `is_ara_bound` 当判据，于是“宿主没给
    /// ARA”被读成“没有编辑后端”—— 而那正是 Capture 形态**必须**能编辑的场合。
    ///
    /// 【为什么绑定过又关闭就是 false】那时会话是真的结束了，如实报错比悄悄降级成
    /// Capture 更诚实（与 `editor_session` 的措辞同一条纪律）。
    pub fn editor_available(&self) -> bool {
        self.is_ara_bound() || !self.bound_once.load(Ordering::Acquire)
    }
    /// 本实例的运行形态。**无锁**，可从音频线程调用。
    ///
    /// 【为什么先看 `bound_once` 再看原子】两者本该一致，但 `bound_once` 是既有的、
    /// 已被测试覆盖的读数，而 `binding_mode` 是本轮新增的。取"任一说 ARA 就是 ARA"
    /// 的交集语义，让新字段在任何写入点漏掉时**退化成旧行为**（AraOnly），
    /// 而不是退化成 Capture —— 后者会让一个正常绑定的实例去录制自己的输出。
    pub fn mode(&self) -> InstanceMode {
        if self.bound_once.load(Ordering::Acquire) {
            return InstanceMode::Ara;
        }
        InstanceMode::from_raw(self.binding_mode.load(Ordering::Acquire))
    }

    /// 记录"宿主把本实例绑到了 ARA 文档"。
    pub(crate) fn note_ara_bound(&self) {
        self.binding_mode
            .store(InstanceMode::Ara.raw(), Ordering::Release);
        // 已打开的视图可能是在绑定之前创建的：让视图定时器补发一次 bootstrap。
        self.bootstrap_changed.store(true, Ordering::Release);
    }

    /// 取走"bootstrap 需要补发"的标记（视图定时器调用）。
    pub(crate) fn take_bootstrap_changed(&self) -> bool {
        self.bootstrap_changed.swap(false, Ordering::AcqRel)
    }

    /// 让视图定时器补发一次 bootstrap（宿主 tempo map 变化会翻转 tempoAuthority）。
    pub(crate) fn note_bootstrap_changed(&self) {
        self.bootstrap_changed.store(true, Ordering::Release);
    }

    /// 记录"绑定窗口已关闭且没有绑定" —— 本实例是 Capture 形态。
    ///
    /// 【为什么由调用方判定"窗口已关闭"而不是这里自己看时钟】判据是
    /// `setActive` 之后过了宽限期（见 [`Self::note_editor_tick`]），那需要读
    /// `set_active_at` 这个锁下的值。这里只负责**写入结论**，判定留在唯一的调用点，
    /// 避免同一判据出现两份。
    pub fn note_binding_window_closed_without_ara(&self) {
        // 已经绑过就不回落：那会把一个正常工作的 ARA 实例降级成 Capture。
        if self.bound_once.load(Ordering::Acquire) {
            return;
        }
        let _ = self.binding_mode.compare_exchange(
            InstanceMode::Undetermined.raw(),
            InstanceMode::Capture.raw(),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// 记录宿主调用 `setActive(true)` 的时刻。
    ///
    /// 【为什么在这里记而不是轮询宿主】`setActive` 是 ARA 绑定窗口的**关闭点**：
    /// 契约规定绑定只能发生在它之前。把时刻记下来，UI 定时器就能在宽限期后给出
    /// 一条确定性的诊断，而不是让读者去对比两个会话的日志。
    pub fn note_component_activated(&self) {
        let mut at = self.set_active_at.lock_or_recover();
        if at.is_none() {
            *at = Some(std::time::Instant::now());
        }
    }

    /// UI 定时器每 tick 调用：宿主激活后仍无 ARA 绑定时，**一次性**给出诊断。
    ///
    /// 【为什么必须有这一条】用户报障：Cubase 里窗口能开、每个命令都失败，但日志里
    /// 没有任何一行说明"宿主根本没走 ARA"。要得出这个结论，得把 Cubase 会话与 REAPER
    /// 会话逐行对比（前者零次 `queryInterface ARA hit`、零次 `document controller
    /// created`）。一条确定性的警告把这件事变成一眼可见。
    ///
    /// 【为什么在 UI 定时器上做而不是开线程】插件 DLL 可能被宿主卸载；一个 sleep 5 秒
    /// 的分离线程会在模块卸载后回到已消失的代码。UI 定时器天然与视图同寿，且已经在
    /// 每 20ms 跑一次。
    /// 绑定窗口是否已经关闭：宿主激活过，且过了宽限期仍没有 ARA 绑定。
    ///
    /// 【为什么不能只看 UI 定时器】UI 定时器要等 WebView 起来才跑，而 bootstrap
    /// （`hostKind` / `captureCaps`）与编辑器会话都在**那之前**就要读形态 ——
    /// 于是"窗口打开的那一刻"读到的永远是 `Undetermined`，`host_backend()` 退成
    /// ARA-only，前端所有按形态分流的地方（面板、探活）在前 5 秒里全是错的。
    /// 判定因此必须能按需求值，而不是只在一个定时器里发生。
    pub(super) fn binding_window_closed(&self) -> bool {
        self.set_active_at
            .lock_or_recover()
            .is_some_and(|at| at.elapsed() >= ARA_BINDING_GRACE)
    }

    /// 在**非音频线程**上把形态判定落定（幂等，可在任何读形态之前调用）。
    ///
    /// 读 `set_active_at` 要取锁，因此绝不能在音频线程调用 —— 音频线程只读
    /// [`Self::mode`] 那个原子结论。
    pub(crate) fn resolve_binding_mode(&self) {
        if self.is_ara_bound() {
            return;
        }
        if self.binding_window_closed() {
            self.note_binding_window_closed_without_ara();
        }
    }

    pub(crate) fn note_editor_tick(self: &Arc<Self>) {
        if self.is_ara_bound() {
            return;
        }
        // 【为什么形态判定在这里落地】这里正是"过了宽限期仍未绑定"这个结论的判定点：
        // `set_active_at` 只有这里与 `binding_window_closed` 读，宽限常数只有这两处用。
        // 形态一旦确定，后端选择、能力位与前端面板都会跟着翻到 Capture（见
        // `host_backend`）。判定写在"只报一次"的早退**之前** —— 形态是事实，与是否要
        // 打日志无关。
        if !self.binding_window_closed() {
            // 宿主还没激活，或还在宽限期内：绑定窗口仍然开着，任何结论都是早的。
            return;
        }
        self.note_binding_window_closed_without_ara();
        // 【为什么这里不再做任何维护】备用缓冲与宿主时钟此前挂在 UI 定时器上，于是
        // "关掉窗口就断录"（备用缓冲 2 粒 × 8 秒 = 24 秒后 `NoSpare`）而且没开窗口的
        // 会话里宿主位置根本没有地方落。现在两者都有与窗口无关的归属：
        //   * 时钟/合成队列 → `setupProcessing`（见 `arm_capture_rendering` 的调用点）；
        //   * 备用缓冲       → 会话 actor（见 `EditorSession::run` 的 `top_up` 调用）。
        // 这里只剩"形态落定 + 一次性说明"，形态本身仍然是这个 tick 的职责 ——
        // 它是唯一同时握有 `setActive` 时刻与宽限期的地方。
        if self
            .ara_binding_absent_reported
            .swap(true, Ordering::AcqRel)
        {
            return;
        }
        let host = self
            .host_app_name()
            .unwrap_or_else(|| "this host".to_owned());
        // 诊断里要报"激活之后过了多久"，判据本身只问"窗口关没关"（见 `binding_window_closed`）。
        let elapsed = (*self.set_active_at.lock_or_recover())
            .map(|at| at.elapsed())
            .unwrap_or_default();
        // 【为什么措辞变了、级别也变了】此前这条是 `warn` 且说"宿主把本插件当普通插入
        // 效果器运行"，并把用户引向"请从 ARA 入口插入"。现在普通插入是**受支持**的
        // 形态（Capture 通路）：
        // 音频从输入总线捕获、按工程时间对到插件时间轴、处理后输出。
        // 因此这不再是一条错误，而是一条**形态说明** —— 级别降到 `info`，
        // 内容改为"本实例走 Capture；想直接编辑宿主片段就从 ARA 入口插入"。
        log::info!(
            "[ara] no ARA binding {:.0}s after setActive: {host} is running this instance as a \
             plain insert, so this instance uses the Capture path (capture the host's playback \
             into the plug-in). Insert the plug-in from the host's ARA entry instead if you want \
             to edit the host's clips directly.",
            elapsed.as_secs_f32()
        );
    }

    /// 初始化在宿主UI/model线程保存有引用的typed扩展，不在actor或process调用REAPER API。
    /// # Safety
    /// context须为宿主初始化期间活FUnknown。
    pub unsafe fn bind_host_adapter(&self, context: *mut std::ffi::c_void) {
        // SAFETY: 调用方保证 context 是宿主初始化期间存活的 FUnknown。
        unsafe { self.bind_host_adapter_inner(context, false) }
    }

    /// 在 `setActive` 等"宿主明确进入新阶段"的入口强制重建宿主适配器。
    ///
    /// 【为什么需要强制变体】`bind_host_adapter` 在文档已绑定时要求
    /// `host_query_stamp()` 成功；工程刚加载、模型还没发布时它必然失败，于是
    /// 适配器不会被创建。而宿主可能在另一个线程上调用 `setActive`，
    /// 旧适配器的线程亲和性不再成立。强制变体只要求组件未关闭：宿主接口属于
    /// 组件，不属于文档，可以在任何阶段重建。
    ///
    /// # Safety
    /// `context` 必须是本组件持有的、在组件生命周期内有效的宿主接口。
    pub unsafe fn rebind_host_adapter(&self, context: *mut std::ffi::c_void) {
        // SAFETY: 同 `bind_host_adapter`。
        unsafe { self.bind_host_adapter_inner(context, true) }
    }

    /// 当前宿主适配器是否与调用线程不匹配（`false` = 没有适配器或线程一致）。
    /// 是否缺少可用的宿主原生适配器（没绑上，或绑在别的线程上）。
    ///
    /// 【为什么收窄成一个谓词】VST3 外壳在 `setActive` 时只需要这个布尔；暴露
    /// [`NativeHost`] 类型本身会把整个 REAPER 模块提升成壳可见的 API
    /// （`render/extension/session.rs::native_host` 保持 pub(crate)）。
    pub fn native_adapter_unavailable(&self) -> bool {
        self.native_host().is_none() || self.host_adapter_thread_mismatch()
    }

    pub fn host_adapter_thread_mismatch(&self) -> bool {
        self.native_host()
            .is_some_and(|host| host.bound_thread() != std::thread::current().id())
    }

    pub(super) unsafe fn bind_host_adapter_inner(
        &self,
        context: *mut std::ffi::c_void,
        force: bool,
    ) {
        let bound = self.document.lock_or_recover().is_some();
        let stamp = if bound && !force {
            match self.host_query_stamp() {
                Ok(stamp) => Some(stamp),
                Err(_) => return,
            }
        } else {
            None
        };
        let authorized = || {
            !self.is_closed()
                && match &stamp {
                    Some(stamp) => self.host_query_authorized(stamp),
                    // 非强制路径保持既有语义：初始化期间若文档已经出现，说明
                    // 宿主正在绑定，此时不抢建适配器；强制路径（setActive）则
                    // 只要求组件未关闭。
                    None => force || self.document.lock_or_recover().is_none(),
                }
        };
        let host = unsafe { crate::host::NativeHost::from_context(context, authorized) }
            .map(|host| crate::host::adapter::HostBackend::Native(Arc::new(host)));
        if !authorized() {
            return;
        }
        crate::log_line(&format!(
            "native host extension available={} (force={force}, thread={:?})",
            host.is_some(),
            std::thread::current().id()
        ));
        let old = std::mem::replace(&mut *self.host.lock_or_recover(), host);
        drop(old);
        self.host_geometry.lock_or_recover().take();
    }
    /// 短事务冻结"这一轮枚举按哪一版事实开始"；整个host调用链都不持内部锁。
    ///
    /// 【两种取法，由调用点声明意图】命令 / 写回路径用这个（可以短暂等一次 20 ms
    /// 级的事务）；周期性节拍用 [`Self::try_host_query_stamp`]（拿不到就跳过这一拍）。
    /// 旧实现用一个线程局部开关表达同一件事，于是同一个函数在不同调用点有不同语义，
    /// 而漏标一处就退化成阻塞 —— 现在"要不要等"写在函数名里，不可能漏。
    pub(super) fn host_query_stamp(&self) -> Result<HostQueryStamp, String> {
        self.host_query_stamp_with(true)
    }

    /// 周期性节拍专用：**从不等待**文档事务，拿不到就返回 [`HOST_QUERY_BUSY`]。
    ///
    /// 【为什么节拍不许等】视图定时器是 20 ms 一跳的读数通道。停在这把锁上不会
    /// 卡住宿主，却会让"时钟 / 几何 / 清单"整条通道停摆 —— 而它停摆时唯一的表现
    /// 是"界面不动"，没有任何读数能指出原因。拿不到就跳过这一拍，下一拍再来。
    pub(super) fn try_host_query_stamp(&self) -> Result<HostQueryStamp, String> {
        self.host_query_stamp_with(false)
    }

    fn host_query_stamp_with(&self, wait: bool) -> Result<HostQueryStamp, String> {
        let document = match self.editor_document() {
            Ok(document) => document,
            Err(error) => {
                // 【为什么这条静默早退必须留痕】它是枚举、几何刷新与前台自愈的**共同**
                // 第一行。此前它失败时什么都不写，于是"重开工程后界面停在等待宿主音频"
                // 与"宿主没给原生扩展"在日志里完全同形（T6）。
                //
                // 【为什么 Capture 实例不报】它**永远**没有 ARA 文档 —— 那不是故障，
                // 是形态。此前这一行每 10 秒报一次，40 分钟的现场日志里刷了 480 行，
                // 把真正的错误整片淹掉；而"看不到读数"正是本轮要修的第一件事。
                //
                // 【为什么还要看 `was_bound_before`】`mode()` 要等激活后过了宽限期才
                // 落定成 Capture，而这条路径在**激活那一刻**就会跑一次（共享生命周期
                // 入口的 `component_activated` → `resume_resync`）：只看 `mode()` 的话，
                // 每一个普通插入都会在激活时留下一条"没有文档"的警告。真正需要这条
                // 诊断的只有"曾经绑上、后来丢了文档"的实例 —— 那正是 `was_bound_before`
                // 回答的问题。
                if self.mode() != InstanceMode::Capture && self.was_bound_before() {
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "ara.stamp.no-document",
                        format_args!("[ara] host query skipped (no document): {error}"),
                    );
                }
                return Err(error);
            }
        };
        // 【为什么这里也可能"拿不到就放弃"】它只冻结四个版本分量，但跑在宿主
        // 线程上：阻塞等一次后台事务，等于让持锁者的下一次"投递到宿主线程并原地等"
        // 永远等不到。`host_query_transaction` 按"这条线程是不是宿主线程"决定要不要等；
        // 节拍路径（`wait == false`）则**任何线程都不等**。
        let transaction = if wait {
            document.host_query_transaction()
        } else {
            document.try_transaction()
        };
        let _transaction = transaction.ok_or_else(|| HOST_QUERY_BUSY.to_owned())?;
        if self.is_closed() || !document.is_alive() {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.stamp.closed",
                format_args!(
                    "[ara] host query skipped: owner closed={} document alive={}",
                    self.is_closed(),
                    document.is_alive()
                ),
            );
            return Err("host query document/owner closed".into());
        }
        let keys = match self.host_assigned_regions(&document) {
            Ok(keys) => keys,
            Err(error) => {
                // 【为什么单独一条 key】`assignments` 为空是本轮症状二/三最可疑的
                // 静默早退点（见 `bind_to_document` 的 rebind 分支）。把它与
                // "文档已关闭"分开计数，真机日志才能直接指认。
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.stamp.no-assignment",
                    format_args!("[ara] host query skipped (no usable assignment): {error}"),
                );
                return Err(error);
            }
        };
        let model = document.revision.load(Ordering::Acquire);
        let scope = document.scope_revision.load(Ordering::Acquire);
        let assignment = self.assignment_revision();
        // 【先放事务再搬 document】事务守卫借着 document 的引用；先 drop 再 move
        // 才不会同时「借用并移动」。三个版本分量已经在事务内读完，顺序不影响语义。
        drop(_transaction);
        Ok(HostQueryStamp {
            document,
            model,
            scope,
            assignment,
            keys,
        })
    }
    /// 本实例的 assignment 版本（见 [`ExtensionOwner::assignment_revision`] 字段）。
    ///
    /// 【为什么是 `pub(crate)` 而不是 `pub(super)`】它的读者不只有扩展层：
    /// `render::document` 的自动应用通路要在**冻结输入的同一次**记下这一版，才能让
    /// 发布出去的快照与"已准备"的版本同代（见 `record_prepared`）。
    pub(crate) fn assignment_revision(&self) -> u64 {
        self.assignment_revision.load(Ordering::Acquire)
    }
    /// 这张票据现在还作不作数。
    ///
    /// # 判据只有四个原子读
    ///
    /// 1. 实例没关、文档还活着；
    /// 2. 文档槽仍指向**同一份**文档（重绑会让它变成另一份）；
    /// 3. 文档模型代次未变；
    /// 4. **本实例**的 assignment 版本未变。
    ///
    /// 【为什么第 4 条从"文档作用域版本"换成"本实例 assignment 版本"】旧实现比较的是
    /// `document.scope_revision` —— 而那是**文档级**计数器：这份文档上任何一个实例的
    /// 分配变化都会推进它。REAPER 为每个 playback region 建一个实例，于是"实例 A 的
    /// 分配抖动"会撤销"实例 B 正在进行的宿主枚举"（`checked()` 判成
    /// `host query authorization revoked by reentry`）⇒ B 的 `read_take` 全部读不出
    /// ⇒ 清单空表 ⇒ 越界 panic。这条连带是崩溃的主要触发器。
    ///
    /// 【为什么可以删掉 `host_assigned_regions(document)` 的比较】那条判据要取锁 +
    /// O(n) 比较，而它要回答的事实已经被 `assignment_revision` **完整覆盖**：
    /// `assignments` 的每一个写点（观察器的 insert、重绑与关闭时的 clear）都推进同一个
    /// 计数器，且票据里的版本是与 `keys` 在**同一个短事务**里读出来的。枚举热路径上
    /// 每个 item 都要问一次授权，去掉这条 O(n) 之后它退化成四次原子读。
    /// 【为什么这里**不取事务**】它唯一的用途曾经是"保活"，而 `HostQueryStamp`
    /// 的 `document` 字段已经是 `Arc<DocumentSession>` —— 存活由引用计数保证。
    /// 那把锁的实际效果是：宿主线程上每读一个 take 字段都要**阻塞地**抢一次文档
    /// 事务；抢不到就等，而持锁者（会话 actor）正等着宿主线程泵消息。
    /// 一次粘贴 52 个 item 的现场形状就是 `marshal timeout kind=hfs-embedded-editor`
    /// 加上用户看到的"宿主卡住好久"。四次原子读 + `Arc::ptr_eq` 已经是完整判据。
    pub(super) fn host_query_authorized(&self, stamp: &HostQueryStamp) -> bool {
        !self.is_closed()
            && stamp.document.is_alive()
            && self
                .editor_document()
                .is_ok_and(|current| Arc::ptr_eq(&current, &stamp.document))
            && stamp.document.revision.load(Ordering::Acquire) == stamp.model
            && self.assignment_revision() == stamp.assignment
    }
    /// 本实例这一轮应当看到哪些 region —— **全仓库唯一的判据**（T1）。
    ///
    /// 【为什么必须收敛成一个函数】此前有两个各写一遍的实现：`host_assigned_regions`
    /// （inventory / 几何 / 传输的入口，round 17 给它加了"文档级派生"兜底）与
    /// `assigned_regions`（**时间线**与**渲染输入**的入口，没有兜底）。两者在同一个
    /// tick 里给出**互相矛盾**的结论：几何刷新说"这个 item 我认得"，工作区投影说
    /// "这条 region 不归你"。界面于是显示"有 item、有轨道、但 clip 没内容"。
    ///
    /// 【三条纪律】
    /// 1. **逐条过滤，不整批作废**：宿主在一次分割里会把已销毁父段的 key 一并重发
    ///    （`workspace_scope_locked` 的注释早已记录这个形状），整批 `resolve` 会让
    ///    **一条**陈旧 key 把**整份**工作区打成空。
    /// 2. **空集合要区分"宿主没给"与"宿主给了空的"**：前者回退文档级，后者才是真空。
    /// 3. **不可用不是错误**：返回 `AssignedScope`（带来源），由调用方决定怎么呈现。
    ///
    /// 【`allow_document_derived` 为什么是参数而不是常量】只有**并集语义**的调用方
    /// 可以派生：`workspace_scope_locked` 本来就是"本文档全部 owner 的并集"，
    /// 而 REAPER 的一个 ARA 文档上同时挂着多条轨道的实例，派生出来的并集正是它要的。
    /// **渲染输入不能派生** —— 每个实例只许渲染自己的分配，否则同一段音频会被渲染两次。
    /// `role` 为 `None` 时取**全部角色**的并集（枚举/几何路径：它们服务整条轨道），
    /// `Some(bits)` 时只取该角色（**渲染路径**：playback 实例只许渲染自己那一份）。
    pub(crate) fn assigned_scope(
        &self,
        document: &super::document::DocumentSession,
        role: Option<u32>,
        allow_document_derived: bool,
    ) -> Result<AssignedScope, String> {
        let pick = |map: &std::collections::HashMap<i32, Vec<u64>>| -> BTreeSet<u64> {
            match role {
                Some(bits) => map
                    .get(&(bits as i32))
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .collect(),
                None => map.values().flatten().copied().collect(),
            }
        };
        let mut keys = {
            let assignments = self.assignments.lock_or_recover();
            pick(&assignments)
        };
        let declared = {
            let sequences = self.sequences.lock_or_recover();
            pick(&sequences)
        };
        let members = document.sequence_regions.lock_or_recover();
        // 【为什么两者都空才派生】只要宿主给过任何一条线索（region key 或 sequence），
        // 就以它为准 —— 派生只补"本实例还没被告知"，不覆盖"已经被告知为空"。
        let derived = keys.is_empty() && declared.is_empty() && allow_document_derived;
        let mut source = if derived {
            ScopeSource::DocumentDerived
        } else {
            ScopeSource::HostAssignment
        };
        if derived {
            for regions in members.values() {
                keys.extend(regions.iter().copied());
            }
        } else {
            for sequence in declared {
                // 【为什么未知 sequence 只跳过】宿主先建 sequence、后建 region 是正常
                // 时序，其间该键必然缺席。此前 `ok_or(...)?` 让整份 scope 失败。
                if let Some(regions) = members.get(&sequence) {
                    keys.extend(regions.iter().copied());
                }
            }
        }
        drop(members);
        // 【纪律 1：逐条过滤】`resolve` 是**整批**语义，一条坏 key 就整体 Err。
        // 写路径（assignment observer）早已改成逐条 `owner_of`，读路径必须同口径，
        // 否则同一次分割在两处得到不同结论。
        let mut dropped = 0usize;
        let keys = {
            let owners = region_owners().lock_or_recover();
            keys.into_iter()
                .filter(|key| {
                    if owners.owner_of(*key) == Some(document.id) {
                        true
                    } else {
                        dropped += 1;
                        false
                    }
                })
                .collect::<Vec<_>>()
        };
        if dropped > 0 {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.scope.dropped",
                format_args!(
                    "[ara] {dropped} assigned region key(s) are not owned by this document \
                     (destroyed, or re-sent by the host after a split); the rest of the scope \
                     is unaffected"
                ),
            );
        }
        if keys.is_empty() {
            source = ScopeSource::Empty;
        }
        Ok(AssignedScope { keys, source })
    }

    /// 几何绑定必须覆盖owner的全部已分配角色，不能只拿playback子集隐藏editor歧义。
    pub(super) fn host_assigned_regions(
        &self,
        document: &super::document::DocumentSession,
    ) -> Result<Vec<u64>, String> {
        // 枚举 / 几何 / 传输三条路径都是**读**：它们可以接受文档级派生（见
        // `assigned_scope` 的说明），但绝不能因为一条陈旧 key 就整份失败。
        Ok(self.assigned_scope(document, None, true)?.keys)
    }
    /// 仅UI/model线程读取；唯一assignment先成立，位置/长度仅用于绑定后相容核对。
    ///
    /// 这条路径的身份来自宿主直接 parent take —— 是强证据，因此**只在恰好一个
    /// region 时**成立。多 region（folder 轨上的 FX）走
    /// [`Self::host_geometries`]，那里没有直接 parent 可用，只能按几何唯一匹配。
    pub(crate) fn host_geometry(
        &self,
    ) -> Result<crate::host::geometry::BoundHostGeometry, GeometryFailure> {
        let stamp = self.host_query_stamp()?;
        let [region_key] = stamp.keys.as_slice() else {
            return Err("host geometry requires exactly one assigned ARA region".into());
        };
        let region = stamp
            .document
            .regions
            .lock_or_recover()
            .get(region_key)
            .cloned()
            .ok_or("assigned ARA region unavailable")?;
        let host = self.native_host().ok_or("host extension unavailable")?;
        let geometry = host.geometry(|| self.host_query_authorized(&stamp))?;
        if !compatible(geometry.start_sec, region.start_in_playback_time)
            || !compatible(geometry.duration_sec, region.duration_in_playback_time)
        {
            return Err(GeometryFailure::Structural(BINDING_GEOMETRY_INCOMPATIBLE));
        }
        if !self.host_query_authorized(&stamp) {
            return Err("host geometry authorization revoked".into());
        }
        Ok(crate::host::geometry::BoundHostGeometry {
            region_key: *region_key,
            geometry,
        })
    }

    /// 多 region owner（挂在 REAPER folder 轨上的 FX）逐 region 解析宿主几何。
    ///
    /// 【为什么不能退回"取第一个"】后续所有宿主写回都沿 region → item 这条边定位
    /// 对象。拿一个 take 的几何去冒充整组，会把 item GUID 绑到**错误的** region 上，
    /// 于是移动/切分/fade/音量全部可能落到别的 item。因此这里对每个 region 单独
    /// 求唯一匹配，匹配不到就**不绑定**，并在日志里如实报出未绑定的数量。
    ///
    /// 候选 item 与 GUI 清单同源（FX 自己的轨道 + folder 全部后代轨道），沿既有
    /// `ui_folder_tracks` 的线程/授权/预算纪律取得。
    pub(super) fn host_geometries(
        &self,
    ) -> Result<Vec<crate::host::geometry::BoundHostGeometry>, GeometryFailure> {
        let stamp = self.host_query_stamp()?;
        if stamp.keys.is_empty() {
            return Err("no assigned ARA region".into());
        }
        // ① 先验证，再决定要不要枚举（WP-9 / RC-9）。
        //
        // 【为什么这一步必须在最前面】下面整整一屏的工作是"枚举整棵轨道树 + 逐 region
        // 求唯一匹配"，它跑在宿主线程上、是 O(item × region) 次宿主调用。而它的结论
        // 在绝大多数轮次里都不会变：用户什么都没做，界面只是在按 10 Hz 轮询。绑定一旦
        // 成立，成立与否就能用**本地事实**回答（清单 + region 表），一次宿主调用都不发。
        if let Some(verified) = self.verify_cached_bindings(&stamp) {
            self.note_binding_verified(&stamp, verified.len());
            return Ok(verified);
        }
        // ② 退避闸：这一组 region 连续绑不上时，**重解本身**也要退避。
        //
        // 【为什么】"这条 region 在这份工程里绑不上"常常是结构性结论（folder 父轨上的
        // FX 对 folder 内全部 item、循环延伸的多 region）。不退避的话它就是一条永不
        // 收敛的全工程枚举，而且每一轮都跑在宿主线程上 —— 那正是批量粘贴/删除时
        // "宿主卡住好久"的放大器之一。
        let now = std::time::Instant::now();
        {
            let mut retry = self.binding_retry.lock_or_recover();
            retry.begin_round(&stamp.keys);
            if !retry.may_solve(now) {
                self.report_binding_readout(0, &retry, now);
                return Err(GeometryFailure::Structural(BINDING_AWAITING_HOST_AUDIO));
            }
        }
        // ③ 求解：**先**用文档已发布的清单匹配，匹配不出来才逐 owner 枚举（WP-6 / RC-6）。
        //
        // 【为什么能省掉一次枚举】文档级收口（`refresh_ui_inventory_inner`）已经把
        // 整棵轨道树枚举成 `ui_tracks`，而绑定需要的只是"每条 item 的播放区间"——
        // 那是纯数据，没有指针、没有实例归属。拿它当候选集，和现场现枚举一遍得到的
        // 是**同一份几何**，只是新了一拍（20~120 ms）。
        //
        // 【为什么失败要退回枚举】清单可能落后于 region 表（刚粘贴、刚撤销）。那时
        // 用它匹配会得出"对不上"，而现枚举能对上。候选集不全时退回，比让用户看到
        // 一次假的"在等宿主"好得多。
        if let Some(bound) = self.solve_from_published_inventory(&stamp) {
            {
                let mut retry = self.binding_retry.lock_or_recover();
                retry.note_resolved();
                self.report_binding_readout(bound.len(), &retry, now);
            }
            return Ok(bound);
        }
        let host = self.native_host().ok_or("host extension unavailable")?;
        let authorized = || self.host_query_authorized(&stamp);
        // 【候选集按放置位置收窄】`ui_scope` 对 take FX 只返回本实例绑定的那条 take 的
        // item；轨道 FX 仍返回"本轨 + folder 后代 + 自己建的"。此前这里无条件扫 folder，
        // take FX 于是可能按几何匹配绑到**同位置的兄弟 item** 上（folder 里两条轨同一
        // 时间点各放一条很常见），后续移动/切分/淡变全部写到别的 item。
        let scope = host.ui_scope(&authorized, &stamp.document.adopted_track_ids())?;
        // 【不完整的候选集不许拿来绑定】少一条 item 会让某个 region 匹配不到（或被
        // 匹配到同位置的兄弟 item 上），而绑定结果随后会被写回宿主。这里按"暂缓"处理：
        // 报一个可重试的错误，下一轮（100 ms 内）再枚举。
        if !scope.complete {
            return Err(format!(
                "host geometry enumeration was incomplete: {}",
                scope.reason.as_deref().unwrap_or("unknown reason")
            )
            .into());
        }
        let candidates = scope
            .tracks
            .into_iter()
            .flat_map(|track| track.items.into_iter().map(|item| item.geometry))
            .collect::<Vec<_>>();
        let mut bound = Vec::new();
        let mut unmatched = Vec::new();
        for key in &stamp.keys {
            let region = stamp
                .document
                .regions
                .lock_or_recover()
                .get(key)
                .cloned()
                .ok_or("assigned ARA region unavailable")?;
            // 上一次绑定：给几何全等的候选（复制出来的安全副本等）一个稳定性偏好。
            let preferred = stamp
                .document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems)
                .get(key)
                .cloned();
            match unique_geometry_for_region(&region, &candidates, preferred.as_deref()) {
                Some(geometry) => bound.push(crate::host::geometry::BoundHostGeometry {
                    region_key: *key,
                    geometry,
                }),
                None => unmatched.push(*key),
            }
        }
        // 【"一个 item 只能被一个 region 认领"这条去重删掉了】
        //
        // 它假设 region 与 item 是**一一对应**的。而 REAPER 对一个循环延伸的 item
        // 按循环节给出**多条** region —— 每节一条。去重于是只留下第一条，其余
        // region 既不在 `region_items` 里、也没有授权：用户看到"多出来的 Clip 拖不动"，
        // 重开工程后那条正确的 Clip 还是静音的。
        //
        // 现在一条 item 合法地拥有 N 条 region，它们全部登记进 `region_items`。
        // 唯一性由**绑定判据本身**保证（`unique_geometry_for_region` 的"最小跨 +
        // 歧义即弃"），不再靠事后去重。
        let claimed = bound.len();
        // 一次说清、且只在读数变化时输出（见 `report_binding`）。此前这里是两条无条件
        // 日志（INFO + WARN），在 folder 父轨场景下以 10Hz 重放 35 分钟共 16,769 条。
        self.report_binding(&BindingReport {
            assigned: stamp.keys.clone(),
            bound: bound.iter().map(|entry| entry.region_key).collect(),
            unmatched: unmatched.clone(),
            dropped: claimed.saturating_sub(bound.len()),
            candidates: candidates.len(),
        });
        if bound.is_empty() {
            // 这一轮真的没绑上：记一次失败（第二次起开始退避）。
            //
            // 【为什么这里就要换措辞】决定退避的是**这一句**：从这一刻起我们不再每轮
            // 重解，而是在等宿主把事实补齐。回给调用方的错误必须与这个状态一致 ——
            // 否则界面会继续显示"这片区域对不上任何片段"，而插件其实已经停手在等了。
            let awaiting = {
                let mut retry = self.binding_retry.lock_or_recover();
                retry.note_failed(now);
                let awaiting = retry.is_awaiting(now);
                self.report_binding_readout(0, &retry, now);
                awaiting
            };
            return Err(GeometryFailure::Structural(if awaiting {
                BINDING_AWAITING_HOST_AUDIO
            } else {
                BINDING_NO_UNIQUE_ITEM
            }));
        }
        if !self.host_query_authorized(&stamp) {
            return Err("host geometry authorization revoked".into());
        }
        {
            let mut retry = self.binding_retry.lock_or_recover();
            retry.note_resolved();
            self.report_binding_readout(bound.len(), &retry, now);
        }
        Ok(bound)
    }

    /// 用文档**已发布**的清单求解一次绑定；拿不出答案时返回 `None`（调用方退回枚举）。
    ///
    /// 【候选集怎么取】本实例所在的那条宿主轨 + 它的 folder 后代 —— 与
    /// `ui_scope` 对**轨道 FX** 给出的集合逐项相同。take FX 不走这条路：文档清单是
    /// 全部实例的**并集**，而 take 实例只能看见自己那一条 take，用并集会让它按几何
    /// 绑到同位置的兄弟 item 上（那正是"移动/切分写到别人身上"的成因）。
    ///
    /// 【为什么要求清单完整】不完整的清单里"没有那条 item"不是删除证据，用它跑
    /// `unique_geometry_for_region` 会把一次枚举抖动写成"这条 region 没有宿主 item"。
    fn solve_from_published_inventory(
        &self,
        stamp: &HostQueryStamp,
    ) -> Option<Vec<crate::host::geometry::BoundHostGeometry>> {
        if !stamp.document.inventory_is_complete() {
            return None;
        }
        if self.host_placement().is_take_fx() {
            return None;
        }
        let host = self.native_host()?;
        let authorized = || self.host_query_authorized(stamp);
        // 一次宿主调用换"我是哪条轨"，之后全部在本地表里做。
        let root_guid = host
            .direct_track_target(&authorized)
            .ok()?
            .inventory_guid()
            .to_owned();
        let candidates = {
            let tracks = stamp.document.ui_tracks_snapshot();
            if !tracks.contains_key(&root_guid) {
                return None;
            }
            let mut wanted: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
            wanted.insert(root_guid.as_str());
            let mut frontier: Vec<&str> = vec![root_guid.as_str()];
            while let Some(parent) = frontier.pop() {
                for (guid, track) in tracks.iter() {
                    if track.parent_guid.as_deref() == Some(parent) && wanted.insert(guid.as_str())
                    {
                        frontier.push(guid.as_str());
                    }
                }
            }
            let mut seen = std::collections::BTreeSet::new();
            tracks
                .values()
                .filter(|track| wanted.contains(track.guid.as_str()))
                .flat_map(|track| track.items.iter())
                .filter(|item| seen.insert(item.geometry.item_id.clone()))
                .map(|item| item.geometry.clone())
                .collect::<Vec<_>>()
        };
        if candidates.is_empty() {
            return None;
        }
        let regions = stamp.document.regions.lock_or_recover();
        let items = stamp.document.region_items_snapshot();
        let mut bound = Vec::with_capacity(stamp.keys.len());
        for key in &stamp.keys {
            let region = regions.get(key)?;
            let preferred = items.get(key).map(String::as_str);
            let geometry = unique_geometry_for_region(region, &candidates, preferred)?;
            bound.push(crate::host::geometry::BoundHostGeometry {
                region_key: *key,
                geometry,
            });
        }
        (!bound.is_empty()).then_some(bound)
    }

    /// **验证**上一轮的绑定还成不成立：只看本地事实，一次宿主调用都不发。
    ///
    /// 判据两条，缺一不可：
    ///   * 这条 region 上一次绑到的那条 item 仍在文档清单里（清单由文档级收口刷新，
    ///     不是"这一轮枚举顺手看一眼"）；
    ///   * 那条 item 的播放区间仍然**包含**这条 region 的播放区间（与绑定判据同一份
    ///     epsilon，见 region_still_inside_item）。
    ///
    /// 【为什么清单不完整时必须放弃验证而不是判失败】不完整的清单里"缺席"不是删除
    /// 证据 —— 这与 RC-11 / orphan_within_grace 是同一条纪律。此时返回 None 让调用方
    /// 走一次真正的求解；求解失败也只记一次失败，不会把一次枚举抖动写成"用户删了
    /// 这条 item"。
    fn verify_cached_bindings(
        &self,
        stamp: &HostQueryStamp,
    ) -> Option<Vec<crate::host::geometry::BoundHostGeometry>> {
        if !stamp.document.inventory_is_complete() {
            return None;
        }
        // 先把"这条 region 该落在哪条 item 里、那个区间是什么"取齐，再单独去拿清单：
        // 三次短暂取锁，彼此不嵌套（锁序见 document.rs 的层级声明）。
        let wanted = {
            let regions = stamp.document.regions.lock_or_recover();
            let items = stamp.document.region_items_snapshot();
            let mut wanted = Vec::with_capacity(stamp.keys.len());
            for key in &stamp.keys {
                let item_id = items.get(key)?.clone();
                let region = regions.get(key)?;
                wanted.push((
                    *key,
                    item_id,
                    region.start_in_playback_time,
                    region.duration_in_playback_time,
                ));
            }
            wanted
        };
        let mut bound = Vec::with_capacity(wanted.len());
        {
            let tracks = stamp.document.ui_tracks_snapshot();
            // 同一份清单里 item GUID 唯一（宿主保证），因此这里建的是"guid → 几何"的
            // 借用表：不克隆整份清单（那是 O(item) 次几何复制，10 Hz × 53 实例下不便宜）。
            let by_id = tracks
                .values()
                .flat_map(|track| track.items.iter())
                .map(|item| (item.geometry.item_id.as_str(), &item.geometry))
                .collect::<std::collections::HashMap<_, _>>();
            for (key, item_id, region_start, region_duration) in &wanted {
                let geometry = by_id.get(item_id.as_str())?;
                if !region_still_inside_item(
                    *region_start,
                    *region_duration,
                    geometry.start_sec,
                    geometry.duration_sec,
                ) {
                    return None;
                }
                bound.push(crate::host::geometry::BoundHostGeometry {
                    region_key: *key,
                    geometry: (*geometry).clone(),
                });
            }
        }
        Some(bound)
    }

    /// 一次验证通过：清零退避并记读数。
    fn note_binding_verified(&self, stamp: &HostQueryStamp, bound: usize) {
        let now = std::time::Instant::now();
        let mut retry = self.binding_retry.lock_or_recover();
        retry.begin_round(&stamp.keys);
        retry.note_verified();
        self.report_binding_readout(bound, &retry, now);
    }

    /// 绑定读数：`[ara] binding: bound=… verified=… re-solved=… awaiting=…`。
    ///
    /// 【为什么按"状态"去重而不是按计数】verified / re-solved 每轮都在涨，把它们放进
    /// 指纹等于每轮都打一行（10 Hz × 53 实例）。指纹只放"结论"（绑上几条、在不在等、
    /// 连续失败几次），计数随那一行一起打出来供对照。
    fn report_binding_readout(&self, bound: usize, retry: &BindingRetry, now: std::time::Instant) {
        let awaiting = retry.is_awaiting(now);
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Info,
            "ara.binding.readout",
            (bound, awaiting, retry.failures()),
            || {
                format!(
                    "[ara] binding: bound={bound} verified={} re-solved={} awaiting={} failures={}",
                    retry.verified,
                    retry.resolved,
                    retry.awaiting,
                    retry.failures(),
                )
            },
        );
    }

    /// 报告一次 region → 宿主 item 的绑定读数；**只在读数变化时**输出。
    ///
    /// 【为什么必须去重】见 [`BindingReport`]：folder 父轨上的"2 个 region 对 1 个候选"
    /// 是结构性不匹配，100ms 内不会自愈。无条件日志会跟着 UI 定时器无限重放。
    ///
    /// 【为什么还要限流兜底】指纹是"变化检测"，限流是"变化速率上限"。两者叠加覆盖两种
    /// 失败模式：指纹包含会漂移的字段 ⇒ 变化检测失效，由限流兜住；读数在两个值之间
    /// 高频抖动 ⇒ 变化检测每次都为真，同样由限流兜住（键含指纹，两个值各自计数）。
    /// 最坏情况是 10 秒一条，与"刷屏"已经不沾边。
    pub(super) fn report_binding(&self, report: &BindingReport) {
        if !self.binding_report_is_new(report) {
            return;
        }
        let detail = format!(
            "{} assigned, {} bound, {} unmatched, {} dropped (candidates={})",
            report.assigned.len(),
            report.bound.len(),
            report.unmatched.len(),
            report.dropped,
            report.candidates
        );
        // 键取**读数本身**：不同读数各自限流，因此真实变化不会被别的读数挤掉。
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            &format!("ara:binding-report:{detail}"),
            format_args!("[ara] region→item binding: {detail}"),
        );
    }

    /// 本实例这一轮分配到的 region 的**播放时间区间**（`(起点, 终点)`）。
    ///
    /// 【为什么需要区间而不是 key】放置位置的歧义裁决问的是"这些 region 是不是都落在
    /// `parent(2)` 那条 take 的 item 里" —— 那是一个几何问题，key 回答不了。
    pub(super) fn assigned_region_ranges(
        document: &super::document::DocumentSession,
        keys: &[u64],
    ) -> Vec<(f64, f64)> {
        let regions = document.regions.lock_or_recover();
        keys.iter()
            .filter_map(|key| regions.get(key))
            .map(|region| {
                let start = region.start_in_playback_time;
                (start, start + region.duration_in_playback_time)
            })
            .collect()
    }

    /// 这份读数是否**尚未报告过**；是则记下它。纯状态判定，可独立单测。
    ///
    /// 【为什么与输出分开】去重逻辑是这条修复的核心（它决定"刷屏"会不会回来），
    /// 必须能脱离日志后端被断言 —— 与 `log_limiter::limited_decision` 同一手法。
    pub(super) fn binding_report_is_new(&self, report: &BindingReport) -> bool {
        // 全部绑上 = 没有可抱怨的读数。顺手清掉指纹，让下一次真实失败**必然**输出
        // （否则"失败 → 成功 → 同样的失败"会被去重吞掉第二条）。
        if report.unmatched.is_empty() && report.dropped == 0 {
            self.binding_report.lock_or_recover().take();
            return false;
        }
        let mut last = self.binding_report.lock_or_recover();
        if last.as_ref() == Some(report) {
            return false;
        }
        *last = Some(report.clone());
        true
    }

    /// 当前的重枚举间隔：无失败时是 [`HOST_ENUMERATION_INTERVAL`]，连续结构性失败时退避。
    ///
    /// 【为什么用绝对档位而不是乘法】档位表要能一眼看出"最坏情况多久枚举一次"。乘法
    /// 形式（100ms × 2^n）在 n 大时会越过 4 秒上限，得再补一次钳制 —— 不如直接查表。
    pub(super) fn enumeration_interval(&self) -> std::time::Duration {
        match self
            .enumeration_backoff
            .load(std::sync::atomic::Ordering::Acquire)
        {
            0 => HOST_ENUMERATION_INTERVAL,
            1..=2 => std::time::Duration::from_millis(250),
            3..=5 => std::time::Duration::from_secs(1),
            _ => std::time::Duration::from_secs(4),
        }
    }

    /// 按一次几何求解的结果更新退避档位（见 [`ExtensionOwner::enumeration_interval`]）。
    pub(super) fn note_geometry_outcome(
        &self,
        geometry: &Result<Vec<crate::host::geometry::BoundHostGeometry>, GeometryFailure>,
        revision: Option<i32>,
    ) {
        let Err(error) = geometry else {
            self.enumeration_backoff
                .store(0, std::sync::atomic::Ordering::Release);
            *self.last_failed_revision.lock_or_recover() = None;
            return;
        };
        if !error.is_structural() {
            // 授权撤销 / 文档关闭 / 扩展接口消失：状态变化，不是结构性问题。
            // 退避它们只会拖慢恢复，且它们本来就不会以 10Hz 重放。
            return;
        }
        let mut last = self.last_failed_revision.lock_or_recover();
        if *last != Some(revision) {
            // 宿主几何代次变了（用户真的动了工程）⇒ 回到全速，本次不计档。
            // 【为什么不在这里也 +1】那会让"改完工程"的第一次重试落在 250ms 档，
            // 而不是 100ms —— 退避不得牺牲响应速度。
            *last = Some(revision);
            self.enumeration_backoff
                .store(0, std::sync::atomic::Ordering::Release);
            return;
        }
        let _ = self.enumeration_backoff.fetch_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |level| Some(level.saturating_add(1)),
        );
    }

    /// actor/worker只可消费UI冻结的Rust值，不沿此访问器调用host；代次变化明确不可用。
    // 只读几何元数据访问器保留，供worker消费冻结值。
    #[cfg(test)]
    pub(crate) fn host_geometry_metadata(
        &self,
    ) -> Result<Vec<crate::host::geometry::BoundHostGeometry>, String> {
        let stamp = self.host_query_stamp()?;
        let cached = self
            .host_geometry
            .lock_or_recover()
            .clone()
            .ok_or("host geometry has not been sampled on model/UI thread")?;
        if cached.model != stamp.model
            || cached.scope != stamp.scope
            || !self.host_query_authorized(&stamp)
        {
            return Err("host geometry metadata superseded".into());
        }
        cached.value.map_err(GeometryFailure::into_message)
    }
    /// 调用者已持所属doc事务，只消费已授权Rust缓存，不嵌套加锁或调用宿主。
    ///
    /// 返回**当前仍被分配**的 region 各自的绑定；不再要求"恰好一个" —— folder 轨上
    /// 的 FX 会被分配整组 region，要求唯一等于让整条投影链（fade / mute / item 身份）
    /// 全部静默失效。仍然只返回 region 与缓存都同意的那部分：缓存过期、region 已撤销、
    /// 或该 region 没匹配到唯一 item 的，一律不出现。
    pub(crate) fn host_geometries_locked(
        &self,
        document: &super::document::DocumentSession,
    ) -> Vec<crate::host::geometry::BoundHostGeometry> {
        let Some((keys, bound)) = self.cached_geometry(document) else {
            return Vec::new();
        };
        bound
            .into_iter()
            .filter(|entry| keys.contains(&entry.region_key))
            .collect()
    }

    /// 本实例**这一次**求解的读数：`(分配到的 region 数, 匹配到唯一 item 的条数)`。
    ///
    /// 【为什么必须与 [`Self::host_geometries_locked`] 同源】两者回答的是同一份缓存的
    /// 两个问题（"有哪些绑定"与"求解过没有、几条对不上"）。分成两条独立路径，就会
    /// 出现"条目为空被当成对不上"这种只有现场才看得见的错误 —— 而那正是宿主里撤销之后
    /// 误报「宿主分配的区域对不上片段」的成因：读数取自一份为**日志去重**服务的指纹，
    /// 而单 region 路径从不刷新它。
    ///
    /// `None` = **这一次没有可用求解**（缓存过期 / 从未求解 / 宿主未授权 / 求解失败）。
    /// 此时"对不上"这个结论**不成立** —— 调用方必须退回"还在等"，而不是断言故障。
    pub(crate) fn host_geometry_readout(
        &self,
        document: &super::document::DocumentSession,
    ) -> Option<(usize, usize)> {
        let (keys, bound) = self.cached_geometry(document)?;
        Some((keys.len(), bound.len()))
    }

    /// 缓存几何的**唯一**取值口：`None` = 这一次没有可用求解。
    ///
    /// 【为什么抽出来】读数与条目必须来自同一次取值、同一组守卫。两份各自演化的
    /// 取值函数，正是"读数说对不上、条目却说全绑上了"这类自相矛盾的来源。
    fn cached_geometry(
        &self,
        document: &super::document::DocumentSession,
    ) -> Option<(Vec<u64>, Vec<crate::host::geometry::BoundHostGeometry>)> {
        if self.is_closed()
            || !document.is_alive()
            || !self
                .editor_document()
                .is_ok_and(|current| std::ptr::eq(Arc::as_ptr(&current), document))
        {
            return None;
        }
        let cached = self.host_geometry.lock_or_recover().clone()?;
        if cached.model != document.revision.load(Ordering::Acquire)
            || cached.scope != document.scope_revision.load(Ordering::Acquire)
        {
            return None;
        }
        let keys = self.host_assigned_regions(document).ok()?;
        let bound = cached.value.ok()?;
        Some((keys, bound))
    }
    /// 最近一次写下的宿主音频读数；GUI 载荷读它。
    ///
    /// 只读快照，不触发宿主调用 —— 与 `host_geometries_locked` 同一纪律：调用方已经
    /// 在事务里，这里不得再枚举宿主。
    pub(crate) fn host_audio_status(&self) -> HostAudioStatus {
        match self.editor_document() {
            Ok(document) => document.host_audio_reading().status,
            // 没有文档 = 这一态没有任何可核实的宿主事实。给"无可抱怨"而不是沿用上一份
            // 文档的结论：沿用会让新文档的第一帧读到上一个工程的故障。
            Err(_) => HostAudioStatus::default(),
        }
    }

    /// 每拍把宿主音频读数重算一次并写下 —— **这份读数的唯一写者**（WP-1）。
    ///
    /// 【为什么必须是一条独立的、无早退的路径】读数此前是清单枚举的副作用，而枚举在
    /// "清单内容没变"时早退。现场于是每秒把答案算出来、每秒扔掉（见 `host_audio`
    /// 在 `DocumentSession` 上的说明）。这条路径没有早退：不碰宿主、不枚举工程。
    ///
    /// 【为什么每拍都跑而不是按需】"读数变了"这件事本身就是按需的反面 —— 它由
    /// 宿主的异步回调（region 分配、几何求解、模型收口）推动，而那些回调不会告诉我们
    /// 它们改完了。每拍重算（几十次哈希查表）比"猜什么时候该重算"便宜得多。
    pub(crate) fn publish_host_audio_status(&self) {
        let Ok(document) = self.editor_document() else {
            return;
        };
        let folder_depth = *self.host_folder_depth.lock_or_recover();
        let reading = document.publish_host_audio(folder_depth);
        let facts = reading.facts;
        // 【只在结论变化时打一行】它是**状态**读数，不是事件：插入 52 个实例时每一轮
        // 都会走到这里，而结论在宿主授予 PCM 之前一动不动。此前是逐轮 `info!`，
        // 现场于是先刷出 52 行"全部在等"—— 那一段是正常加载窗口，读起来像 52 个故障。
        //
        // 【为什么把 facts 一起打】"为什么是这个态"此前只能回去读源码猜。带上
        // `assigned/bound/instances/solve` 之后，一行就能指出是哪一环没走完。
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Info,
            "ara.host-audio.state",
            (
                reading.status.state.as_str(),
                reading.status.waiting_items,
                facts.assigned,
                facts.bound,
                facts.instances,
                facts.solve,
                facts.folder_depth,
            ),
            || {
                format!(
                    "[ara] host audio: state={} waiting={} assigned={} bound={} instances={}                      solve={:?} folder={:?}",
                    reading.status.state.as_str(),
                    reading.status.waiting_items,
                    facts.assigned,
                    facts.bound,
                    facts.instances,
                    facts.solve,
                    facts.folder_depth,
                )
            },
        );
        // 【看门狗触发时说一次】降级本身在 `publish_host_audio` 里做；这里只负责让它在
        // 日志里留下一条可追的痕迹 —— 否则"进度条停在 7/52"永远只有界面知道。
        if reading.status.state == HostAudioState::AwaitingBinding
            && facts.instances < facts.assigned
        {
            hifishifter_kernel::log_limiter::emit_on_change(
                log::Level::Warn,
                "ara.host-audio.connecting-timeout",
                (facts.instances, facts.assigned),
                || {
                    format!(
                        "[ara] only {} of {} ARA instance(s) arrived; the connecting state                          exceeded {:?} and was downgraded to awaiting_binding",
                        facts.instances,
                        facts.assigned,
                        crate::render::extension::CONNECTING_WATCHDOG,
                    )
                },
            );
        }
        // 【本实例自己的求解读数】文档级读数回答"这份工程一共绑上了几条"，但它不回答
        // "**我**解出了几条"。两个数在 folder 父轨 / take FX 上会分叉，而那正是
        // "别的实例一切正常、我这个实例一片空白"的现场形状。
        let own = self.host_geometry_readout(&document);
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Debug,
            "ara.host-audio.own-solve",
            own,
            || {
                let (assigned, bound) = own.unwrap_or((0, 0));
                format!(
                    "[ara] this instance solved {bound} of {assigned} assigned region(s)                      (document-wide: {} of {})",
                    facts.bound, facts.assigned
                )
            },
        );
    }
    /// 本实例的宿主时钟：ARA 形态是文档的，Capture 形态是 owner 自己的。
    ///
    /// 【为什么是**唯一**来源】此前 `EditorSession::host_clock` 自己也写了一遍同样的
    /// 分支判断。两处各自演化的结果是"Capture 形态读哪个时钟"有两个答案 —— 而它只在
    /// Capture 里出错，最难被发现。现在 Capture 分支只在这里存在，会话侧调它。
    pub(crate) fn host_clock(&self) -> Option<Arc<super::transport::TransportClock>> {
        match self.editor_document() {
            Ok(document) => Some(document.clock.clone()),
            Err(_) => self.clock.get().cloned(),
        }
    }

    /// 宿主播放态读数。`None` = **还没收到过**任何 process 上下文（不是"没在播放"）。
    ///
    /// 【为什么让路判定需要它】"投递之后宿主动没动"只能靠观察 `kPlaying` 的翻转；
    /// 没有读数时任何判断都是猜。`None` 让调用方知道"这一次无法验证"，而不是把一个
    /// 假的 `false` 当成"宿主没接"。
    pub(crate) fn transport_reading(&self) -> Option<crate::editor::host_key_relay::Reading> {
        let clock = self.host_clock()?;
        if !clock.has_reading() {
            return None;
        }
        let (_, playing) = clock.read();
        Some(crate::editor::host_key_relay::Reading { playing })
    }

    /// 完整刷新：时钟 + 几何 + 清单。写回路径与测试用这个（必须**同步**生效）。
    pub fn refresh_host_transport(&self) {
        self.refresh_host_transport_inner(false);
        // 【读数必须同步】写回路径的调用方紧接着就要读它（导入 / 分割 / 剪贴板）。
        // 内部那条链有十余处早退，把发布放在这里才不会被任何一条吞掉。
        self.publish_host_audio_status();
    }

    /// 前台恢复/重新激活时主动重同步一次。
    ///
    /// 【为什么不能等 UI 定时器】后台期间定时器可能停摆；回来后第一次 tick 仍会
    /// 命中"令牌未变 + 1 s 内采样过"的早退，`ui_tracks` 与 `region_items` 可能是
    /// 暂停前的快照。这里清掉采样时刻，强制一次完整枚举，并让每个 renderer 重排
    /// 快照 —— 用户切回前台后不必再等下一次编辑才恢复。
    pub(crate) fn resume_resync(&self) {
        if let Ok(document) = self.editor_document() {
            *document.ui_inventory_sampled_at.lock_or_recover() = None;
        }
        self.refresh_host_geometry();
        self.refresh_ui_inventory();
        // 【只通知，不扇出 prepare】前台恢复的这条调用链就在 20 ms 的视图节拍上：
        // 遍历全部实例去 prepare 是 O(N) 次投递，而每次旧 prepare 还带着一次等待预算。
        // 现在每个实例自己决定要不要算（版本闸在它自己的事务里）。
        if let Ok(document) = self.editor_document() {
            document.notify_render_input_changed(RenderDirtyReason::HostResync);
        }
    }

    /// 登记一次"实例激活后的宿主重同步"（WP-6）。
    ///
    /// 只清采样时刻、置文档级待办并登记结构变化 —— 枚举与通知都由结构闸的下一拍
    /// 合并执行一次。`setActive` 是宿主回调，批量粘贴时逐实例同步枚举就是 O(N²)。
    pub(crate) fn note_instance_activated(&self) {
        let Ok(document) = self.editor_document() else {
            return;
        };
        *document.ui_inventory_sampled_at.lock_or_recover() = None;
        document.note_host_resync_pending();
        document.note_structure_change(crate::render::document::StructureChange::Inventory);
    }

    /// UI 定时器路径：时钟每次跟，几何/清单按 [`ExtensionOwner::enumeration_interval`] 节流。
    ///
    /// 【为什么时钟与枚举分开节流】定时器是 20ms（50Hz）。播放光标必须跟得上
    /// （`host.sample` 很便宜），但几何/清单枚举即使有代次缓存，每 tick 仍要付
    /// `GetProjectStateChangeCount` 等若干宿主调用，还会与 actor/渲染线程争同一把
    /// document 事务。宿主真变了时下一次节流点会捕捉到（≤100ms），用户不可感。
    ///
    /// 【为什么节流间隔是动态的】连续的结构性绑定失败（folder 父轨上"2 个 region 对
    /// 1 个候选"）不会在 100ms 内自愈，却会以这个节奏完整枚举宿主工程。退避把这种
    /// "永不成功"的重试降到 4 秒一次，而宿主几何代次一变就立刻回到 100ms。
    ///
    /// 【为什么不把节流放进 `refresh_host_transport` 本身】写回路径（导入/分割/
    /// 剪贴板）与测试依赖它**同步**把新几何取回来；节流在那里会把"刚写完就读到新值"
    /// 变成"下次再看"。所以节流只属于定时器这一个调用方。
    pub(crate) fn refresh_host_transport_tick(&self) {
        // 【只在领导者上跑】这条路径会清文档级采样时刻、枚举宿主工程、请求装配。
        // 53 个实例各跑一次就是本轮"批量粘贴卡死"的核心放大器（见
        // `routing::live_document_leaders`）。断言只钉住"调用点错了"，不改变行为。
        debug_assert!(
            cfg!(test) || self.view_attached() || !self.is_bound(),
            "the document heartbeat must only run on a view-attached leader"
        );
        // 【内容失效的兜底】`end_editing` 收口时会收敛一次，但"回调不发生在编辑会话
        // 里"的路径存在（工程加载、宿主不调用 `beginEditing` 的批量操作）。定时器是
        // 唯一还会跑的节拍，在这里 `swap` 一次就够 —— 它只在计数非零时才真的失效。
        if let Ok(document) = self.editor_document() {
            document.flush_content_invalidation();
        }
        // 【旁通读数必须在枚举之前】它决定"这次编辑要不要合成"，而枚举可能正在退避；
        // 两者同一 tick 内都要，但只有旁通是"用户刚按了一下"级别的时效。
        self.poll_host_bypass();
        // 【T5：前台恢复的本地信号】编辑器窗口是 `WS_CHILD`，收不到 `WM_ACTIVATEAPP`；
        // 而 `resume_resync()` 的唯一调用点是 `setActive(true)`，宿主切窗口焦点时不会重发。
        // 于是"后台→前台"没有任何入口。这里用**定时器自身的间隔**补上：20 ms 的定时器
        // 被挂起/降频后，恢复后的第一次 tick 与上一次之间的间隔必然远大于一个周期。
        // 它不需要任何宿主配合，也不改变线程模型。
        let resumed = {
            let mut last = self.last_view_tick.lock_or_recover();
            let now = std::time::Instant::now();
            let resumed = last.is_some_and(|at| now.duration_since(at) >= FOREGROUND_RESUME_GAP);
            *last = Some(now);
            resumed
        };
        if resumed {
            // 【为什么是 debug 且必须限流】后台→前台是**常态**（窗口失焦、宿主降频），
            // 每个实例的定时器都会各自"恢复"一次；52 个实例时它每秒几十行，
            // 描述的是心跳而不是事件。限流只作用于文案，resync 仍然每次都跑。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Debug,
                "ara.view-timer.resume",
                format_args!(
                    "[ara] the view timer resumed after a long gap; resyncing host geometry and inventory"
                ),
            );
            self.resume_resync();
        }
        // 【T4：自愈必须先于 gating】`refresh_host_transport_inner` 的第一行是
        // `host_query_stamp()` 的早退，而自愈原本写在它**之后**。恰恰在重开工程 /
        // `assignments` 为空时 stamp 拿不到 —— 于是最需要自愈的场景一行都不执行，
        // 且完全沉默（这是"round 16 加了自愈却仍然复现"的直接原因）。
        //
        // "我们多久没成功采过样"不需要任何授权：它是本侧的时钟事实。把"记录需求"
        // 与"执行动作"分开之后，随后的枚举仍会被原来的 gating 拦下（正确），
        // 但恢复需求已经被记下来了，下一次 stamp 可用时会真正执行。
        // 【T-R4】宿主节拍没挂上时，任何**非宿主线程**的宿主调用都要白等 250 ms
        // 再熔断 —— 光标不跟手、清单不刷新，全都长这个样子。视图定时器是唯一还会
        // 跑的节拍，让它补一次（`ensure_host_timer` 自带 5 s 退避，幂等）。
        if let Some(host) = self.native_host() {
            host.ensure_host_timer();
            // 【为什么这条是 WARN】节拍没挂上时，每次宿主调用都要白等 250 ms 再熔断 ——
            // 光标不跟手、清单不刷新，全都长这个样子。限流器保证稳态下最多一行。
            if !host.host_timer_attached() {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "reaper.timer-missing",
                    format_args!(
                        "[reaper-host] the host timer is not attached; host calls run on the view thread and may wait up to 250 ms each"
                    ),
                );
            }
        }
        self.heal_stale_inventory_stamp();
        // 【T23】视图定时器是"宿主不再回调"时唯一还会跑的节拍：在这里提出收口请求。
        self.request_settle_if_overdue();
        self.refresh_host_transport_inner(true);
        // 【文档级清单合并窗口的尾随点】ARA 回调只登记请求，真正枚举在这里发生：
        // 一次批量粘贴的 52 次 `endEditing` 于是收敛成一次完整枚举。
        self.service_structure_settle();
        // 【渲染重试的唯一节拍】见 `service_render_retries`：`prepare_job` 的每一个
        // "这一轮没算"都必须在这里被兑现，否则那一版永远不发布（用户看到的是
        // "参数线画完了，有时候完全不出声"）。它只读原子量，稳态下每个实例一次读。
        if let Ok(document) = self.editor_document() {
            document.service_render_retries();
        }
        // 【读数的唯一出口】上面两条链各有十余处早退，而"读数变了"这件事不能跟着
        // 一起早退 —— 它正是用户看到"卡在等待宿主音频"的那一屏。放在最后，是因为
        // 它要读的 `ui_tracks` / `region_items` 刚刚被那两条链更新过。
        self.publish_host_audio_status();
        // 【撤销日志的唯一节拍】宿主撤销游标只能在宿主线程读；这一拍正是宿主线程
        // （REAPER 的 timer 回调）或视图线程，两条路径都在这里汇合。没有待办时它只
        // 读一次游标。
        if let Some(host) = self.native_host() {
            if let Ok(document) = self.editor_document() {
                document.service_param_history(&host);
            }
        }
    }

    /// 非领导者实例的心跳：只采样**本实例**的旁通事实。
    ///
    /// 【为什么只有这一件事】transport、几何、清单、装配都是**文档级**事实：53 个
    /// 实例各算一遍不会更准，只会把宿主主线程占满。旁通是唯一的例外 —— REAPER 给
    /// 每个 playback region 一个独立的 FX 实例，旁通状态逐实例不同。
    ///
    /// 【为什么节流到 750 ms】它只是"用户按了一下旁通"的时效要求（远低于人的可感
    /// 阈值），而每次采样都是一次宿主调用。与 `poll_host_bypass` 自己的 100 ms 闸
    /// 串联之后，稳态下每实例每 750 ms 一次。
    pub(crate) fn refresh_playback_facts_tick(&self) {
        const INTERVAL_MS: u64 = 750;
        // 【音频线程的读数在这里落地】pass 汇总与旁通采样都是"这一拍读一次原子"，
        // 而它们此前有一条在**实时线程**上（见 `report_capture_passes`）。
        // 放在旁通的节流之前：旁通读数新鲜时也要有机会把 pass 汇总写出来。
        self.report_capture_passes();
        if self.host_bypass_sample_age_ms() < INTERVAL_MS {
            return;
        }
        self.poll_host_bypass();
    }

    /// **T23**：把"宿主不再收口"这件事从插件侧提出来。
    ///
    /// 【为什么需要它】`ready` 回到真只依赖宿主发起的四个入口。宿主一旦 `beginEditing`
    /// 之后再也不收口，或者积压了模型变化却不再调 `notifyModelUpdates`，插件就永久
    /// 停在未就绪 —— 用户唯一的出路是删掉插件再加。
    ///
    /// 本函数只**置位**（文档上的两个原子量），真正的收口由 ARA 控制器在它下一次
    /// 回调里执行（见 `ControllerAdapter::service_forced_settle`）。桥的 `PluginRuntime`
    /// 不是 `Send`/`Sync`，从这条线程直接调用它是未定义行为。
    ///
    /// 【为什么用 `try_lock`】音频线程也会调它。拿不到文档槽就跳过 —— 下一次块
    /// （10 ms 后）会再来，而"宽限期"本来就是秒级，漏一拍没有影响。
    pub(crate) fn request_settle_if_overdue(&self) {
        let Ok(slot) = self.document.try_lock() else {
            return;
        };
        // 【为什么先看强引用计数】`Weak::upgrade` 会临时把强计数加一。如果那个 `Weak`
        // 恰好是**最后一个**引用（文档已经被别处 drop、只剩这里的弱引用），升级就会
        // 让我们成为最后一个持有者，而随后的 `drop(document)` 会在**这条线程**上跑
        // `DocumentSession` 的析构 —— 它要释放整份时间线、参数曲线与缓存。
        // 而这条线程就是音频线程：一次析构 = 一次不可预测的阻塞。
        //
        // 计数 > 1 说明还有别人活着，升级与释放都不会触发析构；否则这一次直接放弃
        // （下一次块 10 ms 后还会来，而宽限期本来就是秒级）。
        let alive = slot.as_ref().is_some_and(|weak| weak.strong_count() > 1);
        let document = if alive {
            slot.as_ref().and_then(std::sync::Weak::upgrade)
        } else {
            None
        };
        drop(slot);
        let Some(document) = document else {
            return;
        };
        document.request_settle_if_overdue();
    }

    /// 距上次成功采样超过 `STALE_SAMPLE_GRACE` 就清掉采样时刻，让下一次真正执行强制重采。
    ///
    /// 【为什么它不取 `host_query_stamp`】那条路径会因为"没有 document / 没有分配 /
    /// 已关闭"而失败，而这三者正是"后台恢复后界面不刷新"的常见形状。时钟维护
    /// 不能依赖它们。
    pub(super) fn heal_stale_inventory_stamp(&self) {
        let Ok(document) = self.editor_document() else {
            return;
        };
        let stale = document
            .ui_inventory_sampled_at
            .lock_or_recover()
            .is_none_or(|at| at.elapsed() >= STALE_SAMPLE_GRACE);
        if stale {
            *document.ui_inventory_sampled_at.lock_or_recover() = None;
        }
    }

    pub(super) fn refresh_host_transport_inner(&self, throttled: bool) {
        // 【时钟发布**不再**由几何授权门住】`host_query_stamp()` 回答的是"这份清单 /
        // 几何此刻能不能查"，而时钟只需要"宿主在哪儿、在不在播"。两者绑在一起的后​果：
        // 没有 document / 没有分配 / 实例刚关闭时拿不到 stamp ⇒ 一次也不发布 ⇒
        // `host_is_fresh()` 150 ms 后为假 ⇒ 光标退回音频块读数，而**编辑器实例不处理
        // 音频**，那两个量恒为 `(0,false)` ⇒ 用户看到"跳到位之后冻住一会儿"。
        //
        // 现在：先采一次并发布（授权判据仍要过 —— 采样本身是宿主调用），再用 stamp
        // 决定要不要继续做下面那一段清单刷新。
        // 【节拍取法：不等事务】`throttled` 就是"这是周期性节拍"的标志（见
        // `refresh_host_transport_tick` 的说明）。写回路径仍然要同步拿几何。
        let stamp = match if throttled {
            self.try_host_query_stamp()
        } else {
            self.host_query_stamp()
        } {
            Ok(stamp) => Some(stamp),
            Err(error) if error == HOST_QUERY_BUSY => return,
            Err(_) => None,
        };
        let host = self.native_host();
        if let Some(host) = host {
            // 【为什么授权判据在有 stamp 时才用】**没有 stamp**（无文档 / 无分配）时
            // 恰恰是最需要时钟的时刻：宿主在播、而插件这边还没长出手臂。此时按
            // "宿主原生可用"直接采样；采样是只读查询，失败也只是拿不到读数。
            let authorized = stamp
                .as_ref()
                .is_some_and(|stamp| self.host_query_authorized(stamp));
            if stamp.is_none() || authorized {
                // 【授权闭包必须**真的**问授权】`sample` 在一次调用里要过 3~6 次闭包
                // （`checked` 在每次宿主调用前后各问一次）。此前这里写的是
                // `|| stamp.is_none()` —— 只要文档存在就恒为假 ⇒ ARA 形态下
                // `publish_host` 一次都不执行，光标永远冻住，而且**完全静默**。
                //
                // 现在闭包里只做原子读与弱引用判活，不枚举宿主绑定：50 Hz 下那会把
                // 一次 20 ms 的心跳拖成 200 ms（而正确性只需要"这份盖戳还有效"）。
                let allowed = || match &stamp {
                    None => true,
                    // 【两层判据各管各的作用域】`sample_allowed` 判的是**文档级**三条
                    // （活着 / revision / scope）；本实例的 assignment 版本是本层自己的
                    // 第 4 条。采样本身也是一次宿主调用：隐藏 getter 重入把本实例的分配
                    // 改掉之后，这一次读数就不该再被采用。
                    Some(stamp) => {
                        self.assignment_revision() == stamp.assignment
                            && sample_allowed(
                                Some((stamp.model, stamp.scope)),
                                Some((
                                    stamp.document.is_alive(),
                                    stamp.document.revision.load(Ordering::Acquire),
                                    stamp.document.scope_revision.load(Ordering::Acquire),
                                )),
                            )
                    }
                };
                match host.sample(allowed) {
                    Ok((position, playing)) => {
                        // 【为什么是 `host_clock` 而不是 `self.clock`】ARA 下两者碰巧是
                        // 同一个 `Arc`（见 `bind_to_document`），但读路径走的是文档时钟
                        // （`EditorSession::host_clock`）。取值只留一处，两个答案就不会漂移。
                        if let Some(clock) = self.host_clock() {
                            clock.publish_host(position, playing);
                        }
                    }
                    Err(error) => {
                        if let Some(clock) = self.host_clock() {
                            clock.note_sample_failure(&error);
                        }
                    }
                }
            }
        }
        let Some(stamp) = stamp else {
            return;
        };
        if !self.host_query_authorized(&stamp) {
            return;
        }
        // 【前台恢复不依赖 setActive】后台期间定时器可能停摆；超过一个刷新周期
        // 没有成功采样过，就强制一次完整枚举（清掉采样时刻，让 `refresh_ui_inventory`
        // 跳过"令牌未变"的早退），并跳过实例级节流。
        let stale_sample = stamp
            .document
            .ui_inventory_sampled_at
            .lock_or_recover()
            .is_none_or(|at| at.elapsed() >= STALE_SAMPLE_GRACE);
        if stale_sample {
            *stamp.document.ui_inventory_sampled_at.lock_or_recover() = None;
        }
        if throttled && !stale_sample {
            let mut last = self.last_enumeration.lock_or_recover();
            let now = std::time::Instant::now();
            if last.is_some_and(|last| now.duration_since(last) < self.enumeration_interval()) {
                return;
            }
            *last = Some(now);
        } else if throttled {
            *self.last_enumeration.lock_or_recover() = Some(std::time::Instant::now());
        }
        self.refresh_host_geometry();
        // editor-only通常没有所属take；一个工程GUI必须驱动真正隐藏playback实例的只读采集。
        // renderer_owners仅返回本真实文档的活租约，不扫描全局实例，也不借名称/位置找take。
        for owner in stamp.document.renderer_owners() {
            if !self.host_query_authorized(&stamp) {
                break;
            }
            if owner.renders_playback() && !std::ptr::eq(self, Arc::as_ptr(&owner)) {
                owner.refresh_host_geometry();
            }
        }
        // 【写回路径必须同步】`throttled == false` 来自导入 / 分割 / 剪贴板：调用方
        // 紧接着就要读新几何，所以绕过失败退避（仍然受 single-flight 约束）。
        self.refresh_ui_inventory_inner(!throttled);
        // 清单是装配的输入之一（见 `DocumentSession::assembly_dirty`）：它一变就必须重装，
        // 否则新出现的 item 只能以无源占位出现 —— 那正是"粘贴出来的片段一直等宿主音频"。
        stamp.document.flush_pending_assembly();
    }
    /// GUI清单按项目change/model/scope代次刷新，不每20ms枚举所有item，也不借活动工程。
    ///
    /// 【为什么入口有三个】调用方分三类，语义不同：
    ///   * **写回路径与测试**要求**同步**看到新几何（导入 / 分割 / 剪贴板 / 写回目标
    ///     解析），走 `refresh_ui_inventory()`，忽略失败退避但仍然受 single-flight
    ///     约束；
    ///   * **每一个 per-item / per-instance 的宿主回调**（`endEditing`、绑定、分配）
    ///     只走 `mark_inventory_dirty()`：登记一次，什么都不做；
    ///   * **心跳**走 `service_structure_settle()`，由文档级合并窗口决定什么时候
    ///     真的枚举 —— 一批变化只产生一次全量工作。
    pub(crate) fn refresh_ui_inventory(&self) {
        self.refresh_ui_inventory_inner(false);
    }

    /// 登记一次宿主**结构性变化**。**不**做任何工作 —— 由文档闸的下一拍收口。
    ///
    /// 【为什么 ARA 回调必须走这条】`endEditing` / `bindDocumentToExtension` /
    /// region 分配回调都在宿主主线程上同步执行，而一次收口是 O(owner × item) 次
    /// 宿主调用。批量粘贴 52 条时逐条收口，就是把"一次用户动作"放大成 52 次全工程扫描
    /// —— 现场 5 秒内 105 组实例回调，宿主线程被占满 3–6 秒。
    pub(crate) fn mark_structure_change(&self, change: crate::render::document::StructureChange) {
        if let Ok(document) = self.editor_document() {
            document.note_structure_change(change);
        }
    }

    /// 登记"清单可能变了"（最常见的那一档）。
    pub(crate) fn mark_inventory_dirty(&self) {
        self.mark_structure_change(crate::render::document::StructureChange::Inventory);
    }

    /// 文档领导者每拍调用：闸到期就做**一次**收口（枚举 → 重绑 → 装配 → 读数）。
    ///
    /// 【为什么收口只有一个出口】收口要遍历整棵轨道树、重绑全部 region、重建整条
    /// 时间线。它此前散在 `endEditing` / `bindDocumentToExtension` / 分配回调里各跑
    /// 一遍，于是代价与"宿主回调了几次"成正比而不是与"变化了几次"成正比。
    /// 现在所有登记都汇到这里，由 [`StructureGate`] 的合并窗口决定什么时候做。
    pub(crate) fn service_structure_settle(&self) -> bool {
        let Ok(document) = self.editor_document() else {
            return false;
        };
        let Some(request) = document.structure.due() else {
            return false;
        };
        let started = std::time::Instant::now();
        let published_before = document.ui_tracks_stamp.load(Ordering::Acquire);
        let presentation_before = document.presentation_revision.load(Ordering::Acquire);
        self.refresh_ui_inventory_inner_with(false, false);
        document.flush_pending_assembly();
        // 【WP-6】批量 `setActive` 只登记了重同步请求：这里合并成一次，通知所有实例
        // 按 HostResync 重新决定是否重排。`refresh_ui_inventory_inner` 已经枚举过清单。
        if document.take_host_resync_pending() {
            document.notify_render_input_changed(
                crate::render::extension::RenderDirtyReason::HostResync,
            );
        }
        // 【一条读数回答"这一轮风暴合并了多少、真正重建了几次"】没有它时，
        // "为什么卡" 与 "为什么没更新" 在日志里完全同形 —— 两者都只有一堆
        // 逐实例的生命周期行。
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Debug,
            "ara.settle",
            format_args!(
                "[settle] merged={} reasons={} waited_ms={} starved={} elapsed_ms={} published={} rebuilt={}",
                document.structure.last_merged(),
                document.structure.last_reasons(),
                request.waited_ms,
                request.starved,
                started.elapsed().as_millis(),
                document.ui_tracks_stamp.load(Ordering::Acquire) != published_before,
                document.presentation_revision.load(Ordering::Acquire) != presentation_before,
            ),
        );
        true
    }

    fn refresh_ui_inventory_inner(&self, force: bool) {
        self.refresh_ui_inventory_inner_with(force, true);
    }

    /// `wait=false` 只给定时器路径：宿主事务被后台持有时跳过这一轮，
    /// 不能把宿主 UI 线程停在锁上（写回/前台恢复仍用 `wait=true`）。
    fn refresh_ui_inventory_inner_with(&self, force: bool, wait: bool) {
        let stamp = if wait {
            self.host_query_stamp()
        } else {
            self.try_host_query_stamp()
        };
        let Ok(stamp) = stamp else {
            return;
        };
        // 【single-flight】一次枚举覆盖**全部 owner 的 scope 并集**，所以同一文档
        // 同一时刻只允许一次。后到者直接复用前者的结论（而不是各自把对方的授权
        // 判据踩掉、双双判定"不完整"）。
        let Some(mut lease) = stamp.document.structure.begin() else {
            return;
        };
        // 【退避】上一轮中途作废之后的 250 ms–2 s 里不再重试。失败 → 清采样时刻
        // → 下一拍立刻重试 是现场 185 条 `inventory.aborted` 的成因。
        if !force && stamp.document.structure.blocked() {
            return;
        }
        // 【完整性：只有**真的开始枚举**才判假，成功走到末尾才置真】
        //
        // 呈现层据此决定"清单里缺席"能不能当成"宿主删掉了它"。这里的时序是
        // **整个机制的死穴**：本函数有十余处提前 return（未授权、令牌未变、没有
        // 原生扩展……），而它们都是"这一轮什么都没发生"，不是"枚举没做完"。
        // 此前那一句写在最前面，于是**任何一次早退都会把标志留在 false**，
        // 而稳态下早退是绝大多数轮次 ⇒ `inventory_is_complete()` 几乎永远为假 ⇒
        // "清单里没有它"这条删除证据永远不成立 ⇒ 孤儿 clip 永久留在画布上
        // （用户报的"宿主里没有、插件里还在"）。
        //
        // 现在：早退**不动**这个标志（保持上一轮的结论），只在真正进入枚举循环
        // 之前判假。
        let Some(host) = self.native_host() else {
            // 没有原生扩展接口 —— 这是 **ARA-only 宿主**（Studio One / Cubase / Nuendo /
            // Logic …）的正常形态，不是"不受支持"：时间线有内容、音频能出、参数能调，
            // 只读的只有**片段几何写回**，而那由能力位门控（`HostCapabilities`），
            // 不需要任何横幅。
            //
            // 【为什么这里不再区分"未识别的宿主"】两者此前共用一个三元表达式，而
            // `ara_only` 那一支**恒为真**：`bind_host_adapter` 只会存 `Some(Native)` 或
            // `None`，而 `host_backend()` 把 `None` 映射成 `AraOnly`。所以"未识别"那一态
            // 从来没有产出者，而它的文案（「本宿主尚不支持 / 时间线会是空的」）对每一个
            // 真能走到编辑器里的宿主都是**假的**。真正"既不提供原生扩展、也不提供 ARA"
            // 的宿主根本不会有文档，插件报的是 `ARA_NOT_BOUND` 那条终态错误，
            // 不会表现为"空白时间线 + 一条猜错方向的横幅"。
            //
            // 因此这里不再产生任何宿主支持类提示；读数由每拍的
            // `publish_host_audio_status` 统一产出（它会因为"没有宿主 item 清单"
            // 而落到 `Ready`，见 `classify_host_audio` 的第一支）。
            //
            // 【ARA-only 也必须推进 render_epoch】原生扩展缺席不代表"没有渲染输入"：
            // ARA 模型自己就能给出时间拉伸与内容淡化（`RenderItemFacts` 的 ARA 三字段）。
            // 此前这里直接 return ⇒ `render_facts` 永不更新、`render_epoch` 永不推进 ⇒
            // 宿主在 ARA 侧改了这两项，插件继续用旧配置渲染（静默的正确性 bug）。
            // ARA 拿不到方向/循环/声道（ARA 表达不到，见 `ara::mapping::LOST_FIELDS`），
            // 所以这里只登记 ARA 能给出的字段，不假装有原生事实。
            self.refresh_ara_render_facts(&stamp);
            return;
        };
        let allowed = || self.host_query_authorized(&stamp);
        let Ok(change) = host.geometry_revision(allowed) else {
            return;
        };
        let token = (change, stamp.model, stamp.scope);
        // 令牌相同 **且** 距上次完整采集还没超过 `FACTS_REFRESH_INTERVAL` 才早退。
        // 光看令牌会漏掉 take/item 级事实变化（倒放 / 声道模式），因为宿主未必为它们
        // 推进 `GetProjectStateChangeCount` —— 那会让 `render_facts` 永不更新，正是
        // "倒放后波形变了、声音没变"的第二层缺口（见 `ui_inventory_sampled_at` 与
        // `FACTS_REFRESH_INTERVAL`）。
        let fresh = stamp
            .document
            .ui_inventory_sampled_at
            .lock_or_recover()
            .is_some_and(|at| at.elapsed() < FACTS_REFRESH_INTERVAL);
        let stored = *stamp.document.ui_inventory_stamp.lock_or_recover();
        if self.host_query_authorized(&stamp) && fresh && stored == Some(token) {
            // 【"这一轮什么都没做"也必须可读】(WP-6) 没有它，"为什么批量粘贴时卡"
            // 与"为什么粘贴之后没更新"在日志里同形 —— 两者都只有一堆逐实例的生命周期行。
            hifishifter_kernel::log_limiter::emit_on_change(
                log::Level::Debug,
                "ara.enumeration.reused",
                (stamp.model, stamp.scope),
                || {
                    format!(
                        "[ara] enumeration: round=0 items=0 owners_served=0 reused=1 \
                         (model={} scope={})",
                        stamp.model, stamp.scope
                    )
                },
            );
            return;
        }
        // 【宿主 tempo map 重读】只有走到这里（令牌变了 / 兜底采样到期）才读 ——
        // 与清单同一拍，不每轮重算。API 缺失 / 空 map / 读取失败必须分开：失败不能
        // 清空上一份好值，也不能让 ARA 的临时值覆盖有效的 native map。
        if host.has_tempo_map_api() {
            let tempo_map = host.read_reaper_tempo_map(&allowed);
            stamp.document.set_native_tempo_map(tempo_map);
        } else {
            stamp.document.set_native_tempo_unsupported();
        }
        // 令牌本身是否变了。强制重采（令牌没变、只是采样过期）时若事实也没变，
        // 就不发布、不 bump `ui_geometry_revision`、不失效渲染 —— 兜底采样必须**无副作用**，
        // 否则空闲工程会被 1Hz 的假变更搅得前端反复重绘。
        let token_changed = stored != Some(token);
        // 【枚举从这里开始】只有走到这一行，"清单不完整"才成立 —— 上面每一条
        // 提前 return 都是"这一轮什么都没发生"，不该把结论改写成"枚举失败"
        // （见本函数开头关于 `inventory_is_complete` 的说明）。
        stamp
            .document
            .inventory_incomplete
            .store(true, Ordering::Release);
        let mut tracks = std::collections::BTreeMap::new();
        let mut seen = std::collections::BTreeSet::new();
        // 上一轮已经发布的宿主轨身份（`ui_tracks[guid].id` → 它的 guid 与父轨）。用来
        // 回答"这条 id 是不是别人的"：宿主轨第一次学身份时只准学没人占的 id（见下面的
        // "身份只学一次"）。带上父轨是为了认出**同一个 folder 里的兄弟轨** —— 它们由
        // 同一个实例处理、共用一个参数根，互相"占用"是正常的。
        let known_owner: std::collections::HashMap<String, (String, Option<String>)> = stamp
            .document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks)
            .iter()
            .map(|(guid, track)| (track.id.clone(), (guid.clone(), track.parent_guid.clone())))
            .collect();
        // 诊断计数：多少 item 认领到了 region（没认领的只能是无源占位）。
        let mut item_count = 0usize;
        let mut claimed_items = 0usize;
        // 这一轮真正发了几次逐 owner 的 `ui_scope`（WP-6 的代价读数）。
        let mut owners_served = 0usize;
        // 【整轮作废的唯一出口】见下面枚举循环里的说明（I11）。
        let mut aborted: Option<String> = None;
        // 本实例所在轨道的 `I_FOLDERDEPTH`；读不出来保持 `None`（见 `HostAudioState`）。
        // 【一次枚举只取一次每个 owner 的绑定几何】内层原本对 (owner × track) 每一对
        // 都重取一遍 `host_geometries_locked`（克隆整份绑定 + 重建 key 集合）。take FX
        // 下 53 个实例共享**同一条**轨，于是同一次枚举里那 53 份相同的绑定被克隆了
        // 53 × 53 遍。现在先建一张 item → region key 的表，之后每条轨只查表。
        //
        // 【为什么"第一个 owner 胜出"与旧实现一致】旧实现对每个 owner 找第一条命中的
        // 绑定并 `break`，顺序就是 `renderer_owners()` 的顺序；这里用 `or_insert` 保留
        // 同样的先到者。
        let bound_items: std::collections::HashMap<String, u64> = {
            let mut map: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
            for candidate in stamp.document.renderer_owners() {
                if !allowed() {
                    return;
                }
                for bound in candidate.host_geometries_locked(&stamp.document) {
                    map.entry(bound.geometry.item_id.clone())
                        .or_insert(bound.region_key);
                }
            }
            map
        };
        let mut fx_folder_depth: Option<i32> = None;
        for owner in stamp.document.renderer_owners() {
            if !allowed() {
                return;
            }
            let Some(host) = owner.native_host() else {
                continue;
            };
            let own_allowed = || {
                allowed()
                    && !owner.is_closed()
                    && owner
                        .editor_document()
                        .is_ok_and(|doc| Arc::ptr_eq(&doc, &stamp.document))
            };
            let Ok(parent) = host.direct_track_target(&own_allowed) else {
                continue;
            };
            // 只读本实例那条轨道的单值，不枚举整个工程。放在 `seen` 去重之前：本实例
            // 可能不是本轮第一个被处理的 owner，去重会让它被跳过。
            if std::ptr::eq(self, Arc::as_ptr(&owner)) {
                fx_folder_depth = parent.folder_depth(&own_allowed).ok();
            }
            // 父轨已枚举过 ⇒ 它的全部后代也已经在 `tracks` 里，不必重走一遍。
            // 【take FX 是例外】每个 take 实例的清单只含**自己那条 take 的 item**，
            // 同一轨道上的两个实例共享 track GUID 而内容不同 —— 按轨跳过会让第二个
            // 实例的片段整条不出现（见下面的按 GUID 合并）。
            if !owner.host_placement().is_take_fx() && seen.contains(parent.inventory_guid()) {
                continue;
            }
            // FX 挂在 folder 轨上时，folder 轨自身通常没有 item：连同后代一起枚举，
            // 否则整组在插件里"看不见"（ARA 侧没有 folder 概念，只能从宿主清单取）。
            let adopted = stamp.document.adopted_track_ids();
            // 【位置必须在枚举之前求值】清单作用域与能力位都按放置位置派生；
            // 位置是"这一轮宿主对象是谁"的唯一来源，读旧值会让 take 实例去枚举整轨。
            // 【枚举失败 = 这一轮不完整】只有"这个实例已经关了"才算"它没有清单"（那是
            // 正常退役，跳过即可）。其余失败（授权在枚举中途失效、宿主 API 读不出、
            // 指针无效）都意味着**这一轮拿到的东西不可信** —— 发布它就是把一次抖动写成
            // 一次真实删除（见下面 I11 的说明）。
            if owner.is_closed() {
                continue;
            }
            owners_served += 1;
            let scope = match host.ui_scope(&own_allowed, &adopted) {
                Ok(scope) => scope,
                Err(reason) => {
                    aborted = Some(reason);
                    break;
                }
            };
            // 【I11：不完整的枚举整轮作废】一条 take 读不出来只降级**那一条 item**（I4），
            // 但"少了一条 item 的清单"与"用户真的删了一条"在内容比较上同形。发布前者
            // 就等于把一次授权抖动说成一次真实删除：装配少一条 clip ⇒ `clip_ids` 变 ⇒
            // 文档代次前进 ⇒ 53 个实例全部重渲一轮，界面上那条片段闪一下。
            //
            // 现在整轮丢弃：不发布 `ui_tracks`、不推进几何代次、不动装配，只留一行读数并
            // 把采样时刻清掉（下一次 tick 立刻重试，不必等令牌变化）。
            if !scope.complete {
                aborted = Some(scope.reason.unwrap_or_else(|| "unknown reason".to_owned()));
                break;
            }
            let own_tracks = scope.tracks;
            // 【take FX 实例不参与按轨去重】每个 take 实例的清单只含**自己那条 take
            // 的 item**：同一轨道上的两个实例共享 track GUID 而内容不同。按 GUID
            // 跳过会让第二个实例的片段整条不出现 —— 现场"粘贴 52 个 item 之后清单
            // 只剩 97 条"，被吃掉的正是这条去重丢下的。
            //
            // 【为什么也不许它登记】`seen` 同时是"这条轨已经整份枚举过"的证据，
            // 而 take 实例看到的从来不是整份。让它登记会挡住随后那条**真正完整**的
            // 轨道实例，于是片段数取决于"谁先被遍历到"—— 也就是注册顺序。
            // 它们走下面按 `item_id` 合并的分支，重复的 item 会被就地合并。
            let take_fx = owner.host_placement().is_take_fx();
            for mut track in own_tracks {
                if !take_fx && !seen.insert(track.guid.clone()) {
                    continue;
                }
                // 【锁序】按 `document.rs` 声明的层级取锁：`timeline`(2) 先于
                // `clip_ids`(4)。此前这里是反的 —— 与 `session.rs::analysis_timeline`
                // 的正序共存，构成真实的死锁窗口。
                let timeline = stamp
                    .document
                    .timeline
                    .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
                let ids = stamp.document.clip_ids.lock_or_recover();

                // 这条宿主轨能从 clip 学到的模型身份（见下面的"只学一次"）。
                //
                // 【为什么查表而不是扫 owner】见上面 `bound_items` 的说明。语义与旧实现
                // 逐项一致：仍然是"本轨第一条被某个 region 绑定的 item"决定轨道身份，
                // 而 `claimed_items` 现在按 item 计数一次 —— 两个 owner 绑定同一个 item
                // 时旧实现会把它数两遍，于是 `claimed` 可能超过 `item_count`。
                let mut learned: Option<String> = None;
                let mut claimed_here = 0_usize;
                for item in &track.items {
                    let Some(region_key) = bound_items.get(&item.geometry.item_id) else {
                        continue;
                    };
                    claimed_here += 1;
                    if learned.is_none() {
                        if let Some(id) = ids.get(region_key) {
                            if let Some(clip) = timeline
                                .as_ref()
                                .and_then(|t| t.clips.iter().find(|c| &c.id == id))
                            {
                                learned = Some(clip.track_id.clone());
                            }
                        }
                    }
                }
                claimed_items += claimed_here;
                drop(timeline);
                drop(ids);
                // 【身份只学一次，而且不许抢】此前这里无条件 `track.id = clip.track_id`：
                // 宿主把 item 从轨道 1 拖到轨道 2 之后，轨道 2 从**这条 clip** 学到的是
                // 轨道 1 的模型 id —— 于是 `ui_tracks` 里两条宿主轨共用一个身份，
                // `present_host_inventory` 再忠实地把两条并成一条（用户报的"两条轨折成
                // 一条"）。身份是**参数根**的键，一旦被抢，轨道 1 的曲线就挂到了轨道 2 上。
                //
                // 现在：已经学过的轨道绝不重学（`ui_tracks` 里记着它）；第一次学也不许
                // 选一个已经被别的宿主轨占用的 id —— 学不到就保留自己的宿主身份，
                // 宁可多一行空轨，也不能把两条轨并成一条。
                if track.id.starts_with("host-track-") {
                    let previous = stamp
                        .document
                        .ui_tracks
                        .lock_or_recover_ranked(crate::sync::LockRank::UiTracks)
                        .get(&track.guid)
                        .map(|old| old.id.clone());
                    let own_guid = track.guid.clone();
                    let own_parent = track.parent_guid.clone();
                    let taken_by_other = |id: &str| {
                        known_owner.get(id).is_some_and(|(guid, parent)| {
                            guid != &own_guid && !(parent.is_some() && parent == &own_parent)
                        })
                    };
                    let next = match previous {
                        Some(id) if !id.starts_with("host-track-") => id,
                        _ => learned
                            .filter(|id| !taken_by_other(id))
                            .unwrap_or_else(|| track.id.clone()),
                    };
                    track.id = next;
                }
                // 【为什么按 GUID 合并而不是覆盖】take FX 下同一轨道可以有多个实例，
                // 各自的清单只含自己那条 take 的 item；直接覆盖会让后一个实例把前一个
                // 的片段顶掉。轨道 FX 下两份清单内容相同，合并是空操作。
                match tracks.entry(track.guid.clone()) {
                    std::collections::btree_map::Entry::Vacant(slot) => {
                        item_count += track.items.len();
                        slot.insert(track);
                    }
                    std::collections::btree_map::Entry::Occupied(mut slot) => {
                        let existing = slot.get_mut();
                        for item in track.items {
                            let known = existing
                                .items
                                .iter_mut()
                                .find(|known| known.geometry.item_id == item.geometry.item_id);
                            match known {
                                // 【同一 item 被两种实例枚举到】轨道 FX 那一份的写回目标是
                                // active take，take FX 那一份指向实例自己绑的 take —— 后者
                                // 更具体，保留它；反过来会把写回指到别人的 take 上。
                                Some(slot) => {
                                    if item.bound_take.is_some() && slot.bound_take.is_none() {
                                        *slot = item;
                                    }
                                }
                                None => {
                                    existing.items.push(item);
                                    item_count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        // 【I11：不完整的枚举整轮作废】一条 take 读不出来只降级**那一条 item**（I4），
        // 但"少了一条 item 的清单"与"用户真的删了一条"在内容比较上同形。发布前者就等于
        // 把一次授权抖动说成一次真实删除：装配少一条 clip ⇒ `clip_ids` 变 ⇒ 文档代次
        // 前进 ⇒ 53 个实例全部重渲一轮，界面上那条片段闪一下（现场 18:29:39 / 18:30:06 /
        // 18:30:20 三次）。
        //
        // 现在整轮丢弃：不发布 `ui_tracks`、不推进几何代次、不动装配。`inventory_incomplete`
        // 保持真（"这一轮没读完"是事实），采样时刻清掉让下一次 tick 立刻重试 —— 不必等
        // 宿主令牌变化（它可能根本不变）。
        if let Some(reason) = aborted {
            stamp
                .document
                .inventory_incomplete
                .store(true, Ordering::Release);
            // 【交给调度器退避】不再"清采样时刻让下一拍立刻重试" —— 那正是自激的
            // 来源。调度器按 250 ms→2 s 退避，并且保留 `dirty`（失败不代表没有变化）。
            lease.abort();
            let failures = stamp.document.structure.failures();
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.inventory.aborted",
                format_args!(
                    "[ara] the host inventory enumeration was incomplete ({reason}, consecutive={failures}); \
                     the previously published inventory is kept instead of replacing it with a partial one, \
                     and the retry backs off instead of running on the next tick"
                ),
            );
            return;
        }
        // 【分类不在这里做】宿主音频读数是**每拍**由 `publish_host_audio_status` 产出的，
        // 与本函数是否早退无关。此前它在这里算完再写下去，于是"清单内容没变 ⇒ 早退"
        // 把结论一起丢掉 —— 界面于是永远停在等待宿主音频（见 WP-1）。
        //
        // 本函数对那份读数只有一个贡献：把这一轮读到的 folder 深度记下来（它是实例
        // 事实，每轮只读一次，不缓存就得每拍再问一次宿主）。
        *self.host_folder_depth.lock_or_recover() = fx_folder_depth;
        if !allowed() || host.geometry_revision(allowed).ok() != Some(change) {
            return;
        }
        // 采样会改变渲染结果的宿主事实。**两个来源**：
        //  - 原生扩展：方向 / 循环源 / 声道模式（ARA 表达不到，见 `ara::mapping::LOST_FIELDS`）；
        //  - ARA 模型：时间拉伸 / 基于内容的淡化（ARA region 自己就给出）。
        // 与 `project_host_take_facts_locked` 用**同一个** active-take 口径，否则"清单
        // 说倒放、渲染播种说正放"会再次分叉。
        // 【采样成一张 (item id → 事实) 表，再交给 merge】两者必须一起做：原生字段来自
        // 宿主的 take，ARA 字段来自已认领的 region，而它们的**键是同一个**（item 身份）。
        // 分开两次写同一张表就是上一版那两个写者互相刷默认值的成因。
        // 【只采本写者拥有的事实】三个原生字段以外的一律不碰：ARA 那三项由另一条
        // 通路写进同一张表，这里带上它们的默认值就是"用默认值覆盖真值"（见
        // `RenderFacts::merge_native_fields`）。
        let facts: Vec<(String, bool, bool, i32)> = tracks
            .values()
            .flat_map(|track| {
                track.items.iter().map(|item| {
                    let active = item.takes.iter().find(|take| take.active);
                    let geometry = active.map(|take| &take.geometry).unwrap_or(&item.geometry);
                    (
                        item.geometry.item_id.clone(),
                        active.is_some_and(|take| take.reversed),
                        geometry.loop_source,
                        geometry.channel_mode,
                    )
                })
            })
            .collect();
        // ARA 侧的三项走**同一张表的另一组字段**：宿主在 ARA 侧改了时间拉伸 / 内容
        // 淡化，也要进 `RenderFacts`（与原生字段同一条失效通路，不必再依赖某一处记得
        // 手动 bump）。两个合并入口各写各的字段，谁也不覆盖谁。
        let ara_facts: Vec<(String, bool, bool, bool)> = {
            let regions = stamp.document.regions.lock_or_recover();
            let items = stamp.document.region_items_snapshot();
            items
                .iter()
                .filter_map(|(key, item_id)| {
                    let region = regions.get(key)?;
                    Some((
                        item_id.clone(),
                        region.is_timestretch_enabled,
                        region.has_content_based_fade_at_head,
                        region.has_content_based_fade_at_tail,
                    ))
                })
                .collect()
        };
        let Some(_transaction) = stamp.document.host_query_transaction() else {
            return;
        };
        if self.is_closed()
            || !stamp.document.is_alive()
            || stamp.document.revision.load(Ordering::Acquire) != stamp.model
            || stamp.document.scope_revision.load(Ordering::Acquire) != stamp.scope
        {
            return;
        }
        // 【这是"宿主改了、插件立刻重渲染"的唯一通路】任何一项渲染事实变化都推进
        // `render_epoch`，于是 `PreparedVersion`（渲染缓存键）失效、`prepare_job` 不再
        // 早退。此前只有**淡变长度**有这条通路，倒放/声道/循环源都没有 —— 用户报障
        // "倒放后波形更新了、声音没变，编辑一下才对"正是这个缺口。
        //
        // 【为什么只置标志、通知留给文档级入口】发现变化的实例不一定是持有快照的实例
        // （REAPER 按轨道管理 ARA 实例：定时器在编辑实例上，快照在播放实例上）。
        // `invalidate_render_input()` 会推进 epoch 并通知**全部 owner**；此处只在本
        // 事务内记下"变了"，出事务后再调用它。
        // 【收敛范围 = 本写者拥有的完整键集】原生清单的键空间是宿主 item 身份；此外
        // 还要算上"已被 ARA region 认领"的身份（take FX 的清单只含自己那条 take 的
        // item，其余 item 由同一文档上的别的实例枚举）。超集收敛，不会误删别人的键。
        let owned: std::collections::BTreeSet<String> = facts
            .iter()
            .map(|(identity, _, _, _)| identity.clone())
            .chain(
                stamp
                    .document
                    .region_items
                    .lock_or_recover_ranked(crate::sync::LockRank::RegionItems)
                    .values()
                    .cloned(),
            )
            .collect();
        let facts_changed = {
            let mut previous = stamp.document.render_facts.lock_or_recover();
            let native_changed = previous.merge_native_fields(facts, Some(&owned));
            let ara_changed = previous.merge_ara_fields(ara_facts, None);
            native_changed || ara_changed
        };
        // 强制重采但令牌与事实都没变 ⇒ 这一轮什么也没发生：只刷新采样时刻并返回，
        // 不发布清单、不 bump `ui_geometry_revision`、不失效渲染（见上面的 `token_changed`）。
        if !token_changed && !facts_changed {
            *stamp.document.ui_inventory_sampled_at.lock_or_recover() =
                Some(std::time::Instant::now());
            lease.complete();
            return;
        }
        // 【令牌动了 ≠ 内容动了】令牌是**提示**（`GetProjectStateChangeCount` 会为
        // item 选中、视图缩放、光标移动推进），枚举出的清单才是真相。此前只要令牌
        // 变了就发布 + bump 代次 + 推进 `render_epoch` + rearm 渲染 —— REAPER 里点选
        // 任何 item（包括与本插件无关的）都会点亮"渲染中"，空闲工程也被它搅出一轮轮
        // 全量 mixdown（2026-11-22 现场：81 次 mixdown / 7 分钟，枚举内容逐轮相同）。
        // 内容与已发布清单逐字相同时，这一轮只把令牌记下，渲染管线一概不动；真变了
        // （几何、take、名称、facts 任一）才走下面的发布与失效路径。
        // ARA 文档也把宿主 MIDI item 作为一等层：用本轮同一份清单重建 target 表。
        // 放在发布/早退之前，保证即使几何未变、MIDI 内容变了下一轮呈现也能读到。
        stamp
            .document
            .host_midi
            .refresh_from_tracks(tracks.values().cloned().collect(), host.can_write_midi());
        if !facts_changed
            && crate::host::reaper::inventory_content_matches(
                &stamp.document.ui_tracks_snapshot(),
                &tracks,
            )
        {
            *stamp.document.ui_inventory_stamp.lock_or_recover() = Some(token);
            *stamp.document.ui_inventory_sampled_at.lock_or_recover() =
                Some(std::time::Instant::now());
            // 枚举完整地走完了，且结论是"与已发布的完整清单一致" —— 缺席证据继续有效。
            stamp
                .document
                .inventory_incomplete
                .store(false, Ordering::Release);
            lease.complete();
            return;
        }
        stamp
            .document
            .ui_known_tracks
            .lock_or_recover()
            .extend(tracks.values().map(|track| track.id.clone()));
        *stamp
            .document
            .ui_tracks
            .lock_or_recover_ranked(crate::sync::LockRank::UiTracks) = Arc::new(tracks);
        // 【装配输入 B 的代次】装配器用它与 region 表的代次一起判断"这一轮读到的两份
        // 输入，与上一次尝试相比动过吗"。见 `DocumentSession::assembly_consumed`：
        // `unbound` 非空且输入动过 ⇒ 推迟发布、下一个安全点重试（那是"粘贴 / 拖动之后
        // 片段一直没有源"的唯一自愈路径）。
        stamp
            .document
            .ui_tracks_stamp
            .fetch_add(1, Ordering::AcqRel);
        *stamp.document.ui_inventory_stamp.lock_or_recover() = Some(token);
        // 完整采集已完成：记下时刻，让"令牌不动但 take 级事实变了"这条兜底路径
        // 在下一次 `FACTS_REFRESH_INTERVAL` 到期时强制重采（见 `ui_inventory_sampled_at`）。
        *stamp.document.ui_inventory_sampled_at.lock_or_recover() = Some(std::time::Instant::now());
        stamp
            .document
            .ui_geometry_revision
            .fetch_add(1, Ordering::AcqRel);
        // 【为什么不在这里就地重装，而是置位】
        //
        // 装配要写 `clip_ids`，而本函数会被 `host_geometries_locked` → `fade_items_locked` /
        // `clip_for_host_item` 调到（那两处正持有 `clip_ids`，`std::sync::Mutex` 不可重入），
        // 也可能被持有 `transaction` 的路径调到 —— 就地重装实测让两个 bound 用例永久挂起。
        //
        // 但"**不**重装"是错的：清单是装配的两份输入之一，它变了就必须重装。此前这里
        // 依据的是"item 的增删必然伴随 region 的增删 ⇒ 必然模型收口"，而这条在 REAPER 的
        // **复制/粘贴**上不成立：清单先看到新 item，而收口那一轮的清单刷新可能因为宿主
        // 工程正在变化被放弃 —— 于是新 item 永远进不了装配，只能以无源占位出现（没有
        // 波形、没有原始音高线、一直显示"正在等待宿主完成音频分配"），直到下一次重新加载。
        //
        // 现在：这里只置位，重装由 `flush_pending_assembly` 在**不持任何相关锁**的
        // 定时器/收口点完成（见该函数的说明）。
        stamp.document.note_assembly_input_changed();
        // 用户报障时最需要的一行：宿主清单里有多少 item，其中多少被 ARA region 认领。
        // 认领不到的那些只能以无源占位出现（见方案 Task 5.1 / R4）。
        if item_count > 0 {
            let tracks = stamp.document.ui_tracks_snapshot().len();
            // 【只在清单**结论**变化时打一行】它此前是每次枚举一条 INFO（现场 111 行），
            // 而稳态下三个数一动不动。清单真的变了才值得看 —— 那正是"粘贴之后没认领上"
            // 需要被看见的时刻。
            hifishifter_kernel::log_limiter::emit_on_change(
                log::Level::Info,
                "ara.inventory.summary",
                (tracks, item_count, claimed_items),
                || {
                    format!(
                        "[ara] host inventory: {tracks} track(s), {item_count} item(s), {claimed_items} claimed by an assigned region",
                    )
                },
            );
            // 【这一轮枚举的代价】(WP-6) 一次收口的开销正比于"逐 owner 枚举了几次"，
            // 而这在稳态下应该是 0（清单令牌没变）或 1（只有文档领导者枚举）。
            hifishifter_kernel::log_limiter::emit_on_change(
                log::Level::Debug,
                "ara.enumeration",
                (item_count, owners_served),
                || {
                    format!(
                        "[ara] enumeration: round=1 items={item_count} owners_served={owners_served} reused=0",
                    )
                },
            );
            // 【回归读数】认领率掉下来就是"region 与 item 的绑定在收尾时全丢了"的现场
            // 形状（97 条 clip 永远等不到宿主音频）。数字本身不报错，所以必须有一条
            // 明确的告警，否则下一次同类回归又要从"界面不动"开始猜。
            if let Ok(keys) = self.host_assigned_regions(&stamp.document) {
                let assigned = keys.len();
                if assigned > 0 && claimed_items * 10 < assigned * 9 {
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "ara.inventory.claim-ratio",
                        format_args!(
                            "[ara] only {claimed_items} of {assigned} assigned region(s) are bound to a host item; \
                             the rest can only show up as placeholder clips without source audio"
                        ),
                    );
                }
            }
        }
        // 【触发点③：清单 / 几何推进】合入的候选集是 `track_bindings`，而它由真实
        // sequence 边写入 —— "宿主图又长出了一块"的第一个可见信号正是这次清单刷新。
        // 在这里补一次尝试，让"存档先到、图后长成"的窗口按毫秒收敛，而不是等宿主收口。
        if let Err(error) = stamp.document.merge_archive_restore_locked() {
            // 【限流】清单刷新是视图节拍的频率，一次失败会跟着节拍反复出现。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.archive-merge-inventory",
                format_args!("[ara] archive merge on inventory refresh failed: {error}"),
            );
        }
        stamp
            .document
            .inventory_incomplete
            .store(false, Ordering::Release);
        drop(_transaction);
        // 【纯几何变化也必须让渲染失效】`facts_changed` 只覆盖"方向 / 循环源 / 声道
        // 模式"这一批 ARA 表达不到的事实；而**位置与长度**同样会改变听感（片段搬到
        // 别的时间点、裁短一段），却只在 `token_changed` 里体现。旧实现只让后者推进
        // `ui_geometry_revision`（界面），不推进 `render_epoch`（音频）——
        // 于是"移动 item：波形动了、参数线动了、声音没动"。
        //
        // `project_host_item_geometry_locked` 让渲染读到的位置与 GUI 同源，这里让它
        // 有机会被重算。
        if facts_changed {
            // 渲染输入变了 ⇒ 文档级失效：推进 epoch 并通知**全部 owner**。
            // 不持 `transaction` 调用，避免与 `prepare_job` 的事务重入。
            stamp.document.invalidate_render_input();
        } else if token_changed {
            // 【为什么这一支**只**推进代次，不通知 owner】`invalidate_render_input`
            // 会调每个 owner 的 `prepare()`，而 `prepare()` 要投递到会话 actor。
            // 本函数可能正跑在**那条 actor 线程**上（`ensure_loaded` 的清单刷新），
            // 于是"投递并等自己"就是一次必然的自锁 —— 实测整份测试套件挂死在这里。
            stamp.document.note_render_geometry_changed();
            // 【但"等下一次定时器驱动的 prepare"是一句空话】全代码库**没有**任何周期性的
            // `prepare()`：`refresh_host_transport_tick`（20 ms 节拍）只做时钟采样 /
            // 清单枚举 / 装配冲刷，从不调 prepare；播放实例没有视图定时器；音频线程只在
            // `render_wanted`（Capture）与"窗口越界"（窗口渲染）时补排。于是纯几何变化
            // 推进 epoch 之后，`PreparedVersion` 永不匹配、重排也永不被排队 —— 快照停
            // 在旧版本，直到**碰巧**有别的编辑触发收口。真机症状正是它：把一个启用了
            // 循环源的 item 拖长（产生循环节），波形立刻画出循环，音频却要等下一次编辑
            // 或重载才更新。
            //
            // 通知的载体用编辑会话的自动渲染链（`rearm_render` →
            // `apply_workspace_edits_with_progress` → 逐 playback owner 渲染并发布）。
            // 它与"旁通恢复"（`sample_host_bypass` 的 `InvalidateAndRearm`）是同一条
            // 通路，本身就带在途检查、票据复核与重试预算；这里只是置位原子 + `try_send`
            // 一个 Wake，不做任何阻塞等待 —— 在 actor 线程上调用它也是安全的（这正是
            // 旁通恢复路径已有的用法）。
            if let Some(editor) = stamp.document.existing_editor_session() {
                // 【已有一笔渲染排队时不再重复调度】`render_requested` 在途意味着那一轮
                // 渲染的版本复核（票据含 epoch）必然按新代次重算；此刻再 rearm 是重复调度，
                // 而且会在"宿主几何尚未回读"的窗口抢跑一次以旧几何为准的渲染。
                if !editor.render_pending() {
                    editor.rearm_render();
                }
            }
        }
        // 【成功收口】发布完成 ⇒ 清 dirty、清失败计数、允许下一轮合并窗口。
        lease.complete();
    }
    /// ARA-only 后端的渲染事实来源：只登记 ARA region 自己能给出的字段。
    ///
    /// 键用 region key 而非 item GUID —— ARA-only 下没有宿主 item 清单，item GUID 不
    /// 存在；region key 是这一后端里唯一稳定的 region 身份。原生后端另有一套按 item
    /// GUID 的键空间，两者不会同时出现（一个实例的后端在生命周期内固定）。
    pub(super) fn refresh_ara_render_facts(&self, stamp: &HostQueryStamp) {
        // ARA 能给出的渲染事实只有三项（时间拉伸 / 头尾内容淡化）；方向、循环源与
        // 声道模式是**原生扩展专属**（ARA 表达不到，见 `ara::mapping::LOST_FIELDS`）。
        //
        // 【为什么按 item 身份合并而不是整表替换】本文档可能有**两个**实例在写
        // `render_facts`：REAPER 按轨道管理 ARA 实例，持有原生扩展的编辑实例每次清单
        // 刷新都会整表重建（item GUID 键、原生字段是真值），而**没有**原生适配器的
        // 播放实例走本函数。此前这里用 `ara-region-{key}` 键、原生字段硬编码 false
        // 整表替换 —— 两个写者交替 ⇒ 事实在 `loops=1`（真值）与 `loops=0`（默认值）
        // 之间逐轮翻转 ⇒ `invalidate_render_input` 每轮触发 ⇒ `prepare_job` 的版本
        // 闸永远失配 ⇒ 一次光标移动引发一串**全量**重渲染（现场 2026-11-22 02:06:22：
        // 0.6 s 内 4 轮 mixdown，状态栏"渲染中"随之闪现）。合并口径：ARA 字段照实
        // 更新，读不到的原生字段**保留上一轮的值** —— 两个写者从此产出同一张表。
        //
        // 【为什么 ARA-only 宿主仍整表替换】没有原生写者时"上一次的值"无从谈起，
        // region 消失也必须能删行；region 键在那种宿主上是唯一可用身份。
        let region_facts: Vec<(String, bool, bool, bool)> = {
            let regions = stamp.document.regions.lock_or_recover();
            let items = stamp.document.region_items_snapshot();
            let mapped = items
                .iter()
                .filter_map(|(key, item_id)| {
                    let region = regions.get(key)?;
                    Some((
                        item_id.clone(),
                        region.is_timestretch_enabled,
                        region.has_content_based_fade_at_head,
                        region.has_content_based_fade_at_tail,
                    ))
                })
                .collect::<Vec<_>>();
            if !mapped.is_empty() {
                mapped
            } else {
                // ARA-only 宿主（没有原生清单）：region 键是唯一可用身份。
                regions
                    .iter()
                    .map(|(key, region)| {
                        (
                            format!("ara-region-{key}"),
                            region.is_timestretch_enabled,
                            region.has_content_based_fade_at_head,
                            region.has_content_based_fade_at_tail,
                        )
                    })
                    .collect()
            }
        };
        let Some(_transaction) = stamp.document.host_query_transaction() else {
            return;
        };
        if self.is_closed()
            || !stamp.document.is_alive()
            || stamp.document.revision.load(Ordering::Acquire) != stamp.model
            || stamp.document.scope_revision.load(Ordering::Acquire) != stamp.scope
        {
            return;
        }
        // 【两个键空间要分开收敛】有 item 身份时这些键与原生写者**共享**（只 upsert，
        // 删除归原生那方）；只有 `ara-region-*` 时那组键是本写者独占的，按本轮产出
        // 的键集整体收敛 —— 否则 region 消失之后旧事实永远留着，渲染会一直按一条
        // 已经不存在的 region 的配置走。
        let own_keyspace: Option<std::collections::BTreeSet<String>> = region_facts
            .first()
            .filter(|(identity, _, _, _)| identity.starts_with("ara-region-"))
            .map(|_| {
                region_facts
                    .iter()
                    .map(|(identity, _, _, _)| identity.clone())
                    .collect()
            });
        // 【为什么走 merge_ara_fields 而不是 merge】本写者只知道 ARA 那三项；方向 /
        // 循环源 / 声道模式只有原生扩展能给出，必须保留上一轮的真值（见
        // `RenderItemFacts` 的两来源说明）。整条目替换会把它们悄悄刷成默认值。
        let changed = {
            let mut previous = stamp.document.render_facts.lock_or_recover();
            previous.merge_ara_fields(region_facts, own_keyspace.as_ref())
        };
        drop(_transaction);
        if changed {
            stamp.document.invalidate_render_input();
        }
    }
    /// 文档收口了一次：**只记一代次，什么都不做**。
    ///
    /// 【为什么不能在这里就地刷新】本函数由收口方（`end_editing` / 存档回调，都在宿主
    /// 线程上）逐个实例调用。就地刷新就是让**一个实例的 `endEditing` 替全部 105 个实例**
    /// 各做一遍 `resolve_placement` + `geometry_revision` ×2 + `geometry`/`geometries` +
    /// `ui_scope` —— 现场实测每轮 55 ms，52 轮 3.2 秒，全部落在宿主消息泵停摆的窗口里。
    ///
    /// 【为什么 `fetch_max`】代次是单调的；两次收口之间漏掉一次刷新不影响结论，只影响
    /// "晚一拍"。用 `store` 会让一个更旧的值盖掉更新的值（两个线程的写入顺序不保证）。
    pub(crate) fn note_document_generation(&self, generation: u64) {
        self.pending_generation
            .fetch_max(generation, std::sync::atomic::Ordering::AcqRel);
    }

    /// 如果文档收口过而本实例还没刷过，就刷一次自己那一份。
    ///
    /// 【只能在自己的 worker 上调用】它内部做真实宿主调用（见 `refresh_host_geometry`），
    /// 而宿主线程的预算已经写死（§3.6）。调用点只有一个：`prepare_job` 的**第一行**
    /// （在取文档事务之前）—— 那里正是 `hfs-render-prepare` 线程。
    ///
    /// 【为什么先推进 `refreshed_generation` 再刷】刷新本身可能失败（授权中途失效、
    /// 宿主工程正在变）。失败时把代次停在旧值会让同一次收口被无限重试，而重试的代价是
    /// 一次完整几何求解。宁可晚一拍，也不要把失败变成自旋 —— 下一次收口会推进代次。
    pub(crate) fn refresh_if_generation_changed(&self) -> bool {
        let pending = self
            .pending_generation
            .load(std::sync::atomic::Ordering::Acquire);
        if pending == 0
            || pending
                <= self
                    .refreshed_generation
                    .load(std::sync::atomic::Ordering::Acquire)
        {
            return false;
        }
        self.refreshed_generation
            .store(pending, std::sync::atomic::Ordering::Release);
        self.refresh_host_state_for_model();
        true
    }

    /// 元数据单独采集，不让每个隐藏实例重复写工程clock；宿主调用始终不持内部锁。
    pub(crate) fn refresh_host_state_for_model(&self) {
        self.refresh_host_geometry();
        // 【收口就是"用户刚编辑完"】旁通读数必须在这一刻是最新的：否则 `prepare` 会为
        // 一个已经被旁通的实例排队一整次神经合成，而那正是本读数要消除的浪费。
        // 窗口关着时 UI 定时器不跑，这条路径就是唯一的采样点。
        self.sample_host_bypass();
        // 【挂起的装配不能只有视图定时器一个节拍】
        //
        // `flush_pending_assembly` 此前只有一个周期调用点：20 ms 的视图定时器
        // （`refresh_host_transport_inner` 的末尾）。窗口关着时它**完全不跑**，于是
        // "清单变了 ⇒ 置脏 ⇒ 下一个安全点重装"这条链在关窗状态下断了 —— 界面上看不见
        // （窗口关着），但渲染侧同样吃这份装配结果（`workspace_timeline_locked`），
        // 表现为"粘贴出来的片段没声音"。
        //
        // 模型收口是"宿主刚改完"的最强信号，而且它已经在这条路径上做几何刷新与旁通
        // 采样 —— 补一次"把挂起的装配跑掉"不增加任何宿主调用（`flush` 自己会在没有
        // 脏标记时立刻返回）。
        //
        // 【为什么不在这里补一次清单刷新】`remap_and_log` 在**同一条路径**上已经对每个
        // owner 调了 `refresh_ui_inventory`（见那里的注释）；在这里再加一次只会把一次
        // 完整枚举变成两次，而枚举本身有代次门，重复调用并不便宜。
        if let Ok(document) = self.editor_document() {
            document.flush_pending_assembly();
        }
    }
    pub(super) fn refresh_host_geometry(&self) {
        let Ok(stamp) = self.host_query_stamp() else {
            return;
        };
        let host = self.native_host();
        // 【为什么没有原生扩展就直接返回】本函数采集的是**宿主 item 几何**，而
        // `document.region_items` 的唯一写者就在它里面。没有原生扩展时
        // `host_geometry()` / `host_geometries()` 的第一行就
        // `Err("host extension unavailable")` —— 什么都写不成。此前这里依赖
        // `before.is_some()`（`before` 来自原生宿主，缺席时为 `None`）让早退**永不成立**，
        // 于是每个 UI tick 都完整走一遍这条注定失败的路径。早返回等价而省事。
        if host.is_none() {
            return;
        }
        let authorized = || self.host_query_authorized(&stamp);
        // 【为什么几何刷新要重新求值位置】这一轮绑定的候选集、写回目标与旁通读的链
        // 全部取决于"我挂在哪条链上"。位置在每次绑定后重算是**必须**的（宿主复用同一
        // 个处理器实例重开工程时也可能换位置），而这里是全部刷新路径的共同入口。
        if let Some(host) = host.as_ref() {
            let ranges = Self::assigned_region_ranges(&stamp.document, &stamp.keys);
            host.resolve_placement(&ranges, &authorized);
        }
        let before = host
            .as_ref()
            .and_then(|host| host.geometry_revision(authorized).ok());
        if !authorized() {
            return;
        }
        let unchanged = before.is_some()
            && self
                .host_geometry
                .lock_or_recover()
                .as_ref()
                .is_some_and(|cached| {
                    cached.model == stamp.model
                        && cached.scope == stamp.scope
                        && cached.change == before
                        && cached.value.is_ok()
                });
        if unchanged {
            let after = host
                .as_ref()
                .and_then(|host| host.geometry_revision(authorized).ok());
            if before == after && authorized() {
                return;
            }
        }
        if !authorized() {
            return;
        }
        // 唯一 region 时走强身份路径（宿主直接 parent take）；多 region（folder 轨上
        // 的 FX）结构上不可能有直接 parent，只能逐 region 按几何唯一匹配。
        let mut geometry = if stamp.keys.len() == 1 {
            self.host_geometry().map(|bound| vec![bound])
        } else {
            self.host_geometries()
        };
        let after = host
            .as_ref()
            .and_then(|host| host.geometry_revision(authorized).ok());
        if geometry.is_ok() && (before.is_none() || before != after) {
            geometry = Err("host project changed during cached geometry refresh".into());
        }
        // 退避档位按**求解结果**更新（见 `enumeration_interval`）。放在缓存事务之前：
        // 它只读结果与代次，不碰文档锁。`after` 是本次尝试结束时的宿主几何代次，
        // 用它判断"宿主工程真的变了"。
        self.note_geometry_outcome(&geometry, after);
        // 【只记成功的那一次】失败（授权中途失效、宿主工程正在变）连结论都不成立 ——
        // 把它记成"求解了、0 条"会让加载窗口里的正常抖动被说成一次几何失配。
        if let Ok(ref solved) = geometry {
            stamp
                .document
                .note_binding_solve(stamp.keys.len(), solved.len());
        }
        let Some(_transaction) = stamp.document.host_query_transaction() else {
            return;
        };
        let mut prepare_fades = false;
        if !self.is_closed()
            && stamp.document.is_alive()
            && stamp.document.revision.load(Ordering::Acquire) == stamp.model
            && stamp.document.scope_revision.load(Ordering::Acquire) == stamp.scope
        {
            let mut cached = self.host_geometry.lock_or_recover();
            // 【这是"文档级变化"还是"本实例看到的变化"】模型 / 作用域变化是文档级事实
            // （53 个实例会同时看到它），其余（位置、褪变、take 级事实）只由真正观察到
            // 变化的那个实例报告。两类走不同的代次入口，见 `note_document_geometry_changed`。
            let document_level = cached
                .as_ref()
                .is_none_or(|old| old.model != stamp.model || old.scope != stamp.scope);
            let changed = cached.as_ref().is_none_or(|old| {
                old.model != stamp.model || old.scope != stamp.scope || old.value != geometry
            });
            let delegated = stamp.keys.iter().any(|key| {
                stamp
                    .document
                    .regions
                    .lock_or_recover()
                    .get(key)
                    .is_some_and(|region| {
                        region.has_content_based_fade_at_head
                            || region.has_content_based_fade_at_tail
                    })
            });
            if delegated && changed && geometry.is_ok() {
                // 比较**整组**的淡变输入：此前只比四个 fade **长度**，于是改形状 /
                // 曲率 / S 都不推进 `render_epoch` —— 委托端（插件自己渲这条淡变）
                // 改了曲线而声音不变。形状与两根轴同样进指纹。
                let fade_inputs = |value: &[crate::host::geometry::BoundHostGeometry]| {
                    value
                        .iter()
                        .flat_map(|entry| {
                            let g = &entry.geometry;
                            [
                                g.fade_in_sec,
                                g.fade_out_sec,
                                g.auto_fade_in_sec,
                                g.auto_fade_out_sec,
                                g.fade_in_shape,
                                g.fade_out_shape,
                                g.fade_in_dir,
                                g.fade_out_dir,
                                g.fade_in_dir_new,
                                g.fade_out_dir_new,
                                g.fade_in_dir2_new,
                                g.fade_out_dir2_new,
                            ]
                        })
                        .collect::<Vec<_>>()
                };
                prepare_fades = cached
                    .as_ref()
                    .and_then(|old| old.value.as_ref().ok())
                    .is_none_or(|old| fade_inputs(old) != fade_inputs(geometry.as_ref().unwrap()));
                // `prepare_fades` 只记"渲染输入变了"；`render_epoch` 的推进与对全部
                // owner 的通知统一由下面的 `invalidate_render_input()` 完成。
            }
            // 门控是**实例级**的：单 region 时等同于该 item 的 mute（与既有语义一致）；
            // 多 region 时只有全部绑定 item 都静音才静音整组 —— 一个子轨静音不该让
            // 整组哑掉。逐 item 的独立门控需要渲染路径支持，见方案 Task 5.2 的已知边界。
            // 【为什么不给这个读数去抖】"静音 ⇒ 不出声"是一条**基本契约**，
            // 每一次迟滞都会让用户多听一段本该静音的内容。take 切换瞬间的误读是
            // 宿主侧异常，用状态去掩盖它会把"多响了"换成"该静音时还在响"——
            // 后者更难定位。宁可忠实地按宿主读数门控。
            self.host_item_muted.store(
                geometry
                    .as_ref()
                    .is_ok_and(|bound| !bound.is_empty() && bound.iter().all(|e| e.geometry.muted)),
                Ordering::Release,
            );
            if let Ok(bound) = &geometry {
                // 【为什么按**存活 region 集合**回收，而不是按本轮 `bound`】`bound`
                // 是**本实例**分配到的子集：同一文档上的编辑实例与播放实例各有自己
                // 的分配，用其中一个子集做 retain 会把另一个实例的边整批删掉。
                // `regions` 是文档级权威（`destroy_playback_region` 已按 key 删除），
                // 按它回收既清掉陈旧边，又不会误伤兄弟实例。
                let live: std::collections::BTreeSet<u64> = stamp
                    .document
                    .regions
                    .lock_or_recover()
                    .keys()
                    .copied()
                    .collect();
                let mut items_guard = stamp
                    .document
                    .region_items
                    .lock_or_recover_ranked(crate::sync::LockRank::RegionItems);
                let items = Arc::make_mut(&mut *items_guard);
                items.retain(|key, _| live.contains(key));
                // 【T22：授权记录在这里也有一个写者】此前 `authorized_takes` /
                // `authorized_sources` 只有一个写者（`remap_and_log`），而它要求
                // `region_items` 与 `ui_tracks` **在同一刻都就绪**。重开工程时这个条件
                // 常常不成立（几何缓存被 `clear_renderers` 的 revision 推进作废、
                // `assignments` 还没重发），于是那张表被写成空的 —— 而清单侧把"没有记录"
                // 当成"未授权"，一次性剥掉全部 clip 的源。
                //
                // 【为什么用 `or_insert` 而不是覆盖】这张表的语义是"ARA **授权那一刻**的
                // active take"。每轮清单都覆盖的话，用户在 REAPER 里切换 active take
                // 会被静默接受（GUID 永远相等），`take_switched` 这条真因就再也报不出来。
                // 只在**缺席**时补记 —— 那正是"这一刻才第一次观察到它"的语义。
                //
                // 【锁序】`region_items` → `authorized_takes` → `authorized_sources`，
                // 与 `document.rs` 声明的层级一致。
                let mut takes = stamp.document.authorized_takes.lock_or_recover();
                let mut sources = stamp.document.authorized_sources.lock_or_recover();
                for entry in bound {
                    let key = entry.region_key;
                    let item = entry.geometry.item_id.clone();
                    takes
                        .entry(key)
                        .or_insert_with(|| entry.geometry.take_id.clone());
                    if let Some(name) = entry.geometry.source_file_name.clone() {
                        sources.entry(key).or_insert(name);
                    }
                    items.insert(key, item);
                }
            }
            *cached = Some(CachedHostGeometry {
                model: stamp.model,
                scope: stamp.scope,
                change: after,
                value: geometry,
            });
            drop(cached);
            if changed {
                if document_level {
                    // 【代次分域】文档级代次只由文档级事实推进，且同一代模型只推一次：
                    // 53 个实例各报一遍不该变成 53 次整份重装（见 ui_geometry_model）。
                    stamp.document.note_document_geometry_changed(stamp.model);
                } else {
                    stamp.document.note_instance_geometry_changed();
                }
            }
        }
        drop(_transaction);
        if prepare_fades {
            stamp.document.invalidate_render_input();
        }
    }
}

/// 一次宿主采样是否被允许（**纯判据**，不碰宿主、不取锁）。
///
/// `document` = 采样开始时那枚盖戳 (revision, scope)；`now` = 此刻的 (alive, revision, scope)。
///
/// 【为什么要抽成纯函数】上一轮的回归正是这一句写错了（只要有文档就恒拒），而它藏在
/// `host.sample(|| …)` 的闭包里 —— 任何需要真宿主的用例都很难覆盖到。纯函数让
/// "有文档时必须允许"变成一条当场可钉的断言。
fn sample_allowed(document: Option<(u64, u64)>, now: Option<(bool, u64, u64)>) -> bool {
    match (document, now) {
        (None, _) => true,
        (Some((revision, scope)), Some((alive, now_revision, now_scope))) => {
            alive && revision == now_revision && scope == now_scope
        }
        (Some(_), None) => false,
    }
}

#[cfg(test)]
mod transport_gate_tests {
    use super::sample_allowed;

    /// **不变量：有文档时采样必须被允许。**
    ///
    /// 【为什么钉死】`cafdc1d3` 把授权闭包写成了"没有文档才允许"，于是 ARA 形态下
    /// （一定**有**文档）一次宿主采样都不会发生 —— 播放光标因此彻底停摆，而日志里
    /// 一个字都没有。这条断言在旧实现上会直接失败。
    #[test]
    fn a_document_makes_the_host_sample_authorized() {
        assert!(sample_allowed(Some((7, 3)), Some((true, 7, 3))));
    }

    /// 采样期间宿主改了模型或范围 ⇒ 这一次读数不再可信。
    #[test]
    fn a_gate_that_moved_during_the_sample_is_refused() {
        assert!(!sample_allowed(Some((7, 3)), Some((true, 8, 3))));
        assert!(!sample_allowed(Some((7, 3)), Some((true, 7, 4))));
        assert!(!sample_allowed(Some((7, 3)), Some((false, 7, 3))));
    }

    /// 没有文档（Capture / 未绑定）时仍然允许：那是唯一还能读到宿主位置的形态。
    #[test]
    fn a_sample_without_a_document_is_allowed() {
        assert!(sample_allowed(None, None));
    }
}

#[cfg(test)]
mod host_identity_tests {
    use super::*;

    /// 宿主自报身份只记第一次，空名字不算一次自报。
    ///
    /// 【为什么钉这一条】CLAP 的 `clap_host_t.name` 由宿主进程写入：包装器会先给一个
    /// 空串或 `unknown`，真正的名字更晚才到。若把空串也记成"已经自报过"，后面那次
    /// 带着真名的调用就被丢掉，诊断包里永远只有一个空名字。
    #[test]
    fn the_host_self_report_is_recorded_once_and_ignores_empty_names() {
        let owner = ExtensionOwner::default();
        assert_eq!(owner.host_self_report(), None);
        owner.note_host_self_report(Some("   "), Some("7.0"));
        assert_eq!(owner.host_self_report(), None, "空名字不算一次自报");
        owner.note_host_self_report(Some(" REAPER "), Some(" 7.0 "));
        owner.note_host_self_report(Some("Other"), Some("9"));
        assert_eq!(
            owner.host_self_report(),
            Some(("REAPER".to_owned(), "7.0".to_owned())),
            "第一次自报生效，后续不覆盖"
        );
    }

    /// 自报的名字必须能走到 `host_app_name`：CLAP 没有原生适配器，这是它唯一的来源。
    #[test]
    fn a_self_reported_name_reaches_the_host_app_name() {
        let owner = ExtensionOwner::default();
        owner.note_host_self_report(Some("Cubase"), Some("13.0"));
        // 进程级探针是进程全局状态（同进程里别的用例可能已经写过），所以只在它确实
        // 没有读数时断言最终结果 —— 这里要钉的是"自报不会被丢掉"，不是探针的优先级。
        if crate::host_identity::host_application_name().is_none() {
            assert_eq!(owner.host_app_name().as_deref(), Some("Cubase"));
            assert_eq!(owner.host_app_version().as_deref(), Some("13.0"));
        }
    }
}

#[cfg(test)]
mod host_geometry_cache_tests {
    use super::*;

    /// **回归：写回宿主之后必须丢掉几何缓存，并推进呈现代次。**
    ///
    /// 【为什么这是"淡化没生效 / 自动交叉淡化没执行"的根因之一】`refresh_host_geometry`
    /// 的早退判据是"缓存令牌没变 + 宿主 `GetProjectStateChangeCount` 没动"。而 fade
    /// 长度、方向位这类 **item 级** 读数不推进项目 change count —— 写回之后那次刷新于是
    /// 命中早退，完成门（`HostEditReceipt`）读回的仍是**写前**那份几何，一直等到重试
    /// 预算耗尽，报出 "clip was edited in the host but its ARA geometry has not caught up"。
    ///
    /// 这条用例钉两件事：① 写回收尾真的把缓存清空了；② 它同时推进呈现代次，
    /// 于是界面会重新投影（而不是等下一次偶发几何变化）。
    #[test]
    fn a_host_write_drops_the_geometry_cache_and_advances_the_presentation() {
        let (model, owner, _id) = crate::editor::session::tests::fixture();
        let document = model.session();
        let host = crate::host::reaper::MockHost::new();
        host.enable_writer();
        host.clear_markers();
        host.set_value("D_POSITION", 0.);
        host.set_value("D_LENGTH", 4. / 44100.);
        host.set_value("D_PLAYRATE", 1.);
        unsafe {
            owner.bind_host_adapter(host.context());
        }
        owner.refresh_host_transport();
        assert!(
            owner.host_geometry.lock_or_recover().is_some(),
            "夹具前提：一次成功的几何刷新必须留下一份缓存，否则这条用例证明不了“清掉了”"
        );
        let before = document.presentation_revision.load(Ordering::Acquire);
        ExtensionOwner::note_host_write_completed(&document);
        assert!(
            owner.host_geometry.lock_or_recover().is_none(),
            "写回后必须丢掉几何缓存：否则完成门读回的是写前那份几何"
        );
        assert!(
            document.presentation_revision.load(Ordering::Acquire) > before,
            "写回后必须推进呈现代次：否则界面不会重新投影新的 fade/几何"
        );
        document.close();
    }
}
