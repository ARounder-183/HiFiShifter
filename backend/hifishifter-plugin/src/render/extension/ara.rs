//! ARA 文档绑定、region 分配与离线准备。
use super::*;
use crate::sync::DOCUMENT_TRANSACTION;

/// 实例 **writer 身份**的发号器（诊断 / 日志读数，不参与任何行为判定 —— 旁通表决
/// 看的是输入读数，不是身份）。
///
/// 【为什么是模块级而不是函数内 static】此前 ARA 绑定（`bind_to_document`）与
/// Capture 激活（`arm_capture_rendering`）各养了一个计数器 —— 两种形态共存的会话里，
/// 第一个 ARA 实例与第一个 Capture 实例都是 1，旁通表决表、`[ara] writer N …` 日志
/// 与诊断包把两个实例混成同一个身份。
///
/// 【为什么只在 0 时发号】`writer_id` 的语义是"实例身份"，不是"绑定序号"：
/// `arm_capture_rendering` 虽自称幂等，宿主在总线 / 采样率重配时确实会重调
/// `setupProcessing` —— 每次都发新号会让实例身份中途改变，诊断读数前后对不上。
/// 已有身份（非 0）的实例保持不变；发号过程中真正的竞态由 CAS 兜底（输掉的候选
/// 号作废，序列出现空洞 —— 身份互异才是目的，连续并不重要）。
static NEXT_WRITER_ID: AtomicU64 = AtomicU64::new(1);

/// 一次离线准备尝试的结论。
///
/// 【为什么要有第三态而不是 `bool`】"没准备好"与"准备好了"之间的区别对现场毫无
/// 意义 —— 用户看到的是"导出静音"。带上**是哪一段**没准备好（捕获会话/曲线，还是
/// 渲染快照），下一次报障就不必再猜是曲线没加载还是快照没发布。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OfflineReadiness {
    Ready,
    /// 还没准备好，附带未就绪的那一段（只用于日志/错误文本）。
    NotReady(&'static str),
}

impl OfflineReadiness {
    pub(crate) fn is_ready(self) -> bool {
        matches!(self, Self::Ready)
    }

    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::NotReady(reason) => reason,
        }
    }
}

/// 合并闸的**所有权票据**：谁把它交给作业，谁就不再持有"在途"声明；作业被丢弃
/// （邮箱只保留最新一条待办）时票据随闭包一起 drop，闸同样被还回去。
///
/// 【为什么票据必须被**移进闭包**】`PreparationQueue` 只保留最新一条待办：后一个
/// `request` 会**直接丢弃**前一条待办，而那条闭包里的代码一行都不会执行。任何"在
/// 闭包里才建立"的守卫于是永远建立不了，而一个在**外面**建立、只由作业结束负责归还
/// 的闸就会永久卡在"在途" —— 本实例此后再也不重算，且完全安静。
struct FlightTicket(Arc<ExtensionOwner>);

impl Drop for FlightTicket {
    fn drop(&mut self) {
        self.0.prepare_inflight.store(false, Ordering::Release);
    }
}
/// 让一个实例只刷新**它自己**的宿主几何，并**登记**一次清单收口（绝不自己枚举）。
///
/// 【为什么必须收窄成「自己」】这一对动作曾经是**一整次宿主工程枚举**（folder 树 +
/// 每条后代轨道的 item × take）。让每一个实例的绑定/分配回调去遍历全部 owner，等于把这个
/// 代价乘以实例数：第 k 个实例绑定时要枚举 k 次，插入 52 个实例总计约 1 352 次完整枚举，
/// 而它们全部跑在宿主同步进入的 `bindDocumentToExtension` 栈上（实测插入阻塞 5.67 s）。
///
/// 【为什么几何仍然是**同步**的】它是**本实例写回指向**的依据：它的 take FX 位置、
/// `parent(2)` 指向哪条 take、清单里哪条 item 属于它 —— 这些必须在绑定/分配变化后的
/// 第一拍就正确，否则用户拖一下 FX 就会写到别人的 take 上。代价是**本实例自己的**
/// region 数（REAPER 下一个 playback region 一个实例 ⇒ 通常是 1），与文档规模无关，
/// 因此它满足 I-R1-1（per-instance 回调的宿主调用次数与文档规模无关）。
///
/// 【为什么清单只是**登记**】清单枚举是唯一一处 `O(实例 × item)` 的工作，而它在一次
/// 结构性改动里会被调用上百次（现场 5 秒 105 次）。登记只写两个原子量，收口由文档闸
/// 在宿主安静下来之后做一次 —— 见 [`crate::render::document::StructureGate`]。
fn owner_refresh_self(owner: &ExtensionOwner) {
    owner.refresh_host_geometry();
    owner.mark_inventory_dirty();
}

/// 给本实例发一个一次性 writer 身份（详见 [`NEXT_WRITER_ID`]）。
fn assign_writer_id(owner: &ExtensionOwner) {
    if owner.writer_id.load(Ordering::Acquire) != 0 {
        return;
    }
    let candidate = NEXT_WRITER_ID.fetch_add(1, Ordering::Relaxed);
    let _ = owner
        .writer_id
        .compare_exchange(0, candidate, Ordering::Release, Ordering::Relaxed);
}

impl ExtensionOwner {
    /// 把租约关联到真实文档；关闭文档时由其同步撤销。
    pub fn bind_to_document(
        self: &Arc<Self>,
        document: Arc<super::document::DocumentSession>,
        generation: ApiGeneration,
        known: ExtensionRoles,
        assigned: ExtensionRoles,
        companion: Option<ara2_bridge::companion::CompanionControllerBinding<'static>>,
    ) -> Result<*const ara2_bridge::sys::ARAPlugInExtensionInstance, AraError> {
        self.startup
            .mark(crate::startup::Stage::AraBind, document.id);
        let _startup_span = crate::startup::Span::new("ara.bind", document.id, 0);
        let mut current = self.binding.lock().unwrap_or_else(|p| p.into_inner());
        if current.is_some() {
            // 已绑定再绑定：只有"同一份仍然活着的文档"才是重复绑定。
            //
            // 【为什么不变量从"一个实例只绑一个文档"改成"同一时刻只服务一份活文档"】
            // 宿主顺序不可控：REAPER 可能在旧文档还没关闭时就为新工程发出 bind。
            // 此时 `closed` 仍是 false，若一律拒绝，新文档永远拿不到 renderer
            // （用户报的"重开只显示等待宿主音频，删掉插件再加就好"）。
            //
            // 【为什么不清 `bound_once`】它是历史事实："这个实例绑定过 ARA"。清了它
            // 会让 "document closed" 静默退化成 `ARA_NOT_BOUND`，那是在陈述一件
            // 没发生过的事。
            let same_live_document = self.bound_document_id.load(Ordering::Acquire) == document.id
                && !self.closed.load(Ordering::Acquire);
            if same_live_document {
                return Err(AraError::InvalidState("extension already bound"));
            }
            let previous_document = self
                .document
                .lock_or_recover()
                .as_ref()
                .and_then(std::sync::Weak::upgrade);
            let previous_id = previous_document.as_ref().map(|document| document.id);
            if let Some(previous) = previous_document {
                // 旧文档可能仍活着：只摘掉本实例的租约，不关闭整份文档。
                previous.detach_owner(self);
                previous.report_playback_ownership();
            }
            // 【限流】本文件里所有 WARN 都走限流入口：它们要么逐实例、要么逐 owner，
            // 而"逐实例"在 53 个实例的工程里就是 53 条。限流不损失信息 —— 被压掉的
            // 那几条会以"抑制了多少条"出现在下一行里，重复本身就是一条结论。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.writer-moved",
                format_args!(
                    "[ara] writer {} moves from document {:?} to {} (previous document {}); \
                     retiring the old extension binding",
                    self.writer_id(),
                    previous_id,
                    document.id,
                    if self.closed.load(Ordering::Acquire) {
                        "already closed"
                    } else {
                        "still alive"
                    }
                ),
            );
            self.stop_editor_for_document();
            // 旧扩展实例不能立刻 drop：宿主可能还有最后一次合法回调。
            if let Some(old) = current.take() {
                self.retired.lock_or_recover().push(old);
            }
            self.prepare_rebind_from_previous_document();
            // 【清空也是写】assignment 的每一个写点都要推进实例版本，否则
            // "授权判据只看版本"这条不变量会出现一个静默缺口（见字段说明）。
            self.assignment_revision.fetch_add(1, Ordering::AcqRel);
            self.assignments.lock_or_recover().clear();
            self.sequences.lock_or_recover().clear();
            self.document.lock_or_recover().take();
            self.rebind_generation.fetch_add(1, Ordering::Relaxed);
            // 【放置位置是"这次绑定"的事实】同一个处理器实例被复用到另一份文档时，
            // 宿主也可能把它从轨道 FX 挪到某条 take 上（用户拖 FX 就会）。留着上一次的
            // 结论，下一次旁通采样会去读**另一条链**。
            if let Some(host) = self.native_host() {
                host.forget_placement();
            }
            self.closed.store(false, Ordering::Release);
        }
        let owner = Arc::downgrade(self);
        let document_id = document.id;
        let observer = Arc::new(
            move |role: ExtensionRoles, keys: &[usize], sequences: &[usize]| {
                if let Some(owner) = owner.upgrade() {
                    let document = owner
                        .document
                        .lock_or_recover()
                        .as_ref()
                        .and_then(std::sync::Weak::upgrade);
                    let Some(document) = document else {
                        return;
                    };
                    // assignment写入、撤销和最终发布必须共用此短事务，消除check→publish竞态。
                    let _transaction = document.transaction.lock_or_recover_named(
                        DOCUMENT_TRANSACTION,
                        crate::sync::LockRank::Transaction,
                    );
                    let keys = keys.iter().map(|key| *key as RegionKey).collect::<Vec<_>>();
                    // 【为什么逐条过滤而不是整批作废】`resolve` 是整批语义：一条坏 key
                    // （跨文档/已销毁）就让**整批**返回 `Err`。而宿主会把当前分配整体重发，
                    // 分割后它常把已销毁父段的 key 也带进来 —— 整批作废会连**新 region**
                    // 一起丢掉，表现就是"分割后既不出声也不显示"，且没有任何提示。
                    // 只剔除坏的那条：其余（包括新 region）照常。
                    let (next_keys, dropped): (Vec<RegionKey>, usize) = {
                        let owners = region_owners().lock().unwrap_or_else(|p| p.into_inner());
                        let mut kept = Vec::with_capacity(keys.len());
                        let mut dropped = 0_usize;
                        for key in keys.iter().copied() {
                            if owners.owner_of(key) == Some(document_id) {
                                kept.push(key);
                            } else {
                                dropped += 1;
                            }
                        }
                        (kept, dropped)
                    };
                    let valid = dropped == 0;
                    let count = next_keys.len();
                    let next_sequences =
                        sequences.iter().map(|key| *key as u64).collect::<Vec<_>>();
                    let changed = owner.assignments.lock_or_recover().get(&role.bits())
                        != Some(&next_keys)
                        || owner.sequences.lock_or_recover().get(&role.bits())
                            != Some(&next_sequences);
                    if changed {
                        // 【两条版本各归其位】`scope_revision` 是**文档级**事实（这份文档上
                        // 的分配变过），服务工作区 / 几何 / 清单这些**并集语义**的读者；
                        // `assignment_revision` 是**本实例**事实，服务本实例的授权判据与
                        // 渲染缓存键。把后者塞进前者曾经的用途里，就是 52 个实例互相撤销
                        // 授权、互相重渲的那条正反馈（见该字段的说明）。
                        document.scope_revision.fetch_add(1, Ordering::AcqRel);
                        owner.assignment_revision.fetch_add(1, Ordering::AcqRel);
                    }
                    owner
                        .assignments
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert(role.bits(), next_keys);
                    owner.sequences.lock_or_recover().insert(
                        role.bits(),
                        sequences.iter().map(|key| *key as u64).collect(),
                    );
                    if valid {
                        // 【为什么降级 + 限流】宿主在一次编辑里会把同一份分配重发很多遍
                        // （实测 1 ms 内三次）；现场 136 秒 1 090 行。它是心跳，不是事件 ——
                        // 「分配变了」这件事由下面的 `changed` 分支负责失效与通知。
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Debug,
                            "ara.assignment",
                            format_args!(
                                "[ara] renderer assignment role={} regions={count}",
                                role.bits()
                            ),
                        );
                    } else {
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Warn,
                            "ara.assignment-dropped",
                            format_args!(
                                "[ara] renderer assignment role={} kept {count} region(s) and \
                                 dropped {dropped} unknown or cross-document key(s)",
                                role.bits()
                            ),
                        );
                    }
                    // 【只有"分配真的变了"才作废】宿主会在一次编辑里把**同一份**分配重发很多遍
                    // （begin_editing 之后、endEditing 收口之前，实测 1 ms 内三次）。而下面这两句的
                    // 代价是"整条轨静音 + 一次完整重渲"：此前这里无条件 clear()，于是每一次重发
                    // 都把可听快照撤成空指针 ⇒ copy_block_at 逐样本写零 —— 用户听到的正是
                    // "每隔一小会儿一次静音断点，又恢复正常"，随后还要再跑一次整条人声的神经合成。
                    // 分配没变 ⇒ 这一轮的渲染输入也没变 ⇒ 什么都不该作废。
                    if changed {
                        owner.cancel_preparation();
                        // 【为什么是 invalidate_generation 而不是 clear】与
                        // DocumentSession::clear_renderers 同一条结论：clear 之后 copy_block_at
                        // 逐样本返回 0.0，而 bound 实例固定 layered == false，没有兜底 —— 那一整段
                        // 就是纯静音。分配变化只该让"这份快照是不是当前内容"失效，不该让它停止可听；
                        // 真正该清空的是"这个实例从此不再渲染"（stop_editor / close）。
                        owner
                            .snapshots
                            .iter()
                            .for_each(|snapshot| snapshot.invalidate_generation());
                    }
                    let owners = document.renderer_owners();
                    // 【逐 owner 的循环里不许直接打 WARN】这里的 `owners` 是**全部**
                    // 实例（REAPER 下一个 region 一个，实测 53 个），而这次分配回调
                    // 每次编辑都会来 —— 一个"实例状态解析不了"的系统性问题会瞬间
                    // 打出几十条。限流之后它仍然一眼可见，还带着抑制计数。
                    for renderer in &owners {
                        if let Err(error) = renderer.merge_pending_restore(&document) {
                            hifishifter_kernel::log_limiter::emit_limited_key(
                                log::Level::Warn,
                                "ara.instance-state-unresolved",
                                format_args!("[ara] instance state unresolved: {error}"),
                            );
                        }
                    }
                    // 某轨首次获得分配可能恢复其state并推进共享revision；其它轨也需要最新任务。
                    drop(_transaction);
                    // 分配变化是角色集合可能改变的第二个时刻：宿主可能在这一步才把
                    // playback 角色交给某个实例。报一次读数，便于从日志判断
                    // "到底有没有实例在渲染"。
                    document.report_playback_ownership();
                    // 【只做自己的那三件事】旧实现让**每一个**实例的分配回调去遍历
                    // 全部 owner 做「刷几何 + 刷清单 + prepare」：第 k 个实例绑定时要
                    // 枚举 k 次宿主工程，插入 52 个实例总计约 1 352 次完整枚举，全部
                    // 跑在宿主的 `bindDocumentToExtension` 栈上（实测插入阻塞 5.67 s）。
                    // 现在：自己的几何/清单立刻刷新（它关乎本实例的写回指向），其余
                    // 交给 20 ms 的视图定时器 —— 那条路径本来就有节流与令牌闸。
                    owner_refresh_self(&owner);
                    document.notify_render_input_changed(RenderDirtyReason::Assignment);
                }
            },
        );
        // 【为什么 `EDITOR_VIEW` 必须在 `supported` 里】ARA SDK 对
        // `ARAPlugInExtensionInstance` 的契约是**双向**的：
        //
        //   "Plug-ins **must provide all interfaces that have been requested by the host
        //    through the role assignment**, and suppress interfaces explicitly excluded by
        //    the roles — e.g. if the host did not assign kARAEditorRendererRole even it was
        //    known, editorRendererInterface will be NULL."
        //
        // 此前这里只声明 playback + editor，于是 `enabled = supported & (!known | assigned)`
        // **永远不可能**包含 view ⇒ `editorViewInterface` 恒为 NULL。而 Cubase 实测分配的
        // 正是 `[editor,view]`：它按契约拿 `editorViewInterface` 来通知选区与隐藏
        // （"Selection and hiding of host entities is communicated to editor view plug-ins"），
        // 那正好发生在**打开编辑器**的那一刻 —— 实测崩点就在
        // `IEditController::createView` 之后 7ms，`araservice.dll` 内读空指针。
        //
        // 库那边早就实现好了（`ARAEditorViewInterface` 的 notifySelection /
        // notifyHideRegionSequences），缺的只是我们这一句声明。
        let supported = ExtensionRoles::PLAYBACK_RENDERER
            | ExtensionRoles::EDITOR_RENDERER
            | ExtensionRoles::EDITOR_VIEW;
        let enabled = ExtensionRoles::resolve(known, assigned, supported)?;
        let owned = ExtensionBinding::new_with_renderer_observer(
            generation, known, assigned, supported, observer,
        )?;
        let raw = owned.0.as_raw();
        document.attach(self, owned.1, companion)?;
        *self.document.lock_or_recover() = Some(Arc::downgrade(&document));
        let weak = Arc::downgrade(self);
        // 只登记weak供宿主回调排队；后台计算不形成owner自循环。
        *self.prepare_owner.lock_or_recover() = Some(weak);
        let _ = self.clock.set(document.clock.clone());
        assign_writer_id(self);
        *current = Some(owned.0);
        self.bound_document_id.store(document.id, Ordering::Release);
        // 【T-B0-1】账本里的 `bound` 此前没有任何写者，于是它恒为 false —— 读数在说谎。
        if let Some(ledger) = document.graph_ledger() {
            ledger.note_bound();
        }
        // 绑定成功即置"曾经绑定过"。此后 `editor_document()` 的措辞走 DOCUMENT_CLOSED
        // 而不是 ARA_NOT_BOUND —— 两者对用户的含义完全不同（见该访问器的说明）。
        self.bound_once.store(true, Ordering::Release);
        // 形态也随之确定：这个实例永远走 ARA 通路（`mode()` 先看 `bound_once`，
        // 这里再写原子是为了让不查 `bound_once` 的读者也拿到一致读数）。
        self.note_ara_bound();
        self.roles.store(enabled.bits(), Ordering::Release);
        self.role.store(
            if enabled.contains(ExtensionRoles::PLAYBACK_RENDERER) {
                1
            } else {
                2
            },
            Ordering::Release,
        );
        drop(current);
        // 【为什么放在最后】这份读数要看到**全部**实例，包括本实例刚写进去的
        // `writer_id`。角色集合只有两个时刻会变：绑定（这里）与分配变化
        // （见 `new_with_renderer_observer` 的观察器），两处都要报。
        document.report_playback_ownership();
        // 【新文档必须从一次完整枚举开始】`ui_tracks` / `region_items` 是文档级
        // 缓存，重绑后是一份空表；只靠 20ms 定时器要等到节流窗口过期才会填。
        // 这里同步采一次，界面在绑定成功的当帧就能看到 item 与授权媒体。
        // 【同上：只做自己的】见分配观察器里那段说明 —— 逐实例扇出是 O(N²) 次宿主
        // 枚举，而它们全在宿主同步进入的绑定栈上。
        owner_refresh_self(self);
        document.notify_render_input_changed(RenderDirtyReason::Assignment);
        // 【触发点②：实例绑定】重开工程时"先给存档、再交付模型"，而存档到达那一刻
        // 还没有任何 owner —— 于是合并的唯一入口（`prepare_renderers`）要等宿主收口。
        // 绑定是**图已经长出来**的第一个确定时刻，在这里补一次尝试。
        if let Err(error) = document.merge_archive_restore() {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.archive-merge-binding",
                format_args!("[ara] archive merge after binding failed: {error}"),
            );
        }
        // 【T8：把图读数打出来】绑定成功的那一刻宿主的图通常还没建（region 在之后才到），
        // 所以这一行几乎总是全零 —— 它的价值在于**当它停在零**：下一次重启报障时，
        // 若这里 ctx=0，说明宿主要么没发图、要么被我们拒了，不必再从位掩码反推。
        //
        // 【为什么改成惰性 + 按文档限流】`graph_summary_of` 要锁文档、读十个计数器、
        // 再格式化一个长串。在 52 实例的创建风暴里它被调 52 次，而结论在那一瞬间
        // 完全相同（图还没建）。`emit_limited_lazy` 被限流时**连字符串都不构造**；
        // 按文档分键之后，一次加载只剩一行 —— 而"它停在零"这个信号一点没丢。
        hifishifter_kernel::log_limiter::emit_limited_lazy(
            log::Level::Debug,
            &format!("ara.graph.{}", document.id),
            || {
                format!(
                    "[ara] {} (document={})",
                    graph_summary_of(&document),
                    document.id
                )
            },
        );
        Ok(raw)
    }

    /// 文档侧已撤销 lease；保留 binding 以供宿主最后几次合法移除/释放回调访问。
    pub fn document_closed(&self) {
        // 【为什么不是 `stop_editor`】文档结束不等于组件结束：宿主复用同一个
        // 处理器重开工程时，原生扩展适配器必须保留，否则重绑后永远枚举不到
        // 宿主 item（见 `stop_editor_for_document` 的说明）。
        self.stop_editor_for_document();
        // 【为什么这里要重算覆盖】本实例退出后，"文档上还有没有 playback 实例"可能翻转
        // （播放实例先死、留下编辑实例）。`stop_editor` 已把 `closed` 置真，所以
        // `renderer_owners()` 不再包含自己 —— 重算后留下的那个实例会接管渲染，
        // 而不是整档静音。
        let document = self
            .document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade);
        if let Some(document) = document {
            document.report_playback_ownership();
        }
        self.assignment_revision.fetch_add(1, Ordering::AcqRel);
        self.assignments.lock_or_recover().clear();
        self.sequences.lock_or_recover().clear();
        self.document.lock_or_recover().take();
        self.snapshots.iter().for_each(|snapshot| snapshot.clear());
        self.forget_published();
        // 【刻意不清 `bound_once`】绑定过又关闭就是真的关闭了，措辞必须保持
        // DOCUMENT_CLOSED。清掉它会让 "document closed" 静默退化成
        // ARA_NOT_BOUND（"宿主从未绑定"）—— 那是在陈述一件没发生过的事。
    }

    /// 模型线程展开当前 renderer 的显式区域与 editor sequence，并去重，拒绝跨文档身份。
    pub fn assigned_regions(&self) -> Result<Vec<u64>, AraError> {
        let document = self
            .document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .ok_or(AraError::InvalidState("document no longer available"))?;
        let role = self.role.load(Ordering::Acquire);
        // 【T1：与枚举/几何路径共用同一个判据】此前这里是第二份实现，且用的是
        // **整批** `resolve` —— 宿主在一次分割里把已销毁父段的 key 一并重发时，
        // 一条陈旧 key 就让整份 scope 失败（→ `ensure_loaded` 整份 Err → 界面回落到
        // 只有宿主清单占位的降级视图）。现在两条路径共用 `assigned_scope`：
        // 逐条过滤、不整批作废。
        //
        // 【为什么这里**不**允许文档级派生】渲染输入是**逐实例**的：REAPER 的一个 ARA
        // 文档上挂着多条轨道的实例，派生出来的并集会让同一段音频被渲染两次。
        // 派生只服务并集语义的调用方（工作区、几何、传输）。
        self.assigned_scope(&document, Some(role as u32), false)
            .map(|scope| scope.keys)
            .map_err(|error| AraError::InvalidState(error.leak()))
    }

    /// 宿主模型callback只撤销/排最新准备任务，不在主线程执行WORLD或PCM混音。
    ///
    /// 【为什么 `fetch_add` 必须在 `renders_playback()` 之后】计数要衡量的是
    /// "播放实例收到了多少次通知" —— 这正是 `render_input_invalidation_…`
    /// 那条不变量测试锁的东西（此前漏掉播放实例的回归就在这里）。放在前面
    /// 会把编辑器实例的 no-op 也数进去，测试就再也分不出"通知了谁"。
    /// 为 Capture 形态准备渲染基础设施。
    ///
    /// 【为什么必须有这一步】`prepare()` 依赖 `prepare_owner` 与 `preparation`，而这两样
    /// 此前**只在 ARA 绑定时**建立（`bind_to_document`）。Capture 实例从不绑定，于是
    /// 它的 `prepare()` 会在第一个早退处静默返回 —— 录制正常、界面正常、就是没有声音。
    /// 这类"线都接好了但没插电"的故障最难归因，所以这里显式补上那部分与 ARA 无关的
    /// 初始化。
    ///
    /// 【为什么可以重复调用】三处都是 `OnceLock` / 覆盖式赋值，重复调用无副作用；
    /// 它由 20ms 的 UI 定时器驱动，因此必须幂等。
    pub fn arm_capture_rendering(self: &Arc<Self>) {
        self.init_block_trace();
        self.ensure_preparation();
        *self.prepare_owner.lock_or_recover() = Some(Arc::downgrade(self));
        // 时钟：Capture 没有 ARA 文档的共享时钟，自己起一个。宿主播放位置由
        // `audio_process_inner` 的 `observe_transport` 照常写入（它与 ARA 无关）。
        let _ = self
            .clock
            .set(Arc::new(super::transport::TransportClock::default()));
        // 身份只发一次：重复调用（宿主重配 / UI 定时器）不得改变实例身份，
        // 见模块级 NEXT_WRITER_ID 的说明。
        assign_writer_id(self);
        // 【为什么在这里也要把会话立起来】处理结果的**唯一**生产者是会话 actor
        // （`start_capture_render` → `capture_prepare_job`），而会话此前只在
        // `webview.rs` 的命令分发里惰性创建 —— 于是"从未打开过插件窗口"的会话里
        // 没有任何东西会把带曲线的渲染排出去：录制正常、时间轴有内容、
        // **播放时永远直通宿主原声**（用户报障）。
        // `setupProcessing` 是 SDK 保证在任何 `process` 之前、且在宿主 UI 线程上被
        // 调用的唯一时刻；actor 由会话创建，与窗口开没开无关，所以建在这里就够了。
        //
        // 【为什么只在有素材时才建】会话会起一个线程、初始化模型并建临时目录
        // （`EditorSession::new_with`）。一个插在母线上、用户早已忘记的实例不该在
        // 每次 `setupProcessing` 上都付这份代价；而没有素材时它也没有任何东西可渲染。
        if self.capture.has_material() || self.pending_capture_edits.lock_or_recover().is_some() {
            if let Ok(session) = self.clone().capture_session() {
                // 让 actor 下一轮加载时间线并排一次渲染（幂等：已加载时它只推票据）。
                session.request_reload();
            }
        }
    }

    /// 让本实例排一次渲染准备。
    ///
    /// # 这一轮改了什么
    ///
    /// 旧实现有一个"首快照等待预算"（默认 250 ms，`HFS_FIRST_SNAPSHOT_MS` 可调）：
    /// 排完队之后**在调用者线程上** `wait_idle_until(deadline)`。而这条函数几乎总是
    /// 被宿主线程调用（ARA 模型回调、写回、分割、剪贴板、视图节拍），于是那 250 ms
    /// 花掉的是**宿主的消息泵**。现场 REAPER 一次导入就因此被判 `AppHangB1`
    /// （"stopped interacting with Windows and was closed"）。
    ///
    /// 更糟的是它被**放大**了：文档级变化会扇出到本文档的每一个实例（REAPER 一个
    /// playback region 一个实例，单轨 52 个 item ⇒ 53 个实例），于是一次 `endEditing`
    /// 就是 53 × 250 ms 的等待预算，而且每个实例还可能再扇出一次。
    ///
    /// 现在：**只排队，绝不等待**。第一块之前有没有内容由两件事保证 ——
    ///   * 实时通路的 `layered` 回退：快照没就绪时输出宿主原声总线（`input_at`），
    ///     比一串零诚实，也不会被烘进宿主的 ARA 缓存；
    ///   * 离线/导出通路的 `prepare_offline_blocking`：它显式地等，且**只在专用
    ///     worker 上**被允许（`in_host_call()`/宿主线程角色为真时直接拒绝）。
    pub fn prepare(&self) {
        // 【B0】先报告上一批可疑块。放在早退**之前**：Capture 实例在没有素材时
        // `renders()` 为假，而那正是"刚录完、播放中"这个最需要读数的时刻。
        self.log_click_report();
        self.log_capture_report();
        self.log_snapshot_readout();
        self.wake_prepare(RenderDirtyReason::UserEdit);
    }

    /// 置脏并**只**唤醒本实例的 worker（不等待、不扇出、可合并）。
    ///
    /// 【为什么所有"该重算了"的入口都收敛到这一条】见 [`RenderDirtyReason`]：扇出
    /// 本身是 O(N)，而 N 可以是 52。文档级变化只负责通知（
    /// [`super::document::DocumentSession::notify_render_input_changed`]），每个实例
    /// 自己决定这一轮要不要算。
    ///
    /// 【为什么重复通知是安全的】`wake_prepare` 在"已经有一个在跑/待跑"时直接返回；
    /// 那一轮结束时会在自己的事务里看到最新版本，因此合并不会漏掉任何一次变化。
    pub(crate) fn mark_render_dirty(&self, reason: RenderDirtyReason) {
        if self.is_closed() || !self.renders() {
            return;
        }
        self.render_dirty.store(true, Ordering::Release);
        self.render_dirty_reason
            .store(reason.code(), Ordering::Release);
        self.wake_prepare(reason);
    }

    /// 本实例的渲染输入是否被标记为脏。
    pub(crate) fn render_dirty(&self) -> bool {
        self.render_dirty.load(Ordering::Acquire)
    }

    /// 最近一次置脏的原因（`0` = 从未）。
    pub(crate) fn render_dirty_reason(&self) -> u8 {
        self.render_dirty_reason.load(Ordering::Acquire)
    }

    fn wake_prepare(&self, reason: RenderDirtyReason) {
        self.log_click_report();
        self.log_capture_report();
        self.log_snapshot_readout();
        if self.is_closed() || !self.renders() {
            return;
        }
        // 【旁通即不渲染】宿主已经把这个 FX 旁通（或离线 / 关掉整条 FX 链）时，
        // 合成结果**没有任何人会取用** —— ARA 的播放渲染器在旁通期间根本不会被调用。
        // 判据只认宿主自己报的读数（见 `sample_host_bypass`）：非 REAPER 宿主恒为
        // Unknown，走的是改动前的行为。
        //
        // 【为什么用 `fresh_host_bypass`】`host_bypass` 给的是「最后一次确定读到的
        // 结论」，它可能已经过期（宿主换轨 / 切工程 / 卸载 FX）。拿过期读数挡渲染，
        // 用户解除旁通后就没有声音了；而「从没读到过」更不是旁通。两者都必须回到
        // 改动前的行为（照常渲染）。
        if self.fresh_host_bypass() == Some(crate::host::reaper::FxBypass::Bypassed) {
            return;
        }
        // 源/assignment撤销在文档事务内清理；此函数只排队，不能在事务外clear旧任务刚发布的音频。
        #[cfg(test)]
        self.prepare_requests.fetch_add(1, Ordering::AcqRel);
        let Some(weak) = self.prepare_owner.lock_or_recover().clone() else {
            return;
        };
        if self.is_bound() {
            let role = self.role.load(Ordering::Acquire);
            let regions = self
                .assignments
                .lock_or_recover()
                .get(&role)
                .is_some_and(|keys| !keys.is_empty());
            let sequences = self
                .sequences
                .lock_or_recover()
                .get(&role)
                .is_some_and(|keys| !keys.is_empty());
            if !regions && !sequences {
                return;
            }
        }
        // 【合并】已经有一个**本实例的**作业在途 ⇒ 不再排队。
        //
        // 那一轮结束时会重新看 `render_dirty`：若期间又有人置脏，它自己补排一次
        // （见 `FlightTicket` 与 `requeue_dirty`）。因此合并不会漏掉变化，而每条通知都排一次队会在
        // 52 实例的工程里堆出 52 条互相争预算的作业。
        if self.prepare_inflight.swap(true, Ordering::AcqRel) {
            return;
        }
        self.note_first_snapshot_attempt();
        self.ensure_preparation();
        let Some(worker) = self.preparation() else {
            // 【闸门必须在这里还回去】`prepare_inflight` 是合并闸，漏还一次就等于
            // 本实例此后**再也不重算** —— 一个安静的永久停摆。
            self.prepare_inflight.store(false, Ordering::Release);
            return;
        };
        let Some(owner) = weak.upgrade() else {
            self.prepare_inflight.store(false, Ordering::Release);
            return;
        };
        let ticket = FlightTicket(owner.clone());
        if let Err(error) = worker.request(Box::new(move |cancel| {
            let ticket = ticket;
            let outcome = owner.prepare_job(cancel);
            // 【只有 `Published` / `Settled` 才清脏位】见 `PrepareOutcome`：
            // `Deferred` / `Superseded` 都意味着"这一版还没处理完"，清掉脏位就等于把
            // 唯一的重试取消掉 —— `schedule_retry` 的第一行也是 `if !render_dirty { return }`。
            if outcome.as_ref().is_ok_and(|outcome| outcome.clears_dirty()) {
                owner.render_dirty.store(false, Ordering::Release);
            }
            // 【先还闸再补排】顺序反了的话补排会看到 `prepare_inflight` 仍为真、
            // 于是自己的补排被自己挡掉。
            drop(ticket);
            owner.schedule_retry(&outcome);
            outcome.map(|_| ())
        })) {
            self.prepare_inflight.store(false, Ordering::Release);
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.prepare.queue-failed",
                format_args!(
                    "[ara] preparation unavailable ({}): {error}",
                    reason.as_str()
                ),
            );
        }
    }
    /// 这一轮结束了：按结论决定要不要重排，以及排到多久之后。
    ///
    /// 【为什么这是**唯一**的重试入口】旧实现有两条：`requeue_dirty`（被
    /// `PrepareRetryGate` 钉在"每窗口三次"，之后**永久停止**）与
    /// `requeue_superseded_prepare`（它的补排被 `prepare_inflight` 挡掉，是结构性
    /// 死代码）。两条都只能"试几次"，而失败的真实原因是"宿主那一轮编辑还没结束"——
    /// 那件事**一定会**在几百毫秒内结束，所以正确的处置是"再等一会儿，再来"，
    /// 而不是"放弃"。
    ///
    /// 【为什么重排由文档节拍兑现而不是当场 `wake_prepare`】当场唤醒时
    /// `prepare_inflight` 刚被还回去，`wake_prepare` 会立刻排一次作业 —— 于是"同一
    /// 毫秒内重排"变成"同一毫秒内自旋"。把到期时刻交给 20 ms 的文档节拍（
    /// `service_render_retries`）之后，退避表就是真实生效的间隔。
    fn schedule_retry(&self, outcome: &Result<PrepareOutcome, String>) {
        // 【发布成功 ⇒ 退避归零】下一次真的需要重试时从 8 ms 重新开始。
        if outcome.as_ref().is_ok_and(|outcome| outcome.clears_dirty()) {
            self.retry_step.store(0, Ordering::Release);
            self.retry_at_ms.store(0, Ordering::Release);
        }
        if !self.render_dirty.load(Ordering::Acquire) {
            self.retry_at_ms.store(0, Ordering::Release);
            return;
        }
        let reason = match outcome {
            Ok(outcome) => outcome.as_str(),
            // 【失败也重试】失败的原因是"宿主这一刻不给我"（授权失效、工程正在变、
            // 快照预算暂时不够）。它们都会自愈，而"不重试"把它变成永久静音。
            Err(_) => "failed",
        };
        super::note_render_retry(reason);
        let step = self
            .retry_step
            .fetch_add(1, Ordering::AcqRel)
            .min(crate::render::extension::PREPARE_RETRY_BACKOFF_MS.len() as u32 - 1);
        let delay = crate::render::extension::PREPARE_RETRY_BACKOFF_MS[step as usize];
        self.retry_at_ms.store(
            crate::render::extension::monotonic_ms() + delay,
            Ordering::Release,
        );
        // 【每一次升级都留一行】`streak` 是"连续第几次没算成"，它单调增长而没有后续
        // 的 `[render] published` 就是停摆的证据；反过来，每次回到 1 说明每一轮都被
        // 重排并真的跑了一遍 —— 那是"慢"而不是"死"。
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Debug,
            "ara.render.retry",
            (reason, step),
            || format!("[render] retry reason={reason} in {delay}ms (step={step})"),
        );
    }

    /// 退避到点了吗？到点就唤醒本实例的 worker（由文档节拍每 20 ms 问一次）。
    ///
    /// 【为什么在这里而不是在 `prepare_job` 里自旋】唤醒必须发生在"没有作业在跑"的
    /// 时刻；`prepare_job` 内部自旋会把 worker 占死，而 worker 是共享池。
    pub(crate) fn retry_if_due(&self, now_ms: u64) -> bool {
        let due = self.retry_at_ms.load(Ordering::Acquire);
        if due == 0 || now_ms < due {
            return false;
        }
        self.retry_at_ms.store(0, Ordering::Release);
        if !self.render_dirty.load(Ordering::Acquire) || self.is_closed() {
            return false;
        }
        self.wake_prepare(RenderDirtyReason::Retry);
        true
    }
    /// 调用者持document事务；完整两输出率发布成功后才登记，不额外持有源或快照。
    ///
    /// 【为什么 `assignment` 由调用方传而不是这里现读】它必须与**这份快照的输入**
    /// 同代：输入是在某个 assignment 版本下冻结的，登记时若现读，中途发生的分配变化
    /// 会让"已准备"的版本比内容更新 —— 下一轮 `prepare_job` 就会拿旧内容当最新。
    pub(crate) fn record_prepared(
        &self,
        model: u64,
        edit: u64,
        epoch: u64,
        assignment: u64,
        keys: Vec<u64>,
    ) {
        *self.prepared.lock_or_recover() = Some(PreparedVersion {
            model,
            edit,
            epoch,
            assignment,
            keys,
        });
        // 【发布成功 ⇒ 这一版真的产出了东西】见 `published_once` 的说明：它与
        // `prepared` 成对写入、成对清理，两者一起回答"这一版算过了吗、产物还在吗"。
        self.published_once.store(true, Ordering::Release);
        if let Some(queue) = self.preparation() {
            queue.acknowledge_idle_success();
        }
    }
    /// 离线准备**尝试一次**，不等任何合成。
    ///
    /// 【为什么它必须是非阻塞的】调用者是 VST3 `setupProcessing` / `setProcessing(true)`
    /// 与 CLAP 的对应入口 —— 它们都在**宿主的 UI 线程**上。旧实现在这里 `sleep(20ms)`
    /// 轮询到 15 s：合成一旦不收敛，宿主就冻满 15 秒，导出以"宿主未响应"收场。
    /// 现在只做两件事：把"该准备"排进各自的队列，然后如实回答**此刻**有没有准备好。
    pub(crate) fn try_prepare_offline_once(self: &Arc<Self>) -> Result<OfflineReadiness, String> {
        if self.is_closed() {
            return Err("offline renderer closed".into());
        }
        // 【判据与 `prepare_job` 同一份】离线只跑一趟，没有第二次机会，所以这里更不能
        // 因为"窗口没开过 ⇒ 形态未落定"就把静音烘焙进产物。与实时通路共用
        // "未绑定 + 有素材"这条证据（理由见 `prepare_job` 的同名分支）。
        let needs_capture = !self.is_bound()
            && (self.capture.has_material()
                || self.pending_capture_edits.lock_or_recover().is_some());
        if needs_capture {
            // 【关键：先确保会话存在】离线实例可能从未打开过 GUI，曲线只在
            // `pending_capture_edits` 里。没有会话时捕获通路会退回"只有几何"的时间线，
            // 并把 with_curves=false 发布出去 —— 那正是"参数线不生效"。
            if let Ok(session) = self.clone().capture_session() {
                session.request_reload();
                // 【合成的落点是 actor，不是这条线程】`rearm_render` 只置一个待办位并
                // 唤醒 actor；真正数秒的合成由 actor 的渲染任务执行（它自带在途检查、
                // 取消与重试预算）。
                session.rearm_render();
            }
            if !self.capture_offline_ready()? {
                return Ok(OfflineReadiness::NotReady("capture session/curves"));
            }
        }
        if !self.renders_playback() {
            return Ok(OfflineReadiness::Ready);
        }
        // SDK 离线 setup 在 UI 线程；无 GUI 时也要刷新真实 item 状态，不能依赖 WebView timer。
        self.refresh_host_geometry();
        let document = self.editor_document()?;
        {
            let _transaction = document
                .transaction
                .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
            if !document.is_alive() {
                return Err("offline renderer closed".into());
            }
            if !document.model_settled.load(Ordering::Acquire) {
                return Err("offline host model/PCM not ready".into());
            }
            let keys = self.assigned_regions().map_err(|e| e.to_string())?;
            let version = PreparedVersion {
                model: document.revision.load(Ordering::Acquire),
                edit: document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .revision,
                epoch: document.render_epoch.load(Ordering::Acquire),
                assignment: self.assignment_revision(),
                keys,
            };
            if self.prepared.lock_or_recover().as_ref() == Some(&version)
                && self.snapshots.iter().all(|snapshot| snapshot.is_ready())
            {
                return Ok(OfflineReadiness::Ready);
            }
        }
        // 【排一次，不等它】与 `prepare()` 同一个入口：`ensure_preparation` 起队列，
        // `worker.request` 排队；在途时不再重复排队（那一轮会自己看到新版本）。
        self.ensure_preparation();
        let worker = self
            .preparation()
            .ok_or("offline preparation worker missing")?;
        if !worker.state().0 {
            let owner = Arc::downgrade(self);
            worker.request(Box::new(move |cancel| {
                // 【这里不关心结论】离线/首次准备要的是"快照就绪了没有"，那一件事由
                // 调用方在下一轮读 `snapshots.is_ready()` 判定；三值结论只影响"要不要
                // 再排一次"，而这一条路径本来就是"排一次、不等它"。
                owner
                    .upgrade()
                    .ok_or("renderer closed".to_owned())?
                    .prepare_job(cancel)
                    .map(|_| ())
            }))?;
        }
        Ok(OfflineReadiness::NotReady("renderer snapshots"))
    }

    /// 离线准备**阻塞等到**就绪（或 deadline / 不收敛）。
    ///
    /// 【只允许在专用 worker 上调用】这是全插件唯一会 `sleep` 的离线入口，而它睡的是
    /// **调用线程**。`in_host_call()` 为真时直接拒绝：那条线程是宿主的消息泵，在这里
    /// 睡满 15 s 就是一次 `AppHangB1`（见 `host::reentrancy` 的模块文档）。
    ///
    /// 【为什么 Capture 要在这里同步准备】bounce / 导出是 Capture 的**第二条通路**，
    /// 而它是宿主跑得最快的一次 —— 插件没有第二次机会，所以后台收尾线程允许自己把
    /// 合成做完（`deadline` 对它无意义：没有文档事务可等，合成本身有界）。
    pub(crate) fn prepare_offline_blocking(
        self: &Arc<Self>,
        deadline: std::time::Instant,
    ) -> Result<(), String> {
        // 【判据是「任何宿主线程」，不只是「正在一次宿主调用里」】这条线程会 `sleep` 满
        // 15 s 的预算。视图节拍（`plugin_register("timer")`）与 ARA 模型回调都是宿主
        // 主线程，但它们**不是**一次 `HostCallGuard` 的作用域 —— 只看 `in_host_call()`
        // 会把它们漏掉，而那正是旧 `AppHangB1` 的发生地。
        if crate::host::on_host_thread() {
            return Err(
                "offline preparation must not block a host callback; it belongs on a worker".into(),
            );
        }
        let needs_capture = !self.is_bound()
            && (self.capture.has_material()
                || self.pending_capture_edits.lock_or_recover().is_some());
        if needs_capture {
            // 【关键：先确保会话存在】离线实例可能从未打开过 GUI，曲线只在
            // `pending_capture_edits` 里。没有会话时捕获通路会退回“只有几何”的
            // 时间线，并把 with_curves=false 发布出去 —— 那正是“参数线不生效”。
            // capture_session 会把 pending edits 投递给 actor，并请求加载。
            if let Ok(session) = self.clone().capture_session() {
                session.request_reload();
            }
            let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            loop {
                self.capture_prepare_job_offline(cancel.clone())?;
                if self.capture_offline_ready()? {
                    return Ok(());
                }
                if std::time::Instant::now() >= deadline {
                    return Err(
                        "offline preparation timed out waiting for the capture session/curves"
                            .into(),
                    );
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        if !self.renders_playback() {
            return Ok(());
        }
        // SDK离线setup在UI线程；无GUI时也刷新真实item状态，不能依赖WebView timer。
        self.refresh_host_geometry();
        let document = self.editor_document()?;
        // 【为什么需要尝试次数上限】若后台准备**成功返回**却仍不能收敛到当前版本
        // （例如 ready 永远不置位），此前会一路空转到 deadline，把宿主线程白等满
        // `OFFLINE_PREPARE_TIMEOUT`。同一个版本连续排队两次仍不匹配就是不可能收敛，
        // 提前返回明确错误，让上层如实记录，而不是静默冻结 15 s。
        let mut attempts = 0usize;
        loop {
            {
                let _transaction = document.transaction.lock_or_recover_named(
                    DOCUMENT_TRANSACTION,
                    crate::sync::LockRank::Transaction,
                );
                if self.is_closed() || !document.is_alive() {
                    return Err("offline renderer closed".into());
                }
                if !document.model_settled.load(Ordering::Acquire) {
                    return Err("offline host model/PCM not ready".into());
                }
                let keys = self.assigned_regions().map_err(|e| e.to_string())?;
                let version = PreparedVersion {
                    model: document.revision.load(Ordering::Acquire),
                    edit: document
                        .edits
                        .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                        .revision,
                    epoch: document.render_epoch.load(Ordering::Acquire),
                    assignment: self.assignment_revision(),
                    keys,
                };
                if self.prepared.lock_or_recover().as_ref() == Some(&version)
                    && self.snapshots.iter().all(|snapshot| snapshot.is_ready())
                {
                    return Ok(());
                }
            }
            if std::time::Instant::now() >= deadline {
                return Err("offline preparation timed out".into());
            }
            self.ensure_preparation();
            let worker = self
                .preparation()
                .ok_or("offline preparation worker missing")?;
            if !worker.state().0 {
                attempts += 1;
                if attempts > 2 {
                    return Err(
                        "offline preparation did not converge; the current edit cannot be \
                         rendered (host model/PCM or region assignment keeps changing)"
                            .into(),
                    );
                }
                let owner = Arc::downgrade(self);
                worker.request(Box::new(move |cancel| {
                    // 【离线路径不关心三值结论】它要的是"快照就绪了没有"，由下面的
                    // `wait_idle_until` + 版本比较回答。
                    owner
                        .upgrade()
                        .ok_or("renderer closed".to_owned())?
                        .prepare_job(cancel)
                        .map(|_| ())
                }))?;
            }
            worker.wait_idle_until(deadline)?;
        }
    }
    /// 首快照的「抢一拍」记一步：**只是读数与限流，不排队**。
    ///
    /// 【为什么它不再自己排队】旧实现从 `prepare()` 里直接 `worker.request` 抢一个
    /// 首快照作业，而 `prepare()` 末尾又会排一个 —— 两条路径都只是排队，看起来无害，
    /// 但它们让「这一轮到底排了几次队」变成不可判定的。现在排队只有一个出口
    /// （`wake_prepare`），这里只负责回答两个问题：这次抢拍该不该记一笔（退避闸），
    /// 以及上一轮失败的真因是什么（读数）。
    ///
    /// 【为什么仍然需要退避闸】它会去读三张表（regions → sources → edit_sources）
    /// 判断素材在不在。素材可能几十毫秒后才到（宿主授权是异步的），而通知可能连着来
    /// 好几条 —— 没有闸时每一条都会走一遍这三张表，并在失败时重复写同一行读数。
    fn note_first_snapshot_attempt(&self) {
        if !self.is_bound() {
            return;
        }
        // 【为什么只在有原生扩展时做】会提前渲染的宿主，就是会按 region 抢在播放头
        // 之前把音频烘进自己缓存的宿主（REAPER 的 ARA 渲染器实测 100% 走 prefetch）。
        // 没有原生扩展就没有这条渲染通路，「第一块之前必须有内容」也就无从谈起 —— 那
        // 一侧保持改动前的行为，别为一条用不上的前提在别处多算一次完整合成。
        if self.native_host().is_none() {
            return;
        }
        // 【成功即归零】快照已经齐了：下一次真的失去它时，应该从最短间隔重新开始，
        // 而不是继承上一次失败留下的长退避。
        if self.snapshots.iter().all(|snapshot| snapshot.is_ready()) {
            self.first_snapshot_gate.lock_or_recover().satisfied();
            return;
        }
        // 【素材还没到就别把这一拍算失败】没有源 PCM 时 `prepare_job` 必然
        // `MissingSource`。这一拍不登记、不推进退避 —— 它什么都还没试。
        if !self.has_pending_render_sources() {
            return;
        }
        if !self
            .first_snapshot_gate
            .lock_or_recover()
            .allow(std::time::Instant::now())
        {
            return;
        }
        // 【失败原因要如实说出来】首块没有内容时，现场唯一可查的线索就是上一轮 job
        // 的失败原因。旧实现只写「did not finish within 250 ms」—— 那是一个与事实
        // 无关的常量（实测只等了 3–8 ms，因为 `wait_idle_until` 等的是**邮箱空闲**）。
        if let Some(error) = self.preparation().and_then(|worker| worker.state().1) {
            Self::note_first_snapshot_miss(&format!("worker_error: {error}"));
        }
    }

    /// 首快照没抢到的那一行。**必须按限流键发**，否则一次失败会被每一拍重报一遍。
    fn note_first_snapshot_miss(reason: &str) {
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Debug,
            "ara.first-snapshot.missed",
            format_args!(
                "[ara] the first snapshot is not ready yet ({reason}); the background worker keeps going and the realtime path falls back to the host bus until it is"
            ),
        );
    }
    /// 已分配的 region 里，是否至少有一条的源 PCM 已经在手上。
    ///
    /// 【为什么这件事要单独判】见 `request_first_snapshot`：没有源 PCM 的
    /// 同步渲染必然 `MissingSource`，而那次尝试只允许成功一次。三个表分开取锁，
    /// 顺序与 `ara_render_input` 一致（regions → sources → edit_sources），不制造新的
    /// 交叉持锁。
    pub(crate) fn has_pending_render_sources(&self) -> bool {
        let Ok(keys) = self.assigned_regions() else {
            return false;
        };
        let Ok(document) = self.editor_document() else {
            return false;
        };
        let ids: Vec<String> = {
            let regions = document.regions.lock_or_recover();
            keys.iter()
                .filter_map(|key| {
                    regions
                        .get(key)
                        .map(|region| region.audio_source_persistent_id.clone())
                })
                .collect()
        };
        if ids.is_empty() {
            return false;
        }
        let live = {
            let sources = document.sources.lock_or_recover();
            ids.iter().any(|id| sources.contains_key(id))
        };
        if live {
            return true;
        }
        let edits = document.edit_sources.lock_or_recover();
        ids.iter().any(|id| edits.contains_key(id))
    }

    /// 这一轮不算：记一条 `deferred` 读数，然后按"什么都没发生"返回。
    ///
    /// 【为什么把这个出口收敛成一个函数】`prepare_job` 里有七个"这一轮不算"的分支，
    /// 它们的共同缺陷是**形状**：都写成 `return Ok(())`，而调度器把 `Ok` 读作"这一版
    /// 已经处理完了" —— 于是清掉脏位、并让补排被自己挡掉（`requeue_dirty` 的第一行就是
    /// `if !render_dirty { return; }`）。也就是说**每一次跳过都取消了唯一的重试**。
    ///
    /// 收敛到一个出口之后，"每个早退都必须说出理由"就成为一条可检查的规则：唯一的
    /// 早退在这里，而它一定留下一条读数（`check-render-outcome.py` 钉住这一点）。
    ///
    /// 【为什么按 2 的幂分档而不是限流】要看的恰恰是"连续放弃了多少次"：限流窗口是
    /// 时间，它会把"一秒内放弃了 500 次"读成"一秒放弃了 1 次"。分档把 1000 次放弃压成
    /// 10 行，同时保住"这条路在反复放弃"的形状。
    fn defer_round(&self, reason: &'static str) -> Result<PrepareOutcome, String> {
        super::note_render_deferred(reason);
        // 【WP-7】连续**同一个**原因才累计；换了原因说明卡点是另一件事。
        let streak = {
            let mut last = self.defer_reason.lock_or_recover();
            if *last == Some(reason) {
                self.defer_streak.fetch_add(1, Ordering::AcqRel) + 1
            } else {
                *last = Some(reason);
                self.defer_streak.store(1, Ordering::Release);
                1
            }
        };
        let bucket = streak.next_power_of_two();
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Debug,
            "ara.render.deferred",
            (reason, bucket),
            || format!("[render] deferred reason={reason} streak={streak}"),
        );
        // 【连续同因超过 N 次必须是一条 WARN】退避表会把"永远 2 s"压成安静的重排，
        // 只留 Debug 时它看起来与正常慢渲染完全一样。按 2 的幂次触发一次（键限流兜底），
        // 让真正停摆的形状在默认级别也看得见。
        const STUCK_WARN_AFTER: u32 = 8;
        if streak >= STUCK_WARN_AFTER && streak.is_power_of_two() {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.render.deferred.stuck",
                format_args!(
                    "[render] deferred reason={reason} streak={streak}: the same round keeps being rescheduled without settling"
                ),
            );
        }
        Ok(PrepareOutcome::Deferred(reason))
    }

    /// 这一轮处理完了、但没有新产物（WP-7）：清脏、归零退避，并留一条边沿读数。
    ///
    /// 【为什么是终态】重复闸、空输入与预期静音都已经得出确定结论；把它们记成
    /// `Deferred` 会让 worker 按退避表永远重排同一份不变的世界（现场 1885 条
    /// `repeat-suppressed`）。
    fn settle_round(
        &self,
        reason: &'static str,
        model: u64,
        edit: u64,
        epoch: u64,
    ) -> Result<PrepareOutcome, String> {
        self.note_round_clean();
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Info,
            "ara.render.settled",
            (reason, model, edit, epoch),
            || {
                format!(
                    "[render] settled reason={reason} version=model:{model} edit:{edit} epoch:{epoch}"
                )
            },
        );
        Ok(PrepareOutcome::Settled(reason))
    }

    /// 这一轮真的处理完了（发布成功 / 已是最新）：把"连续放弃"归零。
    ///
    /// 【为什么必须归零】不归零时 `streak` 会跨越成功继续累加，于是分档读数会把"偶尔
    /// 跳过"与"一直跳过"写成同一个数。归零之后，下一行的 `streak=1` 就是"刚刚又开
    /// 始放弃"的意思。
    fn note_round_clean(&self) {
        self.defer_streak.store(0, Ordering::Release);
        *self.defer_reason.lock_or_recover() = None;
    }

    /// 后台冻结/计算/发布三阶段；撤销标记和全部版本在发布短事务内重新验证。
    pub(super) fn prepare_job(
        &self,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<PrepareOutcome, String> {
        // 【这一轮从什么时候开始】`[render] published … ms=` 的唯一来源。它量的是
        // "这一版从进入决策到发布完成"的墙钟，含合成与等事务的时间 —— 那正是用户
        // 能感觉到的那一段（"画完曲线多久出声"）。
        let round_started = std::time::Instant::now();
        // 【先刷自己那一份几何，再取事务】见 `refresh_if_generation_changed`：本函数跑在
        // `hfs-render-prepare` 线程上，是"实例自己干活"的唯一合法位置。放在取事务**之前**
        // 是硬要求 —— 那里面有真实宿主调用，而 `document.transaction` 的持有时间预算是
        // P99 ≤ 5 ms。
        self.refresh_if_generation_changed();
        // Capture 形态没有 ARA 文档；在取文档**之前**分流，否则它会以
        // "document closed" 收场，而那条路对 Capture 是常态而非错误。
        //
        // 【为什么判据是"未绑定 + 有素材"而不是 `mode()`】形态由 `note_editor_tick`
        // 落定，而它的唯一调用点是 WebView 的 20ms 定时器 —— **窗口不开就没有这个
        // tick**，而且即便开了也要等 `setActive` 之后 5 秒。于是宿主把插件当普通插入、
        // 用户录完关掉窗口再播放的会话里 `mode()` 恒为 `Undetermined` ⇒ 这里永不分流
        // ⇒ 一条处理结果都没合成过 ⇒ 仲裁落到直通。
        // `renders()` 早就因为同一理由绕开了 `mode()`（见它的注释）；准入侧与产出侧
        // 必须问同一个问题，否则"该出声"与"还没到时候"会各自漂移。
        if !self.is_bound() && self.capture.has_material() {
            // 【Capture 形态没有"模型收口"这回事】它自己那条链已经在内部处理了"素材
            // 还没到"（`capture_offline_ready` 会重排），所以这里把 `Ok(())` 读成
            // "这一轮处理完了"是诚实的。
            return self
                .capture_prepare_job(cancel)
                .map(|()| PrepareOutcome::Published);
        }
        let Some(document) = self
            .document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
        else {
            return Err("document closed".into());
        };
        let (model, edit, epoch, assignment, keys, version, input) = {
            let _transaction = document
                .transaction
                .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
            if !document.model_settled.load(Ordering::Acquire) {
                // 【这一条是"完全不渲染"的头号来源】`model_settled` 只有
                // `prepare_renderers` 能置真，而它自己会因为拿不到事务而早退（现场
                // 52 次 `[lock] skipped … for prepare_renderers`）。于是这里早退 ⇒ 脏位
                // 被清 ⇒ 补排被自己挡掉 ⇒ 再也没有人来置真 ⇒ 曲线画完了不出声。
                // 【WP-6】除了实例自己的退避，再登记一次文档级待办，让 20 ms 节拍
                // 替宿主线程重试 `prepare_renderers`。
                document.note_model_settle_pending();
                return self.defer_round("model-not-settled");
            }
            let edits = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                .clone();
            let (keys, input) = self.ara_render_input(&document, &edits, edits.revision > 0)?;
            // 【版本必须与输入同代】assignment 在 `ara_render_input` 之前读：它描述的是
            // "这份输入是按哪一版分配冻结的"。放在后面读会把中途的分配变化当成已有内容。
            let assignment = self.assignment_revision();
            // actor可能已发布本代两率结果；同版本重排队不应再争预算或留下伪失败状态。
            let version = PreparedVersion {
                model: document.revision.load(Ordering::Acquire),
                edit: edits.revision,
                epoch: document.render_epoch.load(Ordering::Acquire),
                assignment,
                keys: keys.clone(),
            };
            // 【WP-15：一行回答"为什么又渲染了"】版本五分量的读数 + 这一轮是渲染还是
            // 跳过 + **是哪个分量让版本变了**。没有这一行时，同类报障只能从 8 MiB 日志里
            // 反推"到底谁在动"（现场只有 `dirty_reason` 一个原子读数，且只在关闭时打印）。
            let previous = self.prepared.lock_or_recover().clone();
            // 【上一次**决策**，不是上一次成功发布】见 last_decision 的说明。
            // 同一版本再次进入决策 = 上一轮被 supersede / 空轮 / 静音轮，
            // 这一轮是**重试**而不是"内容又变了"。
            let deciding = {
                let previous_decision = self.last_decision.lock_or_recover().clone();
                let label = previous_decision.as_ref().map_or("first", |decision| {
                    if decision == &version {
                        "retry"
                    } else {
                        PreparedVersion::deciding_component(decision, &version)
                    }
                });
                *self.last_decision.lock_or_recover() = Some(version.clone());
                label
            };
            // 【两个事实，两个判据】见 `published_once` 的说明：
            //   * `published` = 这一版**算过并发布了**（版本相同 **且** 产物还在）；
            //   * `snapshots_ready` = 两个输出率的原子指针都非空。
            //
            // 合成一个布尔（旧实现只有后者的否定）会让"输入被临时收回"与"内容变了"
            // 无法区分 —— 而它们的处置相反。现在前者由 `published_once` 表达
            // （`revoke_snapshots` 会清它），后者仍要问一次指针，因为**任一**输出率
            // 被清空都必须重发（两个发布器共享同一份 PCM，清一个就是缺一档）。
            let published =
                previous.as_ref() == Some(&version) && self.published_once.load(Ordering::Acquire);
            let snapshots_ready = self.snapshots.iter().all(|snapshot| snapshot.is_ready());
            let render_now = !published || !snapshots_ready;
            // 【只在**结论翻转**时打一行】这条读数每次决策都跑一次（3 小时会话里被限流
            // 抑制 16 670 次，即调用 16 671 次），而它的结论在稳态下几乎恒为"跳过"。
            // 限流把 16 671 次压成 41 行，但每一次调用照样构造参数、遍历五个分量；
            // 边沿触发把"没有翻转"的那些**整个省掉**，留下的是"谁让它开始/停止渲染"。
            // 【`since_publish` 与 `deciding` 回答的是两个不同的问题】
            //   * `deciding` = 与**上一次决策**比，谁变了 —— 用来识别"同一版本又被决策
            //     了一次"（`retry`）；
            //   * `since_publish` = 与**已发布的那一版**比，谁变了 —— 这才是"为什么又
            //     要渲染"的真答案。旧读数只有前者，于是"发布成功后的正常跳过"与
            //     "算了一轮却什么都没发布"在日志里都写作 `retry`：现场 752 次决策里
            //     376 次是 render，而真正发布的行远少于此，两者无法区分。
            let since_publish = previous.as_ref().map_or("never", |published| {
                if published == &version {
                    "same"
                } else {
                    PreparedVersion::deciding_component(published, &version)
                }
            });
            hifishifter_kernel::log_limiter::emit_on_change(
                log::Level::Debug,
                "ara.render.version",
                render_now,
                || {
                    format!(
                        "[render] version model={} edit={} epoch={} assignment={} keys={} -> {} \
                         (deciding={deciding} since_publish={since_publish} \
                         published={} snapshots_ready={})",
                        version.model,
                        version.edit,
                        version.epoch,
                        version.assignment,
                        version.keys.len(),
                        if render_now { "render" } else { "skip" },
                        self.published_once.load(Ordering::Acquire),
                        snapshots_ready,
                    )
                },
            );
            if !render_now {
                // 【正常路径，不是放弃】这一版已经算过并发布过，产物还在。它与
                // `defer_round` 的区别是**结论**：这里什么都不用做，而那条路上有活
                // 没干完。它仍走 `Published`（产物确实在位），并顺手把"连续放弃"
                // 归零 —— 否则一次成功之后的偶发跳过会继承上一次的 streak。
                self.note_round_clean();
                return Ok(PrepareOutcome::Published);
            }
            (
                document.revision.load(Ordering::Acquire),
                edits.revision,
                document.render_epoch.load(Ordering::Acquire),
                assignment,
                keys,
                version,
                input,
            )
        };
        // 【I8：同一份版本反复渲染 ⇒ 判自激、停】
        //
        // 这一段必须在"真正要渲染"的位置（`prepared` 早退之后）：闸要数的是**渲染**，
        // 不是"被通知了几次"。触发后直接返回成功 —— 脏位由 worker 清掉，于是"失败 ⇒
        // 仍有脏 ⇒ 补排 ⇒ 再失败"那条自旋被截断；下一次版本真的变化（用户编辑 / 宿主
        // 补发输入）时闸自动放行。
        let now = std::time::Instant::now();
        // 【缺源的轮次不进重复闸】见 `RenderInput::has_unpublished_sources`：素材迟到
        // 既不是"同一版本又被渲染了一次"，也不会推进版本，让它计次等于把恢复的那一次
        // 亲手压掉。失败重排本身仍由 `PrepareRetryGate` 限流，不会因此变成自旋。
        let verdict = if input.has_unpublished_sources() {
            crate::render::extension::RepeatVerdict::Proceed
        } else {
            self.repeat_gate.lock_or_recover().observe(&version, now)
        };
        if let crate::render::extension::RepeatVerdict::Suppress { count, elapsed } = verdict {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.render.repeat-gate",
                format_args!(
                    "[render] the same prepared version rendered {count} times in {} ms without a \
                     user edit (deciding component: pitch-key); further rounds are suppressed until \
                     something really changes",
                    elapsed.as_millis()
                ),
            );
            return self.settle_round("repeat-suppressed", model, edit, epoch);
        }
        if let Some(timeline) = input.timeline.as_ref() {
            self.midi_preview.store(std::sync::Arc::new(
                hifishifter_kernel::midi_preview::MidiPreviewSchedule::from_timeline(timeline),
            ));
            // 【退化片段的渲染读数】源窗口收成空 = 这一条只出静音（I9 的降级），而它
            // 在界面上仍然是一条**存在**的片段。没有这条读数时，"某一段没声音"会被
            // 误判成渲染失败 —— 而事实是映射层已经判定它没有可读素材。
            let degenerate = timeline
                .clips
                .iter()
                .filter(|clip| {
                    clip.source_path.is_some()
                        && (clip.source_end_sec - clip.source_start_sec).abs() <= 1e-9
                })
                .count();
            if degenerate > 0 {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Debug,
                    "ara.render.degenerate-region",
                    format_args!(
                        "[ara] {degenerate} clip(s) in this round have an empty source window; \
                         they render silence by design (the region lies outside its source)"
                    ),
                );
            }
        }
        for publisher in &self.snapshots {
            publisher.collect_retired();
        }
        // 【"这一轮没有可渲染的 clip"不是失败】宿主在拖动 clip 的那几秒里每几百毫秒
        // 就会发布一次空模型（`item map: attached=2 unbound=1`、`renderer assignment
        // regions=0`）。旧实现把这份空输入渲成**空快照**再发布：`is_ready()` 变真、
        // 播放侧逐样本返回 0 —— 整条轨静音，直到下一次真正的分配把快照换回来。
        // 现在它有一个自己的名字：什么都不发布，上一份好快照继续可听。
        // 【准入：同时进行的整段合成有上界】并发度由宿主决定（REAPER 一个 playback
        // region 一个实例），所以「N 个实例同时醒着」必须被收敛成「最多 K 个整段合成
        // 同时在跑」。拿不到名额时它做**有界退让**然后照常渲染 —— 正确性永远高于这条
        // 良性指标（见 `render::admission`）。
        let admitted = crate::render::admission::global_admission().acquire();
        if !admitted.admitted() {
            // 【超时放行必须留痕】它是「上界没生效」的唯一证据；静默放行会让
            // 「并发真的有界吗」永远无法从日志回答。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.render.admission-overflow",
                format_args!(
                    "[ara] the render admission ceiling was exhausted for 2 s; this round renders anyway (ceiling={})",
                    crate::render::admission::global_admission().ceiling()
                ),
            );
        }
        // 【借文档级交错视图】见 `render::interleaved`：52 个实例渲染同一份源时，
        // 源在进程内只有一份，本次渲染不再为它付预算。
        let rendered =
            input.render_with_progress_and_cache(cancel.clone(), None, Some(&document.interleaved));
        // 【名额在渲染一结束就归还】后面的发布与日志不需要它，而 52 个实例的
        // 等待时间直接取决于这里占了多久。
        drop(admitted);
        let snapshots = match rendered? {
            crate::render::input::RenderOutcome::Snapshots(snapshots) => snapshots,
            crate::render::input::RenderOutcome::Nothing => {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Debug,
                    "ara.prepare.empty-round",
                    format_args!(
                        "[ara] this round has no renderable clip; the published snapshot is kept"
                    ),
                );
                return self.settle_round("nothing-to-render", model, edit, epoch);
            }
            crate::render::input::RenderOutcome::Silence => {
                // 预期静音（只有 MIDI / 没有音频内容）：不发布、不报错，上一份快照
                // 继续沿用。与 Nothing 的区别只在**语义**上（这条不是"还在等"）。
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Debug,
                    "ara.prepare.silence",
                    format_args!("[ara] timeline has no audio content; silence is expected"),
                );
                return self.settle_round("silence-expected", model, edit, epoch);
            }
        };
        Self::log_snapshot_integrity(&snapshots, input.timeline.as_ref(), &input.sources);
        // 【重排必须发生在**出锁之后**】`prepare()` 会走一串取锁路径（诊断行、形态
        // 判定、准备队列）。在持有 `document.transaction` 时调用它，就是让"文档事务 →
        // 任意其它锁"这条隐藏锁序成立；而 `prepare_job` 自己的 `Retry` 又会被 worker
        // 立刻再跑一遍 —— 两条加起来就是现场那"2 s × N"的空转。
        let superseded = {
            let _transaction = document
                .transaction
                .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
            if cancel.load(Ordering::Acquire) || !document.model_settled.load(Ordering::Acquire) {
                // 【这里丢掉的是**一份已经算完的快照**】渲染已经跑完了，只是世界在
                // 这之后变了。丢掉它是正确的（旧内容不能发布），但把脏位一起清掉是
                // 错的 —— 那一轮的工作白做，而且没有人会再来一次。
                return self.defer_round("cancelled-or-unsettled");
            }
            if document.revision.load(Ordering::Acquire) != model
                || document
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .revision
                    != edit
                || document.render_epoch.load(Ordering::Acquire) != epoch
                || self.assignment_revision() != assignment
                || self.assigned_regions().map_err(|e| e.to_string())? != keys
            {
                // 跨轨接受新参数不一定有新的 model callback；丢弃后补排最新任务，
                // 不能永久留空且假 idle。
                true
            } else {
                // 【空分配不是内容变成静音】ara_render_input 在没有任何被分配 region 时返回一份空的
                // 渲染输入，而它渲出来的是一份 len == 0 的快照。把那份快照发布出去有两个直接后果：
                // is_ready() 变成真（于是 processed_snapshot_ready 也真、layered 退化成 false），而
                // copy_block_at 在这份空快照上逐样本返回 0.0 —— 整条轨就是纯静音，直到下一次真正的
                // 分配把快照换回来。宿主在一次编辑里会短暂地给出空分配
                // （renderer assignment ... regions=0），这段时间用户听到的正是静音断点。
                //
                // 【判据为什么是"文档里还有 region"】自己也一条都没有、文档里也一条都没有 ⇒ 真的没
                // 内容可播，此时发布空快照才是诚实的（否则删掉全部片段之后还在播上一版）。文档里有
                // region、只是这一刻没分配给我们 ⇒ 只是记账上的空窗，保留上一份可听快照。
                if keys.is_empty() && !document.regions.lock_or_recover().is_empty() {
                    hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Debug,
                "ara.prepare.empty-assignment",
                format_args!("[ara] no region is assigned to this renderer right now; the published snapshot is kept instead of replacing it with an empty one"),
            );
                    return self.defer_round("empty-assignment");
                }
                if !self
                    .snapshots
                    .iter()
                    .zip(&snapshots)
                    .all(|(p, s)| p.has_capacity(s))
                {
                    return Err("retired snapshot budget exhausted".into());
                }
                for (publisher, snapshot) in self.snapshots.iter().zip(snapshots) {
                    publisher
                        .publish_shared(snapshot)
                        .map_err(|e| format!("snapshot publish failed: {e:?}"))?;
                }
                self.record_prepared(model, edit, epoch, assignment, keys.clone());
                // 【发布成功 ⇒ 首快照闸门归零】下一次真的失去快照时从最短间隔重新开始，
                // 而不是继承失败留下的长退避。（脏位由 `prepare_job` 统一清。）
                self.first_snapshot_gate.lock_or_recover().satisfied();
                // 【"真的发布了"必须有一条正面读数】此前这条路径唯一的痕迹是
                // `[ara] background snapshot ready`（Debug + 10 s 限流），于是
                // "画完曲线 300 ms 内有没有出声"这个问题只能靠猜。这一行是它的答案，
                // 也是本方案 §6.3 三条验收读数里的第三条。
                self.note_round_clean();
                // 【为什么是边沿触发而不是限流】这一行的判据是"**这一版**发布了"，
                // 而一版会被 105 个实例各自发布一次。按版本去重之后，一次用户编辑
                // 只留一行；按时间限流则会把"画了五笔、只看到一行"读成"只发布了一次"。
                hifishifter_kernel::log_limiter::emit_on_change(
                    log::Level::Info,
                    "ara.render.published",
                    (model, edit, epoch),
                    || {
                        format!(
                            "[render] published version=model:{model} edit:{edit} epoch:{epoch} \
                             keys:{} ms={}",
                            keys.len(),
                            round_started.elapsed().as_millis()
                        )
                    },
                );
                // 【这条读数已经删除】它此前每发布一份快照打一行（现场 5 784 行），而
                // 携带的信息与上面那行 `[render] published` 完全重合 —— 后者按**版本**
                // 去重，105 个实例发布同一版只留一行。两份读数并存时，任何一次"到底发布
                // 了几次"的判断都要先减掉其中一份，那正是上一轮把 3 113 次决策读错的
                // 同一个原因。
                false
            }
        };
        if superseded {
            // 【这一条以前是**死代码**】旧顺序逐行是：置脏 → `wake_prepare`（被
            // `prepare_inflight` 挡掉，闸还没还）→ 返回 `Ok(())` → 调度器清脏位 →
            // 还闸 → 补排看见脏位已是 false ⇒ 什么都不做。也就是说"渲染期间版本被
            // 取代"这一类**永远不会重试**，而它恰好是"画完曲线不出声"最常见的那条。
            // 现在它有一个自己的结论：脏位保持，8 ms 后重排。
            return Ok(PrepareOutcome::Superseded);
        }
        self.note_round_clean();
        Ok(PrepareOutcome::Published)
    }

    /// 发布前扫一遍快照**内容**：短洞（2 ~ 250 ms、两侧都有信号）是"断断续续"的直接证据。
    ///
    /// 【为什么这个读数必须存在】"播放时有静音断点"有两种成因，而它们在播放侧的所有
    /// 读数里逐样本相同：**内容里就有洞**（快照那几帧真的是零）与**播放没读到内容**
    /// （读指针越界 → 写零）。前者要在合成里修，后者要在拷贝里修 —— 方向完全相反。
    /// 快照是两条路唯一的汇合点，所以判据放在这里：发布时扫一次，把"洞在哪一秒、多宽"
    /// 直接写进日志。
    ///
    /// 【为什么不报正常静音】只看**两侧 100 ms 内都有 >= -40 dBFS 信号**的短洞：
    /// 一句唱完的换气、间奏、句尾收音都长得多或一侧没有信号，不该进这份读数。
    fn log_snapshot_integrity(
        snapshots: &[std::sync::Arc<crate::render::snapshot::PlaybackSnapshot>],
        timeline: Option<&hifishifter_kernel::state::TimelineState>,
        sources: &std::collections::HashMap<
            String,
            std::sync::Arc<crate::render::source::SourcePcm>,
        >,
    ) {
        let Some(snapshot) = snapshots.first() else {
            return;
        };
        if snapshot.left.is_empty() || snapshot.sample_rate == 0 {
            return;
        }
        let rate = f64::from(snapshot.sample_rate);
        let frames = snapshot.left.len();
        let level = |index: usize| -> f32 {
            let left = snapshot.left[index].abs();
            let right = snapshot.right.get(index).copied().unwrap_or(0.0).abs();
            left.max(right)
        };
        let has_signal = |lo: usize, hi: usize| -> bool {
            let hi = hi.min(frames);
            lo < hi && (lo..hi).any(|index| level(index) >= SNAPSHOT_HOLE_SIGNAL)
        };
        let mut silent_frames = 0usize;
        let mut places: Vec<f64> = Vec::new();
        // 【为什么要把洞分两类】"内容里就有洞"与"混音造出了洞"在播放侧的所有读数里
        // 逐样本相同，而处置相反：前者要去核对素材，后者要在合成/窗口映射里修。
        // 判据是**同一段素材在同一时刻是不是也静音** —— 那需要源的 PCM，而它只在
        // 这一层（`prepare_job` 的渲染输入）还活着。
        let mut from_source = 0usize;
        let mut introduced = 0usize;
        // 【为什么用 `is_finite && <= 地板` 而不是 `> 地板` 取反】NaN 与地板的比较
        // 两边都假：写成 `if value > FLOOR { 前进 } else { 进入静音段 }` 时，一个
        // 非有限采样会让内层循环**一步都不前进** —— 那就是一次不返回的发布
        // （实测：带 NaN 的夹具把整条测试运行卡死）。判据必须先问"这一帧确实是零"。
        let is_silent = |index: usize| -> bool {
            let value = level(index);
            value.is_finite() && value <= SNAPSHOT_HOLE_FLOOR
        };
        let mut index = 0usize;
        while index < frames {
            if !is_silent(index) {
                index += 1;
                continue;
            }
            let start = index;
            while index < frames && is_silent(index) {
                index += 1;
            }
            let len = index - start;
            if !(SNAPSHOT_HOLE_MIN_FRAMES..=SNAPSHOT_HOLE_MAX_FRAMES).contains(&len) {
                continue;
            }
            let before = start.saturating_sub(SNAPSHOT_HOLE_LOOKAROUND);
            if !has_signal(before, start) || !has_signal(index, index + SNAPSHOT_HOLE_LOOKAROUND) {
                continue;
            }
            silent_frames += len;
            let at_sec = (snapshot.origin_sample + start as i64) as f64 / rate;
            if places.len() < 8 {
                places.push(at_sec);
            }
            if source_is_silent_across(timeline, sources, at_sec, len as f64 / rate) {
                from_source += 1;
            } else {
                introduced += 1;
            }
        }
        if introduced > 0 {
            // 只有**混音引入**的洞才是缺陷：它意味着同一段素材本来有信号，被我们写成了零。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.snapshot.integrity",
                format_args!(
                    "[ara] the published snapshot has {introduced} short silent run(s) that are NOT in the source material ({silent_frames} frames total); first at {places:?}s — the mixdown introduced them, not the source",
                ),
            );
        } else if from_source > 0 {
            // 【为什么降成 INFO】这些洞在源文件里逐样本相同。它们不是缺陷，而是"这段
            // 素材本身就在这里静音"。现场（REAPER 7.8.5，2026-12-01 01:40:39）那条
            // `8426 frames at 138.338s` 的 WARN 就是这样一条 —— 同一份 `Vocal-5-1.wav`
            // 在 3.8245 s 处有一段 8425 帧的数字零，item 起点不同 ⇒ 洞落在不同的工程秒。
            // 报成 WARN 会让每一轮排查都从"混音写零了"开始，而方向恰好相反。
            //
            // 【为什么不过限流器】限流器只放行 Warn / Error：一条挂在它下面的 `Info`
            // 在默认级别下**永远不会打印** —— 那等于把"素材本来就在这里静音"这个结论
            // 藏起来，下一轮排查又只能从"混音写零了"开始。同一函数的 `else` 分支本来
            // 就是一条不带限流的 `log::info!`，这里与它对齐。
            // 【边沿触发】"素材本来就在这里静音"是**结论**，不是事件：同一份工程里它会
            // 每一份快照都成立（现场 3 小时里 4 236 行）。只有结论变化（洞的数量或位置
            // 变了）才是新信息 —— 那正是需要看的那一刻。
            hifishifter_kernel::log_limiter::emit_on_change(
                log::Level::Info,
                "ara.snapshot.integrity.source-silent",
                (from_source, silent_frames),
                || {
                    format!(
                        "[ara] snapshot integrity: {from_source} short silent run(s) inside signal are also silent in the source material ({silent_frames} frames total); first at {places:?}s — nothing was introduced by the mixdown",
                    )
                },
            );
        } else {
            // 【为什么降到 trace】它是每一份快照的**阴性**读数：稳态下恒为真，没有任何
            // 信息量。此前它挂在 `emit_on_change` 上，而那个去重键是**进程级**的、状态里
            // 却带着**逐实例**的 `frames` —— 105 个实例共用一个键时，A 的 8005 帧与 B 的
            // 14783 帧会互相触发，于是每一份快照都打一行（现场 5 759 行，占整份日志的
            // 六分之一）。阴性读数本来就不需要去重机制，只需要一个静态级别判定。
            log::trace!(
                "[ara] snapshot integrity: no short silent run inside signal ({} frames @ {} Hz, origin={})",
                frames,
                snapshot.sample_rate,
                snapshot.origin_sample
            );
        }
    }
}

/// 这一小段静音在**源素材**里是不是也是静音。
///
/// 【判据】取覆盖该时刻的片段，把工程时间按 `source_start + (t - clip.start) * rate`
/// 映射回源域，再在源 PCM 的同一段上数零帧。95% 以上是零才认——留 5% 余量给重采样/
/// 抖动，避免"源里几乎全静音、混音里恰好有一个采样非零"被误判成"混音造出来的洞"。
///
/// 【为什么找不到源就答"不是"】`false` 会让这条洞走 WARN 分支。宁可多报一次可疑，
/// 也不要把一个真的混音缺陷说成"素材本来如此"。
fn source_is_silent_across(
    timeline: Option<&hifishifter_kernel::state::TimelineState>,
    sources: &std::collections::HashMap<String, std::sync::Arc<crate::render::source::SourcePcm>>,
    at_sec: f64,
    dur_sec: f64,
) -> bool {
    let Some(timeline) = timeline else {
        return false;
    };
    let Some(clip) = timeline
        .clips
        .iter()
        .find(|clip| clip.start_sec <= at_sec && at_sec < clip.start_sec + clip.length_sec)
    else {
        return false;
    };
    // 倒放/循环源的映射比这里能表达的复杂（见 `snapshot_covered`）：退回"不是"。
    if clip.reversed {
        return false;
    }
    let take = clip
        .takes
        .get(clip.active_take_index())
        .or_else(|| clip.takes.first());
    if take.is_some_and(|take| take.loop_enabled) {
        return false;
    }
    let ratio = take
        .map(|take| f64::from(take.playback_rate))
        .unwrap_or(f64::from(clip.playback_rate));
    if !ratio.is_finite() || ratio <= 0.0 {
        return false;
    }
    let Some(source_id) = clip.source_path.as_ref() else {
        return false;
    };
    let Some(pcm) = sources.get(source_id) else {
        return false;
    };
    let rate = f64::from(pcm.sample_rate.max(1));
    let source_start = clip.source_start_sec + (at_sec - clip.start_sec) * ratio;
    let lo = (source_start * rate).floor().max(0.0) as usize;
    let hi = ((source_start + dur_sec * ratio) * rate).ceil().max(0.0) as usize;
    let Some(plane) = pcm.planes.first() else {
        return false;
    };
    if lo >= hi || hi > plane.len() {
        return false;
    }
    let window = &plane[lo..hi];
    let silent = window
        .iter()
        .filter(|value| value.abs().is_finite() && value.abs() <= SNAPSHOT_HOLE_FLOOR)
        .count();
    silent * 20 >= window.len() * 19
}

/// 判"静音"的地板：低于它就是数字零（或残余噪声底）。
const SNAPSHOT_HOLE_FLOOR: f32 = 1e-6;
/// 判"两侧确实有信号"的门限（满幅 = 1.0）：约 −40 dBFS。
const SNAPSHOT_HOLE_SIGNAL: f32 = 0.01;
/// 短于 2 ms 的洞不可闻（48 kHz 下 96 帧），不报。
const SNAPSHOT_HOLE_MIN_FRAMES: usize = 96;
/// 长于 250 ms 的洞是正常静音（换气 / 间奏），不报。
const SNAPSHOT_HOLE_MAX_FRAMES: usize = 12_000;
/// 两侧看多远（100 ms @ 48 kHz）。
const SNAPSHOT_HOLE_LOOKAROUND: usize = 4_800;
