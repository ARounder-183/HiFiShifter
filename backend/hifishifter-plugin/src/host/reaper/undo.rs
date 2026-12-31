//! 文档共享宿主Undo调度：GUI只负责主线程API，actor在原生历史收尾前暂缓神经合成。
use super::{HostUndoBlock, NativeHost};
use crate::sync::MutexExt;
use std::collections::{HashMap, HashSet};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

#[derive(Default)]
struct State {
    block: Option<HostUndoBlock>,
    requests: HashSet<(String, u64)>,
    native_requests: HashSet<(String, u64)>,
    released: HashSet<String>,
    histories: HashSet<(String, u64)>,
    groups: HashMap<String, u32>,
    idle: Option<Instant>,
    starting: bool,
    closing: bool,
    /// 手势组在**还有在途请求**时结束了（`end_group` 撞上 `requests` 非空）。
    ///
    /// 【为什么需要记】`end_group` 那一刻块关不掉（请求还没回来），于是它把收尾
    /// 交给了心跳里的 `tick()` —— 而 `tick()` 被 `round_robin` 的预算饿着（53 条
    /// 链路轮一遍约 500 ms）。用户看到的是"撤销点迟迟不出现"。这一格让最后一笔
    /// 请求回来时**立刻**收尾，不必等心跳。
    ///
    /// 【为什么不能无条件在 `finish_request` 里收尾】非手势写入（滑块拖动）靠 150 ms
    /// 的空闲窗口把连续写入合并成一个撤销点；无条件收尾会把一次拖动拆成几十个
    /// 撤销点。
    gesture_ended_pending: bool,
    /// 下一次开块时要写进宿主撤销历史的标签（`begin_param_gesture` 设置）。
    label: Option<String>,
    /// 下一次开块（或已开着的块）是否要写一个 P_EXT 锚点。
    ///
    /// 【为什么需要它】REAPER 不会为纯插件状态改动建撤销条目（实测空块/标记脏/
    /// Undo_OnStateChange 都不行，只有 project state 真的变了才建档）。参数手势只改
    /// 插件自己的曲线，所以必须在关块前写一个可逆的最小 state change —— 就是那个
    /// 单调 token。只对参数手势置真；真正改宿主状态的块（几何、导入）不需要。
    anchor: bool,
    /// 当前块是什么时候开的（看门狗用；`None` = 没有块）。
    block_opened_at: Option<Instant>,
    /// 当前手势组是什么时候开始的（看门狗用；`None` = 没有手势）。
    gesture_started_at: Option<Instant>,
}
/// 一个手势最多能"挂着"多久（无写入、无请求）就被看门狗收尾。
///
/// 【为什么必须有上界】撤销块的生命周期此前只由"前端有没有发 end"决定，而前端在
/// `begin` 失败时**故意不发 end**（见 `withParamUndoGroup.ts`）。那块就永久开着：
/// 之后所有编辑都被并进同一个撤销点，而 `setDirty` 早已被 20 ms 心跳冲干净 ——
/// 用户按 Ctrl+Z 要么什么都不动，要么一次撤销一大堆。
const UNDO_BLOCK_MAX_IDLE: Duration = Duration::from_secs(2);
/// 一个块最长能开多久（含持续拖动的长手势）。
const UNDO_BLOCK_MAX: Duration = Duration::from_secs(8);

/// 这个块是不是该被强制关掉了。
///
/// 【为什么抽成纯函数】看门狗的全部判据就是这两个时长；把它埋进 `Instant::now()`
/// 中间就等于让"超时到底怎么算"不可测。
fn block_overdue(now: Instant, opened_at: Instant, gesture_started_at: Option<Instant>) -> bool {
    now.duration_since(opened_at) >= UNDO_BLOCK_MAX
        || gesture_started_at
            .is_some_and(|started| now.duration_since(started) >= UNDO_BLOCK_MAX_IDLE)
}

#[derive(Default)]
pub(crate) struct HostUndo {
    state: Mutex<State>,
    /// 只控制自动合成，不阻塞参数命令/flush屏障，否则宿主getState会与actor循环等待。
    pub pending: AtomicBool,
    /// 本文档的弱引用：关块之后要把"这一笔之后的权威"记进撤销日志（WP-4）。
    ///
    /// 【为什么是弱引用】`HostUndo` 就住在文档里，强引用会构成自环 —— 那份文档
    /// 永远不会被释放（时间线、参数曲线、PCM 一起泄漏）。
    document: Mutex<Option<std::sync::Weak<crate::render::document::DocumentSession>>>,
    /// 刚关掉的块留给下一拍落账的队列。
    ///
    /// 【为什么是队列而不是一格】连续两笔手势（或一笔参数手势紧接一次宿主编辑）
    /// 都可能在同一个 20 ms 节拍内关块；一格会静默覆盖前一笔，于是那一笔的参数
    /// 快照永远拿不到宿主条目。
    ///
    /// 【为什么带 `close`】关块后的宿主游标读数由 `Undo_EndBlock2` 之后立刻记下
    /// （见 `UndoBlockClose`）。落账用**这一块**的条目，不用节拍此刻读到的游标 ——
    /// 用户可能已经按了 Ctrl+Z，那个读数属于下一格。
    pending_journal: Mutex<std::collections::VecDeque<PendingJournal>>,
}

/// 一笔等待落账的宿主撤销块。
struct PendingJournal {
    /// 关块那一刻的编辑权威；拿不到时为 `None`，由节拍在不持锁处补拍。
    snapshot: Option<Arc<crate::state_channel::EditState>>,
    label: String,
    /// 关块后的宿主游标读数（见 [`super::write::UndoBlockClose`]）。
    close: Arc<super::write::UndoBlockClose>,
}
/// 一次宿主 undo 请求的 **RAII 收尾**。
///
/// 【为什么必须是 RAII】`begin_request` / `finish_request` 之间夹着真正的宿主写入
/// （建轨、导入、写字段），而那条路径上 `?` 满地都是。漏掉一次 `finish_request`
/// 的后果不是"少一次收尾"：请求表永远非空 ⇒ `HostUndo::pending` 恒真 ⇒ 自动合成
/// 被永久挂起，而且宿主那个 undo 块**再也不会关**（用户的 Ctrl+Z 会一次撤销一堆
/// 互不相干的操作）。
///
/// 【为什么它持有 `&HostUndo` 而不是 `Arc<DocumentSession>`】它只需要那一个对象；
/// 持有文档会把"收尾"与"文档还活着"绑在一起，而 Drop 完全可能发生在文档关闭之后。
pub(crate) struct UndoRequestGuard<'a> {
    undo: &'a HostUndo,
    view: String,
    id: u64,
}

impl<'a> UndoRequestGuard<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin(
        undo: &'a HostUndo,
        view: &str,
        id: u64,
        checkpoint: bool,
        native: bool,
        anchor: bool,
        host: &Arc<NativeHost>,
        authorized: &impl Fn() -> bool,
    ) -> Result<Self, String> {
        undo.begin_request(view, id, checkpoint, native, anchor, host, authorized)?;
        Ok(Self {
            undo,
            view: view.to_owned(),
            id,
        })
    }
}

impl Drop for UndoRequestGuard<'_> {
    fn drop(&mut self) {
        self.undo.finish_request(&self.view, self.id);
    }
}

impl HostUndo {
    /// 关闭一个宿主撤销块。**这是唯一的关块出口。**
    ///
    /// 【关块前**不再**冲刷 `setDirty`】旧实现在这里给全部 105 条链路各发一次
    /// `setDirty`，换来 0 次 `getState` —— 宿主不会在 `Undo_EndBlock2` 那一刻为我们取
    /// 组件状态。工程脏标记改由 `DocumentSession::note_project_dirty()` 在发布之后
    /// 声明一次（见方案 WP-9），与关块无关。
    ///
    /// 【关块这一刻仍然要留一份权威快照】宿主不会替我们保存曲线，所以曲线必须由插件
    /// 自己保管；关块时的权威就是"这一笔之后"的状态。
    /// 本文档的强引用（弱引用已失效时返回 `None`）。
    fn document(&self) -> Option<Arc<crate::render::document::DocumentSession>> {
        self.document
            .lock_or_recover()
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
    }

    /// 绑定本文档 —— 关块之后撤销日志要靠它落账（见 `pending_journal`）。
    pub(crate) fn attach(&self, document: &Arc<crate::render::document::DocumentSession>) {
        *self.document.lock_or_recover() = Some(Arc::downgrade(document));
    }

    /// 取走"刚关掉的那一笔"，交给下一拍落账。
    ///
    /// 【为什么这里还要补拍】关块那一刻可能拿不到编辑权威（见 `deferred_journal`）。
    /// 宿主节拍**不持任何文档锁**，所以同样的 `try_lock` 在这里几乎必然成功。
    pub(crate) fn take_pending_journal(
        &self,
    ) -> Option<(
        Arc<crate::state_channel::EditState>,
        String,
        Option<super::write::UndoReading>,
    )> {
        let mut queue = self.pending_journal.lock_or_recover();
        let front = queue.front_mut()?;
        // 块还没关（排队到宿主线程）⇒ 等。
        let cursor = front.close.reading()?;
        if front.snapshot.is_none() {
            // 关块时拿不到编辑权威（持锁命令尾部）：在节拍上补拍。
            let snapshot = self
                .document()
                .and_then(|document| document.snapshot_edit_state());
            let snapshot = snapshot?;
            front.snapshot = Some(snapshot);
        }
        let entry = queue.pop_front()?;
        Some((entry.snapshot?, entry.label, cursor))
    }

    /// 这一拍既没有块自己的游标、也读不到当前游标 ⇒ 把账还回去。
    pub(crate) fn restore_pending_journal(
        &self,
        snapshot: Arc<crate::state_channel::EditState>,
        label: String,
    ) {
        self.pending_journal
            .lock_or_recover()
            .push_front(PendingJournal {
                snapshot: Some(snapshot),
                label,
                close: super::write::UndoBlockClose::closed(None),
            });
    }

    fn close_block(&self, block: HostUndoBlock) {
        // 【冲刷已经搬进 `NativeHost::end_project_undo`】那是 `(write.end)` 的**唯一**
        // 调用点，也是宿主真正决定"要不要把我们的状态写进撤销点"的那一刻。放在这里
        // 只覆盖"就地关块"这一条路径，而队列路径（`Drop` 在别的线程上）会绕过它 ——
        // 现场那 16 次 `nothing to flush` 里有一半就是那么来的。
        //
        // 【WP-4：在这里给撤销日志留一笔】宿主不会替我们保存参数曲线（实测
        // `Undo_EndBlock2` 在 53 个实例存活时只要 4–5 ms，它没有碰任何插件），所以
        // 曲线必须由插件自己保管。关块这一刻的权威就是"这一笔之后"的状态；快照
        // 必须在这里取 —— 块一关，下一次编辑就会改它。
        if let Some(document) = self.document() {
            let label = block.label().unwrap_or_default().to_owned();
            let close = block.close_state();
            // 【必须是 try_lock】这条路径可能在"已经持有编辑权威"的命令尾部跑
            // （`UndoRequestGuard` 的析构点就在那里），而 `std::sync::Mutex` 不可重入 ——
            // 就地阻塞取锁就是一次自锁。拿不到时记 None，由节拍补拍。
            let snapshot = document.snapshot_edit_state();
            self.pending_journal
                .lock_or_recover()
                .push_back(PendingJournal {
                    snapshot,
                    label,
                    close,
                });
        }
        drop(block);
    }

    /// 记下"下一次开块时用的标签"。
    ///
    /// 【为什么是"下一次"而不是"当前块"】标签只能在 `Undo_EndBlock2` 时给出，
    /// 而块是在第一次真实写入时开的。手势开始时块可能还没开（空手势不该产生
    /// 撤销记录），所以标签必须先存着，等块真的开了再跟着块走。
    pub(crate) fn set_label(&self, label: &str) {
        let mut state = self.state.lock_or_recover();
        state.label = Some(label.to_owned());
    }

    /// Mark the currently open request block as needing a P_EXT anchor. MCP
    /// calls begin_request before validation and only marks after a successful
    /// commit, so a rejected edit never creates an empty host undo entry.
    pub(crate) fn mark_active_anchor(&self) {
        let mut state = self.state.lock_or_recover();
        state.anchor = true;
        if let Some(block) = state.block.as_mut() {
            block.mark_anchor();
        }
    }

    /// 此刻是不是"正在关块"（`Undo_EndBlock2` 正在触发 `getState`）。
    pub(crate) fn is_closing_block(&self) -> bool {
        // 【两个来源缺一不可】`closing` 覆盖"我们自己正在收尾"的那几条路径；
        // `undo_block_is_closing()` 覆盖**真正**的 `Undo_EndBlock2` —— 它可能由宿主
        // 线程上的队列（`drain_undo_ends`）发起，那时 `closing` 早已复位。
        self.state.lock_or_recover().closing || crate::host::reaper::write::undo_block_is_closing()
    }

    /// 开一层手势组。`anchor` 为真表示这一组只改插件自己的状态（参数曲线），
    /// 宿主不会为它建撤销条目，关块前必须写一个 P_EXT 锚点让宿主“看见”这一步。
    pub(crate) fn begin_group(&self, view: &str, anchor: bool) {
        // 【新组 = 新手势】上一笔单命令编辑可能还留在 150 ms 空闲窗口里（组与请求都
        // 已清空，只剩一个块）。若不在这里先关掉它，新组的第一笔写入会并进那个块：
        // 两笔手势在宿主栈上只剩一个条目，撤销一次会同时退掉两件事。
        let idle_block = {
            let mut state = self.state.lock_or_recover();
            if state.block.is_some()
                && state.groups.is_empty()
                && state.requests.is_empty()
                && !state.starting
                && !state.closing
            {
                state.idle = None;
                state.block_opened_at = None;
                state.gesture_started_at = None;
                state.anchor = false;
                state.closing = true;
                state.block.take()
            } else {
                None
            }
        };
        if let Some(block) = idle_block {
            self.close_block(block);
            let mut state = self.state.lock_or_recover();
            state.closing = false;
            self.pending
                .store(!state.histories.is_empty(), Ordering::Release);
        }
        let mut state = self.state.lock_or_recover();
        *state.groups.entry(view.into()).or_default() += 1;
        state.idle = None;
        if state.gesture_started_at.is_none() {
            state.gesture_started_at = Some(Instant::now());
        }
        if anchor {
            state.anchor = true;
            // 块已经开着（上一笔的非参数编辑还在 150 ms 空闲窗口里）：
            // 锚点必须贴到那个块上，否则这一次手势会与上一笔合并且永远没有条目。
            if let Some(block) = state.block.as_mut() {
                block.mark_anchor();
            }
        }
    }
    pub(crate) fn end_group(&self, view: &str) {
        {
            let mut state = self.state.lock_or_recover();
            if let Some(depth) = state.groups.get_mut(view) {
                *depth = depth.saturating_sub(1);
                if *depth == 0 {
                    state.groups.remove(view);
                }
            }
            // 手势结束 ⇒ 没被用掉的标签作废（否则会贴到下一次无关的写入上）。
            // 【只在**最外层**作废】嵌套组（一次手势内部再包一层"这一小段是一个
            // 操作"）里内层先结束，此时外层还没开块 —— 在这里清标签等于把整次手势
            // 的名字丢掉，宿主撤销栈里只剩一句 `HiFiShifter`。
            if state.groups.is_empty() {
                state.label = None;
                state.anchor = false;
                state.gesture_started_at = None;
            }
            // 【还有在途请求就交给最后那一笔】此刻关不掉块，但"手势已经结束"这件事
            // 必须记住：否则收尾要等心跳，而心跳被预算饿着。
            state.gesture_ended_pending = state.groups.is_empty() && !state.requests.is_empty();
        }
        self.finish_if_idle(false);
    }
    /// 新检查点先收尾上次非分组操作；分块尾笔checkpoint=false留在同一150ms批次中。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_request(
        &self,
        view: &str,
        id: u64,
        checkpoint: bool,
        native: bool,
        anchor: bool,
        host: &Arc<NativeHost>,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        // 【先把上一个块在别的线程上排下的"结束请求"兑现】那些块是 `Drop` 在非宿主
        // 线程上排队的（见 `HostUndoBlock::drop`）。这里正是"马上要开新块"的时刻：
        // 不先关掉它们，宿主会把新编辑并进那个还开着的块里。
        host.drain_undo_ends();
        if checkpoint {
            self.finish_if_idle(false);
        }
        self.state.lock_or_recover().gesture_ended_pending = false;
        let start = {
            let mut state = self.state.lock_or_recover();
            if state.starting || state.closing {
                return Err("host undo reentry while starting/closing block".into());
            }
            if state.requests.len() >= 128 || !state.requests.insert((view.into(), id)) {
                return Err("host undo request budget/identity rejected".into());
            }
            if native {
                state.native_requests.insert((view.into(), id));
            }
            state.idle = None;
            // 【硬约束】checkpoint:false 的契约是「并入当前还开着的块」。没有块却照常
            // 放行，这次写入就落在宿主历史之外（永远撤不回）。这里拒绝，而不是悄悄
            // 替它开块 —— 那会让调用方以为自己在一组里，撤销边界却不是它要的。
            if !checkpoint && state.block.is_none() {
                state.requests.remove(&(view.into(), id));
                state.native_requests.remove(&(view.into(), id));
                return Err("checkpoint:false without an open undo block".into());
            }
            let start = state.block.is_none();
            if start {
                state.starting = true;
            }
            // 参数写入命令（没有显式 begin_undo_group 的单命令手势）也要锚点。
            if anchor {
                state.anchor = true;
                if let Some(block) = state.block.as_mut() {
                    block.mark_anchor();
                }
            }
            let label = if start { state.label.take() } else { None };
            let anchor = if start {
                std::mem::take(&mut state.anchor)
            } else {
                false
            };
            (start, label, anchor)
        };
        let (start, label, anchor) = start;
        if start {
            // 【WP-4：块开之前抓一份基线】"撤销掉第一笔"要回到的是编辑**之前**的那一份，
            // 而关块时权威已经是编辑之后的。只有这一刻还拿得到它。
            // 抓不抓由文档决定（日志已经有基线时不必再抓）。
            if let Some(document) = self.document() {
                document.note_undo_block_open();
            }
            self.pending.store(true, Ordering::Release);
            let block = host.begin_project_undo(authorized, label, anchor);
            let mut state = self.state.lock_or_recover();
            state.starting = false;
            // 【与 `close()` 的竞争必须在这里收口】`begin_project_undo` 会投递到宿主
            // 线程并原地等它 —— 这段时间里 `close()` 完全可能跑完（它会把
            // `closing` 置真并收尾所有在途请求）。旧实现拿到锁之后直接
            // `state.block = Some(block)`，于是块被装回一个**已经收尾过**的状态里，
            // 再也没有任何路径会去关它 ⇒ 宿主 Undo 块永久开着。
            match block {
                Ok(block) => {
                    if state.closing {
                        drop(state);
                        // 丢掉这个块会跑 `HostUndoBlock::drop`，它负责真的把块结束掉。
                        self.close_block(block);
                        return Err("host undo closed while a block was starting".into());
                    }
                    state.block = Some(block);
                    state.block_opened_at = Some(Instant::now());
                }
                Err(error) => {
                    state.requests.remove(&(view.into(), id));
                    state.native_requests.remove(&(view.into(), id));
                    // 块没开成：锚点标记还回去，下一笔仍属于同一手势。
                    state.anchor |= anchor;
                    self.pending
                        .store(!state.histories.is_empty(), Ordering::Release);
                    if state.closing {
                        return Err("host undo closed while a block was starting".into());
                    }
                    return Err(error);
                }
            }
        }
        Ok(())
    }
    pub(crate) fn finish_request(&self, view: &str, id: u64) {
        let mut state = self.state.lock_or_recover();
        state.requests.remove(&(view.into(), id));
        state.native_requests.remove(&(view.into(), id));
        if state.requests.is_empty() {
            state.idle = Some(Instant::now() + Duration::from_millis(150));
        }
        let released = state.released.contains(view);
        if !state.requests.iter().any(|(owner, _)| owner == view) {
            state.released.remove(view);
        }
        // 【手势已结束且这是最后一笔】立刻收尾，不等心跳（见 `gesture_ended_pending`）。
        let close_gesture = state.gesture_ended_pending && state.requests.is_empty();
        if close_gesture {
            state.gesture_ended_pending = false;
        }
        drop(state);
        if released || close_gesture {
            self.finish_if_idle(false);
        }
    }
    /// UI timer收尾时不持Mutex调用宿主；pending到Undo_EndBlock2返回后才撤销。
    pub(crate) fn tick(&self) {
        self.close_overdue_block();
        self.finish_if_idle(true);
    }

    /// 到点就强制关块，并把还挂着的手势组一并清掉。
    ///
    /// 【为什么要清 groups】`finish_if_idle` 的早退条件里就有"还有手势组"——那是
    /// 对的（正常手势不该被 150 ms 空闲窗口拆开），但一个**再也不会有 end** 的手势
    /// 组会让它永久拒绝。看门狗的语义正是"这个手势已经不算数了"。
    fn close_overdue_block(&self) {
        let block = {
            let mut state = self.state.lock_or_recover();
            let Some(opened_at) = state.block_opened_at else {
                return;
            };
            if state.starting || state.closing {
                return;
            }
            if !block_overdue(Instant::now(), opened_at, state.gesture_started_at) {
                return;
            }
            state.groups.clear();
            state.gesture_started_at = None;
            state.block_opened_at = None;
            state.gesture_ended_pending = false;
            state.anchor = false;
            state.closing = state.block.is_some();
            state.block.take()
        };
        if let Some(block) = block {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "undo.block.watchdog",
                format_args!(
                    "[undo] closing an undo block that outlived its gesture                      (max idle {}s / max {}s); the next edits must not merge into it",
                    UNDO_BLOCK_MAX_IDLE.as_secs(),
                    UNDO_BLOCK_MAX.as_secs()
                ),
            );
            self.close_block(block);
            let mut state = self.state.lock_or_recover();
            state.closing = false;
            self.pending
                .store(!state.histories.is_empty(), Ordering::Release);
        }
    }
    /// Ctrl+Z先等已入队写入的响应，再结束活动手势组；返回false表示尚有在途请求。
    pub(crate) fn finish_for_history(&self) -> bool {
        {
            let mut state = self.state.lock_or_recover();
            if state.starting || state.closing || !state.requests.is_empty() {
                return false;
            }
            state.groups.clear();
            state.anchor = false;
        }
        self.finish_if_idle(false);
        true
    }
    pub(crate) fn finish_if_idle(&self, wait_deadline: bool) {
        let block = {
            let mut state = self.state.lock_or_recover();
            if state.starting
                || state.closing
                || !state.requests.is_empty()
                || !state.groups.is_empty()
                || wait_deadline && state.idle.is_none_or(|deadline| deadline > Instant::now())
            {
                return;
            }
            state.idle = None;
            let block = state.block.take();
            state.closing = block.is_some();
            if block.is_some() {
                state.block_opened_at = None;
                state.gesture_started_at = None;
            }
            // 块已经关掉 ⇒ "手势等着收尾"这件事自然作废。
            if block.is_some() {
                state.gesture_ended_pending = false;
            }
            block
        };
        if let Some(block) = block {
            self.close_block(block);
            let mut state = self.state.lock_or_recover();
            state.closing = false;
            self.pending
                .store(!state.histories.is_empty(), Ordering::Release);
        }
    }
    pub(crate) fn begin_history(&self, view: &str, id: u64) -> Result<(), String> {
        let mut state = self.state.lock_or_recover();
        if state.histories.len() >= 32 || !state.histories.insert((view.into(), id)) {
            return Err("host history request budget/identity rejected".into());
        }
        self.pending.store(true, Ordering::Release);
        Ok(())
    }
    pub(crate) fn finish_history(&self, view: &str, id: u64) {
        let mut state = self.state.lock_or_recover();
        state.histories.remove(&(view.into(), id));
        self.pending.store(
            state.block.is_some() || state.starting || state.closing || !state.histories.is_empty(),
            Ordering::Release,
        );
    }
    /// 窗口关闭不能遗留整个工程的Undo组；已排队参数尾笔由getState的actor屏障保存。
    pub(crate) fn release_view(&self, view: &str) {
        {
            let mut state = self.state.lock_or_recover();
            state.groups.remove(view);
            let native = state
                .native_requests
                .iter()
                .filter(|(owner, _)| owner == view)
                .cloned()
                .collect::<HashSet<_>>();
            state
                .requests
                .retain(|(owner, id)| owner != view || native.contains(&(owner.clone(), *id)));
            if !native.is_empty() {
                state.released.insert(view.into());
            }
            state.histories.retain(|(owner, _)| owner != view);
        }
        self.finish_if_idle(false);
        let state = self.state.lock_or_recover();
        self.pending.store(
            state.block.is_some() || state.starting || state.closing || !state.histories.is_empty(),
            Ordering::Release,
        );
    }
    pub(crate) fn close(&self) {
        let block = {
            let mut state = self.state.lock_or_recover();
            state.groups.clear();
            state.anchor = false;
            state.requests.clear();
            state.native_requests.clear();
            state.released.clear();
            state.histories.clear();
            state.idle = None;
            state.closing = true;
            state.block.take()
        };
        if let Some(block) = block {
            self.close_block(block);
        }
        self.pending.store(false, Ordering::Release);
        self.state.lock_or_recover().closing = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 一次多块参数提交/显式几何组只有一个原生Undo块，收尾回调期间pending仍有效。
    #[test]
    fn host_history_groups_chunks_and_closes_outside_mutex() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = Arc::new(fixture.client());
        let undo = Arc::new(HostUndo::default());
        undo.begin_group("view", false);
        undo.begin_request("view", 1, true, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 1);
        undo.begin_request("view", 2, false, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 2);
        let checked = undo.clone();
        *fixture.hook.borrow_mut() = Some((
            "undo-end".into(),
            Box::new(move || {
                assert!(checked.pending.load(Ordering::Acquire));
                assert!(
                    checked.state.try_lock().is_ok(),
                    "调用宿主End不能持有自身mutex"
                );
                // 【T-12】`Undo_EndBlock2` 期间 `is_closing_block()` 必须为真：宿主会
                // 同步回调 `getState`，而那时的载荷必须是**文档级**完整快照。
                // 这条判据此前只在 `HostUndo::close()`（会话销毁）里成立。
                assert!(
                    checked.is_closing_block(),
                    "Undo_EndBlock2 期间必须报告 closing（否则撤销点里只有实例作用域的快照）"
                );
            }),
        ));
        undo.end_group("view");
        assert!(!undo.pending.load(Ordering::Acquire));
        let calls = fixture.calls();
        assert_eq!(
            calls.iter().filter(|s| s.as_str() == "undo-begin").count(),
            1
        );
        assert_eq!(calls.iter().filter(|s| s.as_str() == "undo-end").count(), 1);
        let snapshot = host.project_history(&|| true).unwrap();
        assert_eq!(snapshot["undoDepth"], 1);
        assert!(host.history_jump(false, &|| true).unwrap());
        assert_eq!(host.project_history(&|| true).unwrap()["redoDepth"], 1);
        host.history_jump_to(1, &|| true).unwrap();
        assert_eq!(host.project_history(&|| true).unwrap()["position"], 1);
    }
    /// 【硬约束】`checkpoint:false` 的契约是「并入还开着的块」。没有块时必须
    /// 拒绝，而不是自己开一个新块 —— 那会让这次写入变成一条独立的宿主撤销步
    /// （自动交叉淡化被写成一步的根因，见 WP-3）。
    #[test]
    fn checkpoint_false_without_an_open_block_is_rejected() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = Arc::new(fixture.client());
        let undo = HostUndo::default();

        let error = undo
            .begin_request("view", 1, false, false, false, &host, &|| true)
            .unwrap_err();
        assert!(
            error.contains("checkpoint:false without an open undo block"),
            "{error}"
        );
        assert!(
            !fixture.calls().iter().any(|call| call == "undo-begin"),
            "被拒绝的请求不得开宿主撤销块"
        );
        {
            let state = undo.state.lock_or_recover();
            assert!(state.block.is_none());
            assert!(state.requests.is_empty(), "被拒绝的请求必须从在途表里移除");
            assert!(state.native_requests.is_empty());
        }

        // 开块之后同一个 checkpoint:false 才合法：并入当前块，不得再开第二个。
        undo.begin_request("view", 1, true, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 1);
        undo.begin_request("view", 2, false, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 2);
        assert_eq!(
            fixture
                .calls()
                .iter()
                .filter(|call| call.as_str() == "undo-begin")
                .count(),
            1,
            "checkpoint:false 不得再开一个块"
        );
    }

    /// 新组必须先关掉上一笔留在空闲窗口里的块，否则两笔手势会合并成一个宿主条目。
    #[test]
    fn a_new_group_closes_a_lingering_idle_block() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = Arc::new(fixture.client());
        let undo = HostUndo::default();
        // 第一笔单命令编辑：没有显式组，完成后块留在 150 ms 空闲窗口里。
        undo.begin_request("view", 1, true, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 1);
        assert!(
            undo.state.lock_or_recover().block.is_some(),
            "前提：第一笔的块仍开着"
        );
        // 新参数手势：begin_group 必须先关掉旧块，再开自己的块。
        undo.begin_group("view", true);
        undo.begin_request("view", 2, true, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 2);
        undo.end_group("view");
        let calls = fixture.calls();
        assert_eq!(
            calls.iter().filter(|call| *call == "undo-begin").count(),
            2,
            "two gestures must be two host undo blocks"
        );
        assert_eq!(calls.iter().filter(|call| *call == "undo-end").count(), 2);
        assert_eq!(
            host.project_history(&|| true).unwrap()["undoDepth"],
            2,
            "one host entry per gesture"
        );
    }

    /// 插件创建的撤销条目要有真实时间；宿主自己的条目没有时间，读作 `null`（**不是 0**，
    /// 否则前端 `new Date(0)` 会显示 1970 —— 这正是此前的报障）。
    #[test]
    fn plugin_created_entries_get_a_timestamp_and_host_entries_stay_null() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = Arc::new(fixture.client());
        let undo = Arc::new(HostUndo::default());

        // 宿主自带的第 0 条（"Initial state"）没有时间。
        let before = host.project_history(&|| true).unwrap();
        assert!(before["records"][0]["atMs"].is_null(), "{before}");
        assert_eq!(before["backend"], "host");

        undo.begin_request("view", 1, true, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 1);
        undo.finish_if_idle(false);

        let after = host.project_history(&|| true).unwrap();
        // 新条目（索引 1）由本插件创建 ⇒ 有真实时间；索引 0 仍是 null。
        let created = after["records"][1]["atMs"]
            .as_u64()
            .expect("plugin entry has a time");
        assert!(created > 0, "{after}");
        assert!(after["records"][0]["atMs"].is_null(), "{after}");
    }

    /// 关闭UI发生在原生setter内部时，不能提前结束Undo让余下setter落到历史之外。
    #[test]
    fn host_history_view_close_waits_for_native_writer_but_releases_queued_actor_tail() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = Arc::new(fixture.client());
        let undo = HostUndo::default();
        undo.begin_request("view", 1, true, true, false, &host, &|| true)
            .unwrap();
        undo.release_view("view");
        assert!(undo.pending.load(Ordering::Acquire));
        assert!(!fixture.calls().contains(&"undo-end".into()));
        undo.finish_request("view", 1);
        assert!(!undo.pending.load(Ordering::Acquire));
        undo.begin_request("other", 2, true, false, false, &host, &|| true)
            .unwrap();
        undo.release_view("other");
        assert!(!undo.pending.load(Ordering::Acquire));
        assert_eq!(host.project_history(&|| true).unwrap()["undoDepth"], 2);
    }
    /// 宿主getState使用的flush屏障在Undo打开期间仍能执行；只有自动重推理被延后。
    #[test]
    fn host_history_pending_defers_automatic_apply_not_editor_commands_or_flush() {
        let (model, owner, _id) = crate::editor::session::tests::fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = Arc::new(fixture.client());
        let (reply, rx) = std::sync::mpsc::channel();
        let (events, _) = std::sync::mpsc::sync_channel(32);
        let sink = crate::editor::session::UiSink {
            view_id: "history-actor".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let call = |id, command: &str, args| {
            editor
                .enqueue(crate::editor::session::UiRequest {
                    id,
                    command: command.into(),
                    args,
                    sink: sink.clone(),
                    link: None,
                })
                .unwrap();
            let response: serde_json::Value = rx.recv_timeout(Duration::from_secs(3)).unwrap();
            assert_eq!(response["ok"], true, "{response}");
            response["value"].clone()
        };
        let timeline = call(1, "get_timeline_state", serde_json::json!({}));
        document
            .host_undo
            .begin_request("history-actor", 2, true, false, false, &host, &|| {
                document.is_alive()
            })
            .unwrap();
        call(
            2,
            "__test_set_host_track_state",
            serde_json::json!({"trackId":timeline["tracks"][0]["id"],"volume":0.5}),
        );
        std::thread::sleep(Duration::from_millis(250));
        let state = call(3, "plugin_get_apply_state", serde_json::json!({}));
        assert_eq!(state["generation"], 1);
        assert_eq!(state["applied_generation"], 0);
        editor.flush().unwrap();
        document.host_undo.finish_request("history-actor", 2);
        assert!(document.host_undo.finish_for_history());
        assert!(!document.host_undo.pending.load(Ordering::Acquire));
        document.close();
    }
}

#[cfg(test)]
mod gesture_label_tests {
    use super::*;

    /// 手势组必须让块一直开着：组没结束时 `finish_if_idle` 不得关块。
    #[test]
    fn an_open_group_keeps_the_undo_block_from_closing() {
        let undo = HostUndo::default();
        undo.begin_group("view-1", false);
        undo.begin_group("view-1", false);
        undo.end_group("view-1");
        // 深度还剩 1 ⇒ 组仍然开着。
        assert!(
            !undo.state.lock_or_recover().groups.is_empty(),
            "嵌套手势只关掉一层时组必须仍然开着"
        );
        undo.end_group("view-1");
        assert!(
            undo.state.lock_or_recover().groups.is_empty(),
            "两层都关掉之后组才结束"
        );
    }

    /// **手势在还有在途请求时结束 ⇒ 最后一笔回来就收尾**（第五轮 P2）。
    ///
    /// 【回归对象】`end_group` 那一刻块关不掉（请求还没回来），旧实现把收尾留给心跳里
    /// 的 `tick()` —— 而 `tick()` 被 `round_robin` 的预算饿着（53 条链路轮一遍约
    /// 500 ms）。用户看到的是"撤销点迟迟不出现"，而这段时间里后续写入会被并进同一个块。
    #[test]
    fn a_gesture_that_ends_with_a_request_in_flight_closes_on_the_last_one() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = Arc::new(fixture.client());
        let undo = HostUndo::default();
        undo.begin_group("view", false);
        undo.begin_request("view", 1, true, false, false, &host, &|| true)
            .unwrap();
        undo.begin_request("view", 2, false, false, false, &host, &|| true)
            .unwrap();
        // 手势在请求还在飞的时候结束：块必须还开着。
        undo.end_group("view");
        assert!(
            !fixture.calls().contains(&"undo-end".to_string()),
            "请求未回时不得关块"
        );
        undo.finish_request("view", 1);
        assert!(
            !fixture.calls().contains(&"undo-end".to_string()),
            "还有一笔在途，块必须继续开着"
        );
        undo.finish_request("view", 2);
        assert_eq!(
            fixture
                .calls()
                .iter()
                .filter(|call| call.as_str() == "undo-end")
                .count(),
            1,
            "最后一笔回来必须当场收尾，不能等心跳"
        );
        assert!(!undo.pending.load(Ordering::Acquire));
    }

    /// 非手势写入仍然走 150 ms 空闲窗口：一次拖动不能被拆成几十个撤销点。
    #[test]
    fn a_plain_write_keeps_the_idle_batch_window() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = Arc::new(fixture.client());
        let undo = HostUndo::default();
        undo.begin_request("view", 1, true, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 1);
        assert!(
            !fixture.calls().contains(&"undo-end".to_string()),
            "非手势写入必须留着空闲窗口，等下一笔"
        );
        undo.tick();
        assert!(
            !fixture.calls().contains(&"undo-end".to_string()),
            "窗口未到不得收尾"
        );
        std::thread::sleep(Duration::from_millis(180));
        undo.tick();
        assert_eq!(
            fixture
                .calls()
                .iter()
                .filter(|call| call.as_str() == "undo-end")
                .count(),
            1,
            "窗口过后心跳必须收尾"
        );
    }

    /// **不变量：撤销块的寿命有上界。**
    ///
    /// 【为什么钉死】块的生命周期此前只由"前端有没有发 end"决定，而开组失败时前端
    /// 故意不发 end —— 那块就永久开着，之后所有编辑并进同一个撤销点。看门狗是唯一
    /// 的兜底，它的判据必须可测（纯函数），不能埋在 `Instant::now()` 里。
    #[test]
    fn an_undo_block_outlives_its_gesture_only_up_to_a_bound() {
        let opened = Instant::now();
        // 刚开：不算超时。
        assert!(!block_overdue(opened, opened, Some(opened)));
        // 手势挂着超过空闲上界：超时（哪怕块本身还很新）。
        assert!(block_overdue(
            opened + UNDO_BLOCK_MAX_IDLE,
            opened,
            Some(opened)
        ));
        // 没有手势（纯写入）时只看块的总寿命。
        assert!(!block_overdue(opened + UNDO_BLOCK_MAX_IDLE, opened, None));
        assert!(block_overdue(opened + UNDO_BLOCK_MAX, opened, None));
    }
    /// 标签只贴到**下一块**上；手势结束会把没用掉的标签作废。
    ///
    /// 【为什么必须作废】标签是"这一次手势叫什么"。空手势（用户点了一下没改）
    /// 不该留下撤销记录，也不该把自己的名字留给下一次无关的写入 —— 否则宿主
    /// 撤销历史里会出现一条叫"参数曲线"、内容却是别的操作的记录。
    #[test]
    fn a_label_is_dropped_when_the_gesture_ends_without_a_write() {
        let undo = HostUndo::default();
        undo.set_label("param_curve");
        undo.begin_group("view-1", false);
        assert_eq!(
            undo.state.lock_or_recover().label.as_deref(),
            Some("param_curve"),
            "开组期间标签必须还留着（块要等第一次写入才开）"
        );
        undo.end_group("view-1");
        assert!(
            undo.state.lock_or_recover().label.is_none(),
            "空手势结束时标签必须作废"
        );
    }

    /// 参数手势的宿主块必须在 `Undo_EndBlock2` 之前写一个 P_EXT 锚点。
    ///
    /// 【为什么】REAPER 只认 project state 变化（空块不建档）；参数手势只改插件
    /// 权威。没有这个锚点，宿主撤销栈上就没有这一笔 —— 这就是 R2.1 的修复。
    #[test]
    fn a_parameter_gesture_writes_an_anchor_between_begin_and_end() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let undo = HostUndo::default();
        undo.begin_group("view", true);
        undo.begin_request("view", 1, true, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 1);
        undo.end_group("view");
        let calls = fixture.calls();
        let begin = calls
            .iter()
            .position(|call| call == "undo-begin")
            .expect("undo-begin");
        let anchor = calls
            .iter()
            .position(|call| call.starts_with("undo-anchor:"))
            .expect("P_EXT anchor write");
        let end = calls
            .iter()
            .position(|call| call == "undo-end")
            .expect("undo-end");
        assert!(begin < anchor, "anchor must be written inside the block");
        assert!(anchor < end, "anchor must be written before EndBlock2");
    }

    /// 两笔参数手势 ⇒ 两个真实宿主条目、两个锚点、游标各前进一格。
    #[test]
    fn two_parameter_gestures_leave_two_host_entries() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let undo = HostUndo::default();
        let before = host.undo_cursor(&|| true).expect("mock undo cursor");
        for id in 1..=2u64 {
            undo.begin_group("view", true);
            undo.begin_request("view", id, true, false, false, &host, &|| true)
                .unwrap();
            undo.finish_request("view", id);
            undo.end_group("view");
        }
        let calls = fixture.calls();
        assert_eq!(calls.iter().filter(|call| *call == "undo-begin").count(), 2);
        assert_eq!(calls.iter().filter(|call| *call == "undo-end").count(), 2);
        assert_eq!(
            calls
                .iter()
                .filter(|call| call.starts_with("undo-anchor:"))
                .count(),
            2,
            "each gesture needs its own anchor"
        );
        let after = host.undo_cursor(&|| true).expect("mock undo cursor");
        assert!(
            after.entry > before.entry,
            "the host cursor must advance once per gesture: {before:?} -> {after:?}"
        );
        assert_eq!(host.project_history(&|| true).unwrap()["undoDepth"], 2);
    }

    /// 不带锚点的块（真正改宿主状态的编辑）不得多写 P_EXT。
    #[test]
    fn a_non_parameter_block_does_not_write_an_anchor() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let undo = HostUndo::default();
        undo.begin_request("view", 1, true, false, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 1);
        undo.finish_if_idle(false);
        let calls = fixture.calls();
        assert!(
            !calls.iter().any(|call| call.starts_with("undo-anchor:")),
            "a host-state edit already creates its own undo entry"
        );
    }
}
