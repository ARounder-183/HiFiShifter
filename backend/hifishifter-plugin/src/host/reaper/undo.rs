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
    /// 关块时**拿不到**编辑权威的标签（见 `close_block` 与 `deferred_journal`）。
    ///
    /// 【为什么会拿不到】关块可能发生在"已经持有编辑权威"的命令尾部：
    /// `UndoRequestGuard` 就在那类函数的末尾析构，而 `std::sync::Mutex` 不可重入。
    /// 那一刻不能阻塞取锁（会自锁），于是先记下标签，由宿主节拍在**不持锁**的
    /// 上下文里补拍。
    deferred_journal: Mutex<Option<String>>,
    /// 刚关掉的块留给下一拍落账的 `(关块时的权威, 标签)`。
    ///
    /// 【为什么不在关块时就写日志】条目索引要等 `Undo_EndBlock2` 之后才存在，而
    /// 关块可能被排到宿主线程的队列上（`Drop` 在别的线程）。下一拍由宿主线程读
    /// 游标再落账，两条路径（就地 / 队列）得到同一个结果。
    pending_journal: Mutex<Option<(Arc<crate::state_channel::EditState>, String)>>,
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
    pub(crate) fn begin(
        undo: &'a HostUndo,
        view: &str,
        id: u64,
        checkpoint: bool,
        native: bool,
        host: &Arc<NativeHost>,
        authorized: &impl Fn() -> bool,
    ) -> Result<Self, String> {
        undo.begin_request(view, id, checkpoint, native, host, authorized)?;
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

/// 关块之前冲刷 `setDirty` —— **撤销点里有没有我们的状态，全看这一步**。
///
/// 【为什么必须在关块之前】宿主在 `Undo_EndBlock2` 那一刻决定要不要把本插件的组件
/// 状态写进撤销点，判据就是我们有没有声明脏（`IComponentHandler2::setDirty`）。
/// 旧实现把冲刷留在 20 ms 心跳里，而块是**同步**关的 —— "先关块、后标脏"于是成了
/// 常态，撤销点里因此从来没有我们的状态：Ctrl+Z 之后参数线纹丝不动（现场 E4：
/// 19 分钟 0 次 `setDirty`）。
///
/// 【只允许在宿主线程调用】`setDirty` 是宿主 UI 线程上的回调。不在宿主线程的调用方
/// 由 `HostUndo::close_block` 交给队列，见那里的说明。
pub(crate) fn flush_before_block_close() {
    let (flushed, links) = crate::editor::routing::flush_all_dirty();
    // 【心跳已经把标记冲干净了 —— 那就再声明一次】`setDirty` 是**事件**，不是电平：
    // 20 ms 心跳在手势进行中把它冲掉几十次，等到块真的要关时 `dirty` 早已是 false。
    // 于是宿主从来没在 `Undo_EndBlock2` 那一刻被告知"这个组件变了"，撤销点里因此
    // 没有我们的状态。见 `EditorLink::declare_dirty`。
    let (redeclared, _) = if flushed == 0 {
        crate::editor::routing::force_all_dirty()
    } else {
        (0, 0)
    };
    if flushed == 0 && redeclared > 0 {
        log::info!(
            "[undo] block closed: re-declared dirty on {redeclared}/{links} link(s) before Undo_EndBlock2"
        );
        return;
    }
    if flushed > 0 {
        // 【Info 不设限】它一个手势最多一条：只有"这个撤销点真的带上了我们的状态"
        // 才走到这里。它正是症状二的正面读数，值得留在默认级别里。
        log::info!(
            "[undo] block closed: flushed={flushed}/{links} dirty link(s) before Undo_EndBlock2"
        );
    } else {
        // 【0 是稳态】稳态下它每个手势都会出现一次（拖动期间每 150 ms 一次），
        // 属于高频跟踪：默认级别下不该出现，调到 High 才看。
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Debug,
            "undo.block-close",
            format_args!(
                "[undo] block closed: nothing to flush ({links} link(s)) before Undo_EndBlock2"
            ),
        );
    }
}

impl HostUndo {
    /// 关闭一个宿主撤销块。**这是唯一的关块出口。**
    ///
    /// 【为什么顺序写死在这里，而不是交给调用点】旧实现把"先标脏、再关块"交给
    /// `end_undo_group` 那一条路径，而块实际上是在**回执线程**上关的（最后一笔请求
    /// 回来时）—— 那条路径上没有人冲刷，于是 19 分钟 0 次 `setDirty`。关块只有一条
    /// 出口，正确顺序就必须写在这条出口里，任何调用点都绕不过去。
    ///
    /// 【为什么不在宿主线程时**不**就地冲刷】`setDirty` 只能在宿主线程调用。`drop` 会把
    /// 结束请求排进队列，由宿主线程在下一次 tick 先冲刷再结束（见
    /// `NativeHost::drain_undo_ends`）—— 那条路径同样满足"先标脏、再关块"。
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
    pub(crate) fn take_pending_journal(&self) -> Option<(Arc<crate::state_channel::EditState>, String)> {
        if let Some(label) = self.deferred_journal.lock_or_recover().take() {
            let snapshot = self.document().and_then(|document| document.snapshot_edit_state());
            match snapshot {
                Some(snapshot) => return Some((snapshot, label)),
                // 还是拿不到：放回去，下一拍再试（不丢这一笔）。
                None => *self.deferred_journal.lock_or_recover() = Some(label),
            }
        }
        self.pending_journal.lock_or_recover().take()
    }

    /// 这一拍读不到宿主游标（不在宿主线程 / 没有撤销 API）⇒ 把账还回去。
    pub(crate) fn restore_pending_journal(
        &self,
        snapshot: Arc<crate::state_channel::EditState>,
        label: String,
    ) {
        let mut pending = self.pending_journal.lock_or_recover();
        if pending.is_none() {
            *pending = Some((snapshot, label));
        }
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
            // 【必须是 try_lock】见 `deferred_journal`：这条路径可能在"已经持有编辑
            // 权威"的命令尾部跑（`UndoRequestGuard` 的析构点就在那里），而
            // `std::sync::Mutex` 不可重入 —— 就地阻塞取锁就是一次自锁。
            match document.snapshot_edit_state() {
                Some(snapshot) => *self.pending_journal.lock_or_recover() = Some((snapshot, label)),
                None => *self.deferred_journal.lock_or_recover() = Some(label),
            }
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

    /// 此刻是不是"正在关块"（`Undo_EndBlock2` 正在触发 `getState`）。
    pub(crate) fn is_closing_block(&self) -> bool {
        // 【两个来源缺一不可】`closing` 覆盖"我们自己正在收尾"的那几条路径；
        // `undo_block_is_closing()` 覆盖**真正**的 `Undo_EndBlock2` —— 它可能由宿主
        // 线程上的队列（`drain_undo_ends`）发起，那时 `closing` 早已复位。
        self.state.lock_or_recover().closing || crate::host::reaper::write::undo_block_is_closing()
    }

    pub(crate) fn begin_group(&self, view: &str) {
        let mut state = self.state.lock_or_recover();
        *state.groups.entry(view.into()).or_default() += 1;
        state.idle = None;
        if state.gesture_started_at.is_none() {
            state.gesture_started_at = Some(Instant::now());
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
                state.gesture_started_at = None;
            }
            // 【还有在途请求就交给最后那一笔】此刻关不掉块，但"手势已经结束"这件事
            // 必须记住：否则收尾要等心跳，而心跳被预算饿着。
            state.gesture_ended_pending = state.groups.is_empty() && !state.requests.is_empty();
        }
        self.finish_if_idle(false);
    }
    /// 新检查点先收尾上次非分组操作；分块尾笔checkpoint=false留在同一150ms批次中。
    pub(crate) fn begin_request(
        &self,
        view: &str,
        id: u64,
        checkpoint: bool,
        native: bool,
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
            let start = state.block.is_none();
            if start {
                state.starting = true;
            }
            let label = if start { state.label.take() } else { None };
            (start, label)
        };
        let (start, label) = start;
        if start {
            // 【WP-4：块开之前抓一份基线】"撤销掉第一笔"要回到的是编辑**之前**的那一份，
            // 而关块时权威已经是编辑之后的。只有这一刻还拿得到它。
            // 抓不抓由文档决定（日志已经有基线时不必再抓）。
            if let Some(document) = self.document() {
                document.note_undo_block_open();
            }
            self.pending.store(true, Ordering::Release);
            let block = host.begin_project_undo(authorized, label);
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
        undo.begin_group("view");
        undo.begin_request("view", 1, true, false, &host, &|| true)
            .unwrap();
        undo.finish_request("view", 1);
        undo.begin_request("view", 2, false, false, &host, &|| true)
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

        undo.begin_request("view", 1, true, false, &host, &|| true)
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
        undo.begin_request("view", 1, true, true, &host, &|| true)
            .unwrap();
        undo.release_view("view");
        assert!(undo.pending.load(Ordering::Acquire));
        assert!(!fixture.calls().contains(&"undo-end".into()));
        undo.finish_request("view", 1);
        assert!(!undo.pending.load(Ordering::Acquire));
        undo.begin_request("other", 2, true, false, &host, &|| true)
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
            .begin_request("history-actor", 2, true, false, &host, &|| {
                document.is_alive()
            })
            .unwrap();
        call(
            2,
            "set_track_state",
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
        undo.begin_group("view-1");
        undo.begin_group("view-1");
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
        undo.begin_group("view");
        undo.begin_request("view", 1, true, false, &host, &|| true)
            .unwrap();
        undo.begin_request("view", 2, false, false, &host, &|| true)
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
        undo.begin_request("view", 1, true, false, &host, &|| true)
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
        undo.begin_group("view-1");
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
}
