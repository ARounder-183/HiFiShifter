//! 每个renderer的有界后台准备邮箱：最多一个运行和一个最新任务，宿主回调只排队。
//!
//! # 两个层次（这一轮拆开的）
//!
//! * **邮箱**（每实例）：`closed` / 一条 `pending` / 一个 `active` 取消位 / 最近一次
//!   失败原因。这是**正确性**所在 —— 最多一个在跑、只保留最新待办、旧任务立即取消。
//!   它一行都没有变。
//! * **执行器**（进程级）：N 条线程从全局就绪队列里取邮箱执行。
//!
//! # 为什么执行器要共享
//!
//! 旧实现每个实例一条准备线程（当时叫 `hfs-host-prepare` —— 这个**名字本身**就是误解
//! 的源头：它并不是宿主的线程）。而实例数由宿主决定：REAPER 为每个
//! playback region 建一个实例，单轨 52 个 item 就是 52 条线程（实测插入后线程数
//! 4 → 133）。一条线程 ≈ 1 MiB 栈 + 调度器负担，而它们绝大多数时间都在等同一个
//! 邮箱。共享 4 条线程之后，52 个实例的**并发上界**由 `render::admission` 决定，
//! 而线程数不再随 item 数增长。
//!
//! # 为什么可以共享而不会互相拖死
//!
//! 「最多一个在跑」是**邮箱**的属性，不是线程的属性：执行器在取任务时把 `active`
//! 位占上，同一邮箱绝不会有两条线程同时跑。执行器线程之间没有共享的可变状态
//! （就绪队列只有 push/pop 的短锁），所以不存在「互相等对方的临界区」。

use crate::sync::MutexExt;
use std::collections::VecDeque;
#[cfg(test)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
type Job = Box<dyn FnOnce(Arc<AtomicBool>) -> Result<(), String> + Send>;
#[derive(Default)]
struct Mailbox {
    closed: bool,
    pending: Option<Job>,
    active: Option<Arc<AtomicBool>>,
    error: Option<String>,
}
struct State {
    mailbox: Mutex<Mailbox>,
    wake: Condvar,
    /// 这个邮箱此刻是否已经在执行器的就绪队列里。
    ///
    /// 【为什么必须有】`request` 每来一条都往队列里推一次会让同一个邮箱被多条线程
    /// 同时取走；而「推一次」又不能简单地在出队时清掉 —— 出队与取任务之间可能又来了
    /// 新的 `request`。用一位「已在队列里」把重复入队折掉，出队时清零，任务跑完若还有
    /// 待办再入队一次。
    queued: AtomicBool,
}

/// 执行器：N 条线程 + 一个就绪队列。
struct Executor {
    ready: Mutex<VecDeque<Arc<State>>>,
    signal: Condvar,
    threads: Mutex<usize>,
    /// 这个执行器允许的线程上界（生产默认 8；测试可放大以验证回收）。
    max_threads: usize,
    /// 测试用：让本地执行器的线程退出（进程级执行器从不置位）。
    closed: AtomicBool,
    /// 空闲多久之后把**超出基础值**的线程收回去。
    ///
    /// 【为什么需要回收】插入 52 个实例时 `ensure_started` 会把线程从基础值涨到
    /// 积压深度（上限 `MAX_POOL_THREADS`）；积压过去之后如果线程不退出，
    /// 进程会永久留下 8 条准备线程。线程数应当跟随**当前积压**，而不是
    /// 历史峰值。
    ///
    /// 【为什么不是立刻回收】一次编辑会连续来几拍通知；立刻回收会让下一拍重新
    /// spawn，线程创建/销毁本身成为新的抖动源。2 s 覆盖一次导入的尾波。
    retire_after: std::time::Duration,
}

impl Executor {
    fn new() -> Self {
        Self {
            ready: Mutex::new(VecDeque::new()),
            signal: Condvar::new(),
            threads: Mutex::new(0),
            max_threads: Self::MAX_POOL_THREADS,
            closed: AtomicBool::new(false),
            retire_after: std::time::Duration::from_secs(2),
        }
    }

    /// 测试用：让这个本地执行器的线程退出。进程级单例从不调用它。
    #[cfg(test)]
    fn stop(&self) {
        self.closed.store(true, Ordering::Release);
        self.signal.notify_all();
    }

    /// 语义：**线程数由宿主无关的常量决定**（`HFS_RENDER_CONCURRENCY` 或核数的一半，
    /// 夹在 1..=4）。这条常量与 `render::admission` 的上界是两个独立的闸：前者是
    /// 「有多少条线程」，后者是「同时有几个整段合成」，两者的越界后果不同。
    fn desired_threads() -> usize {
        if let Some(value) = std::env::var("HFS_RENDER_CONCURRENCY")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
        {
            return value.clamp(1, Self::MAX_POOL_THREADS);
        }
        let cores = std::thread::available_parallelism().map_or(2, |value| value.get());
        (cores / 2).clamp(1, 4)
    }

    /// 就绪队列可能深到多少条时仍然「每条都有自己的线程」。
    ///
    /// 【为什么需要上限】池太小会被**一条坏作业**饿死：任何一次卡在宿主调用里的
    /// 准备任务都会占住一条线程，而其余 mailbox 只能在队列里等。实测形状是
    /// 「52 个实例、4 条线程、其中一个作业在等宿主 5 秒」⇒ 其余 51 个实例的准备全部
    /// 延后。上界 8 让「积压很深」时自动加线程，又保持「线程数不随实例数线性增长」。
    const MAX_POOL_THREADS: usize = 8;

    /// 惰性起线程：第一次有人 `request` 才真正 spawn（空会话一条都不起）。
    ///
    /// 【`backlog` 是这一拍预计的并发深度】线程数取 max(基础值, backlog)，夹在
    /// `MAX_POOL_THREADS` 以内 —— 空闲时仍然只有基础值那几条。
    fn ensure_started(self: &Arc<Self>, backlog: usize) {
        let desired = Self::desired_threads().max(backlog).min(self.max_threads);
        let mut started = self.threads.lock_or_recover();
        while *started < desired {
            let executor = Arc::clone(self);
            let spawned = std::thread::Builder::new()
                .name("hfs-render-prepare".into())
                .spawn(move || executor.run());
            if spawned.is_err() {
                // 起不来就退回「调用方线程池已满」的现实：至少不要让 `request` 谎称成功。
                break;
            }
            *started += 1;
        }
    }

    fn enqueue(self: &Arc<Self>, state: Arc<State>) {
        if state.queued.swap(true, Ordering::AcqRel) {
            return;
        }
        let depth = {
            let mut ready = self.ready.lock_or_recover();
            ready.push_back(state);
            ready.len()
        };
        self.ensure_started(depth);
        self.signal.notify_one();
    }

    fn run(&self) {
        loop {
            if self.closed.load(Ordering::Acquire) {
                return;
            }
            let state = {
                let mut ready = self.ready.lock_or_recover();
                loop {
                    if self.closed.load(Ordering::Acquire) {
                        return;
                    }
                    if let Some(state) = ready.pop_front() {
                        break state;
                    }
                    // 【持有 ready 锁等待超时】回收线程与入队必须用同一把锁判定
                    // "队列空不空"；否则刚决定退出、下一拍任务恰好入队，就会出现
                    // "有任务、没有线程"的永久停摆。
                    let (next, timeout) =
                        self.signal.wait_timeout(ready, self.retire_after).unwrap();
                    ready = next;
                    if !timeout.timed_out() || !ready.is_empty() {
                        continue;
                    }
                    // 只回收超出基础值的部分：基础池永远保留，空闲会话不付线程成本，
                    // 但下一次 request 不必从零开始。
                    let base = Self::desired_threads();
                    let mut threads = self.threads.lock_or_recover();
                    if *threads > base {
                        *threads -= 1;
                        return;
                    }
                }
            };
            // 【先取任务，再清 queued】反过来的话，`state()`/`wait_idle_until`
            // 会在这个窗口里看到"没有 queued、也没有 active"——恰好是它要防的假空闲。
            let taken = {
                let mut mailbox = state.mailbox.lock_or_recover();
                if mailbox.closed {
                    None
                } else {
                    mailbox.pending.take().map(|job| {
                        let cancel = Arc::new(AtomicBool::new(false));
                        mailbox.active = Some(Arc::clone(&cancel));
                        (job, cancel)
                    })
                }
            };
            state.queued.store(false, Ordering::Release);
            let Some((job, cancel)) = taken else {
                // 【队列里这一条已经被取消】`cancel()` 可能把 `pending` 取空，但
                // 邮箱仍在就绪队列里；清掉 `queued` 之后必须叫醒离线等待者，否则
                // 它会把"已经空闲"一直等到 deadline。
                state.wake.notify_all();
                continue;
            };
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(Arc::clone(&cancel))))
                    .unwrap_or_else(|_| Err("host preparation panicked".into()));
            let requeue = {
                let mut mailbox = state.mailbox.lock_or_recover();
                mailbox.active = None;
                if !cancel.load(Ordering::Acquire) {
                    mailbox.error = result.err();
                }
                state.wake.notify_all();
                mailbox.pending.is_some() && !mailbox.closed
            };
            if requeue {
                if state.queued.swap(true, Ordering::AcqRel) {
                    continue;
                }
                self.ready.lock_or_recover().push_back(Arc::clone(&state));
                self.signal.notify_one();
            }
        }
    }
}

fn executor() -> &'static Arc<Executor> {
    static EXECUTOR: std::sync::OnceLock<Arc<Executor>> = std::sync::OnceLock::new();
    EXECUTOR.get_or_init(|| Arc::new(Executor::new()))
}

pub(crate) struct PreparationQueue {
    state: Arc<State>,
    /// 专用线程（`new_dedicated()`）；池化形态为 `None`。
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// 测试专用：`wait_idle_until` 被调用的次数。
    ///
    /// 【为什么需要这个读数】"宿主回调链上不许等"是本轮的核心纪律，而它唯一的
    /// 可观测后果就是"有人调了 `wait_idle_until`"。没有这个计数器，那条不变量只能
    /// 靠"跑一遍再量耗时"间接证明 —— 而耗时在 CI 上从来不稳定。
    #[cfg(test)]
    waits: AtomicU64,
}

impl PreparationQueue {
    /// 池化形态：不建新线程，任务交给进程级执行器。
    ///
    /// 【为什么它仍然返回 `Result`】`close()` 之后的 `request` 恒失败；把构造也放在
    /// 同一个 `Result` 形状里，调用方不必为一个「只在极端情况下失败」的分支写特例。
    pub fn new() -> Result<Self, String> {
        Ok(Self::with_state(Arc::new(State {
            mailbox: Mutex::new(Default::default()),
            wake: Condvar::new(),
            queued: AtomicBool::new(false),
        })))
    }

    /// 专用线程形态（每一轮实现都有它：池化本身出问题时的回滚阀，以及需要
    /// 「这个邮箱绝对不和别人共享线程」的用例）。
    pub fn new_dedicated() -> Result<Self, String> {
        let queue = Self::new()?;
        let run = Arc::clone(&queue.state);
        let worker = std::thread::Builder::new()
            .name("hfs-render-prepare".into())
            .spawn(move || loop {
                let (job, cancel) = {
                    let mut mailbox = run.mailbox.lock_or_recover();
                    while !mailbox.closed && mailbox.pending.is_none() {
                        mailbox = run.wake.wait(mailbox).unwrap();
                    }
                    if mailbox.closed {
                        break;
                    }
                    let cancel = Arc::new(AtomicBool::new(false));
                    mailbox.active = Some(Arc::clone(&cancel));
                    (mailbox.pending.take().unwrap(), cancel)
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    job(Arc::clone(&cancel))
                }))
                .unwrap_or_else(|_| Err("host preparation panicked".into()));
                let mut mailbox = run.mailbox.lock_or_recover();
                mailbox.active = None;
                if !cancel.load(Ordering::Acquire) {
                    mailbox.error = result.err();
                }
                run.wake.notify_all();
            })
            .map_err(|e| format!("host preparation worker: {e}"))?;
        *queue.worker.lock_or_recover() = Some(worker);
        Ok(queue)
    }

    fn with_state(state: Arc<State>) -> Self {
        Self {
            state,
            worker: Mutex::new(None),
            #[cfg(test)]
            waits: AtomicU64::new(0),
        }
    }

    /// 只保存最新待办，旧任务的取消标记立即置位；不在宿主线程执行任务或等待计算。
    pub fn request(&self, job: Job) -> Result<(), String> {
        let dedicated = {
            let mut mailbox = self.state.mailbox.lock_or_recover();
            if mailbox.closed {
                return Err("host preparation closed".into());
            }
            if let Some(cancel) = &mailbox.active {
                cancel.store(true, Ordering::Release);
            }
            // worker与离线UI等待者共享Condvar但等待条件不同，必须唤醒全部以免只唤醒UI却遗留pending。
            mailbox.pending = Some(job);
            self.state.wake.notify_all();
            let dedicated = self
                .worker
                .try_lock()
                .map(|slot| slot.is_some())
                .unwrap_or(true);
            dedicated
        };
        if !dedicated {
            executor().enqueue(Arc::clone(&self.state));
        }
        Ok(())
    }

    /// 状态查询只读小邮箱，不能把失败当作已经准备成功。
    ///
    /// 【为什么必须把 `queued` 算进来】池化之后，`request()` 先把任务放进执行器的
    /// 就绪队列，执行器线程还没把它取进邮箱时，`pending`/`active` 都是空。只读那两个
    /// 字段会让调用方看到"空闲"——离线等待会提前返回、测试会在快照发布前断言。
    /// 这个位与 `pending` 一样是"本邮箱还有活"的证据。
    pub fn state(&self) -> (bool, Option<String>) {
        let mailbox = self.state.mailbox.lock_or_recover();
        (
            mailbox.pending.is_some()
                || mailbox.active.is_some()
                || self.state.queued.load(Ordering::Acquire),
            mailbox.error.clone(),
        )
    }

    /// 队列是否已被 `close()` 永久关闭。
    pub fn is_closed(&self) -> bool {
        self.state.mailbox.lock_or_recover().closed
    }

    /// actor已核对代次并成功发布全部PCM时，空闲邮箱不能继续报告之前失败的错误。
    pub fn acknowledge_idle_success(&self) {
        let mut mailbox = self.state.mailbox.lock_or_recover();
        if mailbox.pending.is_none()
            && mailbox.active.is_none()
            && !self.state.queued.load(Ordering::Acquire)
        {
            mailbox.error = None;
        }
    }

    /// 仅VST3离线setup的UI线程使用；Condvar等待后台工作，process/setProcessing不得调用。
    pub fn wait_idle_until(&self, deadline: std::time::Instant) -> Result<(), String> {
        #[cfg(test)]
        self.waits.fetch_add(1, Ordering::Relaxed);
        let mut mailbox = self.state.mailbox.lock_or_recover();
        loop {
            if mailbox.closed {
                return Err("host preparation closed".into());
            }
            if mailbox.pending.is_none()
                && mailbox.active.is_none()
                && !self.state.queued.load(Ordering::Acquire)
            {
                return mailbox.error.clone().map_or(Ok(()), Err);
            }
            let remaining = deadline
                .checked_duration_since(std::time::Instant::now())
                .ok_or("offline preparation timed out")?;
            let (next, _) = self.state.wake.wait_timeout(mailbox, remaining).unwrap();
            mailbox = next;
        }
    }

    /// 测试专用：`wait_idle_until` 被调用的次数。
    #[cfg(test)]
    pub(crate) fn waits(&self) -> u64 {
        self.waits.load(Ordering::Relaxed)
    }

    /// 源/模型撤销取消当前与待办，但不终止worker，下一次授权可再次排队。
    pub fn cancel(&self) {
        let mut mailbox = self.state.mailbox.lock_or_recover();
        mailbox.pending = None;
        if let Some(cancel) = &mailbox.active {
            cancel.store(true, Ordering::Release);
        }
    }

    /// 关闭取消/join；不持邮箱锁join，也不能在worker自身join自身。
    pub fn close(&self) {
        {
            let mut mailbox = self.state.mailbox.lock_or_recover();
            mailbox.closed = true;
            mailbox.pending = None;
            if let Some(cancel) = &mailbox.active {
                cancel.store(true, Ordering::Release);
            }
            self.state.wake.notify_all();
        }
        // 池化形态下这个 mailbox 可能正躺在就绪队列里：叫醒一条线程把它取走（取到
        // 之后会因为 `closed` 直接跳过），否则整份 `Arc<State>` 要等下一次有人请求
        // 才会被回收。
        executor().signal.notify_all();
        if let Some(worker) = self.worker.lock_or_recover().take() {
            if worker.thread().id() != std::thread::current().id() {
                let _ = worker.join();
            }
            return;
        }
        // 【池化形态怎么「等」】不能 join（线程是共享的），只能等 `active` 位归零。
        // 有界：池线程可能正卡在一次宿主调用里；`close` 的调用者是 `stop_editor` /
        // 析构，绝不能因为一次坏的作业把整条链拖住。
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut mailbox = self.state.mailbox.lock_or_recover();
        while mailbox.active.is_some() {
            let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                break;
            };
            let (next, _) = self.state.wake.wait_timeout(mailbox, remaining).unwrap();
            mailbox = next;
        }
    }
}

impl Drop for PreparationQueue {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    /// 成功外部发布可清空闲历史错误，但不能覆盖运行任务的失败或提前伪报idle。
    #[test]
    fn published_success_acknowledges_only_idle_mailbox_errors() {
        let queue = PreparationQueue::new_dedicated().unwrap();
        queue
            .request(Box::new(|_| Err("old render failed".into())))
            .unwrap();
        let began = std::time::Instant::now();
        while queue.state().0 {
            assert!(began.elapsed() < Duration::from_secs(3));
            std::thread::yield_now();
        }
        assert_eq!(queue.state().1.as_deref(), Some("old render failed"));
        queue.acknowledge_idle_success();
        assert_eq!(queue.state().1, None);
        let (send, entered) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        queue
            .request(Box::new(move |_| {
                send.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(3)).unwrap();
                Err("active render failed".into())
            }))
            .unwrap();
        entered.recv_timeout(Duration::from_secs(3)).unwrap();
        queue.acknowledge_idle_success();
        assert!(queue.state().0);
        release.send(()).unwrap();
        assert_eq!(
            queue
                .wait_idle_until(std::time::Instant::now() + Duration::from_secs(3))
                .unwrap_err(),
            "active render failed"
        );
        queue.acknowledge_idle_success();
        assert_eq!(queue.state().1, None);
        queue.close();
    }

    #[test]
    fn offline_wait_reports_timeout_failure_and_close_without_running_work_on_caller() {
        let queue = PreparationQueue::new_dedicated().unwrap();
        let (entered, ready) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        queue
            .request(Box::new(move |_| {
                entered.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(3)).unwrap();
                Err("fixture infer failed".into())
            }))
            .unwrap();
        ready.recv_timeout(Duration::from_secs(3)).unwrap();
        assert!(queue
            .wait_idle_until(std::time::Instant::now() + Duration::from_millis(10))
            .unwrap_err()
            .contains("timed out"));
        release.send(()).unwrap();
        assert_eq!(
            queue
                .wait_idle_until(std::time::Instant::now() + Duration::from_secs(3))
                .unwrap_err(),
            "fixture infer failed"
        );
        queue.close();
        assert!(queue
            .wait_idle_until(std::time::Instant::now() + Duration::from_secs(1))
            .unwrap_err()
            .contains("closed"));
    }

    /// 如果任务在调用者执行、队列不合并或不能取消旧任务，这个真实邮箱测试失败。
    #[test]
    fn request_is_background_only_and_keeps_only_the_latest_pending_job() {
        let queue = PreparationQueue::new_dedicated().unwrap();
        let caller = std::thread::current().id();
        let (entered, started) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let (output, received) = mpsc::channel();
        let first = output.clone();
        queue
            .request(Box::new(move |cancel| {
                assert_ne!(std::thread::current().id(), caller);
                entered.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(3)).unwrap();
                assert!(cancel.load(Ordering::Acquire));
                first.send(1).unwrap();
                Ok(())
            }))
            .unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        let second = output.clone();
        queue
            .request(Box::new(move |_| {
                second.send(2).unwrap();
                Ok(())
            }))
            .unwrap();
        queue
            .request(Box::new(move |_| {
                output.send(3).unwrap();
                Ok(())
            }))
            .unwrap();
        release.send(()).unwrap();
        assert_eq!(received.recv_timeout(Duration::from_secs(3)).unwrap(), 1);
        assert_eq!(received.recv_timeout(Duration::from_secs(3)).unwrap(), 3);
        queue.close();
        assert!(received.try_recv().is_err());
        assert!(queue.request(Box::new(|_| Ok(()))).is_err());
    }

    /// 失败可见，后续成功才清除错误；shutdown取消当前任务并等待它退出。
    #[test]
    fn failure_is_observable_and_shutdown_cancels_the_active_job() {
        let queue = PreparationQueue::new_dedicated().unwrap();
        queue
            .request(Box::new(|_| Err("fixture failure".into())))
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while queue.state().0 {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(queue.state().1.as_deref(), Some("fixture failure"));
        let (ready, started) = mpsc::channel();
        queue
            .request(Box::new(move |cancel| {
                ready.send(()).unwrap();
                let deadline = std::time::Instant::now() + Duration::from_secs(3);
                while !cancel.load(Ordering::Acquire) {
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::yield_now();
                }
                Ok(())
            }))
            .unwrap();
        started.recv_timeout(Duration::from_secs(3)).unwrap();
        queue.close();
        assert!(!queue.state().0);
    }

    /// **不变量：空闲之后，线程数回落到基础池，而不是停在历史峰值。**
    ///
    /// 【为什么必须钉这条】插入 52 个实例会把池从基础值涨到测试上界；如果线程不退，
    /// 一次导入之后进程永久多背这些栈。这个用例直接构造一个本地执行器（不碰
    /// 进程级单例），把回收窗口缩到 20 ms，然后断言线程数确实降回基础值。
    #[test]
    fn idle_workers_retire_to_the_base_pool() {
        let mut executor = Executor::new();
        executor.retire_after = std::time::Duration::from_millis(20);
        // 生产上界（8）高于基础池（4）；这里再放大，专门验证"超出基础值的那部分会退出"。
        executor.max_threads = Executor::desired_threads() + 12;
        let executor = Arc::new(executor);
        let base = Executor::desired_threads();
        let (done, finished) = mpsc::channel();
        let mut states = Vec::new();
        for index in 0..(base + 12) {
            let done = done.clone();
            let state = Arc::new(State {
                mailbox: Mutex::new(Mailbox {
                    pending: Some(Box::new(move |_| {
                        done.send(index).unwrap();
                        Ok(())
                    })),
                    ..Mailbox::default()
                }),
                wake: Condvar::new(),
                queued: AtomicBool::new(false),
            });
            executor.enqueue(Arc::clone(&state));
            states.push(state);
        }
        for _ in 0..(base + 12) {
            finished.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        loop {
            let threads = *executor.threads.lock_or_recover();
            if threads <= base {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "空闲回收没有发生：{threads} 条线程，基础池 {base}"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        // 让 states 活到执行器退出判定之后，避免提前释放队列。
        drop(states);
        executor.stop();
    }

    /// **不变量：同一个邮箱最多一条线程在跑，且池化模板不会为每个队列起一条线程。**
    ///
    /// 【为什么钉这条】REAPER 为每个 playback region 建一个实例：单轨 52 个 item
    /// 就是 52 个队列。旧实现每个队列一条准备线程，实测线程数 4 → 133。
    /// 池化之后线程数与实例数**无关**。
    #[test]
    fn n_renderers_share_a_bounded_worker_pool() {
        const QUEUES: usize = 52;
        let queues: Vec<PreparationQueue> = (0..QUEUES)
            .map(|_| PreparationQueue::new().unwrap())
            .collect();
        let (done, finished) = mpsc::channel();
        for (index, queue) in queues.iter().enumerate() {
            let done = done.clone();
            queue
                .request(Box::new(move |_| {
                    done.send(index).unwrap();
                    Ok(())
                }))
                .unwrap();
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        for _ in 0..QUEUES {
            assert!(finished.recv_timeout(Duration::from_secs(10)).is_ok());
            assert!(std::time::Instant::now() < deadline);
        }
        let threads = *executor().threads.lock_or_recover();
        assert!(
            threads <= Executor::MAX_POOL_THREADS,
            "执行器线程数必须有上界，实际 {threads}"
        );
        assert!(
            threads < QUEUES,
            "线程数不得随实例数线性增长：{threads} 条线程 / {QUEUES} 个队列"
        );
        for queue in &queues {
            queue.close();
        }
    }
}
