//! 锁毒化恢复：把"某线程 panic 过一次"从**永久挂死**降级为**继续运行**。
//!
//! 【为什么必须有这一层】本插件跑在宿主进程里，任何一处 `Mutex::lock().unwrap()`
//! 在某线程 panic 之后都会**永久毒化**那把锁：之后每一个 `.lock_or_recover()` 都在
//! 宿主里 panic。`catch_unwind` 边界（音频回调、`window_proc`、IPC）能挡住单次 panic
//! 越过 FFI 边界，却挡不住毒化 —— 表现是"插件 UI 挂死"，比崩溃更难诊断，也更难让
//! 用户恢复。
//!
//! 【为什么恢复而不是继续 panic】宿主是 DAW：宁可让某一帧/某次读取拿到可能不完整的
//! 数据并继续出声，也不要让整个宿主界面卡住。这里恢复的是"锁的可用性"，不是"数据
//! 一定正确" —— 真正的正确性由各调用点在拿到 guard 后重新校验版本来保证（渲染路径
//! 已有 `PreparedVersion` 这层校验）。
//!
//! 【为什么不逐个改 `unwrap_or_else(|e| e.into_inner())`】那是同一件事的手写形式，
//! 661 处手写必然漏改、也读不出意图。统一成一个方法名之后，"哪些锁允许毒化恢复"
//! 一眼可查。

use crate::lock_watch::LockWait;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// 一次取锁等这么久就算"慢"：留一行 `[lock]` 读数。
///
/// 【为什么是 50 ms】它已经远超任何正常临界区（本仓最长的临界区是毫秒级）。超过它的
/// 只有两种情形：① 另一个线程正持着它做一件慢事（很可能是一次宿主调用 —— 那是缺陷）；
/// ② 我们自己进了自锁。两者都需要在日志里被**点名**，而不是等宿主把窗口画成"未响应"。
const SLOW_LOCK_WAIT: Duration = Duration::from_millis(50);

/// 同一个位置最多这么久报一次（`[lock]` 是诊断，不是每轮读数）。
const SLOW_LOCK_REPORT_FLOOR: Duration = Duration::from_secs(1);

/// `document.transaction` 这把锁的**名字**。
///
/// 【为什么常量住在核心库】`lock_or_recover_named` 要求 `&'static str`，而调用点散布在
/// 十几个模块里。让每处各写一遍字面量，必然有一天出现 `"document.transaction"` 与
/// `"document transaction"` 两个键 —— 那时 `[lock]` 读数会把同一把锁的等待拆成两份，
/// 而"谁在等哪一把锁"正是这条读数唯一要回答的问题。
///
/// 【为什么是 `document.transaction` 这个名字】它同时是重构后的**写者锁**（见方案 §3.1）：
/// 改名而不是新建，是为了让 `[lock] waited … for document.transaction at document.rs:2734`
/// 这条读数在重构前后指得回同一个东西。
pub const DOCUMENT_TRANSACTION: &str = "document.transaction";

/// 文档锁的**获取次序**（数字越小越靠外）。
///
/// 【为什么要有它】本仓的死锁形态只有一种：两条路径以相反顺序拿同一组锁。
/// 注释里的"锁序"靠人记、靠 review 抓，而 109 实例的密集窗口里真正触发的
/// 恰恰是没人同时看过的那两条路径。把次序编码成值之后，取锁 wrapper 能在
/// **运行时**发现"我正持着内层锁，却要去拿外层锁"，而不是等下一次整机未响应。
///
/// 【次序来自哪】`DocumentSession` 的字段说明（`render/document.rs`）：
/// transaction → timeline → edits → 宿主事实（ui_tracks → … → region_items）。
/// 只有这五把参与排序；其余锁不在这张图里，保持原 API（见 `lock_or_recover`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LockRank {
    /// 最外层：几何/编辑的短事务。
    Transaction,
    /// 编辑状态（`edits`）。
    ///
    /// 【为什么排在 timeline 之前】工作区视图/快照（`workspace_view` /
    /// `workspace_snapshot`）在同一个事务里先持有 `edits` 再合成时间线；这是代码
    /// 里真实的嵌套顺序。此前注释写的是 timeline → edits，但没有任何一条路径在
    /// 持 timeline 时取 edits（那条路只把 timeline 克隆出来就放锁）。rank 必须反映
    /// **实际嵌套**，否则它只会制造误报。
    Edits,
    /// 文档时间线快照。
    Timeline,
    /// 宿主清单（`ui_tracks`）。
    UiTracks,
    /// region key → item GUID 的映射边（`region_items`）。
    RegionItems,
}

impl LockRank {
    /// 稳定锁名（用于 `[lock]` 读数与违规判词）。
    pub fn name(self) -> &'static str {
        match self {
            LockRank::Transaction => DOCUMENT_TRANSACTION,
            LockRank::Timeline => "document.timeline",
            LockRank::Edits => "document.edits",
            LockRank::UiTracks => "document.ui_tracks",
            LockRank::RegionItems => "document.region_items",
        }
    }
}

/// `Mutex::lock` 的毒化恢复版本。
pub trait MutexExt<T> {
    /// 取锁；锁已被毒化时**恢复**内部数据而不是 panic。
    ///
    /// 【为什么先 try_lock】绝大多数取锁都不竞争。竞争才需要计时，而 `try_lock` 成功
    /// 时只有一次原子比较 —— 这条快路径必须保持"零可观成本"，否则热路径会为一条诊断
    /// 额外付一次时钟读数。只有真的**等过**才读时钟、才可能写日志。
    #[track_caller]
    fn lock_or_recover(&self) -> MutexGuard<'_, T>;

    /// 同 [`MutexExt::lock_or_recover`]，但给这把锁一个**稳定名字**并声明它的锁序
    /// 排位，让卡死现场能读到"谁在等哪一把锁"，也让反序取锁在**发生的那一刻**
    /// 就被点名（debug panic / release `[lock] order violation` WARN）。
    ///
    /// 【什么时候必须用它】参与文档锁序的锁（见 [`LockRank`]）。`rank` 是必填参数：
    /// 新加一把参与排序的锁时，必须先决定它在图里的位置，否则编译不过。
    #[track_caller]
    fn lock_or_recover_named(&self, name: &'static str, rank: LockRank) -> RankedGuard<'_, T>;

    /// 同 [`MutexExt::lock_or_recover`]，按 [`LockRank`] 取锁并检查锁序。
    ///
    /// 锁名由 rank 派生（见 [`LockRank::name`]）。
    #[track_caller]
    fn lock_or_recover_ranked(&self, rank: LockRank) -> RankedGuard<'_, T>;

    /// 取锁并**报告**是否从毒化中恢复（`true` = 数据可能半写）。
    ///
    /// 【为什么需要"报告"这一版】`lock_or_recover` 恢复的是"锁的可用性"，不是"数据一定
    /// 正确"（见模块文档）。纯读路径可以照常跑；但**读改写并影响宿主**的路径（把编辑器
    /// 时间线写回 DAW）不能拿一份半写状态去改宿主 —— 那会把一次局部 panic 升级成工程级
    /// 损坏。这类调用点在返回 `true` 时必须**放弃本次操作**并留痕，而不是继续。
    fn lock_or_recover_checked(&self) -> (MutexGuard<'_, T>, bool);

    /// 同 [`MutexExt::lock_or_recover_checked`]，但按 [`LockRank`] 登记锁序（WP-5）。
    ///
    /// 【为什么不能直接用 checked】它的 guard 不参与 rank 栈，持它期间再取外层锁
    /// 不会被发现。读改写编辑权威的路径必须既有"毒化即放弃"又有锁序检查。
    #[track_caller]
    fn lock_or_recover_checked_ranked(&self, rank: LockRank) -> (RankedGuard<'_, T>, bool);
}

impl<T> MutexExt<T> for Mutex<T> {
    #[track_caller]
    fn lock_or_recover(&self) -> MutexGuard<'_, T> {
        blocking_lock(self, "mutex")
    }

    #[track_caller]
    fn lock_or_recover_named(&self, name: &'static str, rank: LockRank) -> RankedGuard<'_, T> {
        ranked_lock(self, name, rank)
    }

    #[track_caller]
    fn lock_or_recover_ranked(&self, rank: LockRank) -> RankedGuard<'_, T> {
        ranked_lock(self, rank.name(), rank)
    }

    #[track_caller]
    fn lock_or_recover_checked_ranked(&self, rank: LockRank) -> (RankedGuard<'_, T>, bool) {
        let site = std::panic::Location::caller();
        ranks::enter(rank, rank.name(), site);
        let (inner, recovered) = self.lock_or_recover_checked();
        (RankedGuard { inner, rank }, recovered)
    }

    #[track_caller]
    fn lock_or_recover_checked(&self) -> (MutexGuard<'_, T>, bool) {
        match self.try_lock() {
            Ok(guard) => (guard, false),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => (poisoned.into_inner(), true),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = Instant::now();
                let site = std::panic::Location::caller();
                // 【登记必须在阻塞**之前**】见 `crate::lock_watch`：取到锁之后才记的那一行，
                // 在"永远取不到"的现场永远不会出现。
                let wait = LockWait::enter("mutex", site.file(), site.line());
                let guard = self
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                // 【阻塞路径也必须报告毒化】`try_lock` 只在对**未上锁**的毒化互斥量调用时
                // 才返回 `Poisoned`；被别的线程持着时它先返回 `WouldBlock`，而随后的
                // `lock()` 同样返回 `Err(Poisoned)` —— 那一支若把 `recovered` 写死成
                // `false`，"毒化"这件事就在**恰好有人争用**时被静默吞掉。
                //
                // 现场形状：`a_poisoned_editor_timeline_refuses_host_edits` 单独跑必过、
                // 全量并行跑偶发失败 —— 因为并行时那把锁偶尔正被别人持着。而这条判据的
                // 消费者是"拿半写状态去改宿主工程"，静默放行是数据风险。
                let recovered = self.is_poisoned();
                drop(wait);
                note_slow_lock("mutex", site, started.elapsed());
                (guard, recovered)
            }
        }
    }
}

/// 阻塞取锁的唯一实现：先 `try_lock`，竞争时**先登记再阻塞**。
///
/// 【为什么抽出来】`lock_or_recover` 与 `lock_or_recover_named` 只差一个名字；
/// 两条各写一遍必然有一条将来漏掉登记。
#[track_caller]
fn blocking_lock<'a, T>(mutex: &'a Mutex<T>, name: &'static str) -> MutexGuard<'a, T> {
    match mutex.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = Instant::now();
            let site = std::panic::Location::caller();
            let wait = LockWait::enter(name, site.file(), site.line());
            let guard = mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            drop(wait);
            note_slow_lock(name, site, started.elapsed());
            guard
        }
    }
}

/// 按锁序取锁：先检查"本次 rank 是否 ≥ 当前持有最内层 rank"，再真正取锁。
///
/// 【为什么检查放在阻塞之前】违规是一条**代码事实**，与竞争无关。等锁 50 ms 之后
/// 才报，会把"锁序写反了"淹没在"这次恰好没竞争"里；在取锁前检查，违规在第一次
/// 执行这条路径时就现形。debug 构建 panic（测试当场红），release 只 WARN（不能让
/// 一次诊断把宿主带走）。
#[track_caller]
fn ranked_lock<'a, T>(
    mutex: &'a Mutex<T>,
    name: &'static str,
    rank: LockRank,
) -> RankedGuard<'a, T> {
    let site = std::panic::Location::caller();
    ranks::enter(rank, name, site);
    let inner = blocking_lock(mutex, name);
    RankedGuard { inner, rank }
}

/// 参与锁序检查的 guard：`Drop` 时把本线程的 rank 栈弹回上一层。
///
/// 【为什么不直接返回 MutexGuard】锁序检查需要知道"持有多久"——也就是从取到锁
/// 到 guard 被释放的整段作用域。MutexGuard 的 Drop 不会回调我们的账本，因此包一层。
/// 行为与 MutexGuard 等价（Deref/DerefMut），并且和 MutexGuard 一样是 `!Send`。
pub struct RankedGuard<'a, T> {
    inner: MutexGuard<'a, T>,
    rank: LockRank,
}

impl<T> std::ops::Deref for RankedGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.inner
    }
}

impl<T> std::ops::DerefMut for RankedGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.inner
    }
}

impl<T> Drop for RankedGuard<'_, T> {
    fn drop(&mut self) {
        ranks::leave(self.rank);
    }
}

/// 本线程已持有的**有序锁**栈（只有 [`LockRank`] 里的五把参与）。
///
/// 【为什么按栈而不是集合】锁序检查问的是"当前最内层是什么"，只有栈能回答。
/// 允许乱序释放（`leave` 从栈顶找同 rank 最近的一项删除），因为 Rust 的 drop 顺序
/// 未必总是与取锁顺序相反（`drop(outer)` 显式释放就是例子）。
mod ranks {
    use super::LockRank;
    use std::cell::RefCell;

    thread_local! {
        static HELD: RefCell<Vec<LockRank>> = const { RefCell::new(Vec::new()) };
    }

    pub(super) fn enter(
        rank: LockRank,
        name: &'static str,
        site: &'static std::panic::Location<'static>,
    ) {
        HELD.with(|held| {
            let mut held = held.borrow_mut();
            if let Some(&outer) = held.last() {
                if rank < outer {
                    let message = format!(
                        "[lock] order violation: taking {name} (rank {rank:?}) while holding {:?} at {}:{} on thread {}",
                        outer,
                        site.file(),
                        site.line(),
                        super::thread_label(),
                    );
                    if cfg!(debug_assertions) {
                        panic!("{message}");
                    } else {
                        log::warn!("{message}");
                    }
                }
            }
            held.push(rank);
        });
    }

    pub(super) fn leave(rank: LockRank) {
        HELD.with(|held| {
            let mut held = held.borrow_mut();
            if let Some(position) = held.iter().rposition(|&held| held == rank) {
                held.remove(position);
            }
        });
    }
}

/// 同 [`try_lock_or_recover`]，但按 [`LockRank`] 检查锁序。
///
/// 取不到锁时什么都不登记（本次没有持锁）；取到时与阻塞版本一样把 rank 压栈。
#[track_caller]
pub fn try_lock_or_recover_ranked<T>(
    mutex: &Mutex<T>,
    rank: LockRank,
) -> Option<RankedGuard<'_, T>> {
    let site = std::panic::Location::caller();
    match mutex.try_lock() {
        Ok(inner) => {
            ranks::enter(rank, rank.name(), site);
            Some(RankedGuard { inner, rank })
        }
        Err(std::sync::TryLockError::Poisoned(poisoned)) => {
            ranks::enter(rank, rank.name(), site);
            Some(RankedGuard {
                inner: poisoned.into_inner(),
                rank,
            })
        }
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// 一次"等锁等久了"的 `[lock]` 读数。
///
/// 【这个读数回答什么问题】现场挂起的形状是"进程安静地冻住、日志里一个字都没有"。
/// 有了它，下一次复盘可以直接读到**哪一行**等了**多久**、在**哪条线程**上 —— 于是
/// "谁持着锁去做了一件慢事"从通读代码变成一条可核对的事实。
///
/// 【为什么在这里而不是每个调用点】`lock_or_recover` 是六百多处取锁的唯一入口；
/// 探针放在这里，"新写的一处持锁调宿主"自动也被覆盖。
/// 【为什么带锁名】只有 `file:line` 时，同一条调用点会随源码移动而改名，而"是不是同一
/// 把锁"这个问题必须靠**名字**回答：`document.rs:2734` 与 `ara.rs:988` 等的是同一把
/// `document.transaction`，这一点从行号读不出来。
fn note_slow_lock(
    name: &'static str,
    site: &'static std::panic::Location<'static>,
    waited: Duration,
) {
    if waited < SLOW_LOCK_WAIT || !should_report(site) {
        return;
    }
    log::warn!(
        "[lock] waited {} ms for {name} at {}:{} on thread {}{}",
        waited.as_millis(),
        site.file(),
        site.line(),
        thread_label(),
        wait_verdict(),
    );
}

/// 这一行 [lock] 该带什么判词。
///
/// 【为什么不能一律骂「持锁调宿主」】这句话此前是无条件后缀，而它把**背景线程**的
/// 正常等待也写成了缺陷。现场读到的是
///     [lock] waited 57 ms ... on thread hfs-host-prepare (a critical section that spans a host call is a defect)
/// —— 那条线程是渲染准备池（见 render::preparation），它等 57 ms 只是排队，与宿主调用
/// 毫无关系。一句冤枉话的代价不是难看：下一次复盘会顺着它去查「谁在持锁调宿主」，
/// 而真正该查的是「谁的临界区这么长」。
///
/// 【判据来自哪】「我在宿主线程上」是**每条线程**的事实，只有插件知道
/// （host::thread_mark 的角色标记）。核心库看不见它，于是由插件在启动时把探针装进来
/// （见 [`set_lock_thread_role`]）。没装探针时一律按「不是宿主线程」处理 —— 宁可少骂
/// 一句，也不要骂错人。
fn wait_verdict() -> &'static str {
    match lock_thread_role() {
        // 宿主线程上的长临界区就是缺陷本身：它把宿主的消息泵按住了。
        Some(_) => " (host thread: a critical section that spans a host call is a defect)",
        None => " (not a host thread: this wait only costs latency)",
    }
}

/// 插件注入的「本线程是不是宿主线程」探针（返回角色名，非宿主线程返回 None）。
pub type ThreadRoleProbe = fn() -> Option<&'static str>;

static THREAD_ROLE_PROBE: std::sync::OnceLock<ThreadRoleProbe> = std::sync::OnceLock::new();

/// 装上「本线程是不是宿主线程」的探针（插件在启动时调用一次）。
///
/// 【为什么是注入而不是依赖】角色标记住在插件里（host::thread_mark），而本模块在它
/// 下面一层。反过来依赖会让核心库知道宿主的存在，而「核心库不认宿主」正是这一层存在
/// 的理由。
pub fn set_lock_thread_role(probe: ThreadRoleProbe) {
    let _ = THREAD_ROLE_PROBE.set(probe);
}

fn lock_thread_role() -> Option<&'static str> {
    THREAD_ROLE_PROBE.get().copied().and_then(|probe| probe())
}

/// 当前线程名（没有名字时为 `unnamed`）。
///
/// 【为什么只在慢路径上调用】取线程名要读 `Thread` 的内部状态；这条读数只在"已经等了
/// 超过 50 ms"时才会被写出来，一次分配与一次读完全不重要。
fn thread_label() -> String {
    std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .to_owned()
}

/// 同一个取锁位置最多每 `SLOW_LOCK_REPORT_FLOOR` 报一次。
fn should_report(site: &'static std::panic::Location<'static>) -> bool {
    use std::sync::OnceLock;
    type LastSeen = std::sync::Mutex<std::collections::HashMap<usize, Instant>>;
    static LAST: OnceLock<LastSeen> = OnceLock::new();
    let last = LAST.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let key = (site.file().as_ptr() as usize) ^ (site.line() as usize).wrapping_mul(31);
    let now = Instant::now();
    let mut map = last.lock().unwrap_or_else(|error| error.into_inner());
    match map.get(&key) {
        Some(at) if now.duration_since(*at) < SLOW_LOCK_REPORT_FLOOR => false,
        _ => {
            map.insert(key, now);
            true
        }
    }
}

/// 取锁并记录"本线程此刻持有它"；同一线程**再次**取同一把锁时点名 panic。
///
/// 【为什么需要它】自锁的现场形状是"进程安静地冻住、日志里一个字都没有"——它和
/// "什么都没发生"完全同形，事后只能靠通读代码找那一处嵌套。探针把它变成一句话：
/// **哪一行先拿的、哪一行又拿了一次**。本仓已经踩过两次（`present_host_inventory`
/// 在自己的 `ui_tracks` 作用域里调对账；`bound_tests` 的两条 ABBA 用例），两次都是
/// "读代码看不出来、跑起来全冻住"。
///
/// 【为什么只在 `debug_assertions` 下记账】发布构建里它是 `lock_or_recover` 的逐字
/// 等价实现：一次 `lock`、一个 `Drop`、零查表。热路径（音频回调）本来就不经过这里
/// ——它们用的是 `try_lock_or_recover`。
///
/// 【代价】每次取锁多一次 thread-local 查表；只在调试构建里。用它换"自锁会自己报名字"。
#[track_caller]
pub fn lock_tracked<T>(mutex: &Mutex<T>) -> TrackedGuard<'_, T> {
    let key = mutex as *const Mutex<T> as usize;
    #[cfg(debug_assertions)]
    let site = std::panic::Location::caller();
    #[cfg(debug_assertions)]
    {
        if let Some(first) = tracker::enter(key, site) {
            panic!(
                "reentrant lock: this thread has taken it at {}:{} and is taking it again at {}:{}",
                first.file(),
                first.line(),
                site.file(),
                site.line()
            );
        }
    }
    let inner = mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    TrackedGuard {
        inner,
        key,
        #[cfg(debug_assertions)]
        site,
        // 【为什么在**取到锁之后**才计时】这个读数回答的是"我持了多久"，不是"我等了多久"
        // —— 后者由 `lock_or_recover` 的慢取锁探针单独回答。混在一起会让"等 3 秒"与
        // "持 3 秒"在日志里同形，而它们的处置相反（一个要查谁持着，一个要查我做了什么）。
        #[cfg(debug_assertions)]
        since: Instant::now(),
    }
}

/// `lock_tracked` 的 guard：除了 `Deref` 之外，唯一职责是在 `Drop` 时销账。
pub struct TrackedGuard<'a, T> {
    inner: MutexGuard<'a, T>,
    /// 记账键（互斥量自身的地址）。
    key: usize,
    /// 取锁位置（仅调试构建；见 `lock_tracked`）。
    #[cfg(debug_assertions)]
    site: &'static std::panic::Location<'static>,
    /// 取到锁的时刻（仅调试构建；用于"持了多久"的读数）。
    #[cfg(debug_assertions)]
    since: Instant,
}

impl<T> std::ops::Deref for TrackedGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.inner
    }
}

impl<T> std::ops::DerefMut for TrackedGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.inner
    }
}

impl<T> Drop for TrackedGuard<'_, T> {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        {
            // **持锁过久就是缺陷**：本仓的临界区都是毫秒级，超过阈值只可能是"持着锁
            // 做了一件慢事"（最坏的一种是调了宿主）。这条读数把"谁持着、持了多久、
            // 从哪一行"直接写进日志，而不是等下一次挂起再靠通读代码反推。
            let held = self.since.elapsed();
            if held >= SLOW_LOCK_WAIT {
                // 【判词同「等锁」那一行】见 [`wait_verdict`]：持锁过久在宿主线程上是
                // 缺陷，在背景线程上只是延迟。同一句话套在两种线程上，等于让读日志的人
                // 去猜哪一条是真的。
                log::warn!(
                    "[lock] held a mutex for {} ms at {}:{} on thread {}{}",
                    held.as_millis(),
                    self.site.file(),
                    self.site.line(),
                    thread_label(),
                    wait_verdict(),
                );
            }
            tracker::leave(self.key);
        }
        let _ = self.key;
    }
}

#[cfg(debug_assertions)]
mod tracker {
    use std::cell::RefCell;
    use std::collections::HashMap;

    thread_local! {
        /// 本线程此刻持有的锁 → 第一次取它的位置。
        static HELD: RefCell<HashMap<usize, &'static std::panic::Location<'static>>> =
            RefCell::new(HashMap::new());
    }

    /// 登记；已经有记录时把**第一次**的位置原样返回（调用方据此报名字）。
    pub(super) fn enter(
        key: usize,
        site: &'static std::panic::Location<'static>,
    ) -> Option<&'static std::panic::Location<'static>> {
        HELD.with(|held| held.borrow_mut().insert(key, site))
    }

    pub(super) fn leave(key: usize) {
        HELD.with(|held| {
            held.borrow_mut().remove(&key);
        });
    }
}

/// `Mutex::try_lock` 的毒化恢复版本：锁被其它线程持有时返回 `None`。
///
/// 【为什么音频线程要用它而不是 lock_or_recover】阻塞 `lock` 在音频回调里是
/// 优先级反转窗口：非音频侧（诊断读数等）持锁瞬间被抢占，音频线程就被挂起。
/// 竞争窗口里宁可走"本块丢弃 / 本次不入池"的既有计数路径，也不冒把回调
/// 挂起的风险；毒化仍按全仓策略恢复（互斥语义在毒化后仍然成立）。
pub fn try_lock_or_recover<T>(mutex: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match mutex.try_lock() {
        Ok(guard) => Some(guard),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{lock_tracked, should_report, MutexExt};
    use std::sync::{Arc, Mutex};

    /// 毒化之后必须仍能取到锁 —— 这是"UI 不再挂死"的唯一判据。
    #[test]
    fn a_poisoned_mutex_is_recovered_instead_of_panicking() {
        let mutex = Arc::new(Mutex::new(7_u32));
        let clone = Arc::clone(&mutex);
        let _ = std::thread::spawn(move || {
            let _guard = clone.lock_or_recover();
            panic!("poison the mutex");
        })
        .join();
        assert!(mutex.is_poisoned(), "前提：锁确实被毒化了");
        assert_eq!(*mutex.lock_or_recover(), 7, "恢复后仍能读到内部数据");
    }

    /// **不变量：重入会被点名，而不是静默冻住。**
    ///
    /// 【为什么它值得一条用例】自锁是本仓唯一一种"编译通过、测试全绿、现场必挂"的
    /// 缺陷形态。探针如果哪天被改成静默（比如有人嫌 panic 太吵），这条会立刻红。
    #[test]
    #[should_panic(expected = "reentrant lock")]
    fn a_reentrant_lock_names_itself() {
        let mutex = Mutex::new(1_u32);
        let _first = lock_tracked(&mutex);
        let _second = lock_tracked(&mutex);
    }

    /// **不变量：慢取锁的读数必须被限流。**
    ///
    /// 【为什么】`lock_or_recover` 是六百多处取锁的唯一入口。探针一旦不设底噪，
    /// 一个"每帧都慢"的位置就会把日志写满 —— 那是本仓已经踩过两次的形态（185 条
    /// `inventory.aborted`、16 769 条 `region→item binding`）。同一个位置的重复
    /// 读数里没有任何新信息。
    #[test]
    fn a_slow_lock_site_is_reported_at_most_once_a_second() {
        let site = std::panic::Location::caller();
        assert!(should_report(site), "第一次必须报");
        assert!(!should_report(site), "同一位置 1 秒内不得重复报");
    }

    /// **不变量：毒化在"有争用"时也必须被报告出来。**
    ///
    /// 【为什么这条必须存在】`lock_or_recover_checked` 的消费者是"拿编辑器时间线去改
    /// 宿主工程"那条路：报告 `true` ⇒ 拒绝写回，报告 `false` ⇒ 拿一份**可能半写**的
    /// 状态去改 DAW。而 `try_lock` 只在对**未上锁**的毒化互斥量调用时才返回 `Poisoned`；
    /// 被别的线程持着时它先返回 `WouldBlock`，随后的 `lock()` 才返回 `Err(Poisoned)`。
    /// 那一支若把结果写死成 `false`，毒化就会**恰好只在有人争用时**被静默吞掉。
    ///
    /// 【现场形状】`a_poisoned_editor_timeline_refuses_host_edits` 单独跑必过、全量
    /// 并行跑偶发失败 —— 并行时那把锁偶尔正被别人持着。
    #[test]
    fn a_poisoned_mutex_that_was_busy_still_reports_recovery() {
        let mutex = Arc::new(Mutex::new(3_u32));
        // ① 先毒化。
        let clone = Arc::clone(&mutex);
        let _ = std::thread::spawn(move || {
            let _guard = clone.lock_or_recover();
            panic!("poison the mutex");
        })
        .join();
        assert!(mutex.is_poisoned(), "前提：锁确实被毒化了");
        // ② 让另一条线程**持着**它，于是主线程的 `try_lock` 走 `WouldBlock` 那一支。
        //
        // 【为什么是"持一小会儿"而不是通道握手】握手会让用例自己死锁：主线程要等
        // `lock_or_recover_checked` 返回才发"可以放了"，而 worker 要等那条消息才放锁。
        // 用一段有时限的持有把"争用"变成确定事件，用例就没有第二条等待边。
        let (holding, held) = std::sync::mpsc::channel();
        let clone = Arc::clone(&mutex);
        let worker = std::thread::spawn(move || {
            let _guard = clone
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            holding.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(200));
        });
        held.recv().unwrap();
        // ③ 主线程此刻必然等一会儿才拿到锁 —— 但"等到了"不等于"没毒化"。
        let (guard, recovered) = mutex.lock_or_recover_checked();
        assert!(recovered, "争用路径上的毒化必须照样被报告");
        assert_eq!(*guard, 3);
        drop(guard);
        worker.join().unwrap();
    }

    /// **不变量：无竞争的取锁永远走快路径。**
    ///
    /// 这条用例钉的是"快路径必须真的走 try_lock 成功那一支"：连续取同一把锁不应该
    /// 每次都去读时钟、更不应该写日志。行为上无法直接观察，于是钉它的**可观察前提**
    /// —— 无竞争的取锁必须永远成功且不进入慢路径。
    #[test]
    fn an_uncontended_lock_takes_the_fast_path() {
        let mutex = Mutex::new(1_u32);
        for _ in 0..1000 {
            assert_eq!(*mutex.lock_or_recover(), 1);
        }
    }

    /// 不同线程先后取同一把锁不是重入。
    #[test]
    fn a_lock_handed_between_threads_is_not_reentrant() {
        let mutex = Arc::new(Mutex::new(0_u32));
        let clone = Arc::clone(&mutex);
        let handle = std::thread::spawn(move || {
            *lock_tracked(&clone) += 1;
        });
        handle.join().unwrap();
        *lock_tracked(&mutex) += 1;
        assert_eq!(*mutex.lock_or_recover(), 2);
    }

    /// 影响宿主的读改写路径必须能**知道**这次取锁是从毒化恢复来的 —— 否则它会把
    /// 一份可能半写的状态写回 DAW。
    #[test]
    fn checked_recovery_reports_poison_to_host_facing_callers() {
        let mutex = Arc::new(Mutex::new(7_u32));
        let (_guard, poisoned) = mutex.lock_or_recover_checked();
        assert!(!poisoned, "未毒化时必须是 false（正常路径不受影响）");
        drop(_guard);
        let clone = Arc::clone(&mutex);
        let _ = std::thread::spawn(move || {
            let _guard = clone.lock_or_recover();
            panic!("poison the mutex");
        })
        .join();
        let (guard, poisoned) = mutex.lock_or_recover_checked();
        assert!(poisoned, "毒化恢复必须报告 true");
        assert_eq!(*guard, 7);
    }
}
