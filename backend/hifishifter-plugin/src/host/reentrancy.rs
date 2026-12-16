//! 宿主调用的**重入守卫**与看门狗。
//!
//! 【为什么需要它】宿主 API 会在**同一条线程上同步**回调插件：REAPER 的
//! `UpdateItem` / `UpdateArrange` 立刻触发 ARA 的 `beginEditing` / `endEditing`。
//! 于是"一次编辑"在那条线程上是**嵌套**的 —— 宿主调用里跑着我们的 ARA 回调，回调里
//! 又可能回到宿主。没有这一层记账时，回调无法判断自己正处在一次宿主调用里，于是它
//! 会走那条"准备一次完整合成并等 worker"的重路径。
//!
//! 现场后果（2026-11-25，REAPER 7.8.5）：`文件 → 导入媒体` 之后主线程在
//! `endEditing` 里等 `wait_idle_until(2 s)`，Windows 记录 `AppHangB1`
//! ——"stopped interacting with Windows and was closed"。这不是崩溃，是**主线程不泵
//! 消息**。上界（2 s）不是零：只要宿主在一个必须立刻返回的回调里等，它就已经在挂起
//! 的路上了。
//!
//! 【为什么是线程局部的深度计数而不是全局标志】"在宿主调用里"是**每条线程**的事实：
//! 编辑器命令线程把工作投递到宿主线程时，投递方自己并没有在宿主调用里。全局标志会
//! 让投递方也误判成"在重入"，于是它在该等的地方不等 —— 首快照就永远发不出去。
//!
//! 【为什么守卫是 RAII 而不是成对的 enter/leave】宿主调用的失败路径极多（`?` 满地
//! 都是），成对调用迟早会漏一个 `leave`，而漏掉的后果是**永久**认为自己在重入：
//! 此后所有准备都只排队、不执行，表现是"编辑之后永远不生效"。

use super::stall_watch::{mark, StallTicket};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

thread_local! {
    /// 本线程当前嵌了几层宿主调用（0 = 不在宿主调用里）。
    static HOST_CALL_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// 一次宿主调用超过这么久就记一行 —— 宿主的 UI 线程被占住 2 s，用户已经在感觉"卡"。
const HOST_CALL_WARN: Duration = Duration::from_millis(2000);

/// 一次 ARA 回调超过这么久就值得留一行（Debug）：**我们吃掉了大半个音频块**。
///
/// 【为什么阈值是 8 ms，而不是原来的 1000 ms】旧阈值只能抓到"已经挂起"，抓不到
/// "正在被我们拖慢"。现场 52 对 `beginEditing`/`endEditing` 每对约 55 ms，累计
/// 3.2 s —— 而 1 s 的阈值让这 3.2 s 里**一行都没有**。宿主一次音频块是 512 帧 @48 kHz
/// = 10.7 ms；8 ms 是"这一轮我们占了大半块"的量级，也是本条读数第一次能当**性能
/// 基线**用（而不只是事故证据）的地方。
const ARA_CALLBACK_NOTE: Duration = Duration::from_millis(8);

/// 越过这一档升到 Info：宿主已经开始掉消息 / 掉帧，用户能感觉到。
const ARA_CALLBACK_SLOW: Duration = Duration::from_millis(50);

/// 越过这一档升到 Warn：Windows 有把窗口画成"未响应"的风险。
const ARA_CALLBACK_STALL: Duration = Duration::from_millis(250);

/// 同一类回调的 Debug 读数之间至少隔这么久（自节流）。
///
/// 【为什么不能用 `emit_limited_key` 的 10 s 窗口】那个窗口回答的是"这一类回调**一直**
/// 很慢吗"；本条要回答的是"**每一次**回调花了多少"。现场 52 对回调落在 3.2 s 里，
/// 10 s 窗口只会留下 1 行 —— 而那正是前几轮看不见扇出的原因之一。100 ms 保住
/// "每一对都看得见"（5 对/秒），稳态下每类每秒最多 10 行。
const ARA_CALLBACK_NOTE_GAP: Duration = Duration::from_millis(100);

/// 每类回调上一次输出 Debug 读数的时间。
///
/// 【为什么是一张表而不是一个原子量】"哪一类回调慢"才是要回答的问题；共用一个时间戳
/// 会让 `end_editing` 把 `create_playback_region` 的读数挤掉。
static CALLBACK_NOTE_AT: OnceLock<Mutex<HashMap<&'static str, Instant>>> = OnceLock::new();

/// 当前正在执行的宿主回调栈（由 `AraCallbackGuard` 的进出维护）。
///
/// 【为什么需要它】`host marshal timeout` 只写了等待线程名，没写宿主线程当时在跑
/// 什么；没有这一格，timeout 无法归因到某个 ARA 回调 / 某次 beginEditing。
static CALLBACK_STACK: OnceLock<Mutex<Vec<(&'static str, Instant)>>> = OnceLock::new();

/// 最近一次完成的宿主回调（名，耗时毫秒）。
static LAST_CALLBACK: OnceLock<Mutex<Option<(&'static str, u64)>>> = OnceLock::new();

fn callback_stack() -> &'static Mutex<Vec<(&'static str, Instant)>> {
    CALLBACK_STACK.get_or_init(|| Mutex::new(Vec::new()))
}

fn last_callback_state() -> &'static Mutex<Option<(&'static str, u64)>> {
    LAST_CALLBACK.get_or_init(|| Mutex::new(None))
}

fn mark_callback_entered(name: &'static str) {
    callback_stack()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .push((name, Instant::now()));
}

fn mark_callback_finished(name: &'static str, elapsed: Duration) {
    {
        let mut stack = callback_stack()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(position) = stack.iter().rposition(|(entry, _)| *entry == name) {
            stack.remove(position);
        }
    }
    let elapsed_ms = elapsed.as_millis().min(u64::MAX as u128) as u64;
    *last_callback_state()
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = Some((name, elapsed_ms));
}

/// 当前宿主回调名与已持续毫秒（供 `host marshal timeout` 归因）。
pub(crate) fn current_callback() -> Option<(&'static str, u64)> {
    let stack = callback_stack()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    stack
        .last()
        .map(|(name, started)| (*name, started.elapsed().as_millis() as u64))
}

/// 最近一次完成的宿主回调（名，耗时毫秒）。
pub(crate) fn last_completed_callback() -> Option<(&'static str, u64)> {
    *last_callback_state()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

/// 每类 ARA 回调的**累计**耗时汇总窗口。
///
/// 【为什么必须有】旧读数只对超过 8/50/250 ms 的**单次**回调打一行；现场批量创建
/// 54 个实例时，每个实例 30+ 个 0.1–2 ms 的回调没有任何一次过阈值，累计却是秒级。
/// 这份账本把 count / total / max 按回调名累进固定桶，每 5 s 输出一行
/// `[ara] callback total name=… n=… total_ms=… max_ms=…`。
const CALLBACK_TOTAL_WINDOW: Duration = Duration::from_secs(5);

/// 固定回调桶的名字表（16 个）。未知名字落到最后一格 `other`。
const CALLBACK_BUCKET_NAMES: [&str; 16] = [
    "begin_editing",
    "end_editing",
    "create_playback_region",
    "update_playback_region",
    "destroy_playback_region",
    "setActive",
    "getState",
    "setState",
    "count_playback_regions",
    "begin_editing_skips",
    "end_editing_skips",
    "audio_source_samples_access",
    "audio_source_read",
    "audio_modification",
    "other",
    "unknown",
];

struct CallbackBucket {
    count: AtomicU64,
    total_ns: AtomicU64,
    max_ns: AtomicU64,
}

impl CallbackBucket {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total_ns: AtomicU64::new(0),
            max_ns: AtomicU64::new(0),
        }
    }
}

static CALLBACK_BUCKETS: [CallbackBucket; 16] = [
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
    CallbackBucket::new(),
];
static CALLBACK_TOTAL_CLOCK: OnceLock<Instant> = OnceLock::new();
static CALLBACK_TOTAL_LAST_FLUSH_MS: AtomicU64 = AtomicU64::new(0);

fn callback_bucket_index(name: &str) -> usize {
    CALLBACK_BUCKET_NAMES
        .iter()
        .position(|known| *known == name)
        .unwrap_or(14)
}

/// 记一次 ARA 回调的耗时（累加账本；不依赖单次阈值）。
pub(crate) fn note_callback_total(name: &'static str, elapsed: Duration) {
    let index = callback_bucket_index(name);
    let ns = elapsed.as_nanos().min(u64::MAX as u128) as u64;
    let bucket = &CALLBACK_BUCKETS[index];
    bucket.count.fetch_add(1, Ordering::Relaxed);
    bucket.total_ns.fetch_add(ns, Ordering::Relaxed);
    let mut current = bucket.max_ns.load(Ordering::Relaxed);
    while ns > current {
        match bucket
            .max_ns
            .compare_exchange_weak(current, ns, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => break,
            Err(observed) => current = observed,
        }
    }
    let clock = CALLBACK_TOTAL_CLOCK.get_or_init(Instant::now);
    let now_ms = clock.elapsed().as_millis() as u64;
    let previous = CALLBACK_TOTAL_LAST_FLUSH_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(previous) < CALLBACK_TOTAL_WINDOW.as_millis() as u64 {
        return;
    }
    if CALLBACK_TOTAL_LAST_FLUSH_MS
        .compare_exchange(previous, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    for (i, bucket) in CALLBACK_BUCKETS.iter().enumerate() {
        let count = bucket.count.swap(0, Ordering::AcqRel);
        if count == 0 {
            continue;
        }
        let total = bucket.total_ns.swap(0, Ordering::AcqRel);
        let max = bucket.max_ns.swap(0, Ordering::AcqRel);
        log::info!(
            "[ara] callback total name={} n={count} total_ms={:.1} max_ms={:.1} thread={:?}",
            CALLBACK_BUCKET_NAMES[i],
            total as f64 / 1_000_000.0,
            max as f64 / 1_000_000.0,
            std::thread::current().id()
        );
    }
}

/// 看门狗开关（环境变量 `HFS_HOST_WATCHDOG=0` 关闭）。
///
/// 【为什么要开关】看门狗只在**事后**写一行（它不改行为），但现场排障时"日志里多了
/// 一类行"本身就是需要解释的变化。留一个一键关掉的开关，与 `HFS_PINNED_FEED` 同一
/// 条纪律：新读数可以先关掉再对比。
///
/// 【为什么用 OnceLock】它在音频线程与宿主线程上都会被读到；getenv 只在进程内第一次
/// 发生，之后是一次原子读。
pub(crate) fn watchdog_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("HFS_HOST_WATCHDOG").is_ok_and(|value| value == "0" || value == "false")
    })
}

/// 一次宿主调用的 RAII 守卫。
///
/// 它只做两件事：把"本线程正在宿主调用里"变成可读的事实，以及在这一层退出时量一次
/// 耗时。它**不**禁止重入 —— 宿主本来就会重入，我们要做的是让回调**知道**自己在重入。
pub(crate) struct HostCallGuard {
    kind: &'static str,
    started: Instant,
    /// 【为什么守卫要顺带登记到停滞表里】`Drop` 只看得见"返回了但很慢"，看不见
    /// "永远不返回"。而后者才是宿主失去响应的那一种。登记与归还都在这里，两件事
    /// 共享同一个生命周期 —— 分成两处写必然有一天只改了一处。
    _stall: StallTicket,
}

impl HostCallGuard {
    /// 进入一次宿主调用。`kind` 同时是日志里的名字与看门狗的限流键。
    pub(crate) fn enter(kind: &'static str) -> Self {
        HOST_CALL_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
        Self {
            kind,
            started: Instant::now(),
            _stall: StallTicket::enter(kind),
        }
    }

    /// 本调用现在走到哪个阶段（写进停滞看门狗的表）。
    ///
    /// 【为什么是方法而不是自由函数】读方永远希望"这个阶段属于**这一次**调用"。
    /// 写成方法，调用点就必须先拿到守卫，于是"没有守卫却在写标记"变得不可能。
    #[allow(dead_code)]
    pub(crate) fn mark(&self, stage: &'static str) {
        mark(stage);
    }
}

impl Drop for HostCallGuard {
    fn drop(&mut self) {
        HOST_CALL_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        // 【为什么只在最外层计时】内层守卫的耗时已经包含在外层里；每层都报会让一次
        // 慢调用写成十几行。而"慢"这件事本来就是整条调用链的属性。
        if HOST_CALL_DEPTH.with(Cell::get) > 0 {
            return;
        }
        let elapsed = self.started.elapsed();
        if elapsed < HOST_CALL_WARN || !watchdog_enabled() {
            return;
        }
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "host.call.exceeded",
            format_args!(
                "[host] call {} took {}ms on thread {:?}; the host UI thread was blocked for that long",
                self.kind,
                elapsed.as_millis(),
                std::thread::current().id()
            ),
        );
    }
}

/// 本线程此刻是不是正处在一次宿主调用里。
///
/// 读者只有一个方向：**是 ⇒ 不许等**。任何会阻塞在另一个线程上的动作
/// （`wait_idle_until`、`on_host`、锁序未知的跨线程等待）都必须在这条判据上让路。
pub(crate) fn in_host_call() -> bool {
    HOST_CALL_DEPTH.with(Cell::get) > 0
}

/// 本线程是不是**任何**意义上的宿主线程（宿主调用里，或带宿主线程角色）。
///
/// 【为什么不是把 `in_host_call` 直接放宽成这个】两者回答的问题不同，且已有读者依赖
/// 精确的那个：`kick_peaks`（`host::reaper::media`）用 `in_host_call()` 判断「现在是
/// 不是另一次宿主调用内部」，而视图节拍线程**正是**它想拒绝的那种场合 —— 但 ARA 模型
/// 回调不是。把它们并成一个函数会让「导入后建峰值」在节拍线程上被静默跳过。
///
/// 【谁该用这个】所有**会等待**的入口：它们要的是「这条线程上不许等」，而不是
/// 「我们正处在一次宿主调用里」。
pub(crate) fn on_host_thread() -> bool {
    in_host_call() || crate::host::thread_mark::host_thread_role().is_some()
}

/// 一次 ARA 回调的 RAII 守卫（与 HostCallGuard 同一形状，独立阈值与限流键）。
///
/// 【为什么与宿主调用分开】两者的成因不同：宿主调用慢 = 宿主 API 慢；ARA 回调慢 =
/// **我们**在宿主直接进入的代码里做了重活。混成一个键之后，"到底是我们慢还是宿主慢"
/// 又变成需要读源码才能回答的问题。
pub(crate) struct AraCallbackGuard {
    name: &'static str,
    started: Instant,
    /// 同 `HostCallGuard` 的那一格：ARA 回调才是宿主主线程被我们占住的那条路。
    _stall: StallTicket,
}

impl AraCallbackGuard {
    pub(crate) fn enter(name: &'static str) -> Self {
        mark_callback_entered(name);
        Self {
            name,
            started: Instant::now(),
            _stall: StallTicket::enter(name),
        }
    }

    /// 本回调现在走到哪个阶段（写进停滞看门狗的表）。
    #[allow(dead_code)]
    pub(crate) fn mark(&self, stage: &'static str) {
        mark(stage);
    }
}

impl Drop for AraCallbackGuard {
    fn drop(&mut self) {
        let elapsed = self.started.elapsed();
        mark_callback_finished(self.name, elapsed);
        // 【累计账本永远记】单次阈值看不见"很多次小回调"；见 CALLBACK_TOTAL_WINDOW。
        note_callback_total(self.name, elapsed);
        if !watchdog_enabled() {
            return;
        }
        if elapsed < ARA_CALLBACK_NOTE {
            return;
        }
        // 【三档而不是一档】见三个常量的说明：8 ms 是"我们吃了半个音频块"，50 ms 是
        // 宿主开始掉消息，250 ms 是窗口会被画成"未响应"。分级之后同一行读数既能当
        // 性能基线（Debug）也能当事故证据（Warn），不必为了看基线把 Warn 阈值降下来
        // —— 那样等于用一个必然刷屏的键换来一条再也读不清的日志。
        let (level, tier) = if elapsed >= ARA_CALLBACK_STALL {
            (log::Level::Warn, "stall")
        } else if elapsed >= ARA_CALLBACK_SLOW {
            (log::Level::Info, "slow")
        } else {
            // 【只有这一档自节流】50 ms 以上是事故，每一次都要留下；8~50 ms 是基线，
            // 每 100 ms 一行已经足够看出"这一轮有多慢"。
            if !callback_note_due(self.name) {
                return;
            }
            (log::Level::Debug, "note")
        };
        // 【键里带档位】三档回答三个不同的问题；共用一个键时"从 slow 掉回 note"会把
        // 前一条读数挤掉，于是日志里只剩最不严重的那一档。
        let key = match tier {
            "stall" => "ara.callback.stall",
            "slow" => "ara.callback.slow",
            _ => "ara.callback.note",
        };
        hifishifter_kernel::log_limiter::emit_limited_key(
            level,
            key,
            format_args!(
                "[ara] callback {} took {}ms on thread {:?} (tier={tier}); the host cannot pump while it runs",
                self.name,
                elapsed.as_millis(),
                std::thread::current().id()
            ),
        );
    }
}

/// 这一类回调的 Debug 读数现在到点了吗（顺手把它记成"刚报过"）。
///
/// 【为什么判定与记账是同一个函数】两者分开时，"到点了"与"记下了"之间任何一条早退
/// 都会让时间戳不动 —— 于是这一类回调**每一轮**都重新到点，节流形同虚设。
fn callback_note_due(name: &'static str) -> bool {
    let table = CALLBACK_NOTE_AT.get_or_init(|| Mutex::new(HashMap::new()));
    let now = Instant::now();
    let mut table = table.lock().unwrap_or_else(|error| error.into_inner());
    match table.get(name) {
        Some(last) if now.duration_since(*last) < ARA_CALLBACK_NOTE_GAP => false,
        _ => {
            table.insert(name, now);
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **不变量：守卫内 `in_host_call()` 为真，离开后为假。**
    #[test]
    fn a_guard_marks_the_thread_and_clears_on_drop() {
        assert!(!in_host_call());
        {
            let _guard = HostCallGuard::enter("test");
            assert!(in_host_call());
            {
                let _nested = HostCallGuard::enter("nested");
                assert!(in_host_call());
            }
            assert!(in_host_call(), "内层退出不得清掉外层的标记");
        }
        assert!(!in_host_call());
    }

    /// **不变量：panic 展开也会把标记清掉。**
    ///
    /// 【为什么钉死】漏掉这一次复位，本线程此后**永远**认为自己在宿主调用里 ——
    /// 所有准备都只排队不执行，用户看到的是"编辑之后永远不生效"，而日志里没有一行
    /// 异常。RAII 的全部意义就是这条。
    #[test]
    fn a_panicking_host_call_still_clears_the_marker() {
        let outcome = std::panic::catch_unwind(|| {
            let _guard = HostCallGuard::enter("test");
            panic!("boom");
        });
        assert!(outcome.is_err());
        assert!(!in_host_call());
    }

    /// 标记是**每条线程**的事实：另一条线程不受影响。
    #[test]
    fn the_marker_is_thread_local() {
        let _guard = HostCallGuard::enter("test");
        let seen = std::thread::spawn(in_host_call).join().unwrap();
        assert!(!seen, "别的线程不得继承宿主调用标记");
        assert!(in_host_call());
    }

    /// ARA 回调守卫不改变宿主调用标记（两者是不同的事实）。
    #[test]
    fn an_ara_callback_guard_does_not_mark_a_host_call() {
        let _callback = AraCallbackGuard::enter("test");
        assert!(!in_host_call());
    }
}
