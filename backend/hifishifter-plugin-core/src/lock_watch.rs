//! 阻塞**之前**登记的锁等待表：给"卡死时日志一个字都没有"一个名字。
//!
//! 【为什么慢锁探针不够】`sync::note_slow_lock` 只在**取到锁之后**才写一行。正常竞争
//! 下那是对的（"等了 62 ms"是一条有用的读数）；而真正需要解释的现场是**永远取不到**
//! —— 那一行永远不会出现，日志于是停在卡死前最后一条无关的 INFO 上。现场会话
//! `4d31ef6199f00c75` 的日志尾就是这样：`STALL end_editing for 2212ms` 之后一个字都没有。
//!
//! 【为什么是"阻塞前登记"而不是"超时定时器"】定时器要挂在**被卡住的那条线程**上才有
//! 机会触发，而那条线程正是卡住的。只有另一条线程（停滞看门狗）定期扫表，才能观察到
//! "这一项已经等了很久还没归还"。
//!
//! 【为什么是固定槽位 + 原子量】登记发生在每一次**真的竞争**的取锁上，其中包含宿主
//! 线程与音频线程。一次 `Mutex` 争用就会把"测量"变成新的阻塞源，而那正是要消除的东西。
//! 固定槽位让登记是一次 CAS、读取是一次顺序扫描，全程无锁。

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// 同时在飞的锁等待上限。
///
/// 【为什么是 32】真的会同时卡住的取锁点是个位数（现场三条）；32 个槽位 ≈ 一次 1 KB
/// 的顺序扫描，1 Hz 采样下代价可以忽略。溢出时**不登记**而不是覆盖：覆盖会把一条
/// 已经等了三秒的记录换成一条刚等 1 ms 的，恰好丢掉要解释的那一条。
pub const LOCK_WAIT_SLOTS: usize = 32;

/// 一个槽位：一次在飞的取锁等待。
struct Slot {
    active: AtomicBool,
    /// 锁的名字（`&'static str`：指针 + 长度两个原子量）。
    name_ptr: AtomicUsize,
    name_len: AtomicUsize,
    /// 取锁位置的文件名（`&'static str`）。
    file_ptr: AtomicUsize,
    file_len: AtomicUsize,
    /// 取锁位置的行号。
    line: AtomicU64,
    /// 登记线程的序号。
    thread: AtomicU64,
    /// 开始等待的单调时刻（相对 `EPOCH` 的微秒）。
    started_us: AtomicU64,
    /// 这一条已经报过没有（同一次等待只报一行）。
    reported: AtomicBool,
}

impl Slot {
    const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            name_ptr: AtomicUsize::new(0),
            name_len: AtomicUsize::new(0),
            file_ptr: AtomicUsize::new(0),
            file_len: AtomicUsize::new(0),
            line: AtomicU64::new(0),
            thread: AtomicU64::new(0),
            started_us: AtomicU64::new(0),
            reported: AtomicBool::new(false),
        }
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_SLOT: Slot = Slot::new();

static SLOTS: [Slot; LOCK_WAIT_SLOTS] = [EMPTY_SLOT; LOCK_WAIT_SLOTS];

/// 进程启动时刻：所有时间读数都是相对它的微秒。
static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn epoch() -> Instant {
    *EPOCH.get_or_init(Instant::now)
}

static NEXT_SERIAL: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// 本线程的稳定序号（只用于日志里区分"哪条线程"）。
    static SERIAL: u64 = NEXT_SERIAL.fetch_add(1, Ordering::AcqRel);
}

fn thread_serial() -> u64 {
    SERIAL.with(|serial| *serial)
}

/// 把 `&'static str` 拆成两个原子量能装下的形状。
fn split(text: &'static str) -> (usize, usize) {
    (text.as_ptr() as usize, text.len())
}

/// 从两个原子量还原 `&'static str`。
///
/// # Safety
///
/// 指针与长度只由 `split` 写入，而它只接受 `&'static str` —— 因此还原出的切片指向
/// 的字节在整个进程生命周期内都有效。
unsafe fn join(ptr: usize, len: usize) -> &'static str {
    if ptr == 0 {
        return "";
    }
    // SAFETY: 见函数文档。
    unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr as *const u8, len)) }
}

/// 一次在飞的取锁等待被观察到的形状。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LockWaitReport {
    /// 锁的名字（调用方给的稳定标识，例如 `document.transaction`）。
    pub name: &'static str,
    /// 取锁位置的文件名。
    pub file: &'static str,
    /// 取锁位置的行号。
    pub line: u32,
    /// 登记线程的序号。
    pub thread: u64,
    /// 已经等了多久。
    pub waited: Duration,
}

/// 一次在飞的取锁等待。`Drop` 时归还槽位。
///
/// 【为什么是 RAII 而不是"取到之后手动注销"】阻塞取锁有两条返回路径（正常拿到、毒化
/// 后拿到），未来还可能加超时。手动注销漏一条，表里就永久留一条"等了 40 分钟"的假
/// 记录 —— 那种噪声会让人再也不信这张表。
pub struct LockWait {
    slot: usize,
}

impl LockWait {
    /// 登记一次取锁等待（看门狗关掉时它只做一次原子读）。
    ///
    /// 【什么时候调】**只有 `try_lock` 已经失败之后**。无竞争的取锁不能经过这里：
    /// 那是热路径，而这里有一次 CAS 与一次时钟读数。
    pub fn enter(name: &'static str, file: &'static str, line: u32) -> Self {
        for (index, slot) in SLOTS.iter().enumerate() {
            if slot
                .active
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }
            let (name_ptr, name_len) = split(name);
            let (file_ptr, file_len) = split(file);
            slot.name_ptr.store(name_ptr, Ordering::Release);
            slot.name_len.store(name_len, Ordering::Release);
            slot.file_ptr.store(file_ptr, Ordering::Release);
            slot.file_len.store(file_len, Ordering::Release);
            slot.line.store(line as u64, Ordering::Release);
            slot.thread.store(thread_serial(), Ordering::Release);
            slot.reported.store(false, Ordering::Release);
            slot.started_us
                .store(epoch().elapsed().as_micros() as u64, Ordering::Release);
            return Self { slot: index };
        }
        Self { slot: usize::MAX }
    }
}

impl Drop for LockWait {
    fn drop(&mut self) {
        if self.slot == usize::MAX {
            return;
        }
        SLOTS[self.slot].active.store(false, Ordering::Release);
    }
}

/// 扫一遍表，返回**第一条**已经超过阈值的在飞等待。
///
/// 【为什么是纯读】看门狗线程与测试都要它；把"判定"与"写日志"分开，测试就能在没有
/// 日志后端的情况下钉住判据。
pub fn stalled(threshold: Duration) -> Option<LockWaitReport> {
    scan(threshold).next()
}

fn scan(threshold: Duration) -> impl Iterator<Item = LockWaitReport> {
    let now = epoch().elapsed().as_micros() as u64;
    let threshold_us = threshold.as_micros() as u64;
    SLOTS.iter().filter_map(move |slot| {
        if !slot.active.load(Ordering::Acquire) {
            return None;
        }
        let started = slot.started_us.load(Ordering::Acquire);
        let waited_us = now.saturating_sub(started);
        if waited_us < threshold_us {
            return None;
        }
        // SAFETY: 指针只由 `split` 写入（`&'static str`）。
        let (name, file) = unsafe {
            (
                join(
                    slot.name_ptr.load(Ordering::Acquire),
                    slot.name_len.load(Ordering::Acquire),
                ),
                join(
                    slot.file_ptr.load(Ordering::Acquire),
                    slot.file_len.load(Ordering::Acquire),
                ),
            )
        };
        Some(LockWaitReport {
            name: if name.is_empty() { "?" } else { name },
            file,
            line: slot.line.load(Ordering::Acquire) as u32,
            thread: slot.thread.load(Ordering::Acquire),
            waited: Duration::from_micros(waited_us),
        })
    })
}

/// 把"这一条已经报过"记下来（同一次等待只报一行）。
fn note_reported(report: LockWaitReport) -> bool {
    for slot in SLOTS.iter() {
        if !slot.active.load(Ordering::Acquire) {
            continue;
        }
        let (ptr, len) = split(report.name);
        if slot.name_ptr.load(Ordering::Acquire) == ptr
            && slot.name_len.load(Ordering::Acquire) == len
            && slot.line.load(Ordering::Acquire) == report.line as u64
            && slot.thread.load(Ordering::Acquire) == report.thread
        {
            return !slot.reported.swap(true, Ordering::AcqRel);
        }
    }
    false
}

/// 打印所有超过阈值的在飞等待；返回是否打印了任何一行。
///
/// 【为什么整表打印而不是只打第一条】卡死现场通常不止一条：A 持着 X 等 Y、B 持着 Y
/// 等 X。只报第一条会让人以为"只有一个受害者"，而真正的结论是那条**环**。
pub fn dump_if_stalled(threshold: Duration) -> bool {
    let mut dumped = false;
    for report in scan(threshold) {
        if !note_reported(report) {
            continue;
        }
        dumped = true;
        log::error!(
            "[lock] thread={} waiting {} ms at {}:{} for {}",
            report.thread,
            report.waited.as_millis(),
            report.file,
            report.line,
            report.name,
        );
    }
    dumped
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **不变量：一次不归还的等待会被点名，并带上位置与锁名。**
    ///
    /// 【为什么这条测试是本轮的核心】现场挂起的形状是"进程安静地冻住、日志里一个字都
    /// 没有"。这条把"看不见"变成"看得见"。
    #[test]
    fn a_wait_that_never_returns_is_named() {
        let wait = LockWait::enter("test.mutex", "somewhere.rs", 42);
        std::thread::sleep(Duration::from_millis(30));
        let report = stalled(Duration::from_millis(10)).expect("这次等待必须被判成停滞");
        assert_eq!(report.name, "test.mutex");
        assert_eq!(report.file, "somewhere.rs");
        assert_eq!(report.line, 42);
        assert!(report.waited >= Duration::from_millis(10));
        drop(wait);
        // 归还之后就不再是"在飞"的等待。其它测试的槽位可能仍在，所以按名字找。
        let still = scan(Duration::from_millis(0)).any(|report| report.name == "test.mutex");
        assert!(!still, "归还的等待不得再被点名");
    }

    /// 阈值之下的等待不报。
    #[test]
    fn a_short_wait_stays_quiet() {
        let _wait = LockWait::enter("test.short", "somewhere.rs", 7);
        let seen = scan(Duration::from_secs(60)).any(|report| report.name == "test.short");
        assert!(!seen, "没到阈值的等待不得被点名");
    }

    /// 同一次等待只打印一行。
    #[test]
    fn a_wait_is_reported_once() {
        let _wait = LockWait::enter("test.once", "somewhere.rs", 9);
        std::thread::sleep(Duration::from_millis(20));
        assert!(dump_if_stalled(Duration::from_millis(5)), "第一次必须打印");
        // 第二条可能来自别的测试，只断言本槽位不再重复。
        let mut repeated = false;
        for slot in SLOTS.iter() {
            let (ptr, len) = split("test.once");
            if slot.active.load(Ordering::Acquire)
                && slot.name_ptr.load(Ordering::Acquire) == ptr
                && slot.name_len.load(Ordering::Acquire) == len
            {
                repeated = slot.reported.load(Ordering::Acquire);
            }
        }
        assert!(repeated, "本槽位必须已经记成已报");
    }
}
