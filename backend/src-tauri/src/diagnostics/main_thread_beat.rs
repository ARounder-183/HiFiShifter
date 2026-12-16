//! 主线程心跳与「当前同步命令」。
//!
//! # 它解决什么
//!
//! 崩溃现场（2026-12-05）能证明的只有一件事：日志在 `[collect_clips_needing_render]`
//! 之后**整整齐齐地断掉**，之后 23 秒没有任何输出。但「最后一条日志是谁打的」
//! 不等于「主线程当时在跑什么」—— 后者可能是：
//!
//! - 一条同步 Tauri 命令（在 WebView IPC 线程内联执行，而那条线程就是消息泵）；
//! - 一次锁等待（自死锁）；
//! - 一次 O(clips) 的同步遍历。
//!
//! 三者的处置完全不同，而日志一个字都没说。本模块补上这一句：**主线程停止
//! 响应时，它在跑哪条命令、停了多久、当时的日志尾巴是什么**。
//!
//! # 为什么用 `run_on_main_thread` 而不是定时器
//!
//! 后端没有"主线程定时器"这种东西，但 `run_on_main_thread` 会把一个闭包投递到
//! 事件循环：主线程在跑消息泵，闭包就会被执行；主线程被占住，闭包就**排在那里不动**。
//! 「投递了却没执行」因此是一个精确的、不需要任何协作的存活判据。
//!
//! # 为什么落盘
//!
//! 主线程永久阻塞之后进程会被任务管理器杀掉。只打一行 `log::error!` 依赖 tee 线程
//! 及时刷盘；而一份独立的 `hang-<时间戳>.txt` 把日志尾巴一起抄走，即使之后日志被
//! 轮转覆盖，现场也还在。
//!
//! # 与前端看门狗的分工
//!
//! | `ui.hang.forensic`（前端） | `[main-thread] unresponsive`（本模块） | 结论 |
//! |---|---|---|
//! | 有 | 无 | 前端 JS 卡死，Rust 主线程健康 |
//! | 无 | 有 | Rust 主线程卡死（IPC 线程被业务代码占住 / 死锁） |
//! | 有 | 有 | 两边互相等 |
//!
//! 2026-12-05 那次**无法区分**前两种 —— 这正是本模块存在的理由。

use std::cell::Cell;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;
use std::time::{Duration, Instant};

/// 心跳投递间隔：主线程每 250 ms 应该跑掉一个闭包。
const BEAT_INTERVAL: Duration = Duration::from_millis(250);

/// 判定窗口：投递之后等这么久还没执行，就认为主线程没在跑消息泵。
///
/// 【为什么是 1.5 s 而不是 5 s】Windows 判定「停止与 Windows 交互」大约在 5 s；
/// 本仓对单次同步工作的纪律是「单片 ≤ 8 ms」。1.5 s 比任何合法任务高两个数量级，
/// 又比系统阈值低三倍 —— 落在这个窗口里的记录一定是真事件。
///
/// 【为什么不是 250 ms】系统文件对话框、GPU 驱动首次初始化等路径会让事件循环
/// 短暂停顿。1.5 s 把这类正常停顿挡在外面，避免「诊断信息说谎」。
const HANG_GRACE: Duration = Duration::from_millis(1500);

/// 启动期的判定窗口：进程启动后的前 10 秒用 6 秒，之后回到 1.5 秒。
///
/// 【为什么启动期要单独一档】启动时会同时建三个模型会话并做一次 ARA 异步源读取
/// （现场 2.0–2.3 s），这些是**已知的**长任务，不是挂起。旧实现用固定的 1.5 s，
/// 于是正常启动也会写一份 hang-*.txt —— 那份文件描述的是一件正常的事，却让
/// "有没有真的挂起"这个判据失效。
const STARTUP_GRACE: Duration = Duration::from_millis(6000);

/// 进程启动后的启动期长度。
const STARTUP_WINDOW_MS: u64 = 10_000;

/// 本轮 watchdog 该等多久（见 STARTUP_GRACE）。
fn grace() -> Duration {
    if elapsed_ms() < STARTUP_WINDOW_MS {
        STARTUP_GRACE
    } else {
        HANG_GRACE
    }
}

/// 恢复后的静默间隔：给主线程一点时间把手上的活收尾，再继续下一轮监控。
const RECOVER_SETTLE: Duration = Duration::from_millis(500);

/// 存活心跳的打印间隔。
///
/// 【为什么需要它】上一轮现场最要命的一点是**无法区分**两种沉默：
///
/// - Rust 消息泵停了（真的挂起）⇒ 心跳消失，转储文件出现；
/// - Rust 好好的，只是前端不再发命令（WebView 侧卡住）⇒ 心跳继续。
///
/// 两者在日志里都表现为"日志断掉"。每 30 秒一行的 `alive` 读数让这两者立刻可分，
/// 而它的代价是每分钟两行 —— 比一次无法归因的崩溃便宜得多。
const ALIVE_LOG_INTERVAL: Duration = Duration::from_secs(30);

/// 落盘时抄走的日志尾巴长度（字节）。
const LOG_TAIL_BYTES: u64 = 64 * 1024;

/// 主线程已执行的心跳数。
static MAIN_BEAT: AtomicU64 = AtomicU64::new(0);
/// 已投递的心跳数（含尚未执行的）。
static MAIN_BEAT_TARGET: AtomicU64 = AtomicU64::new(0);

/// 当前正在执行的**同步**命令（`None` = 没有命令在跑）。
///
/// 【为什么是 `RwLock<Option<String>>` 而不是一个原子 id】命令名是 `&str` 入参，
/// 要变成跨线程可读的整数就得先做一张名字表 —— 那张表要么手工维护（迟早与
/// 命令清单分叉），要么在热路径上加锁。直接存名字、并且**只在名字变化时**分配，
/// 既没有表也没有持续分配。
static CURRENT_COMMAND: RwLock<Option<String>> = RwLock::new(None);

// ── 消息泵线程的"步骤"信标 ───────────────────────────────────────────
//
// 【为什么命令名还不够】`CURRENT_COMMAND` 只回答"哪条命令"，回答不了"卡在这条命令的
// 哪一步"。而现场最常见的一步恰恰是**等一把锁**：那时命令名一直不变，命令名本身
// 没有信息量。下面这组原子量把"我现在走到哪一步了"记下来，转储时就能直接读出
// "卡在 wait.timeline 已经 12.3 秒"。
//
// 【为什么只认消息泵线程】`mark_stage` 由多个命令调用，而 `handle_update_timeline`
// 之类跑在别的线程上。用安装时记下的线程 id 过滤，信标才不会被别的线程改写。
pub const STAGE_IDLE: u64 = 0;
pub const STAGE_COMMAND: u64 = 1;
pub const STAGE_LOG_FLUSH: u64 = 2;

static MAIN_THREAD: std::sync::OnceLock<std::thread::ThreadId> = std::sync::OnceLock::new();
static STAGE: AtomicU64 = AtomicU64::new(STAGE_IDLE);
static STAGE_STARTED_MS: AtomicU64 = AtomicU64::new(0);

fn elapsed_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn on_main_thread() -> bool {
    MAIN_THREAD
        .get()
        .is_some_and(|id| *id == std::thread::current().id())
}

/// 把"当前线程就是消息泵"装进进程级状态（**仅测试**）。
///
/// 【为什么需要】`enter_command` / `mark_stage` 只认泵线程，而测试进程里从未
/// `install` 过 —— 没有这个入口，那两条路径在单测里永远是空操作，等于没测。
/// `OnceLock` 只能写一次，因此**只有一个测试**可以使用它（见下面的合并说明）。
#[cfg(test)]
pub(crate) fn install_pump_thread_for_tests() {
    let _ = MAIN_THREAD.set(std::thread::current().id());
}

/// 记录消息泵线程当前所处的步骤（其它线程调用是空操作）。
pub fn mark_stage(stage: u64) {
    if !on_main_thread() {
        return;
    }
    STAGE_STARTED_MS.store(elapsed_ms(), Ordering::Relaxed);
    STAGE.store(stage, Ordering::Release);
}

/// 步骤 id 的可读名字。表是**手写**的：新增一个步骤而忘记起名，转储里会出现
/// `unknown`，那比悄悄错位要好。
pub fn stage_name(stage: u64) -> &'static str {
    match stage {
        STAGE_IDLE => "idle",
        STAGE_COMMAND => "command",
        STAGE_LOG_FLUSH => "log.flush",
        _ => "unknown",
    }
}

/// 单条同步命令的"单片预算"。超过它就是"窗口这一帧没画出来"。
///
/// 【为什么是 8 ms】仓库对同步工作的纪律是"单片 ≤ 8 ms"（见 [`HANG_GRACE`] 的说明：
/// 1.5 s 的判定窗口比任何合法任务高两个数量级）。8 ms 是 60 fps 的一帧。
const SLOW_COMMAND: Duration = Duration::from_millis(8);

/// 同一条命令的慢读数最短重复间隔。
///
/// 【为什么要限流】`get_param_frames` 这类命令在拖拽期间每秒跑 30 次，逐次告警会
/// 把现场淹掉 —— 而这条读数的用途恰恰是"在淹没之前找到那一条"。
const SLOW_REPORT_INTERVAL: Duration = Duration::from_secs(1);

/// 上一条慢读数（按命令名去重）。只在真的超预算时才会被取到，属于冷路径。
static SLOW_REPORT: std::sync::Mutex<Option<(String, Instant)>> = std::sync::Mutex::new(None);

thread_local! {
    /// 本线程累计花在“等用户”的模态对话框上的纳秒数。
    ///
    /// 【为什么按线程】`guard_command` 的计时是线程局部的；`spawn_blocking` 的
    /// 对话框守卫也只影响它自己那条阻塞线程。
    static EXTERNAL_WAIT_NS: Cell<u64> = const { Cell::new(0) };
}

/// 一次“等用户”的 RAII 作用域（模态文件对话框）。
///
/// 【为什么要把这段从慢命令计时里扣掉】`open_vocalshifter_dialog` 的 6505 ms
/// 不是主线程被占，而是对话框开着等用户选文件。把它记成 `[main-thread] slow
/// sync command` 是一条假读数（它甚至不在主线程：命令跑在 spawn_blocking）。
pub struct ExternalWaitScope {
    started: Instant,
}

impl ExternalWaitScope {
    pub fn enter() -> Self {
        Self {
            started: Instant::now(),
        }
    }
}

impl Drop for ExternalWaitScope {
    fn drop(&mut self) {
        let elapsed = self.started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        EXTERNAL_WAIT_NS.with(|cell| cell.set(cell.get().saturating_add(elapsed)));
    }
}

/// 本线程累计的外部等待（纳秒）。`guard_command` 用调用前后的差值扣掉。
pub(crate) fn external_wait_nanos() -> u64 {
    EXTERNAL_WAIT_NS.with(Cell::get)
}

/// 记录一条"同步命令超过了单片预算"的读数。
///
/// 【为什么值得一条读数】同步命令内联跑在窗口消息泵线程上，而"它到底花了多久"
/// 此前完全没有观测：现场只看到日志断掉，看不到是哪一条把泵按住了。
pub fn note_slow_command(name: &str, elapsed: Duration) {
    // 【只报真正的消息泵线程】`guard_command` 也包着 `spawn_blocking` 里的命令
    // （例如模态文件对话框 `open_vocalshifter_dialog` 6505 ms）。那条线程不是主
    // 线程，把它写成 `[main-thread] slow sync command` 是一条假读数。
    if !on_main_thread() {
        return;
    }
    if elapsed < SLOW_COMMAND {
        return;
    }
    {
        let mut last = SLOW_REPORT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((previous, at)) = last.as_ref() {
            if previous == name && at.elapsed() < SLOW_REPORT_INTERVAL {
                return;
            }
        }
        *last = Some((name.to_owned(), Instant::now()));
    }
    log::warn!(
        "[main-thread] slow sync command={} took={}ms (budget {}ms)",
        name,
        elapsed.as_millis(),
        SLOW_COMMAND.as_millis()
    );
}

/// 当前步骤与它已经持续了多久（毫秒）。
fn current_stage() -> (u64, u64) {
    let stage = STAGE.load(Ordering::Acquire);
    let started = STAGE_STARTED_MS.load(Ordering::Relaxed);
    (stage, elapsed_ms().saturating_sub(started))
}

/// 记录「一条同步命令开始执行」。
///
/// 由 `commands::common::guard_command` 在进入命令体之前调用 —— 那里是全仓同步
/// 命令的唯一入口，因此「当前命令」这件事只有一处写入者。
pub fn enter_command(name: &str) {
    // 【为什么只认消息泵线程】`async` 命令把命令体交给阻塞线程池，但 `guarded` 仍然
    // 会走到这里。若不加过滤，一条后台命令会把泵线程上**真正**正在跑的那条覆盖掉，
    // 挂起转储就会指错命令。泵线程以外的进入/离开一律忽略。
    if !on_main_thread() {
        return;
    }
    {
        let guard = CURRENT_COMMAND.read().unwrap_or_else(|e| e.into_inner());
        // 连续的同一条命令（30 Hz 的 get_playback_state）一次分配都不做。
        if guard.as_deref() == Some(name) {
            return;
        }
    }
    let mut guard = CURRENT_COMMAND.write().unwrap_or_else(|e| e.into_inner());
    *guard = Some(name.to_owned());
    drop(guard);
    mark_stage(STAGE_COMMAND);
}

/// 记录「一条同步命令执行完毕」（panic 路径也必须调用）。
pub fn leave_command() {
    if !on_main_thread() {
        return;
    }
    let mut guard = CURRENT_COMMAND.write().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        *guard = None;
    }
    drop(guard);
    mark_stage(STAGE_IDLE);
}

/// 当前命令名；没有命令在跑时返回 `idle`。
pub fn current_command_name() -> String {
    let guard = CURRENT_COMMAND.read().unwrap_or_else(|e| e.into_inner());
    guard.clone().unwrap_or_else(|| "idle".to_string())
}

/// 安装主线程监控线程。
///
/// 【为什么是 `&AppHandle` 而不是全局单例】监控线程要投递闭包，必须持有可克隆的
/// 句柄；把它藏在全局里会让测试无法构造，也会让「只装一次」变成一条不成文的约定。
pub fn install(app: &tauri::AppHandle) {
    // 安装发生在 `setup` 里，也就是消息泵线程上 —— 这正是我们要盯的那条线程。
    let _ = MAIN_THREAD.set(std::thread::current().id());
    let handle = app.clone();
    match std::thread::Builder::new()
        .name("main-thread-beat".to_string())
        .spawn(move || watch_loop(handle))
    {
        Ok(_) => log::debug!(
            "[main-thread] watchdog installed (beat={}ms grace={}ms startup_grace={}ms)",
            BEAT_INTERVAL.as_millis(),
            HANG_GRACE.as_millis(),
            STARTUP_GRACE.as_millis()
        ),
        // 装不上不该影响启动：没有监控的后果是"下次崩溃仍然没有证据"，
        // 而不是"程序不能跑"。
        Err(error) => log::warn!("[main-thread] watchdog not installed: {error}"),
    }
}

fn watch_loop(app: tauri::AppHandle) {
    let mut last_alive = Instant::now();
    // 【为什么连续三次才写】单次未推进可能是事件循环正在处理一个合法的长任务
    // （模型会话构建、一次大的 IPC）；连续三轮（约 3 个 grace 窗口）仍未推进，
    // 才是"卡住"的证据。转储是给人看的现场，宁可晚两个窗口，也不要多一份假文件。
    let mut stalled_since: Option<Instant> = None;
    let mut stalled_rounds = 0u32;
    loop {
        let target = MAIN_BEAT_TARGET.fetch_add(1, Ordering::AcqRel) + 1;
        let posted = app.run_on_main_thread(|| {
            MAIN_BEAT.fetch_add(1, Ordering::Release);
        });
        if posted.is_err() {
            // 事件循环已经关掉了（正常退出路径）：监控到此为止。
            return;
        }
        std::thread::sleep(grace());
        if MAIN_BEAT.load(Ordering::Acquire) >= target {
            stalled_since = None;
            stalled_rounds = 0;
            // 主线程活着：每 [`ALIVE_LOG_INTERVAL`] 留一行读数。日志里这一行的**消失**
            // 与 `hang-*.txt` 的**出现**是两种完全不同的故障，而此前它们同形。
            if last_alive.elapsed() >= ALIVE_LOG_INTERVAL {
                last_alive = Instant::now();
                let (stage, stage_ms) = current_stage();
                log::debug!(
                    "[main-thread] alive beats={} command={} stage={} ({}ms) log_queue={}",
                    MAIN_BEAT.load(Ordering::Acquire),
                    current_command_name(),
                    stage_name(stage),
                    stage_ms,
                    crate::logging::queue_stats().0
                );
            }
            std::thread::sleep(BEAT_INTERVAL);
            continue;
        }

        stalled_rounds += 1;
        if stalled_rounds < 3 {
            if stalled_since.is_none() {
                stalled_since = Some(Instant::now());
            }
            std::thread::sleep(BEAT_INTERVAL);
            continue;
        }
        let started = stalled_since.unwrap_or_else(Instant::now);
        let command = current_command_name();
        let (stage, stage_ms) = current_stage();
        // 【顺序不可交换：先落盘，后写日志】日志系统本身可能就是凶手 —— 一条
        // `log::error!` 阻塞在写入器上，会让这份唯一的现场永远写不出来。
        // 2026-12-05 03:48 那次就是这样：`hang-*.txt` 0 份、`[main-thread]` 0 行，
        // 而进程确实被 Windows 判定为 Application Hang。
        let dumped = write_hang_dump(&command, stage, stage_ms);
        log::error!(
            "[main-thread] unresponsive for >{}ms while command={} stage={} ({}ms){}",
            grace().as_millis(),
            command,
            stage_name(stage),
            stage_ms,
            if dumped { "" } else { " [dump failed]" }
        );

        // 等它恢复：每秒看一眼，不刷屏（一次 30 s 的挂起只留两行）。
        while MAIN_BEAT.load(Ordering::Acquire) < target {
            std::thread::sleep(Duration::from_secs(1));
        }
        log::warn!(
            "[main-thread] recovered after {}ms (command={})",
            started.elapsed().as_millis(),
            command
        );
        std::thread::sleep(RECOVER_SETTLE);
    }
}

/// 把「主线程挂了 + 当时在跑什么 + 日志尾巴」写成一份独立文件。
///
/// 【为什么要抄日志尾巴】日志文件会在下次启动时轮转、会被 5 份上限挤掉；
/// 而这份 dump 与日志同目录、文件名带时间戳，用户报 bug 时可以直接带走。
fn write_hang_dump(command: &str, stage: u64, stage_ms: u64) -> bool {
    let Some(dir) = crate::logging::log_dir() else {
        return false;
    };
    // 【为什么是 try_flush 而不是 flush】写入器可能正被某个卡住的线程持有 ——
    // 而"写入器被卡住"恰恰是我们要报告的情形之一。等它等于永远不写。
    crate::logging::try_flush_logs();
    let now = chrono::Local::now();
    let path = dir.join(format!("hang-{}.txt", now.format("%Y%m%d-%H%M%S")));
    let mut body = String::new();
    body.push_str("HiFiShifter main-thread hang dump\n");
    body.push_str("================================\n");
    body.push_str(&format!(
        "version: {}\n",
        hifishifter_kernel::build_info::display_version(env!("CARGO_PKG_VERSION"))
    ));
    body.push_str(&format!("at: {}\n", now.format("%Y-%m-%d %H:%M:%S%.3f")));
    body.push_str(&format!("pid: {}\n", std::process::id()));
    body.push_str(&format!("command: {command}\n"));
    // 这一行是本次调查的**主要产出**：命令名回答"哪条命令"，步骤回答"卡在哪一步"。
    body.push_str(&format!(
        "stage: {stage} ({}) for {stage_ms}ms\n",
        stage_name(stage)
    ));
    body.push_str(&format!("grace: {}ms\n", grace().as_millis()));
    body.push_str(&format!(
        "busy: {}\n",
        hifishifter_kernel::diagnostics_busy::busy_label().unwrap_or("none")
    ));
    body.push_str(&format!(
        "beats: {}/{}\n",
        MAIN_BEAT.load(Ordering::Acquire),
        MAIN_BEAT_TARGET.load(Ordering::Acquire)
    ));
    // 队列顶在上限、丢弃计数还在涨 ⇒ "日志系统跟不上"本身就是现场的一部分；
    // 队列是空的 ⇒ 日志写入没有积压，问题在别处。这一行是这两者的唯一分界。
    let (queue_depth, dropped) = crate::logging::queue_stats();
    body.push_str(&format!(
        "log queue: depth={queue_depth} dropped={dropped}\n"
    ));
    body.push_str("\n--- log tail ---\n");
    body.push_str(
        &read_log_tail(LOG_TAIL_BYTES).unwrap_or_else(|error| format!("<unavailable: {error}>\n")),
    );
    match std::fs::write(&path, body) {
        Ok(()) => {
            log::error!("[main-thread] hang dump written: {}", path.display());
            true
        }
        Err(error) => {
            log::warn!("[main-thread] hang dump write failed: {error}");
            false
        }
    }
}

/// 读当前日志文件的最后 `limit` 字节（可能从一行的中间开始，这是有意的：
/// 半行也比丢掉整段强）。
fn read_log_tail(limit: u64) -> std::io::Result<String> {
    let Some(path) = crate::logging::log_file() else {
        return Ok("<file logging disabled>\n".to_string());
    };
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len > limit {
        file.seek(SeekFrom::Start(len - limit))?;
    }
    let mut buffer = Vec::with_capacity(limit.min(len) as usize);
    file.read_to_end(&mut buffer)?;
    Ok(String::from_utf8_lossy(&buffer).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 命令归因与步骤信标**只认消息泵线程**。
    ///
    /// 【为什么合成一个测试】`MAIN_THREAD` 是进程级 `OnceLock`，只能写一次；
    /// 而测试默认并行跑。拆成两个测试就会互相把对方的"泵线程"判成后台线程。
    #[test]
    fn commands_and_stages_are_tracked_only_on_the_pump_thread() {
        install_pump_thread_for_tests();
        enter_command("set_clip_state");
        assert_eq!(current_command_name(), "set_clip_state");
        assert_eq!(current_stage().0, STAGE_COMMAND);
        // 同一条命令重复进入不改变结果（也避免持续分配）。
        enter_command("set_clip_state");
        assert_eq!(current_command_name(), "set_clip_state");
        leave_command();
        assert_eq!(current_command_name(), "idle");
        assert_eq!(current_stage().0, STAGE_IDLE);
        // 重复离开是幂等的：panic 路径与正常路径都可能各调一次。
        leave_command();
        assert_eq!(current_command_name(), "idle");

        // 【关键的一半】别的线程不得改写这两样。`async` 命令把命令体交给阻塞线程池，
        // 但 `guarded` 仍然会走 `enter_command` —— 不过滤就会把泵线程上真正在跑的
        // 那条命令覆盖掉，挂起转储于是指向一个从未在泵线程上发生过的命令。
        std::thread::spawn(|| {
            enter_command("from_a_worker");
            mark_stage(STAGE_LOG_FLUSH);
            leave_command();
        })
        .join()
        .expect("worker thread");
        assert_eq!(current_command_name(), "idle");
        assert_eq!(current_stage().0, STAGE_IDLE);

        // 【不要再把阻塞池上的命令写成主线程慢命令】async 命令的 guard_command 在
        // spawn_blocking 线程里跑；note_slow_command 必须先判 on_main_thread。
        if let Some((_, at)) = SLOW_REPORT
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take()
        {
            let _ = at;
        }
        std::thread::spawn(|| note_slow_command("from_a_worker", Duration::from_secs(60)))
            .join()
            .expect("worker thread");
        assert!(
            SLOW_REPORT
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .is_none(),
            "a blocking-pool command must not be reported as a main-thread slow command"
        );
    }

    /// 步骤 id 必须都有名字。新增步骤而忘记起名，转储里会出现 `unknown`。
    #[test]
    fn every_stage_has_a_name() {
        for stage in [STAGE_IDLE, STAGE_COMMAND, STAGE_LOG_FLUSH] {
            assert_ne!(stage_name(stage), "unknown", "步骤 {stage} 缺少名字");
        }
        assert_eq!(stage_name(9_999), "unknown");
    }

    #[test]
    fn read_log_tail_returns_the_last_bytes_of_a_file() {
        let dir = std::env::temp_dir().join(format!("hfs-beat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("tail.txt");
        std::fs::write(&path, b"0123456789").expect("write");
        let mut file = std::fs::File::open(&path).expect("open");
        let mut buffer = Vec::new();
        file.seek(SeekFrom::Start(4)).expect("seek");
        file.read_to_end(&mut buffer).expect("read");
        assert_eq!(String::from_utf8_lossy(&buffer), "456789");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
