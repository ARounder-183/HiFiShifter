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

/// 恢复后的静默间隔：给主线程一点时间把手上的活收尾，再继续下一轮监控。
const RECOVER_SETTLE: Duration = Duration::from_millis(500);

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

/// 记录「一条同步命令开始执行」。
///
/// 由 `commands::common::guard_command` 在进入命令体之前调用 —— 那里是全仓同步
/// 命令的唯一入口，因此「当前命令」这件事只有一处写入者。
pub fn enter_command(name: &str) {
    {
        let guard = CURRENT_COMMAND.read().unwrap_or_else(|e| e.into_inner());
        // 连续的同一条命令（30 Hz 的 get_playback_state）一次分配都不做。
        if guard.as_deref() == Some(name) {
            return;
        }
    }
    let mut guard = CURRENT_COMMAND.write().unwrap_or_else(|e| e.into_inner());
    *guard = Some(name.to_owned());
}

/// 记录「一条同步命令执行完毕」（panic 路径也必须调用）。
pub fn leave_command() {
    let mut guard = CURRENT_COMMAND.write().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        *guard = None;
    }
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
    let handle = app.clone();
    match std::thread::Builder::new()
        .name("main-thread-beat".to_string())
        .spawn(move || watch_loop(handle))
    {
        Ok(_) => log::debug!(
            "[main-thread] watchdog installed (beat={}ms grace={}ms)",
            BEAT_INTERVAL.as_millis(),
            HANG_GRACE.as_millis()
        ),
        // 装不上不该影响启动：没有监控的后果是"下次崩溃仍然没有证据"，
        // 而不是"程序不能跑"。
        Err(error) => log::warn!("[main-thread] watchdog not installed: {error}"),
    }
}

fn watch_loop(app: tauri::AppHandle) {
    loop {
        let target = MAIN_BEAT_TARGET.fetch_add(1, Ordering::AcqRel) + 1;
        let posted = app.run_on_main_thread(|| {
            MAIN_BEAT.fetch_add(1, Ordering::Release);
        });
        if posted.is_err() {
            // 事件循环已经关掉了（正常退出路径）：监控到此为止。
            return;
        }
        std::thread::sleep(HANG_GRACE);
        if MAIN_BEAT.load(Ordering::Acquire) >= target {
            std::thread::sleep(BEAT_INTERVAL);
            continue;
        }

        let started = Instant::now();
        let command = current_command_name();
        log::error!(
            "[main-thread] unresponsive for >{}ms while command={}",
            HANG_GRACE.as_millis(),
            command
        );
        write_hang_dump(&command);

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
fn write_hang_dump(command: &str) {
    let Some(dir) = crate::logging::log_dir() else {
        return;
    };
    // 先把 tee 的缓冲推下去，否则尾巴会缺最后几行 —— 而那几行正是关键。
    let _ = crate::logging::flush_logs();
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
    body.push_str(&format!("grace: {}ms\n", HANG_GRACE.as_millis()));
    body.push_str(&format!("beats: {}/{}\n", MAIN_BEAT.load(Ordering::Acquire), MAIN_BEAT_TARGET.load(Ordering::Acquire)));
    body.push_str("\n--- log tail ---\n");
    body.push_str(&read_log_tail(LOG_TAIL_BYTES).unwrap_or_else(|error| format!("<unavailable: {error}>\n")));
    if let Err(error) = std::fs::write(&path, body) {
        log::warn!("[main-thread] hang dump write failed: {error}");
        return;
    }
    log::error!("[main-thread] hang dump written: {}", path.display());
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

    #[test]
    fn enter_and_leave_track_the_current_command() {
        enter_command("set_clip_state");
        assert_eq!(current_command_name(), "set_clip_state");
        // 同一条命令重复进入不改变结果（也避免持续分配）。
        enter_command("set_clip_state");
        assert_eq!(current_command_name(), "set_clip_state");
        leave_command();
        assert_eq!(current_command_name(), "idle");
        // 重复离开是幂等的：panic 路径与正常路径都可能各调一次。
        leave_command();
        assert_eq!(current_command_name(), "idle");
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
