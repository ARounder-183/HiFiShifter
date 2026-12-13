//! 全局日志基础设施。
//!
//! 设计：
//! - `log` crate 作为唯一门面，应用代码统一使用 `log::info!` / `log::warn!` /
//!   `log::error!` / `log::debug!`（热路径仍用 `debug_eprintln!`，编译期裁剪）。
//! - [`StderrLogger`] 把带级别的日志行写到 stderr；随后 tee 线程从 stderr 读取，
//!   补充时间戳后写入日志文件并回显到真正的控制台。这样第三方库（ORT、
//!   vslib、cpal 等）直接写 stderr 的输出也会被一并捕获。
//! - 默认把日志写到平台标准日志目录，可用 `--log-file=<path>` 指定路径、
//!   `--log-file=-` 显式关闭。
//! - panic hook 会把 panic 详情写入日志（含 backtrace），保证 `panic = "abort"`
//!   下用户仍能提交带现场信息的日志。
//!
//! 【目录、行格式、会话头、轮转都不在这里实现】它们住在
//! [`hifishifter_kernel::logfile`] —— ARA 插件要产出**同一形状**的日志，两边各写
//! 一套必然分叉（插件那份此前就没有日期、没有版本号、也不轮转）。本模块只保留
//! App 独有的那部分：**stderr 管道 + tee 线程**（为的是顺带捕获第三方库直接写
//! stderr 的输出，插件跑在宿主进程里没有这个需求）。

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock};

use hifishifter_kernel::log_policy::{self, LogPolicy};
use hifishifter_kernel::logfile::{self, RotatingLog};

/// App 的日志文件名。**与插件的 `plugin.log` 不同**，这是有意的：两个形态的日志
/// 现在落在同一个目录里，文件名不同才不会互相覆盖，轮转也各按自己的文件名进行。
const LOG_FILE_NAME: &str = "hifishifter.log";

/// stderr 管道缓冲（字节），避免 ORT 初始化等密集输出在 tee 线程启动前阻塞主线程。
/// Unix 的 `pipe(2)` 由内核管理缓冲，不需要这个参数。
#[cfg(windows)]
const PIPE_BUFFER_BYTES: usize = 1024 * 1024;

static LOG_FILE_PATH: OnceLock<PathBuf> = OnceLock::new();
/// tee 线程的写入器。诊断包导出 / 会话尾 / panic 都要能强制 flush 它。
static TEE_WRITER: OnceLock<Arc<Mutex<Option<RotatingLog>>>> = OnceLock::new();
/// 日志初始化只允许发生一次（见 [`init_logging`]）。
static INIT: Once = Once::new();

fn tee_writer() -> &'static Arc<Mutex<Option<RotatingLog>>> {
    TEE_WRITER.get_or_init(|| Arc::new(Mutex::new(None)))
}

// ── 非阻塞日志队列 ──────────────────────────────────────────────────
//
// 【要解决的问题】旧实现里 `StderrLogger::log` 直接 `writeln!(stderr)`，而 stderr 是
// 一根**容量固定**的管道（[`PIPE_BUFFER_BYTES`]）。管道写满之后 `write` 会阻塞调用方 ——
// 于是「日志系统卡住」等价于「每一个打过日志的线程卡住」，主线程也在其中，窗口随即
// 停止泵消息，Windows 判定 Application Hang。诊断设施反过来把产品弄死，是这一层最坏
// 的失败模式。
//
// 【做法】本进程自己的日志行只进内存队列（**永不阻塞**），由 `log-writer` 线程搬运到
// 文件。队列满时丢**最旧**的一行：卡住之前那几行才是现场，丢新行等于丢答案。
const LOG_QUEUE_LINES: usize = 20_000;

struct LogQueue {
    lines: Mutex<VecDeque<String>>,
    ready: Condvar,
    /// 因队列满而被丢弃的行数（下一次搬运时以一行汇总补记）。
    dropped: AtomicU64,
}

fn log_queue() -> &'static Arc<LogQueue> {
    static QUEUE: OnceLock<Arc<LogQueue>> = OnceLock::new();
    QUEUE.get_or_init(|| {
        Arc::new(LogQueue {
            lines: Mutex::new(VecDeque::with_capacity(1024)),
            ready: Condvar::new(),
            dropped: AtomicU64::new(0),
        })
    })
}

/// 把一行放进队列。**任何情况下都不阻塞、不失败、不 panic。**
fn push_line(line: String) {
    let queue = log_queue();
    let mut lines = queue.lines.lock().unwrap_or_else(|e| e.into_inner());
    if lines.len() >= LOG_QUEUE_LINES {
        lines.pop_front();
        queue.dropped.fetch_add(1, Ordering::Relaxed);
    }
    lines.push_back(line);
    drop(lines);
    queue.ready.notify_one();
}

/// 取走队列里当前所有的行（不持任何文件锁）。
fn take_pending() -> Vec<String> {
    let queue = log_queue();
    let mut lines = queue.lines.lock().unwrap_or_else(|e| e.into_inner());
    let dropped = queue.dropped.swap(0, Ordering::Relaxed);
    let mut out = Vec::with_capacity(lines.len() + 1);
    if dropped > 0 {
        out.push(format!(
            "[WARN ] backend_lib::logging: {dropped} log line(s) were dropped because the writer could not keep up"
        ));
    }
    out.extend(lines.drain(..));
    out
}

/// 把队列里待写的行交给写入器。返回 `false` 表示写入器尚未就绪（文件还没打开）。
///
/// 【顺序不可交换：先确认写入器，再取队列】反过来的话，写入器未就绪时那一批行
/// 已经从队列里拿走了，只能原地丢掉 —— 启动期（tee 还没打开文件）的前几行就是
/// 这么丢的，而"启动期的前几行"恰恰是最常被要的那几行。
///
/// 【锁序：写入器 → 队列】`push_line` 只取队列锁、从不取写入器锁，因此没有环。
fn write_pending() -> bool {
    let mut guard = tee_writer().lock().unwrap_or_else(|e| e.into_inner());
    let Some(writer) = guard.as_mut() else {
        return false;
    };
    for line in take_pending() {
        // 单行写失败不该让搬运线程退出：文件可能只是短暂不可写，而退出之后
        // 队列会一直涨到上限、然后开始丢行 —— 那比丢一行糟得多。
        let _ = writer.write_line(&line);
    }
    true
}

/// 搬运线程：把队列里的行写进日志文件。
fn writer_loop() {
    loop {
        {
            let queue = log_queue();
            let lines = queue.lines.lock().unwrap_or_else(|e| e.into_inner());
            if lines.is_empty() {
                let _ = queue
                    .ready
                    .wait_timeout(lines, std::time::Duration::from_millis(200));
            }
        }
        if !write_pending() {
            // 文件还没打开（tee 正在启动）：让出一小会儿再试，绝不丢弃队列。
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}

/// 尽力而为的 flush：写入器被别人占着就**立刻放弃**，绝不等待。
///
/// 【为什么需要它】挂起转储必须在"日志系统本身可能是凶手"的时候也能落盘。
/// `flush_logs` 会阻塞在写入器互斥量上，正是那种情况下最不该做的事。
pub fn try_flush_logs() {
    if let Ok(mut guard) = tee_writer().try_lock() {
        if let Some(writer) = guard.as_mut() {
            let _ = writer.flush_now();
        }
    }
}

/// 日志队列的健康读数：`(排队行数, 因队列满被丢弃的行数)`。
///
/// 【为什么挂起转储要抄它】如果挂起时队列顶在上限、丢弃计数还在涨，那么"日志
/// 系统跟不上"就是现场的一部分 —— 而这条读数正是区分它与"业务代码死锁"的唯一
/// 证据。
pub fn queue_stats() -> (usize, u64) {
    let queue = log_queue();
    let depth = queue
        .lines
        .lock()
        .map(|lines| lines.len())
        .unwrap_or_default();
    (depth, queue.dropped.load(Ordering::Relaxed))
}

/// 强制把待写的行与 tee 的缓冲落盘（诊断包导出、进程退出、panic 之前）。
pub fn flush_logs() -> std::io::Result<()> {
    // 这是日志路径上**唯一**还会阻塞的地方（诊断包导出、panic、退出各调一次）。
    // 打上信标，挂起转储才能区分"卡在业务代码"与"卡在日志落盘"。
    crate::diagnostics::main_thread_beat::mark_stage(
        crate::diagnostics::main_thread_beat::STAGE_LOG_FLUSH,
    );
    // 先把内存队列搬进写入器，再 flush —— 否则 panic / 退出前最后几行会留在队列里。
    let _ = write_pending();
    let mut guard = tee_writer().lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_mut() {
        Some(writer) => writer.flush_now(),
        None => Ok(()),
    }
}

/// 写会话尾（`RunEvent::Exit` 与 panic hook 共用）。
pub fn write_session_footer(reason: &str) {
    if !log_policy::file_enabled() {
        return;
    }
    if let Ok(mut guard) = tee_writer().lock() {
        if let Some(writer) = guard.as_mut() {
            let _ = writer.write_session_footer(reason);
        }
    }
}

/// 当前日志文件路径（未启用文件日志时为 `None`）。
pub fn log_file() -> Option<&'static Path> {
    LOG_FILE_PATH.get().map(|p| p.as_path())
}

/// 当前日志所在目录（未启用文件日志时为 `None`）。
pub fn log_dir() -> Option<&'static Path> {
    LOG_FILE_PATH.get().and_then(|p| p.parent()).map(Path::new)
}

/// 当前日志文件及历史轮转（当前在前；仅返回存在的文件）。
/// 供诊断包导出使用。
pub fn log_files() -> Vec<PathBuf> {
    LOG_FILE_PATH
        .get()
        .map(|current| {
            let policy = log_policy::policy();
            hifishifter_kernel::logfile::rotated_files_with_limit(current, policy.max_files)
        })
        .unwrap_or_default()
}

/// 日志文件清单与占用（帮助菜单的只读状态行、诊断包共用）。
pub fn log_file_stats() -> (Vec<(String, u64, String)>, u64) {
    let mut files = Vec::new();
    let mut total = 0_u64;
    for path in log_files() {
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let modified = meta
            .modified()
            .ok()
            .map(|time| {
                let dt: chrono::DateTime<chrono::Local> = time.into();
                dt.format(logfile::TIMESTAMP_FORMAT).to_string()
            })
            .unwrap_or_default();
        total = total.saturating_add(meta.len());
        files.push((name.to_owned(), meta.len(), modified));
    }
    (files, total)
}

/// `--log-file` 参数的解析结果。
pub enum LogFileChoice {
    /// `--log-file=-`：显式关闭文件日志。
    Disabled,
    /// 未传 `--log-file`：写入平台默认日志目录。
    Default,
    /// `--log-file=<path>`：写入指定路径。
    Explicit(PathBuf),
}

/// 从进程启动参数解析 `--log-file <path>` / `--log-file=<path>`。
pub fn choice_from_args(args: &[String]) -> LogFileChoice {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if let Some(path) = arg.strip_prefix("--log-file=") {
            if path.is_empty() || path == "-" {
                return LogFileChoice::Disabled;
            }
            return LogFileChoice::Explicit(std::path::PathBuf::from(path));
        }
        if arg == "--log-file" {
            return match iter.next() {
                Some(path) if !path.is_empty() && path != "-" => {
                    LogFileChoice::Explicit(std::path::PathBuf::from(path))
                }
                _ => LogFileChoice::Disabled,
            };
        }
    }
    LogFileChoice::Default
}

/// 初始化日志系统：先装载用户选择的档位，再安装 stderr logger / panic hook，
/// 并按 `choice` 启动 stderr → 日志文件的 tee 线程。
///
/// 【为什么必须先 load_initial】级别在 `main.rs:40` 就定死，Tauri setup 与前端
/// `get_ui_settings` 都还没发生；策略文件一定要在装 logger 之前读。
/// 【为什么「无」档不 dup2】`dup2` 是进程级且不可逆；一旦重定向，第三方 stderr
/// 就被管道接管。Off 档要求**严格零产出**，所以从一开始就不接管、不建目录、不建线程。
pub fn init_logging(choice: LogFileChoice, args: &[String]) {
    // 【为什么幂等必须落在本函数】桌面有**两个**调用点：`main.rs` 直接调这里，而
    // `run()` 调 `platform::logging::init()` —— 后者的 `Once` 在桌面路径上**永远不会
    // 被消费**（`main.rs` 绕过了它）。于是日志被初始化两次：两条 tee 线程、两根
    // 1 MiB 管道首尾相接（tee2 把"控制台回显"写进 tee1 的管道）、每行落盘两遍，
    // 其中一半还带着两个时间戳。现场日志里 5 416 行如此，而它同时把日志路径的
    // 阻塞风险翻了一倍。幂等必须落在唯一真正的入口上。
    INIT.call_once(move || init_logging_once(choice, args));
}

fn init_logging_once(choice: LogFileChoice, args: &[String]) {
    let policy = log_policy::load_initial(args);
    install_stderr_logger();
    install_panic_hook();

    if !policy.file_enabled {
        // 「无」：不创建日志目录、不打开/追加任何文件、不启动 tee。
        // 既有历史文件保留，但一个字节都不新增。
        return;
    }

    let log_path = match choice {
        // `--log-file=-`：用户显式关闭文件日志，属正常路径，静默返回。
        LogFileChoice::Disabled => return,
        LogFileChoice::Explicit(path) => Some(path),
        LogFileChoice::Default => default_log_file_path(),
    };
    let Some(log_path) = log_path else {
        log_policy::mark_unhealthy("default log dir unresolved");
        return;
    };

    if let Some(parent) = log_path.parent() {
        if let Err(error) = std::fs::create_dir_all(parent) {
            log_policy::mark_unhealthy(&format!("create log dir failed: {error}"));
        }
    }
    let _ = LOG_FILE_PATH.set(log_path.clone());

    // 搬运线程必须在 tee 打开文件**之前**就在跑：tee 就绪之前的所有日志（包括下面
    // 那行 "starting"）都会先落进队列，`write_pending` 在写入器就绪前返回 false 并
    // 重试 —— 一行都不丢。
    if let Err(error) = std::thread::Builder::new()
        .name("log-writer".to_string())
        .spawn(writer_loop)
    {
        log_policy::mark_unhealthy(&format!("log writer not started: {error}"));
    }

    if spawn_stderr_tee(log_path.clone(), policy.clone()) {
        log::info!(
            "HiFiShifter v{} ({} {}) starting; session={} verbosity={} source={} log file: {}",
            crate::build_info::display_version(),
            std::env::consts::OS,
            std::env::consts::ARCH,
            log_policy::session_id(),
            policy.verbosity.as_str(),
            log_policy::source().as_str(),
            log_path.display()
        );
    } else {
        let reason = format!("failed to open log file: {}", log_path.display());
        log_policy::mark_unhealthy(&reason);
        log::warn!("{reason}, continuing console-only");
    }
}

/// 平台默认日志目录（与 Tauri `app_log_dir` 的目录约定一致）。
///
/// 【为什么转发到内核】目录解析是"日志"这件事的一部分，不是 App 的能力。插件要落进
/// **同一个目录**，就必须用同一份实现 —— 否则两个形态的日志会各写各的（这正是此前
/// 的状况：插件多了 `HiFiShifter` 一层子目录）。可用环境变量 `HIFISHIFTER_LOG_DIR`
/// 覆盖，两个宿主同名同义。
fn default_log_dir() -> Option<PathBuf> {
    hifishifter_kernel::logfile::log_dir()
}

fn default_log_file_path() -> Option<PathBuf> {
    Some(default_log_dir()?.join(LOG_FILE_NAME))
}

// ── log 门面的 stderr logger ────────────────────────────────────────

struct StderrLogger;

/// 第三方库经 `log` 门面输出的 info 级日志过于啰嗦（例如 symphonia 的 MP3
/// demuxer 每次解析都会输出 "using xing header for duration"，一次会话可产生
/// 数百条），按 target 前缀把这些库的 Warn 以下日志丢弃；Warn 及以上保留。
const DEMOTED_TARGETS: &[(&str, log::LevelFilter)] = &[("symphonia", log::LevelFilter::Warn)];

fn is_demoted(target: &str, level: log::Level) -> bool {
    DEMOTED_TARGETS.iter().any(|(prefix, min_level)| {
        target.starts_with(prefix) && level_filter_of(level) > *min_level
    })
}

/// 日志体量自检（见 [`hifishifter_kernel::logfile::LogVolumeTally`]）。
///
/// 【为什么要有一份在 App 侧】与插件侧同一个理由：体积只有真正写出去的那一刻才
/// 知道。两个宿主各持一份计数是正确的 —— 它们是两个进程、两个文件。
fn volume_tally() -> &'static Mutex<hifishifter_kernel::logfile::LogVolumeTally> {
    static TALLY: OnceLock<Mutex<hifishifter_kernel::logfile::LogVolumeTally>> = OnceLock::new();
    TALLY.get_or_init(|| Mutex::new(hifishifter_kernel::logfile::LogVolumeTally::default()))
}

impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &log::Record) {
        if !self.enabled(record.metadata()) || !log_policy::file_enabled() {
            return;
        }
        if is_demoted(record.metadata().target(), record.level()) {
            return;
        }
        // 【为什么不再写 stderr】stderr 是一根容量固定的管道（[`PIPE_BUFFER_BYTES`]），
        // 写满就会**阻塞调用方** —— 包括主线程。诊断设施不该有能力把产品弄死，因此
        // 本进程自己的日志行走内存队列（[`push_line`]，永不阻塞），由 `log-writer`
        // 线程搬运。落盘形状仍由内核的 `format_record` 定义，与插件同形。
        let line = hifishifter_kernel::logfile::format_record(
            record.level(),
            record.target(),
            &record.args().to_string(),
        );
        // 【体量自检】每行记一次；跨过窗口时补一行 `[log] volume` 汇总。
        let volume = volume_tally()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .note(record.target(), line.len(), std::time::Instant::now());
        push_line(line);
        if let Some(summary) = volume {
            push_line(hifishifter_kernel::logfile::format_record(
                log::Level::Info,
                "hifishifter::log_volume",
                &summary,
            ));
        }
    }

    fn flush(&self) {
        // `log::logger().flush()` 的语义是"把我刚才写的落下去"，而"我刚才写的"
        // 现在在队列里 —— 因此这里搬队列，而不是 flush stderr。
        let _ = flush_logs();
    }
}

/// 安装 stderr logger；级别来自内核策略的**唯一**事实来源。
fn install_stderr_logger() {
    // 级别由 `log_policy::load_initial` / `apply` 统一设置（本模块不碰
    // `set_max_level`）；这里只装门面实现。
    let _ = log::set_boxed_logger(Box::new(StderrLogger));
}

// ── panic hook ──────────────────────────────────────────────────────

fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let thread = std::thread::current();
        let thread_name = thread.name().unwrap_or("<unnamed>");
        let location = info.location().map(|l| l.to_string()).unwrap_or_default();
        let payload = panic_payload_as_str(info.payload());
        let backtrace = std::backtrace::Backtrace::force_capture();
        log::error!("PANIC: thread '{thread_name}' panicked at {location}: {payload}\n{backtrace}");
        // `panic = "abort"` 下 hook 返回后进程立即中止；短暂等待让 tee 线程
        // 把上面的错误行从管道落盘。缓冲写之后必须先 flush 再等待。
        std::thread::sleep(std::time::Duration::from_millis(150));
        let _ = flush_logs();
        write_session_footer("panic");
    }));
}

fn panic_payload_as_str(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "<non-string panic payload>".to_string()
    }
}

// ── 限流日志 ────────────────────────────────────────────────────────
//
// 由 lib.rs 的 `log_warn_limited!` / `log_error_limited!` 使用：
// 同一调用点在限流窗口内最多输出一条，防止循环 / 回调 / 逐轮询路径上的
// 错误或警告把日志文件刷满、挤占轮转额度。窗口内被抑制的条数会在该调用点
// 的下一条输出之前以 `[throttled]` 汇总行补记。

// ── 限流（实现已搬到内核）────────────────────────────────────────────────────
//
// 内核模块（渲染器 / 音高分析 / 缓存）也要用限流日志，而 `macro_rules!` 是文本作用域的、
// 搬不过去；实现本身又与宿主无关（只用 `log` crate 与一张进程级哈希表）。
// 所以实现落在 `hifishifter-kernel::log_limiter`，这里只转发 ——
// **两边共用同一份限流状态**，同一调用点不会被 app 与内核各算一次窗口。
pub use hifishifter_kernel::log_limiter::emit_limited;

/// 把 `log::Level` 映射成对应的 `LevelFilter`。
///
/// 【为什么留在这里】它服务于 `max_level_from_env` / 日志级别判定，
/// 与限流实现无关（后者已在内核）。
fn level_filter_of(level: log::Level) -> log::LevelFilter {
    match level {
        log::Level::Error => log::LevelFilter::Error,
        log::Level::Warn => log::LevelFilter::Warn,
        log::Level::Info => log::LevelFilter::Info,
        log::Level::Debug => log::LevelFilter::Debug,
        log::Level::Trace => log::LevelFilter::Trace,
    }
}

// ── stderr → 日志文件 tee ───────────────────────────────────────────

/// 把"原始 stderr"包成回显出口；**不是真正的控制台就返回 `None`**。
///
/// 【为什么必须判 tty】回显是对**外部消费者**的一次阻塞写。从资源管理器启动时
/// stderr 通常无效（写进去立刻失败）；从终端启动时它是控制台（写进去很快）；
/// 而从 npm / CI / 任何带管道的启动器启动时，它是一个**可能没人读**的管道 ——
/// 那一写就卡住 tee 线程，tee 一卡，第三方 stderr 的管道随后填满，最后所有写
/// stderr 的线程一起挂死。回显只是锦上添花，不值得为它承担这个风险。
#[cfg(windows)]
fn console_sink(saved_fd: i32) -> Option<std::fs::File> {
    use std::os::windows::io::FromRawHandle;
    if unsafe { libc::isatty(saved_fd) } != 1 {
        unsafe { libc::close(saved_fd) };
        return None;
    }
    let handle = unsafe { libc::get_osfhandle(saved_fd) };
    if handle == -1 {
        unsafe { libc::close(saved_fd) };
        return None;
    }
    Some(unsafe { std::fs::File::from_raw_handle(handle as *mut _) })
}

/// 见 Windows 版本的说明。
#[cfg(unix)]
fn console_sink(saved_fd: i32) -> Option<std::fs::File> {
    use std::os::fd::FromRawFd;
    if unsafe { libc::isatty(saved_fd) } != 1 {
        unsafe { libc::close(saved_fd) };
        return None;
    }
    Some(unsafe { std::fs::File::from_raw_fd(saved_fd) })
}

/// 把 stderr 重定向进管道并启动 tee 线程；返回 tee 是否成功启动。
#[cfg(windows)]
fn spawn_stderr_tee(log_path: PathBuf, policy: LogPolicy) -> bool {
    use std::os::windows::io::FromRawHandle;

    // Save the original stderr so the tee thread can still echo to console.
    let saved = unsafe { libc::dup(2) };
    if saved < 0 {
        return false;
    }

    let mut fds = [0i32; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr(), PIPE_BUFFER_BYTES as _, libc::O_BINARY) } != 0 {
        unsafe { libc::close(saved) };
        return false;
    }

    // Replace fd 2 with the pipe's write end.
    unsafe {
        libc::dup2(fds[1], 2);
        libc::close(fds[1]);
    }

    let read_handle = unsafe { libc::get_osfhandle(fds[0]) };
    // 【只有读端不可用才是致命的】旧实现把"控制台句柄无效"也当成失败并直接返回，
    // 而那时 `dup2` 已经把 fd 2 接到这根管道上了 —— 没有读者的 1 MiB 管道，写满之后
    // 每一个打过日志的线程都会永久阻塞。控制台不可用只该意味着"不回显"。
    if read_handle == -1 {
        return false;
    }

    let reader = unsafe { std::fs::File::from_raw_handle(read_handle as *mut _) };
    let console = console_sink(saved);
    std::thread::Builder::new()
        .name("stderr-log-tee".to_string())
        .spawn(move || tee_loop(BufReader::new(reader), console, log_path, policy))
        .is_ok()
}

/// 把 stderr 重定向进管道并启动 tee 线程；返回 tee 是否成功启动。
#[cfg(unix)]
fn spawn_stderr_tee(log_path: PathBuf, policy: LogPolicy) -> bool {
    use std::os::fd::FromRawFd;

    // Save the original stderr so the tee thread can still echo to console.
    let saved = unsafe { libc::dup(2) };
    if saved < 0 {
        return false;
    }

    let mut fds = [0i32; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        unsafe { libc::close(saved) };
        return false;
    }

    unsafe {
        libc::dup2(fds[1], 2);
        libc::close(fds[1]);
    }

    let reader = unsafe { std::fs::File::from_raw_fd(fds[0]) };
    let console = console_sink(saved);
    std::thread::Builder::new()
        .name("stderr-log-tee".to_string())
        .spawn(move || tee_loop(BufReader::new(reader), console, log_path, policy))
        .is_ok()
}

/// 逐行读取 stderr 管道，补时间戳后写入日志文件并回显控制台。
///
/// 【为什么时间戳在**这里**补，而不是在 logger 里】tee 捕获的不只是 `log` 门面的
/// 输出，还有第三方库（ORT / vslib / cpal）直接写 stderr 的行 —— 那些行没有级别、
/// 没有 target，唯一的共同处理就是补时间戳。格式与轮转都来自内核共享实现。
fn tee_loop(
    mut reader: BufReader<std::fs::File>,
    mut console: Option<std::fs::File>,
    log_path: PathBuf,
    policy: LogPolicy,
) {
    let writer = match RotatingLog::open_with_policy(
        log_path,
        "HiFiShifter",
        crate::build_info::version(),
        policy.max_file_bytes,
        policy.max_files,
        policy.max_single_line_chars,
    ) {
        Ok(writer) => writer,
        Err(error) => {
            log_policy::mark_unhealthy(&format!("open log file failed: {error}"));
            return;
        }
    };
    // 写入器归进程级出口持有：诊断包导出 / 会话尾 / panic 才能强制 flush 缓冲。
    *tee_writer().lock().unwrap_or_else(|e| e.into_inner()) = Some(writer);

    // 【为什么按字节读再宽松解码】`read_line` 要求整行是合法 UTF-8，否则返回
    // `Err(InvalidData)` —— 而管道里不只有我们的输出，还有 ORT / vslib / cpal /
    // Windows 自己写的行。**一个非法字节就足以让 tee 退出**，而 tee 一退出，这根
    // 1 MiB 管道就没有读者了：写满之后每一个打过日志的线程都会永久阻塞。
    // 旧实现正是 `Err(_) => break`，且退出时不写任何痕迹 —— 现场表现就是
    // "日志整整齐齐地断掉，然后整机未响应"。
    let mut raw = Vec::with_capacity(4096);
    let mut since_flush = std::time::Instant::now();
    loop {
        raw.clear();
        match reader.read_until(b'\n', &mut raw) {
            Ok(0) => break,
            Ok(_) => {
                // 运行时热切换到「无」：不再写文件、也不再回显控制台，但管道
                // 必须继续被读走，否则第三方 stderr 会把宿主阻塞住（R2）。
                if !log_policy::file_enabled() {
                    continue;
                }
                let text = String::from_utf8_lossy(&raw);
                let body = text.trim_end_matches(['\n', '\r']);
                let stamped = logfile::stamp(body);
                let failed = {
                    let mut guard = tee_writer().lock().unwrap_or_else(|e| e.into_inner());
                    match guard.as_mut() {
                        Some(writer) => writer.write_line(&stamped).is_err(),
                        None => true,
                    }
                };
                if failed {
                    // 【绝不 break】退出等于让管道失去读者，也就是让整个进程在
                    // 1 MiB 之后永久挂死。写不进去就丢掉这一行、记一次不健康，
                    // 继续把管道读空。
                    log_policy::mark_unhealthy("writing to the log file failed");
                    continue;
                }
                // 低/中档只回显 Warn/Error 行，高档全量；第三方 stderr 原文也按档收敛。
                let echo = policy.verbosity != log_policy::LogVerbosity::Low
                    || body.starts_with("[WARN ]")
                    || body.starts_with("[ERROR]");
                // 【只有真控制台才回显】见 [`console_sink`]：回显是一次可能阻塞的
                // 外部写，绝不能让 tee 线程为它停下。
                if echo {
                    if let Some(console) = console.as_mut() {
                        let _ = console.write_all(stamped.as_bytes());
                        let _ = console.write_all(b"\n");
                        let _ = console.flush();
                    }
                }
                // 200 ms 兜底：低流量会话也不能把最后几行一直留在用户态缓冲里。
                if since_flush.elapsed() >= std::time::Duration::from_millis(200) {
                    if flush_logs().is_err() {
                        log_policy::mark_unhealthy("flushing the log file failed");
                    }
                    since_flush = std::time::Instant::now();
                }
            }
            // 被信号打断不是错误，继续读。其余读错误意味着管道本身已经坏了 ——
            // 那时没有东西可读，退出是正确的（也是唯一可能的）。
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    write_session_footer("stderr-tee-exit");
    // 释放写入器（Drop 会 flush），后续诊断包只读磁盘上的文件。
    *tee_writer().lock().unwrap_or_else(|e| e.into_inner()) = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_disables_file_and_tee() {
        let policy = log_policy::LogVerbosity::Off.policy();
        assert!(!policy.file_enabled);
        assert!(!policy.stderr_tee);
        assert!(!policy.host_sink);
        assert_eq!(policy.level_filter, log::LevelFilter::Off);
    }

    /// 队列必须有上限，而且丢的是**最旧**的那些。
    ///
    /// 【为什么丢最旧】写入器卡住时，队列里堆的是"卡住之前"的行 —— 那几行才是现场。
    /// 丢最新的等于丢答案。
    #[test]
    fn the_queue_is_bounded_and_drops_the_oldest_lines() {
        // 队列是进程级的：先清空，断言才稳定。
        let _ = take_pending();
        for index in 0..(LOG_QUEUE_LINES + 5) {
            push_line(format!("line {index}"));
        }
        let (depth, dropped) = queue_stats();
        assert!(depth <= LOG_QUEUE_LINES, "队列必须封顶，实际 {depth}");
        assert_eq!(dropped, 5, "超出的行必须被计成丢弃");
        let pending = take_pending();
        assert!(
            pending.iter().any(|line| line == "line 5"),
            "最旧的行被挤掉之后，紧邻的那一行必须还在"
        );
        assert!(
            !pending.iter().any(|line| line == "line 0"),
            "被丢弃的必须是最旧的行"
        );
        assert!(
            pending[0].contains("5 log line(s) were dropped"),
            "丢弃必须在下一行里留下汇总，否则现场会以为一行都没丢"
        );
        // 搬走之后队列必须是空的、丢弃计数必须归零 —— 否则会重复写同一行。
        assert!(take_pending().is_empty());
        assert_eq!(queue_stats(), (0, 0));
        // 【为什么两条断言挤在一个测试里】队列是**进程级单例**，而测试默认并行跑。
        // 拆成两个测试会让它们互相清空对方的行 —— 那种失败是偶发的，比不测更坏。
    }

    #[test]
    fn third_party_info_is_demoted() {
        // symphonia 的 info/debug 被丢弃
        assert!(is_demoted(
            "symphonia_bundle_mp3::demuxer",
            log::Level::Info
        ));
        assert!(is_demoted("symphonia_core::io", log::Level::Debug));
        // symphonia 的 warn/error 保留
        assert!(!is_demoted(
            "symphonia_bundle_mp3::demuxer",
            log::Level::Warn
        ));
        assert!(!is_demoted(
            "symphonia_bundle_mp3::demuxer",
            log::Level::Error
        ));
        // 其他 target 不受影响
        assert!(!is_demoted("audio_engine", log::Level::Info));
        assert!(!is_demoted("symphonicax::noisy", log::Level::Info)); // 前缀不匹配
    }
}
