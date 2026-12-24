//! JSON-lines stderr logger + rotating file log for the one-shot CLI.
//!
//! stdout is reserved for command output (human text by default, one JSON
//! envelope with `--json`), so every diagnostic goes to stderr. `--log-level`
//! picks one of the App's four verbosity tiers
//! (`off` / `low` / `medium` / `high`); the default is `low`.
//!
//! 【为什么还写文件】独立 App 与插件的日志都落在 `hifishifter_kernel::logfile`
//! 的同一个日志目录、同一套行格式与会话头/轮转下；CLI 若只写 stderr，用户关掉
//! 终端就什么都没有。这里复用同一套 `RotatingLog`，但使用独立文件名 `hifs.log`
//! （与 App 的 `hifishifter.log`、插件的 `plugin-*.log` 分开轮转）；`HIFISHIFTER_LOG_DIR`
//! 同样生效。
//!
//! stderr 的 JSON Lines 是 CLI 特有的（文档里的机器契约：脚本/Agent 按行解析），
//! 因此保留；文件里用与 App/插件完全相同的 `format_record` 文本行。

use hifishifter_kernel::log_policy::{self, LogVerbosity, PolicySource};
use hifishifter_kernel::logfile::{self, RotatingLog};
use log::{Log, Metadata, Record};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

/// hifs 日志目录里的 CLI 文件名。
const LOG_FILE_NAME: &str = "hifs.log";
/// 会话头里的产品标识（与 App 的 "HiFiShifter" 区分开）。
const LOG_PRODUCT: &str = "HiFiShifter CLI";

/// `--log-file` 的取值（与 App 的 `--log-file` 同一套语义）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LogFileChoice {
    /// 未传：写 hifs 日志目录下的 `hifs.log`。
    Default,
    /// `--log-file=-`（或空值）：只写 stderr，不碰文件。
    Disabled,
    /// `--log-file=<path>`：写到指定路径。
    Explicit(PathBuf),
}

impl LogFileChoice {
    pub fn from_arg(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            None => Self::Default,
            Some("") | Some("-") => Self::Disabled,
            Some(path) => Self::Explicit(PathBuf::from(path)),
        }
    }
}

/// 进程级文件写入器。`RotatingLog` 自己缓冲，`log()` 只做内存追加。
static WRITER: Mutex<Option<RotatingLog>> = Mutex::new(None);

/// Install the logger, apply the CLI's level through the project's single
/// log-policy authority, and open the shared file log when enabled.
pub fn init(verbosity: LogVerbosity, file: LogFileChoice) {
    // 先把档位交给唯一权威（它负责 `log::set_max_level`），再装门面：
    // `set_current` 的「档位切换」自证行在装 logger 之前是 no-op —— 与 App 的
    // `load_initial` → 装 logger 顺序一致。
    log_policy::set_current(verbosity, PolicySource::Cli);
    let _ = log::set_logger(&STDERR_LOGGER);
    if verbosity == LogVerbosity::Off {
        // 无：不建目录、不开文件、不写任何字节（与 App 的「无」档同义）。
        return;
    }
    match file {
        LogFileChoice::Disabled => {}
        LogFileChoice::Explicit(path) => open_file(path),
        LogFileChoice::Default => match logfile::log_dir() {
            Some(dir) => open_file(dir.join(LOG_FILE_NAME)),
            None => log::warn!("hifs log file unavailable: default log directory unresolved"),
        },
    }
    install_panic_hook();
}

fn open_file(path: PathBuf) {
    if let Some(parent) = path.parent() {
        if let Err(error) = std::fs::create_dir_all(parent) {
            log::warn!(
                "hifs log file unavailable: cannot create {}: {error}",
                parent.display()
            );
            return;
        }
    }
    let policy = log_policy::policy();
    match RotatingLog::open_with_policy(
        path.clone(),
        LOG_PRODUCT,
        env!("CARGO_PKG_VERSION"),
        policy.max_file_bytes,
        policy.max_files,
        policy.max_single_line_chars,
    ) {
        Ok(writer) => {
            *WRITER.lock().unwrap_or_else(|e| e.into_inner()) = Some(writer);
            log::info!(
                "hifs v{} ({} {}) starting; session={} verbosity={} source={} log file: {}",
                hifishifter_kernel::build_info::display_version(env!("CARGO_PKG_VERSION")),
                std::env::consts::OS,
                std::env::consts::ARCH,
                log_policy::session_id(),
                policy.verbosity.as_str(),
                log_policy::source().as_str(),
                path.display()
            );
        }
        Err(error) => log::warn!("hifs log file unavailable: {}: {error}", path.display()),
    }
}

/// 写会话尾并落盘。一次性 CLI 没有 App 的 `RunEvent::Exit`，必须在
/// `std::process::exit` 之前显式调用（`process::exit` 不跑析构）。
pub fn finish(reason: &str) {
    let mut guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(writer) = guard.as_mut() {
        let _ = writer.write_session_footer(reason);
        let _ = writer.flush_now();
    }
}

/// 尽力写会话尾（panic hook 用）：拿不到锁就放弃，绝不让日志自身再死锁。
pub fn finish_try(reason: &str) {
    if let Ok(mut guard) = WRITER.try_lock() {
        if let Some(writer) = guard.as_mut() {
            let _ = writer.write_session_footer(reason);
            let _ = writer.flush_now();
        }
    }
}

fn install_panic_hook() {
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("<unnamed>");
        let location = info
            .location()
            .map(|location| location.to_string())
            .unwrap_or_default();
        let payload = if let Some(text) = info.payload().downcast_ref::<&str>() {
            (*text).to_string()
        } else if let Some(text) = info.payload().downcast_ref::<String>() {
            text.clone()
        } else {
            "<non-string panic payload>".to_string()
        };
        log::error!(
            "PANIC: thread '{name}' panicked at {location}: {payload}\n{}",
            std::backtrace::Backtrace::force_capture()
        );
        finish_try("panic");
    }));
}

struct StderrLogger;

impl Log for StderrLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let message = record.args().to_string();
        let value = serde_json::json!({
            "level": record.level().as_str().to_ascii_lowercase(),
            "target": record.target(),
            "message": message.clone(),
        });
        {
            let mut stderr = std::io::stderr().lock();
            let _ = writeln!(stderr, "{value}");
        }
        if let Some(writer) = WRITER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let line = logfile::format_record(record.level(), record.target(), &message);
            if writer.write_line(&line).is_err() {
                log_policy::mark_unhealthy("hifs log file write failed");
            }
        }
    }

    fn flush(&self) {
        let mut guard = WRITER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(writer) = guard.as_mut() {
            let _ = writer.flush_now();
        }
    }
}

static STDERR_LOGGER: StderrLogger = StderrLogger;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_file_choice_matches_the_app_semantics() {
        assert_eq!(LogFileChoice::from_arg(None), LogFileChoice::Default);
        assert_eq!(LogFileChoice::from_arg(Some("-")), LogFileChoice::Disabled);
        assert_eq!(LogFileChoice::from_arg(Some("")), LogFileChoice::Disabled);
        assert_eq!(
            LogFileChoice::from_arg(Some("C:/tmp/hifs.log")),
            LogFileChoice::Explicit(PathBuf::from("C:/tmp/hifs.log"))
        );
    }
}
