//! Minimal JSON-lines stderr logger for the one-shot CLI.
//!
//! stdout is reserved for the single JSON envelope, so every diagnostic goes
//! to stderr. `--log-level` controls the threshold; the default is warn.

use log::{LevelFilter, Log, Metadata, Record};
use std::io::Write;

pub fn parse_level(text: &str) -> Option<LevelFilter> {
    match text.trim().to_ascii_lowercase().as_str() {
        "off" => Some(LevelFilter::Off),
        "error" => Some(LevelFilter::Error),
        "warn" | "warning" => Some(LevelFilter::Warn),
        "info" => Some(LevelFilter::Info),
        "debug" => Some(LevelFilter::Debug),
        "trace" => Some(LevelFilter::Trace),
        _ => None,
    }
}

pub fn init(level: LevelFilter) {
    let _ = log::set_logger(&STDERR_LOGGER);
    log::set_max_level(level);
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
        let value = serde_json::json!({
            "level": record.level().as_str().to_ascii_lowercase(),
            "target": record.target(),
            "message": record.args().to_string(),
        });
        let mut stderr = std::io::stderr().lock();
        let _ = writeln!(stderr, "{value}");
    }

    fn flush(&self) {}
}

static STDERR_LOGGER: StderrLogger = StderrLogger;
