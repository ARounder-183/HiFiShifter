//! Minimal JSON-lines stderr logger for the one-shot CLI.
//!
//! stdout is reserved for the single JSON envelope, so every diagnostic goes
//! to stderr. `--log-level` picks one of the App's four verbosity tiers
//! (`off` / `low` / `medium` / `high`); the default is `low`.

use hifishifter_kernel::log_policy::{LogVerbosity, PolicySource};
use log::{Log, Metadata, Record};
use std::io::Write;

/// Install the stderr logger and apply the CLI's level through the project's
/// single log-policy authority (never `log::set_max_level` directly).
pub fn init(verbosity: LogVerbosity) {
    let _ = log::set_logger(&STDERR_LOGGER);
    hifishifter_kernel::log_policy::set_current(verbosity, PolicySource::Cli);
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
