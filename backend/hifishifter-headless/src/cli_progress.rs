//! Optional JSON-lines progress events on stderr (`--progress stderr`).

use serde_json::{json, Value};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(false);

pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Write one progress event as a single JSON line. stdout is never touched.
pub fn emit(event: &str, fields: Value) {
    if !enabled() {
        return;
    }
    let mut object = serde_json::Map::new();
    object.insert("event".to_string(), json!(event));
    if let Value::Object(fields) = fields {
        for (key, value) in fields {
            object.insert(key, value);
        }
    }
    let line = Value::Object(object).to_string();
    let mut stderr = std::io::stderr().lock();
    let _ = writeln!(stderr, "{line}");
}
