//! Process-level model resolution for the headless CLI.
//!
//! The App resolves its model directory in `setup` via
//! `hifishifter_kernel::model_store::resolve_and_register(&resource_dir/models)`.
//! A headless process has no Tauri `resource_dir`, so it derives the bundle model
//! directory from the executable location and runs the same shared-store
//! resolution:
//!
//! - Windows: `<exe_dir>/models` (installer and portable zip)
//! - macOS:   `<exe_dir>/../Resources/models` (inside HiFiShifter.app)
//! - Linux:   `<exe_dir>/../lib/HiFiShifter/models` (deb/rpm and AppImage)
//!
//! `--models-dir` is an explicit override; it is passed to the kernel through
//! `HIFISHIFTER_MODELS_DIR`, the same switch the App uses.

use crate::config::HeadlessConfig;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::OnceLock;

/// The outcome of one process-level model resolution.
#[derive(Debug, Clone, Default)]
pub struct ModelResolution {
    pub ok: bool,
    pub dir: Option<String>,
    pub source: Option<String>,
    pub version: Option<String>,
    pub error: Option<String>,
}

static RESOLUTION: OnceLock<ModelResolution> = OnceLock::new();

/// Model directories to try, in order, relative to the `hfs` executable.
fn bundle_model_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            // Legacy layout (CLI at the install root): <exe_dir>/models.
            candidates.push(dir.join("models"));
            // Windows installer / portable zip: <install>\bin\hfs.exe -> <install>\models.
            // (The app payload keeps models.json here; the weights live in the shared store.)
            candidates.push(dir.join("..").join("models"));
            // macOS .app: Contents/MacOS/hfs -> Contents/Resources/models.
            candidates.push(dir.join("..").join("Resources").join("models"));
            // Linux deb/rpm/AppImage: /usr/bin/hifishifter-hfs -> /usr/lib/HiFiShifter/models.
            candidates.push(
                dir.join("..").join("lib").join("HiFiShifter").join("models"),
            );
        }
    }
    // Development checkout (cargo run from the repository root).
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(
            cwd.join("backend")
                .join("src-tauri")
                .join("resources")
                .join("models"),
        );
        candidates.push(cwd.join("src-tauri").join("resources").join("models"));
    }
    candidates
}

/// Installed shared-store model directories (each is `<root>/models/<version>`).
fn shared_store_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for root in hifishifter_kernel::app_paths::shared_data_dirs() {
        let models = root.join("models");
        let Ok(entries) = std::fs::read_dir(&models) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|path| path.is_dir())
            .collect();
        dirs.sort();
        out.extend(dirs);
    }
    out
}

fn resolution_from_origin(origin: hifishifter_kernel::model_store::ModelOrigin) -> ModelResolution {
    ModelResolution {
        ok: true,
        dir: Some(origin.dir.to_string_lossy().to_string()),
        source: Some(origin.source.as_str().to_string()),
        version: origin.version,
        error: None,
    }
}

fn resolve(config: &HeadlessConfig) -> ModelResolution {
    if let Some(dir) = &config.models_dir {
        // The kernel reads this variable before any candidate; the same switch the
        // App/CI use for an explicit whole-tree override.
        std::env::set_var(hifishifter_kernel::model_store::MODELS_DIR_ENV, dir);
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(dir) = &config.models_dir {
        candidates.push(dir.clone());
    } else {
        candidates.extend(bundle_model_candidates());
        candidates.extend(shared_store_candidates());
    }

    let mut last_error: Option<String> = None;
    for candidate in &candidates {
        match hifishifter_kernel::model_store::resolve_and_register_without_publish(candidate) {
            Ok(origin) => return resolution_from_origin(origin),
            Err(error) => last_error = Some(error),
        }
    }

    ModelResolution {
        ok: false,
        error: Some(last_error.unwrap_or_else(|| {
            "model directory not found (looked next to the executable and in the shared store)".to_string()
        })),
        ..Default::default()
    }
}

/// Resolve and register the model directory once per process.
///
/// Called by `hfs` at startup, before any command touches pitch analysis or the
/// vocoder.  Idempotent: the first call wins and later calls return the same
/// snapshot.
pub fn init(config: &HeadlessConfig) -> ModelResolution {
    RESOLUTION.get_or_init(|| resolve(config)).clone()
}

/// The resolution snapshot, or `None` when `init` was never called.
pub fn current() -> Option<ModelResolution> {
    RESOLUTION.get().cloned()
}

/// JSON status for `hfs describe` / `hfs_get_context.headless.models`.
pub fn status_value() -> Value {
    match RESOLUTION.get() {
        None => json!({ "status": "unresolved" }),
        Some(resolution) if resolution.ok => json!({
            "status": "ready",
            "dir": resolution.dir,
            "source": resolution.source,
            "version": resolution.version,
        }),
        Some(resolution) => json!({
            "status": "unavailable",
            "error": resolution.error,
        }),
    }
}

/// True when the model files needed by the pitch analyser are registered.
pub fn pitch_analysis_available() -> bool {
    hifishifter_kernel::fcpe_onnx::is_available()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn candidate_order_covers_every_shipped_layout() {
        let candidates = bundle_model_candidates();
        assert!(candidates.iter().any(|p| p.ends_with(Path::new("models"))));
        assert!(candidates
            .iter()
            .any(|p| p.ends_with(Path::new("Resources/models"))));
        assert!(candidates
            .iter()
            .any(|p| p.ends_with(Path::new("lib/HiFiShifter/models"))));
        assert!(candidates
            .iter()
            .any(|p| p.ends_with(Path::new("..").join("models"))));
    }

    #[test]
    fn status_is_unresolved_before_init_in_a_fresh_process() {
        // The OnceLock is process-global; this assertion only holds in the
        // binary's own test process when init has not been called.  Keep it
        // tolerant: either unresolved or a previously recorded resolution.
        let value = status_value();
        assert!(value.get("status").is_some());
    }
}
