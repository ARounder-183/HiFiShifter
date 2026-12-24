//! Shared `hfs_validate` execution: structural + media validation for the
//! active project (no `path`) or an explicit project path.

use crate::draft::Failure;
use crate::host::EditorHost;
use hifishifter_kernel::project::{
    finalize_timeline_for_session, load_project_file, read_project_file_version,
    CURRENT_PROJECT_FILE_VERSION,
};
use hifishifter_kernel::state::TimelineState;
use hifishifter_kernel::validation::{validate_timeline_with, ValidationOptions};
use hifishifter_mcp::{McpErrorCode, ValidateRequest};
use serde_json::{json, Value};
use std::path::Path;

/// A project file loaded the same way the App opens it (pure steps only).
pub struct LoadedProject {
    pub timeline: TimelineState,
    pub missing_files: Vec<String>,
    pub sha256: String,
    pub version: u32,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Load a project file from bytes using the App's pure open steps.
///
/// Refuses project files newer than this build unless `force` is true.
pub fn load_project_bytes(bytes: &[u8], path: &Path, force: bool) -> Result<LoadedProject, Failure> {
    let version = read_project_file_version(bytes).unwrap_or(0);
    if version > CURRENT_PROJECT_FILE_VERSION && !force {
        return Err(Failure::new(
            McpErrorCode::ProjectVersionTooNew.as_str(),
            format!(
                "project file version {version} is newer than this build's {CURRENT_PROJECT_FILE_VERSION}; confirm before opening"
            ),
        )
        .with_details(json!({
            "project_file_version": version,
            "current_project_file_version": CURRENT_PROJECT_FILE_VERSION,
            "next_action": "Ask the user to confirm opening a newer project version, then retry with force=true."
        })));
    }
    let pf = load_project_file(bytes).map_err(|error| {
        Failure::new(McpErrorCode::ProjectInvalid.as_str(), error)
    })?;
    let (timeline, missing_files) = finalize_timeline_for_session(pf.timeline, path, pf.version);
    Ok(LoadedProject {
        timeline,
        missing_files,
        sha256: sha256_hex(bytes),
        version: pf.version,
    })
}

/// Execute `hfs_validate`.
pub fn execute_validate(host: &dyn EditorHost, request: &ValidateRequest) -> Result<Value, Failure> {
    let options = ValidationOptions {
        strict: request.strict.unwrap_or(false),
        check_media: request.check_media.unwrap_or(false),
        check_hashes: request.check_hashes.unwrap_or(false),
    };
    let (timeline, path_value, sha256, missing_files) = match &request.path {
        Some(raw) => {
            let path = crate::path_safety::ensure_allowed_read(
                host,
                host.control(),
                raw,
                "project path",
            )?;
            let bytes = std::fs::read(path.io()).map_err(|error| {
                Failure::new(
                    McpErrorCode::IoError.as_str(),
                    format!("cannot read project file '{}': {error}", path.display()),
                )
            })?;
            let loaded = load_project_bytes(&bytes, path.io(), false)?;
            (
                loaded.timeline,
                Some(path.display().to_string()),
                Some(loaded.sha256),
                loaded.missing_files,
            )
        }
        None => {
            if !host.has_active_project() {
                return Err(Failure::new(
                    McpErrorCode::InvalidArgument.as_str(),
                    "no active project: hfs_validate needs an open project or an explicit path",
                )
                .with_details(json!({
                    "reason": "no_active_project",
                    "next_action": "Pass path in hfs_validate, or open a project with --project / hfs_project action=open (or action=new)."
                })));
            }
            let timeline = host
                .timeline()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            (timeline, None, None, Vec::new())
        }
    };
    let report = validate_timeline_with(&timeline, &options);
    let mut value = serde_json::to_value(&report)
        .map_err(|e| Failure::new(McpErrorCode::SerializationFailed.as_str(), e.to_string()))?;
    if let Some(path) = path_value {
        value["path"] = json!(path);
    }
    if let Some(sha256) = sha256 {
        value["sha256"] = json!(sha256);
    }
    if !missing_files.is_empty() {
        value["missing_files"] = json!(missing_files);
    }
    value["for_render"] = json!(request.for_render.unwrap_or(false));
    if request.for_render.unwrap_or(false) && timeline.clips.is_empty() {
        value["ok"] = json!(false);
        value["for_render_ready"] = json!(false);
    } else if request.for_render.unwrap_or(false) {
        value["for_render_ready"] = json!(report.ok);
    }
    Ok(value)
}
