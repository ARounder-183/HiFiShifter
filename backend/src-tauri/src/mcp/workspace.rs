//! Per-session local output workspace and fresh preview job directories.
//!
//! Preview listening output is always a local `.wav` file below a caller-chosen
//! absolute directory, or below the session workspace (`hfs_set_workspace`) /
//! OS-temp fallback. Workspace state never touches the project or undo history.

use super::{draft::Failure, McpControl};
use hifishifter_mcp::{PreviewWorkspace, WorkspaceRequest};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

const DEFAULT_ROOT_DIR_NAME: &str = "HiFiShifter-MCP";
pub(super) const MAX_COMPONENT_CHARS: usize = 48;

fn configured(control: &McpControl) -> Option<PathBuf> {
    control
        .workspace
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

pub(super) fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Session workspace directory, or the OS temp fallback when none is configured.
pub(super) fn effective_root(control: &McpControl) -> PathBuf {
    configured(control).unwrap_or_else(|| std::env::temp_dir().join(DEFAULT_ROOT_DIR_NAME))
}

/// Session preview directory (created lazily).
pub(super) fn preview_dir(control: &McpControl) -> Result<PathBuf, Failure> {
    let dir = effective_root(control).join("previews");
    fs::create_dir_all(&dir).map_err(|e| {
        Failure::new(
            "SAVE_FAILED",
            format!("cannot create preview directory '{}': {e}", dir.display()),
        )
    })?;
    Ok(dir)
}

/// Session waveform directory (created lazily).
pub(super) fn waveform_dir(control: &McpControl) -> Result<PathBuf, Failure> {
    let dir = effective_root(control).join("waveforms");
    fs::create_dir_all(&dir).map_err(|e| {
        Failure::new(
            "SAVE_FAILED",
            format!("cannot create waveform directory '{}': {e}", dir.display()),
        )
    })?;
    Ok(dir)
}

/// Workspace status shared by `hfs_set_workspace` and `hfs_get_context`.
pub(super) fn status(control: &McpControl) -> Value {
    let configured = configured(control);
    let root = configured
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join(DEFAULT_ROOT_DIR_NAME));
    let preview = root.join("previews");
    let waveform = root.join("waveforms");
    json!({
        "ok": true,
        "configured": configured.is_some(),
        "path": configured.as_ref().map(|path| path_string(path)),
        "effective_root": path_string(&root),
        "preview_dir": path_string(&preview),
        "waveform_dir": path_string(&waveform),
        "undoable": false,
        "local_file_only": true,
    })
}

/// Set, clear or read the per-MCP-session local workspace.
///
/// Setting canonicalizes an existing/new absolute directory. Clearing only
/// drops the session binding and never deletes files already written.
pub(super) fn execute(control: &McpControl, request: &WorkspaceRequest) -> Result<Value, Failure> {
    if request.clear == Some(true) && request.path.is_some() {
        return Err(Failure::new(
            "INVALID_ARGUMENT",
            "workspace path and clear=true are mutually exclusive",
        ));
    }
    if let Some(raw) = &request.path {
        let path = Path::new(raw);
        if raw.trim().is_empty() || !path.is_absolute() {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "workspace path must be an absolute local directory",
            ));
        }
        fs::create_dir_all(path).map_err(|e| {
            Failure::new(
                "SAVE_FAILED",
                format!("cannot create workspace directory '{raw}': {e}"),
            )
        })?;
        let canonical = fs::canonicalize(path).map_err(|e| {
            Failure::new(
                "SAVE_FAILED",
                format!("cannot resolve workspace directory '{raw}': {e}"),
            )
        })?;
        if !canonical.is_dir() {
            return Err(Failure::new(
                "INVALID_ARGUMENT",
                "workspace path must be a directory",
            ));
        }
        *control.workspace.lock().unwrap_or_else(|e| e.into_inner()) = Some(canonical);
    } else if request.clear == Some(true) {
        *control.workspace.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    Ok(status(control))
}

/// Sanitize untrusted caller text into a single path component.
///
/// Unicode (including Chinese), spaces and ordinary punctuation are kept;
/// path separators and Windows-reserved characters are replaced with `_`.
/// The result is trimmed, length-bounded, never `.`/`..`, and never a Windows
/// device name.
pub(super) fn sanitize_component(input: &str, fallback: &str, max_chars: usize) -> String {
    let max_chars = max_chars.max(1);
    let mut out = String::new();
    let mut count = 0usize;
    for ch in input.chars() {
        if count >= max_chars {
            break;
        }
        let safe =
            !ch.is_control() && !matches!(ch, '/' | '\\' | '<' | '>' | ':' | '"' | '|' | '?' | '*');
        out.push(if safe { ch } else { '_' });
        count += 1;
    }
    let trimmed = out.trim().trim_end_matches(|c: char| c == '.' || c == ' ');
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return fallback.to_string();
    }
    let stem = trimmed
        .split('.')
        .next()
        .unwrap_or(trimmed)
        .trim()
        .to_ascii_uppercase();
    let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || matches!(
            stem.strip_prefix("COM").or_else(|| stem.strip_prefix("LPT")),
            Some(rest) if matches!(rest, "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9")
        );
    if reserved {
        format!("_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

/// Freshly created job directory. Dropping an uncommitted job removes only the
/// fresh directory created by this request; committed jobs and user files are
/// left untouched.
#[derive(Debug)]
pub(super) struct PreviewJob {
    pub(super) directory: String,
    pub(super) job_dir: PathBuf,
    pub(super) manifest_path: PathBuf,
    pub(super) request_id: Option<String>,
    pub(super) reel: bool,
    keep: bool,
}

impl PreviewJob {
    /// Keep the job directory after the response is complete.
    pub(super) fn commit(&mut self) {
        self.keep = true;
    }
}

impl Drop for PreviewJob {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_dir_all(&self.job_dir);
        }
    }
}

fn create_job_dir(base: &Path, request_id: Option<&str>) -> Result<PathBuf, Failure> {
    let stem = request_id
        .map(|id| sanitize_component(id, "", MAX_COMPONENT_CHARS))
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    let candidate = base.join(format!("job-{stem}"));
    match fs::create_dir(&candidate) {
        Ok(()) => return Ok(candidate),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => {
            return Err(Failure::new(
                "SAVE_FAILED",
                format!(
                    "cannot create preview job directory '{}': {error}",
                    candidate.display()
                ),
            ));
        }
    }
    let unique = base.join(format!("job-{stem}-{}", uuid::Uuid::new_v4()));
    fs::create_dir(&unique).map_err(|error| {
        Failure::new(
            "SAVE_FAILED",
            format!(
                "cannot create preview job directory '{}': {error}",
                unique.display()
            ),
        )
    })?;
    Ok(unique)
}

/// Create a fresh job directory for a preview request.
///
/// With a request-level workspace, `workspace.directory` must be an absolute
/// directory (created if missing). Without one, the session workspace's
/// `previews` directory is used (OS-temp fallback when unconfigured).
pub(super) fn prepare_job(
    control: &McpControl,
    workspace: Option<&PreviewWorkspace>,
) -> Result<PreviewJob, Failure> {
    let (base, request_id, reel) = match workspace {
        Some(workspace) => {
            let raw = workspace.directory.as_str();
            let path = Path::new(raw);
            if raw.trim().is_empty() || !path.is_absolute() {
                return Err(Failure::new(
                    "INVALID_ARGUMENT",
                    "workspace.directory must be an absolute local directory",
                ));
            }
            fs::create_dir_all(path).map_err(|e| {
                Failure::new(
                    "SAVE_FAILED",
                    format!("cannot create workspace directory '{raw}': {e}"),
                )
            })?;
            let canonical = fs::canonicalize(path).map_err(|e| {
                Failure::new(
                    "SAVE_FAILED",
                    format!("cannot resolve workspace directory '{raw}': {e}"),
                )
            })?;
            let request_id = workspace
                .request_id
                .as_ref()
                .filter(|id| !id.trim().is_empty())
                .cloned();
            (canonical, request_id, workspace.reel.unwrap_or(false))
        }
        None => {
            let dir = preview_dir(control)?;
            let canonical = fs::canonicalize(&dir).map_err(|e| {
                Failure::new(
                    "SAVE_FAILED",
                    format!("cannot resolve preview directory '{}': {e}", dir.display()),
                )
            })?;
            (canonical, None, false)
        }
    };
    let job_dir = create_job_dir(&base, request_id.as_deref())?;
    let manifest_path = job_dir.join("manifest.json");
    Ok(PreviewJob {
        directory: path_string(&base),
        job_dir,
        manifest_path,
        request_id,
        reel,
        keep: false,
    })
}

/// Atomically write JSON into `target` (temp file in `dir`, fsync, persist).
pub(super) fn write_json_atomic(dir: &Path, target: &Path, value: &Value) -> Result<(), Failure> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| Failure::new("SERIALIZATION_FAILED", e.to_string()))?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)
        .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    temp.write_all(&bytes)
        .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    temp.as_file()
        .sync_all()
        .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    temp.persist(target)
        .map_err(|e| Failure::new("SAVE_FAILED", e.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn set_request(path: &Path) -> WorkspaceRequest {
        WorkspaceRequest {
            path: Some(path.to_string_lossy().into_owned()),
            clear: None,
        }
    }

    #[test]
    fn workspace_defaults_to_temp_fallback_and_reports_local_only() {
        let control = McpControl::default();
        let value = status(&control);
        assert_eq!(value["ok"], true);
        assert_eq!(value["configured"], false);
        assert_eq!(value["path"], Value::Null);
        assert_eq!(value["undoable"], false);
        assert_eq!(value["local_file_only"], true);
        let expected = std::env::temp_dir().join("HiFiShifter-MCP");
        assert_eq!(value["effective_root"], json!(path_string(&expected)));
        assert_eq!(
            value["preview_dir"],
            json!(path_string(&expected.join("previews")))
        );
        assert_eq!(
            value["waveform_dir"],
            json!(path_string(&expected.join("waveforms")))
        );
    }

    #[test]
    fn workspace_set_and_clear_validate_paths_and_keep_files() {
        let control = McpControl::default();
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("工作 区");

        let result = execute(&control, &set_request(&target)).unwrap();
        let canonical = fs::canonicalize(&target).unwrap();
        assert_eq!(result["ok"], true);
        assert_eq!(result["configured"], true);
        assert_eq!(result["path"], json!(path_string(&canonical)));
        assert_eq!(result["effective_root"], json!(path_string(&canonical)));
        assert_eq!(result["undoable"], false);
        assert_eq!(result["local_file_only"], true);
        assert!(target.is_dir());

        let preview = preview_dir(&control).unwrap();
        assert!(preview.is_dir());
        assert_eq!(preview, canonical.join("previews"));
        let waveform = waveform_dir(&control).unwrap();
        assert!(waveform.is_dir());
        assert_eq!(waveform, canonical.join("waveforms"));

        let marker = target.join("keep.txt");
        fs::write(&marker, b"keep").unwrap();
        let cleared = execute(
            &control,
            &WorkspaceRequest {
                path: None,
                clear: Some(true),
            },
        )
        .unwrap();
        assert_eq!(cleared["configured"], false);
        assert_eq!(cleared["path"], Value::Null);
        assert!(
            marker.is_file(),
            "clearing the workspace must not delete files"
        );

        let relative = execute(
            &control,
            &WorkspaceRequest {
                path: Some("relative/dir".into()),
                clear: None,
            },
        )
        .unwrap_err();
        assert_eq!(relative.code, "INVALID_ARGUMENT");

        let conflict = execute(
            &control,
            &WorkspaceRequest {
                path: Some(target.to_string_lossy().into_owned()),
                clear: Some(true),
            },
        )
        .unwrap_err();
        assert_eq!(conflict.code, "INVALID_ARGUMENT");
    }

    #[test]
    fn workspace_sanitization_and_job_directories_stay_contained() {
        let control = McpControl::default();
        let dir = tempfile::tempdir().unwrap();
        execute(&control, &set_request(dir.path())).unwrap();
        let root = fs::canonicalize(dir.path()).unwrap();

        let evil = sanitize_component("..\\..\\逃逸/组 1", "fallback", MAX_COMPONENT_CHARS);
        assert!(!evil.contains('/'));
        assert!(!evil.contains('\\'));
        assert_eq!(Path::new(&evil).components().count(), 1);
        assert!(evil.contains("组 1"));
        assert_eq!(
            sanitize_component("..", "fallback", MAX_COMPONENT_CHARS),
            "fallback"
        );
        assert_eq!(
            sanitize_component("CON", "fallback", MAX_COMPONENT_CHARS),
            "_CON"
        );
        assert_eq!(
            sanitize_component(&"a".repeat(120), "fallback", MAX_COMPONENT_CHARS)
                .chars()
                .count(),
            MAX_COMPONENT_CHARS
        );

        let workspace = PreviewWorkspace {
            directory: dir.path().to_string_lossy().into_owned(),
            request_id: Some("../line 07".into()),
            reel: Some(true),
        };
        let first = prepare_job(&control, Some(&workspace)).unwrap();
        let second = prepare_job(&control, Some(&workspace)).unwrap();
        assert!(first.job_dir.is_dir());
        assert_eq!(first.job_dir.parent(), Some(root.as_path()));
        assert_ne!(first.job_dir, second.job_dir);
        let first_name = first
            .job_dir
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(first_name.starts_with("job-"));
        assert!(!first_name.contains('/') && !first_name.contains('\\'));
        assert_eq!(first.manifest_path, first.job_dir.join("manifest.json"));
        assert_eq!(first.directory, path_string(&root));
        assert_eq!(first.request_id.as_deref(), Some("../line 07"));
        assert!(first.reel);

        // Dropping an uncommitted job removes only the fresh job folder.
        let first_path = first.job_dir.clone();
        let second_path = second.job_dir.clone();
        drop(first);
        assert!(!first_path.exists());
        assert!(second_path.is_dir());
        drop(second);
        assert!(!second_path.exists());
        assert!(root.is_dir());

        let default_job = prepare_job(&control, None).unwrap();
        let previews = root.join("previews");
        assert_eq!(default_job.directory, path_string(&previews));
        assert_eq!(default_job.job_dir.parent(), Some(previews.as_path()));
        assert!(!default_job.reel);
        assert_eq!(default_job.request_id, None);
        let manifest = json!({ "schema": "hfs-preview-manifest-v1", "files": [] });
        write_json_atomic(&default_job.job_dir, &default_job.manifest_path, &manifest).unwrap();
        let stored: Value =
            serde_json::from_slice(&fs::read(&default_job.manifest_path).unwrap()).unwrap();
        assert_eq!(stored["schema"], "hfs-preview-manifest-v1");

        let relative = PreviewWorkspace {
            directory: "relative/path".into(),
            request_id: None,
            reel: None,
        };
        let error = prepare_job(&control, Some(&relative)).unwrap_err();
        assert_eq!(error.code, "INVALID_ARGUMENT");
    }
}
