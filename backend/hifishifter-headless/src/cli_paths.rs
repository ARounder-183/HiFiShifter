//! CLI-only path sugar: resolve relative CLI flag paths against `--workspace`.
//!
//! The shared MCP contract keeps requiring absolute paths: App, plug-in and
//! MCP clients all share it. This module only changes how the `hifs` CLI
//! normalises its own flag values before they reach `path_safety`.

use hifishifter_editor_service::draft::Failure;
use hifishifter_mcp::McpErrorCode;
use serde_json::json;
use std::path::{Component, Path, PathBuf};

/// Make the effective `--workspace` absolute against the process cwd.
///
/// `hifs describe.paths.workspace` and the permission roots show the same
/// value.
pub fn absolute_workspace(workspace: &Path) -> PathBuf {
    if workspace.is_absolute() {
        workspace.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(workspace)
    }
}

/// Resolve a CLI flag path against the effective workspace.
///
/// - Absolute paths are returned unchanged.
/// - Relative paths are joined to `workspace`; any `..` component is
///   rejected with `MCP_PATH_NOT_ALLOWED` / `details.reason: "parent_dir"`.
/// - The result is not canonicalised: `path_safety` does that next.
pub fn resolve_cli_path(raw: &str, workspace: &Path) -> Result<PathBuf, Failure> {
    let path = Path::new(raw);
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(Failure::new(
            McpErrorCode::McpPathNotAllowed.as_str(),
            format!("relative path '{raw}' must not contain '..' components"),
        )
        .with_details(json!({
            "path": raw,
            "reason": "parent_dir",
            "next_action": "Use a path inside the workspace, or an absolute path."
        })));
    }
    Ok(workspace.join(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absolute_paths_are_returned_unchanged() {
        let workspace = std::env::temp_dir();
        let absolute = workspace.join("abs.wav");
        assert_eq!(
            resolve_cli_path(&absolute.to_string_lossy(), &workspace).unwrap(),
            absolute
        );
    }

    #[test]
    fn relative_paths_join_the_workspace() {
        let workspace = std::env::temp_dir();
        assert_eq!(
            resolve_cli_path("out.wav", &workspace).unwrap(),
            workspace.join("out.wav")
        );
    }

    #[test]
    fn parent_dir_components_are_rejected() {
        let failure = resolve_cli_path("../escape.wav", Path::new("workspace")).unwrap_err();
        assert_eq!(failure.code, "MCP_PATH_NOT_ALLOWED");
        let details = failure.details.unwrap_or_default();
        assert_eq!(details["reason"], "parent_dir");
    }

    #[test]
    fn absolute_workspace_resolves_against_the_cwd() {
        let relative = Path::new("workspace");
        let absolute = absolute_workspace(relative);
        assert!(absolute.is_absolute());
        assert!(absolute.ends_with("workspace"));
    }
}
