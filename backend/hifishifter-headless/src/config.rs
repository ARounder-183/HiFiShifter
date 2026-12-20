//! Process-level headless configuration (immutable after startup).

use std::path::{Path, PathBuf};

/// Process-level configuration shared by every session in a headless process.
#[derive(Debug, Clone)]
pub struct HeadlessConfig {
    /// Relative-path base and default writable root.
    pub workspace: PathBuf,
    /// Extra read-only roots.
    pub allow_read: Vec<PathBuf>,
    /// Extra writable roots.
    pub allow_write: Vec<PathBuf>,
    /// Explicit model root (process-level; a second value requires a new process).
    pub models_dir: Option<PathBuf>,
    /// Ignore user UiSettings and use code defaults (deterministic CI mode).
    pub isolated: bool,
    /// Allow overwriting existing outputs when the request also asks for it.
    pub overwrite: bool,
    /// Allow edits (MCP server: default read-only).
    pub allow_edit: bool,
    /// Per-request timeout in seconds (0 = unlimited).
    pub timeout_secs: u64,
}

impl Default for HeadlessConfig {
    fn default() -> Self {
        Self {
            workspace: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            allow_read: Vec::new(),
            allow_write: Vec::new(),
            models_dir: None,
            isolated: false,
            overwrite: false,
            allow_edit: true,
            timeout_secs: 0,
        }
    }
}

impl HeadlessConfig {
    pub fn workspace(&self) -> &Path {
        &self.workspace
    }

    /// Absolute writable roots: workspace + explicit allow-write roots.
    pub fn write_roots(&self) -> Vec<PathBuf> {
        let mut roots = vec![self.workspace.clone()];
        roots.extend(self.allow_write.iter().cloned());
        roots
    }

    /// All roots a session may read from: write roots + allow-read roots.
    pub fn read_roots(&self) -> Vec<PathBuf> {
        let mut roots = self.write_roots();
        roots.extend(self.allow_read.iter().cloned());
        roots
    }

    /// Build the shared permission snapshot for a session.
    ///
    /// `file_roots` (writable) come from the workspace and `--allow-write`
    /// only; `--allow-read` roots are reported separately as read-only so the
    /// project directory can be read without becoming a write root.
    pub fn permissions(&self) -> hifishifter_editor_service::McpPermissions {
        let mut roots: Vec<PathBuf> = self.write_roots();
        roots.sort();
        roots.dedup();
        let mut read_only = self.allow_read.clone();
        read_only.sort();
        read_only.dedup();
        hifishifter_editor_service::McpPermissions {
            edit_project: self.allow_edit,
            control_ui: false,
            allow_overwrite: self.overwrite,
            file_roots: roots,
            read_only_roots: read_only,
        }
    }
}
