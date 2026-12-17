//! In-process MCP Hub for the DAW plug-in surface.
//!
//! One Hub serves the whole host process. Documents are addressable only through
//! `hfs_list_targets` / `hfs_use_target` (a per-MCP-session binding); nothing here
//! guesses "the most recently active" instance. Requests are routed to the
//! document's existing `EditorSession` through `submit_external`, so they use the
//! same actor FIFO, slow lane and command dispatch as the UI.

pub mod backend;
pub mod hub;
pub mod targets;

use std::collections::HashMap;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

/// Per-document permissions granted by the user through the plug-in MCP dialog.
/// Everything defaults to false/empty: a new document is read-only until the
/// user explicitly grants more.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetPermissions {
    pub edit_document: bool,
    pub control_ui: bool,
    pub allow_overwrite: bool,
    pub file_roots: Vec<String>,
}

impl TargetPermissions {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "edit_document": self.edit_document,
            "control_ui": self.control_ui,
            "allow_overwrite": self.allow_overwrite,
            "file_roots": self.file_roots,
        })
    }
}

/// Patch accepted from the plug-in settings dialog.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionsPatch {
    #[serde(default)]
    pub edit_document: Option<bool>,
    #[serde(default)]
    pub control_ui: Option<bool>,
    #[serde(default)]
    pub allow_overwrite: Option<bool>,
    #[serde(default)]
    pub file_roots: Option<Vec<String>>,
}

/// Process-wide state shared by the HTTP backend and the enable/disable API.
#[derive(Default)]
pub(crate) struct Shared {
    sessions: Mutex<HashMap<String, String>>,
    permissions: Mutex<HashMap<String, TargetPermissions>>,
}

impl Shared {
    fn lock_sessions(&self) -> std::sync::MutexGuard<'_, HashMap<String, String>> {
        self.sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
    fn lock_permissions(&self) -> std::sync::MutexGuard<'_, HashMap<String, TargetPermissions>> {
        self.permissions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    pub fn bind(&self, session_id: &str, target_id: Option<String>) {
        let mut sessions = self.lock_sessions();
        match target_id {
            Some(target_id) => {
                sessions.insert(session_id.to_owned(), target_id);
            }
            None => {
                sessions.remove(session_id);
            }
        }
    }

    pub fn binding(&self, session_id: &str) -> Option<String> {
        self.lock_sessions().get(session_id).cloned()
    }

    pub fn clear_session(&self, session_id: &str) {
        self.lock_sessions().remove(session_id);
    }

    pub fn permissions(&self, target_id: &str) -> TargetPermissions {
        self.lock_permissions()
            .get(target_id)
            .cloned()
            .unwrap_or_default()
    }

    pub fn set_permissions(&self, target_id: &str, permissions: TargetPermissions) {
        self.lock_permissions()
            .insert(target_id.to_owned(), permissions);
    }

    pub fn reset(&self) {
        self.lock_sessions().clear();
        self.lock_permissions().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bindings_are_per_session_and_reset_clears_permissions() {
        let shared = Shared::default();
        shared.bind("a", Some("doc:1:1".into()));
        shared.bind("b", Some("doc:1:2".into()));
        assert_eq!(shared.binding("a").as_deref(), Some("doc:1:1"));
        assert_eq!(shared.binding("b").as_deref(), Some("doc:1:2"));
        shared.bind("a", None);
        assert_eq!(shared.binding("a"), None);
        assert_eq!(shared.binding("b").as_deref(), Some("doc:1:2"));

        assert_eq!(shared.permissions("doc:1:1"), TargetPermissions::default());
        shared.set_permissions(
            "doc:1:1",
            TargetPermissions {
                edit_document: true,
                control_ui: false,
                allow_overwrite: false,
                file_roots: vec!["E:/work".into()],
            },
        );
        assert!(shared.permissions("doc:1:1").edit_document);
        assert!(!shared.permissions("doc:1:1").control_ui);
        assert_eq!(shared.permissions("doc:1:2"), TargetPermissions::default());
        shared.reset();
        assert_eq!(shared.binding("b"), None);
        assert_eq!(shared.permissions("doc:1:1"), TargetPermissions::default());
    }

    #[test]
    fn target_ids_include_the_pid_and_document() {
        let id = crate::mcp::targets::target_id_for(42);
        assert_eq!(id, format!("doc:{}:42", std::process::id()));
    }
}
