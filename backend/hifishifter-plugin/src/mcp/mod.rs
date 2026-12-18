//! In-process MCP Hub for the DAW plug-in surface.
//!
//! One Hub serves the whole host process. Documents are addressable only through
//! `hfs_list_targets` / `hfs_use_target` (a per-MCP-session binding); nothing here
//! guesses "the most recently active" instance. Requests are routed to the
//! document's existing `EditorSession` through `submit_external`, so they use the
//! same actor FIFO, slow lane and command dispatch as the UI.

pub mod backend;
pub mod hub;
pub mod path_policy;
pub mod render;
pub mod targets;

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;
use std::time::{Duration, Instant};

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

/// How long an `hfs_edit` idempotency record lives (same as the App's ledger).
pub(crate) const EDIT_LEDGER_TTL: Duration = Duration::from_secs(30 * 60);

/// Rotate the plug-in call audit at the same 8 MB limit as the App's calls.jsonl.
const PLUGIN_CALL_AUDIT_MAX_BYTES: u64 = 8 * 1024 * 1024;

/// One accepted `hfs_edit` keyed by (session, target, idempotency_key).
#[derive(Clone)]
pub(crate) struct EditLedgerEntry {
    pub session_id: String,
    pub target_id: String,
    pub key: String,
    pub request_hash: String,
    pub value: serde_json::Value,
    pub created_at: Instant,
}

/// In-memory, per host process, never persisted across restarts.
#[derive(Default)]
pub(crate) struct EditLedger {
    entries: VecDeque<EditLedgerEntry>,
}

impl EditLedger {
    fn prune(&mut self, now: Instant) {
        while let Some(front) = self.entries.front() {
            if now.duration_since(front.created_at) > EDIT_LEDGER_TTL {
                self.entries.pop_front();
            } else {
                break;
            }
        }
    }

    fn lookup(&self, session_id: &str, target_id: &str, key: &str) -> Option<&EditLedgerEntry> {
        self.entries.iter().find(|entry| {
            entry.session_id == session_id && entry.target_id == target_id && entry.key == key
        })
    }

    fn record(&mut self, entry: EditLedgerEntry) {
        const MAX_ENTRIES: usize = 512;
        while self.entries.len() >= MAX_ENTRIES {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }
}

/// One in-flight MCP tool call, mirrored into the dialog's activity view.
pub(crate) struct ActiveCall {
    session_id: String,
    tool: String,
    phase: String,
    label: Option<String>,
    started: Instant,
}

/// In-memory (never persisted) ring of the most recent tool calls.
#[derive(Default)]
pub(crate) struct ActivityState {
    active: HashMap<u64, ActiveCall>,
    recent: VecDeque<serde_json::Value>,
    last: Option<serde_json::Value>,
    next_id: u64,
}

pub(crate) const ACTIVITY_RECENT_LIMIT: usize = 10;

/// Process-wide state shared by the HTTP backend and the enable/disable API.
#[derive(Default)]
pub(crate) struct Shared {
    sessions: Mutex<HashMap<String, String>>,
    permissions: Mutex<HashMap<String, TargetPermissions>>,
    /// Serializes `hfs_edit` calls so the ledger check + actor call + record is one
    /// critical section per host process. The actor still serializes actual writes.
    edit_gate: tokio::sync::Mutex<()>,
    ledger: Mutex<EditLedger>,
    /// In-flight editor-view requests waiting for the attached WebView to reply.
    view_requests: Mutex<HashMap<String, tokio::sync::oneshot::Sender<serde_json::Value>>>,
    /// Per-MCP-session local output workspace (never persisted, never deletes files).
    workspaces: Mutex<HashMap<String, PathBuf>>,
    /// Process-wide preview/export slot: concurrency = 1 across the host process.
    pub(crate) render_busy: AtomicBool,
    /// MCP transport sessions that are currently open (from EditorBackend hooks).
    open_sessions: Mutex<HashSet<String>>,
    /// Recent/active MCP tool calls for the dialog activity view.
    activity: Mutex<ActivityState>,
    /// Serializes appends to this process's plugin-calls-<pid>.jsonl.
    audit_file_lock: Mutex<()>,
    /// Result of the last `plugin_mcp_test_connection` probe.
    connection_test: Mutex<Option<serde_json::Value>>,
    /// Guards against overlapping connection probes.
    connection_test_running: std::sync::atomic::AtomicBool,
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
        self.open_sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(session_id);
        self.workspaces
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(session_id);
    }

    /// The per-MCP-session local output workspace, if one was configured.
    pub fn workspace(&self, session_id: &str) -> Option<PathBuf> {
        self.workspaces
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(session_id)
            .cloned()
    }

    pub fn set_workspace(&self, session_id: &str, path: Option<PathBuf>) {
        let mut workspaces = self
            .workspaces
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        match path {
            Some(path) => {
                workspaces.insert(session_id.to_owned(), path);
            }
            None => {
                workspaces.remove(session_id);
            }
        }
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

    /// Drop permission entries for targets that no longer exist. Target ids are
    /// never reused, so an old entry can never apply to a new target — this is
    /// only bounded-memory hygiene.
    pub fn retain_permissions(&self, live_target_ids: &HashSet<String>) {
        self.lock_permissions()
            .retain(|target_id, _| live_target_ids.contains(target_id));
    }

    /// Number of MCP sessions currently bound to one target.
    pub fn bound_sessions(&self, target_id: &str) -> usize {
        self.lock_sessions()
            .values()
            .filter(|bound| bound.as_str() == target_id)
            .count()
    }

    pub fn session_opened(&self, session_id: &str) {
        self.open_sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(session_id.to_owned());
    }

    pub fn connected_sessions(&self) -> usize {
        self.open_sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .len()
    }

    pub fn begin_call(
        &self,
        session_id: &str,
        tool: &str,
        phase: &str,
        label: Option<String>,
    ) -> u64 {
        let mut activity = self
            .activity
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        activity.next_id = activity.next_id.saturating_add(1);
        let id = activity.next_id;
        activity.active.insert(
            id,
            ActiveCall {
                session_id: session_id.to_owned(),
                tool: tool.to_owned(),
                phase: phase.to_owned(),
                label,
                started: Instant::now(),
            },
        );
        id
    }

    /// Close one tracked tool call and append a recent-operations record.
    pub fn finish_call(
        &self,
        call_id: u64,
        ok: bool,
        code: Option<String>,
        duration_ms: Option<u64>,
        revision: Option<String>,
        output_paths: Vec<String>,
    ) -> Option<serde_json::Value> {
        let mut activity = self
            .activity
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let active = activity.active.remove(&call_id)?;
        let duration_ms =
            duration_ms.unwrap_or_else(|| active.started.elapsed().as_millis() as u64);
        let record = serde_json::json!({
            "tool": active.tool,
            "label": active.label,
            "session_id": active.session_id,
            "phase": active.phase,
            "at_ms": hifishifter_mcp::discovery::now_unix_ms(),
            "duration_ms": duration_ms,
            "ok": ok,
            "code": code,
            "revision": revision,
            "output_paths": output_paths,
        });
        activity.last = Some(record.clone());
        activity.recent.push_front(record.clone());
        while activity.recent.len() > ACTIVITY_RECENT_LIMIT {
            activity.recent.pop_back();
        }
        drop(activity);
        // Durable per-host audit trail. The App uses calls.jsonl; the plug-in
        // writes its own pid-scoped file so the two processes never interleave.
        // Records contain metadata only (no arguments, token or audio).
        self.append_plugin_call_audit_file(&record);
        Some(record)
    }

    /// Append one activity record to `mcp/plugin-calls-<pid>.jsonl`.
    fn append_plugin_call_audit_file(&self, record: &serde_json::Value) {
        let Some(root) = hifishifter_kernel::app_paths::local_data_dir() else {
            return;
        };
        let dir = root.join("mcp");
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        let _guard = self
            .audit_file_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let path = dir.join(format!("plugin-calls-{}.jsonl", std::process::id()));
        if std::fs::metadata(&path)
            .map(|meta| meta.len() > PLUGIN_CALL_AUDIT_MAX_BYTES)
            .unwrap_or(false)
        {
            let rotated = dir.join(format!("plugin-calls-{}.1.jsonl", std::process::id()));
            let _ = std::fs::remove_file(&rotated);
            let _ = std::fs::rename(&path, &rotated);
        }
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            use std::io::Write;
            if let Ok(line) = serde_json::to_string(record) {
                let _ = writeln!(file, "{line}");
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
            }
        }
    }

    /// Snapshot shaped like the App's `activity` object.
    pub fn activity_snapshot(&self, edit_mode: bool) -> serde_json::Value {
        let activity = self
            .activity
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let active_calls = activity.active.len();
        let mut editing = 0usize;
        let mut rendering = 0usize;
        let mut waiting = 0usize;
        for call in activity.active.values() {
            match call.phase.as_str() {
                "rendering" => rendering += 1,
                "waiting" => waiting += 1,
                _ => editing += 1,
            }
        }
        let connected = self.connected_sessions();
        let phase = if rendering > 0 {
            "rendering"
        } else if waiting > 0 {
            "waiting"
        } else if editing > 0 {
            "editing"
        } else if connected > 0 {
            "connected"
        } else {
            "idle"
        };
        serde_json::json!({
            "mode": if edit_mode { "edit" } else { "read_only" },
            "connected_sessions": connected,
            "active_calls": active_calls,
            "phase": phase,
            "last": activity.last.clone().unwrap_or(serde_json::Value::Null),
        })
    }

    pub fn recent_operations(&self) -> Vec<serde_json::Value> {
        self.activity
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .recent
            .iter()
            .take(10)
            .cloned()
            .collect()
    }

    pub fn connection_test(&self) -> Option<serde_json::Value> {
        self.connection_test
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    pub fn set_connection_test(&self, value: Option<serde_json::Value>) {
        *self
            .connection_test
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = value;
    }

    pub fn connection_test_running(&self) -> bool {
        self.connection_test_running
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Try to reserve the single connection-probe slot. Returns false when one
    /// is already running.
    pub fn begin_connection_test(&self) -> bool {
        !self
            .connection_test_running
            .swap(true, std::sync::atomic::Ordering::AcqRel)
    }

    pub fn end_connection_test(&self) {
        self.connection_test_running
            .store(false, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn register_view_request(
        &self,
        id: String,
    ) -> Option<tokio::sync::oneshot::Receiver<serde_json::Value>> {
        let mut pending = self
            .view_requests
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if pending.len() >= 8 {
            return None;
        }
        let (sender, receiver) = tokio::sync::oneshot::channel();
        pending.insert(id, sender);
        Some(receiver)
    }

    pub(crate) fn cancel_view_request(&self, id: &str) {
        self.view_requests
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(id);
    }

    pub(crate) fn reply_view(&self, id: &str, value: serde_json::Value) -> serde_json::Value {
        let sender = self
            .view_requests
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .remove(id);
        let accepted = sender.is_some_and(|sender| sender.send(value).is_ok());
        serde_json::json!({"ok": accepted})
    }

    pub fn reset(&self) {
        self.lock_sessions().clear();
        self.open_sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
        {
            let mut activity = self
                .activity
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            activity.active.clear();
            activity.recent.clear();
            activity.last = None;
        }
        self.set_connection_test(None);
        self.lock_permissions().clear();
        self.workspaces
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
        // render_busy is owned by the live RenderPermit: clearing it here while
        // a cancelled render is still winding down would let a re-enabled Hub
        // start a second render, and the old permit's Drop would then clear the
        // flag under the new render (breaking process-wide concurrency = 1).
        // Each permit clears the flag itself when its task ends.
        self.lock_ledger().entries.clear();
        self.view_requests
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clear();
    }

    fn lock_ledger(&self) -> std::sync::MutexGuard<'_, EditLedger> {
        self.ledger
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    /// Lock the idempotency ledger for a synchronous check/record.
    pub(crate) fn ledger(&self) -> std::sync::MutexGuard<'_, EditLedger> {
        self.lock_ledger()
    }

    /// Serialize edit execution (ledger check → actor call → record).
    pub(crate) async fn edit_gate(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.edit_gate.lock().await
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
    fn finish_call_writes_a_pid_scoped_plugin_call_audit_line() {
        let shared = Shared::default();
        let call_id = shared.begin_call(
            "plugin-audit-session",
            "hfs_test_plugin_audit",
            "connected",
            Some("plugin audit label".into()),
        );
        let record = shared
            .finish_call(call_id, true, None, Some(3), None, Vec::new())
            .expect("finished call");
        assert_eq!(record["tool"], "hfs_test_plugin_audit");
        assert!(record.get("token").is_none());
        let path = hifishifter_kernel::app_paths::local_data_dir()
            .expect("local data dir")
            .join("mcp")
            .join(format!("plugin-calls-{}.jsonl", std::process::id()));
        let contents = std::fs::read_to_string(&path).expect("plugin call audit file");
        assert!(contents.lines().any(|line| {
            serde_json::from_str::<serde_json::Value>(line).is_ok_and(|entry| {
                entry["tool"] == "hfs_test_plugin_audit"
                    && entry["session_id"] == "plugin-audit-session"
                    && entry["ok"] == true
            })
        }));
        assert!(!contents.contains("Bearer"));
    }

    #[test]
    fn target_ids_include_the_pid_and_document() {
        let id = crate::mcp::targets::target_id_for(42);
        assert_eq!(id, format!("doc:{}:42", std::process::id()));
    }
}
