//! Shared MCP control state: sessions, permissions, idempotency ledger, audit
//! ring and activity tracker. Moved out of the Tauri App so the headless
//! backend and the App backend drive the exact same executor state machine.

use hifishifter_mcp::activity::{ActivityLimits, ActivityTracker};
use hifishifter_mcp::discovery;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

use crate::{path_safety, voicebank};

pub const DEFAULT_SESSION_ID: &str = "default";
pub const SESSION_IDLE_TTL: Duration = Duration::from_secs(30 * 60);
pub const LEDGER_TTL: Duration = Duration::from_secs(30 * 60);
pub const AUDIT_RECENT_LIMIT: usize = 512;
pub const AUDIT_FILE_MAX_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub sequence: u64,
    pub timestamp_unix_ms: u64,
    pub idempotency_key: String,
    pub label: Option<String>,
    pub operation_count: usize,
    pub revision: String,
    pub created_track_ids: Vec<String>,
    pub created_clip_ids: Vec<String>,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub tool: String,
    #[serde(default)]
    pub kind_summary: Vec<String>,
    #[serde(default)]
    pub code: Option<String>,
    #[serde(default)]
    pub duration_ms: u64,
    #[serde(default)]
    pub output_paths: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct McpPermissions {
    #[serde(default)]
    pub edit_project: bool,
    #[serde(default)]
    pub control_ui: bool,
    #[serde(default)]
    pub allow_overwrite: bool,
    #[serde(default)]
    pub file_roots: Vec<PathBuf>,
    /// Roots that may be read but never written (CLI `--allow-read`, the
    /// read-only project directory of `hifs mcp --project`).
    #[serde(default)]
    pub read_only_roots: Vec<PathBuf>,
}

pub struct McpSession {
    pub id: String,
    pub created_at: Instant,
    pub last_activity: Mutex<Instant>,
    pub workspace: Mutex<Option<PathBuf>>,
    pub voicebank: Mutex<voicebank::VoicebankRegistry>,
}

impl McpSession {
    fn new(id: String) -> Self {
        let now = Instant::now();
        Self {
            id,
            created_at: now,
            last_activity: Mutex::new(now),
            workspace: Mutex::new(None),
            voicebank: Mutex::new(voicebank::VoicebankRegistry::default()),
        }
    }

    fn touch(&self) {
        *self.last_activity.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
    }

    fn idle_for(&self, now: Instant) -> Duration {
        now.saturating_duration_since(*self.last_activity.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

#[derive(Debug, Clone)]
pub struct LedgerRecord {
    pub key: String,
    pub request_hash: String,
    pub value: Value,
    pub session_id: String,
    pub created_at: Instant,
}

pub struct Running {
    pub endpoint: String,
    pub port: u16,
    pub cancel: CancellationToken,
    pub auth_token: String,
    pub auth_required: bool,
    pub generation: u64,
}

pub struct McpControl {
    pub running: Mutex<Option<Running>>,
    pub instance_id: String,
    pub ledger: Mutex<VecDeque<LedgerRecord>>,
    pub audit: Mutex<VecDeque<AuditEntry>>,
    pub next_audit_seq: AtomicU64,
    pub view_revision: Mutex<Option<String>>,
    pub view_requests: Mutex<HashMap<String, std::sync::mpsc::Sender<Value>>>,
    pub sessions: Mutex<HashMap<String, Arc<McpSession>>>,
    pub open_sessions: Mutex<HashSet<String>>,
    pub permissions: Mutex<McpPermissions>,
    pub token_enabled: AtomicBool,
    pub start_on_launch: AtomicBool,
    pub preferred_port: Mutex<Option<u16>>,
    pub activity: Mutex<ActivityTracker>,
    pub next_generation: AtomicU64,
    pub audit_file_lock: Mutex<()>,
}

impl Default for McpControl {
    fn default() -> Self {
        let mut sessions = HashMap::new();
        sessions.insert(
            DEFAULT_SESSION_ID.to_owned(),
            Arc::new(McpSession::new(DEFAULT_SESSION_ID.to_owned())),
        );
        Self {
            running: Mutex::new(None),
            instance_id: uuid::Uuid::new_v4().to_string(),
            ledger: Mutex::new(Default::default()),
            audit: Mutex::new(Default::default()),
            next_audit_seq: AtomicU64::new(0),
            view_revision: Mutex::new(None),
            view_requests: Mutex::new(Default::default()),
            sessions: Mutex::new(sessions),
            open_sessions: Mutex::new(Default::default()),
            permissions: Mutex::new(McpPermissions::default()),
            token_enabled: AtomicBool::new(false),
            start_on_launch: AtomicBool::new(false),
            preferred_port: Mutex::new(Some(hifishifter_mcp::server::LOCAL_PORT)),
            activity: Mutex::new(Default::default()),
            next_generation: AtomicU64::new(0),
            audit_file_lock: Mutex::new(()),
        }
    }
}

pub fn discovery_dir() -> Option<PathBuf> {
    hifishifter_kernel::app_paths::local_data_dir().map(|root| root.join("mcp").join("instances"))
}

/// The executable a copied stdio configuration should invoke.
///
/// AppImage's `current_exe()` points into the ephemeral mount, so prefer the
/// `APPIMAGE` path the AppImage runtime provides when it is a real file.
pub fn app_executable_path() -> Option<PathBuf> {
    if let Some(appimage) = std::env::var_os("APPIMAGE") {
        let path = PathBuf::from(appimage);
        if path.is_file() {
            return Some(path);
        }
    }
    std::env::current_exe().ok()
}

pub fn permissions_json(permissions: &McpPermissions) -> Value {
    let summary = hifishifter_mcp::agent_view::AgentAccessPermissionSummary {
        edit: permissions.edit_project,
        control_ui: permissions.control_ui,
        allow_overwrite: permissions.allow_overwrite,
        file_roots: permissions
            .file_roots
            .iter()
            .map(|root| path_safety::path_string(root))
            .collect(),
    };
    let mut value = summary.to_value_with_edit_key("edit_project");
    if let Some(object) = value.as_object_mut() {
        object.insert(
            "private_root".into(),
            json!(path_safety::path_string(&path_safety::private_root())),
        );
    }
    value
}

impl McpControl {
    pub fn session(&self, session_id: &str) -> Arc<McpSession> {
        let id = if session_id.trim().is_empty() {
            DEFAULT_SESSION_ID
        } else {
            session_id
        };
        let now = Instant::now();
        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        sessions.retain(|key, session| {
            key == DEFAULT_SESSION_ID || key == id || session.idle_for(now) <= SESSION_IDLE_TTL
        });
        if let Some(session) = sessions.get(id) {
            session.touch();
            return session.clone();
        }
        let session = Arc::new(McpSession::new(id.to_owned()));
        sessions.insert(id.to_owned(), session.clone());
        session
    }

    #[cfg(test)]
    pub fn default_session(&self) -> Arc<McpSession> {
        self.session(DEFAULT_SESSION_ID)
    }

    pub fn session_opened(&self, session_id: &str) {
        let _ = self.session(session_id);
        self.open_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(session_id.to_owned());
    }

    pub fn session_closed(&self, session_id: &str) {
        self.open_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(session_id);
        if session_id != DEFAULT_SESSION_ID {
            self.sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(session_id);
        }
    }

    pub fn reset_sessions(&self) {
        self.open_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let mut sessions = self.sessions.lock().unwrap_or_else(|e| e.into_inner());
        sessions.clear();
        sessions.insert(
            DEFAULT_SESSION_ID.to_owned(),
            Arc::new(McpSession::new(DEFAULT_SESSION_ID.to_owned())),
        );
    }

    pub fn session_meta(&self, session: &McpSession) -> Value {
        let elapsed = session
            .last_activity
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .elapsed();
        let expires_in_sec = SESSION_IDLE_TTL.saturating_sub(elapsed).as_secs();
        json!({
            "session_id": session.id,
            "session_age_sec": session.created_at.elapsed().as_secs(),
            "session_expires_in_sec": expires_in_sec,
            "session_ttl_sec": SESSION_IDLE_TTL.as_secs(),
        })
    }

    pub fn permissions_snapshot(&self) -> McpPermissions {
        self.permissions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn permissions_value(&self) -> Value {
        permissions_json(&self.permissions_snapshot())
    }

    pub fn set_permissions(&self, permissions: McpPermissions) {
        *self.permissions.lock().unwrap_or_else(|e| e.into_inner()) = permissions;
    }

    pub fn token_enabled(&self) -> bool {
        self.token_enabled.load(Ordering::Relaxed)
    }

    pub fn set_token_enabled(&self, enabled: bool) {
        self.token_enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn start_on_launch(&self) -> bool {
        self.start_on_launch.load(Ordering::Relaxed)
    }

    pub fn set_start_on_launch(&self, enabled: bool) {
        self.start_on_launch.store(enabled, Ordering::Relaxed);
    }

    pub fn preferred_port(&self) -> Option<u16> {
        *self
            .preferred_port
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_preferred_port(&self, port: Option<u16>) {
        *self
            .preferred_port
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = port;
    }

    pub fn connected_sessions(&self) -> usize {
        self.open_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub fn try_begin_call(
        &self,
        session_id: &str,
        tool: &str,
        phase: &str,
        label: Option<String>,
        cancel: Arc<AtomicBool>,
    ) -> Result<u64, Value> {
        self.session(session_id);
        let mut activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        activity
            .try_begin_call(
                session_id,
                tool,
                phase,
                label,
                Some(cancel),
                &ActivityLimits::default(),
            )
            .map_err(|limit| limit.to_json())
    }

    pub fn finish_call(
        &self,
        call_id: u64,
        ok: bool,
        code: Option<String>,
        duration_ms: Option<u64>,
        revision: Option<String>,
        output_paths: Vec<String>,
    ) -> Option<Value> {
        let mut activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        let record =
            activity.finish_call(call_id, ok, code, duration_ms, revision, output_paths)?;
        let record = record.to_value();
        drop(activity);
        // Persist every tool call (reads, writes, failures and permission
        // denials) with session/tool/result metadata. The in-memory ring above
        // feeds the UI; this rotating JSONL is the durable audit trail.
        self.append_call_audit_file(&record);
        Some(record)
    }

    /// Append one activity/audit record to the rotating `calls.jsonl` file.
    /// Never includes tool arguments, notebook text, audio or tokens.
    pub fn append_call_audit_file(&self, record: &Value) {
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
            .unwrap_or_else(|e| e.into_inner());
        let path = dir.join("calls.jsonl");
        if std::fs::metadata(&path)
            .map(|meta| meta.len() > AUDIT_FILE_MAX_BYTES)
            .unwrap_or(false)
        {
            let rotated = dir.join("calls.1.jsonl");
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

    pub fn cancel_active_calls(&self) {
        let activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        activity.cancel_active_calls();
    }

    pub fn activity_snapshot(&self) -> Value {
        let activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        activity.activity_snapshot(self.connected_sessions())
    }

    pub fn recent_operations(&self) -> Vec<Value> {
        let activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        activity.recent_operations(hifishifter_mcp::activity::ACTIVITY_RETURN_LIMIT)
    }

    pub fn record_audit(&self, entry: AuditEntry) {
        {
            let mut audit = self.audit.lock().unwrap_or_else(|e| e.into_inner());
            audit.push_back(entry.clone());
            while audit.len() > AUDIT_RECENT_LIMIT {
                audit.pop_front();
            }
        }
        self.append_audit_file(&entry);
    }

    pub fn append_audit_file(&self, entry: &AuditEntry) {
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
            .unwrap_or_else(|e| e.into_inner());
        let path = dir.join("audit.jsonl");
        if std::fs::metadata(&path)
            .map(|meta| meta.len() > AUDIT_FILE_MAX_BYTES)
            .unwrap_or(false)
        {
            let rotated = dir.join("audit.1.jsonl");
            let _ = std::fs::remove_file(&rotated);
            let _ = std::fs::rename(&path, &rotated);
        }
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            use std::io::Write;
            if let Ok(line) = serde_json::to_string(entry) {
                let _ = writeln!(file, "{line}");
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
            }
        }
    }

    pub fn stop(&self) {
        let running = self
            .running
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(r) = running {
            r.cancel.cancel();
        }
        self.cancel_active_calls();
        self.view_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.reset_sessions();
        if let Some(dir) = discovery_dir() {
            discovery::remove_instance_record(&dir, &self.instance_id);
        }
    }

    pub fn stop_if_generation(&self, generation: u64) -> bool {
        let mut guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_some_and(|r| r.generation == generation) {
            if let Some(r) = guard.take() {
                r.cancel.cancel();
            }
            drop(guard);
            self.cancel_active_calls();
            self.reset_sessions();
            if let Some(dir) = discovery_dir() {
                discovery::remove_instance_record(&dir, &self.instance_id);
            }
            true
        } else {
            false
        }
    }

    pub fn status(&self) -> Value {
        let guard = self.running.lock().unwrap_or_else(|e| e.into_inner());
        let activity = self.activity_snapshot();
        let permissions = self.permissions_value();
        let token_enabled = self.token_enabled();
        let start_on_launch = self.start_on_launch();
        let preferred_port = self.preferred_port();
        match guard.as_ref() {
            None => json!({
                "ok": true,
                "enabled": false,
                "instance_id": self.instance_id,
                "auth_required": false,
                "token_enabled": token_enabled,
                "start_on_launch": start_on_launch,
                "preferred_port": preferred_port,
                "permissions": permissions,
                "activity": activity,
                "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
                "capabilities": hifishifter_mcp::agent_view::AgentAccessCapabilities::app().to_value(),
            }),
            Some(r) => {
                let executable = app_executable_path()
                    .map(|path| path.to_string_lossy().to_string())
                    .unwrap_or_else(|| "HiFiShifter".to_string());
                let client_config = hifishifter_mcp::agent_view::http_client_config(
                    "HiFiShifter",
                    &r.endpoint,
                    r.auth_required.then_some(r.auth_token.as_str()),
                    false,
                );
                let client_config_stdio = hifishifter_mcp::agent_view::stdio_client_config(
                    "HiFiShifter",
                    &executable,
                    &["--mcp-stdio"],
                );
                json!({
                    "ok": true,
                    "enabled": true,
                    "instance_id": self.instance_id,
                    "port": r.port,
                    "endpoint": r.endpoint,
                    "auth_required": r.auth_required,
                    "token_enabled": token_enabled,
                    "start_on_launch": start_on_launch,
                    "preferred_port": preferred_port,
                    "permissions": permissions,
                    "activity": activity,
                    "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
                    "recent_operations": self.recent_operations(),
                    "client_config": client_config,
                    "client_config_stdio": client_config_stdio,
                    "capabilities": hifishifter_mcp::agent_view::AgentAccessCapabilities::app().to_value()
                })
            }
        }
    }
}
