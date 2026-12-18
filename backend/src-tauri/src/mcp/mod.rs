//! App-owned MCP lifecycle, discovery lease registration, session state and GUI view bridge.
//! Disabled by default unless `--enable-mcp` is passed; never loads a second project.

mod draft;
mod editor;
mod export;
mod host;
mod midi;
mod notebook;
mod path_safety;
mod preview;
mod scope;
mod voicebank;
mod waveform;
mod workspace;

use hifishifter_mcp::{
    discovery::{self, InstanceKind, InstanceRecord},
    server::ServerAuth,
    EditorBackend, EditorRequest,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};
use tauri::{Emitter, Manager};
use tokio_util::sync::CancellationToken;

pub(crate) const DEFAULT_SESSION_ID: &str = "default";
pub(crate) const SESSION_IDLE_TTL: Duration = Duration::from_secs(30 * 60);
pub(crate) const LEDGER_TTL: Duration = Duration::from_secs(30 * 60);
const ACTIVITY_RECENT_LIMIT: usize = 64;
const AUDIT_RECENT_LIMIT: usize = 512;
const AUDIT_FILE_MAX_BYTES: u64 = 8 * 1024 * 1024;
const DISCOVERY_HEARTBEAT: Duration = Duration::from_secs(15);
const DISCOVERY_LEASE_TTL_MS: u64 = 45_000;
/// Hard upper bounds for in-flight MCP tool calls. These are deliberately
/// enforced before any handler runs so a client cannot pin unbounded blocking
/// workers or trigger concurrent long renders.
const MAX_ACTIVE_CALLS: usize = 64;
const MAX_ACTIVE_CALLS_PER_SESSION: usize = 16;
const MAX_CONCURRENT_RENDERING_CALLS: usize = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AuditEntry {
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
pub(crate) struct McpPermissions {
    #[serde(default)]
    pub edit_project: bool,
    #[serde(default)]
    pub control_ui: bool,
    #[serde(default)]
    pub allow_overwrite: bool,
    #[serde(default)]
    pub file_roots: Vec<PathBuf>,
}

pub(crate) struct McpSession {
    pub id: String,
    pub created_at: Instant,
    pub last_activity: Mutex<Instant>,
    pub workspace: Mutex<Option<PathBuf>>,
    pub(in crate::mcp) voicebank: Mutex<voicebank::VoicebankRegistry>,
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
pub(super) struct LedgerRecord {
    pub key: String,
    pub request_hash: String,
    pub value: Value,
    pub session_id: String,
    pub created_at: Instant,
}

#[derive(Debug, Clone)]
struct ActiveCall {
    session_id: String,
    tool: String,
    phase: String,
    label: Option<String>,
    started: Instant,
    cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct ActivityState {
    active: HashMap<u64, ActiveCall>,
    last: Option<Value>,
    recent: VecDeque<Value>,
}

struct Running {
    endpoint: String,
    port: u16,
    cancel: CancellationToken,
    auth_token: String,
    auth_required: bool,
    generation: u64,
}

pub(crate) struct McpControl {
    running: Mutex<Option<Running>>,
    pub instance_id: String,
    pub(super) ledger: Mutex<VecDeque<LedgerRecord>>,
    pub(super) audit: Mutex<VecDeque<AuditEntry>>,
    pub(super) next_audit_seq: AtomicU64,
    pub(super) view_revision: Mutex<Option<String>>,
    view_requests: Mutex<HashMap<String, std::sync::mpsc::Sender<Value>>>,
    sessions: Mutex<HashMap<String, Arc<McpSession>>>,
    open_sessions: Mutex<HashSet<String>>,
    permissions: Mutex<McpPermissions>,
    token_enabled: AtomicBool,
    start_on_launch: AtomicBool,
    preferred_port: Mutex<Option<u16>>,
    activity: Mutex<ActivityState>,
    next_call_id: AtomicU64,
    next_generation: AtomicU64,
    audit_file_lock: Mutex<()>,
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
            next_call_id: AtomicU64::new(0),
            next_generation: AtomicU64::new(0),
            audit_file_lock: Mutex::new(()),
        }
    }
}

pub(super) fn discovery_dir() -> Option<PathBuf> {
    hifishifter_kernel::app_paths::local_data_dir().map(|root| root.join("mcp").join("instances"))
}

/// Where the user-facing MCP documentation bundle was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GuideSource {
    Resource,
    Repo,
    Missing,
}

impl GuideSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::Resource => "resource",
            Self::Repo => "repo",
            Self::Missing => "missing",
        }
    }
}

#[derive(Debug, Clone)]
struct GuidePaths {
    source: GuideSource,
    resource_dir: Option<PathBuf>,
    guide_root: Option<PathBuf>,
    doc_path: Option<PathBuf>,
    api_reference_path: Option<PathBuf>,
}

/// A source checkout may fall back to the repository docs, but only in debug builds or
/// when an operator explicitly opts in. Release packages must be judged by their own
/// resource directory: a compile-time `CARGO_MANIFEST_DIR` path on the build machine is
/// not part of the shipped product and used to mask missing packaging.
fn repo_docs_fallback_allowed_with(debug_build: bool, env_value: Option<&str>) -> bool {
    debug_build || env_value == Some("1")
}

fn repo_docs_fallback_allowed() -> bool {
    let env_value = std::env::var_os("HIFISHIFTER_ALLOW_REPO_DOCS")
        .map(|value| value.to_string_lossy().into_owned());
    repo_docs_fallback_allowed_with(cfg!(debug_assertions), env_value.as_deref())
}

/// Pure path resolver behind `guide_root` and `guide_info`.
///
/// `resource_dir` is Tauri's `app.path().resource_dir()`; `repo_root` is the source
/// checkout root used only when `allow_repo` is true. Keeping the decision pure lets tests
/// cover resource-only, repo-fallback and missing layouts without constructing an AppHandle.
fn resolve_guide_paths(
    resource_dir: Option<&Path>,
    repo_root: Option<&Path>,
    allow_repo: bool,
) -> GuidePaths {
    let resource_doc = resource_dir.map(|root| root.join("docs").join("mcp.md"));
    let resource_api = resource_dir.map(|root| root.join("docs").join("mcp-api-reference.md"));
    let resource_guide = resource_dir.map(|root| root.join("skills").join("hfs-use"));
    let repo_doc = repo_root.map(|root| root.join("docs").join("mcp.md"));
    let repo_api = repo_root.map(|root| root.join("docs").join("mcp-api-reference.md"));
    let repo_guide = repo_root.map(|root| root.join("skills").join("hfs-use"));

    let pick_file = |resource: Option<&PathBuf>, repo: Option<&PathBuf>| -> Option<PathBuf> {
        if let Some(path) = resource.filter(|path| path.is_file()) {
            return Some(path.clone());
        }
        if allow_repo {
            if let Some(path) = repo.filter(|path| path.is_file()) {
                return Some(path.clone());
            }
        }
        None
    };
    let pick_dir = |resource: Option<&PathBuf>, repo: Option<&PathBuf>| -> Option<PathBuf> {
        if let Some(path) = resource.filter(|path| path.is_dir()) {
            return Some(path.clone());
        }
        if allow_repo {
            if let Some(path) = repo.filter(|path| path.is_dir()) {
                return Some(path.clone());
            }
        }
        None
    };

    let resource_complete = resource_doc.as_ref().is_some_and(|path| path.is_file())
        && resource_api.as_ref().is_some_and(|path| path.is_file())
        && resource_guide.as_ref().is_some_and(|path| path.is_dir());
    let repo_complete = allow_repo
        && repo_doc.as_ref().is_some_and(|path| path.is_file())
        && repo_api.as_ref().is_some_and(|path| path.is_file())
        && repo_guide.as_ref().is_some_and(|path| path.is_dir());
    let source = if resource_complete {
        GuideSource::Resource
    } else if repo_complete {
        GuideSource::Repo
    } else {
        GuideSource::Missing
    };

    GuidePaths {
        source,
        resource_dir: resource_dir.map(Path::to_path_buf),
        guide_root: pick_dir(resource_guide.as_ref(), repo_guide.as_ref()),
        doc_path: pick_file(resource_doc.as_ref(), repo_doc.as_ref()),
        api_reference_path: pick_file(resource_api.as_ref(), repo_api.as_ref()),
    }
}

fn app_guide_paths(app: &tauri::AppHandle) -> GuidePaths {
    let resource_dir = app.path().resource_dir().ok();
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    resolve_guide_paths(
        resource_dir.as_deref(),
        Some(&repo_root),
        repo_docs_fallback_allowed(),
    )
}

/// Locate the bundled skill scripts/documentation root. Packaged builds use Tauri's
/// resource directory; only debug builds (or an explicit opt-in) may see the source tree.
pub(super) fn guide_root(app: &tauri::AppHandle) -> Option<String> {
    app_guide_paths(app)
        .guide_root
        .as_ref()
        .map(|path| path_safety::path_string(path))
}

fn permissions_json(permissions: &McpPermissions) -> Value {
    json!({
        "edit_project": permissions.edit_project,
        "control_ui": permissions.control_ui,
        "allow_overwrite": permissions.allow_overwrite,
        "file_roots": permissions.file_roots.iter().map(|root| path_safety::path_string(root)).collect::<Vec<_>>(),
        "private_root": path_safety::path_string(&path_safety::private_root()),
    })
}

pub(super) fn sync_discovery_record(
    state: &crate::state::AppState,
    control: &McpControl,
) -> Result<(), String> {
    let Some(dir) = discovery_dir() else {
        return Err("app local data directory unavailable".into());
    };
    let (endpoint, port, auth_token) = {
        let guard = control.running.lock().unwrap_or_else(|e| e.into_inner());
        let Some(r) = guard.as_ref() else {
            return Ok(());
        };
        (
            r.endpoint.clone(),
            r.port,
            if r.auth_required {
                Some(r.auth_token.clone())
            } else {
                None
            },
        )
    };
    let (project_name, project_path) = {
        let p = state.project.lock().unwrap_or_else(|e| e.into_inner());
        (p.name.clone(), p.path.clone())
    };
    let project_path = project_path.map(|path| {
        std::fs::canonicalize(&path)
            .unwrap_or_else(|_| PathBuf::from(path))
            .to_string_lossy()
            .to_string()
    });
    let record = InstanceRecord {
        instance_id: control.instance_id.clone(),
        pid: std::process::id(),
        endpoint,
        port,
        project_name,
        project_path,
        updated_at_unix_ms: discovery::now_unix_ms(),
        auth_token,
        handshake: "hifishifter-mcp-v1".to_owned(),
        lease_ttl_ms: DISCOVERY_LEASE_TTL_MS,
        kind: InstanceKind::App,
        documents: Vec::new(),
        host: None,
        app_executable: std::env::current_exe()
            .ok()
            .map(|path| path.to_string_lossy().to_string()),
    };
    discovery::write_instance_record(&dir, &record).map(|_| ())
}

impl McpControl {
    pub(crate) fn session(&self, session_id: &str) -> Arc<McpSession> {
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
    pub(crate) fn default_session(&self) -> Arc<McpSession> {
        self.session(DEFAULT_SESSION_ID)
    }

    pub(crate) fn session_opened(&self, session_id: &str) {
        let _ = self.session(session_id);
        self.open_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(session_id.to_owned());
    }

    pub(crate) fn session_closed(&self, session_id: &str) {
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

    fn reset_sessions(&self) {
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

    pub(crate) fn session_meta(&self, session: &McpSession) -> Value {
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

    pub(crate) fn permissions_snapshot(&self) -> McpPermissions {
        self.permissions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn permissions_value(&self) -> Value {
        permissions_json(&self.permissions_snapshot())
    }

    pub(crate) fn set_permissions(&self, permissions: McpPermissions) {
        *self.permissions.lock().unwrap_or_else(|e| e.into_inner()) = permissions;
    }

    pub(crate) fn token_enabled(&self) -> bool {
        self.token_enabled.load(Ordering::Relaxed)
    }

    pub(crate) fn set_token_enabled(&self, enabled: bool) {
        self.token_enabled.store(enabled, Ordering::Relaxed);
    }

    pub(crate) fn start_on_launch(&self) -> bool {
        self.start_on_launch.load(Ordering::Relaxed)
    }

    pub(crate) fn set_start_on_launch(&self, enabled: bool) {
        self.start_on_launch.store(enabled, Ordering::Relaxed);
    }

    pub(crate) fn preferred_port(&self) -> Option<u16> {
        *self
            .preferred_port
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn set_preferred_port(&self, port: Option<u16>) {
        *self
            .preferred_port
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = port;
    }

    pub(crate) fn connected_sessions(&self) -> usize {
        self.open_sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    pub(crate) fn try_begin_call(
        &self,
        session_id: &str,
        tool: &str,
        phase: &str,
        label: Option<String>,
        cancel: Arc<AtomicBool>,
    ) -> Result<u64, Value> {
        self.session(session_id);
        let mut activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        if activity.active.len() >= MAX_ACTIVE_CALLS {
            return Err(json!({
                "ok": false,
                "code": hifishifter_mcp::McpErrorCode::McpBusy.as_str(),
                "message": format!("MCP tool call limit reached ({MAX_ACTIVE_CALLS} active calls)"),
                "details": {
                    "reason": "active_call_limit",
                    "limit": MAX_ACTIVE_CALLS,
                    "retryable": true
                }
            }));
        }
        let session_calls = activity
            .active
            .values()
            .filter(|call| call.session_id == session_id)
            .count();
        if session_calls >= MAX_ACTIVE_CALLS_PER_SESSION {
            return Err(json!({
                "ok": false,
                "code": hifishifter_mcp::McpErrorCode::McpBusy.as_str(),
                "message": format!(
                    "MCP session call limit reached ({MAX_ACTIVE_CALLS_PER_SESSION} active calls)"
                ),
                "details": {
                    "reason": "session_active_call_limit",
                    "limit": MAX_ACTIVE_CALLS_PER_SESSION,
                    "session_id": session_id,
                    "retryable": true
                }
            }));
        }
        if phase == "rendering" {
            let rendering = activity
                .active
                .values()
                .filter(|call| call.phase == "rendering")
                .count();
            if rendering >= MAX_CONCURRENT_RENDERING_CALLS {
                return Err(json!({
                    "ok": false,
                    "code": hifishifter_mcp::McpErrorCode::McpBusy.as_str(),
                    "message": "Another MCP render/export is already running; wait for it to finish",
                    "details": {
                        "reason": "render_concurrency_limit",
                        "limit": MAX_CONCURRENT_RENDERING_CALLS,
                        "retryable": true
                    }
                }));
            }
        }
        let id = self.next_call_id.fetch_add(1, Ordering::Relaxed) + 1;
        activity.active.insert(
            id,
            ActiveCall {
                session_id: session_id.to_owned(),
                tool: tool.to_owned(),
                phase: phase.to_owned(),
                label,
                started: Instant::now(),
                cancel,
            },
        );
        Ok(id)
    }

    pub(crate) fn finish_call(
        &self,
        call_id: u64,
        ok: bool,
        code: Option<String>,
        duration_ms: Option<u64>,
        revision: Option<String>,
        output_paths: Vec<String>,
    ) -> Option<Value> {
        let mut activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        let active = activity.active.remove(&call_id)?;
        let duration_ms =
            duration_ms.unwrap_or_else(|| active.started.elapsed().as_millis() as u64);
        let record = json!({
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
        // Persist every tool call (reads, writes, failures and permission
        // denials) with session/tool/result metadata. The in-memory ring above
        // feeds the UI; this rotating JSONL is the durable audit trail.
        self.append_call_audit_file(&record);
        Some(record)
    }

    /// Append one activity/audit record to the rotating `calls.jsonl` file.
    /// Never includes tool arguments, notebook text, audio or tokens.
    fn append_call_audit_file(&self, record: &Value) {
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

    pub(crate) fn cancel_active_calls(&self) {
        let activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        for call in activity.active.values() {
            call.cancel.store(true, Ordering::SeqCst);
        }
    }

    fn activity_fields(&self) -> (usize, String, Value) {
        let activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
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
        let last = activity.last.clone().unwrap_or(Value::Null);
        (active_calls, phase.to_owned(), last)
    }

    pub(crate) fn activity_snapshot(&self) -> Value {
        let (active_calls, phase, last) = self.activity_fields();
        let mode = if self.permissions_snapshot().edit_project {
            "edit"
        } else {
            "read_only"
        };
        json!({
            "mode": mode,
            "connected_sessions": self.connected_sessions(),
            "active_calls": active_calls,
            "phase": phase,
            "last": last,
        })
    }

    pub(crate) fn recent_operations(&self) -> Vec<Value> {
        let activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        activity.recent.iter().take(10).cloned().collect()
    }

    pub(super) fn record_audit(&self, entry: AuditEntry) {
        {
            let mut audit = self.audit.lock().unwrap_or_else(|e| e.into_inner());
            audit.push_back(entry.clone());
            while audit.len() > AUDIT_RECENT_LIMIT {
                audit.pop_front();
            }
        }
        self.append_audit_file(&entry);
    }

    fn append_audit_file(&self, entry: &AuditEntry) {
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

    pub(crate) fn stop(&self) {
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

    fn stop_if_generation(&self, generation: u64) -> bool {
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

    pub(crate) fn status(&self) -> Value {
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
                "auth_required": token_enabled,
                "token_enabled": token_enabled,
                "start_on_launch": start_on_launch,
                "preferred_port": preferred_port,
                "permissions": permissions,
                "activity": activity,
                "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
            }),
            Some(r) => {
                let mut server_config = json!({ "url": r.endpoint });
                if r.auth_required {
                    server_config["headers"] = json!({
                        "Authorization": format!("Bearer {}", r.auth_token)
                    });
                }
                let executable = std::env::current_exe()
                    .map(|path| path.to_string_lossy().to_string())
                    .unwrap_or_else(|_| "HiFiShifter".to_string());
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
                    "client_config": {
                        "mcpServers": {
                            "HiFiShifter": server_config
                        }
                    },
                    "client_config_stdio": {
                        "mcpServers": {
                            "HiFiShifter": {
                                "command": executable,
                                "args": ["--mcp-stdio"]
                            }
                        }
                    }
                })
            }
        }
    }
}

fn emit_status(app: &tauri::AppHandle, control: &McpControl) {
    let _ = app.emit("mcp_status_changed", control.status());
}

fn settings_from_control(control: &McpControl) -> crate::config::McpSettings {
    let permissions = control.permissions_snapshot();
    crate::config::McpSettings {
        token_enabled: control.token_enabled(),
        start_on_launch: control.start_on_launch(),
        preferred_port: control.preferred_port(),
        permissions: crate::config::McpPermissionSettings {
            edit_project: permissions.edit_project,
            control_ui: permissions.control_ui,
            allow_overwrite: permissions.allow_overwrite,
            file_roots: permissions
                .file_roots
                .iter()
                .map(|root| path_safety::path_string(root))
                .collect(),
        },
    }
}

fn write_mcp_settings(dir: &std::path::Path, mcp: &crate::config::McpSettings) {
    hifishifter_kernel::config::update_ui_settings_with(dir, |mut ui| {
        ui.mcp = mcp.clone();
        ui
    });
}

fn persist_control_settings(app: &tauri::AppHandle, control: &McpControl) {
    let state = app.state::<crate::state::AppState>();
    let Some(dir) = state.config_dir.get() else {
        log::warn!(
            "MCP preferences changed but the config directory is unavailable; they will not persist"
        );
        return;
    };
    write_mcp_settings(dir, &settings_from_control(control));
}

/// Load MCP preferences from app_config.json at startup.
///
/// Missing/deleted authorized roots are dropped from the live snapshot instead
/// of failing the whole startup; they stay in the config for the user to see
/// and remove when the drive is reconnected.
pub(crate) fn initialize_from_preferences(app: &tauri::AppHandle) {
    let state = app.state::<crate::state::AppState>();
    let Some(dir) = state.config_dir.get() else {
        return;
    };
    let settings = hifishifter_kernel::config::load_ui_settings(dir).mcp;
    let control = app.state::<McpControl>();
    control.set_token_enabled(settings.token_enabled);
    control.set_start_on_launch(settings.start_on_launch);
    control.set_preferred_port(settings.preferred_port);
    let mut roots = Vec::new();
    for raw in &settings.permissions.file_roots {
        match path_safety::canonical_candidate(raw) {
            Ok(root) if root.is_dir() => {
                if !roots.contains(&root) {
                    roots.push(root);
                }
            }
            Ok(_) => log::warn!("MCP allowed folder does not exist, ignoring at startup: {raw}"),
            Err(failure) => log::warn!(
                "MCP allowed folder is no longer valid, ignoring at startup: {raw} ({})",
                failure.value()
            ),
        }
    }
    control.set_permissions(McpPermissions {
        edit_project: settings.permissions.edit_project,
        control_ui: settings.permissions.control_ui,
        allow_overwrite: settings.permissions.allow_overwrite,
        file_roots: roots,
    });
}

pub(crate) fn set_enabled(app: &tauri::AppHandle, enabled: bool) -> Value {
    // Prefer the user's configured port (default 39393) so a client's saved URL
    // survives a normal restart. `set_enabled_with_port` falls back to an
    // ephemeral loopback port when the preferred port is occupied.
    let port = app.state::<McpControl>().preferred_port();
    set_enabled_with_port(app, enabled, port)
}

pub(crate) fn set_enabled_with_port(
    app: &tauri::AppHandle,
    enabled: bool,
    requested_port: Option<u16>,
) -> Value {
    let control = app.state::<McpControl>();
    if !enabled {
        control.stop();
        emit_status(app, &control);
        return control.status();
    }
    let mut guard = control.running.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_some() {
        drop(guard);
        return control.status();
    }
    let (listener, address) = match hifishifter_mcp::server::bind_local(requested_port.unwrap_or(0))
    {
        Ok(value) => value,
        Err(first_error) if requested_port.unwrap_or(0) != 0 => {
            match hifishifter_mcp::server::bind_local(0) {
                Ok(value) => value,
                Err(_) => {
                    return json!({
                        "ok": false,
                        "code": "MCP_BIND_FAILED",
                        "message": format!(
                            "Cannot bind 127.0.0.1:{}: {first_error}; automatic port selection also failed",
                            requested_port.unwrap_or(0)
                        )
                    });
                }
            }
        }
        Err(error) => {
            return json!({
                "ok": false,
                "code": "MCP_BIND_FAILED",
                "message": format!("Cannot bind 127.0.0.1:{}: {error}", requested_port.unwrap_or(0))
            });
        }
    };
    let actual_port = address.port();
    let endpoint = format!("http://{address}/mcp");
    let auth_required = control.token_enabled();
    let auth = if auth_required {
        ServerAuth::generate()
    } else {
        ServerAuth::disabled()
    };
    let auth_token = auth.token().to_owned();
    let cancel = CancellationToken::new();
    let generation = control.next_generation.fetch_add(1, Ordering::Relaxed) + 1;
    *guard = Some(Running {
        endpoint,
        port: actual_port,
        cancel: cancel.clone(),
        auth_token: auth_token.clone(),
        auth_required,
        generation,
    });
    drop(guard);
    if let Err(error) = sync_discovery_record(&app.state::<crate::state::AppState>(), &control) {
        log::warn!("MCP discovery lease write failed: {error}");
    }
    let handle = app.clone();
    let server_cancel = cancel.clone();
    tauri::async_runtime::spawn(async move {
        let backend = Arc::new(AppBackend(handle.clone()));
        if let Err(error) =
            hifishifter_mcp::server::serve(listener, backend, auth, server_cancel).await
        {
            log::error!("MCP server stopped: {error}");
            let control = handle.state::<McpControl>();
            if control.stop_if_generation(generation) {
                emit_status(&handle, &control);
                let _ = handle.emit(
                    "mcp_status_changed",
                    json!({ "enabled": false, "code": "MCP_SERVER_FAILED", "message": error }),
                );
            }
        }
    });
    let heartbeat_handle = app.clone();
    let heartbeat_cancel = cancel.child_token();
    tauri::async_runtime::spawn(async move {
        let mut ticker = tokio::time::interval(DISCOVERY_HEARTBEAT);
        loop {
            tokio::select! {
                _ = heartbeat_cancel.cancelled() => break,
                _ = ticker.tick() => {
                    let control = heartbeat_handle.state::<McpControl>();
                    if let Err(error) = sync_discovery_record(&heartbeat_handle.state::<crate::state::AppState>(), &control) {
                        log::warn!("MCP discovery heartbeat failed: {error}");
                    }
                }
            }
        }
    });
    emit_status(app, &control);
    control.status()
}

/// Parse `--enable-mcp` and `--mcp-port=<u16|auto>` startup CLI flags.
pub(crate) fn maybe_start_from_args<I, S>(app: &tauri::AppHandle, args: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let control = app.state::<McpControl>();
    let mut enable = false;
    let mut port: Option<u16> = control.preferred_port();
    for raw in args {
        let s = raw.as_ref().trim();
        if s == "--enable-mcp" {
            enable = true;
        } else if let Some(val) = s.strip_prefix("--mcp-port=") {
            enable = true;
            if val.eq_ignore_ascii_case("auto") || val == "0" {
                port = None;
            } else if let Ok(parsed) = val.parse::<u16>() {
                port = Some(parsed);
            }
        }
    }
    let start_on_launch = control.start_on_launch();
    if enable || start_on_launch {
        let status = set_enabled_with_port(app, true, port);
        if status.get("ok").and_then(Value::as_bool) == Some(true) {
            log::info!(
                "MCP enabled at startup ({}) at {}",
                if enable { "CLI" } else { "preference" },
                status["endpoint"].as_str().unwrap_or_default()
            );
        } else {
            log::warn!("MCP startup failed: {status}");
        }
    }
}

fn result_output_paths(value: &Value) -> Vec<String> {
    let mut paths = Vec::new();
    for key in [
        "output_wav_path",
        "output_path",
        "path",
        "manifest_path",
        "reel_path",
    ] {
        if let Some(path) = value.get(key).and_then(Value::as_str) {
            if !path.is_empty() && !paths.iter().any(|existing| existing == path) {
                paths.push(path.to_owned());
            }
        }
    }
    if let Some(path) = value.pointer("/project_copy/path").and_then(Value::as_str) {
        paths.push(path.to_owned());
    }
    paths
}

struct AppBackend(tauri::AppHandle);
impl EditorBackend for AppBackend {
    fn execute(
        &self,
        request: EditorRequest,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Value> + Send>> {
        self.execute_for_session(DEFAULT_SESSION_ID, CancellationToken::new(), request)
    }

    fn execute_for_session(
        &self,
        session_id: &str,
        cancel: CancellationToken,
        request: EditorRequest,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Value> + Send>> {
        let app = self.0.clone();
        let session_id = session_id.to_owned();
        Box::pin(async move {
            let tool = request.tool_name().to_owned();
            let phase = request.activity_phase().to_owned();
            let label = request.label().map(str::to_owned);
            let control = app.state::<McpControl>();
            let cancel_flag = Arc::new(AtomicBool::new(cancel.is_cancelled()));
            let flag_for_watch = cancel_flag.clone();
            let watch_cancel = cancel.clone();
            let watcher = tauri::async_runtime::spawn(async move {
                watch_cancel.cancelled().await;
                flag_for_watch.store(true, Ordering::SeqCst);
            });
            let call_id = match control.try_begin_call(
                &session_id,
                &tool,
                &phase,
                label.clone(),
                cancel_flag.clone(),
            ) {
                Ok(call_id) => call_id,
                Err(error) => {
                    watcher.abort();
                    return error;
                }
            };
            let _ = app.emit("mcp_activity_changed", control.activity_snapshot());

            let is_wait = matches!(request, EditorRequest::Wait(_));
            let app_for_task = app.clone();
            let session_for_task = session_id.clone();
            let flag_for_task = cancel_flag.clone();
            let joined = if is_wait {
                // hfs_wait_ready awaits a Tokio timer; never park a blocking worker.
                tauri::async_runtime::spawn(async move {
                    editor::execute_session_async(
                        &app_for_task,
                        &session_for_task,
                        flag_for_task,
                        request,
                    )
                    .await
                })
                .await
            } else {
                tauri::async_runtime::spawn_blocking(move || {
                    editor::execute_session(
                        &app_for_task,
                        &session_for_task,
                        flag_for_task,
                        request,
                    )
                })
                .await
            };
            watcher.abort();

            let outcome = match joined {
                Ok(value) => value,
                Err(error) => json!({
                    "ok": false,
                    "code": hifishifter_mcp::McpErrorCode::EditorTaskFailed.as_str(),
                    "message": error.to_string()
                }),
            };
            let ok = outcome.get("ok").and_then(Value::as_bool) != Some(false);
            let code = outcome
                .get("code")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let revision = outcome
                .get("revision")
                .or_else(|| outcome.get("snapshot_revision"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            let duration_ms = outcome.get("duration_ms").and_then(Value::as_u64);
            let output_paths = result_output_paths(&outcome);
            let record = control.finish_call(
                call_id,
                ok,
                code.clone(),
                duration_ms,
                revision,
                output_paths,
            );
            let _ = app.emit("mcp_activity_changed", control.activity_snapshot());
            if !ok {
                log::warn!(
                    "MCP tool {} failed: {}",
                    tool,
                    code.as_deref().unwrap_or("UNKNOWN")
                );
            }
            if tool == "hfs_edit"
                && ok
                && outcome.get("committed").and_then(Value::as_bool) == Some(true)
            {
                let _ = app.emit(
                    "mcp_agent_edit_applied",
                    json!({
                        "label": label,
                        "revision": record.as_ref().and_then(|r| r.get("revision")).cloned().unwrap_or(Value::Null),
                        "session_id": session_id,
                    }),
                );
            }
            outcome
        })
    }

    fn session_opened(&self, session_id: &str) {
        self.0.state::<McpControl>().session_opened(session_id);
        let _ = self.0.emit(
            "mcp_activity_changed",
            self.0.state::<McpControl>().activity_snapshot(),
        );
    }

    fn session_closed(&self, session_id: &str) {
        self.0.state::<McpControl>().session_closed(session_id);
        let _ = self.0.emit(
            "mcp_activity_changed",
            self.0.state::<McpControl>().activity_snapshot(),
        );
    }
}

pub(crate) fn update_permissions(
    app: &tauri::AppHandle,
    edit_project: bool,
    control_ui: bool,
    allow_overwrite: bool,
    file_roots: Vec<String>,
) -> Value {
    let control = app.state::<McpControl>();
    let mut roots = Vec::new();
    for raw in file_roots {
        // This command is only callable from the App settings dialog: picking a
        // folder is the user's authorization act, so it must not require the
        // folder to already be inside an authorized root.
        match path_safety::authorize_user_directory(&raw) {
            Ok(root) => {
                if !roots.contains(&root) {
                    roots.push(root);
                }
            }
            Err(failure) => return failure.value(),
        }
    }
    control.set_permissions(McpPermissions {
        edit_project,
        control_ui,
        allow_overwrite,
        file_roots: roots,
    });
    persist_control_settings(app, &control);
    emit_status(app, &control);
    control.status()
}

/// Persist the two non-permission MCP preferences. When the token requirement
/// changes while the server is running, restart it on the same port so the
/// change takes effect immediately. The UI tells the user to re-copy config.
pub(crate) fn update_preferences(
    app: &tauri::AppHandle,
    token_enabled: bool,
    start_on_launch: bool,
    preferred_port: Option<u16>,
) -> Value {
    let control = app.state::<McpControl>();
    let previous_token_enabled = control.token_enabled();
    let previous_port = control.preferred_port();
    control.set_token_enabled(token_enabled);
    control.set_start_on_launch(start_on_launch);
    control.set_preferred_port(preferred_port);
    persist_control_settings(app, &control);
    if previous_token_enabled != token_enabled || previous_port != preferred_port {
        let running_port = {
            let guard = control.running.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|running| running.port)
        };
        if running_port.is_some() {
            control.stop();
            let next = set_enabled_with_port(app, true, preferred_port);
            if next.get("ok").and_then(Value::as_bool) != Some(true) {
                log::warn!("MCP restart after preference change failed: {next}");
            }
            return next;
        }
    }
    emit_status(app, &control);
    control.status()
}

/// Real MCP initialize handshake for the dialog's "Test connection" button.
/// This validates HTTP routing, Host policy, optional bearer auth and the MCP
/// protocol response instead of merely opening a TCP socket.
pub(crate) fn test_connection(app: &tauri::AppHandle) -> Value {
    let control = app.state::<McpControl>();
    let (port, token) = {
        let guard = control.running.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(running) => (
                running.port,
                running.auth_required.then(|| running.auth_token.clone()),
            ),
            None => {
                return json!({
                    "ok": false,
                    "code": "MCP_DISABLED",
                    "message": "MCP is not enabled"
                })
            }
        }
    };
    hifishifter_mcp::server::probe_local_initialize(
        port,
        token.as_deref(),
        Duration::from_millis(1500),
    )
}

/// Paths for the embedded guide and docs so the dialog can open them locally.
pub(crate) fn guide_info(app: &tauri::AppHandle) -> Value {
    let paths = app_guide_paths(app);
    json!({
        "ok": true,
        "source": paths.source.as_str(),
        "resource_dir": paths.resource_dir.as_ref().map(|p| path_safety::path_string(p)),
        "guide_root": paths.guide_root.as_ref().map(|p| path_safety::path_string(p)),
        "doc_path": paths.doc_path.as_ref().map(|p| path_safety::path_string(p)),
        "api_reference_path": paths.api_reference_path.as_ref().map(|p| path_safety::path_string(p)),
        "guide_version": hifishifter_mcp::guide::GUIDE_VERSION,
    })
}

pub(crate) fn refresh_view(app: &tauri::AppHandle) -> Value {
    editor::view_snapshot(app)
}

pub(crate) fn acknowledge_view(app: &tauri::AppHandle, revision: String) -> Value {
    if revision.len() > 256 {
        return json!({ "ok": false });
    }
    *app.state::<McpControl>()
        .view_revision
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(revision);
    json!({ "ok": true })
}

pub(crate) fn revision_for_history(
    state: &crate::state::AppState,
    tl: &crate::state::TimelineState,
    instance: &str,
) -> String {
    editor::revision_for_history(state, tl, instance)
}

pub(crate) fn request_view(app: &tauri::AppHandle, request: hifishifter_mcp::ViewRequest) -> Value {
    let control = app.state::<McpControl>();
    let id = uuid::Uuid::new_v4().to_string();
    let (send, receive) = std::sync::mpsc::channel();
    {
        let mut pending = control
            .view_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if pending.len() >= 8 {
            return json!({ "ok": false, "code": "VIEW_BUSY" });
        }
        pending.insert(id.clone(), send);
    }
    if app
        .emit(
            "mcp_view_request",
            json!({ "request_id": id, "request": request }),
        )
        .is_err()
    {
        control
            .view_requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id);
        return json!({ "ok": false, "code": "VIEW_UNAVAILABLE" });
    }
    let result = receive
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap_or_else(|_| {
            json!({
                "ok": false,
                "code": "VIEW_UNAVAILABLE",
                "message": "The App editor did not acknowledge this request"
            })
        });
    control
        .view_requests
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&id);
    result
}

pub(crate) fn reply_view(app: &tauri::AppHandle, request_id: String, result: Value) -> Value {
    let pending = app
        .state::<McpControl>()
        .view_requests
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&request_id);
    json!({ "ok": pending.is_some_and(|send| send.send(result).is_ok()) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_status_reports_token_off_and_manual_start() {
        let status = McpControl::default().status();
        assert_eq!(status["token_enabled"], false);
        assert_eq!(status["auth_required"], false);
        assert_eq!(status["start_on_launch"], false);
    }

    #[test]
    fn mcp_preferences_round_trip_through_app_config() {
        let dir = tempfile::tempdir().unwrap();
        let settings = crate::config::McpSettings {
            token_enabled: true,
            start_on_launch: true,
            preferred_port: Some(40123),
            permissions: crate::config::McpPermissionSettings {
                edit_project: true,
                control_ui: false,
                allow_overwrite: true,
                file_roots: vec!["C:\\audio".to_string()],
            },
        };
        write_mcp_settings(dir.path(), &settings);
        let loaded = hifishifter_kernel::config::load_ui_settings(dir.path()).mcp;
        assert_eq!(loaded, settings);
    }

    #[test]
    fn user_selected_folder_can_be_added_outside_existing_roots() {
        let dir = tempfile::tempdir().unwrap();
        let child = dir.path().join("new-authorized-root");
        let resolved = path_safety::authorize_user_directory(child.to_str().unwrap()).unwrap();
        assert!(resolved.is_dir());
        assert_eq!(resolved, std::fs::canonicalize(&child).unwrap());
    }

    #[test]
    fn finish_call_persists_a_rotating_call_audit_line() {
        let control = McpControl::default();
        let call_id = control
            .try_begin_call(
                "audit-test-session",
                "hfs_test_audit",
                "connected",
                Some("audit label".into()),
                Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
        let record = control
            .finish_call(
                call_id,
                false,
                Some("MCP_READ_ONLY".into()),
                Some(7),
                None,
                Vec::new(),
            )
            .unwrap();
        assert_eq!(record["tool"], "hfs_test_audit");
        assert_eq!(record["code"], "MCP_READ_ONLY");
        assert_eq!(record["ok"], false);
        assert_eq!(record["duration_ms"], 7);
        assert!(control
            .recent_operations()
            .iter()
            .any(|entry| entry["tool"] == "hfs_test_audit"));

        let path = hifishifter_kernel::app_paths::local_data_dir()
            .unwrap()
            .join("mcp")
            .join("calls.jsonl");
        let contents = std::fs::read_to_string(&path).unwrap();
        let found = contents
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .any(|entry| {
                entry["tool"] == "hfs_test_audit"
                    && entry["session_id"] == "audit-test-session"
                    && entry["code"] == "MCP_READ_ONLY"
                    && entry["duration_ms"] == 7
            });
        assert!(found, "durable call audit must record failures and denials");
    }

    fn write_doc(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, b"doc").unwrap();
    }

    fn make_guide_tree(root: &Path) {
        write_doc(&root.join("docs").join("mcp.md"));
        write_doc(&root.join("docs").join("mcp-api-reference.md"));
        write_doc(&root.join("skills").join("hfs-use").join("SKILL.md"));
    }

    #[test]
    fn guide_paths_prefer_the_resource_bundle_over_a_checkout() {
        let dir = tempfile::tempdir().unwrap();
        let resource = dir.path().join("resources");
        let repo = dir.path().join("repo");
        make_guide_tree(&resource);
        make_guide_tree(&repo);
        let paths = resolve_guide_paths(Some(&resource), Some(&repo), true);
        let expected_doc = resource.join("docs").join("mcp.md");
        let expected_guide = resource.join("skills").join("hfs-use");
        assert_eq!(paths.source, GuideSource::Resource);
        assert_eq!(paths.doc_path.as_deref(), Some(expected_doc.as_path()));
        assert_eq!(paths.guide_root.as_deref(), Some(expected_guide.as_path()));
        assert_eq!(paths.resource_dir.as_deref(), Some(resource.as_path()));
    }

    #[test]
    fn guide_paths_do_not_fall_back_to_the_repo_without_opt_in() {
        let dir = tempfile::tempdir().unwrap();
        let resource = dir.path().join("empty-resources");
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(&resource).unwrap();
        make_guide_tree(&repo);
        let blocked = resolve_guide_paths(Some(&resource), Some(&repo), false);
        assert_eq!(blocked.source, GuideSource::Missing);
        assert!(blocked.doc_path.is_none());
        assert!(blocked.guide_root.is_none());
        assert_eq!(blocked.resource_dir.as_deref(), Some(resource.as_path()));

        let allowed = resolve_guide_paths(Some(&resource), Some(&repo), true);
        let expected_doc = repo.join("docs").join("mcp.md");
        assert_eq!(allowed.source, GuideSource::Repo);
        assert_eq!(allowed.doc_path.as_deref(), Some(expected_doc.as_path()));
    }

    #[test]
    fn guide_paths_report_missing_when_no_bundle_exists() {
        let paths = resolve_guide_paths(None, None, false);
        assert_eq!(paths.source, GuideSource::Missing);
        assert!(paths.resource_dir.is_none());
        assert!(paths.doc_path.is_none());
        assert!(paths.api_reference_path.is_none());
        assert!(paths.guide_root.is_none());
    }

    #[test]
    fn repo_docs_fallback_requires_debug_or_explicit_opt_in() {
        assert!(repo_docs_fallback_allowed_with(true, None));
        assert!(!repo_docs_fallback_allowed_with(false, None));
        assert!(repo_docs_fallback_allowed_with(false, Some("1")));
        assert!(!repo_docs_fallback_allowed_with(false, Some("0")));
    }
}
