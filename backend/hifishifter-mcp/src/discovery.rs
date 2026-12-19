//! Local MCP instance discovery registry.
//!
//! Multiple HiFiShifter windows may run concurrently on one machine. Each active
//! MCP server writes an atomic `<registry_dir>/<instance_id>.json` lease so local
//! agents and the `--mcp-stdio` bridge can discover open projects without port
//! guessing or clobbering `LOCAL_PORT` silently.
//!
//! The lease lives in the per-user application data directory and carries the
//! current server's bearer token. That is safe only because the file itself is
//! protected: Unix 0600/0700, Windows under the per-user LocalAppData tree. The
//! token is never embedded in the endpoint URL or returned by `hfs_get_context`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// A stale lease older than this is ignored even if its PID is still alive
/// (for example after a suspended process or a missed heartbeat).
pub const LEASE_STALE_AFTER_MS: u64 = 60_000;

/// Which kind of MCP server wrote this discovery lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "kebab-case")]
pub enum InstanceKind {
    /// The standalone HiFiShifter desktop App.
    #[default]
    App,
    /// One in-process MCP Hub for a DAW host process (serves HiFiShifter
    /// documents; never a .hshp project).
    PluginHost,
}

impl InstanceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::App => "app",
            Self::PluginHost => "plugin-host",
        }
    }
}

/// One HiFiShifter document target advertised by a plug-in host Hub.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InstanceDocument {
    pub target_id: String,
    pub name: String,
    /// "ara-document" or "capture".
    #[serde(default)]
    pub kind: String,
    /// "native" | "ara_only" | "capture" (host capability class).
    #[serde(default)]
    pub host_kind: String,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub view_attached: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InstanceRecord {
    pub instance_id: String,
    pub pid: u32,
    pub endpoint: String,
    pub port: u16,
    pub project_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_path: Option<String>,
    pub updated_at_unix_ms: u64,
    /// Bearer token for this server session family. Stored only in the protected
    /// per-user discovery record; never logged or included in MCP tool results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_token: Option<String>,
    /// Stable protocol handshake identifier so a client can reject a same-port
    /// process that is not a HiFiShifter MCP server.
    #[serde(default = "default_handshake")]
    pub handshake: String,
    #[serde(default)]
    pub lease_ttl_ms: u64,
    /// App or plug-in host. Missing in older App leases, which read as "app".
    #[serde(default)]
    pub kind: InstanceKind,
    /// Live document targets of a plug-in host Hub (empty for App records).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub documents: Vec<InstanceDocument>,
    /// Human-readable DAW host description for plug-in host records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    /// Absolute path of the standalone HiFiShifter executable (App leases only).
    /// Retained for compatibility with older leases; the plug-in now ships and
    /// resolves its own `hfs-mcp-bridge` instead of depending on this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_executable: Option<String>,
}

fn default_handshake() -> String {
    "hifishifter-mcp-v1".to_owned()
}

impl InstanceRecord {
    pub fn is_fresh(&self, now_ms: u64) -> bool {
        let ttl = if self.lease_ttl_ms == 0 {
            LEASE_STALE_AFTER_MS
        } else {
            self.lease_ttl_ms
        };
        now_ms.saturating_sub(self.updated_at_unix_ms) <= ttl
    }

    pub fn is_plugin_host(&self) -> bool {
        self.kind == InstanceKind::PluginHost
    }

    pub fn is_app(&self) -> bool {
        self.kind == InstanceKind::App
    }
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn record_path(registry_dir: &Path, instance_id: &str) -> PathBuf {
    let safe: String = instance_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    registry_dir.join(format!("{safe}.json"))
}

fn set_private_file_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

fn prepare_private_dir(registry_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(registry_dir).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(registry_dir, std::fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

pub fn write_instance_record(
    registry_dir: &Path,
    record: &InstanceRecord,
) -> Result<PathBuf, String> {
    prepare_private_dir(registry_dir)?;
    let target = record_path(registry_dir, &record.instance_id);
    let tmp = registry_dir.join(format!(".{}.{}.tmp", record.instance_id, record.pid));
    let bytes = serde_json::to_vec_pretty(record).map_err(|e| e.to_string())?;
    {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp)
            .map_err(|e| e.to_string())?;
        set_private_file_permissions(&tmp);
        file.write_all(&bytes).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
    }
    if target.exists() {
        let _ = std::fs::remove_file(&target);
    }
    std::fs::rename(&tmp, &target).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        e.to_string()
    })?;
    set_private_file_permissions(&target);
    Ok(target)
}

pub fn remove_instance_record(registry_dir: &Path, instance_id: &str) {
    let _ = std::fs::remove_file(record_path(registry_dir, instance_id));
}

#[cfg(unix)]
fn pid_is_alive(pid: u32) -> bool {
    if pid == 0 || pid > i32::MAX as u32 {
        return false;
    }
    // SAFETY: kill(pid, 0) only checks ability to signal; it never delivers a signal.
    let rc = unsafe { libc::kill(pid as i32, 0) };
    rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(windows)]
fn pid_is_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    if pid == 0 {
        return false;
    }
    // SAFETY: OpenProcess returns a handle we close immediately after reading the
    // exit code; no pointers outlive this block.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return false;
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(handle, &mut code) != 0;
        CloseHandle(handle);
        ok && code == STILL_ACTIVE as u32
    }
}

#[cfg(not(any(unix, windows)))]
fn pid_is_alive(pid: u32) -> bool {
    pid != 0
}

pub fn list_instance_records(registry_dir: &Path) -> Vec<InstanceRecord> {
    let Ok(entries) = std::fs::read_dir(registry_dir) else {
        return Vec::new();
    };
    let now = now_unix_ms();
    let mut records = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        if let Ok(bytes) = std::fs::read(&path) {
            if let Ok(rec) = serde_json::from_slice::<InstanceRecord>(&bytes) {
                if record_is_live(&rec, now) {
                    records.push(rec);
                } else {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
    }
    records.sort_by_key(|record| std::cmp::Reverse(record.updated_at_unix_ms));
    records
}

/// True when a discovery record is fresh and its owning process still exists.
///
/// A clean shutdown removes the lease; a crash leaves the record behind, so
/// the PID check and the lease TTL are both part of deciding that the server
/// is really gone.
pub fn record_is_live(record: &InstanceRecord, now_ms: u64) -> bool {
    record.is_fresh(now_ms) && pid_is_alive(record.pid)
}

/// Whether some live discovery lease advertises `endpoint` and, when given, a
/// document target `target_id`.
///
/// This is the stdio bridge's read-only server-liveness probe. Unlike
/// [`list_instance_records`] it never prunes or rewrites lease files. The
/// bridge resolves its endpoint from one of these leases, so the same lease
/// is also the natural lifetime record of the server it proxies: the App
/// removes its lease on stop, the plug-in Hub removes its lease on disable and
/// rewrites `documents[]` when a target closes.
pub fn live_lease_advertises(registry_dir: &Path, endpoint: &str, target_id: Option<&str>) -> bool {
    let now = now_unix_ms();
    let Ok(entries) = std::fs::read_dir(registry_dir) else {
        return false;
    };
    for entry in entries.flatten() {
        if entry.path().extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = std::fs::read(entry.path()) else {
            continue;
        };
        let Ok(record) = serde_json::from_slice::<InstanceRecord>(&bytes) else {
            continue;
        };
        if record.endpoint != endpoint || !record_is_live(&record, now) {
            continue;
        }
        if let Some(target_id) = target_id {
            if !record
                .documents
                .iter()
                .any(|document| document.target_id == target_id)
            {
                continue;
            }
        }
        return true;
    }
    false
}

fn comparable_project_path(value: &str) -> String {
    let path = Path::new(value);
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let text = resolved.to_string_lossy().to_string();
    #[cfg(windows)]
    {
        text.to_ascii_lowercase()
    }
    #[cfg(not(windows))]
    {
        text
    }
}

fn project_matches(record: &InstanceRecord, filter: &str) -> bool {
    if let Some(path) = record.project_path.as_deref() {
        if comparable_project_path(path) == comparable_project_path(filter) {
            return true;
        }
        // The user may pass a project name instead of a path. Only match names
        // exactly; path comparisons above are canonical/case-normalized.
        if record.project_name == filter {
            return true;
        }
        false
    } else {
        record.project_name == filter
    }
}

/// A safely resolved loopback endpoint plus its bearer token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEndpoint {
    pub endpoint: String,
    pub auth_token: Option<String>,
    pub instance_id: Option<String>,
    /// Target a newly initialized MCP session should bind to (explicit
    /// `--mcp-target` or the sole `--mcp-plugin` target).
    pub target_id: Option<String>,
    /// True when the endpoint was chosen by the "follow the unique plug-in
    /// target" selector (`--mcp-plugin` without `--mcp-target`). Only that
    /// selector may re-resolve the endpoint after a host restart.
    pub follow_plugin_target: bool,
}

/// Validate that an explicit endpoint is plain HTTP on loopback and points at
/// `/mcp`. Credentials in the URL are rejected: tokens must be passed as a
/// bearer header or read from a protected discovery record.
pub fn validate_endpoint_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let uri = axum::http::Uri::try_from(trimmed).map_err(|e| format!("invalid endpoint: {e}"))?;
    if uri.scheme_str() != Some("http") {
        return Err("MCP endpoints must use plain http on loopback".into());
    }
    let authority = uri
        .authority()
        .ok_or_else(|| "endpoint missing host:port authority".to_string())?;
    if authority.as_str().contains('@') {
        return Err("credentials in MCP endpoint URLs are not allowed; use a bearer header".into());
    }
    let host = authority.host();
    let loopback = host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]";
    if !loopback {
        return Err("MCP endpoints must target loopback (127.0.0.1, ::1 or localhost)".into());
    }
    if uri.path() != "/mcp" {
        return Err("MCP endpoint path must be /mcp".into());
    }
    if uri.query().is_some() {
        return Err("MCP endpoint URLs must not carry query parameters or tokens".into());
    }
    Ok(format!("http://{authority}/mcp"))
}

/// Resolve an endpoint and optional token from an explicit URL, a project-scoped
/// lease, or (only with no project filter) the canonical loopback default.
///
/// A missing `--mcp-project` match is an error and never falls back to another
/// instance: editing a different project is worse than a clear failure.
pub fn resolve_instance(
    registry_dir: Option<&Path>,
    explicit_url: Option<&str>,
    explicit_token: Option<&str>,
    project_filter: Option<&str>,
) -> Result<ResolvedEndpoint, String> {
    if let Some(url) = explicit_url.filter(|url| !url.trim().is_empty()) {
        return Ok(ResolvedEndpoint {
            endpoint: validate_endpoint_url(url)?,
            auth_token: explicit_token.map(str::to_owned),
            instance_id: None,
            target_id: None,
            follow_plugin_target: false,
        });
    }
    if let Some(dir) = registry_dir {
        let records = list_instance_records(dir);
        // The App resolver must never pick a plug-in host Hub by recency or by
        // a project-name coincidence: plug-in targets are addressed explicitly
        // with resolve_instance_for_target (--mcp-target).
        let plugin_targets: Vec<String> = records
            .iter()
            .filter(|record| record.is_plugin_host())
            .flat_map(|record| record.documents.iter().map(|doc| doc.target_id.clone()))
            .collect();
        let app_records: Vec<InstanceRecord> =
            records.into_iter().filter(InstanceRecord::is_app).collect();
        if let Some(target_project) = project_filter {
            if let Some(hit) = app_records
                .iter()
                .find(|r| project_matches(r, target_project))
            {
                return Ok(ResolvedEndpoint {
                    endpoint: hit.endpoint.clone(),
                    auth_token: hit.auth_token.clone(),
                    instance_id: Some(hit.instance_id.clone()),
                    target_id: None,
                    follow_plugin_target: false,
                });
            }
            let plugin_hint = if plugin_targets.is_empty() {
                String::new()
            } else {
                format!(
                    "; plug-in document targets are available with --mcp-target=<target_id>: {}",
                    plugin_targets.join(", ")
                )
            };
            return Err(format!(
                "no live HiFiShifter MCP instance matches project '{target_project}' (no fallback to another project){plugin_hint}"
            ));
        }
        if let Some(newest) = app_records.first() {
            return Ok(ResolvedEndpoint {
                endpoint: newest.endpoint.clone(),
                auth_token: newest.auth_token.clone(),
                instance_id: Some(newest.instance_id.clone()),
                target_id: None,
                follow_plugin_target: false,
            });
        }
        if !plugin_targets.is_empty() {
            return Err(format!(
                "only plug-in host MCP servers are running; pass --mcp-target=<target_id> to choose one document (never guessing by recency). Available target_ids: {}",
                plugin_targets.join(", ")
            ));
        }
    }
    if project_filter.is_some() {
        return Err("no live HiFiShifter MCP instance matches the requested project".into());
    }
    Ok(ResolvedEndpoint {
        endpoint: format!("http://127.0.0.1:{}/mcp", crate::server::LOCAL_PORT),
        auth_token: None,
        instance_id: None,
        target_id: None,
        follow_plugin_target: false,
    })
}

/// Resolve one explicitly named plug-in document target (`--mcp-target`).
///
/// Only live plugin-host records are searched. A missing target is an error
/// that lists the available target ids; it never falls back to another target
/// or to an App instance.
pub fn resolve_instance_for_target(
    registry_dir: Option<&Path>,
    target_id: &str,
) -> Result<ResolvedEndpoint, String> {
    let target_id = target_id.trim();
    if target_id.is_empty() {
        return Err("--mcp-target requires a non-empty target_id".into());
    }
    let Some(dir) = registry_dir else {
        return Err(
            "the HiFiShifter local data directory is unavailable; cannot look up plug-in MCP targets"
                .into(),
        );
    };
    let records = list_instance_records(dir);
    let mut available: Vec<String> = Vec::new();
    let mut hits = Vec::new();
    for record in records.iter().filter(|record| record.is_plugin_host()) {
        for document in &record.documents {
            available.push(document.target_id.clone());
            if document.target_id == target_id {
                hits.push((record, document));
            }
        }
    }
    match hits.len() {
        1 => {
            let (record, _) = hits[0];
            Ok(ResolvedEndpoint {
                endpoint: record.endpoint.clone(),
                auth_token: record.auth_token.clone(),
                instance_id: Some(record.instance_id.clone()),
                target_id: Some(target_id.to_owned()),
                follow_plugin_target: false,
            })
        }
        0 => Err(format!(
            "no live HiFiShifter plug-in MCP target matches '{target_id}' (no fallback to another target or App instance); available target_ids: {}",
            if available.is_empty() {
                "(none)".to_owned()
            } else {
                available.join(", ")
            }
        )),
        _ => Err(format!(
            "plug-in MCP target '{target_id}' is listed by more than one live Hub; refusing to guess"
        )),
    }
}

/// Resolve the `--mcp-plugin` selector.
///
/// Only live `plugin-host` leases are considered; an App lease is never
/// matched. With an explicit target id this is identical to
/// `resolve_instance_for_target` (and still rejects App-only targets). Without
/// one, exactly one live host with exactly one live target is required; any
/// ambiguity fails closed with the candidate list instead of guessing.
pub fn resolve_instance_for_plugin(
    registry_dir: Option<&Path>,
    target_id: Option<&str>,
) -> Result<ResolvedEndpoint, String> {
    if let Some(target_id) = target_id {
        return resolve_instance_for_target(registry_dir, target_id);
    }
    let Some(dir) = registry_dir else {
        return Err(
            "the HiFiShifter local data directory is unavailable; cannot look up plug-in MCP targets"
                .into(),
        );
    };
    let records: Vec<InstanceRecord> = list_instance_records(dir)
        .into_iter()
        .filter(InstanceRecord::is_plugin_host)
        .collect();
    if records.is_empty() {
        return Err(
            "no live HiFiShifter plug-in MCP host is running; open the HiFiShifter editor or finish a capture, enable the plug-in MCP Hub, then retry (this never falls back to the App)"
                .into(),
        );
    }
    let mut candidates: Vec<String> = Vec::new();
    for record in &records {
        let host = record
            .host
            .as_deref()
            .filter(|host| !host.trim().is_empty())
            .unwrap_or("Host");
        for document in &record.documents {
            candidates.push(format!(
                "host={host:?} target_id={} name={:?} kind={}",
                document.target_id, document.name, document.kind
            ));
        }
    }
    if records.len() != 1 || candidates.len() != 1 {
        let reason = if candidates.is_empty() {
            "the live plug-in host has no target; open a HiFiShifter editor or finish a capture"
        } else if records.len() > 1 {
            "more than one live plug-in host is running"
        } else {
            "the live plug-in host advertises more than one target"
        };
        return Err(format!(
            "--mcp-plugin requires exactly one live plug-in host with exactly one live target: {reason}; refusing to guess. Candidates: {}",
            if candidates.is_empty() {
                "(none)".to_owned()
            } else {
                candidates.join("; ")
            }
        ));
    }
    let record = &records[0];
    let document = &record.documents[0];
    Ok(ResolvedEndpoint {
        endpoint: record.endpoint.clone(),
        auth_token: record.auth_token.clone(),
        instance_id: Some(record.instance_id.clone()),
        target_id: Some(document.target_id.clone()),
        follow_plugin_target: true,
    })
}

/// Backwards-compatible endpoint-only resolver used by older callers/tests.
pub fn resolve_endpoint(
    registry_dir: Option<&Path>,
    explicit_url: Option<&str>,
    project_filter: Option<&str>,
) -> Result<String, String> {
    resolve_instance(registry_dir, explicit_url, None, project_filter)
        .map(|resolved| resolved.endpoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_registry(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hfs_mcp_discovery_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp registry");
        dir
    }

    fn app_record(instance_id: &str, port: u16) -> InstanceRecord {
        InstanceRecord {
            instance_id: instance_id.into(),
            pid: std::process::id(),
            endpoint: format!("http://127.0.0.1:{port}/mcp"),
            port,
            project_name: "App Project".into(),
            project_path: None,
            updated_at_unix_ms: now_unix_ms(),
            auth_token: Some(format!("app-token-{instance_id}")),
            handshake: "hifishifter-mcp-v1".into(),
            lease_ttl_ms: 45_000,
            kind: InstanceKind::App,
            documents: Vec::new(),
            host: None,
            app_executable: None,
        }
    }

    fn plugin_record(instance_id: &str, port: u16, target_ids: &[&str]) -> InstanceRecord {
        InstanceRecord {
            instance_id: instance_id.into(),
            pid: std::process::id(),
            endpoint: format!("http://127.0.0.1:{port}/mcp"),
            port,
            project_name: "HiFiShifter plug-in host".into(),
            project_path: None,
            updated_at_unix_ms: now_unix_ms(),
            auth_token: Some(format!("plugin-token-{instance_id}")),
            handshake: "hifishifter-mcp-v1".into(),
            lease_ttl_ms: 45_000,
            kind: InstanceKind::PluginHost,
            documents: target_ids
                .iter()
                .map(|target_id| InstanceDocument {
                    target_id: (*target_id).into(),
                    name: "HiFiShifter document 7".into(),
                    kind: "ara-document".into(),
                    host_kind: "native".into(),
                    revision: Some("r1".into()),
                    view_attached: true,
                })
                .collect(),
            host: Some("Test Host 1.0".into()),
            app_executable: None,
        }
    }

    #[test]
    fn app_resolution_ignores_plugin_host_leases_and_target_resolution_uses_documents() {
        let dir = temp_registry("app_vs_plugin");
        write_instance_record(&dir, &app_record("app-1", 41001)).unwrap();
        write_instance_record(&dir, &plugin_record("plugin-1", 41002, &["doc:1:7"])).unwrap();

        let app = resolve_instance(Some(&dir), None, None, None).unwrap();
        assert_eq!(app.endpoint, "http://127.0.0.1:41001/mcp");
        assert_eq!(app.auth_token.as_deref(), Some("app-token-app-1"));

        // A project filter must not match a plug-in host record.
        let filtered = resolve_instance(Some(&dir), None, None, Some("HiFiShifter plug-in host"));
        assert!(
            filtered.is_err(),
            "plug-in lease must not satisfy --mcp-project"
        );

        let target = resolve_instance_for_target(Some(&dir), "doc:1:7").unwrap();
        assert_eq!(target.endpoint, "http://127.0.0.1:41002/mcp");
        assert_eq!(target.auth_token.as_deref(), Some("plugin-token-plugin-1"));
        assert_eq!(target.instance_id.as_deref(), Some("plugin-1"));

        let missing = resolve_instance_for_target(Some(&dir), "doc:1:8").unwrap_err();
        assert!(missing.contains("doc:1:7"), "{missing}");
        assert!(missing.contains("doc:1:8"), "{missing}");
        assert!(missing.contains("no fallback"), "{missing}");
        assert!(resolve_instance_for_target(Some(&dir), "  ").is_err());
        assert!(resolve_instance_for_target(None, "doc:1:7").is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn target_resolution_refuses_ambiguous_targets() {
        let dir = temp_registry("ambiguous");
        write_instance_record(&dir, &plugin_record("plugin-a", 41003, &["doc:1:7"])).unwrap();
        write_instance_record(&dir, &plugin_record("plugin-b", 41004, &["doc:1:7"])).unwrap();
        let error = resolve_instance_for_target(Some(&dir), "doc:1:7").unwrap_err();
        assert!(error.contains("more than one"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plugin_selector_requires_exactly_one_host_and_one_target() {
        let dir = temp_registry("plugin_selector");
        write_instance_record(&dir, &app_record("app-1", 41001)).unwrap();

        // No plug-in host at all: an App lease never satisfies --mcp-plugin.
        let missing = resolve_instance_for_plugin(Some(&dir), None).unwrap_err();
        assert!(missing.contains("plug-in"), "{missing}");
        assert!(missing.contains("never falls back to the App"), "{missing}");

        write_instance_record(&dir, &plugin_record("plugin-1", 41002, &["doc:1:7"])).unwrap();
        let resolved = resolve_instance_for_plugin(Some(&dir), None).unwrap();
        assert_eq!(resolved.endpoint, "http://127.0.0.1:41002/mcp");
        assert_eq!(
            resolved.auth_token.as_deref(),
            Some("plugin-token-plugin-1")
        );
        assert_eq!(resolved.target_id.as_deref(), Some("doc:1:7"));
        assert!(resolved.follow_plugin_target);

        // Explicit target keeps the exact-target semantics (and is not a
        // follow selector, so the bridge never silently switches targets).
        let explicit = resolve_instance_for_plugin(Some(&dir), Some("doc:1:7")).unwrap();
        assert_eq!(explicit.endpoint, "http://127.0.0.1:41002/mcp");
        assert_eq!(explicit.target_id.as_deref(), Some("doc:1:7"));
        assert!(!explicit.follow_plugin_target);
        assert!(resolve_instance_for_plugin(Some(&dir), Some("doc:1:8")).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plugin_selector_fails_closed_on_multiple_targets_or_hosts() {
        let dir = temp_registry("plugin_selector_ambiguous");
        write_instance_record(
            &dir,
            &plugin_record("plugin-1", 41003, &["doc:1:7", "doc:1:8"]),
        )
        .unwrap();
        let error = resolve_instance_for_plugin(Some(&dir), None).unwrap_err();
        assert!(error.contains("more than one target"), "{error}");
        assert!(error.contains("doc:1:7"), "{error}");
        assert!(error.contains("doc:1:8"), "{error}");
        assert!(error.contains("target_id="), "{error}");
        assert!(error.contains("name="), "{error}");
        assert!(error.contains("kind="), "{error}");
        assert!(error.contains("host="), "{error}");

        let dir2 = temp_registry("plugin_selector_two_hosts");
        write_instance_record(&dir2, &plugin_record("plugin-a", 41004, &["doc:1:7"])).unwrap();
        write_instance_record(&dir2, &plugin_record("plugin-b", 41005, &["doc:2:7"])).unwrap();
        let error = resolve_instance_for_plugin(Some(&dir2), None).unwrap_err();
        assert!(error.contains("more than one live plug-in host"), "{error}");
        assert!(error.contains("doc:1:7"), "{error}");
        assert!(error.contains("doc:2:7"), "{error}");

        // A host with zero targets is also an error (not a silent fallback).
        let dir3 = temp_registry("plugin_selector_zero_targets");
        write_instance_record(&dir3, &plugin_record("plugin-empty", 41006, &[])).unwrap();
        let error = resolve_instance_for_plugin(Some(&dir3), None).unwrap_err();
        assert!(error.contains("no target"), "{error}");

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
        let _ = std::fs::remove_dir_all(&dir3);
    }

    #[test]
    fn legacy_app_lease_json_defaults_to_app_kind() {
        let legacy = serde_json::json!({
            "instance_id": "old",
            "pid": 1234,
            "endpoint": "http://127.0.0.1:39393/mcp",
            "port": 39393,
            "project_name": "Song",
            "updated_at_unix_ms": 1,
            "handshake": "hifishifter-mcp-v1",
            "lease_ttl_ms": 60_000
        });
        let record: InstanceRecord = serde_json::from_value(legacy).unwrap();
        assert!(record.is_app());
        assert!(record.documents.is_empty());
        assert!(record.host.is_none());
    }
}
