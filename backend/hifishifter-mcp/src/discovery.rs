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
                if rec.is_fresh(now) && pid_is_alive(rec.pid) {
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
        });
    }
    if let Some(dir) = registry_dir {
        let records = list_instance_records(dir);
        if let Some(target_project) = project_filter {
            if let Some(hit) = records.iter().find(|r| project_matches(r, target_project)) {
                return Ok(ResolvedEndpoint {
                    endpoint: hit.endpoint.clone(),
                    auth_token: hit.auth_token.clone(),
                    instance_id: Some(hit.instance_id.clone()),
                });
            }
            return Err(format!(
                "no live HiFiShifter MCP instance matches project '{target_project}' (no fallback to another project)"
            ));
        }
        if let Some(newest) = records.first() {
            return Ok(ResolvedEndpoint {
                endpoint: newest.endpoint.clone(),
                auth_token: newest.auth_token.clone(),
                instance_id: Some(newest.instance_id.clone()),
            });
        }
    }
    if project_filter.is_some() {
        return Err("no live HiFiShifter MCP instance matches the requested project".into());
    }
    Ok(ResolvedEndpoint {
        endpoint: format!("http://127.0.0.1:{}/mcp", crate::server::LOCAL_PORT),
        auth_token: None,
        instance_id: None,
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
