//! Newline-delimited `stdio` -> Streamable HTTP loopback proxy with concurrent
//! request routing, cancellation forwarding, bounded frames and bearer auth.
//!
//! Enables stdio-only MCP clients to connect via `HiFiShifter --mcp-stdio`
//! without adding duplicate state or opening a second copy of the project. The
//! bridge reads the bearer token from the protected discovery lease, never from
//! a URL query parameter. With `--mcp-target=<target_id>` it also binds every
//! newly initialized MCP session to that plug-in document with an internal
//! `hfs_use_target` call (a failed bind fails initialize and poisons the bridge
//! session rather than ever forwarding an unbound request).

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use futures::stream::{FuturesUnordered, StreamExt};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};

use crate::discovery;
use crate::discovery::validate_endpoint_url;

pub const MAX_STDIO_LINE_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
pub const REQUEST_TIMEOUT: Duration = Duration::from_secs(180);

/// How often a stdio bridge re-checks the discovery lease of the server it
/// proxies.
pub const LEASE_POLL_INTERVAL: Duration = Duration::from_secs(2);
/// How long the bridge waits after its server's lease disappeared before it
/// exits. The grace preserves restart recovery (a restarted App or plug-in
/// host can re-publish its lease and answer a retried request) while still
/// bounding how long a bridge for a closed server can stay alive.
pub const LEASE_EXIT_GRACE: Duration = Duration::from_secs(30);

/// Server-liveness watchdog for the stdio bridge.
///
/// A stdio bridge is spawned by the MCP client, not by HiFiShifter, so its
/// stdin can stay open for the whole client lifetime. It therefore watches
/// the discovery lease it was resolved from: the App removes its lease on
/// stop, the plug-in Hub removes its lease on disable, and the Hub rewrites
/// `documents[]` when a target closes. The bridge exits once the lease (or
/// its bound target) has been absent for the grace period.
#[derive(Debug, Clone)]
pub struct LeaseWatchdog {
    registry_dir: PathBuf,
    poll_interval: Duration,
    exit_grace: Duration,
}

impl LeaseWatchdog {
    pub fn new(registry_dir: impl Into<PathBuf>) -> Self {
        Self {
            registry_dir: registry_dir.into(),
            poll_interval: LEASE_POLL_INTERVAL,
            exit_grace: LEASE_EXIT_GRACE,
        }
    }

    /// Override the poll interval and the exit grace (used by tests and by
    /// callers that need a tighter lifecycle bound).
    pub fn with_timing(mut self, poll_interval: Duration, exit_grace: Duration) -> Self {
        self.poll_interval = poll_interval.max(Duration::from_millis(1));
        self.exit_grace = exit_grace;
        self
    }

    fn is_alive(&self, endpoint: &str, target_id: Option<&str>) -> bool {
        discovery::live_lease_advertises(&self.registry_dir, endpoint, target_id)
    }
}

#[derive(Debug, Default)]
struct SessionState {
    session_id: Option<String>,
    negotiated_protocol: Option<String>,
    initialize_params: Option<serde_json::Value>,
    /// Document target requested by --mcp-target. When set, every newly
    /// initialized MCP session is bound to it with an internal hfs_use_target.
    target_id: Option<String>,
    /// A failed target binding poisons the session: requests return this error
    /// instead of continuing unbound (which could auto-bind a different
    /// document when only one target remains).
    target_error: Option<TargetBindError>,
}

#[derive(Debug, Clone)]
struct TargetBindError {
    code: String,
    message: String,
}

#[derive(Debug)]
struct HttpResult {
    session_id: Option<String>,
    body: String,
}

#[derive(Debug)]
enum PostError {
    Http { status: u16, body: String },
    Timeout,
    TooLarge,
    Protocol(String),
    Io(String),
}

impl PostError {
    fn code(&self) -> &'static str {
        match self {
            Self::Http { status: 401, .. } => "MCP_UNAUTHORIZED",
            Self::Http {
                status: 404 | 410, ..
            } => "SESSION_EXPIRED",
            Self::Http { status: 403, .. } => "MCP_FORBIDDEN",
            Self::Timeout => "MCP_TIMEOUT",
            Self::TooLarge => "MCP_RESPONSE_TOO_LARGE",
            _ => "MCP_UNREACHABLE",
        }
    }

    fn message(&self, endpoint: &str) -> String {
        match self {
            Self::Http { status, body } => {
                format!("HiFiShifter MCP returned HTTP {status} at {endpoint}: {body}")
            }
            Self::Timeout => format!("HiFiShifter MCP request timed out at {endpoint}"),
            Self::TooLarge => format!(
                "HiFiShifter MCP response exceeded the {MAX_RESPONSE_BYTES} byte stdio limit"
            ),
            Self::Protocol(message) => format!("HiFiShifter MCP protocol error: {message}"),
            Self::Io(message) => format!("HiFiShifter MCP unreachable at {endpoint}: {message}"),
        }
    }

    fn retryable(&self) -> bool {
        matches!(
            self,
            Self::Http {
                status: 404 | 410 | 429 | 500..=599,
                ..
            } | Self::Timeout
                | Self::Io(_)
        )
    }
}

fn protocol_version_for_request(
    payload: &serde_json::Value,
    negotiated: Option<&str>,
) -> Option<String> {
    let method = payload
        .get("method")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    let params = payload.get("params");
    if method == "initialize" {
        if let Some(version) = params
            .and_then(|params| params.get("protocolVersion"))
            .and_then(serde_json::Value::as_str)
            .filter(|version| !version.trim().is_empty())
        {
            return Some(version.to_owned());
        }
    } else if let Some(version) = params
        .and_then(|params| params.get("_meta"))
        .and_then(|meta| meta.get("io.modelcontextprotocol/protocolVersion"))
        .and_then(serde_json::Value::as_str)
        .filter(|version| !version.trim().is_empty())
    {
        return Some(version.to_owned());
    }
    negotiated
        .filter(|version| !version.trim().is_empty())
        .map(str::to_owned)
}

async fn read_line_limited<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max: usize,
) -> io::Result<Option<Vec<u8>>> {
    let mut out = Vec::new();
    loop {
        let (found_newline, consumed) = {
            let buf = reader.fill_buf().await?;
            if buf.is_empty() {
                return if out.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(out))
                };
            }
            let newline = buf.iter().position(|byte| *byte == b'\n');
            let take = newline.map(|index| index + 1).unwrap_or(buf.len());
            if out.len().saturating_add(take) > max {
                reader.consume(take);
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("stdio line exceeds {max} bytes"),
                ));
            }
            out.extend_from_slice(&buf[..take]);
            (newline.is_some(), take)
        };
        reader.consume(consumed);
        if found_newline {
            return Ok(Some(out));
        }
    }
}

async fn write_json_line<W: AsyncWrite + Unpin>(
    writer: &mut W,
    value: &serde_json::Value,
) -> Result<(), String> {
    let mut line = serde_json::to_string(value).unwrap_or_else(|_| "{}".into());
    line.push('\n');
    writer
        .write_all(line.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    writer.flush().await.map_err(|e| e.to_string())
}

fn error_response(
    id: serde_json::Value,
    code: i64,
    message: String,
    data: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message, "data": data }
    })
}

fn parse_error_line(line: &str) -> serde_json::Value {
    error_response(
        serde_json::Value::Null,
        -32700,
        format!("Parse error: {line}"),
        serde_json::json!({ "retryable": false }),
    )
}

fn response_protocol_version(body: &str) -> Option<String> {
    let compact = extract_json_rpc_line(body);
    let value: serde_json::Value = serde_json::from_str(&compact).ok()?;
    value
        .pointer("/result/protocolVersion")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

async fn post_json_rpc(
    authority: &str,
    path: &str,
    body: &str,
    auth_token: Option<&str>,
    session_id: Option<&str>,
    protocol_version: Option<&str>,
) -> Result<HttpResult, PostError> {
    let stream = tokio::time::timeout(CONNECT_TIMEOUT, tokio::net::TcpStream::connect(authority))
        .await
        .map_err(|_| PostError::Timeout)?
        .map_err(|error| PostError::Io(error.to_string()))?;
    let (rd, mut wr) = stream.into_split();

    let mut req = format!(
        "POST {path} HTTP/1.1\r\nHost: {authority}\r\nContent-Type: application/json\r\nAccept: application/json, text/event-stream\r\n"
    );
    if let Some(token) = auth_token.filter(|token| !token.trim().is_empty()) {
        req.push_str(&format!("Authorization: Bearer {}\r\n", token.trim()));
    }
    if let Some(version) = protocol_version {
        req.push_str(&format!("MCP-Protocol-Version: {version}\r\n"));
    }
    req.push_str(&format!(
        "Connection: close\r\nContent-Length: {}\r\n",
        body.len()
    ));
    if let Some(sid) = session_id {
        req.push_str(&format!("Mcp-Session-Id: {sid}\r\n"));
    }
    req.push_str("\r\n");

    let write_and_read = async {
        wr.write_all(req.as_bytes())
            .await
            .map_err(|error| PostError::Io(error.to_string()))?;
        wr.write_all(body.as_bytes())
            .await
            .map_err(|error| PostError::Io(error.to_string()))?;
        wr.flush()
            .await
            .map_err(|error| PostError::Io(error.to_string()))?;

        let mut limited = rd.take((MAX_RESPONSE_BYTES + 1) as u64);
        let mut buf = Vec::new();
        limited
            .read_to_end(&mut buf)
            .await
            .map_err(|error| PostError::Io(error.to_string()))?;
        if buf.len() > MAX_RESPONSE_BYTES {
            return Err(PostError::TooLarge);
        }
        Ok::<Vec<u8>, PostError>(buf)
    };
    let buf = tokio::time::timeout(REQUEST_TIMEOUT, write_and_read)
        .await
        .map_err(|_| PostError::Timeout)??;
    let text = String::from_utf8_lossy(&buf);
    let (headers_raw, rest) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| PostError::Protocol("malformed HTTP response".into()))?;
    let mut header_lines = headers_raw.lines();
    let status_line = header_lines.next().unwrap_or_default();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|value| value.parse().ok())
        .unwrap_or(500);
    let mut returned_session = None;
    let mut chunked = false;
    for header in header_lines {
        if let Some((key, value)) = header.split_once(':') {
            if key.eq_ignore_ascii_case("mcp-session-id") {
                returned_session = Some(value.trim().to_string());
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }
    let decoded_body = if chunked {
        decode_chunked(rest)
    } else {
        rest.to_string()
    };
    if status >= 400 {
        return Err(PostError::Http {
            status,
            body: decoded_body,
        });
    }
    Ok(HttpResult {
        session_id: returned_session,
        body: decoded_body,
    })
}

async fn initialize_session(
    authority: &str,
    path: &str,
    auth_token: Option<&str>,
    params: &serde_json::Value,
    state: &mut SessionState,
) -> Result<(), PostError> {
    let body = serde_json::json!({
        "jsonrpc": "2.0",
        "id": "__hfs_stdio_reinitialize__",
        "method": "initialize",
        "params": params.clone(),
    });
    let text = body.to_string();
    let protocol = params
        .get("protocolVersion")
        .and_then(serde_json::Value::as_str);
    let result = post_json_rpc(authority, path, &text, auth_token, None, protocol).await?;
    if let Some(sid) = result.session_id.clone() {
        state.session_id = Some(sid);
    }
    if let Some(version) = response_protocol_version(&result.body) {
        state.negotiated_protocol = Some(version);
    }
    state.initialize_params = Some(params.clone());
    Ok(())
}

/// Internal tools/call that binds this MCP session to the document named by
/// --mcp-target. The response is consumed by the bridge, not written to stdio.
async fn bind_stdio_target(
    authority: &str,
    path: &str,
    auth_token: Option<&str>,
    session_id: &str,
    protocol_version: Option<&str>,
    target_id: &str,
) -> Result<(), TargetBindError> {
    let request = serde_json::json!({
        "jsonrpc": "2.0",
        "id": "__hfs_stdio_bind_target__",
        "method": "tools/call",
        "params": {
            "name": "hfs_use_target",
            "arguments": { "target_id": target_id }
        }
    });
    let text = request.to_string();
    let result = post_json_rpc(
        authority,
        path,
        &text,
        auth_token,
        Some(session_id),
        protocol_version,
    )
    .await
    .map_err(|error| TargetBindError {
        code: error.code().to_owned(),
        message: format!(
            "binding --mcp-target '{target_id}' failed: {}",
            error.message(authority)
        ),
    })?;
    let compact = extract_json_rpc_line(&result.body);
    let value: serde_json::Value =
        serde_json::from_str(&compact).map_err(|error| TargetBindError {
            code: "MCP_TARGET_BIND_FAILED".into(),
            message: format!("hfs_use_target returned an unreadable response: {error}"),
        })?;
    if let Some(error) = value.get("error") {
        return Err(TargetBindError {
            code: "MCP_TARGET_BIND_FAILED".into(),
            message: error
                .get("message")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("hfs_use_target returned a JSON-RPC error")
                .to_owned(),
        });
    }
    let structured = value.pointer("/result/structuredContent");
    let ok = structured
        .and_then(|value| value.get("ok"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    if ok
        && value
            .pointer("/result/isError")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
    {
        return Ok(());
    }
    let mut message = structured
        .and_then(|value| value.get("message"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("hfs_use_target did not bind this stdio session")
        .to_owned();
    if let Some(available) = structured
        .and_then(|value| value.get("details"))
        .and_then(|details| details.get("available_target_ids"))
        .and_then(serde_json::Value::as_array)
    {
        let ids: Vec<&str> = available
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect();
        message.push_str(&format!(
            " (available target_ids: {})",
            if ids.is_empty() {
                "(none)".to_owned()
            } else {
                ids.join(", ")
            }
        ));
    }
    Err(TargetBindError {
        code: structured
            .and_then(|value| value.get("code"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("MCP_TARGET_BIND_FAILED")
            .to_owned(),
        message,
    })
}

/// Bind the freshly initialized session to the --mcp-target document. No-op
/// when the bridge was not started with --mcp-target.
async fn ensure_stdio_target_binding(
    authority: &str,
    path: &str,
    auth_token: Option<&str>,
    state: &SessionState,
) -> Result<(), TargetBindError> {
    let Some(target_id) = state.target_id.as_deref() else {
        return Ok(());
    };
    let Some(session_id) = state.session_id.as_deref() else {
        return Err(TargetBindError {
            code: "MCP_TARGET_BIND_FAILED".into(),
            message: format!(
                "--mcp-target '{target_id}' requires a stateful MCP session, but the server returned no Mcp-Session-Id"
            ),
        });
    };
    bind_stdio_target(
        authority,
        path,
        auth_token,
        session_id,
        state.negotiated_protocol.as_deref(),
        target_id,
    )
    .await
}

fn target_bind_error_response(id: serde_json::Value, error: &TargetBindError) -> serde_json::Value {
    error_response(
        id,
        -32000,
        format!(
            "HiFiShifter stdio bridge could not bind the requested --mcp-target: {}",
            error.message
        ),
        serde_json::json!({
            "code": error.code,
            "retryable": false,
            "next_action": "Call hfs_list_targets in another connection, then restart the stdio bridge with a live --mcp-target. It never falls back to another document."
        }),
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReconnectTarget {
    pub endpoint: String,
    pub auth_token: Option<String>,
    pub target_id: Option<String>,
}

/// Resolve a fresh endpoint after the live session was lost (for example, the
/// DAW host restarted and rewrote its discovery lease). Only the `--mcp-plugin`
/// "follow the unique target" selector supplies one; explicit `--mcp-target`
/// never switches to another target.
pub type ReconnectResolver =
    std::sync::Arc<dyn Fn() -> Result<ReconnectTarget, String> + Send + Sync>;

#[derive(Debug, Clone)]
struct ConnectionInfo {
    endpoint: String,
    authority: String,
    path: String,
    auth_token: Option<String>,
}

fn connection_info(endpoint: &str, auth_token: Option<&str>) -> Result<ConnectionInfo, String> {
    let normalized = validate_endpoint_url(endpoint)?;
    let uri = axum::http::Uri::try_from(normalized.as_str())
        .map_err(|error| format!("invalid endpoint: {error}"))?;
    let authority = uri
        .authority()
        .map(|authority| authority.as_str().to_string())
        .ok_or_else(|| "endpoint missing host:port authority".to_string())?;
    let path = uri.path().to_string();
    Ok(ConnectionInfo {
        endpoint: normalized,
        authority,
        path,
        auth_token: auth_token.map(str::to_owned),
    })
}

fn reconnect_error_response(id: serde_json::Value, message: String) -> serde_json::Value {
    error_response(
        id,
        -32000,
        message,
        serde_json::json!({
            "code": "MCP_RECONNECT_FAILED",
            "retryable": true,
            "next_action": "Open the HiFiShifter editor for exactly one target and retry; --mcp-plugin never guesses between targets."
        }),
    )
}

/// Re-run initialize and the target binding on a freshly resolved endpoint.
async fn reinitialize_and_bind(
    connection: &ConnectionInfo,
    session_gate: &Arc<tokio::sync::Mutex<()>>,
    state: &Arc<tokio::sync::Mutex<SessionState>>,
) -> Result<(), TargetBindError> {
    let _guard = session_gate.lock().await;
    let mut state_guard = state.lock().await;
    let Some(params) = state_guard.initialize_params.clone() else {
        return Err(TargetBindError {
            code: "MCP_RECONNECT_FAILED".into(),
            message: "no saved initialize parameters to reinitialize the MCP session".into(),
        });
    };
    state_guard.session_id = None;
    initialize_session(
        &connection.authority,
        &connection.path,
        connection.auth_token.as_deref(),
        &params,
        &mut state_guard,
    )
    .await
    .map_err(|error| TargetBindError {
        code: error.code().to_owned(),
        message: error.message(&connection.endpoint),
    })?;
    ensure_stdio_target_binding(
        &connection.authority,
        &connection.path,
        connection.auth_token.as_deref(),
        &state_guard,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn process_request_line(
    connection: Arc<tokio::sync::RwLock<ConnectionInfo>>,
    raw_line: String,
    payload: serde_json::Value,
    session_gate: Arc<tokio::sync::Mutex<()>>,
    state: Arc<tokio::sync::Mutex<SessionState>>,
    reconnect: Option<ReconnectResolver>,
) -> Option<String> {
    let is_notification = payload.get("id").is_none();
    let method = payload
        .get("method")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let id = payload
        .get("id")
        .cloned()
        .unwrap_or(serde_json::Value::Null);

    if method.as_deref() == Some("initialize") {
        // Hold the gate for the whole initialize round trip: later requests
        // wait only until this handshake completes, then run concurrently.
        let _guard = session_gate.lock().await;
        let mut state_guard = state.lock().await;
        let conn = connection.read().await.clone();
        let protocol = protocol_version_for_request(&payload, None);
        match post_json_rpc(
            &conn.authority,
            &conn.path,
            &raw_line,
            conn.auth_token.as_deref(),
            None,
            protocol.as_deref(),
        )
        .await
        {
            Ok(result) => {
                if let Some(sid) = result.session_id.clone() {
                    state_guard.session_id = Some(sid);
                }
                if let Some(version) = response_protocol_version(&result.body) {
                    state_guard.negotiated_protocol = Some(version);
                }
                state_guard.initialize_params = payload.get("params").cloned();
                state_guard.target_error = None;
                if let Err(bind_error) = ensure_stdio_target_binding(
                    &conn.authority,
                    &conn.path,
                    conn.auth_token.as_deref(),
                    &state_guard,
                )
                .await
                {
                    state_guard.target_error = Some(bind_error.clone());
                    state_guard.session_id = None;
                    drop(state_guard);
                    if is_notification {
                        None
                    } else {
                        Some(target_bind_error_response(id, &bind_error).to_string())
                    }
                } else if is_notification {
                    None
                } else {
                    let compact = extract_json_rpc_line(&result.body);
                    (!compact.is_empty()).then_some(compact)
                }
            }
            Err(error) => {
                drop(state_guard);
                if is_notification {
                    None
                } else {
                    Some(
                        error_response(
                            id,
                            -32000,
                            error.message(&conn.endpoint),
                            serde_json::json!({
                                "code": error.code(),
                                "retryable": error.retryable(),
                            }),
                        )
                        .to_string(),
                    )
                }
            }
        }
    } else {
        let (session_id, protocol, initialize_params, target_error) = {
            let _guard = session_gate.lock().await;
            let state_guard = state.lock().await;
            (
                state_guard.session_id.clone(),
                protocol_version_for_request(&payload, state_guard.negotiated_protocol.as_deref()),
                state_guard.initialize_params.clone(),
                state_guard.target_error.clone(),
            )
            // guard and state_guard drop here, before the long HTTP request
        };
        if let Some(error) = target_error {
            return if is_notification {
                None
            } else {
                Some(target_bind_error_response(id, &error).to_string())
            };
        }
        let mut conn = connection.read().await.clone();
        let result = post_json_rpc(
            &conn.authority,
            &conn.path,
            &raw_line,
            conn.auth_token.as_deref(),
            session_id.as_deref(),
            protocol.as_deref(),
        )
        .await;
        let result = match result {
            Err(PostError::Http {
                status: 404 | 410, ..
            }) if method.as_deref() != Some("initialize") => {
                if let Some(resolver) = reconnect.as_ref() {
                    // --mcp-plugin without an explicit target: re-resolve the
                    // unique live host/target after a host restart. Ambiguity is
                    // an error (fail closed), never a guess.
                    let next = match resolver() {
                        Ok(next) => next,
                        Err(error) => {
                            return if is_notification {
                                None
                            } else {
                                Some(reconnect_error_response(id, format!(
                                    "HiFiShifter stdio bridge could not re-resolve --mcp-plugin: {error}"
                                )).to_string())
                            };
                        }
                    };
                    let new_conn = match connection_info(&next.endpoint, next.auth_token.as_deref())
                    {
                        Ok(conn) => conn,
                        Err(error) => {
                            return if is_notification {
                                None
                            } else {
                                Some(reconnect_error_response(id, format!(
                                    "HiFiShifter stdio bridge re-resolved an invalid endpoint: {error}"
                                )).to_string())
                            };
                        }
                    };
                    *connection.write().await = new_conn.clone();
                    {
                        let mut state_guard = state.lock().await;
                        state_guard.session_id = None;
                        state_guard.target_error = None;
                        state_guard.target_id = next.target_id.clone();
                    }
                    if let Err(bind_error) =
                        reinitialize_and_bind(&new_conn, &session_gate, &state).await
                    {
                        let mut state_guard = state.lock().await;
                        state_guard.target_error = Some(bind_error.clone());
                        state_guard.session_id = None;
                        drop(state_guard);
                        return if is_notification {
                            None
                        } else {
                            Some(target_bind_error_response(id, &bind_error).to_string())
                        };
                    }
                    let (new_sid, new_protocol) = {
                        let state_guard = state.lock().await;
                        (
                            state_guard.session_id.clone(),
                            protocol_version_for_request(
                                &payload,
                                state_guard.negotiated_protocol.as_deref(),
                            ),
                        )
                    };
                    conn = new_conn;
                    post_json_rpc(
                        &conn.authority,
                        &conn.path,
                        &raw_line,
                        conn.auth_token.as_deref(),
                        new_sid.as_deref(),
                        new_protocol.as_deref(),
                    )
                    .await
                } else if let Some(params) = initialize_params {
                    let _guard = session_gate.lock().await;
                    let mut state_guard = state.lock().await;
                    state_guard.session_id = None;
                    if initialize_session(
                        &conn.authority,
                        &conn.path,
                        conn.auth_token.as_deref(),
                        &params,
                        &mut state_guard,
                    )
                    .await
                    .is_ok()
                    {
                        state_guard.target_error = None;
                        if let Err(bind_error) = ensure_stdio_target_binding(
                            &conn.authority,
                            &conn.path,
                            conn.auth_token.as_deref(),
                            &state_guard,
                        )
                        .await
                        {
                            state_guard.target_error = Some(bind_error.clone());
                            state_guard.session_id = None;
                            drop(state_guard);
                            return if is_notification {
                                None
                            } else {
                                Some(target_bind_error_response(id, &bind_error).to_string())
                            };
                        }
                        let new_sid = state_guard.session_id.clone();
                        let new_protocol = protocol_version_for_request(
                            &payload,
                            state_guard.negotiated_protocol.as_deref(),
                        );
                        drop(state_guard);
                        post_json_rpc(
                            &conn.authority,
                            &conn.path,
                            &raw_line,
                            conn.auth_token.as_deref(),
                            new_sid.as_deref(),
                            new_protocol.as_deref(),
                        )
                        .await
                    } else if state_guard.target_id.is_some() {
                        let bind_error = TargetBindError {
                            code: "MCP_TARGET_BIND_FAILED".into(),
                            message: "could not reinitialize the MCP session for --mcp-target"
                                .into(),
                        };
                        state_guard.target_error = Some(bind_error.clone());
                        drop(state_guard);
                        return if is_notification {
                            None
                        } else {
                            Some(target_bind_error_response(id, &bind_error).to_string())
                        };
                    } else {
                        post_json_rpc(
                            &conn.authority,
                            &conn.path,
                            &raw_line,
                            conn.auth_token.as_deref(),
                            None,
                            protocol.as_deref(),
                        )
                        .await
                    }
                } else {
                    post_json_rpc(
                        &conn.authority,
                        &conn.path,
                        &raw_line,
                        conn.auth_token.as_deref(),
                        None,
                        protocol.as_deref(),
                    )
                    .await
                }
            }
            other => other,
        };
        match result {
            Ok(response) => {
                if is_notification {
                    None
                } else {
                    let compact = extract_json_rpc_line(&response.body);
                    (!compact.is_empty()).then_some(compact)
                }
            }
            Err(error) => {
                if is_notification {
                    None
                } else {
                    Some(
                        error_response(
                            id,
                            -32000,
                            error.message(&conn.endpoint),
                            serde_json::json!({
                                "code": error.code(),
                                "retryable": error.retryable(),
                            }),
                        )
                        .to_string(),
                    )
                }
            }
        }
    }
}

/// Forward newline-delimited JSON-RPC messages from `reader` to `endpoint` over
/// loopback HTTP and write JSON responses to `writer`. Requests run concurrently;
/// a slow request never blocks later reads or notifications/cancelled.
pub async fn proxy_stdio_streams_with_auth<R, W>(
    endpoint: &str,
    auth_token: Option<&str>,
    reader: R,
    writer: W,
) -> Result<(), String>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    proxy_stdio_streams_with_auth_and_target(endpoint, auth_token, None, reader, writer).await
}

/// Common read loop for the target-aware entrypoints.
async fn proxy_with_connection<R, W>(
    connection: ConnectionInfo,
    target_id: Option<String>,
    reconnect: Option<ReconnectResolver>,
    lease_watch: Option<LeaseWatchdog>,
    reader: R,
    mut writer: W,
) -> Result<(), String>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let connection = Arc::new(tokio::sync::RwLock::new(connection));
    let session_gate = Arc::new(tokio::sync::Mutex::new(()));
    let state = Arc::new(tokio::sync::Mutex::new(SessionState {
        target_id,
        ..SessionState::default()
    }));
    let mut lines = BufReader::new(reader);
    let mut in_flight = FuturesUnordered::new();
    let mut eof = false;
    let mut lease_ticker = lease_watch.as_ref().map(|watch| {
        let mut ticker = tokio::time::interval_at(
            tokio::time::Instant::now() + watch.poll_interval,
            watch.poll_interval,
        );
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker
    });
    let mut lease_missing_since: Option<tokio::time::Instant> = None;

    loop {
        if eof && in_flight.is_empty() {
            break;
        }
        tokio::select! {
            line = read_line_limited(&mut lines, MAX_STDIO_LINE_BYTES), if !eof => {
                match line {
                    Ok(Some(bytes)) => {
                        let line = String::from_utf8_lossy(&bytes);
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let payload: serde_json::Value = match serde_json::from_str(trimmed) {
                            Ok(value) => value,
                            Err(error) => {
                                let response = parse_error_line(&error.to_string());
                                write_json_line(&mut writer, &response).await?;
                                continue;
                            }
                        };
                        let connection = connection.clone();
                        let gate = session_gate.clone();
                        let shared_state = state.clone();
                        let reconnect = reconnect.clone();
                        let raw = trimmed.to_string();
                        in_flight.push(async move {
                            process_request_line(
                                connection,
                                raw,
                                payload,
                                gate,
                                shared_state,
                                reconnect,
                            )
                            .await
                        });
                    }
                    Ok(None) => {
                        eof = true;
                    }
                    Err(error) => {
                        // The stream framing is lost after an overlong line.
                        let response = error_response(
                            serde_json::Value::Null,
                            -32000,
                            format!("stdio bridge rejected input: {error}"),
                            serde_json::json!({ "code": "MCP_LINE_TOO_LARGE", "retryable": false }),
                        );
                        write_json_line(&mut writer, &response).await?;
                        eof = true;
                    }
                }
            }
            Some(response) = in_flight.next(), if !in_flight.is_empty() => {
                if let Some(line) = response {
                    writer.write_all(line.as_bytes()).await.map_err(|e| e.to_string())?;
                    writer.write_all(b"\n").await.map_err(|e| e.to_string())?;
                    writer.flush().await.map_err(|e| e.to_string())?;
                }
            }
            _ = next_lease_tick(&mut lease_ticker) => {
                let Some(watch) = lease_watch.as_ref() else {
                    continue;
                };
                // Read the *current* connection/target: --mcp-plugin may have
                // re-resolved both after a host restart.
                let endpoint = connection.read().await.endpoint.clone();
                let bound_target = state.lock().await.target_id.clone();
                if watch.is_alive(&endpoint, bound_target.as_deref()) {
                    lease_missing_since = None;
                } else {
                    let since = *lease_missing_since.get_or_insert_with(tokio::time::Instant::now);
                    if since.elapsed() >= watch.exit_grace {
                        eprintln!(
                            "HiFiShifter stdio bridge: the MCP server lease is no longer live; exiting"
                        );
                        break;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Wait for the next watchdog tick. A bridge without a watchdog never takes
/// this select branch.
async fn next_lease_tick(ticker: &mut Option<tokio::time::Interval>) {
    match ticker {
        Some(ticker) => {
            ticker.tick().await;
        }
        None => std::future::pending::<()>().await,
    }
}

/// Like [`proxy_stdio_streams_with_auth`], with an optional `--mcp-target`
/// document target. When set, every newly initialized MCP session is bound to
/// that target with an internal `hfs_use_target` call. A target that is gone
/// or cannot be bound fails the initialize instead of continuing unbound (so
/// the server can never auto-select a different document).
pub async fn proxy_stdio_streams_with_auth_and_target<R, W>(
    endpoint: &str,
    auth_token: Option<&str>,
    target_id: Option<&str>,
    reader: R,
    writer: W,
) -> Result<(), String>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let connection = connection_info(endpoint, auth_token)?;
    proxy_with_connection(
        connection,
        target_id.map(str::to_owned),
        None,
        None,
        reader,
        writer,
    )
    .await
}

/// Like [`proxy_stdio_streams_with_auth_and_target`], plus a resolver that can
/// re-discover the unique live plug-in target after the host restarted
/// (`--mcp-plugin` without an explicit `--mcp-target`). Explicit targets pass
/// `None` and therefore never switch to another target.
pub async fn proxy_stdio_streams_with_auth_target_and_reconnect<R, W>(
    endpoint: &str,
    auth_token: Option<&str>,
    target_id: Option<&str>,
    reconnect: Option<ReconnectResolver>,
    reader: R,
    writer: W,
) -> Result<(), String>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let connection = connection_info(endpoint, auth_token)?;
    proxy_with_connection(
        connection,
        target_id.map(str::to_owned),
        reconnect,
        None,
        reader,
        writer,
    )
    .await
}

/// Full stdio bridge entrypoint with an optional discovery-lease watchdog.
///
/// Pass `lease_watch` whenever the endpoint was resolved from a discovery
/// lease (the normal App and plug-in configurations). Without it the bridge
/// can only exit on stdin EOF, because an explicit `--mcp-url` endpoint has no
/// lease record whose disappearance could be observed.
pub async fn proxy_stdio_streams_with_watch<R, W>(
    endpoint: &str,
    auth_token: Option<&str>,
    target_id: Option<&str>,
    reconnect: Option<ReconnectResolver>,
    lease_watch: Option<LeaseWatchdog>,
    reader: R,
    writer: W,
) -> Result<(), String>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let connection = connection_info(endpoint, auth_token)?;
    proxy_with_connection(
        connection,
        target_id.map(str::to_owned),
        reconnect,
        lease_watch,
        reader,
        writer,
    )
    .await
}

/// Backwards-compatible no-auth entrypoint for tests and unauthenticated mock servers.
pub async fn proxy_stdio_streams<R, W>(endpoint: &str, reader: R, writer: W) -> Result<(), String>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    proxy_stdio_streams_with_auth(endpoint, None, reader, writer).await
}

/// Blocking entrypoint suitable for `HiFiShifter --mcp-stdio` CLI invocation.
pub fn run_blocking_stdio_bridge(endpoint: &str, auth_token: Option<&str>) -> Result<(), String> {
    run_stdio_runtime(async {
        let stdin = tokio::io::stdin();
        let stdout = tokio::io::stdout();
        proxy_stdio_streams_with_auth(endpoint, auth_token, stdin, stdout).await
    })
}

/// Blocking stdio entrypoint for `HiFiShifter --mcp-stdio --mcp-target=<id>`.
pub fn run_blocking_stdio_bridge_with_target(
    endpoint: &str,
    auth_token: Option<&str>,
    target_id: Option<&str>,
) -> Result<(), String> {
    run_stdio_runtime(async {
        let stdin = tokio::io::stdin();
        let stdout = tokio::io::stdout();
        proxy_stdio_streams_with_auth_and_target(endpoint, auth_token, target_id, stdin, stdout)
            .await
    })
}

/// Blocking stdio entrypoint for `HiFiShifter --mcp-stdio --mcp-plugin`.
pub fn run_blocking_stdio_bridge_with_reconnect(
    endpoint: &str,
    auth_token: Option<&str>,
    target_id: Option<&str>,
    reconnect: Option<ReconnectResolver>,
) -> Result<(), String> {
    run_blocking_stdio_bridge_with_watch(endpoint, auth_token, target_id, reconnect, None)
}

/// Blocking stdio entrypoint with the optional discovery-lease watchdog.
/// This is what both the App compatibility bridge and the plug-in's
/// `hfs-mcp-bridge` binary use for lease-resolved endpoints.
pub fn run_blocking_stdio_bridge_with_watch(
    endpoint: &str,
    auth_token: Option<&str>,
    target_id: Option<&str>,
    reconnect: Option<ReconnectResolver>,
    lease_watch: Option<LeaseWatchdog>,
) -> Result<(), String> {
    run_stdio_runtime(async {
        let stdin = tokio::io::stdin();
        let stdout = tokio::io::stdout();
        proxy_stdio_streams_with_watch(
            endpoint,
            auth_token,
            target_id,
            reconnect,
            lease_watch,
            stdin,
            stdout,
        )
        .await
    })
}

/// Run a blocking stdio bridge future on a current-thread runtime and detach
/// the runtime afterwards.
///
/// `tokio::io::stdin` uses an ordinary blocking read on a separate thread that
/// cannot be cancelled. The lease watchdog deliberately ends the bridge while
/// stdin is still open; dropping the runtime normally would wait for that read
/// forever and the process would never exit. These entrypoints are
/// process-lifetime CLI bridges, so detaching the runtime is the right
/// shutdown here.
fn run_stdio_runtime<F>(future: F) -> Result<(), String>
where
    F: std::future::Future<Output = Result<(), String>>,
{
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()
        .map_err(|error| error.to_string())?;
    let result = rt.block_on(future);
    rt.shutdown_background();
    result
}

fn extract_json_rpc_line(raw: &str) -> String {
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(raw.trim()) {
        return serde_json::to_string(&value).unwrap_or_default();
    }
    for line in raw.lines() {
        if let Some(data) = line.strip_prefix("data:") {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(data.trim()) {
                if value.get("result").is_some() || value.get("error").is_some() {
                    return serde_json::to_string(&value).unwrap_or_default();
                }
            }
        }
    }
    String::new()
}

fn decode_chunked(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < bytes.len() {
        let Some(relative_end) = input[pos..].find("\r\n") else {
            break;
        };
        let size_hex = input[pos..pos + relative_end]
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let Ok(size) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        pos += relative_end + 2;
        if size == 0 || pos + size > bytes.len() {
            break;
        }
        out.extend_from_slice(&bytes[pos..pos + size]);
        pos += size + 2;
    }
    String::from_utf8_lossy(&out).into_owned()
}
