use hifishifter_mcp::{
    stdio::{proxy_stdio_streams, proxy_stdio_streams_with_auth},
    EditorBackend, EditorRequest,
};
use serde_json::{json, Value};
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_util::sync::CancellationToken;

type Records = Arc<Mutex<Vec<(Option<String>, Value)>>>;

#[derive(Default)]
struct DummyBackend;
impl EditorBackend for DummyBackend {
    fn execute(&self, _request: EditorRequest) -> Pin<Box<dyn Future<Output = Value> + Send>> {
        Box::pin(async { json!({"ok": true, "revision": "rev-test"}) })
    }
}

fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer.windows(4).position(|window| window == b"\r\n\r\n")
}

async fn read_request(socket: &mut tokio::net::TcpStream) -> Option<(String, Value)> {
    let mut buffer = Vec::new();
    let header_end = loop {
        if let Some(position) = find_header_end(&buffer) {
            break position;
        }
        let mut chunk = [0u8; 4096];
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 || buffer.len() > 1_000_000 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
    };
    let headers = String::from_utf8_lossy(&buffer[..header_end]).into_owned();
    let content_length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    let body_start = header_end + 4;
    while buffer.len() < body_start + content_length {
        let mut chunk = [0u8; 4096];
        let read = socket.read(&mut chunk).await.ok()?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    let body = serde_json::from_slice(
        &buffer[body_start..(body_start + content_length).min(buffer.len())],
    )
    .ok()?;
    Some((headers, body))
}

async fn start_mock_server() -> (String, Records) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let records: Records = Arc::new(Mutex::new(Vec::new()));
    let records_for_server = records.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let records = records_for_server.clone();
            tokio::spawn(async move {
                let Some((headers, body)) = read_request(&mut socket).await else {
                    return;
                };
                let header_version = headers.lines().find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("mcp-protocol-version")
                        .then(|| value.trim().to_owned())
                });
                let method = body
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                records.lock().unwrap().push((header_version, body.clone()));
                if body.get("id").is_none() {
                    let response =
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = socket.write_all(response.as_bytes()).await;
                    return;
                }
                let result = if method == "initialize" {
                    // Simulate a server that negotiates a newer version than
                    // the client proposed.
                    json!({
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "serverInfo": { "name": "probe", "version": "1" }
                    })
                } else if method == "tools/list" {
                    json!({ "tools": [] })
                } else {
                    json!({})
                };
                let body = json!({
                    "jsonrpc": "2.0",
                    "id": body.get("id").cloned().unwrap_or(Value::Null),
                    "result": result,
                })
                .to_string();
                let session = if method == "initialize" {
                    "Mcp-Session-Id: probe-session\r\n"
                } else {
                    ""
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{session}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
            });
        }
    });
    (format!("http://{address}/mcp"), records)
}

fn initialize(version: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": version,
            "capabilities": {},
            "clientInfo": { "name": "stdio-test", "version": "1.0" }
        }
    })
}

fn response_values(output: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(output)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[tokio::test]
async fn initialize_header_matches_body_and_later_requests_use_negotiated_version() {
    let (endpoint, records) = start_mock_server().await;
    let input = [
        initialize("2025-06-18"),
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "hfs_get_context",
                "arguments": {},
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28"
                }
            }
        }),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";
    let mut output = Vec::new();
    proxy_stdio_streams(
        &endpoint,
        std::io::Cursor::new(input.into_bytes()),
        &mut output,
    )
    .await
    .unwrap();

    let records = records.lock().unwrap();
    assert_eq!(records.len(), 4);
    assert_eq!(records[0].1["method"], "initialize");
    assert_eq!(records[0].1["params"]["protocolVersion"], "2025-06-18");
    assert_eq!(
        records[0].0.as_deref(),
        Some("2025-06-18"),
        "initialize header must mirror params.protocolVersion"
    );
    assert_eq!(records[1].1["method"], "notifications/initialized");
    assert_eq!(
        records[1].0.as_deref(),
        Some("2025-11-25"),
        "notifications must use the server-negotiated version"
    );
    assert_eq!(records[2].1["method"], "tools/list");
    assert_eq!(records[2].0.as_deref(), Some("2025-11-25"));
    assert_eq!(records[3].1["method"], "tools/call");
    assert_eq!(
        records[3].0.as_deref(),
        Some("2026-07-28"),
        "modern per-request metadata version takes precedence"
    );

    let responses = response_values(&output);
    assert_eq!(responses.len(), 3);
    assert_eq!(responses[0]["result"]["protocolVersion"], "2025-11-25");
    assert!(responses[1]["result"]["tools"].is_array());
}

#[tokio::test]
async fn stdio_bridge_negotiates_older_protocol_version_with_real_http_server() {
    let (listener, address) = hifishifter_mcp::server::bind_local(0).unwrap();
    let cancel = CancellationToken::new();
    let server_cancel = cancel.clone();
    let auth = hifishifter_mcp::server::ServerAuth::new("stdio-test-token");
    tokio::spawn(async move {
        hifishifter_mcp::server::serve(listener, Arc::new(DummyBackend), auth, server_cancel)
            .await
            .unwrap();
    });
    let endpoint = format!("http://{address}/mcp");
    let input = [
        initialize("2025-06-18"),
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";
    let mut output = Vec::new();
    proxy_stdio_streams_with_auth(
        &endpoint,
        Some("stdio-test-token"),
        std::io::Cursor::new(input.into_bytes()),
        &mut output,
    )
    .await
    .unwrap();
    cancel.cancel();

    let responses = response_values(&output);
    assert_eq!(responses.len(), 2, "{output:?}");
    assert!(
        responses[0]["result"].is_object(),
        "initialize with 2025-06-18 must not be rejected: {}",
        responses[0]
    );
    assert_eq!(responses[0]["result"]["protocolVersion"], "2025-06-18");
    assert!(
        responses[1]["result"]["tools"].is_array(),
        "tools/list after version negotiation failed: {}",
        responses[1]
    );
}

/// Minimal stand-in for the plug-in Hub's per-session target binding.
#[derive(Default)]
struct TargetBindingBackend {
    bindings: Arc<Mutex<std::collections::HashMap<String, String>>>,
    use_target_calls: Arc<Mutex<usize>>,
    context_calls: Arc<Mutex<usize>>,
}

impl EditorBackend for TargetBindingBackend {
    fn execute(&self, request: EditorRequest) -> Pin<Box<dyn Future<Output = Value> + Send>> {
        self.execute_for_session("", CancellationToken::new(), request)
    }

    fn execute_for_session(
        &self,
        session_id: &str,
        _cancel: CancellationToken,
        request: EditorRequest,
    ) -> Pin<Box<dyn Future<Output = Value> + Send>> {
        let session_id = session_id.to_owned();
        let bindings = self.bindings.clone();
        let use_target_calls = self.use_target_calls.clone();
        let context_calls = self.context_calls.clone();
        Box::pin(async move {
            match request {
                EditorRequest::UseTarget(request) => {
                    *use_target_calls.lock().unwrap() += 1;
                    match request.target_id {
                        Some(target_id) if target_id == "doc:1:7" => {
                            bindings
                                .lock()
                                .unwrap()
                                .insert(session_id, target_id.clone());
                            json!({"ok": true, "bound_target_id": target_id})
                        }
                        other => json!({
                            "ok": false,
                            "code": "MCP_TARGET_GONE",
                            "message": "target is gone",
                            "details": {
                                "available_target_ids": ["doc:1:7"],
                                "requested_target_id": other
                            }
                        }),
                    }
                }
                EditorRequest::Context => {
                    *context_calls.lock().unwrap() += 1;
                    match bindings.lock().unwrap().get(&session_id) {
                        Some(target_id) => json!({"ok": true, "target_id": target_id}),
                        None => json!({
                            "ok": false,
                            "code": "MCP_TARGET_REQUIRED",
                            "message": "no target bound"
                        }),
                    }
                }
                _ => json!({"ok": true}),
            }
        })
    }
}

async fn start_target_binding_server(
    backend: Arc<TargetBindingBackend>,
) -> (String, CancellationToken) {
    let (listener, address) = hifishifter_mcp::server::bind_local(0).unwrap();
    let cancel = CancellationToken::new();
    let server_cancel = cancel.clone();
    let auth = hifishifter_mcp::server::ServerAuth::new("stdio-target-token");
    tokio::spawn(async move {
        hifishifter_mcp::server::serve(listener, backend, auth, server_cancel)
            .await
            .unwrap();
    });
    (format!("http://{address}/mcp"), cancel)
}

fn context_call(id: u64) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": { "name": "hfs_get_context", "arguments": {} }
    })
}

#[tokio::test]
async fn mcp_target_binds_the_stdio_session_before_forwarding_later_calls() {
    let backend = Arc::new(TargetBindingBackend::default());
    let (endpoint, cancel) = start_target_binding_server(backend.clone()).await;
    let input = [
        initialize("2025-11-25"),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        context_call(2),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";
    let mut output = Vec::new();
    hifishifter_mcp::stdio::proxy_stdio_streams_with_auth_and_target(
        &endpoint,
        Some("stdio-target-token"),
        Some("doc:1:7"),
        std::io::Cursor::new(input.into_bytes()),
        &mut output,
    )
    .await
    .unwrap();
    cancel.cancel();

    let responses = response_values(&output);
    assert_eq!(responses.len(), 2, "{output:?}");
    assert_eq!(responses[0]["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(
        responses[1]["result"]["structuredContent"]["target_id"], "doc:1:7",
        "hfs_get_context must see the target bound by --mcp-target: {output:?}"
    );
    assert_eq!(*backend.use_target_calls.lock().unwrap(), 1);
    assert_eq!(*backend.context_calls.lock().unwrap(), 1);
    assert_eq!(backend.bindings.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn mcp_target_binding_failure_fails_initialize_and_never_forwards_unbound() {
    let backend = Arc::new(TargetBindingBackend::default());
    let (endpoint, cancel) = start_target_binding_server(backend.clone()).await;
    let input = [
        initialize("2025-11-25"),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        context_call(2),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";
    let mut output = Vec::new();
    hifishifter_mcp::stdio::proxy_stdio_streams_with_auth_and_target(
        &endpoint,
        Some("stdio-target-token"),
        Some("doc:1:999"),
        std::io::Cursor::new(input.into_bytes()),
        &mut output,
    )
    .await
    .unwrap();
    cancel.cancel();

    let responses = response_values(&output);
    assert_eq!(responses.len(), 2, "{output:?}");
    assert_eq!(responses[0]["error"]["data"]["code"], "MCP_TARGET_GONE");
    assert_eq!(responses[1]["error"]["data"]["code"], "MCP_TARGET_GONE");
    assert_eq!(*backend.use_target_calls.lock().unwrap(), 1);
    assert_eq!(
        *backend.context_calls.lock().unwrap(),
        0,
        "after a failed bind the bridge must not forward unbound requests"
    );
}

/// --mcp-plugin without an explicit target may re-resolve the unique live
/// host/target after the previous session was lost (host restart). An
/// explicit --mcp-target never supplies a reconnect resolver.
#[tokio::test]
async fn mcp_plugin_reconnect_re_resolves_after_a_lost_session() {
    use hifishifter_mcp::stdio::{
        proxy_stdio_streams_with_auth_target_and_reconnect, ReconnectTarget,
    };

    let backend = Arc::new(TargetBindingBackend::default());
    let (endpoint_b, cancel_b) = start_target_binding_server(backend.clone()).await;

    // Flaky first server: answers initialize and the internal hfs_use_target
    // bind, then loses the session (404) for the next call.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let mut tool_calls = 0usize;
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let Some((_, body)) = read_request(&mut socket).await else {
                continue;
            };
            let method = body
                .get("method")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let id = body.get("id").cloned().unwrap_or(Value::Null);
            if method == "initialize" {
                let result = json!({
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "serverInfo": { "name": "probe", "version": "1" }
                });
                let response_body = json!({"jsonrpc":"2.0","id":id,"result":result}).to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: stale-session\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                    response_body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
            } else if method.starts_with("notifications/") {
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
            } else if method == "tools/call" && tool_calls == 0 {
                tool_calls += 1;
                let result = json!({"structuredContent": {"ok": true}, "isError": false});
                let response_body = json!({"jsonrpc":"2.0","id":id,"result":result}).to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                    response_body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
            } else {
                let _ = socket
                    .write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
            }
        }
    });

    let resolved_calls = Arc::new(Mutex::new(0usize));
    let resolved_calls_for_resolver = resolved_calls.clone();
    let endpoint_b_for_resolver = endpoint_b.clone();
    let resolver: hifishifter_mcp::stdio::ReconnectResolver = Arc::new(move || {
        *resolved_calls_for_resolver.lock().unwrap() += 1;
        Ok(ReconnectTarget {
            endpoint: endpoint_b_for_resolver.clone(),
            auth_token: Some("stdio-target-token".into()),
            target_id: Some("doc:1:7".into()),
        })
    });

    let input = [
        initialize("2025-11-25"),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        context_call(2),
    ]
    .into_iter()
    .map(|value| value.to_string())
    .collect::<Vec<_>>()
    .join("\n")
        + "\n";
    let mut output = Vec::new();
    proxy_stdio_streams_with_auth_target_and_reconnect(
        &format!("http://{address}/mcp"),
        Some("old-token"),
        Some("doc:1:7"),
        Some(resolver),
        std::io::Cursor::new(input.into_bytes()),
        &mut output,
    )
    .await
    .unwrap();
    cancel_b.cancel();

    let responses = response_values(&output);
    assert_eq!(responses.len(), 2, "{output:?}");
    assert_eq!(
        responses[1]["result"]["structuredContent"]["target_id"], "doc:1:7",
        "the retried call must reach the re-resolved server and its target: {output:?}"
    );
    assert_eq!(*resolved_calls.lock().unwrap(), 1);
}
