use hifishifter_mcp::{EditorBackend, EditorRequest};
use serde_json::{json, Value};
use std::{
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio_util::sync::CancellationToken;

#[derive(Default)]
struct Backend {
    calls: Mutex<usize>,
}
impl EditorBackend for Backend {
    fn execute(&self, request: EditorRequest) -> Pin<Box<dyn Future<Output = Value> + Send>> {
        *self.calls.lock().unwrap() += 1;
        Box::pin(async move {
            match request {
                EditorRequest::Context => json!({"ok":true,"revision":"visible-project-7"}),
                _ => json!({"ok":false,"code":"REVISION_CONFLICT"}),
            }
        })
    }
}

struct TestServer {
    url: String,
    port: u16,
    backend: Arc<Backend>,
    stop: CancellationToken,
    token: Option<String>,
}

impl TestServer {
    async fn start() -> Self {
        Self::start_with_auth(
            hifishifter_mcp::server::ServerAuth::generate().expect("test token"),
        )
        .await
    }

    async fn start_without_auth() -> Self {
        Self::start_with_auth(hifishifter_mcp::server::ServerAuth::disabled()).await
    }

    async fn start_with_auth(auth: hifishifter_mcp::server::ServerAuth) -> Self {
        let (listener, address) = hifishifter_mcp::server::bind_local(0).unwrap();
        let url = format!("http://{address}/mcp");
        let backend = Arc::new(Backend::default());
        let stop = CancellationToken::new();
        let token = auth.is_required().then(|| auth.token().to_owned());
        let backend2 = backend.clone();
        let stop2 = stop.clone();
        tokio::spawn(async move {
            hifishifter_mcp::server::serve(listener, backend2, auth, stop2)
                .await
                .unwrap();
        });
        Self {
            url,
            port: address.port(),
            backend,
            stop,
            token,
        }
    }

    fn bearer(&self) -> String {
        format!("Bearer {}", self.token.as_deref().unwrap_or(""))
    }

    async fn post_authorized(&self, body: Value, session: Option<&str>) -> reqwest::Response {
        let mut request = reqwest::Client::new()
            .post(&self.url)
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", "2025-11-25")
            .header("Authorization", self.bearer())
            .json(&body);
        if let Some(session) = session {
            request = request.header("Mcp-Session-Id", session);
        }
        request.send().await.unwrap()
    }

    async fn post_unauthenticated(&self, body: Value, session: Option<&str>) -> reqwest::Response {
        let mut request = reqwest::Client::new()
            .post(&self.url)
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", "2025-11-25")
            .json(&body);
        if let Some(session) = session {
            request = request.header("Mcp-Session-Id", session);
        }
        request.send().await.unwrap()
    }
}

fn rpc(method: &str, params: Value) -> Value {
    json!({"jsonrpc":"2.0","id":1,"method":method,"params":params})
}

#[test]
fn occupied_configured_port_is_reported_instead_of_silently_using_a_random_port() {
    let (_listener, address) = hifishifter_mcp::server::bind_local(0).unwrap();
    assert!(hifishifter_mcp::server::bind_local(address.port()).is_err());
    assert_eq!(hifishifter_mcp::server::LOCAL_PORT, 39393);
}

async fn decode(response: reqwest::Response) -> Value {
    let status = response.status();
    let text = response.text().await.unwrap();
    if let Ok(value) = serde_json::from_str(&text) {
        return value;
    }
    for line in text.lines() {
        if let Some(data) = line.strip_prefix("data:") {
            if let Ok(value) = serde_json::from_str::<Value>(data.trim()) {
                if value.get("result").is_some() || value.get("error").is_some() {
                    return value;
                }
            }
        }
    }
    panic!("Expected a JSON or SSE JSON-RPC response; HTTP {status}: {text}");
}

#[tokio::test]
async fn local_endpoint_requires_bearer_token_and_rejects_foreign_origins() {
    let server = TestServer::start().await;
    // No token → 401 with WWW-Authenticate; never reaches the editor.
    let missing = reqwest::Client::new()
        .post(&server.url)
        .header("Accept", "application/json, text/event-stream")
        .json(&rpc("tools/list", json!({})))
        .send()
        .await
        .unwrap();
    assert_eq!(missing.status(), 401);
    assert_eq!(missing.headers().get("www-authenticate").unwrap(), "Bearer");
    let body: Value = missing.json().await.unwrap();
    assert_eq!(body["code"], "MCP_UNAUTHORIZED", "{body}");
    assert_eq!(*server.backend.calls.lock().unwrap(), 0);

    // Wrong token → 401 as well.
    let wrong = reqwest::Client::new()
        .post(&server.url)
        .header("Authorization", "Bearer not-the-token")
        .header("Accept", "application/json, text/event-stream")
        .json(&rpc("tools/list", json!({})))
        .send()
        .await
        .unwrap();
    assert_eq!(wrong.status(), 401);

    // A valid token does not bypass the Origin ban.
    let browser = reqwest::Client::new()
        .post(&server.url)
        .header("Authorization", server.bearer())
        .header("Origin", "https://example.com")
        .json(&rpc("tools/list", json!({})))
        .send()
        .await
        .unwrap();
    assert_eq!(browser.status(), 403);
    let body: Value = browser.json().await.unwrap();
    assert_eq!(body["code"], "MCP_FORBIDDEN", "{body}");
    assert_eq!(*server.backend.calls.lock().unwrap(), 0);
    server.stop.cancel();
}

#[tokio::test]
async fn optional_token_mode_allows_requests_without_authorization_but_keeps_host_origin_guards() {
    let server = TestServer::start_without_auth().await;
    let response = server
        .post_unauthenticated(
            rpc(
                "initialize",
                json!({"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"no-token-client","version":"1"}}),
            ),
            None,
        )
        .await;
    assert!(response.status().is_success(), "{}", response.status());
    let session = response
        .headers()
        .get("mcp-session-id")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let init = decode(response).await;
    assert!(init["result"].is_object(), "{init}");

    let response = server
        .post_unauthenticated(
            json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
            session.as_deref(),
        )
        .await;
    assert!(response.status().is_success());
    let listed = decode(
        server
            .post_unauthenticated(rpc("tools/list", json!({})), session.as_deref())
            .await,
    )
    .await;
    assert!(listed["result"]["tools"].is_array(), "{listed}");

    // Optional token mode must never weaken the browser/DNS-rebinding guards.
    let browser = reqwest::Client::new()
        .post(&server.url)
        .header("Origin", "https://example.com")
        .json(&rpc("tools/list", json!({})))
        .send()
        .await
        .unwrap();
    assert_eq!(browser.status(), 403);
    let body: Value = browser.json().await.unwrap();
    assert_eq!(body["code"], "MCP_FORBIDDEN", "{body}");
    server.stop.cancel();
}

#[tokio::test]
async fn real_mcp_handshake_lists_typed_tools_and_returns_structured_domain_errors() {
    let server = TestServer::start().await;
    let response = server
        .post_authorized(
            rpc(
                "initialize",
                json!({"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test-agent","version":"1"}}),
            ),
            None,
        )
        .await;
    assert!(response.status().is_success(), "{}", response.status());
    let session = response
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let init = decode(response).await;
    assert!(init["result"].is_object(), "{init}");
    let initialized = json!({"jsonrpc":"2.0","method":"notifications/initialized"});
    let response = server
        .post_authorized(initialized, session.as_deref())
        .await;
    assert!(response.status().is_success());
    let listed = decode(
        server
            .post_authorized(rpc("tools/list", json!({})), session.as_deref())
            .await,
    )
    .await;
    let tools = listed["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 25, "{listed}");
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    assert!(names.contains(&"hfs_list_targets"), "{listed}");
    assert!(names.contains(&"hfs_use_target"), "{listed}");
    let edit = tools.iter().find(|t| t["name"] == "hfs_edit").unwrap();
    assert!(edit["inputSchema"]
        .to_string()
        .contains("expected_revision"));
    assert!(edit["inputSchema"].to_string().contains("set_static"));
    assert!(edit.get("title").is_some(), "tools carry a title: {edit}");
    assert!(
        edit["annotations"].is_object(),
        "tools carry annotations: {edit}"
    );
    let context = decode(
        server
            .post_authorized(
                rpc(
                    "tools/call",
                    json!({"name":"hfs_get_context","arguments":{}}),
                ),
                session.as_deref(),
            )
            .await,
    )
    .await;
    assert_eq!(
        context["result"]["structuredContent"]["revision"],
        "visible-project-7"
    );
    let error = decode(
        server
            .post_authorized(
                rpc(
                    "tools/call",
                    json!({"name":"hfs_history","arguments":{"expected_revision":"old","action":"undo"}}),
                ),
                session.as_deref(),
            )
            .await,
    )
    .await;
    assert_eq!(error["result"]["isError"], true);
    assert_eq!(
        error["result"]["structuredContent"]["code"],
        "REVISION_CONFLICT"
    );
    assert_eq!(*server.backend.calls.lock().unwrap(), 2);
    server.stop.cancel();
}

#[tokio::test]
async fn invalid_tool_arguments_never_reach_the_editor() {
    let server = TestServer::start().await;
    // Modern stateless calls carry their own metadata. Legacy initialize is tested above.
    let body = rpc(
        "tools/call",
        json!({"name":"hfs_edit","arguments":{"operations":[]},"_meta":{
            "io.modelcontextprotocol/protocolVersion":"2026-07-28",
            "io.modelcontextprotocol/clientInfo":{"name":"test-agent","version":"1"},
            "io.modelcontextprotocol/clientCapabilities":{}
        }}),
    );
    let response = reqwest::Client::new()
        .post(&server.url)
        .header("Accept", "application/json, text/event-stream")
        .header("MCP-Protocol-Version", "2026-07-28")
        .header("Mcp-Method", "tools/call")
        .header("Mcp-Name", "hfs_edit")
        .header("Authorization", server.bearer())
        .json(&body)
        .send()
        .await
        .unwrap();
    let value: Value = response.json().await.unwrap();
    assert!(
        value["error"].is_object() || value["result"]["isError"] == true,
        "{value}"
    );
    assert_eq!(*server.backend.calls.lock().unwrap(), 0);
    server.stop.cancel();
}

#[tokio::test]
async fn modern_stateless_client_can_call_the_visible_project_without_initialization() {
    let server = TestServer::start().await;
    let body = rpc(
        "tools/call",
        json!({"name":"hfs_get_context","arguments":{},"_meta":{
            "io.modelcontextprotocol/protocolVersion":"2026-07-28",
            "io.modelcontextprotocol/clientInfo":{"name":"modern-agent","version":"1"},
            "io.modelcontextprotocol/clientCapabilities":{}
        }}),
    );
    let response = reqwest::Client::new()
        .post(&server.url)
        .header("Accept", "application/json, text/event-stream")
        .header("MCP-Protocol-Version", "2026-07-28")
        .header("Mcp-Method", "tools/call")
        .header("Mcp-Name", "hfs_get_context")
        .header("Authorization", server.bearer())
        .json(&body)
        .send()
        .await
        .unwrap();
    let value = decode(response).await;
    assert_eq!(
        value["result"]["structuredContent"]["revision"], "visible-project-7",
        "{value}"
    );
    assert_eq!(*server.backend.calls.lock().unwrap(), 1);
    server.stop.cancel();
}

#[tokio::test]
async fn discovery_steers_auto_negotiating_clients_to_the_session_protocol() {
    let server = TestServer::start().await;
    let body = rpc(
        "server/discover",
        json!({"_meta":{
            "io.modelcontextprotocol/protocolVersion":"2026-07-28",
            "io.modelcontextprotocol/clientInfo":{"name":"auto-agent","version":"1"},
            "io.modelcontextprotocol/clientCapabilities":{}
        }}),
    );
    let response = reqwest::Client::new()
        .post(&server.url)
        .header("Accept", "application/json, text/event-stream")
        .header("MCP-Protocol-Version", "2026-07-28")
        .header("Mcp-Method", "server/discover")
        .header("Authorization", server.bearer())
        .json(&body)
        .send()
        .await
        .unwrap();
    let value = decode(response).await;
    let versions = value["result"]["supportedVersions"]
        .as_array()
        .expect("supportedVersions");
    assert!(versions.iter().any(|v| v == "2025-11-25"), "{value}");
    assert!(!versions.iter().any(|v| v == "2026-07-28"), "{value}");
    server.stop.cancel();
}

async fn blocking_probe(port: u16, token: Option<String>) -> Value {
    tokio::task::spawn_blocking(move || {
        hifishifter_mcp::server::probe_local_initialize(
            port,
            token.as_deref(),
            Duration::from_secs(3),
        )
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn connection_probe_initializes_and_closes_its_session() {
    let server = TestServer::start().await;
    let token = server.token.clone().unwrap();
    for attempt in 0..40 {
        let result = blocking_probe(server.port, Some(token.clone())).await;
        assert_eq!(result["ok"], true, "attempt {attempt}: {result}");
        assert_eq!(result["server_name"], "HiFiShifter");
        assert_eq!(result["session_id_present"], true);
        assert_eq!(
            result["session_closed"], true,
            "attempt {attempt}: {result}"
        );
    }
    server.stop.cancel();
}

#[tokio::test]
async fn connection_probe_reports_auth_and_foreign_server_failures() {
    let server = TestServer::start().await;
    let denied = blocking_probe(server.port, Some("not-the-token".to_owned())).await;
    assert_eq!(denied["ok"], false, "{denied}");
    assert_eq!(denied["code"], "MCP_UNAUTHORIZED");

    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buffer = [0u8; 4096];
            let _ = stream.read(&mut buffer);
            let body = r#"{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-11-25","serverInfo":{"name":"Not-HiFiShifter","version":"1"}}}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
        }
    });
    let foreign = blocking_probe(address.port(), None).await;
    assert_eq!(foreign["ok"], false, "{foreign}");
    assert_eq!(foreign["code"], "MCP_CONNECT_FAILED");
    assert!(foreign["message"]
        .as_str()
        .unwrap()
        .contains("did not identify itself as HiFiShifter"));
    server.stop.cancel();
}
