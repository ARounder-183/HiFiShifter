//! Shared, surface-neutral JSON builders for the Agent access settings UI.
//!
//! The App and plug-in dialogs present the same settings with different
//! capabilities. These builders keep the status shapes that both surfaces emit
//! in one place: guide info, client configuration and the guide source enum.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Where the on-disk documentation bundle was found. The App can use a checkout
/// in debug builds; the plug-in always embeds its quick-start guide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GuideSource {
    Resource,
    Embedded,
    Repo,
    Missing,
}

impl GuideSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resource => "resource",
            Self::Embedded => "embedded",
            Self::Repo => "repo",
            Self::Missing => "missing",
        }
    }
}

/// One guide-info payload. Both surfaces fill the same fields; fields that do
/// not apply are serialized as `null` instead of being omitted so the frontend
/// has one shape to consume.
#[derive(Debug, Clone, Serialize)]
pub struct GuideInfo {
    pub ok: bool,
    pub surface: &'static str,
    pub source: GuideSource,
    pub resource_dir: Option<String>,
    pub guide_root: Option<String>,
    pub doc_path: Option<String>,
    pub api_reference_path: Option<String>,
    pub markdown: Option<String>,
    pub topics: Vec<String>,
    pub guide_version: &'static str,
    pub resource_uri: String,
    pub note: Option<String>,
}

impl GuideInfo {
    pub fn new(surface: &'static str, source: GuideSource) -> Self {
        Self {
            ok: true,
            surface,
            source,
            resource_dir: None,
            guide_root: None,
            doc_path: None,
            api_reference_path: None,
            markdown: None,
            topics: Vec::new(),
            guide_version: crate::guide::GUIDE_VERSION,
            resource_uri: format!("{}start", crate::guide::GUIDE_RESOURCE_PREFIX),
            note: None,
        }
    }

    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// A `mcpServers` entry for a Streamable HTTP endpoint. `streamable_type`
/// adds `"type": "streamable-http"` where the surface's existing clients
/// expect it (the plug-in); the App keeps its historical URL-only shape.
pub fn http_client_config(
    server_name: &str,
    endpoint: &str,
    bearer_token: Option<&str>,
    streamable_type: bool,
) -> Value {
    let mut server = Map::new();
    if streamable_type {
        server.insert("type".to_owned(), json!("streamable-http"));
    }
    server.insert("url".to_owned(), json!(endpoint));
    if let Some(token) = bearer_token {
        server.insert(
            "headers".to_owned(),
            json!({ "Authorization": format!("Bearer {token}") }),
        );
    }
    let mut servers = Map::new();
    servers.insert(server_name.to_owned(), Value::Object(server));
    json!({ "mcpServers": servers })
}

/// A `mcpServers` entry for the `--mcp-stdio` bridge.
pub fn stdio_client_config(server_name: &str, command: &str, args: &[&str]) -> Value {
    let mut server = Map::new();
    server.insert("command".to_owned(), json!(command));
    server.insert("args".to_owned(), json!(args));
    let mut servers = Map::new();
    servers.insert(server_name.to_owned(), Value::Object(server));
    json!({ "mcpServers": servers })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_source_serializes_to_the_public_strings() {
        assert_eq!(serde_json::to_value(GuideSource::Resource).unwrap(), "resource");
        assert_eq!(serde_json::to_value(GuideSource::Embedded).unwrap(), "embedded");
        assert_eq!(serde_json::to_value(GuideSource::Repo).unwrap(), "repo");
        assert_eq!(serde_json::to_value(GuideSource::Missing).unwrap(), "missing");
    }

    #[test]
    fn client_config_builders_keep_the_server_name_and_auth_shape() {
        let http = http_client_config("HiFiShifter", "http://127.0.0.1:1/mcp", Some("abc"), false);
        assert_eq!(http["mcpServers"]["HiFiShifter"]["url"], "http://127.0.0.1:1/mcp");
        assert_eq!(
            http["mcpServers"]["HiFiShifter"]["headers"]["Authorization"],
            "Bearer abc"
        );
        assert!(http["mcpServers"]["HiFiShifter"].get("type").is_none());

        let plugin = http_client_config("HiFiShifter-Plugin", "http://127.0.0.1:2/mcp", Some("t"), true);
        assert_eq!(plugin["mcpServers"]["HiFiShifter-Plugin"]["type"], "streamable-http");

        let stdio = stdio_client_config("HiFiShifter-Plugin", "C:/HiFiShifter.exe", &["--mcp-stdio", "--mcp-plugin"]);
        assert_eq!(stdio["mcpServers"]["HiFiShifter-Plugin"]["args"][1], "--mcp-plugin");
    }
}
