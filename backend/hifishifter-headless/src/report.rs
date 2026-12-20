//! CLI output envelope and exit-code mapping.

use serde_json::{json, Value};

pub const HEADLESS_SCHEMA: &str = "hfs-headless/1";

/// Successful CLI envelope.
pub fn ok(command: &str, project: Option<&Value>, result: Value, elapsed_ms: u64) -> Value {
    json!({
        "schema": HEADLESS_SCHEMA,
        "ok": true,
        "command": command,
        "project": project.cloned().unwrap_or(Value::Null),
        "result": result,
        "warnings": [],
        "elapsed_ms": elapsed_ms,
    })
}

/// Failure CLI envelope.
pub fn err(command: &str, code: &str, message: &str, details: Value) -> Value {
    json!({
        "schema": HEADLESS_SCHEMA,
        "ok": false,
        "command": command,
        "code": code,
        "message": message,
        "details": details,
        "warnings": [],
    })
}

/// Coarse exit-code classification (scripts should still inspect `ok`/`code`).
pub fn exit_code_for(code: Option<&str>) -> i32 {
    match code.unwrap_or("") {
        "" => 0,
        "REVISION_CONFLICT" | "IDEMPOTENCY_CONFLICT" | "MCP_OVERWRITE_DENIED" | "OUTPUT_EXISTS"
        | "PROJECT_VERSION_TOO_NEW" | "PROJECT_DIRTY" => 4,
        "TRACK_NOT_FOUND" | "CLIP_NOT_FOUND" | "TAKE_NOT_FOUND" | "PHRASE_NOT_FOUND"
        | "CANDIDATE_NOT_FOUND" => 5,
        "MCP_HOST_CAPABILITY_UNAVAILABLE" => 7,
        _ => 1,
    }
}

/// Pull `code`/`message`/`details` out of a shared-executor failure Value.
pub fn failure_parts(value: &Value) -> (String, String, Value) {
    let code = value
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("INTERNAL_ERROR")
        .to_string();
    let message = value
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("headless request failed")
        .to_string();
    let details = value.get("details").cloned().unwrap_or(Value::Null);
    (code, message, details)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_are_coarse_classes() {
        assert_eq!(exit_code_for(None), 0);
        assert_eq!(exit_code_for(Some("REVISION_CONFLICT")), 4);
        assert_eq!(exit_code_for(Some("MCP_OVERWRITE_DENIED")), 4);
        assert_eq!(exit_code_for(Some("OUTPUT_EXISTS")), 4);
        assert_eq!(exit_code_for(Some("CLIP_NOT_FOUND")), 5);
        assert_eq!(exit_code_for(Some("MCP_HOST_CAPABILITY_UNAVAILABLE")), 7);
        assert_eq!(exit_code_for(Some("INVALID_ARGUMENT")), 1);
    }

    #[test]
    fn ok_envelope_has_stable_schema() {
        let value = ok("query", None, json!({ "ok": true }), 3);
        assert_eq!(value["schema"], "hfs-headless/1");
        assert_eq!(value["ok"], true);
        assert_eq!(value["command"], "query");
        assert_eq!(value["elapsed_ms"], 3);
    }
}
