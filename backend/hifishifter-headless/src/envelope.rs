//! The single `hfs-headless/1` output envelope, exit-code classes and error hints.
//!
//! Every CLI command that emits JSON goes through this module. Keeping the
//! success and failure shapes in one place is what makes `jq .result` and
//! `if ok` reliable for scripts.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const HEADLESS_SCHEMA: &str = "hfs-headless/1";

/// One warning attached to a success envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Warning {
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

impl Warning {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self { code: code.into(), message: message.into(), path: None }
    }

    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }
}

/// The project context carried by a success envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectBrief {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub revision: String,
}

impl ProjectBrief {
    pub fn new(path: Option<String>, revision: impl Into<String>) -> Self {
        Self { path, revision: revision.into() }
    }
}

/// Closed exit-code classes (0-8). Scripts branch on `ok`/`code`; the exit
/// code is the coarse classification documented in `docs/headless-cli.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ExitClass {
    Success = 0,
    Runtime = 1,
    Usage = 2,
    Validation = 3,
    Precondition = 4,
    NotFound = 5,
    BatchPartial = 6,
    Unsupported = 7,
    Internal = 8,
}

impl ExitClass {
    pub const fn code(self) -> i32 {
        self as i32
    }
}

/// Successful CLI envelope (A1).
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct SuccessEnvelope {
    pub schema: &'static str,
    pub ok: bool,
    pub command: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<ProjectBrief>,
    pub result: Value,
    pub warnings: Vec<Warning>,
    pub elapsed_ms: u64,
}

/// Failure CLI envelope (A1).
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct FailureEnvelope {
    pub schema: &'static str,
    pub ok: bool,
    pub command: String,
    pub code: String,
    pub message: String,
    pub details: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
    /// Some commands (validate, verify) keep their report alongside the failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    pub warnings: Vec<Warning>,
    pub elapsed_ms: u64,
}

impl SuccessEnvelope {
    pub fn into_value(self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

impl FailureEnvelope {
    pub fn into_value(self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Build a success envelope value. `project` is omitted when there is no
/// project context (describe, validate before open, ...).
pub fn success(
    command: &str,
    project: Option<ProjectBrief>,
    result: Value,
    elapsed_ms: u64,
) -> Value {
    success_with_warnings(command, project, result, Vec::new(), elapsed_ms)
}

pub fn success_with_warnings(
    command: &str,
    project: Option<ProjectBrief>,
    result: Value,
    warnings: Vec<Warning>,
    elapsed_ms: u64,
) -> Value {
    SuccessEnvelope {
        schema: HEADLESS_SCHEMA,
        ok: true,
        command: command.to_string(),
        project,
        result,
        warnings,
        elapsed_ms,
    }
    .into_value()
}

/// Build a failure envelope value. `details` is always an object.
pub fn failure(
    command: &str,
    code: &str,
    message: &str,
    details: Value,
    elapsed_ms: u64,
) -> Value {
    let details = object_or_empty(details);
    let hint = hint_from_details_and_code(&details, code);
    FailureEnvelope {
        schema: HEADLESS_SCHEMA,
        ok: false,
        command: command.to_string(),
        code: code.to_string(),
        message: message.to_string(),
        details,
        hint,
        result: None,
        warnings: Vec::new(),
        elapsed_ms,
    }
    .into_value()
}

/// Failure envelope that also carries the command report (validate, verify).
pub fn failure_with_result(
    command: &str,
    code: &str,
    message: &str,
    details: Value,
    result: Value,
    elapsed_ms: u64,
) -> Value {
    let details = object_or_empty(details);
    let hint = hint_from_details_and_code(&details, code);
    FailureEnvelope {
        schema: HEADLESS_SCHEMA,
        ok: false,
        command: command.to_string(),
        code: code.to_string(),
        message: message.to_string(),
        details,
        hint,
        result: Some(result),
        warnings: Vec::new(),
        elapsed_ms,
    }
    .into_value()
}

/// Build a failure envelope from a shared-executor failure Value
/// (`{ ok:false, code, message, details }`).
pub fn failure_from(command: &str, value: &Value, elapsed_ms: u64) -> Value {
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
    failure(command, &code, &message, details, elapsed_ms)
}

fn object_or_empty(value: Value) -> Value {
    if value.is_object() {
        value
    } else {
        json!({})
    }
}

fn hint_from_details_and_code(details: &Value, code: &str) -> Option<String> {
    if let Some(next) = details.get("next_action").and_then(Value::as_str) {
        let next = next.trim();
        if !next.is_empty() {
            return Some(next.to_string());
        }
    }
    hint_for(code).map(|text| crate::cli_i18n::translate(crate::cli_i18n::active_locale(), text))
}

/// `hint_for` rendered in the active CLI locale.
pub fn hint_for_current_locale(code: &str) -> Option<String> {
    hint_for(code).map(|text| crate::cli_i18n::translate(crate::cli_i18n::active_locale(), text))
}

/// Static one-line recovery hint per error code. The details may still carry a
/// more specific `next_action`, which always wins.
pub fn hint_for(code: &str) -> Option<&'static str> {
    Some(match code {
        "REVISION_CONFLICT" => {
            "运行 hfs query <project> --kind timeline 读取 project.revision 后重试；省略 --expected-revision 时以打开的文件为准。"
        }
        "IDEMPOTENCY_CONFLICT" => "换一个新的 --idempotency-key 后重试。",
        "INVALID_ARGUMENT" => "检查 message 与 details；运行 <command> --help 查看可接受的旗标。",
        "MCP_OVERWRITE_DENIED" => "换一个输出路径，或在 CLI 上加 --overwrite（MCP 同时需要启动参数 --allow-overwrite 与请求内 overwrite:true）。",
        "OUTPUT_EXISTS" => "目标文件已存在；确认要替换时加 --overwrite。",
        "MCP_PATH_NOT_ALLOWED" => "把路径放到 --workspace 内，或用 --allow-write 增加可写根。",
        "MCP_READ_ONLY" => "hfs mcp 默认只读；加 --allow-edit 才允许修改工程。",
        "ANALYSIS_PENDING" => "音高分析尚未完成；稍后重试，或用 hfs query --kind timeline 查看状态。",
        "MODEL_UNAVAILABLE" => "安装模型库，或用 --models-dir / HIFISHIFTER_MODELS_DIR 指定模型目录。",
        "MCP_CANCELLED" => "操作已取消（可能因 --timeout 到期）；可增大 --timeout 后重试。",
        "VALIDATION_FAILED" => "查看 result.failures / findings，修正被报告的问题后重试。",
        "PROJECT_DIRTY" => "先保存工程，或在确认放弃未保存改动后使用 discard_unsaved。",
        "PROJECT_VERSION_TOO_NEW" => "工程文件来自更新的版本；确认后再以 force 打开。",
        "MEDIA_MISSING" => "检查 input_audio / source_path 指向的文件是否存在。",
        "MCP_RESOURCE_LIMIT" => "请求超过资源上限；缩小范围（帧数、音符数、导出大小）后重试。",
        "MCP_HOST_CAPABILITY_UNAVAILABLE" => "该能力只在带 GUI 的 App MCP 里可用（headless 不支持）。",
        "EDITOR_TASK_FAILED" | "INTERNAL_ERROR" => "内部错误；把 message 与 details 报告给维护者。",
        _ => return None,
    })
}

/// Closed exit-code classification: every CLI-producible code has an explicit
/// class, everything else falls back to 1 (runtime).
pub fn class_for_code(code: &str) -> ExitClass {
    match code {
        "" => ExitClass::Success,
        "INVALID_ARGUMENT"
        | "INVALID_HIERARCHY"
        | "PARAM_NOT_SUPPORTED"
        | "PARAM_BLOCK_INVALID"
        | "BATCH_VARIABLE_UNRESOLVED"
        | "VOICEBANK_SCHEMA_INVALID"
        | "MARK_REFERENCE_INVALID" => ExitClass::Usage,
        "VALIDATION_FAILED" | "PROJECT_INVALID" => ExitClass::Validation,
        "REVISION_CONFLICT"
        | "IDEMPOTENCY_CONFLICT"
        | "MCP_OVERWRITE_DENIED"
        | "OUTPUT_EXISTS"
        | "PROJECT_DIRTY"
        | "PROJECT_VERSION_TOO_NEW"
        | "MCP_READ_ONLY"
        | "MCP_PATH_NOT_ALLOWED"
        | "MCP_RESOURCE_LIMIT"
        | "MODEL_UNAVAILABLE"
        | "ANALYSIS_PENDING"
        | "PITCH_UNAVAILABLE"
        | "HISTORY_EMPTY"
        | "PARAM_DISABLED"
        | "MEDIA_HASH_MISMATCH"
        | "REVIEW_REQUIRED"
        | "INSUFFICIENT_PREROLL"
        | "NO_STABLE_REGION"
        | "PLAN_STALE"
        | "NOT_A_MIDI_TAKE"
        | "MIDI_CONTENT_CONFLICT"
        | "SESSION_EXPIRED"
        | "HUMAN_EDIT_WOULD_BE_UNDONE"
        | "MCP_TARGET_REQUIRED"
        | "MCP_TARGET_GONE"
        | "MCP_TARGET_LOCKED"
        | "MCP_UNAUTHORIZED"
        | "MCP_FORBIDDEN" => ExitClass::Precondition,
        "TRACK_NOT_FOUND"
        | "CLIP_NOT_FOUND"
        | "TAKE_NOT_FOUND"
        | "PHRASE_NOT_FOUND"
        | "CANDIDATE_NOT_FOUND"
        | "MEDIA_MISSING" => ExitClass::NotFound,
        "BATCH_SKIPPED" | "BATCH_FAILED" => ExitClass::BatchPartial,
        "MCP_HOST_CAPABILITY_UNAVAILABLE"
        | "MCP_UNSUPPORTED_IN_PLUGIN"
        | "MCP_UI_CONTROL_DISABLED"
        | "VIEW_UNAVAILABLE" => ExitClass::Unsupported,
        "INTERNAL_ERROR" | "EDITOR_TASK_FAILED" | "SERIALIZATION_FAILED" => ExitClass::Internal,
        _ => ExitClass::Runtime,
    }
}

/// Coarse exit-code classification (scripts should still inspect `ok`/`code`).
pub fn exit_code_for(code: Option<&str>) -> i32 {
    match code {
        None => ExitClass::Success.code(),
        Some(code) => class_for_code(code).code(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_are_a_closed_class_set() {
        assert_eq!(exit_code_for(None), 0);
        assert_eq!(exit_code_for(Some("")), 0);
        assert_eq!(exit_code_for(Some("INVALID_ARGUMENT")), 2);
        assert_eq!(exit_code_for(Some("VALIDATION_FAILED")), 3);
        assert_eq!(exit_code_for(Some("REVISION_CONFLICT")), 4);
        assert_eq!(exit_code_for(Some("MCP_OVERWRITE_DENIED")), 4);
        assert_eq!(exit_code_for(Some("OUTPUT_EXISTS")), 4);
        assert_eq!(exit_code_for(Some("CLIP_NOT_FOUND")), 5);
        assert_eq!(exit_code_for(Some("BATCH_SKIPPED")), 6);
        assert_eq!(exit_code_for(Some("MCP_HOST_CAPABILITY_UNAVAILABLE")), 7);
        assert_eq!(exit_code_for(Some("INTERNAL_ERROR")), 8);
        assert_eq!(exit_code_for(Some("SOMETHING_NEW")), 1);
    }

    #[test]
    fn success_envelope_has_stable_schema() {
        let value = success("query", None, json!({ "ok": true }), 3);
        assert_eq!(value["schema"], "hfs-headless/1");
        assert_eq!(value["ok"], true);
        assert_eq!(value["command"], "query");
        assert_eq!(value["elapsed_ms"], 3);
        assert_eq!(value["warnings"], json!([]));
        assert!(value.get("project").is_none());
        assert!(value.get("code").is_none());
    }

    #[test]
    fn success_envelope_carries_project_when_available() {
        let value = success(
            "query",
            Some(ProjectBrief::new(Some("a.hshp".into()), "hfs1:0000000000000000")),
            json!({}),
            1,
        );
        assert_eq!(value["project"]["path"], "a.hshp");
        assert_eq!(value["project"]["revision"], "hfs1:0000000000000000");
    }

    #[test]
    fn failure_envelope_is_always_an_object_details() {
        let value = failure("query", "REVISION_CONFLICT", "stale", Value::Null, 5);
        assert_eq!(value["ok"], false);
        assert_eq!(value["details"], json!({}));
        assert_eq!(value["elapsed_ms"], 5);
        assert_eq!(value["warnings"], json!([]));
        assert!(value["hint"].as_str().is_some());
    }

    #[test]
    fn next_action_wins_over_the_static_hint() {
        let value = failure(
            "edit",
            "REVISION_CONFLICT",
            "stale",
            json!({ "next_action": "do this" }),
            1,
        );
        assert_eq!(value["hint"], "do this");
    }

    #[test]
    fn warnings_serialize_as_objects() {
        let value = success_with_warnings(
            "render",
            None,
            json!({}),
            vec![Warning::new("EMPTY_TAIL", "tail").with_path("a.wav")],
            1,
        );
        assert_eq!(value["warnings"][0]["code"], "EMPTY_TAIL");
        assert_eq!(value["warnings"][0]["path"], "a.wav");
    }
}
