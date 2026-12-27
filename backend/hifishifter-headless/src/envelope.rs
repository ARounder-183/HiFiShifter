//! The single `hifs-headless/1` output envelope, exit-code classes and error hints.
//!
//! Every CLI command that emits JSON goes through this module. Keeping the
//! success and failure shapes in one place is what makes `jq .result` and
//! `if ok` reliable for scripts.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const HEADLESS_SCHEMA: &str = "hifs-headless/1";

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
        Self {
            code: code.into(),
            message: message.into(),
            path: None,
        }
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
        Self {
            path,
            revision: revision.into(),
        }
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
pub fn failure(command: &str, code: &str, message: &str, details: Value, elapsed_ms: u64) -> Value {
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
    hint_for_current_locale(code)
}

/// `hint_for` rendered in the active CLI locale.
pub fn hint_for_current_locale(code: &str) -> Option<String> {
    hint_for(code)
}

/// Static one-line recovery hint per error code. The details may still carry a
/// more specific `next_action`, which always wins.
pub fn hint_for(code: &str) -> Option<String> {
    Some(match code {
        "REVISION_CONFLICT" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.revision_conflict",
        ),
        "IDEMPOTENCY_CONFLICT" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.idempotency_conflict",
        ),
        "INVALID_ARGUMENT" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.invalid_argument",
        ),
        "MCP_OVERWRITE_DENIED" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.overwrite_denied",
        ),
        "OUTPUT_EXISTS" => {
            crate::cli_i18n::t(crate::cli_i18n::active_locale(), "cli.error.output_exists")
        }
        "MCP_PATH_NOT_ALLOWED" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.path_not_allowed",
        ),
        "MCP_READ_ONLY" => {
            crate::cli_i18n::t(crate::cli_i18n::active_locale(), "cli.error.read_only")
        }
        "ANALYSIS_PENDING" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.analysis_pending",
        ),
        "PITCH_UNAVAILABLE" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.pitch_unavailable",
        ),
        "PREFLIGHT_BLOCKED" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.preflight_blocked",
        ),
        "PREFLIGHT_INCOMPLETE" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.preflight_incomplete",
        ),
        "MODEL_UNAVAILABLE" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.model_unavailable",
        ),
        "MCP_CANCELLED" => {
            crate::cli_i18n::t(crate::cli_i18n::active_locale(), "cli.error.cancelled")
        }
        "VALIDATION_FAILED" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.validation_failed",
        ),
        "CLIPPING_UNVERIFIED" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.clipping_unverified",
        ),
        "PROJECT_DIRTY" => {
            crate::cli_i18n::t(crate::cli_i18n::active_locale(), "cli.error.project_dirty")
        }
        "PROJECT_VERSION_TOO_NEW" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.project_version_too_new",
        ),
        "MEDIA_MISSING" => {
            crate::cli_i18n::t(crate::cli_i18n::active_locale(), "cli.error.media_missing")
        }
        "MCP_RESOURCE_LIMIT" => {
            crate::cli_i18n::t(crate::cli_i18n::active_locale(), "cli.error.resource_limit")
        }
        "MCP_HOST_CAPABILITY_UNAVAILABLE" => crate::cli_i18n::t(
            crate::cli_i18n::active_locale(),
            "cli.error.host_capability_unavailable",
        ),
        "EDITOR_TASK_FAILED" | "INTERNAL_ERROR" => {
            crate::cli_i18n::t(crate::cli_i18n::active_locale(), "cli.error.internal")
        }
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
        "VALIDATION_FAILED" | "PROJECT_INVALID" | "CLIPPING_UNVERIFIED" => ExitClass::Validation,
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
        | "HISTORY_POSITION_INVALID"
        | "HISTORY_SNAPSHOT_MISSING"
        | "PARAM_DISABLED"
        | "MEDIA_HASH_MISMATCH"
        | "REVIEW_REQUIRED"
        | "INSUFFICIENT_PREROLL"
        | "NO_STABLE_REGION"
        | "PLAN_STALE"
        | "NOT_A_MIDI_TAKE"
        | "MIDI_CONTENT_CONFLICT"
        | "PREFLIGHT_BLOCKED"
        | "PREFLIGHT_INCOMPLETE"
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
        "BATCH_SKIPPED" | "BATCH_FAILED" | "BATCH_PARTIAL" => ExitClass::BatchPartial,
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
        assert_eq!(value["schema"], "hifs-headless/1");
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
            Some(ProjectBrief::new(
                Some("a.hshp".into()),
                "hifs1:0000000000000000",
            )),
            json!({}),
            1,
        );
        assert_eq!(value["project"]["path"], "a.hshp");
        assert_eq!(value["project"]["revision"], "hifs1:0000000000000000");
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

    #[test]
    fn pitch_unavailable_hint_exists_in_every_locale() {
        for locale in crate::cli_i18n::Locale::ALL {
            assert!(
                crate::cli_i18n::has_translation(locale, "cli.error.pitch_unavailable"),
                "{locale:?} lacks cli.error.pitch_unavailable"
            );
            assert!(!crate::cli_i18n::t(locale, "cli.error.pitch_unavailable")
                .trim()
                .is_empty());
        }
    }

    #[test]
    fn preflight_error_hints_exist_in_every_locale() {
        for locale in crate::cli_i18n::Locale::ALL {
            for key in [
                "cli.error.preflight_blocked",
                "cli.error.preflight_incomplete",
            ] {
                assert!(
                    crate::cli_i18n::has_translation(locale, key),
                    "{locale:?} lacks {key}"
                );
                assert!(!crate::cli_i18n::t(locale, key).trim().is_empty());
            }
        }
    }
}
