//! Flow definitions, the `.hifs` text format and the flow compiler.
//!
//! A flow is parameters + ordered steps + output settings. It never contains
//! input paths: the caller supplies one or more inputs, and this module compiles
//! the same definition into ordinary `hifs-headless-batch/1` jobs. There is no
//! second executor, renderer or exporter.

use crate::batch::{
    check_batch, run_batch, BatchInput, BatchJob, BatchManifest, BatchOptions, BatchProject,
    BatchStep, CheckOptions, ExportEndSecSource, BATCH_SCHEMA, MAX_BATCH_JOBS,
};
use crate::config::HeadlessConfig;
use crate::envelope::{self, Warning};
use crate::expression::{VarSpec, MAX_VARS};
use crate::flow_builtins;
use crate::flow_steps;
use hifishifter_mcp::{AudioExportFormat, AudioExportQuality, TrackSelectionSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Number, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};

pub const FLOW_SCHEMA: &str = "hifs-flow/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum FlowParamType {
    Number,
    Boolean,
    String,
}

impl FlowParamType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Number => "number",
            Self::Boolean => "boolean",
            Self::String => "string",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FlowParam {
    pub name: String,
    #[serde(rename = "type")]
    pub input_type: FlowParamType,
    #[serde(rename = "default")]
    pub default: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FlowVar {
    pub name: String,
    pub expr: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum FlowStep {
    Call {
        name: String,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        arguments: BTreeMap<String, Value>,
    },
    Raw {
        operation: Value,
    },
}

/// A numeric `output` field that accepts either a literal number or one
/// whole flow variable reference (`$name`, or its canonical
/// `{{vars.name}}` placeholder).
///
/// Only whole references are accepted: partial interpolation such as
/// `"2 * $name"` is rejected by `validate_flow_definition`. The value is
/// compiled to a `{{vars.<name>}}` placeholder, which the batch variable
/// resolver keeps as a JSON number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum FlowNumber {
    Literal(f64),
    Var(String),
}

impl FlowNumber {
    /// Compile to the batch argument value: a JSON number, or one whole
    /// `{{vars.<name>}}` placeholder.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Literal(value) => json!(value),
            Self::Var(text) => match flow_reference_name(text) {
                Some(name) => json!(format!("{{{{vars.{name}}}}}")),
                None => json!(text),
            },
        }
    }
}

/// The referenced name when `text` is exactly `$name` or `{{vars.name}}`.
fn flow_reference_name(text: &str) -> Option<&str> {
    let text = text.trim();
    if let Some(name) = text.strip_prefix('$') {
        return is_valid_name(name).then_some(name);
    }
    let inner = text.strip_prefix("{{")?.strip_suffix("}}")?.trim();
    let name = inner.strip_prefix("vars.")?;
    is_valid_name(name).then_some(name)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FlowOutput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<AudioExportFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quality: Option<AudioExportQuality>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_selection: Option<TrackSelectionSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub track_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_sec: Option<FlowNumber>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_sec: Option<FlowNumber>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apply_pitch_edit: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_guard_dbfs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_tracks_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collect_media_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_copy_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phrase_ids: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FlowDefinition {
    pub schema: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default)]
    pub params: Vec<FlowParam>,
    #[serde(default)]
    pub vars: Vec<FlowVar>,
    pub steps: Vec<FlowStep>,
    #[serde(default)]
    pub output: FlowOutput,
}

#[derive(Debug, Clone, Serialize)]
pub struct FlowParamSummary {
    pub name: String,
    #[serde(rename = "type")]
    pub input_type: FlowParamType,
    pub default: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FlowSummary {
    pub id: String,
    pub title: String,
    pub summary: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<String>,
    pub params: Vec<FlowParamSummary>,
}

#[derive(Debug, Clone)]
pub struct LoadedFlow {
    pub definition: FlowDefinition,
    pub summary: FlowSummary,
    pub source: String,
}

#[derive(Debug, Clone)]
pub struct FlowError {
    pub code: String,
    pub message: String,
    pub details: Value,
}

impl FlowError {
    pub fn invalid(reason: &str, message: impl Into<String>, mut details: Value) -> Self {
        if let Some(object) = details.as_object_mut() {
            object.insert("reason".to_string(), json!(reason));
        }
        Self {
            code: "INVALID_ARGUMENT".to_string(),
            message: message.into(),
            details,
        }
    }

    pub fn with_code(code: impl Into<String>, message: impl Into<String>, details: Value) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            details,
        }
    }

    pub fn from_failure(failure: hifishifter_editor_service::draft::Failure) -> Self {
        Self {
            code: failure.code.to_string(),
            message: failure.message,
            details: failure.details.unwrap_or_else(|| json!({})),
        }
    }
}

fn error_at(
    source: &str,
    line: usize,
    column: usize,
    field: Option<&str>,
    reason: &str,
    message: impl Into<String>,
) -> FlowError {
    let mut details = json!({
        "file": source,
        "line": line,
        "column": column,
    });
    if let Some(field) = field {
        details["field"] = json!(field);
    }
    FlowError::invalid(reason, message, details)
}

fn normalized_number(value: f64) -> Value {
    if value.fract() == 0.0 && value >= i64::MIN as f64 && value <= i64::MAX as f64 {
        Value::Number(Number::from(value as i64))
    } else {
        Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    }
}

fn is_valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn strip_comment(line: &str) -> &str {
    let mut in_string = false;
    let mut escaped = false;
    for (index, ch) in line.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if ch == '"' {
            in_string = true;
        } else if ch == '#' {
            return &line[..index];
        }
    }
    line
}

#[derive(Debug, Clone)]
struct Token {
    text: String,
    start: usize,
}

fn tokenize(text: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let mut index = 0usize;
    while index < text.len() {
        let ch = text[index..].chars().next().unwrap();
        if ch.is_whitespace() {
            index += ch.len_utf8();
            continue;
        }
        let start = index;
        if ch == '"' {
            index += 1;
            let mut escaped = false;
            while index < text.len() {
                let current = text[index..].chars().next().unwrap();
                if escaped {
                    escaped = false;
                    index += current.len_utf8();
                    continue;
                }
                if current == '\\' {
                    escaped = true;
                    index += current.len_utf8();
                    continue;
                }
                if current == '"' {
                    index += current.len_utf8();
                    let slice = &text[start..index];
                    let value: String = serde_json::from_str(slice)
                        .map_err(|error| format!("invalid quoted string: {error}"))?;
                    tokens.push(Token { text: value, start });
                    break;
                }
                index += current.len_utf8();
            }
            if !tokens.last().is_some_and(|token| token.start == start) {
                return Err("unterminated quoted string".to_string());
            }
            continue;
        }
        while index < text.len() {
            let current = text[index..].chars().next().unwrap();
            if current.is_whitespace() {
                break;
            }
            index += current.len_utf8();
        }
        tokens.push(Token {
            text: text[start..index].to_string(),
            start,
        });
    }
    Ok(tokens)
}

fn parse_value_token(text: &str) -> Result<(Value, usize), String> {
    let ch = text
        .chars()
        .next()
        .ok_or_else(|| "missing value".to_string())?;
    if ch == '"' {
        let mut escaped = false;
        for (index, current) in text.char_indices() {
            if index == 0 {
                continue;
            }
            if escaped {
                escaped = false;
                continue;
            }
            if current == '\\' {
                escaped = true;
                continue;
            }
            if current == '"' {
                let slice = &text[..index + current.len_utf8()];
                let value: Value = serde_json::from_str(slice)
                    .map_err(|error| format!("invalid quoted string: {error}"))?;
                return Ok((value, slice.len()));
            }
        }
        return Err("unterminated quoted string".to_string());
    }
    if ch == '{' || ch == '[' {
        let open = ch;
        let close = if ch == '{' { '}' } else { ']' };
        let mut depth = 0usize;
        let mut in_string = false;
        let mut escaped = false;
        for (index, current) in text.char_indices() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if current == '\\' {
                    escaped = true;
                } else if current == '"' {
                    in_string = false;
                }
                continue;
            }
            if current == '"' {
                in_string = true;
                continue;
            }
            if current == open {
                depth += 1;
            } else if current == close {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let slice = &text[..index + current.len_utf8()];
                    let value: Value = serde_json::from_str(slice)
                        .map_err(|error| format!("invalid JSON value: {error}"))?;
                    return Ok((value, slice.len()));
                }
            }
        }
        return Err("unterminated JSON value".to_string());
    }
    let mut end = text.len();
    for (index, current) in text.char_indices() {
        if current.is_whitespace() {
            end = index;
            break;
        }
    }
    let token = &text[..end];
    let value =
        serde_json::from_str::<Value>(token).unwrap_or_else(|_| Value::String(token.to_string()));
    Ok((value, end))
}

fn parse_key_value_list(
    text: &str,
    source: &str,
    line: usize,
    base_column: usize,
    reason: &str,
    field_prefix: &str,
) -> Result<Vec<(String, Value, usize)>, FlowError> {
    let mut out = Vec::new();
    let mut index = 0usize;
    while index < text.len() {
        let ch = text[index..].chars().next().unwrap();
        if ch.is_whitespace() {
            index += ch.len_utf8();
            continue;
        }
        let key_start = index;
        while index < text.len() {
            let current = text[index..].chars().next().unwrap();
            if current.is_whitespace() || current == '=' {
                break;
            }
            index += current.len_utf8();
        }
        let key = text[key_start..index].to_string();
        if key.is_empty() {
            return Err(error_at(
                source,
                line,
                base_column + key_start,
                Some(field_prefix),
                reason,
                "expected an argument name",
            ));
        }
        while index < text.len() && text[index..].chars().next().unwrap().is_whitespace() {
            index += text[index..].chars().next().unwrap().len_utf8();
        }
        if !text[index..].starts_with('=') {
            return Err(error_at(
                source,
                line,
                base_column + key_start,
                Some(field_prefix),
                reason,
                format!("argument '{key}' is missing '='"),
            ));
        }
        index += 1;
        while index < text.len() && text[index..].chars().next().unwrap().is_whitespace() {
            index += text[index..].chars().next().unwrap().len_utf8();
        }
        if index >= text.len() {
            return Err(error_at(
                source,
                line,
                base_column + key_start,
                Some(field_prefix),
                reason,
                format!("argument '{key}' has no value"),
            ));
        }
        let (value, consumed) = parse_value_token(&text[index..]).map_err(|message| {
            error_at(
                source,
                line,
                base_column + index,
                Some(field_prefix),
                reason,
                format!("argument '{key}' is invalid: {message}"),
            )
        })?;
        out.push((key, value, base_column + key_start));
        index += consumed;
    }
    Ok(out)
}

fn line_context(line: &str) -> (&str, usize) {
    let code = strip_comment(line);
    let trimmed = code.trim_start();
    let indent = code.len() - trimmed.len();
    (trimmed.trim_end(), indent)
}

fn parse_param_line(
    rest: &str,
    source: &str,
    line: usize,
    base_column: usize,
) -> Result<FlowParam, FlowError> {
    let tokens = tokenize(rest).map_err(|message| {
        error_at(
            source,
            line,
            base_column,
            Some("param"),
            "flow_syntax",
            message,
        )
    })?;
    if tokens.len() < 4 || tokens.len() > 5 || tokens[2].text != "=" {
        return Err(error_at(
            source,
            line,
            base_column,
            Some("param"),
            "flow_syntax",
            "param syntax is: param NAME TYPE = DEFAULT [MIN..MAX]",
        ));
    }
    let name = tokens[0].text.clone();
    if !is_valid_name(&name) {
        return Err(error_at(
            source,
            line,
            base_column + tokens[0].start,
            Some("param"),
            "flow_syntax",
            format!("invalid param name '{name}'; names must match [A-Za-z_][A-Za-z0-9_]*"),
        ));
    }
    let input_type = match tokens[1].text.as_str() {
        "number" => FlowParamType::Number,
        "boolean" => FlowParamType::Boolean,
        "string" => FlowParamType::String,
        other => {
            return Err(error_at(
                source,
                line,
                base_column + tokens[1].start,
                Some("param"),
                "flow_syntax",
                format!("unknown param type '{other}'; use number, boolean or string"),
            ));
        }
    };
    let default_text = tokens[3].text.as_str();
    let default = match input_type {
        FlowParamType::Number => {
            let value =
                default_text
                    .parse::<f64>()
                    .ok()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| {
                        error_at(
                    source,
                    line,
                    base_column + tokens[3].start,
                    Some("param"),
                    "flow_param_type",
                    format!("param '{name}' expects a finite number default, got '{default_text}'"),
                )
                    })?;
            normalized_number(value)
        }
        FlowParamType::Boolean => match default_text {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => {
                return Err(error_at(
                    source,
                    line,
                    base_column + tokens[3].start,
                    Some("param"),
                    "flow_param_type",
                    format!("param '{name}' expects true or false, got '{default_text}'"),
                ));
            }
        },
        FlowParamType::String => Value::String(default_text.to_string()),
    };
    let mut min = None;
    let mut max = None;
    if let Some(range_token) = tokens.get(4) {
        if input_type != FlowParamType::Number {
            return Err(error_at(
                source,
                line,
                base_column + range_token.start,
                Some("param"),
                "flow_syntax",
                format!("param '{name}' is not a number and cannot declare a range"),
            ));
        }
        let range = range_token.text.trim();
        let inner = range
            .strip_prefix('[')
            .and_then(|text| text.strip_suffix(']'))
            .ok_or_else(|| {
                error_at(
                    source,
                    line,
                    base_column + range_token.start,
                    Some("param"),
                    "flow_syntax",
                    format!("invalid range '{range}'; use [MIN..MAX]"),
                )
            })?;
        let (left, right) = inner.split_once("..").ok_or_else(|| {
            error_at(
                source,
                line,
                base_column + range_token.start,
                Some("param"),
                "flow_syntax",
                format!("invalid range '{range}'; use [MIN..MAX]"),
            )
        })?;
        if !left.trim().is_empty() {
            min = Some(left.trim().parse::<f64>().map_err(|_| {
                error_at(
                    source,
                    line,
                    base_column + range_token.start,
                    Some("param"),
                    "flow_syntax",
                    format!("invalid range minimum in '{range}'"),
                )
            })?);
        }
        if !right.trim().is_empty() {
            max = Some(right.trim().parse::<f64>().map_err(|_| {
                error_at(
                    source,
                    line,
                    base_column + range_token.start,
                    Some("param"),
                    "flow_syntax",
                    format!("invalid range maximum in '{range}'"),
                )
            })?);
        }
        if min.is_some_and(|value| !value.is_finite())
            || max.is_some_and(|value| !value.is_finite())
        {
            return Err(error_at(
                source,
                line,
                base_column + range_token.start,
                Some("param"),
                "flow_param_range",
                format!("param '{name}' range must be finite"),
            ));
        }
        if let (Some(min), Some(max)) = (min, max) {
            if min > max {
                return Err(error_at(
                    source,
                    line,
                    base_column + range_token.start,
                    Some("param"),
                    "flow_param_range",
                    format!("param '{name}' min {min} is greater than max {max}"),
                ));
            }
        }
        if let Value::Number(number) = &default {
            let value = number.as_f64().unwrap_or(0.0);
            if min.is_some_and(|min| value < min) || max.is_some_and(|max| value > max) {
                return Err(error_at(
                    source,
                    line,
                    base_column + tokens[3].start,
                    Some("param"),
                    "flow_param_range",
                    format!("param '{name}' default {value} is outside its range"),
                ));
            }
        }
    }
    Ok(FlowParam {
        name,
        input_type,
        default,
        min,
        max,
        unit: None,
        description_key: None,
    })
}

fn normalize_var_expression(expression: &str) -> Result<String, String> {
    let mut out = String::with_capacity(expression.len());
    let mut chars = expression.char_indices().peekable();
    let mut in_string = false;
    let mut escaped = false;
    while let Some((_, ch)) = chars.next() {
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if ch == '"' {
            in_string = true;
            out.push(ch);
            continue;
        }
        if ch != '$' {
            out.push(ch);
            continue;
        }
        let mut name = String::new();
        while let Some((_, next)) = chars.peek().copied() {
            if next.is_ascii_alphanumeric() || next == '_' {
                name.push(next);
                chars.next();
            } else {
                break;
            }
        }
        if name.is_empty()
            || !name
                .chars()
                .next()
                .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        {
            return Err("'$' must be followed by a parameter or variable name".to_string());
        }
        out.push_str("vars.");
        out.push_str(&name);
    }
    Ok(out)
}

fn parse_var_line(
    rest: &str,
    source: &str,
    line: usize,
    base_column: usize,
) -> Result<FlowVar, FlowError> {
    let Some((name, expression)) = rest.split_once('=') else {
        return Err(error_at(
            source,
            line,
            base_column,
            Some("var"),
            "flow_syntax",
            "var syntax is: var NAME = EXPR",
        ));
    };
    let name = name.trim();
    let expression = expression.trim();
    if !is_valid_name(name) {
        return Err(error_at(
            source,
            line,
            base_column,
            Some("var"),
            "flow_syntax",
            format!("invalid var name '{name}'; names must match [A-Za-z_][A-Za-z0-9_]*"),
        ));
    }
    if expression.is_empty() {
        return Err(error_at(
            source,
            line,
            base_column,
            Some("var"),
            "flow_syntax",
            format!("var '{name}' has an empty expression"),
        ));
    }
    let normalized = normalize_var_expression(expression).map_err(|message| {
        error_at(
            source,
            line,
            base_column,
            Some("var"),
            "flow_syntax",
            message,
        )
    })?;
    Ok(FlowVar {
        name: name.to_string(),
        expr: normalized,
    })
}

fn parse_step_line(
    rest: &str,
    source: &str,
    line: usize,
    base_column: usize,
) -> Result<FlowStep, FlowError> {
    let rest = rest.trim();
    if rest.is_empty() {
        return Err(error_at(
            source,
            line,
            base_column,
            Some("step"),
            "flow_syntax",
            "step syntax is: step NAME KEY=VALUE ...",
        ));
    }
    let mut split_at = rest.len();
    for (index, ch) in rest.char_indices() {
        if ch.is_whitespace() {
            split_at = index;
            break;
        }
    }
    let name = &rest[..split_at];
    let args_text = rest[split_at..].trim_start();
    let parsed = parse_key_value_list(
        args_text,
        source,
        line,
        base_column + split_at,
        "flow_step_argument",
        "step",
    )?;
    let mut arguments = BTreeMap::new();
    for (key, value, column) in parsed {
        if arguments.contains_key(&key) {
            return Err(error_at(
                source,
                line,
                column,
                Some("step"),
                "flow_step_argument",
                format!("step '{name}' argument '{key}' was set more than once"),
            ));
        }
        arguments.insert(key, value);
    }
    Ok(FlowStep::Call {
        name: name.to_string(),
        arguments,
    })
}

/// The first `$name` that appears outside a JSON string in `text`.
///
/// Used to explain the most common raw-line mistake: an unquoted flow
/// reference where JSON expects a string.
fn bare_dollar_reference(text: &str) -> Option<String> {
    let mut in_string = false;
    let mut escaped = false;
    let mut chars = text.char_indices().peekable();
    while let Some((_index, ch)) = chars.next() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if ch == '"' {
            in_string = true;
            continue;
        }
        if ch != '$' {
            continue;
        }
        let mut name = String::new();
        while let Some(&(_, next)) = chars.peek() {
            if next.is_ascii_alphanumeric() || next == '_' {
                name.push(next);
                chars.next();
            } else {
                break;
            }
        }
        if !name.is_empty()
            && name
                .chars()
                .next()
                .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        {
            return Some(name);
        }
    }
    None
}

fn parse_raw_line(
    rest: &str,
    source: &str,
    line: usize,
    base_column: usize,
) -> Result<FlowStep, FlowError> {
    let rest = rest.trim();
    if rest.is_empty() {
        return Err(error_at(
            source,
            line,
            base_column,
            Some("raw"),
            "flow_syntax",
            "raw syntax is: raw {\"kind\":\"...\"}",
        ));
    }
    let bare_reference = bare_dollar_reference(rest);
    let operation: Value = serde_json::from_str(rest).map_err(|error| {
        let error_line = line + error.line().saturating_sub(1);
        let error_column = if error.line() == 1 {
            base_column + error.column().saturating_sub(1)
        } else {
            error.column()
        };
        let message = match &bare_reference {
            Some(name) => format!(
                "raw operation is not valid JSON: {error}; raw is JSON; quote $name: \"length_sec\":\"${name}\""
            ),
            None => format!("raw operation is not valid JSON: {error}"),
        };
        let mut failure = error_at(source, error_line, error_column, Some("raw"), "flow_syntax", message);
        if let Some(name) = &bare_reference {
            if let Some(object) = failure.details.as_object_mut() {
                object.insert("bare_reference".into(), json!(name));
            }
        }
        failure
    })?;
    if !operation.is_object() || !operation.get("kind").and_then(Value::as_str).is_some() {
        return Err(error_at(
            source,
            line,
            base_column,
            Some("raw"),
            "flow_syntax",
            "raw must be a JSON object with a string 'kind' field",
        ));
    }
    Ok(FlowStep::Raw { operation })
}

fn parse_output_line(
    rest: &str,
    source: &str,
    line: usize,
    base_column: usize,
) -> Result<Vec<(String, Value)>, FlowError> {
    parse_key_value_list(rest, source, line, base_column, "flow_syntax", "output").map(|items| {
        items
            .into_iter()
            .map(|(key, value, _)| (key, value))
            .collect()
    })
}

/// Parse one `.hifs` flow document. The syntax is deliberately line-oriented:
/// `param`, `var`, `step`, `raw` and `output`.
pub fn parse_flow_text(text: &str, source: &str) -> Result<FlowDefinition, FlowError> {
    let mut params = Vec::new();
    let mut vars = Vec::new();
    let mut steps = Vec::new();
    let mut output_map = Map::new();
    let mut param_names = HashSet::new();
    let mut var_names = HashSet::new();
    let mut step_locations: Vec<(usize, usize)> = Vec::new();
    for (line_index, raw_line) in text.lines().enumerate() {
        let line_no = line_index + 1;
        let (trimmed, indent) = line_context(raw_line);
        if trimmed.is_empty() {
            continue;
        }
        let base_column = indent + 1;
        let mut split_at = trimmed.len();
        for (index, ch) in trimmed.char_indices() {
            if ch.is_whitespace() {
                split_at = index;
                break;
            }
        }
        let directive = &trimmed[..split_at];
        let rest = trimmed[split_at..].trim_start();
        let rest_column = base_column + split_at + (trimmed[split_at..].len() - rest.len());
        match directive {
            "param" => {
                let param = parse_param_line(rest, source, line_no, rest_column)?;
                if !param_names.insert(param.name.clone()) {
                    return Err(error_at(
                        source,
                        line_no,
                        rest_column,
                        Some("param"),
                        "flow_syntax",
                        format!("duplicate param '{}'", param.name),
                    ));
                }
                if var_names.contains(&param.name) {
                    return Err(error_at(
                        source,
                        line_no,
                        rest_column,
                        Some("param"),
                        "flow_syntax",
                        format!("param '{}' conflicts with a variable", param.name),
                    ));
                }
                params.push(param);
            }
            "var" => {
                let var = parse_var_line(rest, source, line_no, rest_column)?;
                if !var_names.insert(var.name.clone()) {
                    return Err(error_at(
                        source,
                        line_no,
                        rest_column,
                        Some("var"),
                        "flow_syntax",
                        format!("duplicate var '{}'", var.name),
                    ));
                }
                if param_names.contains(&var.name) {
                    return Err(error_at(
                        source,
                        line_no,
                        rest_column,
                        Some("var"),
                        "flow_syntax",
                        format!("var '{}' conflicts with a param", var.name),
                    ));
                }
                vars.push(var);
            }
            "step" => {
                let step = parse_step_line(rest, source, line_no, rest_column)?;
                step_locations.push((line_no, rest_column));
                steps.push(step);
            }
            "raw" => {
                let step = parse_raw_line(rest, source, line_no, rest_column)?;
                step_locations.push((line_no, rest_column));
                steps.push(step);
            }
            "output" => {
                let items = parse_output_line(rest, source, line_no, rest_column)?;
                for (key, value) in items {
                    if output_map.contains_key(&key) {
                        return Err(error_at(
                            source,
                            line_no,
                            rest_column,
                            Some("output"),
                            "flow_syntax",
                            format!("output field '{key}' was set more than once"),
                        ));
                    }
                    output_map.insert(key, value);
                }
            }
            other => {
                return Err(error_at(
                    source,
                    line_no,
                    base_column,
                    None,
                    "flow_syntax",
                    format!("unknown flow directive '{other}'; expected param, var, step, raw or output"),
                ));
            }
        }
    }
    let output = if output_map.is_empty() {
        FlowOutput::default()
    } else {
        serde_json::from_value::<FlowOutput>(Value::Object(output_map)).map_err(|error| {
            FlowError::invalid(
                "flow_syntax",
                format!("flow output is invalid: {error}"),
                json!({ "file": source, "field": "output" }),
            )
        })?
    };
    let mut output = output;
    normalize_flow_output_references(&mut output);
    let definition = FlowDefinition {
        schema: FLOW_SCHEMA.to_string(),
        id: None,
        name: None,
        params,
        vars,
        steps,
        output,
    };
    validate_flow_definition(&definition).map_err(|mut error| {
        if let Some(details) = error.details.as_object_mut() {
            details.entry("file").or_insert_with(|| json!(source));
            let step_index = details
                .get("step_index")
                .and_then(Value::as_u64)
                .map(|index| index as usize);
            let location = step_index
                .and_then(|index| step_locations.get(index))
                .copied();
            details
                .entry("line")
                .or_insert_with(|| json!(location.map(|(line, _)| line).unwrap_or(1)));
            details
                .entry("column")
                .or_insert_with(|| json!(location.map(|(_, column)| column).unwrap_or(1)));
            if step_index.is_some() {
                details.entry("field").or_insert_with(|| json!("step"));
            }
        }
        error
    })?;
    Ok(definition)
}

/// Replace `$name` references inside a JSON value with `{{vars.name}}` placeholders.
/// Exact strings keep JSON type through the existing batch placeholder resolver.
pub fn substitute_dollar_refs(
    value: &Value,
    available: &HashSet<String>,
) -> Result<Value, FlowError> {
    match value {
        Value::String(text) => substitute_dollar_refs_string(text, available).map(Value::String),
        Value::Array(items) => items
            .iter()
            .map(|item| substitute_dollar_refs(item, available))
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array),
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, item) in map {
                out.insert(key.clone(), substitute_dollar_refs(item, available)?);
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

fn substitute_dollar_refs_string(
    text: &str,
    available: &HashSet<String>,
) -> Result<String, FlowError> {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.char_indices().peekable();
    while let Some((index, ch)) = chars.next() {
        if ch != '$' {
            out.push(ch);
            continue;
        }
        let mut name = String::new();
        while let Some((_next_index, next)) = chars.peek().copied() {
            if next.is_ascii_alphanumeric() || next == '_' {
                name.push(next);
                chars.next();
            } else {
                break;
            }
        }
        if name.is_empty()
            || !name
                .chars()
                .next()
                .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        {
            out.push('$');
            continue;
        }
        if !available.contains(&name) {
            let mut available_list: Vec<String> = available.iter().cloned().collect();
            available_list.sort();
            return Err(FlowError::invalid(
                "flow_syntax",
                format!("unknown flow reference '${name}'"),
                json!({
                    "field": format!("step[{}]", index),
                    "reference": name,
                    "available": available_list,
                }),
            ));
        }
        out.push_str("{{vars.");
        out.push_str(&name);
        out.push_str("}}");
    }
    Ok(out)
}

fn validate_param(param: &FlowParam) -> Result<(), FlowError> {
    if !is_valid_name(&param.name) {
        return Err(FlowError::invalid(
            "flow_syntax",
            format!("invalid param name '{}'", param.name),
            json!({ "param": param.name }),
        ));
    }
    match param.input_type {
        FlowParamType::Number => {
            let Some(default) = param.default.as_f64().filter(|value| value.is_finite()) else {
                return Err(FlowError::invalid(
                    "flow_param_type",
                    format!("param '{}' must have a finite number default", param.name),
                    json!({ "param": param.name, "default": param.default }),
                ));
            };
            if param.min.is_some_and(|value| !value.is_finite())
                || param.max.is_some_and(|value| !value.is_finite())
            {
                return Err(FlowError::invalid(
                    "flow_param_range",
                    format!("param '{}' range must be finite", param.name),
                    json!({ "param": param.name }),
                ));
            }
            if let (Some(min), Some(max)) = (param.min, param.max) {
                if min > max {
                    return Err(FlowError::invalid(
                        "flow_param_range",
                        format!("param '{}' min {min} is greater than max {max}", param.name),
                        json!({ "param": param.name, "min": min, "max": max }),
                    ));
                }
            }
            if param.min.is_some_and(|min| default < min)
                || param.max.is_some_and(|max| default > max)
            {
                return Err(FlowError::invalid(
                    "flow_param_range",
                    format!("param '{}' default is outside its range", param.name),
                    json!({ "param": param.name, "default": param.default, "min": param.min, "max": param.max }),
                ));
            }
        }
        FlowParamType::Boolean => {
            if !param.default.is_boolean() {
                return Err(FlowError::invalid(
                    "flow_param_type",
                    format!("param '{}' must have a boolean default", param.name),
                    json!({ "param": param.name, "default": param.default }),
                ));
            }
            if param.min.is_some() || param.max.is_some() {
                return Err(FlowError::invalid(
                    "flow_param_range",
                    format!("boolean param '{}' cannot have a range", param.name),
                    json!({ "param": param.name }),
                ));
            }
        }
        FlowParamType::String => {
            if !param.default.is_string() {
                return Err(FlowError::invalid(
                    "flow_param_type",
                    format!("param '{}' must have a string default", param.name),
                    json!({ "param": param.name, "default": param.default }),
                ));
            }
            if param.min.is_some() || param.max.is_some() {
                return Err(FlowError::invalid(
                    "flow_param_range",
                    format!("string param '{}' cannot have a range", param.name),
                    json!({ "param": param.name }),
                ));
            }
        }
    }
    Ok(())
}

/// Validate a definition before it is shown or compiled.
pub fn validate_flow_definition(definition: &FlowDefinition) -> Result<(), FlowError> {
    if definition.schema != FLOW_SCHEMA {
        return Err(FlowError::invalid(
            "flow_schema",
            format!("flow schema must be {FLOW_SCHEMA}"),
            json!({ "expected": FLOW_SCHEMA, "found": definition.schema }),
        ));
    }
    if definition.params.len() + definition.vars.len() > MAX_VARS {
        return Err(FlowError::invalid(
            "flow_syntax",
            format!("flow defines more than {MAX_VARS} params and vars"),
            json!({ "limit": MAX_VARS }),
        ));
    }
    let mut names = HashSet::new();
    for param in &definition.params {
        validate_param(param)?;
        if !names.insert(param.name.clone()) {
            return Err(FlowError::invalid(
                "flow_syntax",
                format!("duplicate param '{}'", param.name),
                json!({ "param": param.name }),
            ));
        }
    }
    let mut var_names = HashSet::new();
    for var in &definition.vars {
        if !is_valid_name(&var.name) {
            return Err(FlowError::invalid(
                "flow_syntax",
                format!("invalid var name '{}'", var.name),
                json!({ "var": var.name }),
            ));
        }
        if !var_names.insert(var.name.clone()) {
            return Err(FlowError::invalid(
                "flow_syntax",
                format!("duplicate var '{}'", var.name),
                json!({ "var": var.name }),
            ));
        }
        if names.contains(&var.name) {
            return Err(FlowError::invalid(
                "flow_syntax",
                format!("var '{}' conflicts with a param", var.name),
                json!({ "var": var.name }),
            ));
        }
    }
    let available: HashSet<String> = names.into_iter().chain(var_names).collect();
    let mut context = flow_steps::StepContext::default();
    for (index, step) in definition.steps.iter().enumerate() {
        match step {
            FlowStep::Call { name, arguments } => {
                let arguments: Map<String, Value> = arguments
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let compiled =
                    flow_steps::compile_step(name, &arguments, &available, index, &context)
                        .map_err(|mut error| {
                            if let Some(object) = error.details.as_object_mut() {
                                object.insert("step_index".to_string(), json!(index));
                            }
                            error
                        })?;
                for operation in &compiled.operations {
                    flow_steps::observe_operation(&mut context, operation);
                }
            }
            FlowStep::Raw { operation } => {
                if !operation.is_object()
                    || !operation.get("kind").and_then(Value::as_str).is_some()
                {
                    return Err(FlowError::invalid(
                        "flow_syntax",
                        "raw step must be a JSON object with a string 'kind' field",
                        json!({ "step_index": index }),
                    ));
                }
                let operation =
                    substitute_dollar_refs(operation, &available).map_err(|mut error| {
                        if let Some(object) = error.details.as_object_mut() {
                            object.insert("step_index".to_string(), json!(index));
                        }
                        error
                    })?;
                flow_steps::observe_operation(&mut context, &operation);
            }
        }
    }
    validate_flow_output_references(&definition.output, &available)?;
    Ok(())
}

/// Canonicalize a whole output reference to its `$name` spelling.
fn normalize_flow_output_references(output: &mut FlowOutput) {
    for value in [&mut output.start_sec, &mut output.end_sec] {
        let Some(FlowNumber::Var(text)) = value else {
            continue;
        };
        if let Some(name) = flow_reference_name(text).map(str::to_owned) {
            *text = format!("${name}");
        }
    }
}

fn validate_flow_output_references(
    output: &FlowOutput,
    available: &HashSet<String>,
) -> Result<(), FlowError> {
    for (field, value) in [
        ("output.start_sec", &output.start_sec),
        ("output.end_sec", &output.end_sec),
    ] {
        let Some(FlowNumber::Var(text)) = value else {
            continue;
        };
        let Some(name) = flow_reference_name(text) else {
            return Err(FlowError::invalid(
                "flow_output_value_invalid",
                format!(
                    "{field} must be a number or one whole flow reference ($name); got '{text}'"
                ),
                json!({
                    "field": field,
                    "value": text,
                    "allowed": ["number", "$name"],
                }),
            ));
        };
        if !available.contains(name) {
            let mut available_list: Vec<String> = available.iter().cloned().collect();
            available_list.sort();
            return Err(FlowError::invalid(
                "flow_output_var_unknown",
                format!("unknown flow reference '${name}' in {field}"),
                json!({
                    "field": field,
                    "reference": name,
                    "available": available_list,
                }),
            ));
        }
    }
    Ok(())
}

fn summary_param(param: &FlowParam) -> FlowParamSummary {
    FlowParamSummary {
        name: param.name.clone(),
        input_type: param.input_type,
        default: param.default.clone(),
        min: param.min.map(normalized_number),
        max: param.max.map(normalized_number),
        unit: param.unit.clone(),
        description: param
            .description_key
            .as_ref()
            .map(|key| crate::cli_i18n::t(crate::cli_i18n::active_locale(), key)),
    }
}

pub fn summary_for(
    definition: &FlowDefinition,
    id: &str,
    title: &str,
    summary: &str,
    requires: &[String],
) -> FlowSummary {
    FlowSummary {
        id: id.to_string(),
        title: title.to_string(),
        summary: summary.to_string(),
        requires: requires.to_vec(),
        params: definition.params.iter().map(summary_param).collect(),
    }
}

fn flow_file_id(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .unwrap_or("flow")
        .to_string()
}

pub fn is_path_source(source: &str) -> bool {
    source == "-"
        || source.ends_with(".hifs")
        || source.contains('/')
        || source.contains('\\')
        || Path::new(source).exists()
}

fn read_flow_file(path: &Path) -> Result<String, FlowError> {
    if path == Path::new("-") {
        let mut text = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).map_err(|error| {
            FlowError::invalid(
                "flow_unreadable",
                format!("cannot read flow from stdin: {error}"),
                json!({ "field": "flow" }),
            )
        })?;
        return Ok(text);
    }
    std::fs::read_to_string(path).map_err(|error| {
        FlowError::invalid(
            "flow_unreadable",
            format!("cannot read flow '{}': {error}", path.display()),
            json!({ "path": path.to_string_lossy(), "field": "flow" }),
        )
    })
}

/// Load a built-in flow id or a `.hifs` file path.
pub fn load_flow(source: &str, workspace: &Path) -> Result<LoadedFlow, FlowError> {
    if flow_builtins::is_builtin(source) {
        return flow_builtins::load(source);
    }
    if !is_path_source(source) {
        let available = flow_builtins::ids();
        return Err(FlowError::invalid(
            "flow_unknown",
            format!(
                "unknown flow '{source}'; available: {}",
                available.join(", ")
            ),
            json!({ "flow": source, "available": available }),
        ));
    }
    let path = if source == "-" {
        PathBuf::from("-")
    } else {
        crate::cli_paths::resolve_cli_path(source, workspace).map_err(FlowError::from_failure)?
    };
    let text = read_flow_file(&path)?;
    let label = if source == "-" {
        "<stdin>".to_string()
    } else {
        path.to_string_lossy().to_string()
    };
    let mut definition = parse_flow_text(&text, &label)?;
    let id = if source == "-" {
        "stdin".to_string()
    } else {
        flow_file_id(&path)
    };
    definition.id = Some(id.clone());
    if definition.name.is_none() {
        definition.name = Some(id.clone());
    }
    let summary = summary_for(&definition, &id, &id, "", &[]);
    Ok(LoadedFlow {
        definition,
        summary,
        source: label,
    })
}

/// Build an in-memory flow from repeated `--step` strings.
pub fn flow_from_steps(steps: &[String]) -> Result<LoadedFlow, FlowError> {
    let mut parsed = Vec::with_capacity(steps.len());
    for (index, text) in steps.iter().enumerate() {
        let trimmed = text.trim();
        if let Some(rest) = trimmed.strip_prefix("raw") {
            if rest.is_empty() || rest.chars().next().is_some_and(|ch| ch.is_whitespace()) {
                let mut step = parse_raw_line(rest, "<--step>", 1, 1)?;
                if let FlowStep::Raw { operation } = &mut step {
                    // The inline form has no file line; keep the original text in errors.
                    let _ = operation;
                }
                parsed.push(step);
                continue;
            }
        }
        let mut step = parse_step_line(trimmed, "<--step>", 1, 1)?;
        if let FlowStep::Call { arguments, .. } = &mut step {
            // Nothing extra: the same key=value parser as the file syntax.
            let _ = arguments;
        }
        let _ = index;
        parsed.push(step);
    }
    let definition = FlowDefinition {
        schema: FLOW_SCHEMA.to_string(),
        id: None,
        name: None,
        params: Vec::new(),
        vars: Vec::new(),
        steps: parsed,
        output: FlowOutput::default(),
    };
    validate_flow_definition(&definition).map_err(|mut error| {
        if let Some(details) = error.details.as_object_mut() {
            details.entry("file").or_insert_with(|| json!("<--step>"));
            let step_index = details
                .get("step_index")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            details
                .entry("line")
                .or_insert_with(|| json!(step_index + 1));
            details.entry("column").or_insert_with(|| json!(1));
            details.entry("field").or_insert_with(|| json!("step"));
        }
        error
    })?;
    let summary = summary_for(&definition, "inline", "inline", "", &[]);
    Ok(LoadedFlow {
        definition,
        summary,
        source: "<--step>".to_string(),
    })
}

fn parse_set_syntax(sets: &[String]) -> Result<Vec<(&str, &str)>, FlowError> {
    let mut parsed = Vec::with_capacity(sets.len());
    for raw in sets {
        let Some((name, text)) = raw.split_once('=') else {
            return Err(FlowError::invalid(
                "flow_param_malformed",
                format!("--set expects NAME=VALUE, got '{raw}'"),
                json!({
                    "argument": raw,
                    "expected": "NAME=VALUE",
                    "hint": "Use --set NAME=VALUE, for example --set target_midi=62.",
                }),
            ));
        };
        if !is_valid_name(name) {
            return Err(FlowError::invalid(
                "flow_param_malformed",
                format!(
                    "--set param name '{name}' is invalid; names must match [A-Za-z_][A-Za-z0-9_]*"
                ),
                json!({ "argument": raw, "expected": "NAME=VALUE" }),
            ));
        }
        parsed.push((name, text));
    }
    Ok(parsed)
}

fn parse_param_text(param: &FlowParam, text: &str) -> Result<Value, FlowError> {
    match param.input_type {
        FlowParamType::Number => {
            let value = text
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(|| {
                    FlowError::invalid(
                        "flow_param_type",
                        format!(
                            "flow param '{}' expects a finite number, got '{text}'",
                            param.name
                        ),
                        json!({ "param": param.name, "expected": "number", "actual": text }),
                    )
                })?;
            if param.min.is_some_and(|min| value < min) || param.max.is_some_and(|max| value > max)
            {
                return Err(FlowError::invalid(
                    "flow_param_range",
                    format!(
                        "flow param '{}' value {value} is outside its range",
                        param.name
                    ),
                    json!({
                        "param": param.name,
                        "min": param.min.map(normalized_number),
                        "max": param.max.map(normalized_number),
                        "actual": normalized_number(value),
                    }),
                ));
            }
            Ok(normalized_number(value))
        }
        FlowParamType::Boolean => match text {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            _ => Err(FlowError::invalid(
                "flow_param_type",
                format!(
                    "flow param '{}' expects true or false, got '{text}'",
                    param.name
                ),
                json!({ "param": param.name, "expected": "boolean", "actual": text }),
            )),
        },
        FlowParamType::String => Ok(Value::String(text.to_string())),
    }
}

/// Resolve defaults plus `--set NAME=VALUE` overrides.
pub fn resolve_flow_params(
    definition: &FlowDefinition,
    sets: &[String],
) -> Result<Map<String, Value>, FlowError> {
    let parsed = parse_set_syntax(sets)?;
    let mut seen = HashSet::new();
    for (name, _) in &parsed {
        if !definition.params.iter().any(|param| param.name == *name) {
            let available: Vec<&str> = definition
                .params
                .iter()
                .map(|param| param.name.as_str())
                .collect();
            let list = available.join(", ");
            return Err(FlowError::invalid(
                "flow_param_unknown",
                format!(
                    "flow '{}' has no param '{name}'; available: {list}",
                    definition.id.as_deref().unwrap_or("inline")
                ),
                json!({
                    "param": name,
                    "available": available,
                    "hint": format!("Use one of: {list}."),
                }),
            ));
        }
        if !seen.insert(*name) {
            return Err(FlowError::invalid(
                "flow_param_duplicate",
                format!("flow param '{name}' was set more than once"),
                json!({ "param": name }),
            ));
        }
    }
    let mut overrides = Map::new();
    for (name, text) in parsed {
        let param = definition
            .params
            .iter()
            .find(|param| param.name == name)
            .expect("checked above");
        overrides.insert(name.to_string(), parse_param_text(param, text)?);
    }
    let mut values = Map::new();
    for param in &definition.params {
        values.insert(
            param.name.clone(),
            overrides
                .get(&param.name)
                .cloned()
                .unwrap_or_else(|| param.default.clone()),
        );
    }
    Ok(values)
}

fn effective_definition(
    definition: &FlowDefinition,
    params: &Map<String, Value>,
) -> FlowDefinition {
    let mut clone = definition.clone();
    for param in &mut clone.params {
        if let Some(value) = params.get(&param.name) {
            param.default = value.clone();
        }
    }
    clone
}

fn export_arguments(
    output: &FlowOutput,
    output_path: &Path,
    default_end_sec: Value,
    format_override: Option<&str>,
    overwrite: bool,
) -> Value {
    let mut map = Map::new();
    map.insert("output_path".into(), json!(output_path.to_string_lossy()));
    map.insert(
        "start_sec".into(),
        output
            .start_sec
            .as_ref()
            .map(FlowNumber::to_json)
            .unwrap_or_else(|| json!(0.0)),
    );
    map.insert(
        "end_sec".into(),
        output
            .end_sec
            .as_ref()
            .map(FlowNumber::to_json)
            .unwrap_or(default_end_sec),
    );
    if output.track_ids.is_empty() && output.track_selection.is_none() {
        map.insert("track_selection".into(), json!({ "scope": "all" }));
    }
    if !output.track_ids.is_empty() {
        map.insert("track_ids".into(), json!(output.track_ids));
    }
    if let Some(format) = format_override {
        map.insert("format".into(), json!(format));
    } else if let Some(value) = &output.format {
        map.insert(
            "format".into(),
            serde_json::to_value(value).unwrap_or(Value::Null),
        );
    }
    if let Some(value) = output.sample_rate {
        map.insert("sample_rate".into(), json!(value));
    }
    if let Some(value) = &output.quality {
        map.insert(
            "quality".into(),
            serde_json::to_value(value).unwrap_or(Value::Null),
        );
    }
    if let Some(value) = &output.track_selection {
        map.insert(
            "track_selection".into(),
            serde_json::to_value(value).unwrap_or(Value::Null),
        );
    }
    if let Some(value) = output.apply_pitch_edit {
        map.insert("apply_pitch_edit".into(), json!(value));
    }
    if let Some(value) = output.peak_guard_dbfs {
        map.insert("peak_guard_dbfs".into(), json!(value));
    }
    if let Some(value) = &output.split_tracks_dir {
        map.insert("split_tracks_dir".into(), json!(value));
    }
    if let Some(value) = &output.collect_media_dir {
        map.insert("collect_media_dir".into(), json!(value));
    }
    if let Some(value) = &output.project_copy_path {
        map.insert("project_copy_path".into(), json!(value));
    }
    if let Some(value) = &output.expected_revision {
        map.insert("expected_revision".into(), json!(value));
    }
    if let Some(value) = &output.library_id {
        map.insert("library_id".into(), json!(value));
    }
    if let Some(value) = &output.phrase_ids {
        map.insert("phrase_ids".into(), json!(value));
    }
    if overwrite {
        map.insert("overwrite".into(), json!(true));
    }
    Value::Object(map)
}

fn flow_requires_pitch_analysis(definition: &FlowDefinition) -> bool {
    for step in &definition.steps {
        match step {
            FlowStep::Call { name, arguments } => {
                if flow_steps::affects_pitch(name) {
                    return true;
                }
                if name == "new-track" {
                    if let Some(value) = arguments.get("compose_enabled") {
                        let explicitly_false = value == &Value::Bool(false)
                            || value == &Value::String("false".to_string());
                        if !explicitly_false {
                            return true;
                        }
                    }
                }
            }
            FlowStep::Raw { operation } => {
                let kind = operation.get("kind").and_then(Value::as_str).unwrap_or("");
                if matches!(
                    kind,
                    "transform_curve"
                        | "write_curve"
                        | "restore_curve"
                        | "set_static"
                        | "apply_syllable_plan"
                        | "apply_arrangement_plan"
                ) {
                    return true;
                }
                if kind == "create_track"
                    && operation.get("compose_enabled").and_then(Value::as_bool) == Some(true)
                {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Default)]
struct CompiledFlow {
    operations: Vec<Value>,
    vars: Vec<FlowVar>,
    import_normalize: Option<Value>,
}

fn compile_flow_operations(
    definition: &FlowDefinition,
    available: &HashSet<String>,
) -> Result<CompiledFlow, FlowError> {
    let mut compiled_flow = CompiledFlow::default();
    let mut context = flow_steps::StepContext::default();
    for (step_index, step) in definition.steps.iter().enumerate() {
        match step {
            FlowStep::Call { name, arguments } => {
                let args: Map<String, Value> = arguments
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let compiled =
                    flow_steps::compile_step(name, &args, available, step_index, &context)?;
                for operation in &compiled.operations {
                    flow_steps::observe_operation(&mut context, operation);
                }
                if let Some(spec) = compiled.import_normalize {
                    if compiled_flow.import_normalize.is_some() {
                        return Err(FlowError::invalid(
                            "flow_step_argument",
                            "flow has more than one normalize step",
                            json!({ "step": name, "step_index": step_index }),
                        ));
                    }
                    compiled_flow.import_normalize = Some(spec);
                }
                compiled_flow.operations.extend(compiled.operations);
                compiled_flow.vars.extend(compiled.vars);
            }
            FlowStep::Raw { operation } => {
                let operation = substitute_dollar_refs(operation, available)?;
                flow_steps::observe_operation(&mut context, &operation);
                compiled_flow.operations.push(operation);
            }
        }
    }
    Ok(compiled_flow)
}

/// Default export window when the flow did not write `output.end_sec`: the
/// requested seconds of the last `set_project_length` the flow itself wrote,
/// else the input duration.
///
/// The runtime `timeline.project_sec` must not be used: `set_project_length`
/// clamps to a 4 second floor, so it is not the requested length.
fn flow_export_end_sec(
    output: &FlowOutput,
    flow_operations: &[Value],
    duration: Value,
) -> (Value, ExportEndSecSource) {
    if let Some(end) = &output.end_sec {
        return (end.to_json(), ExportEndSecSource::OutputEndSec);
    }
    if let Some(seconds) = flow_operations
        .iter()
        .rev()
        .find(|operation| {
            operation.get("kind").and_then(Value::as_str) == Some("set_project_length")
        })
        .and_then(|operation| operation.get("seconds").cloned())
    {
        return (seconds, ExportEndSecSource::SetProjectLength);
    }
    (duration, ExportEndSecSource::InputDurationSec)
}

/// Build the ordered batch `vars`: params (literal values), the flow's own
/// `var` expressions, then any variables a step compiler synthesized.
fn flow_job_vars(
    definition: &FlowDefinition,
    params: &Map<String, Value>,
    extra: Vec<FlowVar>,
) -> Vec<VarSpec> {
    let mut vars: Vec<VarSpec> = Vec::new();
    for param in &definition.params {
        vars.push(VarSpec {
            name: param.name.clone(),
            value: Some(
                params
                    .get(&param.name)
                    .cloned()
                    .unwrap_or_else(|| param.default.clone()),
            ),
            expr: None,
        });
    }
    for var in &definition.vars {
        vars.push(VarSpec {
            name: var.name.clone(),
            value: None,
            expr: Some(var.expr.clone()),
        });
    }
    for var in extra {
        vars.push(VarSpec {
            name: var.name,
            value: None,
            expr: Some(var.expr),
        });
    }
    vars
}

#[allow(clippy::too_many_arguments)]
fn compile_job_value(
    definition: &FlowDefinition,
    params: &Map<String, Value>,
    job_id: &str,
    input_audio: Option<String>,
    output_path: &str,
    duration: Value,
    format_override: Option<&str>,
    overwrite: bool,
) -> Result<BatchJob, FlowError> {
    let mut available: HashSet<String> = params.keys().cloned().collect();
    available.extend(definition.vars.iter().map(|var| var.name.clone()));
    let compose_enabled = flow_requires_pitch_analysis(definition);
    let CompiledFlow {
        operations: flow_operations,
        vars: flow_vars,
        import_normalize,
    } = compile_flow_operations(definition, &available)?;
    let mut import_clip = json!({
        "kind": "import_clip",
        "client_id": "main_clip",
        "track_id": "main",
        "path": "{{input.path}}",
        "start_sec": 0.0,
    });
    if let Some(spec) = import_normalize {
        import_clip["normalize"] = spec;
    }
    let mut operations = vec![
        json!({
            "kind": "create_track",
            "client_id": "main",
            "name": "Voice",
            "compose_enabled": compose_enabled,
            "volume": 1.0,
        }),
        import_clip,
        json!({
            "kind": "set_project_length",
            "seconds": "{{input.duration_sec}}",
        }),
    ];
    let (default_end_sec, export_end_sec_source) =
        flow_export_end_sec(&definition.output, &flow_operations, duration);
    operations.extend(flow_operations);
    let vars = flow_job_vars(definition, params, flow_vars);
    let targets = if compose_enabled {
        vec!["pitch_analysis", "clip_render"]
    } else {
        vec!["clip_render"]
    };
    let export = export_arguments(
        &definition.output,
        Path::new(output_path),
        default_end_sec,
        format_override,
        overwrite,
    );
    let steps = vec![
        BatchStep {
            tool: "hfs_edit".to_string(),
            arguments: json!({ "operations": operations }),
            save_as: None,
            export_end_sec_source: None,
        },
        BatchStep {
            tool: "hfs_wait_ready".to_string(),
            arguments: json!({ "targets": targets }),
            save_as: None,
            export_end_sec_source: None,
        },
        BatchStep {
            tool: "hfs_export_audio".to_string(),
            arguments: export,
            save_as: None,
            export_end_sec_source: Some(export_end_sec_source),
        },
    ];
    Ok(BatchJob {
        id: job_id.to_string(),
        project: Some(BatchProject::Scratch {
            name: definition.name.clone().or_else(|| Some(job_id.to_string())),
        }),
        input_audio,
        vars,
        steps,
    })
}

fn compile_manifest(jobs: Vec<BatchJob>, workspace: &Path) -> BatchManifest {
    BatchManifest {
        schema: BATCH_SCHEMA.to_string(),
        workspace: Some(workspace.to_string_lossy().to_string()),
        defaults: None,
        jobs,
    }
}

#[derive(Debug, Clone)]
pub struct FlowRunRequest {
    pub flow: Option<String>,
    pub steps: Vec<String>,
    pub sets: Vec<String>,
    pub inputs: Vec<PathBuf>,
    pub input_dir: Option<PathBuf>,
    pub recursive: bool,
    pub output: Option<PathBuf>,
    pub output_dir: Option<PathBuf>,
    pub name: Option<String>,
    pub format: Option<String>,
    pub jobs: usize,
    pub fail_fast: bool,
    pub skip_blocked: bool,
    pub check: bool,
    pub summary: bool,
    pub max_errors: Option<usize>,
    pub overwrite: bool,
    pub report: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct FlowInput {
    job_id: String,
    path: PathBuf,
    relative: PathBuf,
}

struct PlannedFlowJob {
    input: FlowInput,
    output: PathBuf,
    info: hifishifter_kernel::audio_utils::WavInfo,
}

#[derive(Debug, Clone)]
struct FlowBuild {
    flow: LoadedFlow,
    input: BatchInput,
}

fn relative_posix(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .components()
        .map(|component| component.as_os_str().to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join("/")
}

fn relative_no_ext_posix(path: &Path) -> String {
    let mut out = PathBuf::new();
    if let Some(parent) = path.parent() {
        out.push(parent);
    }
    if let Some(stem) = path.file_stem() {
        out.push(stem);
    }
    out.components()
        .map(|component| component.as_os_str().to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join("/")
}

fn collect_audio_files(root: &Path, recursive: bool) -> Result<Vec<(String, PathBuf)>, FlowError> {
    fn visit(
        root: &Path,
        dir: &Path,
        recursive: bool,
        out: &mut Vec<(String, PathBuf)>,
    ) -> Result<(), FlowError> {
        let entries = std::fs::read_dir(dir).map_err(|error| {
            FlowError::invalid(
                "flow_input_dir_unreadable",
                format!("cannot read input directory '{}': {error}", dir.display()),
                json!({ "input_dir": root.to_string_lossy(), "path": dir.to_string_lossy() }),
            )
        })?;
        for entry in entries {
            let entry = entry.map_err(|error| {
                FlowError::invalid(
                    "flow_input_dir_unreadable",
                    format!(
                        "cannot read directory entry in '{}': {error}",
                        dir.display()
                    ),
                    json!({ "input_dir": root.to_string_lossy(), "path": dir.to_string_lossy() }),
                )
            })?;
            let path = entry.path();
            let file_type = entry.file_type().map_err(|error| {
                FlowError::invalid(
                    "flow_input_dir_unreadable",
                    format!("cannot inspect '{}': {error}", path.display()),
                    json!({ "input_dir": root.to_string_lossy(), "path": path.to_string_lossy() }),
                )
            })?;
            if file_type.is_dir() {
                if recursive {
                    visit(root, &path, recursive, out)?;
                }
                continue;
            }
            if file_type.is_file() && hifishifter_kernel::media::is_audio_extension(&path) {
                out.push((relative_posix(root, &path), path));
            }
        }
        Ok(())
    }
    let mut files = Vec::new();
    visit(root, root, recursive, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

fn expand_inputs(request: &FlowRunRequest, workspace: &Path) -> Result<Vec<FlowInput>, FlowError> {
    let mut inputs: Vec<FlowInput> = Vec::new();
    let mut seen_ids = HashSet::new();
    for raw in &request.inputs {
        let path = if raw.is_absolute() {
            raw.clone()
        } else {
            crate::cli_paths::resolve_cli_path(&raw.to_string_lossy(), workspace)
                .map_err(FlowError::from_failure)?
        };
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("input")
            .to_string();
        if !seen_ids.insert(file_name.clone()) {
            return Err(FlowError::invalid(
                "flow_input_collision",
                format!("multiple --input files share the job id '{file_name}'"),
                json!({ "job_id": file_name }),
            ));
        }
        inputs.push(FlowInput {
            job_id: file_name,
            relative: PathBuf::from(path.file_name().unwrap_or_default()),
            path,
        });
    }
    if let Some(raw_dir) = &request.input_dir {
        let dir = if raw_dir.is_absolute() {
            raw_dir.clone()
        } else {
            crate::cli_paths::resolve_cli_path(&raw_dir.to_string_lossy(), workspace)
                .map_err(FlowError::from_failure)?
        };
        if !dir.exists() {
            return Err(FlowError::invalid(
                "flow_input_dir_missing",
                format!("input directory does not exist: {}", dir.display()),
                json!({ "input_dir": dir.to_string_lossy() }),
            ));
        }
        if !dir.is_dir() {
            return Err(FlowError::invalid(
                "flow_input_dir_not_directory",
                format!("--input-dir must be a directory: {}", dir.display()),
                json!({ "input_dir": dir.to_string_lossy() }),
            ));
        }
        let files = collect_audio_files(&dir, request.recursive)?;
        if files.is_empty() {
            return Err(FlowError::invalid(
                "flow_input_empty",
                format!(
                    "no supported audio files found in {} (recursive={})",
                    dir.display(),
                    request.recursive
                ),
                json!({
                    "input_dir": dir.to_string_lossy(),
                    "recursive": request.recursive,
                    "hint": "Add audio files, or pass --recursive to include subdirectories.",
                }),
            ));
        }
        for (relative_text, path) in files {
            let job_id = relative_text.clone();
            if !seen_ids.insert(job_id.clone()) {
                return Err(FlowError::invalid(
                    "flow_input_collision",
                    format!("multiple inputs share the job id '{job_id}'"),
                    json!({ "job_id": job_id }),
                ));
            }
            inputs.push(FlowInput {
                job_id,
                relative: PathBuf::from(relative_text),
                path,
            });
        }
    }
    if inputs.is_empty() {
        return Err(FlowError::invalid(
            "flow_input_missing",
            "flow run requires --input or --input-dir",
            json!({ "hint": "Pass --input <FILE> (repeatable) or --input-dir <DIR>." }),
        ));
    }
    Ok(inputs)
}

fn collision_key(path: &Path) -> String {
    let text = path.to_string_lossy().to_string();
    if cfg!(windows) {
        text.to_lowercase()
    } else {
        text
    }
}

fn same_file(input: &Path, output: &Path) -> bool {
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(input), std::fs::canonicalize(output)) {
        return a == b;
    }
    let Some(file_name) = output.file_name() else {
        return false;
    };
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let candidate = std::fs::canonicalize(parent)
        .ok()
        .map(|p| p.join(file_name));
    candidate.is_some_and(|candidate| {
        std::fs::canonicalize(input)
            .ok()
            .is_some_and(|input| input == candidate)
    })
}

fn token_value_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Bool(value) => value.to_string(),
        other => other.to_string(),
    }
}

fn expand_name_pattern(
    pattern: &str,
    input: &FlowInput,
    index: usize,
    format: &str,
    params: &Map<String, Value>,
) -> Result<String, FlowError> {
    let mut out = String::new();
    let mut chars = pattern.char_indices().peekable();
    while let Some((_, ch)) = chars.next() {
        if ch != '{' {
            out.push(ch);
            continue;
        }
        let mut token = String::new();
        let mut closed = false;
        for (_, next) in chars.by_ref() {
            if next == '}' {
                closed = true;
                break;
            }
            token.push(next);
        }
        if !closed {
            return Err(FlowError::invalid(
                "flow_name_token_unknown",
                "unterminated '{' in --name pattern",
                json!({ "pattern": pattern }),
            ));
        }
        let value = match token.as_str() {
            "stem" => input
                .path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("")
                .to_string(),
            "ext" => format.to_string(),
            "index" => index.to_string(),
            "relpath" => relative_no_ext_posix(&input.relative),
            _ => {
                let param_name = token.strip_prefix("param.").unwrap_or(&token);
                match params.get(param_name) {
                    Some(value) => token_value_string(value),
                    None => {
                        let mut available = vec!["stem", "ext", "index", "relpath"];
                        let param_names: Vec<&str> = params.keys().map(String::as_str).collect();
                        available.extend(param_names);
                        return Err(FlowError::invalid(
                            "flow_name_token_unknown",
                            format!("unknown --name token '{{{token}}}'"),
                            json!({ "token": token, "available": available, "pattern": pattern }),
                        ));
                    }
                }
            }
        };
        out.push_str(&value);
    }
    Ok(out)
}

fn validate_relative_output(raw: &str, output_dir: &Path) -> Result<PathBuf, FlowError> {
    let normalized = raw.replace('\\', "/");
    let path = Path::new(&normalized);
    if path.is_absolute() || path.has_root() {
        return Err(FlowError::invalid(
            "flow_output_escape",
            format!("--name produced an absolute output path: '{raw}'"),
            json!({ "name": raw, "output_dir": output_dir.to_string_lossy() }),
        ));
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir | Component::CurDir))
    {
        return Err(FlowError::invalid(
            "flow_output_escape",
            format!("--name must not contain '.' or '..' path components: '{raw}'"),
            json!({ "name": raw, "output_dir": output_dir.to_string_lossy() }),
        ));
    }
    if path.as_os_str().is_empty() {
        return Err(FlowError::invalid(
            "flow_output_escape",
            "--name produced an empty output path",
            json!({ "name": raw, "output_dir": output_dir.to_string_lossy() }),
        ));
    }
    Ok(path.to_path_buf())
}

fn output_relative_default(input: &FlowInput, format: &str) -> PathBuf {
    let mut out = PathBuf::new();
    if let Some(parent) = input.relative.parent() {
        out.push(parent);
    }
    let stem = input
        .relative
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("output");
    out.push(format!("{stem}.{format}"));
    out
}

fn plan_outputs(
    request: &FlowRunRequest,
    flow: &LoadedFlow,
    params: &Map<String, Value>,
    inputs: &[FlowInput],
    format: &str,
) -> Result<Vec<PlannedFlowJob>, FlowError> {
    if request.output.is_some() && request.output_dir.is_some() {
        return Err(FlowError::invalid(
            "flow_output_conflict",
            "pass exactly one of --output or --output-dir",
            json!({ "hint": "Use --output FILE for one input, or --output-dir DIR for one or more inputs." }),
        ));
    }
    let output_mode = if request.output.is_some() {
        "file"
    } else if request.output_dir.is_some() {
        "dir"
    } else {
        return Err(FlowError::invalid(
            "flow_output_missing",
            "flow run requires --output or --output-dir",
            json!({ "hint": "Use --output FILE for one input, or --output-dir DIR for one or more inputs." }),
        ));
    };
    if output_mode == "file" {
        if request.name.is_some() {
            return Err(FlowError::invalid(
                "flow_name_requires_output_dir",
                "--name is only valid with --output-dir",
                json!({ "hint": "Use --output-dir DIR with --name PATTERN." }),
            ));
        }
        if inputs.len() != 1 || request.input_dir.is_some() {
            return Err(FlowError::invalid(
                "flow_output_dir_required",
                "--output is only valid for exactly one --input file; use --output-dir for multiple inputs or --input-dir",
                json!({ "inputs": inputs.len() }),
            ));
        }
    }
    if let Some(output_dir) = &request.output_dir {
        if output_dir.exists() && !output_dir.is_dir() {
            return Err(FlowError::invalid(
                "flow_output_not_directory",
                format!("--output-dir must be a directory: {}", output_dir.display()),
                json!({ "output_dir": output_dir.to_string_lossy() }),
            ));
        }
    }
    let pattern = request
        .name
        .clone()
        .unwrap_or_else(|| "{relpath}.{ext}".to_string());
    let mut planned = Vec::with_capacity(inputs.len());
    let mut seen_outputs = HashSet::new();
    let mut existing_outputs = Vec::new();
    for (index, input) in inputs.iter().enumerate() {
        let output = if let Some(output) = &request.output {
            output.clone()
        } else {
            let output_dir = request.output_dir.as_ref().expect("checked above");
            let raw = if request.name.is_some() {
                expand_name_pattern(&pattern, input, index, format, params)?
            } else {
                output_relative_default(input, format)
                    .to_string_lossy()
                    .to_string()
            };
            let relative = validate_relative_output(&raw, output_dir)?;
            output_dir.join(relative)
        };
        if same_file(&input.path, &output) {
            return Err(FlowError::invalid(
                "output_equals_input",
                format!("output would overwrite its input: {}", output.display()),
                json!({ "path": output.to_string_lossy(), "input": input.path.to_string_lossy() }),
            ));
        }
        if !seen_outputs.insert(collision_key(&output)) {
            return Err(FlowError::invalid(
                "flow_output_collision",
                format!(
                    "multiple inputs map to the same output path: {}",
                    output.display()
                ),
                json!({ "path": output.to_string_lossy(), "format": format }),
            ));
        }
        if output.exists() {
            existing_outputs.push(output.to_string_lossy().to_string());
        }
        let Some(info) = hifishifter_kernel::audio_utils::try_read_audio_header_only(&input.path)
        else {
            return Err(FlowError::with_code(
                "MEDIA_MISSING",
                format!(
                    "audio file not found or unreadable: {}",
                    input.path.display()
                ),
                json!({
                    "reason": "media_missing",
                    "path": input.path.to_string_lossy(),
                    "job_id": input.job_id,
                    "stage": "prepare",
                }),
            ));
        };
        planned.push(PlannedFlowJob {
            input: input.clone(),
            output,
            info,
        });
    }
    if !request.overwrite && !existing_outputs.is_empty() {
        let first = existing_outputs.first().cloned().unwrap_or_default();
        return Err(FlowError::with_code(
            "MCP_OVERWRITE_DENIED",
            format!(
                "output already exists; enable --overwrite or choose a new output path: {first}"
            ),
            json!({
                "reason": "target_exists",
                "path": first,
                "outputs": existing_outputs,
                "overwrite": false,
                "stage": "prepare",
            }),
        ));
    }
    let _ = flow;
    Ok(planned)
}

fn effective_format(request: &FlowRunRequest, flow: &LoadedFlow) -> Result<String, FlowError> {
    let format = request
        .format
        .clone()
        .or_else(|| {
            flow.definition
                .output
                .format
                .as_ref()
                .map(|value| match value {
                    AudioExportFormat::Wav => "wav".to_string(),
                    AudioExportFormat::Mp3 => "mp3".to_string(),
                    AudioExportFormat::Flac => "flac".to_string(),
                })
        })
        .unwrap_or_else(|| "wav".to_string());
    if !matches!(format.as_str(), "wav" | "mp3" | "flac") {
        return Err(FlowError::invalid(
            "flow_output_format_invalid",
            format!("unsupported flow output format '{format}'"),
            json!({ "format": format, "allowed": ["wav", "mp3", "flac"] }),
        ));
    }
    Ok(format)
}

fn build_flow_run(request: &FlowRunRequest, base: &HeadlessConfig) -> Result<FlowBuild, FlowError> {
    if request.jobs == 0 || request.jobs > MAX_BATCH_JOBS {
        return Err(FlowError::invalid(
            "flow_jobs_invalid",
            format!("--jobs must be between 1 and {MAX_BATCH_JOBS}"),
            json!({ "jobs": request.jobs, "allowed": [1, MAX_BATCH_JOBS] }),
        ));
    }
    if request.check && request.skip_blocked {
        return Err(FlowError::invalid(
            "flow_option_conflict",
            "--skip-blocked cannot be combined with --check",
            json!({ "option": "skip-blocked" }),
        ));
    }
    if request.skip_blocked && request.fail_fast {
        return Err(FlowError::invalid(
            "flow_option_conflict",
            "--skip-blocked cannot be combined with --fail-fast",
            json!({ "option": "skip-blocked" }),
        ));
    }
    let flow = if let Some(source) = &request.flow {
        load_flow(source, &base.workspace)?
    } else if !request.steps.is_empty() {
        flow_from_steps(&request.steps)?
    } else {
        return Err(FlowError::invalid(
            "flow_source_missing",
            "flow run requires a flow id/path or at least one --step",
            json!({ "hint": "Pass <FLOW> (built-in id or .hifs path) or --step \"name key=value\"." }),
        ));
    };
    let params = resolve_flow_params(&flow.definition, &request.sets)?;
    let inputs = expand_inputs(request, &base.workspace)?;
    let format = effective_format(request, &flow)?;
    let planned = plan_outputs(request, &flow, &params, &inputs, &format)?;
    let mut jobs = Vec::with_capacity(planned.len());
    for planned_job in &planned {
        let job = compile_job_value(
            &flow.definition,
            &params,
            &planned_job.input.job_id,
            Some(planned_job.input.path.to_string_lossy().to_string()),
            &planned_job.output.to_string_lossy(),
            json!(planned_job.info.duration_sec),
            request.format.as_deref(),
            request.overwrite,
        )?;
        jobs.push(job);
    }
    let manifest = compile_manifest(jobs, &base.workspace);
    let text = serde_json::to_string(&manifest).map_err(|error| {
        FlowError::with_code(
            "INTERNAL_ERROR",
            format!("cannot serialize flow manifest: {error}"),
            json!({}),
        )
    })?;
    Ok(FlowBuild {
        input: BatchInput {
            text,
            display: flow.source.clone(),
            dir: base.workspace.clone(),
        },
        flow,
    })
}

#[derive(Debug, Clone)]
pub struct FlowOutcome {
    pub ok: bool,
    pub code: Option<String>,
    pub message: String,
    pub details: Value,
    pub result: Option<Value>,
    pub warnings: Vec<Warning>,
}

impl FlowOutcome {
    pub fn exit_code(&self) -> i32 {
        envelope::exit_code_for(self.code.as_deref())
    }

    fn success(result: Value) -> Self {
        Self {
            ok: true,
            code: None,
            message: String::new(),
            details: json!({}),
            result: Some(result),
            warnings: Vec::new(),
        }
    }

    fn failure(
        code: impl Into<String>,
        message: impl Into<String>,
        details: Value,
        result: Option<Value>,
    ) -> Self {
        Self {
            ok: false,
            code: Some(code.into()),
            message: message.into(),
            details,
            result,
            warnings: Vec::new(),
        }
    }
}

fn add_flow_roots(config: &mut HeadlessConfig, request: &FlowRunRequest, flow: &LoadedFlow) {
    for input in &request.inputs {
        if let Some(parent) = input.parent() {
            config.allow_read.push(parent.to_path_buf());
        }
    }
    if let Some(input_dir) = &request.input_dir {
        config.allow_read.push(input_dir.clone());
    }
    if let Some(output) = &request.output {
        if let Some(parent) = output.parent() {
            config.allow_write.push(parent.to_path_buf());
        }
    }
    if let Some(output_dir) = &request.output_dir {
        config.allow_write.push(output_dir.clone());
    }
    if let Some(report) = &request.report {
        if let Some(parent) = report.parent() {
            config.allow_write.push(parent.to_path_buf());
        }
    }
    if flow.source != "<--step>" {
        if let Some(parent) = Path::new(&flow.source).parent() {
            if !parent.as_os_str().is_empty() {
                config.allow_read.push(parent.to_path_buf());
            }
        }
    }
}

fn write_flow_report(
    path: &Path,
    report: &Value,
    config: &HeadlessConfig,
) -> Result<(), FlowError> {
    let session = crate::session::HeadlessSession::new(config.clone());
    let bytes = serde_json::to_vec_pretty(report).unwrap_or_default();
    let text = path.to_string_lossy().to_string();
    hifishifter_editor_service::path_safety::write_bytes_atomic(
        &session,
        &session.document.control,
        &text,
        "flow report",
        &bytes,
        config.overwrite,
    )
    .map(|_| ())
    .map_err(FlowError::from_failure)
}

/// Execute or preflight a flow request through the same batch executor.
pub fn run_flow(request: &FlowRunRequest, base: &HeadlessConfig) -> FlowOutcome {
    let mut owned_request = request.clone();
    owned_request.overwrite = request.overwrite || base.overwrite;
    let request = &owned_request;
    let mut config = base.clone();
    config.overwrite = request.overwrite;
    let build = match build_flow_run(request, &config) {
        Ok(build) => build,
        Err(error) => return FlowOutcome::failure(error.code, error.message, error.details, None),
    };
    add_flow_roots(&mut config, request, &build.flow);
    if request.check {
        let options = CheckOptions {
            summary: request.summary,
            max_errors: request.max_errors,
            jobs: request.jobs,
            fail_fast: request.fail_fast,
        };
        let (value, code) = check_batch(&build.input, &config, &options);
        return match code {
            None => FlowOutcome::success(value),
            Some(code) => {
                let verdict = value["preflight"]["verdict"].as_str().unwrap_or("blocked");
                let message = if verdict == "incomplete" {
                    "flow preflight incomplete: some steps could not be verified"
                } else {
                    "flow preflight failed"
                };
                FlowOutcome::failure(
                    code,
                    message,
                    json!({ "check": true, "preflight_verdict": verdict }),
                    Some(value),
                )
            }
        };
    }
    let options = BatchOptions {
        jobs: request.jobs,
        fail_fast: request.fail_fast,
        skip_blocked: request.skip_blocked,
        report_path: None,
    };
    let (report, _exit) = match run_batch(&build.input, &options, &config) {
        Ok(result) => result,
        Err(error) => return FlowOutcome::failure(error.code, error.message, error.details, None),
    };
    let report_value = serde_json::to_value(&report).unwrap_or(Value::Null);
    if let Some(path) = &request.report {
        if let Err(error) = write_flow_report(path, &report_value, &config) {
            return FlowOutcome::failure(
                error.code,
                error.message,
                error.details,
                Some(report_value),
            );
        }
    }
    if report.ok {
        return FlowOutcome::success(report_value);
    }
    let summary = &report.summary;
    let partial = summary.failed == 0 && summary.skipped > 0;
    let code = if partial {
        "BATCH_PARTIAL"
    } else {
        "BATCH_FAILED"
    };
    let message = if partial {
        format!(
            "flow completed: {} succeeded, {} skipped, {} failed",
            summary.succeeded, summary.skipped, summary.failed
        )
    } else {
        format!(
            "flow failed: {} job(s) failed, {} skipped, {} succeeded",
            summary.failed, summary.skipped, summary.succeeded
        )
    };
    FlowOutcome::failure(
        code,
        message,
        json!({ "summary": report_value["summary"], "status": report_value["status"] }),
        Some(report_value),
    )
}

/// Render a definition back to the line-oriented `.hifs` syntax.
pub fn render_flow_text(definition: &FlowDefinition) -> String {
    let mut lines = vec![
        "# hifs flow definition".to_string(),
        "# Edit the params and steps, then run: hifs flow run <this-file> --input <FILE> --output <FILE>".to_string(),
    ];
    for param in &definition.params {
        let mut line = format!(
            "param {} {} = {}",
            param.name,
            param.input_type.as_str(),
            render_flow_value(&param.default)
        );
        if let (Some(min), Some(max)) = (param.min, param.max) {
            line.push_str(&format!(" [{}..{}]", number_text(min), number_text(max)));
        }
        lines.push(line);
    }
    for var in &definition.vars {
        lines.push(format!("var {} = {}", var.name, var.expr));
    }
    for step in &definition.steps {
        match step {
            FlowStep::Call { name, arguments } => {
                let mut line = format!("step {name}");
                for (key, value) in arguments {
                    line.push(' ');
                    line.push_str(key);
                    line.push('=');
                    line.push_str(&render_flow_value(value));
                }
                lines.push(line);
            }
            FlowStep::Raw { operation } => {
                lines.push(format!(
                    "raw {}",
                    serde_json::to_string(operation).unwrap_or_else(|_| "{}".into())
                ));
            }
        }
    }
    let output = serde_json::to_value(&definition.output).unwrap_or(Value::Null);
    if let Some(object) = output.as_object() {
        if !object.is_empty() {
            let mut line = String::from("output");
            for (key, value) in object {
                line.push(' ');
                line.push_str(key);
                line.push('=');
                line.push_str(&render_flow_value(value));
            }
            lines.push(line);
        }
    }
    lines.push(String::new());
    lines.join("\n")
}

fn number_text(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{}", value as i64)
    } else {
        value.to_string()
    }
}

fn render_flow_value(value: &Value) -> String {
    match value {
        Value::String(text) => {
            if text.starts_with('$') || text.contains("{{") {
                text.clone()
            } else if text
                .chars()
                .any(|ch| ch.is_whitespace() || ch == '#' || ch == '"')
            {
                serde_json::to_string(text).unwrap_or_else(|_| text.clone())
            } else {
                text.clone()
            }
        }
        Value::Number(number) => number.to_string(),
        Value::Bool(value) => value.to_string(),
        other => serde_json::to_string(other).unwrap_or_else(|_| other.to_string()),
    }
}

/// Compile a one-job preview manifest for `hifs flow show --compiled`.
pub fn compile_flow_preview(
    definition: &FlowDefinition,
    params: &Map<String, Value>,
    workspace: &Path,
) -> Result<Value, FlowError> {
    let job = compile_job_value(
        definition,
        params,
        "preview",
        None,
        "{{output_path}}",
        json!("{{input.duration_sec}}"),
        None,
        false,
    )?;
    let manifest = compile_manifest(vec![job], workspace);
    serde_json::to_value(&manifest).map_err(|error| {
        FlowError::with_code(
            "INTERNAL_ERROR",
            format!("cannot serialize flow preview: {error}"),
            json!({}),
        )
    })
}

/// The export window a flow will use and which rule produced its end.
///
/// `hifs flow show` reports this next to the definition so a flow author can
/// see the effective window without compiling a manifest.
pub fn flow_output_window(
    definition: &FlowDefinition,
    params: &Map<String, Value>,
) -> Result<Value, FlowError> {
    let mut available: HashSet<String> = params.keys().cloned().collect();
    available.extend(definition.vars.iter().map(|var| var.name.clone()));
    let CompiledFlow { operations, .. } = compile_flow_operations(definition, &available)?;
    let (end_sec, source) = flow_export_end_sec(
        &definition.output,
        &operations,
        json!("{{input.duration_sec}}"),
    );
    Ok(json!({
        "start_sec": definition
            .output
            .start_sec
            .as_ref()
            .map(FlowNumber::to_json)
            .unwrap_or_else(|| json!(0.0)),
        "end_sec": end_sec,
        "end_sec_source": source.as_str(),
    }))
}

/// Public helper for the CLI's `flow show --definition` effective defaults.
pub fn definition_with_effective_params(
    definition: &FlowDefinition,
    params: &Map<String, Value>,
) -> FlowDefinition {
    effective_definition(definition, params)
}

/// Public helper for `flow show`/compile validation of inline step strings.
pub fn parse_inline_step(text: &str) -> Result<FlowStep, FlowError> {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("raw") {
        if rest.is_empty() || rest.chars().next().is_some_and(|ch| ch.is_whitespace()) {
            return parse_raw_line(rest, "<--step>", 1, 1);
        }
    }
    parse_step_line(trimmed, "<--step>", 1, 1)
}

/// Validate and compile a flow definition for tests and diagnostics.
pub fn compile_flow_definition(
    definition: &FlowDefinition,
    params: &Map<String, Value>,
    workspace: &Path,
) -> Result<BatchManifest, FlowError> {
    let mut available: HashSet<String> = params.keys().cloned().collect();
    available.extend(definition.vars.iter().map(|var| var.name.clone()));
    let CompiledFlow {
        operations,
        vars: flow_vars,
        ..
    } = compile_flow_operations(definition, &available)?;
    let job = BatchJob {
        id: "preview".to_string(),
        project: Some(BatchProject::Scratch {
            name: definition.name.clone().or_else(|| definition.id.clone()),
        }),
        input_audio: None,
        vars: flow_job_vars(definition, params, flow_vars),
        steps: vec![BatchStep {
            tool: "hfs_edit".to_string(),
            arguments: json!({ "operations": operations }),
            save_as: None,
            export_end_sec_source: None,
        }],
    };
    Ok(compile_manifest(vec![job], workspace))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flow_parser_accepts_params_vars_steps_and_output() {
        let text = r#"
# example
param target_midi number = 60 [0..127]
param depth number = 0.25 [0..12]
var fade = min($depth, input.duration_sec * 0.20)
step flatten-to-note target_midi=$target_midi
step vibrato depth=$depth attack_sec=$fade
output peak_guard_dbfs=-1
"#;
        let flow = parse_flow_text(text, "example.hifs").unwrap();
        assert_eq!(flow.params.len(), 2);
        assert_eq!(
            flow.vars[0].expr,
            "min(vars.depth, input.duration_sec * 0.20)"
        );
        assert_eq!(flow.steps.len(), 2);
        assert_eq!(flow.output.peak_guard_dbfs, Some(-1.0));
    }

    #[test]
    fn flow_parser_reports_line_and_column() {
        let error =
            parse_flow_text("param x number = 60\nstep missing-step\n", "bad.hifs").unwrap_err();
        assert_eq!(error.details["reason"], "flow_unknown_step");
        assert_eq!(error.details["line"], 2);
    }

    #[test]
    fn flow_output_accepts_variable_reference() {
        let flow = parse_flow_text(
            "var out_sec = input.duration_sec * 2\nstep flatten-to-note target_midi=60\noutput end_sec=$out_sec\n",
            "example.hifs",
        )
        .unwrap();
        assert_eq!(
            flow.output.end_sec,
            Some(FlowNumber::Var("$out_sec".to_string()))
        );
        assert_eq!(
            flow.output.end_sec.as_ref().map(FlowNumber::to_json),
            Some(json!("{{vars.out_sec}}"))
        );
    }

    #[test]
    fn flow_output_accepts_canonical_placeholder_reference() {
        let flow = parse_flow_text(
            "var out_sec = input.duration_sec * 2\nstep flatten-to-note target_midi=60\noutput end_sec=\"{{vars.out_sec}}\"\n",
            "example.hifs",
        )
        .unwrap();
        assert_eq!(
            flow.output.end_sec,
            Some(FlowNumber::Var("$out_sec".to_string()))
        );
        assert_eq!(
            flow.output.end_sec.as_ref().map(FlowNumber::to_json),
            Some(json!("{{vars.out_sec}}"))
        );
    }

    #[test]
    fn flow_output_literal_number_is_unchanged() {
        let flow = parse_flow_text(
            "step flatten-to-note target_midi=60\noutput end_sec=2.5\n",
            "example.hifs",
        )
        .unwrap();
        assert_eq!(flow.output.end_sec, Some(FlowNumber::Literal(2.5)));
        assert_eq!(
            flow.output.end_sec.as_ref().map(FlowNumber::to_json),
            Some(json!(2.5))
        );
    }

    #[test]
    fn flow_output_unknown_reference_reports_available() {
        let error = parse_flow_text(
            "var out_sec = input.duration_sec * 2\nstep flatten-to-note target_midi=60\noutput end_sec=$nope\n",
            "example.hifs",
        )
        .unwrap_err();
        assert_eq!(error.details["reason"], "flow_output_var_unknown");
        assert_eq!(error.details["field"], "output.end_sec");
        assert_eq!(error.details["reference"], "nope");
        assert!(error.details["available"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item == "out_sec"));
    }

    #[test]
    fn flow_output_partial_reference_invalid() {
        let error = parse_flow_text(
            "var out_sec = input.duration_sec * 2\nstep flatten-to-note target_midi=60\noutput end_sec=\"2 * $out_sec\"\n",
            "example.hifs",
        )
        .unwrap_err();
        assert_eq!(error.details["reason"], "flow_output_value_invalid");
        assert_eq!(error.details["field"], "output.end_sec");
        assert_eq!(error.details["value"], "2 * $out_sec");
        assert_eq!(error.details["allowed"], json!(["number", "$name"]));
    }

    #[test]
    fn flow_output_start_sec_accepts_variable_reference() {
        let flow = parse_flow_text(
            "var skip = 0.5\nstep flatten-to-note target_midi=60\noutput start_sec=$skip end_sec=2.5\n",
            "example.hifs",
        )
        .unwrap();
        assert_eq!(
            flow.output.start_sec,
            Some(FlowNumber::Var("$skip".to_string()))
        );
        assert_eq!(flow.output.end_sec, Some(FlowNumber::Literal(2.5)));
    }

    fn preview_export_end(flow: &FlowDefinition) -> Value {
        let params = resolve_flow_params(flow, &[]).unwrap();
        let manifest = compile_flow_preview(flow, &params, Path::new(".")).unwrap();
        manifest["jobs"][0]["steps"][2]["arguments"]["end_sec"].clone()
    }

    #[test]
    fn flow_preview_default_export_end_follows_last_set_project_length() {
        let flow = parse_flow_text(
            "var out_sec = input.duration_sec * 2\nraw {\"kind\":\"set_project_length\",\"seconds\":1.0}\nraw {\"kind\":\"set_project_length\",\"seconds\":\"{{vars.out_sec}}\"}\nstep flatten-to-note target_midi=60\n",
            "example.hifs",
        )
        .unwrap();
        assert_eq!(preview_export_end(&flow), json!("{{vars.out_sec}}"));
    }

    #[test]
    fn flow_preview_default_export_end_accepts_literal_set_project_length() {
        let flow = parse_flow_text(
            "raw {\"kind\":\"set_project_length\",\"seconds\":3.5}\nstep flatten-to-note target_midi=60\n",
            "example.hifs",
        )
        .unwrap();
        assert_eq!(preview_export_end(&flow), json!(3.5));
    }

    #[test]
    fn flow_preview_default_export_end_unchanged_without_set_project_length() {
        let flow =
            parse_flow_text("step flatten-to-note target_midi=60\n", "example.hifs").unwrap();
        assert_eq!(preview_export_end(&flow), json!("{{input.duration_sec}}"));
    }

    #[test]
    fn flow_preview_explicit_output_end_sec_wins() {
        let flow = parse_flow_text(
            "var out_sec = input.duration_sec * 2\nraw {\"kind\":\"set_project_length\",\"seconds\":3.0}\nstep flatten-to-note target_midi=60\noutput end_sec=$out_sec\n",
            "example.hifs",
        )
        .unwrap();
        assert_eq!(preview_export_end(&flow), json!("{{vars.out_sec}}"));

        let literal = parse_flow_text(
            "raw {\"kind\":\"set_project_length\",\"seconds\":3.0}\nstep flatten-to-note target_midi=60\noutput end_sec=2.5\n",
            "example.hifs",
        )
        .unwrap();
        assert_eq!(preview_export_end(&literal), json!(2.5));
    }

    #[test]
    fn time_stretch_step_compiles_to_ops() {
        let flow = parse_flow_text("step time-stretch factor=2\n", "stretch.hifs").unwrap();
        let params = resolve_flow_params(&flow, &[]).unwrap();
        let manifest = compile_flow_preview(&flow, &params, Path::new(".")).unwrap();
        let job = &manifest["jobs"][0];
        let operations = job["steps"][0]["arguments"]["operations"]
            .as_array()
            .unwrap();
        let patch = operations
            .iter()
            .find(|operation| operation["kind"] == "patch_clip")
            .expect("patch_clip operation");
        assert_eq!(patch["patch"]["playback_rate"], "{{vars.__ts_0_rate}}");
        assert_eq!(patch["patch"]["length_sec"], "{{vars.__ts_0_len}}");
        assert!(operations
            .iter()
            .any(|operation| operation["kind"] == "set_project_length"
                && operation["seconds"] == "{{vars.__ts_0_len}}"));
        assert_eq!(
            job["steps"][2]["arguments"]["end_sec"],
            "{{vars.__ts_0_len}}"
        );
        assert_eq!(job["vars"][0]["name"], "__ts_0_len");
        assert_eq!(job["vars"][0]["expr"], "input.duration_sec * 2");
        assert_eq!(job["vars"][1]["name"], "__ts_0_rate");
        assert_eq!(job["vars"][1]["expr"], "1 / 2");
    }

    #[test]
    fn time_stretch_step_reads_the_factor_from_a_param() {
        let flow = parse_flow_text(
            "param stretch_factor number = 2 [0.5..4]\nstep time-stretch factor=$stretch_factor\n",
            "stretch.hifs",
        )
        .unwrap();
        let params = resolve_flow_params(&flow, &[]).unwrap();
        let manifest = compile_flow_preview(&flow, &params, Path::new(".")).unwrap();
        let job = &manifest["jobs"][0];
        assert_eq!(
            job["vars"][1]["expr"],
            "input.duration_sec * vars.stretch_factor"
        );
        assert_eq!(job["vars"][2]["expr"], "1 / vars.stretch_factor");
    }

    #[test]
    fn raw_unquoted_reference_reports_quote_hint() {
        let error = parse_flow_text(
            "var out_sec = input.duration_sec * 2\nraw {\"kind\":\"patch_clip\",\"clip_id\":\"main_clip\",\"patch\":{\"length_sec\":$out_sec}}\n",
            "example.hifs",
        )
        .unwrap_err();
        assert_eq!(error.details["reason"], "flow_syntax");
        assert_eq!(error.details["bare_reference"], "out_sec");
        assert!(error.message.contains("quote $name"), "{}", error.message);
    }

    #[test]
    fn flow_step_default_end_sec_follows_time_stretch() {
        let flow = parse_flow_text(
            "step time-stretch factor=2\nstep flatten-to-note target_midi=60\n",
            "stretch.hifs",
        )
        .unwrap();
        let params = resolve_flow_params(&flow, &[]).unwrap();
        let manifest = compile_flow_preview(&flow, &params, Path::new(".")).unwrap();
        let operations = manifest["jobs"][0]["steps"][0]["arguments"]["operations"]
            .as_array()
            .unwrap();
        let transform = operations
            .iter()
            .find(|operation| operation["kind"] == "transform_curve")
            .unwrap();
        assert_eq!(transform["end_sec"], "{{vars.__ts_0_len}}");
    }

    #[test]
    fn flow_step_default_end_sec_still_follows_input_without_length_changes() {
        let flow = parse_flow_text("step flatten-to-note target_midi=60\n", "flat.hifs").unwrap();
        let params = resolve_flow_params(&flow, &[]).unwrap();
        let manifest = compile_flow_preview(&flow, &params, Path::new(".")).unwrap();
        let operations = manifest["jobs"][0]["steps"][0]["arguments"]["operations"]
            .as_array()
            .unwrap();
        let transform = operations
            .iter()
            .find(|operation| operation["kind"] == "transform_curve")
            .unwrap();
        assert_eq!(transform["end_sec"], "{{input.duration_sec}}");
    }

    #[test]
    fn flow_trim_step_sets_the_export_end_and_composes_with_time_stretch() {
        let flow = parse_flow_text(
            "step trim source_start_sec=1 source_end_sec=2\n",
            "trim.hifs",
        )
        .unwrap();
        let params = resolve_flow_params(&flow, &[]).unwrap();
        let manifest = compile_flow_preview(&flow, &params, Path::new(".")).unwrap();
        let job = &manifest["jobs"][0];
        assert_eq!(
            job["steps"][2]["arguments"]["end_sec"],
            "{{vars.__trim_0_len}}"
        );
        assert_eq!(
            job["steps"][2]["export_end_sec_source"],
            "set_project_length"
        );

        let after_stretch = parse_flow_text(
            "step time-stretch factor=2\nstep trim source_start_sec=0 source_end_sec=1\n",
            "stretch-trim.hifs",
        )
        .unwrap();
        let params = resolve_flow_params(&after_stretch, &[]).unwrap();
        let manifest = compile_flow_preview(&after_stretch, &params, Path::new(".")).unwrap();
        let vars = manifest["jobs"][0]["vars"].as_array().unwrap();
        assert!(vars.iter().any(|var| var["name"] == "__trim_1_len"
            && var["expr"] == "((1) - (0)) / (vars.__ts_0_rate)"));

        let before_stretch = parse_flow_text(
            "step trim source_start_sec=0 source_end_sec=1\nstep time-stretch factor=2\n",
            "trim-stretch.hifs",
        )
        .unwrap();
        let params = resolve_flow_params(&before_stretch, &[]).unwrap();
        let manifest = compile_flow_preview(&before_stretch, &params, Path::new(".")).unwrap();
        let vars = manifest["jobs"][0]["vars"].as_array().unwrap();
        assert!(vars
            .iter()
            .any(|var| var["name"] == "__ts_1_len" && var["expr"] == "vars.__trim_0_len * 2"));
        assert!(vars
            .iter()
            .any(|var| var["name"] == "__ts_1_rate" && var["expr"] == "1 / 2"));
    }

    #[test]
    fn dollar_reference_substitution_preserves_exact_type_placeholders() {
        let names: HashSet<String> = ["target_midi".to_string()].into_iter().collect();
        let value = substitute_dollar_refs(&json!("$target_midi"), &names).unwrap();
        assert_eq!(value, json!("{{vars.target_midi}}"));
    }
}
