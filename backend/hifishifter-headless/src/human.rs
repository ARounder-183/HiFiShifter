//! Human-readable rendering for the default `hifs` text output.
//!
//! `--json` stays the stable machine contract (`hifs-headless/1`). Without it
//! every command prints the concise, line-oriented text built here. Text is
//! deliberately not a parsing contract: labels may change between releases and
//! locales. Scripts and agents that need structure ask for `--json`.

use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

static JSON_MODE: AtomicBool = AtomicBool::new(false);

/// Switch between the default text output and the `hifs-headless/1` envelope.
pub fn set_json_mode(enabled: bool) {
    JSON_MODE.store(enabled, Ordering::Relaxed);
}

/// True when the caller asked for the machine-readable JSON envelope.
pub fn json_mode() -> bool {
    JSON_MODE.load(Ordering::Relaxed)
}

/// Render one `hifs-headless/1` envelope as human text (no trailing newline).
pub fn render(value: &Value) -> String {
    let success = value.get("ok").and_then(Value::as_bool) == Some(true);
    let lines = if success {
        render_success(value)
    } else {
        render_failure(value)
    };
    lines.join("\n")
}

fn render_success(value: &Value) -> Vec<String> {
    let command = value
        .get("command")
        .and_then(Value::as_str)
        .unwrap_or("hifs");
    let result = value.get("result").cloned().unwrap_or(Value::Null);
    let mut lines = render_result(command, &result);
    append_warnings(&mut lines, value);
    lines
}

fn render_failure(value: &Value) -> Vec<String> {
    let command = value
        .get("command")
        .and_then(Value::as_str)
        .unwrap_or("hifs");
    let code = value
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("INTERNAL_ERROR");
    let message = value.get("message").and_then(Value::as_str).unwrap_or("");
    let mut lines = vec![format!("hifs: error[{code}]: {message}")];
    if let Some(hint) = value.get("hint").and_then(Value::as_str) {
        let hint = hint.trim();
        if !hint.is_empty() && hint != message && !message.contains(hint) {
            lines.push(format!("  hint: {hint}"));
        }
    }
    if let Some(details) = value.get("details") {
        append_details(&mut lines, details);
    }
    append_warnings(&mut lines, value);
    if let Some(result) = value.get("result") {
        if !result.is_null() {
            lines.push(String::new());
            lines.extend(render_result(command, result));
        }
    }
    lines
}

fn render_result(command: &str, result: &Value) -> Vec<String> {
    match command {
        "flow list" => render_flow_list(result),
        "flow show" => render_flow_show(result),
        "flow run" | "batch" => render_batch_result(result),
        "verify" => render_verify(result),
        "validate" => render_validate(result),
        "version" => render_version(result),
        "describe" => render_describe(result),
        _ => render_generic(command, result),
    }
}

fn render_generic(command: &str, result: &Value) -> Vec<String> {
    let mut lines = vec![format!("{command}: ok")];
    push_tree(&mut lines, result, 2);
    lines
}

fn append_warnings(lines: &mut Vec<String>, value: &Value) {
    let Some(warnings) = value.get("warnings").and_then(Value::as_array) else {
        return;
    };
    for warning in warnings {
        let code = warning
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("WARNING");
        let message = warning.get("message").and_then(Value::as_str).unwrap_or("");
        match warning.get("path").and_then(Value::as_str) {
            Some(path) => lines.push(format!("warning: {code}: {message} ({path})")),
            None => lines.push(format!("warning: {code}: {message}")),
        }
    }
}

fn append_details(lines: &mut Vec<String>, details: &Value) {
    let Some(map) = details.as_object() else {
        return;
    };
    for (key, value) in map {
        if matches!(key.as_str(), "next_action" | "hint" | "usage" | "remedies") {
            continue;
        }
        match value {
            Value::String(text) => lines.push(format!("  {key}: {text}")),
            Value::Number(_) | Value::Bool(_) => lines.push(format!("  {key}: {value}")),
            Value::Array(items) if !items.is_empty() && items.iter().all(Value::is_string) => {
                let text = items
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(format!("  {key}: {text}"));
            }
            _ => {}
        }
    }
    if let Some(remedies) = details.get("remedies").and_then(Value::as_array) {
        if !remedies.is_empty() {
            let kinds = remedies
                .iter()
                .filter_map(|remedy| remedy.get("kind").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!("  remedies: {kinds}"));
        }
    }
}

fn scalar_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        Value::Bool(true) => "true".to_string(),
        Value::Bool(false) => "false".to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

fn number_text(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{}", value as i64)
    } else {
        value.to_string()
    }
}

fn push_tree(lines: &mut Vec<String>, value: &Value, indent: usize) {
    let pad = " ".repeat(indent);
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                push_tree_field(lines, key, item, indent);
            }
        }
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::Object(_) | Value::Array(_) => {
                        lines.push(format!("{pad}-"));
                        push_tree(lines, item, indent + 2);
                    }
                    _ => lines.push(format!("{pad}- {}", scalar_text(item))),
                }
            }
        }
        other => lines.push(format!("{pad}{}", scalar_text(other))),
    }
}

fn push_tree_field(lines: &mut Vec<String>, key: &str, value: &Value, indent: usize) {
    let pad = " ".repeat(indent);
    match value {
        Value::Object(map) if !map.is_empty() => {
            lines.push(format!("{pad}{key}:"));
            push_tree(lines, value, indent + 2);
        }
        Value::Array(items)
            if !items.is_empty()
                && items
                    .iter()
                    .all(|item| !item.is_object() && !item.is_array()) =>
        {
            let text = items.iter().map(scalar_text).collect::<Vec<_>>().join(", ");
            lines.push(format!("{pad}{key}: {text}"));
        }
        Value::Array(items) if !items.is_empty() => {
            lines.push(format!("{pad}{key}:"));
            push_tree(lines, value, indent + 2);
        }
        Value::Null => lines.push(format!("{pad}{key}: null")),
        _ => lines.push(format!("{pad}{key}: {}", scalar_text(value))),
    }
}

fn flow_param_line(param: &Value) -> String {
    flow_param_line_with_value(param, None)
}

fn flow_param_line_with_value(param: &Value, value: Option<&Value>) -> String {
    let name = param.get("name").and_then(Value::as_str).unwrap_or("?");
    let input_type = param.get("type").and_then(Value::as_str).unwrap_or("?");
    let mut line = format!("{name}: {input_type}");
    if let Some(default) = value.or_else(|| param.get("default")) {
        line.push_str(&format!(" = {}", scalar_text(default)));
    }
    if let (Some(min), Some(max)) = (
        param.get("min").and_then(Value::as_f64),
        param.get("max").and_then(Value::as_f64),
    ) {
        line.push_str(&format!(" [{}..{}]", number_text(min), number_text(max)));
    }
    if let Some(unit) = param.get("unit").and_then(Value::as_str) {
        line.push_str(&format!(" {unit}"));
    }
    if let Some(description) = param.get("description").and_then(Value::as_str) {
        line.push_str(&format!("  {description}"));
    }
    line
}

fn flow_step_line(step: &Value) -> String {
    match step.get("type").and_then(Value::as_str) {
        Some("call") => {
            let mut text = step
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("?")
                .to_string();
            if let Some(arguments) = step.get("arguments").and_then(Value::as_object) {
                for (key, value) in arguments {
                    text.push(' ');
                    text.push_str(key);
                    text.push('=');
                    text.push_str(&scalar_text(value));
                }
            }
            text
        }
        Some("raw") => format!(
            "raw {}",
            step.get("operation")
                .map(Value::to_string)
                .unwrap_or_default()
        ),
        _ => step.to_string(),
    }
}

fn push_definition(lines: &mut Vec<String>, definition: &Value, include_params: bool) {
    if include_params {
        if let Some(params) = definition.get("params").and_then(Value::as_array) {
            if !params.is_empty() {
                lines.push("params:".to_string());
                for param in params {
                    lines.push(format!("  {}", flow_param_line(param)));
                }
            }
        }
    }
    if let Some(vars) = definition.get("vars").and_then(Value::as_array) {
        if !vars.is_empty() {
            lines.push("vars:".to_string());
            for variable in vars {
                let name = variable.get("name").and_then(Value::as_str).unwrap_or("?");
                let expr = variable.get("expr").and_then(Value::as_str).unwrap_or("");
                lines.push(format!("  {name} = {expr}"));
            }
        }
    }
    if let Some(steps) = definition.get("steps").and_then(Value::as_array) {
        lines.push("steps:".to_string());
        for (index, step) in steps.iter().enumerate() {
            lines.push(format!("  {}. {}", index + 1, flow_step_line(step)));
        }
    }
    if let Some(output) = definition.get("output").and_then(Value::as_object) {
        if !output.is_empty() {
            lines.push("output:".to_string());
            for (key, value) in output {
                lines.push(format!("  {key}: {}", scalar_text(value)));
            }
        }
    }
}

fn render_flow_list(result: &Value) -> Vec<String> {
    let mut lines = Vec::new();
    let Some(flows) = result.get("flows").and_then(Value::as_array) else {
        return lines;
    };
    for (index, flow) in flows.iter().enumerate() {
        if index > 0 {
            lines.push(String::new());
        }
        let id = flow.get("id").and_then(Value::as_str).unwrap_or("?");
        let title = flow.get("title").and_then(Value::as_str).unwrap_or("");
        if title.is_empty() {
            lines.push(id.to_string());
        } else {
            lines.push(format!("{id} — {title}"));
        }
        if let Some(summary) = flow.get("summary").and_then(Value::as_str) {
            lines.push(format!("  {summary}"));
        }
        if let Some(requires) = flow.get("requires").and_then(Value::as_array) {
            if !requires.is_empty() {
                let text = requires
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(format!("  requires: {text}"));
            }
        }
        if let Some(params) = flow.get("params").and_then(Value::as_array) {
            for param in params {
                lines.push(format!("  {}", flow_param_line(param)));
            }
        }
    }
    lines
}

fn render_flow_show(result: &Value) -> Vec<String> {
    match result.get("schema").and_then(Value::as_str) {
        Some("hifs-flow/1") => {
            let mut lines = Vec::new();
            if let Some(id) = result.get("id").and_then(Value::as_str) {
                lines.push(id.to_string());
            }
            push_definition(&mut lines, result, true);
            lines
        }
        Some("hifs-headless-batch/1") => render_compiled_flow(result),
        _ => render_flow_show_detail(result),
    }
}

fn render_compiled_flow(manifest: &Value) -> Vec<String> {
    let jobs = manifest
        .get("jobs")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let mut lines = vec![format!("compiled hifs-headless-batch/1: {jobs} job(s)")];
    if let Some(jobs) = manifest.get("jobs").and_then(Value::as_array) {
        for job in jobs {
            let id = job.get("id").and_then(Value::as_str).unwrap_or("?");
            let steps = job
                .get("steps")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(0);
            lines.push(format!("  {id}: {steps} step(s)"));
        }
    }
    lines
}

fn render_flow_show_detail(result: &Value) -> Vec<String> {
    let mut lines = Vec::new();
    let flow = result.get("flow");
    if let Some(flow) = flow {
        let id = flow.get("id").and_then(Value::as_str).unwrap_or("?");
        let title = flow.get("title").and_then(Value::as_str).unwrap_or("");
        if title.is_empty() {
            lines.push(id.to_string());
        } else {
            lines.push(format!("{id} — {title}"));
        }
        if let Some(summary) = flow.get("summary").and_then(Value::as_str) {
            lines.push(format!("  {summary}"));
        }
        if let Some(requires) = flow.get("requires").and_then(Value::as_array) {
            if !requires.is_empty() {
                let text = requires
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                lines.push(format!("  requires: {text}"));
            }
        }
    }
    if let Some(params) = result.get("params").and_then(Value::as_object) {
        lines.push("params:".to_string());
        for (name, value) in params {
            let summary = flow
                .and_then(|flow| flow.get("params"))
                .and_then(Value::as_array)
                .and_then(|items| {
                    items.iter().find(|item| {
                        item.get("name").and_then(Value::as_str) == Some(name.as_str())
                    })
                });
            match summary {
                Some(summary) => lines.push(format!(
                    "  {}",
                    flow_param_line_with_value(summary, Some(value))
                )),
                None => lines.push(format!("  {name}: {}", scalar_text(value))),
            }
        }
    }
    if let Some(definition) = result.get("definition") {
        push_definition(&mut lines, definition, false);
    }
    if let Some(window) = result.get("output_window") {
        let window_number = |key: &str, fallback: &str| match window.get(key) {
            Some(Value::Number(number)) => number
                .as_f64()
                .map(number_text)
                .unwrap_or_else(|| number.to_string()),
            Some(value) => scalar_text(value),
            None => fallback.to_string(),
        };
        let start = window_number("start_sec", "0");
        let end = window_number("end_sec", "");
        let suffix = match window.get("end_sec_source").and_then(Value::as_str) {
            Some("output.end_sec") => " (from output.end_sec)",
            Some("set_project_length") => " (from set_project_length)",
            _ => " (default)",
        };
        lines.push(format!(
            "export window: start_sec={start} end_sec={end}{suffix}"
        ));
    }
    if let Some(catalog) = result.get("step_catalog").and_then(Value::as_array) {
        let names = catalog
            .iter()
            .filter_map(|step| step.get("name").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(", ");
        if !names.is_empty() {
            lines.push(format!("step catalog: {names}"));
        }
    }
    lines
}

fn render_batch_result(result: &Value) -> Vec<String> {
    if result.get("check").and_then(Value::as_bool) == Some(true) {
        return render_check_result(result);
    }
    let mut lines = Vec::new();
    if let Some(jobs) = result.get("jobs").and_then(Value::as_array) {
        for job in jobs {
            lines.push(render_job_line(job));
            if job.get("ok").and_then(Value::as_bool) != Some(true)
                && job.get("skipped").and_then(Value::as_bool) != Some(true)
            {
                if let Some(code) = job.get("code").and_then(Value::as_str) {
                    let message = job.get("message").and_then(Value::as_str).unwrap_or("");
                    lines.push(format!("  {code}: {message}"));
                }
            }
        }
    }
    if let Some(summary) = result.get("summary").and_then(Value::as_object) {
        lines.push(format!(
            "summary: jobs={} succeeded={} failed={} skipped={}",
            summary.get("jobs").and_then(Value::as_u64).unwrap_or(0),
            summary
                .get("succeeded")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            summary.get("failed").and_then(Value::as_u64).unwrap_or(0),
            summary.get("skipped").and_then(Value::as_u64).unwrap_or(0),
        ));
    }
    lines
}

fn render_job_line(job: &Value) -> String {
    let id = job.get("id").and_then(Value::as_str).unwrap_or("?");
    if job.get("skipped").and_then(Value::as_bool) == Some(true) {
        return format!("skipped  {id}");
    }
    let ok = job.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let mut line = format!("{}  {id}", if ok { "ok" } else { "failed" });
    if let Some(output) = job
        .get("outputs")
        .and_then(Value::as_array)
        .and_then(|outputs| outputs.first())
        .and_then(|output| output.get("path"))
        .and_then(Value::as_str)
    {
        line.push_str(&format!(" -> {output}"));
    }
    if let Some(elapsed) = job.get("elapsed_ms").and_then(Value::as_u64) {
        if elapsed > 0 {
            line.push_str(&format!("  {:.1}s", elapsed as f64 / 1000.0));
        }
    }
    line
}

fn render_check_result(result: &Value) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(preflight) = result.get("preflight") {
        let verdict = preflight
            .get("verdict")
            .and_then(Value::as_str)
            .unwrap_or("?");
        let action = preflight
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("?");
        lines.push(format!("preflight: {verdict} (action: {action})"));
        lines.push(format!(
            "checked: {} step(s), planned: {}, assumed: {}, unverified: {}",
            preflight
                .get("checked_steps")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            preflight
                .get("planned_steps")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            preflight
                .get("assumed_steps")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            preflight
                .get("unverified_steps")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(0),
        ));
    }
    if let Some(jobs) = result.get("jobs").and_then(Value::as_array) {
        for job in jobs {
            let id = job.get("id").and_then(Value::as_str).unwrap_or("?");
            let verdict = job.get("verdict").and_then(Value::as_str).unwrap_or("?");
            lines.push(format!("  {id}: {verdict}"));
        }
    }
    if let Some(errors) = result.get("errors").and_then(Value::as_array) {
        for error in errors {
            let code = error.get("code").and_then(Value::as_str).unwrap_or("?");
            let message = error.get("message").and_then(Value::as_str).unwrap_or("");
            lines.push(format!("  error: {code}: {message}"));
        }
    }
    lines
}

fn render_verify(result: &Value) -> Vec<String> {
    let checked = result.get("checked").and_then(Value::as_u64).unwrap_or(0);
    let failures = result
        .get("failures")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let mut lines = vec![format!("verify: {checked} checked, {failures} failed")];
    if let Some(failures) = result.get("failures").and_then(Value::as_array) {
        for failure in failures {
            let path = failure.get("path").and_then(Value::as_str).unwrap_or("?");
            let reason = failure.get("reason").and_then(Value::as_str).unwrap_or("?");
            lines.push(format!("  {path}: {reason}"));
        }
    }
    lines
}

fn render_validate(result: &Value) -> Vec<String> {
    let ok = result.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let mut lines = vec![format!("validate: {}", if ok { "ok" } else { "failed" })];
    if let Some(summary) = result.get("summary") {
        lines.push(format!(
            "  tracks: {}  clips: {}  takes: {}  missing_media: {}  errors: {}  warnings: {}",
            summary.get("tracks").and_then(Value::as_u64).unwrap_or(0),
            summary.get("clips").and_then(Value::as_u64).unwrap_or(0),
            summary.get("takes").and_then(Value::as_u64).unwrap_or(0),
            summary
                .get("missing_media")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            summary.get("errors").and_then(Value::as_u64).unwrap_or(0),
            summary.get("warnings").and_then(Value::as_u64).unwrap_or(0),
        ));
    }
    if let Some(findings) = result.get("findings").and_then(Value::as_array) {
        for finding in findings {
            let severity = finding
                .get("severity")
                .and_then(Value::as_str)
                .unwrap_or("?");
            let code = finding.get("code").and_then(Value::as_str).unwrap_or("?");
            let message = finding.get("message").and_then(Value::as_str).unwrap_or("");
            let path = finding.get("path").and_then(Value::as_str).unwrap_or("");
            lines.push(format!("  {severity}: {code}: {message} ({path})"));
        }
    }
    lines
}

fn render_version(result: &Value) -> Vec<String> {
    let version = result.get("version").and_then(Value::as_str).unwrap_or("?");
    let commit = result
        .get("commitShort")
        .or_else(|| result.get("commit"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let mut line = format!("hifs {version}");
    if !commit.is_empty() {
        line.push_str(&format!(" ({commit}"));
        if result.get("dirty").and_then(Value::as_bool) == Some(true) {
            line.push_str(", dirty");
        }
        line.push(')');
    }
    vec![line]
}

fn render_describe(result: &Value) -> Vec<String> {
    let is_overview = result.get("tools").is_some() && result.get("operations").is_some();
    if !is_overview {
        return render_generic("describe", result);
    }
    let mut lines = Vec::new();
    let version = result.get("version").and_then(Value::as_str).unwrap_or("?");
    let surface = result
        .get("surface")
        .and_then(Value::as_str)
        .unwrap_or("headless");
    let protocol = result
        .get("protocol_version")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    lines.push(format!("hifs {version} ({surface}, protocol {protocol})"));
    if let Some(workspace) = result
        .get("paths")
        .and_then(|paths| paths.get("workspace"))
        .and_then(Value::as_str)
    {
        lines.push(format!("workspace: {workspace}"));
    }
    if let Some(status) = result
        .get("models")
        .and_then(|models| models.get("status"))
        .and_then(Value::as_str)
    {
        lines.push(format!("models: {status}"));
    }
    lines.push(format!(
        "tools: {}  operations: {}  query kinds: {}",
        result
            .get("tools")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0),
        result
            .get("operations")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0),
        result
            .get("query_kinds")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0),
    ));
    if let Some(flows) = result.get("flows").and_then(Value::as_array) {
        let names = flows
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("flows: {names}"));
    }
    if let Some(topics) = result.get("guide_topics").and_then(Value::as_array) {
        let names = topics
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("guide topics: {names}"));
    }
    if let Some(contract) = result.get("agent_contract") {
        let version = contract
            .get("contract_version")
            .and_then(Value::as_str)
            .unwrap_or("?");
        let command = contract
            .get("guide")
            .and_then(|guide| guide.get("command"))
            .and_then(Value::as_str)
            .unwrap_or("hifs guide agent");
        lines.push(format!("agent contract: {version} ({command})"));
    }
    lines.push("use hifs describe --json for the full contract".to_string());
    lines
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn flow_list_renders_ids_and_params_without_json() {
        let value = json!({
            "schema": "hifs-headless/1",
            "ok": true,
            "command": "flow list",
            "result": { "flows": [{
                "id": "flatten-to-note",
                "title": "Flatten to note",
                "summary": "Flatten the pitch curve.",
                "params": [{"name": "target_midi", "type": "number", "default": 60, "min": 0, "max": 127}]
            }]},
            "warnings": [],
            "elapsed_ms": 1
        });
        let text = render(&value);
        assert!(text.starts_with("flatten-to-note"));
        assert!(text.contains("target_midi: number = 60 [0..127]"));
        assert!(!text.trim_start().starts_with('{'));
    }

    #[test]
    fn failure_renders_a_greppable_code_and_details() {
        let value = json!({
            "schema": "hifs-headless/1",
            "ok": false,
            "command": "flow run",
            "code": "INVALID_ARGUMENT",
            "message": "out of range",
            "details": {"reason": "flow_param_range", "param": "target_midi", "remedies": []},
            "hint": "use a smaller value",
            "warnings": [],
            "elapsed_ms": 1
        });
        let text = render(&value);
        assert!(text.starts_with("hifs: error[INVALID_ARGUMENT]: out of range"));
        assert!(text.contains("reason: flow_param_range"));
        assert!(text.contains("hint: use a smaller value"));
    }
}
