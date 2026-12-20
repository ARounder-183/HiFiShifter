//! `hfs batch`: manifest parsing, variable substitution, job runner, report.

use crate::config::HeadlessConfig;
use crate::session::HeadlessSession;
use crate::toolcall::editor_request_from_tool;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

pub const BATCH_SCHEMA: &str = "hfs-headless-batch/1";
pub const REPORT_SCHEMA: &str = "hfs-headless-report/1";

#[derive(Debug, Clone)]
pub struct BatchOptions {
    pub jobs: usize,
    pub fail_fast: bool,
    pub keep_temp: bool,
    pub report_path: Option<PathBuf>,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self { jobs: 1, fail_fast: false, keep_temp: false, report_path: None }
    }
}

/// Run a batch manifest; returns (report, exit_code).
pub fn run_batch(manifest_path: &Path, opts: &BatchOptions, base: &HeadlessConfig) -> (Value, i32) {
    let started_at = chrono::Local::now().to_rfc3339();
    let text = match std::fs::read_to_string(manifest_path) {
        Ok(text) => text,
        Err(error) => {
            return (
                json!({
                    "schema": REPORT_SCHEMA, "ok": false,
                    "code": "IO_ERROR",
                    "message": format!("cannot read manifest: {error}"),
                }),
                1,
            );
        }
    };
    let manifest: Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(error) => {
            return (
                json!({ "schema": REPORT_SCHEMA, "ok": false, "code": "INVALID_ARGUMENT",
                        "message": format!("manifest is not valid JSON: {error}") }),
                1,
            );
        }
    };
    if manifest.get("schema").and_then(Value::as_str) != Some(BATCH_SCHEMA) {
        return (
            json!({ "schema": REPORT_SCHEMA, "ok": false, "code": "INVALID_ARGUMENT",
                    "message": format!("manifest schema must be {BATCH_SCHEMA}") }),
            1,
        );
    }
    let Some(jobs) = manifest.get("jobs").and_then(Value::as_array) else {
        return (
            json!({ "schema": REPORT_SCHEMA, "ok": false, "code": "INVALID_ARGUMENT",
                    "message": "manifest.jobs must be an array" }),
            1,
        );
    };
    if jobs.is_empty() {
        return (
            json!({ "schema": REPORT_SCHEMA, "ok": false, "code": "INVALID_ARGUMENT",
                    "message": "manifest.jobs is empty" }),
            1,
        );
    }

    let manifest_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let workspace = manifest
        .get("workspace")
        .and_then(Value::as_str)
        .map(|raw| {
            let p = PathBuf::from(raw);
            if p.is_absolute() { p } else { manifest_dir.join(p) }
        })
        .unwrap_or_else(|| manifest_dir.to_path_buf());

    let mut config = base.clone();
    config.workspace = workspace.clone();
    let defaults = manifest.get("defaults").cloned().unwrap_or(Value::Null);

    // Validate unique, non-empty ids before running anything.
    let mut seen = std::collections::HashSet::new();
    for (index, job) in jobs.iter().enumerate() {
        let id = job.get("id").and_then(Value::as_str).unwrap_or("");
        if id.is_empty() {
            return (
                json!({ "schema": REPORT_SCHEMA, "ok": false, "code": "INVALID_ARGUMENT",
                        "message": format!("jobs[{index}].id must be a non-empty string") }),
                1,
            );
        }
        if !seen.insert(id.to_string()) {
            return (
                json!({ "schema": REPORT_SCHEMA, "ok": false, "code": "INVALID_ARGUMENT",
                        "message": format!("duplicate job id '{id}'") }),
                1,
            );
        }
    }

    let results: Mutex<Vec<Option<Value>>> = Mutex::new(vec![None; jobs.len()]);
    let fail_fast = opts.fail_fast || opts.jobs <= 1;
    if fail_fast {
        for (index, job) in jobs.iter().enumerate() {
            let result = run_job(job, index, &config, &defaults, opts.keep_temp);
            let failed = result.get("ok").and_then(Value::as_bool) != Some(true);
            results.lock().unwrap_or_else(|e| e.into_inner())[index] = Some(result);
            if failed && opts.fail_fast {
                break;
            }
        }
    } else {
        let next = Mutex::new(0usize);
        let worker_count = opts.jobs.min(jobs.len());
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| loop {
                    let index = {
                        let mut guard = next.lock().unwrap_or_else(|e| e.into_inner());
                        if *guard >= jobs.len() { break; }
                        let index = *guard;
                        *guard += 1;
                        index
                    };
                    let result = run_job(&jobs[index], index, &config, &defaults, opts.keep_temp);
                    results.lock().unwrap_or_else(|e| e.into_inner())[index] = Some(result);
                });
            }
        });
    }

    let finished_at = chrono::Local::now().to_rfc3339();
    let job_values: Vec<Value> = results
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .into_iter()
        .map(|v| v.unwrap_or_else(|| json!({ "ok": false, "code": "INTERNAL_ERROR" })))
        .collect();
    let succeeded = job_values
        .iter()
        .filter(|v| v.get("ok").and_then(Value::as_bool) == Some(true))
        .count();
    let failed = job_values.len().saturating_sub(succeeded);
    let report = json!({
        "schema": REPORT_SCHEMA,
        "ok": failed == 0,
        "manifest": manifest_path.to_string_lossy(),
        "started_at": started_at,
        "finished_at": finished_at,
        "summary": { "jobs": job_values.len(), "succeeded": succeeded, "failed": failed },
        "jobs": job_values,
    });
    let exit = if failed == 0 { 0 } else { 6 };
    (report, exit)
}

fn run_job(job: &Value, index: usize, config: &HeadlessConfig, defaults: &Value, keep_temp: bool) -> Value {
    let started = Instant::now();
    let id = job.get("id").and_then(Value::as_str).unwrap_or("job").to_string();
    let session = HeadlessSession::new(config.clone());

    // Project kind: scratch (default) or open.
    let project = job.get("project").cloned().unwrap_or(Value::Null);
    let kind = project.get("kind").and_then(Value::as_str).unwrap_or("scratch");
    if kind == "open" {
        let Some(path) = project.get("path").and_then(Value::as_str) else {
            return job_failure(&id, "INVALID_ARGUMENT", "jobs[].project.path is required for kind=open", json!({ "job_index": index }), started);
        };
        let path = resolve_relative(Path::new(path), &config.workspace);
        if let Err(failure) = session.open(&path, false) {
            let (code, message, details) = failure_parts(&failure.value());
            return job_failure(&id, &code, &message, details, started);
        }
    } else if let Err(failure) = session.new_project(None, project.get("name").and_then(Value::as_str)) {
        let (code, message, details) = failure_parts(&failure.value());
        return job_failure(&id, &code, &message, details, started);
    }

    // input_audio variables.
    let mut vars: Map<String, Value> = Map::new();
    if let Some(raw) = job.get("input_audio").and_then(Value::as_str) {
        let path = resolve_relative(Path::new(raw), &config.workspace);
        let Some(info) = hifishifter_kernel::audio_utils::try_read_audio_header_only(&path) else {
            return job_failure(&id, "MEDIA_MISSING", &format!("audio file not found or unreadable: {}", path.display()), json!({ "job_index": index, "path": path.to_string_lossy() }), started);
        };
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
        vars.insert("input.path".into(), json!(path.to_string_lossy()));
        vars.insert("input.duration_sec".into(), json!(info.duration_sec));
        vars.insert("input.sample_rate".into(), json!(info.sample_rate));
        vars.insert("input.channels".into(), json!(info.channels));
        vars.insert("input.stem".into(), json!(stem));
    }

    let Some(steps) = job.get("steps").and_then(Value::as_array) else {
        return job_failure(&id, "INVALID_ARGUMENT", "jobs[].steps must be an array", json!({ "job_index": index }), started);
    };
    let mut step_reports = Vec::new();
    let mut outputs: Vec<Value> = Vec::new();
    for (step_index, step) in steps.iter().enumerate() {
        let tool = step.get("tool").and_then(Value::as_str).unwrap_or("");
        let mut arguments = step.get("arguments").cloned().unwrap_or_else(|| json!({}));
        let resolved = match resolve_variables(&arguments, &vars) {
            Ok(value) => value,
            Err(message) => {
                return job_failure(&id, "BATCH_VARIABLE_UNRESOLVED", &message, json!({ "job_index": index, "step": step_index }), started);
            }
        };
        arguments = resolved;
        resolve_tool_paths(tool, &mut arguments, &config.workspace);
        if let Some(object) = arguments.as_object_mut() {
            if tool == "hfs_edit" {
                if !object.contains_key("expected_revision") {
                    object.insert("expected_revision".into(), json!(session.revision()));
                }
                if !object.contains_key("idempotency_key") {
                    object.insert("idempotency_key".into(), json!(uuid::Uuid::new_v4().to_string()));
                }
            }
            if tool == "hfs_export_audio" {
                if !object.contains_key("sample_rate") {
                    if let Some(sr) = defaults.get("sample_rate") {
                        object.insert("sample_rate".into(), sr.clone());
                    }
                }
                if !object.contains_key("overwrite") {
                    if let Some(overwrite) = defaults.get("overwrite") {
                        object.insert("overwrite".into(), overwrite.clone());
                    }
                }
            }
        }
        let request = match editor_request_from_tool(tool, arguments) {
            Ok(request) => request,
            Err(message) => {
                return job_failure(&id, "INVALID_ARGUMENT", &message, json!({ "job_index": index, "step": step_index, "tool": tool }), started);
            }
        };
        let result = session.execute(request);
        let ok = result.get("ok").and_then(Value::as_bool) != Some(false);
        step_reports.push(json!({
            "index": step_index,
            "tool": tool,
            "ok": ok,
            "revision": result.get("revision").cloned().unwrap_or(Value::Null),
        }));
        if !ok {
            let (code, message, details) = failure_parts(&result);
            let mut details = details;
            if details.is_null() { details = json!({}); }
            details["job_index"] = json!(index);
            details["step"] = json!(step_index);
            details["tool"] = json!(tool);
            return json!({
                "id": id, "ok": false, "code": code, "message": message,
                "details": details, "steps": step_reports, "elapsed_ms": started.elapsed().as_millis() as u64,
            });
        }
        collect_outputs(&result, &mut outputs);
        if let Some(name) = step.get("save_as").and_then(Value::as_str) {
            if let Some(object) = result.as_object() {
                for (key, value) in object {
                    vars.insert(format!("{name}.{key}"), value.clone());
                }
            }
        }
    }
    let _ = keep_temp;
    json!({
        "id": id,
        "ok": true,
        "steps": step_reports,
        "outputs": outputs,
        "elapsed_ms": started.elapsed().as_millis() as u64,
    })
}

fn collect_outputs(result: &Value, outputs: &mut Vec<Value>) {
    if let Some(path) = result.get("output_path").and_then(Value::as_str) {
        if let Some(sha) = result.get("sha256").and_then(Value::as_str) {
            outputs.push(json!({
                "path": path,
                "bytes": result.get("bytes").cloned().unwrap_or(Value::Null),
                "sha256": sha,
                "frames": result.get("frames").cloned().unwrap_or(Value::Null),
                "sample_rate": result.get("sample_rate").cloned().unwrap_or(Value::Null),
                "channels": result.get("channels").cloned().unwrap_or(Value::Null),
                "peak": result.get("peak").cloned().unwrap_or(Value::Null),
                "clipped": result.get("clipped").cloned().unwrap_or(Value::Null),
            }));
        }
    }
    if let Some(path) = result.get("path").and_then(Value::as_str) {
        if let Some(sha) = result.get("sha256").and_then(Value::as_str) {
            outputs.push(json!({
                "path": path,
                "bytes": result.get("bytes").cloned().unwrap_or(Value::Null),
                "sha256": sha,
            }));
        }
    }
}

fn job_failure(id: &str, code: &str, message: &str, details: Value, started: Instant) -> Value {
    json!({
        "id": id,
        "ok": false,
        "code": code,
        "message": message,
        "details": details,
        "elapsed_ms": started.elapsed().as_millis() as u64,
    })
}

fn failure_parts(value: &Value) -> (String, String, Value) {
    let code = value.get("code").and_then(Value::as_str).unwrap_or("INTERNAL_ERROR").to_string();
    let message = value.get("message").and_then(Value::as_str).unwrap_or("step failed").to_string();
    (code, message, value.get("details").cloned().unwrap_or(Value::Null))
}

/// Resolve the path-like fields of one tool call against the batch workspace.
///
/// Tool schemas require absolute paths (`hfs_export_audio` rejects a relative
/// `output_path`), while a manifest naturally names outputs relative to its
/// workspace (the documented example uses `"clip-01-C4.wav"`).  The runner
/// turns those absolute here, the same rule already applied to `input_audio`
/// and `project.path`.
fn resolve_tool_paths(tool: &str, arguments: &mut Value, workspace: &Path) {
    let Some(object) = arguments.as_object_mut() else { return };
    let keys: &[&str] = match tool {
        "hfs_export_audio" => &[
            "output_path",
            "split_tracks_dir",
            "collect_media_dir",
            "project_copy_path",
        ],
        "hfs_export_midi" => &["output_path"],
        "hfs_render_preview" => &["output_wav_path"],
        _ => &[],
    };
    for key in keys {
        if let Some(Value::String(raw)) = object.get_mut(*key) {
            if !Path::new(raw.as_str()).is_absolute() {
                *raw = resolve_relative(Path::new(raw.as_str()), workspace)
                    .to_string_lossy()
                    .into_owned();
            }
        }
    }
}
fn resolve_relative(path: &Path, workspace: &Path) -> PathBuf {
    if path.is_absolute() { path.to_path_buf() } else { workspace.join(path) }
}

fn resolve_variables(value: &Value, vars: &Map<String, Value>) -> Result<Value, String> {
    match value {
        Value::String(text) => resolve_string(text, vars),
        Value::Array(items) => items.iter().map(|item| resolve_variables(item, vars)).collect(),
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, item) in map {
                out.insert(key.clone(), resolve_variables(item, vars)?);
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

fn resolve_string(text: &str, vars: &Map<String, Value>) -> Result<Value, String> {
    if let Some(inner) = text.strip_prefix("{{").and_then(|s| s.strip_suffix("}}")) {
        if !inner.contains("{{") && !inner.contains("}}") {
            let key = inner.trim();
            return vars
                .get(key)
                .cloned()
                .ok_or_else(|| format!("unresolved batch variable '{{{{{key}}}}}'"));
        }
    }
    let mut out = String::new();
    let mut rest = text;
    while let Some(start) = rest.find("{{") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find("}}") else {
            return Err(format!("unterminated batch variable in '{text}'"));
        };
        let key = after[..end].trim();
        let value = vars
            .get(key)
            .ok_or_else(|| format!("unresolved batch variable '{{{{{key}}}}}'"))?;
        match value {
            Value::String(s) => out.push_str(s),
            other => out.push_str(&other.to_string()),
        }
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    Ok(Value::String(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars() -> Map<String, Value> {
        let mut vars = Map::new();
        vars.insert("input.duration_sec".into(), json!(12.5));
        vars.insert("input.channels".into(), json!(2));
        vars.insert("input.path".into(), json!("D:/in/clip.wav"));
        vars.insert("step.output".into(), json!({ "path": "a.wav", "bytes": 10 }));
        vars
    }

    #[test]
    fn whole_placeholder_preserves_json_type() {
        assert_eq!(resolve_string("{{input.duration_sec}}", &vars()).unwrap(), json!(12.5));
        assert_eq!(resolve_string("{{input.channels}}", &vars()).unwrap(), json!(2));
        assert_eq!(
            resolve_string("{{step.output}}", &vars()).unwrap(),
            json!({ "path": "a.wav", "bytes": 10 })
        );
    }

    #[test]
    fn embedded_placeholder_interpolates_text() {
        assert_eq!(
            resolve_string("clip-{{input.channels}}ch.wav", &vars()).unwrap(),
            json!("clip-2ch.wav")
        );
        assert_eq!(
            resolve_string("{{input.path}}.bak", &vars()).unwrap(),
            json!("D:/in/clip.wav.bak")
        );
    }

    #[test]
    fn unresolved_placeholder_is_an_error() {
        assert!(resolve_string("{{input.missing}}", &vars()).unwrap_err().contains("unresolved"));
        assert!(resolve_string("prefix-{{input.missing}}", &vars()).is_err());
    }

    #[test]
    fn tool_path_fields_are_resolved_against_the_workspace() {
        let workspace = Path::new("D:/out");
        let mut args = json!({
            "output_path": "clip-01-C4.wav",
            "split_tracks_dir": "split",
            "track_ids": ["voice"]
        });
        resolve_tool_paths("hfs_export_audio", &mut args, workspace);
        assert!(Path::new(args["output_path"].as_str().unwrap()).is_absolute());
        assert!(args["output_path"].as_str().unwrap().ends_with("clip-01-C4.wav"));
        assert!(args["split_tracks_dir"].as_str().unwrap().ends_with("split"));

        let absolute_path = if cfg!(windows) { "C:\\abs\\out.wav" } else { "/abs/out.wav" };
        let mut absolute = json!({ "output_path": absolute_path });
        resolve_tool_paths("hfs_export_audio", &mut absolute, workspace);
        assert_eq!(absolute["output_path"], json!(absolute_path));
    }
    #[test]
    fn nested_values_resolve_recursively() {
        let value = json!({
            "path": "{{input.path}}",
            "args": [1, "{{input.duration_sec}}", { "n": "{{input.channels}}" }]
        });
        let resolved = resolve_variables(&value, &vars()).unwrap();
        assert_eq!(
            resolved,
            json!({ "path": "D:/in/clip.wav", "args": [1, 12.5, { "n": 2 }] })
        );
    }
}
