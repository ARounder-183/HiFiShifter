//! `hfs batch`: typed manifest, variable substitution, job runner, report.

use crate::config::HeadlessConfig;
use crate::request::{request_output_paths, request_overwrite, set_request_overwrite};
use crate::session::HeadlessSession;
use crate::toolcall::editor_request_from_tool;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

pub const BATCH_SCHEMA: &str = "hfs-headless-batch/1";
pub const REPORT_SCHEMA: &str = "hfs-headless-report/1";
pub const OUTPUTS_SCHEMA: &str = "hfs-headless-outputs/1";
/// Upper bound for --jobs. The process-level model/settings state is shared by
/// all worker threads; more than 8 concurrent sessions is never useful and
/// makes ORT memory pressure unpredictable.
pub const MAX_BATCH_JOBS: usize = 8;

#[derive(Debug, Clone, Default)]
pub struct BatchOptions {
    pub jobs: usize,
    pub fail_fast: bool,
    pub report_path: Option<PathBuf>,
}

/// One parsed batch manifest (typed; unknown fields are rejected).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchManifest {
    pub schema: String,
    #[serde(default)]
    pub workspace: Option<String>,
    #[serde(default)]
    pub defaults: Option<BatchDefaults>,
    pub jobs: Vec<BatchJob>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchDefaults {
    #[serde(default)]
    pub overwrite: Option<bool>,
    #[serde(default)]
    pub sample_rate: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchJob {
    pub id: String,
    #[serde(default)]
    pub project: Option<BatchProject>,
    #[serde(default)]
    pub input_audio: Option<String>,
    pub steps: Vec<BatchStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum BatchProject {
    Scratch {
        #[serde(default)]
        name: Option<String>,
    },
    Open {
        path: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchStep {
    pub tool: String,
    #[serde(default)]
    pub arguments: Value,
    #[serde(default)]
    pub save_as: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchReport {
    pub schema: String,
    pub ok: bool,
    pub manifest: String,
    pub started_at: String,
    pub finished_at: String,
    pub summary: BatchSummary,
    pub jobs: Vec<JobReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchSummary {
    pub jobs: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub skipped: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JobReport {
    pub id: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
    #[serde(default)]
    pub skipped: bool,
    #[serde(default)]
    pub steps: Vec<StepReport>,
    #[serde(default)]
    pub outputs: Vec<OutputRecord>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepReport {
    pub index: usize,
    pub tool: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputRecord {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channels: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clipped: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OutputsManifest {
    pub schema: String,
    pub outputs: Vec<OutputRecord>,
}

/// A manifest-level failure (before any job ran).
#[derive(Debug, Clone)]
pub struct BatchError {
    pub code: String,
    pub message: String,
    pub details: Value,
}

impl BatchError {
    pub fn invalid(message: impl Into<String>, details: Value) -> Self {
        Self {
            code: "INVALID_ARGUMENT".to_string(),
            message: message.into(),
            details,
        }
    }
}

/// A loaded manifest text plus the directory relative paths resolve against.
pub struct BatchInput {
    pub text: String,
    pub display: String,
    pub dir: PathBuf,
}

impl BatchInput {
    /// Read a manifest from a path, or from stdin when the path is `-`.
    pub fn from_path(path: &Path) -> Result<Self, BatchError> {
        if path == Path::new("-") {
            let mut text = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).map_err(|error| {
                BatchError::invalid(format!("cannot read manifest from stdin: {error}"), json!({}))
            })?;
            let dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            return Ok(Self { text, display: "-".to_string(), dir });
        }
        let text = std::fs::read_to_string(path).map_err(|error| {
            BatchError::invalid(
                format!("cannot read manifest '{}': {error}", path.display()),
                json!({ "path": path.to_string_lossy() }),
            )
        })?;
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        Ok(Self {
            text,
            display: path.to_string_lossy().to_string(),
            dir: dir.to_path_buf(),
        })
    }
}

fn json_pointer(path: &serde_path_to_error::Path) -> String {
    let mut out = String::new();
    for segment in path.iter() {
        match segment {
            serde_path_to_error::Segment::Map { key } => {
                out.push('/');
                out.push_str(&key.replace('~', "~0").replace('/', "~1"));
            }
            serde_path_to_error::Segment::Seq { index } => {
                out.push('/');
                out.push_str(&index.to_string());
            }
            _ => {}
        }
    }
    if out.is_empty() {
        "/".to_string()
    } else {
        out
    }
}

fn parse_manifest(text: &str) -> Result<BatchManifest, BatchError> {
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let manifest: BatchManifest = serde_path_to_error::deserialize(&mut deserializer).map_err(|error| {
        let pointer = json_pointer(error.path());
        BatchError::invalid(
            format!("manifest is invalid: {error}"),
            json!({ "pointer": pointer, "reason": "schema_validation" }),
        )
    })?;
    if manifest.schema != BATCH_SCHEMA {
        return Err(BatchError::invalid(
            format!("manifest schema must be {BATCH_SCHEMA}"),
            json!({ "pointer": "/schema", "found": manifest.schema }),
        ));
    }
    if manifest.jobs.is_empty() {
        return Err(BatchError::invalid(
            "manifest.jobs is empty",
            json!({ "pointer": "/jobs" }),
        ));
    }
    let mut seen = std::collections::HashSet::new();
    for (index, job) in manifest.jobs.iter().enumerate() {
        if job.id.trim().is_empty() {
            return Err(BatchError::invalid(
                format!("jobs[{index}].id must be a non-empty string"),
                json!({ "pointer": format!("/jobs/{index}/id") }),
            ));
        }
        if !seen.insert(job.id.as_str()) {
            return Err(BatchError::invalid(
                format!("duplicate job id '{}'", job.id),
                json!({ "pointer": format!("/jobs/{index}/id"), "id": job.id }),
            ));
        }
    }
    Ok(manifest)
}

fn resolve_workspace(input: &BatchInput, manifest: &BatchManifest) -> PathBuf {
    match manifest.workspace.as_deref() {
        Some(raw) => {
            let path = PathBuf::from(raw);
            if path.is_absolute() {
                path
            } else {
                input.dir.join(path)
            }
        }
        None => input.dir.clone(),
    }
}

/// Run a batch manifest; returns (report, exit_code).
pub fn run_batch(
    input: &BatchInput,
    opts: &BatchOptions,
    base: &HeadlessConfig,
) -> Result<(BatchReport, i32), BatchError> {
    let started_at = chrono::Local::now().to_rfc3339();
    let manifest = parse_manifest(&input.text)?;
    let workspace = resolve_workspace(input, &manifest);
    let mut config = base.clone();
    config.workspace = workspace;
    let defaults = manifest.defaults.clone().unwrap_or_default();

    let results: Mutex<Vec<Option<JobReport>>> = Mutex::new((0..manifest.jobs.len()).map(|_| None).collect());
    let fail_fast = opts.fail_fast || opts.jobs <= 1;
    if fail_fast {
        for (index, job) in manifest.jobs.iter().enumerate() {
            crate::cli_progress::emit("job_start", json!({ "index": index, "id": job.id }));
            let report = run_job(job, index, &config, &defaults);
            crate::cli_progress::emit(
                "job_finish",
                json!({ "index": index, "id": job.id, "ok": report.ok }),
            );
            let failed = !report.ok;
            results.lock().unwrap_or_else(|e| e.into_inner())[index] = Some(report);
            if failed && opts.fail_fast {
                break;
            }
        }
    } else {
        let next = Mutex::new(0usize);
        let worker_count = opts.jobs.min(manifest.jobs.len()).max(1);
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| loop {
                    let index = {
                        let mut guard = next.lock().unwrap_or_else(|e| e.into_inner());
                        if *guard >= manifest.jobs.len() {
                            break;
                        }
                        let index = *guard;
                        *guard += 1;
                        index
                    };
                    crate::cli_progress::emit(
                        "job_start",
                        json!({ "index": index, "id": manifest.jobs[index].id }),
                    );
                    let report = run_job(&manifest.jobs[index], index, &config, &defaults);
                    crate::cli_progress::emit(
                        "job_finish",
                        json!({ "index": index, "id": manifest.jobs[index].id, "ok": report.ok }),
                    );
                    results.lock().unwrap_or_else(|e| e.into_inner())[index] = Some(report);
                });
            }
        });
    }

    let finished_at = chrono::Local::now().to_rfc3339();
    let mut job_reports: Vec<JobReport> = Vec::with_capacity(manifest.jobs.len());
    for (index, slot) in results.into_inner().unwrap_or_else(|e| e.into_inner()).into_iter().enumerate() {
        job_reports.push(slot.unwrap_or_else(|| skipped_job(&manifest.jobs[index].id)));
    }
    let succeeded = job_reports.iter().filter(|job| job.ok).count();
    let skipped = job_reports.iter().filter(|job| job.skipped).count();
    let failed = job_reports.len() - succeeded - skipped;
    let ok = failed == 0 && skipped == 0;
    let report = BatchReport {
        schema: REPORT_SCHEMA.to_string(),
        ok,
        manifest: input.display.clone(),
        started_at,
        finished_at,
        summary: BatchSummary { jobs: job_reports.len(), succeeded, failed, skipped },
        jobs: job_reports,
        provenance: Some(crate::session::provenance_value(&config)),
    };
    let exit = if ok { 0 } else { 6 };
    Ok((report, exit))
}

fn skipped_job(id: &str) -> JobReport {
    JobReport {
        id: id.to_string(),
        ok: false,
        code: Some("BATCH_SKIPPED".to_string()),
        message: Some("skipped because an earlier job failed (--fail-fast)".to_string()),
        details: Some(json!({ "reason": "fail_fast" })),
        skipped: true,
        steps: Vec::new(),
        outputs: Vec::new(),
        elapsed_ms: 0,
    }
}

fn job_failure(
    id: &str,
    code: &str,
    message: &str,
    details: Value,
    started: Instant,
    steps: Vec<StepReport>,
    outputs: Vec<OutputRecord>,
) -> JobReport {
    JobReport {
        id: id.to_string(),
        ok: false,
        code: Some(code.to_string()),
        message: Some(message.to_string()),
        details: Some(if details.is_null() { json!({}) } else { details }),
        skipped: false,
        steps,
        outputs,
        elapsed_ms: started.elapsed().as_millis() as u64,
    }
}

fn failure_parts(value: &Value) -> (String, String, Value) {
    let code = value.get("code").and_then(Value::as_str).unwrap_or("INTERNAL_ERROR").to_string();
    let message = value.get("message").and_then(Value::as_str).unwrap_or("step failed").to_string();
    (code, message, value.get("details").cloned().unwrap_or(Value::Null))
}

fn run_job(
    job: &BatchJob,
    index: usize,
    config: &HeadlessConfig,
    defaults: &BatchDefaults,
) -> JobReport {
    let started = Instant::now();
    let id = job.id.clone();
    let session = HeadlessSession::new(config.clone());
    let mut step_reports: Vec<StepReport> = Vec::new();
    let mut outputs: Vec<OutputRecord> = Vec::new();

    match &job.project {
        Some(BatchProject::Open { path }) => {
            let path = resolve_relative(Path::new(path), &config.workspace);
            if let Err(failure) = session.open(&path, false) {
                let (code, message, details) = failure_parts(&failure.value());
                return job_failure(&id, &code, &message, details, started, step_reports, outputs);
            }
        }
        Some(BatchProject::Scratch { name }) => {
            if let Err(failure) = session.new_project(None, name.as_deref()) {
                let (code, message, details) = failure_parts(&failure.value());
                return job_failure(&id, &code, &message, details, started, step_reports, outputs);
            }
        }
        None => {
            if let Err(failure) = session.new_project(None, None) {
                let (code, message, details) = failure_parts(&failure.value());
                return job_failure(&id, &code, &message, details, started, step_reports, outputs);
            }
        }
    }

    let mut vars: Map<String, Value> = Map::new();
    vars.insert("job.id".into(), json!(job.id));
    vars.insert("job.index".into(), json!(index));
    vars.insert("workspace".into(), json!(config.workspace.to_string_lossy()));
    if let Some(raw) = &job.input_audio {
        let path = resolve_relative(Path::new(raw), &config.workspace);
        let Some(info) = hifishifter_kernel::audio_utils::try_read_audio_header_only(&path) else {
            return job_failure(
                &id,
                "MEDIA_MISSING",
                &format!("audio file not found or unreadable: {}", path.display()),
                json!({ "job_index": index, "path": path.to_string_lossy() }),
                started,
                step_reports,
                outputs,
            );
        };
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
        vars.insert("input.path".into(), json!(path.to_string_lossy()));
        vars.insert("input.duration_sec".into(), json!(info.duration_sec));
        vars.insert("input.sample_rate".into(), json!(info.sample_rate));
        vars.insert("input.channels".into(), json!(info.channels));
        vars.insert("input.stem".into(), json!(stem));
    }

    for (step_index, step) in job.steps.iter().enumerate() {
        let tool = step.tool.as_str();
        let resolved = match resolve_variables(&step.arguments, &vars) {
            Ok(value) => value,
            Err(message) => {
                return job_failure(
                    &id,
                    "BATCH_VARIABLE_UNRESOLVED",
                    &message,
                    json!({ "job_index": index, "step": step_index }),
                    started,
                    step_reports,
                    outputs,
                );
            }
        };
        let mut arguments = resolved;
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
            if matches!(tool, "hfs_export_audio" | "hfs_render_preview") {
                if !object.contains_key("sample_rate") {
                    if let Some(sample_rate) = defaults.sample_rate {
                        object.insert("sample_rate".into(), json!(sample_rate));
                    }
                }
            }
        }
        let mut request = match editor_request_from_tool(tool, arguments) {
            Ok(request) => request,
            Err(message) => {
                return job_failure(
                    &id,
                    "INVALID_ARGUMENT",
                    &message,
                    json!({ "job_index": index, "step": step_index, "tool": tool }),
                    started,
                    step_reports,
                    outputs,
                );
            }
        };
        let effective_overwrite = config.overwrite
            || defaults.overwrite.unwrap_or(false)
            || request_overwrite(&request).unwrap_or(false);
        if effective_overwrite {
            set_request_overwrite(&mut request, true);
            session.set_overwrite_allowed(true);
        }
        session.authorize_output_paths(&request_output_paths(&request));
        let result = crate::session::execute_with_timeout(&session, request, config.timeout_secs);
        let ok = result.get("ok").and_then(Value::as_bool) != Some(false);
        let code = if ok {
            None
        } else {
            result.get("code").and_then(Value::as_str).map(str::to_owned)
        };
        step_reports.push(StepReport {
            index: step_index,
            tool: tool.to_string(),
            ok,
            revision: result.get("revision").and_then(Value::as_str).map(str::to_owned),
            code,
        });
        if !ok {
            let (code, message, mut details) = failure_parts(&result);
            if !details.is_object() {
                details = json!({});
            }
            details["job_index"] = json!(index);
            details["step"] = json!(step_index);
            details["tool"] = json!(tool);
            return job_failure(&id, &code, &message, details, started, step_reports, outputs);
        }
        collect_outputs(&result, &mut outputs);
        if let Some(name) = step.save_as.as_deref() {
            if let Some(object) = result.as_object() {
                for (key, value) in object {
                    vars.insert(format!("{name}.{key}"), value.clone());
                }
            }
        }
    }

    JobReport {
        id,
        ok: true,
        code: None,
        message: None,
        details: None,
        skipped: false,
        steps: step_reports,
        outputs,
        elapsed_ms: started.elapsed().as_millis() as u64,
    }
}

/// Map a tool result into the shared OutputRecord shape (same fields the
/// `hfs render --manifest` outputs manifest and `hfs verify` understand).
pub fn output_record_from_result(result: &Value) -> Option<OutputRecord> {
    let path = result
        .get("output_path")
        .or_else(|| result.get("path"))
        .and_then(Value::as_str)?;
    let sha = result.get("sha256").and_then(Value::as_str)?;
    Some(OutputRecord {
        path: path.to_string(),
        bytes: result
            .get("bytes_written")
            .or_else(|| result.get("bytes"))
            .and_then(Value::as_u64),
        sha256: Some(sha.to_string()),
        frames: result
            .get("sample_frames_exported")
            .or_else(|| result.get("frames"))
            .and_then(Value::as_u64),
        sample_rate: result.get("sample_rate").and_then(Value::as_u64),
        channels: result.get("channels").and_then(Value::as_u64),
        peak: result
            .get("peak_linear")
            .or_else(|| result.get("peak"))
            .and_then(Value::as_f64),
        clipped: result
            .get("clipped_samples")
            .or_else(|| result.get("clipped"))
            .and_then(Value::as_u64),
    })
}

fn collect_outputs(result: &Value, outputs: &mut Vec<OutputRecord>) {
    if let Some(record) = output_record_from_result(result) {
        outputs.push(record);
    }
}

/// `hfs batch --check`: validate a manifest without executing any step.
///
/// Returns (summary, exit). `summary.ok` is false when any check failed and
/// `summary.errors[]` lists every problem found.
pub fn check_batch(input: &BatchInput, _base: &HeadlessConfig) -> (Value, i32) {
    let mut errors: Vec<Value> = Vec::new();
    let manifest = match parse_manifest(&input.text) {
        Ok(manifest) => manifest,
        Err(error) => {
            return (
                json!({
                    "check": true,
                    "manifest": input.display,
                    "ok": false,
                    "errors": [{ "code": error.code, "message": error.message, "details": error.details }],
                }),
                1,
            );
        }
    };
    let workspace = resolve_workspace(input, &manifest);
    let mut job_summaries: Vec<Value> = Vec::new();
    for (index, job) in manifest.jobs.iter().enumerate() {
        let mut step_summaries: Vec<Value> = Vec::new();
        let mut known_save_as: Vec<String> = Vec::new();
        let mut input_vars: Vec<String> = vec![
            "job.id".to_string(),
            "job.index".to_string(),
            "workspace".to_string(),
        ];
        if let Some(raw) = &job.input_audio {
            let path = resolve_relative(Path::new(raw), &workspace);
            match hifishifter_kernel::audio_utils::try_read_audio_header_only(&path) {
                Some(_) => {
                    input_vars.extend(
                        ["input.path", "input.duration_sec", "input.sample_rate", "input.channels", "input.stem"]
                            .iter()
                            .map(|s| s.to_string()),
                    );
                }
                None => errors.push(json!({
                    "code": "MEDIA_MISSING",
                    "message": format!("audio file not found or unreadable: {}", path.display()),
                    "job": index,
                    "path": path.to_string_lossy(),
                })),
            }
        }
        for (step_index, step) in job.steps.iter().enumerate() {
            if !crate::toolcall::tool_names().iter().any(|name| name == &step.tool) {
                errors.push(json!({
                    "code": "INVALID_ARGUMENT",
                    "message": format!("unknown tool '{}'", step.tool),
                    "job": index,
                    "step": step_index,
                }));
            }
            for placeholder in placeholders_in(&step.arguments) {
                let allowed = input_vars.iter().any(|v| v == &placeholder)
                    || known_save_as
                        .iter()
                        .any(|name| placeholder == *name || placeholder.starts_with(&format!("{name}.")));
                if !allowed {
                    errors.push(json!({
                        "code": "BATCH_VARIABLE_UNRESOLVED",
                        "message": format!("unresolved batch variable '{{{{{placeholder}}}}}'"),
                        "job": index,
                        "step": step_index,
                    }));
                }
            }
            if placeholders_in(&step.arguments).is_empty() {
                if let Err(message) = editor_request_from_tool(&step.tool, step.arguments.clone()) {
                    errors.push(json!({
                        "code": "INVALID_ARGUMENT",
                        "message": message,
                        "job": index,
                        "step": step_index,
                    }));
                }
            }
            if let Some(name) = step.save_as.as_deref() {
                known_save_as.push(name.to_string());
            }
            step_summaries.push(json!({ "index": step_index, "tool": step.tool, "ok": true }));
        }
        job_summaries.push(json!({
            "id": job.id,
            "ok": true,
            "steps": step_summaries,
        }));
    }
    let ok = errors.is_empty();
    let summary = json!({
        "check": true,
        "manifest": input.display,
        "workspace": workspace.to_string_lossy(),
        "ok": ok,
        "summary": { "jobs": manifest.jobs.len(), "errors": errors.len() },
        "jobs": job_summaries,
        "errors": errors,
    });
    (summary, if ok { 0 } else { 1 })
}

fn placeholders_in(value: &Value) -> Vec<String> {
    let mut out = Vec::new();
    collect_placeholder_strings(value, &mut out);
    out
}

fn collect_placeholder_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) => {
            let mut rest = text.as_str();
            while let Some(start) = rest.find("{{") {
                let after = &rest[start + 2..];
                if let Some(end) = after.find("}}") {
                    let name = after[..end].trim().to_string();
                    if !name.is_empty() {
                        out.push(name);
                    }
                    rest = &after[end + 2..];
                } else {
                    break;
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|item| collect_placeholder_strings(item, out)),
        Value::Object(map) => map.values().for_each(|item| collect_placeholder_strings(item, out)),
        _ => {}
    }
}

/// Resolve the path-like fields of one tool call against the batch workspace.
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

    #[test]
    fn manifest_unknown_fields_report_a_json_pointer() {
        let text = r#"{"schema":"hfs-headless-batch/1","jobs":[{"id":"a","steps":[],"argumets":{}}]}"#;
        let error = parse_manifest(text).unwrap_err();
        assert_eq!(error.code, "INVALID_ARGUMENT");
        assert_eq!(error.details["pointer"], "/jobs/0/argumets");
    }

    #[test]
    fn placeholder_scan_finds_nested_names() {
        let value = json!({"a": "{{input.path}}", "b": ["x-{{job.id}}", {"c": "{{edit.created_ids}}"}]});
        let mut names = placeholders_in(&value);
        names.sort();
        assert_eq!(names, vec!["edit.created_ids", "input.path", "job.id"]);
    }
}
