//! `hifs batch`: typed manifest, variable substitution, job runner, report.

use crate::config::HeadlessConfig;
use crate::expression::{evaluate_var_specs, VarError, VarSpec};
use crate::request::{request_output_paths, request_overwrite, set_request_overwrite};
use crate::session::HeadlessSession;
use crate::toolcall::editor_request_from_tool;
use hifishifter_editor_service::draft::Failure;
use hifishifter_mcp::{EditorRequest, WaitTarget};
use hifishifter_mcp_contract::{PreflightReport, PreflightVerdict, Remedy, UnverifiedStep};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

pub const BATCH_SCHEMA: &str = "hifs-headless-batch/1";
pub const REPORT_SCHEMA: &str = "hifs-headless-report/1";
pub const OUTPUTS_SCHEMA: &str = "hifs-headless-outputs/1";
/// Upper bound for --jobs. The process-level model/settings state is shared by
/// all worker threads; more than 8 concurrent sessions is never useful and
/// makes ORT memory pressure unpredictable.
pub const MAX_BATCH_JOBS: usize = 8;

#[derive(Debug, Clone, Default)]
pub struct BatchOptions {
    pub jobs: usize,
    pub fail_fast: bool,
    /// Run the same semantic preflight as `--check` first and skip only the
    /// jobs whose verdict is `blocked`; the rest still execute.
    pub skip_blocked: bool,
    pub report_path: Option<PathBuf>,
}

/// Knobs for `hifs batch --check` that do not change its semantic verdict.
#[derive(Debug, Clone, Default)]
pub struct CheckOptions {
    /// Emit the decision summary instead of the per-job detail arrays.
    pub summary: bool,
    /// Cap the number of `errors[]` entries returned (default: unlimited).
    pub max_errors: Option<usize>,
    /// Worker threads for the read-only simulation (1 = serial). Changes only timing.
    pub jobs: usize,
    /// Stop after the first blocked job; remaining jobs are reported as skipped.
    pub fail_fast: bool,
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
    /// Ordered safe scalar expressions evaluated after the input header is read
    /// and before the first step. Values are visible as `vars.<name>`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vars: Vec<VarSpec>,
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

/// Which flow rule produced `hfs_export_audio.end_sec`.
///
/// The flow compiler records this on the export step; `--check` reports it as
/// `export_coverage.end_sec_source`. The executor ignores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum ExportEndSecSource {
    /// `output end_sec=...` was written in the flow.
    #[serde(rename = "output.end_sec")]
    OutputEndSec,
    /// The last flow-written `set_project_length` supplied the window.
    #[serde(rename = "set_project_length")]
    SetProjectLength,
    /// Fell back to the input duration.
    #[serde(rename = "input.duration_sec")]
    InputDurationSec,
}

impl ExportEndSecSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OutputEndSec => "output.end_sec",
            Self::SetProjectLength => "set_project_length",
            Self::InputDurationSec => "input.duration_sec",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchStep {
    pub tool: String,
    #[serde(default)]
    pub arguments: Value,
    #[serde(default)]
    pub save_as: Option<String>,
    /// Flow-compiler provenance for `hfs_export_audio`'s window; `--check`
    /// surfaces it as `export_coverage.end_sec_source`. Executors ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_end_sec_source: Option<ExportEndSecSource>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchReport {
    pub schema: String,
    pub ok: bool,
    /// Overall outcome: `ok` (all jobs succeeded), `partial` (no failures but
    /// at least one job was skipped) or `failed` (at least one job failed).
    #[serde(default)]
    pub status: String,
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
    /// The input header facts used to evaluate this job's variables.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Value>,
    /// The evaluated job variable values, when the job declares any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_vars: Option<Map<String, Value>>,
    #[serde(default)]
    pub skipped: bool,
    #[serde(default)]
    pub steps: Vec<StepReport>,
    #[serde(default)]
    pub outputs: Vec<OutputRecord>,
    /// Export window vs the timeline content, when the job exported audio.
    /// Same shape as `--check`'s `export_coverage`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_coverage: Option<Value>,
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
    /// Write facts produced by this step, copied from the tool result.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operation_receipts: Vec<Value>,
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
    /// Output container format: `wav`, `mp3` or `flac`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clipped: Option<u64>,
    /// Optional peak-guard receipt returned by `hfs_export_audio`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_guard: Option<Value>,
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
#[derive(Debug, Clone)]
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
                BatchError::invalid(
                    format!("cannot read manifest from stdin: {error}"),
                    json!({}),
                )
            })?;
            let dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            return Ok(Self {
                text,
                display: "-".to_string(),
                dir,
            });
        }
        let text = std::fs::read_to_string(path).map_err(|error| {
            BatchError::invalid(
                format!("cannot read manifest '{}': {error}", path.display()),
                json!({ "path": path.to_string_lossy() }),
            )
        })?;
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        Ok(Self {
            text,
            display: path.to_string_lossy().to_string(),
            dir: dir.to_path_buf(),
        })
    }
}

pub(crate) fn json_pointer(path: &serde_path_to_error::Path) -> String {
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
    let manifest: BatchManifest =
        serde_path_to_error::deserialize(&mut deserializer).map_err(|error| {
            let pointer = json_pointer(error.path());
            BatchError::invalid(
                format!("manifest is invalid: {error}"),
                json!({ "pointer": pointer, "reason": "schema_validation" }),
            )
        })?;
    if manifest.schema != BATCH_SCHEMA {
        return Err(BatchError::invalid(
            format!("manifest schema must be {BATCH_SCHEMA}"),
            json!({
                "pointer": "/schema",
                "reason": "schema_mismatch",
                "expected": BATCH_SCHEMA,
                "found": manifest.schema,
            }),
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

/// Open (read-only) or create (in memory) the project for one batch job.
/// Shared by the real runner and semantic preflight so both start from exactly
/// the same scratch timeline.
fn prepare_job_session(
    session: &HeadlessSession,
    job: &BatchJob,
    workspace: &Path,
) -> Result<(), Failure> {
    match &job.project {
        Some(BatchProject::Open { path }) => {
            let path = resolve_relative(Path::new(path), workspace);
            session.open(&path, false).map(|_| ())
        }
        Some(BatchProject::Scratch { name }) => {
            session.new_project(None, name.as_deref()).map(|_| ())
        }
        None => session.new_project(None, None).map(|_| ()),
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
    config.workspace = workspace.clone();
    let defaults = manifest.defaults.clone().unwrap_or_default();
    let _fcpe_pool = hifishifter_kernel::fcpe_onnx::scope_session_pool(opts.jobs.clamp(1, 4));
    let blocked_outcomes: Vec<Option<CheckJobOutcome>> = if opts.skip_blocked {
        run_check_jobs(&manifest, &config, &workspace, opts.jobs, false)
    } else {
        (0..manifest.jobs.len()).map(|_| None).collect()
    };

    let results: Mutex<Vec<Option<JobReport>>> =
        Mutex::new((0..manifest.jobs.len()).map(|_| None).collect());
    let fail_fast = opts.fail_fast || opts.jobs <= 1;
    if fail_fast {
        for (index, job) in manifest.jobs.iter().enumerate() {
            if let Some(outcome) = blocked_outcomes[index].as_ref() {
                if outcome.verdict == PreflightVerdict::Blocked {
                    crate::cli_progress::emit("job_start", json!({ "index": index, "id": job.id }));
                    let report = blocked_skipped_job(&job.id, outcome);
                    crate::cli_progress::emit(
                        "job_finish",
                        json!({ "index": index, "id": job.id, "ok": report.ok }),
                    );
                    results.lock().unwrap_or_else(|e| e.into_inner())[index] = Some(report);
                    continue;
                }
            }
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
                    if let Some(outcome) = blocked_outcomes[index].as_ref() {
                        if outcome.verdict == PreflightVerdict::Blocked {
                            crate::cli_progress::emit(
                                "job_start",
                                json!({ "index": index, "id": manifest.jobs[index].id }),
                            );
                            let report = blocked_skipped_job(&manifest.jobs[index].id, outcome);
                            crate::cli_progress::emit(
                                "job_finish",
                                json!({ "index": index, "id": manifest.jobs[index].id, "ok": report.ok }),
                            );
                            results.lock().unwrap_or_else(|e| e.into_inner())[index] = Some(report);
                            continue;
                        }
                    }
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
    for (index, slot) in results
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .into_iter()
        .enumerate()
    {
        job_reports.push(slot.unwrap_or_else(|| skipped_job(&manifest.jobs[index].id)));
    }
    let succeeded = job_reports.iter().filter(|job| job.ok).count();
    let skipped = job_reports.iter().filter(|job| job.skipped).count();
    let failed = job_reports.len() - succeeded - skipped;
    let status = if failed > 0 {
        "failed"
    } else if skipped > 0 {
        "partial"
    } else {
        "ok"
    };
    let ok = status == "ok";
    let report = BatchReport {
        schema: REPORT_SCHEMA.to_string(),
        ok,
        status: status.to_string(),
        manifest: input.display.clone(),
        started_at,
        finished_at,
        summary: BatchSummary {
            jobs: job_reports.len(),
            succeeded,
            failed,
            skipped,
        },
        jobs: job_reports,
        provenance: Some(crate::session::provenance_value(&config)),
    };
    let exit = if ok { 0 } else { 6 };
    Ok((report, exit))
}

fn blocked_skipped_job(id: &str, outcome: &CheckJobOutcome) -> JobReport {
    JobReport {
        id: id.to_string(),
        ok: false,
        code: Some("BATCH_SKIPPED".to_string()),
        message: Some(
            "skipped because the preflight check blocked this job (--skip-blocked)".to_string(),
        ),
        details: Some(json!({
            "reason": "blocked_by_preflight",
            "verdict": "blocked",
            "errors": outcome.errors,
        })),
        input: None,
        resolved_vars: None,
        skipped: true,
        steps: Vec::new(),
        outputs: Vec::new(),
        export_coverage: None,
        elapsed_ms: 0,
    }
}

fn skipped_job(id: &str) -> JobReport {
    JobReport {
        id: id.to_string(),
        ok: false,
        code: Some("BATCH_SKIPPED".to_string()),
        message: Some("skipped because an earlier job failed (--fail-fast)".to_string()),
        details: Some(json!({ "reason": "fail_fast" })),
        input: None,
        resolved_vars: None,
        skipped: true,
        steps: Vec::new(),
        outputs: Vec::new(),
        export_coverage: None,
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
        details: Some(if details.is_null() {
            json!({})
        } else {
            details
        }),
        input: None,
        resolved_vars: None,
        skipped: false,
        steps,
        outputs,
        export_coverage: None,
        elapsed_ms: started.elapsed().as_millis() as u64,
    }
}

fn failure_parts(value: &Value) -> (String, String, Value) {
    let code = value
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("INTERNAL_ERROR")
        .to_string();
    let message = value
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("step failed")
        .to_string();
    (
        code,
        message,
        value.get("details").cloned().unwrap_or(Value::Null),
    )
}

/// Shared details shape for `batch_var_*` failures (batch and process).
pub fn variable_error_details(job_index: Option<usize>, error: &VarError) -> Value {
    let mut details = json!({
        "reason": error.kind.reason(),
        "field": error.field.clone().unwrap_or_else(|| "/vars".to_string()),
        "expression": error.expression,
        "remedies": [Remedy::fix_argument(
            "batch.vars.use-safe-expression",
            "Use a scalar value or a finite expression over input.*, job.*, workspace and earlier vars.*; see hifs guide scripting.",
            error.field.clone().unwrap_or_else(|| "vars".to_string()),
            None,
        )]
    });
    if let Some(job_index) = job_index {
        details["job_index"] = json!(job_index);
    }
    if let Some(variable) = &error.variable {
        details["variable"] = json!(variable);
    }
    if let Some(offset) = error.offset {
        details["offset"] = json!(offset);
    }
    details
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
    let mut export_coverage: Option<Value> = None;

    if let Err(failure) = prepare_job_session(&session, job, &config.workspace) {
        let (code, message, details) = failure_parts(&failure.value());
        return job_failure(
            &id,
            &code,
            &message,
            details,
            started,
            step_reports,
            outputs,
        );
    }

    let mut input_value: Option<Value> = None;
    let mut vars: Map<String, Value> = Map::new();
    vars.insert("job.id".into(), json!(job.id));
    vars.insert("job.index".into(), json!(index));
    vars.insert(
        "workspace".into(),
        json!(config.workspace.to_string_lossy()),
    );
    if let Some(raw) = &job.input_audio {
        let path = resolve_relative(Path::new(raw), &config.workspace);
        let Some(info) = hifishifter_kernel::audio_utils::try_read_audio_header_only(&path) else {
            return job_failure(
                &id,
                "MEDIA_MISSING",
                &format!("audio file not found or unreadable: {}", path.display()),
                json!({
                    "job_index": index,
                    "path": path.to_string_lossy(),
                    "reason": "media_missing",
                    "remedies": [Remedy::ask_user(
                        "media.input-audio.choose",
                        "Check that input_audio names a readable audio file."
                    )]
                }),
                started,
                step_reports,
                outputs,
            );
        };
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        vars.insert("input.path".into(), json!(path.to_string_lossy()));
        vars.insert("input.duration_sec".into(), json!(info.duration_sec));
        vars.insert("input.sample_rate".into(), json!(info.sample_rate));
        vars.insert("input.channels".into(), json!(info.channels));
        vars.insert("input.stem".into(), json!(stem));
        input_value = Some(json!({
            "path": path.to_string_lossy(),
            "duration_sec": info.duration_sec,
            "sample_rate": info.sample_rate,
            "channels": info.channels,
            "frames": info.total_frames,
            "stem": stem,
        }));
    }
    let resolved_vars =
        match evaluate_var_specs(&job.vars, &mut vars, &format!("/jobs/{index}/vars")) {
            Ok(values) => values,
            Err(error) => {
                let details = variable_error_details(Some(index), &error);
                return job_failure(
                    &id,
                    "INVALID_ARGUMENT",
                    &error.message,
                    details,
                    started,
                    step_reports,
                    outputs,
                );
            }
        };

    for (step_index, step) in job.steps.iter().enumerate() {
        let tool = step.tool.as_str();
        let resolved = match resolve_variables(&step.arguments, &vars) {
            Ok(value) => value,
            Err(message) => {
                let unresolved = placeholders_in(&step.arguments)
                    .into_iter()
                    .find(|name| !vars.contains_key(name));
                return job_failure(
                    &id,
                    "BATCH_VARIABLE_UNRESOLVED",
                    &message,
                    json!({
                        "job_index": index,
                        "step": step_index,
                        "tool": tool,
                        "reason": "batch_variable_unresolved",
                        "variable": unresolved,
                        "remedies": [Remedy::fix_argument(
                            "batch.variable.define-or-reuse",
                            "Use input.*, job.*, workspace, or a top-level field of an earlier save_as result.",
                            "arguments",
                            None,
                        )]
                    }),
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
                    object.insert(
                        "idempotency_key".into(),
                        json!(uuid::Uuid::new_v4().to_string()),
                    );
                }
            }
            if matches!(tool, "hfs_export_audio" | "hfs_render_preview")
                && !object.contains_key("sample_rate")
            {
                if let Some(sample_rate) = defaults.sample_rate {
                    object.insert("sample_rate".into(), json!(sample_rate));
                }
            }
        }
        let argument_hint = export_argument_hint(tool, &arguments);
        let mut request = match editor_request_from_tool(tool, arguments) {
            Ok(request) => request,
            Err(message) => {
                let mut details = json!({
                    "job_index": index,
                    "step": step_index,
                    "tool": tool,
                    "reason": "invalid_tool_arguments",
                    "remedies": []
                });
                if let Some(hint) = argument_hint {
                    details["hint"] = json!(hint);
                }
                return job_failure(
                    &id,
                    "INVALID_ARGUMENT",
                    &message,
                    details,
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
        let export_step = matches!(&request, EditorRequest::ExportAudio(_));
        let result = crate::session::execute_with_timeout(&session, request, config.timeout_secs);
        let ok = result.get("ok").and_then(Value::as_bool) != Some(false);
        let code = if ok {
            None
        } else {
            result
                .get("code")
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        let operation_receipts = result
            .get("operation_receipts")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        step_reports.push(StepReport {
            index: step_index,
            tool: tool.to_string(),
            ok,
            revision: result
                .get("revision")
                .and_then(Value::as_str)
                .map(str::to_owned),
            code,
            operation_receipts,
        });
        if !ok {
            let (code, message, mut details) = failure_parts(&result);
            if !details.is_object() {
                details = json!({});
            }
            details["job_index"] = json!(index);
            details["step"] = json!(step_index);
            details["tool"] = json!(tool);
            return job_failure(
                &id,
                &code,
                &message,
                details,
                started,
                step_reports,
                outputs,
            );
        }
        if export_step {
            let content_end_sec = {
                let timeline = session
                    .document
                    .timeline
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                hifishifter_kernel::validation::latest_clip_end_sec(&timeline)
            };
            let start_sec = result
                .get("start_sec")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let end_sec = result.get("end_sec").and_then(Value::as_f64).unwrap_or(0.0);
            let covers_content = end_sec + 1e-6 >= content_end_sec;
            let mut coverage = json!({
                "start_sec": start_sec,
                "end_sec": end_sec,
                "content_end_sec": content_end_sec,
                "covers_content": covers_content,
            });
            if let Some(source) = step.export_end_sec_source {
                coverage["end_sec_source"] = json!(source.as_str());
            }
            if !covers_content
                && step.export_end_sec_source == Some(ExportEndSecSource::OutputEndSec)
            {
                coverage["warnings"] = json!(["flow_export_truncated_explicit"]);
            }
            export_coverage = Some(coverage);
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
        input: input_value,
        resolved_vars: if job.vars.is_empty() {
            None
        } else {
            Some(resolved_vars)
        },
        skipped: false,
        steps: step_reports,
        outputs,
        export_coverage,
        elapsed_ms: started.elapsed().as_millis() as u64,
    }
}

/// Map a tool result into the shared OutputRecord shape (same fields the
/// `hifs render --manifest` outputs manifest and `hifs verify` understand).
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
        format: result
            .get("format")
            .and_then(Value::as_str)
            .map(str::to_owned),
        peak: result
            .get("peak_linear")
            .or_else(|| result.get("peak"))
            .and_then(Value::as_f64),
        clipped: result
            .get("clipped_samples")
            .or_else(|| result.get("clipped"))
            .and_then(Value::as_u64),
        peak_guard: result.get("peak_guard").cloned(),
    })
}

fn collect_outputs(result: &Value, outputs: &mut Vec<OutputRecord>) {
    if let Some(record) = output_record_from_result(result) {
        outputs.push(record);
    }
}

/// Fields present in the real `hfs_edit` result but not reproduced by the
/// in-memory planner. A later placeholder that names one of them is unknown,
/// not blocked: execution may still succeed.
const UNSIMULATED_EDIT_RESULT_FIELDS: &[&str] = &[
    "scope_revisions",
    "syllable_plan_units",
    "arrangement_plan_units",
    "write_receipts",
    "midi_receipts",
];

#[allow(clippy::too_many_arguments)]
fn preflight_step_summary(
    index: usize,
    tool: &str,
    verdict: PreflightVerdict,
    checked: bool,
    simulated: bool,
    code: Option<&str>,
    message: Option<&str>,
    details: Option<&Value>,
    reason: Option<&str>,
) -> Value {
    let mut out = json!({
        "index": index,
        "tool": tool,
        "ok": verdict == PreflightVerdict::Passed,
        "verdict": verdict.as_str(),
        "checked": checked,
        "simulated": simulated,
        "planned": false,
        "assumed": false,
    });
    if let Some(code) = code {
        out["code"] = json!(code);
    }
    if let Some(message) = message {
        out["message"] = json!(message);
    }
    if let Some(details) = details {
        out["details"] = details.clone();
    }
    if let Some(reason) = reason {
        out["reason"] = json!(reason);
    }
    out
}

fn mark_step_planned(mut step: Value, assumed: bool) -> Value {
    step["planned"] = json!(true);
    step["assumed"] = json!(assumed);
    step
}

/// The most common `hfs_export_audio` argument mistakes: a top-level
/// `channels` field that does not exist (the channel layout is
/// `quality.channel_mode`), and an `end_sec` that resolved to a non-number.
fn export_argument_hint(tool: &str, arguments: &Value) -> Option<&'static str> {
    if tool != "hfs_export_audio" {
        return None;
    }
    if arguments.get("channels").is_some() {
        return Some(
            "hfs_export_audio has no top-level channels field; set quality.channel_mode to \"mono\" or \"stereo\".",
        );
    }
    if arguments
        .get("end_sec")
        .is_some_and(|value| !value.is_number())
    {
        return Some(
            "hfs_export_audio.end_sec must resolve to a number; check the flow variable used by output end_sec.",
        );
    }
    None
}

/// Add the context a bare `finite()` error cannot know: the timeline's project
/// length and the transform window that exceeded the available curve data.
fn annotate_curve_range_details(
    mut details: Value,
    operations: &[hifishifter_mcp_contract::Operation],
    timeline: &hifishifter_kernel::state::TimelineState,
) -> Value {
    if details.get("reason").and_then(Value::as_str) != Some("curve_value_out_of_range") {
        return details;
    }
    let mut best: Option<(usize, f64, f64)> = None;
    for (index, operation) in operations.iter().enumerate() {
        if let hifishifter_mcp_contract::Operation::TransformCurve {
            start_sec, end_sec, ..
        } = operation
        {
            let candidate = (index, *start_sec, *end_sec);
            if best.is_none_or(|(_, _, best_end)| candidate.2 > best_end) {
                best = Some(candidate);
            }
        }
    }
    // Mirror TimelineState::set_project_length's 4 second floor so the number
    // is the length the transform actually saw, not the pre-edit snapshot.
    let project_length_sec = best
        .map(|(index, _, _)| {
            operations[..index]
                .iter()
                .fold(timeline.project_sec, |length, operation| match operation {
                    hifishifter_mcp_contract::Operation::SetProjectLength { seconds } => {
                        seconds.max(4.0)
                    }
                    _ => length,
                })
        })
        .unwrap_or(timeline.project_sec);
    if let Some(object) = details.as_object_mut() {
        object.insert("project_length_sec".into(), json!(project_length_sec));
        if let Some((_index, start, end)) = best {
            object.insert("range_sec".into(), json!([start, end]));
            if let Some(remedies) = object.get_mut("remedies").and_then(Value::as_array_mut) {
                remedies.push(json!(Remedy::ask_user(
                    "flow.curve.window-exceeds-curve-data",
                    "Move the time-stretch (or set_project_length) step before this pitch transform so the curve window covers analyzed audio, or reduce end_sec.",
                )));
            }
        }
    }
    details
}

fn annotate_failure_details(mut details: Value, job: usize, step: usize, tool: &str) -> Value {
    if !details.is_object() {
        details = json!({});
    }
    if let Some(object) = details.as_object_mut() {
        object.insert("job_index".into(), json!(job));
        object.insert("step".into(), json!(step));
        object.insert("tool".into(), json!(tool));
    }
    details
}

/// Build the subset of a real `hfs_edit` result that the in-memory planner
/// can prove. It intentionally omits fields such as write_receipts: a later
/// step that depends on them is reported as unverified instead of trusting a
/// fabricated empty value.
fn simulated_edit_result(
    before: &hifishifter_kernel::state::TimelineState,
    after: &hifishifter_kernel::state::TimelineState,
    created: Value,
    normalization: Vec<Value>,
    operation: Vec<Value>,
) -> Value {
    let before_tracks: HashSet<&str> = before
        .tracks
        .iter()
        .map(|track| track.id.as_str())
        .collect();
    let before_clips: HashSet<&str> = before.clips.iter().map(|clip| clip.id.as_str()).collect();
    let created_track_ids: Vec<&str> = after
        .tracks
        .iter()
        .filter(|track| !before_tracks.contains(track.id.as_str()))
        .map(|track| track.id.as_str())
        .collect();
    let created_clip_ids: Vec<&str> = after
        .clips
        .iter()
        .filter(|clip| !before_clips.contains(clip.id.as_str()))
        .map(|clip| clip.id.as_str())
        .collect();
    let committed = HeadlessSession::revision_for(before) != HeadlessSession::revision_for(after);
    json!({
        "ok": true,
        "committed": committed,
        "revision": HeadlessSession::revision_for(after),
        "created_ids": created,
        "created_track_ids": created_track_ids,
        "created_clip_ids": created_clip_ids,
        "operation_receipts": operation,
        "normalization_receipts": normalization,
        "view_sync_pending": committed,
        "render_state": "check_app_status",
        "replayed": false,
    })
}

fn tool_preserves_timeline(tool: &str) -> bool {
    matches!(
        tool,
        "hfs_get_context"
            | "hfs_get_edit_capabilities"
            | "hfs_query"
            | "hfs_validate"
            | "hfs_get_guide"
            | "hfs_list_targets"
            | "hfs_export_audio"
            | "hfs_export_midi"
            | "hfs_export_pitch_midi"
            | "hfs_preview_pitch_midi_export"
            | "hfs_render_preview"
            | "hfs_compare_preview"
            | "hfs_wait_ready"
    )
}

/// `hifs batch --check`: schema validation plus a semantic, in-memory preflight.
///
/// `hfs_edit` steps run through the same `draft::apply` planner as execution on
/// a disposable timeline. Steps with external side effects (render, export,
/// reports, model-backed analysis) are never executed here; they become
/// `incomplete`, never `passed`. The returned summary keeps the legacy
/// `check` / `ok` / `errors` fields and adds the authoritative `preflight`.
pub fn check_batch(
    input: &BatchInput,
    base: &HeadlessConfig,
    options: &CheckOptions,
) -> (Value, Option<&'static str>) {
    let manifest = match parse_manifest(&input.text) {
        Ok(manifest) => manifest,
        Err(error) => {
            return finish_check(
                &input.display,
                None,
                0,
                0,
                0,
                0,
                Vec::new(),
                Vec::new(),
                vec![
                    json!({ "code": error.code, "message": error.message, "details": error.details }),
                ],
                PreflightVerdict::Blocked,
                0,
                options,
            );
        }
    };
    let workspace = resolve_workspace(input, &manifest);
    let mut config = base.clone();
    config.workspace = workspace.clone();
    let job_count = manifest.jobs.len();
    let outcomes = run_check_jobs(
        &manifest,
        &config,
        &workspace,
        options.jobs,
        options.fail_fast,
    );

    let mut checked_steps = 0usize;
    let mut planned_steps = 0usize;
    let mut assumed_steps = 0usize;
    let mut unverified_steps: Vec<UnverifiedStep> = Vec::new();
    let mut job_summaries: Vec<Value> = Vec::new();
    let mut errors: Vec<Value> = Vec::new();
    let mut skipped_jobs = 0usize;
    for (index, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            Some(outcome) => {
                checked_steps += outcome.checked_steps;
                planned_steps += outcome.planned_steps;
                assumed_steps += outcome.assumed_steps;
                unverified_steps.extend(outcome.unverified_steps);
                job_summaries.push(outcome.summary);
                errors.extend(outcome.errors);
            }
            None => {
                skipped_jobs += 1;
                job_summaries.push(json!({
                    "id": manifest.jobs[index].id,
                    "ok": false,
                    "verdict": "incomplete",
                    "skipped": true,
                    "reason": "stopped_after_fail_fast",
                    "steps": [],
                }));
            }
        }
    }
    let verdict = if !errors.is_empty() {
        PreflightVerdict::Blocked
    } else if !unverified_steps.is_empty() || skipped_jobs > 0 {
        PreflightVerdict::Incomplete
    } else {
        PreflightVerdict::Passed
    };
    let workspace_display = workspace.to_string_lossy().to_string();
    finish_check(
        &input.display,
        Some(workspace_display.as_str()),
        job_count,
        checked_steps,
        planned_steps,
        assumed_steps,
        job_summaries,
        unverified_steps,
        errors,
        verdict,
        skipped_jobs,
        options,
    )
}

/// Run the read-only preflight simulation for every job, in manifest order.
///
/// Shared by `hifs batch --check` and `hifs batch --skip-blocked`: both must use
/// exactly the same semantic preflight. `fail_fast` stops after the first
/// blocked job and leaves the remaining slots `None`.
fn run_check_jobs(
    manifest: &BatchManifest,
    config: &HeadlessConfig,
    workspace: &Path,
    jobs: usize,
    fail_fast: bool,
) -> Vec<Option<CheckJobOutcome>> {
    // The workers share the FCPE model; raise the session pool only for this
    // scoped batch run (the App / VST default stays 1).
    let _fcpe_pool = hifishifter_kernel::fcpe_onnx::scope_session_pool(jobs.clamp(1, 4));
    let job_count = manifest.jobs.len();
    let worker_count = jobs.max(1).min(job_count.max(1));
    let outcomes: Mutex<Vec<Option<CheckJobOutcome>>> =
        Mutex::new((0..job_count).map(|_| None).collect());
    if fail_fast || worker_count <= 1 {
        for (job_index, job) in manifest.jobs.iter().enumerate() {
            let outcome = check_job(job, job_index, config, workspace);
            let stop = fail_fast && outcome.verdict == PreflightVerdict::Blocked;
            outcomes.lock().unwrap_or_else(|error| error.into_inner())[job_index] = Some(outcome);
            if stop {
                break;
            }
        }
    } else {
        let next = Mutex::new(0usize);
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| loop {
                    let index = {
                        let mut guard = next.lock().unwrap_or_else(|error| error.into_inner());
                        if *guard >= job_count {
                            break;
                        }
                        let index = *guard;
                        *guard += 1;
                        index
                    };
                    let outcome = check_job(&manifest.jobs[index], index, config, workspace);
                    outcomes.lock().unwrap_or_else(|error| error.into_inner())[index] =
                        Some(outcome);
                });
            }
        });
    }
    outcomes
        .into_inner()
        .unwrap_or_else(|error| error.into_inner())
}

struct CheckJobOutcome {
    summary: Value,
    errors: Vec<Value>,
    unverified_steps: Vec<UnverifiedStep>,
    checked_steps: usize,
    planned_steps: usize,
    assumed_steps: usize,
    verdict: PreflightVerdict,
}

/// Run the read-only preflight simulation for one batch job.
fn check_job(
    job: &BatchJob,
    job_index: usize,
    config: &HeadlessConfig,
    workspace: &Path,
) -> CheckJobOutcome {
    let mut errors: Vec<Value> = Vec::new();
    let mut unverified_steps: Vec<UnverifiedStep> = Vec::new();
    let mut checked_steps = 0usize;
    let mut planned_steps = 0usize;
    let mut assumed_steps = 0usize;
    let mut assumed_ready_targets: HashSet<String> = HashSet::new();
    let mut step_summaries: Vec<Value> = Vec::new();
    let mut export_coverage: Option<Value> = None;
    let mut job_blocked = false;
    let mut job_unverified = false;
    let mut vars: Map<String, Value> = Map::new();
    vars.insert("job.id".into(), json!(job.id));
    vars.insert("job.index".into(), json!(job_index));
    vars.insert("workspace".into(), json!(workspace.to_string_lossy()));
    if let Some(raw) = &job.input_audio {
        let path = resolve_relative(Path::new(raw), workspace);
        match hifishifter_kernel::audio_utils::try_read_audio_header_only(&path) {
            Some(info) => {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string();
                vars.insert("input.path".into(), json!(path.to_string_lossy()));
                vars.insert("input.duration_sec".into(), json!(info.duration_sec));
                vars.insert("input.sample_rate".into(), json!(info.sample_rate));
                vars.insert("input.channels".into(), json!(info.channels));
                vars.insert("input.stem".into(), json!(stem));
            }
            None => {
                errors.push(json!({
                    "code": "MEDIA_MISSING",
                    "message": format!("audio file not found or unreadable: {}", path.display()),
                    "job": job_index,
                    "details": {
                        "path": path.to_string_lossy(),
                        "reason": "media_missing",
                        "remedies": [Remedy::ask_user(
                            "media.input-audio.choose",
                            "Check that input_audio names a readable audio file."
                        )]
                    }
                }));
                job_blocked = true;
            }
        }
    }
    let mut resolved_vars = Map::new();
    if !job_blocked {
        match evaluate_var_specs(&job.vars, &mut vars, &format!("/jobs/{job_index}/vars")) {
            Ok(values) => resolved_vars = values,
            Err(error) => {
                errors.push(json!({
                    "code": "INVALID_ARGUMENT",
                    "message": error.message,
                    "details": variable_error_details(Some(job_index), &error),
                    "job": job_index,
                }));
                job_blocked = true;
            }
        }
    }

    let session = HeadlessSession::new(config.clone());
    let mut timeline: Option<hifishifter_kernel::state::TimelineState> = None;
    if !job_blocked {
        match prepare_job_session(&session, job, workspace) {
            Ok(()) => {
                timeline = Some(
                    session
                        .document
                        .timeline
                        .lock()
                        .unwrap_or_else(|error| error.into_inner())
                        .clone(),
                );
            }
            Err(failure) => {
                let value = failure.value();
                let (code, message, details) = failure_parts(&value);
                errors.push(json!({
                    "code": code,
                    "message": message,
                    "details": details,
                    "job": job_index,
                }));
                job_blocked = true;
            }
        }
    }
    let mut state_known = timeline.is_some();
    let mut save_as_names: Vec<String> = Vec::new();
    let mut unknown_save_as: Vec<String> = Vec::new();
    let mut remaining_reason: Option<&'static str> = if job_blocked {
        Some("blocked_by_earlier_step")
    } else {
        None
    };

    for (step_index, step) in job.steps.iter().enumerate() {
        let tool = step.tool.as_str();
        if let Some(reason) = remaining_reason {
            unverified_steps.push(UnverifiedStep {
                job: Some(job_index),
                job_id: Some(job.id.clone()),
                step: step_index,
                reason: reason.to_string(),
            });
            step_summaries.push(preflight_step_summary(
                step_index,
                tool,
                PreflightVerdict::Incomplete,
                false,
                false,
                None,
                None,
                None,
                Some(reason),
            ));
            job_unverified = true;
            if let Some(name) = step.save_as.as_deref() {
                save_as_names.push(name.to_string());
                unknown_save_as.push(name.to_string());
            }
            continue;
        }
        if !crate::toolcall::tool_names()
            .iter()
            .any(|name| name == tool)
        {
            let message = format!("unknown tool '{tool}'");
            let details = json!({
                "job_index": job_index,
                "step": step_index,
                "tool": tool,
                "reason": "unknown_tool",
                "remedies": []
            });
            errors.push(json!({
                "code": "INVALID_ARGUMENT",
                "message": message,
                "details": details,
                "job": job_index,
                "step": step_index,
            }));
            step_summaries.push(preflight_step_summary(
                step_index,
                tool,
                PreflightVerdict::Blocked,
                false,
                false,
                Some("INVALID_ARGUMENT"),
                Some(&message),
                Some(&details),
                None,
            ));
            job_blocked = true;
            remaining_reason = Some("blocked_by_earlier_step");
            continue;
        }

        let placeholder_names = placeholders_in(&step.arguments);
        let mut unknown_variable: Option<String> = None;
        let mut unresolved_variable: Option<String> = None;
        for name in &placeholder_names {
            if vars.contains_key(name) {
                continue;
            }
            let root = name.split('.').next().unwrap_or(name.as_str());
            if unknown_save_as.iter().any(|known| known == root) {
                unknown_variable = Some(name.clone());
                break;
            }
            if save_as_names.iter().any(|known| known == root) {
                let suffix = name
                    .strip_prefix(root)
                    .and_then(|rest| rest.strip_prefix('.'))
                    .unwrap_or("");
                let field = suffix.split('.').next().unwrap_or("");
                if !suffix.contains('.') && UNSIMULATED_EDIT_RESULT_FIELDS.contains(&field) {
                    unknown_variable = Some(name.clone());
                } else {
                    unresolved_variable = Some(name.clone());
                }
                break;
            }
            unresolved_variable = Some(name.clone());
            break;
        }
        if unknown_variable.is_some() {
            let reason = "variable_depends_on_unverified_result";
            unverified_steps.push(UnverifiedStep {
                job: Some(job_index),
                job_id: Some(job.id.clone()),
                step: step_index,
                reason: reason.to_string(),
            });
            step_summaries.push(preflight_step_summary(
                step_index,
                tool,
                PreflightVerdict::Incomplete,
                false,
                false,
                None,
                None,
                None,
                Some(reason),
            ));
            job_unverified = true;
            if tool == "hfs_edit" {
                state_known = false;
            }
            if let Some(save_as) = step.save_as.as_deref() {
                save_as_names.push(save_as.to_string());
                unknown_save_as.push(save_as.to_string());
            }
            continue;
        }
        if let Some(name) = unresolved_variable {
            let message = format!("unresolved batch variable '{{{{{name}}}}}'");
            let details = json!({
                "job_index": job_index,
                "step": step_index,
                "tool": tool,
                "reason": "batch_variable_unresolved",
                "variable": name,
                "remedies": [Remedy::fix_argument(
                    "batch.variable.define-or-reuse",
                    "Use input.*, job.*, workspace, or a top-level field of an earlier save_as result.",
                    "arguments",
                    None,
                )]
            });
            errors.push(json!({
                "code": "BATCH_VARIABLE_UNRESOLVED",
                "message": message,
                "details": details,
                "job": job_index,
                "step": step_index,
            }));
            step_summaries.push(preflight_step_summary(
                step_index,
                tool,
                PreflightVerdict::Blocked,
                false,
                false,
                Some("BATCH_VARIABLE_UNRESOLVED"),
                Some(&message),
                Some(&details),
                None,
            ));
            job_blocked = true;
            remaining_reason = Some("blocked_by_earlier_step");
            continue;
        }

        let mut arguments = match resolve_variables(&step.arguments, &vars) {
            Ok(value) => value,
            Err(message) => {
                let details = json!({
                    "job_index": job_index,
                    "step": step_index,
                    "tool": tool,
                    "reason": "batch_variable_unresolved",
                    "remedies": [Remedy::fix_argument(
                        "batch.variable.define-or-reuse",
                        "Use input.*, job.*, workspace, or a top-level field of an earlier save_as result.",
                        "arguments",
                        None,
                    )]
                });
                errors.push(json!({
                    "code": "BATCH_VARIABLE_UNRESOLVED",
                    "message": message,
                    "details": details,
                    "job": job_index,
                    "step": step_index,
                }));
                step_summaries.push(preflight_step_summary(
                    step_index,
                    tool,
                    PreflightVerdict::Blocked,
                    false,
                    false,
                    Some("BATCH_VARIABLE_UNRESOLVED"),
                    Some(&message),
                    Some(&details),
                    None,
                ));
                job_blocked = true;
                remaining_reason = Some("blocked_by_earlier_step");
                continue;
            }
        };
        resolve_tool_paths(tool, &mut arguments, workspace);
        if let Some(object) = arguments.as_object_mut() {
            if tool == "hfs_edit" {
                if !object.contains_key("expected_revision") {
                    if let Some(tl) = &timeline {
                        object.insert(
                            "expected_revision".into(),
                            json!(HeadlessSession::revision_for(tl)),
                        );
                    }
                }
                if !object.contains_key("idempotency_key") {
                    object.insert(
                        "idempotency_key".into(),
                        json!(uuid::Uuid::new_v4().to_string()),
                    );
                }
            }
        }
        let argument_hint = export_argument_hint(tool, &arguments);
        let request = match editor_request_from_tool(tool, arguments) {
            Ok(request) => request,
            Err(message) => {
                let mut details = json!({
                    "job_index": job_index,
                    "step": step_index,
                    "tool": tool,
                    "reason": "invalid_tool_arguments",
                    "remedies": []
                });
                if let Some(hint) = argument_hint {
                    details["hint"] = json!(hint);
                }
                errors.push(json!({
                    "code": "INVALID_ARGUMENT",
                    "message": message,
                    "details": details,
                    "job": job_index,
                    "step": step_index,
                }));
                step_summaries.push(preflight_step_summary(
                    step_index,
                    tool,
                    PreflightVerdict::Blocked,
                    false,
                    false,
                    Some("INVALID_ARGUMENT"),
                    Some(&message),
                    Some(&details),
                    None,
                ));
                job_blocked = true;
                remaining_reason = Some("blocked_by_earlier_step");
                continue;
            }
        };
        let read_only = matches!(
            &request,
            EditorRequest::Query(_)
                | EditorRequest::Context
                | EditorRequest::Capabilities(_)
                | EditorRequest::Validate(_)
                | EditorRequest::Guide(_)
                | EditorRequest::ListTargets(_)
        );
        match request {
            EditorRequest::Wait(wait) => {
                if !state_known {
                    let reason = "state_depends_on_unverified_step";
                    unverified_steps.push(UnverifiedStep {
                        job: Some(job_index),
                        job_id: Some(job.id.clone()),
                        step: step_index,
                        reason: reason.to_string(),
                    });
                    step_summaries.push(preflight_step_summary(
                        step_index,
                        tool,
                        PreflightVerdict::Incomplete,
                        false,
                        false,
                        None,
                        None,
                        None,
                        Some(reason),
                    ));
                    job_unverified = true;
                    if let Some(name) = step.save_as.as_deref() {
                        save_as_names.push(name.to_string());
                        unknown_save_as.push(name.to_string());
                    }
                    continue;
                }
                let targets: Vec<String> = wait
                    .targets
                    .iter()
                    .map(|target| match target {
                        WaitTarget::PitchAnalysis => "pitch_analysis",
                        WaitTarget::ClipRender => "clip_render",
                        WaitTarget::GuiView => "gui_view",
                    })
                    .map(str::to_owned)
                    .collect();
                if targets.is_empty() {
                    let message = "targets must be non-empty".to_string();
                    let details = json!({
                        "job_index": job_index,
                        "step": step_index,
                        "tool": tool,
                        "reason": "invalid_wait_targets",
                        "remedies": []
                    });
                    errors.push(json!({
                        "code": "INVALID_ARGUMENT",
                        "message": message,
                        "details": details,
                        "job": job_index,
                        "step": step_index,
                    }));
                    step_summaries.push(preflight_step_summary(
                        step_index,
                        tool,
                        PreflightVerdict::Blocked,
                        false,
                        false,
                        Some("INVALID_ARGUMENT"),
                        Some(&message),
                        Some(&details),
                        None,
                    ));
                    job_blocked = true;
                    remaining_reason = Some("blocked_by_earlier_step");
                    continue;
                }
                for target in &targets {
                    assumed_ready_targets.insert(target.clone());
                }
                planned_steps += 1;
                assumed_steps += 1;
                let mut summary = preflight_step_summary(
                    step_index,
                    tool,
                    PreflightVerdict::Passed,
                    false,
                    false,
                    None,
                    None,
                    None,
                    None,
                );
                summary = mark_step_planned(summary, true);
                summary["assumptions"] = json!({ "targets": targets });
                step_summaries.push(summary);
                if let Some(name) = step.save_as.as_deref() {
                    save_as_names.push(name.to_string());
                    unknown_save_as.push(name.to_string());
                }
            }
            EditorRequest::ExportAudio(export) => {
                if !state_known {
                    let reason = "state_depends_on_unverified_step";
                    unverified_steps.push(UnverifiedStep {
                        job: Some(job_index),
                        job_id: Some(job.id.clone()),
                        step: step_index,
                        reason: reason.to_string(),
                    });
                    step_summaries.push(preflight_step_summary(
                        step_index,
                        tool,
                        PreflightVerdict::Incomplete,
                        false,
                        false,
                        None,
                        None,
                        None,
                        Some(reason),
                    ));
                    job_unverified = true;
                    if let Some(name) = step.save_as.as_deref() {
                        save_as_names.push(name.to_string());
                        unknown_save_as.push(name.to_string());
                    }
                    continue;
                }
                let Some(current_timeline) = timeline.as_ref() else {
                    continue;
                };
                let current_revision = HeadlessSession::revision_for(current_timeline);
                let permissions = session.document.control.permissions_snapshot();
                let protected = hifishifter_editor_service::path_safety::protected_paths(&session);
                let mut assumed_ready = false;
                let planned =
                    match hifishifter_editor_service::export::plan_export_audio_with_protected(
                        current_timeline,
                        &current_revision,
                        &permissions,
                        &protected,
                        &export,
                        false,
                    ) {
                        Ok(plan) => Ok(plan),
                        Err(failure)
                            if failure.code == "RENDER_NOT_READY"
                                && assumed_ready_targets.contains("clip_render") =>
                        {
                            assumed_ready = true;
                            hifishifter_editor_service::export::plan_export_audio_with_protected(
                                current_timeline,
                                &current_revision,
                                &permissions,
                                &protected,
                                &export,
                                true,
                            )
                        }
                        Err(failure) => Err(failure),
                    };
                match planned {
                    Ok(plan) => {
                        let content_end_sec =
                            hifishifter_kernel::validation::latest_clip_end_sec(current_timeline);
                        let covers_content = plan.end_sec + 1e-6 >= content_end_sec;
                        let source = step.export_end_sec_source;
                        let mut coverage = json!({
                            "start_sec": plan.start_sec,
                            "end_sec": plan.end_sec,
                            "content_end_sec": content_end_sec,
                            "covers_content": covers_content,
                        });
                        if let Some(source) = source {
                            coverage["end_sec_source"] = json!(source.as_str());
                        }
                        let defaulted_window = matches!(
                            source,
                            Some(source) if source != ExportEndSecSource::OutputEndSec
                        );
                        if !covers_content && defaulted_window {
                            let source_text = source
                                .map(ExportEndSecSource::as_str)
                                .unwrap_or("the input duration");
                            let message = format!(
                                "the export window ends at {}s but the edited content ends at {}s; end_sec came from {}",
                                plan.end_sec, content_end_sec, source_text
                            );
                            let details = json!({
                                "reason": "flow_export_truncated",
                                "job_index": job_index,
                                "step": step_index,
                                "tool": tool,
                                "start_sec": plan.start_sec,
                                "end_sec": plan.end_sec,
                                "content_end_sec": content_end_sec,
                                "end_sec_source": source.map(ExportEndSecSource::as_str),
                                "remedies": [Remedy::fix_argument(
                                    "flow.export.cover-content",
                                    "Add a set_project_length step for the new length, or write output end_sec=$<length variable>, so hfs_export_audio covers the edited content.",
                                    "arguments.end_sec",
                                    None,
                                )],
                            });
                            errors.push(json!({
                                "code": "INVALID_ARGUMENT",
                                "message": message,
                                "details": details,
                                "job": job_index,
                                "step": step_index,
                            }));
                            let mut summary = preflight_step_summary(
                                step_index,
                                tool,
                                PreflightVerdict::Blocked,
                                false,
                                false,
                                Some("INVALID_ARGUMENT"),
                                Some(&message),
                                Some(&details),
                                None,
                            );
                            summary["plan"] = plan.summary();
                            step_summaries.push(summary);
                            export_coverage = Some(coverage);
                            job_blocked = true;
                            remaining_reason = Some("blocked_by_earlier_step");
                            continue;
                        }
                        if !covers_content && source == Some(ExportEndSecSource::OutputEndSec) {
                            coverage["warnings"] = json!(["flow_export_truncated_explicit"]);
                        }
                        export_coverage = Some(coverage);
                        planned_steps += 1;
                        if assumed_ready {
                            assumed_steps += 1;
                        }
                        let mut summary = preflight_step_summary(
                            step_index,
                            tool,
                            PreflightVerdict::Passed,
                            false,
                            false,
                            None,
                            None,
                            None,
                            None,
                        );
                        summary = mark_step_planned(summary, assumed_ready);
                        summary["plan"] = plan.summary();
                        if assumed_ready {
                            let mut targets: Vec<String> =
                                assumed_ready_targets.iter().cloned().collect();
                            targets.sort();
                            summary["assumed_ready_targets"] = json!(targets);
                        }
                        step_summaries.push(summary);
                        if let Some(name) = step.save_as.as_deref() {
                            save_as_names.push(name.to_string());
                            unknown_save_as.push(name.to_string());
                        }
                    }
                    Err(failure) => {
                        let value = failure.value();
                        let (code, message, details) = failure_parts(&value);
                        let details =
                            annotate_failure_details(details, job_index, step_index, tool);
                        errors.push(json!({
                            "code": code,
                            "message": message,
                            "details": details,
                            "job": job_index,
                            "step": step_index,
                        }));
                        step_summaries.push(preflight_step_summary(
                            step_index,
                            tool,
                            PreflightVerdict::Blocked,
                            false,
                            false,
                            Some(&code),
                            Some(&message),
                            Some(&details),
                            None,
                        ));
                        job_blocked = true;
                        remaining_reason = Some("blocked_by_earlier_step");
                    }
                }
            }
            EditorRequest::Edit(edit) => {
                // Any edit may invalidate the postcondition recorded by an
                // earlier wait_ready step.
                assumed_ready_targets.clear();
                if !state_known {
                    let reason = "state_depends_on_unverified_step";
                    unverified_steps.push(UnverifiedStep {
                        job: Some(job_index),
                        job_id: Some(job.id.clone()),
                        step: step_index,
                        reason: reason.to_string(),
                    });
                    step_summaries.push(preflight_step_summary(
                        step_index,
                        tool,
                        PreflightVerdict::Incomplete,
                        false,
                        false,
                        None,
                        None,
                        None,
                        Some(reason),
                    ));
                    job_unverified = true;
                    if let Some(name) = step.save_as.as_deref() {
                        save_as_names.push(name.to_string());
                        unknown_save_as.push(name.to_string());
                    }
                    continue;
                }
                if edit.expected_scope.is_some() {
                    let reason = "scope_validation_not_simulated";
                    unverified_steps.push(UnverifiedStep {
                        job: Some(job_index),
                        job_id: Some(job.id.clone()),
                        step: step_index,
                        reason: reason.to_string(),
                    });
                    step_summaries.push(preflight_step_summary(
                        step_index,
                        tool,
                        PreflightVerdict::Incomplete,
                        false,
                        false,
                        None,
                        None,
                        None,
                        Some(reason),
                    ));
                    job_unverified = true;
                    state_known = false;
                    if let Some(name) = step.save_as.as_deref() {
                        save_as_names.push(name.to_string());
                        unknown_save_as.push(name.to_string());
                    }
                    continue;
                }
                let unsimulated_reason = if edit.operations.iter().any(|operation| {
                    matches!(
                        operation,
                        hifishifter_mcp_contract::Operation::ApplySyllablePlan { .. }
                            | hifishifter_mcp_contract::Operation::ApplyArrangementPlan { .. }
                    )
                }) {
                    Some("plan_expansion_not_simulated")
                } else if edit.operations.iter().any(|operation| {
                    matches!(
                        operation,
                        hifishifter_mcp_contract::Operation::ImportMidiTake { .. }
                            | hifishifter_mcp_contract::Operation::ReplaceClipSource { .. }
                    )
                }) {
                    // The real editor applies allowed-root checks before draft::apply.
                    // That helper creates its private root, which a read-only preflight
                    // must not do; report this step as unverified instead of pretending.
                    Some("path_permission_not_simulated")
                } else {
                    None
                };
                if let Some(reason) = unsimulated_reason {
                    unverified_steps.push(UnverifiedStep {
                        job: Some(job_index),
                        job_id: Some(job.id.clone()),
                        step: step_index,
                        reason: reason.to_string(),
                    });
                    step_summaries.push(preflight_step_summary(
                        step_index,
                        tool,
                        PreflightVerdict::Incomplete,
                        false,
                        false,
                        None,
                        None,
                        None,
                        Some(reason),
                    ));
                    job_unverified = true;
                    state_known = false;
                    if let Some(name) = step.save_as.as_deref() {
                        save_as_names.push(name.to_string());
                        unknown_save_as.push(name.to_string());
                    }
                    continue;
                }
                let Some(current_timeline) = timeline.as_ref() else {
                    continue;
                };
                let current_revision = HeadlessSession::revision_for(current_timeline);
                if let Some(expected) = edit.expected_revision.as_deref() {
                    if expected != current_revision {
                        let message =
                            "the simulated project changed since the revision you supplied";
                        let details = json!({
                            "job_index": job_index,
                            "step": step_index,
                            "tool": tool,
                            "reason": "revision_conflict",
                            "expected_revision": expected,
                            "current_revision": current_revision,
                            "remedies": [Remedy::ask_user(
                                "revision.refresh-or-omit",
                                "Read the current revision and retry, or omit expected_revision so the batch fills it at execution time."
                            )]
                        });
                        errors.push(json!({
                            "code": "REVISION_CONFLICT",
                            "message": message,
                            "details": details,
                            "job": job_index,
                            "step": step_index,
                        }));
                        step_summaries.push(preflight_step_summary(
                            step_index,
                            tool,
                            PreflightVerdict::Blocked,
                            false,
                            false,
                            Some("REVISION_CONFLICT"),
                            Some(message),
                            Some(&details),
                            None,
                        ));
                        job_blocked = true;
                        remaining_reason = Some("blocked_by_earlier_step");
                        continue;
                    }
                }
                checked_steps += 1;
                let before = current_timeline.clone();
                match hifishifter_editor_service::draft::apply(
                    current_timeline.clone(),
                    &edit.operations,
                    session.document.ui_settings.lock_param_lines,
                    &session,
                ) {
                    Ok((candidate, created, normalization, operation)) => {
                        let result = simulated_edit_result(
                            &before,
                            &candidate,
                            created,
                            normalization,
                            operation,
                        );
                        timeline = Some(candidate);
                        if let Some(name) = step.save_as.as_deref() {
                            save_as_names.push(name.to_string());
                            if let Some(object) = result.as_object() {
                                for (key, value) in object {
                                    vars.insert(format!("{name}.{key}"), value.clone());
                                }
                            }
                        }
                        step_summaries.push(preflight_step_summary(
                            step_index,
                            tool,
                            PreflightVerdict::Passed,
                            true,
                            true,
                            None,
                            None,
                            None,
                            None,
                        ));
                    }
                    Err(failure) => {
                        let value = failure.value();
                        let (code, message, details) = failure_parts(&value);
                        let details =
                            annotate_failure_details(details, job_index, step_index, tool);
                        let details = annotate_curve_range_details(
                            details,
                            &edit.operations,
                            current_timeline,
                        );
                        errors.push(json!({
                            "code": code,
                            "message": message,
                            "details": details,
                            "job": job_index,
                            "step": step_index,
                        }));
                        step_summaries.push(preflight_step_summary(
                            step_index,
                            tool,
                            PreflightVerdict::Blocked,
                            true,
                            true,
                            Some(&code),
                            Some(&message),
                            Some(&details),
                            None,
                        ));
                        job_blocked = true;
                        remaining_reason = Some("blocked_by_earlier_step");
                    }
                }
            }
            _ => {
                let reason = if read_only {
                    "read_only_tool_not_simulated"
                } else {
                    "external_side_effect_not_simulated"
                };
                unverified_steps.push(UnverifiedStep {
                    job: Some(job_index),
                    job_id: Some(job.id.clone()),
                    step: step_index,
                    reason: reason.to_string(),
                });
                step_summaries.push(preflight_step_summary(
                    step_index,
                    tool,
                    PreflightVerdict::Incomplete,
                    false,
                    false,
                    None,
                    None,
                    None,
                    Some(reason),
                ));
                job_unverified = true;
                if !tool_preserves_timeline(tool) {
                    state_known = false;
                    assumed_ready_targets.clear();
                }
                if let Some(name) = step.save_as.as_deref() {
                    save_as_names.push(name.to_string());
                    unknown_save_as.push(name.to_string());
                }
            }
        }
    }
    // Every batch error carries both the ordinal `job` and the manifest's
    // `job_id`; the latter is the cross-file primary key.
    for error in &mut errors {
        if let Some(object) = error.as_object_mut() {
            object.insert("job_id".into(), json!(job.id));
        }
    }
    let job_verdict = if job_blocked {
        PreflightVerdict::Blocked
    } else if job_unverified {
        PreflightVerdict::Incomplete
    } else {
        PreflightVerdict::Passed
    };
    let mut summary = json!({
        "id": job.id,
        "ok": job_verdict == PreflightVerdict::Passed,
        "verdict": job_verdict.as_str(),
        "steps": step_summaries,
    });
    if !job.vars.is_empty() || !resolved_vars.is_empty() {
        summary["resolved_vars"] = json!(resolved_vars);
    }
    if let Some(coverage) = export_coverage {
        summary["export_coverage"] = coverage;
    }
    CheckJobOutcome {
        summary,
        errors,
        unverified_steps,
        checked_steps,
        planned_steps,
        assumed_steps,
        verdict: job_verdict,
    }
}

/// Count a verdict field over an iterator of serialized verdict names.
fn verdict_counts<'a>(verdicts: impl Iterator<Item = &'a str>) -> Value {
    let (mut passed, mut blocked, mut incomplete) = (0usize, 0usize, 0usize);
    for verdict in verdicts {
        match verdict {
            "passed" => passed += 1,
            "blocked" => blocked += 1,
            "incomplete" => incomplete += 1,
            _ => {}
        }
    }
    json!({ "passed": passed, "blocked": blocked, "incomplete": incomplete })
}

/// Build the final `hifs batch --check` result and its exit code.
///
/// Counts are always present so a consumer can reason about a large manifest
/// without walking `jobs[]`. `--summary` drops the two large detail arrays
/// (`jobs[]` and `preflight.unverified_steps[]`); `--max-errors` caps
/// `errors[]` without changing the verdict.
#[allow(clippy::too_many_arguments)]
fn finish_check(
    manifest: &str,
    workspace: Option<&str>,
    job_count: usize,
    checked_steps: usize,
    planned_steps: usize,
    assumed_steps: usize,
    job_summaries: Vec<Value>,
    unverified_steps: Vec<UnverifiedStep>,
    mut errors: Vec<Value>,
    verdict: PreflightVerdict,
    skipped_jobs: usize,
    options: &CheckOptions,
) -> (Value, Option<&'static str>) {
    let ok = verdict == PreflightVerdict::Passed;
    let total_errors = errors.len();
    let truncated = options.max_errors.is_some_and(|max| total_errors > max);
    if let Some(max) = options.max_errors {
        errors.truncate(max);
    }

    let job_verdicts = verdict_counts(
        job_summaries
            .iter()
            .filter_map(|job| job["verdict"].as_str()),
    );
    let step_verdicts = verdict_counts(
        job_summaries
            .iter()
            .flat_map(|job| job["steps"].as_array().into_iter().flatten())
            .filter_map(|step| step["verdict"].as_str()),
    );
    let mut unverified_by_reason: BTreeMap<String, usize> = BTreeMap::new();
    for step in &unverified_steps {
        *unverified_by_reason.entry(step.reason.clone()).or_default() += 1;
    }

    let preflight = PreflightReport::new(verdict, checked_steps, unverified_steps)
        .with_plan_counts(planned_steps, assumed_steps);
    let mut value = json!({
        "check": true,
        "manifest": manifest,
        "ok": ok,
        "summary": {
            "jobs": job_count,
            "errors": total_errors,
            "job_verdicts": job_verdicts,
            "step_verdicts": step_verdicts,
            "checked_steps": checked_steps,
            "planned_steps": planned_steps,
            "assumed_steps": assumed_steps,
            "unverified_by_reason": unverified_by_reason,
            "skipped_jobs": skipped_jobs,
        },
        "errors": errors,
        "preflight": preflight,
    });
    if let Some(workspace) = workspace {
        value["workspace"] = json!(workspace);
    }
    if options.summary {
        if let Some(object) = value.as_object_mut() {
            object.remove("jobs");
        }
        if let Some(preflight) = value["preflight"].as_object_mut() {
            preflight.remove("unverified_steps");
        }
    } else {
        value["jobs"] = json!(job_summaries);
    }
    if truncated {
        value["errors_truncated"] = json!(true);
        value["errors_total"] = json!(total_errors);
    }
    let code = match verdict {
        PreflightVerdict::Passed => None,
        PreflightVerdict::Blocked => Some("PREFLIGHT_BLOCKED"),
        PreflightVerdict::Incomplete => Some("PREFLIGHT_INCOMPLETE"),
    };
    (value, code)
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
        Value::Array(items) => items
            .iter()
            .for_each(|item| collect_placeholder_strings(item, out)),
        Value::Object(map) => map
            .values()
            .for_each(|item| collect_placeholder_strings(item, out)),
        _ => {}
    }
}

/// Resolve the path-like fields of one tool call against the batch workspace.
fn resolve_tool_paths(tool: &str, arguments: &mut Value, workspace: &Path) {
    let Some(object) = arguments.as_object_mut() else {
        return;
    };
    let keys: &[&str] = match tool {
        "hfs_export_audio" => &[
            "output_path",
            "split_tracks_dir",
            "collect_media_dir",
            "project_copy_path",
        ],
        "hfs_export_midi" => &["output_path"],
        "hfs_export_pitch_midi" => &["output_path"],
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
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace.join(path)
    }
}

fn resolve_variables(value: &Value, vars: &Map<String, Value>) -> Result<Value, String> {
    match value {
        Value::String(text) => resolve_string(text, vars),
        Value::Array(items) => items
            .iter()
            .map(|item| resolve_variables(item, vars))
            .collect(),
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
        vars.insert(
            "step.output".into(),
            json!({ "path": "a.wav", "bytes": 10 }),
        );
        vars
    }

    #[test]
    fn whole_placeholder_preserves_json_type() {
        assert_eq!(
            resolve_string("{{input.duration_sec}}", &vars()).unwrap(),
            json!(12.5)
        );
        assert_eq!(
            resolve_string("{{input.channels}}", &vars()).unwrap(),
            json!(2)
        );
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
        assert!(resolve_string("{{input.missing}}", &vars())
            .unwrap_err()
            .contains("unresolved"));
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
        assert!(args["output_path"]
            .as_str()
            .unwrap()
            .ends_with("clip-01-C4.wav"));
        assert!(args["split_tracks_dir"]
            .as_str()
            .unwrap()
            .ends_with("split"));

        let absolute_path = if cfg!(windows) {
            "C:\\abs\\out.wav"
        } else {
            "/abs/out.wav"
        };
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
    fn export_argument_hint_only_applies_to_export_audio() {
        assert!(export_argument_hint("hfs_export_audio", &json!({"channels": 1})).is_some());
        assert!(export_argument_hint(
            "hfs_export_audio",
            &json!({"quality": {"channel_mode": "mono"}})
        )
        .is_none());
        assert!(export_argument_hint("hfs_edit", &json!({"channels": 1})).is_none());
        assert!(export_argument_hint("hfs_export_audio", &json!({"end_sec": "oops"})).is_some());
        assert!(export_argument_hint("hfs_export_audio", &json!({"end_sec": 2.0})).is_none());
    }

    #[test]
    fn manifest_unknown_fields_report_a_json_pointer() {
        let text =
            r#"{"schema":"hifs-headless-batch/1","jobs":[{"id":"a","steps":[],"argumets":{}}]}"#;
        let error = parse_manifest(text).unwrap_err();
        assert_eq!(error.code, "INVALID_ARGUMENT");
        assert_eq!(error.details["pointer"], "/jobs/0/argumets");
    }

    #[test]
    fn placeholder_scan_finds_nested_names() {
        let value =
            json!({"a": "{{input.path}}", "b": ["x-{{job.id}}", {"c": "{{edit.created_ids}}"}]});
        let mut names = placeholders_in(&value);
        names.sort();
        assert_eq!(names, vec!["edit.created_ids", "input.path", "job.id"]);
    }
}
