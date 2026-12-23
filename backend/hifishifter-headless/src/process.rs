//! `hifs process`: a single audio file in, one edited audio file out.
//!
//! The process command is deliberately a thin compiler over the existing
//! `hifs batch` execution path. It builds an in-memory one-job
//! `hifs-headless-batch/1` manifest (scratch project, setup edit, readiness
//! wait, user operations and export), then calls the same `run_batch` /
//! `check_batch` functions as every other batch. There is no second renderer
//! or exporter in this module.

use crate::batch::{
    check_batch, json_pointer, run_batch, variable_error_details, BatchError, BatchInput,
    BatchJob, BatchManifest, BatchOptions, BatchProject, BatchStep, BATCH_SCHEMA,
    CheckOptions,
};
use crate::config::HeadlessConfig;
use crate::envelope::{self, Warning};
use crate::expression::{evaluate_var_specs, VarSpec};
use crate::recipe_templates::{render_template, TemplateError};
use hifishifter_mcp::{AudioExportFormat, AudioExportQuality, TrackSelectionSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub const PROCESS_SCHEMA: &str = "hifs-process/1";

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessTrack {
    #[serde(default = "default_track_name")]
    pub name: String,
    #[serde(default = "default_true")]
    pub compose_enabled: bool,
    #[serde(default = "default_volume")]
    pub volume: f32,
}

impl Default for ProcessTrack {
    fn default() -> Self {
        Self {
            name: default_track_name(),
            compose_enabled: true,
            volume: default_volume(),
        }
    }
}

fn default_track_name() -> String {
    "Main".to_string()
}

fn default_true() -> bool {
    true
}

fn default_volume() -> f32 {
    1.0
}

/// Optional export settings for a process recipe. Every field maps directly
/// to `hfs_export_audio`; `output_path` comes from the CLI and is intentionally
/// not accepted here.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessOutput {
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
    pub start_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_sec: Option<f64>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overwrite: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProcessRecipe {
    pub schema: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track: Option<ProcessTrack>,
    #[serde(default)]
    pub vars: Vec<VarSpec>,
    pub operations: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<ProcessOutput>,
}

/// Where a process recipe comes from: an explicit file or a built-in template.
#[derive(Debug, Clone)]
pub enum ProcessSource {
    Recipe(PathBuf),
    Template { id: String, sets: Vec<String> },
}

/// Result of one process invocation. The CLI handler turns this into the one
/// `hifs-headless/1` envelope; process itself never writes stdout.
#[derive(Debug, Clone)]
pub struct ProcessOutcome {
    pub ok: bool,
    pub code: Option<String>,
    pub message: String,
    pub details: Value,
    pub result: Option<Value>,
    pub warnings: Vec<Warning>,
}

impl ProcessOutcome {
    pub fn exit_code(&self) -> i32 {
        envelope::exit_code_for(self.code.as_deref())
    }
}

fn failure(code: &str, message: impl Into<String>, details: Value) -> ProcessOutcome {
    ProcessOutcome {
        ok: false,
        code: Some(code.to_string()),
        message: message.into(),
        details: details,
        result: None,
        warnings: Vec::new(),
    }
}

fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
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
    let Some(out) = std::fs::canonicalize(parent).ok().map(|p| p.join(file_name)) else {
        return false;
    };
    std::fs::canonicalize(input).ok().is_some_and(|input| input == out)
}

fn read_recipe(path: &Path) -> Result<String, BatchError> {
    if path == Path::new("-") {
        let mut text = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).map_err(|error| BatchError {
            code: "INVALID_ARGUMENT".into(),
            message: format!("cannot read process recipe from stdin: {error}"),
            details: json!({ "reason": "recipe_unreadable", "field": "/recipe" }),
        })?;
        return Ok(text);
    }
    std::fs::read_to_string(path).map_err(|error| BatchError {
        code: "INVALID_ARGUMENT".into(),
        message: format!("cannot read process recipe '{}': {error}", path.display()),
        details: json!({
            "reason": "recipe_unreadable",
            "field": "/recipe",
            "path": path.to_string_lossy(),
        }),
    })
}

fn parse_recipe(text: &str) -> Result<ProcessRecipe, BatchError> {
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let recipe: ProcessRecipe = serde_path_to_error::deserialize(&mut deserializer).map_err(|error| {
        let field = json_pointer(error.path());
        BatchError {
            code: "INVALID_ARGUMENT".into(),
            message: format!("process recipe is invalid: {error}"),
            details: json!({
                "reason": "recipe_invalid",
                "field": field,
                "pointer": field,
            }),
        }
    })?;
    if recipe.schema != PROCESS_SCHEMA {
        return Err(BatchError {
            code: "INVALID_ARGUMENT".into(),
            message: format!("process recipe schema must be {PROCESS_SCHEMA}"),
            details: json!({
                "reason": "schema_mismatch",
                "field": "/schema",
                "expected": PROCESS_SCHEMA,
                "found": recipe.schema,
            }),
        });
    }
    for (index, operation) in recipe.operations.iter().enumerate() {
        if !operation.is_object() {
            return Err(BatchError {
                code: "INVALID_ARGUMENT".into(),
                message: format!("operations[{index}] must be an object"),
                details: json!({
                    "reason": "recipe_invalid",
                    "field": format!("/operations/{index}"),
                }),
            });
        }
    }
    Ok(recipe)
}

fn input_value(path: &Path, info: &hifishifter_kernel::audio_utils::WavInfo) -> Value {
    json!({
        "path": path.to_string_lossy(),
        "duration_sec": info.duration_sec,
        "sample_rate": info.sample_rate,
        "channels": info.channels,
        "frames": info.total_frames,
        "stem": path.file_stem().and_then(|s| s.to_str()).unwrap_or(""),
    })
}

fn input_context(path: &Path, info: &hifishifter_kernel::audio_utils::WavInfo, job_id: &str, workspace: &Path) -> Map<String, Value> {
    let mut vars = Map::new();
    vars.insert("job.id".into(), json!(job_id));
    vars.insert("job.index".into(), json!(0));
    vars.insert("workspace".into(), json!(workspace.to_string_lossy()));
    vars.insert("input.path".into(), json!(path.to_string_lossy()));
    vars.insert("input.duration_sec".into(), json!(info.duration_sec));
    vars.insert("input.sample_rate".into(), json!(info.sample_rate));
    vars.insert("input.channels".into(), json!(info.channels));
    vars.insert(
        "input.stem".into(),
        json!(path.file_stem().and_then(|s| s.to_str()).unwrap_or("")),
    );
    vars
}

fn creates_compose_enabled_track(recipe: &ProcessRecipe) -> bool {
    recipe.operations.iter().any(|operation| {
        operation.get("kind").and_then(Value::as_str) == Some("create_track")
            && operation.get("compose_enabled").and_then(Value::as_bool) == Some(true)
    })
}

/// Compile one process recipe for one concrete input/output pair into the
/// exact `hifs-headless-batch/1` job shape used by `hifs process` and
/// `hifs batch --from-dir`.
pub fn compile_job(
    recipe: &ProcessRecipe,
    job_id: &str,
    input: &Path,
    output: &Path,
    info: &hifishifter_kernel::audio_utils::WavInfo,
) -> BatchJob {
    let track = recipe.track.clone().unwrap_or_default();
    let output_cfg = recipe.output.clone().unwrap_or_default();
    let mut operations = vec![
        json!({
            "kind": "create_track",
            "client_id": "main",
            "name": track.name,
            "compose_enabled": track.compose_enabled,
            "volume": track.volume,
        }),
        json!({
            "kind": "import_clip",
            "client_id": "main_clip",
            "track_id": "main",
            "path": "{{input.path}}",
            "start_sec": 0.0,
        }),
        json!({
            "kind": "set_project_length",
            "seconds": "{{input.duration_sec}}",
        }),
    ];
    operations.extend(recipe.operations.iter().cloned());

    let mut steps = vec![BatchStep {
        tool: "hfs_edit".to_string(),
        arguments: json!({ "operations": operations }),
        save_as: None,
    }];
    let mut targets = Vec::new();
    if track.compose_enabled || creates_compose_enabled_track(recipe) {
        targets.push("pitch_analysis");
    }
    targets.push("clip_render");
    steps.push(BatchStep {
        tool: "hfs_wait_ready".to_string(),
        arguments: json!({ "targets": targets }),
        save_as: None,
    });
    steps.push(BatchStep {
        tool: "hfs_export_audio".to_string(),
        arguments: export_arguments(output, &output_cfg, info.duration_sec),
        save_as: None,
    });

    BatchJob {
        id: job_id.to_string(),
        project: Some(BatchProject::Scratch {
            name: recipe
                .name
                .clone()
                .or_else(|| input.file_stem().and_then(|s| s.to_str()).map(str::to_owned)),
        }),
        input_audio: Some(input.to_string_lossy().to_string()),
        vars: recipe.vars.clone(),
        steps,
    }
}

fn compile_manifest(
    recipe: &ProcessRecipe,
    job_id: &str,
    input: &Path,
    output: &Path,
    info: &hifishifter_kernel::audio_utils::WavInfo,
    workspace: &Path,
) -> BatchManifest {
    BatchManifest {
        schema: BATCH_SCHEMA.to_string(),
        workspace: Some(workspace.to_string_lossy().to_string()),
        defaults: None,
        jobs: vec![compile_job(recipe, job_id, input, output, info)],
    }
}

fn export_arguments(output: &Path, cfg: &ProcessOutput, duration_sec: f64) -> Value {
    let mut map = Map::new();
    map.insert("output_path".into(), json!(output.to_string_lossy()));
    map.insert("start_sec".into(), json!(cfg.start_sec.unwrap_or(0.0)));
    map.insert("end_sec".into(), json!(cfg.end_sec.unwrap_or(duration_sec)));
    if cfg.track_ids.is_empty() && cfg.track_selection.is_none() {
        map.insert("track_selection".into(), json!({ "scope": "all" }));
    }
    if !cfg.track_ids.is_empty() {
        map.insert("track_ids".into(), json!(cfg.track_ids));
    }
    if let Some(value) = &cfg.format {
        map.insert("format".into(), serde_json::to_value(value).unwrap_or(Value::Null));
    }
    if let Some(value) = cfg.sample_rate {
        map.insert("sample_rate".into(), json!(value));
    }
    if let Some(value) = &cfg.quality {
        map.insert("quality".into(), serde_json::to_value(value).unwrap_or(Value::Null));
    }
    if let Some(value) = &cfg.track_selection {
        map.insert(
            "track_selection".into(),
            serde_json::to_value(value).unwrap_or(Value::Null),
        );
    }
    if let Some(value) = cfg.apply_pitch_edit {
        map.insert("apply_pitch_edit".into(), json!(value));
    }
    if let Some(value) = cfg.peak_guard_dbfs {
        map.insert("peak_guard_dbfs".into(), json!(value));
    }
    if let Some(value) = &cfg.split_tracks_dir {
        map.insert("split_tracks_dir".into(), json!(value));
    }
    if let Some(value) = &cfg.collect_media_dir {
        map.insert("collect_media_dir".into(), json!(value));
    }
    if let Some(value) = &cfg.project_copy_path {
        map.insert("project_copy_path".into(), json!(value));
    }
    if let Some(value) = &cfg.expected_revision {
        map.insert("expected_revision".into(), json!(value));
    }
    if let Some(value) = &cfg.library_id {
        map.insert("library_id".into(), json!(value));
    }
    if let Some(value) = &cfg.phrase_ids {
        map.insert("phrase_ids".into(), json!(value));
    }
    if let Some(value) = cfg.overwrite {
        map.insert("overwrite".into(), json!(value));
    }
    Value::Object(map)
}

fn stage_for_job(job: &crate::batch::JobReport) -> &'static str {
    if let Some(step) = job.steps.iter().find(|step| !step.ok) {
        return match step.tool.as_str() {
            "hfs_edit" => "edit",
            "hfs_wait_ready" => "wait",
            "hfs_export_audio" => "export",
            _ => "prepare",
        };
    }
    match job.steps.last().map(|step| step.tool.as_str()) {
        Some("hfs_edit") => "edit",
        Some("hfs_wait_ready") => "wait",
        Some("hfs_export_audio") => "export",
        _ => "prepare",
    }
}

fn outcome_from_error(error: BatchError, stage: &str) -> ProcessOutcome {
    let mut details = if error.details.is_object() {
        error.details
    } else {
        json!({})
    };
    if details.get("stage").is_none() {
        details["stage"] = json!(stage);
    }
    ProcessOutcome {
        ok: false,
        code: Some(error.code),
        message: error.message,
        details,
        result: None,
        warnings: Vec::new(),
    }
}

fn output_warnings(output: &crate::batch::OutputRecord) -> Vec<Warning> {
    let clipped = output.clipped.unwrap_or(0);
    if clipped == 0 {
        return Vec::new();
    }
    let message = crate::cli_i18n::translate_template(
        crate::cli_i18n::active_locale(),
        "cli.warning.output_clipped",
        &[("clipped", &clipped.to_string())],
    );
    let warning = Warning::new("OUTPUT_CLIPPED", message).with_path(output.path.clone());
    vec![warning]
}

fn outcome_from_template_error(error: TemplateError) -> ProcessOutcome {
    ProcessOutcome {
        ok: false,
        code: Some(error.code.to_string()),
        message: error.message,
        details: error.details,
        result: None,
        warnings: Vec::new(),
    }
}

/// Execute (or preflight) one process recipe from a file or a built-in template.
pub fn run_process(
    input_path: &Path,
    output_path: &Path,
    source: ProcessSource,
    check: bool,
    base: &HeadlessConfig,
) -> ProcessOutcome {
    let input = absolute_path(input_path);
    let output = absolute_path(output_path);
    if same_file(&input, &output) {
        return failure(
            "INVALID_ARGUMENT",
            "output must differ from input",
            json!({
                "reason": "output_equals_input",
                "field": "/output",
                "stage": "prepare",
                "path": output.to_string_lossy(),
            }),
        );
    }

    let (mut recipe, template_result, source_display) = match source {
        ProcessSource::Recipe(recipe_path) => {
            let recipe_text = match read_recipe(&recipe_path) {
                Ok(text) => text,
                Err(error) => return outcome_from_error(error, "prepare"),
            };
            let recipe = match parse_recipe(&recipe_text) {
                Ok(recipe) => recipe,
                Err(error) => return outcome_from_error(error, "prepare"),
            };
            (recipe, None, recipe_path.to_string_lossy().to_string())
        }
        ProcessSource::Template { id, sets } => match render_template(&id, &sets) {
            Ok(rendered) => {
                let template = json!({
                    "id": rendered.definition.id,
                    "inputs": rendered.inputs,
                });
                (rendered.recipe, Some(template), format!("template:{id}"))
            }
            Err(error) => return outcome_from_template_error(error),
        },
    };

    let Some(info) = hifishifter_kernel::audio_utils::try_read_audio_header_only(&input) else {
        return failure(
            "MEDIA_MISSING",
            format!("audio file not found or unreadable: {}", input.display()),
            json!({
                "reason": "media_missing",
                "stage": "prepare",
                "path": input.to_string_lossy(),
            }),
        );
    };
    let output_cfg = recipe.output.clone().unwrap_or_default();
    let effective_overwrite = base.overwrite || output_cfg.overwrite.unwrap_or(false);
    if effective_overwrite {
        recipe.output.get_or_insert_with(Default::default).overwrite = Some(true);
    }
    if output.exists() && !effective_overwrite {
        return failure(
            "MCP_OVERWRITE_DENIED",
            format!(
                "output already exists; enable --overwrite or choose a new path: {}",
                output.display()
            ),
            json!({
                "path": output.to_string_lossy(),
                "reason": "target_exists",
                "overwrite": false,
                "stage": "prepare",
            }),
        );
    }

    let mut config = base.clone();
    let workspace = absolute_path(&config.workspace);
    config.workspace = workspace.clone();
    if let Some(parent) = input.parent() {
        config.allow_read.push(parent.to_path_buf());
    }
    if let Some(parent) = output.parent() {
        config.allow_write.push(parent.to_path_buf());
    }

    let input_stem = input
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("input")
        .to_string();
    let job_id = recipe
        .name
        .clone()
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| input_stem.clone());
    let mut vars = input_context(&input, &info, &job_id, &workspace);
    let resolved = match evaluate_var_specs(&recipe.vars, &mut vars, "/vars") {
        Ok(values) => values,
        Err(error) => {
            let mut details = variable_error_details(None, &error);
            details["job_index"] = json!(0);
            details["stage"] = json!("prepare");
            return failure("INVALID_ARGUMENT", &error.message, details);
        }
    };

    let manifest = compile_manifest(&recipe, &job_id, &input, &output, &info, &workspace);
    let manifest_text = serde_json::to_string(&manifest).unwrap_or_else(|_| "{}".to_string());
    let batch_input = BatchInput {
        text: manifest_text,
        display: source_display,
        dir: workspace,
    };
    let input_json = input_value(&input, &info);

    if check {
        let options = CheckOptions { jobs: 1, ..Default::default() };
        let (mut value, code) = check_batch(&batch_input, &config, &options);
        value["input"] = input_json;
        value["vars"] = json!(resolved);
        value["resolved_vars"] = json!(resolved);
        if let Some(template) = template_result.clone() {
            value["template"] = template;
        }
        if let Some(job) = value.get_mut("jobs").and_then(Value::as_array_mut).and_then(|jobs| jobs.first_mut()) {
            job["resolved_vars"] = json!(resolved);
        }
        return match code {
            None => ProcessOutcome {
                ok: true,
                code: None,
                message: String::new(),
                details: json!({}),
                result: Some(value),
                warnings: Vec::new(),
            },
            Some(code) => {
                let verdict = value["preflight"]["verdict"].as_str().unwrap_or("blocked");
                let message = if verdict == "incomplete" {
                    "process preflight incomplete: some steps could not be verified"
                } else {
                    "process recipe check failed"
                };
                ProcessOutcome {
                    ok: false,
                    code: Some(code.to_string()),
                    message: message.to_string(),
                    details: json!({
                        "check": true,
                        "preflight_verdict": verdict,
                        "stage": if verdict == "blocked" { "edit" } else { "prepare" },
                    }),
                    result: Some(value),
                    warnings: Vec::new(),
                }
            }
        };
    }

    let options = BatchOptions { jobs: 1, fail_fast: true, skip_blocked: false, report_path: None };
    match run_batch(&batch_input, &options, &config) {
        Err(error) => outcome_from_error(error, "prepare"),
        Ok((report, _exit)) => {
            let Some(job) = report.jobs.first() else {
                return failure("INTERNAL_ERROR", "process produced no job report", json!({ "stage": "prepare" }));
            };
            if !job.ok {
                let mut details = job.details.clone().unwrap_or_else(|| json!({}));
                if !details.is_object() {
                    details = json!({});
                }
                if details.get("stage").is_none() {
                    details["stage"] = json!(stage_for_job(job));
                }
                details["job_id"] = json!(job.id);
                return ProcessOutcome {
                    ok: false,
                    code: Some(job.code.clone().unwrap_or_else(|| "INTERNAL_ERROR".to_string())),
                    message: job.message.clone().unwrap_or_else(|| "process failed".to_string()),
                    details,
                    result: None,
                    warnings: Vec::new(),
                };
            }
            let operation_receipts: Vec<Value> = job
                .steps
                .iter()
                .flat_map(|step| step.operation_receipts.iter().cloned())
                .collect();
            let output_record = job.outputs.first().cloned();
            let output_json = output_record
                .as_ref()
                .map(|record| serde_json::to_value(record).unwrap_or(Value::Null))
                .unwrap_or(Value::Null);
            let mut result = json!({
                "input": input_json,
                "vars": resolved,
                "operation_receipts": operation_receipts,
                "output": output_json,
            });
            if let Some(template) = template_result {
                result["template"] = template;
            }
            if let Some(guard) = output_json.get("peak_guard").cloned() {
                result["peak_guard"] = guard;
            }
            let warnings = output_record.as_ref().map(output_warnings).unwrap_or_default();
            ProcessOutcome {
                ok: true,
                code: None,
                message: String::new(),
                details: json!({}),
                result: Some(result),
                warnings,
            }
        }
    }
}
