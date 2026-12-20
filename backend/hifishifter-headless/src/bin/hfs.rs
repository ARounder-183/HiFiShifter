//! \`hfs\` — the HiFiShifter headless command-line interface.

use clap::{Parser, Subcommand};
use hifishifter_headless::batch::{run_batch, BatchOptions};
use hifishifter_headless::config::HeadlessConfig;
use hifishifter_headless::describe::describe_value;
use hifishifter_headless::report;
use hifishifter_headless::session::HeadlessSession;
use hifishifter_headless::toolcall::editor_request_from_tool;
use hifishifter_mcp::{EditorRequest, QueryRequest};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(name = "hfs", version, about = "HiFiShifter Headless CLI")]
struct Cli {
    #[arg(long, global = true)] workspace: Option<PathBuf>,
    #[arg(long = "allow-read", global = true)] allow_read: Vec<PathBuf>,
    #[arg(long = "allow-write", global = true)] allow_write: Vec<PathBuf>,
    #[arg(long, global = true)] overwrite: bool,
    #[arg(long = "models-dir", global = true)] models_dir: Option<PathBuf>,
    #[arg(long, global = true)] isolated: bool,
    #[arg(long = "temp-dir", global = true)] temp_dir: Option<PathBuf>,
    #[arg(long = "cache-dir", global = true)] cache_dir: Option<PathBuf>,
    #[arg(long = "keep-temp", global = true)] keep_temp: bool,
    #[arg(long, global = true)] pretty: bool,
    #[arg(long = "timeout", global = true)] timeout: Option<u64>,
    #[command(subcommand)] command: Command,
}

#[derive(Subcommand)]
enum Command {
    Describe {
        #[arg(long)] tool: Option<String>,
        #[arg(long = "with-schemas")] with_schemas: bool,
        #[arg(long)] check: bool,
    },
    Validate {
        project: PathBuf,
        #[arg(long = "check-media")] check_media: bool,
        #[arg(long = "check-hashes")] check_hashes: bool,
        #[arg(long)] strict: bool,
        #[arg(long = "for-render")] for_render: bool,
    },
    Probe { path: PathBuf },
    Query {
        project: PathBuf,
        #[arg(long)] request: Option<String>,
        #[arg(long)] kind: Option<String>,
        #[arg(long = "track-id")] track_id: Option<String>,
        #[arg(long = "root-track-id")] root_track_id: Option<String>,
        #[arg(long = "clip-id")] clip_id: Option<String>,
        #[arg(long)] param: Option<String>,
        #[arg(long = "start-frame")] start_frame: Option<u32>,
        #[arg(long = "frame-count")] frame_count: Option<u32>,
        #[arg(long = "start-sec")] start_sec: Option<f64>,
        #[arg(long = "end-sec")] end_sec: Option<f64>,
        #[arg(long)] offset: Option<usize>,
        #[arg(long)] limit: Option<usize>,
        #[arg(long = "include-waveform")] include_waveform: bool,
        #[arg(long)] fields: Option<String>,
    },
    Edit {
        project: PathBuf,
        #[arg(long)] request: Option<String>,
        #[arg(long)] operations: Option<PathBuf>,
        #[arg(long)] save: bool,
        #[arg(long = "save-as")] save_as: Option<PathBuf>,
        #[arg(long = "dry-run")] dry_run: bool,
        #[arg(long = "expected-revision")] expected_revision: Option<String>,
        #[arg(long = "idempotency-key")] idempotency_key: Option<String>,
        #[arg(long)] label: Option<String>,
        #[arg(long)] prepare: Option<String>,
    },
    Render {
        project: PathBuf,
        #[arg(long)] request: Option<String>,
        #[arg(long)] output: Option<PathBuf>,
        #[arg(long)] tracks: Option<String>,
        #[arg(long = "track-id")] track_ids: Vec<String>,
        #[arg(long = "start-sec")] start_sec: Option<f64>,
        #[arg(long = "end-sec")] end_sec: Option<f64>,
        #[arg(long = "sample-rate")] sample_rate: Option<u32>,
        #[arg(long)] format: Option<String>,
        #[arg(long = "bit-depth")] bit_depth: Option<String>,
        #[arg(long)] overwrite: bool,
        #[arg(long)] manifest: Option<PathBuf>,
    },
    Preview {
        project: PathBuf,
        #[arg(long)] request: String,
    },
    Project {
        #[command(subcommand)]
        action: ProjectCommand,
    },
    Batch {
        manifest: PathBuf,
        #[arg(long, default_value_t = 1)] jobs: usize,
        #[arg(long = "fail-fast")] fail_fast: bool,
        #[arg(long)] report: Option<PathBuf>,
    },
    Verify {
        report: PathBuf,
        #[arg(long)] deep: bool,
    },
    Tool {
        #[command(subcommand)]
        action: ToolCommand,
    },
    Guide { topic: Option<String> },
    Mcp {
        #[arg(long)] stdio: bool,
        #[arg(long, num_args = 0..=1, default_missing_value = "127.0.0.1:0")] http: Option<String>,
        #[arg(long)] project: Option<PathBuf>,
        #[arg(long = "allow-edit")] allow_edit: bool,
        #[arg(long = "allow-overwrite")] allow_overwrite: bool,
    },
    Version,
}

#[derive(Subcommand)]
enum ProjectCommand {
    New {
        path: PathBuf,
        #[arg(long)] name: Option<String>,
        #[arg(long)] bpm: Option<f64>,
        #[arg(long = "project-sec")] project_sec: Option<f64>,
        #[arg(long = "base-scale")] base_scale: Option<String>,
        #[arg(long = "beats-per-bar")] beats_per_bar: Option<u32>,
    },
}

#[derive(Subcommand)]
enum ToolCommand {
    List,
    Schema { name: String },
    Call {
        name: String,
        #[arg(long)] project: Option<PathBuf>,
        #[arg(long)] request: Option<String>,
    },
}

fn main() {
    let cli = Cli::parse();
    let code = run(cli);
    std::process::exit(code);
}

fn base_config(cli: &Cli) -> HeadlessConfig {
    let mut config = HeadlessConfig::default();
    if let Some(workspace) = &cli.workspace {
        config.workspace = workspace.clone();
    }
    config.allow_read = cli.allow_read.clone();
    config.allow_write = cli.allow_write.clone();
    config.overwrite = cli.overwrite;
    config.models_dir = cli.models_dir.clone();
    config.isolated = cli.isolated;
    config.temp_dir = cli.temp_dir.clone();
    config.cache_dir = cli.cache_dir.clone();
    config.keep_temp = cli.keep_temp;
    config.timeout_secs = cli.timeout.unwrap_or(0);
    config.allow_edit = true;
    config
}

fn add_project_root(config: &mut HeadlessConfig, path: &Path) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            config.allow_read.push(parent.to_path_buf());
            config.allow_write.push(parent.to_path_buf());
        }
    }
}

fn add_output_root(config: &mut HeadlessConfig, path: &Path) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            config.allow_write.push(parent.to_path_buf());
        }
    }
}

fn emit(value: &Value, pretty: bool) -> i32 {
    if pretty {
        println!("{}", serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string()));
    } else {
        println!("{}", serde_json::to_string(value).unwrap_or_else(|_| value.to_string()));
    }
    0
}

fn print_error(command: &str, value: &Value, pretty: bool) -> i32 {
    let (code, message, details) = report::failure_parts(value);
    let envelope = report::err(command, &code, &message, details);
    emit(&envelope, pretty);
    report::exit_code_for(Some(&code))
}

fn project_brief(session: &HeadlessSession) -> Value {
    json!({
        "path": session.current_project_path().map(|p| p.to_string_lossy().to_string()),
        "revision": session.revision(),
    })
}

fn read_json_input(arg: &str) -> Result<Value, String> {
    if arg == "-" {
        let mut text = String::new();
        use std::io::Read;
        std::io::stdin().read_to_string(&mut text).map_err(|e| e.to_string())?;
        serde_json::from_str(&text).map_err(|e| e.to_string())
    } else if let Ok(text) = std::fs::read_to_string(arg) {
        serde_json::from_str(&text).map_err(|e| e.to_string())
    } else {
        serde_json::from_str(arg).map_err(|e| e.to_string())
    }
}

fn run(cli: Cli) -> i32 {
    let pretty = cli.pretty;
    let started = Instant::now();
    let mut config = base_config(&cli);
    // Resolve the model directory once per process (same shared-store rules as the App).
    let _ = hifishifter_headless::models::init(&config);
    match cli.command {
        Command::Version => {
            println!("hfs {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Command::Describe { tool, with_schemas, check } => {
            if let Some(tool) = tool {
                let schemas = hifishifter_mcp::server::export_contract_schemas();
                let schema = schemas["tools"].get(&tool).cloned().unwrap_or(Value::Null);
                if schema.is_null() {
                    return print_error("describe", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": format!("unknown tool '{tool}'")}), pretty);
                }
                return emit(&json!({"schema": "hfs-headless/1", "ok": true, "tool": tool, "input_schema": schema}), pretty);
            }
            let mut value = describe_value(with_schemas);
            if check {
                let workspace_writable = std::fs::create_dir_all(&config.workspace).is_ok();
                let models = hifishifter_headless::models::status_value();
                let models_ready = models.get("status").and_then(Value::as_str) == Some("ready");
                value["check"] = json!({
                    "ok": workspace_writable && models_ready,
                    "workspace": config.workspace.to_string_lossy(),
                    "workspace_writable": workspace_writable,
                    "models": models,
                });
            }
            emit(&value, pretty)
        }
        Command::Validate { project, check_media, check_hashes, strict, for_render } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            match session.open(&project, false) {
                Err(failure) => print_error("validate", &failure.value(), pretty),
                Ok(_) => {
                    let result = hifishifter_headless::validate::validate_session(
                        &session, check_media, check_hashes, strict, for_render,
                    );
                    let ok = result.get("ok").and_then(Value::as_bool).unwrap_or(false);
                    let mut envelope = report::ok("validate", Some(&project_brief(&session)), result, started.elapsed().as_millis() as u64);
                    envelope["ok"] = json!(ok);
                    if !ok {
                        envelope["code"] = json!("VALIDATION_FAILED");
                    }
                    emit(&envelope, pretty);
                    if ok { 0 } else { 3 }
                }
            }
        }
        Command::Probe { path } => {
            let value = if let Some(info) = hifishifter_kernel::audio_utils::try_read_audio_header_only(&path) {
                json!({"ok": true, "kind": "audio", "path": path.to_string_lossy(), "sample_rate": info.sample_rate, "channels": info.channels, "frames": info.total_frames, "duration_sec": info.duration_sec})
            } else if let Ok(bytes) = std::fs::read(&path) {
                match hifishifter_kernel::project::load_project_file(&bytes) {
                    Ok(pf) => json!({"ok": true, "kind": "project", "path": path.to_string_lossy(), "name": pf.name, "version": pf.version, "tracks": pf.timeline.tracks.len(), "clips": pf.timeline.clips.len()}),
                    Err(error) => json!({"ok": false, "code": "PROJECT_INVALID", "message": error}),
                }
            } else {
                json!({"ok": false, "code": "IO_ERROR", "message": format!("cannot read {}", path.display())})
            };
            if value["ok"] == json!(false) { print_error("probe", &value, pretty) } else { emit(&value, pretty) }
        }
        Command::Query { project, request, kind, track_id, root_track_id, clip_id, param, start_frame, frame_count, start_sec, end_sec, offset, limit, include_waveform, fields } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return print_error("query", &failure.value(), pretty);
            }
            let query: QueryRequest = if let Some(request) = request {
                match read_json_input(&request).and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string())) {
                    Ok(q) => q,
                    Err(error) => return print_error("query", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error}), pretty),
                }
            } else {
                let Some(kind) = kind else {
                    return print_error("query", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": "--kind or --request is required"}), pretty);
                };
                let mut object = serde_json::Map::new();
                object.insert("kind".into(), json!(kind));
                if let Some(v) = track_id { object.insert("track_id".into(), json!(v)); }
                if let Some(v) = root_track_id { object.insert("root_track_id".into(), json!(v)); }
                if let Some(v) = clip_id { object.insert("clip_id".into(), json!(v)); }
                if let Some(v) = param { object.insert("param".into(), json!(v)); }
                if let Some(v) = start_frame { object.insert("start_frame".into(), json!(v)); }
                if let Some(v) = frame_count { object.insert("frame_count".into(), json!(v)); }
                if let Some(v) = offset { object.insert("offset".into(), json!(v)); }
                if let Some(v) = limit { object.insert("limit".into(), json!(v)); }
                if include_waveform { object.insert("include_waveform".into(), json!(true)); }
                if let Some(v) = fields { object.insert("fields".into(), json!(v.split(',').map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>())); }
                if let Some(sec) = start_sec { object.insert("start_frame".into(), json!((sec / 0.005).round() as u32)); }
                if let (Some(start), Some(end)) = (start_sec, end_sec) {
                    object.insert("frame_count".into(), json!(((end - start) / 0.005).round() as u32));
                }
                match serde_json::from_value::<QueryRequest>(Value::Object(object)) {
                    Ok(q) => q,
                    Err(error) => return print_error("query", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error.to_string()}), pretty),
                }
            };
            let result = session.execute(EditorRequest::Query(query));
            if result["ok"] == json!(false) { return print_error("query", &result, pretty); }
            let envelope = report::ok("query", Some(&project_brief(&session)), result, started.elapsed().as_millis() as u64);
            emit(&envelope, pretty)
        }
        Command::Edit { project, request, operations, save, save_as, dry_run, expected_revision, idempotency_key, label, prepare: _ } => {
            add_project_root(&mut config, &project);
            if let Some(path) = &save_as { add_output_root(&mut config, path); }
            let allow_overwrite = config.overwrite;
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return print_error("edit", &failure.value(), pretty);
            }
            let edit: hifishifter_mcp::EditRequest = if let Some(request) = request {
                match read_json_input(&request).and_then(|v| serde_json::from_value::<hifishifter_mcp::EditRequest>(v).map_err(|e| e.to_string())) {
                    Ok(mut edit) => {
                        // Flags fill missing request fields; fields already present in
                        // the request win (documented in docs/headless-cli.md).
                        if edit.expected_revision.is_none() && edit.expected_scope.is_none() {
                            edit.expected_revision = expected_revision.clone();
                        }
                        if edit.idempotency_key.trim().is_empty() {
                            if let Some(key) = &idempotency_key { edit.idempotency_key = key.clone(); }
                        }
                        if edit.label.is_none() { edit.label = label.clone(); }
                        edit
                    }
                    Err(error) => return print_error("edit", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error}), pretty),
                }
            } else if let Some(operations) = operations {
                let ops: Vec<hifishifter_mcp::Operation> = match std::fs::read_to_string(&operations).map_err(|e| e.to_string()).and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string())) {
                    Ok(ops) => ops,
                    Err(error) => return print_error("edit", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error}), pretty),
                };
                hifishifter_mcp::EditRequest {
                    expected_revision,
                    expected_scope: None,
                    idempotency_key: idempotency_key.unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
                    label,
                    operations: ops,
                }
            } else {
                return print_error("edit", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": "--request or --operations is required"}), pretty);
            };
            if dry_run {
                let tl = session.document.timeline.lock().unwrap_or_else(|e| e.into_inner()).clone();
                match hifishifter_editor_service::draft::apply(tl, &edit.operations, true, &session) {
                    Ok((_candidate, created, normalization, operation)) => {
                        return emit(&json!({"schema": "hfs-headless/1", "ok": true, "command": "edit", "dry_run": true, "created": created, "normalization_receipts": normalization, "operation_receipts": operation}), pretty);
                    }
                    Err(failure) => return print_error("edit", &failure.value(), pretty),
                }
            }
            let result = session.execute(EditorRequest::Edit(edit));
            if result["ok"] == json!(false) { return print_error("edit", &result, pretty); }
            let mut envelope = report::ok("edit", Some(&project_brief(&session)), result, started.elapsed().as_millis() as u64);
            if save {
                match session.save() {
                    Ok(saved) => envelope["result"]["saved"] = saved,
                    Err(failure) => return print_error("edit", &failure.value(), pretty),
                }
            }
            if let Some(path) = save_as {
                match session.save_as(&path, allow_overwrite) {
                    Ok(saved) => envelope["result"]["saved"] = saved,
                    Err(failure) => return print_error("edit", &failure.value(), pretty),
                }
            }
            emit(&envelope, pretty)
        }
        Command::Render { project, request, output, tracks, track_ids, start_sec, end_sec, sample_rate, format, bit_depth, overwrite, manifest } => {
            add_project_root(&mut config, &project);
            if let Some(path) = &output { add_output_root(&mut config, path); }
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return print_error("render", &failure.value(), pretty);
            }
            let export: hifishifter_mcp::ExportAudioRequest = if let Some(request) = request {
                match read_json_input(&request).and_then(|v| serde_json::from_value(v).map_err(|e| e.to_string())) {
                    Ok(export) => export,
                    Err(error) => return print_error("render", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error}), pretty),
                }
            } else {
                let Some(output) = output.clone() else {
                    return print_error("render", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": "--output or --request is required"}), pretty);
                };
                let mut track_list: Vec<String> = track_ids.clone();
                if let Some(tracks) = &tracks {
                    if tracks == "all" {
                        let tl = session.document.timeline.lock().unwrap_or_else(|e| e.into_inner());
                        for track in tl.tracks.iter().filter(|t| t.parent_id.is_none()) {
                            let has_clip = tl.clips.iter().any(|clip| {
                                tl.resolve_root_track_id(&clip.track_id).as_deref() == Some(track.id.as_str())
                            });
                            if has_clip { track_list.push(track.id.clone()); }
                        }
                    } else {
                        track_list.extend(tracks.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned));
                    }
                }
                if track_list.is_empty() {
                    return print_error("render", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": "--tracks all or --track-id is required"}), pretty);
                }
                let start = start_sec.unwrap_or(0.0);
                let end = end_sec.unwrap_or_else(|| {
                    let tl = session.document.timeline.lock().unwrap_or_else(|e| e.into_inner());
                    hifishifter_kernel::validation::latest_clip_end_sec(&tl).max(tl.project_sec)
                });
                let mut quality = serde_json::Map::new();
                if let Some(depth) = &bit_depth { quality.insert("bit_depth".into(), json!(depth)); }
                let mut object = serde_json::Map::new();
                object.insert("output_path".into(), json!(output.to_string_lossy()));
                object.insert("start_sec".into(), json!(start));
                object.insert("end_sec".into(), json!(end));
                object.insert("track_ids".into(), json!(track_list));
                if let Some(sr) = sample_rate { object.insert("sample_rate".into(), json!(sr)); }
                if let Some(format) = format { object.insert("format".into(), json!(format)); }
                if overwrite { object.insert("overwrite".into(), json!(true)); }
                if !quality.is_empty() { object.insert("quality".into(), Value::Object(quality)); }
                match serde_json::from_value::<hifishifter_mcp::ExportAudioRequest>(Value::Object(object)) {
                    Ok(export) => export,
                    Err(error) => return print_error("render", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error.to_string()}), pretty),
                }
            };
            let result = session.execute(EditorRequest::ExportAudio(export));
            if result["ok"] == json!(false) { return print_error("render", &result, pretty); }
            let mut envelope = report::ok("render", Some(&project_brief(&session)), result.clone(), started.elapsed().as_millis() as u64);
            if let Some(path) = manifest {
                let _ = std::fs::write(&path, serde_json::to_vec_pretty(&result).unwrap_or_default());
                envelope["manifest"] = json!(path.to_string_lossy());
            }
            emit(&envelope, pretty)
        }
        Command::Preview { project, request } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return print_error("preview", &failure.value(), pretty);
            }
            let value = match read_json_input(&request) {
                Ok(value) => value,
                Err(error) => return print_error("preview", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error}), pretty),
            };
            let req: hifishifter_mcp::RenderPreviewRequest = match serde_json::from_value(value) {
                Ok(req) => req,
                Err(error) => return print_error("preview", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error.to_string()}), pretty),
            };
            let result = session.execute(EditorRequest::RenderPreview(req));
            if result["ok"] == json!(false) { return print_error("preview", &result, pretty); }
            emit(&report::ok("preview", Some(&project_brief(&session)), result, started.elapsed().as_millis() as u64), pretty)
        }
        Command::Project { action } => match action {
            ProjectCommand::New { path, name, bpm, project_sec, base_scale, beats_per_bar } => {
                add_output_root(&mut config, &path);
                let session = HeadlessSession::new(config);
                let name = name.or_else(|| path.file_stem().and_then(|s| s.to_str()).map(str::to_owned));
                match session.new_project_with(&path, name.as_deref(), bpm, project_sec, base_scale.as_deref(), beats_per_bar) {
                    Ok(value) => emit(&report::ok("project new", None, value, started.elapsed().as_millis() as u64), pretty),
                    Err(failure) => print_error("project new", &failure.value(), pretty),
                }
            }
        },
        Command::Batch { manifest, jobs, fail_fast, report: report_path } => {
            let opts = BatchOptions { jobs, fail_fast, keep_temp: config.keep_temp, report_path: report_path.clone() };
            let (report_value, exit) = run_batch(&manifest, &opts, &config);
            if let Some(path) = report_path {
                let _ = std::fs::write(&path, serde_json::to_vec_pretty(&report_value).unwrap_or_default());
            }
            emit(&report_value, pretty);
            exit
        }
        Command::Verify { report: report_path, deep } => verify_report(&report_path, deep, pretty),
        Command::Tool { action } => match action {
            ToolCommand::List => {
                let value = describe_value(false);
                emit(&value["tools"], pretty)
            }
            ToolCommand::Schema { name } => {
                let schemas = hifishifter_mcp::server::export_contract_schemas();
                let schema = schemas["tools"].get(&name).cloned().unwrap_or(Value::Null);
                if schema.is_null() {
                    return print_error("tool schema", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": format!("unknown tool '{name}'")}), pretty);
                }
                emit(&schema, pretty)
            }
            ToolCommand::Call { name, project, request } => {
                if let Some(project) = &project { add_project_root(&mut config, project); }
                let session = HeadlessSession::new(config);
                if let Some(project) = &project {
                    if let Err(failure) = session.open(project, false) {
                        return print_error("tool call", &failure.value(), pretty);
                    }
                }
                let args = match request {
                    Some(request) => match read_json_input(&request) {
                        Ok(value) => value,
                        Err(error) => return print_error("tool call", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error}), pretty),
                    },
                    None => json!({}),
                };
                let request = match editor_request_from_tool(&name, args) {
                    Ok(request) => request,
                    Err(error) => return print_error("tool call", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error}), pretty),
                };
                let result = session.execute(request);
                if result["ok"] == json!(false) { return print_error("tool call", &result, pretty); }
                emit(&report::ok("tool call", None, result, started.elapsed().as_millis() as u64), pretty)
            }
        },
        Command::Guide { topic } => match topic {
            Some(topic) => match hifishifter_mcp::guide::guide_document(&topic) {
                Some(doc) => { println!("{}", doc.markdown); 0 }
                None => print_error("guide", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": format!("unknown guide topic '{topic}'")}), pretty),
            },
            None => {
                for topic in hifishifter_mcp::guide::guide_topics() { println!("{topic}"); }
                0
            }
        },
        Command::Mcp { stdio, http, project, allow_edit, allow_overwrite } => {
            if !stdio && http.is_none() {
                return print_error("mcp", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": "hfs mcp requires --stdio or --http"}), pretty);
            }
            config.allow_edit = allow_edit;
            config.overwrite = allow_overwrite;
            if let Some(project) = &project { add_project_root(&mut config, project); }
            let session = std::sync::Arc::new(HeadlessSession::new(config));
            if let Some(project) = &project {
                if let Err(failure) = session.open(project, false) {
                    return print_error("mcp", &failure.value(), pretty);
                }
            }
            let backend = std::sync::Arc::new(hifishifter_headless::backend::HeadlessBackend::new(session));
            let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
                Ok(runtime) => runtime,
                Err(error) => return print_error("mcp", &json!({"ok": false, "code": "INTERNAL_ERROR", "message": error.to_string()}), pretty),
            };
            let cancel = tokio_util::sync::CancellationToken::new();
            if stdio {
                return match runtime.block_on(hifishifter_mcp::server::serve_stdio(backend, cancel)) {
                    Ok(()) => 0,
                    Err(error) => print_error("mcp", &json!({"ok": false, "code": "INTERNAL_ERROR", "message": error.to_string()}), pretty),
                };
            }
            let addr = http.unwrap_or_else(|| "127.0.0.1:0".to_string());
            let port = addr.rsplit(':').next().and_then(|p| p.parse::<u16>().ok());
            match hifishifter_mcp::server::bind_local(port.unwrap_or(0)) {
                Ok((listener, bound)) => {
                    eprintln!("hfs mcp listening on http://{bound}/mcp");
                    match runtime.block_on(hifishifter_mcp::server::serve(listener, backend, hifishifter_mcp::server::ServerAuth::disabled(), cancel)) {
                        Ok(()) => 0,
                        Err(error) => print_error("mcp", &json!({"ok": false, "code": "INTERNAL_ERROR", "message": error}), pretty),
                    }
                }
                Err(error) => print_error("mcp", &json!({"ok": false, "code": "INTERNAL_ERROR", "message": error.to_string()}), pretty),
            }
        }
    }
}

fn verify_report(report_path: &Path, deep: bool, pretty: bool) -> i32 {
    let text = match std::fs::read_to_string(report_path) {
        Ok(text) => text,
        Err(error) => return print_error("verify", &json!({"ok": false, "code": "IO_ERROR", "message": error.to_string()}), pretty),
    };
    let value: Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(error) => return print_error("verify", &json!({"ok": false, "code": "INVALID_ARGUMENT", "message": error.to_string()}), pretty),
    };
    let mut checked = 0usize;
    let mut failures: Vec<Value> = Vec::new();
    if let Some(jobs) = value.get("jobs").and_then(Value::as_array) {
        for job in jobs {
            if let Some(outputs) = job.get("outputs").and_then(Value::as_array) {
                for output in outputs {
                    let path = output.get("path").and_then(Value::as_str).unwrap_or("");
                    checked += 1;
                    match std::fs::read(path) {
                        Ok(bytes) => {
                            if let Some(expected) = output.get("sha256").and_then(Value::as_str) {
                                let actual = hifishifter_editor_service::path_safety::sha256_bytes(&bytes);
                                if actual != expected {
                                    failures.push(json!({"path": path, "reason": "sha256_mismatch", "expected": expected, "actual": actual}));
                                }
                            }
                            if let Some(expected) = output.get("bytes").and_then(Value::as_u64) {
                                if bytes.len() as u64 != expected {
                                    failures.push(json!({"path": path, "reason": "bytes_mismatch", "expected": expected, "actual": bytes.len()}));
                                }
                            }
                            if deep {
                                match hound::WavReader::open(path) {
                                    Ok(reader) => {
                                        let spec = reader.spec();
                                        if let Some(expected) = output.get("sample_rate").and_then(Value::as_u64) {
                                            if spec.sample_rate as u64 != expected { failures.push(json!({"path": path, "reason": "sample_rate_mismatch"})); }
                                        }
                                        if let Some(expected) = output.get("channels").and_then(Value::as_u64) {
                                            if spec.channels as u64 != expected { failures.push(json!({"path": path, "reason": "channels_mismatch"})); }
                                        }
                                    }
                                    Err(error) => failures.push(json!({"path": path, "reason": "wav_header_unreadable", "message": error.to_string()})),
                                }
                            }
                        }
                        Err(error) => failures.push(json!({"path": path, "reason": "missing", "message": error.to_string()})),
                    }
                }
            }
        }
    }
    let ok = failures.is_empty();
    let value = json!({"schema": "hfs-headless/1", "ok": ok, "command": "verify", "checked": checked, "failures": failures});
    emit(&value, pretty);
    if ok { 0 } else { 3 }
}
