//! `hifs describe`: machine-readable capability manifest.
//!
//! The operation / query-kind / curve-transform lists are derived from the
//! exported contract schemas instead of being hand-copied, so adding a
//! contract variant can never leave `hifs describe` silently behind.

use hifishifter_mcp::{AgentContract, InspectHint, Remedy};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::path::PathBuf;

pub const PROTOCOL_VERSION: u32 = 1;

/// Environment facts that only the CLI knows (paths, settings source).
#[derive(Debug, Clone)]
pub struct DescribeEnv {
    pub workspace: String,
    pub models_dir: Option<String>,
    pub config_dir: Option<String>,
    pub settings_source: String,
    pub settings_digest: String,
    pub settings_applied: bool,
}

impl Default for DescribeEnv {
    fn default() -> Self {
        Self {
            workspace: String::new(),
            models_dir: None,
            config_dir: None,
            settings_source: "user".to_string(),
            settings_digest: String::new(),
            settings_applied: false,
        }
    }
}

impl DescribeEnv {
    pub fn from_config(config: &crate::config::HeadlessConfig) -> Self {
        fn absolute(path: &std::path::Path) -> String {
            let path = if path.is_absolute() {
                path.to_path_buf()
            } else {
                std::env::current_dir()
                    .unwrap_or_else(|_| PathBuf::from("."))
                    .join(path)
            };
            path.to_string_lossy().to_string()
        }
        let models_dir = crate::models::current()
            .and_then(|resolution| resolution.dir)
            .or_else(|| config.models_dir.as_ref().map(|p| absolute(p)));
        Self {
            workspace: absolute(&config.workspace),
            models_dir,
            config_dir: hifishifter_kernel::app_paths::config_dir()
                .map(|dir| dir.to_string_lossy().to_string()),
            settings_source: if config.isolated {
                "isolated".to_string()
            } else {
                "user".to_string()
            },
            settings_digest: crate::session::HeadlessSession::settings_digest(),
            settings_applied: true,
        }
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn consts_from_one_of(schemas: &Value, tool: &str, def: &str, field: &str) -> Vec<String> {
    let defs = &schemas["tools"][tool]["$defs"][def];
    defs.get("oneOf")
        .and_then(Value::as_array)
        .map(|branches| {
            branches
                .iter()
                .filter_map(|branch| {
                    branch
                        .get("properties")
                        .and_then(|properties| properties.get(field))
                        .and_then(|value| value.get("const"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Every `hfs_edit` operation kind, in contract declaration order.
pub fn operations_from(schemas: &Value) -> Vec<String> {
    consts_from_one_of(schemas, "hfs_edit", "Operation", "kind")
}

/// Every `hfs_query` kind, in contract declaration order.
pub fn query_kinds_from(schemas: &Value) -> Vec<String> {
    let defs = &schemas["tools"]["hfs_query"]["$defs"]["QueryKind"];
    let mut out = Vec::new();
    if let Some(branches) = defs.get("oneOf").and_then(Value::as_array) {
        for branch in branches {
            if let Some(values) = branch.get("enum").and_then(Value::as_array) {
                out.extend(values.iter().filter_map(Value::as_str).map(str::to_owned));
            } else if let Some(value) = branch.get("const").and_then(Value::as_str) {
                out.push(value.to_string());
            }
        }
    }
    out
}

/// Every `CurveTransform` mode, in contract declaration order.
pub fn curve_transforms_from(schemas: &Value) -> Vec<String> {
    consts_from_one_of(schemas, "hfs_edit", "CurveTransform", "mode")
}

pub fn operations() -> Vec<String> {
    operations_from(&hifishifter_mcp::server::export_contract_schemas())
}

pub fn query_kinds() -> Vec<String> {
    query_kinds_from(&hifishifter_mcp::server::export_contract_schemas())
}

pub fn curve_transforms() -> Vec<String> {
    curve_transforms_from(&hifishifter_mcp::server::export_contract_schemas())
}

/// Collect every `#/$defs/<name>` reference reachable from one schema value.
fn collect_def_refs(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            if let Some(name) = map
                .get("$ref")
                .and_then(Value::as_str)
                .and_then(|reference| reference.strip_prefix("#/$defs/"))
            {
                out.push(name.to_string());
            }
            for item in map.values() {
                collect_def_refs(item, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| collect_def_refs(item, out)),
        _ => {}
    }
}

/// The `$defs` closure reachable from `schema`: every definition whose name is
/// referenced directly or transitively, in stable name order. This is what
/// makes an operation detail self-contained: every `$ref` resolves inside the
/// same object without `--with-schemas`.
fn reachable_defs(schema: &Value, defs: &Value) -> Map<String, Value> {
    let mut pending = Vec::new();
    collect_def_refs(schema, &mut pending);
    let mut seen = BTreeSet::new();
    while let Some(name) = pending.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        if let Some(definition) = defs.get(&name) {
            collect_def_refs(definition, &mut pending);
        }
    }
    let mut out = Map::new();
    for name in seen {
        if let Some(definition) = defs.get(&name) {
            out.insert(name, definition.clone());
        }
    }
    out
}

/// One `hfs_edit` operation branch plus its required fields and a skeleton example.
pub fn operation_detail(name: &str) -> Result<Value, String> {
    let schemas = hifishifter_mcp::server::export_contract_schemas();
    let defs = &schemas["tools"]["hfs_edit"]["$defs"];
    let branches = defs["Operation"]["oneOf"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let branch = branches
        .iter()
        .find(|branch| {
            branch
                .get("properties")
                .and_then(|p| p.get("kind"))
                .and_then(|k| k.get("const"))
                .and_then(Value::as_str)
                == Some(name)
        })
        .cloned()
        .ok_or_else(|| format!("unknown operation '{name}'"))?;
    let required: Vec<String> = branch
        .get("required")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let fields: Vec<String> = branch
        .get("properties")
        .and_then(Value::as_object)
        .map(|map| map.keys().cloned().collect())
        .unwrap_or_default();
    let example = schema_example(&branch, defs, 0);
    let mut schema = branch;
    let closure = reachable_defs(&schema, defs);
    if !closure.is_empty() {
        schema["$defs"] = Value::Object(closure);
    }
    let mut detail = json!({
        "name": name,
        "required": required,
        "fields": fields,
        "schema": schema,
        "example": example,
        "inspect": inspect_hints_for(name),
    });
    if matches!(
        name,
        "write_curve" | "restore_curve" | "transform_curve" | "set_param_blocks"
    ) {
        detail["frame_period_ms"] =
            json!(hifishifter_kernel::editor::param_authority::DEFAULT_FRAME_PERIOD_MS);
    }
    if let Some(notes) = field_notes_for(name) {
        detail["field_notes"] = notes;
    }
    Ok(detail)
}

/// Unit notes for operation fields whose number has no self-evident unit.
/// They mirror the schema descriptions so the two can never disagree.
fn field_notes_for(operation: &str) -> Option<Value> {
    match operation {
        "transform_curve" => Some(json!({
            "transform.rate_hz": "Vibrato frequency in Hz (0.1..30).",
            "transform.depth": "Vibrato modulation depth in the parameter's native unit: for pitch, MIDI semitones (1.0 = 100 cents), range 0..12; other parameters 0..2400.",
            "transform.phase_deg": "Vibrato initial phase in degrees.",
            "transform.attack_sec": "Vibrato attack fade-in seconds; omitted means no envelope.",
            "transform.release_sec": "Vibrato release fade-out seconds; omitted means no envelope.",
            "include_unvoiced": "For pitch: write every frame in the range, including unvoiced frames. Default false (only voiced frames are written).",
        })),
        "create_track" => Some(json!({
            "compose_enabled": "Initial compose switch for the new track. Default false; set true to allow parameter edits without a separate patch_track.",
            "muted": "Initial mute state. Default false.",
            "solo": "Initial solo state. Default false.",
            "volume": "Initial track volume gain (0..=GAIN_MAX). Default 1.0.",
            "color": "Initial track colour (hex string). Default is the next palette colour.",
        })),
        "write_curve" => Some(json!({
            "track_id": "Root track id that owns the parameter curve.",
            "param": "Parameter id from hfs_get_edit_capabilities. Pitch values are MIDI semitones (1.0 = 100 cents).",
            "start_frame": "0-based frame index. One frame = frame_period_ms (5 ms); frame i covers [i, i+1) x 5 ms.",
            "values": "One value per frame. values.len() frames are written starting at start_frame. Frames outside this range are unchanged. Non-empty, at most 200000 frames.",
        })),
        _ => None,
    }
}

/// Read-only navigation hints for one operation detail. These deliberately
/// point at runtime queries instead of duplicating their precondition logic.
pub fn inspect_hints_for(operation: &str) -> Vec<InspectHint> {
    let mut hints = Vec::new();
    let capabilities = |when: &str| InspectHint {
        tool: "hfs_get_edit_capabilities".to_string(),
        cli: "hifs capabilities <PROJECT>".to_string(),
        when: when.to_string(),
    };
    let parameter_operation = matches!(
        operation,
        "write_curve" | "restore_curve" | "set_static" | "transform_curve" | "set_param_blocks"
    );
    if parameter_operation {
        hints.push(capabilities(
            "Check parameters[].writable, disabled_reason and remedies before writing a parameter.",
        ));
        let kind = match operation {
            "set_static" => "static",
            "set_param_blocks" => "param_blocks",
            _ => "curve",
        };
        let cli = if kind == "param_blocks" {
            format!("hifs query <PROJECT> --kind {kind} --track-id <TRACK_ID>")
        } else {
            format!("hifs query <PROJECT> --kind {kind} --track-id <TRACK_ID> --param <PARAM>")
        };
        hints.push(InspectHint {
            tool: "hfs_query".to_string(),
            cli,
            when: format!("Read current state before writing. Field reference: hifs describe --query-kind {kind}."),
        });
    } else if matches!(
        operation,
        "create_track" | "patch_track" | "move_track" | "duplicate_track" | "remove_track"
    ) {
        hints.push(capabilities(
            "Read track properties, parameter writability and effective algorithms before changing tracks.",
        ));
        hints.push(InspectHint {
            tool: "hfs_query".to_string(),
            cli: "hifs query <PROJECT> --kind tracks".to_string(),
            when: "Read current track IDs, hierarchy, compose_enabled and algorithm before changing tracks.".to_string(),
        });
    } else if matches!(
        operation,
        "create_midi_clip"
            | "edit_midi_take"
            | "set_midi_pitch_source"
            | "quantize_midi_take"
            | "transpose_midi_take"
            | "legato_midi_take"
            | "import_midi_take"
            | "replace_midi_take"
            | "set_midi_preview"
            | "attach_midi_pitch_source"
            | "bake_midi_pitch_source"
            | "split_midi_clip_tracks"
    ) {
        hints.push(InspectHint {
            tool: "hfs_query".to_string(),
            cli: "hifs query <PROJECT> --kind midi_take --clip-id <CLIP_ID>".to_string(),
            when: "Read the MIDI take metadata and content_hash; use midi_notes or midi_expression for paged content.".to_string(),
        });
    } else if matches!(
        operation,
        "import_clip"
            | "import_candidate_takes"
            | "patch_clip"
            | "move_clip"
            | "split_clip"
            | "remove_clip"
            | "set_active_take"
            | "rename_take"
            | "duplicate_take"
            | "remove_take"
            | "pack_takes"
            | "explode_takes"
            | "duplicate_clips"
            | "group_clips"
            | "glue_clips"
            | "close_track_gaps"
            | "replace_clip_source"
            | "set_clip_take_reversed"
            | "set_clip_take_channel_mode"
            | "remove_clip_silence"
            | "scan_fake_stereo"
    ) {
        hints.push(InspectHint {
            tool: "hfs_query".to_string(),
            cli: "hifs query <PROJECT> --kind clips".to_string(),
            when: "Read current clip IDs, track ownership, source windows and take state before changing clips or takes.".to_string(),
        });
    } else if matches!(operation, "set_tempo" | "set_project_length") {
        hints.push(InspectHint {
            tool: "hfs_query".to_string(),
            cli: "hifs query <PROJECT> --kind timeline".to_string(),
            when: "Read the current timeline revision, tempo map and project length before changing project-level state.".to_string(),
        });
    } else if matches!(operation, "apply_syllable_plan" | "apply_arrangement_plan") {
        hints.push(capabilities(
            "Read plan_contracts and query_contracts before applying a planned unit.",
        ));
    } else {
        hints.push(capabilities(
            "Read the shared capability contract before choosing this operation.",
        ));
    }
    hints.push(InspectHint {
        tool: "hfs_edit".to_string(),
        cli: "hifs edit <PROJECT> --operations <FILE> --dry-run".to_string(),
        when: "Before submitting: dry-run the complete operations batch; verdict=passed is the precondition oracle.".to_string(),
    });
    hints
}

/// Actionable details for an operation-name lookup that failed. A shared MCP
/// tool name is a common namespace mistake; point it at the tool schema path.
pub fn operation_error_details(name: &str) -> Value {
    let schemas = hifishifter_mcp::server::export_contract_schemas();
    if schemas["tools"].get(name).is_some() {
        let next_action = crate::cli_i18n::translate_template(
            crate::cli_i18n::active_locale(),
            "cli.hint.operation_name_is_tool",
            &[("name", name)],
        );
        json!({
            "operation": name,
            "reason": "operation_name_is_tool",
            "known_tool": name,
            "next_action": next_action,
            "describe_tool_command": format!("hifs describe --tool {name}"),
            "tool_schema_command": format!("hifs tool schema {name}"),
            "remedies": [Remedy::fix_argument(
                "describe.operation.use-tool-schema",
                format!("Use hifs describe --tool {name} or hifs tool schema {name} instead of --operation."),
                "--operation",
                None,
            )],
        })
    } else {
        let next_action = crate::cli_i18n::translate_template(
            crate::cli_i18n::active_locale(),
            "cli.hint.unknown_operation",
            &[("name", name)],
        );
        json!({
            "operation": name,
            "reason": "unknown_operation",
            "next_action": next_action,
            "remedies": [Remedy::fix_argument(
                "describe.operation.choose-kind",
                "Run hifs describe and use one of its operation kinds with --operation.",
                "--operation",
                None,
            )],
        })
    }
}

pub fn query_kind_error_details(kind: &str) -> Value {
    let next_action = crate::cli_i18n::translate_template(
        crate::cli_i18n::active_locale(),
        "cli.hint.unknown_query_kind",
        &[("name", kind)],
    );
    json!({
        "query_kind": kind,
        "reason": "unknown_query_kind",
        "next_action": next_action,
        "remedies": [Remedy::fix_argument(
            "describe.query-kind.choose-kind",
            "Run hifs describe and use one of its query kinds with --query-kind.",
            "--query-kind",
            None,
        )],
    })
}

/// One `hfs_query` kind's contract entry (from hfs_get_edit_capabilities'
/// shared `query_contracts` data) with its example.
pub fn query_kind_detail(kind: &str) -> Result<Value, String> {
    let kinds = query_kinds();
    if !kinds.iter().any(|known| known == kind) {
        return Err(format!("unknown query kind '{kind}'"));
    }
    let contracts = hifishifter_editor_service::editor::query_contracts_documentation();
    let mut detail = contracts
        .get(kind)
        .cloned()
        .unwrap_or_else(|| json!({ "example": { "kind": kind } }));
    if let Some(object) = detail.as_object_mut() {
        object.insert("kind".into(), json!(kind));
    }
    Ok(detail)
}

/// Fill required fields of a schema branch with type-appropriate placeholders.
fn schema_example(schema: &Value, defs: &Value, depth: usize) -> Value {
    if depth > 8 {
        return Value::Null;
    }
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        if let Some(name) = reference.strip_prefix("#/$defs/") {
            if let Some(target) = defs.get(name) {
                return schema_example(target, defs, depth + 1);
            }
        }
        return Value::Null;
    }
    if let Some(value) = schema.get("const") {
        return value.clone();
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        return values.first().cloned().unwrap_or(Value::Null);
    }
    if let Some(branches) = schema
        .get("oneOf")
        .or_else(|| schema.get("anyOf"))
        .and_then(Value::as_array)
    {
        if let Some(first) = branches.first() {
            return schema_example(first, defs, depth + 1);
        }
    }
    let kind = match schema.get("type") {
        Some(Value::String(text)) => text.as_str(),
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .find(|item| *item != "null")
            .unwrap_or("null"),
        _ => "null",
    };
    match kind {
        "object" => {
            let mut out = serde_json::Map::new();
            let required: Vec<&str> = schema
                .get("required")
                .and_then(Value::as_array)
                .map(|items| items.iter().filter_map(Value::as_str).collect())
                .unwrap_or_default();
            if let Some(properties) = schema.get("properties").and_then(Value::as_object) {
                for key in required {
                    if let Some(property) = properties.get(key) {
                        out.insert(key.to_string(), schema_example(property, defs, depth + 1));
                    }
                }
            }
            Value::Object(out)
        }
        "array" => json!([]),
        "integer" => json!(0),
        "number" => json!(0.0),
        "boolean" => json!(false),
        "string" => json!("<string>"),
        _ => Value::Null,
    }
}

/// Summary/usage rows for the machine-readable command list.
pub fn command_details() -> Vec<Value> {
    let locale = crate::cli_i18n::active_locale();
    let rows: Vec<(&str, String, &str)> = vec![
        ("describe", crate::cli_i18n::t(locale, "cli.describe.summary.describe"), "hifs describe [--tool NAME | --operation NAME | --query-kind KIND] [--with-schemas] [--check]"),
        ("capabilities", crate::cli_i18n::t(locale, "cli.describe.summary.capabilities"), "hifs capabilities <PROJECT> [--track <id>] [--summary]"),
        ("validate", crate::cli_i18n::t(locale, "cli.describe.summary.validate"), "hifs validate <PROJECT> [--check-media] [--check-hashes] [--strict] [--for-render]"),
        ("probe", crate::cli_i18n::t(locale, "cli.describe.summary.probe"), "hifs probe <PATH>"),
        ("query", crate::cli_i18n::t(locale, "cli.describe.summary.query"), "hifs query <PROJECT> --kind KIND [options] | --request FILE"),
        ("wait-ready", crate::cli_i18n::t(locale, "cli.describe.summary.wait_ready"), "hifs wait-ready <PROJECT> --target TARGET [--track-id ID]... [--clip-id ID]... [--root-track-id ID] [--timeout-ms MS]"),
        ("edit", crate::cli_i18n::t(locale, "cli.describe.summary.edit"), "hifs edit <PROJECT> --operations FILE | --request FILE [--save | --save-as PATH] [--dry-run]"),
        ("render", crate::cli_i18n::t(locale, "cli.describe.summary.render"), "hifs render <PROJECT> --tracks all --output out.wav [--start-sec S --end-sec E]"),
        ("preview", crate::cli_i18n::t(locale, "cli.describe.summary.preview"), "hifs preview <PROJECT> --request FILE"),
        ("project new", crate::cli_i18n::t(locale, "cli.describe.summary.project_new"), "hifs project new <PATH> [--name NAME] [--bpm BPM] [--project-sec SEC]"),
        ("batch", crate::cli_i18n::t(locale, "cli.describe.summary.batch"), "hifs batch <MANIFEST> [--jobs N] [--fail-fast] [--skip-blocked] [--report FILE] [--check] [--summary] [--max-errors N]"),
        ("flow list", crate::cli_i18n::t(locale, "cli.describe.summary.flow_list"), "hifs flow list"),
        ("flow show", crate::cli_i18n::t(locale, "cli.describe.summary.flow_show"), "hifs flow show <FLOW> [--set NAME=VALUE]... [--definition | --compiled]"),
        ("flow new", crate::cli_i18n::t(locale, "cli.describe.summary.flow_new"), "hifs flow new [PATH] [--from FLOW] [--set NAME=VALUE]..."),
        ("flow run", crate::cli_i18n::t(locale, "cli.describe.summary.flow_run"), "hifs flow run [FLOW] --input FILE... [--input-dir DIR [--recursive]] (--output FILE | --output-dir DIR [--name PATTERN]) [--step STEP]... [--set NAME=VALUE]... [--jobs N] [--check] [--quiet]"),
        ("verify", crate::cli_i18n::t(locale, "cli.describe.summary.verify"), "hifs verify <REPORT|OUTPUTS_MANIFEST> [--deep]"),
        ("tool list", crate::cli_i18n::t(locale, "cli.describe.summary.tool_list"), "hifs tool list"),
        ("tool schema", crate::cli_i18n::t(locale, "cli.describe.summary.tool_schema"), "hifs tool schema <NAME>"),
        ("tool call", crate::cli_i18n::t(locale, "cli.describe.summary.tool_call"), "hifs tool call <NAME> [--project PATH] [--request FILE]"),
        ("guide", crate::cli_i18n::t(locale, "cli.describe.summary.guide"), "hifs guide [TOPIC]"),
        ("mcp", crate::cli_i18n::t(locale, "cli.describe.summary.mcp"), "hifs mcp --stdio [--project PATH] [--allow-edit] [--allow-overwrite]"),
        ("version", crate::cli_i18n::t(locale, "cli.describe.summary.version"), "hifs version"),
    ];
    rows.iter()
        .map(|(name, summary, usage)| {
            json!({
                "name": name,
                "summary": summary.to_string(),
                "usage": usage,
            })
        })
        .collect()
}

/// One row per contract error code: exit class, retryability and a short hint.
pub fn error_code_details(error_codes: &[String]) -> Vec<Value> {
    error_codes
        .iter()
        .map(|code| {
            json!({
                "code": code,
                "exit_class": crate::envelope::exit_code_for(Some(code.as_str())),
                "retryable": retryable_for(code),
                "summary": crate::envelope::hint_for_current_locale(code).unwrap_or_else(|| crate::cli_i18n::t(crate::cli_i18n::active_locale(), "cli.error.fallback_summary")),
            })
        })
        .collect()
}

fn retryable_for(code: &str) -> bool {
    matches!(
        code,
        "ANALYSIS_PENDING"
            | "EDITOR_BUSY"
            | "MCP_BUSY"
            | "WAIT_TIMEOUT"
            | "MCP_CANCELLED"
            | "PLAN_STALE"
    )
}

pub const CAPABILITIES: &[&str] = &[
    "timeout",
    "expected-revision-default",
    "operations-stdin",
    "batch-check",
    "describe-operation",
    "describe-query-kind",
    "settings-digest",
    "verify-outputs-manifest",
    "query-kind-aware-time-window",
    "overwrite-single-gate",
    "batch-typed-manifest",
    "envelope-v1",
    "cli-locale",
    "log-level",
    "progress-events",
    "ctrl-c-cancel",
    "shell-completions",
    "agent-contract",
    "capabilities-command",
    "semantic-preflight",
    "wait-ready-command",
    "flow-run",
    "flow-library",
    "json-output",
    "safe-vars",
    "peak-guard",
];

/// Build the `hifs describe` payload.
pub fn describe_value(with_schemas: bool, env: &DescribeEnv) -> Value {
    let schemas = hifishifter_mcp::server::export_contract_schemas();
    let canonical = serde_json::to_string(&schemas).unwrap_or_default();
    let schema_hash = sha256_hex(canonical.as_bytes());
    let tool_names: Vec<String> = schemas
        .get("tools")
        .and_then(Value::as_object)
        .map(|tools| tools.keys().cloned().collect())
        .unwrap_or_default();
    let mut tools: Vec<Value> = tool_names
        .iter()
        .map(|name| {
            let mut entry = json!({ "name": name });
            if with_schemas {
                entry["input_schema"] = schemas["tools"][name].clone();
            }
            entry
        })
        .collect();
    tools.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    let error_codes: Vec<String> = schemas
        .get("error_codes")
        .and_then(|schema| schema.get("enum"))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let operations = operations_from(&schemas);
    let query_kinds = query_kinds_from(&schemas);
    let curve_transforms = curve_transforms_from(&schemas);
    json!({
        "schema": "hifs-headless/1",
        "protocol_version": PROTOCOL_VERSION,
        "locale": crate::cli_i18n::active_locale().as_str(),
        "version": env!("CARGO_PKG_VERSION"),
        "commit": hifishifter_kernel::build_info::commit_full(),
        "commitShort": hifishifter_kernel::build_info::commit_short(),
        "dirty": hifishifter_kernel::build_info::dirty(),
        "surface": "headless",
        "project_file_version": hifishifter_kernel::project::CURRENT_PROJECT_FILE_VERSION,
        "tool_schema_sha256": schema_hash,
        "agent_contract": AgentContract::current(),
        "guide_topics": hifishifter_mcp::guide::guide_topics(),
        "error_code_details": error_code_details(&error_codes),
        "tools": tools,
        "operations": operations,
        "query_kinds": query_kinds,
        "curve_transforms": curve_transforms,
        "limits": {
            "frame_period_ms": hifishifter_kernel::editor::param_authority::DEFAULT_FRAME_PERIOD_MS,
            "playback_rate": [0.1, 10.0],
            "max_export_pcm_bytes": hifishifter_mcp::MAX_EXPORT_PCM_BYTES,
            "max_preview_duration_sec": 30.0,
            "timeout": { "unit": "seconds", "zero_means_unlimited": true },
        },
        "models": crate::models::status_value(),
        "environment": {
            "HIFISHIFTER_ORT_EP": {
                "summary": "ONNX Runtime execution provider for the vocoder, pitch and separation models.",
                "values": ["auto", "cpu", "gpu", "directml", "webgpu", "coreml"],
                "default": "auto",
                "per_model": [
                    "HIFISHIFTER_HIFIGAN_ORT_EP",
                    "HIFISHIFTER_FCPE_ORT_EP",
                    "HIFISHIFTER_HNSEP_ORT_EP",
                    "HIFISHIFTER_GAME_ORT_EP"
                ],
                "notes": "Global fallback for the ONNX Runtime execution provider; cpu is a hard pin and outranks the UI setting. auto: Windows DirectML with CPU fallback, macOS Apple Silicon CoreML then WebGPU, Linux x86_64 WebGPU. An explicit directml/gpu choice (UI setting or per-model env) also tries the strict (no CPU fallback) DirectML probe first and logs its diagnostics."
            }
        },
        "paths": {
            "workspace": env.workspace,
            "models_dir": env.models_dir,
            "config_dir": env.config_dir,
        },
        "settings": {
            "source": env.settings_source,
            "digest": env.settings_digest,
            "applied": env.settings_applied,
        },
        "capabilities": CAPABILITIES,
        "flows": crate::flow_builtins::ids(),
        "command_details": command_details(),
    })
}

/// Runtime capability facts for `hifs describe --check`.
///
/// Read-only and cheap: compile-time platform facts plus the same ONNX/vslib
/// status payloads that `hfs_get_edit_capabilities.algorithm_status` returns.
/// It answers "which execution providers can this build use on this platform?"
/// without probing: no ORT session is created and no model is loaded.
pub fn runtime_status() -> Value {
    let onnx = crate::session::onnx_status_payload();
    let vslib = crate::session::vslib_status_payload();
    let mut platform_capabilities: Vec<&str> = Vec::new();
    if onnx
        .get("compiled")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        platform_capabilities.push("onnx");
    }
    if cfg!(target_os = "windows") {
        platform_capabilities.push("directml");
    }
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        platform_capabilities.push("coreml");
        platform_capabilities.push("webgpu");
    }
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        platform_capabilities.push("webgpu");
    }
    if vslib
        .get("compiled")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        platform_capabilities.push("vslib");
    }
    json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "onnx": onnx,
        "vslib": vslib,
        "platform_capabilities": platform_capabilities,
    })
}

/// Top-level keys kept by `hifs describe --brief`.
///
/// The whitelist is explicit: a new top-level field stays out of the short
/// view until someone decides it belongs there. `omitted` names exactly what
/// was dropped, so the projection can never silently hide a key.
const BRIEF_KEYS: &[&str] = &[
    "schema",
    "protocol_version",
    "version",
    "commit",
    "commitShort",
    "dirty",
    "surface",
    "agent_contract",
    "guide_topics",
    "limits",
    "flows",
    "check",
];

/// Project a full `hifs describe` payload to its compact form.
pub fn brief_describe_value(full: &Value) -> Value {
    let mut out = Map::new();
    let mut omitted: Vec<String> = Vec::new();
    if let Some(map) = full.as_object() {
        for key in BRIEF_KEYS {
            if let Some(value) = map.get(*key) {
                out.insert((*key).to_string(), value.clone());
            }
        }
        for key in map.keys() {
            if !BRIEF_KEYS.contains(&key.as_str()) {
                omitted.push(key.clone());
            }
        }
    }
    omitted.sort();
    out.insert("brief".to_string(), json!(true));
    out.insert("omitted".to_string(), json!(omitted));
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn describe_lists_contract_counts() {
        let value = describe_value(false, &DescribeEnv::default());
        assert_eq!(value["schema"], "hifs-headless/1");
        assert_eq!(value["surface"], "headless");
        assert_eq!(value["protocol_version"], 1);
        assert_eq!(value["operations"].as_array().unwrap().len(), 47);
        assert_eq!(value["query_kinds"].as_array().unwrap().len(), 18);
        assert!(!value["curve_transforms"].as_array().unwrap().is_empty());
        assert_eq!(value["flows"].as_array().unwrap().len(), 5);
        assert!(value["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item == "flow-library"));
        let tools = value["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 27);
        assert!(tools.iter().any(|tool| tool["name"] == "hfs_validate"));
        assert!(tools.iter().all(|tool| tool.get("input_schema").is_none()));
        let hash = value["tool_schema_sha256"].as_str().unwrap();
        assert_eq!(hash.len(), 64);
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
        let details = value["error_code_details"].as_array().unwrap();
        let codes: Vec<&str> = details.iter().filter_map(|d| d["code"].as_str()).collect();
        assert!(codes.contains(&"BATCH_VARIABLE_UNRESOLVED"));
        assert!(codes.contains(&"OUTPUT_EXISTS"));
        assert!(codes.contains(&"VALIDATION_FAILED"));
        assert!(codes.contains(&"INTERNAL_ERROR"));
        assert!(codes.contains(&"BATCH_SKIPPED"));
    }

    #[test]
    fn describe_documents_the_ort_ep_environment_variable() {
        let value = describe_value(false, &DescribeEnv::default());
        let ep = &value["environment"]["HIFISHIFTER_ORT_EP"];
        assert_eq!(ep["default"], "auto");
        let values = ep["values"].as_array().unwrap();
        for expected in ["auto", "cpu", "gpu", "directml", "webgpu", "coreml"] {
            assert!(values.iter().any(|item| item == expected), "{ep}");
        }
        assert!(ep["per_model"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "HIFISHIFTER_HIFIGAN_ORT_EP"));
    }

    #[test]
    fn create_track_detail_documents_initial_state_fields() {
        let detail = operation_detail("create_track").unwrap();
        let fields = detail["fields"].as_array().unwrap();
        for expected in ["compose_enabled", "muted", "solo", "volume", "color"] {
            assert!(fields.iter().any(|field| field == expected), "{detail}");
            assert!(detail["field_notes"][expected].is_string(), "{detail}");
        }
        assert!(detail["required"]
            .as_array()
            .unwrap()
            .iter()
            .all(|field| field != "compose_enabled"));
    }

    #[test]
    fn describe_with_schemas_includes_input_schema() {
        let value = describe_value(true, &DescribeEnv::default());
        let tools = value["tools"].as_array().unwrap();
        let edit = tools
            .iter()
            .find(|tool| tool["name"] == "hfs_edit")
            .unwrap();
        assert!(edit.get("input_schema").is_some());
    }

    #[test]
    fn describe_names_are_unique() {
        use std::collections::HashSet;
        for list in [operations(), query_kinds(), curve_transforms()] {
            assert_eq!(list.iter().collect::<HashSet<_>>().len(), list.len());
        }
    }

    #[test]
    fn describe_lists_match_the_contract_schema() {
        let schemas = hifishifter_mcp::server::export_contract_schemas();
        let operations = operations_from(&schemas);
        let kinds = query_kinds_from(&schemas);
        assert_eq!(operations.len(), 47);
        assert_eq!(kinds.len(), 18);
        assert!(operations.contains(&"transform_curve".to_string()));
        assert!(kinds.contains(&"midi_file".to_string()));
        // The derived curve transform list is the real CurveTransform enum:
        assert!(curve_transforms_from(&schemas).contains(&"hermite_transition".to_string()));
    }

    #[test]
    fn operation_detail_has_schema_required_and_example() {
        let detail = operation_detail("transform_curve").unwrap();
        assert_eq!(detail["name"], "transform_curve");
        assert!(detail["required"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "transform"));
        assert!(detail["schema"]["properties"]["transform"].is_object());
        assert!(detail["example"].is_object());
        assert!(operation_detail("nope").is_err());
    }

    fn collect_refs(value: &Value, out: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
                    out.push(reference.to_string());
                }
                map.values().for_each(|item| collect_refs(item, out));
            }
            Value::Array(items) => items.iter().for_each(|item| collect_refs(item, out)),
            _ => {}
        }
    }

    #[test]
    fn every_operation_schema_resolves_its_own_refs() {
        for name in operations() {
            let detail = operation_detail(&name).unwrap();
            let schema = &detail["schema"];
            let defs = &schema["$defs"];
            let mut refs = Vec::new();
            collect_refs(schema, &mut refs);
            for reference in refs {
                let definition = reference
                    .strip_prefix("#/$defs/")
                    .unwrap_or_else(|| panic!("{name}: unexpected $ref {reference}"));
                assert!(
                    defs.get(definition).is_some(),
                    "{name}: unresolved $ref {reference}"
                );
            }
        }
    }

    #[test]
    fn transform_curve_operation_carries_the_curve_transform_definition() {
        let detail = operation_detail("transform_curve").unwrap();
        let defs = detail["schema"]["$defs"]
            .as_object()
            .expect("$defs closure");
        assert!(defs.contains_key("CurveTransform"));
        assert!(defs.contains_key("CurveAnchor"));
        assert_eq!(defs["CurveTransform"]["oneOf"].as_array().unwrap().len(), 9);
        let vibrato = defs["CurveTransform"]["oneOf"]
            .as_array()
            .unwrap()
            .iter()
            .find(|branch| branch["properties"]["mode"]["const"] == "vibrato")
            .expect("vibrato branch");
        assert!(vibrato["properties"]["depth"]["description"]
            .as_str()
            .unwrap()
            .contains("semitone"));
        assert!(detail["field_notes"]["transform.depth"]
            .as_str()
            .unwrap()
            .contains("semitone"));
        // --with-schemas keeps its existing shape: tools[] still carries input_schema.
        let with = describe_value(true, &DescribeEnv::default());
        assert!(with["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|tool| tool.get("input_schema").is_some()));
    }

    #[test]
    fn query_kind_detail_has_contract_data() {
        let detail = query_kind_detail("curve").unwrap();
        assert_eq!(detail["kind"], "curve");
        assert!(detail["required_fields"].is_array());
        assert!(detail["example"].is_object());
        assert!(query_kind_detail("nope").is_err());
    }

    #[test]
    fn every_error_code_has_an_exit_class() {
        let value = describe_value(false, &DescribeEnv::default());
        let details = value["error_code_details"].as_array().unwrap();
        let schemas = hifishifter_mcp::server::export_contract_schemas();
        let expected = schemas["error_codes"]["enum"].as_array().unwrap().len();
        assert_eq!(details.len(), expected);
        for detail in details {
            assert!(detail["exit_class"].is_number());
            assert!(detail["retryable"].is_boolean());
            assert!(detail["summary"].is_string());
        }
    }

    #[test]
    fn describe_has_paths_settings_and_capabilities() {
        let env = DescribeEnv {
            workspace: "D:/w".into(),
            settings_digest: "abc".into(),
            settings_applied: true,
            ..DescribeEnv::default()
        };
        let value = describe_value(false, &env);
        assert_eq!(value["paths"]["workspace"], "D:/w");
        assert_eq!(value["settings"]["digest"], "abc");
        assert_eq!(value["settings"]["applied"], true);
        assert!(value["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c == "timeout"));
        assert!(!value["command_details"].as_array().unwrap().is_empty());
    }

    #[test]
    fn describe_exposes_agent_contract_and_operation_inspect_hints() {
        let value = describe_value(false, &DescribeEnv::default());
        assert_eq!(
            value["agent_contract"]["contract_version"],
            "hifs-agent-contract/1"
        );
        assert_eq!(value["agent_contract"]["guide"]["topic"], "agent");
        assert_eq!(
            value["agent_contract"]["guide"]["command"],
            "hifs guide agent"
        );
        let topics = value["guide_topics"]
            .as_array()
            .expect("guide_topics array");
        assert_eq!(topics.first().and_then(Value::as_str), Some("agent"));
        assert!(topics.iter().any(|topic| topic == "cli"));
        assert!(value["capabilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c == "agent-contract"));
        for name in operations() {
            let detail = operation_detail(&name).unwrap();
            let inspect = detail["inspect"].as_array().expect("inspect array");
            assert!(!inspect.is_empty(), "{name} has no inspect hints");
            assert!(
                inspect.iter().any(|hint| hint["tool"] == "hfs_edit"),
                "{name} must point back to dry-run"
            );
        }
        let transform = operation_detail("transform_curve").unwrap();
        let inspect = transform["inspect"].as_array().unwrap();
        assert!(inspect
            .iter()
            .any(|hint| hint["tool"] == "hfs_get_edit_capabilities"));
        assert!(inspect
            .iter()
            .any(|hint| hint["cli"] == "hifs capabilities <PROJECT>"));
        assert!(inspect.iter().any(|hint| hint["tool"] == "hfs_query"));
    }

    #[test]
    fn operation_name_lookup_redirects_shared_mcp_tool_names() {
        let details = operation_error_details("hfs_edit");
        assert_eq!(details["reason"], "operation_name_is_tool");
        assert_eq!(details["known_tool"], "hfs_edit");
        assert_eq!(details["tool_schema_command"], "hifs tool schema hfs_edit");
        assert!(details["next_action"]
            .as_str()
            .unwrap()
            .contains("hifs tool schema hfs_edit"));
        assert_eq!(details["remedies"][0]["kind"], "fix_argument");
        assert_eq!(
            operation_error_details("not_a_thing")["reason"],
            "unknown_operation"
        );
        assert_eq!(
            operation_error_details("not_a_thing")["remedies"][0]["kind"],
            "fix_argument"
        );
        assert_eq!(
            query_kind_error_details("nope")["reason"],
            "unknown_query_kind"
        );
        assert_eq!(
            query_kind_error_details("nope")["remedies"][0]["kind"],
            "fix_argument"
        );
    }
}
