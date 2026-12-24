//! The first flow step vocabulary.
//!
//! A step is a thin, typed name over one existing `hfs_edit.operations[]`
//! object. There is no second DSP path: every step compiles to an ordinary
//! `transform_curve` operation and is validated again by the batch executor
//! after variables are resolved.

use crate::flow::{substitute_dollar_refs, FlowError, FlowVar};
use serde_json::{json, Map, Number, Value};
use std::collections::HashSet;

/// One compiled step: the operations it contributes to `hfs_edit.operations`
/// plus any variables the compiler synthesized for them.
#[derive(Debug, Clone, Default)]
pub struct CompiledStep {
    pub operations: Vec<Value>,
    pub vars: Vec<FlowVar>,
}

impl CompiledStep {
    fn single(operation: Value) -> Self {
        Self {
            operations: vec![operation],
            vars: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepArgType {
    Number,
    Boolean,
    String,
}

impl StepArgType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Number => "number",
            Self::Boolean => "boolean",
            Self::String => "string",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum StepDefault {
    Number(f64),
    Boolean(bool),
    Text(&'static str),
}

impl StepDefault {
    fn to_value(self) -> Value {
        match self {
            Self::Number(value) => normalized_number(value),
            Self::Boolean(value) => Value::Bool(value),
            Self::Text(value) => Value::String(value.to_string()),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StepParamDef {
    pub name: &'static str,
    pub arg_type: StepArgType,
    pub required: bool,
    pub default: Option<StepDefault>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub integer: bool,
    pub unit: Option<&'static str>,
    pub description: &'static str,
}

impl StepParamDef {
    const fn optional_number(
        name: &'static str,
        min: f64,
        max: f64,
        unit: &'static str,
        description: &'static str,
    ) -> Self {
        Self {
            name,
            arg_type: StepArgType::Number,
            required: false,
            default: None,
            min: Some(min),
            max: Some(max),
            integer: false,
            unit: Some(unit),
            description,
        }
    }

    const fn number(
        name: &'static str,
        default: f64,
        min: f64,
        max: f64,
        unit: &'static str,
        description: &'static str,
    ) -> Self {
        Self {
            name,
            arg_type: StepArgType::Number,
            required: false,
            default: Some(StepDefault::Number(default)),
            min: Some(min),
            max: Some(max),
            integer: false,
            unit: Some(unit),
            description,
        }
    }

    const fn integer(
        name: &'static str,
        default: f64,
        min: f64,
        max: f64,
        unit: &'static str,
        description: &'static str,
    ) -> Self {
        Self {
            name,
            arg_type: StepArgType::Number,
            required: false,
            default: Some(StepDefault::Number(default)),
            min: Some(min),
            max: Some(max),
            integer: true,
            unit: Some(unit),
            description,
        }
    }
}

pub struct StepDef {
    pub name: &'static str,
    pub summary: &'static str,
    pub params: &'static [StepParamDef],
    /// Pitch-curve transforms share COMMON_PARAMS and need pitch analysis;
    /// non-transform steps (for example `time-stretch`) do neither.
    pub transform: bool,
}

const FLATTEN_PARAMS: &[StepParamDef] = &[StepParamDef::number(
    "target_midi",
    60.0,
    0.0,
    127.0,
    "midi",
    "Target MIDI note (60 = C4).",
)];

const VIBRATO_PARAMS: &[StepParamDef] = &[
    StepParamDef::number("rate_hz", 5.5, 0.1, 30.0, "hz", "Vibrato rate in Hz."),
    StepParamDef::number("depth", 0.25, 0.0, 12.0, "semitones", "Vibrato depth for pitch."),
    StepParamDef::optional_number("attack_sec", 0.0, 60.0, "seconds", "Attack fade-in in seconds."),
    StepParamDef::optional_number("release_sec", 0.0, 60.0, "seconds", "Release fade-out in seconds."),
    StepParamDef::number("phase_deg", 90.0, -3600.0, 3600.0, "degrees", "Initial phase."),
];

const PITCH_SHIFT_PARAMS: &[StepParamDef] = &[StepParamDef::number(
    "semitones",
    3.0,
    -24.0,
    24.0,
    "semitones",
    "Shift amount in semitones.",
)];

const SHIFT_TO_NOTE_PARAMS: &[StepParamDef] = &[StepParamDef::number(
    "target_midi",
    60.0,
    0.0,
    127.0,
    "midi",
    "Target MIDI note (60 = C4).",
)];

const SMOOTH_PARAMS: &[StepParamDef] = &[StepParamDef::integer(
    "window_frames",
    5.0,
    1.0,
    201.0,
    "frames",
    "Symmetric moving-average window in 5 ms frames (1..=201).",
)];

const TIME_STRETCH_PARAMS: &[StepParamDef] = &[
    StepParamDef {
        name: "factor",
        arg_type: StepArgType::Number,
        required: true,
        default: None,
        min: Some(0.1),
        max: Some(10.0),
        integer: false,
        unit: Some("x"),
        description: "Output duration multiplier (2 = twice as long, 0.5 = half).",
    },
    StepParamDef {
        name: "clip_id",
        arg_type: StepArgType::String,
        required: false,
        default: Some(StepDefault::Text("main_clip")),
        min: None,
        max: None,
        integer: false,
        unit: None,
        description: "Clip to stretch; the automatically imported clip is main_clip.",
    },
];

pub const STEP_DEFS: &[StepDef] = &[
    StepDef {
        name: "flatten-to-note",
        summary: "Flatten the pitch contour to one MIDI note.",
        params: FLATTEN_PARAMS,
        transform: true,
    },
    StepDef {
        name: "vibrato",
        summary: "Add sinusoidal vibrato to the pitch contour.",
        params: VIBRATO_PARAMS,
        transform: true,
    },
    StepDef {
        name: "pitch-shift",
        summary: "Shift the pitch contour by a fixed number of semitones.",
        params: PITCH_SHIFT_PARAMS,
        transform: true,
    },
    StepDef {
        name: "shift-to-note",
        summary: "Shift the source contour's voiced median onto one MIDI note.",
        params: SHIFT_TO_NOTE_PARAMS,
        transform: true,
    },
    StepDef {
        name: "smooth",
        summary: "Smooth pitch jitter with a symmetric moving average.",
        params: SMOOTH_PARAMS,
        transform: true,
    },
    StepDef {
        name: "time-stretch",
        summary: "Stretch the main clip and the project to a duration factor.",
        params: TIME_STRETCH_PARAMS,
        transform: false,
    },
];

pub const COMMON_PARAMS: &[StepParamDef] = &[
    StepParamDef::optional_number("start_sec", 0.0, 86_400.0, "seconds", "Start of the transform window; default 0."),
    StepParamDef::optional_number("end_sec", 0.0, 86_400.0, "seconds", "End of the transform window; default the input duration."),
    StepParamDef {
        name: "track_id",
        arg_type: StepArgType::String,
        required: false,
        default: Some(StepDefault::Text("main")),
        min: None,
        max: None,
        integer: false,
        unit: None,
        description: "Track id; the automatically created main track is main.",
    },
    StepParamDef {
        name: "include_unvoiced",
        arg_type: StepArgType::Boolean,
        required: false,
        default: Some(StepDefault::Boolean(true)),
        min: None,
        max: None,
        integer: false,
        unit: None,
        description: "Write unvoiced pitch frames too (default true for flow steps).",
    },
];

pub fn find(name: &str) -> Option<&'static StepDef> {
    STEP_DEFS.iter().find(|def| def.name == name)
}

pub fn step_names() -> Vec<&'static str> {
    let mut names: Vec<&'static str> = STEP_DEFS.iter().map(|def| def.name).collect();
    names.push("raw");
    names
}

pub fn affects_pitch(name: &str) -> bool {
    find(name).is_some_and(|def| def.transform)
}

fn normalized_number(value: f64) -> Value {
    if value.fract() == 0.0 && value >= i64::MIN as f64 && value <= i64::MAX as f64 {
        Value::Number(Number::from(value as i64))
    } else {
        Number::from_f64(value).map(Value::Number).unwrap_or(Value::Null)
    }
}

fn is_placeholder(value: &Value) -> bool {
    matches!(value, Value::String(text) if text.starts_with("{{") && text.ends_with("}}") && !text[2..text.len() - 2].contains("{{"))
}

fn argument_error(
    step: &str,
    argument: &str,
    message: impl Into<String>,
    details: Value,
) -> FlowError {
    let mut payload = json!({
        "step": step,
        "argument": argument,
        "available": all_argument_names(step),
    });
    if let (Some(target), Some(source)) = (payload.as_object_mut(), details.as_object()) {
        for (key, value) in source {
            target.insert(key.clone(), value.clone());
        }
    }
    FlowError::invalid("flow_step_argument", message, payload)
}

fn all_argument_names(step: &str) -> Vec<&'static str> {
    let mut names: Vec<&'static str> = Vec::new();
    if let Some(def) = find(step) {
        names.extend(def.params.iter().map(|param| param.name));
        if def.transform {
            names.extend(COMMON_PARAMS.iter().map(|param| param.name));
        }
    }
    names
}

fn check_number(step: &str, argument: &str, def: &StepParamDef, value: &Value) -> Result<Value, FlowError> {
    let number = match value {
        Value::Number(number) => number.as_f64().filter(|v| v.is_finite()),
        Value::String(text) if text.parse::<f64>().is_ok() => text.parse::<f64>().ok().filter(|v| v.is_finite()),
        Value::String(_) if is_placeholder(value) => return Ok(value.clone()),
        _ => None,
    };
    let Some(number) = number else {
        return Err(argument_error(
            step,
            argument,
            format!("step '{step}' argument '{argument}' expects a finite number"),
            json!({ "expected": "number", "actual": value }),
        ));
    };
    if def.integer && number.fract() != 0.0 {
        return Err(argument_error(
            step,
            argument,
            format!("step '{step}' argument '{argument}' expects an integer"),
            json!({ "expected": "integer", "actual": value }),
        ));
    }
    if let Some(min) = def.min {
        if number < min {
            return Err(argument_error(
                step,
                argument,
                format!("step '{step}' argument '{argument}' value {number} is below {min}"),
                json!({ "min": min, "actual": normalized_number(number) }),
            ));
        }
    }
    if let Some(max) = def.max {
        if number > max {
            return Err(argument_error(
                step,
                argument,
                format!("step '{step}' argument '{argument}' value {number} is above {max}"),
                json!({ "max": max, "actual": normalized_number(number) }),
            ));
        }
    }
    Ok(normalized_number(number))
}

fn check_boolean(step: &str, argument: &str, value: &Value) -> Result<Value, FlowError> {
    match value {
        Value::Bool(_) => Ok(value.clone()),
        Value::String(text) if text == "true" => Ok(Value::Bool(true)),
        Value::String(text) if text == "false" => Ok(Value::Bool(false)),
        Value::String(_) if is_placeholder(value) => Ok(value.clone()),
        _ => Err(argument_error(
            step,
            argument,
            format!("step '{step}' argument '{argument}' expects true or false"),
            json!({ "expected": "boolean", "actual": value }),
        )),
    }
}

fn check_string(step: &str, argument: &str, value: &Value) -> Result<Value, FlowError> {
    match value {
        Value::String(_) => Ok(value.clone()),
        _ => Err(argument_error(
            step,
            argument,
            format!("step '{step}' argument '{argument}' expects a string"),
            json!({ "expected": "string", "actual": value }),
        )),
    }
}

fn coerce_argument(step: &str, def: &StepParamDef, value: &Value) -> Result<Value, FlowError> {
    match def.arg_type {
        StepArgType::Number => check_number(step, def.name, def, value),
        StepArgType::Boolean => check_boolean(step, def.name, value),
        StepArgType::String => check_string(step, def.name, value),
    }
}

fn arg_value<'a>(
    step: &str,
    args: &'a Map<String, Value>,
    defs: &[&StepParamDef],
    name: &str,
) -> Option<&'a Value> {
    let _ = (step, defs);
    args.get(name)
}

/// Validate, substitute and coerce one step's arguments against its schema.
fn resolve_arguments(
    step: &str,
    args: &Map<String, Value>,
    allowed: &[&'static StepParamDef],
    available_vars: &HashSet<String>,
) -> Result<Map<String, Value>, FlowError> {
    let known: HashSet<&str> = allowed.iter().map(|param| param.name).collect();
    let mut resolved = Map::new();
    for (name, value) in args {
        if !known.contains(name.as_str()) {
            return Err(argument_error(
                step,
                name,
                format!("step '{step}' has no argument '{name}'"),
                json!({ "reason": "unknown_argument" }),
            ));
        }
        let param = allowed
            .iter()
            .find(|param| param.name == name)
            .expect("known argument");
        let value = substitute_dollar_refs(value, available_vars).map_err(|error| {
            argument_error(step, name, error.message, error.details)
        })?;
        let value = coerce_argument(step, param, &value)?;
        resolved.insert(name.clone(), value);
    }
    for param in allowed {
        if resolved.contains_key(param.name) {
            continue;
        }
        if let Some(default) = param.default {
            resolved.insert(param.name.to_string(), default.to_value());
        } else if param.required {
            return Err(argument_error(
                step,
                param.name,
                format!("step '{step}' requires argument '{}'", param.name),
                json!({ "reason": "missing_argument" }),
            ));
        }
    }
    Ok(resolved)
}

fn compile_transform(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
) -> Result<Value, FlowError> {
    let mut allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    allowed.extend(COMMON_PARAMS.iter());
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;

    let start_sec = arg_value(step, &resolved, &allowed, "start_sec")
        .cloned()
        .unwrap_or_else(|| json!(0));
    let end_sec = arg_value(step, &resolved, &allowed, "end_sec")
        .cloned()
        .unwrap_or_else(|| json!("{{input.duration_sec}}"));
    let track_id = arg_value(step, &resolved, &allowed, "track_id")
        .cloned()
        .unwrap_or_else(|| json!("main"));
    let include_unvoiced = arg_value(step, &resolved, &allowed, "include_unvoiced")
        .cloned()
        .unwrap_or(json!(true));

    let transform = match step {
        "flatten-to-note" => json!({
            "mode": "flatten_to_note",
            "target_midi": arg_value(step, &resolved, &allowed, "target_midi").cloned().unwrap_or(json!(60)),
        }),
        "vibrato" => {
            let mut transform = Map::new();
            transform.insert("mode".into(), json!("vibrato"));
            transform.insert(
                "rate_hz".into(),
                arg_value(step, &resolved, &allowed, "rate_hz").cloned().unwrap_or(json!(5.5)),
            );
            transform.insert(
                "depth".into(),
                arg_value(step, &resolved, &allowed, "depth").cloned().unwrap_or(json!(0.25)),
            );
            if let Some(value) = arg_value(step, &resolved, &allowed, "attack_sec") {
                transform.insert("attack_sec".into(), value.clone());
            }
            if let Some(value) = arg_value(step, &resolved, &allowed, "release_sec") {
                transform.insert("release_sec".into(), value.clone());
            }
            if let Some(value) = arg_value(step, &resolved, &allowed, "phase_deg") {
                transform.insert("phase_deg".into(), value.clone());
            }
            Value::Object(transform)
        }
        "pitch-shift" => json!({
            "mode": "shift",
            "amount": arg_value(step, &resolved, &allowed, "semitones").cloned().unwrap_or(json!(3)),
        }),
        "shift-to-note" => json!({
            "mode": "shift_to_note",
            "target_midi": arg_value(step, &resolved, &allowed, "target_midi").cloned().unwrap_or(json!(60)),
        }),
        "smooth" => json!({
            "mode": "smooth",
            "window_frames": arg_value(step, &resolved, &allowed, "window_frames").cloned().unwrap_or(json!(5)),
        }),
        _ => unreachable!("STEP_DEFS only contains known steps"),
    };

    Ok(json!({
        "kind": "transform_curve",
        "track_id": track_id,
        "param": "pitch",
        "start_sec": start_sec,
        "end_sec": end_sec,
        "transform": transform,
        "include_unvoiced": include_unvoiced,
    }))
}

/// Compile `time-stretch factor=<n>` into the two operations that express it:
/// `patch_clip` (`playback_rate = 1 / factor`, `length_sec = input * factor`)
/// and `set_project_length` (same length). The factor is a run-time
/// expression, so both values go through synthesized job variables.
fn compile_time_stretch(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
    step_index: usize,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let factor = resolved.get("factor").cloned().unwrap_or_else(|| json!(2));
    let clip_id = resolved
        .get("clip_id")
        .cloned()
        .unwrap_or_else(|| json!("main_clip"));

    let operand = match &factor {
        Value::Number(number) => number.to_string(),
        Value::String(text) => text
            .strip_prefix("{{")
            .and_then(|inner| inner.strip_suffix("}}"))
            .map(str::trim)
            .unwrap_or(text.as_str())
            .to_string(),
        other => {
            return Err(argument_error(
                step,
                "factor",
                format!("step '{step}' argument 'factor' expects a finite number"),
                json!({ "expected": "number", "actual": other }),
            ));
        }
    };

    let len_name = format!("__ts_{step_index}_len");
    let rate_name = format!("__ts_{step_index}_rate");
    let len_placeholder = json!(format!("{{{{vars.{len_name}}}}}"));
    let rate_placeholder = json!(format!("{{{{vars.{rate_name}}}}}"));
    Ok(CompiledStep {
        operations: vec![
            json!({
                "kind": "patch_clip",
                "clip_id": clip_id,
                "patch": {
                    "playback_rate": rate_placeholder,
                    "length_sec": len_placeholder.clone(),
                },
            }),
            json!({
                "kind": "set_project_length",
                "seconds": len_placeholder,
            }),
        ],
        vars: vec![
            FlowVar {
                name: len_name,
                expr: format!("input.duration_sec * {operand}"),
            },
            FlowVar {
                name: rate_name,
                expr: format!("1 / {operand}"),
            },
        ],
    })
}

pub fn compile_step(
    name: &str,
    args: &Map<String, Value>,
    available_vars: &HashSet<String>,
    step_index: usize,
) -> Result<CompiledStep, FlowError> {
    let Some(def) = find(name) else {
        let available = step_names();
        return Err(FlowError::invalid(
            "flow_unknown_step",
            format!("unknown step '{name}'; available: {}", available.join(", ")),
            json!({ "step": name, "available": available }),
        ));
    };
    match name {
        "time-stretch" => compile_time_stretch(name, args, def, available_vars, step_index),
        _ => compile_transform(name, args, def, available_vars).map(CompiledStep::single),
    }
}

fn param_json(def: &StepParamDef) -> Value {
    let mut value = json!({
        "name": def.name,
        "type": def.arg_type.as_str(),
        "required": def.required,
        "description": def.description,
    });
    if let Some(default) = def.default {
        value["default"] = default.to_value();
    }
    if let Some(min) = def.min {
        value["min"] = normalized_number(min);
    }
    if let Some(max) = def.max {
        value["max"] = normalized_number(max);
    }
    if let Some(unit) = def.unit {
        value["unit"] = json!(unit);
    }
    if def.integer {
        value["integer"] = json!(true);
    }
    value
}

/// Machine-readable step catalog used by `hifs flow show`.
pub fn catalog_json() -> Value {
    let mut entries: Vec<Value> = STEP_DEFS
        .iter()
        .map(|def| {
            let mut params: Vec<Value> = def.params.iter().map(param_json).collect();
            if def.transform {
                params.extend(COMMON_PARAMS.iter().map(param_json));
            }
            json!({
                "name": def.name,
                "summary": def.summary,
                "params": params,
            })
        })
        .collect();
    entries.push(json!({
        "name": "raw",
        "summary": "Raw hfs_edit operation object (escape hatch).",
        "params": [],
    }));
    Value::Array(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs.iter().map(|(key, value)| (key.to_string(), value.clone())).collect()
    }

    #[test]
    fn time_stretch_step_compiles_to_two_operations_and_vars() {
        let compiled = compile_step("time-stretch", &args(&[("factor", json!(2))]), &HashSet::new(), 0).unwrap();
        assert_eq!(compiled.operations.len(), 2);
        assert_eq!(
            compiled.operations[0],
            json!({
                "kind": "patch_clip",
                "clip_id": "main_clip",
                "patch": {
                    "playback_rate": "{{vars.__ts_0_rate}}",
                    "length_sec": "{{vars.__ts_0_len}}",
                },
            })
        );
        assert_eq!(
            compiled.operations[1],
            json!({"kind": "set_project_length", "seconds": "{{vars.__ts_0_len}}"})
        );
        assert_eq!(compiled.vars.len(), 2);
        assert_eq!(compiled.vars[0].name, "__ts_0_len");
        assert_eq!(compiled.vars[0].expr, "input.duration_sec * 2");
        assert_eq!(compiled.vars[1].name, "__ts_0_rate");
        assert_eq!(compiled.vars[1].expr, "1 / 2");
    }

    #[test]
    fn time_stretch_factor_can_come_from_a_flow_variable() {
        let available: HashSet<String> = ["stretch_factor".to_string()].into_iter().collect();
        let compiled = compile_step(
            "time-stretch",
            &args(&[("factor", json!("$stretch_factor")), ("clip_id", json!("main_clip"))]),
            &available,
            3,
        )
        .unwrap();
        assert_eq!(compiled.vars[0].name, "__ts_3_len");
        assert_eq!(compiled.vars[0].expr, "input.duration_sec * vars.stretch_factor");
        assert_eq!(compiled.vars[1].expr, "1 / vars.stretch_factor");
        assert_eq!(compiled.operations[0]["patch"]["playback_rate"], "{{vars.__ts_3_rate}}");
    }

    #[test]
    fn time_stretch_requires_factor() {
        let error = compile_step("time-stretch", &Map::new(), &HashSet::new(), 0).unwrap_err();
        assert_eq!(error.details["reason"], "flow_step_argument");
        assert_eq!(error.details["argument"], "factor");
        assert_eq!(error.details["reason"], "flow_step_argument");
    }

    #[test]
    fn time_stretch_catalog_lists_only_its_own_parameters() {
        let catalog = catalog_json();
        let step = catalog
            .as_array()
            .unwrap()
            .iter()
            .find(|step| step["name"] == "time-stretch")
            .unwrap();
        let names: Vec<&str> = step["params"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|param| param["name"].as_str())
            .collect();
        assert_eq!(names, vec!["factor", "clip_id"]);
        assert_eq!(step["params"][0]["required"], true);
    }
}
