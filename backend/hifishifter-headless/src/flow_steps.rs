//! The flow step vocabulary.
//!
//! A step is a thin, typed name over one or more existing `hfs_edit.operations[]`
//! objects. There is no second DSP path: every step compiles to ordinary
//! operations and is validated again by the batch executor after variables are
//! resolved.

use crate::flow::{substitute_dollar_refs, FlowError, FlowVar};
use serde_json::{json, Map, Number, Value};
use std::collections::HashSet;

/// One compiled step: the operations it contributes to `hfs_edit.operations`
/// plus any variables the compiler synthesized for them.
#[derive(Debug, Clone, Default)]
pub struct CompiledStep {
    pub operations: Vec<Value>,
    pub vars: Vec<FlowVar>,
    /// A flow-level import modifier (currently only `normalize`). It is not an
    /// operation: `compile_job_value` folds it into the auto-imported main clip.
    pub import_normalize: Option<Value>,
}

impl CompiledStep {
    fn single(operation: Value) -> Self {
        Self {
            operations: vec![operation],
            vars: Vec::new(),
            import_normalize: None,
        }
    }
}

/// Compile-time state of the main clip carried from step to step.
///
/// The two expressions are batch-expression text (the same grammar as
/// `vars[].expr`) so a later `time-stretch` / `trim` can compose with an
/// earlier one without the compiler evaluating anything. `default_end_sec` is
/// the value an omitted pitch-transform `end_sec` defaults to: the last
/// `set_project_length.seconds` written so far.
#[derive(Debug, Clone)]
pub struct StepContext {
    /// Expression text for the main clip's current timeline length.
    pub clip_length_expr: String,
    /// Expression text for the main clip's current playback rate.
    pub clip_rate_expr: String,
    /// Value a pitch transform's omitted `end_sec` defaults to.
    pub default_end_sec: Value,
    /// Tempo points accumulated by earlier `set_tempo` operations / `tempo`
    /// steps. Each `tempo` step emits the whole map so repeated steps build one
    /// strictly ordered map instead of replacing the previous point.
    pub tempo_points: Vec<Value>,
}

impl Default for StepContext {
    fn default() -> Self {
        Self {
            clip_length_expr: "input.duration_sec".to_string(),
            clip_rate_expr: "1".to_string(),
            default_end_sec: json!("{{input.duration_sec}}"),
            tempo_points: Vec::new(),
        }
    }
}

/// Fold one compiled operation into the step-to-step state. Called for both
/// step-compiled and `raw` operations, in flow order.
pub fn observe_operation(context: &mut StepContext, operation: &Value) {
    match operation.get("kind").and_then(Value::as_str) {
        Some("set_project_length") => {
            if let Some(seconds) = operation.get("seconds") {
                context.default_end_sec = seconds.clone();
                if let Some(expr) = expression_text(seconds) {
                    context.clip_length_expr = expr;
                }
            }
        }
        Some("patch_clip") => {
            // Only the flow-imported main clip feeds the step-to-step state.
            if operation.get("clip_id").and_then(Value::as_str) != Some("main_clip") {
                return;
            }
            if let Some(patch) = operation.get("patch").and_then(Value::as_object) {
                if let Some(rate) = patch.get("playback_rate").and_then(expression_text) {
                    context.clip_rate_expr = rate;
                }
                if let Some(length) = patch.get("length_sec").and_then(expression_text) {
                    context.clip_length_expr = length;
                }
            }
        }
        Some("set_tempo") => {
            if let Some(points) = operation.get("points").and_then(Value::as_array) {
                context.tempo_points = points.clone();
            }
        }
        _ => {}
    }
}

/// Expression text for a literal number or a whole `{{...}}` placeholder.
fn expression_text(value: &Value) -> Option<String> {
    match value {
        Value::Number(number) => number.as_f64().map(|value| value.to_string()),
        Value::String(text) => {
            let inner = text.strip_prefix("{{")?.strip_suffix("}}")?.trim();
            (!inner.is_empty()).then(|| inner.to_string())
        }
        _ => None,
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

    const fn required_number(
        name: &'static str,
        min: f64,
        max: f64,
        unit: &'static str,
        description: &'static str,
    ) -> Self {
        Self {
            name,
            arg_type: StepArgType::Number,
            required: true,
            default: None,
            min: Some(min),
            max: Some(max),
            integer: false,
            unit: Some(unit),
            description,
        }
    }

    const fn optional_integer(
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
            integer: true,
            unit: Some(unit),
            description,
        }
    }

    const fn boolean(name: &'static str, default: bool, description: &'static str) -> Self {
        Self {
            name,
            arg_type: StepArgType::Boolean,
            required: false,
            default: Some(StepDefault::Boolean(default)),
            min: None,
            max: None,
            integer: false,
            unit: None,
            description,
        }
    }

    const fn text(name: &'static str, default: &'static str, description: &'static str) -> Self {
        Self {
            name,
            arg_type: StepArgType::String,
            required: false,
            default: Some(StepDefault::Text(default)),
            min: None,
            max: None,
            integer: false,
            unit: None,
            description,
        }
    }

    const fn required_text(name: &'static str, description: &'static str) -> Self {
        Self {
            name,
            arg_type: StepArgType::String,
            required: true,
            default: None,
            min: None,
            max: None,
            integer: false,
            unit: None,
            description,
        }
    }

    const fn optional_text(name: &'static str, description: &'static str) -> Self {
        Self {
            name,
            arg_type: StepArgType::String,
            required: false,
            default: None,
            min: None,
            max: None,
            integer: false,
            unit: None,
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
    StepParamDef::number(
        "depth",
        0.25,
        0.0,
        12.0,
        "semitones",
        "Vibrato depth for pitch.",
    ),
    StepParamDef::optional_number(
        "attack_sec",
        0.0,
        60.0,
        "seconds",
        "Attack fade-in in seconds.",
    ),
    StepParamDef::optional_number(
        "release_sec",
        0.0,
        60.0,
        "seconds",
        "Release fade-out in seconds.",
    ),
    StepParamDef::number(
        "phase_deg",
        90.0,
        -3600.0,
        3600.0,
        "degrees",
        "Initial phase.",
    ),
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

const TRIM_PARAMS: &[StepParamDef] = &[
    StepParamDef::optional_number(
        "source_start_sec",
        0.0,
        86_400.0,
        "seconds",
        "First media-file second to keep; default 0.",
    ),
    StepParamDef::optional_number(
        "source_end_sec",
        0.0,
        86_400.0,
        "seconds",
        "Last media-file second to keep; default the input duration.",
    ),
    StepParamDef {
        name: "clip_id",
        arg_type: StepArgType::String,
        required: false,
        default: Some(StepDefault::Text("main_clip")),
        min: None,
        max: None,
        integer: false,
        unit: None,
        description: "Clip to trim; the automatically imported clip is main_clip.",
    },
];

const FADE_PARAMS: &[StepParamDef] = &[
    StepParamDef::optional_number(
        "in_sec",
        0.0,
        86_400.0,
        "seconds",
        "Fade-in length in seconds; default 0.",
    ),
    StepParamDef::optional_number(
        "out_sec",
        0.0,
        86_400.0,
        "seconds",
        "Fade-out length in seconds; default 0.",
    ),
    StepParamDef::optional_number(
        "in_shape",
        0.0,
        6.0,
        "shape id",
        "Fade-in shape id (0 = linear, 1..6 presets); omit to keep the clip default.",
    ),
    StepParamDef::optional_number(
        "out_shape",
        0.0,
        6.0,
        "shape id",
        "Fade-out shape id (0 = linear, 1..6 presets); omit to keep the clip default.",
    ),
    StepParamDef::optional_number(
        "in_dir",
        -1.0,
        1.0,
        "curvature",
        "Fade-in curvature in [-1, 1]; omit to keep the clip default.",
    ),
    StepParamDef::optional_number(
        "out_dir",
        -1.0,
        1.0,
        "curvature",
        "Fade-out curvature in [-1, 1]; omit to keep the clip default.",
    ),
    StepParamDef {
        name: "clip_id",
        arg_type: StepArgType::String,
        required: false,
        default: Some(StepDefault::Text("main_clip")),
        min: None,
        max: None,
        integer: false,
        unit: None,
        description: "Clip to fade; the automatically imported clip is main_clip.",
    },
];

const GAIN_PARAMS: &[StepParamDef] = &[
    StepParamDef::optional_number(
        "db",
        -150.0,
        24.0,
        "dB",
        "Gain change in decibels (negative attenuates, 0 = unchanged).",
    ),
    StepParamDef::optional_number(
        "gain",
        0.0,
        16.0,
        "x",
        "Linear amplitude multiplier (1 = unchanged, 0 = silence).",
    ),
    StepParamDef {
        name: "clip_id",
        arg_type: StepArgType::String,
        required: false,
        default: Some(StepDefault::Text("main_clip")),
        min: None,
        max: None,
        integer: false,
        unit: None,
        description: "Clip whose clip gain to set; the automatically imported clip is main_clip.",
    },
];

const REVERSE_PARAMS: &[StepParamDef] = &[
    StepParamDef::boolean(
        "on",
        true,
        "Reverse playback when true; false restores forward playback.",
    ),
    StepParamDef::text(
        "clip_id",
        "main_clip",
        "Clip to reverse; the automatically imported clip is main_clip.",
    ),
];

const LOOP_PARAMS: &[StepParamDef] = &[
    StepParamDef::boolean(
        "on",
        true,
        "Loop the clip source when true (useful with time-stretch); false disables looping.",
    ),
    StepParamDef::text(
        "clip_id",
        "main_clip",
        "Clip whose loop switch to set; the automatically imported clip is main_clip.",
    ),
];

const MUTE_PARAMS: &[StepParamDef] = &[
    StepParamDef::boolean("on", true, "Mute the track when true; false unmutes it."),
    StepParamDef::text(
        "track_id",
        "main",
        "Track to mute; the automatically created main track is main.",
    ),
];

const SOLO_PARAMS: &[StepParamDef] = &[
    StepParamDef::boolean("on", true, "Solo the track when true; false clears solo."),
    StepParamDef::text(
        "track_id",
        "main",
        "Track to solo; the automatically created main track is main.",
    ),
];

const TRACK_VOLUME_PARAMS: &[StepParamDef] = &[
    StepParamDef::optional_number(
        "db",
        -150.0,
        24.0,
        "dB",
        "Track volume change in decibels (negative attenuates, 0 = unchanged).",
    ),
    StepParamDef::optional_number(
        "gain",
        0.0,
        16.0,
        "x",
        "Linear track volume multiplier (1 = unchanged, 0 = silence).",
    ),
    StepParamDef::text(
        "track_id",
        "main",
        "Track whose volume to set; the automatically created main track is main.",
    ),
];

const REMOVE_SILENCE_PARAMS: &[StepParamDef] = &[
    StepParamDef::text(
        "clip_id",
        "main_clip",
        "Clip to clean; the automatically imported clip is main_clip.",
    ),
    StepParamDef::text(
        "method",
        "rms",
        "Detector: rms, peak or note_blocks (note_blocks needs generated note blocks).",
    ),
    StepParamDef::number(
        "threshold_db",
        -50.0,
        -96.0,
        -6.0,
        "dBFS",
        "Silence threshold in dBFS (ignored by adaptive).",
    ),
    StepParamDef::boolean(
        "adaptive",
        false,
        "Estimate the noise floor from the clip instead of using threshold_db.",
    ),
    StepParamDef::number(
        "min_silence_ms",
        120.0,
        0.0,
        2000.0,
        "ms",
        "Only cut silent regions at least this long.",
    ),
    StepParamDef::number(
        "min_sound_ms",
        0.0,
        0.0,
        500.0,
        "ms",
        "Treat sound shorter than this between silences as silence (0 = off).",
    ),
    StepParamDef::number(
        "padding_ms",
        10.0,
        0.0,
        200.0,
        "ms",
        "Keep this much of each silent edge.",
    ),
    StepParamDef::number(
        "cut_fade_ms",
        5.0,
        0.0,
        100.0,
        "ms",
        "Fade applied at each new cut edge.",
    ),
    StepParamDef::text(
        "action",
        "close",
        "close moves the audible pieces together, keep leaves gaps, split only splits.",
    ),
    StepParamDef::boolean(
        "delete_silent_clips",
        true,
        "Remove clips that are silent from end to end.",
    ),
    StepParamDef::boolean(
        "sync_all_takes",
        false,
        "Apply the detector to all takes instead of only the active take.",
    ),
];

const NORMALIZE_PARAMS: &[StepParamDef] = &[
    StepParamDef::text("mode", "peak", "Normalization mode: peak or rms."),
    StepParamDef::optional_number(
        "target_dbfs",
        -120.0,
        0.0,
        "dBFS",
        "Target level; defaults to -1 dBFS (peak) or -18 dBFS (rms).",
    ),
    StepParamDef::optional_number(
        "max_gain",
        0.000001,
        16.0,
        "x",
        "Upper bound for the computed linear gain; default 16.",
    ),
    StepParamDef::boolean(
        "allow_attenuation",
        true,
        "When false, normalization never attenuates a loud source.",
    ),
];

const TEMPO_PARAMS: &[StepParamDef] = &[
    StepParamDef::required_number(
        "bpm",
        10.0,
        960.0,
        "bpm",
        "Tempo at this point in beats per minute.",
    ),
    StepParamDef::number(
        "at_sec",
        0.0,
        0.0,
        86_400.0,
        "seconds",
        "Timeline second of this tempo point; the first point must be 0.",
    ),
    StepParamDef::optional_integer(
        "numerator",
        1.0,
        32.0,
        "beats",
        "Time-signature numerator at this point.",
    ),
    StepParamDef::optional_integer(
        "denominator",
        1.0,
        32.0,
        "beat unit",
        "Time-signature denominator (1, 2, 4, 8, 16 or 32).",
    ),
    StepParamDef::optional_number(
        "bar_offset_sec",
        0.0,
        86_400.0,
        "seconds",
        "Seconds before the first complete bar.",
    ),
    StepParamDef::optional_number(
        "pickup_beats",
        0.0,
        1024.0,
        "beats",
        "Pickup beats before the first complete bar.",
    ),
];

const NEW_TRACK_PARAMS: &[StepParamDef] = &[
    StepParamDef::required_text(
        "id",
        "Client id for the new track, used by later step track_id / client_id arguments.",
    ),
    StepParamDef::optional_text("name", "Display name for the new track; default is its id."),
    StepParamDef::number(
        "volume",
        1.0,
        0.0,
        16.0,
        "x",
        "Initial linear track volume; default 1.",
    ),
    StepParamDef::boolean("muted", false, "Create the track muted."),
    StepParamDef::boolean("solo", false, "Create the track soloed."),
    StepParamDef::boolean(
        "compose_enabled",
        false,
        "Enable pitch analysis/render for the new track.",
    ),
    StepParamDef::optional_text("color", "Track colour as a hex string such as #4f8ef7."),
];

const IMPORT_AUDIO_PARAMS: &[StepParamDef] = &[
    StepParamDef::required_text("path", "Audio file path (absolute); a $var may supply it."),
    StepParamDef::text(
        "track_id",
        "main",
        "Existing track to import into; main is the automatically created track.",
    ),
    StepParamDef::required_text(
        "clip_id",
        "Client id for the imported clip, used by later step clip_id arguments.",
    ),
    StepParamDef::number(
        "start_sec",
        0.0,
        0.0,
        86_400.0,
        "seconds",
        "Timeline placement start in project seconds.",
    ),
    StepParamDef::optional_number(
        "source_start_sec",
        0.0,
        86_400.0,
        "seconds",
        "First media-file second to import; default 0.",
    ),
    StepParamDef::optional_number(
        "length_sec",
        0.000001,
        86_400.0,
        "seconds",
        "Timeline length; default the remaining source / playback_rate.",
    ),
    StepParamDef::optional_number("playback_rate", 0.1, 10.0, "x", "Playback rate; default 1."),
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
    StepDef {
        name: "trim",
        summary: "Trim the main clip to a media-file source range and shorten the project.",
        params: TRIM_PARAMS,
        transform: false,
    },
    StepDef {
        name: "fade",
        summary: "Set the main clip's fade-in and fade-out lengths.",
        params: FADE_PARAMS,
        transform: false,
    },
    StepDef {
        name: "gain",
        summary: "Set the main clip's clip gain from decibels or a linear multiplier.",
        params: GAIN_PARAMS,
        transform: false,
    },
    StepDef {
        name: "reverse",
        summary: "Reverse the main clip's playback direction.",
        params: REVERSE_PARAMS,
        transform: false,
    },
    StepDef {
        name: "loop",
        summary: "Turn the main clip's source looping on or off.",
        params: LOOP_PARAMS,
        transform: false,
    },
    StepDef {
        name: "mute",
        summary: "Mute or unmute a track.",
        params: MUTE_PARAMS,
        transform: false,
    },
    StepDef {
        name: "solo",
        summary: "Solo or unsolo a track.",
        params: SOLO_PARAMS,
        transform: false,
    },
    StepDef {
        name: "track-volume",
        summary: "Set a track's volume from decibels or a linear multiplier.",
        params: TRACK_VOLUME_PARAMS,
        transform: false,
    },
    StepDef {
        name: "remove-silence",
        summary: "Detect and remove silence from the main clip with the shared detector.",
        params: REMOVE_SILENCE_PARAMS,
        transform: false,
    },
    StepDef {
        name: "normalize",
        summary: "Normalize the main clip at import time; must be the first step.",
        params: NORMALIZE_PARAMS,
        transform: false,
    },
    StepDef {
        name: "tempo",
        summary: "Set the project tempo map point at a timeline second.",
        params: TEMPO_PARAMS,
        transform: false,
    },
    StepDef {
        name: "new-track",
        summary: "Create an additional track for imports and per-track steps.",
        params: NEW_TRACK_PARAMS,
        transform: false,
    },
    StepDef {
        name: "import-audio",
        summary: "Import another audio file onto an existing track under a client clip id.",
        params: IMPORT_AUDIO_PARAMS,
        transform: false,
    },
];

pub const COMMON_PARAMS: &[StepParamDef] = &[
    StepParamDef::optional_number("start_sec", 0.0, 86_400.0, "seconds", "Start of the transform window; default 0."),
    StepParamDef::optional_number("end_sec", 0.0, 86_400.0, "seconds", "End of the transform window; default the current project length (the input duration when nothing changed)."),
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
        Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or(Value::Null)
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

fn check_number(
    step: &str,
    argument: &str,
    def: &StepParamDef,
    value: &Value,
) -> Result<Value, FlowError> {
    let number = match value {
        Value::Number(number) => number.as_f64().filter(|v| v.is_finite()),
        Value::String(text) if text.parse::<f64>().is_ok() => {
            text.parse::<f64>().ok().filter(|v| v.is_finite())
        }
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
        let value = substitute_dollar_refs(value, available_vars)
            .map_err(|error| argument_error(step, name, error.message, error.details))?;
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
    context: &StepContext,
) -> Result<Value, FlowError> {
    let mut allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    allowed.extend(COMMON_PARAMS.iter());
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;

    let start_sec = arg_value(step, &resolved, &allowed, "start_sec")
        .cloned()
        .unwrap_or_else(|| json!(0));
    let end_sec = arg_value(step, &resolved, &allowed, "end_sec")
        .cloned()
        .unwrap_or_else(|| context.default_end_sec.clone());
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
                arg_value(step, &resolved, &allowed, "rate_hz")
                    .cloned()
                    .unwrap_or(json!(5.5)),
            );
            transform.insert(
                "depth".into(),
                arg_value(step, &resolved, &allowed, "depth")
                    .cloned()
                    .unwrap_or(json!(0.25)),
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

/// Expression text for a step argument: a number literal, or the expression
/// inside a whole `{{...}}` placeholder.
fn expression_operand(step: &str, argument: &str, value: &Value) -> Result<String, FlowError> {
    match value {
        Value::Number(number) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(|value| value.to_string())
            .ok_or_else(|| {
                argument_error(
                    step,
                    argument,
                    format!("step '{step}' argument '{argument}' expects a finite number"),
                    json!({ "expected": "number", "actual": value }),
                )
            }),
        Value::String(text) => {
            let inner = text
                .strip_prefix("{{")
                .and_then(|rest| rest.strip_suffix("}}"))
                .map(str::trim)
                .unwrap_or(text.as_str());
            if inner.is_empty() {
                Err(argument_error(
                    step,
                    argument,
                    format!(
                        "step '{step}' argument '{argument}' expects a number or a $name reference"
                    ),
                    json!({ "expected": "number", "actual": value }),
                ))
            } else {
                Ok(inner.to_string())
            }
        }
        other => Err(argument_error(
            step,
            argument,
            format!("step '{step}' argument '{argument}' expects a finite number"),
            json!({ "expected": "number", "actual": other }),
        )),
    }
}

/// Compile `time-stretch factor=<n>` into the two operations that express it:
/// `patch_clip` (`playback_rate = current rate / factor`, `length_sec = current
/// length * factor`) and `set_project_length` (same length). The factor is a
/// run-time expression, so both values go through synthesized job variables.
fn compile_time_stretch(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
    step_index: usize,
    context: &StepContext,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let factor = resolved.get("factor").cloned().unwrap_or_else(|| json!(2));
    let clip_id = resolved
        .get("clip_id")
        .cloned()
        .unwrap_or_else(|| json!("main_clip"));
    let operand = expression_operand(step, "factor", &factor)?;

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
                expr: format!("{} * {operand}", context.clip_length_expr),
            },
            FlowVar {
                name: rate_name,
                expr: format!("{} / {operand}", context.clip_rate_expr),
            },
        ],
        import_normalize: None,
    })
}

/// Compile `trim source_start_sec=<a> source_end_sec=<b>` into `patch_clip`
/// (source window + `length_sec`) and `set_project_length`.
///
/// The window is in media-file seconds (`source_start_sec` / `source_end_sec`);
/// the timeline length is `(b - a) / playback_rate`, so the step composes with
/// an earlier `time-stretch`.
fn compile_trim(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
    step_index: usize,
    context: &StepContext,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let clip_id = resolved
        .get("clip_id")
        .cloned()
        .unwrap_or_else(|| json!("main_clip"));
    let start = resolved
        .get("source_start_sec")
        .cloned()
        .unwrap_or_else(|| json!(0.0));
    let end = resolved
        .get("source_end_sec")
        .cloned()
        .unwrap_or_else(|| json!("{{input.duration_sec}}"));

    if let (Some(start_number), Some(end_number)) = (
        start.as_f64().filter(|value| value.is_finite()),
        end.as_f64().filter(|value| value.is_finite()),
    ) {
        if end_number <= start_number {
            return Err(argument_error(
                step,
                "source_end_sec",
                format!(
                    "step 'trim' source_end_sec ({end_number}) must be greater than source_start_sec ({start_number})"
                ),
                json!({
                    "source_start_sec": start_number,
                    "source_end_sec": end_number,
                    "expected": "source_end_sec > source_start_sec",
                }),
            ));
        }
    }

    let start_expr = expression_operand(step, "source_start_sec", &start)?;
    let end_expr = expression_operand(step, "source_end_sec", &end)?;
    let len_expr = if context.clip_rate_expr == "1" {
        format!("({end_expr}) - ({start_expr})")
    } else {
        format!(
            "(({end_expr}) - ({start_expr})) / ({})",
            context.clip_rate_expr
        )
    };

    let len_name = format!("__trim_{step_index}_len");
    let len_placeholder = json!(format!("{{{{vars.{len_name}}}}}"));
    Ok(CompiledStep {
        operations: vec![
            json!({
                "kind": "patch_clip",
                "clip_id": clip_id,
                "patch": {
                    "source_start_sec": start,
                    "length_sec": len_placeholder.clone(),
                },
            }),
            json!({
                "kind": "set_project_length",
                "seconds": len_placeholder,
            }),
        ],
        vars: vec![FlowVar {
            name: len_name,
            expr: len_expr,
        }],
        import_normalize: None,
    })
}

/// Compile `fade in_sec=<n> out_sec=<n>` into one `patch_clip` carrying the
/// fade fields, so the REAPER-style shape / curvature fields stay hidden
/// behind readable names.
fn compile_fade(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let clip_id = resolved
        .get("clip_id")
        .cloned()
        .unwrap_or_else(|| json!("main_clip"));
    let mut patch = Map::new();
    patch.insert(
        "fade_in_sec".into(),
        resolved
            .get("in_sec")
            .cloned()
            .unwrap_or_else(|| json!(0.0)),
    );
    patch.insert(
        "fade_out_sec".into(),
        resolved
            .get("out_sec")
            .cloned()
            .unwrap_or_else(|| json!(0.0)),
    );
    for (argument, field) in [
        ("in_shape", "fade_in_shape"),
        ("out_shape", "fade_out_shape"),
        ("in_dir", "fade_in_dir"),
        ("out_dir", "fade_out_dir"),
    ] {
        if let Some(value) = resolved.get(argument) {
            patch.insert(field.into(), value.clone());
        }
    }
    Ok(CompiledStep::single(json!({
        "kind": "patch_clip",
        "clip_id": clip_id,
        "patch": Value::Object(patch),
    })))
}

/// Compile `gain db=<n>` (decibels, converted with `pow(10, db / 20)`) or
/// `gain gain=<n>` (linear multiplier) into one `patch_clip.item_gain`.
fn compile_gain(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
    step_index: usize,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let clip_id = resolved
        .get("clip_id")
        .cloned()
        .unwrap_or_else(|| json!("main_clip"));
    match (resolved.get("db"), resolved.get("gain")) {
        (Some(_), Some(_)) => Err(argument_error(
            step,
            "db",
            "step 'gain' accepts either 'db' or 'gain', not both",
            json!({ "conflict": ["db", "gain"] }),
        )),
        (None, None) => Err(argument_error(
            step,
            "db",
            "step 'gain' requires one of 'db' or 'gain'",
            json!({ "expected": ["db", "gain"] }),
        )),
        (Some(db), None) => {
            let db_expr = expression_operand(step, "db", db)?;
            let value_name = format!("__gain_{step_index}_value");
            let placeholder = json!(format!("{{{{vars.{value_name}}}}}"));
            Ok(CompiledStep {
                operations: vec![json!({
                    "kind": "patch_clip",
                    "clip_id": clip_id,
                    "patch": { "item_gain": placeholder },
                })],
                vars: vec![FlowVar {
                    name: value_name,
                    expr: format!("pow(10, ({db_expr}) / 20)"),
                }],
                import_normalize: None,
            })
        }
        (None, Some(gain)) => Ok(CompiledStep::single(json!({
            "kind": "patch_clip",
            "clip_id": clip_id,
            "patch": { "item_gain": gain },
        }))),
    }
}

fn check_choice(
    step: &str,
    argument: &str,
    value: &Value,
    allowed: &[&str],
) -> Result<(), FlowError> {
    if is_placeholder(value) {
        return Ok(());
    }
    if let Some(text) = value.as_str() {
        if allowed.contains(&text) {
            return Ok(());
        }
    }
    Err(argument_error(
        step,
        argument,
        format!(
            "step '{step}' argument '{argument}' must be one of: {}",
            allowed.join(", ")
        ),
        json!({ "allowed": allowed, "actual": value }),
    ))
}

#[allow(clippy::too_many_arguments)]
fn compile_toggle(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
    kind: &str,
    field: &str,
    id_argument: &str,
    id_field: &str,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let id = resolved
        .get(id_argument)
        .cloned()
        .unwrap_or_else(|| json!("main_clip"));
    let on = resolved.get("on").cloned().unwrap_or(json!(true));
    let mut operation = Map::new();
    operation.insert("kind".into(), json!(kind));
    operation.insert(id_field.into(), id);
    operation.insert("patch".into(), json!({ field: on }));
    Ok(CompiledStep::single(Value::Object(operation)))
}

/// Compile `track-volume db=<n>` (converted with `pow(10, db / 20)`) or
/// `track-volume gain=<n>` into one `patch_track.volume`.
fn compile_track_volume(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
    step_index: usize,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let track_id = resolved
        .get("track_id")
        .cloned()
        .unwrap_or_else(|| json!("main"));
    match (resolved.get("db"), resolved.get("gain")) {
        (Some(_), Some(_)) => Err(argument_error(
            step,
            "db",
            "step 'track-volume' accepts either 'db' or 'gain', not both",
            json!({ "conflict": ["db", "gain"] }),
        )),
        (None, None) => Err(argument_error(
            step,
            "db",
            "step 'track-volume' requires one of 'db' or 'gain'",
            json!({ "expected": ["db", "gain"] }),
        )),
        (Some(db), None) => {
            let db_expr = expression_operand(step, "db", db)?;
            let value_name = format!("__track_volume_{step_index}_value");
            let placeholder = json!(format!("{{{{vars.{value_name}}}}}"));
            Ok(CompiledStep {
                operations: vec![json!({
                    "kind": "patch_track",
                    "track_id": track_id,
                    "patch": { "volume": placeholder },
                })],
                vars: vec![FlowVar {
                    name: value_name,
                    expr: format!("pow(10, ({db_expr}) / 20)"),
                }],
                import_normalize: None,
            })
        }
        (None, Some(gain)) => Ok(CompiledStep::single(json!({
            "kind": "patch_track",
            "track_id": track_id,
            "patch": { "volume": gain },
        }))),
    }
}

/// Compile `remove-silence` into the existing shared detector operation,
/// spelling out the headless defaults so the compiled job is deterministic.
fn compile_remove_silence(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    if let Some(method) = resolved.get("method") {
        check_choice(step, "method", method, &["rms", "peak", "note_blocks"])?;
    }
    if let Some(action) = resolved.get("action") {
        check_choice(step, "action", action, &["close", "keep", "split"])?;
    }
    let clip_id = resolved
        .get("clip_id")
        .cloned()
        .unwrap_or_else(|| json!("main_clip"));
    let mut options = Map::new();
    for key in [
        "method",
        "threshold_db",
        "adaptive",
        "min_silence_ms",
        "min_sound_ms",
        "padding_ms",
        "cut_fade_ms",
        "action",
        "delete_silent_clips",
        "sync_all_takes",
    ] {
        if let Some(value) = resolved.get(key) {
            options.insert(key.into(), value.clone());
        }
    }
    Ok(CompiledStep::single(json!({
        "kind": "remove_clip_silence",
        "clip_ids": [clip_id],
        "options": Value::Object(options),
    })))
}

/// Compile `normalize` into a flow-level import modifier. The existing
/// `import_clip.normalize` measures the exact imported source window, so the
/// step is accepted only as the first step (the auto-import is always first).
fn compile_normalize(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
    step_index: usize,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let mode = resolved
        .get("mode")
        .cloned()
        .unwrap_or_else(|| json!("peak"));
    check_choice(step, "mode", &mode, &["peak", "rms"])?;
    if step_index != 0 {
        return Err(argument_error(
            step,
            "step",
            "step 'normalize' must be the first step: it changes the auto-import of the main clip",
            json!({ "must_be_first": true, "step_index": step_index }),
        ));
    }
    let mut spec = Map::new();
    spec.insert("mode".into(), mode);
    for key in ["target_dbfs", "max_gain", "allow_attenuation"] {
        if let Some(value) = resolved.get(key) {
            spec.insert(key.into(), value.clone());
        }
    }
    Ok(CompiledStep {
        operations: Vec::new(),
        vars: Vec::new(),
        import_normalize: Some(Value::Object(spec)),
    })
}

/// Compile `tempo` into a full `set_tempo` map. `set_tempo` replaces the
/// whole map, so each step re-emits the points accumulated by the context and
/// appends (or replaces) its own point.
fn compile_tempo(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
    context: &StepContext,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let bpm = resolved.get("bpm").cloned().unwrap_or_else(|| json!(120));
    let at_sec = resolved.get("at_sec").cloned().unwrap_or_else(|| json!(0));
    if let Some(denominator) = resolved.get("denominator").and_then(Value::as_f64) {
        let allowed_denominators = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
        if !allowed_denominators.contains(&denominator) {
            return Err(argument_error(
                step,
                "denominator",
                "step 'tempo' denominator must be 1, 2, 4, 8, 16 or 32",
                json!({ "allowed": allowed_denominators, "actual": denominator }),
            ));
        }
    }
    if context.tempo_points.is_empty() {
        if let Some(seconds) = at_sec.as_f64() {
            if seconds != 0.0 {
                return Err(argument_error(
                    step,
                    "at_sec",
                    "the first tempo step must be at at_sec=0 (set_tempo points must start at second 0)",
                    json!({ "at_sec": seconds, "expected": 0.0 }),
                ));
            }
        }
    }
    let mut point = Map::new();
    point.insert("position_sec".into(), at_sec.clone());
    point.insert("bpm".into(), bpm);
    for key in ["numerator", "denominator"] {
        if let Some(value) = resolved.get(key) {
            point.insert(key.into(), value.clone());
        }
    }
    let mut points = context.tempo_points.clone();
    if let Some(seconds) = at_sec.as_f64() {
        points.retain(|point| point.get("position_sec").and_then(Value::as_f64) != Some(seconds));
    }
    points.push(Value::Object(point));
    if points
        .iter()
        .all(|point| point.get("position_sec").and_then(Value::as_f64).is_some())
    {
        points.sort_by(|left, right| {
            left["position_sec"]
                .as_f64()
                .unwrap_or(0.0)
                .total_cmp(&right["position_sec"].as_f64().unwrap_or(0.0))
        });
    }
    let mut operation = Map::new();
    operation.insert("kind".into(), json!("set_tempo"));
    operation.insert("points".into(), Value::Array(points));
    for key in ["bar_offset_sec", "pickup_beats"] {
        if let Some(value) = resolved.get(key) {
            operation.insert(key.into(), value.clone());
        }
    }
    Ok(CompiledStep::single(Value::Object(operation)))
}

fn compile_new_track(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    let id = resolved.get("id").cloned().unwrap_or_else(|| json!(""));
    if id.as_str() == Some("main") {
        return Err(argument_error(
            step,
            "id",
            "step 'new-track' id 'main' is reserved by the automatically created main track",
            json!({ "reserved": "main" }),
        ));
    }
    let name = resolved.get("name").cloned().unwrap_or_else(|| id.clone());
    let mut operation = Map::new();
    operation.insert("kind".into(), json!("create_track"));
    operation.insert("client_id".into(), id);
    operation.insert("name".into(), name);
    for key in ["volume", "muted", "solo", "compose_enabled", "color"] {
        if let Some(value) = resolved.get(key) {
            operation.insert(key.into(), value.clone());
        }
    }
    Ok(CompiledStep::single(Value::Object(operation)))
}

fn compile_import_audio(
    step: &str,
    args: &Map<String, Value>,
    def: &'static StepDef,
    available_vars: &HashSet<String>,
) -> Result<CompiledStep, FlowError> {
    let allowed: Vec<&'static StepParamDef> = def.params.iter().collect();
    let resolved = resolve_arguments(step, args, &allowed, available_vars)?;
    for argument in ["path", "clip_id"] {
        if resolved.get(argument).and_then(Value::as_str) == Some("") {
            return Err(argument_error(
                step,
                argument,
                format!("step 'import-audio' argument '{argument}' must not be empty"),
                json!({ "expected": "non-empty string" }),
            ));
        }
    }
    let mut operation = Map::new();
    operation.insert("kind".into(), json!("import_clip"));
    operation.insert(
        "client_id".into(),
        resolved
            .get("clip_id")
            .cloned()
            .unwrap_or_else(|| json!("")),
    );
    operation.insert(
        "track_id".into(),
        resolved
            .get("track_id")
            .cloned()
            .unwrap_or_else(|| json!("main")),
    );
    operation.insert(
        "path".into(),
        resolved.get("path").cloned().unwrap_or_else(|| json!("")),
    );
    operation.insert(
        "start_sec".into(),
        resolved
            .get("start_sec")
            .cloned()
            .unwrap_or_else(|| json!(0.0)),
    );
    for key in ["source_start_sec", "length_sec", "playback_rate"] {
        if let Some(value) = resolved.get(key) {
            operation.insert(key.into(), value.clone());
        }
    }
    Ok(CompiledStep::single(Value::Object(operation)))
}

pub fn compile_step(
    name: &str,
    args: &Map<String, Value>,
    available_vars: &HashSet<String>,
    step_index: usize,
    context: &StepContext,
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
        "time-stretch" => {
            compile_time_stretch(name, args, def, available_vars, step_index, context)
        }
        "trim" => compile_trim(name, args, def, available_vars, step_index, context),
        "fade" => compile_fade(name, args, def, available_vars),
        "gain" => compile_gain(name, args, def, available_vars, step_index),
        "reverse" => compile_toggle(
            name,
            args,
            def,
            available_vars,
            "patch_clip",
            "reversed",
            "clip_id",
            "clip_id",
        ),
        "loop" => compile_toggle(
            name,
            args,
            def,
            available_vars,
            "patch_clip",
            "loop_enabled",
            "clip_id",
            "clip_id",
        ),
        "mute" => compile_toggle(
            name,
            args,
            def,
            available_vars,
            "patch_track",
            "muted",
            "track_id",
            "track_id",
        ),
        "solo" => compile_toggle(
            name,
            args,
            def,
            available_vars,
            "patch_track",
            "solo",
            "track_id",
            "track_id",
        ),
        "track-volume" => compile_track_volume(name, args, def, available_vars, step_index),
        "remove-silence" => compile_remove_silence(name, args, def, available_vars),
        "normalize" => compile_normalize(name, args, def, available_vars, step_index),
        "tempo" => compile_tempo(name, args, def, available_vars, context),
        "new-track" => compile_new_track(name, args, def, available_vars),
        "import-audio" => compile_import_audio(name, args, def, available_vars),
        _ => compile_transform(name, args, def, available_vars, context).map(CompiledStep::single),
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
        pairs
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone()))
            .collect()
    }

    #[test]
    fn time_stretch_step_compiles_to_two_operations_and_vars() {
        let compiled = compile_step(
            "time-stretch",
            &args(&[("factor", json!(2))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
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
            &args(&[
                ("factor", json!("$stretch_factor")),
                ("clip_id", json!("main_clip")),
            ]),
            &available,
            3,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(compiled.vars[0].name, "__ts_3_len");
        assert_eq!(
            compiled.vars[0].expr,
            "input.duration_sec * vars.stretch_factor"
        );
        assert_eq!(compiled.vars[1].expr, "1 / vars.stretch_factor");
        assert_eq!(
            compiled.operations[0]["patch"]["playback_rate"],
            "{{vars.__ts_3_rate}}"
        );
    }

    #[test]
    fn time_stretch_requires_factor() {
        let error = compile_step(
            "time-stretch",
            &Map::new(),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap_err();
        assert_eq!(error.details["reason"], "flow_step_argument");
        assert_eq!(error.details["argument"], "factor");
        assert_eq!(error.details["reason"], "flow_step_argument");
    }

    #[test]
    fn trim_step_compiles_to_patch_clip_and_set_project_length() {
        let compiled = compile_step(
            "trim",
            &args(&[
                ("source_start_sec", json!(1.0)),
                ("source_end_sec", json!(3.0)),
            ]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(compiled.operations.len(), 2);
        assert_eq!(
            compiled.operations[0],
            json!({
                "kind": "patch_clip",
                "clip_id": "main_clip",
                "patch": {
                    "source_start_sec": 1,
                    "length_sec": "{{vars.__trim_0_len}}",
                },
            })
        );
        assert_eq!(
            compiled.operations[1],
            json!({"kind": "set_project_length", "seconds": "{{vars.__trim_0_len}}"})
        );
        assert_eq!(compiled.vars[0].name, "__trim_0_len");
        assert_eq!(compiled.vars[0].expr, "(3) - (1)");
    }

    #[test]
    fn trim_step_defaults_to_the_whole_input() {
        let compiled = compile_step(
            "trim",
            &args(&[("source_start_sec", json!(0.5))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(compiled.vars[0].expr, "(input.duration_sec) - (0.5)");
    }

    #[test]
    fn trim_step_rejects_a_non_positive_source_range() {
        let error = compile_step(
            "trim",
            &args(&[
                ("source_start_sec", json!(2.0)),
                ("source_end_sec", json!(2.0)),
            ]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap_err();
        assert_eq!(error.details["reason"], "flow_step_argument");
        assert_eq!(error.details["argument"], "source_end_sec");
    }

    #[test]
    fn trim_step_divides_by_the_current_playback_rate() {
        let context = StepContext {
            clip_rate_expr: "vars.__ts_0_rate".to_string(),
            ..StepContext::default()
        };
        let compiled = compile_step(
            "trim",
            &args(&[
                ("source_start_sec", json!(0.0)),
                ("source_end_sec", json!(1.0)),
            ]),
            &HashSet::new(),
            1,
            &context,
        )
        .unwrap();
        assert_eq!(compiled.vars[0].expr, "((1) - (0)) / (vars.__ts_0_rate)");
    }

    #[test]
    fn fade_step_sets_fade_lengths_and_optional_shapes() {
        let compiled = compile_step(
            "fade",
            &args(&[
                ("in_sec", json!(0.05)),
                ("out_sec", json!(0.1)),
                ("in_shape", json!(3.0)),
            ]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(compiled.operations.len(), 1);
        let patch = &compiled.operations[0]["patch"];
        assert_eq!(patch["fade_in_sec"], json!(0.05));
        assert_eq!(patch["fade_out_sec"], json!(0.1));
        assert_eq!(patch["fade_in_shape"], json!(3));
        assert!(patch.get("fade_out_shape").is_none());
    }

    #[test]
    fn gain_step_accepts_decibels_through_a_pow_expression() {
        let compiled = compile_step(
            "gain",
            &args(&[("db", json!(-3))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            compiled.operations[0]["patch"]["item_gain"],
            "{{vars.__gain_0_value}}"
        );
        assert_eq!(compiled.vars[0].name, "__gain_0_value");
        assert_eq!(compiled.vars[0].expr, "pow(10, (-3) / 20)");
    }

    #[test]
    fn gain_step_accepts_a_linear_multiplier() {
        let compiled = compile_step(
            "gain",
            &args(&[("gain", json!(0.5))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(compiled.operations[0]["patch"]["item_gain"], json!(0.5));
        assert!(compiled.vars.is_empty());
    }

    #[test]
    fn gain_step_requires_exactly_one_of_db_or_gain() {
        let error = compile_step(
            "gain",
            &Map::new(),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap_err();
        assert_eq!(error.details["reason"], "flow_step_argument");
        let both = compile_step(
            "gain",
            &args(&[("db", json!(-3)), ("gain", json!(0.5))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap_err();
        assert_eq!(both.details["reason"], "flow_step_argument");
    }

    #[test]
    fn transform_end_sec_defaults_to_the_context_project_length() {
        let context = StepContext {
            default_end_sec: json!("{{vars.__ts_0_len}}"),
            ..StepContext::default()
        };
        let compiled = compile_step(
            "flatten-to-note",
            &args(&[("target_midi", json!(60))]),
            &HashSet::new(),
            1,
            &context,
        )
        .unwrap();
        assert_eq!(compiled.operations[0]["end_sec"], "{{vars.__ts_0_len}}");
    }

    #[test]
    fn observe_operation_follows_set_project_length_and_playback_rate() {
        let mut context = StepContext::default();
        observe_operation(
            &mut context,
            &json!({"kind": "set_project_length", "seconds": "{{vars.out_sec}}"}),
        );
        assert_eq!(context.default_end_sec, json!("{{vars.out_sec}}"));
        assert_eq!(context.clip_length_expr, "vars.out_sec");
        observe_operation(
            &mut context,
            &json!({"kind": "patch_clip", "clip_id": "main_clip", "patch": {"playback_rate": 0.5, "length_sec": 2.0}}),
        );
        assert_eq!(context.clip_rate_expr, "0.5");
        assert_eq!(context.clip_length_expr, "2");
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

    #[test]
    fn reverse_and_loop_steps_set_clip_switches() {
        let reverse = compile_step(
            "reverse",
            &Map::new(),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            reverse.operations[0],
            json!({"kind": "patch_clip", "clip_id": "main_clip", "patch": {"reversed": true}})
        );
        let forward = compile_step(
            "reverse",
            &args(&[("on", json!(false)), ("clip_id", json!("other"))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            forward.operations[0],
            json!({"kind": "patch_clip", "clip_id": "other", "patch": {"reversed": false}})
        );
        let looping = compile_step(
            "loop",
            &Map::new(),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            looping.operations[0],
            json!({"kind": "patch_clip", "clip_id": "main_clip", "patch": {"loop_enabled": true}})
        );
    }

    #[test]
    fn mute_and_solo_steps_patch_the_track_switch() {
        let muted = compile_step(
            "mute",
            &Map::new(),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            muted.operations[0],
            json!({"kind": "patch_track", "track_id": "main", "patch": {"muted": true}})
        );
        let solo = compile_step(
            "solo",
            &args(&[("on", json!(false)), ("track_id", json!("harmony"))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            solo.operations[0],
            json!({"kind": "patch_track", "track_id": "harmony", "patch": {"solo": false}})
        );
    }

    #[test]
    fn track_volume_step_accepts_db_or_linear_gain() {
        let db = compile_step(
            "track-volume",
            &args(&[("db", json!(-6))]),
            &HashSet::new(),
            2,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            db.operations[0],
            json!({"kind": "patch_track", "track_id": "main", "patch": {"volume": "{{vars.__track_volume_2_value}}"}})
        );
        assert_eq!(db.vars[0].expr, "pow(10, (-6) / 20)");
        let linear = compile_step(
            "track-volume",
            &args(&[("gain", json!(0.5)), ("track_id", json!("harmony"))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            linear.operations[0],
            json!({"kind": "patch_track", "track_id": "harmony", "patch": {"volume": 0.5}})
        );
    }

    #[test]
    fn remove_silence_step_wraps_the_detector_with_headless_defaults() {
        let compiled = compile_step(
            "remove-silence",
            &Map::new(),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            compiled.operations[0],
            json!({
                "kind": "remove_clip_silence",
                "clip_ids": ["main_clip"],
                "options": {
                    "method": "rms",
                    "threshold_db": -50,
                    "adaptive": false,
                    "min_silence_ms": 120,
                    "min_sound_ms": 0,
                    "padding_ms": 10,
                    "cut_fade_ms": 5,
                    "action": "close",
                    "delete_silent_clips": true,
                    "sync_all_takes": false,
                }
            })
        );
        let error = compile_step(
            "remove-silence",
            &args(&[("method", json!("magic"))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap_err();
        assert_eq!(error.details["reason"], "flow_step_argument");
        assert_eq!(error.details["argument"], "method");
    }

    #[test]
    fn normalize_step_is_a_first_step_import_modifier() {
        let compiled = compile_step(
            "normalize",
            &args(&[("mode", json!("rms")), ("target_dbfs", json!(-18))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert!(compiled.operations.is_empty());
        assert_eq!(
            compiled.import_normalize,
            Some(json!({"mode": "rms", "target_dbfs": -18, "allow_attenuation": true}))
        );
        let late = compile_step(
            "normalize",
            &Map::new(),
            &HashSet::new(),
            1,
            &StepContext::default(),
        )
        .unwrap_err();
        assert_eq!(late.details["reason"], "flow_step_argument");
        assert_eq!(late.details["must_be_first"], true);
        let bad_mode = compile_step(
            "normalize",
            &args(&[("mode", json!("loudest"))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap_err();
        assert_eq!(bad_mode.details["reason"], "flow_step_argument");
    }

    #[test]
    fn tempo_steps_accumulate_one_strictly_ordered_map() {
        let first = compile_step(
            "tempo",
            &args(&[
                ("bpm", json!(120)),
                ("numerator", json!(3)),
                ("denominator", json!(4)),
            ]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            first.operations[0],
            json!({
                "kind": "set_tempo",
                "points": [{"position_sec": 0, "bpm": 120, "numerator": 3, "denominator": 4}],
            })
        );
        let mut context = StepContext::default();
        observe_operation(&mut context, &first.operations[0]);
        let second = compile_step(
            "tempo",
            &args(&[("bpm", json!(140)), ("at_sec", json!(4))]),
            &HashSet::new(),
            1,
            &context,
        )
        .unwrap();
        let points = second.operations[0]["points"].as_array().unwrap();
        assert_eq!(points.len(), 2);
        assert_eq!(points[0]["bpm"], 120);
        assert_eq!(points[1]["position_sec"], 4);
        assert_eq!(points[1]["bpm"], 140);
        let bad = compile_step(
            "tempo",
            &args(&[("bpm", json!(120)), ("at_sec", json!(2))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap_err();
        assert_eq!(bad.details["argument"], "at_sec");
    }

    #[test]
    fn new_track_and_import_audio_steps_compile_to_creation_operations() {
        let track = compile_step(
            "new-track",
            &args(&[
                ("id", json!("harmony")),
                ("volume", json!(0.5)),
                ("compose_enabled", json!(true)),
            ]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            track.operations[0],
            json!({
                "kind": "create_track",
                "client_id": "harmony",
                "name": "harmony",
                "volume": 0.5,
                "muted": false,
                "solo": false,
                "compose_enabled": true,
            })
        );
        let reserved = compile_step(
            "new-track",
            &args(&[("id", json!("main"))]),
            &HashSet::new(),
            0,
            &StepContext::default(),
        )
        .unwrap_err();
        assert_eq!(reserved.details["argument"], "id");
        let imported = compile_step(
            "import-audio",
            &args(&[
                ("path", json!("D:/in/harmony.wav")),
                ("track_id", json!("harmony")),
                ("clip_id", json!("harmony_clip")),
                ("start_sec", json!(1.5)),
                ("source_start_sec", json!(0.25)),
                ("length_sec", json!(2.0)),
                ("playback_rate", json!(0.5)),
            ]),
            &HashSet::new(),
            1,
            &StepContext::default(),
        )
        .unwrap();
        assert_eq!(
            imported.operations[0],
            json!({
                "kind": "import_clip",
                "client_id": "harmony_clip",
                "track_id": "harmony",
                "path": "D:/in/harmony.wav",
                "start_sec": 1.5,
                "source_start_sec": 0.25,
                "length_sec": 2,
                "playback_rate": 0.5,
            })
        );
    }
}
