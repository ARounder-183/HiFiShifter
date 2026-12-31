//! Strongly typed MCP tool contracts for HiFiShifter.
//!
//! Every request struct enforces `#[serde(deny_unknown_fields)]` and derives
//! `schemars::JsonSchema` so invalid fields or types are rejected at the SDK
//! boundary before touching live editor state.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::voicebank::{PhoneSegment, ReviewState, ScopedTag, SyllableSegment, TransitionSegment};

/// The clip-level effective playback rate range used by the native App editor.
///
/// `TimelineState::patch_clip_state` intentionally keeps this range for manual
/// edits too. MCP planning and execution must share it instead of accepting a
/// wider range and then reading back a silently clamped value.
pub const PLAYBACK_RATE_MIN: f64 = 0.1;
pub const PLAYBACK_RATE_MAX: f64 = 10.0;

/// Default safety budgets for request-driven offline rendering and list inputs.
pub const MAX_EXPORT_PCM_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_COMPARE_GROUPS: usize = 16;
pub const MAX_COMPARE_TOTAL_PCM_BYTES: u64 = 512 * 1024 * 1024;
pub const MAX_ID_ARRAY_ITEMS: usize = 256;
/// Machine schema id for the shared compare-preview listening packet.
pub const AUDITION_PACKET_SCHEMA: &str = "hifs-audition-packet/1";
/// Machine schema id for a read-only reference-pitch plan response.
pub const REFERENCE_PITCH_PLAN_SCHEMA: &str = "hifs-reference-pitch-plan/1";
pub const MAX_MIDI_FILE_BYTES: u64 = 64 * 1024 * 1024;
pub const MAX_MIDI_TRACKS: usize = 256;
pub const MAX_MIDI_NOTES_PER_FILE: usize = 200_000;
pub const MAX_MIDI_EXPRESSION_PER_FILE: usize = 1_000_000;

/// Bounded MCP-side budgets for MIDI edits (the kernel additionally caps the
/// persistent take at 1,000,000 notes; these are the per-request API budgets).
pub const MIDI_MAX_OPS_PER_EDIT: usize = 64;
pub const MIDI_MAX_NOTES_PER_EDIT: usize = 4096;
pub const MIDI_MAX_EXPRESSION_EVENTS_PER_EDIT: usize = 4096;
pub const MIDI_MAX_EXPRESSION_BYTES_PER_EDIT: usize = 262_144;
pub const MIDI_MAX_NAME_BYTES: usize = 512;
pub const MIDI_MAX_SEC: f64 = 86_400.0;

/// Default target peak used by placement normalization.
pub const NORMALIZE_DEFAULT_PEAK_DBFS: f32 = -1.0;
/// Default target RMS used by placement normalization.
pub const NORMALIZE_DEFAULT_RMS_DBFS: f32 = -18.0;
/// Hard upper bound for normalization gain (same as the native clip gain limit).
pub const NORMALIZE_MAX_GAIN: f32 = 16.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NormalizeMode {
    /// Normalize the window's absolute sample peak (`target_dbfs`, default -1 dBFS).
    Peak,
    /// Normalize the window's RMS level (`target_dbfs`, default -18 dBFS).
    Rms,
}

/// Optional loudness normalization applied when an audio window is placed.
///
/// The measurement always uses the exact source window being placed. A `gain`
/// supplied by the same placement is applied after normalization, so callers can
/// still make relative level adjustments.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NormalizeSpec {
    #[serde(default)]
    pub mode: Option<NormalizeMode>,
    /// Target level in dBFS. Peak mode defaults to -1, RMS mode to -18.
    #[serde(default)]
    pub target_dbfs: Option<f32>,
    /// Upper bound for the computed linear gain (default 16).
    #[serde(default)]
    pub max_gain: Option<f32>,
    /// When false a quiet-normalizing calculation never attenuates (default true).
    #[serde(default)]
    pub allow_attenuation: Option<bool>,
}

/// Native planning mode of one syllable unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PlanSyllableMode {
    /// Consonant + vowel (CV) window from the target syllable itself.
    Cv,
    /// Continuous previous-vowel + target syllable window from the same phrase.
    Vcv,
    /// VC bridge aligned to the target consonant boundary plus the CV target.
    Cvvc,
}

/// Canonical domain error codes returned when `CallToolResult.is_error == Some(true)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum McpErrorCode {
    RevisionConflict,
    IdempotencyConflict,
    InvalidArgument,
    InvalidHierarchy,
    TrackNotFound,
    ClipNotFound,
    ParamNotSupported,
    ParamDisabled,
    ParamBlockInvalid,
    AnalysisPending,
    PitchUnavailable,
    HistoryEmpty,
    EditorBusy,
    ViewBusy,
    ViewUnavailable,
    ViewUpdateFailed,
    SaveFailed,
    PreviewRenderFailed,
    WaitTimeout,
    SerializationFailed,
    EditorTaskFailed,
    VoicebankSchemaInvalid,
    MediaHashMismatch,
    MarkReferenceInvalid,
    ReviewRequired,
    InsufficientPreroll,
    NoStableRegion,
    PlanStale,
    PhraseNotFound,
    CandidateNotFound,
    IoError,
    TakeNotFound,
    NotAMidiTake,
    MidiContentConflict,
    McpCancelled,
    McpBusy,
    McpUnauthorized,
    McpForbidden,
    McpReadOnly,
    McpUiControlDisabled,
    McpPathNotAllowed,
    McpOverwriteDenied,
    McpResourceLimit,
    SessionExpired,
    HumanEditWouldBeUndone,
    ProjectDirty,
    McpTargetRequired,
    McpTargetGone,
    McpUnsupportedInPlugin,
    McpHostCapabilityUnavailable,
    McpTargetLocked,
    ProjectInvalid,
    ProjectVersionTooNew,
    ModelUnavailable,
    BatchVariableUnresolved,
    OutputExists,
    ValidationFailed,
    InternalError,
    BatchSkipped,
    BatchFailed,
    BatchPartial,
    PreflightBlocked,
    PreflightIncomplete,
    RenderNotReady,
    ClipRenderNotScheduled,
    HistoryPositionInvalid,
    HistorySnapshotMissing,
    UnsupportedOutputFormat,
    ClippingUnverified,
    UserCurveTruncated,
}

impl McpErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RevisionConflict => "REVISION_CONFLICT",
            Self::IdempotencyConflict => "IDEMPOTENCY_CONFLICT",
            Self::InvalidArgument => "INVALID_ARGUMENT",
            Self::InvalidHierarchy => "INVALID_HIERARCHY",
            Self::TrackNotFound => "TRACK_NOT_FOUND",
            Self::ClipNotFound => "CLIP_NOT_FOUND",
            Self::ParamNotSupported => "PARAM_NOT_SUPPORTED",
            Self::ParamDisabled => "PARAM_DISABLED",
            Self::ParamBlockInvalid => "PARAM_BLOCK_INVALID",
            Self::AnalysisPending => "ANALYSIS_PENDING",
            Self::PitchUnavailable => "PITCH_UNAVAILABLE",
            Self::HistoryEmpty => "HISTORY_EMPTY",
            Self::EditorBusy => "EDITOR_BUSY",
            Self::ViewBusy => "VIEW_BUSY",
            Self::ViewUnavailable => "VIEW_UNAVAILABLE",
            Self::ViewUpdateFailed => "VIEW_UPDATE_FAILED",
            Self::SaveFailed => "SAVE_FAILED",
            Self::PreviewRenderFailed => "PREVIEW_RENDER_FAILED",
            Self::WaitTimeout => "WAIT_TIMEOUT",
            Self::SerializationFailed => "SERIALIZATION_FAILED",
            Self::EditorTaskFailed => "EDITOR_TASK_FAILED",
            Self::VoicebankSchemaInvalid => "VOICEBANK_SCHEMA_INVALID",
            Self::MediaHashMismatch => "MEDIA_HASH_MISMATCH",
            Self::MarkReferenceInvalid => "MARK_REFERENCE_INVALID",
            Self::ReviewRequired => "REVIEW_REQUIRED",
            Self::InsufficientPreroll => "INSUFFICIENT_PREROLL",
            Self::NoStableRegion => "NO_STABLE_REGION",
            Self::PlanStale => "PLAN_STALE",
            Self::PhraseNotFound => "PHRASE_NOT_FOUND",
            Self::CandidateNotFound => "CANDIDATE_NOT_FOUND",
            Self::IoError => "IO_ERROR",
            Self::TakeNotFound => "TAKE_NOT_FOUND",
            Self::NotAMidiTake => "NOT_A_MIDI_TAKE",
            Self::MidiContentConflict => "MIDI_CONTENT_CONFLICT",
            Self::McpCancelled => "MCP_CANCELLED",
            Self::McpBusy => "MCP_BUSY",
            Self::McpUnauthorized => "MCP_UNAUTHORIZED",
            Self::McpForbidden => "MCP_FORBIDDEN",
            Self::McpReadOnly => "MCP_READ_ONLY",
            Self::McpUiControlDisabled => "MCP_UI_CONTROL_DISABLED",
            Self::McpPathNotAllowed => "MCP_PATH_NOT_ALLOWED",
            Self::McpOverwriteDenied => "MCP_OVERWRITE_DENIED",
            Self::McpResourceLimit => "MCP_RESOURCE_LIMIT",
            Self::SessionExpired => "SESSION_EXPIRED",
            Self::HumanEditWouldBeUndone => "HUMAN_EDIT_WOULD_BE_UNDONE",
            Self::ProjectDirty => "PROJECT_DIRTY",
            Self::McpTargetRequired => "MCP_TARGET_REQUIRED",
            Self::McpTargetGone => "MCP_TARGET_GONE",
            Self::McpUnsupportedInPlugin => "MCP_UNSUPPORTED_IN_PLUGIN",
            Self::McpHostCapabilityUnavailable => "MCP_HOST_CAPABILITY_UNAVAILABLE",
            Self::McpTargetLocked => "MCP_TARGET_LOCKED",
            Self::ProjectInvalid => "PROJECT_INVALID",
            Self::ProjectVersionTooNew => "PROJECT_VERSION_TOO_NEW",
            Self::ModelUnavailable => "MODEL_UNAVAILABLE",
            Self::BatchVariableUnresolved => "BATCH_VARIABLE_UNRESOLVED",
            Self::OutputExists => "OUTPUT_EXISTS",
            Self::ValidationFailed => "VALIDATION_FAILED",
            Self::InternalError => "INTERNAL_ERROR",
            Self::BatchSkipped => "BATCH_SKIPPED",
            Self::BatchFailed => "BATCH_FAILED",
            Self::BatchPartial => "BATCH_PARTIAL",
            Self::PreflightBlocked => "PREFLIGHT_BLOCKED",
            Self::PreflightIncomplete => "PREFLIGHT_INCOMPLETE",
            Self::RenderNotReady => "RENDER_NOT_READY",
            Self::ClipRenderNotScheduled => "CLIP_RENDER_NOT_SCHEDULED",
            Self::HistoryPositionInvalid => "HISTORY_POSITION_INVALID",
            Self::HistorySnapshotMissing => "HISTORY_SNAPSHOT_MISSING",
            Self::UnsupportedOutputFormat => "UNSUPPORTED_OUTPUT_FORMAT",
            Self::ClippingUnverified => "CLIPPING_UNVERIFIED",
            Self::UserCurveTruncated => "USER_CURVE_TRUNCATED",
        }
    }
}

/// All positions are absolute project seconds; source positions are seconds from the file start.
/// Track IDs may refer to a `client_id` created earlier in the same atomic edit.
/// Provide either `expected_revision` (whole-project CAS) or `expected_scope`
/// (root-track scoped CAS for concurrent human-agent co-editing).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditRequest {
    /// Opaque project-wide version returned by `hfs_get_context` / `hfs_query`.
    #[serde(default)]
    pub expected_revision: Option<String>,
    /// Optional fine-grained concurrency token allowing concurrent human edits on other root tracks.
    #[serde(default)]
    pub expected_scope: Option<EditScope>,
    /// Retry the identical request with the same key after a lost response.
    pub idempotency_key: String,
    #[serde(default)]
    pub label: Option<String>,
    pub operations: Vec<Operation>,
}

/// Scoped optimistic concurrency token for real-time human-agent co-editing.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum EditScope {
    /// Batch only creates brand-new root tracks (plus child tracks, clips, and curves under them).
    /// Succeeds even if a human concurrently edits existing tracks, provided `tempo_revision` matches.
    IsolatedNewTracks { tempo_revision: String },
    /// Batch only mutates a single root track's subtree (tracks, clips, takes, curves, param blocks).
    /// Succeeds even if a human concurrently edits other root tracks, provided `track_revision` and
    /// `tempo_revision` both match.
    RootTrack {
        root_track_id: String,
        track_revision: String,
        tempo_revision: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    CreateTrack {
        client_id: String,
        name: String,
        parent_id: Option<String>,
        index: Option<usize>,
        /// Initial compose switch for the new track. Default false (same as PatchTrack).
        compose_enabled: Option<bool>,
        /// Initial mute state for the new track. Default false.
        muted: Option<bool>,
        /// Initial solo state for the new track. Default false.
        solo: Option<bool>,
        /// Initial track volume gain (0..=GAIN_MAX). Default 1.0.
        volume: Option<f32>,
        /// Initial track colour (hex string such as `#4f8ef7`). Default palette colour.
        color: Option<String>,
    },
    PatchTrack {
        track_id: String,
        patch: TrackPatch,
    },
    MoveTrack {
        track_id: String,
        parent_id: Option<String>,
        index: usize,
    },
    DuplicateTrack {
        track_id: String,
    },
    RemoveTrack {
        track_id: String,
    },
    ImportClip {
        client_id: String,
        track_id: String,
        path: String,
        start_sec: f64,
        source_start_sec: Option<f64>,
        length_sec: Option<f64>,
        playback_rate: Option<f32>,
        /// Optional placement-time normalization measured over the exact source window.
        #[serde(default)]
        normalize: Option<NormalizeSpec>,
    },
    /// Import Top-K ranked vocal candidates into a single Clip's Takes in one step.
    /// Candidate 0 becomes the active take; remaining candidates become alternative takes
    /// that the human can cycle through in-place with `T` / `Shift+T`.
    ImportCandidateTakes {
        client_id: String,
        track_id: String,
        start_sec: f64,
        candidates: Vec<CandidateTakeSpec>,
    },
    PatchClip {
        clip_id: String,
        patch: ClipPatch,
    },
    MoveClip {
        clip_id: String,
        track_id: Option<String>,
        start_sec: f64,
    },
    SplitClip {
        clip_id: String,
        at_sec: f64,
    },
    RemoveClip {
        clip_id: String,
    },
    SetActiveTake {
        clip_id: String,
        take_id: String,
    },
    RenameTake {
        clip_id: String,
        take_id: String,
        name: String,
    },
    DuplicateTake {
        clip_id: String,
        take_id: String,
    },
    RemoveTake {
        clip_id: String,
        take_id: String,
    },
    PackTakes {
        clip_ids: Vec<String>,
    },
    ExplodeTakes {
        clip_id: String,
    },
    DuplicateClips {
        clip_ids: Vec<String>,
        delta_sec: f64,
        /// Optional destination track for every copy (for example move a copy to
        /// a Harmony track). Omit to keep each copy on its source track.
        #[serde(default)]
        target_track_id: Option<String>,
    },
    GroupClips {
        clip_ids: Vec<String>,
        grouped: bool,
    },
    WriteCurve {
        /// Root track id that owns the parameter curve.
        track_id: String,
        /// Parameter id from hfs_get_edit_capabilities. Pitch values are MIDI semitones (1.0 = 100 cents).
        param: String,
        /// 0-based frame index. One frame = frame_period_ms (5 ms); frame i covers [i, i+1) x 5 ms.
        start_frame: u32,
        /// One value per frame. values.len() frames are written starting at start_frame. Frames outside this range are unchanged. Non-empty, at most 200000 frames.
        values: Vec<f32>,
    },
    RestoreCurve {
        track_id: String,
        param: String,
        start_frame: u32,
        frame_count: u32,
    },
    SetStatic {
        track_id: String,
        param: String,
        value: f64,
    },
    TransformCurve {
        track_id: String,
        param: String,
        start_sec: f64,
        end_sec: f64,
        transform: CurveTransform,
        /// For pitch: write every frame in the range, including unvoiced frames. Default false (only voiced frames are written).
        #[serde(default)]
        include_unvoiced: bool,
    },
    SetTempo {
        points: Vec<TempoPoint>,
        /// Seconds before the first complete bar (pickup / lead-in offset). Default 0.
        #[serde(default)]
        bar_offset_sec: Option<f64>,
        /// Beats in the pickup before the first complete bar. Default 0.
        #[serde(default)]
        pickup_beats: Option<f64>,
    },
    SetProjectLength {
        seconds: f64,
    },
    SetParamBlocks {
        track_id: String,
        layout: serde_json::Value,
    },
    /// Create a new MIDI take clip on an existing track.
    CreateMidiClip {
        client_id: String,
        track_id: String,
        start_sec: f64,
        length_sec: f64,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        notes: Vec<MidiNoteSpec>,
        #[serde(default)]
        expression: Vec<MidiExpressionEventSpec>,
        /// Presence enables this take as a pitch source with the given rules.
        #[serde(default)]
        pitch_source: Option<MidiPitchSourceOptionsSpec>,
    },
    /// Edit one MIDI take with an optimistic content-hash guard. All indices
    /// refer to the same normalized note snapshot that produced the hash.
    EditMidiTake {
        clip_id: String,
        #[serde(default)]
        take_id: Option<String>,
        expected_content_hash: String,
        ops: Vec<MidiEditOpSpec>,
    },
    /// Change the pitch-source switch/derivation rules (and optional note mask).
    SetMidiPitchSource {
        clip_id: String,
        #[serde(default)]
        take_id: Option<String>,
        expected_content_hash: String,
        #[serde(default)]
        enabled: Option<bool>,
        #[serde(default)]
        options: Option<MidiPitchSourceOptionsSpec>,
        #[serde(default)]
        keep_indices: Option<Vec<usize>>,
    },
    /// Quantize note starts/ends of one MIDI take (kernel `quantize_notes`).
    QuantizeMidiTake {
        clip_id: String,
        #[serde(default)]
        take_id: Option<String>,
        expected_content_hash: String,
        grid_sec: f64,
        target: MidiQuantizeTargetSpec,
        #[serde(default)]
        strength: Option<f64>,
        #[serde(default)]
        selection: Option<Vec<usize>>,
    },
    /// Transpose one MIDI take by chromatic semitones (kernel `transpose_notes`).
    TransposeMidiTake {
        clip_id: String,
        #[serde(default)]
        take_id: Option<String>,
        expected_content_hash: String,
        semitones: i32,
        #[serde(default)]
        selection: Option<Vec<usize>>,
    },
    /// Apply legato note-length shaping to one MIDI take (kernel `legato_notes`).
    LegatoMidiTake {
        clip_id: String,
        #[serde(default)]
        take_id: Option<String>,
        expected_content_hash: String,
        mode: MidiLegatoModeSpec,
        #[serde(default)]
        selection: Option<Vec<usize>>,
    },
    /// Import a Standard MIDI File as one or more real MIDI takes. All options map
    /// to the GUI importer; note times are normalized to take source-domain seconds.
    ImportMidiTake {
        client_id: String,
        path: String,
        track_id: String,
        start_sec: f64,
        #[serde(default)]
        track_indices: Vec<usize>,
        #[serde(default)]
        merge_tracks: Option<bool>,
        #[serde(default)]
        note_bpm_mode: Option<MidiNoteBpmModeSpec>,
        #[serde(default)]
        specified_bpm: Option<f64>,
        #[serde(default)]
        close_leading_gap: Option<bool>,
        /// Must be explicit: true marks the imported take as a pitch source; false
        /// imports data only. The GUI's implicit default is deliberately not used.
        as_pitch_source: bool,
        #[serde(default)]
        name: Option<String>,
    },
    /// Replace an existing MIDI take's content from a .mid file using a content-hash CAS.
    ReplaceMidiTake {
        clip_id: String,
        #[serde(default)]
        take_id: Option<String>,
        expected_content_hash: String,
        path: String,
        #[serde(default)]
        track_indices: Vec<usize>,
        #[serde(default)]
        merge_tracks: Option<bool>,
        #[serde(default)]
        note_bpm_mode: Option<MidiNoteBpmModeSpec>,
        #[serde(default)]
        specified_bpm: Option<f64>,
        #[serde(default)]
        close_leading_gap: Option<bool>,
        #[serde(default)]
        name: Option<String>,
    },
    /// Change MIDI audition monitoring only; never changes rendered audio.
    SetMidiPreview {
        clip_id: String,
        #[serde(default)]
        take_id: Option<String>,
        enabled: bool,
        #[serde(default)]
        gain_db: Option<f32>,
        #[serde(default)]
        timbre: Option<MidiPreviewTimbreSpec>,
        #[serde(default)]
        polyphony: Option<u16>,
        #[serde(default)]
        channels: Option<u16>,
    },
    /// Attach a source MIDI take as the target clip's pitch source in one undo step.
    AttachMidiPitchSource {
        clip_id: String,
        source_clip_id: String,
        #[serde(default)]
        take_id: Option<String>,
        #[serde(default)]
        options: Option<MidiPitchSourceOptionsSpec>,
    },
    /// Bake a pitch source into a new clip (optionally on a new track).
    BakeMidiPitchSource {
        source_clip_id: String,
        #[serde(default)]
        take_id: Option<String>,
        expected_content_hash: String,
        #[serde(default)]
        target: Option<MidiBakeTargetSpec>,
        #[serde(default)]
        name: Option<String>,
    },
    /// Glue two or more clips on one track into one baked clip.
    GlueClips {
        clip_ids: Vec<String>,
    },
    /// Close gaps on one track at/after from_sec using the App's move-linked setting.
    CloseTrackGaps {
        track_id: String,
        from_sec: f64,
    },
    /// Replace the source media path of selected clips.
    ReplaceClipSource {
        clip_ids: Vec<String>,
        new_source_path: String,
        #[serde(default)]
        replace_same_source: Option<bool>,
    },
    /// Flip one Take's playback direction without touching other Takes.
    SetClipTakeReversed {
        clip_id: String,
        take_id: String,
        reversed: bool,
    },
    /// Set one Take's channel conditioning: 0 normal, 1 swap, 2 mono mix,
    /// 3 mono left, 4 mono right.
    SetClipTakeChannelMode {
        clip_id: String,
        take_id: String,
        channel_mode: i32,
    },
    /// Detect and remove silence from selected clips with the same detector as the GUI.
    RemoveClipSilence {
        clip_ids: Vec<String>,
        #[serde(default)]
        options: SilenceRemovalOptionsSpec,
    },
    /// Scan selected/all clips for fake stereo with the same detector as the GUI.
    /// dry_run=true only reports; otherwise matching Takes are folded to mono mix.
    ScanFakeStereo {
        #[serde(default)]
        clip_ids: Option<Vec<String>>,
        #[serde(default)]
        dry_run: Option<bool>,
    },
    /// Split a merged MIDI Take back into its source-file tracks. The first
    /// selected track keeps the original clip's track; additional tracks become
    /// new root tracks.
    SplitMidiClipTracks {
        clip_id: String,
        #[serde(default)]
        track_indices: Vec<usize>,
    },
    /// Apply a previously planned syllable arrangement atomically. The plan must
    /// still match its library revision and the current project version.
    ApplySyllablePlan {
        plan_id: String,
        library_revision: String,
    },
    /// Apply a project- and media-bound loose WAV plan.
    ApplyArrangementPlan {
        plan_id: String,
    },
}

/// Optional silence-removal settings. Omitted fields use the surface defaults:
/// the App reuses its last-used detector settings, while headless defaults to a
/// deterministic `rms` detector (never the GUI's last `note_blocks` choice).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SilenceRemovalOptionsSpec {
    /// "rms" | "peak" | "note_blocks". Omitted = the surface default (headless: "rms").
    /// `note_blocks` requires generated note blocks and fails with `PREFLIGHT_BLOCKED`
    /// when they are missing; it never silently falls back to an audio detector.
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub threshold_db: Option<f64>,
    #[serde(default)]
    pub adaptive: Option<bool>,
    #[serde(default)]
    pub min_silence_ms: Option<f64>,
    #[serde(default)]
    pub min_sound_ms: Option<f64>,
    #[serde(default)]
    pub padding_ms: Option<f64>,
    #[serde(default)]
    pub cut_fade_ms: Option<f64>,
    /// "close" (default) | "keep" | "split".
    #[serde(default)]
    pub action: Option<String>,
    #[serde(default)]
    pub delete_silent_clips: Option<bool>,
    #[serde(default)]
    pub sync_all_takes: Option<bool>,
}

/// One MIDI note in a take. Times are take source-domain seconds (not project seconds).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MidiNoteSpec {
    pub start_sec: f64,
    pub end_sec: f64,
    /// MIDI note number 0..=127; fractional values are allowed.
    pub note: f32,
    pub velocity: u8,
    pub channel: u8,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub release_velocity: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MidiNoteUpdateSpec {
    pub index: usize,
    pub note: MidiNoteSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MidiExpressionEventSpec {
    /// Take source-domain seconds.
    pub time_sec: f64,
    pub kind: MidiExpressionKindSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MidiExpressionKindSpec {
    ControlChange {
        channel: u8,
        controller: u8,
        value: u8,
    },
    PitchBend {
        channel: u8,
        value: i16,
    },
    ProgramChange {
        channel: u8,
        program: u8,
    },
    ChannelAftertouch {
        channel: u8,
        value: u8,
    },
    PolyAftertouch {
        channel: u8,
        key: u8,
        value: u8,
    },
    SysEx {
        data: Vec<u8>,
    },
    Meta {
        kind: u8,
        data: Vec<u8>,
    },
    Raw {
        data: Vec<u8>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MidiEditOpSpec {
    InsertNotes {
        notes: Vec<MidiNoteSpec>,
    },
    RemoveNotes {
        indices: Vec<usize>,
    },
    UpdateNotes {
        updates: Vec<MidiNoteUpdateSpec>,
    },
    ReplaceNotes {
        notes: Vec<MidiNoteSpec>,
    },
    SetExpression {
        expression: Vec<MidiExpressionEventSpec>,
    },
    SetLength {
        length_sec: f64,
    },
    SetName {
        name: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MidiFlattenModeSpec {
    Highest,
    Lowest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MidiQuantizeTargetSpec {
    Start,
    End,
    Both,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum MidiLegatoModeSpec {
    NextNote,
    NextNoteOverlap { overlap_sec: f64 },
    FixedLength { length_sec: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MidiNoteBpmModeSpec {
    /// Keep the file's own tempo map (no scaling).
    Midi,
    /// Scale note/event times from the file's initial BPM to the project BPM.
    Project,
    /// Scale note/event times to an explicit BPM.
    Specified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MidiPreviewTimbreSpec {
    Triangle,
    Saw,
    SoftSine,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MidiBakeTargetSpec {
    SameTrack,
    NewTrackAbove,
    NewTrackBelow,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MidiPitchSourceOptionsSpec {
    /// Bit i enables channel i; 0xFFFF is all channels.
    pub channels: u16,
    pub flatten: MidiFlattenModeSpec,
    pub fill_gaps: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CandidateTakeSpec {
    pub name: Option<String>,
    pub path: String,
    pub source_start_sec: Option<f64>,
    pub length_sec: Option<f64>,
    pub playback_rate: Option<f32>,
    pub gain: Option<f32>,
    /// Optional per-candidate placement-time normalization.
    #[serde(default)]
    pub normalize: Option<NormalizeSpec>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrackPatch {
    pub name: Option<String>,
    pub color: Option<String>,
    pub muted: Option<bool>,
    pub solo: Option<bool>,
    pub volume: Option<f32>,
    pub compose_enabled: Option<bool>,
    /// Use an algorithm ID returned by `hfs_get_edit_capabilities`. Omit to keep App settings.
    pub algorithm: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClipPatch {
    pub name: Option<String>,
    pub start_sec: Option<f64>,
    pub length_sec: Option<f64>,
    pub source_start_sec: Option<f64>,
    pub playback_rate: Option<f32>,
    pub gain: Option<f32>,
    pub item_gain: Option<f32>,
    pub muted: Option<bool>,
    pub reversed: Option<bool>,
    pub loop_enabled: Option<bool>,
    pub color: Option<String>,
    pub fade_in_sec: Option<f64>,
    pub fade_out_sec: Option<f64>,
    pub fade_in_shape: Option<f64>,
    pub fade_out_shape: Option<f64>,
    pub fade_in_dir: Option<f64>,
    pub fade_out_dir: Option<f64>,
    pub auto_fade_in_sec: Option<f64>,
    pub auto_fade_out_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum CurveTransform {
    Set {
        value: f32,
    },
    Ramp {
        from: f32,
        to: f32,
    },
    /// Smooth zero-slope cubic S-curve (`3t^2 - 2t^3`) transition for natural portamento/envelopes.
    HermiteTransition {
        from: f32,
        to: f32,
    },
    /// Draw a compact multi-anchor contour. Segments ease smoothly by default.
    /// The first and last points must match the operation's start and end times.
    Contour {
        points: Vec<CurveAnchor>,
    },
    Shift {
        amount: f32,
    },
    /// Pitch only: shift the source contour's voiced median onto `target_midi`.
    ShiftToNote {
        target_midi: f32,
    },
    /// Pitch only: flatten reliable voiced samples; unvoiced samples remain unedited.
    FlattenToNote {
        target_midi: f32,
    },
    /// Add sinusoidal vibrato modulation with optional attack/release fade envelope onto existing contour.
    Vibrato {
        /// Vibrato frequency in Hz (`0.1`..=`30`).
        rate_hz: f32,
        /// Modulation depth in the parameter's native unit. For `pitch` this is
        /// MIDI semitones (`1.0` = 100 cents), range `0`..=`12` (±1200 cents,
        /// matching the UI); other parameters keep `0`..=`2400`.
        depth: f32,
        /// Initial phase in degrees.
        phase_deg: Option<f32>,
        /// Attack fade-in in seconds; omitted means no envelope.
        attack_sec: Option<f32>,
        /// Release fade-out in seconds; omitted means no envelope.
        release_sec: Option<f32>,
    },
    /// Symmetric moving-average de-jitter smoothing (`window_frames` in `1..=201`).
    Smooth {
        window_frames: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CurveAnchor {
    /// Absolute project time in seconds.
    pub time_sec: f64,
    /// Value in the parameter's unit, such as MIDI semitones for pitch.
    pub value: f32,
    /// Interpolation to the next anchor. Omission selects `smooth_step`.
    pub shape_to_next: Option<CurveSegmentShape>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CurveSegmentShape {
    Linear,
    SmoothStep,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TempoScaleSpec {
    pub key: Option<String>,
    pub name: Option<String>,
    /// Scale pitch classes (`0..=11`).
    pub notes: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TempoPoint {
    pub position_sec: f64,
    pub bpm: f64,
    pub numerator: Option<u32>,
    pub denominator: Option<u32>,
    /// Musical scale override at this tempo point. When omitted (and `clear_scale != Some(true)`),
    /// an existing scale override at the same `position_sec` is preserved.
    #[serde(default)]
    pub scale: Option<TempoScaleSpec>,
    /// Set to `true` to explicitly clear an existing scale override at this tempo point.
    #[serde(default)]
    pub clear_scale: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QueryKind {
    Timeline,
    BeatPosition,
    Tracks,
    Clips,
    Curve,
    Static,
    ParamBlocks,
    Settings,
    Playback,
    History,
    Render,
    Notebook,
    Ledger,
    /// Voicebank phrase/pitch inspection for P1 agent workflows.
    Phrases,
    /// MIDI take metadata, pitch-source rules and event counts.
    MidiTake,
    /// One page of notes from a MIDI take.
    MidiNotes,
    /// One page of CC / pitch-bend / other expression events from a MIDI take.
    MidiExpression,
    /// Read-only summary of a Standard MIDI File (tracks, notes, time range, tempo map).
    MidiFile,
}

impl QueryKind {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Timeline => "timeline",
            Self::BeatPosition => "beat_position",
            Self::Tracks => "tracks",
            Self::Clips => "clips",
            Self::Curve => "curve",
            Self::Static => "static",
            Self::ParamBlocks => "param_blocks",
            Self::Settings => "settings",
            Self::Playback => "playback",
            Self::History => "history",
            Self::Render => "render",
            Self::Notebook => "notebook",
            Self::Ledger => "ledger",
            Self::Phrases => "phrases",
            Self::MidiTake => "midi_take",
            Self::MidiNotes => "midi_notes",
            Self::MidiExpression => "midi_expression",
            Self::MidiFile => "midi_file",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryRequest {
    pub kind: QueryKind,
    /// Required for `curve`, `static` and `param_blocks`; may be a root or child track ID
    /// (child virtual parameters use their own synthetic parameter ID). Canonical spelling;
    /// for root tracks `root_track_id` is accepted as an alias when this field is omitted.
    pub track_id: Option<String>,
    pub clip_id: Option<String>,
    /// `kind=midi_take|midi_notes|midi_expression`: take selector; omit to use the active take.
    #[serde(default)]
    pub take_id: Option<String>,
    /// `kind=midi_file`: absolute path to a local .mid / .midi file.
    #[serde(default)]
    pub path: Option<String>,
    pub param: Option<String>,
    pub start_frame: Option<u32>,
    pub frame_count: Option<u32>,
    pub offset: Option<usize>,
    pub limit: Option<usize>,
    #[serde(default)]
    pub library_id: Option<String>,
    #[serde(default)]
    pub phrase_ids: Option<Vec<String>>,
    /// Root track for `kind=phrases` checks (also used by `hfs_wait_ready`).
    /// For `kind=curve`/`static`/`param_blocks` it is accepted as an alias for `track_id`
    /// when `track_id` is omitted (root tracks only).
    #[serde(default)]
    pub root_track_id: Option<String>,
    #[serde(default)]
    pub project_start_sec: Option<f64>,
    #[serde(default)]
    pub project_end_sec: Option<f64>,
    #[serde(default)]
    pub reference_track_id: Option<String>,
    /// `kind=clips` only: `true` opts in to the legacy inline `waveform_preview` float
    /// array (large). Default/`false` returns local waveform file addresses instead.
    #[serde(default)]
    pub include_waveform: Option<bool>,
    /// `kind=clips` only: project each clip to `id` plus these field names.
    /// Omission preserves the legacy full clip object. Unknown fields are rejected.
    #[serde(default)]
    pub fields: Option<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TargetRequest {
    pub track_id: Option<String>,
    /// Return a compact first-look summary (track count, algorithms, parameter names)
    /// instead of the full contract payload. Omitted = full payload for compatibility.
    #[serde(default)]
    pub summary: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HistoryRequest {
    pub expected_revision: String,
    /// Undo or redo one step. Provide exactly one of `action` or `position`.
    #[serde(default)]
    pub action: Option<HistoryAction>,
    /// Absolute history position from `hfs_query kind=history` (0-based state
    /// index). Provide exactly one of `action` or `position`.
    #[serde(default)]
    pub position: Option<usize>,
    /// Agent undo/redo is limited to Agent-created steps by default. Set true only
    /// after the user has explicitly confirmed undoing human/import history.
    #[serde(default)]
    pub allow_human_undo: Option<bool>,
}
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HistoryAction {
    Undo,
    Redo,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TransportRequest {
    pub action: TransportAction,
    pub position_sec: Option<f64>,
}
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TransportAction {
    Play,
    Stop,
    Seek,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaveRequest {
    pub expected_revision: String,
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SettingsRequest {
    pub change: SettingsChange,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum SettingsChange {
    Read,
    /// Both override fields are the complete desired project override; `null` means inherit App defaults.
    SetProjectStretch {
        expected_revision: String,
        algorithm_override: Option<StretchAlgorithm>,
        hifigan_mel_stretch_override: Option<bool>,
    },
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StretchAlgorithm {
    Signalsmith,
    Soundtouch,
    Linear,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ViewRequest {
    /// Omit all fields to read the active editor view. This changes selection/view only, never audio.
    pub selected_track_id: Option<String>,
    pub selected_clip_id: Option<String>,
    pub active_param: Option<String>,
    pub reference_root_track_ids: Option<Vec<String>>,
    pub tool_mode: Option<ViewTool>,
    /// Optional time-range focus (`[focus_start_sec, focus_end_sec]`) to pan/zoom the GUI viewport onto a phrase.
    #[serde(default)]
    pub focus_start_sec: Option<f64>,
    #[serde(default)]
    pub focus_end_sec: Option<f64>,
    /// When `true` alongside `focus_start_sec`, also moves the transport playhead to `focus_start_sec`.
    #[serde(default)]
    pub seek_playhead: Option<bool>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ViewTool {
    Select,
    Draw,
    Line,
    Vibrato,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WaitTarget {
    #[serde(alias = "pitch-analysis")]
    PitchAnalysis,
    #[serde(alias = "clip-render")]
    ClipRender,
    #[serde(alias = "gui-view")]
    GuiView,
}

/// Server-side readiness barrier replacing blind client sleep/polling loops.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WaitRequest {
    pub targets: Vec<WaitTarget>,
    #[serde(default)]
    pub track_ids: Option<Vec<String>>,
    #[serde(default)]
    pub clip_ids: Option<Vec<String>>,
    /// When `true` (default), proactively schedules pitch analysis on requested root tracks if missing.
    #[serde(default)]
    pub trigger_analysis: Option<bool>,
    /// Bounded wait timeout in milliseconds (`0..=30000`, default `5000`).
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub library_id: Option<String>,
    #[serde(default)]
    pub phrase_ids: Option<Vec<String>>,
    #[serde(default)]
    pub root_track_id: Option<String>,
    #[serde(default)]
    pub project_start_sec: Option<f64>,
    #[serde(default)]
    pub project_end_sec: Option<f64>,
    #[serde(default)]
    pub reference_track_id: Option<String>,
}

/// Bounded offline mixdown & deterministic acoustic QA self-check for Agents.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreviewWorkspace {
    /// Absolute local directory that receives a fresh server-named job folder
    /// containing the WAV files and `manifest.json`.
    pub directory: String,
    /// Optional caller tag recorded in the manifest and job folder name.
    #[serde(default)]
    pub request_id: Option<String>,
    /// Concatenate all compare groups (in request order) into `reel.wav`,
    /// separated by 250 ms of silence.
    #[serde(default)]
    pub reel: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RenderPreviewRequest {
    pub start_sec: f64,
    pub end_sec: f64,
    /// Optional project revision guard: refuse to render a stale snapshot.
    #[serde(default)]
    pub expected_revision: Option<String>,
    /// Optional subset of tracks (root or child) to solo-isolate in an offscreen snapshot.
    #[serde(default)]
    pub track_ids: Option<Vec<String>>,
    /// Explicit track selection policy (all / audible). Overrides `track_ids`.
    #[serde(default)]
    pub track_selection: Option<TrackSelectionSpec>,
    /// Output sample rate (`8000..=96000`, default `44100`).
    #[serde(default)]
    pub sample_rate: Option<u32>,
    /// Whether to apply vocal synthesis / pitch curves (`true` by default; `false` renders dry arrangement).
    #[serde(default)]
    pub apply_pitch_edit: Option<bool>,
    /// Optional absolute `.wav` path to save the rendered preview (local file).
    #[serde(default)]
    pub output_wav_path: Option<String>,
    /// Deprecated and ignored: previews are always written to a local WAV file.
    /// No base64/audio content block is transferred through MCP.
    #[serde(default)]
    pub include_audio: Option<bool>,
    /// Optional per-request workspace output. Mutually exclusive with
    /// `output_wav_path`; omitted uses the MCP session workspace (or its
    /// local temporary fallback).
    #[serde(default)]
    pub workspace: Option<PreviewWorkspace>,
    /// Must be `true` to replace an existing `.wav` file at `output_wav_path`.
    #[serde(default)]
    pub overwrite: Option<bool>,
    /// Include the same lightweight MIDI monitor synth used by App audition in
    /// this offline preview. Default false; it never changes the project or export.
    #[serde(default)]
    pub include_midi_monitor: Option<bool>,
}

/// Human-in-the-loop collaboration via the project's built-in Markdown Notebook.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NotebookRequest {
    pub action: NotebookAction,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NotebookAction {
    Read,
    /// Atomically insert or replace a fenced `<!-- hfs-agent:start:<section_id> -->` section
    /// inside the project notebook without clobbering human notes outside that section.
    UpsertAgentSection {
        #[serde(default)]
        expected_revision: Option<String>,
        section_id: String,
        title: String,
        markdown_body: String,
    },
    RemoveAgentSection {
        #[serde(default)]
        expected_revision: Option<String>,
        section_id: String,
    },
}

/// Open and validate a v1 voicebank manifest (`voicebank.json`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoicebankOpenRequest {
    pub manifest_path: String,
    /// Validate only; do not retain the loaded library in the session registry.
    #[serde(default)]
    pub validate_only: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VoicebankQueryKind {
    Phrase,
    Syllable,
    Vowel,
    Onset,
    Transition,
    CrossSyllableVc,
    IntraSyllableVc,
    Vv,
}

/// Search loaded v1 voicebank phrases/syllables/transitions by pronunciation,
/// context, pitch range, duration, tags and review state.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoicebankQueryRequest {
    pub library_id: String,
    #[serde(default)]
    pub phrase_id: Option<String>,
    #[serde(default)]
    pub reading: Option<String>,
    #[serde(default)]
    pub vowel: Option<String>,
    #[serde(default)]
    pub kind: Option<VoicebankQueryKind>,
    #[serde(default)]
    pub previous: Option<String>,
    #[serde(default)]
    pub next: Option<String>,
    #[serde(default)]
    pub pitch_min_midi: Option<f32>,
    #[serde(default)]
    pub pitch_max_midi: Option<f32>,
    #[serde(default)]
    pub duration_min_sec: Option<f64>,
    #[serde(default)]
    pub duration_max_sec: Option<f64>,
    #[serde(default)]
    pub tags: Option<Vec<String>>,
    #[serde(default)]
    pub target_pitch_midi: Option<f32>,
    #[serde(default)]
    pub target_duration_sec: Option<f64>,
    #[serde(default)]
    pub allow_unconfirmed_auto: Option<bool>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub offset: Option<usize>,
}

/// Per-side seam/fade override. `fade_sec` and `shape` set both sides; the
/// explicit `fade_in_*` / `fade_out_*` fields take precedence for their side.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanSeamOverride {
    #[serde(default)]
    pub fade_sec: Option<f64>,
    #[serde(default)]
    pub fade_in_sec: Option<f64>,
    #[serde(default)]
    pub fade_out_sec: Option<f64>,
    /// Clip fade shape (1.0 is the native linear shape).
    #[serde(default)]
    pub shape: Option<f64>,
    #[serde(default)]
    pub fade_in_shape: Option<f64>,
    #[serde(default)]
    pub fade_out_shape: Option<f64>,
}

/// Independent seam overrides for a planned unit.
///
/// `left`/`right` address the outer unit edges, role fields override every side
/// of that part role, and apply order is: unit outer fades → left/right → role.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SyllablePlanSeams {
    #[serde(default)]
    pub left: Option<PlanSeamOverride>,
    #[serde(default)]
    pub right: Option<PlanSeamOverride>,
    #[serde(default)]
    pub head: Option<PlanSeamOverride>,
    #[serde(default)]
    pub vowel: Option<PlanSeamOverride>,
    #[serde(default)]
    pub tail: Option<PlanSeamOverride>,
    #[serde(default)]
    pub transition: Option<PlanSeamOverride>,
    /// Left-neighbour VC bridge part used by `mode = cvvc`.
    #[serde(default)]
    pub vc: Option<PlanSeamOverride>,
}

/// One clip chosen by the caller. All windows are half-open seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoiceFragment {
    /// Defaults to the unit candidate. Use another candidate for a cross-sample cut.
    pub candidate_id: Option<String>,
    pub source_window_sec: [f64; 2],
    /// Absolute onset, or omit to follow the preceding fragment/unit.
    pub start_sec: Option<f64>,
    /// Signed separation from previous end: positive gap, zero abut, negative overlap.
    pub gap_sec: Option<f64>,
    pub playback_rate: Option<f64>,
    pub name: Option<String>,
    pub gain: Option<f64>,
    pub fade_in_sec: Option<f64>,
    pub fade_out_sec: Option<f64>,
    pub fade_in_shape: Option<f64>,
    pub fade_out_shape: Option<f64>,
}

/// One clip chosen by the caller. All windows are half-open seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrangementFragment {
    /// Absolute path to a local decodable audio file (WAV / FLAC / OGG / MP3).
    /// Source windows use seconds within this file.
    pub path: String,
    pub source_window_sec: [f64; 2],
    /// Absolute onset, or omit to follow the preceding fragment/unit.
    pub start_sec: Option<f64>,
    /// Signed separation from previous end: positive gap, zero abut, negative overlap.
    pub gap_sec: Option<f64>,
    pub playback_rate: Option<f64>,
    pub name: Option<String>,
    pub gain: Option<f64>,
    pub fade_in_sec: Option<f64>,
    pub fade_out_sec: Option<f64>,
    pub fade_in_shape: Option<f64>,
    pub fade_out_shape: Option<f64>,
}

/// Explicit cuts sharing normalization and optional root-track automation.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ArrangementUnit {
    pub unit_id: String,
    pub fragments: Vec<ArrangementFragment>,
    /// Defaults to the earliest cut. The end is inferred from the last edge.
    pub anchor_sec: Option<f64>,
    pub end_sec: Option<f64>,
    pub gain: Option<f32>,
    pub normalize: Option<NormalizeSpec>,
    pub target_pitch_midi: Option<f32>,
    pub pitch_contour: Option<Vec<CurveAnchor>>,
    pub expression: Option<std::collections::BTreeMap<String, Vec<CurveAnchor>>>,
}

/// Read-only plan for loose WAVs, independent of voicebank metadata.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanArrangementRequest {
    pub root_track_id: String,
    pub expected_revision: Option<String>,
    pub expected_scope: Option<EditScope>,
    pub append_from_plan_id: Option<String>,
    pub replace: Option<PlanReplaceRequest>,
    pub units: Vec<ArrangementUnit>,
}

/// One target syllable/segment in a read-only arrangement plan.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SyllablePlanUnit {
    /// Explicit media cuts. No phonetic splitting, automatic fades or stretching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragments: Option<Vec<crate::contract::VoiceFragment>>,
    /// Per-parameter contours on this unit's root track, in absolute project seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expression: Option<std::collections::BTreeMap<String, Vec<crate::contract::CurveAnchor>>>,

    pub unit_id: String,
    pub candidate_id: String,
    /// Optional display text for this unit (for example the exact lyric
    /// syllable). Echoed in the plan for audit and never used to choose or
    /// validate a candidate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lyric: Option<String>,
    /// Project-time vowel anchor (`A`).
    /// Required for new placements; optional on `replace` where the server
    /// reuses the geometry bound to the applied source plan.
    #[serde(default)]
    pub anchor_sec: Option<f64>,
    /// Project-time release end (`E`).
    /// Required for new placements; optional on `replace`.
    #[serde(default)]
    pub end_sec: Option<f64>,
    #[serde(default)]
    pub stable_vowel_region_sec: Option<[f64; 2]>,
    #[serde(default)]
    pub transition: Option<String>,
    /// Planning mode: `cv` (default), `vcv`, or `cvvc`.
    #[serde(default)]
    pub mode: Option<PlanSyllableMode>,
    /// Previous nucleus label required by `vcv` / `cvvc`.
    #[serde(default)]
    pub previous_vowel: Option<String>,
    /// Canonical transition candidate ID used by `vcv` / `cvvc`; for `cvvc`
    /// it may come from another phrase (cross-phrase VC).
    #[serde(default)]
    pub transition_candidate_id: Option<String>,
    #[serde(default)]
    pub fade_sec: Option<f64>,
    /// Independent outer (left) fade. Overrides `fade_sec` for the left edge.
    #[serde(default)]
    pub fade_in_sec: Option<f64>,
    /// Independent outer (right) fade. Overrides `fade_sec` for the right edge.
    #[serde(default)]
    pub fade_out_sec: Option<f64>,
    /// Per-edge/per-role seam overrides.
    #[serde(default)]
    pub seams: Option<SyllablePlanSeams>,
    /// Complete F0 control-point contour in absolute project seconds. First and
    /// last point must match the unit main window boundaries. Mutually exclusive
    /// with `target_pitch_midi`.
    #[serde(default)]
    pub pitch_contour: Option<Vec<CurveAnchor>>,
    /// Optional placement-time normalization. In a plan it is computed once per
    /// unit over the union of that unit's part source windows (the whole syllable,
    /// e.g. k/a as one sound) and shared by all its parts.
    #[serde(default)]
    pub normalize: Option<NormalizeSpec>,
    #[serde(default)]
    pub gain: Option<f32>,
    #[serde(default)]
    pub target_pitch_midi: Option<f32>,
}

/// Replace one or more already-applied planned units while keeping their
/// anchor/end geometry and every other clip/curve in the project.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanReplaceRequest {
    /// Plan id that was successfully applied and whose server-side unit → part
    /// → clip/take binding is authoritative.
    pub source_plan_id: String,
    /// Applied unit ids to regenerate. `units` in the same request must contain
    /// exactly these unit ids (typically with a new `candidate_id`).
    pub unit_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanSyllablesRequest {
    /// Reuse the complete uncommitted prefix from a compatible plan.
    #[serde(default)]
    pub append_from_plan_id: Option<String>,
    pub library_id: String,
    pub library_revision: String,
    pub root_track_id: String,
    #[serde(default)]
    pub expected_revision: Option<String>,
    #[serde(default)]
    pub expected_scope: Option<EditScope>,
    /// Trial plans allow auto_draft only when explicitly enabled (default false).
    #[serde(default)]
    pub allow_unconfirmed_auto: Option<bool>,
    /// Regenerate applied units by server-side binding instead of client-side
    /// query-array indexes. Only plans applied in this MCP session are accepted.
    #[serde(default)]
    pub replace: Option<PlanReplaceRequest>,
    pub units: Vec<SyllablePlanUnit>,
}

/// How a typed reference-pitch plan derives its target values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReferencePitchMatchMode {
    /// Copy the reference's effective pitch frame-by-frame wherever both
    /// tracks are voiced in the requested window (including its vibrato).
    Contour,
    /// Shift each contiguous voiced target run by one offset so its median
    /// matches the reference median on the same run, keeping the target's
    /// own internal shape (including its vibrato).
    Center,
}

/// Build a read-only, auditable pitch-curve plan that matches a reference
/// track inside one frame-aligned window. No project state is changed.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanReferencePitchRequest {
    /// Root track that owns the pitch curve to change.
    pub target_track_id: String,
    /// Root track whose current effective pitch curve is the reference.
    pub reference_track_id: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub mode: ReferencePitchMatchMode,
    /// Acceptance tolerance in cents used for the plan's difference report.
    /// Defaults to 1.0 cent; it never clamps or rounds written values.
    #[serde(default)]
    pub tolerance_cents: Option<f32>,
    /// Optional project revision guard: refuse to plan against a stale snapshot.
    #[serde(default)]
    pub expected_revision: Option<String>,
}

/// Semantic role of one compare-preview group inside an audition packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AuditionVersionRole {
    Reference,
    Existing,
    Candidate,
}

/// Optional caller-supplied context for the `audition_packet` object returned
/// by `hfs_compare_preview`. These fields are a report, not proof: the Agent
/// marks what it actually listened to and what still needs a human.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AuditionPacketRequest {
    /// Short factual description of what changed between versions.
    #[serde(default)]
    pub change_summary: Option<String>,
    /// Caller-asserted things that remain unchanged (for example "tracks
    /// outside the window", "reference track", "source media").
    #[serde(default)]
    pub unchanged: Vec<String>,
    /// Caller report: at least one returned local WAV was opened and listened to.
    #[serde(default)]
    pub heard_by_agent: Option<bool>,
    /// Group ids the Agent reports actually listening to.
    #[serde(default)]
    pub heard_group_ids: Option<Vec<String>>,
    /// Group ids that still require human judgment.
    #[serde(default)]
    pub needs_human_group_ids: Option<Vec<String>>,
    #[serde(default)]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparePreviewGroup {
    pub group_id: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub track_ids: Option<Vec<String>>,
    #[serde(default)]
    pub plan_id: Option<String>,
    /// Role used by the response's audition packet. When omitted, the role is
    /// inferred from group_id (reference / existing / candidate) or other.
    #[serde(default)]
    pub role: Option<AuditionVersionRole>,
}

/// Render reference / existing / candidate versions against the same frozen
/// snapshot and project time origin for like-for-like listening.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComparePreviewRequest {
    pub start_sec: f64,
    pub end_sec: f64,
    /// Optional project revision guard: refuse to render a stale snapshot.
    #[serde(default)]
    pub expected_revision: Option<String>,
    #[serde(default)]
    pub padding_before_sec: Option<f64>,
    #[serde(default)]
    pub padding_after_sec: Option<f64>,
    #[serde(default)]
    pub reference_track_ids: Option<Vec<String>>,
    #[serde(default)]
    pub existing_track_ids: Option<Vec<String>>,
    #[serde(default)]
    pub groups: Vec<ComparePreviewGroup>,
    #[serde(default)]
    pub plan_id: Option<String>,
    #[serde(default)]
    pub loudness_match: Option<bool>,
    #[serde(default)]
    pub sample_rate: Option<u32>,
    #[serde(default)]
    pub include_audio: Option<bool>,
    #[serde(default)]
    pub output_wav_path: Option<String>,
    /// Optional per-request workspace output (fresh job folder + manifest).
    /// Mutually exclusive with `output_wav_path`.
    #[serde(default)]
    pub workspace: Option<PreviewWorkspace>,
    #[serde(default)]
    pub overwrite: Option<bool>,
    /// Optional context for the response's `audition_packet` object. The packet
    /// itself is always returned; these fields only annotate the caller report.
    #[serde(default)]
    pub audition_packet: Option<AuditionPacketRequest>,
}

/// Explicit track selection policy shared by export and preview requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrackSelectionScope {
    /// Use the request's explicit `track_ids` list (as before).
    #[default]
    Ids,
    /// Every root track that owns at least one clip.
    All,
    /// Root tracks that are audible after mute/solo rules.
    Audible,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, Default)]
#[serde(deny_unknown_fields)]
pub struct TrackSelectionSpec {
    #[serde(default)]
    pub scope: TrackSelectionScope,
    /// Include tracks that mute/solo rules would silence. Default false.
    #[serde(default)]
    pub include_muted: Option<bool>,
}

/// Fixed-snapshot long audio export for P2 voicebank/arrangement delivery.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportAudioRequest {
    /// Absolute output `.wav` path for the selected-track mix.
    pub output_path: String,
    pub start_sec: f64,
    pub end_sec: f64,
    /// Explicit track set; reference/unselected tracks are never included.
    /// Optional when `track_selection` selects `all` or `audible`.
    #[serde(default)]
    pub track_ids: Vec<String>,
    #[serde(default)]
    pub split_tracks_dir: Option<String>,
    #[serde(default)]
    pub sample_rate: Option<u32>,
    #[serde(default)]
    pub apply_pitch_edit: Option<bool>,
    #[serde(default)]
    pub overwrite: Option<bool>,
    /// Copy all selected media into this absolute directory (for project handoff).
    #[serde(default)]
    pub collect_media_dir: Option<String>,
    /// Optional expected project revision; mismatch refuses export with old snapshot.
    #[serde(default)]
    pub expected_revision: Option<String>,
    /// Optional voicebank target phrases used to report the final word.
    #[serde(default)]
    pub library_id: Option<String>,
    #[serde(default)]
    pub phrase_ids: Option<Vec<String>>,
    /// Optional absolute `.hshp` project copy. Media referenced by the copied
    /// project is collected (into collect_media_dir or a sibling media folder).
    #[serde(default)]
    pub project_copy_path: Option<String>,
    /// Explicit track selection policy; overrides the plain `track_ids` list
    /// when `scope` is `all` or `audible`.
    #[serde(default)]
    pub track_selection: Option<TrackSelectionSpec>,
    /// Output format. When omitted it is inferred from `output_path` extension
    /// (`.wav`, `.mp3`, `.flac`). The extension and this field must agree.
    #[serde(default)]
    pub format: Option<AudioExportFormat>,
    /// Optional encoding quality settings mirroring the App's export dialog.
    #[serde(default)]
    pub quality: Option<AudioExportQuality>,
    /// Optional peak guard in dBFS (`-60.0..=0.0`). When set, the shared
    /// exporter measures the completed mix and applies one linear attenuation
    /// if the peak exceeds this target. It never boosts quiet material.
    #[serde(default)]
    pub peak_guard_dbfs: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AudioExportFormat {
    Wav,
    Mp3,
    Flac,
}

impl AudioExportFormat {
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Mp3 => "mp3",
            Self::Flac => "flac",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AudioExportBitDepth {
    I16,
    I24,
    F32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AudioExportDither {
    None,
    Tpdf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AudioExportChannelMode {
    Stereo,
    Mono,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum Mp3BitrateModeSpec {
    Cbr { bitrate_kbps: u32 },
    Vbr { quality_index: u8 },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AudioExportQuality {
    /// WAV 16/24/32-bit float; FLAC 16/24-bit; MP3 ignores it.
    #[serde(default)]
    pub bit_depth: Option<AudioExportBitDepth>,
    /// Integer outputs only; F32 ignores dither.
    #[serde(default)]
    pub dither: Option<AudioExportDither>,
    #[serde(default)]
    pub channel_mode: Option<AudioExportChannelMode>,
    #[serde(default)]
    pub mp3_bitrate: Option<Mp3BitrateModeSpec>,
    /// FLAC compression level 0..=8 (kernel default 5).
    #[serde(default)]
    pub flac_compression_level: Option<u8>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoicebankReviewPatch {
    #[serde(default)]
    pub review_state: Option<ReviewState>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub lyric: Option<String>,
    #[serde(default)]
    pub phones: Option<Vec<PhoneSegment>>,
    #[serde(default)]
    pub syllables: Option<Vec<SyllableSegment>>,
    #[serde(default)]
    pub transitions: Option<Vec<TransitionSegment>>,
    #[serde(default)]
    pub tags: Option<Vec<ScopedTag>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoicebankAuditRequest {
    pub object_id: String,
    #[serde(default)]
    pub time_window_sec: Option<[f64; 2]>,
    #[serde(default)]
    pub source_version: Option<String>,
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub heard_issue: Option<String>,
    #[serde(default)]
    pub change: Option<String>,
    #[serde(default)]
    pub result: Option<String>,
    #[serde(default)]
    pub remaining_doubt: Option<String>,
}

/// Read the review queue or atomically publish a phrase mark review patch.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoicebankReviewRequest {
    pub library_id: String,
    #[serde(default)]
    pub expected_library_revision: Option<String>,
    #[serde(default)]
    pub phrase_id: Option<String>,
    #[serde(default)]
    pub patch: Option<VoicebankReviewPatch>,
    #[serde(default)]
    pub source: Option<serde_json::Value>,
    #[serde(default)]
    pub audit: Option<VoicebankAuditRequest>,
    #[serde(default)]
    pub pending_only: Option<bool>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub offset: Option<usize>,
}

/// Request for the read-only `hfs_validate` tool (27th shared tool).
///
/// Validates the active project (or an explicit path) without mutating anything.
/// `path` is omitted for the current active project; App and headless both
/// resolve it through their own read authorization.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ValidateRequest {
    /// Explicit project path to validate. Omit to validate the active project.
    #[serde(default)]
    pub path: Option<String>,
    /// Probe referenced media files' headers for existence and duration.
    #[serde(default)]
    pub check_media: Option<bool>,
    /// Compare recorded source fingerprints with the files on disk.
    #[serde(default)]
    pub check_hashes: Option<bool>,
    /// Treat warnings as errors.
    #[serde(default)]
    pub strict: Option<bool>,
    /// Add render preconditions (explicit track set, range, output format).
    #[serde(default)]
    pub for_render: Option<bool>,
}

/// Which host surface this MCP server serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum McpSurface {
    /// The standalone HiFiShifter desktop App.
    App,
    /// The in-process Hub of a DAW plug-in host (one Hub per host process).
    Plugin,
    /// A windowless `hifs` headless process serving a file project.
    Headless,
}

/// List the document targets visible to this MCP server.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListTargetsRequest {
    /// Include targets that cannot currently be bound (closed or not editable).
    #[serde(default)]
    pub include_unavailable: Option<bool>,
}

/// Bind this MCP session to one document target, or unbind with `target_id: null`.
/// The binding is per MCP session: it never changes another session or a document.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UseTargetRequest {
    /// A target_id returned by hfs_list_targets. Omit or pass null to unbind.
    #[serde(default)]
    pub target_id: Option<String>,
}

#[derive(Debug, Clone)]
pub enum EditorRequest {
    Context,
    Workspace(WorkspaceRequest),
    Capabilities(TargetRequest),
    Query(QueryRequest),
    Edit(EditRequest),
    History(HistoryRequest),
    Transport(TransportRequest),
    Save(SaveRequest),
    Settings(SettingsRequest),
    View(ViewRequest),
    Wait(WaitRequest),
    RenderPreview(RenderPreviewRequest),
    Notebook(NotebookRequest),
    VoicebankOpen(VoicebankOpenRequest),
    VoicebankQuery(VoicebankQueryRequest),
    PlanSyllables(PlanSyllablesRequest),
    PlanReferencePitch(PlanReferencePitchRequest),
    PlanArrangement(PlanArrangementRequest),
    ComparePreview(ComparePreviewRequest),
    ExportAudio(ExportAudioRequest),
    VoicebankReview(VoicebankReviewRequest),
    Guide(GuideRequest),
    ExportMidi(ExportMidiRequest),
    ExportPitchMidi(ExportPitchMidiRequest),
    PreviewPitchMidiExport(PreviewPitchMidiExportRequest),
    Project(ProjectRequest),
    ListTargets(ListTargetsRequest),
    UseTarget(UseTargetRequest),
    Validate(ValidateRequest),
}

impl EditorRequest {
    pub const fn tool_name(&self) -> &'static str {
        match self {
            Self::Context => "hfs_get_context",
            Self::Workspace(_) => "hfs_set_workspace",
            Self::Capabilities(_) => "hfs_get_edit_capabilities",
            Self::Query(_) => "hfs_query",
            Self::Edit(_) => "hfs_edit",
            Self::History(_) => "hfs_history",
            Self::Transport(_) => "hfs_transport",
            Self::Save(_) => "hfs_save_project",
            Self::Settings(_) => "hfs_settings",
            Self::View(_) => "hfs_editor_view",
            Self::Wait(_) => "hfs_wait_ready",
            Self::RenderPreview(_) => "hfs_render_preview",
            Self::Notebook(_) => "hfs_notebook",
            Self::VoicebankOpen(_) => "hfs_voicebank_open",
            Self::VoicebankQuery(_) => "hfs_voicebank_query",
            Self::PlanSyllables(_) => "hfs_plan_syllables",
            Self::PlanReferencePitch(_) => "hfs_plan_reference_pitch",
            Self::PlanArrangement(_) => "hfs_plan_arrangement",
            Self::ComparePreview(_) => "hfs_compare_preview",
            Self::ExportAudio(_) => "hfs_export_audio",
            Self::VoicebankReview(_) => "hfs_voicebank_review",
            Self::Guide(_) => "hfs_get_guide",
            Self::ExportMidi(_) => "hfs_export_midi",
            Self::ExportPitchMidi(_) => "hfs_export_pitch_midi",
            Self::PreviewPitchMidiExport(_) => "hfs_preview_pitch_midi_export",
            Self::Project(_) => "hfs_project",
            Self::ListTargets(_) => "hfs_list_targets",
            Self::UseTarget(_) => "hfs_use_target",
            Self::Validate(_) => "hfs_validate",
        }
    }

    pub const fn activity_phase(&self) -> &'static str {
        match self {
            Self::Edit(_)
            | Self::History(_)
            | Self::Notebook(_)
            | Self::Settings(_)
            | Self::Project(_) => "editing",
            Self::RenderPreview(_)
            | Self::ComparePreview(_)
            | Self::ExportAudio(_)
            | Self::ExportMidi(_)
            | Self::ExportPitchMidi(_)
            | Self::PreviewPitchMidiExport(_) => "rendering",
            Self::Wait(_) => "waiting",
            Self::View(_) | Self::Transport(_) => "controlling",
            _ => "connected",
        }
    }

    pub fn label(&self) -> Option<&str> {
        match self {
            Self::Edit(request) => request.label.as_deref(),
            _ => None,
        }
    }
}

/// No-argument request for `hfs_get_context`. It exists so the machine-readable
/// schema bundle can describe the tool like every other one.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContextRequest {}

/// Read embedded workflow guidance without requiring access to the source repository.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GuideRequest {
    /// One of: agent, start, project-edit, midi, beat-transcription, audition-delivery,
    /// voicebank, voicebank-production, computer-use, headless, cli, scripting.
    pub topic: String,
    /// Optional output format; only "markdown" (the default) is supported.
    #[serde(default)]
    pub format: Option<String>,
}

/// Export one MIDI take (or selected notes) as a Standard MIDI File. Pitch-line
/// export is a different tool/request (hfs_export_pitch_midi / ExportPitchMidiRequest).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportMidiRequest {
    pub clip_id: String,
    #[serde(default)]
    pub take_id: Option<String>,
    /// Global note indices (same indexing as hfs_query(kind=midi_notes)). Omit for all.
    #[serde(default)]
    pub note_indices: Option<Vec<usize>>,
    /// Absolute .mid/.midi output path inside an authorized file root.
    pub output_path: String,
    #[serde(default)]
    pub overwrite: Option<bool>,
    #[serde(default)]
    pub expected_revision: Option<String>,
}

/// One project-time range in a pitch-line MIDI export. The shape matches the
/// App export dialog's track entries; audio coverage and GAME windows are
/// derived from the timeline snapshot, never supplied by the caller.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PitchMidiExportTrack {
    /// Track that owns the pitch curve (the selected track for a parameter
    /// range, or the clip's track for a clip range).
    pub track_id: String,
    /// Root track whose parameter curve is exported.
    pub root_track_id: String,
    /// Display name for the MIDI track; when omitted the timeline track name
    /// (or "Track") is used.
    #[serde(default)]
    pub name: Option<String>,
    /// Project-absolute range start in seconds (inclusive).
    pub start_sec: f64,
    /// Project-absolute range end in seconds (exclusive).
    pub end_sec: f64,
    /// Clip used as the pitch-curve fallback for non-Compose tracks.
    #[serde(default)]
    pub clip_id: Option<String>,
}

/// Pitch-line MIDI export segmentation strategy. Defaults to smart (GAME)
/// segmentation; `legacy` is the explicit classic curve-only escape hatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum PitchMidiSegmentationMode {
    #[default]
    Auto,
    Legacy,
}

/// Export edited pitch curves (not a MIDI take) to a Standard MIDI File.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportPitchMidiRequest {
    /// One entry per exported range; at least one entry is required.
    pub tracks: Vec<PitchMidiExportTrack>,
    /// Absolute .mid/.midi output path inside an authorized file root.
    pub output_path: String,
    /// `auto` (default) uses GAME note boundaries where audio is available and
    /// falls back to classic curve segmentation elsewhere; `legacy` never
    /// reads audio.
    #[serde(default)]
    pub segmentation_mode: PitchMidiSegmentationMode,
    /// Keep continuous pitch slides inside one note and write them as pitch
    /// bend. Off by default: no pitch bend data (including the sensitivity
    /// RPN) is written at all.
    #[serde(default)]
    pub export_slides_as_pitch_bend: bool,
    /// Rebase the exported range to tick 0 and rebase the tempo map inside it.
    /// Off by default: notes stay at their absolute project positions.
    #[serde(default)]
    pub move_export_region_to_start: bool,
    #[serde(default)]
    pub overwrite: Option<bool>,
    #[serde(default)]
    pub expected_revision: Option<String>,
}

/// Read-only pitch-line MIDI export preview: audio coverage and the number of
/// GAME windows, without reading audio or running inference.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreviewPitchMidiExportRequest {
    /// One entry per range to preview.
    pub tracks: Vec<PitchMidiExportTrack>,
}

/// Project lifecycle request. Unlike `hfs_save_project` (a non-destructive
/// snapshot copy), these actions operate on the active App project.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProjectRequest {
    pub action: ProjectAction,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProjectAction {
    /// Read current project path/name/dirty state and revision.
    Status,
    /// Replace the active project with a new blank project.
    New {
        #[serde(default)]
        discard_unsaved: Option<bool>,
    },
    /// Open a .hshp/.hsp/.json project by absolute path inside an authorized file root.
    Open {
        path: String,
        #[serde(default)]
        force: Option<bool>,
        #[serde(default)]
        discard_unsaved: Option<bool>,
    },
    /// Save the active project to its current path. Fails when it has no path.
    Save,
    /// Save the active project to an explicit path and make it the active project
    /// (a real Save As, unlike hfs_save_project snapshot_copy).
    SaveAs {
        path: String,
        #[serde(default)]
        overwrite: Option<bool>,
    },
    /// Import another HiFiShifter project into the active timeline as an undoable edit.
    Import {
        path: String,
        #[serde(default)]
        place_at_playhead: Option<bool>,
        #[serde(default)]
        import_tempo_map: Option<bool>,
    },
    /// Close the active project by replacing it with a blank project. Requires
    /// discard_unsaved=true when the active project is dirty.
    Close {
        #[serde(default)]
        discard_unsaved: Option<bool>,
    },
    /// Rename the active project (the display name stored in the project file).
    /// This is the supported alternative to editing .hshp bytes by hand.
    Rename { name: String },
}

/// Set, clear or read the per-MCP-session local workspace. All preview and
/// waveform files are written below this directory; project edits and undo
/// history are unaffected.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceRequest {
    /// Absolute local directory. Omit together with `clear` to read status.
    #[serde(default)]
    pub path: Option<String>,
    /// Clear the configured workspace (local previews then use the OS temp
    /// fallback) without deleting files already written.
    #[serde(default)]
    pub clear: Option<bool>,
}
