//! hifs — the HiFiShifter headless command-line interface.

// Key-based CLI i18n: source-of-truth zh-CN strings live in locales/zh-CN.json.
// All user-facing CLI copy is referenced by stable message key; never put raw
// user-facing Chinese in hifs.rs or the locale catalogs.
macro_rules! t {
    ($key:literal) => {
        hifishifter_headless::cli_i18n::t(hifishifter_headless::cli_i18n::Locale::ZhCn, $key)
    };
}
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use hifishifter_headless::batch::{
    check_batch, output_record_from_result, run_batch, BatchInput, BatchOptions, CheckOptions,
    OutputsManifest, MAX_BATCH_JOBS, OUTPUTS_SCHEMA,
};
use hifishifter_headless::config::HeadlessConfig;
use hifishifter_headless::describe::{
    brief_describe_value, describe_value, operation_detail, operation_error_details,
    query_kind_detail, query_kind_error_details, runtime_status, DescribeEnv,
};
use hifishifter_headless::envelope::{self, ExitClass, ProjectBrief, Warning};
use hifishifter_headless::flow::{self, FlowRunRequest};
use hifishifter_headless::flow_builtins;
use hifishifter_headless::flow_steps;
use hifishifter_headless::request::{apply_cli_overwrite, request_output_paths};
use hifishifter_headless::session::HeadlessSession;
use hifishifter_headless::toolcall::editor_request_from_tool;
use hifishifter_mcp::{
    EditRequest, EditorRequest, ExportAudioRequest, QueryRequest, TargetRequest, WaitRequest,
    WaitTarget,
};
use hifishifter_mcp_contract::PreflightReport;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "hifs",
    bin_name = "hifs",
    version,
    about = t!("cli.app.about"),
    long_about = t!("cli.app.long_about")
)]
struct Cli {
    /// cli.arg.workspace
    #[arg(long, global = true, value_name = "DIR")]
    workspace: Option<PathBuf>,
    /// cli.arg.allow_read
    #[arg(long = "allow-read", global = true, value_name = "DIR")]
    allow_read: Vec<PathBuf>,
    /// cli.arg.allow_write
    #[arg(long = "allow-write", global = true, value_name = "DIR")]
    allow_write: Vec<PathBuf>,
    /// cli.arg.overwrite
    #[arg(long, global = true)]
    overwrite: bool,
    /// cli.arg.models_dir
    #[arg(long = "models-dir", global = true, value_name = "DIR")]
    models_dir: Option<PathBuf>,
    /// cli.arg.isolated
    #[arg(long, global = true)]
    isolated: bool,
    /// cli.arg.json
    #[arg(long, global = true)]
    json: bool,
    /// cli.arg.pretty
    #[arg(long, global = true)]
    pretty: bool,
    /// cli.arg.timeout
    #[arg(long, global = true, value_name = "SEC")]
    timeout: Option<u64>,
    /// cli.arg.lang
    #[arg(long, global = true, value_enum, value_name = "LOCALE")]
    lang: Option<hifishifter_headless::cli_i18n::Locale>,
    /// cli.arg.log_level
    #[arg(
        long = "log-level",
        global = true,
        value_enum,
        value_name = "LEVEL",
        default_value = "low"
    )]
    log_level: LogLevelArg,
    /// cli.arg.log_file
    #[arg(
        long = "log-file",
        global = true,
        value_name = "PATH",
        allow_hyphen_values = true
    )]
    log_file: Option<String>,
    /// cli.arg.progress
    #[arg(
        long,
        global = true,
        value_enum,
        value_name = "MODE",
        default_value = "off"
    )]
    progress: ProgressMode,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum QueryKindArg {
    #[value(name = "timeline")]
    Timeline,
    #[value(name = "beat_position")]
    BeatPosition,
    #[value(name = "tracks")]
    Tracks,
    #[value(name = "clips")]
    Clips,
    #[value(name = "curve")]
    Curve,
    #[value(name = "static")]
    Static,
    #[value(name = "param_blocks")]
    ParamBlocks,
    #[value(name = "settings")]
    Settings,
    #[value(name = "playback")]
    Playback,
    #[value(name = "history")]
    History,
    #[value(name = "render")]
    Render,
    #[value(name = "notebook")]
    Notebook,
    #[value(name = "ledger")]
    Ledger,
    #[value(name = "phrases")]
    Phrases,
    #[value(name = "midi_take")]
    MidiTake,
    #[value(name = "midi_notes")]
    MidiNotes,
    #[value(name = "midi_expression")]
    MidiExpression,
    #[value(name = "midi_file")]
    MidiFile,
}

impl QueryKindArg {
    fn as_str(self) -> &'static str {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum WaitTargetArg {
    #[value(name = "pitch-analysis", alias = "pitch_analysis")]
    PitchAnalysis,
    #[value(name = "clip-render", alias = "clip_render")]
    ClipRender,
    #[value(name = "gui-view", alias = "gui_view")]
    GuiView,
}

impl From<WaitTargetArg> for WaitTarget {
    fn from(value: WaitTargetArg) -> Self {
        match value {
            WaitTargetArg::PitchAnalysis => WaitTarget::PitchAnalysis,
            WaitTargetArg::ClipRender => WaitTarget::ClipRender,
            WaitTargetArg::GuiView => WaitTarget::GuiView,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ExportFormatArg {
    #[value(name = "wav")]
    Wav,
    #[value(name = "mp3")]
    Mp3,
    #[value(name = "flac")]
    Flac,
}

impl ExportFormatArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Mp3 => "mp3",
            Self::Flac => "flac",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum BitDepthArg {
    #[value(name = "i16")]
    I16,
    #[value(name = "i24")]
    I24,
    #[value(name = "f32")]
    F32,
}

impl BitDepthArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::I16 => "i16",
            Self::I24 => "i24",
            Self::F32 => "f32",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum CompletionShell {
    Bash,
    Zsh,
    Powershell,
    Fish,
}

impl CompletionShell {
    fn as_str(self) -> &'static str {
        match self {
            Self::Bash => "bash",
            Self::Zsh => "zsh",
            Self::Powershell => "powershell",
            Self::Fish => "fish",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum LogLevelArg {
    Off,
    Low,
    Medium,
    High,
}

impl LogLevelArg {
    fn to_verbosity(self) -> hifishifter_kernel::log_policy::LogVerbosity {
        match self {
            Self::Off => hifishifter_kernel::log_policy::LogVerbosity::Off,
            Self::Low => hifishifter_kernel::log_policy::LogVerbosity::Low,
            Self::Medium => hifishifter_kernel::log_policy::LogVerbosity::Medium,
            Self::High => hifishifter_kernel::log_policy::LogVerbosity::High,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ProgressMode {
    Off,
    Stderr,
}

#[derive(Subcommand)]
enum Command {
    /// cli.cmd.describe.about
    #[command(after_help = t!("cli.help.after.1"))]
    Describe {
        /// cli.describe.arg.tool
        #[arg(long, value_name = "NAME", conflicts_with_all = ["operation", "query_kind", "check"])]
        tool: Option<String>,
        /// cli.describe.arg.with_schemas
        #[arg(long = "with-schemas")]
        with_schemas: bool,
        /// cli.describe.arg.check
        #[arg(long)]
        check: bool,
        /// cli.describe.arg.operation
        #[arg(long, value_name = "NAME", conflicts_with_all = ["tool", "query_kind", "check"])]
        operation: Option<String>,
        /// cli.describe.arg.query_kind
        #[arg(long = "query-kind", value_name = "KIND", conflicts_with_all = ["tool", "operation", "check"])]
        query_kind: Option<String>,
        /// cli.describe.arg.brief
        #[arg(long, conflicts_with_all = ["operation", "tool", "query_kind", "with_schemas"])]
        brief: bool,
    },
    /// cli.cmd.validate.about
    #[command(after_help = t!("cli.help.after.2"))]
    Validate {
        /// cli.validate.arg.project
        project: PathBuf,
        /// cli.validate.arg.check_media
        #[arg(long = "check-media")]
        check_media: bool,
        /// cli.validate.arg.check_hashes
        #[arg(long = "check-hashes")]
        check_hashes: bool,
        /// cli.validate.arg.strict
        #[arg(long)]
        strict: bool,
        /// cli.validate.arg.for_render
        #[arg(long = "for-render")]
        for_render: bool,
    },
    /// cli.cmd.probe.about
    #[command(after_help = t!("cli.help.after.3"))]
    Probe {
        /// cli.probe.arg.path
        path: PathBuf,
    },
    /// cli.cmd.query.about
    #[command(after_help = t!("cli.help.after.4"))]
    Query {
        /// cli.arg.project
        project: PathBuf,
        /// cli.query.arg.request
        #[arg(long, value_name = "FILE", conflicts_with_all = [
            "kind", "track_id", "root_track_id", "clip_id", "param", "take_id", "path",
            "library_id", "phrase_ids", "reference_track_id", "start_frame", "frame_count",
            "start_sec", "end_sec", "offset", "limit", "include_waveform", "fields"
        ])]
        request: Option<String>,
        /// cli.query.arg.kind
        #[arg(long, value_enum, value_name = "KIND")]
        kind: Option<QueryKindArg>,
        /// cli.query.arg.track_id
        #[arg(long = "track-id", value_name = "ID")]
        track_id: Option<String>,
        /// cli.query.arg.root_track_id
        #[arg(long = "root-track-id", value_name = "ID")]
        root_track_id: Option<String>,
        /// cli.query.arg.clip_id
        #[arg(long = "clip-id", value_name = "ID")]
        clip_id: Option<String>,
        /// cli.query.arg.param
        #[arg(long, value_name = "NAME")]
        param: Option<String>,
        /// cli.query.arg.take_id
        #[arg(long = "take-id", value_name = "ID")]
        take_id: Option<String>,
        /// cli.query.arg.midi_file_path
        #[arg(long, value_name = "PATH")]
        path: Option<String>,
        /// cli.query.arg.library_id
        #[arg(long = "library-id", value_name = "ID")]
        library_id: Option<String>,
        /// cli.query.arg.phrase_id
        #[arg(long = "phrase-id", value_name = "ID")]
        phrase_ids: Vec<String>,
        /// cli.query.arg.reference_track_id
        #[arg(long = "reference-track-id", value_name = "ID")]
        reference_track_id: Option<String>,
        /// cli.query.arg.start_frame
        #[arg(long = "start-frame", value_name = "N", conflicts_with_all = ["start_sec", "end_sec"])]
        start_frame: Option<u32>,
        /// cli.query.arg.frame_count
        #[arg(long = "frame-count", value_name = "N", conflicts_with_all = ["start_sec", "end_sec"])]
        frame_count: Option<u32>,
        /// cli.query.arg.start_sec
        #[arg(long = "start-sec", value_name = "SEC", conflicts_with_all = ["start_frame", "frame_count"])]
        start_sec: Option<f64>,
        /// cli.query.arg.end_sec
        #[arg(long = "end-sec", value_name = "SEC", conflicts_with_all = ["start_frame", "frame_count"])]
        end_sec: Option<f64>,
        /// cli.query.arg.offset
        #[arg(long, value_name = "N")]
        offset: Option<usize>,
        /// cli.query.arg.limit
        #[arg(long, value_name = "N")]
        limit: Option<usize>,
        /// cli.query.arg.include_waveform
        #[arg(long = "include-waveform")]
        include_waveform: bool,
        /// cli.query.arg.fields
        #[arg(long, value_name = "FIELDS")]
        fields: Option<String>,
    },
    /// cli.cmd.wait_ready.about
    #[command(after_help = t!("cli.help.after.20"))]
    WaitReady {
        /// cli.arg.project
        project: PathBuf,
        /// cli.wait_ready.arg.target
        #[arg(long, value_enum, value_name = "TARGET")]
        target: WaitTargetArg,
        /// cli.wait_ready.arg.track_id
        #[arg(long = "track-id", value_name = "ID")]
        track_id: Vec<String>,
        /// cli.wait_ready.arg.clip_id
        #[arg(long = "clip-id", value_name = "ID")]
        clip_id: Vec<String>,
        /// cli.wait_ready.arg.root_track_id
        #[arg(long = "root-track-id", value_name = "ID")]
        root_track_id: Option<String>,
        /// cli.wait_ready.arg.timeout_ms
        #[arg(long = "timeout-ms", value_name = "MS")]
        timeout_ms: Option<u64>,
    },
    /// cli.cmd.capabilities.about
    Capabilities {
        /// cli.capabilities.arg.project
        project: PathBuf,
        /// cli.capabilities.arg.track
        #[arg(long, value_name = "ID")]
        track: Option<String>,
        /// cli.capabilities.arg.summary
        #[arg(long)]
        summary: bool,
    },
    /// cli.cmd.edit.about
    #[command(after_help = t!("cli.help.after.5"))]
    Edit {
        /// cli.arg.project
        project: PathBuf,
        /// cli.edit.arg.request
        #[arg(long, value_name = "FILE", conflicts_with = "operations")]
        request: Option<String>,
        /// cli.edit.arg.operations
        #[arg(long, value_name = "FILE", conflicts_with = "request")]
        operations: Option<PathBuf>,
        /// cli.edit.arg.save
        #[arg(long, conflicts_with_all = ["save_as", "dry_run"])]
        save: bool,
        /// cli.edit.arg.save_as
        #[arg(long = "save-as", value_name = "PATH", conflicts_with_all = ["save", "dry_run"])]
        save_as: Option<PathBuf>,
        /// cli.edit.arg.dry_run
        #[arg(long = "dry-run", conflicts_with_all = ["save", "save_as"])]
        dry_run: bool,
        /// cli.edit.arg.expected_revision
        #[arg(long = "expected-revision", value_name = "REV")]
        expected_revision: Option<String>,
        /// cli.edit.arg.idempotency_key
        #[arg(long = "idempotency-key", value_name = "KEY")]
        idempotency_key: Option<String>,
        /// cli.edit.arg.label
        #[arg(long, value_name = "TEXT")]
        label: Option<String>,
    },
    /// cli.cmd.render.about
    #[command(after_help = t!("cli.help.after.6"))]
    Render {
        /// cli.arg.project
        project: PathBuf,
        /// cli.render.arg.request
        #[arg(long, value_name = "FILE", conflicts_with_all = [
            "output", "tracks", "track_ids", "start_sec", "end_sec", "sample_rate", "format", "bit_depth"
        ])]
        request: Option<String>,
        /// cli.render.arg.output
        #[arg(long, value_name = "PATH")]
        output: Option<PathBuf>,
        /// cli.render.arg.tracks
        #[arg(long, value_name = "LIST")]
        tracks: Option<String>,
        /// cli.render.arg.track_id
        #[arg(long = "track-id", value_name = "ID")]
        track_ids: Vec<String>,
        /// cli.render.arg.start_sec
        #[arg(long = "start-sec", value_name = "SEC")]
        start_sec: Option<f64>,
        /// cli.render.arg.end_sec
        #[arg(long = "end-sec", value_name = "SEC")]
        end_sec: Option<f64>,
        /// cli.render.arg.sample_rate
        #[arg(long = "sample-rate", value_name = "HZ")]
        sample_rate: Option<u32>,
        /// cli.render.arg.format
        #[arg(long, value_enum, value_name = "FORMAT")]
        format: Option<ExportFormatArg>,
        /// cli.render.arg.bit_depth
        #[arg(long = "bit-depth", value_enum, value_name = "DEPTH")]
        bit_depth: Option<BitDepthArg>,
        /// cli.render.arg.manifest
        #[arg(long, value_name = "PATH")]
        manifest: Option<PathBuf>,
        /// cli.render.arg.no_prepare_render
        #[arg(long = "no-prepare-render")]
        no_prepare_render: bool,
    },
    /// cli.cmd.preview.about
    #[command(after_help = t!("cli.help.after.7"))]
    Preview {
        /// cli.arg.project
        project: PathBuf,
        /// cli.preview.arg.request
        #[arg(long, value_name = "FILE")]
        request: String,
        /// cli.preview.arg.no_prepare_render
        #[arg(long = "no-prepare-render")]
        no_prepare_render: bool,
    },
    /// cli.cmd.project.about
    #[command(after_help = t!("cli.help.after.8"))]
    Project {
        #[command(subcommand)]
        action: ProjectCommand,
    },
    /// cli.cmd.batch.about
    #[command(after_help = t!("cli.help.after.9"))]
    Batch {
        /// cli.batch.arg.manifest
        manifest: Option<PathBuf>,
        /// cli.batch.arg.jobs
        #[arg(long, default_value_t = 1, value_name = "N")]
        jobs: usize,
        /// cli.batch.arg.fail_fast
        #[arg(long = "fail-fast")]
        fail_fast: bool,
        /// cli.batch.arg.skip_blocked
        #[arg(long = "skip-blocked", conflicts_with_all = ["fail_fast", "check"])]
        skip_blocked: bool,
        /// cli.batch.arg.report
        #[arg(long, value_name = "PATH")]
        report: Option<PathBuf>,
        /// cli.batch.arg.check
        #[arg(long)]
        check: bool,
        /// cli.batch.arg.summary
        #[arg(long, requires = "check")]
        summary: bool,
        /// cli.batch.arg.max_errors
        #[arg(long = "max-errors", value_name = "N", requires = "check")]
        max_errors: Option<usize>,
    },
    /// cli.cmd.flow.about
    #[command(after_help = t!("cli.help.after.22"))]
    Flow {
        #[command(subcommand)]
        action: FlowCommand,
    },
    /// cli.cmd.verify.about
    #[command(after_help = t!("cli.help.after.10"))]
    Verify {
        /// cli.verify.arg.report
        report: PathBuf,
        /// cli.verify.arg.deep
        #[arg(long)]
        deep: bool,
    },
    /// cli.cmd.tool.about
    #[command(after_help = t!("cli.help.after.11"))]
    Tool {
        #[command(subcommand)]
        action: ToolCommand,
    },
    /// cli.cmd.guide.about
    #[command(after_help = t!("cli.help.after.12"))]
    Guide {
        /// cli.guide.arg.topic
        topic: Option<String>,
    },
    /// cli.cmd.mcp.about
    #[command(after_help = t!("cli.help.after.13"))]
    Mcp {
        /// cli.mcp.arg.stdio
        #[arg(long, conflicts_with = "http")]
        stdio: bool,
        /// cli.mcp.arg.http
        #[arg(long, num_args = 0..=1, default_missing_value = "127.0.0.1:0", value_name = "ADDR")]
        http: Option<String>,
        /// cli.mcp.arg.http_token_file
        #[arg(long = "http-token-file", value_name = "PATH")]
        http_token_file: Option<PathBuf>,
        /// cli.mcp.arg.http_info
        #[arg(long = "http-info", value_name = "PATH")]
        http_info: Option<PathBuf>,
        /// cli.mcp.arg.project
        #[arg(long, value_name = "PATH")]
        project: Option<PathBuf>,
        /// cli.mcp.arg.allow_edit
        #[arg(long = "allow-edit")]
        allow_edit: bool,
        /// cli.mcp.arg.allow_overwrite
        #[arg(long = "allow-overwrite")]
        allow_overwrite: bool,
    },
    /// cli.cmd.completions.about
    #[command(after_help = t!("cli.help.after.14"))]
    Completions {
        /// cli.completions.arg.shell
        #[arg(value_enum, value_name = "SHELL")]
        shell: CompletionShell,
    },
    #[command(name = "__complete", hide = true)]
    Complete {
        /// cli.complete.arg.words
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        words: Vec<String>,
    },
    /// cli.cmd.version.about
    #[command(after_help = t!("cli.help.after.15"))]
    Version,
}

#[derive(Subcommand)]
enum ProjectCommand {
    /// cli.project_new.about
    #[command(after_help = t!("cli.help.after.16"))]
    New {
        /// cli.project_new.arg.path
        path: PathBuf,
        /// cli.project_new.arg.name
        #[arg(long, value_name = "NAME")]
        name: Option<String>,
        /// cli.project_new.arg.bpm
        #[arg(long, value_name = "BPM")]
        bpm: Option<f64>,
        /// cli.project_new.arg.project_sec
        #[arg(long = "project-sec", value_name = "SEC")]
        project_sec: Option<f64>,
        /// cli.project_new.arg.base_scale
        #[arg(long = "base-scale", value_name = "KEY")]
        base_scale: Option<String>,
        /// cli.project_new.arg.beats_per_bar
        #[arg(long = "beats-per-bar", value_name = "N")]
        beats_per_bar: Option<u32>,
    },
}

#[derive(Subcommand)]
enum FlowCommand {
    /// cli.cmd.flow.list.about
    List,
    /// cli.cmd.flow.show.about
    Show {
        /// cli.flow.show.arg.flow
        flow: String,
        /// cli.flow.show.arg.set
        #[arg(long = "set", value_name = "NAME=VALUE")]
        set: Vec<String>,
        /// cli.flow.show.arg.definition
        #[arg(long, conflicts_with = "compiled")]
        definition: bool,
        /// cli.flow.show.arg.compiled
        #[arg(long, conflicts_with = "definition")]
        compiled: bool,
    },
    /// cli.cmd.flow.new.about
    New {
        /// cli.flow.new.arg.path
        path: Option<PathBuf>,
        /// cli.flow.new.arg.from
        #[arg(long = "from", value_name = "FLOW")]
        from: Option<String>,
        /// cli.flow.new.arg.set
        #[arg(long = "set", value_name = "NAME=VALUE")]
        set: Vec<String>,
    },
    /// cli.cmd.flow.run.about
    #[command(after_help = t!("cli.help.after.21"))]
    Run {
        /// cli.flow.arg.flow
        #[arg(conflicts_with = "step")]
        flow: Option<String>,
        /// cli.flow.arg.input
        #[arg(long = "input", value_name = "FILE")]
        input: Vec<PathBuf>,
        /// cli.flow.arg.input_dir
        #[arg(long = "input-dir", value_name = "DIR")]
        input_dir: Option<PathBuf>,
        /// cli.flow.arg.recursive
        #[arg(long)]
        recursive: bool,
        /// cli.flow.arg.output
        #[arg(long, value_name = "FILE")]
        output: Option<PathBuf>,
        /// cli.flow.arg.output_dir
        #[arg(long = "output-dir", value_name = "DIR")]
        output_dir: Option<PathBuf>,
        /// cli.flow.arg.name
        #[arg(long, value_name = "PATTERN")]
        name: Option<String>,
        /// cli.flow.arg.step
        #[arg(long = "step", value_name = "STEP")]
        step: Vec<String>,
        /// cli.flow.arg.set
        #[arg(long = "set", value_name = "NAME=VALUE")]
        set: Vec<String>,
        /// cli.flow.arg.format
        #[arg(long, value_enum, value_name = "FORMAT")]
        format: Option<ExportFormatArg>,
        /// cli.flow.arg.jobs
        #[arg(long, default_value_t = 1, value_name = "N")]
        jobs: usize,
        /// cli.flow.arg.fail_fast
        #[arg(long = "fail-fast")]
        fail_fast: bool,
        /// cli.flow.arg.skip_blocked
        #[arg(long = "skip-blocked", conflicts_with_all = ["fail_fast", "check"])]
        skip_blocked: bool,
        /// cli.flow.arg.report
        #[arg(long, value_name = "PATH")]
        report: Option<PathBuf>,
        /// cli.flow.arg.check
        #[arg(long)]
        check: bool,
        /// cli.flow.arg.summary
        #[arg(long, requires = "check")]
        summary: bool,
        /// cli.flow.arg.max_errors
        #[arg(long = "max-errors", value_name = "N", requires = "check")]
        max_errors: Option<usize>,
        /// cli.flow.arg.quiet
        #[arg(long)]
        quiet: bool,
    },
}

#[derive(Subcommand)]
enum ToolCommand {
    /// cli.tool_list.about
    #[command(after_help = t!("cli.help.after.17"))]
    List,
    /// cli.tool_schema.about
    #[command(after_help = t!("cli.help.after.18"))]
    Schema {
        /// cli.arg.tool_name
        name: String,
    },
    /// cli.tool_call.about
    #[command(after_help = t!("cli.help.after.19"))]
    Call {
        /// cli.arg.tool_name
        name: String,
        /// cli.tool_call.arg.project
        #[arg(long, value_name = "PATH")]
        project: Option<PathBuf>,
        /// cli.tool_call.arg.request
        #[arg(long, value_name = "FILE")]
        request: Option<String>,
    },
}

static DISPLAY_VERSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn main() {
    // clap builds the complete command tree with a large generated stack frame.
    // Windows main threads default to a 1 MiB stack, which is not enough once
    // every subcommand and argument is present. Run the CLI on a thread with a
    // comfortable stack so `--help` and every command stay reliable.
    let builder = std::thread::Builder::new()
        .name("hifs-main".to_string())
        .stack_size(16 * 1024 * 1024);
    match builder.spawn(real_main) {
        Ok(handle) => {
            if handle.join().is_err() {
                std::process::exit(ExitClass::Internal.code());
            }
        }
        Err(error) => {
            eprintln!("failed to start hifs main thread: {error}");
            std::process::exit(ExitClass::Internal.code());
        }
    }
}

fn real_main() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    // Resolve the locale before clap builds --help, then localize the whole
    // command tree so every help string follows --lang / HIFISHIFTER_LANG /
    // the saved App locale / the OS locale.
    let locale = hifishifter_headless::cli_i18n::resolve_locale(
        hifishifter_headless::cli_i18n::locale_from_args(&args),
    );
    hifishifter_headless::cli_i18n::set_active_locale(locale);
    // Clap errors happen before Cli is parsed; scan the argv for the output
    // mode so a usage error is still rendered in the mode the caller asked for.
    hifishifter_headless::human::set_json_mode(json_requested(&args));
    // clap's version needs a &'static str (the `string` feature is off): the
    // display string is computed once per process and kept in a static OnceLock
    // (--version / --help then show "version (short commit)").
    let display_version = DISPLAY_VERSION
        .get_or_init(|| hifishifter_kernel::build_info::display_version(env!("CARGO_PKG_VERSION")))
        .as_str();
    let mut command = hifishifter_headless::cli_i18n::localize_command(Cli::command(), locale)
        .version(display_version);
    let matches = match command.try_get_matches_from_mut(&args) {
        Ok(matches) => matches,
        Err(error) => handle_clap_error(error, &args),
    };
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(cli) => cli,
        Err(error) => handle_clap_error(error, &args),
    };
    hifishifter_headless::session::install_process_cancel();
    hifishifter_headless::cli_progress::set_enabled(cli.progress == ProgressMode::Stderr);
    let progress_command = command_name_from_argv(&args);
    let progress_started = Instant::now();
    hifishifter_headless::cli_progress::emit("start", json!({ "command": progress_command }));
    let mut stdout = std::io::stdout();
    let mut stderr = std::io::stderr();
    let code = run_with(cli, &command, &mut stdout, &mut stderr);
    // A one-shot CLI has no App exit lifecycle: drain the render-cache write
    // queue here so `manual` / `onExit` write modes survive the process (and a
    // successful `wait-ready` is visible to the next `hifs render`).
    flush_render_cache_on_exit();
    hifishifter_headless::cli_progress::emit(
        "finish",
        json!({
            "command": progress_command,
            "exit_code": code,
            "elapsed_ms": progress_started.elapsed().as_millis() as u64,
        }),
    );
    // A one-shot CLI has no App exit lifecycle: write the shared session footer
    // and flush before process::exit (which skips destructors).
    hifishifter_headless::cli_log::finish("exit");
    std::process::exit(code);
}

fn handle_clap_error(error: clap::Error, args: &[std::ffi::OsString]) -> ! {
    use clap::error::ErrorKind;
    match error.kind() {
        ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
            let _ = error.print();
            std::process::exit(0);
        }
        // clap only returns DisplayHelpOnMissingArgumentOrSubcommand when no
        // user value was parsed at all; adding a global flag (e.g. --pretty or
        // --lang) switches to MissingSubcommand. Route both through the same
        // envelope so details.reason stays stable.
        ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand | ErrorKind::MissingSubcommand => {
            let command = command_name_from_argv(args);
            let locale = hifishifter_headless::cli_i18n::resolve_locale(
                hifishifter_headless::cli_i18n::locale_from_args(args),
            );
            let message =
                hifishifter_headless::cli_i18n::t(locale, "cli.error.clap.missing_subcommand");
            let next_action =
                hifishifter_headless::cli_i18n::t(locale, "cli.hint.missing_subcommand");
            let envelope = envelope::failure(
                &command,
                "INVALID_ARGUMENT",
                &message,
                json!({
                    "kind": "usage",
                    "reason": "missing_subcommand",
                    "next_action": next_action,
                }),
                0,
            );
            let mut stdout = std::io::stdout();
            emit(&mut stdout, &envelope, false);
            let _ = writeln!(std::io::stderr(), "{error}");
            std::process::exit(ExitClass::Usage.code());
        }
        _ => {
            let command = command_name_from_argv(args);
            let message = error.to_string();
            let key = match error.kind() {
                ErrorKind::UnknownArgument => "cli.error.clap.unknown_argument",
                ErrorKind::InvalidValue | ErrorKind::ValueValidation => {
                    "cli.error.clap.invalid_value"
                }
                ErrorKind::MissingRequiredArgument => "cli.error.clap.missing_required",
                _ => "cli.error.clap.generic",
            };
            let locale = hifishifter_headless::cli_i18n::resolve_locale(
                hifishifter_headless::cli_i18n::locale_from_args(args),
            );
            let first = hifishifter_headless::cli_i18n::translate_template(
                locale,
                key,
                &[("command", command.as_str())],
            );
            let envelope = envelope::failure(
                &command,
                "INVALID_ARGUMENT",
                &first,
                json!({ "kind": "usage", "usage": message }),
                0,
            );
            let mut stdout = std::io::stdout();
            emit(&mut stdout, &envelope, false);
            let _ = writeln!(std::io::stderr(), "{message}");
            std::process::exit(ExitClass::Usage.code());
        }
    }
}

fn command_name_from_argv(args: &[std::ffi::OsString]) -> String {
    if let Some(first) = args.get(1).and_then(|value| value.to_str()) {
        if !first.starts_with('-') {
            return first.to_string();
        }
    }
    "cli".to_string()
}

/// Did the raw argv ask for the JSON envelope? Used before clap has parsed a
/// `Cli`, so a usage error is rendered in the requested mode too.
fn json_requested(args: &[std::ffi::OsString]) -> bool {
    args.iter()
        .skip(1)
        .any(|arg| matches!(arg.to_str(), Some("--json") | Some("--pretty")))
}

fn emit(out: &mut dyn Write, value: &Value, pretty: bool) {
    if !hifishifter_headless::human::json_mode() {
        let text = hifishifter_headless::human::render(value);
        if value.get("ok").and_then(Value::as_bool) == Some(true) {
            let _ = writeln!(out, "{text}");
        } else {
            // Text-mode failures are diagnostics: keep stdout clean and put the
            // one-line error on stderr so `hifs ... > out` cannot be mistaken for
            // a successful empty result.
            let _ = writeln!(std::io::stderr(), "{text}");
        }
        return;
    }
    let text = if pretty {
        serde_json::to_string_pretty(value)
    } else {
        serde_json::to_string(value)
    }
    .unwrap_or_else(|_| value.to_string());
    let _ = writeln!(out, "{text}");
}

fn elapsed_ms(started: &Instant) -> u64 {
    started.elapsed().as_millis() as u64
}

fn brief(session: &HeadlessSession) -> ProjectBrief {
    ProjectBrief {
        path: session
            .current_project_path()
            .map(|p| hifishifter_editor_service::path_safety::path_string(&p)),
        revision: session.revision(),
    }
}

/// Flush buffered render-cache entries before the process exits.
///
/// `renderCache.writeMode` may be `onExit` / `manual`, which buffer rendered
/// entries in-process. A one-shot CLI has no long-lived App lifecycle that
/// would flush them; without this the next process misses the cache (and
/// `manual` turns a successful `wait-ready` into a failed `render`).
fn flush_render_cache_on_exit() {
    match hifishifter_kernel::render_cache::flush_pending_blocking(std::time::Duration::from_secs(
        30,
    )) {
        Ok(stats) => {
            if stats.flushed_entries > 0 {
                log::info!(
                    "render cache: flushed {} entries ({} bytes) before exit",
                    stats.flushed_entries,
                    stats.flushed_bytes
                );
            }
        }
        Err(error) => log::warn!("render cache flush before exit failed: {error}"),
    }
}

/// Run the same synchronous preparation as `hifs wait-ready --target clip-render`
/// inside the current process. The headless host's render state is per-process,
/// so a one-shot `hifs render` / `hifs preview` cannot rely on another process's
/// `wait-ready`; `timeout_ms: 0` means "one pass, no polling". The result is
/// intentionally ignored: the export preflight still reports a structured
/// `RENDER_NOT_READY` (or the render succeeds).
fn prepare_clip_render(session: &HeadlessSession) -> Value {
    session.execute(EditorRequest::Wait(WaitRequest {
        targets: vec![WaitTarget::ClipRender],
        track_ids: None,
        clip_ids: None,
        trigger_analysis: Some(true),
        timeout_ms: Some(0),
        library_id: None,
        phrase_ids: None,
        root_track_id: None,
        project_start_sec: None,
        project_end_sec: None,
        reference_track_id: None,
    }))
}

fn fail(
    out: &mut dyn Write,
    pretty: bool,
    command: &str,
    code: &str,
    message: &str,
    details: Value,
    started: &Instant,
) -> i32 {
    let value = envelope::failure(command, code, message, details, elapsed_ms(started));
    emit(out, &value, pretty);
    envelope::exit_code_for(Some(code))
}

fn fail_from(
    out: &mut dyn Write,
    pretty: bool,
    command: &str,
    value: &Value,
    started: &Instant,
) -> i32 {
    let code = value
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("INTERNAL_ERROR");
    let envelope = envelope::failure_from(command, value, elapsed_ms(started));
    emit(out, &envelope, pretty);
    envelope::exit_code_for(Some(code))
}

struct InputError {
    message: String,
    details: Value,
}

impl InputError {
    fn new(message: impl Into<String>, details: Value) -> Self {
        Self {
            message: message.into(),
            details,
        }
    }
}

/// Read JSON from stdin ("-"), an inline JSON literal (leading { or [), or a file.
///
/// A missing file is reported as "cannot read request file '<path>': <os error>"
/// with details.path, never as a JSON parse error.
fn read_json_input(arg: &str) -> Result<Value, InputError> {
    let trimmed = arg.trim_start();
    if arg == "-" {
        let mut text = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).map_err(|error| {
            InputError::new(
                format!("cannot read request from stdin: {error}"),
                json!({}),
            )
        })?;
        return serde_json::from_str(&text).map_err(|error| {
            InputError::new(
                format!("request from stdin is not valid JSON: {error}"),
                json!({}),
            )
        });
    }
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return serde_json::from_str(arg)
            .map_err(|error| InputError::new(format!("invalid inline JSON: {error}"), json!({})));
    }
    match std::fs::read_to_string(arg) {
        Ok(text) => serde_json::from_str(&text).map_err(|error| {
            InputError::new(
                format!("request file '{arg}' is not valid JSON: {error}"),
                json!({ "path": arg }),
            )
        }),
        Err(error) => Err(InputError::new(
            format!("cannot read request file '{arg}': {error}"),
            json!({ "path": arg }),
        )),
    }
}

/// Read text from stdin ("-") or a file path (used by --operations).
fn read_text_input(arg: &str) -> Result<String, InputError> {
    if arg == "-" {
        let mut text = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).map_err(|error| {
            InputError::new(format!("cannot read from stdin: {error}"), json!({}))
        })?;
        return Ok(text);
    }
    std::fs::read_to_string(arg).map_err(|error| {
        InputError::new(
            format!("cannot read file '{arg}': {error}"),
            json!({ "path": arg }),
        )
    })
}

/// The project directory is a read-only root: --save writes the active project
/// through save_to's explicit path and --save-as is authorized by add_output_root.
fn add_project_root(config: &mut HeadlessConfig, path: &Path) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            config.allow_read.push(parent.to_path_buf());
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

fn probe_writable(dir: &Path) -> bool {
    tempfile::NamedTempFile::new_in(dir).is_ok()
}

fn describe_check(config: &HeadlessConfig) -> Value {
    let workspace = config.workspace.clone();
    let exists = workspace.is_dir();
    let writable = exists && probe_writable(&workspace);
    let models = hifishifter_headless::models::status_value();
    let models_ready = models.get("status").and_then(Value::as_str) == Some("ready");
    let mut reasons: Vec<&str> = Vec::new();
    if !exists {
        reasons.push("workspace_missing");
    } else if !writable {
        reasons.push("workspace_not_writable");
    }
    if !models_ready {
        reasons.push("models_unavailable");
    }
    json!({
        "ok": reasons.is_empty(),
        "workspace": workspace.to_string_lossy(),
        "workspace_exists": exists,
        "workspace_writable": writable,
        "models_ready": models_ready,
        "models": models,
        "settings": {
            "source": if config.isolated { "isolated" } else { "user" },
            "digest": HeadlessSession::settings_digest(),
            "applied": true,
        },
        "reasons": reasons,
        "runtime": runtime_status(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeepAudioFormat {
    Wav,
    Flac,
    Mp3,
}

impl DeepAudioFormat {
    fn from_hint(format: Option<&str>, path: &str) -> Option<Self> {
        let hint = format
            .map(|value| value.trim().to_ascii_lowercase())
            .filter(|value| !value.is_empty())
            .or_else(|| {
                Path::new(path)
                    .extension()
                    .and_then(|value| value.to_str())
                    .map(|value| value.to_ascii_lowercase())
            });
        match hint.as_deref() {
            Some("wav") => Some(Self::Wav),
            Some("flac") => Some(Self::Flac),
            Some("mp3") => Some(Self::Mp3),
            _ => None,
        }
    }
}

struct FlacHeader {
    sample_rate: u32,
    channels: u32,
    total_samples: u64,
}

/// Parse the STREAMINFO metadata block of a FLAC stream (first block).
fn read_flac_header(bytes: &[u8]) -> Result<FlacHeader, String> {
    if bytes.len() < 8 || &bytes[..4] != b"fLaC" {
        return Err("missing fLaC stream marker".to_string());
    }
    let header = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let block_type = (header >> 24) & 0x7F;
    let block_len = (header & 0x00FF_FFFF) as usize;
    if block_type != 0 {
        return Err(format!(
            "first metadata block is type {block_type}, expected STREAMINFO"
        ));
    }
    if block_len < 34 || bytes.len() < 8 + 34 {
        return Err("STREAMINFO block is truncated".to_string());
    }
    let info = &bytes[8..8 + 34];
    let packed = u64::from_be_bytes([
        info[10], info[11], info[12], info[13], info[14], info[15], info[16], info[17],
    ]);
    let sample_rate = ((packed >> 44) & 0xFF_FFF) as u32;
    let channels = (((packed >> 41) & 0x7) as u32) + 1;
    let total_samples = packed & 0xF_FFFF_FFFF;
    if sample_rate == 0 {
        return Err("STREAMINFO sample rate is zero".to_string());
    }
    Ok(FlacHeader {
        sample_rate,
        channels,
        total_samples,
    })
}

struct Mp3Header {
    sample_rate: u32,
    channels: u32,
}

/// Find the first MPEG audio frame sync and decode its sample rate/channels.
fn read_mp3_header(bytes: &[u8]) -> Result<Mp3Header, String> {
    let mut start = 0usize;
    if bytes.len() >= 10 && &bytes[..3] == b"ID3" {
        let size = ((bytes[6] & 0x7F) as usize) << 21
            | ((bytes[7] & 0x7F) as usize) << 14
            | ((bytes[8] & 0x7F) as usize) << 7
            | ((bytes[9] & 0x7F) as usize);
        start = 10 + size;
    }
    let limit = bytes.len().saturating_sub(4);
    for pos in start..limit {
        if bytes[pos] != 0xFF || (bytes[pos + 1] & 0xE0) != 0xE0 {
            continue;
        }
        let version = (bytes[pos + 1] >> 3) & 0x03; // 3=MPEG1, 2=MPEG2, 0=MPEG2.5, 1=reserved
        let layer = (bytes[pos + 1] >> 1) & 0x03; // 1=Layer III, 2=Layer II, 3=Layer I
        if version == 1 || layer == 0 {
            continue;
        }
        let b2 = bytes[pos + 2];
        let bitrate_index = (b2 >> 4) & 0x0F;
        if bitrate_index == 0 || bitrate_index == 15 {
            continue;
        }
        let rate_index = (b2 >> 2) & 0x03;
        if rate_index == 3 {
            continue;
        }
        let rates: [u32; 3] = match version {
            3 => [44_100, 48_000, 32_000],
            2 => [22_050, 24_000, 16_000],
            _ => [11_025, 12_000, 8_000],
        };
        let sample_rate = rates[rate_index as usize];
        let channels = if (bytes[pos + 3] >> 6) & 0x03 == 3 {
            1
        } else {
            2
        };
        return Ok(Mp3Header {
            sample_rate,
            channels,
        });
    }
    Err("no MPEG audio frame sync found".to_string())
}

/// Scan a WAV file's PCM to derive clipping evidence when the output record
/// has no `clipped` field (R2-10). Returns `(clipped_samples, peak_linear)`.
fn wav_clipping_metrics(
    reader: &mut hound::WavReader<std::io::BufReader<std::fs::File>>,
) -> Result<(u64, f64), String> {
    let spec = reader.spec();
    let mut peak = 0.0f64;
    let mut clipped = 0u64;
    let mut account = |value: f64, inclusive: bool| {
        let magnitude = value.abs();
        if magnitude > peak {
            peak = magnitude;
        }
        if magnitude > 1.0 || (inclusive && magnitude == 1.0) {
            clipped += 1;
        }
    };
    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => {
            let scale = 1.0 / i16::MAX as f64;
            for sample in reader.samples::<i16>() {
                let sample = sample.map_err(|error| error.to_string())?;
                account(sample as f64 * scale, true);
            }
        }
        (hound::SampleFormat::Int, 24) => {
            let scale = 1.0 / ((1u32 << 23) - 1) as f64;
            for sample in reader.samples::<i32>() {
                let sample = sample.map_err(|error| error.to_string())?;
                account(sample as f64 * scale, true);
            }
        }
        (hound::SampleFormat::Int, 32) => {
            let scale = 1.0 / i32::MAX as f64;
            for sample in reader.samples::<i32>() {
                let sample = sample.map_err(|error| error.to_string())?;
                account(sample as f64 * scale, true);
            }
        }
        (hound::SampleFormat::Float, 32) => {
            for sample in reader.samples::<f32>() {
                let sample = sample.map_err(|error| error.to_string())?;
                account(sample as f64, false);
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV sample format: {:?} {} bits",
                spec.sample_format, spec.bits_per_sample
            ))
        }
    }
    Ok((clipped, peak))
}

fn verify_report(
    report_path: &Path,
    deep: bool,
    out: &mut dyn Write,
    pretty: bool,
    started: &Instant,
) -> i32 {
    let text = match std::fs::read_to_string(report_path) {
        Ok(text) => text,
        Err(error) => {
            return fail(
                out,
                pretty,
                "verify",
                "IO_ERROR",
                &format!("cannot read report '{}': {error}", report_path.display()),
                json!({ "path": report_path.to_string_lossy() }),
                started,
            )
        }
    };
    let value: Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(error) => {
            return fail(
                out,
                pretty,
                "verify",
                "INVALID_ARGUMENT",
                &format!("report is not valid JSON: {error}"),
                json!({ "path": report_path.to_string_lossy() }),
                started,
            )
        }
    };
    let schema = value.get("schema").and_then(Value::as_str).unwrap_or("");
    let outputs: Vec<Value> = match schema {
        "hifs-headless-report/1" => value
            .get("jobs")
            .and_then(Value::as_array)
            .map(|jobs| {
                jobs.iter()
                    .filter_map(|job| job.get("outputs").and_then(Value::as_array))
                    .flat_map(|outputs| outputs.iter().cloned())
                    .collect()
            })
            .unwrap_or_default(),
        "hifs-headless-outputs/1" => value
            .get("outputs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
        _ => {
            return fail(
                out,
                pretty,
                "verify",
                "INVALID_ARGUMENT",
                "not a hifs-headless-report/1 batch report or a hifs-headless-outputs/1 outputs manifest",
                json!({ "schema": schema, "path": report_path.to_string_lossy() }),
                started,
            )
        }
    };
    let mut checked = 0usize;
    let mut failures: Vec<Value> = Vec::new();
    // Per-output PCM-derived clipping evidence for `--deep` (R2-10).
    let mut computed_clipping: Vec<Option<(u64, f64)>> = vec![None; outputs.len()];
    for (index, output) in outputs.iter().enumerate() {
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
                    let format = DeepAudioFormat::from_hint(
                        output.get("format").and_then(Value::as_str),
                        path,
                    );
                    match format {
                        Some(DeepAudioFormat::Wav) => match hound::WavReader::open(path) {
                            Ok(mut reader) => {
                                let spec = reader.spec();
                                if let Some(expected) = output.get("sample_rate").and_then(Value::as_u64) {
                                    if spec.sample_rate as u64 != expected {
                                        failures.push(json!({"path": path, "reason": "sample_rate_mismatch"}));
                                    }
                                }
                                if let Some(expected) = output.get("channels").and_then(Value::as_u64) {
                                    if spec.channels as u64 != expected {
                                        failures.push(json!({"path": path, "reason": "channels_mismatch"}));
                                    }
                                }
                                if let Some(expected) = output.get("frames").and_then(Value::as_u64) {
                                    let actual = reader.len() as u64 / spec.channels.max(1) as u64;
                                    if actual != expected {
                                        failures.push(json!({"path": path, "reason": "frames_mismatch", "expected": expected, "actual": actual}));
                                    }
                                }
                                // R2-10: derive clipping evidence from the PCM itself so a
                                // minimal manifest without `clipped` is not read as "no clipping".
                                if let Ok((clipped, peak)) = wav_clipping_metrics(&mut reader) {
                                    computed_clipping[index] = Some((clipped, peak));
                                }
                            }
                            Err(error) => failures.push(json!({"path": path, "reason": "wav_header_unreadable", "message": error.to_string()})),
                        },
                        Some(DeepAudioFormat::Flac) => match read_flac_header(&bytes) {
                            Ok(header) => {
                                if let Some(expected) = output.get("sample_rate").and_then(Value::as_u64) {
                                    if header.sample_rate as u64 != expected {
                                        failures.push(json!({"path": path, "reason": "sample_rate_mismatch"}));
                                    }
                                }
                                if let Some(expected) = output.get("channels").and_then(Value::as_u64) {
                                    if header.channels as u64 != expected {
                                        failures.push(json!({"path": path, "reason": "channels_mismatch"}));
                                    }
                                }
                                if let Some(expected) = output.get("frames").and_then(Value::as_u64) {
                                    if header.total_samples != 0 && header.total_samples != expected {
                                        failures.push(json!({"path": path, "reason": "frames_mismatch", "expected": expected, "actual": header.total_samples}));
                                    }
                                }
                            }
                            Err(message) => failures.push(json!({"path": path, "reason": "flac_header_unreadable", "message": message})),
                        },
                        Some(DeepAudioFormat::Mp3) => match read_mp3_header(&bytes) {
                            Ok(header) => {
                                if let Some(expected) = output.get("sample_rate").and_then(Value::as_u64) {
                                    if header.sample_rate as u64 != expected {
                                        failures.push(json!({"path": path, "reason": "sample_rate_mismatch"}));
                                    }
                                }
                                if let Some(expected) = output.get("channels").and_then(Value::as_u64) {
                                    if header.channels as u64 != expected {
                                        failures.push(json!({"path": path, "reason": "channels_mismatch"}));
                                    }
                                }
                                // Lossy encoder delay/padding means the decoded frame count
                                // cannot equal the PCM input count exactly; the header is the
                                // format-level truth and `frames` is intentionally not compared.
                            }
                            Err(message) => failures.push(json!({"path": path, "reason": "mp3_header_unreadable", "message": message})),
                        },
                        None => failures.push(json!({
                            "path": path,
                            "reason": "unsupported_output_format",
                            "code": "UNSUPPORTED_OUTPUT_FORMAT",
                        })),
                    }
                }
            }
            Err(error) => failures
                .push(json!({"path": path, "reason": "missing", "message": error.to_string()})),
        }
    }
    let mut warnings: Vec<Value> = Vec::new();
    let mut clipping_unverified = 0usize;
    for (index, output) in outputs.iter().enumerate() {
        let recorded = output.get("clipped").and_then(Value::as_u64);
        let computed = computed_clipping[index];
        let clipped = recorded.or_else(|| computed.map(|(clipped, _)| clipped));
        match clipped {
            Some(0) => {}
            Some(clipped) => {
                let mut warning = json!({
                    "code": "OUTPUT_CLIPPED",
                    "path": output.get("path").cloned().unwrap_or(Value::Null),
                    "clipped_samples": clipped,
                });
                if let Some(peak) = output.get("peak").and_then(Value::as_f64) {
                    warning["peak_linear"] = json!(peak);
                } else if let Some((_, peak)) = computed {
                    warning["peak_linear"] = json!(peak);
                }
                if recorded.is_none() {
                    warning["clipping_source"] = json!("pcm_scan");
                }
                warnings.push(warning);
            }
            None => {
                if deep {
                    clipping_unverified += 1;
                    warnings.push(json!({
                        "code": "CLIPPING_UNVERIFIED",
                        "path": output.get("path").cloned().unwrap_or(Value::Null),
                        "reason": "no_clipped_field_and_no_pcm_scan",
                    }));
                }
            }
        }
    }
    let clipping_coverage = if !deep {
        "not_checked"
    } else if clipping_unverified == 0 {
        "complete"
    } else {
        "partial"
    };
    let result = json!({
        "checked": checked,
        "failures": failures,
        "warnings": warnings,
        "clipping_coverage": { "clipped": clipping_coverage },
    });
    if failures.is_empty() {
        emit(
            out,
            &envelope::success("verify", None, result, elapsed_ms(started)),
            pretty,
        );
        0
    } else {
        let message = format!(
            "verify found {} problem(s) in {} output(s)",
            failures.len(),
            checked
        );
        let value = envelope::failure_with_result(
            "verify",
            "VALIDATION_FAILED",
            &message,
            json!({ "checked": checked, "failure_count": failures.len() }),
            result,
            elapsed_ms(started),
        );
        emit(out, &value, pretty);
        3
    }
}

fn run_with(
    cli: Cli,
    command_tree: &clap::Command,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> i32 {
    let started = Instant::now();
    let Cli {
        workspace,
        allow_read,
        allow_write,
        overwrite,
        models_dir,
        isolated,
        json,
        pretty,
        timeout,
        lang,
        log_level,
        log_file,
        progress,
        command,
    } = cli;
    let locale = lang.unwrap_or_else(|| hifishifter_headless::cli_i18n::resolve_locale(None));
    hifishifter_headless::cli_i18n::set_active_locale(locale);
    // `--pretty` only makes sense for the JSON envelope, so it implies `--json`.
    hifishifter_headless::human::set_json_mode(json || pretty);
    let timeout_secs = timeout.unwrap_or(0);
    let mut config = HeadlessConfig::default();
    if let Some(workspace) = workspace {
        config.workspace = hifishifter_headless::cli_paths::absolute_workspace(&workspace);
    }
    config.allow_read = allow_read;
    config.allow_write = allow_write;
    config.overwrite = overwrite;
    config.models_dir = models_dir;
    config.isolated = isolated;
    config.timeout_secs = timeout_secs;
    config.allow_edit = true;
    hifishifter_headless::cli_log::init(
        log_level.to_verbosity(),
        hifishifter_headless::cli_log::LogFileChoice::from_arg(log_file.as_deref()),
    );
    hifishifter_headless::cli_progress::set_enabled(progress == ProgressMode::Stderr);
    log::info!(
        "hifs command starting (workspace={})",
        config.workspace.display()
    );

    // A CLI process exits immediately after one command: the ONNX session
    // prewarm threads that ui_settings_apply would start cannot be joined at
    // exit (the same Windows hazard the plugin test binaries disarm). Sessions
    // still build lazily on first use, so results are unchanged.
    hifishifter_kernel::vocoder_ort_session::set_async_session_prewarm(false);
    let _ = hifishifter_headless::models::init(&config);
    let _ = hifishifter_headless::session::init_ui_settings(&config);
    log::info!("models: {}", hifishifter_headless::models::status_value());

    match command {
        Command::Completions { shell } => {
            match hifishifter_headless::cli_completion::script(shell.as_str()) {
                Some(script) => {
                    let _ = out.write_all(script.as_bytes());
                    0
                }
                None => fail(
                    out,
                    pretty,
                    "completions",
                    "INVALID_ARGUMENT",
                    "unknown shell",
                    json!({ "shell": shell.as_str() }),
                    &started,
                ),
            }
        }
        Command::Complete { words } => {
            for candidate in completion_candidates(command_tree, &words) {
                let _ = writeln!(out, "{candidate}");
            }
            0
        }
        Command::Version => {
            let result = json!({
                "version": env!("CARGO_PKG_VERSION"),
                "protocol_version": 1,
                "build": "headless",
                "commit": hifishifter_kernel::build_info::commit_full(),
                "commitShort": hifishifter_kernel::build_info::commit_short(),
                "dirty": hifishifter_kernel::build_info::dirty(),
                "repoUrl": hifishifter_kernel::build_info::repo_url(),
            });
            emit(
                out,
                &envelope::success("version", None, result, elapsed_ms(&started)),
                pretty,
            );
            0
        }
        Command::Describe {
            tool,
            with_schemas,
            check,
            operation,
            query_kind,
            brief,
        } => {
            if let Some(tool) = tool {
                let schemas = hifishifter_mcp::server::export_contract_schemas();
                let schema = schemas["tools"].get(&tool).cloned().unwrap_or(Value::Null);
                if schema.is_null() {
                    return fail(
                        out,
                        pretty,
                        "describe",
                        "INVALID_ARGUMENT",
                        &format!("unknown tool '{tool}'"),
                        json!({ "tool": tool }),
                        &started,
                    );
                }
                let result = json!({ "tool": tool, "input_schema": schema });
                emit(
                    out,
                    &envelope::success("describe", None, result, elapsed_ms(&started)),
                    pretty,
                );
                return 0;
            }
            if let Some(operation) = operation {
                return match operation_detail(&operation) {
                    Ok(detail) => {
                        emit(
                            out,
                            &envelope::success("describe", None, detail, elapsed_ms(&started)),
                            pretty,
                        );
                        0
                    }
                    Err(message) => fail(
                        out,
                        pretty,
                        "describe",
                        "INVALID_ARGUMENT",
                        &message,
                        operation_error_details(&operation),
                        &started,
                    ),
                };
            }
            if let Some(kind) = query_kind {
                return match query_kind_detail(&kind) {
                    Ok(detail) => {
                        emit(
                            out,
                            &envelope::success("describe", None, detail, elapsed_ms(&started)),
                            pretty,
                        );
                        0
                    }
                    Err(message) => fail(
                        out,
                        pretty,
                        "describe",
                        "INVALID_ARGUMENT",
                        &message,
                        query_kind_error_details(&kind),
                        &started,
                    ),
                };
            }
            let env = DescribeEnv::from_config(&config);
            let mut value = describe_value(with_schemas, &env);
            if check {
                value["check"] = describe_check(&config);
            }
            if brief {
                value = brief_describe_value(&value);
            }
            emit(
                out,
                &envelope::success("describe", None, value, elapsed_ms(&started)),
                pretty,
            );
            0
        }
        Command::Validate {
            project,
            check_media,
            check_hashes,
            strict,
            for_render,
        } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            match session.open(&project, false) {
                Err(failure) => fail_from(out, pretty, "validate", &failure.value(), &started),
                Ok(_) => {
                    let result = hifishifter_headless::validate::validate_session(
                        &session,
                        check_media,
                        check_hashes,
                        strict,
                        for_render,
                    );
                    let ok = result.get("ok").and_then(Value::as_bool).unwrap_or(false);
                    if ok {
                        emit(
                            out,
                            &envelope::success(
                                "validate",
                                Some(brief(&session)),
                                result,
                                elapsed_ms(&started),
                            ),
                            pretty,
                        );
                        0
                    } else {
                        let errors = result["summary"]["errors"].as_u64().unwrap_or(0);
                        let warnings = result["summary"]["warnings"].as_u64().unwrap_or(0);
                        let message =
                            format!("validation failed: {errors} error(s), {warnings} warning(s)");
                        let value = envelope::failure_with_result(
                            "validate",
                            "VALIDATION_FAILED",
                            &message,
                            json!({ "errors": errors, "warnings": warnings }),
                            result,
                            elapsed_ms(&started),
                        );
                        emit(out, &value, pretty);
                        3
                    }
                }
            }
        }
        Command::Probe { path } => {
            // Read once: a project file is cheap JSON and must be recognized
            // before the audio probe, whose symphonia decoder logs an
            // error-level "probe reached EOF" for every non-audio input.
            let bytes = match std::fs::read(&path) {
                Ok(bytes) => bytes,
                Err(error) => {
                    return fail(
                        out,
                        pretty,
                        "probe",
                        "IO_ERROR",
                        &format!("cannot read {}: {error}", path.display()),
                        json!({ "path": hifishifter_editor_service::path_safety::display_path_str(&path.to_string_lossy()) }),
                        &started,
                    )
                }
            };
            if let Ok(pf) = hifishifter_kernel::project::load_project_file(&bytes) {
                let result = json!({
                    "kind": "project",
                    "path": hifishifter_editor_service::path_safety::display_path_str(&path.to_string_lossy()),
                    "name": pf.name,
                    "version": pf.version,
                    "tracks": pf.timeline.tracks.len(),
                    "clips": pf.timeline.clips.len(),
                });
                emit(
                    out,
                    &envelope::success("probe", None, result, elapsed_ms(&started)),
                    pretty,
                );
                return 0;
            }
            if let Some(info) = hifishifter_kernel::audio_utils::try_read_audio_header_only(&path) {
                let result = json!({
                    "kind": "audio",
                    "path": hifishifter_editor_service::path_safety::display_path_str(&path.to_string_lossy()),
                    "sample_rate": info.sample_rate,
                    "channels": info.channels,
                    "frames": info.total_frames,
                    "duration_sec": info.duration_sec,
                });
                emit(
                    out,
                    &envelope::success("probe", None, result, elapsed_ms(&started)),
                    pretty,
                );
                return 0;
            }
            let error = hifishifter_kernel::project::load_project_file(&bytes)
                .err()
                .unwrap_or_else(|| "not a HiFiShifter project or audio file".to_string());
            fail(
                out,
                pretty,
                "probe",
                "PROJECT_INVALID",
                &error,
                json!({ "path": hifishifter_editor_service::path_safety::display_path_str(&path.to_string_lossy()) }),
                &started,
            )
        }
        Command::Query {
            project,
            request,
            kind,
            track_id,
            root_track_id,
            clip_id,
            param,
            take_id,
            path,
            library_id,
            phrase_ids,
            reference_track_id,
            start_frame,
            frame_count,
            start_sec,
            end_sec,
            offset,
            limit,
            include_waveform,
            fields,
        } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return fail_from(out, pretty, "query", &failure.value(), &started);
            }
            let query: QueryRequest = if let Some(request) = request {
                match read_json_input(&request).and_then(|value| {
                    serde_json::from_value::<QueryRequest>(value).map_err(|error| {
                        InputError::new(format!("invalid QueryRequest: {error}"), json!({}))
                    })
                }) {
                    Ok(query) => query,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "query",
                            "INVALID_ARGUMENT",
                            &error.message,
                            error.details,
                            &started,
                        )
                    }
                }
            } else {
                let Some(kind) = kind else {
                    return fail(
                        out,
                        pretty,
                        "query",
                        "INVALID_ARGUMENT",
                        "--kind or --request is required",
                        json!({ "missing": "kind" }),
                        &started,
                    );
                };
                let kind_name = kind.as_str();
                let frame_kind = matches!(kind_name, "curve" | "static" | "param_blocks");
                let seconds_kind = matches!(kind_name, "beat_position" | "phrases");
                let mut object = serde_json::Map::new();
                object.insert("kind".into(), json!(kind_name));
                if let Some(value) = track_id {
                    object.insert("track_id".into(), json!(value));
                }
                if let Some(value) = root_track_id {
                    object.insert("root_track_id".into(), json!(value));
                }
                if let Some(value) = clip_id {
                    object.insert("clip_id".into(), json!(value));
                }
                if let Some(value) = param {
                    object.insert("param".into(), json!(value));
                }
                if let Some(value) = take_id {
                    object.insert("take_id".into(), json!(value));
                }
                if let Some(value) = path {
                    let resolved = match hifishifter_headless::cli_paths::resolve_cli_path(
                        &value,
                        &session.config.workspace,
                    ) {
                        Ok(path) => path,
                        Err(failure) => {
                            return fail_from(out, pretty, "query", &failure.value(), &started)
                        }
                    };
                    object.insert("path".into(), json!(resolved.to_string_lossy()));
                }
                if let Some(value) = library_id {
                    object.insert("library_id".into(), json!(value));
                }
                if !phrase_ids.is_empty() {
                    object.insert("phrase_ids".into(), json!(phrase_ids));
                }
                if let Some(value) = reference_track_id {
                    object.insert("reference_track_id".into(), json!(value));
                }
                if let Some(value) = start_frame {
                    object.insert("start_frame".into(), json!(value));
                }
                if let Some(value) = frame_count {
                    object.insert("frame_count".into(), json!(value));
                }
                if let Some(value) = offset {
                    object.insert("offset".into(), json!(value));
                }
                if let Some(value) = limit {
                    object.insert("limit".into(), json!(value));
                }
                if include_waveform {
                    object.insert("include_waveform".into(), json!(true));
                }
                if let Some(value) = fields {
                    object.insert(
                        "fields".into(),
                        json!(value
                            .split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .collect::<Vec<_>>()),
                    );
                }
                match (start_sec, end_sec) {
                    (Some(start), Some(end)) => {
                        if !start.is_finite() || !end.is_finite() || start < 0.0 || end <= start {
                            return fail(
                                out,
                                pretty,
                                "query",
                                "INVALID_ARGUMENT",
                                "--start-sec and --end-sec must be finite, with 0 <= start < end",
                                json!({ "start_sec": start, "end_sec": end }),
                                &started,
                            );
                        }
                        if frame_kind {
                            let start_value = (start / 0.005).round();
                            let count_value = ((end - start) / 0.005).round();
                            if count_value < 1.0 {
                                return fail(
                                    out,
                                    pretty,
                                    "query",
                                    "INVALID_ARGUMENT",
                                    "the time window is shorter than one 5 ms frame",
                                    json!({ "start_sec": start, "end_sec": end, "frame_period_ms": 5.0 }),
                                    &started,
                                );
                            }
                            object.insert("start_frame".into(), json!(start_value as u32));
                            object.insert("frame_count".into(), json!(count_value as u32));
                        } else if seconds_kind {
                            object.insert("project_start_sec".into(), json!(start));
                            object.insert("project_end_sec".into(), json!(end));
                        } else {
                            return fail(
                                out,
                                pretty,
                                "query",
                                "INVALID_ARGUMENT",
                                &format!("--start-sec/--end-sec are not supported for query kind '{kind_name}'"),
                                json!({ "kind": kind_name, "accepted_kinds": ["beat_position", "phrases", "curve", "static", "param_blocks"] }),
                                &started,
                            );
                        }
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return fail(
                            out,
                            pretty,
                            "query",
                            "INVALID_ARGUMENT",
                            "--start-sec and --end-sec must be given together",
                            json!({ "start_sec": start_sec, "end_sec": end_sec }),
                            &started,
                        );
                    }
                    (None, None) => {}
                }
                match serde_json::from_value::<QueryRequest>(Value::Object(object)) {
                    Ok(query) => query,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "query",
                            "INVALID_ARGUMENT",
                            &error.to_string(),
                            json!({}),
                            &started,
                        )
                    }
                }
            };
            let mut result = hifishifter_headless::session::execute_with_timeout(
                &session,
                EditorRequest::Query(query),
                timeout_secs,
            );
            if result.get("ok").and_then(Value::as_bool) == Some(false) {
                return fail_from(out, pretty, "query", &result, &started);
            }
            if result
                .get("data")
                .and_then(|data| data.get("analysis_pending"))
                .and_then(Value::as_bool)
                == Some(true)
            {
                let hint = hifishifter_headless::cli_i18n::t(
                    hifishifter_headless::cli_i18n::active_locale(),
                    "cli.hint.analysis_pending_wait_ready",
                );
                if let Some(object) = result.as_object_mut() {
                    object.insert("hint".into(), json!(hint));
                }
            }
            emit(
                out,
                &envelope::success("query", Some(brief(&session)), result, elapsed_ms(&started)),
                pretty,
            );
            0
        }
        Command::WaitReady {
            project,
            target,
            track_id,
            clip_id,
            root_track_id,
            timeout_ms,
        } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return fail_from(out, pretty, "wait-ready", &failure.value(), &started);
            }
            let request = WaitRequest {
                targets: vec![target.into()],
                track_ids: (!track_id.is_empty()).then_some(track_id),
                clip_ids: (!clip_id.is_empty()).then_some(clip_id),
                trigger_analysis: None,
                timeout_ms,
                library_id: None,
                phrase_ids: None,
                root_track_id,
                project_start_sec: None,
                project_end_sec: None,
                reference_track_id: None,
            };
            let result = hifishifter_headless::session::execute_with_timeout(
                &session,
                EditorRequest::Wait(request),
                timeout_secs,
            );
            if result.get("ok").and_then(Value::as_bool) == Some(false) {
                return fail_from(out, pretty, "wait-ready", &result, &started);
            }
            emit(
                out,
                &envelope::success(
                    "wait-ready",
                    Some(brief(&session)),
                    result,
                    elapsed_ms(&started),
                ),
                pretty,
            );
            0
        }
        Command::Capabilities {
            project,
            track,
            summary,
        } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return fail_from(out, pretty, "capabilities", &failure.value(), &started);
            }
            let request = EditorRequest::Capabilities(TargetRequest {
                track_id: track,
                summary: if summary { Some(true) } else { None },
            });
            let result = hifishifter_headless::session::execute_with_timeout(
                &session,
                request,
                timeout_secs,
            );
            if result.get("ok").and_then(Value::as_bool) == Some(false) {
                return fail_from(out, pretty, "capabilities", &result, &started);
            }
            emit(
                out,
                &envelope::success(
                    "capabilities",
                    Some(brief(&session)),
                    result,
                    elapsed_ms(&started),
                ),
                pretty,
            );
            0
        }
        Command::Edit {
            project,
            request,
            operations,
            save,
            save_as,
            dry_run,
            expected_revision,
            idempotency_key,
            label,
        } => {
            let save_as = match save_as {
                Some(raw) => match hifishifter_headless::cli_paths::resolve_cli_path(
                    &raw.to_string_lossy(),
                    &config.workspace,
                ) {
                    Ok(path) => Some(path),
                    Err(failure) => {
                        return fail_from(out, pretty, "edit", &failure.value(), &started)
                    }
                },
                None => None,
            };
            add_project_root(&mut config, &project);
            if let Some(path) = &save_as {
                add_output_root(&mut config, path);
            }
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return fail_from(out, pretty, "edit", &failure.value(), &started);
            }
            let mut expected_revision_source = "explicit";
            let mut edit: EditRequest = if let Some(request) = request {
                let value = match read_json_input(&request) {
                    Ok(value) => value,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "edit",
                            "INVALID_ARGUMENT",
                            &error.message,
                            error.details,
                            &started,
                        )
                    }
                };
                let mut edit: EditRequest = match serde_json::from_value(value) {
                    Ok(edit) => edit,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "edit",
                            "INVALID_ARGUMENT",
                            &format!("invalid EditRequest: {error}"),
                            json!({}),
                            &started,
                        )
                    }
                };
                if edit.expected_revision.is_none() && edit.expected_scope.is_none() {
                    edit.expected_revision = expected_revision.clone();
                }
                if edit.idempotency_key.trim().is_empty() {
                    if let Some(key) = &idempotency_key {
                        edit.idempotency_key = key.clone();
                    }
                }
                if edit.label.is_none() {
                    edit.label = label.clone();
                }
                edit
            } else if let Some(operations) = operations {
                let text = match read_text_input(&operations.to_string_lossy()) {
                    Ok(text) => text,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "edit",
                            "INVALID_ARGUMENT",
                            &error.message,
                            error.details,
                            &started,
                        )
                    }
                };
                let ops: Vec<hifishifter_mcp::Operation> = match serde_json::from_str(&text) {
                    Ok(ops) => ops,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "edit",
                            "INVALID_ARGUMENT",
                            &format!("operations is not a JSON array of operations: {error}"),
                            json!({}),
                            &started,
                        )
                    }
                };
                EditRequest {
                    expected_revision: expected_revision.clone(),
                    expected_scope: None,
                    idempotency_key: idempotency_key
                        .clone()
                        .unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
                    label: label.clone(),
                    operations: ops,
                }
            } else {
                return fail(
                    out,
                    pretty,
                    "edit",
                    "INVALID_ARGUMENT",
                    "--request or --operations is required",
                    json!({}),
                    &started,
                );
            };
            if edit.expected_revision.is_none() && edit.expected_scope.is_none() {
                edit.expected_revision = Some(session.revision());
                expected_revision_source = "open";
            }
            if dry_run {
                let snapshot = {
                    let tl = session
                        .document
                        .timeline
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    tl.clone()
                };
                if let Some(expected) = &edit.expected_revision {
                    if session.revision() != *expected {
                        return fail(
                            out,
                            pretty,
                            "edit",
                            "REVISION_CONFLICT",
                            "the project changed since the revision you supplied",
                            json!({ "expected_revision": expected, "current_revision": session.revision(), "dry_run": true }),
                            &started,
                        );
                    }
                }
                if let Some(scope) = &edit.expected_scope {
                    let live = hifishifter_editor_service::scope::compute_scope_revisions(
                        &session,
                        &snapshot,
                        &session.document.control.instance_id,
                    );
                    if let Err(failure) =
                        hifishifter_editor_service::scope::check_scope_matches(&live, scope)
                    {
                        return fail_from(out, pretty, "edit", &failure.value(), &started);
                    }
                }
                let move_linked = session.document.ui_settings.lock_param_lines;
                match hifishifter_editor_service::draft::apply(
                    snapshot,
                    &edit.operations,
                    move_linked,
                    &session,
                ) {
                    Ok((_candidate, created, normalization, operation)) => {
                        let result = json!({
                            "dry_run": true,
                            "revision": session.revision(),
                            "created_ids": created,
                            "operation_receipts": operation,
                            "normalization_receipts": normalization,
                            "expected_revision_source": expected_revision_source,
                            "preflight": PreflightReport::passed(1),
                        });
                        emit(
                            out,
                            &envelope::success(
                                "edit",
                                Some(brief(&session)),
                                result,
                                elapsed_ms(&started),
                            ),
                            pretty,
                        );
                        return 0;
                    }
                    Err(failure) => {
                        return fail_from(out, pretty, "edit", &failure.value(), &started)
                    }
                }
            }
            let result = hifishifter_headless::session::execute_with_timeout(
                &session,
                EditorRequest::Edit(edit),
                timeout_secs,
            );
            if result.get("ok").and_then(Value::as_bool) == Some(false) {
                return fail_from(out, pretty, "edit", &result, &started);
            }
            let mut result = result;
            if expected_revision_source == "open" {
                result["expected_revision_source"] = json!("open");
            }
            if save {
                match session.save() {
                    Ok(saved) => result["saved"] = saved,
                    Err(failure) => {
                        return fail_from(out, pretty, "edit", &failure.value(), &started)
                    }
                }
            }
            if let Some(path) = save_as {
                match session.save_as(&path, overwrite) {
                    Ok(saved) => {
                        result["saved"] = saved;
                        let receipts = session
                            .normalization_receipts
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
                        if !receipts.is_empty() {
                            if let Some(array) = result["normalization_receipts"].as_array_mut() {
                                array.extend(receipts);
                            } else {
                                result["normalization_receipts"] = json!(receipts);
                            }
                        }
                    }
                    Err(failure) => {
                        return fail_from(out, pretty, "edit", &failure.value(), &started)
                    }
                }
            }
            emit(
                out,
                &envelope::success("edit", Some(brief(&session)), result, elapsed_ms(&started)),
                pretty,
            );
            0
        }
        Command::Render {
            project,
            request,
            output,
            tracks,
            track_ids,
            start_sec,
            end_sec,
            sample_rate,
            format,
            bit_depth,
            manifest,
            no_prepare_render,
        } => {
            let output = match output {
                Some(raw) => match hifishifter_headless::cli_paths::resolve_cli_path(
                    &raw.to_string_lossy(),
                    &config.workspace,
                ) {
                    Ok(path) => Some(path),
                    Err(failure) => {
                        return fail_from(out, pretty, "render", &failure.value(), &started)
                    }
                },
                None => None,
            };
            let manifest = match manifest {
                Some(raw) => match hifishifter_headless::cli_paths::resolve_cli_path(
                    &raw.to_string_lossy(),
                    &config.workspace,
                ) {
                    Ok(path) => Some(path),
                    Err(failure) => {
                        return fail_from(out, pretty, "render", &failure.value(), &started)
                    }
                },
                None => None,
            };
            add_project_root(&mut config, &project);
            if let Some(path) = &output {
                add_output_root(&mut config, path);
            }
            if let Some(path) = &manifest {
                add_output_root(&mut config, path);
            }
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return fail_from(out, pretty, "render", &failure.value(), &started);
            }
            let mut export: ExportAudioRequest = if let Some(request) = request {
                match read_json_input(&request).and_then(|value| {
                    serde_json::from_value::<ExportAudioRequest>(value).map_err(|error| {
                        InputError::new(format!("invalid ExportAudioRequest: {error}"), json!({}))
                    })
                }) {
                    Ok(export) => export,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "render",
                            "INVALID_ARGUMENT",
                            &error.message,
                            error.details,
                            &started,
                        )
                    }
                }
            } else {
                let Some(output) = output.clone() else {
                    return fail(
                        out,
                        pretty,
                        "render",
                        "INVALID_ARGUMENT",
                        "--output or --request is required",
                        json!({}),
                        &started,
                    );
                };
                let mut track_list: Vec<String> = track_ids.clone();
                if let Some(tracks) = &tracks {
                    if tracks == "all" || tracks == "audible" {
                        let tl = session
                            .document
                            .timeline
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let gains =
                            hifishifter_kernel::state::compute_track_output_gains(&tl.tracks);
                        for track in tl.tracks.iter().filter(|t| t.parent_id.is_none()) {
                            let has_clip = tl.clips.iter().any(|clip| {
                                tl.resolve_root_track_id(&clip.track_id).as_deref()
                                    == Some(track.id.as_str())
                            });
                            let audible = gains
                                .get(&track.id)
                                .is_some_and(|gain| !gain.muted && gain.solo_ok);
                            if has_clip && (tracks == "all" || audible) {
                                track_list.push(track.id.clone());
                            }
                        }
                    } else {
                        track_list.extend(
                            tracks
                                .split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(str::to_owned),
                        );
                    }
                }
                track_list.sort();
                track_list.dedup();
                if track_list.is_empty() {
                    return fail(
                        out,
                        pretty,
                        "render",
                        "INVALID_ARGUMENT",
                        "--tracks all or --track-id is required",
                        json!({}),
                        &started,
                    );
                }
                let start = start_sec.unwrap_or(0.0);
                let end = end_sec.unwrap_or_else(|| {
                    let tl = session
                        .document
                        .timeline
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    hifishifter_kernel::validation::latest_clip_end_sec(&tl).max(tl.project_sec)
                });
                let mut quality = serde_json::Map::new();
                if let Some(depth) = &bit_depth {
                    quality.insert("bit_depth".into(), json!(depth.as_str()));
                }
                let mut object = serde_json::Map::new();
                object.insert("output_path".into(), json!(output.to_string_lossy()));
                object.insert("start_sec".into(), json!(start));
                object.insert("end_sec".into(), json!(end));
                object.insert("track_ids".into(), json!(track_list));
                if let Some(sr) = sample_rate {
                    object.insert("sample_rate".into(), json!(sr));
                }
                if let Some(format) = format {
                    object.insert("format".into(), json!(format.as_str()));
                }
                if !quality.is_empty() {
                    object.insert("quality".into(), Value::Object(quality));
                }
                match serde_json::from_value::<ExportAudioRequest>(Value::Object(object)) {
                    Ok(export) => export,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "render",
                            "INVALID_ARGUMENT",
                            &error.to_string(),
                            json!({}),
                            &started,
                        )
                    }
                }
            };
            let mut warnings: Vec<Warning> = Vec::new();
            {
                let tl = session
                    .document
                    .timeline
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let latest = hifishifter_kernel::validation::latest_clip_end_sec(&tl);
                if export.end_sec > latest + 1e-9 {
                    let end_text = format!("{:.3}", export.end_sec);
                    let last_text = format!("{:.3}", latest);
                    let message = hifishifter_headless::cli_i18n::translate_template(
                        hifishifter_headless::cli_i18n::active_locale(),
                        "cli.warning.empty_tail",
                        &[("end", end_text.as_str()), ("last", last_text.as_str())],
                    );
                    warnings.push(
                        Warning::new("EMPTY_TAIL", message).with_path(export.output_path.clone()),
                    );
                }
            }
            let effective_overwrite = overwrite || export.overwrite.unwrap_or(false);
            if effective_overwrite {
                export.overwrite = Some(true);
                session.set_overwrite_allowed(true);
            }
            // A one-shot CLI process cannot rely on a separate `wait-ready`
            // process: the render cache state is per-process. Prepare the same
            // synchronous clip render `wait-ready --target clip-render` does
            // before the export preflight runs. `--no-prepare-render` keeps the
            // strict two-step workflow available.
            if !no_prepare_render && export.apply_pitch_edit.unwrap_or(true) {
                prepare_clip_render(&session);
            }
            session.authorize_output_paths(&request_output_paths(&EditorRequest::ExportAudio(
                export.clone(),
            )));
            let result = hifishifter_headless::session::execute_with_timeout(
                &session,
                EditorRequest::ExportAudio(export),
                timeout_secs,
            );
            if result.get("ok").and_then(Value::as_bool) == Some(false) {
                return fail_from(out, pretty, "render", &result, &started);
            }
            let mut result = result;
            result["provenance"] = hifishifter_headless::session::provenance_value(&session.config);
            if let Some(path) = &manifest {
                let manifest_value = match output_record_from_result(&result) {
                    Some(record) => OutputsManifest {
                        schema: OUTPUTS_SCHEMA.to_string(),
                        outputs: vec![record],
                    },
                    None => OutputsManifest {
                        schema: OUTPUTS_SCHEMA.to_string(),
                        outputs: Vec::new(),
                    },
                };
                let bytes = serde_json::to_vec_pretty(&manifest_value).unwrap_or_default();
                let text = path.to_string_lossy().to_string();
                match hifishifter_editor_service::path_safety::write_bytes_atomic(
                    &session,
                    &session.document.control,
                    &text,
                    "manifest",
                    &bytes,
                    effective_overwrite,
                ) {
                    Ok((written, _, _)) => {
                        result["manifest_path"] = json!(written.display());
                    }
                    Err(failure) => {
                        return fail_from(out, pretty, "render", &failure.value(), &started)
                    }
                }
            }
            emit(
                out,
                &envelope::success_with_warnings(
                    "render",
                    Some(brief(&session)),
                    result,
                    warnings,
                    elapsed_ms(&started),
                ),
                pretty,
            );
            0
        }
        Command::Preview {
            project,
            request,
            no_prepare_render,
        } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return fail_from(out, pretty, "preview", &failure.value(), &started);
            }
            let value = match read_json_input(&request) {
                Ok(value) => value,
                Err(error) => {
                    return fail(
                        out,
                        pretty,
                        "preview",
                        "INVALID_ARGUMENT",
                        &error.message,
                        error.details,
                        &started,
                    )
                }
            };
            let preview: hifishifter_mcp::RenderPreviewRequest = match serde_json::from_value(value)
            {
                Ok(preview) => preview,
                Err(error) => {
                    return fail(
                        out,
                        pretty,
                        "preview",
                        "INVALID_ARGUMENT",
                        &error.to_string(),
                        json!({}),
                        &started,
                    )
                }
            };
            if !no_prepare_render && preview.apply_pitch_edit.unwrap_or(true) {
                prepare_clip_render(&session);
            }
            let mut request = EditorRequest::RenderPreview(preview);
            if apply_cli_overwrite(&mut request, overwrite) {
                session.set_overwrite_allowed(true);
            }
            session.authorize_output_paths(&request_output_paths(&request));
            let result = hifishifter_headless::session::execute_with_timeout(
                &session,
                request,
                timeout_secs,
            );
            if result.get("ok").and_then(Value::as_bool) == Some(false) {
                return fail_from(out, pretty, "preview", &result, &started);
            }
            emit(
                out,
                &envelope::success(
                    "preview",
                    Some(brief(&session)),
                    result,
                    elapsed_ms(&started),
                ),
                pretty,
            );
            0
        }
        Command::Project { action } => match action {
            ProjectCommand::New {
                path,
                name,
                bpm,
                project_sec,
                base_scale,
                beats_per_bar,
            } => {
                let path = match hifishifter_headless::cli_paths::resolve_cli_path(
                    &path.to_string_lossy(),
                    &config.workspace,
                ) {
                    Ok(path) => path,
                    Err(failure) => {
                        return fail_from(out, pretty, "project new", &failure.value(), &started)
                    }
                };
                add_output_root(&mut config, &path);
                let session = HeadlessSession::new(config);
                let name =
                    name.or_else(|| path.file_stem().and_then(|s| s.to_str()).map(str::to_owned));
                match session.new_project_with(
                    &path,
                    name.as_deref(),
                    bpm,
                    project_sec,
                    base_scale.as_deref(),
                    beats_per_bar,
                ) {
                    Ok(value) => {
                        emit(
                            out,
                            &envelope::success("project new", None, value, elapsed_ms(&started)),
                            pretty,
                        );
                        0
                    }
                    Err(failure) => {
                        fail_from(out, pretty, "project new", &failure.value(), &started)
                    }
                }
            }
        },
        Command::Batch {
            manifest,
            jobs,
            fail_fast,
            skip_blocked,
            report,
            check,
            summary,
            max_errors,
        } => {
            if jobs == 0 || jobs > MAX_BATCH_JOBS {
                return fail(
                    out,
                    pretty,
                    "batch",
                    "INVALID_ARGUMENT",
                    &format!("--jobs must be between 1 and {MAX_BATCH_JOBS}"),
                    json!({ "jobs": jobs, "allowed": [1, MAX_BATCH_JOBS] }),
                    &started,
                );
            }
            let report = match report {
                Some(raw) => match hifishifter_headless::cli_paths::resolve_cli_path(
                    &raw.to_string_lossy(),
                    &config.workspace,
                ) {
                    Ok(path) => Some(path),
                    Err(failure) => {
                        return fail_from(out, pretty, "batch", &failure.value(), &started)
                    }
                },
                None => None,
            };
            if let Some(path) = &report {
                add_output_root(&mut config, path);
            }
            let Some(manifest) = manifest else {
                return fail(
                    out,
                    pretty,
                    "batch",
                    "INVALID_ARGUMENT",
                    "batch requires <MANIFEST>",
                    json!({
                        "reason": "batch_source_missing",
                        "hint": "Pass a hifs-headless-batch/1 manifest path; use hifs flow run for one-command input batches."
                    }),
                    &started,
                );
            };
            let input = match BatchInput::from_path(&manifest) {
                Ok(input) => input,
                Err(error) => {
                    return fail(
                        out,
                        pretty,
                        "batch",
                        &error.code,
                        &error.message,
                        error.details,
                        &started,
                    )
                }
            };
            if check {
                let options = CheckOptions {
                    summary,
                    max_errors,
                    jobs,
                    fail_fast,
                };
                let (summary, code) = check_batch(&input, &config, &options);
                let Some(code) = code else {
                    emit(
                        out,
                        &envelope::success("batch", None, summary, elapsed_ms(&started)),
                        pretty,
                    );
                    return 0;
                };
                let verdict = summary["preflight"]["verdict"]
                    .as_str()
                    .unwrap_or("blocked");
                let message = if verdict == "incomplete" {
                    "batch preflight incomplete: some steps could not be verified"
                } else {
                    "batch manifest check failed"
                };
                let value = envelope::failure_with_result(
                    "batch",
                    code,
                    message,
                    json!({ "check": true, "preflight_verdict": verdict }),
                    summary,
                    elapsed_ms(&started),
                );
                emit(out, &value, pretty);
                return envelope::exit_code_for(Some(code));
            }
            let opts = BatchOptions {
                jobs,
                fail_fast,
                skip_blocked,
                report_path: report.clone(),
            };
            match run_batch(&input, &opts, &config) {
                Err(error) => fail(
                    out,
                    pretty,
                    "batch",
                    &error.code,
                    &error.message,
                    error.details,
                    &started,
                ),
                Ok((batch_report, exit)) => {
                    let report_value = serde_json::to_value(&batch_report).unwrap_or(Value::Null);
                    if let Some(path) = &report {
                        let bytes = serde_json::to_vec_pretty(&report_value).unwrap_or_default();
                        let session = HeadlessSession::new(config.clone());
                        let text = path.to_string_lossy().to_string();
                        if let Err(failure) =
                            hifishifter_editor_service::path_safety::write_bytes_atomic(
                                &session,
                                &session.document.control,
                                &text,
                                "batch report",
                                &bytes,
                                config.overwrite,
                            )
                        {
                            return fail_from(out, pretty, "batch", &failure.value(), &started);
                        }
                    }
                    if batch_report.ok {
                        emit(
                            out,
                            &envelope::success("batch", None, report_value, elapsed_ms(&started)),
                            pretty,
                        );
                        0
                    } else {
                        let summary = &batch_report.summary;
                        let partial = summary.failed == 0 && summary.skipped > 0;
                        let code = if partial {
                            "BATCH_PARTIAL"
                        } else {
                            "BATCH_FAILED"
                        };
                        let message = if partial {
                            format!(
                                "batch completed: {} succeeded, {} skipped, {} failed",
                                summary.succeeded, summary.skipped, summary.failed
                            )
                        } else {
                            format!(
                                "batch failed: {} job(s) failed, {} skipped, {} succeeded",
                                summary.failed, summary.skipped, summary.succeeded
                            )
                        };
                        let value = envelope::failure_with_result(
                            "batch",
                            code,
                            &message,
                            json!({ "summary": report_value["summary"], "status": report_value["status"] }),
                            report_value,
                            elapsed_ms(&started),
                        );
                        emit(out, &value, pretty);
                        exit
                    }
                }
            }
        }
        Command::Flow { action } => match action {
            FlowCommand::List => match flow_builtins::list() {
                Ok(flows) => {
                    emit(
                        out,
                        &envelope::success(
                            "flow list",
                            None,
                            json!({ "flows": flows }),
                            elapsed_ms(&started),
                        ),
                        pretty,
                    );
                    0
                }
                Err(error) => fail(
                    out,
                    pretty,
                    "flow list",
                    &error.code,
                    &error.message,
                    error.details,
                    &started,
                ),
            },
            FlowCommand::Show {
                flow,
                set,
                definition,
                compiled,
            } => {
                let loaded = match flow::load_flow(&flow, &config.workspace) {
                    Ok(loaded) => loaded,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "flow show",
                            &error.code,
                            &error.message,
                            error.details,
                            &started,
                        )
                    }
                };
                let params = match flow::resolve_flow_params(&loaded.definition, &set) {
                    Ok(params) => params,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "flow show",
                            &error.code,
                            &error.message,
                            error.details,
                            &started,
                        )
                    }
                };
                let result = if compiled {
                    match flow::compile_flow_preview(&loaded.definition, &params, &config.workspace)
                    {
                        Ok(value) => value,
                        Err(error) => {
                            return fail(
                                out,
                                pretty,
                                "flow show",
                                &error.code,
                                &error.message,
                                error.details,
                                &started,
                            )
                        }
                    }
                } else if definition {
                    serde_json::to_value(flow::definition_with_effective_params(
                        &loaded.definition,
                        &params,
                    ))
                    .unwrap_or(Value::Null)
                } else {
                    let output_window = match flow::flow_output_window(&loaded.definition, &params)
                    {
                        Ok(value) => value,
                        Err(error) => {
                            return fail(
                                out,
                                pretty,
                                "flow show",
                                &error.code,
                                &error.message,
                                error.details,
                                &started,
                            )
                        }
                    };
                    json!({
                        "flow": loaded.summary,
                        "params": params,
                        "definition": flow::definition_with_effective_params(&loaded.definition, &params),
                        "output_window": output_window,
                        "step_catalog": flow_steps::catalog_json(),
                    })
                };
                emit(
                    out,
                    &envelope::success("flow show", None, result, elapsed_ms(&started)),
                    pretty,
                );
                0
            }
            FlowCommand::New { path, from, set } => {
                if path.is_none() && from.is_none() {
                    return fail(
                        out,
                        pretty,
                        "flow new",
                        "INVALID_ARGUMENT",
                        "flow new requires a target path or --from <FLOW>",
                        json!({
                            "reason": "flow_new_path_required",
                            "hint": "Use hifs flow new my-flow.hifs, or hifs flow new --from flatten-to-note my-flow.hifs."
                        }),
                        &started,
                    );
                }
                let source_id = from
                    .clone()
                    .unwrap_or_else(|| "flatten-to-note".to_string());
                let loaded = match flow::load_flow(&source_id, &config.workspace) {
                    Ok(loaded) => loaded,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "flow new",
                            &error.code,
                            &error.message,
                            error.details,
                            &started,
                        )
                    }
                };
                let params = match flow::resolve_flow_params(&loaded.definition, &set) {
                    Ok(params) => params,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "flow new",
                            &error.code,
                            &error.message,
                            error.details,
                            &started,
                        )
                    }
                };
                let definition =
                    flow::definition_with_effective_params(&loaded.definition, &params);
                let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                let target = match path {
                    Some(path) if path.is_absolute() => path,
                    Some(path) => cwd.join(path),
                    None => {
                        let stem = Path::new(&source_id)
                            .file_stem()
                            .and_then(|stem| stem.to_str())
                            .unwrap_or("flow");
                        cwd.join(format!("{stem}.hifs"))
                    }
                };
                let existed = target.exists();
                if existed && !config.overwrite {
                    return fail(
                        out,
                        pretty,
                        "flow new",
                        "MCP_OVERWRITE_DENIED",
                        &format!(
                            "flow file already exists; enable --overwrite or choose a new path: {}",
                            target.display()
                        ),
                        json!({
                            "path": target.to_string_lossy(),
                            "reason": "target_exists",
                            "overwrite": false,
                            "stage": "prepare",
                        }),
                        &started,
                    );
                }
                let text = flow::render_flow_text(&definition);
                if let Some(parent) = target.parent() {
                    if !parent.as_os_str().is_empty() {
                        if let Err(error) = std::fs::create_dir_all(parent) {
                            return fail(
                                out,
                                pretty,
                                "flow new",
                                "INVALID_ARGUMENT",
                                &format!(
                                    "cannot create flow directory '{}': {error}",
                                    parent.display()
                                ),
                                json!({ "reason": "flow_unwritable", "path": parent.to_string_lossy() }),
                                &started,
                            );
                        }
                    }
                }
                if let Err(error) = std::fs::write(&target, text.as_bytes()) {
                    return fail(
                        out,
                        pretty,
                        "flow new",
                        "INVALID_ARGUMENT",
                        &format!("cannot write flow '{}': {error}", target.display()),
                        json!({ "reason": "flow_unwritable", "path": target.to_string_lossy() }),
                        &started,
                    );
                }
                let result = json!({
                    "path": target.to_string_lossy(),
                    "bytes": text.len(),
                    "overwritten": existed,
                    "flow_id": source_id,
                });
                emit(
                    out,
                    &envelope::success("flow new", None, result, elapsed_ms(&started)),
                    pretty,
                );
                0
            }
            FlowCommand::Run {
                flow,
                input,
                input_dir,
                recursive,
                output,
                output_dir,
                name,
                step,
                set,
                format,
                jobs,
                fail_fast,
                skip_blocked,
                report,
                check,
                summary,
                max_errors,
                quiet,
            } => {
                let resolve = |raw: &Path| {
                    hifishifter_headless::cli_paths::resolve_cli_path(
                        &raw.to_string_lossy(),
                        &config.workspace,
                    )
                };
                let mut inputs = Vec::with_capacity(input.len());
                for raw in &input {
                    match resolve(raw) {
                        Ok(path) => inputs.push(path),
                        Err(failure) => {
                            return fail_from(out, pretty, "flow run", &failure.value(), &started)
                        }
                    }
                }
                let input_dir = match input_dir {
                    Some(raw) => match resolve(&raw) {
                        Ok(path) => Some(path),
                        Err(failure) => {
                            return fail_from(out, pretty, "flow run", &failure.value(), &started)
                        }
                    },
                    None => None,
                };
                let output = match output {
                    Some(raw) => match resolve(&raw) {
                        Ok(path) => Some(path),
                        Err(failure) => {
                            return fail_from(out, pretty, "flow run", &failure.value(), &started)
                        }
                    },
                    None => None,
                };
                let output_dir = match output_dir {
                    Some(raw) => match resolve(&raw) {
                        Ok(path) => Some(path),
                        Err(failure) => {
                            return fail_from(out, pretty, "flow run", &failure.value(), &started)
                        }
                    },
                    None => None,
                };
                let report = match report {
                    Some(raw) => match resolve(&raw) {
                        Ok(path) => Some(path),
                        Err(failure) => {
                            return fail_from(out, pretty, "flow run", &failure.value(), &started)
                        }
                    },
                    None => None,
                };
                let request = FlowRunRequest {
                    flow,
                    steps: step,
                    sets: set,
                    inputs,
                    input_dir,
                    recursive,
                    output,
                    output_dir,
                    name,
                    format: format.map(|value| value.as_str().to_string()),
                    jobs,
                    fail_fast,
                    skip_blocked,
                    check,
                    summary,
                    max_errors,
                    overwrite: config.overwrite,
                    report,
                };
                let outcome = flow::run_flow(&request, &config);
                if outcome.ok {
                    if !quiet {
                        let value = envelope::success_with_warnings(
                            "flow run",
                            None,
                            outcome.result.unwrap_or(Value::Null),
                            outcome.warnings,
                            elapsed_ms(&started),
                        );
                        emit(out, &value, pretty);
                    }
                    0
                } else {
                    let exit_code = outcome.exit_code();
                    let code = outcome.code.as_deref().unwrap_or("INTERNAL_ERROR");
                    let value = match outcome.result {
                        Some(result) => envelope::failure_with_result(
                            "flow run",
                            code,
                            &outcome.message,
                            outcome.details,
                            result,
                            elapsed_ms(&started),
                        ),
                        None => envelope::failure(
                            "flow run",
                            code,
                            &outcome.message,
                            outcome.details,
                            elapsed_ms(&started),
                        ),
                    };
                    if quiet {
                        emit(err, &value, pretty);
                    } else {
                        emit(out, &value, pretty);
                    }
                    exit_code
                }
            }
        },
        Command::Verify { report, deep } => verify_report(&report, deep, out, pretty, &started),
        Command::Tool { action } => match action {
            ToolCommand::List => {
                let env = DescribeEnv::from_config(&config);
                let describe = describe_value(false, &env);
                let result = json!({ "tools": describe["tools"] });
                emit(
                    out,
                    &envelope::success("tool list", None, result, elapsed_ms(&started)),
                    pretty,
                );
                0
            }
            ToolCommand::Schema { name } => {
                let schemas = hifishifter_mcp::server::export_contract_schemas();
                let schema = schemas["tools"].get(&name).cloned().unwrap_or(Value::Null);
                if schema.is_null() {
                    return fail(
                        out,
                        pretty,
                        "tool schema",
                        "INVALID_ARGUMENT",
                        &format!("unknown tool '{name}'"),
                        json!({ "tool": name }),
                        &started,
                    );
                }
                let result = json!({ "name": name, "input_schema": schema });
                emit(
                    out,
                    &envelope::success("tool schema", None, result, elapsed_ms(&started)),
                    pretty,
                );
                0
            }
            ToolCommand::Call {
                name,
                project,
                request,
            } => {
                if let Some(project) = &project {
                    add_project_root(&mut config, project);
                }
                let session = HeadlessSession::new(config);
                if let Some(project) = &project {
                    if let Err(failure) = session.open(project, false) {
                        return fail_from(out, pretty, "tool call", &failure.value(), &started);
                    }
                }
                let args = match request {
                    Some(request) => match read_json_input(&request) {
                        Ok(value) => value,
                        Err(error) => {
                            return fail(
                                out,
                                pretty,
                                "tool call",
                                "INVALID_ARGUMENT",
                                &error.message,
                                error.details,
                                &started,
                            )
                        }
                    },
                    None => json!({}),
                };
                let mut request = match editor_request_from_tool(&name, args) {
                    Ok(request) => request,
                    Err(error) => {
                        return fail(
                            out,
                            pretty,
                            "tool call",
                            "INVALID_ARGUMENT",
                            &error,
                            json!({ "tool": name }),
                            &started,
                        )
                    }
                };
                if apply_cli_overwrite(&mut request, overwrite) {
                    session.set_overwrite_allowed(true);
                }
                session.authorize_output_paths(&request_output_paths(&request));
                let result = hifishifter_headless::session::execute_with_timeout(
                    &session,
                    request,
                    timeout_secs,
                );
                if result.get("ok").and_then(Value::as_bool) == Some(false) {
                    return fail_from(out, pretty, "tool call", &result, &started);
                }
                let project_brief = project.as_ref().map(|_| brief(&session));
                emit(
                    out,
                    &envelope::success("tool call", project_brief, result, elapsed_ms(&started)),
                    pretty,
                );
                0
            }
        },
        Command::Guide { topic } => match topic {
            Some(topic) => match hifishifter_mcp::guide::guide_document(&topic) {
                Some(doc) => {
                    let _ = writeln!(out, "{}", doc.markdown);
                    0
                }
                None => fail(
                    out,
                    pretty,
                    "guide",
                    "INVALID_ARGUMENT",
                    &format!("unknown guide topic '{topic}'"),
                    json!({ "topic": topic }),
                    &started,
                ),
            },
            None => {
                for topic in hifishifter_mcp::guide::guide_topics() {
                    let _ = writeln!(out, "{topic}");
                }
                0
            }
        },
        Command::Mcp {
            stdio,
            http,
            project,
            allow_edit,
            allow_overwrite,
            http_token_file,
            http_info,
        } => {
            if !stdio && http.is_none() {
                return fail(
                    out,
                    pretty,
                    "mcp",
                    "INVALID_ARGUMENT",
                    "hifs mcp requires --stdio or --http",
                    json!({}),
                    &started,
                );
            }
            if stdio && (http_token_file.is_some() || http_info.is_some()) {
                return fail(
                    out,
                    pretty,
                    "mcp",
                    "INVALID_ARGUMENT",
                    "--http-token-file and --http-info require --http",
                    json!({ "reason": "http_only" }),
                    &started,
                );
            }
            config.allow_edit = allow_edit;
            config.overwrite = allow_overwrite;
            if let Some(project) = &project {
                add_project_root(&mut config, project);
            }
            let session = std::sync::Arc::new(HeadlessSession::new(config));
            if let Some(project) = &project {
                if let Err(failure) = session.open(project, false) {
                    return fail_from(out, pretty, "mcp", &failure.value(), &started);
                }
            }
            let backend =
                std::sync::Arc::new(hifishifter_headless::backend::HeadlessBackend::new(session));
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    return fail(
                        out,
                        pretty,
                        "mcp",
                        "INTERNAL_ERROR",
                        &error.to_string(),
                        json!({}),
                        &started,
                    )
                }
            };
            let cancel = tokio_util::sync::CancellationToken::new();
            let cancel_for_signal = cancel.clone();
            runtime.spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_for_signal.cancel();
                }
            });
            if stdio {
                return match runtime.block_on(hifishifter_mcp::server::serve_stdio(backend, cancel))
                {
                    Ok(()) => 0,
                    Err(error) => fail(
                        out,
                        pretty,
                        "mcp",
                        "INTERNAL_ERROR",
                        &error.to_string(),
                        json!({}),
                        &started,
                    ),
                };
            }
            let addr = http.unwrap_or_else(|| "127.0.0.1:0".to_string());
            let port = match parse_loopback_http_addr(&addr) {
                Ok(port) => port,
                Err(message) => {
                    return fail(
                        out,
                        pretty,
                        "mcp",
                        "INVALID_ARGUMENT",
                        &message,
                        json!({ "http": addr, "reason": "non_loopback" }),
                        &started,
                    )
                }
            };
            let auth = match resolve_mcp_http_auth(http_token_file.as_deref()) {
                Ok(auth) => auth,
                Err(McpHttpAuthError::Invalid { reason, message }) => {
                    return fail(
                        out,
                        pretty,
                        "mcp",
                        "INVALID_ARGUMENT",
                        &message,
                        json!({ "reason": reason }),
                        &started,
                    )
                }
                Err(McpHttpAuthError::Internal(message)) => {
                    return fail(
                        out,
                        pretty,
                        "mcp",
                        "INTERNAL_ERROR",
                        &message,
                        json!({}),
                        &started,
                    )
                }
            };
            match hifishifter_mcp::server::bind_local(port) {
                Ok((listener, bound)) => {
                    let url = format!("http://{bound}/mcp");
                    let info = json!({
                        "event": "mcp_http_listening",
                        "url": url,
                        "auth": "bearer",
                        "token": auth.token,
                    });
                    if let Some(path) = &http_info {
                        if let Err(error) = write_mcp_http_info(path, &info.to_string()) {
                            return fail(
                                out,
                                pretty,
                                "mcp",
                                "INVALID_ARGUMENT",
                                &format!("cannot write --http-info '{}': {error}", path.display()),
                                json!({ "path": path.display().to_string(), "reason": "http_info_write_failed" }),
                                &started,
                            );
                        }
                    }
                    let _ = writeln!(err, "hifs mcp listening on {url}");
                    if auth.generated {
                        let _ = writeln!(err, "{info}");
                    }
                    let served = runtime.block_on(hifishifter_mcp::server::serve(
                        listener, backend, auth.auth, cancel,
                    ));
                    if let Some(path) = &http_info {
                        let _ = std::fs::remove_file(path);
                    }
                    match served {
                        Ok(()) => 0,
                        Err(error) => fail(
                            out,
                            pretty,
                            "mcp",
                            "INTERNAL_ERROR",
                            &error,
                            json!({}),
                            &started,
                        ),
                    }
                }
                Err(error) => fail(
                    out,
                    pretty,
                    "mcp",
                    "INTERNAL_ERROR",
                    &error.to_string(),
                    json!({}),
                    &started,
                ),
            }
        }
    }
}

/// Accept only loopback HTTP addresses: 127.0.0.1, ::1 or localhost.
fn parse_loopback_http_addr(addr: &str) -> Result<u16, String> {
    let (host, port_text) = if let Some(rest) = addr.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return Err(format!("invalid http address '{addr}'"));
        };
        let host = &rest[..end];
        let tail = &rest[end + 1..];
        (host, tail.strip_prefix(':').unwrap_or("0"))
    } else if let Some(index) = addr.rfind(':') {
        (&addr[..index], &addr[index + 1..])
    } else {
        (addr, "0")
    };
    let port: u16 = port_text
        .parse()
        .map_err(|_| format!("invalid port in http address '{addr}'"))?;
    let loopback = host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1";
    if !loopback {
        return Err(format!(
            "hifs mcp --http only binds loopback addresses (127.0.0.1, ::1, localhost); got '{host}'"
        ));
    }
    Ok(port)
}

struct McpHttpAuth {
    auth: hifishifter_mcp::server::ServerAuth,
    token: String,
    generated: bool,
}

enum McpHttpAuthError {
    Invalid {
        reason: &'static str,
        message: String,
    },
    Internal(String),
}

/// Resolve the bearer token for `hifs mcp --http`: token file, then
/// `HIFS_MCP_HTTP_TOKEN`, then a freshly generated 256-bit token.
fn resolve_mcp_http_auth(token_file: Option<&Path>) -> Result<McpHttpAuth, McpHttpAuthError> {
    if let Some(path) = token_file {
        let text = std::fs::read_to_string(path).map_err(|error| McpHttpAuthError::Invalid {
            reason: "http_token_unreadable",
            message: format!(
                "cannot read --http-token-file '{}': {error}",
                path.display()
            ),
        })?;
        return mcp_http_auth_from_token(text.trim().to_string());
    }
    if let Some(value) = std::env::var_os("HIFS_MCP_HTTP_TOKEN") {
        return mcp_http_auth_from_token(value.to_string_lossy().trim().to_string());
    }
    match hifishifter_mcp::server::ServerAuth::generate() {
        Ok(auth) => {
            let token = auth.token().to_string();
            Ok(McpHttpAuth {
                auth,
                token,
                generated: true,
            })
        }
        Err(message) => Err(McpHttpAuthError::Internal(message)),
    }
}

fn mcp_http_auth_from_token(token: String) -> Result<McpHttpAuth, McpHttpAuthError> {
    if token.len() < 32 {
        return Err(McpHttpAuthError::Invalid {
            reason: "http_token_too_short",
            message: "the MCP HTTP bearer token must be at least 32 bytes".to_string(),
        });
    }
    let auth = hifishifter_mcp::server::ServerAuth::new(token.clone());
    Ok(McpHttpAuth {
        auth,
        token,
        generated: false,
    })
}

/// Atomically write the connection-info JSON for `--http-info`.
/// On Unix the file is created 0600.
fn write_mcp_http_info(path: &Path, payload: &str) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(payload.as_bytes())?;
    file.flush()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.as_file()
            .set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    file.persist(path).map_err(|error| error.error)?;
    Ok(())
}

#[cfg(test)]
mod i18n_tests {
    use super::*;
    use clap::CommandFactory;
    use hifishifter_headless::cli_i18n::{catalog_keys, t, Locale};

    #[test]
    fn every_cli_help_string_has_five_locale_translations() {
        let keys: Vec<&'static str> = catalog_keys(Locale::ZhCn).to_vec();
        assert!(!keys.is_empty());
        for locale in Locale::ALL {
            for key in &keys {
                assert!(
                    hifishifter_headless::cli_i18n::has_translation(locale, key),
                    "{} is missing a translation for key {}",
                    locale.as_str(),
                    key
                );
                assert!(
                    !t(locale, key).trim().is_empty(),
                    "{} has empty translation for {}",
                    locale.as_str(),
                    key
                );
            }
        }
    }

    #[test]
    fn every_translated_after_help_template_is_keyed() {
        let footer_keys = [
            "cli.help.footer.json",
            "cli.help.footer.guide",
            "cli.help.footer.mcp",
            "cli.help.footer.completions",
        ];
        let examples = t(Locale::ZhCn, "cli.help.examples_label");
        for locale in Locale::ALL {
            for key in footer_keys {
                let translated = t(locale, key);
                assert!(!translated.is_empty(), "{:?} missing {key}", locale);
                if locale != Locale::ZhCn {
                    assert_ne!(
                        translated,
                        t(Locale::ZhCn, key),
                        "{:?} did not translate {key}",
                        locale
                    );
                    assert!(
                        !translated.contains(&t(Locale::ZhCn, "cli.help.footer.zh_marker")),
                        "{:?} footer still Chinese: {translated}",
                        locale
                    );
                }
            }
            assert!(!examples.is_empty());
        }
    }

    #[test]
    fn localized_help_replaces_the_zh_cn_source() {
        for locale in [Locale::EnUs, Locale::JaJp, Locale::KoKr, Locale::ZhTw] {
            let command = hifishifter_headless::cli_i18n::localize_command(Cli::command(), locale);
            let help = command.clone().render_long_help().to_string();
            assert!(
                !help.contains(&t(Locale::ZhCn, "cli.help.examples_label")),
                "{} still shows the Chinese example label",
                locale.as_str()
            );
            assert!(
                !help.contains(&t(Locale::ZhCn, "cli.help.footer.json")),
                "{} still shows the Chinese footer",
                locale.as_str()
            );
        }
    }

    #[test]
    fn every_help_page_resolves_message_keys_in_every_locale() {
        fn assert_no_keys(command: &clap::Command, locale: Locale, path: &str) {
            let help = command.clone().render_long_help().to_string();
            for key in catalog_keys(Locale::ZhCn) {
                assert!(
                    !help.contains(key),
                    "{} help for {path} leaks message key {key}",
                    locale.as_str()
                );
            }
            for sub in command.get_subcommands() {
                if sub.is_hide_set() {
                    continue;
                }
                assert_no_keys(sub, locale, &format!("{path} {}", sub.get_name()));
            }
        }
        for locale in Locale::ALL {
            let command = hifishifter_headless::cli_i18n::localize_command(Cli::command(), locale);
            assert_no_keys(&command, locale, "hfs");
        }
    }
}

/// Candidates for the hidden `__complete` subcommand. It walks the clap
/// command tree so subcommands and flags stay in sync with the CLI surface.
///
/// [Why reuse main's command instead of calling `Cli::command()` again] The
/// Windows main-thread stack is 1 MiB by default; a second command-tree build
/// in debug builds overflows it (the pre-existing `__complete` flake). Reusing
/// the localized and parsed tree also keeps flags/copy from diverging.
fn completion_candidates(command: &clap::Command, words: &[String]) -> Vec<String> {
    let mut current = command;
    let mut index = 0usize;
    while index + 1 < words.len() {
        let word = words[index].as_str();
        if word.starts_with('-') {
            if let Some(long) = word.strip_prefix("--") {
                if !long.contains('=') {
                    if let Some(arg) = current
                        .get_arguments()
                        .find(|arg| arg.get_long() == Some(long))
                    {
                        let takes_value =
                            arg.get_num_args().is_some_and(|range| range.takes_values());
                        if takes_value
                            && index + 2 < words.len()
                            && !words[index + 1].starts_with('-')
                        {
                            index += 1;
                        }
                    }
                }
            }
            index += 1;
            continue;
        }
        if let Some(subcommand) = current.get_subcommands().find(|sub| sub.get_name() == word) {
            current = subcommand;
        }
        index += 1;
    }
    let partial = words.last().map(String::as_str).unwrap_or("");
    let mut candidates = Vec::new();
    if partial.starts_with('-') {
        for arg in current.get_arguments() {
            if let Some(long) = arg.get_long() {
                let flag = format!("--{long}");
                if flag.starts_with(partial) {
                    candidates.push(flag);
                }
            }
            if let Some(short) = arg.get_short() {
                let flag = format!("-{short}");
                if flag.starts_with(partial) {
                    candidates.push(flag);
                }
            }
        }
    } else {
        for subcommand in current.get_subcommands() {
            if subcommand.is_hide_set() {
                continue;
            }
            let name = subcommand.get_name();
            if name.starts_with(partial) {
                candidates.push(name.to_string());
            }
        }
    }
    candidates.sort();
    candidates.dedup();
    candidates
}
