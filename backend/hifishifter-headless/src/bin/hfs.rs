//! hfs — the HiFiShifter headless command-line interface.

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use hifishifter_headless::batch::{
    check_batch, output_record_from_result, run_batch, BatchInput, BatchOptions, OutputsManifest,
    MAX_BATCH_JOBS, OUTPUTS_SCHEMA,
};
use hifishifter_headless::config::HeadlessConfig;
use hifishifter_headless::describe::{describe_value, operation_detail, query_kind_detail, DescribeEnv};
use hifishifter_headless::envelope::{self, ExitClass, ProjectBrief, Warning};
use hifishifter_headless::request::{apply_cli_overwrite, request_output_paths};
use hifishifter_headless::session::HeadlessSession;
use hifishifter_headless::toolcall::editor_request_from_tool;
use hifishifter_mcp::{EditRequest, EditorRequest, ExportAudioRequest, QueryRequest};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;


#[derive(Parser)]
#[command(
    name = "hfs",
    bin_name = "hfs",
    version,
    about = "HiFiShifter 无头命令行（Headless CLI）",
    long_about = "HiFiShifter 无头命令行：离线编辑、渲染与批量处理 HiFiShifter 工程。\n\n\
全局旗标对每个子命令生效。stdout 只输出一个 JSON 信封（schema hfs-headless/1），诊断信息写 stderr。\n\
模型目录是进程级配置（--models-dir / HIFISHIFTER_MODELS_DIR）：换模型要换进程。\n\
用户设置来自 HIFISHIFTER_CONFIG_DIR（默认 App 配置目录）；--isolated 忽略它，使用代码默认值。\n\
运行 hfs describe 获取机器可读的能力清单；hfs guide cli 阅读完整手册。"
)]
struct Cli {
    /// 相对路径基准与默认可写根（默认：当前目录）
    #[arg(long, global = true, value_name = "DIR")]
    workspace: Option<PathBuf>,
    /// 额外只读根（可重复）
    #[arg(long = "allow-read", global = true, value_name = "DIR")]
    allow_read: Vec<PathBuf>,
    /// 额外可写根（可重复）
    #[arg(long = "allow-write", global = true, value_name = "DIR")]
    allow_write: Vec<PathBuf>,
    /// 允许覆盖已存在的输出（CLI 单门：--overwrite 或请求内 overwrite:true）
    #[arg(long, global = true)]
    overwrite: bool,
    /// 模型目录（进程级；也可用 HIFISHIFTER_MODELS_DIR）
    #[arg(long = "models-dir", global = true, value_name = "DIR")]
    models_dir: Option<PathBuf>,
    /// 忽略用户 UiSettings，使用代码默认值（可复现 CI）
    #[arg(long, global = true)]
    isolated: bool,
    /// 格式化输出 JSON（默认单行）
    #[arg(long, global = true)]
    pretty: bool,
    /// 单次请求的超时秒数（0 = 不限）
    #[arg(long, global = true, value_name = "SEC")]
    timeout: Option<u64>,
    /// 界面语言（zh-CN / zh-TW / en-US / ja-JP / ko-KR；默认跟随已保存的 App 语言）
    #[arg(long, global = true, value_enum, value_name = "LOCALE")]
    lang: Option<hifishifter_headless::cli_i18n::Locale>,
    /// 日志级别：off / low / medium / high（同 App 的日志档位；写到 stderr）
    #[arg(long = "log-level", global = true, value_enum, value_name = "LEVEL", default_value = "low")]
    log_level: LogLevelArg,
    /// 进度事件：off（默认）或 stderr（JSON Lines 写 stderr）
    #[arg(long, global = true, value_enum, value_name = "MODE", default_value = "off")]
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
    /// 机器可读能力清单：工具、操作、查询类型、路径、设置与错误码
    #[command(after_help = "示例:\n  hfs describe\n  hfs describe --operation transform_curve\n  hfs describe --query-kind curve\n  hfs describe --check\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Describe {
        /// 只显示一个 MCP 工具的输入 Schema
        #[arg(long, value_name = "NAME", conflicts_with_all = ["operation", "query_kind", "check"])]
        tool: Option<String>,
        /// 在 tools[] 中内联完整输入 Schema（约 88 KB）
        #[arg(long = "with-schemas")]
        with_schemas: bool,
        /// 只读环境检查：workspace 是否存在/可写、模型是否就绪（不创建目录）
        #[arg(long)]
        check: bool,
        /// 按名字查看一个 hfs_edit 操作：Schema 分支、required 与示例
        #[arg(long, value_name = "NAME", conflicts_with_all = ["tool", "query_kind", "check"])]
        operation: Option<String>,
        /// 按名字查看一个 hfs_query 查询类型：字段与示例
        #[arg(long = "query-kind", value_name = "KIND", conflicts_with_all = ["tool", "operation", "check"])]
        query_kind: Option<String>,
    },
    /// 校验工程文件（结构、媒体、哈希）
    #[command(after_help = "示例:\n  hfs validate song.hshp\n  hfs validate song.hshp --check-media --check-hashes\n  hfs validate song.hshp --for-render --strict\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Validate {
        /// 工程文件（.hshp / .hsp / .json）
        project: PathBuf,
        /// 检查引用的媒体文件是否存在
        #[arg(long = "check-media")]
        check_media: bool,
        /// 检查媒体哈希是否一致
        #[arg(long = "check-hashes")]
        check_hashes: bool,
        /// 把 warning 也视为失败
        #[arg(long)]
        strict: bool,
        /// 额外检查工程是否可渲染
        #[arg(long = "for-render")]
        for_render: bool,
    },
    /// 查看音频文件头或工程文件摘要
    #[command(after_help = "示例:\n  hfs probe clip.wav\n  hfs probe song.hshp\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Probe {
        /// 音频文件或工程文件路径
        path: PathBuf,
    },
    /// 执行一次 hfs_query（18 种查询类型）
    #[command(after_help = "示例:\n  hfs query song.hshp --kind timeline\n  hfs query song.hshp --kind clips --fields id,start_sec,length_sec\n  hfs query song.hshp --kind curve --track-id <root_track_id> --param pitch --start-sec 0 --end-sec 5\n  hfs query song.hshp --request query.json\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Query {
        /// 工程文件路径
        project: PathBuf,
        /// 完整 QueryRequest JSON 文件；"-" 从 stdin 读取
        #[arg(long, value_name = "FILE", conflicts_with_all = [
            "kind", "track_id", "root_track_id", "clip_id", "param", "take_id", "path",
            "library_id", "phrase_ids", "reference_track_id", "start_frame", "frame_count",
            "start_sec", "end_sec", "offset", "limit", "include_waveform", "fields"
        ])]
        request: Option<String>,
        /// 查询类型（18 种；与 hfs_query.kind 相同）
        #[arg(long, value_enum, value_name = "KIND")]
        kind: Option<QueryKindArg>,
        /// 目标轨道 id（curve / static / param_blocks 必填）
        #[arg(long = "track-id", value_name = "ID")]
        track_id: Option<String>,
        /// 根轨 id（track_id 的别名）
        #[arg(long = "root-track-id", value_name = "ID")]
        root_track_id: Option<String>,
        /// 目标 clip id
        #[arg(long = "clip-id", value_name = "ID")]
        clip_id: Option<String>,
        /// 参数 id（如 pitch）
        #[arg(long, value_name = "NAME")]
        param: Option<String>,
        /// MIDI take id（省略 = 当前 take）
        #[arg(long = "take-id", value_name = "ID")]
        take_id: Option<String>,
        /// kind=midi_file 的 .mid/.midi 文件路径
        #[arg(long, value_name = "PATH")]
        path: Option<String>,
        /// 音源库 id（kind=phrases）
        #[arg(long = "library-id", value_name = "ID")]
        library_id: Option<String>,
        /// 乐句 id（可重复；kind=phrases）
        #[arg(long = "phrase-id", value_name = "ID")]
        phrase_ids: Vec<String>,
        /// 参考轨 id
        #[arg(long = "reference-track-id", value_name = "ID")]
        reference_track_id: Option<String>,
        /// 起始帧（5ms 帧；与 --start-sec 互斥）
        #[arg(long = "start-frame", value_name = "N", conflicts_with_all = ["start_sec", "end_sec"])]
        start_frame: Option<u32>,
        /// 帧数（与 --end-sec 互斥）
        #[arg(long = "frame-count", value_name = "N", conflicts_with_all = ["start_sec", "end_sec"])]
        frame_count: Option<u32>,
        /// 时间窗起点（工程秒；按 kind 自动映射到帧或工程秒）
        #[arg(long = "start-sec", value_name = "SEC", conflicts_with_all = ["start_frame", "frame_count"])]
        start_sec: Option<f64>,
        /// 时间窗终点（与 --start-sec 成对）
        #[arg(long = "end-sec", value_name = "SEC", conflicts_with_all = ["start_frame", "frame_count"])]
        end_sec: Option<f64>,
        /// 分页偏移
        #[arg(long, value_name = "N")]
        offset: Option<usize>,
        /// 分页大小
        #[arg(long, value_name = "N")]
        limit: Option<usize>,
        /// clips：内联 waveform_preview 浮点数组（大）
        #[arg(long = "include-waveform")]
        include_waveform: bool,
        /// clips：逗号分隔的字段投影（如 id,start_sec,length_sec）
        #[arg(long, value_name = "FIELDS")]
        fields: Option<String>,
    },
    /// 对工程应用 hfs_edit 操作（47 种操作）
    #[command(after_help = "示例:\n  hfs edit song.hshp --operations ops.json --save\n  hfs edit song.hshp --operations ops.json --dry-run\n  hfs edit song.hshp --request edit.json --save-as song-fixed.hshp\n  echo '[{\"kind\":\"create_track\",\"client_id\":\"v\",\"name\":\"Voice\"}]' | hfs edit song.hshp --operations -\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Edit {
        /// 工程文件路径
        project: PathBuf,
        /// 完整 EditRequest JSON 文件；"-" 从 stdin 读取
        #[arg(long, value_name = "FILE", conflicts_with = "operations")]
        request: Option<String>,
        /// 只含 operations 数组的 JSON 文件；"-" 从 stdin 读取
        #[arg(long, value_name = "FILE", conflicts_with = "request")]
        operations: Option<PathBuf>,
        /// 成功后保存到当前工程文件
        #[arg(long, conflicts_with_all = ["save_as", "dry_run"])]
        save: bool,
        /// 成功后另存到该路径（并成为当前工程）
        #[arg(long = "save-as", value_name = "PATH", conflicts_with_all = ["save", "dry_run"])]
        save_as: Option<PathBuf>,
        /// 只预检（同样校验 revision）不提交
        #[arg(long = "dry-run", conflicts_with_all = ["save", "save_as"])]
        dry_run: bool,
        /// 期望的工程 revision（省略 = 以打开的文件为准）
        #[arg(long = "expected-revision", value_name = "REV")]
        expected_revision: Option<String>,
        /// 幂等键（Agent 语义；人类脚本可省略）
        #[arg(long = "idempotency-key", value_name = "KEY")]
        idempotency_key: Option<String>,
        /// 审计标签（Agent 语义；人类脚本可省略）
        #[arg(long, value_name = "TEXT")]
        label: Option<String>,
    },
    /// 导出混音音频（hfs_export_audio）
    #[command(after_help = "示例:\n  hfs render song.hshp --tracks all --output out.wav\n  hfs render song.hshp --track-id <root_track_id> --output out.wav --start-sec 0 --end-sec 10\n  hfs render song.hshp --request export.json --manifest out.outputs.json\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Render {
        /// 工程文件路径
        project: PathBuf,
        /// 完整 ExportAudioRequest JSON 文件；"-" 从 stdin 读取
        #[arg(long, value_name = "FILE", conflicts_with_all = [
            "output", "tracks", "track_ids", "start_sec", "end_sec", "sample_rate", "format", "bit_depth"
        ])]
        request: Option<String>,
        /// 输出音频路径（.wav / .mp3 / .flac）
        #[arg(long, value_name = "PATH")]
        output: Option<PathBuf>,
        /// "all"（所有有 clip 的根轨）或逗号分隔的根轨 id 列表
        #[arg(long, value_name = "LIST")]
        tracks: Option<String>,
        /// 根轨 id（可重复；与 --tracks 合并去重）
        #[arg(long = "track-id", value_name = "ID")]
        track_ids: Vec<String>,
        /// 导出起点（工程秒，默认 0）
        #[arg(long = "start-sec", value_name = "SEC")]
        start_sec: Option<f64>,
        /// 导出终点（工程秒，默认 max(最后 clip 末尾, project_sec)）
        #[arg(long = "end-sec", value_name = "SEC")]
        end_sec: Option<f64>,
        /// 输出采样率
        #[arg(long = "sample-rate", value_name = "HZ")]
        sample_rate: Option<u32>,
        /// 输出格式（wav / mp3 / flac；省略按扩展名推断）
        #[arg(long, value_enum, value_name = "FORMAT")]
        format: Option<ExportFormatArg>,
        /// 位深（i16 / i24 / f32）
        #[arg(long = "bit-depth", value_enum, value_name = "DEPTH")]
        bit_depth: Option<BitDepthArg>,
        /// 把输出清单（hfs-headless-outputs/1）写到该路径
        #[arg(long, value_name = "PATH")]
        manifest: Option<PathBuf>,
    },
    /// 渲染一段试听 WAV（hfs_render_preview）
    #[command(after_help = "示例:\n  hfs preview song.hshp --request preview.json\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Preview {
        /// 工程文件路径
        project: PathBuf,
        /// RenderPreviewRequest JSON 文件；"-" 从 stdin 读取
        #[arg(long, value_name = "FILE")]
        request: String,
    },
    /// 新建空白工程文件
    #[command(after_help = "示例:\n  hfs project new D:/work/voice.hshp --name voice\n  hfs project new voice.hshp --bpm 120 --project-sec 60\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Project {
        #[command(subcommand)]
        action: ProjectCommand,
    },
    /// 按清单批量执行工具步骤（单进程共享模型）
    #[command(after_help = "示例:\n  hfs batch flatten.json\n  hfs batch flatten.json --jobs 2 --fail-fast --report report.json\n  hfs batch flatten.json --check\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Batch {
        /// 批处理清单（hfs-headless-batch/1）；"-" 从 stdin 读取
        manifest: PathBuf,
        /// 并行 worker 数（1..=8，默认 1）
        #[arg(long, default_value_t = 1, value_name = "N")]
        jobs: usize,
        /// 首个 job 失败后停止（未执行的 job 标 BATCH_SKIPPED）
        #[arg(long = "fail-fast")]
        fail_fast: bool,
        /// 把 hfs-headless-report/1 另存到该路径
        #[arg(long, value_name = "PATH")]
        report: Option<PathBuf>,
        /// 只解析、校验、检查占位符与工具参数，不执行任何 step
        #[arg(long)]
        check: bool,
    },
    /// 核对批处理报告或输出清单里的文件字节数与 sha256
    #[command(after_help = "示例:\n  hfs verify report.json\n  hfs verify out.outputs.json --deep\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Verify {
        /// 批处理报告（hfs-headless-report/1）或输出清单（hfs-headless-outputs/1）
        report: PathBuf,
        /// 除字节数/sha256 外核对 WAV 头与帧数
        #[arg(long)]
        deep: bool,
    },
    /// 列出、查看或直接调用共享 MCP 工具（逃生口）
    #[command(after_help = "示例:\n  hfs tool list\n  hfs tool schema hfs_edit\n  hfs tool call hfs_get_context --project song.hshp\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Tool {
        #[command(subcommand)]
        action: ToolCommand,
    },
    /// 打印内嵌指南（含 cli / headless 主题）
    #[command(after_help = "示例:\n  hfs guide\n  hfs guide cli\n  hfs guide headless\n\n输出：指南正文（Markdown，非 JSON）；无主题时逐行列出全部主题。")]
    Guide {
        /// 指南主题（省略 = 列出全部主题）
        topic: Option<String>,
    },
    /// 以 stdio 或回环 HTTP 提供共享 MCP 服务
    #[command(after_help = "示例:\n  hfs mcp --stdio --project song.hshp --allow-edit --workspace D:/work/out\n  hfs mcp --http 127.0.0.1:9000 --workspace D:/work/out\n\n输出：MCP 帧（stdio）或 HTTP 服务；不是 JSON 信封。退出码：0 成功 / 2 用法 / 8 内部（服务退出）。")]
    Mcp {
        /// stdio 传输（推荐）
        #[arg(long, conflicts_with = "http")]
        stdio: bool,
        /// 回环 HTTP 地址，如 127.0.0.1:9000（省略端口 = 0）
        #[arg(long, num_args = 0..=1, default_missing_value = "127.0.0.1:0", value_name = "ADDR")]
        http: Option<String>,
        /// 启动时打开该工程（只读根）
        #[arg(long, value_name = "PATH")]
        project: Option<PathBuf>,
        /// 允许修改工程（默认只读）
        #[arg(long = "allow-edit")]
        allow_edit: bool,
        /// 允许覆盖已有输出
        #[arg(long = "allow-overwrite")]
        allow_overwrite: bool,
    },
    /// 打印 shell 补全脚本（bash / zsh / powershell / fish）
    #[command(after_help = "示例:\n  hfs completions bash > hfs.bash\n  hfs completions powershell | Out-File -Encoding utf8 hfs.ps1\n\n输出：shell 补全脚本（纯文本，非 JSON）。")]
    Completions {
        /// 目标 shell
        #[arg(value_enum, value_name = "SHELL")]
        shell: CompletionShell,
    },
    #[command(name = "__complete", hide = true)]
    Complete {
        /// 已输入的命令行词（最后一个为当前词）
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        words: Vec<String>,
    },
    /// 以 JSON 信封打印版本
    #[command(after_help = "示例:\n  hfs version\n  hfs --version\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Version,
}

#[derive(Subcommand)]
enum ProjectCommand {
    /// 新建空白 .hshp 工程文件
    #[command(after_help = "示例:\n  hfs project new D:/work/voice.hshp --name voice\n  hfs project new voice.hshp --bpm 120 --project-sec 60 --base-scale D --beats-per-bar 4\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    New {
        /// 新工程文件路径（.hshp）
        path: PathBuf,
        /// 工程名（默认取文件名）
        #[arg(long, value_name = "NAME")]
        name: Option<String>,
        /// 初始 BPM
        #[arg(long, value_name = "BPM")]
        bpm: Option<f64>,
        /// 工程长度（秒）
        #[arg(long = "project-sec", value_name = "SEC")]
        project_sec: Option<f64>,
        /// 基础音阶（如 C / D）
        #[arg(long = "base-scale", value_name = "KEY")]
        base_scale: Option<String>,
        /// 每小节拍数
        #[arg(long = "beats-per-bar", value_name = "N")]
        beats_per_bar: Option<u32>,
    },
}

#[derive(Subcommand)]
enum ToolCommand {
    /// 列出 26 个共享 MCP 工具
    #[command(after_help = "示例:\n  hfs tool list\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    List,
    /// 打印一个共享 MCP 工具的输入 Schema
    #[command(after_help = "示例:\n  hfs tool schema hfs_edit\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Schema {
        /// 共享 MCP 工具名（如 hfs_edit）
        name: String,
    },
    /// 直接调用一个共享 MCP 工具（逃生口）
    #[command(after_help = "示例:\n  hfs tool call hfs_get_context --project song.hshp\n  hfs tool call hfs_query --request query.json\n\n输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。")]
    Call {
        /// 共享 MCP 工具名（如 hfs_edit）
        name: String,
        /// 先打开该工程
        #[arg(long, value_name = "PATH")]
        project: Option<PathBuf>,
        /// 工具参数 JSON 文件；"-" 从 stdin 读取
        #[arg(long, value_name = "FILE")]
        request: Option<String>,
    },
}

fn main() {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    // Resolve the locale before clap builds --help, then localize the whole
    // command tree so every help string follows --lang / HIFISHIFTER_LANG /
    // the saved App locale / the OS locale.
    let locale = hifishifter_headless::cli_i18n::resolve_locale(
        hifishifter_headless::cli_i18n::locale_from_args(&args),
    );
    hifishifter_headless::cli_i18n::set_active_locale(locale);
    let command = hifishifter_headless::cli_i18n::localize_command(Cli::command(), locale);
    let matches = match command.try_get_matches_from(&args) {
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
    let code = run_with(cli, &mut stdout, &mut stderr);
    hifishifter_headless::cli_progress::emit(
        "finish",
        json!({
            "command": progress_command,
            "exit_code": code,
            "elapsed_ms": progress_started.elapsed().as_millis() as u64,
        }),
    );
    std::process::exit(code);
}

fn handle_clap_error(error: clap::Error, args: &[std::ffi::OsString]) -> ! {
    use clap::error::ErrorKind;
    match error.kind() {
        ErrorKind::DisplayHelp
        | ErrorKind::DisplayVersion
        | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand => {
            let _ = error.print();
            std::process::exit(0);
        }
        _ => {
            let command = command_name_from_argv(args);
            let message = error.to_string();
            let first = message
                .lines()
                .next()
                .unwrap_or("invalid arguments")
                .trim_start_matches("error: ")
                .trim()
                .to_string();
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

fn emit(out: &mut dyn Write, value: &Value, pretty: bool) {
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
        path: session.current_project_path().map(|p| p.to_string_lossy().to_string()),
        revision: session.revision(),
    }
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
    let code = value.get("code").and_then(Value::as_str).unwrap_or("INTERNAL_ERROR");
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
        Self { message: message.into(), details }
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
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut text)
            .map_err(|error| InputError::new(format!("cannot read request from stdin: {error}"), json!({})))?;
        return serde_json::from_str(&text)
            .map_err(|error| InputError::new(format!("request from stdin is not valid JSON: {error}"), json!({})));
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
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut text)
            .map_err(|error| InputError::new(format!("cannot read from stdin: {error}"), json!({})))?;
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
    })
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
        "hfs-headless-report/1" => value
            .get("jobs")
            .and_then(Value::as_array)
            .map(|jobs| {
                jobs.iter()
                    .filter_map(|job| job.get("outputs").and_then(Value::as_array))
                    .flat_map(|outputs| outputs.iter().cloned())
                    .collect()
            })
            .unwrap_or_default(),
        "hfs-headless-outputs/1" => value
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
                "not a hfs-headless-report/1 batch report or a hfs-headless-outputs/1 outputs manifest",
                json!({ "schema": schema, "path": report_path.to_string_lossy() }),
                started,
            )
        }
    };
    let mut checked = 0usize;
    let mut failures: Vec<Value> = Vec::new();
    for output in &outputs {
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
                        }
                        Err(error) => failures.push(json!({"path": path, "reason": "wav_header_unreadable", "message": error.to_string()})),
                    }
                }
            }
            Err(error) => failures.push(json!({"path": path, "reason": "missing", "message": error.to_string()})),
        }
    }
    let result = json!({ "checked": checked, "failures": failures });
    if failures.is_empty() {
        emit(out, &envelope::success("verify", None, result, elapsed_ms(started)), pretty);
        0
    } else {
        let message = format!("verify found {} problem(s) in {} output(s)", failures.len(), checked);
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

fn run_with(cli: Cli, out: &mut dyn Write, err: &mut dyn Write) -> i32 {
    let started = Instant::now();
    let Cli {
        workspace,
        allow_read,
        allow_write,
        overwrite,
        models_dir,
        isolated,
        pretty,
        timeout,
        lang,
        log_level,
        progress,
        command,
    } = cli;
    let locale = lang.unwrap_or_else(|| hifishifter_headless::cli_i18n::resolve_locale(None));
    hifishifter_headless::cli_i18n::set_active_locale(locale);
    let timeout_secs = timeout.unwrap_or(0);
    let mut config = HeadlessConfig::default();
    if let Some(workspace) = workspace {
        config.workspace = workspace;
    }
    config.allow_read = allow_read;
    config.allow_write = allow_write;
    config.overwrite = overwrite;
    config.models_dir = models_dir;
    config.isolated = isolated;
    config.timeout_secs = timeout_secs;
    config.allow_edit = true;
    hifishifter_headless::cli_log::init(log_level.to_verbosity());
    hifishifter_headless::cli_progress::set_enabled(progress == ProgressMode::Stderr);
    log::info!("hfs command starting (workspace={})", config.workspace.display());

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
                None => fail(out, pretty, "completions", "INVALID_ARGUMENT", "unknown shell", json!({ "shell": shell.as_str() }), &started),
            }
        }
        Command::Complete { words } => {
            for candidate in completion_candidates(&words) {
                let _ = writeln!(out, "{candidate}");
            }
            0
        }
        Command::Version => {
            let result = json!({
                "version": env!("CARGO_PKG_VERSION"),
                "protocol_version": 1,
                "build": "headless",
            });
            emit(out, &envelope::success("version", None, result, elapsed_ms(&started)), pretty);
            0
        }
        Command::Describe { tool, with_schemas, check, operation, query_kind } => {
            if let Some(tool) = tool {
                let schemas = hifishifter_mcp::server::export_contract_schemas();
                let schema = schemas["tools"].get(&tool).cloned().unwrap_or(Value::Null);
                if schema.is_null() {
                    return fail(out, pretty, "describe", "INVALID_ARGUMENT", &format!("unknown tool '{tool}'"), json!({ "tool": tool }), &started);
                }
                let result = json!({ "tool": tool, "input_schema": schema });
                emit(out, &envelope::success("describe", None, result, elapsed_ms(&started)), pretty);
                return 0;
            }
            if let Some(operation) = operation {
                return match operation_detail(&operation) {
                    Ok(detail) => {
                        emit(out, &envelope::success("describe", None, detail, elapsed_ms(&started)), pretty);
                        0
                    }
                    Err(message) => fail(out, pretty, "describe", "INVALID_ARGUMENT", &message, json!({ "operation": operation }), &started),
                };
            }
            if let Some(kind) = query_kind {
                return match query_kind_detail(&kind) {
                    Ok(detail) => {
                        emit(out, &envelope::success("describe", None, detail, elapsed_ms(&started)), pretty);
                        0
                    }
                    Err(message) => fail(out, pretty, "describe", "INVALID_ARGUMENT", &message, json!({ "query_kind": kind }), &started),
                };
            }
            let env = DescribeEnv::from_config(&config);
            let mut value = describe_value(with_schemas, &env);
            if check {
                value["check"] = describe_check(&config);
            }
            emit(out, &envelope::success("describe", None, value, elapsed_ms(&started)), pretty);
            0
        }
        Command::Validate { project, check_media, check_hashes, strict, for_render } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            match session.open(&project, false) {
                Err(failure) => fail_from(out, pretty, "validate", &failure.value(), &started),
                Ok(_) => {
                    let result = hifishifter_headless::validate::validate_session(
                        &session, check_media, check_hashes, strict, for_render,
                    );
                    let ok = result.get("ok").and_then(Value::as_bool).unwrap_or(false);
                    if ok {
                        emit(out, &envelope::success("validate", Some(brief(&session)), result, elapsed_ms(&started)), pretty);
                        0
                    } else {
                        let errors = result["summary"]["errors"].as_u64().unwrap_or(0);
                        let warnings = result["summary"]["warnings"].as_u64().unwrap_or(0);
                        let message = format!("validation failed: {errors} error(s), {warnings} warning(s)");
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
            if let Some(info) = hifishifter_kernel::audio_utils::try_read_audio_header_only(&path) {
                let result = json!({
                    "kind": "audio",
                    "path": path.to_string_lossy(),
                    "sample_rate": info.sample_rate,
                    "channels": info.channels,
                    "frames": info.total_frames,
                    "duration_sec": info.duration_sec,
                });
                emit(out, &envelope::success("probe", None, result, elapsed_ms(&started)), pretty);
                return 0;
            }
            match std::fs::read(&path) {
                Ok(bytes) => match hifishifter_kernel::project::load_project_file(&bytes) {
                    Ok(pf) => {
                        let result = json!({
                            "kind": "project",
                            "path": path.to_string_lossy(),
                            "name": pf.name,
                            "version": pf.version,
                            "tracks": pf.timeline.tracks.len(),
                            "clips": pf.timeline.clips.len(),
                        });
                        emit(out, &envelope::success("probe", None, result, elapsed_ms(&started)), pretty);
                        0
                    }
                    Err(error) => fail(out, pretty, "probe", "PROJECT_INVALID", &error, json!({ "path": path.to_string_lossy() }), &started),
                },
                Err(error) => fail(
                    out,
                    pretty,
                    "probe",
                    "IO_ERROR",
                    &format!("cannot read {}: {error}", path.display()),
                    json!({ "path": path.to_string_lossy() }),
                    &started,
                ),
            }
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
                    serde_json::from_value::<QueryRequest>(value)
                        .map_err(|error| InputError::new(format!("invalid QueryRequest: {error}"), json!({})))
                }) {
                    Ok(query) => query,
                    Err(error) => {
                        return fail(out, pretty, "query", "INVALID_ARGUMENT", &error.message, error.details, &started)
                    }
                }
            } else {
                let Some(kind) = kind else {
                    return fail(out, pretty, "query", "INVALID_ARGUMENT", "--kind or --request is required", json!({ "missing": "kind" }), &started);
                };
                let kind_name = kind.as_str();
                let frame_kind = matches!(kind_name, "curve" | "static" | "param_blocks");
                let seconds_kind = matches!(kind_name, "beat_position" | "phrases");
                let mut object = serde_json::Map::new();
                object.insert("kind".into(), json!(kind_name));
                if let Some(value) = track_id { object.insert("track_id".into(), json!(value)); }
                if let Some(value) = root_track_id { object.insert("root_track_id".into(), json!(value)); }
                if let Some(value) = clip_id { object.insert("clip_id".into(), json!(value)); }
                if let Some(value) = param { object.insert("param".into(), json!(value)); }
                if let Some(value) = take_id { object.insert("take_id".into(), json!(value)); }
                if let Some(value) = path { object.insert("path".into(), json!(value)); }
                if let Some(value) = library_id { object.insert("library_id".into(), json!(value)); }
                if !phrase_ids.is_empty() { object.insert("phrase_ids".into(), json!(phrase_ids)); }
                if let Some(value) = reference_track_id { object.insert("reference_track_id".into(), json!(value)); }
                if let Some(value) = start_frame { object.insert("start_frame".into(), json!(value)); }
                if let Some(value) = frame_count { object.insert("frame_count".into(), json!(value)); }
                if let Some(value) = offset { object.insert("offset".into(), json!(value)); }
                if let Some(value) = limit { object.insert("limit".into(), json!(value)); }
                if include_waveform { object.insert("include_waveform".into(), json!(true)); }
                if let Some(value) = fields {
                    object.insert(
                        "fields".into(),
                        json!(value.split(',').map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>()),
                    );
                }
                match (start_sec, end_sec) {
                    (Some(start), Some(end)) => {
                        if !start.is_finite() || !end.is_finite() || start < 0.0 || end <= start {
                            return fail(out, pretty, "query", "INVALID_ARGUMENT", "--start-sec and --end-sec must be finite, with 0 <= start < end", json!({ "start_sec": start, "end_sec": end }), &started);
                        }
                        if frame_kind {
                            let start_value = (start / 0.005).round();
                            let count_value = ((end - start) / 0.005).round();
                            if count_value < 1.0 {
                                return fail(out, pretty, "query", "INVALID_ARGUMENT", "the time window is shorter than one 5 ms frame", json!({ "start_sec": start, "end_sec": end, "frame_period_ms": 5.0 }), &started);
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
                        return fail(out, pretty, "query", "INVALID_ARGUMENT", "--start-sec and --end-sec must be given together", json!({ "start_sec": start_sec, "end_sec": end_sec }), &started);
                    }
                    (None, None) => {}
                }
                match serde_json::from_value::<QueryRequest>(Value::Object(object)) {
                    Ok(query) => query,
                    Err(error) => return fail(out, pretty, "query", "INVALID_ARGUMENT", &error.to_string(), json!({}), &started),
                }
            };
            let result = hifishifter_headless::session::execute_with_timeout(
                &session,
                EditorRequest::Query(query),
                timeout_secs,
            );
            if result.get("ok").and_then(Value::as_bool) == Some(false) {
                return fail_from(out, pretty, "query", &result, &started);
            }
            emit(out, &envelope::success("query", Some(brief(&session)), result, elapsed_ms(&started)), pretty);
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
                    Err(error) => return fail(out, pretty, "edit", "INVALID_ARGUMENT", &error.message, error.details, &started),
                };
                let mut edit: EditRequest = match serde_json::from_value(value) {
                    Ok(edit) => edit,
                    Err(error) => return fail(out, pretty, "edit", "INVALID_ARGUMENT", &format!("invalid EditRequest: {error}"), json!({}), &started),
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
                    Err(error) => return fail(out, pretty, "edit", "INVALID_ARGUMENT", &error.message, error.details, &started),
                };
                let ops: Vec<hifishifter_mcp::Operation> = match serde_json::from_str(&text) {
                    Ok(ops) => ops,
                    Err(error) => return fail(out, pretty, "edit", "INVALID_ARGUMENT", &format!("operations is not a JSON array of operations: {error}"), json!({}), &started),
                };
                EditRequest {
                    expected_revision: expected_revision.clone(),
                    expected_scope: None,
                    idempotency_key: idempotency_key.clone().unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
                    label: label.clone(),
                    operations: ops,
                }
            } else {
                return fail(out, pretty, "edit", "INVALID_ARGUMENT", "--request or --operations is required", json!({}), &started);
            };
            if edit.expected_revision.is_none() && edit.expected_scope.is_none() {
                edit.expected_revision = Some(session.revision());
                expected_revision_source = "open";
            }
            if dry_run {
                let snapshot = {
                    let tl = session.document.timeline.lock().unwrap_or_else(|e| e.into_inner());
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
                    if let Err(failure) = hifishifter_editor_service::scope::check_scope_matches(&live, scope) {
                        return fail_from(out, pretty, "edit", &failure.value(), &started);
                    }
                }
                let move_linked = session.document.ui_settings.lock_param_lines;
                match hifishifter_editor_service::draft::apply(snapshot, &edit.operations, move_linked, &session) {
                    Ok((_candidate, created, normalization, operation)) => {
                        let result = json!({
                            "dry_run": true,
                            "revision": session.revision(),
                            "created_ids": created,
                            "operation_receipts": operation,
                            "normalization_receipts": normalization,
                            "expected_revision_source": expected_revision_source,
                        });
                        emit(out, &envelope::success("edit", Some(brief(&session)), result, elapsed_ms(&started)), pretty);
                        return 0;
                    }
                    Err(failure) => return fail_from(out, pretty, "edit", &failure.value(), &started),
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
                    Err(failure) => return fail_from(out, pretty, "edit", &failure.value(), &started),
                }
            }
            if let Some(path) = save_as {
                match session.save_as(&path, overwrite) {
                    Ok(saved) => result["saved"] = saved,
                    Err(failure) => return fail_from(out, pretty, "edit", &failure.value(), &started),
                }
            }
            emit(out, &envelope::success("edit", Some(brief(&session)), result, elapsed_ms(&started)), pretty);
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
        } => {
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
                    serde_json::from_value::<ExportAudioRequest>(value)
                        .map_err(|error| InputError::new(format!("invalid ExportAudioRequest: {error}"), json!({})))
                }) {
                    Ok(export) => export,
                    Err(error) => return fail(out, pretty, "render", "INVALID_ARGUMENT", &error.message, error.details, &started),
                }
            } else {
                let Some(output) = output.clone() else {
                    return fail(out, pretty, "render", "INVALID_ARGUMENT", "--output or --request is required", json!({}), &started);
                };
                let mut track_list: Vec<String> = track_ids.clone();
                if let Some(tracks) = &tracks {
                    if tracks == "all" {
                        let tl = session.document.timeline.lock().unwrap_or_else(|e| e.into_inner());
                        for track in tl.tracks.iter().filter(|t| t.parent_id.is_none()) {
                            let has_clip = tl.clips.iter().any(|clip| {
                                tl.resolve_root_track_id(&clip.track_id).as_deref() == Some(track.id.as_str())
                            });
                            if has_clip {
                                track_list.push(track.id.clone());
                            }
                        }
                    } else {
                        track_list.extend(
                            tracks.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned),
                        );
                    }
                }
                track_list.sort();
                track_list.dedup();
                if track_list.is_empty() {
                    return fail(out, pretty, "render", "INVALID_ARGUMENT", "--tracks all or --track-id is required", json!({}), &started);
                }
                let start = start_sec.unwrap_or(0.0);
                let end = end_sec.unwrap_or_else(|| {
                    let tl = session.document.timeline.lock().unwrap_or_else(|e| e.into_inner());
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
                if let Some(sr) = sample_rate { object.insert("sample_rate".into(), json!(sr)); }
                if let Some(format) = format { object.insert("format".into(), json!(format.as_str())); }
                if !quality.is_empty() { object.insert("quality".into(), Value::Object(quality)); }
                match serde_json::from_value::<ExportAudioRequest>(Value::Object(object)) {
                    Ok(export) => export,
                    Err(error) => return fail(out, pretty, "render", "INVALID_ARGUMENT", &error.to_string(), json!({}), &started),
                }
            };
            let mut warnings: Vec<Warning> = Vec::new();
            {
                let tl = session.document.timeline.lock().unwrap_or_else(|e| e.into_inner());
                let latest = hifishifter_kernel::validation::latest_clip_end_sec(&tl);
                if export.end_sec > latest + 1e-9 {
                    let end_text = format!("{:.3}", export.end_sec);
                    let last_text = format!("{:.3}", latest);
                    let message = hifishifter_headless::cli_i18n::translate_template(
                        hifishifter_headless::cli_i18n::active_locale(),
                        "导出范围终点为 {end}s，但最后一个 clip 在 {last}s 结束；传 --end-sec {last} 可裁掉静音尾部",
                        &[("end", end_text.as_str()), ("last", last_text.as_str())],
                    );
                    warnings.push(Warning::new("EMPTY_TAIL", message).with_path(export.output_path.clone()));
                }
            }
            let effective_overwrite = overwrite || export.overwrite.unwrap_or(false);
            if effective_overwrite {
                export.overwrite = Some(true);
                session.set_overwrite_allowed(true);
            }
            session.authorize_output_paths(&request_output_paths(&EditorRequest::ExportAudio(export.clone())));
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
                    Some(record) => OutputsManifest { schema: OUTPUTS_SCHEMA.to_string(), outputs: vec![record] },
                    None => OutputsManifest { schema: OUTPUTS_SCHEMA.to_string(), outputs: Vec::new() },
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
                        result["manifest_path"] = json!(written.to_string_lossy());
                    }
                    Err(failure) => return fail_from(out, pretty, "render", &failure.value(), &started),
                }
            }
            emit(
                out,
                &envelope::success_with_warnings("render", Some(brief(&session)), result, warnings, elapsed_ms(&started)),
                pretty,
            );
            0
        }
        Command::Preview { project, request } => {
            add_project_root(&mut config, &project);
            let session = HeadlessSession::new(config);
            if let Err(failure) = session.open(&project, false) {
                return fail_from(out, pretty, "preview", &failure.value(), &started);
            }
            let value = match read_json_input(&request) {
                Ok(value) => value,
                Err(error) => return fail(out, pretty, "preview", "INVALID_ARGUMENT", &error.message, error.details, &started),
            };
            let preview: hifishifter_mcp::RenderPreviewRequest = match serde_json::from_value(value) {
                Ok(preview) => preview,
                Err(error) => return fail(out, pretty, "preview", "INVALID_ARGUMENT", &error.to_string(), json!({}), &started),
            };
            let mut request = EditorRequest::RenderPreview(preview);
            if apply_cli_overwrite(&mut request, overwrite) {
                session.set_overwrite_allowed(true);
            }
            session.authorize_output_paths(&request_output_paths(&request));
            let result = hifishifter_headless::session::execute_with_timeout(&session, request, timeout_secs);
            if result.get("ok").and_then(Value::as_bool) == Some(false) {
                return fail_from(out, pretty, "preview", &result, &started);
            }
            emit(out, &envelope::success("preview", Some(brief(&session)), result, elapsed_ms(&started)), pretty);
            0
        }
        Command::Project { action } => match action {
            ProjectCommand::New { path, name, bpm, project_sec, base_scale, beats_per_bar } => {
                add_output_root(&mut config, &path);
                let session = HeadlessSession::new(config);
                let name = name.or_else(|| path.file_stem().and_then(|s| s.to_str()).map(str::to_owned));
                match session.new_project_with(&path, name.as_deref(), bpm, project_sec, base_scale.as_deref(), beats_per_bar) {
                    Ok(value) => {
                        emit(out, &envelope::success("project new", None, value, elapsed_ms(&started)), pretty);
                        0
                    }
                    Err(failure) => fail_from(out, pretty, "project new", &failure.value(), &started),
                }
            }
        },
        Command::Batch { manifest, jobs, fail_fast, report, check } => {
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
            if let Some(path) = &report {
                add_output_root(&mut config, path);
            }
            let input = match BatchInput::from_path(&manifest) {
                Ok(input) => input,
                Err(error) => return fail(out, pretty, "batch", &error.code, &error.message, error.details, &started),
            };
            if check {
                let (summary, exit) = check_batch(&input, &config);
                let ok = summary.get("ok").and_then(Value::as_bool) == Some(true);
                if ok {
                    emit(out, &envelope::success("batch", None, summary, elapsed_ms(&started)), pretty);
                    return 0;
                }
                let value = envelope::failure_with_result(
                    "batch",
                    "INVALID_ARGUMENT",
                    "batch manifest check failed",
                    json!({ "check": true }),
                    summary,
                    elapsed_ms(&started),
                );
                emit(out, &value, pretty);
                return exit;
            }
            let opts = BatchOptions { jobs, fail_fast, report_path: report.clone() };
            match run_batch(&input, &opts, &config) {
                Err(error) => fail(out, pretty, "batch", &error.code, &error.message, error.details, &started),
                Ok((batch_report, exit)) => {
                    let report_value = serde_json::to_value(&batch_report).unwrap_or(Value::Null);
                    if let Some(path) = &report {
                        let bytes = serde_json::to_vec_pretty(&report_value).unwrap_or_default();
                        let session = HeadlessSession::new(config.clone());
                        let text = path.to_string_lossy().to_string();
                        if let Err(failure) = hifishifter_editor_service::path_safety::write_bytes_atomic(
                            &session,
                            &session.document.control,
                            &text,
                            "batch report",
                            &bytes,
                            config.overwrite,
                        ) {
                            return fail_from(out, pretty, "batch", &failure.value(), &started);
                        }
                    }
                    if batch_report.ok {
                        emit(out, &envelope::success("batch", None, report_value, elapsed_ms(&started)), pretty);
                        0
                    } else {
                        let summary = &batch_report.summary;
                        let message = format!(
                            "batch failed: {} job(s) failed, {} skipped, {} succeeded",
                            summary.failed, summary.skipped, summary.succeeded
                        );
                        let value = envelope::failure_with_result(
                            "batch",
                            "BATCH_FAILED",
                            &message,
                            json!({ "summary": report_value["summary"] }),
                            report_value,
                            elapsed_ms(&started),
                        );
                        emit(out, &value, pretty);
                        exit
                    }
                }
            }
        }
        Command::Verify { report, deep } => verify_report(&report, deep, out, pretty, &started),
        Command::Tool { action } => match action {
            ToolCommand::List => {
                let env = DescribeEnv::from_config(&config);
                let describe = describe_value(false, &env);
                let result = json!({ "tools": describe["tools"] });
                emit(out, &envelope::success("tool list", None, result, elapsed_ms(&started)), pretty);
                0
            }
            ToolCommand::Schema { name } => {
                let schemas = hifishifter_mcp::server::export_contract_schemas();
                let schema = schemas["tools"].get(&name).cloned().unwrap_or(Value::Null);
                if schema.is_null() {
                    return fail(out, pretty, "tool schema", "INVALID_ARGUMENT", &format!("unknown tool '{name}'"), json!({ "tool": name }), &started);
                }
                let result = json!({ "name": name, "input_schema": schema });
                emit(out, &envelope::success("tool schema", None, result, elapsed_ms(&started)), pretty);
                0
            }
            ToolCommand::Call { name, project, request } => {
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
                        Err(error) => return fail(out, pretty, "tool call", "INVALID_ARGUMENT", &error.message, error.details, &started),
                    },
                    None => json!({}),
                };
                let mut request = match editor_request_from_tool(&name, args) {
                    Ok(request) => request,
                    Err(error) => return fail(out, pretty, "tool call", "INVALID_ARGUMENT", &error, json!({ "tool": name }), &started),
                };
                if apply_cli_overwrite(&mut request, overwrite) {
                    session.set_overwrite_allowed(true);
                }
                session.authorize_output_paths(&request_output_paths(&request));
                let result = hifishifter_headless::session::execute_with_timeout(&session, request, timeout_secs);
                if result.get("ok").and_then(Value::as_bool) == Some(false) {
                    return fail_from(out, pretty, "tool call", &result, &started);
                }
                let project_brief = project.as_ref().map(|_| brief(&session));
                emit(out, &envelope::success("tool call", project_brief, result, elapsed_ms(&started)), pretty);
                0
            }
        },
        Command::Guide { topic } => match topic {
            Some(topic) => match hifishifter_mcp::guide::guide_document(&topic) {
                Some(doc) => {
                    let _ = writeln!(out, "{}", doc.markdown);
                    0
                }
                None => fail(out, pretty, "guide", "INVALID_ARGUMENT", &format!("unknown guide topic '{topic}'"), json!({ "topic": topic }), &started),
            },
            None => {
                for topic in hifishifter_mcp::guide::guide_topics() {
                    let _ = writeln!(out, "{topic}");
                }
                0
            }
        },
        Command::Mcp { stdio, http, project, allow_edit, allow_overwrite } => {
            if !stdio && http.is_none() {
                return fail(out, pretty, "mcp", "INVALID_ARGUMENT", "hfs mcp requires --stdio or --http", json!({}), &started);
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
            let backend = std::sync::Arc::new(hifishifter_headless::backend::HeadlessBackend::new(session));
            let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
                Ok(runtime) => runtime,
                Err(error) => return fail(out, pretty, "mcp", "INTERNAL_ERROR", &error.to_string(), json!({}), &started),
            };
            let cancel = tokio_util::sync::CancellationToken::new();
            let cancel_for_signal = cancel.clone();
            runtime.spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_for_signal.cancel();
                }
            });
            if stdio {
                return match runtime.block_on(hifishifter_mcp::server::serve_stdio(backend, cancel)) {
                    Ok(()) => 0,
                    Err(error) => fail(out, pretty, "mcp", "INTERNAL_ERROR", &error.to_string(), json!({}), &started),
                };
            }
            let addr = http.unwrap_or_else(|| "127.0.0.1:0".to_string());
            let port = match parse_loopback_http_addr(&addr) {
                Ok(port) => port,
                Err(message) => return fail(out, pretty, "mcp", "INVALID_ARGUMENT", &message, json!({ "http": addr, "reason": "non_loopback" }), &started),
            };
            match hifishifter_mcp::server::bind_local(port) {
                Ok((listener, bound)) => {
                    let _ = writeln!(err, "hfs mcp listening on http://{bound}/mcp");
                    match runtime.block_on(hifishifter_mcp::server::serve(
                        listener,
                        backend,
                        hifishifter_mcp::server::ServerAuth::disabled(),
                        cancel,
                    )) {
                        Ok(()) => 0,
                        Err(error) => fail(out, pretty, "mcp", "INTERNAL_ERROR", &error, json!({}), &started),
                    }
                }
                Err(error) => fail(out, pretty, "mcp", "INTERNAL_ERROR", &error.to_string(), json!({}), &started),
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
            "hfs mcp --http only binds loopback addresses (127.0.0.1, ::1, localhost); got '{host}'"
        ));
    }
    Ok(port)
}


#[cfg(test)]
mod i18n_tests {
    use super::*;
    use clap::CommandFactory;

    fn collect_after_help(text: &str, out: &mut Vec<String>) {
        out.push("示例:".to_string());
        for footer in [
            "输出：stdout 一个 JSON 信封（schema hfs-headless/1）。退出码：0 成功 / 2 用法 / 3 校验 / 4 冲突 / 5 找不到 / 6 批处理部分失败 / 7 不支持 / 8 内部；详见 hfs describe。",
            "输出：指南正文（Markdown，非 JSON）；无主题时逐行列出全部主题。",
            "输出：MCP 帧（stdio）或 HTTP 服务；不是 JSON 信封。退出码：0 成功 / 2 用法 / 8 内部（服务退出）。",
            "输出：shell 补全脚本（纯文本，非 JSON）。",
        ] {
            if text.contains(footer) {
                out.push(footer.to_string());
            }
        }
    }

    fn collect(command: &clap::Command, out: &mut Vec<String>) {
        if let Some(value) = command.get_about() {
            out.push(value.to_string());
        }
        if let Some(value) = command.get_long_about() {
            out.push(value.to_string());
        }
        if let Some(value) = command.get_after_help() {
            collect_after_help(&value.to_string(), out);
        }
        for arg in command.get_arguments() {
            if let Some(value) = arg.get_help() {
                out.push(value.to_string());
            }
            if let Some(value) = arg.get_long_help() {
                out.push(value.to_string());
            }
        }
        for subcommand in command.get_subcommands() {
            collect(subcommand, out);
        }
    }

    #[test]
    fn every_cli_help_string_has_five_locale_translations() {
        let mut strings = Vec::new();
        collect(&Cli::command(), &mut strings);
        assert!(!strings.is_empty());
        for locale in hifishifter_headless::cli_i18n::Locale::ALL {
            for source in &strings {
                assert!(
                    hifishifter_headless::cli_i18n::has_translation(locale, source),
                    "{} is missing a translation for: {}",
                    locale.as_str(),
                    source
                );
            }
        }
    }

    #[test]
    fn localized_help_replaces_the_zh_cn_source() {
        for locale in [
            hifishifter_headless::cli_i18n::Locale::EnUs,
            hifishifter_headless::cli_i18n::Locale::JaJp,
            hifishifter_headless::cli_i18n::Locale::KoKr,
            hifishifter_headless::cli_i18n::Locale::ZhTw,
        ] {
            let command = hifishifter_headless::cli_i18n::localize_command(Cli::command(), locale);
            let help = command.clone().render_long_help().to_string();
            assert!(!help.contains("示例:"), "{} still shows the Chinese example label", locale.as_str());
            assert!(!help.contains("退出码："), "{} still shows the Chinese footer", locale.as_str());
        }
    }
}

/// Candidates for the hidden `__complete` subcommand. It walks the clap
/// command tree so subcommands and flags stay in sync with the CLI surface.
fn completion_candidates(words: &[String]) -> Vec<String> {
    let command = Cli::command();
    let mut current = &command;
    let mut index = 0usize;
    while index + 1 < words.len() {
        let word = words[index].as_str();
        if word.starts_with('-') {
            if let Some(long) = word.strip_prefix("--") {
                if !long.contains('=') {
                    if let Some(arg) = current.get_arguments().find(|arg| arg.get_long() == Some(long)) {
                        let takes_value = arg.get_num_args().is_some_and(|range| range.takes_values());
                        if takes_value && index + 2 < words.len() && !words[index + 1].starts_with('-') {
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
