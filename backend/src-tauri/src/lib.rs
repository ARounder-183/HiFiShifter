// ── clippy 策略 ─────────────────────────────────────────────────────────────
//
// 【为什么要有这一块】CI 曾用 `RUSTFLAGS: "-Awarnings"` 把**整个 workspace 的
// 告警一起静音**，于是 190 条 clippy 告警长期不可见（其中若干是死代码与恒真断言）。
// 那个做法已移除；取而代之的是把"有意识接受的风格类 lint"逐条写在这里，让
// **缺陷类** lint 保持默认告警级别、不再被噪声淹没。
//
// 每一条都是判断，不是省事：
#![allow(
    // 音频/DSP 的许多函数天然需要一组同源的参数（缓冲、长度、采样率、增益…）。
    // 硬抽成结构体只会把调用点变成构造字面量，不增加任何表达力。
    clippy::too_many_arguments,
    // 同上：闭包/迭代器签名的类型确实复杂，但抽 `type` 别名会让"它到底是什么"
    // 更难读（尤其是 `impl Fn` 嵌套）。逐处抽别名的收益不抵可读性损失。
    clippy::type_complexity,
    // `!(x > 0.0)` 这类写法**是刻意的 NaN 语义**：NaN 参与比较一律为 false，
    // 取反后为 true，正是"非法值按不活跃处理"想要的结果。改成 `partial_cmp`
    // 会把一行直白的表达式变成三段匹配，更容易写错。
    clippy::neg_cmp_op_on_partial_ord,
    // 逐元素数值循环里索引是**语义的一部分**（相邻样本、跨通道步长、原地读写），
    // 改成迭代器往往要引入 `windows()` / `zip()` 反而更难核对边界。
    clippy::needless_range_loop,
    // `let mut x = X::default(); x.a = 1;` 与结构体更新语法等价；后者在字段多、
    // 默认值集中定义时更难读（要来回对照 Default 实现）。
    clippy::field_reassign_with_default,
    // 文档续行缩进是纯排版；本仓注释以中文长句为主，rustfmt/clippy 的续行规则
    // 与中文标点的组合并不总是更易读。
    clippy::doc_lazy_continuation,
    // `if d != 0 { a / d }` 与 `a.checked_div(d)` 等价；前者在数值代码里与
    // 周围的显式边界判断同一风格。
    clippy::manual_checked_ops,
    // `len()` 无 `is_empty()`：这些缓存结构不实现 `Default`/`is_empty` 语义，
    // 补一个 `is_empty` 只是为了满足 lint。
    clippy::len_without_is_empty,
)]

/// 热路径调试日志：经 `log::debug!` 走统一日志管线，release 默认 Info 级别下
/// 不产生格式化开销；需要诊断时用 `HIFISHIFTER_LOG=debug` 临时打开。
/// 定义在 crate 根，供所有子模块（引擎 worker、snapshot、pitch 等）使用。
macro_rules! debug_eprintln {
    ($($arg:tt)*) => {
        log::debug!($($arg)*);
    }
}

/// 限流错误：语义同 [`log_warn_limited!`]，级别为 error。
macro_rules! log_error_limited {
    ($($arg:tt)*) => {
        $crate::logging::emit_limited(log::Level::Error, file!(), line!(), format_args!($($arg)*))
    };
}

#[cfg(test)]
mod build_git;
// 跨 app / 内核边界的测试：它们要同时看见两侧，所以住在 app。
// 详见各自的文件头注释。
mod build_info;
#[cfg(test)]
mod project_tests;
#[cfg(test)]
mod renderer_cross_checks;
// app 层的事件出口：把 Tauri 的 `AppHandle` 包成内核认识的 `EventSink`，
// 并给 app 层自己留一个 `AppHandle` 出口。内核模块不再直接引用 `tauri::`。
mod app_events;
// 进程级诊断：主线程心跳 / 当前命令 / 挂起落盘。见 diagnostics/main_thread_beat.rs。
mod diagnostics;
pub mod logging;
mod zip_util;
// Linux 桌面会话的启动前准备（逃生开关 / 会话诊断 / EGL 预检），
// 由 `main` 在日志初始化之后、GTK 初始化之前调用一次。
#[cfg(target_os = "linux")]
pub mod linux_desktop;

mod audio_engine;
pub(crate) mod commands;
#[path = "audio/hfspeaks_v2.rs"]
mod hfspeaks_v2;
mod launch_args;
mod link_bridge;
#[cfg(target_os = "macos")]
mod macos_menu;
mod mcp;

/// CLI entrypoint for
/// `HiFiShifter --mcp-stdio [--mcp-url=<url>] [--mcp-project=<path_or_name>] [--mcp-token-file=<path>]`
/// and `HiFiShifter --mcp-stdio --mcp-target=<target_id>` for a live plug-in document.
pub fn run_mcp_stdio_cli(args: &[String]) -> Result<(), String> {
    let dir = hifishifter_kernel::app_paths::local_data_dir()
        .map(|root| root.join("mcp").join("instances"));
    let resolved = resolve_mcp_stdio_endpoint(args, dir.as_deref())?;
    // Only the "follow the unique plug-in target" selector may re-resolve
    // after a host restart; an explicit --mcp-target stays pinned.
    let reconnect: Option<hifishifter_mcp::stdio::ReconnectResolver> =
        if resolved.follow_plugin_target {
            let args_owned = args.to_vec();
            let dir_owned = dir.clone();
            Some(std::sync::Arc::new(
                move || -> Result<hifishifter_mcp::stdio::ReconnectTarget, String> {
                    let next = resolve_mcp_stdio_endpoint(&args_owned, dir_owned.as_deref())?;
                    Ok(hifishifter_mcp::stdio::ReconnectTarget {
                        endpoint: next.endpoint,
                        auth_token: next.auth_token,
                        target_id: next.target_id,
                    })
                },
            ))
        } else {
            None
        };
    hifishifter_mcp::stdio::run_blocking_stdio_bridge_with_reconnect(
        &resolved.endpoint,
        resolved.auth_token.as_deref(),
        resolved.target_id.as_deref(),
        reconnect,
    )
}

/// Resolve the stdio bridge endpoint from the command-line flags.
///
/// Without `--mcp-target` this only considers standalone App leases (the old
/// behaviour) and never a plug-in host Hub. `--mcp-target` only considers
/// plug-in host documents and never falls back to an App or another target.
fn resolve_mcp_stdio_endpoint(
    args: &[String],
    registry_dir: Option<&std::path::Path>,
) -> Result<hifishifter_mcp::discovery::ResolvedEndpoint, String> {
    let explicit_url = args
        .iter()
        .find_map(|a| a.strip_prefix("--mcp-url="))
        .map(str::trim);
    let project_filter = args
        .iter()
        .find_map(|a| a.strip_prefix("--mcp-project="))
        .map(str::trim);
    let target_id = match args.iter().find_map(|a| a.strip_prefix("--mcp-target=")) {
        Some(value) if value.trim().is_empty() => {
            return Err("--mcp-target requires a non-empty target_id".into())
        }
        Some(value) => Some(value.trim()),
        None => None,
    };
    let token_file = args
        .iter()
        .find_map(|a| a.strip_prefix("--mcp-token-file="))
        .map(str::trim);
    let plugin_selector = args.iter().any(|a| a == "--mcp-plugin");
    if let Some(target_id) = target_id {
        if project_filter.is_some() {
            return Err(
                "--mcp-target cannot be combined with --mcp-project: plug-in targets are documents, not App projects"
                    .into(),
            );
        }
        if explicit_url.is_some() {
            return Err(
                "--mcp-target cannot be combined with --mcp-url: the target lease supplies the endpoint"
                    .into(),
            );
        }
        if token_file.is_some() {
            return Err(
                "--mcp-target cannot be combined with --mcp-token-file: the target lease supplies the token"
                    .into(),
            );
        }
        return if plugin_selector {
            hifishifter_mcp::discovery::resolve_instance_for_plugin(registry_dir, Some(target_id))
        } else {
            hifishifter_mcp::discovery::resolve_instance_for_target(registry_dir, target_id)
        };
    }
    if plugin_selector {
        if project_filter.is_some() {
            return Err(
                "--mcp-plugin cannot be combined with --mcp-project: plug-in targets are documents, not App projects"
                    .into(),
            );
        }
        if explicit_url.is_some() {
            return Err(
                "--mcp-plugin cannot be combined with --mcp-url: the plug-in host lease supplies the endpoint"
                    .into(),
            );
        }
        if token_file.is_some() {
            return Err(
                "--mcp-plugin cannot be combined with --mcp-token-file: the plug-in host lease supplies the token"
                    .into(),
            );
        }
        return hifishifter_mcp::discovery::resolve_instance_for_plugin(registry_dir, None);
    }
    let explicit_token = match token_file {
        Some(path) => Some(
            std::fs::read_to_string(path)
                .map_err(|error| format!("cannot read MCP token file '{path}': {error}"))?
                .trim()
                .to_owned(),
        ),
        None => None,
    };
    hifishifter_mcp::discovery::resolve_instance(
        registry_dir,
        explicit_url,
        explicit_token.as_deref(),
        project_filter,
    )
}
/// 平台收敛层：形态 / 能力 / 平台门面。**全仓唯一允许出现 `cfg(target_os)` 的地方**
/// （见模块文档与 `scripts/checks/check-platform-boundary.py`）。
pub mod platform;
mod recording;
mod search;
#[path = "audio/silence_detect.rs"]
mod silence_detect;

// ── 内核模块：接回路径 ──────────────────────────────────────────────────────
//
// 它们已经搬进 `hifishifter-kernel`。这里用 `pub(crate) use` 再接回 crate 根，
// 于是 app 里 `crate::mixdown::…` / `crate::state::Clip` 这类**既有路径完全不变** ——
// 搬迁因此不需要改动任何调用点。可见性也照旧（原本是私有或 `pub(crate)` 的，
// 不会因为搬走而变成对外公开）。
//
// 判据与理由见 `docs/superpowers/specs/2026-10-04-ara-plugin-v1-design.md` §4.2。
pub use hifishifter_kernel::fade_curves;
pub(crate) use hifishifter_kernel::{
    audio_utils, channel_decision, channel_mode, channel_policy, clip_rendering_state, config,
    dml_adapters, encode, formant_cache, gain, gpu_info, hnsep_chunk, hnsep_resources, media,
    midi_edit, midi_export, midi_import, midi_take, mixdown, models, note_blocks, notebook_assets,
    pitch_analysis, pitch_clip, pitch_editing, project, render_cache, render_key, renderer, seam,
    stereo_detect, synth_clip_cache, temp_manager,
};

// 这几个的可见性跟着自己的 feature / target 走，不能放进上面那个统一的 `use`。
// 【为什么带 target_arch】`hifishifter_kernel::vslib` 只在 x86_64-Windows 上存在
// （见内核 `lib.rs` 的 `mod vslib`）。条件少一个 `target_arch` 就是
// "re-export 了不存在的模块" —— 编译期报错，而不是链接期，但同样是红的。
#[cfg(all(feature = "vslib", target_os = "windows", target_arch = "x86_64"))]
pub(crate) use hifishifter_kernel::vslib;
#[cfg(feature = "onnx")]
pub(crate) use hifishifter_kernel::{fcpe_onnx, hnsep_onnx, nsf_hifigan_onnx};
#[cfg(not(feature = "onnx"))]
pub(crate) use hifishifter_kernel::{fcpe_onnx, hnsep_onnx, nsf_hifigan_onnx};

// ── 测试专用的分配计量 ───────────────────────────────────────────────────────
//
// "导入超长音频内存爆炸"的验收标准是「峰值工作集与素材长度解耦」，这只能靠真的
// 量分配量来验证 —— 比较输出曲线或帧数完全覆盖不到这一点。
//
// 只在测试构建下替换分配器（`#[cfg(test)]`），发布二进制走系统分配器，无任何
// 运行时开销。
#[cfg(test)]
pub(crate) mod alloc_probe {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);

    pub struct CountingAllocator;

    impl CountingAllocator {
        fn record_add(bytes: usize) {
            let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        fn record_sub(bytes: usize) {
            LIVE.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() {
                Self::record_add(layout.size());
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            Self::record_sub(layout.size());
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            let ptr = unsafe { System.alloc_zeroed(layout) };
            if !ptr.is_null() {
                Self::record_add(layout.size());
            }
            ptr
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
            if !new_ptr.is_null() {
                Self::record_sub(layout.size());
                Self::record_add(new_size);
            }
            new_ptr
        }
    }

    /// 测量 `f` 执行期间**新增的峰值常驻分配**（字节）。
    ///
    /// 基线取进入 `f` 时刻的存活字节数，因此结果只反映 `f` 自身的开销。
    /// 【前置条件】计数器是进程级的，调用期间不能有别的线程在分配 —— 使用者必须
    /// 串行运行。CI 与本地都以 `--test-threads=1` 跑工作区测试
    /// （见 `.github/workflows/build.yml`），正是为了这个前置条件。
    ///
    /// 调用点：`audio_engine::mix::tests` 的实时混音分配门禁 —— 音频回调
    /// （`render_callback_f32`）逐帧走到 `mix_snapshot_clips_into_scratch`，
    /// 该路径必须零分配。
    pub fn measure_peak_alloc<T>(f: impl FnOnce() -> T) -> (T, usize) {
        let base = LIVE.load(Ordering::Relaxed);
        PEAK.store(base, Ordering::Relaxed);
        let out = f();
        let peak = PEAK.load(Ordering::Relaxed);
        (out, peak.saturating_sub(base))
    }
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: alloc_probe::CountingAllocator = alloc_probe::CountingAllocator;

#[path = "import/paths.rs"]
mod import_paths;
#[cfg(target_os = "linux")]
mod linux_clipboard;
mod project_fragment;
#[path = "import/reaper_export.rs"]
mod reaper_export;
#[path = "import/reaper_import.rs"]
mod reaper_import;
#[path = "import/reaper_pan.rs"]
mod reaper_pan;
#[path = "import/reaper_parser.rs"]
mod reaper_parser;
// `soundtouch` / `sstretch` / `time_stretch` 已迁到 `hifishifter-kernel`。
// 再导出，app 侧 `crate::time_stretch::…` 的路径保持不变。
//
// 【为什么这三个一起走】前两个是后者的原生后端（FFI），而它们的原生构建
// 也已随之内核化 —— 否则插件单独链接内核时会链接失败。设计 §4.9。
pub use hifishifter_kernel::{soundtouch, sstretch, time_stretch};
mod state;
mod system_clipboard;
#[path = "import/vocalshifter_clipboard.rs"]
mod vocalshifter_clipboard;
#[path = "import/vocalshifter_import.rs"]
mod vocalshifter_import;
// 【为什么只有 `target_os = "windows"`】此前这里还叠了一条
// `all(feature = "vslib", target_arch = "x86_64")` —— 于是"关掉 vslib 的 Windows 构建"
// 与 "Windows ARM64 构建" 都编译不过（调用点在 `platform/window.rs` 里按 windows
// 判断，模块却不存在）。这个模块只依赖 WebView2 的 COM 接口，与 vslib、与架构无关。
#[cfg(target_os = "windows")]
mod webview2_accelerators;

/// Internal pure-function exports used by integration tests (tests/).
///
/// Kept unconditional (no feature gate): comctl32.dll is delay-loaded via
/// build.rs, so the lib unit-test harness runs natively on Windows and
/// these helpers are only needed by the tests/ integration targets.
#[doc(hidden)]
pub mod __test_internals {
    pub use crate::pitch_clip::trim_and_resample_midi;
    // REAPER export round-trips: rate/multi-take export regressions run via
    // the integration targets (loop_semantics / reaper_export_rates).
    pub use crate::reaper_export::build_reaper_clipboard;
    pub use crate::reaper_parser::parse_clipboard_bytes;
    pub use crate::state::{
        Clip, SplitTransitionDurationUnit, SplitTransitionMode, SplitTransitionOptions,
        TimelineState,
    };

    /// Consumed playback window (forward [ss, ss+len·r) / reverse [se−len·r, se)).
    pub fn playback_window_sec(c: &Clip) -> (f64, f64) {
        crate::state::clip_playback_window_sec(c)
    }

    /// Directional leading silence (forward: window start; reverse: window
    /// end past the media end).
    pub fn leading_silence_sec(c: &Clip, media_total_sec: Option<f64>) -> f64 {
        crate::state::clip_leading_silence_sec(c, media_total_sec)
    }

    /// Window arguments for trim_and_resample_midi (non-loop reverse is
    /// redirected to [se−len·r, se]).
    pub fn pitch_trim_window_sec(c: &Clip) -> (f64, f64) {
        crate::state::clip_pitch_trim_window_sec(c)
    }
}

/// HiFiShifter 离线内核的对外窗口。
///
/// 为什么需要它：ARA 插件（`hifishifter-plugin`）必须**复用**本 crate 已有的
/// 混音 / 拉伸 / 编码内核，而不是另写一套；但 `lib.rs` 里的模块大多是私有的
/// （形如 `#[path = "audio/mixdown.rs"] mod mixdown;`），外部 crate 看不到它们。
///
/// 这个模块**只做再导出**：不改变任何模块的可见性，也不改变任何行为。
/// 列在这里的都是不依赖 Tauri、不依赖 cpal 音频设备的离线入口 —— 与设计文档
/// §5.1「复用 backend_lib 内核（不依赖 Tauri / cpal）」是同一件事。
///
/// 边界：这里**不含**设备边界（`audio_engine` 的 cpal 流）与 IPC 包装
/// （`commands`）；插件侧用宿主回调替代它们。
pub mod kernel {
    pub use crate::encode::OutputSpec;
    pub use crate::mixdown::{render_mixdown_interleaved, MixdownOptions, QualityPreset};
    pub use crate::state::{Clip, TimelineState, Track, TrackParamsState};
    pub use crate::time_stretch::{time_stretch_interleaved, StretchAlgorithm};
}

#[cfg(target_os = "macos")]
use tauri::Emitter;
use tauri::Manager;

// 模型路径的登记处已迁到 `hifishifter-kernel`：声码器与 FCPE 在内核侧，
// 它们用时来读；而"模型装在哪"是宿主才知道的事（app 从 `resource_dir` 找），
// 所以内核只提供只写一次的登记处，不认识 Tauri 的 `path()`。
pub use hifishifter_kernel::model_paths::{
    fcpe_onnx_path, hnsep_model_dir, nsf_hifigan_model_dir, set_fcpe_onnx_path,
    set_hnsep_model_dir, set_nsf_hifigan_model_dir,
};

// 用户级目录的**唯一**计算点（App 与插件共用）以及一次性布局迁移。
// 在这里再导出，是给 `main.rs` 用的：迁移必须早于日志初始化，而日志初始化发生在
// `run()` 之前 —— 那条调用链只看得到 `backend_lib::`。
pub use hifishifter_kernel::{app_paths, app_paths_migrate};

pub fn nsf_hifigan_onnx_probe() -> Result<String, String> {
    // Probe ONNX model availability.
    #[cfg(feature = "onnx")]
    {
        nsf_hifigan_onnx::probe_load().map(|_| "ok".to_string())
    }
    #[cfg(not(feature = "onnx"))]
    {
        Err("onnx feature disabled".to_string())
    }
}

/// Run the inference-device benchmark and return the serialized results.
/// Used by the in-app benchmark dialog and by the `--benchmark` CLI flag.
pub fn run_vocoder_benchmark_cli() -> Result<String, String> {
    #[cfg(feature = "onnx")]
    {
        let results = nsf_hifigan_onnx::run_benchmark()?;
        serde_json::to_string_pretty(&results)
            .map_err(|e| format!("failed to serialize benchmark results: {e}"))
    }
    #[cfg(not(feature = "onnx"))]
    {
        Err("onnx feature disabled".to_string())
    }
}

/// 把内核算出来的用户级目录装进 Tauri 的 `appDirectoriesOverride`。
///
/// 【为什么用这个开关，而不是逐个 API 改】Tauri 的 `app_config_dir` /
/// `app_data_dir` / `app_local_data_dir` / `app_cache_dir` / `app_log_dir` **以及
/// Windows/Linux 上 WebView 的默认数据目录**都从这一处取值。逐个改调用点的话，
/// 漏掉的那一处只会表现为"某个缓存又写回旧目录了"，而没人会去查一个不报错的东西。
///
/// 【为什么同时设 data 与 config】Tauri 的 `app_data_dir` 是"漫游数据"，与设置是
/// 同一个家（`%APPDATA%\HiFiShifter`）；不设它就会退回
/// `%APPDATA%\com.arounder.hifishifter` —— 那正是我们要消失的那一层。
fn app_directories_override() -> Option<tauri::utils::config::AppDirectoriesOverride> {
    use tauri::utils::config::{AppDirectoriesOverride, AppDirectoryOverrides};

    let config = hifishifter_kernel::app_paths::config_dir();
    let local_data = hifishifter_kernel::app_paths::local_data_dir();
    let cache = hifishifter_kernel::app_paths::cache_dir();
    let log = hifishifter_kernel::app_paths::log_dir();
    if config.is_none() && local_data.is_none() && cache.is_none() && log.is_none() {
        return None;
    }
    Some(AppDirectoriesOverride::Directories(AppDirectoryOverrides {
        data: config.clone(),
        config,
        local_data,
        cache,
        log,
    }))
}

fn apply_app_directories_override(app: &mut tauri::utils::config::AppConfig) {
    match app_directories_override() {
        Some(value) => app.app_directories_override = Some(value),
        // 极简环境（没有 APPDATA/HOME）：保持 Tauri 的默认位置，至少还能跑起来。
        None => log::warn!("app directories unavailable; keeping Tauri's default locations"),
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // ── 日志（移动端的唯一初始化点）──────────────────────────────────────────
    // 桌面的日志在 `main.rs` 就初始化了；但移动端**没有 main.rs** —— Tauri 的移动
    // 入口就是这里。缺了这一步，移动端一行日志都没有：不建目录、不装 logger、
    // 不装 panic hook，用户报障时没有任何现场。函数本身幂等（`Once`）。
    platform::logging::init();

    // ── 一次性布局迁移（兜底调用）──────────────────────────────────────────
    // 权威调用点在 main() 的最前面（早于日志初始化）；这里再兜一次是为了让
    // **任何**启动路径（测试、将来的 CLI）也不会漏掉它。标记存在时它是一次
    // 纯 stat，代价可以忽略。
    hifishifter_kernel::app_paths_migrate::ensure_layout_v2().log_summary("app");

    // ── 目录覆盖：在 Builder 之前注入 ──────────────────────────────────────
    // 见 `app_directories_override` 的说明。窗口配置里**不要**设 `dataDirectory`：
    // Tauri 文档明确它不受 override 影响，设了就会把 WebView 数据留在旧位置。
    let mut context = tauri::generate_context!();
    apply_app_directories_override(&mut context.config_mut().app);

    let builder = tauri::Builder::default();
    // macOS 要关掉 Tauri 的默认菜单（我们自建一份带本地化的），其它平台无所谓。
    // 判断留在收敛层里 —— 见 `platform::window::uses_custom_app_menu`。
    let builder = if platform::window::uses_custom_app_menu() {
        builder.enable_macos_default_menu(false)
    } else {
        builder
    };
    builder
        .manage(state::AppState::default())
        .manage(link_bridge::LinkBridge::default())
        .manage(mcp::McpControl::default())
        .plugin(tauri_plugin_opener::init())
        /*
         * 原生桥（Android：系统文件选择器 / 安全区 / 系统栏）。
         *
         * 【为什么无条件注册】它在桌面上是一个**空插件** —— 只有
         * `#[cfg(target_os = "android")]` 分支里才会实例化 Kotlin 类，桌面构建
         * 既不链接任何原生依赖，也不暴露任何 JS 命令。注册与不注册的差别只有
         * "句柄是否存在"，而那正是移动端拿不到时应当降级的情形（见
         * `platform::native` 的说明）。
         */
        .plugin(platform::native::init())
        .setup(|app| {
            // macOS 的应用菜单（含"关于/退出"的本地化与位置）。收敛层内部判断平台，
            // 业务代码不出现 `cfg`。
            platform::window::install_app_menu(app)?;
            // 模型位置由内核统一解析：优先共享模型库（与 ARA 插件共用同一份权重），
            // 库里没有就从本 bundle 的副本建立（同卷硬链接，零额外字节），最后才退回
            // bundle 内的副本。此前这里直接登记 `resource_dir()/models`，于是"同时装
            // App 与插件"必然有两份完全相同的模型。
            // 【为什么改走 `platform::resources`】`resource_dir()` 在 Android 上返回的是
            // `"asset://localhost/"` —— 一个 WebView 协议 URL，不是文件系统路径
            // （tauri 的 `PathPlugin.kt` 里 `getResourcesDir` 直接返回该常量）。
            // 拿它 `join("models")` 得到的路径 `exists()` 恒为 false，模型会静默不可用。
            // 收敛层负责在 Android 上先把随包资源物化成真实文件。
            match platform::resources::models_root(app.handle()) {
                Ok(models_dir) => {
                    match hifishifter_kernel::model_store::resolve_and_register(&models_dir) {
                        // 来源描述由内核统一给（来源 + 目录 + 版本 + 是否刚发布）。
                        Ok(origin) => log::info!("models: {}", origin.describe()),
                        // 模型不可用不该阻止应用启动：界面要能打开，用户才有机会看到
                        // 诊断信息；推理相关的操作会各自报错。
                        Err(error) => log::warn!("models unavailable: {error}"),
                    }
                }
                Err(error) => log::warn!("models unavailable: {error}"),
            }

            let state = app.state::<state::AppState>();

            // 从进程启动参数中解析工程路径（双击文件关联场景）。
            let startup_project_path =
                launch_args::extract_project_path_from_args(std::env::args_os());
            // 只在 argv 真的给出路径时覆盖：macOS 的 RunEvent::Opened 可能早于
            // setup 到达，此时 pending 已经由 run 回调写入，不能被 None 擦掉。
            if startup_project_path.is_some() {
                state.set_pending_startup_project_path(startup_project_path);
            }

            // Expose app handle for background workers.
            let _ = state.app_handle.set(app.handle().clone());

            // app 层自己的 AppHandle 出口（窗口/路径/state）+ 内核事件出口。
            app_events::install(app.handle());
            if let Some(sink) = app_events::event_sink() {
                let _ = state.events.set(sink);
            }
            // 内核找宿主的出口（后台渲染开关 / 请求）。必须在任何内核 worker 启动前装配。
            let _ = app_events::install_host_callbacks();

            // 主线程心跳：后台线程每 250 ms 往事件循环投递一次「我还在」，投递了却
            // 不执行 = 主线程被占住。这是"崩溃现场没有任何栈"时唯一能回答
            // 「主线程当时在跑哪条命令」的机制（见 diagnostics/main_thread_beat.rs）。
            diagnostics::main_thread_beat::install(app.handle());

            // 平台收敛层的一次性准备：音频会话、窗口形态、进程级内存预算。
            platform::init(app.handle());

            // 不再把 app_handle 经命令通道送给 audio engine worker ——
            // `EngineCommand` 已是内核的纯数据类型。worker 会在自己的循环里
            // 惰性从 `app_events::app_handle()` 取（见 engine.rs 的说明）。

            // ── 模型会话后台预热（绝不阻塞 UI 线程）────────────────────────
            // 会话构建 + 首次推理烟测在 GPU（DirectML）下需数秒（实测开启
            // DirectML 时启动到可交互 ~4s，CPU 仅 ~1s）。若这些工作发生在 UI
            // 线程 / 前端初始化命令 / 引擎 worker / 快照构建上，前端初始化与
            // 全部 IPC 都会被阻塞。这里只**派发**后台预热线程：UI 立即可交互，
            // 三个模型的会话在后台并行/串行构建，首个渲染或播放到来时通常已
            // 就绪（可用性查询 is_available 为非阻塞乐观语义，不触发构建）。
            //
            // 【为什么移动端不预热】预热的代价是**同时**持有三个会话的权重与工作区
            // （实测桌面峰值 +600 MB 量级）。移动端的内存上限在 1~1.5 GB，三个会话
            // 一起驻留会让"打开应用"这一步就被系统杀掉。移动端改为**用到哪个建哪个**
            // （`is_available` 是非阻塞乐观语义，不会因此卡住 UI）。
            if !platform::is_mobile() {
                crate::nsf_hifigan_onnx::ensure_background_prewarm();
                crate::fcpe_onnx::ensure_background_prewarm();
                crate::hnsep_onnx::ensure_background_prewarm();
            }

            // Prefer the OS-level app cache dir so peaks persist across runs.
            //
            // 【为什么不再拼一层 `hifishifter`】`app_cache_dir()` 现在已经是
            // `%LOCALAPPDATA%\HiFiShifter\cache`（由 `app_paths` 注入的目录覆盖），
            // 再拼一层会得到 `cache\hifishifter\waveform_peaks_cache` —— 叠床架屋，
            // 而且与 schema 里写的落点不一致。
            let base = app
                .path()
                .app_cache_dir()
                .unwrap_or_else(|_| hfspeaks_v2::default_cache_dir());
            let dir = base.join("waveform_peaks_cache");
            {
                let mut d = state
                    .waveform_cache_dir
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                *d = dir.clone();
            }
            let _ = hfspeaks_v2::ensure_cache_dir(&dir);

            // 渲染缓存与波形缓存同源（同一用户缓存根），使"重新打开工程不再
            // 重新合成"具备持久化落点；具体设置（开关/容量/自定义目录）在
            // 应用 UI 设置时下发（见下方 load_ui_settings）。
            let render_cache_base = base.join("render_cache");
            crate::render_cache::init(render_cache_base);

            // 加载持久化的最近工程列表。
            //
            // 【为什么不再用 `app.path().app_config_dir()`】路径改由内核统一计算：
            // ARA 插件没有 Tauri（依赖树守卫禁止），它必须自己算出**同一个**目录，
            // 否则两个形态各写一份设置 —— 用户在 App 里调好的外观、快捷键、语言
            // 在插件里全部失效。让内核算一次、两边都调用，就没有第二处可以算错。
            // 算出来的路径与 Tauri 的历史布局逐一对应（见 config_location 的模块注释）。
            match hifishifter_kernel::config_location::resolve_and_create(None) {
                Ok(cfg_dir) => {
                    let recent = crate::config::load_recent(&cfg_dir);
                    {
                        let mut p = state.project.lock().unwrap_or_else(|e| e.into_inner());
                        p.recent = recent;
                    }
                    let _ = state.config_dir.set(cfg_dir);
                }
                /*
                 * 【为什么必须喊出来】配置目录解析失败时，所有"保存设置"的路径都是
                 * `if let Some(dir) = state.config_dir.get()` —— 静默跳过。用户看到的是
                 * "改了什么，重启就还原"，而日志里一个字都没有。移动端真实发生过：
                 * Android 沙箱根算不出来（见 `app_paths::android_sandbox`），
                 * 于是首选项全部存不住，连日志详细程度都改不了。
                 */
                Err(error) => log::error!(
                    "user config directory unavailable: {error} — settings will NOT persist in this session"
                ),
            }

            // 启动即同步"为新的音频块启用循环"的进程级默认值：拖放导入、
            // 打开 v<4 工程的迁移等都可能在 get_ui_settings 之前发生，
            // 不能假设前端已先拉取过设置。
            if let Some(cfg_dir) = state.config_dir.get() {
                let ui = crate::config::load_ui_settings(cfg_dir);
                crate::config::set_loop_new_clips_default(ui.loop_new_clips);
                crate::config::set_sync_edits_across_takes(ui.sync_edits_across_takes);
                // 启动即同步渲染缓存配置：打开工程发生在 get_ui_settings 之前时
                // （外部文件关联、命令行传工程路径），也必须按用户的开关/容量生效。
                crate::render_cache::apply_settings(&ui.render_cache);
            }

            // 尝试恢复上次运行时保存的窗口状态（非强制性）
            //
            // 【为什么移动端整段跳过】移动端的窗口几何由系统给、随旋转变化，
            // `set_size` / `set_position` 要么被忽略、要么在分屏下造成异常行为；
            // 而下面那段"与显示器求交集"的算法在没有可枚举显示器的平台上会退化成
            // "居中"，也就是每次冷启动都做一次无意义的窗口操作。
            if platform::window::supports_window_state() {
            if let Some(cfg_dir) = state.config_dir.get() {
                if let Some(win) = app.get_webview_window("main") {
                    let ws = crate::config::load_window_state(cfg_dir);
                    let scale = win.scale_factor().unwrap_or(1.0);

                    // 尺寸：合法才应用（清洗后 None 时保持 tauri.conf.json 默认值）
                    if let (Some(w), Some(h)) = (ws.width, ws.height) {
                        let _ = win.set_size(tauri::Size::Logical(tauri::LogicalSize {
                            width: w,
                            height: h,
                        }));
                    }

                    // 位置：恢复出的矩形必须与某台已连接显示器有足够的可见
                    // 重叠，否则一律回退主显示器内居中。保存的是逻辑像素，
                    // 按 set_position(Logical) 的同一换算（当前 scale）转回
                    // 物理像素做交集判断 —— 校验的就是实际落点。处理两类
                    // 事故：保存后显示器被拔出/改变布局；历史版本在窗口
                    // 最小化时落盘的停泊坐标（如 -25600）。
                    if let (Some(x), Some(y)) = (ws.x, ws.y) {
                        let probe_w = ws.width.map(|w| w * scale).unwrap_or_else(|| {
                            win.inner_size().map(|s| s.width as f64).unwrap_or(1200.0)
                        });
                        let probe_h = ws.height.map(|h| h * scale).unwrap_or_else(|| {
                            win.inner_size().map(|s| s.height as f64).unwrap_or(800.0)
                        });
                        let probe = crate::config::PhysicalRect {
                            x: x as f64 * scale,
                            y: y as f64 * scale,
                            width: probe_w,
                            height: probe_h,
                        };
                        let monitor_bounds = |m: &tauri::Monitor| crate::config::PhysicalRect {
                            x: m.position().x as f64,
                            y: m.position().y as f64,
                            width: m.size().width as f64,
                            height: m.size().height as f64,
                        };
                        let monitors = win.available_monitors().unwrap_or_default();

                        // 与恢复矩形可见重叠量最大的显示器（若有）
                        let mut anchor: Option<(crate::config::PhysicalRect, f64)> = None;
                        for m in &monitors {
                            let bounds = monitor_bounds(m);
                            let (ow, oh) = crate::config::overlap_size(&probe, &bounds);
                            if ow < crate::config::MIN_VISIBLE_OVERLAP_W
                                || oh < crate::config::MIN_VISIBLE_OVERLAP_H
                            {
                                continue;
                            }
                            let area = ow * oh;
                            let better = match &anchor {
                                Some((_, best_area)) => area > *best_area,
                                None => true,
                            };
                            if better {
                                anchor = Some((bounds, area));
                            }
                        }

                        match anchor {
                            Some((bounds, _)) => {
                                // 位置有效；尺寸超出该显示器时钳制
                                if let (Some(w), Some(h)) = (ws.width, ws.height) {
                                    let (cw, ch) = crate::config::clamp_size_to_bounds(
                                        w * scale,
                                        h * scale,
                                        &bounds,
                                    );
                                    if cw < w * scale - 0.5 || ch < h * scale - 0.5 {
                                        let _ = win.set_size(tauri::Size::Physical(
                                            tauri::PhysicalSize {
                                                width: cw.round() as u32,
                                                height: ch.round() as u32,
                                            },
                                        ));
                                    }
                                }
                                let _ = win.set_position(tauri::Position::Logical(
                                    tauri::LogicalPosition {
                                        x: x as f64,
                                        y: y as f64,
                                    },
                                ));
                            }
                            None => {
                                // 回退：主显示器（缺失时取第一台已连接显示器）
                                // 内居中，尺寸钳制到该显示器。绝不让窗口落在
                                // 屏幕外导致"启动即不可见"。
                                let fallback = win
                                    .primary_monitor()
                                    .ok()
                                    .flatten()
                                    .or_else(|| monitors.first().cloned());
                                if let Some(m) = fallback {
                                    let bounds = monitor_bounds(&m);
                                    let (cw, ch) = crate::config::clamp_size_to_bounds(
                                        probe_w, probe_h, &bounds,
                                    );
                                    let _ =
                                        win.set_size(tauri::Size::Physical(tauri::PhysicalSize {
                                            width: cw.round() as u32,
                                            height: ch.round() as u32,
                                        }));
                                    let (px, py) =
                                        crate::config::centered_position((cw, ch), &bounds);
                                    let _ = win.set_position(tauri::Position::Physical(
                                        tauri::PhysicalPosition { x: px, y: py },
                                    ));
                                }
                            }
                        }
                    }

                    // 模式位交给收敛层：`set_fullscreen` / `maximize` 在移动目标上
                    // 不参与编译（见 `platform::window::apply_window_mode`）。
                    platform::window::apply_window_mode(
                        &win,
                        ws.fullscreen.unwrap_or(false),
                        ws.maximized.unwrap_or(false),
                    );
                }
            }
            } // `platform::window::supports_window_state()`

            // 禁用 WebView2 的浏览器级快捷键（Ctrl+Plus/Minus 缩放、Ctrl+F
            // 查找、F5 刷新等）—— 它们不可被页面取消，会抢占应用快捷键
            // （参数线微调 Ctrl+= / Ctrl+- 等）。与窗口状态恢复相互独立，
            // 因此放在 cfg_dir 块之外。
            //
            // 【为什么搬进收敛层】它带着 `cfg(target_os = "windows")`，而业务代码里
            // 不允许出现平台判断（见 `platform` 模块文档）。收敛层内部做同一件事，
            // 调用点因此对平台无感知。
            if let Some(win) = app.get_webview_window("main") {
                platform::window::configure_main_webview(&win);
            }

            // 启动时清理上次遗留的临时文件（后台线程，不阻塞启动）
            temp_manager::cleanup_stale_temp_files();

            // 未保存会话的导入素材：只保留最近 7 天用过的会话目录。
            // 【为什么按会话而不是按文件】一个会话目录就是"一次没保存的编辑"，
            // 里面的文件互相引用；按文件龄删会留下半个工程。后台线程，不阻塞启动。
            std::thread::spawn(|| {
                let Some(root) = hifishifter_kernel::app_paths::local_data_dir() else {
                    return;
                };
                let (removed, bytes) = hifishifter_kernel::media_paths::prune_unsaved_sessions(
                    &root,
                    hifishifter_kernel::media_paths::UNSAVED_SESSION_TTL,
                );
                if removed > 0 {
                    log::info!(
                        "[import] pruned {removed} expired unsaved session(s), freed {:.1} MB",
                        bytes as f64 / (1024.0 * 1024.0)
                    );
                }
            });

            mcp::initialize_from_preferences(app.handle());
            mcp::maybe_start_from_args(app.handle(), std::env::args());

            Ok(())
        })
        // 在窗口事件中监听 CloseRequested，保存窗口状态到配置目录
        .on_window_event(|win, event| {
            // 主窗口真正销毁（其 CloseRequested 可能被前端的"未保存更改"确认
            // 拦截，因此必须挂 Destroyed 而非 CloseRequested）→ 退出应用。
            // 否则"外观设置"等子窗口会让进程继续存活，出现主窗口已关、
            // 子窗口残留且无法关闭的情况；exit 会先同步关闭全部剩余窗口，
            // 再走 RunEvent::Exit 的引擎/会话清理。
            if let tauri::WindowEvent::Destroyed = event {
                if win.label() == "main" {
                    win.app_handle().exit(0);
                }
                return;
            }

            if let tauri::WindowEvent::CloseRequested { .. } = event {
                // 仅针对主窗口保存状态
                if win.label() != "main" {
                    return;
                }

                let maximized = win.is_maximized().unwrap_or(false);
                let fullscreen = win.is_fullscreen().unwrap_or(false);
                let minimized = win.is_minimized().unwrap_or(false);
                let visible = win.is_visible().unwrap_or(true);
                let mut x_opt = None;
                let mut y_opt = None;
                let mut w_opt = None;
                let mut h_opt = None;
                // 最小化（Windows 会把窗口停泊到 -32000 物理坐标，按 125% 缩放
                // 换算成逻辑像素正是 -25600 的污染来源）、最大化/全屏（此时
                // 几何是显示器边界而非窗口几何）、隐藏：捕获不到有意义的窗口
                // 几何。几何字段留 None → save_window_state 保留上一次的好值，
                // 只更新标志位；下次正常关闭时几何会被刷新。
                if !minimized && !maximized && !fullscreen && visible {
                    // 统一保存为逻辑像素：outer_position()/inner_size() 返回物理
                    // 像素，而恢复端按 Logical 解释；在 125%/150% 缩放屏上若不换算，
                    // 每次重启窗口都会放大 scale 倍并持续漂移。
                    let scale = win.scale_factor().unwrap_or(1.0);
                    if let Ok(pos) = win.outer_position() {
                        let logical: tauri::LogicalPosition<f64> = pos.to_logical(scale);
                        x_opt = Some(logical.x.round() as i32);
                        y_opt = Some(logical.y.round() as i32);
                    }
                    if let Ok(size) = win.inner_size() {
                        let logical: tauri::LogicalSize<f64> = size.to_logical(scale);
                        w_opt = Some(logical.width);
                        h_opt = Some(logical.height);
                    }
                }

                if let Some(cfg_dir) = win.app_handle().state::<state::AppState>().config_dir.get()
                {
                    let ws = crate::config::WindowState {
                        x: x_opt,
                        y: y_opt,
                        width: w_opt,
                        height: h_opt,
                        maximized: Some(maximized),
                        fullscreen: Some(fullscreen),
                    };
                    crate::config::save_window_state(cfg_dir, &ws);
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            commands::host_link_list,
            commands::host_link_open,
            commands::host_link_refresh,
            commands::host_link_submit,
            commands::host_link_release,
            commands::core_commands::ping,
            commands::core_commands::get_about_info,
            commands::pitch_progress_commands::get_clip_pitch_data,
            commands::formant_commands::analyze_clip_formants,
            commands::syllable_commands::get_clip_syllable_spans,
            commands::syllable_commands::cancel_clip_syllable_analysis,
            commands::syllable_commands::analyze_clip_syllables,
            commands::syllable_commands::get_param_block_view,
            commands::syllable_commands::set_param_block_edits,
            commands::syllable_commands::restore_game_param_blocks,
            commands::core_commands::get_runtime_info,
            commands::core_commands::consume_startup_project_path,
            commands::core_commands::mark_frontend_ready,
            commands::core_commands::set_ui_locale,
            commands::core_commands::get_timeline_state,
            commands::core_commands::get_timeline_state_lite,
            commands::core_commands::set_transport,
            commands::project_commands::close_window,
            commands::core_commands::undo_timeline,
            commands::core_commands::redo_timeline,
            commands::core_commands::history_step,
            commands::core_commands::history_seek,
            commands::core_commands::begin_undo_group,
            commands::core_commands::end_undo_group,
            commands::core_commands::get_history_state,
            commands::core_commands::set_history_position,
            commands::core_commands::record_param_selection_step,
            commands::core_commands::set_project_save_undo_history,
            commands::project_commands::get_project_meta,
            commands::project_commands::new_project,
            commands::project_commands::open_project_dialog,
            commands::project_commands::open_project,
            commands::recording_commands::import_project_dialog,
            commands::recording_commands::import_project,
            commands::project_commands::set_project_notes,
            commands::notebook_commands::seal_project_notes_history,
            commands::notebook_commands::notebook_put_asset,
            commands::notebook_commands::notebook_read_asset,
            commands::notebook_commands::notebook_list_assets,
            commands::notebook_commands::notebook_remove_asset,
            commands::notebook_commands::notebook_prune_assets,
            commands::notebook_commands::notebook_read_file_base64,
            commands::notebook_commands::notebook_read_clipboard_payload,
            commands::notebook_commands::notebook_write_clipboard_payload,
            commands::notebook_commands::notebook_read_clipboard_image,
            commands::notebook_commands::notebook_export_document,
            commands::notebook_commands::notebook_save_asset_as,
            commands::project_commands::save_project,
            commands::project_commands::list_projects,
            commands::project_save_commands::save_project_as,
            commands::project_save_commands::pick_project_save_path,
            commands::project_save_commands::save_project_to_path,
            commands::notebook_commands::get_auto_backup_settings,
            commands::notebook_commands::save_auto_backup_settings,
            commands::notebook_commands::run_timed_auto_backup,
            commands::recording_commands::get_recording_settings,
            commands::recording_commands::save_recording_settings,
            commands::recording_commands::get_recording_devices,
            commands::recording_commands::get_recording_apps,
            commands::recording_commands::start_recording,
            commands::recording_commands::stop_recording,
            commands::recording_commands::get_recording_state,
            commands::recording_commands::set_project_base_scale,
            commands::recording_commands::set_project_custom_scale,
            commands::recording_commands::set_project_stretch_settings,
            commands::recording_commands::set_project_timeline_settings,
            commands::timeline_clipboard_commands::set_timeline_tempo_map,
            commands::dialogs_commands::open_audio_dialog,
            commands::dialogs_commands::open_audio_dialog_multi,
            commands::dialogs_commands::open_audio_dialog_for_source,
            commands::file_browser_commands::get_media_audio_streams,
            commands::dialogs_commands::pick_output_path,
            commands::dialogs_commands::pick_directory,
            commands::dialogs_commands::open_midi_dialog,
            commands::waveform_commands::get_root_mix_waveform_peaks_segment,
            commands::waveform_commands::get_track_mix_waveform_peaks_segment,
            commands::waveform_commands::clear_waveform_cache,
            commands::waveform_commands::get_waveform_mipmap_binary,
            commands::waveform_commands::preload_waveform_mipmap,
            commands::waveform_commands::batch_get_waveform_mipmap,
            commands::voicebank_commands::voicebank_scan,
            commands::voicebank_commands::voicebank_save,
            commands::voicebank_commands::voicebank_audio,
            commands::voicebank_commands::voicebank_import,
            commands::timeline_commands::import_audio_item,
            commands::timeline_commands::import_audio_bytes,
            commands::timeline_commands::add_track,
            commands::timeline_commands::add_track_tree,
            commands::timeline_commands::remove_track,
            commands::timeline_commands::duplicate_track,
            commands::timeline_commands::move_track,
            commands::timeline_commands::set_track_state,
            commands::timeline_commands::select_track,
            commands::timeline_commands::set_project_length,
            commands::timeline_commands::get_track_summary,
            commands::params_commands::get_param_frames,
            commands::params_commands::set_param_frames,
            commands::params_commands::restore_param_frames,
            commands::params_commands::convert_mix_param,
            commands::params_commands::stretch_track_linked_params,
            commands::timeline_commands::add_clip,
            commands::timeline_commands::create_clips_bulk,
            commands::params_commands::get_static_param,
            commands::params_commands::set_static_param,
            commands::timeline_commands::remove_clip,
            commands::timeline_commands::remove_clips,
            commands::timeline_commands::move_clip,
            commands::timeline_commands::move_clips,
            commands::timeline_commands::get_clip_linked_params,
            commands::timeline_commands::apply_clip_linked_params,
            commands::timeline_commands::set_clip_state,
            commands::timeline_commands::set_clips_state_bulk,
            commands::gain_preview::set_gain_preview,
            commands::gain_preview::clear_gain_preview,
            commands::timeline_commands::set_clip_active_take,
            commands::timeline_commands::cycle_clip_takes,
            commands::timeline_commands::pack_clips_into_takes,
            commands::timeline_commands::explode_clip_takes,
            commands::timeline_commands::duplicate_clip_take,
            commands::timeline_commands::remove_clip_take,
            commands::timeline_commands::rename_clip_take,
            commands::timeline_commands::set_clip_take_reversed,
            commands::timeline_commands::set_clip_take_channel_mode,
            commands::timeline_commands::scan_and_convert_fake_stereo,
            commands::timeline_commands::add_clip_take_from_media,
            commands::timeline_commands::import_media_files_as_takes,
            commands::timeline_commands::duplicate_clips_bulk,
            commands::timeline_commands::replace_clip_source,
            commands::timeline_commands::check_source_files_changed,
            commands::timeline_commands::search_source_file_replacements,
            commands::timeline_commands::split_clip,
            commands::timeline_commands::split_clips_at,
            commands::timeline_commands::analyze_clip_silence,
            commands::timeline_commands::remove_clip_silence,
            commands::timeline_commands::close_track_gaps,
            commands::timeline_commands::glue_clips,
            commands::timeline_commands::group_clips,
            commands::timeline_commands::ungroup_clips,
            commands::timeline_commands::toggle_group_disabled,
            commands::timeline_commands::convert_clips_to_pitch_reference,
            commands::timeline_commands::update_pitch_reference,
            commands::timeline_commands::select_clip,
            commands::timeline_clipboard_commands::copy_timeline_clips,
            commands::timeline_clipboard_commands::copy_timeline_tracks,
            commands::timeline_clipboard_commands::paste_timeline_clipboard,
            commands::timeline_clipboard_commands::has_timeline_clipboard,
            commands::timeline_clipboard_commands::clipboard_kind,
            commands::clipboard::write_clipboard_text,
            commands::clipboard::write_system_clipboard_object,
            commands::clipboard::read_system_clipboard_object,
            commands::synth_commands::load_default_model,
            commands::synth_commands::load_model,
            commands::synth_commands::set_pitch_shift,
            commands::synth_commands::process_audio,
            commands::synth_commands::synthesize,
            commands::synth_commands::save_synthesized,
            commands::synth_commands::save_separated,
            commands::synth_commands::export_audio_advanced,
            commands::synth_commands::cancel_export_audio,
            commands::synth_commands::get_export_audio_defaults,
            commands::synth_commands::preview_export_audio_plan,
            commands::synth_commands::quick_export_selected_clips,
            commands::playback_commands::set_metronome,
            commands::playback_commands::play_original,
            commands::playback_commands::stop_audio,
            commands::playback_commands::get_playback_state,
            commands::playback_commands::start_background_render,
            commands::playback_commands::cancel_background_render,
            commands::pitch_progress_commands::get_pitch_analysis_progress,
            commands::pitch_progress_commands::get_syllable_analysis_progress,
            commands::diagnostics_commands::open_log_folder,
            commands::diagnostics_commands::pick_diagnostics_output_path,
            commands::diagnostics_commands::export_diagnostics,
            commands::diagnostics_commands::export_layout_json,
            commands::diagnostics_commands::export_theme_json,
            commands::diagnostics_commands::export_vibrato_presets_json,
            commands::diagnostics_commands::log_frontend_error,
            commands::onnx_status_commands::get_onnx_status,
            commands::onnx_status_commands::get_onnx_diagnostic,
            commands::onnx_status_commands::get_vslib_status,
            commands::onnx_status_commands::run_vocoder_benchmark,
            commands::onnx_status_commands::get_gpu_devices,
            commands::onnx_status_commands::get_dml_adapters,
            commands::file_browser_commands::list_directory,
            commands::file_browser_commands::stat_paths,
            commands::file_browser_commands::collect_folder_media,
            commands::file_browser_commands::create_directory,
            commands::file_browser_commands::rename_path,
            commands::file_browser_commands::delete_paths,
            commands::file_browser_commands::get_audio_file_info,
            commands::file_browser_commands::read_audio_preview,
            commands::file_browser_commands::search_files_recursive,
            commands::file_browser_commands::reveal_paths_in_file_manager,
            commands::file_browser_commands::open_path_with_default_app,
            commands::file_browser_commands::transliterate,
            commands::vocalshifter_commands::open_vocalshifter_dialog,
            commands::vocalshifter_commands::import_vocalshifter_project,
            commands::vocalshifter_commands::paste_vocalshifter_clipboard,
            commands::reaper_commands::open_reaper_dialog,
            commands::reaper_commands::import_reaper_project,
            commands::reaper_commands::paste_reaper_clipboard,
            commands::reaper_commands::has_reaper_clipboard,
            commands::cache_commands::get_render_cache_stats,
            commands::cache_commands::clear_render_cache,
            commands::cache_commands::open_render_cache_dir,
            commands::cache_commands::reveal_export_paths,
            commands::processor_caps_commands::get_processor_params,
            commands::midi_commands::get_midi_tracks,
            commands::midi_commands::read_midi_clipboard_to_memory,
            commands::midi_commands::import_midi_to_pitch,
            commands::midi_commands::import_midi_as_clip,
            commands::midi_commands::import_midi_as_take,
            commands::midi_commands::get_midi_take,
            commands::midi_commands::edit_midi_take,
            commands::midi_commands::create_midi_clip,
            commands::midi_commands::replace_midi_take,
            commands::midi_commands::split_midi_clip_tracks,
            commands::midi_commands::export_midi_take,
        commands::midi_commands::copy_midi_take,
        commands::midi_commands::copy_midi_notes,
        commands::midi_commands::paste_midi_notes,
            commands::midi_commands::set_midi_pitch_source,
            commands::midi_commands::attach_midi_pitch_source,
            commands::midi_commands::set_midi_preview,
            commands::midi_commands::bake_midi_pitch_source,
            commands::midi_commands::read_midi_file_notes,
            commands::midi_commands::read_midi_file_summary,
            commands::midi_commands::replace_midi_clip_data,
            commands::dialogs_commands::pick_midi_output_path,
    commands::dialogs_commands::save_output_to_location,
    commands::dialogs_commands::pick_files_bytes,
            commands::midi_export_commands::export_pitch_to_midi,
            commands::ui_settings_commands::get_ui_settings,
            commands::ui_settings_commands::save_ui_settings,
            commands::ui_settings_commands::ui_kv_dump,
            commands::ui_settings_commands::ui_kv_put,
            commands::ui_settings_commands::ui_kv_delete,
            commands::log_settings_commands::get_log_settings,
            commands::log_settings_commands::set_log_settings,
            commands::surface_commands::get_surface_profile,
    commands::surface_commands::set_system_bars,
    commands::surface_commands::get_surface_insets,
            commands::get_mcp_status,
            commands::set_mcp_enabled,
            commands::set_mcp_permissions,
            commands::set_mcp_preferences,
            commands::test_mcp_connection,
            commands::get_mcp_guide_info,
            commands::get_mcp_view,
            commands::acknowledge_mcp_view,
            commands::reply_mcp_view,
        ])
        .build(context)
        .expect("error while building tauri application")
        .run(|app_handle, event| match event {
            tauri::RunEvent::Exit => {
                app_handle.state::<mcp::McpControl>().stop();
                // 会话尾：正常退出也要留一行，才能与"日志被截断"区分开。
                crate::logging::write_session_footer("shutdown");
                // 退出前把渲染缓存的待写队列（`onExit` / `manual` 模式以及在途
                // 写入）排空；带超时，磁盘异常时也不能卡住退出流程。
                if !crate::render_cache::flush_blocking(std::time::Duration::from_secs(3)) {
                    log::warn!("[render_cache] pending writes did not drain before exit timeout");
                }

                // Shut down audio engine: stop meter thread, send Shutdown to
                // worker threads, and drop the channel sender so all worker
                // threads exit their recv loops.
                let state = app_handle.state::<state::AppState>();
                crate::recording::shutdown(state.inner());
                state.audio_engine.shutdown();

                // Force-drop all ONNX sessions to release GPU memory before exit.
                crate::nsf_hifigan_onnx::drop_shared_session();
                crate::fcpe_onnx::drop_shared_session();
                crate::hnsep_onnx::drop_shared_session();
            }
            // macOS：Finder 双击 / 右键用 HiFiShifter 打开走 LaunchServices
            // Apple Event，而不是进程 argv。必须在这里接住，否则应用已运行时
            // 打开第二个工程完全没有反应；冷启动时则要排队等前端监听就绪。
            #[cfg(target_os = "macos")]
            tauri::RunEvent::Opened { urls } => {
                let state = app_handle.state::<state::AppState>();
                log::info!("[open] received {} LaunchServices URL(s)", urls.len());
                let supported_count = urls
                    .iter()
                    .filter(|url| launch_args::path_from_open_url(url).is_some())
                    .count();
                if supported_count > 1 {
                    log::warn!(
                        "[open] multiple supported files; opening only the first of {supported_count}"
                    );
                }
                let Some(path) = launch_args::pick_supported_open_url(&urls) else {
                    log::warn!("[open] no supported project/media path in Opened event");
                    return;
                };
                let path = path.to_string_lossy().into_owned();
                if state.is_frontend_ready() {
                    if state.pending_startup_project_path_matches(&path) {
                        log::info!(
                            "[open] same path already queued; frontend consume will handle it"
                        );
                        return;
                    }
                    let payload = serde_json::json!({ "path": path });
                    match app_handle.emit("hs:external-project-open", payload) {
                        Ok(()) => log::info!("[open] emitted hs:external-project-open"),
                        Err(error) => {
                            log::error!("[open] failed to emit external project event: {error}");
                            state.set_pending_startup_project_path(Some(path));
                        }
                    }
                } else {
                    log::info!("[open] frontend not ready; queued pending startup path");
                    state.set_pending_startup_project_path(Some(path));
                }
            }
            _ => {}
        });
}

#[cfg(test)]
mod path_layout_tests {
    use super::*;

    /// 目录覆盖必须**逐项**等于内核算出来的路径。
    ///
    /// 【为什么在 app 侧再断言一遍】内核保证"它算得对"，这一条保证"它真的被装进
    /// Tauri 了"。两者之间只有 `app_directories_override` 一次赋值，而漏掉它的
    /// 症状（缓存又写回 `%LOCALAPPDATA%\com.arounder.hifishifter`）不会报错。
    #[test]
    fn the_directory_override_matches_the_kernel_layout() {
        let mut app = tauri::utils::config::AppConfig::default();
        apply_app_directories_override(&mut app);
        let Some(tauri::utils::config::AppDirectoriesOverride::Directories(dirs)) =
            app.app_directories_override
        else {
            panic!("expected a per-directory override");
        };
        assert_eq!(dirs.config, hifishifter_kernel::app_paths::config_dir());
        assert_eq!(
            dirs.local_data,
            hifishifter_kernel::app_paths::local_data_dir()
        );
        assert_eq!(dirs.cache, hifishifter_kernel::app_paths::cache_dir());
        assert_eq!(dirs.log, hifishifter_kernel::app_paths::log_dir());
        // 漫游数据与设置同一个家：否则 `app_data_dir` 会把 identifier 那一层带回来。
        assert_eq!(dirs.data, dirs.config);
    }

    /// 窗口配置里**不许**出现 `dataDirectory`。
    ///
    /// 【为什么这条是硬约束】Tauri 文档明确：`dataDirectory` 是
    /// `appDirectoriesOverride` **唯一管不到的**一项。谁哪天为了让某个窗口单独
    /// 隔离数据而加上它，那个窗口的 WebView 数据就会永远留在旧位置 —— 而且没有
    /// 任何报错。
    #[test]
    fn no_window_pins_its_own_data_directory() {
        for (label, raw) in [
            ("tauri.conf.json", include_str!("../tauri.conf.json")),
            (
                "tauri.windows.conf.json",
                include_str!("../tauri.windows.conf.json"),
            ),
            (
                "tauri.macos.conf.json",
                include_str!("../tauri.macos.conf.json"),
            ),
            (
                "tauri.linux.conf.json",
                include_str!("../tauri.linux.conf.json"),
            ),
        ] {
            let config: serde_json::Value =
                serde_json::from_str(raw).unwrap_or_else(|e| panic!("{label}: {e}"));
            if let Some(windows) = config
                .pointer("/app/windows")
                .and_then(|value| value.as_array())
            {
                for window in windows {
                    assert!(
                        window.get("dataDirectory").is_none(),
                        "{label} 里某个窗口设了 dataDirectory：它不受 appDirectoriesOverride 影响"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod mcp_stdio_cli_tests {
    use super::*;
    use hifishifter_mcp::discovery::{self, InstanceDocument, InstanceKind, InstanceRecord};

    fn registry(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("hfs_mcp_stdio_cli_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create registry");
        dir
    }

    fn record(
        instance_id: &str,
        port: u16,
        kind: InstanceKind,
        target_id: Option<&str>,
    ) -> InstanceRecord {
        InstanceRecord {
            instance_id: instance_id.into(),
            pid: std::process::id(),
            endpoint: format!("http://127.0.0.1:{port}/mcp"),
            port,
            project_name: "Song".into(),
            project_path: None,
            updated_at_unix_ms: discovery::now_unix_ms(),
            auth_token: Some(format!("token-{instance_id}")),
            handshake: "hifishifter-mcp-v1".into(),
            lease_ttl_ms: 45_000,
            kind,
            documents: target_id
                .map(|target_id| InstanceDocument {
                    target_id: target_id.into(),
                    name: "HiFiShifter document 7".into(),
                    kind: "ara-document".into(),
                    host_kind: "native".into(),
                    revision: Some("r1".into()),
                    view_attached: true,
                })
                .into_iter()
                .collect(),
            host: (kind == InstanceKind::PluginHost).then(|| "Test Host 1.0".to_owned()),
            app_executable: None,
        }
    }

    fn args(extra: &[&str]) -> Vec<String> {
        std::iter::once("HiFiShifter".to_owned())
            .chain(std::iter::once("--mcp-stdio".to_owned()))
            .chain(extra.iter().map(|value| (*value).to_owned()))
            .collect()
    }

    #[test]
    fn mcp_target_requires_its_own_flags_and_never_falls_back_to_app() {
        let dir = registry("target");
        discovery::write_instance_record(&dir, &record("app-1", 42001, InstanceKind::App, None))
            .unwrap();
        discovery::write_instance_record(
            &dir,
            &record("plugin-1", 42002, InstanceKind::PluginHost, Some("doc:1:7")),
        )
        .unwrap();

        // No target: the legacy App surface only.
        let resolved = resolve_mcp_stdio_endpoint(&args(&[]), Some(&dir)).unwrap();
        assert_eq!(resolved.endpoint, "http://127.0.0.1:42001/mcp");

        // Explicit target: the plug-in host document and its lease token.
        let resolved =
            resolve_mcp_stdio_endpoint(&args(&["--mcp-target=doc:1:7"]), Some(&dir)).unwrap();
        assert_eq!(resolved.endpoint, "http://127.0.0.1:42002/mcp");
        assert_eq!(resolved.auth_token.as_deref(), Some("token-plugin-1"));

        for extra in [
            vec!["--mcp-target=doc:1:7", "--mcp-project=Song"],
            vec!["--mcp-target=doc:1:7", "--mcp-url=http://127.0.0.1:9/mcp"],
            vec!["--mcp-target=doc:1:7", "--mcp-token-file=nope.txt"],
            vec!["--mcp-target="],
        ] {
            let error = resolve_mcp_stdio_endpoint(&args(&extra), Some(&dir)).unwrap_err();
            assert!(error.contains("--mcp-target"), "{error}");
        }

        // A missing target lists what exists but never falls back.
        let error =
            resolve_mcp_stdio_endpoint(&args(&["--mcp-target=doc:1:99"]), Some(&dir)).unwrap_err();
        assert!(error.contains("doc:1:7"), "{error}");
        assert!(error.contains("doc:1:99"), "{error}");
        assert!(error.contains("no fallback"), "{error}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_plugin_selector_follows_the_unique_plugin_target_and_never_the_app() {
        let dir = registry("plugin_selector");
        discovery::write_instance_record(&dir, &record("app-1", 42010, InstanceKind::App, None))
            .unwrap();

        // With no plug-in host the selector must not fall back to the App lease.
        let error = resolve_mcp_stdio_endpoint(&args(&["--mcp-plugin"]), Some(&dir)).unwrap_err();
        assert!(error.contains("plug-in"), "{error}");
        assert!(error.contains("never falls back to the App"), "{error}");

        discovery::write_instance_record(
            &dir,
            &record("plugin-1", 42011, InstanceKind::PluginHost, Some("doc:1:7")),
        )
        .unwrap();
        let resolved = resolve_mcp_stdio_endpoint(&args(&["--mcp-plugin"]), Some(&dir)).unwrap();
        assert_eq!(resolved.endpoint, "http://127.0.0.1:42011/mcp");
        assert_eq!(resolved.auth_token.as_deref(), Some("token-plugin-1"));
        assert_eq!(resolved.target_id.as_deref(), Some("doc:1:7"));
        assert!(resolved.follow_plugin_target);

        // --mcp-plugin + --mcp-target stays an exact, pinned selection.
        let pinned = resolve_mcp_stdio_endpoint(
            &args(&["--mcp-plugin", "--mcp-target=doc:1:7"]),
            Some(&dir),
        )
        .unwrap();
        assert_eq!(pinned.endpoint, "http://127.0.0.1:42011/mcp");
        assert_eq!(pinned.target_id.as_deref(), Some("doc:1:7"));
        assert!(!pinned.follow_plugin_target);

        for extra in [
            vec!["--mcp-plugin", "--mcp-project=Song"],
            vec!["--mcp-plugin", "--mcp-url=http://127.0.0.1:9/mcp"],
            vec!["--mcp-plugin", "--mcp-token-file=nope.txt"],
        ] {
            let error = resolve_mcp_stdio_endpoint(&args(&extra), Some(&dir)).unwrap_err();
            assert!(error.contains("--mcp-plugin"), "{error}");
        }

        // Two targets on the same host -> fail closed with candidates.
        discovery::write_instance_record(
            &dir,
            &record("plugin-1", 42011, InstanceKind::PluginHost, Some("doc:1:7")),
        )
        .unwrap();
        let two = InstanceRecord {
            documents: vec![
                InstanceDocument {
                    target_id: "doc:1:7".into(),
                    name: "A".into(),
                    kind: "ara-document".into(),
                    host_kind: "native".into(),
                    revision: None,
                    view_attached: true,
                },
                InstanceDocument {
                    target_id: "capture:1:9".into(),
                    name: "Capture 9".into(),
                    kind: "capture".into(),
                    host_kind: "capture".into(),
                    revision: None,
                    view_attached: true,
                },
            ],
            ..record("plugin-1", 42011, InstanceKind::PluginHost, Some("doc:1:7"))
        };
        discovery::write_instance_record(&dir, &two).unwrap();
        let error = resolve_mcp_stdio_endpoint(&args(&["--mcp-plugin"]), Some(&dir)).unwrap_err();
        assert!(error.contains("more than one target"), "{error}");
        assert!(error.contains("capture:1:9"), "{error}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_stdio_without_target_only_selects_app_leases() {
        let dir = registry("app_only");
        discovery::write_instance_record(
            &dir,
            &record("plugin-1", 42003, InstanceKind::PluginHost, Some("doc:1:8")),
        )
        .unwrap();
        let error = resolve_mcp_stdio_endpoint(&args(&[]), Some(&dir)).unwrap_err();
        assert!(error.contains("--mcp-target"), "{error}");
        assert!(error.contains("doc:1:8"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
