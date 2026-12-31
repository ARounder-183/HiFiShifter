//! HiFiShifter 的离线音频内核。
//!
//! 这里放**不依赖 Tauri、也不依赖音频设备**的那部分：时间线模型、混音、拉伸、
//! 渲染缓存、声码器、音高分析与编辑。ARA 插件侧（`hifishifter-plugin`）只依赖这一层，
//! 于是插件不会把 WebView2 / Tauri 运行时带进 DAW 进程。
//!
//! ## 边界是怎么定下来的
//!
//! 不是按"依赖闭包"拍的，而是**实测**出来的：从 `mixdown` 出发做 `crate::` 引用闭包、
//! 剥离 `#[cfg(test)]` 里的引用、排除设备层 `audio_engine`，得到 **41 个模块**；
//! 并且这 41 个模块的**生产代码里一处 `tauri::` 都没有**。
//!
//! 定这条边靠两处改造（都在 app 层做掉，见各自的提交说明）：
//! - [`host`]：内核 worker 要触发宿主侧的后台渲染时走回调，而不是直接够
//!   `commands::playback`；
//! - [`events::events`]：UI 事件走进程级出口，调用点不再持有 `tauri::AppHandle`。
//!
//! 留在 app 侧的是：`commands`（IPC 包装）、`audio_engine` 的设备半边
//! （`engine.rs` 的 cpal 流、`snapshot.rs`）、剪贴板/搜索/录制等宿主功能，
//! 以及 `tauri` 本身。
//!
//! ## 与 app 的关系
//!
//! 内核是 app 的依赖。app 侧 `backend/src-tauri/src/lib.rs` 用 `pub use`
//! 把这些模块再接回 crate 根，于是 app 里 `crate::mixdown::…` 这类**既有路径完全不变**。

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

// ── 出口与基础设施 ──────────────────────────────────────────────────────────
// 用户级目录的**唯一**计算点（App 与插件共用），以及随之而来的一次性迁移。
// 两者必须排在最前：任何落盘模块都建立在它们给出的路径之上。
pub mod app_paths;
pub mod app_paths_migrate;
pub mod build_info;
pub mod byte_budget_cache;
pub mod config_location;
pub mod engine_command;
pub mod events;
// 「另存为 / 打开」对话框的类型过滤词表：插件（COM/GTK/Cocoa）与独立 App（rfd）共用。
pub mod file_types;
pub mod host;
pub mod log_limiter;
pub mod log_policy;
pub mod log_settings;
pub mod logfile;
pub mod model_paths;
pub mod model_store;
pub mod param_blocks;
pub mod rt_retirement;
pub mod ui_settings_apply;
pub mod util;

// 模型路径的读取函数直接挂到 crate 根：声码器与 FCPE 模块里写的是
// `crate::nsf_hifigan_model_dir()` 这类调用，挂到根上就不必改那些调用点。
pub use model_paths::{fcpe_onnx_path, game_model_dir, hnsep_model_dir, nsf_hifigan_model_dir};

/// 热路径调试日志：经 `log::debug!` 走统一日志管线；只有用户选择「高」档时
/// 才产生格式化开销（默认「低」档不会输出）。
///
/// 【为什么内核也要有这份】这些宏原先定义在 app 的 crate 根，而调用点遍布内核模块
/// （渲染器、音高分析、缓存）。宏是文本作用域的，模块搬走后必须跟着搬 —— 或者像
/// [`crate::log_limiter`] 那样把实现放进内核。两个都做了：宏在这里重定义，
/// 限流的实现也搬进了内核。
macro_rules! debug_eprintln {
    ($($arg:tt)*) => {
        log::debug!($($arg)*);
    }
}

/// 限流警告：同一调用点每 10 秒最多输出一条，窗口内被抑制的条数会在
/// 下一条输出前以 `[throttled]` 汇总行补记。
macro_rules! log_warn_limited {
    ($($arg:tt)*) => {
        $crate::log_limiter::emit_limited(
            log::Level::Warn,
            file!(),
            line!(),
            format_args!($($arg)*),
        )
    };
}

/// 按**动态键**限流的警告：每类键每 10 秒最多一条。
///
/// 【与 `log_warn_limited!` 的分工】后者按编译期调用点分桶，适合"同一行被循环反复
/// 触发"；本宏按运行期键分桶，适合"同一个调用点承载多种错误"（如前端上报的 invoke
/// 失败，每个方法名是一类）。两者共用同一个 10 秒窗口语义。
#[allow(unused_macros)]
macro_rules! log_warn_limited_key {
    ($key:expr, $($arg:tt)*) => {
        $crate::log_limiter::emit_limited_key(
            log::Level::Warn,
            $key,
            format_args!($($arg)*),
        )
    };
}

// ── 时间线模型 ──────────────────────────────────────────────────────────────
pub mod editor;
pub mod hfspeaks_v2;
pub mod search;
pub mod state;

// ── 曲线与参数 ──────────────────────────────────────────────────────────────
pub mod fade_axes;
pub mod fade_curves;
pub mod frame_grid;
pub mod gain;
pub mod models;
pub mod pitch_bridge;
pub mod pitch_config;
pub mod vibrato;

// ── 时间拉伸（原生构建见 build.rs）────────────────────────────────────────────
#[cfg(feature = "soundtouch")]
pub mod soundtouch;
pub mod sstretch;
pub mod time_stretch;

// ── 解码 / 编码 / 媒体 ──────────────────────────────────────────────────────
pub mod audio_utils;
pub mod encode;
pub mod media;
pub mod midi_clipboard;
pub mod midi_edit;
pub mod midi_event_table;
pub mod midi_export;
pub mod midi_import;
pub mod midi_preview;
pub mod midi_take;
pub mod pitch_midi_export;

// ── 渲染与缓存 ──────────────────────────────────────────────────────────────
pub mod clip_render;
pub mod mixdown;
pub mod render_cache;
pub mod render_key;
pub mod renderer;
pub mod seam;
pub mod synth_clip_cache;

// ── 声码器 ──────────────────────────────────────────────────────────────────
pub mod formant_cache;
pub mod formant_morph;
pub mod glottal_rd;
pub mod growl;
pub mod hnsep_chunk;
pub mod hnsep_dsp;
#[cfg(feature = "onnx")]
pub mod hnsep_resources;
#[cfg(not(feature = "onnx"))]
#[path = "hnsep_resources_stub.rs"]
pub mod hnsep_resources;
pub mod host_pcm_cache;
pub mod rd_tension;
pub mod world_vocoder;

#[cfg(feature = "onnx")]
pub mod mel_utils;

// `nsf_hifigan_onnx` / `hnsep_onnx` / `fcpe_onnx` 在关闭 `onnx` feature 时用各自的 stub。
// 这里用 `#[path]` 直接顶替模块名（app 原来的写法是另起一个名字再 `use ... as ...`），
// 好处是**调用点完全不需要 cfg**。
#[cfg(feature = "onnx")]
pub mod nsf_hifigan_onnx;
#[cfg(not(feature = "onnx"))]
#[path = "nsf_hifigan_onnx_stub.rs"]
pub mod nsf_hifigan_onnx;

#[cfg(feature = "onnx")]
pub mod hnsep_onnx;
#[cfg(not(feature = "onnx"))]
#[path = "hnsep_onnx_stub.rs"]
pub mod hnsep_onnx;

#[cfg(feature = "onnx")]
pub mod fcpe_onnx;
#[cfg(not(feature = "onnx"))]
#[path = "fcpe_onnx_stub.rs"]
pub mod fcpe_onnx;

#[cfg(feature = "onnx")]
pub mod vocoder_ort_session;

// GPU 信息 / DirectML 适配器：Windows 有真实现，别的平台用 stub。
#[cfg(target_os = "windows")]
pub mod gpu_info;
#[cfg(not(target_os = "windows"))]
#[path = "gpu_info_stub.rs"]
pub mod gpu_info;

// 「诊断进行中 → 实时通路静音」的进程级计数。它**不是** Windows 专属：
// 写入方是 kernel 里的预热/基准测试，读取方是 app 的音频回调与插件的实时输出
// 阶段 —— 两者在三个平台上都存在。此前它被 cfg(windows) 挡着，于是
// Linux/macOS 上这几处调用点编译不过（ONNX 通路一开就暴露）。
pub mod diagnostics_busy;

// DirectML 适配器枚举：真实现要用 windows crate 的 DXGI，只有 Windows 有。
#[cfg(target_os = "windows")]
pub mod dml_adapters;
#[cfg(not(target_os = "windows"))]
#[path = "dml_adapters_stub.rs"]
pub mod dml_adapters;

// ── 音高分析 / 编辑 ─────────────────────────────────────────────────────────
pub mod pitch_analysis;
pub mod pitch_clip;
pub mod pitch_editing;
pub mod streaming_pitch;

// GAME 自动音符分块。关闭 `onnx` feature 时也保留配置/切分/后处理，
// 只有实际推理函数缺席；调用方按能力探测后回退到 VAD。
pub mod game_onnx;

// ── 通道与声道策略 ──────────────────────────────────────────────────────────
pub mod channel_decision;
pub mod channel_mode;
pub mod channel_policy;
pub mod channel_scan;
pub mod stereo_detect;

// ── 宿主 take 几何（App 的 .rpp 导入与插件的实时读数共用同一份解算）────────
pub mod take_geometry;

// ── 宿主数值的"同一个量"判据（绑定 / 写回 / 几何分类共用）──────────────────
pub mod host_value;

// ── 工程与杂项 ──────────────────────────────────────────────────────────────
pub mod clip_rendering_state;
pub mod config;
pub mod folder_scan;
pub mod media_paths;
pub mod note_blocks;
pub mod notebook_assets;
pub mod project;
pub mod silence_detect;
pub mod temp_manager;
pub mod unicode_path;
pub mod validation;

// ── 可选的原生声码器（闭源、仅 Windows x86_64）──────────────────────────────
//
// 【为什么必须带 target_arch】`vslib.rs` 里的 `#[link(name = "vslib_x64")]` 是**链接期**
// 指令：只要这个模块参与编译，链接器就必须在搜索路径里找到那份导入库。而
// `build.rs` 只在 x86_64-Windows 上把 `third_party/vslib` 加进搜索路径（那份 .lib
// 本身就是 x64 机器码，链不进 ARM64）。少了 `target_arch`，Windows ARM64 会一路编译
// 成功、在最后一步链接时报
// `LNK1181: cannot open input file 'vslib_x64.lib'` —— 跑 46016687058 的
// `Build Backend (windows-arm64)` 正是这样红的（在此之前它连 CMake 都没过，所以这
// 条不一致一直没被暴露）。
//
// 这行必须与 `renderer/mod.rs` 的 `pub mod vslib_processor;`、app 侧 `lib.rs` 的
// `pub(crate) use hifishifter_kernel::vslib;` 逐字一致；三处任何一处少一个
// `target_arch` 都会得到同一个链接失败，所以由
// `scripts/checks/check-vslib-arch-gate.py` 逐条核对。
#[cfg(all(feature = "vslib", target_os = "windows", target_arch = "x86_64"))]
pub mod vslib;

// ── 节拍器（`EngineCommand` 的载荷类型在这里）──────────────────────────────
pub mod metronome;

// ── 测试用的进程级环境变量锁 ────────────────────────────────────────────────
//
// `std::env::set_var` 是**进程级**的，而 cargo 默认并行跑用例。多个模块都要改
// `HIFISHIFTER_*` 变量时必须共用同一把锁 —— 两个模块各自声明一把等于没加锁，
// 而那正是"环境变量没生效"类偶发失败的成因。
#[cfg(test)]
pub(crate) mod test_env {
    use std::sync::{Mutex, MutexGuard};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// 取锁（中毒按既有 `lock_or_recover` 纪律恢复，不 panic）。
    pub(crate) fn guard() -> MutexGuard<'static, ()> {
        ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

// ── 测试专用的分配计量 ──────────────────────────────────────────────────────
//
// 【为什么内核也要有一份】`streaming_pitch` 那条"峰值工作集与素材长度解耦"的验收
// 只能靠真的量分配量来验证 —— 比较输出曲线或帧数完全覆盖不到这一点。
// `#[global_allocator]` 是**按 crate 生效**的：内核的测试二进制需要自己的那一份，
// 借不到 app 的。两边实现逐字相同。
//
// 只在测试构建下替换分配器，发布二进制走系统分配器，无任何运行时开销。
#[cfg(test)]
pub mod alloc_probe {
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
    /// 串行运行（见 `streaming_pitch` 里调用处的 `#[ignore]` 说明与 `--test-threads=1`）。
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
