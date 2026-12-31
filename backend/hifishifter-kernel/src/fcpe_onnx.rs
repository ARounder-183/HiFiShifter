//! FCPE ONNX音高检测：为片段分析提供F0，替代WORLD Harvest/DIO。
//! 可用性查询只读；App生命周期显式预热，实际分析按需加载模型。

use num_complex::Complex32;
use ort::session::Session;
use ort::value::Tensor;
use ort::value::TensorElementType;
use rustfft::FftPlanner;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// FCPE model frequency range — must match the model's training parameters.
/// Source: HachiTune FCPEPitchDetector.h (open-ai-tuning/HachiTune)
/// f0ToCent(32.7) → centToF0 for 360-bin output layer.
pub const FCPE_F0_MIN_HZ: f64 = 32.7;
pub const FCPE_F0_MAX_HZ: f64 = 1975.5;

/// Precomputed cent table matching HachiTune FCPEPitchDetector::initCentTable().
/// centTable[i] = cent(32.7) + (cent(1975.5) - cent(32.7)) * i / (n_bins - 1)
static CENT_TABLE: OnceLock<Vec<f64>> = OnceLock::new();

fn get_cent_table(n_bins: usize) -> &'static [f64] {
    CENT_TABLE.get_or_init(|| {
        let n = n_bins.max(2);
        let cent_min = 1200.0 * (FCPE_F0_MIN_HZ / 10.0).log2();
        let cent_max = 1200.0 * (FCPE_F0_MAX_HZ / 10.0).log2();
        let span = cent_max - cent_min;
        (0..n)
            .map(|i| cent_min + span * (i as f64) / ((n - 1) as f64))
            .collect()
    })
}

/// Convert cent to Hz (matching HachiTune FCPEPitchDetector::centToF0).
fn cent_to_hz(cent: f64) -> f64 {
    10.0 * (2.0f64).powf(cent / 1200.0)
}

static ORT_INIT: OnceLock<Result<(), String>> = OnceLock::new();
/// One idle FCPE session plus the EP generation it was built for.
struct PooledFcpeSession<S> {
    session: S,
    generation: u64,
}

/// Idle sessions and the number of sessions that exist (idle + leased + building).
struct FcpeSessionPoolState<S> {
    idle: Vec<PooledFcpeSession<S>>,
    total: usize,
}

type FcpeSessionPool<S> = (Mutex<FcpeSessionPoolState<S>>, Condvar);

/// The FCPE session pool. Default capacity is 1 (the App / VST behavior: one
/// shared session). Headless batch raises the limit inside a scoped guard so
/// its workers can run FCPE inference in parallel.
static SESSION_POOL: OnceLock<FcpeSessionPool<Arc<Mutex<Session>>>> = OnceLock::new();
static SESSION_POOL_LIMIT: AtomicUsize = AtomicUsize::new(1);

fn session_pool() -> &'static FcpeSessionPool<Arc<Mutex<Session>>> {
    SESSION_POOL.get_or_init(|| {
        (
            Mutex::new(FcpeSessionPoolState {
                idle: Vec::new(),
                total: 0,
            }),
            Condvar::new(),
        )
    })
}

/// Scoped override of the FCPE session pool capacity.
///
/// Only the headless batch workers use it; dropping the guard restores the
/// previous (usually 1) limit. The limit is capped at 4: more sessions cost
/// more DirectML memory than they buy in throughput.
pub struct FcpeSessionPoolScope {
    previous: usize,
}

impl Drop for FcpeSessionPoolScope {
    fn drop(&mut self) {
        SESSION_POOL_LIMIT.store(self.previous, Ordering::Release);
        if let Some((_, notify)) = SESSION_POOL.get() {
            notify.notify_all();
        }
    }
}

/// Temporarily raise the FCPE session pool capacity to `limit` (clamped to 1..=4).
pub fn scope_session_pool(limit: usize) -> FcpeSessionPoolScope {
    let limit = limit.clamp(1, 4);
    let previous = SESSION_POOL_LIMIT.swap(limit, Ordering::AcqRel);
    if let Some((_, notify)) = SESSION_POOL.get() {
        notify.notify_all();
    }
    FcpeSessionPoolScope { previous }
}

/// A checked-out FCPE session. Dropping it returns the session to the idle
/// pool when the EP generation is still current and the pool has room.
struct FcpeSessionLease {
    session: Option<Arc<Mutex<Session>>>,
    generation: u64,
}

impl FcpeSessionLease {
    fn session(&self) -> Option<&Arc<Mutex<Session>>> {
        self.session.as_ref()
    }
}

impl Drop for FcpeSessionLease {
    fn drop(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };
        return_session_to_pool(
            session_pool(),
            &SESSION_POOL_LIMIT,
            session,
            self.generation,
            crate::vocoder_ort_session::ep_settings_generation(),
        );
    }
}

/// Return a checked-out session to the idle pool, or retire it when its EP
/// generation is stale or the pool no longer has room for it.
fn return_session_to_pool<S>(
    pool: &FcpeSessionPool<S>,
    limit: &AtomicUsize,
    session: S,
    generation: u64,
    current_generation: u64,
) {
    let (lock, notify) = pool;
    let mut state = lock.lock().unwrap_or_else(|error| error.into_inner());
    let limit = limit.load(Ordering::Acquire).max(1);
    if generation == current_generation && state.total <= limit {
        state.idle.push(PooledFcpeSession {
            session,
            generation,
        });
    } else {
        state.total = state.total.saturating_sub(1);
    }
    notify.notify_all();
}

fn clear_session_pool() {
    if let Some((lock, notify)) = SESSION_POOL.get() {
        let mut state = lock.lock().unwrap_or_else(|error| error.into_inner());
        let removed = state.idle.len();
        state.idle.clear();
        state.total = state.total.saturating_sub(removed);
        notify.notify_all();
    }
}

/// Take an idle session for the current EP generation, or build one when the
/// pool has capacity. If every slot is busy the caller waits for a return.
fn acquire_pooled_session<S, G>(
    pool: &FcpeSessionPool<S>,
    limit: &AtomicUsize,
    current_generation: G,
    mut build: impl FnMut() -> Result<(S, u64), crate::vocoder_ort_session::SessionBuildError>,
) -> Result<(S, u64), crate::vocoder_ort_session::SessionBuildError>
where
    G: Fn() -> u64,
{
    let (lock, notify) = pool;
    loop {
        // Re-read on every iteration: a waiter may wake after a device switch,
        // and must not start a build for the generation it originally saw.
        let generation = current_generation();
        let mut state = lock
            .lock()
            .map_err(|error| format!("FCPE session pool lock poisoned: {error}"))?;
        while let Some(entry) = state.idle.pop() {
            if entry.generation == generation {
                return Ok((entry.session, entry.generation));
            }
            state.total = state.total.saturating_sub(1);
        }
        let limit = limit.load(Ordering::Acquire).max(1);
        if state.total < limit {
            state.total += 1;
            drop(state);
            match build() {
                Ok((session, built_generation)) => {
                    if current_generation() == built_generation {
                        return Ok((session, built_generation));
                    }
                    // EP changed during the build: drop the stale session and
                    // retry. Release the pool mutex *before* looping: the next
                    // iteration locks it again, and std::sync::Mutex is not
                    // re-entrant. Keeping the guard alive across a recursive
                    // acquire deadlocked both the prewarm and every pitch job.
                    drop(session);
                    let mut state = lock.lock().unwrap_or_else(|error| error.into_inner());
                    state.total = state.total.saturating_sub(1);
                    notify.notify_all();
                    drop(state);
                    continue;
                }
                Err(error) => {
                    let mut state = lock.lock().unwrap_or_else(|error| error.into_inner());
                    state.total = state.total.saturating_sub(1);
                    notify.notify_all();
                    return Err(error);
                }
            }
        }
        let _state = notify
            .wait(state)
            .map_err(|error| format!("FCPE session pool lock poisoned: {error}"))?;
    }
}

fn acquire_shared_session(
) -> Result<FcpeSessionLease, crate::vocoder_ort_session::SessionBuildError> {
    let (session, generation) = acquire_pooled_session(
        session_pool(),
        &SESSION_POOL_LIMIT,
        crate::vocoder_ort_session::ep_settings_generation,
        build_new_shared_session,
    )?;
    Ok(FcpeSessionLease {
        session: Some(session),
        generation,
    })
}

/// Ensure at least one session exists (prewarm path).
fn ensure_shared_session() -> Result<(), crate::vocoder_ort_session::SessionBuildError> {
    let lease = acquire_shared_session()?;
    drop(lease);
    Ok(())
}

static LOGGED_UNAVAILABLE: AtomicBool = AtomicBool::new(false);

fn ensure_ort_init() -> Result<(), String> {
    crate::vocoder_ort_session::ensure_ort_backend();
    match ORT_INIT.get_or_init(|| {
        // commit() returns false if the global ORT environment was already
        // committed by another module — that's fine, the active environment
        // remains valid. We still need to ensure the OrtEnv is created.
        ort::init().with_name("hifishifter").commit();

        if let Err(e) = ort::environment::Environment::current() {
            return Err(format!("failed to create ORT environment: {e}"));
        }
        Ok(())
    }) {
        Ok(()) => Ok(()),
        Err(e) => Err(e.clone()),
    }
}

fn debug_enabled() -> bool {
    crate::log_policy::probes_enabled()
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().trim_matches('"').to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn default_model_guess() -> Option<PathBuf> {
    // 开发态才推断编译树路径；发行产物绝不烘进构建机绝对路径（构建路径脱敏）。
    if !cfg!(debug_assertions) {
        return None;
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    let bundled = manifest
        .join("resources")
        .join("models")
        .join("fcpe")
        .join("fcpe.onnx");
    if bundled.is_file() {
        return Some(bundled);
    }

    // 开发树兜底：模型仍放在 app crate 的 `resources/` 下（那才是打包时带的东西）。
    // 见 `nsf_hifigan_onnx.rs` 里同一处的说明。
    let app_bundled = manifest.parent().map(|p| {
        p.join("src-tauri")
            .join("resources")
            .join("models")
            .join("fcpe")
            .join("fcpe.onnx")
    });
    if let Some(app_bundled) = app_bundled {
        if app_bundled.is_file() {
            return Some(app_bundled);
        }
    }

    let root_model = manifest.join("..").join("..").join("fcpe.onnx");
    if root_model.is_file() {
        return Some(root_model);
    }

    // 发布/便携环境：模型位于可执行文件同级的 models/ 目录中
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let p = exe_dir.join("models").join("fcpe").join("fcpe.onnx");
            if p.is_file() {
                return Some(p);
            }
        }
    }

    None
}

fn resolve_model_path() -> Result<PathBuf, String> {
    if let Some(onnx) = env_path("HIFISHIFTER_FCPE_ONNX") {
        return Ok(onnx);
    }

    if let Some(onnx) = crate::fcpe_onnx_path().map(|p| p.to_path_buf()) {
        return Ok(onnx);
    }

    if let Some(dir) = env_path("HIFISHIFTER_FCPE_MODEL_DIR") {
        let p = dir.join("fcpe.onnx");
        if p.is_file() {
            return Ok(p);
        }
    }

    default_model_guess().ok_or_else(|| {
        "FCPE ONNX model not found. Set HIFISHIFTER_FCPE_ONNX or HIFISHIFTER_FCPE_MODEL_DIR."
            .to_string()
    })
}

fn build_session_with_ep(onnx_path: &Path) -> Result<Session, String> {
    let (session, _ep) = crate::vocoder_ort_session::build_ort_session(
        onnx_path,
        crate::vocoder_ort_session::OrtSessionRole::PitchDetector,
    )?;
    Ok(session)
}

/// Build one fresh FCPE session under the global single-flight build lease.
///
/// The lease covers creation + the first-inference smoke test; DirectML
/// forbids two concurrent builds and forbids a build while another session is
/// doing its first inference. Returns the session together with the EP
/// generation it was built for so the pool can reject a session that became
/// stale before it could be handed out.
fn build_new_shared_session(
) -> Result<(Arc<Mutex<Session>>, u64), crate::vocoder_ort_session::SessionBuildError> {
    let _build_flight =
        crate::vocoder_ort_session::acquire_session_build_lock(std::time::Duration::from_secs(20))?;
    // 构建期间 EP 设置再次变化（用户连续切换设备）→ 丢弃陈旧结果并重建。
    for _ in 0..3 {
        let generation_before = crate::vocoder_ort_session::ep_settings_generation();
        ensure_ort_init()?;
        let onnx_path = resolve_model_path()?;
        let session = build_session_with_ep(&onnx_path)?;
        if crate::vocoder_ort_session::ep_settings_generation() != generation_before {
            log::warn!(
                "[fcpe] inference device changed during session build — rebuilding with the new EP"
            );
            continue;
        }
        return Ok((Arc::new(Mutex::new(session)), generation_before));
    }
    Err("inference device kept changing during session build".into())
}

/// Drop the shared session to release GPU/CPU memory. Called on app exit.
pub fn drop_shared_session() {
    clear_session_pool();
    log::error!("[fcpe] shared session dropped");
}

/// Reset the shared session so the next inference rebuilds it with the
/// current EP choice (e.g. after user switches from WebGPU to DirectML).
pub fn update_ort_ep(_choice: &str, _device_id: Option<i32>) {
    crate::vocoder_ort_session::set_runtime_ep_override(Some(_choice.to_string()));
    crate::vocoder_ort_session::set_runtime_dml_device_id(_device_id);
    clear_session_pool();
    // 异步预热：立即在后台用新 EP 重建会话，把秒级构建移出 pitch 分析热路径。
    // 【测试进程不能留游离构建线程】见 `async_session_prewarm_enabled`。
    if !crate::vocoder_ort_session::async_session_prewarm_enabled() {
        return;
    }
    std::thread::Builder::new()
        .name("ort-session-prewarm-fcpe".into())
        .spawn(|| {
            if let Err(e) = ensure_shared_session() {
                log::warn!("[fcpe] session pre-warm failed: {e}");
            }
        })
        .ok();
}

/// 后台预热结果：None = 尚未尝试/进行中；Some(Ok) = 就绪；Some(Err) = 失败。
/// `is_available()` 的非阻塞依据。
static PREWARM: OnceLock<Mutex<Option<Result<(), String>>>> = OnceLock::new();
static PREWARM_STARTED: AtomicBool = AtomicBool::new(false);

/// 幂等地启动一次后台会话预热（**绝不阻塞**调用线程）。
///
/// App启动流程显式调用；`is_available()`只读结果，不启动预热。会话构建可能耗时数秒
/// （GPU EP 的首次推理尤其慢），绝不能发生在 UI 线程 / 前端初始化命令 /
/// 引擎 worker / 快照构建上 —— 那会阻塞前端初始化与全部 IPC。
pub fn ensure_background_prewarm() {
    if PREWARM_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("ort-prewarm-fcpe".to_string())
        .spawn(|| {
            // 【预热也要静音】预热做的是"建会话 + 首推理烟测"，与基准测试同一类负载，
            // 而且它在**启动时**自动跑 —— 用户报的"启动就有杂音"正是它。
            let _busy = crate::diagnostics_busy::enter("prewarm-fcpe");
            let _budget = crate::vocoder_ort_session::DiagnosticBudget::enter(2);
            let res = ensure_shared_session();
            // 【等不到租约不是结论】见 `prewarm_verdict`：诊断运行整段持有构建租约，
            // 预热可能在它上面等到超时。那既不代表模型坏，也不该被缓存成"不可用"
            // （那会让渲染链整条跳过直到重启）。
            match crate::vocoder_ort_session::prewarm_verdict(res) {
                Some(verdict) => {
                    *PREWARM
                        .get_or_init(|| Mutex::new(None))
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(verdict);
                }
                None => PREWARM_STARTED.store(false, Ordering::Release),
            }
        });
}

/// 已明确判定不可用时的错误信息（"尚未尝试"不算不可用）。
fn confirmed_unavailable() -> Option<String> {
    let guard = PREWARM
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    match guard.as_ref() {
        Some(Err(e)) => Some(e.clone()),
        _ => None,
    }
}

/// **非阻塞**可用性查询：绝不构建会话（构建交给后台预热 / 显式加载路径）。
///
/// 尚未预热完成时返回 true（乐观）—— 调用方在 false 时会跳过处理器/分离/
/// 分析路径，乐观是安全侧；真实失败会在首次实际使用或预热完成时暴露并缓存。
pub fn is_available() -> bool {
    // 保持只读；预热由宿主生命周期显式启动，实际分析仍按需加载，不能因查询创建后台线程。
    match confirmed_unavailable() {
        Some(e) => {
            if debug_enabled() && !LOGGED_UNAVAILABLE.swap(true, Ordering::Relaxed) {
                log::warn!("fcpe_onnx: unavailable: {e}");
            }
            false
        }
        None => true,
    }
}

fn resample_f0_linear(values: &[f64], out_len: usize) -> Vec<f64> {
    if out_len == 0 {
        return Vec::new();
    }
    if values.is_empty() {
        return vec![0.0; out_len];
    }
    if values.len() == out_len {
        return values.to_vec();
    }
    if values.len() == 1 {
        return vec![values[0]; out_len];
    }
    if out_len == 1 {
        return vec![values[0]];
    }

    let in_len = values.len();
    let scale = (in_len - 1) as f64 / (out_len - 1) as f64;
    let mut out = vec![0.0f64; out_len];
    for (of, out_v) in out.iter_mut().enumerate() {
        let t_in = (of as f64) * scale;
        let i0 = t_in.floor() as usize;
        let i1 = (i0 + 1).min(in_len - 1);
        let frac = t_in - (i0 as f64);
        let a = values[i0];
        let b = values[i1];
        *out_v = a + (b - a) * frac;
    }
    out
}

fn sanitize_f0(mut f0: Vec<f64>, f0_floor: f64, f0_ceil: f64) -> Vec<f64> {
    let floor = f0_floor.max(1.0);
    let ceil = f0_ceil.max(floor);
    for v in &mut f0 {
        if !v.is_finite() || *v <= 0.0 {
            *v = 0.0;
            continue;
        }
        *v = v.clamp(floor, ceil);
    }
    f0
}

static CACHED_FCPE_SR: OnceLock<u32> = OnceLock::new();
static CACHED_FCPE_HOP: OnceLock<usize> = OnceLock::new();
static CACHED_FCPE_N_FFT: OnceLock<usize> = OnceLock::new();
static CACHED_FCPE_WIN: OnceLock<usize> = OnceLock::new();
static CACHED_FCPE_FMIN: OnceLock<f32> = OnceLock::new();
static CACHED_FCPE_FMAX: OnceLock<f32> = OnceLock::new();

fn env_fcpe_sr() -> u32 {
    *CACHED_FCPE_SR.get_or_init(|| {
        std::env::var("HIFISHIFTER_FCPE_SAMPLE_RATE")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(16_000)
    })
}

fn env_fcpe_hop() -> usize {
    *CACHED_FCPE_HOP.get_or_init(|| {
        std::env::var("HIFISHIFTER_FCPE_HOP")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(160)
    })
}

fn env_fcpe_n_fft() -> usize {
    *CACHED_FCPE_N_FFT.get_or_init(|| {
        std::env::var("HIFISHIFTER_FCPE_N_FFT")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(1024)
    })
}

fn env_fcpe_win() -> usize {
    *CACHED_FCPE_WIN.get_or_init(|| {
        std::env::var("HIFISHIFTER_FCPE_WIN_SIZE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(1024)
    })
}

fn env_fcpe_fmin() -> f32 {
    *CACHED_FCPE_FMIN.get_or_init(|| {
        std::env::var("HIFISHIFTER_FCPE_FMIN")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0)
    })
}

fn env_fcpe_fmax(sr: u32) -> f32 {
    *CACHED_FCPE_FMAX.get_or_init(|| {
        std::env::var("HIFISHIFTER_FCPE_FMAX")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or((sr as f32) * 0.5)
    })
}

/// 每次分析都要用到的、只由进程级常量决定的 STFT 前置产物。
///
/// `n_fft` / `win_size` 来自 `CACHED_FCPE_*`（env 读一次即固定），因此窗口系数与
/// FFT plan 在整个进程内只需构建一次。原实现每次推理都 `FftPlanner::new()` +
/// `hann_window()` 重建，分块后每 30 s 调一次，属于纯浪费。
struct MelStftPlan {
    n_fft: usize,
    win_size: usize,
    window: Arc<Vec<f32>>,
    fft: Arc<dyn rustfft::Fft<f32>>,
}

static MEL_STFT_PLAN: OnceLock<Mutex<Option<Arc<MelStftPlan>>>> = OnceLock::new();

fn mel_stft_plan_cached(n_fft: usize, win_size: usize) -> Arc<MelStftPlan> {
    let slot = MEL_STFT_PLAN.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(plan) = guard.as_ref() {
        if plan.n_fft == n_fft && plan.win_size == win_size {
            // 取 Arc 后即释放锁：整段 mel 计算不该被这把锁串行化。
            return Arc::clone(plan);
        }
    }
    let mut planner = FftPlanner::<f32>::new();
    let plan = Arc::new(MelStftPlan {
        n_fft,
        win_size,
        window: Arc::new(crate::mel_utils::hann_window(win_size)),
        fft: planner.plan_fft_forward(n_fft),
    });
    *guard = Some(Arc::clone(&plan));
    plan
}

/// mel 滤波bank，展平为行主序 `[n_mels × n_freqs]`。
///
/// 同样只由进程级常量决定，构建一次即可。展平（而非保留 `Array2`）是为了让
/// "某一 mel 带与功率谱的点积"退化成一次连续切片的 zip 求和 —— `Array2` 的
/// `[[m, f]]` 逐元素索引在 128 × 513 的双重循环里无法向量化。
struct MelFilterbank {
    sr: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
    flat: Arc<Vec<f32>>,
}

static MEL_FILTERBANK: OnceLock<Mutex<Option<MelFilterbank>>> = OnceLock::new();

fn mel_filterbank_cached(
    sr: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f32,
    fmax: f32,
) -> Arc<Vec<f32>> {
    let slot = MEL_FILTERBANK.get_or_init(|| Mutex::new(None));
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(cached) = guard.as_ref() {
        if cached.sr == sr
            && cached.n_fft == n_fft
            && cached.n_mels == n_mels
            && cached.fmin == fmin
            && cached.fmax == fmax
        {
            return Arc::clone(&cached.flat);
        }
    }
    let n_freqs = n_fft / 2 + 1;
    let bank = crate::mel_utils::mel_filterbank_slaney(sr, n_fft, n_mels, fmin, fmax);
    let mut flat = Vec::with_capacity(n_mels * n_freqs);
    for m in 0..n_mels {
        for f in 0..n_freqs {
            flat.push(bank[[m, f]]);
        }
    }
    let flat = Arc::new(flat);
    *guard = Some(MelFilterbank {
        sr,
        n_fft,
        n_mels,
        fmin,
        fmax,
        flat: Arc::clone(&flat),
    });
    flat
}

/// 计算 log-mel 频谱，返回 `(mel, n_frames)`。
///
/// `time_major` 决定输出布局：`true` → `[n_frames × n_mels]`（一帧的 mel 连续），
/// `false` → `[n_mels × n_frames]`。由调用方按模型期望的输入轴直接索取，因此
/// `[B,T,M]` 的模型不再需要一次整块转置拷贝。
///
/// ## 为什么按帧融合，而不是先算整张频谱再乘 bank
///
/// 原实现先把功率谱写进一张 `n_freqs × n_frames`（= 513 × T）矩阵，第二遍才乘
/// 滤波bank。那张矩阵是分析期单项最大的分配：16 kHz / hop 160 下 1 小时素材是
/// 36 万帧 → 513 × 360k × 4B ≈ **739 MB**；而它每一列（一帧）算完即被消费、
/// 从不回看。融合后只需 `n_freqs` 长度的功率 scratch，内存与素材长度彻底解耦，
/// 顺带消除了"逐帧跨 513 行跳写"的糟糕缓存局部性。
fn build_mel_from_waveform(
    waveform: &[f32],
    in_sr: u32,
    n_mels: usize,
    time_major: bool,
) -> Result<(Vec<f32>, usize), String> {
    let target_sr = env_fcpe_sr();
    let hop = env_fcpe_hop();
    let n_fft = env_fcpe_n_fft();
    let win_size = env_fcpe_win();
    let fmin = env_fcpe_fmin();
    let fmax = env_fcpe_fmax(target_sr);

    if hop == 0 || n_fft == 0 || win_size == 0 || n_mels == 0 {
        return Err("fcpe mel config invalid".to_string());
    }
    // win_size 与 n_fft 来自两个独立的环境变量，必须交叉校验：
    // win_size > n_fft 时下方 `fft_buf[i]`（0..win_size 覆盖到 n_fft 之外）
    // 与 `fft_buf[win_size..]` 都会直接越界 panic —— 环境变量是用户可配的
    // 输入，这里必须把它变成一条可恢复的 Err。
    if win_size > n_fft {
        return Err(format!(
            "fcpe mel config invalid: HIFISHIFTER_FCPE_WIN_SIZE ({win_size}) must not exceed HIFISHIFTER_FCPE_N_FFT ({n_fft})"
        ));
    }

    let y = crate::mel_utils::linear_resample_mono(waveform, in_sr, target_sr);
    let pad_left = ((win_size as isize - hop as isize) / 2).max(0) as usize;
    let pad_right = ((win_size as isize - hop as isize + 1) / 2).max(0) as usize;
    let y = crate::mel_utils::reflect_pad(&y, pad_left, pad_right);
    if y.len() < win_size {
        return Ok((vec![(1e-9f32).ln(); n_mels], 1));
    }

    let n_frames = 1 + (y.len().saturating_sub(win_size)) / hop;
    let n_freqs = n_fft / 2 + 1;

    let plan = mel_stft_plan_cached(n_fft, win_size);
    let fb = mel_filterbank_cached(target_sr, n_fft, n_mels, fmin, fmax);

    let mut fft_buf = vec![Complex32::new(0.0, 0.0); n_fft];
    // 单帧功率谱 scratch：整段分析里唯一与帧数无关的工作缓冲。
    let mut power = vec![0.0f32; n_freqs];
    let mut frame_mel = vec![0.0f32; n_mels];
    let mut mel = vec![0.0f32; n_mels * n_frames];

    for frame in 0..n_frames {
        let start = frame * hop;
        for i in 0..win_size {
            fft_buf[i] = Complex32::new(y[start + i] * plan.window[i], 0.0);
        }
        for c in &mut fft_buf[win_size..] {
            *c = Complex32::new(0.0, 0.0);
        }
        plan.fft.process(&mut fft_buf);

        for (f, p) in power.iter_mut().enumerate() {
            let c = fft_buf[f];
            *p = (c.re * c.re + c.im * c.im).sqrt();
        }

        for (m, out) in frame_mel.iter_mut().enumerate() {
            let band = &fb[m * n_freqs..(m + 1) * n_freqs];
            let mut acc = 0.0f32;
            for (b, p) in band.iter().zip(power.iter()) {
                acc += b * p;
            }
            *out = (acc.max(1e-9)).ln();
        }

        if time_major {
            mel[frame * n_mels..(frame + 1) * n_mels].copy_from_slice(&frame_mel);
        } else {
            for (m, v) in frame_mel.iter().enumerate() {
                mel[m * n_frames + frame] = *v;
            }
        }
    }

    Ok((mel, n_frames))
}

fn decode_model_output_to_f0_hz(
    shape: &ort::value::Shape,
    data: &[f32],
    _f0_floor: f64,
    _f0_ceil: f64,
) -> Vec<f64> {
    if data.is_empty() {
        return Vec::new();
    }

    // Direct F0 output: [T], [1,T] or [B,T].
    let dims: &[i64] = shape;

    if dims.len() <= 2 {
        return data
            .iter()
            .map(|&v| {
                if v.is_finite() && v > 0.0 {
                    v as f64
                } else {
                    0.0
                }
            })
            .collect();
    }

    // Class/logit output (commonly 360 bins): [B,T,C] or [B,C,T].
    if dims.len() == 3 {
        let b = (dims[0].max(1)) as usize;
        let d1 = (dims[1].max(1)) as usize;
        let d2 = (dims[2].max(1)) as usize;

        let (t, c, btc_layout) = if d2 >= 64 {
            (d1, d2, true) // [B,T,C]
        } else if d1 >= 64 {
            (d2, d1, false) // [B,C,T]
        } else {
            (d1.max(d2), d1.min(d2).max(1), true)
        };

        if t == 0 || c == 0 {
            return Vec::new();
        }

        let total = b.saturating_mul(t).saturating_mul(c);
        if total == 0 || data.len() < total {
            return Vec::new();
        }

        // Precompute cent table matching HachiTune's initCentTable()
        let cent_table = get_cent_table(c);
        // HachiTune uses confidence threshold 0.05
        let threshold: f32 = 0.05;

        let mut out = Vec::with_capacity(t);
        for ti in 0..t {
            // Step 1: find global argmax (confidence check)
            let mut best_k = 0usize;
            let mut best_v = f32::NEG_INFINITY;

            for k in 0..c {
                let idx = if btc_layout { ti * c + k } else { k * t + ti };
                let v = data[idx];
                if v > best_v {
                    best_v = v;
                    best_k = k;
                }
            }

            // Confidence threshold (matching HachiTune)
            if best_v <= threshold {
                out.push(0.0);
                continue;
            }

            // Step 2: local weighted average in cent space (±4 bins)
            let local_start = best_k.saturating_sub(4);
            let local_end = (best_k + 4).min(c.saturating_sub(1));

            let mut weighted_sum = 0.0f64;
            let mut weight_sum = 0.0f64;

            for k in local_start..=local_end {
                let idx = if btc_layout { ti * c + k } else { k * t + ti };
                let v = data[idx] as f64;
                weighted_sum += cent_table[k] * v;
                weight_sum += v;
            }

            let hz = if weight_sum > 1e-9 {
                let cent = weighted_sum / weight_sum;
                cent_to_hz(cent)
            } else {
                0.0
            };
            out.push(hz);
        }
        return out;
    }

    data.iter()
        .map(|&v| {
            if v.is_finite() && v > 0.0 {
                v as f64
            } else {
                0.0
            }
        })
        .collect()
}

fn tensor_rank_from_outlet(outlet: &ort::value::Outlet) -> usize {
    outlet.dtype().tensor_shape().map(|s| s.len()).unwrap_or(0)
}

fn build_waveform_tensor_for_rank(rank: usize, waveform: Vec<f32>) -> Result<Tensor<f32>, String> {
    match rank {
        1 => Tensor::from_array(([waveform.len()], waveform.into_boxed_slice()))
            .map_err(|e| format!("build FCPE input [T] failed: {e}")),
        2 => Tensor::from_array(([1usize, waveform.len()], waveform.into_boxed_slice()))
            .map_err(|e| format!("build FCPE input [1,T] failed: {e}")),
        _ => Tensor::from_array((
            [1usize, 1usize, waveform.len()],
            waveform.into_boxed_slice(),
        ))
        .map_err(|e| format!("build FCPE input [1,1,T] failed: {e}")),
    }
}

/// FCPE 模型的 I/O 元数据快照。
struct FcpeModelIo {
    /// 输入插口的 (名称, 张量秩, 元素类型)。
    input_meta: Vec<(String, usize, Option<TensorElementType>)>,
    /// 首个输入的声明形状（mel 输入用它判断 M=128 落在哪条轴）。
    mel_shape: Vec<i64>,
    /// 人类可读的 I/O 概要，进错误信息与调试日志。
    io_summary: String,
}

/// 双输入模型的具名标量副输入（sr 或占位 config）。
enum FcpeScalarInput {
    Int64(Tensor<i64>),
    Int32(Tensor<i32>),
    Aux(Tensor<f32>),
}

/// 已构建完毕、等待推理的 FCPE 输入。
enum PreparedFcpeInput {
    Single {
        name: String,
        tensor: Tensor<f32>,
        /// 进 "FCPE run failed (...)" 错误信息的分支标签。
        label: &'static str,
    },
    WithSecond {
        name: String,
        tensor: Tensor<f32>,
        second_name: String,
        second: FcpeScalarInput,
        label: &'static str,
    },
}

/// 读取 FCPE 模型的 I/O 元数据（会话对象初始化后固定不变）。
///
/// 【为什么单独一趟】把它从推理里拆出来，重 CPU 的 mel STFT 与输入张量
/// 构建就能在**共享会话锁外**完成 —— 旧实现把整段 STFT 放在锁内，
/// 多个分析线程会为一次与 ORT 无关的纯 CPU 计算互相排队。
fn read_fcpe_model_io(session: &Session) -> FcpeModelIo {
    let input_meta: Vec<(String, usize, Option<TensorElementType>)> = session
        .inputs()
        .iter()
        .map(|o| {
            (
                o.name().to_string(),
                tensor_rank_from_outlet(o),
                o.dtype().tensor_type(),
            )
        })
        .collect();

    let mel_shape: Vec<i64> = session
        .inputs()
        .first()
        .and_then(|o| o.dtype().tensor_shape())
        .map(|s| s.iter().copied().collect())
        .unwrap_or_else(|| vec![-1, -1, 128]);

    let io_summary = {
        let ins: Vec<String> = session
            .inputs()
            .iter()
            .map(|o| {
                let ty = o
                    .dtype()
                    .tensor_type()
                    .map(|t| format!("{t:?}"))
                    .unwrap_or_else(|| "unknown".to_string());
                let shape = o
                    .dtype()
                    .tensor_shape()
                    .map(|s| format!("{:?}", &**s))
                    .unwrap_or_else(|| "[]".to_string());
                format!("{}:{ty}:{shape}", o.name())
            })
            .collect();
        let outs: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| {
                let ty = o
                    .dtype()
                    .tensor_type()
                    .map(|t| format!("{t:?}"))
                    .unwrap_or_else(|| "unknown".to_string());
                let shape = o
                    .dtype()
                    .tensor_shape()
                    .map(|s| format!("{:?}", &**s))
                    .unwrap_or_else(|| "[]".to_string());
                format!("{}:{ty}:{shape}", o.name())
            })
            .collect();
        format!("inputs=[{}], outputs=[{}]", ins.join(", "), outs.join(", "))
    };

    if debug_enabled() {
        log::info!("fcpe_onnx: model io = {io_summary}");
    }

    FcpeModelIo {
        input_meta,
        mel_shape,
        io_summary,
    }
}

/// 按模型元数据构建全部输入张量（mel STFT / 波形拷贝 / 标量副输入）。
///
/// 纯 CPU 计算，不触碰 ORT 会话 —— 调用方必须在**共享会话锁外**执行它。
/// 错误信息与旧实现逐字一致（含 io_summary 与分支标签），任何测试或日志
/// 匹配都不受影响。
fn prepare_fcpe_input(
    io: &FcpeModelIo,
    waveform: &[f32],
    sample_rate: u32,
) -> Result<PreparedFcpeInput, String> {
    let input_meta = &io.input_meta;
    if input_meta.is_empty() {
        return Err("FCPE model has no inputs".to_string());
    }

    // 直接按模型期望的轴序产出 mel，省掉一次整块转置拷贝。
    let build_mel = || -> Result<Tensor<f32>, String> {
        let mel_axis = io.mel_shape.iter().position(|&d| d == 128).unwrap_or(2);
        let n_mels = 128usize;
        let time_major = mel_axis == 2;
        let (mel, t) = build_mel_from_waveform(waveform, sample_rate, n_mels, time_major)
            .map_err(|e| format!("{e}; {}", io.io_summary))?;
        if time_major {
            Tensor::from_array(([1usize, t, n_mels], mel.into_boxed_slice()))
                .map_err(|e| format!("build FCPE mel tensor [B,T,M] failed: {e}"))
        } else {
            Tensor::from_array(([1usize, n_mels, t], mel.into_boxed_slice()))
                .map_err(|e| format!("build FCPE mel tensor [B,M,T] failed: {e}"))
        }
    };

    if input_meta.len() == 1 {
        let (first_name, rank, _) = &input_meta[0];
        if first_name.eq_ignore_ascii_case("mel") && *rank == 3 {
            let tensor = build_mel()?;
            return Ok(PreparedFcpeInput::Single {
                name: first_name.clone(),
                tensor,
                label: "mel-input",
            });
        }
        let tensor = build_waveform_tensor_for_rank(*rank, waveform.to_vec())?;
        return Ok(PreparedFcpeInput::Single {
            name: first_name.clone(),
            tensor,
            label: "single-input",
        });
    }

    if input_meta.len() == 2 {
        let (first_name, first_rank, _) = &input_meta[0];
        let (second_name, _, second_ty) = &input_meta[1];

        if first_name.eq_ignore_ascii_case("mel") && *first_rank == 3 {
            let tensor = build_mel()?;
            let (second, label) = match second_ty {
                Some(TensorElementType::Int64) => (
                    FcpeScalarInput::Int64(
                        Tensor::from_array(((), vec![env_fcpe_sr() as i64]))
                            .map_err(|e| format!("build FCPE sr(int64) failed: {e}"))?,
                    ),
                    "mel+sr:int64",
                ),
                Some(TensorElementType::Int32) => (
                    FcpeScalarInput::Int32(
                        Tensor::from_array(((), vec![env_fcpe_sr() as i32]))
                            .map_err(|e| format!("build FCPE sr(int32) failed: {e}"))?,
                    ),
                    "mel+sr:int32",
                ),
                _ => (
                    FcpeScalarInput::Aux(
                        Tensor::from_array(((), vec![0.0f32]))
                            .map_err(|e| format!("build FCPE aux(float32) failed: {e}"))?,
                    ),
                    "mel+aux",
                ),
            };
            return Ok(PreparedFcpeInput::WithSecond {
                name: first_name.clone(),
                tensor,
                second_name: second_name.clone(),
                second,
                label,
            });
        }

        let tensor = build_waveform_tensor_for_rank(*first_rank, waveform.to_vec())?;
        // Common FCPE exports use (audio, sr) where sr is int scalar/tensor.
        let (second, label) = match second_ty {
            Some(TensorElementType::Int64) => (
                FcpeScalarInput::Int64(
                    Tensor::from_array(((), vec![sample_rate as i64]))
                        .map_err(|e| format!("build FCPE sr(int64) failed: {e}"))?,
                ),
                "audio+sr:int64",
            ),
            Some(TensorElementType::Int32) => (
                FcpeScalarInput::Int32(
                    Tensor::from_array(((), vec![sample_rate as i32]))
                        .map_err(|e| format!("build FCPE sr(int32) failed: {e}"))?,
                ),
                "audio+sr:int32",
            ),
            _ => (
                FcpeScalarInput::Aux(
                    Tensor::from_array(((), vec![0.0f32]))
                        .map_err(|e| format!("build FCPE aux(float32) failed: {e}"))?,
                ),
                "audio+aux",
            ),
        };
        return Ok(PreparedFcpeInput::WithSecond {
            name: first_name.clone(),
            tensor,
            second_name: second_name.clone(),
            second,
            label,
        });
    }

    Err(format!(
        "Unsupported FCPE input arity: {} (expected 1 or 2); {}",
        input_meta.len(),
        io.io_summary
    ))
}

/// 持锁推理已构建好的输入（唯一的锁内工作就是 `session.run`）。
fn run_prepared_fcpe_input(
    session: &mut Session,
    prepared: PreparedFcpeInput,
    f0_floor: f64,
    f0_ceil: f64,
    io_summary: &str,
) -> Result<Vec<f64>, String> {
    let outputs = match prepared {
        PreparedFcpeInput::Single {
            name,
            tensor,
            label,
        } => session
            .run(ort::inputs![name.as_str() => tensor])
            .map_err(|e| format!("FCPE run failed ({label}): {e}; {io_summary}"))?,
        PreparedFcpeInput::WithSecond {
            name,
            tensor,
            second_name,
            second,
            label,
        } => match second {
            FcpeScalarInput::Int64(sr) => session
                .run(ort::inputs![name.as_str() => tensor, second_name.as_str() => sr])
                .map_err(|e| format!("FCPE run failed ({label}): {e}; {io_summary}"))?,
            FcpeScalarInput::Int32(sr) => session
                .run(ort::inputs![name.as_str() => tensor, second_name.as_str() => sr])
                .map_err(|e| format!("FCPE run failed ({label}): {e}; {io_summary}"))?,
            FcpeScalarInput::Aux(aux) => session
                .run(ort::inputs![name.as_str() => tensor, second_name.as_str() => aux])
                .map_err(|e| format!("FCPE run failed ({label}): {e}; {io_summary}"))?,
        },
    };

    let first_out = outputs
        .into_iter()
        .next()
        .ok_or_else(|| "FCPE returned no outputs".to_string())?;
    let (_shape, data) = first_out
        .1
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("extract FCPE output failed: {e}"))?;
    Ok(decode_model_output_to_f0_hz(
        _shape, data, f0_floor, f0_ceil,
    ))
}

/// F0 推理（单声道 f32 输入）。
///
/// 分析流水线本身就以 f32 持有单声道素材（FCPE 的通道输入也是 f32），因此这是
/// 首选入口 —— 走它就不会为了调用而把整段素材转成 f64 再转回来。
pub fn infer_f0_hz_f32(
    mono: &[f32],
    sample_rate: u32,
    frame_period_ms: f64,
    f0_floor: f64,
    f0_ceil: f64,
) -> Result<Vec<f64>, String> {
    if mono.is_empty() {
        return Ok(Vec::new());
    }

    let fp = if frame_period_ms.is_finite() && frame_period_ms > 0.1 {
        frame_period_ms
    } else {
        5.0
    };

    let target_frames = ((mono.len() as f64) / (sample_rate.max(1) as f64) * 1000.0 / fp)
        .round()
        .max(1.0) as usize;

    let lease = acquire_shared_session()?;
    let shared = lease
        .session()
        .ok_or_else(|| "FCPE session lease is empty".to_string())?;

    // 第一段（短暂持锁）：读取模型 I/O 元数据。会话对象初始化后元数据固定
    // 不变；即使共享会话随后被重建（设备切换），同一路模型文件的元数据也一致。
    let io = {
        let session = shared
            .lock()
            .map_err(|e| format!("FCPE session lock poisoned: {e}"))?;
        read_fcpe_model_io(&session)
    };

    // 第二段（锁外）：构建输入张量。mel STFT 是纯 CPU 计算、与 ORT 无关，
    // 放在共享会话锁内会让所有分析线程为它排队（旧实现的问题）。
    let prepared = prepare_fcpe_input(&io, mono, sample_rate)?;

    // 第三段（持锁）：推理。锁内只剩 session.run 本身。
    let mut session = shared
        .lock()
        .map_err(|e| format!("FCPE session lock poisoned: {e}"))?;

    let output_values =
        run_prepared_fcpe_input(&mut session, prepared, f0_floor, f0_ceil, &io.io_summary)?;

    if output_values.is_empty() {
        return Ok(vec![0.0; target_frames]);
    }

    let resized = resample_f0_linear(&output_values, target_frames);
    Ok(sanitize_f0(resized, f0_floor, f0_ceil))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session_pool_total() -> usize {
        SESSION_POOL
            .get()
            .map(|(lock, _)| lock.lock().unwrap_or_else(|e| e.into_inner()).total)
            .unwrap_or(0)
    }

    /// 高频UI/快照查询不得创建ORT会话或异步预热线程。
    #[test]
    fn availability_query_does_not_start_model_prewarm() {
        let started = PREWARM_STARTED.load(Ordering::Acquire);
        let session_exists = session_pool_total() > 0;
        for _ in 0..1000 {
            let _ = is_available();
        }
        assert_eq!(PREWARM_STARTED.load(Ordering::Acquire), started);
        assert_eq!(session_pool_total() > 0, session_exists);
    }

    /// 启动时设置下发会在 FCPE 预热构建期间推进 EP 代数。旧的递归重试在
    /// 仍持有会话池锁时再次加锁，导致预热永不返回（audio 永久被诊断静音）
    /// 且后续音高分析全部卡在池锁上。重试必须先释放锁，并让等待者用新
    /// 代数继续。
    #[test]
    fn session_pool_retries_after_generation_change_without_holding_the_lock() {
        use std::sync::atomic::AtomicU64;
        use std::sync::{mpsc, Arc, Barrier};
        use std::time::Duration;

        let pool: Arc<FcpeSessionPool<usize>> = Arc::new((
            Mutex::new(FcpeSessionPoolState {
                idle: Vec::new(),
                total: 0,
            }),
            Condvar::new(),
        ));
        let limit = Arc::new(AtomicUsize::new(1));
        let generation = Arc::new(AtomicU64::new(1));
        let builds = Arc::new(AtomicUsize::new(0));
        let first_started = Arc::new(Barrier::new(2));
        let first_release = Arc::new(Barrier::new(2));
        let (done_tx, done_rx) = mpsc::channel();

        let worker = {
            let pool = Arc::clone(&pool);
            let limit = Arc::clone(&limit);
            let generation = Arc::clone(&generation);
            let builds = Arc::clone(&builds);
            let first_started = Arc::clone(&first_started);
            let first_release = Arc::clone(&first_release);
            move || {
                let current_generation = || generation.load(Ordering::Acquire);
                let got = acquire_pooled_session(&pool, &limit, &current_generation, || {
                    let call = builds.fetch_add(1, Ordering::AcqRel);
                    let built_for = generation.load(Ordering::Acquire);
                    if call == 0 {
                        first_started.wait();
                        first_release.wait();
                    }
                    Ok((call, built_for))
                })
                .expect("a stale build must be retried with the current generation");
                return_session_to_pool(&pool, &limit, got.0, got.1, current_generation());
                let _ = done_tx.send(got);
            }
        };

        let first = std::thread::spawn(worker.clone());
        first_started.wait();
        let second = std::thread::spawn(worker);
        // The first settings push at startup advances the generation while the
        // first FCPE prewarm is still inside its session build.
        generation.store(2, Ordering::Release);
        first_release.wait();

        let mut results = Vec::new();
        for _ in 0..2 {
            results.push(
                done_rx
                    .recv_timeout(Duration::from_secs(2))
                    .expect("a stale-generation retry must not hold the pool lock"),
            );
        }
        first.join().unwrap();
        second.join().unwrap();
        results.sort();
        assert_eq!(results, vec![(1, 2), (1, 2)]);
        assert_eq!(
            builds.load(Ordering::Acquire),
            2,
            "the stale build must be retried exactly once"
        );
        let state = pool.0.lock().unwrap_or_else(|error| error.into_inner());
        assert_eq!(state.total, 1);
        assert_eq!(state.idle.len(), 1);
    }

    /// 融合改造前 `build_mel_from_waveform` 的逐字复制：先把整张功率谱写进
    /// `n_freqs × n_frames` 矩阵，第二遍才逐 (mel 带, 帧) 乘滤波bank。
    ///
    /// 保留它作为行为基准 —— mel 计算的任何改动都必须与此逐位一致，否则
    /// 音高曲线会整体偏移，而这类偏差极难从听感或 UI 上发现。
    fn reference_mel_two_pass(waveform: &[f32], in_sr: u32, n_mels: usize) -> (Vec<f32>, usize) {
        let target_sr = env_fcpe_sr();
        let hop = env_fcpe_hop();
        let n_fft = env_fcpe_n_fft();
        let win_size = env_fcpe_win();
        let fmin = env_fcpe_fmin();
        let fmax = env_fcpe_fmax(target_sr);

        let y = crate::mel_utils::linear_resample_mono(waveform, in_sr, target_sr);
        let pad_left = ((win_size as isize - hop as isize) / 2).max(0) as usize;
        let pad_right = ((win_size as isize - hop as isize + 1) / 2).max(0) as usize;
        let y = crate::mel_utils::reflect_pad(&y, pad_left, pad_right);
        if y.len() < win_size {
            return (vec![(1e-9f32).ln(); n_mels], 1);
        }

        let n_frames = 1 + (y.len().saturating_sub(win_size)) / hop;
        let n_freqs = n_fft / 2 + 1;
        let window = crate::mel_utils::hann_window(win_size);
        let fb = crate::mel_utils::mel_filterbank_slaney(target_sr, n_fft, n_mels, fmin, fmax);

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let mut fft_buf = vec![Complex32::new(0.0, 0.0); n_fft];
        let mut spec = vec![0.0f32; n_freqs * n_frames];

        for frame in 0..n_frames {
            let start = frame * hop;
            for i in 0..win_size {
                fft_buf[i] = Complex32::new(y[start + i] * window[i], 0.0);
            }
            for c in &mut fft_buf[win_size..] {
                *c = Complex32::new(0.0, 0.0);
            }
            fft.process(&mut fft_buf);
            for f in 0..n_freqs {
                let c = fft_buf[f];
                spec[f * n_frames + frame] = (c.re * c.re + c.im * c.im).sqrt();
            }
        }

        let mut mel = vec![0.0f32; n_mels * n_frames];
        for m in 0..n_mels {
            for t in 0..n_frames {
                let mut acc = 0.0f32;
                for f in 0..n_freqs {
                    acc += fb[[m, f]] * spec[f * n_frames + t];
                }
                mel[m * n_frames + t] = (acc.max(1e-9)).ln();
            }
        }
        (mel, n_frames)
    }

    fn test_waveform(sr: u32, secs: f32) -> Vec<f32> {
        let n = (sr as f32 * secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                // 两个非谐波分量 + 慢速幅度调制：既覆盖安静的窄带，也覆盖
                // 会让滤波bank 多带同时非零的富谐波情形。
                (0.6 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * 1310.0 * t).sin())
                    * (0.5 + 0.5 * (2.0 * std::f32::consts::PI * 3.0 * t).sin())
            })
            .collect()
    }

    #[test]
    fn fused_mel_is_bit_identical_to_two_pass() {
        let sr = 44_100u32;
        let waveform = test_waveform(sr, 0.5);
        let n_mels = 128usize;

        let (reference, ref_frames) = reference_mel_two_pass(&waveform, sr, n_mels);
        let (freq_major, fm_frames) =
            build_mel_from_waveform(&waveform, sr, n_mels, false).unwrap();

        assert_eq!(ref_frames, fm_frames);
        assert_eq!(reference.len(), freq_major.len());
        // 融合版对每个 (mel 带, 帧) 仍按 f 升序累加，与两遍版求和顺序一致，
        // 因此这里要求逐位相同，而不是"近似相等"。
        assert_eq!(
            reference, freq_major,
            "fused mel diverged from the two-pass reference"
        );
        assert!(reference.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn time_major_layout_is_the_same_values_transposed() {
        let sr = 44_100u32;
        let waveform = test_waveform(sr, 0.5);
        let n_mels = 128usize;

        let (reference, frames) = reference_mel_two_pass(&waveform, sr, n_mels);
        let (time_major, tm_frames) = build_mel_from_waveform(&waveform, sr, n_mels, true).unwrap();

        assert_eq!(frames, tm_frames);
        assert_eq!(time_major.len(), frames * n_mels);
        for t in 0..frames {
            for m in 0..n_mels {
                assert_eq!(
                    time_major[t * n_mels + m],
                    reference[m * frames + t],
                    "time-major value mismatch at (t={t}, m={m})"
                );
            }
        }
    }

    /// 短于一个 FFT 窗的输入走早退分支，两种布局都必须仍是 `n_mels` 长。
    #[test]
    fn too_short_input_returns_single_frame() {
        let sr = 44_100u32;
        let waveform = vec![0.1f32; 16];
        let (mel, frames) = build_mel_from_waveform(&waveform, sr, 128, true).unwrap();
        assert_eq!(frames, 1);
        assert_eq!(mel.len(), 128);
    }
}
