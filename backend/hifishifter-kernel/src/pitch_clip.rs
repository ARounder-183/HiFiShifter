use crate::byte_budget_cache::ByteBudgetCache;
use crate::state::{Clip, TimelineState};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::Instant;

/// pitch 分析 worker 池的最大并发数。分析瓶颈是共享 FCPE 会话锁，池再大也只是
/// 多占内存工作集；取 4 足以在锁间隙重叠 IO 与 CPU 阶段。
const PITCH_ANALYSIS_WORKER_CAP: usize = 4;

// ── 全局 clip pitch 分析进度状态 ─────────────────────────────────────────────

/// 当前批次的进度状态（供前端轮询）
#[derive(Debug, Clone, Default)]
pub struct ClipPitchBatchProgress {
    /// 当前正在分析的 clip 名称
    pub current_clip_name: Option<String>,
    /// 已完成的 clip 数量
    pub completed_clips: u32,
    /// 本批次需要分析的 clip 总数
    pub total_clips: u32,
    /// 整体进度 0.0~1.0
    pub progress: f32,
}

struct GlobalBatchState {
    /// 本批次总 clip 数
    total_clips: AtomicU32,
    /// 已完成 clip 数
    completed_clips: AtomicU32,
    /// 当前正在分析的 clip 名称
    current_clip_name: Mutex<Option<String>>,
}

impl GlobalBatchState {
    fn new() -> Self {
        Self {
            total_clips: AtomicU32::new(0),
            completed_clips: AtomicU32::new(0),
            current_clip_name: Mutex::new(None),
        }
    }

    fn reset(&self, total: u32) {
        self.total_clips.store(total, AtomicOrdering::Relaxed);
        self.completed_clips.store(0, AtomicOrdering::Relaxed);
        if let Ok(mut g) = self.current_clip_name.lock() {
            *g = None;
        }
    }

    fn set_current(&self, name: Option<String>) {
        if let Ok(mut g) = self.current_clip_name.lock() {
            *g = name;
        }
    }

    fn complete_one(&self) -> u32 {
        self.completed_clips.fetch_add(1, AtomicOrdering::Relaxed) + 1
    }

    fn snapshot(&self) -> ClipPitchBatchProgress {
        let total = self.total_clips.load(AtomicOrdering::Relaxed);
        let completed = self.completed_clips.load(AtomicOrdering::Relaxed);
        let current = self.current_clip_name.lock().ok().and_then(|g| g.clone());
        let progress = if total == 0 {
            0.0
        } else {
            (completed as f32 / total as f32).clamp(0.0, 1.0)
        };
        ClipPitchBatchProgress {
            current_clip_name: current,
            completed_clips: completed,
            total_clips: total,
            progress,
        }
    }
}

static GLOBAL_BATCH_STATE: OnceLock<GlobalBatchState> = OnceLock::new();

fn global_batch_state() -> &'static GlobalBatchState {
    GLOBAL_BATCH_STATE.get_or_init(GlobalBatchState::new)
}

/// 获取当前 clip pitch 批次分析进度（供 `get_pitch_analysis_progress` 命令调用）
pub fn get_clip_pitch_batch_progress() -> Option<ClipPitchBatchProgress> {
    let s = global_batch_state().snapshot();
    if s.total_clips == 0 {
        None
    } else {
        Some(s)
    }
}

#[derive(Debug, Clone)]
struct ClipPitchKey {
    key: String,
    frame_period_ms: f64,
    sample_rate: u32,
}

#[derive(Debug, Clone)]
pub struct CachedClipPitch {
    pub key: String,
    /// 全量源音频的逐帧 MIDI 音高（0 = 无声帧）。
    ///
    /// **可能为空**：FCPE 不可用时仍会缓存电平（见 `level`），此时该字段为空
    /// 向量；消费方应把空向量视同「无音高数据」。
    pub midi: Vec<f32>,
    /// 全量源音频的逐帧电平（f32 linear，1.0 = 数字满量程），与 `midi` 同帧率。
    ///
    /// 与 `midi` 同一次解码 / 重采样产出（零额外 I/O），供 DYN 参数的原声电平
    /// 基线使用。响度分析不依赖声码器可用性，因此 FCPE 缺席时它照样产出。
    pub level: Vec<f32>,
}

/// 单次解码产出的分析结果（音高 + 电平）。
pub struct ClipPitchAnalysis {
    /// 逐帧 MIDI 音高（0 = 无声帧）。FCPE 不可用或推理失败时为空。
    pub midi: Vec<f32>,
    /// 逐帧电平（linear）。与 `midi` 同帧率。
    pub level: Vec<f32>,
}

// ── 结果缓存 ─────────────────────────────────────────────────────────────────
//
// 每个条目是**整个源文件**的音高 + 电平曲线（全量分析策略：key 只含源文件内容
// 签名，trim/rate 变化在组装阶段按需截取）。长素材单条可达数 MB，因此缓存必须
// 同时受"条目数"和"字节数"约束 —— 与仓库里其它 PCM 缓存（`ByteBudgetCache`）
// 保持同一口径。
//
// 【为什么必须是真 LRU】旧实现用 `HashMap` + `keys().take(n)` 驱逐，而
// `HashMap::keys()` 是哈希序 —— 等于随机驱逐。刚算完的大条目可能立刻被逐出，
// 而 key 是确定性哈希，下次调度必然 miss 并重新整份解码 + 推理，形成抖动。
static GLOBAL_CLIP_PITCH_CACHE: OnceLock<Mutex<ClipPitchByteCache>> = OnceLock::new();
static GLOBAL_CLIP_PITCH_INFLIGHT: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
static CLIP_PITCH_CACHE_MAX_ENTRIES: OnceLock<usize> = OnceLock::new();
static CLIP_PITCH_CACHE_BUDGET_BYTES: OnceLock<u64> = OnceLock::new();

const DEFAULT_CLIP_PITCH_CACHE_MAX_ENTRIES: usize = 4096;
/// 缓存字节预算默认取 PCM 预算的 1/16（默认 1 GB → 64 MB）。
///
/// 音高曲线比 PCM 小两个数量级，参照仓库既有比例（formant 取 1/8、合成缓存取
/// 1/2）取一个更保守的值即可 —— 64 MB 足以容纳数十条长素材的曲线。
const CLIP_PITCH_CACHE_BUDGET_DIVISOR: u64 = 16;
/// `HIFISHIFTER_CLIP_PITCH_CACHE_MAX_ENTRIES=0` 语义为"不限条目数"。LruCache 需要
/// 一个有限容量，用这个足够大的值代替 —— 真正的上限由字节预算把关。
const UNBOUNDED_ENTRY_CAPACITY: usize = 1 << 20;

fn clip_pitch_cache_max_entries() -> usize {
    *CLIP_PITCH_CACHE_MAX_ENTRIES.get_or_init(|| {
        match std::env::var("HIFISHIFTER_CLIP_PITCH_CACHE_MAX_ENTRIES")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
        {
            Some(0) => UNBOUNDED_ENTRY_CAPACITY,
            Some(v) => v.max(1),
            None => DEFAULT_CLIP_PITCH_CACHE_MAX_ENTRIES,
        }
    })
}

/// 对外汇报用的条目数上限（`None` = 不限条目数，由字节预算把关）。
pub fn clip_pitch_cache_entry_limit() -> Option<usize> {
    let cap = clip_pitch_cache_max_entries();
    if cap >= UNBOUNDED_ENTRY_CAPACITY {
        None
    } else {
        Some(cap)
    }
}

fn clip_pitch_cache_budget_bytes() -> u64 {
    *CLIP_PITCH_CACHE_BUDGET_BYTES.get_or_init(|| {
        let mb = std::env::var("HIFISHIFTER_PITCH_CACHE_BUDGET_MB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|v| *v > 0);
        match mb {
            Some(mb) => mb.saturating_mul(1024 * 1024),
            None => (crate::byte_budget_cache::env_cache_budget_bytes()
                / CLIP_PITCH_CACHE_BUDGET_DIVISOR)
                .max(1024 * 1024),
        }
    })
}

/// 缓存条目权重：两份 f32 曲线 + key 字符串。
fn cached_pitch_bytes(entry: &CachedClipPitch) -> u64 {
    ((entry.midi.len() + entry.level.len()) as u64)
        .saturating_mul(std::mem::size_of::<f32>() as u64)
        .saturating_add(entry.key.len() as u64)
}

type ClipPitchByteCache = ByteBudgetCache<String, CachedClipPitch>;

pub fn global_cache() -> &'static Mutex<ClipPitchByteCache> {
    GLOBAL_CLIP_PITCH_CACHE.get_or_init(|| {
        Mutex::new(ByteBudgetCache::new(
            clip_pitch_cache_max_entries(),
            clip_pitch_cache_budget_bytes(),
        ))
    })
}

fn global_inflight() -> &'static Mutex<HashSet<String>> {
    GLOBAL_CLIP_PITCH_INFLIGHT.get_or_init(|| Mutex::new(HashSet::new()))
}

// ── 分析代次（generation）：让在途分析线程在工程切换后自行放弃 ──────────────────
//
// 音高分析是"整份源音频解码 + 全量 FCPE 推理"的重活，单条任务在长素材上可达
// 分钟级。分析线程是游离的（无 JoinHandle），无法 join 或 abort，因此用代次令牌
// 做协作式取消：切换工程时递增代次，线程在关键节点（拿到结果后、写缓存前）比对
// 自己出发时的代次，不一致就丢弃结果并退出。
//
// 【为什么必须丢弃而不是照常写入】结果缓存的 key 由源文件内容签名派生，新工程里
// 没有任何 clip 能生成同一个 key —— 照常写入等于往全局缓存塞一条永远不可达、
// 也无人清理的常驻条目，正是"切换工程后内存不降"的直接来源。
//
// 同一模式在 `commands::channel_scan` 里已用于声道扫描（`bump_generation`），此处
// 保持一致。
static PITCH_GENERATION: AtomicU64 = AtomicU64::new(0);

/// 递增分析代次：所有已出发的分析线程在下一个检查点放弃结果。
pub fn bump_pitch_generation() -> u64 {
    PITCH_GENERATION.fetch_add(1, AtomicOrdering::AcqRel) + 1
}

/// 当前分析代次。分析线程出发时记录，检查点比对。
pub fn current_pitch_generation() -> u64 {
    PITCH_GENERATION.load(AtomicOrdering::Acquire)
}

fn release_inflight(key: &str) {
    let mut set = global_inflight().lock().unwrap_or_else(|e| e.into_inner());
    set.remove(key);
}

/// 音高分析相关进程级状态的内存快照（诊断用）。
#[derive(Debug, Clone, Copy, Default)]
pub struct PitchCacheMemoryStats {
    /// 缓存条目数（每个条目 = 一个源文件的全量曲线）。
    pub entries: usize,
    /// 全部条目的估算字节数。
    pub total_bytes: u64,
    /// 最大单条目的字节数。
    pub largest_entry_bytes: u64,
    /// 在途分析任务数。
    pub inflight: usize,
}

/// 估算音高分析缓存的驻留内存。
pub fn pitch_cache_memory_stats() -> PitchCacheMemoryStats {
    let mut stats = PitchCacheMemoryStats::default();
    if let Ok(cache) = global_cache().lock() {
        stats.entries = cache.len();
        stats.total_bytes = cache.total_bytes();
        for (_, entry) in cache.iter() {
            stats.largest_entry_bytes = stats.largest_entry_bytes.max(cached_pitch_bytes(entry));
        }
    }
    if let Ok(set) = global_inflight().lock() {
        stats.inflight = set.len();
    }
    stats
}

/// 清空音高分析的全部进程级状态，返回递增后的分析代次。
///
/// 【调用时机】新建/打开工程时必须调用 —— 缓存条目只按源文件内容签名索引，
/// 跨工程没有语义，留着只会白占内存。用户手动"清空音高缓存"也走这里。
///
/// 顺序有讲究：**先递增代次**，让在途线程在其后的检查点放弃；否则它们会在我们
/// 清空之后又把旧工程的结果写回来（清空与写入的竞态）。
pub fn clear_pitch_analysis_state() -> u64 {
    let generation = bump_pitch_generation();

    if let Ok(mut cache) = global_cache().lock() {
        cache.clear();
    }
    if let Ok(mut set) = global_inflight().lock() {
        set.clear();
        set.shrink_to_fit();
    }
    if let Ok(mut set) = global_unproducible().lock() {
        set.clear();
        set.shrink_to_fit();
    }
    if let Ok(mut sig) = global_file_sig_cache().lock() {
        sig.clear();
        sig.shrink_to_fit();
    }
    global_batch_state().reset(0);

    generation
}

fn hz_to_midi(hz: f64) -> f32 {
    if !(hz.is_finite() && hz > 1e-6) {
        return 0.0;
    }
    let midi = 69.0 + 12.0 * (hz / 440.0).log2();
    if midi.is_finite() {
        midi as f32
    } else {
        0.0
    }
}

/// 逐帧原声电平分析（DYN 的 `dyn_orig` 来源）。
///
/// 口径：`HOP = 5 ms`（与参数线 `frame_period_ms` 对齐）、`窗口 = 20 ms`、
/// **峰值**（窗内 `max|x|`），1.0 = 数字满量程 = **0 dBFS**。
/// 窗口以帧中心为基准、向两侧各半窗展开并在片段端点处收缩，因此
/// 输出帧数 = `ceil(frames * 1000 / (sample_rate * fp_ms))`。
///
/// ## 为什么是峰值而不是 RMS
///
/// DYN 面板的波形画的是**峰值包络**（波形 mipmap 的 min/max 列）。基线只有与
/// 它同口径，"虚线 = 原声"才真的贴着未编辑的波形走，用户画一笔目标电平也才
/// 看得见波形立刻跟到那个高度 —— 这是该参数最核心的反馈回路。RMS 口径下
/// 波形会系统性地比曲线高出一个波峰因数（稳态正弦即 3 dB），虚线与波形、
/// 曲线与波形都永远差着一截。
///
/// 增益是比值（`目标 / 原声`），因此口径只决定"1.0 是多响"，不影响的增益
/// 正确性；取峰值即把锚点定成 DAW 峰值电平表的 0 dBFS。
///
/// ## 时间栅格必须由实数除法定义（不能先取整 hop）
///
/// 帧 `h` 的中心固定在 `h × (fp/1000) × sr` 秒处。当该值不是整数样本时
/// （44.1 kHz + 5 ms 帧 → 220.5 样本/帧），**绝不能**先把 hop 取整再累加：
/// `round(220.5) = 221` 会让每帧多走 0.5 样本，累积成 2.27 ms/s 的漂移 ——
/// 30 s 处已达 68 ms（≈ "检测值比真实值左偏 0.07 s"），且随时间线性增长，
/// 与真实音频逐帧错位。取整只发生在换算**该帧的窗口边界**这一步。
pub fn compute_frame_levels(mono: &[f32], sample_rate: u32, frame_period_ms: f64) -> Vec<f32> {
    const WINDOW_MS: f64 = 20.0;
    let fp = frame_period_ms.max(0.1);
    let sr = sample_rate.max(1) as f64;
    if mono.is_empty() {
        return Vec::new();
    }
    // 实数 hop（样本/帧）：时间栅格的唯一真源，不取整。
    let hop_samples_f = (fp / 1000.0) * sr;
    let window_samples = (((WINDOW_MS / 1000.0) * sr).round() as usize).max(1);
    // 帧数 = ceil(样本数 / 实数 hop)：同样不能先把 hop 取整（否则 40 s 素材会
    // 多算 19 帧）。减一个相对 epsilon 抵消浮点余量，避免整倍数时多出一帧。
    let total_hops = (((mono.len() as f64) / hop_samples_f) - 1e-9)
        .ceil()
        .max(1.0) as usize;

    // 窗内 max|x|：单调队列一次线性扫描（窗口随帧单调右移），
    // 避免每帧重扫 20 ms 窗（44.1 kHz 下 882 样本 × 上万帧）。
    //
    // 队列直接存 `(索引, |x|)` 而不是索引 + 一份全长的 `|x|` 副本：后者在 1 小时
    // 素材上是 635 MB 的 f64 数组，只为做一次滑窗最大值 —— 而这里每个元素只会被
    // 入队/出队一次，值本身随元素一起进出即可，不需要回查数组。
    let mut out = Vec::with_capacity(total_hops);
    let mut deque: std::collections::VecDeque<(usize, f64)> = std::collections::VecDeque::new();
    let mut next_push: usize = 0;

    for hop in 0..total_hops {
        // 帧中心 = hop × 实数 hop 长度：无累积取整误差（见函数头说明）。
        let center = hop as f64 * hop_samples_f + hop_samples_f * 0.5;
        let start = (center - window_samples as f64 * 0.5).max(0.0) as usize;
        let end = ((center + window_samples as f64 * 0.5) as usize).min(mono.len());
        if end <= start {
            out.push(0.0);
            continue;
        }
        // 推进队列右端到 end（保持递减）。
        while next_push < end {
            let a = (mono[next_push] as f64).abs();
            let v = if a.is_finite() { a } else { 0.0 };
            while let Some(&(_, back_v)) = deque.back() {
                if back_v <= v {
                    deque.pop_back();
                } else {
                    break;
                }
            }
            deque.push_back((next_push, v));
            next_push += 1;
        }
        // 弹出已滑出窗口左端的索引。
        while let Some(&(front, _)) = deque.front() {
            if front < start {
                deque.pop_front();
            } else {
                break;
            }
        }
        let peak = deque.front().map(|&(_, v)| v).unwrap_or(0.0);
        out.push(if peak.is_finite() { peak as f32 } else { 0.0 });
    }
    out
}

/// 把 f0 曲线对齐到电平曲线所在的帧网格（**以电平为准**）。
///
/// 【为什么以电平为准】电平的帧数由**真实样本数**定义
/// （`ceil(样本数 / 实数 hop)`，见 [`compute_frame_levels`]）；f0 的帧数是音高检测器
/// 自己的约定（实测 FCPE 比电平少一帧）。两条曲线写进同一个 `CachedClipPitch`，
/// 而下游（`trim_and_resample_*` / 组装 / 导出）一律假定它们逐帧对齐 —— 差一帧的表现
/// 是同一片段上两条曲线整体错位一格，且没有任何报错。
///
/// 返回 `Some((原长, 对齐后长度))` 表示真的动过；`None` = 本来就对齐（或没有 f0）。
pub fn align_to_level_grid(midi: &mut Vec<f32>, level_frames: usize) -> Option<(usize, usize)> {
    if midi.is_empty() || midi.len() == level_frames {
        return None;
    }
    let before = midi.len();
    if before < level_frames {
        // 补 0 = "这一帧没有 F0"（与检测器自己表达无声的方式一致）。
        midi.resize(level_frames, 0.0);
    } else {
        midi.truncate(level_frames);
    }
    Some((before, level_frames))
}

fn quantize_u32(x: f64, scale: f64) -> u32 {
    if !x.is_finite() {
        return 0;
    }
    let v = (x * scale).round();
    if v <= 0.0 {
        0
    } else if v > (u32::MAX as f64) {
        u32::MAX
    } else {
        v as u32
    }
}

// ── file_sig 缓存（TTL 10 秒，避免每次 UpdateTimeline 都做文件系统 I/O）────────

struct FileSigEntry {
    sig: (u64, u64),
    fetched_at: Instant,
}

static GLOBAL_FILE_SIG_CACHE: OnceLock<Mutex<HashMap<PathBuf, FileSigEntry>>> = OnceLock::new();

fn global_file_sig_cache() -> &'static Mutex<HashMap<PathBuf, FileSigEntry>> {
    GLOBAL_FILE_SIG_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 获取文件签名 (len_bytes, modified_ms)，结果缓存 10 秒，避免频繁文件系统 I/O。
fn file_sig(path: &Path) -> (u64, u64) {
    const TTL_SECS: u64 = 10;
    let path_buf = path.to_path_buf();

    // 先查缓存
    {
        let cache = global_file_sig_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = cache.get(&path_buf) {
            if entry.fetched_at.elapsed().as_secs() < TTL_SECS {
                return entry.sig;
            }
        }
    }

    // 缓存未命中或已过期，做真实 I/O
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(_) => {
            // 文件不存在，缓存 (0,0) 并返回
            let mut cache = global_file_sig_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache.insert(
                path_buf,
                FileSigEntry {
                    sig: (0, 0),
                    fetched_at: Instant::now(),
                },
            );
            return (0, 0);
        }
    };
    let len = meta.len();
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let sig = (len, mtime_ms);

    let mut cache = global_file_sig_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    cache.insert(
        path_buf,
        FileSigEntry {
            sig,
            fetched_at: Instant::now(),
        },
    );
    sig
}

/// 检查文件是否存在，复用 file_sig 缓存（len > 0 表示文件存在）。
fn file_exists_cached(path: &Path) -> bool {
    let (len, _) = file_sig(path);
    len > 0
}

/// 这条 clip 的媒体引用是不是一个**真的能读的文件**。
///
/// 【为什么要问这个】原线（`pitch_orig`）只能从**分析侧**组装出来，而分析侧读的是
/// 物化出来的真实文件。渲染视图里的 `source_path` 是宿主的**源句柄**
/// （ARA 的 `AudioSource.persistentID`），它不是一个路径 —— 拿它去组装原线只会得到
/// 一列 0，而"一列 0 但标记为就绪"的基线会被渲染门禁当成"已经有原线了"，于是
/// 第一轮渲染就带着空参考进声码器（用户听到的是"参数线画好了，声音没变"）。
/// 判据与调度侧同一份实现（同一个 10 秒 TTL 缓存），不额外 stat。
pub fn source_path_is_readable(path: &str) -> bool {
    !path.is_empty() && file_exists_cached(Path::new(path))
}

fn resample_curve_linear(values: &[f32], out_len: usize) -> Vec<f32> {
    if out_len == 0 {
        return vec![];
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
    let mut out = vec![0.0f32; out_len];
    for (of, out_v) in out.iter_mut().enumerate() {
        let t_in = (of as f64) * scale;
        let i0 = t_in.floor() as usize;
        let i1 = (i0 + 1).min(in_len - 1);
        let frac = (t_in - (i0 as f64)) as f32;
        let a = values[i0];
        let b = values[i1];
        *out_v = a + (b - a) * frac;
    }
    out
}

/// 本 clip 的**内容键**：全仓唯一的键构造点。
///
/// 【为什么签名里没有 timeline / 根轨 / clip 的媒体字段】见 [`ClipContentIdentity`]：
/// 键只能从**一份身份**算出来。此前的签名要求调用方把 clip 递进来，于是每个调用点
/// 都各自从 clip 上现读 `source_path` / `content_id` / `source_file_fingerprint` ——
/// 而这三个字段是**视图相关**的（渲染视图里 `source_path` 是 ARA 源的 persistentID，
/// 编辑器/分析视图里却是物化分析副本的文件路径），同一个内容因此算出两个键，
/// 而缓存只有一个槽位：分析写进键 A，渲染拿键 B 去读 —— **写成功、读不到**。
///
/// 【为什么还看 `length_sec`】它不是键的一部分，而是"这条 clip 有没有可分析的内容"
/// 的判据：0 长度的 clip 没有任何帧要分析，提前返回 `None` 让调度侧直接跳过。
fn clip_pitch_key(clip: &Clip, frame_period_ms: f64) -> Option<ClipPitchKey> {
    let identity = clip.resolved_content_identity()?;
    let clip_timeline_len_sec = clip.length_sec.max(0.0);
    if !(clip_timeline_len_sec.is_finite() && clip_timeline_len_sec > 0.0) {
        return None;
    }
    Some(content_pitch_key(&identity, frame_period_ms))
}

/// 内容代次的**唯一权威**：令牌 → 代次。
///
/// 【为什么代次住在这里，而不是住在 `ClipContentIdentity` 里】代次回答的是
/// "这份**内容**变没变"，不是"这条 **clip** 记得什么"。把它放进值对象，就必须由
/// 每一个视图各自把它抄一遍 —— 而视图之间本来就会分叉（编辑器视图的 `source_path`
/// 是物化副本，渲染视图是 ARA 的 persistentID），这正是本轮要消灭的那类缺陷。
/// 放在进程级注册表里，发布方写一次、所有视图读同一份，键因此在结构上只有一种。
///
/// 生命周期：进程级。发布方（ARA 模型 / Capture）在"内容换代"那一刻写它。
static CONTENT_GENERATIONS: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();

fn content_generations() -> &'static Mutex<HashMap<String, u64>> {
    CONTENT_GENERATIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 发布方宣告"这个内容令牌换代了"。**只允许发布方调用。**
pub fn note_content_generation(token: &str, generation: u64) {
    let mut table = content_generations()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // 【有界】令牌是内容身份，长会话里可能见到很多份（每次换素材一个）。上限取
    // 4096：超过就整表清空 —— 代价是"每个源各重分析一次"，而收益是这张表永远
    // 不会变成第二个内存泄漏点。
    if table.len() >= 4096 && !table.contains_key(token) {
        table.clear();
    }
    table.insert(token.to_owned(), generation);
}

/// 某个内容令牌当前的代次（0 = 从未宣告过换代）。
pub fn content_generation(token: &str) -> u64 {
    content_generations()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(token)
        .copied()
        .unwrap_or(0)
}

/// 身份 → 键。**唯一**的键构造点：想改键的组成，只能改这里。
///
/// 【为什么键是可读字符串而不是哈希】两个理由，都在真机上咬过人：
///   1. **内容换代要能按内容作废**。发布方说"这个源的内容变了"，而缓存是按键存的 ——
///      哈希过的键没法反查，只能整表清空（代价是全部重分析）。可读键让"按内容令牌
///      前缀逐出"变成一次线性扫描，代价与**真正变了的那一份**成正比。
///   2. **排障要能一眼看出来**。现场最贵的一行日志是"两个键不一样"，而两个 64 位十六
///      进制串既不回答"哪里不一样"，也不回答"哪个视图算的"。可读键把令牌与代次原样
///      写在键里，一次字符串比较就能定位。
const CONTENT_KEY_NAMESPACE: &str = "clip_pitch_v6";

fn content_pitch_key(
    identity: &crate::state::ClipContentIdentity,
    frame_period_ms: f64,
) -> ClipPitchKey {
    let fp = frame_period_ms.max(0.1);
    let token = identity.token();
    ClipPitchKey {
        key: format!(
            "{CONTENT_KEY_NAMESPACE}|{token}|{:016x}|{}",
            content_generation(token),
            quantize_u32(fp, 1000.0)
        ),
        frame_period_ms: fp,
        sample_rate: 44100,
    }
}

/// 一条 clip 的**参考音高曲线**（推给前端画参考线的那一份）。
///
/// 【为什么它住在内核】App 与插件都要发同一条曲线，而"按 clip 窗口截取 + 重采样"
/// 的数学只有一份（`trim_and_resample_midi`）。此前两份实现分别在 App 的引擎与
/// 插件里，插件那份干脆没有 —— 于是插件里根本没有 `clip_pitch_data` 事件，
/// 参考线只能靠前端补取，移动一次就永久消失。
///
/// `source_window_sec` 是**这份曲线描述的是哪一段源**。前端据此判断"这条曲线还
/// 属不属于这条 clip 的当前窗口"：移动 clip 不换窗口（曲线仍然有效，只是画在别处），
/// 而裁剪 / 拉伸换窗口（曲线必须重取）。少了它，前端只能比较 `curveStartSec`，
/// 而那是**工程位置** —— 一移动就判成失效，正是用户报的"移动后参考线消失"。
#[derive(Debug, Clone)]
pub struct ClipPitchCurve {
    pub clip_id: String,
    pub curve_start_sec: f64,
    pub source_window_sec: [f64; 2],
    pub midi_curve: Vec<f32>,
    pub frame_period_ms: f64,
}

/// 这个 clip 的 `clip_pitch_data` 是否必须重发。
///
/// 【为什么判据是"可见窗口"而不是"源文件"】曲线按
/// `[start_sec, start_sec + length_sec)` 截取 + resample 后推送；窗口任何一项变了，
/// 旧曲线就不再对应这个 clip。
///
/// 旧实现把这件事拆成三处内联判据，漏了两类：
/// - **新建**（分割出的右半）：`old` 为 `None` 时一律跳过，而内容缓存命中又不会走
///   `ClipPitchReady` 回调 —— 它永远拿不到曲线；
/// - **只改 `length_sec`**（Loop 分割）：四个比较项里没有它 —— 左半保留着分割前那条
///   **比 clip 更长**的曲线。
///
/// 【为什么用位相等而不是容差】这里回答的是"用户有没有动它"，不是"数值是否可视为
/// 相同"：落库的值是精确的，中间帧的乐观值不经过这条路。
pub fn clip_pitch_data_needs_emit(old: Option<&Clip>, new: &Clip) -> bool {
    old.is_none_or(|old| clip_pitch_emit_key(old) != clip_pitch_emit_key(new))
}

/// 决定"这条 clip 的曲线要不要重发"的那一小组事实的指纹。
///
/// 【为什么是哈希而不是逐字段比较】比较清单只有一份（就在下面），而消费方需要的
/// 是"和上一次推送时相比变了吗" —— 它必须把上一次的状态留在手边。留整条 `Clip`
/// 意味着每条 clip 的波形预览与 MIDI 内容都被复制一份常驻内存（52 条 clip 就是
/// 几十 MB）；留一个 u64 什么都不占。
pub fn clip_pitch_emit_key(clip: &Clip) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"clip_pitch_emit_v1");
    for value in [
        clip.start_sec,
        clip.length_sec,
        clip.source_start_sec,
        clip.source_end_sec,
    ] {
        hasher.update(&value.to_bits().to_le_bytes());
    }
    hasher.update(&(clip.playback_rate as f64).to_bits().to_le_bytes());
    hasher.update(&[
        u8::from(clip.reversed),
        u8::from(clip.loop_enabled),
        u8::from(clip.muted),
        u8::from(clip.midi_fill_gaps),
    ]);
    hasher.update(clip.source_path.as_deref().unwrap_or("").as_bytes());
    hasher.update(&clip.source_file_mtime.unwrap_or(0).to_le_bytes());
    hasher.update(clip.active_take_id.as_deref().unwrap_or("").as_bytes());
    // 音高参考音符与 MIDI Take：只有存在时才付序列化的代价（音频 clip 恒为 None）。
    if let Some(notes) = clip.midi_note_data.as_ref() {
        hasher.update(&(notes.len() as u64).to_le_bytes());
        for note in notes {
            hasher.update(&note.start_sec.to_bits().to_le_bytes());
            hasher.update(&note.end_sec.to_bits().to_le_bytes());
            hasher.update(&note.note.to_le_bytes());
            hasher.update(&[note.velocity, note.channel]);
        }
    }
    if let Some(take) = clip.midi_take.as_ref() {
        // `MidiTakeData` 没有实现 Hash（它带 Vec 与嵌套结构）；用它的稳定 JSON 形态。
        // 这条分支只在 MIDI Take 上走到，音频 clip 一次序列化都不做。
        if let Ok(text) = serde_json::to_string(take) {
            hasher.update(text.as_bytes());
        }
    }
    // 取前 8 字节当指纹：碰撞概率与"用户恰好在同一帧上改了同一个值"同量级。
    let digest = hasher.finalize();
    u64::from_le_bytes(digest.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// 计算曲线第 0 帧对应的 timeline 绝对时间（秒）。
///
/// 无论 playback_rate 是多少，emit 的都是「已按 clip 窗口截取 / 重采样」的曲线，
/// 第 0 帧一律对应 clip 在时间线上的起点，因此这里恒为 `start_sec`。
///
/// 【与帧网格的关系】这个秒值是**未量化**的浮点起点；前端落笔时必须把它换算成
/// 工程帧 `round(start_sec·1000/fp)`（与 `pv.orig`、参数块投影同一把尺子），
/// 否则每条 Clip 会各偏一个亚帧相位（≤2.5 ms），放大后与原始音高线错开数像素。
fn curve_start_sec(clip: &crate::state::Clip) -> f64 {
    // 统一截取后传送：curve 起点 = clip 在时间线上的起始位置
    clip.start_sec.max(0.0)
}

/// 统一的 clip pitch data 推送辅助函数。
/// 从全量缓存中读取 MIDI 曲线，根据 playback_rate 决定是否做 source range 截取 + resample。
/// - rate==1：全量传送，curveStartSec = start_sec - source_start_sec，前端 ctx.clip() 裁剪
/// - rate!=1：source range 截取 → resample 到 clip timeline 长度，curveStartSec = start_sec
pub fn build_clip_pitch_curve(
    timeline: &crate::state::TimelineState,
    clip: &Clip,
    frame_period_ms: f64,
) -> Option<ClipPitchCurve> {
    let tl = timeline;
    let root = tl.resolve_root_track_id(&clip.track_id).unwrap_or_default();

    /*
     * 【为什么打**校验后**的窗口】旧实现打的是原始存储字段，于是日志里
     * `src_start=99.211 src_end=99.211` 看起来像一组普通读数，而不像"窗口塌了"。
     * 打消费窗口 + 跨度 + 一个显式的 `ok` 标志，现场一眼就能分辨：
     * 正放的消费窗口由"起点 + 长度 × 速率"派生，因此 `span` 恒等于
     * `len × pr`；不相等就说明这个 clip 的几何本身有问题。
     */
    let (window_start_sec, window_end_sec) = crate::state::clip_playback_window_sec(clip);
    let window_span_sec = window_end_sec - window_start_sec;
    // 【trace 档】逐 clip 的窗口读数：一条 clip 一行，52 条 clip 的工程每轮 52 行。
    // 它回答的是"这条 clip 的窗口对不对"，只在排查单条 clip 时需要。
    log::trace!(
        "[pitch:emit] clip_id={} start={:.3}s len={:.3}s window=[{:.3},{:.3}) span={:.3} ok={} pr={:.3} loop={} root={}",
        clip.id,
        clip.start_sec,
        clip.length_sec,
        window_start_sec,
        window_end_sec,
        window_span_sec,
        window_span_sec.abs() > 1e-9,
        clip.playback_rate,
        clip.loop_enabled,
        root,
    );

    // ── 音高参考路径：普通 MIDI Take 不得覆盖原声 ──
    if let Some(notes) = clip.pitch_source_notes() {
        let fp = frame_period_ms.max(0.1);
        let clip_len_sec = clip.length_sec.max(0.0);
        let target_frames = ((clip_len_sec * 1000.0) / fp).round().max(1.0) as usize;
        let mut midi_curve = vec![0.0f32; target_frames];

        let pr = clip.playback_rate as f64;
        let pr_valid = if pr.is_finite() && pr > 0.0 { pr } else { 1.0 };
        // 消费窗口（非 Loop 倒放锚定 se：win=[se−len·r, se]，可为负/超界，
        // 域外为静音；正放/Loop 保持原字段）。音符可见性与镜像全部以该窗口
        // 为基准 —— 否则延伸过的倒放 Clip 曲线整体错位。
        let src_end = if clip.source_end_sec > 0.0 {
            clip.source_end_sec
        } else {
            // 估算源范围终点：用最后一个音符的结束时间
            notes
                .iter()
                .map(|n| n.end_sec)
                .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap_or(clip_len_sec)
                .max(clip_len_sec)
        };
        let src_start = if !clip.loop_enabled && clip.reversed {
            src_end - clip_len_sec * pr_valid
        } else {
            clip.source_start_sec
        };
        let src_total_len = src_end - src_start;

        let clip_visible_frames = target_frames;

        for note in &notes {
            // Loop（循环源）：按媒体时长 D 的锚点回绕放置音符（与音频渲染的
            // floor_mod 映射逐帧一致；纯 MIDI clip 无媒体 → 周期退化为窗口
            // 跨度）。不能用窗口比较做可见性过滤 —— split 产生的"环绕窗口"
            // （start > end）会把所有音符误判为越界而全部丢弃。
            if let Some(placement) =
                crate::state::place_note_occurrence_in_loop(clip, note.start_sec, note.end_sec, fp)
            {
                let note_value = note.note;
                for (write_start, write_end) in placement.write_ranges(clip_visible_frames) {
                    for frame in write_start..write_end {
                        let current = midi_curve[frame];
                        if note_value > current || current <= 0.0 {
                            midi_curve[frame] = note_value;
                        }
                    }
                }
                continue;
            }

            if note.end_sec <= src_start || note.start_sec >= src_end {
                continue;
            }
            let rel_start = (note.start_sec - src_start).max(0.0);
            let rel_end = (note.end_sec - src_start).min(src_total_len);
            if rel_end <= rel_start {
                continue;
            }
            // 倒放时镜像音符位置
            let (eff_start, eff_end) = if clip.reversed {
                (
                    (src_total_len - rel_end).max(0.0),
                    (src_total_len - rel_start).min(src_total_len),
                )
            } else {
                (rel_start, rel_end)
            };
            if eff_end <= eff_start {
                continue;
            }
            let note_start_frame = ((eff_start / pr_valid * 1000.0) / fp).round() as usize;
            let note_end_frame = ((eff_end / pr_valid * 1000.0) / fp).round() as usize;
            let note_value = note.note;
            // 非 Loop：单次写入（Loop 已在上方 placement 分支处理）。
            {
                let write_end = note_end_frame.min(target_frames);
                if note_start_frame < write_end {
                    for frame in note_start_frame..write_end {
                        let current = midi_curve[frame];
                        if note_value > current || current <= 0.0 {
                            midi_curve[frame] = note_value;
                        }
                    }
                }
            }
        }

        // 填补音符之间的空隙
        if clip.midi_fill_gaps && target_frames > 0 {
            let first = midi_curve.iter().position(|&v| v > 0.0);
            let last = midi_curve.iter().rposition(|&v| v > 0.0);
            if let (Some(f), Some(l)) = (first, last) {
                if f < l {
                    let mut last_pitch: f32 = 0.0;
                    for i in f..=l {
                        let current = midi_curve[i];
                        if current > 0.0 {
                            last_pitch = current;
                        } else if last_pitch > 0.0 {
                            midi_curve[i] = last_pitch;
                        }
                    }
                }
            }
        }

        let curve_start_sec = curve_start_sec(clip);
        log::trace!(
            "[pitch:emit] clip_id={} (MIDI) → curve_start={:.3}s curve_len={} fp={:.1}ms total_dur={:.3}s",
            clip.id,
            curve_start_sec,
            midi_curve.len(),
            frame_period_ms,
            midi_curve.len() as f64 * frame_period_ms / 1000.0,
        );
        return Some(ClipPitchCurve {
            clip_id: clip.id.clone(),
            curve_start_sec,
            source_window_sec: [window_start_sec, window_end_sec],
            midi_curve,
            frame_period_ms,
        });
    }

    // ── 音频 clip 路径：从 FCPE 缓存获取音高曲线 ──
    let Some(cached_midi) = get_clip_pitch_midi_global(clip, frame_period_ms) else {
        // 未命中是"分析还没跑完"的正常现象，计数交给调用方的每轮汇总。
        log::trace!("[pitch:emit] clip_id={} → cache miss, skipping", clip.id);
        return None;
    };

    log::trace!(
        "[pitch:emit] clip_id={} cached_midi_len={}",
        clip.id,
        cached_midi.len(),
    );

    // 统一截取 + resample（rate==1 时 resample 实际为无损复制）
    let pr = clip.playback_rate as f64;
    let pr = if pr.is_finite() && pr > 0.0 { pr } else { 1.0 };
    // 非 Loop 倒放：传入真实消费窗口 [se−len·r, se]。
    let (trim_src_start, trim_src_end) = crate::state::clip_pitch_trim_window_sec(clip);
    let mut midi_curve = crate::pitch_clip::trim_and_resample_midi(
        &cached_midi,
        frame_period_ms,
        trim_src_start,
        trim_src_end,
        pr,
        clip.length_sec.max(0.0),
        clip.loop_enabled,
        crate::state::clip_source_media_duration_sec(clip),
        clip.reversed && clip.loop_enabled,
    );
    // 非 Loop 倒放：trim_and_resample_midi 按升序窗口映射（文档契约
    // "调用方在输出后整体翻转"）。前端按时间线顺序直接绘制本曲线，
    // 必须在此翻转 —— 否则倒放 Clip 的音高曲线相对音频整体镜像
    // （与 midi_export / assemble_pitch_orig 的处理保持一致）。
    if clip.reversed && !clip.loop_enabled {
        midi_curve.reverse();
    }
    let curve_start_sec = curve_start_sec(clip);

    log::trace!(
        "[pitch:emit] clip_id={} → curve_start={:.3}s curve_len={} fp={:.1}ms total_dur={:.3}s",
        clip.id,
        curve_start_sec,
        midi_curve.len(),
        frame_period_ms,
        midi_curve.len() as f64 * frame_period_ms / 1000.0,
    );

    Some(ClipPitchCurve {
        clip_id: clip.id.clone(),
        curve_start_sec,
        source_window_sec: [window_start_sec, window_end_sec],
        midi_curve,
        frame_period_ms,
    })
}

/// 让某个**内容令牌**的全部缓存条目作废（发布方宣告"这份内容换代了"时调用）。
///
/// inflight 与负记忆一起清 —— 留着它们会让"刚刚变过内容"的那一份既不被重算，
/// 也被判成"产不出来"。
pub fn invalidate_content_token(token: &str) {
    let prefix = format!("{CONTENT_KEY_NAMESPACE}|{token}|");
    {
        let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        cache.invalidate_where(|key| key.starts_with(&prefix));
    }
    {
        let mut set = global_inflight().lock().unwrap_or_else(|e| e.into_inner());
        set.retain(|key| !key.starts_with(&prefix));
    }
    {
        let mut set = global_unproducible()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        set.retain(|key| !key.starts_with(&prefix));
    }
}

/// 查询 clip 的**逐帧电平**缓存（DYN 的原声基线）。
///
/// 只克隆 `level`：调用方（`dyn_analysis`）不需要音高。旧实现把整个条目
/// （音高 + 电平两份全长曲线）克隆出去，长素材上每次组装都要白白多拷一份
/// 数 MB 的曲线。也**不**在未命中时同步计算 —— 调用方应提前通过
/// `schedule_clip_pitch_jobs` 触发异步预计算。
pub fn get_clip_level_global(clip: &Clip, frame_period_ms: f64) -> Option<Vec<f32>> {
    let ck = clip_pitch_key(clip, frame_period_ms)?;
    let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    // 以内容哈希为 key 查找 —— 相同源文件的多个 clip 共享同一缓存条目。
    cache
        .get(&ck.key)
        .filter(|cached| !cached.level.is_empty())
        .map(|cached| cached.level.clone())
}

/// 分析音频的逐帧电平与 MIDI 音高（仅在缓存未命中时同步计算）。
///
/// 供音节分析这类**用户显式触发**的一次性任务使用；常规渲染路径仍应通过
/// `schedule_clip_pitch_jobs` 异步预热，避免把解码塞进 UI 热路径。
pub fn analyze_clip_for_syllables(
    clip: &Clip,
    frame_period_ms: f64,
) -> Option<(Vec<f32>, Vec<f32>)> {
    if let (Some(level), Some(pitch)) = (
        get_clip_level_global(clip, frame_period_ms),
        get_clip_pitch_midi_global(clip, frame_period_ms),
    ) {
        return Some((level, pitch));
    }
    let analysis = analyze_clip_pitch_and_level(clip, frame_period_ms)?;
    if analysis.level.is_empty() {
        return None;
    }
    Some((analysis.level, analysis.midi))
}

/// 音节分析专用的逐帧电平/音高提取。
///
/// 与 [`analyze_clip_for_syllables`] 的区别只有一条：**不把结果写入全局
/// 渲染缓存**。音频分析始终在慢车道 worker 上跑，而全局缓存是渲染线程也在
/// 读写的共享资源；让一次显式分析把整份长素材塞进渲染缓存，既会挤掉真正
/// 需要的条目，也会让“分析失败”留下半份看似可用的缓存。
pub fn analyze_clip_for_syllables_isolated(
    clip: &Clip,
    frame_period_ms: f64,
    cancelled: &dyn Fn() -> bool,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let analysis = analyze_clip_pitch_and_level_cancellable(clip, frame_period_ms, cancelled)?;
    if analysis.level.is_empty() {
        return None;
    }
    Some((analysis.level, analysis.midi))
}

/// 查询 clip 的音高（MIDI）缓存。缓存命中但音高缺失（FCPE 不可用时仍会缓存电平）
/// 时返回 `None`。
///
/// 只克隆 `midi`，理由同 [`get_clip_level_global`]。
pub fn get_clip_pitch_midi_global(clip: &Clip, frame_period_ms: f64) -> Option<Vec<f32>> {
    let ck = clip_pitch_key(clip, frame_period_ms)?;
    let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache
        .get(&ck.key)
        .filter(|cached| !cached.midi.is_empty())
        .map(|cached| cached.midi.clone())
}

/// 这条 clip 当前的内容缓存键。
///
/// 【为什么要有这个读法】两个地方需要它，而且都必须与缓存**同一把尺子**：
/// 分析完成的写入点（`store_clip_pitch_cache`）与现场诊断（"两个视图算出的键到底
/// 差在哪"）。让它们各自重算一遍，就等于把键的组成写成三份。
/// 这个键现在在缓存里吗？（诊断读数用：`[pitch:f0-key]` 的 `cached=`）
pub fn clip_pitch_cache_contains(key: &str) -> bool {
    global_cache()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .contains_key(&key.to_owned())
}

pub fn clip_pitch_cache_key(clip: &Clip, frame_period_ms: f64) -> Option<String> {
    clip_pitch_key(clip, frame_period_ms).map(|key| key.key)
}

/// 将计算结果写入全局缓存（供异步 worker 调用）。
/// 以内容哈希（`cached.key`）为 key，相同源文件的多个 clip 共享同一条目。
pub fn store_clip_pitch_cache(cached: CachedClipPitch) {
    let content_key = cached.key.clone();
    let weight = cached_pitch_bytes(&cached);
    let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    // 逐出由 `ByteBudgetCache` 按真 LRU + 字节预算处理（见缓存定义的注释）。
    cache.insert(content_key.clone(), cached, weight);
    drop(cache);
    // 【为什么要撤销负记忆】同一份内容这次产出了数据（例如上一次是临时读不到文件），
    // 那么"它产不出原线"这条结论已经不成立 —— 留着会让渲染门禁继续放行降级渲染，
    // 用户就听不到本来已经能算出来的处理结果。
    global_unproducible()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&content_key);
}

/// 遍历 timeline 中所有可见 clip，对缓存未命中的 clip 异步提交分析任务
/// （音高 + 逐帧电平，同一次解码产出）。
/// 任务完成后通过 `engine_tx` 发送 `EngineCommand::ClipPitchReady`，触发 snapshot rebuild。
///
/// 利用 `GLOBAL_CLIP_PITCH_INFLIGHT` 去重，同一 clip 不会重复提交。
///
/// 入选条件（任一满足）：
/// - 所在根轨道开启了 Compose（音高曲线需要它）；
/// - 所在根轨道**正在使用动态（DYN）**，即 dyn 曲线上存在真实目标值 ——
///   动态是混音级参数，未开 Compose 也要生效，因此它的原声基线必须照常分析。
///
/// `stretch_cache`：若 clip 已有拉伸后 PCM，优先使用它作为音高检测输入。
pub fn schedule_clip_pitch_jobs(
    tl: &TimelineState,
    engine_tx: &mpsc::Sender<crate::engine_command::EngineCommand>,
    _out_rate: u32,
) {
    // 独立app保持原游离worker行为；插件使用下方可取消且可join的同一实现。
    drop(schedule_clip_pitch_jobs_scoped(
        tl,
        engine_tx,
        Arc::new(std::sync::atomic::AtomicBool::new(false)),
    ));
}

/// 宿主拥有分析worker寿命；会话取消不推进进程全局generation，不取消另一FX。
pub fn schedule_clip_pitch_jobs_scoped(
    tl: &TimelineState,
    engine_tx: &mpsc::Sender<crate::engine_command::EngineCommand>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
) -> Vec<std::thread::JoinHandle<()>> {
    // 【为什么是 trace】这是"每 clip 一行"的逐实体打点：一次启动 52 条 clip 就 52 行，
    // 而它携带的信息（"这一轮扫了几条"）在下面的汇总里已经有一条。逐条细节只留到
    // trace 档 —— 排查单条 clip 时才需要，稳态下它只是把轮转额度吃掉。
    log::trace!(
        "[pitch_clip] schedule_clip_pitch_jobs called, clips={}",
        tl.clips.len()
    );

    // 注意：这里**不再**因 FCPE 不可用而整体早退 —— 分析同时产出 DYN 所需的
    // 原声电平，而电平不依赖声码器（见 `analyze_clip_pitch_and_level`）。
    let fcpe_available = crate::fcpe_onnx::is_available();

    use crate::pitch_analysis::PitchOrigAnalysisProgressEvent;

    // 收集需要计算的 clip 快照（避免持锁期间做耗时操作）
    let frame_period_ms = 5.0f64;

    // ── 阶段1：收集所有需要分析的 clip ──────────────────────────────────────
    struct PendingJob {
        clip: Clip,
        ck: ClipPitchKey,
        root_track_id: String,
        inflight_key: String,
    }

    let mut pending_jobs: Vec<PendingJob> = Vec::new();
    // 这一轮的去向计数（见结尾的汇总）：把"每条 clip 一行"压成"每轮一行"。
    let mut no_source = 0usize;
    let mut not_candidate = 0usize;
    let mut cached = 0usize;
    let mut inflight = 0usize;

    for clip in &tl.clips {
        // 跳过无效 clip
        let source_path = match clip.source_path.as_deref() {
            Some(p) if !p.is_empty() => p,
            _ => {
                log::trace!("[pitch_clip] clip '{}' skipped: no source_path", clip.id);
                no_source += 1;
                continue;
            }
        };

        // 入选条件：见 [`clip_is_analysis_candidate`]（门禁侧用的是同一个函数）。
        {
            if !clip_is_analysis_candidate(tl, clip, fcpe_available) {
                log::trace!(
                    "[pitch_clip] clip '{}' is not an analysis candidate (compose / dyn / render gate)",
                    clip.id
                );
                not_candidate += 1;
                continue;
            }
        }

        // 尝试构建 key
        let ck = match clip_pitch_key(clip, frame_period_ms) {
            Some(k) => k,
            None => continue,
        };

        // 【为什么文件检查要排在键之后】门禁（`clip_pitch_analysis_can_be_produced`）
        // 要靠**这个键**知道"这一份内容已经被证明产不出东西"，从而不再为它挡住渲染。
        // 检查排在键之前时键还没算出来，就没有地方记这条结论 —— 于是源文件缺失会让
        // 渲染门禁永远为真：渲染一次都不跑，状态栏永久停在"正在自动应用"（用户报障）。
        if !file_exists_cached(Path::new(source_path)) {
            log::trace!(
                "[pitch_clip] clip '{}' skipped: file not found: {}",
                clip.id,
                source_path
            );
            mark_unproducible(&ck.key);
            continue;
        }

        // 缓存命中则跳过（以内容哈希为 key，相同源文件的 clip 共享缓存）
        {
            let cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
            if cache.contains_key(&ck.key) {
                log::trace!(
                    "[pitch_clip] clip '{}' ({}) cache HIT (shared key), skipping",
                    clip.name,
                    clip.id
                );
                cached += 1;
                continue;
            }
            log::trace!(
                "[pitch_clip] clip '{}' ({}) cache MISS, will analyze",
                clip.name,
                clip.id
            );
        }

        // inflight 去重：以内容哈希为 key，相同源文件只允许一个分析任务
        let inflight_key = ck.key.clone();
        let should_spawn = {
            let mut set = global_inflight().lock().unwrap_or_else(|e| e.into_inner());
            if set.contains(&inflight_key) {
                log::trace!(
                    "[pitch_clip] clip '{}' ({}) already inflight, skipping",
                    clip.name,
                    clip.id
                );
                inflight += 1;
                false
            } else {
                set.insert(inflight_key.clone());
                true
            }
        };
        if !should_spawn {
            continue;
        }

        // 改动后：始终分析原始源 PCM，不再需要 stretch_cache。
        // trim/rate 变化时在推送/组装阶段按需截取+resample。

        let root_track_id = tl.resolve_root_track_id(&clip.track_id).unwrap_or_default();
        pending_jobs.push(PendingJob {
            clip: clip.clone(),
            ck,
            root_track_id,
            inflight_key,
        });
    }

    // 【每轮一行】旧实现是"每条 clip 一行 HIT/MISS/inflight"：52 条 clip 的工程一次启动
    // 就是 104+ 行，而它们回答的其实是同一个问题 —— 这一轮有几个要算。汇总把这个问题
    // 直接答了；逐条细节留在 trace 档。
    crate::pass_summary!(
        "pitch_clip",
        clips = tl.clips.len(),
        pending = pending_jobs.len(),
        cached = cached,
        inflight = inflight,
        no_source = no_source,
        not_candidate = not_candidate,
    );
    if pending_jobs.is_empty() {
        return Vec::new();
    }

    // ── 阶段2：重置全局进度状态，批量提交分析任务 ────────────────────────────
    let total = pending_jobs.len() as u32;
    global_batch_state().reset(total);

    // 发送分析开始事件。
    //
    // 【为什么不再有 `if let Some(app)`】事件出口已改为内核的进程级出口
    // （`crate::events::events()`）；"宿主是否在线"由出口自己处理，
    // 调用点不必再拿着 `tauri::AppHandle` 做判空 —— 那正是本模块离不开 Tauri 的原因。
    let root_track_id = pending_jobs
        .first()
        .map(|j| j.root_track_id.clone())
        .unwrap_or_default();
    debug_eprintln!(
        "[pitch_clip] emitting pitch_orig_analysis_started for root_track_id='{}'",
        root_track_id
    );
    crate::events::events().emit(
        "pitch_orig_analysis_started",
        crate::pitch_analysis::PitchOrigAnalysisStartedEvent {
            root_track_id: root_track_id.clone(),
            key: String::new(),
        },
    );
    // 发送初始进度（0%，显示第一个 clip 名称）
    let first_clip_name = pending_jobs.first().map(|j| j.clip.name.clone());
    debug_eprintln!(
        "[pitch_clip] emitting initial progress 0/{}, first_clip={:?}",
        total,
        first_clip_name
    );
    crate::events::events().emit(
        "pitch_orig_analysis_progress",
        PitchOrigAnalysisProgressEvent {
            root_track_id,
            progress: 0.0,
            current_clip_name: first_clip_name,
            completed_clips: 0,
            total_clips: total,
        },
    );

    // 所有 job 共享同一份 timeline 快照。逐 job `tl.clone()` 会为每个待分析 clip
    // 复制一次 `params_by_root_track` 的全部曲线（长工程下每条曲线可达 MB 级），
    // 而这些副本会被闭包持有到线程结束 —— 10 个待分析 clip 就是十几份纯曲线副本。
    // 分析只读 timeline，因此共享一份即可。
    let tl_shared = Arc::new(tl.clone());
    let generation = current_pitch_generation();

    // 【并发上界】此前逐 job `std::thread::spawn`：大工程（数百 clip 待分析）会
    // 一口气开出数百条线程，而所有分析最终都要在同一把共享 FCPE 会话互斥锁上
    // 串行化（fcpe_onnx::SHARED_SESSION），扇出既不增加并行度，还会同时发起
    // 数百份"两次全文件扫描"的磁盘 / CPU 风暴。改为固定大小的 worker 池从共享
    // 队列取 job：有效并发由会话锁天然钳住，池大小只决定同时持有分析工作集的
    // 上限（内存峰值的边界）。
    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(1, PITCH_ANALYSIS_WORKER_CAP);
    let job_queue = Arc::new(Mutex::new(std::collections::VecDeque::from(pending_jobs)));
    let mut workers = Vec::new();
    for _ in 0..worker_count {
        let queue = Arc::clone(&job_queue);
        let tx = engine_tx.clone();
        let tl_shared = Arc::clone(&tl_shared);

        let cancelled = cancelled.clone();
        workers.push(std::thread::spawn(move || loop {
            // 锁毒化沿用全库约定（into_inner 继续）：队列状态由 pop_front 的
            // 原子性保证，毒化不影响其中剩余 job 的有效性。
            let job = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            let Some(job) = job else { break }; // 队列空：本 worker 退出
            run_pitch_analysis_job(
                &job,
                &tx,
                &tl_shared,
                generation,
                total,
                frame_period_ms,
                &cancelled,
            );
        }));
    }

    /// 单个分析 job 的完整生命周期：跑分析 → 推进度 → 释放 inflight → 写缓存 → 通知引擎。
    ///
    /// 【进度事件不再需要 `AppHandle`】事件走内核的进程级出口，见本文件
    /// `schedule_clip_pitch_jobs` 里的说明。
    fn run_pitch_analysis_job(
        job: &PendingJob,
        tx: &mpsc::Sender<crate::engine_command::EngineCommand>,
        tl_shared: &Arc<TimelineState>,
        generation: u64,
        total: u32,
        frame_period_ms: f64,
        scope_cancelled: &std::sync::atomic::AtomicBool,
    ) {
        use crate::pitch_analysis::PitchOrigAnalysisProgressEvent;

        // 通知进度：开始分析此 clip。
        //
        // 【为什么是 trace 而不是 warn】这是**逐 clip 的进度**，不是"需要人看一眼"的
        // 事件。用 WARN 记进度等于把 WARN 渠道变成"全部输出" —— 现场日志里这类行
        // 一条都没被人看过，却把真正的告警挤出了 8 MiB 的轮转。
        log::trace!(
            "[pitch_clip] thread: starting analysis for clip '{}'",
            job.clip.name
        );
        global_batch_state().set_current(Some(job.clip.name.clone()));

        // 块间取消：工程一旦切换就尽早退出，否则旧素材还要占着分析期的工作集
        // 一直跑到结束（那正是内存峰值的来源）。
        let cancelled = || {
            scope_cancelled.load(AtomicOrdering::Acquire)
                || current_pitch_generation() != generation
        };
        if cancelled() {
            release_inflight(&job.inflight_key);
            return;
        }
        let analysis =
            analyze_clip_pitch_and_level_cancellable(&job.clip, frame_period_ms, &cancelled);

        // 取消检查：分析期间工程可能已切换（或缓存已被清空）。此时结果属于
        // 旧工程 —— 既不该写进新工程的全局缓存，也不该再推进旧批次的进度。
        if cancelled() {
            log::debug!(
                "[pitch_clip] thread: discarding result for clip '{}' (generation changed)",
                job.clip.name
            );
            release_inflight(&job.inflight_key);
            return;
        }

        // 只要拿到电平（或音高）就值得写缓存：DYN 的原声基线独立于声码器。
        let has_data = analysis
            .as_ref()
            .map(|a| !a.midi.is_empty() || !a.level.is_empty())
            .unwrap_or(false);

        // 完成一个 clip，更新进度
        let completed = global_batch_state().complete_one();
        global_batch_state().set_current(None);
        // 【为什么把 F0 与电平分开报】`has_data` 只要电平非空就为真（DYN 基线需要它），
        // 于是"FCPE 不可用 ⇒ midi 为空"伪装成一次成功的分析：现场日志里只有
        // `has_data=true`，57 ms 就"分析完成"，而 `pitch_orig` 其实永远组装不出来、
        // 渲染门禁 pending 到 60 s 超时。分开两个数，这类降级一眼可见。
        let (midi_frames, level_frames) = analysis
            .as_ref()
            .map(|a| (a.midi.len(), a.level.len()))
            .unwrap_or((0, 0));
        // 【不变量：两条曲线同网格】`analyze_clip_pitch_and_level_cancellable` 已经在
        // 返回前对齐过（见那里的说明）；这里再断言一次，是因为**缓存写入是不可回滚的** ——
        // 一条错位的曲线进了全局缓存，之后每一次组装都会把它当成真值。
        debug_assert!(
            analysis
                .as_ref()
                .is_none_or(|a| a.midi.is_empty() || a.midi.len() == a.level.len()),
            "f0 and level must share one frame grid (f0={midi_frames} level={level_frames})"
        );
        log::debug!(
            "[pitch_clip] thread: clip '{}' analysis done, has_data={}, f0_frames={}, \
             level_frames={}, completed={}/{}",
            job.clip.name,
            has_data,
            midi_frames,
            level_frames,
            completed,
            total
        );

        // 发送进度事件（走内核的进程级事件出口，理由同上）。
        let progress = if total == 0 {
            1.0
        } else {
            completed as f32 / total as f32
        };
        crate::events::events().emit(
            "pitch_orig_analysis_progress",
            PitchOrigAnalysisProgressEvent {
                root_track_id: job.root_track_id.clone(),
                progress: progress.clamp(0.0, 1.0),
                current_clip_name: None,
                completed_clips: completed,
                total_clips: total,
            },
        );

        // 【为什么 inflight 要等到**写入之后**才释放】它此前在这里就被清掉了，而缓存
        // 写入在十几行之后。那个窗口里 `maybe_schedule_pitch_orig` 会看到"没有 inflight、
        // 也没有缓存"，于是又起一份全量分析 —— 而 `schedule_analysis` 在每一条命令
        // （含纯读轮询）之后都会被调用。用户看到的是"分析永远做不完"。
        //
        // 写缓存前再确认一次代次：进度事件与缓存写入之间仍可能发生工程切换，
        // 而写入是不可回滚的 —— 一旦写进全局缓存，条目在新工程里既不可达
        // 也无人清理。
        if cancelled() {
            release_inflight(&job.inflight_key);
            log::debug!(
                "[pitch_clip] thread: skipping cache store for clip '{}' (generation changed)",
                job.clip.name
            );
            return;
        }

        if let Some(analysis) = analysis.filter(|_| has_data) {
            let cached = CachedClipPitch {
                key: job.ck.key.clone(),
                midi: analysis.midi,
                level: analysis.level,
            };
            store_clip_pitch_cache(cached);
            // 【缓存落地之后才允许别人再调度】见上面的说明。
            release_inflight(&job.inflight_key);
            // 通知引擎缓存已就绪，触发 snapshot rebuild。
            // 以内容哈希查找所有共享该源文件的 clip，逐一发送通知。
            let sharing_clip_ids: Vec<String> = tl_shared
                .clips
                .iter()
                .filter_map(|c| {
                    clip_pitch_key(c, frame_period_ms)
                        .filter(|other_ck| other_ck.key == job.ck.key)
                        .map(|_| c.id.clone())
                })
                .collect();
            log::trace!(
                "[pitch_clip] thread: notifying {} clip(s) sharing content key",
                sharing_clip_ids.len()
            );
            for cid in sharing_clip_ids {
                let _ =
                    tx.send(crate::engine_command::EngineCommand::ClipPitchReady { clip_id: cid });
            }
        } else {
            // 【为什么"没有数据"要记进负记忆】分析确实跑过了、也确实什么都没产出
            // （解码失败 / 全静音到没有任何帧级结果）。此时缓存里没有条目、也没有
            // 任何通知，于是下一次调度会**再**排一个一模一样的任务 —— 而渲染门禁在
            // 这中间一直是"在等"，于是渲染一次都不跑，用户看到的是一句永不收敛的
            // "正在自动应用"（用户报障）。记下这条结论之后，门禁不再为它等待：
            // 降级输出（内核在缺少原线时的既定回退）远好过一次白等。
            mark_unproducible(&job.ck.key);
            // 这一支没有缓存可写，但 inflight 仍然必须释放 —— 否则"不可产出"的结论
            // 永远不会被再试一次（负记忆本身是有寿命的）。
            release_inflight(&job.inflight_key);
            // 【这一条留 WARN，但必须限流】它是真的"要人看一眼"（渲染门禁因此不再等
            // 这条线）。而它逐 clip 发生：一张坏素材可以一次产出几十条 —— 于是把
            // 它压成"每 10 秒一条 + 抑制计数"，系统性缺陷仍然一眼可见。
            crate::log_limiter::emit_limited_key(
                log::Level::Warn,
                "pitch_clip.unproducible",
                format_args!(
                    "[pitch_clip] clip '{}' produced no analysis data; the render gate will stop \
                     waiting for its original pitch line",
                    job.clip.name
                ),
            );
        }

        // 所有 clip 完成后，重置全局进度状态
        if completed >= total {
            log::debug!(
                "[pitch_clip] thread: all {} clips done, resetting batch state",
                total
            );
            global_batch_state().reset(0);
        }
    }
    workers
}

/// 分析单个 clip 的源音频，产出**音高曲线 + 逐帧电平**。
///
/// 一次解码同时服务两个用途（零额外 I/O）：FCPE 推理得到 MIDI 音高，同一份
/// mono PCM 上再做逐帧峰值得到电平。音高需要 FCPE（不可用时 `midi` 为空），
/// 电平不需要 —— DYN 参数的原声基线在任何环境下都要能算出来。
///
/// 默认走**分块流式**路径（见 `crate::streaming_pitch`），工作集只与块长有关；
/// 设 `HIFISHIFTER_PITCH_CHUNK_SEC=0` 可回落到一次性整份分析。
pub fn analyze_clip_pitch_and_level(
    clip: &Clip,
    frame_period_ms: f64,
) -> Option<ClipPitchAnalysis> {
    analyze_clip_pitch_and_level_cancellable(clip, frame_period_ms, &|| false)
}

/// 同 [`analyze_clip_pitch_and_level`]，但允许调用方在分块之间请求放弃。
///
/// 【为什么需要】超长素材的分析可持续数分钟。没有块间取消，用户切换工程后就只能
/// 等旧素材整份跑完才开始释放 —— 而分析期的工作集正是内存峰值所在。取消命中时
/// 返回 `None`，调用方按"无结果"处理即可（结果本来也属于已被放弃的工程）。
pub fn analyze_clip_pitch_and_level_cancellable(
    clip: &Clip,
    frame_period_ms: f64,
    cancelled: &dyn Fn() -> bool,
) -> Option<ClipPitchAnalysis> {
    let ck = clip_pitch_key(clip, frame_period_ms)?;
    let source_path = clip.source_path.as_deref()?;
    let want_pitch = crate::fcpe_onnx::is_available();

    let (f0_hz, level, was_cancelled) = if crate::pitch_config::PitchAnalysisConfig::global()
        .chunking_enabled
    {
        let mut source = crate::streaming_pitch::MediaFileSource::new(Path::new(source_path));
        let params = crate::streaming_pitch::StreamParams {
            analysis_rate: ck.sample_rate,
            frame_period_ms: ck.frame_period_ms,
            want_pitch,
            chunking: crate::streaming_pitch::Chunking::from_config(),
            estimator: &crate::streaming_pitch::FcpeEstimator,
            cancelled,
        };
        match crate::streaming_pitch::analyze_streaming(&mut source, &params) {
            Ok(streamed) => {
                log::debug!(
                        "[pitch_clip] streamed analysis for clip '{}': {} pitch frames, {} level frames",
                        clip.name,
                        streamed.f0_hz.len(),
                        streamed.level.len()
                    );
                (streamed.f0_hz, streamed.level, streamed.cancelled)
            }
            Err(e) => {
                // 【真失败，但要限流】逐 clip 一次：一张坏素材能让整批都失败，
                // 逐条 ERROR 会把真正独有的那条冲掉。
                crate::log_limiter::emit_limited_key(
                    log::Level::Error,
                    "pitch_clip.stream-analysis-failed",
                    format_args!(
                        "[pitch_clip] streaming analysis failed for clip '{}' ({}): {}",
                        clip.name, clip.id, e
                    ),
                );
                return None;
            }
        }
    } else {
        let (f0_hz, level) = analyze_whole_source(
            Path::new(source_path),
            ck.sample_rate,
            ck.frame_period_ms,
            want_pitch,
        )?;
        (f0_hz, level, false)
    };

    if was_cancelled {
        log::debug!(
            "[pitch_clip] analysis cancelled for clip '{}', discarding partial result",
            clip.name
        );
        return None;
    }

    // ── 音高 → MIDI ─────────────────────────────────────────────────────
    // FCPE 不可用时只让 midi 为空：电平是有独立价值的产出（DYN 不需要声码器）。
    let mut midi: Vec<f32> = Vec::new();
    if f0_hz.len() >= 2 {
        midi = Vec::with_capacity(f0_hz.len());
        for hz in f0_hz {
            midi.push(hz_to_midi(hz));
        }
    } else if want_pitch {
        crate::log_limiter::emit_limited_key(
            log::Level::Warn,
            "pitch_clip.few-f0-frames",
            format_args!(
                "[pitch_clip] FCPE returned too few frames for clip '{}'",
                clip.name
            ),
        );
    }

    // ── 帧网格：`midi` 与 `level` 必须逐帧对齐（唯一一处收口）──
    //
    // 【为什么必须在返回前对齐】两者由**两条不同的路径**产出：电平走
    // `compute_frame_levels`（帧数 = ceil(样本数 / 实数 hop)），音高走 FCPE
    // （帧数是模型自己的约定，实测比电平**少一帧**）。而下游（`trim_and_resample_*`
    // / `assemble_pitch_orig_from_cache` / 导出）一律假定它们同网格 —— 差一帧的表现是
    // 同一片段上两条曲线整体错位一格，且没有任何报错。
    //
    // 【为什么以电平为准】电平的帧数是由**真实样本数**定义的（见 `compute_frame_levels`
    // 的说明），音高的帧数是模型实现的细节。所以短的补静音（0 = 无声，与"这一帧没有
    // F0"同义）、长的截断 —— 绝不反过来给电平补值。
    if let Some((before, after)) = align_to_level_grid(&mut midi, level.len()) {
        log::debug!(
            "[pitch_clip] aligned the f0 grid to the level grid for clip '{}': f0={before} \
             level={after} -> {after}",
            clip.name
        );
    }

    // ── 全量曲线直接返回 ──────────────────────────────────────────────
    // 缓存中始终存全量源音频的曲线。
    // trim 截取 + rate resample 在推送（handle_clip_pitch_ready）
    // 和组装（assemble_pitch_orig_from_cache）阶段按需执行。

    // Small gap fill.
    let gap_ms = std::env::var("HIFISHIFTER_FCPE_F0_GAP_MS")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0)
        .clamp(0.0, 200.0);
    if gap_ms > 0.0 {
        let gap_frames = ((gap_ms / ck.frame_period_ms.max(0.1)).round() as isize).max(1) as usize;
        let mut last = 0.0f32;
        let mut zeros = 0usize;
        for v in midi.iter_mut() {
            if *v > 0.0 {
                last = *v;
                zeros = 0;
            } else {
                zeros += 1;
                if zeros <= gap_frames && last > 0.0 {
                    *v = last;
                }
            }
        }
    }

    Some(ClipPitchAnalysis { midi, level })
}

/// 一次性整份分析：解码整个源文件，整份降混 / 去直流 / 推理。
///
/// 【为什么保留】它有两个用途：
/// 1. `HIFISHIFTER_PITCH_CHUNK_SEC=0` 时的逃生阀 —— 分块会给块边界带来亚帧级的
///    近似，怀疑分块有问题时可以一键回到"完全原样"的行为；
/// 2. 作为分块结果的**对照基准**，回归测试逐帧比对两者（见本文件测试模块）。
///
/// 代价是内存与素材长度线性相关：1 小时 44.1 kHz 立体声素材峰值约 1.9 GB，因此
/// 默认不启用。新增分析逻辑请改分块路径，不要在这里加东西。
fn analyze_whole_source(
    source_path: &Path,
    analysis_rate: u32,
    frame_period_ms: f64,
    want_pitch: bool,
) -> Option<(Vec<f64>, Vec<f32>)> {
    let (in_rate, in_channels, pcm) =
        crate::audio_utils::decode_audio_f32_interleaved(source_path).ok()?;
    let in_channels_usize = (in_channels as usize).max(1);
    if pcm.len() / in_channels_usize < 2 {
        return None;
    }
    // 分析采样率恒为 44.1 kHz，而绝大多数素材本身就是 44.1 kHz。
    // `linear_resample_interleaved` 在采样率相同时直接 `input.to_vec()`，也就是
    // 把整份解码结果再拷一遍（1 小时立体声 ≈ 1.27 GB）。直接移动即可 —— 源缓冲
    // 此后不再使用。`audio_engine/io.rs` 的解码路径已为长音频做过同样处理。
    let analysis_pcm = if in_rate == analysis_rate {
        pcm
    } else {
        let resampled = crate::mixdown::linear_resample_interleaved(
            &pcm,
            in_channels_usize,
            in_rate,
            analysis_rate,
        );
        // 重采样完成后解码缓冲不再需要。显式释放，否则它会随函数作用域一直存活到
        // 分析结束 —— 长素材上那正是整份立体声 PCM。
        drop(pcm);
        resampled
    };
    let analysis_channels = in_channels_usize;

    let analysis_frames = analysis_pcm.len() / analysis_channels;
    if analysis_frames < 2 {
        return None;
    }

    // ── 转 mono（f32）─────────────────────────────────────────────────────
    //
    // 【为什么用 f32 而不是 f64】FCPE 的输入本来就是 f32，它内部的第一件事就是
    // 把整段 f64 转成 f32；电平分析只取 20 ms 窗内的峰值。用 f64 表示等于把整段
    // 素材的驻留翻倍、再在推理入口转回来 —— 1 小时素材上是白白多出的两个
    // 635 MB 缓冲。累加（均值 / 峰值）仍以 f64 标量进行，精度不受影响。
    let mut mono: Vec<f32> = Vec::with_capacity(analysis_frames);
    for f in 0..analysis_frames {
        let base = f * analysis_channels;
        let mut sum = 0.0f32;
        for c in 0..analysis_channels {
            sum += analysis_pcm[base + c];
        }
        mono.push(sum / analysis_channels as f32);
    }
    // 交错 PCM 到此不再需要。
    drop(analysis_pcm);

    // remove DC + clamp like other WORLD callers
    let mut mean = 0.0f64;
    for &v in &mono {
        mean += v as f64;
    }
    mean /= mono.len().max(1) as f64;

    let mut max_abs = 0.0f64;
    for &v in &mono {
        let a = (v as f64 - mean).abs();
        if a.is_finite() && a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs.is_finite() && max_abs > 1.0 {
        (1.0 / max_abs).clamp(0.0, 1.0)
    } else {
        1.0
    };

    // ── 逐帧电平（DYN 的原声基线）───────────────────────────────────────
    // 用**去直流但未归一化**的信号：归一化（scale）是为 FCPE 准备的动态范围
    // 拉伸，若把它算进电平，响度就会随"这一片段有多响"被反复改写，
    // DYN 的目标电平也就失去了绝对意义。
    //
    // 先算电平、再把 `mono` **原地**归一化。反过来的话就要为归一化前的形态
    // 再留一份整段副本。
    let level: Vec<f32> = {
        let dc_removed: Vec<f32> = mono.iter().map(|&v| (v as f64 - mean) as f32).collect();
        compute_frame_levels(&dc_removed, analysis_rate, frame_period_ms)
    };

    let mut f0_hz: Vec<f64> = Vec::new();
    if want_pitch {
        for v in mono.iter_mut() {
            *v = (((*v as f64 - mean) * scale) as f32).clamp(-1.0, 1.0);
        }
        match crate::fcpe_onnx::infer_f0_hz_f32(
            &mono,
            analysis_rate,
            frame_period_ms.max(0.1),
            crate::fcpe_onnx::FCPE_F0_MIN_HZ,
            crate::fcpe_onnx::FCPE_F0_MAX_HZ,
        ) {
            Ok(f0) => f0_hz = f0,
            Err(e) => {
                crate::log_limiter::emit_limited_key(
                    log::Level::Error,
                    "pitch_clip.fcpe-inference-failed",
                    format_args!("[pitch_clip] FCPE inference failed: {e}"),
                );
            }
        }
    }

    Some((f0_hz, level))
}

/// 兼容包装：只要音高曲线。FCPE 不可用或推理失败时返回 None
/// （与旧行为一致 —— 调用方据此判定"音高不可用"）。
pub fn compute_clip_pitch_midi(clip: &Clip, frame_period_ms: f64) -> Option<Vec<f32>> {
    let analysis = analyze_clip_pitch_and_level(clip, frame_period_ms)?;
    if analysis.midi.is_empty() {
        return None;
    }
    Some(analysis.midi)
}

/// 该根轨道组是否需要**原声电平（DYN 基线）**分析。
///
/// 判定条件（任一）：
/// - `dyn` 曲线上已有真实目标值（用户画过线）；
/// - 参数面板正在编辑动态（前端显式登记，见 `dyn_panel_open_roots`）——
///   用户刚切到动态面板、尚未落笔时也必须先把基线算出来，否则面板里的
///   虚线（原声电平）与按 dB 缩放的波形都是空的。
///
/// 该函数**刻意不检查 `compose_enabled`**：动态是混音级参数，与"合成"无关，
/// 未开启合成的原始音频轨道同样支持。
pub fn dyn_needs_level_analysis(tl: &TimelineState, root_track_id: &str) -> bool {
    if let Some(entry) = tl.params_by_root_track.get(root_track_id) {
        let drawn = entry
            .extra_curves
            .get(crate::renderer::common_params::DYN_PARAM_ID)
            .map(|curve| curve.iter().any(|&v| v >= 0.0))
            .unwrap_or(false);
        if drawn {
            return true;
        }
    }
    // 面板打开集合用"读取即释放"的方式查询：绝不能在持锁时再调用任何会
    // 加同一把锁的代码（std::sync::Mutex 不可重入）。
    let panel_open = match dyn_panel_open_roots().lock() {
        Ok(roots) => roots.contains(root_track_id),
        Err(e) => e.into_inner().contains(root_track_id),
    };
    if panel_open {
        return true;
    }
    false
}

/// 前端正在编辑「动态」面板的根轨道集合（面板打开期间登记）。
///
/// 作用：让"打开了动态面板但还没画任何线"的状态也能触发原声电平分析，
/// 这是虚线基线与 dB 波形能立刻显示出来的前提。面板离开时注销，
/// 避免为一个没人看的参数持续付出分析开销。
pub fn dyn_panel_open_roots() -> &'static std::sync::Mutex<std::collections::HashSet<String>> {
    static ROOTS: OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> = OnceLock::new();
    ROOTS.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
}

/// 本 clip 是否**入选分析**（调度侧与门禁侧共用的唯一判据）。
///
/// # 为什么两边必须是同一个函数
///
/// 渲染门禁问的是"要不要等这根的原线"（`root_pitch_assembly_pending`），而分析调度问的是
/// "要不要为这个 clip 跑分析"。两者一旦相反就是**死锁**：门禁在等一个永远不会被调度的
/// 任务，渲染永久 pending —— 用户看到的是"画完参数线不生效"，外加状态栏一个永不收敛的
/// 错误。这条不变量在 `pitch_analysis::analysis::assembly_gate_open` 的注释里写着，而
/// 这里此前是**另写一份**条件，于是真的相反了两次：
///
/// 1. **手绘曲线 + 关掉 Compose**：门禁靠兜底判据（`does_clip_need_processor_render`）
///    为真，而这里只认 compose/dyn ⇒ 调度跳过 ⇒ 永久等待。
/// 2. **FCPE 不可用**：这里跳过（没有可产出的数据），而门禁照旧为真 ⇒ 永久等待。
///
/// 现在两边都调这个函数，"相反"在结构上不可能发生。`fcpe_available` 作为参数而不是在
/// 内部查询，是为了让"没有 FCPE"这条分支可被测试覆盖（`fcpe_onnx::is_available` 在测试
/// 里是乐观的 true）。
///
/// 入选条件（任一满足）：
/// - 根轨道开启 Compose（音高曲线需要它）；
/// - 该根轨道需要动态（DYN）的原声电平 —— **刻意不看 compose**：动态是混音级参数，
///   未开启合成的原始音频轨道同样支持；
/// - 渲染门禁需要它（手绘曲线、已生效的音高调整、内部拉伸、子轨共振峰偏移……）。
///
/// 且必须有可产出的数据：F0 要 FCPE，dyn 电平与音高同一次解码产出、不依赖 FCPE。
pub fn clip_is_analysis_candidate(
    tl: &TimelineState,
    clip: &crate::state::Clip,
    fcpe_available: bool,
) -> bool {
    let root_id = tl.resolve_root_track_id(&clip.track_id).unwrap_or_default();
    let root_track = tl.tracks.iter().find(|t| t.id == root_id);
    let compose_enabled = root_track.map(|t| t.compose_enabled).unwrap_or(false);
    let dyn_needed = dyn_needs_level_analysis(tl, &root_id);
    let render_gate_open =
        crate::pitch_editing::does_clip_need_processor_render(tl, clip, clip.start_sec);
    (compose_enabled || dyn_needed || render_gate_open) && (fcpe_available || dyn_needed)
}

/// 已被**证明产出不了**原线的内容键（见 [`clip_pitch_analysis_can_be_produced`]）。
///
/// 【为什么需要一份"负记忆"】渲染门禁问的是"要不要等这根的原线"。等待是对的（原线是
/// 渲染的输入之一），但**必须是有限度的**：当调度侧已经证明这份内容产出不了任何东西
/// （源文件不在、分析跑完却没有任何数据）时，继续等就是等一个不会来的东西 —— 渲染
/// 一次都不跑，用户既听不到处理结果也看不到进展（用户报障：状态栏永久停在"正在自动
/// 应用"，画完的参数线一次都没生效）。
///
/// 记在**内容键**上而不是 clip id 上：产出能力是内容（源文件）的性质，与它落在时间轴
/// 哪里无关，而且换一份素材自然就是一个新键。
///
/// 【为什么不由门禁自己写】门禁是纯查询。这份记忆只由**调度侧与产出侧**写：它们才是
/// "已经试过、确实产不出"的证据来源。
static GLOBAL_UNPRODUCIBLE: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

/// 负记忆的条数上限。到顶就整体清空 —— 它只是"别再等这一份"的加速器，丢掉的代价是
/// 多等一次分析（并最终由超时兜底），而不是正确性。
const UNPRODUCIBLE_CAP: usize = 512;

fn global_unproducible() -> &'static Mutex<HashSet<String>> {
    GLOBAL_UNPRODUCIBLE.get_or_init(|| Mutex::new(HashSet::new()))
}

/// 记下"这份内容产出不了原线"（调度侧的结构性跳过 / 分析跑完却没有数据）。
fn mark_unproducible(key: &str) {
    let mut set = global_unproducible()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if set.len() >= UNPRODUCIBLE_CAP {
        set.clear();
    }
    set.insert(key.to_owned());
}

/// 这份内容是否已经被证明产出不了原线。
fn is_unproducible(key: &str) -> bool {
    global_unproducible()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(key)
}

/// 这个 clip 的原线**还有可能产出吗** —— 也就是"再等下去真的会有结果"。
///
/// 【为什么门禁必须问这一条，而不是"能不能分析"】[`clip_is_analysis_candidate`] 回答的是
/// 一个**静态**问题：只要后端可用、只要这条 clip 有源文件，它就一直为真 —— 包括
/// **分析已经跑完却没有产出任何东西**之后。而渲染门禁问的是"要不要等"。两者用同一个
/// 静态判据时，"在等"并不蕴含"会产出"：调度侧会跳过（源文件不在 / 片段长度非正 /
/// 结果为空所以没写缓存），门禁却照旧为真 —— 于是渲染一次都不跑（用户报障）。
///
/// 所以这一条在静态判据之上再减去两个**动态**事实：键都建不起来（调度侧必然跳过），
/// 以及这份内容已经被证明产不出东西（见 [`global_unproducible`]）。
///
/// 两者都不成立 ⇒ 没有人会产出它 ⇒ 门禁必须放行渲染。内核在缺少原线时本来就有既定
/// 回退语义（见 [`crate::pitch_editing::PitchCurvesSnapshot::midi_at_time`] 的
/// "Allow it to work even when `pitch_orig` is missing (all zeros)"）：
/// **降级输出永远好过一条无法被满足的等待** —— 前者至少还能听见东西。
pub fn clip_pitch_analysis_can_be_produced(
    tl: &TimelineState,
    clip: &crate::state::Clip,
    frame_period_ms: f64,
) -> bool {
    if !clip_is_analysis_candidate(tl, clip, crate::fcpe_onnx::is_available()) {
        return false;
    }
    // 内容身份缺失 / 片段长度非正 ⇒ 调度侧同样跳过（`clip_pitch_key` 返回 `None`），
    // 门禁不能声称"会产出"一个调度侧根本不会调度的东西。
    let Some(ck) = clip_pitch_key(clip, frame_period_ms) else {
        return false;
    };
    !is_unproducible(&ck.key)
}

/// 逐帧分析曲线（电平/音高皆可）从**全量源音频域**映射到 clip 可见区间。
///
/// `trim_and_resample_midi` 的数学与参数种类无关（截取窗口、Loop 回绕、倒放锚定、
/// 前导静音、按 rate 重采样），因此这里直接委托，只提供一个语义正确的名字，
/// 避免在电平分析处出现「midi」字样的误导。**单一实现**，不要在别处复制。
pub fn trim_and_resample_curve(
    full_curve: &[f32],
    frame_period_ms: f64,
    source_start_sec: f64,
    source_end_sec: f64,
    playback_rate: f64,
    clip_timeline_len_sec: f64,
    loop_enabled: bool,
    media_total_sec: Option<f64>,
    reversed: bool,
) -> Vec<f32> {
    trim_and_resample_midi(
        full_curve,
        frame_period_ms,
        source_start_sec,
        source_end_sec,
        playback_rate,
        clip_timeline_len_sec,
        loop_enabled,
        media_total_sec,
        reversed,
    )
}

/// 从全量 MIDI 曲线中截取 source range 区间并按 playback_rate 重采样。
/// 返回对应 clip 在时间线上可见区间的 MIDI 曲线。
///
/// - `full_midi`：全量源音频的 MIDI 曲线（FCPE 输出，每帧间隔 `frame_period_ms`）
/// - `source_start_sec`：clip 的 source_start_sec（源音频有效区间起点）
/// - `source_end_sec`：clip 的 source_end_sec（源音频有效区间终点）
/// - `playback_rate`：clip 的 playback_rate（>1 加速，<1 减速）
/// - `clip_timeline_len_sec`：clip 在时间线上的可见长度（秒）
/// - `loop_enabled`：Loop（循环源）属性
/// - `media_total_sec`：源媒体总时长（Loop 模式的回绕周期 D）；非 Loop 或未知传 None
/// - `reversed`：是否倒放。Loop 模式下倒放从 `source_end` 向下遍历并回绕，
///   与音频渲染的环绕方向一致；非 Loop 时函数内部按升序窗口处理，
///   调用方须传入重定向窗口 `[se−len·r, se]`（见
///   `clip_pitch_trim_window_sec`）并在输出后整体翻转 —— 翻转使前导/
///   尾部静音自动落到正确一侧。
#[allow(clippy::too_many_arguments)]
pub fn trim_and_resample_midi(
    full_midi: &[f32],
    frame_period_ms: f64,
    source_start_sec: f64,
    source_end_sec: f64,
    playback_rate: f64,
    clip_timeline_len_sec: f64,
    loop_enabled: bool,
    media_total_sec: Option<f64>,
    reversed: bool,
) -> Vec<f32> {
    let fp = frame_period_ms.max(0.1);
    let src_start = source_start_sec.max(0.0);

    // 速率净化：非有限 / 过小的速率按 1.0 处理（两条 Loop 路径共用）。
    let rate = if playback_rate.is_finite() && playback_rate > 1e-6 {
        playback_rate
    } else {
        1.0
    };

    // 派生窗口（非 Loop 正放）：终点 = 起点 + 时间线长度×速率，与音频渲染、
    // 前端编辑模型一致。循环开关反复切换或历史数据可能留下与长度脱钩的
    // 陈旧 source_end —— 在此统一派生，避免曲线窗口被冻结在错误位置。
    // 注意用**原始** source_start（可为负，前导静音场景），不是上面的
    // clamp 值；Loop / 倒放保持调用方传入的锚点字段。
    let source_end_sec = if !loop_enabled && !reversed {
        source_start_sec + clip_timeline_len_sec.max(0.0) * rate
    } else {
        source_end_sec
    };

    // 从全量曲线中截取 source range 区间
    let src_start_frame = ((src_start * 1000.0) / fp).round().max(0.0) as usize;

    // 时间线侧的目标帧数（输出长度）：先算出来，切片右端要用它对齐。
    let target_frames = ((clip_timeline_len_sec * 1000.0) / fp).round().max(1.0) as usize;

    // 切片右端。
    //
    // 【rate≈1 时必须正好是 target_frames 帧】消费窗口在源域上就是
    // `[src_start, src_start + len·rate)`，rate = 1 时正好是 target_frames 帧。
    // 若改用 `round(source_end_sec / fp)` 求终点，两端小数部分跨过 0.5 的方向
    // 相反时会得到 target_frames ± 1，随后 `resample_curve_linear` 把**整条
    // 曲线**线性缩放一帧 —— 曲线相对 pv.orig（逐帧点映射）沿 Clip 逐渐漂移，
    // 越到 Clip 末尾偏得越多（5 ms，放大后肉眼可见）。音频本身就是逐帧点映射的，
    // 对齐音频才是正确解。
    let src_end_frame = if !loop_enabled && (rate - 1.0).abs() <= 1e-6 {
        src_start_frame.saturating_add(target_frames)
    } else {
        ((source_end_sec * 1000.0) / fp).round().max(0.0) as usize
    };
    let src_end_frame = src_end_frame.min(full_midi.len());

    // ── Loop（循环源）：对整个媒体文件做模运算回绕 ────────────────────────────
    // idx(i) = floor_mod(anchor ± round(i·rate), N)，N 覆盖完整媒体时长；
    // 正放锚点 = 原始 source_start（可为负，floor_mod 正确环绕），
    // 倒放锚点 = min(source_end, D)（向下遍历）。
    // 该路径不依赖源窗口的先后次序 —— Loop 下 split 等编辑会产生
    // start > end 的"环绕窗口"（音频只由锚点与 D 决定），必须先于
    // 窗口空判执行，否则这类 clip 的音高曲线会被误判为空。
    if loop_enabled {
        if let Some(total_sec) = media_total_sec.filter(|v| v.is_finite() && *v > 0.0) {
            if full_midi.is_empty() {
                return Vec::new();
            }
            let n = (((total_sec * 1000.0) / fp).round() as usize)
                .min(full_midi.len())
                .max(1);
            let anchor_f = ((source_start_sec * 1000.0) / fp).round() as i64;
            // 倒放锚点与音频路径同约定：min(source_end, D) 后不做 max(0)，
            // 负 source_end 由 rem_euclid 统一环绕。
            let anchor_r = ((source_end_sec.min(total_sec)) * 1000.0 / fp).round() as i64;
            let target_frames = ((clip_timeline_len_sec * 1000.0) / fp).round().max(1.0) as usize;
            let mut out = Vec::with_capacity(target_frames);
            for i in 0..target_frames {
                let consumed = (i as f64 * rate).round() as i64;
                let idx_i = if reversed {
                    anchor_r - 1 - consumed
                } else {
                    anchor_f + consumed
                };
                let idx = idx_i.rem_euclid(n as i64) as usize;
                out.push(full_midi[idx]);
            }
            return out;
        }
    }

    // Loop（循环源）+ 媒体时长未知 + 环绕窗口（split 产生 start > end）：
    // 若落到下方 `src_start_frame >= src_end_frame` 的空判会把曲线整体清空。
    // 退化为"整条缓存曲线即回绕周期"（与 assemble_pitch_orig_from_cache 的
    // 回退一致），保证仍有内容可显示/编辑。
    if loop_enabled && src_start_frame >= src_end_frame {
        if full_midi.is_empty() {
            return Vec::new();
        }
        let n = full_midi.len();
        let anchor_f = ((source_start_sec * 1000.0) / fp).round() as i64;
        let anchor_r = src_end_frame as i64;
        let target_frames = ((clip_timeline_len_sec * 1000.0) / fp).round().max(1.0) as usize;
        let mut out = Vec::with_capacity(target_frames);
        for i in 0..target_frames {
            let consumed = (i as f64 * rate).round() as i64;
            let idx_i = if reversed {
                anchor_r - 1 - consumed
            } else {
                anchor_f + consumed
            };
            let idx = idx_i.rem_euclid(n as i64) as usize;
            out.push(full_midi[idx]);
        }
        return out;
    }

    // 非 Loop：窗口越出媒体域（负起点的前导静音 / 终点越过缓存末端甚至
    // 整窗在媒体外的尾部静音 —— 编辑器无界延伸可达）时，走**带静音的
    // 窗口映射**：输出帧 i ↔ 源坐标 win_start + (i−lead)·rate，域外为静音。
    // 完全在媒体域内的窗口保持既有"截取 + 线性重采样"路径不变（含下方
    // Loop 回退与 rate≈1 防御性 clamp）。
    if !loop_enabled {
        let raw_end_frame_i64 = ((source_end_sec * 1000.0) / fp).round() as i64;
        let window_crosses_media = source_start_sec < 0.0
            || source_end_sec < 0.0
            || raw_end_frame_i64 > full_midi.len() as i64;
        if window_crosses_media {
            let target_frames = ((clip_timeline_len_sec.max(0.0) * 1000.0) / fp)
                .round()
                .max(1.0) as usize;
            return assemble_nonloop_pitch_from_window(
                full_midi,
                fp,
                source_start_sec,
                source_end_sec,
                rate,
                target_frames,
            );
        }
    }

    if src_start_frame >= src_end_frame {
        // 【为什么降级 + 限流】这条是**逐 clip** 打点：一次整段渲染会把同一形状
        // 重复上百遍（现场 136 秒 1 840 行），而它描述的是一件通常**正确**的事
        // （这一段源窗口本来就是空的）。判据不变、级别降到「高」档，并按 10 秒窗口
        // 限流 —— 数得清「发生过几次」，又不至于把日志额度烧光。
        crate::log_limiter::emit_limited_key(
            log::Level::Debug,
            "pitch.trim.empty",
            format_args!(
                "[pitch:trim] EMPTY: src_start={:.3}s src_end={:.3}s full_midi_len={}                  start_frame={} end_frame={} → empty",
                source_start_sec,
                source_end_sec,
                full_midi.len(),
                src_start_frame,
                src_end_frame,
            ),
        );
        return Vec::new();
    }

    let trimmed = &full_midi[src_start_frame..src_end_frame];

    // 按 1/playback_rate 重采样到 clip timeline 长度（target_frames 已在上方算出）

    // 媒体时长未知：退化为窗口回绕，保证仍有内容可显示。
    // 倒放从窗口末端向下遍历（与音频方向一致），不能忽略 reversed。
    if loop_enabled && target_frames > trimmed.len() {
        let window_frames = trimmed.len();
        let mut out = Vec::with_capacity(target_frames);
        for i in 0..target_frames {
            let u = i as f64 * rate;
            let wrapped = (u % (window_frames as f64)).round() as usize;
            let idx = if reversed {
                (src_end_frame - 1).saturating_sub(wrapped.min(window_frames - 1))
            } else {
                src_start_frame + wrapped.min(window_frames - 1)
            };
            out.push(full_midi[idx]);
        }
        return out;
    }

    // 防御性 clamp：当 playback_rate ≈ 1.0 时，target_frames 不应超过 trimmed 长度，
    // 避免前端 sourceEndSec 超出源文件实际时长导致曲线被不合理拉伸。
    let rate_near_one = (playback_rate - 1.0).abs() <= 0.01;
    let target_frames = if !loop_enabled
        && rate_near_one
        && target_frames > trimmed.len()
        && !trimmed.is_empty()
    {
        crate::log_limiter::emit_limited_key(
                log::Level::Debug,
                "pitch.trim.clamp",
                format_args!(
                    "[pitch:trim] CLAMP: target_frames {} > trimmed {} (rate≈1), clamping to trimmed.len()",
                    target_frames,
                    trimmed.len(),
                ),
            );
        trimmed.len()
    } else {
        target_frames
    };

    // 【为什么必须在这里校验比例】`trimmed.len() / target_frames` 就是**时间伸缩比**：
    // 窗口里有多少源帧、时间线上要铺多少帧，两者的商必须等于 `rate`。任何系统性偏差
    // 都以"音高对了、时长差一截"的形式出现 —— 耳朵很难定位，而一个数就能证明。
    // 实测现场出现过 8.8% 的偏差（`rate=0.92` 而窗口却按正放算），当时日志里每一行
    // 都"正常"，没有任何一处说这两个数对不上。
    if !loop_enabled && !trimmed.is_empty() {
        let expected = target_frames as f64 * rate;
        let delta = trimmed.len() as f64 - expected;
        if delta.abs() > 1.0 {
            crate::log_limiter::emit_limited_key(
                log::Level::Debug,
                "pitch.trim.mismatch",
                format_args!(
                    "[pitch:trim] MISMATCH: trimmed={} target_frames={} rate={:.6}                      expected_trimmed={:.1} delta={:.1} (窗口帧数与时间伸缩比对不上)",
                    trimmed.len(),
                    target_frames,
                    rate,
                    expected,
                    delta,
                ),
            );
        }
    }
    // 【为什么不是 warn】这条是逐 clip、逐渲染趟都触发的追踪探针，不是异常：
    // 走 warn 会让默认日志级别下每次渲染都格式化 8 个值并刷屏。上面的 CLAMP /
    // MISMATCH 才是真异常（保留 warn）；这条降为热路径调试日志。
    log::trace!(
        "[pitch:trim] src_start={:.3}s src_end={:.3}s rate={:.2} tl_len={:.3}s \
         full_midi_len={} trimmed=[{}..{}]={} → target_frames={}",
        source_start_sec,
        source_end_sec,
        playback_rate,
        clip_timeline_len_sec,
        full_midi.len(),
        src_start_frame,
        src_end_frame,
        trimmed.len(),
        target_frames,
    );

    resample_curve_linear(trimmed, target_frames)
}

/// 非 Loop **消费窗口 → clip 时间线帧曲线**（带静音的窗口映射）。
///
/// 输出长度恒为 `target_frames`；输出帧 `i` 对应源坐标
/// `win_start_sec + i·rate`（消费自窗口起点开始），源坐标落在
/// `[0, win_end_frame)` 之外（媒体前导/尾部越界区）输出 0 —— 与音频
/// 渲染的静音表达逐帧一致。
///
/// 窗口完全在媒体域内时无需走此路径（保留既有线性重采样管线）；
/// 倒放由调用方先以重定向窗口 `[se−len·r, se]` 调用、再整体翻转输出
/// （翻转后前导/尾部静音自动互换到正确一侧）。
pub fn assemble_nonloop_pitch_from_window(
    full_midi: &[f32],
    fp: f64,
    win_start_sec: f64,
    win_end_sec: f64,
    rate: f64,
    target_frames: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; target_frames];
    if target_frames == 0 {
        return out;
    }
    let win_start_frame_f = (win_start_sec * 1000.0) / fp;
    // 【必须同时钳到曲线长度】窗口终点可以合法地越过缓存末端（编辑器允许把
    // Clip 无界延伸出媒体之外，那段应当是静音）。此前的判定只比较
    // `idx >= win_end_frame`，于是在"窗口越界 + 索引落在 win_end 与缓存末端
    // 之间"时直接越界索引 —— 曲线上限必须参与判定，否则这是一个必然 panic
    // （release 下 panic=abort，表现为整个应用崩溃）。
    //
    // 历史：音高路径靠调用方的 `window_crosses_media` 预判掩盖了大部分场景，
    // 但只要窗口终点超过缓存长度且曲线比 win_end 短就会触发；DYN 的电平曲线
    // 长度与音高帧数未必逐帧一致，因此这条路径被高频命中。
    //
    // 【上界必须是**未取整**的窗口终点】消费窗口是 `[win_start, win_end)`，输出
    // 第 target−1 个采样对应的源坐标仍然 < win_end；若先 `round(win_end)` 再比较，
    // 小数部分 < 0.5 时会把**最后一个合法采样**判成越界而清零 —— 表现是 Clip
    // 末尾缺一帧（5 ms，放大后约 17 px），正好落在用户盯着看的尾部。
    let win_end_limit = ((win_end_sec * 1000.0) / fp).min(full_midi.len() as f64);
    // 消费方向：时间线帧 i 直接对应源坐标 win_start + i·rate（消费自窗口
    // 起点开始）；窗口起点在媒体起点之前的部分自然落为前导静音。
    for (i, slot) in out.iter_mut().enumerate() {
        let src_f = win_start_frame_f + i as f64 * rate;
        let idx = src_f.round() as i64;
        if idx < 0 || (idx as f64) >= win_end_limit {
            continue; // 媒体域外 → 静音
        }
        *slot = full_midi[idx as usize];
    }
    out
}

/// 使指定 clip 的 pitch MIDI 缓存失效（例如源文件变化后调用）。
/// 以 clip 所对应的 content_hash 为 key 删除缓存，影响所有共享该源文件的 clip。
/// 下次 `schedule_clip_pitch_jobs` 时会重新提交检测任务。
pub fn invalidate_clip_pitch_cache(clip: &Clip) {
    let Some(ck) = clip_pitch_key(clip, 5.0) else {
        return;
    };
    let mut cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
    cache.pop(&ck.key);
}

/// 清除指定 clip 对应源文件的 inflight 标记。
/// 当拉伸完成（handle_stretch_ready）后调用，确保后续的
/// schedule_clip_pitch_jobs 不会因为残留的 inflight 标记而跳过该 clip。
pub fn clear_clip_inflight(clip: &Clip) {
    let Some(ck) = clip_pitch_key(clip, 5.0) else {
        return;
    };
    let mut set = global_inflight().lock().unwrap_or_else(|e| e.into_inner());
    set.remove(&ck.key);
}

pub fn get_clips_for_root<'a>(tl: &'a TimelineState, root_track_id: &str) -> Vec<&'a Clip> {
    let mut out: Vec<&'a Clip> = tl
        .clips
        .iter()
        .filter(|c| tl.resolve_root_track_id(&c.track_id).as_deref() == Some(root_track_id))
        .collect();
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

#[cfg(test)]
mod tests {
    use super::{
        align_to_level_grid, analyze_whole_source, assemble_nonloop_pitch_from_window,
        cached_pitch_bytes, clip_pitch_cache_budget_bytes, clip_pitch_cache_entry_limit,
        clip_pitch_cache_max_entries, clip_pitch_key, compute_frame_levels,
        dyn_needs_level_analysis, dyn_panel_open_roots, global_cache, invalidate_content_token,
        note_content_generation, store_clip_pitch_cache, trim_and_resample_midi, CachedClipPitch,
        UNBOUNDED_ENTRY_CAPACITY,
    };
    use crate::state::{Clip, ClipContentIdentity};

    fn key_clip(source_path: Option<&str>, identity: Option<ClipContentIdentity>) -> Clip {
        let mut clip: Clip = serde_json::from_value(serde_json::json!({
            "id": "clip-a",
            "track_id": "root",
            "name": "clip-a",
            "start_sec": 0.0,
            "length_sec": 4.0,
            "source_path": source_path,
        }))
        .expect("clip fixture");
        clip.content_identity = identity;
        clip
    }

    /// **同一个内容在任何视图里都必须算出同一个键。**
    ///
    /// 【为什么这是本轮最核心的一条】内容键此前由调用方各自从 `Clip` 上现读
    /// `source_path` / `content_id` / `source_file_fingerprint` 拼出来，而这三个字段
    /// 是视图相关的：编辑器/分析视图的 `source_path` 是物化分析副本的文件路径，
    /// 渲染视图的 `source_path` 是 ARA 源的 persistentID（不是路径）。于是同一份素材
    /// 算出两个键，缓存只有一个槽位 —— 分析写进键 A、渲染拿键 B 去读，
    /// 现场表现就是每条 Clip 每一轮 `f0=0`、参数线画好了声音不变。
    #[test]
    fn the_same_content_yields_one_key_from_every_view() {
        let identity = ClipContentIdentity::for_ara_source("source-1");
        // 文档视图：源是物化分析副本，几何是工程位置。
        let document = key_clip(
            Some("C:/pcm/hfs-ui-1-1-/sources/source-aaa.wav"),
            Some(identity.clone()),
        );
        // 渲染视图：同一个内容，但源字段是 ARA 的 persistentID，且几何被置成局部零点。
        let mut render = key_clip(Some("source-1"), Some(identity));
        render.start_sec = 0.0;
        render.length_sec = document.length_sec;

        let a = clip_pitch_key(&document, 5.0).expect("document key");
        let b = clip_pitch_key(&render, 5.0).expect("render key");
        assert_eq!(a.key, b.key, "同一个内容在两个视图里必须命中同一个缓存槽位");

        // 视图改得动的那些字段一个都不参与键：换路径、换指纹、换几何，键不变。
        let mut rewritten = document.clone();
        rewritten.source_path = Some("D:/elsewhere/source-bbb.wav".into());
        rewritten.source_file_fingerprint = Some(0xDEAD_BEEF);
        rewritten.source_file_mtime = Some(1);
        rewritten.source_file_size = Some(2);
        rewritten.start_sec = 12.5;
        rewritten.length_sec = 0.75;
        rewritten.playback_rate = 0.5;
        assert_eq!(
            clip_pitch_key(&rewritten, 5.0).expect("key").key,
            a.key,
            "视图可以改写路径 / 几何，但不许改写内容身份"
        );
    }

    /// 发布方推进代次 ⇒ 键必须变（否则"换了素材还是旧参数线"）。
    #[test]
    fn a_published_generation_change_changes_the_key() {
        let clip = key_clip(
            Some("s"),
            Some(ClipContentIdentity::for_ara_source("gen-a")),
        );
        let before = clip_pitch_key(&clip, 5.0).expect("before");
        note_content_generation("ara://gen-a", 1);
        let after = clip_pitch_key(&clip, 5.0).expect("after");
        assert_ne!(before.key, after.key, "内容换代必须换键");
        // 【两个视图同时变】代次住在进程级注册表里，所以渲染视图不需要"知道"这次换代
        // —— 它算的是同一个键。这正是本轮要的结构。
        let render_view = {
            let mut other = clip.clone();
            other.source_path = Some("ara://gen-a".into());
            other.start_sec = 0.0;
            other
        };
        assert_eq!(
            clip_pitch_key(&render_view, 5.0).expect("render").key,
            after.key,
            "换代之后两个视图仍然必须算出同一个键"
        );

        // 不同令牌同样是不同内容。
        let c = clip_pitch_key(
            &key_clip(
                Some("s"),
                Some(ClipContentIdentity::for_ara_source("gen-b")),
            ),
            5.0,
        )
        .expect("c");
        assert_ne!(after.key, c.key, "内容身份不同就是不同的内容");

        // 帧周期参与键：两条不同帧率的曲线不能互相冒充。
        let d = clip_pitch_key(&clip, 10.0).expect("d");
        assert_ne!(after.key, d.key, "帧周期不同必须换键");
    }

    /// 内容换代必须**同时**逐出旧条目 —— 否则旧结果继续占着槽位与字节预算。
    #[test]
    fn a_content_generation_change_evicts_the_old_entry() {
        let clip = key_clip(
            Some("s"),
            Some(ClipContentIdentity::for_ara_source("evict-a")),
        );
        let key = clip_pitch_key(&clip, 5.0).expect("key");
        store_clip_pitch_cache(CachedClipPitch {
            key: key.key.clone(),
            midi: vec![60.0; 4],
            level: vec![0.5; 4],
        });
        assert!(global_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&key.key));
        invalidate_content_token("ara://evict-a");
        assert!(!global_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&key.key));
    }

    /// 没有任何媒体引用的 clip 不产生键（它本来就是一条占位）。
    #[test]
    fn a_clip_without_any_media_reference_has_no_key() {
        assert!(clip_pitch_key(&key_clip(None, None), 5.0).is_none());
    }

    /// 发布方漏给身份时按媒体引用兜底 —— 老工程 / 外部拖入不得因此失去参数线。
    #[test]
    fn a_clip_without_a_published_identity_falls_back_to_its_media_reference() {
        let key = clip_pitch_key(&key_clip(Some("C:/music/a.wav"), None), 5.0).expect("key");
        let explicit = clip_pitch_key(
            &key_clip(
                Some("C:/music/a.wav"),
                Some(ClipContentIdentity::for_file("C:/music/a.wav")),
            ),
            5.0,
        )
        .expect("explicit");
        assert_eq!(key.key, explicit.key, "兜底身份必须与显式身份同构");
    }

    /// 0 长度的 clip 没有可分析的帧，键必须缺席（调度侧据此跳过）。
    #[test]
    fn a_zero_length_clip_has_no_key() {
        let mut clip = key_clip(Some("s"), Some(ClipContentIdentity::for_ara_source("s")));
        clip.length_sec = 0.0;
        assert!(clip_pitch_key(&clip, 5.0).is_none());
    }

    /// 真实文件按路径区分（同一路径换内容由代次回答，见上面的换代用例）。
    #[test]
    fn a_file_identity_is_keyed_by_path() {
        let a = ClipContentIdentity::for_file("C:/music/Vocal-1-2.wav");
        let b = ClipContentIdentity::for_file("C:/other/Vocal-1-2.wav");
        assert_ne!(a.token(), b.token(), "真实文件按完整路径区分");
    }

    /// Loop + 媒体时长未知 + 环绕窗口（start > end，split 产生）：
    /// 不得落入"空窗口"提前返回 —— 退化为整条缓存曲线回绕，输出非空
    /// 且相位与逐帧 floor_mod 参考一致。
    #[test]
    fn loop_wrapped_window_without_media_duration_does_not_collapse_to_empty() {
        // 环绕窗口 [3.5, 3.0)（start > end），缓存曲线 100 帧（1s @10ms）。
        let full: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let out = trim_and_resample_midi(
            &full, 10.0, 3.5,  // source_start_sec（> end）
            3.0,  // source_end_sec
            1.0,  // playback_rate
            2.0,  // clip_timeline_len_sec → target = 200 帧
            true, // loop_enabled
            None, // 媒体时长未知
            false,
        );
        assert_eq!(out.len(), 200, "curve must cover the clip length");
        assert!(out.iter().any(|&v| v > 0.0), "curve must not be empty");

        // 与逐帧 floor_mod 参考对拍：idx = floor_mod(anchor + i, N)。
        let anchor = ((3.5f64 * 1000.0) / 10.0).round() as i64; // 350
        for (i, v) in out.iter().enumerate() {
            let expect = full[(anchor + i as i64).rem_euclid(100) as usize];
            assert!((v - expect).abs() < 1e-6, "frame {i}: {v} != {expect}");
        }
    }

    /// Loop + 已知媒体时长：逐帧 floor_mod(anchor ± round(i·rate), N)
    /// 映射正确（正放），且长度等于 clip 时间线帧数。
    #[test]
    fn loop_with_media_duration_maps_per_frame_floor_mod() {
        // 媒体 1s（100 帧 @10ms），锚点 -0.25s（负值环绕到尾部一侧）。
        let full: Vec<f32> = (0..100).map(|i| (i * 7) as f32 % 13.0).collect();
        let out = trim_and_resample_midi(&full, 10.0, -0.25, 1.0, 1.0, 1.5, true, Some(1.0), false);
        assert_eq!(out.len(), 150);
        let anchor = ((-0.25f64 * 1000.0) / 10.0).round() as i64; // -25
        for (i, v) in out.iter().enumerate() {
            let idx = (anchor + i as i64).rem_euclid(100);
            assert!((v - full[idx as usize]).abs() < 1e-6, "frame {i}");
        }
    }

    /// ★ 时间栅格不得有累积漂移（"检测值比真实值左偏 0.07 s"的回归）。
    ///
    /// 故障形态：若把 hop 先取整再累加（`round(220.5) = 221`），每帧多走 0.5
    /// 样本 → 2.27 ms/s 的累积漂移：30 s 处已偏 68 ms、31 s 处偏 70 ms，
    /// 与真实音频逐帧错位，且误差随时间**线性增长**（越长的素材越明显）。
    ///
    /// 判据：把一个短脉冲放在已知的时间位置，检测到的能量峰值必须落在对应
    /// 的帧上（±1 帧容差），而不是随位置越远偏得越多。
    #[test]
    fn frame_levels_time_grid_has_no_cumulative_drift() {
        let sr = 44_100u32;
        let fp = 5.0f64;
        let total_sec = 40.0;
        let n = (total_sec * sr as f64) as usize;
        let mut mono = vec![0.0f32; n];

        // 在 5 s / 20 s / 35 s 三处各放一个 10 ms 的满量程脉冲。
        let pulses = [5.0f64, 20.0, 35.0];
        for &t in &pulses {
            let start = (t * sr as f64) as usize;
            for s in &mut mono[start..start + 441] {
                *s = 1.0;
            }
        }

        let levels = compute_frame_levels(&mono, sr, fp);
        let expect_frames = (total_sec * 1000.0 / fp) as usize;
        assert_eq!(levels.len(), expect_frames, "帧数应等于时长/帧周期");

        let mut offsets: Vec<f64> = Vec::new();
        for &t in &pulses {
            let expect = t * 1000.0 / fp; // 例：5 s → 帧 1000
                                          // 电平重心（在期望帧附近的窗口内按电平加权）。
                                          //
                                          // 不能用"取最大值的那一帧"：20 ms 的窗比 5 ms 的帧宽，脉冲会在
                                          // 相邻若干帧上形成平顶，argmax 只能反映遍历顺序，不能反映栅格。
                                          // 重心是对称窗口下的无偏估计，且**若栅格有累积漂移，重心偏移会
                                          // 随 t 线性增长** —— 这正是要钉住的性质。
            let lo = ((expect - 8.0).max(0.0)) as usize;
            let hi = ((expect + 8.0) as usize).min(levels.len() - 1);
            let mut wsum = 0.0f64;
            let mut wacc = 0.0f64;
            for i in lo..=hi {
                let w = levels[i] as f64;
                wsum += w;
                wacc += w * i as f64;
            }
            assert!(wsum > 0.0, "{t}s 处未检测到能量");
            let centroid = wacc / wsum;
            let offset = centroid - expect;
            offsets.push(offset);
            // 该帧附近必须接近满量程（脉冲未落进窗缝）。
            let peak = levels[lo..=hi].iter().cloned().fold(0.0f32, f32::max);
            assert!(peak > 0.9, "{t}s 处脉冲被摊薄：{peak}");
        }

        // 判据：三个相距很远的时间点上，重心偏移必须**彼此一致**。
        // 有累积漂移时（旧实现 2.27 ms/s），5 s 与 35 s 的偏移会相差约
        // 30 s × 2.27 ms/s / 5 ms ≈ 13.6 帧 —— 远超下面的容差。
        let min_off = offsets.iter().cloned().fold(f64::MAX, f64::min);
        let max_off = offsets.iter().cloned().fold(f64::MIN, f64::max);
        assert!(
            max_off - min_off <= 1.0,
            "栅格存在累积漂移：各处重心偏移不一致 {:?}（极差 {} 帧）",
            offsets,
            max_off - min_off
        );
        // 且偏移本身是常数级的（帧中心的半帧语义），不是随距离增长的量。
        assert!(
            min_off.abs() <= 2.0 && max_off.abs() <= 2.0,
            "重心偏移过大：{:?}",
            offsets
        );
    }

    /// ★ 电平口径是**峰值**且锚点为满量程（0 dBFS = 1.0）。
    ///
    /// 与波形显示（`max|x|` 包络）同口径，虚线基线才贴着未编辑的波形走。
    /// RMS 口径会让同样的信号只得到 1/√2 ≈ 0.707 —— 虚线与波形永远差 3 dB。
    #[test]
    fn frame_levels_are_full_scale_peak() {
        let sr = 48_000u32;
        let fp = 5.0f64;
        // 稳态满量程正弦（±1）→ 峰值口径应读到 1.0，而非 RMS 的 0.707。
        let n = 4800; // 0.1 s
        let mono: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / sr as f64).sin() as f32)
            .collect();
        let levels = compute_frame_levels(&mono, sr, fp);
        assert!(!levels.is_empty());
        // 末尾帧窗口收缩，取中间帧判定。
        let mid = levels.len() / 2;
        assert!(
            (levels[mid] - 1.0).abs() < 0.02,
            "满量程正弦的峰值电平应≈1.0，实测 {}（RMS 口径会得到 0.707）",
            levels[mid]
        );

        // 半幅（−6 dB）正弦 → 0.5。
        let half: Vec<f32> = mono.iter().map(|v| v * 0.5).collect();
        let levels = compute_frame_levels(&half, sr, fp);
        let mid = levels.len() / 2;
        assert!(
            (levels[mid] - 0.5).abs() < 0.02,
            "半幅应≈0.5，实测 {}",
            levels[mid]
        );

        // 静音 → 0。
        let silence = vec![0.0f32; n];
        let levels = compute_frame_levels(&silence, sr, fp);
        assert!(levels.iter().all(|&v| v == 0.0));
    }

    /// 窗口终点越过缓存末端（编辑器允许把 Clip 延伸出媒体之外）时不得越界。
    ///
    /// 这是 DYN 原声电平曲线路径上真实发生过的崩溃：`win_end_frame` 只按窗口
    /// 秒数计算，一旦它大于曲线长度，`full[idx]` 就越界 panic（release 下
    /// `panic = "abort"`，表现为整个应用崩溃）。越界部分必须是静音（0）。
    #[test]
    fn window_end_beyond_curve_length_is_silence_not_panic() {
        // 曲线 400 帧（4s @10ms），窗口取到 5.2s → 越界 120 帧。
        let full: Vec<f32> = vec![1.0f32; 400];
        let out = assemble_nonloop_pitch_from_window(&full, 10.0, 0.0, 5.2, 1.0, 600);
        assert_eq!(out.len(), 600);
        for (i, v) in out.iter().enumerate() {
            if i < 400 {
                assert!((v - 1.0).abs() < 1e-6, "帧 {i} 应在媒体域内");
            } else {
                assert_eq!(*v, 0.0, "帧 {i} 越界应为静音");
            }
        }
    }

    /// 窗口终点甚至早于曲线末端时，也不得读取到窗口之外的部分。
    #[test]
    fn window_end_clamps_to_curve_length_when_window_is_shorter() {
        let full: Vec<f32> = vec![2.0f32; 400];
        let out = assemble_nonloop_pitch_from_window(&full, 10.0, 0.0, 1.0, 1.0, 200);
        assert_eq!(out.len(), 200);
        // 窗口 1s = 100 帧，其后应为静音。
        for (i, v) in out.iter().enumerate() {
            let expected = if i < 100 { 2.0 } else { 0.0 };
            assert!((v - expected).abs() < 1e-6, "帧 {i}");
        }
    }

    /// **emit 的曲线必须与 `pv.orig` 的逐帧点映射一致。**
    ///
    /// 回归护栏：`trim_and_resample_midi` 在 rate≈1 时曾按 `round(se/fp)` 切右端，
    /// 得到 `target_frames ± 1` 帧的切片，随后 `resample_curve_linear` 把**整条
    /// 曲线**线性缩放一帧 —— 曲线相对 `pv.orig`（`assemble_nonloop_pitch_from_window`
    /// 的逐帧点映射）沿 Clip 逐渐漂移，越到末尾偏得越多。放大到 0.5 s 视口时是
    /// 肉眼可见的 8~10 px 错位，用户只会怀疑自己操作错了。
    ///
    /// 覆盖 0 ~ 4.9 ms 的亚帧相位 × 多种非整帧长度：约有四分之一的组合在修复前
    /// 会差一帧，因此这组用例不是"看起来严格"，而是真的能抓住回归。
    #[test]
    fn rate_one_slice_matches_the_point_mapping_of_pv_orig() {
        let fp = 5.0f64;
        // 斜坡曲线：任何平移 / 缩放都会改变取值，逐帧相等才有意义。
        let full: Vec<f32> = (0..4000).map(|i| 40.0 + (i as f32) * 0.01).collect();
        let lengths_ms = [102.0f64, 250.0, 500.0, 1007.0, 1234.5, 2000.0];
        let mut checked = 0usize;
        for phase_idx in 0..50 {
            let phase_ms = phase_idx as f64 / 10.0;
            let start_sec = 1.0 + phase_ms / 1000.0;
            for len_ms in lengths_ms {
                let len_sec = len_ms / 1000.0;
                let target_frames = ((len_sec * 1000.0) / fp).round().max(1.0) as usize;
                let emitted = trim_and_resample_midi(
                    &full,
                    fp,
                    start_sec,
                    start_sec + len_sec,
                    1.0,
                    len_sec,
                    false,
                    None,
                    false,
                );
                assert_eq!(
                    emitted.len(),
                    target_frames,
                    "phase={phase_ms}ms len={len_ms}ms: 输出帧数必须等于时间线帧数"
                );
                let composite = assemble_nonloop_pitch_from_window(
                    &full,
                    fp,
                    start_sec,
                    start_sec + len_sec,
                    1.0,
                    target_frames,
                );
                assert_eq!(
                    emitted, composite,
                    "phase={phase_ms}ms len={len_ms}ms: emit 与 pv.orig 的点映射不一致"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 300);
    }

    /// **根不变量：Clip 源音高曲线与 `pv.orig` 在同一条 Clip 上逐帧相等。**
    ///
    /// 上面那条钉的是共享原语，这条钉的是真正的两个消费者：
    /// - `emit_clip_pitch_data_for_clip` → `trim_and_resample_midi`；
    /// - `assemble_pitch_orig_from_cache` → `assemble_nonloop_pitch_from_window`。
    ///
    /// 参数编辑器里两条线画在同一个工程帧网格上，所以"逐帧相等"就等于"逐像素重合"。
    #[test]
    fn emitted_clip_curve_matches_the_composite_baseline() {
        use crate::pitch_analysis::schedule::assemble_pitch_orig_from_cache;

        let fp = 5.0f64;
        let full: Vec<f32> = (0..4000).map(|i| 40.0 + (i as f32) * 0.01).collect();

        let mut tl = crate::state::TimelineState::default();
        tl.project_sec = 10.0;
        let root = tl.add_track(Some("root".to_string()), None, None);

        // 1.0005 s（亚帧相位 0.5 ms）+ 0.102 s（非整帧长度）——修复前这一组会
        // 切出 21 帧再压回 20 帧，整条曲线被缩放 1 帧。
        let mut clip: crate::state::Clip = serde_json::from_value(serde_json::json!({
            "id": "clip-emit-vs-composite",
            "track_id": root,
            "name": "clip-emit-vs-composite",
            "start_sec": 1.0005,
            "length_sec": 0.102,
            "source_path": "D:/virtual/emit-vs-composite.wav",
        }))
        .expect("clip fixture");
        clip.source_start_sec = 1.0;
        clip.source_end_sec = 3.0;
        tl.clips.push(clip.clone());

        let key = clip_pitch_key(&clip, fp).expect("pitch key").key;
        store_clip_pitch_cache(CachedClipPitch {
            key,
            midi: full.clone(),
            level: Vec::new(),
        });

        let (composite, _, _) = assemble_pitch_orig_from_cache(&tl, &root).expect("composite");
        let emitted = trim_and_resample_midi(&full, fp, 1.0, 3.0, 1.0, 0.102, false, None, false);
        let start_frame = ((1.0005f64 * 1000.0) / fp).round() as usize;
        assert_eq!(start_frame, 200);
        assert_eq!(emitted.len(), 20);
        assert_eq!(
            &composite[start_frame..start_frame + emitted.len()],
            &emitted[..],
            "Clip 源音高曲线与 pv.orig 在同一 Clip 上必须逐帧相等"
        );
    }

    /// 动态（DYN）的电平分析**不得**依赖 `compose_enabled`。
    ///
    /// 回归护栏：动态是混音级参数，与"是否启用合成"无关。此前把分析挂在
    /// pitch 的调度条件上（受 compose 门控），导致未开启合成的轨道永远拿不到
    /// 原声电平 —— 虚线基线与 dB 波形都是空的。
    #[test]
    fn dyn_level_analysis_is_independent_of_compose_enabled() {
        use crate::renderer::common_params::DYN_PARAM_ID;

        let mut tl = crate::state::TimelineState::default();
        let root_id = tl.add_track(Some("root".to_string()), None, None);
        // 明确关闭合成：这条断言就是本测试的全部意义。
        if let Some(t) = tl.tracks.iter_mut().find(|t| t.id == root_id) {
            t.compose_enabled = false;
        }

        let mut entry = crate::state::TrackParamsState::default();

        // 1) 还没画任何 dyn 线、面板也没打开 → 不需要分析。
        tl.params_by_root_track
            .insert("root".to_string(), entry.clone());
        assert!(
            !dyn_needs_level_analysis(&tl, "root"),
            "无曲线且面板未打开时不应触发分析"
        );

        // 2) 用户画了真实目标值 → 需要分析（即便 compose 关闭）。
        entry
            .extra_curves
            .insert(DYN_PARAM_ID.to_string(), vec![1.0f32, 0.5, 2.0]);
        tl.params_by_root_track
            .insert("root".to_string(), entry.clone());
        assert!(
            dyn_needs_level_analysis(&tl, "root"),
            "compose 关闭但用户画了 dyn 时仍必须分析"
        );

        // 3) 只有哨兵帧（−1 = 沿用原声）且面板没打开 → 不需要分析
        //    （用户既没画过线，也没在看这个面板）。
        let sentinel_only = crate::renderer::common_params::DYN_FOLLOW_ORIG;
        entry
            .extra_curves
            .insert(DYN_PARAM_ID.to_string(), vec![sentinel_only; 8]);
        tl.params_by_root_track
            .insert("root".to_string(), entry.clone());
        assert!(
            !dyn_needs_level_analysis(&tl, "root"),
            "只有哨兵帧且面板未打开时不必分析"
        );

        // 4) 面板打开（前端登记）→ 必须分析，哪怕一个点都还没画。
        //    这是虚线基线与 dB 波形能在切到动态面板后立刻显示的前提。
        {
            let mut roots = dyn_panel_open_roots()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            roots.insert("root".to_string());
        }
        assert!(
            dyn_needs_level_analysis(&tl, "root"),
            "面板已打开时必须分析，否则基线/波形永远是空的"
        );
        // 清理，避免污染同进程内的其它测试。
        {
            let mut roots = dyn_panel_open_roots()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            roots.remove("root");
        }
        assert!(
            !dyn_needs_level_analysis(&tl, "root"),
            "面板关闭后应停止分析"
        );
    }

    // ── Phase 3：结果缓存的字节预算 / 容量接线 ─────────────────────────────

    /// 条目权重必须同时计入音高与电平两份曲线 —— 只算一份会让字节预算低估一半，
    /// 长素材下预算形同虚设。
    #[test]
    fn cache_entry_weight_counts_both_curves() {
        let entry = CachedClipPitch {
            key: "abcdefgh".to_string(),
            midi: vec![0.0; 100],
            level: vec![0.0; 50],
        };
        assert_eq!(cached_pitch_bytes(&entry), (150 * 4) + 8);
    }

    /// 字节预算必须是一个有限的、远小于 PCM 预算的值 —— 无限预算等于没有预算，
    /// 而接近 PCM 预算又会让音高曲线挤掉真正的大头（渲染 PCM）。
    #[test]
    fn cache_budget_is_bounded_and_below_the_pcm_budget() {
        let pitch_budget = clip_pitch_cache_budget_bytes();
        let pcm_budget = crate::byte_budget_cache::env_cache_budget_bytes();
        assert!(pitch_budget >= 1024 * 1024, "budget unexpectedly tiny");
        assert!(
            pitch_budget < pcm_budget / 2,
            "pitch budget {pitch_budget} should be a small fraction of the PCM budget {pcm_budget}"
        );
    }

    /// `HIFISHIFTER_CLIP_PITCH_CACHE_MAX_ENTRIES=0` 的语义是"不限条目数"，对外
    /// 汇报应体现为 `None` 而不是一个巨大的魔数。
    #[test]
    fn entry_limit_reports_none_for_the_unbounded_sentinel() {
        match clip_pitch_cache_entry_limit() {
            Some(cap) => assert!(cap < UNBOUNDED_ENTRY_CAPACITY),
            None => assert!(clip_pitch_cache_max_entries() >= UNBOUNDED_ENTRY_CAPACITY),
        }
    }

    /// 缓存实例必须真的带上字节预算（而不是一个无穷大值）。
    #[test]
    fn global_cache_is_wired_to_a_byte_budget() {
        let cache = global_cache().lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(cache.budget_bytes(), clip_pitch_cache_budget_bytes());
    }

    /// 逃生阀覆盖：`HIFISHIFTER_PITCH_CHUNK_SEC=0` 会切到一次性整份路径
    /// （`analyze_whole_source`）。该分支默认不被任何测试执行 —— 一旦腐化，只有
    /// 用户手动改环境变量才会暴露，因此这里用一个真实 WAV 走通它。
    #[test]
    fn whole_source_fallback_analyses_a_real_wav() {
        let sr = 44_100u32;
        let dir = std::env::temp_dir().join(format!("hifi-whole-src-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("tone.wav");

        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: sr,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::create(&path, spec).expect("create wav");
            // 0.5 s 440 Hz 正弦，左右相同。
            for i in 0..(sr as usize / 2) {
                let t = i as f32 / sr as f32;
                let v =
                    (0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin() * i16::MAX as f32) as i16;
                writer.write_sample(v).expect("write L");
                writer.write_sample(v).expect("write R");
            }
            writer.finalize().expect("finalize wav");
        }

        let (f0, level) =
            analyze_whole_source(&path, sr, 5.0, false).expect("whole-source analysis failed");
        // want_pitch=false 时不应触碰检测器（FCPE 缺失的环境下也要能跑）。
        assert!(f0.is_empty(), "want_pitch=false must not run the detector");
        // 0.5 s @ 5 ms 帧 → 100 帧。
        assert_eq!(level.len(), 100, "unexpected level frame count");
        // 满量程 0.5 的正弦：峰值电平应落在 0.5 附近。
        let peak = level.iter().copied().fold(0.0f32, f32::max);
        assert!(
            (peak - 0.5).abs() < 0.05,
            "peak level {peak} is not near the expected 0.5"
        );

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// **f0 与电平必须落在同一个帧网格上。**
    ///
    /// 【为什么这条必须存在】现场日志里 `analysis done, has_data=true, f0_frames=66479,
    /// level_frames=66480` —— 同一次分析的两个产物差一帧。而下游（trim/resample、组装、
    /// 导出）一律假定它们逐帧对齐：差一帧的表现是同一片段上两条曲线整体错位一格，
    /// 且没有任何报错。
    #[test]
    fn the_f0_grid_is_aligned_to_the_level_grid() {
        // 短一帧：补 0（= 这一帧没有 F0）。
        let mut midi = vec![60.0_f32; 9];
        assert_eq!(align_to_level_grid(&mut midi, 10), Some((9, 10)));
        assert_eq!(midi.len(), 10);
        assert_eq!(
            midi[9], 0.0,
            "补齐的帧必须是 0，不能复制末值（那是编造的音高）"
        );
        assert!(
            midi[..9].iter().all(|value| *value == 60.0),
            "已有帧不得被改写"
        );

        // 长一帧：截断。
        let mut midi = vec![60.0_f32; 11];
        assert_eq!(align_to_level_grid(&mut midi, 10), Some((11, 10)));
        assert_eq!(midi.len(), 10);

        // 本来就对齐 / 没有 f0 ⇒ 一个字段都不动。
        let mut midi = vec![60.0_f32; 10];
        assert_eq!(align_to_level_grid(&mut midi, 10), None);
        let mut empty: Vec<f32> = Vec::new();
        assert_eq!(align_to_level_grid(&mut empty, 10), None);
        assert!(empty.is_empty(), "没有 f0 时不得凭空造一条全零曲线");
    }

    /// **电平的帧数由样本数与帧周期定义**（与 `frame_grid` 同一口径）。
    ///
    /// 【为什么钉它】对齐以电平为准，所以电平的帧数必须是"可验算"的那一个。
    #[test]
    fn the_level_grid_follows_the_sample_count() {
        // 44.1 kHz + 5 ms ⇒ 每帧 220.5 样本；1 s = 44100 样本 ⇒ ceil(200) = 200 帧。
        let mono = vec![0.1_f32; 44_100];
        let levels = compute_frame_levels(&mono, 44_100, 5.0);
        assert_eq!(levels.len(), 200);
        // 再加 1 个样本 ⇒ 201 帧：多出来的那个样本落在第 201 帧的窗口里。
        // （"不足一帧的尾巴被最后一帧覆盖"只发生在**同一帧内**；跨过帧边界就必须多一帧，
        // 否则最后那点音频会被静默丢掉。）
        let mono = vec![0.1_f32; 44_101];
        assert_eq!(compute_frame_levels(&mono, 44_100, 5.0).len(), 201);
    }
}

/// Warm the content cache on an isolated draft, without live timeline locks.
///
/// The MCP query path works on a cloned draft: this is the synchronous
/// cache-to-root step that lets a following `get_param_frames` see the
/// published `pitch_orig` without waiting for the engine worker.
pub fn prepare_draft_pitch(tl: &mut TimelineState, root: &str) -> bool {
    let fp = tl.frame_period_ms();
    let key = crate::pitch_analysis::build_root_pitch_key(tl, root);
    let layout = crate::pitch_analysis::build_root_pitch_layout_key(tl, root);
    if tl.params_by_root_track.get(root).is_some_and(|p| {
        p.pitch_orig_key.as_deref() == Some(key.as_str())
            && p.pitch_layout_key.as_deref() == Some(layout.as_str())
    }) {
        return true;
    }
    let generation = current_pitch_generation();
    for clip in crate::pitch_analysis::pitch_source_projection(tl, root) {
        let Some(ck) = clip_pitch_cache_key(clip, fp) else {
            continue;
        };
        if global_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&ck)
            .is_some_and(|v| !v.midi.is_empty())
        {
            continue;
        }
        let Some(a) = analyze_clip_pitch_and_level_cancellable(clip, fp, &|| {
            current_pitch_generation() != generation
        }) else {
            continue;
        };
        if generation != current_pitch_generation() {
            return false;
        }
        if !a.midi.is_empty() {
            store_clip_pitch_cache(CachedClipPitch {
                key: ck,
                midi: a.midi,
                level: a.level,
            });
        }
    }
    let Some(assembly) = crate::editor::pitch_ledger::assemble(tl, root) else {
        return false;
    };
    if !assembly.all_cache_hit {
        return false;
    }
    tl.ensure_params_for_root(root);
    if let Some(p) = tl.params_by_root_track.get_mut(root) {
        crate::editor::pitch_ledger::apply_assembled_pitch(p, &assembly.baseline);
        p.has_pitch_adjustment_active = assembly.has_pitch_adjustment;
    }
    true
}
