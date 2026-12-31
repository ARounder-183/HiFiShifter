//! 渲染缓存：分块合成缓存键（`compute_param_hash`）、整 clip 预渲染缓存
//! （`RenderedClipCache`）与渲染状态集成。
//!
//! 【已删除：per-segment 合成缓存】`SynthClipCache` / `SynthClipCacheEntry` /
//! `global_synth_clip_cache` 及其 `is_clip_rendered` / `mark_clip_rendering_*`
//! 家族在 2026-10 审查中删除：全仓库从未有过任何**插入方**，`render_with_formant`
//! 里"每段先付一次全段参数哈希 + 全局锁查询一个不可能命中的键"是纯浪费，
//! "命中取左声道"的分支也不可达。真正生效的缓存是 `renderer::hifigan`
//! 的**分块**缓存（`chunk_hash`，按块区间切片）与本文件的 `RenderedClipCache`。
//!
//! # 浮点参数量化（2026-06-30 修复）
//! 在 `compute_rendered_clip_hash` 中, formant_morph 的 f1 / f2 / strength
//! 不再直接按 raw bits 哈希, 而是与 `formant_cache.rs::make_formant_cache_key`
//! 保持一致的量化粒度后再混入哈希:
//! - target_f1_hz / target_f2_hz: 0.1 Hz 步长
//! - strength:                    0.001 步长
//!
//! 原因: 前后端 JSON 往返 / serde 反序列化 / React 状态重建等场景容易让 f64
//! 的 raw bits 在用户感知不到的精度下抖动, 若直接按 bits 哈希会让用户"没改
//! 共振峰参数"的情况下 RenderedClipCache 反复 miss, 表现为"共振峰参数
//! 频繁出现异常的缓存失效"。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::{Mutex, OnceLock};

use crate::pitch_editing::PitchCurvesSnapshot;

// 导入 clip 渲染状态管理器
use crate::byte_budget_cache::ByteBudgetCache;
use crate::clip_rendering_state::{global_clip_rendering_state, ClipRenderingState};

// ─── Clip 渲染状态集成 ──────────────────────────────────────────────────────────
//
// 【已删除的包装家族】`is_clip_rendered` / `is_clip_ready` / `set_clip_rendering_state` /
// `mark_clip_rendering_start` / `mark_clip_rendering_complete` / `mark_clip_rendering_failed`
// 一并移除：它们要么只服务于永不命中的 per-segment 缓存（见文件头），要么在
// 调用方（src-tauri 的 playback.rs）直接经 `global_clip_rendering_state()` 写入后
// 再无调用者。保留 `get_clip_rendering_state`（snapshot.rs 的读数口）。

/// 获取 clip 渲染状态
pub fn get_clip_rendering_state(clip_id: &str) -> Option<ClipRenderingState> {
    let state_manager = global_clip_rendering_state()
        .lock()
        .unwrap_or_else(|e: std::sync::PoisonError<_>| e.into_inner());

    state_manager.get_state(clip_id).map(|info| info.state)
}

// ─── param_hash 计算 ───────────────────────────────────────────────────────────

/// 曲线参数的越界语义是否为 hold-last（`renderer::chain::sample_curve_at_abs_sec`
/// 家族：曲线画到哪，增益保持到哪）。
///
/// 【为什么按参数名判】哈希切片拿到的只有 `(参数名, 曲线)`，越界语义没有随数据
/// 一起传进来。已知的例外只有 `formant_shift_cents`：hifigan 的
/// `formant_shift_fn` 明确用 FallToDefault（越界回 0，与"曲线为空"同语义，
/// 末值不影响越界后的音频）。未知参数按 hold-last 处理是**安全方向** ——
/// 多失效（多一次重合成）永远不会错，漏失效（陈旧渲染命中）才是本仓定义的
/// 最严重缓存缺陷。
fn is_hold_last_curve(param_id: &str) -> bool {
    param_id != "formant_shift_cents"
}

/// 窗口越过曲线末尾时，把 hold-last 曲线的末值混进哈希。
///
/// 【为什么必须有这条】hold-last 曲线在末尾之后**仍以 `curve.last()` 作用于音频**
/// （`sample_curve_linear_beyond`），而切片 `curve[lo..hi]` 在窗口整段越过末尾时
/// 是空的 —— 末值从未进哈希，改末值无法让那些块/整 clip 缓存失效。陈旧命中不只
/// 发生在内存缓存：整 clip 级哈希喂给**磁盘**渲染缓存，坏条目重启后照样命中。
/// FallToDefault 的曲线越界读缺省值、不受末值影响，跳过混入以免无谓失效。
macro_rules! mix_hold_last_tail {
    ($h:expr, $key:expr, $curve:expr, $start_idx:expr, $end_idx:expr) => {
        if $end_idx > $curve.len() && !$curve.is_empty() && is_hold_last_curve($key) {
            let last = $curve[$curve.len() - 1];
            for &b in &last.to_bits().to_le_bytes() {
                $h ^= b as u64;
                $h = $h.wrapping_mul(1099511628211u64);
            }
        }
    };
}

/// 计算 clip 的参数哈希（FNV-1a 64-bit）。
///
/// 输入覆盖：
/// - `clip_id`：clip 唯一标识
/// - `start_frame` / `end_frame`：查询窗口在时间轴上的帧范围
/// - `sr`：采样率
/// - `pitch_edit` 曲线中与窗口时间范围重叠的片段（时间轴绝对索引）
/// - `pitch_orig` 曲线中与窗口时间范围重叠的片段；其索引原点由
///   `pitch_orig_origin_sec` 声明（见下）
/// - `extra_curves`：声码器专属自动化曲线（AutomationCurve 类型）
/// - `extra_params`：声码器专属静态参数（StaticEnum 类型）
///
/// 【`pitch_orig_origin_sec` 为什么必须显式声明】`pitch_orig` 有两套并存的时间
/// 口径：整 clip 渲染键里的 `entry.pitch_orig` 是**时间轴绝对**（索引 0 ↔ 时间轴
/// 0s），而分块推理路径传入的 `ctx.clip_midi` 是 **clip 本地**（索引 0 ↔ clip
/// 起点，见 `build_clip_input_pitch_curve` 与 `clip_midi_at_time` 的本地化读取）。
/// 哈希切片若按绝对索引切一条本地曲线，窗口会整体前移 `clip_start_sec·1000/fp`
/// 个点：clip 越靠后，"哈希覆盖的曲线区间"与"渲染实际读取的区间"错得越远；
/// `clip_start ≥ clip 长度` 时切片甚至恒为空，重跑音高分析不再让任何块失效
/// （陈旧 F0 的音频被当作新渲染写回缓存）。调用方必须声明曲线索引 0 对应的
/// 时间轴秒数，本函数据此换算切片窗口；时间轴绝对曲线传 0。
///
/// 任意参数变化 → hash 变化 → 缓存失效 → 重新合成。
pub fn compute_param_hash<K, V, I>(
    clip_id: &str,
    start_frame: u64,
    end_frame: u64,
    sr: u32,
    channel_index: u16,
    renderer_id: &str,
    curves: &PitchCurvesSnapshot<'_>,
    pitch_orig_origin_sec: f64,
    extra_curves: I,
    extra_params: &std::collections::HashMap<String, f64>,
) -> u64
where
    K: AsRef<str>,
    V: AsRef<[f32]>,
    I: IntoIterator<Item = (K, V)>,
{
    // FNV-1a 64-bit 初始值
    let mut h: u64 = 14695981039346656037u64;

    macro_rules! mix_bytes {
        ($bytes:expr) => {
            for &b in $bytes {
                h ^= b as u64;
                h = h.wrapping_mul(1099511628211u64);
            }
        };
    }

    mix_bytes!(clip_id.as_bytes());
    mix_bytes!(renderer_id.as_bytes());
    mix_bytes!(&start_frame.to_le_bytes());
    mix_bytes!(&end_frame.to_le_bytes());
    mix_bytes!(&sr.to_le_bytes());
    // 混入声道位：逐声道扇出时同一 clip/参数会以不同输入调用多次，
    // 缺少该值会让第二个声道命中第一个声道的缓存（立体声坍缩）。
    mix_bytes!(&channel_index.to_le_bytes());

    // 混入与 clip 时间范围重叠的 pitch_edit 曲线片段
    let fp = curves.frame_period_ms.max(0.1);
    let start_sec = start_frame as f64 / sr.max(1) as f64;
    let end_sec = end_frame as f64 / sr.max(1) as f64;
    let start_idx = ((start_sec * 1000.0) / fp).floor().max(0.0) as usize;
    let end_idx = ((end_sec * 1000.0) / fp).ceil().max(0.0) as usize;

    // `pitch_orig`（源 F0 / clip_midi）同样**按时间范围切片**哈希。
    //
    // 【为什么必须纳入】渲染时 `midi_fn` 在 `pitch_edit` 无编辑处回落到
    // `clip_midi`，所以它参与声码器输入。而重跑音高分析会改 `pitch_orig`
    // 却**保持** `pitch_edit` 不变（用户已编辑的曲线不被覆盖）—— 若不纳入，
    // 该 clip 的推理块会以"参数未变"为由命中用旧 F0 渲染的音频。
    // 切片而非整条，与 `pitch_edit` 同理：保证编辑局部性。
    //
    // 【切片索引必须换算回曲线自己的时间口径】`start_idx`/`end_idx` 是时间轴
    // 绝对索引；`pitch_orig` 的索引 0 位于 `pitch_orig_origin_sec`（clip 本地
    // 曲线时 = clip 起点）。先用原点把窗口平移回曲线本地，再钳制切片 ——
    // 否则哈希覆盖的区间与渲染实际读取的区间整体错位一个 clip 起点
    // （见本函数文档的失效场景）。
    {
        let orig = &curves.pitch_orig;
        let origin = if pitch_orig_origin_sec.is_finite() {
            pitch_orig_origin_sec.max(0.0)
        } else {
            0.0
        };
        let local_lo_sec = (start_sec - origin).max(0.0);
        let local_hi_sec = (end_sec - origin).max(0.0);
        let orig_lo = (((local_lo_sec * 1000.0) / fp).floor().max(0.0) as usize).min(orig.len());
        let orig_hi = (((local_hi_sec * 1000.0) / fp).ceil().max(0.0) as usize).min(orig.len());
        let orig_lo = orig_lo.min(orig_hi);
        for &v in &orig[orig_lo..orig_hi] {
            mix_bytes!(&v.to_bits().to_le_bytes());
        }
    }

    let edit = &curves.pitch_edit;
    let lo = start_idx.min(edit.len());
    let hi = end_idx.min(edit.len());
    for &v in &edit[lo..hi] {
        mix_bytes!(&v.to_bits().to_le_bytes());
    }

    // 混入 extra_curves（AutomationCurve 类型参数），按 key 排序保证确定性。
    //
    // ★ 与 `pitch_edit` 同样是**按时间范围切片**，不是整条曲线。
    //
    // 【为什么必须切片，否则编辑延迟极高】分块推理缓存以本哈希判等；若把整条
    // 曲线纳入，则**改动任意一段都会让所有 chunk 的哈希同时变化** —— 用户改
    // 一个小节，整条 clip 的所有块全部重推理。实测（30s、4096 帧/块）：改 1 秒
    // 张力会使全部块失效。切片后只有**时间范围相交的块**失效，未相交的块保持
    // 命中，编辑延迟与"改动长度"而非"clip 长度"成正比。
    //
    // 【索引换算与 `pitch_edit` 完全一致】曲线按 `frame_period_ms` 逐点采样，
    // 点的索引 = `绝对秒 * 1000 / frame_period_ms`。此处沿用同一换算，
    // 保证"哈希覆盖的曲线区间"与"渲染实际读取的曲线区间"对齐。
    //
    // 【越界钳制】曲线可能比 clip 短（用户只画了前面一段）或长（撤销后的残留）。
    // 两端都用 `.min(len)` 钳制，与 `pitch_edit` 的处理相同。曲线为空时
    // `lo == hi == 0`，只混入 key 名 —— 语义是"该参数未编辑"，与缺失等价。
    let mut sorted_curves: Vec<(K, V)> = extra_curves.into_iter().collect();
    sorted_curves.sort_by(|(k1, _), (k2, _)| k1.as_ref().cmp(k2.as_ref()));
    for (k, v) in sorted_curves {
        mix_bytes!(k.as_ref().as_bytes());
        let curve = v.as_ref();
        let lo = start_idx.min(curve.len());
        let hi = end_idx.min(curve.len());
        for &val in &curve[lo..hi] {
            mix_bytes!(&val.to_bits().to_le_bytes());
        }
        mix_hold_last_tail!(h, k.as_ref(), curve, start_idx, end_idx);
    }

    // 混入 extra_params（StaticEnum 类型参数），按 key 排序保证确定性
    let mut sorted_params: Vec<(&String, &f64)> = extra_params.iter().collect();
    sorted_params.sort_by_key(|(k, _)| k.as_str());
    for (k, v) in sorted_params {
        mix_bytes!(k.as_bytes());
        mix_bytes!(&v.to_le_bytes());
    }

    h
}

// ─── 整 Clip 渲染缓存（Phase 2: Clip 级预渲染 + 实时混音）────────────────────

/// 整 Clip 渲染缓存默认容量。
const DEFAULT_RENDERED_CLIP_CAPACITY: usize = 1024;

static RENDERED_CLIP_CAPACITY: OnceLock<usize> = OnceLock::new();

fn rendered_clip_capacity() -> usize {
    *RENDERED_CLIP_CAPACITY.get_or_init(|| {
        std::env::var("HIFISHIFTER_RENDERED_CLIP_CACHE_CAPACITY")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(DEFAULT_RENDERED_CLIP_CAPACITY)
    })
}

/// 整 Clip 渲染缓存的 key。
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RenderedClipCacheKey {
    pub clip_id: String,
    /// 综合参数哈希（覆盖 pitch_edit + source_path + trim + playback_rate）。
    pub param_hash: u64,
}

/// 整 Clip 渲染缓存的 entry：预渲染后的完整 clip stereo PCM。
#[derive(Debug, Clone)]
pub struct RenderedClipCacheEntry {
    /// Stereo interleaved PCM（从 clip local frame 0 开始），长度 = clip_frames * 2。
    pub pcm_stereo: Arc<Vec<f32>>,
    /// 可选的独立气声 stem；存在时在播放回调中按当前 breath_gain 曲线实时混入。
    pub breath_noise_stereo: Option<Arc<Vec<f32>>>,
    /// clip 帧数。
    pub frames: u64,
    /// 采样率（Hz）。
    pub sample_rate: u32,
    /// 渲染时该 Clip 的 active take id。用于垫音（fallback）查找时识别跨
    /// Take 的旧渲染：undo 回退等场景下同 clip_id 换了 take，旧条目的内容
    /// 与当前可听内容无关，不得作为垫音（None = 旧条目/未知，宽松放行）。
    pub rendered_take_id: Option<String>,
}

/// 整 Clip 渲染结果的 byte-budgeted LRU 缓存。
///
/// 与已删除的 per-segment 合成缓存（见文件头）相对，本缓存用于 Clip 级预渲染。
/// audio callback 中通过 `EngineClip.rendered_pcm` 直接读取，不经过此缓存。
/// 此缓存主要在 `build_snapshot` 阶段查询并填充 `rendered_pcm`。
pub struct RenderedClipCache {
    inner: ByteBudgetCache<RenderedClipCacheKey, RenderedClipCacheEntry>,
}

impl RenderedClipCache {
    /// 创建指定容量和字节预算的缓存。
    pub fn new(capacity: usize, budget_bytes: u64) -> Self {
        Self {
            inner: ByteBudgetCache::new(capacity, budget_bytes),
        }
    }

    /// 查询缓存。命中时将 key 移到 front（最近使用）。
    pub fn get(&mut self, key: &RenderedClipCacheKey) -> Option<&RenderedClipCacheEntry> {
        self.inner.get(key)
    }

    /// 是否存在该键的条目（**不**提升 LRU 顺序）。
    ///
    /// 用于"还有没有活要干"的判定（见
    /// `commands::playback::retain_clips_needing_work`）：那里只想知道条目在不在，
    /// 不该因为一次探测就改变淘汰顺序。
    pub fn contains_key(&self, key: &RenderedClipCacheKey) -> bool {
        self.inner.contains_key(key)
    }

    /// 插入缓存。字节预算自动管理淘汰。
    pub fn insert(&mut self, key: RenderedClipCacheKey, entry: RenderedClipCacheEntry) {
        let pcm_bytes = entry.pcm_stereo.len() as u64 * 4;
        let noise_bytes = entry
            .breath_noise_stereo
            .as_ref()
            .map(|n| n.len() as u64 * 4)
            .unwrap_or(0);
        let weight = pcm_bytes + noise_bytes;
        self.inner.insert(key, entry, weight);
    }

    /// 使指定 clip_id 的所有缓存失效（不论 param_hash）。
    pub fn invalidate(&mut self, clip_id: &str) {
        self.inner.invalidate_where(|k| k.clip_id == clip_id);
    }

    /// 清空所有缓存。
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    /// 当前缓存条目数。
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// 当前缓存总字节数。
    pub fn total_bytes(&self) -> u64 {
        self.inner.total_bytes()
    }

    /// 确保缓存容量不小于给定值（仅增不减）。
    pub fn ensure_capacity(&mut self, min_capacity: usize) {
        self.inner.ensure_capacity(min_capacity);
    }
}

// ─── 整 Clip 渲染缓存全局实例 ─────────────────────────────────────────────────

static GLOBAL_RENDERED_CLIP_CACHE: OnceLock<Mutex<RenderedClipCache>> = OnceLock::new();

/// 获取进程级全局整 Clip 渲染缓存。
///
/// 首次调用时初始化，容量为 `rendered_clip_capacity()`。
pub fn global_rendered_clip_cache() -> &'static Mutex<RenderedClipCache> {
    GLOBAL_RENDERED_CLIP_CACHE.get_or_init(|| {
        let budget = crate::byte_budget_cache::env_cache_budget_bytes() / 2; // 1/2 of total budget
        Mutex::new(RenderedClipCache::new(rendered_clip_capacity(), budget))
    })
}

// ─── Pending Rendered Keys（渲染线程 → snapshot 的 cache_key 传递）──────────

static PENDING_RENDERED_KEYS: OnceLock<Mutex<HashMap<String, RenderedClipCacheKey>>> =
    OnceLock::new();

/// 获取进程级全局 pending_rendered_keys。
///
/// 渲染线程成功渲染 clip 后将 `(clip_id, cache_key)` 写入此 map，
/// `build_snapshot` 优先从此 map 查找 cache_key（避免双重 hash 计算的不一致问题）。
pub fn global_pending_rendered_keys() -> &'static Mutex<HashMap<String, RenderedClipCacheKey>> {
    PENDING_RENDERED_KEYS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 渲染线程调用：注册一个 clip 的 cache_key。
///
/// 调用方在完成一个 Clip 的渲染（写入缓存条目）或命中缓存后注册 key，
/// 并随即通知引擎刷新快照（见
/// `crate::audio_engine::AudioEngine::refresh_rendered_snapshot`）——那是
/// "原地等待渲染"解除的唯一入口。
pub fn register_pending_rendered_key(clip_id: &str, key: RenderedClipCacheKey) {
    let mut map = global_pending_rendered_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    map.insert(clip_id.to_string(), key);
}

/// `build_snapshot` 调用：查找某个 clip 的渲染线程 cache_key。
///
/// 若找到，则使用此 key 查询 `rendered_clip_cache`，避免自行重新计算 hash。
pub fn lookup_pending_rendered_key(clip_id: &str) -> Option<RenderedClipCacheKey> {
    let map = global_pending_rendered_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    map.get(clip_id).cloned()
}

/// 清除单个 clip 的 pending rendered key。
pub fn remove_pending_rendered_key(clip_id: &str) {
    let mut map = global_pending_rendered_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    map.remove(clip_id);
}

/// 清空所有 pending rendered keys（播放停止或新一轮渲染开始时调用）。
pub fn clear_pending_rendered_keys() {
    let mut map = global_pending_rendered_keys()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    map.clear();
}

// ─── 起播等待期垫音抑制（pad suppression）───────────────────────────────────────
//
// "垫音"指快照在当前参数渲染未命中时回退到该 clip 最近一次旧渲染（见
// `build_snapshot` 的 seamless pad）：播放中段的参数编辑里，旧渲染正是正在
// 播放的内容，垫音 = 编辑零中断、新渲染落地后无缝切换 —— 这是它存在的理由。
//
// 但**起播**时垫音是错的：用户按下播放期待听到当前参数的结果，先播一段旧
// 版本再中途切换既出乎意料，也与"首次渲染 clip 诚实冻结"不一致。因此
// `play_original` 武装传输层时，把本次起播仍需渲染的 clip 整体登记进本集合；
// `build_snapshot` 对集合内的 clip 跳过垫音回退 —— 起播行为统一为"就绪即
// 播，未就绪原地等待 + 自动恢复"，与后台预渲染开关无关。
//
// 生命周期：
//   1. 登记：`play_original` 起播路径整体替换（幂等播放的早退分支不重复
//      登记，避免改变播放中段的垫音语义）；
//   2. 解除：`build_snapshot` 发现该 clip **当前参数**渲染命中时逐条移除
//      —— 之后的播放中段参数编辑照常垫音；
//   3. 清空：`handle_stop`（播放会话结束）；下一次起播整体替换登记。
//
// 顺序保证：登记发生在 SeekSec / UpdateTimeline / SetPlaying 入队**之前**，
// 引擎 worker 按命令序处理，构建的首个起播快照即生效。

/// 获取进程级全局垫音抑制集合。
pub fn global_pad_suppressed_clips() -> &'static Mutex<HashSet<String>> {
    static PAD_SUPPRESSED_CLIPS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    PAD_SUPPRESSED_CLIPS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// 起播登记：整体替换抑制集合（上次会话的残留一并清除）。
pub fn set_pad_suppressed_clips<I>(clip_ids: I)
where
    I: IntoIterator<Item = String>,
{
    let mut set = global_pad_suppressed_clips()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *set = clip_ids.into_iter().collect();
}

/// `build_snapshot` 调用：该 clip 当前渲染未就绪期间是否禁止垫音。
pub fn is_pad_suppressed(clip_id: &str) -> bool {
    global_pad_suppressed_clips()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains(clip_id)
}

/// `build_snapshot` 调用：该 clip 当前参数的渲染已就绪，解除其垫音抑制。
pub fn remove_pad_suppressed_clip(clip_id: &str) {
    let mut set = global_pad_suppressed_clips()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    set.remove(clip_id);
}

/// 播放会话结束：清空抑制集合（`handle_stop` 调用，下一次起播重新登记）。
pub fn clear_pad_suppressed_clips() {
    let mut set = global_pad_suppressed_clips()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    set.clear();
}

// ─── 渲染管线指纹 ───────────────────────────────────────────────────────────────

/// 渲染管线指纹。
///
/// 任何会改变"同一组输入产生不同 PCM"的实现变更（声码器实现、处理器链、
/// 后处理算法、量化口径…）都必须递增此值：它混入渲染缓存键，并在磁盘缓存
/// 文件头中二次记录（不匹配直接判废），从而把"升级后读到旧算法的结果"
/// 收敛为必然失效而不是偶发错播。
///
/// v2：vslib 不再把 volume/pan 烘焙进合成输出（改由 mix 阶段统一应用）。
/// 旧缓存里这些 PCM 已含音量/声像，若沿用会与新混音层叠加成二次增益，
/// 因此必须整体失效。
/// v3：声道条件化（take 级 channel_mode）与合成链逐声道扇出。旧缓存是
/// "取左声道 → 处理 → 复制双声道"的坍缩结果，与新语义必然不同，整体失效。
/// v4：渲染键补齐了此前缺失的渲染输入（Compose 开关、生效音阶签名、源文件
/// 大小、气声曲线缺失时按描述符默认 1.0 处理的语义）。这些输入此前只依赖
/// **命令式**失效调用点传导，漏掉一个调用点就会"参数已变、仍播上一版 PCM"，
/// 而磁盘缓存会让这种错配跨会话持续存在。纳入按键后，正确性不再依赖调用点是
/// 否记得失效。
/// v5：共振峰偏移（`formant_shift_cents`）的实现从"mel 域 bin 线性插值"换成
/// OpenUtau hifisampler 的 `PitchAdjustableMelSpectrogram`（按 keyShift 伸缩
/// FFT/窗长后用原始 mel 基投影）。同一曲线值产出不同 PCM，且值域扩到 ±1200，
/// 必须整体失效。
/// v7：修复 HNSEP 在非 44100 输出率下**没有把 stem 重采样回原采样率**的缺陷。
/// 此前只做 truncate/zero-pad，48000 下谐波/噪声内容被时间压缩 8.1%、尾部 8.1%
/// 为纯静音，听感"跑调 / 整体不对"。同一工程在 44100 设备上渲染正确、在 48000
/// 设备上错误，因此必须整体失效，避免按设备采样率混用两套结果。
/// v6：HiFiGAN 分块粒度从 4096 mel 帧（≈47.6s）改为 512 帧（≈5.9s）。
/// 分块位置改变会改变输出波形 —— 实测不同块大小的差异是**纯相位/时移**性质
/// （幅度谱余弦相似度 1.000000、逐块 RMS 比 1.002~1.008），音色与能量不变，
/// 但 PCM 逐样本不同。若不失效，磁盘上的旧 PCM 会与新块粒度长期混用
/// （同一工程新旧 clip 相位基准不一致）。
/// v8：HiFiGAN 批量固定上限改变随机激励分配次序，旧磁盘 PCM 不得伪装为本版本结果。
/// v9：分块接缝整体治理：
/// - WORLD 去掉逐块去均值/峰值归一（改全局）、重叠区改为真正的加权叠加、
///   干/湿混合权重改为与分块无关的居中平滑、不再使用流式合成器；
/// - HiFiGAN 主路径的块间拼接从"直接覆盖"改为带上下文的等功率交叉淡化；
/// - 渲染键纳入**模型文件内容摘要**。
/// 以上每一条都改变输出 PCM（块边界位置与波形都变），必须整体失效，
/// 否则新旧基准会长期混用 —— 表现正是"某些 clip 在接缝处仍有杂音"。
///
/// v10：新增 `hifigan_growl`（GRWC 怒音）——它在谐波支上改变波形，
/// 旧缓存不得被当作本版本结果返回。
/// v11：WORLD 的干/湿门极性修正。可闻的无 F0 帧（齿音、气声、爆破）恢复走干声，
/// 此前它们被当成湿声交给 WORLD 做随机相位重合成（听感是"沙"）。这条改变了既有
/// 工程的渲染结果，必须整体失效，否则升级后会读到旧算法的 PCM。
pub const RENDER_PIPELINE_VERSION: u32 = 11;

/// [`compute_rendered_clip_hash`] 的输入集合。
///
/// 采用结构体而非长参数列表：新增渲染输入时只需扩字段，调用方按名填写，
/// 不会因位置参数错排而静默产出错误哈希 —— 那是本缓存"宁失效不误用"
/// 契约最危险的破坏方式。
#[derive(Debug, Clone)]
pub struct RenderedClipHashInput<'a> {
    /// clip 唯一标识。
    pub clip_id: &'a str,
    /// 源文件路径。
    pub source_path: &'a str,
    /// 源文件 mtime（Unix 秒，运行时元数据，不持久化）。
    pub source_file_mtime: Option<u64>,
    /// 源文件内容指纹（head+tail+size，随工程持久化）。
    pub source_file_fingerprint: Option<u64>,
    /// 当前活跃 Take 的 id。
    pub active_take_id: Option<&'a str>,
    /// 渲染器 id（world_vocoder / nsf_hifigan_onnx / vslib）。
    pub renderer_id: &'a str,
    /// clip 在时间轴上的起始帧。
    pub start_frame: u64,
    /// clip 在时间轴上的结束帧。
    pub end_frame: u64,
    /// 输出采样率（Hz）。
    pub sample_rate: u32,
    /// 播放速率。
    pub playback_rate: f64,
    /// 是否倒放（同窗口下正向/倒向输出完全不同）。
    pub reversed: bool,
    /// 是否 Loop（循环源）。
    pub loop_enabled: bool,
    /// 声道模式（0..=4，对齐 REAPER CHANMODE）：条件化发生在渲染输入段上，
    /// 同一源窗口/速率下不同模式产出不同内容，必须参与哈希。
    pub channel_mode: i32,
    /// 量化的源窗口 `(source_start_sec·1000, source_end_sec·1000)`。
    pub source_range_q: (i64, i64),
    /// 全局 pitch_edit 曲线。
    pub pitch_edit: &'a [f32],
    /// 原始音高曲线（音高分析结果）。
    pub pitch_orig: Option<&'a [f32]>,
    /// 分析帧周期（毫秒）。
    pub frame_period_ms: f64,
    /// 声码器专属自动化曲线（AutomationCurve 类型）。
    pub extra_curves: &'a std::collections::HashMap<String, Vec<f32>>,
    /// 声码器专属静态参数（StaticEnum 类型）。
    pub extra_params: &'a std::collections::HashMap<String, f64>,
    /// Clip 级共振峰形变。
    pub formant_morph: Option<&'a crate::state::ClipFormantMorph>,
    /// 渲染输入 pitch 曲线（clip 局部时间轴）。
    pub input_pitch_curve: Option<&'a [f32]>,
    /// 该轨道的 Compose 开关。
    ///
    /// `compose_enabled` 直接决定处理器链是否运行、以及外部预拉伸是否被跳过
    /// （见 `pitch_editing::processor_should_handle_stretch`）。开着与关着产出
    /// 的 PCM 完全不同，却从未进入按键 —— 切换开关后只能靠命令式失效点传导。
    pub compose_enabled: bool,
    /// 该 clip 的**窗口内**生效音阶签名；**不受音阶影响时为空串**（空串不混入
    /// 哈希，见 `compute_rendered_clip_hash` 的 `if !scale_signature.is_empty()`）。
    ///
    /// 只能来自 `render_key::clip_scale_signature`（逐 clip：只认子轨度数差，
    /// 且只看该 clip 的帧窗口）。**不得**再传 `timeline.render_scale_signature()`
    /// （全工程签名）—— 那会让改一次音阶就把每个 clip 的渲染键一起改掉，
    /// 触发全量重渲染。
    pub scale_signature: String,
    /// 源文件大小（字节）。
    ///
    /// `source_file_mtime` 只有整秒精度，同秒内被替换为**同大小**文件时 mtime
    /// 可能不变；`source_file_fingerprint` 覆盖 head+tail+size，但旧工程可能
    /// 没有该值（None 时只按 mtime 判）。补上大小可把这类"假命中"再收敛一层。
    pub source_file_size: Option<u64>,
}

/// 计算渲染键时**排除**哪些输入（仅供诊断，生产路径永远用全量参与）。
///
/// 渲染键是不可逆的摘要，单看两个哈希无法判断"哪个输入变了"。但排除某项后
/// 重算、若反而能在磁盘上找到条目，就唯一地指向该输入在两次会话之间发生了
/// 漂移。这是"整库静默失效"唯一可行的归因手段 —— 没有它，任何 1 ULP 级的
/// 非确定性都会表现为"命中率低"而无法定位。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HashExclusions {
    /// 排除原始音高曲线（`pitch_orig`，跨会话重分析最易抖动）。
    pub pitch_orig: bool,
    /// 排除渲染输入 pitch 曲线（clip 局部时间轴）。
    pub input_pitch_curve: bool,
    /// 排除全局拉伸设置（默认算法 / HiFiGAN mel 拉伸开关）。
    pub stretch_settings: bool,
    /// 排除源身份（mtime / 内容指纹 / 文件大小）。
    pub source_identity: bool,
}

impl HashExclusions {
    /// 全量参与（生产口径）。
    pub const NONE: HashExclusions = HashExclusions {
        pitch_orig: false,
        input_pitch_curve: false,
        stretch_settings: false,
        source_identity: false,
    };

    /// 诊断候选：逐项单独排除，`(标签, 排除集)`。
    ///
    /// 覆盖四类"跨会话可能变化、但用户并未真正编辑"的输入。标签直接进日志，
    /// 因此保持与字段同名，便于对照。
    pub const DIAGNOSTIC_CANDIDATES: [(&'static str, HashExclusions); 4] = [
        (
            "pitch_orig",
            HashExclusions {
                pitch_orig: true,
                ..HashExclusions::NONE
            },
        ),
        (
            "input_pitch_curve",
            HashExclusions {
                input_pitch_curve: true,
                ..HashExclusions::NONE
            },
        ),
        (
            "stretch_settings",
            HashExclusions {
                stretch_settings: true,
                ..HashExclusions::NONE
            },
        ),
        (
            "source_identity",
            HashExclusions {
                source_identity: true,
                ..HashExclusions::NONE
            },
        ),
    ];
}

/// 计算整 Clip 渲染的参数哈希（渲染缓存键的核心）。
///
/// # 契约（新增渲染输入必须同步加入本函数）
/// 覆盖：clip_id、源身份（path + mtime + 内容指纹）、活跃 Take、渲染器、
/// 管线指纹、时间轴帧范围、输出采样率、播放速率、倒放、Loop、源窗口、
/// 拉伸设置、分析帧周期、pitch_edit、pitch_orig、extra 曲线/参数、formant morph、
/// 渲染输入 pitch 曲线。
///
/// 以上任一项变化都必须产出不同哈希，否则会出现跨会话/跨参数的错误复用。
pub fn compute_rendered_clip_hash(input: &RenderedClipHashInput<'_>) -> u64 {
    compute_rendered_clip_hash_excluding(input, HashExclusions::NONE)
}

/// [`compute_rendered_clip_hash`] 的可排除变体。
///
/// 唯一的调用场景是 miss 归因诊断（见 [`HashExclusions`]）：生产路径一律传
/// [`HashExclusions::NONE`]。之所以做成参数而不是复制一份函数，是因为渲染键
/// 最危险的失效方式是"两处口径漂移"—— 复制必然漂移。
pub fn compute_rendered_clip_hash_excluding(
    input: &RenderedClipHashInput<'_>,
    exclusions: HashExclusions,
) -> u64 {
    // 解构输入（`scale_signature` 是拥有所有权的 String，clone 一次拿自有副本）：
    // 让下游混入代码保持单纯的字段名读写。
    let input = input.clone();
    let RenderedClipHashInput {
        clip_id,
        source_path,
        source_file_mtime,
        source_file_fingerprint,
        active_take_id,
        renderer_id,
        start_frame,
        end_frame,
        sample_rate: sr,
        playback_rate,
        reversed,
        loop_enabled,
        channel_mode,
        source_range_q,
        pitch_edit,
        pitch_orig,
        frame_period_ms,
        extra_curves,
        extra_params,
        formant_morph,
        input_pitch_curve,
        compose_enabled,
        scale_signature,
        source_file_size,
    } = input;

    // 被排除的可选输入直接置空：下游混入代码因此保持**与全量口径逐字一致**，
    // 不存在"某处忘了加守卫"的风险 —— 这正是排除法诊断可信的前提。
    let pitch_orig = if exclusions.pitch_orig {
        None
    } else {
        pitch_orig
    };
    let input_pitch_curve = if exclusions.input_pitch_curve {
        None
    } else {
        input_pitch_curve
    };
    let (source_file_mtime, source_file_fingerprint, source_file_size) =
        if exclusions.source_identity {
            (None, None, None)
        } else {
            (source_file_mtime, source_file_fingerprint, source_file_size)
        };

    let mut h: u64 = 14695981039346656037u64;

    fn include_rendered_extra_curve(_renderer_id: &str, param_id: &str) -> bool {
        // 共通 volume/pan/dyn 一律在 mix 阶段实时应用，改变它们不应触发底层重渲染。
        // 这里没有按算法区分的分支：任何处理器都不再烘焙它们（vslib 的旧行为已移除）。
        if crate::renderer::common_params::is_common_mix_param(param_id) {
            return false;
        }
        // nsf-hifigan 的**气声**是渲染后处理：预览靠 `breath_noise_stereo` +
        // `audio_engine/mix.rs` 实时混音，把它混进底层哈希会让每次拖曲线都重合成。
        //
        // `hifigan_tension` / `hifigan_growl` **不再**排除：二者都已迁入
        // 声码器内部的谐波支处理（`audio/rd_tension.rs`、`audio/growl.rs`），
        // 是渲染流程的一部分 —— 必须参与哈希，否则改参数会命中旧渲染。
        !(_renderer_id == "nsf_hifigan_onnx" && matches!(param_id, "breath_gain"))
    }

    macro_rules! mix_bytes {
        ($bytes:expr) => {
            for &b in $bytes {
                h ^= b as u64;
                h = h.wrapping_mul(1099511628211u64);
            }
        };
    }

    mix_bytes!(clip_id.as_bytes());
    mix_bytes!(source_path.as_bytes());
    // 混入 source_file_mtime：同路径不同文件内容 → 不同 mtime → 不同 hash → 缓存自动失效
    if let Some(mtime) = source_file_mtime {
        mix_bytes!(&mtime.to_le_bytes());
    }
    // 混入 source_file_fingerprint（源文件内容指纹：head+tail+size）：mtime 只有
    // 整秒精度，同秒内被替换为同大小文件会产生"假命中"；内容指纹把这类场景收敛
    // 为必然失效。指纹随工程持久化，此处零额外 I/O；旧工程无该值时为 None，
    // 只可能额外 miss，绝不会误命中。
    if let Some(fingerprint) = source_file_fingerprint {
        mix_bytes!(b"src_fingerprint");
        mix_bytes!(&fingerprint.to_le_bytes());
    }
    if let Some(size) = source_file_size {
        mix_bytes!(b"src_size");
        mix_bytes!(&size.to_le_bytes());
    }
    // 混入 active_take_id：同一 Clip 切换 Take（undo 回退、垫音复用等场景）后，
    // 即便源路径与窗口碰巧一致，可听内容也已不同。
    if let Some(take_id) = active_take_id {
        mix_bytes!(b"active_take");
        mix_bytes!(take_id.as_bytes());
    }
    mix_bytes!(renderer_id.as_bytes());
    // 混入**模型文件内容摘要**：磁盘上的模型被替换后，旧 PCM 不得继续命中。
    //
    // 【为什么在这里算而不作为入参】渲染键在两处独立构造（内核
    // `build_rendered_hash_input` 与 app 侧 `audio_engine/snapshot.rs`），
    // 把它做成入参就要两边都记得填 —— 那正是本项目"口径漂移"的老毛病。
    // 放在哈希函数内部按 `renderer_id` 判定，两条路径自动一致。
    //
    // 【为什么不用 `cache_identity()`】那需要先建 ONNX 会话，而渲染键在
    // 命令/快照路径上就要算出来，那里不允许同步建会话。`model_digest_cached`
    // 只读文件、惰性缓存，见其文档。
    //
    // 只对**依赖外部模型文件**的渲染器生效：WORLD 静态链接进二进制，
    // 其版本由 `RENDER_PIPELINE_VERSION` 覆盖。
    if renderer_id == "nsf_hifigan_onnx" {
        if let Some(digest) = crate::nsf_hifigan_onnx::model_digest_cached() {
            mix_bytes!(b"model_digest");
            mix_bytes!(digest.as_bytes());
        }
    }
    // 混入渲染管线指纹：实现变更（声码器/处理器链/后处理算法）必须整体失效。
    mix_bytes!(b"pipeline");
    mix_bytes!(&RENDER_PIPELINE_VERSION.to_le_bytes());
    mix_bytes!(&start_frame.to_le_bytes());
    mix_bytes!(&end_frame.to_le_bytes());
    mix_bytes!(&sr.to_le_bytes());
    mix_bytes!(&playback_rate.to_bits().to_le_bytes());
    // 混入 reversed：同一源窗口下正向/倒向的渲染输出完全不同（segment 反转 /
    // Loop 回绕索引方向不同）。漏掉它会让"反转开关"直接命中旧渲染结果。
    mix_bytes!(&[u8::from(reversed)]);
    mix_bytes!(&[u8::from(loop_enabled)]);
    // 混入 channel_mode：同窗口下 Swap/mono 系模式的条件化输出不同。
    mix_bytes!(&channel_mode.to_le_bytes());
    mix_bytes!(&source_range_q.0.to_le_bytes());
    mix_bytes!(&source_range_q.1.to_le_bytes());
    // 混入 Compose 开关：它决定处理器链是否运行以及外部预拉伸是否被跳过，
    // 同一组曲线/参数在开与关下产出完全不同的 PCM。缺少它会让开关切换后的
    // 旧渲染持续被命中（只在恰好有命令式失效调用点的路径上才碰巧正确）。
    mix_bytes!(b"compose");
    mix_bytes!(&[u8::from(compose_enabled)]);
    // 混入生效音阶签名：子轨音高/共振峰差经音阶量化后进入渲染输入，音阶变化
    // 必须产出不同哈希。此前它只靠四处命令式失效调用点覆盖，漏一处即长期错音高。
    if !scale_signature.is_empty() {
        mix_bytes!(b"scale");
        mix_bytes!(scale_signature.as_bytes());
    }

    // 混入拉伸设置：渲染输出依赖拉伸模式 —— HiFiGAN Mel Stretch 开启时由
    // 处理器在 mel 域内部拉伸，关闭时由外部算法预拉伸后以 rate=1 渲染；
    // 气声噪声 stem 同样跟随外部算法。用户切换算法/开关后旧缓存必须失效，
    // 否则会持续返回旧算法的渲染结果（谐波与气声都不更新）。
    {
        if !exclusions.stretch_settings {
            let stretch = crate::time_stretch::current_runtime_stretch_settings();
            mix_bytes!(b"stretch_settings");
            mix_bytes!(&(stretch.default_algorithm as u32).to_le_bytes());
            mix_bytes!(&[u8::from(stretch.default_hifigan_mel_stretch)]);
            mix_bytes!(&stretch
                .project_algorithm_override
                .map(|a| a as u32)
                .unwrap_or(u32::MAX)
                .to_le_bytes());
            mix_bytes!(&stretch
                .project_hifigan_mel_stretch_override
                .map(u8::from)
                .unwrap_or(u8::MAX)
                .to_le_bytes());
        }
    }

    // 混入分析帧周期（量化到 0.001ms，与音高分析键同一约定）。
    //
    // 【为什么必须混】帧周期是声码器的帧步长，直接决定渲染结果；而它此前**只**通过
    // "曲线切片窗口"间接影响本键 —— 当曲线长度不足以区分两种周期时（切片边界相同），
    // 改变周期不会改变哈希，缓存就会把按旧周期渲染的音频当成新周期的结果返回
    // （陈旧音频 = 跨参数误命中，本模块契约里最严重的一类）。`pitch_analysis` 的
    // 分析缓存键一直混入量化后的帧周期（`pitch_analysis/mod.rs` 的同名键），
    // 渲染键此前漏了它 —— 由 `render_key` 的键敏感性测试发现并钉住。
    mix_bytes!(b"frame_period_ms");
    mix_bytes!(
        &crate::pitch_analysis::quantize_u32(frame_period_ms.max(0.1), 1000.0).to_le_bytes()
    );

    // 混入与 clip 时间范围重叠的 pitch_edit 曲线片段
    let fp = frame_period_ms.max(0.1);
    let start_sec = start_frame as f64 / sr.max(1) as f64;
    let end_sec = end_frame as f64 / sr.max(1) as f64;
    let start_idx = ((start_sec * 1000.0) / fp).floor().max(0.0) as usize;
    let end_idx = ((end_sec * 1000.0) / fp).ceil().max(0.0) as usize;

    let lo = start_idx.min(pitch_edit.len());
    let hi = end_idx.min(pitch_edit.len());
    for &v in &pitch_edit[lo..hi] {
        mix_bytes!(&v.to_bits().to_le_bytes());
    }

    // 混入 pitch_orig（原始音高分析结果）在 clip 时间范围内的片段：
    // 渲染是"pitch_orig + pitch_edit"共同决定的，重新分析 / 更换分析算法 /
    // 源文件重分析都可能让 pitch_orig 变化而 pitch_edit 不变 —— 只哈希
    // pitch_edit 会把新分析结果当作旧渲染的命中（音高错误）。
    if let Some(pitch_orig) = pitch_orig {
        mix_bytes!(b"pitch_orig");
        let orig_lo = start_idx.min(pitch_orig.len());
        let orig_hi = end_idx.min(pitch_orig.len());
        for &v in &pitch_orig[orig_lo..orig_hi] {
            mix_bytes!(&v.to_bits().to_le_bytes());
        }
    }

    // 混入“渲染输入 pitch curve”（clip 局部时间轴），
    // 以便缓存键直接跟随渲染输入变化，而不依赖额外 offset salt。
    if let Some(curve) = input_pitch_curve {
        mix_bytes!(b"input_pitch_curve");
        for &v in curve {
            mix_bytes!(&v.to_bits().to_le_bytes());
        }
    }

    // 混入 extra_curves，并且【只 Hash 当前时间切片的片段】，避免性能问题与错误缓存失效
    let mut sorted_curves: Vec<(&String, &[f32])> = extra_curves
        .iter()
        .map(|(k, v)| (k, v.as_slice()))
        .collect();
    sorted_curves.sort_by_key(|(k, _)| k.as_str());
    for (k, v) in sorted_curves {
        // 调用已定义好的过滤函数，防止后处理参数改变引发灾难级的底层重渲染
        if !include_rendered_extra_curve(renderer_id, k) {
            continue;
        }
        mix_bytes!(k.as_bytes());
        let curve_lo = start_idx.min(v.len());
        let curve_hi = end_idx.min(v.len());
        for &val in &v[curve_lo..curve_hi] {
            mix_bytes!(&val.to_bits().to_le_bytes());
        }
        // 整 clip 级哈希喂给磁盘渲染缓存：hold-last 末值不进哈希的漏失效会在重启
        // 后照样命中，比分块缓存那一侧更持久（见 mix_hold_last_tail! 的说明）。
        mix_hold_last_tail!(h, k.as_str(), v, start_idx, end_idx);
    }

    // 混入 extra_params（StaticEnum 类型参数），按 key 排序保证确定性
    let mut sorted_params: Vec<(&String, &f64)> = extra_params.iter().collect();
    sorted_params.sort_by_key(|(k, _)| k.as_str());
    for (k, v) in sorted_params {
        mix_bytes!(k.as_bytes());
        mix_bytes!(&v.to_le_bytes());
    }

    if let Some(formant) = formant_morph {
        mix_bytes!(b"clip_formant_morph");
        mix_bytes!(&[u8::from(formant.enabled)]);
        // 量化后再哈希, 避免浮点 raw bits 的微小抖动 (前后端 round-trip / 状态
        // 重建等场景) 触发 RenderedClipCache 误失效, 与 formant_cache.rs 中
        // make_formant_cache_key 的量化粒度保持一致 (Bug 修复, 2026-06-30):
        //   - target_f1_hz / target_f2_hz: 0.1 Hz 步长
        //   - strength:                    0.001 步长 (千分位)
        let f1_q: i64 = (formant.target_f1_hz * 10.0).round() as i64;
        let f2_q: i64 = (formant.target_f2_hz * 10.0).round() as i64;
        let st_q: i64 = (formant.strength * 1000.0).round() as i64;
        mix_bytes!(&f1_q.to_le_bytes());
        mix_bytes!(&f2_q.to_le_bytes());
        mix_bytes!(&st_q.to_le_bytes());
    }

    h
}

pub fn compute_breath_noise_hash(input: &RenderedClipHashInput<'_>) -> u64 {
    // 气声噪声 stem 与"只作用于谐波分量"的参数无关，因此显式排除它们，
    // 使这些参数变化时可直接复用噪声 stem，省掉一次 HNSEP：
    // - 曲线级 `formant_shift_cents`（gender / 共振峰：只改谐波支的 mel）
    // - clip 级 `formant_morph`（同上）
    // - `hifigan_tension`（Rd 张力：只重塑谐波结构，噪声支原样保留）
    // - `hifigan_growl`（GRWC 怒音：同样只作用于谐波支）
    //
    // 【张力为什么也要排除】张力迁入声码器后已参与**渲染键**（见
    // `include_rendered_extra_curve`），但噪声 stem 本身与张力无关 ——
    // HNSEP 的输出只取决于源音频。不排除会让"只调张力"白跑一次 HNSEP 分离。
    let filtered_curves: std::collections::HashMap<String, Vec<f32>> = input
        .extra_curves
        .iter()
        .filter(|(k, _)| {
            !matches!(
                k.as_str(),
                "formant_shift_cents" | "hifigan_tension" | "hifigan_growl"
            )
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    compute_rendered_clip_hash(&RenderedClipHashInput {
        extra_curves: &filtered_curves,
        input_pitch_curve: None,
        // 只排除曲线不够：clip 级 morph 同样只作用于谐波分量，留着它会让
        // "仅改 morph" churn 掉噪声缓存，违背本函数的存在意义。
        formant_morph: None,
        ..input.clone()
    })
}

// ─── Breath Noise 独立缓存（formant 变化时可复用，避免重复 HNSEP 分离）─────────

/// Breath Noise 缓存的 key：使用不含 formant 的 base hash。
///
/// 曲线级 `formant_shift_cents` 与 clip 级 `formant_morph` 都不参与
/// （见 `compute_breath_noise_hash`）：formant 变化时 RenderedClipCache 的
/// hash 不变，但如果其他参数（pitch_edit、playback_rate 等）变化，此 key 也会变化。
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BreathNoiseCacheKey {
    pub clip_id: String,
    /// 与 RenderedClipCacheKey.param_hash 相同（不含曲线级与 clip 级 formant）。
    pub param_hash: u64,
}

/// Breath Noise 缓存的 entry：HNSEP 分离后的 noise stem（stereo interleaved）。
#[derive(Debug, Clone)]
pub struct BreathNoiseCacheEntry {
    pub noise_stereo: Arc<Vec<f32>>,
    pub frames: u64,
    pub sample_rate: u32,
}

/// Breath Noise 独立 byte-budgeted LRU 缓存。
///
/// 在 Breath 路径中，`breath_noise_stereo`（= unity_mix - harmonic_only）不受
/// formant 影响（曲线级 shift 与 clip 级 morph 均只作用于谐波分量）。
/// 当仅 formant 变化时，可直接复用此缓存中的 noise stem，跳过第二次 render_variant 调用，
/// 从而避免每个 clip 的两次 HNSEP 推理变为一次。
pub struct BreathNoiseCache {
    inner: ByteBudgetCache<BreathNoiseCacheKey, BreathNoiseCacheEntry>,
}

impl BreathNoiseCache {
    pub fn new(capacity: usize, budget_bytes: u64) -> Self {
        Self {
            inner: ByteBudgetCache::new(capacity, budget_bytes),
        }
    }

    pub fn get(&mut self, key: &BreathNoiseCacheKey) -> Option<&BreathNoiseCacheEntry> {
        self.inner.get(key)
    }

    pub fn insert(&mut self, key: BreathNoiseCacheKey, entry: BreathNoiseCacheEntry) {
        let weight = entry.noise_stereo.len() as u64 * 4;
        self.inner.insert(key, entry, weight);
    }

    pub fn invalidate(&mut self, clip_id: &str) {
        self.inner.invalidate_where(|k| k.clip_id == clip_id);
    }

    /// 当前缓存条目数。
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// 确保缓存容量不小于给定值（仅增不减）。
    pub fn ensure_capacity(&mut self, min_capacity: usize) {
        self.inner.ensure_capacity(min_capacity);
    }

    /// 当前缓存总字节数。
    pub fn total_bytes(&self) -> u64 {
        self.inner.total_bytes()
    }
}

static GLOBAL_BREATH_NOISE_CACHE: OnceLock<Mutex<BreathNoiseCache>> = OnceLock::new();

/// 获取进程级全局 Breath Noise 缓存。
pub fn global_breath_noise_cache() -> &'static Mutex<BreathNoiseCache> {
    GLOBAL_BREATH_NOISE_CACHE.get_or_init(|| {
        let budget = crate::byte_budget_cache::env_cache_budget_bytes() / 8;
        Mutex::new(BreathNoiseCache::new(rendered_clip_capacity(), budget))
    })
}

/// 使指定 clip 的所有渲染缓存失效（RenderedClipCache + BreathNoiseCache；
/// 分块合成缓存靠参数哈希自然失效，无需显式清）。
///
/// 此函数应在 pitch_edit 或其他影响合成的参数发生变化时调用，
/// 确保旧的预渲染结果不会被错误复用。
///
/// # 诊断
/// 会打印诊断日志帮助调试缓存失效相关问题。
pub fn invalidate_clip_all_caches(clip_id: &str) {
    // 0. 同步移除该 clip 的 pending rendered key —— 这是 key 映射**唯一**的
    // 失效点：快照的 rendered_pcm 解析依赖 "key → 缓存条目"，key 必须在该
    // clip 的渲染失效时同步移除，否则快照会经旧 key 命中陈旧 PCM。
    // （旧实现在每轮渲染开始时 `clear_pending_rendered_keys()` 一刀切清空
    //  所有 key —— 那会让等待中的传输层在重建快照时把**已渲染**的 clip 视为
    //  未渲染而重新静音冻结；渲染重启风暴下形成"播放→静音冻结"的持续闪烁，
    //  表现为音频断续、播放光标近乎不动。按需移除没有这个问题。）
    crate::synth_clip_cache::remove_pending_rendered_key(clip_id);

    // 1. RenderedClipCache 失效（整 Clip 预渲染缓存）
    {
        let mut cache = global_rendered_clip_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = cache.len();
        cache.invalidate(clip_id);
        if cache.len() < before {
            debug_eprintln!(
                "[cache:invalidate] clip_id={} RenderedClipCache invalidated (had {} entries)",
                clip_id,
                before
            );
        }
    }

    // 3. BreathNoiseCache 失效（Breath Noise 独立缓存）
    {
        let mut cache = global_breath_noise_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = cache.len();
        cache.invalidate(clip_id);
        if cache.len() < before {
            debug_eprintln!(
                "[cache:invalidate] clip_id={} BreathNoiseCache invalidated",
                clip_id
            );
        }
    }

    // 5. pending_rendered_keys 清除（渲染线程正在处理的 clip）
    {
        let mut map = global_pending_rendered_keys()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if map.remove(clip_id).is_some() {
            debug_eprintln!(
                "[cache:invalidate] clip_id={} pending_rendered_key removed",
                clip_id
            );
        }
    }

    // 6. HiFiGAN 推理 chunk 缓存失效（按 clip_id 索引）
    //    当源文件被替换后，旧的推理输出不再有效，必须使 chunk 缓存失效。
    crate::renderer::hifigan::invalidate_chunk_cache_for_clip(clip_id);

    debug_eprintln!(
        "[cache:invalidate] clip_id={} all caches invalidated",
        clip_id
    );
}

/// 专门为音高编辑提供的“柔性”缓存失效策略：仅失效片段级合成缓存，并解除旧的
/// `pending_rendered_keys` 绑定。
///
/// 必须保留 `RenderedClipCache`：
///
/// 1. 该缓存的 key 已经包含完整渲染参数（pitch_edit、renderer、curves、params、
///    source/trim/rate/formant 等），真实参数变化会自动产生新的 hash，旧条目
///    自然不会再被精确命中，不会造成错误复用。
/// 2. 保留最近一次渲染结果，可在新渲染完成前无缝垫音，避免播放瞬间出现静音。
/// 3. 引擎 `last_timeline` 有时晚于 AppState 时间线更新（例如音高分析完成后
///    异步组装 pitch_orig/pitch_edit 的场景），播放时据此产生的“假失效”不应摧毁
///    已经按当前参数渲染好的缓存；否则首次播放会整段静音、气声缺失，第二次播放才恢复。
pub fn invalidate_clip_for_pitch_edit(clip_id: &str) {
    // 同上：pitch 参数已变，旧 key 必须移除（否则快照经旧 key 命中旧 PCM）。
    crate::synth_clip_cache::remove_pending_rendered_key(clip_id);

    debug_eprintln!(
        "[cache:invalidate] clip_id={clip_id} pitch_edit invalidated (pending keys cleared, rendered cache kept)"
    );
    // （per-segment SynthClipCache 已删除，见文件头；分块缓存靠哈希自然失效。）
    // pending_rendered_keys 清除
    {
        let mut map = global_pending_rendered_keys()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        map.remove(clip_id);
    }
    // 注意：不要失效 RenderedClipCache，原因见上方文档注释。
}

/// 垫音身份校验：条目与当前 Clip 的 active take 都已知时必须一致。
/// 任一方未知（旧条目 / 无 take 工程）保持既有宽松行为，避免回归。
fn take_identity_matches(entry_take: Option<&str>, active_take: Option<&str>) -> bool {
    match (entry_take, active_take) {
        (Some(a), Some(b)) => a == b,
        _ => true,
    }
}

/// 获取指定 clip 最近一次成功的整 clip 渲染结果（用作平滑过渡的垫音）。
///
/// `active_take_id` 为当前活跃 take：同 clip_id 换了 take 的旧渲染（undo
/// 回退等场景）与当前可听内容无关，不得作为垫音。
pub fn get_latest_rendered_pcm(
    clip_id: &str,
    active_take_id: Option<&str>,
    expected_frames: Option<u64>,
) -> Option<(Arc<Vec<f32>>, Option<Arc<Vec<f32>>>)> {
    let cache = global_rendered_clip_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let entry = cache
        .inner
        .iter()
        .find(|(k, v)| {
            k.clip_id == clip_id
                && take_identity_matches(v.rendered_take_id.as_deref(), active_take_id)
                // 长度守卫：垫音只用于"同一段音频、参数刚变"的过渡场景，此时
                // 帧数必然一致。若帧数不同（clip 被移动/拉伸/换 Take），这条
                // 旧渲染对应的是**另一个窗口**的内容 —— 垫上去就是把错误位置
                // 的音频播给用户（表现为搬移后先响一下旧位置的声、再切换）。
                //
                // 【为什么比对 `pcm_stereo.len()/2` 而不是存储字段 `frames`】
                // `frames` 是写入时记录的**声明值**，与 `pcm_stereo` 的实际长度
                // 之间没有任何强制关系。历史上有写入点只填其一（`mixdown` 的
                // 合成路径构造过 `vec![0.0; frames*2]` 与 `segment.len()/2`
                // 两种来源）。一旦两者不符，按声明值放行的垫音会被后续
                // `rendered[idx]` 越界读取或提前截断 —— 直接是不连续。
                // **真实长度**才是唯一可信的判据；声明值不再参与判定。
                && expected_frames.is_none_or(|want| v.pcm_stereo.len() / 2 == want as usize)
        })
        .map(|(_, v)| v)?;
    Some((entry.pcm_stereo.clone(), entry.breath_noise_stereo.clone()))
}

#[cfg(test)]
mod tests {
    use super::{
        compute_param_hash, compute_rendered_clip_hash, compute_rendered_clip_hash_excluding,
        get_latest_rendered_pcm, global_rendered_clip_cache, HashExclusions,
        RenderedClipCacheEntry, RenderedClipCacheKey, RenderedClipHashInput,
    };

    // 运行时拉伸设置是**进程级全局**，而渲染键会把它混进哈希：算键的测试必须持读锁，
    // 改写该全局的测试持写锁（读锁之间不互斥，因此不影响并行度）。
    // 锁本身与完整理由见 `crate::render_key::test_locks` —— 该锁上提到那里，
    // 是为了让**其它模块**（如 `audio::mixdown` 的导出复用往返测试）也能遵守同一约定。
    use crate::render_key::test_locks::{lock_stretch_global_read, lock_stretch_global_write};

    /// 测试夹具：持有全部"按值"输入，供各断言按字段变体构造哈希输入。
    struct Fixture {
        pitch_edit: Vec<f32>,
        pitch_orig: Vec<f32>,
        extra_curves: std::collections::HashMap<String, Vec<f32>>,
        extra_params: std::collections::HashMap<String, f64>,
        formant_morph: Option<crate::state::ClipFormantMorph>,
        input_pitch_curve: Option<Vec<f32>>,
    }

    impl Fixture {
        fn new() -> Self {
            Self {
                pitch_edit: vec![60.0, 61.0, 62.0],
                pitch_orig: vec![64.0, 65.0, 66.0],
                extra_curves: std::collections::HashMap::new(),
                extra_params: std::collections::HashMap::new(),
                formant_morph: None,
                input_pitch_curve: None,
            }
        }

        fn input(&self) -> RenderedClipHashInput<'_> {
            RenderedClipHashInput {
                clip_id: "clip-1",
                source_path: "demo.wav",
                source_file_mtime: None,
                source_file_fingerprint: None,
                active_take_id: None,
                renderer_id: "nsf_hifigan_onnx",
                start_frame: 0,
                end_frame: 48_000,
                sample_rate: 48_000,
                playback_rate: 1.0,
                reversed: false,
                loop_enabled: false,
                channel_mode: 0,
                source_range_q: (0, 1_000),
                pitch_edit: &self.pitch_edit,
                pitch_orig: Some(&self.pitch_orig),
                frame_period_ms: 5.0,
                extra_curves: &self.extra_curves,
                extra_params: &self.extra_params,
                formant_morph: self.formant_morph.as_ref(),
                input_pitch_curve: self.input_pitch_curve.as_deref(),
                compose_enabled: true,
                scale_signature: String::new(),
                source_file_size: None,
            }
        }

        fn hash(&self) -> u64 {
            compute_rendered_clip_hash(&self.input())
        }
    }

    #[test]
    fn rendered_clip_hash_changes_when_formant_morph_changes() {
        let _stretch = lock_stretch_global_read();
        let mut fixture = Fixture::new();
        fixture.formant_morph = Some(crate::state::ClipFormantMorph {
            enabled: true,
            target_f1_hz: 700.0,
            target_f2_hz: 1_400.0,
            strength: 0.55,
        });
        let hash_a = fixture.hash();
        fixture.formant_morph = Some(crate::state::ClipFormantMorph {
            enabled: true,
            target_f1_hz: 900.0,
            target_f2_hz: 1_400.0,
            strength: 0.55,
        });
        assert_ne!(hash_a, fixture.hash());
    }

    /// 整 clip 级哈希同样要吃到 hold-last 末值：clip 窗口整段落在曲线末尾之后时
    /// （曲线是撤销残留 / 曲线挂在别的轨道段上），渲染仍按末值进行。此前切片为空，
    /// 改末值命中的是**磁盘缓存**里按旧末值渲染的条目 —— 重启后照样命中。
    #[test]
    fn rendered_clip_hash_includes_the_held_last_value_when_the_window_lies_past_the_curve() {
        let _stretch = lock_stretch_global_read();
        let mut fixture = Fixture::new();
        // 曲线按 frame_period_ms=5ms 采样：40 点 = 0.2s；窗口挪到 [2s, 3s)。
        fixture
            .extra_curves
            .insert("hifigan_tension".into(), vec![0.0; 40]);
        let mut input = fixture.input();
        input.start_frame = 48_000 * 2;
        input.end_frame = 48_000 * 3;
        let hash_a = compute_rendered_clip_hash(&input);

        fixture.extra_curves.insert("hifigan_tension".into(), {
            let mut v = vec![0.0f32; 39];
            v.push(80.0);
            v
        });
        let mut input = fixture.input();
        input.start_frame = 48_000 * 2;
        input.end_frame = 48_000 * 3;
        assert_ne!(
            hash_a,
            compute_rendered_clip_hash(&input),
            "the held last value drives the whole-clip render; editing it MUST invalidate"
        );
    }

    #[test]
    fn rendered_clip_hash_changes_when_reversed_changes() {
        let _stretch = lock_stretch_global_read();
        // 反转（倒放）在同一源窗口下产生完全不同的 PCM：漏掉此维度会让
        // "反转开关"直接命中旧渲染结果。
        let fixture = Fixture::new();
        let forward = fixture.hash();
        let mut input = fixture.input();
        input.reversed = true;
        let reversed = compute_rendered_clip_hash(&input);
        assert_ne!(forward, reversed);
    }

    #[test]
    fn rendered_clip_hash_changes_when_source_identity_changes() {
        let _stretch = lock_stretch_global_read();
        // 源文件内容指纹 / 活跃 Take：持久化缓存必须能识别"同路径不同内容"、
        // "同 Clip 换 Take"。
        let fixture = Fixture::new();
        let base = fixture.hash();

        let mut with_fingerprint = fixture.input();
        with_fingerprint.source_file_fingerprint = Some(0x1122_3344_5566_7788);
        assert_ne!(base, compute_rendered_clip_hash(&with_fingerprint));

        let mut with_mtime = fixture.input();
        with_mtime.source_file_mtime = Some(1_700_000_000);
        assert_ne!(base, compute_rendered_clip_hash(&with_mtime));

        let mut with_take = fixture.input();
        with_take.active_take_id = Some("take-2");
        assert_ne!(base, compute_rendered_clip_hash(&with_take));
    }

    #[test]
    fn rendered_clip_hash_changes_when_pitch_orig_changes() {
        let _stretch = lock_stretch_global_read();
        // pitch_orig 是渲染输入的一部分（pitch_orig + pitch_edit 共同决定音高）。
        // 重新分析 / 更换分析算法后 pitch_edit 可能不变，只哈希 pitch_edit 会
        // 命中旧渲染结果。
        let mut fixture = Fixture::new();
        let base = fixture.hash();
        fixture.pitch_orig[1] = 72.0;
        assert_ne!(base, fixture.hash());
    }

    /// 排除变体的语义：排除某项必须真的改变哈希，未排除的项必须不影响结果。
    ///
    /// 这是归因诊断可信的前提 —— 如果"排除 pitch_orig"与全量哈希相同，那么
    /// 用排除法反推漂移字段就毫无意义。
    #[test]
    fn exclusion_variants_isolate_their_own_input() {
        let _stretch = lock_stretch_global_read();
        // 夹具默认不设"输入 pitch 曲线"与源身份，而它们正是诊断候选之一 ——
        // 必须补上，否则"排除后哈希不变"只是因为该字段本就缺席，什么也没测到。
        let mut fixture = Fixture::new();
        fixture.input_pitch_curve = Some(vec![67.0, 68.0]);
        let mut input = fixture.input();
        input.source_file_mtime = Some(1_700_000_000);
        input.source_file_fingerprint = Some(0x1122_3344_5566_7788);
        input.source_file_size = Some(4_194_304);

        let base = compute_rendered_clip_hash(&input);

        // 每个候选排除项都产出与全量不同的哈希（说明该项确实参与了混入）。
        for (label, exclusions) in HashExclusions::DIAGNOSTIC_CANDIDATES {
            assert_ne!(
                base,
                compute_rendered_clip_hash_excluding(&input, exclusions),
                "排除 {label} 后哈希未变化，说明该字段根本没进键"
            );
        }

        // 全量口径必须与 `compute_rendered_clip_hash` 完全一致（单一实现）。
        assert_eq!(
            base,
            compute_rendered_clip_hash_excluding(&input, HashExclusions::NONE)
        );

        // 排除是**逐项独立**的：改变 pitch_orig 后，"排除 pitch_orig"的变体
        // 必须保持不变（这正是归因能指出漂移字段的原理）。
        let mut drifted = Fixture::new();
        drifted.pitch_orig[1] = 72.0;
        drifted.input_pitch_curve = fixture.input_pitch_curve.clone();
        let mut drifted_input = drifted.input();
        drifted_input.source_file_mtime = input.source_file_mtime;
        drifted_input.source_file_fingerprint = input.source_file_fingerprint;
        drifted_input.source_file_size = input.source_file_size;

        let exclude_pitch_orig = HashExclusions {
            pitch_orig: true,
            ..HashExclusions::NONE
        };
        assert_eq!(
            compute_rendered_clip_hash_excluding(&input, exclude_pitch_orig),
            compute_rendered_clip_hash_excluding(&drifted_input, exclude_pitch_orig),
            "排除 pitch_orig 后，pitch_orig 的漂移不应再影响哈希"
        );
        // 而排除别的字段时，pitch_orig 的漂移仍然可见。
        let exclude_source = HashExclusions {
            source_identity: true,
            ..HashExclusions::NONE
        };
        assert_ne!(
            compute_rendered_clip_hash_excluding(&input, exclude_source),
            compute_rendered_clip_hash_excluding(&drifted_input, exclude_source)
        );
    }

    /// 源身份排除：mtime / 指纹 / 大小三者必须同时被排除。
    #[test]
    fn source_identity_exclusion_covers_mtime_fingerprint_and_size() {
        let _stretch = lock_stretch_global_read();
        let fixture = Fixture::new();
        let exclusions = HashExclusions {
            source_identity: true,
            ..HashExclusions::NONE
        };
        let base = compute_rendered_clip_hash_excluding(&fixture.input(), exclusions);

        for mutate in [
            (|input: &mut super::RenderedClipHashInput<'_>| input.source_file_mtime = Some(1)),
            (|input: &mut super::RenderedClipHashInput<'_>| {
                input.source_file_fingerprint = Some(7)
            }),
            (|input: &mut super::RenderedClipHashInput<'_>| input.source_file_size = Some(9)),
        ] {
            let mut input = fixture.input();
            mutate(&mut input);
            assert_eq!(
                base,
                compute_rendered_clip_hash_excluding(&input, exclusions),
                "源身份的任一维度被排除后都不应再影响哈希"
            );
        }
    }

    #[test]
    fn rendered_clip_hash_changes_when_playback_rate_changes() {
        let _stretch = lock_stretch_global_read();
        let fixture = Fixture::new();
        let base = fixture.hash();
        let mut input = fixture.input();
        input.playback_rate = 0.75;
        assert_ne!(base, compute_rendered_clip_hash(&input));
    }

    #[test]
    fn rendered_clip_hash_changes_when_loop_or_source_range_changes() {
        let _stretch = lock_stretch_global_read();
        // Loop（循环源）与源窗口（trim/split 锚点推进）都会改变渲染输入，
        // 任一变化必须使渲染缓存失效。
        let fixture = Fixture::new();
        let base = fixture.hash();

        let mut looped = fixture.input();
        looped.loop_enabled = true;
        assert_ne!(base, compute_rendered_clip_hash(&looped));

        let mut trimmed = fixture.input();
        trimmed.source_range_q = (500, 1_000);
        assert_ne!(base, compute_rendered_clip_hash(&trimmed));
    }

    #[test]
    fn rendered_clip_hash_follows_stretch_settings() {
        let _stretch = lock_stretch_global_write();
        // 渲染输出依赖拉伸模式（Mel Stretch 内部拉伸 vs 外部算法预拉伸），
        // 气声噪声 stem 也跟随外部算法。切换任一设置都必须使缓存失效。
        use crate::time_stretch::{update_runtime_stretch_settings, UserStretchAlgorithm};
        let fixture = Fixture::new();
        let base = || fixture.hash();

        update_runtime_stretch_settings(UserStretchAlgorithm::Signalsmith, true, None, None);
        let mel_on_signalsmith = base();
        update_runtime_stretch_settings(UserStretchAlgorithm::Soundtouch, true, None, None);
        let mel_on_soundtouch = base();
        update_runtime_stretch_settings(UserStretchAlgorithm::Signalsmith, false, None, None);
        let mel_off = base();

        // 恢复默认，避免影响其它测试
        update_runtime_stretch_settings(UserStretchAlgorithm::Signalsmith, true, None, None);

        assert_ne!(mel_on_signalsmith, mel_on_soundtouch);
        assert_ne!(mel_on_signalsmith, mel_off);
    }

    #[test]
    fn rendered_clip_hash_is_stable_under_subquantum_formant_jitter() {
        let _stretch = lock_stretch_global_read();
        // 量化粒度: f1/f2 步长 0.1 Hz, strength 步长 0.001。
        // 在该粒度以下的浮点抖动 (前后端 round-trip / serde 反序列化 / 状态重建)
        // 不应改变 hash, 否则会触发 RenderedClipCache 的"假性失效"。
        let mut fixture = Fixture::new();
        fixture.formant_morph = Some(crate::state::ClipFormantMorph {
            enabled: true,
            target_f1_hz: 700.0,
            target_f2_hz: 1_400.0,
            strength: 0.55,
        });
        let base = fixture.hash();

        fixture.formant_morph = Some(crate::state::ClipFormantMorph {
            // 抖动远小于量化步长 (0.001 Hz << 0.1 Hz, 0.0001 << 0.001)
            target_f1_hz: 700.0 + 1e-6,
            target_f2_hz: 1_400.0 - 5e-6,
            strength: 0.55 + 1e-7,
            enabled: true,
        });

        assert_eq!(base, fixture.hash());
    }

    // ── extra_curves 必须按帧区间切片（编辑局部性回归）───────────────────

    /// 曲线改动若落在**查询区间之外**，哈希必须不变。
    ///
    /// 【为什么这条测试至关重要】`extra_curves` 曾经把**整条曲线**混入哈希
    /// （`pitch_edit` 则是按区间切片的）。后果是：改动任意一小段张力，
    /// 所有分块（以及段级缓存）的哈希同时变化 ⇒ 整条 clip 重新推理 ——
    /// 用户改一个小节要等整段渲染。实测 30s clip 改 1 秒会令全部块失效。
    ///
    /// 切片后，只有与查询区间相交的块失效，未相交的块保持命中，
    /// 编辑延迟与"改动长度"而非"clip 长度"成正比。
    #[test]
    fn curve_edits_outside_the_range_do_not_change_the_hash() {
        let snapshot = crate::pitch_editing::PitchCurvesSnapshot {
            frame_period_ms: 5.0,
            pitch_orig: &[],
            pitch_edit: &[],
        };
        // 曲线按 frame_period_ms=5ms 采样：索引 i 对应 5*i 毫秒。
        // 区间取 [0s, 1s) ⇒ 覆盖索引 0..200。
        let hash_with_curve = |curve: &[f32]| {
            let extra = vec![("hifigan_tension", curve)];
            compute_param_hash(
                "clip-x",
                0,
                44_100, // 0..1s
                44_100,
                0,
                "nsf_hifigan_onnx",
                &snapshot,
                0.0,
                extra,
                &std::collections::HashMap::new(),
            )
        };

        let mut a = vec![0.0f32; 400];
        let mut b = a.clone();
        // 在索引 300（= 1.5s，**区间外**）改动
        b[300] = 80.0;
        assert_eq!(
            hash_with_curve(&a),
            hash_with_curve(&b),
            "an edit outside the queried range must NOT invalidate this chunk"
        );

        // 在索引 100（= 0.5s，**区间内**）改动 ⇒ 必须失效
        a[100] = 80.0;
        assert_ne!(
            hash_with_curve(&a),
            hash_with_curve(&b),
            "an edit inside the queried range MUST invalidate this chunk"
        );
    }

    /// hold-last 曲线的**末值**作用于窗口越过曲线末尾之后的音频；改末值必须让
    /// 那些窗口失效。
    ///
    /// 【为什么这条是回归测试】曲线只画 0.2s、查询窗口从 1s 起 —— 此前的切片
    /// `curve[lo..hi]` 为空，末值从未进哈希，改末值命中的是按旧末值渲染的陈旧块
    /// （且整 clip 级条目持久化在磁盘缓存里，重启后照样命中）。
    #[test]
    fn editing_the_last_value_of_a_hold_last_curve_invalidates_windows_past_its_end() {
        let snapshot = crate::pitch_editing::PitchCurvesSnapshot {
            frame_period_ms: 5.0,
            pitch_orig: &[],
            pitch_edit: &[],
        };
        // 曲线按 frame_period_ms=5ms 采样：40 点 = 0.2s。窗口 [1s, 2s) 整段在
        // 曲线末尾之后 —— 渲染按 hold-last 用末值。
        let hash_with_curve = |curve: &[f32]| {
            let extra = vec![("hifigan_tension", curve)];
            compute_param_hash(
                "clip-x",
                44_100, // 1s
                44_100 * 2,
                44_100,
                0,
                "nsf_hifigan_onnx",
                &snapshot,
                0.0,
                extra,
                &std::collections::HashMap::new(),
            )
        };

        let a = vec![0.0f32; 40];
        let mut b = a.clone();
        b[39] = 80.0; // 末值
        assert_ne!(
            hash_with_curve(&a),
            hash_with_curve(&b),
            "the held last value drives windows past the curve end; editing it MUST invalidate"
        );

        // 越过末尾的窗口只按末值渲染：非末值点改动不得让它失效（局部性仍在）。
        let mut c = a.clone();
        c[10] = 80.0;
        assert_eq!(
            hash_with_curve(&a),
            hash_with_curve(&c),
            "a non-final point does not affect windows entirely past the curve end"
        );
    }

    /// FallToDefault 的曲线（formant）越界读缺省值：末值变化**不得**让越过末尾的
    /// 窗口失效 —— 那些窗口的渲染根本不读曲线。
    #[test]
    fn a_fall_to_default_curve_keeps_windows_past_its_end_on_the_same_hash() {
        let snapshot = crate::pitch_editing::PitchCurvesSnapshot {
            frame_period_ms: 5.0,
            pitch_orig: &[],
            pitch_edit: &[],
        };
        let hash_with_curve = |curve: &[f32]| {
            let extra = vec![("formant_shift_cents", curve)];
            compute_param_hash(
                "clip-x",
                44_100,
                44_100 * 2,
                44_100,
                0,
                "nsf_hifigan_onnx",
                &snapshot,
                0.0,
                extra,
                &std::collections::HashMap::new(),
            )
        };

        let a = vec![0.0f32; 40];
        let mut b = a.clone();
        b[39] = 359.0;
        assert_eq!(
            hash_with_curve(&a),
            hash_with_curve(&b),
            "past the curve end the formant shift falls back to 0; the last value must not invalidate"
        );
    }

    /// 同一区间的哈希必须稳定（否则缓存永不命中，白做优化）。
    #[test]
    fn curve_hash_is_deterministic() {
        let snapshot = crate::pitch_editing::PitchCurvesSnapshot {
            frame_period_ms: 5.0,
            pitch_orig: &[],
            pitch_edit: &[],
        };
        let curve = vec![10.0f32, 20.0, 30.0];
        let h = || {
            let extra = vec![("hifigan_tension", curve.as_slice())];
            compute_param_hash(
                "clip-x",
                0,
                44_100,
                44_100,
                0,
                "nsf_hifigan_onnx",
                &snapshot,
                0.0,
                extra,
                &std::collections::HashMap::new(),
            )
        };
        assert_eq!(h(), h());
    }

    /// 曲线比查询区间短（用户只画了前面一段）时不得 panic，且长度差异应改变哈希。
    #[test]
    fn curve_shorter_than_range_is_safe() {
        let snapshot = crate::pitch_editing::PitchCurvesSnapshot {
            frame_period_ms: 5.0,
            pitch_orig: &[],
            pitch_edit: &[],
        };
        let hash = |curve: &[f32]| {
            let extra = vec![("hifigan_tension", curve)];
            compute_param_hash(
                "clip-x",
                0,
                44_100 * 10,
                44_100,
                0,
                "nsf_hifigan_onnx",
                &snapshot,
                0.0,
                extra,
                &std::collections::HashMap::new(),
            )
        };
        // 远超区间末端的查询区间 + 极短曲线：不得 panic
        let _ = hash(&[]);
        let _ = hash(&[1.0]);
        assert_ne!(hash(&[]), hash(&[1.0]), "curve content must matter");
    }

    // ── pitch_orig 的索引原点（clip 本地 vs 时间轴绝对）───────────────────

    /// clip 本地的 `pitch_orig` 必须按**声明的原点**换算切片窗口。
    ///
    /// 【为什么这条测试至关重要】分块推理路径传入的 `ctx.clip_midi` 是 clip 本地
    /// 曲线（索引 0 ↔ clip 起点），而查询窗口是时间轴绝对秒。此前按绝对索引切
    /// 本地曲线，窗口整体前移一个 clip 起点：改 clip 内某处的音高，失效的是
    /// "读它后面 cs 秒内容"的块，真正读被改区间的块照样命中陈旧 F0 的渲染。
    #[test]
    fn a_clip_local_pitch_orig_is_sliced_relative_to_its_origin() {
        // 曲线按 frame_period_ms=5ms 采样：索引 i 对应 clip 本地 5*i 毫秒。
        // clip 摆在时间轴 2s 处；查询窗口取绝对 [2s, 3s) ⇒ clip 本地 [0s, 1s)。
        let hash_with = |curve: &[f32], origin_sec: f64| {
            let snapshot = crate::pitch_editing::PitchCurvesSnapshot {
                frame_period_ms: 5.0,
                pitch_orig: curve,
                pitch_edit: &[],
            };
            compute_param_hash(
                "clip-x",
                44_100 * 2, // 绝对 2s
                44_100 * 3, // 绝对 3s
                44_100,
                0,
                "nsf_hifigan_onnx",
                &snapshot,
                origin_sec,
                std::iter::empty::<(&str, &[f32])>(),
                &std::collections::HashMap::new(),
            )
        };

        let a = vec![60.0f32; 600];
        let mut edited_inside = a.clone();
        // clip 本地 0.5s（绝对 2.5s，窗口内）改动 ⇒ 读这条块必须失效。
        edited_inside[100] = 70.0;
        assert_ne!(
            hash_with(&a, 2.0),
            hash_with(&edited_inside, 2.0),
            "an edit inside the chunk's clip-local read window MUST invalidate"
        );

        let mut edited_outside = a.clone();
        // clip 本地 2.5s（绝对 4.5s，窗口外）改动 ⇒ 不得影响本块。
        edited_outside[500] = 70.0;
        assert_eq!(
            hash_with(&a, 2.0),
            hash_with(&edited_outside, 2.0),
            "an edit outside the chunk's clip-local read window must not invalidate"
        );

        // 对照：同一曲线若声明为时间轴绝对（origin=0），窗口内改动点不同 ——
        // 钉住"原点真的参与了换算"，而不是参数被静默忽略。
        assert_ne!(
            hash_with(&edited_inside, 2.0),
            hash_with(&edited_inside, 0.0),
            "the declared origin must change which curve region the window covers"
        );
    }

    /// clip 离时间轴原点≥自身长度时，按绝对索引切本地曲线会得到**恒空**切片 ——
    /// 音高分析结果从此完全不在哈希里。修复后必须仍然覆盖本地读取窗口。
    #[test]
    fn a_clip_far_from_the_origin_still_hashes_its_local_pitch_orig() {
        // clip 摆在时间轴 10s 处、长 1s；曲线只有 1s（200 点 @5ms）。
        // 旧代码切绝对索引 [10s·200, 11s·200) = [2000, 2200) —— 越过曲线末尾，
        // 切片恒空：改任何点的 F0 都不会让块失效。
        let hash_with = |curve: &[f32]| {
            let snapshot = crate::pitch_editing::PitchCurvesSnapshot {
                frame_period_ms: 5.0,
                pitch_orig: curve,
                pitch_edit: &[],
            };
            compute_param_hash(
                "clip-x",
                44_100 * 10, // 绝对 10s
                44_100 * 11, // 绝对 11s
                44_100,
                0,
                "nsf_hifigan_onnx",
                &snapshot,
                10.0, // clip 本地原点
                std::iter::empty::<(&str, &[f32])>(),
                &std::collections::HashMap::new(),
            )
        };

        let a = vec![60.0f32; 200];
        let mut b = a.clone();
        b[100] = 72.0; // clip 本地 0.5s —— 本块（本地 [0s,1s)）实际读取的区间
        assert_ne!(
            hash_with(&a),
            hash_with(&b),
            "re-analysis changing the clip-local F0 MUST invalidate the chunk that reads it"
        );
    }

    /// 垫音的长度守卫必须比对 `pcm_stereo` 的**实际**长度，而不是声明字段
    /// `frames`。两者不符时放行，后续 `rendered[idx]` 会越界读或提前截断 ——
    /// 直接表现为接缝处的不连续。
    #[test]
    fn fallback_pad_rejects_entries_whose_declared_frames_lie() {
        use std::sync::Arc;

        let clip_id = "test-fallback-length-guard";
        let key = RenderedClipCacheKey {
            clip_id: clip_id.to_string(),
            param_hash: 0xDEAD_BEEF,
        };
        {
            let mut cache = global_rendered_clip_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache.invalidate(clip_id);
            // 声明 100 帧，实际只有 50 帧（100 个 f32）
            cache.insert(
                key,
                RenderedClipCacheEntry {
                    pcm_stereo: Arc::new(vec![0.1f32; 100]),
                    breath_noise_stereo: None,
                    frames: 100,
                    sample_rate: 44_100,
                    rendered_take_id: None,
                },
            );
        }

        // 声明值命中、但真实长度不足 → 必须拒绝
        assert!(
            get_latest_rendered_pcm(clip_id, None, Some(100)).is_none(),
            "an entry whose pcm length contradicts its declared frames must not be used as a pad"
        );
        // 真实长度（50 帧）才是可信的判据
        assert!(get_latest_rendered_pcm(clip_id, None, Some(50)).is_some());

        let mut cache = global_rendered_clip_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache.invalidate(clip_id);
    }
}
