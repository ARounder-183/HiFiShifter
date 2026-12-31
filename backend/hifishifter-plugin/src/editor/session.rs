//! 真实ARA文档共享原编辑命令actor：UI只排队，分析/文件/离线渲染均不在音频或UI回调执行。
use crate::render::document::{ApplyOutcome, DocumentSession};
use crate::sync::MutexExt;
use hifishifter_kernel::editor::{
    history,
    host_pcm::{materialize_with_byte_limit, PcmView},
    midi_import::MidiImportHost,
    ParamHost,
};
use hifishifter_kernel::param_blocks::projection::clip_audible_source_window as clip_audible_window;
use hifishifter_kernel::state::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Mutex, Weak};
use std::time::{Duration, Instant};

#[path = "session_link_edits.rs"]
mod link_edits;

// `impl EditorSession` 按域拆分出的 `impl` 块（Rust 允许同一类型跨文件 impl；
// 子模块天然可见本模块的私有字段与导入）。
// 本文件承载会话的类型真值：常量、Job/Stage/UiSink 等支撑类型、
// `EditorSession` 结构体本体、`Drop`/`ParamHost`/`MidiImportHost` 三个 impl；
// 行为测试在 `session/*_tests.rs`（`tests.rs` 挂 test-support 特性）。
mod actor;
mod analysis;
mod host;
mod import;
pub(crate) mod mcp_edit;
pub(crate) mod mcp_render;
mod params;
mod publish;
mod render;

/// 自动渲染连续失败多少次后**停止重试**，把错误稳定地交给状态栏。
///
/// 【为什么必须有上限】此前失败路径只设一个 150 ms / 1 s 的 `deadline`，下一轮又
/// `start_render` —— 而 `start_render` 会先发 `active:true`。于是一个**永不收敛**的
/// 失败会以约 1 Hz 无限回潮，用户看到左下角永远在"渲染中"。有上限后，连续失败到预算
/// 就转成稳定的错误读数（前端 `PluginApplyStatus` 的"尚未应用：{error}"）。
///
/// 【为什么只统计**真错误**】`"pitch analysis pending"` 是正常在途状态，不是失败：
/// 一段几分钟素材的分析本来就可能跑很久，按次数计数会把"慢"误判成"不收敛"而提前
/// 放弃渲染。它由 [`RetryState`] 的 `analysis_pending_since` 单独按**时间**约束。
///
/// 【为什么耗尽预算只是**退避**而不是永久停止】此前预算耗尽即 `settled = true`，
/// 自动渲染**再也不会**启动，直到用户下一次操作。可 8 次重试的间隔是 150 ms ——
/// 它实际衡量的是"这 1.2 秒里宿主一直在变"，而不是"这件事永远不会成功"。实测 Cubase 15
/// 上一次 `unsupported host position` 就是 8 次全失败后把界面**永久**冻结在旧版本
/// （日志 22:22:35 `gave up after 8 attempts`），而那个错误本身是瞬时的。
/// 改成退到 [`RENDER_RETRY_BACKOFF`] 后，宿主一旦静止就会自然收敛；同时错误读数仍然
/// 显示给用户（`render_error` 照写），不再有"看起来在工作、其实再也不动了"的状态。
const RENDER_RETRY_BUDGET: u32 = 8;

/// 重试预算耗尽后的退避间隔（0.2 Hz）。
///
/// 仍然重试（不是一个永久终态），但足以让宿主把编辑事务收口。终态错误
/// （panic 毒化 / 文档关闭 / 租约撤销）在 actor 循环里另有判据，不受本常量影响。
const RENDER_RETRY_BACKOFF: Duration = Duration::from_secs(5);

/// 预算内的快速重试间隔。
const RENDER_RETRY_INTERVAL: Duration = Duration::from_millis(150);

/// 一轮渲染要持续多久才**值得**占用状态栏。
///
/// 【为什么"有任务"不等于"在渲染"】`render_task` 在**每一轮**渲染尝试里都存在，
/// 包括那些十几毫秒就返回 `Nothing` 的空轮。宿主拖动 clip 的那几秒里每几百毫秒
/// 就会发布一次空模型，actor 按 [`RENDER_RETRY_INTERVAL`] 重试 —— 任务对象于是以
/// ~7 Hz 的节奏生灭。状态快照只在命令收尾刷新，用户一动界面（缩放 / 滚动）就恰好
/// 采到其中几次，左下角"渲染中"于是一闪一闪。看不见的工作不该有读数：门槛取一个
/// 远高于空轮往返、又远低于人眼可辨的量级。
const RENDER_VISIBLE_AFTER_MS: u64 = 250;

/// 波形授权判定的三个答案（见 `EditorSession::check_source`）。
///
/// 【为什么必须三态】`Ready` 与 `Denied` 之间那一段不是错误，是**时序**：我们刚
/// 导入的源要等宿主建 region 才被授权。把它报成拒绝，前端就只能永久记失败。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SourceCheck {
    /// 已授权，可以读。
    Ready,
    /// 这是我们自己刚导入、宿主还没授权的那条源：**尚未就绪**，按空载荷回答。
    NotYetAuthorized,
    /// 与本会话的任何一个宿主 item 都无关 —— 安全边界，照旧拒绝。
    Denied,
}

/// 一条待定导入等多久还没被 ARA 认领，就该告诉用户"宿主的 Item 建了，音频没来"。
///
/// 【为什么是 60 秒】现场 100~300 ms 就追上了；60 s 只会在"用户已经在宿主里撤销了
/// 这次导入"这类场合触发。它刻意**不改回执、不删占位** —— 那条 item 确实在宿主里。
const IMPORT_STALL_AFTER: Duration = Duration::from_secs(60);

/// 分析 pending 的**绝对**上限：超过它就**不再等这条原线**，本次渲染直接放行。
///
/// 【为什么只留一个上限，不再有"2 秒没有 worker 就算不收敛"】那条判据问的是本会话
/// 自己的 worker 表，而"表里没有"在两种完全正常的情形下都成立（任务刚排出去、或同一份
/// 内容的分析由别的会话在跑），于是它把正常等待判成死局并永久停掉自动渲染。现在
/// "要不要等"由内核门禁回答（见 `pitch_analysis_can_run`），等待永远有理由 ——
/// 只剩一个上限兜住**真的卡死**（后端初始化失败、worker 永久阻塞）。
///
/// 【为什么到顶是"放弃等它"而不是"放弃渲染"】把渲染一起停掉是最坏的选择：用户既听不到
/// 处理结果，也看不到任何进展。到顶后那根被记进 `analysis_abandoned`，渲染立刻放行，
/// 内核走它在缺少原线时的既定回退 —— 降级输出永远好过一条无法被满足的等待。
const ANALYSIS_PENDING_CEILING: Duration = Duration::from_secs(60);

/// "pitch analysis pending" 的重试间隔。
///
/// 【为什么不是 150 ms】`start_render` 会先跑 `prepare_apply`，而它内部要
/// `complete_cached_analysis`（按根重组装原线，不便宜）。150 ms 的热重试在慢分析期间
/// 会以每秒 6–7 次的速度反复做这件事，把单线程 actor 饿死 —— 表现是**无关的 UI 命令
/// 5 秒超时**。分析本来就慢，用 1 s 轮询足够；而分析一有进展，
/// `refresh_analysis()` 会立刻重新武装成 150 ms，不会拖慢正常收敛。
const ANALYSIS_PENDING_RETRY: Duration = Duration::from_secs(1);

/// 音节分析结果被当前 Clip/Take 身份拒收的稳定措辞（提交闸的终态错误）。
///
/// 【为什么是常量】产生点（[`Self::commit_syllable_value`]）与分类点（把过期结果
/// 判成 `errorKind: "terminal"` 的回执分支）分处同文件两端，此前两边各写字面量：
/// 任何一处改措辞，终态就被判成 transient，前端对一份永远重试不成功的结果持续
/// 自动重试。产生点会带 ": clip removed" 这类上下文后缀，分类按子串命中 ——
/// 常量保证子串出现（与 `editor::errors` 的常量纪律同源，只是双方都在本文件内，
/// 无需占用协议码）。
const STALE_SYLLABLE_ANALYSIS: &str = "stale syllable analysis result";

/// 自动渲染重试的本地状态（只属于 actor 循环，不跨线程）。
struct RetryState {
    /// 上一轮见过的 `submitted`：用户的新操作会推进它，据此清零预算、重新武装。
    submitted: u64,
    /// 连续**真错误**的次数。
    streak: u32,
    /// "pitch analysis pending" 从什么时候开始（有进展即清零）。
    analysis_pending_since: Option<Instant>,
}

/// 一次渲染尝试失败后的处置。
///
/// 【为什么只有"稍后重试"】这个枚举此前还有一个 `Settled`（"不再重排、不再发
/// `active:true`"），而它唯一的来源是"分析不收敛"的判定 —— 那条判定本身是错的
/// （它问的是**本会话自己的** worker 表，见 [`RetryState::classify`]）。真正的失败
/// 现在一律是退避重试：错误读数照写（前端显示"尚未应用：{error}"），宿主的瞬时冲突
/// 一旦收口就自然收敛；而**终态**错误（panic 毒化 / 文档关闭 / 租约撤销）在 actor
/// 循环里另有判据，不受这里影响。于是"自动渲染永久停摆"这个状态不存在了。
enum RenderAction {
    /// 稍后重试。
    Retry(Duration),
}

impl RetryState {
    fn new(submitted: u64) -> Self {
        Self {
            submitted,
            streak: 0,
            analysis_pending_since: None,
        }
    }

    /// 用户做了新操作 / 分析有新进展 ⇒ 清零预算并重新武装。
    fn rearm(&mut self) {
        self.streak = 0;
        self.analysis_pending_since = None;
    }

    /// 分类一次失败。
    fn classify(&mut self, session: &EditorSession, error: String) -> RenderAction {
        if error == "pitch analysis pending" {
            // 正常在途：不计入次数预算，只按时间约束。
            //
            // 【为什么这里不再判"没有 worker 在跑"】这条判据此前是"分析不收敛"的
            // 主要来源，而它问的是**本会话自己的** worker 表 —— 于是两种完全正常的
            // 情形都被它判死：分析任务刚被排出去（表里还没有），以及同一个源文件的
            // 分析由**别的会话**在跑（`GLOBAL_CLIP_PITCH_INFLIGHT` 去重，结果会进
            // 全局缓存，本会话的组装照样能取到）。判死的后果是 `settled`：自动渲染
            // 从此不再启动，状态栏永久停在"正在自动应用"，而用户画的那条线一次都没
            // 生效。现在"要不要等"由内核的门禁统一回答（它只在**真的有任务会产出**
            // 时为真，见 `pitch_analysis_can_run`），所以等待本身永远是有理由的 ——
            // 这里只剩一个绝对上限，用来兜住"任务卡死"。
            let since = *self.analysis_pending_since.get_or_insert_with(Instant::now);
            if since.elapsed() > ANALYSIS_PENDING_CEILING {
                // 【为什么是"放弃等它"而不是"放弃渲染"】分析卡死（例如声码器/分析
                // 后端初始化失败）时，把渲染一起停掉是最坏的选择：用户既听不到处理
                // 结果，也看不到任何进展，只能对着一个永远转不完的状态。这里改为
                // **放行**这次渲染（内核在缺少原线时有既定回退语义），并把这个根记进
                // `analysis_abandoned`，于是后续渲染不再等它。
                for root in session.pending_analysis_roots() {
                    session.analysis_abandoned.lock_or_recover().insert(root);
                }
                log::warn!(
                    "[ara] pitch analysis did not produce a line after {:?}; rendering without it \
                     instead of freezing (workers in flight: {})",
                    since.elapsed(),
                    session.analysis_in_flight()
                );
                self.analysis_pending_since = None;
                return RenderAction::Retry(RENDER_RETRY_INTERVAL);
            }
            return RenderAction::Retry(ANALYSIS_PENDING_RETRY);
        }
        self.analysis_pending_since = None;
        // 【"被取代"不是错误】渲染期间用户又改了一笔 / 宿主又交付了一次几何 ⇒ 这次
        // 结果作废、立刻重排。把它计入 streak 会让"连续编辑"退避到 5 秒一轮，
        // 用户看到的就是"画完半天不响"。真正需要退避的只有失败（渲染报错、发布失败）。
        if error == "automatic apply superseded"
            || error == "Conflict: workspace changed during automatic apply"
        {
            self.streak = 0;
            session.clear_render_error();
            return RenderAction::Retry(RENDER_RETRY_INTERVAL);
        }
        self.streak = self.streak.saturating_add(1);
        // 预算内：快速重试（宿主的编辑事务通常会在这 1.2 秒内收口）。
        if self.streak < RENDER_RETRY_BUDGET {
            if error != "automatic apply superseded" {
                session.note_render_error(RenderErrorCode::RenderFailed, &error, error.clone());
            }
        } else {
            // 预算耗尽：**退避**，不是放弃（见 `RENDER_RETRY_BACKOFF`）。错误读数仍然写出去，
            // 前端照常显示"尚未应用：{error}"，但自动渲染会在退避后继续尝试。
            if self.streak == RENDER_RETRY_BUDGET {
                log::warn!(
                    "[ara] automatic render is backing off after {} attempts (every {:?}): {error}",
                    self.streak,
                    RENDER_RETRY_BACKOFF
                );
            }
            session.note_render_error(RenderErrorCode::RenderFailed, &error, error.clone());
        }
        render_retry_action(self.streak)
    }
}

/// 一次**真错误**之后的处置：预算内快速重试，预算外退避。
///
/// 【为什么抽成纯函数】`classify` 需要一整份 `EditorSession`，而 `RetryState` 的其余分支
/// 又依赖分析 worker 的在途状态 —— 直接在测试里断言"预算耗尽的间隔"很贵。这条判据本身
/// 是纯的，抽出来就能精确钉住"耗尽预算只是退避、不是永久停止"（见 `RENDER_RETRY_BUDGET`）。
fn render_retry_action(streak: u32) -> RenderAction {
    if streak < RENDER_RETRY_BUDGET {
        RenderAction::Retry(RENDER_RETRY_INTERVAL)
    } else {
        RenderAction::Retry(RENDER_RETRY_BACKOFF)
    }
}

#[derive(Clone)]
pub struct UiSink {
    pub view_id: String,
    pub reply: mpsc::Sender<Value>,
    pub events: mpsc::SyncSender<Value>,
    pub closed: Arc<AtomicBool>,
}
impl UiSink {
    /// 唯一的回执出口（actor 与慢车道共用）。
    pub(crate) fn response(&self, value: Value) {
        if !self.closed.load(Ordering::Acquire) {
            let _ = self.reply.send(value);
        }
    }
    pub(crate) fn event(&self, value: Value) {
        if !self.closed.load(Ordering::Acquire) {
            let _ = self.events.try_send(value);
        }
    }
}
/// Reply handle for an external (non-view) request submitted through
/// [`EditorSession::submit_external`]. Dropping it marks the sink closed so a
/// late reply is discarded instead of blocking a disconnected caller.
pub struct ExternalReply {
    receiver: mpsc::Receiver<Value>,
    closed: Arc<AtomicBool>,
}

impl ExternalReply {
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Value, mpsc::RecvTimeoutError> {
        self.receiver.recv_timeout(timeout)
    }
    pub fn try_recv(&self) -> Result<Value, mpsc::TryRecvError> {
        self.receiver.try_recv()
    }
}

impl Drop for ExternalReply {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
    }
}

pub struct UiRequest {
    pub id: u64,
    pub command: String,
    pub args: Value,
    pub sink: UiSink,
    pub link: Option<Arc<super::routing::EditorLink>>,
}
enum Job {
    Request(UiRequest, Option<u64>),
    /// ARA/VST3 的 GUI 请求先进入 actor 冻结快照；worker 随后只拿到 owned 数据。
    ///
    /// 【为什么不直接把它派到慢车道】`begin_syllable_analysis` 要读时间线、校验
    /// 授权路径并登记 in-flight，这些都只属于 actor。外层 `enqueue` 若直接提交
    /// 慢任务，就会在 UI 线程上碰会话锁，既违反复核边界，也会把真正的派发藏在
    /// 两条线程之间。
    EnqueueSyllableAnalysis(UiRequest, Option<u64>),
    /// 音高线导出：actor 冻结 owned 时间线快照，慢车道算完直接经 UiSink 回执。
    EnqueuePitchMidiExport(UiRequest, Option<u64>),
    Barrier(mpsc::Sender<()>),
    /// 一批音节分析算完的结果，只能在 actor 上提交。
    SyllableAnalysisBatch(Box<SyllableAnalysisBatchCompletion>),
    /// 只唤醒 actor 回到循环顶部，不携带命令、不推进任何票据。
    ///
    /// 【为什么需要它】`request_reload` 要"立刻"被看到，但它不是用户编辑。
    /// 此前它借用 `submitted` 票据来唤醒 actor，结果把账本推进到 `processed`
    /// 永远追不上的位置（见 `request_reload` 的说明）。专用唤醒把"叫醒"与
    /// "记账"彻底分开。
    Wake,
    Close,
}

/// Immutable snapshot of one analysis request; the actor validates identity on commit.
pub(crate) struct SyllableAnalysisRequest {
    pub clip_id: String,
    pub take_id: String,
    pub source_path: String,
    pub source_digest: String,
    pub frame_period_ms: f64,
    pub root_track_id: String,
    /// Audible source window for this analysis request.
    pub source_window: (f64, f64),
    /// worker 用的 owned 时间线快照；只包含该 Clip 的几何与源。
    pub snapshot: TimelineState,
}

impl Clone for SyllableAnalysisRequest {
    fn clone(&self) -> Self {
        Self {
            clip_id: self.clip_id.clone(),
            take_id: self.take_id.clone(),
            source_path: self.source_path.clone(),
            source_digest: self.source_digest.clone(),
            frame_period_ms: self.frame_period_ms,
            root_track_id: self.root_track_id.clone(),
            source_window: self.source_window,
            snapshot: self.snapshot.clone(),
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct SyllableAnalysisCompletion {
    pub request: SyllableAnalysisRequest,
    pub result: Result<Value, String>,
}

/// A finished batch on its way back to the actor. The slow-lane worker only
/// computes; every state mutation (flight removal, take write, block view,
/// response) happens on the actor thread.
pub(crate) struct SyllableAnalysisBatchCompletion {
    pub id: u64,
    pub sink: UiSink,
    pub batched: bool,
    pub slots: Vec<SyllableBatchSlot>,
    pub results: Vec<Result<Value, String>>,
}

/// One in-flight analysis per Clip/Take; duplicate requests share its sink.
struct SyllableAnalysisWaiter {
    id: u64,
    sink: UiSink,
    /// True when the waiter is one slot of a batch command. Batch waiters are
    /// answered **once** with a results array after every slot is settled;
    /// single waiters keep the historical one-response-per-clip shape.
    batch: bool,
}

/// One slot of a batch analysis request, in the caller's original order.
///
/// 【为什么用槽位而不是两个数组】批量的回执必须与请求同序：前端把结果按
/// clipId 合并，乱序不会丢数据，但“已经是最新分析”的 Clip 不经过慢车道，
/// 它们与真正计算的 Clip 必须共享同一份顺序来源。槽位把“立即结果 / 待计算 /
/// 重复请求”三种状态写在类型里，提交时只按顺序走一遍。
pub(crate) enum SyllableBatchSlot {
    /// Already current; no slow-lane work is needed.
    Immediate(serde_json::Value),
    /// Frozen request that will run on the syllable slow lane.
    Request(Box<SyllableAnalysisRequest>),
    /// The same command id is already waiting on an in-flight analysis. This
    /// only happens for a duplicated batch invocation; report it per clip
    /// instead of leaving that promise unanswered.
    AlreadyRunning { clip_id: String },
}

struct SyllableAnalysisFlight {
    source_path: String,
    source_digest: String,
    waiters: Vec<SyllableAnalysisWaiter>,
}
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct SyllableAnalysisWorkerResult {
    clip_id: String,
    take_id: String,
    #[serde(default)]
    source_spans_sec: Vec<hifishifter_kernel::pitch_analysis::SyllableSpan>,
    analyzed_window_sec: [f64; 2],
    algorithm: String,
    algorithm_version: u32,
    analyzed: bool,
}

/// 授权 PCM 的文件名含源身份与样本内容的哈希；临时父目录每个会话都会变化，
/// 不能参与持久化身份。其他路径仍比较完整路径；此摘要不参与路径授权。
pub(super) fn syllable_source_digest(
    source_path: &str,
    take: &hifishifter_kernel::state::ClipTake,
    frame_period_ms: f64,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"take_syllable_v3");
    let filename = std::path::Path::new(source_path)
        .file_name()
        .and_then(|name| name.to_str());
    let content_name = filename.filter(|name| {
        name.strip_prefix("source-")
            .and_then(|hash| hash.strip_suffix(".wav"))
            .is_some_and(|hash| {
                hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
    });
    hasher.update(content_name.unwrap_or(source_path).as_bytes());
    hasher.update(&take.duration_frames.unwrap_or(0).to_le_bytes());
    hasher.update(&take.source_sample_rate.unwrap_or(0).to_le_bytes());
    hasher.update(&((frame_period_ms.max(0.1) * 1000.0).round() as u32).to_le_bytes());
    hasher.finalize().to_hex().to_string()
}

/// 后台 apply 作业的阶段。
///
/// 【为什么进度必须带阶段】混音算完（`MixdownProgress::finish()` 会 `emit(1.0)`）到
/// 快照真正发布之间还有一段（发布 + `record_prepared`），而 `rendering_active` 要等
/// 作业结束才落。没有阶段名时那一段只能显示成"渲染中 100%" —— 一句会停留上百毫秒的
/// 假话（用户报障："进度要么没有，要么一直 100%"）。
///
/// 有了阶段之后，判据变成"只有 `Synthesizing` 才有百分比"：
///   * `Preparing` —— 在物化素材 / 预检预算，进度**还不知道**，但阶段是明确的；
///   * `Synthesizing` —— 有真实的 0..1 读数；
///   * `Publishing` —— 算完了，正在发布；此时报百分比就是那句假话。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Idle,
    Preparing,
    Synthesizing,
    Publishing,
}

impl Stage {
    fn encode(self) -> u8 {
        match self {
            Self::Idle => 0,
            Self::Preparing => 1,
            Self::Synthesizing => 2,
            Self::Publishing => 3,
        }
    }

    /// 未知编码一律落回 `Idle`（= 不报阶段，也不报进度）。
    fn decode(raw: u8) -> Self {
        match raw {
            1 => Self::Preparing,
            2 => Self::Synthesizing,
            3 => Self::Publishing,
            _ => Self::Idle,
        }
    }

    fn as_str(self) -> Option<&'static str> {
        match self {
            Self::Idle => None,
            Self::Preparing => Some("preparing"),
            Self::Synthesizing => Some("synthesizing"),
            Self::Publishing => Some("publishing"),
        }
    }
}

/// 单个可取消DSP任务；编辑actor只收结果，计算线程不改GUI历史或参数权威。
struct RenderTask {
    ticket: u64,
    generation: u64,
    cancel: Arc<AtomicBool>,
    reply: mpsc::Receiver<Result<ApplyOutcome, String>>,
    worker: std::thread::JoinHandle<()>,
}
impl RenderTask {
    fn spawn(
        ticket: u64,
        generation: u64,
        cancel: Arc<AtomicBool>,
        work: impl FnOnce() -> Result<ApplyOutcome, String> + Send + 'static,
    ) -> Result<Self, String> {
        let (sender, reply) = mpsc::sync_channel(1);
        let worker = std::thread::Builder::new()
            .name("hfs-editor-dsp".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
                    .unwrap_or_else(|_| Err("automatic render panicked".into()));
                let _ = sender.send(result);
            })
            .map_err(|error| format!("create editor DSP worker: {error}"))?;
        Ok(Self {
            ticket,
            generation,
            cancel,
            reply,
            worker,
        })
    }
}
struct RegisteredView {
    sink: UiSink,
    route: Option<(Arc<super::routing::EditorLink>, u64)>,
}
impl RegisteredView {
    /// 这条视图的路由是否仍然有效：组件还活着、仍指向本文档、绑定代次没变。
    ///
    /// 【为什么只有一个判据】"视图该被丢掉"有两个发现者 —— `revoke_closed_views`
    /// （组件 stop 时主动扫一遍）与 `emit`（每次发事件时顺手清理）。两处各写一份
    /// 判据的后果不是重复，而是**行为分叉**：`emit` 曾经只把视图从表里删掉、却不关
    /// 它的回信口，于是组件 stop 与 actor 的一次 emit 撞在一起时，视图被静默丢弃 ——
    /// 前端永远等一条不会来的回复，而 `enqueue` / `response` 都以为它还活着。
    fn route_is_live(&self, document: Option<&Arc<DocumentSession>>) -> bool {
        self.route.as_ref().is_none_or(|(link, lease)| {
            document.is_some_and(|document| {
                link.authorize(document)
                    .is_ok_and(|current| current == *lease)
            })
        })
    }

    /// 丢掉一条视图时的**唯一**收尾：关掉它的回信口。
    fn retire(&self) {
        self.sink.closed.store(true, Ordering::Release);
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RenderErrorCode {
    /// 连续一段时间没有任何可渲染的 clip（宿主发布了一份空模型）。
    NoRenderableClip,
    /// 一次编辑没能落上（重放预算耗尽 / 不可重放的冲突）。
    EditNotApplied,
    /// 渲染本身失败（预算、发布、合成）。
    RenderFailed,
}

impl RenderErrorCode {
    fn code(self) -> u32 {
        match self {
            Self::NoRenderableClip => crate::editor::errors::NO_RENDERABLE_CLIP,
            Self::EditNotApplied => crate::editor::errors::EDIT_NOT_APPLIED,
            Self::RenderFailed => crate::editor::errors::RENDER_FAILED,
        }
    }
}

/// 状态栏一句最多多长。
///
/// 【为什么是 120】状态栏是一行；超过它的文案会把后面的按钮挤掉，而用户本来就
/// 读不完一屏字。判据在产生点统一执行，前端不需要再截。
const RENDER_ERROR_SHORT_MAX: usize = 120;

/// 这条短句是不是"新的一条"（[' + BT + 'EditorSession::note_render_error' + BT + '] 的去重判据）。
///
/// 【为什么抽成纯函数】"同一条错误只留一行日志"靠的就是它；埋在锁里就只能靠读代码相信。
fn render_error_is_new(previous: Option<&str>, short: &str) -> bool {
    previous != Some(short)
}

/// 把一句话压到状态栏能显示的长度（按**字符**截，不切坏 UTF-8）。
fn short_render_text(text: &str) -> String {
    if text.chars().count() <= RENDER_ERROR_SHORT_MAX {
        return text.to_owned();
    }
    let mut short: String = text.chars().take(RENDER_ERROR_SHORT_MAX - 1).collect();
    short.push('…');
    short
}
#[derive(Default)]
struct Loaded {
    initialized: bool,
    metadata_loaded: bool,
    edit: u64,
    model: u64,
    scope: u64,
    audio: u64,
    /// 编辑器**读到过**的那一份工作区视图（指纹 + 逐根轨参数）。
    ///
    /// 【为什么是 Option】None = 这份会话还没读过工作区。提交闸据此给出可行动的话，
    /// 而不是把"没读过"与"读过了但基线丢了"混成同一句 no baseline。
    view: Option<Arc<crate::render::document::WorkspaceView>>,
    reverse_paths: HashMap<String, String>,
}
/// 「自动写入 Take 音高」的静默窗：最后一笔音高编辑之后多久才写。
///
/// 【为什么是 400 ms】心跳 100 ms 一轮 ⇒ 总延迟约 0.5 s，用户感觉是"跟着走"；而一般的
/// 手势内停顿（抬手换工具、看一眼）都长于这个数 —— 一次手势只写一次宿主。
const AUTO_PITCH_WRITE_QUIET: Duration = Duration::from_millis(400);

/// 单轮最多发多少条片段（见 [`EditorSession::service_auto_pitch_write`] 的批次说明）。
///
/// 【为什么是 8 而不是 64】这一轮之前在**一次心跳里**写完 52 条：每条都要读一次
/// 宿主 chunk、写一次包络，再 `UpdateItem` + `UpdateArrange` —— 而后者会同步回调
/// 全部 53 个 ARA 实例。actor 被占住 4.3 s，渲染命令一条都进不来（现场宿主播放
/// 位置冻结 4311 ms）。
///
/// 8 条一片之后，actor 每 100 ms 只被占住一小段，其余时间照常服务渲染与 GUI 命令；
/// 52 条会在 7 个心跳内收敛完（约 0.7 s），而**用户可感的"卡住"消失了**。
const AUTO_PITCH_WRITE_BATCH: usize = 8;

/// 两片之间的让路间隔。
///
/// 【为什么需要它】心跳本身就是 100 ms 一拍，但 `due` 若被设成"立刻"，下一拍会
/// 紧接着再来一片。留 50 ms 的空隙让渲染/命令队列真的能插进来 —— 这正是"自动写入
/// 与渲染并行"的实现方式：不是多线程，而是**把 actor 的占用切碎**。
const AUTO_PITCH_WRITE_SLICE_GAP: Duration = Duration::from_millis(50);

/// 「算不出包络」这个状态的指纹值。
///
/// 【为什么它必须是一个确定的值】分析还没落地的片段每一轮都会被算成"没有包络"；若把它
/// 当成"和谁都不一样"，这些片段会在每一轮里反复进批次（而它们本来就会被导出侧跳过）。
const AUTO_PITCH_WRITE_NO_ENVELOPE: u64 = 0;

/// 「自动写入 Take 音高」的记账（消费点在 [`EditorSession::service_auto_pitch_write`]）。
///
/// 【为什么状态挂在会话上】它回答的是「这条**时间线**上哪条片段的包络与音高线不同步」，
/// 而时间线、包络的数学、宿主 take 都是会话级事实 —— 换一个工程就是另一份。
///
/// 【为什么按片段记指纹，而不是把轨道记成「脏」】一条轨道上通常挂着多条片段，用户一般只改
/// 其中一段；按轨道记会把整条轨道的片段全部重写一遍（每条一次宿主 chunk 读写 + 一次 item
/// 重建）。指纹把写入收敛到「真的会变的那几条」，也让撤销（窗口未知）有了可用的判据。
#[derive(Default)]
struct AutoPitchWrite {
    /// 「这次编辑停手了」的到期时刻；`None` = 没有待办。
    due: Option<Instant>,
    /// 待扫描的帧窗口（轨道 id → 本轮改过的帧区间，取并按轨道合并）。
    ///
    /// 【为什么按轨道取并集而不是逐笔记】一次拖动会写出上百笔相邻窗口；取并集只是把候选
    /// 片段放宽几帧，而放宽的部分由指纹兜住 —— 反过来（逐笔记）会让待办无界增长。
    windows: HashMap<String, (u32, u32)>,
    /// 「不知道改了哪里」的待办（撤销 / 重做：整份权威被换掉）。
    ///
    /// 这时扫描集不是全部片段，而是**我们写过的那些** —— 没写过的片段没有"应该是什么"的
    /// 答案，主动补写等于替用户做他从未要求过的事。
    sweep: bool,
    /// 上一次**成功写进宿主**的包络指纹（片段 id → 指纹）。
    written: HashMap<String, u64>,
    /// 上一轮因批次上限没发出去的片段（连同算好的指纹）：下一轮直接发，不再扫描。
    deferred: Vec<(String, u64)>,
}

/// 这条曲线的改动会不会改变「会写进 take 的那条音高包络」。
///
/// 【为什么连子轨音分也算】导出侧的包络不是"音高线"本身：它是根轨道的 `pitch_edit` 经
/// `apply_child_pitch_offset_to_midi` 加上子轨的音分 / 度数差、再减去原线得来的（见
/// `compute_clip_export_pitch_offsets`）。子轨音分是**另一条**参数曲线
/// （`child_pitch_offset_cents@<track>`），改它同样会让包络不同 —— 而它和音高线一样，
/// 是用户眼里的"音高参数"。
fn is_pitch_curve_param(param: &str) -> bool {
    param == "pitch" || param.starts_with("child_pitch_offset_")
}

/// 一条片段此刻会写进宿主的包络指纹。
///
/// 【为什么指纹取"算出来的包络点"而不是"音高线的一段"】包络还取决于原线、子轨音分、
/// 音阶分段、未识别帧填充档位与片段几何；任何一项变了，写进去的东西就不同。直接对**要写
/// 的东西**取指纹，判据就只剩一条："这份字节和上次那份一样吗"。
fn auto_pitch_write_fingerprint(
    timeline: &TimelineState,
    clip: &Clip,
    policy: &hifishifter_kernel::pitch_bridge::UnvoicedFillPolicy,
    frame_period_ms: f64,
) -> u64 {
    let Some(offsets) =
        hifishifter_kernel::pitch_editing::compute_clip_take_pitch_offsets(timeline, clip, policy)
    else {
        return AUTO_PITCH_WRITE_NO_ENVELOPE;
    };
    let points = hifishifter_kernel::pitch_bridge::build_take_pitch_points(
        &offsets,
        frame_period_ms,
        clip.length_sec.max(0.0),
        super::commands::pitch_bridge_rate(clip),
    );
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for point in points {
        hash = fnv1a_step(hash, point.time.to_bits());
        hash = fnv1a_step(hash, point.value.to_bits());
    }
    // 【空包络也要一个非零值】"算得出、但一个点都不该写"（整段平坦）与"算不出来"是两件
    // 不同的事：前者要真的去删掉宿主的包络，后者什么都不该做。空点集的 FNV 初值本身就
    // 非零，所以两者天然分得开。
    hash
}

/// FNV-1a 的续算：这里只要"一样不一样"，不需要抗碰撞强度。
fn fnv1a_step(hash: u64, value: u64) -> u64 {
    let mut hash = hash;
    for byte in value.to_le_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// 本会话的**时间线/参数从哪里来**。
///
/// 【为什么需要一个显式来源，而不是"有没有文档"这个隐含判据】`EditorSession` 此前
/// 只服务 ARA：文档既是时间线的来源，也是几何/撤销的权威。Capture 形态（宿主没给
/// ARA，音频从 VST3 输入总线录进来）**永远没有文档**，但它的编辑界面必须能用 ——
/// 否则"录进来由插件处理"这件事根本无从发生（用户改不了音高）。
///
/// 两者的差别被收敛成两件事，其余（历史、参数、分析、波形、命令分发）完全共用：
///   * 时间线从哪来：ARA 是宿主投影；Capture 是捕获存储。
///   * 谁是权威：ARA 的几何/撤销属于宿主；Capture 的一切都属于本会话。
#[derive(Clone)]
pub(crate) enum SessionBacking {
    /// ARA 文档：时间线是宿主投影，几何/撤销由宿主拥有。
    Ara(Weak<DocumentSession>),
    /// Capture：没有 ARA 文档；时间线由捕获存储构建，之后完全由本会话拥有。
    Capture(Weak<crate::render::extension::ExtensionOwner>),
}

/// 播放位置采样的节奏读数（见 `EditorSession::note_playhead_sample`）。
struct PlayheadGaps {
    /// 上一次采样的时刻。
    last: Option<Instant>,
    /// 最近若干次的间隔（毫秒），用于分位数。
    recent: std::collections::VecDeque<u32>,
    /// 本次上报窗口内见过的最长间隔。
    max_ms: u32,
    /// 本窗口内的采样次数（够一个样本量才值得打一行）。
    samples: u32,
    /// 上一次上报的时刻（10 秒一条）。
    reported_at: Instant,
}

impl Default for PlayheadGaps {
    fn default() -> Self {
        Self {
            last: None,
            recent: std::collections::VecDeque::new(),
            max_ms: 0,
            samples: 0,
            reported_at: Instant::now(),
        }
    }
}

/// GUI 线程可读的一段片段（见 EditorSession::ui_clips）。
///
/// 【为什么不是整份 TimelineState】宿主线程只需要四个数 + 一个身份。整份时间线
/// 带着参数曲线数组（几十 MB），克隆一次就是一次卡顿 —— 而这条索引是**每次发布**
/// 都要重建的。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct UiClip {
    pub(crate) id: String,
    pub(crate) track_id: String,
    pub(crate) start_sec: f64,
    pub(crate) length_sec: f64,
    pub(crate) active_take_id: Option<String>,
    /// 活动 take 的音高来源；`None` = 不是来源（与"不是 MIDI 内容"用
    /// `midi_preview` 区分）。
    ///
    /// 【为什么进这份索引】`edit_midi_take` 在宿主线程上要回答"这条 clip 是不是
    /// 音高来源、试听设置是什么"，而它此前为此取 `timeline` 锁 —— 那把锁会被
    /// 会话 actor 在整份投影期间持有（见 [`UiIndex`]）。两者都在发布时已知，
    /// 没有理由让宿主线程再问一次时间线。
    pub(crate) midi_pitch_source: hifishifter_kernel::midi_take::PitchSourceState,
    /// 活动 take 的 MIDI 试听设置（与 `midi_pitch_source` 同源、同一次发布写入）。
    /// `None` = 这条片段没有 MIDI 内容。
    pub(crate) midi_preview: Option<hifishifter_kernel::midi_take::MidiPreviewSettings>,
}

/// GUI 线程可读的**整份**只读索引：片段 + 选中轨 + BPM。
///
/// 【为什么把三样东西放在一次 `Arc` 交换里】它们都来自同一份已发布的时间线，
/// 而宿主线程上的命令（`close_track_gaps` / `rename_clip_take` /
/// `create_midi_item` / `import_midi_as_host_take` / `replace_midi_host_take` /
/// `edit_midi_take`）需要其中两三项。分成三个锁就有三个不一致的窗口 ——
/// "选中的轨"与"这条 clip 在不在"会短暂互相矛盾，而调用方只能猜哪一个是新的。
/// 一次交换同时给出三者，读方只克隆一个 `Arc`，持有时间是纳秒级。
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct UiIndex {
    pub(crate) clips: Vec<UiClip>,
    /// 当前选中轨（编辑器命名空间里的 id）。
    pub(crate) selected_track_id: Option<String>,
    /// 工程 BPM（MIDI 导入的默认换算依据）。
    pub(crate) bpm: f64,
}

impl UiIndex {
    pub(crate) fn clip(&self, id: &str) -> Option<&UiClip> {
        self.clips.iter().find(|clip| clip.id == id)
    }
}

/// 一条已经推送出去的参考曲线身份。
///
/// 【为什么不能只存指纹】指纹只回答"这条 clip 的几何/内容变了吗"，而前端还需要
/// 回答"这份载荷比手上的新吗"。序号是**发出顺序**，窗口是**这份载荷描述的是哪一段
/// 源**；三者缺一，晚到的旧回包就会覆盖新曲线（现场：拉伸后参考线永久 stale）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EmittedClipPitch {
    /// 曲线指纹（`pitch_clip::clip_pitch_emit_key`）。
    pub key: u64,
    /// 推送序号（会话内单调）。
    pub seq: u64,
    /// 这条曲线覆盖的源窗口（秒）。
    pub source_window: [f64; 2],
}

/// 编辑器时间线锁：**不属于**文档锁序图（`DocumentSession` 的五把锁）。
///
/// 【为什么包一层】`DocumentSession` 的锁序是 `transaction → edits → timeline →
/// 宿主事实`；而 `EditorSession.timeline` 是另一个对象。命令路径经常先持它再读
/// 文档（例如 `present_host_inventory` 会取 `document.edits`），工作区路径又持
/// `document.edits` 再取 `document.timeline`。把编辑器时间线也按 `Timeline` 排位，
/// 会把这两条**互不相干**的锁误判成环。这里保留锁与毒化恢复行为，但显式不登记 rank。
pub(crate) struct EditorTimelineLock(Mutex<TimelineState>);

impl EditorTimelineLock {
    pub(crate) fn new(value: TimelineState) -> Self {
        Self(Mutex::new(value))
    }

    /// 兼容调用点：参数只是文档锁序的标记，编辑器时间线不参与排序。
    #[track_caller]
    pub(crate) fn lock_or_recover_ranked(
        &self,
        _rank: crate::sync::LockRank,
    ) -> std::sync::MutexGuard<'_, TimelineState> {
        self.0.lock_or_recover()
    }

    #[track_caller]
    pub(crate) fn lock_or_recover_checked(
        &self,
    ) -> (std::sync::MutexGuard<'_, TimelineState>, bool) {
        self.0.lock_or_recover_checked()
    }

    #[allow(dead_code)]
    pub(crate) fn is_poisoned(&self) -> bool {
        self.0.is_poisoned()
    }
}

impl std::ops::Deref for EditorTimelineLock {
    type Target = Mutex<TimelineState>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// 最近一次写入属于哪条历史栈（ARA+REAPER 的双栈分发依据）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EditOrigin {
    Host,
    Local,
}

pub struct EditorSession {
    /// 时间线/参数来源（[`SessionBacking`]）。
    ///
    /// 【为什么不拆成两个字段】两者互斥，而且几乎每个使用点都要先回答"我有没有文档"。
    /// 一个枚举让"Capture 没有文档"成为**编译期可见**的事实，而不是一个可能被忽略的
    /// `Option`。取值一律通过 [`Self::document`] / [`Self::require_document`]。
    backing: SessionBacking,
    pub(crate) timeline: EditorTimelineLock,
    /// 组件 state 恢复出来的 Capture 用户编辑，等待下一次时间线加载时叠上去。
    ///
    /// 【为什么放在会话上而不是 owner 上】它是"要应用进本会话时间线的数据"，
    /// 与 `load_capture_timeline` 的 `kept` 机制是同一件事。owner 只负责在会话
    /// **还不存在**时把字节块暂存下来（见 `ExtensionOwner::pending_capture_edits`）。
    pub(super) pending_capture_edits: Mutex<Option<super::capture_edits::CaptureEdits>>,
    /// 当前编辑器时间线每个对象由哪一层产出（payload 的 `origin` / `track_origin`）。
    pub(super) origins: Mutex<super::origins::TimelineOrigins>,
    /// Capture 本地音频编排（字段级编辑 / 墓碑 / 额外片段），随载荷持久化。
    pub(crate) capture_arrangement: Mutex<super::local_timeline::CaptureArrangement>,
    /// 插件自有的片段剪贴板（只装本地片段，不调用宿主 item 剪贴板）。
    pub(super) local_clipboard: Mutex<Option<Vec<hifishifter_kernel::state::Clip>>>,
    /// 最近一批显式参数写入意图；capture 用它区分"用户真的写了这几帧"与
    /// "几何刷新后整份视图看起来不同"。
    pub(super) param_intents: Mutex<Vec<hifishifter_kernel::editor::ParamEditIntent>>,
    pub(super) history: Mutex<TimelineHistory>,
    /// 最近一次编辑的来源；默认 Host（ARA 宿主栈），本地写入时切到 Local。
    last_edit_origin: AtomicU8,
    pub(super) project: Mutex<ProjectState>,
    // 设置**不在**这里：它属于用户，不属于某一个 ARA 文档。此前它是本结构体的字段，
    // 于是每个工程一份、初始化为出厂默认，换工程即丢。现在由进程级的
    // `crate::settings_store` 持有（与独立 App 共用同一份配置文件）。
    loaded: Mutex<Loaded>,
    /// Process-local monotonic identity for this editor session.
    ///
    /// It is used only for MCP target identity / revisions and is never
    /// persisted: closing and reopening a session always yields a new serial.
    pub(super) session_serial: u64,
    pub(crate) namespace: String,
    pub(super) browser_roots: Mutex<Vec<PathBuf>>,
    // 剪贴板 MIDI 载荷（"Standard MIDI File"）：前端先探测一次拿到 GUID，导入命令再
    // 按 GUID 取字节。与 App 侧同形状、同上限，语义见内核 `editor::midi_import`。
    pub(super) clipboard_midi: Mutex<std::collections::VecDeque<(String, Vec<u8>)>>,
    // 只保留已获ARA授权后生成的GUI媒体元信息/路径，不保留或复用实时播放PCM。
    /// 显示波形缓存：clip id → (take GUID, 上一次的 clip, 连续缺席轮数)。
    ///
    /// 【为什么带缺席轮数】`ui_tracks` 是一份**会不完整**的读数（授权抖动、folder
    /// 后代读取失败、region 尚未重发都会让某条 item 缺席一轮）。把"这一轮没枚举到"
    /// 当成"这个 item 没了"来淘汰缓存，就会出现：静音一个 item ⇒ 缓存被删 ⇒ 解除
    /// 静音后 clip 仍在，但 `source_path` 只能从缓存恢复 ⇒ 永久停在无源占位。
    /// 只有**连续若干轮完整枚举**都缺席，才是删除。
    display_waveforms: Mutex<HashMap<String, (String, hifishifter_kernel::state::Clip, u8)>>,
    pcm_dir: PathBuf,
    source_files: super::source_files::SourceFiles,
    pub(super) peaks: Mutex<HashMap<String, Arc<hifishifter_kernel::hfspeaks_v2::HfsPeakFile>>>,
    queue: mpsc::SyncSender<Job>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    analysis_sender: mpsc::Sender<hifishifter_kernel::engine_command::EngineCommand>,
    analysis_updates: Mutex<mpsc::Receiver<hifishifter_kernel::engine_command::EngineCommand>>,
    analysis_cancel: Arc<AtomicBool>,
    analysis_workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
    views: Mutex<HashMap<String, RegisteredView>>,
    pub(super) generation: AtomicU64,
    /// 音节分析的 in-flight 去重表（键 = clip + take）。
    ///
    /// 【为什么是会话级而不是全局】分析读的是本会话的授权 PCM；两个文档可能持有
    /// 同名 Clip，却指向不同源。以会话为界既避免跨文档误合并，也能在会话关闭时
    /// 随 actor 一起清空。
    syllable_flights: Mutex<HashMap<(String, String), SyllableAnalysisFlight>>,
    /// 被后一份快照取代的分析请求。它们的结果会照常回到 actor，但只用来回执；
    /// 因为源/请求身份已经不匹配，绝不能覆盖当前时间线。
    superseded_syllables: Mutex<HashMap<(String, String), Vec<SyllableAnalysisWaiter>>>,
    /// 时间线代次：`mark_dirty`（编辑）与 `publish_timeline`（发布）**任一**都推进它。
    ///
    /// 【为什么必须是两者的并集】Capture 的渲染版本闸以它为据，而它要回答的是
    /// "渲染读的东西变了没有"。两个来源各有一半：
    ///
    /// - `mark_dirty` 覆盖"编辑"这一层语义，但它**不是**曲线改动的必要条件 ——
    ///   `convert_mix_param` 把音量曲线换算成 dyn 曲线并发布，却不标脏。只认它会让
    ///   那种改动不推进版本 ⇒ 渲染被跳过 ⇒ 曲线永远不生效（用户报障：
    ///   "画完参数线不生效"）。
    /// - `publish_timeline` 覆盖"时间线被发布"，也就是渲染实际读的那份数据。
    ///
    /// 取并集是**故意的**：漏推进就是一次静默的"改了不生效"，而多推进一次只是多排
    /// 一次渲染 —— 但"多推进"必须只来自**真实内容变化**：`publish_timeline_derived`
    /// 会在一轮渲染的入口被调用，若它在内容没变时也推进版本，就会变成"渲染结束 →
    /// 版本又变 → 下一轮再渲染"的自激循环（用户看到状态栏永远在「渲染中」）。
    timeline_revision: AtomicU64,
    /// 【B4 归因】渲染版本是**谁**推进的，分成三档。
    ///
    /// 【为什么需要它】`edit` 只告诉我们"版本动了"，不告诉我们"谁动的"。现场
    /// 排查时这两种情形在日志里完全同形：用户在编辑（该重渲染），与某条内部路径
    /// 每轮都在推进版本（不该重渲染）。上一轮就是因为无法区分，把 24 次版本推进
    /// 归因到了音高分析上 —— 而分析其实只跑了 3 次。
    revision_bumps_dirty: AtomicU64,
    revision_bumps_publish: AtomicU64,
    /// 上一次推送给前端的参考曲线身份：clip id → 曲线指纹（见
    /// `pitch_clip::clip_pitch_emit_key`）。
    ///
    /// 【为什么按会话存】曲线是"这条 clip 的窗口长什么样"的函数，而窗口属于会话
    /// 自己的时间线（命名空间化的 id）。会话换一份时间线时这张表跟着失效，正是
    /// 想要的语义：新时间线上的每条 clip 都该重新发一次。
    emitted_clip_pitch: Mutex<HashMap<String, EmittedClipPitch>>,
    /// 原线"等待重新组装"的起点（根轨 id → 进程内单调毫秒）。
    ///
    /// 【为什么记在会话上而不是参数 entry 上】`install_document_params` 每一轮都从
    /// **文档侧合成视图**克隆 entry，那份视图由 `RootBaseline::display()` 重建，
    /// 不携带任何"我这一轮被丢了键"的运行时状态。把它放进 entry 等于每轮清零 ——
    /// 而"已经等了多久"正是这个读数唯一要说的事。
    ///
    /// 【为什么需要它】`pitch_orig_key` 被丢弃后界面把原线画成"未组装"的半透明
    /// 状态，那是对的，前提是这次等待会结束。一旦组装因为别的原因（region 挂不上
    /// item、清单不完整）迟迟不收敛，等待就变成永久：用户看到"移动 clip 之后原线
    /// 再也不更新"，而日志里只有一条被限流的 `key-mismatch`。
    pitch_assembly_pending: Mutex<HashMap<String, u64>>,
    /// **「参数曲线需要重取吗」的唯一来源**（前端 `paramsEpoch` 的触发量）。
    ///
    /// 【为什么与 `generation` 分开】`generation` 是**编辑**代次，同时承担"工程脏不脏"
    /// 的判据（`commands.rs` 用 `generation != applied`）。把宿主几何变化算进去，会让
    /// "宿主只移动了一个 item"把工程标脏。而"参数需要重取"必须把几何算进去 ——
    /// 原始音高线（虚线）是按**当前 clip 布局**组装出来的，布局一变它就是旧的。
    ///
    /// 【旧实现为什么是症状一的根因】时间线载荷里的 `params_revision` 直接复用了
    /// `generation`，而它只有一个写者：参数写入。于是**拉伸一个 item 不会让它前进**
    /// ⇒ 前端不重取 ⇒ 虚线保持旧数组，直到用户再画一笔（那笔会推进 `generation`）
    /// 才"突然"恢复正常。这与用户的描述逐字吻合。
    ///
    /// 【两个写者，都只在参数语义真的变化时前进】
    ///   1. [`Self::mark_dirty`]：用户写入曲线（与旧行为一致）；
    ///   2. [`Self::note_analysis_baseline_published`]：某条根的基线**真的**换了
    ///      —— 布局变化、分析完成、冷恢复都走这一条。
    ///
    /// 【为什么不能每帧都推进】纯轮询在两者都没变时必须不推进，否则参数编辑器会为
    /// 一个没变的窗口反复取数（现场读数 `ui.fetch.repeat` 同一窗口每秒 6 次）。
    params_revision: AtomicU64,
    /// 参考曲线推送的单调序号（会话内唯一）。
    ///
    /// 【为什么需要它】插件推送与前端补取是两条独立通道，晚到的旧回包会覆盖新曲线。
    /// 序号让前端能判断"这一份比手上的旧"，而窗口比对只能判断"这份是不是当前几何"。
    clip_pitch_emit_seq: AtomicU64,
    syllable_revision: AtomicU64,
    derived_audio_fingerprint: Mutex<Option<u64>>,
    revision_bumps_analysis: AtomicU64,
    /// 上一次打过的三档计数；只在变化时打印（20 ms 定时器驱动，不去重就是每秒 50 行）。
    last_revision_report: Mutex<Option<(u64, u64, u64)>>,
    /// 已发布时间线的片段数（健康探活用，避免取 `timeline` 锁）。
    ///
    /// 【为什么不在 `plugin_health` 里直接读 `timeline.lock()`】探活发生在宿主 UI
    /// 线程上，而 actor 可能正在做长任务并持有时间线锁；一个只回答"几段"的状态查询
    /// 不该排在那后面。写入点只有 `publish_timeline` / `load_capture_timeline` /
    /// `ensure_loaded` 三处。
    clip_count: AtomicU64,
    /// GUI 线程可读的片段索引（**锁只持有一次 `Arc` 交换的时间**）。
    ///
    /// 【为什么需要它】宿主 UI 线程上有两条命令需要"当前有哪些片段"：
    /// `close_track_gaps`（算位移）与 `rename_clip_take`（判断是不是 active take）。
    /// 它们此前直接取 `timeline` —— 而那把锁会被会话 actor 在整份投影期间持有。
    /// 宿主线程一旦排在那后面，WebView2 就不再被泵消息，而 actor 的投递又需要它泵：
    /// 这就是现场那条"导入之后宿主未响应 + `plugin_get_apply_state` 超时"的 ABBA。
    ///
    /// 【为什么是 `Mutex<Arc<Vec<..>>>` 而不是直接给 `timeline` 加锁助手】这里要守的
    /// 不是"不取任何锁"，而是**不等待长临界区**。写方只在发布时构造一次索引，读方
    /// 只克隆一个 `Arc` —— 两个方向的持有时间都是纳秒级，且**永不跨** `post_message`。
    ui_index: Mutex<Arc<UiIndex>>,
    /// 宿主清单里**已发布**的轨道快照（键 = 宿主轨道 id）。
    ///
    /// 【为什么不是直接读 `document.ui_tracks`】那把锁在**整轮**清单投影期间被持有
    /// （见 `present_host_inventory`）。宿主 UI 线程上的命令（新建 / 烘焙 / 拆分 MIDI
    /// item）恰恰要问"这条轨的写目标是谁"：在宿主线程上等那把锁，等于等 actor 把投影
    /// 做完，而 actor 的回执又要宿主泵消息 —— 这正是现场那条 ABBA 挂死。这里发布的是
    /// 同一份表的克隆，读方只克隆一个 `Arc`，与 `ui_index` 同一纪律。
    host_tracks: Mutex<Arc<std::collections::BTreeMap<String, crate::host::UiTrack>>>,
    /// 已经**放弃等待**原线分析的根轨道（见 [`RetryState::classify`] 的上限分支）。
    ///
    /// 【为什么需要这份状态】等待本身是对的（原线是渲染的输入之一），但等待必须**有界**：
    /// 一个卡死的分析任务会让渲染永远不跑，用户既听不到处理结果也看不到进展。超时之后
    /// 把它记在这里，于是后续渲染不再等它 —— 内核在缺少原线时有既定回退语义，降级输出
    /// 永远好过一条无法被满足的等待。
    ///
    /// 【什么时候清】素材变化时（重新加载时间线把 `pitch_orig_key` 全部清空的那一刻）：
    /// 那是"该为新素材重新分析"的唯一语义点，也是一次新的、值得等待的机会。
    analysis_abandoned: Mutex<std::collections::BTreeSet<String>>,
    /// 「自动写入 Take 音高」的记账（见 [AutoPitchWrite] 与
    /// [Self::service_auto_pitch_write]）。
    auto_pitch_write: Mutex<AutoPitchWrite>,
    /// 导入方向正在写参数线：那期间**不得**触发自动写入。
    ///
    /// 【为什么必须有】导入会把 take 音高折进 `pitch_edit`；若不抑制，导入结束 400 ms 后
    /// 就会来一次自动导出，而导出的 `D_PITCH = 0` 会把导入方向刻意保留在宿主侧的 Item
    /// 音高偏移抹掉（见 `commands.rs` 开头"两侧各管各的"那一段）。
    suppress_auto_pitch_write: AtomicBool,
    submitted: AtomicU64,
    processed: AtomicU64,
    pub(super) applied: AtomicU64,
    host_version: AtomicU64,
    /// 上一次通知 GUI 时那**份时间线**的内容指纹（见
    /// `hifishifter_kernel::state::timeline_fingerprint`）。
    ///
    /// 【为什么需要它】每条 `plugin_host_changed` 都让前端重取整份时间线（实测单条
    /// 1.9 MB）。而这条通知的**来源**里有若干条是"某个内部版本号变了"，不是"用户能
    /// 看出区别了" —— 于是环一旦闭合（通知 → 前端重取 → 重取推动上游 → 再通知）就
    /// 停不下来：实测 2~4 份整图每秒，页面堆冲到 1 GB 以上，状态栏一直闪"加载中"。
    /// 指纹把"要不要通知"从"谁调用了"换成"内容变了没有"。
    notified_fingerprint: Mutex<Option<u64>>,
    ui_geometry_version: AtomicU64,
    /// 非 ARA 形态的宿主 MIDI 工作区（ARA 形态不读取它）。
    ///
    /// 普通插入没有 DocumentSession，MIDI target 只能从 NativeHost 的 UI 清单来。
    /// 放在会话上而不是 owner 上：它是“这个编辑器能看到哪些 MIDI”的缓存，与
    /// 时间线同寿；owner 只负责提供宿主适配器。
    pub(super) host_midi: crate::host::HostMidiService,
    /// 上一次把**呈现代次**（`DocumentSession::presentation_revision`）投影进
    /// `self.timeline` 时的读数。
    ///
    /// 【为什么与 `ui_geometry_version` 并存】两者回答不同的问题：前者是"宿主清单的
    /// 几何变了没有"，后者是"编辑器该看的内容变了没有"。装配发布、源状态变化、宿主
    /// 写回后的 fade 重新投影都只推进后者 —— 只看几何会让这些变化被"早退"吞掉，
    /// 用户看到的就是"新粘贴的 Clip 一直等宿主音频，重开工程才恢复"。
    ui_presentation_version: AtomicU64,
    project_duration: AtomicU64,
    pub(super) error: Mutex<Option<String>>,
    /// 状态栏红字（**短句**，≤ 120 字符）。写入只经 `note_render_error`。
    ///
    /// 【为什么必须收口】它的读者是 4 Hz 的 `plugin_get_apply_state`，而那个轮询
    /// 失败才写日志。于是三处直接赋值 = 红字在屏幕上存在 250 ms ~ 1 s、用户看不完、
    /// 日志里查不到、下一轮被清空 —— 「一闪而过的长报错」是结构性的，不是手慢。
    render_error: Mutex<Option<String>>,
    /// 上面那条错误的**协议码**（`hifishifter_host_link::error_code`，只增不改）。
    render_error_code: Mutex<Option<u32>>,
    /// 上面那条错误的**全量诊断**：只进日志与 tooltip，绝不进状态栏主行。
    render_error_detail: Mutex<Option<String>>,
    render_requested: AtomicBool,
    /// Monotonic sequence for audio render requests. A request can arrive
    /// while a render is already in flight; the actor compares this counter
    /// with the request it acknowledged so a completed render cannot clear
    /// a newer request (or start an unrequested redundant render).
    render_request_seq: AtomicU64,
    /// Counts render tasks actually installed by the actor (tests pin that one
    /// edit produces exactly one automatic render, not a stale follow-up).
    #[cfg(any(test, feature = "test-support"))]
    render_starts: AtomicU64,
    /// `rearm_render` 被调用的累计次数（诊断/回归读数；见该字段的说明）。
    ///
    /// 【为什么要有它】`render_requested` 是 actor 的**待办标志**：渲染一旦跑完就被清回
    /// false，跨线程的观察者（回归测试）可能根本看不到它为真的一瞬。这个单调计数只在
    /// `rearm_render` 里加一，"有没有人请求过渲染"因此是一个稳定的读数。
    #[cfg_attr(not(any(test, feature = "test-support")), allow(dead_code))]
    rearm_requests: AtomicU64,
    /// 上一次写进日志的"旁通门结论"（`0` = 还没写过 / `1` = 照常渲染 / `2` = 跳过作业）。
    ///
    /// 【为什么只记结论不记读数】这条日志的用途是回答"旁通了为什么还在渲染"，而那只有
    /// 结论**变化**的那一刻才看得出来；按变化记，一份几小时的现场日志只会多出个位数行，
    /// 按采样记就是每秒几十行。
    bypass_gate_logged: AtomicU8,
    /// 播放位置采样的节奏读数（见 `note_playhead_sample`）。
    playhead_gaps: Mutex<PlayheadGaps>,
    /// "在播、但位置一秒没动"的观测起点（见 `note_transport_stall`）。
    transport_stall: Mutex<Option<(f64, Instant)>>,
    /// `pending` 持续为真的起点；不 pending 时为 `None`（诊断用）。
    pending_since: Mutex<Option<Instant>>,
    /// 本段 pending 是否已经报过 —— 每段只报一次，避免把诊断变成刷屏。
    /// 已经报告到第几档（0=未报，1=3s，2=10s，3=60s）。
    ///
    /// 【为什么是档位而不是布尔】"pending 3 秒"与"pending 60 秒"是两件事：
    /// 前者可能是正常往返，后者才是卡住。布尔只能报一次，于是最需要看的那一档
    /// 永远不会出现。
    pending_report_stage: std::sync::atomic::AtomicU8,
    render_task: Mutex<Option<RenderTask>>,
    /// 当前这一轮渲染任务的开始时刻（`None` = 没有任务）。
    ///
    /// 【为什么是一把叶子锁而不是原子量】它要回答的是"这轮任务活了多久"，而
    /// `Instant` 不能塞进原子量；换成墙钟毫秒就会在系统改时间时抖动。这把锁只在
    /// 任务开始/结束时写、在状态读数里读一个 `Option<Instant>`，从不跨任何调用 ——
    /// 与 `apply_cache` 同一条"叶子"纪律（见那里的说明）。
    render_started: Mutex<Option<Instant>>,
    /// 这一轮任务是否已经向视图宣告过 `active:true`（每个任务只宣告一次）。
    render_announced: AtomicBool,
    /// 本次渲染的进度（0..1）；`f64::NAN` = 当前没有可报告的进度。
    ///
    /// 【为什么是原子量】写它的是 DSP 线程的进度回调，读它的是 250 ms 轮询的状态
    /// 快照；两者之间不能加锁（进度回调在渲染热路径上）。NaN 用 bit 表示，
    /// `state()` 再决定要不要把它变成 `null`。
    render_progress_bits: AtomicU64,
    /// **当前**在跑的渲染作业的票据（`0` = 没有作业）。
    ///
    /// 【为什么需要它】`submitted` 是"用户编辑的账本"，每画一笔就前进一格；而进度属于
    /// **作业**。此前进度回调拿 `submitted != ticket` 当"我被取代了"的判据 —— 于是
    /// 用户边画边渲染时，整个作业期间的回调**全部**被丢弃，状态栏只剩"渲染中"没有
    /// 百分比。判据换成这一格之后，"作业还在跑"与"用户又改了一笔"不再互相污染。
    render_ticket: AtomicU64,
    /// 上一次写进 `render_progress_bits` 的那个值属于哪张票据。
    ///
    /// 【为什么值要带票据】被取代的作业可能还在写（它自己不知道被取代了）；没有票据时
    /// 它的最后几个百分点会被当成当前作业的进度报出去，而下一个作业的 0% 会被"不得
    /// 回退"挡住 —— 用户看到的是"一直 100%"。
    render_progress_ticket: AtomicU64,
    /// 当前这一轮作业**有没有进度来源**。
    ///
    /// 【为什么不能靠"票据非零"判断】票据来自 `submitted`，而它**可以合法地等于 0**
    /// （会话刚建、用户还没编辑过）。把它当"有没有作业"的判据，第一个作业的进度就会
    /// 被整轮丢掉。
    ///
    /// 【谁置真】只有 ARA 的后台 apply 作业（`start_render`）—— 它把 `ProgressCallback`
    /// 一路交给 `render_with_progress`。Capture 的 `capture_prepare_job` 不接受进度回调，
    /// 所以它的这一格恒为假 ⇒ 快照报 `null`（"没有进度来源"），而不是一个永远不动的 0%。
    render_progress_tracked: AtomicBool,
    /// 作业阶段（[`Stage`] 的编码）。
    ///
    /// 【为什么进度必须带阶段】混音算完（`emit(1.0)`）到快照发布之间还有一段（发布 +
    /// `record_prepared`），而 `rendering_active` 要等作业真正结束才落。没有阶段名时，
    /// 那一段只能显示成"渲染中 100%"—— 一句会停留上百毫秒的假话。
    render_stage: AtomicU8,
    /// **状态快照的叶子缓存**：`plugin_get_apply_state` 唯一的读源。
    ///
    /// 【为什么需要它】这条命令每 250 ms 由 GUI 线程轮询一次，而 `state()` 要取
    /// `timeline`、`render_task` 与文档侧的多张表。只要 actor 在某个命令里持着
    /// `timeline` 锁、同时正在向 WebView 投递，GUI 线程就卡在那把锁上；而 actor 的
    /// 投递又需要 GUI 线程泵消息 —— 这就是 ABBA。现场表现是状态栏红条
    /// `BackendInvokeError: Backend invoke failed: plugin:plugin_get_apply_state`，
    /// 而用户此刻什么都没做错。
    ///
    /// 【为什么是"算完之后再存"而不是"读的时候现算"】一个只读状态命令没有理由和编辑
    /// 命令争同一把时间线锁。把计算留在**唯一本来就要算它的地方**（actor 每次命令收尾
    /// 的 `emit_state`），GUI 只做一次 `Arc` 克隆。
    ///
    /// 【为什么它不参与锁序】写入方在**算完之后**才取这把锁，读方只克隆一个 `Arc`。
    /// 没有任何代码在持有别的锁时取它，也没有任何代码在持有它时取别的锁 —— 它是叶子。
    apply_cache: std::sync::RwLock<Option<std::sync::Arc<Value>>>,
    closed: AtomicBool,
    /// 宿主是否为本文档提供撤销栈（`ProjectHistory`）。
    ///
    /// 【为什么必须有它】宿主模式下参数历史**只有一本**：宿主栈 + `ParamHistory`。
    /// `TimelineHistory` 只服务 LocalHistory（宿主没有撤销栈 / Capture），在宿主模式下
    /// 再记一份参数步骤就是上一轮 R2.3 的“两本账互相踩”。由 `ExtensionOwner::editor_session`
    /// 在拿到会话时按 `project_history_host().is_some()` 写入；Capture 恒为假。
    host_history: AtomicBool,
    /// 当前显式的撤销组（`begin_undo_group` 打开；`end_undo_group` 关闭）。
    ///
    /// 【为什么是带身份的状态而不是布尔】旧 `suppress_history: AtomicBool` 只能表达
    /// “现在在组里”，并发第二笔手势看到它就直接吞掉自己的检查点 —— 两笔手势并成
    /// 一笔。现在组保存着它自己的标签，重复 begin 会如实报告
    /// `nested gesture group while one is open`。
    gesture: Mutex<Option<String>>,
    /// 参数提交手势序号（仅诊断：`[param] commit stroke gesture=…`）。
    pub(super) param_commit_seq: AtomicU64,
    /// **上一次采纳过的**宿主编辑器视图选择（A5），用于与宿主的新选择比对。
    ///
    /// 【为什么要"上次采纳的"而不是"当前选择"】`notifySelection` 是**通知**不是
    /// **设定**：SDK 明说插件随时可以用自己的 UI 改内部选择
    /// （`ARAInterface.h:3646-3655`）。记上次采纳的那一条，宿主重复发同一个选择时
    /// 就不会把用户在插件里刚点的那条抢回去；只有宿主的**新**选择才覆盖。
    host_selection: Mutex<Option<String>>,
    /// "下一轮 tick 重新加载时间线"的一次性请求。
    ///
    /// 【为什么需要它】ARA 形态下宿主变化由文档版本推动（`refresh_host`）。Capture
    /// 形态**没有任何宿主回调**：录制结束、切换 take、清空 take 都发生在视图层
    /// （`capture::commands`），而加载时间线要做文件 I/O —— 不能在那条 UI 线程上做。
    /// 于是那里只置一个标志，由 actor 线程在下一轮自己加载。
    reload_requested: AtomicBool,
    /// 首次加载失败后的下一次重试时刻（见 `refresh_host` 的慢速重试）。
    ///
    /// 【为什么需要它】`refresh_host` 此前在 `!initialized` 时**直接返回**。而
    /// `initialized` 只在 `ensure_loaded` **成功**的末尾置真 —— 于是"第一次加载失败"
    /// 就变成"此后这条路径永远什么都不做"。窗口里只剩 UI 的 `get_timeline_state`
    /// 还在重试；窗口一关（REAPER 会销毁 view），就再也没有驱动者，工程永久停在
    /// 一份读不出来的状态上。
    ///
    /// 【为什么是 1 s】`ensure_loaded` 会做实打实的 materialize（写 WAV）；没有模型的
    /// 会话里 1 Hz 是安全上界，也远快于用户感知。
    initial_retry_at: Mutex<Option<Instant>>,
}

impl Drop for EditorSession {
    /// 会话结束时清掉自己的 PCM 暂存目录。
    ///
    /// 【为什么必须有】这个目录是按命名空间（含 pid 与序号）建的，宿主每次启动都会
    /// 得到新目录；没有回收点就会在磁盘上无限累积渲染用的 PCM。清理失败只留日志，
    /// 不影响关闭流程。
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir_all(&self.pcm_dir) {
            // 目录可能从未被创建过（没有渲染发生）—— 那不算错误。
            if error.kind() != std::io::ErrorKind::NotFound {
                crate::log_line(&format!("plugin PCM scratch cleanup failed: {error}"));
            }
        }
    }
}

/// 一次淡变发布的读数（见 [`EditorSession::fade_readout`]）。
///
/// 【为什么是一个显式的值】它要跨出 `self.timeline` 的作用域之后才写进日志 ——
/// `emit_limited_key` 自己有一把锁，而在时间线作用域里再取一把锁是这个仓库踩过两次
/// 的坑（见 `hifishifter_plugin_core::sync` 的模块文档）。
struct FadeReadout {
    covered: usize,
    expected: usize,
    clips: usize,
    min_in: f64,
    min_out: f64,
    min_auto_in: f64,
    min_auto_out: f64,
}

impl EditorSession {
    pub(crate) fn has_local_clipboard(&self) -> bool {
        self.local_clipboard.lock_or_recover().is_some()
    }

    /// 当前编辑器时间线里这条 clip 的来源（运行时账本）。
    pub(crate) fn clip_origin(&self, clip_id: &str) -> Option<crate::editor::origins::ClipOrigin> {
        self.origins.lock_or_recover().clip(clip_id)
    }

    /// 把当前时间线上的本地轨 / 本地 MIDI 写回 ARA 的 `EditState.local_timeline`。
    /// Capture 的本地层由 `CaptureEdits` 持久化，不走这里。
    pub(crate) fn persist_local_layer(&self, timeline: &TimelineState) {
        let Some(document) = self.document() else {
            return;
        };
        let origins = self.origins.lock_or_recover().clone();
        let mut local = crate::editor::local_timeline::LocalTimeline::default();
        for track in &timeline.tracks {
            if origins.track(&track.id) == Some(crate::editor::origins::TrackOrigin::Local) {
                local
                    .tracks
                    .push(crate::editor::local_timeline::LocalTrack::from_track(track));
            }
        }
        for clip in &timeline.clips {
            if origins.clip(&clip.id) != Some(crate::editor::origins::ClipOrigin::LocalMidi) {
                continue;
            }
            if let Some(local_clip) = crate::editor::local_timeline::LocalMidiClip::from_clip(clip)
            {
                local.midi_clips.push(local_clip);
            }
        }
        local.stabilize(&self.namespace);
        {
            let mut edits = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
            if edits.local_timeline.tracks == local.tracks
                && edits.local_timeline.midi_clips.len() == local.midi_clips.len()
                && edits
                    .local_timeline
                    .midi_clips
                    .iter()
                    .zip(&local.midi_clips)
                    .all(|(a, b)| {
                        a.id == b.id
                            && a.track_id == b.track_id
                            && a.start_sec == b.start_sec
                            && a.length_sec == b.length_sec
                            && a.take.content_hash == b.take.content_hash
                    })
            {
                return;
            }
            edits.local_timeline = local.clone();
            edits.revision = edits.revision.saturating_add(1);
        }
        *document.local_timeline_cache.lock_or_recover() = local;
        document.render_epoch.fetch_add(1, Ordering::AcqRel);
        document.note_presentation_changed();
    }

    /// 宿主是否为本文档提供撤销栈（由 `ExtensionOwner::editor_session` 写入）。
    pub(crate) fn set_host_history(&self, available: bool) {
        // Capture 没有文档：它的历史永远是本地时间线历史。
        if self.document().is_some() {
            self.host_history.store(available, Ordering::Release);
        }
    }

    /// 宿主模式（有宿主撤销栈）：`TimelineHistory` 不记任何步骤，参数历史只在 ParamHistory。
    pub(super) fn host_history_enabled(&self) -> bool {
        self.document().is_some() && self.host_history.load(Ordering::Acquire)
    }

    /// 是否有显式的 `begin_undo_group` 组开着。
    pub(super) fn gesture_open(&self) -> bool {
        self.gesture.lock_or_recover().is_some()
    }

    /// 推一次本地历史状态事件。宿主模式不发：那一份由 `owner.history_authority().snapshot`
    /// 推送（宿主栈），本地 `TimelineHistory` 的载荷会把它覆盖成另一本账。
    pub(super) fn emit_history_state(&self) {
        // 双栈：宿主模式下只有本地层刚被编辑且本地栈有记录时才推本地历史，
        // 否则沿用宿主栈（避免把宿主面板覆盖成另一本账）。
        if self.host_history_enabled()
            && !(self.last_edit_origin() == EditOrigin::Local && self.local_history_has_records())
        {
            return;
        }
        self.emit(
            "history_state",
            crate::editor::commands::history_state(self),
        );
    }

    /// 记录最近一次编辑的来源。
    pub(crate) fn note_edit_origin(&self, origin: EditOrigin) {
        self.last_edit_origin
            .store(matches!(origin, EditOrigin::Local) as u8, Ordering::Release);
    }

    pub(crate) fn last_edit_origin(&self) -> EditOrigin {
        if self.last_edit_origin.load(Ordering::Acquire) != 0 {
            EditOrigin::Local
        } else {
            EditOrigin::Host
        }
    }

    /// 本地栈能否按 delta 走一步（越界返回 false，调用方回退宿主栈）。
    pub(crate) fn local_history_can_step(&self, delta: i64) -> bool {
        let history = self.history.lock_or_recover();
        if delta < 0 {
            history.position >= delta.unsigned_abs() as usize && !history.records.is_empty()
        } else if delta > 0 {
            history.position < history.records.len()
                && history.position.saturating_add(delta as usize) <= history.records.len()
        } else {
            false
        }
    }

    pub(crate) fn local_history_has_records(&self) -> bool {
        !self.history.lock_or_recover().records.is_empty()
    }

    /// 本地（无宿主撤销栈）时间线历史打点；调用方已判定应记录。
    pub(super) fn record_local_history_checkpoint(&self, timeline: &TimelineState, label: &str) {
        self.note_edit_origin(EditOrigin::Local);
        history::checkpoint(
            &mut self.history.lock_or_recover(),
            timeline,
            label.to_owned(),
            || None,
        );
    }
}

impl ParamHost for EditorSession {
    /// ARA 形态：曲线权威在文档里，时间线上的数组只是派生缓存。
    /// Capture 形态没有文档 —— 那里的时间线**就是**权威（与独立 App 同义）。
    fn uses_param_authority(&self) -> bool {
        self.document().is_some()
    }

    fn read_authority_frames(
        &self,
        track_id: &str,
        param: &str,
        start_frame: u32,
        frame_count: u32,
        stride: Option<u32>,
        with_sentinel: Option<bool>,
        binary: Option<bool>,
    ) -> Option<Result<hifishifter_kernel::models::ParamFramesPayload, String>> {
        let document = self.document()?;
        let host = track_id
            .strip_prefix(&self.namespace)
            .unwrap_or(track_id)
            .to_owned();
        self.refresh_analysis_baseline_for_root(&host, param);
        Some(document.read_authority_frames(
            &host,
            param,
            start_frame,
            frame_count,
            stride,
            with_sentinel,
            binary,
        ))
    }

    fn write_authority_frames(
        &self,
        track_id: &str,
        param: &str,
        start_frame: u32,
        values: &[f32],
        present: Option<&[bool]>,
        checkpoint: bool,
    ) -> Option<Result<serde_json::Value, String>> {
        let document = self.document()?;
        let host = track_id
            .strip_prefix(&self.namespace)
            .unwrap_or(track_id)
            .to_owned();
        if checkpoint {
            self.checkpoint_authority_step();
        }
        let rev_before = document.authority_revision();
        let write_started = std::time::Instant::now();
        let result =
            document.write_authority_range(&host, param, start_frame, values, present, false);
        let write_ms = write_started.elapsed().as_millis();
        if result.is_ok() {
            let rev_after = document.authority_revision();
            let gesture = self.param_commit_seq.fetch_add(1, Ordering::AcqRel) + 1;
            log::info!(
                "[param] commit stroke gesture={gesture} start_frame={start_frame} frames={} rev_before={rev_before} rev_after={rev_after} write_ms={write_ms}",
                values.len()
            );
            self.note_authority_step();
            self.refresh_display_from_document();
            self.mark_dirty();
            self.request_render();
            self.publish_timeline_derived();
            // 【为什么在 refresh 之后】指纹读的是 `self.timeline` 里的派生数组，它由上一行
            // 从文档权威重新装出来 —— 提前记会给这一次编辑算到**上一笔**的曲线上。
            if is_pitch_curve_param(param) {
                // 【记的是**呈现 id**】窗口要与 `timeline.clips[].track_id` 同一套 id 才能
                // 对得上（`host` 是剥掉命名空间的裸宿主 id，按它反查根轨道恒失败）。
                self.note_pitch_edit(track_id, start_frame, values.len() as u32);
            }
        }
        Some(result)
    }

    fn restore_authority_frames(
        &self,
        track_id: &str,
        param: &str,
        start_frame: u32,
        frame_count: u32,
        checkpoint: bool,
    ) -> Option<Result<serde_json::Value, String>> {
        let document = self.document()?;
        let host = track_id
            .strip_prefix(&self.namespace)
            .unwrap_or(track_id)
            .to_owned();
        // 【撤销点只在真的会改的时候压】旧实现无条件 `checkpoint_authority_step()`，
        // 于是"什么都没擦"（区间里没有 run、或被夹成 0 帧）也会在撤销栈上留一步 ——
        // 用户按下去什么都不会发生，却要多按一次撤销才能回去。
        let will_change = document.authority_has_runs_in(&host, param, start_frame, frame_count);
        if checkpoint && will_change {
            self.checkpoint_authority_step();
        }
        let result =
            document.restore_authority_range(&host, param, start_frame, frame_count, false);
        // 【只有真的改了才推动下游】`changed == false` 时刷新显示 / 标脏 / 请求渲染
        // 全是无谓的：一次 no-op 右键会触发一次整份重合成与一次自动渲染。
        let changed = result
            .as_ref()
            .ok()
            .and_then(|value| value.get("changed"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        if result.is_ok() && changed {
            self.note_authority_step();
            self.refresh_display_from_document();
            self.mark_dirty();
            self.request_render();
            self.publish_timeline_derived();
            if is_pitch_curve_param(param) {
                self.note_pitch_edit(track_id, start_frame, frame_count);
            }
        }
        Some(result)
    }

    fn authority_revision(&self) -> u64 {
        self.document()
            .map(|document| document.authority_revision())
            .unwrap_or_else(|| self.generation.load(Ordering::Acquire))
    }

    fn timeline(&self) -> &Mutex<TimelineState> {
        &self.timeline
    }
    fn checkpoint_timeline(&self, timeline: &TimelineState, operation: HistoryOp) {
        // 宿主模式只有一本历史（宿主栈 + ParamHistory）；组内写入由组自己的检查点覆盖。
        if self.host_history_enabled() {
            self.note_edit_origin(EditOrigin::Host);
            return;
        }
        if self.gesture_open() {
            return;
        }
        self.record_local_history_checkpoint(timeline, operation.key());
    }
    fn mark_dirty(&self) {
        self.revision_bumps_dirty.fetch_add(1, Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::AcqRel);
        // 【曲线写入 = 参数语义变了】前端必须重取这一窗（它现在拿着的那份已经旧了）。
        self.params_revision.fetch_add(1, Ordering::AcqRel);
        self.mark_metadata_dirty();
    }

    fn note_param_edit(&self, intent: hifishifter_kernel::editor::ParamEditIntent) {
        let mut intents = self.param_intents.lock_or_recover();
        if intents.len() >= 256 {
            intents.remove(0);
        }
        intents.push(intent);
    }
    fn publish_timeline(&self, timeline: TimelineState) {
        // 【为什么在分支之前】这是"时间线变了"的**唯一**统一信号：所有曲线写入
        // （set_param_frames / restore / convert_mix_param / set_static_param /
        // stretch_track_linked_params）与撤销重做都会走到这里。Capture 的渲染版本闸
        // 以它为据，因此不标脏的改动也不会被跳过（见字段说明）。
        self.revision_bumps_publish.fetch_add(1, Ordering::Relaxed);
        self.timeline_revision.fetch_add(1, Ordering::AcqRel);
        self.clip_count
            .store(timeline.clips.len() as u64, Ordering::Release);
        // Capture：没有宿主可写回 —— 参数就是权威，落在本会话的时间线上。
        // 只需要排一次重渲染（owner 的 Capture 渲染准备会读这份时间线）。
        if self.is_capture() {
            self.request_render();
            return;
        }
        // 【重基 + 重放】提交闸在"宿主在我编辑期间动过"时会返回 Conflict。
        //
        // 那条冲突是**可重基**的：用户的意图是"这条曲线的这几个帧改成这些值"，与
        // "宿主在这期间移动了 item"在语义上并不冲突 —— 只要把差分落到**编辑器现在
        // 看到的那份基线**上。旧实现把这种冲突写进 `self.error`，而
        // `prepare_apply` 见错即停 ⇒ 一次瞬时冲突就让自动渲染停摆到用户下一次
        // 成功的操作。这是"编辑之后没有声音"的第二个成因。
        //
        // 现在：每次重放前取一份**新基线**（`refresh_baseline`），最多
        // `MAX_EDIT_REPLAYS` 次。重放的输入是"用户意图的差分"，与几何无关，所以
        // 不会无限循环；只有"连差分都无法表达"（目标轨已不存在）才会耗尽。
        const MAX_EDIT_REPLAYS: usize = 3;
        let mut attempt = 0_usize;
        let mut failure: Option<String> = None;
        loop {
            match self.submit_workspace_edit(&timeline) {
                Ok(()) => {
                    *self.error.lock_or_recover() = None;
                    // 【提交成功必须重合成】`publish_timeline` 只负责把用户的编辑写进
                    // 权威；它此前**从不**请求渲染。于是"编辑被采纳"与"声音更新"之间
                    // 只靠"分析刚好也变了"这条巧合连着 —— 分析已缓存时，界面显示已
                    // 应用、声音永远停在旧版本（状态快照里 `pending=false`）。
                    self.request_render();
                    break;
                }
                Err(error) => {
                    let retryable = crate::editor::errors::is_replayable_edit_conflict(&error);
                    if retryable && attempt < MAX_EDIT_REPLAYS {
                        attempt += 1;
                        // 取新基线：下一次提交必须以"编辑器现在看到的那一份"为差分基准。
                        // 取不到就当作耗尽 —— 拿旧基线重放会把几何差异当成用户改动写回。
                        if let Err(reload) = self.refresh_baseline() {
                            failure = Some(format!(
                                "{error}; the baseline could not be refreshed ({reload})"
                            ));
                            break;
                        }
                        continue;
                    }
                    failure = Some(error);
                    break;
                }
            }
        }
        match failure {
            None => {}
            Some(error) => {
                if crate::editor::errors::is_replayable_edit_conflict(&error) {
                    // 【瞬时冲突不进 `self.error`】那个位置是"终态、需要用户处置"的。
                    // 放进去会让 `prepare_apply` 永久短路（见 R7）。这里只进渲染读数，
                    // 并把"这次编辑没有被采纳"记成可读的读数 —— 用户至少知道该重画。
                    // 【短句进 UI，长句进日志】状态栏只留"这次编辑没落上"，**原因**
                    // 放进 `errorDetail`：它是内部诊断（含子串与代次），原样展示只会
                    // 让用户读一屏看不懂的字。
                    self.note_render_error(
                        RenderErrorCode::EditNotApplied,
                        "This edit was not applied; draw it again or refresh",
                        format!(
                            "Conflict: this edit was not applied after {} attempt(s): {error}",
                            attempt + 1
                        ),
                    );
                    if let Some(document) = self.document() {
                        document.note_edit_dropped(format!(
                            "replay budget exhausted after {} attempt(s): {error}",
                            attempt + 1
                        ));
                    }
                } else {
                    // 【为什么不再写 `self.error`】那个位置是"终态、需要用户处置"的。
                    // 一次"这次没落上"放进去会让 `prepare_apply` 永久短路（渲染停摆），
                    // 也会让 `after_write` 把之后每一次**成功**的写入都报成失败 ——
                    // 前端于是把已经生效的笔画回滚掉，用户看到的就是"参数线回退"。
                    self.note_render_error(
                        RenderErrorCode::EditNotApplied,
                        "This edit was not applied; draw it again or refresh",
                        error.clone(),
                    );
                    if let Some(document) = self.document() {
                        document.note_edit_dropped(error);
                    }
                }
            }
        }
    }
}

/// MIDI 导入在插件里与 App 共用同一份编排（`kernel::editor::midi_import`）：写的是
/// 插件自己的音高曲线，不碰宿主几何。唯一差异是剪贴板载荷缓存归本会话持有。
impl MidiImportHost for EditorSession {
    fn clipboard_midi(&self) -> &Mutex<std::collections::VecDeque<(String, Vec<u8>)>> {
        &self.clipboard_midi
    }
}

// 【为什么不是 `#[cfg(test)]`】`workspace_fixture` 也被格式外壳的测试
// （`hifishifter-vst3`）使用；`test-support` 特性让它在产品构建里依然不存在，
// 同时对外壳的测试构建可见。判据见 format_feature_boundary。
#[cfg(any(test, feature = "test-support"))]
// 【为什么条件 allow】`test-support` 特性单独编译（外壳的测试构建）时，本模块的
// `#[test]` 入口不会运行，辅助夹具于是全部"从未使用"。测试构建（`cfg(test)`）下
// 不需要这条豁免，保持缺陷类告警的灵敏度。
#[cfg_attr(not(test), allow(dead_code))]
pub mod tests;

#[cfg(test)]
mod host_selection_tests;

/// 「自动写入 Take 音高」的会话级判据。
///
/// 【为什么这些是会话级测试】判据全在会话上：谁被改了、哪条片段的包络与音高线不同步、
/// 开关关着时该不该碰宿主。写错任何一条都不会报错 —— 只会在用户不知情的时候改写（或
/// 悄悄不再改写）REAPER 里的数据。
#[cfg(test)]
mod auto_pitch_write_tests;

#[cfg(test)]
mod apply_state_cache_tests;
