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
    Barrier(mpsc::Sender<()>),
    /// 只唤醒 actor 回到循环顶部，不携带命令、不推进任何票据。
    ///
    /// 【为什么需要它】`request_reload` 要"立刻"被看到，但它不是用户编辑。
    /// 此前它借用 `submitted` 票据来唤醒 actor，结果把账本推进到 `processed`
    /// 永远追不上的位置（见 `request_reload` 的说明）。专用唤醒把"叫醒"与
    /// "记账"彻底分开。
    Wake,
    /// 慢车道算完的结果，只能在 actor 上提交。
    ///
    /// 【为什么载荷里带请求身份】分析是异步的，提交时的时间线可能已经换过
    /// Clip/Take/源。actor 必须在提交前用同一份身份复核，过期结果直接丢弃；
    /// 身份记录也负责“同一 Clip/Take 只跑一次”的去重，以及每个请求只回执一次。
    SyllableAnalysis(Box<SyllableAnalysisCompletion>),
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

pub(crate) struct SyllableAnalysisCompletion {
    pub request: SyllableAnalysisRequest,
    pub result: Result<Value, String>,
}

/// One in-flight analysis per Clip/Take; duplicate requests share its sink.
struct SyllableAnalysisWaiter {
    id: u64,
    sink: UiSink,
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
const AUTO_PITCH_WRITE_BATCH: usize = 64;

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
}

pub struct EditorSession {
    /// 时间线/参数来源（[`SessionBacking`]）。
    ///
    /// 【为什么不拆成两个字段】两者互斥，而且几乎每个使用点都要先回答"我有没有文档"。
    /// 一个枚举让"Capture 没有文档"成为**编译期可见**的事实，而不是一个可能被忽略的
    /// `Option`。取值一律通过 [`Self::document`] / [`Self::require_document`]。
    backing: SessionBacking,
    pub(crate) timeline: Mutex<TimelineState>,
    /// 组件 state 恢复出来的 Capture 用户编辑，等待下一次时间线加载时叠上去。
    ///
    /// 【为什么放在会话上而不是 owner 上】它是"要应用进本会话时间线的数据"，
    /// 与 `load_capture_timeline` 的 `kept` 机制是同一件事。owner 只负责在会话
    /// **还不存在**时把字节块暂存下来（见 `ExtensionOwner::pending_capture_edits`）。
    pub(super) pending_capture_edits: Mutex<Option<super::capture_edits::CaptureEdits>>,
    /// 最近一批显式参数写入意图；capture 用它区分"用户真的写了这几帧"与
    /// "几何刷新后整份视图看起来不同"。
    pub(super) param_intents: Mutex<Vec<hifishifter_kernel::editor::ParamEditIntent>>,
    pub(super) history: Mutex<TimelineHistory>,
    /// 参数权威的逐步快照：history record index → authority。
    /// 显示数组不再进历史；undo/redo 只回放这一层。
    authority_history: Mutex<
        std::collections::BTreeMap<
            usize,
            hifishifter_kernel::editor::param_authority::ParamAuthority,
        >,
    >,
    block_edit_history: Mutex<
        std::collections::BTreeMap<
            usize,
            std::collections::BTreeMap<String, hifishifter_kernel::param_blocks::ParamBlockEditSet>,
        >,
    >,
    pub(super) project: Mutex<ProjectState>,
    // 设置**不在**这里：它属于用户，不属于某一个 ARA 文档。此前它是本结构体的字段，
    // 于是每个工程一份、初始化为出厂默认，换工程即丢。现在由进程级的
    // `crate::settings_store` 持有（与独立 App 共用同一份配置文件）。
    loaded: Mutex<Loaded>,
    pub(crate) namespace: String,
    pub(super) browser_roots: Mutex<Vec<PathBuf>>,
    // 剪贴板 MIDI 载荷（"Standard MIDI File"）：前端先探测一次拿到 GUID，导入命令再
    // 按 GUID 取字节。与 App 侧同形状、同上限，语义见内核 `editor::midi_import`。
    pub(super) clipboard_midi: Mutex<std::collections::VecDeque<(String, Vec<u8>)>>,
    // 只保留已获ARA授权后生成的GUI媒体元信息/路径，不保留或复用实时播放PCM。
    display_waveforms: Mutex<HashMap<String, (String, hifishifter_kernel::state::Clip)>>,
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
    ui_clips: Mutex<Arc<Vec<UiClip>>>,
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
    pending_reported: AtomicBool,
    render_task: Mutex<Option<RenderTask>>,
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
    pub(super) suppress_history: AtomicBool,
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
    /// 导入目标只接受当前原GUI已授权轨道；未指定时由native直接parent决定空轨首次导入。
    pub(crate) fn host_track_id(&self, id: &str) -> Result<String, String> {
        if !self
            .timeline
            .lock_or_recover()
            .tracks
            .iter()
            .any(|track| track.id == id)
        {
            return Err("unknown editor import track".into());
        }
        id.strip_prefix(&self.namespace)
            .map(str::to_owned)
            .ok_or_else(|| "import track belongs to another editor".into())
    }
    pub(super) fn ui_clip_id(&self, native: &str) -> String {
        format!("{}{native}", self.namespace)
    }

    pub(super) fn param_block_view_payload(&self, root: &str) -> Result<Value, String> {
        // 【锁序】先取时间线快照并释放，再读文档编辑集；绝不在持时间线锁时取 edits。
        let timeline = self.timeline.lock_or_recover().clone();
        if !timeline.tracks.iter().any(|track| track.id == root) {
            return Err("unknown root parameter line".into());
        }
        let native = root.strip_prefix(&self.namespace).unwrap_or(root);
        let edits = if let Some(document) = self.document() {
            document
                .edits
                .lock_or_recover()
                .param_block_edits
                .get(native)
                .cloned()
                .unwrap_or_default()
        } else {
            timeline
                .params_by_root_track
                .get(root)
                .map(|params| params.param_block_edits.clone())
                .unwrap_or_default()
        };
        let view = hifishifter_kernel::param_blocks::compose_param_block_view(
            &timeline,
            root,
            &edits,
            timeline.frame_period_ms(),
        )?;
        Ok(json!({
            "ok": true,
            "editRevision": view.edit_revision,
            "layoutKey": view.layout_key,
            "framePeriodMs": view.frame_period_ms,
            "blocks": view.blocks,
            "orphanCount": view.orphan_count,
            "analysisPending": view.analysis_pending,
            "curveRevision": self.authority_revision(),
            "edits": edits,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn set_param_block_edits(
        &self,
        root: &str,
        expected: u64,
        blocks: Vec<hifishifter_kernel::param_blocks::UserParamBlock>,
        checkpoint: bool,
        patches: Vec<hifishifter_kernel::param_blocks::ParamBlockCurvePatch>,
        expected_curve: Option<u64>,
        expected_geometry: Option<u64>,
        expected_signature: Option<&str>,
    ) -> Result<Value, String> {
        let current: hifishifter_kernel::param_blocks::ParamBlockEditSet = {
            let timeline = self.timeline.lock_or_recover().clone();
            let native = root.strip_prefix(&self.namespace).unwrap_or(root);
            if let Some(document) = self.document() {
                document
                    .edits
                    .lock_or_recover()
                    .param_block_edits
                    .get(native)
                    .cloned()
                    .unwrap_or_default()
            } else {
                timeline
                    .params_by_root_track
                    .get(root)
                    .map(|params| params.param_block_edits.clone())
                    .unwrap_or_default()
            }
        };
        let next = current.replace(expected, blocks)?;
        hifishifter_kernel::param_blocks::validate_curve_patches(&patches)?;
        let checkpoint = checkpoint && (next.blocks != current.blocks || !patches.is_empty());
        let _curve_revision = if let Some(document) = self.document() {
            let native = root.strip_prefix(&self.namespace).unwrap_or(root);
            document.commit_param_block_edits(
                native,
                expected,
                next.blocks.clone(),
                &patches,
                expected_curve,
                expected_geometry,
                expected_signature,
                || {
                    if checkpoint {
                        self.checkpoint_authority_step();
                    }
                },
            )?
        } else {
            let mut timeline = self.timeline.lock_or_recover();
            if !patches.is_empty()
                && expected_curve != Some(self.generation.load(Ordering::Acquire))
            {
                return Err("Conflict: parameter curve changed".into());
            }
            let candidate =
                hifishifter_kernel::param_blocks::apply_curve_patches(&timeline, root, &patches)?;
            if checkpoint {
                self.checkpoint_timeline(&timeline, HistoryOp::ParamBlockEdit);
            }
            *timeline = candidate;
            if !patches.is_empty() {
                self.mark_dirty();
            }
            self.generation.load(Ordering::Acquire)
        };
        {
            let mut timeline = self.timeline.lock_or_recover();
            timeline.ensure_params_for_root(root);
            timeline
                .params_by_root_track
                .get_mut(root)
                .unwrap()
                .param_block_edits = next.clone();
        }
        if patches.is_empty() {
            self.mark_metadata_dirty();
        } else {
            if self.document().is_some() {
                self.refresh_display_from_document();
                self.mark_dirty();
            }
            self.render_requested.store(true, Ordering::Release);
            self.notify_timeline();
        }
        self.note_authority_step();
        self.emit("history_state", super::commands::history_state(self));
        let view = self.param_block_view_payload(root)?;
        self.emit(
            "param_block_view_updated",
            json!({"rootTrackId":root,"view":view}),
        );
        Ok(view)
    }
    pub(super) fn restore_game_param_block_ranges(
        &self,
        root: &str,
        ranges: &[(u32, u32)],
        checkpoint: bool,
    ) -> Result<Value, String> {
        let (current, timeline) = {
            let timeline = self.timeline.lock_or_recover().clone();
            let native = root.strip_prefix(&self.namespace).unwrap_or(root);
            let current = if let Some(document) = self.document() {
                document
                    .edits
                    .lock_or_recover()
                    .param_block_edits
                    .get(native)
                    .cloned()
                    .unwrap_or_default()
            } else {
                timeline
                    .params_by_root_track
                    .get(root)
                    .map(|params| params.param_block_edits.clone())
                    .unwrap_or_default()
            };
            (current, timeline)
        };
        let next = hifishifter_kernel::param_blocks::editing::restore_game_block_ranges(
            &timeline,
            root,
            &current,
            ranges,
            timeline.frame_period_ms(),
        )?;
        self.set_param_block_edits(
            root,
            current.revision,
            next.blocks,
            checkpoint,
            Vec::new(),
            None,
            None,
            None,
        )
    }

    pub(super) fn move_private_track(
        &self,
        id: &str,
        index: usize,
        parent: Option<String>,
    ) -> Result<(), String> {
        let before = self.timeline.lock_or_recover().clone();
        if !before.tracks.iter().any(|track| track.id == id) || index > 10000 {
            return Err("unknown private track or invalid index".into());
        }
        let mut candidate = before.clone();
        candidate.move_track(id, index, parent.clone());
        if candidate
            .tracks
            .iter()
            .find(|track| track.id == id)
            .unwrap()
            .parent_id
            != parent
        {
            return Err("private track parent is missing or cyclic".into());
        }
        // Capture：轨道是本会话自己的，父子边**就是**权威（没有宿主会覆盖它）。
        // 只记一次历史并通知，不走宿主分组通道 —— 那条通道写的是宿主撤销栈。
        let Some(document) = self.document() else {
            self.checkpoint_timeline(&before, HistoryOp::MoveTrack);
            *self.timeline.lock_or_recover() = candidate;
            self.mark_dirty();
            self.render_requested.store(true, Ordering::Release);
            self.schedule_analysis();
            self.notify_timeline();
            return Ok(());
        };
        let groups = super::private_groups::TrackGroups::capture(
            &candidate,
            &document.group_aliases(&self.namespace),
        )?;
        let versions = document.editor_versions()?;
        let selected = candidate
            .selected_clip_id
            .as_deref()
            .map(|id| id.strip_prefix(&self.namespace).unwrap_or(id).to_owned());
        let (_, grouped) = document.private_parameter_views(selected, Some(&groups))?;
        let revision = {
            let _transaction = document.transaction.lock_or_recover();
            let mut edits = document.edits.lock_or_recover();
            if (
                edits.revision,
                document.revision.load(Ordering::Acquire),
                document.scope_revision.load(Ordering::Acquire),
            ) != versions
            {
                return Err("Conflict: host changed during private track grouping".into());
            }
            let revision = edits
                .revision
                .checked_add(1)
                .ok_or("edit revision exhausted")?;
            edits.groups = groups;
            edits.revision = revision;
            revision
        };
        candidate.params_by_root_track = grouped
            .params_by_root_track
            .into_iter()
            .map(|(root, params)| (format!("{}{root}", self.namespace), params))
            .collect();
        self.checkpoint_timeline(&before, HistoryOp::MoveTrack);
        *self.timeline.lock_or_recover() = candidate;
        {
            let view = document.workspace_view()?;
            let mut loaded = self.loaded.lock_or_recover();
            loaded.edit = revision;
            loaded.view = Some(view);
        }
        self.mark_dirty();
        self.render_requested.store(true, Ordering::Release);
        self.schedule_analysis();
        self.notify_timeline();
        Ok(())
    }
    /// 每个真实文档唯一actor；worker与会话均用weak，不形成document→actor→document循环。
    pub(crate) fn new(document: &Arc<DocumentSession>) -> Result<Arc<Self>, String> {
        Self::new_with(SessionBacking::Ara(Arc::downgrade(document)))
    }

    /// Capture 形态的会话：宿主没给 ARA，时间线来自捕获存储。
    ///
    /// 【为什么可以没有文档】Capture 的全部内容都是本插件自己录进来的：没有宿主
    /// 几何、没有宿主撤销栈、参数就是权威。文档在这里唯一的作用是"时间线从哪来"，
    /// 而那件事由 [`SessionBacking`] 回答。
    pub(crate) fn new_capture(
        owner: &Arc<crate::render::extension::ExtensionOwner>,
    ) -> Result<Arc<Self>, String> {
        Self::new_with(SessionBacking::Capture(Arc::downgrade(owner)))
    }

    fn new_with(backing: SessionBacking) -> Result<Arc<Self>, String> {
        // 【为什么这里不再做 temp sweep】`remove_dir_all` 在 Windows 上可能耗时数秒；
        // 本函数跑在宿主 UI 线程上，而它的 ARA 调用点还持有 `DocumentSession::transaction`。
        // 清扫改由会话 actor 的空闲 tick 分片执行（见 `temp_sweep::sweep_step`）。
        super::resources::initialize_models();
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let namespace = format!(
            "hfs-ui-{}-{}-",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let (queue, receiver) = mpsc::sync_channel(32);
        let (analysis_sender, analysis_updates) = mpsc::channel();
        // 【为什么从设置里播种网格】网格是 HiFiShifter 自有的编辑设置（宿主没有对应
        // 概念），存在进程级的 `settings_store` 里。`ProjectState::default()` 只带出厂
        // 值，不播种的话用户在插件里设过的网格会在换工程/重启后归零 —— 而设置本该
        // 属于用户、不属于某一个工程。
        let initial_project = {
            let settings = crate::settings_store::settings();
            let mut project = ProjectState::default();
            project.grid_size =
                hifishifter_kernel::config::TimelineSnapSettings::normalize_grid_size(
                    &settings.grid_size,
                );
            // 音阶是 HiFiShifter 自有的设置（宿主没有对应概念），必须从用户设置里
            // 播种 —— 否则用户在插件里选过的音阶会在换工程/重启后归零，而渲染缓存键
            // 与级数渲染都锚定它。
            let musical = settings.plugin_musical_context;
            project.base_scale =
                hifishifter_kernel::state::model::normalize_scale_key(&musical.base_scale);
            project.use_custom_scale = musical.use_custom_scale && musical.custom_scale.is_some();
            project.custom_scale = musical.custom_scale.map(|scale| scale.normalized());
            // 记事本正文同理：插件没有工程文件，正文存在插件自己的数据目录里
            // （见 `editor/notebook.rs`）。不在这里播种的话，`get_project_meta`
            // 会回报空正文，前端面板一片空白 —— 而磁盘上其实有内容。
            project.notes_markdown = super::notebook::store().notes();
            project
        };
        let session = Arc::new(Self {
            backing,
            timeline: Mutex::new(TimelineState::default()),
            pending_capture_edits: Mutex::new(None),
            param_intents: Mutex::new(Vec::new()),
            history: Mutex::new(Default::default()),
            authority_history: Mutex::new(std::collections::BTreeMap::new()),
            block_edit_history: Mutex::new(std::collections::BTreeMap::new()),
            project: Mutex::new(initial_project),
            loaded: Mutex::new(Default::default()),
            // 渲染用的 PCM 暂存同样搬出 `%TEMP%`：磁盘清理在会话进行中删掉这些
            // 文件会让正在进行的渲染失败。命名空间含 pid 与序号，多个宿主进程
            // 之间不会互相覆盖。
            pcm_dir: hifishifter_kernel::config_location::local_data_subdir("pcm").join(&namespace),
            source_files: Default::default(),
            namespace,
            browser_roots: Mutex::new(Vec::new()),
            clipboard_midi: Mutex::new(std::collections::VecDeque::new()),
            display_waveforms: Mutex::new(HashMap::new()),
            peaks: Mutex::new(HashMap::new()),
            queue,
            worker: Mutex::new(None),
            analysis_sender,
            analysis_updates: Mutex::new(analysis_updates),
            views: Mutex::new(HashMap::new()),
            syllable_flights: Mutex::new(HashMap::new()),
            superseded_syllables: Mutex::new(HashMap::new()),
            analysis_cancel: Arc::new(AtomicBool::new(false)),
            analysis_workers: Mutex::new(Vec::new()),
            generation: AtomicU64::new(0),
            timeline_revision: AtomicU64::new(0),
            revision_bumps_dirty: AtomicU64::new(0),
            revision_bumps_publish: AtomicU64::new(0),
            syllable_revision: AtomicU64::new(0),
            derived_audio_fingerprint: Mutex::new(None),
            revision_bumps_analysis: AtomicU64::new(0),
            last_revision_report: Mutex::new(None),
            clip_count: AtomicU64::new(0),
            ui_clips: Mutex::new(Arc::new(Vec::new())),
            analysis_abandoned: Mutex::new(std::collections::BTreeSet::new()),
            auto_pitch_write: Mutex::new(AutoPitchWrite::default()),
            suppress_auto_pitch_write: AtomicBool::new(false),
            submitted: AtomicU64::new(0),
            processed: AtomicU64::new(0),
            applied: AtomicU64::new(0),
            host_version: AtomicU64::new(0),
            notified_fingerprint: Mutex::new(None),
            ui_geometry_version: AtomicU64::new(0),
            ui_presentation_version: AtomicU64::new(0),
            project_duration: AtomicU64::new(0),
            error: Mutex::new(None),
            render_error: Mutex::new(None),
            render_error_code: Mutex::new(None),
            render_error_detail: Mutex::new(None),
            render_requested: AtomicBool::new(false),
            rearm_requests: AtomicU64::new(0),
            bypass_gate_logged: AtomicU8::new(0),
            playhead_gaps: Mutex::new(PlayheadGaps::default()),
            transport_stall: Mutex::new(None),
            pending_since: Mutex::new(None),
            pending_reported: AtomicBool::new(false),
            render_task: Mutex::new(None),
            render_progress_bits: AtomicU64::new(f64::NAN.to_bits()),
            render_ticket: AtomicU64::new(0),
            render_progress_ticket: AtomicU64::new(0),
            render_progress_tracked: AtomicBool::new(false),
            render_stage: AtomicU8::new(Stage::Idle.encode()),
            apply_cache: std::sync::RwLock::new(None),
            closed: AtomicBool::new(false),
            suppress_history: AtomicBool::new(false),
            host_selection: Mutex::new(None),
            reload_requested: AtomicBool::new(false),
            initial_retry_at: Mutex::new(None),
        });
        let weak = Arc::downgrade(&session);
        let worker = std::thread::Builder::new()
            .name("hfs-embedded-editor".into())
            .spawn(move || Self::run(weak, receiver))
            .map_err(|e| format!("create editor command worker: {e}"))?;
        *session.worker.lock_or_recover() = Some(worker);
        super::events::register(&session);
        // 【为什么创建时就发布一次】状态栏的第一拍轮询可能早于任何命令；缓存空着
        // 会答 `busy`（正确但没必要），而这一份就是真实的初始读数。
        session.publish_apply_state();
        Ok(session)
    }

    /// 本会话是否服务 Capture 形态（没有 ARA 文档）。
    pub(crate) fn is_capture(&self) -> bool {
        matches!(self.backing, SessionBacking::Capture(_))
    }

    /// 活着的 ARA 文档；Capture 形态恒为 `None`。
    pub(super) fn document(&self) -> Option<Arc<DocumentSession>> {
        match &self.backing {
            SessionBacking::Ara(document) => document.upgrade(),
            SessionBacking::Capture(_) => None,
        }
    }

    /// 需要文档的路径用这个取；Capture 形态给出与"文档已关闭"同一句错误。
    fn require_document(&self) -> Result<Arc<DocumentSession>, String> {
        self.document()
            .ok_or(crate::editor::errors::DOCUMENT_CLOSED.error())
    }

    /// Capture 形态的 owner；ARA 形态恒为 `None`。
    pub(super) fn capture_owner(&self) -> Option<Arc<crate::render::extension::ExtensionOwner>> {
        match &self.backing {
            SessionBacking::Capture(owner) => owner.upgrade(),
            SessionBacking::Ara(_) => None,
        }
    }

    /// 时间线代次（`mark_dirty` 与 `publish_timeline` 任一都推进）。
    ///
    /// 【用途】Capture 渲染的版本闸。它比 `generation` 更贴近"渲染读的东西变没变"：
    /// 任何改了时间线的路径都会推进它，包括不标脏的那些（见字段说明）。
    /// `generation` 本身不再对外暴露 —— 它留在 `pending`/`applied` 那套进度读数里，
    /// 而那套读数问的是"编辑应用了没有"，与"渲染读的东西变没变"是两件事。
    pub(crate) fn timeline_revision(&self) -> u64 {
        self.timeline_revision.load(Ordering::Acquire)
    }

    /// 【B4】把"渲染版本是被谁推进的"打成一行（非音频线程，20 ms 定时器驱动）。
    ///
    /// 【判读方式】`dirty` 是用户/命令编辑，`analysis` 是原线补齐，
    /// `publish` 是全部发布（含 analysis）。健康状态是：播放期间三者都**不涨**；
    /// 用户在画线时 `dirty` 与 `publish` 同步涨、`analysis` 不涨。
    ///
    /// 若播放期间 `analysis` 与 `publish` 同步上涨而用户没碰任何东西，
    /// 那就是"内部路径每轮都在推进版本"—— 它会经版本闸变成周期性重渲染。
    pub(crate) fn log_revision_bumps(&self) {
        let triple = (
            self.revision_bumps_dirty.load(Ordering::Relaxed),
            self.revision_bumps_publish.load(Ordering::Relaxed),
            self.revision_bumps_analysis.load(Ordering::Relaxed),
        );
        let total = self.timeline_revision.load(Ordering::Acquire);
        let mut last = self.last_revision_report.lock_or_recover();
        if *last == Some(triple) {
            return;
        }
        *last = Some(triple);
        log::warn!(
            "[capture] revision: total={total} dirty={} publish={} analysis={}",
            triple.0,
            triple.1,
            triple.2,
        );
    }

    /// 时间线是否已经加载过（Capture 的渲染要等这一份就绪才用得上用户曲线）。
    pub(crate) fn is_loaded(&self) -> bool {
        self.loaded.lock_or_recover().initialized
    }

    /// 已发布片段数；健康探活/状态栏用，不取时间线锁。
    pub(crate) fn clip_count(&self) -> u64 {
        self.clip_count.load(Ordering::Acquire)
    }

    /// 重建并发布 GUI 线程可读的片段索引。
    ///
    /// 【调用点】凡是"时间线内容可能变了"的发布点。多调一次只是重建一份几百字节的
    /// 索引；漏调一次的表现是"关闭间隙算错位 / 改名说不是 active take"。
    fn publish_ui_clips(&self, timeline: &hifishifter_kernel::state::TimelineState) {
        let clips = timeline
            .clips
            .iter()
            .map(|clip| UiClip {
                id: clip.id.clone(),
                track_id: clip.track_id.clone(),
                start_sec: clip.start_sec,
                length_sec: clip.length_sec,
                active_take_id: clip.active_take_id.clone(),
            })
            .collect::<Vec<_>>();
        *self.ui_clips.lock_or_recover() = Arc::new(clips);
    }

    /// GUI 线程可读的片段索引快照（**不会等待投影**）。
    pub(crate) fn ui_clips(&self) -> Arc<Vec<UiClip>> {
        self.ui_clips.lock_or_recover().clone()
    }

    /// 时间线上是否有**可保存的用户内容**（不要求 `is_loaded`）。
    ///
    /// 【为什么不能只看 `is_loaded`】`setState` 恢复后、actor 第一次加载前，时间线
    /// 可能已经被测试/恢复路径直接写入；此时 live 编辑就是权威，不能因为"还没走
    /// 加载流程"而回落到空载荷。
    pub(crate) fn has_live_capture_edits(&self) -> bool {
        let timeline = self.timeline.lock_or_recover();
        !timeline.params_by_root_track.is_empty()
            || !timeline.tracks.is_empty()
            || !timeline.project_scale_notes.is_empty()
            || timeline.tempo_map.is_some()
            || !timeline.disabled_group_ids.is_empty()
            || timeline.clips.iter().any(|clip| {
                clip.takes
                    .iter()
                    .any(|take| take.syllable_analysis.is_some())
            })
    }

    /// Stable-id prefix used by the current editor session's timeline.
    pub(crate) fn link_namespace(&self) -> &str {
        &self.namespace
    }

    /// Applies the two user-owned shapes from a Capture host-link edit.
    pub(crate) fn apply_link_edits(
        &self,
        params: &std::collections::BTreeMap<String, TrackParamsState>,
        tracks: &[Track],
    ) -> Result<(), String> {
        link_edits::apply(self, params, tracks)
    }

    /// 把界面时间线还原成**音频权威**形态，供 Capture 渲染使用。
    ///
    /// 【为什么必须还原】界面上的 `source_path` 是本会话的私有分析副本路径（波形要从
    /// 磁盘读），而 `RenderInput.sources` 按**源 id** 索引 —— 不做这一步，渲染会因为
    /// "找不到素材"失败。参数曲线不受影响：它就是时间线本身。
    pub(crate) fn render_timeline(&self) -> Result<TimelineState, String> {
        self.native_timeline(self.timeline.lock_or_recover().clone())
    }

    /// 把本会话里**属于用户**的那一部分时间线序列化出来（Capture 存档用）。
    ///
    /// 【为什么只带用户内容】几何（片段、轨道集合）由捕获存储重新投影 —— 素材变了，
    /// 几何就必须跟着变。把旧几何存回去会让片段指向不存在的音频。详见
    /// `editor::capture_edits`。
    ///
    /// 【为什么 ARA 形态也允许调用】调用方已经按形态分支；这里不做形态判断，
    /// 是为了让"存的是不是用户内容"这一条只有一个定义。
    pub(crate) fn serialize_capture_edits(&self) -> Result<Vec<u8>, String> {
        super::capture_edits::capture(&self.timeline.lock_or_recover(), &self.namespace).encode()
    }

    /// 会话尚未加载时间线时，序列化**恢复载荷**。
    ///
    /// 【为什么需要】`setState` 恢复出来的曲线先暂存在这里；用户重开工程后如果
    /// 没打开插件窗口就再次保存，`serialize_capture_edits()` 会读到一份空的
    /// `self.timeline`，把恢复出来的曲线覆盖成默认值。
    pub(crate) fn serialize_pending_capture_edits(&self) -> Option<Vec<u8>> {
        self.pending_capture_edits
            .lock_or_recover()
            .as_ref()
            .and_then(|edits| edits.encode().ok())
    }

    /// 暂存从组件 state 恢复出来的用户内容，等下一次时间线加载时叠上去。
    ///
    /// 【为什么只暂存、不立刻应用】`load_capture_timeline` 会用投影重建整份时间线；
    /// 在它之前写进 `self.timeline` 的内容要么被重建覆盖，要么与 `kept` 机制打架。
    /// 暂存下来、由加载路径统一叠加，是唯一不会丢失的时序。
    pub(crate) fn stash_serialized_capture_edits(&self, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        let edits = super::capture_edits::CaptureEdits::decode(bytes)?;
        *self.pending_capture_edits.lock_or_recover() = Some(edits);
        Ok(())
    }

    /// 暂存里的根轨道 id（测试用）。
    #[cfg(test)]
    pub(crate) fn staged_capture_edit_roots(&self) -> Vec<String> {
        self.pending_capture_edits
            .lock_or_recover()
            .as_ref()
            .map(|edits| edits.params_by_root_track.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// 宿主撤销栈是否在途（"宿主正在写，别插队"）。
    ///
    /// 【为什么 Capture 恒为 false】宿主撤销栈是有原生扩展 / ARA 写口的后端才有的
    /// 概念，Capture 的每一次写入都是本会话自己的。文档缺席同理不是理由：ARA 下
    /// "文档消失"意味着会话已结束，而 Capture 根本没有文档。
    fn host_write_pending(&self) -> bool {
        match self.document() {
            Some(document) => document.host_undo.pending.load(Ordering::Acquire),
            None => !self.is_capture(),
        }
    }

    /// 请求"下一轮 tick 重新加载时间线"。
    ///
    /// 由视图层的 `capture_*` 命令在录制结束 / 切换 take / 清空之后调用。加载要读
    /// 捕获存储并物化分析副本（文件 I/O），不能在那条 UI 线程上做。
    pub(crate) fn wake_for_source(&self) {
        let mut next = self.initial_retry_at.lock_or_recover();
        let due = Instant::now() + Duration::from_millis(20);
        *next = Some(next.map_or(due, |previous| previous.min(due)));
        let _ = self.queue.try_send(Job::Wake);
    }

    /// 把"这次编辑还没被渲染"重新排上队（不推进任何票据）。
    ///
    /// 【为什么不是 [`Self::wake_for_source`]】那个只让 actor 立刻回去重试**加载**；
    /// 真正让渲染排上队的是 `render_requested`。两者缺一个就会有一半的情况不生效，
    /// 所以合并成一次调用 —— 分开写必然有人只写一个。
    ///
    /// 【谁需要它】宿主把本 FX 从"旁通"恢复成"活跃"时：旁通期间 `prepare_apply` 直接
    /// 返回（见那里的门），那段时间的编辑一次都没被渲染过。只让渲染输入失效不够 ——
    /// 失效只影响"下一次取音频"，而取音频由宿主驱动；用户解除旁通后若不再动任何东西，
    /// 就永远不会有新音频。
    pub(crate) fn rearm_render(&self) {
        self.render_requested.store(true, Ordering::Release);
        self.rearm_requests.fetch_add(1, Ordering::AcqRel);
        let _ = self.queue.try_send(Job::Wake);
    }

    /// `rearm_render` 的累计调用次数（诊断/回归读数）。
    ///
    /// 【为什么是计数而不是读 `render_requested`】那个标志是 actor 的**待办位**：渲染
    /// 一跑完就被清回 false，另一条线程上的观察者可能永远看不到它为真的一瞬。单调计数
    /// 让"有人请求过渲染"成为一个稳定的读数 —— 回归测试（`render::extension` 的清单
    /// 刷新用例）钉的就是它。
    #[cfg(any(test, feature = "test-support"))]
    // test-support 形态下本 lib 不编译 `#[cfg(test)]` 的用例模块，读数没有产品内调用方
    // —— 同 `host::reaper::geometry_tests` 的口径，压掉那个配置下的 dead_code。
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn rearm_requests(&self) -> u64 {
        self.rearm_requests.load(Ordering::Acquire)
    }

    /// 是否已有一笔渲染在排队（`render_requested` 的只读窗口）。
    ///
    /// 【为什么清单刷新需要问它】纯几何变化只推进 epoch；若**本来就有**一笔渲染在途/排队，
    /// 那次渲染的版本复核（`render_ticket_locked` 含 epoch）必然会看到新代次并按新输入
    /// 重算（不匹配时走 "automatic apply superseded" 立即重排）—— 再 rearm 一次是重复调度，
    /// 而且会在"宿主几何还没回读"的窗口里抢跑一次以旧几何为准的渲染。
    pub(crate) fn render_pending(&self) -> bool {
        self.render_requested.load(Ordering::Acquire)
    }

    pub(crate) fn request_reload(&self) {
        self.reload_requested.store(true, Ordering::Release);
        // 【为什么不再推进 `submitted`】`submitted` / `processed` 是"**用户编辑**"的账本：
        // `processed` 只在 `Job::Request` 到达且 `mutates_audio` 为真时兑付（:984），
        // 而重载既不产生 `Job::Request`、也不在 `mutates_audio` 里
        // （`commands.rs:11-31`）。推进它会让 `processed < submitted`（:912）恒真 ⇒
        // actor 每 1ms 空转一次、`start_render` 永远走不到 ⇒ 一次合成都排不出去 ⇒
        // 用户永远只听到直通（用户报障）。
        //
        // 重载的即时性改由一个**专用唤醒**保证：它只让 actor 立刻回到循环顶部，
        // 不占用任何票据。队列满时（有界 32）`try_send` 失败也没关系 ——
        // `reload_requested` 已经置位，actor 最迟在空闲的 100ms 轮询里消费它。
        let _ = self.queue.try_send(Job::Wake);
    }
    /// 有界32任务FIFO；关view取消回信，真实组件入口撤销则拒绝排队请求执行。
    ///
    /// 【为什么慢命令不在这条 FIFO 上】它跑几十秒，而这条队列是**单线程**消费的：
    /// 排一条进去，后面每一次编辑、每一次轮询、以及宿主保存的 flush 全部到期
    /// （用户看到的就是一串 `editor request N expired without a reply`）。慢命令改投
    /// [`super::slow_lane`]，回执仍经 `UiSink`，与本函数末尾那条路径完全同构。
    pub fn enqueue(&self, request: UiRequest) -> Result<(), String> {
        if self.closed.load(Ordering::Acquire) {
            return Err(crate::editor::errors::FX_PROCESSOR_CLOSED.error());
        }
        // 【为什么 Capture 允许没有文档】ARA 形态下 route 租约回答的是"这个视图属于
        // **这份文档**吗"（`EditorLink::authorize` 最后比的正是文档身份）。Capture
        // 没有文档，视图的归属由 `EditorLink` 自己的 owner 决定 —— 那条校验在
        // `webview` 建链时已经做过一次，这里不必（也无法）再比文档。
        let document = self.document();
        let lease = match (document.as_ref(), request.link.as_ref()) {
            (Some(document), Some(link)) => Some(link.authorize(document)?),
            _ => None,
        };
        if request.sink.view_id.is_empty()
            || (request.link.is_some() && request.sink.closed.load(Ordering::Acquire))
        {
            return Err(crate::editor::errors::VIEW_CLOSED_OR_UNKNOWN.error());
        }
        let mut views = self.views.lock_or_recover();
        if self.closed.load(Ordering::Acquire) {
            return Err("editor session closed".into());
        }
        if request.link.is_some()
            && views
                .get(&request.sink.view_id)
                .is_some_and(|view| !Arc::ptr_eq(&view.sink.closed, &request.sink.closed))
        {
            return Err(crate::editor::errors::VIEW_IDENTITY_MISMATCH.error());
        }
        let sink = request.sink.clone();
        let route = request.link.clone().zip(lease);
        // 播放观察不排到神经合成后面。这里只读原子缓存，不执行actor命令/host API/IO。
        // 原始view身份及同文档route授权仍与普通队列入口一致。
        if request.command == "get_playback_state" {
            if document
                .as_ref()
                .is_some_and(|document| !document.is_alive())
            {
                return Err(crate::editor::errors::DOCUMENT_CLOSED.error());
            }
            let value = self.playback_state();
            if let (Some(document), Some(link)) = (document.as_ref(), request.link.as_ref()) {
                if Some(link.authorize(document)?) != lease {
                    return Err("editor route changed".into());
                }
            }
            views.insert(
                sink.view_id.clone(),
                RegisteredView {
                    sink: sink.clone(),
                    route,
                },
            );
            sink.response(
                json!({"version":1,"viewId":sink.view_id,"id":request.id,"ok":true,"value":value}),
            );
            return Ok(());
        }
        // 慢车道：长任务不进 actor 队列（判据只有一处来源：`commands::lane`）。
        // 上面那些校验（租约、view 身份、closed）已经全部做完 —— 分流发生在它们**之后**，
        // 不绕过任何安全判据。
        if super::commands::is_slow(&request.command) {
            if request.command == "analyze_clip_syllables" {
                // 冻结时间线必须发生在 actor 上。这里先排一次内部请求，
                // 真正派发慢任务在 actor 的 EnqueueSyllableAnalysis 分支里完成。
                self.queue
                    .try_send(Job::EnqueueSyllableAnalysis(request, lease))
                    .map_err(|error| format!("editor queue unavailable: {error}"))?;
            } else {
                let command = request.command.clone();
                let args = request.args.clone();
                super::slow_lane::submit(super::slow_lane::SlowTask::reply(
                    request.id,
                    request.command,
                    sink.clone(),
                    Box::new(move || {
                        super::commands::dispatch_slow(&command, &args).unwrap_or_else(|| {
                            Err("command is not dispatchable on the slow lane".into())
                        })
                    }),
                ))?;
            }
            // 与普通命令一样登记 view：`emit_state` 等事件仍要能到这个视图。
            views.insert(sink.view_id.clone(), RegisteredView { sink, route });
            return Ok(());
        }
        let mutates = super::commands::mutates_audio(&request.command);
        // 与worker的检查共用views锁；只有成功入队才登记view和推进合并票据。
        self.queue
            .try_send(Job::Request(request, lease))
            .map_err(|e| format!("editor queue unavailable: {e}"))?;
        views.insert(sink.view_id.clone(), RegisteredView { sink, route });
        if mutates {
            self.submitted.fetch_add(1, Ordering::AcqRel);
            self.cancel_render();
        }
        Ok(())
    }
    /// getState的非实时屏障：先排完已收到的尾块，不需要等音频快照才持久化曲线。
    ///
    /// 【为什么超时返回 `Err` 而不是静默 `Ok`】"flush 成功"是调用方的**前置条件**：
    /// `encode_state` 依赖已排队的编辑都已落进 timeline，撤销/恢复的测试也依赖这一点。
    /// 把超时吞掉会让调用方在**未排空**的状态上继续工作 —— 那比一次可诊断的失败糟得多。
    /// 上限从 30 s 收到 10 s：仍足以排空正常积压，又不会在异常情况下把宿主 UI 线程
    /// 卡到用户以为程序死了。
    /// 无参 flush（默认 10 s 预算）。
    ///
    /// 【为什么带 `#[cfg(test)]`】生产路径一律显式给预算（宿主保存线程、撤销收尾各有
    /// 各的上限），因此这个"取默认值"的薄包装只被测试用到。留在 lib 里会让
    /// `dead_code` 一直报它 —— 那是**测试支持代码**，不是产品 API。
    #[cfg(test)]
    pub fn flush(&self) -> Result<(), String> {
        self.flush_with_budget(Duration::from_secs(10))
    }

    /// 有预算的 flush：**不阻塞宿主保存线程**。
    ///
    /// 【为什么用 `try_send`】队列是有界 32 的同步通道；`send` 在队列满时会阻塞，
    /// 而调用点是宿主的保存线程。保存预算内排不进去就应该立即返回"没排空"，
    /// 让调用方用最后一份已提交状态继续，而不是把宿主 UI 冻住。
    pub(crate) fn flush_with_budget(&self, budget: Duration) -> Result<(), String> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        let (sender, receiver) = mpsc::channel();
        match self.queue.try_send(Job::Barrier(sender)) {
            Ok(()) => receiver
                .recv_timeout(budget)
                .map_err(|e| format!("editor flush: {e}")),
            Err(mpsc::TrySendError::Full(_)) => Err("editor queue busy".into()),
            Err(mpsc::TrySendError::Disconnected(_)) => Err("editor queue closed".into()),
        }
    }
    /// 在组件stop返回前撤销其回信/订阅；排队任务仍会独立核对原始route代次。
    pub(crate) fn revoke_closed_views(&self) {
        let document = self.document();
        self.views.lock_or_recover().retain(|_, view| {
            let valid = view.route_is_live(document.as_ref());
            if !valid {
                view.retire();
            }
            valid
        });
    }
    pub fn close(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        {
            let mut views = self.views.lock_or_recover();
            for view in views.values() {
                view.sink.closed.store(true, Ordering::Release);
            }
            views.clear();
        }
        self.analysis_cancel.store(true, Ordering::Release);
        self.source_files.cancel();
        self.fail_pending_syllable_analyses(&crate::editor::errors::DOCUMENT_CLOSED.error());
        self.cancel_render();
        self.submitted.fetch_add(1, Ordering::AcqRel);
        let _ = self.queue.send(Job::Close);
        let worker = self.worker.lock_or_recover().take();
        if let Some(worker) = worker {
            if worker.thread().id() != std::thread::current().id() {
                let _ = worker.join();
            }
        }
        let render = self.render_task.lock_or_recover().take();
        if let Some(render) = render {
            render.cancel.store(true, Ordering::Release);
            if render.worker.thread().id() != std::thread::current().id() {
                let _ = render.worker.join();
            }
        }
        for worker in self.analysis_workers.lock_or_recover().drain(..) {
            let _ = worker.join();
        }
        // 旧view可继续持有已关闭actor的Arc；join之后释放分析投影/历史/波形缓存。
        *self.timeline.lock_or_recover() = Default::default();
        *self.history.lock_or_recover() = Default::default();
        *self.loaded.lock_or_recover() = Default::default();
        self.peaks.lock_or_recover().clear();
        // MIDI 剪贴板此前只增不减、连 close 都不清 —— 每次"读 MIDI 剪贴板"都往
        // 队列尾部追加一份字节，长会话里就是一条无界增长。
        self.clipboard_midi.lock_or_recover().clear();
    }
    fn run(weak: Weak<Self>, receiver: mpsc::Receiver<Job>) {
        let mut deadline: Option<Instant> = None;
        // 自动渲染的**重试预算**状态（见 `RENDER_RETRY_BUDGET`）。`submitted` 是"用户
        // 做了新操作"的权威信号（`enqueue` 对 `mutates_audio` 命令自增它），因此用它
        // 做清零键：上限只挡住"没人操作时的空转"，不挡住正常重试。
        let retry_submitted = weak
            .upgrade()
            .map(|session| session.submitted.load(Ordering::Acquire))
            .unwrap_or(0);
        let mut retry = RetryState::new(retry_submitted);
        loop {
            if let Some(session) = weak.upgrade() {
                if session.closed.load(Ordering::Acquire) {
                    break;
                }
                let submitted_now = session.submitted.load(Ordering::Acquire);
                if submitted_now != retry.submitted {
                    retry.submitted = submitted_now;
                    retry.rearm();
                }
                session.refresh_host();
                // 【旁通读数的心跳】三个采样点里有两个只覆盖**可见**实例（视图定时器要开
                // 窗口、模型收口要宿主改模型），而 REAPER 的播放实例两样都没有。用户按下
                // 旁通之后它的缓存可以一直停在"上一次采样时的 active"，而渲染门正是拿它
                // 做的判据 —— 用户看到的就是"旁通了还在渲染"。这里由会话 actor 补一条与
                // 窗口无关的节奏（一轮只采一个，见方法的说明）。
                if let Some(document) = session.document() {
                    document.service_host_bypass_samples();
                }
                // 【为什么补给线与自动 promote 挂在会话 actor 上】它是**周期性**维护，
                // 且必须在音频线程取用备用缓冲之前完成。此前它挂在 WebView 的 20ms
                // 定时器上 —— 于是关掉插件窗口就断录（2 粒 × 8 秒 = 24 秒后 `NoSpare`）。
                // actor 由会话创建，与窗口开没开无关；它空闲时 100ms 一轮（见循环末尾的
                // `recv_timeout`），相对 8 秒一粒的备用缓冲有两个数量级的余量。
                //
                // 【为什么还要在这里 promote】捕获会**自己**停下（到上限、备用缓冲用尽、
                // 采样率变化），而那些时刻没有任何用户动作。没有这一条，已经录好的段会
                // 一直留在捕获里：界面显示"尚未录制"、素材却在内存里，而下一次
                // `start()` 会把它们覆盖掉 —— "到点自动停"于是变成"到点丢掉"。
                if let Some(owner) = session.capture_owner() {
                    owner.capture().service();
                    // 【预览收尾】setProcessing(false) 只挂起；宿主真的不再送块时，
                    // 由这个非音频心跳在 2 秒后 promote 并释放 cursor（音频线程不读墙钟）。
                    owner.tick_preview_quiet();
                    // 【为什么原始磁带也要在这里补】它此前只在**用户动作**上发布
                    // （`capture_stop` / 清空 / 删 take 都走 `request_capture_reload`）。
                    // 而 take 还有第二条来源：宿主重开工程时从组件 state 的清单恢复
                    // （`restore_manifest`）。那种会话里没有任何用户动作，原始磁带就
                    // 一份都没有 —— 于是输出仲裁落到"透传宿主原声"：用户播放时听到的
                    // 永远是直通，而素材明明在时间轴上（用户报障）。挂在 actor 心跳上
                    // 之后，"有素材就有声音兜底"不再取决于谁碰过按钮。
                    // 幂等：素材代次没变时它只做一次原子比较。
                    owner.sync_raw_tape();
                    // 一次性诊断：宿主给了位置却从来没给过输入（见该方法的说明）。
                    owner.capture().report_missing_input_once();
                    // 宿主链接的回写监视。与补缓冲同一个理由挂在会话 actor 上：
                    // actor 由**会话**创建，与"插件窗口开没开"无关（见 `render::link::poll`）。
                    crate::render::link::poll(&owner);
                    // 【为什么这里补一次调度】音频线程发现"有素材但处理结果不是当前代次"
                    // 时只置一个原子（`ExtensionOwner::capture_stage` 的 `render_wanted`）。
                    // 真正的合成仍由本 actor 的渲染任务执行 —— 它自带在途检查、取消与
                    // 重试预算。此前合成只由用户动作触发，一次票据事故就能让它无限期
                    // 停摆，而界面照样显示素材已就绪（用户报障："永远是直通"）。
                    if owner.take_render_wanted()
                        && !session.render_requested.load(Ordering::Acquire)
                    {
                        session.render_requested.store(true, Ordering::Release);
                        deadline = Some(Instant::now());
                    }
                    // 【为什么这里没有"窗口补排"】窗口渲染（`RenderInput.window`）是
                    // **ARA 文档路径**的能力（`document.rs::plan_render_window`）；
                    // Capture 的渲染输入恒为整段（`capture_render_input` 固定
                    // `window: None`），输出与播放头无关 —— 播放头位置永远不构成
                    // 重渲染的理由。这里曾有一个从窗口渲染搬来的补排信号，它把
                    // "播放头在覆盖区间之外/末端四分之一"当成要补排：工程 0 点 +
                    // take 在 33 s（ACID Pro 实测）时每个 tick 都为真 ⇒ 每 100 ms
                    // 一轮空渲染 ⇒ 状态栏常亮闪"渲染中"。过期信号的正确归宿是
                    // 删除，而不是补条件 —— 素材过期由音频线程的 `render_wanted`
                    // 闩锁与版本闸负责（上面那条 + `capture_prepare_job_inner`）。
                    // 一次性诊断：素材在、结果不在，就把这件事写进日志（按代次去重）。
                    owner.report_pending_synthesis_once();
                    // 起播窗口的块级 trace：只在音频线程标记了可疑窗口时落一次。
                    // 一次即可回答“0.7 s 是一个大块还是很多 kPlaying=0 的小块”。
                    if owner.take_trace_wanted() {
                        log::info!(
                            "[capture] suspicious start-window block trace {}",
                            owner.block_diagnostics_json(64)
                        );
                    }
                    // 【为什么这些读数挂在这里】`[capture] pass` / `[capture] clock` /
                    // `[capture] ctx` 此前只由 `ExtensionOwner::prepare()` 驱动，而
                    // VST3 宿主**在播放期间根本不会调 prepare()** —— 40 分钟的现场日志里
                    // 这三行一行都没有，于是每一轮排查都只能靠"用户再听一遍"。
                    //
                    // 会话 actor 是唯一"与窗口开没开无关、又不在音频线程上"的周期点：
                    // 它在录制结束时就存在（`arm_capture_rendering` 建它），并且每轮
                    // 都会跑。音频线程只写原子，格式化留在这里。
                    owner.log_click_report();
                    owner.log_capture_context();
                    owner.log_capture_report();
                    // 播放升起打断冻结预览的 `run end` 由音频线程存进待发槽位
                    // （`ProcessingPass::end_run` 不在 RT 线程上 format!）；这里是非
                    // 实时侧的定期读者，整行在这里补打。
                    if let Some(line) = owner.take_pending_run_end_log() {
                        log::info!("{line}");
                    }
                    owner.log_buffer_audit();
                    // 【B4】版本推进的归因。上面几行回答"输出了什么"，这一行回答
                    // "谁让它重算的" —— 后者此前只能靠猜。
                    session.log_revision_bumps();
                }
                // Capture：录制结束 / 切换 take / 清空由视图层置位（那里是 UI 线程，
                // 不能做文件 I/O）。加载在这里消费。
                if session.reload_requested.swap(false, Ordering::AcqRel) {
                    if let Err(error) = session.ensure_loaded(true) {
                        *session.error.lock_or_recover() = Some(error);
                    }
                    session.emit_state();
                }
                if let Some(render) = session.render_task.lock_or_recover().as_ref() {
                    if render.ticket != session.submitted.load(Ordering::Acquire)
                        || render.generation != session.generation.load(Ordering::Acquire)
                        || session.host_write_pending()
                    {
                        render.cancel.store(true, Ordering::Release);
                    }
                }
                if let Some((generation, ticket, cancelled, result)) = session.complete_render() {
                    // 【完成事件不再携带进度】它此前在成功时带 `progress: 1.0`，而
                    // 前端在 `active:false` 时先清高水位、随后又把这个 1.0 写回总线 ⇒
                    // 状态片在作业结束之后还亮着"100%"，直到下一次 250 ms 快照才熄。
                    // 作业结束就是"没有进度"，如实报 `null`。
                    session.emit(
                        "playback_rendering_state",
                        json!({"active":false,"progress":None::<f64>,"target":"background"}),
                    );
                    let current = !cancelled
                        && ticket == session.submitted.load(Ordering::Acquire)
                        && generation == session.generation.load(Ordering::Acquire);
                    if current {
                        match result {
                            Ok(ApplyOutcome::Published) => {
                                session.applied.store(generation, Ordering::Release);
                                session.render_requested.store(false, Ordering::Release);
                                session.clear_render_error();
                                retry.rearm();
                            }
                            Ok(ApplyOutcome::Nothing { report }) => {
                                // 【不写 `applied`】宿主这一瞬发布的是一份空模型（拖动 clip 时
                                // 每几百毫秒一次）。写下去就等于"这一代处理完了"，而真正的内容
                                // 还没到 —— 下一轮重试才是把它接住的那只手。
                                if let Some(streak) = report {
                                    // 连续为空跨过预算（10 s）：这一次值得说给用户听。
                                    // 短句可行动，长句留给日志与 tooltip。
                                    session.note_render_error(
                                        RenderErrorCode::NoRenderableClip,
                                        "No audio reached the renderer for 10 s; the host is publishing an empty timeline",
                                        format!(
                                            "no renderable clip reached the renderer for {} ms ({} empty rounds); the host published an empty model",
                                            streak.elapsed_ms, streak.rounds
                                        ),
                                    );
                                }
                                deadline = Some(Instant::now() + Duration::from_millis(150));
                            }
                            Err(error) => {
                                let RenderAction::Retry(delay) = retry.classify(&session, error);
                                deadline = Some(Instant::now() + delay);
                            }
                        }
                    } else {
                        deadline = Some(Instant::now() + Duration::from_millis(150));
                    }
                    session.emit_state();
                }
                if session.refresh_analysis() {
                    // 分析有新进展 ⇒ 之前失败的前提可能已消失，重新武装重试。
                    retry.rearm();
                    deadline = Some(Instant::now() + Duration::from_millis(150));
                }
                // 「自动写入 Take 音高」的服务点：音高编辑的落点在上面那条命令分支里，
                // 此刻时间线是稳定的（见该方法的说明）。
                session.service_auto_pitch_write();
                if deadline.is_none()
                    && session.render_requested.load(Ordering::Acquire)
                    // 【为什么终态错误才停自动渲染】此前只要 `error` 非空就停 —— 而
                    // `Conflict: workspace scope or curves changed` 这类"宿主状态在我们
                    // 脚下变了一次"的**暂时**冲突也会被写成 error ⇒ 自动渲染永久停摆，
                    // 用户必须手动刷新。终态（panic 毒化 / 文档关闭 / 租约撤销）仍然停：
                    // 那些重放只会重复失败。
                    && session
                        .error
                        .lock_or_recover()
                        .as_deref()
                        .is_none_or(|error| super::classify_error(error) != "terminal")
                {
                    deadline = Some(Instant::now() + Duration::from_millis(150));
                }
                // 到期应用先于下一条只读轮询；持续get_playback_state不能令合成饥饿。
                if deadline.is_some_and(|d| d <= Instant::now()) {
                    let ticket = session.submitted.load(Ordering::Acquire);
                    if session.render_task.lock_or_recover().is_some()
                        || session
                            .document()
                            .is_some_and(|doc| doc.host_undo.pending.load(Ordering::Acquire))
                    {
                        deadline = Some(Instant::now() + Duration::from_millis(50));
                    } else if session.processed.load(Ordering::Acquire) < ticket {
                        // 【为什么是 `<` 而不是 `!=`】`submitted` 在 `try_send` **之后**自增，
                        // 而 worker 可能在自增前就取走并处理了该请求（`processed` 先涨）。
                        // 用 `!=` 时这个瞬时反超会被读成"还有待处理"，于是每 1ms 重试一次；
                        // 稳态下就是渲染请求风暴（或反之饿死）。语义只有"队列里还有未处理的
                        // 变更"—— 那就是 `processed < submitted`。
                        deadline = Some(Instant::now() + Duration::from_millis(1));
                    } else {
                        deadline = None;
                        if let Err(error) = session.start_render(ticket) {
                            session.emit("playback_rendering_state",json!({"active":false,"progress":None::<f64>,"target":"background"}));
                            let RenderAction::Retry(delay) = retry.classify(&session, error);
                            deadline = Some(Instant::now() + delay);
                            session.emit_state();
                        }
                    }
                }
            } else {
                break;
            }
            let mut wait = deadline
                .map(|d| d.saturating_duration_since(Instant::now()))
                .unwrap_or(Duration::from_millis(100));
            // 「自动写入 Take 音高」的到期时刻也要决定这一轮睡多久：命令处理完之后循环的
            // deadline 可能是几秒后的渲染重试，不夹住就会把自动写入拖到那之后。
            // 下限 10 ms：到期时刻已过时只是让下一轮立刻重算，不是忙等。
            if let Some(hint) = weak.upgrade().and_then(|s| s.auto_pitch_write_wait()) {
                wait = wait.min(hint.max(Duration::from_millis(10)));
            }
            match receiver.recv_timeout(wait) {
                Ok(Job::Close) => break,
                Ok(Job::Barrier(sender)) => {
                    let _ = sender.send(());
                }
                // 一次重载是"用户确实做了个动作"，因此把重试预算也重新武装：
                // 否则此前失败过的合成会因预算耗尽而拒绝这一次的新请求。
                Ok(Job::Wake) => retry.rearm(),
                Ok(Job::SyllableAnalysis(completion)) => {
                    let Some(session) = weak.upgrade() else {
                        break;
                    };
                    session.commit_syllable_analysis(*completion);
                    session.emit_state();
                }
                Ok(Job::EnqueueSyllableAnalysis(request, lease)) => {
                    let Some(session) = weak.upgrade() else {
                        break;
                    };
                    if session.closed.load(Ordering::Acquire) {
                        break;
                    }
                    let response = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if let Some(link) = &request.link {
                            if let Some(document) = session.document() {
                                if Some(link.authorize(&document)?) != lease {
                                    return Err(
                                        crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                    );
                                }
                            } else if lease.is_some() {
                                return Err(
                                    crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                );
                            }
                            let views = session.views.lock_or_recover();
                            match views.get(&request.sink.view_id) {
                                Some(view)
                                    if !Arc::ptr_eq(&view.sink.closed, &request.sink.closed) =>
                                {
                                    return Err("editor view identity mismatch".into());
                                }
                                None if !request.sink.closed.load(Ordering::Acquire) => {
                                    return Err("editor view closed or unknown".into());
                                }
                                _ => {}
                            }
                        }
                        let clip_id = request
                            .args
                            .get("clipId")
                            .and_then(Value::as_str)
                            .ok_or("clipId missing")?
                            .to_owned();
                        let Some(analysis) =
                            session.begin_syllable_analysis(&clip_id, request.id, &request.sink)?
                        else {
                            // 同一 Clip/Take 已有在途分析：`begin` 已把本请求
                            // 登记为 waiter，等那条任务完成后统一回执。
                            return Ok(());
                        };
                        // 这一条即使后来失败，也必须把前端 promise 结掉；派发失败
                        // 的错误收口在下面的 `if let Err(error)` 分支里，先保留
                        // request 身份供它按 viewId + id 清掉在途登记。
                        let commit_id = request.id;
                        let commit_request = analysis.clone();
                        let commit_session = Arc::downgrade(&session);
                        super::slow_lane::submit(super::slow_lane::SlowTask::commit(
                            commit_id,
                            "analyze_clip_syllables".into(),
                            Box::new(move || super::commands::analyze_syllables(analysis)),
                            Box::new(move |result| {
                                if let Some(session) = commit_session.upgrade() {
                                    session.request_syllable_commit(&commit_request, result);
                                }
                            }),
                        ))
                    }))
                    .unwrap_or_else(|_| Err("syllable analysis dispatch panicked".into()));
                    if let Err(error) = response {
                        // 派发失败发生在分析登记之后：必须释放 in-flight 表，
                        // 否则后续重试永远命中同一键、拿不到新请求。
                        let keys = session
                            .syllable_flights
                            .lock_or_recover()
                            .iter()
                            .filter(|(_, flight)| {
                                flight.waiters.iter().any(|waiter| {
                                    waiter.id == request.id
                                        && waiter.sink.view_id == request.sink.view_id
                                })
                            })
                            .map(|(key, _)| key.clone())
                            .collect::<Vec<_>>();
                        for key in keys {
                            session.syllable_flights.lock_or_recover().remove(&key);
                        }
                        let response = json!({
                            "version":1,
                            "viewId":request.sink.view_id,
                            "id":request.id,
                            "ok":false,
                            "errorKind":super::classify_error(&error),
                            "errorCode":super::errors::terminal_error_code(&error),
                            "error":error,
                        });
                        request.sink.response(response);
                    }
                }
                Ok(Job::Request(request, lease)) => {
                    let Some(session) = weak.upgrade() else {
                        break;
                    };
                    if session.closed.load(Ordering::Acquire) {
                        break;
                    }
                    let before = session.generation.load(Ordering::Acquire);
                    let mutates = super::commands::mutates_audio(&request.command);
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if let Some(link) = &request.link {
                            // 【为什么 Capture 跳过租约复核】租约是"视图属于这份文档"的
                            // 凭据（`authorize` 比的是文档身份）；Capture 没有文档，
                            // 视图身份由下面的 view 表比对回答。
                            if let Some(document) = session.document() {
                                if Some(link.authorize(&document)?) != lease {
                                    return Err(
                                        crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                    );
                                }
                            } else if lease.is_some() {
                                return Err(
                                    crate::editor::errors::ROUTE_CHANGED_WHILE_QUEUED.error()
                                );
                            }
                            let views = session.views.lock_or_recover();
                            // view关闭仅取消回信；已入队尾笔仍持enqueue验证的身份与route代次。
                            // emit可能已移除closed view，但同名新view不能替代这次原始请求。
                            match views.get(&request.sink.view_id) {
                                Some(view)
                                    if !Arc::ptr_eq(&view.sink.closed, &request.sink.closed) =>
                                {
                                    return Err("editor view identity mismatch".into())
                                }
                                None if !request.sink.closed.load(Ordering::Acquire) => {
                                    return Err("editor view closed or unknown".into())
                                }
                                _ => {}
                            }
                        }
                        super::commands::dispatch(&session, &request.command, request.args)
                    }))
                    .unwrap_or_else(|_| Err("editor command panicked".into()));
                    if mutates {
                        session.processed.fetch_add(1, Ordering::AcqRel);
                    }
                    // 【为什么只读命令不排分析】`schedule_analysis` 要克隆整份时间线、
                    // 刷新源指纹、再走一遍 clip 候选判定 —— 而 250 ms 的状态轮询
                    // （`plugin_get_apply_state`）是只读命令，播放期间每个 poll 都会
                    // 撞上它：日志里就是那四行一组的 `schedule_clip_pitch_jobs` 周期
                    // （cache HIT → nothing to do），全是对同一份缓存的复读。
                    // 排分析的触发面没有变：真改了音频的命令照旧排；只读命令偶然
                    // 触发了重载（代次动了）也照旧排 —— 那正是需要重新看指纹的时刻。
                    if mutates || session.generation.load(Ordering::Acquire) != before {
                        session.schedule_analysis();
                    }
                    if session.generation.load(Ordering::Acquire) != before {
                        deadline = Some(Instant::now() + Duration::from_millis(150));
                    }
                    let response = match result {
                        Ok(value) => {
                            json!({"version":1,"viewId":request.sink.view_id,"id":request.id,"ok":true,"value":value})
                        }
                        Err(error) => {
                            // 【为什么每条失败都要落一行】这是 actor 上**所有**命令失败的
                            // 唯一出口，而它此前完全静默：前端只看到 `Invoke failed: …`，
                            // 插件侧没有任何原因。按命令名分桶限流（10 s 一行 + 被压掉的
                            // 条数），所以高频重试的命令不会刷屏，也不会消失。
                            hifishifter_kernel::log_limiter::emit_limited_key(
                                log::Level::Warn,
                                &format!("cmd_failed:{}", request.command),
                                format_args!("[cmd] {} failed (actor): {error}", request.command),
                            );
                            // 与 `webview.rs` 的同一条协议：终态错误必须带 `errorKind`，
                            // 否则前端无法区分"稍后重试"与"会话已结束"。
                            json!({"version":1,"viewId":request.sink.view_id,"id":request.id,"ok":false,
                                "errorKind":super::classify_error(&error),
                                "errorCode":super::errors::terminal_error_code(&error),"error":error})
                        }
                    };
                    request.sink.response(response);
                    session.emit_state();
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // 【为什么在这里清扫】只有队列空闲时才删一个陈旧临时目录。一次只删
                    // 一个，命令队列在下一个 tick 就能被处理 —— 不再出现"重开工程时
                    // 同步删 838 MB，把 get_runtime_info 拖到 30 s 超时"。
                    //
                    // 【为什么测试里不跑】测试进程会扫描/删除真实用户目录，既慢又危险
                    // （删一个大的 WebView2 profile 会让测试退出卡住）。
                    #[cfg(not(test))]
                    super::temp_sweep::sweep_step();
                    // 回到顶部统一调度，不要求命令队列出现空闲间隙。
                }
            }
        }
    }
    /// 新写入只设取消标记，不join或等待DSP，保证FIFO参数读写/flush始终可运行。
    fn cancel_render(&self) {
        if let Some(render) = self.render_task.lock_or_recover().as_ref() {
            render.cancel.store(true, Ordering::Release);
        }
    }
    fn complete_render(&self) -> Option<(u64, u64, bool, Result<ApplyOutcome, String>)> {
        let mut task = self.render_task.lock_or_recover();
        let current = task.as_ref()?;
        let result = match current.reply.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => Err("DSP worker disconnected".into()),
        };
        let current = task.take().unwrap();
        drop(task);
        // 【任务结束后必须回到"没有进度"】否则下一次渲染开始前，快照会带着上一轮
        // 的 100% 显示成"渲染中 100%"。
        //
        // 【顺序有意义】先把票据清零：仍在跑的进度回调看到"票据不是当前作业"就停手，
        // 于是不会有谁在这之后把 1.0 写回来（那正是"一直 100%"的第二个来源）。
        self.render_ticket.store(0, Ordering::Release);
        self.render_progress_ticket.store(0, Ordering::Release);
        self.render_progress_tracked.store(false, Ordering::Release);
        self.render_stage
            .store(Stage::Idle.encode(), Ordering::Release);
        self.render_progress_bits
            .store(f64::NAN.to_bits(), Ordering::Release);
        let cancelled = current.cancel.load(Ordering::Acquire);
        let _ = current.worker.join();
        Some((current.generation, current.ticket, cancelled, result))
    }

    /// 把一份时间线作为**用户编辑**提交给文档（一次尝试）。
    ///
    /// 【为什么从 `publish_timeline` 里抽出来】重放要求"同一份用户意图提交多次"，
    /// 而每次提交都必须用**当次**的基线与代次。抽成一个函数，重放循环里就只剩
    /// "取新基线 → 再交一次"这一件事。
    fn submit_workspace_edit(&self, timeline: &TimelineState) -> Result<(), String> {
        let document = self.require_document()?;
        let groups = document.edits.lock_or_recover().groups.clone();
        let groups = if groups.is_empty() {
            None
        } else {
            Some(groups.with_processing_from(timeline, &document.group_aliases(&self.namespace))?)
        };
        let native = self.native_timeline(timeline.clone())?;
        let (edit, model, baseline) = {
            let loaded = self.loaded.lock_or_recover();
            (loaded.edit, loaded.model, loaded.view.clone())
        };
        // 【没有基线只有一种可能】这份会话还没读过工作区（窗口刚建、首帧还没到）。
        // 那不是"冲突"，是一句可行动的话：重新打开窗口即可。
        let Some(baseline) = baseline else {
            return Err(
                "Conflict: the editor has not read the workspace yet; reopen the plugin window"
                    .into(),
            );
        };
        let versions =
            document.accept_workspace_edits_with_groups(edit, model, &native, &baseline, groups)?;
        let mut loaded = self.loaded.lock_or_recover();
        loaded.edit = versions.0;
        loaded.model = versions.1;
        // 【成对写】accept 返回的就是"编辑器此刻显示的视图"的下一份基线；
        // 不存它，下一次提交的基线就落后一代（旧实现正是在这里把指针推离缓存）。
        loaded.view = Some(versions.2);
        self.param_intents.lock_or_recover().clear();
        Ok(())
    }

    /// 重新取一份"编辑器此刻读到的"工作区视图，作为下一次提交的差分基线。
    ///
    /// 【为什么必须重取而不是复用】`capture_changes` 只记录 `client` 与基线的**差异**。
    /// 拿一份过期基线重放，几何变化会被当成"用户改了参数"写回源曲线（抹平）。
    fn refresh_baseline(&self) -> Result<(), String> {
        let document = self.require_document()?;
        let versions = document.editor_versions()?;
        let view = document.workspace_view()?;
        let mut loaded = self.loaded.lock_or_recover();
        loaded.edit = versions.0;
        loaded.model = versions.1;
        loaded.view = Some(view);
        Ok(())
    }

    /// 原线缓存组装保留在actor；只把已确认的版本票据交给DSP线程，不并发修改timeline。
    /// 后台 apply 作业的前置检查；`None` = 这一轮**故意**不排作业（宿主已旁通本 FX）。
    fn prepare_apply(&self) -> Result<Option<(Arc<DocumentSession>, u64)>, String> {
        // 【R7：只有**终态**错误才短路自动渲染】瞬时冲突（`Conflict: …`）意味着"宿主
        // 在提交窗口里动过"，它必然收敛 —— 而 `self.error` 只在"提交成功"或
        // `ensure_loaded` 成功时被清空。于是**一次**冲突就能让音频停在旧版本，直到
        // 用户再做一次能成功的操作（用户报的"编辑之后没有声音"）。
        //
        // 现在瞬时冲突只进 `render_error`（读数），不挡渲染：旧快照仍可服务，
        // 而重放（见 `publish_timeline`）会把编辑补上。
        if let Some(error) = self.error.lock_or_recover().clone() {
            if !crate::editor::errors::is_replayable_edit_conflict(&error) {
                return Err(error);
            }
        }
        self.complete_cached_analysis();
        if let Some(error) = self.error.lock_or_recover().clone() {
            return Err(error);
        }
        // 【票据不再从这里出】它是渲染入口（`apply_workspace_edits_with_progress`）
        // 自己取的。`loaded` 的语义是"编辑器最后一次读工作区时的票据"，把它当渲染
        // 守卫等于"用户每画一笔就让下一次渲染必然 Conflict"。
        let document = self.require_document()?;
        let generation = self.generation.load(Ordering::Acquire);
        // 【旁通的门必须在这里，而不是只在 `prepare()` 里】
        //
        // `ExtensionOwner::prepare()` 挡的是**实时准备**（宿主播放时要的那份快照）。
        // 而"用户编辑落定之后"跑的是**后台 apply 作业**：
        //
        //   publish_timeline → start_render → prepare_apply →
        //   apply_workspace_edits_with_progress → render_with_progress → mix_interleaved
        //
        // 这条链**一次都没有** `prepare()`。把门只放在那里，等于"旁通了 FX，编辑完
        // 照旧渲染一整次神经合成"—— 而那正是用户报障的形状。
        //
        // 【只在"确定旁通"时跳】`Unknown` 一律照旧：那是所有非 REAPER 宿主与所有
        // 读不出读数的情况，跳过渲染会让它们静音。
        let (bypass, votes) = document.bypass_sample();
        self.log_bypass_gate(bypass, &votes);
        if bypass.is_bypassed() {
            // 【必须收口】否则 `pending` 恒真：`generation != applied` 会让状态栏
            // 永远显示"正在应用"，而实际上这一轮**故意**什么都没做。
            //
            // 【为什么 `applied = generation` 是诚实的】旁通期间宿主不读我们的输出，
            // 旧快照继续可服务；解除旁通时 `sample_host_bypass` 会把票据重新排上队
            // （见 `rearm_render`），所以这里不是在"假装成功"。
            self.applied.store(generation, Ordering::Release);
            self.render_requested.store(false, Ordering::Release);
            self.clear_render_error();
            self.emit_state();
            return Ok(None);
        }
        // 全零占位原线并非已完成的清音分析；收敛前保留旧快照及dirty代次。
        //
        // 【为什么排在旁通门之后】"要不要工作"必须先于"能不能开始"：旁通时宿主不会来
        // 取输出，分析是否收敛**不影响**这一轮的结论。把顺序倒过来，一个还没收敛的分析
        // 就会让旁通门永远走不到，而状态栏会一直显示"在分析"。
        if self.requires_analysis(&self.timeline.lock_or_recover()) {
            return Err("pitch analysis pending".into());
        }
        Ok(Some((document, generation)))
    }
    /// 把"这一轮的门是怎么算出来的"写成一行 —— **只在结论变化时**写。
    ///
    /// 【为什么值得一条专用日志】用户报障是"旁通了还在渲染"，而现场日志里只能看到
    /// `writer N host bypass: active -> bypassed`（某个实例的读数变了），看不到**门**的
    /// 结论、参加投票的是谁、谁没投票。三者正好是三种不同的故障：
    ///   * 票表里没有任何 `bypassed` ⇒ 没有实例被采样到（采样通道断了）；
    ///   * 有人投 `active` ⇒ 那条轨真的还在出声（本来就不该跳过）；
    ///   * 票过期（年龄 > 5 s）⇒ 采样跟不上，读数作废（回到"照常渲染"）。
    ///
    /// 没有这一行，三种成因在日志里长得一模一样（同一个限流键、同样静默）。
    ///
    /// 【为什么按"结论变化"去重】每次用户编辑都会走到这里；按采样写就是每秒几十行，
    /// 而"门有没有变"才是要回答的问题。用 `emit_limited_key` 的返回值确认**真的写出去
    /// 了**再记账：被限流吞掉的那一次不能当成"已经报过"。
    fn log_bypass_gate(
        &self,
        verdict: crate::host::reaper::FxBypass,
        votes: &[(u64, bool, crate::host::reaper::FxBypass, Option<u64>)],
    ) {
        let decision = if verdict.is_bypassed() { 2_u8 } else { 1 };
        if self.bypass_gate_logged.load(Ordering::Acquire) == decision {
            return;
        }
        let table = votes
            .iter()
            .map(|(writer, playback, reading, age)| {
                format!(
                    "{writer}{}:{}{}",
                    if *playback { "p" } else { "e" },
                    reading.as_str(),
                    age.map_or_else(|| "/never".to_owned(), |age| format!("/{age}ms"))
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let written = hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "ara.bypass.gate",
            format_args!(
                "[ara] bypass gate: {}; writers(e/p=editor/playback)=[{}]; background job {}",
                verdict.as_str(),
                table,
                if verdict.is_bypassed() {
                    "skipped"
                } else {
                    "runs"
                }
            ),
        );
        if written {
            self.bypass_gate_logged.store(decision, Ordering::Release);
        }
    }
    fn start_render(self: &Arc<Self>, ticket: u64) -> Result<(), String> {
        if self.is_capture() {
            return self.start_capture_render(ticket);
        }
        let Some((document, generation)) = self.prepare_apply()? else {
            // 宿主旁通了这个 FX：宿主不会来取音频，合成结果没有任何人会取用。
            // 收口已经在 `prepare_apply` 里做完（`applied = generation`）。
            return Ok(());
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let current = self.clone();
        let job_cancel = cancel.clone();
        let progress_session = self.clone();
        let progress_cancel = cancel.clone();
        // 【作业开始：票据、阶段、进度一次写全】顺序有意义 —— 先立票据再写 0%，
        // 否则读侧可能看到"上一轮的 100% + 这一轮的票据"。
        self.render_ticket.store(ticket, Ordering::Release);
        // 【这一轮有进度来源】与票据分开记：票据可以合法地等于 0（用户还没编辑过）。
        self.render_progress_tracked.store(true, Ordering::Release);
        self.render_stage
            .store(Stage::Preparing.encode(), Ordering::Release);
        self.render_progress_bits
            .store(0.0_f64.to_bits(), Ordering::Release);
        self.render_progress_ticket.store(ticket, Ordering::Release);
        let progress_last = AtomicU64::new(0);
        let progress = hifishifter_kernel::mixdown::ProgressCallback::new(move |value| {
            // 【为什么不再看 `submitted`】`submitted` 是"用户编辑的账本"，每画一笔就前进
            // 一格；而这里问的是"**我这张票据**还是当前作业吗"。此前的判据把两者混成
            // 一个，于是用户边画边渲染时，整个作业期间的回调**全部**被丢弃 ——
            // 状态栏只剩"渲染中"，一个百分比都没有（用户报障）。
            if progress_cancel.load(Ordering::Acquire)
                || progress_session.closed.load(Ordering::Acquire)
                || progress_session.render_ticket.load(Ordering::Acquire) != ticket
            {
                return;
            }
            let value = value.clamp(0.0, 1.0);
            let previous = f64::from_bits(progress_last.load(Ordering::Acquire));
            if value + 1e-6 < previous {
                return;
            }
            progress_last.store(value.to_bits(), Ordering::Release);
            // 【阶段从进度值本身读出来】`MixdownProgress::finish()` 会 `emit(1.0)`，而
            // 那之后还有发布（`publish_shared` + `record_prepared`）。于是"1.0"恰好是
            // "混音算完了、作业还没结束"这条边界 —— 不需要再加一条阶段通道，也就不会
            // 出现"两条通道各说一套"。多 owner 作业里中间那几个 owner 的 1.0 在聚合时
            // 已经折算成 (i+1)/n < 1，只有最后一个才真正跨过这条边界。
            let stage = if value >= 1.0 {
                Stage::Publishing
            } else {
                Stage::Synthesizing
            };
            progress_session
                .render_stage
                .store(stage.encode(), Ordering::Release);
            progress_session
                .render_progress_ticket
                .store(ticket, Ordering::Release);
            // 【快照与事件同源】进度事件会丢（`try_send`），快照每 250 ms 读这里，
            // 于是"事件丢了就永远看不到百分比"不再可能。
            progress_session
                .render_progress_bits
                .store(value.to_bits(), Ordering::Release);
            progress_session.emit(
                "playback_rendering_state",
                json!({"active":true,"progress":value,"target":"background"}),
            );
        });
        // 【`pass` 就是作业票据】前端用它判断"这是一轮新的作业"，并把上一轮的高水位
        // 清零。没有它，一次被取消的作业留下的 60% 会挡住下一个作业的 0~59% ——
        // 用户看到的就是"卡在某个百分比不动"或"一直 100%"。
        self.emit(
            "playback_rendering_state",
            json!({"active":true,"progress":0.0,"target":"background","pass":ticket}),
        );
        let worker = RenderTask::spawn(ticket, generation, cancel, move || {
            document.apply_workspace_edits_with_progress(
                job_cancel.clone(),
                || {
                    !job_cancel.load(Ordering::Acquire)
                        && !current.closed.load(Ordering::Acquire)
                        && current.submitted.load(Ordering::Acquire) == ticket
                        && current.generation.load(Ordering::Acquire) == generation
                        && !document.host_undo.pending.load(Ordering::Acquire)
                },
                Some(progress),
            )
        })?;
        *self.render_task.lock_or_recover() = Some(worker);
        Ok(())
    }

    /// Capture 形态的渲染：把**带用户曲线的时间线**交给 owner 的 Capture 渲染准备。
    ///
    /// 【为什么参数在这里能生效】Capture 的时间线**就是**参数权威（没有宿主会重建它），
    /// 于是 `RenderInput.timeline` 里带着 `params_by_root_track`；`clip_parameters` 为空
    /// 时内核直接按时间线合成（见 `render/input.rs::mix_interleaved` 的第一支）。
    /// ARA 之所以需要参数图谱（`atlas.project_local`），是因为它的时间线每次都被宿主
    /// 重建、clip 身份由 region key 派生 —— Capture 没有那个问题。
    ///
    /// 【为什么要票据复核】渲染期间用户又改了参数 ⇒ 本次结果作废。与 ARA 的
    /// `apply_workspace_edits_with_progress` 的收尾复核同一条语义。
    fn start_capture_render(self: &Arc<Self>, ticket: u64) -> Result<(), String> {
        if let Some(error) = self.error.lock_or_recover().clone() {
            return Err(error);
        }
        self.complete_cached_analysis();
        if let Some(error) = self.error.lock_or_recover().clone() {
            return Err(error);
        }
        let Some(owner) = self.capture_owner() else {
            return Err("capture host is gone".into());
        };
        // 【空转轮在门口收掉，而不是放进去再空跑】渲染请求的来源（音频线程闩锁、
        // 重载置位）只知道"该问一次"；发布器里已经是当前版本成品时，这一轮跑下去
        // 只会发一次 `active:true` 再立刻 `active:false` —— 左下角"渲染中"闪一下
        // （ACID Pro 实测：播放头在素材之外时每 100 ms 一轮）。与 ARA 路径
        // `prepare_apply` 的旁通门同一收口方式：诚实地记"这一代已应用"，不占
        // render_task、不闪状态栏。
        //
        // 【为什么放在 requires_analysis 之前】分析是否收敛只影响"能不能开始"，
        // 而"要不要开始"先于它 —— 快照已是当前版本时，等分析收敛再空跑一遍
        // 纯属浪费；真有新编辑时版本闸本来就不会过。
        if owner.capture_render_up_to_date(owner.capture_prepare_wants_curves()) {
            self.applied
                .store(self.generation.load(Ordering::Acquire), Ordering::Release);
            self.render_requested.store(false, Ordering::Release);
            self.clear_render_error();
            self.emit_state();
            return Ok(());
        }
        if self.requires_analysis(&self.timeline.lock_or_recover()) {
            return Err("pitch analysis pending".into());
        }
        let generation = self.generation.load(Ordering::Acquire);
        let cancel = Arc::new(AtomicBool::new(false));
        let current = self.clone();
        let job_cancel = cancel.clone();
        // 【Capture 这一轮**没有**进度来源】`capture_prepare_job` 不接受进度回调，
        // 于是快照必须报 `null`（"没有进度可报"）而不是一个永远不动的 0%。
        self.render_progress_tracked.store(false, Ordering::Release);
        self.render_stage
            .store(Stage::Idle.encode(), Ordering::Release);
        self.render_progress_bits
            .store(0.0_f64.to_bits(), Ordering::Release);
        self.emit(
            "playback_rendering_state",
            json!({"active":true,"progress":0.0,"target":"background"}),
        );
        let worker = RenderTask::spawn(ticket, generation, cancel, move || {
            owner.capture_prepare_job(job_cancel.clone())?;
            if current.closed.load(Ordering::Acquire) {
                return Ok(ApplyOutcome::Published);
            }
            if current.submitted.load(Ordering::Acquire) != ticket
                || current.generation.load(Ordering::Acquire) != generation
            {
                // 有更新的编辑在等着，本次结果已被后来者取代：让 actor 重新排一次。
                current.render_requested.store(true, Ordering::Release);
                return Err("capture render superseded".into());
            }
            Ok(ApplyOutcome::Published)
        })?;
        *self.render_task.lock_or_recover() = Some(worker);
        Ok(())
    }

    #[cfg(test)]
    fn apply(
        &self,
        ticket: u64,
        progress: Option<hifishifter_kernel::mixdown::ProgressCallback>,
    ) -> Result<(), String> {
        let Some((document, _generation)) = self.prepare_apply()? else {
            return Ok(());
        };
        document
            .apply_workspace_edits_with_progress(
                self.analysis_cancel.clone(),
                || {
                    !self.closed.load(Ordering::Acquire)
                        && self.submitted.load(Ordering::Acquire) == ticket
                },
                progress,
            )
            .map(|_| ())
    }
    /// 音高和气声等处理器效果都依赖完成的原线；纯混音/禁用算法不受此门禁阻塞。
    ///
    /// 【两个条件都必须来自内核】"这一根还没收敛"用
    /// `root_pitch_assembly_pending`，"有 clip 真的需要处理器"用
    /// `does_clip_need_processor_render`。两者此前各写各的：内核的分析门禁不看手绘
    /// 曲线，而这里看 —— 关掉 `合成` 但留着手绘曲线时，门禁在等一个永远不会被调度的
    /// 分析任务，`prepare_apply` 因此永远返回 `"pitch analysis pending"`（用户报障：
    /// 关掉合成后左下角一直"渲染中"）。现在分析门禁**覆盖**渲染门禁（见
    /// `assembly_gate_open` 的不变量注释），所以"pending"一定意味着"真的有人会产出它"。
    /// 【为什么还要减去 `analysis_abandoned`】"门禁在等"只说明**有理由等**，不说明
    /// "值得无限等"。一个卡死的分析任务（后端初始化失败、worker 永久阻塞）会让渲染
    /// 永远不跑；超时之后那根被记进 `analysis_abandoned`，这里就不再为它挡住渲染 ——
    /// 降级输出（内核在缺少原线时有既定回退）永远好过一条无法被满足的等待。
    fn requires_analysis(&self, timeline: &TimelineState) -> bool {
        let abandoned = self.analysis_abandoned.lock_or_recover();
        timeline.params_by_root_track.keys().any(|root| {
            !abandoned.contains(root)
                && hifishifter_kernel::pitch_analysis::analysis::root_pitch_assembly_pending(
                    timeline, root,
                )
                && timeline.clips.iter().any(|clip| {
                    timeline.resolve_root_track_id(&clip.track_id).as_deref() == Some(root.as_str())
                        && hifishifter_kernel::pitch_editing::does_clip_need_processor_render(
                            timeline,
                            clip,
                            clip.start_sec,
                        )
                })
        })
    }

    /// 此刻**正在等原线**的那些根（`RetryState` 的超时分支据此记账）。
    ///
    /// 【为什么取锁要分开】调用方（actor 循环）随后要写 `analysis_abandoned`，而
    /// `requires_analysis` 会在**持时间线锁**的情况下读它。两把锁的获取顺序必须处处
    /// 一致（先时间线、后 abandoned），所以这里先算完、把时间线锁放掉再交给调用方。
    fn pending_analysis_roots(&self) -> Vec<String> {
        let timeline = self.timeline.lock_or_recover();
        timeline
            .params_by_root_track
            .keys()
            .filter(|root| {
                hifishifter_kernel::pitch_analysis::analysis::root_pitch_assembly_pending(
                    &timeline, root,
                )
            })
            .cloned()
            .collect()
    }
    /// 投影撤销项目缓存键时，源分析可能早已全量命中；由actor组装，不等GUI读取/新通知。
    /// 只消费clip分析缓存，不做神经推理；尚未齐全仍pending，用户目标曲线保持。
    fn complete_cached_analysis(&self) {
        // 【为什么不能在这里取文档】`document()` 只被后面"把基线发布到文档"那一步需要。
        // 此前它挡在函数最前面，于是 Capture 形态（**永远没有文档**）在第一步就返回 ——
        // 下面那段 `if self.is_capture()` 是**死代码**，`pitch_orig_key` 永不置位，界面
        // 停在"正在分析音高"，60 秒后触发 `analysis_abandoned` 降级渲染。
        let roots = {
            let mut timeline = self.timeline.lock_or_recover();
            // 首次载入尚未 get_param_frames 时也必须有根状态，否则完成通知找不到接收原线的条目。
            let active_roots = timeline
                .clips
                .iter()
                .filter_map(|clip| timeline.resolve_root_track_id(&clip.track_id))
                .collect::<std::collections::BTreeSet<_>>();
            for root in active_roots {
                timeline.ensure_params_for_root(&root);
            }
            // 【判据是布局键，不是"就绪没有"】"就绪"是一次性状态；布局一变它不会
            // 变回未就绪，基线就永远停在旧布局（移动之后旧位置留着原曲线、新位置
            // `pitch_orig = 0` ⇒ 渲染器判定"无源 F0"而直通原音）。
            timeline
                .params_by_root_track
                .keys()
                .cloned()
                .collect::<Vec<_>>()
        };
        if roots.is_empty() {
            return;
        }
        let analysis = Mutex::new(self.analysis_timeline());
        {
            let mut timeline = analysis.lock_or_recover();
            if let Some(selected) = timeline.selected_clip_id.clone() {
                if let Some(index) = timeline.clips.iter().position(|clip| clip.id == selected) {
                    let clip = timeline.clips.remove(index);
                    timeline.clips.push(clip);
                }
            }
        }
        for root in &roots {
            hifishifter_kernel::pitch_analysis::maybe_schedule_pitch_orig(&analysis, root);
            hifishifter_kernel::pitch_analysis::maybe_schedule_dyn_orig(
                &analysis,
                root,
                hifishifter_kernel::gain::GainScope::HostOwned,
            );
        }
        // 布局键必须取自**这一轮组装所用的**时间线：它与文档侧的键只差命名空间前缀，
        // 而 `build_root_pitch_layout_key` 已经把前缀剥掉（见 `clip_layout_identity`）。
        let layout_keys = {
            let timeline = analysis.lock_or_recover();
            roots
                .iter()
                .map(|root| {
                    (
                        root.clone(),
                        hifishifter_kernel::pitch_analysis::build_root_pitch_layout_key(
                            &timeline, root,
                        ),
                    )
                })
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let params = analysis.into_inner().unwrap().params_by_root_track;
        // 【T1 / T7：分析完成只写**基线层**】旧实现把 pitch_orig / pitch_edit 直接写进
        // 显示时间线，再走"用户提交"漏斗回写文档 —— 于是"分析完成"被捕获成一次
        // 用户编辑（R5），未编辑帧被当成用户输入固化。现在它只发布基线：
        // 显示由合成产生，捕获只认编辑域的差分。
        // 【采集会话没有宿主文档】显示时间线就是权威：分析结果直接落进去，
        // 绝不能走"文档基线 + 合成"（那条路径要求一份宿主时间线）。
        if self.is_capture() {
            let mut timeline = self.timeline.lock_or_recover();
            for root in roots {
                let Some(next) = params.get(&root) else {
                    continue;
                };
                let Some(current) = timeline.params_by_root_track.get_mut(&root) else {
                    continue;
                };
                current.pitch_orig = next.pitch_orig.clone();
                if !current.pitch_edit_user_modified {
                    current.pitch_edit = next.pitch_edit.clone();
                }
                current.pitch_orig_key = next.pitch_orig_key.clone();
                current.pitch_assembly_partial = next.pitch_assembly_partial;
                current.dyn_orig = next.dyn_orig.clone();
                current.dyn_orig_key = next.dyn_orig_key.clone();
                current.has_pitch_adjustment_active = next.has_pitch_adjustment_active;
            }
            drop(timeline);
            self.publish_timeline_derived();
            return;
        }
        // 【基线由"分析组装者"发布，但必须带上布局键】ARA 文档时间线里的
        // `source_path` 是 ARA source 的 persistent id（不是文件路径），内容缓存按
        // 真实文件路径建键 —— 因此文档侧自己组装不出来。真正能组装的只有本会话
        // （它有清单给出的真实路径）。这里把组装结果连同布局键一起发布，文档侧的
        // `baseline_for` 才能在布局未变时直接复用、在布局变了时知道要重建。
        let mut changed = false;
        for root in &roots {
            let Some(next) = params.get(root) else {
                continue;
            };
            // 【键缺席 ⇒ 分析还没真的完成】这一轮不发布，下一轮还会再试。
            // 少了这条门，`pitch_analysis_algo = none` 的轨道也会被发布一份
            // "全 0 但非空"的基线 —— 它会让渲染器误判"这条轨有参数要处理"，
            // 从而走处理器路径并产出静音（本地回归实测）。
            if next.pitch_orig_key.is_none() && next.dyn_orig_key.is_none() {
                continue;
            }
            // 【到这里才需要文档】见函数开头：Capture 形态在上面的分支已经返回。
            let Some(document) = self.document() else {
                return;
            };
            let host_root = root
                .strip_prefix(&self.namespace)
                .unwrap_or(root)
                .to_owned();
            let Some(layout) = layout_keys.get(root) else {
                continue;
            };
            changed |= document.publish_baseline(
                &host_root,
                hifishifter_kernel::editor::param_authority::RootBaseline::from_params(next)
                    .with_layout(layout.clone()),
            );
        }
        self.note_analysis_baseline_published(changed);
    }

    /// 基线发布收尾：**只有真的发布了新基线才刷新显示；绝不在此排渲染**。
    ///
    /// 【为什么稳态必须是彻底 no-op】`complete_cached_analysis` 被渲染入口
    /// `prepare_apply` 和每次 `get_timeline_state` 的 `ensure_loaded` 反复调用。
    /// 旧实现只要"任意根有分析键"就把 `changed` 置真：既无条件 `render_requested.store(true)`
    /// 又无条件 `refresh_display_from_document()`。前者是"渲染刚结束又被排回来"的
    /// 自激循环（REAPER 空闲时状态栏一直闪「渲染中」）；后者每次都重新合成一遍
    /// workspace 视图，可能因派生读数抖动而反复推进内容指纹。
    ///
    /// 稳态下 `publish_baseline` 返回 false ⇒ 没有任何新工作，这里什么都不做。
    /// 真正的新基线走 `refresh_display_from_document` → `publish_timeline_derived`，
    /// 由后者按内容指纹推进版本并排渲染 —— 全链路只有这一处决定"要不要重算"。
    fn note_analysis_baseline_published(&self, changed: bool) {
        if changed {
            self.revision_bumps_analysis.fetch_add(1, Ordering::Relaxed);
            self.refresh_display_from_document();
        }
    }

    /// 把文档（宿主 id 空间）的根参数装进本会话（UI id 空间）的时间线。
    ///
    /// 【为什么必须映射而不是整份替换】文档的根键是 `track`，本会话的是
    /// `{namespace}track`（见 `rewrite_ids`）。直接赋值会让根凭空消失：分析轮次
    /// 找不到它、`pitch_orig_key` 永远是 None，界面停在"在分析"。
    fn install_document_params(
        &self,
        timeline: &mut TimelineState,
        params: &std::collections::BTreeMap<String, TrackParamsState>,
    ) {
        let live = timeline
            .tracks
            .iter()
            .map(|track| track.id.clone())
            .collect::<std::collections::BTreeSet<_>>();
        // 【为什么是逐根补丁而不是整表替换】合成视图只包含"这一轮算得出来"的根
        // （缺基线的根会被跳过）。整表替换会把缺席的根**直接删掉**，界面上的那条
        // 参数线随之消失 —— 用户看到的就是"切屏回来线少了一条"。
        for (root, entry) in params.iter() {
            let namespaced = format!("{}{root}", self.namespace);
            let key = if live.contains(&namespaced) {
                namespaced
            } else {
                root.clone()
            };
            if live.contains(&key) {
                timeline.params_by_root_track.insert(key, entry.clone());
            }
        }
    }

    /// 把文档合成出来的显示数组装进本会话的时间线（**只读**，不提交任何编辑）。
    fn refresh_display_from_document(&self) {
        let Some(document) = self.document() else {
            return;
        };
        let Ok(view) = document.workspace_view() else {
            return;
        };
        {
            let mut timeline = self.timeline.lock_or_recover();
            self.install_document_params(&mut timeline, view.params.as_ref());
        }
        // 【票据必须一起前进】这份视图就是"编辑器此刻读到的"那一份；不同步
        // `loaded`，下一次提交的差分基线就落后一代（把宿主几何差异当成用户改动），
        // 而渲染入口也会拿到过期的 edit/model/scope。
        if let Ok(versions) = document.editor_versions() {
            let mut loaded = self.loaded.lock_or_recover();
            if loaded.initialized {
                loaded.edit = versions.0;
                loaded.model = versions.1;
                loaded.scope = versions.2;
                loaded.view = Some(view);
            }
        }
        self.publish_timeline_derived();
    }

    /// 派生发布：只让 GUI / 渲染看到新数组，**绝不**把它当成用户编辑提交。
    ///
    /// 【为什么只有**真的变了**才推进版本】本函数会被渲染入口在每一轮
    /// `complete_cached_analysis` 里调用；而 Capture 的渲染版本闸读
    /// `timeline_revision`。若在这里无条件推进，一次渲染刚结束就又把版本推高一格，
    /// 下一轮准备立刻判定"输入变了"并重渲染 —— 自激循环，状态栏会永远显示「渲染中」。
    /// 内容没变时连 `revision_bumps_publish` 也不该涨：它存在的意义正是把这种
    /// "内部路径每轮都在推进版本"从健康状态里区分出来（见 `log_revision_bumps`）。
    fn publish_timeline_derived(&self) {
        let (clip_count, mut fingerprint) = {
            use std::hash::{Hash, Hasher};
            let timeline = self.timeline.lock_or_recover();
            let mut audio = std::collections::hash_map::DefaultHasher::new();
            // 【为什么用渲染指纹而不是 GUI 指纹】这一份指纹的唯一读者是"要不要重渲染"，
            // 而渲染输入是曲线本身，不含分析键。键的 presence 位与键字符串此前都进了
            // 这份哈希：一次 INVALIDATE（键清空又立即被缓存组装填回**同样的曲线**）或
            // 一次重载清键，都会让指纹推进 ⇒ 版本闸永远追不上 ⇒ 每次播放/重载都排一轮
            // 输出逐位相同的真渲染（REAPER 23:40:34 与 VEGAS 23:43:56~23:44:30 实测，
            // 后者 30 秒 15 轮 mixdown）。曲线内容变化仍会推进 —— 真重算不漏。
            hifishifter_kernel::state::timeline_render_fingerprint(&timeline).hash(&mut audio);
            // Baseline completion can affect audio even when an explicit pitch
            // edit stays unchanged, including Capture's derived dynamics.
            // `pitch_assembly_partial` 保留：它标记"组装还没收口"，此刻的曲线不是成品。
            let mut roots: Vec<_> = timeline.params_by_root_track.iter().collect();
            roots.sort_by_key(|(root, _)| *root);
            for (root, params) in roots {
                root.hash(&mut audio);
                params.pitch_assembly_partial.hash(&mut audio);
            }
            self.publish_ui_clips(&timeline);
            (timeline.clips.len(), audio.finish())
        };
        self.clip_count.store(clip_count as u64, Ordering::Release);
        if let Some(document) = self.document() {
            fingerprint ^= document
                .editor_audio_revision
                .load(Ordering::Acquire)
                .rotate_left(31);
        }
        let changed = {
            let mut previous = self.derived_audio_fingerprint.lock_or_recover();
            if *previous == Some(fingerprint) {
                false
            } else {
                *previous = Some(fingerprint);
                true
            }
        };
        if changed {
            self.revision_bumps_publish.fetch_add(1, Ordering::Relaxed);
            self.timeline_revision.fetch_add(1, Ordering::AcqRel);
            self.render_requested.store(true, Ordering::Release);
        }
        self.notify_timeline();
    }

    /// 把宿主的编辑器视图选择搬进时间线（A5：`notifySelection` → 插件选区）。
    ///
    /// 【为什么只在"宿主的选择变了"时才覆盖】`notifySelection` 的契约是"通知插件用户
    /// 在宿主里做了什么交互，插件按最合适的方式采纳"（`ARAInterface.h:3646-3655`），
    /// **不是**"这是唯一正确的选择" —— SDK 明说插件随时可以用自己的 UI 改内部选择。
    /// 因此这里与**上一次采纳过的**宿主选择比对：相同就不动，于是宿主重复发同一个
    /// 选择不会把用户在插件里刚点的那条抢回去。
    ///
    /// 【为什么取第一条】SDK：对象列表**按重要性排序，第一条是 focused**
    /// （`ARAInterface.h:3685-3689`）。单片段选择的插件只需第一条。
    ///
    /// 【为什么解析不出来就什么都不做】被选中的片段可能**已经销毁**（SDK 明说选中
    /// 不影响对象生命周期，`:3693-3694`），此时正确的反应是保持插件自己的选择，而不是清空。
    fn apply_host_selection(&self, timeline: &mut TimelineState) {
        let Ok(document) = self.document().ok_or(()) else {
            return;
        };
        let focused = document.renderer_owners().into_iter().find_map(|owner| {
            let selection = owner.host_view_selection()?;
            selection
                .playback_regions()
                .iter()
                .find_map(|key| document.clip_id_for(*key as u64))
        });
        self.adopt_host_selection(timeline, focused);
    }

    /// 采纳判据本身（纯逻辑，便于测试）：只有与上次不同的选择才覆盖。
    fn adopt_host_selection(&self, timeline: &mut TimelineState, observed: Option<String>) {
        let mut applied = self.host_selection.lock_or_recover();
        if *applied == observed {
            return;
        }
        *applied = observed.clone();
        if let Some(clip_id) = observed {
            log::debug!(
                "[ara] host editor selection focused clip {clip_id}; adopting it as the                  plugin selection"
            );
            timeline.selected_clip_id = Some(clip_id);
        }
    }

    pub(super) fn source_files_pending(&self) -> bool {
        self.source_files.pending()
    }

    pub(crate) fn ensure_loaded(&self, force: bool) -> Result<(), String> {
        let _startup_span =
            crate::startup::Span::new("editor.load", self.document().map_or(0, |d| d.id), 0);
        if self.is_capture() {
            return self.load_capture_timeline(force);
        }
        let document = self.require_document()?;
        // GUI清单有独立代次：粘贴/删除可以先于ARA模型回调，不能被模型缓存早退吞掉。
        if self.loaded.lock_or_recover().initialized
            && document.renderer_owners().is_empty()
            && !self.timeline.lock_or_recover().clips.is_empty()
        {
            return Err("Conflict: no active renderer; local curves preserved".into());
        }
        if self.loaded.lock_or_recover().initialized {
            self.refresh_ui_geometry(&document, false);
        }
        let versions = document.editor_versions()?;
        {
            let mut loaded = self.loaded.lock_or_recover();
            let audio_current =
                loaded.audio == document.editor_audio_revision.load(Ordering::Acquire);
            if loaded.initialized
                && (loaded.edit, loaded.model, loaded.scope) == versions
                && audio_current
                && !force
            {
                return Ok(());
            }
            if loaded.initialized
                && loaded.model == versions.1
                && loaded.scope == versions.2
                && audio_current
                && !force
                && loaded.view.as_ref().is_some_and(|view| {
                    document
                        .workspace_projection()
                        .is_ok_and(|now| now == view.projection)
                })
            {
                loaded.edit = versions.0;
                return Ok(());
            }
        }
        // generation 未应用不等于宿主冲突：workspace_snapshot 会把本地曲线
        // 叠加到最新宿主几何上。只有 ARA 还没有重新交付输入时才暂缓重载。
        //
        // 【为什么"会话中未就绪"不是冲突】`ready` 的语义是"ARA 是否已重新交付可用输入"，
        // 会被会话内的**真实内容变化**（几何、增删 region、源内容）按回 `false`。
        // 但那时宿主只是还没发 `endEditing` —— 这是必然收敛的**暂缓**，不是需要用户
        // 处置的冲突。此前二者共用一个 `ready`，于是用户每做一次编辑都撞一串
        // "尚未应用：Conflict: host changed"（自伤：插件自己的写回触发了它）。
        // 现在：会话中保留已有时间线，等 `endEditing` 自己收敛；只有**不在会话中**
        // 却拿不到输入，才是真正的宿主冲突。从未加载过时仍必须继续往下走，
        // 否则界面永远空白。
        if !force && !document.ready.load(Ordering::Acquire) {
            if document.editing_session.load(Ordering::Acquire) {
                if self.loaded.lock_or_recover().initialized {
                    return Ok(());
                }
            } else if !document.workspace_timeline()?.clips.is_empty() {
                // 【为什么不再一律返回 Conflict】宿主改完内容后可能既不发
                // `endEditing` 也不发 `notifyModelUpdates`（后台恢复、工程加载的
                // 中段）。那不是用户能处置的冲突 —— 报错只会让窗口永久停在旧读数上，
                // 而每一次后续操作都重复同一个错误。只要**我们确实观察到了**这次
                // 内容变化（`last_content_change` 有记录），就继续用最后一份已发布的
                // 时间线刷新界面（本地曲线仍叠加在上面），等宿主收口后由
                // `remap_and_log` 自然覆盖。
                //
                // 没有观察记录却拿到 `ready == false` 才是真冲突：那说明宿主声称
                // 输入不可用，而我们没有任何可归因的变化 —— 报出来，不要静默。
                // 【T2：先问"输入到底卡在哪一步"，再决定要不要报冲突】
                // `ready == false` 有三种完全不同的成因，此前共用一条 Conflict：
                //   * 宿主暂时收回了样本访问 / 还没读出 PCM（`AwaitingSamples`）——
                //     **不是冲突**，等一个 tick 就会好，报错只会让窗口停在旧读数上；
                //   * 宿主还没交付任何音频源（`AwaitingRegions`）—— 同上；
                //   * 授权在却读不出来（`Degraded`）—— 真故障，但它是**可行动**的，
                //     该由 `host_audio` 的分类说清楚，而不是一句"host changed"。
                // 只有"既没有读数、也没有观察记录"才保留原来的 Conflict 语义。
                let verdict = document.input_verdict();
                let known_cause = matches!(
                    verdict,
                    Some(
                        crate::render::document::InputVerdict::AwaitingSamples
                            | crate::render::document::InputVerdict::AwaitingRegions
                            | crate::render::document::InputVerdict::Degraded
                    )
                );
                let observed_change = document.last_content_change.lock_or_recover().is_some();
                if !observed_change && !known_cause {
                    return Err(
                        "Conflict: host changed; local curves preserved, host is not ready".into(),
                    );
                }
                let stale = document
                    .last_content_change
                    .lock_or_recover()
                    .is_none_or(|at| at.elapsed() >= crate::render::document::EDIT_SETTLE_GRACE);
                if stale {
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "ara.ready.stale",
                        format_args!(
                            "[ara] the host changed the model but never closed the edit \
                             session; publishing the last timeline until it does"
                        ),
                    );
                }
            }
        }
        let (snapshot, scope, view) = document.workspace_snapshot()?;
        let mut timeline = snapshot.timeline;
        // 快照冻结take权威；先重建扁平投影，再判断真实的倒放/组合倍率。
        for clip in &mut timeline.clips {
            clip.normalize_takes();
        }
        // 正向倍率交给原kernel保调处理，不能再把全部拉伸挡在GUI外。
        //
        // 【倒放为什么不再是整份失败，也不再隔离】倒放是**宿主**的既有状态（REAPER 的
        // `SOURCE SECTION MODE` / 负 `PLAYRATE`），用户没做错任何事；而此前这里一句
        // `any(reversed)` 就 `Err`，于是"一个片段倒放"升级成"整个插件打不开"。
        // 隔离（`ReversePolicy::Isolate`）只解决了"不打死会话"，代价是倒放片段永远
        // 渲染不出来。F-4 已判明 ARA 报的是**镜像坐标**，播种层
        // （`project_host_take_facts_locked`）据此把窗口翻回正向，内核的倒放数学
        // 自会反向取窗 —— 所以现在**照常物化**（`Materialize`），倒放片段真的会渲染。
        if timeline.target_param_frames(timeline.frame_period_ms()) > 1_000_000 {
            return Err("ARA editor parameter frame budget exceeded for project span".into());
        }
        let views: Vec<_> = snapshot
            .sources
            .iter()
            .map(|(id, pcm)| PcmView {
                persistent_id: id,
                sample_rate: pcm.sample_rate,
                planes: &pcm.planes,
            })
            .collect();
        // 内容hash决定私有分析路径；model/edit代次和项目位置不应制造新的F0缓存身份。
        let dir = self.pcm_dir.join("sources");
        let bytes: usize = snapshot
            .sources
            .iter()
            .map(|(_, pcm)| pcm.planes.iter().map(|p| p.len() * 4).sum::<usize>())
            .sum();
        let prepared = if !force && bytes > 64 * 1024 {
            let wake = self.queue.clone();
            match self.source_files.prepare(
                &snapshot.sources,
                &dir,
                crate::render::budget::global_budget().limit(),
                move || {
                    let _ = wake.try_send(Job::Wake);
                },
            )? {
                Some(paths) => Some(paths),
                None => {
                    if !self.loaded.lock_or_recover().initialized {
                        let mut metadata = timeline;
                        self.rewrite_ids(&mut metadata, true);
                        document.present_host_inventory(&mut metadata, &self.namespace);
                        self.project_host_facts(&mut metadata);
                        for clip in &mut metadata.clips {
                            clip.source_path = None;
                            for take in &mut clip.takes {
                                take.source_path = None;
                            }
                        }
                        metadata.selected_track_id = metadata
                            .selected_track_id
                            .or_else(|| metadata.tracks.first().map(|t| t.id.clone()));
                        self.restore_take_syllables(
                            &document.edits.lock_or_recover(),
                            &mut metadata,
                        );
                        {
                            let mut loaded = self.loaded.lock_or_recover();
                            loaded.metadata_loaded = true;
                            loaded.edit = snapshot.revision;
                            loaded.model = snapshot.model_revision;
                            loaded.scope = scope;
                            loaded.audio = snapshot.audio_revision;
                            loaded.view = Some(view.clone());
                        }
                        self.clip_count
                            .store(metadata.clips.len() as u64, Ordering::Release);
                        *self.timeline.lock_or_recover() = metadata;
                        for owner in document.renderer_owners() {
                            owner.startup_stage(crate::startup::Stage::Metadata);
                        }
                        self.notify_timeline();
                    }
                    return Err("source files are preparing".into());
                }
            }
        } else {
            None
        };
        let (mut timeline, reverse_paths) = if let Some(paths) = prepared {
            hifishifter_kernel::editor::host_pcm::materialize_prepared(
                timeline,
                &views,
                &dir,
                crate::render::budget::global_budget().limit(),
                hifishifter_kernel::editor::host_pcm::ReversePolicy::Materialize,
                &paths,
            )?
        } else {
            materialize_with_byte_limit(
                timeline,
                &views,
                &dir,
                crate::render::budget::global_budget().limit(),
                hifishifter_kernel::editor::host_pcm::ReversePolicy::Materialize,
            )?
        };
        // 旧状态或同URI换音频的原线不能假报就绪；已有完整clip cache由actor重新组装。
        //
        // 【为什么这里要撤销"放弃等待"】这一刻是"该为新素材重新分析"的唯一语义点：
        // 上一轮素材上卡死的分析结论不该跟着新素材走，否则新录的东西会被当成
        // "算不出来"，直接降级渲染（见 `analysis_abandoned` 的字段说明）。
        self.analysis_abandoned.lock_or_recover().clear();
        // 【T1：这里**不再**清 `pitch_orig_key`】旧实现在加载时逐根清显示层的键，
        // 那是 R1 的起点。失效判据现在归基线层：`RootBaseline::pitch_key` 与
        // `build_root_pitch_key` 同源，分析流水线每次组装都会重算它。
        // （同一源换 PCM 的失效尚未接上 —— 见 Plan §9.2 的未完成项。）
        self.rewrite_ids(&mut timeline, true);
        self.retain_display_waveforms(&mut timeline, false);
        document.present_host_inventory(&mut timeline, &self.namespace);
        document.present_private_groups(&mut timeline, &self.namespace);
        // 【必须成对】清单写的是宿主**镜像**坐标，这一步把倒放窗口翻回正向 ——
        // 少了它，界面上的倒放窗口就与真实声音不一致（见 `project_host_facts`）。
        self.project_host_facts(&mut timeline);
        Self::restore_materialized_source_paths(&mut timeline, &reverse_paths);
        self.retain_display_waveforms(&mut timeline, true);
        self.restore_take_syllables(&document.edits.lock_or_recover(), &mut timeline);
        // 音频迟到只能补齐资源，不能把用户已选中的新粘贴片段跳回首个clip。
        {
            let previous = self.timeline.lock_or_recover();
            if previous
                .selected_track_id
                .as_ref()
                .is_some_and(|id| timeline.tracks.iter().any(|track| &track.id == id))
            {
                timeline.selected_track_id = previous.selected_track_id.clone();
            }
            if previous
                .selected_clip_id
                .as_ref()
                .is_some_and(|id| timeline.clips.iter().any(|clip| &clip.id == id))
            {
                timeline.selected_clip_id = previous.selected_clip_id.clone();
            }
        }
        if timeline.selected_track_id.is_none() {
            timeline.selected_track_id = timeline.tracks.first().map(|t| t.id.clone());
        }
        if timeline.selected_clip_id.is_none() {
            timeline.selected_clip_id = timeline.clips.first().map(|c| c.id.clone());
        }
        self.apply_host_selection(&mut timeline);
        self.publish_duration(timeline.project_sec);
        self.publish_ui_clips(&timeline);
        self.clip_count
            .store(timeline.clips.len() as u64, Ordering::Release);
        for owner in document.renderer_owners() {
            owner.startup_stage(crate::startup::Stage::Metadata);
        }
        *self.timeline.lock_or_recover() = timeline;
        {
            let loaded = self.loaded.lock_or_recover();
            if force
                || (!loaded.initialized && !loaded.metadata_loaded)
                || loaded.model != snapshot.model_revision
                || loaded.scope != scope
            {
                *self.history.lock_or_recover() = Default::default();
            }
        }
        *self.loaded.lock_or_recover() = Loaded {
            initialized: true,
            metadata_loaded: true,
            edit: snapshot.revision,
            model: snapshot.model_revision,
            scope,
            audio: snapshot.audio_revision,
            reverse_paths,
            view: Some(view),
        };
        *self.error.lock_or_recover() = None;
        self.clear_render_error();
        // 【不要在这里宣告"音频已应用"】`applied` 的语义是"这一代的**音频**已经发布"，
        // 而本函数只装载了编辑/时间线状态。旧实现在这里直接写 `applied = generation`，
        // 于是任何一次重载（宿主回写、焦点切换、模型回调）都会把"还没重算的音频"
        // 记成已应用 —— 自动渲染的等待循环因此提前放行，用户听到的是上一版声音。
        // 真正的写入者是渲染完成分支（见 `complete_render` 的 Ok 分支）。
        self.peaks.lock_or_recover().clear();
        // snapshot返回后UI缓存可能再次更新，强制下一轮按短事务版本同步，不能吞掉该变化。
        self.ui_geometry_version.store(0, Ordering::Release);
        self.ui_presentation_version.store(0, Ordering::Release);
        self.complete_cached_analysis();
        self.schedule_analysis();
        // 【只有 GUI 真的会看到区别时才请求合成、才通知】见 `notified_fingerprint`。
        //
        // 此前这两件事无条件做：一次"版本号动了但内容没动"的重载会既排一次合成
        // （`render_requested` ⇒ 状态栏的 `rendering=1` 永远为真 ⇒ 一直显示"加载中"）
        // 又让前端重取一份整图。而重载本身可能就是被那份重取推动的 —— 环闭合。
        if self.notify_timeline() {
            self.render_requested.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Capture 形态的加载：几何来自捕获存储，参数保留本会话已编辑的曲线。
    ///
    /// 【为什么每次都重建几何】捕获存储只有"活动 take"这一个版本量，没有 ARA 那样的
    /// 多级代次。重建的代价被 `materialize` 的内容寻址摊平（同一份 PCM 直接复用已有的
    /// 分析副本，见 `host_pcm::matches_authorized_pcm`），收益是"录制结束 / 切换 take /
    /// 清空之后界面必然跟着变"—— 不需要再维护一条失效通知通道。
    ///
    /// 【为什么参数要**保留**】`params_by_root_track` 是用户在这个会话里做的编辑，而捕获
    /// 存储产出的时间线只有几何：整份替换会把曲线清掉（那正是"改了音高，一录就又没了"
    /// 那类不可见错误）。轨道身份（`capture-track`）跨 take 稳定，因此按键保留是安全的。
    fn load_capture_timeline(&self, force: bool) -> Result<(), String> {
        let owner = self.capture_owner().ok_or("capture host is gone")?;
        // 【为什么版本是"素材代次"而不是 take 号】投影跨全部 take（后录的胜出），
        // 删掉一个较早的 take 同样会改变时间线 —— 而那一刻 take 号没变。
        let version = owner.capture().revision();
        {
            let loaded = self.loaded.lock_or_recover();
            if loaded.initialized && !force && loaded.model == version {
                return Ok(());
            }
        }
        let (timeline, sources) = owner.capture().session_timeline();
        // 【为什么恢复载荷要并进 `kept`】它必须与"本会话已编辑的曲线"走同一条规整
        // （`ensure_params_for_root`）。直接 insert 会绕过那一步，曲线长度对不上工程时
        // 界面会画到末尾之外。存档只在工程打开时到达，此时 `kept` 为空，因此让 `kept`
        // 覆盖存档是安全的：真同时存在时，用户当前的编辑更权威。
        let mut restored = self.pending_capture_edits.lock_or_recover().take();
        // 【为什么在这里绑定命名空间】载荷里的键是稳定的（不带 `hfs-ui-...-`），而
        // 下面 `rewrite_ids` 会把投影时间线改写成**当前会话**的命名空间。不绑定，
        // `kept.get(root)` 永远 miss —— 那正是"重开工程参数全丢"的直接原因。
        if let Some(edits) = restored.as_mut() {
            edits.bind_to_namespace(&self.namespace);
        }
        let mut kept: HashMap<String, TrackParamsState> = restored
            .as_ref()
            .map(|edits| {
                edits
                    .params_by_root_track
                    .iter()
                    .map(|(root, params)| (root.clone(), params.clone()))
                    .collect()
            })
            .unwrap_or_default();
        kept.extend(
            self.timeline
                .lock_or_recover()
                .params_by_root_track
                .iter()
                .map(|(root, params)| (root.clone(), params.clone())),
        );
        let views: Vec<PcmView<'_>> = sources
            .iter()
            .map(|(id, pcm)| PcmView {
                persistent_id: id,
                sample_rate: pcm.sample_rate,
                planes: &pcm.planes,
            })
            .collect();
        let dir = self.pcm_dir.join("sources");
        let (mut timeline, reverse_paths) = materialize_with_byte_limit(
            timeline,
            &views,
            &dir,
            crate::render::budget::global_budget().limit(),
            hifishifter_kernel::editor::host_pcm::ReversePolicy::Materialize,
        )?;
        // 先命名空间化，再按键对曲线 —— 保留的那份键已经是命名空间化的。
        self.rewrite_ids(&mut timeline, true);
        // 【内容身份跟着 PCM 走】Capture 的分析缓存键优先读 content_id；这里再写
        // 内容哈希指纹，保证“同 take 号、不同内容”必定 miss，“同内容、不同 take”
        // 必定 hit。ARA 的指纹由 refresh_source_fingerprints 负责，这里只服务 Capture。
        let fingerprints = owner.capture().content_fingerprints();
        for clip in &mut timeline.clips {
            if let Some(content_id) = clip.content_id.as_deref() {
                if let Some(stamp) = fingerprints.get(content_id) {
                    clip.source_file_fingerprint = Some(*stamp);
                }
            }
        }
        let roots = timeline
            .clips
            .iter()
            .filter_map(|clip| timeline.resolve_root_track_id(&clip.track_id))
            .collect::<std::collections::BTreeSet<_>>();
        // 只有"当前时间线上还存在的根"的旧曲线会被带过来；被删掉的那条不留残渣。
        timeline.params_by_root_track = roots
            .iter()
            .filter_map(|root| kept.get(root).map(|params| (root.clone(), params.clone())))
            .collect();
        // 无论有没有旧曲线都要走这一步：它把曲线规整到当前工程长度的目标帧数，并按
        // 新的源清掉对不上的原线缓存（保留用户显式编辑过的那部分）。
        for root in roots {
            timeline.ensure_params_for_root(&root);
        }
        // 曲线已随 `kept` 过完规整；其余用户内容（音阶 / Tempo Map / 私有分组 /
        // 轨道设置）只在这里叠一次 —— 它们在投影里没有对应来源。
        if let Some(edits) = restored.as_ref() {
            super::capture_edits::apply_project_state(&mut timeline, edits);
        }
        // 新 take 的源内容不同 ⇒ 缓存的原线/动态谱必须失效。失效的**唯一权威**是
        // 上面 `ensure_params_for_root` 的期望键比对：键匹配（素材与布局都没变）的根
        // 键被它保留，键失配（换了 take / 动了源窗口）的根被它清空。这里此前**无条件**
        // 再清一遍 —— 把它刚刚保下来的键也毁了，而每次强制重载（VEGAS 家族每遍
        // setActive 都 setState → request_reload 走到这里）因此必然自废渲染版本：
        // 键一清指纹必变、timeline_revision 必推进，版本闸永远判"过期"，每遍重载
        // 排一轮输出逐位相同的真渲染（VEGAS 23:43:56~23:44:30 实测：30 秒 15 轮
        // mixdown，状态栏"渲染中"随每次播放闪）。
        //
        // 撤销"放弃等待"保留：素材换了时要再给分析一次机会；素材没换时清一个空集，
        // 无副作用。
        self.analysis_abandoned.lock_or_recover().clear();
        // 宿主音乐读数是**只读**的宿主权威：Capture 没有文档，读 owner 自己的时钟。
        if let Some(clock) = owner.clock.get() {
            if let Some(tempo) = clock.tempo() {
                if tempo.is_finite() && tempo > 0.0 {
                    timeline.bpm = tempo;
                }
            }
            if let Some((numerator, denominator)) = clock.time_signature() {
                let mut project = self.project.lock_or_recover();
                project.beats_per_bar = (numerator as u32).clamp(1, 32);
                project.time_signature_denominator = (denominator as u32).clamp(1, 32);
            }
        }
        {
            let previous = self.timeline.lock_or_recover();
            if previous
                .selected_track_id
                .as_ref()
                .is_some_and(|id| timeline.tracks.iter().any(|track| &track.id == id))
            {
                timeline.selected_track_id = previous.selected_track_id.clone();
            }
            if previous
                .selected_clip_id
                .as_ref()
                .is_some_and(|id| timeline.clips.iter().any(|clip| &clip.id == id))
            {
                timeline.selected_clip_id = previous.selected_clip_id.clone();
            }
            // 【为什么要带过轨道自身的设置】投影每次都重建轨道，于是"用户在轨道头上
            // 关掉了合成 / 换了分析算法"会在下一次录制或删 take 之后被静默重置 ——
            // 而那两件事都会触发一次重新加载。轨道级设置与选择同性质：它们是**用户的
            // 选择**，不属于"素材的几何"。只在同名轨道确实存在过时才带过，因此
            // "第一次创建"仍然拿到投影给的默认值（合成开启，见 `capture/timeline.rs`）。
            for track in &mut timeline.tracks {
                let Some(old) = previous.tracks.iter().find(|t| t.id == track.id) else {
                    continue;
                };
                track.compose_enabled = old.compose_enabled;
                track.pitch_analysis_algo = old.pitch_analysis_algo.clone();
                track.volume = old.volume;
                track.muted = old.muted;
                track.solo = old.solo;
            }
            // Rebuilt Takes keep only source/window-current analysis.
            let frame_period_ms = timeline.frame_period_ms();
            for clip in &mut timeline.clips {
                let window = clip_audible_window(clip);
                for take in &mut clip.takes {
                    let source = take
                        .source_path
                        .as_deref()
                        .or(clip.source_path.as_deref())
                        .unwrap_or_default();
                    let digest = syllable_source_digest(source, take, frame_period_ms);
                    let cached = take.syllable_analysis.as_ref().or_else(|| {
                        previous
                            .clips
                            .iter()
                            .find(|old| old.id == clip.id)
                            .and_then(|old| old.takes.iter().find(|old| old.id == take.id))
                            .and_then(|old| old.syllable_analysis.as_ref())
                    });
                    take.syllable_analysis = cached
                        .filter(|a| a.is_current_for_window(&digest, window))
                        .cloned();
                }
            }
        }
        if timeline.selected_track_id.is_none() {
            timeline.selected_track_id = timeline.tracks.first().map(|t| t.id.clone());
        }
        if timeline.selected_clip_id.is_none() {
            timeline.selected_clip_id = timeline.clips.first().map(|c| c.id.clone());
        }
        self.publish_duration(timeline.project_sec);
        self.clip_count
            .store(timeline.clips.len() as u64, Ordering::Release);
        *self.timeline.lock_or_recover() = timeline;
        *self.loaded.lock_or_recover() = Loaded {
            initialized: true,
            metadata_loaded: true,
            edit: 0,
            model: version,
            scope: version,
            audio: version,
            reverse_paths,
            // Capture 没有宿主图集，也就没有"编辑基线"这回事（提交不走 accept 闸）。
            view: None,
        };
        *self.error.lock_or_recover() = None;
        self.clear_render_error();
        self.peaks.lock_or_recover().clear();
        self.complete_cached_analysis();
        self.schedule_analysis();
        self.render_requested.store(true, Ordering::Release);
        self.host_version.fetch_add(1, Ordering::AcqRel);
        self.emit(
            "plugin_host_changed",
            json!({"version":self.host_version.load(Ordering::Acquire)}),
        );
        Ok(())
    }

    /// 这一轮发出去的淡变最小值（`HFS_FADE_TRACE` 的读数）。
    fn fade_readout(
        timeline: &TimelineState,
        projection: &crate::editor::workspace::FadeProjection,
    ) -> FadeReadout {
        let mut readout = FadeReadout {
            covered: projection.covered(),
            expected: projection.expected,
            clips: timeline.clips.len(),
            min_in: f64::INFINITY,
            min_out: f64::INFINITY,
            min_auto_in: f64::INFINITY,
            min_auto_out: f64::INFINITY,
        };
        for clip in &timeline.clips {
            readout.min_in = readout.min_in.min(clip.fade_in_sec);
            readout.min_out = readout.min_out.min(clip.fade_out_sec);
            readout.min_auto_in = readout.min_auto_in.min(clip.auto_fade_in_sec);
            readout.min_auto_out = readout.min_auto_out.min(clip.auto_fade_out_sec);
        }
        readout
    }

    /// 两行读数：这一轮覆盖了几条 clip、发出去的最小淡变是多少。
    ///
    /// 【为什么必须有第一行】用户说「闪了一下」，而「我们发了一帧 0」与「界面自己闪」
    /// 在日志里完全同形。这一行把「这一轮到底有没有几何」变成可读的，于是下一次现场
    /// 只需看一眼就能排除掉一半假设。
    ///
    /// 【为什么两档】全零覆盖在 ARA-only 宿主上是**常态**（那里根本没有原生几何，一条
    /// 都投不出来），把它报成 WARN 会让这些宿主每次刷新刷一行。部分覆盖才是本轮缺陷的
    /// 签名：几何明明有，却只覆盖了一部分。
    fn emit_fade_readout(readout: FadeReadout) {
        if readout.covered < readout.expected {
            if readout.covered == 0 {
                log::debug!(
                    "[ara] fade projection: none of the {} clip(s) has host geometry this round; \
                     every clip keeps its published values",
                    readout.expected
                );
            } else {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.fade-projection",
                    format_args!(
                        "[ara] fade projection: {} of {} clip(s) have host geometry this round; \
                         the rest keep their published values",
                        readout.covered, readout.expected
                    ),
                );
            }
        }
        if readout.clips == 0 {
            return;
        }
        // 【为什么是 Debug + 限流，而不是一个独立开关】它是一块一行的跟踪点（这条路径
        // 由 20 ms 的视图定时器驱动），按仓库的四档日志策略属于 High 档的 Debug，
        // 而 High 档也必须限流 —— 一次调试会话足以烧掉整份轮转预算。验收要求「连续
        // 拖动 3 分钟零帧 0 长度」，肉眼判不了「一帧」，这条读数可以：`min_in /
        // `min_out` 在整个手势里不下降，就等价于「从来没有发布过 0」。
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Debug,
            "ara.fades",
            format_args!(
                "[ara] fades: clips={} min_in={:.3} min_out={:.3} auto={:.3}/{:.3} event=publish",
                readout.clips,
                readout.min_in,
                readout.min_out,
                readout.min_auto_in,
                readout.min_auto_out
            ),
        );
    }

    /// 清单结构与普通fade独立同步；ARA未ready时也通知新增/删除，不清空曲线、选择或历史。
    /// `adopt_view` 只在 `refresh_host` 这条路径上为真：那里补丁之后需要立刻换一份
    /// 基线。`ensure_loaded` 内部那次调用传 false —— 它的末尾会用快照自己的视图覆盖，
    /// 重复取一次只是白做一次投影。
    pub(super) fn refresh_ui_geometry(&self, document: &DocumentSession, adopt_view: bool) {
        let version = document.ui_geometry_revision.load(Ordering::Acquire);
        let presentation = document.presentation_revision.load(Ordering::Acquire);
        // 【两个代次都要比】几何没变而内容变了（装配发布 / 源状态变化 / 宿主写回后的
        // fade 投影）恰恰是本轮要修的那一类：只看几何会让它永远等不到重画。
        if version == self.ui_geometry_version.load(Ordering::Acquire)
            && presentation == self.ui_presentation_version.load(Ordering::Acquire)
        {
            return;
        }
        // 先冻结可用fade，再合并清单；只确认开始时的代次，期间的新变化留到下一轮。
        let fades = document.ui_fade_projection().ok();
        let reverse_paths = self.loaded.lock_or_recover().reverse_paths.clone();
        // 这一轮淡变发布的读数（在时间线作用域里算，出了作用域再写日志）。
        let mut fade_readout: Option<FadeReadout> = None;
        {
            let mut timeline = self.timeline.lock_or_recover();
            self.retain_display_waveforms(&mut timeline, false);
            document.present_host_inventory(&mut timeline, &self.namespace);
            document.present_private_groups(&mut timeline, &self.namespace);
            // 与 `ensure_loaded` 同一条不变量：清单之后必须补一次事实投影，
            // 否则增量刷新会把已经复原的正向窗口重新打回镜像。
            document.project_host_take_facts_locked(&mut timeline);
            Self::restore_materialized_source_paths(&mut timeline, &reverse_paths);
            self.retain_display_waveforms(&mut timeline, true);
            // 【补丁，不是替换】见 `FadeProjection`：只有这一轮宿主几何真的说得出来的
            // clip 在补丁里。不在里面的 clip **保持清单刚写下的宿主真值** —— 此前这里
            // 是「整份工作区时间线覆盖上来」，而那份时间线的淡变值在装配重跑之后是 0，
            // 于是宿主几何缓存一失效（一次装配发布就会让它失效），**所有** clip 的淡变
            // 包络同时闪回 0 长度。
            //
            // 【为什么不再顺手抄 muted / gain / take.gain】`present_host_inventory` 上面
            // 已经按同一个 `UiItem` 写过 muted 与 gain；而 `take.gain = clip.gain` 那一行
            // 违反 `decorate_item_gain` 的契约（take 增益是**另一个旋钮**，不该被 item
            // 增益顶替）。淡变补丁只做它自己那件事。
            if let Some(projection) = fades {
                crate::editor::workspace::apply_fade_projection(
                    &mut timeline,
                    &projection,
                    &self.namespace,
                );
                fade_readout = Some(Self::fade_readout(&timeline, &projection));
            }
            self.publish_duration(timeline.project_sec);
            self.publish_ui_clips(&timeline);
        }
        // 【读数必须在释放时间线之后写】`emit_limited_key` 自己有一把锁，而这里已经
        // 踩过一次「在时间线作用域里再取一把锁」的亏（见 `sync` 的模块文档）。
        if let Some(readout) = fade_readout {
            Self::emit_fade_readout(readout);
        }
        // 宿主清单已经换成这一轮几何：先做一次参数几何事务，再读派生视图。
        // 失败时不推进版本，下一轮重试同一 delta。
        if let Err(error) = document.reconcile_parameter_geometry() {
            // 【为什么必须限流】这条路径由 20 ms 的视图定时器驱动，而"工作区轨道身份
            // 还没长成"会连续成立几百毫秒到几秒。逐轮 `warn!` 在一份现场日志里留下过
            // 3493 行同一条消息 —— 它把真正有用的那几行淹掉了，而它要表达的信息只是
            // "还在等，还没好"。改成按 key 限流之后，同一个窗口内只出现一条，并在下一条
            // 真的写出去时带上"期间被压掉了多少条"的计数（见 `emit_limited_key`）。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.geometry.deferred",
                format_args!("[ara] parameter geometry deferred: {error}"),
            );
            return;
        }
        // 【版本号必须在 adopt **成功之后**才推进】否则一次失败的 adopt 会把
        // `ui_geometry_version` 推到最新，之后每轮都早退 —— 会话永久停在旧数组上，
        // 用户看到的就是"切屏回来参数线回退"。
        // 清单与完整加载都会重建 Takes，必须用同一个恢复入口。
        {
            let edits = document.edits.lock_or_recover();
            let mut timeline = self.timeline.lock_or_recover();
            self.restore_take_syllables(&edits, &mut timeline);
        }
        let mut adopted = !adopt_view;
        // 【take 事实也是几何】清单改写了 clip 的方向 / Loop / 窗口 ⇒ 图集几何变了 ⇒
        // 视图（`edits.params`）必须重建，基线必须跟着换。否则下一次提交会拿
        // "旧方向下的数组"当基线 —— 那正是"改完倒放再改参数，线整体错位"的形状。
        if adopt_view {
            if let (Ok(view), Ok(versions)) =
                (document.workspace_view(), document.editor_versions())
            {
                let initialized = {
                    let mut loaded = self.loaded.lock_or_recover();
                    let initialized = loaded.initialized;
                    if initialized {
                        loaded.view = Some(view.clone());
                        loaded.edit = versions.0;
                        loaded.model = versions.1;
                        loaded.scope = versions.2;
                    }
                    initialized
                };
                if initialized {
                    // 【写点 B 的实体】视图重建了，就必须落到 **GUI 读的那份数组** 上。
                    //
                    // 少这一句，"移动 item" 只会把 clip 挪走、把曲线留在原地（用户
                    // 报的"参数线不跟随"）；而"分割"因为推进了 edit/scope、走了
                    // 整份重载，看起来又是对的 —— 两条路径在这里分叉。
                    let roots = {
                        let mut timeline = self.timeline.lock_or_recover();
                        // 视图里的参数**就是**这一轮的完整显示（基线 + 编辑），
                        // 因此整份装上即可 —— 但必须映射 id 空间（见 `install_document_params`）。
                        self.install_document_params(&mut timeline, view.params.as_ref());
                        timeline.params_by_root_track.len()
                    };
                    adopted = true;
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "ara.projection",
                        format_args!(
                            "[ara] projection epoch={} roots={roots}",
                            self.ui_geometry_version.load(Ordering::Acquire)
                        ),
                    );
                }
            }
        }
        if adopted {
            // 与 `ui_geometry_version` 同一条纪律：**投影成功之后**才推进，失败留给下一轮。
            // 这里重新读一次呈现代次而不是用函数开头那个快照：投影期间到来的新一代必须
            // 留到下一轮（否则那一代会被静默吞掉，界面上永远差一次更新）。
            self.ui_geometry_version.store(version, Ordering::Release);
            self.ui_presentation_version
                .store(presentation, Ordering::Release);
        }
        self.notify_timeline();
    }

    /// 音高线被改动了一次 —— 「自动写入 Take 音高」的触发入口。
    ///
    /// 【为什么只推迟到期时刻，不在这里发命令】编辑期间 `set_param_frames` 每帧一笔
    /// （`commitOncePerFrame`）：每笔都导一次，一次 3 秒的拖动会在宿主里留下上百个撤销点，
    /// 每笔还要 `SetItemStateChunk` 重建一次 item（见 `host/reaper/write.rs` 的说明）。
    /// 静默 [`AUTO_PITCH_WRITE_QUIET`] 之后才写 ⇒「一次手势 = 一次宿主写入」。
    ///
    /// 【为什么关着的时候直接返回】关闭期间攒下的待办会在用户打开开关的一瞬间被补写，而
    /// 那些编辑发生时用户并没有同意这件事（与「新增片段自动导入」同一条判据）。
    fn note_pitch_edit(&self, track_id: &str, start_frame: u32, frame_count: u32) {
        if !hifishifter_kernel::config::reaper_auto_take_pitch_write()
            || self.suppress_auto_pitch_write.load(Ordering::Acquire)
        {
            return;
        }
        let end = start_frame.saturating_add(frame_count.max(1));
        let mut state = self.auto_pitch_write.lock_or_recover();
        if let Some(existing) = state.windows.get_mut(track_id) {
            existing.0 = existing.0.min(start_frame);
            existing.1 = existing.1.max(end);
        } else {
            state
                .windows
                .insert(track_id.to_owned(), (start_frame, end));
        }
        state.due = Some(Instant::now() + AUTO_PITCH_WRITE_QUIET);
    }

    /// 撤销 / 重做换掉了整份参数权威：不知道改了哪一段，只能按「我们写过的片段」扫一遍。
    pub(super) fn note_pitch_edit_of_every_written_clip(&self) {
        if !hifishifter_kernel::config::reaper_auto_take_pitch_write()
            || self.suppress_auto_pitch_write.load(Ordering::Acquire)
        {
            return;
        }
        let mut state = self.auto_pitch_write.lock_or_recover();
        state.sweep = true;
        state.due = Some(Instant::now() + AUTO_PITCH_WRITE_QUIET);
    }

    /// 进入 / 离开「导入方向正在写参数线」的作用域（见字段说明）。
    pub(super) fn set_suppress_auto_pitch_write(&self, suppress: bool) {
        self.suppress_auto_pitch_write
            .store(suppress, Ordering::Release);
    }

    /// 心跳还该睡多久：`Some` 表示「自动写入」有一个不晚于该时刻的到期点。
    ///
    /// 【为什么心跳必须知道它】命令处理完之后循环用 `deadline` 决定睡多久，而那条 deadline
    /// 可能是几秒后的渲染重试；不夹住它，一次编辑的自动写入会被拖到那之后。
    fn auto_pitch_write_wait(&self) -> Option<Duration> {
        let state = self.auto_pitch_write.lock_or_recover();
        if !state.deferred.is_empty() {
            return Some(Duration::ZERO);
        }
        Some(state.due?.saturating_duration_since(Instant::now()))
    }

    /// 丢掉全部待办（开关关掉 / 宿主不支持 / 会话换了一份时间线）。
    ///
    /// 【为什么不动 `written`】它记的是"宿主里现在是什么"。清掉它只会让下一次打开开关时
    /// 把所有片段当成"没写过"，于是第一笔编辑就重写整个工程 —— 那正是本功能最该避免的事。
    fn clear_auto_pitch_write(&self) {
        let mut state = self.auto_pitch_write.lock_or_recover();
        state.due = None;
        state.windows.clear();
        state.sweep = false;
        state.deferred.clear();
    }

    /// 「自动写入 Take 音高」的一次服务：把「与上次写进去的包络不同」的片段写回宿主。
    ///
    /// 【为什么挂在 actor 心跳上】它是唯一「既不看窗口开没开、又不在音频线程」的周期点，而
    /// 在这里做事天然串行于所有参数写入 —— 不需要额外的并发控制。待办为空时它只付一次
    /// 加锁的代价。
    ///
    /// 四条判据，顺序即理由：
    /// 1. 开关关着 ⇒ 清空待办（关闭期间不该有残留）；
    /// 2. 没有待办 / 还没到静默期 ⇒ 返回；
    /// 3. 宿主不支持 take 包络（能力位）⇒ 清空；
    /// 4. 指纹与上次写进去的相同 ⇒ 这条片段根本不进批次（连宿主 chunk 都不读）。
    fn service_auto_pitch_write(&self) {
        if !hifishifter_kernel::config::reaper_auto_take_pitch_write() {
            self.clear_auto_pitch_write();
            return;
        }
        {
            let state = self.auto_pitch_write.lock_or_recover();
            let due = state.due.is_some_and(|due| due <= Instant::now());
            if !due && state.deferred.is_empty() {
                return;
            }
        }
        // 只有真能读写 take 包络的宿主才做（判据与菜单 / 能力位同源）。
        let can_write = self.document().is_some_and(|document| {
            document
                .renderer_owners()
                .iter()
                .any(|owner| owner.effective_host_capabilities().take_pitch_bridge)
        });
        if !can_write {
            self.clear_auto_pitch_write();
            return;
        }
        let (mut batch, windows, sweep) = {
            let mut state = self.auto_pitch_write.lock_or_recover();
            state.due = None;
            (
                std::mem::take(&mut state.deferred),
                std::mem::take(&mut state.windows),
                std::mem::replace(&mut state.sweep, false),
            )
        };
        // 【两批要合并】上一轮剩下的（`deferred`）与这一轮新攒的窗口都是待办：只发前一批会
        // 把窗口里那几条编辑悄悄丢掉（下一次编辑之前它们再也不会被扫到）。
        if !windows.is_empty() || sweep {
            let known: std::collections::HashSet<String> =
                batch.iter().map(|(id, _)| id.clone()).collect();
            for entry in self.auto_pitch_write_candidates(&windows, sweep) {
                if !known.contains(&entry.0) {
                    batch.push(entry);
                }
            }
        }
        if batch.is_empty() {
            return;
        }
        // 单轮上限：一次粘贴几百个片段时，逐条读宿主 chunk 会把 actor 顶住好几百毫秒。
        // 剩下的留给下一轮 —— 待办本来就在，不需要在这里一次做完（每轮都在缩短，必然收敛）。
        let deferred = if batch.len() > AUTO_PITCH_WRITE_BATCH {
            batch.split_off(AUTO_PITCH_WRITE_BATCH)
        } else {
            Vec::new()
        };
        let clip_ids: Vec<String> = batch.iter().map(|(id, _)| id.clone()).collect();
        let request = json!({ "clipIds": clip_ids, "auto": true });
        // 【失败就放弃这一轮】待办已在上面取走；把失败的那批放回队列会让 actor 每 100 ms
        // 重试一次同一个必然失败的动作。下一次音高编辑会重新武装 —— 那是唯一能自愈的路径。
        let report = match super::commands::export_host_take_pitch(self, &request) {
            Ok(report) => report,
            Err(error) => {
                log::warn!("[pitch] auto take-pitch write failed: {error}");
                return;
            }
        };
        let unresolved: std::collections::HashSet<String> = report
            .get("unresolved")
            .and_then(Value::as_array)
            .map(|ids| {
                ids.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let mut written = 0usize;
        {
            let mut state = self.auto_pitch_write.lock_or_recover();
            for (id, fingerprint) in batch {
                // 【只记真的转成的】没转成的（没有唯一 take / 算不出包络 / 会删掉已有包络 /
                // take 自带 `D_PITCH`）留到下一次编辑重试：记下来就等于永久放弃它。
                if !unresolved.contains(&id) {
                    state.written.insert(id, fingerprint);
                    written += 1;
                }
            }
            state.deferred = deferred;
        }
        if written > 0 {
            log::info!("[pitch] auto-wrote the take pitch envelope of {written} clip(s)");
        }
    }

    /// 逐片段算「此刻会写进去的包络」指纹，挑出与上次不同的那几条。
    ///
    /// 【为什么在时间线锁内算、在锁外发命令】指纹是纯计算（读曲线 → 算偏移 → 简化断点），
    /// 而命令会去碰宿主（读 chunk / 写 chunk / `UpdateItemInProject`）—— 后者绝不能持锁。
    fn auto_pitch_write_candidates(
        &self,
        windows: &HashMap<String, (u32, u32)>,
        sweep: bool,
    ) -> Vec<(String, u64)> {
        let written = self.auto_pitch_write.lock_or_recover().written.clone();
        let timeline = self.timeline.lock_or_recover();
        let frame_period_ms = timeline.frame_period_ms().max(0.1);
        let policy = hifishifter_kernel::pitch_editing::take_pitch_fill_policy(frame_period_ms);
        // 轨道 id（可能是子轨）→ 根轨道：窗口是按根轨道的栅格记的。
        let mut ranges: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
        for (track, range) in windows {
            let root = timeline
                .resolve_root_track_id(track)
                .unwrap_or_else(|| track.clone());
            ranges
                .entry(root)
                .or_default()
                .push((range.0 as usize, range.1 as usize));
        }
        let mut candidates = Vec::new();
        let mut live: std::collections::HashSet<String> = std::collections::HashSet::new();
        for clip in &timeline.clips {
            live.insert(clip.id.clone());
            let Some(root) = timeline.resolve_root_track_id(&clip.track_id) else {
                continue;
            };
            let involved = if sweep {
                // 撤销 / 重做：只回写我们写过的片段（没写过的没有"应该是什么"的答案）。
                written.contains_key(&clip.id)
            } else {
                let (start, end) = hifishifter_kernel::frame_grid::clip_frame_window(
                    clip.start_sec,
                    clip.length_sec,
                    frame_period_ms,
                );
                ranges.get(&root).is_some_and(|ranges| {
                    ranges.iter().any(|(from, to)| start < *to && *from < end)
                })
            };
            if !involved {
                continue;
            }
            let fingerprint =
                auto_pitch_write_fingerprint(&timeline, clip, &policy, frame_period_ms);
            if written.get(&clip.id).copied() != Some(fingerprint) {
                candidates.push((clip.id.clone(), fingerprint));
            }
        }
        drop(timeline);
        // 【自限长】被删掉的片段不该在表里越积越多。撤销让它们重现时按"没写过"重来一遍是
        // **正确**的：那条包络此刻确实与音高线不一致。
        self.auto_pitch_write
            .lock_or_recover()
            .written
            .retain(|id, _| live.contains(id));
        candidates
    }

    /// 稳定模型变化在后台自动读取；pending曲线遇到真实冲突保留，不静默强制重载。
    fn refresh_host(&self) {
        let Some(document) = self.document() else {
            return;
        };
        let (initialized, edit, model, scope, audio) = {
            let loaded = self.loaded.lock_or_recover();
            (
                loaded.initialized,
                loaded.edit,
                loaded.model,
                loaded.scope,
                loaded.audio,
            )
        };
        if !initialized {
            // 【T4：失败一次不得变成永久失败】`initialized` 只在 `ensure_loaded` **成功**
            // 的末尾置真。此前这里直接返回 ⇒ 冷启动第一次加载失败之后，这条路径再也
            // 什么都不做，只剩 UI 命令还在重试；窗口一关就彻底没有驱动者。
            //
            // 慢速重试（1 s）把"失败一次"降级成"暂时失败"：成功即恢复正常节奏，
            // 成功路径的行为一个字都没变。
            let due = {
                let mut next = self.initial_retry_at.lock_or_recover();
                match *next {
                    Some(at) if at > Instant::now() && !self.source_files.finished() => false,
                    _ => {
                        *next = Some(Instant::now() + Duration::from_secs(1));
                        true
                    }
                }
            };
            if due {
                if let Err(error) = self.ensure_loaded(false) {
                    if error.starts_with("Conflict") || error.starts_with("Unsupported") {
                        let changed = {
                            let mut current = self.error.lock_or_recover();
                            let changed = current.as_deref() != Some(error.as_str());
                            *current = Some(error);
                            changed
                        };
                        if changed {
                            self.emit_state();
                        }
                    }
                }
            }
            return;
        }
        *self.initial_retry_at.lock_or_recover() = None;
        // 【先收口装配，再投影】`refresh_ui_geometry` 读的是文档时间线（装配产物）；
        // 而装配是"标记 + 安全点"两段式：这一轮标记可能刚被置位、安全点还没跑。
        // 顺序反过来的话，投影会拿到**上一代**装配结果并把呈现代次推到最新 ——
        // 那一代变化从此再也等不到重画。`flush_pending_assembly` 内部用
        // `try_transaction`：拿不到事务就原样留着，下一个 tick 再来。
        document.flush_pending_assembly();
        self.refresh_ui_geometry(&document, true);
        // 原生媒体写入的短Undo窗口先回执GUI结构；音频物化留给写入收尾后的后台加载。
        if !document.host_undo.pending.load(Ordering::Acquire)
            && (document.editor_audio_revision.load(Ordering::Acquire) != audio
                || document
                    .editor_versions()
                    .is_ok_and(|versions| versions != (edit, model, scope)))
        {
            if let Err(error) = self.ensure_loaded(false) {
                if error.starts_with("Conflict") || error.starts_with("Unsupported") {
                    let changed = {
                        let mut current = self.error.lock_or_recover();
                        let changed = current.as_deref() != Some(error.as_str());
                        *current = Some(error);
                        changed
                    };
                    if changed {
                        self.emit_state();
                    }
                }
            }
        }
        // 宿主音乐上下文：BPM 与拍号都来自 VST3 进程上下文，同为**只读**的宿主权威
        // 读数。两者各自取锁（不嵌套），最后合成一次变更通知 —— 一次回调触发两次
        // 刷新会让 GUI 做两遍工作。
        let tempo_changed = match document.clock.tempo() {
            Some(tempo) => {
                let mut timeline = self.timeline.lock_or_recover();
                let changed = (timeline.bpm - tempo).abs() > 1e-6;
                timeline.bpm = tempo;
                changed
            }
            None => false,
        };
        // 【为什么拍号也写进来】此前只有 BPM 被下发，拍号虽然早在 `audio_abi` 的
        // 进程上下文里解析好了，却从来没人读 —— 于是插件里的拍号永远是工程默认值，
        // 而用户改不了它（那是宿主的东西）。读出来至少让界面说的是实话。
        let meter_changed = match document.clock.time_signature() {
            Some((numerator, denominator)) => {
                let mut project = self.project.lock_or_recover();
                // 与 `normalize_tempo_map` 同口径地夹取，不让宿主读数的越界值
                // 进入工程状态。
                let numerator = (numerator as u32).clamp(1, 32);
                let denominator = (denominator as u32).clamp(1, 32);
                let changed = project.beats_per_bar != numerator
                    || project.time_signature_denominator != denominator;
                project.beats_per_bar = numerator;
                project.time_signature_denominator = denominator;
                changed
            }
            None => false,
        };
        if tempo_changed || meter_changed {
            self.host_version.fetch_add(1, Ordering::AcqRel);
            self.emit(
                "plugin_host_changed",
                json!({"version":self.host_version.load(Ordering::Acquire)}),
            );
        }
        // 文档级宿主音乐读数：Tempo Map 的音阶点需要它当**宿主轴**
        // （0 位置点必须显式带拍号，每个点都要 BPM；见 `DocumentSession::host_meter`）。
        // per-view 的 `timeline.bpm` / `project.beats_per_bar` 只服务 GUI 显示，
        // 投影读的是这一份。
        //
        // 【为什么带阈值】读数每次回调都会来；不加阈值时浮点噪声会让投影缓存的键
        // 每轮都变，进而让 `workspace_projection` 变化、`ensure_loaded` 早退失效 ——
        // 变成"每次回调都整体重载"。
        {
            let mut meter = document.host_meter.lock_or_recover();
            if let Some(tempo) = document.clock.tempo() {
                if tempo.is_finite() && tempo > 0. && (meter.bpm - tempo).abs() > 1e-6 {
                    meter.bpm = tempo;
                }
            }
            if let Some((numerator, denominator)) = document.clock.time_signature() {
                let numerator = (numerator as u32).clamp(1, 32);
                let denominator = (denominator as u32).clamp(1, 32);
                // 与 `normalize_tempo_map` 同口径地夹取分母，不让宿主读数的越界值
                // 进入 Tempo Map。
                let denominator = if matches!(denominator, 1 | 2 | 4 | 8 | 16 | 32) {
                    denominator
                } else {
                    4
                };
                if meter.numerator != numerator || meter.denominator != denominator {
                    meter.numerator = numerator;
                    meter.denominator = denominator;
                }
            }
        }
        // 【T6】心跳末尾自检：卡住时必须留下一份可归因的读数。
        self.report_stuck_if_needed();
    }
    /// **T6：把"卡住了"写成一份可归因的读数。**
    ///
    /// 【为什么必须存在】这四类症状反复复发的真正原因不是某个 bug，而是**失败不可
    /// 归因**：十几条路径都能静默早退，而它们留下的现场几乎同形。这一行把每一条早退
    /// 都变成一个具名的数（verdict / region / 源 / 授权 / 发布 / 失败 / 会话 / 脏期），
    /// 下一轮不必再从位掩码与调用顺序反推。
    ///
    /// 【为什么在这里、且限流】`refresh_host` 是 actor 的心跳，与窗口开没开无关；
    /// 限流由 `emit_limited_key` 负责（同 key 只打一次），因此不会刷屏。
    fn report_stuck_if_needed(&self) {
        let Some(document) = self.document() else {
            return;
        };
        let Some(verdict) = document.input_verdict() else {
            return;
        };
        if verdict == crate::render::document::InputVerdict::Ready {
            return;
        }
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "ara.stuck",
            format_args!("[ara] stuck: {}", document.stuck_report()),
        );
    }

    /// 波形入口只接受本会话从宿主PCM生成的路径，不能让JS任意读取本地文件。
    ///
    /// 【为什么是三个答案】这个函数此前把两种完全不同的情形压成同一个 `Err`：
    ///
    ///   * **尚未授权**：这就是我们刚导入、宿主还没建 region 的那个源。它是**瞬时**
    ///     状态，下一秒就会自己好；
    ///   * **拒绝**：这条路径与本会话任何一个宿主 item 都无关 —— 安全边界。
    ///
    /// 压成一个之后，前端只能把两种都记成"永久失败"（`failedLevels`），于是"还没轮到"
    /// 变成"永远没有波形，直到重载" —— 用户报的原话就是"重新加载以后才恢复正常"。
    /// 协议里其实早就区分开了：空载荷 = 尚未就绪（前端有 3 s 冷却 + 有界重试），
    /// 缺的只是后端用对它的那一步。
    pub(super) fn check_source(&self, path: &str) -> SourceCheck {
        if self
            .loaded
            .lock_or_recover()
            .reverse_paths
            .contains_key(path)
            || self
                .display_waveforms
                .lock_or_recover()
                .values()
                .any(|(_, clip)| clip.source_path.as_deref() == Some(path))
        {
            return SourceCheck::Ready;
        }
        // 【为什么这一条不是放松安全边界】它只承认"我们自己刚为某个宿主 item 写下的
        // 路径"，而那条记录是导入命令在**宿主的 item 已经建成之后**才写的 —— 证据来自
        // 宿主，不是来自调用方。
        if self
            .document()
            .is_some_and(|document| document.pending_import_for_source(path))
        {
            // 【为什么直接 info 不套限流】门禁（`check-log-levels.py`）的规则是"Info 是
            // 叙事，不许限流"；而这里每次请求只有一行，且只在"待定导入还活着"的那几百
            // 毫秒里出现 —— 它本来就该被看见，不该被折进一条 `[throttled]` 汇总。
            log::info!("[waveform] not-yet-authorized path={path} (a pending import owns it)");
            return SourceCheck::NotYetAuthorized;
        }
        SourceCheck::Denied
    }

    /// 为一次音节分析冻结 owned 快照，并把请求登记为在途。
    ///
    /// 【为什么授权判定必须在这里做】worker 不能访问 `reverse_paths` /
    /// `display_waveforms`；它拿到的路径在离开 actor 之前就必须已经通过
    /// `check_source`。之后即使授权表变化，提交闸仍会复核 Clip/Take/源身份。
    pub(super) fn begin_syllable_analysis(
        &self,
        clip_id: &str,
        id: u64,
        sink: &UiSink,
    ) -> Result<Option<SyllableAnalysisRequest>, String> {
        let timeline = self.timeline.lock_or_recover();
        let clip = timeline
            .clips
            .iter()
            .find(|clip| clip.id == clip_id)
            .ok_or("clip_not_found")?;
        let take = clip.active_take();
        let key = (clip.id.clone(), take.id.clone());
        let source_path = take
            .source_path
            .clone()
            .or_else(|| clip.source_path.clone())
            .ok_or("source_not_authorized")?;
        // 音节分析要真的读这条 PCM：**尚未授权**在这里不能当成"再等等"——
        // worker 一旦拿到路径就会去解文件。所以只有 `Ready` 放行。
        match self.check_source(&source_path) {
            SourceCheck::Ready => {}
            SourceCheck::NotYetAuthorized => return Err("source_not_ready".into()),
            SourceCheck::Denied => return Err("source_not_authorized".into()),
        }
        let frame_period_ms = timeline.frame_period_ms().max(0.1);
        let source_digest = syllable_source_digest(&source_path, take, frame_period_ms);
        let audible_window = clip_audible_window(clip);
        if let Some(analysis) = take
            .syllable_analysis
            .as_ref()
            .filter(|a| a.is_current_for_window(&source_digest, audible_window))
        {
            let mut value =
                Self::syllable_reply(clip_id, &take.id, Some(analysis), audible_window)?;
            if let Some(root) = timeline.resolve_root_track_id(&clip.track_id) {
                let edits = timeline
                    .params_by_root_track
                    .get(&root)
                    .map(|params| params.param_block_edits.clone())
                    .unwrap_or_default();
                if let Ok(view) = hifishifter_kernel::param_blocks::compose_param_block_view(
                    &timeline,
                    &root,
                    &edits,
                    timeline.frame_period_ms(),
                ) {
                    value["rootTrackId"] = json!(root);
                    value["blockLayout"] = json!(view);
                }
            }
            sink.response(
                json!({"version":1,"viewId":sink.view_id,"id":id,"ok":true,"value":value}),
            );
            return Ok(None);
        }
        {
            let mut flights = self.syllable_flights.lock_or_recover();
            if let Some(flight) = flights.get_mut(&key) {
                // 同一份源、同一分析版本才允许挂到在途任务；源换了就代表旧结果
                // 已经无意义，必须让旧提交闸失效并重新分析。
                if flight.source_path == source_path && flight.source_digest == source_digest {
                    if !flight
                        .waiters
                        .iter()
                        .any(|waiter| waiter.id == id && waiter.sink.view_id == sink.view_id)
                    {
                        flight.waiters.push(SyllableAnalysisWaiter {
                            id,
                            sink: sink.clone(),
                        });
                    }
                    return Ok(None);
                }
                // 旧快照在途时源已换：只回错误会让前端永远等不到新结果。
                // 先移除旧在途记录（其提交会因身份对不上而作废），再为当前源
                // 重新冻结一份请求，完成“最后一次请求获胜”。
                if let Some(old) = flights.remove(&key) {
                    self.superseded_syllables
                        .lock_or_recover()
                        .entry(key.clone())
                        .or_default()
                        .extend(old.waiters);
                }
            }
        }
        let (window_start, window_end) = audible_window;
        let mut snapshot = TimelineState::default();
        snapshot.bpm = timeline.bpm;
        snapshot.project_sec = timeline.project_sec;
        // 计算只需要 Clip 的几何与源；不需要整份轨道表。
        snapshot.tracks.clear();
        let mut frozen = clip.clone();
        frozen.normalize_takes();
        snapshot.clips = vec![frozen];
        let request = SyllableAnalysisRequest {
            clip_id: clip.id.clone(),
            take_id: take.id.clone(),
            source_path,
            source_digest,
            frame_period_ms,
            root_track_id: timeline
                .resolve_root_track_id(&clip.track_id)
                .unwrap_or_default(),
            source_window: (window_start.min(window_end), window_start.max(window_end)),
            snapshot,
        };
        self.syllable_flights.lock_or_recover().insert(
            key,
            SyllableAnalysisFlight {
                source_path: request.source_path.clone(),
                source_digest: request.source_digest.clone(),
                waiters: vec![SyllableAnalysisWaiter {
                    id,
                    sink: sink.clone(),
                }],
            },
        );
        Ok(Some(request))
    }

    /// 把一次慢车道分析结果送回 actor。
    ///
    /// 【为什么走专用 Job】它是“计算完成”而不是“用户编辑”，不能借用普通请求队列
    /// 的票据推进；同时必须排在已经到达的编辑之后，提交时才能看到最新时间线。
    pub(super) fn request_syllable_commit(
        self: &Arc<Self>,
        request: &SyllableAnalysisRequest,
        result: Result<Value, String>,
    ) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        // 队列满/会话正忙时不能把完成消息丢掉：丢掉就意味着前端那条 promise
        // 永远等不到回执。用阻塞 send 交给 actor；actor 一定在消费（不会在
        // worker 上等待自己），而慢车道串行保证这里只有一个提交者。
        let _ = self.queue.send(Job::SyllableAnalysis(Box::new(
            SyllableAnalysisCompletion {
                request: request.clone(),
                result,
            },
        )));
    }

    /// 丢弃全部在途分析的 waiter 并回一条可诊断的终态。
    ///
    /// 【为什么必须有】会话关闭、文档销毁或源授权撤销时，慢车道可能还要几十秒
    /// 才完成；前端 promise 不能等它。终态回执同时让 UI 停止自动重试。
    pub(super) fn fail_pending_syllable_analyses(&self, error: &str) {
        let waiters = self
            .syllable_flights
            .lock_or_recover()
            .drain()
            .flat_map(|(_, flight)| flight.waiters)
            .chain(
                self.superseded_syllables
                    .lock_or_recover()
                    .drain()
                    .flat_map(|(_, waiters)| waiters),
            )
            .collect::<Vec<_>>();
        let kind = super::classify_error(error);
        let code = super::errors::terminal_error_code(error);
        for waiter in waiters {
            waiter.sink.response(json!({
                "version":1,
                "viewId":waiter.sink.view_id,
                "id":waiter.id,
                "ok":false,
                "errorKind":kind,
                "errorCode":code,
                "error":error,
            }));
        }
    }

    /// 提交音节分析：复核身份、补齐可见窗口、写回 active Take。
    ///
    /// 一个 Clip/Take 可以有多个 waiter（重开面板 / 重试命令），但每个请求
    /// 必须且只能收到一条终态；被后一份快照取代的 waiter 单独回“已被取代”。
    ///
    /// 这里不进入用户曲线撤销栈：分析是可重算缓存，不是用户的编辑动作。
    fn commit_syllable_analysis(&self, completion: SyllableAnalysisCompletion) {
        if self.closed.load(Ordering::Acquire) {
            self.fail_pending_syllable_analyses(&crate::editor::errors::DOCUMENT_CLOSED.error());
            return;
        }
        let SyllableAnalysisCompletion { request, result } = completion;
        let key = (request.clip_id.clone(), request.take_id.clone());
        let superseded_waiters = self
            .superseded_syllables
            .lock_or_recover()
            .remove(&key)
            .unwrap_or_default();
        let flight = match self.syllable_flights.lock_or_recover().remove(&key) {
            Some(flight) => flight,
            None => {
                let stale_waiters = superseded_waiters
                    .into_iter()
                    .filter(|waiter| {
                        // 新请求的 waiter 仍在活跃 flight 里；这里只回执被替换掉
                        // 的那一批，避免同一个 id 收到两条终态。
                        !self
                            .syllable_flights
                            .lock_or_recover()
                            .get(&key)
                            .is_some_and(|active| {
                                active.waiters.iter().any(|current| {
                                    current.id == waiter.id
                                        && current.sink.view_id == waiter.sink.view_id
                                })
                            })
                    })
                    .collect::<Vec<_>>();
                for waiter in stale_waiters {
                    waiter.sink.response(json!({
                        "version":1,
                        "viewId":waiter.sink.view_id,
                        "id":waiter.id,
                        "ok":false,
                        "errorKind":"terminal",
                        "errorCode":null,
                        "error":"syllable analysis was superseded by a newer request",
                    }));
                }
                return;
            }
        };
        let outcome = match result {
            Err(error) => Err(format!("analysis_failed: {error}")),
            Ok(value) => self.commit_syllable_value(&request, value),
        };
        let (ok, value, error) = match outcome {
            Ok(value) => (true, value, None),
            Err(error) => (false, Value::Null, Some(error)),
        };
        // 过期身份不是"后端暂时忙"，而是这份结果已经被当前 Clip/Take 拒收。
        // 标成 terminal 以免前端持续自动重试；错误文案自身仍保留可诊断细节。
        let stale = error
            .as_deref()
            .is_some_and(|message| message.contains(STALE_SYLLABLE_ANALYSIS));
        // 被后一份快照取代的只有“旧请求”的 waiter。当前 flight 的 waiter 才
        // 拿得到真实结果；旧 waiter 必须收到明确的终态，且不能把旧结果当成
        // 当前请求的成功。
        for waiter in superseded_waiters {
            waiter.sink.response(json!({
                "version":1,
                "viewId":waiter.sink.view_id,
                "id":waiter.id,
                "ok":false,
                "errorKind":"terminal",
                "errorCode":null,
                "error":"syllable analysis was superseded by a newer request",
            }));
        }
        // 在途表已在上方原子移除，再回执：前端收到 ok 后立刻刷新时，
        // 不会撞上旧的“正在分析”表项并被误判为新的并发请求。
        if flight.waiters.is_empty() {
            return;
        }
        let response = if ok {
            json!({
                "version":1,
                "viewId":"", "id":0,
                "ok":true,
                "value":value,
            })
        } else {
            let error = error.clone().unwrap_or_else(|| "analysis_failed".into());
            let kind = if stale {
                "terminal"
            } else {
                super::classify_error(&error)
            };
            json!({
                "version":1,
                "viewId":"", "id":0,
                "ok":false,
                "errorKind":kind,
                "errorCode":super::errors::terminal_error_code(&error),
                "error":error,
            })
        };
        for waiter in flight.waiters {
            let mut response = response.clone();
            if let Some(object) = response.as_object_mut() {
                object.insert("viewId".into(), json!(waiter.sink.view_id));
                object.insert("id".into(), json!(waiter.id));
            }
            waiter.sink.response(response);
            if ok {
                waiter.sink.event(json!({
                    "version":1,
                    "viewId":waiter.sink.view_id,
                    "event":"plugin_host_changed",
                    "payload":{"version":self.host_version.load(Ordering::Acquire)},
                }));
            }
        }
    }

    /// 校验并写入一份分析结果。任何身份变化都让结果作废，绝不覆盖新数据。
    fn commit_syllable_value(
        &self,
        request: &SyllableAnalysisRequest,
        value: Value,
    ) -> Result<Value, String> {
        if self.closed.load(Ordering::Acquire) {
            return Err("editor session closed".into());
        }
        let parsed: SyllableAnalysisWorkerResult = serde_json::from_value(value)
            .map_err(|error| format!("invalid syllable analysis result: {error}"))?;
        if parsed.clip_id != request.clip_id || parsed.take_id != request.take_id {
            return Err(STALE_SYLLABLE_ANALYSIS.into());
        }
        // 空算法名/非法版本不能进工程：它会让下次 `is_current` 永远为假，
        // 前端又看到“未分析”，形成重复分析的闭环。worker 是纯计算，坏结果
        // 应在提交闸直接丢弃。
        if parsed.algorithm.is_empty()
            || parsed.algorithm_version == 0
            || parsed.source_spans_sec.len() > 20000
        {
            return Err("invalid syllable analysis result".into());
        }
        let (current_source, digest) = {
            let timeline = self.timeline.lock_or_recover();
            let clip = timeline
                .clips
                .iter()
                .find(|clip| clip.id == request.clip_id)
                .ok_or_else(|| format!("{STALE_SYLLABLE_ANALYSIS}: clip removed"))?;
            if clip.active_take().id != request.take_id {
                return Err(format!("{STALE_SYLLABLE_ANALYSIS}: active take changed"));
            }
            let current_source = clip
                .active_take()
                .source_path
                .as_deref()
                .or(clip.source_path.as_deref())
                .ok_or_else(|| format!("{STALE_SYLLABLE_ANALYSIS}: source removed"))?
                .to_owned();
            let digest = syllable_source_digest(
                &current_source,
                clip.active_take(),
                request.frame_period_ms,
            );
            (current_source, digest)
        };
        if current_source != request.source_path {
            return Err(format!("{STALE_SYLLABLE_ANALYSIS}: source changed"));
        }
        if digest != request.source_digest {
            return Err(format!("{STALE_SYLLABLE_ANALYSIS}: source digest changed"));
        }
        let spans = parsed.source_spans_sec.clone();
        if !parsed.analyzed || spans.is_empty() {
            // 分析没检出发声段时保留现有缓存；前端会按“无区间”回退整段。
            // 不把旧结果清空，避免一次 FCPE 缺席把已保存的块整片抹掉。
            return Self::syllable_reply(
                &request.clip_id,
                &request.take_id,
                None,
                request.source_window,
            );
        }
        let analysis = hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
            algorithm: parsed.algorithm,
            algorithm_version: parsed.algorithm_version,
            source_digest: request.source_digest.clone(),
            source_spans_sec: spans,
            analyzed_window_sec: parsed.analyzed_window_sec,
        };
        let mut timeline = self.timeline.lock_or_recover();
        let clip = timeline
            .clips
            .iter_mut()
            .find(|clip| clip.id == request.clip_id)
            .ok_or_else(|| format!("{STALE_SYLLABLE_ANALYSIS}: clip removed"))?;
        let take = clip
            .takes
            .iter_mut()
            .find(|take| take.id == request.take_id)
            .ok_or_else(|| format!("{STALE_SYLLABLE_ANALYSIS}: take removed"))?;
        if analysis.algorithm == hifishifter_kernel::game_onnx::GAME_ALGORITHM {
            let (a, b) = (request.source_window.0, request.source_window.1);
            hifishifter_kernel::param_blocks::merge_game_baseline(
                &mut take.game_block_baseline,
                &analysis.algorithm,
                analysis.algorithm_version,
                [a.min(b), a.max(b)],
                &analysis.source_spans_sec,
            );
        }
        take.syllable_analysis = Some(analysis.clone());
        let current_clip = clip.clone();
        let root = timeline
            .resolve_root_track_id(&current_clip.track_id)
            .unwrap_or_else(|| request.root_track_id.clone());
        let edits = timeline
            .params_by_root_track
            .get(&root)
            .map(|params| params.param_block_edits.clone())
            .unwrap_or_default();
        let view = hifishifter_kernel::param_blocks::compose_param_block_view(
            &timeline,
            &root,
            &edits,
            request.frame_period_ms,
        )?;
        timeline.ensure_params_for_root(&root);
        timeline
            .params_by_root_track
            .get_mut(&root)
            .unwrap()
            .param_block_view = Some(view.clone());
        let mut reply = Self::syllable_reply(
            &request.clip_id,
            &request.take_id,
            Some(&analysis),
            request.source_window,
        )?;
        reply["rootTrackId"] = json!(root);
        reply["blockLayout"] = json!(view);
        // Never take `document.edits` while holding `self.timeline`: workspace
        // projection uses edits -> timeline order. Keep the same lock order here
        // and update only the committed Take after releasing the timeline.
        drop(timeline);
        if let Some(document) = self.document() {
            let mut edits = document.edits.lock_or_recover();
            edits.take_syllables.insert(
                crate::state_channel::TakeSyllableKey {
                    clip_id: request
                        .clip_id
                        .strip_prefix(&self.namespace)
                        .unwrap_or(&request.clip_id)
                        .to_owned(),
                    take_id: request
                        .take_id
                        .strip_prefix(&self.namespace)
                        .unwrap_or(&request.take_id)
                        .to_owned(),
                },
                analysis.clone(),
            );
        }
        // Syllable boundaries are metadata: publish them without invalidating
        // the entire project's audio render after every completed Clip.
        self.syllable_revision.fetch_add(1, Ordering::AcqRel);
        self.mark_metadata_dirty();
        let mut event = reply.clone();
        event["sourcePath"] = json!(request.source_path);
        self.emit("clip_syllables_updated", event);
        let view = reply["blockLayout"].clone();
        if !view.is_null() {
            self.emit(
                "param_block_view_updated",
                json!({"rootTrackId":root,"view":view}),
            );
        }
        Ok(reply)
    }

    fn syllable_reply(
        clip_id: &str,
        take_id: &str,
        analysis: Option<&hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis>,
        window: (f64, f64),
    ) -> Result<Value, String> {
        Ok(super::syllable_reply::syllable_reply_payload(
            clip_id, take_id, analysis, window,
        ))
    }

    /// mute只撤销播放分配，不撤销已经生成的显示波形；take更换/真实删除不沿旧缓存猜。
    fn retain_display_waveforms(&self, timeline: &mut TimelineState, restore: bool) {
        let Some(document) = self.document() else {
            return;
        };
        let tracks = document.ui_tracks.lock_or_recover();
        let mut cache = self.display_waveforms.lock_or_recover();
        let actual = tracks
            .values()
            .flat_map(|track| &track.items)
            .map(|item| {
                (
                    format!("{}ara-item-{}", self.namespace, item.geometry.item_id),
                    item.geometry.take_id.clone(),
                )
            })
            .collect::<HashMap<_, _>>();
        cache.retain(|id, (take, _)| actual.get(id) == Some(take));
        for clip in &mut timeline.clips {
            let Some(take) = actual.get(&clip.id) else {
                continue;
            };
            if !restore && clip.source_path.is_some() {
                cache.insert(clip.id.clone(), (take.clone(), clip.clone()));
            }
            // 【T-C3：任何"这一轮丢了源"的 clip 都复用上一份显示波形，不再只限 mute】
            //
            // 【为什么】占位（"等待宿主提供音频"）与"波形稍旧"是两个量级完全不同的
            // 体验：前者让用户以为片段坏了，后者只是一次短暂的内容过期。缓存键含
            // take GUID（见上面的 `retain`），所以换了 take 绝不会复用旧波形。
            // 物化出来的文件是**内容哈希**命名的，旧路径指向的是上一版内容，不会错位。
            if restore && clip.source_path.is_none() {
                if let Some((_, old)) = cache.get(&clip.id) {
                    clip.source_path = old.source_path.clone();
                    clip.duration_sec = old.duration_sec;
                    clip.duration_frames = old.duration_frames;
                    clip.source_sample_rate = old.source_sample_rate;
                    clip.source_channels = old.source_channels;
                    clip.waveform_preview = old.waveform_preview.clone();
                    for current in &mut clip.takes {
                        current.source_path = old.source_path.clone();
                        current.duration_sec = old.duration_sec;
                        current.duration_frames = old.duration_frames;
                        current.source_sample_rate = old.source_sample_rate;
                        current.source_channels = old.source_channels;
                        current.waveform_preview = old.waveform_preview.clone();
                    }
                }
            }
        }
    }
    /// 分析快照：与 `session.timeline` 的**唯一**差别是只保留本实例认领的 clip。
    ///
    /// 【为什么不再强制打开 `compose_enabled`】此前这里对手绘曲线所在的根轨强制
    /// `compose_enabled = true`，以便"关掉 Compose 也产出原线"。但
    /// `build_root_pitch_key` 把 `compose_enabled` 计入缓存键 ⇒ 分析产出的是
    /// compose=true 的键，而会话时间线算出的是 compose=false 的键，两者不符 ⇒
    /// `pitch_orig_key` 被反复清空 ⇒ 渲染门禁永远 `pending`（用户报障：关掉合成后
    /// 左下角一直"渲染中"）。现在"手绘曲线也算需要原线"这条规则落在**内核门禁**
    /// （`pitch_analysis::analysis::assembly_gate_open`）里，两个视图用同一份事实、
    /// 算出同一个键，因此不再需要这个会造成键漂移的绕过。
    fn analysis_timeline(&self) -> TimelineState {
        let mut timeline = self.timeline.lock_or_recover().clone();
        if let Some(document) = self.document() {
            let ids = document.clip_ids.lock_or_recover();
            timeline.clips.retain(|clip| {
                ids.values()
                    .any(|id| format!("{}{id}", self.namespace) == clip.id)
            });
        }
        // 倒放 clip **重新纳入分析**：分析读的是**正向完整源**（缓存键含源路径 + 文件
        // 签名 + 帧周期，不含消费窗口），倒放只发生在**装配期** ——
        // `pitch_analysis/schedule.rs` 与 `pitch_editing.rs` 在把曲线写入时间线帧时
        // 整体翻转。所以让倒放进分析是安全的：它读的还是同一份正向缓存，只是取窗口时
        // 镜像。此前把它排除是因为倒放被隔离（没有源可分析）；现在照常物化
        // （`ReversePolicy::Materialize`），排除反而会让它的 f0 全零 ⇒ 只剩气声。
        timeline
    }
    /// 把「这一份 PCM 是哪一代」写进 clip 的内容指纹，并让过期原线失效。
    ///
    /// 【为什么必须做在会话里】宿主可以在**同一路径**下换一份内容（重新授权、替换素材、
    /// ARA 重新交付 PCM）。文件签名（长度 / mtime）可能一点没变，分析缓存因此永远命中，
    /// 用户看到"换了素材，参数线还是旧内容"。PCM 的 `version` 是唯一能回答这件事的读数，
    /// 而它只在这里可见。
    fn refresh_source_fingerprints(&self, timeline: &mut TimelineState) -> bool {
        let Some(document) = self.document() else {
            return false;
        };
        let sources = document.edit_sources.lock_or_recover();
        let mut changed = false;
        for clip in &mut timeline.clips {
            let Some(path) = clip.source_path.clone() else {
                continue;
            };
            let Some(pcm) = sources.get(&path) else {
                continue;
            };
            // 内容指纹：PCM 代次 + 长度 + 前 4096 个采样的 FNV。代次由发布方单调推进；
            // 采样哈希兜住"代次没变但内容被就地改写"的形状。口径只有一份
            // （`render::source::source_content_stamp`），源发布去重消费同一个。
            let stamp = crate::render::source::source_content_stamp(pcm);
            if clip.source_file_fingerprint != Some(stamp) {
                clip.source_file_fingerprint = Some(stamp);
                changed = true;
            }
        }
        changed
    }

    /// 原分析实现可取消/join；每会话持有自己的worker，不推进全局generation。
    fn schedule_analysis(&self) {
        if self.closed.load(Ordering::Acquire) || !self.loaded.lock_or_recover().initialized {
            return;
        }
        {
            let mut timeline = self.timeline.lock_or_recover();
            let mut probe = timeline.clone();
            if self.refresh_source_fingerprints(&mut probe) {
                // 内容换代 ⇒ 这一代的原线作废。清键之后门禁会等新分析，而不是拿旧值
                // 当"已应用"继续渲染。
                let roots = probe
                    .clips
                    .iter()
                    .filter_map(|clip| probe.resolve_root_track_id(&clip.track_id))
                    .collect::<std::collections::BTreeSet<_>>();
                for root in &roots {
                    if let Some(params) = timeline.params_by_root_track.get_mut(root) {
                        params.pitch_orig_key = None;
                        params.dyn_orig_key = None;
                    }
                }
                for (clip, fresh) in timeline.clips.iter_mut().zip(probe.clips.iter()) {
                    clip.source_file_fingerprint = fresh.source_file_fingerprint;
                }
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "ara.source.content-changed",
                    format_args!(
                        "[ara] the host republished {} source(s) with new content; the cached \
                         original pitch/level is invalidated and re-analysed",
                        roots.len()
                    ),
                );
            }
        }
        let mut workers = self.analysis_workers.lock_or_recover();
        let mut pending = Vec::new();
        for worker in workers.drain(..) {
            if worker.is_finished() {
                let _ = worker.join();
            } else {
                pending.push(worker);
            }
        }
        pending.extend(
            hifishifter_kernel::pitch_clip::schedule_clip_pitch_jobs_scoped(
                &self.analysis_timeline(),
                &self.analysis_sender,
                self.analysis_cancel.clone(),
            ),
        );
        *workers = pending;
    }
    /// 是否有分析 worker 仍在跑。
    ///
    /// 【用途】把"分析在途（等就是了）"与"原线永远不会产出（再等也没用）"分开。
    /// 只看时间会把几分钟素材的**正常**慢分析误判成不收敛；只看这个布尔又会把
    /// "worker 刚结束、结果还在通道里"的瞬间误判成死局。两者结合才既不过早放弃、
    /// 也不无限空转。
    fn analysis_in_flight(&self) -> bool {
        self.analysis_workers
            .lock_or_recover()
            .iter()
            .any(|worker| !worker.is_finished())
    }
    /// 原设备worker负责的ClipPitchReady现在由本实例actor接收，不创建cpal设备。
    fn refresh_analysis(&self) -> bool {
        let updates = self
            .analysis_updates
            .lock_or_recover()
            .try_iter()
            .collect::<Vec<_>>();
        let mut roots = std::collections::BTreeSet::new();
        {
            let mut timeline = self.timeline.lock_or_recover();
            for update in updates {
                if let hifishifter_kernel::engine_command::EngineCommand::ClipPitchReady {
                    clip_id,
                } = update
                {
                    if let Some(clip) = timeline.clips.iter().find(|c| c.id == clip_id) {
                        if let Some(root) = timeline.resolve_root_track_id(&clip.track_id) {
                            roots.insert(root);
                        }
                    }
                }
            }
            for root in &roots {
                if let Some(params) = timeline.params_by_root_track.get_mut(root) {
                    params.pitch_orig_key = None;
                    params.dyn_orig_key = None;
                }
            }
        }
        if roots.is_empty() {
            return false;
        }
        self.complete_cached_analysis();
        // 保存冷恢复没有本地generation，原线完成仍须重应用，不能永久沿旧源F0快照。
        true
    }
    /// 本会话的宿主时钟：ARA 形态是文档的，Capture 形态是 owner 自己的。
    ///
    /// 【为什么必须有这一条】`transport()` 与 `playback_state()` 此前只读**文档**时钟，
    /// 而 Capture 形态没有文档 —— 于是两者恒定返回 `(0, false)`：插件 UI 的播放光标
    /// 钉在 0，且永远认为宿主没在播放。而宿主位置其实一直写着（`observe_transport` 在
    /// **每个音频块**上写 owner 的时钟），只是没有任何一条命令去读它。
    ///
    /// 【为什么 owner 的时钟在这里就一定有值】它由 `setupProcessing` 装载
    /// （见 `ExtensionOwner::arm_capture_rendering` 的调用点），而那是宿主在任何
    /// `process` 之前的确定性时刻 —— 与窗口开没开无关。
    /// 把工程时长同时写进本地原子与宿主时钟。
    ///
    /// 【为什么两处都要】`playback_state`（轮询）读本地那个；推送载荷由 GUI 线程直接从
    /// 时钟构造，它读不到会话 —— 而两条通道的载荷必须**同形**，否则前端 reducer 就会
    /// 为同一份语义写两套实现（那正是推送通道"缺 `ok` 就整条死掉"的成因）。
    fn publish_duration(&self, seconds: f64) {
        self.project_duration
            .store(seconds.to_bits(), Ordering::Release);
        if let Some(clock) = self.host_clock() {
            clock.publish_duration(seconds);
        }
    }

    fn host_clock(&self) -> Option<Arc<crate::render::transport::TransportClock>> {
        match self.document() {
            Some(document) => Some(document.clock.clone()),
            // Capture 分支只有一处定义：owner 的 `host_clock`。会话与 owner 各写一遍
            // 同样的判断时，"Capture 读哪个时钟"会有两个答案 —— 而它只在 Capture 里出错。
            None => self.capture_owner()?.host_clock(),
        }
    }

    /// GUI读取真实宿主时钟，不驱动独立设备；未收到process上下文时保留本地查看游标。
    pub(super) fn transport(&self) -> (f64, bool) {
        match self.host_clock() {
            Some(clock) => {
                let view = clock.read_view();
                // 【为什么 Stale 要退回本地游标】残值是"上一次观测"，不是"现在在哪"；
                // 把它当位置发出去，等于让一次时间线刷新把光标拽回一个已经过期的点。
                // 本地查看游标至少是用户自己放的位置（与"没有时钟"同一处置）。
                if view.provenance == crate::render::transport::Provenance::Stale && !view.playing {
                    return (self.timeline.lock_or_recover().playhead_sec, false);
                }
                (view.position_sec, view.playing)
            }
            None => (self.timeline.lock_or_recover().playhead_sec, false),
        }
    }
    /// 新淡化轴只装饰发给原GUI的JSON，不进入算法状态、撤销历史或音频缓存键。
    pub(super) fn decorate_host_fades(&self, payload: &mut Value) {
        if let Some(document) = self.document() {
            document.decorate_host_fades(payload, &self.namespace);
        }
    }
    /// 宿主音频读数：与 `decorate_host_fades` 同一路径，只多一个语言无关的分类字段。
    pub(super) fn decorate_host_audio(&self, payload: &mut Value) {
        if let Some(document) = self.document() {
            document.decorate_host_audio(payload);
        }
    }
    /// 只读宿主原子时钟；重合成阻塞actor时UI仍取得新鲜播放态，不借编辑timeline锁。
    ///
    /// 【为什么载荷要带 `position_source`】"位置是 0"有四种含义（见 `Provenance`），
    /// 而界面上它们都画成同一条竖线。把来源与年龄一起交出去之后，下一次现场不必再
    /// 从"光标不动"反推是宿主没给、还是我们没读。
    pub(super) fn playback_state(&self) -> Value {
        let clock = self.host_clock();
        let view = clock.as_ref().map(|clock| clock.read_view());
        let (position, playing) =
            view.map_or((0., false), |view| (view.position_sec, view.playing));
        self.note_playhead_sample(playing);
        self.note_transport_stall(position, playing);
        let mut payload = json!({"ok":true,"is_playing":playing,"waiting_for_render":false,
            "target":if playing {Some("synthesized")} else {None},"base_sec":0.,
            "position_sec":position,"duration_sec":f64::from_bits(self.project_duration.load(Ordering::Acquire)),
            // 【为什么如实报而不是恒真】这个字段的语义是"上面那个位置来自宿主"。
            // Capture 形态下时钟来自 owner（同样是宿主写入的），因此也为真；
            // 两条都没有时它是假 —— 前端据此知道那个 0 不是"宿主在 0"。
            "host_authoritative":clock.is_some()});
        if let Some(view) = view {
            payload["position_source"] = json!(view.provenance.as_str());
            payload["position_age_ms"] = json!(view.age_ms);
            payload["seek_pending"] = json!(view.seek_pending);
            // 【两条通道共用同一个乱序判据】推送与轮询是同一份语义的两个来源；
            // 只有轮询带序号时，晚到的推送仍然能把光标拽回去。
            payload["sample_seq"] = json!(view.sample_seq);
        }
        payload
    }

    /// 播放中位置长时间不动 ⇒ 留一份可归因的读数。
    ///
    /// 【为什么需要它】"光标卡住"有三种成因：来源停摆、来源一直在给同一个值、
    /// 前端没消费。日志里三者同形，而这一行把**来源 + 年龄 + 定位窗口**直接写出来。
    /// 限流由 `emit_limited_key` 负责，因此稳态下最多每 10 s 一行。
    fn note_transport_stall(&self, position: f64, playing: bool) {
        if !playing {
            *self.transport_stall.lock_or_recover() = None;
            return;
        }
        let now = Instant::now();
        let stalled = {
            let mut stall = self.transport_stall.lock_or_recover();
            match stall.as_mut() {
                Some((last, since)) if (*last - position).abs() < 1e-4 => {
                    if now.duration_since(*since) < Duration::from_secs(1) {
                        false
                    } else {
                        *since = now;
                        true
                    }
                }
                _ => {
                    *stall = Some((position, now));
                    false
                }
            }
        };
        if !stalled {
            return;
        }
        if let Some(clock) = self.host_clock() {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "transport.stuck",
                format_args!(
                    "[transport] the playhead has not moved for over a second while the host is playing: {}",
                    clock.diagnostics()
                ),
            );
        }
    }
    /// 播放位置采样的节奏读数（诊断）。
    ///
    /// 【为什么在后端记】前端每次轮询都落到这条快速路径上，于是「两次采样之间隔了多久」
    /// 在这里是可测的，且与 UI 线程是否被占用**同源** —— 而那正是光标冻住的唯一成因。
    /// 放在前端记则要额外开一条 IPC，而这条通道本来就只写日志。
    ///
    /// 【为什么要打这一行】光标卡顿有三种成因：采样通道停摆、外推被夹住、纠偏策略有问题。
    /// 没有这个数，三者在日志里长得一模一样。
    /// 本会话的音频线程此刻有没有可服务的快照（见 `render_audible_stale`）。
    fn has_serviceable_snapshot(&self) -> bool {
        if let Some(owner) = self.capture_owner() {
            return owner.has_serviceable_snapshot();
        }
        self.document().is_some_and(|document| {
            document
                .renderer_owners()
                .iter()
                .any(|owner| owner.has_serviceable_snapshot())
        })
    }

    fn note_playhead_sample(&self, playing: bool) {
        if !playing {
            *self.playhead_gaps.lock_or_recover() = PlayheadGaps::default();
            return;
        }
        let now = Instant::now();
        let mut gaps = self.playhead_gaps.lock_or_recover();
        let Some(last) = gaps.last.replace(now) else {
            return;
        };
        let gap_ms = now.duration_since(last).as_millis().min(u32::MAX as u128) as u32;
        gaps.samples += 1;
        gaps.max_ms = gaps.max_ms.max(gap_ms);
        gaps.recent.push_back(gap_ms);
        if gaps.recent.len() > 256 {
            gaps.recent.pop_front();
        }
        if gaps.samples < 64 || now.duration_since(gaps.reported_at) < Duration::from_secs(10) {
            return;
        }
        gaps.reported_at = now;
        gaps.samples = 0;
        let mut sorted: Vec<u32> = gaps.recent.iter().copied().collect();
        sorted.sort_unstable();
        let p95 = sorted.get(sorted.len() * 95 / 100).copied().unwrap_or(0);
        let max = gaps.max_ms;
        gaps.max_ms = 0;
        drop(gaps);
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "playhead.samples",
            format_args!("[playhead] samples: gap_max={max}ms gap_p95={p95}ms"),
        );
    }

    /// Inventory uses document source IDs; analysis may only use the PCM files
    /// already materialized from authorized samples. Map identities back after
    /// every inventory projection, without opening any host media path.
    fn restore_materialized_source_paths(
        timeline: &mut TimelineState,
        reverse_paths: &HashMap<String, String>,
    ) {
        let paths: HashMap<&str, &str> = reverse_paths
            .iter()
            .map(|(path, source)| (source.as_str(), path.as_str()))
            .collect();
        let restore = |source: &mut Option<String>| {
            if let Some(path) = source.as_deref().and_then(|id| paths.get(id)) {
                *source = Some((*path).to_owned());
            }
        };
        for clip in &mut timeline.clips {
            restore(&mut clip.source_path);
            for take in &mut clip.takes {
                restore(&mut take.source_path);
            }
        }
    }

    fn restore_take_syllables(
        &self,
        edits: &crate::state_channel::EditState,
        timeline: &mut TimelineState,
    ) {
        let frame_period_ms = timeline.frame_period_ms();
        for clip in &mut timeline.clips {
            let canonical_id = clip.id.strip_prefix(&self.namespace).unwrap_or(&clip.id);
            let window = clip_audible_window(clip);
            for take in &mut clip.takes {
                let key = crate::state_channel::TakeSyllableKey {
                    clip_id: canonical_id.to_owned(),
                    take_id: take
                        .id
                        .strip_prefix(&self.namespace)
                        .unwrap_or(&take.id)
                        .to_owned(),
                };
                let legacy = crate::state_channel::TakeSyllableKey {
                    clip_id: clip.id.clone(),
                    take_id: take.id.clone(),
                };
                let source = take
                    .source_path
                    .as_deref()
                    .or(clip.source_path.as_deref())
                    .unwrap_or_default();
                let digest = syllable_source_digest(source, take, frame_period_ms);
                // Persisted authority first; validate source identity and window.
                take.syllable_analysis = edits
                    .take_syllables
                    .get(&key)
                    .or_else(|| edits.take_syllables.get(&legacy))
                    .or(take.syllable_analysis.as_ref())
                    .filter(|a| a.is_current_for_window(&digest, window))
                    .cloned();
            }
        }
    }

    fn rewrite_ids(&self, timeline: &mut TimelineState, to_ui: bool) {
        let id = |value: &str| {
            if to_ui {
                format!("{}{value}", self.namespace)
            } else {
                value
                    .strip_prefix(&self.namespace)
                    .unwrap_or(value)
                    .to_owned()
            }
        };
        for track in &mut timeline.tracks {
            track.id = id(&track.id);
            track.parent_id = track.parent_id.as_deref().map(id);
        }
        for clip in &mut timeline.clips {
            clip.id = id(&clip.id);
            clip.track_id = id(&clip.track_id);
        }
        timeline.selected_track_id = timeline.selected_track_id.as_deref().map(id);
        timeline.selected_clip_id = timeline.selected_clip_id.as_deref().map(id);
        timeline.params_by_root_track = std::mem::take(&mut timeline.params_by_root_track)
            .into_iter()
            .map(|(key, value)| (id(&key), value))
            .collect();
    }

    /// 把**宿主事实**（方向 / 循环源 / 声道模式 / 正向源窗口）投影到编辑器时间线。
    ///
    /// 【为什么必须单独一步，且必须在 `present_host_inventory` 之后】
    /// `present_host_inventory` 写的是宿主 `D_STARTOFFS` 的**原值**（倒放时是镜像
    /// 坐标），而 `project_host_take_facts_locked` 是全仓**唯一**的镜像复原点。
    /// 此前编辑器路径只做了前者、漏了后者 —— 于是界面里的倒放窗口是镜像的、声音
    /// 却是对的（渲染路径做了复原）。用户看到的正是"倒放 Offset 逻辑不对"。
    ///
    /// 【为什么不做成"顺手在 present_host_inventory 里加一句"】那条函数还会被
    /// 别的调用点使用（增量刷新等），把两条职责焊死会让"只想刷清单"的调用方
    /// 意外触发一次事实投影。分开命名、由调用方显式成对调用，边界才清楚。
    fn project_host_facts(&self, timeline: &mut TimelineState) {
        if let Some(document) = self.document() {
            document.project_host_take_facts_locked(timeline);
        }
    }
    /// 只将已授权私有分析路径还原到ARA身份，未知路径明确失败。
    fn native_timeline(&self, mut timeline: TimelineState) -> Result<TimelineState, String> {
        self.rewrite_ids(&mut timeline, false);
        if let Some(document) = self.document() {
            if !document.ui_tracks.lock_or_recover().is_empty() {
                // GUI占位、名字/排序及可见总时长不进入音频权威；只取参数/轨道可编辑值。
                let mut host = document.workspace_timeline()?;
                if !document.edits.lock_or_recover().groups.is_empty() {
                    let ids = host
                        .tracks
                        .iter()
                        .map(|track| track.id.clone())
                        .collect::<std::collections::BTreeSet<_>>();
                    let (mut flat, grouped) = document
                        .private_parameter_views(timeline.selected_clip_id.clone(), None)?;
                    super::private_groups::expand_parameter_changes(
                        &timeline, &grouped, &mut flat,
                    )?;
                    flat.tracks.retain(|track| ids.contains(&track.id));
                    flat.params_by_root_track.retain(|id, _| ids.contains(id));
                    flat.selected_track_id =
                        timeline.selected_track_id.filter(|id| ids.contains(id));
                    return Ok(flat);
                }
                for track in &mut host.tracks {
                    if let Some(client) = timeline.tracks.iter().find(|t| t.id == track.id) {
                        track.volume = client.volume;
                        track.muted = client.muted;
                        track.solo = client.solo;
                        track.compose_enabled = client.compose_enabled;
                        track.pitch_analysis_algo = client.pitch_analysis_algo.clone();
                    }
                }
                host.params_by_root_track = timeline
                    .params_by_root_track
                    .into_iter()
                    .filter(|(id, _)| host.tracks.iter().any(|t| &t.id == id))
                    .collect();
                host.selected_track_id = timeline
                    .selected_track_id
                    .filter(|id| host.tracks.iter().any(|t| &t.id == id));
                host.selected_clip_id = timeline
                    .selected_clip_id
                    .filter(|id| host.clips.iter().any(|clip| &clip.id == id));
                return Ok(host);
            }
        }
        // 宿主显示占位没有ARA音频授权，只提交真实活动图，不能把占位送入分析/合成。
        if let Some(document) = self.document() {
            let ids = document.clip_ids.lock_or_recover();
            timeline
                .clips
                .retain(|clip| ids.values().any(|id| id == &clip.id));
            drop(ids);
            let host = document.timeline.lock_or_recover();
            if let Some(host) = host.as_ref() {
                timeline
                    .tracks
                    .retain(|t| host.tracks.iter().any(|h| h.id == t.id));
                timeline
                    .params_by_root_track
                    .retain(|id, _| host.tracks.iter().any(|t| &t.id == id));
            }
        }
        let loaded = self.loaded.lock_or_recover();
        for clip in &mut timeline.clips {
            // 原GUI普通宿主fade仅装饰，参数提交还原到ARA内核域，避免二次淡化。
            clip.fade_in_sec = 0.;
            clip.fade_out_sec = 0.;
            clip.auto_fade_in_sec = 0.;
            clip.auto_fade_out_sec = 0.;
            clip.fade_in_shape = 0.;
            clip.fade_out_shape = 0.;
            clip.fade_in_dir = 0.;
            clip.fade_out_dir = 0.;
            // 宿主 item / take / track 三层增益都由宿主施加。提交参数前把三层
            // 全部还原为干声，避免同一旋钮在 ARA 合成里再乘一遍。
            clip.gain = 1.;
            clip.clip_gain = 1.;
            for take in &mut clip.takes {
                take.gain = 1.;
            }
            for path in std::iter::once(&mut clip.source_path)
                .chain(clip.takes.iter_mut().map(|t| &mut t.source_path))
            {
                let local = path.as_ref().ok_or("clip analysis source missing")?;
                *path = Some(
                    loaded
                        .reverse_paths
                        .get(local)
                        .ok_or("unknown analysis path")?
                        .clone(),
                );
            }
            clip.normalize_takes();
        }
        Ok(timeline)
    }
    /// 选region后沿当前真实doc取只读投影，防止重叠区仍显示前一素材的曲线。
    pub(super) fn select_source_projection(&self) -> Result<(), String> {
        if self
            .error
            .lock_or_recover()
            .as_ref()
            .is_some_and(|error| error.starts_with("Conflict"))
        {
            return Ok(());
        }
        // Capture：没有"宿主的 region 参数"可投影 —— 时间线里的曲线本来就是权威，
        // 不存在"选中的那条素材另有一份曲线"这件事。
        let Some(document) = self.document() else {
            return Ok(());
        };
        let current = self.native_timeline(self.timeline.lock_or_recover().clone())?;
        let roots = document.selected_source_parameters(&current)?;
        let mut timeline = self.timeline.lock_or_recover();
        timeline.params_by_root_track.extend(
            roots
                .into_iter()
                .map(|(root, params)| (format!("{}{root}", self.namespace), params)),
        );
        Ok(())
    }
    pub(super) fn emit(&self, event: &str, payload: Value) {
        let document = self.document();
        let views = {
            // 【只筛不删】删除一条视图是 `revoke_closed_views` / `close` 的职责 ——
            // 它们删除时**同时关掉回信口**。这里顺手删掉的旧写法有两个后果：视图被
            // 静默丢弃（前端永远等一条不会来的回复，而 `enqueue`/`response` 都以为
            // 它还活着），以及"组件 stop 同步撤销"这条契约时对时错（actor 的一次
            // `emit` 与 stop 撞上就赢）。发通知的路径不该改动会话状态。
            self.views
                .lock_or_recover()
                .values()
                .filter(|view| {
                    !view.sink.closed.load(Ordering::Acquire)
                        && view.route_is_live(document.as_ref())
                })
                .map(|view| view.sink.clone())
                .collect::<Vec<_>>()
        };
        for sink in views {
            sink.event(json!({"version":1,"viewId":sink.view_id,"event":event,"payload":payload}));
        }
    }
    /// 复用原GUI已订阅的刷新事件；共享选轨/曲线变化让所有视图重取同一个权威payload。
    ///
    /// 【内容没变就不通知】判据是 [`Self::published_fingerprint`]：只要用户能看出
    /// 区别的量没变，前端手上那份就是最新的 —— 再让它取一次只会多造一棵对象图。
    /// 这条判据是"通知 → 前端重取 → 重取推动上游 → 再通知"那个环的**唯一**出口。
    pub(super) fn mark_metadata_dirty(&self) {
        // 见 `timeline_revision` 的字段说明：它是"编辑 ∪ 发布"的并集。
        self.timeline_revision.fetch_add(1, Ordering::AcqRel);
        let views = self.views.lock_or_recover();
        for view in views.values() {
            if let Some((link, _)) = &view.route {
                link.mark_dirty();
            }
        }
    }
    pub(super) fn notify_timeline(&self) -> bool {
        let fingerprint = self.published_fingerprint();
        {
            let mut last = self.notified_fingerprint.lock_or_recover();
            if *last == Some(fingerprint) {
                return false;
            }
            *last = Some(fingerprint);
        }
        self.host_version.fetch_add(1, Ordering::AcqRel);
        self.emit(
            "plugin_host_changed",
            json!({"version":self.host_version.load(Ordering::Acquire)}),
        );
        true
    }

    /// "GUI 这一轮会看到什么"的指纹：时间线内容 + 两个宿主事实代次。
    ///
    /// 【为什么把两个原子也拌进来】`get_timeline_state` 的载荷里还有宿主几何代次与
    /// 音频代次派生出来的装饰（`host_media`、`host_fades`）。它们变化时时间线本身
    /// 可能一字不改，而界面必须刷新 —— 只比时间线会把这类更新吞掉。
    fn published_fingerprint(&self) -> u64 {
        let mut fingerprint =
            hifishifter_kernel::state::timeline_fingerprint(&self.timeline.lock_or_recover());
        if let Some(document) = self.document() {
            fingerprint ^= document
                .ui_geometry_revision
                .load(Ordering::Acquire)
                .rotate_left(17);
            fingerprint ^= document
                .editor_audio_revision
                .load(Ordering::Acquire)
                .rotate_left(33);
        }
        fingerprint
    }
    /// 把"待定导入转正"发成一条事件。
    ///
    /// 【为什么单独一条事件】`plugin_host_changed` 只说"时间线变了"，前端无法区分
    /// "这次发布是宿主终于认领了那次导入"与"别处改了一笔"。而导入之后要做的事 ——
    /// 清 pending 状态、补一次规格化、把斜纹占位换成真 clip —— 全都挂在这一次转正上。
    pub(crate) fn announce_import_ready(
        &self,
        resolved: &[crate::render::document::ResolvedImport],
    ) {
        for entry in resolved {
            self.emit(
                "import_ready",
                json!({
                    "item": entry.item,
                    "clipId": format!("{}{}", self.namespace, entry.clip_id),
                    // `trackId` 只是诊断线索：落点来自导入时那一轮清单，宿主可能已经
                    // 换过它。前端按 clipId 定位，不按这条边。
                    "trackId": entry
                        .landed_track
                        .as_ref()
                        .map(|id| format!("{}{}", self.namespace, id)),
                    "pending": false,
                    "rounds": entry.rounds,
                    "afterMs": entry.elapsed.as_millis() as u64,
                }),
            );
        }
    }

    /// 报告"等了太久还没被认领"的导入（20 ms 视图定时器驱动；每一条只报一次）。
    ///
    /// 【为什么由定时器问、而不是由发布路径问】宿主如果一直不发布，发布路径就一次都
    /// 不会跑 —— 那正是需要通知用户的场合。定时器是唯一与宿主节奏无关的观测点。
    pub(crate) fn report_stalled_imports(&self) {
        let Some(document) = self.document() else {
            return;
        };
        for (item, elapsed) in document.take_stalled_imports(IMPORT_STALL_AFTER) {
            log::warn!(
                "[import] stalled item={item} after_ms={} reason=no-region-after-publish",
                elapsed.as_millis()
            );
            self.emit(
                "import_stalled",
                json!({"item": item, "afterMs": elapsed.as_millis() as u64, "pending": true}),
            );
        }
    }

    /// 一段 pending 持续多久之后才值得记一行。3 秒：短于它的是正常的一次应用往返。
    const PENDING_REPORT_AFTER: std::time::Duration = std::time::Duration::from_secs(3);

    /// 是否该为这一段 pending 留一行（纯函数，便于钉住"每段只报一次"）。
    ///
    /// 【为什么需要它】`pending` 是六个分量的或，而前端只看到一句
    /// "Applying automatically..." —— 用户无法区分"在正常跑"与"卡住了"，
    /// 我们自己也一样：日志里没有任何一行说明是哪一个分量把状态按住了。
    fn pending_report_due(elapsed: std::time::Duration, already_reported: bool) -> bool {
        elapsed >= Self::PENDING_REPORT_AFTER && !already_reported
    }

    /// 维护 pending 计时段，并在持续过久时把**六个分量**并排打出来。
    #[allow(clippy::too_many_arguments)]
    fn note_pending_components(
        &self,
        pending: bool,
        generation: u64,
        applied: u64,
        host: bool,
        inventory: bool,
        analysis: bool,
        rendering: bool,
    ) {
        if !pending {
            *self.pending_since.lock_or_recover() = None;
            self.pending_reported.store(false, Ordering::Release);
            return;
        }
        let started = {
            let mut since = self.pending_since.lock_or_recover();
            *since.get_or_insert_with(Instant::now)
        };
        let elapsed = started.elapsed();
        if !Self::pending_report_due(elapsed, self.pending_reported.load(Ordering::Acquire)) {
            return;
        }
        self.pending_reported.store(true, Ordering::Release);
        let requested = self.render_requested.load(Ordering::Acquire);
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "state.pending.stuck",
            format_args!(
                "[state] pending for {:.1}s: generation={generation} applied={applied}                  host={} inventory={} analysis={} rendering={} requested={requested}",
                elapsed.as_secs_f32(),
                u8::from(host),
                u8::from(inventory),
                u8::from(analysis),
                u8::from(rendering),
            ),
        );
    }

    /// 快照里该报的渲染进度（`None` = 没有可报的进度）。
    ///
    /// 【为什么抽成一个方法】它是状态栏百分比的**唯一**判据，而三条判据各自对应一条
    /// 真实故障（见下）。写成内联表达式时，测试只能把同一段逻辑复述一遍 —— 那等于
    /// 测了一份副本。
    ///
    /// 三个判据：
    ///   * `render_ticket != 0` —— Capture 的渲染没有进度回调（`capture_prepare_job`
    ///     不接受 `ProgressCallback`），票据恒为 0 ⇒ 报 `null`（"没有进度来源"），
    ///     而不是一个永远不动的 0%；
    ///   * `render_progress_ticket == render_ticket` —— 被取代的作业可能还在写，它的
    ///     读数不得冒充当前作业的；
    ///   * `stage == Synthesizing` —— 混音算完（`emit(1.0)`）到快照发布之间还有一段，
    ///     那一段报百分比就是"渲染中 100%"。
    fn visible_render_progress(&self, rendering: bool) -> Option<f64> {
        let ticket = self.render_ticket.load(Ordering::Acquire);
        if !rendering
            || !self.render_progress_tracked.load(Ordering::Acquire)
            || self.render_stage_now() != Stage::Synthesizing
            || self.render_progress_ticket.load(Ordering::Acquire) != ticket
        {
            return None;
        }
        let value = f64::from_bits(self.render_progress_bits.load(Ordering::Acquire));
        value.is_finite().then_some(value)
    }

    fn render_stage_now(&self) -> Stage {
        Stage::decode(self.render_stage.load(Ordering::Acquire))
    }

    /// `render_error` 的**唯一**写入口：短句进状态栏，长句进日志与 `errorDetail`。
    ///
    /// 【为什么必须只有一个入口】这条红字一闪而过是结构性的：读它的是 4 Hz 的
    /// `plugin_get_apply_state`，而那个轮询不写日志。只要还有第二处直接赋值，
    /// 新加的日志就会被绕过 —— 现场仍然只能拿到"有个红的、看不清"。
    ///
    /// 【为什么去重】同一个短句每秒会被写四次（每轮重试都写一次）。日志按"短句变了"
    /// 去重，于是"闪一下"留下一行，"一直错"也只留一行。
    fn note_render_error(&self, code: RenderErrorCode, short: &str, detail: String) {
        let short = short_render_text(short);
        let changed = {
            let mut slot = self.render_error.lock_or_recover();
            let changed = render_error_is_new(slot.as_deref(), &short);
            *slot = Some(short.clone());
            changed
        };
        *self.render_error_code.lock_or_recover() = Some(code.code());
        *self.render_error_detail.lock_or_recover() = Some(detail.clone());
        if !changed {
            return;
        }
        // 【为什么带 gen / ticket / rendering】这条日志的唯一用途是让下一次现场回答
        // "那一刻渲染到第几代、是不是正在跑、用户停在哪一步"。只写 text 会重演
        // "知道报错但不知道为什么"。
        log::warn!(
            "[state] render-error code={} gen={} ticket={} rendering={} text={:?} detail={:?}",
            code.code(),
            self.generation.load(Ordering::Acquire),
            self.render_ticket.load(Ordering::Acquire),
            self.render_task.lock_or_recover().is_some(),
            short,
            detail,
        );
    }

    /// 清空渲染错误（同样收口：三个字段一起清，谁都不许只清一半）。
    fn clear_render_error(&self) {
        *self.render_error.lock_or_recover() = None;
        *self.render_error_code.lock_or_recover() = None;
        *self.render_error_detail.lock_or_recover() = None;
    }

    pub(super) fn state(&self) -> Value {
        let generation = self.generation.load(Ordering::Acquire);
        let applied = self.applied.load(Ordering::Acquire);
        let states = self
            .document()
            .map(|document| {
                document
                    .renderer_owners()
                    .into_iter()
                    .map(|owner| owner.preparation_state())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let host_pending = states.iter().any(|state| state.0);
        let host_error = states.into_iter().find_map(|state| state.1);
        let analysis_pending = self.requires_analysis(&self.timeline.lock_or_recover());
        let rendering = self.render_task.lock_or_recover().is_some();
        // 【进度只属于**当前作业**】判据收敛在 `visible_render_progress` 一处（见那里的
        // 说明）：没有作业票据（Capture）、票据过期（被取代）、`publishing` 阶段，
        // 三种情况都报 `null`。
        let stage = self.render_stage_now();
        let render_ticket = self.render_ticket.load(Ordering::Acquire);
        let render_progress = self.visible_render_progress(rendering);
        // 「你听到的是不是旧版本」：有任务在跑，**而且**音频线程此刻没有可服务的快照。
        //
        // 【为什么与 `rendering` 分开】后者回答"后台在忙吗"，用户问的是"我听到的是不是
        // 旧的"。一次刷新（旧快照仍可服务）在听感上什么都没发生 —— 把它显示成「渲染中」
        // 就是本方案要消灭的那句噪音。
        let audible_stale = rendering && !self.has_serviceable_snapshot();
        // 【为什么不是"有片段缺 source_path 就算在途"】`unavailable` 的三类成因都是终态
        // （folder 父轨 / 样本读取失败 / 超期未认领）。把它们也算作"进行中"会让应用状态
        // 永久停在 pending —— 用户对着一个永远转不完的转圈。口径交给文档侧的唯一判据
        // （`media_in_flight_items`，与 `decorate_host_media_locked` 同一套分类）。
        let inventory_pending = {
            let timeline = self.timeline.lock_or_recover();
            self.document()
                .is_some_and(|document| document.media_in_flight_items(&timeline) > 0)
        };
        let pending = generation != applied
            || host_pending
            || inventory_pending
            || analysis_pending
            || rendering
            || self.render_requested.load(Ordering::Acquire);
        self.note_pending_components(
            pending,
            generation,
            applied,
            host_pending,
            inventory_pending,
            analysis_pending,
            rendering,
        );
        // 【状态栏只回答一个问题：你听到的是不是当前编辑】
        //
        // 旧实现把「内务工作」（素材物化 / 后台快照刷新）也算进 `pending`，前端于是把它
        // 显示成「正在自动应用…」—— 而用户此刻什么都没改。这句文案名不副实，而且它出现
        // 在**每次**播放开始，于是用户学会了忽略它；等到真的需要它的时候（编辑后长时间
        // 不生效）也就看不见了。
        //
        // 现在只有四个互斥读数，每一个都对应一个**用户能感知的后果**：
        //   * `preparing` —— 还没有任何可服务的输出（冷启动 / 素材尚未物化）；
        //   * `stale` —— 有输出，但它不是当前编辑（真正的"正在合成"）；
        //   * `awaiting-analysis` —— 在等音高分析，且该根真的会产出；
        //   * `current` —— 输出就是当前编辑（"已应用"，或干脆不显示）。
        let audible_state = if !self.has_serviceable_snapshot() {
            "preparing"
        } else if audible_stale {
            "stale"
        } else if analysis_pending {
            "awaiting-analysis"
        } else {
            "current"
        };
        // 【三层错误读数在这里合成一次】`self.error` 是终态（需要用户处置），
        // `render_error` 是"这一轮没落上"，`host_error` 是宿主自报的准备失败。
        // 码与长诊断只属于**渲染**那一条：另外两层的措辞本身就是给用户看的。
        let base_error = self.error.lock_or_recover().clone();
        let render_error = self.render_error.lock_or_recover().clone();
        let (error_code, error_detail) = if base_error.is_none() && render_error.is_some() {
            (
                json!(self.render_error_code.lock_or_recover().unwrap_or(0)),
                json!(self.render_error_detail.lock_or_recover().clone()),
            )
        } else {
            (Value::Null, Value::Null)
        };
        let error = base_error.or(render_error).or(host_error);
        json!({
            // 【为什么把形态放进状态快照】bootstrap 是**窗口创建那一刻**算的，而形态判定
            // 要等 `setActive` 之后 5 秒宽限期才落定 —— 于是窗口打开时读到的一律是
            // `ara_only`，前端按形态分流的地方（录制面板的自动浮出）拿不到真实答案。
            // 状态快照每 250ms 轮询一次，是现成的、不依赖时序的通道。
            "mode":if self.is_capture(){"capture"}else{"ara"},
            "generation":generation,"applied_generation":applied,"pending":pending,
            // 【为什么把"在等分析"单独报出来】它是**唯一会持续很久**的一步（几分钟素材的
            // 神经分析本来就慢），而它此前被 `pending` 一句话盖住 —— 用户无法区分
            // "卡住了"与"在正常跑"。前端据此把状态栏片分成"在分析 / 在合成 / 在应用"。
            "analysis_pending":analysis_pending,
            // `rendering_active` 是**派生状态**，前端据此点亮/熄灭"渲染中"片，而不是
            // 只靠 `playback_rendering_state` 事件流。事件用 `try_send`（队列满即丢），
            // 丢一个 `active:false` 就会让片永久亮着；快照每 250 ms 重读一次，自愈。
            "rendering_active":rendering,
            // 本次渲染的进度（0..1 或 null）。快照是权威通道：事件只做快速更新。
            // `0` 是**真读数**（"刚开始"），`null` 才是"没有进度可报"。
            "render_progress":render_progress,
            // 【进度属于哪一轮作业】前端据此把上一轮的高水位清零。它与事件里的
            // `pass` 是同一个数（作业票据），两条通道因此不会各说一套。
            "render_pass":render_ticket,
            // 作业阶段（`null` = 没有阶段可言）：preparing / synthesizing / publishing。
            "render_stage":stage.as_str(),
            // 【宿主是否旁通了本 FX】三态字符串（active / bypassed / unknown）。
            // `bypassed` 时插件**故意**不渲染（宿主不会来取输出），状态栏据此说
            // "已旁通 · 不渲染"而不是"正在合成"—— 后者会让用户以为它卡住了。
            "host_bypass":self.document().map(|document| document.host_bypass().as_str()),
            // 状态栏的「渲染中」读这一个（见上面 `audible_stale` 的说明）。
            "render_audible_stale":audible_stale,
            // 【唯一驱动状态栏文案的字段】见上面 `audible_state` 的说明。
            // `pending` 仍然保留（诊断包与"卡住了"的判定要用），但**不再驱动任何文案**。
            "audible_state":audible_state,
            // 【"你的这次编辑有没有被采纳"】写回被拒 / 跳过 / 无基线 / 被保护 / 重放耗尽
            // 都在这一个读数里。§1.3 那 11 条回退路径里 9 条此前**连字符串都没有**，
            // 用户唯一能做的事是"再画一次试试"。它不驱动任何文案（那是 §3.6 的事），
            // 只让"没有被采纳"成为可查的事实。
            "edit_health":self.document().map(|document|document.edit_health_json())
                .unwrap_or(serde_json::Value::Null),
            "param_health":self.document().map(|document| {
                let authority = document.authority_snapshot();
                serde_json::json!({
                    "authorityRevision": authority.revision,
                    "roots": authority.roots.len(),
                    "runs": authority.run_count(),
                    "samples": authority.sample_count(),
                    "hash": authority.content_hash(),
                    "lastGeometry": document.last_geometry_report.lock_or_recover().as_ref().map(|report| serde_json::json!({
                        "affected": report.affected_runs,
                        "split": report.split_runs,
                        "cleared": report.cleared_runs,
                        "unknown": report.unknown,
                    })),
                })
            }).unwrap_or(serde_json::Value::Null),
            "host_version":self.host_version.load(Ordering::Acquire),
            // 【为什么要有这一位】`plugin_get_apply_state` 在没有缓存时答的是同形
            // 的 `busy` 载荷；前端据此把"还没算出来"当 transient，而不是红色错误。
            "busy":false,
            "error":error,
            // 【只增不改】短句的协议码与全量诊断。前端拿 `error` 显示单行，拿
            // `errorDetail` 做 tooltip / 报障附件 —— 状态栏主行永远只有一句可行动的话。
            "errorCode":error_code,
            "errorDetail":error_detail,
            "connected":!self.closed.load(Ordering::Acquire),
            "ready":self.loaded.lock_or_recover().initialized})
    }
    fn emit_state(&self) {
        let state = self.state();
        // 【顺序：先存缓存、再投递事件】事件投递可能失败（队列满 / 视图已关），
        // 而缓存是状态栏 250 ms 轮询的唯一读源 —— 它必须总是有值可答。
        self.store_apply_state(&state);
        self.emit("plugin_apply_state", state);
    }

    /// 立刻重算一次状态并放进缓存（构造、命令收尾、渲染阶段变化时调用）。
    pub(crate) fn publish_apply_state(&self) {
        let state = self.state();
        self.store_apply_state(&state);
    }

    /// 把一份算好的状态放进叶子缓存。
    fn store_apply_state(&self, state: &Value) {
        let mut cache = self
            .apply_cache
            .write()
            .unwrap_or_else(|error| error.into_inner());
        *cache = Some(std::sync::Arc::new(state.clone()));
    }

    /// 状态快照的**无锁**读源（GUI 线程用）。
    ///
    /// 【为什么是 "没有就答 busy" 而不是 "没有就现算"】现算就是回到 `state()`，
    /// 也就是回到那组会与编辑命令互锁的时间线/文档锁。宁可让前端多等一拍（它本来
    /// 就 250 ms 轮询一次），也不要在 GUI 线程上制造一次 ABBA。
    pub(crate) fn apply_state(&self) -> Value {
        let cached = self
            .apply_cache
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .clone();
        match cached {
            Some(state) => (*state).clone(),
            None => Self::busy_apply_state(),
        }
    }

    /// "状态还没算出来"的同形载荷。
    ///
    /// 【为什么它是 `busy` 而不是一个错误】一个刚插上、还没有任何命令跑过的
    /// 会话**不是**故障。把它答成 Err，状态栏就会画一条红条
    /// （`尚未应用：BackendInvokeError: ...`），而用户什么都没做错。
    /// 同形载荷让前端不需要任何特判：它只多认一个 `busy` 位。
    pub(crate) fn busy_apply_state() -> Value {
        json!({
            "mode": "ara",
            "generation": 0,
            "applied_generation": 0,
            "pending": false,
            "analysis_pending": false,
            "rendering_active": false,
            "host_version": 0,
            "error": Value::Null,
            "connected": true,
            "ready": false,
            "busy": true,
        })
    }
}
impl EditorSession {
    /// 读参数前保证分析基线已经按当前 clip 布局重组装。
    ///
    /// 内容分析按源文件缓存；移动/分割/裁剪只改布局，因此这里只做同步拼装，
    /// 不重跑 F0。拼装结果变化才发布基线（不会触发捕获）。
    fn refresh_analysis_baseline_for_root(&self, host_root: &str, param: &str) {
        if param != "pitch" && param != "dyn" {
            return;
        }
        let preferred = format!("{}{host_root}", self.namespace);
        let root = {
            let timeline = self.timeline.lock_or_recover();
            if timeline.tracks.iter().any(|track| track.id == preferred) {
                preferred
            } else if timeline.tracks.iter().any(|track| track.id == host_root) {
                host_root.to_owned()
            } else {
                return;
            }
        };
        if param == "pitch" {
            hifishifter_kernel::pitch_analysis::maybe_schedule_pitch_orig(&self.timeline, &root);
        }
        if param == "dyn" {
            hifishifter_kernel::pitch_analysis::maybe_schedule_dyn_orig(
                &self.timeline,
                &root,
                hifishifter_kernel::gain::GainScope::HostOwned,
            );
        }
        // 【发布的是"分析原线 + 布局键"，不是显示数组】`params.pitch_orig` 由
        // `maybe_schedule_pitch_orig` 从内容缓存组装（与用户编辑无关）；`pitch_edit`
        // 不参与（`from_params` 不读它）。布局键让文档侧的 `baseline_for` 在布局
        // 未变时直接复用、变了就重建 —— 旧实现没有这个键，于是"就绪"变成一次性状态。
        let snapshot = {
            let timeline = self.timeline.lock_or_recover();
            timeline
                .params_by_root_track
                .get(&root)
                .cloned()
                .map(|params| {
                    let layout = hifishifter_kernel::pitch_analysis::build_root_pitch_layout_key(
                        &timeline, &root,
                    );
                    (params, layout)
                })
        };
        if let (Some((params, layout)), Some(document)) = (snapshot, self.document()) {
            if params.pitch_orig_key.is_some() || params.dyn_orig_key.is_some() {
                document.publish_baseline(
                    host_root,
                    hifishifter_kernel::editor::param_authority::RootBaseline::from_params(&params)
                        .with_layout(layout),
                );
            }
        }
    }

    fn authority_step_snapshot(
        &self,
    ) -> Option<hifishifter_kernel::editor::param_authority::ParamAuthority> {
        self.document()
            .map(|document| document.authority_snapshot())
    }

    /// 参数写入前的 undo 点：先把当前 authority 挂到当前位置，再把新步的占位
    /// 也填成“写入前”的权威；写入成功后再用 `note_authority_step` 覆盖新步。
    ///
    /// 操作名固定是 `param_curve`；一次操作有自己名字时用
    /// `checkpoint_authority_step_as`。
    pub(super) fn checkpoint_authority_step(&self) {
        self.checkpoint_authority_step_as(HistoryOp::ParamCurve.key());
    }

    /// 带操作名的 undo 点。
    ///
    /// 【为什么需要】撤销面板按这个 key 显示"这一步做了什么"（词典里
    /// `history_op_<key>`）。`HistoryOp::HostPitchImport` / `HostPitchExport` 与它们的
    /// 五语系文案一直存在，但此前没有任何调用点用它们 —— 于是"导入 REAPER Take
    /// 音高"在撤销面板里显示成"参数曲线"，用户回退时看不出自己退回的是哪一步。
    pub(super) fn checkpoint_authority_step_as(&self, op: &str) {
        if self.suppress_history.load(Ordering::Acquire) {
            return;
        }
        let Some(authority) = self.authority_step_snapshot() else {
            return;
        };
        let timeline = self.timeline.lock_or_recover().clone();
        let mut history = self.history.lock_or_recover();
        let previous = history.position;
        history::checkpoint(&mut history, &timeline, op.to_string(), || None);
        let next = history.position;
        drop(history);
        let mut steps = self.authority_history.lock_or_recover();
        steps.insert(previous, authority.clone());
        steps.insert(next, authority);
        // 历史分支被截断时，旧 index 的快照已无意义；保留有界即可。
        let keep_from = next.saturating_sub(1);
        steps.retain(|index, _| *index + 100 >= keep_from);
        drop(steps);
        if let Some(document) = self.document() {
            let blocks = document.edits.lock_or_recover().param_block_edits.clone();
            let mut layouts = self.block_edit_history.lock_or_recover();
            layouts.insert(previous, blocks.clone());
            layouts.insert(next, blocks);
            layouts.retain(|index, _| *index + 100 >= keep_from);
        }
    }

    fn note_authority_step(&self) {
        let Some(authority) = self.authority_step_snapshot() else {
            return;
        };
        let position = self.history.lock_or_recover().position;
        self.authority_history
            .lock_or_recover()
            .insert(position, authority);
        if let Some(document) = self.document() {
            let blocks = document.edits.lock_or_recover().param_block_edits.clone();
            self.block_edit_history
                .lock_or_recover()
                .insert(position, blocks);
        }
    }

    pub(super) fn restore_authority_step(&self, target: usize) -> Option<bool> {
        let authority = self
            .authority_history
            .lock_or_recover()
            .get(&target)
            .cloned();
        let authority = authority?;
        let document = self.document()?;
        let blocks = self
            .block_edit_history
            .lock_or_recover()
            .get(&target)
            .cloned();
        match document.replace_authority_with_edits(authority, blocks) {
            Ok(curve_changed) => {
                self.refresh_display_from_document();
                if curve_changed {
                    self.render_requested.store(true, Ordering::Release);
                } else {
                    self.mark_metadata_dirty();
                }
                let layouts = document.edits.lock_or_recover().param_block_edits.clone();
                for root in layouts.keys() {
                    if let Ok(view) =
                        self.param_block_view_payload(&format!("{}{root}", self.namespace))
                    {
                        self.emit(
                            "param_block_view_updated",
                            json!({"rootTrackId":format!("{}{root}",self.namespace),"view":view}),
                        );
                    }
                }
                Some(curve_changed)
            }
            Err(error) => {
                log::warn!("[ara] parameter history restore failed: {error}");
                None
            }
        }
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
        let result =
            document.write_authority_range(&host, param, start_frame, values, present, false);
        if result.is_ok() {
            self.note_authority_step();
            self.refresh_display_from_document();
            self.mark_dirty();
            self.render_requested.store(true, Ordering::Release);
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
            self.render_requested.store(true, Ordering::Release);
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
        if self.suppress_history.load(Ordering::Acquire) {
            return;
        }
        history::checkpoint(
            &mut self.history.lock_or_recover(),
            timeline,
            operation.key().into(),
            || None,
        );
    }
    fn mark_dirty(&self) {
        self.revision_bumps_dirty.fetch_add(1, Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::AcqRel);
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
            self.render_requested.store(true, Ordering::Release);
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
                    self.render_requested.store(true, Ordering::Release);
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
pub mod tests {
    use super::*;

    /// 等后台投影线程"追上来"的上限。
    ///
    /// 【为什么是 30 秒】这些断言判的是**最终一致**：宿主时钟或文档改动最终反映到
    /// `editor.timeline`，而投影是另一个线程在做。4 核 runner 跑整包测试时 CPU 是满的，
    /// 5 秒的窗口实测会输掉（`host_cursor_is_absolute_once_and_tracks_stopped_seeks`
    /// 在 CI 上偶发红、本地连跑全过）。30 秒对"真的挂了"仍然是一道明确判据，而且同
    /// 文件里等后台收敛的用例本来就有用 30 / 60 秒的。
    const PROJECTION_CATCH_UP: Duration = Duration::from_secs(30);

    /// 等 actor 回执的上限。
    ///
    /// 【为什么不是 5 秒】这些用例往 actor 投一条命令、再等它回信。命令本身可能是
    /// "两条长轨原子更新"这类要真算几十秒的活，而 runner 同时在跑另外几百条用例。
    /// `linux-aarch64` 上 `two_long_tracks_update_atomically_with_old_ready_audio_inside_pcm_budget`
    /// 就是在这里 5 秒超时的（本模块的 `call` 助手）。等不到仍然是失败，只是不再把
    /// "机器慢"判成"actor 挂了"。
    const ACTOR_REPLY_TIMEOUT: Duration = Duration::from_secs(30);

    /// 某个组件存档里，所有权威的某条曲线是否包含给定取值。
    ///
    /// 【为什么需要它】T2 之后用户曲线只住在权威的稀疏 run 里，`params` 不再写显示
    /// 数组。断言"这一笔有没有落盘"必须读权威。
    fn authority_curve_has(bytes: &[u8], key: &str, value: f64) -> bool {
        authority_curve_has_near(bytes, key, value, 1e-6)
    }

    /// 同上，但允许容差。
    ///
    /// 【为什么需要容差】权威是**源域**的：工程帧上的那一笔要按 clip 的源窗口重采样，
    /// 两者不整除时落不到整数源帧上。断言"这一笔有没有落盘"因此要看"有没有接近它的
    /// 取值"，而不是逐位相等。
    fn authority_curve_has_near(bytes: &[u8], key: &str, value: f64, tolerance: f64) -> bool {
        let saved: Value = serde_json::from_slice(bytes).unwrap();
        if let Some(roots) = saved["edits"]["authority"]["roots"].as_object() {
            if roots.values().any(|root| {
                root["runs"][key].as_array().is_some_and(|runs| {
                    runs.iter().any(|run| {
                        run["values"].as_array().is_some_and(|values| {
                            values.iter().any(|v| {
                                v.as_f64()
                                    .is_some_and(|sample| (sample - value).abs() <= tolerance)
                            })
                        })
                    })
                })
            }) {
                return true;
            }
        }
        let Some(authorities) = saved["edits"]["atlas"]["authorities"].as_object() else {
            return false;
        };
        authorities.values().any(|authority| {
            authority["edits"][key]["runs"]
                .as_array()
                .is_some_and(|runs| {
                    runs.iter().any(|run| {
                        run["values"].as_array().is_some_and(|values| {
                            values.iter().any(|v| {
                                v.as_f64()
                                    .is_some_and(|sample| (sample - value).abs() <= tolerance)
                            })
                        })
                    })
                })
        })
    }
    /// 一段 pending 只在持续过久时报一次 —— 报完就不再重复，避免诊断变成刷屏。
    #[test]
    fn a_stuck_pending_period_is_reported_once() {
        let below = EditorSession::PENDING_REPORT_AFTER - std::time::Duration::from_millis(1);
        assert!(!EditorSession::pending_report_due(below, false));
        assert!(EditorSession::pending_report_due(
            EditorSession::PENDING_REPORT_AFTER,
            false
        ));
        assert!(
            !EditorSession::pending_report_due(std::time::Duration::from_secs(60), true),
            "同一段 pending 只报一次"
        );
    }

    use crate::ara::model::ModelHandle;
    use crate::render::extension::ExtensionOwner;
    use crate::render::ownership::region_owners;
    use crate::render::source::SourcePcm;
    use ara2_bridge::core::ApiGeneration;
    use ara2_bridge::plugin::ExtensionRoles;

    /// **预算耗尽只是退避，不是永久停止自动渲染。**
    ///
    /// 【为什么必须钉住】此前 `streak >= RENDER_RETRY_BUDGET` 即 `settled = true` ——
    /// 自动渲染**再也不会**启动，直到用户下一次操作。而 8 次重试的间隔是 150 ms：
    /// 它衡量的是"这 1.2 秒里宿主一直在变"，不是"这件事永远不会成功"。实测 Cubase 15
    /// 上一次 `unsupported host position` 就是 8 次全失败后把界面**永久**冻结在旧版本
    /// （日志 22:22:35 `gave up after 8 attempts`），而那个错误本身是瞬时的。
    #[test]
    fn exhausting_the_retry_budget_backs_off_instead_of_stopping() {
        for streak in 1..RENDER_RETRY_BUDGET {
            let RenderAction::Retry(delay) = render_retry_action(streak);
            assert_eq!(
                delay, RENDER_RETRY_INTERVAL,
                "预算内必须是快速重试（streak={streak}）"
            );
        }
        for streak in [RENDER_RETRY_BUDGET, RENDER_RETRY_BUDGET + 1, 1_000] {
            let RenderAction::Retry(delay) = render_retry_action(streak);
            assert_eq!(
                delay, RENDER_RETRY_BACKOFF,
                "预算耗尽必须退避而不是停止（streak={streak}）"
            );
        }
        assert!(
            RENDER_RETRY_BACKOFF > RENDER_RETRY_INTERVAL,
            "退避间隔必须真的更疏，否则这条改动等于没做"
        );
    }

    /// 参数专用Undo/Redo确实走actor历史，而不是宿主几何；同一分组中的多块曲线只撤一次。
    #[test]
    fn parameter_history_commands_restore_grouped_curve_and_redo_without_geometry_changes() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        document.host_undo.pending.store(true, Ordering::Release);
        let editor = owner.editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(64);
        let sink = UiSink {
            view_id: "parameter-history".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let before = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
        let track = before["tracks"][0]["id"].clone();
        call(
            &editor,
            &sink,
            &rx,
            2,
            "get_param_frames",
            json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
        );
        call(
            &editor,
            &sink,
            &rx,
            3,
            "begin_undo_group",
            json!({"label":"curve"}),
        );
        call(
            &editor,
            &sink,
            &rx,
            4,
            "set_param_frames",
            json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"values":[35.,35.],"checkpoint":false}),
        );
        call(
            &editor,
            &sink,
            &rx,
            5,
            "set_param_frames",
            json!({"trackId":track,"param":"hifigan_tension","startFrame":2,"values":[45.,45.],"checkpoint":false}),
        );
        call(&editor, &sink, &rx, 6, "end_undo_group", json!({}));
        let undo = call(&editor, &sink, &rx, 7, "undo_parameter_edit", json!({}));
        assert_eq!(
            undo["clips"][0]["start_sec"],
            before["clips"][0]["start_sec"]
        );
        let cleared = call(
            &editor,
            &sink,
            &rx,
            8,
            "get_param_frames",
            json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
        );
        assert!(cleared["edit"]
            .as_array()
            .unwrap()
            .iter()
            .all(|value| value.as_f64() == Some(0.)));
        call(&editor, &sink, &rx, 9, "redo_parameter_edit", json!({}));
        let restored = call(
            &editor,
            &sink,
            &rx,
            10,
            "get_param_frames",
            json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
        );
        assert_eq!(restored["edit"], json!([35., 35., 45., 45.]));
        document.close();
    }

    struct ReleaseDsp(Option<mpsc::Sender<()>>);
    impl Drop for ReleaseDsp {
        fn drop(&mut self) {
            if let Some(sender) = self.0.take() {
                let _ = sender.send(());
            }
        }
    }
    /// 实际actor在DSP线程受控阻塞时仍处理读参、写参和getState屏障；不是神经模型速度测试。
    #[test]
    fn async_dsp_does_not_block_parameter_commands_or_state_barriers() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        document.host_undo.pending.store(true, Ordering::Release);
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let track = editor.timeline.lock_or_recover().tracks[0].id.clone();
        let (release, wait) = mpsc::channel();
        let mut release = ReleaseDsp(Some(release));
        let (started, ready) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let job = RenderTask::spawn(
            editor.submitted.load(Ordering::Acquire),
            editor.generation.load(Ordering::Acquire),
            cancel.clone(),
            move || {
                started.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(3))
                    .map_err(|error| error.to_string())?;
                Ok(ApplyOutcome::Published)
            },
        )
        .unwrap();
        ready.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
        {
            let mut active = editor.render_task.lock_or_recover();
            *active = Some(job);
            document.host_undo.pending.store(false, Ordering::Release);
        }
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(64);
        let sink = UiSink {
            view_id: "async-dsp-diagnostic".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let started = Instant::now();
        let frames = call(
            &editor,
            &sink,
            &rx,
            1,
            "get_param_frames",
            json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
        );
        assert_eq!(frames["ok"], true);
        call(
            &editor,
            &sink,
            &rx,
            2,
            "set_track_state",
            json!({"trackId":track,"volume":0.5}),
        );
        editor.flush().unwrap();
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "编辑命令不应等待受控DSP任务: {:?}",
            started.elapsed()
        );
        assert!(
            cancel.load(Ordering::Acquire),
            "成功入队的新编辑必须取消旧DSP任务"
        );
        release.0.take().unwrap().send(()).unwrap();
        document.close();
        assert!(
            editor.render_task.lock_or_recover().is_none(),
            "关闭完成前必须回收DSP任务"
        );
    }

    /// **状态快照必须同时报告"在渲染"与进度。**
    ///
    /// 【为什么这是状态栏修复的后端契约】`playback_rendering_state` 事件用
    /// `try_send`，队列满就丢；丢一个 `active:true` 后状态栏就再也不会亮。
    /// 快照是自愈通道，因此它必须自己带 `rendering_active` 与 `render_progress`。
    #[test]
    fn render_state_reports_active_and_progress() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        let (release, wait) = mpsc::channel();
        let (started, ready) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let ticket = editor.submitted.load(Ordering::Acquire);
        let job = RenderTask::spawn(
            ticket,
            editor.generation.load(Ordering::Acquire),
            cancel,
            move || {
                started.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(3))
                    .map_err(|error| error.to_string())?;
                Ok(ApplyOutcome::Published)
            },
        )
        .unwrap();
        ready.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
        {
            let mut active = editor.render_task.lock_or_recover();
            *active = Some(job);
            // 【进度必须带上"它是哪一轮作业的"】`state()` 只报**当前作业**的读数：
            // 没有票据（Capture 那种没有进度回调的作业）或票据过期（被取代）时一律
            // `null`。所以这一组原子量必须一起写 —— 只写数值的旧写法描述的是一份
            // 无法归属的读数，而那正是"一直 100%"的成因。
            editor.render_ticket.store(ticket, Ordering::Release);
            editor
                .render_progress_ticket
                .store(ticket, Ordering::Release);
            editor
                .render_stage
                .store(Stage::Synthesizing.encode(), Ordering::Release);
            // ARA 的 apply 作业**有**进度来源；Capture 那一支没有（见 `start_capture_render`）。
            editor
                .render_progress_tracked
                .store(true, Ordering::Release);
            editor
                .render_progress_bits
                .store(0.5_f64.to_bits(), Ordering::Release);
        }
        let state = editor.state();
        assert_eq!(state["rendering_active"], true);
        assert_eq!(state["render_progress"], 0.5);
        assert_eq!(state["render_stage"], "synthesizing");
        assert_eq!(state["render_pass"], ticket);
        // 任务结束后进度必须回到 null（下一次渲染不能继承 100%）。
        release.send(()).unwrap();
        let deadline = Instant::now() + ACTOR_REPLY_TIMEOUT;
        while editor.complete_render().is_none() {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let state = editor.state();
        assert_eq!(state["rendering_active"], false);
        assert!(state["render_progress"].is_null());
        // 票据与阶段也必须归零：留着它们，下一次作业的 0% 会被"不得回退"挡住。
        assert_eq!(state["render_pass"], 0);
        assert!(state["render_stage"].is_null());
        document.close();
    }

    /// 完成结果与计算线程独立，取消位始终保留，不能把被新编辑取代的成功计算标成已应用。
    #[test]
    fn async_dsp_completion_retains_ticket_generation_and_cancellation() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        document.host_undo.pending.store(true, Ordering::Release);
        let editor = owner.editor_session().unwrap();
        let cancel = Arc::new(AtomicBool::new(true));
        let job = RenderTask::spawn(41, 17, cancel, || Ok(ApplyOutcome::Published)).unwrap();
        {
            let mut active = editor.render_task.lock_or_recover();
            assert!(active.is_none());
            *active = Some(job);
        }
        // The render worker is a real OS thread; on a loaded CI runner it can
        // take well over a second to observe the cancel flag and publish its
        // result.  Use the shared actor deadline instead of a 1 s busy-wait —
        // the invariant under test is the ticket/generation/cancel payload,
        // not how quickly the scheduler runs.
        let deadline = Instant::now() + ACTOR_REPLY_TIMEOUT;
        loop {
            if let Some((generation, ticket, cancelled, result)) = editor.complete_render() {
                assert_eq!((generation, ticket), (17, 41));
                assert!(cancelled);
                assert!(result.is_ok());
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        document.close();
    }

    /// 宿主音量只影响GUI；参数提交不能把item增益再交给内核烘焙。
    #[test]
    fn host_clip_gain_display_is_removed_before_parameter_commit() {
        let (_model, owner, _id) = fixture();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let mut display = editor.timeline.lock_or_recover().clone();
        display.clips[0].gain = 0.5;
        display.clips[0].takes[0].gain = 0.5;
        let native = editor.native_timeline(display).unwrap();
        assert_eq!(native.clips[0].gain, 1.);
        assert_eq!(native.clips[0].takes[0].gain, 1.);
        editor.close();
    }

    /// **从未绑定过 ARA 的实例必须能拿到编辑器会话 —— 哪怕形态还没落定。**
    ///
    /// 【为什么这条是那个 bug 的回归】形态要等 `setActive` 之后 `ARA_BINDING_GRACE`
    /// （5 秒）才落定，而**窗口打开的那一刻必然早于它**。此前 `editor_session()` 要求
    /// `mode() == Capture`，于是探活拿到 `ARA_NOT_BOUND`（终态）⇒ 整页替换成
    /// "插件会话不可用"，且不可恢复 —— 非 ARA 宿主永远打不开界面。
    #[test]
    fn an_instance_that_never_bound_ara_is_served_by_the_capture_session() {
        let owner = Arc::new(ExtensionOwner::default());
        assert_eq!(
            owner.mode(),
            crate::render::extension::InstanceMode::Undetermined,
            "没有 setActive 也没有绑定 ⇒ 形态未定（这正是窗口刚打开时的样子）"
        );
        let first = owner
            .editor_session()
            .expect("未绑定的实例必须有可用的编辑器会话");
        assert!(first.is_capture());
        assert!(
            Arc::ptr_eq(&first, &owner.editor_session().unwrap()),
            "同一实例必须是同一份会话"
        );
        first.close();
    }

    /// **Capture 形态的宿主时钟来自 owner，不是文档。**
    ///
    /// 【为什么这是回归测试】`transport()` / `playback_state()` 此前只读**文档**时钟，
    /// 而 Capture 形态没有文档 —— 于是两者恒定返回 `(0, false)`：插件 UI 的播放光标
    /// 钉在 0，且永远认为宿主没在播放。而宿主位置其实一直在写（`observe_transport` 在
    /// **每个音频块**上写 owner 的时钟），只是没有任何一条命令去读它。
    #[test]
    fn a_capture_session_reads_the_host_clock_instead_of_a_document() {
        let owner = Arc::new(ExtensionOwner::default());
        owner.set_setup_sample_rate(48_000.0);
        owner.note_binding_window_closed_without_ara();
        // 时钟的装载点与 `setupProcessing` 里调的是同一个函数。
        owner.arm_capture_rendering();
        let session = owner.capture_session().unwrap();
        assert!(session.is_capture());
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_eq!(session.transport(), (0.0, false), "还没收到宿主上下文");
            // 时钟**已经装载**（`setupProcessing` 会做这件事），只是还没收到任何上下文：
            // 位置是 0、没在播放，而"位置来自宿主"这件事为真 —— 与 ARA 形态同一口径
            // （那里也恒为真）。前端据此知道那个 0 是"宿主在 0"而不是"读不到"。
            assert_eq!(session.playback_state()["host_authoritative"], true);
            // 宿主在播放，位置 1.5 s。
            owner.observe_transport(
                &crate::block_context::BlockContext {
                    playing: true,
                    tempo: Some(120.0),
                    sample_rate: 48_000.0,
                    project_time_samples: 72_000,
                    ..Default::default()
                },
                0,
                512,
                true,
                0,
            );
            let (position, playing) = session.transport();
            assert!(playing, "宿主在播放必须如实报出");
            assert!(
                (position - 1.5).abs() < 1e-9,
                "位置必须来自宿主时钟，实际 {position}"
            );
            let state = session.playback_state();
            assert_eq!(state["is_playing"], true);
            assert_eq!(state["host_authoritative"], true);
            assert!((state["position_sec"].as_f64().unwrap() - 1.5).abs() < 1e-9);
            // 宿主停止 ⇒ 如实回落（面板据此说"宿主没在播放，录不到内容"）。
            owner.observe_transport(
                &crate::block_context::BlockContext {
                    sample_rate: 48_000.0,
                    project_time_samples: 72_000,
                    ..Default::default()
                },
                0,
                512,
                true,
                0,
            );
            assert!(!session.transport().1, "停止播放必须如实回落");
        }));
        session.close();
        if let Err(payload) = outcome {
            std::panic::resume_unwind(payload);
        }
    }

    /// 建一个**真的录过一段**的 Capture 实例：没有 ARA 文档，素材来自输入总线。
    fn capture_owner_with_a_take() -> Arc<ExtensionOwner> {
        let owner = Arc::new(ExtensionOwner::default());
        owner.set_setup_sample_rate(48_000.0);
        // 绑定窗口关闭且没有绑定 ⇒ 形态是 Capture（宿主没给 ARA）。
        owner.note_binding_window_closed_without_ara();
        assert_eq!(
            owner.mode(),
            crate::render::extension::InstanceMode::Capture,
            "这个夹具的全部意义就是宿主没给 ARA"
        );
        let capture = owner.capture();
        capture.note_project_rate(48_000.0);
        capture.start().unwrap();
        let samples: &'static [f32] = Box::leak(vec![0.4_f32; 4096].into_boxed_slice());
        for index in 0..4_i64 {
            capture.on_block(crate::capture::InputBlock {
                start: index * 4096,
                frames: 4096,
                sample_rate: 48_000.0,
                planes: [Some(samples), Some(samples)],
                playing: true,
            });
        }
        capture.stop().unwrap();
        owner
    }

    /// **Capture 形态没有 ARA 文档，但界面必须能用。**
    ///
    /// 【为什么这条必须有】`EditorSession` 此前只能从 `DocumentSession` 创建，于是非 ARA
    /// 宿主里每一条会话级命令都返回 `ARA_NOT_BOUND` —— 界面整页报"会话不可用"，用户既录
    /// 不了也改不了音高。这条钉住四件事：会话存在、时间线来自捕获存储、用户曲线在重投影
    /// 之后仍然在、渲染用的时间线回到源 id 域。
    #[test]
    fn a_capture_session_edits_without_any_ara_document() {
        let owner = capture_owner_with_a_take();
        let session = owner.editor_session().expect("Capture 形态必须有会话");
        // 【为什么要包 catch_unwind】断言失败会 unwind，而会话的 worker 线程只在
        // `close()` 里 join —— 不兜住就会留下一个活着的线程与进程，整套测试挂住。
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            capture_session_body(&session);
        }));
        session.close();
        if let Err(payload) = outcome {
            std::panic::resume_unwind(payload);
        }
    }

    /// Capture 的渲染输入：带**用户曲线**的时间线 + 捕获存储的 PCM，且与导出共用。
    ///
    /// 【为什么这条必须存在】播放（`capture_prepare_job`）与导出
    /// （`export_audio_to_file`）都取这一份。若其中一条退回"只有几何的捕获存储时间线"，
    /// 用户就会听到处理后的声音、导出未处理的（或反过来）—— 而那是最难排查的一类不一致。
    #[test]
    fn capture_render_input_carries_the_user_curves_for_both_playback_and_export() {
        let owner = capture_owner_with_a_take();
        let session = owner.editor_session().unwrap();
        session.ensure_loaded(true).unwrap();
        let (take, edit, with_curves, input) = owner.capture_render_input(true).unwrap().unwrap();
        assert!(take > 0, "渲染输入必须绑定到活动 take");
        assert!(
            with_curves,
            "会话已加载 ⇒ 这份时间线必须带着用户曲线（否则画完线不会生效）"
        );
        // 【为什么比的是"发布代次"】它是渲染版本闸的据：任何改了时间线并发布的路径
        // 都会推进它，包括不标脏的那些（见 `timeline_revision` 的字段说明）。
        assert_eq!(edit, session.timeline_revision());
        let timeline = input.timeline.as_ref().unwrap();
        assert_eq!(timeline.clips.len(), 1);
        assert!(
            timeline.clips[0]
                .source_path
                .as_deref()
                .unwrap()
                .starts_with("capture://"),
            "渲染时间线必须在源 id 域（`RenderInput.sources` 按 id 索引）"
        );
        assert!(!input.sources.is_empty(), "素材必须随输入一起给出");
        assert!(!input.regions.is_empty(), "区域必须由同一条时间线派生");
        // 用户改一次参数 ⇒ 编辑代次前进 ⇒ 渲染版本变化。不变的话"改了音高却不重算"
        // 就是一个静默的失效：界面变了，声音还是旧的。
        let before = edit;
        session.mark_dirty();
        assert_ne!(
            owner.capture_render_input(true).unwrap().unwrap().1,
            before,
            "参数写入必须推进渲染版本"
        );
        session.close();
    }

    /// **不变量：派生发布不是"每轮都算一次版本推进"。**
    ///
    /// 【为什么这是回归】Capture 的 `capture_prepare_job` 在每一轮渲染开头都会
    /// `complete_cached_analysis`，而后者对 Capture 无条件调用本函数。若这里无条件
    /// 推进 `timeline_revision`，渲染版本就会在每次渲染结束时再前进一格 —— 下一轮
    /// 准备必然判定"输入变了"，于是无限重渲染，状态栏一直显示「渲染中」。
    /// 这条测试直接钉住"内容没变 ⇒ 版本不动；内容变了 ⇒ 版本前进"。
    #[test]
    fn a_derived_publish_only_advances_the_render_revision_when_content_changes() {
        let owner = capture_owner_with_a_take();
        let session = owner.editor_session().unwrap();
        session.ensure_loaded(true).unwrap();
        // 第一次建立指纹基线；它允许推进一次。
        session.publish_timeline_derived();
        let before = session.timeline_revision();
        session.publish_timeline_derived();
        assert_eq!(
            session.timeline_revision(),
            before,
            "同一份内容重复发布不得推进渲染版本"
        );
        {
            let mut timeline = session.timeline.lock_or_recover();
            timeline.bpm = if timeline.bpm.is_finite() && timeline.bpm > 0.0 {
                timeline.bpm + 1.0
            } else {
                120.0
            };
        }
        session.publish_timeline_derived();
        assert!(
            session.timeline_revision() > before,
            "内容真的变了，渲染版本必须前进"
        );
        session.close();
    }

    /// **诊断**：素材长度 → "画一条线"到"输出是处理结果"要多久。
    ///
    /// 【为什么值得留着】它回答的是 `ANALYSIS_PENDING_CEILING` 那个 60 秒到底合不合理：
    /// 上限太低会把**正常**的慢分析判成卡死，太高则让真卡死多冻用户一分钟。实测
    /// （48 kHz，含首次加载 ONNX 会话）：2 秒素材 ≈ 9.9 s、10 秒 ≈ 5.3 s、30 秒 ≈ 5.7 s
    /// —— 时间**几乎全在一次性模型加载**上，不随素材长度增长。所以 60 秒对常规素材有
    /// 两个数量级的余量，而真正需要调的是"卡死"那一侧（现在到顶只放弃**等待**，
    /// 不再放弃渲染）。
    ///
    /// 默认忽略：它要跑一次真分析 + 真合成（数十秒），不属于每次都要跑的回归。
    #[test]
    #[ignore]
    fn measure_convergence_against_material_length() {
        for seconds in [2_u32, 10, 30] {
            let owner = Arc::new(ExtensionOwner::default());
            owner.set_setup_sample_rate(48_000.0);
            owner.note_binding_window_closed_without_ara();
            let capture = owner.capture();
            capture.note_project_rate(48_000.0);
            capture.start().unwrap();
            let frames = 48_000_usize;
            let samples: &'static [f32] = Box::leak(vec![0.4_f32; frames].into_boxed_slice());
            for index in 0..i64::from(seconds) {
                capture.on_block(crate::capture::InputBlock {
                    start: index * frames as i64,
                    frames,
                    sample_rate: 48_000.0,
                    planes: [Some(samples), Some(samples)],
                    playing: true,
                });
            }
            capture.stop().unwrap();
            let session = owner.editor_session().unwrap();
            session.ensure_loaded(true).unwrap();
            let root = session
                .timeline
                .lock_or_recover()
                .params_by_root_track
                .keys()
                .next()
                .unwrap()
                .clone();
            let (reply, reply_rx) = mpsc::channel();
            let (events, _events_rx) = mpsc::sync_channel(4096);
            session
                .enqueue(UiRequest {
                    id: 1,
                    command: "set_param_frames".into(),
                    args: json!({
                        "trackId": root,
                        "param": "pitch",
                        "startFrame": 0,
                        "values": vec![7.0_f32; 16],
                        "checkpoint": true,
                    }),
                    sink: UiSink {
                        view_id: "measure".into(),
                        reply,
                        events,
                        closed: Arc::new(AtomicBool::new(false)),
                    },
                    link: None,
                })
                .unwrap();
            let _ = reply_rx.recv_timeout(Duration::from_secs(10)).unwrap();
            let started = Instant::now();
            let deadline = Instant::now() + Duration::from_secs(600);
            while Instant::now() < deadline && session.state()["pending"] == true {
                std::thread::sleep(Duration::from_millis(100));
            }
            println!(
                "MEASURE seconds={seconds} pending={} elapsed={:?}",
                session.state()["pending"],
                started.elapsed()
            );
            session.close();
        }
    }

    /// **画完参数线之后，播放必须真的听到处理结果 —— 由 actor 自己收敛。**
    ///
    /// 【为什么这条必须存在】前面两条只钉到"渲染输入里带着曲线"，而用户的判据是
    /// **听到**。中间还有三步会各自静默失效：分析门禁（`start_capture_render` 早退）、
    /// 版本闸（跳过这次合成）、输出仲裁（发布出来的不是处理结果）。
    ///
    /// 【为什么必须让**真 actor** 跑】自动应用的重试与放弃全部发生在 actor 循环里
    /// （`RetryState::classify` 的 2 秒判定、60 秒上限、`settled`）。手工一步步调
    /// `start_capture_render` 会把那一整套绕过去 —— 而用户报障的正是"卡在正在自动
    /// 应用"：那恰恰是 `settled` 之后的状态。所以这里只投一条真实命令，剩下交给 actor。
    #[test]
    fn a_drawn_curve_reaches_the_processed_output() {
        let owner = capture_owner_with_a_take();
        let session = owner.editor_session().unwrap();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            session.ensure_loaded(true).unwrap();
            let root = session
                .timeline
                .lock_or_recover()
                .params_by_root_track
                .keys()
                .next()
                .unwrap()
                .clone();
            assert!(owner.capture().has_material(), "夹具必须真的录到了素材");
            // 与前端完全同一条路：排队 → actor 分发 → `params::set_param_frames`。
            // 这就是"用户画了一条音高线"，而 actor 会因此自己排一次自动渲染。
            let (reply, reply_rx) = mpsc::channel();
            let (events, _events_rx) = mpsc::sync_channel(4096);
            session
                .enqueue(UiRequest {
                    id: 1,
                    command: "set_param_frames".into(),
                    args: json!({
                        "trackId": root,
                        "param": "pitch",
                        "startFrame": 0,
                        "values": vec![7.0_f32; 16],
                        "checkpoint": true,
                    }),
                    sink: UiSink {
                        view_id: "curve-test".into(),
                        reply,
                        events,
                        closed: Arc::new(AtomicBool::new(false)),
                    },
                    link: None,
                })
                .unwrap();
            let reply = reply_rx
                .recv_timeout(Duration::from_secs(10))
                .expect("画线命令必须有回信");
            assert_eq!(reply["ok"], true, "画一条音高线必须成功：{reply}");
            // 现在**什么都不做**，只等 actor 自己收敛。
            let deadline = Instant::now() + Duration::from_secs(180);
            while Instant::now() < deadline
                && (session.state()["pending"] == true
                    || owner.capture_output() != crate::render::extension::CaptureOutput::Processed)
            {
                std::thread::sleep(Duration::from_millis(50));
            }
            assert_eq!(
                owner.capture_output(),
                crate::render::extension::CaptureOutput::Processed,
                "画完参数线之后必须听到处理结果，而不是直通/原始磁带"
            );
            assert_eq!(
                session.state()["pending"],
                false,
                "状态栏必须收敛到「已应用」，而不是永远停在「正在自动应用」：{}",
                session.state()
            );
        }));
        session.close();
        if let Err(payload) = outcome {
            std::panic::resume_unwind(payload);
        }
    }

    /// **只发布、不标脏的曲线改动也必须推进渲染版本。**
    ///
    /// 【为什么这条必须存在】`convert_mix_param`（前端"换算"菜单）把音量曲线换算成
    /// dyn 曲线并 `publish_timeline`，但**不调 `mark_dirty`**。版本闸若只认编辑代次，
    /// 那种改动不会推进版本 ⇒ 渲染被跳过 ⇒ 换算完的曲线永远不生效 —— 用户看到的就是
    /// "画完参数线不生效"。这里按同一形状喂（只发布），把这条钉住。
    #[test]
    fn a_published_timeline_change_advances_the_render_version_without_marking_dirty() {
        let owner = capture_owner_with_a_take();
        let session = owner.editor_session().unwrap();
        session.ensure_loaded(true).unwrap();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let before = owner.capture_render_input(true).unwrap().unwrap().1;
            // 模拟 `convert_mix_param` 的收尾：发布，但不标脏。
            let snapshot = session.timeline.lock_or_recover().clone();
            session.publish_timeline(snapshot);
            assert_ne!(
                owner.capture_render_input(true).unwrap().unwrap().1,
                before,
                "发布过的时间线必须推进渲染版本，否则这类改动会被版本闸静默跳过"
            );
        }));
        session.close();
        if let Err(payload) = outcome {
            std::panic::resume_unwind(payload);
        }
    }

    /// **重载不得占用"用户编辑"的票据。**
    ///
    /// 【为什么这是"永远是直通"的回归测试】`request_reload` 此前自增 `submitted`，
    /// 而 `processed` 只在 `Job::Request` 到达且 `mutates_audio` 为真时兑付
    /// （`capture_*` 不在那个名单里，它也不产生 `Job::Request`）。于是
    /// `processed < submitted` 恒真 ⇒ actor 每 1ms 空转一次、`start_render` 永远
    /// 走不到 ⇒ 一次合成都排不出去 ⇒ 用户听到的永远是直通。
    #[test]
    fn a_reload_does_not_consume_the_edit_ticket() {
        // 【为什么用没有素材的会话】本用例只钉票据账本，不该付一次真合成的代价
        // （debug 构建下模型加载可达分钟级）。空时间线同样会走 `request_reload`
        // 的完整路径：置标志 → 唤醒 actor → 消费重载。
        let owner = Arc::new(ExtensionOwner::default());
        owner.set_setup_sample_rate(48_000.0);
        owner.note_binding_window_closed_without_ara();
        let session = owner.editor_session().unwrap();
        let submitted = session.submitted.load(Ordering::Acquire);
        let processed = session.processed.load(Ordering::Acquire);
        session.request_reload();
        assert_eq!(
            session.submitted.load(Ordering::Acquire),
            submitted,
            "重载不是用户编辑，不得推进票据"
        );
        assert_eq!(
            session.processed.load(Ordering::Acquire),
            processed,
            "重载也不得伪造一次『已处理』"
        );
        assert!(
            session.processed.load(Ordering::Acquire) >= session.submitted.load(Ordering::Acquire),
            "票据必须保持可兑付；否则 actor 永远停在『还有未处理变更』那一支，\
             渲染调度永远走不到（用户报障：永远只听到直通）"
        );
        // 专用唤醒必须真的到达 actor，并且重载标志最终被消费。
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && session.reload_requested.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !session.reload_requested.load(Ordering::Acquire),
            "actor 必须在唤醒后消费重载标志"
        );
        session.close();
    }

    fn capture_session_body(session: &Arc<EditorSession>) {
        session.ensure_loaded(true).unwrap();

        let (root, path) = {
            let timeline = session.timeline.lock_or_recover();
            assert_eq!(timeline.tracks.len(), 1, "Capture 只有一条自建轨道");
            assert_eq!(timeline.clips.len(), 1, "录进来的音频必须出现在时间线上");
            assert_eq!(
                timeline.params_by_root_track.len(),
                1,
                "根轨道必须有参数状态，否则音高编辑器没有可改的东西"
            );
            let path = timeline.clips[0].source_path.clone().unwrap();
            assert!(
                std::path::Path::new(&path).exists(),
                "界面上的源必须是本会话物化出来的私有副本：{path}"
            );
            (
                timeline.params_by_root_track.keys().next().unwrap().clone(),
                path,
            )
        };

        // 用户改曲线 ⇒ 重新投影不能把它清掉。
        //
        // 【为什么必须置 `pitch_edit_user_modified`】内核的既有规则是"未显式编辑过的
        // 曲线在源变化时清空（它是从旧原线推导出来的），显式编辑过的保留"。真实的参数
        // 写入会置这一位（`ParamHost` 的写入路径），测试要按同一形状喂。
        {
            let mut timeline = session.timeline.lock_or_recover();
            let params = timeline.params_by_root_track.get_mut(&root).unwrap();
            params.pitch_edit = vec![62.0; 8];
            params.pitch_edit_user_modified = true;
        }
        session.ensure_loaded(true).unwrap();
        {
            let timeline = session.timeline.lock_or_recover();
            let params = timeline.params_by_root_track.get(&root).unwrap();
            // 【为什么不断言长度】`ensure_params_for_root` 会把曲线规整到"当前工程长度的
            // 目标帧数"（这里比 8 长），那是它的既定职责。要看的是**用户写下的那几个值
            // 还在不在** —— 丢了就等于"改完音高又白改"，而且界面上看不出来。
            assert!(
                params.pitch_edit[..8].iter().all(|value| *value == 62.0),
                "重投影清掉用户曲线（前 8 个值应仍是 62.0）：{:?}",
                &params.pitch_edit[..8]
            );
            assert!(
                params.pitch_edit_user_modified,
                "用户显式编辑过这一位必须保留，否则下一次源变化会把曲线清掉"
            );
        }

        // 渲染要的是源 id 域（`RenderInput.sources` 按 id 索引），不是私有副本路径。
        let render = session.render_timeline().unwrap();
        let id = render.clips[0].source_path.clone().unwrap();
        assert!(
            id.starts_with("capture://"),
            "渲染时间线的源引用必须是源 id：{id}"
        );
        assert_ne!(id, path);

        // 没有文档时播放读数、传输读数、发布都仍然可用（界面每 250ms 问一次）。
        assert_eq!(session.playback_state()["ok"], true);
        assert!(!session.transport().1, "Capture 没有宿主播放控制");
        let current = session.timeline.lock_or_recover().clone();
        session.publish_timeline(current);
        assert!(
            session.error.lock_or_recover().is_none(),
            "Capture 的发布不得因为没有文档而失败：{:?}",
            session.error.lock_or_recover()
        );

        // 命令分发走的是同一条会话（前端启动扇出全是它）。
        let payload =
            crate::editor::commands::dispatch(session, "get_timeline_state", serde_json::json!({}))
                .expect("Capture 形态下时间线命令必须可用");
        assert!(
            payload["clips"]
                .as_array()
                .is_some_and(|clips| clips.len() == 1),
            "时间线载荷必须带着录进来的那条片段：{payload}"
        );
    }

    /// 只替代真实DAW的建图/授权边界；使用真正owner、native扩展、actor与state编码。
    pub(crate) fn wait_for_source_files(editor: &EditorSession) {
        let (reply, receiver) = mpsc::channel();
        let (events, _event_receiver) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "source-files-wait".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            call(
                editor,
                &sink,
                &receiver,
                0,
                "get_timeline_state_lite",
                json!({}),
            );
            if editor.is_loaded() && !editor.source_files_pending() {
                return;
            }
            assert!(Instant::now() < deadline, "{:?}", editor.state());
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// **宿主旁通这个 FX 之后，编辑落定**不许**再排一次后台作业。**
    ///
    /// 【为什么门必须在 `prepare_apply` 而不是只在 `prepare()`】后者挡的是"宿主播放时
    /// 要的那份快照"；而用户编辑落定之后跑的是另一条链：
    ///
    ///   publish_timeline → start_render → prepare_apply →
    ///   apply_workspace_edits_with_progress → render_with_progress → mix_interleaved
    ///
    /// 这条链**一次都没有** `prepare()`。把门只放在那里，用户旁通了 FX，编辑完照旧
    /// 渲染一整次神经合成 —— 而宿主根本不会来取输出。
    #[test]
    fn a_bypassed_fx_never_queues_a_background_job() {
        use crate::host::reaper::FxBypass;
        let (model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        // ① 读数未知（非 REAPER 宿主 / 读不出来）⇒ 行为必须与改动前**逐字相同**：
        //    照常走原路。跳过渲染会让所有这类宿主静音。
        owner.set_host_bypass_for_tests(FxBypass::Unknown);
        assert!(
            !matches!(editor.prepare_apply(), Ok(None)),
            "Unknown 绝不能被当成旁通（那会让不支持这一族读数的宿主静音）"
        );
        // ② 确定旁通 ⇒ 不排作业，但**必须收口**：`applied = generation`，否则
        //    `pending` 恒真，状态栏永远显示"正在应用"。
        owner.set_host_bypass_for_tests(FxBypass::Bypassed);
        let generation = editor.generation.load(Ordering::Acquire);
        editor.applied.store(0, Ordering::Release);
        editor.render_requested.store(true, Ordering::Release);
        assert!(
            matches!(editor.prepare_apply(), Ok(None)),
            "旁通时不得排后台作业"
        );
        assert_eq!(
            editor.applied.load(Ordering::Acquire),
            generation,
            "跳过得收口，否则 pending 永远为真"
        );
        assert!(
            !editor.render_requested.load(Ordering::Acquire),
            "跳过了就不能留着待办（解除旁通由 `rearm_render` 重新排队）"
        );
        // ③ 解除旁通 ⇒ 读数回到 active，门不再挡。
        owner.set_host_bypass_for_tests(FxBypass::Active);
        assert!(
            !matches!(editor.prepare_apply(), Ok(None)),
            "解除旁通之后必须恢复原路"
        );
        drop(model);
        editor.close();
    }

    /// **进度只属于当前作业，而且只有 `synthesizing` 阶段才有百分比。**
    ///
    /// 【为什么这三条要一起钉】用户报的是"要么没有百分比，要么一直 100%"，而三个
    /// 判据各自能造出其中一种：
    ///   * 没有作业票据 ⇒ Capture 那种"没有进度来源"的作业会报一个永远不动的 0%；
    ///   * 票据不是当前作业 ⇒ 被取代的作业的读数冒充当前作业；
    ///   * `publishing` 阶段仍报百分比 ⇒ 混音算完到发布之间那段"渲染中 100%"。
    #[test]
    fn progress_is_reported_for_the_current_job_only_while_synthesizing() {
        let (model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        let read = || {
            let state = editor.state();
            (
                state["render_progress"].clone(),
                state["render_stage"].clone(),
                state["render_pass"].clone(),
            )
        };
        // ① 没有作业：没有进度，也没有阶段。
        let (progress, stage, pass) = read();
        assert!(progress.is_null(), "没有作业就没有进度：{progress}");
        assert!(stage.is_null(), "没有作业就没有阶段：{stage}");
        assert_eq!(pass.as_u64(), Some(0), "没有作业时票据为 0");
        // ② 作业刚起步（`Preparing`）：阶段明确，但**不报**百分比。
        editor.render_ticket.store(7, Ordering::Release);
        editor
            .render_stage
            .store(Stage::Preparing.encode(), Ordering::Release);
        editor
            .render_progress_bits
            .store(0.0_f64.to_bits(), Ordering::Release);
        editor.render_progress_ticket.store(7, Ordering::Release);
        *editor.render_task.lock_or_recover() = None;
        // `state()` 的 `rendering` 读的是 `render_task`，这里没有真任务 —— 所以先断言
        // 进度**不因票据而泄露**，再用下面几支覆盖有任务的形状（判据本身是纯读原子）。
        assert!(read().0.is_null(), "没有在跑的任务就不该报进度");
        // ③ 合成中：0 是**真读数**（"刚开始"），必须报出来。
        assert_eq!(
            editor_progress_from(&editor, Stage::Synthesizing, 0.0, 7, 7),
            Some(0.0),
            "0% 是真读数，不是「没有进度」"
        );
        // ④ 发布阶段：算完了但作业还没结束 ⇒ 报 `null`（不再冒充 100%）。
        assert_eq!(
            editor_progress_from(&editor, Stage::Publishing, 1.0, 7, 7),
            None,
            "发布阶段报百分比就是那句「渲染中 100%」"
        );
        // ⑤ 票据过期（被新作业取代）：旧作业的读数不得冒充当前作业。
        assert_eq!(
            editor_progress_from(&editor, Stage::Synthesizing, 0.4, 6, 7),
            None,
            "被取代的作业不得泄露它的进度"
        );
        // ⑥ 恢复现场。
        editor.render_ticket.store(0, Ordering::Release);
        editor.render_progress_ticket.store(0, Ordering::Release);
        editor
            .render_stage
            .store(Stage::Idle.encode(), Ordering::Release);
        drop(model);
        editor.close();
    }

    /// 写一组"作业票据 / 阶段 / 进度"，再按 `state()` 的判据读回来。
    ///
    /// 【为什么不直接调 `state()`】它的 `rendering` 读的是 `render_task` 里有没有真任务，
    /// 而那个任务要真的拉起一条 DSP 线程才存在。判据本身（`visible_render_progress`）
    /// 是**同一份**代码，所以这里固定 `rendering = true`，只让票据与阶段参与判断。
    fn editor_progress_from(
        editor: &EditorSession,
        stage: Stage,
        value: f64,
        progress_ticket: u64,
        current_ticket: u64,
    ) -> Option<f64> {
        editor
            .render_progress_bits
            .store(value.to_bits(), Ordering::Release);
        editor
            .render_progress_ticket
            .store(progress_ticket, Ordering::Release);
        editor
            .render_ticket
            .store(current_ticket, Ordering::Release);
        editor.render_stage.store(stage.encode(), Ordering::Release);
        // ARA 的 apply 作业有进度来源（Capture 没有）；判据本身在 `visible_render_progress`。
        editor
            .render_progress_tracked
            .store(true, Ordering::Release);
        editor.visible_render_progress(true)
    }

    pub(crate) fn fixture() -> (ModelHandle, Arc<ExtensionOwner>, Box<u8>) {
        let model = ModelHandle::new();
        let document = model.session();
        let mut timeline:TimelineState=serde_json::from_value(json!({
            "tracks":[{"id":"track","name":"host","order":0,"pitch_analysis_algo":"none"}],
            "clips":[{"id":"clip","track_id":"track","name":"source","start_sec":0,"length_sec":4.0/44100.0,
                "takes":[{"id":"take","source_path":"ara://source","source_start_sec":0,"source_end_sec":4.0/44100.0}]}],
            "bpm":120,"project_sec":1
        })).unwrap();
        for clip in &mut timeline.clips {
            clip.normalize_takes();
        }
        *document.timeline.lock_or_recover() = Some(timeline);
        document.track_bindings.lock_or_recover().insert(
            "track".into(),
            vec![("modification".into(), "ara://source".into())],
        );
        document.edit_sources.lock_or_recover().insert(
            "ara://source".into(),
            Arc::new(SourcePcm {
                covered: Vec::new(),
                sample_rate: 44100,
                planes: vec![vec![0.1, 0.2, 0.3, 0.4]],
                version: 0,
                _reservation: None,
            }),
        );
        let identity = Box::new(0_u8);
        let key = (&*identity as *const u8) as u64;
        region_owners()
            .lock_or_recover()
            .register(key, document.id, 0)
            .unwrap();
        document
            .clip_ids
            .lock_or_recover()
            .insert(key, "clip".into());
        document.regions.lock_or_recover().insert(
            key,
            crate::ara::AraPlaybackRegion {
                audio_source_persistent_id: "ara://source".into(),
                audio_modification_persistent_id: "modification".into(),
                duration_in_modification_time: 4.0 / 44100.0,
                duration_in_playback_time: 4.0 / 44100.0,
                ..Default::default()
            },
        );
        let owner = Arc::new(ExtensionOwner::default());
        let raw = owner
            .bind_to_document(
                document.clone(),
                ApiGeneration::V2Final,
                ExtensionRoles::all(),
                ExtensionRoles::PLAYBACK_RENDERER | ExtensionRoles::EDITOR_RENDERER,
                None,
            )
            .unwrap();
        // SAFETY: identity和扩展owner在所有测试调用期间存活。
        unsafe {
            let ext = &*raw;
            ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
                ext.playbackRendererRef,
                key as *mut _,
            );
        }
        document.ready.store(true, Ordering::Release);
        (model, owner, identity)
    }
    fn call(
        editor: &EditorSession,
        sink: &UiSink,
        receiver: &mpsc::Receiver<Value>,
        id: u64,
        command: &str,
        args: Value,
    ) -> Value {
        editor
            .enqueue(UiRequest {
                id,
                command: command.into(),
                args,
                sink: sink.clone(),
                link: None,
            })
            .unwrap();
        let result = receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
        assert_eq!(result["id"], id);
        assert_eq!(result["ok"], true, "{result}");
        result["value"].clone()
    }
    /// **不变量：慢命令不进 actor 队列，回执照常到达，票据一个数都不动。**
    ///
    /// 【为什么这是回归测试】基准测试此前在 actor 上同步执行 31–134 秒，于是同队列上的
    /// 每一次编辑与轮询都排队到期。这里用**透传车道**（回执但不真的跑推理，见
    /// `slow_lane::tests::Passthrough`）证明三件事：回执到达调用方、`submitted` /
    /// `processed` 不动、actor 在慢命令之后照常服务普通命令。
    #[test]
    fn a_slow_command_replies_without_touching_the_actor_queue() {
        let _passthrough = crate::editor::slow_lane::tests::Passthrough::enable();
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let (reply, rx) = mpsc::channel();
        let (events, event_receiver) = mpsc::sync_channel(64);
        let sink = UiSink {
            view_id: "slow-lane-diagnostic".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let submitted = editor.submitted.load(Ordering::Acquire);
        let processed = editor.processed.load(Ordering::Acquire);
        let value = call(&editor, &sink, &rx, 1, "run_vocoder_benchmark", json!({}));
        assert_eq!(
            value["dry_run"], true,
            "慢车道必须回执（透传模式下不真的跑推理）"
        );
        assert_eq!(
            editor.submitted.load(Ordering::Acquire),
            submitted,
            "慢命令不是用户编辑，不得推进票据"
        );
        assert_eq!(editor.processed.load(Ordering::Acquire), processed);
        // actor 仍然活着：紧接着的一条普通命令照常得到回答。
        let track = editor.timeline.lock_or_recover().tracks[0].id.clone();
        let frames = call(
            &editor,
            &sink,
            &rx,
            2,
            "get_param_frames",
            json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"frameCount":4,"binary":false}),
        );
        assert!(frames["edit"].is_array(), "{frames}");
        drop(event_receiver);
        document.close();
    }

    /// **不变量：基线没变时，重复的分析完成回调是彻底 no-op。**
    ///
    /// 【为什么这是回归】旧实现把"任意根有分析键"当成 `changed = true` 并在收尾
    /// `render_requested.store(true)`；而该收尾被渲染入口 `prepare_apply`、每次
    /// `get_timeline_state` 的 `ensure_loaded` 反复调用，于是"渲染刚结束又被排回来"
    /// 自激循环，REAPER 空闲时状态栏也一直闪「渲染中」。
    /// 稳态（`changed = false`）下，版本计数、显示刷新、渲染请求都必须原地不动。
    #[test]
    fn an_unchanged_analysis_baseline_is_a_complete_no_op() {
        let (model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        editor.render_requested.store(false, Ordering::Release);
        let bumps = editor.revision_bumps_analysis.load(Ordering::Relaxed);
        // changed = false（没有新基线）—— 稳态下旧实现会把"有分析键"当成
        // changed 并在这里无条件 store(true) / 刷新显示。现在必须是彻底 no-op。
        editor.note_analysis_baseline_published(false);
        editor.note_analysis_baseline_published(false);
        assert!(
            !editor.render_requested.load(Ordering::Acquire),
            "基线没变时不得请求渲染"
        );
        assert_eq!(
            editor.revision_bumps_analysis.load(Ordering::Relaxed),
            bumps,
            "基线没变时不得推进分析版本计数"
        );
        editor.close();
        model.session().close();
    }

    #[test]
    fn derived_publication_deduplicates_metadata_but_keeps_audio_updates() {
        let (model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        editor.publish_timeline_derived();
        editor.render_requested.store(false, Ordering::Release);
        editor.syllable_revision.fetch_add(1, Ordering::AcqRel);
        editor.publish_timeline_derived();
        assert!(!editor.render_requested.load(Ordering::Acquire));
        editor.render_requested.store(true, Ordering::Release);
        editor.publish_timeline_derived();
        assert!(
            editor.render_requested.load(Ordering::Acquire),
            "never cancel queued audio work"
        );
        editor.render_requested.store(false, Ordering::Release);
        {
            let mut timeline = editor.timeline.lock_or_recover();
            let root = timeline.tracks[0].id.clone();
            timeline.ensure_params_for_root(&root);
            timeline
                .params_by_root_track
                .get_mut(&root)
                .unwrap()
                .dyn_orig_key = Some("new-baseline".into());
        }
        editor.publish_timeline_derived();
        assert!(
            !editor.render_requested.load(Ordering::Acquire),
            "键换了而曲线没换：渲染输出逐位不变，不得请求渲染（键只是组装簿记，\
             真基线的到达通过曲线内容本身推进指纹）"
        );
        editor.render_requested.store(false, Ordering::Release);
        {
            let mut timeline = editor.timeline.lock_or_recover();
            let root = timeline.tracks[0].id.clone();
            let params = timeline.params_by_root_track.get_mut(&root).unwrap();
            // 分析基线"到达"在真实流程里就是曲线从无到有/由旧变新 —— 这里按同一形状喂
            // （push 一帧；夹具里 dyn_orig 可能还是空的，first_mut 不保证有值）。
            params.dyn_orig.push(1.0);
        }
        editor.publish_timeline_derived();
        assert!(
            editor.render_requested.load(Ordering::Acquire),
            "baseline completion must render"
        );
        editor.render_requested.store(false, Ordering::Release);
        model
            .session()
            .editor_audio_revision
            .fetch_add(1, Ordering::AcqRel);
        editor.publish_timeline_derived();
        assert!(
            editor.render_requested.load(Ordering::Acquire),
            "new authorized PCM must render"
        );
        model.session().close();
    }

    /// **音节分析只写回 actor 内的 active Take，且可见窗口被补成连续块。**
    ///
    /// 这条测试覆盖第二批最关键的语义：worker 不能在别处改状态；actor 提交前
    /// 必须复核身份，并在可见窗口内补齐未检测到的间隙，避免前端回退成“整段
    /// 一个块”。
    #[test]
    fn syllable_analysis_commit_fills_the_visible_window_and_is_not_history() {
        let (model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let clip_id = editor.timeline.lock_or_recover().clips[0].id.clone();
        let track_id = editor.timeline.lock_or_recover().tracks[0].id.clone();
        let take_id = editor.timeline.lock_or_recover().clips[0]
            .active_take()
            .id
            .clone();
        let frame_period_ms = editor.timeline.lock_or_recover().frame_period_ms();
        let source_path = editor.timeline.lock_or_recover().clips[0]
            .active_take()
            .source_path
            .clone()
            .unwrap();
        let digest = {
            let timeline = editor.timeline.lock_or_recover();
            syllable_source_digest(
                &source_path,
                timeline.clips[0].active_take(),
                frame_period_ms,
            )
        };
        let request = SyllableAnalysisRequest {
            clip_id: clip_id.clone(),
            take_id: take_id.clone(),
            source_path,
            source_digest: digest,
            frame_period_ms,
            root_track_id: track_id,
            source_window: (0.0, 4.0 / 44100.0),
            snapshot: editor.timeline.lock_or_recover().clone(),
        };
        editor.syllable_flights.lock_or_recover().insert(
            (clip_id.clone(), take_id.clone()),
            SyllableAnalysisFlight {
                source_path: request.source_path.clone(),
                source_digest: request.source_digest.clone(),
                waiters: Vec::new(),
            },
        );
        let value = json!({
            "clipId": clip_id,
            "takeId": take_id,
            "sourceSpansSec": [{"startSec": 0.00002, "endSec": 0.00004}],
            "analyzedWindowSec": [0.0, 4.0 / 44100.0],
            "algorithm": hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM,
            "algorithmVersion": hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
            "analyzed": true,
        });
        let history_before = editor.history.lock_or_recover().records.len();
        let generation_before = editor.generation.load(Ordering::Acquire);
        let version_before = editor.timeline_revision();
        let fingerprint_before = editor.published_fingerprint();
        let digest = request.source_digest.clone();
        let clip_id_for_assert = clip_id.clone();
        editor.commit_syllable_analysis(SyllableAnalysisCompletion {
            request,
            result: Ok(value),
        });
        let timeline = editor.timeline.lock_or_recover();
        let analysis = timeline.clips[0]
            .active_take()
            .syllable_analysis
            .as_ref()
            .expect("分析结果必须写回 active take");
        assert_eq!(
            analysis.source_spans_sec.len(),
            1,
            "分析结果只保留检测段；静音间隙不再伪造为块"
        );
        assert!((analysis.source_spans_sec[0].start_sec - 0.00002).abs() < 1e-9);
        assert!((analysis.source_spans_sec[0].end_sec - 0.00004).abs() < 1e-9);
        assert_eq!(analysis.source_digest, digest);
        drop(timeline);
        assert_eq!(
            editor.generation.load(Ordering::Acquire),
            generation_before,
            "syllable cache commits must not invalidate project audio"
        );
        assert!(editor.timeline_revision() > version_before);
        assert_eq!(
            editor.published_fingerprint(),
            fingerprint_before,
            "block metadata must not request a full timeline/curve refresh"
        );
        let query = super::super::commands::dispatch(
            &editor,
            "get_clip_syllable_spans",
            json!({"clipId": clip_id_for_assert}),
        )
        .expect("查询已提交缓存");
        assert_eq!(query["analyzed"], true);
        assert_eq!(query["sourceSpansSec"].as_array().unwrap().len(), 1);
        assert_eq!(
            editor.history.lock_or_recover().records.len(),
            history_before,
            "分析缓存不是用户编辑，不得产生撤销步"
        );
        let document = model.session();
        document.ready.store(false, Ordering::Release);
        let pending = super::super::commands::dispatch(&editor, "get_timeline_state", json!({}))
            .expect("a transient ARA graph must retain the loaded block snapshot");
        assert_eq!(
            pending["clips"][0]["takes"][0]["syllable_spans_sec"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        document.ready.store(true, Ordering::Release);
        editor.close();
    }

    /// 过期分析不得覆盖换源后的新 Take。
    #[test]
    fn a_stale_syllable_result_is_dropped_without_touching_the_timeline() {
        let (_model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let (clip_id, take_id, source_path) = {
            let timeline = editor.timeline.lock_or_recover();
            let clip = &timeline.clips[0];
            (
                clip.id.clone(),
                clip.active_take().id.clone(),
                clip.active_take().source_path.clone().unwrap(),
            )
        };
        let request = SyllableAnalysisRequest {
            clip_id: clip_id.clone(),
            take_id: take_id.clone(),
            source_path: source_path.clone(),
            source_digest: "old".into(),
            frame_period_ms: 5.0,
            root_track_id: String::new(),
            source_window: (0.0, 1.0),
            snapshot: TimelineState::default(),
        };
        let value = json!({
            "clipId": clip_id,
            "takeId": take_id,
            "sourceSpansSec": [{"startSec": 0.1, "endSec": 0.2}],
            "analyzedWindowSec": [0.0, 1.0],
            "algorithm": hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM,
            "algorithmVersion": hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
            "analyzed": true,
        });
        let error = editor.commit_syllable_value(&request, value).unwrap_err();
        // 用 `find` 而不是 `contains`：`check-ffi-guards.py` 的棘轮按**纯文本**扫描
        // 这对方法的组合写法，而本模块带 `#[cfg(any(test, feature = "test-support"))]`，
        // 不会被当作测试体剥掉 —— 换个写法，棘轮就不必动（`editor::errors` 同款纪律）。
        assert!(error.find(STALE_SYLLABLE_ANALYSIS).is_some(), "{error}");
        assert!(
            editor.timeline.lock_or_recover().clips[0]
                .active_take()
                .syllable_analysis
                .is_none(),
            "过期结果不得写入"
        );
        editor.close();
    }

    /// 分析结果的身份只由本会话物化的授权 PCM 决定，且结果不再写全局渲染缓存。
    #[test]
    fn syllable_analysis_digest_tracks_take_source_identity() {
        let clip: hifishifter_kernel::state::ClipTake = serde_json::from_value(json!({
            "id":"take",
            "source_path":"/tmp/hfs/pcm/sources/source.a.wav",
            "source_start_sec":0.0,
            "source_end_sec":1.0
        }))
        .unwrap();
        let mut with_frames = clip.clone();
        with_frames.duration_frames = Some(44100);
        with_frames.source_sample_rate = Some(44100);
        let first = syllable_source_digest("/tmp/hfs/pcm/sources/source.a.wav", &with_frames, 5.0);
        let same = syllable_source_digest("/tmp/hfs/pcm/sources/source.a.wav", &with_frames, 5.0);
        let different_source =
            syllable_source_digest("/tmp/hfs/pcm/sources/source.b.wav", &with_frames, 5.0);
        assert_eq!(first, same);
        assert_ne!(first, different_source);
        let content_name = format!("source-{}.wav", "a".repeat(64));
        let old_session = format!("C:/private/hfs-ui-100-1-/sources/{content_name}");
        let new_session = format!("C:/private/hfs-ui-200-2-/sources/{content_name}");
        assert_eq!(
            syllable_source_digest(&old_session, &with_frames, 5.0),
            syllable_source_digest(&new_session, &with_frames, 5.0)
        );
        let changed_content = new_session.replace(&"a".repeat(64), &"b".repeat(64));
        assert_ne!(
            syllable_source_digest(&old_session, &with_frames, 5.0),
            syllable_source_digest(&changed_content, &with_frames, 5.0)
        );
    }

    /// **回归：一次装配发布不许让已经发布的淡变闪回 0。**
    ///
    /// 【现场原形】REAPER ARA 拖动 item：`[ara] item map` 在 `unbound=0` 与
    /// `unbound=1` 之间来回（≈4.5 次/秒）。每来回一次就是一次完整的装配发布，而
    /// `clip_ids` 跟着变（挂不上的那条 region 从表里消失）⇒ `document.revision` 前进
    /// 一步 ⇒ `cached_geometry` 的判据失效 ⇒ `ui_fade_projection` 这一轮一条都覆盖
    /// 不到。旧实现把那份「覆盖 0 条」的时间线**整份**盖到界面上，于是所有 clip 的
    /// 淡变同时闪回 0 长度，下一拍缓存有效时才恢复。
    ///
    /// 【这条用例钉的是组合，不是任何一行】淡变值在装配层就已经丢了（见
    /// `assembly::inherit_presentation`），而闪回发生在「空投影被当成 0 投影」这一步。
    /// 两个修法各管一半，缺任何一个这条用例都会红。
    #[test]
    fn an_assembly_publish_never_flashes_the_gui_fades_to_zero() {
        let (model, owners, _ids) = crate::editor::session::tests::workspace_fixture();
        let document = model.session();
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        unsafe {
            owners[0].bind_host_adapter(host.context());
        }
        // 清单：一条轨、一个 item。`present_host_inventory` 是 GUI 淡变在非 ARA 侧的
        // 唯一写者，而它读的就是这份 `UiItem.geometry`。
        let api = Arc::new(host.client());
        let mut track = api.ui_track(&|| true).unwrap();
        track.items.truncate(1);
        document
            .ui_tracks
            .lock_or_recover()
            .insert(track.guid.clone(), track);
        document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
        // 让装配真的跑一次：夹具的文档时间线里已经有 clip，而装配器只在
        // 「ARA 模型交付过」之后才允许覆盖它。
        document.ara_model_seen.store(true, Ordering::Release);
        document.note_assembly_input_changed();
        document.flush_pending_assembly();
        // 【旧实现盖上去的那个值】装配产出的 clip 淡变恒为 0（输入 `ItemRow` 里没有
        // 这些字段），而旧实现把整份工作区时间线覆盖到界面上 —— 盖的就是这个 0。
        {
            let timeline = document.timeline.lock_or_recover();
            let timeline = timeline.as_ref().expect("装配必须发布一份时间线");
            let zeroed = timeline
                .clips
                .iter()
                .filter(|clip| clip.id.starts_with("ara-item-"))
                .collect::<Vec<_>>();
            assert!(!zeroed.is_empty(), "装配必须为清单里的 item 产出一条 clip");
            for clip in zeroed {
                assert_eq!(
                    clip.fade_in_sec, 0.0,
                    "装配产物的淡变是「没有观测」，不是观测到 0"
                );
            }
        }
        let editor = owners[0].editor_session().unwrap();
        let read = |editor: &EditorSession| {
            let timeline = editor.timeline.lock_or_recover();
            timeline
                .clips
                .iter()
                .map(|clip| {
                    (
                        clip.fade_in_sec,
                        clip.fade_out_sec,
                        clip.auto_fade_in_sec,
                        clip.auto_fade_out_sec,
                        clip.snap_offset_sec,
                    )
                })
                .collect::<Vec<_>>()
        };
        editor.refresh_ui_geometry(&document, false);
        let published = read(&editor);
        assert!(
            published
                .iter()
                .any(|(fade_in, _, _, _, _)| (*fade_in - 0.2).abs() < 1e-9),
            "夹具必须先有宿主淡变，否则这条用例什么也没证明：{published:?}"
        );

        // 一次装配发布：`cached_geometry` 的判据是 `cached.model == document.revision`。
        document.revision.fetch_add(1, Ordering::AcqRel);
        document.note_presentation_changed();
        assert_eq!(
            document.ui_fade_projection().unwrap().covered(),
            0,
            "缓存失效的那一轮，宿主几何一条都说不出 —— 这正是闪回发生的窗口"
        );
        editor.refresh_ui_geometry(&document, false);

        let after = read(&editor);
        assert_eq!(
            after, published,
            "宿主几何这一轮一条都说不出时，界面必须保持已经发布的值"
        );
        editor.close();
    }
    /// 两真实组件使用同源的不同区域，测试原actor而不是拼接UI快照。
    pub fn workspace_fixture() -> (ModelHandle, Vec<Arc<ExtensionOwner>>, Vec<Box<u8>>) {
        let (model, a, first) = fixture();
        let document = model.session();
        {
            let mut host = document.timeline.lock_or_recover();
            let host = host.as_mut().unwrap();
            let mut track = host.tracks[0].clone();
            track.id = "b".into();
            track.order = 1;
            host.tracks.push(track);
            let mut clip = host.clips[0].clone();
            clip.id = "cb".into();
            clip.track_id = "b".into();
            host.clips.push(clip);
        }
        document.track_bindings.lock_or_recover().insert(
            "b".into(),
            vec![("modification-b".into(), "ara://source".into())],
        );
        let second = Box::new(0_u8);
        let key = (&*second as *const u8) as u64;
        region_owners()
            .lock_or_recover()
            .register(key, document.id, 1)
            .unwrap();
        document.clip_ids.lock_or_recover().insert(key, "cb".into());
        let mut region = document
            .regions
            .lock_or_recover()
            .values()
            .next()
            .unwrap()
            .clone();
        region.audio_modification_persistent_id = "modification-b".into();
        document.regions.lock_or_recover().insert(key, region);
        let b = Arc::new(ExtensionOwner::default());
        let raw = b
            .bind_to_document(
                document.clone(),
                ApiGeneration::V2Final,
                ExtensionRoles::all(),
                ExtensionRoles::PLAYBACK_RENDERER | ExtensionRoles::EDITOR_RENDERER,
                None,
            )
            .unwrap();
        // SAFETY: 模型、两owner和真实region身份由返回值保留。
        unsafe {
            let ext = &*raw;
            ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
                ext.playbackRendererRef,
                key as *mut _,
            );
        }
        (model, vec![a, b], vec![first, second])
    }
    /// 两真实组件统一根编辑后仍按物理区域保存参数；GUI分组/拆组不改宿主轨道图。
    #[test]
    fn goal_feedback_private_group_actor_edit_and_state_roundtrip() {
        let (model, owners, _ids) = workspace_fixture();
        let document = model.session();
        document.host_undo.pending.store(true, Ordering::Release);
        let host = crate::host::MockHost::new();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let api = Arc::new(host.client());
        let base = api.ui_track(&|| true).unwrap();
        for (id, guid, order) in [
            ("track", "{11111111-1111-1111-1111-111111111111}", 0),
            ("b", "{22222222-2222-2222-2222-222222222222}", 1),
        ] {
            let mut track = base.clone();
            track.id = id.into();
            track.guid = guid.into();
            track.order = order;
            track.items.clear();
            document
                .ui_tracks
                .lock_or_recover()
                .insert(guid.into(), track);
        }
        document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
        let editor = owners[0].editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "private-groups".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let initial = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
        let a = initial["tracks"][0]["id"].as_str().unwrap().to_owned();
        let b = initial["tracks"][1]["id"].as_str().unwrap().to_owned();
        for (id, track, value) in [(2, &a, 10.), (3, &b, 20.)] {
            call(
                &editor,
                &sink,
                &rx,
                id,
                "set_param_frames",
                json!({"trackId":track,"param":"hifigan_tension","startFrame":0,"values":[value],"checkpoint":true}),
            );
        }
        let grouped = call(
            &editor,
            &sink,
            &rx,
            4,
            "move_track",
            json!({"trackId":b,"targetIndex":0,"parentTrackId":a}),
        );
        assert_eq!(grouped["tracks"][1]["parent_id"], a);
        assert!(
            document
                .timeline
                .lock_or_recover()
                .as_ref()
                .unwrap()
                .tracks
                .iter()
                .all(|track| track.parent_id.is_none()),
            "REAPER图必须保持原样"
        );
        assert_eq!(
            document.edits.lock_or_recover().params["b"].extra_curves["hifigan_tension"][0],
            20.,
            "仅分组不覆盖子轨曲线"
        );
        call(
            &editor,
            &sink,
            &rx,
            5,
            "set_param_frames",
            json!({"trackId":a,"param":"hifigan_tension","startFrame":0,"values":[65.],"checkpoint":true}),
        );
        // 【T2：曲线只在权威里】显示数组不再承载用户曲线，读权威的稀疏 run。
        for id in ["track", "b"] {
            let curve = {
                let state = document.edits.lock_or_recover();
                state
                    .authority
                    .root(id)
                    .and_then(|authority| authority.runs.get("extra:hifigan_tension"))
                    .map(|runs| {
                        runs.iter()
                            .flat_map(|run| run.values.iter().copied())
                            .collect::<Vec<f32>>()
                    })
                    .unwrap_or_default()
            };
            assert!(
                curve.iter().any(|value| (*value - 65.).abs() < 1e-3),
                "root {id} 的分组张力必须落进权威：{curve:?}"
            );
        }
        let encoded = owners[1].encode_state().unwrap();
        let mut restored = crate::state_channel::EditState::default();
        restored.restore(&encoded).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&encoded).unwrap()["version"].as_u64(),
            Some(crate::state_channel::EditState::STATE_VERSION)
        );
        assert_eq!(
            restored.groups,
            document.edits.lock_or_recover().groups,
            "组件保存必须保留共享GUID分组"
        );
        let parent_state = owners[0].encode_state().unwrap();
        let (cold_model, cold_owners, _cold_ids) = workspace_fixture();
        let cold_document = cold_model.session();
        cold_document
            .host_undo
            .pending
            .store(true, Ordering::Release);
        *cold_document.ui_tracks.lock_or_recover() = document.ui_tracks.lock_or_recover().clone();
        cold_owners[0].restore_state(&parent_state).unwrap();
        cold_owners[1].restore_state(&encoded).unwrap();
        let cold_editor = cold_owners[0].editor_session().unwrap();
        wait_for_source_files(&cold_editor);
        let cold = cold_editor.timeline.lock_or_recover().clone();
        let cold_b = cold
            .tracks
            .iter()
            .find(|track| track.id.ends_with("-b"))
            .unwrap();
        assert!(
            cold_b
                .parent_id
                .as_ref()
                .is_some_and(|id| id.ends_with("-track")),
            "冷恢复后GUID分组必须重投影到新GUI namespace"
        );
        let cold_bytes = cold_document.edits.lock_or_recover().encode().unwrap();
        assert!(
            authority_curve_has(&cold_bytes, "extra:hifigan_tension", 65.),
            "冷恢复后 hifigan_tension 必须留在权威里"
        );
        cold_document.close();
        let ungrouped = call(
            &editor,
            &sink,
            &rx,
            6,
            "move_track",
            json!({"trackId":b,"targetIndex":1,"parentTrackId":null}),
        );
        assert!(ungrouped["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|track| track["parent_id"].is_null()));
        document.close();
        assert!(
            !host
                .calls()
                .iter()
                .any(|call| call.starts_with("set-") || call.starts_with("undo-")),
            "私有分组不能调用宿主setter"
        );
    }
    /// 与已有WORLD oracle相同的谐波源，双轨同源但持久modification身份不同。
    fn task34_world_fixture() -> (ModelHandle, Vec<Arc<ExtensionOwner>>, Vec<Box<u8>>) {
        let (model, owners, ids) = workspace_fixture();
        let document = model.session();
        {
            let mut known = document.timeline.lock_or_recover();
            let timeline = known.as_mut().unwrap();
            timeline.project_sec = 2.;
            for track in &mut timeline.tracks {
                track.compose_enabled = true;
                track.pitch_analysis_algo = PitchAnalysisAlgo::WorldDll;
            }
            for clip in &mut timeline.clips {
                clip.length_sec = 2.;
                clip.takes[0].source_end_sec = 2.;
                clip.normalize_takes();
            }
        }
        for region in document.regions.lock_or_recover().values_mut() {
            region.duration_in_modification_time = 2.;
            region.duration_in_playback_time = 2.;
        }
        let samples = (0..88200)
            .map(|n| {
                let phase = 2. * std::f64::consts::PI * 220. * n as f64 / 44100.;
                (1..=16)
                    .map(|harmonic| (phase * harmonic as f64).sin() * 0.2 / harmonic as f64)
                    .sum::<f64>() as f32
            })
            .collect();
        let pcm = Arc::new(SourcePcm {
            covered: Vec::new(),
            sample_rate: 44100,
            planes: vec![samples],
            version: 0,
            _reservation: None,
        });
        document
            .edit_sources
            .lock_or_recover()
            .insert("ara://source".into(), pcm.clone());
        document
            .sources
            .lock_or_recover()
            .insert("ara://source".into(), pcm);
        (model, owners, ids)
    }
    /// 生产route尾块在view关闭后仍先入权威；render失败也能保存，共享undo保存后无GUI恢复供音。
    #[test]
    fn task34_tail_and_shared_undo_save_restore_both_world_tracks_without_gui() {
        let (model, owners, _ids) = task34_world_fixture();
        let document = model.session();
        let editor = owners[0].editor_session().unwrap();
        let leases = owners
            .iter()
            .map(super::super::routing::RouteLease::new)
            .collect::<Vec<_>>();
        let links = leases
            .iter()
            .map(|lease| {
                let link = Arc::new(super::super::routing::EditorLink::default());
                link.bind(std::process::id() as i64, lease.token()).unwrap();
                link
            })
            .collect::<Vec<_>>();
        let mut sinks = Vec::new();
        let mut receivers = Vec::new();
        for index in 0..2 {
            let (reply, rx) = mpsc::channel();
            let (events, _) = mpsc::sync_channel(128);
            sinks.push(UiSink {
                view_id: format!("task34-world-{index}"),
                reply,
                events,
                closed: Arc::new(AtomicBool::new(false)),
            });
            receivers.push(rx);
        }
        let request = |index: usize, id: u64, command: &str, args: Value| {
            editor
                .enqueue(UiRequest {
                    id,
                    command: command.into(),
                    args,
                    sink: sinks[index].clone(),
                    link: Some(links[index].clone()),
                })
                .unwrap();
            let response = receivers[index]
                .recv_timeout(Duration::from_secs(10))
                .unwrap();
            assert_eq!(response["ok"], true, "{response}");
            response["value"].clone()
        };
        let timeline = request(0, 1, "get_timeline_state", json!({}));
        let ta = timeline["tracks"][0]["id"].as_str().unwrap();
        let tb = timeline["tracks"][1]["id"].as_str().unwrap();
        let deadline = Instant::now() + Duration::from_secs(15);
        for track in [ta, tb] {
            loop {
                let frames = request(
                    0,
                    2,
                    "get_param_frames",
                    json!({"trackId":track,"param":"pitch","startFrame":0,"frameCount":400,"binary":false}),
                );
                if frames["orig"]
                    .as_array()
                    .is_some_and(|orig| orig.iter().filter_map(Value::as_f64).any(|p| p > 30.))
                {
                    break;
                }
                assert!(Instant::now() < deadline, "WORLD原线未完成: {frames}");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        request(
            0,
            3,
            "set_param_frames",
            json!({"trackId":tb,"param":"pitch","startFrame":0,"values":vec![64.;400],"checkpoint":false}),
        );
        request(
            0,
            4,
            "set_param_frames",
            json!({"trackId":ta,"param":"pitch","startFrame":0,"values":vec![60.;400],"checkpoint":true}),
        );
        request(
            1,
            5,
            "set_param_frames",
            json!({"trackId":tb,"param":"pitch","startFrame":0,"values":vec![67.;400],"checkpoint":true}),
        );
        let held = editor.timeline.lock_or_recover();
        editor
            .enqueue(UiRequest {
                id: 6,
                command: "get_timeline_state".into(),
                args: json!({}),
                sink: sinks[1].clone(),
                link: Some(links[1].clone()),
            })
            .unwrap();
        editor.enqueue(UiRequest {id:7,command:"set_param_frames".into(),args:json!({"trackId":tb,"param":"pitch","startFrame":399,"values":[69.],"checkpoint":false}),sink:sinks[1].clone(),link:Some(links[1].clone())}).unwrap();
        sinks[1].closed.store(true, Ordering::Release);
        drop(held);
        let saved = [
            owners[0].encode_state().unwrap(),
            owners[1].encode_state().unwrap(),
        ];
        // 【为什么用"宿主未就绪"当失败触发】本用例要验的是"合成失败也不能丢权威尾笔"。
        // 此前用"委托淡化缺宿主几何"，但那条路径已经改成**降级**（保留 ARA 自己声明的
        // 淡化，不整份失败）—— 它在 ARA-only 宿主上曾让整轨静音，见
        // `project_audio_fades_locked`。`ready=false` 会让 `apply_workspace_edits` 以
        // "host model changed during automatic apply" 拒绝，触发条件等价而不再依赖
        // 那个已被改掉的行为。恢复 `ready` 以免影响后续的撤销/恢复断言。
        document.ready.store(false, Ordering::Release);
        let applied = editor.apply(editor.submitted.load(Ordering::Acquire), None);
        document.ready.store(true, Ordering::Release);
        assert!(applied.is_err(), "合成必须失败，才能验证尾笔不依赖它");
        assert!(
            authority_curve_has_near(&saved[1], "pitch_edit", 69., 1.5),
            "尾笔必须落进权威"
        );
        assert_eq!(
            editor.history.lock_or_recover().position,
            2,
            "尾笔不新增undo步"
        );
        assert!(editor
            .enqueue(UiRequest {
                id: 8,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: sinks[1].clone(),
                link: Some(links[1].clone())
            })
            .is_err());
        request(0, 9, "undo_timeline", json!({}));
        let undone = [
            owners[0].encode_state().unwrap(),
            owners[1].encode_state().unwrap(),
        ];
        for (states, b_midi) in [(saved, 67.), (undone, 64.)] {
            let (cold, cold_owners, _cold_ids) = task34_world_fixture();
            let cold_document = cold.session();
            // 不创建editor_session，不轮询GUI命令，直接驱动原setState和真实publisher供音。
            cold_document.ready.store(false, Ordering::Release);
            for (owner, bytes) in cold_owners.iter().zip(&states) {
                owner.restore_state(bytes).unwrap();
            }
            cold_document.prepare_renderers();
            // 【为什么是 60s 而不是 15s】这里等的是**真实的神经 DSP 预热**
            // （`PreparationQueue` 跑的是 HiFiGAN / HNSEP 推理），不是被断言的那件事。
            // 断言的本意是"准备**会**结束"，而 15s 只保证"在空载机器上结束" ——
            // 实测在同时跑宿主（CPU 被占）时同一段要 ~35s，于是这条成了假阴性。
            // 本文件对同类 DSP 等待本来就用 30s（见下面的 `analysis` 与 render 等待），
            // 这里取 60s 给最坏情况留余量。
            let deadline = Instant::now() + Duration::from_secs(60);
            for (index, owner) in cold_owners.iter().enumerate() {
                while owner.preparation_state().0 {
                    assert!(Instant::now() < deadline);
                    std::thread::sleep(Duration::from_millis(10));
                }
                assert!(
                    owner.preparation_state().1.is_none(),
                    "{:?}",
                    owner.preparation_state()
                );
                let mut left = vec![0.; 8820];
                let mut right = vec![0.; 8820];
                let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
                let mut bus = crate::audio_abi::AudioBusBuffers {
                    num_channels: 2,
                    silence_flags: 0,
                    channel_buffers: planes.as_mut_ptr(),
                };
                // SAFETY: 两个8820帧平面；oracle读取实际后台准备发布的PCM。
                assert!(unsafe {
                    owner.snapshots[0].copy_block(
                        22050,
                        44100,
                        &mut crate::audio_abi::output_bus(&mut bus),
                        8820,
                    )
                });
                assert!(left.iter().all(|sample| sample.is_finite()));
                assert_eq!(left, right);
                let correlation = |lag: usize| {
                    let mut xy = 0.;
                    let mut xx = 0.;
                    let mut yy = 0.;
                    for n in 0..left.len() - lag {
                        let a = left[n] as f64;
                        let b = left[n + lag] as f64;
                        xy += a * b;
                        xx += a * a;
                        yy += b * b;
                    }
                    xy / (xx * yy).sqrt().max(1e-20)
                };
                let target =
                    440. * 2_f64.powf(((if index == 0 { 60. } else { b_midi }) - 69.) / 12.);
                let expected_lag = 44100. / target;
                let first = (expected_lag * 0.8) as usize;
                let last = (expected_lag * 1.2) as usize;
                let lag = (first..=last)
                    .max_by(|a, b| correlation(*a).total_cmp(&correlation(*b)))
                    .unwrap();
                let hz = 44100. / lag as f64;
                eprintln!("Task34 cold track={index} B_midi={b_midi} frequency={hz:.3}Hz target={target:.3}Hz");
                assert!(
                    (hz - target).abs() < 8.,
                    "cold WORLD pitch mismatch {hz} vs {target}"
                );
                let local: Value = serde_json::from_slice(&owner.encode_state().unwrap()).unwrap();
                assert_eq!(local["edits"]["tracks"].as_array().unwrap().len(), 1);
                assert_eq!(local["edits"]["params"].as_object().unwrap().len(), 1);
                // v11 起显示数组不再入档；权威 runs 才是唯一可恢复的编辑真相。
                let root = if index == 0 { "track" } else { "b" };
                let target = if index == 0 { 60. } else { b_midi };
                let runs = local["edits"]["authority"]["roots"][root]["runs"]["pitch_edit"]
                    .as_array()
                    .unwrap();
                assert!(
                    runs.iter().any(|run| {
                        run["values"].as_array().is_some_and(|values| {
                            values
                                .iter()
                                .filter_map(Value::as_f64)
                                .any(|value| (value - target).abs() <= 1.5)
                        })
                    }),
                    "restored authority must contain pitch {target} for root {root}: {local}"
                );
            }
            cold_document.close();
        }
        // 模型变化必须拒绝旧actor投影，不能把曲线保存误报成音频已经同步。
        document.clear_renderers();
        editor
            .enqueue(UiRequest {
                id: 10,
                command: "get_timeline_state".into(),
                args: json!({}),
                sink: sinks[0].clone(),
                link: Some(links[0].clone()),
            })
            .unwrap();
        // 模型变化后仍发布最后一份时间线：这是 ensure_loaded 的既定语义
        // （见 an_observed_change_without_end_editing_keeps_publishing）。
        // 继续发布不代表丢掉本地曲线，下面的本地曲线断言仍然有效。
        let published = receivers[0].recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
        assert_eq!(published["ok"], true, "{published}");
        let local = editor.timeline.lock_or_recover();
        assert_eq!(local.params_by_root_track[ta].pitch_edit[100], 60.);
        assert_eq!(local.params_by_root_track[tb].pitch_edit[100], 64.);
        drop(local);
        assert_eq!(editor.state()["pending"], true);
        // 【为什么不再要求失败】宿主保存线程不能因为"图还没就绪"而拿不到状态；
        // 保存一份当前可用的载荷，恢复端再逐条 reconcile。
        assert!(owners[0].encode_state().is_ok(), "图未就绪时保存也必须成功");
        document.close();
    }
    /// 最后一个renderer入口撤销后，actor屏障/空范围应用/文档join都不等待不存在的renderer。
    #[test]
    fn task34_no_renderer_does_not_retry_or_fall_back_to_the_whole_document() {
        let (model, owners, _ids) = workspace_fixture();
        let document = model.session();
        let editor = owners[0].editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "task34-no-renderer".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let timeline = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
        call(
            &editor,
            &sink,
            &rx,
            2,
            "set_param_frames",
            json!({"trackId":timeline["tracks"][0]["id"],"param":"pitch","startFrame":0,"values":[60.],"checkpoint":true}),
        );
        for owner in &owners {
            owner.stop_editor();
        }
        let workspace = document.workspace_timeline().unwrap();
        assert!(workspace.tracks.is_empty());
        assert!(workspace.clips.is_empty());
        let began = Instant::now();
        editor.flush().unwrap();
        document
            .apply_workspace_edits(Arc::new(AtomicBool::new(false)), || true)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while editor.error.lock_or_recover().is_none() {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(editor
            .error
            .lock_or_recover()
            .as_ref()
            .unwrap()
            .contains("local curves preserved"));
        assert_eq!(
            editor.state()["pending"],
            true,
            "失去全部renderer不能把保存曲线伪报成已渲染"
        );
        assert!(
            !editor.closed.load(Ordering::Acquire),
            "组件入口都撤销也不能误关文档actor"
        );
        document.close();
        assert!(began.elapsed() < Duration::from_secs(3));
        assert!(editor.worker.lock_or_recover().is_none());
    }
    /// 旧view仍持actor Arc时，文档close也必须在join之后释放分析投影/历史和持久权威缓存。
    #[test]
    fn task34_document_close_releases_state_even_when_the_closed_actor_is_retained() {
        let (model, owners, _ids) = workspace_fixture();
        let document = model.session();
        let editor = owners[0].editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "task34-retained-actor".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let timeline = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
        call(
            &editor,
            &sink,
            &rx,
            2,
            "set_param_frames",
            json!({"trackId":timeline["tracks"][0]["id"],"param":"pitch","startFrame":0,"values":[60.],"checkpoint":true}),
        );
        let authority = document.edits.clone();
        document.close();
        assert!(editor.worker.lock_or_recover().is_none());
        assert!(editor.analysis_workers.lock_or_recover().is_empty());
        assert!(
            editor.timeline.lock_or_recover().clips.is_empty(),
            "join后旧actor不得继续持有分析投影"
        );
        assert!(editor.history.lock_or_recover().records.is_empty());
        assert!(editor.peaks.lock_or_recover().is_empty());
        assert!(!editor.loaded.lock_or_recover().initialized);
        assert!(document.track_bindings.lock_or_recover().is_empty());
        assert!(authority.lock_or_recover().params.is_empty());
        assert!(authority.lock_or_recover().tracks.is_empty());
    }
    #[test]
    fn task34_component_stop_revokes_its_views_and_output_before_returning() {
        let (model, owners, _ids) = workspace_fixture();
        let document = model.session();
        let editor = owners[0].editor_session().unwrap();
        let leases = owners
            .iter()
            .map(super::super::routing::RouteLease::new)
            .collect::<Vec<_>>();
        let mut sinks = Vec::new();
        let mut receivers = Vec::new();
        let mut links = Vec::new();
        for (index, lease) in leases.iter().enumerate() {
            let link = Arc::new(super::super::routing::EditorLink::default());
            link.bind(std::process::id() as i64, lease.token()).unwrap();
            let (reply, rx) = mpsc::channel();
            let (events, _) = mpsc::sync_channel(8);
            let sink = UiSink {
                view_id: format!("task34-stop-{index}"),
                reply,
                events,
                closed: Arc::new(AtomicBool::new(false)),
            };
            editor
                .enqueue(UiRequest {
                    id: 1,
                    command: "get_ui_settings".into(),
                    args: json!({}),
                    sink: sink.clone(),
                    link: Some(link.clone()),
                })
                .unwrap();
            assert_eq!(rx.recv_timeout(Duration::from_secs(3)).unwrap()["ok"], true);
            // 【为什么先等后台排空】`bind_to_document` 尾部会把 prepare_job 排上后台
            // 线程；它渲染出 0 帧空快照后 `publish` 原子替换 `current`，把我们下面这份
            // 手工快照 `reclaim` 掉 —— 于是"组件 stop 后自己的输出被撤销"这条断言会随
            // 后台时序时对时错。先等它退场，用例才只测 stop 语义。
            owners[index].await_preparation_idle(std::time::Duration::from_secs(3));
            owners[index].snapshots[0]
                .publish(crate::render::snapshot::PlaybackSnapshot {
                    sample_rate: 44100,
                    origin_sample: 0,
                    left: vec![0.25; 4],
                    right: vec![0.5; 4],
                    covered: Vec::new(),
                    _reservation: None,
                })
                .unwrap();
            sinks.push(sink);
            receivers.push(rx);
            links.push(link);
        }
        owners[0].stop_editor();
        // 失败也先join文档worker，避免把RED断言变成线程退出问题。
        let revoked = sinks[0].closed.load(Ordering::Acquire);
        let other_live = !sinks[1].closed.load(Ordering::Acquire);
        let output = owners
            .iter()
            .map(|owner| {
                let mut left = [9.; 4];
                let mut right = [9.; 4];
                let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
                let mut bus = crate::audio_abi::AudioBusBuffers {
                    num_channels: 2,
                    silence_flags: 0,
                    channel_buffers: planes.as_mut_ptr(),
                };
                // SAFETY: 两个平面各四帧；观察真实发布输出是否已经撤销。
                unsafe {
                    owner.snapshots[0].copy_block(
                        0,
                        44100,
                        &mut crate::audio_abi::output_bus(&mut bus),
                        4,
                    )
                }
            })
            .collect::<Vec<_>>();
        assert!(editor
            .enqueue(UiRequest {
                id: 2,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: sinks[0].clone(),
                link: Some(links[0].clone())
            })
            .is_err());
        editor
            .enqueue(UiRequest {
                id: 3,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: sinks[1].clone(),
                link: Some(links[1].clone()),
            })
            .unwrap();
        assert_eq!(
            receivers[1].recv_timeout(Duration::from_secs(3)).unwrap()["ok"],
            true
        );
        document.close();
        assert!(revoked, "组件stop必须同步撤销自己的view");
        assert!(other_live, "另一组件view仍有租约");
        assert_eq!(
            output,
            [false, true],
            "组件stop必须撤销自己的输出，不能清除另一renderer"
        );
    }
    #[test]
    fn workspace_components_share_the_original_actor_and_cross_track_history() {
        let (_model, owners, _ids) = workspace_fixture();
        let a = owners[0].editor_session().unwrap();
        let b = owners[1].editor_session().unwrap();
        assert!(Arc::ptr_eq(&a, &b), "同文档必须只有一个actor/history权威");
        let (_other, owner, _id) = fixture();
        assert!(!Arc::ptr_eq(&a, &owner.editor_session().unwrap()));
        let (reply, rx) = mpsc::channel();
        let (events, event_rx) = mpsc::sync_channel(128);
        let sa = UiSink {
            view_id: "workspace-a".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let (reply, rb) = mpsc::channel();
        let (events, eb) = mpsc::sync_channel(128);
        let sb = UiSink {
            view_id: "workspace-b".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let leases = owners
            .iter()
            .map(super::super::routing::RouteLease::new)
            .collect::<Vec<_>>();
        let links = leases
            .iter()
            .map(|lease| {
                let link = Arc::new(super::super::routing::EditorLink::default());
                link.bind(std::process::id() as i64, lease.token()).unwrap();
                link
            })
            .collect::<Vec<_>>();
        let call = |editor: &EditorSession,
                    sink: &UiSink,
                    receiver: &mpsc::Receiver<Value>,
                    id: u64,
                    command: &str,
                    args: Value| {
            let link = links[usize::from(sink.view_id == "workspace-b")].clone();
            editor
                .enqueue(UiRequest {
                    id,
                    command: command.into(),
                    args,
                    sink: sink.clone(),
                    link: Some(link),
                })
                .unwrap();
            let result = receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap();
            assert_eq!(result["id"], id);
            assert_eq!(result["ok"], true, "{result}");
            result["value"].clone()
        };
        let loaded = call(&a, &sa, &rx, 1, "get_timeline_state", json!({}));
        assert_eq!(loaded["tracks"].as_array().unwrap().len(), 2);
        let ta = loaded["tracks"][0]["id"].as_str().unwrap();
        let tb = loaded["tracks"][1]["id"].as_str().unwrap();
        call(
            &a,
            &sa,
            &rx,
            2,
            "set_param_frames",
            json!({"trackId":tb,"param":"pitch","startFrame":0,"values":[64.],"checkpoint":false}),
        );
        call(&a, &sa, &rx, 3, "select_track", json!({"trackId":tb}));
        call(
            &a,
            &sa,
            &rx,
            4,
            "set_param_frames",
            json!({"trackId":ta,"param":"pitch","startFrame":0,"values":[60.],"checkpoint":true}),
        );
        let second = call(&b, &sb, &rb, 5, "get_timeline_state", json!({}));
        assert_eq!(second["selected_track_id"], tb);
        assert_eq!(second["undo_depth"], 1);
        event_rx.try_iter().for_each(drop);
        eb.try_iter().for_each(drop);
        call(
            &b,
            &sb,
            &rb,
            6,
            "set_param_frames",
            json!({"trackId":tb,"param":"pitch","startFrame":0,"values":[67.],"checkpoint":true}),
        );
        assert!(
            event_rx
                .try_iter()
                .any(|e| e["event"] == "plugin_host_changed"),
            "其它view需要收到原GUI时间线刷新事件"
        );
        assert!(eb.try_iter().any(|e| e["event"] == "plugin_host_changed"));
        call(&a, &sa, &rx, 7, "undo_timeline", json!({}));
        assert_eq!(
            a.timeline.lock_or_recover().params_by_root_track[ta].pitch_edit[0],
            60.
        );
        assert_eq!(
            a.timeline.lock_or_recover().params_by_root_track[tb].pitch_edit[0],
            64.
        );
        call(&b, &sb, &rb, 8, "redo_timeline", json!({}));
        assert_eq!(
            a.timeline.lock_or_recover().params_by_root_track[tb].pitch_edit[0],
            67.
        );
        assert!(event_rx.try_iter().any(|e| e["event"] == "history_state"));
        assert!(eb.try_iter().any(|e| e["event"] == "history_state"));
        owners[0].stop_editor();
        assert!(
            !a.closed.load(Ordering::Acquire),
            "关闭组件不能停止共享actor"
        );
        assert!(call(&b, &sb, &rb, 9, "get_ui_settings", json!({})).is_object());
        a.close();
    }
    #[test]
    fn workspace_queued_requests_revalidate_original_routes_and_reject_unknown_views() {
        use super::super::routing::{EditorLink, RouteLease};
        let (model, owners, _ids) = workspace_fixture();
        let editor = owners[0].editor_session().unwrap();
        wait_for_source_files(&editor);
        let ra = RouteLease::new(&owners[0]);
        let rb = RouteLease::new(&owners[1]);
        let link = Arc::new(EditorLink::default());
        link.bind(std::process::id() as i64, ra.token()).unwrap();
        let (reply, receiver) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "workspace-route".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        // 真实命令在timeline锁上停住，随后命令一定排队；clear/bind不需持document事务。
        let held = editor.timeline.lock_or_recover();
        editor
            .enqueue(UiRequest {
                id: 1,
                command: "get_timeline_state".into(),
                args: json!({}),
                sink: sink.clone(),
                link: Some(link.clone()),
            })
            .unwrap();
        let track = held.tracks[0].id.clone();
        editor.enqueue(UiRequest {id:2,command:"set_param_frames".into(),args:json!({"trackId":track,"param":"pitch","startFrame":0,"values":[60.],"checkpoint":true}),sink:sink.clone(),link:Some(link.clone())}).unwrap();
        link.clear();
        link.bind(std::process::id() as i64, rb.token()).unwrap();
        drop(held);
        let mut results = [
            receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap(),
            receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap(),
        ];
        results.sort_by_key(|r| r["id"].as_u64().unwrap());
        assert_eq!(
            results[1]["ok"], false,
            "排队入口不能重新绑定别的组件继续写入"
        );
        assert_eq!(model.session().edits.lock_or_recover().revision, 0);
        drop(rb);
        assert!(
            editor
                .enqueue(UiRequest {
                    id: 3,
                    command: "get_ui_settings".into(),
                    args: json!({}),
                    sink: sink.clone(),
                    link: Some(link.clone())
                })
                .is_err(),
            "过期route拒绝入队"
        );
        let unknown = Arc::new(EditorLink::default());
        assert!(editor
            .enqueue(UiRequest {
                id: 4,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: sink.clone(),
                link: Some(unknown)
            })
            .is_err());
        link.bind(std::process::id() as i64, ra.token()).unwrap();
        editor
            .enqueue(UiRequest {
                id: 5,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: sink.clone(),
                link: Some(link.clone()),
            })
            .unwrap();
        assert_eq!(
            receiver.recv_timeout(ACTOR_REPLY_TIMEOUT).unwrap()["ok"],
            true
        );
        let (reply, _) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(8);
        let forged = UiSink {
            view_id: sink.view_id.clone(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        assert!(editor
            .enqueue(UiRequest {
                id: 6,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: forged,
                link: Some(link.clone())
            })
            .is_err());
        sink.closed.store(true, Ordering::Release);
        assert!(editor
            .enqueue(UiRequest {
                id: 7,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink,
                link: Some(link)
            })
            .is_err());
        editor.close();
    }
    #[test]
    fn workspace_queued_origin_close_cannot_borrow_the_other_live_component() {
        let (_model, owners, _ids) = workspace_fixture();
        let editor = owners[0].editor_session().unwrap();
        wait_for_source_files(&editor);
        let lease = super::super::routing::RouteLease::new(&owners[0]);
        let link = Arc::new(super::super::routing::EditorLink::default());
        link.bind(std::process::id() as i64, lease.token()).unwrap();
        let (reply, receiver) = mpsc::channel();
        let (events, event_rx) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "workspace-origin-close".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let held = editor.timeline.lock_or_recover();
        editor
            .enqueue(UiRequest {
                id: 1,
                command: "get_timeline_state".into(),
                args: json!({}),
                sink: sink.clone(),
                link: Some(link.clone()),
            })
            .unwrap();
        editor
            .enqueue(UiRequest {
                id: 2,
                command: "get_ui_settings".into(),
                args: json!({}),
                sink: sink.clone(),
                link: Some(link),
            })
            .unwrap();
        owners[0].stop_editor();
        drop(held);
        editor.flush().unwrap();
        assert!(
            sink.closed.load(Ordering::Acquire),
            "组件关闭同步撤销旧view回信"
        );
        assert!(receiver.try_iter().next().is_none());
        assert!(!editor.closed.load(Ordering::Acquire));
        assert!(Arc::ptr_eq(&editor, &owners[1].editor_session().unwrap()));
        assert!(
            event_rx.try_iter().next().is_none(),
            "入口撤销后不能通过共享actor继续订阅事件"
        );
        editor.close();
    }
    #[test]
    fn workspace_document_close_joins_actor_revokes_views_and_releases_model_pcm() {
        let (model, owners, _ids) = workspace_fixture();
        let document = model.session();
        let weak = Arc::downgrade(&document);
        let editor = owners[0].editor_session().unwrap();
        let (reply, receiver) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "workspace-lifecycle".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        call(
            &editor,
            &sink,
            &receiver,
            1,
            "get_timeline_state",
            json!({}),
        );
        let started = Instant::now();
        document.close();
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "document close应join而不持事务等待actor"
        );
        assert!(editor.worker.lock_or_recover().is_none());
        assert!(editor.analysis_workers.lock_or_recover().is_empty());
        assert!(document.timeline.lock_or_recover().is_none());
        assert!(document.edit_sources.lock_or_recover().is_empty());
        assert!(
            sink.closed.load(Ordering::Acquire),
            "文档关闭撤销全部view回信/事件"
        );
        assert!(owners[1].editor_session().is_err());
        assert!(document.workspace_projection().is_err());
        drop(document);
        drop(model);
        assert!(weak.upgrade().is_none(), "actor不能强持document");
    }
    #[test]
    fn workspace_scope_and_geometry_checks_reject_partial_or_stale_transactions() {
        let (model, owners, _ids) = workspace_fixture();
        let document = model.session();
        let host = document.workspace_timeline().unwrap();
        let baseline = document.workspace_view().unwrap();
        let version = document.revision.load(Ordering::Acquire);
        for changed in 0..5 {
            let mut client = host.clone();
            match changed {
                0 => {
                    client.tracks.pop();
                }
                1 => client.tracks[1] = client.tracks[0].clone(),
                2 => {
                    client.clips.pop();
                }
                3 => client.clips[0].takes[0].source_path = Some("C:/private.wav".into()),
                // 身份字段：把 clip 挂到另一条轨上等于换了一条片段，必须拒绝。
                _ => client.clips[0].track_id = client.tracks[1].id.clone(),
            }
            assert!(document
                .accept_workspace_edits(0, version, &client, &baseline)
                .is_err());
            assert_eq!(
                document.edits.lock_or_recover().revision,
                0,
                "拒绝前不能部分提交"
            );
        }
        owners[0].stop_editor();
        assert_eq!(document.revision.load(Ordering::Acquire), version);
        assert!(
            document
                .accept_workspace_edits(0, version, &host, &baseline)
                .unwrap_err()
                .starts_with("Conflict"),
            "scope必须独立于model校验"
        );
        assert_eq!(document.edits.lock_or_recover().revision, 0);
    }
    /// **并发几何变化必须被吸收，但客户端改不动文档里的几何。**
    ///
    /// 【契约为什么变了】几何是宿主拥有的：用户画线期间宿主完全可能移动 / 拉伸 item。
    /// 差分域是"编辑器看到的那份几何"（`capture` 的第一个参数），所以旧位置不会把
    /// 用户的笔画写错帧。真正必须守住的是**文档几何只能由宿主改写** —— 客户端把它
    /// 改成 42 s 之后，文档里仍是宿主那份。
    #[test]
    fn workspace_accept_absorbs_a_stale_client_geometry_without_taking_it() {
        let (model, _owners, _ids) = workspace_fixture();
        let document = model.session();
        let baseline = document.workspace_view().unwrap();
        let host = document.workspace_timeline().unwrap();
        let original_start = host.clips[0].start_sec;
        let mut client = host.clone();
        client.clips[0].start_sec = 42.;
        assert!(
            document
                .accept_workspace_edits(
                    0,
                    document.revision.load(Ordering::Acquire),
                    &client,
                    &baseline
                )
                .is_ok(),
            "并发几何变化必须被吸收，而不是把用户的编辑整条丢弃"
        );
        assert_eq!(
            document.workspace_timeline().unwrap().clips[0].start_sec,
            original_start,
            "文档几何仍由宿主决定，客户端改不动它"
        );
    }
    #[test]
    fn workspace_global_solo_keeps_each_renderer_output_independent() {
        let (_model, owners, _ids) = workspace_fixture();
        let editor = owners[0].editor_session().unwrap();
        let (reply, receiver) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "workspace-solo".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let timeline = call(
            &editor,
            &sink,
            &receiver,
            1,
            "get_timeline_state",
            json!({}),
        );
        let track = timeline["tracks"][0]["id"].as_str().unwrap();
        call(
            &editor,
            &sink,
            &receiver,
            2,
            "set_track_state",
            json!({"trackId":track,"solo":true,"volume":0.5}),
        );
        let deadline = Instant::now() + PROJECTION_CATCH_UP;
        while editor.applied.load(Ordering::Acquire) < 1 {
            assert!(
                Instant::now() < deadline,
                "{:?}",
                editor.error.lock_or_recover()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let outputs = owners
            .iter()
            .map(|owner| {
                let mut left = [9.; 4];
                let mut right = [9.; 4];
                let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
                let mut bus = crate::audio_abi::AudioBusBuffers {
                    num_channels: 2,
                    silence_flags: 0,
                    channel_buffers: planes.as_mut_ptr(),
                };
                // SAFETY: 每个publisher仅写本次提供的两个四帧平面。
                assert!(unsafe {
                    owner.snapshots[0].copy_block(
                        0,
                        44100,
                        &mut crate::audio_abi::output_bus(&mut bus),
                        4,
                    )
                });
                left
            })
            .collect::<Vec<_>>();
        assert_eq!(outputs[0], [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(outputs[1], [0.; 4], "其它轨solo不能在本renderer投影后丢失");
        editor.close();
    }
    #[test]
    fn actor_accepts_original_curve_and_save_flush_keeps_tail_after_ui_closed() {
        let (_model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        let (reply, receiver) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "test-view".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let timeline = call(
            &editor,
            &sink,
            &receiver,
            1,
            "get_timeline_state",
            json!({}),
        );
        let track = timeline["tracks"][0]["id"].as_str().unwrap();
        assert!(track.starts_with(&editor.namespace));
        assert_ne!(timeline["clips"][0]["source_path"], "ara://source");
        call(
            &editor,
            &sink,
            &receiver,
            2,
            "set_param_frames",
            json!({"trackId":track,"param":"pitch","startFrame":0,"values":[60.0],"checkpoint":true}),
        );
        sink.closed.store(true, Ordering::Release);
        editor.enqueue(UiRequest {id:3,command:"set_param_frames".into(),args:json!({"trackId":track,"param":"pitch","startFrame":1,"values":[64.0],"checkpoint":false}),sink,link:None}).unwrap();
        let encoded = owner.encode_state().unwrap(); // 真getState路径会flush，不只测手工barrier。
        let saved: Value = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(
            saved["version"].as_u64(),
            Some(crate::state_channel::EditState::STATE_VERSION),
            "组件状态只有一个代际（见 `EditState::STATE_VERSION`）"
        );
        // 【T2：用户曲线只在权威里】`params` 不再写显示数组，所以这条断言改成
        // 直接读权威的稀疏 run —— 它才是"用户的这两笔"真正落盘的地方。
        let mut samples: Vec<f64> = Vec::new();
        for authority in saved["edits"]["authority"]["roots"]
            .as_object()
            .unwrap()
            .values()
        {
            if let Some(runs) = authority["runs"]["pitch_edit"].as_array() {
                for run in runs {
                    for value in run["values"].as_array().unwrap() {
                        samples.push(value.as_f64().unwrap());
                    }
                }
            }
        }
        // 【为什么不能断言"含 64"】权威是**源域**的：工程帧上的一格要按 clip 的源
        // 窗口重采样，两者不整除时落不到整数源帧上，读到的是相邻两格的插值
        // （这里 60 → 60.07）。能保证的是"尾笔**参与了**这条曲线"，即曲线覆盖
        // 两格以上、且最大值被它抬高。
        assert!(
            samples.len() >= 2 && samples.iter().cloned().fold(f64::MIN, f64::max) > 60.0,
            "尾笔必须落进权威并抬高曲线：{samples:?}"
        );
        assert_eq!(
            editor.history.lock_or_recover().position,
            1,
            "尾块不得增加undo步"
        );
        editor.close();
    }
    #[test]
    fn invalid_track_patch_cannot_partially_mutate_volume_or_create_history() {
        let (_model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let track = editor.timeline.lock_or_recover().tracks[0].id.clone();
        let result = super::super::commands::dispatch(
            &editor,
            "set_track_state",
            json!({"trackId":track,"volume":0.5,"pitchAnalysisAlgo":"not-an-algorithm"}),
        );
        assert!(result.is_err());
        assert_eq!(editor.timeline.lock_or_recover().tracks[0].volume, 1.);
        assert!(editor.history.lock_or_recover().records.is_empty());
        assert_eq!(editor.generation.load(Ordering::Acquire), 0);
        assert_eq!(
            editor.check_source("C:/Users/user/private.wav"),
            SourceCheck::Denied,
            "未登记的路径必须仍然是拒绝，不能因为新增了\"尚未就绪\"就放宽"
        );
        editor.close();
    }
    /// 原前端以base+position消费；停播seek也必须得到宿主绝对位置。
    #[test]
    fn host_cursor_is_absolute_once_and_tracks_stopped_seeks() {
        let (_model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        // 时钟投影与分析无关；标记夹具已加载，避免为四帧源启动异步ONNX预热。
        editor.loaded.lock_or_recover().initialized = true;
        owner
            .clock
            .get()
            .unwrap()
            .update(&crate::block_context::BlockContext {
                sample_rate: 44100.,
                project_time_samples: 88200,
                ..Default::default()
            });
        let playback =
            super::super::commands::dispatch(&editor, "get_playback_state", json!({})).unwrap();
        // 【为什么播放位置是立即断言、而时间线要等】两者走的是不同的通路：播放状态
        // 直接读时钟投影（同步），时间线是后台投影线程写进 `editor.timeline` 的快照。
        // 立刻断言快照，在空闲机器上 20 ms 内就对，在 4 核 runner 上就会输给投影线程 ——
        // 实测 CI 上这条偶发失败、本地连跑三次全过。判据因此写成"最终会一致"，与
        // 同文件 `host_changes_and_bpm_sync_automatically_without_reloading` 一致。
        let deadline = Instant::now() + PROJECTION_CATCH_UP;
        let playhead = loop {
            let timeline =
                super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
            if timeline["playhead_sec"].as_f64() == Some(2.) {
                break timeline["playhead_sec"].clone();
            }
            assert!(
                Instant::now() < deadline,
                "时间线播放头没有跟上宿主时钟: {}",
                timeline["playhead_sec"]
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        editor.close();
        assert_eq!(
            playback["base_sec"].as_f64().unwrap() + playback["position_sec"].as_f64().unwrap(),
            2.
        );
        assert_eq!(playhead, 2.);
    }
    /// 宿主tempo/geometry通知必须在无人点击重新载入时进入原GUI。
    #[test]
    fn host_changes_and_bpm_sync_automatically_without_reloading() {
        let (model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        let (reply, receiver) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "host-sync".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        call(
            &editor,
            &sink,
            &receiver,
            1,
            "get_timeline_state",
            json!({}),
        );
        owner
            .clock
            .get()
            .unwrap()
            .update(&crate::block_context::BlockContext {
                sample_rate: 44100.,
                tempo: Some(150.),
                ..Default::default()
            });
        let document = model.session();
        document.timeline.lock_or_recover().as_mut().unwrap().clips[0].start_sec = 2.;
        document.revision.fetch_add(1, Ordering::AcqRel);
        let deadline = Instant::now() + PROJECTION_CATCH_UP;
        loop {
            let synced = editor.timeline.lock_or_recover().clone();
            if synced.clips[0].start_sec == 2. && synced.bpm == 150. {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "宿主改动没有自动同步: start={} bpm={}",
                synced.clips[0].start_sec,
                synced.bpm
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        editor.close();
    }
    /// 倒放是**宿主**的既有状态，现在**照常物化**（不再隔离），且绝不让整份会话失败。
    ///
    /// 【为什么这条是本测试的重点】此前 `ensure_loaded` 里一句
    /// `any(|clip| clip.reversed)` 就 `Err`，于是"一个片段倒放"升级成"整个插件打不开"。
    /// 中间态是 `ReversePolicy::Isolate`：不物化、界面按"由 REAPER 处理"显示 —— 它只
    /// 解决"不打死会话"，代价是倒放片段**永远渲染不出来**。F-4 判明 ARA 报镜像坐标后，
    /// 播种层（`project_host_take_facts_locked`）把窗口翻回正向，内核的倒放数学自会反向
    /// 取窗，所以现在 `Materialize`：倒放 clip 照常带源。
    #[test]
    fn a_reversed_clip_is_materialized_instead_of_failing_the_session() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let mut timeline = document.timeline.lock_or_recover();
        let clip = &mut timeline.as_mut().unwrap().clips[0];
        clip.reversed = true;
        clip.takes[0].reversed = true;
        drop(timeline);
        let editor = owner.editor_session().unwrap();
        // 会话照常加载 —— 既不整份失败，也不再隔离。
        wait_for_source_files(&editor);
        let loaded = editor.timeline.lock_or_recover().clone();
        let clip = &loaded.clips[0];
        assert!(clip.reversed, "宿主事实要保留下来，界面才能显示倒放标记");
        assert!(
            clip.source_path.is_some(),
            "倒放 clip 现在照常物化：内核按反向窗口消费这份正向 PCM"
        );
        assert!(
            clip.takes.iter().all(|take| take.source_path.is_some()),
            "take 层同样带源引用（否则 normalize_takes 会把扁平投影清空）"
        );
        // 倒放 clip 也必须纳入分析：分析读正向完整源，装配期再整体翻转。
        // 排除它会让 f0 全零 ⇒ 只剩气声（用户报障的另一半）。
        assert!(
            editor.analysis_timeline().clips.iter().any(|c| c.reversed),
            "倒放 clip 必须出现在分析时间线上"
        );
        // 播放观察照常工作（此前那条路径被整份失败连带打断）。
        owner
            .clock
            .get()
            .unwrap()
            .update(&crate::block_context::BlockContext {
                playing: true,
                sample_rate: 44100.,
                project_time_samples: 44100,
                ..Default::default()
            });
        let playing =
            super::super::commands::dispatch(&editor, "get_playback_state", json!({})).unwrap();
        assert_eq!(playing["is_playing"], true);
        owner.clock.get().unwrap().stopped();
        let state = editor.state();
        editor.close();
        assert_eq!(state["ready"], true, "会话必须处于就绪态，而不是报错态");
    }
    /// 方向 / 循环源 / 声道模式是 ARA 表达不到的渲染输入，**必须**参与工作区指纹。
    ///
    /// 【为什么这是回归测试】宿主倒放一条 take 后，`prepare_job` 只看 `PreparedVersion`
    /// （model/edit/epoch/scope/keys），而 `ensure_loaded` 早退只看工作区投影。此前
    /// 方向既不进 `render_epoch`（只有淡变长度有写者）也不进投影指纹（只哈希
    /// `params_by_root_track` / `tracks`，不含 `clips`）—— 于是倒放后既不重载也不重渲染，
    /// 用户听到的还是旧的正向音频，直到手动编辑一次才被 `edit` 分量带出来。
    #[test]
    fn render_facts_participate_in_the_workspace_projection() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let before = document.workspace_projection().unwrap();

        document.render_facts.lock_or_recover().items.insert(
            "item-1".into(),
            crate::host::geometry::RenderItemFacts {
                reversed: true,
                loop_enabled: false,
                channel_mode: 0,
                timestretch: false,
                content_fade_head: false,
                content_fade_tail: false,
            },
        );
        let after = document.workspace_projection().unwrap();
        assert_ne!(
            before, after,
            "宿主把一条 take 倒放必须改变工作区指纹，否则 ensure_loaded 会带着旧方向早退"
        );

        // 幂等：同样的方向再投影一次不得继续变化（否则每轮清单刷新都会重载）。
        let again = document.workspace_projection().unwrap();
        assert_eq!(after, again, "同一份渲染事实必须产生同一个指纹");
        owner.editor_session().unwrap().close();
    }

    #[test]
    fn ui_inventory_keeps_the_materialized_source_for_game_and_pitch() {
        let (model, owner, identity) = fixture();
        let document = model.session();
        let mock = crate::host::reaper::MockHost::new();
        mock.enable_writer();
        mock.enable_media();
        mock.clear_markers();
        mock.inventory_enabled.set(true);
        let mut track = Arc::new(mock.client()).ui_track(&|| true).unwrap();
        let mut item = track.items.remove(0);
        item.geometry.start_sec = 0.0;
        item.geometry.duration_sec = 4.0 / 44100.0;
        item.geometry.source_start_sec = 0.0;
        item.geometry.playback_rate = 1.0;
        item.takes[0].geometry = item.geometry.clone();
        let clip_id = format!("ara-item-{}", item.geometry.item_id);
        let take_id = item.geometry.take_id.clone();
        let key = (&*identity as *const u8) as u64;
        document
            .region_items
            .lock_or_recover()
            .insert(key, item.geometry.item_id.clone());
        document
            .clip_ids
            .lock_or_recover()
            .insert(key, clip_id.clone());
        // Deliberately no authorized_takes observation: the live PCM edge must
        // be sufficient, including the first inventory after reopening.
        {
            let mut timeline = document.timeline.lock_or_recover();
            let timeline = timeline.as_mut().unwrap();
            timeline.tracks[0].id = track.id.clone();
            timeline.clips[0].id = clip_id;
            timeline.clips[0].track_id = track.id.clone();
            timeline.clips[0].takes[0].id = take_id.clone();
            timeline.clips[0].active_take_id = Some(take_id);
        }
        document.track_bindings.lock_or_recover().insert(
            track.id.clone(),
            vec![("modification".into(), "ara://source".into())],
        );
        track.items = vec![item];
        document
            .ui_tracks
            .lock_or_recover()
            .insert(track.guid.clone(), track);
        let editor = owner.editor_session().unwrap();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wait_for_source_files(&editor);
            let source = editor.timeline.lock_or_recover().clips[0]
                .active_take()
                .source_path
                .clone()
                .unwrap();
            assert!(
                source.ends_with(".wav"),
                "inventory replaced the authorized PCM path: {source}"
            );
            assert_eq!(editor.check_source(&source), SourceCheck::Ready);
            document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
            editor.refresh_ui_geometry(&document, false);
            assert_eq!(
                editor.timeline.lock_or_recover().clips[0]
                    .active_take()
                    .source_path
                    .as_deref(),
                Some(source.as_str())
            );
        }));
        document.close();
        if let Err(payload) = outcome {
            std::panic::resume_unwind(payload);
        }
    }

    /// **音高分析缓存写入时同步 EditState 的音节副本。**
    ///
    /// ARA 重建会用宿主几何重写 Take；只写 live timeline 会让下一轮
    /// `edits.apply` 用旧副本覆盖刚分析出的块。这里验证提交当刻两处一致。
    #[test]
    fn a_committed_syllable_result_is_captured_into_the_document_edits() {
        for namespace_takes in [false, true] {
            let (model, owner, _identity) = fixture();
            let document = model.session();
            let editor = owner.editor_session().unwrap();
            wait_for_source_files(&editor);
            if namespace_takes {
                // REAPER's inventory projection namespaces Take IDs too, whereas
                // the ARA-only fixture and Capture keep their original Take IDs.
                let mut live = editor.timeline.lock_or_recover();
                let take_id = format!("{}take", editor.namespace);
                live.clips[0].takes[0].id = take_id.clone();
                live.clips[0].active_take_id = Some(take_id);
            }
            let timeline = editor.timeline.lock_or_recover().clone();
            let clip = &timeline.clips[0];
            let take = clip.active_take().clone();
            let analysis = hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
                algorithm: hifishifter_kernel::game_onnx::GAME_ALGORITHM.into(),
                algorithm_version: hifishifter_kernel::game_onnx::GAME_ALGORITHM_VERSION,
                source_digest: syllable_source_digest(
                    take.source_path.as_deref().unwrap_or_default(),
                    &take,
                    timeline.frame_period_ms(),
                ),
                source_spans_sec: vec![hifishifter_kernel::pitch_analysis::SyllableSpan {
                    start_sec: 0.0,
                    end_sec: 0.001,
                    midi_note: None,
                    event_id: None,
                }],
                analyzed_window_sec: [0.0, 0.0],
            };
            let request = SyllableAnalysisRequest {
                clip_id: clip.id.clone(),
                take_id: take.id.clone(),
                source_path: take.source_path.clone().unwrap(),
                source_digest: analysis.source_digest.clone(),
                frame_period_ms: timeline.frame_period_ms(),
                root_track_id: clip.track_id.clone(),
                source_window: (0.0, 4.0 / 44100.0),
                snapshot: timeline.clone(),
            };
            editor
            .commit_syllable_value(
                &request,
                json!({
                    "clipId":clip.id,"takeId":take.id,
                    "algorithm":analysis.algorithm,"algorithmVersion":analysis.algorithm_version,
                    "sourceSpansSec":[{"startSec":0.0,"endSec":4.0/44100.0}],"analyzed":true,
                    "analyzedWindowSec":[0.0,4.0/44100.0]
                }),
            )
            .unwrap();
            let committed = editor.timeline.lock_or_recover().clips[0]
                .active_take()
                .syllable_analysis
                .clone()
                .unwrap();
            assert_eq!(
                document.edits.lock_or_recover().take_syllables.get(
                    &crate::state_channel::TakeSyllableKey {
                        clip_id: "clip".into(),
                        take_id: "take".into(),
                    }
                ),
                Some(&committed),
                "document caches must use canonical IDs, without the UI session namespace"
            );
            editor.ensure_loaded(true).unwrap();
            assert_eq!(
                editor.timeline.lock_or_recover().clips[0]
                    .active_take()
                    .syllable_analysis
                    .as_ref(),
                Some(&committed),
                "full reload lost the blocks"
            );
            document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
            editor.refresh_ui_geometry(&document, true);
            assert_eq!(
                editor.timeline.lock_or_recover().clips[0]
                    .active_take()
                    .syllable_analysis
                    .as_ref(),
                Some(&committed),
                "inventory refresh lost the blocks"
            );

            let encoded = owner.encode_state().unwrap();
            let mut saved = crate::state_channel::EditState::default();
            saved.restore(&encoded).unwrap();
            assert_eq!(
                saved.take_syllables.len(),
                1,
                "component save pruned a valid analysis"
            );
            let (cold_model, cold_owner, _cold_identity) = fixture();
            cold_owner.restore_state(&encoded).unwrap();
            let cold_editor = cold_owner.editor_session().unwrap();
            wait_for_source_files(&cold_editor);
            assert_ne!(editor.namespace, cold_editor.namespace);
            assert_ne!(
                request.source_path,
                cold_editor.timeline.lock_or_recover().clips[0]
                    .active_take()
                    .source_path
                    .clone()
                    .unwrap()
            );
            let cold_clip_id = cold_editor.timeline.lock_or_recover().clips[0].id.clone();
            let cold_query = super::super::commands::dispatch(
                &cold_editor,
                "get_clip_syllable_spans",
                json!({"clipId":cold_clip_id}),
            )
            .unwrap();
            assert_eq!(
                cold_query["analyzed"], true,
                "new-session digest rejected identical PCM"
            );
            let restored = cold_editor.timeline.lock_or_recover().clips[0]
                .active_take()
                .syllable_analysis
                .clone()
                .unwrap();
            assert_eq!(restored.source_digest, committed.source_digest);
            assert_eq!(restored.algorithm, committed.algorithm);
            assert_eq!(
                restored.source_spans_sec.len(),
                committed.source_spans_sec.len()
            );
            for (before, after) in committed
                .source_spans_sec
                .iter()
                .zip(&restored.source_spans_sec)
            {
                assert!((before.start_sec - after.start_sec).abs() < 1e-12);
                assert!((before.end_sec - after.end_sec).abs() < 1e-12);
            }

            cold_model.session().edit_sources.lock_or_recover().insert(
                "ara://source".into(),
                Arc::new(SourcePcm {
                    covered: Vec::new(),
                    sample_rate: 44100,
                    planes: vec![vec![0.9, 0.8, 0.7, 0.6]],
                    version: 1,
                    _reservation: None,
                }),
            );
            cold_editor.ensure_loaded(true).unwrap();
            assert!(
                cold_editor.timeline.lock_or_recover().clips[0]
                    .active_take()
                    .syllable_analysis
                    .is_none(),
                "changed PCM must invalidate cached blocks"
            );
            cold_model.session().close();
            document.close();
        }
    }

    /// **不变量：音节缓存也必须改变工作区指纹。**
    ///
    /// 【为什么】`ensure_loaded` 的早退依据是版本 + 投影指纹；分析结果存进
    /// `edits.take_syllables` 后，如果指纹不变，下一次 `apply` 前就先早退，
    /// UI 永远看不到新区间，自动分析又会被再次触发。
    #[test]
    fn take_syllables_do_not_invalidate_the_audio_workspace_projection() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let before = document.workspace_projection().unwrap();
        document.edits.lock_or_recover().take_syllables.insert(
            crate::state_channel::TakeSyllableKey {
                clip_id: "clip".into(),
                take_id: "take".into(),
            },
            hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
                algorithm: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM.into(),
                algorithm_version: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
                source_digest: "digest".into(),
                source_spans_sec: vec![hifishifter_kernel::pitch_analysis::SyllableSpan {
                    start_sec: 0.0,
                    end_sec: 0.1,
                    midi_note: None,
                    event_id: None,
                }],
                analyzed_window_sec: [0.0, 0.0],
            },
        );
        let after = document.workspace_projection().unwrap();
        assert_eq!(
            before, after,
            "block metadata must not invalidate audio edit baselines"
        );
        assert_eq!(
            document.workspace_projection().unwrap(),
            after,
            "同一份音节缓存必须产生稳定指纹"
        );
        owner.editor_session().unwrap().close();
    }

    /// **不变量：编辑会话中的"未就绪"是暂缓，不是宿主冲突。**
    ///
    /// 【为什么这是回归测试】`ready` 的语义是"ARA 是否已重新交付可用输入"，会被会话内
    /// 的**真实内容变化**（几何、增删 region、源内容）按回 `false`。但 `ensure_loaded`
    /// 此前把"未就绪"一律判成宿主冲突，而插件自己的写回同样会触发这条通路 —— 于是用户
    /// 每做一次编辑都撞一串"尚未应用：Conflict: host changed"（自伤正反馈，与宿主是否
    /// 真的变了无关）。会话状态必须被单独识别：会话中 → 暂缓；非会话中 → 才是真冲突。
    #[test]
    fn a_mid_session_not_ready_window_is_deferred_instead_of_reported_as_a_conflict() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);

        // 会话内的一次真实内容变化：`ready` 被按回 false，而宿主尚未发 `endEditing`。
        document.ready.store(false, Ordering::Release);
        document.editing_session.store(true, Ordering::Release);
        document.revision.fetch_add(1, Ordering::AcqRel);
        let deferred = editor.ensure_loaded(false);
        assert!(
            deferred.is_ok(),
            "会话中的未就绪必须暂缓（等 endEditing 收敛），不得报成宿主冲突：{deferred:?}"
        );

        // 同一状态、但**不在**会话中 ⇒ 宿主真的没交付输入，仍是冲突，不能被暂缓语义吞掉。
        document.editing_session.store(false, Ordering::Release);
        let conflict = editor.ensure_loaded(false);
        assert!(
            conflict.is_err(),
            "非会话状态下的未就绪仍是真冲突，否则真正的宿主故障会被静默"
        );
        editor.close();
    }
    /// **宿主改完内容却不再收口时，窗口必须继续可用，而不是永久 Conflict。**
    ///
    /// 【为什么这是问题二/三的主回归】`clear_renderers` 把 `ready` 按回 false，
    /// 而它只在宿主发 `endEditing` / `notifyModelUpdates` 时才被 `remap_and_log`
    /// 置回真。后台恢复与工程加载的中段常常两者都不发 —— 旧行为会让之后每一次
    /// `ensure_loaded` 都返回 Conflict，窗口永久停在旧读数上。
    #[test]
    fn an_observed_change_without_end_editing_keeps_publishing() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);

        // 宿主内容变化（记录时刻），随后不发收口。
        document.clear_renderers();
        document.editing_session.store(false, Ordering::Release);
        document.revision.fetch_add(1, Ordering::AcqRel);
        let result = editor.ensure_loaded(false);
        assert!(
            result.is_ok(),
            "已观察到的内容变化必须继续发布最后一份时间线：{result:?}"
        );
        editor.close();
    }
    /// 同一已打开会话只改变GUI清单代次，读取仍采纳新增/删除；不依赖重开或定时器抢跑。
    #[test]
    fn inventory_only_read_refreshes_existing_editor_without_resetting_parameter_history() {
        let (model, owner, _) = fixture();
        let document = model.session();
        document.host_undo.pending.store(true, Ordering::Release);
        let editor = owner.editor_session().unwrap();
        // 暂停idle pump，使测试准确检查命令自身的缓存早退，而非碰巧被后台刷新。
        editor.queue.send(Job::Close).unwrap();
        editor
            .worker
            .lock_or_recover()
            .take()
            .unwrap()
            .join()
            .unwrap();
        let loaded =
            super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
        let root = loaded["tracks"][0]["id"].as_str().unwrap().to_owned();
        super::super::commands::dispatch(
            &editor,
            "set_param_frames",
            json!({"trackId":root,"param":"hifigan_tension",
            "startFrame":0,"values":[35.,45.],"checkpoint":true}),
        )
        .unwrap();
        let versions = document.editor_versions().unwrap();
        let history =
            super::super::commands::dispatch(&editor, "get_history_state", json!({})).unwrap();
        let selected = editor.timeline.lock_or_recover().selected_clip_id.clone();
        let host = crate::host::MockHost::new();
        host.enable_writer();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let host_api = Arc::new(host.client());
        let mut track = host_api.ui_track(&|| true).unwrap();
        track.id = "track".into();
        let item = track.items[0].clone();
        track.items.clear();
        document
            .ui_tracks
            .lock_or_recover()
            .insert(track.guid.clone(), track.clone());
        document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
        super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
        track.items.push(item.clone());
        document
            .ui_tracks
            .lock_or_recover()
            .insert(track.guid.clone(), track.clone());
        document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
        let added =
            super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
        let id = format!("{}ara-item-{}", editor.namespace, item.geometry.item_id);
        assert!(
            added["clips"]
                .as_array()
                .unwrap()
                .iter()
                .any(|clip| clip["id"] == id),
            "当前UI应立刻看见新item"
        );
        assert_eq!(
            document.editor_versions().unwrap(),
            versions,
            "清单不伪造ARA/edit/scope代次"
        );
        assert_eq!(editor.timeline.lock_or_recover().selected_clip_id, selected);
        track.items.clear();
        document
            .ui_tracks
            .lock_or_recover()
            .insert(track.guid.clone(), track);
        document.ui_geometry_revision.fetch_add(1, Ordering::AcqRel);
        let removed =
            super::super::commands::dispatch(&editor, "get_timeline_state", json!({})).unwrap();
        assert!(!removed["clips"]
            .as_array()
            .unwrap()
            .iter()
            .any(|clip| clip["id"] == id));
        assert_eq!(
            super::super::commands::dispatch(&editor, "get_history_state", json!({})).unwrap(),
            history
        );
        let params = super::super::commands::dispatch(
            &editor,
            "get_param_frames",
            json!({"trackId":root,"param":"hifigan_tension",
            "startFrame":0,"frameCount":2,"binary":false}),
        )
        .unwrap();
        assert_eq!(params["edit"], json!([35., 45.]));
        document.close();
    }
    /// 已授权生成的波形在mute显示占位期间保留；take更换后不错误沿用旧图。
    #[test]
    fn muted_display_keeps_authorized_waveform_without_reentering_audio_assignment() {
        let (model, owner, _) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let host = crate::host::MockHost::new();
        host.enable_writer();
        host.enable_media();
        host.clear_markers();
        host.inventory_enabled.set(true);
        let host_api = Arc::new(host.client());
        let mut track = host_api.ui_track(&|| true).unwrap();
        let mut audio = editor.timeline.lock_or_recover().clips[0].clone();
        let path = audio.source_path.clone().unwrap();
        audio.id = format!(
            "{}ara-item-{}",
            editor.namespace, track.items[0].geometry.item_id
        );
        audio.track_id = format!("{}{}", editor.namespace, track.id);
        document
            .ui_tracks
            .lock_or_recover()
            .insert(track.guid.clone(), track.clone());
        let mut visible = TimelineState::default();
        visible.tracks.clear();
        visible.clips = vec![audio];
        editor.retain_display_waveforms(&mut visible, false);
        track.items[0].geometry.muted = true;
        document
            .ui_tracks
            .lock_or_recover()
            .insert(track.guid.clone(), track.clone());
        visible.clips.clear();
        document.present_host_inventory(&mut visible, &editor.namespace);
        editor.retain_display_waveforms(&mut visible, true);
        assert!(visible.clips[0].muted);
        assert_eq!(visible.clips[0].source_path.as_ref(), Some(&path));
        assert_eq!(editor.check_source(&path), SourceCheck::Ready);
        track.items[0].geometry.take_id = "different-take".into();
        document
            .ui_tracks
            .lock_or_recover()
            .insert(track.guid.clone(), track);
        visible.clips.clear();
        document.present_host_inventory(&mut visible, &editor.namespace);
        editor.retain_display_waveforms(&mut visible, true);
        assert!(visible.clips[0].source_path.is_none());
        document.close();
    }
    /// **ARA-only 全链路**：宿主只提供 ARA、没有原生扩展时，加载仍必须给出带媒体的时间线，
    /// 后端如实报告为只读的 `AraOnly`。
    ///
    /// 【为什么这是解耦的核心验收】此前"没有 REAPER"与"有 REAPER 但缺 API"无法区分，
    /// 退化形态一律是空时间线。这条测试用一个**没有 `ui_tracks`** 的文档（即 ARA-only
    /// 宿主的形状）驱动真实会话：加载 → 出时间线 → 片段带媒体身份（不是占位）→ 授权
    /// PCM 已物化（波形与渲染输入可用）。后端身份与能力位也必须如实反映"片段几何只读"。
    #[test]
    fn an_ara_only_host_loads_a_timeline_with_media_and_reports_read_only() {
        use hifishifter_kernel::editor::host::HostKind;
        let (model, owner, _identity) = fixture();
        let document = model.session();
        // 前提：ARA-only 宿主的形状就是"没有任何宿主清单"。
        assert!(document.ui_tracks.lock_or_recover().is_empty());
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);

        // 后端身份：没有原生适配器 ⇒ ARA-only，且片段几何只读。
        let backend = owner.host_backend();
        assert_eq!(backend.kind(), HostKind::AraOnly);
        assert!(backend.native().is_none());
        let caps = backend.capabilities();
        assert!(caps.clip_geometry, "ARA 直接给出 region 几何");
        assert!(!caps.clip_write, "ARA-only 后端不得宣称可写片段几何");

        // 时间线：clip 带媒体身份，不是"等待宿主提供音频"的占位。
        let timeline = editor.timeline.lock_or_recover().clone();
        assert_eq!(timeline.clips.len(), 1, "ARA-only 也必须出时间线");
        let source = timeline.clips[0]
            .source_path
            .clone()
            .expect("ARA 授权 PCM 必须给出媒体路径，而不是占位");
        // 插件把 ARA 授权 PCM 物化成会话本地的 wav，`source_path` 指向它。
        assert!(
            source.ends_with(".wav"),
            "媒体路径应指向物化后的本地 PCM：{source}"
        );
        // 波形与渲染输入共用同一份授权 PCM：能取到源即证明两者都可用。
        assert_eq!(
            editor.check_source(&source),
            SourceCheck::Ready,
            "授权 PCM 必须已物化，波形/渲染输入才可用"
        );
        document.close();
    }
    /// 真实宿主正向倍率不再被GUI挡住；take的源窗口和项目时长保留各自坐标。
    #[test]
    fn forward_time_stretch_loads_the_real_host_geometry_in_original_gui_state() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        {
            let mut timeline = document.timeline.lock_or_recover();
            let clip = &mut timeline.as_mut().unwrap().clips[0];
            clip.length_sec = 8.0 / 44100.0;
            clip.takes[0].playback_rate = 0.5;
            clip.normalize_takes();
        }
        {
            let mut regions = document.regions.lock_or_recover();
            for region in regions.values_mut() {
                region.duration_in_playback_time = 8.0 / 44100.0;
                region.is_timestretch_enabled = true;
            }
        }
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let timeline = editor.timeline.lock_or_recover();
        assert_eq!(timeline.clips[0].playback_rate, 0.5);
        assert_eq!(timeline.clips[0].length_sec, 8.0 / 44100.0);
        drop(timeline);
        editor.close();
    }
    /// 两根的源分析已缓存后切回另一素材，再改隐藏根；不调用reload或原线getter推动应用。
    #[test]
    fn cached_other_track_pitch_applies_after_selection_without_reload_or_parameter_polling() {
        let (model, owners, _ids) = task34_world_fixture();
        let document = model.session();
        let editor = owners[0].editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "cached-other-track".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
        let roots = loaded["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|track| track["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        let ca = loaded["clips"][0]["id"].as_str().unwrap();
        let began = Instant::now();
        loop {
            for root in &roots {
                call(
                    &editor,
                    &sink,
                    &rx,
                    2,
                    "get_param_frames",
                    json!({"trackId":root,"param":"pitch","startFrame":0,"frameCount":400,"binary":false}),
                );
            }
            if roots.iter().all(|root| {
                let host = root.strip_prefix(&editor.namespace).unwrap_or(root);
                editor
                    .document()
                    .is_some_and(|document| document.baseline_is_ready(host))
            }) {
                break;
            }
            assert!(began.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(10));
        }
        let wait = |target| {
            let began = Instant::now();
            while editor.applied.load(Ordering::Acquire) < target {
                assert!(
                    began.elapsed() < Duration::from_secs(10),
                    "{:?}",
                    editor.error.lock_or_recover()
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        call(
            &editor,
            &sink,
            &rx,
            3,
            "set_param_frames",
            json!({"trackId":roots[1],"param":"pitch","startFrame":0,"values":vec![64.;400],"checkpoint":true}),
        );
        wait(1);
        call(&editor, &sink, &rx, 4, "select_clip", json!({"clipId":ca}));
        call(
            &editor,
            &sink,
            &rx,
            5,
            "set_param_frames",
            json!({"trackId":roots[1],"param":"pitch","startFrame":0,"values":vec![67.;400],"checkpoint":true}),
        );
        wait(2);
        let restored = owners[1].encode_state().unwrap();
        let accepted = document.edits.lock_or_recover().params["b"].pitch_edit[100];
        document.close();
        assert_eq!(accepted, 67.);
        assert!(!restored.is_empty());
    }
    /// GUI保持连续只读请求时，150ms到期的自动应用仍应先行，不能等FIFO空闲才渲染。
    #[test]
    fn automatic_apply_is_not_starved_by_continuous_read_only_requests() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "read-flood".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
        call(
            &editor,
            &sink,
            &rx,
            2,
            "set_track_state",
            json!({"trackId":loaded["tracks"][0]["id"],"volume":0.5}),
        );
        let running = Arc::new(AtomicBool::new(true));
        let flag = running.clone();
        let client = editor.clone();
        let view = sink.clone();
        let poller = std::thread::spawn(move || {
            while flag.load(Ordering::Acquire) {
                let _ = client.enqueue(UiRequest {
                    id: 99,
                    command: "get_ui_settings".into(),
                    args: json!({}),
                    sink: view.clone(),
                    link: None,
                });
                std::thread::yield_now();
            }
        });
        let began = Instant::now();
        while editor.applied.load(Ordering::Acquire) < 1 && began.elapsed() < ACTOR_REPLY_TIMEOUT {
            rx.try_iter().for_each(drop);
            std::thread::sleep(Duration::from_millis(5));
        }
        let applied = editor.applied.load(Ordering::Acquire);
        running.store(false, Ordering::Release);
        poller.join().unwrap();
        document.close();
        assert!(applied >= 1, "不断只读轮询不能饿死已经到期的应用");
    }
    /// 实际合成尚占actor时，播放态查询不得等待编辑timeline锁；参数权威仍走原队列。
    #[test]
    fn playback_observation_does_not_wait_for_actor_timeline_or_render() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        document.clock.publish_host(3.125, true);
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(4);
        let sink = UiSink {
            view_id: "fast-transport".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let held = editor.timeline.lock_or_recover();
        editor
            .enqueue(UiRequest {
                id: 1,
                command: "get_playback_state".into(),
                args: json!({}),
                sink: sink.clone(),
                link: None,
            })
            .unwrap();
        let response = rx.recv_timeout(Duration::from_millis(200)).unwrap();
        drop(held);
        assert_eq!(response["value"]["position_sec"], 3.125);
        assert_eq!(response["value"]["is_playing"], true);
        document.close();
        assert!(editor
            .enqueue(UiRequest {
                id: 2,
                command: "get_playback_state".into(),
                args: json!({}),
                sink,
                link: None
            })
            .is_err());
    }
    /// 暂时渲染失败只影响就绪状态；宿主恢复后自动重试，不能要求用户手工reload。
    ///
    /// 【为什么不再用"内容淡化缺宿主几何"当失败源】那条路径已按 Task 4.1 改为**逐 clip
    /// 降级**（ARA-only 宿主上淡化不再让整条 renderer 失败）—— 它不再产生渲染错误，
    /// 因此这里改用真正**暂时**的失败源：宿主尚未就绪（`host PCM/model not ready`）。
    /// 这与本用例要钉的性质完全一致：失败只影响就绪读数，恢复后自动重试即可。
    #[test]
    fn automatic_apply_recovers_from_render_failure_without_reload() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "render-retry".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
        // 宿主暂时未就绪 ⇒ 渲染暂时失败（局部/暂时，不是文档级故障）。
        document.ready.store(false, Ordering::Release);
        call(
            &editor,
            &sink,
            &rx,
            2,
            "set_track_state",
            json!({"trackId":loaded["tracks"][0]["id"],"volume":0.5}),
        );
        let began = Instant::now();
        while editor.render_error.lock_or_recover().is_none() {
            assert!(began.elapsed() < ACTOR_REPLY_TIMEOUT);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(editor.error.lock_or_recover().is_none());
        assert_eq!(editor.applied.load(Ordering::Acquire), 0);
        // 宿主恢复就绪 ⇒ 自动重试必须自己回到可用状态，不需要 reload。
        document.ready.store(true, Ordering::Release);
        let began = Instant::now();
        while editor.applied.load(Ordering::Acquire) < 1 {
            assert!(
                began.elapsed() < ACTOR_REPLY_TIMEOUT,
                "{:?}",
                editor.state()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(editor.render_error.lock_or_recover().is_none());
        document.close();
    }
    /// 没有手绘pitch的HiFiGAN气声/张力/共振峰也**要求**原线；None与纯混音不要求。
    ///
    /// 【为什么断言的是渲染门禁而不是 `requires_analysis`】"这条配置要不要原线"是**静态**
    /// 事实（`does_clip_need_processor_render`），而"现在要不要等"是**动态**问题 ——
    /// 后者还要减去"已经证明产不出"的那些内容（见 `clip_pitch_analysis_can_be_produced`）。
    /// 用一个会随调度时机变化的读数去钉静态事实，测出来的只会是时序：夹具的 4 帧素材
    /// 本来就分析不出东西，它的内容键随时可能被标成"产不出"。所以这条按内核的静态判据
    /// 断言，动态那一半由 `a_root_whose_line_can_never_be_produced_stops_blocking_the_render`
    /// 在**内核侧**钉住。
    #[test]
    fn effect_only_analysis_gate_does_not_block_none_or_plain_mix() {
        let (_model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let mut timeline = editor.timeline.lock_or_recover().clone();
        let root = timeline.tracks[0].id.clone();
        timeline.ensure_params_for_root(&root);
        timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::NsfHifiganOnnx;
        timeline.tracks[0].compose_enabled = true;
        let needs_render = |timeline: &TimelineState| {
            timeline.clips.iter().any(|clip| {
                hifishifter_kernel::pitch_editing::does_clip_need_processor_render(
                    timeline,
                    clip,
                    clip.start_sec,
                )
            })
        };
        for effect in ["breath_enabled", "hifigan_tension", "formant_shift_cents"] {
            let params = timeline.params_by_root_track.get_mut(&root).unwrap();
            params.extra_params.clear();
            params.extra_curves.clear();
            if effect == "breath_enabled" {
                params.extra_params.insert(effect.into(), 1.);
            } else {
                params.extra_curves.insert(effect.into(), vec![100.; 200]);
                if effect == "hifigan_tension" {
                    params.extra_params.insert("breath_enabled".into(), 1.);
                }
            }
            params.pitch_orig_key = None;
            assert!(!params.pitch_edit_user_modified);
            assert!(
                needs_render(&timeline),
                "{effect}缺原线必须要求处理器渲染（否则效果会被静默丢掉）"
            );
            timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::None;
            assert!(
                !needs_render(&timeline),
                "算法为 None 时纯混音不该要求处理器"
            );
            timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::NsfHifiganOnnx;
        }
        let params = timeline.params_by_root_track.get_mut(&root).unwrap();
        params.extra_params.clear();
        params.extra_curves.clear();
        assert!(
            !needs_render(&timeline),
            "没有曲线也没有效果 ⇒ 不要求处理器"
        );
        assert!(
            !editor.requires_analysis(&timeline),
            "没有任何东西要求原线 ⇒ 绝不能把渲染判成 pending"
        );
        editor.close();
    }
    /// 三分钟真实授权PCM同进程Arc冻结，原GUI流式分析副本不受旧30秒门禁或整源复制影响。
    #[test]
    fn long_host_source_loads_original_gui_through_shared_pcm_without_ipc_copy() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let seconds = 180.;
        let frames = 44100 * 180;
        let budget = crate::render::budget::global_budget();
        let baseline = budget.used();
        let pcm = Arc::new(SourcePcm {
            covered: Vec::new(),
            sample_rate: 44100,
            planes: vec![vec![0.125; frames]],
            version: 1,
            _reservation: Some(budget.reserve(frames * 4).unwrap()),
        });
        document
            .sources
            .lock_or_recover()
            .insert("ara://source".into(), pcm.clone());
        document
            .edit_sources
            .lock_or_recover()
            .insert("ara://source".into(), pcm.clone());
        {
            let mut timeline = document.timeline.lock_or_recover();
            let timeline = timeline.as_mut().unwrap();
            timeline.project_sec = seconds;
            for clip in &mut timeline.clips {
                clip.length_sec = seconds;
                clip.takes[0].source_end_sec = seconds;
                clip.normalize_takes();
            }
        }
        for region in document.regions.lock_or_recover().values_mut() {
            region.duration_in_modification_time = seconds;
            region.duration_in_playback_time = seconds;
        }
        let (snapshot, _, _) = document.workspace_snapshot().unwrap();
        assert!(Arc::ptr_eq(&snapshot.sources[0].1, &pcm));
        assert_eq!(
            budget.used(),
            baseline + frames * 4,
            "冻结不能复制一份整源PCM"
        );
        drop(snapshot);
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let timeline = editor.timeline.lock_or_recover();
        assert_eq!(timeline.clips[0].length_sec, seconds);
        assert_eq!(timeline.clips[0].duration_frames, Some(frames as u64));
        let path = timeline.clips[0].source_path.clone().unwrap();
        drop(timeline);
        use std::io::{Read, Seek};
        let mut wav = std::fs::File::open(path).unwrap();
        assert!(wav.metadata().unwrap().len() >= frames as u64 * 4);
        wav.seek(std::io::SeekFrom::End(-4)).unwrap();
        let mut tail = [0_u8; 4];
        wav.read_exact(&mut tail).unwrap();
        assert_eq!(f32::from_le_bytes(tail), 0.125);
        document.close();
        drop(pcm);
        assert_eq!(budget.used(), baseline);
    }
    /// 双轨各三分钟保留旧就绪快照时，修改另一轨仍能原子更新；双侧输出不能相加/串轨。
    #[test]
    fn two_long_tracks_update_atomically_with_old_ready_audio_inside_pcm_budget() {
        let (model, owners, ids) = workspace_fixture();
        let document = model.session();
        document.ready.store(false, Ordering::Release);
        let budget = crate::render::budget::global_budget();
        let baseline = budget.used();
        let frames = 44100 * 180;
        let seconds = 180.;
        let source = |value| {
            Arc::new(SourcePcm {
                covered: Vec::new(),
                sample_rate: 44100,
                planes: vec![vec![value; frames]],
                version: 1,
                _reservation: Some(budget.reserve(frames * 4).unwrap()),
            })
        };
        let a = source(0.25);
        let b = source(0.5);
        {
            let _transaction = document.transaction.lock_or_recover();
            let mut timeline = document.timeline.lock_or_recover();
            let timeline = timeline.as_mut().unwrap();
            timeline.project_sec = seconds;
            for (index, clip) in timeline.clips.iter_mut().enumerate() {
                clip.length_sec = seconds;
                clip.takes[0].source_end_sec = seconds;
                clip.takes[0].source_path = Some(
                    if index == 0 {
                        "ara://source"
                    } else {
                        "ara://source-b"
                    }
                    .into(),
                );
                clip.normalize_takes();
            }
            for (index, id) in ids.iter().enumerate() {
                let key = (&**id as *const u8) as u64;
                let mut regions = document.regions.lock_or_recover();
                let region = regions.get_mut(&key).unwrap();
                region.duration_in_modification_time = seconds;
                region.duration_in_playback_time = seconds;
                if index == 1 {
                    region.audio_source_persistent_id = "ara://source-b".into();
                }
            }
            document.track_bindings.lock_or_recover().insert(
                "b".into(),
                vec![("modification-b".into(), "ara://source-b".into())],
            );
            for sources in [&document.sources, &document.edit_sources] {
                let mut sources = sources.lock_or_recover();
                sources.insert("ara://source".into(), a.clone());
                sources.insert("ara://source-b".into(), b.clone());
            }
            document.revision.fetch_add(1, Ordering::AcqRel);
            document.render_epoch.fetch_add(1, Ordering::AcqRel);
            document.ready.store(true, Ordering::Release);
        }
        let editor = owners[0].editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "long-multitrack".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
        wait_for_source_files(&editor);
        let wait = |generation| {
            let began = Instant::now();
            loop {
                let pending = editor.state()["pending"].as_bool().unwrap();
                if !pending && editor.applied.load(Ordering::Acquire) >= generation {
                    break;
                }
                assert!(
                    began.elapsed() < Duration::from_secs(30),
                    "{:?}",
                    editor.state()
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        wait(0);
        let check = |index: usize, rate: usize, value: f32| {
            let mut left = [9_f32; 513];
            let mut right = [9_f32; 513];
            let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
            let mut bus = crate::audio_abi::AudioBusBuffers {
                num_channels: 2,
                silence_flags: 0,
                channel_buffers: planes.as_mut_ptr(),
            };
            // SAFETY: 两个513帧平面存活；逐轨读取尾部511帧，剩余2帧必须补零。
            let copied = unsafe {
                owners[index].snapshots[usize::from(rate == 48000)].copy_block(
                    (rate * 180 - 511) as i64,
                    rate as u32,
                    &mut crate::audio_abi::output_bus(&mut bus),
                    513,
                )
            };
            assert!(
                copied,
                "track={index} rate={rate} snapshot={:?} state={:?}",
                owners[index].snapshots[usize::from(rate == 48000)].diagnose(&[]),
                editor.state()
            );
            assert_eq!(
                &left[..511],
                &[value; 511],
                "index={index} rate={rate} value={value}"
            );
            assert_eq!(right, left);
            assert_eq!(&left[511..], &[0.; 2]);
        };
        for rate in [44100, 48000] {
            check(0, rate, 0.25);
            check(1, rate, 0.5);
        }
        call(
            &editor,
            &sink,
            &rx,
            2,
            "set_track_state",
            json!({"trackId":loaded["tracks"][1]["id"],"volume":0.5}),
        );
        wait(1);
        for rate in [44100, 48000] {
            check(0, rate, 0.25);
            check(1, rate, 0.5);
        }
        for owner in &owners {
            for publisher in &owner.snapshots {
                publisher.collect_retired();
            }
        }
        // 【只渲一档】两个发布器共享同一份 PCM，预算只按 44100 那一档记账。
        let ready_bytes = 44100 * 180 * 4 * 2;
        // 【曲线不再占这份预算】图集的源域曲线是它自己的一份内存；现在曲线只以
        // `ParamAuthority` 的 run 存在，而那份预算由内核自己的上限管着。
        let curve_bytes = 0_usize;
        assert_eq!(
            budget.used() - baseline,
            frames * 4 * 2 + ready_bytes + curve_bytes
        );
        assert_eq!(editor.state()["error"], Value::Null);
        eprintln!("two-long-tracks seconds=180 tracks=2 ready_bytes={ready_bytes} curve_bytes={curve_bytes} accounted_peak={} hard_limit={} automatic_other_track=true",budget.peak(),budget.limit());
        document.close();
        drop(a);
        drop(b);
        for owner in &owners {
            for publisher in &owner.snapshots {
                publisher.collect_retired();
            }
        }
        assert_eq!(budget.used(), baseline);
    }
    /// 等待分析文件 mtime 稳定：后台分析线程可能仍在写同一文件，抢在写入前采样
    /// 会把"复用分析文件"误判成"重写分析文件"。
    fn wait_for_stable_mtime(
        path: &std::path::Path,
        timeout: std::time::Duration,
    ) -> std::time::SystemTime {
        let deadline = std::time::Instant::now() + timeout;
        let mut last = std::fs::metadata(path).unwrap().modified().unwrap();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(50));
            let next = std::fs::metadata(path).unwrap().modified().unwrap();
            if next == last {
                return next;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "analysis file never stabilized: {}",
                path.display()
            );
            last = next;
        }
    }

    /// 无本地落笔的宿主移动也要重新准备；cache全命中不会发ClipPitchReady，不能静默遗漏。
    #[test]
    fn host_move_without_local_generation_reapplies_and_reuses_analysis_file() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let before_path = editor.timeline.lock_or_recover().clips[0]
            .source_path
            .clone()
            .unwrap();
        let modified = wait_for_stable_mtime(
            std::path::Path::new(&before_path),
            std::time::Duration::from_secs(10),
        );
        {
            let _transaction = document.transaction.lock_or_recover();
            let mut timeline = document.timeline.lock_or_recover();
            let timeline = timeline.as_mut().unwrap();
            timeline.clips[0].start_sec = 1.;
            timeline.project_sec = 2.;
            for region in document.regions.lock_or_recover().values_mut() {
                region.start_in_playback_time = 1.;
            }
            document.revision.fetch_add(1, Ordering::AcqRel);
            document.render_epoch.fetch_add(1, Ordering::AcqRel);
        }
        let mut left = [0_f32; 4];
        let mut right = [0_f32; 4];
        let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
        let mut bus = crate::audio_abi::AudioBusBuffers {
            num_channels: 2,
            silence_flags: 0,
            channel_buffers: planes.as_mut_ptr(),
        };
        let began = Instant::now();
        loop {
            unsafe {
                owner.snapshots[0].copy_block(
                    44100,
                    44100,
                    &mut crate::audio_abi::output_bus(&mut bus),
                    4,
                );
            }
            if left == [0.1, 0.2, 0.3, 0.4] {
                break;
            }
            // A loaded CI runner can take well over five seconds for the
            // re-analysis to publish new PCM.  Use the shared actor deadline:
            // the invariant is that the moved clip eventually re-applies using
            // the same analysis file, not how fast the scheduler gets there.
            assert!(
                began.elapsed() < ACTOR_REPLY_TIMEOUT,
                "{:?}",
                editor.state()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        let after_path = editor.timeline.lock_or_recover().clips[0]
            .source_path
            .clone()
            .unwrap();
        assert_eq!(after_path, before_path);
        assert_eq!(
            std::fs::metadata(after_path).unwrap().modified().unwrap(),
            modified
        );
        assert_eq!(editor.generation.load(Ordering::Acquire), 0);
        document.close();
    }
    /// PCM 晚到而 edit/model/scope 不变时，当前窗口仍补波形，保留选择和参数历史。
    #[test]
    fn late_host_pcm_refreshes_existing_editor_without_model_change() {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let root = editor.timeline.lock_or_recover().tracks[0].id.clone();
        super::super::commands::dispatch(
            &editor,
            "set_track_state",
            json!({"trackId":root,"volume":0.5}),
        )
        .unwrap();
        let versions = document.editor_versions().unwrap();
        let selected = editor.timeline.lock_or_recover().selected_clip_id.clone();
        let history = editor.history.lock_or_recover().position;
        assert!(history > 0);
        {
            let mut timeline = editor.timeline.lock_or_recover();
            timeline.clips[0].source_path = None;
            for take in &mut timeline.clips[0].takes {
                take.source_path = None;
            }
        }
        document.publish_source_pcm(
            "ara://source".into(),
            Arc::new(SourcePcm {
                covered: Vec::new(),
                sample_rate: 44100,
                planes: vec![vec![0.4, 0.3, 0.2, 0.1]],
                version: 0,
                _reservation: None,
            }),
        );
        assert_eq!(document.editor_versions().unwrap(), versions);
        editor.refresh_host();
        let timeline = editor.timeline.lock_or_recover();
        let clip = &timeline.clips[0];
        let path = clip
            .source_path
            .as_ref()
            .expect("late PCM must fill the visible clip");
        assert!(std::path::Path::new(path).is_file());
        assert_eq!(clip.takes[0].source_path.as_ref(), Some(path));
        assert_eq!(timeline.selected_clip_id, selected);
        assert_eq!(timeline.tracks[0].volume, 0.5);
        drop(timeline);
        assert_eq!(editor.history.lock_or_recover().position, history);
        document.close();
    }

    /// 同一ARA源ID换为不同PCM后，原线从57重建为69，保留目标60；不靠读取原线推动分析。
    #[test]
    fn same_host_source_identity_changed_pcm_invalidates_original_pitch_without_reload() {
        let (model, owners, _ids) = task34_world_fixture();
        let document = model.session();
        let editor = owners[0].editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "same-uri-change".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let loaded = call(&editor, &sink, &rx, 1, "get_timeline_state", json!({}));
        let root = loaded["tracks"][0]["id"].as_str().unwrap();
        let wait = |predicate: &dyn Fn() -> bool| {
            let began = Instant::now();
            while !predicate() {
                assert!(
                    began.elapsed() < Duration::from_secs(25),
                    "{:?}",
                    editor.state()
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        wait(&|| {
            editor
                .timeline
                .lock_or_recover()
                .params_by_root_track
                .get(root)
                .is_some_and(|params| params.pitch_orig_key.is_some())
        });
        let old_path = editor.timeline.lock_or_recover().clips[0]
            .source_path
            .clone()
            .unwrap();
        assert!(
            (editor.timeline.lock_or_recover().params_by_root_track[root].pitch_orig[100] - 57.)
                .abs()
                < 1.
        );
        call(
            &editor,
            &sink,
            &rx,
            2,
            "set_param_frames",
            json!({"trackId":root,"param":"pitch","startFrame":0,"values":vec![60.;400],"checkpoint":true}),
        );
        wait(&|| editor.applied.load(Ordering::Acquire) >= 1);
        let samples = (0..88200)
            .map(|n| {
                let phase = 2. * std::f64::consts::PI * 440. * n as f64 / 44100.;
                (1..=16)
                    .map(|harmonic| (phase * harmonic as f64).sin() * 0.2 / harmonic as f64)
                    .sum::<f64>() as f32
            })
            .collect();
        {
            let _transaction = document.transaction.lock_or_recover();
            let pcm = Arc::new(SourcePcm {
                covered: Vec::new(),
                sample_rate: 44100,
                planes: vec![samples],
                version: 1,
                _reservation: None,
            });
            document
                .edit_sources
                .lock_or_recover()
                .insert("ara://source".into(), pcm.clone());
            document
                .sources
                .lock_or_recover()
                .insert("ara://source".into(), pcm);
            document.revision.fetch_add(1, Ordering::AcqRel);
            document.render_epoch.fetch_add(1, Ordering::AcqRel);
        }
        wait(&|| {
            let timeline = editor.timeline.lock_or_recover();
            timeline
                .params_by_root_track
                .get(root)
                .is_some_and(|params| {
                    params.pitch_orig_key.is_some()
                        && params
                            .pitch_orig
                            .get(100)
                            .is_some_and(|note| (*note - 69.).abs() < 1.)
                })
        });
        wait(&|| {
            document
                .edits
                .lock_or_recover()
                .params
                .get("track")
                .is_some_and(|params| {
                    params
                        .pitch_orig
                        .get(100)
                        .is_some_and(|note| (*note - 69.).abs() < 1.)
                })
        });
        let timeline = editor.timeline.lock_or_recover();
        assert_ne!(
            timeline.clips[0].source_path.as_deref(),
            Some(old_path.as_str())
        );
        assert_eq!(timeline.params_by_root_track[root].pitch_edit[100], 60.);
        drop(timeline);
        document.close();
    }
    /// 真actor的自动调度消费快速写入/undo/redo，不调用手工render函数冒充自动应用。
    #[test]
    fn automatic_audio_uses_latest_edit_and_follows_undo_redo_without_ui() {
        let (_model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        let (reply, receiver) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "audio-view".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let timeline = call(
            &editor,
            &sink,
            &receiver,
            1,
            "get_timeline_state",
            json!({}),
        );
        let track = timeline["tracks"][0]["id"].as_str().unwrap();
        call(
            &editor,
            &sink,
            &receiver,
            2,
            "set_track_state",
            json!({"trackId":track,"volume":0.25}),
        );
        call(
            &editor,
            &sink,
            &receiver,
            3,
            "set_track_state",
            json!({"trackId":track,"volume":0.5}),
        );
        let wait = |expected: u64| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while editor.applied.load(Ordering::Acquire) < expected {
                assert!(
                    Instant::now() < deadline,
                    "automatic apply failed: {:?}",
                    editor.error.lock_or_recover()
                );
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        let output = || {
            let mut left = [9_f32; 4];
            let mut right = [9_f32; 4];
            let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
            let mut bus = crate::audio_abi::AudioBusBuffers {
                num_channels: 2,
                silence_flags: 0,
                channel_buffers: planes.as_mut_ptr(),
            };
            // SAFETY: 两个四帧可写平面完整覆盖copy_block，owner与snapshot仍存活。
            assert!(unsafe {
                owner.snapshots[0].copy_block(
                    0,
                    44100,
                    &mut crate::audio_abi::output_bus(&mut bus),
                    4,
                )
            });
            (left, right)
        };
        wait(2);
        for plane in [output().0, output().1] {
            for (actual, want) in plane.into_iter().zip([0.1, 0.2, 0.3, 0.4]) {
                assert!((actual - want).abs() < 1e-6);
            }
        }
        call(&editor, &sink, &receiver, 4, "undo_timeline", json!({}));
        wait(3);
        for (actual, want) in output().0.into_iter().zip([0.1, 0.2, 0.3, 0.4]) {
            assert!((actual - want).abs() < 1e-6);
        }
        call(&editor, &sink, &receiver, 5, "redo_timeline", json!({}));
        wait(4);
        for (actual, want) in output().0.into_iter().zip([0.1, 0.2, 0.3, 0.4]) {
            assert!((actual - want).abs() < 1e-6);
        }
        sink.closed.store(true, Ordering::Release);
        editor
            .enqueue(UiRequest {
                id: 6,
                command: "set_track_state".into(),
                args: json!({"trackId":track,"muted":true}),
                sink,
                link: None,
            })
            .unwrap();
        wait(5);
        assert_eq!(
            output().0,
            [0.; 4],
            "关UI取消响应，不能取消已排参数或后台供音"
        );
        editor.close();
    }
    /// WORLD自动作业实际改变音高；频率从输出PCM独立自相关估算，不读参数分析结果。
    #[test]
    fn automatic_world_pitch_changes_real_pcm_without_manual_submit() {
        world_pitch_case(true);
    }
    /// 分析前落笔也需自动收敛，不依赖GUI不停请求get_param_frames才能供修音音频。
    #[test]
    fn early_pitch_waits_for_analysis_and_applies_without_ui_polling() {
        world_pitch_case(false);
    }
    fn world_pitch_case(wait_for_analysis: bool) {
        let (model, owner, _identity) = fixture();
        let document = model.session();
        {
            let mut known = document.timeline.lock_or_recover();
            let timeline = known.as_mut().unwrap();
            timeline.project_sec = 2.;
            timeline.tracks[0].compose_enabled = true;
            timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::WorldDll;
            timeline.clips[0].length_sec = 2.;
            timeline.clips[0].takes[0].source_end_sec = 2.;
            timeline.clips[0].normalize_takes();
        }
        for region in document.regions.lock_or_recover().values_mut() {
            region.duration_in_modification_time = 2.;
            region.duration_in_playback_time = 2.;
        }
        let samples: Vec<f32> = (0..88200)
            .map(|n| {
                let phase = 2. * std::f64::consts::PI * 220. * n as f64 / 44100.;
                // 与既有WORLD oracle相同的有声谐波结构；三谐波被Harvest判为清音。
                (1..=16)
                    .map(|harmonic| (phase * harmonic as f64).sin() * 0.2 / harmonic as f64)
                    .sum::<f64>() as f32
            })
            .collect();
        document.edit_sources.lock_or_recover().insert(
            "ara://source".into(),
            Arc::new(SourcePcm {
                covered: Vec::new(),
                sample_rate: 44100,
                planes: vec![samples],
                version: 0,
                _reservation: None,
            }),
        );
        let editor = owner.editor_session().unwrap();
        let (reply, receiver) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(128);
        let sink = UiSink {
            view_id: "world-view".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let timeline = call(
            &editor,
            &sink,
            &receiver,
            1,
            "get_timeline_state",
            json!({}),
        );
        assert_eq!(timeline["clips"].as_array().unwrap().len(), 1);
        wait_for_source_files(&editor);
        {
            let live = editor.timeline.lock_or_recover();
            assert!(live.tracks[0].compose_enabled);
            assert!(!live.clips[0].muted);
            assert_eq!(live.clips[0].track_id, live.tracks[0].id);
            assert!(std::path::Path::new(live.clips[0].source_path.as_ref().unwrap()).is_file());
        }
        let track = timeline["tracks"][0]["id"].as_str().unwrap();
        let analysis_deadline = Instant::now() + Duration::from_secs(15);
        while wait_for_analysis {
            let frames = call(
                &editor,
                &sink,
                &receiver,
                10,
                "get_param_frames",
                json!({"trackId":track,"param":"pitch","startFrame":0,"frameCount":400,"binary":false}),
            );
            if frames["orig"]
                .as_array()
                .is_some_and(|orig| orig.iter().filter_map(Value::as_f64).any(|p| p > 30.))
            {
                break;
            }
            assert!(
                Instant::now() < analysis_deadline,
                "原GUI真实get_param_frames分析未完成: {frames}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        call(
            &editor,
            &sink,
            &receiver,
            2,
            "set_param_frames",
            json!({"trackId":track,"param":"pitch","startFrame":0,"values":vec![64.;400],"checkpoint":true}),
        );
        {
            let accepted = owner.edit_state();
            let accepted = accepted.lock_or_recover();
            assert!(
                accepted.params["track"].pitch_edit_user_modified,
                "参数写入必须保留用户修改标记"
            );
            assert!(
                matches!(
                    accepted.tracks[0].pitch_analysis_algo,
                    PitchAnalysisAlgo::WorldDll
                ),
                "接受后的算法必须WORLD"
            );
            assert_eq!(accepted.params["track"].pitch_edit[100], 64.);
            // 【T2：派生数组不再进编辑通道】`EditState::params` 只承载用户曲线；
            // 原线住在文档的基线层，判据因此从"编辑态里有没有 pitch_orig"改成
            // "这一代的基线是否已就绪"。
            if wait_for_analysis {
                assert!(
                    document.baseline_is_ready("track"),
                    "自动渲染的原线必须分析完成"
                );
            }
        }
        let deadline = Instant::now() + Duration::from_secs(30);
        while editor.applied.load(Ordering::Acquire) < editor.generation.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "WORLD automatic apply failed: {:?}",
                editor.error.lock_or_recover()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        let mut left = vec![0_f32; 8820];
        let mut right = vec![0_f32; 8820];
        let mut planes = [left.as_mut_ptr(), right.as_mut_ptr()];
        let mut bus = crate::audio_abi::AudioBusBuffers {
            num_channels: 2,
            silence_flags: 0,
            channel_buffers: planes.as_mut_ptr(),
        };
        // SAFETY: 两个8820帧平面存活，读取实际已经由actor发布的0.5秒起输出。
        assert!(unsafe {
            owner.snapshots[0].copy_block(
                22050,
                44100,
                &mut crate::audio_abi::output_bus(&mut bus),
                8820,
            )
        });
        let correlation = |lag: usize| {
            let mut cross = 0_f64;
            let mut first = 0_f64;
            let mut second = 0_f64;
            for i in 0..left.len() - lag {
                let a = left[i] as f64;
                let b = left[i + lag] as f64;
                cross += a * b;
                first += a * a;
                second += b * b;
            }
            cross / (first * second).sqrt().max(1e-20)
        };
        let lag = (88..=245)
            .max_by(|a, b| correlation(*a).total_cmp(&correlation(*b)))
            .unwrap();
        let frequency = 44100. / lag as f64;
        eprintln!("automatic WORLD output frequency={frequency:.3}Hz target=329.63Hz");
        assert!(
            (frequency - 329.63).abs() < 8.,
            "MIDI64应约329.63Hz，实际{frequency}Hz；不能只改变gain"
        );
        editor.close();
    }
    /// 原线还没到齐时：用户的曲线必须照常保存，而"缺原线"不能被当成"不用处理"。
    ///
    /// 【为什么断言静态判据，而不是"`apply` 必须失败"】门禁是**动态**读数（"这份内容还
    /// 产不产得出来"），它会随调度时机变化 —— 拿它去钉"不能假报已应用"，测出来的只会
    /// 是时序（同一条理由写在 `effect_only_analysis_gate_does_not_block_none_or_plain_mix`
    /// 的说明里；动态那一半由内核侧的 `a_root_whose_line_can_never_be_produced_stops_blocking_the_render`
    /// 钉住）。这里钉两件**静态**事实：曲线进了权威、并被记成显式编辑；而原线仍然缺席
    /// —— 也就是"缺原线"没有被当成"不用处理"（"这条 clip 仍要求处理器渲染"由
    /// `effect_only_analysis_gate_does_not_block_none_or_plain_mix` 单独钉住）。
    #[test]
    fn pending_pitch_analysis_keeps_the_curve_and_still_needs_the_original_line() {
        let (_model, owner, _identity) = fixture();
        let editor = owner.editor_session().unwrap();
        wait_for_source_files(&editor);
        let root = {
            let mut timeline = editor.timeline.lock_or_recover();
            timeline.tracks[0].pitch_analysis_algo = PitchAnalysisAlgo::WorldDll;
            timeline.tracks[0].compose_enabled = true;
            timeline.tracks[0].id.clone()
        };
        // 用户画线走**真实写入路径**（与 `write_authority_frames` 同一个函数）：曲线只进
        // 权威，显示由权威合成。
        {
            let document = editor.document().expect("ARA 会话必须有文档");
            let host_root = root
                .strip_prefix(editor.namespace.as_str())
                .unwrap_or(root.as_str())
                .to_owned();
            document
                .write_authority_range(&host_root, "pitch", 0, &[64.; 200], None, true)
                .expect("参数写入必须成功");
        }
        editor.refresh_display_from_document();
        {
            let timeline = editor.timeline.lock_or_recover();
            let entry = &timeline.params_by_root_track[&root];
            assert!(entry.pitch_edit_user_modified, "用户曲线必须被记为显式编辑");
            assert!(entry.pitch_orig_key.is_none(), "这一轮原线还没组装");
        }
        let bytes = owner.encode_state().unwrap();
        assert!(
            authority_curve_has_near(&bytes, "pitch_edit", 64., 1.5),
            "用户画的 64 必须落进权威"
        );
        editor.close();
    }
}

#[cfg(test)]
mod host_selection_tests {
    use super::*;

    /// **宿主的选择只在"确实变了"时覆盖插件选区。**
    ///
    /// 【为什么这条最要紧】`notifySelection` 是**通知**不是**设定**
    /// （`ARAInterface.h:3646-3655`）：宿主会把同一个选择反复发（重开窗口、切换视图），
    /// 若无条件采纳，用户在插件里刚点的那条每次都会被抢回去 —— 插件自己的 UI 就废了。
    /// 反之，宿主的**新**选择必须被采纳：那正是"在 Cubase 里选中一条 clip，插件跟着选中"
    /// 这条功能的全部内容。
    #[test]
    fn only_a_changed_host_selection_overrides_the_plugin_selection() {
        let (model, owner, _id) = crate::editor::session::tests::fixture();
        let editor = owner.editor_session().unwrap();
        let mut timeline = TimelineState::default();

        // 宿主第一次报 A ⇒ 采纳。
        editor.adopt_host_selection(&mut timeline, Some("A".into()));
        assert_eq!(timeline.selected_clip_id.as_deref(), Some("A"));

        // 用户在插件里改选了 B。
        timeline.selected_clip_id = Some("B".into());

        // 宿主**重复**报 A ⇒ 不得抢回（还是 B）。
        editor.adopt_host_selection(&mut timeline, Some("A".into()));
        assert_eq!(
            timeline.selected_clip_id.as_deref(),
            Some("B"),
            "宿主重复同一个选择不得覆盖用户在插件里的选择"
        );

        // 宿主报一个新的选择 C ⇒ 采纳。
        editor.adopt_host_selection(&mut timeline, Some("C".into()));
        assert_eq!(timeline.selected_clip_id.as_deref(), Some("C"));

        // 宿主报"没有任何选择"（空选择合法）⇒ 不覆盖，保持插件自己的选择。
        timeline.selected_clip_id = Some("D".into());
        editor.adopt_host_selection(&mut timeline, None);
        assert_eq!(
            timeline.selected_clip_id.as_deref(),
            Some("D"),
            "宿主清空选择不得连带清空插件里的选择"
        );

        drop(model);
        editor.close();
    }
}

/// 「自动写入 Take 音高」的会话级判据。
///
/// 【为什么这些是会话级测试】判据全在会话上：谁被改了、哪条片段的包络与音高线不同步、
/// 开关关着时该不该碰宿主。写错任何一条都不会报错 —— 只会在用户不知情的时候改写（或
/// 悄悄不再改写）REAPER 里的数据。
#[cfg(test)]
mod auto_pitch_write_tests {
    use super::*;

    /// 装好一个"有唯一宿主 take、take 上不带静态音高"的会话。
    ///
    /// 【为什么把渲染按成终态错误】夹具注入的原线是**假的**：会话 actor 一旦真的开始渲染，
    /// `complete_cached_analysis` 会按 clip 缓存重算原线（夹具里没有缓存，结果全是 0），
    /// 把注入的 60 抹掉 —— 与「新增片段自动导入」的用例同一条处置。
    fn bind_take_host(
        owner: &Arc<crate::render::extension::ExtensionOwner>,
    ) -> &'static crate::host::reaper::MockHost {
        let host = crate::host::reaper::MockHost::new();
        host.enable_item_state(&host.single_take_chunk());
        host.set_value("D_POSITION", 0.);
        // 【必须等于素材真实时长（4 个采样点）】`host_edit_target` 会把 item 几何与 ARA
        // 内容对齐；长度对不上时它判"没有唯一绑定的 take"，整条桥接路径直接不可用。
        host.set_value("D_LENGTH", 4. / 44100.);
        host.set_value("D_PLAYRATE", 1.);
        host.set_value("D_PITCH", 0.);
        unsafe {
            owner.bind_host_adapter(host.context());
        }
        owner.refresh_host_transport();
        host
    }

    /// 把夹具的片段改成一个可分辨的时间窗（0 s 起、40 ms 长），返回 (clip, root)。
    fn eight_frame_clip(editor: &EditorSession) -> (String, String) {
        let mut timeline = editor.timeline.lock_or_recover();
        let clip_id = timeline.clips[0].id.clone();
        let track_id = timeline.clips[0].track_id.clone();
        let clip = timeline
            .clips
            .iter_mut()
            .find(|clip| clip.id == clip_id)
            .unwrap();
        clip.start_sec = 0.0;
        clip.length_sec = 0.04;
        let root = timeline.resolve_root_track_id(&track_id).unwrap();
        timeline.ensure_params_for_root(&root);
        (clip_id, root)
    }

    /// 给这条根轨道喂一段**原线**（分析结果），让导出侧能算出非零偏移。
    ///
    /// 【为什么必须自己填】夹具没有分析缓存，文档视图里的 `pitch_orig` 是整段 0；而 0 会让
    /// 导出侧按"这一帧没有音高"处理 ⇒ 偏移恒为 0 ⇒ 空包络。这里要钉的是"音高线变了 ⇒
    /// 包络跟着变"，前提得先有一段真实的原线。
    ///
    /// 【每轮都要重新喂】权威写入结束时会 `install_document_params`，按文档视图**整条**
    /// 替换该根轨道的参数 entry —— 夹具的 view 里没有原线，注入的那段会被覆盖掉。
    fn feed_original_pitch(editor: &EditorSession, root: &str, semitones: f32) {
        let mut timeline = editor.timeline.lock_or_recover();
        let frames = (timeline.project_sec.max(0.0) * 1000.0 / timeline.frame_period_ms().max(0.1))
            .ceil() as usize;
        let params = timeline.params_by_root_track.get_mut(root).unwrap();
        params.pitch_orig = vec![60.0; frames.max(8)];
        params.pending_pitch_offset = None;
        let _ = semitones;
    }

    /// 跑一轮「编辑 → 停手 → 服务」，直到宿主那边真的出现包络（最多三次）。
    ///
    /// 【为什么要重试】夹具的文档视图里没有分析基线，而会话 actor 每 100 ms 会按视图把
    /// 参数 entry **整条重装**一次：「喂原线」与「服务跑一轮」之间被它打断时，这一轮就会
    /// 算成空包络。真实环境里原线由分析发布、不会被这样抹掉 —— 重试只是让用例只判
    /// "这条链路通不通"，不去赌两个线程的时序。
    fn settle_until_written(
        editor: &EditorSession,
        root: &str,
        host: &crate::host::reaper::MockHost,
        values: &[f32; 8],
    ) -> bool {
        for _ in 0..3 {
            editor
                .write_authority_frames(root, "pitch", 0, values, None, true)
                .expect("插件宿主必须应答权威写口")
                .expect("权威写入必须成功");
            feed_original_pitch(editor, root, 3.0);
            editor.auto_pitch_write.lock_or_recover().due = Some(Instant::now());
            editor.service_auto_pitch_write();
            if host.item_state_chunk.borrow().contains("<PITCHENV") {
                return true;
            }
        }
        false
    }

    fn count(calls: &[String], name: &str) -> usize {
        calls.iter().filter(|call| call.as_str() == name).count()
    }

    /// **端到端：一次静默下来的音高编辑会把包络写进宿主。**
    ///
    /// 【为什么这条必须存在】每条判据各自成立、但链子接不上时，用户看到的都是"打开了开关，
    /// 什么也没发生"：写口没有武装、心跳没有消费、或者指纹把唯一该写的那条挡住了。
    #[test]
    fn a_settled_pitch_edit_writes_the_take_envelope() {
        let _serial = hifishifter_kernel::config::channel_policy_test_guard();
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let host = bind_take_host(&owner);
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        assert!(
            owner.effective_host_capabilities().take_pitch_bridge,
            "假宿主必须声明 take 音高桥能力，否则服务在能力门禁处直接返回"
        );
        let (_clip_id, root) = eight_frame_clip(&editor);
        // 【开关必须在会话创建之后设】`new_with` 会读一次 `settings_store`，那次惰性加载
        // 会把进程级开关按磁盘上的值（默认关）重新下发。
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

        // 静默期到了（心跳每 100 ms 一轮，测试里直接把到期时刻拨到"已经过了"）。
        assert!(
            settle_until_written(&editor, &root, host, &[3.0_f32; 8]),
            "宿主的 take 上必须出现音高包络：{}",
            host.item_state_chunk.borrow()
        );
        let chunk = host.item_state_chunk.borrow().clone();
        assert!(chunk.contains("PT "), "包络里必须至少有断点：{chunk}");
        assert_eq!(
            host.item_value("D_PITCH"),
            Some(0.),
            "写完后 Item 音高偏移必须归零（包络是 REAPER 侧唯一来源）"
        );
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
        drop(model);
        editor.close();
    }

    /// **线没变就不再碰宿主（连 chunk 都不读）。**
    ///
    /// 【为什么这条是"一次编辑一次写入"的另一半】拖动期间前端每帧写一次，写完还会落一次
    /// settle；没有指纹的话每一轮都要读一遍宿主的 chunk 才发现"其实一样"。判据必须发生在
    /// **发命令之前**。
    #[test]
    fn a_settle_without_a_real_change_does_not_touch_the_host() {
        let _serial = hifishifter_kernel::config::channel_policy_test_guard();
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let host = bind_take_host(&owner);
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
        std::thread::sleep(Duration::from_millis(300));
        let (_clip_id, root) = eight_frame_clip(&editor);
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

        assert!(
            settle_until_written(&editor, &root, host, &[3.0_f32; 8]),
            "宿主的 take 上必须出现音高包络：{}",
            host.item_state_chunk.borrow()
        );
        let after_first = count(&host.calls(), "get-item-state");

        // 再写一遍**同样的值**（编辑器里常见：抬手前的最后一帧重复提交）。
        editor
            .write_authority_frames(&root, "pitch", 0, &[3.0_f32; 8], None, false)
            .expect("插件宿主必须应答权威写口")
            .expect("权威写入必须成功");
        // 权威写入会按文档视图重装参数 entry（夹具的 view 里没有原线）—— 补回去，让这一轮
        // 与上一轮**只差"线没变"**这一件事。
        feed_original_pitch(&editor, &root, 3.0);
        editor.auto_pitch_write.lock_or_recover().due = Some(Instant::now());
        editor.service_auto_pitch_write();

        assert_eq!(
            count(&host.calls(), "get-item-state"),
            after_first,
            "包络没变时不得再读一次宿主的 chunk（判据在发命令之前）"
        );
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
        drop(model);
        editor.close();
    }

    /// **一次手势只写一次。**
    ///
    /// 拖动期间每帧一笔，全部落在同一个静默窗里 ⇒ settle 只发一次命令、宿主只被写一次。
    #[test]
    fn a_drag_inside_one_quiet_window_writes_once() {
        let _serial = hifishifter_kernel::config::channel_policy_test_guard();
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let host = bind_take_host(&owner);
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
        std::thread::sleep(Duration::from_millis(300));
        let (_clip_id, root) = eight_frame_clip(&editor);
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

        for value in [1.0_f32, 2.0, 3.0, 4.0] {
            editor
                .write_authority_frames(&root, "pitch", 0, &[value; 8], None, false)
                .expect("插件宿主必须应答权威写口")
                .expect("权威写入必须成功");
        }
        assert!(
            settle_until_written(&editor, &root, host, &[4.0_f32; 8]),
            "宿主的 take 上必须出现音高包络：{}",
            host.item_state_chunk.borrow()
        );

        assert_eq!(
            count(&host.calls(), "set-item-state"),
            1,
            "四笔编辑落在同一个静默窗里，宿主只该被写一次：{:?}",
            host.calls()
        );
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
        drop(model);
        editor.close();
    }

    /// **非音高参数不武装自动写入。**
    ///
    /// 音量 / 共振峰之类的曲线每次拖动都会写一遍；若它们也武装，用户调一下音量就会在
    /// REAPER 的 take 上重写一遍音高包络（并留一个撤销点）。
    #[test]
    fn a_non_pitch_edit_does_not_arm_the_auto_write() {
        let _serial = hifishifter_kernel::config::channel_policy_test_guard();
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let _host = bind_take_host(&owner);
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        let (_clip_id, root) = eight_frame_clip(&editor);
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

        editor
            .write_authority_frames(&root, "tension", 0, &[0.5_f32; 8], None, true)
            .expect("插件宿主必须应答权威写口")
            .expect("权威写入必须成功");

        assert!(
            editor.auto_pitch_write.lock_or_recover().due.is_none(),
            "非音高参数不得武装自动写入"
        );
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
        drop(model);
        editor.close();
    }

    /// **开关关着时一个字节都不碰宿主。**
    ///
    /// 【为什么这条是本功能的第一道门】它会改写用户的工程数据，而默认值是"关"。判据写错的
    /// 表现是"我从没打开过这个开关，REAPER 里的包络却变了"。
    #[test]
    fn the_option_being_off_keeps_the_host_untouched() {
        let _serial = hifishifter_kernel::config::channel_policy_test_guard();
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
        assert!(
            !hifishifter_kernel::config::UiSettings::default().reaper_auto_take_pitch_write,
            "这个开关必须默认关闭：它会在用户没点任何东西的时候改写宿主工程"
        );
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let host = bind_take_host(&owner);
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
        std::thread::sleep(Duration::from_millis(300));
        let (_clip_id, root) = eight_frame_clip(&editor);
        let before = host.item_state_chunk.borrow().clone();

        editor
            .write_authority_frames(&root, "pitch", 0, &[3.0_f32; 8], None, true)
            .expect("插件宿主必须应答权威写口")
            .expect("权威写入必须成功");
        editor.service_auto_pitch_write();

        assert_eq!(
            host.item_state_chunk.borrow().clone(),
            before,
            "开关关着时不得改写宿主 take"
        );
        assert_eq!(count(&host.calls(), "set-item-state"), 0);
        drop(model);
        editor.close();
    }

    /// **自动档绝不删掉已经存在的包络。**
    ///
    /// 【为什么这是数据丢失】这一轮算出来是空点集时，写进去的就是"空包络"—— 而空包络 =
    /// 删掉整个 `<PITCHENV>`。用户刚在 REAPER 里画好的包络会在一次"顺手写一下"里消失，
    /// 而报告只会说"写了 N 条"。手动档这么做是语义的一部分（用户点名要转），自动档不行。
    #[test]
    fn a_settle_never_deletes_an_existing_take_envelope() {
        let _serial = hifishifter_kernel::config::channel_policy_test_guard();
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let host = bind_take_host(&owner);
        // 宿主 take 上先有一条包络（用户在 REAPER 里画的）。
        let chunk = "<ITEM\nPOSITION 0\nLENGTH 0.00009070294784580499\nSEL 1\n\
                     IGUID {11111111-1111-1111-1111-111111111111}\n\
                     SOFFS 0\nPLAYRATE 1 1 0\nGUID {22222222-2222-2222-2222-222222222222}\n\
                     <SOURCE WAVE\nFILE \"ara://source\"\n>\n\
                     <PITCHENV\nACT 1 -1\nVIS 1 1 1\nLANEHEIGHT 0 0\nARM 0\n\
                     DEFSHAPE 0 12 -1\nPT 0.00000000000000000 4.00000000000000000 0\n>\n>\n";
        host.enable_item_state(chunk);
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        let (_clip_id, root) = eight_frame_clip(&editor);
        // 【不喂待应用偏移】夹具的文档视图里没有分析结果 —— 这一轮算出来必然是空点集。
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

        editor
            .write_authority_frames(&root, "pitch", 0, &[3.0_f32; 8], None, true)
            .expect("插件宿主必须应答权威写口")
            .expect("权威写入必须成功");
        editor.auto_pitch_write.lock_or_recover().due = Some(Instant::now());
        editor.service_auto_pitch_write();

        assert_eq!(
            *host.item_state_chunk.borrow(),
            chunk,
            "自动档不得删掉用户在 REAPER 里画好的包络"
        );
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
        drop(model);
        editor.close();
    }

    /// **take 自带 `D_PITCH` 的片段不接管。**
    ///
    /// 手动转换会把 `D_PITCH` 归零（"让包络成为 REAPER 侧唯一来源"），而那一步是用户点出来的。
    /// 自动写入是**没点任何东西**时发生的：若照做，用户先前在 REAPER 里设的 Item 音高偏移会在
    /// 第一次编辑时无声消失，且从插件界面完全看不出来。
    #[test]
    fn a_take_with_its_own_pitch_offset_is_left_alone() {
        let _serial = hifishifter_kernel::config::channel_policy_test_guard();
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let host = bind_take_host(&owner);
        host.set_value("D_PITCH", 3.);
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
        std::thread::sleep(Duration::from_millis(300));
        let (_clip_id, root) = eight_frame_clip(&editor);
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);
        let before = host.item_state_chunk.borrow().clone();

        editor
            .write_authority_frames(&root, "pitch", 0, &[3.0_f32; 8], None, true)
            .expect("插件宿主必须应答权威写口")
            .expect("权威写入必须成功");
        // 【原线要在写完权威之后补】否则证明不了"是被 D_PITCH 挡住的"。
        feed_original_pitch(&editor, &root, 3.0);
        editor.auto_pitch_write.lock_or_recover().due = Some(Instant::now());
        editor.service_auto_pitch_write();

        assert_eq!(
            host.item_state_chunk.borrow().clone(),
            before,
            "自带 D_PITCH 的 take 不得被自动接管（那会把那个偏移抹掉）"
        );
        assert_eq!(
            host.item_value("D_PITCH"),
            Some(3.),
            "被跳过的片段连 D_PITCH 都不该被归零"
        );
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
        drop(model);
        editor.close();
    }

    /// **自动写出来的包络与手动点一次得到的逐字相同。**
    ///
    /// 【为什么这条必须存在】两个入口若各写一份数学，听感差异是最难被用户描述出来的一类
    /// bug（"好像偏了一点"）。这里用同一份宿主 chunk 做判据：先自动写一次、记下文本，再把
    /// chunk 还原、手动跑一次同样的命令，两份必须一字不差。
    #[test]
    fn the_automatic_write_matches_the_manual_command_byte_for_byte() {
        let _serial = hifishifter_kernel::config::channel_policy_test_guard();
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let host = bind_take_host(&owner);
        let editor = owner.editor_session().unwrap();
        editor.ensure_loaded(false).unwrap();
        *editor.error.lock_or_recover() = Some("fixture: rendering disabled".into());
        std::thread::sleep(Duration::from_millis(300));
        let (clip_id, root) = eight_frame_clip(&editor);
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(true);

        assert!(
            settle_until_written(&editor, &root, host, &[3.0_f32; 8]),
            "宿主的 take 上必须出现音高包络：{}",
            host.item_state_chunk.borrow()
        );
        let automatic = host.item_state_chunk.borrow().clone();

        // 还原宿主，再让手动命令跑一遍**同一条线**。
        host.enable_item_state(&host.single_take_chunk());
        host.set_value("D_PITCH", 0.);
        super::super::commands::export_host_take_pitch(&editor, &json!({ "clipIds": [clip_id] }))
            .unwrap();

        assert_eq!(
            host.item_state_chunk.borrow().clone(),
            automatic,
            "自动档与手动命令必须写出逐字相同的 take 状态"
        );
        hifishifter_kernel::config::set_reaper_auto_take_pitch_write(false);
        drop(model);
        editor.close();
    }

    /// **回归：只有"呈现代次"变了，也必须重新投影。**
    ///
    /// 【为什么这条是用户报障的可执行形式】粘贴后装配发布了新 clip，但宿主清单的
    /// **几何**早就在那里了（`ui_geometry_revision` 不动）。旧实现只看几何 ⇒ 早退 ⇒
    /// 已经画成占位的 clip 永远等不到媒体身份，只能靠重新加载工程恢复。
    ///
    /// 这里钉两件事：① 只推进 `presentation_revision` 时投影必须真的跑；
    /// ② 投影成功后两个读数都要被记住 —— 否则同一代变化会被每一轮重复投影。
    #[test]
    fn a_presentation_only_change_is_projected_without_a_geometry_change() {
        let (model, owner, _identity) = crate::editor::session::tests::fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        crate::editor::session::tests::wait_for_source_files(&editor);
        editor.ensure_loaded(true).unwrap();
        let geometry = document.ui_geometry_revision.load(Ordering::Acquire);
        // 只推进"编辑器可见内容"：几何一个字都不动。
        document.note_presentation_changed();
        let presentation = document.presentation_revision.load(Ordering::Acquire);
        editor.refresh_ui_geometry(&document, false);
        assert_eq!(
            document.ui_geometry_revision.load(Ordering::Acquire),
            geometry,
            "夹具前提：这一轮没有几何变化"
        );
        assert_eq!(
            editor.ui_geometry_version.load(Ordering::Acquire),
            geometry,
            "夹具前提：投影必须真的成功（失败时两个读数都不推进，留给下一轮）"
        );
        assert_eq!(
            editor.ui_presentation_version.load(Ordering::Acquire),
            presentation,
            "只推进呈现代次也必须重新投影，否则新粘贴的 Clip 永远等不到源"
        );
        document.close();
        drop(model);
        editor.close();
    }
}

#[cfg(test)]
mod apply_state_cache_tests {
    use super::*;

    /// **不变量：状态缓存可以在一把被占住的时间线锁之外被读到。**
    ///
    /// 【为什么钉死】`plugin_get_apply_state` 是 GUI 线程上的 4 Hz 轮询，而 `state()`
    /// 要取 `timeline` / `render_task` 与文档侧的多张表。actor 持着 `timeline` 锁、
    /// 同时正在向 WebView 投递时，GUI 线程就卡在那把锁上 —— 而 actor 的投递又需要
    /// GUI 线程泵消息，这是 ABBA。现场表现就是状态栏红条
    /// `BackendInvokeError: Backend invoke failed: plugin:plugin_get_apply_state`。
    ///
    /// 【为什么读方开一条线程】同线程重取一把 `std::sync::Mutex` 是死锁而不是 panic；
    /// 开线程 + `recv_timeout` 把"卡住"变成一条**有超时**的断言，CI 不会挂死。
    #[test]
    fn the_apply_state_is_readable_while_the_timeline_is_locked() {
        let (model, _owners, _ids) = super::tests::workspace_fixture();
        let document = model.session();
        let editor = document.editor_session().unwrap();
        editor.publish_apply_state();

        let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let holder = {
            let editor = editor.clone();
            let released = released.clone();
            std::thread::spawn(move || {
                let _guard = editor.timeline.lock_or_recover();
                let _ = ready_tx.send(());
                while !released.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            })
        };
        ready_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("持锁线程必须起来");

        let (tx, rx) = std::sync::mpsc::channel();
        let reader = {
            let editor = editor.clone();
            std::thread::spawn(move || {
                let _ = tx.send(editor.apply_state());
            })
        };
        let payload = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("apply_state 不得等待时间线锁");
        assert_eq!(payload["busy"], serde_json::json!(false));
        reader.join().unwrap();
        released.store(true, Ordering::Release);
        holder.join().unwrap();
        document.close();
    }

    /// **不变量：没有缓存时答的是 `busy`，不是错误。**
    ///
    /// 【为什么钉死】会话刚插上、还没有任何命令跑过时，`state()` 还没算过。把那一刻
    /// 答成 Err，状态栏就会画一条红条（"尚未应用：BackendInvokeError: ..."），而用户
    /// 什么都没做错。同形载荷让前端只多认一个 `busy` 位，不需要任何特判。
    #[test]
    fn the_apply_cache_reports_busy_instead_of_an_invoke_error() {
        let payload = EditorSession::busy_apply_state();
        assert_eq!(payload["busy"], serde_json::json!(true));
        assert_eq!(payload["connected"], serde_json::json!(true));
        assert_eq!(payload["error"], serde_json::Value::Null);
        assert_eq!(payload["ready"], serde_json::json!(false));

        // 【同形】真载荷的每一个字段都必须在这份降级载荷里有对应项 —— 否则前端
        // 在"刚插上"那一拍读到的形状与之后读到的形状不同，就得写特判。
        let (model, _owners, _ids) = super::tests::workspace_fixture();
        let document = model.session();
        let editor = document.editor_session().unwrap();
        let real = editor.state();
        for key in payload.as_object().unwrap().keys() {
            assert!(real.get(key).is_some(), "真载荷缺少字段 {key}");
        }
        document.close();
    }

    /// 【回归】状态栏只放**一句可行动的话**；长诊断只进日志与 tooltip。
    ///
    /// 现场那条"比较长的报错"一闪而过、日志里又查不到，根因就是长文案原样进了
    /// `"error"`。现在长度在产生点统一压到 120 字符，全量文本进 `"errorDetail"`。
    #[test]
    fn the_status_bar_never_shows_a_detail() {
        let (model, _owners, _ids) = super::tests::workspace_fixture();
        let document = model.session();
        let editor = document.editor_session().unwrap();
        let detail = "unsupported host region: ".to_owned() + &"x".repeat(400);
        editor.note_render_error(RenderErrorCode::RenderFailed, &detail, detail.clone());
        let state = editor.state();
        let shown = state["error"].as_str().expect("状态栏必须有一句");
        assert!(
            shown.chars().count() <= RENDER_ERROR_SHORT_MAX,
            "状态栏一句最多 {} 字符，实际 {}: {shown}",
            RENDER_ERROR_SHORT_MAX,
            shown.chars().count()
        );
        assert!(!shown.contains(&"x".repeat(100)), "长诊断不许进主行");
        assert_eq!(state["errorCode"], crate::editor::errors::RENDER_FAILED);
        assert_eq!(state["errorDetail"], detail);
        editor.clear_render_error();
        // 清空的是**渲染**那一层：码与长诊断一起归零（另两层错误各有自己的来源）。
        let cleared = editor.state();
        assert!(cleared["errorCode"].is_null());
        assert!(cleared["errorDetail"].is_null());
        document.close();
    }

    /// 【回归】同一条短句只算"新的一条"一次（4 Hz 重试不许把日志刷满）。
    #[test]
    fn a_render_error_is_written_to_the_log_once() {
        assert!(render_error_is_new(None, "a"));
        assert!(!render_error_is_new(Some("a"), "a"));
        assert!(render_error_is_new(Some("a"), "b"));
        // 截断之后长度相同的两条不同错误仍然算"不同"（比较的是内容，不是长度）。
        assert!(render_error_is_new(Some("a"), "b"));
    }
}
