//! **Policy 层**：编辑器视图的全部判定，一行平台代码都没有。
//!
//! 这里原来是 `editor/webview.rs` 里除了建窗口之外的所有东西：在途预算、慢车道、
//! 撤销门、几何回执、宿主回复重投、让路状态机、分组 id、`close_track_gaps` /
//! `rename_clip_take` 改写、以及那张 600 行的命令分发表。三份拷贝必然漂移，
//! 所以它只有一份，三个平台共用。
//!
//! 【为什么是「自由函数 + `Rc<RefCell<EditorClient>>`」而不是「`&mut self` 方法」】
//! 因为**宿主回调会重入**：`deliver` 里的 `history_jump` 是宿主回调，它可能同步回到
//! 本模块改 `host_replies`。原实现用 `Rc<RefCell<..>>` + "调用宿主前先释放借用" 的
//! 纪律处理这件事，那段纪律是**二十多处的显式 `drop`/作用域**（每处都有注释说明为什么）。
//! 改成 `&mut self` 会把它们全部推翻重写 —— 那是纯风险，没有收益。
//!
//! 【为什么 `port` 是 `Rc<dyn EditorPort>` 而不是引用】端口在窗口创建之后才存在
//! （WebView2 的控制器是异步的），而 `EditorClient` 早于它构造。

use super::port::{EditorPort, NativeWindow};
use super::protocol;
use crate::editor::host_key_relay;
use crate::sync::MutexExt;
use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

/// 在途请求上限。
const PENDING_BUDGET: usize = 32;
/// 在途请求的存活时间。超过它仍未收到回复的请求视为"永远不会回"。
///
/// 【为什么是 30 秒】与各处 `HostReply::until` 的等待窗口一致：正常的宿主回流
/// （一次 `get_timeline_state` + ARA 重认领）在数百毫秒内完成；30 秒仍无回复只可能是
/// 请求已被丢弃。超时后剔除该条目，避免永久占用预算。
const PENDING_TTL: std::time::Duration = std::time::Duration::from_secs(30);

/// 慢车道请求的存活预算。
///
/// 【为什么不是 `PENDING_TTL`】那 30 秒回答的是"一次正常的宿主回流多久没回就该判丢"。
/// 慢车道的任务以分钟计（基准测试实测 31–134 秒），用同一个数字只会把"正在跑"判成
/// "回执丢了"，并打出那条误导性的 `expired without a reply`。
///
/// 【为什么是 30 分钟而不是"永不过期"】它只是**绊线**：前端 15 分钟就放弃了，这里留
/// 双倍余量，只为不让一个真正卡住的条目永久占着 map。永远不过期等于把"卡死"变成
/// "静默占位"，那是更难查的一类缺陷。
const SLOW_PENDING_TTL: std::time::Duration = std::time::Duration::from_secs(30 * 60);

/// 单个编辑请求最多重投多少次（等待宿主几何/媒体追上）。
///
/// 【为什么必须有上限】回复泵由 20 ms 定时器驱动。没有上限时，一个**永不收敛**的
/// 等待会以 50 Hz 空转到 `until`（30 s ≈ 1500 次 `get_timeline_state`），每次都争
/// 同一把文档事务。有了预算，失败在几秒内转成明确的终态错误，用户可以据此处置。
///
/// 【为什么是 64 而不是 24】预算与 `until` 是一双必须一起取值的参数：退避序列
/// 20/40/80/160/320ms 之后封顶 500ms，24 次的饱和总时长 ≈ 9.6 s —— **比它要服务的
/// 30 s 窗口先死**。真机（REAPER + take FX 倒放）恰恰落在这个缝里：宿主侧写回已成功，
/// ARA 文档再同步在 +11 s 才到，完成门在 10.6 s 就报了终态错误。64 次的饱和总时长
/// ≈ 30.1 s ≥ 30 s 窗口：只要判据仍有等待的意义，预算就不再先于窗口耗尽；
/// 永不收敛的等待仍会在窗口结束时转成同一条终态错误（`until` 才是真正的上限）。
const HOST_REPLY_RETRY_BUDGET: u32 = 64;

/// 第 `attempt` 次重投前的等待：20 ms 起指数退避，上限 500 ms。
///
/// 【为什么起点仍是 20 ms】宿主追上几何通常只要一两帧；第一档保持与定时器同频，
/// 不牺牲正常情况的响应速度，只把"长期不收敛"从 50 Hz 压到 2 Hz。
fn host_reply_retry_backoff(attempt: u32) -> std::time::Duration {
    // attempt 从 1 起算（第一次重投前），所以第 1 档就是 20 ms。
    let shift = attempt.saturating_sub(1).min(5);
    let millis = 20_u64.saturating_mul(1_u64 << shift).min(500);
    std::time::Duration::from_millis(millis)
}

/// 一条"本该重投、却被闸挡下"的回复必须留下理由。
///
/// 【为什么这不是普通诊断】上一轮现场的导入回执是"判据成立、一次重投都没发生、
/// 日志一个字都没有"—— 也就是一个**不可恢复的判定没有留下"为什么不可恢复"**。
/// 四个理由各自指向一处：`budget` 用完、`window` 到期、`lease` 编辑租约换了、
/// `queue` actor 队列拒收。没有这四个词，下一次只能再猜一遍。
fn report_reply_finalized_without_retry(id: u64, reason: &str, command: &str) {
    hifishifter_kernel::log_limiter::emit_limited_key(
        log::Level::Warn,
        "host.reply.no-retry",
        format_args!(
            "[host] reply finalized without retry: id={id} reason={reason} command={command}"
        ),
    );
}

/// 把前端上报的错误文本折成一个**稳定、有界**的限流键片段。
///
/// 【为什么截断】键里带的是运行期数据（方法名、错误摘要、栈）。不截断就等于把
/// 整条栈当成键 —— 而栈里往往含地址/行号这类每次都变的内容，会让"同一类错误"
/// 每次都落进新桶，限流器形同虚设。64 字符足以区分 invoke 方法名与错误分类，
/// 又不会让键本身变成新的日志体量。
/// 前端自报错误的统一落盘口。
///
/// 【为什么抽成自由函数】VST3 的 `EditorClient` 与 CLAP 的视图协议是两条入站路径，
/// 但"页面报了一个错"是同一件事：同一条限流键、同一个级别、同一行格式。分成两份
/// 实现的下场是两边限流窗口不同，一边刷屏一边安静。
///
/// 【为什么按 (message, detail) 分桶限流，而不是原样落盘】这个入口是**运行期数据
/// 驱动**的：每个失败的方法名是一类新错误。此前每条都原样写进日志，实测把一个终态
/// 错误（组件已关闭而页面仍在轮询）放大成 50 分钟 19,056 行、轮转文件合计约 32 MB
/// 纯噪声 —— 用户报障时真正有用的线索全被冲掉。现在每类错误各自 10 秒最多一条，
/// 且窗口内被抑制的条数会在下一条输出前以 `[throttled]` 汇总行补记。
///
/// 【为什么是 Warn 而不是 Info】页面自己报的错是**故障信号**，而默认日志级别是
/// Warn —— Info 级的限流诊断在本构建里一条都不会输出。
pub fn log_frontend_error(args: &serde_json::Value) {
    use hifishifter_kernel::log_policy;
    use hifishifter_kernel::logfile::log_field;
    let policy = log_policy::policy();
    let requested = args["level"].as_str().unwrap_or("error");
    let accepted = match requested {
        "warn" => policy.frontend_accept.warn,
        "info" => policy.frontend_accept.info,
        "debug" => policy.frontend_accept.debug,
        _ => policy.frontend_accept.error,
    };
    // 「无」档严格零产出：不格式化、不限流、不跨宿主日志后端。
    if !accepted || !policy.file_enabled {
        return;
    }
    let message = args["message"].as_str().unwrap_or("");
    let detail = args["detail"].as_str().unwrap_or("");
    let key = format!(
        "frontend:{}:{}",
        truncate_key(message),
        truncate_key(detail)
    );
    // G16：插件侧也要单行化 + 按档位截断（此前直接打印整条 JSON，可伪造日志行）。
    let safe = log_field(
        &format!("Embedded frontend: {message} | detail: {detail}"),
        policy.detail_cap_chars,
    );
    let level = match requested {
        "warn" => log::Level::Warn,
        "info" => log::Level::Info,
        "debug" => log::Level::Debug,
        _ => log::Level::Error,
    };
    hifishifter_kernel::log_limiter::emit_limited_key(level, &key, format_args!("{safe}"));
}
fn truncate_key(text: &str) -> String {
    const MAX: usize = 64;
    if text.len() <= MAX {
        return text.to_owned();
    }
    // 按字符边界截断，避免在多字节 UTF-8 中间切开造成 panic。
    let mut end = MAX;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

/// 一组 clip id → 宿主 `I_GROUPID`（`1..=host_edit::HOST_GROUP_ID_MAX`）。
///
/// 【为什么是哈希而不是"显式序号"】序号要从当前编组集合取 `max+1`，而本处理器在
/// UI 线程读到的 `editor.timeline` 未必已含刚提交的上一次编组 ⇒ 两次快速编组会取到
/// 同一个序号，反而把两组并成一组。哈希只依赖**本次选择**：同一选择恒等（幂等），
/// 不受提交时序影响。
///
/// 【为什么必须折进区间】旧实现 `raw & 0x7fff_ffff` 会给出到 `2^31-1` 的值，而宿主
/// 只收 `0..=HOST_GROUP_ID_MAX`：约 7% 的编组会撞上 "invalid host item group id"，
/// 整条 `set_clips_state_bulk` 被拒。取模后用到全部 32 位熵，同时保证落在区间内。
fn host_group_id_for(clip_ids: &[String]) -> i32 {
    let joined = clip_ids.join("\n");
    let digest = blake3::hash(joined.as_bytes());
    let mut bytes = [0_u8; 4];
    bytes.copy_from_slice(&digest.as_bytes()[..4]);
    (u32::from_le_bytes(bytes) % crate::host::host_edit::HOST_GROUP_ID_MAX as u32 + 1) as i32
}

/// 一次模态交互（文件对话框）前后的视图身份。
///
/// 两个分量，缺一不可：
/// * **owner 指针** —— 每个组件一个 owner。它回答"对话框开着的时候用户换了实例 / 关了窗吗"。
/// * **文档租约代次**（只有 ARA 形态有）—— 它回答"还属于同一份文档吗"。同一 owner 上换了
///   ARA 文档时 owner 指针不变，光看它会让对话框选出的路径落到新文档上。
///
/// 【为什么不能只用 `authorize`】它需要一份文档，而 Capture 形态**永远没有**文档 ——
/// 那些对话框（文件夹选择、另存为、打开 MIDI、导出布局/主题/记事本）与"哪个文档"无关，
/// 却会因为一个与它们无关的前置条件整块不可用。
type InteractionIdentity = (usize, Option<u64>);

fn interaction_identity(
    link: &crate::editor::routing::EditorLink,
) -> Result<InteractionIdentity, String> {
    let owner = link.owner()?;
    let lease = match owner.editor_document() {
        Ok(document) => Some(link.authorize(&document)?),
        // Capture：没有文档可租；身份退化成 owner 本身。
        Err(_) => None,
    };
    Ok((Arc::as_ptr(&owner) as usize, lease))
}

/// 与 [`interaction_identity`] 配对：身份没变即这次交互仍然有效。
fn interaction_unchanged(
    link: &crate::editor::routing::EditorLink,
    before: &InteractionIdentity,
) -> bool {
    interaction_identity(link).is_ok_and(|now| now == *before)
}
/// 一条视图的全部判定状态。
///
/// 【与旧 `BrowserState` 的差别只有四处】`hwnd` 变成 `window`（`usize`，跨平台句柄）、
/// `controller`/`error_window` 移进平台端口、多了就绪门（`ready` + `queue`）、
/// 多了"投递连续失败 ⇒ 自毁"的计数器（`post_failures` / `dead`）。其余字段逐字未改。
pub(crate) struct EditorClient {
    /// 本视图身份。回执与事件都带它，前端据此丢弃属于别的实例的消息。
    pub(crate) view_id: String,
    /// 宿主路由（实例 / 文档租约 / 私有状态）。
    pub(crate) link: Arc<crate::editor::routing::EditorLink>,
    /// 回执与事件的唯一出口（actor 与慢车道往这里写）。
    pub(crate) sink: crate::editor::session::UiSink,
    replies: mpsc::Receiver<serde_json::Value>,
    events: mpsc::Receiver<serde_json::Value>,
    /// 视图是否已关闭。关闭后一切入站消息与出站投递都是无操作。
    pub(crate) closed: bool,
    /// 本视图的平台句柄，原样交给文件对话框与让路原语。
    pub(crate) window: NativeWindow,
    /// 焦点离开本编辑器之前，**最后一个**拿到焦点的宿主窗口（0 = 还不知道）。
    ///
    /// 【为什么需要它】"把键盘交给宿主"要把焦点还到**原来的地方**，而不是随便哪个祖先
    /// 窗口。`WM_KILLFOCUS` 的 `wParam` 正是"即将获得焦点"的那个窗口 —— 我们在那一刻
    /// 记下它，交还时优先还给它（见 `host_key_relay`）。
    pub(crate) previous_focus: usize,
    /// 出站端口。`None` = 平台还没把原生视图接上。
    port: Option<Rc<dyn EditorPort>>,
    /// 页面是否已就绪（导航完成）。未就绪时出站消息只入队。
    ready: bool,
    /// 视图建立时刻。既用来算 `[gui] page ready after {n}ms`，也是路由宽限期的起点。
    opened_at: std::time::Instant,
    /// 路由兜底是否已经试过（只试一次，见 [`try_route_fallback`]）。
    route_fallback_tried: bool,
    /// 就绪前的待发队列（见 `4.3`）。
    queue: std::collections::VecDeque<(String, super::outbound::OutboundKind)>,
    /// 连续投递失败次数；页面进程死掉后它只增不减，是"视图该自毁"的唯一判据。
    post_failures: u32,
    /// 已经判定为死视图（投递连续失败或平台报告进程崩溃）。
    dead: bool,
    /// 是否已经就"页面一直没就绪"报过一次。只为不把同一条错误重复刷进界面。
    reported_not_ready: bool,
    /// 在途请求 id → 它的插入时刻与预算。
    ///
    /// 【为什么带时刻】`pending` 只在**收到回复**时移除（`pump` 的 `retain_mut`）。
    /// 若某个请求永远不回（文档关闭、投递失败、actor 丢弃），条目会永久残留；累积到
    /// 32（各处的预算上限）后，本视图会**拒绝一切后续命令**。
    /// 带时刻就能在定时器里超时剔除，把"永久失效"降级成"这一次超时"。
    ///
    /// 【为什么预算跟着请求走】见 `SLOW_PENDING_TTL`：慢车道的任务是分钟级的，
    /// 用 30 秒去判它"没有回复"只会把"正在跑"误判成"丢了"。
    pending: std::collections::HashMap<u64, Pending>,
    /// 已按下未松开的共享编辑键（去重用）。
    ///
    /// 【为什么 Linux 上是死字段】那里键盘事件直达 WebView，宿主根本不会把 Ctrl+C
    /// 交给 `IPlugView::keyDown`，于是 `forward_edit_key` 永远不会被调用。
    #[cfg_attr(all(unix, not(target_os = "macos")), allow(dead_code))]
    forwarded_keys: HashSet<char>,
    host_replies: std::collections::HashMap<u64, HostReply>,
    undo_requests:
        std::collections::HashMap<u64, std::sync::Weak<crate::render::document::DocumentSession>>,
    undo_document: Option<std::sync::Weak<crate::render::document::DocumentSession>>,
    history_requests: HashSet<u64>,
    // 首位是连接绑定标识（route token + 重绑代数，见 `EditorLink::route_identity`），
    // 不是 `Arc::as_ptr`：地址回收复用后旧指针可能命中陈旧缓存（撤销历史来自
    // 上一份文档）。
    history_cache: Option<((String, u64, i32, i32), serde_json::Value)>,
    last_history: Option<serde_json::Value>,
    /// 宿主专属快捷键的让路状态机（见 `editor::host_key_relay`）。
    relay: host_key_relay::Arbiter,
    /// 本平台的"把键交回宿主"原语。自报 `Fidelity`，状态机据此决定要不要探针/提示。
    escape: Box<dyn host_key_relay::HostKeyEscape>,
    /// 前端声明的"插件自己占用"的按键集合（`host_key_owned_set` 的产物）。
    ///
    /// 【为什么是"占用"而不是"可让"】可让的是**未绑定**的那些键 —— 那是个补集，
    /// 没法枚举；而"插件占用了哪些键"恰好是有限的、前端本来就算得出来的那份。
    /// 原生的闸门因此是"拒绝投递一个在已占用集合里的键"。
    owned: host_key_relay::OwnedStrokes,
    /// 让路的累计读数（诊断包用）。
    ///
    /// 【为什么计数在客户端而不是状态机里】状态机是纯逻辑、按会话重置；而"投递过几次、
    /// 被拒过几次"是**这个视图**的事实。删掉用户提示之后，这组数字是唯一还能
    /// 回答"让路到底有没有在工作"的东西。
    relay_stats: RelayStats,
    /// 待发给前端的**非回执**事件（让路没成的回报）。
    ///
    /// 【为什么与 `replies` 分开】回执按 id 对应一次 `invoke`；这里的事件没有 id，
    /// 是"后台发生了一件事"。共用一条通道会逼前端去猜"这条到底对应哪个 promise"。
    view_events: std::collections::VecDeque<serde_json::Value>,
    /// 上一次推给页面的传输读数（去重与心跳，见 `push_transport`）。
    last_transport: Option<crate::render::transport::TransportView>,
    /// 上一次推送的时刻：读数没变也按 `TRANSPORT_HEARTBEAT` 补一拍，
    /// 让"通道还活着"本身成为可观测的事实。
    last_transport_at: std::time::Instant,
    /// 上一次推送时"在播且位置在动"的时刻；位置停住超过 `TRANSPORT_FROZEN` 就留证据。
    last_transport_move_at: std::time::Instant,
    /// 上一次推送的位置（判断"动没动"用）。
    last_transport_position: f64,
    /// "宿主说在播、位置不动"这一段从什么时候开始（`None` = 现在没卡住）。
    ///
    /// 【为什么要记起点】只报"卡了 2408 ms"回答不了"这是第一次还是第 N 次"。有了
    /// 起点与恢复行（`reason=recovered after_ms=…`），这一对行才构成一段**有始有终**
    /// 的事实，而不是一堆散落的告警。
    transport_pinned_since: Option<std::time::Instant>,
    /// 就绪之后累计投递给页面的字节数。
    ///
    /// 【为什么这条读数必须存在】一条消息的体积是渲染进程内存的直接输入，而它此前
    /// **完全不可见**：出站只有一个 `bool`（投没投出去），投了多大没人知道。用户报的
    /// Out of Memory 之所以只能靠猜，一半原因就在这里。
    outbound_bytes: u64,
    /// 出站字节按 `OutboundKind` 分槽：reply / state / bulk。
    ///
    /// 【为什么要有】`outbound bytes=33 MB` 只说"大"，不说"哪一类大" —— 于是它只能
    /// 被猜成"参数窗口重发"，不能证明。`Reply` 是 get_param_frames 那种整窗回包，
    /// `State` 是合并后的提示事件，`Bulk` 是其余通知；三者数量级差两个数量级。
    outbound_by_kind: [u64; 3],
    /// 上一次汇报时的累计值（用来"只在变化时打一行"）。
    outbound_reported: u64,
    /// 上一次汇报时各类别的累计值（同上，按槽）。
    outbound_reported_by_kind: [u64; 3],
    /// 上一次汇报的时刻（汇报窗口见 [`OUTBOUND_REPORT_EVERY`]）。
    outbound_at: std::time::Instant,
}

/// 让路的累计读数（见 `EditorClient::relay_stats`）。
#[derive(Clone, Debug, Default)]
struct RelayStats {
    /// 成功投递给宿主的次数。
    posted: u64,
    /// 被原语拒绝的次数，按原因分。
    refused: [u64; 6],
    /// 成功投递时，**投给了哪一级窗口**（focus / previous-focus / root-owner）。
    ///
    /// 【为什么必须记这个】「按了没反应」有两种成因：投给了一个不处理按键的窗口，
    /// 或者宿主根本没收到。两者在日志里同形，而修的地方相隔很远 —— 有了这一维，
    /// 一份现场日志就能把方向定下来。
    by_target: [u64; 3],
    /// 最近一次拒绝的结构化原因（诊断包用）。
    last_reason: Option<String>,
}

impl RelayStats {
    /// 拒绝原因 → 计数槽位。**表外归 0 槽（other）**：宁可让"其它"变多，也不静默
    /// 丢一次拒绝 —— 更不能把它伪装成某个已知原因（那会把"新变体"误读成
    /// "键不支持"，误导排障）。
    fn slot(reason: &str) -> usize {
        match reason {
            "unsupported-key" => 1,
            "no-host-window" => 2,
            "not-foreground" => 3,
            "post-failed" => 4,
            "owned-key" => 5,
            _ => 0,
        }
    }

    fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "posted": self.posted,
            "byTarget": {
                "focus": self.by_target[0],
                "parent": self.by_target[1],
                "rootOwner": self.by_target[2],
            },
            "refused": {
                "other": self.refused[0],
                "unsupported-key": self.refused[1],
                "no-host-window": self.refused[2],
                "not-foreground": self.refused[3],
                "post-failed": self.refused[4],
                "owned-key": self.refused[5],
            },
            "lastReason": self.last_reason,
        })
    }
}

/// 出站消息的字节上限（单条）。
///
/// 【为什么与入站的 1 MiB 不同】入站是"页面能发多大"，出站是"我们可能发多大" ——
/// 时间线快照是整条工程的 JSON，比任何请求都大。超过它就只能如实回一个错误，
/// 而不是让宿主 UI 线程去序列化一个几十兆的对象。
const RESPONSE_BUDGET: usize = 8 * 1024 * 1024;

/// 就绪前最多攒多少条出站消息。
///
/// 【为什么是 256】正常启动会在就绪前攒下十几条（bootstrap、历史、时间线、若干能力
/// 探活）；256 是它的十几倍，超过就说明页面根本没起来 —— 那时保留最旧的反而更糟，
/// 因为用户最需要看的是**最近**的状态。
const QUEUE_BUDGET: usize = 256;

/// 连续投递失败多少次就认定视图已死。
///
/// 【为什么必须有这条】WebKit 的 web process 崩溃之后，所有 `evaluateJavaScript` 都会
/// 失败，而界面此时已经是一张死图；继续投递只会让 `pending` 涨到预算上限、把后续
/// 命令全部拒掉 —— 那是"看起来能用、其实全废"的形态。
const POST_FAILURE_LIMIT: u32 = 8;

/// 单条消息超过这个体积就单独落一行。
///
/// 【为什么是 1 MiB】正常的时间线刷新在几十到几百 KiB；跨过 1 MiB 说明这一条已经
/// 是"大对象"级别 —— 它单独就能让渲染进程多占一份同量级的堆（JSON 解析的中间态
/// 通常是载荷的两三倍）。这条日志是"载荷是不是元凶"的第一个判据。
const BIG_MESSAGE_BYTES: usize = 1024 * 1024;

/// 出站体积汇报的窗口。
///
/// 【为什么不是每条都打】时间线刷新是高频的，逐条打会把诊断文件刷满。累计体积是
/// 单调量，每 60 s 落一个增量就足够画出"每秒多少 KiB"的斜率。
const OUTBOUND_REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// 等宿主完成「编辑器 ↔ 处理器」握手的最长时间。
///
/// 【为什么是 1500 ms】正常宿主在 `attached` 之后几十毫秒内就走完
/// `connect` → `notify` 往返（REAPER 实测）。超过一秒半还没绑定，就不是「慢」，
/// 而是「这条宿主路径不存在」—— 那时才该启用 [`crate::editor::routing::bind_sole_owner`]
/// 的兜底，而不是继续让用户对着空时间轴等。
const ROUTE_GRACE: std::time::Duration = std::time::Duration::from_millis(1500);

/// 在途预算判据（纯函数：`EditorClient` 要 COM 才建得起来，判据本身必须可测）。
fn budget_exhausted(in_flight: usize, id_present: bool, slow: bool) -> bool {
    !slow && (in_flight >= PENDING_BUDGET || id_present)
}

/// 一个在途请求的存活预算。
struct Pending {
    since: std::time::Instant,
    /// 是否跑在慢车道上（见 [`crate::editor::slow_lane`]）。
    slow: bool,
}

impl Pending {
    fn ttl(&self) -> std::time::Duration {
        if self.slow {
            SLOW_PENDING_TTL
        } else {
            PENDING_TTL
        }
    }
}

impl EditorClient {
    /// 记录一个在途请求。
    fn mark_pending(&mut self, id: u64, slow: bool) {
        self.pending.insert(
            id,
            Pending {
                since: std::time::Instant::now(),
                slow,
            },
        );
    }

    /// 在途请求是否已满（或该 id 已在途）。
    ///
    /// 先剔除超时条目，再判预算 —— 否则一个永不回复的请求会永久占用一个名额。
    ///
    /// 【为什么慢车道不占名额】那 32 个名额护的是"宿主写入的回执没回来"：每条都持有
    /// 一份宿主 Undo 块。慢任务不持有任何宿主写入，而它跑着的时候编辑器还在轮询 ——
    /// 让轮询把它挤出预算，正是要修的那个故障。
    fn pending_full(&mut self, id: u64, slow: bool) -> bool {
        self.expire_pending();
        budget_exhausted(self.pending.len(), self.pending.contains_key(&id), slow)
    }

    /// 剔除超过 [`PENDING_TTL`] 仍无回复的请求，并同步释放它占用的关联状态。
    ///
    /// 只删 `pending` 条目还不够：`host_replies` / `undo_requests` / `history_requests`
    /// 都以同一 id 为键，留着会泄漏内存，也会让宿主 Undo 块一直开着（`finish_request`
    /// 收不到）。所以这里把它们一并清掉。
    fn expire_pending(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        let expired: Vec<(u64, bool)> = self
            .pending
            .iter()
            .filter(|(_, entry)| now.duration_since(entry.since) >= entry.ttl())
            .map(|(id, entry)| (*id, entry.slow))
            .collect();
        if expired.is_empty() {
            return;
        }
        let view_id = self.view_id.clone();
        for (id, slow) in &expired {
            self.pending.remove(id);
            let reply = self.host_replies.remove(id);
            let document = reply
                .as_ref()
                .and_then(|reply| reply.document.upgrade())
                .or_else(|| self.undo_document.as_ref().and_then(|weak| weak.upgrade()));
            let undo = self
                .undo_requests
                .remove(id)
                .and_then(|weak| weak.upgrade());
            let history = self.history_requests.remove(id);
            if let Some(document) = undo {
                document.host_undo.finish_request(&view_id, *id);
            }
            if history {
                if let Some(document) = &document {
                    document.host_undo.finish_history(&view_id, *id);
                }
            }
            if *slow {
                // 慢车道的条目只在"真的卡死"时才该被清掉：前端 15 分钟就放弃了，
                // 这条绊线只为不让一个卡住的条目永久占着 map。措辞必须与"丢了回执"
                // 分开，否则排查时会把"还在跑"读成"回执没到"。
                log::warn!(
                    "[ara] slow request {id} still running after {:?} — the long task is stuck",
                    SLOW_PENDING_TTL
                );
            } else {
                log::warn!("[ara] editor request {id} expired without a reply");
            }
        }
    }
}
#[derive(Clone, Copy)]
enum HistoryJump {
    Undo,
    Redo,
    Position(i32),
}
#[derive(Clone)]
struct MediaAction {
    command: String,
    input: serde_json::Value,
}
/// 宿主写完后只重试读取ARA回流，不重复setter；保存最初的document/route租约。
struct HostReply {
    editor: Arc<crate::editor::session::EditorSession>,
    document: std::sync::Weak<crate::render::document::DocumentSession>,
    lease: u64,
    until: std::time::Instant,
    /// 已重投次数与下一次允许重投的时刻。
    ///
    /// 【为什么需要退避】回复泵由 20 ms `WM_TIMER` 驱动，此前只要判据仍成立就**每一 tick
    /// 重投一次**（50 Hz，直到 30 s 的 `until`）。宿主追上几何通常只需一两帧，这种
    /// 线性热重投让"等待收敛"变成 1500 次无意义的 `get_timeline_state`，与渲染线程争
    /// 同一把文档事务。改为指数退避（20→40→80…≤500 ms）并设总次数上限，超限即走明确的
    /// 终态错误，而不是继续空转。
    attempts: u32,
    next_attempt: std::time::Instant,
    jump: Option<HistoryJump>,
    imported: Option<String>,
    geometry: Option<crate::host::host_edit::HostEditReceipt>,
    split: Option<crate::host::host_split::SplitReceipt>,
    media: Option<crate::host::clipboard::MediaReceipt>,
    action: Option<MediaAction>,
    /// 这条命令**自己**的回包值；`None` = 用时间线载荷当值（绝大多数命令）。
    ///
    /// 【为什么需要】`edit_midi_take` 的"内容已在别处改过"是一个**用户可恢复**状态，
    /// 它必须回 `{ok:false, error, snapshot}` 而不是 `Err` —— `Err` 会被前端压成一句
    /// `BackendInvokeError: Backend invoke failed: plugin:edit_midi_take`，用户既看不到
    /// 发生了什么、也不知道下一步该做什么。而这条命令的常规回包是时间线载荷（形状由
    /// actor 决定），所以需要一个显式的覆盖值。
    value: Option<serde_json::Value>,
}

/// 导入回执的**三态**（见 `ImportState` 的说明与计划 §4）。
///
/// 【为什么是三种而不是两种】旧判据只有"区域已绑定 / 还没绑定"，把"宿主 item 已经
/// 建出来、只是 ARA 区域还没建"这一**正常中间态**归进了失败。而 REAPER 建区域的时机
/// 是 `beginEditing` 边界 —— 导入命令永远跑在那个边界之外，所以这一态不是"还没好"，
/// 是"已经好了，只是插件看不到"。
enum ImportState {
    /// 本次回执与导入无关。
    Idle,
    /// ARA 区域已绑定：最完整的一态，直接给 clip id。
    Bound(String),
    /// 宿主 item 已在 GUI 清单里、ARA 区域还没建。**正常状态**，不是错误。
    Inventory(String),
    /// 宿主侧还看不到这个 item：只有这一态值得重投。
    Absent,
}

impl EditorClient {
    /// 建一个视图的判定状态，并把它交给调用方的 `Rc`。
    ///
    /// 【为什么在这里建 sink 与通道】`view_id` 是"回执属于谁"的唯一凭据，它必须在
    /// 通道建立的那一刻就定下来；让平台各建一次，就是三份 `format!("view-{}-{token}")`。
    pub(crate) fn open(link: Arc<crate::editor::routing::EditorLink>) -> Rc<RefCell<Self>> {
        if let Ok(owner) = link.owner() {
            owner.startup_stage(crate::startup::Stage::ViewRequested);
        }
        static NEXT_VIEW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let token = NEXT_VIEW.fetch_add(1, Ordering::Relaxed);
        let view_id = format!("view-{}-{token}", std::process::id());
        // 登记到心跳表：宿主侧周期工作要能找到这条链路（见 `host_heartbeat`）。
        link.register_heartbeat();
        // 【视图事实】只有真的建了 `IPlugView` 的实例才做文档级心跳工作。这条写入
        // 必须发生在链路登记之后：领导者选举在同一拍就可能读到它。
        if let Ok(owner) = link.owner() {
            owner.set_view_attached(true);
        }
        let (reply, replies) = mpsc::channel();
        let (event_sender, events) = mpsc::sync_channel(128);
        let sink = crate::editor::session::UiSink {
            view_id: view_id.clone(),
            reply,
            events: event_sender,
            closed: Arc::new(AtomicBool::new(false)),
        };
        // 原语先建：状态机要知道本平台能做什么（`Fidelity`）才能决定要不要探针。
        let escape = host_key_relay::escape_for_platform();
        let relay = host_key_relay::Arbiter::new(escape.fidelity());
        Rc::new(RefCell::new(Self {
            view_id,
            link,
            sink,
            replies,
            events,
            closed: false,
            window: 0,
            previous_focus: 0,
            port: None,
            ready: false,
            opened_at: std::time::Instant::now(),
            route_fallback_tried: false,
            queue: std::collections::VecDeque::new(),
            post_failures: 0,
            dead: false,
            reported_not_ready: false,
            pending: std::collections::HashMap::new(),
            forwarded_keys: HashSet::new(),
            host_replies: std::collections::HashMap::new(),
            undo_requests: std::collections::HashMap::new(),
            undo_document: None,
            history_requests: HashSet::new(),
            history_cache: None,
            last_history: None,
            relay,
            escape,
            owned: host_key_relay::OwnedStrokes::default(),
            relay_stats: RelayStats::default(),
            view_events: std::collections::VecDeque::new(),
            last_transport: None,
            last_transport_at: std::time::Instant::now(),
            last_transport_move_at: std::time::Instant::now(),
            last_transport_position: f64::NAN,
            transport_pinned_since: None,
            outbound_bytes: 0,
            outbound_by_kind: [0; 3],
            outbound_reported: 0,
            outbound_reported_by_kind: [0; 3],
            outbound_at: std::time::Instant::now(),
        }))
    }

    /// 接上平台端口。窗口建好、控制器就绪之后由平台调用。
    pub(crate) fn set_port(&mut self, port: Rc<dyn EditorPort>) {
        self.port = Some(port);
    }

    /// 平台句柄（文件对话框与让路原语要用）。
    pub(crate) fn set_window(&mut self, window: NativeWindow) {
        self.window = window;
    }

    /// 记下"焦点正要交给谁"（窗口过程在 `WM_KILLFOCUS` 里调用）。
    #[cfg(windows)]
    pub(crate) fn note_previous_focus(&mut self, window: usize) {
        self.previous_focus = window;
    }

    /// 视图**重新获得焦点**（窗口过程在 `WM_SETFOCUS` 里调用）。
    ///
    /// 【为什么这条必须存在】让路状态机里"宿主自己处理这个键"是按 key 记账的，而它的
    /// 判据（探针窗口内 `playing` 有没有翻转）会被与本次让路无关的事情污染。用户从
    /// 别的窗口回到插件的这一刻，是"我接下来想让插件处理这些键"最明确的一刻 ——
    /// 从这里重新记账，一次误判就不会变成整场会话。
    ///
    /// 【为什么只清这一层】让路开关（`Gate`）是**会话级**结论（"这个宿主有没有让路
    /// 原语"），它不因用户点了一下别处而失效。
    #[cfg(windows)]
    pub(crate) fn note_focus_regained(&mut self) {
        self.relay.note_focus_regained();
    }

    pub(crate) fn is_dead(&self) -> bool {
        self.dead
    }

    /// 平台报告"渲染进程 / GPU 进程 / 浏览器进程没了"。
    ///
    /// 【为什么这比"投递连续失败"更早、更准】投递失败要等若干个 tick 才攒够结论，
    /// 而且分不清"页面忙"与"页面死"。这条信号是 WebView2 自己给的结论，还带 kind /
    /// reason / exit code —— 三者合起来才能回答"是不是 OOM"。
    #[cfg(windows)]
    pub(crate) fn on_process_failed(&mut self, kind: &str, reason: &str, exit_code: i32) {
        if self.closed {
            return;
        }
        crate::gui_log_line(&format!(
            "renderer failed kind={kind} reason={reason} exit=0x{exit_code:08X} \
             (outbound since ready: {} bytes)",
            self.outbound_bytes
        ));
        self.dead = true;
    }

    /// 页面自报的堆读数（每 15 s 一次，见前端 `reportPageHeap`）。
    ///
    /// 【为什么由页面报而不是原生取】Chromium 的 JS 堆只有页面自己看得见；
    /// `performance.memory` 是唯一不需要 DevTools 协议的来源。有了这条曲线，
    /// "内存单调上升"与"稳态抖动"才能被区分开 —— 而这是判断"是不是泄漏"的唯一依据。
    pub(crate) fn on_page_heap(&mut self, used: u64, total: u64, nodes: u64, resources: u64) {
        if self.closed {
            return;
        }
        crate::gui_log_line(&format!(
            "heap used={used} total={total} nodes={nodes} resources={resources}"
        ));
    }

    /// 页面（重新）开始加载：把就绪门与投递计数复位，等下一次 `on_page_ready`。
    ///
    /// 【为什么必须清队列与 pending】旧页面的那些请求永远不会再有回执。留着它们，
    /// 新页面要等它们超时（30 s）才能用上命令预算；而队列里的旧消息会在新页面就绪时
    /// 一次性投出去，把"上一代界面"的状态灌进"这一代界面"。
    #[cfg(windows)]
    pub(crate) fn reset_page(&mut self) {
        self.ready = false;
        self.queue.clear();
        self.post_failures = 0;
        self.dead = false;
        self.reported_not_ready = false;
        self.pending.clear();
        self.outbound_bytes = 0;
        self.outbound_by_kind = [0; 3];
        self.outbound_reported = 0;
        self.outbound_reported_by_kind = [0; 3];
        self.outbound_at = std::time::Instant::now();
        self.opened_at = std::time::Instant::now();
        // 端口由平台在重建时重新挂上；先摘掉，免得关闭过程中的迟到回调往旧端口写。
        self.port = None;
    }

    /// 平台报告"页面已经没了"（WebKit 的 `web_process_terminated` / `load_failed`）。
    ///
    /// 【为什么平台可以直接判死】WebKit 的两个平台**没有**同步投递返回值，靠"连续
    /// 失败计数"永远等不到结论；而它们各自有一条明确的信号。让平台把结论交进来，
    /// 比让 Policy 去猜更准，也比三份判据各写一遍更省。
    // 【为什么 Windows 上允许未使用】Windows 的 WebView2 有同步投递返回值，靠
    // "连续失败计数"就能得出结论；这条入口是给两个 WebKit 平台的信号用的。
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) fn mark_dead(&mut self, reason: &str) {
        if self.dead {
            return;
        }
        self.dead = true;
        crate::gui_log_line(&format!("the embedded page is gone: {reason}"));
    }

    /// 页面就绪：把就绪前攒下的消息一次刷出。
    ///
    /// 【为什么两处都会调它】平台在"导航完成"时调一次（那时页面脚本已经装好监听），
    /// 页面自己在脚本末尾再发一条 `plugin_ready` 调一次。两者都幂等 —— 谁先到都算数，
    /// 后到的那个只多打一行日志。宁可多一条日志，也不要赌某个平台的时序。
    pub(crate) fn on_page_ready(&mut self) {
        if self.ready || self.closed {
            return;
        }
        self.ready = true;
        if let Some(port) = self.port.as_ref() {
            port.set_title("HiFiShifter ARA");
        }
        if let Ok(owner) = self.link.owner() {
            owner.startup_stage(crate::startup::Stage::Bridge);
        }
        let queued = self.queue.len();
        crate::gui_log_line(&format!(
            "page ready after {}ms ({queued} queued)",
            self.opened_at.elapsed().as_millis()
        ));
        while let Some((text, kind)) = self.queue.pop_front() {
            if !self.deliver_text(&text, kind) {
                // 一条投不出去，后面的也排在同一条通道上；留着队列只会在下次
                // `on_page_ready` 里重复失败。
                self.queue.clear();
                break;
            }
        }
    }

    /// 把一条 JSON 交给页面。返回是否**已经**投递（入队也算 `true`：它没有丢）。
    ///
    /// 【为什么入队返回 true】调用方用返回值判断"要不要停止这一批" —— 队列是正常的
    /// 启动状态，不该被当成失败而截断后续消息。
    pub(crate) fn post(&mut self, value: serde_json::Value) -> bool {
        if self.closed {
            return false;
        }
        let text = value.to_string();
        let kind = super::outbound::classify(&value);
        if !self.ready {
            if self.queue.len() >= QUEUE_BUDGET {
                self.queue.pop_front();
                let waited = self.opened_at.elapsed().as_millis();
                crate::gui_log_line(&format!(
                    "dropping the oldest queued message: the page has not become ready after {waited}ms"
                ));
                // 队列满了 = 页面根本没起来。这时候**必须**让用户看见一句话，
                // 否则界面是一块空面板，而日志在宿主的日志目录里没人会去翻。
                if !self.reported_not_ready {
                    self.reported_not_ready = true;
                    if let Some(port) = &self.port {
                        port.show_error("the editor page did not load; see the plug-in log");
                    }
                }
            }
            self.queue.push_back((text, kind));
            return true;
        }
        self.deliver_text(&text, kind)
    }

    /// 就绪之后的实际投递，顺带维护"连续失败"计数。
    fn deliver_text(&mut self, text: &str, kind: super::outbound::OutboundKind) -> bool {
        let Some(port) = self.port.clone() else {
            // 端口还没接上：与"未就绪"同义，但不要再攒进队列（队列已经刷过了）。
            return false;
        };
        if port.post_message(text) {
            self.post_failures = 0;
            self.outbound_bytes = self.outbound_bytes.saturating_add(text.len() as u64);
            self.outbound_by_kind[kind.slot()] =
                self.outbound_by_kind[kind.slot()].saturating_add(text.len() as u64);
            // 【为什么大消息要单独一行】它是唯一能在"渲染进程被一条消息打死"这类
            // 事故里指出**是哪一条**的读数。
            if text.len() >= BIG_MESSAGE_BYTES {
                // 【为什么必须带种类与视图】没有这一位，"1.9 MB 是哪条消息"只能靠读源码
                // 回答 —— 而它正是"渲染进程被一条消息打死"这类事故里唯一能定位的读数。
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "gui_big_outbound",
                    format_args!(
                        "[gui] outbound big message bytes={} kind={} view={}",
                        text.len(),
                        kind.as_str(),
                        self.view_id
                    ),
                );
            }
            return true;
        }
        self.post_failures = self.post_failures.saturating_add(1);
        if self.post_failures >= POST_FAILURE_LIMIT && !self.dead {
            self.dead = true;
            crate::gui_log_line(&format!(
                "{} consecutive deliveries failed — the embedded page is gone",
                self.post_failures
            ));
        }
        false
    }

    /// 宿主投递的共享编辑键（Ctrl+C/X/V/Z/Y）。
    ///
    /// 【为什么去重在这里】按住不放的自动重复会被宿主反复投递；页面侧的
    /// `keydown` 处理按 `repeat` 字段区分。判据是"这个键是否已经按下未松开"，
    /// 属于 Policy —— 平台只管把键送进来。
    #[cfg_attr(all(unix, not(target_os = "macos")), allow(dead_code))]
    pub(crate) fn forward_edit_key(&mut self, key: char, mods: i16, down: bool) -> bool {
        if self.closed {
            return false;
        }
        let repeat = if down {
            !self.forwarded_keys.insert(key)
        } else {
            if !self.forwarded_keys.contains(&key) {
                return false;
            }
            self.forwarded_keys.remove(&key);
            false
        };
        let value = serde_json::json!({"version":1,"viewId":self.view_id,"event":"plugin_keyboard",
            "payload":{"type":if down {"keydown"} else {"keyup"},"key":key.to_string(),
                "ctrlKey":true,"shiftKey":mods&1!=0,"altKey":mods&2!=0,"metaKey":mods&8!=0,"repeat":repeat}});
        self.post(value)
    }

    /// 关闭视图：撤销所有"本视图还开着宿主 Undo 块"的记账，并停止出站投递。
    ///
    /// 【为什么先记账后关端口】`release_view` 之后宿主才不会等一个永远不会来的收尾；
    /// 端口随后由平台自己销毁（它才是原生视图的所有者）。
    pub(crate) fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        self.sink.closed.store(true, Ordering::Release);
        let documents = self
            .undo_document
            .iter()
            .cloned()
            .chain(self.undo_requests.values().cloned())
            .chain(
                self.host_replies
                    .values()
                    .map(|reply| reply.document.clone()),
            )
            .collect::<Vec<_>>();
        let view_id = self.view_id.clone();
        for document in documents.into_iter().filter_map(|doc| doc.upgrade()) {
            document.host_undo.release_view(&view_id);
        }
        // 【视图已销毁】领导者选举必须立刻看到这条事实，否则一条已经关掉的视图会
        // 继续占着"有视图"的优先级，直到下一次 `host_heartbeat` 才发现它不能工作。
        if let Ok(owner) = self.link.owner() {
            owner.set_view_attached(false);
        }
        self.port = None;
    }
}

/// 宿主侧的 20 ms 补做：私有状态通知与宿主 Undo 收尾。
///
/// 【为什么单独成函数】它必须发生在**宿主 UI 线程**上。情形 1/2 由视图定时器调用；
/// 情形 3（GTK 跑在私有线程上）里定时器在另一条线程，够不着宿主 —— 那时改由宿主
/// 下一次 `IPlugView` 回调补做（见 `view.rs` 的 `host_tick` 调用点），合并粒度变粗。
pub(crate) fn host_tick(link: &Arc<crate::editor::routing::EditorLink>) {
    link.flush_dirty();
    if let Ok(owner) = link.owner() {
        if let Ok(document) = owner.editor_document() {
            document.host_undo.tick();
        }
    }
}

/// 20 ms 定时器：先把宿主侧的事做完，再泵回执。
///
/// 【顺序不能换】私有状态通知必须先于可能收尾的 Undo 块；反过来会在宿主已记录状态后
/// 才标脏。原实现把这两步放在 `deliver` 的头部，这里只是把它们提到 `pump` 之外 ——
/// 因为情形 3 里 `pump` 跑在另一条线程上。
/// 宿主主线程上的周期工作：宿主时钟、宿主 Undo 收口、`setDirty` 冲刷。
///
/// 【为什么单独成一个函数】Linux 上编辑器是独立进程（情形 B），GTK 定时器跑在插件
/// 自己的线程上，**碰不得宿主 API**。此前这套工作挂在 `client::tick` 上、而 `tick`
/// 只在情形 A 被调用 —— 于是情形 B 里它一个环节都不跑：时钟不采样（光标停在原地、
/// 偏移越拉越大）、Undo 块不收口、`setDirty` 永不冲刷（宿主因此不知道工程脏了）。
///
/// 现在它只有一个调用方：`host/reaper/host_timer` 的宿主节拍（外加情形 A 的定时器）。
/// 两个驱动、一份实现 —— 两种形态下行为逐字相同。
pub(crate) fn host_heartbeat() {
    use crate::host::work_budget::{round_robin, WorkBudget};
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    static LEADER_CURSOR: AtomicUsize = AtomicUsize::new(0);
    static FOLLOWER_CURSOR: AtomicUsize = AtomicUsize::new(0);
    static LINK_CURSOR: AtomicUsize = AtomicUsize::new(0);
    static LINKS_FIRST: AtomicBool = AtomicBool::new(false);
    let mut budget = WorkBudget::new(std::time::Duration::from_millis(2), 32);
    // 【每文档一个领导者】53 个实例的 round-robin 会让每个实例约 510 ms 才被访问
    // 一次，而"视图定时器恢复"的阈值是 500 ms ⇒ 每一次访问都判前台恢复 ⇒ 文档级
    // 采样时刻被反复清空、清单被反复整轮枚举。分组之后，transport / 清单 / 模型收口
    // 每条文档只有一条车道，实例数不再乘进节拍里。
    let (leaders, followers) = crate::editor::routing::live_document_leaders();
    let links = crate::editor::routing::live_links();
    // 交替两条关键车道，避免一条忙车道把另一条饿死（Undo 收口挂在链路车道上）。
    if LINKS_FIRST.fetch_xor(true, Ordering::Relaxed) {
        round_robin(&links, &LINK_CURSOR, &mut budget, host_tick);
        round_robin(&leaders, &LEADER_CURSOR, &mut budget, |owner| {
            owner.refresh_host_transport_tick()
        });
    } else {
        round_robin(&leaders, &LEADER_CURSOR, &mut budget, |owner| {
            owner.refresh_host_transport_tick()
        });
        round_robin(&links, &LINK_CURSOR, &mut budget, host_tick);
    }
    // 【非领导者只做自己的旁通采样】它们不碰 transport、不碰清单、不碰几何 ——
    // 那些是文档级事实，由领导者一次做完。这里剩下的唯一职责是"宿主把我旁通了吗"，
    // 因为旁通是**实例级**的（REAPER 的每个 region 各有自己的 FX 状态）。
    round_robin(&followers, &FOLLOWER_CURSOR, &mut budget, |owner| {
        owner.refresh_playback_facts_tick()
    });
}

/// 往页面的**非回执**事件流里塞一条（没有 id，不属于任何一次 `invoke`）。
///
/// 【为什么复用 `view_events`】它与让路通知同一条出口、同一份投递纪律（每次 tick
/// 最多 16 条、投递失败即停）。给路由单独开一条通道只会多一份「什么时候发」的实现。
fn push_view_event(state: &Rc<RefCell<EditorClient>>, event: &str, payload: serde_json::Value) {
    let view_id = state.borrow().view_id.clone();
    state.borrow_mut().view_events.push_back(serde_json::json!({
        "version": 1,
        "viewId": view_id,
        "event": event,
        "payload": payload,
    }));
}

/// 读数没变也要补一拍的间隔。
///
/// 【为什么需要心跳】一条**从不出现**的事件与"通道断了"在日志里同形。200 ms 足够让
/// 诊断看到"通道在跑"，又不会把 UI 线程变成 50 Hz 的 JSON 工厂。
const TRANSPORT_HEARTBEAT: std::time::Duration = std::time::Duration::from_millis(200);

/// 宿主说在播、位置却这么久没动 —— 值得留一行证据。
///
/// 【为什么是 500 ms】宿主采样 30 Hz、推送 50 Hz；半秒不动已经远超调度抖动，
/// 而短于它会把一次正常的重排/落盘误报成故障。
const TRANSPORT_FROZEN: std::time::Duration = std::time::Duration::from_millis(500);

/// 把宿主传输**推**给页面（事件，不是回执）。
///
/// 【为什么是推送而不是让前端轮询】轮询是"请求-响应"：一次慢回执、一次在途去重、
/// 一次乱序丢弃，任何一环都会变成用户看得见的一次停顿。而这份读数是**原子读**，
/// 生产它的成本几乎为零 —— 让它跟着视图定时器走，往返时延就从链路上消失了。
fn push_transport(state: &Rc<RefCell<EditorClient>>) {
    let link = state.borrow().link.clone();
    let Ok(owner) = link.owner() else { return };
    let Some(clock) = owner.host_clock() else {
        return;
    };
    let view = clock.read_view();
    let due = {
        let state = state.borrow();
        let changed = state.last_transport.is_none_or(|last| {
            (last.position_sec - view.position_sec).abs() > 1e-3
                || last.playing != view.playing
                || last.provenance != view.provenance
                || last.seek_pending != view.seek_pending
        });
        changed || state.last_transport_at.elapsed() >= TRANSPORT_HEARTBEAT
    };
    if !due {
        return;
    }
    let frozen_for = {
        let mut state = state.borrow_mut();
        let now = std::time::Instant::now();
        if !state.last_transport_position.is_finite()
            || (state.last_transport_position - view.position_sec).abs() > 1e-4
        {
            state.last_transport_move_at = now;
        }
        state.last_transport_position = view.position_sec;
        let frozen = if view.playing && !view.seek_pending {
            now.duration_since(state.last_transport_move_at)
        } else {
            std::time::Duration::ZERO
        };
        state.last_transport = Some(view);
        state.last_transport_at = now;
        frozen
    };
    // 【这是"宿主未推进"，不是一句 trace】"光标卡住"的三种成因（来源停摆 / 来源一直在
    // 给同一个值 / 前端没消费）在日志里同形。这一行把**来源、年龄、定位窗口**一起写
    // 出来，一次现场就能定死是哪一种；恢复时再补一行带 `after_ms` 的收尾，于是
    // "卡了多久、恢复没有"成为一对有始有终的事实。限流由 `emit_limited_key` 负责。
    if frozen_for >= TRANSPORT_FROZEN {
        let first = state.borrow_mut().transport_pinned_since.is_none();
        if first {
            state.borrow_mut().transport_pinned_since =
                Some(std::time::Instant::now() - frozen_for);
            // 【为什么是 INFO，且每个卡住段只一行】宿主报 is_playing=true 而位置不动，
            // 是**读数**而不是错误：播放引擎可能正在等自己的磁盘/渲染线程。真正的错误
            // 由恢复行的 after_ms 与前端的外推状态共同说明。Info 不能套限流器
            // （见 check-log-levels.py 的规则），因此用"进入卡住段"这一个状态边沿来
            // 决定是否输出 —— 一段卡住只一行，恢复时再一行。
            log::info!(
                "[transport] pinned: the host reports playing but the position has not moved for {} ms ({}); the editor keeps extrapolating at 1x",
                frozen_for.as_millis(),
                view.to_json(clock.duration(), true)
            );
        }
    } else if let Some(since) = state.borrow_mut().transport_pinned_since.take() {
        // 【为什么这里**不用**限流】这一行每次"卡住 → 恢复"只出现一次（起点被 `take`
        // 掉了）。限流键会把"恢复了又卡住"的第二次恢复吞掉 —— 而那正是最需要看的
        // 那一次。限流的规则也只允许 Warn/Error/Debug，Info 是会话叙事。
        log::info!(
            "[transport] pinned: reason=recovered after_ms={} (the position is advancing again)",
            since.elapsed().as_millis()
        );
    }
    /*
     * 【载荷与 `get_playback_state` 同形】见 `TransportView::to_json`：缺 `ok` 的那一版
     * 让前端 reducer 把**每一条**推送都丢掉了。
     *
     * 【位置冻结 ⇒ 让前端停止外推】`is_playing=true` 但位置在 `TRANSPORT_FROZEN` 内
     * 没有前进，说明宿主自己卡住了（或正在等它自己的渲染）。旧实现只在日志里报
     * `transport pinned`，界面仍按 1x 外推 —— 用户看到"光标在走、声音不在"，然后
     * 恢复时一次跳变。复用前端已有的 `waiting_for_render` 语义（保持播放态、冻结
     * 光标、归零外推锚点）就是这件事的正确表达；`waiting_reason` 说明是谁在等。
     */
    let mut payload = view.to_json(clock.duration(), true);
    if frozen_for >= TRANSPORT_FROZEN {
        payload["waiting_for_render"] = serde_json::json!(true);
        payload["waiting_reason"] = serde_json::json!("host_position_frozen");
    }
    push_view_event(state, "transport", payload);
}

/// 宽限期到了还没绑定 ⇒ 试一次「进程内唯一活实例」兜底。
///
/// 【为什么必须有它】编辑器与处理器之间的身份只由宿主的 `IConnectionPoint` 握手建立
/// （`EditorLink::bind` 的唯一写入点）。宿主不完成这套握手时——普通 FX 形态在部分
/// 宿主上就是如此——界面能开，但每条命令都回
/// 「FX editor not connected to its processor yet」，时间轴连一条轨道都没有。
///
/// 【为什么只试一次】兜底的结论由「进程里有几个活实例」决定，那个数在视图存活期间
/// 只会朝一个方向变（变多）。每 20 ms 重试等于把同一件事算 50 次/秒，还会把最初
/// 那次真实原因覆盖掉。
fn try_route_fallback(
    state: &Rc<RefCell<EditorClient>>,
    link: &Arc<crate::editor::routing::EditorLink>,
) {
    if link.is_bound() {
        return;
    }
    let already_tried = {
        let state = state.borrow();
        if state.closed || state.route_fallback_tried {
            return;
        }
        if state.opened_at.elapsed() < ROUTE_GRACE {
            return;
        }
        state.route_fallback_tried
    };
    if already_tried {
        return;
    }
    state.borrow_mut().route_fallback_tried = true;
    match crate::editor::routing::bind_sole_owner(link) {
        Ok(()) => {
            // 【为什么是 Warn】这不是错误，但它是一条**必须能从日志里读出来**的宿主事实：
            // 该宿主没有完成 VST3 的编辑器握手，本实例是靠兜底才可用的。
            log::warn!("[gui] editor route bound without the host handshake (sole live instance)");
            // 让页面重新读一次 bootstrap：能力位与 hostKind 都是按「有没有 owner」算的。
            let payload = bootstrap_json(link, &state.borrow().view_id);
            push_view_event(state, "plugin_bootstrap_changed", payload);
        }
        Err(error) => {
            log::warn!("[gui] editor route still unbound after {ROUTE_GRACE:?}: {error}");
            link.note_route_failure(error.to_string());
            push_view_event(
                state,
                "editor_route_notice",
                serde_json::json!({
                    "state": link.route_state().as_str(),
                    "reason": error.to_string(),
                }),
            );
        }
    }
}

/// 只碰客户端自身状态的周期工作：**不调用任何宿主 API**，因此可以在任意线程跑。
///
/// 【为什么要和 `host_heartbeat` 分开】让路状态机与 bootstrap 补发读的是
/// `TransportClock` 与几个原子量，不需要宿主线程；把它们留在 GTK 定时器上，
/// 情形 B 也能照常工作。
pub(crate) fn ui_tick(state: &Rc<RefCell<EditorClient>>) {
    let link = state.borrow().link.clone();
    try_route_fallback(state, &link);
    if let Ok(owner) = link.owner() {
        owner.note_editor_tick();
        // 【为什么在这里问"导入等了多久"】这是全插件唯一与宿主节奏无关的观测点：
        // 宿主若一直不发 ARA 图，发布路径一次都不会跑，也就没人能告诉用户
        // "Item 建了、音频没来"。每一条只报一次（见 `take_stalled_imports`）。
        if let Some(session) = owner.existing_editor_session() {
            session.report_stalled_imports();
        }
        if owner.take_bootstrap_changed() {
            if let Some(session) = owner.existing_editor_session() {
                let view_id = state.borrow().view_id.clone();
                session.emit("plugin_bootstrap_changed", bootstrap_json(&link, &view_id));
            }
        }
        let reading = owner.transport_reading();
        let effects = state
            .borrow_mut()
            .relay
            .tick(std::time::Instant::now(), reading);
        apply_relay_effects(state, effects);
    }
}

pub(crate) fn tick(state: &Rc<RefCell<EditorClient>>) {
    // 视图节拍同样是宿主 UI 线程（见 host::thread_mark）。
    let _host_thread = crate::host::RoleGuard::enter(crate::host::HostThreadRole::ViewTimer);
    ui_tick(state);
    host_heartbeat();
    push_transport(state);
    report_outbound(state);
    if !state.borrow().closed {
        pump(state);
    }
}

/// 每 [`OUTBOUND_REPORT_EVERY`] 落一行"这一段时间往页面发了多少字节"。
///
/// 【为什么是**增量**而不是总量】总量只增不减，画不出斜率；而"每次宿主变更都重新
/// 发一整份时间线"这种问题只有斜率能暴露。
fn report_outbound(state: &Rc<RefCell<EditorClient>>) {
    let mut state = state.borrow_mut();
    if state.closed || state.outbound_bytes == state.outbound_reported {
        return;
    }
    let elapsed = state.outbound_at.elapsed();
    if elapsed < OUTBOUND_REPORT_EVERY {
        return;
    }
    let delta = state.outbound_bytes - state.outbound_reported;
    state.outbound_reported = state.outbound_bytes;
    let mut kind_deltas = [0_u64; 3];
    for slot in 0..3 {
        kind_deltas[slot] = state.outbound_by_kind[slot] - state.outbound_reported_by_kind[slot];
        state.outbound_reported_by_kind[slot] = state.outbound_by_kind[slot];
    }
    state.outbound_at = std::time::Instant::now();
    let per_sec = delta as f64 / elapsed.as_secs_f64().max(0.001);
    drop(state);
    hifishifter_kernel::log_limiter::emit_limited_key(
        log::Level::Warn,
        "gui_outbound",
        format_args!(
            "[gui] outbound bytes={} over {:.1}s ({:.0} B/s) reply={} state={} bulk={}",
            delta,
            elapsed.as_secs_f64(),
            per_sec,
            kind_deltas[0],
            kind_deltas[1],
            kind_deltas[2]
        ),
    );
}

pub(crate) fn pump(state: &Rc<RefCell<EditorClient>>) {
    let link = state.borrow().link.clone();
    let (mut replies, events, dropped) = {
        let state = state.borrow();
        if state.closed {
            return;
        }
        let replies = state
            .replies
            .try_iter()
            .take(super::outbound::OUTBOUND_BATCH_REPLIES)
            .collect::<Vec<_>>();
        // 【为什么要把队列抽干】此前只取 64 条。队列积压时，"每拍取 64 条"就等于
        // 把一份 1.9 MB 的洪峰摊到很多拍里 —— 而每一拍都还在宿主线程上阻塞一次。
        // 抽干之后合并才有意义：100 条状态事件合成 1 条。
        let (events, dropped) = super::outbound::coalesce_events(
            state.events.try_iter().collect::<Vec<_>>(),
            super::outbound::OUTBOUND_BATCH_BYTES,
        );
        (replies, events, dropped)
    };
    if dropped > 0 {
        // 【为什么必须报出来】"事件被预算丢掉"与"事件从没产生"在页面上完全同形。
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "gui_outbound_coalesced",
            format_args!("[gui] outbound coalesced: dropped {dropped} superseded event(s)"),
        );
    }
    // 在宿主模型/PCM尚未ready的过渡期，保留原Promise。只排actor读取，不在UI做文件/推理。
    replies.retain_mut(|reply| {
        let Some(id)=reply["id"].as_u64() else {return true;};
        // 媒体复制需要先越过actor写入屏障；API仍在本UI线程，调用期间不借用EditorClient。
        // 【为什么用单次 `get` 而不是 `get` 之后再 `[&id]`】后者是 `Index` panic 形状：一旦
        // 将来这段改成跨借用边界，缺失的条目会直接 panic 在宿主进程里。这里一次取到
        // 需要的字段再克隆出来。
        let action={let state=state.borrow();state.host_replies.get(&id).and_then(|host|{
            host.action.clone().map(|action|(action,host.document.clone(),host.lease,host.editor.clone(),state.sink.clone(),state.view_id.clone()))})};
        if let Some((action,weak,lease,editor,sink,view_id))=action.filter(|_|reply["ok"]==true) {
            let outcome=(||->Result<bool,String>{
                let document=weak.upgrade().ok_or("media document closed")?;
                if state.borrow().host_replies.get(&id).is_some_and(|host|std::time::Instant::now()>=host.until) {return Err("media request timed out".into());}
                let allowed=||link.authorize(&document).is_ok_and(|current|current==lease);
                if !allowed() {return Err("media editor lease changed".into());}
                state.borrow_mut().host_replies.get_mut(&id).ok_or("media request closed")?.action=None;
                let owner=link.owner()?;
                if action.command=="copy_timeline_clips" {reply["value"]=crate::host::clipboard::copy(&owner,&editor,&action.input,&allowed)?;return Ok(true);}
                let host=owner.project_history_host().filter(|host|host.can_clipboard_items()).ok_or("host media clipboard API unavailable")?;
                let duplicated=action.command=="duplicate_clips_bulk";
                let pasted=action.command=="paste_timeline_clipboard"||duplicated;
                // 计划只读预检；native Undo开始后才创建/删除，失败也必须结束请求。
                let paste=if duplicated {Some(crate::host::clipboard::plan_duplicate(&owner,&editor,&action.input,&allowed)?)} else if pasted {Some(crate::host::clipboard::plan_paste(&owner,&editor,&action.input,&allowed)?)} else {None};
                let delete=if pasted {None} else {Some(crate::host::clipboard::plan_delete(&owner,&editor,&action.input,action.command=="remove_clip",&allowed)?)};
                document.host_undo.begin_request(&view_id,id,true,true,false,&host,&allowed)?;
                state.borrow_mut().undo_requests.insert(id,Arc::downgrade(&document));
                let receipt=if let Some(plan)=paste {crate::host::clipboard::execute_paste(&owner,plan,&allowed)?}
                    else {crate::host::clipboard::execute_delete(&owner,delete.unwrap(),&allowed)?};
                // 所有native写入已结束；回执只读等待不能撑住宿主Undo块/自动准备，形成相互等待。
                // 失败仍由下方统一收尾；成功回执继续核对真实GUID，不重复创建item。
                state.borrow_mut().undo_requests.remove(&id);
                document.host_undo.finish_request(&view_id,id);
                state.borrow_mut().host_replies.get_mut(&id).ok_or("media view closed during write")?.media=Some(receipt);
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_inventory".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(false)
            })();
            match outcome {Ok(false)=>return false,Ok(true)=>{},Err(error)=>{reply["ok"]=serde_json::json!(false);reply["error"]=serde_json::json!(error);}}
        }
        // Undo/Redo的actor屏障到达后才调用宿主；该外部调用期间不持EditorClient借用。
        let jump={let state=state.borrow();state.host_replies.get(&id).and_then(|host|{
            host.jump.map(|redo|(redo,host.document.clone(),host.lease,host.editor.clone(),state.sink.clone()))})};
        if let Some((jump,weak,lease,editor,sink))=jump {
            let result=(||->Result<bool,String>{
                let document=weak.upgrade().ok_or("undo document closed")?;
                if state.borrow().host_replies.get(&id).is_some_and(|host|std::time::Instant::now()>=host.until) {return Err("host history request timed out".into());}
                let allowed=||link.authorize(&document).is_ok_and(|current|current==lease);
                if !allowed() {return Err("undo editor lease changed".into());}
                if !document.host_undo.finish_for_history() {
                    editor.enqueue(crate::editor::session::UiRequest {id,command:"plugin_history_barrier".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                    return Ok(false);
                }
                let host=link.owner()?.project_history_host().ok_or("host history unavailable")?;
                match jump {HistoryJump::Undo=>{host.history_jump(false,&allowed)?;},HistoryJump::Redo=>{host.history_jump(true,&allowed)?;},HistoryJump::Position(index)=>{host.history_jump_to(index,&allowed)?;}}
                // 【为什么用 `get_mut` 而不是 `[&id]`/`unwrap`】上面的 `history_jump` 是
                // **宿主回调**，其间不持 EditorClient 借用（见本段的注释），因此它可能
                // 重入并改动 `host_replies`。用索引会 panic，而这里跑在宿主进程里。
                if let Some(entry)=state.borrow_mut().host_replies.get_mut(&id) {entry.jump=None;}
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(false)
            })();
            match result {Ok(false)=>return false,Ok(true)=>{},Err(error)=>{reply["ok"]=serde_json::json!(false);reply["error"]=serde_json::json!(error);}}
        }
        let mut state=state.borrow_mut();
        if let Some(host)=state.host_replies.get(&id) {
            let error=reply["error"].as_str().unwrap_or("").to_owned();
            // 【三态判据】导入的成功判据必须是"宿主**已经确认**的事实"，而不是"只在某个
            // 会话边界才出现的事实"。
            //
            // 旧判据只认 `clip_for_host_item`（ARA 区域 → clip 的映射）。而 REAPER 不是
            // "item 一出现就建区域"，是**在 beginEditing 边界重建图时才补**：原生文件对话框
            // 让插件窗口失焦、编辑会话结束，导入命令全程跑在编辑会话之外，于是区域必然晚于
            // 命令 —— 现场日志里是"报错后 32~45 ms 开始编辑会话，再 60~73 ms 新 region 出现"。
            // item、take、source 其实都建对了，命令只是用一个**还没发生**的事实判了它失败。
            let import_state=match host.imported.as_ref(){
                None=>ImportState::Idle,
                Some(item)=>match host.document.upgrade(){
                    None=>ImportState::Absent,
                    Some(doc)=>match doc.clip_for_host_item(item){
                        Some(clip)=>ImportState::Bound(host.editor.ui_clip_id(&clip)),
                        None=>match doc.gui_clip_for_host_item(item){
                            Some(clip)=>ImportState::Inventory(host.editor.ui_clip_id(&clip)),
                            None=>ImportState::Absent,
                        },
                    },
                },
            };
            let imported=match &import_state{ImportState::Bound(clip)|ImportState::Inventory(clip)=>Some(clip.clone()),_=>None};
            let in_payload=|clip:&str|reply["value"]["clips"].as_array().is_some_and(|clips|clips.iter().any(|entry|entry["id"].as_str()==Some(clip)));
            // 【契约：导入成功 = item 存在】回执的职责到"宿主交回 item GUID"为止；
            // 之后由待定导入账本（`DocumentSession::publish_pending_imports`）负责转正。
            // 这里不再判"等待"，只回答一件事：要不要让前端先画那条斜纹占位。
            //
            // 【为什么曾经是错的】旧代码把这一位当成**完成门**：89 ms 判死，而宿主
            // 发布 ARA 图要 212~299 ms（现场实测）。判据选的不是"我们观测到的事实"，
            // 而是"宿主按自己的节奏迟早会做的一件事"，于是宿主的调度延迟变成了我们的
            // 失败率。同一段注释上面早就写明了这个机理，却仍然留着 `if waiting { ok = false }`。
            let import_pending=match &import_state{
                ImportState::Absent=>true,
                ImportState::Bound(clip)=>!in_payload(clip),
                ImportState::Inventory(_)=>true,
                ImportState::Idle=>false,
            };
            // 【I-E2：一次成功写入的权威是"我们写下的值"，不是宿主回声】
            //
            // 此前这里把 `clip_gain` 等字段的**载荷回声**当成写回成功的判据。而载荷是
            // 另一条异步通路的产物（编辑器时间线 → 图集投影 → 序列化），拿它的进度判定
            // 一次同步写入，必然出两种错：回声慢 ⇒ 误报"宿主还没跟上"；字段错（本轮修掉的
            // `clip_gain` 从不被宿主投影写出来）⇒ **永远**对不上 —— 退避重试 24 次（约
            // 10.6 s）之后仍然落到终态错误，前端按 `rejectWithValue` 回滚乐观更新，用户
            // 看到的就是"宿主改对了、插件里的 Clip 反而回弹"。
            //
            // 现在的分工：
            //   * 写入是否成功 —— 由 `execute_managed` 的返回码与结构读回核对回答（那是
            //     宿主的**直接答复**，比任何回声都强）；
            //   * 回声与 `after` 不一致 —— 只记一条诊断（限流），用于发现"setter 返回 0
            //     但其实没生效"这类宿主缺陷；
            //   * 前端拿到载荷之前，把**本次补丁写过的那几位**按 `after` 覆盖上去 ——
            //     否则前端整份应用一份旧载荷，视觉上仍然会回弹。
            if reply["ok"] == true {
                if host.geometry.is_some()
                    || host.split.is_some()
                    || host.media.is_some()
                    || host.imported.is_some()
                    || host.action.is_some()
                {
                    host.editor
                        .note_edit_origin(crate::editor::session::EditOrigin::Host);
                }
                if let Some(geometry) = host.geometry.as_ref() {
                    let diverged = geometry.divergences(&reply["value"]);
                    if !diverged.is_empty() {
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Warn,
                            "host.write.echo-divergence",
                            format_args!(
                                "[host] write echo diverged from the applied snapshot after a successful write: {}",
                                diverged.join("; ")
                            ),
                        );
                    }
                    // 【增益分歧要能指出是哪一层】两层增益（item / take）加上载荷投影共三层，
                    // "clip X gain=4 expected 1"读不出错在哪一层。只在出现增益类分歧时输出。
                    if let Some(layers) = geometry.gain_layers(&reply["value"]) {
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Warn,
                            "host.gain.layers",
                            format_args!("[host] gain layers: {layers}"),
                        );
                    }
                    geometry.overlay(&mut reply["value"]);
                }
            }
            let split_waiting=reply["ok"]==true&&host.split.as_ref().is_some_and(|split|!host.document.upgrade().is_some_and(|doc|split.matches(&doc,&host.editor.namespace,&mut reply["value"])));
            let media_waiting=reply["ok"]==true&&host.media.as_ref().is_some_and(|media|!host.document.upgrade().is_some_and(|doc|media.matches(&doc,&host.editor.namespace,&mut reply["value"])));
            let now = std::time::Instant::now();
            let retryable = split_waiting
                || media_waiting
                || reply["ok"] == false
                    && (crate::editor::errors::is_retryable_host_conflict(&error)
                        || error.contains(crate::editor::errors::HOST_PCM_UNAVAILABLE)
                        || error.contains(crate::editor::errors::HOST_MODEL_NOT_READY));
            // 退避：只在到点且未超预算时重投。预算与 `until` 双保险 —— 前者挡住
            // "永不收敛的失败"（否则 50 Hz 空转到 30 s），后者挡住"慢宿主"。
            let can_retry = host.attempts < HOST_REPLY_RETRY_BUDGET && now >= host.next_attempt;
            // 【为什么把命令名提到这里】"重投被闸挡下"那一行要回答"哪条命令没能重投"，
            // 而它有两个出口（排不进去 / 窗口或预算到期），只有一处算得出来。
            let command = if host.media.is_some() {
                "get_timeline_inventory"
            } else {
                "get_timeline_state"
            };
            if retryable && now < host.until && can_retry {
                let allowed = host.document.upgrade().is_some_and(|doc| {
                    state
                        .link
                        .authorize(&doc)
                        .is_ok_and(|lease| lease == host.lease)
                });
                let editor = host.editor.clone();
                let sink = state.sink.clone();
                let link = state.link.clone();
                let enqueued = allowed
                    && editor
                        .enqueue(crate::editor::session::UiRequest {
                            id,
                            command: command.into(),
                            args: serde_json::json!({}),
                            sink,
                            link: Some(link),
                        })
                        .is_ok();
                if enqueued {
                    // 单独取可变借用推进退避状态（上面的只读借用到此结束）。
                    if let Some(host) = state.host_replies.get_mut(&id) {
                        host.attempts = host.attempts.saturating_add(1);
                        host.next_attempt = now + host_reply_retry_backoff(host.attempts);
                    }
                    return false;
                }
                // 判据成立、却排不进去：租约换了，或 actor 队列拒收。两条都不是"重试
                // 会好"，必须留下理由（见 `report_reply_finalized_without_retry`）。
                report_reply_finalized_without_retry(id, if allowed { "queue" } else { "lease" }, command);
            } else if retryable {
                report_reply_finalized_without_retry(
                    id,
                    if host.attempts >= HOST_REPLY_RETRY_BUDGET { "budget" } else { "window" },
                    command,
                );
            }
            if split_waiting {reply["ok"]=serde_json::json!(false);reply["error"]=serde_json::json!("item was split in the host but both clips have not caught up; host Undo remains available");}
            if media_waiting {reply["ok"]=serde_json::json!(false);reply["error"]=serde_json::json!("media was edited in the host but its GUI/ARA identities have not caught up; host Undo remains available");}
            // 导入回执的终态：**item 存在就是成功**，`pending` 只是一个状态位。
            //
            // 三个字段各有分工：`imported_item` 是这次导入的宿主身份（前端用它把回执与
            // 后续的 `import_ready` 对上），`imported_clip_id` 能解析就带上（前端据此
            // 定位乐观更新的目标），`import_pending` 只决定"先画占位还是直接画波形"。
            //
            // 只在回包本身成功时写：失败的回包（取数失败 / 会话已换）不能被这一层
            // 改写成一份"成功但带 pending"的假象。
            if reply["ok"] == true {
                if let Some(item) = host.imported.as_deref() {
                    reply["value"]["imported_item"] = serde_json::json!(item);
                    reply["value"]["import_pending"] = serde_json::json!(import_pending);
                }
                if let Some(clip) = imported.as_deref() {
                    reply["value"]["imported_clip_id"] = serde_json::json!(clip);
                }
            }
            if host.imported.is_some() {
                // `item=` 与请求那一行的 `item=` 是同一条证据链：一行说"落到哪条轨"，
                // 一行说"判据是什么"。缺了它，现场只能靠时间戳猜这两件事说的是同一次导入。
                log::info!(
                    "[import] item={} state={} clip={} ok={} pending={}",
                    host.imported.as_deref().unwrap_or("-"),
                    match &import_state{ImportState::Bound(_)=>"region-bound",ImportState::Inventory(_)=>"inventory-only",ImportState::Absent=>"absent",ImportState::Idle=>"idle"},
                    imported.as_deref().unwrap_or("-"),
                    reply["ok"],
                    reply["value"]["import_pending"],
                );
            }
            /*
             * 【覆盖值必须是最后一步】上面所有后处理（几何回声叠加、导入判据、
             * 历史深度）都作用于**时间线载荷**；这一条命令的值由它自己给出，
             * 覆盖掉载荷才不会让前端拿到一份形状不对的回包。
             */
            if let Some(value) = host.value.as_ref() {
                reply["value"] = value.clone();
            }
        }
        let done_history=state.history_requests.remove(&id);let view_id=state.view_id.clone();
        let finished_undo=state.undo_requests.remove(&id).and_then(|document|document.upgrade());
        let document=state.host_replies.remove(&id).and_then(|host|host.document.upgrade());state.pending.remove(&id);drop(state);
        if let Some(document)=finished_undo {document.host_undo.finish_request(&view_id,id);}
        if done_history {if let Some(document)=document {document.host_undo.finish_history(&view_id,id);}}
        true
    });
    // 让路事件与回执同一条出口（同一把"只在本线程发"的伞）。
    //
    // 每次只取 16 条：一次 tick 最多产生一两条，但宿主被按住不放时可能积压；
    // 分批发不会让一个卡住的 `PostWebMessageAsJson` 把整批都吞掉。
    {
        let mut state = state.borrow_mut();
        let mut taken = 0;
        while taken < 16 {
            match state.view_events.pop_front() {
                Some(event) => {
                    replies.push(event);
                    taken += 1;
                }
                None => break,
            }
        }
    }
    replies.extend(events);
    let history = link.owner().ok().and_then(|owner| {
        let document = owner.editor_document().ok()?;
        let lease = link.authorize(&document).ok()?;
        let host = owner.project_history_host()?;
        let allowed = || {
            link.authorize(&document)
                .is_ok_and(|current| current == lease)
        };
        let token = host.history_token(&allowed).ok()?;
        let identity = link.route_identity()?;
        let key = (identity.0, identity.1, token.0, token.1);
        if let Some((_, cached)) = state
            .borrow()
            .history_cache
            .as_ref()
            .filter(|(known, _)| *known == key)
        {
            return Some(cached.clone());
        }
        let value = host.project_history(&allowed).ok()?;
        state.borrow_mut().history_cache = Some((key, value.clone()));
        Some(value)
    });
    // 双栈：最近一次编辑来自本地层且本地栈有记录时，历史事件保持本地载荷
    // （actor 的 emit_history_state 已按同一判据推送），不被宿主快照覆盖。
    let prefer_local_history = state
        .borrow()
        .link
        .owner()
        .ok()
        .and_then(|owner| owner.existing_editor_session())
        .is_some_and(|editor| {
            editor.last_edit_origin() == crate::editor::session::EditOrigin::Local
                && editor.local_history_has_records()
        });
    if let Some(history) = &history {
        for response in &mut replies {
            if response["event"] == "history_state" && !prefer_local_history {
                response["payload"] = history.clone();
            }
            if response["value"]["clips"].is_array() {
                response["value"]["undo_depth"] = history["undoDepth"].clone();
                response["value"]["redo_depth"] = history["redoDepth"].clone();
            }
        }
        let changed = state.borrow().last_history.as_ref() != Some(history);
        if changed {
            state.borrow_mut().last_history = Some(history.clone());
            replies.push(serde_json::json!({"version":1,"viewId":state.borrow().view_id,"event":"history_state","payload":history}));
        }
    }
    for response in replies {
        let bytes = response.to_string().len();
        let response = if bytes > RESPONSE_BUDGET {
            // 【为什么回执要带上 command 与 bytes】旧回执只有一句
            // `native response budget exceeded`：现场定位变成「猜哪条命令」。
            // 真有用户为了一条波形把整个日志翻一遍。三个字段把这一步变成读一行。
            serde_json::json!({
                "version": 1,
                "viewId": response["viewId"],
                "id": response["id"],
                "command": response["command"],
                "ok": false,
                "error": "native response budget exceeded",
                "code": "payload_too_large",
                "bytes": bytes,
                "limit": RESPONSE_BUDGET,
            })
        } else {
            response
        };
        // 投递失败就停手：后面的回执排在同一条通道上，硬塞只会让它们一起丢。
        if !state.borrow_mut().post(response) {
            break;
        }
    }
}
/// 把一次播放请求送到 ARA 模型线程。
///
/// 返回 `Ok(true)` = 已排队（宿主下一次模型回调时执行），`Ok(false)` = 宿主当场接受了。
/// 两者对调用方都是**成功**：前者只是「还没轮到」。
fn request_host_playback(
    endpoint: &crate::render::document::PlaybackEndpoint,
    request: crate::editor::host_threads::PlaybackRequest,
) -> Result<bool, String> {
    crate::editor::host_threads::request_host_playback(endpoint, request)
}

/// 执行让路状态机声明的副作用。
///
/// 【为什么副作用不在状态机里做】`host_key_relay::Arbiter` 要保持纯逻辑（可单测、
/// 不碰窗口/COM/日志）。这里只做三件机械的事：投递、记账、写一行诊断。
fn apply_relay_effects(state: &Rc<RefCell<EditorClient>>, effects: Vec<host_key_relay::Effect>) {
    for effect in effects {
        match effect {
            host_key_relay::Effect::Trace(trace) => {
                let fidelity = state.borrow().relay.fidelity();
                log_relay(&format!("fidelity={} {}", fidelity.as_str(), trace));
            }
            host_key_relay::Effect::Escape { action, stroke } => {
                // 【一致性闸】入口 B（未绑定键）的投递要在原生侧复核"插件没占用这个键"；
                // 入口 A（命中了绑定但能力矩阵拒绝）豁免 —— 判定与理由全文见
                // `OwnedStrokes::blocks_unbound_relay`。
                if state.borrow().owned.blocks_unbound_relay(&action, &stroke) {
                    refuse_relay(state, &action, "owned-key");
                    continue;
                }
                let result = {
                    let mut state = state.borrow_mut();
                    // 句柄在 `WM_NCCREATE` 之后才有效；在此之前按下按键是不可能的
                    // （窗口还没显示），因此这里不做额外判空。
                    let window = state.window;
                    let previous = state.previous_focus;
                    // 【为什么偏好要在这里问】它是**按键**记账的（"合成对这个键不管用"），
                    // 而状态机是唯一知道观察窗结论的地方。
                    let prefer_injected = state.relay.prefers_injected(stroke.code);
                    state
                        .escape
                        .escape(window, Some(previous), &stroke, prefer_injected)
                };
                match result {
                    Ok((target, fidelity)) => {
                        {
                            let mut state = state.borrow_mut();
                            state.relay_stats.posted += 1;
                            state.relay_stats.by_target[target_slot(target)] += 1;
                        }
                        log_relay(&format!(
                            "fidelity={} code={} target={} relayed",
                            fidelity.as_str(),
                            stroke.code.as_str(),
                            target.as_str()
                        ));
                    }
                    // 没投成：结构化原因进日志（不再对用户说话）。
                    Err(error) => refuse_relay(state, &action, error.as_str()),
                }
            }
        }
    }
}

/// 让路失败：只记一行日志。
///
/// 【为什么不对用户说话】失败的唯一出路是"点一下宿主窗口"，而那件事不需要一句被状态栏
/// 裁掉一半的警告来提醒。留证据是日志与诊断包的职责（见 `hostKeyRelay` 读数）。
fn refuse_relay(state: &Rc<RefCell<EditorClient>>, action: &str, reason: &str) {
    {
        let stats = &mut state.borrow_mut().relay_stats;
        stats.refused[RelayStats::slot(reason)] += 1;
        stats.last_reason = Some(reason.to_owned());
    }
    log_relay(&format!("action={action} refused reason={reason}"));
}

/// `TargetKind` → 计数槽位（与 `byTarget` 的键同序）。
fn target_slot(target: host_key_relay::TargetKind) -> usize {
    match target {
        host_key_relay::TargetKind::Focus => 0,
        host_key_relay::TargetKind::PreviousFocus => 1,
        host_key_relay::TargetKind::RootOwner => 2,
    }
}

/// 这个动作的后果会不会体现在宿主的**播放态**上。
///
/// 【为什么探针只能验证这一族】`Reading { playing }` 是唯一能证明「宿主收到了这个键」
/// 的硬证据，而它只对播放/暂停翻转。节拍器与本地录制不会让它动 —— 对它们探针只是
/// 白付 90 ms，然后把「宿主没动」当成结论（而那个结论本来就不成立）。
fn relay_observable(action: &str) -> bool {
    matches!(action, "playback.toggle" | "playback.stop") || action.starts_with("transport.")
}

/// 让路的诊断日志：按语义分级（不再用 WARN 当「保证可见」的开关）。
///
/// 失败/拒绝是故障信号（低档可见）；成功与常规说明归「高」档。
///
/// 【为什么要限流】投递本身已被状态机的 60 ms 硬间隔与「10 秒 20 次」限流，但**拒绝**
/// 不受那两道闸约束（探针在飞、键不在表里、前台不是宿主…）。按文本分桶限流，稳态
/// 最多 10 秒一行，既不刷屏也不掩盖节奏。
fn log_relay(text: &str) {
    let failure = text.contains("failed")
        || text.contains("rejected")
        || text.contains("refused")
        || text.contains("denied");
    hifishifter_kernel::log_limiter::emit_limited_key(
        if failure {
            log::Level::Warn
        } else {
            log::Level::Debug
        },
        &format!("relay:{text}"),
        format_args!("[relay] {text}"),
    );
}
/// WebView 启动时注入的能力标志（`window.__HFS_PLUGIN_BOOTSTRAP__`）。
///
/// 【为什么单独成类型】前端按这些标志决定开放哪些操作（`services/hostCapabilities.ts`）。
/// 内联在一个 300 行的浏览器配置函数里时，**没人能对它写测试** —— 而这里恰好出过一次
/// 错（`trackGrouping` 被写成复用 `audioImport`，见 [`BootstrapFlags::to_json`]）。
///
/// 【为什么宿主写能力不再各占一个布尔】`clip_editing` / `clip_splitting` /
/// `clip_clipboard` / `audio_import` / `track_creation` 曾经与 `hostCapabilities` 并存，
/// 由**两处**各自计算（一处按本实例的原生扩展、一处按 `project_history_host()`）——
/// 两份判据必然漂移。现在它们只存在于 `host_capabilities`（由
/// [`crate::render::extension::ExtensionOwner::effective_host_capabilities`] 统一算出），
/// 前端只读一处。
#[derive(Clone, Copy, Debug)]
struct BootstrapFlags {
    /// 宿主提供 ARA 播放请求（`ARAPlaybackControllerInterface`）。
    ///
    /// 【为什么**不**放进 `hostCapabilities`】它描述的是**插件**能否向宿主发播放请求，
    /// 不是宿主能否提供 transport 读数（后者是 `HostCapabilities::transport`）。两者是
    /// 不同的东西：ARA 播放控制器可用不代表宿主把播放位置喂给了插件，反之亦然。
    transport_control: bool,
    /// 宿主用哪一套淡化轴：`Some("legacy")`（≤7.80，`C_FADE*SHAPE` 决定形状）
    /// 或 `Some("continuous")`（≥7.81，curvature/S 两轴决定形状）。
    ///
    /// 【为什么是枚举而不是布尔】"能不能编辑"与"编辑的是哪套轴"是两件事：新轴宿主
    /// 上没有形状号可写，界面得把预设翻译成 `(curvature, S)` 一对分量。`None` =
    /// 版本读不出来 → 前端整块保持只读（不猜）。
    ///
    /// 这套翻译的映射是实测的（`hifishifter_kernel::fade_axes`），所以新轴宿主上**也**摆七个预设按钮；
    /// 此前这里的注释写着"预设映射尚未校准，所以只给连续滑杆"，那条限制已随实测消失。
    fade_axes: Option<&'static str>,
    /// 撤销历史由谁承载：`"host"`（宿主权威栈）或 `"local"`（插件自管栈）。
    ///
    /// 【为什么前端需要它】两条栈共用同一个「操作记录」面板，但 `label` 的含义不同：
    /// 本地栈是 op key（按 `history_op_*` 本地化），宿主栈是宿主自己的可读字符串
    /// （原样显示）。缺了这个判别式，前端只能无差别加前缀 —— 那正是
    /// `history_op_Move items` 这类原始键名被摊给用户的原因。
    history_backend: &'static str,
    /// 当前后端身份：`"reaper"` 或 `"ara_only"`。
    ///
    /// 【为什么前端需要它】非 REAPER 宿主上片段几何**只读**（ARA 2.0 不允许插件改
    /// region 几何）。前端据此显示只读横幅，而不是让用户点了写操作再撞一个错误。
    host_kind: &'static str,
    /// 速度权威（运行时读数）：`"host_map"` = 宿主有完整 tempo map（BPM/拍号只读），
    /// `"plugin"` = 宿主没有 tempo map（插件自管、可编辑）。
    ///
    /// 【为什么不放进 hostCapabilities】它是每个文档的**运行时读数**（宿主改 map 会
    /// 翻转），而能力位是静态快照；两者混用会让"只读/可编辑"停在上一轮。
    tempo_authority: &'static str,
    /// **生效的**能力位快照：写片段 / 分割 / 剪贴板 / 导入 / 建轨 / 撤销栈的唯一来源。
    host_capabilities: hifishifter_kernel::editor::host::HostCapabilities,
    /// Capture 通路的观察位；非 Capture 后端时为 `None`。
    ///
    /// 【为什么是"观察位"而不是能力位】它们描述宿主**实际**做了什么（给过位置吗、
    /// 给过音频吗、走过离线吗），而宿主不会声明这些。前端据此决定显示哪一条引导语：
    /// 见过位置就能录；没见过位置就该说"这个宿主没有把播放位置交给插件"，
    /// 而不是让用户对着一个点得动、永远不进度的按钮猜。
    capture_caps: Option<CaptureBootstrap>,
    /// 当前时间线由谁拥有：`"ara"`（宿主 region 投影）或 `"capture"`（插件自有）。
    timeline_mode: &'static str,
    /// 默认 MIDI 落点：`"host_item"` / `"local_clip"` / `"none"`。
    midi_target: &'static str,
    /// 宿主 MIDI item 是否作为当前时间线的一等层。
    host_midi_workspace: bool,
    /// 插件自有时间线的运行时能力（与宿主 item 能力正交）。
    local_timeline: LocalTimelineBootstrap,
}

/// 插件自有时间线的运行时能力快照。
#[derive(Clone, Copy, Debug)]
struct LocalTimelineBootstrap {
    clip_edit: bool,
    clip_split: bool,
    clip_clipboard: bool,
    midi_clips: bool,
    track_create: bool,
    track_edit: bool,
    history: bool,
    param_lines_follow_local_edits: bool,
}

/// Capture 的观察位（`hostKind == "capture"` 时才有值）。
#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct CaptureBootstrap {
    /// 宿主给过可用的 `ProcessContext` —— **录制的唯一硬前提**。
    saw_context: bool,
    /// 宿主在输入总线上给过音频。
    saw_input: bool,
    /// 宿主走过 `kOffline`（bounce / 导出）—— Capture 体验最好的那条通路。
    saw_offline: bool,
    /// 现在能不能录（等价于 `sawContext`，单独给出是为了让前端读一个字段就够）。
    can_capture: bool,
}

impl BootstrapFlags {
    fn to_json(self, view_id: &str) -> serde_json::Value {
        serde_json::json!({
            "version": 1,
            "viewId": view_id,
            "transportControl": self.transport_control,
            "fadeAxes": self.fade_axes,
            "historyBackend": self.history_backend,
            // 后端身份与能力：前端据此显示只读横幅、禁用不可用的入口。
            // 【这是写能力的唯一来源】clipWrite / split / itemClipboard / mediaImport /
            // trackCreate / undoStack 都从这里读，不再有并存的顶层布尔。
            "hostKind": self.host_kind,
            // 速度权威：前端据此决定 BPM / 拍号是否可编辑（host_map = 只读）。
            "tempoAuthority": self.tempo_authority,
            "hostCapabilities": self.host_capabilities,
            // Capture 的观察位（非 Capture 后端为 null）：前端据此选择引导语。
            "captureCaps": self.capture_caps,
            // 运行形态与本地时间线能力：前端据此按 origin 而非 hostKind 门控。
            "timelineMode": self.timeline_mode,
            "midiTarget": self.midi_target,
            "hostMidiWorkspace": self.host_midi_workspace,
            "localTimeline": {
                "clipEdit": self.local_timeline.clip_edit,
                "clipSplit": self.local_timeline.clip_split,
                "clipClipboard": self.local_timeline.clip_clipboard,
                "midiClips": self.local_timeline.midi_clips,
                "trackCreate": self.local_timeline.track_create,
                "trackEdit": self.local_timeline.track_edit,
                "history": self.local_timeline.history,
                "paramLinesFollowLocalEdits": self.local_timeline.param_lines_follow_local_edits,
            },
            // 【为什么是常量 true，而不是复用 mediaImport】它守卫的是
            // `move_private_track`（`editor/session.rs`）—— 那条路径只改插件自己的
            // timeline 与私有参数分组，注释里明写"不调用任何宿主轨道 setter"，因此
            // **不需要任何宿主写能力**。此前它写成 `"trackGrouping": audio_import`，
            // 于是一个纯插件的参数分组功能被"能不能导入音频"门住：宿主缺少媒体 API
            // 时，插件里的轨道拖动会无声失效，而它本来根本不需要那个 API。
            "trackGrouping": true,
        })
    }
}

/// 视图 bootstrap 的**能力快照**（`hostKind` / `hostCapabilities` / `captureCaps` 等）。
///
/// 【为什么单独暴露】格式外壳（CLAP）没有 `EditorLink`，但它要的正是这同一份能力事实：
/// `hostKind` 决定前端按哪种形态分流，`captureCaps` 决定录制引导语。外壳自己拼一份
/// 就必然与这里漂移 —— 而漂移的表现是“同一种宿主在两种格式下显示不同的能力”。
pub fn bootstrap_capabilities(
    owner: Option<&std::sync::Arc<crate::render::extension::ExtensionOwner>>,
    view_id: &str,
) -> serde_json::Value {
    // 【为什么先落定形态】窗口打开时可能还在 ARA 绑定宽限期内；不按需求值，
    // `hostKind` 会停在 `ara_only`，非 ARA 宿主会被当成 ARA-only 对待。
    if let Some(owner) = owner {
        owner.resolve_binding_mode();
    }

    let timeline_mode = owner.as_ref().map_or("ara", |owner| owner.timeline_mode());
    let effective_caps = owner
        .as_ref()
        .map(|owner| owner.effective_host_capabilities())
        .unwrap_or_else(hifishifter_kernel::editor::host::HostCapabilities::none);
    let host_midi_workspace = owner
        .as_ref()
        .is_some_and(|owner| owner.host_midi_workspace());
    let midi_target = if timeline_mode == "capture" {
        if effective_caps.midi_create_local {
            "local_clip"
        } else {
            "none"
        }
    } else if host_midi_workspace && effective_caps.midi_create {
        "host_item"
    } else if effective_caps.midi_create_local {
        "local_clip"
    } else {
        "none"
    };
    let mut payload = BootstrapFlags {
        tempo_authority: owner
            .as_ref()
            .and_then(|owner| owner.editor_document().ok())
            .map(|document| document.tempo_authority().as_str())
            .unwrap_or("plugin"),
        transport_control: owner
            .as_ref()
            .is_some_and(|owner| owner.host_playback().is_some()),
        fade_axes: owner
            .as_ref()
            .and_then(|owner| owner.host_fade_axes())
            .map(|axes_new| if axes_new { "continuous" } else { "legacy" }),
        history_backend: owner
            .as_ref()
            .map_or("local", |owner| owner.history_backend()),
        host_kind: owner
            .as_ref()
            .map(|owner| owner.host_backend().kind().as_str())
            .unwrap_or("ara_only"),
        capture_caps: owner
            .as_ref()
            .filter(|owner| {
                owner.host_backend().kind() == hifishifter_kernel::editor::host::HostKind::Capture
            })
            .map(|owner| {
                let status = owner.capture().status();
                CaptureBootstrap {
                    saw_context: status.saw_context,
                    saw_input: status.saw_input,
                    saw_offline: status.saw_offline,
                    can_capture: status.saw_context,
                }
            }),
        host_capabilities: effective_caps,
        timeline_mode,
        midi_target,
        host_midi_workspace,
        local_timeline: LocalTimelineBootstrap {
            clip_edit: true,
            clip_split: true,
            clip_clipboard: true,
            midi_clips: effective_caps.midi_create_local,
            track_create: true,
            track_edit: true,
            history: true,
            param_lines_follow_local_edits: timeline_mode == "capture",
        },
    }
    .to_json(view_id);
    // 【为什么 ARA 发现读数在共享 bootstrap 里】"这个宿主有没有把本插件当 ARA 插件"与外壳
    // 格式无关：它来自共享诊断层的同一个原子量（entry 级工厂查询或实例级扩展查询触发）。
    // 让每个外壳各拼一份，就会出现 CLAP 报"没问过"而诊断包报"问过"的矛盾。
    payload["araDiscovery"] = crate::diagnostics::ara_discovery_json();
    // 路由状态：前端据此区分「还在等宿主」与「宿主根本没连」，并决定要不要提示。
    // 放在这里而不是 `BootstrapFlags` 里，是因为后者是 `Copy` 的纯能力快照，
    // 而这两个字段带一段可能很长的原因字符串。
    payload
}

/// 当前 bootstrap 快照。导航前注入与绑定后的补发共用同一份事实。
pub(crate) fn bootstrap_json(
    link: &crate::editor::routing::EditorLink,
    view_id: &str,
) -> serde_json::Value {
    let owner = link.owner().ok();
    let mut payload = bootstrap_capabilities(owner.as_ref(), view_id);
    // 路由状态：前端据此区分「还在等宿主」与「宿主根本没连」，并决定要不要提示。
    // 放在这里而不是 `BootstrapFlags` 里，是因为后者是 `Copy` 的纯能力快照，
    // 而这两个字段带一段可能很长的原因字符串。
    payload["editorRoute"] = serde_json::json!({
        "state": link.route_state().as_str(),
        "reason": link.route_failure(),
    });
    payload
}

/// 一条页面消息：校验 → 就地改写少数命令 → 分流。
///
/// 【为什么"就地改写"留在 Policy 里】`group_clips` / `close_track_gaps` /
/// `rename_clip_take` 三条命令的改写只依赖时间线与路由（不依赖任何平台 API），
/// 而它们改的是**同一条**前端命令的语义。放到平台侧就等于三份拷贝。
pub(crate) fn on_message(state: &Rc<RefCell<EditorClient>>, text: &str) {
    // 【宿主线程标记】这里是 WebView2 / WebKit 的消息回调 —— 宿主 UI 线程。有了这一位，
    // "本线程不得等长锁"就从一条注释变成可判定的事实（见 host::thread_mark）。
    let _host_thread = crate::host::RoleGuard::enter(crate::host::HostThreadRole::WebView);
    // 【为什么这三处早退各留一行】它们是「命令到底到没到」这个问题上唯一的盲区：
    // 命令既没被接受、也没被拒绝，在日志里与「从未发送」完全同形。此前三处都是裸
    // `return`，于是一次「点了没反应」无从归因。
    //
    // 【为什么都走限流而不是逐条打印】这里在每条前端消息的必经路径上，正常会话里
    // 也可能出现被拒的探活消息。限流窗口是 10 s，窗口内被压掉的条数会在下一条前以
    // `[throttled] N message(s) suppressed` 汇总 —— 故障信号不会消失，只是不重复。
    let view_id = {
        let state = state.borrow();
        if state.closed {
            hifishifter_kernel::log_limiter::emit_limited(
                log::Level::Warn,
                file!(),
                line!(),
                format_args!("[gui] message dropped: the editor client is already closed"),
            );
            return;
        }
        state.view_id.clone()
    };
    let Some(mut request) = protocol::parse_request(text, &view_id) else {
        // 不带载荷：这里可能是任何东西（探活、旧版本消息、被截断的 JSON），
        // 打印前 120 字节只会把日志变成载荷转储。长度足以区分形状。
        hifishifter_kernel::log_limiter::emit_limited(
            log::Level::Warn,
            file!(),
            line!(),
            format_args!(
                "[gui] message rejected: not a plugin request ({} bytes, view={view_id})",
                text.len()
            ),
        );
        return;
    };
    let Some(id) = request["id"].as_u64() else {
        hifishifter_kernel::log_limiter::emit_limited(
            log::Level::Warn,
            file!(),
            line!(),
            format_args!(
                "[gui] message rejected: no request id (command={})",
                request["command"].as_str().unwrap_or("?")
            ),
        );
        return;
    };
    // 页面的周期性内存自报：同样不进命令表（见 `protocol::PAGE_HEAP`）。
    //
    // 【为什么静默吞掉畸形读数】它是诊断通道，不是功能通道。一条缺字段的读数不该
    // 让页面收到一个错误回执 —— 那只会让前端把"上报失败"当成需要处理的状态。
    if request["command"] == protocol::PAGE_HEAP {
        let args = &request["args"];
        let field = |name: &str| args[name].as_f64().filter(|v| *v >= 0.0).unwrap_or(0.0) as u64;
        let used = field("usedBytes");
        let total = field("totalBytes");
        let nodes = field("nodes");
        let resources = field("resources");
        {
            let mut state = state.borrow_mut();
            state.on_page_heap(used, total, nodes, resources);
            // 【必须回一条回执】前端用 `invoke` 发它，而 `invoke` 是一个
            // 请求-响应通道：不回就等于让那个 promise 挂到 30 s 超时，并且占着
            // `pending` 预算（32 条用满之后本视图会拒绝**一切**后续命令）。
            // 15 s 一条的上报若不回执，半个会话就能把预算耗光 —— 那是"界面突然点不动"
            // 的又一个成因。
            state.post(
                serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":true,
                "value":serde_json::Value::Null}),
            );
        }
        return;
    }

    // 页面的第一句话：不进命令表，就地消费（见 `protocol::PAGE_READY`）。
    if request["command"] == protocol::PAGE_READY {
        // 【为什么要回一条回执】前端用 `invoke` 发它（那是唯一现成的请求-响应通道），
        // 不回就等于让那个 promise 挂到 30 秒超时 —— 一条"证明通道能用"的消息
        // 自己先超时，是最糟的第一印象。
        let mut state = state.borrow_mut();
        state.on_page_ready();
        state.post(
            serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":true,
            "value":serde_json::Value::Null}),
        );
        return;
    }

    // 编组/解组仍使用同一宿主item setter与Undo块；把UI字符串groupId映射为有界REAPER I_GROUPID。
    if matches!(
        request["command"].as_str(),
        Some("group_clips") | Some("ungroup_clips")
    ) {
        let ids = request["args"]["clipIds"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        if ids.is_empty() || ids.len() > 512 || ids.iter().any(|id| id.as_str().is_none()) {
            // 【为什么给明确错误而不是静默丢弃】`invoke` 是请求-响应通道：不回执
            // 就是让那个 promise 挂到 30 s 超时 —— "编组点了没反应"与"从未发送"
            // 在日志里完全同形（本函数头部的三处早退注释是同一条纪律）。
            state.borrow_mut().post(
                serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":false,
                "error":"group_clips requires 1..512 string clip ids"}),
            );
            return;
        }
        let group = if request["command"] == "ungroup_clips" {
            0_i32
        } else {
            let names = ids
                .iter()
                .filter_map(|id| id.as_str())
                .map(str::to_owned)
                .collect::<Vec<_>>();
            host_group_id_for(&names)
        };
        request["command"] = serde_json::json!("set_clips_state_bulk");
        request["args"] = serde_json::json!({"updates":ids.into_iter().map(|id|serde_json::json!({"clipId":id,"hostGroupId":group})).collect::<Vec<_>>(),"checkpoint":true});
    }
    if request["command"] == "close_track_gaps" {
        let track = request["args"]["trackId"].as_str().unwrap_or("").to_owned();
        let from = request["args"]["fromSec"].as_f64().unwrap_or(f64::NAN);
        let link = state.borrow().link.clone();
        // 【为什么不取 `editor.timeline`】这里是 WebView2 的消息回调 —— **宿主 UI 线程**。
        // 那把锁会被会话 actor 在整份投影期间持有；宿主线程排在那后面就不再泵消息，
        // 而 actor 的投递又需要它泵。这正是"导入之后宿主未响应 + plugin_get_apply_state
        // 超时"那条 ABBA。改成读一份**锁自由**的片段索引：读方只克隆一个 Arc，持有时间
        // 是纳秒级，且永不跨 `post_message`。
        if let Ok(owner) = link.owner() {
            if let Some(editor) = owner.existing_editor_session() {
                let clips = editor.ui_index().clips.clone();
                let rows = clips
                    .iter()
                    .filter(|clip| clip.track_id == track)
                    .map(|clip| (clip.id.clone(), clip.start_sec, clip.length_sec))
                    .collect::<Vec<_>>();
                let moves = hifishifter_kernel::state::close_track_gaps_moves_from(&rows, from);
                request["command"] = if moves.is_empty() {
                    serde_json::json!("get_timeline_state")
                } else {
                    serde_json::json!("move_clips")
                };
                request["args"] = if moves.is_empty() {
                    serde_json::json!({})
                } else {
                    serde_json::json!({"moves":moves})
                };
            }
        }
    }
    if request["command"] == "rename_clip_take" {
        let clip_id = request["args"]["clipId"].as_str().unwrap_or("").to_owned();
        let take_id = request["args"]["takeId"].as_str().unwrap_or("").to_owned();
        let name = request["args"]["name"].as_str().unwrap_or("").to_owned();
        let link = state.borrow().link.clone();
        if let Ok(owner) = link.owner() {
            // 【同 `close_track_gaps`：这里也不许取时间线锁】见那里的说明。
            if let Some(editor) = owner.existing_editor_session() {
                let clips = editor.ui_index().clips.clone();
                let active = clips
                    .iter()
                    .find(|clip| clip.id == clip_id)
                    .and_then(|clip| clip.active_take_id.clone());
                if active.as_deref() == Some(take_id.as_str()) {
                    // 只有 active take 的名字能落到宿主：`set_clip_state{name}` 写的是
                    // 宿主 item 的当前 take 名。非 active take 的重命名没有宿主对应
                    // （`SetTakeName` 只作用于 take 指针，而 ARA 侧只认 active take）。
                    request["command"] = serde_json::json!("set_clip_state");
                    request["args"] = serde_json::json!({"clipId":clip_id,"name":name,"checkpoint":request["args"]["checkpoint"]});
                } else {
                    // 【为什么给明确错误而不是让它掉进 catch-all】此前这条命令原样落到
                    // `Command unavailable in plug-in mode: rename_clip_take` ——
                    // 用户看到的是"命令不可用"，而不是"只有当前 Take 能改名"。后者才是
                    // 可操作的。
                    state.borrow_mut().post(serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":false,
                    "error":"only the active take can be renamed in the plug-in; switch to it in the host first"}));
                    return;
                }
            }
        }
    }
    // 逐 take 的方向（倒放）与声道模式可以按 take GUID 精确落盘：方向是
    // `<SOURCE SECTION MODE>` 结构（chunk 改写 / 宿主动作），声道模式是 take 指针上
    // 的 `I_CHANMODE` —— 两者都不改 take 结构，ARA region ↔ item 的一一对应不受影响。
    // 重写成 `set_clip_state` 的宿主侧字段，让 plan/write 的一套预检、Undo、回滚与
    // 完成门照常生效（active take 在 plan 里折进 clip 级补丁，兄弟 take 走逐 take 路）。
    if matches!(
        request["command"].as_str(),
        Some("set_clip_take_reversed") | Some("set_clip_take_channel_mode")
    ) {
        let clip_id = request["args"]["clipId"].as_str().unwrap_or("").to_owned();
        let take_id = request["args"]["takeId"].as_str().unwrap_or("").to_owned();
        let checkpoint = request["args"]["checkpoint"].clone();
        let mut patch = serde_json::json!({"clipId": clip_id, "checkpoint": checkpoint});
        if request["command"] == "set_clip_take_reversed" {
            patch["hostTakeReversed"] = serde_json::json!({
                "takeId": take_id,
                "reversed": request["args"]["reversed"].as_bool().unwrap_or(false),
            });
        } else {
            patch["hostTakeChannelMode"] = serde_json::json!({
                "takeId": take_id,
                "channelMode": request["args"]["channelMode"].as_f64().unwrap_or(0.0),
            });
        }
        request["command"] = serde_json::json!("set_clip_state");
        request["args"] = patch;
    }
    // 【平台桥的 MIDI 路径分流】windows.rs 从 WebView2 AdditionalObjects 取到真实路径后
    // 把命令改写成 import_midi_file（平台层看不到 HostCapabilities）。这里按能力选落点：
    // 宿主 MIDI item（REAPER 原生）或 Capture 的本地 MIDI 片段。
    if request["command"] == "import_midi_file" {
        let link = state.borrow().link.clone();
        let caps = link
            .owner()
            .ok()
            .map(|owner| owner.effective_host_capabilities());
        match caps {
            Some(caps) if caps.midi_create => {
                request["command"] = serde_json::json!("import_midi_as_host_take");
            }
            Some(caps) if caps.midi_create_local => {
                request["command"] = serde_json::json!("import_midi_as_take");
            }
            _ => {
                state.borrow_mut().post(serde_json::json!({
                    "version": 1, "viewId": view_id, "id": id, "ok": false,
                    "errorKind": "transient", "error": "midi_import_unavailable"
                }));
                return;
            }
        }
    }
    // 拖入的真实磁盘文件由**平台**在进入本函数之前解析成路径（见 `gui/windows.rs`）：
    // WebKit 的 `File` 没有磁盘路径（沙箱），macOS/Linux 走原生拖放事件 + `import_audio_item`。
    // 普通命令只排队；UI回调不得分析、推理、读文件或等待worker。
    //
    // 【本地 MIDI 片段的编辑走 actor】Capture 自有的 MIDI 片段（`capture-midi-*`）没有
    // 宿主 take，不能走下面的宿主读写与 undo 块。判据是片段来源（id 前缀），不是
    // hostKind；actor 侧的 `edit_midi_take` / `set_midi_pitch_source` 用与独立 App
    // 同一份内核实现改时间线。
    if matches!(
        request["command"].as_str(),
        Some("edit_midi_take") | Some("set_midi_pitch_source")
    ) {
        let clip_id = request["args"]["clipId"]
            .as_str()
            .unwrap_or_default()
            .to_owned();
        let link = state.borrow().link.clone();
        let local = link
            .owner()
            .ok()
            .and_then(|owner| owner.existing_editor_session())
            .is_some_and(|editor| {
                editor.clip_origin(&clip_id) == Some(crate::editor::origins::ClipOrigin::LocalMidi)
            });
        if local {
            let (sink, full) = {
                let mut state = state.borrow_mut();
                (state.sink.clone(), state.pending_full(id, false))
            };
            let outcome = if full {
                Err("native pending request budget exceeded".into())
            } else {
                link.owner().and_then(|owner| {
                    owner
                        .editor_session()?
                        .enqueue(crate::editor::session::UiRequest {
                            id,
                            command: request["command"].as_str().unwrap_or_default().to_owned(),
                            args: request
                                .get("args")
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!({})),
                            sink,
                            link: Some(link.clone()),
                        })
                })
            };
            match outcome {
                Ok(()) => {
                    state.borrow_mut().mark_pending(id, false);
                    return;
                }
                Err(error) => {
                    state.borrow_mut().post(serde_json::json!({
                        "version": 1,
                        "viewId": view_id,
                        "id": id,
                        "ok": false,
                        "errorKind": crate::editor::classify_error(&error),
                        "error": error,
                    }));
                    return;
                }
            }
        }
    }
    // 本地片段命令分流：目标全部是 Local*（或 Capture 没有宿主层）时走 actor 的
    // 本地编辑服务；宿主片段仍走下面的宿主写口。混合选区明确拒绝。
    if let Some(command) = request["command"].as_str() {
        if crate::editor::local_edit::is_local_clip_command(command) {
            let link = state.borrow().link.clone();
            let input = request
                .get("args")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            if let Ok(owner) = link.owner() {
                if let Ok(editor) = owner.editor_session() {
                    let ids = crate::editor::local_edit::clip_ids_for_command(command, &input);
                    let mut has_local = false;
                    let mut has_host = false;
                    for id in ids.iter().flatten() {
                        match editor.clip_origin(id) {
                            Some(crate::editor::origins::ClipOrigin::LocalAudio)
                            | Some(crate::editor::origins::ClipOrigin::LocalMidi) => {
                                has_local = true
                            }
                            Some(_) => has_host = true,
                            None if editor.is_capture() => has_local = true,
                            None => {}
                        }
                    }
                    if ids.is_none() {
                        if command == "paste_timeline_clipboard" {
                            has_local = editor.has_local_clipboard();
                        } else if command == "has_timeline_clipboard" {
                            has_local = editor.has_local_clipboard();
                        }
                    }
                    if has_local && has_host {
                        state.borrow_mut().post(serde_json::json!({
                            "version": 1, "viewId": view_id, "id": id, "ok": false,
                            "errorKind": "transient",
                            "error": "mixed local and host clip selection; split the selection first"
                        }));
                        return;
                    }
                    if has_local {
                        let (sink, full) = {
                            let mut state = state.borrow_mut();
                            (state.sink.clone(), state.pending_full(id, false))
                        };
                        let outcome = if full {
                            Err("native pending request budget exceeded".into())
                        } else {
                            editor.enqueue(crate::editor::session::UiRequest {
                                id,
                                command: command.to_owned(),
                                args: input,
                                sink,
                                link: Some(link.clone()),
                            })
                        };
                        match outcome {
                            Ok(()) => {
                                state.borrow_mut().mark_pending(id, false);
                                return;
                            }
                            Err(error) => {
                                state.borrow_mut().post(serde_json::json!({
                                    "version": 1, "viewId": view_id, "id": id, "ok": false,
                                    "errorKind": crate::editor::classify_error(&error),
                                    "error": error,
                                }));
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
    let result = match request["command"].as_str() {
        // main.tsx awaits preferences before importing/mounting React. Do not put
        // that read behind session creation, PCM materialization, or inference.
        Some(command @ ("ui_kv_dump" | "get_ui_settings" | "get_log_settings")) =>
            Ok(crate::editor::commands::startup_settings(command).expect("startup settings command")),
        // 【为什么必须内联】启动探活发生在宿主重开工程的那一刻，而 `editor_session()`
        // 可能正在做模型加载 / actor 创建。探活只需要 owner 的原子读数，不能排在
        // 会话队列后面 —— 那正是 `get_runtime_info` 30 s 超时的来源。
        Some("plugin_ui_ready") => {
            if let Ok(owner)=state.borrow().link.owner(){owner.startup_stage(crate::startup::Stage::React);}
            crate::gui_log_line(&format!("React shell painted after {}ms", state.borrow().opened_at.elapsed().as_millis()));
            Ok(serde_json::json!({"ok":true}))
        }
        Some("plugin_health") => {
            let link = state.borrow().link.clone();
            // 路由状态与健康快照同源：一个回答「会话还在不在」，一个回答「编辑器有没有
            // 连上处理器」。用户报「界面空着」时，这两条要能同时看见。
            link.owner().map(|owner| {
                let mut snapshot = owner.health_snapshot();
                snapshot["editorRoute"] = serde_json::json!({
                    "state": link.route_state().as_str(),
                    "reason": link.route_failure(),
                });
                snapshot
            })
        }
        // ARA 绑定后补发 bootstrap：前端拿到新快照后更新 hostKind / 能力位。
        Some("get_plugin_bootstrap") => {
            let state = state.borrow();
            Ok(bootstrap_json(&state.link, &state.view_id))
        }
        // 【为什么也内联】状态栏在启动扇出里会问一次。它会创建会话、走 actor 队列；
        // 重开工程时那正是最慢的一段。这里只读 owner 的原子读数，返回同样的形状。
        Some("get_runtime_info") => {
            let link = state.borrow().link.clone();
            // 【为什么 `owner` 缺席也要给答案】这是状态栏的心跳命令。让它在"还没绑定/
            // 还没插到轨道上"时走通用路径，`editor_session()?` 会直接失败，前端就画一条
            // `Backend invoke failed: plugin:get_runtime_info` 的红条 —— 而用户其实只是
            // "插件还没开始工作"。降级答案与正常答案**同形**，前端不需要任何特判。
            let health = link.owner().ok().map(|owner| owner.health_snapshot());
            let clip_count = health
                .as_ref()
                .and_then(|health| health["clip_count"].as_u64())
                .unwrap_or(0);
            let capture = health
                .as_ref()
                .and_then(|health| health["host_kind"].as_str())
                == Some("capture");
            Ok(serde_json::json!({
                "ok": true,
                "device": if capture { "Host / Capture" } else { "Host / ARA" },
                "model_loaded": health
                    .as_ref()
                    .and_then(|health| health["model_available"].as_bool())
                    .unwrap_or(false),
                "audio_loaded": clip_count > 0,
                "has_synthesized": false,
                "is_playing": false,
                "playback_target": serde_json::Value::Null,
                "gpu_backend": "",
                "clip_count": clip_count,
            }))
        }
        // 【为什么这个也要内联】它每 250 ms 被轮询一次。会话尚未建立时（刚插上、还没有
        // 音频）走通用路径同样是 `editor_session()?` 失败 —— 于是状态栏每四分之一秒
        // 刷一条 `Backend invoke failed: plugin_plugin_get_apply_state`。
        Some("plugin_get_apply_state") => {
            let link = state.borrow().link.clone();
            // 【为什么读缓存而不是 `editor.state()`】这是 GUI 线程上的 4 Hz 轮询，
            // 而 `state()` 要取 `timeline` / `render_task` 与文档侧的多张表。actor 在
            // 某个命令里持着 `timeline` 锁、同时正在向 WebView 投递时，GUI 线程就卡在
            // 那把锁上；而 actor 的投递又需要 GUI 线程泵消息 —— 这是 ABBA，现场表现
            // 是状态栏红条 `BackendInvokeError: ... plugin_get_apply_state`。
            // 缓存由 actor 在每次命令收尾的 `emit_state` 里写入，读方只克隆一个 Arc。
            let payload = match link
                .owner()
                .ok()
                .and_then(|owner| owner.existing_editor_session())
            {
                Some(editor) => editor.apply_state(),
                // 与 `EditorSession::busy_apply_state()` 逐字段同形，只是"什么都没有"。
                None => crate::editor::session::EditorSession::busy_apply_state(),
            };
            Ok(payload)
        }
        Some("ping") => Ok(serde_json::json!({"ok":true,"mode":"plugin","view_id":view_id,
            "connected":state.borrow().link.owner().is_ok()})),
        Some("set_log_settings") => Ok(crate::editor::log_settings::set_log_settings(&request["args"])),
        // 【为什么也内联】复制是用户手势驱动的一次性动作，必须立刻落到原生
        // 剪贴板；排到 actor 队列后面会丢手势，Native WebView 也不再给权限。
        Some("write_clipboard_text") => {
            let result = crate::editor::commands::startup_clipboard_text(&request["args"]);
            Ok(result)
        }
        Some("log_frontend_error") => {
            log_frontend_error(&request["args"]);
            Ok(serde_json::Value::Null)
        }
        Some(command @ ("open_audio_dialog"|"open_audio_dialog_multi"))=>{
            let link=state.borrow().link.clone();( ||->Result<serde_json::Value,String>{
                let owner=link.owner()?;let document=owner.editor_document()?;let lease=link.authorize(&document)?;
                let host=owner.project_history_host().filter(|host|host.can_import_audio()).ok_or("host audio import is unavailable")?;
                let paths=host.pick_audio_paths(command=="open_audio_dialog_multi",&||link.authorize(&document).is_ok_and(|current|current==lease))?;
                Ok(if command=="open_audio_dialog_multi" {serde_json::json!({"ok":true,"canceled":paths.is_empty(),"paths":paths})}
                    else {serde_json::json!({"ok":true,"canceled":paths.is_empty(),"path":paths.first()})})
            })()
        },
        Some("pick_directory")=>{
            let (link,window)={let state=state.borrow();(state.link.clone(),state.window)};
            (||->Result<serde_json::Value,String>{
                let owner=link.owner()?;
                let identity=interaction_identity(&link)?;
                let editor=owner.editor_session()?;
                let path=crate::editor::browser_files::pick_directory(window)?;
                if !interaction_unchanged(&link,&identity) {return Err("folder picker editor lease changed".into());}
                match path {Some(path)=>Ok(serde_json::json!({"ok":true,"path":editor.grant_browser_directory(&path)?})),
                    None=>Ok(serde_json::json!({"ok":true,"canceled":true}))}
            })()
        },
        Some("import_audio_item")=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native import request budget exceeded".into());}
                let owner=link.owner()?;let document=owner.editor_document()?;let lease=link.authorize(&document)?;let editor=owner.editor_session()?;
                let input=&request["args"];let path=input["audioPath"].as_str().ok_or("audio path missing")?;
                // 【音频入口绝不接 MIDI】MIDI 扩展在这里被结构化拒绝 —— 不再落到
                // 宿主的 `source must be nonempty time-based audio, not MIDI`。
                if std::path::Path::new(path).extension().and_then(|ext| ext.to_str())
                    .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "mid" | "midi" | "smf"))
                {
                    return Err("midi_file_not_audio".into());
                }
                if input["mediaAudioStreamIndex"].as_u64().is_some_and(|index|index!=0) {return Err("specific container audio stream import is not supported yet".into());}
                let track=input["trackId"].as_str().map(|id|editor.host_track_id(id)).transpose()?;
                let allowed=||link.authorize(&document).is_ok_and(|current|current==lease);
                let host=owner.project_history_host().ok_or("import project history missing")?;
                // 【三态语义：字段缺失 = "宿主决定"，null = "显式新建"】
                //
                // 协议的三层曾经各说各话：前端把 `null` 当"交给插件决定（=当前轨）"，
                // `invoke` 原样透传，而这里把"字段存在且为 null"读成**新建一条宿主轨**。
                // 于是"文件 → 导入音频"这个最普通的动作在 ARA 里每次都建一条 REAPER 轨，
                // 而那条轨没有被本实例采纳 ⇒ 它的 item 永远进不了清单 ⇒ 导入的 clip 停在
                // "等宿主音频"，时间线上还凭空多出一行没有 region 的 sequence。
                //
                // 现在 `null` 只有一个意思（显式新建），"未指定"用**字段缺失**表达 ——
                // 两个后端（这里与独立 App 的 `import_audio_item`）口径一致。
                let new_track=input["trackId"].is_null()&&input.as_object().is_some_and(|object|object.contains_key("trackId"));
                let requested=if new_track { "new" } else { track.as_deref().unwrap_or("none") }.to_owned();
                let existing=if new_track {None} else {Some(owner.audio_import_target(track.as_deref(),&allowed)?)};
                state.borrow_mut().undo_document=Some(Arc::downgrade(&document));
                // 【RAII：undo 组必须与宿主写入同生共死】见 `UndoRequestGuard` 的说明 ——
                // 中间那条路径上 `?` 满地都是，漏一次收尾就让宿主 undo 块永久开着，
                // 而 `HostUndo::pending` 恒真会把自动合成一起挂起。
                let _undo = crate::host::undo::UndoRequestGuard::begin(
                    &document.host_undo,&view_id,id,true,true,false,&host,&allowed)?;
                // 【顺序】守卫在 `_undo` **之后**进入：Drop 逆序，于是宿主调用先结束、
                // undo 组后关闭 —— 宿主写入期间那个组必须仍然开着。
                // 【守卫的作用域就是**宿主写入**的作用域】它必须覆盖 `create_audio_track` 与
                // `import_audio`（两者都会让宿主**同步**回调 ARA：`beginEditing` /
                // `endEditing`）。没有这一层，那次回调会去等准备 worker —— 现场就是在这里
                // 挂起（`AppHangB1`）。
                //
                // 【为什么它必须在这里**结束**】峰值构建是**新的一次**宿主调用：REAPER 把
                // 峰值作业排进它自己的空闲期，在回调里请求它等于把这一轮空闲用掉 ——
                // 那正是"导入后没有波形、要切窗口才出现"的成因（见 `host/reaper/media.rs`
                // 的 `kick_peaks`）。所以 `let (created, imported) = {…}` 这个块就是守卫的
                // 全部范围，块一结束就踢峰值。
                let (mut created, imported) = {
                    let _call = crate::host::HostCallGuard::enter("import_item");
                    let created=if new_track {Some(host.create_audio_track(std::path::Path::new(path).file_stem().and_then(|name|name.to_str()).unwrap_or("Imported audio"),None,&allowed)?)} else {None};
                    // 【I-P1：新建轨必须在**同一次请求里**进入本实例作用域】
                    //
                    // `create_audio_track` 把新轨插在锚点之后 —— 那是本轨的**兄弟**，而清单
                    // 的枚举范围是"本轨 + folder 后代 + 已采纳"（`ui_folder_tracks`）。不登记，
                    // 它下一轮就会被枚举漏掉：宿主里真实存在、插件里**构造上**永远看不到，
                    // 于是这条导入的 clip 停在 `state=absent`，而 ARA 侧那条空 region
                    // sequence 反而被画成一行轨。这正是"导入后多出一条轨、重载才恢复"。
                    if let Some(track)=&created {document.adopt_track(track.target.inventory_guid());}
                    let imported=(||->Result<String,String>{
                        let target=existing.as_ref().or_else(||created.as_ref().map(|track|&track.target)).ok_or("import target missing")?;
                        target.import_audio(path,input["startSec"].as_f64().unwrap_or_else(||owner.clock.get().map(|clock|clock.read().0).unwrap_or(0.)),&allowed)
                    })();
                    (created, imported)
                };
                // 守卫已经退出：从这里开始是**新的**一次宿主调用。
                //
                // 【为什么在错误分支之前】成功才需要建峰值；失败时 item 已经被
                // `CreatedItem::drop` 删掉，再按 GUID 去踢只会白跑一趟。
                if let Ok(item)=&imported {
                    let target=existing.as_ref().or_else(||created.as_ref().map(|track|&track.target));
                    if let Some(target)=target {
                        if let Err(error)=target.kick_peaks(item,&allowed) {
                            log::warn!("[import] peaks guid={item} failed: {error}");
                        }
                    }
                }
                let (imported,landed)=match imported {
                    Ok(item)=>{
                        let landed=created.as_ref().map(|track|track.target.inventory_guid().to_owned())
                            .or_else(||track.clone());
                        if let Some(track)=&mut created {track.commit();}
                        (item,landed)
                    }
                    Err(error)=>{
                        // 【采纳记录必须与宿主轨同生共死】`CreatedTrack::drop` 只在"仍为空
                        // 且只含自己新增的 FX"时才删轨；判据不成立时（宿主已经塞进半条
                        // item、或轨道句柄验证失败）轨道会**留下**。那就更不能把它留在
                        // 采纳表里 —— 下一轮枚举到它，时间线上又是一条凭空多出来的空轨。
                        if let Some(track)=&created {document.unadopt_track(track.target.inventory_guid());}
                        return Err(error);
                    }
                };
                // 【为什么这一行单独记】`[import] state=…` 那一行只能回答"判据是什么"，
                // 回答不了"这次导入**落到**哪条轨"。三态 + 落点 + item GUID 才是一条完整
                // 的证据链（与回执那行按 item 关联）。
                log::info!(
                    "[import] requested={} track={} item={}",
                    requested,
                    landed.as_deref().unwrap_or("-"),
                    imported,
                );
                // 【登记待定导入】宿主已经交回 item GUID —— 这就是"成功"的全部证据。
                // 从这里到"ARA 认领它"之间的那几百毫秒不该由回执来等（见
                // `PendingImport` 的说明）；账本在每一轮 ARA 发布与清单刷新时对账。
                document.begin_pending_import(crate::render::document::PendingImport {
                    item: imported.clone(),
                    source_path: path.to_owned(),
                    landed_track: landed.clone(),
                    requested_at: std::time::Instant::now(),
                    rounds: 0,
                    stall_reported: false,
                });
                log::info!(
                    "[import] pending item={} track={} source={} (requested={})",
                    imported,
                    landed.as_deref().unwrap_or("-"),
                    path,
                    requested,
                );
                owner.refresh_host_transport();editor.notify_timeline();
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(HostReply {editor,document:Arc::downgrade(&document),lease,until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:None,imported:Some(imported),geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 提交一次 MIDI 编辑并写回宿主 take。
        //
        // 【为什么在视图层】写回必须走宿主线程与 host_undo block；actor 线程
        // 只有时间线模型，拿不到 take 指针。与 replace_midi_host_take 同一条路。
        // 【为什么先读宿主再 apply】宿主可能在编辑器打开期间被用户改过；以宿主
        // 当前内容为 base，用 patch 的 expectedHash 做 CAS，冲突时拒绝而不是覆盖。
        // 音高来源：读宿主 -> 按请求改来源/静音其余音符 -> 写回 -> 更新会话状态。
        //
        // 【为什么在 GUI 层】keepIndices 要把其余音符的 mute flags 写回宿主；actor
        // 线程没有 take 指针。旧实现只在 actor 里改时间线，宿主下一次清单刷新就把
        // 它覆盖掉 —— 用户看到“开关是开的，派生线却没有”。
        Some("set_midi_pitch_source")=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native pitch source request budget exceeded".into());}
                let owner=link.owner()?;
                let document=owner.editor_document().ok();
                let editor=owner.editor_session()?;
                let lease=document.as_ref().map(|document|link.authorize(document)).transpose()?;
                let allowed=||match (&document,&lease){
                    (Some(document),Some(lease))=>link.authorize(document).is_ok_and(|current|current==*lease),
                    _=>!owner.is_closed(),
                };
                let request: hifishifter_kernel::state::MidiPitchSourceRequest =
                    serde_json::from_value(request["args"].clone())
                        .map_err(|error|format!("invalid pitch source request: {error}"))?;
                let clip_id=request.clip_id.clone();
                let take_id=request.take_id.clone();
                let update=request.clone().into_update();
                let _=editor.refresh_host_midi_workspace(&owner);
                let target=match editor.clip_origin(&clip_id){
                    Some(crate::editor::origins::ClipOrigin::HostAudio)=>return Err("clip is not a MIDI clip".into()),
                    Some(crate::editor::origins::ClipOrigin::HostMidi)=>editor.host_midi_write_target(&clip_id)?,
                    _=>{
                        let bare=clip_id.strip_prefix(&editor.namespace).unwrap_or(&clip_id);
                        owner.host_edit_target(bare)?
                    }
                };
                editor.note_edit_origin(crate::editor::session::EditOrigin::Host);
                let host_snapshot=target.read_midi_take(&allowed)?.ok_or("host MIDI take is unavailable")?;
                let mut base=host_snapshot.data.clone();
                let (current_source,current_preview)={
                    let index=editor.ui_index();
                    let clip=index.clip(&clip_id).ok_or("clip_not_found")?;
                    (clip.midi_pitch_source,clip.midi_preview)
                };
                base.pitch_source=current_source;
                if let Some(preview)=current_preview{base.preview=preview;}
                if let Some(expected)=update.expected_content_hash.as_deref().filter(|hash|!hash.is_empty()){
                    if base.content_hash!=expected{
                        return Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(serde_json::json!({"ok":false,"error":"midi_pitch_source_stale"})),jump:None,imported:None,geometry:None,split:None,media:None,action:None});
                    }
                }
                let mut next=base.clone();
                if let Some(enabled)=update.enabled{next.pitch_source.enabled=enabled;}
                if let Some(options)=update.options{next.pitch_source.options=options;}
                if let Some(keep)=update.keep_indices.as_deref(){
                    if keep.iter().any(|index|*index>=next.notes.len()){
                        return Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(serde_json::json!({"ok":false,"error":"midi_pitch_source_invalid_index"})),jump:None,imported:None,geometry:None,split:None,media:None,action:None});
                    }
                    let keep:std::collections::BTreeSet<usize>=keep.iter().copied().collect();
                    for (index,note) in next.notes.iter_mut().enumerate(){note.muted = !keep.contains(&index);}
                }
                next.normalize();
                next.refresh_hash();
                let needs_write=update.keep_indices.is_some();
                /*
                 * 同上：兜底读取（`NotesOnly`）下这张表里有多少控制器我们并不知道，
                 * 整表写回会把它们删掉。只有"保留这几枚音符"这条需要落盘的命令
                 * 受影响 —— 纯会话内的开关不受它约束。
                 */
                if needs_write && host_snapshot.read_path.write_is_lossy() {
                    return Err("midi_take_read_degraded".into());
                }
                let host=owner.project_history_host().ok_or("host project history missing")?;
                if needs_write {
                    if let Some(document)=&document {
                        state.borrow_mut().undo_document=Some(Arc::downgrade(document));
                        document.host_undo.begin_request(&view_id,id,true,true,false,&host,&allowed)?;
                    }
                    let non_ara_undo=if document.is_none(){Some(host.begin_project_undo(&allowed,None,false)?)}else{None};
                    let result=target.write_midi_take(&next,&allowed);
                    if let Some(document)=&document {document.host_undo.finish_request(&view_id,id);}
                    drop(non_ara_undo);
                    result?;
                    if document.is_some(){
                        owner.refresh_ui_inventory();
                        let _=editor.refresh_host_midi_workspace(&owner);
                        if let Some(document)=&document{document.note_presentation_changed();}
                    } else {let _=editor.refresh_host_midi_workspace(&owner);}
                }
                // 会话时间线也要更新：投影里的 pitch_source 不是宿主内容，下一次
                // get_midi_take 必须看到它。走同一条 actor 命令，避免第二条状态写路径。
                editor.enqueue(crate::editor::session::UiRequest {
                    id,
                    command:"set_midi_pitch_source".into(),
                    args:serde_json::json!({
                        "clipId":clip_id,
                        "takeId":take_id,
                        "update":{"enabled":update.enabled,"options":update.options},
                        "keepIndices":update.keep_indices,
                        "expectedContentHash":update.expected_content_hash,
                        "hostApplied":true,
                    }),
                    sink,
                    link:Some(link.clone()),
                })?;
                owner.refresh_host_transport();editor.notify_timeline();
                Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(serde_json::json!({"ok":true})),jump:None,imported:None,geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        Some("edit_midi_take")=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native MIDI edit request budget exceeded".into());}
                let owner=link.owner()?;
                let document=owner.editor_document().ok();
                let editor=owner.editor_session()?;
                let lease=document.as_ref().map(|document|link.authorize(document)).transpose()?;
                let allowed=||match (&document,&lease){
                    (Some(document),Some(lease))=>link.authorize(document).is_ok_and(|current|current==*lease),
                    _=>!owner.is_closed(),
                };
                if owner.project_history_host().is_none_or(|host| !host.capabilities_for(host.placement()).midi_write) {
                    return Err("host MIDI write is unavailable".into());
                }
                let clip_id=request["args"]["clipId"].as_str().ok_or("clipId missing")?;
                let take_id=request["args"]["takeId"].as_str();
                let patch: hifishifter_kernel::midi_edit::MidiEditPatch =
                    serde_json::from_value(request["args"]["patch"].clone())
                        .map_err(|error| format!("invalid_patch: {error}"))?;
                let (base_role, resolved_take) = {
                    let index = editor.ui_index();
                    let clip = index.clip(clip_id).ok_or("clip_not_found")?;
                    if let Some(wanted) = take_id {
                        if clip.active_take_id.as_deref() != Some(wanted) {
                            return Err("MIDI editing is limited to the active take of a host item".into());
                        }
                    }
                    let take = take_id
                        .map(str::to_owned)
                        .or_else(|| clip.active_take_id.clone())
                        .unwrap_or_default();
                    (
                        clip.midi_preview
                            .map(|preview| (clip.midi_pitch_source, preview)),
                        take,
                    )
                };
                // 非 ARA 没有文档：target 来自 HostMidiWorkspace；ARA 仍走清单里的
                // 唯一 host_edit_target。命令层不再自己 strip_prefix。
                let _ = editor.refresh_host_midi_workspace(&owner);
                let target=match editor.clip_origin(clip_id){
                    Some(crate::editor::origins::ClipOrigin::HostAudio)=>return Err("clip is not a MIDI clip".into()),
                    Some(crate::editor::origins::ClipOrigin::HostMidi)=>editor.host_midi_write_target(clip_id)?,
                    _=>{
                        let bare=clip_id.strip_prefix(&editor.namespace).unwrap_or(clip_id);
                        owner.host_edit_target(bare)?
                    }
                };
                editor.note_edit_origin(crate::editor::session::EditOrigin::Host);
                let host_snapshot=target.read_midi_take(&allowed)?.ok_or("host MIDI take is unavailable")?;
                let mut base=host_snapshot.data.clone();
                if let Some((source,preview))=base_role {
                    base.pitch_source=source;
                    base.preview=preview;
                }
                /*
                 * 【兜底读取不许写回】`NotesOnly` 意味着 CC / PB / SysEx / Meta
                 * 一条都没读到。此时整表写回会把用户在这些 lane 上的内容删掉 ——
                 * 宁可不编辑，也不能静默毁掉看不见的数据。
                 */
                if host_snapshot.read_path.write_is_lossy() {
                    return Err("midi_take_read_degraded".into());
                }
                let failure_value = |error: String| {
                    let mut fresh = base.clone();
                    fresh.normalize();
                    fresh.refresh_hash();
                    let round_trip = host_snapshot.read_path.expression_round_trip();
                    let snapshot = hifishifter_kernel::state::MidiTakeSnapshot {
                        clip_id: clip_id.to_owned(),
                        take_id: resolved_take.clone(),
                        pitch_source: fresh.pitch_source,
                        pitch_source_notes: fresh.pitch_source_notes().unwrap_or_default(),
                        content_hash: fresh.content_hash.clone(),
                        expression_round_trip: round_trip,
                        data: fresh,
                    };
                    serde_json::json!({
                        "ok": false,
                        "error": error,
                        "snapshot": snapshot,
                    })
                };
                let mut next = match hifishifter_kernel::midi_edit::apply_patch(&base, &patch) {
                    Ok(next) => next,
                    Err(error) => {
                        let value = failure_value(error);
                        return Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(value),jump:None,imported:None,geometry:None,split:None,media:None,action:None});
                    }
                };
                if let Some((source,preview))=base_role {
                    next.pitch_source=source;
                    next.preview=preview;
                }
                next.refresh_hash();
                let host=owner.project_history_host().ok_or("host project history missing")?;
                if let Some(document)=&document {
                    state.borrow_mut().undo_document=Some(Arc::downgrade(document));
                    document.host_undo.begin_request(&view_id,id,true,true,false,&host,&allowed)?;
                }
                let non_ara_undo=if document.is_none(){Some(host.begin_project_undo(&allowed,None,false)?)}else{None};
                let result=target.write_midi_take(&next,&allowed);
                if let Some(document)=&document {document.host_undo.finish_request(&view_id,id);}
                drop(non_ara_undo);
                result?;
                let readback=target.read_midi_take(&allowed)?.ok_or("host MIDI take is unavailable after write")?;
                let mut data=readback.data.clone();
                if let Some((source,preview))=base_role { data.pitch_source=source; data.preview=preview; }
                data.normalize();
                data.refresh_hash();
                let content_hash=data.content_hash.clone();
                let round_trip=readback.read_path.expression_round_trip();
                if document.is_some(){
                    owner.refresh_ui_inventory();
                    if let Some(document)=&document {document.note_presentation_changed();}
                } else {
                    let _ = editor.refresh_host_midi_workspace(&owner);
                }
                owner.refresh_host_transport();editor.notify_timeline();
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                let value=serde_json::json!({
                    "ok": true,
                    "data": data,
                    "contentHash": content_hash,
                    "expressionRoundTrip": round_trip,
                });
                Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(value),jump:None,imported:None,geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 新建空白宿主 MIDI item（编辑器空状态 / 文件菜单）。
        Some("create_midi_item")=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native MIDI create request budget exceeded".into());}
                let owner=link.owner()?;
                let document=owner.editor_document().ok();
                let editor=owner.editor_session()?;
                let lease=document.as_ref().map(|document|link.authorize(document)).transpose()?;
                let allowed=||match (&document,&lease){
                    (Some(document),Some(lease))=>link.authorize(document).is_ok_and(|current|current==*lease),
                    _=>!owner.is_closed(),
                };
                let host=owner.project_history_host().ok_or("host project history missing")?;
                if !host.capabilities_for(host.placement()).midi_create {return Err("host MIDI item creation is unavailable".into());}
                if document.is_none(){let _=editor.refresh_host_midi_workspace(&owner);}
                let requested_track=request["args"]["trackId"].as_str().map(str::to_owned).or_else(||{
                    editor.ui_index().selected_track_id.clone()
                });
                let track_id=match requested_track{Some(id)=>editor.host_track_id(&id)?,None=>return Err("MIDI target track missing".into())};
                let start_sec=request["args"]["startSec"].as_f64().unwrap_or(0.0);
                let length_sec=request["args"]["lengthSec"].as_f64().unwrap_or(4.0).clamp(0.01,86_400.0);
                let name=request["args"]["name"].as_str().unwrap_or("MIDI").to_owned();
                let pitch_source=request["args"]["pitchSource"].as_bool().unwrap_or(false)
                    .then(hifishifter_kernel::midi_take::PitchSourceOptions::default);
                let init=request["args"].get("init").cloned().filter(|value|!value.is_null());
                let (init_notes,init_expression)=match init{
                    None=>(Vec::new(),Vec::new()),
                    Some(init)=>{
                        let notes=serde_json::from_value::<Vec<hifishifter_kernel::midi_import::MidiNoteEvent>>(
                            init.get("notes").cloned().unwrap_or_else(||serde_json::json!([])),
                        ).map_err(|error|format!("invalid midi init notes: {error}"))?;
                        let expression=serde_json::from_value::<Vec<hifishifter_kernel::midi_take::MidiExpressionEvent>>(
                            init.get("expression").cloned().unwrap_or_else(||serde_json::json!([])),
                        ).map_err(|error|format!("invalid midi init expression: {error}"))?;
                        (notes,expression)
                    }
                };
                let mut data=hifishifter_kernel::midi_take::MidiTakeData::new_midi_take(init_notes,length_sec,name.clone());
                data.expression=init_expression;
                data.normalize();
                data.pitch_source=pitch_source.map_or_else(Default::default,hifishifter_kernel::midi_take::PitchSourceState::enabled_with);
                data.preview.enabled=pitch_source.is_none();
                data.refresh_hash();
                let target=if document.is_some(){
                    editor.host_track(&track_id).map(|track|track.target).ok_or("MIDI target track not in host inventory")?
                }else{
                    editor.host_midi_track_target(&track_id).ok_or("MIDI target track not in host inventory")?
                };
                if let Some(document)=&document {
                    state.borrow_mut().undo_document=Some(Arc::downgrade(document));
                    document.host_undo.begin_request(&view_id,id,true,true,false,&host,&allowed)?;
                }
                let non_ara_undo=if document.is_none(){Some(host.begin_project_undo(&allowed,None,false)?)}else{None};
                let result=target.create_midi_item(start_sec,length_sec,&data,&name,&allowed);
                if let Some(document)=&document {document.host_undo.finish_request(&view_id,id);}
                drop(non_ara_undo);
                let guid=result?;
                if let Some(source)=pitch_source{
                    editor.seed_midi_pitch_source(&guid,hifishifter_kernel::midi_take::PitchSourceState::enabled_with(source));
                }
                if document.is_some(){
                    owner.refresh_ui_inventory();
                    let _=editor.refresh_host_midi_workspace(&owner);
                    if let Some(document)=&document{document.note_presentation_changed();}
                }
                else {let _=editor.refresh_host_midi_workspace(&owner);}
                owner.refresh_host_transport();editor.notify_timeline();
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:None,imported:Some(guid),geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 把音高来源烘焙成独立宿主 MIDI item。一个请求 = 一个 undo block。
        Some("bake_midi_pitch_source")=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native pitch source bake request budget exceeded".into());}
                let owner=link.owner()?;
                let document=owner.editor_document().ok();
                let editor=owner.editor_session()?;
                let lease=document.as_ref().map(|document|link.authorize(document)).transpose()?;
                let allowed=||match (&document,&lease){
                    (Some(document),Some(lease))=>link.authorize(document).is_ok_and(|current|current==*lease),
                    _=>!owner.is_closed(),
                };
                let host=owner.project_history_host().ok_or("host project history missing")?;
                if !host.capabilities_for(host.placement()).midi_create {return Err("host MIDI item creation is unavailable".into());}
                if document.is_none(){let _=editor.refresh_host_midi_workspace(&owner);}
                let request:hifishifter_kernel::state::BakePitchSourceRequest=serde_json::from_value(request["args"].clone()).map_err(|error|format!("invalid bake request: {error}"))?;
                let source_clip=request.source_clip_id.clone();
                let source_target=if document.is_some(){
                    let bare=source_clip.strip_prefix(&editor.namespace).unwrap_or(&source_clip);
                    owner.host_edit_target(bare)?
                }else{
                    editor.host_midi_target(&source_clip).map(|target|target.target).ok_or("host MIDI target unavailable")?
                };
                let source_start=source_target.geometry.start_sec;
                let source_len=source_target.geometry.duration_sec.max(0.1);
                let snapshot=source_target.read_midi_take(&allowed)?.ok_or("host MIDI take is unavailable")?;
                let source=snapshot.data.clone();
                if !source.pitch_source.enabled{return Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(serde_json::json!({"ok":false,"error":"midi_pitch_source_missing"})),jump:None,imported:None,geometry:None,split:None,media:None,action:None});}
                if !request.expected_content_hash.is_empty() && source.content_hash!=request.expected_content_hash{
                    return Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(serde_json::json!({"ok":false,"error":"midi_pitch_source_stale"})),jump:None,imported:None,geometry:None,split:None,media:None,action:None});
                }
                let derived=source.flatten_with(source.pitch_source.options);
                if derived.is_empty(){return Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(serde_json::json!({"ok":false,"error":"midi_pitch_source_empty"})),jump:None,imported:None,geometry:None,split:None,media:None,action:None});}
                let name=request.name.clone().filter(|name|!name.trim().is_empty()).unwrap_or_else(||"Pitch Source".to_owned());
                let mut baked=hifishifter_kernel::midi_take::MidiTakeData::new_midi_take(derived,source.length_sec.max(0.1),name.clone());
                baked.pitch_source=hifishifter_kernel::midi_take::PitchSourceState::enabled_with(source.pitch_source.options);
                baked.preview.enabled=false;
                baked.refresh_hash();
                let source_track_id=editor.ui_index().clip(&source_clip).map(|clip|clip.track_id.clone()).ok_or("clip_not_found")?;
                let source_track_bare=source_track_id.strip_prefix(&editor.namespace).unwrap_or(&source_track_id).to_owned();
                let track_target=if document.is_some(){
                    editor.host_track(&source_track_bare).map(|track|track.target)
                }else{editor.host_midi_track_target(&source_track_id)};
                let track_target=track_target.ok_or("MIDI target track not in host inventory")?;
                let order=if document.is_some(){
                    editor.host_track(&source_track_bare).map(|track|track.order)
                }else{None};
                if let Some(document)=&document {
                    state.borrow_mut().undo_document=Some(Arc::downgrade(document));
                    document.host_undo.begin_request(&view_id,id,true,true,false,&host,&allowed)?;
                }
                let non_ara_undo=if document.is_none(){Some(host.begin_project_undo(&allowed,None,false)?)}else{None};
                let result=(||->Result<String,String>{
                    match request.target{
                        hifishifter_kernel::state::BakeTarget::SameTrack=>track_target.create_midi_item(source_start,source_len,&baked,&name,&allowed),
                        target=>{
                            let anchor=match (target,order){
                                (hifishifter_kernel::state::BakeTarget::NewTrackAbove,Some(order))=>Some(order.saturating_sub(1)),
                                (hifishifter_kernel::state::BakeTarget::NewTrackBelow,Some(order))=>Some(order),
                                _=>None,
                            };
                            let mut created=host.create_audio_track(&name,anchor,&allowed)?;
                            let item=created.target.create_midi_item(source_start,source_len,&baked,&name,&allowed);
                            match item{Ok(guid)=>{created.commit();Ok(guid)},Err(error)=>Err(error)}
                        }
                    }
                })();
                if let Some(document)=&document {document.host_undo.finish_request(&view_id,id);}
                drop(non_ara_undo);
                let created=result?;
                if document.is_some(){owner.refresh_ui_inventory();if let Some(document)=&document{document.note_presentation_changed();}}
                else {let _=editor.refresh_host_midi_workspace(&owner);}
                owner.refresh_host_transport();editor.notify_timeline();
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(serde_json::json!({"ok":true,"createdClipId":format!("ara-item-{created}")})),jump:None,imported:Some(created),geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 按原始 MIDI 文件的轨道拆分：源 item 删除，N 条宿主 MIDI item 在原轨/下方轨道重建。
        Some("split_midi_clip_tracks")=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native MIDI split request budget exceeded".into());}
                let owner=link.owner()?;
                let document=owner.editor_document().ok();
                let editor=owner.editor_session()?;
                let lease=document.as_ref().map(|document|link.authorize(document)).transpose()?;
                let allowed=||match (&document,&lease){
                    (Some(document),Some(lease))=>link.authorize(document).is_ok_and(|current|current==*lease),
                    _=>!owner.is_closed(),
                };
                let host=owner.project_history_host().ok_or("host project history missing")?;
                if !host.capabilities_for(host.placement()).midi_create {return Err("host MIDI item creation is unavailable".into());}
                if document.is_none(){let _=editor.refresh_host_midi_workspace(&owner);}
                let clip_id=request["args"]["clipId"].as_str().ok_or("clipId missing")?;
                let source_target=if document.is_some(){
                    let bare=clip_id.strip_prefix(&editor.namespace).unwrap_or(clip_id);
                    owner.host_edit_target(bare)?
                }else{
                    editor.host_midi_target(clip_id).map(|target|target.target).ok_or("host MIDI target unavailable")?
                };
                let snapshot=source_target.read_midi_take(&allowed)?.ok_or("host MIDI take is unavailable")?;
                let source=snapshot.data.clone();
                if source.source_path.trim().is_empty(){return Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(serde_json::json!({"ok":false,"error":"midi_split_source_missing"})),jump:None,imported:None,geometry:None,split:None,media:None,action:None});}
                let fallback_bpm=editor.ui_index().bpm;
                let parsed=hifishifter_kernel::midi_import::parse_midi_file(std::path::Path::new(&source.source_path),Some(fallback_bpm))?;
                let indices:Vec<usize>=request["args"]["trackIndices"].as_array().map(|values|values.iter().filter_map(|value|value.as_u64().map(|value|value as usize)).collect()).unwrap_or_default();
                let indices:Vec<usize>=if indices.is_empty(){(0..parsed.track_data.len()).collect()}else{indices.into_iter().filter(|index|*index<parsed.track_data.len()).collect()};
                if indices.is_empty(){return Err("no_notes_in_track".into());}
                let source_start=source_target.geometry.start_sec;
                let source_track_id=editor.ui_index().clip(clip_id).map(|clip|clip.track_id.clone()).ok_or("clip_not_found")?;
                let source_track_bare=source_track_id.strip_prefix(&editor.namespace).unwrap_or(&source_track_id).to_owned();
                let source_track=if document.is_some(){
                    editor.host_track(&source_track_bare).map(|track|track.target)
                }else{editor.host_midi_track_target(&source_track_id)};
                let source_track=source_track.ok_or("MIDI target track not in host inventory")?;
                if let Some(document)=&document {
                    state.borrow_mut().undo_document=Some(Arc::downgrade(document));
                    document.host_undo.begin_request(&view_id,id,true,true,false,&host,&allowed)?;
                }
                let non_ara_undo=if document.is_none(){Some(host.begin_project_undo(&allowed,None,false)?)}else{None};
                let result=(||->Result<Vec<String>,String>{
                    let mut created=Vec::new();
                    let current=source_track;
                    for (position,index) in indices.iter().enumerate(){
                        let mut data=parsed.track_data.get(*index).cloned().ok_or("MIDI track missing")?;
                        if data.notes.is_empty(){continue;}
                        data.pitch_source=source.pitch_source;
                        data.preview.enabled = !source.pitch_source.enabled;
                        let label=if data.name.trim().is_empty(){format!("{} {}",clip_id,"MIDI")}else{format!("{} - {}",clip_id,data.name)};
                        if position>0{
                            let mut track=host.create_audio_track(&label,None,&allowed)?;
                            let guid=track.target.create_midi_item(source_start,data.effective_length_sec().max(0.1),&data,&label,&allowed)?;
                            track.commit();
                            created.push(guid);
                        }else{
                            created.push(current.create_midi_item(source_start,data.effective_length_sec().max(0.1),&data,&label,&allowed)?);
                        }
                    }
                    if created.is_empty(){return Err("no_notes_in_track".into());}
                    source_target.delete_item(&allowed)?;
                    Ok(created)
                })();
                if let Some(document)=&document {document.host_undo.finish_request(&view_id,id);}
                drop(non_ara_undo);
                let created=result?;
                if document.is_some(){owner.refresh_ui_inventory();if let Some(document)=&document{document.note_presentation_changed();}}
                else {let _=editor.refresh_host_midi_workspace(&owner);}
                owner.refresh_host_transport();editor.notify_timeline();
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:Some(serde_json::json!({"ok":true,"created":created.len()})),jump:None,imported:None,geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 在宿主自己的 MIDI 编辑器里打开这条 item（逃生口）。
        //
        // 【为什么不需要 undo / 刷新】这条命令不写工程数据：它只把用户送到宿主那个
        // 能编 MPE / articulation / item 级量化的界面。宿主改完之后由常规清单轮询
        // 把新音符带回来，因此这里既不 checkpoint 也不 enqueue get_timeline_state。
        Some("open_host_midi_editor")=>{
            // 这条命令不产生新的时间线快照，因此不需要 sink（其余 MIDI 命令会 enqueue）。
            let (link,full)={let mut state=state.borrow_mut();(state.link.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native MIDI open request budget exceeded".into());}
                let owner=link.owner()?;let document=owner.editor_document()?;let lease=link.authorize(&document)?;
                let editor=owner.editor_session()?;
                let allowed=||link.authorize(&document).is_ok_and(|current|current==lease);
                if owner.project_history_host().is_none_or(|host| !host.capabilities_for(host.placement()).midi_read) {
                    return Err("host MIDI is unavailable".into());
                }
                let clip_id=request["args"]["clipId"].as_str().ok_or("clipId missing")?;
                let bare=clip_id.strip_prefix(&editor.namespace).unwrap_or(clip_id);
                let target=if editor.clip_origin(clip_id)==Some(crate::editor::origins::ClipOrigin::HostMidi){
                    editor.host_midi_target(clip_id).ok_or("host MIDI target unavailable")?.target
                }else{
                    owner.host_edit_target(bare)?
                };
                target.open_host_midi_editor(&allowed)?;
                Ok(HostReply {editor,document:Arc::downgrade(&document),lease,until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:None,imported:None,geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 替换已有宿主 MIDI take 的内容。目标 take 由同一 ARA/item 绑定认领，
        // 不接受前端传来的地址，也不按 clip 名字搜索。
        Some("replace_midi_host_take")=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native MIDI replace request budget exceeded".into());}
                let owner=link.owner()?;let document=owner.editor_document()?;let lease=link.authorize(&document)?;
                let editor=owner.editor_session()?;
                let allowed=||link.authorize(&document).is_ok_and(|current|current==lease);
                if owner.project_history_host().is_none_or(|host| !host.capabilities_for(host.placement()).midi_write) {
                    return Err("host MIDI write is unavailable".into());
                }
                let clip_id=request["args"]["clipId"].as_str().ok_or("clipId missing")?;
                let midi_path=request["args"]["midiPath"].as_str().unwrap_or_default();
                let clipboard_guid=request["args"]["clipboardGuid"].as_str().unwrap_or_default();
                // 宿主线程：BPM 从已发布索引读（见 `close_track_gaps`）。
                let fallback_bpm=editor.ui_index().bpm;
                let parsed=if !midi_path.is_empty() {
                    hifishifter_kernel::midi_import::parse_midi_file(std::path::Path::new(midi_path),Some(fallback_bpm))?
                } else if !clipboard_guid.is_empty() {
                    let bytes=editor.clipboard_midi_payload(clipboard_guid).ok_or("MIDI clipboard payload missing")?;
                    hifishifter_kernel::midi_import::parse_midi_bytes(&bytes,Some(fallback_bpm))?
                } else {return Err("MIDI path missing".into());};
                let index=request["args"]["trackIndices"].as_array().and_then(|values|values.first()).and_then(|v|v.as_u64()).unwrap_or(0) as usize;
                let mut data=parsed.track_data.get(index).cloned().ok_or("MIDI track missing")?;
                // 与 `import_midi_as_host_take` 同一口径：替换素材时音符时间轴同样按
                // 对话框选的 BPM 模式缩放（此前完全忽略，替换后节奏与新建时不一致）。
                let import_as_project=request["args"]["importBpmAsProject"].as_bool().unwrap_or(false);
                let target_bpm=match request["args"]["noteBpmMode"].as_str().unwrap_or("midi"){
                    "project" if !import_as_project=>Some(fallback_bpm),
                    "specified"=>request["args"]["specifiedBpm"].as_f64().filter(|bpm|bpm.is_finite()&&*bpm>0.0),
                    _=>None,
                };
                if let Some(target)=target_bpm{
                    let scale=parsed.initial_bpm/target;
                    if scale.is_finite()&&scale>0.0{data.scale_time(scale);}
                }
                if request["args"]["closeLeadingGap"].as_bool().unwrap_or(false){data.trim_leading_silence();}
                let bare=clip_id.strip_prefix(&editor.namespace).unwrap_or(clip_id);
                let target=owner.host_edit_target(bare)?;
                state.borrow_mut().undo_document=Some(Arc::downgrade(&document));
                document.host_undo.begin_request(&view_id,id,true,true,false,&owner.project_history_host().ok_or("host project history missing")?,&allowed)?;
                let result=target.write_midi_take(&data,&allowed);
                document.host_undo.finish_request(&view_id,id);result?;
                editor.note_edit_origin(crate::editor::session::EditOrigin::Host);
                owner.refresh_host_transport();editor.notify_timeline();
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(HostReply {editor,document:Arc::downgrade(&document),lease,until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:None,imported:None,geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 把 MIDI 文件建成**宿主** MIDI item（REAPER 原生）。ARA-only 宿主没有
        // MIDI 对象，能力位会先把它挡在 UI 外；这里再守一次，避免脚本调用绕过。
        Some("import_midi_as_host_take")=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native MIDI import request budget exceeded".into());}
                let owner=link.owner()?;
                let document=owner.editor_document().ok();
                let editor=owner.editor_session()?;
                let lease=document.as_ref().map(|document|link.authorize(document)).transpose()?;
                let allowed=||match (&document,&lease){
                    (Some(document),Some(lease))=>link.authorize(document).is_ok_and(|current|current==*lease),
                    _=>!owner.is_closed(),
                };
                let host=owner.project_history_host().ok_or("host project history missing")?;
                if !host.capabilities_for(host.placement()).midi_create {return Err("host MIDI item creation is unavailable".into());}
                if document.is_none(){let _=editor.refresh_host_midi_workspace(&owner);}
                let midi_path=request["args"]["midiPath"].as_str().unwrap_or_default();
                let clipboard_guid=request["args"]["clipboardGuid"].as_str().unwrap_or_default();
                // 【目标轨必须是**宿主裸身份**】前端拿到的是编辑器时间线的 id
                // （带 `hfs-ui-{pid}-{n}-` 前缀），而 `ui_tracks[].id` 记的是宿主身份。
                // 直接比较永远不相等 ⇒ 每次导入都报 "MIDI target track not in host
                // inventory"。换算收敛到 `EditorSession::host_track_id`（音频导入走的
                // 同一条），未指定时退回当前选中轨。
                let requested_track=request["args"]["trackId"].as_str().map(str::to_owned).or_else(||{
                    // 宿主线程：只读已发布的索引，不取时间线锁（见 `close_track_gaps`）。
                    editor.ui_index().selected_track_id.clone()
                });
                let track_id=match requested_track{
                    Some(id)=>editor.host_track_id(&id)?,
                    None=>return Err("MIDI target track missing".into()),
                };
                let start_sec=request["args"]["startSec"].as_f64().unwrap_or(0.0);
                let multi=request["args"]["multiTrackMerge"].as_bool().unwrap_or(true);
                let close_gap=request["args"]["closeLeadingGap"].as_bool().unwrap_or(false);
                // 宿主线程：BPM 从已发布索引读（见 `close_track_gaps`）。
                let fallback_bpm=editor.ui_index().bpm;
                let parsed=if !midi_path.is_empty() {
                    hifishifter_kernel::midi_import::parse_midi_file(
                        std::path::Path::new(midi_path), Some(fallback_bpm)
                    )?
                } else if !clipboard_guid.is_empty() {
                    let bytes=editor.clipboard_midi_payload(clipboard_guid).ok_or("MIDI clipboard payload missing")?;
                    hifishifter_kernel::midi_import::parse_midi_bytes(&bytes, Some(fallback_bpm))?
                } else {
                    return Err("MIDI path missing".into());
                };
                let indices:Vec<usize>=request["args"]["trackIndices"].as_array().map(|values|values.iter().filter_map(|v|v.as_u64().map(|n|n as usize)).collect()).unwrap_or_default();
                let indices=if indices.is_empty(){(0..parsed.track_data.len()).collect()}else{indices};
                let mut track_data:Vec<_>=indices.iter().filter_map(|index|parsed.track_data.get(*index).cloned()).collect();
                if track_data.is_empty(){return Err("no_notes_in_track".into());}
                // 【BPM 选项必须真的生效】对话框把「音符 BPM 模式 / 指定 BPM」当作音符
                // 时间轴的缩放依据；此前插件这条路径把它们**整个忽略**，于是同一个 MIDI
                // 文件在独立 App 与插件里落成不同长度（用户看到的是"插件里节奏不对"）。
                // 缩放规则与独立 App 的 `import_midi_as_take` 逐字相同：目标 BPM 已知时
                // 按 initial/target 缩放全部音符；「导入为工程 BPM」在插件里做不到
                // （工程 BPM 属于宿主），因此按"保持 MIDI 自身速度"处理 —— 那正是独立
                // App 设完工程 BPM 之后的同一条路径（不再二次缩放）。
                let initial_bpm=parsed.initial_bpm;
                let import_as_project=request["args"]["importBpmAsProject"].as_bool().unwrap_or(false);
                let target_bpm=match request["args"]["noteBpmMode"].as_str().unwrap_or("midi"){
                    "project" if !import_as_project=>Some(fallback_bpm),
                    "specified"=>request["args"]["specifiedBpm"].as_f64().filter(|bpm|bpm.is_finite()&&*bpm>0.0),
                    _=>None,
                };
                if let Some(target)=target_bpm{
                    let scale=initial_bpm/target;
                    if scale.is_finite()&&scale>0.0{
                        for data in &mut track_data{data.scale_time(scale);}
                    }
                }
                let requested_source=request["args"]["midiPitchSource"].as_bool();
                if let Some(as_source)=requested_source{
                    let source=as_source.then(hifishifter_kernel::midi_take::PitchSourceOptions::default);
                    for data in &mut track_data{
                        data.pitch_source=source.map_or_else(Default::default,hifishifter_kernel::midi_take::PitchSourceState::enabled_with);
                        data.preview.enabled=source.is_none();
                    }
                }
                if close_gap { for data in &mut track_data { data.trim_leading_silence(); } }
                let target=if document.is_some(){
                    editor.host_track(&track_id).map(|track|track.target).ok_or("MIDI target track not in host inventory")?
                }else{
                    editor.host_midi_track_target(&track_id).ok_or("MIDI target track not in host inventory")?
                };
                if let Some(document)=&document {
                    state.borrow_mut().undo_document=Some(Arc::downgrade(document));
                    document.host_undo.begin_request(&view_id,id,true,true,false,&host,&allowed)?;
                }
                let non_ara_undo=if document.is_none(){Some(host.begin_project_undo(&allowed,None,false)?)}else{None};
                let result=(||->Result<Vec<String>,String>{
                    // 【速度映射先写、失败可回滚】tempo map 是宿主工程结构的一部分：写在建
                    // MIDI item 之前，写失败时还没有创建任何宿主对象；写成功之后建 item 失败
                    // 则用快照把旧 tempo map 写回去（见下面的 restore）。
                    let tempo_snapshot = if request["args"]["importMidiAsTempoMap"].as_bool().unwrap_or(false) {
                        let (beats_per_bar, denominator) = {
                            let project = editor.project.lock_or_recover();
                            (project.beats_per_bar, project.time_signature_denominator)
                        };
                        let points = hifishifter_kernel::midi_import::build_tempo_map_points_from_midi(
                            &parsed,
                            request["args"]["importMidiTempo"].as_bool().unwrap_or(true),
                            request["args"]["importMidiTimeSignature"].as_bool().unwrap_or(true),
                            request["args"]["importMidiKeySignature"].as_bool().unwrap_or(false),
                            fallback_bpm,
                            beats_per_bar,
                            denominator,
                        );
                        if host.can_write_tempo_map() {
                            // REAPER 原生写口（ARA 与普通插入都算）：工程 tempo map 归宿主，
                            // 直接重建宿主 marker；随后重读成 HostTempoMap（有文档时）。
                            let snapshot = host.write_reaper_tempo_map(
                                points.as_deref().unwrap_or(&[]),
                                &allowed,
                            )?;
                            if let Some(document) = &document {
                                document.set_native_tempo_map(host.read_reaper_tempo_map(&allowed));
                            }
                            Some(snapshot)
                        } else if document.as_ref().is_some_and(|document| {
                            document.tempo_authority() == hifishifter_kernel::state::TempoAuthority::HostMap
                        }) {
                            // ARA-only 宿主有完整 tempo map 但只读：不静默失败，给出结构化理由。
                            return Err("host_owns_tempo_map".into());
                        } else if let Some(document) = &document {
                            // 插件自管（宿主没有 tempo map）：写文档级 EditState.tempo_map，
                            // 随 ARA 存档 / 组件 state 走，与 `set_timeline_tempo_map` 同一落点。
                            let mut edits = document
                                .edits
                                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
                            edits.tempo_map = points;
                            edits.revision = edits.revision.saturating_add(1);
                            drop(edits);
                            document.render_epoch.fetch_add(1, Ordering::AcqRel);
                            document.note_presentation_changed();
                            None
                        } else {
                            // 没有文档、也没有宿主写口：没有可落的速度映射存储。
                            return Err("host_owns_tempo_map".into());
                        }
                    } else {
                        None
                    };
                    let items=(||->Result<Vec<String>,String>{
                        let mut created=Vec::new();
                        if multi {
                            let mut merged=hifishifter_kernel::midi_take::MidiTakeData::default();
                            for data in &track_data { if !data.notes.is_empty(){merged.merge_from(data,0.0);} }
                            if merged.notes.is_empty(){return Err("no_notes_in_track".into());}
                            let length=merged.effective_length_sec().max(0.1);
                            created.push(target.create_midi_item(start_sec,length,&merged,"HiFiShifter MIDI",&allowed)?);
                        } else {
                            let mut offset=0.0;
                            for data in &track_data {
                                if data.notes.is_empty(){continue;}
                                let length=data.effective_length_sec().max(0.1);
                                created.push(target.create_midi_item(start_sec+offset,length,data,"HiFiShifter MIDI",&allowed)?);
                                offset+=length;
                            }
                        }
                        if created.is_empty(){return Err("no_notes_in_track".into());}
                        Ok(created)
                    })();
                    let created=match items {
                        Ok(created)=>created,
                        Err(error)=>{
                            // 建 item 失败：把刚才写入的宿主 tempo map 恢复成快照，
                            // 不让一次失败的导入留下半改的工程结构。
                            if let Some(snapshot)=tempo_snapshot {
                                if let Err(restore)=host.restore_reaper_tempo_map(&snapshot,&allowed) {
                                    log::warn!("[tempo] REAPER tempo map rollback failed after import error: {restore}");
                                }
                                if let Some(document)=&document {
                                    document.set_native_tempo_map(host.read_reaper_tempo_map(&allowed));
                                }
                            }
                            return Err(error);
                        }
                    };
                    Ok(created)
                })();
                if let Some(document)=&document {document.host_undo.finish_request(&view_id,id);}
                drop(non_ara_undo);
                let created=result?;
                // 【角色没有宿主字段可存】宿主的 MIDI take 里没有"音高参考"这个概念，
                // 下一次清单刷新用宿主快照覆盖 `midi_take` 时角色会被重置成 MIDI Take。
                // 这里按**片段级默认角色**记进插件私有表（键用 clip 身份，见
                // `midi_clip_role_key`）—— 装配与呈现随后都会按它播种。
                if requested_source==Some(true){
                    for guid in &created{
                        editor.seed_midi_pitch_source(
                            guid,
                            hifishifter_kernel::midi_take::PitchSourceState::enabled_with(
                                hifishifter_kernel::midi_take::PitchSourceOptions::default(),
                            ),
                        );
                    }
                }
                if document.is_some(){owner.refresh_ui_inventory();if let Some(document)=&document{document.note_presentation_changed();}}
                else {let _=editor.refresh_host_midi_workspace(&owner);}
                owner.refresh_host_transport();editor.notify_timeline();
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(HostReply {editor,document:document.as_ref().map(Arc::downgrade).unwrap_or_else(std::sync::Weak::new),lease:lease.unwrap_or(0),until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:None,imported:created.first().cloned(),geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 独立的"添加宿主轨道"入口。
        //
        // 【为什么不是 `add_track`】`add_track` 建的是**插件自己的**轨道，且被
        // `pluginAllowsAction` 的 `track.*` 规则一刀切掉；这条建的是**宿主**轨道。
        // 两者语义不同，不能共用一个名字。
        //
        // 【为什么插入位置要锚定】用户说的"最下方"是**本实例能看到的最下方**，
        // 不是整个工程的最底下 —— 后者会把新轨道丢到别的 FX 实例的轨道下面。
        Some("create_host_track")=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native track request budget exceeded".into());}
                let owner=link.owner()?;let document=owner.editor_document()?;let lease=link.authorize(&document)?;
                let editor=owner.editor_session()?;
                let allowed=||link.authorize(&document).is_ok_and(|current|current==lease);
                let host=owner.project_history_host().ok_or("host project history missing")?;
                if !host.can_create_audio_track() {return Err("host track creation is unavailable".into());}
                // 锚点要落在"本实例能看到的最下方轨道"之后 —— 已经采纳的轨道也算可见，
                // 否则连续建轨会一条压一条地插回上面。
                let adopted=document.adopted_track_ids();
                let anchor=host.folder_anchor_order(&allowed,&adopted);
                state.borrow_mut().undo_document=Some(Arc::downgrade(&document));
                document.host_undo.begin_request(&view_id,id,true,true,false,&host,&allowed)?;
                let result=(||->Result<(),String>{
                    let mut created=host.create_audio_track("HiFiShifter",anchor,&allowed)?;
                    // 【为什么必须先登记再提交】建出来的轨道是本轨的**兄弟**，而清单的
                    // 枚举范围是"本轨 + folder 后代" —— 不登记，它下一轮就会被枚举漏掉，
                    // 用户看到的是"宿主里有、插件里没有"。
                    document.adopt_track(created.target.inventory_guid());
                    created.commit();
                    Ok(())
                })();
                document.host_undo.finish_request(&view_id,id);result?;
                editor.note_edit_origin(crate::editor::session::EditOrigin::Host);
                owner.refresh_host_transport();editor.notify_timeline();
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(HostReply {editor,document:Arc::downgrade(&document),lease,until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:None,imported:None,geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 精简诊断导出（Help 菜单）。命令名与独立 App **相同** —— 前端不需要按
        // 模式分支，也不需要一个"插件能不能导出"的能力标志。
        //
        // 【为什么是精简版】App 的完整包会跑推理设备基准测试，而那条路径在
        // GPU/驱动异常时可能硬崩；在 DAW 进程里崩会带走用户整个会话。基准测试
        // 在插件里**保持拒绝**（见 `commands.rs`），这里只做不会崩的部分。
        Some("pick_diagnostics_output_path")=>{
            let (link,window)={let state=state.borrow();(state.link.clone(),state.window)};
            (||->Result<serde_json::Value,String>{
                let identity=interaction_identity(&link)?;
                let name=crate::editor::plugin_diagnostics::default_file_name();
                let path=crate::editor::browser_files::pick_save_path(window,&name,&hifishifter_kernel::file_types::DIAGNOSTICS_ZIP)?;
                // 对话框期间用户可能关窗/切实例；租约变了就不再交付这个路径。
                if !interaction_unchanged(&link,&identity) {return Err("diagnostics picker editor lease changed".into());}
                match path {Some(path)=>Ok(serde_json::json!({"ok":true,"path":path.to_string_lossy()})),
                    None=>Ok(serde_json::json!({"ok":false,"canceled":true}))}
            })()
        },
        // 「导出 MIDI」的另存为对话框。命令名与独立 App **相同**，前端不必按模式
        // 分支；真正的导出（读曲线 → 写文件）走 actor 线程的 `export_pitch_to_midi`。
        //
        // 【为什么对话框必须在 UI 线程】`IFileSaveDialog` 需要一个父 HWND，而
        // HWND 只存在于 UI 线程（与诊断导出、记事本另存为同一条理由）。
        Some("pick_midi_output_path")=>{
            let (link,window)={let state=state.borrow();(state.link.clone(),state.window)};
            (||->Result<serde_json::Value,String>{
                let identity=interaction_identity(&link)?;
                let path=crate::editor::browser_files::pick_save_path(window,"export.mid",&hifishifter_kernel::file_types::MIDI)?;
                // 对话框期间用户可能关窗/切实例；租约变了就不再交付这个路径。
                if !interaction_unchanged(&link,&identity) {return Err("MIDI picker editor lease changed".into());}
                match path {
                    Some(path)=>Ok(serde_json::json!({"ok":true,"canceled":false,"path":path.to_string_lossy()})),
                    None=>Ok(serde_json::json!({"ok":true,"canceled":true})),
                }
            })()
        },
        // 「导入 MIDI」的打开对话框。命令名与独立 App **相同**，前端不必按模式
        // 分支；真正的解析/写入走 actor 线程的 `get_midi_tracks` /
        // `import_midi_to_pitch`。
        //
        // 【为什么对话框必须在 UI 线程】`IFileOpenDialog` 需要一个父 HWND，而
        // HWND 只存在于 UI 线程（与文件夹选择器、另存为对话框同一条理由）。
        Some("open_midi_dialog")=>{
            let (link,window)={let state=state.borrow();(state.link.clone(),state.window)};
            (||->Result<serde_json::Value,String>{
                let identity=interaction_identity(&link)?;
                // 【为什么现在也认 .midi】词表里 MIDI 有两条扩展名，与独立 App 一致；
                // 此前插件只认 .mid，用户按 App 习惯起的 .midi 文件在这里选不到。
                let path=crate::editor::browser_files::pick_open_path(window,&hifishifter_kernel::file_types::MIDI)?;
                // 对话框期间用户可能关窗/切实例；租约变了就不再交付这个路径。
                if !interaction_unchanged(&link,&identity) {return Err("MIDI picker editor lease changed".into());}
                match path {
                    Some(path)=>Ok(serde_json::json!({"ok":true,"canceled":false,"path":path.to_string_lossy()})),
                    None=>Ok(serde_json::json!({"ok":true,"canceled":true})),
                }
            })()
        },
        Some("export_diagnostics")=>{
            // 【为什么结果在慢车道上回执】打包要读最多两份 32 MB 日志并 deflate，
            // 而这里是宿主 UI 线程 —— 同步写完，编辑器在整个导出期间不响应（前端给
            // 它的预算是 5 分钟）。下面那些读（宿主版本、时钟、渲染器诊断、设置）
            // 都是纯读 + JSON，且只有 UI 线程拿得到，所以留在原地：
            // 这就是"**先在 UI 线程取快照，再把慢 I/O 下放**"的样板。
            let (link,sink)={let state=state.borrow();(state.link.clone(),state.sink.clone())};
            let outcome=(||->Result<(),String>{
                let output=request["args"]["outputPath"].as_str().ok_or("diagnostics output path missing")?;
                let out=std::path::PathBuf::from(output);
                if !out.is_absolute() {return Err("diagnostics output path must be absolute".into());}
                let owner=link.owner()?;
                // Capture 形态没有文档：时钟退化到 owner 自己的那份，渲染者列表为空
                // （没有 ARA renderer 租约）。诊断包在两种形态下都必须能导出 ——
                // 用户报障时它正是第一件要拿到的东西。
                let document=owner.editor_document().ok();
                let backend=owner.host_backend();
                // 让路读数：删掉用户提示之后，这是唯一还能回答"它到底有没有在工作"
                // 的东西 —— 投递成功过几次、被拒在哪一层、插件占用了多少键。
                let relay=serde_json::json!({
                    "fidelity":state.borrow().relay.fidelity().as_str(),
                    "hostNativeKeys":state.borrow_mut().relay.host_native_count(),
                    "owned":state.borrow().owned.len(),
                    "stats":state.borrow().relay_stats.json(),
                });
                let system=serde_json::json!({
                    "product":"HiFiShifter VST3 / ARA plugin",
                    "about":hifishifter_kernel::build_info::about_payload(crate::plugin_form_label(Some(owner.as_ref())),crate::VERSION),
                    "os":std::env::consts::OS,"arch":std::env::consts::ARCH,
                    "generatedAt":chrono::Local::now().format("%Y-%m-%d %H:%M:%S%.3f").to_string(),
                    // 用户报障时"你是哪个宿主"是第一个要问的问题。宿主名来自
                    // `IHostApplication::getName`（只诊断用，绝不参与分支）。
                    // 宿主身份的三个来源（原生适配器 / 进程级探针 / 入口自报）收在
                    // `ExtensionOwner::host_app_name` 一处：CLAP 没有 IHostApplication，
                    // 它靠 `clap_host_t.name` 自报，读者不必知道这件事。
                    "host":{"appName":owner.host_app_name(),
                        "appVersion":owner.host_app_version()},
                    // 当前编辑后端与能力位：报障时能直接读出"是不是 ARA-only 只读后端"。
                    "backend":{"kind":backend.kind().as_str(),
                        "nativeAdapter":backend.native().is_some(),
                        "capabilities":backend.capabilities()},
                    "transport":document.as_ref().map(|document|document.clock.diagnostics())
                        .or_else(||owner.clock.get().map(|clock|clock.diagnostics())),
                    // 音频线程被 catch_unwind 拦下的 panic 次数。音频线程不能写日志，
                    // 只能计数；这里（UI 线程）把它落进诊断包，否则"崩过但没痕迹"。
                    // 【为什么读共享层】计数由两个格式各自在 process 入口写同一组原子量
                    // （`crate::audio_stats`）；读 VST3 的私有 static 会让 CLAP 会话永远报 0。
                    "audioPanicCount":crate::audio_stats::panic_count(),
                    // 音频回调慢块（>50ms）的次数与峰值毫秒。同上只记原子量：
                    // "宿主冻住时音频线程在不在拖后腿"由此回答，而不是在音频线程上
                    // 抢日志锁（那会恰在最坏时刻违反 RT 纪律）。
                    "audioSlowBlockCount":crate::audio_stats::slow_block_stats().0,
                    "audioSlowBlockPeakMs":crate::audio_stats::slow_block_stats().1,
                    "renderers":document.as_ref().map(|document|document.renderer_diagnostics())
                        .unwrap_or_else(||serde_json::json!([])),
                    // ARA 文档存档通道的读数：宿主有没有调用它、交回/交出了多少字节、
                    // 有没有"交回旧载荷"、"合入"发生在什么时候。没有这一块，
                    // "编辑重开后消失"在诊断包里就只剩一段沉默。
                    "araRestore":document.as_ref().map(|document|document.archive_reading())
                        .unwrap_or(serde_json::Value::Null),
                    // 慢车道状态：报障时"有一条长任务卡在这里"是最难从日志猜出来的
                    // 事实，让它随诊断包一起走。
                    "slowLane":crate::editor::slow_lane::snapshot(),
                    // 编辑器路由：每条活链路是「宿主握上手了」还是「靠唯一的活实例兜底」，
                    // 还是「压根没连上」。界面空着时，这三个结论指向完全不同的下一步。
                    "editorRoutes":crate::editor::routing::live_links().iter().map(|link|serde_json::json!({
                        "state":link.route_state().as_str(),
                        "reason":link.route_failure(),
                    })).collect::<Vec<_>>(),
                    // 参数视图：报障时"编辑器读到的是哪一份、根轨参数有多少、分割窗口
                    // 推导有没有登记"都只能从内存里读。指纹只给前 8 位 —— 它是用来
                    // 对齐日志的，不是给人读的。
                    "hostKeyRelay":relay,
                    "parameterView":document.as_ref().map(|document|{
                        // 只读一次：`workspace_view` 会跑一次图集投影，诊断路径不该跑两遍。
                        let view=document.workspace_view().ok();
                        serde_json::json!({
                            "projection":view.as_ref().map(|view|view.projection.chars().take(8).collect::<String>()).unwrap_or_default(),
                            "roots":view.as_ref().map(|view|view.params.len()).unwrap_or(0),
                        })
                    }).unwrap_or(serde_json::Value::Null),
                });
                let settings=serde_json::json!({
                    "plugin":crate::settings_store::settings(),
                    "frontendPrefs":crate::settings_store::frontend_prefs(),
                    "frontend":request["args"]["frontendSettings"].clone(),
                });
                crate::editor::slow_lane::submit(crate::editor::slow_lane::SlowTask {
                    id,
                    command:"export_diagnostics".into(),
                    sink:Some(sink),
                    work:Box::new(move||{
                        crate::editor::plugin_diagnostics::write_package(&out,&system,&settings)?;
                        crate::log_line(&format!("[diagnostics] plugin package exported: {}",out.display()));
                        Ok(serde_json::json!({"ok":true,"path":out.to_string_lossy()}))
                    }),
                    commit:None,
                })?;
                Ok(())
            })();
            match outcome {
                // 回执由慢车道发出：这里**不能**再走尾部的通用回执，否则同一个 id 会收到两条。
                Ok(())=>{state.borrow_mut().mark_pending(id,true);return;}
                Err(error)=>Err(error),
            }
        },
        // 记事本导出 / 附件另存为：需要系统保存对话框（HWND 只有 UI 线程有），
        // 因此不走 actor dispatch。
        // ── 纯数据导出（布局 / 主题 / 颤音预设）──
        //
        // 【为什么插件必须支持它们】三者都是"把前端已经算好的 JSON 存成文件"：
        // 不碰宿主、不碰音频、不碰时间线 —— 在 ARA-only 宿主上与独立 App 完全同义。
        // 此前它们落到 `Command unavailable`，于是对应菜单项点了没有任何反应。
        //
        // 【为什么对话框必须在 UI 线程】与诊断导出、MIDI 另存为同一条理由：
        // `IFileSaveDialog` 需要一个父 HWND，而 HWND 只存在于 UI 线程。
        Some(command @ ("export_layout_json"|"export_theme_json"|"export_vibrato_presets_json"))=>{
            let (link,window)={let state=state.borrow();(state.link.clone(),state.window)};
            let json=request["json"].as_str().unwrap_or_default().to_owned();
            let fallback=match command{
                "export_layout_json"=>"hifishifter-layout.json",
                "export_theme_json"=>"hifishifter-theme.json",
                _=>"hifishifter-vibrato-preset.json",
            };
            let requested=request["defaultFileName"].as_str().unwrap_or_default().trim().to_owned();
            let name=if requested.is_empty(){fallback.to_owned()}else{requested};
            (||->Result<serde_json::Value,String>{
                // 对话框是模态的：期间用户可能关窗或切实例，所以前后各核对一次租约。
                let identity=interaction_identity(&link)?;
                let path=crate::editor::browser_files::pick_save_path(window,&name,&hifishifter_kernel::file_types::HIFISHIFTER_JSON)?;
                if !interaction_unchanged(&link,&identity) {return Err("json export dialog editor lease changed".into());}
                let Some(path)=path else {return Ok(serde_json::json!({"ok":false,"canceled":true}))};
                std::fs::write(&path,json.as_bytes()).map_err(|e|e.to_string())?;
                Ok(serde_json::json!({"ok":true,"canceled":false,"path":path.to_string_lossy()}))
            })()
        },
        Some(command @ ("notebook_export_document"|"notebook_save_asset_as"))=>{
            let (link,window)={let state=state.borrow();(state.link.clone(),state.window)};
            (||->Result<serde_json::Value,String>{
                // 对话框是模态的：期间用户可能关窗或切实例，所以前后各核对一次租约。
                let identity=interaction_identity(&link)?;
                let result=crate::editor::notebook::export_with_dialog(window,command,&request["args"])?;
                if !interaction_unchanged(&link,&identity) {return Err("notebook dialog editor lease changed".into());}
                Ok(result)
            })()
        },
        Some(command @ ("play_original"|"play_synthesized"|"stop_audio"))=>{
            // host callback可能同步重入；调用期间不持EditorClient/会话锁。
            let link=state.borrow().link.clone();
            (||->Result<serde_json::Value,String> {
                let owner=link.owner()?;
                let playback=owner.host_playback().ok_or("host does not provide ARA playback control")?;
                // 线程随租约一起来：它就是句柄守卫要求的那条（见 PlaybackEndpoint）。
                let position=owner.clock.get().map(|clock|clock.read().0).unwrap_or(0.);
                // 【为什么每次都要投递】ARA 的播放请求被钉在 **model 线程**上
                // （`host playback request off model thread`），而这里跑在客户端的线程上。
                // 【为什么结论可能是「已排队」】宿主不保证在我们的短等待窗口里回到模型
                // 线程；那时请求留在队列里等下一次回调，而**不是**作废 —— 作废正是
                // 「按了播放没反应，还多一条红条」的形状。
                if command=="stop_audio" {
                    // ARA 只有 Stop 请求；暂停后定位到实际停止点。两者合成**一次**投递，
                    // 否则后一张票会把前一张判成「已被取代」，于是只定位、没停。
                    let queued=request_host_playback(&playback,
                        crate::editor::host_threads::PlaybackRequest::StopAtPosition(position))?;
                    Ok(serde_json::json!({"ok":true,"stopped_at_sec":position,"queued":queued}))
                } else {
                    let queued=request_host_playback(&playback,
                        crate::editor::host_threads::PlaybackRequest::Start)?;
                    Ok(serde_json::json!({"ok":true,"host_request":true,"anchorSec":position,"start_sec":position,"queued":queued}))}
            })()
        },
        Some(command @ ("split_clip"|"split_clips_at"))=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String> {
                if full {return Err("native split request budget exceeded".into());}
                let owner=link.owner()?;let document=owner.editor_document()?;let lease=link.authorize(&document)?;
                let editor=owner.editor_session()?;let input=request.get("args").cloned().unwrap_or_else(||serde_json::json!({}));
                let plan=editor.plan_host_split(command,&input)?;
                let host=owner.project_history_host().ok_or("host project history missing")?;
                if !host.can_split_clips() {return Err("host split capability unavailable".into());}
                let allowed=||link.authorize(&document).is_ok_and(|current|current==lease);
                state.borrow_mut().undo_document=Some(Arc::downgrade(&document));
                document.host_undo.begin_request(&view_id,id,true,true,false,&host,&allowed)?;
                let outcome=crate::host::host_split::execute(&owner,plan,&allowed);
                document.host_undo.finish_request(&view_id,id);let split=Some(outcome?);
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(HostReply {editor,document:Arc::downgrade(&document),lease,until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:None,imported:None,geometry:None,split,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        Some(command) if crate::host::host_edit::is_clip_edit(command)=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String> {
                if full {return Err("native host edit request budget exceeded".into());}
                let owner=link.owner()?;let document=owner.editor_document()?;let lease=link.authorize(&document)?;
                let editor=owner.editor_session()?;let input=request.get("args").cloned().unwrap_or_else(||serde_json::json!({}));
                let plan=editor.plan_host_edit(command,&input)?;
                // 完成门需要知道宿主的淡化轴版本：形状预设在新轴/旧轴上落盘的字段不同，
                // 期望值也就不同（见 `HostEditPlan::receipt`）。
                let fade_axes_v2=owner.host_fade_axes();
                let geometry=Some(plan.receipt(&editor.namespace,fade_axes_v2));
                state.borrow_mut().undo_document=Some(Arc::downgrade(&document));
                let host=owner.project_history_host().ok_or("host project history missing")?;
                let allowed=||link.authorize(&document).is_ok_and(|current|current==lease);
                // checkpoint 由调用方声明（流式提交的末笔才收尾批次），此前这里写死
                // `true`，任何按帧分块提交的调用方会把宿主撤销栈打爆（对照通用命令
                // 分支对 `args.checkpoint` 的读法）。缺省仍是 true：整笔提交是常态。
                let checkpoint=input["checkpoint"].as_bool().unwrap_or(true);
                document.host_undo.begin_request(&view_id,id,checkpoint,true,false,&host,&allowed)?;
                let outcome=crate::host::host_edit::execute_managed(&owner,plan,allowed,true);
                document.host_undo.finish_request(&view_id,id);outcome?;
                editor.enqueue(crate::editor::session::UiRequest {id,command:"get_timeline_state".into(),args:serde_json::json!({}),sink,link:Some(link.clone())})?;
                Ok(HostReply {editor,document:Arc::downgrade(&document),lease,until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:None,imported:None,geometry,split:None,media:None,action:None})
            })();
            match outcome {
                Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.host_replies.insert(id,reply);return;},
                Err(error)=>Err(error),
            }
        },
        Some("has_timeline_clipboard")=>crate::host::clipboard::available(),
        Some(command @ ("copy_timeline_clips"|"paste_timeline_clipboard"|"duplicate_clips_bulk"|"remove_clip"|"remove_clips"))=>{
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,false))};
            let outcome=(||->Result<HostReply,String>{
                if full {return Err("native media request budget exceeded".into());}
                let owner=link.owner()?;let document=owner.editor_document()?;let lease=link.authorize(&document)?;
                if !owner.project_history_host().is_some_and(|host|host.can_clipboard_items()) {return Err("host media clipboard API unavailable".into());}
                let editor=owner.editor_session()?;
                document.host_undo.begin_history(&view_id,id)?;
                if let Err(error)=editor.enqueue(crate::editor::session::UiRequest {id,command:"plugin_editor_barrier".into(),args:serde_json::json!({}),sink,link:Some(link.clone())}) {
                    document.host_undo.finish_history(&view_id,id);return Err(error);
                }
                Ok(HostReply {editor,document:Arc::downgrade(&document),lease,until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:None,
                    imported:None,geometry:None,split:None,media:None,action:Some(MediaAction {command:command.into(),input:request.get("args").cloned().unwrap_or_else(||serde_json::json!({}))})})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.undo_document=Some(reply.document.clone());state.mark_pending(id,false);state.history_requests.insert(id);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
        },
        // 【无条件处理，不再用 `is_some()` 做 guard】此前这两条 arm 只在宿主提供撤销栈
        // 时才匹配，非 REAPER 宿主会落到下面的 `Some(command)` 分支并被静默丢弃 ——
        // 用户按 Ctrl+Z 什么都不发生。现在"没有宿主撤销栈"是 `LocalHistory` 这个
        // **实现**，`history_authority()` 永远返回一个权威（见 `host::history`）。
        Some("get_history_state")=>{
            let link=state.borrow().link.clone();( ||->Result<serde_json::Value,String>{
                // 【为什么不再先取文档】历史权威有两套实现：宿主栈（需要文档）与本地栈
                // （不需要）。此前这里无条件先取文档，于是 Capture 形态 —— 它**只有**
                // 本地栈 —— 连"读一次历史状态"都失败。
                let owner=link.owner()?;
                // 双栈：最近一次是本地编辑且本地栈非空 ⇒ 面板显示本地栈。
                if let Some(editor)=owner.existing_editor_session(){
                    if editor.last_edit_origin()==crate::editor::session::EditOrigin::Local
                        && editor.local_history_has_records()
                    {
                        return Ok(crate::editor::commands::history_state(&editor));
                    }
                }
                let identity=interaction_identity(&link)?;
                owner.history_authority().snapshot(&||interaction_unchanged(&link,&identity))
            })()
        },
        Some(command @ ("history_step"|"history_seek"))=>{
            let (link,sink)={let state=state.borrow();(state.link.clone(),state.sink.clone())};
            // 宿主权威栈 ⇒ 走异步路径（必须等在途写入落定再跳，否则会跳到一半的状态）。
            //
            // 【为什么比 `"host"` 而不是 `"reaper"`】`ProjectHistory::backend()` 返回
            // `"host"`（`host::history`，随后端去品牌化改名）。此前这里比的是旧值
            // `"reaper"`，于是 `uses_host` 恒为 `false` —— REAPER 里宿主撤销/重做
            // 实际走了本地栈，`history_jump*` 整条路径不可达。
            let owner_for_history = link.owner().ok();
            let uses_host = owner_for_history
                .as_ref()
                .is_some_and(|owner| owner.history_authority().backend() == "host");
            // 双栈分发（ARA+REAPER）：最近一次编辑来自本地层且本地栈还能走这一步时，
            // 走本地 TimelineHistory；否则回退宿主栈。本地栈为空/已到边界时不让宿主
            // Ctrl+Z 静默吞掉本地编辑，也不让本地栈回滚宿主步骤。
            let prefer_local = if uses_host {
                owner_for_history
                    .as_ref()
                    .and_then(|owner| owner.existing_editor_session())
                    .is_some_and(|editor| {
                        if editor.last_edit_origin()
                            != crate::editor::session::EditOrigin::Local
                        {
                            return false;
                        }
                        match command {
                            "history_step" => request["args"]["delta"]
                                .as_i64()
                                .is_some_and(|delta| delta != 0 && editor.local_history_can_step(delta)),
                            _ => editor.local_history_has_records(),
                        }
                    })
            } else {
                true
            };
            if prefer_local {
                // 本地权威栈 ⇒ 与普通命令同一条队列：本地命令天然排在已入队写入之后，
                // 不需要额外的 barrier，也不会被 `host_undo.pending` 的门控挡住。
                let full=state.borrow_mut().pending_full(id,false);
                let outcome=if full {Err("pending request budget exceeded".into())} else {
                    link.owner().and_then(|owner|owner.editor_session()?.enqueue(crate::editor::session::UiRequest {
                        id,command:command.into(),args:request.get("args").cloned().unwrap_or_else(||serde_json::json!({})),sink,link:Some(link.clone()),
                    }))
                };
                match outcome {Ok(())=>{state.borrow_mut().mark_pending(id,false);Ok(serde_json::Value::Null)},Err(error)=>Err(error)}
            } else {
            let outcome=(||->Result<HostReply,String>{
                if state.borrow_mut().pending_full(id,false) {return Err("native history request budget exceeded".into());}
                let owner=link.owner()?;let document=owner.editor_document()?;let lease=link.authorize(&document)?;let editor=owner.editor_session()?;
                // 【宿主只能一格一格走】所以这里只把"方向"或"目标格"交下去，
                // 逐格推进由 `history_jump_to` 按真实距离收敛（不再有 10 000 次上限）。
                // 【同一行读数，两个落点】插件侧的那条在 `editor/commands.rs` 里记。
                // 两条合起来才回答"我按的这一下到底撤了什么" —— 此前一条都没有。
                log::info!("[undo] step delta={:?} target=host entry={:?}",request["args"]["delta"].as_i64(),request["args"]["position"].as_i64());
                let jump=match request["args"]["delta"].as_i64() {
                    Some(delta) if delta<0=>HistoryJump::Undo,
                    Some(delta) if delta>0=>HistoryJump::Redo,
                    _=>HistoryJump::Position(request["args"]["position"].as_i64().filter(|v|(0..10000).contains(v)).ok_or("invalid host history position")? as i32)
                };
                state.borrow_mut().undo_document=Some(Arc::downgrade(&document));
                document.host_undo.begin_history(&view_id,id)?;
                if let Err(error)=editor.enqueue(crate::editor::session::UiRequest {id,command:"plugin_history_barrier".into(),args:serde_json::json!({}),sink,link:Some(link.clone())}) {
                    document.host_undo.finish_history(&view_id,id);return Err(error);
                }
                Ok(HostReply {editor,document:Arc::downgrade(&document),lease,until:std::time::Instant::now()+std::time::Duration::from_secs(30),attempts:0,next_attempt:std::time::Instant::now(),value:None,jump:Some(jump),imported:None,geometry:None,split:None,media:None,action:None})
            })();
            match outcome {Ok(reply)=>{let mut state=state.borrow_mut();state.mark_pending(id,false);state.history_requests.insert(id);state.host_replies.insert(id,reply);return;},Err(error)=>Err(error)}
            }
        },
        // ── 宿主专属快捷键的让路（Host Key Relay）────────────────────────────
        //
        // 【为什么在视图层内联】全部状态都在 EditorClient 上（状态机、平台原语、
        // 待发事件），而会话分发只拿得到 EditorSession —— 与 `set_transport` 取宿主
        // 播放控制同一条路。
        //
        // 【为什么立即回执】探针（90 ms）与观察窗（400 ms）是**之后**的事；前端此刻
        // 要的只是"这一下接不接手"。把回执拖到探针之后，会让连按的第二下永远撞上
        // "in-flight"。
        Some("host_key_relay")=>{
            // 【两种入口】命中过绑定、但能力矩阵拒绝（`action` 非空），与一条绑定都
            // 没命中（`action` 为空）。前者要探针（防双触发），后者直接投 —— 差别在
            // 状态机里，这里只负责如实转达。
            let action=request["args"]["action"].as_str().unwrap_or_default().to_owned();
            // 【为什么不在这里用 `?`】本闭包返回的是 `windows::core::Result`（COM 调用），
            // 而命令失败要变成 `Err(String)` 交给下面的统一回执分支。两种错误类型混用
            // 会让 `?` 去找一个不存在的 `From<&str>` —— 这里显式分支即可。
            match host_key_relay::Stroke::from_json(&request["args"]) {
                Some(stroke)=>{
                    let outcome=if action.is_empty(){
                        state.borrow_mut().relay.on_unbound(std::time::Instant::now(),stroke)
                    }else{
                        let reading=state.borrow().link.owner().ok().and_then(|owner|owner.transport_reading());
                        let verifiable=relay_observable(&action);
                        state.borrow_mut().relay.on_key_with(std::time::Instant::now(),&action,stroke,reading,verifiable)
                    };
                    apply_relay_effects(state,outcome.effects);
                    Ok(serde_json::json!({
                        "accepted":matches!(outcome.verdict,host_key_relay::KeyVerdict::Accepted),
                        "reason":outcome.verdict.reason(),
                    }))
                }
                // 键不在表里 / 载荷不合法：**让不成立**。回执里说清楚，让前端回落
                // 旧文案；而不是让整条命令失败 —— 那会连带触发前端错误上报，噪声更大。
                None=>Ok(serde_json::json!({
                    "accepted":false,
                    "reason":host_key_relay::RejectReason::UnsupportedKey.as_str(),
                })),
            }
        }
        // 把键盘焦点交还宿主：让路的**确定**那条路（不投递任何键，只换焦点）。
        //
        // 【为什么要有它】投递窗口消息要看宿主脸色（有的宿主只看自己的前台焦点
        // 窗口）。当投递不灵时，用户至少需要一条一定能生效的路 —— 代价是焦点真的
        // 走了，之后要点击插件才能回来。所以它不做默认，只做显式菜单项。
        Some("host_key_focus")=>{
            let (window, previous)={let state=state.borrow();(state.window, state.previous_focus)};
            let previous=if previous==0 {None} else {Some(previous)};
            let result={let mut state=state.borrow_mut();state.escape.focus_host(window, previous)};
            Ok(match result {
                Ok(())=>{
                    log_relay("fidelity=focus handed the keyboard back to the host");
                    serde_json::json!({"ok":true})
                }
                Err(error)=>{
                    // 【为什么升到 Warn】这个功能此前失败时**完全静默**（菜单项把
                    // `ok:false` 吞掉了），于是"交还了但宿主不认"与"根本没执行"
                    // 在用户那里无法区分 —— 那正是"似乎根本不起作用"的由来。
                    log::warn!("[relay] keyboard handback failed: {}", error.as_str());
                    serde_json::json!({"ok":false,"reason":error.as_str()})
                }
            })
        }
        Some("host_key_owned_set")=>{
            let set=host_key_relay::OwnedStrokes::from_json(&request["args"]["strokes"]);
            let count=set.len();
            state.borrow_mut().owned=set;
            Ok(serde_json::json!({"ok":true,"count":count}))
        }
        // 拖入的真实磁盘文件：Windows 在**进入本函数之前**就把它改写成
        // `import_audio_item`（见 `gui/windows.rs` 的 `native_file_request`）；
        // WebKit 的 `File` 没有磁盘路径（沙箱），两个 WebKit 平台走原生拖放事件。
        // 落到这里说明页面走了 WebView2 那条 API，如实说清楚该怎么导入。
        Some("import_native_audio_file")=>Err(
            "this window cannot read the disk path of a dropped file; drop it on the window itself or use the File menu".into()),
        Some("import_native_midi_file")=>Err(
            "this window cannot read the disk path of a dropped file; drop it on the window itself or use the File menu".into()),
        Some(command)=>{
            // 【为什么 Capture 命令在视图层拦下】它的全部状态都在
            // `ExtensionOwner` 上（捕获存储、take、观察位），而会话分发只拿得到
            // `EditorSession`（它到不了 owner）。这里已经有 `link.owner()`，
            // 与 `set_transport` 取宿主播放控制是同一条路。
            if crate::capture::commands::is_capture_command(command) {
                let link=state.borrow().link.clone();
                let outcome=(||->Result<serde_json::Value,String>{
                    let owner=link.owner()?;
                    crate::capture::commands::handle(&owner,command,&request["args"])
                })();
                let reply=match outcome {
                    Ok(value)=>serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":true,"value":value}),
                    Err(error)=>serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":false,"error":error}),
                };
                state.borrow_mut().post(reply);
                return;
            }
            if command=="set_transport" && request["args"]["playheadSec"].is_number() {
                let link=state.borrow().link.clone();
                let result=(||->Result<(),String> {
                    let position=request["args"]["playheadSec"].as_f64().ok_or("invalid seek position")?;
                    let owner=link.owner()?;
                    // 【为什么先记意图再投递】投递是异步的（宿主可能几百毫秒后才执行），
                    // 而轮询/推送从下一拍就开始读。没有这个窗口，前端会先看到"新位置"、
                    // 再被一条旧读数拽回去 —— 用户看到的就是"跳过去又跳回来"。
                    if let Some(clock) = owner.host_clock() {
                        clock.request_seek(position);
                    }
                    // 【优先 REAPER 原生 SetEditCurPos2】ARA 的 requestSetPlaybackPosition
                    // 在停止态会把宿主的传输层拉起来（实测 17.6 → 17.967 → 18.033 …）。
                    // 原生 API 的 seekplay=false 才是「只定位、不播放」。
                    let native_seek = owner.seek_edit_cursor_native(position)?;
                    if !native_seek {
                        // 【为什么 seek 也要投递】同一个 model 线程守卫；这条回写此前 30 次
                        // 调用全部失败，于是"点时间轴跳转"从来没有真正落到宿主上。
                        let playback=owner.host_playback().ok_or("host does not provide ARA playback control")?;
                        // 排队也接受：定位是「最终要生效」的意图，不是必须当场完成的读数。
                        let _queued=request_host_playback(&playback,
                            crate::editor::host_threads::PlaybackRequest::SetPosition(position))?;
                    }
                    // seek回执前同步真实宿主光标，避免继续发布上次UI tick的旧位置。
                    owner.refresh_host_transport();Ok(())
                })();
                if let Err(error)=result {
                    state.borrow_mut().post(serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":false,"error":error}));return;
                }
            }
            // 慢车道的命令不占那 32 个在途名额，也不按 30 秒判"没有回复"（见
            // `SLOW_PENDING_TTL`）。判据只有一处来源：`commands::lane`。
            let slow=crate::editor::commands::is_slow(command);
            let (link,sink,full)={let mut state=state.borrow_mut();(state.link.clone(),state.sink.clone(),state.pending_full(id,slow))};
            let history_context=link.owner().ok().and_then(|owner|{
                let document=owner.editor_document().ok()?;let host=owner.project_history_host()?;
                let lease=link.authorize(&document).ok()?;Some((document,host,lease))
            });
            let mut undo_started=false;
            if let Some((document,host,lease))=&history_context {
                state.borrow_mut().undo_document=Some(Arc::downgrade(document));
                if command=="begin_undo_group" {
                    // 【标签必须在开块之前记下】块是在第一次真实写入时开的，而
                    // `Undo_EndBlock2` 的标签只能在开块时给。空手势不该产生撤销
                    // 记录，所以"标签先存着、开块时取走"是唯一正确的时序。
                    if let Some(label)=request["args"]["label"].as_str() {
                        document.host_undo.set_label(label);
                    }
                    // 参数手势（`param_*`）只改插件自己的曲线：宿主不会为它建撤销条目，
                    // 必须用 P_EXT 锚点买一个真实的宿主条目。几何/导入类手势本来就改宿主状态。
                    let anchor=request["args"]["label"].as_str().is_some_and(|label|label.starts_with("param_"));
                    document.host_undo.begin_group(&view_id,anchor);
                }
                if command=="end_undo_group" {
                    // 【顺序写死在这里，不依赖心跳的相对时序】宿主在 `Undo_EndBlock2` 那一刻
                    // 决定要不要把本插件的组件状态写进撤销点，而"要不要"取决于我们有没有
                    // 声明脏（`IComponentHandler2::setDirty`）。旧实现把 `setDirty` 留在
                    // 20 ms 心跳里，而块是**同步**关的 —— "先关块、后标脏"于是成了常态，
                    // 撤销点里因此没有我们的状态：Ctrl+Z 之后参数线纹丝不动。
                    link.flush_dirty();
                    document.host_undo.end_group(&view_id);
                }
                if crate::editor::commands::mutates_audio(command) || command=="set_param_block_edits" {
                    let checkpoint=request["args"]["checkpoint"].as_bool().unwrap_or(true);
                    let anchor=crate::editor::commands::anchors_host_undo(command);
                    match document.host_undo.begin_request(&view_id,id,checkpoint,false,anchor,host,&||link.authorize(document).is_ok_and(|current|current==*lease)) {
                        Ok(())=>undo_started=true,
                        Err(error)=>{state.borrow_mut().post(serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":false,"error":error}));return;},
                    }
                }
            }
            let outcome=if full {Err("native pending request budget exceeded".into())} else {
                link.owner().and_then(|owner|owner.editor_session()?.enqueue(crate::editor::session::UiRequest {
                    id,command:command.into(),args:request.get("args").cloned().unwrap_or_else(||serde_json::json!({})),sink,link:Some(link.clone()),
                }))
            };
            match outcome {
                Ok(())=>{let mut state=state.borrow_mut();state.mark_pending(id,slow);if undo_started {if let Some((document,_,_))=&history_context {state.undo_requests.insert(id,Arc::downgrade(document));}}return;},
                Err(error)=>{
                    if let Some((document,_,_))=&history_context {
                        if undo_started {document.host_undo.finish_request(&view_id,id);}
                        if command=="begin_undo_group" {document.host_undo.end_group(&view_id);}
                    }Err(error)
                },
            }
        },
        None=>Err(String::from("native command missing")),
    };
    // 【为什么这里必须有且只有一行】这是客户端侧**所有**命令失败的唯一共同出口。
    // 此前它只把错误回给前端：前端报 `Invoke failed: set_param_frames` 时，插件侧
    // 查不到任何原因，「命令走到哪个分支」也无从区分。
    //
    // 键按命令名分桶（`cmd_failed:<command>`），因此一条被高频重试的命令也只占
    // 每 10 s 一行，并带上被压掉的条数；不同命令各自计数，互不遮蔽。
    if let Err(error) = &result {
        let command = request["command"].as_str().unwrap_or("?");
        // 与 actor 侧同一口径：前端有确定分支去处理的错误不是故障，见
        // `errors::is_caller_handled`。
        let level = if crate::editor::errors::is_caller_handled(error) {
            log::Level::Debug
        } else {
            log::Level::Warn
        };
        hifishifter_kernel::log_limiter::emit_limited_key(
            level,
            &format!("cmd_failed:{command}"),
            format_args!("[cmd] {command} failed (client): {error}"),
        );
    }
    let response = match result {
        Ok(value) => {
            serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":true,"value":value})
        }
        // `errorKind` 让前端能区分"暂时失败"与"会话已终结"。后者必须让前端
        // **停止轮询**并如实显示，而不是每 250 ms 重问一个永远不会好的问题
        // （见 `editor::classify_error` 的说明）。
        Err(error) => serde_json::json!({"version":1,"viewId":view_id,"id":id,"ok":false,
            "errorKind":crate::editor::classify_error(&error),
            "errorCode":crate::editor::errors::terminal_error_code(&error),"error":error}),
    };
    state.borrow_mut().post(response);
}
#[cfg(test)]
mod pending_budget_tests {
    use super::*;

    /// **不变量：慢车道不占那 32 个在途名额。**
    ///
    /// 【为什么这是回归测试】那 32 个名额护的是"宿主写入的回执没回来"（每条都持有
    /// 一份宿主 Undo 块）。慢任务不持有任何宿主写入，而它跑着的时候编辑器还在轮询 ——
    /// 让轮询把它挤出预算，正是要修的那个故障。
    #[test]
    fn a_slow_request_does_not_consume_the_fast_budget() {
        assert!(
            budget_exhausted(PENDING_BUDGET, false, false),
            "快车道满了就该拒"
        );
        assert!(
            !budget_exhausted(PENDING_BUDGET, false, true),
            "慢车道不占那 32 个名额"
        );
        assert!(
            budget_exhausted(PENDING_BUDGET - 1, true, false),
            "同一个 id 重复在途必须拒（否则回执会串号）"
        );
        assert!(!budget_exhausted(0, false, false));
    }

    /// **不变量：慢请求拿到分钟级预算，而不是 30 秒。**
    ///
    /// 【为什么】`PENDING_TTL` 回答的是"正常的宿主回流多久没回就该判丢"。用同一个数字
    /// 去量一次 31–134 秒的基准测试，只会把"正在跑"判成"回执丢了"，并打出那条误导性的
    /// `expired without a reply`。
    #[test]
    fn a_slow_request_gets_the_long_budget() {
        let fast = Pending {
            since: std::time::Instant::now(),
            slow: false,
        };
        let slow = Pending {
            since: std::time::Instant::now(),
            slow: true,
        };
        assert_eq!(fast.ttl(), PENDING_TTL);
        assert_eq!(slow.ttl(), SLOW_PENDING_TTL);
        assert!(
            SLOW_PENDING_TTL >= PENDING_TTL * 10,
            "慢车道的预算必须是分钟级，否则等于没改"
        );
    }
}

#[cfg(test)]
mod backoff_tests {
    use super::*;

    /// **不变量：重投必须退避且封顶。**
    ///
    /// 【为什么这是回归测试】回复泵由 20 ms 定时器驱动，此前只要等待判据仍成立就
    /// **每一 tick 重投一次**（50 Hz，直到 30 s 的 `until`）。一个永不收敛的等待会变成
    /// ~1500 次 `get_timeline_state`，每次都与渲染线程争同一把文档事务。退避必须
    /// 单调不减、首档与定时器同频（不牺牲正常情况的响应），并封顶。
    #[test]
    fn host_reply_retry_backoff_grows_and_is_capped() {
        let first = host_reply_retry_backoff(1);
        assert_eq!(
            first,
            std::time::Duration::from_millis(20),
            "第一档保持与 20 ms 定时器同频，正常情况不受影响"
        );
        let mut previous = std::time::Duration::ZERO;
        for attempt in 1..=HOST_REPLY_RETRY_BUDGET {
            let delay = host_reply_retry_backoff(attempt);
            assert!(delay >= previous, "退避不得回退（attempt={attempt}）");
            assert!(
                delay <= std::time::Duration::from_millis(500),
                "退避必须封顶，否则收敛会慢到不可接受（attempt={attempt}）"
            );
            previous = delay;
        }
    }
}

#[cfg(test)]
mod bootstrap_tests {
    use super::{BootstrapFlags, LocalTimelineBootstrap};

    /// **不变量：每个格式的 bootstrap 都带同一份 ARA 发现读数。**
    ///
    /// 【为什么钉死】"宿主有没有把本插件当 ARA 插件"决定页面怎么解释"没有片段"：
    /// 是宿主不支持 ARA，还是 ARA 已握手但时间线为空。这个读数曾经只由 CLAP 外壳
    /// 自己拼进 bootstrap，VST3 的页面根本读不到；现在它来自共享诊断层的同一个原子量。
    #[test]
    fn every_bootstrap_carries_the_shared_ara_discovery_readout() {
        let boot = super::bootstrap_capabilities(None, "view-1");
        assert!(boot["araDiscovery"]["factoryQueriedByHost"].is_boolean());
        assert!(boot["araDiscovery"]["araActive"].is_boolean());
        assert_eq!(
            boot["araDiscovery"]["format"],
            serde_json::json!(crate::log_tag())
        );
    }

    /// `trackGrouping` 不随任何宿主能力变化 —— 它守卫的是纯插件的参数分组。
    ///
    /// 【回归】它此前被写成复用 `audioImport`，于是宿主缺少媒体 API 时，插件里
    /// 本不需要任何宿主写能力的轨道拖动会无声失效。
    #[test]
    fn track_grouping_does_not_depend_on_host_media_apis() {
        for media_import in [true, false] {
            let flags = BootstrapFlags {
                capture_caps: None,
                tempo_authority: "plugin",
                transport_control: false,
                fade_axes: None,
                history_backend: "local",
                host_kind: "ara_only",
                timeline_mode: "ara",
                midi_target: "none",
                host_midi_workspace: false,
                local_timeline: LocalTimelineBootstrap {
                    clip_edit: false,
                    clip_split: false,
                    clip_clipboard: false,
                    midi_clips: false,
                    track_create: false,
                    track_edit: false,
                    history: false,
                    param_lines_follow_local_edits: false,
                },
                host_capabilities: hifishifter_kernel::editor::host::HostCapabilities {
                    media_import,
                    ..hifishifter_kernel::editor::host::HostCapabilities::ara_only()
                },
            };
            assert_eq!(
                flags.to_json("view-7")["trackGrouping"],
                serde_json::json!(true),
                "mediaImport={media_import} 时 trackGrouping 被错误地关掉了"
            );
        }
    }

    /// 宿主能力标志必须**原样**透传：前端按它们决定开放哪些操作。
    #[test]
    fn host_capabilities_pass_through_unchanged() {
        let flags = BootstrapFlags {
            capture_caps: None,
            tempo_authority: "plugin",
            transport_control: true,
            fade_axes: Some("legacy"),
            history_backend: "local",
            host_kind: "ara_only",
            timeline_mode: "ara",
            midi_target: "none",
            host_midi_workspace: false,
            local_timeline: LocalTimelineBootstrap {
                clip_edit: false,
                clip_split: false,
                clip_clipboard: false,
                midi_clips: false,
                track_create: false,
                track_edit: false,
                history: false,
                param_lines_follow_local_edits: false,
            },
            host_capabilities: hifishifter_kernel::editor::host::HostCapabilities {
                split: true,
                media_import: true,
                track_create: true,
                ..hifishifter_kernel::editor::host::HostCapabilities::ara_only()
            },
        };
        let json = flags.to_json("view-42");
        assert_eq!(json["version"], serde_json::json!(1));
        assert_eq!(json["viewId"], serde_json::json!("view-42"));
        assert_eq!(json["transportControl"], serde_json::json!(true));
        assert_eq!(json["fadeAxes"], serde_json::json!("legacy"));
        // 后端身份与能力位必须原样透传：前端据此显示只读横幅。
        assert_eq!(json["hostKind"], serde_json::json!("ara_only"));
        assert_eq!(
            json["hostCapabilities"]["clipWrite"],
            serde_json::json!(false)
        );
        assert_eq!(
            json["hostCapabilities"]["clipGeometry"],
            serde_json::json!(true)
        );
        assert_eq!(json["hostCapabilities"]["split"], serde_json::json!(true));
        assert_eq!(
            json["hostCapabilities"]["mediaImport"],
            serde_json::json!(true)
        );
        assert_eq!(
            json["hostCapabilities"]["trackCreate"],
            serde_json::json!(true)
        );
    }

    /// 写能力只有**一个**来源：顶层不得再出现 `clipEditing` / `audioImport` 这类副本。
    ///
    /// 【回归】两处并存时（一处按本实例原生扩展、一处按 `project_history_host()`）
    /// 必然漂移，而"哪一份算数"没人说得清。
    #[test]
    fn host_write_capabilities_have_a_single_source() {
        let flags = BootstrapFlags {
            capture_caps: None,
            tempo_authority: "plugin",
            transport_control: false,
            fade_axes: None,
            history_backend: "local",
            host_kind: "ara_only",
            timeline_mode: "ara",
            midi_target: "none",
            host_midi_workspace: false,
            local_timeline: LocalTimelineBootstrap {
                clip_edit: false,
                clip_split: false,
                clip_clipboard: false,
                midi_clips: false,
                track_create: false,
                track_edit: false,
                history: false,
                param_lines_follow_local_edits: false,
            },
            host_capabilities: hifishifter_kernel::editor::host::HostCapabilities::ara_only(),
        };
        let json = flags.to_json("v");
        for stale in [
            "clipEditing",
            "clipSplitting",
            "clipClipboard",
            "audioImport",
            "trackCreation",
        ] {
            assert!(
                json.get(stale).is_none(),
                "顶层不应再出现 `{stale}`：写能力只由 `hostCapabilities` 提供"
            );
        }
    }

    /// `trackCreate` 与 `mediaImport` 是独立能力：导入音频蕴含建轨，建轨不蕴含导入。
    ///
    /// 【为什么单独钉住】合成一个标志会让"添加轨道"随"能不能导入音频"一起开关 ——
    /// 而这两件事的门槛不同（建轨还需要 `InsertTrackInProject` / FX 接口）。
    #[test]
    fn track_creation_is_independent_of_audio_import() {
        let flags = BootstrapFlags {
            capture_caps: None,
            tempo_authority: "plugin",
            transport_control: false,
            fade_axes: None,
            history_backend: "local",
            host_kind: "ara_only",
            timeline_mode: "ara",
            midi_target: "none",
            host_midi_workspace: false,
            local_timeline: LocalTimelineBootstrap {
                clip_edit: false,
                clip_split: false,
                clip_clipboard: false,
                midi_clips: false,
                track_create: false,
                track_edit: false,
                history: false,
                param_lines_follow_local_edits: false,
            },
            host_capabilities: hifishifter_kernel::editor::host::HostCapabilities {
                media_import: false,
                track_create: true,
                ..hifishifter_kernel::editor::host::HostCapabilities::ara_only()
            },
        };
        let json = flags.to_json("v");
        assert_eq!(
            json["hostCapabilities"]["mediaImport"],
            serde_json::json!(false)
        );
        assert_eq!(
            json["hostCapabilities"]["trackCreate"],
            serde_json::json!(true)
        );
    }

    /// 未知轴语义必须如实报 `null`，前端据此保持只读（不猜）。
    #[test]
    fn an_unknown_fade_axis_set_is_reported_as_null() {
        let flags = BootstrapFlags {
            capture_caps: None,
            tempo_authority: "plugin",
            transport_control: false,
            fade_axes: None,
            history_backend: "local",
            host_kind: "ara_only",
            timeline_mode: "ara",
            midi_target: "none",
            host_midi_workspace: false,
            local_timeline: LocalTimelineBootstrap {
                clip_edit: false,
                clip_split: false,
                clip_clipboard: false,
                midi_clips: false,
                track_create: false,
                track_edit: false,
                history: false,
                param_lines_follow_local_edits: false,
            },
            host_capabilities: hifishifter_kernel::editor::host::HostCapabilities::ara_only(),
        };
        assert_eq!(flags.to_json("v")["fadeAxes"], serde_json::Value::Null);
    }

    /// 新轴宿主如实报 `continuous`：前端据此只给连续滑杆、不摆预设按钮。
    #[test]
    fn a_continuous_fade_axis_host_is_reported_as_such() {
        let flags = BootstrapFlags {
            capture_caps: None,
            tempo_authority: "plugin",
            transport_control: false,
            fade_axes: Some("continuous"),
            history_backend: "local",
            host_kind: "ara_only",
            timeline_mode: "ara",
            midi_target: "none",
            host_midi_workspace: false,
            local_timeline: LocalTimelineBootstrap {
                clip_edit: false,
                clip_split: false,
                clip_clipboard: false,
                midi_clips: false,
                track_create: false,
                track_edit: false,
                history: false,
                param_lines_follow_local_edits: false,
            },
            host_capabilities: hifishifter_kernel::editor::host::HostCapabilities::ara_only(),
        };
        assert_eq!(
            flags.to_json("v")["fadeAxes"],
            serde_json::json!("continuous")
        );
    }
}

#[cfg(test)]
mod group_id_tests {
    use super::host_group_id_for;
    use crate::host::host_edit::HOST_GROUP_ID_MAX;

    fn raw_first_four(key: &str) -> u32 {
        let digest = blake3::hash(key.as_bytes());
        u32::from_le_bytes(digest.as_bytes()[..4].try_into().unwrap())
    }

    /// 编组 id 必须落在宿主接受区间内 —— 旧实现 `& 0x7fff_ffff` 会给出到 `2^31-1`
    /// 的值，约 7% 的编组被 `host_edit` 的 "invalid host item group id" 整条拒绝。
    #[test]
    fn host_group_ids_stay_inside_the_host_accepted_range() {
        let mut highest = 0_i32;
        for i in 0..20_000 {
            let id = host_group_id_for(&[format!("clip-{i}")]);
            assert!((1..=HOST_GROUP_ID_MAX).contains(&id), "越界 id: {id}");
            highest = highest.max(id);
        }
        // 分布应覆盖到区间上半，否则本测试没证明折进区间后仍用满了熵。
        assert!(
            highest > HOST_GROUP_ID_MAX / 2,
            "取值上界偏低，折进区间可能压掉了熵：{highest}"
        );
    }

    /// 直接钉住回归：样本里存在旧实现会拒绝的取值，新实现必须把它们收进区间。
    #[test]
    fn values_the_old_mask_would_have_rejected_are_now_in_range() {
        let mut rejected_by_old = 0;
        for i in 0..20_000 {
            let key = format!("clip-{i}");
            if raw_first_four(&key) & 0x7fff_ffff > HOST_GROUP_ID_MAX as u32 {
                rejected_by_old += 1;
                let id = host_group_id_for(&[key]);
                assert!((1..=HOST_GROUP_ID_MAX).contains(&id), "仍越界: {id}");
            }
        }
        assert!(
            rejected_by_old > 0,
            "样本里应存在旧实现会拒绝的取值，否则本测试没覆盖到回归"
        );
    }

    /// 同一选择必须恒等映射：重复编组不得不断改号。
    #[test]
    fn the_same_selection_always_maps_to_the_same_group() {
        let first = host_group_id_for(&["b".into(), "a".into()]);
        let second = host_group_id_for(&["b".into(), "a".into()]);
        assert_eq!(first, second);
    }
}

#[cfg(test)]
mod startup_settings_tests {
    use super::*;
    #[test]
    fn startup_preferences_and_dock_settings_do_not_wait_for_an_editor_actor() {
        let link = Arc::new(crate::editor::routing::EditorLink::default());
        let state = EditorClient::open(link);
        let view = state.borrow().view_id.clone();
        for (index, command) in ["ui_kv_dump", "get_ui_settings"].iter().enumerate() {
            on_message(&state,&serde_json::json!({"version":1,"viewId":view,"id":index+1,"command":command,"args":{}}).to_string());
            let client = state.borrow();
            assert!(
                client.pending.is_empty(),
                "startup settings must not enter the session queue"
            );
            let reply: serde_json::Value =
                serde_json::from_str(&client.queue.back().expect("immediate response").0).unwrap();
            assert_eq!(
                reply["ok"], true,
                "{command} must work before the editor route binds"
            );
            assert_eq!(
                reply["value"],
                crate::editor::commands::startup_settings(command).unwrap()
            );
        }
    }
}
