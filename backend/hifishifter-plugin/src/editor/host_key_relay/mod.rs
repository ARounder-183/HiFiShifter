//! 宿主专属快捷键的让路策略（Host Key Relay）。
//!
//! 【要解决的问题】在不支持 ARA 的宿主里，插件拿不到 `ARAPlaybackControllerInterface`，
//! 于是 `playback.toggle` / `playback.stop` 必然被能力矩阵拒绝，只弹一句
//! 「当前宿主没有提供这个接口」。可用户按 Space 的本意就是**让宿主播放** —— 而键盘
//! 消息不向父窗口冒泡，宿主根本收不到这个键。结果是死角：插件没能力做，宿主没收到键。
//!
//! 【本模块只负责"怎么让、让成了没有"】"这一次按键该不该让"由前端判（能力位、键位、
//! 焦点域都在那边，且能穷举测试）。两边各答一半，接口只有三个字段，判据不重复。
//!
//! 【三层：Policy / Primitive / Fidelity】
//!
//! - **Policy**（本文件）：让哪一族、先验证还是直接让、投几次、什么时候说话。
//!   **不许出现 `#[cfg]`** —— 换平台只换 Primitive，Policy 一行不改。
//! - **Primitive**（`windows.rs` / 未来的 `macos.rs`、`linux.rs`）：真正把键交回宿主的那一步。
//! - **Fidelity**（原语自报）：直接决定 Policy 要不要探针、要不要提示。
//!
//! | Fidelity | 需要探针吗 | 需要观察窗吗 | 失败要提示吗 | 哪个平台 |
//! |---|---|---|---|---|
//! | `PassThrough` | 不需要 | 不需要 | 不需要 | macOS（响应链让路） |
//! | `Synthetic` | 需要（防双触发） | 需要（判断成没成） | 需要 | Windows、Linux/X11 |
//! | `Unavailable` | —— | —— | 立刻一句 | Wayland / 没有编辑器窗口的平台 |
//!
//! 【为什么 `Unavailable` 不是"什么都不做"】做不到就该**当场**说清楚，而不是让用户
//! 反复按同一个键、每次都得到沉默。
//!
//! 【铁律：只转交按下的那个键，绝不翻译意图】不查宿主的动作表（那不可枚举），
//! 不做"按下播放键就发某个动作 ID"的映射。用户按 Space，宿主收到的就是 Space。

mod strokes;

#[cfg(windows)]
mod windows;

mod unavailable;

pub(crate) use strokes::{KeyCode, OwnedStrokes, Stroke};

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

/// 探针窗口：等"宿主自己会不会动"。
///
/// 宿主动作 → 音频块 `kPlaying`（最大 1024 帧 @44.1k ≈ 23 ms）→ 20 ms 的 UI tick，
/// 90 ms 是 3–4 个 tick：足够看清，又不牺牲手感。**只付一次**（见 `Gate`）。
const PROBE: Duration = Duration::from_millis(90);

/// 观察窗：让路之后等"宿主真的动了吗"。
///
/// 覆盖 4096 帧 @44.1k（≈93 ms）的宿主缓冲若干倍，仍远小于"用户以为卡死"。
const OBSERVE: Duration = Duration::from_millis(400);

/// 两次让路之间的硬间隔：连打两下 Space 不该变成投递风暴。
const MIN_ESCAPE_GAP: Duration = Duration::from_millis(60);

/// 限流窗口与窗口内的上限。
///
/// 【为什么还要这一道】协议层已经堵了"宿主把键弹回插件"（我们只对 c/x/v/z/y 返回
/// `K_RESULT_OK`），但那是**我们**的约定；宿主自己的钩子仍可能把键弹回来。
const RATE_WINDOW: Duration = Duration::from_secs(10);
const ESCAPES_PER_WINDOW: usize = 20;

/// "宿主自己处理这个键"这条记账的有效期。
///
/// 【为什么必须有有效期】它是从**一次**探针观察里学到的结论，而那次观察只看
/// `playing` 有没有翻转 —— 工程播完、循环回卷、宿主自己在别处按了空格，都会让
/// 一个**本来该由插件处理**的键被记成"宿主自己处理"。旧实现是永久的：一次误判，
/// 这个键在本次会话里就再也不会被投递，用户唯一的出路是重开插件窗口。
///
/// 五分钟覆盖"用户离开一会儿再回来"的常见节奏，又不至于让一次真的误判活太久。
const HOST_NATIVE_TTL: Duration = Duration::from_secs(300);

/// "合成路径对这个键无效"这条记账的有效期。
///
/// 比 `HOST_NATIVE_TTL` 短一半：它的代价是**多一次焦点租借**（用户可能看到一瞬
/// 焦点变化），所以宁可让一次误判只活两分钟，也不要让它陪跑整场会话。
const ESCALATION_TTL: Duration = Duration::from_secs(120);

/// 让路的保真度：原语**自报**，Policy 只据此分支。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fidelity {
    /// 键根本没进页面（事件沿响应链继续走）。不存在双触发，也就不需要探针。
    ///
    /// 【为什么允许"本仓没人构造它"】今天只有 Windows 原语（`Synthetic`）；这一档由
    /// macOS 的响应链让路构造。保留它不是预埋，而是 Policy 平台无关的前提 —— 少了它，
    /// `Arbiter::new` 就得按平台分支，而那正是本模块存在的理由。
    #[allow(dead_code)]
    PassThrough,
    /// 页面先吃掉了键，我们再补一次。**必须**先证明宿主没自己处理过。
    // 这两档只由 Windows 原语构造；变体是 Policy 的平台无关词汇（as_str / Arbiter::new
    // 都要匹配），不能整项 cfg 掉，故在非 Windows 上放行 dead_code。
    #[cfg_attr(not(windows), allow(dead_code))]
    Synthetic,
    /// 用真实输入（`SendInput`）补一次，按键状态与焦点都是真的。
    ///
    /// 【为什么单列一档】`SendInput` 会更新线程的键状态、也经过宿主自己的消息循环，
    /// 因此修饰键是忠实的、宿主按焦点/按键状态判快捷键也能命中。代价是要把焦点
    /// **临时**租给宿主窗口（见 `FocusLoan`）—— 所以它只在该键的合成路径
    /// 已经被证明无效之后才启用（见 `Arbiter::escalate`）。
    #[cfg_attr(not(windows), allow(dead_code))]
    Injected,
    /// 本平台没有这条路。接手但不投递，也不说话。
    #[allow(dead_code)]
    Unavailable,
}

impl Fidelity {
    /// 诊断/日志用的稳定短名。
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Fidelity::PassThrough => "pass-through",
            Fidelity::Synthetic => "synthetic",
            Fidelity::Injected => "injected",
            Fidelity::Unavailable => "unavailable",
        }
    }
}

/// 宿主播放态的一个快照。
///
/// 【为什么只看 `playing`】播放中位置一直在动，拿位置判"宿主动没动"没有意义
/// （暂停时它也会被 seek 改）。播放/暂停的翻转才是"宿主收到了这个键"的唯一硬证据。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Reading {
    pub(crate) playing: bool,
}

/// 让路失败的结构化原因（**不解析文本**，与 `docs/thread-model.md` §1.3 同一条）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EscapeError {
    /// 找不到宿主窗口（桥接进程 / 窗口已销毁 / 不可见）。
    NoHostWindow,
    /// 宿主不在前台 —— 此时投递，键可能落到别的应用身上。
    #[cfg_attr(not(windows), allow(dead_code))]
    NotForeground,
    /// 这个键不在本平台的键表里。
    #[cfg_attr(not(windows), allow(dead_code))]
    UnsupportedKey,
    /// 投递本身失败（窗口在投递瞬间被销毁等）。
    #[cfg_attr(not(windows), allow(dead_code))]
    PostFailed,
}

impl EscapeError {
    /// 回执/日志用的稳定短名。
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            EscapeError::NoHostWindow => "no-host-window",
            EscapeError::NotForeground => "not-foreground",
            EscapeError::UnsupportedKey => "unsupported-key",
            EscapeError::PostFailed => "post-failed",
        }
    }
}

/// 平台原语：把一次按键交回宿主。
///
/// 【为什么不拆成"能不能让"+"让"两段】两段式中间那段时间里宿主可能又变了（切前台、
/// 关窗）。一次调用一个结论：能就做，不能就给出结构化原因。
///
/// 【为什么 `window` 是参数而不是字段】窗口句柄在 `WM_NCCREATE` 之前并不存在，
/// 而持有本原语的 `BrowserState` 早于它构造。把它当参数传，构造顺序问题就消失了，
/// 也顺手让原语保持无状态（可测、可在任意线程重建）。
/// 这一次投给了宿主的**哪一级**窗口。
///
/// 【为什么要把这件事带出来】"按了没反应"有两种完全不同的成因：投给了一个不处理
/// 按键的窗口，或者宿主根本没收到。没有这个读数，两者在日志里同形 —— 而它们要改的
/// 地方相隔很远（前者是目标选择，后者是投递本身）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TargetKind {
    /// 宿主线程的**焦点窗口**（最可能真正处理这个键的那一个）。
    #[cfg_attr(not(windows), allow(dead_code))]
    Focus,
    /// 插件抢走键盘焦点**之前**，最后一个拿到焦点的宿主窗口。
    ///
    /// 【为什么它排在 RootOwner 前面】宿主的快捷键表通常挂在**用户当时正在用的那个
    /// 窗口**的消息过程里，而不是主窗口。这个句柄本来就记着（`WM_KILLFOCUS` 的
    /// wParam），只是此前没有投递路径用过它。
    #[cfg_attr(not(windows), allow(dead_code))]
    PreviousFocus,
    /// 退回 owner 链顶端（旧行为）。
    #[cfg_attr(not(windows), allow(dead_code))]
    RootOwner,
}

impl TargetKind {
    /// 诊断/日志用的稳定短名。
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            TargetKind::Focus => "focus",
            TargetKind::PreviousFocus => "previous-focus",
            TargetKind::RootOwner => "root-owner",
        }
    }
}

pub(crate) trait HostKeyEscape {
    fn fidelity(&self) -> Fidelity;

    /// `window` = 本编辑器窗口的平台句柄（HWND / NSView / XID），由调用方给出。
    /// `previous` = 焦点进入本编辑器之前最后一个拿到焦点的宿主窗口（0 = 不知道）。
    /// `prefer_injected` = 这个键的合成路径已经被证明无效（见 `Arbiter::escalate`）。
    ///
    /// 成功时交回**投给了哪一级**与**实际用的保真度**（诊断读数用）。
    fn escape(
        &mut self,
        window: usize,
        previous: Option<usize>,
        stroke: &Stroke,
        prefer_injected: bool,
    ) -> Result<(TargetKind, Fidelity), EscapeError>;

    /// 把键盘焦点**交还宿主**。
    ///
    /// 【为什么它是最后手段】焦点真的走了 —— 用户想在插件里继续编辑必须先点回来。
    /// 但它是**确定**的那条路：宿主自己的键位表一定会生效，不像投递那样要看宿主脸色。
    ///
    /// `previous` = 焦点离开本编辑器之前**最后一个拿到焦点的宿主窗口**（见
    /// `EditorClient::previous_focus`）。原语优先还给它 —— "回到原处"比"跳到某个
    /// 祖先窗口"更符合用户对"交还"的预期，也更容易让宿主的快捷键表命中。
    fn focus_host(&mut self, window: usize, previous: Option<usize>) -> Result<(), EscapeError>;
}

/// 本平台的原语。
#[cfg(windows)]
pub(crate) fn escape_for_platform() -> Box<dyn HostKeyEscape> {
    Box::new(windows::WindowsEscape)
}

/// 本平台的原语（无编辑器窗口的平台）。
#[cfg(not(windows))]
pub(crate) fn escape_for_platform() -> Box<dyn HostKeyEscape> {
    Box::new(unavailable::UnavailableEscape)
}

/// 状态机必须让调用方去做的事。
///
/// 【为什么没有"告诉用户"这一种】让路的成功与失败都是**静默**的：成功时宿主自己动
/// 起来了，那就是反馈；失败时用户的下一步本来就是"点一下宿主窗口"，一句被状态栏
/// 裁掉一半的警告并不能让他做得更好。留下的证据是诊断日志与诊断包读数 —— 它们回答
/// 的是"这个功能到底有没有在工作"，而那是支持场景的问题，不是操作场景的问题。
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Effect {
    /// 把这一次按键交回宿主。
    ///
    /// `action` 只用于日志：入口 B（未绑定的键）没有动作名，那里是空串。
    Escape { action: String, stroke: Stroke },
    /// 只记一行诊断日志，不改变任何状态。
    ///
    /// 【为什么把日志做成 effect】状态机因此保持纯函数：它只**声明**发生了什么，
    /// 谁去写文件由调用方决定。测试可以直接断言这条轨迹，不必去截日志。
    Trace(&'static str),
}

/// 不接手的原因。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RejectReason {
    /// 宿主自己处理了这个键（探针学到的会话级事实）。**不该提示**。
    HostNative,
    /// 上一拍的探针还没走完。**不该提示**。
    InFlight,
    /// 连按太快 / 限流。**不该提示**。
    RateLimited,
    /// 这个键不在键表里 —— 让不成立，调用方应回落旧文案。
    UnsupportedKey,
    /// 带修饰键，且**本平台**只有合成路径（它不能忠实转交组合键）。
    ///
    /// 【为什么它现在没有构造点】原语自己按保真度裁决（见 `windows::escape` 的两条路），
    /// 状态机不再替它拒绝。这个变体保留在词汇里，是因为**别的平台**（`Unavailable` /
    /// 未来的合成-only 平台）仍可能据此回一句"这个组合键送不出去" —— 删掉它会让那句
    /// 话失去唯一的类型化出口。
    #[allow(dead_code)]
    ModifiedKey,
}

impl RejectReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            RejectReason::HostNative => "host-native",
            RejectReason::InFlight => "in-flight",
            RejectReason::RateLimited => "rate-limited",
            RejectReason::UnsupportedKey => "unsupported-key",
            RejectReason::ModifiedKey => "modified-key",
        }
    }
}

/// 一次让路判定的结论。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum KeyVerdict {
    /// 已接手（前端什么都不用做）。
    Accepted,
    Rejected(RejectReason),
}

impl KeyVerdict {
    pub(crate) fn reason(self) -> Option<&'static str> {
        match self {
            KeyVerdict::Accepted => None,
            KeyVerdict::Rejected(reason) => Some(reason.as_str()),
        }
    }
}

/// `on_key` 的完整结论：判决 + 立即产生的副作用。
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct KeyOutcome {
    pub(crate) verdict: KeyVerdict,
    pub(crate) effects: Vec<Effect>,
}

impl KeyOutcome {
    fn accepted() -> Self {
        Self {
            verdict: KeyVerdict::Accepted,
            effects: Vec::new(),
        }
    }

    fn rejected(reason: RejectReason) -> Self {
        Self {
            verdict: KeyVerdict::Rejected(reason),
            effects: Vec::new(),
        }
    }

    fn accepted_with(effects: Vec<Effect>) -> Self {
        Self {
            verdict: KeyVerdict::Accepted,
            effects,
        }
    }
}

/// 入口 A（插件认识的键）当前处在哪一档。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Gate {
    /// 等一等：宿主会不会自己处理这个键。
    Probe,
    /// 已经证明宿主不处理：以后立即让路。
    Relay,
    /// 本平台没有这条路：接手，但不投递。
    Unavailable,
}

/// 在途的探针或观察窗（二者互斥）。
#[derive(Clone, Debug)]
struct Pending {
    /// `true` = 探针（等宿主自己动），`false` = 观察窗（等让路之后动）。
    probe: bool,
    deadline: Instant,
    /// 判定"动没动"的基线；`None` = 还没拿到过宿主读数。
    baseline: Option<Reading>,
    /// 这次窗口能不能得出"宿主没接"的结论。没有读数时不能 —— 把"我没看见"
    /// 说成"它没做"是另一种撒谎。
    verifiable: bool,
    action: String,
    stroke: Stroke,
}

/// 让路状态机。纯逻辑：不碰窗口、不碰 COM、不碰会话，只认注入的 `Instant` 与读数。
pub(crate) struct Arbiter {
    fidelity: Fidelity,
    gate: Gate,
    /// 宿主自己处理过的键 → 记账时刻。**按码记账** —— 宿主认识空格，不代表它认识 F2。
    ///
    /// 【为什么是时刻而不是布尔】旧实现是**永久**闩：键一旦被记成 host-native，本次
    /// 会话里再也不会被投递。而判据（探针窗口内 `playing` 有没有翻转）会被
    /// **任何**播放状态变化污染 —— 工程播完、循环回卷、宿主自己在别处按了空格。
    /// 一次误判就把 Space 永久判死，用户唯一的出路是重开插件窗口（甚至重开宿主）。
    ///
    /// 现在每条闩都带时刻，并由三条出口失效：
    ///   1. 超过 [`HOST_NATIVE_TTL`] ⇒ 忘掉（宿主行为可能已经不同）；
    ///   2. 视图重新获得焦点 ⇒ 清空（"这次会话"从用户回到插件那一刻重新算）；
    ///   3. 该键的传输读数发生了与本次让路无关的大跳 ⇒ 清空（见 `tick`）。
    host_native: HashMap<KeyCode, Instant>,
    /// 合成路径被证明无效的键 → 记账时刻。**按码记账**，与 `host_native` 同形。
    ///
    /// 【为什么与 host_native 分开】那张表记的是"宿主自己会处理这个键"（所以**不要**
    /// 投递）；这张记的是"宿主收到了我们的合成消息但没反应"（所以**换一种方式**投递）。
    /// 合成一条，语义相反。
    ///
    /// 【为什么要过期】一次误判（宿主当时正忙 / 弹了模态框）不该让这个键永远走更贵的
    /// 那条路。五分钟覆盖"用户离开一会儿再回来"，又短到一次误判不会活太久。
    injected: HashMap<KeyCode, Instant>,
    pending: Option<Pending>,
    last_escape: Option<Instant>,
    escapes: VecDeque<Instant>,
}

impl Arbiter {
    pub(crate) fn new(fidelity: Fidelity) -> Self {
        Self {
            fidelity,
            gate: match fidelity {
                // 键根本没进页面 ⇒ 不存在双触发 ⇒ 探针纯属浪费一次手感。
                Fidelity::PassThrough => Gate::Relay,
                // 注入与合成都发生在"页面已经看到这个键"之后，因此都需要探针防双触发。
                Fidelity::Synthetic | Fidelity::Injected => Gate::Probe,
                Fidelity::Unavailable => Gate::Unavailable,
            },
            host_native: HashMap::new(),
            injected: HashMap::new(),
            pending: None,
            last_escape: None,
            escapes: VecDeque::new(),
        }
    }

    pub(crate) fn fidelity(&self) -> Fidelity {
        self.fidelity
    }

    /// 宿主自己处理过的键有几个（诊断读数；已过期的先清掉再数）。
    pub(crate) fn host_native_count(&mut self) -> usize {
        self.expire_host_native(Instant::now());
        self.host_native.len()
    }

    /// 忘掉超过 [`HOST_NATIVE_TTL`] 的"宿主自己处理"记账。
    fn expire_host_native(&mut self, now: Instant) {
        self.host_native
            .retain(|_, at| now.duration_since(*at) < HOST_NATIVE_TTL);
    }

    /// 视图重新获得焦点 ⇒ "这次会话"重新算。
    ///
    /// 【为什么这条是必需的】`host_native` 的判据是"探针窗口内 `playing` 有没有
    /// 翻转"，而那个量会被**与本次让路无关**的事情改变（工程播完、循环回卷、宿主
    /// 自己在别处按了空格）。用户从别的窗口回到插件时，正是"我刚才是想让插件处理
    /// 这个键"最明确的一刻 —— 从这一刻重新开始记账，一次误判就不会变成永久。
    #[cfg(windows)]
    pub(crate) fn note_focus_regained(&mut self) {
        self.host_native.clear();
        // 探针/观察窗同样作废：它们的基线是**上一次**焦点下的阅读，回来的这一刻
        // 已经没有意义了。留着它只会让下一次按键被 `InFlight` 拒掉。
        self.pending = None;
    }

    /// 入口 A：插件**认识**这个键（命中了一条绑定），但能力矩阵说它不归插件做。
    ///
    /// 【为什么它要探针】这类键有可能被宿主路由给插件视图（`IPlugView::onKeyDown`）。
    /// 若宿主已经处理、我们又补一次，用户按一下 Space 会被处理两次（播放→又暂停），
    /// 表现是"按了完全没反应" —— 比现状更坏。所以先等 90 ms 看宿主会不会自己动。
    /// `verifiable` = 这个动作的后果会不会体现在 `playing` 上。
    ///
    /// 【为什么需要它】`Reading { playing }` 只能验证**传输类**动作。节拍器与本地录制
    /// 无论宿主收没收到键，`playing` 都不会翻转 —— 探针只是白付 90 ms，然后把
    /// "宿主没动"当成结论（而那个结论本来就不成立）。不可验证时直接走"跳过探针、
    /// 让一次、观察窗记不可验证"那条分支。
    ///
    /// 【为什么是 `cfg(test)`】生产路径只走 [`Self::on_key_with`]（它必须显式回答"这次
    /// 能不能验证"）。这个薄包装只服务测试 —— 留着它不 cfg，就是一条永远为真的
    /// `dead_code` 豁免。
    #[cfg(test)]
    pub(crate) fn on_key(
        &mut self,
        now: Instant,
        action: &str,
        stroke: Stroke,
        reading: Option<Reading>,
    ) -> KeyOutcome {
        self.on_key_with(now, action, stroke, reading, true)
    }

    /// 与 [`Self::on_key`] 相同，但显式声明「这次能不能验证」。
    ///
    /// 见 `verifiable` 的说明：只有调用方知道某个动作的后果会不会体现在 `playing` 上。
    pub(crate) fn on_key_with(
        &mut self,
        now: Instant,
        action: &str,
        stroke: Stroke,
        reading: Option<Reading>,
        verifiable: bool,
    ) -> KeyOutcome {
        match self.gate {
            Gate::Unavailable => {
                // 【为什么"接手"却什么也不做】前端已经判定"这个键插件用不上"。若我们
                // 回"不接手"，前端只会回落那句"当前宿主没有提供这个接口" —— 那是把
                // 用户往死路上指。这里接手，把结论留在日志里：本平台没有让路原语。
                return KeyOutcome::accepted_with(vec![Effect::Trace("unavailable")]);
            }
            Gate::Probe | Gate::Relay => {}
        }
        // 【为什么要在这里先结算过期的 pending】它的推进只由 `ui_tick` 负责，而
        // `ui_tick` 被"本实例是否 owner"门住 —— owner 短暂失败时探针永远不结算，
        // 之后**每一次**按键都拿到 `Rejected(InFlight)`，直到窗口重开。
        // 入口处先按 now 结算是唯一不依赖定时器的兜底：超时的窗口直接作废。
        self.settle_expired(now);
        self.expire_host_native(now);
        if self.host_native.contains_key(&stroke.code) {
            return KeyOutcome::rejected(RejectReason::HostNative);
        }
        // 【为什么不在这里拒修饰键】合成路径确实不能忠实转交组合键（`PostMessage` 不更新
        // 键状态），但**注入**路径可以。让原语按保真度拒绝，这一层只判断"该不该让"。
        // 单飞**只针对探针**：探针靠"基线有没有翻转"下结论，中途插进来的按键会污染基线。
        //
        // 【为什么观察窗不单飞】观察窗只回答"上一次让路成没成"，它是记账、不是闸门。
        // 让它挡住第二下，用户连按两下 Space（播 / 停）就只会生效一次 —— 而他按的
        // 是两次不同的意图。被替换掉的观察窗只是"这一次成没成"没人记账，没有代价。
        if self.pending.as_ref().is_some_and(|pending| pending.probe) {
            return KeyOutcome::rejected(RejectReason::InFlight);
        }
        if self.throttled(now) {
            return KeyOutcome::rejected(RejectReason::RateLimited);
        }
        match self.gate {
            // 【不可验证就不探针】`playing` 翻转不了的动作（节拍器 / 本地录制）等多久都
            // 得不出结论，而探针只是白付 90 ms 手感。
            // 【为什么不顺手把档位改成 Relay】"宿主是否自己处理这个键"仍然未知；改了
            // 档位，下一个**可验证**的传输键就再也不探针了 —— 那会让双触发重新出现。
            Gate::Probe if !verifiable => {
                self.record_escape(now);
                KeyOutcome::accepted_with(vec![
                    Effect::Trace("relayed-unverified"),
                    Effect::Escape {
                        action: action.to_owned(),
                        stroke,
                    },
                ])
            }
            Gate::Probe => match reading {
                Some(baseline) => {
                    self.pending = Some(Pending {
                        probe: true,
                        deadline: now + PROBE,
                        baseline: Some(baseline),
                        verifiable: true,
                        action: action.to_owned(),
                        stroke,
                    });
                    KeyOutcome::accepted()
                }
                // 没有读数就无从验证：跳过探针直接让一次，观察窗记为"不可验证"。
                // 把它当成"宿主没动"会让探针每次都误判，于是每次都多等 90 ms。
                None => {
                    self.gate = Gate::Relay;
                    self.record_escape(now);
                    self.pending = Some(Pending {
                        probe: false,
                        deadline: now + OBSERVE,
                        baseline: None,
                        verifiable: false,
                        action: action.to_owned(),
                        stroke: stroke.clone(),
                    });
                    KeyOutcome::accepted_with(vec![
                        Effect::Trace("relayed"),
                        Effect::Escape {
                            action: action.to_owned(),
                            stroke,
                        },
                    ])
                }
            },
            Gate::Relay => {
                self.record_escape(now);
                self.pending = Some(Pending {
                    probe: false,
                    deadline: now + OBSERVE,
                    baseline: reading,
                    verifiable: reading.is_some(),
                    action: action.to_owned(),
                    stroke: stroke.clone(),
                });
                KeyOutcome::accepted_with(vec![
                    Effect::Trace("relayed"),
                    Effect::Escape {
                        action: action.to_owned(),
                        stroke,
                    },
                ])
            }
            Gate::Unavailable => KeyOutcome::rejected(RejectReason::HostNative),
        }
    }

    /// 入口 B：插件**不认识**这个键（一条绑定都没命中）。
    ///
    /// 【为什么它不探针、不观察】插件本来就不处理这个键，所以不存在"插件做一次 + 宿主
    /// 又做一次"的双触发 —— 探针在这里只是白付 90 ms 手感。观察窗同理：没有"成没成"
    /// 可判，只有"发出去了"。
    pub(crate) fn on_unbound(&mut self, now: Instant, stroke: Stroke) -> KeyOutcome {
        if self.gate == Gate::Unavailable {
            return KeyOutcome::accepted_with(vec![Effect::Trace("unavailable")]);
        }
        // 同 `on_key`：入口处先结算，不依赖 `ui_tick`（见那里的说明）。
        self.settle_expired(now);
        self.expire_host_native(now);
        // 同 `on_key`：修饰键交给原语按保真度裁决。
        // 【为什么探针在飞时不投】入口 B 不探针，但与入口 A 共享同一个宿主反应：
        // 探针窗口内插进来的投递会翻转 `playing`，`tick` 把**探针那个键**误记成
        // host-native（闩的是 `pending.stroke.code`，不是实际投出去的这个键）——
        // 于是 Space 从此永远 `Rejected(HostNative)`。与 `on_key` 的单飞同一条
        // 理由，代价只是这 90 ms 里未绑定键不投、不计入限流窗口。
        if self.pending.as_ref().is_some_and(|pending| pending.probe) {
            return KeyOutcome::rejected(RejectReason::InFlight);
        }
        if self.throttled(now) {
            return KeyOutcome::rejected(RejectReason::RateLimited);
        }
        self.record_escape(now);
        KeyOutcome::accepted_with(vec![
            Effect::Trace("relayed-unbound"),
            Effect::Escape {
                action: String::new(),
                stroke,
            },
        ])
    }

    /// 20 ms tick：推进探针/观察窗。
    pub(crate) fn tick(&mut self, now: Instant, reading: Option<Reading>) -> Vec<Effect> {
        let Some(mut pending) = self.pending.take() else {
            return Vec::new();
        };

        // 读数迟到：观察窗就地升级为可验证，基线取第一次拿到的读数。
        // 【为什么不立刻判成功】刚建立的基线还没被"让路后的宿主"影响过。
        if pending.baseline.is_none() {
            match reading {
                Some(reading) => {
                    pending.baseline = Some(reading);
                    pending.verifiable = true;
                    self.pending = Some(pending);
                }
                None => {
                    if now < pending.deadline {
                        self.pending = Some(pending);
                    }
                    // 到期仍无读数：无可奉告（verifiable=false ⇒ 不下结论）。
                }
            }
            return Vec::new();
        }

        if reading.is_some_and(|reading| Some(reading) != pending.baseline) {
            if pending.probe {
                // 宿主自己动了 ⇒ 这个宿主本来就会处理**这个键**。按码记账（带时刻，
                // 见 `host_native` 的说明：永久闩会让一次误判判死一个键）。
                self.host_native.insert(pending.stroke.code, now);
                return vec![Effect::Trace("host-native")];
            }
            return vec![Effect::Trace("accepted")];
        }

        if now < pending.deadline {
            self.pending = Some(pending);
            return Vec::new();
        }

        if pending.probe {
            // 探针结论：宿主没动 ⇒ 让它一次，转入观察窗。
            self.gate = Gate::Relay;
            self.record_escape(now);
            let stroke = pending.stroke.clone();
            let action = pending.action.clone();
            self.pending = Some(Pending {
                probe: false,
                deadline: now + OBSERVE,
                baseline: pending.baseline,
                verifiable: true,
                action: pending.action,
                stroke: pending.stroke,
            });
            return vec![Effect::Trace("relayed"), Effect::Escape { action, stroke }];
        }

        // 观察窗到期、宿主仍没动。
        //
        // 【为什么这里要升级】合成消息投出去了、宿主毫无反应 —— 这是唯一能区分
        // "宿主不处理这个键"与"宿主收不到这种投递"的时刻。后者才是现场（VEGAS 的
        // `no-response` 四次全中），而它的解只有一种：下一次换成真实输入。
        // 静默仍然是**对用户**的：升级只改变下一次怎么投，不出现在界面上。
        if pending.verifiable {
            if self.escalate(pending.stroke.code, now) {
                return vec![Effect::Trace("no-response"), Effect::Trace("escalate")];
            }
            return vec![Effect::Trace("no-response")];
        }
        Vec::new()
    }

    /// 入口处结算**已过期**的探针 / 观察窗（不依赖 `ui_tick`）。
    ///
    /// 【为什么"只作废、不下结论"】过期意味着"我们没看见结果"，那是**无信息**，
    /// 不是"宿主没动"。下结论会把一次没看见记成"宿主不处理这个键"（或反之），
    /// 而那正是本模块最贵的一类错误。作废之后下一次按键重新探针一次即可。
    fn settle_expired(&mut self, now: Instant) {
        if self
            .pending
            .as_ref()
            .is_some_and(|pending| now >= pending.deadline)
        {
            self.pending = None;
        }
    }

    fn throttled(&self, now: Instant) -> bool {
        if self
            .last_escape
            .is_some_and(|at| now.duration_since(at) < MIN_ESCAPE_GAP)
        {
            return true;
        }
        self.escapes
            .iter()
            .filter(|at| now.duration_since(**at) < RATE_WINDOW)
            .count()
            >= ESCAPES_PER_WINDOW
    }

    /// 这个键的合成路径被证明无效吗（且仍在有效期内）。
    pub(crate) fn prefers_injected(&mut self, code: KeyCode) -> bool {
        self.expire_injected(Instant::now());
        self.injected.contains_key(&code)
    }

    /// 记下"合成对这个键不管用"。返回是否**新增**（用于只打一次日志）。
    fn escalate(&mut self, code: KeyCode, now: Instant) -> bool {
        self.expire_injected(now);
        match self.injected.entry(code) {
            // 已经升级过：只刷新时刻（延长它自己的有效期），不重复记日志。
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                entry.insert(now);
                false
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(now);
                true
            }
        }
    }

    fn expire_injected(&mut self, now: Instant) {
        self.injected
            .retain(|_, at| now.duration_since(*at) < ESCALATION_TTL);
    }

    fn record_escape(&mut self, now: Instant) {
        self.last_escape = Some(now);
        self.escapes.push_back(now);
        while self
            .escapes
            .front()
            .is_some_and(|at| now.duration_since(*at) >= RATE_WINDOW)
        {
            self.escapes.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(name: &str) -> KeyCode {
        KeyCode::parse(name).expect(name)
    }

    fn bare(name: &str) -> Stroke {
        Stroke {
            code: code(name),
            ctrl: false,
            shift: false,
            alt: false,
            meta: false,
        }
    }

    fn playing(playing: bool) -> Option<Reading> {
        Some(Reading { playing })
    }

    /// 探针窗口 + 观察窗的推进器：把"20 ms 一次 tick"手写成显式时间，测试因此完全确定。
    fn tick_for(
        arbiter: &mut Arbiter,
        from: Instant,
        millis: u64,
        reading: Option<Reading>,
    ) -> Vec<Effect> {
        let mut effects = Vec::new();
        let mut step = 20;
        while step <= millis {
            effects.extend(arbiter.tick(from + Duration::from_millis(step), reading));
            step += 20;
        }
        effects
    }

    fn escaped(effects: &[Effect]) -> usize {
        effects
            .iter()
            .filter(|effect| matches!(effect, Effect::Escape { .. }))
            .count()
    }

    fn traces(effects: &[Effect]) -> Vec<&'static str> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Trace(trace) => Some(*trace),
                _ => None,
            })
            .collect()
    }

    /// **不变量：宿主自己动了 ⇒ 按码闩锁，永不投递。**
    ///
    /// 【为什么这是最重要的一条】有的宿主本来就会把按键交给插件视图处理。若我们也投一次，
    /// 用户按一下 Space 会被处理两次（播放→又暂停），表现是"按了完全没反应" —— 比现状更坏。
    #[test]
    fn a_host_that_handles_the_key_itself_is_never_posted_to() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        let outcome = arbiter.on_key(start, "playback.toggle", bare("Space"), playing(false));
        assert_eq!(outcome.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&outcome.effects), 0, "探针期间不得投递");

        // 宿主自己开始播放：探针看到翻转。
        let effects = tick_for(&mut arbiter, start, 100, playing(true));
        assert_eq!(escaped(&effects), 0, "宿主已处理 ⇒ 不得投递");
        assert_eq!(traces(&effects), vec!["host-native"]);

        // 同一个键之后都不再走这条路。
        let later = start + Duration::from_secs(1);
        let outcome = arbiter.on_key(later, "playback.toggle", bare("Space"), playing(true));
        assert_eq!(
            outcome.verdict,
            KeyVerdict::Rejected(RejectReason::HostNative)
        );
        assert!(outcome.effects.is_empty());
    }

    /// **不变量：闩锁按码记账 —— 宿主认识空格，不代表它认识 F2。**
    ///
    /// 【为什么必须是按码】用一个键的观察结果锁死全部键，是把"这个宿主认识空格"
    /// 误读成"这个宿主认识一切"。那样一来，只要宿主对某一个键有反应，其余所有键
    /// （包括它根本不处理的 Home / F2）就永远不再让路。
    #[test]
    fn the_host_native_latch_is_per_key() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        arbiter.on_key(start, "playback.toggle", bare("Space"), playing(false));
        tick_for(&mut arbiter, start, 100, playing(true));
        assert_eq!(arbiter.host_native_count(), 1);

        // 另一个键照样让路。
        let later = start + Duration::from_secs(1);
        let outcome = arbiter.on_key(later, "playback.stop", bare("Enter"), playing(true));
        assert_eq!(outcome.verdict, KeyVerdict::Accepted);
        let effects = tick_for(&mut arbiter, later, 100, playing(true));
        assert_eq!(escaped(&effects), 1, "没被闩过的键必须照常让路");
    }

    /// **不变量：宿主没动 ⇒ 投递一次，并转入"以后立即投"。**
    #[test]
    fn a_host_that_ignores_the_key_gets_exactly_one_post() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        arbiter.on_key(start, "playback.toggle", bare("Space"), playing(false));

        // 90 ms 探针内不得投递。
        let early = tick_for(&mut arbiter, start, 80, playing(false));
        assert_eq!(escaped(&early), 0, "探针未到期就投递 = 双触发的来源");

        let effects = tick_for(&mut arbiter, start, 100, playing(false));
        assert_eq!(escaped(&effects), 1, "探针到期后必须且只能投一次");

        // 第二下：模式已是 Relay ⇒ 立即投，不再等 90 ms。
        let second = start + Duration::from_millis(200);
        let outcome = arbiter.on_key(second, "playback.toggle", bare("Space"), playing(false));
        assert_eq!(outcome.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&outcome.effects), 1, "Relay 模式下必须立即投递");
    }

    /// **不变量：成功与超时都只留一行日志，绝不对用户说话。**
    ///
    /// 【为什么超时也不说话】"让路没成"的下一步永远是同一个：点一下宿主窗口。而状态栏
    /// 那个位置放不下一句完整的解释（状态片是 `shrink-0`，父容器 `truncate` 会把它
    /// 从中间裁掉）。与其给一句被裁掉一半的警告，不如把事实留在日志与诊断包里。
    #[test]
    fn a_silent_success_and_a_silent_timeout() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        arbiter.on_key(start, "playback.toggle", bare("Space"), playing(false));
        tick_for(&mut arbiter, start, 100, playing(false));

        // 宿主动起来了：观察窗判成功。
        let success = tick_for(
            &mut arbiter,
            start + Duration::from_millis(100),
            60,
            playing(true),
        );
        assert_eq!(traces(&success), vec!["accepted"]);

        // 再来一次，这次宿主一直不动：观察窗到期后只记一行。
        let second = start + Duration::from_secs(1);
        arbiter.on_key(second, "playback.toggle", bare("Space"), playing(true));
        let timeout = tick_for(&mut arbiter, second, 460, playing(true));
        // 第一次超时：记账 + **升级**（下一次这个键改走注入）。两者都只进日志。
        assert_eq!(traces(&timeout), vec!["no-response", "escalate"]);
        assert_eq!(escaped(&timeout), 0, "观察窗只记账，不再投递");
        assert!(arbiter.prefers_injected(code("Space")));

        // 同一个动作再失败一次：照常记账，但不再重复升级。
        let third = start + Duration::from_secs(3);
        arbiter.on_key(third, "playback.toggle", bare("Space"), playing(true));
        let again = tick_for(&mut arbiter, third, 460, playing(true));
        assert_eq!(traces(&again), vec!["no-response"]);
    }

    /// **不变量：探针期间不接第二下；观察窗期间照接（连按 = 两次意图）。**
    #[test]
    fn a_second_key_during_the_probe_is_dropped_but_not_during_observation() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        arbiter.on_key(start, "playback.toggle", bare("Space"), playing(false));

        let during_probe = arbiter.on_key(
            start + Duration::from_millis(40),
            "playback.toggle",
            bare("Space"),
            playing(false),
        );
        assert_eq!(
            during_probe.verdict,
            KeyVerdict::Rejected(RejectReason::InFlight)
        );
        assert!(during_probe.effects.is_empty());

        // 探针到期 ⇒ 投递一次，转入观察窗。
        let posted = tick_for(&mut arbiter, start, 100, playing(false));
        assert_eq!(escaped(&posted), 1);

        // 观察窗期间的第二次按键：照接、立即投递（连按两下 = 播 / 停）。
        let during_observe = arbiter.on_key(
            start + Duration::from_millis(200),
            "playback.toggle",
            bare("Space"),
            playing(false),
        );
        assert_eq!(during_observe.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&during_observe.effects), 1);
    }

    /// **不变量：连按与高频都被限流，且限流期间不提示。**
    #[test]
    fn bursts_are_rate_limited_without_nagging() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        arbiter.on_key(start, "playback.toggle", bare("Space"), playing(false));
        tick_for(&mut arbiter, start, 100, playing(false));
        tick_for(&mut arbiter, start, 500, playing(false)); // 让观察窗走完

        // 距上次投递不到 60 ms：限流。
        let outcome = arbiter.on_key(
            start + Duration::from_millis(120),
            "playback.toggle",
            bare("Space"),
            playing(false),
        );
        assert_eq!(
            outcome.verdict,
            KeyVerdict::Rejected(RejectReason::RateLimited)
        );
        assert!(outcome.effects.is_empty(), "限流不该顺带提示用户");
    }

    /// **不变量：没有读数时跳过探针，直接让一次，并且绝不因此下结论。**
    #[test]
    fn a_missing_reading_skips_the_probe_and_stays_silent() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        let outcome = arbiter.on_key(start, "playback.toggle", bare("Space"), None);
        assert_eq!(outcome.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&outcome.effects), 1, "没有读数时直接让一次");

        let effects = tick_for(&mut arbiter, start, 460, None);
        assert_eq!(traces(&effects), Vec::<&str>::new(), "不可验证就无可奉告");
    }

    /// **不变量：读数迟到时观察窗就地升级为可验证，基线取第一次拿到的读数。**
    #[test]
    fn a_late_reading_upgrades_the_observation_window() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        arbiter.on_key(start, "playback.toggle", bare("Space"), None);
        // 100 ms 时读数出现（此时基线 = false）；之后宿主动了 ⇒ 成功。
        let effects = tick_for(&mut arbiter, start, 100, playing(false));
        assert_eq!(traces(&effects), Vec::<&str>::new());
        let effects = tick_for(
            &mut arbiter,
            start + Duration::from_millis(100),
            200,
            playing(true),
        );
        assert_eq!(traces(&effects), vec!["accepted"]);
    }

    /// **不变量：PassThrough 平台不付探针的成本。**
    #[test]
    fn pass_through_platforms_relay_immediately() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::PassThrough);
        let outcome = arbiter.on_key(start, "playback.toggle", bare("Space"), playing(false));
        assert_eq!(escaped(&outcome.effects), 1, "PassThrough 必须立即让路");
    }

    /// **不变量：Unavailable 平台接手但什么都不做，只留一行日志。**
    #[test]
    fn unavailable_platforms_accept_without_posting_or_speaking() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Unavailable);
        let outcome = arbiter.on_key(start, "playback.toggle", bare("Space"), playing(false));
        assert_eq!(outcome.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&outcome.effects), 0, "本平台没有原语，不得假装投递");
        assert_eq!(traces(&outcome.effects), vec!["unavailable"]);

        let unbound = arbiter.on_unbound(start, bare("F2"));
        assert_eq!(unbound.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&unbound.effects), 0);
    }

    /// **不变量：带修饰的键照让，但只能走注入。**
    ///
    /// 【为什么不再一律拒绝】合成消息确实不能忠实转交组合键（不更新异步键状态，
    /// `Ctrl+Home` 会被读成 `Home`）。但**注入**可以 —— 于是"带修饰"从"拒绝的理由"
    /// 变成"必须走注入的理由"，由原语按保真度裁决（见 `windows::escape`）。状态机
    /// 只负责"该不该让"。
    #[test]
    fn a_modified_stroke_is_relayed_and_left_to_the_primitive() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        let mut stroke = bare("Space");
        stroke.ctrl = true;
        // 入口 A：先探针（组合键同样可能被宿主自己处理），探针过后才投。
        let outcome = arbiter.on_key(start, "playback.toggle", stroke.clone(), playing(false));
        assert_eq!(outcome.verdict, KeyVerdict::Accepted);
        let relayed = tick_for(&mut arbiter, start, 120, playing(false));
        assert_eq!(escaped(&relayed), 1, "探针到期后必须真的投一次");

        // 入口 B：未绑定的组合键直接投（换一个更晚的时刻：让路的硬间隔是 60 ms）。
        let later = start + Duration::from_secs(1);
        let unbound = arbiter.on_unbound(later, stroke);
        assert_eq!(unbound.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&unbound.effects), 1);
    }

    /// **不变量：升级只作用于**那一个**失败过的键。**
    ///
    /// 【为什么按码而不是全局】一次误判（宿主当时正忙 / 弹了模态框）不该让**所有**
    /// 键都改走更贵的注入路径 —— 焦点租借是有代价的。按码记账，代价就只落在真正
    /// 出问题的那个键上。
    #[test]
    fn escalation_is_scoped_to_the_key_that_failed() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        arbiter.on_key(start, "playback.toggle", bare("Space"), playing(true));
        // 90 ms 探针：宿主没动 ⇒ 让一次（进入观察窗）。
        assert_eq!(
            traces(&tick_for(&mut arbiter, start, 120, playing(true))),
            vec!["relayed"]
        );
        // 400 ms 观察窗到期：宿主仍没动 ⇒ 记账 + 升级。
        let timeout = tick_for(
            &mut arbiter,
            start + Duration::from_millis(120),
            460,
            playing(true),
        );
        assert_eq!(traces(&timeout), vec!["no-response", "escalate"]);
        assert!(arbiter.prefers_injected(code("Space")));
        assert!(
            !arbiter.prefers_injected(code("F2")),
            "别的键不该为这一次失败买单"
        );
    }

    /// **不变量：升级不会在记完之后立刻消失。**
    ///
    /// 【为什么只钉这一条】记账用的是真实时钟（`prefers_injected` 内部取
    /// `Instant::now`），过期时间 120 s —— 测试里既不能等，也不该改系统时间。
    /// 这里钉的是"刚记下就一定生效"，过期由 `ESCALATION_TTL` 的常量本身表达。
    #[test]
    fn an_escalation_survives_the_next_lookup() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        arbiter.on_key(start, "playback.toggle", bare("Space"), playing(true));
        tick_for(&mut arbiter, start, 120, playing(true));
        tick_for(
            &mut arbiter,
            start + Duration::from_millis(120),
            460,
            playing(true),
        );
        assert!(arbiter.prefers_injected(code("Space")));
        assert!(arbiter.prefers_injected(code("Space")));
    }

    /// **不变量：未绑定的键直接投，不付探针的 90 ms，也不进观察窗。**
    #[test]
    fn unbound_keys_are_posted_immediately_and_never_probed() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        let outcome = arbiter.on_unbound(start, bare("F2"));
        assert_eq!(outcome.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&outcome.effects), 1, "未绑定的键没有双触发风险");
        assert_eq!(traces(&outcome.effects), vec!["relayed-unbound"]);

        // 观察窗里没有任何待办：tick 不会产出成功/超时的结论。
        let after = tick_for(&mut arbiter, start, 460, playing(false));
        assert_eq!(traces(&after), Vec::<&str>::new());

        // 连按两下 = 两次意图，第二下不被"探针单飞"吃掉。
        let second = arbiter.on_unbound(start + Duration::from_millis(120), bare("F2"));
        assert_eq!(second.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&second.effects), 1);
    }

    /// **不变量：探针在飞时，未绑定键不投递、也不计入限流窗口。**
    ///
    /// 【为什么钉死】入口 B 虽不探针，但它与入口 A 共享宿主反应：探针窗口内投出去
    /// 的键会翻转 `playing`，`tick` 会把**探针那个键**误记成 host-native（闩的是
    /// `pending.stroke.code`）—— 于是 Space 从此永远不再让路。这 90 ms 里让一让，
    /// 比污染基线便宜得多。
    #[test]
    fn an_unbound_key_yields_while_a_probe_is_in_flight() {
        let start = Instant::now();
        let mut arbiter = Arbiter::new(Fidelity::Synthetic);
        // 入口 A 先启动一枚探针（Space，基线 playing=false）。
        let probe = arbiter.on_key(start, "transport.playPause", bare("Space"), playing(false));
        assert_eq!(probe.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&probe.effects), 0, "探针期间不投递");

        // 探针窗口内的未绑定键：拒为 InFlight，且不得记账 —— 否则下面限流会让它失败。
        let during = arbiter.on_unbound(start + Duration::from_millis(30), bare("F2"));
        assert_eq!(during.verdict, KeyVerdict::Rejected(RejectReason::InFlight));
        assert_eq!(escaped(&during.effects), 0);

        // 探针到期、宿主没动 ⇒ 转入 Relay 并投递 Space（观察窗同时启动）。
        let effects = tick_for(&mut arbiter, start, 120, playing(false));
        assert_eq!(escaped(&effects), 1, "探针到期应转投");

        // 观察窗在飞（非探针）不挡入口 B；等过 60 ms 限流间隔后 F2 立即可投 ——
        // 证明被拒的那次没有悄悄记进限流窗口。
        let after = arbiter.on_unbound(start + Duration::from_millis(200), bare("F2"));
        assert_eq!(after.verdict, KeyVerdict::Accepted);
        assert_eq!(escaped(&after.effects), 1);
    }
}
