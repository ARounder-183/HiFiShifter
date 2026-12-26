//! 磁带帧 → 工程帧的映射：把"喂进来第几帧"翻译成"工程第几帧"。
//!
//! 【为什么必须有这一层】捕获通路的"位置"只有一个数，却被同时当成两种东西：
//!
//!   * **磁带走带位置**（喂入域）：这条喂入流从第一块起数到现在的帧号，永远从 0 起；
//!   * **工程时间**（工程域）：这一帧在工程里究竟落在哪一秒。
//!
//! 钉住喂入流（VEGAS 的预览与 Render As）里宿主**不报位置**，于是工程时间只能由
//! 映射给出。第四轮把"喂入域的 0"当成"工程 0"（`HFS_PINNED_ORIGIN` 的默认），
//! 第三轮把"首块 raw"当成工程起点 —— 两个都不对，因为真起点既不在宿主读数里，
//! 也不在自造的 0 上，它在**捕获片段自己身上**：
//!
//! `text
//! project_frame(t) = clip_start_frame + (t - clip_source_start_frame)
//! `
//!
//! 【为什么是分段表】一次录制可能被洞切成几片（宿主停播、位置跳跃），补录还会让
//! 同一份素材带上第二条 take。每一片各有自己的 `(clip_start, clip_source_start)`。
//! 一张"起点 + 长度"的表能同时表达全部片段，而单个 `origin` 只能表达一片。
//!
//! 【为什么读方必须无锁】音频线程每一块都要问一次"这一块在工程哪一段"。取锁就会把
//! 一次录制变成一次互斥量竞争，而竞争的另一方是 UI 读数 —— 那正是第四轮
//! `FeedTimeline` 的教训。这里用 seqlock：写方（promote / 投影重建，非音频线程）
//! 极少发生，读方（音频线程）只做有界次数的重试，失败就诚实地回答"没有映射"。

use crate::anchor_probe::{self, ProbeBlock, ProbeOutcome, ProbeVerdict, TapeProbe};
use hifishifter_plugin_core::sync::MutexExt;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// 映射表能容纳的片段数。
///
/// 【为什么是 16】一次录制的段是 8 秒定长，洞与补录各占一片；16 片覆盖了"几分钟
/// 的录制 + 若干次补录"。超出时**截断而不是扩容**：多出来的片段映射不到，读方会
/// 得到"没有映射"并退回直通 —— 一个可观测的降级，而不是一个静默的错位。
pub const PROJECT_MAP_SLOTS: usize = 16;

/// 表里的一段：磁带帧区间 `[tape_start, tape_end)` 对应工程帧
/// `project_start + (t - tape_start)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectMapSegment {
    pub tape_start: i64,
    pub tape_end: i64,
    pub project_start: i64,
    /// 这一片属于哪一次录制（take 号）。只用于多 take 时的消歧。
    pub take: u64,
}

impl ProjectMapSegment {
    /// 本段覆盖多少帧。
    pub fn frames(&self) -> i64 {
        self.tape_end.saturating_sub(self.tape_start)
    }

    /// 工程区间 `[project_start, project_start + frames)`。
    pub fn project_end(&self) -> i64 {
        self.project_start.saturating_add(self.frames())
    }

    /// 这一帧磁带位置是否落在本段里。
    pub fn covers(&self, tape_frame: i64) -> bool {
        tape_frame >= self.tape_start && tape_frame < self.tape_end
    }
}

/// "喂入域的第 0 帧在工程哪里"的**选择策略**（环境变量 `HFS_CAPTURE_ANCHOR`）。
///
/// 【为什么这是一个可切换的判据】锚点是本轮唯一改变声音位置的决定，而三种答案在产物上
/// **完全同形**（都是"某段音频出现在错误的时间上"）：
///
///   * `Auto`（默认）：**有证据才定锚**。传输域里宿主读数落在片段的工程窗口内 ⇒
///     它就是播放头；**钉住域里 `hint` 不是位置证据**（VEGAS Render As 会把它留在
///     上一次光标上），只有内容探测判出并连续两块确认 ⇒ `Content`；没有证据 ⇒
///     **没有锚点**（输出直通）。**不再退回片段起点** —— 「渲染从片段起点开始」只是
///     猜测，而预览可以从片段外起播、Render As 也可以从片段外开始。
///   * `Playhead`：强制播放头（现场对照：渲染也会"跟着播放头跑"）。
///   * `Clip`：强制片段起点（现场 A/B 对照；不再是 Auto 的回退）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AnchorPolicy {
    #[default]
    Auto,
    Playhead,
    Clip,
    /// **只接受内容判定**：探测未决时宁可直接通，也不猜一个位置。
    ///
    /// 【为什么需要它】它是一条**不猜**的对照，让「猜错了」与「没猜」在产物上分开。
    /// 钉住域的 `Auto` 现在已经是同样的证据规则；传输域与强制 `Playhead` / `Clip`
    /// 仍保留位置规则。
    Content,
}

impl AnchorPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Playhead => "playhead",
            Self::Clip => "clip",
            Self::Content => "content",
        }
    }
}

/// 这次锚点求解发生在哪个域。
///
/// 【为什么域必须是类型，而不是注释】同一个 `hint` 在两个域里是两种证据：
///
///   * `Transport`：宿主在报一个会走的位置，读数可以当位置证据；
///   * `Pinned`：宿主把 `projectTimeSamples` 钉住，读数只是最后一个数，
///     不是位置（VEGAS 的 Render As 会把它留在上一次的光标上）。
///
/// 把域写成参数，钉住域里的 `Auto` 才可能在类型层面被禁止把 `hint` 当锚。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorPositionDomain {
    /// 宿主在报一个会走的位置（`HostClock` 的域）。
    Transport,
    /// 宿主把 `projectTimeSamples` 钉住（`feed_local` 的域）。
    Pinned,
}

/// 锚点是从哪条证据来的。
///
/// 【为什么必须能在日志里读出来】"这一块被当成工程哪一段"是本轮唯一的判断，而判断的
/// **依据**与判断本身是两件事：读数相同、依据不同，下一次改动就会把它做错。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorSource {
    /// 宿主在**传输域**报的位置落在片段的工程窗口里 ⇒ 它就是播放头；或现场 A/B
    /// 强制 `Playhead`。钉住域的 `Auto` 不再产生这个来源。
    Playhead,
    /// **强制**片段起点（`HFS_CAPTURE_ANCHOR=clip` 的现场 A/B 对照；`Auto` 不再回退到它）。
    Clip,
    /// **内容判定**：把这一块与素材本身逐点比过，`project_zero` 就是实测的那个位置。
    ///
    /// 【为什么它必须是一个独立的来源】它与前两个回答的是不同的问题：前两个问
    /// 「宿主说的这个数落在窗口里吗」（位置），这一个问「这段内容在素材的哪一处」
    /// （身份）。一个数的位置，不能回答它是什么。
    Content,
}

impl AnchorSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Playhead => "playhead",
            Self::Clip => "clip",
            Self::Content => "content",
        }
    }

    pub fn code(self) -> u8 {
        match self {
            Self::Playhead => 1,
            Self::Clip => 2,
            Self::Content => 3,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Playhead),
            2 => Some(Self::Clip),
            3 => Some(Self::Content),
            _ => None,
        }
    }
}

/// 一条钉住喂入流的**工程锚点**：喂入域第 0 帧落在工程的哪一帧。
///
/// 【为什么必须是一个显式的值】此前"喂入域的 0 在工程哪里"这个答案藏在映射公式里
/// （隐含假设 = 片段起点），没有人能单独审阅它、断言它，也没有任何一行日志说出它。
/// 提成一个值之后，它有了三样东西：来源、日志、测试。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedAnchor {
    /// 喂入域 0 ⇒ 工程帧。
    pub project_zero: i64,
    /// 本条喂入流还能走多远（帧）。越界即"没有映射"（输出退回直通）。
    pub feed_end: i64,
    /// 这一片属于哪个 take（多 take 消歧 + 诊断）。
    pub take: u64,
    pub source: AnchorSource,
}

impl FeedAnchor {
    /// 本帧是否落在这条喂入流的覆盖范围内。
    pub fn covers(&self, feed_tape: i64) -> bool {
        feed_tape >= 0 && feed_tape < self.feed_end
    }

    /// 喂入帧 → 工程帧。越界回答 `None`（调用方据此退回直通）。
    pub fn project(&self, feed_tape: i64) -> Option<i64> {
        if !self.covers(feed_tape) {
            return None;
        }
        Some(self.project_zero.saturating_add(feed_tape))
    }
}

/// 无锁的分段映射表（seqlock）。
///
/// 【为什么不直接存一个 `FeedAnchor`】"当前是哪一片"取决于**这一块**的喂入帧号，
/// 而磁带帧号每块都在变。表是唯一能一次回答"任意磁带帧落在哪一片"的形状。
pub struct ProjectMapCell {
    /// 偶数 = 稳定，奇数 = 正在写。
    epoch: AtomicU64,
    len: AtomicUsize,
    revision: AtomicU64,
    tape_start: [AtomicI64; PROJECT_MAP_SLOTS],
    tape_end: [AtomicI64; PROJECT_MAP_SLOTS],
    project_start: [AtomicI64; PROJECT_MAP_SLOTS],
    take: [AtomicU64; PROJECT_MAP_SLOTS],
    /// 内容定位器的**叶子槽**（见 [`crate::anchor_probe`]）。
    ///
    /// 【为什么是 `Mutex` 而不是原子】它装的是一个 `Arc<TapeProbe>`，而 `Arc` 没有
    /// 安全的原子换法（`AtomicPtr` 要自己管引用计数）。纪律是**叶子锁**：锁内只做
    /// 一次 `clone()`，任何相关运算都在锁外。音频线程只在「这条流还没定稿」的块上
    /// 取一次，定稿之后一次都不取。
    probe: Mutex<Option<Arc<TapeProbe>>>,
}

impl Default for ProjectMapCell {
    fn default() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            len: AtomicUsize::new(0),
            revision: AtomicU64::new(0),
            tape_start: std::array::from_fn(|_| AtomicI64::new(0)),
            tape_end: std::array::from_fn(|_| AtomicI64::new(0)),
            project_start: std::array::from_fn(|_| AtomicI64::new(0)),
            take: std::array::from_fn(|_| AtomicU64::new(0)),
            probe: Mutex::new(None),
        }
    }
}

/// 读方最多重试几次。
///
/// 【为什么是有界重试而不是自旋】音频线程**不允许**无界自旋。写方一次发布只有十几个
/// 原子写，撞上的概率极低；撞上两次以上就说明读方在一个极窄的窗口里反复被打断 ——
/// 那时最诚实的答案是"没有映射"（输出退回直通），而不是继续等。
const READ_ATTEMPTS: usize = 4;

impl ProjectMapCell {
    /// 发布一份新表（**只允许非音频线程**：promote / 投影重建）。
    pub fn publish(&self, revision: u64, segments: &[ProjectMapSegment]) {
        self.epoch.fetch_add(1, Ordering::AcqRel);
        let len = segments.len().min(PROJECT_MAP_SLOTS);
        for (index, segment) in segments.iter().take(len).enumerate() {
            self.tape_start[index].store(segment.tape_start, Ordering::Relaxed);
            self.tape_end[index].store(segment.tape_end, Ordering::Relaxed);
            self.project_start[index].store(segment.project_start, Ordering::Relaxed);
            self.take[index].store(segment.take, Ordering::Relaxed);
        }
        self.len.store(len, Ordering::Relaxed);
        self.revision.store(revision, Ordering::Relaxed);
        self.epoch.fetch_add(1, Ordering::AcqRel);
    }

    /// 清空（清空素材 / 新建工程）。
    pub fn clear(&self) {
        self.publish(0, &[]);
    }

    /// 当前表的代次（诊断）。
    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    /// 表里有几段。
    pub fn len(&self) -> usize {
        self.len.load(Ordering::Acquire).min(PROJECT_MAP_SLOTS)
    }

    /// 表是否为空。
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// **本喂入流的工程锚点**：喂入域第 0 帧在工程哪里。
    ///
    /// `hint` 是宿主在**这一块**报的位置（`projectTimeSamples`）。它的可信度取决于
    /// 宿主此刻在做什么：
    ///
    ///   * Transport 域：宿主在报一个会走的位置，读数可以当位置证据；
    ///   * Pinned 域（`feed_local`：VEGAS 预卷 / Render As）：宿主把读数钉住，
    ///     它可能停在最后一次光标上 —— 即使落在片段窗口内，也不是位置证据。
    ///
    /// 这个便捷入口没有 block，因此没有内容证据；它按 **Pinned 域** 求解。`Auto`
    /// 在这里返回 `None`（输出直通），等 `anchor_probed` 的内容判定；强制
    /// `Playhead` / `Clip` 仍按 A/B 语义工作。**不退回片段起点**：那是从未被验证
    /// 的猜测（预览可以从片段外起播、Render As 也可以从片段外开始）。
    ///
    /// 读方撞上写方、或表为空时返回 `None` —— 调用方据此退回直通，而不是猜一个位置。
    pub fn anchor(&self, hint: i64, policy: AnchorPolicy) -> Option<FeedAnchor> {
        // 【为什么这里是 Pinned】这个方法没有 block，也就没有内容证据；它服务的是
        // 钉住喂入流的求解（生产路径走 `anchor_probed`）。`Auto` 在钉住域里不拿
        // `hint` 当锚 —— 否则旧的位置兜底会从这个便捷入口重新长回来。
        self.anchor_probed(hint, policy, None, AnchorPositionDomain::Pinned)
            .anchor
    }

    /// 与 [`Self::anchor`] 相同，但允许**用内容回答位置**（见 [`crate::anchor_probe`]）。
    ///
    /// 【为什么把结论与锚点一起交出去】调用方要写两行日志（`feed begin` 的 `probe=`
    /// 与独立的 `anchor probe:` 行），而这两行都必须能回答「为什么这次没按内容判」。
    /// 把 verdict 丢掉，那个问题就只剩「anchor=playhead」一个词 —— 那正是本轮之前的
    /// 现场。
    pub fn anchor_probed(
        &self,
        hint: i64,
        policy: AnchorPolicy,
        block: Option<ProbeBlock<'_>>,
        domain: AnchorPositionDomain,
    ) -> AnchorOutcome {
        let Some((segments, len)) = self.read_segments() else {
            return AnchorOutcome::default();
        };
        let segments = &segments[..len];
        // 【诊断：这一块本来会不会因 hint ∈ 窗口得到 Playhead】只有 `Auto` + `Pinned`
        // 会被域规则压掉。计数在调用方（`playback::feed_anchor`）的 StreamGeometry 里；
        // 这里把判断带出去，现场就能回答「位置规则是否曾经想锚在 hint 上」。
        let position_anchor_suppressed = matches!(policy, AnchorPolicy::Auto)
            && domain == AnchorPositionDomain::Pinned
            && containing_anchor(segments, hint).is_some();
        // 【强制策略与关闭开关都走位置规则】`HFS_CAPTURE_ANCHOR=playhead|clip` 是现场
        // 对照用的强制值；`HFS_CAPTURE_PROBE=off` 是一键退回第七轮行为。两者都不该被
        // 内容判定绕过 —— 否则「一键对照」就不成立了。**但是 Auto 在钉住域里不能
        // 退回 hint 锚**：关掉探测只是不跑内容，不是重新打开位置兜底。
        if matches!(policy, AnchorPolicy::Playhead | AnchorPolicy::Clip)
            || !anchor_probe::probe_enabled()
        {
            return AnchorOutcome {
                anchor: positional_anchor(segments, hint, policy, domain),
                probe: None,
                content_candidate: None,
                position_anchor_suppressed,
            };
        }
        if let (Some(block), Some(probe)) = (block, self.probe_snapshot()) {
            // 【两个假设先测】片段起点与宿主读数 —— 它们覆盖了现场的全部历史用例。
            let mut hypotheses = [0_i64; 2];
            let mut count = 0_usize;
            if let Some(earliest) = earliest_segment(segments) {
                hypotheses[count] = earliest.project_start;
                count += 1;
            }
            if hint >= 0 {
                hypotheses[count] = hint;
                count += 1;
            }
            let verdict = anchor_probe::locate(
                &block,
                &probe.envelope,
                probe.samples.left(),
                probe.samples.right(),
                &hypotheses[..count],
            );
            // 【候选准入】只有 `Content` 可以成为候选。`Ambiguous` 是
            // `score − second < margin` 的告警：重复素材上的多个近等峰可能连续
            // 几块给出同一个假零点，所以它**不是**证据，既不能建候选也不能参与确认。
            // 它仍随 `probe` 一起交给调用方做诊断。
            let content_candidate = match verdict.outcome {
                ProbeOutcome::Content if verdict.score >= anchor_probe::probe_min_score() => {
                    anchor_at(segments, verdict.offset, block.frames_before)
                }
                _ => None,
            };
            let anchor = if verdict.outcome == ProbeOutcome::Content {
                // 【内容说得出位置，但映射表里没有那一片】这不是位置规则能补的，退回
                // 位置规则并把 verdict 一起交出去（日志里能看到 offset 与分数的矛盾）。
                content_candidate
            } else {
                None
            };
            return AnchorOutcome {
                anchor: anchor.or_else(|| positional_anchor(segments, hint, policy, domain)),
                probe: Some(verdict),
                content_candidate,
                position_anchor_suppressed,
            };
        }
        AnchorOutcome {
            anchor: positional_anchor(segments, hint, policy, domain),
            probe: None,
            content_candidate: None,
            position_anchor_suppressed,
        }
    }

    /// 发布（或撤销）内容定位器。**只允许非音频线程**，且必须与样本**同一次**发布。
    pub fn publish_probe(&self, probe: Option<Arc<TapeProbe>>) {
        *self.probe.lock_or_recover() = probe;
    }

    /// 取一份定位器的引用（叶子锁：锁内只有一次 `clone()`）。
    fn probe_snapshot(&self) -> Option<Arc<TapeProbe>> {
        hifishifter_plugin_core::sync::try_lock_or_recover(&self.probe)
            .and_then(|slot| slot.clone())
    }

    /// 一次 seqlock 读：把整张表拷进定长数组（**不在读区里跑探测**）。
    ///
    /// 【为什么要把读与算分开】探测要几百微秒；放在读区里会让写方（投影重建）每撞一次
    /// 就让我们重试一次、重算一遍。表只有 16 段，先拷出来再算，代价是 16 个 i64。
    fn read_segments(&self) -> Option<([ProjectMapSegment; PROJECT_MAP_SLOTS], usize)> {
        for _ in 0..READ_ATTEMPTS {
            let before = self.epoch.load(Ordering::Acquire);
            if before & 1 == 1 {
                continue;
            }
            let len = self.len.load(Ordering::Relaxed).min(PROJECT_MAP_SLOTS);
            let mut segments = [ProjectMapSegment {
                tape_start: 0,
                tape_end: 0,
                project_start: 0,
                take: 0,
            }; PROJECT_MAP_SLOTS];
            for (index, segment) in segments.iter_mut().take(len).enumerate() {
                segment.tape_start = self.tape_start[index].load(Ordering::Relaxed);
                segment.tape_end = self.tape_end[index].load(Ordering::Relaxed);
                segment.project_start = self.project_start[index].load(Ordering::Relaxed);
                segment.take = self.take[index].load(Ordering::Relaxed);
            }
            let after = self.epoch.load(Ordering::Acquire);
            if before == after {
                return Some((segments, len));
            }
        }
        None
    }
}

/// 一次锚点求解的完整产物：锚点 + 内容探测的结论。
///
/// 【为什么两者一起交出去】调用方要写两行日志，而它们回答的是两个不同的问题：
/// 「这一块被当成工程哪一段」与「凭什么」。只要锚点，第二行就只剩一个 `anchor=` 词 ——
/// 那正是本轮之前的现场。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AnchorOutcome {
    /// `None` = 这一轮没有锚点（映射表为空 / 正在写 / 静音块还没定稿）。
    pub anchor: Option<FeedAnchor>,
    /// `None` = 这一轮没跑内容探测（强制策略 / 关掉开关 / 没有素材）。
    pub probe: Option<ProbeVerdict>,
    /// 内容探测给出的**候选**：仅 `ProbeOutcome::Content`，且 best offset 落在某一片上。
    ///
    /// 【它不是锚】候选还必须由调用方用独立 `Content` 块确认；在确认前不得写任何
    /// `anchor_*`。`Ambiguous` 永远不是候选：它表示这个位置不唯一，重复素材可能
    /// 连续几块给出同一个假零点。
    pub content_candidate: Option<FeedAnchor>,
    /// 这一块本来会因 `hint` 落在片段窗口内得到 `AnchorSource::Playhead`，但被
    /// 钉住域的域规则压掉了。诊断用；它回答「位置规则是否曾经想锚在 hint 上」。
    pub position_anchor_suppressed: bool,
}

/// 只有传输域的 `Auto` 才允许把「hint 落在窗口里」当位置证据。
///
/// 【为什么把域判断放在唯一的出口】`anchor_probed` 有两个返回位置锚的出口
/// （`!probe_enabled` 的早退与 probe 之后的 `or_else`）。任何一处直接调
/// `position_anchor` 都会让钉住域重新接受 hint；让两处共用这个 helper，域规则
/// 才不会只修一半。
fn positional_anchor(
    segments: &[ProjectMapSegment],
    hint: i64,
    policy: AnchorPolicy,
    domain: AnchorPositionDomain,
) -> Option<FeedAnchor> {
    match policy {
        AnchorPolicy::Playhead | AnchorPolicy::Clip => position_anchor(segments, hint, policy),
        AnchorPolicy::Auto if domain == AnchorPositionDomain::Transport => {
            containing_anchor(segments, hint)
        }
        _ => None,
    }
}

/// 「位置规则」的锚点：只给显式 `Playhead` / `Clip` 强制策略用。
///
/// 传输域的 `Auto` 由 `positional_anchor` 直接走 `containing_anchor`（只认窗口内
/// 的播放头，不回退片段起点）；钉住域的 `Auto` 根本不走位置规则。
///
/// 【为什么 Auto 不再退回片段起点】`earliest` 回答的是「渲染大概从片段起点开始」——
/// 一个从未被验证的假设。VEGAS 的预览可以从片段外起播、Render As 也可以从片段外
/// 开始：那时 `hint` 是合法的播放头但落在窗口外，旧判据把它判成噪声、再退回
/// `earliest`，于是 0.683 s 的预卷被读成片段开头、整段渲染被平移。没有证据时唯一
/// 诚实的答案是没有锚点（输出直通）—— 内容探测会在后面的块上继续试（`anchor_source
/// == 0` 时每块都试），直到某一块对上素材。
fn position_anchor(
    segments: &[ProjectMapSegment],
    hint: i64,
    policy: AnchorPolicy,
) -> Option<FeedAnchor> {
    let earliest = earliest_anchor(segments);
    let containing = containing_anchor(segments, hint);
    let playhead = matches!(policy, AnchorPolicy::Playhead) && hint >= 0;
    match policy {
        AnchorPolicy::Clip => earliest,
        // 【强制播放头】没有片段包含它时也要按播放头建锚：那是这条开关的唯一用途 ——
        // 现场对照「渲染是不是也跟着播放头跑」。
        AnchorPolicy::Playhead if playhead => containing.or_else(|| {
            earliest.map(|anchor| FeedAnchor {
                project_zero: hint,
                // 已经越过片段的起点时，剩余长度就是片段剩余长度；落在起点之前时整片
                // 都还没用到（consumed 夹到 0）。
                feed_end: anchor
                    .feed_end
                    .saturating_sub(hint.saturating_sub(anchor.project_zero).max(0)),
                take: anchor.take,
                source: AnchorSource::Playhead,
            })
        }),
        AnchorPolicy::Playhead => containing,
        // 【位置规则不再包含 Auto】传输域的 Auto 由 `positional_anchor` 调
        // `containing_anchor`；钉住域的 Auto 根本没有位置锚。这里只处理强制策略。
        AnchorPolicy::Auto | AnchorPolicy::Content => None,
    }
}

/// 工程上最早的一片（`Clip` 强制策略的答案，也是内容探测的「片段起点」假设）。
fn earliest_anchor(segments: &[ProjectMapSegment]) -> Option<FeedAnchor> {
    segments
        .iter()
        .filter(|segment| segment.frames() > 0)
        .min_by_key(|segment| (segment.project_start, segment.take))
        .map(|segment| FeedAnchor {
            project_zero: segment.project_start,
            feed_end: segment.frames(),
            take: segment.take,
            source: AnchorSource::Clip,
        })
}

/// 宿主读数落在片段的工程窗口里时给出的播放头锚。
///
/// 【谁可以调用它】传输域的 `Auto` 与强制 `Playhead`；钉住域的 `Auto` 只能把它
/// 当 suppressed 诊断，不得拿返回值当锚。
fn containing_anchor(segments: &[ProjectMapSegment], hint: i64) -> Option<FeedAnchor> {
    segments.iter().find_map(|segment| {
        let frames = segment.frames();
        if frames <= 0 {
            return None;
        }
        let project_end = segment.project_end();
        (hint >= segment.project_start && hint < project_end).then_some(FeedAnchor {
            project_zero: hint,
            feed_end: project_end.saturating_sub(hint),
            take: segment.take,
            source: AnchorSource::Playhead,
        })
    })
}

/// 工程上最早的那一片（内容探测的「片段起点」假设就用它）。
fn earliest_segment(segments: &[ProjectMapSegment]) -> Option<&ProjectMapSegment> {
    segments
        .iter()
        .filter(|segment| segment.frames() > 0)
        .min_by_key(|segment| (segment.project_start, segment.take))
}

/// 把「喂入流第 0 帧在工程第 `offset` 帧」变成一个 `FeedAnchor`。
///
/// 【`feed_end` 怎么算】它回答「这条流还能走多远」，因此必须是**这一片剩余的长度**：
/// `segment.project_end() - offset`。用片段的整段长度会让流走出片段之后仍然「有映射」，
/// 输出把片段之后的内容当成片段的一部分继续处理 —— 那比直通糟得多。
fn anchor_at(
    segments: &[ProjectMapSegment],
    offset: i64,
    frames_before: i64,
) -> Option<FeedAnchor> {
    let here = offset.saturating_add(frames_before);
    let segment = segments
        .iter()
        .find(|segment| here >= segment.project_start && here < segment.project_end())
        .or_else(|| {
            segments
                .iter()
                .find(|segment| offset >= segment.project_start && offset < segment.project_end())
        })?;
    let feed_end = segment.project_end().saturating_sub(offset);
    if feed_end <= 0 {
        return None;
    }
    Some(FeedAnchor {
        project_zero: offset,
        feed_end,
        take: segment.take,
        source: AnchorSource::Content,
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    fn cell(segments: &[ProjectMapSegment]) -> ProjectMapCell {
        let cell = ProjectMapCell::default();
        cell.publish(7, segments);
        cell
    }

    fn segment(tape_start: i64, tape_end: i64, project_start: i64, take: u64) -> ProjectMapSegment {
        ProjectMapSegment {
            tape_start,
            tape_end,
            project_start,
            take,
        }
    }

    /// **不变量：宿主读数在片段窗口外、又没有内容证据 ⇒ Auto 没有锚点（直通）。**
    ///
    /// 【现场原形】片段起点 28.000 s（= 1 344 000 帧），宿主 `projectTimeSamples` 被
    /// VEGAS 留在 893 720（18.62 s）。旧实现把「窗口外」当成「不是播放头」，再退回
    /// 片段起点 —— 那是猜的：同样形状的现场（预览从片段外起播 / Render As 从片段外
    /// 开始）里，这个猜测把 0.683 s 的预卷读成片段开头、把整段渲染平移。
    /// 现在 Auto 不猜：没有锚点 → 直通。要强制对照时 `Clip` 仍给片段起点。
    #[test]
    fn a_playhead_outside_every_clip_gets_no_anchor_unless_clip_is_forced() {
        const RATE: i64 = 48_000;
        let cell = cell(&[segment(0, 1_581_056, 28 * RATE, 1)]);
        assert!(
            cell.anchor(893_720, AnchorPolicy::Auto).is_none(),
            "窗口外 + 没有内容证据 ⇒ 没有锚点"
        );
        assert!(cell.anchor(0, AnchorPolicy::Auto).is_none());
        // 现场 A/B 对照：Clip 策略仍然按片段起点建锚。
        let clip = cell
            .anchor(893_720, AnchorPolicy::Clip)
            .expect("Clip 仍给片段起点");
        assert_eq!(clip.source, AnchorSource::Clip);
        assert_eq!(clip.project(0), Some(28 * RATE));
        assert_eq!(clip.project(RATE), Some(29 * RATE));
    }

    /// **不变量：宿主读数是片段内的播放头时，只有显式 Playhead 才跟着播放头。**
    ///
    /// 【现场原形】VEGAS 预览：片段在 15.000 s，播放头在 33.625 s（1 614 000），预卷
    /// 从播放头开始喂 9 040 帧。第五轮把喂入域 0 锚在片段起点 ⇒ 整段预卷读的是
    /// `[15.000 s, 15.188 s]`，而宿主正在播 `[33.625 s, 33.813 s]` —— 用户听到的
    /// 就是"片段起点的处理结果"，直到 kPlaying 升起、喂入流切回传输域才恢复。
    /// 钉住域的 `Auto` 不再用 `hint` 当位置证据；现场 A/B 用 `Playhead`。
    #[test]
    fn a_preview_that_starts_mid_item_needs_forced_policy_for_a_playhead_anchor() {
        const RATE: i64 = 48_000;
        const CLIP_START: i64 = 15 * RATE;
        const PLAYHEAD: i64 = 1_614_000; // 33.625 s
        let cell = cell(&[segment(0, 1_568_768, CLIP_START, 1)]);
        assert!(
            cell.anchor(PLAYHEAD, AnchorPolicy::Auto).is_none(),
            "钉住域的 Auto 不拿 hint 当锚"
        );
        let anchor = cell
            .anchor(PLAYHEAD, AnchorPolicy::Playhead)
            .expect("显式 Playhead 必须有锚点");
        assert_eq!(anchor.source, AnchorSource::Playhead);
        assert_eq!(anchor.project(0), Some(PLAYHEAD));
        assert_eq!(anchor.project(9_040), Some(PLAYHEAD + 9_040));
        assert_eq!(
            anchor.project(1_568_768),
            None,
            "越过片段末尾的帧没有映射，必须退回直通"
        );
    }

    /// **不变量：从片段起点起播时，两条判据给出同一个数。**
    ///
    /// 【为什么这条要留】它是"新规则不改变旧行为"的那一半：片段起点 = 播放头时，
    /// 播放头锚点与片段锚点逐帧相同。第五轮的全部现场都是这个形状，所以那批用例
    /// **不可能**发现缺陷 —— 这条把"为什么"钉在测试里。
    #[test]
    fn a_preview_at_the_item_start_is_unchanged() {
        const RATE: i64 = 48_000;
        const START: i64 = 15 * RATE;
        let cell = cell(&[segment(0, 960_000, START, 1)]);
        assert!(
            cell.anchor(START, AnchorPolicy::Auto).is_none(),
            "Auto 在钉住域没有位置证据"
        );
        let playhead = cell.anchor(START, AnchorPolicy::Playhead).unwrap();
        let clip = cell.anchor(START, AnchorPolicy::Clip).unwrap();
        assert_eq!(playhead.source, AnchorSource::Playhead);
        assert_eq!(clip.source, AnchorSource::Clip);
        for tape in [0_i64, 1, RATE, 960_000 - 1] {
            assert_eq!(
                playhead.project(tape),
                clip.project(tape),
                "从片段起点起播时两个锚点必须同值（tape={tape}）"
            );
        }
    }

    /// 没有映射时回答 `None` —— 调用方据此退回直通。
    #[test]
    fn an_empty_table_answers_none() {
        let cell = ProjectMapCell::default();
        assert!(cell.anchor(0, AnchorPolicy::Auto).is_none());
        assert!(cell.is_empty());
    }

    /// 落在所有片段之外时回答 `None`。
    #[test]
    fn a_tape_frame_outside_every_segment_answers_none() {
        let cell = cell(&[segment(0, 960, 5_000, 1)]);
        let anchor = cell
            .anchor(5_000, AnchorPolicy::Playhead)
            .expect("显式 Playhead 必须有锚点");
        assert!(anchor.project(960).is_none(), "片段末尾之外没有映射");
        assert!(anchor.project(-1).is_none(), "负的喂入帧没有意义");
        // 宿主读数在窗口外 ⇒ Auto 没有锚点（不再退回片段起点）。
        assert!(cell.anchor(-1, AnchorPolicy::Auto).is_none());
        // 显式 Clip 策略仍可强制片段起点。
        let before = cell
            .anchor(-1, AnchorPolicy::Clip)
            .expect("Clip 仍给片段起点");
        assert_eq!(before.source, AnchorSource::Clip);
        assert!(before.project(-1).is_none());
    }

    /// 多 take：宿主读数落在哪一片，就选哪一片；落在两片之外时退回工程上最早的一片。
    #[test]
    fn the_hint_disambiguates_two_takes() {
        // 两个 take 的磁带帧号都从 0 起（各自一份源），工程位置不同。
        let cell = cell(&[segment(0, 1_000, 10_000, 1), segment(0, 1_000, 40_000, 2)]);
        assert!(
            cell.anchor(40_500, AnchorPolicy::Auto).is_none(),
            "Auto 钉住域不拿 hint 当锚"
        );
        let second = cell.anchor(40_500, AnchorPolicy::Playhead).unwrap();
        assert_eq!(second.take, 2, "读数在第二片里，必须选第二片");
        assert_eq!(second.source, AnchorSource::Playhead);
        assert_eq!(second.project(0), Some(40_500));

        let first = cell.anchor(10_500, AnchorPolicy::Playhead).unwrap();
        assert_eq!(first.take, 1);
        assert_eq!(first.project(0), Some(10_500));

        // 读数落在两片之外 ⇒ Auto 不猜（不再按工程顺序取最早的一片）。
        assert!(cell.anchor(0, AnchorPolicy::Auto).is_none());
        // 现场 A/B 对照：Clip 策略仍按工程顺序取最早的一片。
        let fallback = cell.anchor(0, AnchorPolicy::Clip).unwrap();
        assert_eq!(fallback.take, 1);
        assert_eq!(fallback.source, AnchorSource::Clip);
        assert_eq!(fallback.project(0), Some(10_000));
    }

    /// 重新发布之后旧读数立刻失效（代次与内容一起换）。
    #[test]
    fn republishing_replaces_the_table() {
        let cell = cell(&[segment(0, 1_000, 10_000, 1)]);
        assert_eq!(cell.revision(), 7);
        cell.publish(9, &[segment(0, 2_000, 20_000, 2)]);
        assert_eq!(cell.revision(), 9);
        assert_eq!(
            cell.anchor(20_000, AnchorPolicy::Playhead)
                .map(|a| a.project(1_500)),
            Some(Some(21_500))
        );
        assert!(
            cell.anchor(20_000, AnchorPolicy::Auto).is_none(),
            "Auto 钉住域没有位置证据"
        );
        // 旧表覆盖磁带 [0, 1000)；新表覆盖 [0, 2000)。2 500 帧只在新表之外 ——
        // 它必须解析不到任何东西，而不是退回旧片段的起点。
        assert!(
            cell.anchor(10_000, AnchorPolicy::Playhead)
                .and_then(|a| a.project(2_500))
                .is_none(),
            "旧片段必须消失"
        );
    }

    /// 表超过容量时截断，而不是越界。
    #[test]
    fn a_table_bigger_than_the_capacity_is_truncated() {
        let segments = (0..PROJECT_MAP_SLOTS as i64 + 4)
            .map(|index| segment(index * 100, index * 100 + 100, index * 1_000, 1))
            .collect::<Vec<_>>();
        let cell = cell(&segments);
        assert_eq!(cell.len(), PROJECT_MAP_SLOTS);
        assert!(cell
            .anchor(0, AnchorPolicy::Playhead)
            .and_then(|a| a.project(PROJECT_MAP_SLOTS as i64 * 100 + 10))
            .is_none());
    }

    /// **域是类型：钉住域的 Auto 连「hint 在窗口内」也不当锚，传输域仍按位置。**
    #[test]
    fn a_pinned_auto_cursor_inside_the_clip_is_suppressed_not_an_anchor() {
        const RATE: i64 = 48_000;
        const START: i64 = 15 * RATE;
        let cell = cell(&[segment(0, 960_000, START, 1)]);
        let cursor = START + 5 * RATE;
        let pinned = cell.anchor_probed(
            cursor,
            AnchorPolicy::Auto,
            None,
            AnchorPositionDomain::Pinned,
        );
        assert!(pinned.anchor.is_none(), "钉住域没有位置证据");
        assert!(
            pinned.position_anchor_suppressed,
            "这一块本来会因 hint ∈ 窗口得到 Playhead，必须被域规则压掉"
        );
        let transport = cell.anchor_probed(
            cursor,
            AnchorPolicy::Auto,
            None,
            AnchorPositionDomain::Transport,
        );
        assert_eq!(
            transport.anchor.map(|anchor| anchor.source),
            Some(AnchorSource::Playhead),
            "传输域的位置读数仍是位置证据"
        );
        assert!(!transport.position_anchor_suppressed);
    }

    /// **开关的三种取值各自能被观测。** 现场要靠它一键对照"渲染是不是也跟着播放头跑"。
    #[test]
    fn the_policy_switches_the_anchor_source() {
        const RATE: i64 = 48_000;
        const START: i64 = 15 * RATE;
        let cell = cell(&[segment(0, 960_000, START, 1)]);
        let playhead = START + 5 * RATE;
        assert!(
            cell.anchor(playhead, AnchorPolicy::Auto).is_none(),
            "Auto 在钉住域不拿 hint 当锚"
        );
        assert_eq!(
            cell.anchor(playhead, AnchorPolicy::Playhead)
                .unwrap()
                .source,
            AnchorSource::Playhead
        );
        assert_eq!(
            cell.anchor(playhead, AnchorPolicy::Clip).unwrap().source,
            AnchorSource::Clip
        );
        assert_eq!(
            cell.anchor(playhead, AnchorPolicy::Clip)
                .unwrap()
                .project(0),
            Some(START)
        );
        // 宿主读数在片段之外时，强制播放头仍然按播放头建锚（那是这条开关的用途）。
        let outside = START - 100_000;
        let forced = cell.anchor(outside, AnchorPolicy::Playhead).unwrap();
        assert_eq!(forced.source, AnchorSource::Playhead);
        assert_eq!(forced.project(0), Some(outside));
    }

    struct RepeatedTape {
        left: Vec<f32>,
    }

    impl crate::anchor_probe::TapeSamples for RepeatedTape {
        fn origin(&self) -> i64 {
            0
        }
        fn left(&self) -> &[f32] {
            &self.left
        }
        fn right(&self) -> &[f32] {
            &[]
        }
        fn covered(&self) -> &[std::ops::Range<i64>] {
            &[]
        }
    }

    fn map_test_noise(frames: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..frames)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1_u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    /// **Ambiguous 不是候选**：重复素材的 best offset 只能作为诊断，不能进入
    /// 内容锚候选；否则两块同零点会把假位置确认成锚。
    #[test]
    fn an_ambiguous_best_offset_is_not_a_content_candidate() {
        let mut left = map_test_noise(192_000, 17);
        let copy = left[0..1_920].to_vec();
        left[96_000..97_920].copy_from_slice(&copy);
        let cell = ProjectMapCell::default();
        cell.publish(1, &[segment(0, 192_000, 0, 1)]);
        let probe = Arc::new(
            crate::anchor_probe::TapeProbe::new(Arc::new(RepeatedTape { left: left.clone() }))
                .expect("tape probe"),
        );
        cell.publish_probe(Some(probe));
        let outcome = cell.anchor_probed(
            0,
            AnchorPolicy::Auto,
            Some(ProbeBlock {
                left: &left[0..960],
                right: &[],
                frames_before: 0,
            }),
            AnchorPositionDomain::Pinned,
        );
        assert!(matches!(
            outcome.probe.map(|verdict| verdict.outcome),
            Some(ProbeOutcome::Undecided(
                crate::anchor_probe::ProbeReason::Ambiguous
            ))
        ));
        assert!(
            outcome.content_candidate.is_none(),
            "Ambiguous best offset 不得成为内容锚候选"
        );
    }
}
