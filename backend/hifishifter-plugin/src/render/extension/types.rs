//! `ExtensionOwner` 周边的值类型：几何缓存、绑定读数、作用域、宿主音频读数、形态与捕获结论。
use super::*;
/// 只读元数据供非实时读者消费；UI/model采集，音频线程不访问此缓存或锁owner。
///
/// `value` 是**逐 region** 的绑定列表，不是一个实例一个几何：挂在 REAPER folder
/// 轨上的 FX 会被 ARA 分配整组 region，而 `parent(2)`（实例自己的 take）结构上只
/// 能覆盖其中一个。见 [`ExtensionOwner::host_geometries`]。
#[derive(Clone)]
pub(super) struct CachedHostGeometry {
    pub(super) model: u64,
    pub(super) scope: u64,
    pub(super) change: Option<i32>,
    pub(super) value: Result<Vec<crate::host::geometry::BoundHostGeometry>, GeometryFailure>,
}

/// 一次 region → 宿主 item 绑定求解的**可判等读数**。
///
/// 【为什么需要指纹】"2 个 region 对 1 个候选 item"是 **folder 父轨上的结构性不匹配**：
/// 宿主工程不变，它就永远匹配不上。而无条件日志会跟着 UI 定时器以 10Hz 无限重放 ——
/// 实测 2026-10-12 那一次 35 分钟输出了 16,769 条，把三个 8MB 轮转件全部写满。
/// 指纹相同即"没有任何新信息"，不输出。
///
/// 【为什么不放几何本身】几何每次刷新都可能有微小差异（宿主浮点读数），放进去会让
/// 指纹永远不同、去重彻底失效。这里只放**身份与数量**：哪些 region 被分配、哪些绑上了、
/// 哪些没绑上、候选有多少个。
#[derive(Clone, PartialEq, Eq)]
pub(super) struct BindingReport {
    pub(super) assigned: Vec<u64>,
    pub(super) bound: Vec<u64>,
    pub(super) unmatched: Vec<u64>,
    pub(super) dropped: usize,
    pub(super) candidates: usize,
}

/// 两条**结构性**绑定失败的措辞（`GeometryFailure::Structural` 携带的显示文本）。
///
/// 【为什么仍然用常量】措辞会出现在日志与界面里，产生点与报障人看到的是同一份文本。
/// 但**分类不再靠这些字符串**：要不要退避由 [`GeometryFailure`] 的变体决定，改一句
/// 措辞不会再让退避静默失效 —— 那正是此前那条子串匹配的失败模式。
pub(super) const BINDING_NO_UNIQUE_ITEM: &str = "no assigned ARA region matched a unique host item";
pub(super) const BINDING_GEOMETRY_INCOMPATIBLE: &str =
    "direct take geometry incompatible with assigned ARA playback window";
/// 绑定正在"等宿主"：连续几轮既验证不过、也解不出来，已进入有界退避。
///
/// 【为什么要单独一句措辞】它与上面两条的区别是**下一步在谁手里**：那两条是"宿主
/// 工程的结构决定它绑不上"（用户得动一下工程），这一条是"我们主动停手，等宿主把
/// 事实补齐"。混成同一句会让用户以为插件坏了，而其实只是还在等一次枚举。
pub(super) const BINDING_AWAITING_HOST_AUDIO: &str =
    "waiting for the host to expose the item behind this ARA region";

/// 一次 region → 宿主 item 的几何求解为什么失败。
///
/// 【为什么是类型而不是字符串】这条失败只喂给一个决策：要不要退避重枚举。此前那个
/// 决策是对错误文本做子串匹配，于是"改一句措辞"就能让退避静默停摆、或对状态变化
/// 误退避，而且没有编译期信号。现在"是不是结构性失败"放进变体，措辞只用于显示。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GeometryFailure {
    /// 由宿主工程结构决定：重试一万次也一样，值得退避。
    Structural(&'static str),
    /// 状态变化（授权撤销 / 文档关闭 / 扩展接口消失）：会自愈或已是终态，不该退避。
    Transient(String),
}

impl GeometryFailure {
    /// 是否属于"由宿主工程结构决定、不会自行变化"的一类。
    ///
    /// 【为什么必须区分】只有这一类才值得退避：它是"重试一万次也一样"的读数。授权撤销、
    /// 文档关闭、扩展接口消失都是**状态变化**，它们要么很快自愈、要么已经是终态 ——
    /// 对它们退避只会拖慢恢复。
    pub(super) fn is_structural(&self) -> bool {
        matches!(self, Self::Structural(_))
    }

    /// 人读的措辞（日志 / 界面 / 测试断言）。
    pub(crate) fn into_message(self) -> String {
        match self {
            Self::Structural(message) => message.to_string(),
            Self::Transient(message) => message,
        }
    }
}

impl std::fmt::Display for GeometryFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Structural(message) => message,
            Self::Transient(message) => message,
        })
    }
}

// 其余失败点仍然只写一句人读的话 —— 它们都是"状态变化"，默认走 `Transient`。
impl From<&str> for GeometryFailure {
    fn from(message: &str) -> Self {
        Self::Transient(message.to_string())
    }
}

impl From<String> for GeometryFailure {
    fn from(message: String) -> Self {
        Self::Transient(message)
    }
}

/// 两个宿主/ARA 浮点量是否相容；判据全局唯一，见 `host::geometry::host_value_compatible`
/// （绑定 / 分割规划 / 写回前置检查 / 剪贴板共用，避免"规划接受、绑定拒绝"的不对称）。
pub(super) fn compatible(a: f64, b: f64) -> bool {
    crate::host::geometry::host_value_compatible(a, b)
}

/// 在候选宿主 item 里为一条 ARA region 找**唯一**匹配的几何。
///
/// 【判据从"四项几何全等"换成"包含 → 消歧 → 最小跨"】
///
/// ARA 侧没有 region → item 的显式边（见 \`crate::ara::mapping\` 的 \`LOST_FIELDS\`）：
/// \`parent(2)\` 只覆盖 FX 自己的那一个 take，源 persistentID 会被多个 item 共享，
/// 名字/轨道序号按既有纪律不得用于猜关联。因此只能按**几何**比对；而后续所有宿主
/// 写回都沿这条边定位 item —— 猜错就是写到别的 item 上。
///
/// 旧判据要求"起点、长度、源起点、倍率四项全等且唯一"。它对**循环延伸**的 item
/// 恒为假：宿主按循环节给出多条 region（每节一条），而 item 的 \`D_LENGTH\` 是整段。
/// 于是这些 region 一条都绑不上 —— 写回报 \`no unique directly bound host take\`，
/// 授权表里也没有它们（重开工程后那条 clip 是静音的）。
///
/// 现在的三级判据：
///
/// 1. **包含**：region 的播放区间必须落在 item 的播放区间之内。
/// 2. **只在有多个 item 时才消歧**：先按倍率（\`durMod / durPlay\` vs \`D_PLAYRATE\`），
///    再按源内起点。两个过滤都只在"结果非空"时才采信 —— 它们回答的是"这两条 item
///    里哪一条"，而**只有一条候选时根本没有这个问题**。
/// 3. **最小跨**：跨度最小的那条；相同取起点最小；再相同 ⇒ 判歧义、不绑。
///
/// 【为什么第 2 步必须先问"有几条"】循环 item 的 N 条 region 里，只有第一条的
/// \`startInModificationTime\` 与 item 的 \`source_start_sec\` 对得上。无条件套用源内
/// 起点过滤，会把第 2..N 条全判成"不匹配" —— 那正是旧实现的分母。而"只有一条候选"
/// 时任何过滤都是多余的：没有别的 item 可争。
///
/// 【\`preferred\` 是消歧而不是放宽】\`preferred\` 是这条 region **上一次**绑定的 item
/// GUID。复制粘贴的安全副本、同一素材的多个 item 会给出多个相容的候选；纯几何判据
/// 会在它们之间来回跳。当且仅当候选里恰好有一个 GUID 等于上次绑定时采信它 ——
/// 这是**稳定性**，不是猜测：上一次的绑定本身就来自一次唯一匹配，保持它不会把写回
/// 引到新的对象上。
///
/// 【容差与装配器同一份】\`CONTAINMENT_EPS_SEC\` 同时被
/// \`hifishifter_kernel::editor::assembly::region_belongs_to\` 使用 —— 绑定与装配
/// 对"落不落在里面"给出不同答案，会让"能画出来但拖不动"重新出现。
pub(super) fn unique_geometry_for_region(
    region: &crate::ara::AraPlaybackRegion,
    candidates: &[crate::host::geometry::HostClipGeometry],
    preferred: Option<&str>,
) -> Option<crate::host::geometry::HostClipGeometry> {
    const EPS: f64 = hifishifter_kernel::editor::assembly::CONTAINMENT_EPS_SEC;
    // 零长度 / 非有限的 region 没有内容可绑：绑上只会让写回瞄准一个"什么都没有"的
    // 位置。映射层已经在 \`NonPositivePlaybackDuration\` 处拒过它，这里再守一次。
    if !(region.duration_in_playback_time.is_finite() && region.duration_in_playback_time > 0.0) {
        return None;
    }
    let region_start = region.start_in_playback_time;
    let region_end = region_start + region.duration_in_playback_time;
    if !(region_start.is_finite() && region_end.is_finite()) {
        return None;
    }
    let contains = |candidate: &crate::host::geometry::HostClipGeometry| {
        let item_start = candidate.start_sec;
        let item_end = candidate.start_sec + candidate.duration_sec.max(0.0);
        item_start.is_finite()
            && item_end.is_finite()
            && region_start >= item_start - EPS
            && region_end <= item_end + EPS
    };
    // ① 上一次的绑定：它在候选里、且仍然包含这条 region ⇒ 直接采信。
    if let Some(preferred) = preferred {
        if let Some(found) = candidates
            .iter()
            .find(|candidate| candidate.item_id == preferred)
        {
            if contains(found) {
                return Some(found.clone());
            }
        }
    }
    let mut pool: Vec<&crate::host::geometry::HostClipGeometry> = candidates
        .iter()
        .filter(|candidate| contains(candidate))
        .collect();
    if pool.is_empty() {
        return None;
    }
    // ② 只有一条候选时不必消歧（见函数文档的"为什么第 2 步必须先问有几条"）。
    if pool.len() > 1 {
        let rate = if region.duration_in_playback_time > 0.0 {
            region.duration_in_modification_time / region.duration_in_playback_time
        } else {
            f64::NAN
        };
        let by_rate: Vec<_> = pool
            .iter()
            .copied()
            .filter(|candidate| compatible(candidate.playback_rate, rate))
            .collect();
        if !by_rate.is_empty() {
            pool = by_rate;
        }
    }
    if pool.len() > 1 {
        let by_source: Vec<_> = pool
            .iter()
            .copied()
            .filter(|candidate| {
                compatible(
                    candidate.source_start_sec,
                    region.start_in_modification_time,
                )
            })
            .collect();
        if !by_source.is_empty() {
            pool = by_source;
        }
    }
    // ③ 最小跨；跨度相同取起点最小；再相同 ⇒ 歧义。
    let mut best: Option<(&crate::host::geometry::HostClipGeometry, f64, f64)> = None;
    let mut ambiguous = false;
    for candidate in pool {
        let span = candidate.duration_sec.max(0.0);
        let start = candidate.start_sec;
        match best {
            None => {
                best = Some((candidate, span, start));
                ambiguous = false;
            }
            Some((_, best_span, best_start)) => {
                let same_span = (span - best_span).abs() <= EPS;
                let same_start = (start - best_start).abs() <= EPS;
                if same_span && same_start {
                    ambiguous = true;
                } else if span < best_span - EPS || (same_span && start < best_start) {
                    best = Some((candidate, span, start));
                    ambiguous = false;
                }
            }
        }
    }
    if ambiguous {
        return None;
    }
    best.map(|(candidate, _, _)| candidate.clone())
}

/// 渲染缓存键：这五个分量全都变才允许"跳过重算"。
///
/// 【为什么第四个分量是 **本实例** 的 assignment 版本，而不是文档作用域版本】
/// ARA2 的实例数由宿主决定，且与 playback region 数成正比（REAPER 一个 region 一个
/// 实例，单轨 52 个 item ⇒ 53 个实例）。而"某个实例的分配变了"是**实例级**事实：
/// 用文档级计数器当分量，任何一个实例的分配抖动都会让其余 51 个实例的缓存键一起
/// 失配 —— 它们随即各自重跑一整次神经合成，而输入一个字节都没变。现场表现为
/// "空闲工程以 4–30 Hz 持续重渲染、日志 116 行/秒"。
///
/// 现在它读 [`crate::render::extension::ExtensionOwner::assignment_revision`]：只有
/// 本实例自己的观察器会推进它。文档级变化仍然存在（`scope_revision`），但它只服务
/// 工作区/几何/清单这些**并集语义**的读者。
#[derive(Clone, PartialEq, Eq)]
pub(super) struct PreparedVersion {
    pub(super) model: u64,
    pub(super) edit: u64,
    pub(super) epoch: u64,
    /// 本实例 assignment 的版本（实例级，见上方说明）。
    pub(super) assignment: u64,
    pub(super) keys: Vec<u64>,
}

impl PreparedVersion {
    /// 这一轮与上一轮相比，**是哪一个分量**让版本变了。
    ///
    /// 【为什么值得一个函数】"又渲染了一轮"回答不了"为什么"：五个分量里 `epoch` 变化
    /// 是宿主改了渲染事实（正常），`assignment` 变化是分配抖动（可等），而 `model`/`edit`
    /// 在没有用户操作时反复变化就是自激。把这一个词写进日志，下一次同类报障不必再从
    /// 8 MiB 里反推（现场只有 `dirty_reason` 一个原子读数）。
    pub(crate) fn deciding_component<'a>(
        previous: &'a PreparedVersion,
        current: &'a PreparedVersion,
    ) -> &'static str {
        if previous.model != current.model {
            "model"
        } else if previous.edit != current.edit {
            "edit"
        } else if previous.epoch != current.epoch {
            "epoch"
        } else if previous.assignment != current.assignment {
            "assignment"
        } else if previous.keys != current.keys {
            "keys"
        } else {
            "unchanged"
        }
    }
}

/// 同一份 `PreparedVersion` 的重复渲染闸（I8：自激必须可判、可停）。
///
/// 【为什么必须有它】现场那条闭环里，每一轮渲染的输入都"确实变了"（曲线长度 / 内容
/// 在抖），所以任何基于"输入没变"的闸都不会响。能识别它的只有"同样的版本号反复出现"
/// 这一条：版本号是五个计数器 + 一份 region key 表的元组，只有真的变了才会变；若它在
/// **没有用户操作**时反复变化，那就是自激，而不是内容更新。
///
/// 【为什么窗口而不是纯计数】真实的连续编辑（拖滑块的每一帧）也会产出连续不同的版本，
/// 那必须全部放行 —— 它们的版本号**各不相同**，本闸对它们恒为 `Proceed`。只有"同一个
/// 版本号在短窗口内被反复渲染"才计次，而那在物理上只可能来自自激（同一个输入不可能
/// 产生两次不同的产物，重算的产物逐字节相同）。
///
/// 【触发后做什么】压住后续重排（`prepare_job` 直接返回成功，脏位被清），直到
/// `model / edit / epoch / assignment / keys` 中**任意一项真的变化** —— 那正是用户
/// 做了点什么、或宿主补发了输入的时刻。
pub(crate) struct RepeatRenderGate {
    window: std::time::Duration,
    limit: u32,
    last: Option<PreparedVersion>,
    first_seen: std::time::Instant,
    count: u32,
}

/// 一次 `observe` 的结论。
pub(crate) enum RepeatVerdict {
    /// 放行（版本变了，或还在窗口内的前几次）。
    Proceed,
    /// 压住：同一版本已在窗口内渲染了 `count` 次。
    Suppress {
        count: u32,
        elapsed: std::time::Duration,
    },
}

/// 判定窗口：8 秒内同一版本被渲染超过 4 次即判自激。
///
/// 【为什么是这两个数】正常情况下一份版本只渲染一次；即使"发布失败 → 重排 → 再发布"
/// 也只会有两三次。而现场是 4.5 次/秒 —— 8 秒内会到 36 次，远超阈值。取 8 秒是为了
/// 让"用户按住方向键微调"这种高频真实编辑（版本每帧都变，计数恒为 1）完全不受影响。
pub(crate) const REPEAT_RENDER_WINDOW: std::time::Duration = std::time::Duration::from_secs(8);
/// 同一版本在窗口内允许渲染的次数。
pub(crate) const REPEAT_RENDER_LIMIT: u32 = 4;

impl Default for RepeatRenderGate {
    fn default() -> Self {
        Self {
            window: REPEAT_RENDER_WINDOW,
            limit: REPEAT_RENDER_LIMIT,
            last: None,
            first_seen: std::time::Instant::now(),
            count: 0,
        }
    }
}

impl RepeatRenderGate {
    pub(crate) fn observe(
        &mut self,
        version: &PreparedVersion,
        now: std::time::Instant,
    ) -> RepeatVerdict {
        let same = self.last.as_ref() == Some(version);
        if !same {
            self.last = Some(version.clone());
            self.first_seen = now;
            self.count = 1;
            return RepeatVerdict::Proceed;
        }
        let elapsed = now.saturating_duration_since(self.first_seen);
        if elapsed > self.window {
            // 窗口过期：这是"隔了很久又渲染了同一版本"，属于正常重放（用户重新播放 /
            // 宿主重新取音频），重新计次。
            self.first_seen = now;
            self.count = 1;
            return RepeatVerdict::Proceed;
        }
        self.count = self.count.saturating_add(1);
        if self.count > self.limit {
            RepeatVerdict::Suppress {
                count: self.count,
                elapsed,
            }
        } else {
            RepeatVerdict::Proceed
        }
    }
}

/// 宿主音频是否已经到达本实例 —— **语言无关**的分类，文案由前端 catalog 本地化。
///
/// 【为什么不是"有没有音频"这个布尔】用户侧有两种完全不同的处境，处置方式也不同：
/// 插件挂在了 folder 父轨上是**用法问题**，必须给出具体指引（REAPER 按轨道管理 ARA
/// 插件）；普通等待则是宿主还没分配 region，只需说明"等待中"。把两者压成一个布尔，
/// 前端就只能给出一句对谁都不准的泛泛提示 —— 而"轨道和 item 都看得见、能拖、但没
/// 内容"这种症状极具误导性，泛泛提示等于没说。
///
/// 【措辞红线】不得表述为"ARA 规范不支持跨轨"：ARA 2.0 规范**允许**一个实例服务
/// 多个 region sequence，是 **REAPER 选择按轨道管理 ARA 实例**。错的解释会把日后
/// 真正可行的改进方向带偏。
/// 本实例这一轮"该看到哪些 region"的结论，连同**它是怎么得出来的**。
///
/// 【为什么要把来源也带出来】"宿主没给"与"宿主给了空的"在界面上长得一模一样，
/// 但处置完全相反：前者是**暂缓**（下一次回调会补上），后者才是**真空**（这份工程
/// 真的没有 region）。只返回一个集合，调用方只能二选一地猜 —— 那正是"重开工程后
/// 界面停在等待宿主音频、却没有任何可行动提示"的成因之一。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScopeSource {
    /// 宿主明确告知过（`addPlaybackRegion` / 分配观察器）。
    HostAssignment,
    /// 宿主还没告知，从文档级 `sequence_regions` 派生（只服务并集语义的调用方）。
    DocumentDerived,
    /// 宿主告知过、结果确实是空的；或派生之后仍然为空。
    Empty,
}

impl ScopeSource {}

/// [`ScopeSource`] 与 region 集合的配对。
#[derive(Clone, Debug)]
pub(crate) struct AssignedScope {
    pub keys: Vec<u64>,
    pub source: ScopeSource,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum HostAudioState {
    /// 没有等待中的 item（含空工程）—— 无可抱怨。
    #[default]
    Ready,
    /// 本代次的实例还在陆续创建：宿主正在把这条轨的 region 交给我们。
    ///
    /// 【为什么要与 `AwaitingRegions` / `AwaitingBinding` 分开】加载窗口里界面该写的是
    /// "正在接入 k/n"，而不是一句无限期的"等待宿主音频"。三者的事实各不相同：这一态是
    /// **宿主还在建实例**（REAPER 按 playback region 建，参考工程 52 个），
    /// `AwaitingRegions` 是实例到齐了但一条 region 都没给，`AwaitingBinding` 是 region
    /// 到了而我们还没解出绑定。混成一句会让 3.6 秒的正常加载与一次真故障同形。
    Connecting,
    /// 清单里有 item，但本实例一个 region 都没拿到：宿主尚未分配。
    AwaitingRegions,
    /// 同上，且本 FX 所在轨道是 folder 父轨：组内子轨的音频不会交给这个实例。
    FolderParentWithoutRegions,
    /// 宿主**分配了** region，但没有一条能绑到唯一宿主 item。
    ///
    /// 【为什么必须与 `FolderParentWithoutRegions` 分开】两者的用户可见症状相同（片段
    /// 是空的、能拖、没内容），但事实不同：那一态是"一个 region 都没拿到"（宿主尚未
    /// 分配，或 FX 挂在 folder 父轨上）；这一态是"拿到了，但按几何唯一匹配对不上"
    /// （folder 父轨的 FX 会拿到整组 region，而候选 item 数少于 region 数，或几何不
    /// 相等）。混为一谈会让提示说不准。
    ///
    /// 【为什么必须让用户看见】这个读数此前**只存在于日志里** —— 而且是刷屏的那两条
    /// （见 [`BindingReport`]）。用户界面上没有任何对应物：时间线是空的，没有任何说明。
    /// 把它接进状态链之后，日志可以安静，用户拿到的是**一句可读的说明**。
    UnmatchedRegions,
    /// 宿主**分配了** region，但这一轮还没有任何一条解出绑定 —— 我们这边还没算完。
    ///
    /// 【为什么必须与 `UnmatchedRegions` 分开】两者的界面症状相同（片段没有内容），
    /// 处置却相反：这一态是**暂缓**（下一次几何求解会补上），那一态是**对不上**
    /// （求解跑过、覆盖了当前全部分配，一条也没成）。把暂缓说成对不上，用户会去改
    /// 一件无关的事；把对不上说成暂缓，用户会无限期等一个不会来的结果。
    ///
    /// 【为什么它此前不存在】旧分类只有"拿到了但一条都没绑上 ⇒ 对不上"这一支，
    /// 而"还没求解"与"求解失败"在读数里都是 `(0, 0)`（见 `host_geometry_readout`
    /// 的 `unwrap_or((0, 0))`）—— 于是加载窗口里的**正常中间态**被说成了故障。
    AwaitingBinding,
    /// region 已分配，但宿主还没开启样本访问。
    AwaitingSamplesAccess,
    /// 宿主开启了访问，但样本读取失败（真故障，终态）。
    SourceReadFailed,
    /// 宿主交付了素材，但本插件**拒绝**了 region 创建（真故障，终态）。
    ///
    /// 【为什么必须与 `AwaitingRegions` 分开】"等待"暗示用户应该继续等，而这一态
    /// 说的是"插件自己拒了，再等也不会来"。混为一谈会把一个可行动的故障显示成
    /// 一个无限期的等待 —— 用户唯一能做的是重载插件，而他不知道原因。
    ///
    /// 【为什么 T4/T5 修好后应该永不出现】跨文档认领 + 强制销毁之后，
    /// `create_playback_region` 不再因为遗留身份而失败。真出现时
    /// `DocumentSession::region_rejections` 里带着第一条原因。
    RegionRejected,
    /// 宿主与绑定都正常，但本插件未能把上一次保存的状态合并进来（可行动）。
    ///
    /// 【为什么必须与 `Ready` 分开】这一态的音频通路是通的（时间线会出来、播放有声），
    /// 唯独参数/曲线停在上一次成功合并的版本。用户看到的不是"没声音"，而是"设置没回来"——
    /// 而此前这件事只写一行 `log::warn!`，界面上完全不可见。
    RestoreUnresolved,
    /// 本实例根本没有可用的 ARA renderer / 文档绑定。
    ///
    /// 【为什么必须单列】"等待宿主分配 region"暗示"继续等会来"；这一态说明
    /// bind 失败、文档控制器缺失或旧文档仍占着实例 —— 再等也不会来，用户唯一
    /// 能做的是重载插件。此前界面沿用上一次的 `awaiting_regions`，把一个终态
    /// 显示成无限期等待。
    ///
    /// 【⚠ 当前没有生产者】`classify_host_audio` 的所有调用点都在"某份文档正在刷新"
    /// 的路径上，因此它永远拿不到"这个实例根本没有文档"这个事实。要真正产出这一态，
    /// 需要先回答一个产品问题：**捕获形态本来就没有文档**，若按"无文档 ⇒ NotBound"
    /// 分类，捕获用户会被告知"插件没有绑定到 ARA 文档"——那是误导。正确的判据是
    /// "这个宿主本应提供 ARA 却没绑上"，而那需要 `IHostApplication` 侧的证据。
    /// 前端（`hostAudio.ts` 的 `isNotBound` 与 `HostAudioNotice`）已经按这一态
    /// 做好了界面，所以**保留定义**而不是删掉；等生产者落地时只需接线。
    #[allow(dead_code)]
    NotBound,
}

impl HostAudioState {
    /// 语言无关的分类名；前端按此查 catalog（与 `ara_host_fields:` 同一原则）。
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            HostAudioState::Ready => "ready",
            HostAudioState::Connecting => "connecting",
            HostAudioState::AwaitingRegions => "awaiting_regions",
            HostAudioState::FolderParentWithoutRegions => "folder_parent_without_regions",
            HostAudioState::UnmatchedRegions => "unmatched_regions",
            HostAudioState::AwaitingBinding => "awaiting_binding",
            HostAudioState::AwaitingSamplesAccess => "awaiting_samples_access",
            HostAudioState::SourceReadFailed => "source_read_failed",
            HostAudioState::RegionRejected => "region_rejected",
            HostAudioState::RestoreUnresolved => "restore_unresolved",
            HostAudioState::NotBound => "not_bound",
        }
    }
}

/// 【T18】`reconcile` 身份失败的两种归属。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestoreIdentityVerdict {
    /// 宿主的图还没长成（重开工程时 region 尚未交付）：继续等，报 `pending`。
    AwaitingHostGraph,
    /// 真失败（存档损坏、修订号耗尽）：报 `failed`。
    Fatal,
}
/// 一次状态轮询（≤20 ms）读到的那一组宿主事实。
///
/// 【为什么是一个结构而不是六个位置参数】分类的判据在这几轮里反复增删，位置参数每加
/// 一个都会让**全部**调用点（含十五条单测）按顺序静默错位。命名结构让"这一支用的是
/// 哪个事实"在调用点可读，也让分类保持纯函数。
///
/// 【为什么用 `Option` 而不是"从缓存里 unwrap 出来的数"】`None` 与 `0` 在这件事上
/// 含义相反：`0` 是"宿主确实一条都没给"，`None` 是"这一轮读不出来"。把后者压成前者，
/// 就是把一次读取失败说成一次真实结论 —— 而界面上那句"对不上"正是这么来的。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostAudioFacts {
    /// 本文档已知的 ARA playback region 数（`DocumentSession::regions`）。
    ///
    /// 这是"宿主**真的**分配了几条"，与几何求解无关 —— 求解缓存缺席时它照样成立。
    pub assigned: usize,
    /// 其中已解出唯一宿主 item 的条数（`DocumentSession::region_items`）。
    pub bound: usize,
    /// 已发布清单里的 item 数。
    pub items: usize,
    /// 其中 MIDI item 数（ARA 2.0 没有 MIDI，它们永远不会被认领）。
    pub midi_items: usize,
    /// 清单里被某条 region 认领的 item 数。
    pub claimed: usize,
    /// 本代次已创建的实例数（`renderer_owners().len()`）。
    pub instances: usize,
    /// 最近一次**成功**几何求解的读数 `(分配的 region 数, 解出绑定的条数)`。
    /// `None` = 这一代还没有成功求解过。
    pub solve: Option<(usize, usize)>,
    /// 本实例所在轨道的 `I_FOLDERDEPTH`；`None` = 这一轮读不出来。
    pub folder_depth: Option<i32>,
}

/// 最近一次状态轮询得出的宿主音频读数。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostAudioStatus {
    pub state: HostAudioState,
    /// 清单里**尚未被任何已分配 region 认领**的 item 数（"还在等音频"的 clip 数）。
    pub waiting_items: usize,
}

/// 读数 + 它由哪些事实算出 + 什么时候写下的。
///
/// 【为什么把 `at` 与 `facts` 一起带着】"读数停摆"与"读数说在等"在界面上完全同形：
/// 前者是插件没在跑，后者是宿主还没给。没有写入时刻，`host_audio` 永远无法自证新鲜；
/// 没有 facts，排查时又只能回去读源码猜"为什么是这个态"。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HostAudioReading {
    pub status: HostAudioStatus,
    pub facts: HostAudioFacts,
    pub at: std::time::Instant,
}

impl Default for HostAudioReading {
    fn default() -> Self {
        Self {
            status: HostAudioStatus::default(),
            facts: HostAudioFacts::default(),
            at: std::time::Instant::now(),
        }
    }
}

impl HostAudioReading {
    /// 距写下过去了多久（毫秒）。界面用它把"读数停摆"显示出来。
    pub(crate) fn age_ms(&self) -> u64 {
        u64::try_from(self.at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// 纯函数：由宿主侧事实判定状态。可独立单测，不需要 REAPER。
///
/// 判据只用可核实的事实，且每一支都能指出"下一步该谁动"：
///
/// | 事实 | 结论 | 下一步 |
/// |---|---|---|
/// | `assigned > 0 && bound > 0` | `Ready`（仍可能有若干条在等） | 无 |
/// | `assigned > 0 && bound == 0` 且求解覆盖当前分配、结果为 0 | `UnmatchedRegions` | 改用法 |
/// | `assigned > 0 && bound == 0` 且实例还在陆续到 | `Connecting` | 等 |
/// | `assigned > 0 && bound == 0` 其余 | `AwaitingBinding` | 等（我们自己还没算完） |
/// | `assigned == 0` 且 folder 父轨 | `FolderParentWithoutRegions` | 改用法 |
/// | `assigned == 0` 其余 | `AwaitingRegions` | 等 |
///
/// 【为什么 region 计数与 `claimed` 都要】`claimed` 来自**清单侧**（item 被谁认领），
/// region 计数来自**绑定侧**（求解结果）。"分配了但一条都没绑上"这个事实只有绑定侧有，
/// 而它正是 folder 父轨上片段凭空消失的成因。
pub(crate) fn classify_host_audio(facts: &HostAudioFacts) -> HostAudioStatus {
    /*
     * 【MIDI item 不是"等待音频的 item"】ARA 2.0 没有 MIDI：MIDI item 永远不会被
     * 分配 region，把它算进 `item_count - claimed_items` 就等于让**一个 MIDI item
     * 把整份文档锁死在 `AwaitingRegions`**：
     *
     *   MIDI item 未认领 → claimed=0 → AwaitingRegions → 文档不发布
     *   → 宿主不会给音频 item 分配 region → claimed 永远是 0（自锁）
     *
     * 现场（2026-12-01 01:40）就是这个形状：`1 track, 1 item, 0 claimed` 之后
     * 10 秒红字；同一工程里 7 条 MIDI + 1 条音频时，`8 item(s), 1 claimed` 仍然
     * 报"7 条还在等"。
     *
     * 因此等待量只在**音频 item** 上计算；MIDI-only 工程直接 Ready（它的静音是
     * 预期结果，见 `RenderOutcome::Silence`）。
     */
    let audio_items = facts.items.saturating_sub(facts.midi_items);
    let waiting_items = audio_items.saturating_sub(facts.claimed);
    /*
     * 【没有宿主 item 清单时，这一套判据没有可核实的事实】ARA-only 宿主
     * （Studio One / Cubase / Logic …）不提供原生 item 清单，于是 `items == 0`；
     * 而 region 数照样大于 0。若让判据继续往下走，"有 region、没有清单"会被读成
     * "有 region、没绑上"，于是每一个 ARA-only 工程都挂着一条假的故障横幅。
     *
     * 那种宿主上的"还在等"由 ARA 侧的在途计数给出（见 `decorate_host_audio` 的
     * `media_in_flight_items` 上调），这里的分类只管**有清单可对**的宿主。
     */
    if facts.items == 0 {
        return HostAudioStatus {
            state: HostAudioState::Ready,
            waiting_items: 0,
        };
    }
    let waiting = |state: HostAudioState| HostAudioStatus {
        state,
        // 【为什么 Ready 归零】Ready 的意思是"没有需要用户处置的等待"；把它也带上
        // 一个非零的 waiting，前端每一条 Ready 载荷都会带一句"还有 N 条在等"。
        waiting_items: if state == HostAudioState::Ready {
            0
        } else {
            waiting_items
        },
    };
    if facts.assigned > 0 {
        if facts.bound > 0 {
            /*
             * 有绑定 = 通路正常。
             *
             * 【为什么不是"必须全部绑上"】宿主可能有一些 item 永远不会拿到 region
             * （不在 ARA 轨上、被禁用、离线……）。要求"全部认领"会把这类工程永久钉在
             * `AwaitingRegions`，10 秒后又是一条红字 —— 那正是这一轮要消灭的症状。
             * 还没绑上的条数由 `waiting_items` 如实给出。
             */
            return waiting(HostAudioState::Ready);
        }
        // 拿到了 region，但一条都没绑上。三种成因，处置相反 —— 必须分开。
        if facts
            .solve
            .is_some_and(|(solved, bound)| bound == 0 && solved >= facts.assigned)
        {
            // 求解**跑过**、覆盖了当前全部分配、结果为零：几何真的对不上。
            return waiting(HostAudioState::UnmatchedRegions);
        }
        if facts.instances < facts.assigned {
            // 实例还在陆续到（REAPER 每个 playback region 一个实例）。
            return waiting(HostAudioState::Connecting);
        }
        // 实例到齐了，只是我们还没解出绑定：暂缓，不是故障。
        return waiting(HostAudioState::AwaitingBinding);
    }
    if facts.claimed > 0 || audio_items == 0 {
        /*
         * 没有 region 却有认领（宿主换了文档），或没有音频 item（MIDI-only / 空工程）：
         * 两种都没有"等待"可言。
         */
        return waiting(HostAudioState::Ready);
    }
    if facts.folder_depth.is_some_and(|depth| depth >= 1) {
        return waiting(HostAudioState::FolderParentWithoutRegions);
    }
    waiting(HostAudioState::AwaitingRegions)
}

/// 图账本的一行读数（T8）。缺席时给一行可读的"没有接管账本"，而不是空串。
pub(super) fn graph_summary_of(document: &super::document::DocumentSession) -> String {
    document
        .graph_ledger()
        .map_or_else(|| "graph=unbound".to_owned(), |ledger| ledger.summary())
}
/// 本实例的**运行形态**：宿主把音频交给我们的方式。
///
/// 【为什么需要一个显式形态，而不是"一堆布尔"】它要回答的问题在音频线程上被问
/// （`audio_process_inner` 每块一次），因此必须能**无锁**求值；而"绑定过没有"、
/// "绑定窗口关没关"这些事实各自都在别处、各自都可能取锁。把结论收敛成一个原子读数，
/// 音频线程只读它，判断点就不会散开。
///
/// 【为什么 `Undetermined` 是一等状态】ARA 绑定**允许**发生在 `setActive` 之前，
/// 而本插件在 `initialize` 时就已经存在。在窗口关闭之前断言"宿主不给我们 ARA"
/// 是**早的** —— 多数支持 ARA 的宿主正在这段时间里完成绑定。此前把"没绑"直接当成
/// "ARA-only"，正是 `bound_once` 那套措辞分支要解决的问题的同一个根源。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstanceMode {
    /// 绑定窗口仍开着：宿主还可能把本实例绑到 ARA 文档。
    Undetermined,
    /// 宿主把本实例绑到了 ARA 文档：素材由 ARA 逐个 region 授权。
    Ara,
    /// 宿主没有绑定 ARA：素材只能从 VST3 输入总线捕获（Capture 通路）。
    Capture,
}

impl InstanceMode {
    pub(super) const fn from_raw(raw: i32) -> Self {
        match raw {
            1 => InstanceMode::Ara,
            2 => InstanceMode::Capture,
            _ => InstanceMode::Undetermined,
        }
    }

    pub(super) const fn raw(self) -> i32 {
        match self {
            InstanceMode::Undetermined => 0,
            InstanceMode::Ara => 1,
            InstanceMode::Capture => 2,
        }
    }
}

/// 本块在 Capture 通路上的输出结论（见 [`ExtensionOwner::capture_output`]）。
///
/// 【为什么把它做成一个值而不是几个布尔】"没素材时会听到什么"是这条通路唯一的对外
/// 行为，此前散在 `capture_stage` 的早退与 `vst3` 的后续分支里。收敛成一个值之后，
/// 每个分支都能被单独断言，而"静音"只剩"确实没有素材"一个含义。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CaptureOutput {
    /// 本阶段**不介入**：继续走既有快照通路。
    ///
    /// 两种场合落在这里：绑在 ARA 文档上的实例（素材由 ARA 授权），以及形态还没落定
    /// 且**没有**素材的实例。后者是刻意的：那时宿主可能正要绑定 ARA，而
    /// "未录制就不动输出"是既有契约（见 `an_unarmed_capture_path_leaves_the_snapshot_output_alone`）。
    Untouched,
    /// 正在录制：输出直通（监听）或静音。
    Recording,
    /// 有素材，且处理结果就是**当前** take：输出处理结果。
    Processed,
    // 【这一档被删掉了】它曾经表示"有已发布的处理结果，但那一份属于**上一个** take"。
    //
    // 删除的理由是它违反 I-2（一次播放只有一个内容源）：那一档的产物是
    // `SnapshotSource::Processed`，读的就是 `snapshots[index]` —— 也就是**上一段素材**。
    // 换 take 之后播它，等于用旧录音盖住新演奏，而用户会把它当成"编辑生效了"。
    //
    // 它当初存在的理由是"`promote()` 会 `bump_revision()`，于是换 take 的瞬间
    // `processed_ready()` 立刻变假，空档会掉到透传宿主原声"。而这条空档现在由
    // `Raw` 覆盖：`sync_raw_tape()` 在 promote 的同一条路径上**同步**发布当前 take 的
    // 原始捕获，于是那段空档播的是"这一份 take 的内容，只是还没处理"—— 同源、
    // 同 take、可解释。
    /// 有素材，但处理结果还不是当前 take：输出**原始磁带**（未处理的捕获）。
    Raw,
    /// 有素材，但**两份发布器都还没就绪**（刚录完、后台合成尚未完成）。
    ///
    /// 【为什么必须与 `PassThrough` 分开】两者的输出内容相同（都透传宿主原声），
    /// 但含义完全不同：`PassThrough` 是"还没有素材，插件保持透明"，本档是
    /// "素材已经在了，只是处理结果还没算出来"。用户听到的都是宿主原声，但前者是
    /// 正常状态，后者是**该有结果却没有**。此前两者共用一个名字，于是"合成从来没被
    /// 调度过"这件事在界面上完全看不出来（用户报障时只能看到"宿主原声"）。
    PendingSynthesis,
    /// 已确知本实例走 Capture、但还没有素材：透传宿主原声。
    PassThrough,
}

impl CaptureOutput {
    /// 语言无关的分类名；前端按此查 catalog。
    ///
    /// 【为什么要有它】"现在听到的是哪一版"是用户**无法自己判断**的一件事：处理结果、
    /// 原始录音与宿主原声听起来都可以"像那么回事"，而它们之间的差别正是"我的编辑生效了
    /// 没有"。把仲裁结论如实报给界面，用户就不必猜。
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            CaptureOutput::Untouched => "untouched",
            CaptureOutput::Recording => "recording",
            CaptureOutput::Processed => "processed",
            CaptureOutput::Raw => "raw",
            CaptureOutput::PendingSynthesis => "pending_synthesis",
            CaptureOutput::PassThrough => "passthrough",
        }
    }

    /// 编码值 → 档位。未知编码（含已删除的 `3`）返回 `None`。
    pub(crate) fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(CaptureOutput::Untouched),
            1 => Some(CaptureOutput::Recording),
            2 => Some(CaptureOutput::Processed),
            4 => Some(CaptureOutput::Raw),
            5 => Some(CaptureOutput::PendingSynthesis),
            6 => Some(CaptureOutput::PassThrough),
            _ => None,
        }
    }

    /// 稳定的编码值（只用于块级诊断）。**只增不改**。
    pub(crate) fn code(self) -> u8 {
        match self {
            CaptureOutput::Untouched => 0,
            CaptureOutput::Recording => 1,
            CaptureOutput::Processed => 2,
            // 3 是已删除的 `StaleProcessed`；编码值只增不改，故留空。
            CaptureOutput::Raw => 4,
            CaptureOutput::PendingSynthesis => 5,
            CaptureOutput::PassThrough => 6,
        }
    }
}

/// [`ExtensionOwner::capture_stage`] 给调用方的结论。
pub(crate) enum CaptureStage {
    /// 本阶段已经写完输出：调用方直接返回，不要再走快照通路。
    Handled,
    /// 继续走既有快照通路。
    Snapshot {
        /// 读哪个发布器。
        source: SnapshotSource,
        /// 快照覆盖范围**之外**的帧是否直通宿主原声。
        ///
        /// Capture 是（只替换录过的那一段）；ARA 不是（整条轨由 ARA 接管，区间外静音）。
        layered: bool,
    },
}

/// 快照通路该读哪个发布器。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SnapshotSource {
    /// 合成结果（`ExtensionOwner::snapshots`）。
    Processed,
    /// 活动 take 的未处理捕获（`ExtensionOwner::raw_tape`）。
    Raw,
}

/// 一次 `process` 回调里**本块**的完整证据。
///
/// 【为什么在同一个回调内传递】门控（停播清空）、输出仲裁（直通/处理结果）与捕获
/// （lookbehind）必须看到**同一块**。此前它们分别读实例级 `position_advancing` /
/// `host_playing`，而另一条进程流或另一个线程可以在两次读之间覆盖结论。这个值由
/// `capture_observe` 算出，原样交给 `capture_stage` 与记录器。
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct BlockEvidence {
    pub stream: ProcessStream,
    /// 本块的有效工程起点（可能来自 continuous/music 回退）。
    ///
    /// 有切分时这是**第一段**的起点；逐段几何以 `split` 为准。
    pub position: i64,
    /// 本块的**工程位置**（工程域）；读快照与 UI 播放头用它。
    ///
    /// 【为什么与 `position` 分开】钉住喂入流里两者不相等：`position` 是磁带帧号
    /// （从 0 起），`project_position` 是这一帧在工程里的位置（片段在 28.000 s ⇒
    /// 1 344 000）。共用一个数就是"前 N 秒直通、后段才出声"。
    pub project_position: i64,
    /// `project_position` 是否有意义（有映射 / 不是钉住流）。
    pub project_position_valid: bool,
    /// 没有工程位置时的原因（`project_position_valid` 为假时才有意义）。
    ///
    /// 【为什么输出仲裁需要它】「没有位置」有两种：我们还没算出来（缺陷），与这一块
    /// 按设计就不该有（数字静音 / 128 帧的过短块）。前者的直通要报警，后者是唯一正确
    /// 的输出 —— 把两者压成同一个 `false`，现场就会看见一串长得像老缺陷的 WARN。
    pub anchor_absence: AnchorAbsence,
    pub frames: usize,
    pub playing: bool,
    pub recording: bool,
    /// `kPlaying` / `kRecording` 的上升沿。
    pub playing_rising: bool,
    pub recording_rising: bool,
    /// 本块相对同流上一块的传输相位。
    pub phase: TransportPhase,
    /// 本流内是否见过上一块。
    pub had_previous: bool,
    /// 门控是否允许本块写出内容（仅实时流会因 `Resting` 为假）。
    pub allow_output: bool,
    /// 起播/录音上升沿打开的钉住窗口仍开着。
    ///
    /// 【为什么门控需要它】窗口内的前段可能是静音；按 `allow_output == false`
    /// 清掉它，内容出现时就是一次零→内容的阶跃（"咔"）。窗口本身就是"宿主刚
    /// 开始播放"的证据，窗口开着时输出应当连续。
    pub start_window: bool,
    /// 本块是否有权推进位置 / 写捕获（`StreamBlock::transport_active`）。
    pub transport_active: bool,
    /// 本块所在会话已停播（kPlaying 已落）。
    pub transport_paused: bool,
    /// 本块由一次时间基切换开始：整条 take 被平移，音频仍连续，不是读游标跳变。
    pub rebase_frames: i64,
    /// 本块由一次循环回卷开始（块首可以与上一块相同）。
    ///
    /// 【为什么去咔需要它】回卷让位置"倒退"到循环起点，而 `read_position_jump` 的
    /// 判据是"本块起点与上一块终点的差"。不排除回卷，每一圈都会被判成一次跳变、
    /// 多装一次接缝淡化 —— 用户听到的是每圈开头一下多余的"咔"。
    pub cycle_wrap: bool,
    /// 本块与上一块逐块完全相同且非零（FL 停播重复投递的形状）。
    ///
    /// 【为什么门控需要它】`start_window` 放行静音时不能把 FL 的停播重复内容
    /// 一起放行；这条是唯一能区分两者的证据。
    pub repeated_nonzero: bool,
    /// 循环边界切分（1 或 2 段）。
    pub split: BlockSplit,
    /// 本块所属的捕获世代（`CaptureStore::capture_epoch`）。
    pub capture_epoch: u64,
    /// 本块属于一个离线/冻结预览 pass（`ProcessingKind` 编码）。
    pub processing: u8,
    /// 本块位置可以发布（`HostClock` 的 `position_trusted`）。
    ///
    /// 【为什么输出仲裁也需要它】`PendingAbsolute` 期间的绝对域预卷块既不是
    /// “这一遍的正文”，也不是“上一张 take”；它只应该监听输入，不能被当成
    /// 可以发布的位置。
    pub position_trusted: bool,
    /// **UI 播放头修正量**（帧）：喂入位置与宿主 UI 播放头的当前差。realtime 通道
    /// 的时钟采样用它把发布位置拉回宿主播放头域（见 `StreamBlock::playhead_offset`）。
    pub playhead_offset: i64,
    /// 本块位置暂不发布（`PendingAbsolute`）。
    pub publish_deferred: bool,
    /// 本块由一次域切换开始：需要丢弃该本地位置之前的不连续前缀。
    pub prune_before: i64,
    /// 本块所属的全局 pass 序号（session 与 processing 共用）。
    pub pass_sequence: u64,
    /// 本块所属的传输代次（`reset_transport_session` / `capture_start` 推进）。
    pub transport_generation: u64,
    /// 本块来自一个冻结预览 pass。
    pub preview: bool,
}

impl Default for BlockEvidence {
    fn default() -> Self {
        Self {
            stream: ProcessStream::Realtime,
            position: 0,
            project_position: 0,
            project_position_valid: true,
            anchor_absence: AnchorAbsence::None,
            frames: 0,
            playing: false,
            recording: false,
            playing_rising: false,
            recording_rising: false,
            phase: TransportPhase::Resting,
            had_previous: false,
            allow_output: true,
            start_window: false,
            transport_active: false,
            transport_paused: false,
            playhead_offset: 0,
            rebase_frames: 0,
            cycle_wrap: false,
            repeated_nonzero: false,
            split: BlockSplit::default(),
            capture_epoch: 0,
            processing: 0,
            position_trusted: true,
            publish_deferred: false,
            prune_before: 0,
            pass_sequence: 0,
            transport_generation: 0,
            preview: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn version(edit: u64) -> PreparedVersion {
        PreparedVersion {
            model: 1,
            edit,
            epoch: 1,
            assignment: 1,
            keys: vec![7],
        }
    }

    /// **I8：同一版本在窗口内反复渲染 ⇒ 必须停下来。**
    ///
    /// 【为什么这是回归】现场那条闭环里每一轮渲染的输入都"确实变了"（曲线长度/内容
    /// 在抖），所以任何基于"输入没变"的闸都不会响。能识别它的只有"同样的版本号反复
    /// 出现"：版本号是五个计数器的元组，只有真的变了才会变。
    #[test]
    fn the_repeat_gate_stops_a_self_exciting_render_loop() {
        let mut gate = RepeatRenderGate::default();
        let now = Instant::now();
        // 前 LIMIT 次放行。
        for step in 0..REPEAT_RENDER_LIMIT {
            assert!(matches!(
                gate.observe(&version(9), now + Duration::from_millis(step as u64 * 10)),
                RepeatVerdict::Proceed
            ));
        }
        // 第 LIMIT + 1 次开始压住。
        let verdict = gate.observe(
            &version(9),
            now + Duration::from_millis(REPEAT_RENDER_LIMIT as u64 * 10),
        );
        match verdict {
            RepeatVerdict::Suppress { count, .. } => {
                assert_eq!(count, REPEAT_RENDER_LIMIT + 1);
            }
            RepeatVerdict::Proceed => panic!("同一版本第 {} 次必须被压住", REPEAT_RENDER_LIMIT + 1),
        }
    }

    /// **真实编辑永远过闸**：版本号每次都不一样（拖滑块的每一帧都是新版本）。
    #[test]
    fn a_real_edit_always_gets_through_the_repeat_gate() {
        let mut gate = RepeatRenderGate::default();
        let now = Instant::now();
        for step in 0..500u64 {
            assert!(
                matches!(
                    gate.observe(&version(step), now + Duration::from_millis(step)),
                    RepeatVerdict::Proceed
                ),
                "版本一直在变 ⇒ 每次都放行（第 {step} 帧）"
            );
        }
    }

    /// 窗口过期后同一版本重新计次：那是"隔了很久又渲染了同一版本"（用户重新播放 /
    /// 宿主重新取音频），属于正常重放，不是自激。
    #[test]
    fn a_replay_after_the_window_is_not_treated_as_self_excitation() {
        let mut gate = RepeatRenderGate::default();
        let now = Instant::now();
        for step in 0..=REPEAT_RENDER_LIMIT {
            gate.observe(&version(3), now + Duration::from_millis(step as u64));
        }
        let later = now + REPEAT_RENDER_WINDOW + Duration::from_millis(1);
        assert!(matches!(
            gate.observe(&version(3), later),
            RepeatVerdict::Proceed
        ));
    }

    /// **版本分量：先变的那个就是"为什么又渲染了"的答案。**
    ///
    /// 【为什么要钉顺序】五个分量各自对应一种成因（宿主改内容 / 用户改曲线 / 宿主改渲染
    /// 事实 / 分配抖动 / region 集合变化）。日志里那一个词必须稳定，否则"上一次是 epoch、
    /// 这一次是 keys"会被读成两种完全不同的故障。
    #[test]
    fn the_deciding_component_names_the_first_difference() {
        let base = version(5);
        assert_eq!(
            PreparedVersion::deciding_component(&base, &base),
            "unchanged"
        );

        let mut edit = version(5);
        edit.edit = 6;
        assert_eq!(PreparedVersion::deciding_component(&base, &edit), "edit");

        let mut model = version(5);
        model.model = 2;
        model.edit = 6;
        assert_eq!(
            PreparedVersion::deciding_component(&base, &model),
            "model",
            "多个分量同时变时，报最先判定的那一个"
        );

        let mut epoch = version(5);
        epoch.epoch = 9;
        assert_eq!(PreparedVersion::deciding_component(&base, &epoch), "epoch");

        let mut assignment = version(5);
        assignment.assignment = 9;
        assert_eq!(
            PreparedVersion::deciding_component(&base, &assignment),
            "assignment"
        );

        let mut keys = version(5);
        keys.keys = vec![8];
        assert_eq!(PreparedVersion::deciding_component(&base, &keys), "keys");
    }
}
