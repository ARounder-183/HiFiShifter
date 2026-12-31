//! 把宿主推来的 ARA 模型回调**累积成一份 [`AraDocument`]**。
//!
//! 【为什么是"累积"而不是"边回调边映射"】ARA 的一次用户操作会拆成多次回调
//! （例如"复制 item" = `createPlaybackRegion` × N）。逐次映射会得到中间态，
//! 而 `end_editing` 是 ARA 约定的一次编辑收口点 —— 那里才是映射的正确时机。
//!
//! 【句柄 → 我们的 id】ARA 回调给的是**句柄**（`RawHandle`），而映射层要的是
//! `persistentID` 这样的稳定 id。所有对应关系都在这里维护，映射层因此可以
//! 保持纯数据、可离线逐样本测试。

use crate::ara::mapping::{
    AraAudioModification, AraAudioSource, AraDocument, AraMusicalContext, AraPlaybackRegion,
    AraRegionSequence,
};
use crate::render::document::DocumentSession;
use crate::render::ownership::{region_owners, DocumentId};
use crate::sync::MutexExt;
use ara2_bridge::core::{
    ApiGeneration, AraError, AudioModificationProperties, AudioSourceProperties, BarSignatures,
    ContentTimeRange, ContentUpdateScopes, DocumentProperties, KeySignatures,
    MusicalContextProperties, PlaybackRegionProperties, RegionSequenceProperties, Tempo,
};
use ara2_bridge::plugin::{
    AudioModifications, AudioSources, CreateContext, DocumentLifecycle, HostContentScope,
    MusicalContexts, PlaybackRegions, RegionSequences,
};
use hifishifter_kernel::state::TimelineState;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// 同一窗口内的连续 `endEditing` 只发布一次（第一笔立即，其余合并）。
///
/// 【为什么需要它】REAPER 的批量粘贴 / 删除会对**每个** Item 发一次
/// `beginEditing` … `endEditing`。每次收口都是一次不可抢占的全量重映射：重建
/// 时间线、遍历 53 个实例、完整枚举宿主清单、两次装配（实测单次 17 ms）。52 条
/// 粘贴 = 52 × 17 ms 的宿主主线程占用，期间宿主画不出窗口。
///
/// 【为什么第一笔必须立即】合并只能作用于"紧随其后"的收口：第一笔发布之后
/// `ready` 才为真，UI 才不会在批量操作开始时闪一下"未就绪"。
const MODEL_REMAP_SETTLE: std::time::Duration = std::time::Duration::from_millis(16);
/// 被合并的收口最迟多久必须补发。
///
/// 【为什么是 33 ms】`notifyModelUpdates` 在 REAPER 上是 5.4 Hz（约 186 ms），
/// 靠它兜底太慢；而宿主主线程一帧是 16 ms。33 ms ≈ 两帧，用户不可感，又足以
/// 把一次批量操作的 N 次收口压成 2 次。
const MODEL_REMAP_DEADLINE: std::time::Duration = std::time::Duration::from_millis(33);
/// 一次合并最多持续多久（防止连续不断的收口把发布无限推迟）。
const MODEL_REMAP_MAX_DEFER: std::time::Duration = std::time::Duration::from_millis(200);

/// 一次收口的**分段计时**（见 `remap_and_log`）。
///
/// 【为什么需要它】现场唯一的症状是"宿主卡了 2.2 s"，而日志只说得出总耗时 ——
/// 于是"是映射贵、装配贵、还是等锁贵"全靠通读代码反推。这个类型把一次收口切成
/// 若干段，每段独立计时，只在超预算时打一行。
///
/// 【为什么是 `lap` 而不是 `Drop`】分段是**显式**的：两个 `lap` 之间的代码就是那一段。
/// 用作用域守卫会让"哪一段"取决于变量生命周期，读起来比读代码还难。
struct RemapStage {
    started: std::time::Instant,
}

impl RemapStage {
    fn new() -> Self {
        Self {
            started: std::time::Instant::now(),
        }
    }

    /// 结算上一段并开始下一段。
    fn lap(&mut self, stage: &'static str) {
        let elapsed = self.started.elapsed();
        self.started = std::time::Instant::now();
        note_remap_stage(stage, elapsed);
    }
}

/// 一段收口超过这么久就留一行读数（宿主主线程一帧是 16 ms）。
const REMAP_STAGE_BUDGET_MS: u128 = 16;

/// 记一段收口的耗时；**只在超预算时**打一行。
fn note_remap_stage(stage: &'static str, elapsed: std::time::Duration) {
    let ms = elapsed.as_millis();
    if ms < REMAP_STAGE_BUDGET_MS {
        return;
    }
    hifishifter_kernel::log_limiter::emit_limited_key(
        log::Level::Warn,
        "ara.remap.stage",
        format_args!("[remap] stage={stage} elapsed_ms={ms}"),
    );
}

/// 句柄的可用作键的形式。
///
/// `RawHandle` 自带 `Copy + Eq + Hash`（字段私有但不影响做键），所以直接用它。
type HandleKey = ara2_bridge::core::RawHandle;

/// 一个 audio source 的会话态。
#[derive(Clone, Default)]
pub struct SourceState {
    /// 宿主给它的稳定 id（REAPER 实测就是素材绝对路径）。
    pub persistent_id: String,
    /// 宿主是否已授予样本访问权。
    ///
    /// 【为什么单独记】探针实测：绑定后宿主调 `enable=true`，停用时 `enable=false`。
    /// 所以 `false` 是**撤销**语义，不是拒绝 —— 采样到 `false` 时不能判定"宿主不给样本"。
    pub sample_access_enabled: bool,
    /// 宿主报告的内容版本，每次 `update_audio_source_content` 自增。
    ///
    /// 【为什么必须记】渲染缓存不能复用旧内容（设计 §4.5）：这个版本号会被折进
    /// `Clip.source_file_fingerprint`，而那是渲染键的既有输入。
    pub content_version: u64,
}

/// 一个 audio modification 的会话态。
#[derive(Clone, Default)]
pub struct ModificationState {
    /// 宿主给它的稳定 id。
    pub persistent_id: String,
    /// 它基于哪个 source。
    pub source_persistent_id: String,
}

/// 一个 playback region 的会话态。
#[derive(Clone, Default)]
pub struct RegionState {
    /// 它属于哪个 region sequence（按累积顺序的下标）。
    pub sequence_index: Option<usize>,
}

/// 每个文档控制器一份的模型。
///
/// 【为什么不是进程共享】`document_controller(|| …)` 会**每个文档控制器**调用一次，
/// 每份模型对应一个文档。共享累积器会让两份文档互相污染 —— 而 v1 的单实例语义
/// 本来就是"一个实例 = 一条编辑轨"，一份文档一份模型才是对的。
pub struct ModelHandle {
    /// 会话内唯一文档身份；宿主的 model-ref 键只在所属文档生命周期内有效。
    document_id: DocumentId,
    session: Arc<DocumentSession>,
    region_keys: Vec<u64>,
    /// 每条 region sequence 的宿主 persistentID，下标与
    /// `document.musical_contexts[].region_sequences` 的扁平顺序一致。
    ///
    /// 【为什么要单独存】`AraRegionSequence.persistent_id` 已经带这个值，但序列可能被
    /// 宿主销毁（`destroyRegionSequence`）；销毁后该槽位要能标成"已消失"而不把后面的
    /// 序列身份顶上来。这份平行表用空串表示"该槽位的宿主不再承认"。
    sequence_persistent_ids: Vec<String>,
    /// 已销毁的 region sequence 槽位（与 `destroyed_regions` 同口径）。
    destroyed_sequences: HashSet<usize>,
    /// 【G3】已销毁序列的**待认领身份**：`(order_index, name, persistent key)`。
    ///
    /// 【为什么需要它】轨道 id 来自 `context.realtime_key()`（ARA 的 region sequence
    /// **没有** persistentID），而宿主重建序列时这个 key 必然改变。于是一次"切屏回来
    /// 重载 take"就会让整条轨的参数因为"查不到宿主身份"被丢掉。
    ///
    /// 认领规则：新序列若与一条待认领的死亡序列在 `(order_index, name)` 上**唯一**
    /// 匹配，就沿用它的 key —— 轨道 id 不变，参数自动续上。匹配不到（或并列）就用
    /// 新 key，与改动前完全一致。
    ///
    /// 【为什么不进存档】它是**本次会话**的重建窗口，跨会话没有任何意义（进程重启后
    /// 所有 key 都会重新分配）。
    pending_sequence_deaths: Vec<(i32, Option<String>, String)>,
    source_reads: HashMap<usize, crate::render::source_reads::SourceRead>,
    retired_source_reads: Vec<(usize, crate::render::source_reads::SourceRead)>,
    head_tail: Option<Arc<ara2_bridge::plugin::RealtimeHeadTailAdapter>>,
    /// head/tail 快照有未发布的 region 增删（WP-6）。
    ///
    /// 【为什么不在 region 回调里直接装】`publish_head_tail` 要遍历整张 region 表并
    /// 分配一份新快照；批量粘贴 54 个 item 就是 54 次 `create_playback_region`，
    /// 在宿主回调里逐个重建是 O(N²)。这里只置位，由收口（`endEditing` / `notifyModelUpdates`
    /// 的 flush）合并成一次安装。
    pending_head_tail: bool,
    /// 正在累积的 ARA 文档。
    document: AraDocument,
    /// 映射好的时间线（`end_editing` 之后可用）。
    timeline: Option<TimelineState>,
    /// 协商到的 ARA 版本。
    generation: Option<ApiGeneration>,
    /// 源授权可能在宿主事务中回调；完整图收口前不能准备/关联恢复编辑。
    editing: bool,
    /// 自上次成功发布时间线以来，模型是否发生过变化。
    ///
    /// 【为什么需要它】`remap_and_log()` 的唯一调用点是 `end_editing()`。宿主若在
    /// 工程加载/后台恢复时直接重建图却不发 `beginEditing/endEditing`，时间线永远
    /// 不会发布，region→item 认领与参数恢复都停在半路。`notifyModelUpdates` 是
    /// SDK 保证宿主在空闲时会周期性调用的入口；靠这个标记只在真有变化时重算。
    model_dirty: bool,
    /// 上一次真正执行 `remap_and_log` 的时刻（合并窗口的基准）。
    last_remap_at: Option<std::time::Instant>,
    /// 有一次收口被合并掉了，必须在 `remap_deadline` 之后补一次。
    deferred_remap: bool,
    /// 合并窗口的起点（第一笔被合并的收口的时刻）。
    deferred_since: Option<std::time::Instant>,
    /// 被合并的那次收口最迟什么时候必须补上。
    remap_deadline: Option<std::time::Instant>,
    /// region sequence 句柄 → 我们数组里的下标。
    sequence_index_by_handle: HashMap<HandleKey, usize>,
    /// source 句柄 → 数组下标。
    source_index_by_handle: HashMap<HandleKey, usize>,
    /// modification 句柄 → 数组下标。
    modification_index_by_handle: HashMap<HandleKey, usize>,
    /// 逐源的宿主内容版本（下标与 `document.audio_sources` 对齐）。
    /// 每个 ARA 源的**内容代次**，按 persistentID 索引。
    ///
    /// 【为什么按 id 而不是按槽位下标】代次是**内容**的属性，不是"第几个源"的属性。
    /// 按槽位存会在源被销毁/重排时把代次搬给别人，而按 id 存则与
    /// `ClipContentIdentity` 的令牌天然对齐 —— 键的两半来自同一把钥匙。
    content_versions: std::collections::BTreeMap<String, u64>,
    /// 已销毁的区间槽位；保留编号，避免其余宿主对象的状态下标变化。
    destroyed_regions: HashSet<usize>,
    /// region sequence 的 ModelRef 指针 → 下标（按首次出现顺序分配）。
    ///
    /// 【为什么按指针】高层 trait 不交出 region → sequence 的那条边（见
    /// `create_playback_region` 的说明），只能靠"ARA 在同一文档内给同一对象稳定指针"
    /// 这一事实来推。顺序按首次出现，与宿主创建顺序一致。
    sequence_index_by_model_ref: HashMap<usize, usize>,
    /// 上一帧的 region 集合快照，供"分割后子段借父段媒体"的识别使用。
    lineage_frame: Vec<RegionFrame>,
    /// 上一次成功重算所消费的模型指纹（见 [`ModelHandle::remap_and_log`]）。
    ///
    /// 【为什么需要它】宿主的编辑事务**不是原子的**：一次分割会在同一毫秒里送来多对
    /// `beginEditing` / `endEditing`，而每次 `end_editing` 都会跑全量重算。实测 Cubase 15
    /// 的一次分割里同一份模型被重算 **4 次**（日志里同一条 `playback_region #0` 的映射读数
    /// 连着出现 4 遍，见 2026-10-13 会话 22:20:54）。每次重算都会重跑参数投影、
    /// `refresh_ui_inventory`、GUID 认领，并可能失效渲染输入 —— 那正是自动应用的
    /// "冻结 → 发布"窗口被自己打断、报 `Conflict: host model changed during automatic apply`
    /// 的直接来源。模型没变就不重算。
    remap_stamp: Option<Vec<RemapInput>>,
    /// 本地补丁：本模型所属文档控制器的图账本（T8）。
    ///
    /// 【为什么模型持有它】桥的账本在 `ControllerAdapter` 里，而诊断路径在插件侧。
    /// `document_controller(|| ...)` 闭包每建一份模型就跑一次，正好在那里把句柄取回来。
    /// 缺席时降级为空账本：图账本是纯观测，拿不到也必须让插件继续工作。
    ledger: std::sync::Arc<ara2_bridge::plugin::GraphLedger>,
    /// 上一次已输出的图读数（T8）。
    ///
    /// 【为什么要在变化时才打】宿主每次收口都会走到这里，而图读数在空闲时逐字不变；
    /// 逐次打只会让"region 数从 3 变成 2"这种真正的事件淹没在同一条字符串里。
    last_graph_summary: std::sync::Mutex<Option<String>>,
    /// 一次"发布轮"的预算读数（WP-4；见 [`ModelHandle::note_publish_round`]）。
    publish_budget: PublishBudget,
}

/// 一轮 ARA 收口（= 一次"发布"）的耗时统计。
///
/// 【为什么要有它】`end_editing` 是宿主主线程上唯一一段"我们占住它做全量工作"的
/// 地方，而它此前的可观测性只有一行 STALL（2.4 秒才报）。有了每轮的耗时读数，
/// "这一轮贵不贵、贵到多少、有多少轮被合并窗口吃掉"变成日志里的一行事实，
/// 而不是只能靠现场复盘。
#[derive(Default)]
struct PublishBudget {
    /// 已经跑过多少轮收口。
    rounds: u64,
    /// 其中被合并窗口吃掉的轮次（没有真的重算）。
    merged: u64,
    /// 其中"补上之前被合并的那一次"的轮次。
    deferred: u64,
    /// 其中超预算的轮次。
    budget_hit: u64,
}

/// 一次 ARA 收口的预算（毫秒）。
///
/// 【为什么是 16 ms】它是一帧的量级：超过它，用户在下一次重绘之前就已经能感觉到
/// 卡顿。低于它的轮次不需要任何解释，超过才需要在日志里点名。
const HOST_CALLBACK_BUDGET_MS: u64 = 16;

/// 一次重算所消费的模型输入（每条活 region 一行）。
///
/// 【为什么是这些字段】只取**映射真正消费**的量：槽位与 region key（身份）、宿主 item GUID
/// （`ara-item-*` 认领）、源与修改身份（归属）、序列下标（轨道归属）、四段几何、
/// 以及源侧 PCM 授权位（决定这条 region 能否出声）。**不含**任何会自行漂移的量
/// （时间戳、采样计数），否则去重会永久失效。
///
/// 【为什么第一个字段是槽位而不是 key】key 由 `allocate_region` 分配，而夹具/恢复路径
/// 可以直接构造 `playback_regions` 而**不**碰 `region_keys`。若以 key 起头并用 `?` 过滤，
/// 那些行会被整个丢掉 —— 指纹退化成"空 == 空"，于是**真实变化被当成没变**（这正是
/// `persisted_b_edits_follow_host_identity_…` 暴露的问题）。以槽位起头、key 允许为 0
/// （"尚未分配身份"），每一行都稳定贡献自己的几何。
///
/// 几何用 `to_bits()` 比较：`f64` 不是 `Ord`，而 `-0.0 == 0.0` 却 `to_bits` 不同 ——
/// 这里要的是"宿主重发了同一份几何"，位相等比数值相等更严格、也更贴合意图。
type RemapInput = (
    usize,
    u64,
    Option<String>,
    String,
    String,
    u64,
    u64,
    u64,
    u64,
    Option<usize>,
    bool,
);

/// 一帧里一个活 region 的 ARA 几何。
///
/// 【只服务一件事】"分割后子段借父段媒体"。曲线**不需要**它 —— 参数 run 活在工程
/// 时间上，分割不移动任何东西在工程上的位置（见 `register_split_media` 的说明）。
#[derive(Clone, PartialEq)]
struct RegionFrame {
    key: u64,
    item: Option<String>,
    audio_source: String,
    play_start: f64,
    play_dur: f64,
}

impl RegionFrame {
    /// 身份判据：同一个 region 在两次映射之间几何不变时视为"同一帧的同一个对象"。
    ///
    /// 【为什么不用 region key】`allocate_region` 复用已销毁的最小槽位，分割后的左半段
    /// 常常拿到父段的 key ⇒ key 不是稳定身份。几何四元组才是。
    fn geometry(&self) -> (String, u64, u64, u64, u64) {
        (
            self.audio_source.clone(),
            self.play_start.to_bits(),
            self.play_dur.to_bits(),
            self.item.as_deref().unwrap_or_default().len() as u64,
            self.key,
        )
    }
}

/// 宿主颜色（三个 0..1 分量）转成插件侧时间线用的 `#rrggbb`。
///
/// 【为什么要转】宿主给的是 float 分量（`ARAColor`），而内核的时间线用 `#rrggbb`
/// 字符串（与 `ClipLocalState::color` 同一格式）。任一分量非有限时返回 `None`：
/// 宁可让轨道留默认色，也不要写一个下游解析不了的字符串。
fn host_color_hex(color: Option<&ara2_bridge::core::Color>) -> Option<String> {
    let color = color?;
    let components = [color.red(), color.green(), color.blue()];
    if components.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some(format!(
        "#{:02x}{:02x}{:02x}",
        (components[0].clamp(0., 1.) * 255.).round() as u8,
        (components[1].clamp(0., 1.) * 255.).round() as u8,
        (components[2].clamp(0., 1.) * 255.).round() as u8,
    ))
}

impl Default for ModelHandle {
    fn default() -> Self {
        static NEXT_DOCUMENT: AtomicU64 = AtomicU64::new(1);
        let document_id = NEXT_DOCUMENT.fetch_add(1, Ordering::Relaxed);
        Self {
            document_id,
            session: DocumentSession::new(document_id),
            region_keys: Vec::new(),
            sequence_persistent_ids: Vec::new(),
            destroyed_sequences: HashSet::new(),
            pending_sequence_deaths: Vec::new(),
            source_reads: HashMap::new(),
            retired_source_reads: Vec::new(),
            head_tail: {
                // 【为什么不用 expect】`Default for ModelHandle` 在**每次文档创建**时
                // 都会跑，而它在宿主进程里 —— 一次 panic 会带走整个 DAW 会话。容量常量
                // 8192 本身只可能因资源耗尽被拒，退到最小合法容量；连最小容量也建不出来
                // 时**降级为 None**（head/tail 快照只是实时优化，不是正确性依赖），
                // 而不是用 `expect` 在这里崩掉整个宿主。
                let make = |capacity| {
                    ara2_bridge::plugin::RealtimeHeadTailAdapter::new(capacity)
                        .map(Arc::new)
                        .ok()
                };
                make(8192).or_else(|| {
                    log::warn!("[ara] head/tail snapshot capacity 8192 refused; falling back to 1");
                    make(1).or_else(|| {
                        log::warn!("[ara] head/tail adapter unavailable at any capacity");
                        None
                    })
                })
            },
            pending_head_tail: false,
            document: AraDocument::default(),
            timeline: None,
            generation: None,
            editing: false,
            model_dirty: false,
            last_remap_at: None,
            deferred_remap: false,
            deferred_since: None,
            remap_deadline: None,
            sequence_index_by_handle: HashMap::new(),
            source_index_by_handle: HashMap::new(),
            modification_index_by_handle: HashMap::new(),
            content_versions: std::collections::BTreeMap::new(),
            destroyed_regions: HashSet::new(),
            sequence_index_by_model_ref: HashMap::new(),
            lineage_frame: Vec::new(),
            remap_stamp: None,
            ledger: std::sync::Arc::new(ara2_bridge::plugin::GraphLedger::default()),
            last_graph_summary: std::sync::Mutex::new(None),
            publish_budget: PublishBudget::default(),
        }
    }
}

impl ModelHandle {
    /// head/tail 快照适配器；资源耗尽导致创建失败时为 `None`（降级，不影响正确性）。
    pub(crate) fn head_tail(&self) -> Option<Arc<ara2_bridge::plugin::RealtimeHeadTailAdapter>> {
        self.head_tail.clone()
    }
    /// 本应用渐变位于clip边界内，没有额外head/tail；查询使用SDK的零分配快照接口。
    fn publish_head_tail(&self) -> Result<(), AraError> {
        let Some(head_tail) = self.head_tail.as_ref() else {
            // 适配器创建失败（内存耗尽）时降级：head/tail 快照是实时读取的**优化**，
            // 缺席只让宿主读边界包络时走非快照路径，不影响正确性。这里**不能**报错 ——
            // 调用方在 remap 主路径上，报错会把一次成功的重建整体判失败。
            log::warn!("[ara] head/tail adapter unavailable; skipping snapshot publish");
            return Ok(());
        };
        let entries = self
            .region_keys
            .iter()
            .enumerate()
            .filter(|(index, _)| !self.destroyed_regions.contains(index))
            .map(|(_, key)| ara2_bridge::core::HeadTailEntry::new(*key, 0., 0.))
            .collect::<Result<Vec<_>, _>>()?;
        head_tail.install(entries)
    }

    /// 把挂起的 head/tail 快照合并成一次安装（WP-6）。
    fn flush_pending_head_tail(&mut self) -> bool {
        if !self.pending_head_tail {
            return false;
        }
        self.pending_head_tail = false;
        if let Err(error) = self.publish_head_tail() {
            log::error!("head/tail snapshot failed: {error}");
        }
        true
    }
    /// 借出本模型的文档生命周期，供工厂身份通知及 renderer 绑定使用。
    pub fn session(&self) -> Arc<DocumentSession> {
        self.session.clone()
    }

    /// 本地补丁：本模型的图账本（T8）。诊断路径读它，模型侧只负责交出句柄。
    pub fn ledger(&self) -> &std::sync::Arc<ara2_bridge::plugin::GraphLedger> {
        &self.ledger
    }

    /// 本地补丁：接管上游控制器已建好的账本（T8）。
    pub(crate) fn adopt_ledger(
        &mut self,
        ledger: std::sync::Arc<ara2_bridge::plugin::GraphLedger>,
    ) {
        // 两处都要：诊断路径从文档侧读（`stuck_report`），模型自己在收口时打读数。
        self.session
            .set_graph_ledger(std::sync::Arc::clone(&ledger));
        self.ledger = ledger;
    }
    /// 新建一份空模型。
    pub fn new() -> Self {
        Self::default()
    }

    /// 分配一个 region 槽位、登记身份并落盘这份 region 数据。
    ///
    /// 【为什么复用已销毁的槽位，而不是永远 `push`】`region_keys` /
    /// `destroyed_regions` / `document.playback_regions` 此前只增不减，长会话里随
    /// **编辑次数**无界增长（每次分割/移动都会 destroy + create）。取已销毁槽位中
    /// 最小的一个复用，就把三者都钉在"同时存活的 region 数"这个上界内。
    ///
    /// 【为什么复用是安全的】宿主把我们的 `usize` 状态当**不透明令牌**用；region
    /// 销毁后按 ARA 契约宿主不再引用它，所以把该槽位交给新 region 不会让任何存活对象
    /// 串号。存活 region 的槽位（进而 `ara-clip-N` 身份与 `renderer` 分配）一个都不动 ——
    /// 这正是"删除不压缩下标"这条既有不变式仍然成立的原因。
    fn allocate_region(&mut self, key: u64, region: AraPlaybackRegion) -> Result<usize, AraError> {
        let reused = self.destroyed_regions.iter().copied().min();
        let index = match reused {
            Some(slot) => slot,
            None => self.document.playback_regions.len(),
        };
        region_owners()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .register(key, self.document_id, index)
            .map_err(|error| {
                // 【为什么必须把真因接进状态链】失败对宿主只表现为一个 null region，
                // 而宿主随后**完全停止交付 region** —— 界面停在"等待宿主音频"，
                // 用户唯一能做的是删掉插件再添加，而他不知道原因。
                let reason = format!("region identity rejected: {error:?}");
                self.session.note_region_rejection(reason);
                AraError::InvalidState("region identity already owned or invalid")
            })?;
        match reused {
            Some(slot) => {
                self.region_keys[slot] = key;
                self.destroyed_regions.remove(&slot);
                self.document.playback_regions[slot] = region;
            }
            None => {
                self.region_keys.push(key);
                self.document.playback_regions.push(region);
            }
        }
        Ok(index)
    }

    /// 当前帧的活 region 几何快照（"分割后子段借父段媒体"的输入）。
    fn region_frames(&self) -> Vec<RegionFrame> {
        let items = self.session.region_items_snapshot();
        self.document
            .playback_regions
            .iter()
            .enumerate()
            .filter(|(slot, _)| !self.destroyed_regions.contains(slot))
            .filter_map(|(slot, region)| {
                let key = *self.region_keys.get(slot)?;
                Some(RegionFrame {
                    key,
                    item: items.get(&key).cloned(),
                    audio_source: region.audio_source_persistent_id.clone(),
                    play_start: region.start_in_playback_time,
                    play_dur: region.duration_in_playback_time,
                })
            })
            .collect()
    }

    /// 分割之后，让子段借用父段的**媒体身份**。
    ///
    /// 【为什么只剩这一件事】曲线曾经也在这里"播种"：右半段被显式喂一份父段的源域
    /// 曲线，靠几何再裁。而参数 run 活在**工程时间**上 —— 分割不移动任何东西在工程上
    /// 的位置，所以曲线**不需要**任何处理。删掉播种之后，这一层唯一还有内容的事实是
    /// "子段与父段同源"：分割瞬间子段还没有自己的 ARA region，也就没有授权 PCM，借
    /// 父段的媒体身份能让它立刻有波形（见 `derive_split_media`）。它服务的是**音频
    /// 授权**，不是参数归属 —— 两者此前混在一起，正是"分割后曲线重置"的温床。
    ///
    /// 【为什么不需要"跨帧候选"】旧实现要给每个候选等满 8 轮、收齐"至少两段且首尾
    /// 相接覆盖父段"才肯登记，因为曲线继承要求父段窗口是**完整**的。媒体借用没有这个
    /// 要求：只要"这一条新 region 落在某个刚消失的 region 的播放区间里、且同源"，
    /// 借用就是安全的（同一份文件、同一段素材）。于是跨帧状态、轮数上限、候选表全部
    /// 消失，只剩一次前后帧比较。
    fn register_split_media(&mut self) {
        let current = self.region_frames();
        let previous = std::mem::take(&mut self.lineage_frame);
        self.lineage_frame = current.clone();
        if previous.is_empty() {
            return;
        }
        let current_geometry: HashSet<_> = current.iter().map(RegionFrame::geometry).collect();
        let previous_geometry: HashSet<_> = previous.iter().map(RegionFrame::geometry).collect();
        let disappeared = previous
            .iter()
            .filter(|frame| !current_geometry.contains(&frame.geometry()))
            .collect::<Vec<_>>();
        let appeared = current
            .iter()
            .filter(|frame| !previous_geometry.contains(&frame.geometry()))
            .collect::<Vec<_>>();
        if disappeared.is_empty() || appeared.is_empty() {
            return;
        }
        let mut registered = 0_usize;
        for parent in disappeared {
            let Some(parent_item) = parent.item.as_deref() else {
                continue;
            };
            for child in &appeared {
                let Some(child_item) = child.item.as_deref() else {
                    continue;
                };
                // 沿用父 item GUID 的那一段自己就带着媒体，无需借用。
                if child_item == parent_item || child.audio_source != parent.audio_source {
                    continue;
                }
                // 【判据是"包含"而不是"相邻"】相邻不是父子：一次删除 + 一次无关的新建
                // 也可能相邻。只有落在父段播放区间**之内**的子段才可能是它的分割产物。
                if child.play_start < parent.play_start - 1e-6
                    || child.play_start + child.play_dur
                        > parent.play_start + parent.play_dur + 1e-6
                {
                    continue;
                }
                self.session
                    .split_media_from
                    .lock_or_recover()
                    .insert(child_item.to_owned(), parent_item.to_owned());
                registered += 1;
            }
        }
        if registered > 0 {
            log::info!(
                "[ara] split media lineage: {registered} child item(s) borrow their parent's media"
            );
        }
    }

    /// 当前累积到的 ARA 文档（供映射与测试）。
    pub fn document(&self) -> &AraDocument {
        &self.document
    }

    /// 最近一次 `end_editing` 映射出来的时间线。
    pub fn timeline(&self) -> Option<&TimelineState> {
        self.timeline.as_ref()
    }

    /// 协商到的 ARA 版本。
    pub fn generation(&self) -> Option<ApiGeneration> {
        self.generation
    }

    /// 把当前模型图同步进 session 的派生表（`regions` / `clip_ids` / `sequence_*`）。
    ///
    /// 【为什么与 `remap_and_log` 分开】这两张表是**查询用**的：渲染路径、工作区投影、
    /// 参数身份都从它们读"现在有哪些 region、每个 region 的 clip id 是什么"。
    /// `remap_and_log` 是重活（全文档映射 + 参数投影 + 宿主清单刷新），只在
    /// `end_editing` 跑；而宿主可能在收口之前就来读这些表 —— 那时它们必须是新的，
    /// 否则读到的是上一代图（用户看到"编辑操作不更新 ARA"）。
    ///
    /// 它很便宜（两次表重建 + 一次 clone），因此每个 mutation 回调都可以直接调，
    /// 不需要置脏、不需要合并。
    /// 把 `slots[index]` 设为 `value`；必要时先把向量补到 `index + 1`。
    ///
    /// 【为什么不是 `insert`】见 `create_region_sequence` 的说明：这里要的是**覆盖**
    /// 一个已存在的槽位。`insert` 在 `index < len` 时会右移，把身份表整体错位。
    /// 【G3】记下一条被销毁序列的身份，供紧接着的重建认领。
    ///
    /// 【为什么有上界】宿主可能整批重建序列（切屏重载 take）。留着最近 64 条足够覆盖
    /// 任何一次重建窗口，又不会在长会话里无界增长。
    fn remember_sequence_death(&mut self, order: i32, name: Option<String>, key: String) {
        const MAX_PENDING_SEQUENCE_DEATHS: usize = 64;
        self.pending_sequence_deaths
            .retain(|(_, _, known)| *known != key);
        self.pending_sequence_deaths.push((order, name, key));
        while self.pending_sequence_deaths.len() > MAX_PENDING_SEQUENCE_DEATHS {
            self.pending_sequence_deaths.remove(0);
        }
    }

    /// 【G3】新序列能否认领一条已销毁序列的身份。
    ///
    /// 【为什么要求唯一】两条待认领序列在 `(order_index, name)` 上并列时，挑一条等于
    /// 把参数挂到别人的轨上 —— 那比"这次没续上"严重得多。
    fn claim_sequence_death(&mut self, order: i32, name: Option<&str>) -> Option<String> {
        let matches = self
            .pending_sequence_deaths
            .iter()
            .enumerate()
            .filter(|(_, (known_order, known_name, _))| {
                *known_order == order && known_name.as_deref() == name
            })
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        let [index] = matches.as_slice() else {
            return None;
        };
        Some(self.pending_sequence_deaths.remove(*index).2)
    }
    fn set_sequence_slot<T: Default>(slots: &mut Vec<T>, index: usize, value: T) {
        if slots.len() <= index {
            slots.resize_with(index + 1, T::default);
        }
        slots[index] = value;
    }

    fn sync_session_derived_tables(&mut self) {
        {
            let mut regions = self.session.regions.lock_or_recover();
            regions.clear();
            for (slot, region) in self.document.playback_regions.iter().enumerate() {
                if !self.destroyed_regions.contains(&slot) {
                    if let Some(key) = self.region_keys.get(slot) {
                        regions.insert(*key, region.clone());
                    }
                }
            }
        }
        // 【T13：`clip_ids` 只能有**一个**写者，而那个写者是 `remap_and_log`】
        //
        // 此前这里会把整张表重写成 `ara-region-{key}`，而 `remap_and_log` 随后把它
        // 升级成 `ara-item-{guid}`。于是**任何**一次模型回调（尤其是 REAPER 在工程
        // 加载时发的 `updateMusicalContextContent`）都会把 id 打回 `ara-region-` 形态。
        // 而清单侧的"重贴标签"要拿 `clip_ids[key]` 去已发布的时间线里找同 id 的 clip
        // —— 形态对不上就永远匹配不到，宿主轨的 id 停在上一轮的值，`present_host_inventory`
        // 于是**凭一个过期 id 新建一条轨并把所有 clip 搬过去**（"分割后多出一条轨"）。
        //
        // 这里只补**缺席**的 key（新 region 在 `remap` 之前也要有身份），绝不覆盖已有值。
        let live_keys: Vec<u64> = self
            .region_keys
            .iter()
            .enumerate()
            .filter(|(slot, _)| !self.destroyed_regions.contains(slot))
            .map(|(_, key)| *key)
            .collect();
        let mut clip_ids = self.session.clip_ids.lock_or_recover();
        // 已销毁的槽位在这里清掉；存活槽位**保留已发布的形态**。
        clip_ids.retain(|key, _| live_keys.contains(key));
        for key in live_keys {
            clip_ids
                .entry(key)
                .or_insert_with(|| format!("ara-region-{key}"));
        }
    }

    /// 只同步**一个槽位**的会话派生表（`regions` / `clip_ids`）。
    ///
    /// 【为什么必须能按槽位做】调用它的是三个 ARA region 回调，它们跑在宿主主线程
    /// 上，而一次粘贴就是 52 次 `create`。全量重建在 104 条 region 上是"清空整表 +
    /// 逐条深拷贝"：52 次回调 = 5 400 次 region 克隆 + 52 次整表清空，全部发生在
    /// 宿主泵消息的那条线程上 —— 那正是"粘贴一批 item 之后宿主卡住"的直接来源。
    ///
    /// 【为什么它必须与全量版本逐项等价】两条路径写的是同一张表。全量版本仍然是
    /// 收口与结构变化时的唯一权威；这里只是把"改了一个槽位"的那一次做成增量。
    /// 等价性由 `a_slot_sync_matches_a_full_rebuild` 对拍。
    fn sync_session_derived_slot(&mut self, slot: usize) {
        let live = !self.destroyed_regions.contains(&slot);
        let key = self.region_keys.get(slot).copied();
        let region = self.document.playback_regions.get(slot).cloned();
        if let Some(key) = key {
            let mut regions = self.session.regions.lock_or_recover();
            if live {
                if let Some(region) = region {
                    regions.insert(key, region);
                }
            } else {
                regions.remove(&key);
            }
            drop(regions);
            let mut clip_ids = self.session.clip_ids.lock_or_recover();
            if live {
                // 与全量版本同一纪律：只补**缺席**的 key，绝不覆盖已发布的形态
                //（`ara-item-{guid}` 由 `remap_and_log` 写，回退成 `ara-region-` 会让
                // 清单侧的重贴标签永远匹配不到）。
                clip_ids
                    .entry(key)
                    .or_insert_with(|| format!("ara-region-{key}"));
            } else {
                clip_ids.remove(&key);
            }
        }
    }

    /// 把当前文档映射成时间线并记一行摘要。
    ///
    /// 【为什么在 `end_editing` 调】ARA 约定：一次编辑的所有图变更都在
    /// `begin_editing` … `end_editing` 之间，收口点之后模型才是稳定的。
    /// 重算输入的完整指纹，按 region key 排序（见 [`RemapInput`]）。
    ///
    /// 【为什么排序】宿主交付同一份模型的顺序不保证一致；排序后"同一份模型"才有
    /// 同一个指纹，否则去重会因顺序抖动而失效。
    fn remap_fingerprint(&self) -> Vec<RemapInput> {
        let items = self.session.region_items_snapshot();
        let mut rows = self
            .document
            .playback_regions
            .iter()
            .enumerate()
            .filter(|(slot, _)| !self.destroyed_regions.contains(slot))
            .map(|(slot, region)| {
                // 未分配身份时用 0（"未知"）而不是把这一行丢掉 —— 丢掉会让指纹退化。
                let key = self.region_keys.get(slot).copied().unwrap_or(0);
                let sample_access = self
                    .document
                    .audio_sources
                    .iter()
                    .find(|source| source.persistent_id == region.audio_source_persistent_id)
                    .is_some_and(|source| source.sample_access_enabled);
                (
                    slot,
                    key,
                    items.get(&key).cloned(),
                    region.audio_source_persistent_id.clone(),
                    region.audio_modification_persistent_id.clone(),
                    region.start_in_modification_time.to_bits(),
                    region.duration_in_modification_time.to_bits(),
                    region.start_in_playback_time.to_bits(),
                    region.duration_in_playback_time.to_bits(),
                    region.region_sequence_index,
                    sample_access,
                )
            })
            .collect::<Vec<_>>();
        rows.sort();
        rows
    }

    /// 这次 `end_editing` 是否需要重算 —— 即"已发布过时间线、且模型指纹未变"。
    ///
    /// 抽成独立函数是为了让判据本身可测：重算的**副作用**（版本推进、清单刷新）散布在
    /// 好几处，无法从外部观察"到底跑没跑"；而"该不该跑"是一个纯函数。
    fn remap_is_redundant(&self) -> bool {
        self.timeline.is_some() && self.remap_stamp.as_ref() == Some(&self.remap_fingerprint())
    }

    /// 记下"自上次成功发布以来模型变过"（见 [`Self::model_dirty`]）。
    fn mark_model_dirty(&mut self) {
        self.model_dirty = true;
        // 【T23】把"脏了多久"变成插件侧可读的事实：`model_dirty` 是本模型私有的布尔，
        // 而"宿主不再 flush"这条死路需要非 ARA 线程也能判断截止期。
        self.session.note_model_dirty();
    }

    /// 现在执行一次收口，并清空合并状态。
    fn publish_remap_now(&mut self, now: std::time::Instant) {
        self.remap_and_log();
        // region 增删的 head/tail 快照在收口时一次性安装，不在每个宿主回调里重建。
        self.flush_pending_head_tail();
        self.last_remap_at = Some(now);
        self.deferred_remap = false;
        self.deferred_since = None;
        self.remap_deadline = None;
    }

    /// 这一次收口能不能合并进上一笔（不改变"要不要重算"的判据）。
    ///
    /// 【为什么不合并"真正的变化"】`remap_is_redundant` 已经按模型指纹跳过了
    /// 重复重算；这里合并的是**收口本身**：一批 Item 改动会在 16 ms 内送来 N 次
    /// `endEditing`，而每一次都会让 53 个实例重读一遍清单。合并的是这份"读"，
    /// 不是"要不要读"—— 指纹一变，第一笔就已经发布了。
    fn defer_remap_if_recent(&mut self, now: std::time::Instant) -> bool {
        let recent = self
            .last_remap_at
            .is_some_and(|at| now.duration_since(at) < MODEL_REMAP_SETTLE);
        if !recent {
            return false;
        }
        let since = *self.deferred_since.get_or_insert(now);
        // 【有上限的尾随】每一笔都把截止时间往后推，但整体不超过 `MODEL_REMAP_MAX_DEFER`：
        // 否则一条持续不断的编辑流会让发布永远等下去。
        if now.duration_since(since) >= MODEL_REMAP_MAX_DEFER {
            return false;
        }
        let deadline = (now + MODEL_REMAP_DEADLINE).min(since + MODEL_REMAP_MAX_DEFER);
        self.deferred_remap = true;
        self.remap_deadline = Some(deadline);
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Debug,
            "ara.remap.coalesced",
            format_args!(
                "[ara] endEditing coalesced into the current remap window; publishing within {} ms",
                MODEL_REMAP_DEADLINE.as_millis()
            ),
        );
        true
    }

    fn remap_and_log(&mut self) {
        let _startup_span = crate::startup::Span::new("ara.remap", self.session.id, 0);
        // 【阶段计时】现场唯一的问题是"宿主卡了 2.2 s"，而日志只说得出"总耗时"。
        // 这一行把它拆成"哪一段贵"：映射 / 装配 / 几何 / 发布各占多少。只在超预算时
        // 打一行 —— 正常轮次（十几毫秒）不需要解释。
        let mut stage = RemapStage::new();
        // 【这一轮收口花了多久、吃掉了几个回调】见 `DocumentSession::model_rounds`。
        // 放在**所有早退之前**："模型没变"的那条分支同样是一轮文档级收口（它会跑
        // `prepare_renderers` 的逐实例扇出），漏掉它等于把现场最贵的那条路排除在读数之外。
        let round_started = std::time::Instant::now();
        let round = self.session.bump_model_round();
        // 先更新 session 的派生表：它们必须**立刻**反映新图，否则渲染/工作区路径
        // 在收口前就读到旧的 region 集合（见 `sync_session_derived_tables`）。
        self.sync_session_derived_tables();
        stage.lap("derived-tables");
        // 【为什么孤儿回收排在这里】它在**文档级**、且每次 `end_editing` 都跑一次 ——
        // 这两点缺一不可：逐 renderer 的范围会把别的轨道的权威误删（见
        // `reclaim_orphans` 的说明），而放在下面那道去重闸门之后会让"同一份模型连着
        // 送 4 遍"时宽限期根本不前进。回收是**有宽限**的（`ORPHAN_GRACE_ROUNDS`），
        // 因此它不会碰到"刚销毁、马上撤销回来"的那条 modification。
        {
            let live = self
                .document
                .audio_modifications
                .iter()
                .filter(|modification| !modification.persistent_id.is_empty())
                .map(|modification| modification.persistent_id.clone())
                .collect::<std::collections::BTreeSet<_>>();
            // 【这里不再回收"孤儿权威"】图集按 modification 索引，所以"这个
            // modification 不在图里了"是一条可判定的孤儿判据。权威按**根轨**索引，
            // 而"这条轨这一轮没有 region"是正常状态（刚插插件、刚删光 item、宿主
            // 还在交付几何）—— 按它删 run 就是把用户的曲线当垃圾。权威的回收由
            // `EditState::apply` 的 unbound 规则处理：认不出是谁的条目数据留着、不套用。
            let _ = &live;
        }
        // 【幂等：模型没变就不重算】宿主的编辑事务不是原子的，一次分割会送来多对
        // `beginEditing` / `endEditing`，每次 `end_editing` 都跑一遍全量重算 —— 实测
        // Cubase 15 是同**一份模型**连着算 4 遍（见 `ModelHandle::remap_stamp`）。
        // 已经发布过时间线、且这次交付的模型指纹与上次完全相同 ⇒ 这次重算不会产出
        // 任何新东西，只会重复失效渲染输入、拉大自动应用的冲突窗口。
        //
        // 【为什么不是按时间做去抖】去抖需要一个定时器/线程，而"模型是否相同"是一个
        // **可判定的事实**：相同就一定不用重算，与经过了多少毫秒无关。用指纹既确定
        // 又可测（见 `end_editing_skips_the_remap_when_the_model_did_not_change`）。
        if self.remap_is_redundant() {
            self.model_dirty = false;
            // 【T23】"模型没变"也是一次成功收口：截止期必须跟着清，否则下一轮
            // `request_settle_if_overdue` 会对一份已经收敛的模型反复请求 flush。
            self.session.note_model_clean();
            // 正常路径的跟踪信息：由日志级别控制，不套限流（见 `view.rs::EnterExit`）。
            log::debug!(
                "[ara] endEditing delivered an unchanged model ({} region(s)); \
                 the published timeline is kept without a re-map",
                self.remap_stamp.as_ref().map_or(0, Vec::len)
            );
            // 【这一轮读了、但什么都没改】读数必须留下：`rounds` 单调增长而 `changed=false`
            // 正是"52 对回调跑了 52 轮文档级收口"的形状。
            self.log_model_round(round, round_started, false);
            // 准备队列仍要保证在跑：宿主可能刚在这一轮授予了 PCM 访问，而那不是模型变化。
            self.session.prepare_renderers();
            return;
        }
        let fingerprint = self.remap_fingerprint();
        let session = self.session.clone();
        // 【宿主线程上不阻塞】见 `host_query_transaction`：`document.transaction` 的持有者
        // 是编辑器 actor，而 actor 在持锁期间会向 WebView 投递、并可能等待宿主线程。
        // 宿主线程在这里 `lock()` 就是一条 ABBA —— 现场形状是"进程安静地冻住、日志里
        // 一个字都没有"（慢锁探针只在**取到锁之后**才记账）。
        //
        // 拿不到就整轮跳过：`model_dirty` 保持为真，下一次回调（`flush_pending_model_updates`
        // 或下一个 `endEditing`）会重跑同一份模型。
        let Some(transaction) = session.host_query_transaction() else {
            // 【WP-9：跳过之后必须**自己**安排下一次尝试】
            //
            // 只把 `model_dirty` 留着，等于把重试交给「宿主下一次回调」—— 而工程静止时
            // 那个回调可能永远不来。现场形状正是「参数线改完不动，动一下 item 才更新」。
            //
            // `deferred_remap` + `remap_deadline` 是模型自己的重试闸（见
            // `flush_pending_model_updates`）：16 ms 之后的一次 flush 会重新走这条路，
            // 而那时编辑器 actor 手里的文档事务通常已经放开。再补一个
            // `forced_model_flush`，让「模型脏了」这件事进入插件侧的超时通道 ——
            // 它由视图节拍检查（`request_settle_if_overdue`），不依赖宿主回调。
            self.deferred_remap = true;
            self.remap_deadline = Some(std::time::Instant::now() + MODEL_REMAP_DEADLINE);
            self.session
                .forced_model_flush
                .store(true, std::sync::atomic::Ordering::Release);
            static REMAP_RETRIES: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let total = REMAP_RETRIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "lock.skipped.remap",
                format_args!(
                    "[lock] skipped document.transaction for the model remap on the host thread; \
                     a retry is scheduled in {} ms (total={total})",
                    MODEL_REMAP_DEADLINE.as_millis()
                ),
            );
            return;
        };
        let mut document = self.document.clone();
        document.playback_regions = document
            .playback_regions
            .into_iter()
            .enumerate()
            .filter(|(index, _)| !self.destroyed_regions.contains(index))
            .map(|(_, region)| region)
            .collect();
        // 【为什么要在这里注入工程速率】ARA 本体没有文档采样率（`ARADocumentProperties`
        // 只有 `structSize` 与 `name`），而映射层必须有它才能把宿主的"工程速率秒"折算成
        // 源自己的秒 —— 否则 48 kHz 素材进 44.1 kHz 工程时 `playback_rate` 恒为 1，
        // 素材按自身速率播完、剩下的工程时间留白（用户听感：ARA 前后不一致）。
        // 唯一权威来源是 VST3 `setupProcessing` 的 `ProcessSetup::sampleRate`，
        // 它由各 renderer 实例持有，取**第一个非零**值（同一文档的所有 renderer
        // 共享同一份 companion API 速率，不一致本身就是宿主错误）。
        document.project_sample_rate = session
            .renderer_owners()
            .into_iter()
            .map(|owner| owner.setup_sample_rate())
            .find(|rate| *rate > 0.0);
        // 【身份：region key + sequence persistentID】位置派生的 id 会在宿主删除/重排之后
        // 整体前移，而参数表按 id 索引 —— 于是编辑挂错 clip 或查不到身份。key 与
        // persistentID 都是宿主保证稳定的令牌，由它们派生身份（见 `MappingIdentities`）。
        let live_keys: Vec<u64> = self
            .region_keys
            .iter()
            .enumerate()
            .filter(|(slot, _)| !self.destroyed_regions.contains(slot))
            .map(|(_, key)| *key)
            .collect();
        let identities = crate::ara::mapping::MappingIdentities {
            region_keys: live_keys,
            // 【为什么不再过滤已销毁槽位】过滤会让后续身份整体前移一位：新序列
            // 拿到别人的 id、真正的新轨退回位置身份（"分割后多出一条轨"的成因）。
            // 已销毁槽位在这里保留空串，由 `live_sequences` 表达"不生成轨道"。
            sequence_ids: self.sequence_persistent_ids.clone(),
            live_sequences: (0..self.sequence_persistent_ids.len())
                .map(|slot| !self.destroyed_sequences.contains(&slot))
                .collect(),
        };
        stage.lap("model-copy");
        // 【这一轮有没有真的产出】`Ok` 分支末尾置真；`Err` 分支保持假 —— 映射失败
        // 也是一轮收口，但它的 `changed` 必须说"没有新东西"，否则读数会把一次失败
        // 写成一次发布。
        let mut published = false;
        match crate::ara::mapping::ara_document_to_rows(&document, Some(&identities)) {
            Ok(mapped) => {
                let crate::ara::mapping::MappingRows {
                    tracks: region_tracks,
                    rows: region_rows,
                    clip_regions,
                    skipped,
                } = mapped;
                // 【内容代次在这里落库】见 `RegionRow::content_generation`：它是内容键里
                // "这份素材的内容换没换"的那一半。映射层看不到 `content_versions`（那是
                // 模型侧的事实），所以由模型在**装配输入落库之前**补上 —— 装配是编辑器
                // 视图与渲染视图的共同祖先，在这里写一次，两条路径读到的就是同一个值。
                let _ = &clip_regions;
                // 【装配输入在这里落库】两条输入表各自只写自己那一份：ARA 侧写 region 表，
                // 清单侧写 `ui_tracks`。**clip 不在这里产生** —— 它只在
                // `DocumentSession::rebuild_timeline_locked` 里产生。这是"一个循环延伸的
                // item 不会被画成 N 条片段"的结构性保证（见 `editor::assembly` 的模块文档）。
                // 【写入口只有一个】它同时推进代次并登记"装配输入变了"——三件事必须
                // 同进同出，否则"region 表变了、清单没变"这一形状不会触发重装（见
                // `DocumentSession::replace_region_rows`）。
                self.session
                    .replace_region_rows(region_rows.clone(), region_tracks.clone());
                stage.lap("map");
                // 从这里起，这份时间线归装配器管（见 `DocumentSession::ara_model_seen`）。
                self.session
                    .ara_model_seen
                    .store(true, std::sync::atomic::Ordering::Release);
                if !skipped.is_empty() {
                    // 逐 region 跳过是**局部**问题：记一行明细，但会话继续可用。
                    // 这正是"一个零长度/MIDI item 打死整个插件"的修复点。
                    log::warn!(
                        "[ara] skipped {} of {} playback region(s): {}",
                        skipped.len(),
                        document.playback_regions.len(),
                        skipped
                            .iter()
                            .map(|s| format!("{}:{}", s.index, s.reason.as_str()))
                            .collect::<Vec<_>>()
                            .join(",")
                    );
                }
                // 让界面也知道"有 N 段没显示"：只 log 会让 MIDI / 零长度 item 在插件里
                // 静默消失，用户以为自己的内容丢了（见 `DocumentSession::skipped_regions`）。
                *self.session.skipped_regions.lock_or_recover() = skipped
                    .iter()
                    .map(|s| (s.index, s.reason.as_str().to_owned()))
                    .collect();
                // 【默认合成开关：只对**没有持久化编辑记录**的轨道播种，不再每次覆写】
                //
                // 此前这里每次重映射都无条件把每条轨道改成 `compose_enabled = true` +
                // `NsfHifiganOnnx`。那等于用"默认值"盖掉用户的选择：用户关掉合成、
                // 或把算法换成 WORLD 之后，只要宿主发生一次编辑就被抹回默认。
                // 而且它把**每一条 clip** 都推进处理器 —— 在 F0 推导出错时，
                // 这就是"大部分 clip 都中招"的放大器（见 `mixdown::apply_host_pitch_edit`
                // 的 F0 来源修复）。
                //
                // 现在：有持久化记录的轨道完全交给 `EditState::apply`（它在
                // `workspace_timeline_locked` 里随后叠加用户选择）；只有**新出现**的
                // 宿主轨道才播种插件默认值，保证开箱即用。
                //
                // 【锁序】此处持有 `transaction`（见上方），而文档声明的顺序是
                // `transaction → edits → timeline → host facts`，先取 `edits` 合法。
                // 【默认合成开关与 clip 身份都不在这里写了】
                //
                // 轨道默认值（`compose_enabled` / 分析算法）随装配一起播种 —— 见
                // `DocumentSession::rebuild_timeline_locked`。写在装配里而不是这里，
                // 是因为装配现在会在**每次清单刷新**后重跑：只在 remap 里播种，
                // 重跑一次就丢一次。
                //
                // `clip_ids` 同理：它由装配结果的 `spans` 反算，是"region key → 当前
                // clip id"的唯一写者。此前映射层与清单层各写一次，于是"身份升级"窗口里
                // 两边各说一套，`workspace_timeline_locked` 按 id 过滤会把全部 clip 滤掉。
                //
                // 身份仅由真实region→sequence边与宿主persistentID构建，不从名字/序号推断。
                let mut bindings: crate::state_channel::TrackBindings = region_tracks
                    .iter()
                    .map(|t| (t.id.clone(), vec![]))
                    .collect();
                for row in &region_rows {
                    // 【为什么不用 unwrap】`bindings` 由上面的 `region_tracks`
                    // 直接构建；但这条路径跑在 **ARA 模型线程**，未来任何一处
                    // divergence 都会变成宿主进程里的硬 panic。
                    if let Some(members) = bindings.get_mut(&row.track_id) {
                        members.push((row.modification_id.clone(), row.source_id.clone()));
                    }
                }
                for members in bindings.values_mut() {
                    members.sort();
                    members.dedup();
                }
                *self.session.track_bindings.lock_or_recover() = bindings.clone();
                // getter可能重入ARA：先装配并发布真实基础图、释放事务，再采集宿主清单。
                //
                // 【这一刻发布的是 region 形态】清单还没来，所以 `assemble` 走的是
                // "没有 item ⇒ 每条 region 一条 clip"的回退路径。它只活到下面
                // `refresh_ui_inventory` 之后的那次重装 —— 那时 clip 变成 item 形态。
                // 之所以还要发布它，是因为渲染/工作区路径在收口后立刻就会读时间线，
                // 而"短暂的空图"会让它们把整份输入判成不可用。
                if let Err(error) = self.session.rebuild_timeline_locked() {
                    log::error!("[ara] timeline assembly failed before the inventory: {error}");
                }
                stage.lap("assemble-regions");
                drop(transaction);
                for owner in self.session.renderer_owners() {
                    owner.refresh_host_state_for_model();
                }
                stage.lap("refresh-owners");
                // 【只登记，不枚举】这一段跑在**宿主主线程**（ARA 模型线程）上，而一次
                // 完整枚举是 `owner × item` 次宿主调用：104 个 item × 53 个 owner = 5512
                // 次几何克隆。此前这里**同步**枚举一次（而且还先算了个"挑哪个 owner 来
                // 驱动"的排序），于是每一次 `endEditing` 都把宿主线程占满 —— 批量粘贴
                // 52 个 item 时就是 52 次全工程扫描，用户看到的是"宿主卡住好久"。
                //
                // 【为什么可以只登记】下面那次装配因此只看到 region 形态（"没有 item
                // ⇒ 每条 region 一条 clip"），它只活到清单落地的那一刻 —— 枚举收口时
                // `refresh_ui_inventory_inner` 末尾的 `flush_pending_assembly` 会用 item
                // 形态重装一次。代价是界面晚一拍（20~120 ms），而这正是
                // `should_defer_assembly` 早就定下的取舍：宁可晚一帧，也不要占住宿主。
                //
                // 【为什么只登记一次】`note_structure_change` 是**文档级**的一次原子写，
                // 真正的收口由文档闸在下一拍做一次（single-flight）。这里此前逐 owner
                // 登记，53 个实例就是 53 次同样的原子写 —— 不放大工作量，但也没有任何
                // 意义。收口的执行者由心跳的"文档领导者"担任，与登记者无关。
                self.session
                    .note_structure_change(crate::render::document::StructureChange::EditSession);
                stage.lap("structure-note");
                let Some(transaction) = session.host_query_transaction() else {
                    // 清单已经落地、模型仍脏 —— 下一次回调会重跑这一整段。
                    return;
                };
                stage.lap("wait-transaction");
                // 清单回来了 ⇒ 装配输入 B 变了 ⇒ 再装配一次。**这是 clip 变成 item 形态的
                // 那一刻**：一个循环延伸的 item 在这里从"N 条每节一条的 region clip"
                // 收敛成"一条整段的 item clip"。
                if let Err(error) = self.session.rebuild_timeline_locked() {
                    log::error!("[ara] timeline assembly failed after the inventory: {error}");
                }
                stage.lap("assemble-items");
                let timeline = self
                    .session
                    .timeline
                    .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
                    .clone()
                    .unwrap_or_default();
                // 记下"授权这一刻"的 active take GUID。
                //
                // 【为什么在这里、而不是每次清单刷新都重记】ARA 的 playback region 指向
                // item 的 active take（真机实测），所以
                // 授权 PCM 属于**那一刻**的 active take。`sync_host_takes` 重建 take 列表
                // 时只有 GUID 相等的那一个能带上授权媒体；用户随后在 REAPER 里切换 active
                // take 时这条记录保持旧值，于是新 take 不会被挂上旧采样 —— 直到 ARA 模型
                // 重新认领（那时 region 的 source 也换了，这里跟着更新）。
                {
                    let items = self.session.region_items_snapshot();
                    let take_by_item = {
                        let tracks = self.session.ui_tracks_snapshot();
                        tracks
                            .values()
                            .flat_map(|track| &track.items)
                            .map(|item| {
                                (item.geometry.item_id.clone(), item.geometry.take_id.clone())
                            })
                            .collect::<std::collections::HashMap<_, _>>()
                    };
                    // 同一时刻记下 active take 的**源文件路径**（可读时）：GUID 是主判据，
                    // 文件路径是"换成同一文件的另一个 take"时的回退身份（见
                    // `DocumentSession::authorized_sources`）。
                    let source_by_item = {
                        let tracks = self.session.ui_tracks_snapshot();
                        tracks
                            .values()
                            .flat_map(|track| &track.items)
                            .filter_map(|item| {
                                item.geometry
                                    .source_file_name
                                    .clone()
                                    .map(|name| (item.geometry.item_id.clone(), name))
                            })
                            .collect::<std::collections::HashMap<_, _>>()
                    };
                    let mut takes = self.session.authorized_takes.lock_or_recover();
                    let mut sources = self.session.authorized_sources.lock_or_recover();
                    // 【授权按 item 走，不再只经 `region_items` 反查】
                    //
                    // `region_items` 由**绑定**写入，而绑定的旧判据要求"region 与 item
                    // 四项几何全等"—— 循环延伸的 item 按循环节给出多条 region，与整段
                    // item **永远不全等**，于是它的 region 一条都绑不上 ⇒ 这个 item 没有
                    // 授权 ⇒ `source_path` 永远为空 ⇒ **重开工程后那条 clip 是静音的**。
                    //
                    // 装配器的 `spans` 给的是"这条 clip 吃掉了哪几条 region"，与绑定
                    // 无关、只由包含关系决定。于是循环 item 从第一轮起就有授权。
                    let spans = self.session.assembly_spans.lock_or_recover().clone();
                    for (clip_id, row_indices) in &spans {
                        let Some(item) = crate::editor::workspace::host_item_guid(clip_id) else {
                            continue;
                        };
                        for index in row_indices {
                            let Some(row) = region_rows.get(*index) else {
                                continue;
                            };
                            if row.key == 0 {
                                continue;
                            }
                            if let Some(take) = take_by_item.get(item) {
                                takes.insert(row.key, take.clone());
                            }
                            if let Some(source) = source_by_item.get(item) {
                                sources.insert(row.key, source.clone());
                            }
                        }
                    }
                    // 【为什么不再 `clear()`】这两张表按 region key 索引，key 的终点
                    // 只有两条：`destroy_playback_region` 逐 key 删除、
                    // `DocumentSession::close` 整表清空。一次 remap 看不到某个 key，
                    // 只说明"这一轮清单/几何还没来"（后台恢复、节流、宿主适配器暂时
                    // 不可用），不等于授权失效。整体清空会让 `sync_host_takes` 在
                    // 下一次清单刷新时把所有 Clip 的 `source_path` 清掉 —— 用户看到
                    // 的就是"正在等待宿主完成音频分配"。真正的 take 切换由
                    // `sync_host_takes` 的 GUID 比对处理，不需要在这里清授权。
                    for (key, item) in items.iter() {
                        if let Some(take) = take_by_item.get(item) {
                            takes.insert(*key, take.clone());
                        }
                        if let Some(source) = source_by_item.get(item) {
                            sources.insert(*key, source.clone());
                        }
                    }
                }
                {
                    let mut edits = self
                        .session
                        .edits
                        .lock_or_recover_ranked(crate::sync::LockRank::Edits);
                    if !edits.needs_rebind {
                        // 【唯一几何事务入口】锁定状态只在事务开始时读一次；关闭时
                        // 这里只更新几何日志，权威哈希不变。分割/裁剪不产生 Move，
                        // 因此也不会复制或重采样任何曲线。
                        let frame = self.session.geometry_frame(&timeline, true);
                        if let Err(error) = self
                            .session
                            .reconcile_parameter_geometry_locked(&frame, &mut edits)
                        {
                            // 几何事务失败只影响这一轮参数放置；几何与 PCM 仍照常发布，
                            // 下一轮用同一 delta 重试（journal 未提交）。
                            log::error!("[ara] source parameter geometry deferred: {error}");
                        }
                        // 无活动region的轨道可能只是mute；保留其曲线，不能当删除清空。
                        edits
                            .tracks
                            .retain(|track| bindings.contains_key(&track.id));
                    } else {
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Warn,
                            "ara.rebind.stuck",
                            format_args!(
                                "[ara] parameter geometry skipped: the loaded edit state still asks \
                                 for a rebind ({} authority root(s)).",
                                edits.authority.roots.len()
                            ),
                        );
                    }
                }
                // 【媒体派生必须在参数投影之前】`derive_split_media` 的消费方在清单刷新
                // 里读这张表；曲线不再需要它（见 `register_split_media` 的说明）。
                self.register_split_media();
                stage.lap("geometry");
                if let Err(error) = self
                    .session
                    .edits
                    .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                    .reconcile(&bindings)
                {
                    log::error!("[ara] edit identity unresolved: {error}");
                }
                log::info!("{}", crate::ara::summary_line(&document, &timeline));
                // 【按"结论变没变"去重】这一行是每次收口都跑的全量读数：稳态下它一个
                // 字节都不变，而一次移动/分割/粘贴会让它立刻变 —— 那正是需要留下的
                // 那一行。见 `clip_starts_line` 的说明（它只打前 8 项）。
                {
                    let starts = crate::ara::clip_starts_line(&timeline);
                    hifishifter_kernel::log_limiter::emit_on_change(
                        log::Level::Info,
                        "ara.clip-starts",
                        starts.as_str(),
                        || starts.clone(),
                    );
                }
                // 【T8：每次收口把图读数打一遍】这是宿主交付模型之后唯一稳定的时间点；
                // 它给出"五个 create 各发生几次、被拒几次"，因而能回答
                // "region 是宿主没发、还是我们拒了"。
                {
                    let summary = self.ledger.summary();
                    let mut last = self
                        .last_graph_summary
                        .lock()
                        .unwrap_or_else(|error| error.into_inner());
                    if last.as_deref() != Some(summary.as_str()) {
                        log::info!("[ara] {summary}");
                        *last = Some(summary);
                    }
                }
                self.log_published_revisions(&timeline);
                self.log_identity_readings(&timeline);
                // 【`clip_ids` 与已发布时间线由装配器一次写成】它们的唯一写者是
                // `rebuild_timeline_locked`，所以"两张表各说一套"的窗口在结构上不存在 ——
                // 这里只记下本实例看到的那一份，供 `remap_is_redundant` 判"模型没变"。
                self.timeline = Some(timeline);
                // 只有**成功发布**才记指纹：失败时留着旧指纹，下一次照常重试。
                self.remap_stamp = Some(fingerprint);
                self.model_dirty = false;
                self.session.note_model_clean();
                self.publish_readiness();
                stage.lap("publish");
                // 【必须在放锁之后】读数是格式化 + 一次全局表操作，不能出现在写者临界区里
                // （`document.transaction` 的目标是 P99 ≤ 5 ms，见 §3.1）。
                drop(transaction);
                published = true;
            }
            Err(err) => {
                // 映射失败必须显式记录：它是"DAW 里看到的时间线不对"这类问题的唯一线索。
                //
                // 【为什么不再无条件把实例打成"未就绪"】能走到这里只剩文档级结构错误
                // （JSON 无法解析 / region 数量与声明对不上）。此前这里直接 `return`，
                // 跳过了 `prepare_renderers()` —— 而 `ready` 只能由它置真，宿主若不重发
                // `end_editing` 就永远回不来。现在：
                //   * 已经发布过一份可用时间线时，**保留它**并继续服务（渲染用上一版
                //     几何，比整个实例变砖强得多）；
                //   * 从未成功映射过（首次就失败）才置 `ready=false`。
                // 下一次 `end_editing` 会自然重试；`refresh_host` 的版本比较也会再触发。
                log::error!("[ara] mapping failed: {err:?}");
                if self.timeline.is_none() {
                    // 【唯一的第三个写者】首次映射就失败 ⇒ 手里连一份可用时间线都没有。
                    // 走具名入口，`model_settled` 的写者因此仍然可枚举（见
                    // `DocumentSession::mark_model_unsettled`）。
                    self.session.mark_model_unsettled();
                    return;
                }
                log::warn!(
                    "[ara] keeping the previously published timeline; the host model will be \
                     re-mapped on the next edit"
                );
                // 【为什么必须显式释放】下面 `prepare_renderers()` 要取同一把
                // `transaction`；`std::sync::Mutex` 不可重入，持着它调用会当场自锁
                // （重开工程时映射失败即触发）。`Ok` 分支已在上面 `drop`，这里必须对齐。
                drop(transaction);
            }
        }
        if published {
            self.log_model_round(round, round_started, true);
            // 【一次真正收口 ⇒ 这一代的轮次计数归零】下一轮从 `rounds=1` 重新开始，
            // 于是"一次编辑事务跑了 1 轮"与"一次编辑事务跑了 52 轮"在日志里一眼可分。
            self.session.reset_model_rounds();
        }
        self.session.prepare_renderers();
        // 【导入转正挂在"发布完成"之后】这一轮 ARA 图已经写进装配输入、清单也已经
        // 刷新（见上面的 `refresh_ui_inventory`），于是"宿主到底认领了哪些 item"此刻
        // 才第一次可判定。放在 `prepare_renderers` 之后是为了不与它争同一把事务锁。
        //
        // 【为什么先取快照再对账】对账的输入是**数据**（见 `ImportClaims`）：它自己
        // 不取任何表锁，所以"在某个持锁作用域里调它"不可能变成自锁。这里没有持锁，
        // 直接向文档要一份快照即可。
        // 【拿不到就跳过这一轮】`ui_tracks` 可能正被 `present_host_inventory` 整段持有，
        // 而这里是**宿主线程** —— 阻塞取就是一条 ABBA（见 `import_claims`）。
        // 导入转正本来就是"下一拍会再来"的路径。
        match self.session.import_claims() {
            Some(claims) => self.session.publish_pending_imports(&claims),
            None => {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Debug,
                    "ara.import-claims.deferred",
                    format_args!(
                        "[ara] import claims deferred: the inventory is held by another thread"
                    ),
                );
            }
        }
    }

    /// 一行回答"这一轮收口吃掉了几个回调、跑了多久、有没有产出"。
    ///
    /// 【为什么三个数放在一行】它们单独出现时都能被误读：`callbacks` 大是"宿主在猛发
    /// 回调"（正常），`rounds` 大是"我们在猛收口"（缺陷），`changed=false` 是"白跑了
    /// 一轮"（缺陷）。合在一行之后，`rounds=52 callbacks=1 changed=false` 与
    /// `rounds=1 callbacks=52 changed=true` 的区别一眼可见 —— 前者是今天，后者是目标。
    ///
    /// 【为什么边沿触发】稳态下这三个数一个都不变；变的那一刻才是需要留下的那一行。
    fn log_model_round(&self, round: u64, started: std::time::Instant, changed: bool) {
        let callbacks = self.session.take_model_callbacks();
        let revision = self
            .session
            .revision
            .load(std::sync::atomic::Ordering::Acquire);
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Debug,
            "ara.model.round",
            (revision, round, changed),
            || {
                format!(
                    "[ara] model round gen={revision} rounds={round} callbacks={callbacks} \
                     elapsed_ms={} changed={changed}",
                    started.elapsed().as_millis()
                )
            },
        );
    }

    /// 记一轮收口的耗时；**只在超预算时**留一行读数。
    ///
    /// 【为什么按超预算去重】宿主一次编辑会送来成百上千个 `end_editing`；逐轮打一行
    /// INFO 就是把日志变成噪声（现场 8 MB 轮转件被这类行写满过）。正常轮次不需要任何
    /// 解释；只有超了才需要知道"这一轮贵到多少、累计几次"。
    ///
    /// 【为什么读数标签是 `[pub]`】它回答的是"这一轮发布花了多久"——与方案里给
    /// publisher 线程定的那组读数同一口径（rounds / merged / deferred / budget_hit /
    /// elapsed_ms）。publisher 线程尚未落地时，它就是"发布轮"的预算读数；落地之后
    /// 这两组数字可以直接并排比较。
    fn note_publish_round(
        &mut self,
        elapsed: std::time::Duration,
        merged: bool,
        was_deferred: bool,
    ) {
        self.publish_budget.rounds = self.publish_budget.rounds.saturating_add(1);
        if merged {
            self.publish_budget.merged = self.publish_budget.merged.saturating_add(1);
        }
        if !merged && was_deferred {
            self.publish_budget.deferred = self.publish_budget.deferred.saturating_add(1);
        }
        let ms = elapsed.as_millis() as u64;
        if ms <= HOST_CALLBACK_BUDGET_MS {
            return;
        }
        self.publish_budget.budget_hit = self.publish_budget.budget_hit.saturating_add(1);
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Warn,
            "ara.publish.budget",
            (self.publish_budget.budget_hit, ms / 10),
            || {
                format!(
                    "[pub] rounds={} merged={} deferred={} budget_hit={} elapsed_ms={ms} \
                     (end_editing held the host thread past its {HOST_CALLBACK_BUDGET_MS} ms budget)",
                    self.publish_budget.rounds,
                    self.publish_budget.merged,
                    self.publish_budget.deferred,
                    self.publish_budget.budget_hit,
                )
            },
        );
    }

    /// 收口之后发一行"读者们拿的是哪一版"的读数。
    ///
    /// 【为什么必须打在收口之后、`prepare_renderers` 之前】用户报的症状是
    /// "宿主里改了，ARA 里不动 / 只有删插件才好"。这条链有四步
    /// （模型回调 → `endEditing` 收口 → 编辑器会话读到 → 渲染输入失效），
    /// **任何一步断了症状都一样**。此前只有第 1、2 步有日志，于是"收口了但
    /// 读者没醒"与"读者醒了但内容不对"无法区分 —— 修 bug 只能靠猜。
    ///
    /// 这三个数正是 `refresh_host`（`editor/session.rs::refresh_host`）用来
    /// 判断"该不该重新加载"的**同一个**三元组（`document.editor_versions()`）。
    /// 所以"日志里 model_rev 变了而界面没变"从此是一眼看得出的事实，
    /// 而不必再在源码里反推哪一条路径该推进它。
    ///
    /// 【为什么单独一个方法】`remap_and_log` 已经很长，且这行日志的**取值**
    /// 要在测试里断言 —— 抽出来才好读，也才好复用（幂等分支也想知道读数）。
    /// 【T-A0-5】把"身份链现在长什么样"打成一行。
    ///
    /// 【为什么与 `[ara] stuck` 分开】那一行回答"渲染链断在哪一环"，这一行回答
    /// "参数权威还认不认得这些 clip"。两者同时出问题时会互相掩盖：`stuck` 说
    /// `regions=11/11 sources=1` 看起来完全健康，而 `authorities=0` 才是用户
    /// "参数全回退"的直接原因。
    fn log_identity_readings(&self, timeline: &TimelineState) {
        let live: Vec<u64> = self
            .region_keys
            .iter()
            .enumerate()
            .filter(|(slot, _)| !self.destroyed_regions.contains(slot))
            .map(|(_, key)| *key)
            .collect();
        let bound = {
            let items = self.session.region_items_snapshot();
            live.iter().filter(|key| items.contains_key(key)).count()
        };
        let (authorities, derived, unbound) = {
            let edits = self
                .session
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
            (
                edits.authority.roots.len(),
                edits.authority.run_count(),
                edits.unbound.len(),
            )
        };
        // 【只在读数变化时打一行】它每次收口都跑一次（拖一次就是几十次），而稳态下
        // 这七个数一动不动。变了才是事件 —— 那正是"参数权威认不认得这些 clip"翻转的
        // 时刻。
        let unmatched = live.len().saturating_sub(bound);
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Info,
            "ara.identity.readings",
            (
                live.len(),
                bound,
                unmatched,
                timeline.clips.len(),
                authorities,
                derived,
                unbound,
            ),
            || {
                format!(
                    "[ara] identity: regions={} bound={bound} unmatched={unmatched} clips={} \
                     authorities={authorities} derived={derived} unbound={unbound}",
                    live.len(),
                    timeline.clips.len(),
                )
            },
        );
    }

    fn log_published_revisions(&self, timeline: &TimelineState) {
        // 【为什么直接读原子量而不调 `editor_versions()`】后者自己取文档
        // `transaction` 锁。`remap_and_log` 的调用点持着同一把锁（它在
        // `drop(transaction)` 之后调用本函数，因此这里也是**无锁**状态）——
        // 直接读三个计数既等价又不引入"锁序里有隐藏依赖"的风险。
        let edits_revision = self
            .session
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .revision;
        let model_revision = self.session.revision.load(Ordering::Acquire);
        let scope_revision = self.session.scope_revision.load(Ordering::Acquire);
        let ready = self.session.model_settled.load(Ordering::Acquire);
        let editing = self.session.editing_session.load(Ordering::Acquire);
        // 【同上：只在变化时打】它回答"收口之后世界长什么样"，而稳态下四个版本号
        // 与两个布尔都不动。
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Info,
            "ara.end-editing.published",
            (
                timeline.clips.len(),
                model_revision,
                edits_revision,
                scope_revision,
                ready,
                editing,
            ),
            || {
                format!(
                    "[ara] endEditing published: regions={} model_rev={model_revision} edit_rev={edits_revision} \
                     scope_rev={scope_revision} settled={ready} editing={editing}",
                    timeline.clips.len(),
                )
            },
        );
    }
}

impl ModelHandle {
    /// **本次调用来自 ARA model 线程** —— 顺手把宿主线程队列排空。
    ///
    /// 【为什么泵必须在这里】`host::marshal` 的泵此前只装在**宿主 UI 线程**上
    /// （`IPlugView::getSize` / `on_size` / `can_resize`，以及 REAPER 的
    /// `plugin_register("timer")`）。而 ARA 的播放请求被钉在 **model 线程**上，
    /// 于是投给它的任务永远取不到 —— 现场日志是
    /// `host thread did not pick the request up within 250 ms`，且括号里的
    /// 待办数一路增长。
    ///
    /// 【为什么是这四个入口】它们覆盖了宿主每一次模型交互的入口：
    /// `take_forced_edit_close` 由 vendored 的 `ControllerAdapter::service_forced_settle`
    /// 在**每一次** `runtime_mut()` 里调用（创建/更新/删除片段、编辑会话、
    /// `notifyModelUpdates` 都会经过），另外三个是编辑会话与模型刷新的直接入口。
    /// 四个互为冗余：任何一个先到，队列都会被排空。
    ///
    /// 【为什么这里只允许排播放请求】此刻我们正被宿主调用，栈上持着
    /// `&mut ControllerAdapter`。往队列里放任意闭包，等于允许在那一刻重入模型 ——
    /// 那是未定义行为。类型上的约束见 `editor::host_threads::PlaybackRequest`。
    fn service_model_thread(&self) {
        crate::host::marshal::pump();
    }
}

impl DocumentLifecycle for ModelHandle {
    type Document = ();

    fn create_document(
        &mut self,
        context: &CreateContext,
        properties: DocumentProperties,
    ) -> Result<Self::Document, AraError> {
        self.generation = Some(context.generation());
        *self.session.generation.lock_or_recover() = self.generation;
        self.document.document_name = properties.name().unwrap_or("").to_string();
        log::info!(
            "[ara] document controller created: apiGeneration={:?}",
            context.generation()
        );
        Ok(())
    }

    /// 记录宿主编辑会话，区分宿主未通知与委托回调未处理。
    ///
    /// 【为什么这里**不再** `clear_renderers()`】`clear_renderers()` 会把 `ready` 按回
    /// `false`，而 `ready` 参与 `ensure_loaded` 的"宿主是否冲突"判据。一次编辑会话里
    /// 宿主会连续回调，会话**一开始**就无条件失效意味着整段会话都处在"冲突"读数里
    /// （用户报障：每次编辑都闪"尚未应用：Conflict: host changed"）。
    /// 真正需要失效的是**内容变化**：`update_playback_region`（几何真变时）、
    /// `destroy/create_playback_region`、`update_audio_source_content` 各自负责。
    /// 会话本身只需要被**记录**下来，供会话侧把"会话中的未就绪窗口"识别为暂缓。
    fn begin_editing(&mut self, _document: &mut Self::Document) -> Result<(), AraError> {
        let _host_thread = crate::host::RoleGuard::enter(crate::host::HostThreadRole::AraModel);
        let _callback = crate::host::AraCallbackGuard::enter("begin_editing");
        // 【合并率的分母】见 `DocumentSession::model_callbacks`：目标读数是
        // "一次编辑事务 52 个回调、1 轮收口"。
        self.session.note_model_callback();
        self.service_model_thread();
        self.editing = true;
        // 【G5】把"编辑会话中"这个事实推给文档：存档载荷到达时据此判断它是
        // "一次撤销/重做"（必须覆盖）还是"宿主交回一份旧载荷"（必须补缺）。
        self.session.set_in_edit_session(true);
        // 【T23】连同**开始时刻**一起记：`editing_session` 只回答"在不在会话里"，
        // 而"在会话里多久了"才是插件侧判定"宿主不会再来收口"的唯一依据。
        self.session.note_editing_started();
        log::info!("[ara] begin_editing");
        Ok(())
    }

    fn end_editing(
        &mut self,
        _document: &mut Self::Document,
        _host: &HostContentScope<'_, '_>,
    ) -> Result<(), AraError> {
        // 【为什么要量这一层】ARA 回调是宿主**直接**进入我们的代码，占住的正是宿主主
        // 线程。超过 1 s 就会让 Windows 把窗口画成"未响应"，而日志里此前只有"发布了
        // 什么"，没有"花了多久"。
        let _host_thread = crate::host::RoleGuard::enter(crate::host::HostThreadRole::AraModel);
        let _callback = crate::host::AraCallbackGuard::enter("end_editing");
        self.session.note_model_callback();
        crate::host::mark_progress("end_editing:prune_source_reads");
        self.source_reads.retain(|_, job| !job.finished());
        self.retired_source_reads.retain(|(_, job)| !job.finished());
        self.service_model_thread();
        self.editing = false;
        self.session.set_in_edit_session(false);
        self.session.note_editing_finished();
        // 【一批内容变化在这里收敛成一次失效】`create/update/destroy_playback_region`
        // 在本次编辑会话里可能各被调用几十次（粘贴 52 个 item 就是 52 次 create）；
        // 它们只 `fetch_add`，真正的 `clear_renderers` 由这一句做一次。
        //
        // 【为什么必须在装配之前】`clear_renderers` 把 `ready` 按回 false 并推进
        // `revision`；放在装配之后会让刚发布的这份时间线立刻被判成"未就绪"。
        self.session.flush_content_invalidation();
        // 【停滞看门狗的阶段标记】这一句是全插件最长的一段"宿主主线程被我们占住"：
        // 全量重映射 + 装配 + 发布。它必须能在挂起现场被单独点名（见 host::stall_watch）。
        crate::host::mark_progress("end_editing:remap_and_log");
        // 【为什么模型重映射**不**交给结构闸】它是一次**模型级**收口：`region_rows`
        // 与 `track_bindings` 的权威在模型手里，而模型只能由 ARA 线程改写
        // （`ModelHandle` 不是 `Send`/`Sync`，见 `forced_edit_close` 的说明）。
        // 把它推迟到闸上就意味着"等宿主下一次回调再发布" —— 而一次**孤立**的编辑
        // 之后宿主可能很久不再回调，时间线会停在上一版（那是比卡顿糟得多的回归）。
        //
        // 真正被风暴放大的是**文档级**的那部分（枚举整棵轨道树、重绑全部 region、
        // 重建整条时间线），它现在只登记、由闸收口一次（见 `remap_and_log` 末尾的
        // `note_structure_change`）。重映射本身是 `O(region)`，与文档规模同阶。
        let rollup_started = std::time::Instant::now();
        let was_deferred = self.deferred_remap;
        let now = std::time::Instant::now();
        let merged = self.defer_remap_if_recent(now);
        if !merged {
            self.publish_remap_now(now);
        }
        self.note_publish_round(rollup_started.elapsed(), merged, was_deferred);
        Ok(())
    }

    fn destroy_document(&mut self, _document: Self::Document) {
        // 合并窗口里的待办在文档销毁后没有任何意义：下一份文档的第一笔收口
        // 必须是**立即**发布，而不是被上一份文档的窗口推迟。
        self.deferred_remap = false;
        self.deferred_since = None;
        self.remap_deadline = None;
        self.last_remap_at = None;
        self.session.close();
        region_owners()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove_document(self.document_id);
        log::info!("[ara] document destroyed");
    }

    fn flush_pending_model_updates(&mut self) -> bool {
        let _host_thread = crate::host::RoleGuard::enter(crate::host::HostThreadRole::AraModel);
        self.service_model_thread();
        // 即使模型不脏，region 增删留下的 head/tail 快照也必须在宿主下一次查询前装好。
        self.flush_pending_head_tail();
        let now = std::time::Instant::now();
        let deferred_due = self.deferred_remap && self.remap_deadline.is_none_or(|at| now >= at);
        if !self.model_dirty && !deferred_due {
            return false;
        }
        if self.deferred_remap && !deferred_due {
            return false;
        }
        log::info!("[ara] flushing pending model changes without endEditing");
        crate::host::mark_progress("flush_pending_model_updates:remap_and_log");
        self.publish_remap_now(now);
        true
    }

    /// 【T23】取走插件侧置位的"强制收口编辑会话"请求。
    ///
    /// 【为什么读的是文档原子量】置位者可能是视图定时器或音频线程，而本方法在 ARA
    /// 模型线程上跑 —— 两者之间唯一的合法通道就是一个原子量。`swap` 保证同一次请求
    /// 只被消费一次（否则每次回调都会重跑一次全量重映射）。
    fn take_forced_edit_close(&mut self) -> bool {
        self.service_model_thread();
        self.session
            .forced_edit_close
            .swap(false, std::sync::atomic::Ordering::AcqRel)
    }

    /// 【T23】取走"把积压模型变化 flush 一次"的请求。
    fn take_forced_model_flush(&mut self) -> bool {
        self.session
            .forced_model_flush
            .swap(false, std::sync::atomic::Ordering::AcqRel)
    }
}

impl MusicalContexts for ModelHandle {
    type MusicalContext = ();

    fn create_musical_context(
        &mut self,
        _context: &CreateContext,
        properties: MusicalContextProperties,
        host: &HostContentScope<'_, '_>,
    ) -> Result<Self::MusicalContext, AraError> {
        self.mark_model_dirty();
        self.document.musical_contexts.push(AraMusicalContext {
            name: properties.name().map(str::to_owned),
            region_sequences: Vec::new(),
        });
        // 【为什么要在这里真读】宿主经 ARA 给出的 tempo map / 拍号是音乐上下文的权威
        // 内容，而 `createMusicalContext` 是它唯一可靠的到达点（有些宿主不会为内容的
        // 变化单独发 `updateMusicalContextContent`）。读不到时保持 `None`，
        // 投影退回 VST3 的单点 tempo。
        self.session
            .set_ara_tempo_map(read_host_musical_content(host));
        Ok(())
    }

    fn update_musical_context(
        &mut self,
        _state: &mut Self::MusicalContext,
        properties: MusicalContextProperties,
        _host: &HostContentScope<'_, '_>,
    ) -> Result<(), AraError> {
        // 【为什么必须实现】此前落 trait 默认空实现。`MusicalContext = ()`，没有 per-context
        // 状态可改，但**名字**是文档级的展示信息，宿主改名时插件应当跟上。
        // 名字落在第一个 context 上（与 `create_region_sequence` 的归属口径一致）。
        self.mark_model_dirty();
        if let Some(context) = self.document.musical_contexts.first_mut() {
            context.name = properties.name().map(str::to_owned);
        }
        Ok(())
    }

    fn update_musical_context_content(
        &mut self,
        _state: &mut Self::MusicalContext,
        range: Option<ContentTimeRange>,
        flags: ContentUpdateScopes,
        host: &HostContentScope<'_, '_>,
    ) -> Result<(), AraError> {
        // 【为什么必须实现】宿主**改工程速度**走的就是这个回调。此前落默认空实现，
        // 于是变速后插件既不知道 tempo map 变了、也不会重算已发布 region 的拉伸比
        // （`playback_rate` 只在宿主重推 region 几何时才会更新）。
        //
        // 这里重读 tempo map：投影缓存以它为键，重读即失效，下一次投影就会用新速度
        // 重建 tempo 点与拍号网格。同时 `playback_rate` 的更正依赖宿主重推 region
        // 几何 —— 那一条由 `update_playback_region` 负责，与这里互补。
        log::info!(
            "[ara] musical_context content updated: range={:?} scopes={:?}",
            range,
            flags
        );
        self.mark_model_dirty();
        self.session
            .set_ara_tempo_map(read_host_musical_content(host));
        self.sync_session_derived_tables();
        Ok(())
    }

    fn destroy_musical_context(&mut self, _state: Self::MusicalContext) {
        self.mark_model_dirty();
        // 【为什么必须实现】此前落 trait 默认空实现。宿主删除 musical context 时，
        // 它下面的 region sequence 一并消失；不清的话这些序列的身份与参数根边
        // 会一直留到文档关闭。
        //
        // 只处理"最后一个 context"：`create_region_sequence` 也把新序列归到最后一个
        // context，两者对称。多个 context 并存时宿主极少删除中间的，那种情形由
        // 上面的序列级销毁各自收口。
        if self.document.musical_contexts.len() > 1 {
            self.document.musical_contexts.pop();
        }
        log::info!("[ara] musical_context destroyed");
        self.sync_session_derived_tables();
    }
}

/// F-2 取证探针：宿主到底提不提供速度 / 拍号 / 调号内容？
///
/// 【为什么要先取证再动手】HiFiShifter 的渲染锚定在音乐上下文上，而 ARA 的
/// `Tempo` / `BarSignatures` / `KeySignatures` 内容**不是**"规范里有就一定有"：
/// REAPER 是否实现、实现到什么程度，只能实测。猜错的方向会一路渗进渲染缓存键。
///
/// 【为什么只记"有没有、几条"】`HostContentScope` 是 `!Send`，只在本次回调内有效，
/// 而且读事件要按类型逐个解包 —— 先拿到"宿主提供 / 不提供"这一条事实就够决定
/// 方案形状；真正消费（微分求 BPM、合并拍号）等这一条事实出来再做。
/// 宿主经 ARA 音乐上下文给出的**真实** tempo map 与拍号。
///
/// 【为什么必须真读】此前 `probe_host_musical_content` 只把条数记进日志，于是插件只用
/// VST3 `ProcessContext` 的**单点** tempo —— 带 tempo map 的工程里，小节/拍网格与
/// musical-time 投影只有 playhead 处是对的。而 `Tempo` / `BarSignatures` 是 ARA 2.0 的
/// 一等内容类型（`ARAContentTempoEntry` / `ARAContentBarSignature`），拿得到就该用。
/// 宿主经 ARA 音乐上下文给出的**真实** tempo map 与拍号。
///
/// 【为什么是 re-export】它与 REAPER 原生 markers 读取共用同一份结构（内核的
/// `HostTempoMap`）—— 两份同形类型必然漂移，而 `compose_plugin_tempo_map` 是
/// 内核里的纯函数，要能独立单测。
pub(crate) use hifishifter_kernel::state::HostTempoMap;

/// ARA tempo 事件（纯输入，便于单测）。
#[derive(Debug, Clone, Copy)]
struct AraTempoEvent {
    time_sec: f64,
    quarter: f64,
}

/// ARA 拍号事件（只给四分音符位置）。
#[derive(Debug, Clone, Copy)]
struct AraBarEvent {
    quarter: f64,
    numerator: u32,
    denominator: u32,
}

/// 把"四分音符位置"换算成秒。
///
/// `tempo` 是 `(秒, 四分音符, bpm)`，按四分音符升序；分段恒速。落在首点之前取首点，
/// 末点之后按最后一段速度外推。
fn quarters_to_seconds(tempo: &[(f64, f64, f64)], quarter: f64) -> Option<f64> {
    let first = tempo.first()?;
    if quarter <= first.1 {
        return Some(first.0);
    }
    for pair in tempo.windows(2) {
        let (sec0, q0, bpm) = pair[0];
        let (_, q1, _) = pair[1];
        if quarter <= q1 {
            if !bpm.is_finite() || bpm <= 0.0 {
                return Some(sec0);
            }
            return Some(sec0 + (quarter - q0) * 60.0 / bpm);
        }
    }
    let (sec, q, bpm) = *tempo.last()?;
    if !bpm.is_finite() || bpm <= 0.0 {
        return Some(sec);
    }
    Some(sec + (quarter - q) * 60.0 / bpm)
}

/// ARA 音乐内容 → 内核 `HostTempoMap` 的**纯函数**。
///
/// - 非有限 / 负位置 / 非单调（排序后仍重复）的事件丢弃；
/// - 至少两个有效 tempo 点才构成可推导的 map（单点不伪造第二点）；
/// - 首段速度由第一到第二点推出，末段沿用前一段；
/// - 拍号 quarter 用同一份 tempo 分段映射换算成秒。
fn build_ara_host_tempo_map(tempo: &[AraTempoEvent], bars: &[AraBarEvent]) -> Option<HostTempoMap> {
    let mut points: Vec<(f64, f64)> = tempo
        .iter()
        .filter(|event| {
            event.time_sec.is_finite()
                && event.quarter.is_finite()
                && event.time_sec >= 0.0
                && event.quarter >= 0.0
        })
        .map(|event| (event.quarter, event.time_sec))
        .collect();
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    points.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9);
    if points.len() < 2 {
        return None;
    }
    let mut raw: Vec<(f64, f64, f64)> = Vec::with_capacity(points.len());
    for index in 0..points.len() {
        let (q0, sec0) = points[index];
        let bpm = if index + 1 < points.len() {
            let (q1, sec1) = points[index + 1];
            let dq = q1 - q0;
            let dt = sec1 - sec0;
            if dq > 1e-9 && dt > 1e-9 {
                60.0 * dq / dt
            } else {
                0.0
            }
        } else {
            0.0
        };
        raw.push((sec0, q0, bpm));
    }
    // 末段沿用前一段有效速度；中间无效段也尽量沿用上一段，但绝不凭空造第一段。
    let mut last_bpm = 0.0;
    for (_, _, bpm) in &mut raw {
        if bpm.is_finite() && *bpm > 0.0 {
            last_bpm = *bpm;
        } else {
            *bpm = last_bpm;
        }
    }
    if raw
        .first()
        .is_none_or(|(_, _, bpm)| !bpm.is_finite() || *bpm <= 0.0)
    {
        return None;
    }
    let tempo_points: Vec<(f64, f64)> = raw
        .iter()
        .filter(|(_, _, bpm)| bpm.is_finite() && *bpm > 0.0)
        .map(|(sec, _, bpm)| (*sec, *bpm))
        .collect();
    if tempo_points.len() < 2 {
        return None;
    }
    let mut meter: Vec<(f64, u32, u32)> = bars
        .iter()
        .filter(|bar| {
            bar.quarter.is_finite()
                && bar.quarter >= 0.0
                && bar.numerator > 0
                && bar.denominator > 0
        })
        .filter_map(|bar| {
            let sec = quarters_to_seconds(&raw, bar.quarter)?;
            sec.is_finite()
                .then_some((sec, bar.numerator, bar.denominator))
        })
        .collect();
    meter.sort_by(|a, b| a.0.total_cmp(&b.0));
    meter.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-6);
    Some(HostTempoMap {
        tempo: tempo_points,
        meter,
    })
}

/// 读取宿主的 tempo map 与拍号；读不到就返回 `None`（调用方退回单点 tempo）。
///
/// 【为什么保留 grade 日志】"宿主提不提供内容"是宿主差异的第一手证据，而读取本身
/// 可能失败。两者分开记，下一次排障时一眼能看出是"宿主不给"还是"我们没读"。
fn read_host_musical_content(host: &HostContentScope<'_, '_>) -> Option<HostTempoMap> {
    let Some(context) = host.current_musical_context() else {
        log::info!("[ara] musical content: no current context in this scope");
        return None;
    };
    for (name, grade) in [
        ("tempo", host.musical_context_grade::<Tempo>(context)),
        (
            "bar_signatures",
            host.musical_context_grade::<BarSignatures>(context),
        ),
        (
            "key_signatures",
            host.musical_context_grade::<KeySignatures>(context),
        ),
    ] {
        match grade {
            Ok(grade) => log::info!("[ara] musical content {name}: grade={grade:?}"),
            Err(error) => log::info!("[ara] musical content {name}: unavailable ({error})"),
        }
    }

    let mut tempo: Vec<AraTempoEvent> = Vec::new();
    match host.musical_context::<Tempo>(context, None) {
        Ok(mut reader) => {
            for index in 0..reader.len() {
                let Ok(event) = reader.event(index) else {
                    continue;
                };
                tempo.push(AraTempoEvent {
                    time_sec: event.time_position(),
                    quarter: event.quarter_position(),
                });
            }
        }
        Err(error) => log::info!("[ara] tempo entries unavailable: {error}"),
    }
    let mut bars: Vec<AraBarEvent> = Vec::new();
    match host.musical_context::<BarSignatures>(context, None) {
        Ok(mut reader) => {
            for index in 0..reader.len() {
                let Ok(event) = reader.event(index) else {
                    continue;
                };
                bars.push(AraBarEvent {
                    quarter: event.position(),
                    numerator: u32::try_from(event.numerator()).unwrap_or(0),
                    denominator: u32::try_from(event.denominator()).unwrap_or(0),
                });
            }
        }
        Err(error) => log::info!("[ara] bar signatures unavailable: {error}"),
    }

    let map = build_ara_host_tempo_map(&tempo, &bars);
    match map.as_ref() {
        Some(map) => log::info!(
            "[ara] musical content: {} tempo point(s), {} bar signature(s)",
            map.tempo.len(),
            map.meter.len()
        ),
        None => log::info!(
            "[ara] musical content: insufficient tempo content (need at least two valid points)"
        ),
    }
    map
}

impl RegionSequences for ModelHandle {
    type RegionSequence = usize;

    fn create_region_sequence(
        &mut self,
        context: &CreateContext,
        properties: RegionSequenceProperties,
    ) -> Result<Self::RegionSequence, AraError> {
        self.mark_model_dirty();
        // 归到第一个（通常也是唯一一个）musical context 下；没有就现建一个。
        if self.document.musical_contexts.is_empty() {
            self.document.musical_contexts.push(AraMusicalContext {
                name: None,
                region_sequences: Vec::new(),
            });
        }
        // 【T7：优先复用已销毁的槽位】`destroy_region_sequence` 只抹掉槽位的身份，
        // 不删除占位条目（删除会让后续序列前移、身份整体错位）。如果这里继续
        // "永远追加"，宿主每做一次"销毁 + 重建"就会让扁平向量增长一格，而
        // `sequence_refs` / `sequence_persistent_ids` / `live_sequences` 全部跟着长。
        // 复用一个已销毁槽位与 `allocate_region` 复用已销毁 region 槽位是同一手法：
        // 下标稳定 ⇒ `region_sequence_index` 与 `sequence_model_ref` 的映射天然稳定。
        let reused = self
            .document
            .musical_contexts
            .iter()
            .flat_map(|context| context.region_sequences.iter())
            .enumerate()
            .find(|(slot, _)| self.destroyed_sequences.contains(slot))
            .map(|(slot, _)| slot);
        let index = match reused {
            Some(index) => {
                // 就地覆盖占位条目：`destroy_region_sequence` 保留了它的位置。
                if let Some(slot) = self
                    .document
                    .musical_contexts
                    .iter_mut()
                    .flat_map(|context| context.region_sequences.iter_mut())
                    .nth(index)
                {
                    slot.name = properties.name().map(str::to_owned);
                    slot.order_index = properties.order_index();
                    slot.color = host_color_hex(properties.color());
                    slot.playback_region_count = 0;
                }
                self.destroyed_sequences.remove(&index);
                index
            }
            None => {
                let index = self
                    .document
                    .musical_contexts
                    .iter()
                    .map(|context| context.region_sequences.len())
                    .sum();
                let context_index = self.document.musical_contexts.len() - 1;
                self.document.musical_contexts[context_index]
                    .region_sequences
                    .push(AraRegionSequence {
                        name: properties.name().map(str::to_owned),
                        order_index: properties.order_index(),
                        color: host_color_hex(properties.color()),
                        playback_region_count: 0,
                    });
                index
            }
        };
        // 【序列身份取自 realtime key，不是 persistentID】`ARARegionSequenceProperties`
        // 只有 name / orderIndex / musicalContextRef / color（`ARAInterface.h:775-793`），
        // **没有** persistentID（audio source / modification / processing algorithm 才有）。
        // 能拿到的稳定令牌就是宿主的 model-ref key —— 同一文档内它不随重排而变。
        // 拿不到 key 时记空串，映射层随即退回位置身份。
        let sequence_key = context.realtime_key().unwrap_or(0);
        // 【T10：这里是**覆盖**一个槽位，不是插入一个新槽位】
        //
        // `reused` 分支保证 `index < len`（被销毁的槽位仍占着位置），而 `Vec::insert`
        // 在 `index < len` 时是"插入并右移"：两张表各长一格，`index` 之后的所有序列
        // 身份整体错位一位。后果按严重度排列：
        //   * 第二条真实序列的 id 变成空串 ⇒ 轨道 id 退化成 `ara-track-{slot}` ⇒
        //     用户看到一条"新轨"，参数/名字/颜色/顺序全丢；
        //   * `region_sequence_of` 按 ref 解析时命中被右移过的槽位 ⇒ 同一批 clip
        //     分裂到两条轨（"分割后多出一条轨"）；
        //   * 每 split 一次两张表各长一格，长会话里是无界增长。
        //
        // 覆盖语义只能用 `assign`。三张表（`sequence_persistent_ids` /
        // `sequence_refs` / `region_sequences`）必须**严格同长、同下标**，
        // 否则 `MappingIdentities::live_sequences`（按第一张表的长度生成）会错位。
        // 【G3】优先认领一条刚被销毁的序列的身份：宿主重建序列时 `realtime_key`
        // 必然改变，而轨道 id 是从它派生的 —— 不认领就等于"整条轨换了一个人"，
        // 它的参数会被判成"查不到宿主身份"。
        let identity = self
            .claim_sequence_death(properties.order_index(), properties.name())
            .unwrap_or_else(|| sequence_key.to_string());
        Self::set_sequence_slot(&mut self.sequence_persistent_ids, index, identity);
        // 与扁平序列槽位一一对应：region 的 `sequence_model_ref` 靠它翻译回槽位。
        Self::set_sequence_slot(&mut self.document.sequence_refs, index, sequence_key);
        if let Some(handle) = context.object_handle() {
            self.sequence_index_by_handle.insert(handle, index);
        }
        if let Some(key) = context.realtime_key() {
            self.sequence_index_by_model_ref.insert(key as usize, index);
            self.session
                .sequence_regions
                .lock_or_recover()
                .insert(key, HashSet::new());
            // 记录 sequence → 轨道下标：空 sequence（无 region）也要能被认成参数根。
            self.session
                .sequence_track_index
                .lock_or_recover()
                .insert(key, index);
        }
        Ok(index)
    }

    fn update_region_sequence(
        &mut self,
        state: &mut Self::RegionSequence,
        properties: RegionSequenceProperties,
    ) -> Result<(), AraError> {
        // 【为什么必须实现】此前落 trait 默认空实现：宿主重命名轨道、或改变序列顺序时
        // 插件毫无反应，而 `order_index` 被读入后**从未使用**（映射层按枚举顺序排 track），
        // 于是"宿主把轨往下挪"在插件里看起来什么都没发生。
        self.mark_model_dirty();
        let sequences = self
            .document
            .musical_contexts
            .iter_mut()
            .flat_map(|context| context.region_sequences.iter_mut())
            .nth(*state);
        let Some(sequence) = sequences else {
            return Err(AraError::InvalidState(
                "region sequence state is not in the document",
            ));
        };
        sequence.name = properties.name().map(str::to_owned);
        sequence.order_index = properties.order_index();
        sequence.color = host_color_hex(properties.color());
        log::info!(
            "[ara] region_sequence #{state} updated: name={:?} orderIndex={}",
            sequence.name,
            sequence.order_index
        );
        self.sync_session_derived_tables();
        Ok(())
    }

    fn destroy_region_sequence(&mut self, state: Self::RegionSequence) {
        self.mark_model_dirty();
        // 【为什么必须实现】此前落 trait 默认空实现，而 `region_sequences` 是 push-only 的：
        // 宿主删除一条轨道后，它的 `ara-track-N` 身份与 `params_by_root_track` 条目
        // 一直留到文档关闭 —— 用户看到插件里有一条已经不存在的轨，且它的参数还在参与渲染。
        //
        // 同 `destroyed_sequences` 口径：不 compact 下标，只把该槽的宿主身份抹掉。
        // 映射层看到空身份就退回位置身份，而 `sequence_track_index` 由下方清除，
        // 于是这条序列不再被认成参数根。
        self.destroyed_sequences.insert(state);
        // 【G3】先把它记成"待认领"，再抹空。顺序不能反：抹空之后就没有身份可认领了。
        {
            let key = self
                .sequence_persistent_ids
                .get(state)
                .cloned()
                .unwrap_or_default();
            if !key.is_empty() {
                let (order, name) = self
                    .document
                    .musical_contexts
                    .iter()
                    .flat_map(|context| context.region_sequences.iter())
                    .nth(state)
                    .map(|sequence| (sequence.order_index, sequence.name.clone()))
                    .unwrap_or((0, None));
                self.remember_sequence_death(order, name, key);
            }
        }
        if let Some(id) = self.sequence_persistent_ids.get_mut(state) {
            id.clear();
        }
        // 【T7：把宿主身份从 ref 表与反向表里一起抹掉】只清 `sequence_persistent_ids`
        // 不够 —— `region_sequence_of` **首选**按 `sequence_model_ref` 解析
        // （`mapping.rs`），旧 ref 若还留在表里，存活 region 会继续解析到这个语义
        // 已变的槽位，于是同一批 clip 被分到两条轨（用户报的"分割后多出一条轨"）。
        // 清零而不是删除：`sequence_refs` 的下标必须与 `sequence_persistent_ids` /
        // `live_sequences` 对齐，删除会让后续序列前移、身份整体错位。
        if let Some(reference) = self.document.sequence_refs.get_mut(state) {
            let old = *reference;
            *reference = 0;
            if old != 0 {
                self.sequence_index_by_model_ref.remove(&(old as usize));
            }
        }
        self.sequence_index_by_handle
            .retain(|_, index| *index != state);
        if let Some(sequences) = self
            .document
            .musical_contexts
            .iter_mut()
            .flat_map(|context| context.region_sequences.iter_mut())
            .nth(state)
        {
            sequences.name = None;
            sequences.playback_region_count = 0;
        }
        // 清掉"被分配了 sequence 却没有 clip"的参数根边，否则已删除的轨仍会留下。
        self.session
            .sequence_regions
            .lock_or_recover()
            .retain(|key, _| {
                self.session
                    .sequence_track_index
                    .lock_or_recover()
                    .get(key)
                    .copied()
                    != Some(state)
            });
        self.session
            .sequence_track_index
            .lock_or_recover()
            .retain(|_, index| *index != state);
        log::info!("[ara] region_sequence destroyed #{state}");
        self.sync_session_derived_tables();
    }
}

impl AudioSources for ModelHandle {
    type AudioSource = usize;

    /// 源几何变化必须撤销旧 PCM；不把新的采样率/长度继续与旧内容混用。
    fn update_audio_source(
        &mut self,
        state: &mut Self::AudioSource,
        properties: AudioSourceProperties,
        host: &HostContentScope<'_, '_>,
    ) -> Result<(), AraError> {
        self.mark_model_dirty();
        let source = self
            .document
            .audio_sources
            .get_mut(*state)
            .ok_or(AraError::InvalidArgument("unknown source"))?;
        self.session.clear_renderers();
        self.session
            .sources
            .lock_or_recover()
            .remove(&source.persistent_id);
        self.session
            .edit_sources
            .lock_or_recover()
            .remove(&source.persistent_id);
        source.persistent_id = properties.persistent_id().to_string();
        source.name = properties.name().map(str::to_owned);
        source.sample_rate = properties.sample_rate();
        source.sample_count = properties.sample_count();
        source.channel_count = properties.channel_count();
        source.duration_seconds = source.sample_count as f64 / source.sample_rate;
        let persistent_id = source.persistent_id.clone();
        self.source_content_version_bump(&persistent_id);
        self.refresh_source_pcm(*state, host);
        Ok(())
    }

    /// undo history 中停用源时立即撤销准备好的 PCM；恢复后重新读取。
    fn deactivate_audio_source(
        &mut self,
        state: &mut Self::AudioSource,
        deactivate: bool,
        host: &HostContentScope<'_, '_>,
    ) -> Result<(), AraError> {
        self.mark_model_dirty();
        if let Some(source) = self.document.audio_sources.get_mut(*state) {
            source.deactivated = deactivate;
        }
        if deactivate {
            self.session.clear_renderers();
            if let Some(source) = self.document.audio_sources.get(*state) {
                self.session
                    .edit_sources
                    .lock_or_recover()
                    .remove(&source.persistent_id);
            }
        }
        // 【为什么两个方向都要刷新】旧实现只在 `deactivate == true` 时刷新，重新
        // 激活（`false`）什么都不做：源永远停在"已停用 + 无 PCM"的状态，界面显示
        // "正在等待宿主完成音频分配"。重新激活必须重读 PCM 并重排快照。
        self.refresh_source_pcm(*state, host);
        Ok(())
    }

    /// 源销毁时撤销访问和快照，不能继续播已销毁源的缓存。
    fn destroy_audio_source(&mut self, state: Self::AudioSource, host: &HostContentScope<'_, '_>) {
        self.cancel_source_read(state);
        self.mark_model_dirty();
        self.session.clear_renderers();
        if let Some(source) = self.document.audio_sources.get(state) {
            self.session
                .edit_sources
                .lock_or_recover()
                .remove(&source.persistent_id);
        }
        // 【T7】源被**销毁**是"已发布 PCM 必须消失"的三种情形之一：这里连同状态一起清掉。
        if let Some(source) = self.document.audio_sources.get(state) {
            self.session
                .source_states
                .lock_or_recover()
                .remove(&source.persistent_id);
        }
        if let Some(source) = self.document.audio_sources.get_mut(state) {
            source.sample_access_enabled = false;
        }
        self.refresh_source_pcm(state, host);
    }

    fn retry_failed_source_read(
        &mut self,
        state: &mut Self::AudioSource,
        host: &HostContentScope<'_, '_>,
    ) -> bool {
        let Some(source) = self.document.audio_sources.get(*state) else {
            return false;
        };
        let id = source.persistent_id.clone();
        let readable = source.sample_access_enabled && !source.deactivated;
        if !readable {
            return false;
        }
        // 【T9：重试不再只服务"读失败"】宿主收回一次样本访问之后，源会停在
        // `Revoked`（PCM 仍然保留），而恢复**不能**只押在"宿主记得再发一次 enable"
        // 上 —— 那条回调丢了就再也不会来。这里把"可读但没有 PCM / 上一次读失败"
        // 都纳入重试，由桥在 `notifyModelUpdates` 与样本访问变更时驱动（限流 1 s）。
        let needs_read = {
            let states = self.session.source_states.lock_or_recover();
            states.get(&id) != Some(&crate::render::document::SourceState::Published)
        };
        if !needs_read {
            return false;
        }
        self.refresh_source_pcm(*state, host);
        !self
            .session
            .source_failures
            .lock_or_recover()
            .contains_key(&id)
    }

    fn create_audio_source(
        &mut self,
        context: &CreateContext,
        properties: AudioSourceProperties,
        _host: &HostContentScope<'_, '_>,
    ) -> Result<Self::AudioSource, AraError> {
        self.mark_model_dirty();
        let persistent_id = properties.persistent_id().to_string();
        let sample_rate = properties.sample_rate();
        let sample_count = properties.sample_count();
        let index = self.document.audio_sources.len();
        self.document.audio_sources.push(AraAudioSource {
            persistent_id: persistent_id.clone(),
            name: properties.name().map(str::to_owned),
            sample_rate,
            sample_count,
            // 源时长由采样率与样本数推出：ARA 对象模型不带独立的时长字段。
            duration_seconds: if sample_rate > 0.0 {
                sample_count as f64 / sample_rate
            } else {
                0.0
            },
            channel_count: properties.channel_count(),
            sample_access_enabled: false,
            deactivated: false,
        });
        if let Some(handle) = context.object_handle() {
            self.source_index_by_handle.insert(handle, index);
        }
        log::info!(
            "[ara] audio_source #{index}: persistentID={persistent_id} sampleRate={sample_rate} sampleCount={sample_count}"
        );
        Ok(index)
    }

    fn update_audio_source_content(
        &mut self,
        state: &mut Self::AudioSource,
        _range: Option<ContentTimeRange>,
        _flags: ContentUpdateScopes,
        host: &HostContentScope<'_, '_>,
    ) -> Result<(), AraError> {
        // 内容变了 → 版本号前进。渲染缓存据此失效（设计 §4.5）。
        self.mark_model_dirty();
        // 【T-A1-4：播放中不撤渲染许可】播放中撤掉快照等于在用户的耳朵里挖一个洞；
        // 旧快照对应的是上一版内容（与 `StaleProcessed` 同一条纪律），比一次静音好。
        // 停播后第一次 prepare 会照常清，所以"内容过期"不会被永久忽略。
        if !self.session.realtime_playing() {
            self.session.clear_renderers();
        }
        // 【T12：读到新版本之后再替换】旧实现在这里**先删**已发布的编辑侧副本，再尝试重读。
        // 那一刻若样本访问还没开（后台、undo 历史、宿主整理缓存），新版本读不出来，
        // 而旧版本已经删了 ⇒ 编辑侧 PCM 永久消失，界面只能显示占位（用户看到的
        // "回前台后 Clip 一直等音频"）。现在只推进版本号，替换交给
        // `refresh_source_pcm` 在**读到新版本之后**做。
        let persistent_id = self
            .document
            .audio_sources
            .get(*state)
            .map(|source| source.persistent_id.clone())
            .unwrap_or_default();
        self.source_content_version_bump(&persistent_id);
        self.refresh_source_pcm(*state, host);
        Ok(())
    }

    fn enable_audio_source_samples_access(
        &mut self,
        state: &mut Self::AudioSource,
        enable: bool,
        host: &HostContentScope<'_, '_>,
    ) -> Result<(), AraError> {
        if let Some(source) = self.document.audio_sources.get_mut(*state) {
            source.sample_access_enabled = enable;
        }
        // 【T-B0-1】账本里的 `access=0/0` 此前没有写者：它恒为 0/0，读起来像
        // "宿主一次都没授权过"。补上之后，"授权了几次、收回了几次"第一次可读。
        self.ledger.note_enable_access(enable);
        if enable {
            self.session
                .samples_access_granted
                .store(true, std::sync::atomic::Ordering::Release);
        }
        log::info!("[ara] audio_source samples_access enable={enable}");
        self.refresh_source_pcm(*state, host);
        Ok(())
    }
}

impl ModelHandle {
    /// 授权刷新撤销旧快照；内容/几何回调另行推进模型版本，仅从授权scope读取。
    ///
    /// 【T7：已发布的 PCM 只在三种情况下消失】源被销毁、内容版本换了且新版本就绪、
    /// 文档关闭。其余一切"暂时不可读"（样本访问被收回、源被放进 undo 历史、后台、
    /// 读取失败）都**保留**上一份，只改状态。
    ///
    /// 【为什么这条是"后台切回来之后 Clip 一直等宿主音频"的根因】旧实现在最开头
    /// 无条件 `sources.remove(...)`：宿主收回一次访问就等于永久丢掉音频，而恢复
    /// 只依赖"宿主记得再发一次 enable"——那条回调丢了就再也不会来。用户唯一的
    /// 出路是删掉插件再加。
    ///
    /// 【为什么不会让旧音频盖住新内容】内容变化时 `source_content_version` 会前进，
    /// 而 `SourcePcm` 带 `version`，渲染缓存键含它。保留旧 PCM 的那一窗口里渲染读到
    /// 的是**上一版内容**——与 Capture 的 `StaleProcessed` 是同一条既有纪律。
    fn cancel_source_read(&mut self, index: usize) {
        if let Some(job) = self.source_reads.remove(&index) {
            job.cancel(&self.session);
            self.retired_source_reads.push((index, job));
        }
    }

    fn refresh_source_pcm(&mut self, index: usize, host: &HostContentScope<'_, '_>) {
        // 【T-A1-4：这里**不能**无条件撤渲染权威】本函数被宿主每一次内容/访问变化调用，
        // 也被我们自己的 1 s 重试调用。旧实现在最开头 `revoke_renderers()`，于是
        // "一次重试"就硬清全部快照 ⇒ 每个重试周期一次静音。真正需要撤的只有一件事：
        // **我们已经有的那份 PCM 现在读不到**（那条分支里才撤）。
        let Some(source) = self.document.audio_sources.get(index).cloned() else {
            return;
        };
        self.retired_source_reads
            .retain(|(source, job)| *source != index || !job.finished());
        let version = self.source_content_version(&source.persistent_id);
        let id = source.persistent_id.clone();
        let readable = source.sample_access_enabled && !source.deactivated;
        if !readable {
            self.cancel_source_read(index);
            // 【T7】渲染权威表必须撤掉（宿主收回了访问，不能继续播旧采样），但
            // **编辑侧的物化副本保留** —— 那是界面波形的来源，丢了就等于"整条轨
            // 突然空了"。这一对区分正是"暂时不可读"与"从来没有过"的落点。
            self.session.sources.lock_or_recover().remove(&id);
            // 【B5：从未授权 ≠ 被收回】
            //
            // 旧实现在这里**无条件**写 `Revoked`，于是"宿主还没给过访问权"与"宿主
            // 刚刚收回了访问权"变成同一件事。而 `decorate_host_media_locked` 把
            // `Revoked` 报成 `unavailable:source_revoked` —— 一句**终态**断言。
            // 重开工程时宿主通常先建源、后授权：那一小段时间里**每一个** clip 都会被
            // 写成"源被收回"，而正确的说法是"还没有访问权"。
            //
            // 判据取"我们手里有没有这份 PCM"：有 ⇒ 确实是被收回（保留 `Revoked`，
            // 界面说"暂时收回"）；没有 ⇒ 什么都不写（缺席即"从未授权"）。
            let had_pcm = {
                // 【锁序】`edit_sources` 先于 `source_states`（与 `publish_readiness` 同向）。
                self.session
                    .edit_sources
                    .lock_or_recover()
                    .contains_key(&id)
            };
            if had_pcm {
                // 宿主收回了访问：继续播旧采样等于播一份已经失效的结果，这一刻必须撤。
                // 与"一次重试"不同 —— 这是**真的**失去了输入。
                self.session.revoke_renderers();
            }
            let mut states = self.session.source_states.lock_or_recover();
            if had_pcm {
                states.insert(id, crate::render::document::SourceState::Revoked);
            } else {
                states.remove(&id);
            }
            drop(states);
            self.publish_readiness();
            if !self.editing {
                self.session.prepare_renderers();
            }
            return;
        }
        if self.source_reads.get(&index).is_some_and(|job| {
            job.matches(
                version,
                usize::try_from(source.sample_count).unwrap_or(0),
                source.channel_count.max(1) as usize,
                source.sample_rate as u32,
            ) && !job.finished()
        }) {
            return;
        }
        if self.source_reads.get(&index).is_some_and(|job| {
            !job.matches(
                version,
                usize::try_from(source.sample_count).unwrap_or(0),
                source.channel_count.max(1) as usize,
                source.sample_rate as u32,
            )
        }) {
            self.cancel_source_read(index);
        } else {
            self.source_reads.remove(&index);
        }
        let cached = self
            .session
            .edit_sources
            .lock_or_recover()
            .get(&id)
            .cloned();
        let current = cached.as_ref().is_some_and(|pcm| {
            pcm.version == version
                && pcm.planes.len() == source.channel_count.max(1) as usize
                && pcm.sample_rate == source.sample_rate as u32
                && pcm.planes.first().map(Vec::len) == usize::try_from(source.sample_count).ok()
        });
        if current {
            if self.session.source_states.lock_or_recover().get(&id)
                == Some(&crate::render::document::SourceState::Published)
            {
                return;
            }
            // 【T7/WP-6：缓存 PCM 直接重新准入，不重读】宿主在每次批量编辑/撤销里
            // 反复 enable → disable 样本访问；disable 只撤渲染权威，编辑侧副本一直
            // 留着。重新 enable 时若这份副本仍与当前内容代次/几何一致，直接把它
            // 放回渲染权威并置 Published —— 此前这里因为 state 是 Revoked 而走
            // `SourceRead::start`，整份 14.6 M 采样重读 2–3 秒后又在
            // `publish_source_read_result` 里被判定同代而丢弃。
            if let Some(pcm) = cached {
                self.session
                    .sources
                    .lock_or_recover()
                    .insert(id.clone(), pcm);
                self.session
                    .source_states
                    .lock_or_recover()
                    .insert(id.clone(), crate::render::document::SourceState::Published);
                self.session.source_failures.lock_or_recover().remove(&id);
                log::info!(
                    "[ara] source {id} re-admitted the cached PCM after re-access (no read)"
                );
                self.session.note_presentation_changed();
                self.publish_readiness();
                if self.session.model_settled.load(Ordering::Acquire) {
                    self.session.notify_render_input_changed(
                        crate::render::extension::RenderDirtyReason::SourcePublished,
                    );
                }
                if !self.editing {
                    self.session.prepare_renderers();
                }
                return;
            }
        }
        if let Ok(frames) = usize::try_from(source.sample_count) {
            if frames
                .saturating_mul(source.channel_count.max(1) as usize)
                .saturating_mul(4)
                > 64 * 1024
                && source.sample_rate == source.sample_rate.round()
            {
                match crate::render::source_reads::SourceRead::start(
                    host,
                    &self.session,
                    id.clone(),
                    frames,
                    source.channel_count.max(1) as usize,
                    source.sample_rate as u32,
                    version,
                ) {
                    Ok(Some(job)) => {
                        self.source_reads.insert(index, job);
                    }
                    Ok(None) => {}
                    Err(error) => {
                        self.session
                            .source_states
                            .lock_or_recover()
                            .insert(id.clone(), crate::render::document::SourceState::Failed);
                        self.session
                            .source_failures
                            .lock_or_recover()
                            .insert(id, error);
                    }
                }
                self.publish_readiness();
                return;
            }
        }
        let result = usize::try_from(source.sample_count)
            .ok()
            .filter(|_| source.sample_rate == source.sample_rate.round())
            .ok_or(AraError::InvalidArgument("unsupported sample geometry"))
            .and_then(|frames| {
                crate::render::source::read_source_pcm(
                    host,
                    frames,
                    // 【为什么 `.max(1)`】宿主可能报 0 声道（畸形或未初始化）。
                    // `read_source_pcm` 会拒它，但拒的措辞是"通道数不在 1..=2" ——
                    // 那是**素材几何**问题，而 0 声道的真实含义是"未知"，按单声道
                    // 尝试读更接近宿主意图。对照 `create_audio_source` 里同一处
                    // 已经这么做了（`source.channel_count.max(1)`）。
                    source.channel_count.max(1) as usize,
                    source.sample_rate as u32,
                    self.source_content_version(&source.persistent_id),
                )
            });
        match result {
            Ok(pcm) => {
                log::info!(
                    "[ara] host PCM ready source={index} frames={} version={}",
                    source.sample_count,
                    pcm.version
                );
                let pcm = Arc::new(pcm);
                self.session.source_failures.lock_or_recover().remove(&id);
                self.session
                    .source_states
                    .lock_or_recover()
                    .insert(id.clone(), crate::render::document::SourceState::Published);
                self.session.publish_source_pcm(id, pcm);
            }
            Err(error) => {
                // 【为什么单记一份真因】此前只 `log::warn`，于是"授权了却读不出来"
                // 在界面上与"还没认领"长得一模一样（都报 `awaiting_region`）——
                // 用户对着一个永远转不完的占位，无从判断该做什么。记下真因后
                // `decorate_host_media_locked` 把它报成 `source_read_failed`。
                log::warn!("[ara] host PCM unavailable: {error:?}");
                // 【T7】读取失败同样**保留**上一份：宿主样本侧的一次抖动不该让整条轨静音。
                self.session
                    .source_states
                    .lock_or_recover()
                    .insert(id.clone(), crate::render::document::SourceState::Failed);
                self.session
                    .source_failures
                    .lock_or_recover()
                    .insert(id, format!("{error:?}"));
            }
        }
        self.publish_readiness();
        if !self.editing {
            self.session.prepare_renderers();
        }
    }

    /// 把"输入到底可用到什么程度"算成一份读数并发给文档（T2）。
    ///
    /// 【为什么由模型侧算】`audio_sources` / `source_states` / `edit_sources` 三者
    /// 只有模型这一侧能同时看到；文档侧要判这件事就只能反向引用模型。
    ///
    /// 【为什么"有 region 但 0 个源"要单独成一档】那正是重开工程最典型的形状：
    /// 宿主给了 region、却没交付任何音频源。把它与"源有了但还没读出来"分开之后，
    /// 界面第一次能说出"宿主没有交付音频"，而不是永远一句"等待中"。
    fn publish_readiness(&self) {
        let regions = self.session.regions.lock_or_recover().len();
        let with_source = self
            .session
            .regions
            .lock_or_recover()
            .values()
            .filter(|region| {
                self.session
                    .edit_sources
                    .lock_or_recover()
                    .contains_key(&region.audio_source_persistent_id)
            })
            .count();
        // 【为什么先数「能出声的 PCM」】见 `InputVerdict::decide` 的说明：
        // `sample_access_enabled` 回答的是"宿主此刻允不允许读 ARA 样本"，
        // 而不是"我们手里有没有能出声的素材"。
        let usable = self.session.edit_sources.lock_or_recover().len();
        let states = self.session.source_states.lock_or_recover();
        let sources = self.document.audio_sources.len();
        let authorized = self
            .document
            .audio_sources
            .iter()
            .filter(|source| source.sample_access_enabled && !source.deactivated)
            .count();
        let published = states
            .values()
            .filter(|state| **state == crate::render::document::SourceState::Published)
            .count();
        let failed = states
            .values()
            .filter(|state| **state == crate::render::document::SourceState::Failed)
            .count();
        drop(states);
        let model_published = self
            .session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .is_some();
        // 【判据收敛到一处】判定在 `InputVerdict::decide`（纯函数、带单测）。
        // `authorized` 仍然照常上报，但**不再单独决定** verdict —— 否则"宿主不授权
        // ARA 样本"会把整个编辑器永久钉在 `awaiting_samples`，而渲染侧其实正拿着
        // `edit_sources` 里的 PCM 出声。
        let verdict =
            crate::render::document::InputVerdict::decide(sources, published, failed, usable);
        self.session
            .note_readiness(crate::render::document::InputReadiness {
                regions,
                regions_with_source: with_source,
                sources,
                sources_authorized: authorized,
                sources_published: published,
                sources_failed: failed,
                model_published,
                verdict,
            });
    }

    /// 内容版本自增。
    fn source_content_version_bump(&mut self, persistent_id: &str) {
        // 【为什么单独存一张表而不是写进 `AraAudioSource`】`AraAudioSource` 是探针期
        // 定下的样本形状，没有"内容版本"字段；而 `sample_count` / `sample_rate` 是映射层
        // 算时长要用的，不能借来记版本（借了就会读出错误的时长）。
        // 版本号最终由 `stamp_region_generations` 折进 `RegionRow::content_generation`，
        // 也就是内容键里的"代次"那一半。
        let entry = self
            .content_versions
            .entry(persistent_id.to_owned())
            .or_insert(0);
        *entry += 1;
        let version = *entry;
        log::info!("[ara] audio_source content_version {persistent_id}: {version}");
    }
}

impl ModelHandle {
    /// 某个源当前的宿主内容版本（0 = 从未变更）。
    pub fn source_content_version(&self, persistent_id: &str) -> u64 {
        self.content_versions
            .get(persistent_id)
            .copied()
            .unwrap_or(0)
    }

    /// 宿主宣告某个源的内容换代（`updateAudioSourceContent` 的可编程等价物）。
    ///
    /// 【为什么它是唯一入口】除了宿主回调，还有两条路径必须能推进代次：存档恢复
    /// （同一 persistentID 换了内容）与"直接替换已发布 PCM"的诊断/测试路径。让它们
    /// 各自去改私有向量，就会出现"有的路径推了、有的没推" —— 那正是本轮要消灭的
    /// 那类分叉。返回值回答"这个源存在吗"。
    pub fn note_source_content_changed(&mut self, persistent_id: &str) -> bool {
        if persistent_id.is_empty() {
            return false;
        }
        self.source_content_version_bump(persistent_id);
        let generation = self.source_content_version(persistent_id);
        // 【代次与作废一起做】见 `pitch_clip::content_generation`：代次进注册表 ⇒ 键变；
        // 同时把旧键逐出 ⇒ 旧结果不再占着槽位与字节预算。两件事都是"发布方知道、
        // 别人猜不到"的事实，所以只能由发布方做。
        for token in [
            format!("ara://{persistent_id}"),
            format!("file://{persistent_id}"),
            format!("file://ara://{persistent_id}"),
        ] {
            hifishifter_kernel::pitch_clip::note_content_generation(&token, generation);
            hifishifter_kernel::pitch_clip::invalidate_content_token(&token);
        }
        // 装配输入没变（几何没动），所以这里**不**置装配脏标记：身份是内容的事实，
        // 不是几何的事实；让它去触发一次重装只会白白重建整张时间线。
        true
    }
}

impl AudioModifications for ModelHandle {
    type AudioModification = usize;
    /// 与 `AudioSources::AudioSource` 同一个 Rust 类型（本地补丁要求两个 trait 各自声明一次）。
    type AudioSource = usize;

    fn create_audio_modification(
        &mut self,
        context: &CreateContext,
        source: &Self::AudioSource,
        properties: AudioModificationProperties,
    ) -> Result<Self::AudioModification, AraError> {
        self.mark_model_dirty();
        let persistent_id = properties.persistent_id().to_string();
        // 这条边（modification → source）来自本地补丁的 trait 参数：上游把它丢了。
        let audio_source_persistent_id = self
            .document
            .audio_sources
            .get(*source)
            .map(|s| s.persistent_id.clone())
            .unwrap_or_default();
        let index = self.document.audio_modifications.len();
        self.document
            .audio_modifications
            .push(AraAudioModification {
                persistent_id: persistent_id.clone(),
                audio_source_persistent_id,
            });
        // 【为什么留痕】分割时宿主到底走 `createAudioModification` 还是
        // `cloneAudioModification`，决定新半段有没有可继承的父参数。此前两者都无入口
        // 日志，真机上无法回答这个问题 —— 而它是"分割后参数归零"的第一分叉点。
        log::info!(
            "[ara] createAudioModification #{index} persistentID={persistent_id} \
             (no parent: parameters start empty)"
        );
        if let Some(handle) = context.object_handle() {
            self.modification_index_by_handle.insert(handle, index);
            // 通知要按宿主句柄投递，而插件侧状态按 persistentID 索引 —— 这里是唯一
            // 拿得到两者对应关系的时刻（见 `DocumentSession::notify_parameters_changed`）。
            self.session
                .register_modification_handle(&persistent_id, handle);
        }
        Ok(index)
    }

    fn clone_audio_modification(
        &mut self,
        context: &CreateContext,
        source: &Self::AudioModification,
        audio_source: &Self::AudioSource,
        properties: AudioModificationProperties,
    ) -> Result<Self::AudioModification, AraError> {
        self.mark_model_dirty();
        // 【为什么留痕】与 `create_audio_modification` 成对：两者都写一行，真机日志里
        // 才能直接读出"分割时宿主用了哪条原语"，而不是靠推断。
        log::info!(
            "[ara] cloneAudioModification from #{source} -> persistentID={}",
            properties.persistent_id()
        );
        // 克隆出的 modification 基于同一个 source —— 这正是"同一素材被复制成多份"
        // 在 ARA 里的形状，映射层会把它变成同一个 `Clip.source_path` 下的多个 clip。
        let mut cloned = self
            .document
            .audio_modifications
            .get(*source)
            .cloned()
            .unwrap_or_default();
        let parent_persistent_id = cloned.persistent_id.clone();
        cloned.persistent_id = properties.persistent_id().to_string();
        cloned.audio_source_persistent_id = self
            .document
            .audio_sources
            .get(*audio_source)
            .map(|s| s.persistent_id.clone())
            .unwrap_or_else(|| cloned.audio_source_persistent_id.clone());
        let child_persistent_id = cloned.persistent_id.clone();
        let index = self.document.audio_modifications.len();
        self.document.audio_modifications.push(cloned);
        if let Some(handle) = context.object_handle() {
            self.modification_index_by_handle.insert(handle, index);
            self.session
                .register_modification_handle(&child_persistent_id, handle);
        }
        // 【P1：宿主显式给出父】`cloneAudioModification` 是 ARA 对"创建独立变体"的
        // 专用原语（`ARAInterface.h:2653-2656`），因此它**就是**复制/分割的回执 ——
        // 与原生路径的 `SplitMediaItem` 回执同形，且不依赖任何原生扩展。把父的源域
        // 参数整份播给子；此后两者各自独立演化（投影按各自的源窗取子段）。
        //
        // 【为什么键是 modification 级】克隆回调只给出 modification persistentID，
        // 此时还不知道新 region 的 item GUID。因此播到 `mod:` 级；`authority` 的查表
        // 会在 item 级缺席时回退到它，而原生宿主上 item 级一旦被捕获就抢先命中。
        //
        // 【为什么在这里加锁是安全的】本回调由宿主在 `begin_editing`…`end_editing`
        // 之间调用，而 `remap_and_log` 持 `edits` 时只跑纯投影、不回调宿主 ——
        // 不存在"持锁重入宿主"的环路。锁序纪律见 `render/document.rs` 头部注释。
        // 【克隆 audio modification 不需要搬曲线】参数 run 活在工程时间上，与
        // "它属于哪个 modification"无关：新 modification 上的 region 落在同一段
        // 工程时间里，看到的自然就是同一批 run。此前这里要按 modification 键播种
        // 一份源域曲线，是因为曲线存在源域、按 item/modification 索引。
        log::info!(
            "[ara] clone: modification cloned {parent_persistent_id} -> {child_persistent_id}"
        );
        Ok(index)
    }

    fn update_audio_modification(
        &mut self,
        state: &mut Self::AudioModification,
        properties: AudioModificationProperties,
    ) -> Result<(), AraError> {
        // 【为什么必须实现】此前落 trait 默认空实现，于是宿主换掉 modification 的
        // persistentID 时我们毫无反应，而 region 正是按 persistentID 引用它的 ——
        // 下一次映射会把所有引用它的 region 判成 `UnknownModification` 整条跳过。
        self.mark_model_dirty();
        let Some(modification) = self.document.audio_modifications.get_mut(*state) else {
            return Err(AraError::InvalidState(
                "audio modification state is not in the document",
            ));
        };
        let previous = std::mem::replace(
            &mut modification.persistent_id,
            properties.persistent_id().to_string(),
        );
        if previous != modification.persistent_id {
            log::info!(
                "[ara] audio_modification #{state} persistentID: {previous} -> {}",
                modification.persistent_id
            );
            // 通知句柄按 persistentID 索引：换了 ID 就要把登记跟着搬过去，
            // 否则后续的参数变更通知会投给一个已经不存在的键。
            let handle = self
                .modification_index_by_handle
                .iter()
                .find(|(_, index)| **index == *state)
                .map(|(handle, _)| *handle);
            self.session.forget_modification_handle(&previous);
            if let Some(handle) = handle {
                let current = modification.persistent_id.clone();
                self.session.register_modification_handle(&current, handle);
            }
            // 【曲线不需要搬】权威的键是 (root, param, 工程秒)，不是 modification id。
            // 此前这里要把 `mod:{旧ID}` 下的曲线搬到新键，是因为曲线按 modification
            // 索引；现在换 ID 只影响"这条 modification 叫什么"，与曲线无关。
            let _ = &previous;
        }
        // persistentID 是 region 的引用键：它变了，session 的派生表必须立刻跟上，
        // 否则收口前的读取会拿旧键去查，把所有引用它的 region 判成 `UnknownModification`。
        self.sync_session_derived_tables();
        Ok(())
    }

    fn destroy_audio_modification(&mut self, state: Self::AudioModification) {
        self.mark_model_dirty();
        // 【为什么必须实现】此前落 trait 默认空实现，而 `document.audio_modifications`
        // 是 push-only 的：宿主销毁的 modification 永远留在表里，文档随编辑会话无界增长，
        // 且引用它的 region 仍能映射成功（拿着一个已不存在的 modification）。
        //
        // 这里不 compact 下标（与 `destroyed_regions` 同口径）—— 其余 modification 的
        // 下标变了会让 region 的引用边整体错位。只把这一槽标成"已消失"，
        // 映射层看到空 persistentID 就不再认它。
        if let Some(modification) = self.document.audio_modifications.get_mut(state) {
            self.session
                .forget_modification_handle(&modification.persistent_id);
            modification.persistent_id.clear();
            modification.audio_source_persistent_id.clear();
        }
        log::info!("[ara] audio_modification destroyed #{state}");
        // 立刻同步派生表：收口前的渲染/投影不能再看到这个 modification。
        self.sync_session_derived_tables();
    }
}

/// 宿主带来本插件不认识的 `transformationFlags` 位时限流记录一条。
///
/// 【为什么必须留痕】解码只认低四位（1 = Timestretch、2 = TimestretchReflectingTempo、
/// 4 = 内容淡出尾、8 = 内容淡出头）—— 其中 **2 只作留痕、不作语义**：拉伸由"时长差"
/// 表达，映射层用的就是 `durationInModificationTime / durationInPlaybackTime` 这个比值，
/// 而 tempo-reflecting region 的这个比值**正是**宿主算出的速度关系，所以按它渲染就是
/// 这一位所要求的结果（见 `runtime.rs` 的能力声明）。
///
/// 其余位（含未来 SDK 新增位）此前被静默丢弃，违背本插件"逐 region 显式降级"的纪律：
/// 能力协商没谈下来的东西，宿主却可能照给。窗口内每类未知位组合最多一条。
///
/// 【注意】工厂**不广告**的位不会走到这里 —— 库在 `create_playback_region` 里就按
/// `contains` 把整条 region 静默丢成 null 了。这里只处理"已广告、但语义上不参与渲染"的位。
fn log_unknown_transformation_flags(flags: i32) {
    const DECODED_TRANSFORMATION_FLAGS: i32 = 0b1111;
    let unknown = flags & !DECODED_TRANSFORMATION_FLAGS;
    if unknown != 0 {
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            &format!("ara:unknown-transformation-flags:{unknown:#x}"),
            format_args!(
                "[ara] playback region carries transformationFlags 0x{flags:X}; unknown bits {unknown:#x} ignored"
            ),
        );
    }
}

impl PlaybackRegions for ModelHandle {
    type PlaybackRegion = usize;
    /// 与 `AudioModifications::AudioModification` 同一个类型（本地补丁）。
    type AudioModification = usize;
    /// 与 `RegionSequences::RegionSequence` 同一个类型（本地补丁）。
    type RegionSequence = usize;

    fn create_playback_region(
        &mut self,
        context: &CreateContext,
        modification: &Self::AudioModification,
        sequence: &Self::RegionSequence,
        properties: PlaybackRegionProperties,
    ) -> Result<Self::PlaybackRegion, AraError> {
        // 【为什么要量】这条回调跑在宿主主线程上，而 104 个 item 的工程里一次粘贴就是
        // 上百次 —— 它自己慢一点，宿主就多卡一点，且日志里没有任何一行能说明是谁慢。
        let _callback = crate::host::AraCallbackGuard::enter("create_playback_region");
        self.session.note_instance_created();
        // 这两条边（region → modification / region → sequence）来自本地补丁的 trait 参数。
        // 上游的委托层把它们**丢掉**了，而这正是建时间线缺的那两块拼图。
        self.mark_model_dirty();
        let sequence_index = Some(*sequence);
        let modification_persistent_id = self
            .document
            .audio_modifications
            .get(*modification)
            .map(|m| m.persistent_id.clone())
            .unwrap_or_default();
        let source_persistent_id = self
            .document
            .audio_modifications
            .get(*modification)
            .map(|m| m.audio_source_persistent_id.clone())
            .unwrap_or_default();

        let flags = properties.transformation_flags();
        log_unknown_transformation_flags(flags);
        // ARA 的内容淡化旗标（kARAPlaybackTransformationContentBasedFadeAtHead = 8，Tail = 4）。
        // 用数值是为了不依赖 sys 包的常量导出路径 —— 那两个值来自 ARAInterface.h，稳定。
        let has_content_based_fade_at_head = (flags & 8) != 0;
        let has_content_based_fade_at_tail = (flags & 4) != 0;
        let key = context
            .realtime_key()
            .ok_or(AraError::InvalidState("missing region key"))?;
        let index = self.allocate_region(
            key,
            AraPlaybackRegion {
                name: properties.name().map(str::to_owned),
                audio_source_persistent_id: source_persistent_id.clone(),
                audio_modification_persistent_id: modification_persistent_id,
                region_sequence_index: sequence_index,
                // 宿主句柄：按它解析归属，不受"序列重建换 slot"影响（见
                // `AraPlaybackRegion::sequence_model_ref`）。
                sequence_model_ref: properties
                    .region_sequence()
                    .map(|reference| reference.as_raw() as u64),
                start_in_modification_time: properties.start_in_modification_time(),
                duration_in_modification_time: properties.duration_in_modification_time(),
                start_in_playback_time: properties.start_in_playback_time(),
                duration_in_playback_time: properties.duration_in_playback_time(),
                // ARA 的拉伸由"时长差"表达，这个旗标只是声明；映射层用的是时长比值。
                is_timestretch_enabled: (flags & 1) != 0,
                has_content_based_fade_at_head,
                has_content_based_fade_at_tail,
            },
        )?;
        // 【WP-6：O(N) 不留在宿主回调里】只登记，收口时合并成一次安装。
        self.pending_head_tail = true;
        if let Some(sequence) = properties.region_sequence() {
            self.session
                .sequence_regions
                .lock_or_recover()
                .entry(sequence.as_raw() as usize as u64)
                .or_default()
                .insert(key);
        }
        // 【逐对象的生命周期行是 debug】一次粘贴 52 个 item 就是 52 行；它们回答的是
        // "宿主给了我们什么"，而"给了几条、认领了几条"在 `endEditing` 的读数里已经
        // 有一条汇总（见 `log_identity_readings`）。
        log::debug!(
            "[ara] playback_region #{}: source={} startMod={:.6} durationMod={:.6} startPlay={:.6} durationPlay={:.6} flags=0x{:X}",
            index,
            source_persistent_id,
            properties.start_in_modification_time(),
            properties.duration_in_modification_time(),
            properties.start_in_playback_time(),
            properties.duration_in_playback_time(),
            flags as u32,
        );
        // 【为什么必须登记一次内容变化】分割在 ARA 侧是 `destroy(父) + create(左) +
        // create(右)`。`destroy_playback_region` 也会登记，但那次登记发生在**两条新
        // region 还不存在**的时刻；而渲染缓存键 `PreparedVersion` 的五个分量
        // （model / edit / epoch / scope / keys）只要全等，`prepare_job` 就早退。此前
        // `create` 一条都不失效，于是 `revision` 停在 destroy 那一次的值 —— 用户报的
        // "分割后毫无反应"。
        //
        // 【为什么只登记、不当场失效】见 `DocumentSession::note_content_invalidation`：
        // 这一段跑在宿主主线程上，而一次粘贴就是 52 次本回调。逐个 `clear_renderers()`
        // 会让任何在途的宿主枚举必然中途作废并退避到 2 s —— 而它作废的正是"新 item
        // 该绑到哪"那份清单，于是收敛被推后十几秒。累计的计数由 `end_editing` 收口时
        // `swap(0)` 一次，视图定时器每拍兜底。
        self.session.note_content_invalidation();
        // 立刻同步派生表：新建的 region 要能马上被渲染/工作区路径看到 ——
        // 此前它只在 `end_editing` 才进 `clip_ids`，那之前的每次读取都查不到身份。
        // 【只同步这一个槽位】见 `sync_session_derived_slot`：一次粘贴 52 次回调，
        // 全量重建是 52 次"清空整表 + 逐条深拷贝"，而每一次其实只多了一条。
        self.sync_session_derived_slot(index);
        Ok(index)
    }

    /// 宿主移动、裁切或拉伸已有 item 时，替换几何属性并保留所属源与修改。
    fn update_playback_region(
        &mut self,
        state: &mut Self::PlaybackRegion,
        properties: PlaybackRegionProperties,
    ) -> Result<(), AraError> {
        // 【为什么只在几何真变时才失效】宿主在一次编辑会话里会对同一条 region 反复回调
        // （拖动、吸附、逐帧对齐），其中大量回调的几何与上一次完全相同。无条件
        // `clear_renderers()` 会把 `ready` 反复按回 `false`，而 `ready` 又参与
        // `ensure_loaded` 的"宿主是否冲突"判据 ⇒ 用户每做一次编辑都撞一串
        // "Conflict: host changed"（见会话侧同一处注释）。这里逐项比较，值没动就不失效。
        // 【为什么用容差比较而不是 `!=`】宿主折算工程速率后会把**同一份几何**重复交付，
        // 而两个数值可能只差最后几位（float/double 中间量、宿主自己的一次往返）。
        // `!=` 会把这种"数值等价、位不同"的回调判成变化 ⇒ 每次回调都 `clear_renderers()`
        // ⇒ `revision` / `render_epoch` 反复推进 ⇒ 用户每次拖动都撞一串
        // "Conflict: host changed"。判据换成 `host_value_compatible`（与分割检测同一套，
        // 已实测对 ARA 的 double 时间类型足够），只挡"宿主重复交付同一份几何"，
        // 不挡真实编辑 —— 真实编辑的位移远大于 1e-6 的相对容差。
        let _callback = crate::host::AraCallbackGuard::enter("update_playback_region");
        let flags = properties.transformation_flags();
        log_unknown_transformation_flags(flags);
        self.mark_model_dirty();
        let close = crate::host::geometry::host_value_compatible;
        let changed = self
            .document
            .playback_regions
            .get(*state)
            .is_some_and(|region| {
                !close(
                    region.start_in_modification_time,
                    properties.start_in_modification_time(),
                ) || !close(
                    region.duration_in_modification_time,
                    properties.duration_in_modification_time(),
                ) || !close(
                    region.start_in_playback_time,
                    properties.start_in_playback_time(),
                ) || !close(
                    region.duration_in_playback_time,
                    properties.duration_in_playback_time(),
                ) || region.is_timestretch_enabled != ((flags & 1) != 0)
                    || region.has_content_based_fade_at_head != ((flags & 8) != 0)
                    || region.has_content_based_fade_at_tail != ((flags & 4) != 0)
            });
        if changed {
            // 与 create / destroy 同一条规则：只登记，失效由收口点做一次。
            self.session.note_content_invalidation();
        }
        if let Some(sequence) = properties.region_sequence() {
            let sequence_key = sequence.as_raw() as usize;
            if let Some(index) = self.sequence_index_by_model_ref.get(&sequence_key).copied() {
                if let Some(key) = self.region_keys.get(*state) {
                    let mut members = self.session.sequence_regions.lock_or_recover();
                    for regions in members.values_mut() {
                        regions.remove(key);
                    }
                    members.entry(sequence_key as u64).or_default().insert(*key);
                }
                if let Some(region) = self.document.playback_regions.get_mut(*state) {
                    region.region_sequence_index = Some(index);
                }
            }
        }
        // 【先把槽位拷出来】`state` 是 `&mut usize`（不实现 `Copy`），下面既要把它
        // 交给去重键、又要写进格式化串、还要用它做增量同步；逐处解引用会让第一次
        // 使用就把它移走。
        let slot = *state;
        let region = self
            .document
            .playback_regions
            .get_mut(slot)
            .ok_or(AraError::InvalidArgument("unknown playback region"))?;
        region.name = properties.name().map(str::to_owned);
        region.start_in_modification_time = properties.start_in_modification_time();
        region.duration_in_modification_time = properties.duration_in_modification_time();
        region.start_in_playback_time = properties.start_in_playback_time();
        region.duration_in_playback_time = properties.duration_in_playback_time();
        region.is_timestretch_enabled = (flags & 1) != 0;
        region.has_content_based_fade_at_head = (flags & 8) != 0;
        region.has_content_based_fade_at_tail = (flags & 4) != 0;
        // 句柄跟随宿主的最新交付：序列重建后 region 会被重新挂到新序列上。
        region.sequence_model_ref = properties
            .region_sequence()
            .map(|reference| reference.as_raw() as u64);
        // 【只在播放位置真的变了时打一行】拖一个 item 会连续发很多次 update，而其中
        // 大部分只是把同一组数字再交一遍。
        hifishifter_kernel::log_limiter::emit_on_change(
            log::Level::Debug,
            "ara.playback-region.updated",
            (slot, region.start_in_playback_time.to_bits()),
            || {
                format!(
                    "[ara] playback_region updated #{slot}: startPlay={:.6}",
                    region.start_in_playback_time
                )
            },
        );
        // 立刻同步派生表：收口前的渲染/投影必须读到新几何，否则宿主"移动了 item"
        // 在插件里看起来什么都没发生。只刷新这一个槽位（见 `sync_session_derived_slot`）。
        self.sync_session_derived_slot(slot);
        Ok(())
    }

    /// 标记已销毁区间，编辑结束时只映射存活的区域。
    fn destroy_playback_region(&mut self, state: Self::PlaybackRegion) {
        let _callback = crate::host::AraCallbackGuard::enter("destroy_playback_region");
        self.mark_model_dirty();
        // 与 create / update 同一条规则：只登记，失效由收口点做一次（见
        // `DocumentSession::note_content_invalidation`）。
        self.session.note_content_invalidation();
        if let Some(key) = self.region_keys.get(state) {
            let key = *key;
            region_owners()
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(key);
            for regions in self.session.sequence_regions.lock_or_recover().values_mut() {
                regions.remove(&key);
            }
            // 【为什么在这里清文档侧映射】下面这些表都按 `region_key` 索引，而 region
            // 销毁是"这个 key 再也不会被用到"的唯一时刻（槽位还会被 `destroyed_regions`
            // 复用，见 `allocate_region_slot`）。此前它们只在**文档销毁**时清 —— 长会话里
            // 每次分割/移动/粘贴都会留下永不释放的条目，是真正的无界增长。
            Arc::make_mut(
                &mut *self
                    .session
                    .region_items
                    .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
            )
            .remove(&key);
            self.session.authorized_takes.lock_or_recover().remove(&key);
            self.session
                .authorized_sources
                .lock_or_recover()
                .remove(&key);
            self.session.clip_ids.lock_or_recover().remove(&key);
            // 【为什么媒体派生边也要在这里清】`split_media_from` 按 clip id 索引，
            // 此前只在**文档销毁**时清 —— 与上面几张表同一类无界增长。而且它的键是
            // region key 派生的 clip id，而 `allocate_region` 会**复用**已销毁槽位的
            // key：一条永不回收的 `ara-region-{key}` 边会在 key 被新 region 拿到之后
            // 指向一个语义完全不同的"父段"，把别的素材的媒体身份借过来。
            //
            // 两个方向都要清：本 region 作为**子**的条目（键），以及它作为**父**的条目
            // （值）—— 后者留着会让后来的片段从一条已不存在的边继承。
            let clip_id = format!("ara-region-{key}");
            let mut lineage = self.session.split_media_from.lock_or_recover();
            lineage.remove(&clip_id);
            lineage.retain(|_, parent| *parent != clip_id);
        }
        self.destroyed_regions.insert(state);
        self.pending_head_tail = true;
        log::debug!("[ara] playback_region destroyed #{}", state);
        // 立刻同步派生表：上面的逐键清理只动了这一个 key，而 `regions` 表里它还留着。
        // 只移除这一个槽位（见 `sync_session_derived_slot`）。
        self.sync_session_derived_slot(state);
    }
}

impl Drop for ModelHandle {
    fn drop(&mut self) {
        self.session.close();
        for job in self.source_reads.values() {
            job.wait();
        }
        for (_, job) in &self.retired_source_reads {
            job.wait();
        }
        // 初始化失败也可能直接释放模型而没有 destroy_document 回调。
        region_owners()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove_document(self.document_id);
    }
}

/// 【为什么单独测它】分量越界或非有限时宁可返回 `None`（轨道留默认色），
/// 也不要写一个下游解析不了的字符串。
#[test]
fn host_colors_clamp_into_a_parseable_hex_string() {
    let color = ara2_bridge::core::Color::new(0.2, 0.4, 0.6).unwrap();
    assert_eq!(host_color_hex(Some(&color)).as_deref(), Some("#336699"));
    assert_eq!(host_color_hex(None), None);
}

#[cfg(test)]
mod tests {
    /// 真实模型稳定收口必须重新投影编辑，不能只有数学helper通过而GUI/authority仍在旧位置。
    #[test]
    fn source_parameters_move_and_stretch_in_real_document_transactions() {
        use ara2_bridge::plugin::ExtensionRoles;
        let mut model = ModelHandle::new();
        model.document = identity_document(&["A"]);
        let identity = Box::new(0_u8);
        let key = (&*identity as *const u8) as u64;
        model.region_keys.push(key);
        region_owners()
            .lock_or_recover()
            .register(key, model.document_id, 0)
            .unwrap();
        model.remap_and_log();
        let document = model.session();
        let owner = Arc::new(crate::render::extension::ExtensionOwner::default());
        let raw = owner
            .bind_to_document(
                document.clone(),
                ApiGeneration::V2Final,
                ExtensionRoles::all(),
                ExtensionRoles::PLAYBACK_RENDERER,
                None,
            )
            .unwrap();
        unsafe {
            let ext = &*raw;
            ((*ext.playbackRendererInterface).addPlaybackRegion.unwrap())(
                ext.playbackRendererRef,
                key as *mut _,
            );
        }
        let host = document.workspace_timeline().unwrap();
        let root = host.tracks[0].id.clone();
        document.publish_baseline(
            &root,
            hifishifter_kernel::editor::param_authority::RootBaseline {
                frame_period_ms: 100.,
                pitch_orig: vec![57.; 6],
                ready: true,
                ..Default::default()
            },
        );
        {
            let mut edits = document
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits);
            edits.authority.frame_period_ms = 100.;
            // clip 是 [0, 0.5)，也就是 5 格 × 100 ms。这里**只能画 5 帧**：
            // 第 6 帧（0.5 s）是窗口终点那一格，属于下一段素材。写进去会让它跟着
            // 这条 clip 一起被搬走 —— 用户看到"移动之后，后面那条线的第一帧没了"。
            edits
                .authority
                .write_range(
                    &root,
                    "pitch",
                    0,
                    &[60., 61., 62., 63., 64.],
                    &[true; 5],
                    0.0,
                )
                .unwrap();
            edits.revision = edits.revision.saturating_add(1);
        }
        assert!(!document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .authority
            .is_pristine());
        // 生产路径在绑定/收口时已经用初始几何建立日志；这里是直接写权威的测试夹具，
        // 必须先完成一次 observe，后面的 Move/Stretch 才有“旧窗口”可比较。
        document.reconcile_parameter_geometry().unwrap();
        model.document.playback_regions[0].start_in_playback_time = 1.;
        model.document.playback_regions[0].duration_in_playback_time = 1.;
        model.document.playback_regions[0].is_timestretch_enabled = true;
        model.remap_and_log();
        let pitch = document.workspace_view().unwrap().params[&root]
            .pitch_edit
            .clone();
        document.close();
        assert!(pitch.len() >= 20, "authority仍停在旧项目数组: {pitch:?}");
        // [1.0, 2.0) 十帧：5 个样本被拉成 200 ms 一格，逐帧插值后是一条 60→64 的
        // 斜坡；最后一格外保持末值 64 —— 这一格正是"边缘帧"曾经丢失的地方。
        assert_eq!(
            &pitch[10..20],
            &[60., 60.5, 61., 61.5, 62., 62.5, 63., 63.5, 64., 64.]
        );
        // 0 是"这一帧没有用户目标"的唯一哨兵（见 param_authority::RootBaseline::display）：
        // 原始曲线留在 pitch_orig，显示层不再复制基线进 pitch_edit。旧位置既没有编辑
        // run，就必须是 0；用户画的那条（60）已经跟着 clip 搬到 [10..20]。
        assert_eq!(pitch[0], 0., "旧位置不能继续遗留编辑");
        // 窗口终点那一格（0.5 s）不属于这条 clip：既不能被搬走，也不能凭空生成编辑。
        assert_eq!(pitch[5], 0., "窗口之外的第一格必须留在原位");
    }
    use super::*;
    use ara2_bridge::core::{RegionSequenceKind, Registry};

    fn identity_document(order: &[&str]) -> AraDocument {
        let mut doc = crate::ara::ara_document_from_json(include_str!(
            "../../tests/fixtures/ara-model.reaper.json"
        ))
        .unwrap();
        doc.musical_contexts[0].region_sequences.clear();
        doc.playback_regions.clear();
        doc.audio_modifications.clear();
        for (index, name) in order.iter().enumerate() {
            doc.musical_contexts[0]
                .region_sequences
                .push(AraRegionSequence {
                    name: Some(name.to_string()),
                    order_index: index as i32,
                    color: None,
                    playback_region_count: 1,
                });
            let modification = format!("host-mod-{name}");
            let source = doc.audio_sources[0].persistent_id.clone();
            doc.audio_modifications.push(AraAudioModification {
                persistent_id: modification.clone(),
                audio_source_persistent_id: source.clone(),
            });
            doc.playback_regions.push(AraPlaybackRegion {
                audio_source_persistent_id: source,
                audio_modification_persistent_id: modification,
                region_sequence_index: Some(index),
                duration_in_modification_time: 0.5,
                duration_in_playback_time: 0.5,
                ..Default::default()
            });
        }
        doc
    }

    /// **新建 region 必须推进渲染版本。**
    ///
    /// 【为什么这条是 P0 回归】分割在 ARA 侧是 `destroy(父) + create(左) + create(右)`。
    /// `destroy_playback_region` 会失效，但那次失效发生在**两条新 region 还不存在**的
    /// 时刻；若 `create` 不失效，`PreparedVersion` 的五个分量（model / edit / epoch /
    /// scope / keys）就可能全等 ⇒ `prepare_job` 早退 ⇒ **声音与界面永远停在旧版本**。
    /// 用户在 Cubase 上看到的就是"分割后毫无反应"。
    ///
    /// 断言两个原子值：`revision`（模型代次，也是 `refresh_host_geometry` 的早退判据，
    /// 关系到新 region 能否拿到宿主 item GUID）与 `render_epoch`（快照代次）。
    #[test]
    fn creating_a_playback_region_advances_the_render_version() {
        let mut model = ModelHandle::new();
        model.document = identity_document(&["A"]);
        let before_revision = model.session.revision.load(Ordering::Acquire);
        let before_epoch = model.session.render_epoch.load(Ordering::Acquire);

        let mut sequence_identity = 0_u8;
        // SAFETY: 只作为不透明 model-ref 地址；下面 `create_playback_region` 只把它当
        // 键比较与登记（`as_raw() as usize`），从不解引用。地址在调用期间保持有效。
        let sequence_ref = unsafe {
            ara2_bridge::core::ModelRef::from_raw(
                (&raw mut sequence_identity).cast::<std::ffi::c_void>(),
            )
        }
        .unwrap();
        let properties =
            PlaybackRegionProperties::for_ara2(0, 0.0, 0.5, 0.0, 0.5, sequence_ref, None, None)
                .unwrap();
        let context = CreateContext::for_test(ApiGeneration::V2Final, 0xABCD);
        let modification = 0_usize;
        let sequence = 0_usize;
        PlaybackRegions::create_playback_region(
            &mut model,
            &context,
            &modification,
            &sequence,
            properties,
        )
        .expect("合法属性必须建出 region");

        // 【契约：回调只登记，收口点失效一次】见 `DocumentSession::note_content_invalidation`。
        // 这一段跑在宿主主线程上，逐个回调做全局失效会让任何在途的宿主枚举必然中途
        // 作废并退避 —— 一次粘贴 52 个 item 就是 52 次，用户看到的是"宿主卡住好久"。
        assert_eq!(
            model.session.revision.load(Ordering::Acquire),
            before_revision,
            "创建回调不得当场推进代次"
        );
        assert!(
            model.session.flush_content_invalidation(),
            "收口点必须真的失效一次（否则宿主几何清单不会刷新、新 region 拿不到 item GUID）"
        );
        assert!(
            model.session.revision.load(Ordering::Acquire) > before_revision,
            "新建 region 必须推进模型代次"
        );
        assert!(
            model.session.render_epoch.load(Ordering::Acquire) > before_epoch,
            "新建 region 必须推进快照代次，否则 prepare_job 早退、声音停在旧版本"
        );
    }

    /// **单槽位同步必须与全量重建逐项等价。**
    ///
    /// 【为什么要有这条对拍】三个 ARA region 回调（`create` / `update` / `destroy`）
    /// 从全量重建改成了 [`ModelHandle::sync_session_derived_slot`]：一次粘贴 52 个 item
    /// 就是 52 次回调，全量重建在 104 条 region 上是 52 次"清空整表 + 逐条深拷贝"，
    /// 全部跑在宿主泵消息的那条线程上。增量是对的，但"对"必须被证明 —— 两条路径写
    /// 同一张表，任何一处分歧（漏删已销毁槽位、把已发布的 `ara-item-{guid}` 形态回退
    /// 成 `ara-region-`）都会让界面凭过期 id 新建一条轨（"分割后多出一条轨"）。
    #[test]
    fn a_slot_sync_matches_a_full_rebuild() {
        /// 派生表的**规范形**：按 key 排序后的 `(key, 读数)`。
        ///
        /// 【为什么用 `Debug` 而不是逐字段比较】`AraPlaybackRegion` 全是标量与
        /// `String` 字段（`Debug` 由派生得到），整份 `Debug` 比较与逐字段比较等价，
        /// 而它不会在将来新增字段时悄悄漏比。
        fn canonical(model: &ModelHandle) -> (Vec<(u64, String)>, Vec<(u64, String)>) {
            let mut regions: Vec<(u64, String)> = model
                .session
                .regions
                .lock_or_recover()
                .iter()
                .map(|(key, region)| (*key, format!("{region:?}")))
                .collect();
            regions.sort();
            let mut clip_ids: Vec<(u64, String)> = model
                .session
                .clip_ids
                .lock_or_recover()
                .iter()
                .map(|(key, id)| (*key, id.clone()))
                .collect();
            clip_ids.sort();
            (regions, clip_ids)
        }
        type Tables = (
            HashMap<u64, crate::ara::AraPlaybackRegion>,
            HashMap<u64, String>,
        );
        fn tables(model: &ModelHandle) -> Tables {
            (
                model.session.regions.lock_or_recover().clone(),
                model.session.clip_ids.lock_or_recover().clone(),
            )
        }
        fn restore(model: &ModelHandle, saved: &Tables) {
            *model.session.regions.lock_or_recover() = saved.0.clone();
            *model.session.clip_ids.lock_or_recover() = saved.1.clone();
        }

        let mut model = ModelHandle::new();
        model.document = identity_document(&["A", "B", "C", "D"]);
        model.region_keys.extend([11, 22, 33, 44]);
        // 槽位 1 已销毁（它的 key 不该出现在任何一张表里）；槽位 0 的身份已被
        // `remap_and_log` 升级成 item GUID 形态 —— 增量路径必须保住那个形态。
        model.destroyed_regions.insert(1);
        model
            .session
            .clip_ids
            .lock_or_recover()
            .insert(11, "ara-item-{11}".to_string());

        model.sync_session_derived_tables();
        let published = canonical(&model);
        assert!(
            published
                .1
                .iter()
                .any(|(key, id)| *key == 11 && id == "ara-item-{11}"),
            "夹具前提：已发布的 id 形态必须留在表里",
        );
        assert!(
            !published.0.iter().any(|(key, _)| *key == 22),
            "夹具前提：已销毁槽位的 key 不该在派生表里",
        );
        let before = tables(&model);

        // ① 存活槽位（key 33）的几何变了：只同步这一个槽位 == 全量重建。
        model.document.playback_regions[2].start_in_playback_time = 4.25;
        model.sync_session_derived_tables();
        let expected_move = canonical(&model);
        assert_ne!(
            expected_move.0, published.0,
            "夹具前提：几何变化必须真的改变派生表",
        );
        restore(&model, &before);
        model.sync_session_derived_slot(2);
        assert_eq!(
            canonical(&model),
            expected_move,
            "存活槽位的增量同步必须与全量重建得到同一张表"
        );
        let after_move = tables(&model);

        // ② 槽位 3（key 44）被销毁：增量必须把它从两张表里都删掉。
        model.destroyed_regions.insert(3);
        model.sync_session_derived_tables();
        let expected_destroy = canonical(&model);
        assert!(
            !expected_destroy.0.iter().any(|(key, _)| *key == 44),
            "夹具前提：销毁必须从 `regions` 里移除该槽位",
        );
        restore(&model, &after_move);
        model.sync_session_derived_slot(3);
        assert_eq!(
            canonical(&model),
            expected_destroy,
            "销毁槽位的增量同步必须与全量重建得到同一张表"
        );

        // ③ 两条增量路径都不得把已发布的 item GUID 形态回退成 `ara-region-`。
        assert_eq!(
            model
                .session
                .clip_ids
                .lock_or_recover()
                .get(&11)
                .map(String::as_str),
            Some("ara-item-{11}"),
            "增量同步只补缺席的 key，绝不覆盖已发布的 id 形态"
        );
    }

    /// 建一个只有一条 region 的模型，走**真实的**创建回调（不是直接改 `document`）。
    ///
    /// 【为什么不直接改 `document`】直接改会绕开 `allocate_region` 的身份登记、
    /// `clear_renderers()` 的版本推进与 `sync_session_derived_tables` 的派生表同步 ——
    /// 而那三件事正是本轮要钉住的。既有 `a_host_split_*` 测试正是因为这个绕行，
    /// 才没能发现"重算被跑 4 遍"。
    fn model_with_one_region() -> (ModelHandle, u64) {
        let mut model = ModelHandle::new();
        model.document = identity_document(&["A"]);
        // 宿主是"先建源与轨、再建 region"，夹具里预置的那条 region 不属于本场景。
        model.document.playback_regions.clear();
        let mut sequence_identity = 0_u8;
        // SAFETY: 只作不透明 model-ref 地址；`create_playback_region` 只把它当键比较与
        // 登记（`as_raw() as usize`），从不解引用。地址在调用期间保持有效。
        let sequence_ref = unsafe {
            ara2_bridge::core::ModelRef::from_raw(
                (&raw mut sequence_identity).cast::<std::ffi::c_void>(),
            )
        }
        .unwrap();
        let properties =
            PlaybackRegionProperties::for_ara2(0, 0.0, 0.5, 0.0, 0.5, sequence_ref, None, None)
                .unwrap();
        let context = CreateContext::for_test(ApiGeneration::V2Final, 0xA1B2C3D4);
        let modification = 0_usize;
        let sequence = 0_usize;
        let slot = PlaybackRegions::create_playback_region(
            &mut model,
            &context,
            &modification,
            &sequence,
            properties,
        )
        .expect("合法属性必须建出 region");
        let key = model.region_keys[slot];
        (model, key)
    }

    /// **被推迟的编辑收口之后，时间线必须仍然被发布。**
    ///
    /// 【为什么这是问题二 2c 的回归】`endEditing` 在 content reader 存活时被推迟
    /// （见 bridge 的 `pending_end_editing`），而它是**唯一**调用 `remap_and_log()`
    /// 的地方。宿主不会为重发的同一个编辑会话再发送一次 `endEditing`，所以推迟
    /// 之后必须由 `destroy_content_reader` / `enable_audio_source_samples_access` /
    /// `notify_model_updates` 三个补跑点重新收口。任何一条没接上 ⇒ `remap_and_log`
    /// 永不执行 ⇒ `document.timeline` 停在 `None` ⇒ `claimed_items` 保持 0 ⇒
    /// 界面停在"等待宿主音频"。
    ///
    /// 【为什么在模型层测】补跑点在 bridge 层，但它保护的不变量是模型层的：
    /// "收口一次 ⇒ 时间线被发布一次"。这里钉住那个不变量，bridge 侧的补跑调用
    /// 线由 `ara_entry` / controller 的日志与 T4 的重开测试覆盖。
    #[test]
    fn a_deferred_edit_close_still_publishes_the_timeline() {
        let (mut model, _key) = model_with_one_region();
        // 编辑会话开始：宿主在这一刻交付 region，但 reader 还活着。
        model.editing = true;
        model.session.editing_session.store(true, Ordering::Release);
        // 模型侧等到收口才更新时间线。
        assert!(
            model.timeline.is_none(),
            "收口前不得发布时间线（读者可能还在读旧图）"
        );

        // 收口（无论它由哪个补跑点触发，最终都走到这里）。
        // 直接用 `remap_and_log`（`end_editing` 的全部实质）加编辑标志复位，
        // 因为 `HostContentScope::unavailable()` 在测试里不可构造。
        model.editing = false;
        model
            .session
            .editing_session
            .store(false, Ordering::Release);
        model.remap_and_log();
        assert!(
            model.timeline.is_some(),
            "收口必须发布时间线，否则界面永远停在等待宿主音频"
        );
        assert!(
            !model.session.editing_session.load(Ordering::Acquire),
            "收口必须解除编辑会话，否则后续通知会被 is_editing 拒绝"
        );
    }

    /// 同一份模型重复交付时**不重算**。
    ///
    /// 【为什么必须钉住】实测 Cubase 15 的一次分割里同一份模型被算了 4 遍（日志
    /// 22:20:54：同一条 `playback_region #0` 的映射读数连着出现 4 次）。每次重算都会
    /// 重跑参数投影与宿主清单刷新、并可能失效渲染输入 —— 那是自动应用
    /// "冻结 → 发布"窗口被自己打断、报 `Conflict: host model changed during automatic
    /// apply` 的直接来源。
    #[test]
    fn end_editing_skips_the_remap_when_the_model_did_not_change() {
        let (mut model, _key) = model_with_one_region();
        // 还没发布过时间线 ⇒ 必须算。
        assert!(!model.remap_is_redundant());

        model.remap_and_log();
        assert!(model.timeline.is_some(), "首次重算必须发布时间线");
        assert!(
            model.remap_is_redundant(),
            "同一份模型再交付一次时，这次重算必须是冗余的"
        );

        // 真实编辑（几何变了）⇒ 必须重算。
        let mut state = 0_usize;
        let mut sequence_identity = 0_u8;
        // SAFETY: 同上，只作不透明 model-ref 地址。
        let sequence_ref = unsafe {
            ara2_bridge::core::ModelRef::from_raw(
                (&raw mut sequence_identity).cast::<std::ffi::c_void>(),
            )
        }
        .unwrap();
        let moved =
            PlaybackRegionProperties::for_ara2(0, 0.0, 0.5, 0.25, 0.5, sequence_ref, None, None)
                .unwrap();
        PlaybackRegions::update_playback_region(&mut model, &mut state, moved)
            .expect("移动一条已知 region 必须成功");
        assert!(
            !model.remap_is_redundant(),
            "几何真的变了就必须重算，去重不得吞掉真实变化"
        );

        model.remap_and_log();
        assert!(model.remap_is_redundant());
    }

    /// 卡住的 rebind 请求必须跳过**投影**，但几何与 PCM 照常发布。
    ///
    /// 【为什么这条必须留下】"投影被跳过"与"整份收口失败"在用户侧是两种完全不同的
    /// 故障：前者"界面有反应、曲线不动"，后者"什么都不同步"。日志里那句
    /// `ara.rebind.stuck` 是唯一的区分点，而它只在`needs_rebind` 挡住投影时发出。
    ///
    /// 【为什么不断言日志内容】本测试床不捕获日志；断言靠的是可观察状态（时间线发布
    /// 了、新几何生效了、`params` 没被写入）。日志的存在由那个**限流键**本身保证。
    #[test]
    fn a_stuck_rebind_request_skips_projection_and_says_so() {
        let (mut model, _key) = model_with_one_region();
        // 先正常收口一次，让时间线与 `remap_stamp` 就位。
        model.remap_and_log();
        assert!(model.timeline.is_some(), "夹具必须先能正常收口");
        // 用户给这条根轨画了一条曲线（权威：工程时间的 run）。
        model
            .session
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .authority
            .write_range(
                "ara-track-0",
                "pitch",
                0,
                &[60., 62., 64., 66.],
                &[true; 4],
                0.0,
            )
            .expect("seed the authority");
        // 模拟一次"恢复身份对不上"：`reconcile` 失败 ⇒ 标记留在 true。
        model
            .session
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .needs_rebind = true;

        // 宿主做了一次真实编辑（几何变了）⇒ 收口必须跑，指纹必须推进。
        let mut state = 0_usize;
        let mut sequence_identity = 0_u8;
        // SAFETY: 只作不透明 model-ref 地址（同 `model_with_one_region`）。
        let sequence_ref = unsafe {
            ara2_bridge::core::ModelRef::from_raw(
                (&raw mut sequence_identity).cast::<std::ffi::c_void>(),
            )
        }
        .unwrap();
        let moved =
            PlaybackRegionProperties::for_ara2(0, 0.0, 0.5, 0.1, 0.5, sequence_ref, None, None)
                .unwrap();
        PlaybackRegions::update_playback_region(&mut model, &mut state, moved)
            .expect("移动 region");
        model.remap_and_log();

        // 1) 时间线照常发布：几何与 PCM 不受参数投影影响。
        assert!(
            model.timeline.is_some(),
            "卡住时也必须继续发布时间线，否则用户连几何都看不到"
        );
        // 2) 新几何确实生效了 —— 证明"不是整份收口失败"。
        let start = model
            .session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .as_ref()
            .and_then(|timeline| timeline.clips.first().map(|clip| clip.start_sec))
            .expect("发布时间线必须带 clip");
        assert!(
            (start - 0.1).abs() < 1e-6,
            "宿主的新几何必须已经发布（否则本用例测的就不是\"投影被跳过\"）：{start}"
        );
        // 3) 投影没跑：权威仍在，但 `params` 里没有被投影出来的新曲线。
        let edits = model
            .session
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits);
        assert!(
            !edits.authority.is_pristine(),
            "权威本身必须保留（跳过投影不等于丢掉曲线）"
        );
        assert!(
            edits.params.is_empty(),
            "投影被跳过 ⇒ params 不得被写入：这正是用户看到的\"参数线不动\""
        );
    }

    /// **一次批量收口只发布两次，而不是 N 次（WP-35）。**
    ///
    /// 【为什么要钉住它】REAPER 的批量粘贴 / 删除对每个 Item 发一次
    /// `beginEditing` … `endEditing`。每次收口都是一次不可抢占的全量重映射
    /// （实测 17 ms），52 条就是 0.9 s 的宿主主线程占用 —— 这正是"粘贴后宿主
    /// 卡住"的直接成分。合并窗口把"第一笔立即 + 其余 33 ms 内尾随一次"变成
    /// 可断言的规则。
    #[test]
    fn a_burst_of_end_editing_collapses_into_one_trailing_publish() {
        let mut model = ModelHandle::new();
        let t0 = std::time::Instant::now();
        // 第一笔：窗口是空的 ⇒ 不合并（调用方会立即发布）。
        assert!(
            !model.defer_remap_if_recent(t0),
            "第一笔必须立即发布：ready 要靠它置真"
        );
        model.last_remap_at = Some(t0);
        // 紧随其后的 52 笔全部合并。
        for step in 1..=52u32 {
            assert!(
                model.defer_remap_if_recent(t0 + std::time::Duration::from_micros(u64::from(step))),
                "同一窗口内的第 {step} 笔必须被合并"
            );
        }
        assert!(model.deferred_remap, "合并之后必须留下尾随待办");
        assert!(
            model.remap_deadline.is_some(),
            "尾随必须有明确的截止时刻，否则永远不会补发"
        );
        // 超过上限之后不再合并：必须真的发布（否则连续编辑会把发布无限推迟）。
        assert!(
            !model.defer_remap_if_recent(
                t0 + MODEL_REMAP_MAX_DEFER + std::time::Duration::from_millis(1)
            ),
            "合并必须有上限"
        );
    }

    /// **幂等闸门跳过的是"重算"，不是"准备"（A5）。**
    ///
    /// 【为什么必须单独钉住】Cubase 一次分割把同一份模型连送 4 遍，
    /// `remap_is_redundant` 跳过后 3 遍的**重算**是对的（不要重复投影、不要
    /// 重复失效渲染输入）。但跳过的如果顺带把 `prepare_renderers()` 也跳掉，
    /// 就断了 `ready` 的唯一置真路径 —— `ready` 假会让 `ensure_loaded` 返回
    /// `Conflict: host changed`，用户看到的就是"宿主编了但插件不同步"。
    ///
    /// 这条用例把"幂等只作用于重算"变成可观察的事实：4 次收口，重算写的
    /// `remap_stamp` 只有 1 次变化，而 `ready` 始终被刷新。
    ///
    /// 【为什么不能像 `host_audio_state_tests` 那样持事务】`prepare_renderers`
    /// **自己取文档事务**（`render/document.rs:1283`）。持着它调 `remap_and_log`
    /// 就是当场自锁。那条测试持锁调的是 `invalidate_render_input` —— 它刻意
    /// 不取事务，所以不受影响。这里改为**不持锁**跑完断言，只在可能残留后台
    /// 任务时单独等一下。
    #[test]
    fn the_idempotence_gate_skips_the_remap_but_still_prepares_renderers() {
        let (mut model, _key) = model_with_one_region();
        // 带一个播放实例，`prepare_renderers` 才有对象可通知。
        let owner = Arc::new(crate::render::extension::ExtensionOwner::default());
        let _bound = owner
            .bind_to_document(
                model.session.clone(),
                ApiGeneration::V2Final,
                ara2_bridge::plugin::ExtensionRoles::all(),
                ara2_bridge::plugin::ExtensionRoles::all(),
                None,
            )
            .expect("夹具实例必须能绑定文档");

        model.remap_and_log();
        assert!(model.timeline.is_some());
        let published = model.session.revision.load(Ordering::Acquire);
        let prepares = owner.prepare_request_count();
        assert!(
            model.session.model_settled.load(Ordering::Acquire),
            "收口必须把 ready 置真：它是 ensure_loaded 判断\"宿主是否交付了输入\"的依据"
        );

        // 同一份模型再交付三次：模型没变 ⇒ 每次都该被判为冗余。
        for _ in 0..3 {
            assert!(model.remap_is_redundant(), "同一份模型必须判为冗余");
            model.remap_and_log();
        }

        assert_eq!(
            owner.prepare_request_count(),
            prepares + 3,
            "三次冗余收口也必须各自准备一次渲染输入（否则 ready 的置真路径被跳过）"
        );
        assert!(
            model.session.model_settled.load(Ordering::Acquire),
            "冗余收口之后 ready 必须仍为真"
        );
        assert_eq!(
            model.session.revision.load(Ordering::Acquire),
            published,
            "同一份模型不得反复推进 revision，否则每次都会触发一次全量重载"
        );
        // 后台可能已排了准备任务；等它自行退出，避免与用例结尾的析构抢生命周期。
        owner.await_preparation_idle(std::time::Duration::from_secs(3));
    }

    /// **指纹不得因"region 没有分配到的身份 key"而退化。**
    ///
    /// 【为什么必须钉住】`remap_fingerprint` 曾以 region key 起头并用 `?` 过滤 ——
    /// 而直接构造 `playback_regions`（恢复路径、夹具）不经过 `allocate_region`，
    /// `region_keys` 是空的。那些行会被整个丢掉，指纹退化成"空 == 空"，于是**真实变化
    /// 被当成没变**、重算被跳过（`persisted_b_edits_follow_host_identity_…` 因此失败）。
    /// 一个"会漏掉输入"的幂等判据比不去重更危险。
    #[test]
    fn the_remap_fingerprint_covers_regions_without_an_allocated_key() {
        let mut model = ModelHandle::new();
        model.document = identity_document(&["A", "B"]);
        assert!(
            model.region_keys.is_empty(),
            "本夹具直接构造 document，不经过 allocate_region"
        );
        assert_eq!(
            model.remap_fingerprint().len(),
            2,
            "没有身份 key 的 region 也必须留下自己的一行"
        );
        model.remap_and_log();
        assert!(model.remap_is_redundant());
        // 丢掉一条 region：指纹必须变，重算不得被跳过。
        model.destroyed_regions.insert(0);
        assert!(!model.remap_is_redundant(), "真实变化不得被去重吞掉");
    }

    /// **宿主分割的端到端形状：`destroy(父) + create(左) + create(右)`。**
    ///
    /// 【为什么这是本轮最关键的测试缺口】此前的分割测试（`a_host_split_registers_…`）
    /// **手工构造 `lineage_frame` + 直接改 `document.playback_regions` + 直调
    /// `register_host_split_lineage()`**，绕过了三个回调本身 —— 也就绕过了每次
    /// `clear_renderers()` 的版本推进、`allocate_region` 的身份登记与
    /// `sync_session_derived_tables` 的派生表同步。用户报的"分割后报错 / 片段消失"
    /// 恰恰发生在这些被绕过的部分里。
    ///
    /// 本用例驱动**真实的回调序列**，并断言：
    ///   1. 两个半段都出现在映射出的时间线里（"片段消失"）；
    ///   2. 父段身份已从派生表消失；
    ///   3. 每个 mutation 都失效了渲染版本（否则声音停在旧版本）；
    ///   4. 收口后的第二次交付同一模型被识别为冗余（"重算被跑 4 遍"）。
    #[test]
    fn a_host_split_keeps_both_halves_and_remaps_once() {
        let (mut model, parent_key) = model_with_one_region();
        model.remap_and_log();
        assert!(model.timeline().is_some(), "首次重算必须发布时间线");
        assert!(
            model
                .session
                .regions
                .lock_or_recover()
                .contains_key(&parent_key),
            "父段此刻应当是活的"
        );
        let after_setup = model.session.revision.load(Ordering::Acquire);
        let epoch_after_setup = model.session.render_epoch.load(Ordering::Acquire);

        let mut sequence_identity = 0_u8;
        // SAFETY: 只作不透明 model-ref 地址（同 `model_with_one_region`）。
        let sequence_ref = unsafe {
            ara2_bridge::core::ModelRef::from_raw(
                (&raw mut sequence_identity).cast::<std::ffi::c_void>(),
            )
        }
        .unwrap();

        // 1) 宿主销毁父段。
        PlaybackRegions::destroy_playback_region(&mut model, 0_usize);
        // 2) 宿主新建两个相邻半段（源窗 [0,0.25) 与 [0.25,0.5)，播放位置相邻）。
        let modification = 0_usize;
        let sequence = 0_usize;
        for (key, lo, hi) in [(0x1111_u64, 0.0_f64, 0.25_f64), (0x2222, 0.25, 0.5)] {
            let properties = PlaybackRegionProperties::for_ara2(
                0,
                lo,
                hi - lo,
                lo,
                hi - lo,
                sequence_ref,
                None,
                None,
            )
            .unwrap();
            let context = CreateContext::for_test(ApiGeneration::V2Final, key);
            PlaybackRegions::create_playback_region(
                &mut model,
                &context,
                &modification,
                &sequence,
                properties,
            )
            .expect("半段必须建得出来");
        }

        // 【契约：一批 mutation 收敛成一次失效】三个回调都只登记；收口点做一次。
        // 逐条失效会让每一次 `create` 都推进 `revision`，而任何在途的宿主枚举
        // **必然**在中途作废 —— 那正是"分割 / 粘贴之后宿主卡住"的机理。
        assert_eq!(
            model.session.revision.load(Ordering::Acquire),
            after_setup,
            "回调不得当场推进代次"
        );
        assert!(model.session.flush_content_invalidation());
        assert!(
            model.session.revision.load(Ordering::Acquire) > after_setup,
            "destroy + 两次 create 必须失效一次渲染版本（否则宿主几何清单与快照都不刷新）"
        );
        assert!(
            model.session.render_epoch.load(Ordering::Acquire) > epoch_after_setup,
            "同一批 mutation 也必须推进快照代次"
        );
        assert!(
            !model.session.flush_content_invalidation(),
            "同一批 mutation 只该失效一次"
        );

        // 3) 模型真的变了 ⇒ 这一次收口不许被去重跳过。
        assert!(!model.remap_is_redundant());
        model.remap_and_log();
        assert!(model.remap_is_redundant());

        // 4) 两个半段都必须在；父段必须已经不在派生表里。
        let workspace_keys = model.session.regions.lock_or_recover().clone();
        assert!(
            !workspace_keys.contains_key(&parent_key),
            "父段销毁后不应还留在派生表里"
        );
        let timeline = model.timeline().unwrap();
        assert_eq!(
            timeline.clips.len(),
            2,
            "两个半段都必须出现在时间线里（否则用户看到的是\"分割后片段消失\"）: {:?}",
            timeline
                .clips
                .iter()
                .map(|clip| clip.id.as_str())
                .collect::<Vec<_>>()
        );
    }

    /// **宿主重复交付同一份几何**时不得失效渲染版本。
    ///
    /// 【为什么用容差而不是 `!=`】宿主折算工程速率后会把同一份几何重复回调，两个数可能
    /// 只差最后几位。`!=` 会把这种回调判成变化 ⇒ 每次回调都 `clear_renderers()` ⇒
    /// `revision` / `render_epoch` 反复推进 ⇒ 用户每次拖动都撞一串 "Conflict: host changed"。
    #[test]
    fn redelivering_the_same_geometry_does_not_invalidate_the_render_version() {
        let (mut model, _key) = model_with_one_region();
        let mut state = 0_usize;
        let mut sequence_identity = 0_u8;
        // SAFETY: 只作不透明 model-ref 地址（同 `model_with_one_region`）。
        let sequence_ref = unsafe {
            ara2_bridge::core::ModelRef::from_raw(
                (&raw mut sequence_identity).cast::<std::ffi::c_void>(),
            )
        }
        .unwrap();

        let before_revision = model.session.revision.load(Ordering::Acquire);
        let before_epoch = model.session.render_epoch.load(Ordering::Acquire);

        // 完全相同的几何。
        let same =
            PlaybackRegionProperties::for_ara2(0, 0.0, 0.5, 0.0, 0.5, sequence_ref, None, None)
                .unwrap();
        PlaybackRegions::update_playback_region(&mut model, &mut state, same).unwrap();
        assert_eq!(
            model.session.revision.load(Ordering::Acquire),
            before_revision,
            "重复交付同一份几何不得推进模型代次"
        );
        assert_eq!(
            model.session.render_epoch.load(Ordering::Acquire),
            before_epoch,
            "重复交付同一份几何不得推进快照代次"
        );

        // 只差最后几位的几何（宿主折算工程速率的典型表现）。
        let jittered = PlaybackRegionProperties::for_ara2(
            0,
            0.0,
            0.5 + 1e-12,
            0.0,
            0.5 + 1e-12,
            sequence_ref,
            None,
            None,
        )
        .unwrap();
        PlaybackRegions::update_playback_region(&mut model, &mut state, jittered).unwrap();
        assert_eq!(
            model.session.revision.load(Ordering::Acquire),
            before_revision,
            "容差内的抖动不得被当成一次真实编辑"
        );

        // 真实移动：必须失效。
        let moved =
            PlaybackRegionProperties::for_ara2(0, 0.0, 0.5, 0.25, 0.5, sequence_ref, None, None)
                .unwrap();
        PlaybackRegions::update_playback_region(&mut model, &mut state, moved).unwrap();
        // 回调只登记；收口点才真的失效（见 `note_content_invalidation`）。
        assert!(model.session.flush_content_invalidation());
        assert!(
            model.session.revision.load(Ordering::Acquire) > before_revision,
            "真实编辑必须失效渲染版本，否则声音停在旧位置"
        );
    }

    /// 保存后新建图的序号不可决定旧编辑归属；共同source由真正modification身份区分。
    #[test]
    fn persisted_b_edits_follow_host_identity_after_deleting_a_and_reordering_creation() {
        let mut model = ModelHandle::new();
        model.document = identity_document(&["A", "B"]);
        model.remap_and_log();
        let host = model.timeline().unwrap().clone();
        let mut client = host.clone();
        client.tracks[1].volume = 0.25;
        client.params_by_root_track.insert(
            "ara-track-1".into(),
            hifishifter_kernel::state::TrackParamsState {
                frame_period_ms: 5.0,
                pitch_edit_user_modified: true,
                pitch_edit: vec![62.0, 64.0],
                ..Default::default()
            },
        );
        // 这里只保留已编辑B，模拟B renderer的局部视图。
        client.tracks.remove(0);
        let mut view = host.clone();
        view.tracks.remove(0);
        *model
            .session
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits) =
            crate::state_channel::EditState::default()
                .merge(&view, &client, 0)
                .unwrap();
        // 同live图中删A区间，但B的会话slot不压缩。
        model.destroyed_regions.insert(0);
        model.remap_and_log();
        let bytes = model
            .session
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits)
            .encode()
            .unwrap();
        for order in [vec!["B"], vec!["B", "A"]] {
            let mut reopened = ModelHandle::new();
            reopened.document = identity_document(&order);
            reopened
                .session
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                .restore(&bytes)
                .unwrap();
            reopened.remap_and_log();
            let mut timeline = reopened.timeline().unwrap().clone();
            reopened
                .session
                .edits
                .lock_or_recover_ranked(crate::sync::LockRank::Edits)
                .apply(&mut timeline);
            assert_eq!(timeline.tracks[0].name, "B");
            assert_eq!(
                timeline.tracks[0].volume, 0.25,
                "B-first必须保留B音量而不依赖旧序号"
            );
            assert_eq!(
                timeline.params_by_root_track["ara-track-0"].pitch_edit,
                [62.0, 64.0]
            );
            if timeline.tracks.len() > 1 {
                assert_eq!(timeline.tracks[1].volume, 1.0, "不得串到A");
            }
            timeline.clips.retain(|clip| clip.track_id == "ara-track-0");
            let pcm = std::collections::HashMap::from([(
                reopened.document.audio_sources[0].persistent_id.clone(),
                hifishifter_kernel::mixdown::MixdownPcm::whole(
                    44100,
                    1,
                    vec![0.2; 22050],
                    hifishifter_kernel::mixdown::SourceIdentity {
                        version: 0,
                        stamp: 0,
                    },
                ),
            )]);
            let options = hifishifter_kernel::mixdown::MixdownOptions {
                sample_rate: 44100,
                start_sec: 0.0,
                end_sec: Some(0.5),
                stretch: hifishifter_kernel::time_stretch::StretchAlgorithm::LinearResample,
                apply_pitch_edit: false,
                output: hifishifter_kernel::encode::OutputSpec::wav_32f(),
                quality_preset: hifishifter_kernel::mixdown::QualityPreset::Export,
                cancel_flag: None,
                progress: None,
                cache_stats: None,
                // This test exercises the mixer’s own volume semantics, not ARA ownership.
                gain_scope: hifishifter_kernel::gain::GainScope::AppOwned,
            };
            let (_, _, _, samples) =
                hifishifter_kernel::mixdown::render_mixdown_with_pcm(&timeline, options, &pcm)
                    .unwrap();
            assert!(
                samples.iter().all(|sample| (*sample - 0.05).abs() < 1e-6),
                "重建后B输出保留0.25音量"
            );
        }
    }

    /// move 到别的 sequence 时几何与成员表必须一起迁移，旧 editor 不能继续播放。
    #[test]
    fn region_sequence_update_moves_the_editor_membership() {
        let mut model = ModelHandle::new();
        model.document = crate::ara::ara_document_from_json(include_str!(
            "../../tests/fixtures/ara-model.reaper.json"
        ))
        .unwrap();
        let mut registry = Registry::<RegionSequenceKind, ()>::new(2);
        let old_handle = registry.insert(()).unwrap();
        let new_handle = registry.insert(()).unwrap();
        let old = registry.model_ref(old_handle).unwrap();
        let new = registry.model_ref(new_handle).unwrap();
        let old_key = old.as_raw() as usize as u64;
        let new_key = new.as_raw() as usize as u64;
        let region = Box::new(0_u8);
        let region_key = (&*region as *const u8) as u64;
        model.region_keys.push(region_key);
        model
            .sequence_index_by_model_ref
            .insert(old_key as usize, 0);
        model
            .sequence_index_by_model_ref
            .insert(new_key as usize, 1);
        model
            .session
            .sequence_regions
            .lock_or_recover()
            .insert(old_key, [region_key].into_iter().collect());
        model
            .session
            .sequence_regions
            .lock_or_recover()
            .insert(new_key, HashSet::new());
        let properties =
            PlaybackRegionProperties::for_ara2(1, 0.0, 1.0, 2.0, 1.0, new, None, None).unwrap();
        PlaybackRegions::update_playback_region(&mut model, &mut 0, properties).unwrap();
        assert_eq!(
            model.document.playback_regions[0].region_sequence_index,
            Some(1)
        );
        assert!(model.session.sequence_regions.lock_or_recover()[&old_key].is_empty());
        assert_eq!(
            model.session.sequence_regions.lock_or_recover()[&new_key],
            [region_key].into_iter().collect()
        );
    }

    /// 实际授权/撤权回调必须更新源表，内容版本刷新后不能继续持旧 PCM。
    #[test]
    fn source_grant_version_change_and_revocation_refresh_only_host_pcm() {
        use ara2_bridge::plugin::{HostAudioSourceRef, HostClients};
        let mut model = ModelHandle::new();
        model.document = crate::ara::ara_document_from_json(include_str!(
            "../../tests/fixtures/ara-model.reaper.json"
        ))
        .unwrap();
        model.document.audio_sources[0].sample_count = 4;
        let mut fixture = crate::test_host::HostFixture::new(vec![vec![0.1, 0.2, 0.3, 0.4]]);
        let host = fixture.instance();
        // SAFETY: 稳定 fixture 保留到 clients 与模型授权 scope 释放。
        let clients = unsafe { HostClients::from_raw(&host, ApiGeneration::V2Final) }.unwrap();
        let mut identity = 0_u8;
        // SAFETY: 仅作为不透明宿主源身份，存活到全部回调结束。
        let source = unsafe { HostAudioSourceRef::from_raw((&raw mut identity).cast()) }.unwrap();
        let mut slot = 0;
        let original_revision = model.session.revision.load(Ordering::Acquire);
        clients
            .with_audio_source_management(source, |scope| {
                AudioSources::enable_audio_source_samples_access(
                    &mut model, &mut slot, true, &scope,
                )
            })
            .unwrap();
        assert_eq!(
            model.session.revision.load(Ordering::Acquire),
            original_revision,
            "授权不改变宿主模型版本"
        );
        let id = model.document.audio_sources[0].persistent_id.clone();
        assert_eq!(
            model.session.sources.lock_or_recover()[&id].planes[0],
            [0.1, 0.2, 0.3, 0.4]
        );
        fixture.planes[0] = vec![0.5, 0.6, 0.7, 0.8];
        let before_content = model.session.revision.load(Ordering::Acquire);
        clients
            .with_audio_source_management(source, |scope| {
                AudioSources::update_audio_source_content(
                    &mut model,
                    &mut slot,
                    None,
                    ContentUpdateScopes::empty(),
                    &scope,
                )
            })
            .unwrap();
        assert!(
            model.session.revision.load(Ordering::Acquire) > before_content,
            "真实内容通知推进模型版本"
        );
        assert_eq!(
            model.session.sources.lock_or_recover()[&id].planes[0],
            [0.5, 0.6, 0.7, 0.8]
        );
        assert_eq!(model.session.sources.lock_or_recover()[&id].version, 1);
        let before_revoke = model.session.revision.load(Ordering::Acquire);
        clients
            .with_audio_source_management(source, |scope| {
                AudioSources::enable_audio_source_samples_access(
                    &mut model, &mut slot, false, &scope,
                )
            })
            .unwrap();
        assert_eq!(
            model.session.revision.load(Ordering::Acquire),
            before_revoke,
            "撤权不使GUI快照冲突"
        );
        assert_eq!(
            fixture.created.load(Ordering::Acquire),
            fixture.destroyed.load(Ordering::Acquire),
            "reader同步释放"
        );
        assert!(model.session.sources.lock_or_recover().is_empty());
        assert_eq!(
            model.session.edit_sources.lock_or_recover()[&id].planes[0],
            [0.5, 0.6, 0.7, 0.8]
        );
        clients
            .with_audio_source_management(source, |scope| {
                AudioSources::deactivate_audio_source(&mut model, &mut slot, true, &scope)
            })
            .unwrap();
        assert!(model.session.edit_sources.lock_or_recover().is_empty());
        assert!(
            model.session.revision.load(Ordering::Acquire) > before_revoke,
            "停用确实改变模型"
        );
    }

    /// **源从 undo 历史恢复时必须重读 PCM。**
    ///
    /// 【为什么这是问题三的回归】旧实现只在 `deactivate == true` 时刷新；重新激活
    /// （`false`）什么都不做，源永远停在"已停用 + 无 PCM"，界面显示"正在等待宿主
    /// 完成音频分配"。后台/前台切换若走 undo 停用路径，就是这个形状。
    #[test]
    fn a_source_deactivated_for_undo_is_restored_on_reactivation() {
        use ara2_bridge::plugin::{HostAudioSourceRef, HostClients};
        let mut model = ModelHandle::new();
        model.document = identity_document(&["B"]);
        model.document.audio_sources[0].sample_count = 4;
        let mut fixture = crate::test_host::HostFixture::new(vec![vec![0.1, 0.2, 0.3, 0.4]]);
        let host = fixture.instance();
        // SAFETY: fixture 与不透明源身份保留到所有 scope 被释放。
        let clients = unsafe { HostClients::from_raw(&host, ApiGeneration::V2Final) }.unwrap();
        let mut identity = 0_u8;
        let source = unsafe { HostAudioSourceRef::from_raw((&raw mut identity).cast()) }.unwrap();
        let mut slot = 0;
        clients
            .with_audio_source_management(source, |scope| {
                AudioSources::enable_audio_source_samples_access(
                    &mut model, &mut slot, true, &scope,
                )
            })
            .unwrap();
        let id = model.document.audio_sources[0].persistent_id.clone();
        assert!(
            model
                .session
                .edit_sources
                .lock_or_recover()
                .contains_key(&id),
            "前提：授权后必须已有 PCM"
        );
        clients
            .with_audio_source_management(source, |scope| {
                AudioSources::deactivate_audio_source(&mut model, &mut slot, true, &scope)
            })
            .unwrap();
        assert!(
            !model
                .session
                .edit_sources
                .lock_or_recover()
                .contains_key(&id),
            "停用后必须撤销 PCM"
        );
        clients
            .with_audio_source_management(source, |scope| {
                AudioSources::deactivate_audio_source(&mut model, &mut slot, false, &scope)
            })
            .unwrap();
        assert!(
            model
                .session
                .edit_sources
                .lock_or_recover()
                .contains_key(&id),
            "重新激活必须重读 PCM，而不是停在无源状态"
        );
    }

    /// **重新授权访问不得重读同一份缓存 PCM**（WP-6）。
    ///
    /// 宿主每次批量编辑/撤销都会 enable → disable 抖动；disable 只撤渲染权威、保留
    /// 编辑侧副本。重新 enable 时必须把这份 Arc 直接放回渲染权威并置 Published，
    /// 不再走 `SourceRead::start` 整份重读后再被同代判定丢弃。
    #[test]
    fn a_re_access_re_admits_the_cached_pcm_without_reading_again() {
        use crate::render::document::SourceState;
        use ara2_bridge::plugin::{HostAudioSourceRef, HostClients};
        let mut model = ModelHandle::new();
        model.document = identity_document(&["B"]);
        model.document.audio_sources[0].sample_count = 4;
        let mut fixture = crate::test_host::HostFixture::new(vec![vec![0.1, 0.2, 0.3, 0.4]]);
        let host = fixture.instance();
        // SAFETY: fixture 与不透明源身份保留到所有 scope 被释放。
        let clients = unsafe { HostClients::from_raw(&host, ApiGeneration::V2Final) }.unwrap();
        let mut identity = 0_u8;
        let source = unsafe { HostAudioSourceRef::from_raw((&raw mut identity).cast()) }.unwrap();
        let mut slot = 0;
        let id = model.document.audio_sources[0].persistent_id.clone();
        clients
            .with_audio_source_management(source, |scope| {
                AudioSources::enable_audio_source_samples_access(
                    &mut model, &mut slot, true, &scope,
                )
            })
            .unwrap();
        let readers_after_first = fixture.created.load(Ordering::Acquire);
        let cached = model.session.edit_sources.lock_or_recover()[&id].clone();
        for cycle in 0..5 {
            clients
                .with_audio_source_management(source, |scope| {
                    AudioSources::enable_audio_source_samples_access(
                        &mut model, &mut slot, false, &scope,
                    )
                })
                .unwrap();
            assert!(model.session.sources.lock_or_recover().is_empty());
            assert_eq!(
                model.session.source_states.lock_or_recover().get(&id),
                Some(&SourceState::Revoked),
                "cycle {cycle}: disable revokes the render authority"
            );
            clients
                .with_audio_source_management(source, |scope| {
                    AudioSources::enable_audio_source_samples_access(
                        &mut model, &mut slot, true, &scope,
                    )
                })
                .unwrap();
            assert_eq!(
                fixture.created.load(Ordering::Acquire),
                readers_after_first,
                "cycle {cycle}: re-access must not create another reader"
            );
            let readmitted = model.session.sources.lock_or_recover()[&id].clone();
            assert!(
                Arc::ptr_eq(&cached, &readmitted),
                "cycle {cycle}: must re-admit the cached PCM Arc"
            );
            assert_eq!(
                model.session.source_states.lock_or_recover().get(&id),
                Some(&SourceState::Published),
                "cycle {cycle}: re-admitted PCM is Published again"
            );
        }
    }

    /// head/tail 快照不在 region 回调里逐个重建，而是在收口时合并安装（WP-6）。
    #[test]
    fn head_tail_snapshot_is_installed_once_at_the_settle_point() {
        let mut model = ModelHandle::new();
        let key = 0x51_u64;
        model.region_keys.push(key);
        let adapter = model.head_tail.clone().unwrap();
        assert_eq!(adapter.retained_snapshot_count(), 1);
        PlaybackRegions::destroy_playback_region(&mut model, 0);
        assert!(
            model.pending_head_tail,
            "destroy must only mark the snapshot dirty"
        );
        assert_eq!(
            adapter.retained_snapshot_count(),
            1,
            "the region callback must not rebuild the snapshot"
        );
        assert!(model.flush_pending_head_tail());
        assert!(!model.pending_head_tail);
        assert_eq!(
            adapter.query(key),
            None,
            "the destroyed region is removed from the snapshot"
        );
        assert_eq!(
            adapter.retained_snapshot_count(),
            1,
            "the settle point installs exactly one snapshot"
        );
    }

    /// 宿主**不**按 leaf-first 销毁时，整个文档的身份仍然必须被撤销。
    ///
    /// 【为什么这是问题二的兜底回归】`PluginRuntime::destroy` 旧实现在"图非空"时
    /// **整份放弃**：一个 region 都没销毁 ⇒ `destroy_document` 不执行 ⇒
    /// `remove_document` 不执行 ⇒ 进程级表里留下死文档的 key。下一次文档在同一批
    /// 宿主管道域地址上 `create_playback_region` 直接撞 `DuplicateRegion`，
    /// 宿主从此不再交付任何 region，界面停在"等待宿主音频"。
    ///
    /// 兜底路径（T5 的强制销毁）保证"尽力销毁后一定调 destroy_document"；
    /// 而 `Drop`（模型直接释放、连 `destroy_document` 都没走）也必须撤销。
    #[test]
    fn dropping_a_model_with_live_regions_revokes_its_identities() {
        let identity = Box::new(0_u8);
        let key = (&*identity as *const u8) as u64;
        let document_id;
        {
            let model = ModelHandle::new();
            document_id = model.document_id;
            region_owners()
                .lock_or_recover()
                .register(key, model.document_id, 0)
                .unwrap();
            // 故意**不**调 `destroy_playback_region`：region 一直活着。
        }
        assert!(
            region_owners().lock_or_recover().owner_of(key).is_none(),
            "模型释放必须撤销文档身份，否则下一次文档会被遗留 key 卡住"
        );
        assert_ne!(document_id, 0, "文档身份必须非零（0 是无效身份）");
        // 被撤销的 key 可以被新文档认领。
        let replacement = ModelHandle::new();
        assert_eq!(
            region_owners()
                .lock_or_recover()
                .register(key, replacement.document_id, 0),
            Ok(())
        );
    }

    /// 实际模型销毁回调必须撤销索引，slot 表测试不能替代这个接线检查。
    #[test]
    fn destroying_a_model_region_revokes_its_global_identity() {
        let identity = Box::new(0_u8);
        let key = (&*identity as *const u8) as u64;
        let mut model = ModelHandle::new();
        model.region_keys.push(key);
        region_owners()
            .lock_or_recover()
            .register(key, model.document_id, 0)
            .unwrap();
        PlaybackRegions::destroy_playback_region(&mut model, 0);
        assert!(region_owners().lock_or_recover().resolve(&[key]).is_err());
    }

    /// 旧文档 Drop 的兜底不能撤销已被新文档复用地址的身份。
    #[test]
    fn document_teardown_and_fallback_drop_do_not_revoke_another_document() {
        let identity = Box::new(0_u8);
        let key = (&*identity as *const u8) as u64;
        let mut old = ModelHandle::new();
        region_owners()
            .lock_or_recover()
            .register(key, old.document_id, 0)
            .unwrap();
        DocumentLifecycle::destroy_document(&mut old, ());
        assert!(region_owners().lock_or_recover().resolve(&[key]).is_err());
        let replacement = ModelHandle::new();
        region_owners()
            .lock_or_recover()
            .register(key, replacement.document_id, 0)
            .unwrap();
        drop(old);
        assert_eq!(
            region_owners().lock_or_recover().resolve(&[key]).unwrap(),
            (replacement.document_id, vec![0])
        );
        drop(replacement);
        assert!(region_owners().lock_or_recover().resolve(&[key]).is_err());
    }

    /// 重开工程时宿主会复用同一批 region 地址，而上一份文档可能没有走完销毁。
    ///
    /// 【为什么必须是这条语义】这正是用户报的"重开只显示等待宿主音频、删掉插件再
    /// 添加就好"：key 是宿主持有的指针值，不按 leaf-first 销毁时遗留 key 一直留在
    /// 进程级表里；判成 `DuplicateRegion` 会让 `create_playback_region` 回 null，
    /// 宿主从此不再交付任何 region。删除插件让宿主重建 FX 槽、拿到不同指针值，
    /// 所以"删了再加就好"——这条测试把那个可Observable的事实钉住。
    #[test]
    fn a_reopened_document_reclaims_the_previous_documents_region_key() {
        let identity = Box::new(0_u8);
        let key = (&*identity as *const u8) as u64;
        let old = ModelHandle::new();
        region_owners()
            .lock_or_recover()
            .register(key, old.document_id, 7)
            .unwrap();
        // `old` 必须一直活着，否则它的 Drop 会把 key 撤销掉，这条语义就测不到了。
        let old_document = old.document_id;
        let reopened = ModelHandle::new();
        assert_ne!(old_document, reopened.document_id);
        assert_eq!(
            region_owners()
                .lock_or_recover()
                .register(key, reopened.document_id, 0),
            Ok(())
        );
        assert_eq!(
            region_owners().lock_or_recover().resolve(&[key]).unwrap(),
            (reopened.document_id, vec![0])
        );
        // 同一份文档内的重复仍然是真错误。
        assert_eq!(
            region_owners()
                .lock_or_recover()
                .register(key, reopened.document_id, 1),
            Err(crate::render::ownership::OwnershipError::DuplicateRegion)
        );
    }

    /// 宿主移动与拉伸更新必须替换现存区间，不能新增重复 clip 或忽略更新。
    #[test]
    fn host_region_update_changes_the_mapped_clip() {
        let mut model = ModelHandle::new();
        model.document = crate::ara::ara_document_from_json(include_str!(
            "../../tests/fixtures/ara-model.reaper.json"
        ))
        .unwrap();
        let mut index = 0;
        let mut sequences = Registry::<RegionSequenceKind, ()>::new(1);
        let handle = sequences.insert(()).unwrap();
        let sequence = sequences.model_ref(handle).unwrap();
        let properties = PlaybackRegionProperties::for_ara2(
            1,
            0.25,
            1.5,
            5.0,
            3.0,
            sequence,
            Some("moved"),
            None,
        )
        .unwrap();
        PlaybackRegions::update_playback_region(&mut model, &mut index, properties).unwrap();
        model.remap_and_log();
        let timeline = model.timeline().unwrap();
        assert_eq!(timeline.clips.len(), 1);
        let clip = &timeline.clips[0];
        assert_eq!(clip.start_sec, 5.0);
        assert_eq!(clip.length_sec, 3.0);
        assert_eq!(clip.source_start_sec, 0.25);
        assert_eq!(clip.playback_rate, 0.5);
        assert_eq!(clip.name, "moved");
        assert!(
            timeline.tracks.iter().all(|track| track.pitch_analysis_algo
                == hifishifter_kernel::state::PitchAnalysisAlgo::NsfHifiganOnnx),
            "插件新宿主轨道默认HiFiGAN"
        );
    }

    /// 删除区域后摘要和时间线只能包含存活区域，避免切片或撤销留下幽灵 clip。
    #[test]
    fn destroying_a_region_removes_it_from_the_timeline() {
        let mut model = ModelHandle::new();
        model.document = crate::ara::ara_document_from_json(include_str!(
            "../../tests/fixtures/ara-model.reaper.json"
        ))
        .unwrap();
        PlaybackRegions::destroy_playback_region(&mut model, 0);
        model.remap_and_log();
        assert!(model.timeline().unwrap().clips.is_empty());
    }

    /// **宿主 tempo map 的位置查询与四分音符→秒换算必须正确。**
    ///
    /// 【为什么这是回归测试】此前 `probe_host_musical_content` 只把条数记进日志，插件
    /// 只用 VST3 的单点 tempo —— 带 tempo map 的工程里，小节/拍网格只有 playhead 处对。
    /// 现在真读：tempo 点给出 `(秒, 四分音符)`，BPM 由相邻两点推出；而拍号点**只给
    /// 四分音符位置**，必须用 tempo 分段折成秒才能落到时间线上。
    #[test]
    fn host_tempo_and_bar_signatures_resolve_by_position() {
        // 120 BPM 一段：每四分音符 0.5 秒。四分音符 0 → 0.0 s，4 → 2.0 s。
        let raw = vec![(0.0, 0.0, 120.0), (2.0, 4.0, 120.0)];
        assert_eq!(quarters_to_seconds(&raw, 0.0), Some(0.0));
        assert_eq!(quarters_to_seconds(&raw, 2.0), Some(1.0));
        assert_eq!(quarters_to_seconds(&raw, 4.0), Some(2.0));
        // 末点之后按最后一段速度外推：四分音符 6 → 3.0 s。
        assert_eq!(quarters_to_seconds(&raw, 6.0), Some(3.0));
        // 首点之前夹到首点。
        assert_eq!(quarters_to_seconds(&raw, -1.0), Some(0.0));
        // 没有 tempo 点时无从换算。
        assert_eq!(quarters_to_seconds(&[], 1.0), None);

        let map = HostTempoMap {
            tempo: vec![(0.0, 120.0), (2.0, 60.0)],
            meter: vec![(0.0, 4, 4), (2.0, 3, 4)],
        };
        // 取"不晚于该时刻的最后一个点"。
        assert_eq!(map.bpm_at(-1.0), Some(120.0));
        assert_eq!(map.bpm_at(1.0), Some(120.0));
        assert_eq!(map.bpm_at(2.0), Some(60.0));
        assert_eq!(map.bpm_at(99.0), Some(60.0));
        assert_eq!(map.meter_at(0.5), Some((4, 4)));
        assert_eq!(map.meter_at(2.5), Some((3, 4)));
        assert!(!map.is_empty());
        assert!(HostTempoMap::default().is_empty());
        assert_eq!(HostTempoMap::default().bpm_at(0.0), None);
    }

    /// **mutation 回调必须立刻更新 session 的派生表，不等 `endEditing`。**
    ///
    /// 【为什么这是回归测试】`regions` / `clip_ids` 此前**只**由 `remap_and_log` 重写，
    /// 而它只跑在 `end_editing`。于是宿主在收口之前来读这两张表时，拿到的是上一代图 ——
    /// 渲染路径报 `missing assigned clip identity`、工作区投影漏掉新片段，用户看到
    /// "编辑操作不更新 ARA"。
    ///
    /// 桥接层的 `end_editing` 在 `content_readers` 非空时还会直接 return（长时间播放时
    /// 几乎总是如此），所以"等收口"并不总会发生。
    #[test]
    fn a_destroyed_region_leaves_the_session_tables_before_end_editing() {
        let mut model = ModelHandle::new();
        model.document = crate::ara::ara_document_from_json(include_str!(
            "../../tests/fixtures/ara-model.reaper.json"
        ))
        .unwrap();
        // 手动登记一个 key（`allocate_region` 在 create 时做，这里直接构造同一形状）。
        model.region_keys.push(4242);
        region_owners()
            .lock_or_recover()
            .register(4242, model.document_id, 0)
            .unwrap();
        model.remap_and_log();
        let session = model.session();
        assert!(
            session.clip_ids.lock_or_recover().contains_key(&4242),
            "映射之后 clip_ids 必须带上这个 region"
        );
        assert!(session.regions.lock_or_recover().contains_key(&4242));

        // 销毁它 —— **不**调 `remap_and_log`，模拟"宿主还没收口就来读"。
        PlaybackRegions::destroy_playback_region(&mut model, 0);
        assert!(
            !session.regions.lock_or_recover().contains_key(&4242),
            "派生表必须在销毁那一刻就反映新图，不能等 endEditing"
        );
        assert!(
            !session.clip_ids.lock_or_recover().contains_key(&4242),
            "clip_ids 同理：它已按 key 逐条清理，派生表不能把它加回来"
        );

        // 而身份仍然可由 key 派生（B1 的降级路径），不会变成致命错误。
        assert_eq!(
            session.clip_id_for(4242).as_deref(),
            Some("ara-region-4242")
        );
    }

    /// **被销毁的 region sequence 必须从派生表里消失。**
    ///
    /// 【为什么这是回归测试】`destroy_region_sequence` 此前落 trait 默认空实现，
    /// 而 `region_sequences` 是 push-only 的：宿主删除一条轨道后，它的身份与
    /// `params_by_root_track` 条目一直留到文档关闭 —— 用户看到插件里有一条已经
    /// 不存在的轨，且它的参数还在参与渲染。
    ///
    /// 【为什么不走 `create_region_sequence`】`CreateContext` 由桥接层在真实回调时构造，
    /// 测试里无法合成（它持有运行时的借用）。这里直接摆出"创建之后"的状态，只验销毁。
    #[test]
    fn a_destroyed_region_sequence_leaves_the_session_tables() {
        let mut model = ModelHandle::new();
        let session = model.session();
        // 摆出"宿主创建了两条序列"之后的状态：`sequence_track_index` 有两条键。
        session
            .sequence_track_index
            .lock_or_recover()
            .insert(0xAAAA, 0);
        session
            .sequence_track_index
            .lock_or_recover()
            .insert(0xBBBB, 1);
        model.sequence_persistent_ids = vec![(0xAAAA).to_string(), (0xBBBB).to_string()];
        // T7 的原料：`region_sequence_of` **首选**按 `sequence_model_ref` 解析，
        // 所以"销毁"必须同时从 ref 表与反向表里抹掉，否则存活 region 会继续
        // 解析到这个语义已变的槽位（"分割后多出一条轨"）。
        model.document.sequence_refs = vec![0xAAAA, 0xBBBB];
        model.sequence_index_by_model_ref.insert(0xAAAA, 0);
        model.sequence_index_by_model_ref.insert(0xBBBB, 1);

        // 销毁下标 0 的那条：键 0xAAAA 与下标 0 都必须消失，下标 1 的必须留下。
        RegionSequences::destroy_region_sequence(&mut model, 0);

        assert_eq!(
            model.document.sequence_refs,
            vec![0, 0xBBBB],
            "已销毁槽位的 ref 必须清零（下标保持对齐），否则旧 ref 仍可被解析"
        );
        assert!(
            !model.sequence_index_by_model_ref.contains_key(&0xAAAA),
            "反向表必须同时清理旧 key"
        );
        assert_eq!(
            model.sequence_index_by_model_ref.get(&0xBBBB),
            Some(&1),
            "另一条序列的映射不能受影响"
        );

        let index = session.sequence_track_index.lock_or_recover();
        assert!(
            !index.contains_key(&0xAAAA),
            "销毁序列必须同时清掉参数根边，否则已删除的轨仍会被认成参数根"
        );
        assert!(
            !index.values().any(|value| *value == 0),
            "指向该下标的边也要清掉"
        );
        assert!(
            index.contains_key(&0xBBBB) && index.values().any(|value| *value == 1),
            "另一条序列不能受影响"
        );
        assert_eq!(
            model.sequence_persistent_ids[0], "",
            "该槽的宿主身份必须抹掉，映射层随即退回位置身份"
        );
    }

    /// 首次映射就失败后，`ready` 必须能在**下一次**成功编辑上自愈，而不是砖化。
    ///
    /// 【为什么必须走生产路径】此前已有的用例手动 `ready.store(true)` 绕过
    /// `prepare_renderers` —— 那只证明"标志能被置真"，没证明"失败之后还能自己回来"。
    ///
    /// 【为什么不再用"声明数量对不上"当致命触发】该输入现在按顺序归属**成功映射**
    /// （见 `region_sequence_of`），不再整份失败 —— 因此这里改为钉住新的、更重要的性质：
    /// 归属信息缺失时**不砖化实例**，片段照常发布且 `ready` 为真。
    #[test]
    fn missing_sequence_attribution_publishes_clips_without_bricking_the_instance() {
        use std::sync::atomic::Ordering;

        let mut model = ModelHandle::new();
        // 声明 1 条 region，扁平列表却有 2 条，且都缺 `regionSequenceIndex` ⇒
        // 多出来的 region 归到首条序列，映射成功（宿主不填 count 也要能显示片段）。
        model.document = crate::ara::ara_document_from_json(
            r#"{
                "audioSources": [ { "persistentID": "s", "sampleRate": 44100.0 } ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [ { "regionSequences": [ { "playbackRegionCount": 1 } ] } ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "durationInPlaybackTime": 1.0 },
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .unwrap();

        model.remap_and_log();
        let timeline = model.timeline().expect("归属缺失不得整份失败");
        assert_eq!(timeline.clips.len(), 2);
        assert!(
            model.session.model_settled.load(Ordering::Acquire),
            "成功映射必须经 `prepare_renderers` 把 `ready` 置真"
        );
    }

    /// 已销毁的槽位必须被**复用**：长会话里三份结构不得随"编辑次数"无界增长。
    #[test]
    fn destroyed_region_slots_are_reused_instead_of_growing_the_vectors() {
        // 用**存活**的堆地址作键，避免与并行运行的其他用例在进程级 `region_owners`
        // 上撞车（那里按 key 唯一登记）。
        let owners = [
            Box::new(0_u8),
            Box::new(0_u8),
            Box::new(0_u8),
            Box::new(0_u8),
        ];
        let key = |index: usize| (&*owners[index] as *const u8) as u64;

        let mut model = ModelHandle::new();
        for slot in 0..3 {
            model
                .allocate_region(key(slot), AraPlaybackRegion::default())
                .unwrap();
        }
        assert_eq!(model.region_keys.len(), 3);
        assert_eq!(model.document.playback_regions.len(), 3);

        // 销毁中间一个：下标不压缩（存活 region 的身份不变），槽位 1 进入待复用集合。
        PlaybackRegions::destroy_playback_region(&mut model, 1);
        assert_eq!(model.destroyed_regions, HashSet::from([1_usize]));
        assert_eq!(model.region_keys.len(), 3, "销毁不得压缩下标");

        // 再建一个：必须复用槽位 1，而不是把向量撑到 4。
        let index = model
            .allocate_region(key(3), AraPlaybackRegion::default())
            .unwrap();
        assert_eq!(index, 1);
        assert_eq!(model.region_keys.len(), 3, "槽位复用不得增长向量");
        assert_eq!(model.document.playback_regions.len(), 3);
        assert!(model.destroyed_regions.is_empty());
        // 复用的是**销毁过的**槽位；存活 region 的键一个都没动。
        assert_eq!(model.region_keys[0], key(0));
        assert_eq!(model.region_keys[1], key(3));
        assert_eq!(model.region_keys[2], key(2));
    }

    /// **没有 `endEditing` 时，`notifyModelUpdates` 也必须能发布模型。**
    ///
    /// 【为什么这是问题二的回归】宿主在工程加载/后台恢复时可能直接重建图却不发
    /// begin/end。`model_dirty` + `flush_pending_model_updates` 是那条通路的收口点；
    /// 没有它，`document.timeline` 永远是 None，region→item 认领与参数恢复全部停住。
    #[test]
    fn a_model_update_without_end_editing_still_publishes_the_timeline() {
        let mut model = ModelHandle::new();
        model.document = identity_document(&["B"]);
        let key = 5150_u64;
        model.region_keys.push(key);
        region_owners()
            .lock_or_recover()
            .register(key, model.document_id, 0)
            .unwrap();
        assert!(model.timeline.is_none(), "前提：还没有发布过时间线");
        model.mark_model_dirty();
        assert!(
            DocumentLifecycle::flush_pending_model_updates(&mut model),
            "dirty 模型必须被收口"
        );
        assert!(model.timeline.is_some(), "没有 endEditing 也必须发布时间线");
        assert!(
            !DocumentLifecycle::flush_pending_model_updates(&mut model),
            "没有新变化时不得重复重算"
        );
    }
}
