//! 经真实VST3 connection消息关联实例；只接受本进程登记的活令牌，不猜最后一轨。
use crate::render::extension::ExtensionOwner;
// `IComponentHandler2` 是 VST3 宿主独有的接口；词汇来自共享层的 `vst3_abi`
// （REAPER 原生扩展同理，见该模块文档）。
use crate::vst3_abi::{platform_iid, TResult, UnknownVtbl, K_RESULT_OK};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
fn routes() -> &'static Mutex<HashMap<String, Weak<ExtensionOwner>>> {
    static ROUTES: OnceLock<Mutex<HashMap<String, Weak<ExtensionOwner>>>> = OnceLock::new();
    ROUTES.get_or_init(Default::default)
}
/// 进程内**全部仍存活**的编辑器链路（心跳遍历用）。
///
/// 【为什么需要一张表】宿主侧周期工作（时钟采样、宿主 Undo 收口、`setDirty` 冲刷）
/// 必须跑在宿主主线程上，而它要的是一组 `EditorLink` —— 在独立进程形态（情形 B）里，
/// 调用方手里没有客户端状态（那是 GTK 线程的 `Rc<RefCell<…>>`，不能跨线程）。
/// 这张表只存 `Weak`：登记与回收都由 `EditorLink` 自己负责，不留悬空引用。
fn links() -> &'static Mutex<Vec<Weak<EditorLink>>> {
    static LINKS: OnceLock<Mutex<Vec<Weak<EditorLink>>>> = OnceLock::new();
    LINKS.get_or_init(Default::default)
}

/// 仍在存活的全部**组件 owner**（心跳用）。
///
/// 【为什么还要这一条】链路（`EditorLink`）要等编辑器视图建立、并且前端把
/// 租约 `bind` 上来之后才拿得到 owner；而宿主侧周期工作只需要 owner。
/// 只依赖链路，就会出现「心跳在跑、却一个 owner 都没遍历到」——采样频率掉到
/// 只有命令驱动的那几次，宿主读数因此反复过期。
pub(crate) fn live_owners() -> Vec<Arc<ExtensionOwner>> {
    let mut all = routes().lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|_, owner| owner.strong_count() > 0);
    let mut owners: Vec<Arc<ExtensionOwner>> = Vec::new();
    for owner in all.values().filter_map(Weak::upgrade) {
        // 【为什么剔除已关闭的实例】它们仍可能被某个 Arc 短暂持有（宿主正在销毁），
        // 但已经不能服务任何命令。把它们算进「唯一活实例」会让兜底绑定瞄准一具尸体，
        // 也会让心跳去采样一个已关闭的时钟。
        if owner.is_closed() {
            continue;
        }
        if owners
            .iter()
            .any(|known| std::ptr::eq(Arc::as_ptr(known), Arc::as_ptr(&owner)))
        {
            continue;
        }
        owners.push(owner);
    }
    owners
}

/// 组内领导者的下标：取最小秩，同秩取**先到者**。
///
/// 【为什么单独抽出来】"谁做领导者"是整个心跳收敛的唯一判据，而它必须能被
/// 逐值断言 —— 否则下一次改动只会在 53 实例的真机上才暴露。
pub(crate) fn choose_leader(ranks: &[u8]) -> usize {
    let mut best = 0usize;
    for (index, rank) in ranks.iter().enumerate().skip(1) {
        if *rank < ranks[best] {
            best = index;
        }
    }
    best
}

/// 心跳车道：每个文档一个**领导者**，其余实例只做自己的旁通采样。
///
/// 【为什么必须有这一层】REAPER 为每个 playback region 各建一个实例（参考工程
/// 52 个 playback + 1 个编辑器 = 53 个），而"视图定时器刚从长间隔恢复"的判据是
/// **每实例**的。53 个实例被 round-robin 轮询时，每个实例两次访问之间约 510 ms，
/// 恰好越过 500 ms 的恢复阈值 ⇒ 每次访问都判"前台恢复"⇒ 每次清掉**文档级**的
/// 采样时刻并完整枚举一遍宿主工程。这不是"用户切了 100 次前台"，而是把 53 个
/// 实例的轮询节拍当成了 53 次恢复。
///
/// 领导者的选择顺序（前者优先）：
///   1. `view_attached` —— 宿主真的为它建了 `IPlugView`（REAPER 的编辑器实例、
///      Cubase 的单实例）；
///   2. `is_non_playback` —— 没有视图时的退路（后台加载的工程）；
///   3. 组内第一个。
///
/// 返回 `(leaders, followers)`：两者都是"本拍该被访问的实例"，只是车道不同。
pub(crate) fn live_document_leaders() -> (Vec<Arc<ExtensionOwner>>, Vec<Arc<ExtensionOwner>>) {
    let owners = live_owners();
    // 组键：有文档时按文档指针分组；没有文档（Capture / 未绑定）时每个实例自成一队。
    // 用 (tag, ptr) 而不是裸指针，避免"文档指针恰好等于某个 owner 指针"这种理论碰撞。
    let mut groups: Vec<((u8, usize), Vec<usize>)> = Vec::new();
    for (index, owner) in owners.iter().enumerate() {
        let key = match owner.editor_document() {
            Ok(document) => (1u8, Arc::as_ptr(&document) as usize),
            Err(_) => (0u8, Arc::as_ptr(owner) as usize),
        };
        match groups.iter_mut().find(|(known, _)| *known == key) {
            Some((_, members)) => members.push(index),
            None => groups.push((key, vec![index])),
        }
    }
    let mut leader_of = vec![false; owners.len()];
    for (_, members) in &groups {
        let rank = |index: usize| -> u8 {
            let owner = &owners[index];
            if owner.view_attached() {
                0
            } else if owner.is_non_playback() {
                1
            } else {
                2
            }
        };
        let ranks: Vec<u8> = members.iter().copied().map(rank).collect();
        let offset = choose_leader(&ranks);
        leader_of[members[offset]] = true;
    }
    let mut leaders = Vec::new();
    let mut followers = Vec::new();
    for (index, owner) in owners.into_iter().enumerate() {
        if leader_of[index] {
            leaders.push(owner);
        } else {
            followers.push(owner);
        }
    }
    (leaders, followers)
}

/// 仍在存活的全部链路；顺带回收已销毁的 `Weak`（表因此不会无限增长）。
pub(crate) fn live_links() -> Vec<Arc<EditorLink>> {
    let mut all = links().lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|link| link.strong_count() > 0);
    all.iter().filter_map(Weak::upgrade).collect()
}

/// **属于这一份文档**的全部链路。
///
/// 【为什么不能直接全用 `live_links()`】`setDirty` 是**组件级**声明：宿主收到它就把
/// 整个工程标脏。多工程窗口下给另一份工程的实例标脏，用户会在一个自己没碰过的工程
/// 上看到"保存修改？"。而冲刷（[`flush_all_dirty`]）没有这个问题 —— 它只冲刷
/// **已经**被标记的链路，而那些标记本来就来自各自的文档。
pub(crate) fn links_of_document(id: crate::render::ownership::DocumentId) -> Vec<Arc<EditorLink>> {
    live_links()
        .into_iter()
        .filter(|link| {
            link.owner().is_ok_and(|owner| {
                owner
                    .editor_document()
                    .is_ok_and(|document| document.id == id)
            })
        })
        .collect()
}

/// 把这份文档的每一条链路都标脏；返回标记了几条。
///
/// 【为什么按文档而不是按视图】`setDirty` 落在**哪一条**链路上并不重要（宿主按工程
/// 记账），重要的是它必须落在**我们冲刷得到的**那一条上。旧实现按 `view.route` 标脏，
/// 而冲刷走 `live_links()` —— 两份名单只在"视图恰好登记过"时才重合，那条耦合正是
/// 症状二的成因 A。现在标记与冲刷取自同一张表，重合是结构性的。
pub(crate) fn mark_document_dirty(id: crate::render::ownership::DocumentId) -> usize {
    let links = links_of_document(id);
    for link in &links {
        link.mark_dirty();
    }
    links.len()
}

/// 冲刷**全部**脏链路；返回 `(真的调用了 setDirty 的条数, 遍历到的条数)`。
///
/// 【只允许在宿主线程调用】`IComponentHandler2::setDirty` 是宿主 UI 线程上的回调。
///
/// 【为什么是"全部"而不是"本文档的"】冲刷幂等（`dirty.swap(false)`），代价是一次
/// 原子读 + 可能的一次 vtbl 调用，而它只在**关块**时发生（每个手势一次）。按文档
/// 过滤要多付一次 owner 解析，却只省下几次空转 —— 而且会让"标记了却没冲"重新变成
/// 可能（标记名单与冲刷名单又分成两份）。
pub(crate) fn flush_all_dirty() -> (usize, usize) {
    let links = live_links();
    let flushed = links.iter().filter(|link| link.flush_dirty()).count();
    (flushed, links.len())
}

/// **无条件**给每条存活链路再声明一次脏；返回 `(真的调用了 setDirty 的条数, 遍历到的条数)`。
///
/// 【什么时候用】只在关块那一刻（见 `crate::host::undo::flush_before_block_close`），
/// 而且只在"心跳已经把标记冲干净"时。理由见 `EditorLink::declare_dirty`。
///
/// 【为什么也是"全部"】与 `flush_all_dirty` 同一条纪律：标记名单与冲刷名单必须是
/// 同一张表。按文档过滤会重新引入"标了却没冲"的可能，而代价（一次 owner 解析）
/// 只省下几十次空转。
pub(crate) fn force_all_dirty() -> (usize, usize) {
    let links = live_links();
    let forced = links.iter().filter(|link| link.declare_dirty()).count();
    (forced, links.len())
}

pub struct RouteLease {
    token: String,
}
impl RouteLease {
    /// 登记组件自己的owner；租约析构即撤销，额外Arc不能让已销毁组件再次被连接。
    pub fn new(owner: &Arc<ExtensionOwner>) -> Self {
        static SEQUENCE: AtomicU64 = AtomicU64::new(1);
        let input = format!(
            "{}-{}-{:?}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
        );
        let token = blake3::hash(input.as_bytes()).to_hex().to_string();
        routes()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(token.clone(), Arc::downgrade(owner));
        Self { token }
    }
    pub fn token(&self) -> &str {
        &self.token
    }
}
impl Drop for RouteLease {
    fn drop(&mut self) {
        routes()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.token);
    }
}
/// 编辑器路由是**怎么**建立的。
///
/// 【为什么需要区分】两者对用户都「能用」，但诊断含义完全相反：握手成功说明宿主的
/// VST3 实现完整；兜底成功说明宿主跳过了 IConnectionPoint（或拒绝了我们发的消息）。
/// 把它们混成一个「已绑定」布尔，报障时就再也分不清「宿主变了」与「我们退化了」。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RouteOrigin {
    /// 宿主完成了 VST3 的 `IConnectionPoint` 握手。
    HostHandshake,
    /// 宿主没有完成握手；按「进程内唯一活实例」兜底绑定（见 [`bind_sole_owner`]）。
    SoleOwnerFallback,
    /// 格式外壳**直接**知道这条视图属于哪个实例（CLAP：`clap_plugin_t` 就是那个实例）。
    ///
    /// 【为什么它不是第三种"猜测"】前两种都在回答"宿主没告诉我们时该连哪一个"；这一种
    /// 根本没有未知量 —— 外壳持有实例指针，视图与实例的映射在创建时就已确定。把它记成
    /// fallback 会让诊断读到一个不存在的歧义，也会让多实例宿主里 CLAP 的视图被拒绝服务。
    Direct,
}

/// 路由状态（诊断包、`plugin_health` 与前端共用的四态）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RouteState {
    /// 视图刚建立，握手结果还没出来 —— 这不是错误。
    WaitingHost,
    /// 由宿主握手绑定。
    Bound,
    /// 由兜底绑定。
    Fallback,
    /// 明确失败（原因见 [`EditorLink::route_failure`]）。
    Unbound,
}

impl RouteState {
    /// 稳定的线格式（跨语言、跨版本都只读这一份）。
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            RouteState::WaitingHost => "waiting-host",
            RouteState::Bound => "bound",
            RouteState::Fallback => "fallback",
            RouteState::Unbound => "unbound",
        }
    }
}

#[derive(Default)]
struct Binding {
    token: Option<String>,
    generation: u64,
    /// 只在 `token` 存在时有意义。
    origin: Option<RouteOrigin>,
    /// 兜底失败的原因；只写一次（`ui_tick` 每 20 ms 跑一次）。
    failure: Option<String>,
    /// 这条链路**曾经**绑定成功过（`clear()` 不清它）。
    ///
    /// 【为什么必须记住】"还没连上"与"连上之后断开了"在旧实现里是同一句话
    /// （"FX editor not connected to its processor yet"），而前端对它们的处置**相反**：
    /// 前者是启动窗口里的正常中间态，必须继续等；后者意味着这一轮会话已经结束
    /// （处理器被销毁 / 宿主换了组件），再问一万次也一样。现场
    /// （REAPER 7.8.5，2026-12-01 01:41:12）会话最后一条日志正是这句 —— 关闭之后
    /// 还在轮询。有了这一位，断开之后的同一个问题答的是
    /// `FX processor closed`（终态码 2），前端据此停止轮询。
    ever_bound: bool,
}
const IID_COMPONENT_HANDLER2: [u32; 4] = [0xF040B4B3, 0xA36045EC, 0xABCDC045, 0xB4D5A2CC];
#[repr(C)]
struct Handler2Vtbl {
    base: UnknownVtbl,
    set_dirty: unsafe extern "system" fn(*mut c_void, u8) -> TResult,
}
#[derive(Default)]
pub struct EditorLink {
    binding: Mutex<Binding>,
    handler2: Mutex<usize>,
    dirty: std::sync::atomic::AtomicBool,
    /// 已经为这条链路记过一次"setDirty 成功"的证据。
    ///
    /// 【为什么需要】`flush_dirty` 挂在 20 ms 的宿主节拍上：工程一脏，它会连续调用
    /// 几十次 `setDirty`。每次成功都写一行 Info 等于把日志变成节拍器（现场"每秒
    /// 50 行 `setDirty result=0`"）。而"这条链路到底能不能标脏工程"仍然是必须能
    /// 回答的问题 —— 所以每次视图只留**第一行**成功证据，失败则按限流报警。
    dirty_logged: std::sync::atomic::AtomicBool,
    /// 直连链路自己持有的租约；VST3 由组件侧持有（`vst3.rs` 的 `route`）。
    ///
    /// 【为什么必须由链路持有】`RouteLease::new` 只把令牌登记进进程表，条目是 `Weak`；
    /// 租约一析构，`owner()` 立刻查不到令牌。CLAP 没有组件对象来替它保管，所以放在这里，
    /// 与链路同生共死。
    lease: Mutex<Option<RouteLease>>,
}
fn release_handler(pointer: usize) {
    if pointer != 0 {
        unsafe {
            let pointer = pointer as *mut c_void;
            ((**pointer.cast::<*const UnknownVtbl>()).release)(pointer);
        }
    }
}
impl EditorLink {
    /// 登记到心跳表（`Arc` 建成后调用一次）。重复登记同一链路不会重复计数。
    ///
    /// 【为什么 pub】两个外壳各在自己的控制器/链路创建处登记（VST3 的
    /// `EditController::new`、CLAP 的 `EditorLink::for_owner`）。
    pub fn register_heartbeat(self: &Arc<Self>) {
        let mut all = links().lock().unwrap_or_else(|e| e.into_inner());
        if all
            .iter()
            .any(|link| std::ptr::eq(link.as_ptr(), Arc::as_ptr(self)))
        {
            return;
        }
        all.push(Arc::downgrade(self));
    }
}
impl Drop for EditorLink {
    fn drop(&mut self) {
        release_handler(*self.handler2.get_mut().unwrap_or_else(|e| e.into_inner()));
    }
}
impl EditorLink {
    /// 保存宿主IComponentHandler2的独立COM引用；不能把裸IComponentHandler指针跨线程调用。
    /// 保存宿主 `IComponentHandler2` 的独立 COM 引用（VST3 外壳专用入口）。
    ///
    /// 【为什么 pub】CLAP 没有对应宿主接口；只有 `hifishifter-vst3` 调它。
    /// 词汇（IID / `platform_iid`）来自共享层 [`crate::vst3_abi`]。
    ///
    /// # Safety
    /// `handler` 必须指向一个存活的 `IComponentHandler`（宿主在
    /// `IEditController::setComponentHandler` 契约下传入），且本次调用期间可读；
    /// 本函数只做 `queryInterface` 与引用计数，不保存裸指针本身。
    pub unsafe fn set_component_handler(&self, handler: *mut c_void) -> Result<(), String> {
        let next = if handler.is_null() {
            0
        } else {
            let mut out = std::ptr::null_mut();
            // 【为什么是 platform_iid】宿主按它自己那套字节比较 IID（Windows：COM/GUID；
            // Linux / macOS：每字大端）。写死 COM 布局时，Linux 上这一查恒失败 ⇒
            // `setDirty` 永不调用 ⇒ 用户改完工程、关窗口时宿主不提示保存。
            let iid = platform_iid(IID_COMPONENT_HANDLER2);
            let result = unsafe {
                ((**handler.cast::<*const UnknownVtbl>()).query)(handler, iid.as_ptr(), &mut out)
            };
            if result != K_RESULT_OK || out.is_null() {
                0
            } else {
                out as usize
            }
        };
        let old = {
            let mut current = self.handler2.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *current, next)
        };
        // 【只在变化时记一行】REAPER 有 53 个实例，每个实例在宿主设置 handler 时
        // 都会走这里；稳态下把同一句 `available=false` 重复 53 遍不回答任何问题，
        // 而它**变化**的那一刻（宿主换掉 handler / 撤销引用）才是需要被看见的事实。
        //
        // 【为什么 available=false 是 WARN】没有 `IComponentHandler2` 就没有 `setDirty`，
        // 而它缺席的唯一表现是"用户改了工程、关窗口时宿主不提示保存" —— 那是数据丢失
        // 风险，不是一条普通读数。反过来 available=true 是常态，留 Info。
        if old != next {
            if next == 0 {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "undo.component-handler-missing",
                    format_args!(
                        "[undo] IComponentHandler2 available=false; the host will not be told when the project is dirty"
                    ),
                );
            } else {
                crate::log_line("[undo] IComponentHandler2 available=true");
            }
        }
        release_handler(old);
        Ok(())
    }
    /// actor/UI写入只置位；真实handler回调由插件UI timer调用。
    pub(crate) fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }
    /// 冲刷这条链路的脏标记；**返回是否真的调用了宿主的 `setDirty`**。
    ///
    /// 【为什么返回值不是 `()`】关块路径要回答"这个撤销点里到底有没有我们的状态"。
    /// 一个只说"我调过这个函数"的读数没有用 —— 得区分"本来就不脏"与"真的告诉了宿主"。
    pub(crate) fn flush_dirty(&self) -> bool {
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return false;
        }
        self.declare_dirty()
    }

    /// **无条件**再声明一次"本组件状态变了"（`setDirty(1)`）。
    ///
    /// 【为什么需要"无条件"】`setDirty` 是一次**事件**，不是一个电平：宿主收到它就把
    /// 工程标脏、并在下一次保存/撤销点重取组件状态。而 20 ms 心跳会在手势进行中把它
    /// 冲掉几十次 —— 等到块真的要关（`Undo_EndBlock2`）时，`dirty` 早已是 false，
    /// 于是那个撤销点里**没有我们的状态**。现场 16 次
    /// `block closed: nothing to flush` 就是这个形状。
    pub(crate) fn declare_dirty(&self) -> bool {
        let pointer = *self.handler2.lock().unwrap_or_else(|e| e.into_inner());
        if pointer == 0 {
            return false;
        }
        let pointer = pointer as *mut c_void;
        let vtbl = unsafe { &*(*(pointer as *const *const Handler2Vtbl)) };
        let result = unsafe { (vtbl.set_dirty)(pointer, 1) };
        // 【成功只留第一行】见 `dirty_logged` 的说明：这条路径在工程变脏期间每 20 ms
        // 走一次，逐次记账等于把日志变成节拍器。失败必须留下证据，而且要限流 ——
        // 一次失败的 `setDirty` 意味着"用户改完工程、关窗口时宿主不会提示保存"。
        if result != K_RESULT_OK {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "undo.set-dirty",
                format_args!("[undo] IComponentHandler2::setDirty failed: result={result}"),
            );
        } else if !self.dirty_logged.swap(true, Ordering::AcqRel) {
            crate::log_line("[undo] IComponentHandler2::setDirty ok (first flush for this view)");
        }
        true
    }
    /// PID与令牌都匹配真实本地组件才绑定；宿主代理传递消息但不能替代归属证据。
    pub fn bind(&self, pid: i64, token: &str) -> Result<(), String> {
        if pid != std::process::id() as i64 || token.len() != 64 {
            return Err("editor route is not local".into());
        }
        let owner = routes()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(token)
            .and_then(Weak::upgrade);
        if owner.is_none() {
            return Err("editor route expired or unknown".into());
        }
        let mut binding = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        binding.generation = binding
            .generation
            .checked_add(1)
            .ok_or("editor route generation exhausted")?;
        binding.token = Some(token.to_owned());
        binding.origin = Some(RouteOrigin::HostHandshake);
        binding.failure = None;
        binding.ever_bound = true;
        Ok(())
    }
    pub fn clear(&self) {
        let mut binding = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        binding.token = None;
        binding.origin = None;
        binding.generation = binding.generation.saturating_add(1);
    }
    /// 每次请求重新验证租约，杜绝组件已销毁但editor旧weak仍可升级的情况。
    pub fn owner(&self) -> Result<Arc<ExtensionOwner>, String> {
        let token = {
            let binding = self.binding.lock().unwrap_or_else(|e| e.into_inner());
            match binding.token.clone() {
                Some(token) => token,
                // 绑过又没了 ⇒ 处理器已经断开：这是终态，不是"还没连上"。
                None if binding.ever_bound => {
                    return Err(crate::editor::errors::FX_PROCESSOR_CLOSED.error())
                }
                None => return Err("FX editor not connected to its processor yet".into()),
            }
        };
        routes()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&token)
            .and_then(Weak::upgrade)
            .filter(|owner| !owner.is_closed())
            .ok_or_else(|| crate::editor::errors::FX_PROCESSOR_CLOSED.error())
    }
    /// 排队和执行各核对一次真实文档与绑定代次；clear/rebind不能为旧请求借新的组件入口。
    pub(super) fn authorize(
        &self,
        document: &Arc<crate::render::document::DocumentSession>,
    ) -> Result<u64, String> {
        let binding = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        let token = binding.token.as_ref().ok_or_else(|| {
            if binding.ever_bound {
                crate::editor::errors::FX_PROCESSOR_CLOSED.error()
            } else {
                "FX editor not connected to its processor yet".to_owned()
            }
        })?;
        let owner = routes()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(token)
            .and_then(Weak::upgrade)
            .ok_or(crate::editor::errors::FX_PROCESSOR_CLOSED.error())?;
        if !Arc::ptr_eq(&owner.editor_document()?, document) {
            return Err(crate::editor::errors::ROUTE_OTHER_DOCUMENT.error());
        }
        Ok(binding.generation)
    }
    /// 本绑定的稳定标识（路由 token + 重绑代数）。
    ///
    /// 用于把缓存键绑到"这份文档的这条连接"上 —— 而不是某个会被回收复用的
    /// 指针地址（`Arc::as_ptr` 在文档重开后可能命中陈旧缓存）。
    pub(super) fn route_identity(&self) -> Option<(String, u64)> {
        let binding = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        Some((binding.token.as_ref()?.clone(), binding.generation))
    }
}
impl EditorLink {
    /// 为一个**非 VST3** 外壳（CLAP）建立直连链路。
    ///
    /// 【为什么需要它】VST3 的链路靠宿主 `IConnectionPoint` 握手或「进程内唯一实例」兜底
    /// 建立；CLAP 的实例在创建时就已知归属（`clap_plugin_t` 就是那个实例），没有可握手
    /// 的消息通道，也不需要猜。直连把这条唯一映射写成显式事实 —— 让 CLAP 去走兜底会在
    /// 多实例宿主里拒绝服务，并把 `origin` 记成 fallback（一个不存在的歧义）。
    pub fn for_owner(owner: &Arc<ExtensionOwner>) -> Result<Arc<Self>, String> {
        let lease = RouteLease::new(owner);
        let link = Arc::new(Self::default());
        {
            let mut binding = link.binding.lock().unwrap_or_else(|e| e.into_inner());
            binding.generation = 1;
            binding.token = Some(lease.token().to_owned());
            binding.origin = Some(RouteOrigin::Direct);
            binding.failure = None;
            binding.ever_bound = true;
        }
        *link.lease.lock().unwrap_or_else(|e| e.into_inner()) = Some(lease);
        // 【为什么直连链路也要登记心跳】`live_links()` 是"宿主主线程上要做的收尾工作"
        // 的唯一名单（`host_heartbeat` → `host_tick`：私有状态通知、宿主 Undo 收口、
        // `setDirty` 冲刷）。VST3 的链路在 `EditController::new` 里登记；CLAP 的直连
        // 链路此前漏了这一步，于是那些工作只在 VST3 上发生 —— 同一个编辑器窗口在两种
        // 外壳里得到不同的收尾时机。
        link.register_heartbeat();
        Ok(link)
    }

    /// 已经绑定（任一来源）。
    pub(crate) fn is_bound(&self) -> bool {
        self.binding
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .token
            .is_some()
    }

    /// 四态路由状态。
    pub(crate) fn route_state(&self) -> RouteState {
        let binding = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        match (&binding.token, binding.origin) {
            (Some(_), Some(RouteOrigin::SoleOwnerFallback)) => RouteState::Fallback,
            (Some(_), _) => RouteState::Bound,
            (None, _) if binding.failure.is_some() => RouteState::Unbound,
            // 绑过又没了：处理器已经断开。它不是"还在等握手"，界面不该再转圈。
            (None, _) if binding.ever_bound => RouteState::Unbound,
            (None, _) => RouteState::WaitingHost,
        }
    }

    /// 兜底失败的原因（`unbound` 时才有）。
    pub(crate) fn route_failure(&self) -> Option<String> {
        self.binding
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .failure
            .clone()
    }

    /// 记录一次兜底失败。
    ///
    /// 【为什么只留第一条】调用方是 20 ms 的视图定时器；后到的失败原因几乎总是
    /// 「还是那一个」，覆盖掉最初的现场只会让诊断变模糊。
    pub(crate) fn note_route_failure(&self, reason: String) {
        let mut binding = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        if binding.failure.is_none() && binding.token.is_none() {
            binding.failure = Some(reason);
        }
    }

    /// 由「进程内唯一活实例」兜底绑定；只由 [`bind_sole_owner`] 调用。
    fn bind_fallback(&self, token: &str) {
        let mut binding = self.binding.lock().unwrap_or_else(|e| e.into_inner());
        binding.generation = binding.generation.saturating_add(1);
        binding.token = Some(token.to_owned());
        binding.origin = Some(RouteOrigin::SoleOwnerFallback);
        binding.failure = None;
        binding.ever_bound = true;
    }
}

/// 兜底绑定失败的结构化原因。
///
/// 【为什么是枚举而不是字符串】上层要据此决定「要不要继续等」（`Ambiguous` 是终局，
/// 再等也不会变），而字符串子串匹配是本仓明令禁止的错误分类方式。
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum FallbackError {
    /// 进程里没有任何活着的插件实例（视图比组件活得久）。
    NoOwner,
    /// 有多个活实例：映射不唯一，宁可拒绝也不猜。
    Ambiguous(usize),
}

impl std::fmt::Display for FallbackError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FallbackError::NoOwner => write!(formatter, "no live plug-in instance"),
            FallbackError::Ambiguous(count) => write!(
                formatter,
                "{count} live plug-in instances; refusing to guess which one owns this editor"
            ),
        }
    }
}

/// 宿主没有完成 `IConnectionPoint` 握手时的**唯一**兜底绑定。
///
/// 【为什么不是「猜最后一个实例」】判据是「进程内恰好只有一个活 owner」：此时映射是
/// **唯一**的，不是猜。多于一个就拒绝并给出可读原因 —— 宁可让用户看到一句明确的话，
/// 也不要把两个实例的编辑串在一起（那会让 A 轨的曲线写进 B 轨）。
///
/// 【为什么可以安全地绑定到「唯一」】`EditorLink::bind` 之后，`owner()` 会再校验
/// owner 未关闭，`authorize` 会再校验文档身份；多实例时我们根本不绑定，
/// 行为与没有这条兜底时完全一致。
pub(crate) fn bind_sole_owner(link: &EditorLink) -> Result<(), FallbackError> {
    if link.is_bound() {
        return Ok(());
    }
    let owners = live_owners();
    let token = sole_token(&owners)?;
    link.bind_fallback(&token);
    Ok(())
}

/// 测试入口：用**给定**的候选集合执行兜底（生产路径读进程级的活实例表）。
#[cfg(test)]
fn bind_sole_owner_with(
    link: &EditorLink,
    candidates: &[Arc<ExtensionOwner>],
) -> Result<(), FallbackError> {
    let token = sole_token(candidates)?;
    link.bind_fallback(&token);
    Ok(())
}

/// 从候选实例里选出唯一的那个并取它的租约令牌（纯函数：不读全局表之外的任何状态）。
///
/// 【为什么单独抽出来】实时判断依赖进程级的 owner 表，而那张表在测试里是共享的、
/// 无法安全地构造「恰好一个」。把「几个候选才叫唯一」抽成纯函数，就能确定性地钉住
/// 0 / 1 / N 三种结论。
fn sole_token(candidates: &[Arc<ExtensionOwner>]) -> Result<String, FallbackError> {
    match candidates {
        [] => Err(FallbackError::NoOwner),
        [only] => token_of(only).ok_or(FallbackError::NoOwner),
        many => Err(FallbackError::Ambiguous(many.len())),
    }
}

/// 反查某个实例的租约令牌。
fn token_of(owner: &Arc<ExtensionOwner>) -> Option<String> {
    let all = routes().lock().unwrap_or_else(|e| e.into_inner());
    all.iter().find_map(|(token, weak)| {
        weak.upgrade()
            .filter(|candidate| Arc::ptr_eq(candidate, owner))
            .map(|_| token.clone())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    /// **不变量：兜底只在映射唯一时成立。**
    ///
    /// 【为什么钉死】这条兜底的全部安全性都建立在「只有一个候选」上。一旦它退化成
    /// 「取最后一个」，多实例宿主里两条轨的编辑就会串在一起 —— 那是最难归因的一类
    /// 数据损坏，而它的起因只是一个看起来无害的便利分支。
    #[test]
    fn the_fallback_binds_only_when_exactly_one_instance_is_alive() {
        assert_eq!(sole_token(&[]), Err(FallbackError::NoOwner));

        let a = Arc::new(ExtensionOwner::default());
        let b = Arc::new(ExtensionOwner::default());
        assert_eq!(
            sole_token(&[Arc::clone(&a), Arc::clone(&b)]),
            Err(FallbackError::Ambiguous(2))
        );

        let lease = RouteLease::new(&a);
        assert_eq!(sole_token(&[Arc::clone(&a)]), Ok(lease.token().to_owned()));

        // 绑定之后 owner() 立刻可用，且状态如实写成 fallback。
        let link = EditorLink::default();
        assert!(!link.is_bound());
        assert_eq!(link.route_state(), RouteState::WaitingHost);
        bind_sole_owner_with(&link, &[Arc::clone(&a)]).unwrap();
        assert!(link.is_bound());
        assert_eq!(link.route_state(), RouteState::Fallback);
        assert!(Arc::ptr_eq(&link.owner().unwrap(), &a));
    }

    /// **不变量：CLAP 的直连链路只绑到它自己的实例，且不经过"唯一活实例"兜底。**
    ///
    /// 【为什么钉死】直连的全部价值是"实例与视图的映射在创建时就已知"。一旦它退化成
    /// 按进程表猜，多实例宿主里两条轨的编辑会串在一起 —— 而症状只会在某个宿主的某个
    /// 工程里出现。这里同时钉住"两个直连链路各自绑各自的 owner"。
    #[test]
    fn a_direct_link_binds_only_its_own_owner() {
        let a = Arc::new(ExtensionOwner::default());
        let b = Arc::new(ExtensionOwner::default());
        let first = EditorLink::for_owner(&a).unwrap();
        let second = EditorLink::for_owner(&b).unwrap();
        assert!(first.is_bound());
        assert_eq!(first.route_state(), RouteState::Bound);
        assert!(Arc::ptr_eq(&first.owner().unwrap(), &a));
        assert!(Arc::ptr_eq(&second.owner().unwrap(), &b));
        // 组件关闭后链路必须如实失败，而不是继续用一具尸体。
        b.component_terminated();
        assert!(second.owner().is_err());
        assert!(Arc::ptr_eq(&first.owner().unwrap(), &a));
    }
    /// **不变量：绑过又断开的链路报终态，而不是"还没连上"。**
    ///
    /// 【为什么钉死】这两句话在前端是**相反**的处置：
    /// - "FX editor not connected to its processor yet" = 启动窗口里的正常中间态，继续等；
    /// - "FX processor closed" = 终态（协议码 2），前端据此**永久停止轮询**。
    ///
    /// 现场（REAPER 7.8.5，2026-12-01 01:41:12）会话最后一条日志正是前一句 —— 组件
    /// 已经销毁，而界面还在每 400 ms 问一次。把两者混为一谈，就是那个"终态错误被答
    /// 19,056 次"的缺陷换一种形状回来。
    #[test]
    fn a_link_that_was_bound_reports_the_processor_closed_after_a_disconnect() {
        let owner = Arc::new(ExtensionOwner::default());
        let link = EditorLink::for_owner(&owner).unwrap();
        assert_eq!(link.route_state(), RouteState::Bound);
        // 断开：宿主销毁了处理器 / 换了组件。
        link.clear();
        assert!(!link.is_bound());
        assert_eq!(
            link.route_state(),
            RouteState::Unbound,
            "绑过又断开不是\"还在等握手\""
        );
        let error = link.owner().err().expect("断开之后必须失败");
        assert_eq!(
            error,
            crate::editor::errors::FX_PROCESSOR_CLOSED.error(),
            "断开之后必须答终态，前端才会停止轮询"
        );
        assert_eq!(crate::editor::errors::classify_error(&error), "terminal");
    }

    /// 从未绑定过的链路仍然答"还没连上"（可重试）。
    #[test]
    fn a_link_that_never_bound_stays_transient() {
        let link = EditorLink::default();
        assert_eq!(link.route_state(), RouteState::WaitingHost);
        let error = link.owner().err().expect("从未绑定也必须失败");
        assert_eq!(error, "FX editor not connected to its processor yet");
        assert_eq!(crate::editor::errors::classify_error(&error), "transient");
    }

    /// **不变量：CLAP 的直连链路必须进心跳表。**
    ///
    /// 【为什么钉死】`live_links()` 是宿主主线程收尾工作（私有状态通知、宿主 Undo 收口、
    /// `setDirty` 冲刷）的**唯一**名单。VST3 的链路在控制器构造时登记；CLAP 的直连链路
    /// 此前漏了这一步 —— 那些工作只在 VST3 上发生，同一个编辑器窗口在两种外壳里得到
    /// 不同的收尾时机。
    #[test]
    fn a_direct_link_is_registered_for_host_heartbeats() {
        let owner = Arc::new(ExtensionOwner::default());
        let link = EditorLink::for_owner(&owner).unwrap();
        assert!(
            live_links()
                .iter()
                .any(|candidate| Arc::ptr_eq(candidate, &link)),
            "直连链路必须出现在心跳表里"
        );
        // 重复登记不得产生第二条：同一条链路只该被收尾一次。
        link.register_heartbeat();
        assert_eq!(
            live_links()
                .iter()
                .filter(|candidate| Arc::ptr_eq(candidate, &link))
                .count(),
            1
        );
    }

    /// 兜底失败只记第一条，且不会把已经绑好的链路打回未绑定。
    #[test]
    fn a_failed_fallback_keeps_the_first_reason_and_never_unbinds() {
        let owner = Arc::new(ExtensionOwner::default());
        let lease = RouteLease::new(&owner);
        let link = EditorLink::default();
        link.note_route_failure("first".into());
        link.note_route_failure("second".into());
        assert_eq!(link.route_state(), RouteState::Unbound);
        assert_eq!(link.route_failure().as_deref(), Some("first"));
        link.bind(std::process::id() as i64, lease.token()).unwrap();
        assert_eq!(link.route_state(), RouteState::Bound);
        assert_eq!(link.route_failure(), None);
    }

    #[test]
    fn actual_route_tokens_never_select_another_live_instance() {
        let a = Arc::new(ExtensionOwner::default());
        let b = Arc::new(ExtensionOwner::default());
        let ra = RouteLease::new(&a);
        let rb = RouteLease::new(&b);
        let la = EditorLink::default();
        let lb = EditorLink::default();
        la.bind(std::process::id() as i64, ra.token()).unwrap();
        lb.bind(std::process::id() as i64, rb.token()).unwrap();
        assert!(Arc::ptr_eq(&la.owner().unwrap(), &a));
        assert!(Arc::ptr_eq(&lb.owner().unwrap(), &b));
        assert!(la.bind(-1, rb.token()).is_err());
        assert!(Arc::ptr_eq(&la.owner().unwrap(), &a));
        drop(ra); // a仍有Arc，租约撤销必须独立起效。
        assert!(la.owner().is_err());
        assert!(Arc::ptr_eq(&lb.owner().unwrap(), &b));
        lb.clear();
        assert!(lb.owner().is_err());
    }

    #[repr(C)]
    struct FakeHandler {
        vtbl: *const Handler2Vtbl,
        refs: AtomicU32,
        dirty: AtomicU32,
    }
    unsafe extern "system" fn fake_query(
        this: *mut c_void,
        _iid: *const u8,
        out: *mut *mut c_void,
    ) -> TResult {
        unsafe {
            *out = this;
            (*this.cast::<FakeHandler>())
                .refs
                .fetch_add(1, Ordering::AcqRel);
        };
        K_RESULT_OK
    }
    unsafe extern "system" fn fake_add(this: *mut c_void) -> u32 {
        unsafe {
            (*this.cast::<FakeHandler>())
                .refs
                .fetch_add(1, Ordering::AcqRel)
                + 1
        }
    }
    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        unsafe {
            (*this.cast::<FakeHandler>())
                .refs
                .fetch_sub(1, Ordering::AcqRel)
                - 1
        }
    }
    unsafe extern "system" fn fake_dirty(this: *mut c_void, value: u8) -> TResult {
        unsafe {
            if value != 0 {
                (*this.cast::<FakeHandler>())
                    .dirty
                    .fetch_add(1, Ordering::AcqRel);
            }
        }
        K_RESULT_OK
    }
    static FAKE_HANDLER_VTBL: Handler2Vtbl = Handler2Vtbl {
        base: UnknownVtbl {
            query: fake_query,
            add: fake_add,
            release: fake_release,
        },
        set_dirty: fake_dirty,
    };

    /// **`setDirty` 必须早于 `Undo_EndBlock2`**（第五轮 P2）。
    ///
    /// 【为什么这条必须存在】宿主在**关块那一刻**决定要不要把本插件的组件状态写进
    /// 撤销点，而"要不要"取决于我们有没有声明脏（`IComponentHandler2::setDirty`）。
    /// 旧实现把 `setDirty` 留在 20 ms 心跳里，块却是同步关的 —— "先关块、后标脏"
    /// 于是成了常态，撤销点里因此没有我们的状态：Ctrl+Z 之后参数线纹丝不动。
    ///
    /// 【为什么在关块回调里断言】那正是宿主读取"脏没脏"的时刻。断言放在别处只能
    /// 证明"两次调用都发生了"，证明不了顺序 —— 而顺序就是全部。
    ///
    /// 【为什么这里**不再**手动 `flush_dirty`】第五轮那条用例在测试体里手动冲刷了
    /// 一次，于是它证明的是"如果调用了 flush，顺序是对的"，而不是"生产路径会调用
    /// flush"。而生产路径上**没有任何一处**会在关块之前冲刷（`end_undo_group` 那次
    /// 冲刷发生在块还开着的时候，真正的关块在回执线程上）—— 现场 19 分钟 0 次
    /// `setDirty` 就是这么来的。现在冲刷被写进唯一的关块出口，这条用例因此不再需要
    /// 手动调它：少了那一步，它就必须失败。
    #[test]
    fn set_dirty_is_flushed_before_the_block_closes() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = std::sync::Arc::new(fixture.client());
        let undo = crate::host::undo::HostUndo::default();
        let handler = Box::new(FakeHandler {
            vtbl: &FAKE_HANDLER_VTBL,
            refs: AtomicU32::new(1),
            dirty: AtomicU32::new(0),
        });
        let pointer = (&*handler as *const FakeHandler) as *mut c_void;
        // 【必须登记进心跳表】`HostUndo::close_block` 冲刷的是 `live_links()`；
        // 标记与冲刷取自同一张表正是本轮的修复，不登记就测不到生产路径。
        let link = std::sync::Arc::new(EditorLink::default());
        link.register_heartbeat();
        // SAFETY: pointer 指向本测试构造的 FakeHandler，本次调用期间存活。
        unsafe { link.set_component_handler(pointer) }.unwrap();

        undo.begin_group("view");
        undo.begin_request("view", 1, true, false, &host, &|| true)
            .unwrap();
        link.mark_dirty();
        // 关块回调里读同一个计数器：闭包要求 'static，因此传地址而不是引用。
        let dirty_address = (&handler.dirty as *const AtomicU32) as usize;
        *fixture.hook.borrow_mut() = Some((
            "undo-end".into(),
            Box::new(move || {
                // SAFETY: 计数器属于本测试的 `handler`，它在 `end_group` 返回前一直存活。
                let dirty = unsafe { &*(dirty_address as *const AtomicU32) };
                assert!(
                    dirty.load(Ordering::Acquire) >= 1,
                    "宿主关块时我们还没声明脏 —— 撤销点里不会有我们的状态"
                );
            }),
        ));
        undo.finish_request("view", 1);
        undo.end_group("view");
        assert_eq!(handler.dirty.load(Ordering::Acquire), 1);
        assert!(
            fixture.calls().contains(&"undo-end".to_string()),
            "块必须真的关过，否则这条断言什么也没证明"
        );
        // SAFETY: null 是显式清除路径。
        let _ = unsafe { link.set_component_handler(std::ptr::null_mut()) };
    }

    /// **回归：非宿主线程关块时，冲刷发生在宿主线程排空队列的那一刻。**
    ///
    /// 【为什么必须单独钉住】`Undo_EndBlock2` 只能在宿主线程调用，而块实际上是在
    /// **回执线程**上关的（最后一笔请求回来时）。`HostUndoBlock::drop` 会把结束请求
    /// 排进队列 —— 如果只在 `close_block` 的宿主线程分支里冲刷，这条路径上的撤销点
    /// 就永远不会带上我们的状态，而它正是生产里最常见的那条。
    #[test]
    fn closing_a_block_off_the_host_thread_flushes_when_the_queue_drains() {
        let fixture = crate::host::reaper::MockHost::new();
        fixture.enable_writer();
        let host = std::sync::Arc::new(fixture.client());
        let undo = std::sync::Arc::new(crate::host::undo::HostUndo::default());
        let handler = Box::new(FakeHandler {
            vtbl: &FAKE_HANDLER_VTBL,
            refs: AtomicU32::new(1),
            dirty: AtomicU32::new(0),
        });
        let pointer = (&*handler as *const FakeHandler) as *mut c_void;
        let link = std::sync::Arc::new(EditorLink::default());
        link.register_heartbeat();
        // SAFETY: pointer 指向本测试构造的 FakeHandler，本次调用期间存活。
        unsafe { link.set_component_handler(pointer) }.unwrap();

        undo.begin_group("view");
        undo.begin_request("view", 1, true, false, &host, &|| true)
            .unwrap();
        link.mark_dirty();
        // 在**别的线程**上关块：`Undo_EndBlock2` 只能在宿主线程调用，于是块进队列。
        let worker = undo.clone();
        std::thread::spawn(move || {
            worker.finish_request("view", 1);
            worker.end_group("view");
        })
        .join()
        .unwrap();
        assert!(
            !fixture.calls().contains(&"undo-end".to_string()),
            "非宿主线程上不得就地关块"
        );

        // 宿主线程排空队列：**先标脏、再关块**。断言写在关块回调里，因为那正是
        // 宿主读取"脏没脏"的时刻。
        let dirty_address = (&handler.dirty as *const AtomicU32) as usize;
        *fixture.hook.borrow_mut() = Some((
            "undo-end".into(),
            Box::new(move || {
                // SAFETY: 计数器属于本测试的 `handler`，它在 `drain_undo_ends` 返回前存活。
                let dirty = unsafe { &*(dirty_address as *const AtomicU32) };
                assert!(
                    dirty.load(Ordering::Acquire) >= 1,
                    "宿主关块时我们还没声明脏 —— 这个撤销点里不会有我们的状态"
                );
            }),
        ));
        host.drain_undo_ends();
        assert_eq!(handler.dirty.load(Ordering::Acquire), 1);
        assert!(
            fixture.calls().contains(&"undo-end".to_string()),
            "队列必须真的被排空，否则这条断言什么也没证明"
        );
        // SAFETY: null 是显式清除路径。
        let _ = unsafe { link.set_component_handler(std::ptr::null_mut()) };
    }

    /// **回归：冲刷覆盖**每一条**脏链路，而不是"恰好那条"。**
    ///
    /// 【为什么】标记与冲刷曾经是两份名单（`view.route` 与 `live_links()`）。只要它们
    /// 还能分叉，"标记了却没人冲"就会以偶发撤销失效的形式回来。
    #[test]
    fn flushing_every_dirty_link_covers_all_of_them() {
        let handler_a = Box::new(FakeHandler {
            vtbl: &FAKE_HANDLER_VTBL,
            refs: AtomicU32::new(1),
            dirty: AtomicU32::new(0),
        });
        let handler_b = Box::new(FakeHandler {
            vtbl: &FAKE_HANDLER_VTBL,
            refs: AtomicU32::new(1),
            dirty: AtomicU32::new(0),
        });
        let link_a = std::sync::Arc::new(EditorLink::default());
        let link_b = std::sync::Arc::new(EditorLink::default());
        link_a.register_heartbeat();
        link_b.register_heartbeat();
        // SAFETY: 两个指针分别指向本测试构造的 FakeHandler，调用期间存活。
        unsafe {
            link_a
                .set_component_handler((&*handler_a as *const FakeHandler) as *mut c_void)
                .unwrap();
            link_b
                .set_component_handler((&*handler_b as *const FakeHandler) as *mut c_void)
                .unwrap();
        }
        link_a.mark_dirty();
        link_b.mark_dirty();
        let (flushed, links) = flush_all_dirty();
        assert!(links >= 2, "表里至少该有本用例登记的两条链路：{links}");
        assert!(flushed >= 2, "两条脏链路都必须被冲刷：{flushed}/{links}");
        assert_eq!(handler_a.dirty.load(Ordering::Acquire), 1);
        assert_eq!(handler_b.dirty.load(Ordering::Acquire), 1);
        // 幂等：再冲一次什么都不该发生。
        assert!(!link_a.flush_dirty() && !link_b.flush_dirty());
        // SAFETY: null 是显式清除路径。
        let _ = unsafe { link_a.set_component_handler(std::ptr::null_mut()) };
        let _ = unsafe { link_b.set_component_handler(std::ptr::null_mut()) };
    }

    /// handler查询/引用/dirty调用必须都发生在显式UI flush阶段，清理不泄漏宿主引用。
    #[test]
    fn component_handler_dirty_bridge_retains_and_flushes_on_ui_boundary() {
        let handler = Box::new(FakeHandler {
            vtbl: &FAKE_HANDLER_VTBL,
            refs: AtomicU32::new(1),
            dirty: AtomicU32::new(0),
        });
        let pointer = (&*handler as *const FakeHandler) as *mut c_void;
        let link = EditorLink::default();
        // SAFETY: pointer 指向本测试构造的 FakeHandler，本次调用期间存活。
        unsafe { link.set_component_handler(pointer) }.unwrap();
        link.mark_dirty();
        assert_eq!(handler.dirty.load(Ordering::Acquire), 0);
        link.flush_dirty();
        assert_eq!(handler.dirty.load(Ordering::Acquire), 1);
        link.flush_dirty();
        assert_eq!(handler.dirty.load(Ordering::Acquire), 1);
        // SAFETY: null 是显式清除路径。
        let _ = unsafe { link.set_component_handler(std::ptr::null_mut()) };
        assert!(handler.refs.load(Ordering::Acquire) >= 1);
        drop(link);
        drop(handler);
    }
}

#[cfg(test)]
mod heartbeat_leader_tests {
    use super::choose_leader;

    /// 有视图的实例永远优先 —— 它是唯一能真正驱动文档级心跳的那一个。
    #[test]
    fn the_view_attached_owner_wins_over_playback_owners() {
        // 53 个实例：1 个有视图（秩 0），52 个 playback（秩 2）。
        let mut ranks = vec![2u8; 53];
        ranks[37] = 0;
        assert_eq!(choose_leader(&ranks), 37);
    }

    /// 没有视图时退到"非播放"角色（后台加载的工程）。
    #[test]
    fn without_a_view_the_non_playback_role_is_the_fallback() {
        let ranks = [2u8, 1, 2, 2];
        assert_eq!(choose_leader(&ranks), 1);
    }

    /// 同秩取先到者：组内顺序必须稳定，否则每一拍都会换一个领导者。
    #[test]
    fn ties_are_broken_by_the_first_member() {
        let ranks = [2u8, 2, 2];
        assert_eq!(choose_leader(&ranks), 0);
        assert_eq!(choose_leader(&[0u8]), 0);
    }
}
