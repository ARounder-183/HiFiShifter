//! 每个 VST3 entry 的扩展所有权。强引用由 entry builder 保留，不在组件销毁时悬空。
//!
//! # 为什么是一个模块目录
//!
//! 这个模块曾经是**一个 8597 行的文件**：输出仲裁、门控、流几何、捕获输出、宿主绑定、
//! 持久化状态与诊断环挤在一处，改任意一件事都要先在同一份文件里翻几千行。现在按
//! **职责**拆成同目录的子模块，`ExtensionOwner` 与它的常量留在这里。
//!
//! 【移动是逐字的】除每条 item 的可见性与每个文件的说明之外，没有一行被改写：每个
//! `impl ExtensionOwner` 块都由原来那一个块按方法组切开，组内顺序不变。
//!
//! 【可见性为什么是 `pub(super)`】拆分前这些 item 是**本模块私有**的，即可见集合是
//! "`render::extension` 及其后代"。子模块里的 `pub(super)` 表示**同一个集合**，因此
//! 可达性一点没变 —— `dead_code` / `private_interfaces` 报的还是原来那几条，不会因为
//! 搬家而静默消失或凭空出现。原来就写着 `pub(super)`（= `pub(in crate::render)`）的那
//! 一个方法改写成显式路径，因为子模块里的 `pub(super)` 会窄成一层。
//!
//! 【子模块之间怎么互相看得见】每个子模块 `use super::*`：它拿到的是本模块的私有名字
//! （`use` 绑定、`pub(super)` 类型与常量），因为子模块本来就能看见祖先的私有 item。
//! 搬走的代码里 `super::document` 这类写法沿用拆分前的语义（拆分前 `super` 就是
//! `render`），由下面那条 `use super::{document, …}` 维持。

use super::ownership::{region_owners, RegionKey};
use crate::capture::recorder::{
    BlockContext, BlockSplit, PositionSource, ProcessStream, SubBlock, TransportPhase,
};
use crate::sync::MutexExt;
use ara2_bridge::core::{ApiGeneration, AraError};
use ara2_bridge::plugin::{ExtensionBinding, ExtensionRoles};
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, AtomicU8, Ordering,
};
use std::sync::{Arc, Mutex};

// 被搬走的代码沿用了拆分前的 `super::document` 写法（拆分前 `super` 就是 `render`）。
// 这里把用到的兄弟模块重新导出成本模块的名字，让移动保持逐字、可逐 token 核对。
use super::{document, input, ownership, preparation, transport};

mod ara;
mod binding;
mod binding_retry;
mod capture;
mod declick;
mod diagnostics;
mod host_clock;
mod host_link;
mod lifecycle;
mod playback;
mod processing_pass;
mod render_block;
mod restore;
mod roles;
mod session;
mod stream;
mod timebase;
mod trace;
mod transport_session;
mod types;

// 值类型与诊断环的读数在本模块名下重新导出：子模块与测试模块都按裸名引用它们。
use binding_retry::*;
use processing_pass::*;
use restore::*;
use stream::*;
use trace::*;
use types::*;

// 这些类型本来就是 `pub(crate)`（别的模块按 `render::extension::X` 引用），搬家后
// 必须在本模块名下重新导出，否则它们的可见面会静默窄一层。
pub use render_block::RenderOutcome;
// BlockEvidence / InstanceMode 进了壳的 process/测试 API 面（capture_observe /
// render_block 的签名与音频边界测试），随方法一起 pub。
pub(crate) use types::{
    classify_host_audio, CaptureOutput, CaptureStage, HostAudioFacts, HostAudioReading,
    HostAudioState, HostAudioStatus, RestoreIdentityVerdict, ScopeSource, SnapshotSource,
};
pub use types::{BlockEvidence, InstanceMode};
pub(crate) use types::{RepeatRenderGate, RepeatVerdict};
// 只有测试会数这个上界（`bound_tests` 用它把"缺源的轮次"跑满一整轮闸）。
#[cfg(test)]
pub(crate) use types::REPEAT_RENDER_LIMIT;

/// 原生接口与只读元数据属于真实组件，缓存不跨其文档/分配/host变更复用。
#[derive(Default)]
pub struct ExtensionOwner {
    pub(crate) startup: crate::startup::StartupTrace,
    binding: Mutex<Option<ExtensionBinding>>,
    /// 已退役的扩展实例存储。
    ///
    /// 【为什么不能立刻 drop】宿主可能仍持有上一份文档的
    /// `ARAPlugInExtensionInstance*`，并在同一次 bind 回调之后补发最后几次
    /// `removePlaybackRegion`。立刻释放是 use-after-free；把它们留到组件销毁
    /// （`ExtensionOwner` 析构）再统一释放，代价是"一个处理器一生绑定过的文档数"
    /// 条额外存储，上界极小。
    retired: Mutex<Vec<ExtensionBinding>>,
    /// 宿主在入口自报的身份：`(名字, 版本)`。
    ///
    /// 【为什么需要插件侧一份副本】VST3 的宿主身份来自 `IHostApplication`（原生适配器
    /// 与进程级探针各一份）；CLAP 没有那个接口，但它的 `clap_host_t` 里就带着宿主自称
    /// 的名字与版本。两者都只是**诊断事实**，所以收进同一个只读槽位，读者只有一条路径
    /// （见 `ExtensionOwner::host_app_name`）—— 谁先有就用谁，绝不按宿主名分支。
    host_self_report: Mutex<Option<(String, String)>>,
    /// 最近一次 bind 的目标文档 id（仅诊断；`0` = 从未绑定）。
    ///
    /// 【为什么不用 `document` 反查】文档关闭后 `document` 被清空，而诊断需要
    /// 回答"上一次绑的是谁、这次绑的是谁"。
    bound_document_id: AtomicU64,
    document: Mutex<Option<std::sync::Weak<super::document::DocumentSession>>>,
    /// 本实例**曾经**成功绑定过 ARA 文档（一旦置真永不回落）。
    ///
    /// 【为什么需要它】`document` 字段同时表达两种完全不同的处境：`None` 既可能是
    /// "宿主从未绑定"（Cubase 实测：从不查询 ARA 入口点），也可能是"绑定过、文档已
    /// 销毁"。两者此前共用一句 "document closed"，前端据此提示"关闭并重新打开插件
    /// 窗口"—— 而前者重开一万次也一样。用一个单调标志把两者分开，让错误措辞说实话。
    ///
    /// 【为什么单调不回落】绑定过又关闭就是**真的**关闭了；重置它会让措辞静默退化回
    /// 那句误导性的提示。`document_closed()` 因此刻意不清它。
    bound_once: std::sync::atomic::AtomicBool,
    assignments: Mutex<HashMap<i32, Vec<RegionKey>>>,
    sequences: Mutex<HashMap<i32, Vec<u64>>>,
    /// **本实例** assignment 的版本：只有本实例的 assignment 观察器会推进它。
    ///
    /// 【为什么不能复用 `DocumentSession::scope_revision`】那个计数器是**文档级**的，
    /// 而"这份渲染输入该不该重算"是**实例级**的问题。REAPER 会为一个 ARA 文档上的
    /// 每个 playback region 各建一个实例；文档级计数器于是把 52 个互不相干的实例
    /// 绑成一根绳子 —— 任何一个实例的分配抖动（宿主在一次编辑里会重发很多遍）都让
    /// 其余实例的 `PreparedVersion` 失配，它们各自重跑一整次合成，而输入逐字节相同。
    ///
    /// 【为什么它同时是授权判据】`host_query_authorized` 要回答的是"我这一轮的枚举
    /// 授权还有效吗"。旧实现比较文档级 `scope_revision`，于是**另一个实例**的分配
    /// 变化会撤销本实例正在进行的宿主枚举 ⇒ `read_take` 全部读不出 ⇒ 清清单空表 ⇒
    /// panic（见 `ui_inventory` 的空表守卫）。实例级的版本天然没有这条连带。
    ///
    /// 【为什么是原子而不是锁下字段】它在音频线程邻近的路径（`prepare` 的早退判据、
    /// 授权检查）上被读到，而写入点只有一个（观察器），频率是"宿主重发分配"。
    assignment_revision: AtomicU64,
    role: AtomicI32,
    roles: AtomicI32,
    /// 本实例的运行形态（[`InstanceMode`] 的 `raw()`）。
    ///
    /// 【为什么是原子而不是锁下的字段】`audio_process_inner` 在**音频线程**上每块都要
    /// 问一次"要不要走捕获通路"，那里不能取锁。而写入点只有两个（ARA 绑定成功、
    /// 绑定窗口关闭），频率是"每次会话一次"，所以原子读写绰绰有余。
    ///
    /// 【为什么单调（只前进、不回落）】两个取值都是**关于过去**的事实：
    /// "宿主绑过我们"与"宿主过了宽限期仍未绑"。它们不会因为后来的事件变成假的。
    /// 唯一的例外是宿主违反 ARA 契约、在 `setActive` 之后才绑定 —— 那时写入点会
    /// 覆盖成 `Ara`，而 `Ara` 本来就该赢（`signal_source` 也先查实时绑定）。
    binding_mode: AtomicI32,
    /// ARA 绑定发生后，需要给已经打开的视图补发一次 bootstrap。
    ///
    /// 【为什么需要】窗口可能在绑定之前打开，那时 `hostKind` 只能报
    /// `ara_only`/`capture`；绑定后能力位与形态都变了，而 bootstrap 是导航前注入的
    /// 静态快照。视图定时器看到这个标记就推一条 `plugin_bootstrap_changed`。
    bootstrap_changed: AtomicBool,
    /// companion 层"已绑定过"被复位重建的次数（诊断）。
    ///
    /// 【为什么值得单独计数】正常宿主一次工程生命周期只复位一次（重开工程的那一刻）。
    /// 持续增长说明宿主在反复重绑，而复位本身要丢弃控制器绑定 —— 那是需要被看见的事实。
    companion_resets: std::sync::atomic::AtomicU64,
    /// 上一次"恢复宿主持久化状态"的结果（`RESTORE_*`）。
    ///
    /// 【为什么需要它】参数/曲线的恢复有两条载体（ARA 存档与 VST3 `setState`），
    /// 而合并失败此前**只写一行 `log::warn!`** —— 用户无法回答"参数到底读回来没有"，
    /// 诊断包里也找不到答案。把结果变成状态之后，界面与诊断包都能说真话。
    restore_status: std::sync::atomic::AtomicU8,
    /// 最近一次恢复失败的真因（有界；成功时清空）。
    restore_error: Mutex<Option<String>>,
    /// 组件通道已经写出过一份**完整**状态（本实例）。
    ///
    /// 【为什么控制器要问它】`IComponent::getState` 与 `IEditController::getState`
    /// 写的是同一份文档：宿主会把两份都放进工程文件，于是同一个 payload 被写了两遍
    /// （真机取证：同一份 251 KB 的 JSON 在 `<VST>` 块里出现两次，SHA-1 相同）。
    /// 控制器侧那份只是 VST3 的兼容性要求，不是第二份数据 —— 组件写完时控制器只回
    /// 一个 1 字节标记，读回来认出它就 no-op。
    ///
    /// 【为什么放在 owner 上而不是控制器自己】标记必须属于**实例**。放在进程全局
    /// 会让"工程 A 刚存过"变成"工程 B 的控制器也不用写"，而那是两个实例、两份工程。
    component_state_saved: std::sync::atomic::AtomicBool,
    /// 恢复载荷仍挂着、但还没到可合并时机的可读原因（成功/失败时清空）。
    ///
    /// 【为什么需要它】`host timeline unavailable` 这类"文档还没就绪"不是失败；
    /// 把它报成 failed 会让用户在正常重开过程中看到一条误导性的终态。这里把
    /// "在等什么"单独记下来，UI 报 `restore_pending`，诊断包能回答"卡在哪一步"。
    restore_pending_reason: Mutex<Option<String>>,
    /// 成功合并过一次持久化状态的次数（诊断）。
    restore_applied_generation: std::sync::atomic::AtomicU64,
    /// **文档上是否有别的实例持有 `PLAYBACK_RENDERER` 角色**。
    ///
    /// 【为什么需要这个原子量】`is_editor_only()` 要在**音频线程**上无锁求值
    /// （`vst3.rs::audio_process`），因而不可能现场去查文档（那要取锁）。而"文档上还有没有
    /// 别的 playback 实例"是**文档级**事实，由 [`super::document::DocumentSession`]
    /// 在每次绑定/分配变化时算一次并推送到这里；变化频率是"用户增删插件实例"，
    /// 不是音频帧率。
    ///
    /// 【为什么这解决了 Cubase 的"编辑不改变声音"】实测 Cubase 15 只给插件**一个**
    /// 实例、角色是 `[editor, view]`（日志 `playback ownership: 1 live renderer
    /// instance(s) but NONE holds the playback role`），于是 `process` 全部走
    /// `pass_through` —— 用户听到的永远是宿主原声，再正确的编辑也听不出来。
    /// 有了这个读数就能区分两种在文档级**不同形**的形态：
    ///
    ///   * REAPER：编辑器实例 + 播放实例并存 ⇒ 本实例 `playback_covered = true` ⇒ 继续透传
    ///     （`vst3/audio_boundary_tests` 的既有契约不变）；
    ///
    ///   * Cubase 单实例：没有任何实例持 playback ⇒ `false` ⇒ 该实例接管渲染。
    playback_covered: std::sync::atomic::AtomicBool,
    /// 文档关闭后重绑到另一份文档的次数（诊断）。
    ///
    /// 【为什么必须是计数】"重开工程复用同一实例"正是用户报的
    /// "只有删掉插件再添加才好"的机制。计数让诊断包能回答"发生过几次重绑"，
    /// 也用来验证 T6 真的接上了（不重绑时永远是 0）。
    rebind_generation: std::sync::atomic::AtomicU64,
    /// 文档级"没有任何实例持 playback 角色"时被提升为渲染者的次数（诊断）。
    ///
    /// 【为什么必须是计数】这是"宿主没有给我们 playback renderer"的现场证据，
    /// 而它每次都只打一条限流的 WARN。计数让诊断包能回答"发生过几次"，
    /// 也用来验证 T11 的提升真的发生了。
    promoted_to_renderer: std::sync::atomic::AtomicU64,
    closed: std::sync::atomic::AtomicBool,
    writer_id: AtomicU64,
    /// 当前编辑后端；`None` ⇒ 尚未绑定任何原生扩展（与 `HostBackend::AraOnly` 不同：
    /// 后者是"宿主明确只给 ARA"，前者是"还没接上"）。
    ///
    /// 【为什么字段不是具体类型 `Arc<NativeHost>`】通用层（本文件）不该按 REAPER 类型
    /// 书写。存 [`crate::host::adapter::HostBackend`] 之后，任何需要原生扩展的调用点都
    /// 必须显式 `reaper()` 并处理 `None` —— REAPER 依赖变成**可见且可能力门控**的一步，
    /// 而不是一个默认就在的具体类型。
    host: Mutex<Option<crate::host::adapter::HostBackend>>,
    host_geometry: Mutex<Option<CachedHostGeometry>>,
    /// region → 宿主 item 的绑定证据与退避（WP-9）。
    ///
    /// 【为什么在实例上而不是文档上】退避回答的是"我这一轮要不要再发一次宿主枚举"。
    /// REAPER 一个 region 一个实例，文档级计数器会把 53 个互不相干的实例绑成一根
    /// 绳子：任何一个的失败让全部一起停摆（与 assignment_revision 同一条纪律）。
    binding_retry: Mutex<BindingRetry>,
    /// 每个真实单region播放实例的有效mute；process仅读原子，不查询宿主或清修音参数。
    host_item_muted: std::sync::atomic::AtomicBool,
    /// 宿主此刻是否把本实例的音频放进了信号链（[crate::host::reaper::FxBypass] 的编码）。
    ///
    /// 【为什么是原子】`prepare` 可能由会话 actor、模型线程、UI 定时器任一处触发，而它要
    /// 在这一句上决定"要不要花几秒做神经合成"。为读一个三态量取锁毫无必要。
    ///
    /// 【为什么默认 0（未知）】未知必须等于改动前的行为：照常渲染。默认成"已旁通"会让
    /// 所有不支持这一读数的宿主（Cubase / Studio One / 任何非 REAPER 宿主）静音。
    ///
    /// 【为什么翻转时还要让渲染输入失效】旁通解除的那一刻宿主会立刻来取音频；快照若还
    /// 停在旁通期间那一版（或根本没算过），用户会先听到一段旧声音。失效由
    /// [Self::sample_host_bypass] 在**同一处**完成，两个方向才不会各自漂移。
    ///
    /// 【为什么这里只存"确定"的读数】读失败（超时 / 找不到这个 FX）不是结论。把失败
    /// 写成 `Unknown` 会让"用户已经旁通"这件事凭空消失 —— 下一次渲染门重新打开，
    /// 用户看到的就是"旁通了还在渲染"。失败时保留上一次的结论，作废与否由时间戳
    /// （`host_bypass_verdict_ms`）与 [Self::fresh_host_bypass] 决定。
    host_bypass: AtomicU8,
    /// 上一次**确定**读到旁通结论的时刻（毫秒，进程启动起算；`0` = 从未）。
    ///
    /// 【为什么要时间戳而不是布尔】"读到过"与"还作数"是两件事：宿主换轨、切工程、
    /// 卸载 FX 之后，旧读数必须**弃权**而不是继续说话（见
    /// [Self::fresh_host_bypass]）。
    host_bypass_verdict_ms: AtomicU64,
    /// 上一次**尝试**采样旁通读数的时刻（毫秒；`0` = 从未）。
    ///
    /// 【为什么单独限流】几何/清单枚举在结构性失败时会退避到 4 秒一次，而"用户按了
    /// 旁通"必须在一次 UI tick 的量级内被看见：否则旁通之后插件还会再算一整次合成。
    host_bypass_sample_ms: AtomicU64,
    /// 测试用：把旁通读数**做旧**多少毫秒（`0` = 不做旧）。
    ///
    /// 【为什么不能直接把时间戳往前挪】时间戳是"进程启动以来的毫秒数"，它不可能比
    /// 进程启动更早 —— 于是在刚启动的测试进程里"做旧 60 秒"会饱和成"刚刚采过"，
    /// 用例会以"过期读数居然还在投票"的假失败告终。用一个独立的偏移量模拟时间流逝，
    /// 才真的在测那个判据。
    #[cfg(test)]
    bypass_age_override_ms: AtomicU64,
    /// 宿主在 `setupProcessing` 声明的采样率（Hz；`0` = 尚未声明）。
    ///
    /// 【为什么必须记下来】`process` 此前用 `ProcessContext::sample_rate` 选快照，且只认
    /// 44.1/48k，其余一律 `kResultFalse` —— 而 `setupProcessing` 已接受 44.1..192k。两者
    /// 不一致时（96k 宿主、或宿主在两处报出不同率）音频线程会持续返回错误码，用户听到
    /// 静音甚至被踢出链路。改按 `setupProcessing` 的权威率选快照，非原生率交给
    /// `PlaybackSnapshot::copy_block` 线性重采样（与 `setupProcessing` 的声明一致）。
    setup_sample_rate: AtomicI32,
    /// 宿主在 `setBusArrangements` 协商出的扬声器编排（`kMono` = 1 / `kStereo` = 3）。
    ///
    /// 【为什么必须记下来】`setBusArrangements` 接受 mono，但 `getBusArrangement` 此前
    /// **无条件**回 `kStereo` —— 对宿主撒谎。宿主据此重新协商或按错误声道数组织缓冲，
    /// 单声道轨（人声轨极常见）上表现为编排反复或静音。默认 `kStereo`。
    bus_arrangement: AtomicU64,
    prepared: Mutex<Option<PreparedVersion>>,
    /// 当前这份已发布的快照**确实存在**（发布成功置真，输入真的被收回时清假）。
    ///
    /// 【为什么它不能与 `prepared` 合成一个事实】`prepared` 回答"这份快照对应哪一版
    /// 输入"，而这个布尔回答"它还在不在"。两个问题的写者不同：前者只由发布成功推进，
    /// 后者在 `revoke_snapshots` / 停止编辑 / 重绑时被清掉。合成一个字段时，
    /// "输入被临时收回"与"内容变了"就再也分不开 —— 而它们的处置相反：前者要求重算，
    /// 后者只要求重新读一次快照。
    ///
    /// 【为什么不是从 `snapshot.is_ready()` 派生】那个读数回答的是"原子指针是不是空"，
    /// 而它会被 `clear()`（真正的输入损失）与"这个实例从此不再渲染"两条完全不同的
    /// 路径同时改写。`is_ready()` 仍然是**发布前**的必要条件（空指针发布没有意义），
    /// 但它不能单独充当"这一版已经算过了"的判据 —— 见 `prepare_job` 的版本闸。
    published_once: AtomicBool,
    /// 连续多少次"保存请求到达时宿主图还没就绪"。
    ///
    /// 【为什么要计数而不是每条都报】FX 创建时宿主先 `getState` 再 `setActive`，于是
    /// 每一次正常加载都会命中一次"图还没就绪"。把它写成 WARN，现场 81 条正常路径的
    /// 噪声会把真正的 WARN 淹掉。
    ///
    /// 【为什么仍然要有一条 WARN】连续命中说明宿主**根本没有**把图交给我们（或我们一直
    /// 没收敛），那时用户每次保存拿到的都是上一份快照 —— 那是需要人看一眼的结论。
    save_before_ready: AtomicU32,
    /// 连续多少次"这一轮不算"（见 `ExtensionOwner::defer_round`）。
    ///
    /// 【为什么要计数】单行 `deferred` 与"永久停摆"在日志里同形：都只有一句"这一轮
    /// 没算"。连续计数**单调增长**而没有后续的 `published` 才是停摆的证据；计数每次
    /// 回到 0 说明每一轮都被重排并真的跑完了 —— 那是"慢"而不是"死"。
    ///
    /// 【为什么在实例上】"这一轮不算"是**逐实例**的事实（版本、分配、快照都是本实例
    /// 的），文档级计数会把一个实例的永久停摆平均掉。
    defer_streak: AtomicU32,
    /// 上一轮 Deferred 的原因：连续同一原因才升级为 WARN（WP-7）。
    defer_reason: Mutex<Option<&'static str>>,
    /// 文档最近一次收口的代次（由 [`super::document::DocumentSession::publish_generation`]
    /// 写入）。`fetch_max` 语义：中间漏掉几代不影响结论，只影响"少刷一次"。
    pending_generation: AtomicU64,
    /// 本实例已经把宿主几何/旁通/装配刷到哪一代。
    ///
    /// 【为什么两个原子量而不是一个布尔】布尔只能表达"脏了"，而"我已经刷到第几代"
    /// 才能在"刷新期间又来了一代"时给出正确结论 —— 与 `presentation_revision` 同一
    /// 条纪律。
    refreshed_generation: AtomicU64,
    /// 上一次**决策**看到的版本（无论那一轮有没有渲染成功）。
    ///
    /// 【为什么与 prepared 分开】prepared 回答"现在这份快照对应哪一版输入"，
    /// 只在发布成功后推进；而"这一轮为什么又渲染了"问的是**决策**之间的差分。
    /// 把两者混成一个字段时，被 supersede 的一轮不会推进任何东西，下一轮看到
    /// 的仍是旧版本，deciding 永远说"变了"——真实编辑与重试长得一模一样。
    last_decision: Mutex<Option<PreparedVersion>>,
    /// 同一版本重复渲染的闸（I8）。
    ///
    /// 【为什么放在实例上】自激是**逐实例**的：REAPER 一个 region 一个实例，某个实例
    /// 的输入抖动不该让别的实例停摆。而"同一版本反复渲染"这个判据只对本实例有意义 ——
    /// 每个实例的 `PreparedVersion` 分量各不相同。
    repeat_gate: Mutex<RepeatRenderGate>,
    /// 测试专用：`prepare()` 真正进入重排的次数。
    ///
    /// 【为什么需要它】"渲染输入失效必须通知**全部** owner"这条不变量，在单实例下
    /// 无法与"只通知自己"区分（`self` 恰好就是播放实例）。只有让编辑实例触发、断言
    /// 播放实例被通知，才能锁住回归。计数在 `prepare()` 的 `renders_playback()` 之后
    /// 自增 —— 那正是此前漏掉播放实例的位置。
    #[cfg(test)]
    prepare_requests: AtomicU64,
    pub snapshots: [super::snapshot::SnapshotPublisher; 2],
    /// MIDI 试听调度（只读；音频线程无锁读取）。由后台准备阶段按时间线重建。
    pub midi_preview: arc_swap::ArcSwap<hifishifter_kernel::midi_preview::MidiPreviewSchedule>,
    /// 活动 Capture take 的**未处理** PCM，与处理结果同形（一份 `PlaybackSnapshot`）。
    ///
    /// 【为什么需要它】处理结果要经过神经合成（数秒），而"录完就想听到东西"是用户的
    /// 最低预期。有了这一份，输出通路的兜底顺序就是"处理后 → 原始 → 区间外直通"，
    /// 于是**任何**中间状态下都有声音；"静音"于是只剩"确实没有素材"这一个含义。
    ///
    /// 【为什么与 `snapshots` 分开而不是塞进去】两者更新节奏不同：处理结果随曲线编辑
    /// 重发，原始磁带只在 take 变化时重发。合成失败或还没完成时这一份仍然有效。
    pub raw_tape: super::snapshot::SnapshotPublisher,
    /// 本块输出源的稳定 token（种类 + 快照代次）；音频线程据此识别源切换。
    ///
    /// 【为什么按流分开】prefetch 与 realtime 的块会交替到达；共用一个 token 会让
    /// prefetch 的块改写 realtime 流看到的"上一块源"，于是实时流在**没有真正切换**
    /// 的时刻做一次淡化（或反过来漏掉真正的切换）。与 `declick` 同一粒度。
    output_token: [AtomicU64; 3],
    /// 每条进程流的输出接缝状态。
    declick: [OutputDeclickState; 3],
    /// 【B0】输出接缝的块账本：音频线程只写原子量，UI 线程读它打印 `[click]`。
    ///
    /// 【为什么它是账本而不是计数器】"咔"的五个可能机理（假静音、空回退、线性交叉
    /// 淡化、首块原样输出、位置跳变）只能靠**同一块上的多个读数**互相区分。只数
    /// "发生过几次"的计数器永远回答不了"这一次是哪一种"。
    click: crate::render::click::ClickLedger,
    /// `[click]` 读数的合并器（非实时线程用）。
    ///
    /// 【为什么状态留在这里】合并窗口必须**跨**定时器触发存在：一次 30 秒的渲染有
    /// 200 多条读数，只有把它们按（类别 × 归因）攒进同一个窗口，输出才会是几行而
    /// 不是几百行（见 `capture::log_click_report`）。
    click_readout: Mutex<capture::ClickReadout>,
    /// 【B0】本块分层拷贝的覆盖读数（音频线程写，`apply_output_declick` 读走）。
    ///
    /// 【为什么按流分开】prefetch 与 realtime 交替到达；共用一格会让一条流的
    /// "未覆盖帧数"被另一条流当成自己的。
    layered_probe: [LayeredProbeCell; 3],
    /// 已发布处理结果对应的**素材代次**（`0` = 还没发过）。
    ///
    /// 【为什么单独记而不是从 `capture_prepared` 里拆位】那个版本号是
    /// `revision ^ (edit << 32)` 的位运算结果；音频线程要回答的是"已发布的那份是不是
    /// **当前**素材"，一个显式读数比拆位可靠得多（也免得代次增长过 32 位时出错）。
    capture_ready_revision: AtomicU64,
    /// 已发布原始磁带对应的素材代次（`0` = 还没发过）。
    raw_tape_revision: AtomicU64,
    /// 上一次"有素材但没有处理结果"已经警告过的素材代次（`0` = 还没警告过）。
    ///
    /// 【为什么按代次只报一次】这是一个**状态**，不是事件：每 100ms 心跳都写一行
    /// 日志会把日志刷满，而按代次去重之后，一次真正的卡死只会留下一条可检索的记录，
    /// 合成成功后自然不再出现。
    pending_reported_revision: AtomicU64,
    /// 每条进程流自己的块几何。**绝不跨流比较**。
    ///
    /// 【为什么必须分开】SDK 允许 `kRealtime` 与 `kPrefetch` 交替调用同一实例
    /// （`ivstaudioprocessor.h:138-143`）。共用一份 `last_block_start` 时，prefetch
    /// 的位置移动会让实时流的“同一块重复”被误判成“在前进”，门控于是反复放行同一
    /// 小段（用户听到的“开头 0.7 秒反复播放”）；捕获的 `expected_next` 同样会被
    /// 两条流撕成每块一段。
    streams: [StreamGeometry; 3],
    /// 仅实时流的最近一次推进结论（兼容旧测试与诊断；ARA 实例恒为假）。
    realtime_flow: AtomicBool,
    /// 实时流上一次**实际写出内容**的区间；用于抑制停播光标处的同区间重复。
    rt_last_emitted_start: AtomicI64,
    /// 【T3】实时流上一次**实际读快照**的位置（用于发现读游标跳变）。
    rt_last_read_position: AtomicI64,
    /// 【T3】上一次实际读的**帧数**：判据必须拿"上一块起点 + 它的帧数"当预期续接，
    /// 否则任何正常推进都会被算成跳变（那是"每块都直通"的成因）。
    rt_last_read_frames: AtomicU32,
    /// 本块要求做一次**强制**接缝淡化（同一源内部的读位置跳变）。
    force_declick: [AtomicBool; 3],
    /// 上一次实际写出内容时所在的 **pass 序号**（`StreamGeometry::pass`）。
    ///
    /// 【为什么需要它】`read_position_jump` 的判据是"本块起点 != 上一块起点 + 上一块
    /// 帧数"。跨 pass 时那个差值必然巨大（一次起播/回退），但**那不是读游标跳变**：
    /// pass 边界本来就要重新开始，而上一块输出的尾巴属于**另一个位置**的内容。拿它
    /// 做交叉淡化等于把两段不相干的信号叠在一起 —— 反而制造了一次咔。
    rt_last_read_pass: AtomicU64,
    rt_last_emitted_frames: AtomicU32,
    rt_last_emitted_valid: AtomicBool,
    /// 每条进程流的上一块 `kRecording` 位（用于上升沿覆盖写）。
    stream_recording: [AtomicBool; 3],
    /// 块级诊断计数：收到的块、`kPlaying` 块、位置推进但未置播放位的块、被门控清掉的块。
    blocks_seen: AtomicU64,
    blocks_playing: AtomicU64,
    blocks_flow_without_playing: AtomicU64,
    gate_cleared: AtomicU64,
    /// 门控在**传输正在推进**（`TransportPhase::Rolling`）的块上关掉门的次数。
    ///
    /// 【为什么它必须单独存在】`gate_cleared` 在停播时每块都会涨（那是正确行为：
    /// 停播就该淡出），因此它既不能进读数判据、也不能当缺陷证据。而"位置在走、
    /// 我们却整块写零"是**结构性错误**：它意味着一个会被真的播出来的块被丢掉了。
    /// 位置判据（`emit_allowed`）成立时门必须开，所以这个数应当恒为 0；一旦非零，
    /// 就是又出现了一条"记 bookkeeping 而制造静音"的路径。
    gate_cleared_rolling: AtomicU64,
    /// 首快照的「抢一拍」闸门：成功归零、失败指数退避（见 [`FirstSnapshotGate`]）。
    first_snapshot_gate: Mutex<FirstSnapshotGate>,
    /// 已经有一个**本实例的** `prepare_job` 在跑或待跑（通知合并闸）。
    ///
    /// 【为什么不用 `worker.state().0`】那是**邮箱**的忙闲：它把任何排队者都算进来
    /// （离线一次性准备、测试夹具的手工作业、上一轮的清理）。拿它做合并闸会让一次真实
    /// 的置脏在"别人正在用这个邮箱"时被**静默丢弃**，而那位占位者干完之后不会替我们
    /// 重算。只有自己的作业才算数。
    prepare_inflight: AtomicBool,
    /// 本实例的渲染输入被标记为脏（待重算）。
    ///
    /// 【为什么需要这个读数】「文档级变化只**通知**、不**等待**」是这一轮的核心纪律，
    /// 而它的可观测后果就是这一位：置真 ⇒ 有人会为这一轮重算；一直假 ⇒ 这一轮不必
    /// 重算（版本闸会判「已是最新」）。诊断行与测试都读它。
    render_dirty: AtomicBool,
    /// 最近一次置脏的原因（[`RenderDirtyReason`] 的编码；诊断用）。
    render_dirty_reason: AtomicU8,
    /// 离线 pass 的"首块等待"是否已经花过（每次 `setProcessing(true)` 重置一次）。
    ///
    /// 【为什么需要它】离线渲染线程比实时快一到两个数量级，而离线准备是**异步**的
    /// （`setup_processing` 只排一次、不等待，理由见 `prepare_offline_now`）。于是
    /// 宿主的第一个离线块经常落在"快照还没发布"的窗口里 —— 此前那一块直接写零，
    /// 整份导出从此是静音（用户报障："导出没有声音，重开工程又好了"）。
    /// 离线线程不是实时线程，等几秒是**正确**的代价；等过一次之后不再等，
    /// 避免一个永远不收敛的会话把导出拖死。
    offline_first_block_waited: AtomicBool,
    /// 版本被取代后的重排闸门（见 `prepare_job` 的 `Retry` 分支）。
    ///
    /// 【为什么需要闸门】一次导入会连续触发多条 region 创建/更新，每一条都推进
    /// `document.revision`。没有闸时 `prepare_job` 会"发布成功 → 版本已变 → 重排 →
    /// 又变 → …"一直空转：现场 22:58:08–11 的 6 次 mixdown 与 22:58:56 的 3 次全是
    /// 这条链的脚印，而**一行** `[ara] prepared` 都没有。
    /// 下一次允许重试的单调毫秒（`0` = 没有待重试）。
    ///
    /// 【为什么是"时刻"而不是"次数"】次数回答不了"现在该不该再试一次"，而 20 ms 的
    /// 文档节拍每拍都要问这个问题。存一个到期时刻之后，那一次询问是一次原子读。
    retry_at_ms: AtomicU64,
    /// 当前退避档位（见 [`PREPARE_RETRY_BACKOFF_MS`]）。
    retry_step: AtomicU32,
    /// ARA 实例在快照未就绪时退到 layered（宿主原声兜底）的块数。
    ///
    /// 【为什么必须是诊断】它等于"本该由我们出声、实际让宿主原声顶替"的次数。
    /// T9/T10 修好后这个数应该长期为 0；一旦上升，说明快照清空/合成丢弃又回来了。
    bound_snapshot_fallback: AtomicU64,
    /// 按进程流分开的同一组计数。
    stream_blocks: [AtomicU64; 3],
    stream_playing_blocks: [AtomicU64; 3],
    stream_flow_without_playing: [AtomicU64; 3],
    stream_gate_cleared: [AtomicU64; 3],
    /// 每流的相位计数与位置来源计数（诊断）。
    stream_resting_blocks: [AtomicU64; 3],
    stream_rolling_blocks: [AtomicU64; 3],
    continuous_used: AtomicU64,
    music_used: AtomicU64,
    /// 【I-2】上一次输出仲裁的档位，以及"是否已经记录过"（`0` 是 `Untouched` 的编码，
    /// 不能兼作"从未记录"）。
    rung_previous: AtomicU32,
    rung_valid: AtomicBool,
    /// 档位切换的总次数 / 最近一次切换的两端 / 本次 pass 内的切换次数。
    rung_switches: AtomicU64,
    rung_last_from: AtomicU32,
    rung_last_to: AtomicU32,
    pass_switches: AtomicU64,
    /// 【I-2】本 pass 锁定的内容源（`0` = 未锁定）。
    ///
    /// 【为什么必须锁存】旧实现每块都重新仲裁，于是 `Raw → Processed` 可以发生在
    /// **音乐中途** —— 一次换源就是一次咔，而它恰好出现在"刚录完、后台合成刚好跑完"
    /// 的那一刻，也就是用户起播后的 0.4–0.7 s。锁存之后，一次播放只有一个内容源，
    /// 换源只可能发生在 pass 边界（那时本来就要重新开始）。
    rung_locked: AtomicU8,
    /// 锁存所属的 pass 序号（与 `StreamGeometry::pass` 同一口径）。
    rung_pass: AtomicU64,
    /// 锁存所属的捕获世代 / take 世代（问题 3：跨会话旧档位不得继续生效）。
    rung_capture_epoch: AtomicU64,
    rung_take_epoch: AtomicU64,
    position_resyncs: AtomicU64,
    cycle_wraps: AtomicU64,
    cycle_wrap_unknown: AtomicU64,
    cycle_splits: AtomicU64,
    /// 因“同一区间重复”被抑制输出的实时块数。
    /// 【T3】读游标被纠正的次数（pass 边界、宿主纠正记账、流交接）。
    ///
    /// 【为什么必须是诊断】输出侧按块首 `position` 读快照，而捕获侧另有自己的一套
    /// 记账（`expected_next`）。两者出现几帧到几十帧的差时，读游标就会跳一次 ——
    /// 回退=重播已听内容，前进=跳过内容。记下来才能在下一次复现时回答"跳了多少帧"。
    position_corrections: AtomicU64,
    /// 【T3】最近一次纠正的帧差（绝对值）。
    max_correction_frames: AtomicU64,
    /// 【T-S1-6】最近一次发布里，素材**带覆盖信息**的源有几个洞、洞有多少帧。
    ///
    /// 【为什么必须可读】"起播 0.4~0.7 s 一次咔"的直接原因是素材开头有一段我们
    /// 没录到的洞，而那段洞在**处理结果**里一度被当成"我们录到的静音"。把洞的个数
    /// 与总帧数打出来之后，"这里到底有没有洞"不再需要靠耳朵判断 —— 而 `holes=0`
    /// 正是"洞假设不成立、该去查别的原因"的判据。
    tape_holes: AtomicU64,
    tape_hole_frames: AtomicU64,
    /// 上一次打印的素材覆盖读数（去重用）。
    last_tape_diag: Mutex<Option<String>>,
    /// `[capture] pass` / `[capture] clock` 两行的去重指纹（非实时线程用）。
    last_pass_diag: Mutex<Option<String>>,
    last_clock_diag: Mutex<Option<String>>,
    /// 每条流上一次已经报过的「位置倒退」累计数（见 `log_clock_line`）。
    ///
    /// 【为什么必须留一份】倒退是**事件**，不是读数：读数每 100 ms 一行，事件只该在
    /// 计数真的增长的那一拍出现一次。没有这份基线，`rewinds > 0` 会把同一件事每拍
    /// 重报一遍，直到会话结束。
    clock_rewinds_seen: [AtomicU64; 3],
    /// `[capture] ctx` 的去重指纹与上一次打印时刻（非实时线程用）。
    ///
    /// 【为什么带时刻】指纹不含位置（见 `BlockTraceRing::last_context`），而位置才是
    /// 用户真正想看的那一栏 —— 所以形状不变时也要每 `CONTEXT_SUMMARY_MS` 补一行。
    last_ctx_diag: Mutex<Option<(String, std::time::Instant)>>,
    /// 输出写满审计的读数（「高」档；音频线程只写原子）。
    buffer_audit_channels: AtomicU32,
    buffer_audit_frames: AtomicU32,
    buffer_audit_unwritten: AtomicU64,
    /// 因漏写而被清成 0 的非有限样本数（见 `render_block` 的写满审计；音频线程只写原子）。
    ///
    /// 【为什么只记原子不记日志】漏写发生时音频线程正处于最需要省时的场景（多半正是
    /// 那次漏写引发的掉线），此刻去抢日志锁、做文件 I/O 只会放大故障。读数由
    /// `log_buffer_audit` 的周期行带出。
    buffer_audit_scrubbed: AtomicU64,
    /// 因与输入平面共享内存而被跳过的输出平面数（见 `AudioBlock::poison_outputs`）。
    buffer_audit_aliased: AtomicU32,
    /// 本块输入与输出是否是同一份总线（in-place 宿主）。
    buffer_audit_in_place: AtomicBool,
    buffer_audit_active: AtomicBool,
    last_buffer_diag: Mutex<Option<String>>,
    repeats_suppressed: AtomicU64,
    /// 连续多少块被判定为"不该出声"（停播 / 重复区间）。
    ///
    /// 【为什么需要计数而不是逐块判定】逐块判定的后果是：播放中途只要**一块**被
    /// 判成 Resting（一次调度抖动、一次宿主复用同一区间），就会触发一次
    /// `apply_gate_fade_out` —— 那是 64 帧淡到零、下一块再淡回来（约 1.3 ms 的掉零）。
    /// 听感正是"播放过程中随机地咔"。真实停播会**连续**满足判据，所以用"连续两块"
    /// 作为分界：单块抖动继续出声，连续不推进才静音（代价是停播后多 10 ms 声音）。
    gate_resting_run: AtomicU32,
    /// 宿主在 `setupProcessing` 声明的单块上限（`0` = 未声明）。
    max_samples_per_block: AtomicI32,
    /// 音频线程发现值得留证的起播窗口时置位；actor 心跳消费并落一次日志。
    trace_wanted: AtomicBool,
    /// 本次可疑起播窗口是否已经落过日志（避免每 100ms 刷同一段 trace）。
    trace_logged: AtomicBool,
    /// 预分配的块级环形记录（非音频线程初始化；音频线程只写，不分配）。
    block_trace: std::sync::OnceLock<Box<BlockTraceRing>>,
    /// 音频线程发现"有素材、但处理结果不是当前代次"时置位；actor 心跳消费它并
    /// 重新排一次渲染（见 [`Self::capture_stage`]）。
    ///
    /// 【为什么音频线程只置位、不调度】合成要数秒且要取锁/分配，绝不能进音频线程。
    /// 这里只是一次原子写；真正的调度仍由会话 actor 的渲染任务完成 —— 它自带
    /// 在途检查、取消与重试预算，比从音频线程另开一条合成通路安全得多。
    render_wanted: AtomicBool,
    /// 是否已有一个离线准备 worker 在跑（见 `ExtensionOwner::prepare_offline_now`）。
    ///
    /// 【为什么需要它】离线准备从"在宿主回调里同步等"改成"排一次 + 后台收尾"之后，
    /// 宿主会在很短时间内连续调 `setupProcessing` 与 `setProcessing(true)` —— 每次调用
    /// 都起一条线程的话，最坏情况是几十条线程同时抢同一份合成。这里只放行一条。
    offline_prepare_worker: AtomicBool,
    pub(crate) edits: Arc<Mutex<crate::state_channel::EditState>>,
    pending_restore: Mutex<Option<crate::state_channel::EditState>>,
    /// 等待账：起点与签名（见 [`RestoreProgress`]）。**唯一**的时间来源。
    restore_progress: Mutex<RestoreProgress>,
    /// 报过"没等到"之后的下一次重试时刻（`None` = 不在退避中）。
    restore_next_attempt: Mutex<Option<std::time::Instant>>,
    /// 已尝试合并的次数（**只是诊断**：不再参与任何预算判断）。
    restore_attempts: std::sync::atomic::AtomicU32,
    /// 本实例最近一次**成功合入**的载荷摘要（T-D5）。
    ///
    /// 【为什么记摘要】同一份存档会被宿主重复交回（重开编辑器、撤销后重做、文档重建）。
    /// 已经合入过的那一份再走一遍 reconcile 只会重复劳动，并在失败时重新点燃横幅。
    /// 摘要相同且手里没有未合入载荷 ⇒ 直接认作已合入。
    restore_applied_digest: Mutex<Option<u64>>,
    /// 最后一次成功编码的 ARA `EditState` 字节。
    ///
    /// 【为什么需要】文档已经关闭（`bound_once == true && document == None`）时，
    /// 宿主仍可能调用 `getState`。此前会落到 Capture 分支，序列化一份从未被 ARA
    /// 写过的空 `EditState`，把用户的 ARA 编辑覆盖掉。这里保留最后一份成功载荷。
    last_ara_state: Mutex<Option<Vec<u8>>>,
    /// 后台准备队列。
    ///
    /// 【为什么不是 `OnceLock`】`stop_editor()` 会 `close()` 它（`mailbox.closed`
    /// 永久置真且 worker 已 join），而 `OnceLock::get_or_init` 在文档关闭后重绑时
    /// 只会把**同一个死队列**交回来 —— 重绑成功的实例可以收 region、可以绑定，
    /// 却永远排不出快照（`request()` 恒返回 `"host preparation closed"`），
    /// 表现就是重开工程后时间线空、播放无声。队列因此必须是可替换的。
    preparation: Mutex<Option<Arc<super::preparation::PreparationQueue>>>,
    prepare_owner: Mutex<Option<std::sync::Weak<ExtensionOwner>>>,
    pub(crate) clock: std::sync::OnceLock<Arc<super::transport::TransportClock>>,
    /// 本实例所在轨道的 `I_FOLDERDEPTH`（最近一次清单枚举读到的值）。
    ///
    /// 【为什么缓存在实例上】它是**实例**事实（本 FX 挂在哪条轨上），而宿主音频读数的
    /// 其余输入都是文档级的。枚举每轮已经读过它；缓存下来之后，每拍发布读数的那条
    /// 路径（[`ExtensionOwner::publish_host_audio_status`]）不必再为它做一次宿主调用。
    ///
    /// 【为什么 `None` 不等于"不是 folder 父轨"】读不出来时 `None` 只会让分类退回
    /// "还在等"，而不会给出一个可能指错方向的 folder 提示（见 [`HostAudioState`]）。
    host_folder_depth: Mutex<Option<i32>>,
    /// 上一次"逐流 pass 汇总"的 `(pass 总数, 时刻)`。
    ///
    /// 【为什么需要】那条读数此前是**音频线程**上的 `log::debug!`（一次 pass 一行，
    /// 现场 328 行）。搬到宿主节拍之后仍然要控密度：按 30 s 汇总一次，10 分钟的
    /// 会话因此只有 20 行，而"换了几遍、最后一遍为什么"这两个问题照样答得出来。
    last_pass_report: Mutex<Option<(u64, std::time::Instant)>>,
    /// 上一次"重"宿主枚举（几何 + 清单）的时刻。
    ///
    /// 【为什么把时钟与枚举分开节流】UI 定时器是 20ms（50Hz）。播放光标必须跟得上
    /// （`host.sample` 很便宜），但几何/清单枚举即使有代次缓存，每 tick 仍要付
    /// `GetProjectStateChangeCount` 等若干宿主调用。50Hz 下这些调用在真实工程里会累积
    /// 成可观的 UI 线程占用（且与 actor/渲染线程争同一把 document 事务）。所以时钟保持
    /// 20ms，枚举降到 [`HOST_ENUMERATION_INTERVAL`]。宿主真的变了时，下一次节流点就会
    /// 捕捉到（≤100ms 延迟），用户不可感。
    last_enumeration: Mutex<Option<std::time::Instant>>,
    /// 上一次视图定时器 tick 的时刻（见 [`Self::refresh_host_transport_tick`]）。
    ///
    /// 【为什么需要它】宿主把插件放到后台时，20 ms 的视图定时器会被挂起或大幅降频；
    /// 回到前台后的第一次 tick 与上一次之间会出现一个远大于 20 ms 的间隔。那个间隔
    /// 是"刚刚恢复前台"的**本地**证据 —— 不依赖宿主是否重发 `setActive`，也不依赖
    /// 子窗口收不收得到 `WM_ACTIVATEAPP`（本编辑器窗口是 `WS_CHILD`，收不到它）。
    last_view_tick: Mutex<Option<std::time::Instant>>,
    /// 宿主是否为本实例真的创建了编辑器视图。
    ///
    /// 【为什么需要这条事实】文档级心跳（transport 采样、清单枚举、模型收口）必须
    /// **每文档只有一个驱动者**。可用的判据只有两条：
    ///
    ///   * 角色（`is_non_playback`）—— REAPER 下正确，但 Cubase 15 只给插件**一个**
    ///     实例、角色同时是 `[editor, view]`，此时"非播放"与"播放"是同一个对象；
    ///   * 视图（本字段）—— 两种形态下都直接对应"宿主真的为它建了 `IPlugView`"。
    ///
    /// 所以领导者优先取"有视图"的那一个，角色只作为没有视图时的退路。
    view_attached: std::sync::atomic::AtomicBool,
    /// 上一次对外报告过的绑定读数（见 [`BindingReport`]）。
    binding_report: Mutex<Option<BindingReport>>,
    /// 连续"结构性绑定失败"的次数（见 [`ExtensionOwner::enumeration_interval`]）。
    ///
    /// 【为什么必须退避】`HOST_ENUMERATION_INTERVAL`（100ms）是研究"宿主刚改了几何"
    /// 定出来的节奏，把它用在**永不成功**的重试上，等于每 110ms 完整枚举一遍宿主工程
    /// （folder 树 + 每条后代轨道的 item × take）。实测 35 分钟 ≈ 22,000 次 ——
    /// 日志刷屏只是这件事可见的那一部分。
    enumeration_backoff: std::sync::atomic::AtomicU32,
    /// 上一次结构性失败时看到的宿主几何代次；用于"工程真变了就立刻回到全速"。
    ///
    /// 【为什么不能省】退避不能牺牲响应速度：用户拖完 item 必须立刻看到新几何，
    /// 而不是等 4 秒。代次一变就清零档位，这条是唯一的保证。
    last_failed_revision: Mutex<Option<Option<i32>>>,
    /// Capture 形态的编辑器会话（**没有** ARA 文档的那一份）。
    ///
    /// 【为什么挂在 owner 上而不是文档上】文档是 ARA 的容器，而 Capture 实例永远没有
    /// 文档 —— 会话必须有一个不依赖文档的归属。它与 ARA 会话是同一个类型：时间线、历史、
    /// 参数、分析、命令分发全部共用，差别只在 `SessionBacking`（见 `editor::session`）。
    capture_session:
        std::sync::OnceLock<Result<Arc<crate::editor::session::EditorSession>, String>>,
    /// 组件 state 里恢复出来、但**会话还没创建**的 Capture 用户编辑。
    ///
    /// 【为什么需要 owner 级暂存】`IComponent::setState` 到达时用户可能从没开过编辑器
    /// 窗口 —— 那一刻没有会话可投递。而 `getState` 又**不能**为了存档去创建一个会话
    /// （那会拉起 actor 与文件 I/O）。所以字节块先落在这里，由
    /// [`Self::capture_session`] 在会话真正创建时补投一次。
    pending_capture_edits: Mutex<Option<Vec<u8>>>,
    /// 宿主调用 `setActive(true)` 的时刻；`None` = 还没激活。
    ///
    /// 【为什么必须记下来】ARA 规定 `bindToDocumentControllerWithRoles` 只能在
    /// `setActive` **之前**调用。宿主一旦激活组件就再也不会给这个实例绑定机会 ——
    /// 那一刻之后仍无绑定，就是"宿主把本插件当普通插入"的确证，也就是 Capture 形态
    /// （见 [`InstanceMode`]）。此前这件事只能靠读者对比两个会话的日志才能推断出来。
    set_active_at: Mutex<Option<std::time::Instant>>,
    /// "激活后仍无 ARA 绑定"这条诊断是否已经报过（一次性）。
    ara_binding_absent_reported: std::sync::atomic::AtomicBool,
    /// Capture 通路的捕获存储。
    ///
    /// 【为什么每个实例一份而不是进程一份】同一文档上可能有两个实例，一个在录、
    /// 一个在放；共享存储会让它们互相覆盖对方的 take。
    capture: crate::capture::CaptureStore,
    /// 离线/冻结预览 pass 的本地 cursor（每个 pass 从 0 开始）。
    processing_pass: ProcessingPass,
    /// 实例级事实：Event FX 的事件在工程里的绝对起点（`0` = 未知；存储值是 origin + 1）。
    ///
    /// 【为什么放在 owner 上】它必须跨传输会话保留，并且要在音频线程无锁可读；
    /// 组件 state 的清单里持久化同一份值。
    event_origin_samples: AtomicI64,
    /// 事件起点的置信度（`0` = 未知 / `1` = 暂定 / `2` = 确认）。
    ///
    /// 【为什么需要它】复制/粘贴 Event FX 会把上一事件的 origin 带过来；只写一次的
    /// 旧实现让一个错误的 0 永远赢。组件 state 与确认过的域切换用 2 覆盖旧值。
    event_origin_confidence: AtomicU8,
    /// 全局单调的 pass 序号（传输会话与处理 pass 共用）。
    ///
    /// 【为什么需要】`Capture::begin_transport_pass` 只比较 epoch 数值；两套计数器
    /// 都从 1 开始时会撞号，新 pass 被当成同一个 pass 而跳过封口/清 pending。
    pass_sequence: AtomicU64,
    /// 传输代次：`reset_transport_session` / `capture_start` 推进。
    ///
    /// 【为什么不能复用 capture epoch】同一次 capture 会话里停止再播时 capture epoch
    /// 不变；输出仲裁必须能识别“这一块属于上一遍”。
    transport_generation: AtomicU64,
    /// 最近一次 setupProcessing 声明的 process mode。
    setup_process_mode: AtomicI32,
    /// 最近一次为 Capture 发布快照的 take 号（`0` = 还没发过）。
    ///
    /// 【为什么需要它】`prepare()` 由 UI 定时器每 20ms 驱动一次，而一次合成要好几秒。
    /// 没有这道闸，同一次录制会被反复排队 —— 每次都在音频线程之外占满 CPU，
    /// 用户看到的是界面变卡而声音没有任何变化。
    capture_prepared: AtomicU64,
}

/// 宿主采样率的**接受域**（两种格式共用同一份判据）。
///
/// 【为什么与 `render::source` 的读取域对齐】快照按 44.1/48k 渲染，其它率由
/// `PlaybackSnapshot::copy_block` 线性重采样。低于 44.1k 是**没有抗混叠**的降采样
/// （会有镜像），高于 48k 是升采样；两者都可听、都可诊断，而拒绝的代价是多数宿主
/// 把插件整条踢出链路（用户看到"插件不见了"）。
///
/// 【为什么必须是一个常量】此前 VST3 写死 8000.0..=384000.0、CLAP 什么都不查：
/// 同一个 4 kHz 工程在 VST3 里被拒绝、在 CLAP 里被接受，行为取决于用哪种格式。
pub const SUPPORTED_SAMPLE_RATE: std::ops::RangeInclusive<f64> = 8000.0..=384_000.0;
/// `setActive(true)` 之后允许 ARA 绑定出现的宽限时间（见 [`ExtensionOwner::note_editor_tick`]）。
///
/// 【为什么不是 0】有些宿主在 `setActive` 前后几毫秒内完成绑定；立刻报"没有绑定"会
/// 产生假警报。5 秒足以覆盖实测过的全部宿主，而真出问题时用户也不会等得不耐烦。
const ARA_BINDING_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

/// 宿主几何/清单枚举的节流间隔（见 `ExtensionOwner::last_enumeration`）。
const HOST_ENUMERATION_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

/// 强制重采宿主清单的最长间隔（见 `DocumentSession::ui_inventory_sampled_at`）。
///
/// 【为什么需要一条与 change count 无关的下限】`ui_inventory_stamp` 早退以
/// `GetProjectStateChangeCount` 为主。方向（倒放）/ 声道模式是 **take / item 级**属性，
/// 宿主未必为它们推进项目 change count；只靠令牌早退会让"倒放 Take"连采样这一步都被
/// 跳过（`render_facts` 不更新 ⇒ 渲染输入不失效 ⇒ 波形变了、声音没变）。超过这个间隔
/// 就强制重采一轮，保证任何 take 级事实变化都必然穿透早退。
///
/// 【为什么是 1s】宿主真变了时令牌仍走原路（≤100ms 捕捉）；这条只兜住"令牌不动"的
/// 情况，把最坏延迟钉在 1s，同时把空闲时的完整枚举压到 1Hz —— 相比 50Hz 定时器可以
/// 忽略，又足以让用户在放手后立刻看到倒放生效。
pub(crate) const FACTS_REFRESH_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);

/// `Connecting` 这一态最多允许持续多久。
///
/// 【为什么需要上界】加载窗口里的"正在接入 k/n"是一个**会自己好**的状态，所以界面不
/// 打扰用户。但若实例数停在半路（宿主取消了后面的创建、某条 region 的实例创建失败），
/// 它就会变成一句永远成立的谎 —— 用户看到进度条停在 7/52，等到天荒地老。
/// 30 s 是参考工程完整加载（3.8 s）的近八倍，正常加载不可能撞上它。
pub(crate) const CONNECTING_WATCHDOG: std::time::Duration = std::time::Duration::from_secs(30);

/// 超过这个时间没有成功完整采样过，就认为 UI 定时器曾停摆（后台/挂起）。
///
/// 【为什么需要】`resume_resync` 只挂在 `IComponent::setActive(true)` 上，而宿主
/// 仅切换窗口焦点时不会再调 `setActive`。后台期间定时器被降频或停摆后，前台回来
/// 的第一轮仍会命中"令牌未变 + 1s 内采样过"的早退，`ui_tracks` / `region_items`
/// 停在暂停前的快照 —— 用户看到 Clip 重新变成"等待宿主完成音频分配"。
/// 与 `FACTS_REFRESH_INTERVAL` 同量级：正常路径每 1s 必然重采一次，超过它说明
/// 定时器确实漏跑了。
const STALE_SAMPLE_GRACE: std::time::Duration = std::time::Duration::from_secs(1);

/// 视图定时器两次 tick 之间超过这个间隔，就认为它曾停摆（宿主在后台）。
///
/// 【为什么是 500 ms】正常周期是 20 ms；25 个周期足够把"一次调度抖动"与
/// "进程被挂起/降频"分开，又短到用户切回前台后的第一帧就能触发重同步。
/// 与 `STALE_SAMPLE_GRACE` 分工不同：后者是"采样数据陈旧"，这条是"**事件源**
/// 曾经停止"。前者可以靠其它路径补，后者只能由恢复后的第一次 tick 自己发现。
const FOREGROUND_RESUME_GAP: std::time::Duration = std::time::Duration::from_millis(500);

/// 连续多少块"不推进"才允许门控静音（见 `ExtensionOwner::gate_resting_run`）。
///
/// 【为什么是 2】真实停播会**连续**满足判据；而一次调度抖动、一次宿主复用同一区间
/// 只会命中**单块**。逐块判定会把后者变成一次 1.3 ms 的掉零 —— 用户听到的就是
/// "播放过程中随机地咔"。取 2 的代价是停播后多出约一个块（10 ms）的声音，
/// 听感上察觉不到。
const GATE_SETTLE_BLOCKS: u32 = 2;

/// VST3 离线 `setupProcessing` 里等待后台准备的最长时间。
///
/// 【为什么是 15 s 而不是更短】这个调用在宿主的 prepare 线程/UI 线程上同步等待，而
/// 离线渲染（冻结 / 胶合 / 导出）会**把当时听不到的声音烘焙进产物**：等得不够久 ⇒
/// 产物里是静音，这是数据正确性失败，比 UI 卡一下严重得多。因此宁可等。15 s 只是
/// **上限**：正常路径上编辑已经触发过后台准备，这里通常只等剩余的推理时间。
///
/// 【为什么不更长】180 s 会把宿主界面卡死三分钟。真正消除这次同步等待需要异步完成 +
/// 进度回报（独立一期）；在那之前，收敛失败由 [`ExtensionOwner::prepare_offline_until`]
/// 的尝试次数上限提前退出，不必空等到这个上限。
pub(crate) const OFFLINE_PREPARE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// `prepare_job` 放弃之后的退避表（毫秒）。
///
/// 【为什么第一档是 8 ms】一次宿主编辑事务内部的抖动（清单晚到、模型还没收口）通常在
/// 一个音频块（512 帧 @48 kHz = 10.7 ms）之内就消失了。等更久会让"画完曲线"到"出声"
/// 之间出现可感的空隙；不等则会在同一毫秒里重排几十次。
///
/// 【为什么每次 ×4、封顶 2 s】真正的持久失败（源永远读不出、模型永远不收敛）会被压到
/// 每 2 秒一次 —— 那是可接受的背景成本，而自旋不是。
///
/// 【为什么**没有**次数上限】上限次数就是"静默放弃"换了个名字。本轮修的第一个缺陷
/// 正是"跳过之后不会再来"（`Ok(())` 清脏位 ⇒ 补排被自己挡掉）；用次数封住重试，等于
/// 把同一个缺陷挪到第 6 次之后。持久失败由 `[render] deferred reason=… streak=N` 暴露，
/// 而不是由"停止重试"来"处理"。
pub(crate) const PREPARE_RETRY_BACKOFF_MS: [u64; 5] = [8, 32, 128, 512, 2000];

/// 进程级单调毫秒 —— `retry_at_ms` 的时基。
///
/// 【为什么不用 `Instant`】它不能存进原子量。而重试的到期判定会在 20 ms 节拍上被
/// 每个实例各读一次：为它加一把锁，就是把"一个原子的读"换成"一次跨线程争用"。
pub(crate) fn monotonic_ms() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// 渲染结论的原因总账（WP-1）。
///
/// 【为什么需要】`service_render_retries` 与 `defer_round` 的现有读数按 `(reason, bucket)`
/// 限流，只看得见"有没有变化"，看不见"一共多少次"。这里按 reason 累计 deferred / retry，
/// 每 5 秒由 `flush_render_reason_totals` 输出一行总计 —— 那份读数才能回答
/// "repeat-suppressed 1885 条是不是在自旋"。
struct RenderReasonTotals {
    deferred: HashMap<&'static str, u64>,
    retry: HashMap<&'static str, u64>,
    last_flush: std::time::Instant,
}

static RENDER_REASON_TOTALS: std::sync::OnceLock<std::sync::Mutex<RenderReasonTotals>> =
    std::sync::OnceLock::new();

fn render_reason_totals() -> &'static std::sync::Mutex<RenderReasonTotals> {
    RENDER_REASON_TOTALS.get_or_init(|| {
        std::sync::Mutex::new(RenderReasonTotals {
            deferred: HashMap::new(),
            retry: HashMap::new(),
            last_flush: std::time::Instant::now(),
        })
    })
}

/// 记一次 `[render] deferred reason=…`。
pub(crate) fn note_render_deferred(reason: &'static str) {
    let mut totals = render_reason_totals()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    *totals.deferred.entry(reason).or_insert(0) += 1;
}

/// 记一次 `[render] retry reason=…`。
pub(crate) fn note_render_retry(reason: &'static str) {
    let mut totals = render_reason_totals()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    *totals.retry.entry(reason).or_insert(0) += 1;
}

/// 每 5 秒把原因总账输出一次（由 `service_render_retries` 的 20 ms 节拍调用）。
///
/// 【为什么用节拍而不是后台线程】文档已经在每拍做这件事；多一条线程只为一个计数。
pub(crate) fn flush_render_reason_totals() {
    const WINDOW: std::time::Duration = std::time::Duration::from_secs(5);
    let now = std::time::Instant::now();
    let (deferred, retry) = {
        let mut totals = render_reason_totals()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if now.duration_since(totals.last_flush) < WINDOW {
            return;
        }
        totals.last_flush = now;
        (
            std::mem::take(&mut totals.deferred),
            std::mem::take(&mut totals.retry),
        )
    };
    for (reason, count) in deferred {
        log::info!("[render] deferred total reason={reason} count={count}");
    }
    for (reason, count) in retry {
        log::info!("[render] retry total reason={reason} count={count}");
    }
}

/// `prepare_job` 的三值结论（方案 §3.4）。
///
/// 【为什么必须三值】旧签名是 `Result<(), String>`，而调度器把 `Ok` 读作"这一版处理
/// 完了" —— 于是清掉脏位。可是 `prepare_job` 里有**七条**分支的 `Ok` 意思是"这一轮
/// 没算"：模型未收口、版本在途、重复闸、没有可渲染的 clip、被取消、空分配、版本被
/// 取代。把它们与"发布成功"合并成一个返回值，等于让**每一次跳过都取消唯一的重试**：
/// 脏位被清 ⇒ 补排的第一行 `if !render_dirty { return }` 直接返回 ⇒ 再也没有人来算。
/// 用户看到的就是"参数线画完了，有时候完全不出声"。
///
/// 【三个值各自处置】
///   * `Published` —— 脏位可以清（真的处理完了）；
///   * `Deferred` —— 脏位**保持**，按退避表重排（有活没干完）；
///   * `Superseded` —— 脏位**保持**，按退避表重排（活干完了，但成品作废）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrepareOutcome {
    /// 这一版算完并发布了，或确认已是最新。
    Published,
    /// 这一轮处理完了、但没有新产物（重复闸、没有可渲染 clip、预期静音）。
    /// 字段是 `[render] settled` 的 `reason=`。
    Settled(&'static str),
    /// 这一轮没算；字段同时是 `[render] deferred` 的 `reason=`。
    Deferred(&'static str),
    /// 算完了但世界变了，成品作废。
    Superseded,
}

impl PrepareOutcome {
    /// 脏位可以清吗（= 这一版真的处理完了，或已确认这一版没有可产出的东西）。
    pub(crate) fn clears_dirty(self) -> bool {
        matches!(self, Self::Published | Self::Settled(_))
    }

    /// 诊断里的短名。
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Published => "published",
            Self::Settled(reason) => reason,
            Self::Deferred(reason) => reason,
            Self::Superseded => "superseded",
        }
    }
}

/// 一次「渲染输入被标记为脏」的原因。
///
/// 【为什么把它做成枚举而不是若干布尔】`prepare()` 曾经被当成「排队干这件事」的动作，
/// 于是每一个发现变化的地方都要亲自遍历全部实例去调它 —— 52 个实例的工程里那是一次
/// O(N²)。现在文档级变化只**通知**（[`DocumentSession::notify_render_input_changed`]），
/// 由每个实例自己决定这一轮要不要算。原因因此必须跟着通知走：诊断要能回答
/// 「这一轮是被谁叫起来的」，限流日志也要能按键分流。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RenderDirtyReason {
    /// 本实例的 assignment 变了（宿主重发分配）。
    Assignment,
    /// 宿主侧重新同步（前台恢复 / `setActive`）。
    HostResync,
    /// 文档模型收口（`endEditing` / 存档合入）。
    ModelSettled,
    /// 宿主重新发布了源 PCM（或撤销了访问）。
    SourcePublished,
    /// `render_epoch` 推进（宿主改了会改变渲染结果的清单事实）。
    RenderEpoch,
    /// 用户编辑（写回 / 分割 / 剪贴板 / 参数提交）。
    UserEdit,
    /// 文档级重试节拍到点（见 `DocumentSession::service_render_retries`）。
    ///
    /// 【为什么只有一个"重排"原因】旧枚举里还有 `Requeue`（"期间又有人置脏"），
    /// 而它只被一条已经被删掉的补排路径用过。两个名字并存时，`[render] deferred`
    /// 的直方图会把"新编辑"与"还在等模型"混成一类 —— 而它们要查的方向相反。
    Retry,
}

impl RenderDirtyReason {
    /// 诊断行与日志里的短名。
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Assignment => "assignment",
            Self::HostResync => "host-resync",
            Self::ModelSettled => "model-settled",
            Self::SourcePublished => "source-published",
            Self::RenderEpoch => "render-epoch",
            Self::UserEdit => "user-edit",
            Self::Retry => "retry",
        }
    }

    /// 编码 → 短名。`0`（从未置脏）与未知编码都回答 `"none"`。
    ///
    /// 【为什么需要反向映射】诊断行里此前打的是一个**裸数字**（`dirty_reason=1`），
    /// 读的人必须回源码查表才知道那是 `assignment`。而这条读数恰恰是"谁在每 tick
    /// 推版本"的唯一线索 —— 让它需要翻源码，等于让它不存在。
    pub(crate) fn name_of_code(code: u8) -> &'static str {
        match code {
            1 => "assignment",
            2 => "host-resync",
            3 => "model-settled",
            4 => "source-published",
            5 => "render-epoch",
            6 => "user-edit",
            7 => "retry",
            _ => "none",
        }
    }

    /// `AtomicU8` 里的编码（诊断用；`0` = 从未置脏）。
    pub(crate) fn code(self) -> u8 {
        match self {
            Self::Assignment => 1,
            Self::HostResync => 2,
            Self::ModelSettled => 3,
            Self::SourcePublished => 4,
            Self::RenderEpoch => 5,
            Self::UserEdit => 6,
            Self::Retry => 7,
        }
    }
}

/// 首快照「抢一拍」的闸门：成功即归零，失败按指数退避。
///
/// 【为什么不是一次性布尔】旧实现是 `swap(true)` 的一次性闸门，失败（素材还没到、
/// 后台那次算失败）就把它放回去 —— 于是每一轮 20 ms 的视图节拍都会重新抢一次、重新
/// 失败一次、重新写一行 WARN。现场 7 秒里 4 134 行「did not finish within 250 ms」
/// 就是这条。退避之后同一个失败只留一行（限流键另有一层），而**成功**会立刻归零。
///
/// 【为什么最小间隔不是 0】`has_pending_render_sources()` 要取三张表；把它挂在 20 ms
/// 节拍上没有必要。250 ms 与「宿主预渲染窗口」（REAPER 实测约 225 ms）同一量级，
/// 既能在第一块之前抢到，又不会每一拍都去问一遍。
pub(crate) struct FirstSnapshotGate {
    last_attempt: Option<std::time::Instant>,
    backoff: std::time::Duration,
}

impl Default for FirstSnapshotGate {
    fn default() -> Self {
        Self {
            last_attempt: None,
            backoff: std::time::Duration::ZERO,
        }
    }
}

impl FirstSnapshotGate {
    /// 最短间隔：`HFS_FIRST_SNAPSHOT_MS` 可覆盖（`0` = 不节流，只在通知时抢）。
    ///
    /// 【为什么保留这个环境变量】旧语义是「在宿主线程上等这么久」，新语义是「两次抢拍
    /// 之间至少隔这么久」。同名变量换了一种意思会很危险，所以它的新含义写在这里，
    /// 并且**不再**影响任何等待 —— 这条线程上已经没有任何等待了。
    fn minimum_interval() -> std::time::Duration {
        static INTERVAL: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
        *INTERVAL.get_or_init(|| {
            std::env::var("HFS_FIRST_SNAPSHOT_MS")
                .ok()
                .and_then(|raw| raw.trim().parse::<u64>().ok())
                .map_or(std::time::Duration::from_millis(250), |ms| {
                    std::time::Duration::from_millis(ms.min(4_000))
                })
        })
    }

    /// 退避上限：失败之后最多等这么久再试一次。
    const MAX_BACKOFF: std::time::Duration = std::time::Duration::from_secs(2);

    /// 这一次允不允许抢。`true` 会登记这次尝试并把退避翻倍。
    pub(crate) fn allow(&mut self, now: std::time::Instant) -> bool {
        let wait = if self.backoff.is_zero() {
            Self::minimum_interval()
        } else {
            self.backoff.max(Self::minimum_interval())
        };
        if self
            .last_attempt
            .is_some_and(|at| now.duration_since(at) < wait)
        {
            return false;
        }
        self.last_attempt = Some(now);
        self.backoff = if self.backoff.is_zero() {
            Self::minimum_interval().max(std::time::Duration::from_millis(250))
        } else {
            (self.backoff * 2).min(Self::MAX_BACKOFF)
        };
        true
    }

    /// 成功发布了快照：闸门归零，下一次失败从最短间隔重新开始。
    pub(crate) fn satisfied(&mut self) {
        self.last_attempt = None;
        self.backoff = std::time::Duration::ZERO;
    }
}
/// 一份合法的空 `EditState` 字节；编码失败时返回空块（`restore` 把空块当 no-op）。
fn default_edit_state_bytes() -> Vec<u8> {
    crate::state_channel::EditState::default()
        .encode()
        .unwrap_or_default()
}

#[cfg(test)]
mod anchor_probe_tests;
#[cfg(test)]
mod assigned_timeline_tests;
#[cfg(test)]
mod bound_tests;
#[cfg(test)]
mod capture_output_tests;
#[cfg(test)]
mod editor_document_tests;
#[cfg(test)]
mod extension_roles_tests;
#[cfg(test)]
mod health_tests;
#[cfg(test)]
mod host_audio_state_tests;
#[cfg(test)]
mod host_geometries_tests;
#[cfg(test)]
mod host_sequence_tests;
#[cfg(test)]
mod region_geometry_match_tests;

#[cfg(test)]
mod dirty_reason_tests {
    use super::*;

    /// **编码表与名字表必须一一对应。**
    ///
    /// 【为什么要钉】它们是两张手写的 match 表，而诊断行现在打的是**名字**。
    /// 新增一个原因时只改一张，表现是"诊断行里出现 `none`"—— 一个既不像错误、
    /// 也不像缺字段的读数，排查时会被当成"没脏"直接跳过。
    #[test]
    fn every_reason_round_trips_through_its_code() {
        for reason in [
            RenderDirtyReason::Assignment,
            RenderDirtyReason::HostResync,
            RenderDirtyReason::ModelSettled,
            RenderDirtyReason::SourcePublished,
            RenderDirtyReason::RenderEpoch,
            RenderDirtyReason::UserEdit,
            RenderDirtyReason::Retry,
        ] {
            assert_ne!(reason.code(), 0, "0 保留给\"从未置脏\"：{reason:?}");
            assert_eq!(
                RenderDirtyReason::name_of_code(reason.code()),
                reason.as_str(),
                "编码与名字两张表必须同源：{reason:?}"
            );
        }
    }

    /// 未知编码与 `0` 都回答 `none`，绝不 panic：诊断行不能因为一个坏原子量而消失。
    #[test]
    fn an_unknown_code_reports_none() {
        assert_eq!(RenderDirtyReason::name_of_code(0), "none");
        assert_eq!(RenderDirtyReason::name_of_code(200), "none");
    }
}

#[cfg(test)]
mod prepare_retry_tests {
    use super::*;

    /// 退避表**单调不减**且**有上界**：既不在一毫秒里重排几十次，也不会无限等下去。
    #[test]
    fn the_backoff_table_is_monotonic_and_bounded() {
        for pair in PREPARE_RETRY_BACKOFF_MS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "退避必须递增：{:?}",
                PREPARE_RETRY_BACKOFF_MS
            );
        }
        assert_eq!(*PREPARE_RETRY_BACKOFF_MS.last().unwrap(), 2000);
        assert!(
            PREPARE_RETRY_BACKOFF_MS[0] >= 8,
            "第一档不得短于一次音频块的一半"
        );
    }

    /// **不变量 I-9：没有静默放弃。**
    ///
    /// 【为什么钉死】旧实现里 `prepare_job` 的七条分支都返回 `Ok(())`，而调度器把
    /// `Ok` 读作"处理完了" ⇒ 清脏位 ⇒ 补排被自己挡掉 ⇒ 那一轮永远不再来。三值结论
    /// 的唯一意义就是让"这一轮没算"与"这一版处理完了"在**类型上**不可混淆。
    #[test]
    fn only_a_published_or_settled_round_may_clear_the_dirty_flag() {
        assert!(PrepareOutcome::Published.clears_dirty());
        assert!(PrepareOutcome::Settled("repeat-suppressed").clears_dirty());
        assert!(PrepareOutcome::Settled("nothing-to-render").clears_dirty());
        assert!(PrepareOutcome::Settled("silence-expected").clears_dirty());
        assert!(!PrepareOutcome::Superseded.clears_dirty());
        assert!(!PrepareOutcome::Deferred("model-not-settled").clears_dirty());
        assert_eq!(
            PrepareOutcome::Settled("repeat-suppressed").as_str(),
            "repeat-suppressed"
        );
        assert_eq!(
            PrepareOutcome::Deferred("model-not-settled").as_str(),
            "model-not-settled"
        );
    }

    /// 单调时基必须真的单调（`retry_at_ms` 的到期判定全靠它）。
    #[test]
    fn the_retry_clock_never_goes_backwards() {
        let first = monotonic_ms();
        std::thread::sleep(std::time::Duration::from_millis(2));
        assert!(monotonic_ms() >= first);
    }
}
