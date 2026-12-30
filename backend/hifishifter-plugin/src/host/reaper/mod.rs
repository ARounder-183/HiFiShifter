//! 核对官方REAPER SDK的原生宿主适配：只在原始UI/model线程读所属project的真实位置。
//! ABI依据 justinfrankel/reaper-sdk c0eafe87863b2bf69c5c822760f1b32a753b211b，
//! sdk/reaper_vst3_interfaces.h 与 reaper_plugin_functions.h。手写适配，不是SDK原文件。
use crate::sync::MutexExt;
use crate::vst3_abi::UnknownVtbl;
use crate::vst3_abi::{alternate_iid, platform_iid, K_RESULT_OK};
use std::ffi::{c_char, c_void};
pub(super) mod item_chunk;
pub(crate) use item_chunk::RewrittenItem;
mod write;
pub(crate) use write::{anchor_label, HostClipTarget, HostUndoBlock};
/// "宿主正在 `Undo_EndBlock2` 里"与"它来取过几次状态"（诊断，见 `write.rs`）。
///
/// 【为什么要在这里再导出一次】`getState` 落在 `render::extension::session` 上，
/// 而那个模块不是 `reaper` 的子模块 —— 没有这条再导出，判据只能写在宿主适配层里，
/// 而它恰好是唯一**看不到**回调的地方。
pub(crate) use write::{note_undo_get_state, undo_block_is_closing};
mod media;
mod midi;
mod midi_time;
/// REAPER 原生 tempo map 读写（`CountTempoTimeSigMarkers` 一族）。
mod tempo_map;
pub(crate) use media::HostTrackTarget;
pub(crate) use midi::{MidiReadPath, MidiTakeSnapshot};
mod ui_inventory;
pub(crate) use ui_inventory::{inventory_content_matches, UiItem, UiTake, UiTrack};
mod folder;
/// FX 旁通 / 离线读数（宿主是否仍在读我们的输出）。
mod fx_state;
/// 宿主**自己的动作**：借它的动作表做那两件"没有 setter"的事（建 take 包络、换方向）。
mod host_action;
/// 本实例在宿主里挂在哪里（轨道 FX 链 / take FX 链 / 没有）。
mod placement;
/// take 的 Pitch **包络对象**：读写走 Envelope API（item chunk 在 take FX 下写不进去）。
mod take_env;
/// 把多个实例的旁通读数合成"这份工程还会不会出声"（判据见 [fx_state::combine]）。
pub(crate) use fx_state::combine as combine_fx_bypass;
pub(crate) use fx_state::FxBypass;
pub(crate) use placement::HostPlacement;
mod host_timer;
// 宿主原生执行层：写回 / 分割 / 剪贴板 / Undo 调度。它们直接调用 REAPER API，
// 因此整体住在本模块内；通用层只经 `crate::host` 的中立门面访问。
pub(crate) mod clipboard;
pub(crate) mod host_edit;
pub(crate) mod host_split;
/// take 方向（倒放）的结构写回：REAPER 没有反向 setter，倒放是 SOURCE SECTION。
mod source_direction;
/// item state chunk 里"一条 take 的字段区"的解析（单 take / 多 take 同一套）。
mod take_chunk;
/// take 音高包络（PITCHENV）在 item state chunk 里的读写。
mod take_pitch;
pub(crate) mod undo;

const IID: [u32; 4] = [0x79655E36, 0x77EE4267, 0xA573FEF7, 0x4912C27C];
#[repr(C)]
struct HostVtbl {
    base: UnknownVtbl,
    api: unsafe extern "system" fn(*mut c_void, *const c_char) -> *mut c_void,
    parent: unsafe extern "system" fn(*mut c_void, u32) -> *mut c_void,
    extended: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *mut c_void,
        *mut c_void,
        *mut c_void,
    ) -> *mut c_void,
}
struct Interface(usize);
impl Drop for Interface {
    fn drop(&mut self) {
        // SAFETY: 成功QI拥有一次引用；FUnknown release只平衡引用，不调用REAPER项目API。
        unsafe {
            let pointer = self.0 as *mut c_void;
            ((**pointer.cast::<*const UnknownVtbl>()).release)(pointer);
        }
    }
}
type Position = unsafe extern "C" fn(*mut c_void) -> f64;
type PlayState = unsafe extern "C" fn(*mut c_void) -> i32;
/// `void SetEditCurPos2(ReaProject* proj, double time, bool moveview, bool seekplay)`。
///
/// `seekplay=false` 只移动编辑光标、不启动播放 —— REAPER 的 ARA `requestSetPlaybackPosition`
/// 在停止态会把传输层拉起来（见 `editor/gui/client.rs` 的 `set_transport` 分支）。
type SetEditCurPos2 = unsafe extern "C" fn(*mut c_void, f64, bool, bool);
type Validate = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_char) -> bool;
type TakeItem = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type Value = unsafe extern "C" fn(*mut c_void, *const c_char) -> f64;
type Guid = unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_char, bool) -> bool;
type Marker = unsafe extern "C" fn(*mut c_void, i32, *mut f64, *mut f64) -> i32;
type Slope = unsafe extern "C" fn(*mut c_void, i32) -> f64;
type AppVersion = unsafe extern "C" fn() -> *const c_char;
type TakeCount = unsafe extern "C" fn(*mut c_void) -> i32;
type TakeAt = unsafe extern "C" fn(*mut c_void, i32) -> *mut c_void;
type TakeSource = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type SectionInfo = unsafe extern "C" fn(*mut c_void, *mut f64, *mut f64, *mut bool) -> bool;
/// `void GetMediaSourceFileName(PCM_source*, char* bufOut, int sz)`：take 源文件的路径。
type SourceFileName = unsafe extern "C" fn(*mut c_void, *mut std::ffi::c_char, i32);
/// `int plugin_register(const char* name, void* inf)`：宿主自己的注册入口。
///
/// 【为什么只用它的一条能力】这里只挂 `"timer"`：它把回调放到宿主**主线程**上约
/// 30 Hz 跑一次，正是 `host::marshal` 的泵需要的执行者（见 `host_timer` 模块）。
pub(super) type PluginRegister = unsafe extern "C" fn(*const c_char, *mut c_void) -> i32;

/// 宿主线程"刚才没来取任务"之后，暂停投递多久。
///
/// 【为什么是 1 秒】短到宿主一恢复就能立刻重试，长到足以让一整个 UI tick 的十来个
/// 调用全部快速失败 —— 界面不会因为一次宿主繁忙而卡两秒半。
const HOST_UNREACHABLE_BACKOFF_MS: u64 = 1000;

/// `kicked_peaks` 记住最近多少条 item。
///
/// 【为什么只需要几条】它防的是"同一次导入被请求两次"，而不是"整场会话的去重"：导入是
/// 用户手势，几十条的量级里留下最近 16 条足够覆盖任何一次重试。取更大会让这份记忆在长
/// 会话里无限增长，而它唯一的作用是让日志不重复。
const KICKED_PEAKS_MEMORY: usize = 16;

/// 墙钟毫秒；只用于熔断窗口，不参与任何音视频时序。
fn unix_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0)
}

/// 一个 take 的方向读取器（`GetMediaItemTake_Source` + `PCM_Source_GetSectionInfo`）。
///
/// 【为什么单独一束】两者是"能读出倒放位"的充分条件，缺一就整体不可用；把它们与
/// 枚举分开，可以让"能列 take"和"能读方向"各自独立降级，而不是一起消失。
pub(super) struct TakeDirectionApi {
    pub source: TakeSource,
    pub section: SectionInfo,
    /// `GetMediaSourceFileName`：读 take 源文件的路径。
    ///
    /// 【为什么需要它】`sync_host_takes` 的媒体嫁接此前只认 take GUID 相等。用户在
    /// REAPER 里把 active take 换成**同一个文件**的另一个 take（复制 take、切换 take）
    /// 时，新 take 的 GUID 与授权记录不符 ⇒ 拿不到媒体 ⇒ 明明有音频却显示占位。
    /// 文件名相同即可证明"同一份已授权 PCM"，可以安全地把它挂上去。
    ///
    /// 缺省时该回退不可用（与方向读取独立降级）：读不到文件名就退回"宁可不挂"。
    pub filename: Option<SourceFileName>,
    /// `GetMediaSourceLength`：这份 take 的源**总时长**（秒）。
    ///
    /// 【为什么清单层必须自己拿到它】内核的两件事要它，而此前清单层只能向 ARA 借：
    ///   * 倒放的**镜像轴**（`take_axis_sec`）—— 借不到时保留宿主镜像坐标，倒放片段
    ///     就渲染不出来；
    ///   * 循环源的**回绕周期** —— 借不到时周期退化成 clip 自身长度，等于**完全不循环**，
    ///     后半段静音。真机上实测到过这条（`ara.loop-period-unknown`）。
    ///
    /// ARA 那份读数要求 region 已经认领到这个 item；而"宿主把 item 移出 region 的
    /// 几何范围"是常态（拖动的那一瞬间）。宿主自己的读数没有这个前提。
    pub length: Option<media::SourceLength>,
}

/// 一个 take 的**方向与段边界**读数（`PCM_Source_GetSectionInfo` 的三个出参）。
///
/// 【为什么合成一条】三个出参来自同一次调用，且都描述"这个 take 消费源的哪一段、
/// 朝哪个方向"。分开读会重复调用宿主；分开丢弃（此前只取 `reversed`）则让
/// `offset`/`length` 白白浪费 —— 而它们正是共享解算
/// （`hifishifter_kernel::take_geometry`）判定镜像轴所需的输入。
pub(super) struct TakeDirectionFacts {
    /// 宿主报告的方向位。
    pub reversed: bool,
    /// 可寻址的 SECTION 边界；读不出或长度非法时为 `None`（按"无段"处理）。
    pub section: Option<hifishifter_kernel::take_geometry::SourceSection>,
}

/// 多 take 枚举入口（`GetMediaItemNumTakes` / `GetMediaItemTake`）。
///
/// 【为什么可选】旧宿主或精简导出可能没有这两个函数。缺省时退回"只有 active
/// take"，与本次改动之前完全一致 —— 可选增强不得让整份清单读不出来。
pub(super) struct TakeEnumApi {
    pub count: TakeCount,
    pub at: TakeAt,
    pub direction: Option<TakeDirectionApi>,
}
struct Transport {
    position: Position,
    cursor: Position,
    state: PlayState,
}
struct GeometryApi {
    validate: Validate,
    item: TakeItem,
    item_value: Value,
    take_value: Value,
    item_guid: Guid,
    take_guid: Guid,
    count: PlayState,
    marker: Marker,
    slope: Slope,
    change: PlayState,
}
pub(crate) struct NativeHost {
    _interface: Interface,
    thread: std::thread::ThreadId,
    project: std::sync::atomic::AtomicUsize,
    transport: Option<Transport>,
    /// 原生编辑光标定位（`SetEditCurPos2`）。缺省时退回 ARA `SetPosition`。
    seek_edit_cur: Option<SetEditCurPos2>,
    geometry: Option<GeometryApi>,
    write: Option<write::WriteApi>,
    split: Option<write::SplitApi>,
    item_state: Option<item_chunk::ItemStateApi>,
    history: Option<write::HistoryApi>,
    media: Option<media::MediaApi>,
    extended_media: Option<media::ExtendedMedia>,
    /// REAPER 原生 MIDI 读写束。缺省时 MIDI 入口整体不可用（ARA-only 语义）。
    midi: Option<midi::MidiApi>,
    /// REAPER 原生 tempo map 读写束（`CountTempoTimeSigMarkers` 一族）。
    tempo_map: Option<tempo_map::TempoMapApi>,
    validate: Option<Validate>,
    fade_axes_v2: Option<bool>,
    /// 宿主原始版本串（`GetAppVersion`，如 `"7.81/x64"`）；读不出来时为 `None`。
    ///
    /// 【为什么保留原文】淡变轴只需要 `fade_axes_v2` 那个布尔，但诊断包需要
    /// **原始字符串** —— 用户报障时"你到底是哪个版本"是第一个要问的问题。
    app_version: Option<String>,
    /// 多 take 枚举（可选）；缺省时清单只呈现 active take。
    take_enum: Option<TakeEnumApi>,
    /// 轨道组（folder）只读入口；与建轨能力束解耦，见 `folder` 模块文档。
    folder: Option<folder::FolderApi>,
    /// FX 旁通读数入口；缺省时旁通状态恒为 `Unknown`（照改动前照常渲染）。
    fx_state: Option<fx_state::FxStateApi>,
    /// 本实例的放置位置缓存（见 [`placement`]）。**每次绑定后重算**。
    placement: std::sync::Mutex<placement::PlacementCache>,
    /// 上一次输出的放置位置诊断指纹（只在变化时再打一行）。
    placement_reported: std::sync::Mutex<Option<String>>,
    /// 上一次旁通读数的"凭什么"（`take-fx; take chain: found=1/1 …`）。
    ///
    /// 【为什么留在宿主适配器上】它由读取点（[`Self::fx_bypass_state`]）写入、由日志点
    /// （`roles::refresh_host_bypass_cache`）读出，两处之间只隔一次函数返回；放进共享
    /// 状态机反而要新增一条跨线程通道。结论变化时读一次即可，稳态下无人访问。
    bypass_note: std::sync::Mutex<String>,
    /// `GetMediaItem_Track`：item → 宿主轨。
    ///
    /// 【为什么单独留一份】take FX 下"我的轨道"只能沿 take → item → track 这条边取，
    /// 而这条边是清单作用域与 track 目标的唯一来源。`write` 那一束是"能写才齐备"的
    /// 能力束，读路径不该被写能力拖下水。
    item_track: Option<write::Track>,
    /// 本实例创建的 Undo 条目的**时间戳缓存**（条目索引 → Unix 毫秒）。
    ///
    /// 【为什么需要】REAPER 的 `Undo_GetEntryDesc` 只给标签，**没有时间**。此前
    /// `project_history` 把 `atMs` 硬编码成 0，前端 `new Date(0)` 于是显示 1970。
    /// 这里在 `Undo_EndBlock2` 之后记下当时的 `Undo_GetCurEntry` 索引与墙钟时间，
    /// 供历史面板读出真实时间。
    ///
    /// 【为什么按索引是安全的】REAPER 的撤销栈只在**尾部**追加、在回退点**截断**。
    /// 记录新条目时先丢掉所有索引大于它的旧记录，于是"用户回退后再编辑"造成的重编号
    /// 不会留下错位的时间。宿主的自有条目（不是本插件创建的）没有时间，读作 `null`。
    undo_entry_times: std::sync::Mutex<std::collections::BTreeMap<i32, u64>>,
    /// 写 undo 锚点的宿主入口（可选：缺它时退化为“无宿主条目”，并记 Warn）。
    undo_anchor: Option<write::UndoAnchorApi>,
    /// 需要在宿主线程结束、但 `Drop` 发生在别的线程上的 Undo 块（项目指针）。
    ///
    /// 【为什么是队列】见 `HostUndoBlock::drop`：就地阻塞投递会在"Drop 跑在宿主
    /// 线程正等的那把锁上"时自锁。队列由 [`NativeHost::drain_undo_ends`] 在宿主
    /// 线程上排空。
    undo_ends: std::sync::Mutex<
        Vec<(
            usize,
            Option<String>,
            bool,
            std::sync::Arc<write::UndoBlockClose>,
        )>,
    >,
    /// 上一次观察到的宿主撤销读数（`undo_cursor_moved_back` 的"上一次"）。
    ///
    /// 【为什么需要记住"上一次"】`setState` 到达时，"宿主在回放撤销栈"与"宿主把刚才
    /// 那份又交了一遍"是同一个形状：两者都不进编辑会话、都不经过插件自己的撤销按钮。
    /// 唯一可证的差别是**游标方向** —— 回放让它变小，重复交付让它不动。判据必须拿
    /// 两次读数相比，所以这一次读数必须留下。
    undo_cursor: std::sync::Mutex<Option<write::UndoReading>>,
    /// 参数历史读数缓存：entry / num_entries 不变时不重复逐轨读 anchor。
    undo_reading_cache: std::sync::Mutex<Option<write::UndoReading>>,
    /// 本实例**持有**一个节拍引用（只有它为真时才在析构里减计数）。
    host_timer_held: std::sync::atomic::AtomicBool,
    /// 节拍此刻是否挂着（不论是谁挂的）。`refresh_host_transport_tick` 读它决定要不要自愈。
    host_timer_ok: std::sync::atomic::AtomicBool,
    /// 挂节拍用的宿主入口（`plugin_register`）；`None` = 宿主没提供，自愈无从谈起。
    plugin_register: Option<PluginRegister>,
    /// 下一次允许重试挂节的时刻（退避，避免 50 Hz 地撞宿主）。
    host_timer_retry_at: std::sync::Mutex<Option<std::time::Instant>>,
    /// 到这个时刻（Unix 毫秒）之前不再尝试投递 —— 见 `on_host` 的熔断说明。
    host_unreachable_until: std::sync::atomic::AtomicU64,
    /// 已经踢过峰值的 item GUID（最近 [`Self::peaks_kicked`] 记忆的那几条）。
    ///
    /// 【为什么记】"每次导入恰好一行 `[import] peaks`"是可读的契约；同一条 item 被
    /// 重复请求（重试、二次回执）本身无害，但会把这条契约变成噪声。容量很小，见
    /// `KICKED_PEAKS_MEMORY`。
    kicked_peaks: std::sync::Mutex<std::collections::VecDeque<String>>,
    /// 本会话里**插件为每条 item 写过的自动交叉淡化长度**（item GUID → 两侧秒数）。
    ///
    /// 【为什么需要这份记录】REAPER 的 `D_FADEINLEN_AUTO` / `D_FADEOUTLEN_AUTO` 是**同一个
    /// 位置**：插件写进去的值、和 REAPER 按工程级 auto-crossfade 自己写进去的值，落点
    /// 完全一样。不记"我上次写的是什么"，回读时就分不出"用户改了"与"REAPER 又自作主张
    /// 了一次"，只能把后者当真 —— 那正是"关掉自动交叉淡化后包络先闪一下"的成因。
    ///
    /// 【为什么不做持久化】冷加载时插件没有任何写入记录，此时宿主值就是工程的真实状态
    /// （播种而不是覆盖）；一旦本会话里写过，插件就是权威。
    auto_fade_intent: std::sync::Mutex<std::collections::BTreeMap<String, (f64, f64)>>,
    /// 已解析的宿主动作号（键 = 登记的回退命令号）。
    ///
    /// 【为什么必须缓存】解析一次要枚举几千条动作（每条一次宿主调用）；而"建一条 take
    /// 音高包络"是用户点一次就走的路径，不该每次都把动作表扫一遍。动作表在进程内是静态的。
    action_ids: std::sync::Mutex<std::collections::BTreeMap<i32, i32>>,
}

impl NativeHost {
    /// 适配器绑定的线程（宿主查询必须回到这个线程）。
    ///
    /// 【为什么需要公开】`component_set_active` 要在另一个线程上判断"是否该用
    /// 同一个宿主接口重建适配器"；没有这个读数就只能猜。
    pub(crate) fn bound_thread(&self) -> std::thread::ThreadId {
        self.thread
    }

    /// 宿主节拍此刻挂着吗。
    pub(crate) fn host_timer_attached(&self) -> bool {
        self.host_timer_ok
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// 再试一次挂载宿主节拍（幂等；5 秒退避）。
    ///
    /// 【为什么需要它】`acquire` 只在 `from_context` 里调用一次，失败就只剩一行 WARN。
    /// 而"节拍没挂上"的后果是**每次宿主调用白等 250 ms 再熔断** —— 光标不跟手、
    /// 清单不刷新，全都长这个样子。视图定时器是唯一还会跑的节拍，让它每 5 秒补一次。
    pub(crate) fn ensure_host_timer(&self) {
        if self
            .host_timer_ok
            .load(std::sync::atomic::Ordering::Acquire)
        {
            return;
        }
        let Some(register) = self.plugin_register else {
            return;
        };
        {
            let mut next = self
                .host_timer_retry_at
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let now = std::time::Instant::now();
            if next.is_some_and(|at| now < at) {
                return;
            }
            *next = Some(now + std::time::Duration::from_secs(5));
        }
        // 【为什么先看"别人挂没挂"】节拍是进程级的：另一个实例可能已经挂上了。
        // 那时我们只需要知道"泵在跑"，不需要也不应该再持一个引用（否则析构时会
        // 把别人的节拍摘掉 —— 见 `host_timer::acquire` 的返回值约定）。
        if host_timer::attached() {
            self.host_timer_ok
                .store(true, std::sync::atomic::Ordering::Release);
            return;
        }
        if host_timer::acquire(register) {
            self.host_timer_held
                .store(true, std::sync::atomic::Ordering::Release);
            self.host_timer_ok
                .store(true, std::sync::atomic::Ordering::Release);
            log::warn!("[reaper-host] host-thread pump re-attached by the view timer");
        }
    }

    /// 宿主用哪一套淡化轴（`Some(true)` = 7.81+ 的连续 curvature/S 两轴）。
    ///
    /// 【为什么需要公开】"能不能编辑淡变形状"取决于它：旧轴写 `C_FADE*SHAPE`，
    /// 新轴由两个连续参数决定形状。前端要据此决定摆预设按钮还是连续滑杆。
    /// `None` = 版本串读不出来 → 只读。
    pub(crate) fn fade_axes_v2(&self) -> Option<bool> {
        self.fade_axes_v2
    }

    /// 多 take 枚举入口；`None` = 宿主没提供，调用方退回单 active take。
    pub(super) fn take_enum(&self) -> Option<&TakeEnumApi> {
        self.take_enum.as_ref()
    }

    /// 宿主原始版本串（诊断包用）；读不出来时为 `None`。
    pub(crate) fn app_version(&self) -> Option<&str> {
        self.app_version.as_deref()
    }
}

/// REAPER 适配器的后端身份与能力。
///
/// 【为什么能力位从既有谓词派生，而不是再列一遍 `Option`】这些谓词（`can_edit_clips` /
/// `can_split_clips` / …）已经是"能不能用"的唯一出处，前端与命令分派都读它们。这里
/// 只是把同一批判据翻译成宿主无关的 [`HostCapabilities`]，避免出现第二份会漂移的副本。
/// 析构时把宿主节拍摘掉 —— 回调指针指向本模块的代码，模块卸载后再被调用就是崩溃。
impl Drop for NativeHost {
    fn drop(&mut self) {
        if self
            .host_timer_held
            .swap(false, std::sync::atomic::Ordering::AcqRel)
        {
            host_timer::release();
        }
    }
}
impl hifishifter_kernel::editor::host::EditorHost for NativeHost {
    fn kind(&self) -> hifishifter_kernel::editor::host::HostKind {
        hifishifter_kernel::editor::host::HostKind::Reaper
    }

    fn capabilities(&self) -> hifishifter_kernel::editor::host::HostCapabilities {
        // 读缓存里的位置（不发宿主调用）：能力位由 bootstrap 与每个命令分派点读取，
        // 频率远高于清单枚举，而位置在同一条刷新链上刚刚求值过（见 `resolve_placement`）。
        self.capabilities_for(self.placement())
    }

    fn app_version(&self) -> Option<&str> {
        self.app_version.as_deref()
    }
}

impl NativeHost {
    /// 按**放置位置**派生的能力位：同一份宿主 API 在两种位置下能做的事不同。
    ///
    /// 【为什么必须按位置派生】能力位此前只看"这族 API 在不在"，于是 take FX 下前端
    /// 仍然露出导入 / 建轨 / 剪贴板入口 —— 而这三条的**目标对象**（本轨、新轨、item
    /// 副本）对 take FX 实例根本不成立：导入的 item 不属于本实例的 ARA 内容，剪贴板
    /// 复制还会把 `<TAKEFX>` 块整块复制出去（宿主会在目标 item 上新建第二个实例）。
    /// 露出一个注定失败的入口，比藏起来更坏：用户会以为是插件坏了。
    ///
    /// 【take 音高为什么**不**关】真机实测：take 音高在源级生效、早于 take FX，**不会**再对 take FX 的输出移调，也不会
    /// 叠加到插件自己的渲染上。于是"转换成 take 包络"在两种位置下是同一条语义 ——
    /// 只复制、不补偿。关掉它等于凭空砍掉一个本来正确的功能。
    pub(crate) fn capabilities_for(
        &self,
        placement: HostPlacement,
    ) -> hifishifter_kernel::editor::host::HostCapabilities {
        let take_fx = placement.is_take_fx();
        hifishifter_kernel::editor::host::HostCapabilities {
            transport: self.transport.is_some(),
            clip_geometry: self.geometry.is_some(),
            clip_write: self.can_edit_clips(),
            split: self.can_split_clips(),
            undo_stack: self.has_project_history(),
            // 【take FX 下为什么关掉这三项】见上面说明：目标对象不成立。
            media_import: self.can_import_audio() && !take_fx,
            track_create: self.can_create_audio_track() && !take_fx,
            item_clipboard: self.can_clipboard_items() && !take_fx,
            // Item / take 增益写回走与几何相同的宿主写 API；没有写能力时
            // 前端必须把旋钮置灰，而不是显示一个点了会失败的 0 dB。
            clip_item_gain: self.can_edit_clips(),
            clip_take_gain: self.can_edit_clips(),
            // REAPER 轨道 D_VOL 的读写尚未接入原生适配器：这一位诚实地
            // 报 false，避免插件推子看起来能调、实际被宿主再乘一遍。
            track_volume: false,
            clip_reverse: self.can_reverse_clips(),
            take_pitch_bridge: self.can_bridge_take_pitch(),
            fade_axes: self.fade_axes_v2.is_some(),
            // 导出与宿主无关：两条后端都只读授权 PCM 再写用户选定的文件。
            export_audio: true,
            export_data: true,
            midi_read: self.can_read_midi(),
            // midi_create 仍然不能在 take FX 下做：它要凭空建 item。
            midi_create: self.can_create_midi() && !take_fx,
            /*
             * 【为什么 midi_write 不再排除 take FX】MIDI 写回的目标是**绑定的 take**，
             * 而 take FX 的 parent(2) 就是那条 take —— 正常路径。此前把 take FX 关掉，
             * 等于把 REAPER 里最常见的 ARA 插入位置整个标成只读：用户在 take FX
             * 上装插件，MIDI 片段一律不可编辑。
             */
            midi_write: self.can_write_midi(),
            midi_bake: self.can_create_midi() && self.can_write_midi() && !take_fx,
            // split 还要 source_path 非空；那一条是**内容事实**，命令层在运行时判。
            midi_split_tracks: self.can_create_midi() && self.can_write_midi() && !take_fx,
            // 本地 MIDI 片段只在 Capture（插件自有时间线）成立；REAPER 走宿主 MIDI item。
            midi_create_local: false,
            tempo_map_write: self.can_write_tempo_map(),
            // 【为什么恒为 false】REAPER 走的是原生扩展 + ARA，素材由 ARA 逐个 region
            // 授权。Capture 是"宿主不给片段几何时"的替代通路，两者不会同时成立；
            // 声明 true 会让前端在 REAPER 上也露出录制入口，而它录进来的东西
            // 会和 ARA 已经提供的 region 打架。
            capture: false,
            // 【为什么只报 params-only】解析器已经下沉到 hifishifter-clipboard，
            // 参数线粘贴在插件里完整可用；而"粘贴整个 VS 工程"要建轨 + 建 item +
            // 导入媒体，这条通路在插件侧尚未实现。报 full 会让用户点下去得到一个
            // 必然失败的工程入口 —— 能力位必须说真话。
            vs_clipboard:
                hifishifter_kernel::editor::host::VsClipboardCapability::plugin_platform_default(),
        }
    }
}
/// 每次外部调用前后重检；Arc/FUnknown引用不保活project/item/take。
fn checked<T>(
    authorized: &(impl Fn() -> bool + ?Sized),
    call: impl FnOnce() -> T,
) -> Result<T, String> {
    if !authorized() {
        return Err("host query authorization revoked".into());
    }
    let value = call();
    if !authorized() {
        return Err("host query authorization revoked by reentry".into());
    }
    Ok(value)
}
impl NativeHost {
    /// 本实例在宿主里此刻是否被旁通（判据与三态语义见 [fx_state]）。
    ///
    /// 【为什么必须回到宿主线程】`TrackFX_*` 与 `GetMediaTrackInfo_Value` 只认宿主自己的
    /// 线程；在别的线程上调用会投递并原地等它完成 —— 与其余宿主查询同一纪律。
    ///
    /// 【为什么找不到就报 Unknown】"这条轨上没有本插件的 FX"可能是宿主改了显示名，
    /// 也可能这个实例根本不是挂在轨道上的（Capture 形态）。两种情况下替用户断言
    /// "你旁通了"都会让本该出声的实例静音。
    pub(crate) fn fx_bypass_state(&self, authorized: &impl Fn() -> bool) -> FxBypass {
        if std::thread::current().id() != self.thread {
            return self
                .on_host(|| self.fx_bypass_state(authorized))
                .unwrap_or(FxBypass::Unknown);
        }
        let Some(api) = self.fx_state.as_ref() else {
            return FxBypass::Unknown;
        };
        // 【为什么这里可能要求值】旁通采样是**最高频**的那条路径（100 ms），而放置位置
        // 平时由绑定/清单刷新求值。二者之间可能隔着一个"用户刚把 FX 从轨道剪到 take 上"
        // 的窗口 —— 那时缓存还是旧的，读到的会是另一条链。惰性求值把那个窗口关掉：
        // 没求值过就先探一次（只探一次，之后走缓存）。
        let placement = if self.placement_resolved() {
            self.placement()
        } else {
            self.resolve_placement(&[], authorized)
        };
        // 【为什么每条链都重取一次直接 parent】缓存里存的是求值那一刻的指针，而宿主
        // 可能已经把 item/take 删掉。两个选择器恰好都是"强身份"：轨道 FX 的直接父是
        // 轨道、take FX 的直接父是 take —— 重取一次拿到的对象与缓存指向**同一个**，
        // 但一定还活着（取不到就退回缓存值，并多半在 `ValidatePtr2` 之后读成 Unknown，
        // 绝不会去读另一条链）。
        let pointer = self._interface.0 as *mut c_void;
        let table = unsafe { &**pointer.cast::<*const HostVtbl>() };
        let fresh = |selector: u32, fallback: usize| -> *mut c_void {
            let parent = checked(authorized, || unsafe { (table.parent)(pointer, selector) })
                .unwrap_or(std::ptr::null_mut());
            if parent.is_null() {
                fallback as *mut c_void
            } else {
                parent
            }
        };
        match placement {
            HostPlacement::TrackFx { track } => {
                let track = self.live_chain_owner(fresh(1, track), c"MediaTrack*", authorized);
                let Some(track) = track else {
                    return FxBypass::Unknown;
                };
                let chain = fx_state::TrackChain::new(&api.track, track, authorized);
                self.record_bypass_reading("track", placement, &chain)
            }
            HostPlacement::TakeFx { take, .. } => {
                // 【为什么查不到就直接 Unknown】不得回退到轨道链 —— 那是"读别人的开关"。
                let Some(take_api) = api.take.as_ref() else {
                    return FxBypass::Unknown;
                };
                let take = self.live_chain_owner(fresh(2, take), c"MediaItem_Take*", authorized);
                let Some(take) = take else {
                    return FxBypass::Unknown;
                };
                let chain = fx_state::TakeChain::new(take_api, take, authorized);
                self.record_bypass_reading("take", placement, &chain)
            }
            HostPlacement::Unbound => FxBypass::Unknown,
        }
    }

    /// 读一条链并把"凭什么"记下来，供日志与诊断回答"为什么是这个结论"。
    ///
    /// 【为什么要把四位事实存下来】旁通门判错的两种后果（静音 / 白跑 CPU）在日志里都只
    /// 表现为一行结论差异。结论一致但事实不同（例如 `gate=unknown` 与 `gate=open`）
    /// 恰恰是排查的分岔点 —— take FX 那次静音的全部证据就是"整链总开关读到 0"。
    fn record_bypass_reading(
        &self,
        chain_kind: &str,
        placement: HostPlacement,
        chain: &dyn fx_state::FxChain,
    ) -> FxBypass {
        let reading = match fx_state::read_chain(chain, crate::CLASS_NAME) {
            Ok(reading) => reading,
            Err(error) => {
                *self.bypass_note.lock_or_recover() = format!("{chain_kind} chain: {error}");
                return FxBypass::Unknown;
            }
        };
        *self.bypass_note.lock_or_recover() = format!(
            "{}; {} chain: {}",
            placement.as_str(),
            chain_kind,
            reading.summary()
        );
        reading.verdict
    }

    /// 上一次旁通读数的"凭什么"，形如
    /// `take-fx; take chain: found=1/1 enabled=1 offline=0 gate=unknown`。
    ///
    /// 只在结论变化时被 `render::extension::roles` 写进日志，于是稳态下仍然只有一行。
    pub(crate) fn host_bypass_note(&self) -> String {
        self.bypass_note.lock_or_recover().clone()
    }

    /// 从真实host context QI；parent(3)是所属project，不使用当前活动project或按轨名猜归属。
    /// # Safety
    /// context是初始化期间可读的活FUnknown；host在该 owning reference期间保持接口/API有效。
    pub unsafe fn from_context(
        context: *mut c_void,
        authorized: impl Fn() -> bool,
    ) -> Option<Self> {
        if context.is_null() || !authorized() {
            return None;
        }
        // 【为什么用 platform_iid 而不是 uid_guid】queryInterface 逐字节比较 IID，而
        // VST3 的 INLINE_UID 按 COM_COMPATIBLE 展开成两种布局：Windows 是 COM/GUID，
        // Linux / macOS 是每字大端（见 vst3.rs 的 platform_iid）。此前这里写死 COM 布局，
        // 于是 Linux 上这一查**从未命中**，症状是"插件能加载、但 ARA 永远拿不到 item"。
        let mut pointer = std::ptr::null_mut();
        let mut result = unsafe {
            ((**context.cast::<*const UnknownVtbl>()).query)(
                context,
                platform_iid(IID).as_ptr(),
                &mut pointer,
            )
        };
        // 【为什么还要试另一种布局】转发层（Wine / CrossOver / wrapper 进程）可能按它
        // 自己那一套比较 IID。这种宿主是少数，但"悄悄能跑"与"悄悄不能跑"一样难查 ——
        // 命中时记一行，让它变成可读事实。
        if pointer.is_null() {
            result = unsafe {
                ((**context.cast::<*const UnknownVtbl>()).query)(
                    context,
                    alternate_iid(IID).as_ptr(),
                    &mut pointer,
                )
            };
            if !pointer.is_null() {
                crate::log_line(
                    "[reaper-host] the host answers in the alternate IID layout \
                     (platform_iid missed; forwarding layer?)",
                );
            }
        }
        if result != K_RESULT_OK || pointer.is_null() {
            crate::log_line(&format!(
                "[reaper-host] QI result={result} interface={} (iid layout={}, tried both)",
                !pointer.is_null(),
                crate::vst3_abi::iid_layout()
            ));
            return None;
        }
        let interface = Interface(pointer as usize);
        crate::log_line("[reaper-host] QI succeeded");
        if !authorized() {
            return None;
        }
        let table = unsafe { &**pointer.cast::<*const HostVtbl>() };
        let project = checked(&authorized, || unsafe { (table.parent)(pointer, 3) }).ok()?;
        if project.is_null() {
            // 实测initialize尚未挂接project；保留拥有引用的接口，稍后只沿同一直接parent绑定。
            crate::log_line(
                "[reaper-host] initialization parent(project) pending; retaining host interface",
            );
        }
        let api = |name: &std::ffi::CStr| {
            checked(&authorized, || unsafe {
                (table.api)(pointer, name.as_ptr())
            })
        };
        // SAFETY: 每个名字/类型来自锁定官方头，缺API仅使对应可选能力不可用。
        macro_rules! lookup {
            ($name:expr,$ty:ty) => {{
                let p = api($name).ok()?;
                if p.is_null() {
                    None
                } else {
                    Some(unsafe { std::mem::transmute::<*mut c_void, $ty>(p) })
                }
            }};
        }
        let position = lookup!(c"GetPlayPositionEx", Position);
        let cursor = lookup!(c"GetCursorPositionEx", Position);
        let state = lookup!(c"GetPlayStateEx", PlayState);
        let seek_edit_cur = lookup!(c"SetEditCurPos2", SetEditCurPos2);
        let transport = position
            .zip(cursor)
            .zip(state)
            .map(|((position, cursor), state)| Transport {
                position,
                cursor,
                state,
            });
        let validate = lookup!(c"ValidatePtr2", Validate);
        // 官方GetAppVersion返回静态版本字符串，只有已知版本才选择新/旧淡化轴。
        let version = lookup!(c"GetAppVersion", AppVersion);
        let app_version = version
            .and_then(|getter| checked(&authorized, || unsafe { getter() }).ok())
            .filter(|value| !value.is_null())
            .and_then(|value| unsafe { std::ffi::CStr::from_ptr(value) }.to_str().ok())
            .map(str::to_owned);
        let fade_axes_v2 = app_version.as_deref().and_then(new_fade_axes);
        let item = lookup!(c"GetMediaItemTake_Item", TakeItem);
        let item_value = lookup!(c"GetMediaItemInfo_Value", Value);
        let take_value = lookup!(c"GetMediaItemTakeInfo_Value", Value);
        let item_guid = lookup!(c"GetSetMediaItemInfo_String", Guid);
        let take_guid = lookup!(c"GetSetMediaItemTakeInfo_String", Guid);
        let count = lookup!(c"GetTakeNumStretchMarkers", PlayState);
        let marker = lookup!(c"GetTakeStretchMarker", Marker);
        let slope = lookup!(c"GetTakeStretchMarkerSlope", Slope);
        let change = lookup!(c"GetProjectStateChangeCount", PlayState);
        // 多 take 枚举：两个函数必须同时存在才算"能列 take"；方向读取再单独可选。
        // 官方头文件（`reaper_plugin_functions.h`）逐条核实过签名：
        // `int GetMediaItemNumTakes(MediaItem*)` / `MediaItem_Take* GetMediaItemTake(MediaItem*, int)`。
        // 文件名读取器与方向读取器独立可选（各自降级），但都在函数体的 `Option` 上下文里查。
        let source_file_name = lookup!(c"GetMediaSourceFileName", SourceFileName);
        let source_length = lookup!(c"GetMediaSourceLength", media::SourceLength);
        let take_direction = lookup!(c"GetMediaItemTake_Source", TakeSource)
            .zip(lookup!(c"PCM_Source_GetSectionInfo", SectionInfo))
            .map(|(source, section)| TakeDirectionApi {
                source,
                section,
                filename: source_file_name,
                length: source_length,
            });
        let take_enum = lookup!(c"GetMediaItemNumTakes", TakeCount)
            .zip(lookup!(c"GetMediaItemTake", TakeAt))
            .map(|(count, at)| TakeEnumApi {
                count,
                at,
                direction: take_direction,
            });
        // MIDI 读能力的最小束：缺任一必需函数就整体为 None，前端据此置灰，
        // 而不是在用户点击后才撞一条半途失败。
        let midi = match (
            lookup!(c"TakeIsMIDI", midi::TakeIsMidi),
            lookup!(c"MIDI_CountEvts", midi::MidiCountEvts),
            lookup!(c"MIDI_GetNote", midi::MidiGetNote),
            lookup!(c"MIDI_GetAllEvts", midi::MidiGetAllEvts),
            lookup!(c"MIDI_GetProjTimeFromPPQPos", midi::MidiProjTimeFromPpq),
            lookup!(c"GetActiveTake", midi::ActiveTake),
        ) {
            (
                Some(take_is_midi),
                Some(count),
                Some(get_note),
                Some(get_all),
                Some(proj_time),
                active_take,
            ) => Some(midi::MidiApi {
                active_take,
                take_is_midi,
                count,
                get_note,
                get_all,
                set_all: lookup!(c"MIDI_SetAllEvts", midi::MidiSetAllEvts),
                hash: lookup!(c"MIDI_GetHash", midi::MidiGetHash),
                proj_time_from_ppq: proj_time,
                ppq_from_proj_time: lookup!(
                    c"MIDI_GetPPQPosFromProjTime",
                    midi::MidiPpqFromProjTime
                ),
                sort: lookup!(c"MIDI_Sort", midi::MidiSort),
                create_item: lookup!(c"CreateNewMIDIItemInProj", midi::CreateMidiItem),
                track_fx_instrument: lookup!(c"TrackFX_GetInstrument", midi::TrackFxInstrument),
            }),
            _ => None,
        };
        let tempo_map = match (
            lookup!(
                c"CountTempoTimeSigMarkers",
                tempo_map::CountTempoTimeSigMarkers
            ),
            lookup!(c"GetTempoTimeSigMarker", tempo_map::GetTempoTimeSigMarker),
        ) {
            (Some(count), Some(get)) => Some(tempo_map::TempoMapApi {
                count,
                get,
                set: lookup!(c"SetTempoTimeSigMarker", tempo_map::SetTempoTimeSigMarker),
                delete: lookup!(
                    c"DeleteTempoTimeSigMarker",
                    tempo_map::DeleteTempoTimeSigMarker
                ),
            }),
            _ => None,
        };
        let tracks = match (
            lookup!(c"InsertTrackInProject", media::InsertTrack),
            lookup!(c"CountTracks", media::CountTracks),
            lookup!(c"GetTrack", media::GetTrack),
            lookup!(c"TrackFX_AddByName", media::AddFx),
            lookup!(c"DeleteTrack", media::DeleteTrack),
            lookup!(c"CountTrackMediaItems", media::TrackCount),
            lookup!(c"TrackFX_GetCount", media::TrackCount),
            lookup!(c"TrackFX_GetFXGUID", media::FxGuid),
        ) {
            (
                Some(insert),
                Some(count),
                Some(get),
                Some(add_fx),
                Some(delete),
                Some(item_count),
                Some(fx_count),
                Some(fx_guid),
            ) => Some(media::NewTrackApi {
                insert,
                count,
                get,
                add_fx,
                delete,
                item_count,
                fx_count,
                fx_guid,
            }),
            _ => None,
        };
        let extended_media = Some(media::ExtendedMedia {
            picker: lookup!(c"GetUserFileName", media::MultiPicker),
            tracks,
        });
        // `PCM_Source_BuildPeaks` 是**增强项**：缺了导入照常成立，只是波形要等宿主自己
        // 高兴才出现（见 `media::HostTrackTarget::kick_peaks`）。与下面那三个同理，
        // 它必须在 `match` 之前单独取，否则 `lookup!` 的 `?` 会把"缺一个可选入口"
        // 升级成"整个媒体 API 不可用"。
        let build_peaks = lookup!(c"PCM_Source_BuildPeaks", media::BuildPeaks);
        // 【为什么先取再配对】`lookup!` 内部用 `?` 提前返回，写进 match 臂里会把
        // "可选符号缺失" 变成"整个媒体 API 不可用"。这三个是**增强项**：缺任何一个，
        // 导入本身仍然成立，只是少了 take 侧的自检。
        let take_extras = (
            lookup!(c"SetActiveTake", media::SetActiveTake),
            lookup!(c"CountTakes", media::CountTakes),
            lookup!(c"GetSetMediaItemTakeInfo_String", media::TakeString),
        );
        let media = match (
            lookup!(c"PCM_Source_CreateFromFileEx", media::CreateSource),
            lookup!(c"PCM_Source_Destroy", media::DestroySource),
            lookup!(c"GetMediaSourceLength", media::SourceLength),
            lookup!(c"AddMediaItemToTrack", media::CreateItem),
            lookup!(c"AddTakeToMediaItem", media::CreateTake),
            lookup!(c"GetSetMediaItemTakeInfo", media::TakeInfo),
            lookup!(c"DeleteTrackMediaItem", media::DeleteItem),
            lookup!(c"GetSetMediaTrackInfo_String", Guid),
            lookup!(c"GetUserFileNameForRead", media::FilePicker),
        ) {
            (
                Some(create_source),
                Some(destroy_source),
                Some(length),
                Some(create_item),
                Some(create_take),
                Some(take_info),
                Some(delete_item),
                Some(track_guid),
                Some(picker),
            ) => Some(media::MediaApi {
                create_source,
                destroy_source,
                length,
                create_item,
                create_take,
                take_info,
                delete_item,
                track_guid,
                picker,
                set_active_take: take_extras.0,
                count_takes: take_extras.1,
                take_string: take_extras.2,
                build_peaks,
            }),
            _ => None,
        };
        let history = match (
            lookup!(c"Undo_DoUndo2", write::UndoAction),
            lookup!(c"Undo_DoRedo2", write::UndoAction),
            lookup!(c"Undo_CanUndo2", write::UndoLabel),
            lookup!(c"Undo_CanRedo2", write::UndoLabel),
            lookup!(c"Undo_GetCurEntry", write::UndoAction),
            lookup!(c"Undo_GetNumEntries", write::UndoAction),
            lookup!(c"Undo_GetEntryDesc", write::UndoEntry),
        ) {
            (
                Some(undo),
                Some(redo),
                Some(can_undo),
                Some(can_redo),
                Some(current),
                Some(count),
                Some(entry),
            ) => Some(write::HistoryApi {
                undo,
                redo,
                can_undo,
                can_redo,
                current,
                count,
                entry,
            }),
            _ => None,
        };
        let split = lookup!(c"SplitMediaItem", write::Split)
            .zip(lookup!(c"GetActiveTake", write::Track))
            .map(|(split, active_take)| write::SplitApi { split, active_take });
        let item_state = match (
            lookup!(c"GetItemStateChunk", item_chunk::GetChunk),
            lookup!(c"SetItemStateChunk", item_chunk::SetChunk),
            lookup!(c"genGuid", item_chunk::GenGuid),
            lookup!(c"guidToString", item_chunk::GuidString),
        ) {
            (Some(get), Some(set), Some(generate), Some(stringify)) => {
                Some(item_chunk::ItemStateApi {
                    get,
                    set,
                    generate,
                    stringify,
                })
            }
            _ => None,
        };
        // item → 宿主轨：写能力束要用它，**读**路径（take FX 的清单作用域）也要它，
        // 因此单独留一份，不跟着写能力一起消失。
        let item_track = lookup!(c"GetMediaItem_Track", write::Track);
        let write = match (
            lookup!(c"SetMediaItemInfo_Value", write::SetValue),
            lookup!(c"SetMediaItemTakeInfo_Value", write::SetValue),
            lookup!(c"GetSetMediaItemTakeInfo_String", write::SetString),
            item_track,
            lookup!(c"MoveMediaItemToTrack", write::Move),
            lookup!(c"Undo_BeginBlock2", write::Begin),
            lookup!(c"Undo_EndBlock2", write::End),
            lookup!(c"UpdateItemInProject", write::Update),
            lookup!(c"UpdateArrange", write::Arrange),
        ) {
            (
                Some(set_item),
                Some(set_take),
                Some(set_take_string),
                Some(item_track),
                Some(move_item),
                Some(begin),
                Some(end),
                Some(update),
                Some(arrange),
            ) => Some(write::WriteApi {
                set_item,
                set_take,
                set_take_string,
                item_track,
                move_item,
                begin,
                end,
                update,
                arrange,
            }),
            _ => None,
        };
        let geometry = match (
            validate, item, item_value, take_value, item_guid, take_guid, count, marker, slope,
            change,
        ) {
            (
                Some(validate),
                Some(item),
                Some(item_value),
                Some(take_value),
                Some(item_guid),
                Some(take_guid),
                Some(count),
                Some(marker),
                Some(slope),
                Some(change),
            ) => Some(GeometryApi {
                validate,
                item,
                item_value,
                take_value,
                item_guid,
                take_guid,
                count,
                marker,
                slope,
                change,
            }),
            _ => None,
        };
        // 轨道组只读入口：刻意**不**复用 `media::NewTrackApi` 的 CountTracks/GetTrack ——
        // 那一束是"允许新建轨道"才齐备的，把读清单耦合上去会让只读能力随写能力一起消失。
        let folder = match (
            lookup!(c"CountTracks", folder::CountTracks),
            lookup!(c"GetTrack", folder::GetTrack),
            lookup!(c"GetMediaTrackInfo_Value", folder::TrackValue),
            lookup!(c"GetSetMediaTrackInfo_String", folder::TrackText),
            lookup!(c"ValidatePtr2", folder::Validate),
            lookup!(c"GetProjectStateChangeCount", folder::ChangeCount),
        ) {
            (Some(count), Some(get), Some(value), Some(text), Some(validate), Some(change)) => {
                Some(folder::FolderApi {
                    count,
                    get,
                    value,
                    text,
                    validate,
                    change,
                })
            }
            _ => None,
        };
        let undo_anchor = lookup!(c"CountTracks", folder::CountTracks)
            .zip(lookup!(c"GetTrack", folder::GetTrack))
            .zip(lookup!(c"GetSetMediaTrackInfo_String", folder::TrackText))
            .map(|((count, get), text)| write::UndoAnchorApi { count, get, text });
        // FX 旁通读数：**每条链**各自四件，缺一不可（缺了就整体降级为 Unknown）。
        //
        // 【为什么 take 侧独立可选】`TakeFX_*` 是后来才进宿主的一族。缺它时 take 链上
        // 的实例一律 `Unknown` ⇒ 照常渲染（与改动前一致）；把它与轨道侧绑在一起，
        // 会让一个老宿主连轨道 FX 的旁通都读不出来。
        let track_chain = match (
            lookup!(c"TrackFX_GetCount", fx_state::FxCount),
            lookup!(c"TrackFX_GetEnabled", fx_state::FxEnabled),
            lookup!(c"TrackFX_GetOffline", fx_state::FxOffline),
            lookup!(c"TrackFX_GetFXName", fx_state::FxName),
            lookup!(c"GetMediaTrackInfo_Value", fx_state::TrackValue),
        ) {
            (Some(count), Some(enabled), Some(offline), Some(name), Some(track_value)) => {
                Some(fx_state::TrackChainApi {
                    count,
                    enabled,
                    offline,
                    name,
                    track_value,
                })
            }
            _ => None,
        };
        // 【take 侧只要四件】整链总开关**不在**这一族里（take 没有 `I_FXEN` 的对应物，
        // 见 `fx_state` 的模块文档）。少读一个不存在的参数，就少一次"宿主返回 0 ⇒ 我们
        // 当真的"的机会 —— take FX 下的整段静音正是这么来的。
        let take_chain = match (
            lookup!(c"TakeFX_GetCount", fx_state::FxCount),
            lookup!(c"TakeFX_GetEnabled", fx_state::FxEnabled),
            lookup!(c"TakeFX_GetOffline", fx_state::FxOffline),
            lookup!(c"TakeFX_GetFXName", fx_state::FxName),
        ) {
            (Some(count), Some(enabled), Some(offline), Some(name)) => {
                Some(fx_state::TakeChainApi {
                    count,
                    enabled,
                    offline,
                    name,
                })
            }
            _ => None,
        };
        let fx_state = track_chain.map(|track| fx_state::FxStateApi {
            track,
            take: take_chain,
        });
        let plugin_register = lookup!(c"plugin_register", PluginRegister);
        // 【为什么要在这里挂节拍】`from_context` 只在宿主的 model/UI 线程上被调用
        // （`setActive` / 初始化），而 `plugin_register` 的注册动作本身要求宿主线程。
        let host_timer_held = match plugin_register {
            Some(register) => host_timer::acquire(register),
            None => false,
        };
        Some(Self {
            _interface: interface,
            host_timer_held: std::sync::atomic::AtomicBool::new(host_timer_held),
            host_timer_ok: std::sync::atomic::AtomicBool::new(
                host_timer_held || host_timer::attached(),
            ),
            plugin_register,
            host_timer_retry_at: std::sync::Mutex::new(None),
            host_unreachable_until: std::sync::atomic::AtomicU64::new(0),
            thread: std::thread::current().id(),
            project: std::sync::atomic::AtomicUsize::new(project as usize),
            transport,
            seek_edit_cur,
            geometry,
            write,
            split,
            item_state,
            history,
            media,
            extended_media,
            midi,
            tempo_map,
            validate,
            fade_axes_v2,
            app_version,
            take_enum,
            folder,
            fx_state,
            placement: std::sync::Mutex::new(placement::PlacementCache::default()),
            placement_reported: std::sync::Mutex::new(None),
            bypass_note: std::sync::Mutex::new(String::new()),
            item_track,
            undo_entry_times: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            undo_anchor,
            undo_ends: std::sync::Mutex::new(Vec::new()),
            undo_cursor: std::sync::Mutex::new(None),
            undo_reading_cache: std::sync::Mutex::new(None),
            kicked_peaks: std::sync::Mutex::new(std::collections::VecDeque::new()),
            auto_fade_intent: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            action_ids: std::sync::Mutex::new(std::collections::BTreeMap::new()),
        })
    }
    /// 取一个宿主原生函数入口（用到才取，取不到就报错）。
    ///
    /// 【为什么按需查而不是在 `from_context` 里一次查齐】这些入口只服务"结构写回"那几条
    /// 冷路径（建 take 包络、翻方向、读包络），把它们塞进启动期的大 `match` 会让"缺一个
    /// 可选入口"决定整个适配器能不能建起来。这里反过来：缺了就只让那一条路失败。
    pub(super) fn native_api<T: Copy>(
        &self,
        name: &std::ffi::CStr,
        authorized: &(impl Fn() -> bool + ?Sized),
    ) -> Result<T, String> {
        let pointer = self._interface.0 as *mut c_void;
        // SAFETY: 接口在本对象生命周期内有效；函数表按 `HostVtbl` 的布局读取。
        let table = unsafe { &**pointer.cast::<*const HostVtbl>() };
        let function = checked(authorized, || unsafe {
            (table.api)(pointer, name.as_ptr())
        })?;
        if function.is_null() {
            return Err(format!(
                "REAPER API unavailable: {}",
                name.to_string_lossy()
            ));
        }
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&function) })
    }

    /// 这条 item 的自动交叉淡化**模型值**：本会话里插件写过就用插件的，否则用宿主播种。
    fn model_auto_fades(&self, item_id: &str, host_in: f64, host_out: f64) -> (f64, f64) {
        let Some((model_in, model_out)) = self
            .auto_fade_intent
            .lock_or_recover()
            .get(item_id)
            .copied()
        else {
            // 冷加载：本会话还没写过这条 item，宿主值就是工程的真实状态。
            return (host_in, host_out);
        };
        if (model_in - host_in).abs() > 1e-9 || (model_out - host_out).abs() > 1e-9 {
            // 【为什么是 Debug】它会在"宿主写了、我们还没写"的那一帧命中，是读数不是故障。
            // 键里带 item，避免一条 item 的漂移把另一条的读数吞掉。
            let key = format!("ara.host-auto-fade-drift:{item_id}");
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Debug,
                &key,
                format_args!(
                    "[ara] host auto-fade drifted from the model (item={item_id}, host={host_in:.3}/{host_out:.3}, model={model_in:.3}/{model_out:.3})"
                ),
            );
        }
        (model_in, model_out)
    }

    /// 记下"插件为这条 item 写下的自动交叉淡化"。下一次回读以它为准。
    pub(super) fn remember_auto_fades(&self, item_id: &str, auto_in: f64, auto_out: f64) {
        self.auto_fade_intent
            .lock_or_recover()
            .insert(item_id.to_owned(), (auto_in, auto_out));
    }

    /// 宿主撤销 / 重做 / 回放之后：本会话记住的 auto fade **目标**全部失效。
    ///
    /// 【为什么必须清】`model_auto_fades` 只要 map 里有这条 item 就返回缓存值、
    /// 完全不看宿主读数。宿主 undo 会恢复 `D_FADE*LEN_AUTO`，但没人清缓存 ⇒
    /// 模型仍用最后一次写下的值（常常是 0）⇒ 有效淡入退回手动值（用户看到
    /// 「撤销后回退到第 1 步的淡入长度」）。清掉之后回读走「冷加载」分支，
    /// 用宿主当前值播种 —— 那才是宿主撤销后的权威。
    pub(crate) fn forget_auto_fade_intents(&self) {
        self.auto_fade_intent.lock_or_recover().clear();
    }
    /// 这条 item 的峰值是不是已经被踢过了（见 `kicked_peaks`）。
    pub(super) fn peaks_kicked(&self, item_guid: &str) -> bool {
        self.kicked_peaks
            .lock_or_recover()
            .iter()
            .any(|known| known == item_guid)
    }

    /// 记住"这条 item 的峰值已经踢过"，并丢掉最旧的那条。
    pub(super) fn remember_peaks_kick(&self, item_guid: &str) {
        let mut known = self.kicked_peaks.lock_or_recover();
        if !known.iter().any(|entry| entry == item_guid) {
            known.push_back(item_guid.to_owned());
        }
        while known.len() > KICKED_PEAKS_MEMORY {
            known.pop_front();
        }
    }

    /// 当前线程是不是宿主绑定线程（model/UI 线程）。
    pub(crate) fn on_host_thread(&self) -> bool {
        std::thread::current().id() == self.thread
    }

    /// 把一次宿主调用投递到宿主线程并**原地等它完成**。
    ///
    /// 【为什么入口写的是 `if !on_host_thread() { return self.on_host(|| self.f(...))? }`
    /// 而不是把 `on_host` 塞进每个 `unsafe` 调用】宿主 API 只在**最外层**换一次线程
    /// 就够了：内层调用此时已经在宿主线程上，`on_host` 会直接内联执行，不再排队。
    /// 于是改造面收敛成"每个入口三行"，而不是"每处 API 调用一次编排"。
    ///
    /// 【为什么不需要 `Send` 边界之外的约束】见 `host::marshal::scoped`：投递方在
    /// 返回前始终阻塞，因此闭包借用的一切（`&self`、`&authorized`、参数）在整个执行
    /// 期间不可能被投递方同时访问。
    pub(crate) fn on_host<R: Send>(&self, job: impl FnOnce() -> R) -> Result<R, String> {
        if self.on_host_thread() {
            return Ok(job());
        }
        // 【为什么要熔断】宿主线程不来取任务时，每个入口都要白等 250 ms。编辑器的
        // 刷新一次要十来个宿主调用 —— 不熔断就是每个 tick 卡两秒半，界面直接死住。
        // 记住"刚才没人来取"，接下来一小段时间直接失败；宿主一旦恢复泵，窗口一过
        // 就自动重试。
        let now = unix_millis();
        if now
            < self
                .host_unreachable_until
                .load(std::sync::atomic::Ordering::Acquire)
        {
            return Err("the host thread is not pumping host calls right now".into());
        }
        match crate::host::marshal::scoped(self.thread, job) {
            Ok(value) => Ok(value),
            Err(error) => {
                if matches!(error, crate::host::marshal::HostThreadError::Unpicked) {
                    self.host_unreachable_until.store(
                        now.saturating_add(HOST_UNREACHABLE_BACKOFF_MS),
                        std::sync::atomic::Ordering::Release,
                    );
                    // 【为什么要单独落一行】这条错误会以命令失败的形式回到前端（`[cmd] ...
                    // failed: host thread did not pick ...`），但它真正描述的是**宿主没在
                    // 泵**：那条线程正卡在某处（可能正是我们自己）。一行带 `pending` 与
                    // `kind` 的读数让"谁在等谁"当场可读，而不是等下一次现场复盘。
                    static MARSHAL_TIMEOUTS: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    let total =
                        MARSHAL_TIMEOUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let callback = crate::host::reentrancy::current_callback();
                    let last_callback = crate::host::reentrancy::last_completed_callback();
                    hifishifter_kernel::log_limiter::emit_limited_key(
                        log::Level::Warn,
                        "host.marshal.timeout",
                        format_args!(
                            "[host] marshal timeout kind={} waited_ms={} pending={} pending_kinds={} host_callback={} age_ms={} last_callback={} last_ms={} total={}",
                            std::thread::current().name().unwrap_or("unnamed"),
                            crate::host::marshal::host_thread_timeout().as_millis(),
                            crate::host::marshal::pending(),
                            crate::host::marshal::pending_summary(),
                            callback.map(|value| value.0).unwrap_or("none"),
                            callback.map(|value| value.1).unwrap_or(0),
                            last_callback.map(|value| value.0).unwrap_or("none"),
                            last_callback.map(|value| value.1).unwrap_or(0),
                            total
                        ),
                    );
                }
                Err(error.message())
            }
        }
    }

    /// 项目延迟挂接只从同一个接口的直接parent取得；拒绝null，不借API的“当前项目”语义。
    /// 一旦绑定，不因用户切换活动tab而重新绑定；原线程与外部调用授权检查仍然执行。
    fn project(&self, authorized: &impl Fn() -> bool) -> Result<*mut c_void, String> {
        if !self.on_host_thread() {
            // 裸指针不是 `Send`；换成 `usize` 过边界，回来再还原。
            return self
                .on_host(|| self.project(authorized).map(|pointer| pointer as usize))?
                .map(|pointer| pointer as *mut c_void);
        }
        if std::thread::current().id() != self.thread {
            return Err("REAPER project queried outside its model/UI thread".into());
        }
        let known = self.project.load(std::sync::atomic::Ordering::Acquire);
        if known != 0 {
            return Ok(known as *mut c_void);
        }
        let pointer = self._interface.0 as *mut c_void;
        let table = unsafe { &**pointer.cast::<*const HostVtbl>() };
        let project = checked(authorized, || unsafe { (table.parent)(pointer, 3) })?;
        if project.is_null() {
            return Err("REAPER direct parent project not attached yet".into());
        }
        self.project
            .store(project as usize, std::sync::atomic::Ordering::Release);
        crate::log_line("[reaper-host] direct project attached on model/UI thread");
        Ok(project)
    }
    /// 原UI线程读取延迟补偿的实际听到位置；暂停保持play位置，完全停止才读edit cursor。
    pub fn sample(&self, authorized: impl Fn() -> bool) -> Result<(f64, bool), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.sample(authorized))?;
        }
        if std::thread::current().id() != self.thread {
            return Err("REAPER transport queried outside its model/UI thread".into());
        }
        let api = self
            .transport
            .as_ref()
            .ok_or("REAPER transport API unavailable")?;
        let project = self.project(&authorized)?;
        let valid = || -> Result<(), String> {
            if let Some(validate) = self.validate {
                if !checked(&authorized, || unsafe {
                    validate(project, project, c"ReaProject*".as_ptr())
                })? {
                    return Err("invalid REAPER project".into());
                }
            }
            Ok(())
        };
        valid()?;
        let state = checked(&authorized, || unsafe { (api.state)(project) })?;
        if state < 0 {
            return Err("invalid REAPER play state".into());
        }
        valid()?;
        let position = checked(&authorized, || unsafe {
            if state & 3 != 0 {
                (api.position)(project)
            } else {
                (api.cursor)(project)
            }
        })?;
        if !position.is_finite() {
            return Err("invalid REAPER project position".into());
        }
        valid()?;
        Ok((position, state & 1 != 0))
    }

    /// 用 REAPER 原生 `SetEditCurPos2` 把编辑光标移到 `position_sec`。
    ///
    /// 返回 `Ok(true)` = 已调用原生 API；`Ok(false)` = 宿主没提供这个入口，调用方
    /// 应退回 ARA 的 `requestSetPlaybackPosition`。
    ///
    /// 【为什么不能只用 ARA 定位】REAPER 7.85 上 `requestSetPlaybackPosition` 会把
    /// 停止态的传输层拉起来（实测 17.6 → 17.967 → 18.033 …）。`SetEditCurPos2` 的
    /// `seekplay=false` 是官方 API 对「只定位、不播放」的显式语义。
    pub(crate) fn set_edit_cursor(
        &self,
        position_sec: f64,
        authorized: &(impl Fn() -> bool + ?Sized),
    ) -> Result<bool, String> {
        if !position_sec.is_finite() {
            return Err("invalid REAPER edit cursor position".into());
        }
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.set_edit_cursor(position_sec, authorized))?;
        }
        let Some(set_edit_cur_pos2) = self.seek_edit_cur else {
            return Ok(false);
        };
        let project = self.project(&|| authorized())?;
        checked(authorized, || unsafe {
            set_edit_cur_pos2(project, position_sec, false, false)
        })?;
        Ok(true)
    }

    /// UI缓存只读变更token；负数/回绕合法，不假定单调，也不把counter当作take租约。
    pub(crate) fn geometry_revision(&self, authorized: impl Fn() -> bool) -> Result<i32, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.geometry_revision(authorized))?;
        }
        if std::thread::current().id() != self.thread {
            return Err("REAPER geometry queried outside its model/UI thread".into());
        }
        let api = self
            .geometry
            .as_ref()
            .ok_or("REAPER geometry API unavailable")?;
        let project = self.project(&authorized)?;
        // SAFETY: typed API来自核对过的官方头；每次查询前后重新检查调用者许可。
        if !checked(&authorized, || unsafe {
            (api.validate)(project, project, c"ReaProject*".as_ptr())
        })? {
            return Err("invalid REAPER project/type ownership".into());
        }
        checked(&authorized, || unsafe { (api.change)(project) })
    }
    /// 只接受直接parent(2) take；唯一ARA绑定由调用方冻结并在每个getter前后重检。
    pub fn geometry(
        &self,
        authorized: impl Fn() -> bool,
    ) -> Result<super::geometry::HostClipGeometry, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.geometry(authorized))?;
        }
        if std::thread::current().id() != self.thread {
            return Err("REAPER geometry queried outside its model/UI thread".into());
        }
        let pointer = self._interface.0 as *mut c_void;
        let table = unsafe { &**pointer.cast::<*const HostVtbl>() };
        let take = checked(&authorized, || unsafe { (table.parent)(pointer, 2) })?;
        self.geometry_for_take(take, authorized)
    }
    /// 读取一个 take 的方向与 SECTION 边界；读不出来时返回 `None`（**按正放、无段**）。
    ///
    /// 【为什么不报错】方向只是渲染输入的附加信息。为一个 take 读不到方向而让整份
    /// 清单失败，是把可选增强变成了硬依赖 —— 与 folder 展开同一条原则。
    ///
    /// 【读不到时按正放】官方头文件给了 `PCM_Source_GetSectionInfo(..., bool* revOut)`
    /// 这个**直接**的方向位（"If a section/reverse block, retrieves
    /// offset/len/reverse. return true if success"）。返回 false 表示"不是
    /// section/reverse 块"，此时按正放处理 —— 与 `loop_enabled` 同一纪律：读不到不
    /// 阻断渲染，也不制造一个用户无法处置的提示。
    pub(super) fn take_direction_facts(
        &self,
        take: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> Option<TakeDirectionFacts> {
        if !self.on_host_thread() {
            return self
                .on_host(|| self.take_direction_facts(take, authorized))
                .unwrap_or(None);
        }
        let api = self.take_enum.as_ref()?.direction.as_ref()?;
        let geometry = self.geometry.as_ref()?;
        let project = self.project(authorized).ok()?;
        let source = checked(authorized, || unsafe { (api.source)(take) }).ok()?;
        if source.is_null() {
            return None;
        }
        // 与其余宿主读取同一条纪律：源指针也先经 ValidatePtr2 核对归属。
        if !checked(authorized, || unsafe {
            (geometry.validate)(project, source, c"PCM_source*".as_ptr())
        })
        .ok()?
        {
            return None;
        }
        let mut offset = 0.0_f64;
        let mut length = 0.0_f64;
        let mut reversed = false;
        let ok = checked(authorized, || unsafe {
            (api.section)(source, &mut offset, &mut length, &mut reversed)
        })
        .ok()?;
        if !ok {
            return None;
        }
        // 【为什么把 offset/length 一起收回】它们此前被声明、传给宿主、然后丢弃 ——
        // 而它们是"这个 take 的可寻址源区间"，正是共享解算判定镜像轴所需的输入。
        // 长度非法（非有限 / ≤0）时按"无段"处理，不猜、不补默认值。
        let section = (offset.is_finite() && length.is_finite() && length > 0.0).then_some(
            hifishifter_kernel::take_geometry::SourceSection {
                start_sec: offset,
                length_sec: Some(length),
            },
        );
        Some(TakeDirectionFacts { reversed, section })
    }
    /// take 源文件的路径（`GetMediaSourceFileName`）。
    ///
    /// 【为什么需要它】`sync_host_takes` 的媒体嫁接此前只认 take GUID 相等；用户换成
    /// **同一个文件**的另一个 take（复制 take、切换 active take）时，新 GUID 与授权记录
    /// 不符 ⇒ 明明有音频却显示占位。文件名相同即可证明"同一份已授权 PCM"，可安全回退。
    ///
    /// 读不出来（API 缺失、源为空、路径为空）返回 `None` —— 调用方退回"宁可不挂"。
    /// 这份 take 的源**总时长**（秒）；读不出来返回 `None`。
    ///
    /// 与 [`Self::take_source_file_name`] 同一束 API（`GetMediaItemTake_Source`），
    /// 只是多查一个 `GetMediaSourceLength`。三条拒绝理由：
    ///   * 源为空指针 / 形状校验失败；
    ///   * 宿主把长度报成**四分音符**（`lengthIsQN`）—— 那不是秒，混进内核会把
    ///     120 BPM 下的一个四分音符当成 0.5 s；
    ///   * 长度非有限或非正。
    pub(super) fn take_source_length(
        &self,
        take: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> Option<f64> {
        if !self.on_host_thread() {
            return self
                .on_host(|| self.take_source_length(take, authorized))
                .unwrap_or(None);
        }
        let api = self.take_enum.as_ref()?.direction.as_ref()?;
        let length_of = api.length?;
        let geometry = self.geometry.as_ref()?;
        let project = self.project(authorized).ok()?;
        let source = checked(authorized, || unsafe { (api.source)(take) }).ok()?;
        if source.is_null() {
            return None;
        }
        if !checked(authorized, || unsafe {
            (geometry.validate)(project, source, c"PCM_source*".as_ptr())
        })
        .ok()?
        {
            return None;
        }
        let mut quarter_notes = false;
        let seconds = checked(authorized, || unsafe {
            length_of(source, &mut quarter_notes)
        })
        .ok()?;
        if quarter_notes || !seconds.is_finite() || seconds <= 0.0 {
            return None;
        }
        Some(seconds)
    }

    pub(super) fn take_source_file_name(
        &self,
        take: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> Option<String> {
        if !self.on_host_thread() {
            return self
                .on_host(|| self.take_source_file_name(take, authorized))
                .unwrap_or(None);
        }
        let api = self.take_enum.as_ref()?.direction.as_ref()?;
        let filename = api.filename?;
        let geometry = self.geometry.as_ref()?;
        let project = self.project(authorized).ok()?;
        let source = checked(authorized, || unsafe { (api.source)(take) }).ok()?;
        if source.is_null() {
            return None;
        }
        if !checked(authorized, || unsafe {
            (geometry.validate)(project, source, c"PCM_source*".as_ptr())
        })
        .ok()?
        {
            return None;
        }
        // 【为什么缓冲是 32 KiB 且截断即视为失败】`GetMediaSourceFileName` 不报告所需
        // 长度，只在缓冲不足时**静默截断**。截断出来的路径会成为一个"看起来合法、其实
        // 指向别处"的回退身份，比没有更坏 —— 它可能把另一份媒体嫁接上来。因此：
        // 缓冲按 Windows 扩展路径上限（32767 个宽字符，UTF-8 下最多约 128 KiB）留足；
        // 仍然找不到 NUL 终止符时**返回 None**，让调用方退回 GUID 身份，而不是用一个
        // 被截断的路径。
        let mut buffer = [0u8; 32768];
        checked(authorized, || unsafe {
            filename(source, buffer.as_mut_ptr().cast(), buffer.len() as i32)
        })
        .ok()?;
        let end = buffer.iter().position(|byte| *byte == 0)?;
        if end == 0 {
            return None;
        }
        std::str::from_utf8(&buffer[..end]).ok().map(str::to_owned)
    }
    /// MIDI take 的**宽松几何**。
    ///
    /// # 为什么需要一条独立路径
    ///
    /// 音频 take 的严格判据（\`D_PLAYRATE\` 非零、几何全有限、\`SECTION\`/PPQ 边界一致…）
    /// 对 MIDI take 并不成立：它没有音频源，空 take 的 \`D_LENGTH\` 可以是 0，部分宿主
    /// 版本还会把 \`D_PLAYRATE\` 报成 0。旧实现让这些字段走 \`?\`，于是**一个 MIDI
    /// item 的一个字段**就能让整条轨（甚至整个 owner）从清单里消失 —— 用户看到的是
    /// "同轨的音频 item 也不见了"。
    ///
    /// 这里只读 MIDI item 真正拥有的字段，其余按中性值填充。读不出来就退回中性值，
    /// **不返回 Err**：可读性差的字段不该把 item 变成不存在。
    fn geometry_for_midi_take(
        &self,
        take: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> Result<super::geometry::HostClipGeometry, String> {
        use super::geometry::HostClipGeometry;
        // 调用方（`geometry_for_take`）已经在宿主线程上；这里只做断言式守卫。
        if std::thread::current().id() != self.thread {
            return Err("REAPER geometry queried outside its model/UI thread".into());
        }
        let api = self
            .geometry
            .as_ref()
            .ok_or("REAPER geometry API unavailable")?;
        let project = self.project(authorized)?;
        let valid = |object, kind: &std::ffi::CStr| -> Result<(), String> {
            if checked(authorized, || unsafe {
                (api.validate)(project, object, kind.as_ptr())
            })? {
                Ok(())
            } else {
                Err("invalid REAPER project/type ownership".into())
            }
        };
        valid(project, c"ReaProject*")?;
        if take.is_null() {
            return Err("REAPER direct parent take unavailable".into());
        }
        valid(take, c"MediaItem_Take*")?;
        let item = checked(authorized, || unsafe { (api.item)(take) })?;
        if item.is_null() {
            return Err("REAPER take parent item unavailable".into());
        }
        valid(item, c"MediaItem*")?;
        let guid = |object, getter: Guid| -> Result<String, String> {
            let mut bytes = [0u8; 64];
            if !checked(authorized, || unsafe {
                getter(object, c"GUID".as_ptr(), bytes.as_mut_ptr().cast(), false)
            })? {
                return Err("REAPER GUID unavailable".into());
            }
            if bytes[38] != 0 || bytes[0] != b'{' || bytes[37] != b'}' {
                return Err("invalid REAPER GUID".into());
            }
            Ok(String::from_utf8_lossy(&bytes[..38]).into_owned())
        };
        let item_id = guid(item, api.item_guid)?;
        let take_id = guid(take, api.take_guid)?;
        // 读一个字段；非有限 / 读失败都退回中性值（MIDI 路径的纪律）。
        let item_kind = c"MediaItem*";
        let take_kind = c"MediaItem_Take*";
        let soft = |object: *mut c_void,
                    kind: &std::ffi::CStr,
                    getter: Value,
                    name: &std::ffi::CStr,
                    fallback: f64|
         -> f64 {
            if !checked(authorized, || unsafe {
                (api.validate)(project, object, kind.as_ptr())
            })
            .unwrap_or(false)
            {
                return fallback;
            }
            match checked(authorized, || unsafe { getter(object, name.as_ptr()) }) {
                Ok(value) if value.is_finite() => value,
                _ => fallback,
            }
        };
        let iv = |name: &std::ffi::CStr, fallback: f64| {
            soft(item, item_kind, api.item_value, name, fallback)
        };
        let tv = |name: &std::ffi::CStr, fallback: f64| {
            soft(take, take_kind, api.take_value, name, fallback)
        };
        let start_sec = iv(c"D_POSITION", 0.0);
        // 空 MIDI take 的 D_LENGTH 可以是 0：保留最小 1ms 而不是判错。
        let duration_sec = iv(c"D_LENGTH", 0.001).max(0.001);
        let source_start_sec = tv(c"D_STARTOFFS", 0.0);
        let play_rate_signed = tv(c"D_PLAYRATE", 1.0);
        let play_rate_signed = if play_rate_signed == 0.0 || !play_rate_signed.is_finite() {
            1.0
        } else {
            play_rate_signed
        };
        Ok(HostClipGeometry {
            item_id,
            take_id,
            start_sec,
            source_start_sec,
            duration_sec,
            snap_offset_sec: iv(c"D_SNAPOFFSET", 0.0),
            playback_rate: play_rate_signed.abs(),
            play_rate_signed,
            reversed: play_rate_signed < 0.0,
            section: None,
            preserve_pitch: false,
            channel_mode: 0,
            group_id: iv(c"I_GROUPID", 0.0) as i32,
            take_pitch: tv(c"D_PITCH", 0.0),
            item_timebase: 0,
            auto_stretch: false,
            muted: iv(c"B_MUTE", 0.0) != 0.0,
            loop_source: iv(c"B_LOOPSRC", 0.0) != 0.0,
            item_gain: 1.0,
            take_gain: 1.0,
            markers: Vec::new(),
            fade_in_sec: 0.0,
            fade_out_sec: 0.0,
            fade_in_shape: 0.0,
            fade_out_shape: 0.0,
            fade_in_dir: 0.0,
            fade_out_dir: 0.0,
            fade_in_dir_new: 0.0,
            fade_out_dir_new: 0.0,
            fade_in_dir2_new: 0.0,
            fade_out_dir2_new: 0.0,
            fade_axes_v2: self.fade_axes_v2,
            auto_fade_in_sec: 0.0,
            auto_fade_out_sec: 0.0,
            auto_fade_in_sec_host: 0.0,
            auto_fade_out_sec_host: 0.0,
            // 【MIDI item 没有源文件】这是正常形态，不是"读失败"。
            source_file_name: None,
            // MIDI 的"源长度"就是 take 自己的长度。
            source_length_sec: Some(duration_sec),
        })
    }

    /// UI显示清单中的take必须由真实parent轨道枚举取得，不能由JS传地址。
    fn geometry_for_take(
        &self,
        take: *mut c_void,
        authorized: impl Fn() -> bool,
    ) -> Result<super::geometry::HostClipGeometry, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.geometry_for_take(take, authorized))?;
        }
        use super::geometry::{HostClipGeometry, HostStretchMarker};
        if std::thread::current().id() != self.thread {
            return Err("REAPER geometry queried outside its model/UI thread".into());
        }
        let api = self
            .geometry
            .as_ref()
            .ok_or("REAPER geometry API unavailable")?;
        let project = self.project(&authorized)?;
        let valid = |object, kind: &std::ffi::CStr| -> Result<(), String> {
            if checked(&authorized, || unsafe {
                (api.validate)(project, object, kind.as_ptr())
            })? {
                Ok(())
            } else {
                Err("invalid REAPER project/type ownership".into())
            }
        };
        valid(project, c"ReaProject*")?;
        let before = checked(&authorized, || unsafe { (api.change)(project) })?;
        if take.is_null() {
            return Err("REAPER direct parent take unavailable".into());
        }
        valid(take, c"MediaItem_Take*")?;
        /*
         * 【MIDI take 走宽松路径】音频 take 的严格判据（D_PLAYRATE 非零、非有限几何、
         * SECTION/PPQ 边界…）对 MIDI take 不成立：它没有音频源，空 take 的 D_LENGTH
         * 可以是 0，某些宿主版本还会把 D_PLAYRATE 报成 0。旧实现让这些字段走 `?`，
         * 于是**一个 MIDI item 的一个字段**能让整条轨、甚至整个 owner 从清单里消失。
         */
        if self.midi.as_ref().is_some_and(|midi| {
            checked(&authorized, || unsafe { (midi.take_is_midi)(take) }).unwrap_or(false)
        }) {
            return self.geometry_for_midi_take(take, &authorized);
        }
        let item = checked(&authorized, || unsafe { (api.item)(take) })?;
        if item.is_null() {
            return Err("REAPER take parent item unavailable".into());
        }
        valid(item, c"MediaItem*")?;
        let guid = |object, getter: Guid| -> Result<String, String> {
            valid(project, c"ReaProject*")?;
            valid(
                object,
                if object == take {
                    c"MediaItem_Take*"
                } else {
                    c"MediaItem*"
                },
            )?;
            // GUID字符串固定38字符+NUL；仅读取GUID，不开放任意长字符串/API写入。
            let mut bytes = [0u8; 64];
            if !checked(&authorized, || unsafe {
                getter(object, c"GUID".as_ptr(), bytes.as_mut_ptr().cast(), false)
            })? {
                return Err("REAPER GUID unavailable".into());
            }
            if bytes[38] != 0
                || bytes[0] != b'{'
                || bytes[37] != b'}'
                || !(1..37).all(|i| {
                    if [9, 14, 19, 24].contains(&i) {
                        bytes[i] == b'-'
                    } else {
                        bytes[i].is_ascii_hexdigit()
                    }
                })
            {
                return Err("invalid REAPER GUID".into());
            }
            Ok(std::str::from_utf8(&bytes[..38])
                .map_err(|_| "invalid REAPER GUID")?
                .into())
        };
        let item_id = guid(item, api.item_guid)?;
        let take_id = guid(take, api.take_guid)?;
        let value = |object, getter: Value, name: &std::ffi::CStr| -> Result<f64, String> {
            valid(project, c"ReaProject*")?;
            valid(
                object,
                if object == take {
                    c"MediaItem_Take*"
                } else {
                    c"MediaItem*"
                },
            )?;
            let value = checked(&authorized, || unsafe { getter(object, name.as_ptr()) })?;
            if value.is_finite() {
                Ok(value)
            } else {
                Err(format!("nonfinite REAPER field {}", name.to_string_lossy()))
            }
        };
        let iv = |name| value(item, api.item_value, name);
        let tv = |name| value(take, api.take_value, name);
        let start_sec = iv(c"D_POSITION")?;
        let duration_sec = iv(c"D_LENGTH")?;
        let snap_offset_sec = iv(c"D_SNAPOFFSET")?;
        let source_start_sec = tv(c"D_STARTOFFS")?;
        let mut item_gain = iv(c"D_VOL")?;
        let take_gain = tv(c"D_VOL")?;
        // 负 item volume 是否能表达极性尚未在真机探针确认；在确认前不能因为
        // 一个负值把整条 item 从清单里丢掉（那会让片段凭空消失）。按静音
        // 降级并留下诊断，等探针结论再决定是否保号。
        if item_gain < 0. {
            crate::log_line(&format!(
                "[host] negative item D_VOL ({item_gain}) treated as silence; item {}",
                item_id
            ));
            item_gain = 0.0;
        }
        let play_rate_signed = tv(c"D_PLAYRATE")?;
        if duration_sec <= 0. {
            return Err("invalid REAPER length".into());
        }
        // 【为什么保留符号】负速率是宿主表达倒放的**两个来源之一**（另一个是
        // `SECTION` 的 `MODE` 反向位 / `PCM_Source_GetSectionInfo` 的方向位）。独立 App
        // 的判据是 `play_rate < 0 || section_mode_reversed`；插件此前把符号 `.abs()` 掉、只认方向位，
        // 于是"只用负速率表达倒放"的 take 被**静默按正放渲染** —— 输出错的音频。
        // 幅值仍单独保留（`playback_rate`）：窗口宽度、缓存键这些与方向无关的消费者用它。
        // 拒绝 0 与非有限值：此前直接拒绝 `<= 0` 会让**整个 item 从清单里消失**，
        // 比"识别成倒放"更糟。
        if play_rate_signed == 0. || !play_rate_signed.is_finite() {
            return Err("invalid REAPER playback rate".into());
        }
        let playback_rate = play_rate_signed.abs();
        let integer = |v: f64| -> Result<i32, String> {
            if v.fract() == 0. && v >= i32::MIN as f64 && v <= i32::MAX as f64 {
                Ok(v as i32)
            } else {
                Err("invalid REAPER integer field".into())
            }
        };
        let boolean = |v: f64| -> Result<bool, String> {
            match v {
                0. => Ok(false),
                1. => Ok(true),
                _ => Err("invalid REAPER boolean field".into()),
            }
        };
        let preserve_pitch = boolean(tv(c"B_PPITCH")?)?;
        let channel_mode = integer(tv(c"I_CHANMODE")?)?;
        let group_id = integer(iv(c"I_GROUPID")?)?;
        let take_pitch = tv(c"D_PITCH")?;
        let item_timebase = integer(iv(c"C_BEATATTACHMODE")?)?;
        let auto_stretch = boolean(iv(c"C_AUTOSTRETCH")?)?;
        let muted = boolean(iv(c"B_MUTE")?)?;
        // 循环源是 **item** 属性（与 RPP 的 `LOOP` 行同源），不是 take 属性。
        // 用 `iv`（item 值）而不是 `tv`（take 值）读，读的就是同一个对象上正确的那一项。
        let loop_source = boolean(iv(c"B_LOOPSRC")?)?;
        // 源文件路径：读不出来就是 `None`（回退身份不可用），不猜。
        let source_file_name = self.take_source_file_name(take, &authorized);
        // 源总时长：清单层自己的读数，不依赖 ARA 是否已经认领到这个 item。
        let source_length_sec = self.take_source_length(take, &authorized);
        // 方向与段边界来自**同一次** `PCM_Source_GetSectionInfo`。
        // 方向取两个来源的并集：宿主方向位 **或** 负速率 —— 与独立 App 的
        // `play_rate < 0 || section_mode > 0` 逐条对齐（见 `HostClipGeometry::play_rate_signed`）。
        let direction = self.take_direction_facts(take, &authorized);
        let reversed = play_rate_signed < 0.0 || direction.as_ref().is_some_and(|f| f.reversed);
        let section = direction.and_then(|facts| facts.section);
        let length = |name| -> Result<f64, String> {
            let v = iv(name)?;
            if v < 0. {
                Err("invalid REAPER fade length".into())
            } else {
                Ok(v)
            }
        };
        let fade_in_sec = length(c"D_FADEINLEN")?;
        let fade_out_sec = length(c"D_FADEOUTLEN")?;
        // 【宿主那一对是镜像，不是用户意图】见 ' + BT + 'HostClipGeometry::auto_fade_in_sec' + BT + '。
        let auto_fade_in_sec_host = length(c"D_FADEINLEN_AUTO")?;
        let auto_fade_out_sec_host = length(c"D_FADEOUTLEN_AUTO")?;
        let (auto_fade_in_sec, auto_fade_out_sec) =
            self.model_auto_fades(&item_id, auto_fade_in_sec_host, auto_fade_out_sec_host);
        let fade_in_shape = iv(c"C_FADEINSHAPE")?;
        let fade_out_shape = iv(c"C_FADEOUTSHAPE")?;
        let fade_in_dir = iv(c"D_FADEINDIR")?;
        let fade_out_dir = iv(c"D_FADEOUTDIR")?;
        let fade_in_dir_new = iv(c"D_FADEINDIR_NEW")?;
        let fade_out_dir_new = iv(c"D_FADEOUTDIR_NEW")?;
        let fade_in_dir2_new = iv(c"D_FADEINDIR2_NEW")?;
        let fade_out_dir2_new = iv(c"D_FADEOUTDIR2_NEW")?;
        let take_valid = || -> Result<(), String> {
            valid(project, c"ReaProject*")?;
            valid(take, c"MediaItem_Take*")
        };
        take_valid()?;
        let count = checked(&authorized, || unsafe { (api.count)(take) })?;
        if !(0..=MAX_MARKERS).contains(&count) {
            return Err("REAPER marker count exceeds metadata budget".into());
        }
        let mut markers = Vec::with_capacity(count as usize);
        for index in 0..count {
            take_valid()?;
            let mut pos = f64::NAN;
            let mut src = f64::NAN;
            let actual = checked(&authorized, || unsafe {
                (api.marker)(take, index, &mut pos, &mut src)
            })?;
            if actual != index || !pos.is_finite() || !src.is_finite() {
                return Err("invalid REAPER stretch marker".into());
            }
            take_valid()?;
            let slope = checked(&authorized, || unsafe { (api.slope)(take, index) })?;
            if !slope.is_finite() {
                return Err("invalid REAPER stretch marker slope".into());
            }
            markers.push(HostStretchMarker {
                item_position_raw: pos,
                source_position_raw: src,
                slope_raw: slope,
            });
        }
        valid(project, c"ReaProject*")?;
        valid(take, c"MediaItem_Take*")?;
        valid(item, c"MediaItem*")?;
        let after = checked(&authorized, || unsafe { (api.change)(project) })?;
        if before != after {
            return Err("REAPER project changed during geometry snapshot".into());
        }
        Ok(HostClipGeometry {
            item_id,
            take_id,
            start_sec,
            source_start_sec,
            duration_sec,
            snap_offset_sec,
            playback_rate,
            play_rate_signed,
            reversed,
            section,
            preserve_pitch,
            channel_mode,
            group_id,
            take_pitch,
            item_timebase,
            auto_stretch,
            muted,
            loop_source,
            item_gain,
            take_gain,
            markers,
            fade_in_sec,
            fade_out_sec,
            fade_in_shape,
            fade_out_shape,
            fade_in_dir,
            fade_out_dir,
            fade_in_dir_new,
            fade_out_dir_new,
            fade_in_dir2_new,
            fade_out_dir2_new,
            fade_axes_v2: self.fade_axes_v2,
            auto_fade_in_sec,
            auto_fade_out_sec,
            auto_fade_in_sec_host,
            auto_fade_out_sec_host,
            source_file_name,
            source_length_sec,
        })
    }
}
/// 元数据独立有界；不扩大PCM预算，也不根据item窗口删掉合法窗口外marker。
const MAX_MARKERS: i32 = 16_384;

/// 淡化轴换代的宿主版本边界。
///
/// 【依据】官方头文件 `sdk/reaper_plugin_functions.h`（`GetMediaItemInfo_Value` 的
/// 值键说明区）把两套轴标成**互补区间**：
/// ```text
/// D_FADEINDIR      : ... (v7.80 and earlier)
/// D_FADEINDIR_NEW  : ... (v7.81 and later)
/// D_FADEINDIR2_NEW : ... (v7.81 and later)
/// C_FADEINSHAPE    : ... (v7.80 and earlier, FADEINDIR_NEW/FADEINDIR2_NEW
///                            determine shape in v7.81 and later)
/// ```
/// 所以 `(7, 81)` 是官方文档化的区间边界，不是"我们测过的版本"。
/// pin 见本目录的 `REAPER-SDK-NOTICE.md`。
const NEW_FADE_AXES_SINCE: (u32, u32) = (7, 81);

/// 比较官方版本的整数分量（7.100不能按浮点误判为7.10）。
///
/// 【为什么用版本号而不是读值】`GetMediaItemInfo_Value` 对未知键返回 `0.0`，
/// 而线性淡化（curvature=0, S=0）也合法地是 `0.0` —— 只读前提下无法区分
/// "键不被支持"与"键被支持但值为零"。因此版本是唯一可用的判别手段；
/// 读不出来时返回 `None`（上层据此保持只读，不猜）。
fn new_fade_axes(version: &str) -> Option<bool> {
    let numeric = version.split('/').next()?;
    let (major, minor) = numeric.split_once('.')?;
    let major = major.parse::<u32>().ok()?;
    let minor = minor
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse::<u32>()
        .ok()?;
    Some((major, minor) >= NEW_FADE_AXES_SINCE)
}

#[path = "tests.rs"]
#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(not(test), allow(dead_code))]
mod geometry_tests;
#[cfg(any(test, feature = "test-support"))]
pub use geometry_tests::Fixture as MockHost;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    /// 新旧版本边界与未知字符串明确区分，未来minor不能误按小数比较。
    ///
    /// 【为什么把边界单独钉住】它是官方头文件文档化的区间（`v7.80 and earlier` /
    /// `v7.81 and later`），取错一边就会把"权威的轴"读错，而表现是"拖了滑杆但淡变
    /// 没变"这种很难归因的现象。字符串格式取自头文件里 `GetAppVersion` 的注释。
    #[test]
    fn fade_axis_version_boundary_does_not_guess_unknown_versions() {
        // 边界两侧：正好 7.80 是旧轴，正好 7.81 是新轴。
        assert_eq!(new_fade_axes("7.80/x64"), Some(false));
        assert_eq!(new_fade_axes("7.81/x64"), Some(true));
        // 头文件列出的平台后缀形态。
        assert_eq!(new_fade_axes("7.80/macOS-arm64"), Some(false));
        assert_eq!(new_fade_axes("7.81/linux-x86_64"), Some(true));
        assert_eq!(new_fade_axes("7.81"), Some(true));
        // minor 必须按整数比较：7.100 不是 7.10。
        assert_eq!(new_fade_axes("7.100+dev1005/x64"), Some(true));
        assert_eq!(new_fade_axes("8.0"), Some(true));
        // 读不出来 → None → 上层保持只读，不猜。
        assert_eq!(new_fade_axes("unknown"), None);
        assert_eq!(new_fade_axes(""), None);
    }
    struct Project {
        position: f64,
        cursor: f64,
        state: i32,
    }
    #[repr(C)]
    struct Host {
        table: *const HostVtbl,
        refs: AtomicU32,
        project: *mut Project,
    }
    unsafe extern "system" fn query(
        this: *mut c_void,
        iid: *const u8,
        out: *mut *mut c_void,
    ) -> i32 {
        {
            // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
            // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
            crate::guard_ffi(0, || {
                let expected = [
                    0x36, 0x5e, 0x65, 0x79, 0xee, 0x77, 0x67, 0x42, 0xa5, 0x73, 0xfe, 0xf7, 0x49,
                    0x12, 0xc2, 0x7c,
                ];
                if unsafe { std::slice::from_raw_parts(iid, 16) } != expected {
                    return crate::vst3_abi::K_NO_INTERFACE;
                }
                unsafe {
                    add(this);
                    *out = this;
                }
                K_RESULT_OK
            })
        }
    }
    unsafe extern "system" fn add(this: *mut c_void) -> u32 {
        {
            // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
            // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
            crate::guard_ffi(0, || unsafe {
                (&*this.cast::<Host>()).refs.fetch_add(1, Ordering::AcqRel) + 1
            })
        }
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        {
            // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
            // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
            crate::guard_ffi(0, || unsafe {
                (&*this.cast::<Host>()).refs.fetch_sub(1, Ordering::AcqRel) - 1
            })
        }
    }
    unsafe extern "C" fn position(project: *mut c_void) -> f64 {
        unsafe { (&*project.cast::<Project>()).position }
    }
    unsafe extern "C" fn cursor(project: *mut c_void) -> f64 {
        unsafe { (&*project.cast::<Project>()).cursor }
    }
    unsafe extern "C" fn state(project: *mut c_void) -> i32 {
        unsafe { (&*project.cast::<Project>()).state }
    }
    unsafe extern "system" fn api(_: *mut c_void, name: *const c_char) -> *mut c_void {
        {
            // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
            // 拦成 `std::ptr::null_mut()` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
            crate::guard_ffi(std::ptr::null_mut(), || {
                match unsafe { std::ffi::CStr::from_ptr(name) }.to_bytes() {
                    b"GetPlayPositionEx" => position as *const () as *mut c_void,
                    b"GetCursorPositionEx" => cursor as *const () as *mut c_void,
                    b"GetPlayStateEx" => state as *const () as *mut c_void,
                    _ => std::ptr::null_mut(),
                }
            })
        }
    }
    unsafe extern "system" fn parent(this: *mut c_void, selector: u32) -> *mut c_void {
        {
            // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
            // 拦成 `std::ptr::null_mut()` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
            crate::guard_ffi(std::ptr::null_mut(), || {
                if selector == 3 {
                    unsafe { (&*this.cast::<Host>()).project.cast() }
                } else {
                    std::ptr::null_mut()
                }
            })
        }
    }
    unsafe extern "system" fn extended(
        _: *mut c_void,
        _: u32,
        _: *mut c_void,
        _: *mut c_void,
        _: *mut c_void,
    ) -> *mut c_void {
        {
            // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
            // 拦成 `std::ptr::null_mut()` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
            crate::guard_ffi(std::ptr::null_mut(), std::ptr::null_mut)
        }
    }
    static TABLE: HostVtbl = HostVtbl {
        base: UnknownVtbl {
            query,
            add,
            release,
        },
        api,
        parent,
        extended,
    };
    thread_local! {static REVOKED:std::cell::Cell<bool>=const {std::cell::Cell::new(false)};}
    unsafe extern "C" fn reentrant_state(_: *mut c_void) -> i32 {
        REVOKED.set(true);
        1
    }
    unsafe extern "system" fn reentrant_api(this: *mut c_void, name: *const c_char) -> *mut c_void {
        {
            // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
            // 拦成 `std::ptr::null_mut()` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
            crate::guard_ffi(std::ptr::null_mut(), || {
                if unsafe { std::ffi::CStr::from_ptr(name) }.to_bytes() == b"GetPlayStateEx" {
                    reentrant_state as *const () as *mut c_void
                } else {
                    unsafe { api(this, name) }
                }
            })
        }
    }
    /// state读取关闭文档后必须停止，strong host引用不能保活project。
    #[test]
    fn task38a_transport_reentry_revokes_the_next_project_getter() {
        REVOKED.set(false);
        let table = HostVtbl {
            base: UnknownVtbl {
                query,
                add,
                release,
            },
            api: reentrant_api,
            parent,
            extended,
        };
        let mut project = Project {
            position: 4.5,
            cursor: 1.,
            state: 1,
        };
        let mut host = Host {
            table: &table,
            refs: AtomicU32::new(1),
            project: &raw mut project,
        };
        let client =
            unsafe { NativeHost::from_context((&raw mut host).cast(), || !REVOKED.get()) }.unwrap();
        assert!(
            client.sample(|| !REVOKED.get()).is_err(),
            "重入关闭必须丢弃本次transport结果"
        );
    }
    /// 通过真实QI/函数表适配测试所属project、pause/stop区别、引用平衡和跨线程拒绝。
    // 测试故意改写fixture的state来验证transport读取，旧值不再读取。
    #[allow(unused_assignments)]
    #[test]
    fn bound_project_transport_uses_actual_position_and_never_calls_from_a_worker() {
        let mut project = Project {
            position: 4.5,
            cursor: 1.0,
            state: 1,
        };
        let mut host = Host {
            table: &TABLE,
            refs: AtomicU32::new(1),
            project: &raw mut project,
        };
        let client = unsafe { NativeHost::from_context((&raw mut host).cast(), || true) }.unwrap();
        assert_eq!(client.sample(|| true).unwrap(), (4.5, true));
        assert_eq!(host.refs.load(Ordering::Acquire), 2);
        project.state = 2;
        assert_eq!(client.sample(|| true).unwrap(), (4.5, false));
        project.state = 0;
        assert_eq!(client.sample(|| true).unwrap(), (1.0, false));
        // client中的project是fixture稳定地址；不得换用active project或GetPlayPosition2Ex。
        std::thread::scope(|scope| {
            assert!(scope
                .spawn(|| client.sample(|| true))
                .join()
                .unwrap()
                .is_err());
        });
        drop(client);
        assert_eq!(host.refs.load(Ordering::Acquire), 1);
    }
    /// 从别的线程调用宿主必须**成功**，前提是宿主线程在泵。
    ///
    /// 【为什么这条是整套改造的验收用例】上面那条只证明了"不在宿主线程上会被
    /// 拒绝"——那正是 Linux 上所有命令失败的原因。这里补上另一半：投递回宿主线程
    /// 之后，同一个调用要给出与同线程调用**完全一样**的读数。
    #[test]
    fn a_worker_thread_reaches_the_host_through_the_pump() {
        let mut project = Project {
            position: 4.5,
            cursor: 1.0,
            state: 1,
        };
        let mut host = Host {
            table: &TABLE,
            refs: AtomicU32::new(1),
            project: &raw mut project,
        };
        let client = std::sync::Arc::new(
            unsafe { NativeHost::from_context((&raw mut host).cast(), || true) }.unwrap(),
        );
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker = {
            let client = std::sync::Arc::clone(&client);
            std::thread::spawn(move || {
                let _ = sender.send(client.sample(|| true));
            })
        };
        // 本线程扮演宿主 model/UI 线程：一直泵，直到拿到结果。
        let mut reading = None;
        for _ in 0..2_000 {
            crate::host::marshal::pump();
            if let Ok(value) = receiver.try_recv() {
                reading = Some(value);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        worker.join().unwrap();
        assert_eq!(
            reading.expect("宿主线程一直在泵，投递却始终没被取走"),
            Ok((4.5, true)),
        );
    }
}
