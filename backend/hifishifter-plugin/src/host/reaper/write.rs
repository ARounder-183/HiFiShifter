//! 核对锁定官方REAPER API的主线程片段写入口；GUID来自真实直接take绑定，不猜活动工程。
use super::{checked, Guid, HostVtbl, NativeHost};
use crate::host::geometry::HostClipGeometry;
use crate::sync::MutexExt;
use std::ffi::{c_char, c_void, CStr};
use std::sync::Arc;

/// 宿主拒绝重建这个 item 时的**原文**错误（`SetItemStateChunk` 返回 false）。
///
/// 【为什么单独一个常量】它不是"写坏了"，而是宿主的一条策略：带**在线 ARA FX** 的 item
/// 一律不接受整份 chunk 重建（真机取证见 [`super::take_env`]）。调用方要靠它区分
/// "这条路在宿主上不存在"与"我们的 chunk 拼错了"，前者才允许退到宿主动作。
pub(crate) const ITEM_STATE_REFUSED: &str = "REAPER rejected the item state";

pub(super) type SetValue = unsafe extern "C" fn(*mut c_void, *const c_char, f64) -> bool;
pub(super) type SetString =
    unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_char, bool) -> bool;
pub(super) type Track = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
pub(super) type Split = unsafe extern "C" fn(*mut c_void, f64) -> *mut c_void;
pub(super) struct SplitApi {
    pub split: Split,
    pub active_take: Track,
}
pub(super) type Move = unsafe extern "C" fn(*mut c_void, *mut c_void) -> bool;
pub(super) type Begin = unsafe extern "C" fn(*mut c_void);
pub(super) type End = unsafe extern "C" fn(*mut c_void, *const c_char, i32);
pub(super) type Update = unsafe extern "C" fn(*mut c_void);
pub(super) type Arrange = unsafe extern "C" fn();
pub(super) type UndoAction = unsafe extern "C" fn(*mut c_void) -> i32;
pub(super) type UndoLabel = unsafe extern "C" fn(*mut c_void) -> *const c_char;
pub(super) type UndoEntry = unsafe extern "C" fn(*mut c_void, i32) -> *const c_char;
pub(super) struct HistoryApi {
    pub undo: UndoAction,
    pub redo: UndoAction,
    pub can_undo: UndoLabel,
    pub can_redo: UndoLabel,
    /// `Undo_GetCurEntry`：当前撤销条目索引（撤销时**变小**）。
    pub current: UndoAction,
    pub count: UndoAction,
    pub entry: UndoEntry,
}

/// 一次宿主撤销读数：索引 + 栈深度 + 当前项目状态的 anchor。
///
/// 【为什么需要 anchor】REAPER 7.85 没有可用的逐条目状态读数；索引会在撤销后的
/// 新编辑里被**复用**（撤销到 k 再编辑，新条目占 k+1）。索引只是座位，真正的
/// 条目身份是参数手势在同一 undo block 里写下的 `P_EXT:HiFiShifterUndoAnchor`
/// 值 —— 它跟着项目状态一起被 undo/redo 恢复，同一个座位上的新旧条目 token 不同。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UndoReading {
    /// `Undo_GetCurEntry` 的读数。
    pub entry: i32,
    /// `Undo_GetNumEntries` 的读数（含初始状态）。
    pub num_entries: i32,
    /// 当前项目状态的 anchor token；`None` = 读不到（旧工程 / 写失败）。
    pub anchor: Option<u64>,
}

/// 把 anchor 的 64 位 token 格式化成日志里可读的 `hfs2:<16 hex>`。
pub(crate) fn anchor_label(anchor: Option<u64>) -> String {
    match anchor {
        Some(token) => format!("hfs2:{token:016x}"),
        None => "none".to_owned(),
    }
}

pub(super) struct WriteApi {
    pub set_item: SetValue,
    pub set_take: SetValue,
    pub set_take_string: SetString,
    pub item_track: Track,
    pub move_item: Move,
    pub begin: Begin,
    pub end: End,
    pub update: Update,
    pub arrange: Arrange,
}

/// 地址只在所属UI线程使用；拥有host接口引用不等同item/take生命周期，每次写前都验证。
#[derive(Clone)]
pub(crate) struct HostClipTarget {
    host: Arc<NativeHost>,
    project: usize,
    item: usize,
    take: usize,
    track: usize,
    pub geometry: HostClipGeometry,
}
/// 只由已验证parent轨道枚举器构建；当前take/item GUID与项目归属再次核对。
pub(super) fn inventory_target(
    host: Arc<NativeHost>,
    project: usize,
    track: usize,
    item: usize,
    take: usize,
    geometry: HostClipGeometry,
    authorized: &impl Fn() -> bool,
) -> Result<HostClipTarget, String> {
    let target = HostClipTarget {
        host,
        project,
        track,
        item,
        take,
        geometry,
    };
    target.verify(authorized)?;
    Ok(target)
}
/// `Undo_EndBlock2` 的标签：`HiFiShifter` 或 `HiFiShifter: <手势名>`。
///
/// 【为什么要清洗】标签直接进宿主自己的撤销栈（宿主界面会显示它）。手势名来自
/// 前端，理论上可以是任意字符串；只保留 ASCII 字母数字与少数分隔符，并截到 40
/// 字符，就不会把一个超长或带控制字符的串写进宿主历史。
fn undo_label(label: Option<&str>) -> std::ffi::CString {
    const MAX_CHARS: usize = 40;
    let cleaned: String = label
        .unwrap_or_default()
        .chars()
        .filter(|value| value.is_ascii_alphanumeric() || matches!(value, ' ' | '_' | '-'))
        .take(MAX_CHARS)
        .collect();
    let trimmed = cleaned.trim();
    let text = if trimmed.is_empty() {
        "HiFiShifter".to_owned()
    } else {
        format!("HiFiShifter: {trimmed}")
    };
    std::ffi::CString::new(text)
        .unwrap_or_else(|_| std::ffi::CString::new("HiFiShifter").expect("static label"))
}

/// 一次 Take 音高写入**到底动了什么**。
///
/// 【为什么必须区分】三条写路径的宿主代价差一个数量级：
///
///   * 包络对象已存在 ⇒ 只写 `SetEnvelopeStateChunk`，**不需要** `UpdateItem`；
///   * 借宿主动作新建包络 ⇒ item 结构变了，必须 `UpdateItem`；
///   * item chunk 逐字节改写 ⇒ 同样必须 `UpdateItem`。
///
/// 旧实现三条路径都返回 `Result<(), _>`，调用方只能无条件 `UpdateItem +
/// UpdateArrange`。而 `UpdateItem` 会同步回调全部 ARA 实例（53 个），52 条自动
/// 写入就是 52 轮全量回调 —— 现场宿主播放位置因此冻结 4311 ms。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TakePitchWriteOutcome {
    /// 是否动了 Item 结构（chunk 改写 / 新建包络 / 写 `D_PITCH`）。
    pub changed_item: bool,
    /// 是否借宿主动作新建了包络。
    pub created_envelope: bool,
    /// 实际写入的断点数。
    pub points_written: usize,
}

impl HostClipTarget {
    /// 覆盖本 target 绑定 take 的 MIDI 数据。调用方负责 undo block 与清单刷新。
    pub(crate) fn write_midi_take(
        &self,
        data: &hifishifter_kernel::midi_take::MidiTakeData,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        self.verify(authorized)?;
        let outcome = self.host.write_midi_take(
            self.take as *mut c_void,
            &self.geometry,
            data,
            authorized,
        )?;
        if outcome.used_empty_fallback {
            log::debug!("[midi] empty take kept alive with the all-notes-off fallback");
        }
        /*
         * 【item 长度跟随内容，但只增不减】take 的 `length_sec` 是**源域**内容长度，
         * item 的 `D_LENGTH` 是**工程域**播放长度，两者相差一个播放速率。把音符画到
         * 片段之外时，若不写 item 长度，超出部分在宿主里不会发声 —— 用户会以为
         * "画上去丢了"。写长度与写事件在同一个 undo block 内，一次撤销一起回退。
         *
         * 【为什么必须封顶在现有长度】长度是**放置**语义，不是**内容**语义：一次
         * 音符编辑不该改变片段在时间轴上的宽度。旧实现无条件写 `length_sec / rate`，
         * 于是删光音符（内容长度退化成 0）会把 item 压到 1 毫秒 —— 用户看到的是
         * "片段被删掉了"。空内容（0 个音符、0 条控制器）在这里**不写** `D_LENGTH`。
         */
        match item_length_for_content(
            self.geometry.duration_sec,
            data.length_sec,
            self.geometry.playback_rate.abs(),
        ) {
            Some(item_length) => self.set_item(c"D_LENGTH", item_length, authorized),
            None => Ok(()),
        }
    }

    /// 读取本 target 绑定 take 的 MIDI 快照（用于写回前 CAS 校验）。
    ///
    /// 【三种返回值】`Ok(None)` = 这条 take 不是 MIDI；`Ok(Some)` = 读到了（可能为空）；
    /// `Err` = 宿主说是 MIDI 但读不出来。见 `NativeHost::read_midi_take` 的头注。
    pub(crate) fn read_midi_take(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<Option<std::sync::Arc<super::midi::MidiTakeSnapshot>>, String> {
        self.verify(authorized)?;
        self.host
            .read_midi_take(self.take as *mut c_void, &self.geometry, authorized)
    }

    /// 记下"插件为这条 item 写下的自动交叉淡化"（见 `NativeHost::model_auto_fades`）。
    ///
    /// 【为什么放在 target 上】它需要 item 身份与宿主适配器两样东西，而这两样都属于
    /// target；把这层转发放在这里，`host_edit` 就不必穿透到 `NativeHost` 的内部。
    pub(super) fn remember_auto_fades(&self, auto_in: f64, auto_out: f64) {
        self.host
            .remember_auto_fades(&self.geometry.item_id, auto_in, auto_out);
    }
    /// 删除前核对project/item/take/GUID；删除后不再对已失效对象调用UpdateItem。
    pub(crate) fn delete_item(&self, authorized: &impl Fn() -> bool) -> Result<(), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.delete_item(authorized))?;
        }
        self.verify(authorized)?;
        let _call = crate::host::HostCallGuard::enter("item.delete");
        let api = self
            .host
            .media
            .as_ref()
            .ok_or("host item deletion API unavailable")?;
        if !checked(authorized, || unsafe {
            (api.delete_item)(self.track as *mut c_void, self.item as *mut c_void)
        })? {
            return Err("REAPER rejected item deletion".into());
        }
        let write = self.api()?.1;
        checked(authorized, || unsafe { (write.arrange)() })
    }
    /// 复制捕获真实item状态；宿主变化/对象租约失效即拒绝，不保存指针充当剪贴板。
    pub(crate) fn capture_item_state(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<String, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.capture_item_state(authorized))?;
        }
        self.verify(authorized)?;
        let api = self
            .host
            .item_state
            .as_ref()
            .ok_or("host item state API unavailable")?;
        let version = self.host.geometry_revision(authorized)?;
        self.verify(authorized)?;
        let text =
            read_complete_item_state(api, self.item as *mut c_void, 16 * 1024, false, authorized)?;
        self.verify(authorized)?;
        if self.host.geometry_revision(authorized)? != version {
            return Err("host item changed during clipboard capture".into());
        }
        Ok(text)
    }

    /// 冻结UI对象不保活item，写入前按GUID查验并重新读取当前几何。
    pub(crate) fn current(&self, authorized: &impl Fn() -> bool) -> Result<Self, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.current(authorized))?;
        }
        self.verify(authorized)?;
        let mut result = self.clone();
        result.geometry = self
            .host
            .geometry_for_take(self.take as *mut c_void, authorized)?;
        Ok(result)
    }
}

/// 宿主 Undo 块关闭之后的结果：`Undo_GetCurEntry` 的读数（或“没有撤销 API”）。
///
/// 【为什么需要共享它】关块可能发生在另一个线程的 `Drop` 上（排队到宿主线程再关），
/// 而 ParamHistory 的落账需要知道**这一块**对应哪个宿主条目。在服务节拍读“当前游标”
/// 会把“块关后用户立刻按了 Ctrl+Z”误记成这一块的条目（把撤销当成落账）。
/// 所以在真正关块的那一刻记下读数，落账只读这一格。
pub(crate) struct UndoBlockClose {
    state: std::sync::Mutex<UndoBlockCloseReading>,
}

enum UndoBlockCloseReading {
    /// 块还没关（排队中）。
    Pending,
    /// 块已关；内层是关块后读到的游标（`None` = 宿主没有撤销 API / 不在宿主线程）。
    Closed(Option<UndoReading>),
}

impl UndoBlockClose {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: std::sync::Mutex::new(UndoBlockCloseReading::Pending),
        })
    }

    pub(crate) fn closed(cursor: Option<UndoReading>) -> Arc<Self> {
        Arc::new(Self {
            state: std::sync::Mutex::new(UndoBlockCloseReading::Closed(cursor)),
        })
    }

    fn mark(&self, cursor: Option<UndoReading>) {
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) =
            UndoBlockCloseReading::Closed(cursor);
    }

    /// `None` = 还没关；`Some(cursor)` = 已关。
    pub(crate) fn reading(&self) -> Option<Option<UndoReading>> {
        match *self.state.lock().unwrap_or_else(|e| e.into_inner()) {
            UndoBlockCloseReading::Pending => None,
            UndoBlockCloseReading::Closed(cursor) => Some(cursor),
        }
    }
}

/// 一个真实宿主Undo块；关闭视图/错误也收尾。析构不在错误线程调用宿主API。
pub(crate) struct HostUndoBlock {
    host: Arc<NativeHost>,
    project: usize,
    /// 关块前是否写一个 P_EXT 锚点（参数手势的块：宿主只认 project state 的变化）。
    anchor: bool,
    /// 关块后的宿主游标读数（见 [`UndoBlockClose`]）。
    close: Arc<UndoBlockClose>,
    /// 是否已经关过（显式关闭 / Drop 只做一次）。
    closed: bool,
    /// 这条撤销记录的标签（`Undo_EndBlock2` 的第二个参数）。
    ///
    /// 【为什么跟着块走】`Drop` 可能在别的线程上执行，块结束后才由宿主线程补关；
    /// 标签若存在别处（比如"当前手势"），那段时间里可能已经被下一次手势覆盖，
    /// 于是撤销历史里出现两条同名的记录，用户分不清哪条是哪条。
    label: Option<String>,
}

impl HostUndoBlock {
    /// 这条撤销记录的名字（`Undo_EndBlock2` 的第二个参数）。
    ///
    /// 【为什么要有读取器】关块之后要把它记进撤销日志 —— 那一笔的标签就是用户
    /// 在宿主撤销栈里看到的那个名字，日志与界面必须同源。
    pub(crate) fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// 给已经开着的块补上锚点（参数手势在非参数编辑的空闲窗口内开始时）。
    pub(crate) fn mark_anchor(&mut self) {
        self.anchor = true;
    }

    /// 关块之后由 `HostUndo` 读取的宿主游标槽。
    pub(crate) fn close_state(&self) -> Arc<UndoBlockClose> {
        self.close.clone()
    }
}

impl Drop for HostUndoBlock {
    fn drop(&mut self) {
        // 【不在宿主线程也必须把块关掉】`Undo_EndBlock2` 只能在宿主线程调用，而
        // `Drop` 可能在任意线程上跑（actor 线程、命令线程、错误路径）。旧实现遇到
        // 这种情形直接 `return` —— 一声不响。
        //
        // 后果不是"少一条撤销记录"，而是**块一直开着**：宿主的下一次 `Undo_DoUndo`
        // 会把之后所有编辑并成一步，用户按一次撤销就毁掉一大片；而自动渲染的
        // `host_undo.pending` 也永远为真，于是合成永久饥饿。
        //
        // 正确处置是**排进宿主线程的队列**，由那一边的下一次 tick 关掉。
        //
        // 【为什么不是就地 `on_host`】那会**阻塞**等宿主线程来取任务，而 `Drop` 可能
        // 正跑在宿主线程等待的那把锁上 —— 实测一个 workspace 用例因此永久挂起。
        // 排队是异步的：调用方立刻返回，块由宿主线程在下一次 tick 关掉。
        if self.closed {
            return;
        }
        self.closed = true;
        if std::thread::current().id() != self.host.thread {
            self.host.queue_undo_end(
                self.project,
                self.label.clone(),
                self.anchor,
                self.close.clone(),
            );
            return;
        }
        let cursor = self
            .host
            .end_project_undo(self.project, self.label.as_deref(), self.anchor);
        self.close.mark(cursor);
    }
}

/// 此刻是不是正在 `Undo_EndBlock2` 里（宿主会同步回调 `getState`）。
///
/// 【为什么是进程级原子量】关块这一步由 `NativeHost` 发起，而"要不要交一份**文档级**
/// 完整快照"这个判据在 `ExtensionOwner::encode_state` 上 —— 两者之间没有一条对象引用
/// 连得起来（一个文档有几十个实例，每个实例各自持有自己的 `HostUndo`）。
/// 而"正在关块"本来就是一个**全局**事实：`Undo_EndBlock2` 是一次宿主调用。
static UNDO_BLOCK_CLOSING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// 关块期间宿主回调 `IComponent::getState` 的次数。
///
/// 【为什么要单独数它】"宿主会不会把我们的曲线写进撤销点"这件事，此前被两次会话
/// 反证过（`[undo] snapshot scope=document` 0 条），但那次读数只能证明"我们那条
/// 分支没跑"，证明不了"宿主根本没来取"。这两件事的处置完全不同：前者是我们的判据
/// 写错了，后者是宿主根本不打算存 —— 前者能修，后者只能改方案。
///
/// 【为什么是进程级原子量】与 [`UNDO_BLOCK_CLOSING`] 同因：`getState` 落在某个实例的
/// `encode_state` 上，关块发生在 `NativeHost` 上，两者之间没有对象引用连得起来。
pub(crate) fn note_undo_get_state() {
    UNDO_GET_STATE_CALLS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

static UNDO_GET_STATE_CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// 取走并清零本块累计的 `getState` 次数。
fn take_undo_get_state() -> u32 {
    UNDO_GET_STATE_CALLS.swap(0, std::sync::atomic::Ordering::AcqRel)
}

/// 现在是不是正在 `Undo_EndBlock2` 里。
pub(crate) fn undo_block_is_closing() -> bool {
    UNDO_BLOCK_CLOSING.load(std::sync::atomic::Ordering::Acquire)
}

/// RAII：进入 `Undo_EndBlock2` 期间置真，任何返回路径都复位。
struct UndoBlockClosing;

impl UndoBlockClosing {
    fn enter() -> Self {
        UNDO_BLOCK_CLOSING.store(true, std::sync::atomic::Ordering::Release);
        Self
    }
}

impl Drop for UndoBlockClosing {
    fn drop(&mut self) {
        UNDO_BLOCK_CLOSING.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// 写宿主 undo 锚点所需的三个入口（CountTracks / GetTrack / GetSetMediaTrackInfo_String）。
///
/// 【为什么单列一束】folder 的只读 API 文档写着“绝不写”；锚点必须写 `P_EXT`。
/// 单列一束让“这是唯一会写轨道文本的入口”成为类型可见的事实。
pub(super) struct UndoAnchorApi {
    pub count: super::folder::CountTracks,
    pub get: super::folder::GetTrack,
    pub text: super::folder::TrackText,
}

/// 锚点 P_EXT 的键名（读写共用的唯一定义）。
const UNDO_ANCHOR_KEY: &std::ffi::CStr = c"P_EXT:HiFiShifterUndoAnchor";
/// 锚点 token 的文本前缀。旧版本写下的纯十进制计数字符串没有前缀，一律不认。
const UNDO_ANCHOR_PREFIX: &str = "hfs2:";
/// 读 P_EXT 文本的缓冲区上限（与 folder 读轨道文本的预算同量级）。
const UNDO_ANCHOR_TEXT_BUDGET: usize = 8192;

/// SplitMix64 的雪崩段：把种子混成分布均匀的 64 位值。
fn mix_anchor_bits(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// 从（纳秒时间、pid、进程内计数器）派生一个 64 位 anchor token。
///
/// 【为什么不能用从 1 开始的计数器】anchor 会随工程文件跨会话保存；重启之后
/// 从 1 重新计数会与旧工程里的 anchor 撞号 —— 旧 step 会被新 step 的 token 认领。
/// 时间 + pid 提供跨进程的唯一性，进程内计数器防止同一纳秒/同一时刻的重复。
fn anchor_from_entropy(time_nanos: u128, pid: u32, counter: u64) -> u64 {
    let low = time_nanos as u64;
    let high = (time_nanos >> 64) as u64;
    let seed = low
        ^ high.rotate_left(17)
        ^ ((pid as u64) << 32)
        ^ counter.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    mix_anchor_bits(seed)
}

fn next_undo_anchor() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    anchor_from_entropy(
        nanos,
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed),
    )
}

fn format_undo_anchor(token: u64) -> String {
    format!("{UNDO_ANCHOR_PREFIX}{token:016x}")
}

fn parse_undo_anchor(text: &str) -> Option<u64> {
    let hex = text.strip_prefix(UNDO_ANCHOR_PREFIX)?;
    if hex.len() != 16 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

impl NativeHost {
    /// 在第一条轨道上写一个随机的 `P_EXT:HiFiShifterUndoAnchor` token。
    ///
    /// 【为什么是它】REAPER 的 Undo 条目判据是 project state 变化（1.4 实测：空
    /// block、MarkProjectDirty、Undo_OnStateChange 都不建档；写 P_EXT 字符串会）。
    /// 这个 token 不只是“让宿主看见这一笔”：它随 undo/redo 一起恢复，是同一个
    /// 索引座位上区分新旧条目的**唯一身份**（见 [`UndoReading`]）。
    ///
    /// 【返回】成功写出时返回 token 本身；写失败 / 不在宿主线程返回 `None`。
    pub(crate) fn set_undo_anchor(&self, project: *mut c_void) -> Option<u64> {
        if !self.on_host_thread() {
            return None;
        }
        let api = self.undo_anchor.as_ref()?;
        let count = unsafe { (api.count)(project) };
        if count <= 0 {
            return None;
        }
        let track = unsafe { (api.get)(project, 0) };
        if track.is_null() {
            return None;
        }
        let token = next_undo_anchor();
        let mut buffer = format_undo_anchor(token).into_bytes();
        buffer.push(0);
        let written = unsafe {
            (api.text)(
                track,
                UNDO_ANCHOR_KEY.as_ptr(),
                buffer.as_mut_ptr() as *mut c_char,
                true,
            )
        };
        written.then_some(token)
    }

    /// 读回当前项目状态里的 anchor token。
    ///
    /// 【逐轨扫描，不是只看第一条轨】用户可以插入/删除顶部轨道，第一条轨会变；
    /// 锚点写在哪条轨上不重要，重要的是**当前项目状态**里有没有一个合法 token。
    /// 扫描到第一个能解析成 `hfs2:<16hex>` 的值就返回；旧格式（纯十进制）忽略。
    pub(crate) fn read_undo_anchor(
        &self,
        project: *mut c_void,
        gate: &impl Fn() -> bool,
    ) -> Option<u64> {
        if !self.on_host_thread() {
            return None;
        }
        let api = self.undo_anchor.as_ref()?;
        let count = unsafe { (api.count)(project) };
        if count <= 0 {
            return None;
        }
        let mut buffer = vec![0_u8; UNDO_ANCHOR_TEXT_BUDGET];
        for index in 0..count {
            let track = unsafe { (api.get)(project, index) };
            if track.is_null() {
                continue;
            }
            buffer.fill(0);
            let found = checked(gate, || unsafe {
                (api.text)(
                    track,
                    UNDO_ANCHOR_KEY.as_ptr(),
                    buffer.as_mut_ptr() as *mut c_char,
                    false,
                )
            })
            .unwrap_or(false);
            if !found {
                continue;
            }
            let end = buffer
                .iter()
                .position(|byte| *byte == 0)
                .unwrap_or(buffer.len());
            if let Ok(text) = std::str::from_utf8(&buffer[..end]) {
                if let Some(token) = parse_undo_anchor(text) {
                    return Some(token);
                }
            }
        }
        None
    }

    /// 可选写能力与只读几何独立；缺setter时GUI保持只读，不调用未查到的函数。
    pub(crate) fn can_edit_clips(&self) -> bool {
        self.write.is_some() && self.geometry.is_some()
    }
    /// 原生分割和取active take两项均存在，才向GUI声明分割能力。
    pub(crate) fn can_split_clips(&self) -> bool {
        self.can_edit_clips() && self.split.is_some()
    }
    pub(crate) fn has_project_history(&self) -> bool {
        self.history.is_some() && self.can_edit_clips()
    }
    /// take 的**播放方向**（倒放）能否写回。
    ///
    /// 【为什么不需要 `geometry`】倒放只改结构（SOURCE SECTION + SOFFS），与逐字段
    /// setter 无关。要求 `geometry` 会把一条本来可用的路径挡在门外（反之亦然）。
    ///
    /// 【为什么判据仍是 `item_state`】真正落地的是**两条**实现：chunk 整份改写，以及
    /// 宿主自己的 toggle 动作（见 `host_edit::write_take_direction`）。后者是前者被宿主
    /// 拒绝时的退路，而"现在到底是哪个方向"的核对（`PCM_Source_GetSectionInfo` 之外的第二
    /// 判据）与 item chunk 那条主路都在这一族 API 上 —— 缺它就没有可信的起点。
    pub(crate) fn can_reverse_clips(&self) -> bool {
        self.item_state.is_some()
    }
    /// take 的**音高包络**能否读写（REAPER 的 PITCHENV）。
    ///
    /// 【为什么与倒放同一条判据】写的那一步有更近的路（`GetTakeEnvelopeByName` +
    /// `SetEnvelopeStateChunk`，让写回绕开 chunk），但没有包络时"建一条"要借宿主动作，
    /// 而"到底有没有包络、有没有点"的判据、以及没有包络 API 时的整条退路，都建在 item
    /// state 上。缺 `Get/SetItemStateChunk` 时两条路一起不可用，有它时两条路一起可用 ——
    /// 拆成两位只会制造两个必然同值的布尔。
    pub(crate) fn can_bridge_take_pitch(&self) -> bool {
        self.can_edit_clips() && self.item_state.is_some()
    }
    /// 参数和几何共用所属project历史；没有item时也能为首次导入/参数编辑开启Undo。
    pub(crate) fn begin_project_undo(
        self: &Arc<Self>,
        authorized: &impl Fn() -> bool,
        label: Option<String>,
        anchor: bool,
    ) -> Result<HostUndoBlock, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.begin_project_undo(authorized, label.clone(), anchor))?;
        }
        if !self.has_project_history() {
            return Err("REAPER project history API unavailable".into());
        }
        let project = self.project(authorized)?;
        if !checked(authorized, || unsafe {
            (self.geometry.as_ref().unwrap().validate)(project, project, c"ReaProject*".as_ptr())
        })? {
            return Err("invalid undo project".into());
        }
        let block = HostUndoBlock {
            host: self.clone(),
            project: project as usize,
            label,
            anchor,
            close: UndoBlockClose::new(),
            closed: false,
        };
        checked(authorized, || unsafe {
            (self.write.as_ref().unwrap().begin)(project)
        })?;
        Ok(block)
    }
    /// 把一个"需要在宿主线程结束的 Undo 块"排队。
    ///
    /// 【为什么是队列而不是阻塞投递】见 [`HostUndoBlock::drop`]：阻塞投递会在
    /// "`Drop` 跑在宿主线程正等的那把锁上"时自锁。队列由宿主线程的下一次
    /// [`Self::drain_undo_ends`] 排空。
    pub(crate) fn queue_undo_end(
        &self,
        project: usize,
        label: Option<String>,
        anchor: bool,
        close: Arc<UndoBlockClose>,
    ) {
        let mut queued = self.undo_ends.lock_or_recover();
        // 同一个项目只留一次：一个块只会结束一次，重复排队没有意义。
        // 【标签取第一个非空的】块只开一次，先排队的那一笔就是它的真实标签。
        if let Some(entry) = queued.iter_mut().find(|(known, _, _, _)| *known == project) {
            if entry.1.is_none() {
                entry.1 = label;
            }
            entry.2 = entry.2 || anchor;
            return;
        }
        queued.push((project, label, anchor, close));
    }

    /// 在宿主线程上排空待结束的 Undo 块。**不在宿主线程时什么都不做**（留给下一次）。
    pub(crate) fn drain_undo_ends(&self) {
        if !self.on_host_thread() {
            return;
        }
        let queued = std::mem::take(&mut *self.undo_ends.lock_or_recover());
        if queued.is_empty() {
            return;
        }
        // 【先标脏、再关块】已经搬进 `end_project_undo` —— 那是 `(write.end)` 的唯一
        // 调用点，队列与就地两条路径都经过它。
        for (project, label, anchor, close) in queued {
            let cursor = self.end_project_undo(project, label.as_deref(), anchor);
            close.mark(cursor);
        }
    }

    /// 结束一个已开启的宿主 Undo 块（**只允许在宿主线程调用**）。
    ///
    /// 抽成方法是为了让 [`HostUndoBlock::drop`] 在**别的线程**上也能把块关掉：
    /// 那时它把这次调用投递到宿主线程，而不是就地放弃（见那里的说明）。
    pub(crate) fn end_project_undo(
        &self,
        project: usize,
        label: Option<&str>,
        anchor: bool,
    ) -> Option<UndoReading> {
        let Some(api) = &self.geometry else {
            return None;
        };
        let Some(write) = &self.write else {
            return None;
        };
        let project = project as *mut c_void;
        if !unsafe { (api.validate)(project, project, c"ReaProject*".as_ptr()) } {
            return None;
        }
        // 【为什么是品牌名而不是文案】后端不持有 UI 文案（见 `model.rs` 的同名
        // 约定）。这里写进的是**宿主自己的**撤销栈，宿主会把它显示在它自己的
        // 界面里；一个稳定的产品名比一句可能过期的英文描述更合适。前端只对
        // `backend === "local"` 的记录做 `history_op_` 本地化，宿主记录原样显示。
        // 【标签】`HiFiShifter: <手势名>` 让宿主自己的撤销历史能回答"这一步是什么"。
        // 手势名只保留 ASCII 字母数字与空格，避免把任意用户文本写进宿主栈。
        let name = undo_label(label);
        // 【块前先读一次游标 —— 本方案的第一个决定性读数】它一次回答三个问题：
        //
        //   * `get_state > 0` ⇒ 宿主在关块那一刻**真的**来取过我们的状态；
        //   * `before != after` ⇒ 宿主为这一块在它自己的撤销栈上**新增了条目**；
        //   * `before == after` ⇒ 宿主没为我们建条目，参数曲线只能由插件自己保管。
        //
        // 第三个问题此前从未被回答过：两次会话只证明了"我们那条 `scope=document` 分支
        // 没跑"，而"没跑"既可能是判据写错（能修），也可能是宿主根本不打算存（只能改
        // 方案）。这个读数必须在任何行为改动之前就存在（见 `ParamHistory` 的 A/B 分支）。
        let cursor_before = self.undo_reading_gated(&|| true, true);
        // 【清零放在关块之前】关块前后各读一次游标、清一次计数，`getState` 的回调就
        // 全部落在"这一次关块"里。
        let _ = take_undo_get_state();
        let cursor_after = {
            let _closing = UndoBlockClosing::enter();
            // 【这里**不再**冲刷 `setDirty`】旧实现在关块前给**全部 105 条链路**各发
            // 一次 `setDirty`（现场读数 `re-declared dirty on 105/105`、`flushed=42/105`），
            // 换来的是 0 次 `getState`：REAPER 7.85 不会在 `Undo_EndBlock2` 那一刻为我们
            // 取组件状态，`setDirty` 只买得到"工程脏了"。而它紧贴着 `Undo_EndBlock2`
            // 发生，于是每一份日志读起来都像"撤销点里带上了我们的状态"—— 那正是上一轮
            // 判断失误的来源。
            //
            // 工程脏标记现在由 `DocumentSession::note_project_dirty()` 在**发布之后**
            // 声明一次（一条链路），由 20 ms 心跳冲刷。位置与关块无关。
            //
            // 【anchor：让宿主“看见”这一笔】REAPER 7.85 实测：空的 Undo_BeginBlock2/
            // Undo_EndBlock2 不建条目 —— 它的判据是 project state 变了。给第一条轨写
            // 一个私有 P_EXT 字符串是唯一最小的、可逆的 state change（用 1.4 的
            // ReaScript 探针验证过：n 1→2→3，undo 恢复旧值）。它只存一个单调计数，
            // **不承载任何曲线数据**。
            if anchor && self.set_undo_anchor(project).is_none() {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "undo.anchor.failed",
                    format_args!(
                        "[undo] anchor failed: could not write P_EXT:HiFiShifterUndoAnchor (label={:?})",
                        label.unwrap_or_default()
                    ),
                );
            }
            // 【`closing` 必须覆盖这一整段】`Undo_EndBlock2` 会**同步**回调 `getState`，
            // 而那时的载荷必须是文档级完整快照（见 `ExtensionOwner::encode_state`）。
            unsafe { (write.end)(project, name.as_ptr(), -1) };
            let get_state = take_undo_get_state();
            let cursor_after = self.undo_reading_gated(&|| true, true);
            log::info!(
                "[undo] host entry {:?} -> {:?} anchor={} num={} label={:?} get_state={get_state}",
                cursor_before.map(|reading| reading.entry),
                cursor_after.map(|reading| reading.entry),
                anchor_label(cursor_after.and_then(|reading| reading.anchor)),
                cursor_after.map_or(-1, |reading| reading.num_entries),
                label.unwrap_or_default()
            );
            cursor_after
        };
        // `Undo_EndBlock2` 之后，刚创建的条目就是当前条目 —— 在这里记下它的墙钟时间。
        // 时间戳只是显示用的缓存，读不到就算了（不阻断任何写路径）。
        //
        // 【复用上面那次读数】少一次 `Undo_GetCurEntry`：关块路径每次都要为 105 条链路
        // 之外的这一处再进一次宿主 API，而答案刚刚已经拿到了。
        if let Some(reading) = cursor_after {
            if reading.entry >= 0 {
                self.note_undo_entry_time(reading.entry);
            }
        }
        cursor_after
    }
    /// 读一次宿主撤销游标，并回答"它是不是刚刚**后退**过"。
    ///
    /// 【为什么这是唯一可证的判据】`setState` 到达时，"宿主在回放它自己的撤销栈"与
    /// "宿主把刚才那份又交了一遍"形状完全相同：都不进 ARA 编辑会话，也都不经过插件
    /// 自己的撤销按钮。两者的客观差别只有一个 —— **游标方向**：回放让它变小，
    /// 重复交付让它不动。
    ///
    /// 【返回】`None` = 宿主没有撤销 API，或当前不在宿主线程 —— 调用方据此回落到
    /// "这份载荷与在线状态是否相同"；`Some(true)` = 后退过；`Some(false)` = 没有。
    ///
    /// 【第一次观察一律算"没后退"】没有上一次读数就没有方向；把它当后退会让每一个
    /// 工程打开时的第一份载荷都被判成回放。
    ///
    /// 【读数】`entry` 回答"撤销栈停在哪"，`anchor` 回答"那一条还是不是原来那一条"
    /// —— 宿主的栈在回退点截断，新条目会占用旧索引。只看索引会把新条目当成我们的旧
    /// 条目，于是把一段已经被撤销的曲线"复活"（见 `render::param_history`）。
    ///
    /// 【为什么只允许宿主线程】这些都是宿主 API。不在宿主线程时返回 `None`，调用方
    /// 下一拍再来 —— 这条路径绝不投递等待（那是 250 ms 的预算）。
    pub(crate) fn undo_cursor(&self, authorized: &impl Fn() -> bool) -> Option<UndoReading> {
        self.undo_reading_gated(authorized, false)
    }

    /// 读一次宿主撤销读数；`fresh = true` 时跳过缓存、强制重读 anchor。
    ///
    /// 【为什么 gate 是参数】正常路径传调用方的授权闭包；关块前后的那条诊断传
    /// `&|| true` —— 那时工程句柄刚被 `validate` 过，而读数只用于一行日志。宁可拿到
    /// 一个可能过期的数字，也不要因为"授权刚好被我们自己的重入撤掉"而让"宿主有没有
    /// 为这一块新增条目"这个决定性读数缺席（`[host] take skipped … revoked by reentry`
    /// 就是这样让一次完整枚举作废的）。
    ///
    /// 【缓存】53 个实例每次心跳各读一次；每次都逐轨扫 P_EXT 会让主机调用白白变多。
    /// entry 与 num_entries 都没变就沿用缓存；关块那一次用 `fresh` 并把新读数写回。
    fn undo_reading_gated(&self, gate: &impl Fn() -> bool, fresh: bool) -> Option<UndoReading> {
        if !self.on_host_thread() {
            return None;
        }
        let history = self.history.as_ref()?;
        let project = self.project(gate).ok()?;
        let entry = checked(gate, || unsafe { (history.current)(project) }).ok()?;
        let num_entries = checked(gate, || unsafe { (history.count)(project) }).ok()?;
        if !fresh {
            if let Some(cached) = *self.undo_reading_cache.lock_or_recover() {
                if cached.entry == entry && cached.num_entries == num_entries {
                    return Some(cached);
                }
            }
        }
        let anchor = self.read_undo_anchor(project, gate);
        let reading = UndoReading {
            entry,
            num_entries,
            anchor,
        };
        *self.undo_reading_cache.lock_or_recover() = Some(reading);
        Some(reading)
    }

    pub(crate) fn undo_cursor_moved_back(&self, authorized: &impl Fn() -> bool) -> Option<bool> {
        if !self.on_host_thread() {
            return None;
        }
        let reading = self.undo_cursor(authorized)?;
        let mut cursor = self.undo_cursor.lock_or_recover();
        let moved_back = cursor.is_some_and(|previous| reading.entry < previous.entry);
        *cursor = Some(reading);
        Some(moved_back)
    }
    /// 记下一个由本插件创建的 Undo 条目的墙钟时间（Unix 毫秒）。
    ///
    /// 【为什么先丢弃更大的索引】REAPER 的撤销栈在回退点截断：用户回退到索引 `i` 之后
    /// 再编辑，`i+1` 起的新条目会顶掉旧条目。丢掉所有大于 `index` 的记录，就不会让
    /// 旧时间错配到新条目上。
    ///
    /// 【容量】宿主条目数已有 10000 上限（见 [`Self::project_history`]）；本表只记本插件
    /// 自己创建的条目，规模受同样约束，并在 `close` 时随文档一起丢弃。
    pub(crate) fn note_undo_entry_time(&self, index: i32) {
        let mut times = self.undo_entry_times.lock_or_recover();
        times.retain(|known, _| *known < index);
        times.insert(index, hifishifter_kernel::state::now_unix_ms());
    }
    /// 官方Undo枚举提供真实深度和行，而不是用本地参数history冒充宿主历史。
    pub(crate) fn project_history(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<serde_json::Value, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.project_history(authorized))?;
        }
        let token = self.history_token(authorized)?;
        let project = self.project(authorized)?;
        let history = self.history.as_ref().ok_or("REAPER history unavailable")?;
        let read = |pointer: *const c_char| -> Result<Option<String>, String> {
            if pointer.is_null() {
                return Ok(None);
            }
            let value = unsafe { CStr::from_ptr(pointer) }
                .to_str()
                .map_err(|_| "host undo label is not UTF-8")?;
            if value.len() > 8192 {
                return Err("host undo label budget exceeded".into());
            }
            Ok(Some(value.to_owned()))
        };
        let position = checked(authorized, || unsafe { (history.current)(project) })?;
        let count = checked(authorized, || unsafe { (history.count)(project) })?;
        if !(0..=10000).contains(&count) {
            return Err("host undo entry budget exceeded".into());
        }
        let mut records = Vec::new();
        // 宿主越界描述可能返回非空指针的空字符串，不能靠null枚举结束。
        for index in 0..count {
            let pointer = checked(authorized, || unsafe { (history.entry)(project, index) })?;
            let label = read(pointer)?.ok_or("host undo changed while reading")?;
            // REAPER 不提供时间；只有**本插件创建**的条目有记录（见 `HostUndoBlock::drop`）。
            // 未知一律 `null`（前端隐藏时间列），绝不回落到 0 —— 那会显示 1970。
            let at = self
                .undo_entry_times
                .lock_or_recover()
                .get(&index)
                .copied()
                .map(serde_json::Value::from)
                .unwrap_or(serde_json::Value::Null);
            records.push(serde_json::json!({"label":label,"atMs":at}));
        }
        let position = if position < 0 && records.is_empty() {
            0
        } else {
            usize::try_from(position).map_err(|_| "invalid host undo index")?
        };
        if !records.is_empty() && position >= records.len() {
            return Err("host undo changed while reading".into());
        }
        if token != self.history_token(authorized)? {
            return Err("host undo changed while reading".into());
        }
        Ok(
            serde_json::json!({"ok":true,"backend":"host","position":position,"undoDepth":position,
            "redoDepth":records.len().saturating_sub(position+1),"records":records}),
        )
    }
    /// 轻量历史缓存键；UI timer不反复枚举整份Undo记录或广播相同状态。
    pub(crate) fn history_token(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<(i32, i32), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.history_token(authorized))?;
        }
        let change = self.geometry_revision(authorized)?;
        let project = self.project(authorized)?;
        let history = self.history.as_ref().ok_or("REAPER history unavailable")?;
        Ok((
            change,
            checked(authorized, || unsafe { (history.current)(project) })?,
        ))
    }
    /// 必须先收尾本应用的Undo块；Undo回流继续由真实ARA模型/组件setState接收。
    pub(crate) fn history_jump(
        &self,
        redo: bool,
        authorized: &impl Fn() -> bool,
    ) -> Result<bool, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.history_jump(redo, authorized))?;
        }
        self.history_token(authorized)?;
        let project = self.project(authorized)?;
        let history = self.history.as_ref().ok_or("REAPER history unavailable")?;
        let can = checked(authorized, || unsafe {
            if redo {
                (history.can_redo)(project)
            } else {
                (history.can_undo)(project)
            }
        })?;
        if can.is_null() {
            return Ok(false);
        }
        // 【为什么要包住撤销/重做】一次 undo 会让宿主把整段工程改动回滚 —— 其中包含
        // ARA 的 region 创建/销毁与 `beginEditing`/`endEditing`，全部同步发生在这条
        // 调用里。没有守卫时那次回调会去等准备 worker，而 worker 又要回到宿主线程。
        let _call = crate::host::HostCallGuard::enter("history.jump");
        let done = checked(authorized, || unsafe {
            if redo {
                (history.redo)(project)
            } else {
                (history.undo)(project)
            }
        })?;
        if done != 0 {
            // 宿主 undo/redo 把 item 的 D_FADE*LEN_AUTO 恢复成了它记的那一份 ——
            // 本会话「插件写过什么」的缓存从此不再是权威（见 forget_auto_fade_intents）。
            self.forget_auto_fade_intents();
        }
        Ok(done != 0)
    }
    /// 原操作记录窗口的跳转也使用真实project索引，不回放旧私有几何快照。
    pub(crate) fn history_jump_to(
        &self,
        target: i32,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.history_jump_to(target, authorized))?;
        }
        if !(0..10000).contains(&target) {
            return Err("host history position out of range".into());
        }
        let project = self.project(authorized)?;
        let history = self.history.as_ref().ok_or("REAPER history unavailable")?;
        if target >= checked(authorized, || unsafe { (history.count)(project) })? {
            return Err("host history position does not exist".into());
        }
        // 【按**真实距离**收敛，不是按一个常数上限】宿主只提供"撤销一格 / 重做一格"，
        // 所以跳到任意位置只能是逐格走。旧实现写死 `for _ in 0..10000`：目标差 3 格时
        // 它在到达后返回（无害），但**宿主一旦没有真的移动**（条目被顶掉、块里还有
        // 未决写入），它就把同一次撤销重复到一万次 —— 每一次都是一轮 105 个实例的
        // region 重建。现场 `[host] STALL history.jump for 2402ms` 与
        // `[host] call history.jump took 3321ms` 就是这条路。
        //
        // 现在每走一格都要求"距离严格减小"，否则立刻报错：走不动是事实，重复它没有意义。
        let _call = crate::host::HostCallGuard::enter("history.jump_to");
        let mut remaining = (target - self.history_token(authorized)?.1).unsigned_abs();
        let mut jumps = 0u32;
        while remaining > 0 {
            let current = self.history_token(authorized)?.1;
            if current == target {
                break;
            }
            if !self.history_jump(current < target, authorized)? {
                return Err("host history jump stopped before target".into());
            }
            jumps += 1;
            let now = self.history_token(authorized)?.1;
            let distance = (target - now).unsigned_abs();
            // 【没有前进就必须停】否则这条循环会把同一次撤销重放一整轮。
            if distance >= remaining {
                return Err(format!(
                    "host history jump did not advance: {} -> {} (target {target})",
                    current, now
                ));
            }
            remaining = distance;
        }
        log::info!("[undo] host seek target={target} jumps={jumps}");
        Ok(())
    }
    /// 冻结唯一直接take身份；调用方先验证该host对应真实assigned region。
    pub(crate) fn clip_target(
        self: &Arc<Self>,
        authorized: impl Fn() -> bool,
    ) -> Result<HostClipTarget, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.clip_target(authorized))?;
        }
        if !self.can_edit_clips() {
            return Err("REAPER clip write API unavailable".into());
        }
        let geometry = self.geometry(&authorized)?;
        let project = self.project(&authorized)?;
        let pointer = self._interface.0 as *mut c_void;
        let table = unsafe { &**pointer.cast::<*const HostVtbl>() };
        let take = checked(&authorized, || unsafe { (table.parent)(pointer, 2) })?;
        let api = self.geometry.as_ref().unwrap();
        let item = checked(&authorized, || unsafe { (api.item)(take) })?;
        let track = checked(&authorized, || unsafe {
            (self.write.as_ref().unwrap().item_track)(item)
        })?;
        let target = HostClipTarget {
            host: self.clone(),
            project: project as usize,
            item: item as usize,
            take: take as usize,
            track: track as usize,
            geometry,
        };
        target.verify(&authorized)?;
        Ok(target)
    }
}

/// 读一份 item state，直到拿到**一整份** chunk。
///
/// 【为什么"宿主说读成功"不等于"读完了"】`GetItemStateChunk` 能写多少由调用方给的
/// 缓冲区决定。宿主对"放不下"有两种表现：返回 `false`（调用方据此扩容），或者把前缀
/// 写满后**照常返回 true**。后者是这次 take 音高转换失败的根：一份 200 KB 的 item chunk
/// （长片段上千个 `PITCHENV` 点，或 take FX 里那坨插件状态）被当成"宿主给的 chunk 坏了"，
/// 于是每一次读写都在解析阶段失败 —— 而用户看到的只是"转换没反应"。
///
/// 判据只能是**结构**：能不能解析成一整份 `<ITEM>` 块（见 `take_chunk`）。截断必然
/// 留下未闭合的块，完好的 chunk 一定闭合 —— 这比再猜一个字节数可靠得多，也不会因为
/// 宿主换了写法（多一个自闭合叶子块）而误判。
///
/// 【为什么两种失败一起重试】把"`!ok`"也当成"可能太小"是唯一不依赖宿主文档的选择：
/// 真的读不出来时最多多读几次（最后一次仍在预算内），而误判成"坏了"会让一个完好的
/// item 永久写不进去。
fn read_complete_item_state(
    api: &super::item_chunk::ItemStateApi,
    item: *mut c_void,
    initial_capacity: usize,
    is_undo: bool,
    authorized: &(impl Fn() -> bool + ?Sized),
) -> Result<String, String> {
    let mut capacity = initial_capacity.max(1024);
    let mut observed: Option<String> = None;
    loop {
        let mut buffer = vec![0_u8; capacity];
        let ok = checked(authorized, || unsafe {
            (api.get)(item, buffer.as_mut_ptr().cast(), capacity as i32, is_undo)
        })?;
        if ok {
            // 宿主把 chunk 写成 NUL 结尾的 C 串；没有 NUL 就说明这一段没有边界。
            if let Some(end) = buffer.iter().position(|byte| *byte == 0) {
                if end > 0 {
                    if let Ok(text) = std::str::from_utf8(&buffer[..end]) {
                        // 【判据只有结构这一条】不引入"NUL 之前还有余量就算完整"这类启发式：
                        // 一旦成立就把完整性押在"宿主不会悄悄截断"上，而这次的故障正是它。
                        // 扫描是 O(字节)，读一次 chunk 本来就要整份解析；item chunk 的常见
                        // 尺寸是几十 KB，take FX 那份大的也只有**一个** clip 会走到这里。
                        if super::take_chunk::is_complete_item_state(text) {
                            return Ok(text.to_owned());
                        }
                        observed = Some(text.to_owned());
                    }
                }
            }
        }
        if capacity >= super::item_chunk::MAX_ITEM_CHUNK_BYTES {
            break;
        }
        capacity = (capacity * 2).min(super::item_chunk::MAX_ITEM_CHUNK_BYTES);
    }
    // 【失败时留下形状，而不是只留一句话】"读不出来"有三种完全不同的成因：宿主截断、
    // 宿主改了写法（多一种块）、指针早已失效。三者只能从"拿到了什么"里分开，而这条
    // 日志是用户下一次报障时唯一的一手证据。限流：同一个键只留一行。
    if let Some(text) = observed {
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "ara.item-chunk",
            format_args!(
                "[ara] the host item state is unusable: {}",
                super::take_chunk::describe_shape(&text)
            ),
        );
    }
    Err("host item state is not a complete item chunk within the supported budget".into())
}

impl HostClipTarget {
    /// 按已验证item在绝对项目秒域分割；返回两个真实GUID与几何，不猜新片段身份。
    pub(crate) fn split_at(
        &self,
        position: f64,
        authorized: &impl Fn() -> bool,
    ) -> Result<(HostClipGeometry, HostClipGeometry), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.split_at(position, authorized))?;
        }
        let current = self.current(authorized)?;
        let api = self
            .host
            .split
            .as_ref()
            .ok_or("REAPER split API unavailable")?;
        if !position.is_finite()
            || position <= current.geometry.start_sec + 1e-6
            || position >= current.geometry.start_sec + current.geometry.duration_sec - 1e-6
        {
            return Err("split position must be inside the item".into());
        }
        let right = checked(authorized, || unsafe {
            (api.split)(self.item as *mut c_void, position)
        })?;
        if right.is_null() {
            return Err("REAPER rejected item split".into());
        }
        current.valid(right as usize, c"MediaItem*", authorized)?;
        let take = self.split_right_take(right, position, authorized)?;
        let right_geometry = self.host.geometry_for_take(take, authorized)?;
        let right_target = HostClipTarget {
            host: self.host.clone(),
            project: self.project,
            item: right as usize,
            take: take as usize,
            track: self.track,
            geometry: right_geometry,
        };
        right_target.verify(authorized)?;
        current.update(authorized)?;
        right_target.update(authorized)?;
        Ok((
            current.current(authorized)?.geometry,
            right_target.current(authorized)?.geometry,
        ))
    }
    /// 分割后右半段的 take：按"同一序号 + 源起点连续"解析。
    ///
    /// 【为什么不能直接取 active take】`SplitMediaItem` 之后 `GetActiveTake(right)`
    /// 给的是**宿主选中的**那条 take。take FX 恰好可以挂在非 active 的 take 上 ——
    /// 那时旧代码会把右半段的写回目标指到别人的 take，用户看到的是"分割后音高/方向
    /// 落到了另一条 take 上"。
    ///
    /// 【判据】REAPER 在分割出的两个 item 上保持 take 的**顺序**，因此"本条 take 在原
    /// item 里的序号"是最强的身份证据；再用源起点连续性（右 = 左 + 位移 × 播放速率）
    /// 复核一次。序号对得上、连续性也对得上才写；否则拒绝（宿主 Undo 仍然可用），
    /// 因为"猜一个 take"等于改错别人的音频。
    fn split_right_take(
        &self,
        right: *mut c_void,
        position: f64,
        authorized: &impl Fn() -> bool,
    ) -> Result<*mut c_void, String> {
        let left = self.current(authorized)?;
        let delta = position - left.geometry.start_sec;
        let Some(api) = self.host.take_enum() else {
            return self.single_take_after_split(right, authorized);
        };
        let count = checked(authorized, || unsafe {
            (api.count)(left.item as *mut c_void)
        })?;
        if !(0..=1024).contains(&count) {
            return Err("split item has an implausible take count".into());
        }
        let mut index = None;
        for slot in 0..count {
            let candidate = checked(authorized, || unsafe {
                (api.at)(left.item as *mut c_void, slot)
            })?;
            if candidate as usize == left.take {
                index = Some(slot);
                break;
            }
        }
        let Some(index) = index else {
            return Err("split item no longer holds the bound take".into());
        };
        let candidate = checked(authorized, || unsafe { (api.at)(right, index) })?;
        if candidate.is_null() {
            return Err("split item has no take at the bound index".into());
        }
        // 源起点连续性：右侧的 SOFFS 必须等于"左侧 SOFFS + 位移 × 播放速率"。
        // 这条读数由宿主自己算出来，改错了一条 take 就会对不上。
        let rate = if left.geometry.play_rate_signed.is_finite() {
            left.geometry.play_rate_signed
        } else {
            1.0
        };
        let expected = left.geometry.source_start_sec + delta * rate;
        let actual = self.read_take_start_offs(candidate, authorized)?;
        if (actual - expected).abs() > 1e-3 {
            return Err("split take sequence does not match the bound take".into());
        }
        Ok(candidate)
    }

    /// 读一条 take 的 `D_STARTOFFS`。
    fn read_take_start_offs(
        &self,
        take: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> Result<f64, String> {
        let geometry = self
            .host
            .geometry
            .as_ref()
            .ok_or("REAPER geometry API unavailable")?;
        let value = checked(authorized, || unsafe {
            (geometry.take_value)(take, c"D_STARTOFFS".as_ptr())
        })?;
        if !value.is_finite() {
            return Err("host take start offset is not finite".into());
        }
        Ok(value)
    }

    /// 宿主没有多 take 枚举接口时：退回改动前的行为（取 active take）。
    ///
    /// 【为什么这里诚实退化而不是拒绝】没有 `GetMediaItemNumTakes` 的宿主上，插件连
    /// "一个 item 有几条 take"都看不到 —— 多 take 的 take FX 在那样的宿主上本来也
    /// 绑不出正确结果。此时保留旧行为，等于把改动的影响面限制在"宿主确实提供了枚举
    /// 接口"的那一档。
    fn single_take_after_split(
        &self,
        right: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> Result<*mut c_void, String> {
        let api = self
            .host
            .split
            .as_ref()
            .ok_or("REAPER split API unavailable")?;
        let take = checked(authorized, || unsafe { (api.active_take)(right) })?;
        if take.is_null() {
            return Err("split item has no active take; host Undo remains available".into());
        }
        Ok(take)
    }

    /// 同批所有对象须来自同一project，不以“当前活动项目”或相同轨名推断。
    pub(crate) fn same_project(&self, other: &Self) -> bool {
        self.project == other.project
    }
    /// 这个 target 所在的宿主能不能写回 take 方向。
    ///
    /// 【为什么委托给 host】能力位是**宿主级**的（`Get/SetItemStateChunk` 存不存在），
    /// 不是 item 级的；target 只是"这个宿主上的一个对象"。
    pub(crate) fn can_reverse_clips(&self) -> bool {
        self.host.can_reverse_clips()
    }
    /// 是不是同一个宿主 item（回滚时用来避免同一对象被撤两次）。
    pub(crate) fn same_item(&self, other: &Self) -> bool {
        self.project == other.project && self.item == other.item
    }
    pub(crate) fn import_target(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<super::HostTrackTarget, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.import_target(authorized))?;
        }
        self.verify(authorized)?;
        self.host.track_target(self.project, self.track, authorized)
    }
    /// 写能力束。
    ///
    /// 【为什么返回 `Result` 而不是 `unwrap`】`geometry` 与 `write` 是**两个独立的
    /// `Option`**（`can_edit_clips` 要求两者同时存在，但构造/校验路径不止一条）。
    /// 这里跑在宿主进程里，一次 panic 会带走整个 DAW 会话 —— 缺能力时如实报错。
    fn api(&self) -> Result<(&super::GeometryApi, &WriteApi), String> {
        Ok((
            self.host
                .geometry
                .as_ref()
                .ok_or("REAPER geometry API unavailable")?,
            self.host
                .write
                .as_ref()
                .ok_or("REAPER write API unavailable")?,
        ))
    }
    fn valid(
        &self,
        pointer: usize,
        kind: &CStr,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        if pointer == 0 {
            return Err("missing host edit object".into());
        }
        let api = self.api()?;
        if !checked(authorized, || unsafe {
            (api.0.validate)(
                self.project as *mut c_void,
                pointer as *mut c_void,
                kind.as_ptr(),
            )
        })? {
            return Err("host edit object no longer belongs to project".into());
        }
        Ok(())
    }
    fn guid(
        &self,
        pointer: usize,
        getter: Guid,
        expected: &str,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        if expected.len() != 38 {
            return Err("invalid captured host GUID".into());
        }
        let mut bytes = [0_u8; 64];
        if !checked(authorized, || unsafe {
            getter(
                pointer as *mut c_void,
                c"GUID".as_ptr(),
                bytes.as_mut_ptr().cast(),
                false,
            )
        })? || bytes[..expected.len()] != *expected.as_bytes()
            || bytes[expected.len()] != 0
        {
            return Err("host item/take identity changed before write".into());
        }
        Ok(())
    }
    /// 即使地址被重用也不能写新对象。自身setter造成ARA模型代次推进不等同租约失效。
    pub(crate) fn verify(&self, authorized: &impl Fn() -> bool) -> Result<(), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.verify(authorized))?;
        }
        if std::thread::current().id() != self.host.thread {
            return Err("host edit off UI thread".into());
        }
        self.valid(self.project, c"ReaProject*", authorized)?;
        self.valid(self.item, c"MediaItem*", authorized)?;
        self.valid(self.take, c"MediaItem_Take*", authorized)?;
        let api = self.api()?.0;
        if checked(authorized, || unsafe {
            (api.item)(self.take as *mut c_void)
        })? as usize
            != self.item
        {
            return Err("host take parent changed".into());
        }
        self.guid(self.item, api.item_guid, &self.geometry.item_id, authorized)?;
        self.guid(self.take, api.take_guid, &self.geometry.take_id, authorized)
    }
    /// 批次开始前调用；拒绝跨工程/失效对象，不在document锁内调用Undo API。
    pub(crate) fn begin_undo(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<HostUndoBlock, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.begin_undo(authorized))?;
        }
        self.verify(authorized)?;
        let block = HostUndoBlock {
            host: self.host.clone(),
            project: self.project,
            label: None,
            anchor: false,
            close: UndoBlockClose::new(),
            closed: false,
        };
        let api = self.api()?;
        checked(authorized, || unsafe {
            (api.1.begin)(self.project as *mut c_void)
        })?;
        Ok(block)
    }
    /// 仅明确白名单的数值字段可写；重入撤销租约后停止后续setter。
    pub(crate) fn set_item(
        &self,
        name: &CStr,
        value: f64,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self
                .host
                .on_host(|| self.set_item(name, value, authorized))?;
        }
        self.verify(authorized)?;
        if !matches!(
            name.to_bytes(),
            b"D_POSITION"
                | b"D_LENGTH"
                | b"D_VOL"
                | b"B_MUTE"
                | b"B_LOOPSRC"
                | b"I_GROUPID"
                | b"D_SNAPOFFSET"
                | b"D_FADEINLEN"
                | b"D_FADEOUTLEN"
                | b"D_FADEINLEN_AUTO"
                | b"D_FADEOUTLEN_AUTO"
                | b"C_FADEINSHAPE"
                | b"C_FADEOUTSHAPE"
                | b"D_FADEINDIR"
                | b"D_FADEOUTDIR"
                | b"D_FADEINDIR_NEW"
                | b"D_FADEOUTDIR_NEW"
                | b"D_FADEINDIR2_NEW"
                | b"D_FADEOUTDIR2_NEW"
        ) {
            return Err("unsupported host item field".into());
        }
        if !value.is_finite() {
            return Err("nonfinite host item edit".into());
        }
        if name == c"D_VOL" && value < 0. {
            return Err("negative item volume is not supported".into());
        }
        let _call = crate::host::HostCallGuard::enter("item.set");
        let api = self.api()?;
        if !checked(authorized, || unsafe {
            (api.1.set_item)(self.item as *mut c_void, name.as_ptr(), value)
        })? {
            return Err(format!(
                "REAPER rejected item field {}",
                name.to_string_lossy()
            ));
        }
        Ok(())
    }
    pub(crate) fn set_take(
        &self,
        name: &CStr,
        value: f64,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self
                .host
                .on_host(|| self.set_take(name, value, authorized))?;
        }
        self.verify(authorized)?;
        if !matches!(
            name.to_bytes(),
            // 【为什么 take 的 `D_VOL` 必须在这个白名单里】take 层增益是独立于 item 层
            // 的第二个旋钮（`host_edit` 的 `write-take:D_VOL`）。它此前**不在**名单里，
            // 于是"take 增益"这条写在宿主上永远以 `unsupported host take field` 收场：
            // 而时间轴的行内编辑恰好把值发在这个键上，用户看到的就是"改完回弹"。
            b"D_STARTOFFS" | b"D_PLAYRATE" | b"B_PPITCH" | b"I_CHANMODE" | b"D_PITCH" | b"D_VOL"
        ) {
            return Err("unsupported host take field".into());
        }
        if !value.is_finite() {
            return Err("nonfinite host take edit".into());
        }
        // 【为什么要给 D_PITCH 设上界】音高迁移要把宿主侧清零；而清零是一个**写**。
        // 没有上界时一次误算（例如把"音分"当半音）会把 take 推到几十个八度之外 ——
        // 用户听到的是噪声，看不出是一个单位错误。±240 半音 = ±20 八度，
        // 远超任何音乐用途，又足以拦住量级错误。
        if name == c"D_PITCH" && value.abs() > 240. {
            return Err("take pitch outside the supported range -240..240 semitones".into());
        }
        // 【与 item 的 `D_VOL` 同一条判据】负增益没有意义：反相是 take 极性，不是增益。
        // 写一个负数进去宿主会静默取绝对值或拒收，两种结果都比显式报错更难查。
        if name == c"D_VOL" && value < 0. {
            return Err("negative take volume is not supported".into());
        }
        let _call = crate::host::HostCallGuard::enter("take.set");
        let api = self.api()?;
        if !checked(authorized, || unsafe {
            (api.1.set_take)(self.take as *mut c_void, name.as_ptr(), value)
        })? {
            return Err(format!(
                "REAPER rejected take field {}",
                name.to_string_lossy()
            ));
        }
        Ok(())
    }
    /// 读取该 item 的完整 state chunk（写回结构前必须先在宿主线程拿到原文）。
    ///
    /// 【为什么在 target 上而不是直接拿 host 的 API】item 指针是冻结并校验过的
    /// （`verify` 会核对 GUID）；绕开它去拿"当前选中 item"的 chunk 会写错对象。
    pub(crate) fn item_state_chunk(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<String, String> {
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.item_state_chunk(authorized))?;
        }
        self.verify(authorized)?;
        let api = self
            .host
            .item_state
            .as_ref()
            .ok_or("REAPER item state API unavailable")?;
        read_complete_item_state(api, self.item as *mut c_void, 64 * 1024, true, authorized)
    }
    /// 把改写后的 state chunk 交回宿主。
    ///
    /// 与 `item_state_chunk` 成对出现：调用方必须先读原文、只在**确实要改**时才写，
    /// 因为 `SetItemStateChunk` 会让宿主重建这个 item（选择态、undo 点都会受影响）。
    pub(crate) fn set_item_state_chunk(
        &self,
        chunk: &str,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        if std::thread::current().id() != self.host.thread {
            return self
                .host
                .on_host(|| self.set_item_state_chunk(chunk, authorized))?;
        }
        self.verify(authorized)?;
        if chunk.is_empty()
            || chunk.len() > super::item_chunk::MAX_ITEM_CHUNK_BYTES
            || chunk.contains('\0')
        {
            return Err("invalid item state to write".into());
        }
        let api = self
            .host
            .item_state
            .as_ref()
            .ok_or("REAPER item state API unavailable")?;
        let text = std::ffi::CString::new(chunk).map_err(|_| "item state contains NUL")?;
        // 【为什么必须包住】`SetItemStateChunk` 会让宿主**重建**这个 item，
        // 因而同步回调 ARA 的 region 创建/销毁 —— 那是比 `UpdateItem` 更重的一次重入。
        let _call = crate::host::HostCallGuard::enter("item.state");
        if !checked(authorized, || unsafe {
            (api.set)(self.item as *mut c_void, text.as_ptr(), true)
        })? {
            return Err(ITEM_STATE_REFUSED.into());
        }
        Ok(())
    }
    /// 读该 take 的音高包络。
    ///
    /// 【为什么优先读包络对象】take FX 放置下，要读的那个 item 恰好就是挂着本插件的 item，
    /// 而它的 item chunk 里塞着整个插件状态（真机工程里是几百 KB）。包络自己的 chunk 只有
    /// 几十个点、几十字节 —— 而且这条读数在"item chunk 写回被宿主拒绝"时仍然可用。
    pub(crate) fn take_pitch_points(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<super::take_pitch::TakePitch, String> {
        if let Some(envelope) = self
            .host
            .take_pitch_envelope(self.take as *mut c_void, authorized)?
        {
            let text = self.host.envelope_state_chunk(envelope, authorized)?;
            return super::take_pitch::read_block(&text);
        }
        let chunk = self.item_state_chunk(authorized)?;
        super::take_pitch::read_take_pitch(&chunk, &self.geometry.take_id)
    }
    /// 用 `points` 整块替换该 take 的音高包络（空列表 = 删除）。
    ///
    /// 【三条路径，按"最不打扰宿主"排序】
    /// 1. **包络对象已存在** ⇒ `SetEnvelopeStateChunk`。真机实测这条路在 take FX（本插件
    ///    在线、item chunk 写回被拒）时仍然成功，而且不重建 item —— 轨道 FX 下也更快、
    ///    更安全（不会顺手重建同一条 item 上的别的 take FX）。
    /// 2. **没有包络** ⇒ 借宿主自己的动作建一条（[`super::host_action`]）再走 1。
    ///    两种放置通用，同样不重建 item。
    /// 3. 动作不可用（老宿主/精简导出）⇒ 回到 item chunk 的逐字节路径。这条是历史行为，
    ///    也是唯一不依赖宿主动作的"创建"，因此必须留着。
    ///
    /// 【为什么不再"先试 chunk、失败再建包络"】那条顺序在 take FX 下每次都要读一份几百 KB
    /// 的 chunk 再吃一次必然的拒绝（宿主不允许重建带在线 ARA FX 的 item），最后才走包络 ——
    /// 用户看到的是几秒钟的卡顿加一条吓人的日志。现在失败的那条路只在最后兜底。
    pub(crate) fn write_take_pitch_points(
        &self,
        points: &[hifishifter_kernel::pitch_bridge::EnvelopePoint],
        authorized: &impl Fn() -> bool,
    ) -> Result<TakePitchWriteOutcome, String> {
        let take = self.take as *mut c_void;
        if let Some(envelope) = self.host.take_pitch_envelope(take, authorized)? {
            // 【只改包络】包络对象已经存在 ⇒ `SetEnvelopeStateChunk` 就够，
            // **不需要** `UpdateItem`。后者会让宿主重建 item 并同步回调 ARA，
            // 而批量写 52 条时那正是"宿主卡住 4 秒"的主要成分。
            self.host.set_envelope_state_chunk(
                envelope,
                &super::take_pitch::block_text(points),
                authorized,
            )?;
            return Ok(TakePitchWriteOutcome {
                changed_item: false,
                created_envelope: false,
                points_written: points.len(),
            });
        }
        if points.is_empty() {
            // 没有包络就没有可删的东西：连 item chunk 都不必读。
            return Ok(TakePitchWriteOutcome::default());
        }
        let created =
            self.host
                .create_take_pitch_envelope(self.item as *mut c_void, take, authorized);
        match created {
            Ok(envelope) => {
                self.host.set_envelope_state_chunk(
                    envelope,
                    &super::take_pitch::block_text(points),
                    authorized,
                )?;
                Ok(TakePitchWriteOutcome {
                    changed_item: true,
                    created_envelope: true,
                    points_written: points.len(),
                })
            }
            Err(action_error) => {
                let chunk = self.item_state_chunk(authorized).and_then(|chunk| {
                    let rewritten = super::take_pitch::rewrite_take_pitch(
                        &chunk,
                        &self.geometry.take_id,
                        points,
                    )?;
                    if rewritten == chunk {
                        return Ok(false);
                    }
                    self.set_item_state_chunk(&rewritten, authorized)?;
                    Ok(true)
                });
                match chunk {
                    Ok(changed) => Ok(TakePitchWriteOutcome {
                        changed_item: changed,
                        created_envelope: changed,
                        points_written: points.len(),
                    }),
                    Err(chunk_error) => Err(format!("{action_error}; {chunk_error}")),
                }
            }
        }
    }
    /// 宿主此刻报告的方向位（`PCM_Source_GetSectionInfo`）。
    ///
    /// 写回之后必须用它做一次"写→读→比"自校验：SECTION MODE 的取值属于宿主，
    /// 仓库里没有第二份证据能替代这次实测。
    pub(crate) fn reversed_now(&self, authorized: &impl Fn() -> bool) -> Result<bool, String> {
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.reversed_now(authorized))?;
        }
        self.verify(authorized)?;
        // 【读不到方向位 = 正放，不是错误】`PCM_Source_GetSectionInfo` 对**没有
        // SECTION/REVERSE 包装**的 take 返回 false —— 那是"从未倒放过"的正常形态，
        // 与几何读取侧（`project_host_take_facts_locked` 对 `None` 按正放处理）是
        // 同一条纪律。把它当错误会让 take FX 的动作路径在第一步（读 `before`）就
        // 整批失败：真机日志 "the host did not report the take direction" 正是它，
        // 而轨道 FX 走 chunk 路径没有这次预读，所以"轨道正常、take FX 被拒"。
        //
        // 方向判定与读取侧同一口径：方向位（若有）**或**负速率（REAPER 表达倒放的
        // 另一个来源，见 `HostClipGeometry::play_rate_signed`）。
        if let Some(facts) = self
            .host
            .take_direction_facts(self.take as *mut c_void, authorized)
        {
            return Ok(facts.reversed);
        }
        let geometry = self
            .host
            .geometry
            .as_ref()
            .ok_or("REAPER geometry API unavailable")?;
        let rate = checked(authorized, || unsafe {
            (geometry.take_value)(self.take as *mut c_void, c"D_PLAYRATE".as_ptr())
        })?;
        Ok(rate.is_finite() && rate < 0.0)
    }
    /// 这个 item 是不是**本实例自己挂着的那个**（take FX 下必然如此）。
    ///
    /// 【为什么它就是"item chunk 写不进去"的判据】真机取证（REAPER 7.85，见
    /// [`super::take_env`] 的模块文档）：一个带着**在线 ARA FX** 的 item，
    /// `SetItemStateChunk` 连"原样写回"都拒绝。take FX 放置下我们要改方向/包络的那个
    /// item 正是挂着本插件的那个 —— 判据来自放置位置缓存（`placement().item()`），
    /// 不需要再往宿主跑一趟，也不会把"其它 ARA 实例的 item"误判成自己的。
    ///
    /// 【读的是缓存】`Unbound`（还没求值）时返回 `false`：那就照历史路径先写 chunk，
    /// 真被拒绝时调用方还有动作那条退路 —— 两条判据叠起来不会漏。
    pub(crate) fn hosts_this_instance(&self) -> bool {
        self.host.placement().item() == Some(self.item)
    }

    /// 借宿主自己的动作把这条 take 的**播放方向**切到 `reversed`（已经是它就不动）。
    ///
    /// 【为什么不自己写结构】倒放没有 setter：它是 `<SOURCE SECTION MODE 3>` 这层包装，
    /// 而 chunk 那条路在 take FX 下被宿主拒绝。宿主的 `Item properties: Toggle take
    /// reverse` 写出的结构与我们的编码逐字节一致（真机对照过，见
    /// [`super::source_direction`]），于是"借它的动作"与"写同一份结构"等价。
    ///
    /// 【为什么先比再动】动作是 toggle：已经是对的方向时再跑一次会把用户刚改的倒放翻回去。
    pub(crate) fn apply_take_direction(
        &self,
        reversed: bool,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        if self.reversed_now(authorized)? == reversed {
            return Ok(());
        }
        self.host.run_item_action(
            self.item as *mut c_void,
            self.take as *mut c_void,
            &super::host_action::TAKE_REVERSE,
            authorized,
        )
    }

    /// 在宿主自己的 MIDI 编辑器里打开这条 item。
    ///
    /// 【为什么不是"写回"】这条命令不碰工程数据：它只是把用户送到宿主那个能编
    /// MPE / articulation / item 级量化的界面。因此不需要 undo block，也不刷新
    /// 时间线；宿主改完之后由常规的清单轮询把新音符带回来。
    pub(crate) fn open_host_midi_editor(
        &self,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        self.host.run_item_action(
            self.item as *mut c_void,
            self.take as *mut c_void,
            &super::host_action::OPEN_MIDI_EDITOR,
            authorized,
        )
    }

    /// 按 take GUID 在**同一 item**上解析另一条 take 的指针（逐 take 写回用）。
    ///
    /// 【为什么在写回时才解析】UI 清单的 `UiItem.takes` 只保存几何、不保存指针；
    /// 而且 take 指针在两次清单刷新之间可能已被宿主重建。写回时刻逐槽枚举、按
    /// GUID 认领 —— 与 `verify` 对 item/take 的"GUID 相等才算同一个对象"同一条
    /// 纪律。找不到唯一匹配就报错：猜错 take 是工程损坏。
    pub(crate) fn take_pointer_by_guid(
        &self,
        guid: &str,
        authorized: &impl Fn() -> bool,
    ) -> Result<usize, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            let guid = guid.to_owned();
            return self
                .host
                .on_host(move || self.take_pointer_by_guid(&guid, authorized))?;
        }
        self.valid(self.project, c"ReaProject*", authorized)?;
        self.valid(self.item, c"MediaItem*", authorized)?;
        let enum_api = self
            .host
            .take_enum()
            .ok_or("REAPER take enumeration API unavailable")?;
        let count = checked(authorized, || unsafe {
            (enum_api.count)(self.item as *mut c_void)
        })?;
        if !(0..=super::ui_inventory::MAX_TAKES).contains(&count) {
            return Err("take inventory budget exceeded".into());
        }
        let geometry = self
            .host
            .geometry
            .as_ref()
            .ok_or("REAPER geometry API unavailable")?;
        if guid.len() != 38 {
            return Err("invalid captured host take GUID".into());
        }
        for slot in 0..count {
            let take = checked(authorized, || unsafe {
                (enum_api.at)(self.item as *mut c_void, slot)
            })?;
            if take.is_null() {
                continue;
            }
            let mut bytes = [0_u8; 64];
            let matched = checked(authorized, || unsafe {
                (geometry.take_guid)(take, c"GUID".as_ptr(), bytes.as_mut_ptr().cast(), false)
            })? && bytes[..guid.len()] == *guid.as_bytes()
                && bytes[guid.len()] == 0;
            if matched {
                return Ok(take as usize);
            }
        }
        Err("the requested take is gone from the host item".to_string())
    }

    /// 对**任意一条 take**（按指针）写白名单数值字段。
    ///
    /// 与 [`Self::set_take`] 的差别只有目标：那是绑定 take，这一条服务逐 take 写回
    /// （声道模式落在用户点的那一条上，而不是永远落在 active take）。字段白名单
    /// 两侧同源，指针在使用前由 [`Self::take_pointer_by_guid`] 按 GUID 现场认领。
    pub(crate) fn set_take_pointer_value(
        &self,
        take: usize,
        name: &CStr,
        value: f64,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            let name = name.to_owned();
            return self
                .host
                .on_host(move || self.set_take_pointer_value(take, &name, value, authorized))?;
        }
        self.valid(self.project, c"ReaProject*", authorized)?;
        self.valid(self.item, c"MediaItem*", authorized)?;
        self.valid(take, c"MediaItem_Take*", authorized)?;
        if !matches!(name.to_bytes(), b"I_CHANMODE" | b"D_STARTOFFS") {
            return Err("unsupported host take field".into());
        }
        if !value.is_finite() {
            return Err("nonfinite host take edit".into());
        }
        let api = self.api()?;
        if !checked(authorized, || unsafe {
            (api.1.set_take)(take as *mut c_void, name.as_ptr(), value)
        })? {
            return Err(format!(
                "REAPER rejected take field {}",
                name.to_string_lossy()
            ));
        }
        Ok(())
    }

    /// 读**任意一条 take**此刻的方向位（逐 take 倒放的自校验用）。
    ///
    /// 与 [`Self::reversed_now`] 同一口径：方向位（若有）或负速率；读不到方向位
    /// 按正放处理（"从未倒放过"是正常形态，不是错误）。
    pub(crate) fn take_reversed_now(
        &self,
        take: usize,
        authorized: &impl Fn() -> bool,
    ) -> Result<bool, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self
                .host
                .on_host(move || self.take_reversed_now(take, authorized))?;
        }
        self.valid(take, c"MediaItem_Take*", authorized)?;
        if let Some(facts) = self
            .host
            .take_direction_facts(take as *mut c_void, authorized)
        {
            return Ok(facts.reversed);
        }
        let geometry = self
            .host
            .geometry
            .as_ref()
            .ok_or("REAPER geometry API unavailable")?;
        let rate = checked(authorized, || unsafe {
            (geometry.take_value)(take as *mut c_void, c"D_PLAYRATE".as_ptr())
        })?;
        Ok(rate.is_finite() && rate < 0.0)
    }

    /// 借宿主自己的动作把**任意一条 take**的方向切到 `reversed`（已经是它就不动）。
    ///
    /// [`Self::apply_take_direction`] 只作用于绑定 take；逐 take 倒放的目标是兄弟
    /// take —— 宿主动作作用于 item 的 active take，所以入口先把 `I_CURTAKE` 切到
    /// 目标、跑完切回来（[`super::host_action::NativeHost::run_item_action`] 的
    /// 既有纪律，音高包络创建走的就是同一条路）。
    pub(crate) fn apply_take_direction_on(
        &self,
        take: usize,
        reversed: bool,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        if self.take_reversed_now(take, authorized)? == reversed {
            return Ok(());
        }
        self.host.run_item_action(
            self.item as *mut c_void,
            take as *mut c_void,
            &super::host_action::TAKE_REVERSE,
            authorized,
        )
    }

    /// 宿主几何 API 读数束（兄弟 take 的 SOFFS/LENGTH/PLAYRATE/I_CHANMODE 读用）。
    ///
    /// 【为什么不是 `api()`】`api()` 还要求写 API 存在；兄弟 take 的**读数**在
    /// 只读宿主上也成立，不该被写能力门挡住。
    pub(crate) fn host_geometry_api(&self) -> Option<&super::GeometryApi> {
        self.host.geometry.as_ref()
    }

    /// 读任意一条 take 的方向事实（`PCM_Source_GetSectionInfo`）。
    pub(crate) fn host_take_direction_facts(
        &self,
        take: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> Option<super::TakeDirectionFacts> {
        self.host.take_direction_facts(take, authorized)
    }

    /// 读任意一条 take 的媒体总时长（`GetMediaSourceLength`）。
    pub(crate) fn host_take_source_length(
        &self,
        take: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> Option<f64> {
        self.host.take_source_length(take, authorized)
    }

    /// 绑定 take 的指针（回滚要区分"这条写的是绑定 take 还是兄弟 take"）。
    pub(crate) fn bound_take(&self) -> usize {
        self.take
    }

    /// 宿主是否具备 take 字段写能力（逐 take 声道模式预检用；语义同
    /// `NativeHost::can_edit_clips`）。
    pub(crate) fn host_can_write_take_fields(&self) -> bool {
        self.host.can_edit_clips()
    }

    /// 只重命名当前真实active take；字符串通过REAPER官方setter写入，不改HFS孤立名称。
    pub(crate) fn set_take_name(
        &self,
        name: &str,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.set_take_name(name, authorized))?;
        }
        self.verify(authorized)?;
        if name.len() > 8192 || name.contains('\0') {
            return Err("take name budget or NUL rejected".into());
        }
        let mut bytes = std::ffi::CString::new(name)
            .map_err(|_| "take name contains NUL")?
            .into_bytes_with_nul();
        let api = self.api()?;
        if !checked(authorized, || unsafe {
            (api.1.set_take_string)(
                self.take as *mut c_void,
                c"P_NAME".as_ptr(),
                bytes.as_mut_ptr().cast(),
                true,
            )
        })? {
            return Err("REAPER rejected take name".into());
        }
        Ok(())
    }
    /// 目标轨道由另一真实region的直接绑定证明，不接受任意JS指针/轨道编号。
    pub(crate) fn move_to(
        &self,
        destination: &Self,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self
                .host
                .on_host(|| self.move_to(destination, authorized))?;
        }
        self.verify(authorized)?;
        destination.verify(authorized)?;
        if !self.same_project(destination) {
            return Err("cannot move item across host projects".into());
        }
        self.valid(destination.track, c"MediaTrack*", authorized)?;
        // 跨轨移动会改变 item 的父轨 ⇒ 宿主的 ARA 图跟着变（同一次调用里回调）。
        let _call = crate::host::HostCallGuard::enter("item.move");
        let api = self.api()?;
        if !checked(authorized, || unsafe {
            (api.1.move_item)(self.item as *mut c_void, destination.track as *mut c_void)
        })? {
            return Err("REAPER rejected item track move".into());
        }
        Ok(())
    }
    /// 触发宿主刷新和真实ARA回流，不直接篡改插件timeline几何。
    pub(crate) fn update(&self, authorized: &impl Fn() -> bool) -> Result<(), String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.update(authorized))?;
        }
        self.verify(authorized)?;
        // 【为什么这一对必须包在重入守卫里】`UpdateItem` + `UpdateArrange` 会让宿主
        // **同步**回调 ARA（`beginEditing` / `endEditing`）。守卫让那次回调知道
        // 自己正处在一次宿主调用里，于是它只标记脏、只排队 —— 不再等准备 worker。
        // 现场那 2 s 的 `wait_idle_until` 与随后的 `AppHangB1` 就是漏了这一层。
        let _call = crate::host::HostCallGuard::enter("item.update");
        let api = self.api()?;
        checked(authorized, || unsafe {
            (api.1.update)(self.item as *mut c_void)
        })?;
        checked(authorized, || unsafe { (api.1.arrange)() })
    }
    /// 只刷新单个 Item，**不**碰 arrange。
    ///
    /// 【为什么单独拆出来】`UpdateArrange` 是一次全局重绘：它让宿主重新走一遍
    /// 时间轴布局，并同步回调每个 ARA 实例。批量写 N 条时逐条调用它是 N 次全量
    /// 重排；正确做法是"每条 `UpdateItem` 一次、整批 `UpdateArrange` 一次"。
    pub(crate) fn update_item_only(&self, authorized: &impl Fn() -> bool) -> Result<(), String> {
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.update_item_only(authorized))?;
        }
        self.verify(authorized)?;
        let _call = crate::host::HostCallGuard::enter("item.update");
        let api = self.api()?;
        checked(authorized, || unsafe {
            (api.1.update)(self.item as *mut c_void)
        })?;
        Ok(())
    }
    /// 只做一次 arrange 刷新（整批一次，放在全部 `UpdateItem` 之后）。
    pub(crate) fn update_arrange(&self, authorized: &impl Fn() -> bool) -> Result<(), String> {
        if std::thread::current().id() != self.host.thread {
            return self.host.on_host(|| self.update_arrange(authorized))?;
        }
        let _call = crate::host::HostCallGuard::enter("arrange.update");
        let api = self.api()?;
        checked(authorized, || unsafe { (api.1.arrange)() })?;
        Ok(())
    }
}

/// 写完 MIDI 内容之后 `D_LENGTH` 应该是多少；`None` = 不写。
///
/// # 三条判据
///
/// 1. `content_sec` 是**源域**长度，`D_LENGTH` 是**工程域**播放长度 —— 相差一个速率；
/// 2. 只增不减：长度是**放置**语义，一次音符编辑不该改变片段在时间轴上的宽度；
/// 3. 值没变就不写：省一次宿主调用，也省一条撤销项。
///
/// 【为什么抽成纯函数】它是"编辑不该改宽度"这条不变式的唯一实现处，因此可以脱离
/// `HostClipTarget` 单测 —— 假宿主无论如何都测不到"宿主拒绝缩短"这种行为，
/// 只有判据本身可以被证明。
fn item_length_for_content(current_sec: f64, content_sec: f64, rate: f64) -> Option<f64> {
    // 速率未知（NaN）或接近 0 时**不写**：除以它会把长度放大成无穷，
    // 而"读不到速率"不等于"速率是 1"。
    if rate.is_nan() || rate <= 1e-9 {
        return None;
    }
    let current = if current_sec.is_finite() {
        current_sec.max(0.001)
    } else {
        0.001
    };
    let desired = (content_sec / rate).max(0.001);
    let item_length = desired.max(current);
    (item_length > current).then_some(item_length)
}

#[cfg(test)]
mod length_tests {
    use super::item_length_for_content;

    /// **E3**：删光音符不缩短片段。
    ///
    /// 【回归】旧实现无条件写 `length_sec / rate`，内容长度退化到 0 时 item 被压到
    /// 1 毫秒 —— 用户看到的是"片段被删掉了"。
    #[test]
    fn an_empty_take_never_shrinks_the_item() {
        assert_eq!(item_length_for_content(96.5, 0.0, 1.0), None);
        assert_eq!(item_length_for_content(96.5, 12.0, 1.0), None);
        // 内容变短也不写：宽度是放置语义。
        assert_eq!(item_length_for_content(8.0, 2.0, 1.0), None);
    }

    /// 把音符画到片段之外时，片段跟着变长 —— 否则超出的部分不发声。
    #[test]
    fn drawing_past_the_end_grows_the_item() {
        assert_eq!(item_length_for_content(8.0, 12.0, 1.0), Some(12.0));
        // 2 倍速下 12 秒源内容只占 6 秒工程时间 —— 比现有 8 秒短，不写。
        assert_eq!(item_length_for_content(8.0, 12.0, 2.0), None);
        assert_eq!(item_length_for_content(2.0, 12.0, 2.0), Some(6.0));
    }

    /// 速率读坏（0 / 非有限）时**不写**：宁可不改宽度，也不要写一个非有限值。
    #[test]
    fn a_broken_rate_skips_the_write() {
        assert_eq!(item_length_for_content(4.0, 8.0, 0.0), None);
        assert_eq!(item_length_for_content(4.0, 8.0, f64::NAN), None);
    }

    /// 现有长度读坏时按 1 毫秒兜底，而不是把 `NaN` 传播给宿主。
    #[test]
    fn a_broken_current_length_falls_back_to_one_millisecond() {
        assert_eq!(item_length_for_content(f64::NAN, 4.0, 1.0), Some(4.0));
        assert_eq!(item_length_for_content(0.0, 0.0, 1.0), None);
    }
}

#[cfg(test)]
mod label_tests {
    use super::undo_label;

    /// 撤销标签只保留 ASCII 字母数字与少数分隔符，并且有长度上限。
    ///
    /// 【为什么必须钉住】它直接进宿主自己的撤销栈（宿主界面会显示）。标签来自
    /// 前端，理论上可以是任意字符串；一条带控制字符或超长的标签会污染用户历史。
    #[test]
    fn undo_labels_stay_ascii_and_bounded() {
        assert_eq!(undo_label(None).to_str().unwrap(), "HiFiShifter");
        assert_eq!(
            undo_label(Some("param_curve")).to_str().unwrap(),
            "HiFiShifter: param_curve"
        );
        assert_eq!(
            undo_label(Some("   ")).to_str().unwrap(),
            "HiFiShifter",
            "空白标签不得留下一个空的冒号后缀"
        );
        assert_eq!(
            undo_label(Some("音高")).to_str().unwrap(),
            "HiFiShifter",
            "非 ASCII 字符必须被过滤掉"
        );
        let long = undo_label(Some(&"x".repeat(200)));
        assert!(
            long.to_str().unwrap().len() <= "HiFiShifter: ".len() + 40,
            "标签必须有长度上限"
        );
    }
}

#[cfg(test)]
mod anchor_tests {
    use super::{anchor_from_entropy, format_undo_anchor, next_undo_anchor, parse_undo_anchor};
    use std::collections::BTreeSet;

    #[test]
    fn the_anchor_text_round_trips_and_rejects_legacy_decimal() {
        let token = 0x0123_4567_89ab_cdefu64;
        assert_eq!(format_undo_anchor(token), "hfs2:0123456789abcdef");
        assert_eq!(parse_undo_anchor("hfs2:0123456789abcdef"), Some(token));
        assert_eq!(
            parse_undo_anchor("12"),
            None,
            "legacy decimal tokens are not identities"
        );
        assert_eq!(parse_undo_anchor("hfs2:1234"), None);
        assert_eq!(parse_undo_anchor("hfs2:0123456789ABCDEF"), None);
        assert_eq!(parse_undo_anchor(""), None);
    }

    #[test]
    fn generated_anchors_do_not_repeat_across_restarts_or_within_a_process() {
        let mut seen = BTreeSet::new();
        for counter in 0..10_000u64 {
            assert!(seen.insert(anchor_from_entropy(
                1_700_000_000_000_000_000,
                4242,
                counter
            )));
        }
        // 重启（时间或 pid 变化）必须给出不同的 token 流。
        assert_ne!(
            anchor_from_entropy(1_700_000_000_000_000_000, 4242, 0),
            anchor_from_entropy(1_700_000_000_000_000_001, 4242, 0)
        );
        assert_ne!(
            anchor_from_entropy(1_700_000_000_000_000_000, 4242, 0),
            anchor_from_entropy(1_700_000_000_000_000_000, 4243, 0)
        );
        let live: BTreeSet<u64> = (0..1_000).map(|_| next_undo_anchor()).collect();
        assert_eq!(
            live.len(),
            1_000,
            "the live generator must be collision-free"
        );
    }
}
