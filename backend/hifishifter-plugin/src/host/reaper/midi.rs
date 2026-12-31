//! REAPER 原生 MIDI item/take 读写。
//!
//! ARA 2.0 没有 MIDI 对象；MIDI 只能走宿主原生 API。本模块把官方
//! reaper_plugin_functions.h 中稳定的 MIDI_* / CreateNewMIDIItemInProj
//! 一束函数收在一起，并用与现有 take 枚举完全相同的授权/线程纪律调用。
use super::midi_time::HostMidiTimeMap;
use super::{checked, NativeHost};
use crate::host::geometry::HostClipGeometry;
use hifishifter_kernel::midi_event_table::{expression_message, MidiEvent, MidiEventTable};
use hifishifter_kernel::midi_import::MidiNoteEvent;
use hifishifter_kernel::midi_take::{ExpressionRoundTrip, MidiTakeData};
use std::ffi::{c_char, c_void};
use std::sync::Arc;

pub(super) type ActiveTake = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
pub(super) type TakeIsMidi = unsafe extern "C" fn(*mut c_void) -> bool;
pub(super) type MidiCountEvts =
    unsafe extern "C" fn(*mut c_void, *mut i32, *mut i32, *mut i32) -> bool;
pub(super) type MidiGetNote = unsafe extern "C" fn(
    *mut c_void,
    i32,
    *mut bool,
    *mut bool,
    *mut f64,
    *mut f64,
    *mut i32,
    *mut i32,
    *mut i32,
) -> bool;
pub(super) type MidiGetAllEvts = unsafe extern "C" fn(*mut c_void, *mut c_char, *mut i32) -> bool;
pub(super) type MidiSetAllEvts = unsafe extern "C" fn(*mut c_void, *const c_char, i32) -> bool;
pub(super) type MidiGetHash = unsafe extern "C" fn(*mut c_void, bool, *mut c_char, i32) -> bool;
pub(super) type MidiProjTimeFromPpq = unsafe extern "C" fn(*mut c_void, f64) -> f64;
pub(super) type MidiPpqFromProjTime = unsafe extern "C" fn(*mut c_void, f64) -> f64;
pub(super) type MidiSort = unsafe extern "C" fn(*mut c_void);
pub(super) type CreateMidiItem =
    unsafe extern "C" fn(*mut c_void, f64, f64, *const bool) -> *mut c_void;
pub(super) type TrackFxInstrument = unsafe extern "C" fn(*mut c_void) -> i32;

/// 一条宿主 MIDI take 的读取结果。
///
/// # 两个哈希，两种用途（本模块最重要的一条约定）
///
/// | 字段 | 谁产生 | 用途 | 能跨序列化边界吗 |
/// |---|---|---|---|
/// | `host_token` | 宿主 `MIDI_GetHash`（可能没有） | **变更令牌**：宿主那边变了吗 | 能（只用于比较） |
/// | `data.content_hash` | `MidiTakeData::refresh_hash()`（blake3） | **CAS 令牌**：这是不是我看到的那一份 | 不能（`skip_serializing`） |
///
/// 【为什么必须拆成两个名字】它们此前共用 `content_hash` 一个字段，于是
/// `edit_midi_take` 拿**宿主令牌**去比前端手里的**规范哈希** —— 永远不等，
/// 每一次编辑都报 `midi_take_conflict`。那不是偶发冲突，是确定性失败。
pub(crate) struct MidiTakeSnapshot {
    /// 宿主的变更令牌；`None` = 宿主没有提供（空 take / 宿主版本差异）。
    ///
    /// 【为什么允许缺席】它只回答"内容变了吗"。缺席只意味着这条**快速路径**不可用，
    /// 不意味着"没有内容" —— 后者由 `data` 回答。
    pub host_token: Option<String>,
    /// 规范化后的内容。其中 `content_hash` **恒为**规范哈希（见 `build_midi_snapshot`）。
    pub data: MidiTakeData,
    /// 这份内容是从哪条路径读出来的。**决定能力位**，不由内容决定。
    pub read_path: MidiReadPath,
}

/// 一张 take 的内容是怎么读出来的。
///
/// 【为什么这是一个值，而不是一个日志行】它决定两件用户看得见的事：
///
/// 1. **控制器行能不能写。** `NotesOnly` 意味着 CC / PB / SysEx / Meta 全都没读
///    到 —— 此时任何整表写回都会把用户在这些 lane 上的内容**删掉**。
/// 2. **能力位是什么。** 旧实现里 `expression_round_trip` 是个返回常量的函数，
///    于是"能不能无损写回"与"实际怎么读的"毫无关系 —— 那是对前端的谎。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MidiReadPath {
    /// 宿主事件表（`MIDI_GetAllEvts`）：字节级完整，写回无损。
    EventTable,
    /// `MIDI_GetNote` 兜底：只有音符，控制器面一律只读（见 I710）。
    NotesOnly,
}

impl MidiReadPath {
    /// 这条读路径下，控制器事件能否无损写回宿主。
    pub(crate) fn expression_round_trip(self) -> ExpressionRoundTrip {
        match self {
            // 事件表写回是**字节级**的：SysEx / Meta / 未知状态都经 `Raw` 原样保留。
            Self::EventTable => ExpressionRoundTrip::Full,
            // 兜底路径连一个 CC 都没读到，写回只会写音符 —— 对控制器面是有损的。
            Self::NotesOnly => ExpressionRoundTrip::NotesAndControllersOnly,
        }
    }

    /// 这条读路径下，整表写回是否会丢掉用户看不见的内容。
    pub(crate) fn write_is_lossy(self) -> bool {
        matches!(self, Self::NotesOnly)
    }

    /// 上屏 / 日志用的短名。
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::EventTable => "EventTable",
            Self::NotesOnly => "NotesOnly",
        }
    }
}

/// 由原始读取结果装配一条快照 —— **纯函数**，宿主调用之外的全部逻辑都在这里。
///
/// 三件事，顺序固定：
///
/// 1. `normalize()`：排序 / 丢弃坏事件 / 补齐长度；
/// 2. `refresh_hash()`：**恒算**，不看旧值 —— 这是 CAS 基准的唯一来源；
/// 3. `host_token` 原样保留（可能 `None`），**绝不**写进 `data.content_hash`。
///
/// 【为什么单独成函数】它是"两个哈希空间"这条契约的唯一实现处，因此可以脱离
/// 宿主 API 单测；`read_midi_take` 只剩"调 API、拼参数"。
fn build_midi_snapshot(
    mut data: MidiTakeData,
    host_token: Option<String>,
    read_path: MidiReadPath,
) -> Arc<MidiTakeSnapshot> {
    data.normalize();
    data.refresh_hash();
    Arc::new(MidiTakeSnapshot {
        host_token,
        data,
        read_path,
    })
}

/// 一次写回的附加事实。
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MidiWriteOutcome {
    /// 空内容先写 0 字节，宿主丢掉 MIDI 身份后才写 12 字节 all-notes-off。
    pub used_empty_fallback: bool,
}

pub(super) struct MidiApi {
    pub active_take: Option<ActiveTake>,
    pub take_is_midi: TakeIsMidi,
    pub count: MidiCountEvts,
    pub get_note: MidiGetNote,
    pub get_all: MidiGetAllEvts,
    pub set_all: Option<MidiSetAllEvts>,
    pub hash: Option<MidiGetHash>,
    pub proj_time_from_ppq: MidiProjTimeFromPpq,
    pub ppq_from_proj_time: Option<MidiPpqFromProjTime>,
    pub sort: Option<MidiSort>,
    pub create_item: Option<CreateMidiItem>,
    pub track_fx_instrument: Option<TrackFxInstrument>,
}

impl MidiApi {
    pub(super) fn has_read(&self) -> bool {
        true
    }
    pub(super) fn has_write(&self) -> bool {
        self.set_all.is_some() && self.sort.is_some() && self.ppq_from_proj_time.is_some()
    }
    pub(super) fn has_create(&self) -> bool {
        self.create_item.is_some()
            && self.set_all.is_some()
            && self.sort.is_some()
            && self.active_take.is_some()
            && self.ppq_from_proj_time.is_some()
    }
}

impl NativeHost {
    /// 新建一个宿主 MIDI item，并把 Take 数据写进去。返回 item GUID。
    pub(super) fn create_midi_item(
        self: &Arc<Self>,
        track: *mut c_void,
        start_sec: f64,
        length_sec: f64,
        data: &MidiTakeData,
        name: &str,
        authorized: &impl Fn() -> bool,
    ) -> Result<String, String> {
        if std::thread::current().id() != self.thread {
            return self.on_host(|| {
                self.create_midi_item(track, start_sec, length_sec, data, name, authorized)
            })?;
        }
        let api = self.midi.as_ref().ok_or("host MIDI API unavailable")?;
        let create = api
            .create_item
            .ok_or("host MIDI item creation unavailable")?;
        if !start_sec.is_finite() || !length_sec.is_finite() || length_sec <= 0.0 {
            return Err("invalid MIDI item geometry".into());
        }
        let item = checked(authorized, || unsafe {
            create(track, start_sec, start_sec + length_sec, std::ptr::null())
        })?;
        if item.is_null() {
            return Err("REAPER rejected MIDI item creation".into());
        }
        let active_take = api.active_take.ok_or("host active-take API unavailable")?;
        let take = checked(authorized, || unsafe { active_take(item) })?;
        if take.is_null() {
            return Err("new MIDI item has no active take".into());
        }
        // 新建 item 的时基是 creation 的初始条件：源域与工程域同起点、速率 1。
        let map = HostMidiTimeMap::for_new_item(start_sec);
        let events = encode_events(data, &map, api, take, authorized)?;
        let _ = apply_event_table(api, take, &events, authorized)?;
        let write = self
            .write
            .as_ref()
            .ok_or("host item write API unavailable")?;
        let _ = checked(authorized, || unsafe {
            (write.set_item)(item, c"D_POSITION".as_ptr(), start_sec)
        });
        let _ = checked(authorized, || unsafe {
            (write.set_item)(item, c"D_LENGTH".as_ptr(), length_sec)
        });
        if !name.is_empty() {
            let mut bytes = name.as_bytes().to_vec();
            bytes.push(0);
            let _ = checked(authorized, || unsafe {
                (write.set_take_string)(take, c"P_NAME".as_ptr(), bytes.as_mut_ptr().cast(), true)
            });
        }
        item_guid(self, item, authorized)
    }

    /// 覆盖一条已有 take 的 MIDI 数据；调用方负责 undo block 与后续清单刷新。
    pub(super) fn write_midi_take(
        &self,
        take: *mut c_void,
        geometry: &HostClipGeometry,
        data: &MidiTakeData,
        authorized: &impl Fn() -> bool,
    ) -> Result<MidiWriteOutcome, String> {
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.write_midi_take(take, geometry, data, authorized))?;
        }
        let api = self.midi.as_ref().ok_or("host MIDI API unavailable")?;
        let map = HostMidiTimeMap::for_take(geometry);
        let events = encode_events(data, &map, api, take, authorized)?;
        apply_event_table(api, take, &events, authorized)
    }
}

/// 写入事件表、排序、并核对"这条 take 仍然是 MIDI take"。
///
/// # 顺序为什么是 0 字节优先
///
/// 空内容写 0 字节才是真正的空表。旧实现为了"保住 MIDI 身份"无条件追加一条
/// CC123，结果每个 take 都多出一条用户没有写过的控制器事件。现在只有宿主真的
/// 丢掉 MIDI 身份时才写 12 字节兜底；兜底本身也会被读回核对。
fn apply_event_table(
    api: &MidiApi,
    take: *mut c_void,
    events: &[u8],
    authorized: &impl Fn() -> bool,
) -> Result<MidiWriteOutcome, String> {
    let set_all = api.set_all.ok_or("host MIDI write unavailable")?;
    let sort = api.sort.ok_or("host MIDI sort unavailable")?;
    let mut used_empty_fallback = false;
    let mut accepted = checked(authorized, || unsafe {
        set_all(take, events.as_ptr().cast(), events.len() as i32)
    })?;
    if !accepted && events.is_empty() {
        let fallback = all_notes_off_table();
        accepted = checked(authorized, || unsafe {
            set_all(take, fallback.as_ptr().cast(), fallback.len() as i32)
        })?;
        used_empty_fallback = true;
    }
    if !accepted {
        return Err("REAPER rejected MIDI event write".into());
    }
    checked(authorized, || unsafe { sort(take) })?;
    if checked(authorized, || unsafe { (api.take_is_midi)(take) }).unwrap_or(false) {
        return Ok(MidiWriteOutcome {
            used_empty_fallback,
        });
    }
    if events.is_empty() && !used_empty_fallback {
        let fallback = all_notes_off_table();
        if checked(authorized, || unsafe {
            set_all(take, fallback.as_ptr().cast(), fallback.len() as i32)
        })? {
            checked(authorized, || unsafe { sort(take) })?;
            if checked(authorized, || unsafe { (api.take_is_midi)(take) }).unwrap_or(false) {
                log::warn!(
                    "[midi] empty take lost its MIDI identity; kept it alive with the 12-byte fallback"
                );
                return Ok(MidiWriteOutcome {
                    used_empty_fallback: true,
                });
            }
        }
    }
    Err(if events.is_empty() {
        "midi_take_lost_after_empty_write".into()
    } else {
        "midi_take_lost_after_write".into()
    })
}

/// 12 字节的最小合法事件表：tick 0 的 all-notes-off。
fn all_notes_off_table() -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    out.extend_from_slice(&0i32.to_le_bytes());
    out.push(0);
    out.extend_from_slice(&3i32.to_le_bytes());
    out.extend_from_slice(&[0xB0, 123, 0]);
    out
}

/// 把一条 take 的内容编码成 `MIDI_SetAllEvts` 的事件表。
///
/// 【时间的唯一入口】`map` 是源域秒 → 工程域秒的唯一换算处；本函数只做
/// "工程秒 → take tick" 的宿主调用，**不乘、不除任何常量**（见 `midi_time`）。
fn encode_events(
    data: &MidiTakeData,
    map: &HostMidiTimeMap,
    api: &MidiApi,
    take: *mut c_void,
    authorized: &impl Fn() -> bool,
) -> Result<Vec<u8>, String> {
    let ppq = api
        .ppq_from_proj_time
        .ok_or("host MIDI time conversion unavailable")?;
    let mut events = Vec::new();
    let tick_for = |time_sec: f64| -> i64 {
        let project = map.project_sec(time_sec);
        let absolute = checked(authorized, || unsafe { ppq(take, project) }).unwrap_or(0.0);
        absolute.round().max(0.0) as i64
    };
    for note in &data.notes {
        if note.velocity == 0 || note.end_sec <= note.start_sec {
            continue;
        }
        let channel = note.channel.min(15);
        let key = note.note.round().clamp(0.0, 127.0) as u8;
        // mute 是 flags bit 2。静音音符必须留在事件表里，否则用户取消静音时
        // 就再也找不到它了。
        let flags = if note.muted { 2 } else { 0 };
        events.push(MidiEvent::new(
            tick_for(note.start_sec),
            flags,
            vec![0x90 | channel, key, note.velocity.min(127)],
        ));
        events.push(MidiEvent::new(
            tick_for(note.end_sec),
            flags,
            vec![0x80 | channel, key, note.release_velocity.min(127)],
        ));
    }
    for event in &data.expression {
        let Some(message) = expression_message(&event.kind) else {
            continue;
        };
        if message.is_empty() {
            continue;
        }
        events.push(MidiEvent::new(tick_for(event.time_sec), 0, message));
    }
    MidiEventTable::new(events).encode()
}

fn item_guid(
    host: &NativeHost,
    item: *mut c_void,
    authorized: &impl Fn() -> bool,
) -> Result<String, String> {
    let geometry = host.geometry.as_ref().ok_or("host geometry unavailable")?;
    let mut bytes = [0u8; 64];
    if !checked(authorized, || unsafe {
        (geometry.item_guid)(item, c"GUID".as_ptr(), bytes.as_mut_ptr().cast(), false)
    })? {
        return Err("REAPER item GUID unavailable".into());
    }
    if bytes[38] != 0 || bytes[0] != b'{' || bytes[37] != b'}' {
        return Err("invalid REAPER item GUID".into());
    }
    Ok(String::from_utf8_lossy(&bytes[..38]).into_owned())
}

impl NativeHost {
    /// 读取一条 take 的 MIDI 内容。
    ///
    /// # 三种返回值，**不要**把它们压成两种
    ///
    /// - `Ok(None)`：这条 take **不是** MIDI，或宿主根本没有 MIDI API。唯一合法的缺席；
    /// - `Ok(Some(snapshot))`：读到了。**可能是空的** —— 0 个音符仍然是一条 MIDI take；
    /// - `Err(reason)`：宿主说它是 MIDI，但这次读不出来。
    ///
    /// 【为什么必须是 `Result`】旧实现把三种情况压成 `Option::None`，而 `workspace`
    /// 把 `None` 解释成"沿用上一轮内容"。于是"读不到"与"读到了空"在产品上变成同一个
    /// 结果：用户在宿主里把音符全删掉，插件的画布永远停在删除前。
    /// **空是一个值，不是一次失败。**
    pub(super) fn read_midi_take(
        &self,
        take: *mut c_void,
        geometry: &HostClipGeometry,
        authorized: &impl Fn() -> bool,
    ) -> Result<Option<Arc<MidiTakeSnapshot>>, String> {
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.read_midi_take(take, geometry, authorized))?;
        }
        let Some(api) = self.midi.as_ref() else {
            // 宿主没有 MIDI 扩展：这条 take 对我们不是 MIDI。不是错误。
            return Ok(None);
        };
        if take.is_null()
            || !checked(authorized, || unsafe { (api.take_is_midi)(take) }).unwrap_or(false)
        {
            return Ok(None);
        }
        // 读路径与写路径共用同一个时基类型：一个 take 只有一套换算。
        let map = HostMidiTimeMap::for_take(geometry);
        let tick_to_sec = |tick: i64| -> Option<f64> {
            let project = checked(authorized, || unsafe {
                (api.proj_time_from_ppq)(take, tick as f64)
            })
            .ok()?;
            let source = map.source_sec(project);
            (source.is_finite() && source >= 0.0).then_some(source)
        };
        /*
         * 【事件表是唯一权威】`MIDI_CountEvts` 对空 take 会返回 false，而同一
         * take 在 ReaScript 里返回 true/n=0。拿它当“空/非空”的判据，就会把
         * “空”读成“坏”。这里先读事件表；只有事件表**被宿主拒绝**时才用 count
         * 做交叉校验，而且只有 count 明确说“有内容”时才降级。
         */
        let (data, read_path) = match read_all_events(api, take, authorized)? {
            EventTableRead::Table(bytes) => {
                if bytes.is_empty() {
                    // 空是一个值（D10），但它必须与计数自洽：宿主说“表是空的”
                    // 而计数说有事件，那是真故障，不许当空 —— 否则下一次写回会
                    // 把用户看不见的内容删掉。
                    ensure_the_empty_table_is_trustworthy(read_counts(api, take, authorized))?;
                }
                let mut table = MidiEventTable::decode(&bytes)?;
                strip_host_all_notes_off(&mut table);
                log::debug!(
                    "[midi] event table read path={} bytes={} events={}",
                    MidiReadPath::EventTable.as_str(),
                    bytes.len(),
                    table.events.len(),
                );
                (
                    midi_take_data(
                        table.notes(tick_to_sec),
                        table.expression(tick_to_sec),
                        geometry,
                    ),
                    MidiReadPath::EventTable,
                )
            }
            EventTableRead::Rejected(reason) => {
                let counts = read_counts(api, take, authorized);
                match degrade_without_an_event_table(counts) {
                    DegradeWithoutTable::Empty => {
                        // 计数也读不出来，或明确说没有内容：空是唯一的答案。
                        log::debug!("[midi] event table rejected ({reason}); treating as empty");
                        (
                            midi_take_data(Vec::new(), Vec::new(), geometry),
                            MidiReadPath::EventTable,
                        )
                    }
                    DegradeWithoutTable::NotesOnly => {
                        /*
                         * 【兜底必须自报家门】`MIDI_GetNote` 只给音符：CC / PB /
                         * SysEx / Meta 一条都读不到。此时能力位必须降级（I710），
                         * 否则前端会以为控制器行可写，而整表写回会把它们删掉。
                         */
                        let notes = counts.map(|counts| counts.notes).unwrap_or(0);
                        log::debug!(
                            "[midi] event table rejected ({reason}); falling back to MIDI_GetNote ({notes} notes, controller lanes read-only)"
                        );
                        (
                            midi_take_data(
                                read_notes_from_count(api, take, &map, notes, authorized)?,
                                Vec::new(),
                                geometry,
                            ),
                            MidiReadPath::NotesOnly,
                        )
                    }
                }
            }
        };
        let host_token = read_hash(api, take, authorized);
        Ok(Some(build_midi_snapshot(data, host_token, read_path)))
    }

    /// 是否有 MIDI 读取能力。
    pub(crate) fn can_read_midi(&self) -> bool {
        self.midi.as_ref().is_some_and(MidiApi::has_read)
    }

    pub(crate) fn can_create_midi(&self) -> bool {
        self.midi.as_ref().is_some_and(MidiApi::has_create)
    }

    pub(crate) fn can_write_midi(&self) -> bool {
        self.midi.as_ref().is_some_and(MidiApi::has_write)
    }

    /// 轨道是否有 VSTi；用于决定新建 MIDI Take 的默认试听开关。
    #[allow(dead_code)]
    pub(super) fn track_has_instrument(
        &self,
        track: *mut c_void,
        authorized: &impl Fn() -> bool,
    ) -> bool {
        let Some(api) = self.midi.as_ref() else {
            return false;
        };
        let Some(fx) = api.track_fx_instrument else {
            return false;
        };
        checked(authorized, || unsafe { fx(track) >= 0 }).unwrap_or(false)
    }
}

fn read_hash(api: &MidiApi, take: *mut c_void, authorized: &impl Fn() -> bool) -> Option<String> {
    let hash = api.hash?;
    let mut buf = vec![0u8; 256];
    let ok = checked(authorized, || unsafe {
        hash(take, true, buf.as_mut_ptr().cast(), buf.len() as i32)
    })
    .unwrap_or(false);
    if !ok {
        return None;
    }
    let end = buf.iter().position(|byte| *byte == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..end]).into_owned())
}

/// 第一次读事件表时申请的字节数。
///
/// 一个 64 KiB 的表约等于 5000 条三字节事件；超过它的 take 会走一次增长重试
/// （上限见 `MAX_EVENT_TABLE_BYTES`）。绝大多数 take 一次读成。
const INITIAL_EVENT_TABLE_BYTES: usize = 64 * 1024;

/// 事件表的硬上限。超过它说明宿主给的数不可能是真的（一次越界拷贝就会崩）。
const MAX_EVENT_TABLE_BYTES: usize = 16 * 1024 * 1024;

/// 一次事件表读取的结局。
///
/// 【为什么要分两支而不是 `Result<Vec<u8>, String>`】“宿主给了字节”与“宿主拒绝
/// 这次读取”是两件事：前者可能是 0 字节（真的空表），后者必须走兜底。压成一个
/// `Err` 就会把空 take 当成故障 —— 那正是用户报的「清空全部音符就报错」。
#[derive(Debug)]
enum EventTableRead {
    /// 宿主给了字节。**可能是空的**。
    Table(Vec<u8>),
    /// 宿主拒绝了这次读取（不是这张 take 的 MIDI source，或缓冲区仍然不够）。
    Rejected(String),
}

/// `MIDI_CountEvts` 的三个预算。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MidiEventCounts {
    notes: i32,
    controllers: i32,
    text: i32,
}

impl MidiEventCounts {
    fn is_empty(self) -> bool {
        self.notes == 0 && self.controllers == 0 && self.text == 0
    }
}

/// 读 `MIDI_CountEvts`。`None` = 宿主这次也没给出答案。
fn read_counts(
    api: &MidiApi,
    take: *mut c_void,
    authorized: &impl Fn() -> bool,
) -> Option<MidiEventCounts> {
    let mut notes = 0i32;
    let mut controllers = 0i32;
    let mut text = 0i32;
    let ok = checked(authorized, || unsafe {
        (api.count)(take, &mut notes, &mut controllers, &mut text)
    })
    .unwrap_or(false);
    ok.then_some(MidiEventCounts {
        notes,
        controllers,
        text,
    })
}

/// 空表与计数必须自洽（纯函数，不碰宿主 API）。
///
/// 【为什么这条检查值得一次宿主调用】没有它，“读到了空”与“读坏了”在上游完全
/// 无法区分：一次静默的读取失败会被投影成一张空画布，而下一次写回会把用户看不见
/// 的音符**永久删掉**。有它之后，这种矛盾会被拒绝，清单闸门会保留上一轮内容并
/// 标记降级 —— 用户看到的是“读不出来”，而不是“东西没了”。
fn ensure_the_empty_table_is_trustworthy(counts: Option<MidiEventCounts>) -> Result<(), String> {
    let Some(counts) = counts else {
        // 计数也读不出来：空表就是唯一的答案（D10）。空 take 在 REAPER 上正是
        // 这个形状 —— `MIDI_CountEvts` 对空 take 返回 false，而事件表返回 0 字节。
        return Ok(());
    };
    if counts.is_empty() {
        return Ok(());
    }
    Err(format!(
        "host_midi_events_empty_but_counted: event table is empty but MIDI_CountEvts reports {} notes / {} controllers / {} text events",
        counts.notes, counts.controllers, counts.text
    ))
}

/// 事件表读不出来时，计数能告诉我们什么。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DegradeWithoutTable {
    /// 没有任何证据说这张表有内容 ⇒ 空表是答案，能力位不变。
    Empty,
    /// 计数说有音符 ⇒ 只能读音符，控制器面只读（I710）。
    NotesOnly,
}

/// 没有事件表时的裁决（纯函数，不碰宿主 API）。
///
/// 【为什么“计数也读不出来”算空】REAPER 对空 take 的 `MIDI_CountEvts` 返回
/// false。把它当故障，用户就永远清不空一条 take —— 那正是被修的那条报告。
fn degrade_without_an_event_table(counts: Option<MidiEventCounts>) -> DegradeWithoutTable {
    match counts {
        Some(counts) if !counts.is_empty() => DegradeWithoutTable::NotesOnly,
        _ => DegradeWithoutTable::Empty,
    }
}

/// 读一张 take 的事件表。
///
/// # 【为什么没有 NULL 查询】—— 本模块最重要的一条真话
///
/// `MIDI_GetAllEvts(take, NULL, &size)` **按设计**返回 false：它是“问需要多大”
/// 的查询模式（`if (!buf) { *bufsz = sz; return false; }`）。旧实现把它当成失败，
/// 于是插件**从来没有**用事件表读过 MIDI —— 每一次读取都走 `MIDI_GetNote` 兜底。
/// 真机日志（REAPER 7.85，计划 §0.2）在同一时刻给出两个互斥的答案：
///
/// | 谁 | 调用 | 结果 |
/// |---|---|---|
/// | ReaScript | 真实缓冲区 | `true`，36 字节 |
/// | 插件 | `NULL` 查询 | `false` ⇒ 记一条 “event table unavailable” |
///
/// 后果有三条：控制器面永远是空的（CC / PB / SysEx / Meta 全部读不到）、
/// `expression_round_trip` 恒为 Full 是对前端的谎、空 take 连兜底都失败
/// （`MIDI_CountEvts` 对空 take 也返回 false）⇒ 清空全部音符必然报
/// 「宿主 MIDI 事件表读取失败」。
///
/// 因此这里只有一条路：**给缓冲区**。容量不够时宿主会把需要的字节数写回
/// `*bufsz`，按它增长重试即可（上限 `MAX_EVENT_TABLE_BYTES`）。
fn read_all_events(
    api: &MidiApi,
    take: *mut c_void,
    authorized: &impl Fn() -> bool,
) -> Result<EventTableRead, String> {
    let get = api.get_all;
    let mut capacity = INITIAL_EVENT_TABLE_BYTES;
    loop {
        let mut buf = vec![0u8; capacity];
        let mut written = capacity as i32;
        let ok = checked(authorized, || unsafe {
            get(take, buf.as_mut_ptr().cast(), &mut written)
        })?;
        if ok {
            if written < 0 {
                return Err(format!("host MIDI event table wrote {written} bytes"));
            }
            let written = written as usize;
            if written > capacity {
                // 宿主说“成功”却声称写了比缓冲区更多的字节：拿它当内容会越界。
                return Err(format!("host MIDI event table wrote {written} bytes"));
            }
            buf.truncate(written);
            return Ok(EventTableRead::Table(buf));
        }
        // 宿主拒绝：只有两种可能 —— 缓冲区不够，或者这张 take 没有事件表。
        let needed = written.max(0) as usize;
        if needed > capacity {
            if needed > MAX_EVENT_TABLE_BYTES {
                return Err(format!(
                    "host MIDI event table needs {needed} bytes (limit {MAX_EVENT_TABLE_BYTES})"
                ));
            }
            capacity = needed;
            continue;
        }
        return Ok(EventTableRead::Rejected(format!(
            "host MIDI event table rejected the read (needed {needed} of {capacity} bytes)"
        )));
    }
}

/// 从 `MIDI_GetNote` 读取音符。只在事件表读不出来时作为交叉校验路径。
fn read_notes_from_count(
    api: &MidiApi,
    take: *mut c_void,
    map: &HostMidiTimeMap,
    notes_budget: i32,
    authorized: &impl Fn() -> bool,
) -> Result<Vec<MidiNoteEvent>, String> {
    if !(0..=500_000).contains(&notes_budget) {
        return Err(format!(
            "host MIDI event budget exceeded: {notes_budget} notes"
        ));
    }
    let mut notes = Vec::with_capacity(notes_budget as usize);
    let mut diagnostics = Vec::new();
    for index in 0..notes_budget {
        let mut selected = false;
        let mut muted = false;
        let mut start_ppq = 0.0;
        let mut end_ppq = 0.0;
        let mut channel = 0i32;
        let mut pitch = 0i32;
        let mut velocity = 0i32;
        let ok = checked(authorized, || unsafe {
            (api.get_note)(
                take,
                index,
                &mut selected,
                &mut muted,
                &mut start_ppq,
                &mut end_ppq,
                &mut channel,
                &mut pitch,
                &mut velocity,
            )
        })
        .unwrap_or(false);
        if !ok {
            diagnostics.push(format!("note {index} unreadable"));
            continue;
        }
        let project_start = checked(authorized, || unsafe {
            (api.proj_time_from_ppq)(take, start_ppq)
        })
        .unwrap_or(0.0);
        let project_end = checked(authorized, || unsafe {
            (api.proj_time_from_ppq)(take, end_ppq)
        })
        .unwrap_or(project_start);
        let start_sec = map.source_sec(project_start);
        let end_sec = map.source_sec(project_end);
        if end_sec <= start_sec || !start_sec.is_finite() || !end_sec.is_finite() {
            continue;
        }
        notes.push(MidiNoteEvent {
            start_sec,
            end_sec,
            note: pitch.clamp(0, 127) as f32,
            velocity: velocity.clamp(0, 127) as u8,
            channel: channel.clamp(0, 15) as u8,
            muted,
            release_velocity: 0,
        });
    }
    if !diagnostics.is_empty() {
        log::debug!("[midi] host take diagnostics: {:?}", diagnostics);
    }
    Ok(notes)
}

/// 丢掉 REAPER 在每条 MIDI source 末尾追加的 all-notes-off。
///
/// 【为什么读路径必须做这件事】宿主把“没有事件”表示成一张恰好 12 字节的表：
/// tick 0（或最后一个事件之后）一条 `B0 7B 00`。它是宿主的复位标记，不是用户
/// 画过的控制器。若原样投影成 `ControlChange { controller: 123 }`：
///
/// - 空 take 不再是空的 —— 清空全部音符之后画布上会留下一个没人画过的点；
/// - 每一次读回都比写进去的多一条事件，内容哈希因此永远对不上；
/// - 用户把 CC123 当成一条普通控制器去编辑，撤销栈里会多出宿主自己写的那一步。
///
/// 【为什么只丢最后一条】用户可能在中间画过 CC123（那是真实内容，必须保留）；
/// 宿主追加的那一条永远在排序后的末尾。只丢一条也避免把损坏数据里的多条
/// 复位标记当成用户内容。
fn strip_host_all_notes_off(table: &mut MidiEventTable) {
    let is_host_marker = table.events.last().is_some_and(|event| {
        event.message.len() == 3
            && event.message[0] & 0xF0 == 0xB0
            && event.message[1] == 123
            && event.message[2] == 0
    });
    if is_host_marker {
        table.events.pop();
    }
}

fn midi_take_data(
    notes: Vec<MidiNoteEvent>,
    expression: Vec<hifishifter_kernel::midi_take::MidiExpressionEvent>,
    geometry: &HostClipGeometry,
) -> MidiTakeData {
    MidiTakeData {
        pitch_source: hifishifter_kernel::midi_take::PitchSourceState::default(),
        pitch_target: hifishifter_kernel::midi_take::PitchSourceTarget::default(),
        legacy_role: None,
        legacy_pitch_reference: None,
        notes,
        expression,
        // 【源总长可能是 0】REAPER 对 MIDI source 常常报 0（它不是采样文件）。
        // 0 会让"内容长度"退化成 0 ⇒ Loop 周期未知、裁剪窗口无意义。此时用
        // item 消费的源域长度（时长 × 速率）兜底 —— 那是这段内容真实覆盖的范围。
        length_sec: geometry
            .source_length_sec
            .filter(|length| length.is_finite() && *length > 0.0)
            .unwrap_or_else(|| geometry.duration_sec * geometry.play_rate_signed.abs().max(1e-6))
            .max(0.0),
        source_bpm: 0.0,
        ticks_per_beat: 0,
        pitch_bend_ranges: hifishifter_kernel::midi_take::default_pitch_bend_ranges(),
        tempo_map: Vec::new(),
        time_signatures: Vec::new(),
        key_signatures: Vec::new(),
        name: String::new(),
        source_path: String::new(),
        content_hash: String::new(),
        preview: Default::default(),
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::{build_midi_snapshot, MidiReadPath};
    use hifishifter_kernel::midi_import::MidiNoteEvent;
    use hifishifter_kernel::midi_take::{
        ExpressionRoundTrip, MidiExpressionEvent, MidiExpressionKind, MidiTakeData,
    };

    fn note(start: f64, end: f64, pitch: f32) -> MidiNoteEvent {
        MidiNoteEvent {
            start_sec: start,
            end_sec: end,
            note: pitch,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        }
    }

    /// **CAS 基准必须恒为规范哈希**，与宿主令牌无关。
    ///
    /// 【回归】旧实现在这里塞的是 `MIDI_GetHash` 的字符串，而前端手里的
    /// `expectedHash` 是 blake3 —— 两者永远不等，于是 `edit_midi_take` 的每一次
    /// CAS 都失败（现场：`midi_take_conflict` 100% 复现）。
    #[test]
    fn a_host_snapshot_hash_is_always_canonical() {
        let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0)], 4.0, "x".into());
        // 模拟"上一次读取留下的宿主令牌"：它必须被重算覆盖。
        data.content_hash = "0f0f0f0f0f0f0f0f".into();
        let snapshot = build_midi_snapshot(
            data,
            Some("0f0f0f0f0f0f0f0f".into()),
            MidiReadPath::EventTable,
        );
        let mut expected = snapshot.data.clone();
        expected.refresh_hash();
        assert_eq!(snapshot.data.content_hash, expected.content_hash);
        assert_eq!(snapshot.data.content_hash.len(), 64, "blake3 十六进制");
        assert_ne!(
            snapshot.data.content_hash,
            snapshot.host_token.clone().unwrap_or_default(),
            "两个哈希空间不能混用"
        );
    }

    /// **空是一个值，不是一次失败。**
    ///
    /// 【回归】用户删光音符后，旧实现读到"没有事件"就返回 `None`，上游据此保留上一轮
    /// 内容 —— 画布永远停在删除前。空 take 必须给出一个**非空哈希的空快照**。
    #[test]
    fn an_empty_midi_take_is_a_snapshot_with_a_non_empty_hash() {
        let empty = build_midi_snapshot(
            MidiTakeData::new_midi_take(Vec::new(), 4.0, "x".into()),
            None,
            MidiReadPath::EventTable,
        );
        assert!(empty.data.notes.is_empty());
        assert!(
            !empty.data.content_hash.is_empty(),
            "空内容也有规范哈希（否则上游会把'没有哈希'读成'没有内容'）"
        );
        let filled = build_midi_snapshot(
            MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0)], 4.0, "x".into()),
            None,
            MidiReadPath::EventTable,
        );
        assert_ne!(
            empty.data.content_hash, filled.data.content_hash,
            "删光音符必须改变内容哈希 —— 否则清单闸门看不见这次变更"
        );
    }

    /// 宿主不给令牌（空 take / 旧版本）时，内容仍然完整可用。
    #[test]
    fn a_missing_host_token_does_not_make_the_content_empty() {
        let snapshot = build_midi_snapshot(
            MidiTakeData::new_midi_take(vec![note(0.5, 1.5, 64.0)], 4.0, "x".into()),
            None,
            MidiReadPath::EventTable,
        );
        assert_eq!(snapshot.host_token, None);
        assert_eq!(snapshot.data.notes.len(), 1);
        assert!(!snapshot.data.content_hash.is_empty());
    }

    /// **能力位由读路径决定，不由内容决定。**
    ///
    /// 【回归】旧实现是 `expression_round_trip(_data) -> Full`：一个不看内容的
    /// 常量。于是“能不能无损写回”与实际怎么读的毫无关系 —— 当读取走了
    /// `MIDI_GetNote` 兜底（一个 CC 都没读到）时，前端仍然拿到 `Full`，以为
    /// 控制器行可写；一旦写回，用户在这些 lane 上的内容就被整表替换掉了。
    #[test]
    fn the_read_path_decides_the_capability_bit() {
        assert_eq!(
            MidiReadPath::EventTable.expression_round_trip(),
            ExpressionRoundTrip::Full
        );
        assert_eq!(
            MidiReadPath::NotesOnly.expression_round_trip(),
            ExpressionRoundTrip::NotesAndControllersOnly
        );
        assert!(MidiReadPath::NotesOnly.write_is_lossy());
        assert!(!MidiReadPath::EventTable.write_is_lossy());
    }

    /// 含 SysEx / Meta 的 take 在事件表路径下仍然是无损的（字节级 `Raw` 保留）。
    #[test]
    fn sysex_or_meta_is_not_a_degradation_on_the_event_table_path() {
        let mut with_sysex = MidiTakeData::new_midi_take(Vec::new(), 4.0, "x".into());
        with_sysex.expression.push(MidiExpressionEvent {
            time_sec: 0.25,
            kind: MidiExpressionKind::SysEx {
                data: vec![0x7e, 0x7f],
            },
        });
        let snapshot = build_midi_snapshot(with_sysex, None, MidiReadPath::EventTable);
        assert_eq!(
            snapshot.read_path.expression_round_trip(),
            ExpressionRoundTrip::Full
        );
    }
}

/// 宿主追加的 all-notes-off 不是用户内容。
///
/// 【回归】REAPER 对每条 MIDI source 都在末尾补一条 `B0 7B 00`。旧读路径把它
/// 投影成 `ControlChange { controller: 123 }`，于是“清空全部音符”之后画布上
/// 永远留着一个没人画过的控制器点，空 take 也不再是空。
#[test]
fn the_hosts_trailing_all_notes_off_is_not_user_content() {
    let mut table = MidiEventTable::new(vec![
        MidiEvent::new(0, 0, vec![0x90, 60, 100]),
        MidiEvent::new(960, 0, vec![0x80, 60, 0]),
        MidiEvent::new(960, 0, vec![0xB0, 123, 0]),
    ]);
    strip_host_all_notes_off(&mut table);
    assert_eq!(table.events.len(), 2);
    assert!(table
        .expression(|tick| Some(tick as f64 / 960.0))
        .is_empty());
}

/// 用户自己写在**中间**的 CC123 必须保留（只有末尾那一条是宿主标记）。
#[test]
fn a_user_cc123_in_the_middle_survives() {
    let mut table = MidiEventTable::new(vec![
        MidiEvent::new(100, 0, vec![0xB0, 123, 0]),
        MidiEvent::new(960, 0, vec![0x80, 60, 0]),
    ]);
    strip_host_all_notes_off(&mut table);
    assert_eq!(table.events.len(), 2);
}

/// 空表仍然是空表（没有标记可丢）。
#[test]
fn stripping_an_empty_table_is_a_no_op() {
    let mut table = MidiEventTable::new(Vec::new());
    strip_host_all_notes_off(&mut table);
    assert!(table.is_empty());
}

#[cfg(test)]
mod encode_tests {
    use super::super::midi_time::HostMidiTimeMap;
    use super::{apply_event_table, encode_events, MidiApi, MidiTakeData};
    use hifishifter_kernel::midi_import::MidiNoteEvent;
    use std::cell::RefCell;
    use std::ffi::{c_char, c_void};

    /// 假宿主是一条 480 PPQ / 120 BPM 的 take：每秒源时间 `PPQ × BPM / 60` 个 tick。
    ///
    /// 【为什么用公式】那个值正是此前被误当协议常量的数；写成公式之后，
    /// "这个目录里不得再出现那个字面量"这条门禁才能真的按字符串扫。
    const PPQ: f64 = 480.0;
    const BPM: f64 = 120.0;

    fn ticks_per_sec() -> f64 {
        PPQ * BPM / 60.0
    }

    thread_local! {
        /// 假宿主收到的最后一帧事件表。长度 0 = 写入被拒。
        static WRITTEN: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn take_is_midi(_take: *mut c_void) -> bool {
        true
    }

    unsafe extern "C" fn take_is_not_midi(_take: *mut c_void) -> bool {
        false
    }

    unsafe extern "C" fn ppq_from_proj_time(_take: *mut c_void, project_sec: f64) -> f64 {
        project_sec * ticks_per_sec()
    }

    unsafe extern "C" fn proj_time_from_ppq(_take: *mut c_void, tick: f64) -> f64 {
        tick / ticks_per_sec()
    }

    /// 假 `MIDI_SetAllEvts`：**拒绝 0 字节**。
    ///
    /// 【为什么必须让假宿主也拒绝】真实宿主对空 buffer 的处置正是这次缺陷的起点
    /// （`test.3`：0 个音符 + 一条 all-notes-off，随后 take 失去 MIDI 身份）。
    /// 假宿主若"接受一切"，"空内容写 all-notes-off"这条契约就没有判据。
    unsafe extern "C" fn set_all(_take: *mut c_void, buf: *const c_char, len: i32) -> bool {
        if len <= 0 || buf.is_null() {
            return false;
        }
        let bytes = unsafe { std::slice::from_raw_parts(buf.cast::<u8>(), len as usize) };
        WRITTEN.with(|cell| *cell.borrow_mut() = bytes.to_vec());
        true
    }

    unsafe extern "C" fn sort(_take: *mut c_void) {}

    unsafe extern "C" fn count(
        _take: *mut c_void,
        notes: *mut i32,
        cc: *mut i32,
        text: *mut i32,
    ) -> bool {
        unsafe {
            *notes = 0;
            *cc = 0;
            *text = 0;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn get_note(
        _take: *mut c_void,
        _index: i32,
        _selected: *mut bool,
        _muted: *mut bool,
        _start: *mut f64,
        _end: *mut f64,
        _channel: *mut i32,
        _pitch: *mut i32,
        _velocity: *mut i32,
    ) -> bool {
        false
    }

    unsafe extern "C" fn get_all(_take: *mut c_void, _buf: *mut c_char, size: *mut i32) -> bool {
        unsafe { *size = 0 };
        true
    }

    fn api_with(take_is_midi: super::TakeIsMidi) -> MidiApi {
        MidiApi {
            active_take: None,
            take_is_midi,
            count,
            get_note,
            get_all,
            set_all: Some(set_all),
            hash: None,
            proj_time_from_ppq,
            ppq_from_proj_time: Some(ppq_from_proj_time),
            sort: Some(sort),
            create_item: None,
            track_fx_instrument: None,
        }
    }

    fn api() -> MidiApi {
        api_with(take_is_midi)
    }

    /// 解出 `(绝对 tick, 消息)` 表；事件表格式见 `encode_events`。
    fn decode(buf: &[u8]) -> Vec<(i64, Vec<u8>)> {
        let mut out = Vec::new();
        let mut offset = 0usize;
        let mut tick = 0i64;
        while offset + 9 <= buf.len() {
            let delta = i32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());
            let len = i32::from_le_bytes(buf[offset + 5..offset + 9].try_into().unwrap());
            if len < 0 {
                break;
            }
            let end = offset + 9 + len as usize;
            if end > buf.len() {
                break;
            }
            tick += i64::from(delta.max(0));
            out.push((tick, buf[offset + 9..end].to_vec()));
            offset = end;
        }
        out
    }

    fn note(start: f64, end: f64) -> MidiNoteEvent {
        MidiNoteEvent {
            start_sec: start,
            end_sec: end,
            note: 60.0,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        }
    }

    /// **E1**：空内容先写 0 字节；宿主拒绝时才退回 12 字节兜底。
    #[test]
    fn an_empty_take_prefers_zero_bytes_and_falls_back() {
        let data = MidiTakeData::new_midi_take(Vec::new(), 4.0, "x".into());
        let map = HostMidiTimeMap::for_new_item(0.0);
        let events = encode_events(&data, &map, &api(), std::ptr::null_mut(), &|| true).unwrap();
        assert!(events.is_empty(), "空内容必须编码成 0 字节");
        let outcome = apply_event_table(&api(), std::ptr::null_mut(), &events, &|| true).unwrap();
        assert!(outcome.used_empty_fallback, "假宿主拒绝 0 字节，应退回兜底");
        assert_eq!(WRITTEN.with(|cell| cell.borrow().len()), 12);
    }

    /// **E2 的前半**：空内容写回之后，假宿主仍然认这条 take 是 MIDI take。
    #[test]
    fn an_empty_take_passes_the_write_and_keeps_its_identity() {
        let data = MidiTakeData::new_midi_take(Vec::new(), 4.0, "x".into());
        let map = HostMidiTimeMap::for_new_item(0.0);
        let events = encode_events(&data, &map, &api(), std::ptr::null_mut(), &|| true).unwrap();
        let outcome = apply_event_table(&api(), std::ptr::null_mut(), &events, &|| true).unwrap();
        assert!(outcome.used_empty_fallback);
        assert_eq!(WRITTEN.with(|cell| cell.borrow().len()), 12);
    }

    /// **E2 的后半**：写成功但 take 失去 MIDI 身份时，返回**可分类**的错误。
    ///
    /// 【为什么不能拍成 unknown】前端按这个字符串选文案（`midi_fail_empty_write`）；
    /// 一句"MIDI 编辑失败"让用户无法判断该重试还是该重开工程。
    #[test]
    fn a_lost_midi_take_is_reported_as_such() {
        let events = Vec::new();
        let error = apply_event_table(
            &api_with(take_is_not_midi),
            std::ptr::null_mut(),
            &events,
            &|| true,
        )
        .unwrap_err();
        assert_eq!(error, "midi_take_lost_after_empty_write");
    }

    /// 空表是合法内容；mute 是 flags，不是删除。
    #[test]
    fn an_empty_table_is_valid_and_mute_keeps_the_note() {
        let map = HostMidiTimeMap::for_new_item(0.0);
        let empty = MidiTakeData::new_midi_take(Vec::new(), 4.0, "x".into());
        let events = encode_events(&empty, &map, &api(), std::ptr::null_mut(), &|| true).unwrap();
        assert!(events.is_empty());

        let mut muted = MidiTakeData::new_midi_take(vec![note(0.0, 1.0)], 4.0, "x".into());
        muted.notes[0].muted = true;
        let events = encode_events(&muted, &map, &api(), std::ptr::null_mut(), &|| true).unwrap();
        let decoded = decode(&events);
        assert_eq!(decoded.len(), 2, "mute 只改 flags，音符仍在");
        assert_eq!(decoded[0].1[0], 0x90);
        assert_eq!(decoded[1].1[0], 0x80);
    }

    /// 假宿主也会拒绝 0 字节：空内容走兜底，而不是把失败推给用户。
    #[test]
    fn the_fake_host_rejects_an_empty_write() {
        let outcome = apply_event_table(&api(), std::ptr::null_mut(), &[], &|| true).unwrap();
        assert!(outcome.used_empty_fallback);
        assert_eq!(WRITTEN.with(|cell| cell.borrow().len()), 12);
    }

    /// 音符按**源域**时间落到 take 自己的 tick 上。
    ///
    /// 【回归】旧实现把 `MIDI_PPQFromProjTime` 的结果再乘一个常量，于是 0.25 秒
    /// 的音符落到 240 秒的位置（`test.2`：240 tick → 230,400 tick）。
    #[test]
    fn a_note_lands_on_its_own_tick() {
        let data = MidiTakeData::new_midi_take(vec![note(0.25, 0.5)], 4.0, "x".into());
        let map = HostMidiTimeMap::for_new_item(0.0);
        let events = encode_events(&data, &map, &api(), std::ptr::null_mut(), &|| true).unwrap();
        let decoded = decode(&events);
        assert_eq!(decoded.len(), 2, "note-on / note-off（不再追加 CC123）");
        assert_eq!(decoded[0].0, (0.25 * ticks_per_sec()).round() as i64);
        assert_eq!(decoded[1].0, (0.5 * ticks_per_sec()).round() as i64);
        assert_eq!(decoded[0].1[0], 0x90, "note-on");
        assert_eq!(decoded[1].1[0], 0x80, "note-off");
    }
}

#[cfg(test)]
mod read_tests {
    use super::{
        degrade_without_an_event_table, ensure_the_empty_table_is_trustworthy, read_all_events,
        DegradeWithoutTable, EventTableRead, MidiApi, MidiEventCounts, INITIAL_EVENT_TABLE_BYTES,
        MAX_EVENT_TABLE_BYTES,
    };
    use std::cell::RefCell;
    use std::ffi::{c_char, c_void};

    thread_local! {
        /// 假宿主这条 take 的事件表字节。
        static TABLE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        /// 假宿主收到的 NULL 查询次数 —— 旧实现的形状，必须恒为 0（I708）。
        static NULL_QUERIES: RefCell<usize> = const { RefCell::new(0) };
        /// 假宿主声称“需要这么大”，但不真的存这么多字节（用于测上限）。
        static CLAIMED_SIZE: RefCell<Option<usize>> = const { RefCell::new(None) };
        /// 假宿主是否无条件拒绝读取。
        static REJECT_ALL: RefCell<bool> = const { RefCell::new(false) };
    }

    fn reset(table: Vec<u8>) {
        TABLE.with(|cell| *cell.borrow_mut() = table);
        NULL_QUERIES.with(|cell| *cell.borrow_mut() = 0);
        CLAIMED_SIZE.with(|cell| *cell.borrow_mut() = None);
        REJECT_ALL.with(|cell| *cell.borrow_mut() = false);
    }

    fn null_queries() -> usize {
        NULL_QUERIES.with(|cell| *cell.borrow())
    }

    /// 假 `MIDI_GetAllEvts`：**按 REAPER 的真实语义**回答。
    ///
    /// 查询模式（`buf == NULL`）返回 false 并把需要的字节数写进 `*bufsz` ——
    /// 这正是旧实现误读成“读取失败”的那个回答。缓冲区不够时同样返回 false 并
    /// 写回需要的字节数；够了就拷贝并返回 true。
    unsafe extern "C" fn get_all(_take: *mut c_void, buf: *mut c_char, size: *mut i32) -> bool {
        if REJECT_ALL.with(|cell| *cell.borrow()) {
            return false;
        }
        let claimed = CLAIMED_SIZE.with(|cell| *cell.borrow());
        let needed = claimed.unwrap_or_else(|| TABLE.with(|cell| cell.borrow().len()));
        if buf.is_null() {
            NULL_QUERIES.with(|cell| *cell.borrow_mut() += 1);
            unsafe { *size = needed as i32 };
            return false;
        }
        let capacity = unsafe { *size }.max(0) as usize;
        if capacity < needed {
            unsafe { *size = needed as i32 };
            return false;
        }
        if claimed.is_none() {
            TABLE.with(|cell| {
                let table = cell.borrow();
                if !table.is_empty() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            table.as_ptr(),
                            buf.cast::<u8>(),
                            table.len(),
                        );
                    }
                }
            });
        }
        unsafe { *size = needed as i32 };
        true
    }

    unsafe extern "C" fn take_is_midi(_take: *mut c_void) -> bool {
        true
    }

    unsafe extern "C" fn count(
        _take: *mut c_void,
        notes: *mut i32,
        controllers: *mut i32,
        text: *mut i32,
    ) -> bool {
        unsafe {
            *notes = 0;
            *controllers = 0;
            *text = 0;
        }
        true
    }

    unsafe extern "C" fn proj_time_from_ppq(_take: *mut c_void, tick: f64) -> f64 {
        tick / 960.0
    }

    #[allow(clippy::too_many_arguments)]
    unsafe extern "C" fn get_note(
        _take: *mut c_void,
        _index: i32,
        _selected: *mut bool,
        _muted: *mut bool,
        _start: *mut f64,
        _end: *mut f64,
        _channel: *mut i32,
        _pitch: *mut i32,
        _velocity: *mut i32,
    ) -> bool {
        false
    }

    fn api() -> MidiApi {
        MidiApi {
            active_take: None,
            take_is_midi,
            count,
            get_note,
            get_all,
            set_all: None,
            hash: None,
            proj_time_from_ppq,
            ppq_from_proj_time: None,
            sort: None,
            create_item: None,
            track_fx_instrument: None,
        }
    }

    /// 一条 **36 字节**的事件表：note-on + note-off + 一条 CC1。
    ///
    /// 【为什么正好 36 字节】真机上 ReaScript 在同一条 take 上读到的正是 36 字节
    /// （计划 §0.2）。每条事件 = 4 字节 delta + 1 字节 flags + 4 字节长度 + 消息，
    /// 三条三字节消息 ⇒ 3 × 12。
    fn three_event_table() -> Vec<u8> {
        let events: [(i32, [u8; 3]); 3] = [
            (0, [0x90, 60, 100]),
            (480, [0x80, 60, 0]),
            (0, [0xB0, 1, 64]),
        ];
        let mut table = Vec::with_capacity(36);
        for (delta, message) in events {
            table.extend_from_slice(&delta.to_le_bytes());
            table.push(0);
            table.extend_from_slice(&3i32.to_le_bytes());
            table.extend_from_slice(&message);
        }
        table
    }

    /// **回归 E1：有音符的 take 必须从事件表读出来。**
    ///
    /// 【现场】REAPER 7.85 的插件上下文里 `MIDI_GetAllEvts(take, NULL, &size)`
    /// 恒返回 false，旧实现据此判“读不出来”，于是每一次读取都走 `MIDI_GetNote`
    /// 兜底 —— 控制器面永远空。这条用例同时断言“没有发生 NULL 查询”。
    #[test]
    fn a_take_with_events_is_read_through_a_real_buffer() {
        reset(three_event_table());
        let outcome = read_all_events(&api(), std::ptr::null_mut(), &|| true).unwrap();
        match outcome {
            EventTableRead::Table(bytes) => {
                assert_eq!(bytes.len(), 36, "整表原样读出");
                // 控制器事件也在里面 —— 这正是旧实现永远读不到的那部分。
                assert!(bytes.windows(3).any(|window| window == [0xB0, 1, 64]));
            }
            EventTableRead::Rejected(reason) => panic!("不该被拒绝：{reason}"),
        }
        assert_eq!(null_queries(), 0, "读路径不得使用 NULL 查询（I708）");
    }

    /// **回归 E2：空 take 是空表，不是失败。**
    ///
    /// 【现场】用户把一条 take 的音符全删掉之后，插件报
    /// 「宿主 MIDI 事件表读取失败」，画布永远停在删除前。
    #[test]
    fn an_empty_take_is_an_empty_table_not_a_failure() {
        reset(Vec::new());
        let outcome = read_all_events(&api(), std::ptr::null_mut(), &|| true).unwrap();
        match outcome {
            EventTableRead::Table(bytes) => assert!(bytes.is_empty(), "空是 0 字节"),
            EventTableRead::Rejected(reason) => panic!("空 take 不许被拒绝：{reason}"),
        }
    }

    /// 比第一次申请的缓冲区更大的表：按宿主写回的需要的字节数增长重试一次。
    #[test]
    fn a_table_bigger_than_the_first_buffer_grows_once() {
        let size = INITIAL_EVENT_TABLE_BYTES + 4096;
        reset(vec![0u8; size]);
        let outcome = read_all_events(&api(), std::ptr::null_mut(), &|| true).unwrap();
        match outcome {
            EventTableRead::Table(bytes) => assert_eq!(bytes.len(), size),
            EventTableRead::Rejected(reason) => panic!("增长重试失败：{reason}"),
        }
    }

    /// 超过硬上限的表：报错，而不是无限申请内存。
    #[test]
    fn a_table_over_the_hard_limit_is_an_error() {
        reset(Vec::new());
        CLAIMED_SIZE.with(|cell| *cell.borrow_mut() = Some(MAX_EVENT_TABLE_BYTES + 1));
        let error = read_all_events(&api(), std::ptr::null_mut(), &|| true).unwrap_err();
        assert!(error.contains("limit"), "{error}");
    }

    /// 宿主拒绝读取：这一支必须能走兜底，而不是把“拒绝”当成“空”。
    #[test]
    fn a_rejecting_host_is_reported_as_rejected() {
        reset(three_event_table());
        REJECT_ALL.with(|cell| *cell.borrow_mut() = true);
        match read_all_events(&api(), std::ptr::null_mut(), &|| true).unwrap() {
            EventTableRead::Rejected(_) => {}
            EventTableRead::Table(_) => panic!("拒绝不许被读成一张表"),
        }
    }

    /// 计数说有音符 ⇒ 只能读音符，控制器面只读（I710）。
    #[test]
    fn a_nonzero_count_degrades_to_notes_only() {
        let counts = MidiEventCounts {
            notes: 3,
            controllers: 0,
            text: 0,
        };
        assert_eq!(
            degrade_without_an_event_table(Some(counts)),
            DegradeWithoutTable::NotesOnly
        );
        // 只有控制器也是“有内容”：它们同样写不回去。
        assert_eq!(
            degrade_without_an_event_table(Some(MidiEventCounts {
                notes: 0,
                controllers: 4,
                text: 0,
            })),
            DegradeWithoutTable::NotesOnly
        );
    }

    /// 计数也读不出来、或明确说没有内容 ⇒ 空是答案（用户必须能清空一条 take）。
    #[test]
    fn a_missing_or_zero_count_is_an_empty_table() {
        assert_eq!(
            degrade_without_an_event_table(None),
            DegradeWithoutTable::Empty
        );
        assert_eq!(
            degrade_without_an_event_table(Some(MidiEventCounts {
                notes: 0,
                controllers: 0,
                text: 0,
            })),
            DegradeWithoutTable::Empty
        );
        assert!(ensure_the_empty_table_is_trustworthy(None).is_ok());
        assert!(ensure_the_empty_table_is_trustworthy(Some(MidiEventCounts {
            notes: 0,
            controllers: 0,
            text: 0,
        }))
        .is_ok());
    }

    /// **空表 + 非零计数 = 真故障。** 不许当空：下一次写回会删掉用户看不见的音符。
    #[test]
    fn an_empty_table_with_a_nonzero_count_is_a_failure() {
        let error = ensure_the_empty_table_is_trustworthy(Some(MidiEventCounts {
            notes: 3,
            controllers: 0,
            text: 0,
        }))
        .unwrap_err();
        assert!(
            error.starts_with("host_midi_events_empty_but_counted"),
            "前端按这个前缀选文案：{error}"
        );
    }
}
