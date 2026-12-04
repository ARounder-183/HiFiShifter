//! REAPER 原生 MIDI item/take 读写。
//!
//! ARA 2.0 没有 MIDI 对象；MIDI 只能走宿主原生 API。本模块把官方
//! reaper_plugin_functions.h 中稳定的 MIDI_* / CreateNewMIDIItemInProj
//! 一束函数收在一起，并用与现有 take 枚举完全相同的授权/线程纪律调用。
use super::{checked, NativeHost};
use crate::host::geometry::HostClipGeometry;
use hifishifter_kernel::midi_import::MidiNoteEvent;
use hifishifter_kernel::midi_take::{
    ExpressionRoundTrip, MidiExpressionEvent, MidiExpressionKind, MidiTakeData,
};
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
) -> Arc<MidiTakeSnapshot> {
    data.normalize();
    data.refresh_hash();
    Arc::new(MidiTakeSnapshot { host_token, data })
}

/// 这条 take 的控制器事件能否**无损**写回宿主。
///
/// 【纯函数，不碰宿主 API】判据只看内容：`encode_events` 不编码 sys_ex / meta，
/// 因此只要表里存在这两类事件，写回就是有损的。放在这里（而不是命令层）是为了
/// 能脱离宿主单测 —— 与 `build_midi_snapshot` 同一条理由。
pub(crate) fn expression_round_trip(data: &MidiTakeData) -> ExpressionRoundTrip {
    let lossy = data.expression.iter().any(|event| {
        matches!(
            event.kind,
            MidiExpressionKind::SysEx { .. } | MidiExpressionKind::Meta { .. }
        )
    });
    if lossy {
        ExpressionRoundTrip::NotesAndControllersOnly
    } else {
        ExpressionRoundTrip::Full
    }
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
        let set_all = api.set_all.ok_or("host MIDI write unavailable")?;
        let sort = api.sort.ok_or("host MIDI sort unavailable")?;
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
        let events = encode_events(data, start_sec, api, take, authorized)?;
        if !checked(authorized, || unsafe {
            set_all(take, events.as_ptr().cast(), events.len() as i32)
        })? {
            return Err("REAPER rejected MIDI event write".into());
        }
        checked(authorized, || unsafe { sort(take) })?;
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
    #[allow(dead_code)]
    pub(super) fn write_midi_take(
        &self,
        take: *mut c_void,
        geometry: &HostClipGeometry,
        data: &MidiTakeData,
        authorized: &impl Fn() -> bool,
    ) -> Result<(), String> {
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.write_midi_take(take, geometry, data, authorized))?;
        }
        let api = self.midi.as_ref().ok_or("host MIDI API unavailable")?;
        let set_all = api.set_all.ok_or("host MIDI write unavailable")?;
        let sort = api.sort.ok_or("host MIDI sort unavailable")?;
        let events = encode_events_for_take(data, geometry, api, take, authorized)?;
        if !checked(authorized, || unsafe {
            set_all(take, events.as_ptr().cast(), events.len() as i32)
        })? {
            return Err("REAPER rejected MIDI event write".into());
        }
        checked(authorized, || unsafe { sort(take) })?;
        Ok(())
    }
}

fn encode_events(
    data: &MidiTakeData,
    item_start_sec: f64,
    api: &MidiApi,
    take: *mut c_void,
    authorized: &impl Fn() -> bool,
) -> Result<Vec<u8>, String> {
    let ppq = api
        .ppq_from_proj_time
        .ok_or("host MIDI time conversion unavailable")?;
    let mut events: Vec<(f64, Vec<u8>)> = Vec::new();
    for note in &data.notes {
        if note.muted || note.velocity == 0 || note.end_sec <= note.start_sec {
            continue;
        }
        let channel = note.channel.min(15);
        let key = note.note.round().clamp(0.0, 127.0) as u8;
        let on = vec![0x90 | channel, key, note.velocity.min(127)];
        let off = vec![0x80 | channel, key, note.release_velocity.min(127)];
        events.push((note.start_sec, on));
        events.push((note.end_sec, off));
    }
    for event in &data.expression {
        let message = match &event.kind {
            MidiExpressionKind::ControlChange {
                channel,
                controller,
                value,
            } => Some(vec![
                0xB0 | channel.min(&15),
                *controller & 0x7F,
                *value & 0x7F,
            ]),
            MidiExpressionKind::PitchBend { channel, value } => {
                let raw = (*value as i32 + 8192).clamp(0, 16383) as u16;
                Some(vec![
                    0xE0 | channel.min(&15),
                    (raw & 0x7F) as u8,
                    ((raw >> 7) & 0x7F) as u8,
                ])
            }
            MidiExpressionKind::ProgramChange { channel, program } => {
                Some(vec![0xC0 | channel.min(&15), *program & 0x7F])
            }
            MidiExpressionKind::ChannelAftertouch { channel, value } => {
                Some(vec![0xD0 | channel.min(&15), *value & 0x7F])
            }
            MidiExpressionKind::PolyAftertouch {
                channel,
                key,
                value,
            } => Some(vec![0xA0 | channel.min(&15), *key & 0x7F, *value & 0x7F]),
            _ => None,
        };
        if let Some(message) = message {
            events.push((event.time_sec, message));
        }
    }
    if events.is_empty() {
        return Ok(Vec::new());
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::new();
    let mut previous_ticks = 0i64;
    for (time_sec, message) in events {
        let project = item_start_sec + time_sec;
        let absolute = checked(authorized, || unsafe { ppq(take, project) }).unwrap_or(0.0);
        let ticks = (absolute * 960.0).round().max(0.0) as i64;
        let delta = (ticks - previous_ticks).max(0) as i32;
        previous_ticks = ticks;
        out.extend_from_slice(&delta.to_le_bytes());
        out.push(0);
        out.extend_from_slice(&(message.len() as i32).to_le_bytes());
        out.extend_from_slice(&message);
    }
    // 补一条 all-notes-off，避免宿主把最后一个音符挂死。
    out.extend_from_slice(&0i32.to_le_bytes());
    out.push(0);
    out.extend_from_slice(&3i32.to_le_bytes());
    out.extend_from_slice(&[0xB0, 123, 0]);
    Ok(out)
}

fn encode_events_for_take(
    data: &MidiTakeData,
    geometry: &HostClipGeometry,
    api: &MidiApi,
    take: *mut c_void,
    authorized: &impl Fn() -> bool,
) -> Result<Vec<u8>, String> {
    // 已有 take 的 tick 是 take 源域；source_sec 先回到工程时间。
    //
    // 【为什么用 source_start 而不是“最早音符”】源域 0 对应工程
    // start_sec - source_start/rate；用最早音符当锚点会把整段内容按
    // “第一个音符之前有多少静音”平移，换一个 MIDI 文件就会整体偏移。
    // 倒放 take 的源域在宿主里反向消费，本函数只处理正放写回（倒放由
    // 宿主自身的方向语义负责；编辑器在倒放 take 上只读提示）。
    let rate = geometry.play_rate_signed.abs().max(1e-6);
    let project_start = geometry.start_sec - geometry.source_start_sec / rate;
    encode_events(data, project_start, api, take, authorized)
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
        let mut notes_budget = 0i32;
        let mut cc_budget = 0i32;
        let mut text_budget = 0i32;
        if !checked(authorized, || unsafe {
            (api.count)(take, &mut notes_budget, &mut cc_budget, &mut text_budget)
        })
        .unwrap_or(false)
        {
            // 【不再返回 None】"宿主说它是 MIDI、但数不出事件"是**读取失败**，
            // 不是"不是 MIDI"。压成 None 会让上游拿上一轮内容补位（见函数头注）。
            return Err("host MIDI event count unavailable".into());
        }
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
            let start_sec = source_sec(geometry, project_start);
            let end_sec = source_sec(geometry, project_end);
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
        let mut expression = Vec::new();
        if let Some(buf) = read_all_events(api, take, authorized) {
            expression = parse_expression(&buf, geometry, api, take, authorized);
        }
        // 【空 MIDI take 也是 MIDI take】此前这里把"没有音符"当成"不是 MIDI"，
        // 于是用户刚建的空 MIDI item 拿不到快照 ⇒ clip 上没有 MIDI 内容 ⇒ 界面按
        // **音频占位**渲染，永远挂着"正在等待宿主完成音频分配"。宿主已经明确回答
        // `TakeIsMidi` 了，空内容只是一条还没有音符的 MIDI take。
        //
        // 【为什么这里不再有 `notes:N:M` 兜底令牌】那串东西既不是内容哈希（两个不同
        // 的空 take 会得到同一个令牌），也不是宿主令牌（宿主根本不知道它）。它唯一的
        // 作用是让"没有令牌"看起来像"有令牌"，从而把上面那类缺陷藏起来。
        let host_token = read_hash(api, take, authorized);
        if !diagnostics.is_empty() {
            log::debug!("[midi] host take diagnostics: {:?}", diagnostics);
        }
        let data = MidiTakeData {
            pitch_source: hifishifter_kernel::midi_take::PitchSourceState::default(),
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
                .unwrap_or_else(|| {
                    geometry.duration_sec * geometry.play_rate_signed.abs().max(1e-6)
                })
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
        };
        Ok(Some(build_midi_snapshot(data, host_token)))
    }

    /// 是否有 MIDI 读取能力。
    pub(super) fn can_read_midi(&self) -> bool {
        self.midi.as_ref().is_some_and(MidiApi::has_read)
    }

    pub(super) fn can_create_midi(&self) -> bool {
        self.midi.as_ref().is_some_and(MidiApi::has_create)
    }

    pub(super) fn can_write_midi(&self) -> bool {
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

fn source_sec(geometry: &HostClipGeometry, project_sec: f64) -> f64 {
    let local = project_sec - geometry.start_sec;
    let rate = if geometry.play_rate_signed.is_finite() {
        geometry.play_rate_signed
    } else {
        1.0
    };
    local * rate + geometry.source_start_sec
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

fn read_all_events(
    api: &MidiApi,
    take: *mut c_void,
    authorized: &impl Fn() -> bool,
) -> Option<Vec<u8>> {
    let get = api.get_all;
    let mut size = 0i32;
    let _ = checked(authorized, || unsafe {
        get(take, std::ptr::null_mut(), &mut size)
    });
    if !(0..=16 * 1024 * 1024).contains(&size) {
        return None;
    }
    let mut buf = vec![0u8; size.max(1) as usize];
    let ok = checked(authorized, || unsafe {
        get(take, buf.as_mut_ptr().cast(), &mut size)
    })
    .unwrap_or(false);
    if !ok {
        return None;
    }
    buf.truncate(size.max(0) as usize);
    Some(buf)
}

fn parse_expression(
    buf: &[u8],
    geometry: &HostClipGeometry,
    api: &MidiApi,
    take: *mut c_void,
    authorized: &impl Fn() -> bool,
) -> Vec<MidiExpressionEvent> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    let mut abs_tick = 0i64;
    while offset + 9 <= buf.len() {
        let delta = i32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap_or([0; 4]));
        let _flags = buf[offset + 4];
        let len = i32::from_le_bytes(buf[offset + 5..offset + 9].try_into().unwrap_or([0; 4]));
        if len < 0 || offset + 9 + len as usize > buf.len() {
            break;
        }
        abs_tick += i64::from(delta.max(0));
        let msg = &buf[offset + 9..offset + 9 + len as usize];
        offset += 9 + len as usize;
        if msg.is_empty() {
            continue;
        }
        let status = msg[0] & 0xF0;
        let channel = msg[0] & 0x0F;
        if matches!(status, 0x80 | 0x90 | 0xA0 | 0xB0 | 0xE0) && msg.len() >= 3 {
            let data1 = msg[1] & 0x7F;
            let data2 = msg[2] & 0x7F;
            // 用 PPQ 的秒换算；GetAllEvts 的 offset 是 tick，但 REAPER 的
            // MIDI_GetProjTimeFromPPQPos 需要绝对 PPQ。这里按 960 PPQ 的
            // 常见缺省无法保证正确，因此只在有 PPQ 转换时使用事件；
            // 读不到时返回空，不伪造时间。
            let ppq = abs_tick as f64 / 960.0;
            let project = checked(authorized, || unsafe {
                (api.proj_time_from_ppq)(take, ppq)
            })
            .unwrap_or(f64::NAN);
            if !project.is_finite() {
                continue;
            }
            let time_sec = source_sec(geometry, project);
            let kind = match status {
                0xB0 => Some(MidiExpressionKind::ControlChange {
                    channel,
                    controller: data1,
                    value: data2,
                }),
                0xE0 => Some(MidiExpressionKind::PitchBend {
                    channel,
                    value: (((data2 as i16) << 7) | data1 as i16) - 8192,
                }),
                0xA0 => Some(MidiExpressionKind::PolyAftertouch {
                    channel,
                    key: data1,
                    value: data2,
                }),
                0xD0 => Some(MidiExpressionKind::ChannelAftertouch {
                    channel,
                    value: data1,
                }),
                0xC0 => Some(MidiExpressionKind::ProgramChange {
                    channel,
                    program: data1,
                }),
                _ => None,
            };
            if let Some(kind) = kind {
                out.push(MidiExpressionEvent { time_sec, kind });
            }
        }
    }
    out
}

#[cfg(test)]
mod snapshot_tests {
    use super::{build_midi_snapshot, expression_round_trip};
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
        let snapshot = build_midi_snapshot(data, Some("0f0f0f0f0f0f0f0f".into()));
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
        );
        assert!(empty.data.notes.is_empty());
        assert!(
            !empty.data.content_hash.is_empty(),
            "空内容也有规范哈希（否则上游会把'没有哈希'读成'没有内容'）"
        );
        let filled = build_midi_snapshot(
            MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0)], 4.0, "x".into()),
            None,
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
        );
        assert_eq!(snapshot.host_token, None);
        assert_eq!(snapshot.data.notes.len(), 1);
        assert!(!snapshot.data.content_hash.is_empty());
    }

    /// 只有 CC / PB 的 take：写回无损，控制器行可写。
    #[test]
    fn controllers_without_sysex_or_meta_round_trip_fully() {
        let mut data = MidiTakeData::new_midi_take(Vec::new(), 4.0, "x".into());
        data.expression.push(MidiExpressionEvent {
            time_sec: 0.5,
            kind: MidiExpressionKind::ControlChange {
                channel: 0,
                controller: 1,
                value: 64,
            },
        });
        data.expression.push(MidiExpressionEvent {
            time_sec: 1.0,
            kind: MidiExpressionKind::PitchBend {
                channel: 0,
                value: 1024,
            },
        });
        assert_eq!(expression_round_trip(&data), ExpressionRoundTrip::Full);
    }

    /// 含 sys_ex / meta 的 take：写回会丢事件，控制器行必须只读。
    #[test]
    fn sysex_or_meta_makes_the_round_trip_partial() {
        let mut with_sysex = MidiTakeData::new_midi_take(Vec::new(), 4.0, "x".into());
        with_sysex.expression.push(MidiExpressionEvent {
            time_sec: 0.25,
            kind: MidiExpressionKind::SysEx {
                data: vec![0x7e, 0x7f],
            },
        });
        assert_eq!(
            expression_round_trip(&with_sysex),
            ExpressionRoundTrip::NotesAndControllersOnly
        );

        let mut with_meta = MidiTakeData::new_midi_take(Vec::new(), 4.0, "x".into());
        with_meta.expression.push(MidiExpressionEvent {
            time_sec: 0.5,
            kind: MidiExpressionKind::Meta {
                kind: 0x03,
                data: b"title".to_vec(),
            },
        });
        assert_eq!(
            expression_round_trip(&with_meta),
            ExpressionRoundTrip::NotesAndControllersOnly
        );
    }
}
