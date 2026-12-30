//! 宿主GUI清单与ARA播放分配分离；枚举FX真实parent轨道（若它是folder，连同其全部
//! 后代轨道），静音item/空轨不消失。
use super::*;
use std::ffi::CStr;
use std::sync::Arc;

/// 单个 item 的 take 数量上限。REAPER 实际远低于此；设上限只为把畸形/竞态下的
/// `GetMediaItemNumTakes` 返回值挡在枚举循环之外。`pub(super)`：逐 take 写回
/// （`write.rs` 按 GUID 认领 take 指针）用同一道预算。
pub(super) const MAX_TAKES: i32 = 1024;

#[derive(Clone)]
pub(crate) struct UiTake {
    pub geometry: super::super::geometry::HostClipGeometry,
    pub name: String,
    /// 宿主 `GetActiveTake` 指向的那一个；每个 item 恰好一个。
    pub active: bool,
    /// 宿主报告的方向。读不出来时为 `false`（**按正放**）。
    ///
    /// 【为什么不再分三态】方向是纯渲染输入，不是需要用户决策的状态：读不到时按正放
    /// 渲染，与 `loop_enabled`（`geometry.rs` 的同名注释）是同一条纪律。此前把"读不到"
    /// 投影成一个面向用户的提示，等于让用户为一个**不可操作**的内部读数负责。
    pub reversed: bool,
    /// MIDI take 的只读快照；None = 音频 take / 宿主未提供 MIDI API / 这次读失败。
    ///
    /// 【为什么不再另存一份 `midi_hash`】快照里已经有**两个**哈希（规范哈希与宿主令牌），
    /// 再在 UiTake 上抄一份就是第三份真值 —— 而它们此前正是被混用的那两个。
    /// 比较时直接从快照派生（见 `UiTake::midi_content` / `UiTake::midi_token`）。
    pub midi: Option<Arc<MidiTakeSnapshot>>,
    /// 宿主是否把这条 take 报告成 MIDI take。
    ///
    /// 【为什么与 `midi` 分开】空 MIDI take 的快照是 `Some`（0 个音符也是 MIDI），
    /// 但"宿主 MIDI API 不可用"时两者都是 `None`。这个布尔让下游能区分
    /// "这是 MIDI，只是没有内容"与"这是音频"。
    pub midi_is_midi: bool,
    /// 宿主读取降级的原因；`Some` = 这条 take 的某些字段读不出来。
    ///
    /// 【为什么不是 Err】一条 take 的字段问题不允许让同轨其他 item 一起消失
    /// （见 `read_take` 的说明）。降级项仍然进清单，前端据它显示"宿主读取失败"。
    pub degraded: Option<String>,
}

#[derive(Clone)]
pub(crate) struct UiItem {
    /// **本实例写入的那条 take** 的几何。轨道 FX 下它就是 active take（与改动前一致）；
    /// take FX 下它是 `parent(2)` 那一条 —— 否则"非 active take 上的实例"会把几何、
    /// 名称与写回目标一起指到别人的 take 上。
    pub geometry: super::super::geometry::HostClipGeometry,
    pub name: String,
    pub target: HostClipTarget,
    /// 全部 take（含 active）。宿主没有枚举接口时恰好一个元素。
    pub takes: Vec<UiTake>,
    /// 本实例**绑定**的那条 take 的 GUID；`None` = 与 active take 相同（改动前的语义）。
    ///
    /// 【为什么它与 `takes` 里那个 `active` 标记分开】`active` 是**宿主**的选择
    /// （用户按 T 切换的那一条），绑定的 take 是**实例**的归属（take FX 挂在谁身上）。
    /// 轨道 FX 下两者恰好同一条，take FX 下则经常不是 —— 把两者合成一位，就回到了
    /// "非 active take 的实例写到别人的 take 上"。
    pub bound_take: Option<String>,
}
#[derive(Clone)]
pub(crate) struct UiTrack {
    pub guid: String,
    pub id: String,
    pub name: String,
    pub order: i32,
    pub items: Vec<UiItem>,
    /// 所属 folder 轨的 GUID（`None` = 根级）。
    ///
    /// 这是**宿主**给出的父子关系（`I_FOLDERDEPTH` 重建），不是插件的私有分组。
    /// 时间线据此设置 `Track.parent_id`，于是参数根、合成开关与分析算法的既有继承
    /// 逻辑零改动即可工作 —— 注意它只决定**参数根**，与 REAPER 的音频路由无关。
    pub parent_guid: Option<String>,
    /// 本轨是否有 VSTi（TrackFX_GetInstrument >= 0）。用于 MIDI 试听默认值：
    /// 有乐器时默认关闭 HFS 正弦试听，避免与宿主乐器叠音。
    pub has_instrument: bool,
    // 宿主 change 代次字段保留，随 UiTrack 一起快照（当前无读取方）。
    #[allow(dead_code)]
    pub change: i32,
    pub target: HostTrackTarget,
    /// 这一轮枚举里被**跳过**的 item 数（`0` = 完整）。
    ///
    /// 【为什么它必须存在】一条 take 读不出来时我们只降级**那一条 item**（I4：不 panic、
    /// 不整轮失败）。但"少了一条 item 的清单"与"用户真的删了一条 item"在内容比较上
    /// **同形**：两者都表现为 `items.len()` 少一。把它发布出去，就等于把一次授权抖动
    /// 说成一次真实删除 —— 装配随之少一条 clip，53 个实例一起重渲，界面上那条片段闪一下。
    /// 有了这个计数，调用方才能区分"这一轮不完整"与"这一轮真的变了"。
    pub omitted_items: usize,
}

impl UiTrack {
    /// 与另一份枚举结果的**内容**逐字比较（不含指针类 target 与死字段）。
    fn content_matches(&self, other: &Self) -> bool {
        self.guid == other.guid
            && self.id == other.id
            && self.name == other.name
            && self.order == other.order
            && self.parent_guid == other.parent_guid
            && self.has_instrument == other.has_instrument
            && self.items.len() == other.items.len()
            && self
                .items
                .iter()
                .zip(other.items.iter())
                .all(|(a, b)| a.content_matches(b))
    }
}

impl UiItem {
    /// 本 item 的 active（或第一条）take 是否是 MIDI。
    ///
    /// MIDI item 可能有源文件名（导入的 .mid），所以不能按 `source_path` 判；
    /// 宿主明确报告的 MIDI 标记与快照才是唯一判据。
    pub(crate) fn is_midi(&self) -> bool {
        self.takes
            .iter()
            .find(|take| take.active)
            .or_else(|| self.takes.first())
            .is_some_and(|take| take.midi_is_midi || take.midi.is_some())
    }

    fn content_matches(&self, other: &Self) -> bool {
        self.geometry == other.geometry
            && self.name == other.name
            && self.bound_take == other.bound_take
            && self.takes.len() == other.takes.len()
            && self
                .takes
                .iter()
                .zip(other.takes.iter())
                .all(|(a, b)| a.content_matches(b))
    }
}

impl UiTake {
    /// 规范内容哈希（blake3）—— "内容变了吗"的**主**判据。
    fn midi_content(&self) -> Option<&str> {
        self.midi
            .as_ref()
            .map(|snapshot| snapshot.data.content_hash.as_str())
    }

    /// 宿主变更令牌 —— **辅**判据。
    ///
    /// 【为什么两个都要比】规范哈希只覆盖我们建模的那部分内容（音符 / 表情 / 长度 /
    /// 速度映射…）。宿主里改一条 text/sysex 事件，规范哈希不变而宿主令牌会变 ——
    /// 那一类变更同样要放行发布，否则插件会一直拿着旧清单。
    fn midi_token(&self) -> Option<&str> {
        self.midi
            .as_ref()
            .and_then(|snapshot| snapshot.host_token.as_deref())
    }

    fn content_matches(&self, other: &Self) -> bool {
        self.geometry == other.geometry
            && self.name == other.name
            && self.active == other.active
            && self.reversed == other.reversed
            /*
             * 【为什么必须比 MIDI 内容】此前清单只比几何 / 名字 / active / reversed：
             * 用户在 REAPER 的 MIDI 编辑器里改了一个音符，`MIDI_GetHash` 变了，但
             * `inventory_content_matches` 仍然判"逐字相同" —— 于是不发布新清单、
             * 不推进 revision，前端也就永远不会重读 MIDI。用户看到的是"插件不反映
             * REAPER 的修改"。
             *
             * `midi.is_some()` 与 `degraded` 同理：快照从"没有"变成"有"（或反过来）
             * 也是内容变化。
             */
            && self.midi_content() == other.midi_content()
            && self.midi_token() == other.midi_token()
            && self.midi.is_some() == other.midi.is_some()
            && self.midi_is_midi == other.midi_is_midi
            && self.degraded == other.degraded
    }
}

/// 一次清单作用域枚举的结果：轨道表 + **这一轮是否完整**。
///
/// 【为什么把"完整"单独建模】清单是装配的输入之一。一份"少了 N 条"的清单会让装配
/// 少 N 条 clip、让 `clip_ids` 变一次、让文档代次前进一格 —— 于是 53 个实例各自重渲
/// 一轮，而用户什么都没做（现场 2026-12-12 18:29–18:30 三次）。I11：`ui_tracks` 的
/// 每一次替换都必须来自一次**完整**枚举；不完整时保留上一份。
pub(crate) struct UiScope {
    pub tracks: Vec<UiTrack>,
    /// `false` = 作用域内至少有一条轨道 / 一个 item 这一轮没读到。
    pub complete: bool,
    /// 第一条不完整的原因（诊断用）。
    pub reason: Option<String>,
}

impl UiScope {
    fn incomplete(reason: String) -> Self {
        Self {
            tracks: Vec::new(),
            complete: false,
            reason: Some(reason),
        }
    }

    /// 由一组轨道汇总出完整性：任何一条轨道有被跳过的 item 都算不完整。
    fn from_tracks(tracks: Vec<UiTrack>, reason: Option<String>) -> Self {
        let omitted: usize = tracks.iter().map(|track| track.omitted_items).sum();
        if omitted == 0 {
            return Self {
                tracks,
                complete: true,
                reason: None,
            };
        }
        Self {
            tracks,
            complete: false,
            reason: reason.or_else(|| Some(format!("{omitted} item(s) were not readable"))),
        }
    }
}

/// 两轮清单枚举的**内容**是否逐字相同。
///
/// 【为什么需要它】"宿主工程状态计数器推进了"（`GetProjectStateChangeCount`）只是
/// 一条**提示**：REAPER 里 item 的选中、视图缩放、光标移动都会推进它，而清单枚举
/// 出的内容可能一字未变。把提示当真相 ⇒ 点选任何 item（包括与本插件无关的）都会
/// 推进 `render_epoch` 并 rearm 渲染 —— 空闲工程也会被这条假变更通道搅出一轮又一轮
/// 全量 mixdown（2026-11-22 现场实测：81 次 mixdown / 7 分钟，全部 `cache_reused=0`）。
/// 枚举结果才是真相：与已发布清单逐字相同 ⇒ 这一轮只记令牌，渲染管线一概不动。
///
/// 【为什么手写字段清单而不是 derive】`target`（item/take/track 的宿主裸地址）与
/// `change`（无读取方的死字段）不参与比较 —— 前者是宿主内部实现细节，比较它会把
/// "内容没变"误判成"变了"。渲染与装配消费的一切都在其余字段里：几何全量
/// （`HostClipGeometry` 的 `PartialEq`）、take 结构、名称、轨道身份与顺序。新增
/// 渲染相关字段时**必须**同步加进来，否则真实变更会被这道闸门吞掉。
pub(crate) fn inventory_content_matches(
    published: &std::collections::BTreeMap<String, UiTrack>,
    enumerated: &std::collections::BTreeMap<String, UiTrack>,
) -> bool {
    published.len() == enumerated.len()
        && published.iter().zip(enumerated.iter()).all(
            |((published_guid, published_track), (enumerated_guid, enumerated_track))| {
                published_guid == enumerated_guid
                    && published_track.content_matches(enumerated_track)
            },
        )
}

impl NativeHost {
    /// 所有查询都在所属UI线程并逐调用授权；没有region也不代表轨道或item已被删除。
    pub(crate) fn ui_track(
        self: &Arc<Self>,
        authorized: &impl Fn() -> bool,
    ) -> Result<UiTrack, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.ui_track(authorized))?;
        }
        if std::thread::current().id() != self.thread {
            return Err("UI inventory queried outside host thread".into());
        }
        let project = self.project(authorized)?;
        let pointer = self._interface.0 as *mut c_void;
        let table = unsafe { &**pointer.cast::<*const HostVtbl>() };
        let track = checked(authorized, || unsafe { (table.parent)(pointer, 1) })?;
        self.ui_track_at(project, track, None, None, authorized)
    }

    /// 本实例**绑定**在这个 item 上的那条 take（指针）；轨道 FX 或别的 item 都是 `None`。
    ///
    /// 【判据为什么只能是指针相等】take 的 GUID 要再问一次宿主才能拿到，而这里已经有
    /// `parent(2)` 那个指针（`HostPlacement::TakeFx` 记的就是它）。同一份 chunk 里
    /// 指针的归属由 `ValidatePtr2` 在探测时核实过。
    fn bound_take_for(&self, item: *mut c_void) -> Option<usize> {
        match self.placement() {
            HostPlacement::TakeFx {
                item: bound_item,
                take,
                ..
            } if bound_item == item as usize => Some(take),
            _ => None,
        }
    }

    /// 本实例的清单作用域。
    ///
    /// * 轨道 FX：本轨 + folder 全部后代 + 自己建出来的轨道（与改动前完全一致）；
    /// * take FX：**只有**自己绑定的那条 take 所属的 item —— 实例只渲染这一条 take，
    ///   把整轨（或整组 folder）列出来会让界面出现大量"看得见、改不了、也不会出声"的
    ///   片段；同一轨上两个 take 实例时，两份清单还会完全相同、互相争同一批 clip。
    ///
    /// 位置读不出来（`Unbound`）时退回轨道语义：那是改动前的行为，宁可多列也不丢。
    pub(crate) fn ui_scope(
        self: &Arc<Self>,
        authorized: &impl Fn() -> bool,
        adopted: &[String],
    ) -> Result<UiScope, String> {
        let placement = self.placement();
        if let HostPlacement::TakeFx { item, track, .. } = placement {
            if !self.on_host_thread() {
                return self.on_host(|| self.ui_scope(authorized, adopted))?;
            }
            let project = self.project(authorized)?;
            let track =
                self.ui_track_at(project, track as *mut c_void, None, Some(item), authorized)?;
            return Ok(UiScope::from_tracks(vec![track], None));
        }
        self.ui_folder_tracks(authorized, adopted)
    }

    /// FX 所在轨道 +（若它是 folder）其全部后代轨道。
    ///
    /// 【为什么要展开】ARA 的 region sequence 之间没有父子边，folder 语义只能从宿主
    /// 清单层取。FX 挂在 folder 轨上时，folder 轨自身通常没有 item —— 只枚举它会让
    /// 整组"看不见"，用户以为插件坏了。
    ///
    /// folder 结构读不出来时（旧宿主、畸形嵌套、未经核对的深度值）**退回单轨**，
    /// 与本次改动之前完全一致：可选增强不得拖垮整份清单。
    /// `adopted` 是**本实例自己建出来的**轨道 GUID（见 `DocumentSession::adopt_track`）。
    ///
    /// 【为什么需要它】"本轨 + 后代"覆盖不到 ∕create_host_track∕ 建出的**兄弟轨**
    /// —— 那条轨道在宿主里真实存在，但按上面的范围永远枚举不到。把"自己建的"显式
    /// 列进来，范围才是完整的：本轨 + 后代 + 自己建的。
    pub(crate) fn ui_folder_tracks(
        self: &Arc<Self>,
        authorized: &impl Fn() -> bool,
        adopted: &[String],
    ) -> Result<UiScope, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| self.ui_folder_tracks(authorized, adopted))?;
        }
        let own = self.ui_track(authorized)?;
        let project = self.project(authorized)?;
        let own_guid = own.guid.clone();
        let tree = match self.folder_tree(authorized) {
            Ok(tree) => tree,
            Err(error) => {
                // 退回单轨：与本次改动之前的行为完全一致，不让可选增强拖垮整份清单。
                crate::log_line(&format!(
                    "[reaper-folder] track group unavailable ({error}); showing the FX track only"
                ));
                // 【退回单轨 = 这一轮不完整】"看不到 folder 结构"与"folder 里只有这一条轨"
                // 是两件事：把前者发布出去会让后代轨道上的 item 集体消失一次（装配随之
                // 少一批 clip），而用户什么都没做。整轮作废、下一轮再试。
                return Ok(UiScope::incomplete(format!(
                    "folder structure unavailable ({error})"
                )));
            }
        };
        let mut tracks = vec![own];
        // 【第一处不完整的原因】只要有一条轨道 / 一个 item 这一轮没读到，整轮就不能
        // 用来替换已发布的清单（I11）。原因只留第一条：诊断要的是"从哪开始坏的"。
        let mut incomplete: Option<String> = None;
        for node in tree.descendant_nodes(&own_guid) {
            // 父级取自重建出的树，而不是一律挂到 FX 轨上 —— 否则嵌套 folder 会被压平。
            let parent_guid = tree.parent_of(&node.guid).flatten();
            match self.ui_track_at(
                project,
                node.track as *mut c_void,
                parent_guid,
                None,
                authorized,
            ) {
                Ok(track) => tracks.push(track),
                // 单条后代读不到不该让整组消失；如实记账并继续。
                Err(error) => {
                    crate::log_line(&format!(
                        "[reaper-folder] descendant {} unavailable: {error}",
                        node.guid
                    ));
                    incomplete = Some(format!("descendant {} unavailable: {error}", node.guid));
                }
            }
        }
        // 自己建出来的轨道：不在 folder 后代里，必须单独补上。
        //
        // 【为什么查不到就跳过】用户可能已经把它删了。跳过是一行沉默的事实，
        // 而"因为一条陈旧 GUID 让整份清单失败"才是不可接受的。
        for guid in adopted {
            if tracks.iter().any(|track| &track.guid == guid) {
                continue;
            }
            let Some(node) = tree.node(guid) else {
                continue;
            };
            let parent_guid = tree.parent_of(guid).flatten();
            match self.ui_track_at(
                project,
                node.track as *mut c_void,
                parent_guid,
                None,
                authorized,
            ) {
                Ok(track) => tracks.push(track),
                Err(error) => {
                    crate::log_line(&format!(
                        "[reaper-folder] adopted track {guid} unavailable: {error}"
                    ));
                    incomplete = incomplete
                        .or_else(|| Some(format!("adopted track {guid} unavailable: {error}")));
                }
            }
        }
        Ok(UiScope::from_tracks(tracks, incomplete))
    }

    /// 本实例能看到的最下方宿主轨道的 `IP_TRACKNUMBER`；用作"新轨道插在它之后"的锚点。
    ///
    /// 【为什么取最大值而不是列表末元素】`ui_folder_tracks` 的顺序由 folder 树重建
    /// 决定，与工程里的实际上下顺序不必然一致。用户说的"最下方"是**工程顺序**上的
    /// 最下方，所以按 `IP_TRACKNUMBER` 取最大 —— 它就是这个顺序。
    ///
    /// 读不出来时返回 `None`，调用方退回工程末尾：锚点只是让插入位置更贴合直觉，
    /// 读不到不该让"添加轨道"失败。
    pub(crate) fn folder_anchor_order(
        self: &Arc<Self>,
        authorized: &impl Fn() -> bool,
        adopted: &[String],
    ) -> Option<i32> {
        if !self.on_host_thread() {
            return self
                .on_host(|| self.folder_anchor_order(authorized, adopted))
                .unwrap_or(None);
        }
        self.ui_folder_tracks(authorized, adopted)
            .ok()?
            .tracks
            .iter()
            .map(|track| track.order)
            .max()
    }

    /// 枚举一条轨道及其 item；project / track 由调用方取得（本函数不做线程与归属推断）。
    pub(crate) fn ui_track_at(
        self: &Arc<Self>,
        project: *mut c_void,
        track: *mut c_void,
        parent_guid: Option<String>,
        only_item: Option<usize>,
        authorized: &impl Fn() -> bool,
    ) -> Result<UiTrack, String> {
        // 宿主调用必须在宿主线程上执行；不在就投递过去并原地等它完成（见 `host::marshal`）。
        if std::thread::current().id() != self.thread {
            return self.on_host(|| {
                self.ui_track_at(project, track, parent_guid, only_item, authorized)
            })?;
        }
        let pointer = self._interface.0 as *mut c_void;
        let table = unsafe { &**pointer.cast::<*const HostVtbl>() };
        macro_rules! api {
            ($name:expr,$ty:ty) => {{
                let p = checked(authorized, || unsafe {
                    (table.api)(pointer, $name.as_ptr())
                })?;
                if p.is_null() {
                    return Err("REAPER UI inventory API unavailable".into());
                }
                unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
            }};
        }
        let item_count = api!(
            c"CountTrackMediaItems",
            unsafe extern "C" fn(*mut c_void) -> i32
        );
        let get_item = api!(
            c"GetTrackMediaItem",
            unsafe extern "C" fn(*mut c_void, i32) -> *mut c_void
        );
        let active_take = api!(
            c"GetActiveTake",
            unsafe extern "C" fn(*mut c_void) -> *mut c_void
        );
        let take_name = api!(
            c"GetTakeName",
            unsafe extern "C" fn(*mut c_void) -> *const c_char
        );
        let track_value = api!(c"GetMediaTrackInfo_Value", Value);
        let track_string = api!(c"GetSetMediaTrackInfo_String", Guid);
        let geometry = self.geometry.as_ref().ok_or("host geometry unavailable")?;
        let valid = |p: *mut c_void, kind: &CStr| -> Result<(), String> {
            if p.is_null()
                || !checked(authorized, || unsafe {
                    (geometry.validate)(project, p, kind.as_ptr())
                })?
            {
                return Err("invalid UI inventory object".into());
            }
            Ok(())
        };
        valid(project, c"ReaProject*")?;
        valid(track, c"MediaTrack*")?;
        let change = checked(authorized, || unsafe { (geometry.change)(project) })?;
        let read = |field: &CStr| -> Result<String, String> {
            let mut bytes = vec![0_u8; 8192];
            valid(track, c"MediaTrack*")?;
            if !checked(authorized, || unsafe {
                track_string(track, field.as_ptr(), bytes.as_mut_ptr().cast(), false)
            })? {
                return Err("track identity/name unavailable".into());
            }
            let end = bytes
                .iter()
                .position(|b| *b == 0)
                .ok_or("host track text budget exceeded")?;
            String::from_utf8(bytes[..end].to_vec()).map_err(|_| "invalid host track UTF-8".into())
        };
        let guid = read(c"GUID")?;
        if guid.len() != 38 {
            return Err("invalid host track GUID".into());
        }
        let name = read(c"P_NAME")?;
        let number = checked(authorized, || unsafe {
            track_value(track, c"IP_TRACKNUMBER".as_ptr())
        })?;
        if !number.is_finite() || number.fract() != 0. || !(0.0..=10000.0).contains(&number) {
            return Err("invalid host track number".into());
        }
        let order = number as i32;
        let count = checked(authorized, || unsafe { item_count(track) })?;
        if !(0..=10000).contains(&count) {
            return Err("UI item inventory budget exceeded".into());
        }
        let mut items = Vec::new();
        // 【这一轮被跳过的 item 数】见 `UiTrack::omitted_items`：它让调用方能区分
        // "授权抖动导致少了一条"与"用户真的删了一条"。
        let mut omitted_items = 0_usize;
        for index in 0..count {
            valid(track, c"MediaTrack*")?;
            let item = checked(authorized, || unsafe { get_item(track, index) })?;
            valid(item, c"MediaItem*")?;
            // 【take FX 的作用域】只枚举本实例绑定的那个 item —— 这条过滤是本实例
            // "只渲染一条 take"在清单层的唯一体现。其余 item 连元数据都不读。
            if only_item.is_some_and(|only| only != item as usize) {
                continue;
            }
            // active take 是本实例唯一可能持有 ARA PCM 的那个；其余 take 只取元数据。
            let active = checked(authorized, || unsafe { active_take(item) })?;
            if active.is_null() {
                continue;
            }
            valid(active, c"MediaItem_Take*")?;
            let read_name = |take: *mut c_void| -> Result<String, String> {
                let p = checked(authorized, || unsafe { take_name(take) })?;
                if p.is_null() {
                    return Ok(String::new());
                }
                let value = unsafe { CStr::from_ptr(p) };
                if value.to_bytes().len() > 8192 {
                    return Err("take name budget exceeded".into());
                }
                Ok(value.to_str().map_err(|_| "invalid take UTF-8")?.to_owned())
            };
            /*
             * 【为什么不返回 Result】旧实现每个字段都 `?`：一个 MIDI take 的某个字段
             * 读不出来（空 take 的 D_LENGTH、宿主版本差异导致的 D_PLAYRATE=0…），
             * 整个 `read_take` 失败 ⇒ 整个 item 失败 ⇒ `ui_track_at` 失败 ⇒
             * `refresh_ui_inventory` 把整个 owner 都 `continue` 掉。用户看到的是
             * "一个 MIDI item 让同轨的音频 item 一起消失了"。
             *
             * 现在：几何读不出来 = 这条 take 不存在（跳过它，记一条日志，item 仍在）；
             * 名字读不出来 = 降级为空串 + degraded 原因（仍可编辑）。MIDI take 的几何
             * 另有宽松路径（`geometry_for_midi_take`），因此它不再是最常见的失败点。
             */
            let read_take = |take: *mut c_void, is_active: bool| -> Option<UiTake> {
                let geometry = match self.geometry_for_take(take, authorized) {
                    Ok(geometry) => geometry,
                    // 【为什么必须限流】这一行是「授权在枚举中途被撤销」的唯一指纹，
                    // 而撤销是**常态**：REAPER 按 region 建实例，一个实例的分配抖动会
                    // 让另一个实例正在进行的枚举整轮读不出任何 take。现场实测 136 秒
                    // 里这条会跟着每一次枚举重放一遍。限流之后「发生过」仍然可数，
                    // 而日志不再被它淹没。
                    Err(reason) => {
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Warn,
                            "reaper.inventory.take-unreadable",
                            format_args!("[host] take skipped from UI inventory: {reason}"),
                        );
                        return None;
                    }
                };
                let midi_is_midi = self.midi.as_ref().is_some_and(|api| {
                    checked(authorized, || unsafe { (api.take_is_midi)(take) }).unwrap_or(false)
                });
                /*
                 * 【MIDI 读取失败也是"降级"，不是"不是 MIDI"】
                 *
                 * 旧实现把它压成 `None`，上游 `workspace` 据此保留上一轮内容 ——
                 * 用户删光音符后画布永远停在删除前，而且**界面上没有任何提示**。
                 * 现在：内容仍然保留上一轮（宁可不显示，也不拿空内容当真相去写回），
                 * 但原因进 `degraded`，清单比较看得到、界面能显示。
                 */
                let (midi, midi_degraded) = match self.read_midi_take(take, &geometry, authorized) {
                    Ok(snapshot) => (snapshot, None),
                    Err(reason) => {
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Debug,
                            "reaper.inventory.take-midi-degraded",
                            format_args!("[host] take MIDI degraded in UI inventory: {reason}"),
                        );
                        (None, Some(format!("midi: {reason}")))
                    }
                };
                // 兜底读取（只有音符）也必须自报家门：控制器面在这一轮是只读的。
                if let Some(snapshot) = midi
                    .as_ref()
                    .filter(|snapshot| snapshot.read_path.write_is_lossy())
                {
                    log::debug!(
                        "[host] take MIDI read path={} (notes only): controller lanes are read-only",
                        snapshot.read_path.as_str()
                    );
                }
                let (name, name_degraded) = match read_name(take) {
                    Ok(name) => (name, None),
                    Err(reason) => {
                        hifishifter_kernel::log_limiter::emit_limited_key(
                            log::Level::Debug,
                            "reaper.inventory.take-name-degraded",
                            format_args!("[host] take name degraded in UI inventory: {reason}"),
                        );
                        (String::new(), Some(reason))
                    }
                };
                // 两个降级原因都要保留：一个是"名字读不出"，一个是"MIDI 读不出"，
                // 后者的处置（内容保持上一轮 + 显示提示）完全不同，不能被前者盖掉。
                let degraded = match (name_degraded, midi_degraded) {
                    (None, None) => None,
                    (Some(name), None) => Some(name),
                    (None, Some(midi)) => Some(midi),
                    (Some(name), Some(midi)) => Some(format!("{name}; {midi}")),
                };
                Some(UiTake {
                    name,
                    // 方向已经在 `geometry_for_take` 里连同 SECTION 边界一起读过一次；
                    // 这里复用，避免对同一个 take 重复调用宿主。
                    reversed: geometry.reversed,
                    geometry,
                    active: is_active,
                    midi,
                    midi_is_midi,
                    degraded,
                })
            };
            // 【为什么先枚举再补 active】宿主清单与 active 指针之间没有原子性保证
            // （用户在枚举期间切 take 会让 `GetActiveTake` 落空）。active 必须一定
            // 在集合里，否则 clip 的 `active_take_id` 会指向一个不存在的 take。
            let mut takes = match self.take_enum() {
                Some(api) => {
                    let total = checked(authorized, || unsafe { (api.count)(item) })?;
                    if !(0..=MAX_TAKES).contains(&total) {
                        return Err("take inventory budget exceeded".into());
                    }
                    let mut takes = Vec::with_capacity(total as usize);
                    for slot in 0..total {
                        valid(item, c"MediaItem*")?;
                        let take = checked(authorized, || unsafe { (api.at)(item, slot) })?;
                        if take.is_null() {
                            continue;
                        }
                        valid(take, c"MediaItem_Take*")?;
                        if let Some(entry) = read_take(take, take == active) {
                            takes.push((entry, take as usize));
                        }
                    }
                    takes
                }
                None => Vec::new(),
            };
            if !takes.iter().any(|(take, _)| take.active) {
                if let Some(entry) = read_take(active, true) {
                    takes.insert(0, (entry, active as usize));
                }
            }
            // 【本实例绑定的那条 take】take FX 下 `parent(2)` 就是它；轨道 FX 下没有
            // 绑定 take（写回沿用 active take，与改动前一致）。
            let bound = self.bound_take_for(item);
            let bound_index = match bound {
                Some(bound) => {
                    // 宿主没有枚举接口时绑定的 take 可能不在集合里 —— 直接读它，
                    // 而不是退回 active（退回就是把写回指到别人的 take 上）。
                    let position = takes.iter().position(|(_, pointer)| *pointer == bound);
                    match position {
                        Some(position) => position,
                        None => {
                            let Some(entry) = read_take(bound as *mut c_void, false) else {
                                continue;
                            };
                            takes.insert(0, (entry, bound));
                            0
                        }
                    }
                }
                None => takes.iter().position(|(take, _)| take.active).unwrap_or(0),
            };
            // 【为什么必须在这里再判一次空】read_take 的契约是「读不出就返回 None」，
            // 而它唯一的上游判据是**本实例的授权令牌**。REAPER 的 ARA 文档上同时挂着
            // 几十个实例（每个 playback region 一个），任何一个实例的 assignment 抖动
            // 都会让别处的授权在**一次枚举的中途**失效 —— 于是上面那个循环可以一条
            // take 都收不到。旧实现直接写下标访问：bound_index 在 bound 为 None 时取自
            // position(..).unwrap_or(0)，空表 + 0 就是一次
            // index out of bounds: the len is 0 but the index is 0 panic。
            //
            // 【为什么是「跳过这一条 item」而不是「整轮失败」】一条 take 读不出只说明
            // **这一条**这一轮看不到内容；让整份清单失败会把同一轨道上其余全部 item
            // 一起变成占位（用户看到「什么都没了」）。I4：枚举是全函数，任何一步读失败
            // 都只产出「这一条降级/跳过」，绝不产出 panic。
            if takes.is_empty() {
                hifishifter_kernel::log_limiter::emit_limited_key(
                    log::Level::Warn,
                    "reaper.inventory.no-take",
                    format_args!(
                        "[host] item #{index} produced no readable take this round; it is \
                         omitted from the UI inventory (host authorization changed mid-enumeration)"
                    ),
                );
                omitted_items += 1;
                continue;
            }
            // 空表已在上面被挡掉：这句是对「结构不变量」的可执行陈述，而不是一条
            // 可能被优化掉的注释。
            debug_assert!(!takes.is_empty(), "empty take table must be skipped above");
            let Some((take_entry, take_pointer)) = takes.get(bound_index) else {
                // bound_index 只可能来自本表（position 命中）或插入后的下标 0，
                // 越界即「本轮数据自相矛盾」。跳过而不是 panic —— 同上，I4。
                omitted_items += 1;
                continue;
            };
            let g = take_entry.geometry.clone();
            let name = take_entry.name.clone();
            let bound_take = (bound.is_some()).then(|| g.take_id.clone());
            let target = super::write::inventory_target(
                self.clone(),
                project as usize,
                track as usize,
                item as usize,
                *take_pointer,
                g.clone(),
                authorized,
            )?;
            items.push(UiItem {
                geometry: g,
                name,
                target,
                takes: takes.into_iter().map(|(take, _)| take).collect(),
                bound_take,
            });
        }
        if change != checked(authorized, || unsafe { (geometry.change)(project) })? {
            return Err("host changed during UI inventory".into());
        }
        // 【数量对不上 ⇒ 这一轮不完整】宿主此刻说这条轨有 `count` 条 item，而清单里
        // 只有 `items + omitted` 条 —— 差的那几条**没有留下任何痕迹**（授权抖动让
        // `get_item` 返回空、或者宿主在枚举途中换了集合）。把它们当成"用户删掉了"
        // 是这里最贵的误判：装配会少几条 clip ⇒ `clip_ids` 变 ⇒ 53 个实例全部重渲，
        // 而现场"粘贴 52 个 item 之后清单只剩 97 条"正是这么发生的。
        //
        // 【take FX 例外】那个作用域**有意**只枚举自己那条 take 的 item（见上面的
        // `only_item` 过滤），数量天然对不上。
        let readable = items.len() + omitted_items;
        // `count` 是宿主给的 i32（上面的预算检查已保证它在 0..=10000）。
        let expected = count.max(0) as usize;
        if only_item.is_none() && readable != expected {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "reaper.inventory.count-mismatch",
                format_args!(
                    "[host] track {guid} reported {count} item(s) but only {readable} were \
                     readable; this round is published as incomplete instead of as a deletion"
                ),
            );
            omitted_items += expected.saturating_sub(readable);
        }
        let target = self.track_target(project as usize, track as usize, authorized)?;
        let has_instrument = self.track_has_instrument(track, authorized);
        let name = if name.is_empty() {
            format!("Track {order}")
        } else {
            name
        };
        Ok(UiTrack {
            id: format!("host-track-{guid}"),
            guid,
            name,
            order,
            items,
            parent_guid,
            has_instrument,
            change,
            target,
            omitted_items,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::MutexExt;

    /// **不变量 I4：一条 take 都读不出来时，这一条 item 降级，清单绝不 panic。**
    ///
    /// 【为什么钉这条】现场（REAPER，单轨 52 个 item）每份日志里都有
    /// `index out of bounds: the len is 0 but the index is 0`，而它前面恰好是两行
    /// `take skipped from UI inventory: host query authorization revoked by reentry`。
    /// 也就是说：授权在**一次枚举的中途**被撤销 ⇒ `read_take` 对每条 take 都返回
    /// `None` ⇒ 这张表为空 ⇒ 旧实现拿 `bound_index`（默认 0）去索引它。
    ///
    /// 触发条件是常态而不是异常：REAPER 为每个 playback region 建一个实例，任何一个
    /// 实例的 assignment 抖动都会撤销别处的枚举授权。
    ///
    /// 判据：返回 `Ok`（这一条 item 缺席），而不是 `Err`（整条轨、整份清单消失），
    /// 更不是 panic。
    #[test]
    fn ui_inventory_never_indexes_an_empty_take_table() {
        let fixture = super::super::MockHost::new();
        fixture.enable_media();
        fixture.inventory_enabled.set(true);
        let host = Arc::new(fixture.client());
        // 形状一：没有多 take 枚举接口（老宿主 / take FX 之外的常态），active take
        // 那一次补读也失败。
        fixture.bad_guid.set(true);
        let single = host.ui_track(&|| true);
        // 形状二：有多 take 枚举接口，但每一条 take 都读不出来。
        fixture.enable_takes(2);
        let multi = host.ui_track(&|| true);
        fixture.bad_guid.set(false);
        for (label, outcome) in [("single-take", single), ("multi-take", multi)] {
            let track = outcome.unwrap_or_else(|error| {
                panic!("{label}: 一份读不出 take 的清单必须降级，而不是整轨失败: {error}")
            });
            assert!(
                track.items.is_empty(),
                "{label}: 读不出内容的 item 必须被跳过，而不是拿别人的几何顶替"
            );
        }
        // 同一个夹具恢复后仍然完整枚举 —— 降级不得留下粘性状态。
        let recovered = host.ui_track(&|| true).expect("授权恢复后清单必须重新完整");
        assert_eq!(recovered.items.len(), 1, "恢复后那一条 item 必须回来");
    }

    /// 不依赖ARA assignment的显示清单必须保留mute item及空轨，不产生音频source读取。
    #[test]
    fn ui_inventory_keeps_muted_item_and_empty_track_without_audio_assignments() {
        let fixture = super::super::MockHost::new();
        fixture.enable_writer();
        fixture.enable_media();
        fixture.clear_markers();
        fixture.inventory_enabled.set(true);
        fixture.set_value("B_MUTE", 1.);
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        assert_eq!(track.items.len(), 1);
        assert!(track.items[0].geometry.muted);
        let document = crate::render::document::DocumentSession::new(9876);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track.clone());
        let mut timeline = hifishifter_kernel::state::TimelineState::default();
        timeline.tracks.clear();
        document.present_host_inventory(&mut timeline, "ui-");
        assert_eq!(timeline.tracks.len(), 1);
        assert_eq!(timeline.clips.len(), 1);
        assert!(timeline.clips[0].muted);
        assert!(
            timeline.clips[0].source_path.is_none(),
            "显示占位不得未经ARA授权读取文件PCM"
        );
        fixture.inventory_empty.set(true);
        let empty = host.ui_track(&|| true).unwrap();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(empty.guid.clone(), empty);
        document.present_host_inventory(&mut timeline, "ui-");
        assert_eq!(timeline.tracks.len(), 1);
        assert!(timeline.clips.is_empty());
        document.close();
    }

    /// 宿主枚举到的每个 take 都要出现在清单里，且 active 恰好一个。
    ///
    /// 【为什么这条最要紧】清单是用户判断"插件到底看得到什么"的唯一窗口。少列一个
    /// take 会让用户以为宿主丢了内容；把两个 take 认成同一个（身份重复）则会让
    /// active 切换指向错误的 take。
    #[test]
    fn take_inventory_lists_every_take_with_distinct_identities() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(2);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        assert_eq!(track.items.len(), 1);
        let takes = &track.items[0].takes;
        assert_eq!(takes.len(), 3, "3 个 take 必须全部出现");
        assert_eq!(
            takes.iter().filter(|take| take.active).count(),
            1,
            "active take 恰好一个"
        );
        let ids: std::collections::BTreeSet<_> = takes
            .iter()
            .map(|take| take.geometry.take_id.clone())
            .collect();
        assert_eq!(ids.len(), 3, "每个 take 的身份必须不同");
        assert!(
            takes
                .iter()
                .all(|take| take.geometry.item_id == track.items[0].geometry.item_id),
            "同一 item 的 take 共享 item 身份"
        );
        // active take 的几何就是 item 的权威几何（既有消费者读它）。
        let active = takes.iter().find(|take| take.active).unwrap();
        assert_eq!(active.geometry.take_id, track.items[0].geometry.take_id);
    }

    /// take 集合随宿主变化时清单必须跟着变（增删 take 都算）。
    #[test]
    fn take_inventory_follows_the_host_when_takes_are_added() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        assert_eq!(host.ui_track(&|| true).unwrap().items[0].takes.len(), 1);
        fixture.enable_takes(3);
        assert_eq!(host.ui_track(&|| true).unwrap().items[0].takes.len(), 4);
    }

    /// 越界的 take 数量必须在枚举循环之外被挡下。
    #[test]
    fn take_inventory_rejects_an_out_of_budget_take_count() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        fixture.take_count_override.set(Some(MAX_TAKES + 1));
        let host = Arc::new(fixture.client());
        let error = host.ui_track(&|| true).err().expect("越界数量必须被拒绝");
        assert!(error.contains("take inventory budget"), "{error}");
    }

    /// 宿主报告的方向要如实透传；读不出来时**按正放**（不是一种需要用户处置的状态）。
    #[test]
    fn take_direction_is_reported_only_when_the_host_answers() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        fixture.section_reports.set(true);
        fixture.take_reversed.set(true);
        let host = Arc::new(fixture.client());
        assert!(host.ui_track(&|| true).unwrap().items[0].takes[0].reversed);

        fixture.take_reversed.set(false);
        assert!(!host.ui_track(&|| true).unwrap().items[0].takes[0].reversed);

        // 宿主不回答（不是 section/reverse 块）→ 按正放，而不是制造一个"未知"态。
        fixture.section_reports.set(false);
        assert!(!host.ui_track(&|| true).unwrap().items[0].takes[0].reversed);
    }

    /// **清单内容比对：宿主一字未改必须判"相同"，任何真实变更必须被认出来。**
    ///
    /// 【回归的现场】2026-11-22：REAPER 的工程状态计数器会为 item 选中、视图缩放、
    /// 光标移动推进，而清单枚举出的内容一字不变。此前"令牌变了"就被当成"几何变了"，
    /// 点选任何 item（包括与本插件无关的）都推进 `render_epoch` 并 rearm 渲染 ——
    /// 状态栏"渲染中"随每次点选常亮，空闲工程也被搅出一轮轮全量 mixdown。
    /// 闸门契约：内容逐字相同 ⇒ 不动渲染管线；几何 / take 结构任一变化 ⇒ 放行。
    #[test]
    fn inventory_content_gate_passes_only_real_changes() {
        let fixture = super::super::MockHost::new();
        fixture.enable_writer();
        fixture.enable_media();
        fixture.inventory_enabled.set(true);
        let host = Arc::new(fixture.client());
        let first = host.ui_track(&|| true).unwrap();
        let second = host.ui_track(&|| true).unwrap();
        let mut published = std::collections::BTreeMap::new();
        published.insert(first.guid.clone(), first);
        let mut enumerated = std::collections::BTreeMap::new();
        enumerated.insert(second.guid.clone(), second);
        assert!(
            inventory_content_matches(&published, &enumerated),
            "宿主一字未改 ⇒ 两轮枚举逐字相同（target 指针与死字段的差异必须被排除）"
        );
        // 真实变更一：mute 翻转（几何字段）必须放行。
        fixture.set_value("B_MUTE", 1.);
        let muted = host.ui_track(&|| true).unwrap();
        let mut with_mute = std::collections::BTreeMap::new();
        with_mute.insert(muted.guid.clone(), muted);
        assert!(
            !inventory_content_matches(&published, &with_mute),
            "mute 翻转是真实变更，必须放行发布与失效路径"
        );
        // 真实变更二：take 结构变化必须放行（增删 take 都算）。直接对克隆出的清单
        // 做 take 变异 —— 比对器必须覆盖 take 数组。
        let mut with_takes = std::collections::BTreeMap::new();
        let mut extra_take_track = published.values().next().unwrap().clone();
        let one_more = extra_take_track.items[0].takes[0].clone();
        extra_take_track.items[0].takes.push(one_more);
        with_takes.insert(extra_take_track.guid.clone(), extra_take_track);
        assert!(
            !inventory_content_matches(&published, &with_takes),
            "take 结构变化是真实变更"
        );
        // 真实变更三：item 名称变化（GUI 与装配都消费）必须放行。
        let mut renamed = std::collections::BTreeMap::new();
        let mut renamed_track = published.values().next().unwrap().clone();
        renamed_track.items[0].name.push('!');
        renamed.insert(renamed_track.guid.clone(), renamed_track);
        assert!(
            !inventory_content_matches(&published, &renamed),
            "item 名称变化是真实变更"
        );
        // 轨道集合不同（增删轨）也必须放行。
        let mut extra_track = published.clone();
        let another = host.ui_track(&|| true).unwrap();
        extra_track.insert(format!("{}-extra", another.guid), another);
        assert!(
            !inventory_content_matches(&published, &extra_track),
            "轨道集合变化是真实变更"
        );
    }

    /// 造一条合成快照（宿主令牌 + 规范哈希都由构造函数给出）。
    fn midi_snapshot(pitches: &[f32], host_token: Option<&str>) -> Arc<MidiTakeSnapshot> {
        let notes = pitches
            .iter()
            .map(|pitch| hifishifter_kernel::midi_import::MidiNoteEvent {
                start_sec: 0.0,
                end_sec: 1.0,
                note: *pitch,
                velocity: 100,
                channel: 0,
                muted: false,
                release_velocity: 0,
            })
            .collect();
        let mut data =
            hifishifter_kernel::midi_take::MidiTakeData::new_midi_take(notes, 4.0, "x".into());
        data.refresh_hash();
        Arc::new(MidiTakeSnapshot {
            host_token: host_token.map(str::to_owned),
            data,
            read_path: crate::host::reaper::MidiReadPath::EventTable,
        })
    }

    /// **回归：清单必须能看见"只有 MIDI 内容变了"。**
    ///
    /// 【现场】用户在 REAPER 的 MIDI 编辑器里改了一个音符。`MIDI_GetHash` 变了，
    /// 但几何 / 名字 / active / reversed 全部一字未改。旧的内容比较器不看 MIDI，
    /// 于是判"清单逐字相同" ⇒ 不发布新清单、不推进 revision ⇒ 插件永远不重读 MIDI。
    /// 用户看到的是"插件里的 MIDI 块不反映 REAPER 自己的修改"。
    #[test]
    fn inventory_content_gate_sees_midi_changes() {
        let fixture = super::super::MockHost::new();
        fixture.enable_writer();
        fixture.enable_media();
        fixture.inventory_enabled.set(true);
        let host = Arc::new(fixture.client());
        let first = host.ui_track(&|| true).unwrap();
        let mut published = std::collections::BTreeMap::new();
        published.insert(first.guid.clone(), first);

        // ① 音符变了 ⇒ 规范哈希变 ⇒ 真实变更。
        let mut with_notes = published.clone();
        {
            let take = &mut with_notes.values_mut().next().unwrap().items[0].takes[0];
            take.midi_is_midi = true;
            take.midi = Some(midi_snapshot(&[60.0], Some("token-a")));
        }
        assert!(
            !inventory_content_matches(&published, &with_notes),
            "快照从无到有是真实变更"
        );

        // ② 只有宿主令牌变了（我们没建模的事件，例如 text/sysex）⇒ 也必须放行。
        let mut with_token = with_notes.clone();
        {
            let take = &mut with_token.values_mut().next().unwrap().items[0].takes[0];
            take.midi = Some(midi_snapshot(&[60.0], Some("token-b")));
        }
        assert!(
            !inventory_content_matches(&with_notes, &with_token),
            "宿主令牌变化也是真实变更（规范哈希覆盖不到的内容）"
        );

        // ③ 内容与令牌都没变 ⇒ 必须判相同（否则每次轮询都重新发布清单）。
        let mut same = with_notes.clone();
        {
            let take = &mut same.values_mut().next().unwrap().items[0].takes[0];
            take.midi = Some(midi_snapshot(&[60.0], Some("token-a")));
        }
        assert!(
            inventory_content_matches(&with_notes, &same),
            "逐字相同的两轮枚举不得被当成变更"
        );

        // ④ 降级状态变化也是真实变更（界面要跟着从可编辑变成读取失败）。
        let mut degraded = published.clone();
        degraded.values_mut().next().unwrap().items[0].takes[0].degraded =
            Some("host field unreadable".into());
        assert!(
            !inventory_content_matches(&published, &degraded),
            "降级状态变化也是真实变更（界面要跟着从可编辑变成读取失败）"
        );
    }

    /// **回归：负 `D_PLAYRATE` 也是倒放的一种表达，必须与方向位等价。**
    ///
    /// 【为什么这是回归测试】REAPER 用**两种**方式表达倒放：负速率、或
    /// `SECTION` 的 `MODE` 反向位（宿主写 `MODE 3`）。独立 App 的判据是
    /// `play_rate < 0 || section_mode_reversed`；
    /// 插件此前把速率符号 `.abs()` 掉、只认方向位 —— 于是"只用负速率表达倒放"的
    /// take 被**静默按正放渲染**：输出错的音频，而不是报错。
    #[test]
    fn a_negative_play_rate_marks_the_take_as_reversed() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        // 宿主**不**回答方向位 —— 倒放只由速率符号表达。
        fixture.section_reports.set(false);
        fixture.set_value("D_PLAYRATE", -1.0);
        let host = Arc::new(fixture.client());
        let take = &host.ui_track(&|| true).unwrap().items[0].takes[0];
        assert!(take.reversed, "负速率必须判为倒放");
        assert!(
            take.geometry.play_rate_signed < 0.0,
            "符号必须原样保留，写回时才能不被抹掉"
        );
        // 幅值仍按正数给出：窗口宽度、缓存键这些与方向无关的消费者用它。
        assert!((take.geometry.playback_rate - 1.0).abs() < 1e-9);
    }

    /// 正速率 + 无方向位 ⇒ 正放（默认路径不被上面那条误伤）。
    #[test]
    fn a_positive_play_rate_without_a_section_stays_forward() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        fixture.section_reports.set(false);
        fixture.set_value("D_PLAYRATE", 2.0);
        let host = Arc::new(fixture.client());
        let take = &host.ui_track(&|| true).unwrap().items[0].takes[0];
        assert!(!take.reversed);
        assert!(take.geometry.play_rate_signed > 0.0);
    }

    /// 循环源（`B_LOOPSRC`）是 **item** 属性，必须读进几何并投影到 clip 与每个 take。
    ///
    /// 【为什么要读】内核的 `loop_enabled` 决定源窗口是否对**整份媒体**回绕，并且进渲染
    /// 缓存键。不读就等于"REAPER 里循环了、插件按不循环渲染"—— 又一条静默分叉。
    #[test]
    fn loop_source_is_read_from_the_item_and_projected() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(2);
        fixture.enable_media();
        fixture.set_value("B_LOOPSRC", 1.);
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        assert!(
            track.items[0].geometry.loop_source,
            "B_LOOPSRC is an item attribute and must be read from the item"
        );

        let document = crate::render::document::DocumentSession::new(9877);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        let mut timeline = hifishifter_kernel::state::TimelineState::default();
        timeline.tracks.clear();
        document.present_host_inventory(&mut timeline, "ui-");
        let clip = &timeline.clips[0];
        assert!(
            clip.loop_enabled,
            "loop must reach the flat clip projection"
        );
        assert!(
            clip.takes.iter().all(|take| take.loop_enabled),
            "loop is item-level, so every take of the item carries it"
        );
    }

    /// 清单投影必须按**宿主实际在用的那套轴**取曲率。
    ///
    /// 【为什么值得一条测试】本函数在 `project_ui_fades_locked` **之后**跑
    /// （`ensure_loaded`：先 snapshot 再 inventory）。无条件取旧轴 `D_FADEINDIR` 会把刚
    /// 投影好的新轴曲率覆盖成一个被重映射过的旧值（实测 7.81 上新轴 0.5 读回旧轴是 0），
    /// 表现就是"拖了曲率，滑杆与曲线又跳回另一个值"。
    #[test]
    fn inventory_projects_the_curvature_of_the_host_axis_in_use() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let geometry = track.items[0].geometry.clone();
        assert_ne!(
            geometry.fade_in_dir, geometry.fade_in_dir_new,
            "夹具必须让两套轴取值不同，否则这条测试对缺陷不敏感"
        );
        let document = crate::render::document::DocumentSession::new(9879);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        let mut timeline = hifishifter_kernel::state::TimelineState::default();
        timeline.tracks.clear();
        document.present_host_inventory(&mut timeline, "ui-");
        let clip = &timeline.clips[0];
        // 夹具自报 REAPER 7.81 → 新轴才是权威值。
        assert_eq!(clip.fade_in_dir, geometry.fade_in_dir_new);
        assert_eq!(clip.fade_out_dir, geometry.fade_out_dir_new);
    }

    /// 逐 clip 的宿主媒体状态必须把**成因分开** —— 它们此前共用一句
    /// "等待 REAPER 提供音频（未分配 ARA 区域）"，于是"刚分割了一下"看起来像故障。
    #[test]
    fn host_media_state_separates_the_causes() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let item_id = track.items[0].geometry.item_id.clone();
        let document = crate::render::document::DocumentSession::new(9878);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);

        let mut payload = serde_json::json!({"clips": [
            {"id": format!("ui-ara-item-{item_id}"), "source_path": null, "reversed": false}
        ]});
        // 未认领、也不是 folder 父轨 → **在途**（宿主可能还在分配，不是故障）。
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["clips"][0]["host_media"], "pending");

        // 有源 → ready。
        payload["clips"][0]["source_path"] = serde_json::json!("C:/pcm/source.wav");
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["clips"][0]["host_media"], "ready");

        // 倒放**不再是一种宿主媒体状态**：倒放由本插件渲染（内核装配期翻转），与正放
        // 一样等 ARA 音频 —— 没有源时同样是"在途"，不是一个需要用户处置的状态。
        payload["clips"][0]["source_path"] = serde_json::json!(null);
        payload["clips"][0]["reversed"] = serde_json::json!(true);
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["clips"][0]["host_media"], "pending");
    }

    /// 一个已被 ARA 认领的 item，在**带命名空间**的呈现里只能有一条 clip。
    ///
    /// 【为什么这是"同一个 Item 两条 Clip"的回归】`claimed_id` 此前拿**文档级**
    /// （无命名空间）的 `clip_ids` 去比**带命名空间**的编辑器时间线 —— 恒不命中，
    /// 于是每一轮都新建一条无前缀的副本。真 clip 有波形、副本永远"等待宿主提供音频"，
    /// 而副本是后 push 的，画布上盖住前者。
    ///
    /// 【为什么这条以前不存在】`present_host_inventory` 的单测清一色用**空命名空间**，
    /// 而空命名空间下 `prefix()` 是恒等函数 —— bug 天然隐身。
    #[test]
    fn a_claimed_item_presents_exactly_one_clip() {
        let fixture = claimed_host();
        let (document, item_id) = claimed_item(fixture, 9901);
        let mut timeline = hifishifter_kernel::state::TimelineState::default();
        timeline.tracks.clear();
        timeline
            .clips
            .push(editor_clip(&item_id, Some("ara://source")));
        document.present_host_inventory(&mut timeline, "ui-");
        let ids: Vec<&str> = timeline.clips.iter().map(|clip| clip.id.as_str()).collect();
        assert_eq!(ids, vec![format!("ui-ara-item-{item_id}").as_str()]);
        assert_eq!(
            timeline.clips[0].source_path.as_deref(),
            Some("ara://source"),
            "真 clip 的媒体身份不得被清单刷新剥掉"
        );
        assert_eq!(
            document
                .presentation_dupes
                .load(std::sync::atomic::Ordering::Acquire),
            0,
            "没有副本可收敛"
        );
        document.close();
    }

    /// 身份从 `ara-region-{key}` 升级成 `ara-item-{guid}` 的那一轮，仍然只有一条 clip。
    ///
    /// 【为什么必须单独钉】升级是**换一套过滤规则**的时刻：旧实现按 id 前缀决定去留，
    /// 于是"升级完成、清单尚未枚举到新 GUID"的那一轮会把真 clip 删掉、留下副本。
    #[test]
    fn a_pre_upgrade_region_clip_is_not_duplicated_after_the_upgrade() {
        let fixture = claimed_host();
        let (document, item_id) = claimed_item(fixture, 9902);
        let mut timeline = hifishifter_kernel::state::TimelineState::default();
        timeline.tracks.clear();
        // 第一轮：clip_ids 还是 key 形态，时间线里是 region 形态的 clip。
        document
            .clip_ids
            .lock_or_recover()
            .insert(7, "ara-region-7".into());
        let mut before = editor_clip(&item_id, Some("ara://source"));
        before.id = "ui-ara-region-7".into();
        timeline.clips.push(before);
        document.present_host_inventory(&mut timeline, "ui-");
        assert_eq!(timeline.clips.len(), 1, "升级前也只有一条");
        // 第二轮：身份升级成 item GUID。
        document
            .clip_ids
            .lock_or_recover()
            .insert(7, format!("ara-item-{item_id}"));
        timeline.clips[0].id = format!("ui-ara-item-{item_id}");
        document.present_host_inventory(&mut timeline, "ui-");
        assert_eq!(
            timeline.clips.len(),
            1,
            "升级那一轮不得同时留下旧形态与副本：{:?}",
            timeline
                .clips
                .iter()
                .map(|clip| clip.id.clone())
                .collect::<Vec<_>>()
        );
        document.close();
    }

    /// 无命名空间前缀的 ARA clip 在带命名空间的呈现里必须被丢掉。
    ///
    /// 【为什么这是那条"永生副本"的直接回归】旧 retain 的末支是 `true`：任何认不出
    /// 前缀的 id 都**一律保留**。而副本的 id 恰恰没有前缀 —— 于是它一旦被造出来就
    /// 再也不会消失。
    #[test]
    fn a_stray_unprefixed_clip_is_dropped_from_a_namespaced_presentation() {
        let fixture = claimed_host();
        let (document, item_id) = claimed_item(fixture, 9903);
        let mut timeline = hifishifter_kernel::state::TimelineState::default();
        timeline.tracks.clear();
        timeline
            .clips
            .push(editor_clip(&item_id, Some("ara://source")));
        // 上一代命名留下的副本：同一个 item、无前缀、没有源。
        let mut stray = editor_clip(&item_id, None);
        stray.id = format!("ara-item-{item_id}");
        timeline.clips.push(stray);
        document.present_host_inventory(&mut timeline, "ui-");
        assert_eq!(
            timeline
                .clips
                .iter()
                .map(|clip| clip.id.clone())
                .collect::<Vec<_>>(),
            vec![format!("ui-ara-item-{item_id}")],
            "无前缀的残留必须被剔除"
        );
        document.close();
    }

    /// 连续多轮呈现不会累积出第二条 clip。
    ///
    /// 【为什么是 5 轮】旧实现在**每一轮**都会 push 一条副本，而 retain 从不删它 ——
    /// 一轮就够复现，多轮用来钉住"它不会随刷新次数增长"。
    #[test]
    fn the_duplicate_never_outlives_one_refresh() {
        let fixture = claimed_host();
        let (document, item_id) = claimed_item(fixture, 9904);
        let mut timeline = hifishifter_kernel::state::TimelineState::default();
        timeline.tracks.clear();
        timeline
            .clips
            .push(editor_clip(&item_id, Some("ara://source")));
        for round in 0..5 {
            document.present_host_inventory(&mut timeline, "ui-");
            assert_eq!(
                timeline.clips.len(),
                1,
                "第 {round} 轮出现第二条 clip：{:?}",
                timeline
                    .clips
                    .iter()
                    .map(|clip| clip.id.clone())
                    .collect::<Vec<_>>()
            );
        }
        document.close();
    }

    /// GUI 定位返回的是**原生** id，调用方补上命名空间后必须能在编辑器时间线里命中。
    ///
    /// 【为什么钉的是"能命中"而不是"带前缀"】`gui_clip_for_host_item` 的契约是
    /// "文档级 id"（调用方统一 `format!("{namespace}{native}")`，见 `host_split.rs`
    /// 与 `clipboard.rs`）。真正会出错的是这条组合的结果对不上时间线 —— 那会让
    /// 分割/粘贴回执永远判"宿主没跟上"。
    #[test]
    fn the_gui_lookup_composes_into_the_presented_id() {
        let fixture = claimed_host();
        let (document, item_id) = claimed_item(fixture, 9905);
        let native = document
            .gui_clip_for_host_item(&item_id)
            .expect("已认领的 item 必须能被定位");
        let presented = format!("ui-{native}");
        assert_eq!(presented, format!("ui-ara-item-{item_id}"));
        document.close();
    }

    /// 一个"item 已被 ARA 认领、且 region 活着"的最小文档。
    ///
    /// 【为什么把 `MockHost` 交回给调用方】它持有客户端指向的共享状态；helper 里
    /// 丢掉它会让测试结束时访问已释放内存（`STATUS_ACCESS_VIOLATION`），而那个崩溃
    /// 与真正的回归无法区分。
    fn claimed_item(
        fixture: &super::super::MockHost,
        id: u64,
    ) -> (Arc<crate::render::document::DocumentSession>, String) {
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let item_id = track.items[0].geometry.item_id.clone();
        let document = crate::render::document::DocumentSession::new(id);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(7, item_id.clone());
        document
            .clip_ids
            .lock_or_recover()
            .insert(7, format!("ara-item-{item_id}"));
        document
            .regions
            .lock_or_recover()
            .insert(7, Default::default());
        document
            .model_settled
            .store(true, std::sync::atomic::Ordering::Release);
        (document, item_id)
    }

    /// 一个"清单里有一条带 item 的轨道"的宿主夹具。
    fn claimed_host() -> &'static super::super::MockHost {
        let fixture = super::super::MockHost::new();
        fixture.enable_writer();
        fixture.enable_media();
        fixture.clear_markers();
        fixture.inventory_enabled.set(true);
        fixture
    }

    /// 编辑器时间线上的一条 clip（id 带命名空间前缀）。
    fn editor_clip(item_id: &str, source: Option<&str>) -> hifishifter_kernel::state::Clip {
        let mut clip: hifishifter_kernel::state::Clip = serde_json::from_value(serde_json::json!({
            "id": format!("ui-ara-item-{item_id}"),
            "track_id": "ui-host-track",
            "name": "real",
            "start_sec": 0.0,
            "length_sec": 1.0,
            "takes": [{"id": "t1", "source_path": source}],
        }))
        .unwrap();
        clip.normalize_takes();
        clip
    }

    /// "宿主换了 active take"是**可证明**的事实：我们同时有"授权那一刻的 take GUID"
    /// 与"宿主现在报的 take GUID"，两者不同就立刻能说，不必等超时。
    ///
    /// 【为什么这条取代了"等超期再报 `awaiting_region`"】超时是把"没观察到"说成"不会
    /// 来了"，而 `take_switched` 恰恰是唯一不需要等的那一类：它的处置明确（撤销，
    /// 或再编辑一次让 observer 重跑）。
    #[test]
    fn a_switched_take_is_reported_immediately_and_stays_idempotent() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let item_id = track.items[0].geometry.item_id.clone();
        let document = crate::render::document::DocumentSession::new(9879);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);

        // 该 item 已被 ARA 认领，授权记录指向**另一个** take GUID（= 用户切了 active take）。
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(7, item_id.clone());
        document
            .authorized_takes
            .lock_or_recover()
            .insert(7, "{99999999-9999-9999-9999-999999999999}".into());

        let mut payload = serde_json::json!({"clips": [
            {"id": format!("ui-ara-item-{item_id}"), "source_path": null, "reversed": false}
        ]});
        // 第一轮就该说出来：判据是两条 GUID 不相等，与"等了多久"无关。
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["clips"][0]["host_media"], "unavailable");
        assert_eq!(payload["clips"][0]["host_media_reason"], "take_switched");

        // 幂等：再次呈现仍是 `unavailable` + 同一原因。
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["clips"][0]["host_media"], "unavailable");
        assert_eq!(payload["clips"][0]["host_media_reason"], "take_switched");

        // 拿到音频后必须回到 ready，并**清掉计时** —— 否则下次掉回"在途"会立刻超期。
        payload["clips"][0]["source_path"] = serde_json::json!("C:/pcm/source.wav");
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["clips"][0]["host_media"], "ready");
        assert!(document.pending_since.lock_or_recover().is_empty());
    }

    /// ARA 已授权样本访问、但**读取失败**时，原因必须是真因 `source_read_failed`，
    /// 而不是含混的 `awaiting_region`（那会让用户以为"再等等就好"）。
    ///
    /// 【为什么与 `ready` 分开】`ready` 还参与 `ensure_loaded` 的宿主冲突判据，把样本
    /// 读取失败折进 `ready=false` 会被报成"尚未应用：Conflict: host changed"。真因单记
    /// 一份（`DocumentSession::source_failures`），只影响这一条 clip 的原因码。
    #[test]
    fn an_authorized_but_unreadable_source_reports_its_real_reason() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let item_id = track.items[0].geometry.item_id.clone();
        let document = crate::render::document::DocumentSession::new(9882);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(7, item_id.clone());
        document.regions.lock_or_recover().insert(
            7,
            crate::ara::AraPlaybackRegion {
                audio_source_persistent_id: "ara://source".into(),
                audio_modification_persistent_id: "mod".into(),
                ..Default::default()
            },
        );
        // 源被授权、读取失败 ⇒ 立刻报真因，不启动"在途"计时。
        document
            .source_failures
            .lock_or_recover()
            .insert("ara://source".into(), "host read failed".into());

        let mut payload = serde_json::json!({"clips": [
            {"id": format!("ui-ara-item-{item_id}"), "source_path": null, "reversed": false}
        ]});
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["clips"][0]["host_media"], "unavailable");
        assert_eq!(
            payload["clips"][0]["host_media_reason"],
            "source_read_failed"
        );

        // 读取成功后条目消失 ⇒ 回到"在途/未认领"的常规判定，不再报读取失败。
        document.source_failures.lock_or_recover().clear();
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["clips"][0]["host_media"], "pending");
    }

    /// 被跳过的 playback region 必须进载荷：只 log 会让 MIDI / 零长度 item 静默消失。
    #[test]
    fn skipped_regions_are_reported_in_the_payload() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let document = crate::render::document::DocumentSession::new(9883);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        document
            .skipped_regions
            .lock_or_recover()
            .push((2, "midi".into()));
        document
            .skipped_regions
            .lock_or_recover()
            .push((5, "zero_length".into()));

        let mut payload = serde_json::json!({"clips": []});
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["skipped_regions"]["count"], 2);
        assert_eq!(payload["skipped_regions"]["items"][0]["reason"], "midi");
        assert_eq!(payload["skipped_regions"]["items"][1]["index"], 5);

        // 没有跳过项时**不写**该字段：前端沿用"没有跳过"，而不是被一个空数组扰动。
        document.skipped_regions.lock_or_recover().clear();
        let mut clean = serde_json::json!({"clips": []});
        document.decorate_host_media_locked(&mut clean, "ui-");
        assert!(clean.get("skipped_regions").is_none());
    }

    /// 方向位读不出来（`PCM_Source_GetSectionInfo` 不可用）时，插件**按正放**处理，
    /// 不再制造一个"方向未知"的用户提示 —— 方向是纯渲染输入，读不到不影响可用性。
    #[test]
    fn an_unreadable_direction_is_assumed_forward() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        // `section_reports` 默认 false ⇒ `take_reversed` 落成 false（按正放）。
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let item_id = track.items[0].geometry.item_id.clone();
        assert!(!track.items[0].takes[0].reversed);
        let document = crate::render::document::DocumentSession::new(9880);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);

        let mut payload = serde_json::json!({"clips": [
            {"id": format!("ui-ara-item-{item_id}"), "source_path": null, "reversed": false}
        ]});
        // 已被认领、也没有"授权指向另一个 take" ⇒ 唯一的诚实结论是"还在等"。
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(7, item_id.clone());
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert!(payload["clips"][0]["reversed_known"].is_null());
        assert_eq!(payload["clips"][0]["host_media"], "pending");

        // 【B4：等多久都不改结论】旧实现在这里转成 `unavailable:awaiting_region` ——
        // 一句我们无法证明的断言，而它在界面上就是"等待宿主提供音频"。
        {
            let mut since = document.pending_since.lock_or_recover();
            since.insert(
                item_id.clone(),
                std::time::Instant::now() - std::time::Duration::from_secs(10),
            );
        }
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(payload["clips"][0]["host_media"], "pending");
        assert!(payload["clips"][0].get("host_media_reason").is_none());
        assert_eq!(payload["clips"][0]["wait_seconds"].as_u64(), Some(10));
    }

    /// 多 take 投影进显示 Clip：全部 take 到位、active 一个、**都不带 source_path**。
    #[test]
    fn host_take_set_projects_every_take_without_any_source_path() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(2);
        fixture.enable_media();
        fixture.section_reports.set(true);
        fixture.take_reversed.set(true);
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let document = crate::render::document::DocumentSession::new(9876);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        let mut timeline = hifishifter_kernel::state::TimelineState::default();
        timeline.tracks.clear();
        document.present_host_inventory(&mut timeline, "ui-");
        assert_eq!(timeline.clips.len(), 1);
        let clip = &timeline.clips[0];
        assert_eq!(clip.takes.len(), 3);
        assert!(
            clip.takes.iter().all(|take| take.source_path.is_none()),
            "任何 take 都不得未经 ARA 授权带 source_path"
        );
        assert!(clip.takes.iter().all(|take| take.reversed));
        assert_eq!(clip.takes[0].playback_rate, 0.5);
        assert_eq!(clip.takes[0].channel_mode, 2);
        let active = clip.active_take_id.as_deref();
        assert!(active.is_some());
        assert!(clip
            .takes
            .iter()
            .any(|take| Some(take.id.as_str()) == active));
        assert_eq!(active, Some(clip.takes[0].id.as_str()));
        document.close();
    }

    /// ARA 已授权的那个 take 在清单重建后必须保住授权媒体。
    ///
    /// 【为什么这条测试存在】清单重建从宿主元数据造 take，而宿主元数据按设计不带
    /// `source_path`；重建后 `normalize_takes()` 会把 active take 物化到扁平投影上。
    /// 若不把授权媒体搬过去，每个 ARA 片段都会掉进"等待宿主音频"的斜纹占位。
    #[test]
    fn an_authorized_take_keeps_its_media_through_inventory_rebuild() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(2);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let item_id = track.items[0].geometry.item_id.clone();
        let active_take = track.items[0].geometry.take_id.clone();
        let document = crate::render::document::DocumentSession::new(9876);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        // ARA 侧认领了该 item，并记下了授权那一刻的 active take GUID。
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(7, item_id.clone());
        document
            .authorized_takes
            .lock_or_recover()
            .insert(7, active_take.clone());
        // 时间线上已有该 clip（ARA 身份 + 授权媒体），但 take 身份还是 ARA 自己的命名。
        let mut timeline: hifishifter_kernel::state::TimelineState =
            serde_json::from_value(serde_json::json!({
                "tracks":[{"id":"ui-host-track","name":"T","order":0}],
                "bpm":120.,"project_sec":1.,
                "clips":[{"id":format!("ui-ara-item-{item_id}"),"track_id":"ui-host-track",
                    "name":"C","start_sec":0.,"length_sec":4.0/44100.,
                    "takes":[{"id":"ara-clip-1-take-1","source_path":"authorized-source",
                        "source_start_sec":0.,"source_end_sec":4.0/44100.}]}],
            }))
            .unwrap();
        document.present_host_inventory(&mut timeline, "ui-");
        let clip = &timeline.clips[0];
        assert_eq!(clip.takes.len(), 3, "宿主清单的三个 take 都要出现");
        assert_eq!(
            clip.source_path.as_deref(),
            Some("authorized-source"),
            "授权媒体必须活过清单重建"
        );
        let granted = clip
            .takes
            .iter()
            .find(|take| take.id.ends_with(&active_take))
            .expect("授权 take 必须在清单里");
        assert_eq!(granted.source_path.as_deref(), Some("authorized-source"));
        assert!(
            clip.takes
                .iter()
                .filter(|take| take.id != granted.id)
                .all(|take| take.source_path.is_none()),
            "非授权 take 必须保持无源"
        );

        // 用户切了 active take（记录还指向一个已经不存在的 take）→ 一个 take 都不许带上
        // 旧采样。宿主清单同时多出一个 take，确保走的是"重建"这条路径。
        let stale = timeline.clips[0].clone();
        fixture.enable_takes(3);
        let grown = host.ui_track(&|| true).unwrap();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(grown.guid.clone(), grown);
        document
            .authorized_takes
            .lock_or_recover()
            .insert(7, "{99999999-9999-9999-9999-999999999999}".into());
        let mut again = hifishifter_kernel::state::TimelineState {
            clips: vec![stale],
            ..Default::default()
        };
        document.present_host_inventory(&mut again, "ui-");
        assert_eq!(again.clips[0].takes.len(), 4, "重建必须跟上宿主");
        assert!(
            again.clips[0].source_path.is_none(),
            "active take 换过之后不得沿用旧授权媒体"
        );
        assert!(again.clips[0]
            .takes
            .iter()
            .all(|take| take.source_path.is_none()));
        document.close();
    }

    /// **T22：授权记录缺席不等于撤销授权。**
    ///
    /// 【为什么这是"重开工程后所有 Clip 都在等宿主音频"的回归】`authorized_takes` /
    /// `authorized_sources` 是"某一刻观察到的授权事实"，只有一个写者
    /// （`remap_and_log`），而它要求 `region_items` 与 `ui_tracks` 在同一刻都就绪。
    /// 重开工程时这个条件常常不成立（几何缓存被 `clear_renderers` 的 revision 推进
    /// 作废、`assignments` 还没重发），于是那张表被写成空的。
    ///
    /// 旧实现把"查不到记录"直接当成"未授权"：清单重建出来的 take 一个都不带
    /// `source_path`，`normalize_takes()` 再把扁平投影一起清掉 ⇒ **一次清单轮次剥掉
    /// 全部 clip 的源**。正确解释是"未知"：保留 clip 已有的媒体身份。
    ///
    /// 【与下面那条 take_switch 用例的分界】那边记录**存在**但匹配不上（宿主真的换了
    /// active take）⇒ 必须继续拦。判据是"这张表里有没有这个 key"，不是"匹配没匹配上"。
    #[test]
    fn media_is_not_withheld_when_the_authorization_record_is_missing() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(2);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let item_id = track.items[0].geometry.item_id.clone();
        let document = crate::render::document::DocumentSession::new(9876);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        // 该 item 已被某条活 region 认领 —— 但授权记录**一条都没有**（重开工程的形状）。
        document
            .regions
            .lock_or_recover()
            .insert(7, crate::ara::AraPlaybackRegion::default());
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(7, item_id.clone());
        assert!(document.authorized_takes.lock_or_recover().is_empty());

        let mut timeline: hifishifter_kernel::state::TimelineState =
            serde_json::from_value(serde_json::json!({
                "tracks":[{"id":"ui-host-track","name":"T","order":0}],
                "bpm":120.,"project_sec":1.,
                "clips":[{"id":format!("ui-ara-item-{item_id}"),"track_id":"ui-host-track",
                    "name":"C","start_sec":0.,"length_sec":4.0/44100.,
                    "takes":[{"id":"ara-clip-1-take-1","source_path":"authorized-source",
                        "source_start_sec":0.,"source_end_sec":4.0/44100.}]}],
            }))
            .unwrap();
        document.present_host_inventory(&mut timeline, "ui-");
        assert_eq!(
            timeline.clips[0].source_path.as_deref(),
            Some("authorized-source"),
            "记录缺席只说明这一刻观察不到，不说明宿主撤销了授权：\
             把它当成撤销会一次性剥掉全部 clip 的源（重开工程后全屏'等待宿主音频'）"
        );

        // 对照：记录**存在**但指向另一个 take ⇒ 仍然不许沿用旧采样。
        document
            .authorized_takes
            .lock_or_recover()
            .insert(7, "{00000000-0000-0000-0000-000000000000}".into());
        let mut again = hifishifter_kernel::state::TimelineState {
            clips: vec![timeline.clips[0].clone()],
            ..Default::default()
        };
        document.present_host_inventory(&mut again, "ui-");
        assert!(
            again.clips[0].source_path.is_none(),
            "记录存在却对不上 = 宿主真的换了 take，必须继续拦"
        );
        document.close();
    }

    /// 用户把 active take 换成**同一个文件**的另一个 take 时，授权媒体仍要挂得上。
    ///
    /// 【为什么这条测试存在】媒体嫁接此前只认 take GUID 相等。复制 take / 切换 active
    /// take 会让 GUID 变、内容不变 —— 于是明明有音频的片段显示占位。文件路径相同即证明
    /// "同一份已授权 PCM"，可以安全回退；路径不同（或无路径）时仍然"宁可不挂"。
    #[test]
    fn a_take_switch_to_the_same_file_keeps_the_authorized_media() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(2);
        fixture.enable_media();
        *fixture.source_file_name.borrow_mut() = Some("C:/media/same.wav".into());
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let item_id = track.items[0].geometry.item_id.clone();
        let document = crate::render::document::DocumentSession::new(9881);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        Arc::make_mut(
            &mut *document
                .region_items
                .lock_or_recover_ranked(crate::sync::LockRank::RegionItems),
        )
        .insert(7, item_id.clone());
        // GUID 对不上任何一个 take（模拟"切到了别的 take"），但文件路径对得上。
        document
            .authorized_takes
            .lock_or_recover()
            .insert(7, "{99999999-9999-9999-9999-999999999999}".into());
        document
            .authorized_sources
            .lock_or_recover()
            .insert(7, "C:/media/same.wav".into());

        let mut timeline: hifishifter_kernel::state::TimelineState =
            serde_json::from_value(serde_json::json!({
                "tracks":[{"id":"ui-host-track","name":"T","order":0}],
                "bpm":120.,"project_sec":1.,
                "clips":[{"id":format!("ui-ara-item-{item_id}"),"track_id":"ui-host-track",
                    "name":"C","start_sec":0.,"length_sec":4.0/44100.,
                    "takes":[{"id":"ara-clip-1-take-1","source_path":"authorized-source",
                        "source_start_sec":0.,"source_end_sec":4.0/44100.}]}],
            }))
            .unwrap();
        document.present_host_inventory(&mut timeline, "ui-");
        assert_eq!(
            timeline.clips[0].source_path.as_deref(),
            Some("authorized-source"),
            "同文件的 take 切换必须保住授权媒体（文件路径回退）"
        );

        // 路径对不上（宿主换成了另一个文件）→ 不许挂旧采样。
        document
            .authorized_sources
            .lock_or_recover()
            .insert(7, "C:/media/other.wav".into());
        let mut again = hifishifter_kernel::state::TimelineState {
            clips: vec![timeline.clips[0].clone()],
            ..Default::default()
        };
        document.present_host_inventory(&mut again, "ui-");
        assert!(
            again.clips[0]
                .takes
                .iter()
                .all(|take| take.source_path.is_none()),
            "文件不同时不得沿用旧授权媒体"
        );
        document.close();
    }

    /// 宿主改了 take 的声道模式后，**清单重建**必须把新值带到 clip 与 active take 上。
    ///
    /// 【为什么这条测试存在】用户报障："改了声道模式，插件里闪一下又变回旧值"。
    /// 根因是旧的"未变则早退"判据只比 active take id / take id 列表 / `loop_enabled`，
    /// **不含 `channel_mode`** —— 于是重建不发生，界面停在乐观更新的旧值上。现在
    /// `sync_host_takes` 无条件重建，这条测试钉住它不再回退。
    ///
    /// 关键：只测"改完立刻变"不算通过（那是乐观更新）；必须**再跑一次清单呈现**。
    #[test]
    fn a_channel_mode_change_survives_the_inventory_rebuild() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(1);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let document = crate::render::document::DocumentSession::new(9876);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        let mut timeline = hifishifter_kernel::state::TimelineState::default();
        timeline.tracks.clear();
        document.present_host_inventory(&mut timeline, "ui-");
        // fixture 的 take 声道模式是 2（见 `host_take_set_projects_every_take...`）。
        assert_eq!(timeline.clips[0].channel_mode, 2);

        // 宿主把声道模式改成 3，清单刷新（同一 item、同一 take、同一循环源）。
        fixture.set_value("I_CHANMODE", 3.);
        let refreshed = host.ui_track(&|| true).unwrap();
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(refreshed.guid.clone(), refreshed);
        document.present_host_inventory(&mut timeline, "ui-");
        assert_eq!(
            timeline.clips[0].channel_mode, 3,
            "声道模式必须跟着宿主走，不能停在旧值"
        );
        assert!(
            timeline.clips[0]
                .takes
                .iter()
                .all(|take| take.channel_mode == 3),
            "每个 take 都要拿到新的声道模式"
        );
        document.close();
    }

    /// **没有被任何 region 认领的 item 要说出"没有 region"，而不是别的 item 的故障。**
    ///
    /// 【为什么这是诚实性问题】现场（REAPER 52 item）里两条越界 region 的 item 被报成
    /// `unavailable/source_revoked` —— 那句话在界面上是"宿主暂时收回了样本访问"，
    /// 而真相是"这一条根本没有 ARA 区域"。两者的处置方向完全相反：一个要等一个 tick，
    /// 一个要去宿主里做一次编辑。
    #[test]
    fn an_unclaimed_item_reports_unclaimed() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).unwrap();
        let item_id = track.items[0].geometry.item_id.clone();
        let document = crate::render::document::DocumentSession::new(9881);
        Arc::make_mut(
            &mut *document
                .ui_tracks
                .lock_or_recover_ranked(crate::sync::LockRank::UiTracks),
        )
        .insert(track.guid.clone(), track);
        // 【刻意不写 region_items】这正是"这一轮没有任何 region 认领它"的形状。
        assert!(document.region_items_snapshot().is_empty());

        let mut payload = serde_json::json!({"clips": [
            {"id": format!("ui-ara-item-{item_id}"), "source_path": null}
        ]});
        document.decorate_host_media_locked(&mut payload, "ui-");
        assert_eq!(
            payload["clips"][0]["host_media"], "pending",
            "还在等就是还在等：不得升级成终态"
        );
        assert_eq!(
            payload["clips"][0]["host_media_reason"], "unclaimed",
            "原因码必须说「没有 region 认领」，而不是借用别人的源故障"
        );
        document.close();
    }

    /// **I11：任何一条轨道有被跳过的 item ⇒ 整轮不完整。**
    ///
    /// 【为什么钉聚合而不是逐条】`ui_scope` 的消费者（清单发布、几何绑定）只读这个布尔。
    /// 聚合规则错了（例如只看最后一条轨道），"少了一条 item"就又会冒充"用户删了一条"。
    #[test]
    fn a_scope_with_an_omitted_item_is_incomplete() {
        let fixture = super::super::MockHost::new();
        fixture.enable_takes(0);
        fixture.enable_media();
        let host = Arc::new(fixture.client());
        let mut track = host.ui_track(&|| true).unwrap();
        assert_eq!(track.omitted_items, 0, "前提：完整枚举");
        let complete = UiScope::from_tracks(vec![track.clone()], None);
        assert!(complete.complete);
        assert!(complete.reason.is_none());

        track.omitted_items = 2;
        let incomplete = UiScope::from_tracks(vec![track], None);
        assert!(!incomplete.complete, "有被跳过的 item ⇒ 整轮不可用");
        assert!(
            incomplete
                .reason
                .as_deref()
                .is_some_and(|reason| reason.contains('2')),
            "原因里必须带上数量：{:?}",
            incomplete.reason
        );
    }
}
