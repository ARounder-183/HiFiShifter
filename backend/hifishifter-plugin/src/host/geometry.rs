//! 真实take的只读宿主元数据；原生marker单位/坡度未验收，不作为kernel渲染坐标。

/// 两个宿主/ARA 浮点量是否相容。
///
/// 【为什么全局只有这一份】此前绑定用 `1e-7 + 8ε·max`（`render/extension.rs`），
/// 而分割规划、写回前置检查、剪贴板各写各的 `1e-6`。两者不对称会造出"规划接受、
/// 绑定拒绝"（或反过来）的窗口 —— 用户表现为"分割/拖动偶尔报 host clip changed"。
/// 现在绑定、规划、写回、剪贴板共用这一个判据。
///
/// 【为什么是相对容差而不是纯绝对】`Clip::playback_rate` 在 kernel 里是 f32，写回
/// 前置检查拿它与 REAPER 的 f64 `D_PLAYRATE` 比 —— f32 往返本身就有 ~1e-7 相对误差。
/// 纯绝对阈值会把这种正常舍入判成"宿主变了"。相对项吸收它，绝对项兜住接近 0 的量。
///
/// 【实现在内核】几何分类器（`hifishifter_kernel::editor::param_geometry`）用的是
/// 同一条判据 —— 它判的是"这一次宿主编辑算不算一次移动/拉伸"，与写回前置检查判的是
/// 同一件事。两份阈值会让"分类说没动、写回说动了"（或反过来）成为可能，所以这里
/// 只做转调，阈值只有 `hifishifter_kernel::host_value::compatible` 一处。
pub(crate) fn host_value_compatible(a: f64, b: f64) -> bool {
    hifishifter_kernel::host_value::compatible(a, b)
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HostStretchMarker {
    pub item_position_raw: f64,
    pub source_position_raw: f64,
    pub slope_raw: f64,
}

/// 普通fade仍由宿主负责；legacy shape/dir与7.81两个新参数分别忠实保留。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HostClipGeometry {
    pub item_id: String,
    pub take_id: String,
    pub start_sec: f64,
    pub source_start_sec: f64,
    pub duration_sec: f64,
    /// item秒域吸附偏移，仅用于原GUI几何回流，不参与源PCM和音频渲染。
    pub snap_offset_sec: f64,
    pub playback_rate: f64,
    /// 宿主 `D_PLAYRATE` 的**原始带符号**读数。
    ///
    /// 【为什么保留符号，而不是像 `playback_rate` 那样取幅值】REAPER 用**两种**
    /// 方式表达倒放：负速率、或 `SECTION` 的 `MODE` 反向位（宿主自己写 `MODE 3`）。
    /// 独立 App 的方向判据是 `play_rate < 0 || section_mode_reversed`（两个来源都要）；插件此前把符号
    /// `.abs()` 掉、只认方向位，于是"只用负速率表达倒放"的 take 被**静默按正放
    /// 渲染** —— 输出错的音频，而不是报错。
    ///
    /// `playback_rate` 仍是幅值：窗口宽度、缓存键这些"与方向无关"的消费者继续用它。
    pub play_rate_signed: f64,
    /// 宿主报告的**方向**（`PCM_Source_GetSectionInfo` 的 revOut **或** 负速率）。
    pub reversed: bool,
    /// `PCM_Source_GetSectionInfo` 给出的 SECTION 边界（`offset` / `length`）。
    ///
    /// 【为什么必须收回它】此前这两个出参被声明、被传给宿主、然后**被丢弃**。
    /// 它们是"这个 take 的可寻址源区间"，正是共享解算
    /// （`hifishifter_kernel::take_geometry`）判定镜像轴所需的输入。丢弃之后插件
    /// 只能按媒体全长猜轴，遇到显式建过 SECTION 边界的工程就会算错。
    /// 读不出来（API 缺失 / 非 section 块 / 长度非法）时为 `None`。
    pub section: Option<hifishifter_kernel::take_geometry::SourceSection>,
    pub preserve_pitch: bool,
    pub channel_mode: i32,
    pub take_pitch: f64,
    pub item_timebase: i32,
    pub auto_stretch: bool,
    /// 宿主B_MUTE包含item solo覆盖；用于有效播放状态，不等同原始mute开关。
    pub muted: bool,
    /// 宿主item音量仅用于GUI/原生写口；避免在ARA源PCM上再烘焙一次宿主增益。
    pub item_gain: f64,
    /// REAPER item I_GROUPID，0表示未编组；不等同HFS私有groupId字符串。
    pub group_id: i32,
    /// 原样保留take音量及负号极性，GUI改item音量不改此值。
    pub take_gain: f64,
    pub markers: Vec<HostStretchMarker>,
    pub fade_in_sec: f64,
    pub fade_out_sec: f64,
    pub fade_in_shape: f64,
    pub fade_out_shape: f64,
    pub fade_in_dir: f64,
    pub fade_out_dir: f64,
    pub fade_in_dir_new: f64,
    pub fade_out_dir_new: f64,
    pub fade_in_dir2_new: f64,
    pub fade_out_dir2_new: f64,
    /// 官方版本决定轴语义；版本无法读取时不把旧shape假报成7.81曲线。
    pub fade_axes_v2: Option<bool>,
    /// **插件模型**的自动交叉淡化长度（秒）。
    ///
    /// 【权威归属】淡变只有一个权威 —— 插件。宿主那两个 `*_AUTO` 字段是
    /// **派生值**：REAPER 会按工程级 auto-crossfade 在 `D_POSITION` 落下的那一刻
    /// 自己写上它，而插件随后才用自己的算法写回。把宿主那份镜像进模型，就会出现
    /// "关掉自动交叉淡化后包络先闪一下再变回去"（两个权威同时存在）。
    ///
    /// 读取时：本会话里插件**写过**这条 item ⇒ 用插件记下的值（`NativeHost::auto_fade_intent`）；
    /// 没写过（冷加载）⇒ 用宿主值播种，不丢工程里已有的交叉淡化。
    pub auto_fade_in_sec: f64,
    pub auto_fade_out_sec: f64,
    /// 宿主 `D_FADEINLEN_AUTO` 的**镜像读数**：只进诊断与漂移比较，绝不进模型。
    ///
    /// 【为什么必须单独留一格】"宿主和模型不一致"本身是有用的事实（用户可能真在
    /// REAPER 里拖过），但它**不是**用户意图 —— 见上面那条注释。分开存之后，自愈
    /// （下一次写入把两侧 auto 一起写回）才有判据可用。
    pub auto_fade_in_sec_host: f64,
    pub auto_fade_out_sec_host: f64,
    /// 宿主 item 的 `B_LOOPSRC`（"循环源"）。
    ///
    /// 【为什么是 item 级】REAPER 的循环源是 **item** 属性（官方头文件里
    /// `B_LOOPSRC` 列在 `GetMediaItemInfo_Value` 的属性表中），与 RPP 的 `LOOP` 行同源 ——
    /// 不是 take 属性。内核的 `Clip.loop_enabled` 语义（对**整份媒体**取模回绕）与它一致，
    /// 而插件物化的 PCM 是完整源，所以这条读出来可以直接交给内核，无需改渲染路径。
    ///
    /// 【为什么读不出来时给 false 而不是 Option】与 `reversed` 同一纪律：读不到就是
    /// 安全默认（不循环 / 正放）。回绕是加法性的，关掉它只是少绕一圈，不会把内容指向
    /// 别处；方向读不到时按正放渲染，与 `loop_enabled` 一样是"不阻断渲染"的降级。
    pub loop_source: bool,
    /// take 源文件路径（`GetMediaSourceFileName`）；读不出来为 `None`。
    ///
    /// 【用途】媒体嫁接的回退身份：用户把 active take 换成**同一个文件**的另一个 take
    /// （复制 take、切换 active take）时，GUID 对不上但文件相同 —— 同一份已授权 PCM，
    /// 可以安全地把授权媒体挂上去，而不是让明明有音频的片段显示占位。
    pub source_file_name: Option<String>,
    /// 这份 take 的源**总时长**（秒，`GetMediaSourceLength`）；读不出来为 `None`。
    ///
    /// 【为什么清单层要自己拿它】内核有两件事离不开它，而此前插件只能向 ARA 借：
    /// 倒放的**镜像轴**与循环源的**回绕周期**。ARA 那份读数要求 region 已经认领到这个
    /// item —— 而"宿主刚把 item 拖出 region 的几何范围"是常态，于是那一刻倒放窗口复原
    /// 不出来、循环周期退化成 clip 自身长度（= 完全不循环、后半段静音，真机上实测到过）。
    /// 宿主自己的读数没有这个前提。
    pub source_length_sec: Option<f64>,
}

/// 此key来自唯一真实assignment；GUID不是用来搜索/猜测ARA对应关系的。
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BoundHostGeometry {
    pub region_key: u64,
    pub geometry: HostClipGeometry,
}

/// ARA **不提供**、但会改变渲染结果的宿主事实快照（`ara::mapping::LOST_FIELDS`
/// 的渲染相关子集）。
///
/// 【为什么单独一层，而不是塞进 `HostClipGeometry`】几何是**逐 region 绑定**的、
/// 偏 UI 的；这一组是**逐 item** 的、纯渲染输入。混在一起会让"UI 几何变了"与
/// "渲染输入变了"两个语义互相污染 —— 而"宿主改了方向，插件不重渲染"这个报障，
/// 根因正是 `render_epoch` 只跟着**淡变长度**走，方向/循环源/声道模式没有写者。
///
/// 【为什么按 item GUID】与 `project_host_take_facts_locked` 同一身份口径：clip id
/// 形如 `ara-item-{guid}`，item 是宿主清单里的最小单位，且对尚未被 ARA 认领的 item
/// 也成立。
///
/// 【用途】任何一项变化都推进 `DocumentSession::render_epoch`，于是
/// `PreparedVersion`（渲染缓存键）与工作区投影指纹同时失效 —— 这是"宿主改了、
/// 插件立刻重渲染"的**唯一**通路，不再依赖某一处记得手动 bump。
#[derive(Clone, Default, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct RenderFacts {
    pub items: std::collections::BTreeMap<String, RenderItemFacts>,
}

/// 单个 item 的渲染相关宿主事实。
///
/// 【为什么分成两来源】前三个字段（`reversed` / `loop_enabled` / `channel_mode`）是
/// **ARA 表达不到、只有原生扩展能给出**的宿主事实；后三个（`timestretch` /
/// `content_fade_head` / `content_fade_tail`）恰好相反 —— **ARA region 自己就有**。
/// 把两者放进同一个结构，是因为它们的作用相同（都会改变渲染结果、都必须推进
/// `render_epoch`），而不是因为它们来自同一个 API。任何"ARA 能给出"的渲染输入都应在
/// 这里登记，避免又出现"某一处忘了手动 bump"的缺口。
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct RenderItemFacts {
    /// 方向（`PCM_Source_GetSectionInfo` 的 revOut）；读不到即正放。**仅原生扩展**。
    pub reversed: bool,
    /// 循环源（`B_LOOPSRC`，item 级）。**仅原生扩展**。
    pub loop_enabled: bool,
    /// 声道模式（`I_CHANMODE`）。**仅原生扩展**。
    pub channel_mode: i32,
    /// 宿主是否真的启用了时间拉伸（`ARAPlaybackRegion::isTimestretchEnabled`）。**ARA**。
    pub timestretch: bool,
    /// 区间头部是否有基于内容的淡化。**ARA**。
    pub content_fade_head: bool,
    /// 区间尾部是否有基于内容的淡化。**ARA**。
    pub content_fade_tail: bool,
}

impl RenderFacts {
    /// 从 (item id, facts) 对整表构造 —— **只给用例夹用**。
    ///
    /// 【为什么带 `#[cfg(test)]`】生产路径必须走 [`Self::merge_native_fields`] /
    /// [`Self::merge_ara_fields`]：那两条是「两个写者共享同一张表」的唯一正确写法，
    /// 而整表构造正是它们的反例。留着它只是免得用例为了造一个「上一轮」再重复实现
    /// 一遍合并语义。
    #[cfg(test)]
    pub(crate) fn from_items<I>(items: I) -> Self
    where
        I: IntoIterator<Item = (String, RenderItemFacts)>,
    {
        Self {
            items: items.into_iter().collect(),
        }
    }

    /// 只更新**原生扩展能给出的三项**（方向 / 循环源 / 声道模式）。
    ///
    /// # 为什么不是「整条目替换」
    ///
    /// 同一份文档上可能有两个写者：带原生扩展的编辑实例给出这三项（ARA 表达不到，见
    /// `RenderItemFacts` 的两来源说明），而没有原生适配器的播放实例只能给出 ARA 那三项。
    /// 整条目替换会让两个写者**交替把对方的真值刷成默认值** ⇒ 事实在 `loops=1`（真值）
    /// 与 `loops=0`（默认值）之间逐轮翻转 ⇒ 每轮都判定「渲染事实变了」⇒ 推进
    /// `render_epoch` ⇒ 扇出全部实例重渲。现场 136 秒内 1 420 次 mixdown、15 742 行日志
    /// 就是这条正反馈（一份**没有人操作**的工程）。
    ///
    /// # `drop_missing` 的语义
    ///
    /// 两个写者的**键空间**并不总是同一个：原生分支用宿主 item 身份，ARA-only 分支在
    /// 没有 item 清单时只能用 `ara-region-{key}`。让一方按「本轮我没看见就删」去清另一
    /// 方的键，等于把「共享键空间」与「独占键空间」混成一种。`drop_missing` 因此是
    /// **这一轮该写者拥有的完整键集**：给了就按它收敛，`None` 表示「只 upsert，不删」。
    pub(crate) fn merge_native_fields<I>(
        &mut self,
        incoming: I,
        drop_missing: Option<&std::collections::BTreeSet<String>>,
    ) -> bool
    where
        I: IntoIterator<Item = (String, bool, bool, i32)>,
    {
        let mut changed = false;
        for (identity, reversed, loop_enabled, channel_mode) in incoming {
            let entry = self.items.entry(identity).or_default();
            if entry.reversed != reversed
                || entry.loop_enabled != loop_enabled
                || entry.channel_mode != channel_mode
            {
                entry.reversed = reversed;
                entry.loop_enabled = loop_enabled;
                entry.channel_mode = channel_mode;
                changed = true;
            }
        }
        if let Some(owned) = drop_missing {
            changed |= self.retain_owned(owned);
        }
        changed
    }

    /// 只更新**ARA 能给出的三项**（时间拉伸 / 头尾内容淡化），其余字段保持上一轮的值。
    ///
    /// 【为什么需要一条专门的合并】理由与 [`Self::merge_native_fields`] 完全对称：
    /// 用整条目替换会把原生字段刷成默认值，两个写者就此互相点燃。
    pub(crate) fn merge_ara_fields<I>(
        &mut self,
        incoming: I,
        drop_missing: Option<&std::collections::BTreeSet<String>>,
    ) -> bool
    where
        I: IntoIterator<Item = (String, bool, bool, bool)>,
    {
        let mut changed = false;
        for (identity, timestretch, head, tail) in incoming {
            let entry = self.items.entry(identity).or_default();
            if entry.timestretch != timestretch
                || entry.content_fade_head != head
                || entry.content_fade_tail != tail
            {
                entry.timestretch = timestretch;
                entry.content_fade_head = head;
                entry.content_fade_tail = tail;
                changed = true;
            }
        }
        if let Some(owned) = drop_missing {
            changed |= self.retain_owned(owned);
        }
        changed
    }

    /// 按显式键集收敛：不属于本写者键空间的条目被删除（删除本身算一次变化）。
    fn retain_owned(&mut self, owned: &std::collections::BTreeSet<String>) -> bool {
        let before = self.items.len();
        self.items.retain(|identity, _| owned.contains(identity));
        self.items.len() != before
    }
}
/// 宿主清单里的一行 → 装配器认得的 item 行。
///
/// 【为什么这一层是纯翻译、不含判断】装配（"有哪些 clip"）与清单（"宿主里有什么"）
/// 是两件事。把"读宿主"与"决定画什么"焊在一起，正是"同一个 item 被画成两条 clip"
/// 的成因：两条路径各自对同一份宿主读数做了一次解释。这里只做形状转换，任何取舍都
/// 归装配器（`hifishifter_kernel::editor::assembly`）。
///
/// 【为什么没有 take 时也要造一条】宿主没有 take 枚举接口时 `UiItem::geometry` 仍是
/// **本实例写入的那条 take 的权威几何**（见该结构的说明）。空 take 列表会让装配器拿不到
/// 源窗口，于是这条 clip 会显示成"偏移待定"——而它明明有几何。
pub(crate) fn item_row_from_host(
    item: &crate::host::UiItem,
    track_id: &str,
) -> hifishifter_kernel::editor::assembly::ItemRow {
    use hifishifter_kernel::editor::assembly::{ItemRow, TakeRow};
    use hifishifter_kernel::take_geometry::TakeGeometry;
    let take_of =
        |geometry: &HostClipGeometry,
         name: &str,
         active: bool,
         reversed: bool,
         midi_take: Option<hifishifter_kernel::midi_take::MidiTakeData>| TakeRow {
            id: geometry.take_id.clone(),
            name: name.to_string(),
            active,
            geometry: TakeGeometry {
                start_offset_sec: geometry.source_start_sec,
                item_length_sec: geometry.duration_sec,
                play_rate_signed: geometry.play_rate_signed,
                // 【宿主自己报的源总长优先】它来自 `GetMediaSourceLength`，不依赖 ARA
                // 是否已经认领到这个 item —— 于是"宿主刚把 item 拖出 region 的几何范围"
                // 那一刻，倒放的镜像轴与循环的回绕周期仍然是已知的（真机上观测到过
                // `ara.loop-period-unknown`：那一条 clip 因此完全不循环、后半段静音）。
                // 读不到才留 `None`，由装配器在"挂过一次 region"之后按 ARA 侧补齐（见
                // `DocumentSession::rebuild_timeline_locked`）。
                media_duration_sec: geometry.source_length_sec,
                section: geometry.section,
                reversed: Some(reversed),
                loop_enabled: geometry.loop_source,
            },
            channel_mode: geometry.channel_mode,
            midi_take,
        };
    let mut takes: Vec<TakeRow> = item
        .takes
        .iter()
        .map(|take| {
            take_of(
                &take.geometry,
                &take.name,
                take.active,
                take.reversed,
                take.midi.as_ref().map(|snapshot| snapshot.data.clone()),
            )
        })
        .collect();
    // 【本实例绑定的那条 take 优先】轨道 FX 下 `bound_take` 是 `None`，行为与改动前
    // 完全一致（取宿主选中的 active take）。take FX 下它指向 `parent(2)` 那条 ——
    // 而 clip 的 `active_take_id` / 循环周期 / 扁平投影都描述"本实例渲染的那条 take"，
    // 取 active 会把它们指到**另一条** take 上（多 take item 上这正是"转换成功了但音高
    // 落在别的 take"的另一半成因）。
    let bound_take = item.bound_take.as_deref().and_then(|guid| {
        item.takes
            .iter()
            .position(|take| take.geometry.take_id == guid)
    });
    let active_take = bound_take.or_else(|| item.takes.iter().position(|take| take.active));
    if takes.is_empty() {
        takes.push(take_of(
            &item.geometry,
            &item.name,
            true,
            item.geometry.reversed,
            None,
        ));
    }
    ItemRow {
        guid: item.geometry.item_id.clone(),
        track_id: track_id.to_string(),
        name: item.name.clone(),
        start_sec: item.geometry.start_sec,
        length_sec: item.geometry.duration_sec,
        takes,
        active_take: active_take.unwrap_or(0),
        loop_source: item.geometry.loop_source,
        muted: item.geometry.muted,
        gain: item.geometry.item_gain,
    }
}

#[cfg(test)]
mod tests {
    use super::host_value_compatible;
    use super::{RenderFacts, RenderItemFacts};

    /// **不变量：两个写者不得互相把对方的字段刷成默认值。**
    ///
    /// 【为什么钉这条】`render_facts` 有两个写者：原生扩展的实例给出方向 / 循环源 /
    /// 声道模式，没有原生适配器的实例只能给出 ARA 那三项（时间拉伸 / 头尾淡化）。
    /// 旧实现是**整表替换**，于是两者交替把对方的真值刷成默认值 ⇒ 每一轮都
    /// `facts_changed == true` ⇒ 推进 `render_epoch` ⇒ 扇出全部实例重渲。现场就是
    /// 这样把一份没有人操作的空闲工程烧成 4–30 Hz 的持续重算。
    ///
    /// 判据三条：原生字段在 ARA 写入之后仍在；ARA 字段真的更新了；**第二轮**同样的
    /// 写入不再算作变化（收敛，而不是每轮都报「变了」）。
    #[test]
    fn the_two_fact_writers_cannot_flip_each_others_fields() {
        let mut facts = RenderFacts::default();
        // 原生写者：循环源开、声道模式 2。
        assert!(facts.merge_native_fields([("item-A".to_string(), false, true, 2)], None));
        // ARA 写者：同一条 item 上开时间拉伸。
        assert!(facts.merge_ara_fields([("item-A".to_string(), true, false, false)], None));
        let entry = *facts.items.get("item-A").expect("同一个身份只能有一条");
        assert!(
            entry.loop_enabled && entry.channel_mode == 2,
            "ARA 写者不得把原生字段刷成默认值，得到 {entry:?}"
        );
        assert!(entry.timestretch, "ARA 自己的字段必须照实更新");
        assert_eq!(facts.items.len(), 1, "不许出现并行的第二份身份");
        // 收敛：同样的两轮写入再来一次，都不该再报「变了」。
        assert!(!facts.merge_native_fields([("item-A".to_string(), false, true, 2)], None));
        assert!(!facts.merge_ara_fields([("item-A".to_string(), true, false, false)], None));
    }

    /// **不变量：显式删除集只收敛到本写者拥有的键空间。**
    #[test]
    fn an_owned_key_set_removes_only_the_identities_it_covers() {
        let mut facts = RenderFacts::default();
        facts.merge_native_fields(
            [
                ("item-A".to_string(), false, false, 0),
                ("item-B".to_string(), false, false, 0),
            ],
            None,
        );
        let owned: std::collections::BTreeSet<String> = ["item-A".to_string()].into();
        assert!(
            facts.merge_native_fields([("item-A".to_string(), false, false, 0)], Some(&owned)),
            "item-B 消失必须算作变化"
        );
        assert_eq!(facts.items.len(), 1);
        assert!(facts.items.contains_key("item-A"));
    }
    /// 两个来源的字段都必须参与相等判定 —— 否则"宿主改了内容淡化/时间拉伸"不会推进
    /// `render_epoch`，波形更新而声音不变（`RenderFacts` 存在的唯一理由）。
    #[test]
    fn both_native_and_ara_facts_participate_in_the_equality() {
        let base = RenderItemFacts {
            reversed: false,
            loop_enabled: false,
            channel_mode: 0,
            timestretch: false,
            content_fade_head: false,
            content_fade_tail: false,
        };
        let with = |f: fn(&mut RenderItemFacts)| {
            let mut v = base;
            f(&mut v);
            RenderFacts::from_items([("item-1".to_string(), v)])
        };
        let reference = RenderFacts::from_items([("item-1".to_string(), base)]);
        for mutate in [
            (|f: &mut RenderItemFacts| f.reversed = true) as fn(&mut RenderItemFacts),
            |f: &mut RenderItemFacts| f.loop_enabled = true,
            |f: &mut RenderItemFacts| f.channel_mode = 4,
            |f: &mut RenderItemFacts| f.timestretch = true,
            |f: &mut RenderItemFacts| f.content_fade_head = true,
            |f: &mut RenderItemFacts| f.content_fade_tail = true,
        ] {
            assert_ne!(
                with(mutate),
                reference,
                "每一项渲染事实变化都必须改变指纹，否则不会触发重渲染"
            );
        }
    }

    #[test]
    fn identical_values_are_compatible() {
        assert!(host_value_compatible(0.0, 0.0));
        assert!(host_value_compatible(4.0, 4.0));
        assert!(host_value_compatible(-1.25, -1.25));
    }

    #[test]
    fn f32_round_trip_of_playback_rate_stays_compatible() {
        // `Clip::playback_rate` 是 f32，写回前置检查拿它与 REAPER 的 f64 `D_PLAYRATE`
        // 比 —— f32 往返本身就有 ~1e-7 相对误差。这一档**必须**判为相容，否则用户
        // 每改一次速率都会撞 "host clip changed before GUI commit"。
        for rate in [0.25_f32, 0.5, 1.0, 1.5, 2.0, 4.0] {
            let projected = rate as f64;
            let host = (rate as f64) * (1.0 + 1e-7);
            assert!(
                host_value_compatible(projected, host),
                "f32 round-trip of {rate} must stay compatible"
            );
        }
    }

    #[test]
    fn a_real_geometry_change_is_rejected() {
        // 1e-4 秒在 44.1k 上约 4 个采样点，是真实的移动，不是舍入。
        assert!(!host_value_compatible(0.0, 1e-4));
        assert!(!host_value_compatible(1.0, 1.001));
        assert!(!host_value_compatible(48000.0, 48000.5));
    }

    #[test]
    fn absolute_floor_covers_values_near_zero() {
        // 接近 0 的量没有相对项可用，由 1e-6 的绝对项兜底。
        assert!(host_value_compatible(0.0, 5e-7));
        assert!(!host_value_compatible(0.0, 2e-6));
    }

    #[test]
    fn non_finite_values_are_never_compatible() {
        assert!(!host_value_compatible(f64::NAN, f64::NAN));
        assert!(!host_value_compatible(f64::INFINITY, f64::INFINITY));
        assert!(!host_value_compatible(0.0, f64::NAN));
        assert!(!host_value_compatible(f64::INFINITY, 1.0));
    }
}
