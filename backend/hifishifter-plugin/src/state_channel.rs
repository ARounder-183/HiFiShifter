//! 插件侧编辑状态；客户端只能提交参数，宿主的clip几何始终权威。
use hifishifter_kernel::editor::param_authority::{
    compose_root_view, ParamAuthority, RootBaseline,
};
use hifishifter_kernel::state::{TimelineState, Track, TrackParamsState};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// 会话轨道键只用于live关联；值完全来自宿主的modification/source persistentID。
pub type TrackBindings = BTreeMap<String, Vec<(String, String)>>;

/// 控制器通道"owner 尚不可用"时的**空状态载荷**。
///
/// 【为什么是一个共享函数而不是外壳自建】VST3 的编辑控制器在 owner 缺失时回退到
/// "编码一份空 [`EditState`]"。让壳去构造 [`EditState`] 意味着把整个状态模型
/// （权威表 / 轨道 / 绑定 / fade…）提升成壳可见的 API —— 那是一大片纯属实现细节的
/// 面。壳只需要"一份合法的空载荷"，不需要知道它是怎么造出来的。
/// 当前存档格式版本（`EditState::encode` 写进 `version` 字段的那个值）。
///
/// 【为什么是模块级别名】外壳的测试要核对存档字节里的版本号，而 [`EditState`]
/// 本身保持私有（壳不需要认识整个状态模型）；这一个数字是**线格式契约**，可以公开。
pub const STATE_VERSION: u64 = EditState::STATE_VERSION;

pub fn empty_state_payload() -> Vec<u8> {
    EditState::default().encode().unwrap_or_else(|error| {
        log::warn!("[state] empty state payload failed to encode: {error}");
        Vec::new()
    })
}

/// 插件自有、宿主表达不到的**逐片段**属性。
///
/// 【为什么需要独立存储】clip 颜色与共振峰变形在宿主里没有对应概念（宿主只报告几何与
/// 媒体），而 `session.timeline` 每次 `ensure_loaded` 都会被整体替换。只有落在"有权威
/// 来源、且在共同投影入口重新播种"的地方，才不会被下一次重建冲掉 —— 这正是 `fades`
/// 用同一手法解决的同一个问题（见 [`EditState::fades`] 与 [`EditState::apply`]）。
///
/// 【键为什么是 clip id】`apply` 收到的时间线里 clip id 形如 `ara-item-{item GUID}`，
/// 即宿主的稳定 item 身份；与 `fades` 的键口径一致，冷重建后仍能对上。
#[derive(Default, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClipLocalState {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    /// 共振峰变形是**渲染输入**（内核 DSP 读它），所以必须随片段一起播种，
    /// 否则重新加载后声音会退回未变形的版本。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formant_morph: Option<hifishifter_kernel::state::ClipFormantMorph>,
    // ── 本地片段（LocalAudio / LocalMidi）可写的状态；宿主片段不使用这些字段。 ──
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muted: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub take_gain: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_gain: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_in_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_out_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_in_shape: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_out_shape: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_in_dir: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_out_dir: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_in_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fade_out_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_id: Option<String>,
}

/// MIDI 角色 / 试听设置的键：JSON map 的 key 必须可序列化为字符串，
/// 用不会出现在 id 里的单元分隔符把 clip/take 身份拼起来。
///
/// 【为什么必须剥掉 GUI 命名空间】同一份设置会被**两个 id 空间**读到：
///
///   * 写入口是编辑器时间线（`EditorSession::timeline`）：clip id 与 take id 都带
///     `hfs-ui-{pid}-{n}-` 前缀（见 `sync_host_takes` 与 `EditorSession::rewrite_ids`）；
///   * 读入口是文档时间线（`DocumentSession::workspace_timeline_locked`）：两者都是
///     宿主裸身份。
///
/// 键一旦按写入侧的形状存下来，读入口就永远查不到 —— 表现是"把 MIDI Take 转成音高
/// 参考，下一次宿主刷新又变回 MIDI Take"。这不是缓存问题，是**两个键空间**。
/// 归一化放在唯一的键构造函数里，两个读者就不可能再各说一套。
pub(crate) fn midi_take_key(clip_id: &str, take_id: &str) -> String {
    let clip = crate::editor::capture_edits::strip_session_namespace(clip_id);
    let take = crate::editor::capture_edits::strip_session_namespace(take_id);
    format!("{clip}\u{001f}{take}")
}

/// 片段级音高来源默认值（键里没有 take 段）。
///
/// 【为什么需要第二把键】新建宿主 MIDI item 的那一刻**还不知道**它的 take GUID
/// （`CreateNewMIDIItemInProj` 只返回 item），而"导入为音高来源"这个决定必须在
/// 那时记下来 —— 否则下一次清单刷新用宿主快照覆盖 `midi_take` 时，
/// `read_midi_take` 的默认值（不是来源）会把用户的决定抹掉。片段级键表达
/// "这条 clip 的 active take 默认是不是来源"；take 级键（[`midi_take_key`]）表达
/// "用户显式改过的那一条"，后者优先。
pub(crate) fn midi_clip_pitch_source_key(clip_id: &str) -> String {
    crate::editor::capture_edits::strip_session_namespace(clip_id).to_owned()
}

/// 把任意键归一到宿主裸身份（片段级键与 take 级键共用一条规则）。
fn normalize_midi_key(key: &str) -> String {
    match key.split_once('\u{001f}') {
        Some((clip, take)) => midi_take_key(clip, take),
        None => midi_clip_pitch_source_key(key),
    }
}

/// 旧选项 → 新来源规则（`Channel(n)` ⇒ 掩码只有第 n 位）。
pub(crate) fn legacy_pitch_source_options(
    options: Option<hifishifter_kernel::midi_take::LegacyPitchReferenceOptions>,
) -> hifishifter_kernel::midi_take::PitchSourceOptions {
    use hifishifter_kernel::midi_take::{
        MidiFlattenMode, MidiFlattenModeLegacy, PitchSourceOptions,
    };
    let Some(options) = options else {
        return PitchSourceOptions::default();
    };
    PitchSourceOptions {
        channels: match options.flatten {
            MidiFlattenModeLegacy::Channel(n) => 1u16 << n.min(15),
            _ => hifishifter_kernel::midi_take::default_pitch_source_channels(),
        },
        flatten: match options.flatten {
            MidiFlattenModeLegacy::Lowest => MidiFlattenMode::Lowest,
            _ => MidiFlattenMode::Highest,
        },
        fill_gaps: options.fill_gaps,
    }
}

#[derive(Default, Clone, Serialize, Deserialize)]
pub struct EditState {
    pub revision: u64,
    /// **唯一用户编辑权威**：项目时间的稀疏 run，不存显示数组、不存默认值。
    #[serde(default)]
    pub authority: ParamAuthority,
    /// 兼容旧存档/旧测试的显示缓存；运行时任何读路径都不得把它当编辑真相。
    #[serde(default)]
    pub params: BTreeMap<String, TrackParamsState>,
    pub tracks: Vec<Track>,
    #[serde(default)]
    pub bindings: TrackBindings,
    /// REAPER稳定item GUID对应的HFS自有形状；不写回宿主shape/c/S字段。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fades: BTreeMap<String, crate::fade::FadeStyle>,
    /// 插件自有、宿主表达不到的逐片段属性（颜色 / 共振峰变形）。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub clip_local: BTreeMap<String, ClipLocalState>,
    /// 插件自管的 Tempo Map（文档级）。
    ///
    /// 【什么时候有值】TempoAuthority 是 PluginOwned（宿主没有完整 tempo map）时，
    /// 用户在插件里编辑的 BPM / 拍号 / 音阶变化点存在这里。宿主有 map 时这里是
    /// `None` —— 宿主权威，插件不存第二份真相。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tempo_map: Option<Vec<hifishifter_kernel::state::TempoPointData>>,
    /// 插件自有时间线（ARA 本地 MIDI / 本地轨）；不参与宿主 bindings 过滤。
    #[serde(
        default,
        skip_serializing_if = "crate::editor::local_timeline::LocalTimeline::is_empty"
    )]
    pub local_timeline: crate::editor::local_timeline::LocalTimeline,
    /// 插件自有、宿主表达不到的音节分析缓存。
    ///
    /// 键必须同时含 Clip 与 Take 身份：ARA 的 clip 会在每次 `ensure_loaded` 中
    /// 按宿主几何重建，只有跨重建稳定的 id 才能校核。值仍是内核的
    /// `TakeSyllableAnalysis`，因此算法版本 / 源文件摘要的失效判断只有一份。
    #[serde(
        default,
        with = "take_syllable_map",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub take_syllables:
        BTreeMap<TakeSyllableKey, hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis>,
    /// 插件私有的**音高来源**（宿主只提供音符，不提供“这条 take 是不是参考”）。
    ///
    /// 【为什么值是 Option】键的**存在**表示“用户决定过”，值表示“决定成什么”：
    /// `Some(options)` = 作为来源，`None` = 不是来源。缺失 = 从未决定（保留导入时
    /// 的默认），这样“宿主读回来的 take”不会被一张空表静默改掉。
    ///
    /// 【为什么必须持久化】宿主只保存音符，不保存“用哪条通道当参考”。不存这一份，
    /// 用户选完通道 3 之后下一次刷新就回到全部通道。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub midi_pitch_sources: BTreeMap<String, hifishifter_kernel::midi_take::PitchSourceState>,
    /// 旧存档：MIDI 角色表。读到就折算进 `midi_pitch_sources`，随后清空。
    #[serde(default, skip_serializing, rename = "midi_roles")]
    pub legacy_midi_roles: BTreeMap<String, hifishifter_kernel::midi_take::MidiTakeRole>,
    /// 旧存档：音高参考选项表。只在角色是参考时读。
    #[serde(default, skip_serializing, rename = "midi_pitch_references")]
    pub legacy_midi_pitch_references:
        BTreeMap<String, hifishifter_kernel::midi_take::LegacyPitchReferenceOptions>,
    /// 插件私有的 MIDI 试听设置。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub midi_previews: BTreeMap<String, hifishifter_kernel::midi_take::MidiPreviewSettings>,
    /// 参数块的唯一用户编辑权威：root → Take 源域编辑集。
    ///
    /// 【为什么独立于音频权威】块是离散分段，曲线是连续函数；宿主重建不能把
    /// 用户的块编辑变成曲线 run 的一部分。视图不存这里，恢复后重新 compose。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub param_block_edits: BTreeMap<String, hifishifter_kernel::param_blocks::ParamBlockEditSet>,
    /// 跨组件共享的插件私有参数分组；GUID关系不参与REAPER folder或音频路由。
    #[serde(
        default,
        skip_serializing_if = "crate::editor::private_groups::TrackGroups::is_empty"
    )]
    pub groups: crate::editor::private_groups::TrackGroups,
    /// 组件恢复时延迟到完整ARA图ready后再关联，禁止逐对象创建时误套新序号。
    #[serde(skip)]
    pub needs_rebind: bool,
    /// **没能拿到可持久化身份**的条目（轨道 id）。
    ///
    /// 【为什么必须有这一档】身份缺失此前是一个**全局**判据：只要有一条记录没有绑定，
    /// 整份载荷就被判无效（`restore` 报错、`encode` 报错）。而"这条轨现在没有 region"
    /// 是**正常状态**（用户刚插了插件、刚删光了一条轨上的 item、或者宿主还没交付几何），
    /// 于是最常见的一种工程形状 —— 有一条空轨 —— 就让整份存档失效。
    /// 失效的下游是 `encode_archive` 退回空载荷：用户所有的参数曲线被**写进磁盘的
    /// 空块**覆盖掉。这是数据销毁，不是显示问题。
    ///
    /// 现在身份缺失只影响它自己那一条：数据留着、不套用、不进 `bindings`，
    /// 并在诊断里报成 `unbound=N`。见 [`EditState::apply`] 的过滤器。
    ///
    /// 【为什么不进存档】它就是"bindings 里没有这一条"的同义词，写出去只是重复。
    /// 恢复时由 [`EditState::restore`] 按同一判据重新算出来，因此不占格式代际。
    #[serde(skip)]
    pub unbound: BTreeSet<String>,
    /// 【G5】这份载荷**到达时**我们是否正处在一次 ARA 编辑会话里。
    ///
    /// 【为什么它是"要不要覆盖在线状态"的判据】撤销/重做的还原会话在概念上就是一次
    /// 编辑会话（`ARAInterface.h:2938-2943`），那种场合存档**必须**覆盖（undo 是权威）。
    /// 而切屏/重载 take 时交回来的旧载荷不是 —— 那时在线状态比它新，覆盖就是回退。
    ///
    /// 【为什么不进存档】它是"这一份载荷是怎么来的"这个**事件**的属性，不是用户数据。
    #[serde(skip)]
    pub arrived_in_edit_session: bool,
    /// 【G5】宿主此刻是在**回放它自己的撤销栈**（而不是把刚才那份又交一遍）。
    ///
    /// 【为什么必须与"编辑会话"分开】编辑会话是 ARA 的还原通道；而参数编辑的撤销点
    /// 是**VST3 组件状态**，宿主按 Ctrl+Z 时走的是 `setState`，那时既没有
    /// `beginEditing` 也没有插件自己的撤销按钮。少了这一格，"撤销"与"重复交付"
    /// 就只能靠猜，而猜错的代价是两个方向都错：判成重复交付 ⇒ 撤销纹丝不动（用户
    /// 报的"根本没接入撤销"）；判成撤销 ⇒ 一次切屏就把刚画的线回退掉。
    ///
    /// 【为什么它是"事件"的属性】与 `arrived_in_edit_session` 同理：它描述这份载荷
    /// **怎么来的**，不是用户数据，因此不进存档。
    #[serde(skip)]
    pub arrived_in_host_replay: bool,
    /// 【G5】这份载荷来自 **ARA 文档存档**通道（而不是 VST3 组件状态）。
    ///
    /// 【为什么必须区分】两条通道的权威语义不同：
    ///   * 组件状态是**本实例**的存档，宿主用它做 undo / 复制轨 —— 恢复即权威。
    ///   * 文档存档在切屏、重载 take、重开工程时都会到达，其中**只有**重开工程
    ///     （在线状态为空）与撤销（编辑会话里）才是权威；其余携带的是**更旧**的值，
    ///     覆盖就是用户看到的"参数回退"。
    #[serde(skip)]
    pub from_archive: bool,
}

/// Take 音节缓存的稳定键。
///
/// ARA 的 Clip id 已由宿主的 item / region 身份派生；Take id 由 take GUID 派生。
/// 两者都不按数组序号，故冷重建与工程重开后仍能对上。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct TakeSyllableKey {
    pub clip_id: String,
    pub take_id: String,
}

/// JSON 对象的键只能是字符串；音节缓存以稳定结构体为键，因此编码成有序的
/// `(key, value)` 数组。这样既不把两个身份字段拼成不可逆字符串，也保持确定性排序。
pub(crate) mod take_syllable_map {
    use super::BTreeMap;
    use super::TakeSyllableKey;
    use serde::de::Error as _;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    type TakeSyllables =
        BTreeMap<TakeSyllableKey, hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis>;

    pub(crate) fn serialize<S>(map: &TakeSyllables, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        map.iter().collect::<Vec<_>>().serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<TakeSyllables, D::Error>
    where
        D: Deserializer<'de>,
    {
        let entries = Vec::<(
            TakeSyllableKey,
            hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis,
        )>::deserialize(deserializer)?;
        let mut map = BTreeMap::new();
        for (key, analysis) in entries {
            if map.insert(key, analysis).is_some() {
                return Err(D::Error::custom("duplicate take syllable key"));
            }
        }
        Ok(map)
    }
}

/// 一次冷恢复身份匹配的三种结论（见 [`pick_binding`]）。
#[derive(Clone, Debug, PartialEq, Eq)]
enum BindingPick {
    /// 唯一候选：接受。
    Unique(String),
    /// 多条候选并列：**拒绝**（挑一个等于把参数挂到别人的轨上）。
    Ambiguous,
    /// 一条候选都没有交集：这一轮还没观测到，继续等。
    Unobserved,
}

/// 冷恢复时给一份保存身份找宿主轨道：**唯一最大交集**。
///
/// 【为什么不是相等】保存的身份是"那条轨上所有 region 的 (modification, source) 对"。
/// 宿主每做一次编辑都可能让它多一条、少一条或换掉 modification（分割、删除、REAPER
/// 重建 item），于是"逐项相等"在真实工程里几乎永远不成立 —— 存档再也合不进来。
/// 而交集为零时它仍然是零证据，不能猜。
///
/// 【为什么平局必须拒绝】两条候选同样像，说明这次的模型图不足以区分它们；挑一个就是
/// 把用户的参数挂到错误的轨道上。宁可继续等，也不要那种错误。
fn pick_binding(
    current: &TrackBindings,
    saved: &[(String, String)],
    allow_source_only: bool,
) -> BindingPick {
    // 【一、逐项相等优先】它是最强的证据：宿主原样把这份身份还了回来。
    let exact: Vec<&String> = current
        .iter()
        .filter(|(_, known)| *known == saved)
        .map(|(id, _)| id)
        .collect();
    match exact.len() {
        1 => return BindingPick::Unique(exact[0].clone()),
        0 => {}
        _ => return BindingPick::Ambiguous,
    }
    // 【二、交集】"多一条 / 少一条 region"是同一条轨的正常形状。
    let pair_overlap =
        |known: &Vec<(String, String)>| known.iter().filter(|pair| saved.contains(pair)).count();
    if let Some(pick) = unique_best(current, pair_overlap) {
        return pick;
    }
    // 【三、仅按源降级】宿主重建 item 时可能给新的 modification id 而 source 不变。
    // 只在"源的交集"唯一最大时接受 —— 同一文件被两个 item 共用时必然平局，仍拒绝。
    //
    // 【为什么这一档只给冷恢复用】在线路径上"同一个源、不同 modification"就是**另一条
    // take**（用户切了 take / 复制了一段新内容），不是"这条轨改了名"。把它当改名会
    // 把别人的曲线搬过来 —— 那是比"这一轮不显示"严重得多的错误。
    if !allow_source_only {
        return BindingPick::Unobserved;
    }
    let saved_sources: BTreeSet<&str> = saved.iter().map(|pair| pair.1.as_str()).collect();
    let source_overlap = |known: &Vec<(String, String)>| {
        known
            .iter()
            .filter(|pair| saved_sources.contains(pair.1.as_str()))
            .count()
    };
    unique_best(current, source_overlap).unwrap_or(BindingPick::Unobserved)
}

/// 取"得分唯一最大"的候选；最高分为 0 视为没有候选。
fn unique_best(
    current: &TrackBindings,
    score: impl Fn(&Vec<(String, String)>) -> usize,
) -> Option<BindingPick> {
    let mut best = 0usize;
    let mut winners: Vec<&String> = Vec::new();
    for (id, known) in current {
        let value = score(known);
        if value > best {
            best = value;
            winners.clear();
            winners.push(id);
        } else if value == best && value > 0 {
            winners.push(id);
        }
    }
    match winners.len() {
        0 => None,
        1 => Some(BindingPick::Unique(winners[0].clone())),
        _ => Some(BindingPick::Ambiguous),
    }
}

impl EditState {
    /// 这份状态是否**从未装过任何东西**（重开工程 / 刚插上插件）。
    ///
    /// 【为什么它决定"覆盖还是补缺"】冷启动时在线状态是空的，存档就是唯一的数据源 ——
    /// 必须整份装上。而运行中到达的旧载荷不是：它携带的是**更旧**的参数，覆盖就是
    /// 用户看到的"参数回退"。
    pub fn is_pristine(&self) -> bool {
        self.params.is_empty()
            && self.tracks.is_empty()
            && self.authority.is_pristine()
            && self.fades.is_empty()
            && self.clip_local.is_empty()
            && self.take_syllables.is_empty()
            && self.param_block_edits.is_empty()
    }

    /// 形状记录有界且只允许固定GUID键，冷重开不能按会话clip序号关联。
    fn validate_fades(&self) -> Result<(), String> {
        if self.fades.len() > 10000 {
            return Err("fade state budget exceeded".into());
        }
        for (key, style) in &self.fades {
            if key.len() != 38 || !key.starts_with('{') || !key.ends_with('}') {
                return Err("invalid fade item identity".into());
            }
            style.validate()?;
        }
        Ok(())
    }
    /// 逐片段自有属性同样有界：数量与颜色长度都设上限，避免不可信 state 撑爆内存。
    fn validate_clip_local(&self) -> Result<(), String> {
        if self.clip_local.len() > 10000 {
            return Err("clip local state budget exceeded".into());
        }
        for local in self.clip_local.values() {
            if local
                .color
                .as_deref()
                .is_some_and(|color| color.len() > 64 || color.contains('\0'))
            {
                return Err("invalid clip color".into());
            }
        }
        Ok(())
    }
    /// 音节缓存有界，且每个区间必须是有限、正宽、按时间排序的源域秒。
    pub(crate) fn validate_take_syllables(&self) -> Result<(), String> {
        if self.param_block_edits.len() > 10000 {
            return Err("root parameter block budget exceeded".into());
        }
        for edits in self.param_block_edits.values() {
            edits.validate()?;
        }
        if self.take_syllables.len() > 20000 {
            return Err("take syllable cache budget exceeded".into());
        }
        for analysis in self.take_syllables.values() {
            if analysis.algorithm.is_empty()
                || analysis.algorithm_version == 0
                || analysis.source_digest.is_empty()
                || analysis.source_spans_sec.len() > 20000
            {
                return Err("invalid take syllable analysis".into());
            }
            let mut previous_end = f64::NEG_INFINITY;
            for span in &analysis.source_spans_sec {
                if !span.start_sec.is_finite()
                    || !span.end_sec.is_finite()
                    || span.end_sec <= span.start_sec
                    || span.start_sec < previous_end - 1e-9
                {
                    return Err("invalid take syllable span".into());
                }
                previous_end = span.end_sec;
            }
        }
        Ok(())
    }
    /// live图已明确归属时刷新成员；restore只接受唯一完整身份集合，失败保留原state。
    ///
    /// 【T-C6：没有身份的条目不再让整份失败】它进 `unbound`：数据留着、不套用、
    /// 不进 `bindings`。此前"没有身份"与"身份对不上"共用一条 `Err`，而那条 `Err`
    /// 的上游是"整份存档作废"，代价与收益完全不成比例 —— 一条空轨就能触发它。
    ///
    /// 【红线没动】**有**身份却匹配不到唯一轨道时仍然 `Err`：按会话序号猜归属会把
    /// 参数挂到别人的轨道上，那是比"少恢复一条"严重得多的错误。两者的区别是
    /// "这条从来没被绑定过"与"这条被绑定过、但现在对不上"。
    pub fn reconcile(&mut self, current: &TrackBindings) -> Result<(), String> {
        // 【G2】一张**空**的绑定图不是证据，是"这一轮什么都没看到"。
        //
        // 【为什么必须在这里挡住】本函数在**每一次** `end_editing` 都被调用。宿主刚
        // 启动、正在重建序列、或这一轮还没交付几何时，`track_bindings` 会是空的；
        // 若让它继续走下去，"每一条记录都查不到宿主身份"会被判成"这些轨都被删了"，
        // 于是整份编辑状态被清空 —— 用户看到的是"什么都没做，参数全没了"。
        //
        // 【为什么只挡 live 分支】冷恢复（`needs_rebind`）的严格契约必须保留：那时
        // "宿主一个身份都没给"就是"还不能合入"，继续走下去会把存档判成"身份缺失"
        // 并整份拒绝（那正是 `restored_edits_refuse_…` 钉住的语义）。而 live 分支
        // 的空图只是"这一轮什么都没看到"。
        if current.is_empty() && !self.needs_rebind {
            return Ok(());
        }
        let mut candidate = self.clone();
        let mut mapping = BTreeMap::new();
        let mut unbound: BTreeSet<String> = BTreeSet::new();
        // 旧根 id → 宿主重建序列后的新根 id（在线路径的"改名"）。
        let mut renamed: BTreeMap<String, String> = BTreeMap::new();
        let ids: BTreeSet<_> = self
            .tracks
            .iter()
            .map(|t| t.id.clone())
            .chain(self.params.keys().cloned())
            .chain(self.param_block_edits.keys().cloned())
            .collect();
        for old in &ids {
            // 存档里这一条的身份（缺席与空向量同义：没有可匹配的东西）。
            let saved = self.bindings.get(old).cloned().unwrap_or_default();
            let (new, identity) = if self.needs_rebind {
                if saved.is_empty() {
                    // 没有身份可匹配 —— 不是"对不上"，是"从来没能绑定"。
                    unbound.insert(old.clone());
                    continue;
                }
                // 【T-D1：身份不是"集合相等"，是"唯一最大交集"】
                //
                // 旧判据要求宿主**这一次**给出的身份向量与存档**逐项相等**。而
                // `bindings` 的值是"这条轨上所有 region 的 (modification, source) 对"，
                // 宿主每做一次编辑就可能让它多一条、少一条或换一个 modification：
                // 分割、删除、REAPER 重建 item 全都命中。于是"集合相等"在真实宿主里
                // 几乎**永远不成立**，存档从此再也合不进来 —— 用户看到的每次编辑都
                // 报"没能读回上次保存的参数"，就是这条契约的直接后果。
                //
                // 改判据而不改红线：
                //   * 交集为 0 ⇒ 不做任何猜测，仍报错（等待下一轮，载荷保留）；
                //   * 只有一条有交集 ⇒ 接受（多/少一条 region 是同一批源）；
                //   * 多条并**并列最大** ⇒ 仍然拒绝（那才是真正的歧义）。
                // 平局拒绝这一条是"I2 身份单调"的底线：两条候选同样像，就不能挑一个。
                match pick_binding(current, &saved, true) {
                    BindingPick::Unique(id) => (id, saved),
                    BindingPick::Ambiguous => {
                        return Err(
                            "ARA saved edit identity is ambiguous; multiple host tracks \
                             overlap it equally"
                                .into(),
                        )
                    }
                    BindingPick::Unobserved => {
                        return Err(
                            "ARA edit identity missing or ambiguous in rebuilt host graph".into(),
                        )
                    }
                }
            } else {
                // live轨道已由真实sequence边明确关联，不因轨内成员增删而丢掉编辑。
                //
                // 【G2】这条轨这一轮没出现在绑定表里。它可能只是**暂时**看不到
                // （宿主正在重建 region sequence、几何还没交付、编辑中途），也可能
                // 真的被删了。两种情况下"保留数据、不套用"都比删除安全：
                // 删除是**不可逆**的数据销毁，而保留只让这条记录这一轮不参与投影。
                //
                // 【但"改名"与"被删"必须分开】根轨 id 来自宿主的 realtime key，
                // 宿主重建 region sequence 时 key 必然改变 —— 旧实现把它当成"轨被
                // 删了"：数据留着、这一轮不套用。对**持久化**这是安全的，对**显示**
                // 却是致命的：新 id 上没有旧数组，投影一旦不完整，
                // `merge_root_projection` 的"新根整份装入"就会把一条默认值数组盖到
                // 整条轨上（用户看到的就是"分割后整轨参数线掉回默认"）。
                //
                // 判据与冷恢复**同一套**：唯一最大交集才算认领，平局/零交集仍不猜。
                // 证据强度一样，而"没结果"的代价从"整份存档不合入"降到"这一轮不套用"。
                let (new, identity) = match current.get(old) {
                    Some(identity) if !identity.is_empty() => (old.clone(), identity.clone()),
                    // mute/空轨不是身份丢失；live序列仍明确，保留此前持久成员供解除/保存。
                    // 冷恢复分支仍拒绝空或歧义身份，不能用旧轨道序号猜归属。
                    Some(_) => {
                        if saved.is_empty() {
                            // 两侧都没有身份：live 也给不出，存档也给不出 ⇒ 无法持久化。
                            unbound.insert(old.clone());
                            continue;
                        }
                        (old.clone(), saved)
                    }
                    None => match pick_binding(current, &saved, false) {
                        BindingPick::Unique(id) => {
                            renamed.insert(old.clone(), id.clone());
                            (id, saved)
                        }
                        _ => {
                            unbound.insert(old.clone());
                            continue;
                        }
                    },
                };
                (new, identity)
            };
            // live归属已由宿主区域分配证明；复制轨道合法共享modification/source。
            // restore仍要求候选集中恰好一个身份匹配，不能仅按旧轨道序号猜测。
            if identity.is_empty()
                || identity
                    .iter()
                    .any(|pair| pair.0.is_empty() || pair.1.is_empty())
            {
                return Err("ARA edit identity is empty; cannot persist uniquely".into());
            }
            if mapping.values().any(|(known, _)| known == &new) {
                return Err("ARA saved edit identities are ambiguous; multiple records target one host track".into());
            }
            mapping.insert(old.clone(), (new, identity));
        }
        // 【为什么 unbound 的条目要**原样留下**】它们的数据是用户的资产（曲线、
        // 混音、算法选择）。丢掉它们等于"因为认不出是谁的，所以扔了"。留着之后：
        // `apply` 按 `unbound` 跳过（不猜归属），`encode` 原样写回（下一版
        // 插件或下一次宿主几何稳定后仍有机会恢复）。
        candidate.params = self
            .params
            .iter()
            .filter_map(|(id, p)| match mapping.get(id) {
                Some((new, _)) => Some((new.clone(), p.clone())),
                None if unbound.contains(id) => Some((id.clone(), p.clone())),
                None => None,
            })
            .collect();
        candidate.tracks = self
            .tracks
            .iter()
            .filter_map(|track| match mapping.get(&track.id) {
                Some((new, _)) => {
                    let mut track = track.clone();
                    track.id = new.clone();
                    Some(track)
                }
                None if unbound.contains(&track.id) => Some(track.clone()),
                None => None,
            })
            .collect();
        candidate.param_block_edits = self
            .param_block_edits
            .iter()
            .filter_map(|(id, edits)| match mapping.get(id) {
                Some((new, _)) => Some((new.clone(), edits.clone())),
                None if unbound.contains(id) => Some((id.clone(), edits.clone())),
                None => None,
            })
            .collect();
        candidate.bindings = mapping.values().cloned().collect();
        candidate.unbound = unbound;
        if !mapping.is_empty() {
            let root_map = mapping
                .iter()
                .map(|(old, (new, _))| (old.clone(), new.clone()))
                .collect::<BTreeMap<_, _>>();
            candidate.authority.remap_roots(&root_map);
        }
        // 【根轨 id 变了，曲线必须跟着换根】权威是 root 作用域的：宿主重建
        // region sequence 时根轨 id 必然改变，不换根就等于"那一条轨的编辑全部消失"
        // （用户报的"重开工程后曲线没了"）。`remap_roots` 在权威层做同一件事，
        // 而且它是**唯一**一份需要换的东西 —— 曲线不再有第二份副本。
        candidate.needs_rebind = false;
        if !renamed.is_empty() {
            // 【为什么推进 revision】下一次 `ensure_loaded` 据此重读一份带新键的视图；
            // 不推进的话，编辑器会一直拿着旧键的基线，直到下一次宿主编辑。
            candidate.revision = candidate.revision.saturating_add(1);
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.param.root-renamed",
                format_args!(
                    "[ara] {} track record(s) followed the host's rebuilt sequence: {:?}",
                    renamed.len(),
                    renamed.iter().take(4).collect::<Vec<_>>()
                ),
            );
        }
        *self = candidate;
        Ok(())
    }

    /// 只复制用户曲线与已有轨道参数，不接受客户端移动/替换clip。
    ///
    /// 【为什么现在只是转调】工作区交接的回写载荷**只装它真正会被读的字段**
    /// （曲线 + 每条轨道的 5 个可写字段），不再传一整份 `TimelineState`。
    /// 校验规则一条没变，只是入口收窄了 —— 于是这里保留成对
    /// [`EditState::merge_params`] 的一层壳，供既有测试与调用点沿用。
    pub fn merge(
        &self,
        host: &TimelineState,
        client: &TimelineState,
        base_revision: u64,
    ) -> Result<Self, String> {
        self.merge_params(
            host,
            &client.params_by_root_track,
            &client.tracks,
            base_revision,
        )
    }

    /// 校验并合并**用户拥有的**两类东西：参数曲线与轨道混音。
    ///
    /// 【为什么不接受 clip 几何】宿主拥有几何。客户端把几何发上来只会被丢弃 ——
    /// 而"发一个会被丢弃的东西、再在接收侧校验它"正是旧协议里最大的一处误解来源
    /// （旧 `Commit` 传整份 `TimelineState`，这里只读其中两项）。
    pub fn merge_params(
        &self,
        host: &TimelineState,
        params: &BTreeMap<String, TrackParamsState>,
        tracks: &[Track],
        base_revision: u64,
    ) -> Result<Self, String> {
        if base_revision != self.revision {
            return Err("Conflict: edit revision changed".into());
        }
        let host_ids: BTreeSet<_> = host.tracks.iter().map(|track| track.id.as_str()).collect();
        let client_ids: BTreeSet<_> = tracks.iter().map(|track| track.id.as_str()).collect();
        if host_ids.len() != host.tracks.len()
            || client_ids.len() != tracks.len()
            || client_ids != host_ids
            || tracks.iter().any(|track| {
                !host.tracks.iter().any(|known| known.id == track.id)
                    || !track.volume.is_finite()
                    || !(0.0..=hifishifter_kernel::gain::GAIN_MAX).contains(&track.volume)
            })
        {
            return Err("invalid or unknown track".into());
        }
        for (id, params) in params {
            if !host.tracks.iter().any(|track| track.id == *id)
                || !params.frame_period_ms.is_finite()
                || !(0.1..=100.0).contains(&params.frame_period_ms)
            {
                return Err("invalid curve track or frame period".into());
            }
            for curve in [
                &params.pitch_orig,
                &params.pitch_edit,
                &params.tension_orig,
                &params.tension_edit,
            ]
            .into_iter()
            .chain(params.extra_curves.values())
            {
                if curve.len() > 1_000_000
                    || curve
                        .iter()
                        .any(|value| !value.is_finite() || value.abs() > 10000.0)
                {
                    return Err("invalid parameter curve".into());
                }
            }
            if params.extra_params.values().any(|value| !value.is_finite()) {
                return Err("invalid static parameter".into());
            }
        }
        let mut merged = self.clone();
        merged.revision = self.revision.checked_add(1).ok_or("revision exhausted")?;
        // 【旧条目必须先取走】"客户端没提到的键必须保留"（见下面静态参数的三态合并）
        // 要求拿得到上一次的那一条。旧实现在清表之后用 `entry().or_default()` 取条目，
        // 拿到的永远是默认值 —— 三态合并会当场退化成整份替换。
        // `merged` 是 `self` 的克隆，`take` 只是把所有权接过来，不额外复制数组。
        let mut previous = std::mem::take(&mut merged.params);
        for (id, incoming) in params {
            // 【只有静态参数从旧条目继承】其余字段整份来自这份载荷：曲线由显示合成
            // 重算，派生数组（`pitch_orig` / `dyn_orig`）永远只由基线层提供。
            // 把整条旧条目留下来会让派生数组绕过基线层进到在线状态里。
            let carried = previous
                .remove(id)
                .map(|old| old.extra_params)
                .unwrap_or_default();
            let mut entry = TrackParamsState {
                extra_params: carried,
                ..Default::default()
            };
            entry.frame_period_ms = incoming.frame_period_ms;
            if incoming.pitch_edit_user_modified || !incoming.pitch_edit.is_empty() {
                entry.pitch_edit = incoming.pitch_edit.clone();
                entry.pitch_edit_user_modified = incoming.pitch_edit_user_modified;
            }
            entry.tension_edit = incoming.tension_edit.clone();
            entry.extra_curves = incoming.extra_curves.clone();
            // 【静态参数三态合并】送来的键覆盖、显式标记删除的键移除、没提到的键保留。
            // 整份克隆会让"只提交一部分键"把别的设置一起抹掉 —— 它与"只提交一部分根"
            // 是同一类缺陷，下一次爆发的形式同样是"某个参数莫名其妙失效"。
            // 删除意图只在本次合并里有效，不落到在线状态上。
            for key in &incoming.extra_params_removed {
                entry.extra_params.remove(key);
            }
            for (key, value) in &incoming.extra_params {
                entry.extra_params.insert(key.clone(), *value);
            }
            entry.extra_params_removed.clear();
            // 【T2：派生数组永不从客户端进来】pitch_orig / dyn_orig / tension_orig 由
            // 基线层唯一提供（`DocumentSession::publish_baseline`）。此前这里在
            // "目标为空"时补入客户端的副本，于是"客户端拿旧一代分析结果回传"会覆盖
            // 新基线 —— 用户看到的就是参数线回到旧的原始值。
            merged.params.insert(id.clone(), entry);
        }
        // 组件作用域：本组件 host 视图里的根由这一份载荷重新定义，其余根保留。
        // 不按本次传入的 host 子集删根：调用方可能只提交工作区的一部分。
        previous.retain(|id, _| !host_ids.contains(id.as_str()));
        merged.params.extend(previous);
        merged
            .tracks
            .retain(|track| !host_ids.contains(track.id.as_str()));
        merged.tracks.extend(tracks.iter().cloned());
        Ok(merged)
    }
    /// 当前宿主几何上叠加持久化参数，旧轨道记录不会创造虚构轨道。
    pub fn apply(&self, timeline: &mut TimelineState) {
        // 未完成身份关联的恢复记录绝不能沿旧会话序号静默应用。
        if self.needs_rebind {
            return;
        }
        // 【为什么按条目过滤而不是整份返回】身份缺失是**逐条**的事实：一条空轨没有
        // region，不代表同一份载荷里另外十条轨的曲线也该被丢掉。判据用
        // [`Self::unbound`]（"这条从来没被绑定过"），而不是 `needs_rebind`
        // （"整份还没关联"）—— 后者一旦为真就什么都不套，正是"全部参数丢失"的
        // 另一种写法。
        // 逐根合并，而不是整份替换：客户端没有送来的根必须保留当前分析/投影；
        // 派生数组（pitch_orig / dyn_orig / tension_orig）永远不从可编辑状态覆盖。
        let existing = std::mem::take(&mut timeline.params_by_root_track);
        let mut merged = existing
            .into_iter()
            .filter(|(id, _)| timeline.tracks.iter().any(|t| t.id == *id))
            .collect::<BTreeMap<_, _>>();
        for (id, params) in &self.params {
            if self.unbound.contains(id) || !timeline.tracks.iter().any(|t| t.id == *id) {
                continue;
            }
            let entry = merged.entry(id.clone()).or_default();
            entry.frame_period_ms = params.frame_period_ms;
            // 用户曲线取存档；空数组表示用户清空，必须允许。
            if params.pitch_edit_user_modified || !params.pitch_edit.is_empty() {
                entry.pitch_edit = params.pitch_edit.clone();
                entry.pitch_edit_user_modified = params.pitch_edit_user_modified;
            }
            entry.tension_edit = params.tension_edit.clone();
            entry.extra_curves = params.extra_curves.clone();
            // 【存档是完整快照】这里整份替换（而不是三态合并）：存档描述的是"那一刻
            // 的全部轨道设置"，缺一个键就是那个键没有被设置过。删除意图随快照一起
            // 传递，供随后的 `merge_params` 把它落到在线状态上。
            entry.extra_params = params.extra_params.clone();
            entry.extra_params_removed = params.extra_params_removed.clone();
            // 【T2：派生数组不从这里来】它们属于基线层；恢复路径由
            // `publish_baseline` / `install_baseline_locked` 负责。
        }
        for (root, edits) in &self.param_block_edits {
            if !self.unbound.contains(root) && timeline.tracks.iter().any(|track| &track.id == root)
            {
                let entry = merged.entry(root.clone()).or_default();
                entry.param_block_edits = edits.clone();
                entry.param_block_view = None;
            }
        }
        /*
         * 【存档只带权威，时间线要的是显示数组】v5 的载荷里没有曲线数组，权威是
         * 唯一的事实。不在这里铺一次，冷恢复之后时间线上的曲线就是空的 —— 用户
         * 看到"工程打开，画的线全没了"，哪怕权威里 run 一条不少。
         *
         * 【为什么用 entry 自己的基线】`merged` 里那一条来自宿主时间线（带着分析
         * 结果），`compose_root_view` 拿它算出来的才是**绝对音高** —— 与卷帘读到
         * 的是同一份。用空基线算会得到一串只含哨兵值的数组，下游会把它读成
         * "用户把这些线擦掉了"。
         *
         * 【为什么不覆盖已有的数组】非空数组说明这次合并已经给了**更近**的事实
         * （客户端刚提交的曲线）；权威只是它上一轮的影子。
         */
        for (root, authority) in &self.authority.roots {
            if authority.is_empty()
                || self.unbound.contains(root)
                || !timeline.tracks.iter().any(|track| track.id == *root)
            {
                continue;
            }
            let Some(entry) = merged.get_mut(root) else {
                continue;
            };
            if !entry.pitch_edit.is_empty() {
                continue;
            }
            let baseline = RootBaseline::from_params(entry);
            let view = compose_root_view(root, &self.authority, &baseline, 0);
            entry.pitch_edit = view.params.pitch_edit;
            entry.tension_edit = view.params.tension_edit;
            entry.extra_curves = view.params.extra_curves;
            entry.pitch_edit_user_modified = view.params.pitch_edit_user_modified;
        }
        timeline.params_by_root_track = merged;
        for track in &mut timeline.tracks {
            if self.unbound.contains(&track.id) {
                continue;
            }
            if let Some(edited) = self.tracks.iter().find(|t| t.id == track.id) {
                track.compose_enabled = edited.compose_enabled;
                track.pitch_analysis_algo = edited.pitch_analysis_algo.clone();
                track.volume = edited.volume;
                track.muted = edited.muted;
                track.solo = edited.solo;
            }
        }
        // 插件自有、宿主表达不到的逐片段属性：必须在**共同的投影入口**重新播种，
        // 否则会被下一次 `ensure_loaded` 的整份重建冲掉（颜色消失、共振峰变形失效）。
        for clip in &mut timeline.clips {
            let Some(local) = self.clip_local.get(&clip.id) else {
                // clip_local 不是音节缓存的准入条件；两类字段独立播种。
                self.apply_take_syllables(clip);
                self.apply_midi_take_settings(clip);
                continue;
            };
            if let Some(color) = &local.color {
                clip.color = color.clone();
            }
            if local.formant_morph.is_some() {
                clip.formant_morph = local.formant_morph.clone();
            }
            self.apply_take_syllables(clip);
            self.apply_midi_take_settings(clip);
        }
    }

    /// 把持久化的 MIDI 角色 / 试听播种到整条时间线。
    ///
    /// 【为什么必须与音节缓存同一个入口】两者都是"插件私有、宿主表达不到、每次
    /// 重建都要重新播种"的逐片段状态。分开写就一定会有一条路径漏掉 —— MIDI 角色
    /// 的漏点正是"转成音高参考块，下一次刷新又变回 MIDI Take"。
    pub(crate) fn apply_midi_settings(&self, timeline: &mut TimelineState) {
        for clip in &mut timeline.clips {
            self.apply_midi_take_settings(clip);
        }
    }

    fn apply_midi_take_settings(&self, clip: &mut hifishifter_kernel::state::Clip) {
        let clip_default = midi_clip_pitch_source_key(&clip.id);
        let active = clip.active_take_index();
        for (index, take) in clip.takes.iter_mut().enumerate() {
            let key = midi_take_key(&clip.id, &take.id);
            // 片段级默认只作用于**当前 take**：它是"这条 clip 的默认来源"，不是
            // "这条 clip 里每一条 take 的来源"（多 take item 的兄弟 take 各有自己的
            // 内容，用户对它们的选择走 take 级键）。
            let fallback = (index == active)
                .then(|| self.midi_pitch_sources.get(&clip_default))
                .flatten();
            let decided = self.midi_pitch_sources.get(&key).or(fallback);
            if let Some(source) = decided {
                if let Some(data) = take.midi_take.as_mut() {
                    // 补丁语义：私有表只决定「是不是来源」与规则，不覆盖 take 的其它字段。
                    data.pitch_source = *source;
                }
            }
            if let Some(preview) = self.midi_previews.get(&key) {
                if let Some(data) = take.midi_take.as_mut() {
                    data.preview = *preview;
                }
            }
            take.sync_legacy_midi_mirror();
        }
        clip.normalize_takes();
    }

    fn apply_take_syllables(&self, clip: &mut hifishifter_kernel::state::Clip) {
        for take in &mut clip.takes {
            let key = TakeSyllableKey {
                clip_id: clip.id.clone(),
                take_id: take.id.clone(),
            };
            if let Some(analysis) = self.take_syllables.get(&key) {
                // 【空区间不是缓存】分析提交闸（session 的 syllable 结果落地点）
                // 把"没检出区间"定义为"保留现有缓存"，空区间从来不是可缓存的
                // 结果。旧构建的存档里可能残留空副本 —— 让它套用到 take 上会把
                // 新会话刚分析出的非空结果整片抹掉，直到下一次重新分析。跳过。
                if analysis.source_spans_sec.is_empty() {
                    continue;
                }
                // 存档里的缓存是跨重建的权威副本；ARA 重建时从旧 take 继承的
                // 可能是更旧的一轮。按稳定键存在时以存档为准，避免回退。
                take.syllable_analysis = Some(analysis.clone());
            }
        }
    }

    /// 把当前时间线上已存在的音节分析收进存档表。
    ///
    /// 【为什么保存前要收】分析命令写的是 `session.timeline` 的 take 字段，
    /// 而 `EditState` 是另一份权威副本。只靠恢复时播种不会让新结果进入下一份
    /// `getState` / ARA 存档；保存前收一次，两个容器才不会分叉。
    pub fn capture_take_syllables(&mut self, timeline: &hifishifter_kernel::state::TimelineState) {
        for clip in &timeline.clips {
            for take in &clip.takes {
                let Some(analysis) = take.syllable_analysis.clone() else {
                    continue;
                };
                // 【为什么在这里校验】此方法会被保存路径调用；坏区间若进入存档，
                // 下一次 `getState` 会让整份状态被拒，等于保存失败。逐条过滤比整份
                // 丢安全得多，而且分析侧写出的本来就是合法区间。
                //
                // 【判据与 validate_take_syllables 逐条相同】这里的逐条循环是它的
                // 镜像，两条规则不得漂移。此前用 `windows(2).all(...)` 时，空表与
                // 单元素表的窗口都是空的，`all` 空转成真 —— 空区间（分析提交闸
                // 明确"保留现有缓存"的形态）与非法的单区间都被当成合法收进存档；
                // 后者更糟：validate 在恢复路径上会整份拒绝，存一次就再也读不回。
                if analysis.algorithm.is_empty()
                    || analysis.algorithm_version == 0
                    || analysis.source_digest.is_empty()
                    || analysis.source_spans_sec.is_empty()
                    || analysis.source_spans_sec.len() > 20000
                {
                    continue;
                }
                let mut previous_end = f64::NEG_INFINITY;
                let mut spans_valid = true;
                for span in &analysis.source_spans_sec {
                    if !span.start_sec.is_finite()
                        || !span.end_sec.is_finite()
                        || span.end_sec <= span.start_sec
                        || span.start_sec < previous_end - 1e-9
                    {
                        spans_valid = false;
                        break;
                    }
                    previous_end = span.end_sec;
                }
                if !spans_valid {
                    continue;
                }
                self.take_syllables.insert(
                    TakeSyllableKey {
                        clip_id: clip.id.clone(),
                        take_id: take.id.clone(),
                    },
                    analysis,
                );
            }
        }
    }

    /// 丢弃已不存在 Clip / Take 的音节缓存。
    ///
    /// 保存时宿主已经给出本次允许的 clip 集；在这里二次清理 take，避免删除
    /// take 后旧缓存随工程一直增长，也避免把旧 take 的分析套到新 take。
    pub fn prune_take_syllables(&mut self, timeline: &hifishifter_kernel::state::TimelineState) {
        let live: std::collections::BTreeSet<(String, String)> = timeline
            .clips
            .iter()
            .flat_map(|clip| {
                clip.takes
                    .iter()
                    .map(move |take| (clip.id.clone(), take.id.clone()))
            })
            .collect();
        self.take_syllables
            .retain(|key, _| live.contains(&(key.clip_id.clone(), key.take_id.clone())));
    }

    /// 按"本组件允许的 clip id 集合"裁剪音节缓存。
    pub fn prune_take_syllable_clips(&mut self, clips: &std::collections::BTreeSet<String>) {
        self.take_syllables
            .retain(|key, _| clips.contains(&key.clip_id));
    }

    /// 本构建**唯一**认得的插件状态版本。
    ///
    /// 【为什么可以回退到 1】这份载荷只由 VST3 / ARA 插件读写，而 VST 版**从未发布**
    /// 给终端用户（只在开发者机器上跑过）。此前那套 2/3/4/5/6/10/11 的阶梯，以及
    /// `migrate_legacy_params_to_authority` / `migrate_legacy_authority_edits` /
    /// `migrate_legacy_gaps` 这些迁移，全部只为"读回已经流通过的旧存档"存在 ——
    /// 没有终端用户，就没有需要兼容的存档。留着它们只会让"当前格式到底有几代"
    /// 变成一个没人答得清的问题。
    /// 【边界：独立 App 不受影响】App 的工程文件是 `ProjectFile`（v6），与这份载荷
    /// **不是同一个格式**；kernel 的 `TimelineState` / `TrackParamsState` 仍必须
    /// 保持向后兼容（App 也读它们）。见第三轮方案的 §2.3.3。
    ///
    /// 【为什么从 1 升到 2】第 1 代有两个互相矛盾的约定同时存在：`encode` 写的是
    /// `STATE_VERSION`（= 1），而 `restore` 把 `version == 1` 当成**旧格式**直接
    /// 拒绝 —— 于是 `restore(encode(s))` 对任何非空存档都必然失败。而 `encode` 的
    /// 调用方把失败降级成空载荷，宿主据此把用户的全部参数写成"没有编辑"。
    ///
    /// 症状正是用户报过的"存档一次、参数线回退一次"。它长期没被发现，是因为插件的
    /// `cargo test` 二进制跑不完（见第五轮方案 §5.J 的 J1）—— 这一轮修好之后它
    /// 立刻暴露成 10 条失败。
    ///
    /// 【为什么是"升版本"而不是"把 1 从旧格式名单里去掉"】第 1 代确实**已经**被写过
    /// （早期构建确实写过），而它的记录**没有持久身份**（按会话轨序号索引）。升到 2 之后，
    /// 旧档会被明确拒绝并给出可行动的理由，而不是被按序号猜着恢复 —— 猜错的后果是
    /// 把 A 轨的曲线套到 B 轨上。插件从未发布给终端用户，所以"不迁移"是允许的。
    ///
    /// 【音节缓存不升代际】`take_syllables` 缺省为空，是**可选缓存**；升代会让已经
    /// 写出的第 2 代载荷被整份拒绝，而缺少缓存最多回退成整段 / MIDI 音符。
    /// 【为什么从 4 升到 5】第 4 代是**裸 JSON**，曲线以显示数组的形式写在 `params` 里：
    /// 一份 96.5 秒的工程里三个默认数组就占 251 KB，而它们一条用户编辑都没有。
    /// 第 5 代把载荷封进 `HFS5` 容器（deflate），并且**只写权威**。读的一侧同时
    /// 接受 v4 裸 JSON（`adopt_legacy_curves` 把唯一的用户数据搬进权威），
    /// 写的一侧只有 v5 —— 单向迁移，没有"双写"的中间态。
    pub(crate) const STATE_VERSION: u64 = 5;

    /// 有版本且有界的组件state；旧空state保持默认编辑。
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let json = self.archive_payload()?;
        let bytes = crate::state_codec::encode(&json)?;
        if bytes.len() > hifishifter_host_link::MAX_COMPONENT_STATE {
            return Err("state exceeds transport budget".into());
        }
        Ok(bytes)
    }

    /// **用户数据摘要**：与 [`Self::encode`] 走同一套剥离（显示缓存全部清掉），
    /// 但把 `revision` 归零。
    ///
    /// # 它回答什么问题
    ///
    /// 「这两份状态装的是**同一份用户数据**吗」。撤销回放、组件状态重复交付、
    /// 存档合并这三处都要回答它，而此前用的是 `encode()` 的摘要 —— 那份载荷里
    /// **含 `revision`**，而我们自己每合入一次就把它 +1。
    ///
    /// # 为什么是一个真实的缺陷
    ///
    /// 宿主按一次 Ctrl+Z 会把同一份组件状态交给**每一个**实例（现场 52 个）。
    /// 第 k 个实例合入之后在线状态的 `revision` 变成 108、而载荷里是 107 ——
    /// 于是"这份载荷与在线状态不同吗"**恒为真**、"同一份载荷已经合入过吗"
    /// **恒为假**。结果是每一次 `setState` 都被当成一次权威回放：52 次全量合入
    /// （每一次都克隆整份 `EditState`、枚举宿主 item、重合成全部根轨），
    /// 紧接着 146 条渲染失效请求。用户看到的是"宿主卡住好久"。
    ///
    /// # 为什么不从编码里删掉 `revision`
    ///
    /// 它是持久化格式的一部分：旧存档要靠它判断新旧，`merge` 也用它做乐观并发
    /// 校验。归零只影响"两份状态是不是同一份用户数据"这个问题 —— 而那是本函数
    /// 唯一的用途。
    pub(crate) fn user_data_digest(&self) -> Option<u64> {
        use std::hash::{Hash, Hasher};
        let mut json = self.archive_payload().ok()?;
        // 【revision 归零，不是删除】字段还在（形状与 `encode()` 逐字一致），
        // 只是不再参与"同一份用户数据"的判定。
        if let Some(edits) = json
            .get_mut("edits")
            .and_then(|value| value.as_object_mut())
        {
            edits.insert("revision".to_owned(), serde_json::Value::from(0));
        }
        // 【不走 `state_codec::encode`】那个容器要 deflate 一份可能几十 KB 的 JSON，
        // 而这里只需要一串确定的字节。`serde_json` 的对象键序是确定的
        // （`BTreeMap`），所以摘要稳定。
        let bytes = serde_json::to_vec(&json).ok()?;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut hasher);
        Some(hasher.finish())
    }

    /// 存档的**规范化载荷**：[`Self::encode`] 与 [`Self::user_data_digest`] 共用的
    /// 唯一剥离逻辑。
    ///
    /// 【为什么必须共用】两条路径各写一份剥离规则，就会漂移成"存档里有的、摘要里没有"。
    /// 而摘要的全部价值就在于它描述的**正是**会被存下去的那份用户数据。
    fn archive_payload(&self) -> Result<serde_json::Value, String> {
        self.groups.validate()?;
        self.local_timeline.validate_budget()?;
        self.authority.validate()?;
        self.validate_fades()?;
        self.validate_clip_local()?;
        self.validate_take_syllables()?;
        // 【为什么不再拒绝"没有身份"的条目】此前这里返回 `Err`，而它唯一的调用方
        // `encode_archive` 把错误降级成 `Ok(Vec::new())` —— 宿主于是收到一份**空存档**
        // 并把它写进工程文件。一条空轨（没有 region、因此没有身份）就足以触发它，
        // 而"有一条空轨"是最常见的工程形状之一。
        //
        // 契约应当是**往返对称**：`restore(encode(s))` 对任意 `s` 都能成功。
        // 做不到这一点时，"拒绝写"不是保守，而是用整份数据去赌一条记录。
        // 无法绑定的条目现在由 `unbound` 承载：数据留着、不套用、不进 `bindings`。
        // 【单一版本】内容不再决定版本号：格式只有一种，读的一侧只有一条路径。
        let version = Self::STATE_VERSION;
        // 【存档只带权威】曲线只有一份（`authority`，工程时间的稀疏 run）。
        // `params` 里的显示数组是**派生缓存**：写进去，读回来就会被当成"用户编辑"，
        // 那正是"存档一次、参数线回退一次"的来源。
        //
        // 【为什么不再区分"权威在不在"】此前只在 `authority` 非空时才清曲线，因为
        // "权威为空时显示数组是唯一的一份数据"。那条判断把**迁移**塞进了写路径 ——
        // 结果是未编辑工程的三个默认数组被完整写进存档（一份 96.5 秒的工程里
        // 251 KB，没有一条用户编辑）。迁移现在发生在读的一侧
        // （`adopt_legacy_curves`）：读进来就搬进权威，写出去只有权威。
        let mut trimmed = self.clone();
        // 【存之前先把"只在显示数组里"的用户曲线搬进权威】`merge_params` 是客户端提交
        // 曲线的入口，它写的是 `params`；`authority` 可能还是空的。直接丢掉数组就是
        // "用户画的线存档一次就消失"。搬进权威之后曲线变成稀疏 run —— 体积由**编辑量**
        // 决定，不再由工程长度决定。
        trimmed.absorb_display_only_curves()?;
        // 【搬完再看一眼】`absorb_display_only_curves` 刚把一批显示数组折成了 run，
        // 那些根此刻**已经**有权威了 —— 它们的分析基线必须留着（见 `persisted_params`）。
        let roots_with_runs: BTreeSet<String> = trimmed
            .authority
            .roots
            .iter()
            .filter(|(_, authority)| !authority.is_empty())
            .map(|(root, _)| root.clone())
            .collect();
        trimmed.params = trimmed
            .params
            .into_iter()
            .map(|(root, params)| {
                // 保留根的存在性（空轨也要能被认回），清掉全部曲线。
                let mut params = crate::editor::capture_edits::persisted_params(
                    &params,
                    roots_with_runs.contains(&root),
                );
                // The root map is authoritative; params is only a view cache.
                if trimmed.param_block_edits.contains_key(&root) {
                    params.param_block_edits = Default::default();
                    params.param_block_view = None;
                }
                (root, params)
            })
            .collect();
        Ok(serde_json::json!({"version":version,"edits":trimmed}))
    }
    /// 把音高来源 / 试听表的键归一到**宿主裸身份**。
    ///
    /// 【为什么要做】早期版本的写入口用了编辑器时间线的 id（带 `hfs-ui-{pid}-{n}-`
    /// 前缀）当键，而读入口用文档时间线的裸 id —— 同一份设置被写进了另一个键空间，
    /// 于是"转成音高参考块"在下一次刷新后回退。修复落在键构造函数里，但**已经写进
    /// 存档**的旧键仍是前缀形态：加载时归一化一次，用户的历史选择才不会凭空消失。
    fn normalize_midi_keys(&mut self) {
        self.migrate_legacy_pitch_source_tables();
        let sources = std::mem::take(&mut self.midi_pitch_sources);
        self.midi_pitch_sources = sources
            .into_iter()
            .map(|(key, source)| (normalize_midi_key(&key), source))
            .collect();
        let previews = std::mem::take(&mut self.midi_previews);
        self.midi_previews = previews
            .into_iter()
            .map(|(key, preview)| {
                let normalized = match key.split_once('\u{001f}') {
                    Some((clip, take)) => midi_take_key(clip, take),
                    None => key,
                };
                (normalized, preview)
            })
            .collect();
    }
    /// 把旧存档里的 `midi_roles` + `midi_pitch_references` 折算成来源表。
    ///
    /// 【为什么值得写】它们是用户手选过的设置：旧版存的是"角色 + 压平方式"，
    /// 新版存的是"来源 + 掩码"。不迁移的话，所有既有工程打开后来源全部丢失。
    /// 迁移只发生一次：旧字段 `skip_serializing`，落盘即消失。
    fn migrate_legacy_pitch_source_tables(&mut self) {
        let roles = std::mem::take(&mut self.legacy_midi_roles);
        let references = std::mem::take(&mut self.legacy_midi_pitch_references);
        if roles.is_empty() {
            return;
        }
        for (key, role) in roles {
            let options = references.get(&key).copied();
            let source = match role {
                hifishifter_kernel::midi_take::MidiTakeRole::PitchReference => {
                    Some(legacy_pitch_source_options(options))
                }
                hifishifter_kernel::midi_take::MidiTakeRole::MidiTake => None,
            };
            self.midi_pitch_sources
                .entry(normalize_midi_key(&key))
                .or_insert_with(|| {
                    source.map_or_else(
                        Default::default,
                        hifishifter_kernel::midi_take::PitchSourceState::enabled_with,
                    )
                });
        }
    }

    /// 把旧载荷里"只有显示数组"的用户曲线搬进权威。
    ///
    /// # 为什么必须搬
    ///
    /// v4 的存档把用户曲线存在 `params.pitch_edit` / `tension_edit` / `extra_curves`。
    /// v5 只写 `authority`。不搬的话，用户打开的旧工程只要保存一次，那条手画的线
    /// 就永久消失 —— 它的**唯一副本**就在这个数组里。
    ///
    /// # 什么情况下不搬
    ///
    /// - `authority` 非空：曲线只是它的视图缓存，搬进去会把同一段编辑写两遍；
    /// - 帧率对不上：数组下标只有在"一帧 = `frame_period_ms`"成立时才是工程位置，
    ///   帧率不同说明这份载荷来自别的构建 —— 猜位置比丢掉更糟。此时记一行日志，
    ///   不阻断整份恢复。
    ///
    /// # 为什么要逐个根做
    ///
    /// 权威按根（轨）组织，一份"没有身份"的根也会被搬：它的数据留着、不套用
    /// （见 `restore` 的 `unbound` 处置），但至少不会在保存时被静默抹掉。
    fn adopt_legacy_curves(&mut self) {
        // 读的一侧不能因为一条曲线搬不动就拒收整份工程：记一行日志，其余照常。
        if let Err(reason) = self.absorb_display_only_curves() {
            crate::log_line(&format!("[state] legacy curves not adopted: {reason}"));
        }
    }

    /// 把 `params` 里"只在显示数组里"的用户曲线搬进权威（幂等）。
    ///
    /// 只在权威为空时搬：权威非空说明曲线已经是它的视图缓存，再搬一次会把同一段
    /// 编辑写成两份。搬完 `params` 保持不变 —— 读的一侧还要靠它物化视图，
    /// 写的一侧紧接着就会把数组丢掉。
    fn absorb_display_only_curves(&mut self) -> Result<(), String> {
        for (root, params) in self.params.clone() {
            // 【判据必须按根，不能按整份载荷】"权威为空"是一个**逐根**的事实：
            // 一条轨已经画过线、另一条轨刚通过 `merge_params` 提交了显示数组时，
            // 整份判据会跳过第二条 —— 它的曲线随即被写出去的一侧丢掉。真机表现是
            // "只画一条轨没问题，画第二条轨就丢"。
            if self
                .authority
                .root(&root)
                .is_some_and(|authority| !authority.is_empty())
            {
                continue;
            }
            // 【为什么写存档时失败要报错】`encode` 的调用方把错误降级成空载荷 ——
            // 但"搬不进来"意味着这条曲线**只**存在于显示数组里，而写出去的一侧
            // 只有权威。静默丢一条曲线比报一句"参数帧超预算"严重得多。
            self.authority.adopt_legacy_display(&root, &params)?;
        }
        self.authority.sanitize();
        Ok(())
    }

    /// 恢复使乐观并发revision前进，防止旧GUI再次覆盖宿主undo/恢复。
    pub fn restore(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        if bytes.len() > hifishifter_host_link::MAX_COMPONENT_STATE {
            return Err("state too large".into());
        }
        let value: serde_json::Value = crate::state_codec::decode(bytes)?;
        // 【为什么区分"更新版保存"与"损坏"】两者此前都报同一句
        // `unsupported state version`，用户看到"编辑全没了"却不知道原因。版本高于本
        // 构建时明确说明"由更新的插件保存"，让人知道该升级而不是以为档坏了。
        let version = value["version"].as_u64().unwrap_or(0);
        // 【单一版本，不做迁移】读到别的代际一律拒绝，并把"为什么没有迁移"说清楚 ——
        // 用户（开发者）看到的是一句可行动的话，而不是一条 serde 报错或静默丢数据。
        //
        // 【v4 是例外，而且只在读的一侧】v4 是**已经写出来**的工程文件（裸 JSON，
        // 曲线在 `params` 里）。它不需要"代际迁移"，只需要 `adopt_legacy_curves`
        // 把唯一的那份用户数据搬进权威 —— 见下面。写出去的一律是 v5。
        let legacy_json = version == 4;
        if version != Self::STATE_VERSION && !legacy_json {
            return Err(format!(
                "plugin state v{version} cannot be read by this build (it reads v4 legacy JSON \
                 and v{}); the VST plug-in has not shipped yet, so no migration is provided",
                Self::STATE_VERSION
            ));
        }
        let mut restored: Self =
            serde_json::from_value(value["edits"].clone()).map_err(|e| e.to_string())?;
        restored.groups.validate()?;
        restored.validate_fades()?;
        restored.authority.sanitize();
        // 【v4 的曲线只有一份副本】搬进权威之后 `params` 里的数组就只是缓存，
        // 下一次 `encode` 会把它丢掉 —— 这是"读旧、写新"的唯一时点。
        restored.adopt_legacy_curves();
        // 【加载即修复】历史存档可能带着层内重叠（旧版本能写进去）。`sanitize` 在
        // 上面已经跑过：无效 run 被丢弃、重叠被规范化 —— 读回来就是一份合法权威。
        restored.authority.sanitize();
        // 【为什么逐条降级而不是整份拒绝】此前这里只要有一条记录没有身份就 `Err`，
        // 而两条恢复通道对这个错误的处置都是"整份不恢复"：ARA 存档那条只 `log::error!`
        // 然后 `return Ok(())`（宿主以为成功），VST3 `setState` 那条把错误传上去
        // （整块组件状态一起失败）。两种结局都是"用户所有参数变回默认值"。
        //
        // 现在：没有身份的条目进 `unbound`，其余照常。它们的**数据不丢**（仍在
        // `params` / `tracks` 里，也会被原样写回下一份存档），只是**不套用** ——
        // 按会话序号猜归属是被明确禁止的（见 `reconcile` 的冷恢复分支），
        // 而"保留但不猜"既守住了那条红线，又不再拿整份载荷陪葬。
        restored.unbound = restored
            .tracks
            .iter()
            .map(|t| &t.id)
            .chain(restored.params.keys())
            .chain(restored.param_block_edits.keys())
            .filter(|id| restored.bindings.get(*id).is_none_or(Vec::is_empty))
            .cloned()
            .collect();
        restored.needs_rebind = !restored.tracks.is_empty()
            || !restored.params.is_empty()
            || !restored.param_block_edits.is_empty();
        restored.validate_clip_local()?;
        restored.validate_take_syllables()?;
        restored.normalize_midi_keys();
        restored.revision = self
            .revision
            .max(restored.revision)
            .checked_add(1)
            .ok_or("revision exhausted")?;
        *self = restored;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 测试用的"改一份存档再读回"：走容器编码，而不是手搓 JSON。
    ///
    /// 【为什么不能 `serde_json::to_vec`】v5 的载荷是 `HFS5` 容器；直接写 JSON 会
    /// 被当成 v4 旧档（version 4 才按裸 JSON 读），而这些夹具的版本号是 5。
    fn repack(value: &serde_json::Value) -> Vec<u8> {
        crate::state_codec::encode(value).unwrap()
    }
    fn host() -> TimelineState {
        serde_json::from_value(serde_json::json!({"tracks":[{"id":"track","name":"host","order":0}],"clips":[],"bpm":120,"project_sec":1})).unwrap()
    }
    /// 一条**真实的**用户曲线。
    ///
    /// 【为什么不能插一个空根】`archive_payload` 会先走 `absorb_display_only_curves`
    /// → `ParamAuthority::sanitize`，而它最后一步就是 `roots.retain(!is_empty)`。
    /// 空根根本到不了载荷里，用它当夹具会把"加了一根"伪装成"什么都没变"。
    fn curve_authority(roots: &[&str]) -> ParamAuthority {
        let mut authority = ParamAuthority::default();
        authority.frame_period_ms = 10.0;
        for root in roots {
            authority
                .write_range(root, "pitch", 0, &[2.0, 3.0], &[true, true], 0.0)
                .expect("write");
        }
        authority
    }
    #[test]
    fn edits_preserve_host_geometry_and_reject_stale_writer() {
        let mut client = host();
        client.tracks[0].volume = 0.5;
        client.project_sec = 400.;
        let state = EditState::default().merge(&host(), &client, 0).unwrap();
        let mut rendered = host();
        state.apply(&mut rendered);
        assert_eq!(rendered.tracks[0].volume, 0.5);
        assert_eq!(rendered.project_sec, 1.);
        assert!(state.merge(&host(), &client, 0).is_err());
    }

    /// **不变量：用户数据摘要不随 `revision` 变化。**
    ///
    /// 【为什么这是回归测试】摘要此前取的是 `encode()` 的字节，而 `revision` 在字节里，
    /// 并且我们**每合入一次就把它 +1**。于是"这份载荷与在线状态是同一份用户数据吗"
    /// 恒为假：宿主按一次 Ctrl+Z 把同一份组件状态交给现场 52 个实例，每个实例都判定
    /// "这和我现在的不一样"，各跑一次全量合入（克隆整份 `EditState`、枚举宿主 item、
    /// 重合成全部根轨）—— 用户看到的是"宿主卡住好久"。
    ///
    /// 【为什么编码字节必须仍然随 revision 变】它是持久化格式的一部分：旧存档靠它判
    /// 新旧，`merge` 靠它做乐观并发校验。归零只发生在"这是不是同一份用户数据"这个
    /// 问题上，不能顺手把格式改掉。
    #[test]
    fn the_digest_ignores_the_revision() {
        let mut state = EditState::default();
        state.authority = curve_authority(&["root"]);
        let digest = state.user_data_digest().expect("digest");
        state.revision += 1;
        assert_eq!(
            state.user_data_digest(),
            Some(digest),
            "revision 是乐观并发的水位，不是用户数据"
        );
        let encoded_at_one = state.encode().expect("encode");
        state.revision += 1;
        assert_ne!(
            state.encode().expect("encode"),
            encoded_at_one,
            "存档字节必须仍然体现 revision，否则旧档判不了新旧"
        );
        assert_eq!(
            state.user_data_digest(),
            Some(digest),
            "revision 走多远都不该改变摘要"
        );
        // 真正的用户数据一动，摘要必须跟着变 —— 否则去重会吞掉一次真实的撤销。
        state
            .authority
            .write_range("other", "pitch", 0, &[1.0], &[true], 0.0)
            .expect("write");
        assert_ne!(
            state.user_data_digest(),
            Some(digest),
            "根集合变了就不再是同一份用户数据"
        );
    }

    /// **不变量：插件自有逐片段属性必须在共同投影入口重新播种。**
    ///
    /// 【为什么这是回归测试】`session.timeline` 每次 `ensure_loaded` 都被整体替换；
    /// 不落在"有权威来源 + 在共同投影入口重新播种"的地方，颜色会在下一次重建后消失、
    /// 共振峰变形会失效（它还是渲染输入）。键是 `ara-item-{guid}`，与投影里的 clip id
    /// 同口径，冷重建后仍能对上。
    #[test]
    fn clip_local_properties_are_reseeded_by_apply() {
        let mut edits = EditState::default();
        edits.clip_local.insert(
            "ara-item-{11111111-1111-1111-1111-111111111111}".into(),
            ClipLocalState {
                color: Some("#abcdef".into()),
                formant_morph: Some(hifishifter_kernel::state::ClipFormantMorph {
                    enabled: true,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        let mut timeline: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks":[{"id":"track","name":"host","order":0}],
            "clips":[{"id":"ara-item-{11111111-1111-1111-1111-111111111111}",
                      "track_id":"track","name":"c","start_sec":0,"length_sec":1,
                      "takes":[{"id":"t","source_start_sec":0,"source_end_sec":1}]}],
            "bpm":120,"project_sec":1
        }))
        .unwrap();
        let before = timeline.clips[0].color.clone();
        assert_ne!(before, "#abcdef", "前提：宿主时间线没有这条颜色");
        edits.apply(&mut timeline);
        assert_eq!(timeline.clips[0].color, "#abcdef");
        assert!(
            timeline.clips[0].formant_morph.is_some(),
            "共振峰变形是渲染输入，必须随投影播种"
        );
    }

    fn syllable_analysis() -> hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
        hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
            algorithm: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM.into(),
            algorithm_version: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
            source_digest: "digest".into(),
            source_spans_sec: vec![
                hifishifter_kernel::pitch_analysis::SyllableSpan {
                    start_sec: 0.1,
                    end_sec: 0.3,
                    midi_note: None,
                    event_id: None,
                },
                hifishifter_kernel::pitch_analysis::SyllableSpan {
                    start_sec: 0.3,
                    end_sec: 0.6,
                    midi_note: None,
                    event_id: None,
                },
            ],
            analyzed_window_sec: [0.0, 0.0],
        }
    }

    /// 音节缓存跨 `encode` / `restore` 往返，且在共同投影入口重新播种到 Take。
    #[test]
    fn take_syllable_analysis_survives_plugin_state_round_trip() {
        let mut edits = EditState::default();
        edits.take_syllables.insert(
            TakeSyllableKey {
                clip_id: "clip-a".into(),
                take_id: "take-a".into(),
            },
            syllable_analysis(),
        );
        // 冷恢复路径只有在 `needs_rebind == false` 且无 unbound 时才应套用；
        // 这里直接验证纯存档往返 + 播种，不伪造宿主身份。
        let keys = TakeSyllableKey {
            clip_id: "clip-a".into(),
            take_id: "take-a".into(),
        };
        assert_eq!(edits.take_syllables.get(&keys), Some(&syllable_analysis()));
        let bytes = edits.encode().expect("encode");
        let value = crate::state_codec::decode(&bytes).unwrap();
        assert_eq!(value["version"], EditState::STATE_VERSION);
        let mut restored = EditState::default();
        restored.restore(&bytes).expect("restore");
        assert_eq!(restored.take_syllables.len(), 1);

        let mut timeline = host();
        timeline.clips = vec![serde_json::from_value(serde_json::json!({
            "id":"clip-a","track_id":"track","name":"clip","start_sec":0,"length_sec":1,
            "takes":[{"id":"take-a","source_start_sec":0,"source_end_sec":1}],
            "active_take_id":"take-a"
        }))
        .unwrap()];
        timeline.normalize_clip_takes();
        restored.needs_rebind = false;
        restored.unbound.clear();
        restored.apply(&mut timeline);
        assert_eq!(
            timeline.clips[0].active_take().syllable_analysis,
            Some(syllable_analysis())
        );
    }

    /// 保存前收索引必须把 live 时间线上的分析带进 EditState 的权威表。
    #[test]
    fn capture_collects_live_take_syllables() {
        let mut edits = EditState::default();
        let mut timeline = host();
        timeline.clips = vec![serde_json::from_value(serde_json::json!({
            "id":"clip-a","track_id":"track","name":"clip","start_sec":0,"length_sec":1,
            "takes":[{"id":"take-a","source_start_sec":0,"source_end_sec":1,
                      "syllable_analysis": syllable_analysis()}],
            "active_take_id":"take-a"
        }))
        .unwrap()];
        edits.capture_take_syllables(&timeline);
        assert!(edits.take_syllables.contains_key(&TakeSyllableKey {
            clip_id: "clip-a".into(),
            take_id: "take-a".into(),
        }));
    }

    /// 空区间与非法区间都不得进存档表：分析提交闸把"没检出区间"定义为
    /// "保留现有缓存"，空区间不是可缓存的结果；非法单区间更会卡死恢复路径
    /// （validate 整份拒绝）。此前 `windows(2).all` 对空表与单元素表空转成真，
    /// 两类都被当成合法收进来。
    #[test]
    fn capture_refuses_empty_and_invalid_span_analyses() {
        let mut edits = EditState::default();
        let mut empty = syllable_analysis();
        empty.source_spans_sec.clear();
        let mut reversed = syllable_analysis();
        reversed.source_spans_sec.clear();
        reversed
            .source_spans_sec
            .push(hifishifter_kernel::pitch_analysis::SyllableSpan {
                start_sec: 0.3,
                end_sec: 0.1,
                midi_note: None,
                event_id: None,
            });
        let mut timeline = host();
        timeline.clips = vec![serde_json::from_value(serde_json::json!({
            "id":"clip-a","track_id":"track","name":"clip","start_sec":0,"length_sec":1,
            "takes":[
                {"id":"take-empty","source_start_sec":0,"source_end_sec":1,
                 "syllable_analysis": empty},
                {"id":"take-reversed","source_start_sec":0,"source_end_sec":1,
                 "syllable_analysis": reversed}
            ],
            "active_take_id":"take-empty"
        }))
        .unwrap()];
        edits.capture_take_syllables(&timeline);
        assert!(
            edits.take_syllables.is_empty(),
            "{:?}",
            edits.take_syllables
        );
    }

    /// 存档里的空副本不得抹掉 live 上更权威的分析：跳过套用，而不是整体覆盖。
    #[test]
    fn an_archived_empty_analysis_never_clobbers_a_live_one() {
        let mut edits = EditState::default();
        let mut empty = syllable_analysis();
        empty.source_spans_sec.clear();
        edits.take_syllables.insert(
            TakeSyllableKey {
                clip_id: "clip-a".into(),
                take_id: "take-a".into(),
            },
            empty,
        );
        let mut timeline = host();
        timeline.clips = vec![serde_json::from_value(serde_json::json!({
            "id":"clip-a","track_id":"track","name":"clip","start_sec":0,"length_sec":1,
            "takes":[{"id":"take-a","source_start_sec":0,"source_end_sec":1,
                      "syllable_analysis": syllable_analysis()}],
            "active_take_id":"take-a"
        }))
        .unwrap()];
        timeline.normalize_clip_takes();
        edits.needs_rebind = false;
        edits.unbound.clear();
        edits.apply(&mut timeline);
        assert_eq!(
            timeline.clips[0].active_take().syllable_analysis,
            Some(syllable_analysis()),
            "live 的非空分析必须原样保留"
        );
    }
    #[test]
    fn invalid_curve_and_unknown_track_are_rejected() {
        let mut client = host();
        client.params_by_root_track.insert(
            "track".into(),
            TrackParamsState {
                pitch_edit: vec![f32::NAN],
                ..Default::default()
            },
        );
        assert!(EditState::default().merge(&host(), &client, 0).is_err());
        client.params_by_root_track.clear();
        client.tracks[0].id = "foreign".into();
        assert!(EditState::default().merge(&host(), &client, 0).is_err());
    }
    /// live空轨/mute只暂停区域，不丢曲线或持久成员；冷恢复空身份仍拒绝。
    #[test]
    fn ui_inventory_live_empty_members_keep_parameters_and_previous_persistent_identity() {
        let mut client = host();
        client.params_by_root_track.insert(
            "track".into(),
            TrackParamsState {
                frame_period_ms: 5.,
                pitch_edit: vec![61., 63.],
                ..Default::default()
            },
        );
        let mut state = EditState::default().merge(&host(), &client, 0).unwrap();
        let members = vec![("mod".into(), "source".into())];
        state
            .reconcile(&BTreeMap::from([("track".into(), members.clone())]))
            .unwrap();
        state
            .reconcile(&BTreeMap::from([("track".into(), vec![])]))
            .unwrap();
        assert_eq!(state.params["track"].pitch_edit, [61., 63.]);
        assert_eq!(state.bindings["track"], members);
        let mut restored = EditState::default();
        restored.restore(&state.encode().unwrap()).unwrap();
        assert!(restored
            .reconcile(&BTreeMap::from([("track".into(), vec![])]))
            .is_err());
    }

    #[test]
    fn local_view_merge_preserves_other_track_curves_and_volume_after_restore() {
        let a = host();
        let mut b = host();
        b.tracks[0].id = "other".into();
        let mut edited_a = a.clone();
        edited_a.tracks[0].volume = 0.5;
        edited_a.params_by_root_track.insert(
            "track".into(),
            TrackParamsState {
                frame_period_ms: 5.0,
                pitch_edit_user_modified: true,
                pitch_edit: vec![61.0, 63.0],
                ..Default::default()
            },
        );
        let first = EditState::default().merge(&a, &edited_a, 0).unwrap();
        let mut edited_b = b.clone();
        edited_b.tracks[0].volume = 0.25;
        edited_b.params_by_root_track.insert(
            "other".into(),
            TrackParamsState {
                frame_period_ms: 5.0,
                pitch_edit: vec![70.0],
                ..Default::default()
            },
        );
        let mut second = first.merge(&b, &edited_b, 1).unwrap();
        let identities = BTreeMap::from([
            ("track".into(), vec![("mod-a".into(), "source".into())]),
            ("other".into(), vec![("mod-b".into(), "source".into())]),
        ]);
        second.reconcile(&identities).unwrap();
        assert_eq!(second.params["track"].pitch_edit, [61.0, 63.0]);
        assert_eq!(
            second
                .tracks
                .iter()
                .find(|t| t.id == "track")
                .unwrap()
                .volume,
            0.5
        );
        let mut restored = EditState::default();
        restored.restore(&second.encode().unwrap()).unwrap();
        restored.reconcile(&identities).unwrap();
        let mut applied = a.clone();
        restored.apply(&mut applied);
        assert_eq!(
            applied.params_by_root_track["track"].pitch_edit,
            [61.0, 63.0]
        );
        assert_eq!(applied.tracks[0].volume, 0.5);
    }

    #[test]
    fn duplicate_track_ids_cannot_impersonate_a_complete_authorized_view() {
        let mut known = host();
        let mut other = known.tracks[0].clone();
        other.id = "other".into();
        known.tracks.push(other);
        let mut client = known.clone();
        client.tracks[1] = client.tracks[0].clone();
        assert!(EditState::default().merge(&known, &client, 0).is_err());
    }

    #[test]
    fn restored_edits_refuse_ambiguous_empty_and_missing_host_identity_without_rebinding() {
        let mut edited = host();
        edited.tracks[0].volume = 0.25;
        let mut state = EditState::default().merge(&host(), &edited, 0).unwrap();
        let original = BTreeMap::from([("track".into(), vec![("mod".into(), "source".into())])]);
        state.reconcile(&original).unwrap();
        let bytes = state.encode().unwrap();
        for current in [
            BTreeMap::new(),
            BTreeMap::from([("new".into(), vec![])]),
            BTreeMap::from([
                ("a".into(), vec![("mod".into(), "source".into())]),
                ("b".into(), vec![("mod".into(), "source".into())]),
            ]),
        ] {
            let mut restored = EditState::default();
            restored.restore(&bytes).unwrap();
            assert!(restored
                .reconcile(&current)
                .unwrap_err()
                .contains("identity"));
            let mut timeline = host();
            restored.apply(&mut timeline);
            assert_eq!(timeline.tracks[0].volume, 1.0, "未解决身份不套用临时序号");
            assert!(restored.needs_rebind);
        }
        // live 空轨可能是 mute，沿已确认的身份保留；上述冷恢复仍拒绝空/歧义身份。
        state
            .reconcile(&BTreeMap::from([("track".into(), vec![])]))
            .unwrap();
        assert_eq!(state.bindings, original);
        assert_eq!(state.tracks[0].volume, 0.25);
    }

    /// **T-D1：多一条 region 不该让整条轨的身份失效。**
    ///
    /// 【为什么这是症状三的主回归】保存的身份是"这条轨上所有 region 的对"。宿主分割
    /// 一次就多一条，而旧判据要求逐项相等 —— 于是存档从此再也合不进来，用户每次编辑
    /// 都看到"没能读回上次保存的参数"。交集唯一时接受，才符合"身份是同一批源"的事实。
    /// **这一轮看不到的轨必须留着数据，而不是被删掉。**
    ///
    /// 【为什么这是"移动一下 item / 切个屏回来，参数全没了"的回归测试】轨道 id 来自
    /// 宿主的 **realtime key**，而宿主重建 region sequence 时它必然改变。旧实现在
    /// live 分支里对"查不到的旧轨"直接 `continue` ⇒ 不建 mapping ⇒ 下面被 filter 掉。
    /// 删除是**不可逆**的数据销毁；保留只让这条记录这一轮不参与投影。
    #[test]
    fn a_temporarily_missing_track_keeps_its_parameters() {
        let mut state = EditState {
            params: BTreeMap::from([("a".to_owned(), params_fixture())]),
            tracks: vec![track_fixture("a")],
            bindings: BTreeMap::from([("a".to_owned(), vec![("mod-a".into(), "src".into())])]),
            ..EditState::default()
        };
        // 宿主这一轮只交出了另一条轨（或者什么都没交出来）。
        let current = TrackBindings::from([(
            "other".to_owned(),
            vec![("mod-b".to_owned(), "src".to_owned())],
        )]);
        state.reconcile(&current).unwrap();
        assert!(state.params.contains_key("a"), "数据必须留着");
        assert!(state.tracks.iter().any(|track| track.id == "a"));
        assert!(state.unbound.contains("a"), "留着但不套用");
        // `apply` 必须跳过它：猜归属比"这一轮不显示"严重得多。
        let mut host = host();
        host.tracks.push(track_fixture("a"));
        state.apply(&mut host);
        assert!(!host.params_by_root_track.contains_key("a"));
    }

    /// **宿主重建 region sequence 时，根轨是"改名"而不是"被删"。**
    ///
    /// 【为什么这条是"分割后整轨掉回默认"的回归】根轨 id 来自宿主的 realtime key，
    /// 重建序列时必然改变。旧实现把它当成"轨被删了"：数据留着、这一轮不套用 ——
    /// 于是新 id 上没有旧数组，投影一旦不完整，`merge_root_projection` 的"新根整份
    /// 装入"就会把一条默认值数组盖到整条轨上。
    #[test]
    fn a_rebuilt_sequence_renames_the_track_instead_of_unbinding() {
        let mut edited = host();
        edited.tracks[0].volume = 0.25;
        let mut state = EditState::default().merge(&host(), &edited, 0).unwrap();
        state.params.insert("track".to_owned(), params_fixture());
        state
            .reconcile(&BTreeMap::from([(
                "track".into(),
                vec![("mod".into(), "source".into())],
            )]))
            .unwrap();
        let revision = state.revision;

        // 宿主销毁并重建了序列：身份不变，id 变了。
        let current = BTreeMap::from([(
            "track-rebuilt".into(),
            vec![("mod".into(), "source".into())],
        )]);
        state.reconcile(&current).unwrap();

        assert!(state.unbound.is_empty(), "这不是'认不出'，是'改名'");
        assert!(state.params.contains_key("track-rebuilt"));
        assert!(state.tracks.iter().any(|track| track.id == "track-rebuilt"));
        assert_eq!(state.tracks[0].volume, 0.25, "值必须跟着走");
        assert!(
            state.revision > revision,
            "改名必须推进 revision，让下一次读重新拿一份带新键的基线"
        );
    }

    /// **两条候选同样像时仍然不猜**（红线与冷恢复一致）。
    #[test]
    fn a_rebuilt_sequence_with_two_equal_candidates_is_still_refused() {
        let mut edited = host();
        edited.tracks[0].volume = 0.25;
        let mut state = EditState::default().merge(&host(), &edited, 0).unwrap();
        state
            .reconcile(&BTreeMap::from([(
                "track".into(),
                vec![("mod".into(), "source".into())],
            )]))
            .unwrap();
        let current = BTreeMap::from([
            ("one".to_owned(), vec![("mod".into(), "source".into())]),
            ("two".to_owned(), vec![("mod".into(), "source".into())]),
        ]);
        state.reconcile(&current).unwrap();
        assert!(state.unbound.contains("track"), "平局必须留在 unbound");
        assert!(!state.params.contains_key("one"));
        assert!(!state.params.contains_key("two"));
    }

    /// **一张空的绑定图不是证据**：它只说明"这一轮什么都没看到"。
    #[test]
    fn an_empty_binding_graph_never_erases_the_edit_state() {
        let state = EditState {
            params: BTreeMap::from([("a".to_owned(), params_fixture())]),
            tracks: vec![track_fixture("a")],
            bindings: BTreeMap::from([("a".to_owned(), vec![("mod-a".into(), "src".into())])]),
            ..EditState::default()
        };
        let mut live = state.clone();
        live.reconcile(&TrackBindings::new()).unwrap();
        assert_eq!(live.params.len(), 1, "空图不得清空参数");
        assert_eq!(live.tracks.len(), 1);
        assert!(live.unbound.is_empty(), "什么都没看到 ≠ 认不出这一条");
    }
    #[test]
    fn an_extra_region_does_not_invalidate_the_track_identity() {
        let mut edited = host();
        edited.tracks[0].volume = 0.25;
        let mut state = EditState::default().merge(&host(), &edited, 0).unwrap();
        state
            .reconcile(&BTreeMap::from([(
                "track".into(),
                vec![("mod".into(), "source".into())],
            )]))
            .unwrap();
        let bytes = state.encode().unwrap();
        let mut restored = EditState::default();
        restored.restore(&bytes).unwrap();
        // 宿主这次交付了**两条**同源 region（分割后的形状）。
        let current = BTreeMap::from([(
            "track".into(),
            vec![
                ("mod".into(), "source".into()),
                ("mod-2".into(), "source".into()),
            ],
        )]);
        restored.reconcile(&current).unwrap();
        assert_eq!(restored.tracks[0].volume, 0.25);
        assert!(!restored.needs_rebind);
    }

    /// **T-D2：modification 被宿主重建、源没变时，按源唯一匹配。**
    ///
    /// 【为什么要这一档】REAPER 重建 item 会给新的 modification id，而音频源还是同一个
    /// 文件。只按 (modification, source) 对匹配等于"每次重建都失联"；只按源匹配又要
    /// 防止同一文件被两条轨共用 —— 所以只在唯一最大时接受。
    #[test]
    fn a_rebuilt_modification_still_matches_by_source_when_unique() {
        let mut edited = host();
        edited.tracks[0].volume = 0.25;
        let mut state = EditState::default().merge(&host(), &edited, 0).unwrap();
        state
            .reconcile(&BTreeMap::from([(
                "track".into(),
                vec![("mod".into(), "source".into())],
            )]))
            .unwrap();
        let bytes = state.encode().unwrap();
        let mut restored = EditState::default();
        restored.restore(&bytes).unwrap();
        let current = BTreeMap::from([(
            "track".into(),
            vec![("mod-rebuilt".into(), "source".into())],
        )]);
        restored.reconcile(&current).unwrap();
        assert_eq!(restored.tracks[0].volume, 0.25);
    }

    /// **T-D1 的反面：两条轨并列最大时仍然拒绝。**
    ///
    /// 【为什么必须有这一条】放宽"集合相等"之后，唯一还能保护用户的是"平局不猜"。
    /// 两个候选同样像，说明这一轮的图不足以区分它们。
    #[test]
    fn equal_overlap_between_two_tracks_is_still_refused() {
        let mut edited = host();
        edited.tracks[0].volume = 0.25;
        let mut state = EditState::default().merge(&host(), &edited, 0).unwrap();
        // 保存的是**两条** region。
        state
            .reconcile(&BTreeMap::from([(
                "track".into(),
                vec![
                    ("mod".into(), "source".into()),
                    ("mod-2".into(), "source-2".into()),
                ],
            )]))
            .unwrap();
        let bytes = state.encode().unwrap();
        let mut restored = EditState::default();
        restored.restore(&bytes).unwrap();
        // 现场拆成两条轨，各带其中一条 —— 交集都是 1、没有任何一条"逐项相等"，
        // 所以必须拒绝（"挑一个"等于把参数挂到别人的轨上）。
        let current = BTreeMap::from([
            ("a".into(), vec![("mod".into(), "source".into())]),
            ("b".into(), vec![("mod-2".into(), "source-2".into())]),
        ]);
        let error = restored.reconcile(&current).unwrap_err();
        assert!(error.contains("identit"), "{error}");
        assert!(restored.needs_rebind, "拒绝后必须保留待绑标记");
    }

    #[test]
    fn live_membership_change_updates_saved_identity_and_legacy_nonempty_state_is_rejected() {
        let mut edited = host();
        edited.tracks[0].volume = 0.25;
        let mut state = EditState::default().merge(&host(), &edited, 0).unwrap();
        let mut identity =
            BTreeMap::from([("track".into(), vec![("mod-one".into(), "source".into())])]);
        state.reconcile(&identity).unwrap();
        identity
            .get_mut("track")
            .unwrap()
            .push(("mod-two".into(), "source".into()));
        state.reconcile(&identity).unwrap();
        assert_eq!(state.tracks[0].volume, 0.25);
        assert_eq!(state.bindings["track"].len(), 2);
        // 第 1 代（按会话轨序号索引、没有持久身份）必须被明确拒绝 —— 它现在走的是
        // "版本不等于当前代际"那一条，而不是一条单独的 legacy 分支（那条分支永远
        // 到不了：版本检查在它之前就返回了）。
        let mut legacy = crate::state_codec::decode(&state.encode().unwrap()).unwrap();
        legacy["version"] = serde_json::json!(1);
        let error = state.restore(&repack(&legacy)).unwrap_err();
        assert!(error.contains("cannot be read"), "{error}");
        assert_eq!(state.revision, 1, "拒绝旧state保留现有编辑");
    }

    /// **【第五轮】存档只有一个版本号，别的代际一律拒绝并给出可行动的话。**
    ///
    /// VST 版从未发布 ⇒ 没有需要兼容的旧存档 ⇒ 版本阶梯与全部迁移都已删除。
    /// 这条用例同时钉住"写的是**当前**版本号"与"读别的代际时不静默"。
    ///
    /// 【为什么断言改成 `STATE_VERSION` 而不是字面量】上一轮把字面量 1 写死在这里，
    /// 而 `restore` 又把 `version == 1` 当成旧格式拒绝 —— 两边各自"正确"，合起来
    /// 就是 `restore(encode(s))` 永远失败（用户：存档一次、参数线回退一次）。
    /// 断言直接引用常量，这类自相矛盾就不可能再被"两边都通过"掩盖。
    #[test]
    fn a_foreign_state_version_is_rejected_with_an_actionable_message() {
        let mut state = EditState::default();
        let value = crate::state_codec::decode(&state.encode().unwrap()).unwrap();
        assert_eq!(
            value["version"].as_u64(),
            Some(EditState::STATE_VERSION),
            "存档必须写当前版本号"
        );
        // 旧 v11 载荷（开发者机子上可能存在）：明确拒绝，且**不覆盖**在线状态。
        let mut legacy = value.clone();
        legacy["version"] = serde_json::json!(11);
        let error = state.restore(&repack(&legacy)).unwrap_err();
        assert!(error.contains("cannot be read"), "{error}");
        assert!(error.contains("no migration"), "{error}");
        // 缺版本：同样是拒绝（version 0 != STATE_VERSION）。
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove("version");
        assert!(state
            .restore(&repack(&missing))
            .unwrap_err()
            .contains("cannot be read"));
    }

    fn params_fixture() -> TrackParamsState {
        serde_json::from_value(serde_json::json!({"frame_period_ms": 5.0})).unwrap()
    }
    fn track_fixture(id: &str) -> Track {
        serde_json::from_value(serde_json::json!({"id": id, "name": id, "order": 0})).unwrap()
    }

    /// **I3-3：往返对称 —— 任意一份编辑都必须能被自己读回来。**
    ///
    /// 【为什么这条曾经不成立】`encode` 与 `restore` 对"没有身份"用了两套严格度：
    /// 写的那一侧允许 `reconcile` 留下空绑定，读的那一侧却要求每条都有非空绑定，
    /// 于是 `restore(encode(s))` 对 `s` 报错。而 `encode` 自己也会因为同一条记录
    /// 失败 —— 它的调用方 `encode_archive` 把失败降级成**空载荷**，宿主据此把用户的
    /// 全部参数写成"没有编辑"。一条空轨就足够触发：它没有 region ⇒ 没有身份。
    #[test]
    fn encode_then_restore_round_trips_every_key() {
        let mut state = EditState::default();
        for id in ["T_empty", "T_a", "T_b"] {
            state.tracks.push(track_fixture(id));
            state.params.insert(id.to_owned(), params_fixture());
        }
        state
            .bindings
            .insert("T_a".into(), vec![("m1".into(), "s1".into())]);
        state
            .bindings
            .insert("T_b".into(), vec![("m2".into(), "s2".into())]);
        let bytes = state.encode().expect("一条空轨不得让整份存档失败");
        let mut restored = EditState::default();
        restored
            .restore(&bytes)
            .expect("自己写的存档必须自己读得回来");
        let keys = |value: &EditState| value.params.keys().cloned().collect::<BTreeSet<_>>();
        assert_eq!(keys(&restored), keys(&state));
        assert_eq!(restored.tracks.len(), state.tracks.len());
        assert_eq!(
            restored.unbound,
            BTreeSet::from(["T_empty".to_owned()]),
            "只有真正没有身份的那一条进 unbound"
        );
        // 再存一次仍然带着全部三条（数据不因"认不出是谁的"而被丢掉）。
        let again = EditState::default().encode().unwrap();
        assert!(!again.is_empty());
        assert_eq!(restored.params.len(), 3);
    }

    /// **音高来源键必须跨两个 id 空间**。
    ///
    /// 写入口是编辑器时间线（clip/take id 带 `hfs-ui-{pid}-{n}-` 前缀），读入口是
    /// 文档时间线（宿主裸身份）。键一旦按写入侧的形状存下来，读入口就永远查不到 ——
    /// 用户看到的是"把 MIDI Take 转成音高参考块，下一次刷新又变回 MIDI Take"。
    #[test]
    fn pitch_source_keys_are_identical_across_editor_and_document_id_spaces() {
        let editor_clip = "hfs-ui-4242-7-ara-item-{11111111-2222-3333-4444-555555555555}";
        let editor_take = "hfs-ui-4242-7-{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}";
        let document_clip = "ara-item-{11111111-2222-3333-4444-555555555555}";
        let document_take = "{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}";
        assert_eq!(
            midi_take_key(editor_clip, editor_take),
            midi_take_key(document_clip, document_take),
            "同一份设置必须落在同一个键上"
        );
        assert_eq!(
            midi_clip_pitch_source_key(editor_clip),
            midi_clip_pitch_source_key(document_clip)
        );
        assert_ne!(
            midi_clip_pitch_source_key(document_clip),
            midi_take_key(document_clip, document_take),
            "片段级默认来源与 take 级显式选择是两把键，不得混同"
        );
    }

    /// **I3-3 的另一半：没有身份的条目不得被"套用"到一条同名的 live 轨上。**
    ///
    /// 【为什么这条是红线】`ara-track-N` 是会话内的槽位号，跨会话并不稳定。
    /// 按它猜归属会把参数挂到别人的轨道上 —— 那比"少恢复一条"严重得多。
    /// 正确的处置是：数据留着、不套用、在诊断里报成 `unbound=N`。
    #[test]
    fn a_track_without_regions_is_kept_but_never_applied_by_slot_number() {
        let mut state = EditState::default();
        state.tracks.push(track_fixture("ara-track-2"));
        state.tracks[0].volume = 0.25;
        state
            .params
            .insert("ara-track-2".to_owned(), params_fixture());
        // live 图：这条轨存在，但没有任何 region ⇒ 身份是空向量，存档里也没有记录。
        state
            .reconcile(&BTreeMap::from([("ara-track-2".into(), vec![])]))
            .expect("没有身份不是失败");
        assert!(state.unbound.contains("ara-track-2"));
        assert!(state.bindings.is_empty(), "不得凭空造一个身份");
        assert_eq!(state.params.len(), 1, "数据必须留着");
        state.encode().expect("存档必须成功");
        let mut timeline: TimelineState = serde_json::from_value(serde_json::json!({
            "tracks": [{"id": "ara-track-2", "name": "t", "order": 0}],
            "clips": [], "bpm": 120, "project_sec": 1
        }))
        .unwrap();
        state.apply(&mut timeline);
        assert_eq!(timeline.tracks[0].volume, 1.0, "按槽位号猜归属是红线");
        assert!(timeline.params_by_root_track.is_empty());
    }

    /// 存档只写项目时间 authority：显示数组/旧 atlas 不得回灌成编辑。
    #[test]
    fn round_trip_keeps_explicit_runs_and_drops_display_arrays() {
        let mut state = EditState::default();
        state.tracks.push(track_fixture("track"));
        state
            .authority
            .write_range("track", "pitch", 2, &[61.0, 62.0], &[true, true], 0.0)
            .unwrap();
        state.params.insert(
            "track".into(),
            TrackParamsState {
                frame_period_ms: 5.0,
                pitch_edit: vec![99.0; 8],
                ..Default::default()
            },
        );
        let bytes = state.encode().unwrap();
        let value = crate::state_codec::decode(&bytes).unwrap();
        assert_eq!(value["version"].as_u64(), Some(EditState::STATE_VERSION));
        assert!(
            value["edits"]["atlas"]["authorities"]
                .as_object()
                .is_none_or(|map| map.is_empty()),
            "authority 存在时 atlas 不得再写"
        );
        assert!(
            value["edits"]["params"]["track"]["pitch_edit"]
                .as_array()
                .is_none_or(Vec::is_empty),
            "显示数组不得进入存档"
        );
        let mut restored = EditState::default();
        restored.restore(&bytes).unwrap();
        assert_eq!(
            restored.authority.roots["track"].runs["pitch_edit"][0].values,
            [61.0, 62.0]
        );
        assert_eq!(
            restored.authority.roots["track"].runs["pitch_edit"][0]
                .placement
                .start_sec,
            0.01
        );
    }

    #[test]
    fn duplicate_saved_track_identities_cannot_collapse_into_one_rebuilt_track() {
        let mut edited = host();
        edited.tracks[0].volume = 0.25;
        let mut state = EditState::default().merge(&host(), &edited, 0).unwrap();
        let identity = vec![("mod".into(), "source".into())];
        state
            .reconcile(&BTreeMap::from([("track".into(), identity.clone())]))
            .unwrap();
        let mut saved = crate::state_codec::decode(&state.encode().unwrap()).unwrap();
        let mut duplicate = saved["edits"]["tracks"][0].clone();
        duplicate["id"] = serde_json::json!("other-old-track");
        saved["edits"]["tracks"]
            .as_array_mut()
            .unwrap()
            .push(duplicate);
        saved["edits"]["bindings"]["other-old-track"] = serde_json::to_value(&identity).unwrap();
        let mut restored = EditState::default();
        restored.restore(&repack(&saved)).unwrap();
        assert!(
            restored
                .reconcile(&BTreeMap::from([("new-track".into(), identity)]))
                .is_err(),
            "保存数据中的重复身份不能合并串轨"
        );
        assert!(restored.needs_rebind);
    }

    /// **提交闸不能把客户端没提到的静态参数抹掉**（第五轮 P1 的三态合并）。
    ///
    /// 【回归对象】`merge_params` 此前整份克隆 `incoming.extra_params`，而条目本身
    /// 是清表之后 `or_default()` 造出来的 —— 客户端只送来它关心的那几个键时，其余
    /// 设置会被一起抹掉。症状与"显示合成丢参数"完全相同：开关自己弹回去。
    #[test]
    fn a_commit_keeps_static_parameters_it_was_not_told_about() {
        let host = host();
        let mut state = EditState::default();
        let mut existing = TrackParamsState::default();
        existing.extra_params.insert("breath_enabled".into(), 1.0);
        existing.extra_params.insert("synth_mode".into(), 2.0);
        state.params.insert("track".into(), existing);

        // 客户端只送来 synth_mode 一项。
        let mut client = host.clone();
        let mut sent = TrackParamsState {
            frame_period_ms: 5.0,
            ..Default::default()
        };
        sent.extra_params.insert("synth_mode".into(), 3.0);
        client.params_by_root_track.insert("track".into(), sent);
        let merged = state.merge(&host, &client, 0).unwrap();
        assert_eq!(
            merged.params["track"].extra_params.get("synth_mode"),
            Some(&3.0)
        );
        assert_eq!(
            merged.params["track"].extra_params.get("breath_enabled"),
            Some(&1.0),
            "客户端没提到的键被抹掉了"
        );
    }

    /// 显式删除是唯一的移除方式，且删除意图不残留到在线状态上。
    #[test]
    fn an_explicit_removal_is_the_only_way_to_drop_a_static_parameter() {
        let host = host();
        let mut state = EditState::default();
        let mut existing = TrackParamsState::default();
        existing.extra_params.insert("breath_enabled".into(), 1.0);
        existing.extra_params.insert("synth_mode".into(), 2.0);
        state.params.insert("track".into(), existing);

        let mut client = host.clone();
        let mut sent = TrackParamsState {
            frame_period_ms: 5.0,
            ..Default::default()
        };
        sent.extra_params_removed.insert("breath_enabled".into());
        client.params_by_root_track.insert("track".into(), sent);
        let merged = state.merge(&host, &client, 0).unwrap();
        assert!(
            !merged.params["track"]
                .extra_params
                .contains_key("breath_enabled"),
            "显式删除必须生效"
        );
        assert_eq!(
            merged.params["track"].extra_params.get("synth_mode"),
            Some(&2.0)
        );
        assert!(
            merged.params["track"].extra_params_removed.is_empty(),
            "删除意图只对本次合并有效，不得落到在线状态上"
        );
    }

    /// **同一份内容必须编码成同一串字节**（第五轮 P2 的判据基础）。
    ///
    /// 【为什么这条是正确性而不是性能】`restore_digest` 是"这份载荷与在线状态是否
    /// 相同"的判据，而那个问题决定一次宿主撤销回放要不要覆盖在线权威。`HashMap`
    /// 的迭代顺序每个实例各不相同，不排序就会让同一份内容排出两串不同的字节 ——
    /// 一次**回退**于是会被判成一次**前进**。
    #[test]
    fn the_state_digest_does_not_depend_on_map_insertion_order() {
        fn state(order: [&str; 3]) -> EditState {
            let mut state = EditState::default();
            let mut params = TrackParamsState {
                frame_period_ms: 5.0,
                ..Default::default()
            };
            for key in order {
                params.extra_params.insert(key.to_string(), 1.0);
            }
            state.params.insert("track".into(), params);
            state
        }
        let forward = state(["breath_enabled", "synth_mode", "hifigan_tension"]);
        let backward = state(["hifigan_tension", "synth_mode", "breath_enabled"]);
        assert_eq!(
            forward.encode().unwrap(),
            backward.encode().unwrap(),
            "同一份内容排出了两串不同的字节 —— 摘要从此不能当判据"
        );
    }
}

/// 存档体积与**编辑量**成正比，与工程长度无关。
///
/// # 这三个预算为什么必须断言
///
/// 旧载荷里三个 19,300 样本的默认数组占了 251 KB（一份 96.5 秒的工程）。
/// 没有预算就一定会再长回去：任何"顺手把某个缓存也存一下"的改动都不会有人拦住。
/// 预算写成断言，越界的那一刻就有一条失败的测试指着它。
#[cfg(test)]
mod budget_tests {
    use super::*;

    /// 10 分钟 × 5 毫秒 = 120,000 帧 —— 正是"整份工程长度的默认数组"。
    const TEN_MINUTE_FRAMES: usize = 120_000;

    fn silent_ten_minute_state(points: Option<usize>) -> EditState {
        let mut state = EditState::default();
        let mut params = TrackParamsState {
            frame_period_ms: 5.0,
            // 【旧载荷的形状】三条曲线都是**满长度**，值全是默认值。
            pitch_edit: vec![0.0; TEN_MINUTE_FRAMES],
            tension_edit: vec![0.0; TEN_MINUTE_FRAMES],
            ..Default::default()
        };
        params
            .extra_curves
            .insert("dyn".to_owned(), vec![-1.0; TEN_MINUTE_FRAMES]);
        if let Some(points) = points {
            // 用户在 10 分钟里画了 `points` 个音高帧。
            for frame in 0..points.min(TEN_MINUTE_FRAMES) {
                params.pitch_edit[frame] = 60.0 + (frame % 12) as f32;
            }
        }
        state.params.insert("track".into(), params);
        state
    }

    /// **S1**：10 分钟、无用户编辑 ⇒ < 8 KiB。
    #[test]
    fn an_unedited_ten_minute_project_saves_under_eight_kib() {
        let bytes = silent_ten_minute_state(None).encode().unwrap();
        assert!(
            bytes.len() < 8 * 1024,
            "默认曲线不得进入存档，实际 {} 字节",
            bytes.len()
        );
    }

    /// **S2**：10 分钟、10,000 个用户音高点 ⇒ < 256 KiB。
    #[test]
    fn ten_thousand_user_points_save_under_a_quarter_megabyte() {
        let bytes = silent_ten_minute_state(Some(10_000)).encode().unwrap();
        assert!(
            bytes.len() < 256 * 1024,
            "一万个用户点必须装得下，实际 {} 字节",
            bytes.len()
        );
    }

    /// **S3**：超过 4 MiB 返回可操作错误，不静默截断。
    #[test]
    fn an_oversized_payload_is_refused_instead_of_truncated() {
        let mut state = EditState::default();
        let mut params = TrackParamsState {
            frame_period_ms: 5.0,
            ..Default::default()
        };
        // 500 万个随机点：deflate 压不动，必然越界。
        params.pitch_edit = (0..5_000_000)
            .map(|index| ((index as f32) * 0.618_034).sin() * 12.0)
            .collect();
        state.params.insert("track".into(), params);
        let error = state.encode().unwrap_err();
        assert!(error.contains("budget"), "{error}");
    }

    /// 空载荷小、且是**当前**版本。
    #[test]
    fn an_empty_payload_is_small_and_current() {
        let bytes = empty_state_payload();
        assert!(!bytes.is_empty());
        // 容器头 9 字节 + 一份最小 JSON（`{"version":5,"edits":…}`）。
        assert!(
            bytes.len() < 256,
            "空载荷不应超过 256 字节，实际 {}",
            bytes.len()
        );
        let value = crate::state_codec::decode(&bytes).unwrap();
        assert_eq!(value["version"].as_u64(), Some(EditState::STATE_VERSION));
    }

    /// 默认数组不进存档；用户曲线以**稀疏 run**进。
    #[test]
    fn default_curves_are_dropped_and_user_curves_become_runs() {
        let state = silent_ten_minute_state(Some(4));
        let bytes = state.encode().unwrap();
        let value = crate::state_codec::decode(&bytes).unwrap();
        let params = &value["edits"]["params"]["track"];
        assert!(
            params["pitch_edit"].as_array().is_none_or(Vec::is_empty),
            "显示数组不得进入存档"
        );
        assert!(
            params["extra_curves"]["dyn"]
                .as_array()
                .is_none_or(Vec::is_empty),
            "默认的 dyn 不得进入存档"
        );
        let runs = &value["edits"]["authority"]["roots"]["track"]["runs"]["pitch_edit"];
        assert_eq!(runs.as_array().map(Vec::len), Some(1), "四个点是一条 run");
        assert_eq!(runs[0]["values"].as_array().map(Vec::len), Some(4));
    }
}
