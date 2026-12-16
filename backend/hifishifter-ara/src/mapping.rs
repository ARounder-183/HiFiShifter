//! ARA 文档模型 → `TimelineState` 映射。
//!
//! 这是探针 Task 3 验证过的映射的产品化版本：落点是本体真实的
//! [`TimelineState`]（经 `hifishifter_kernel` 暴露），不是影子结构。
//!
//! 与探针版本的唯一功能差别：`AraPlaybackRegion` 多了 `region_sequence_index`，
//! 对应真实 ARA 里 `createPlaybackRegion` 自带的 sequence 参数。有它就按它归属，
//! 没有才退回"按各序列声明的 region 数量顺序切分"（Task 1 的 dump 缺这条边，
//! 探针只能那样做）。
//!
//! 已知丢失字段见 [`LOST_FIELDS`]：ARA 表达不到的输入一律**显式降级**，
//! 不允许悄悄填默认值。

use hifishifter_kernel::editor::assembly::{RegionRow, TrackRow};
use hifishifter_kernel::state::TimelineState;
use serde::Deserialize;
use std::collections::HashMap;

/// ARA 文档（对应探针 Task 1 采集的 JSON 形状）。
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AraDocument {
    /// 宿主给出的文档名。
    #[serde(default, rename = "documentName")]
    pub document_name: String,
    /// **工程（文档）采样率**，由宿主经 ARA 的 companion API（VST3 `ProcessSetup`）
    /// 通报。ARA 本体的 `ARADocumentProperties` 只有 `structSize` 与 `name`，没有采样率，
    /// 因此这一项是插件从 VST3 侧补进来的，**不是** ARA 结构体字段。
    ///
    /// `None` / `0` / 非有限值都当作"未知"，映射层随即退回推导或夹窗口。
    #[serde(default, skip)]
    pub project_sample_rate: Option<f64>,
    /// 宿主托管的音频源。
    #[serde(default, rename = "audioSources")]
    pub audio_sources: Vec<AraAudioSource>,
    /// 音乐上下文及其 region sequence（≈ 轨道）。
    #[serde(default, rename = "musicalContexts")]
    pub musical_contexts: Vec<AraMusicalContext>,
    /// 音频修改（≈ Take）。
    #[serde(default, rename = "audioModifications")]
    pub audio_modifications: Vec<AraAudioModification>,
    /// 播放区间（≈ Clip）。
    #[serde(default, rename = "playbackRegions")]
    pub playback_regions: Vec<AraPlaybackRegion>,
    /// 每个 region sequence 的宿主句柄，**与扁平序列顺序一一对应**（0 = 已销毁）。
    ///
    /// 【为什么不放进 `AraRegionSequence`】序列属性里没有句柄（ARA 的
    /// `ARARegionSequenceProperties` 只有 name / orderIndex / color），能拿到稳定
    /// 令牌的只有 `createRegionSequence` 的 model-ref key。它与 `region_sequence_index`
    /// 共用同一套扁平下标，两者对齐才能把"region 身上的旧下标"翻译成"它真正所属的
    /// 序列槽位"。
    #[serde(default, skip)]
    pub sequence_refs: Vec<u64>,
}

/// 一个 `ARAAudioSource`。
#[derive(Debug, Clone, Deserialize)]
pub struct AraAudioSource {
    /// 稳定 id —— REAPER 实测就是素材绝对路径。
    #[serde(rename = "persistentID")]
    pub persistent_id: String,
    /// 显示名。
    #[serde(default)]
    pub name: Option<String>,
    /// 源采样率。
    #[serde(default, rename = "sampleRate")]
    pub sample_rate: f64,
    /// 源样本数。
    #[serde(default, rename = "sampleCount")]
    pub sample_count: i64,
    /// 源时长（秒）。
    #[serde(default, rename = "durationSeconds")]
    pub duration_seconds: f64,
    /// 声道数。
    #[serde(default, rename = "channelCount")]
    pub channel_count: i32,
    /// 宿主是否已授予样本访问权。
    #[serde(default, rename = "sampleAccessEnabled")]
    pub sample_access_enabled: bool,
    /// 宿主是否因 undo/离线把源停用（`deactivateAudioSourceForUndoHistory(true)`）。
    ///
    /// 【为什么与 `sample_access_enabled` 分开】两者是正交的：宿主可以只关闭访问
    /// 而不把源放进 undo 历史，也可以只停用而保留访问。把两者折成一个布尔会让
    /// "重新激活"无法恢复正确的读取状态。
    #[serde(default, rename = "deactivated")]
    pub deactivated: bool,
}

/// 一个 `ARAMusicalContext`。
#[derive(Debug, Clone, Deserialize)]
pub struct AraMusicalContext {
    /// 上下文名。
    #[serde(default)]
    pub name: Option<String>,
    /// 上下文内的 region sequence。
    #[serde(default, rename = "regionSequences")]
    pub region_sequences: Vec<AraRegionSequence>,
}

/// 一个 `ARARegionSequence`（≈ 轨道）。
///
/// 【为什么没有 persistentID 字段】`ARARegionSequenceProperties` 只有 name / orderIndex /
/// musicalContextRef / color（`ARAInterface.h:775-793`）—— **没有** persistentID。
/// 序列身份取自宿主的 model-ref key，由 `ModelHandle` 经 `MappingIdentities` 传入。
#[derive(Debug, Clone, Deserialize)]
pub struct AraRegionSequence {
    /// 序列名 —— REAPER 实测就是轨道名。
    #[serde(default)]
    pub name: Option<String>,
    /// 序号。
    #[serde(default, rename = "orderIndex")]
    pub order_index: i32,
    /// 宿主给的序列颜色（`#rrggbb`）。
    ///
    /// 【为什么值得透传】`ARARegionSequenceProperties::color` 是 ARA 2.0 Draft 就有的
    /// 字段（`ARAInterface.h:793`），而轨道颜色是用户在宿主里**自己设的**、有意义的
    /// 视觉身份。此前它被解析后即丢弃，插件里的轨道全是默认色 —— 多轨工程里认不出谁是谁。
    #[serde(default)]
    pub color: Option<String>,
    /// 该序列下的 region 数量；`region_sequence_index` 缺席时用它切分。
    #[serde(default, rename = "playbackRegionCount")]
    pub playback_region_count: i64,
}

/// 一个 `ARAAudioModification`（≈ Take）。
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AraAudioModification {
    /// 稳定 id。
    #[serde(rename = "persistentID")]
    pub persistent_id: String,
    /// 所属源的稳定 id。
    #[serde(rename = "audioSourcePersistentID")]
    pub audio_source_persistent_id: String,
}

/// 一个 `ARAPlaybackRegion`（≈ Clip）。
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AraPlaybackRegion {
    /// 区间名。
    #[serde(default)]
    pub name: Option<String>,
    /// 所属源的稳定 id。
    #[serde(rename = "audioSourcePersistentID")]
    pub audio_source_persistent_id: String,
    /// 所属修改的稳定 id。
    #[serde(rename = "audioModificationPersistentID")]
    pub audio_modification_persistent_id: String,
    /// **真实 ARA 自带的归属边**：该 region 属于第几个 region sequence。
    /// 探针的 dump 没有这一项，因此允许缺席。
    #[serde(default, rename = "regionSequenceIndex")]
    pub region_sequence_index: Option<usize>,
    /// 宿主给的 region sequence 句柄（`ARARegionSequenceRef` 的原始地址）。
    ///
    /// 【为什么需要它】`region_sequence_index` 是**扁平位置下标**：宿主销毁一条
    /// 序列再建一条时，新序列换 slot、换 key，而存活 region 仍带着旧下标。按位置
    /// 归属会让同一批 clip 分裂到两个 track id（用户看到"分割后多出一条轨"）。
    /// 句柄在文档内稳定，按它重新解析才能把 region 钉回它真正的序列。
    #[serde(default, rename = "regionSequenceRef")]
    pub sequence_model_ref: Option<u64>,
    /// 在修改时间轴上的起点（秒）。
    #[serde(default, rename = "startInModificationTime")]
    pub start_in_modification_time: f64,
    /// 在修改时间轴上的长度（秒）。
    #[serde(default, rename = "durationInModificationTime")]
    pub duration_in_modification_time: f64,
    /// 在播放时间轴上的起点（秒）。
    #[serde(default, rename = "startInPlaybackTime")]
    pub start_in_playback_time: f64,
    /// 在播放时间轴上的长度（秒）。
    #[serde(default, rename = "durationInPlaybackTime")]
    pub duration_in_playback_time: f64,
    /// 宿主是否真的启用了时间拉伸。
    #[serde(default, rename = "isTimestretchEnabled")]
    pub is_timestretch_enabled: bool,
    /// 区间头部是否有基于内容的淡化。
    #[serde(default, rename = "hasContentBasedFadeAtHead")]
    pub has_content_based_fade_at_head: bool,
    /// 区间尾部是否有基于内容的淡化。
    #[serde(default, rename = "hasContentBasedFadeAtTail")]
    pub has_content_based_fade_at_tail: bool,
}

/// ARA 的 playback transformation / region 结构**表达不到**、但渲染需要的输入。
///
/// 【这一层现在是什么】每一项都在**存在原生宿主扩展时**由宿主只读查询补回来：
///
/// | 字段 | 补回它的地方 |
/// |---|---|
/// | [`LostField::Reversed`] | `project_host_take_facts_locked`（`PCM_Source_GetSectionInfo` 的方向位） |
/// | [`LostField::FadeShapeAndCurvature`] | `project_ui_fades_locked`（`D_FADE*DIR` / `_NEW`） |
/// | [`LostField::FadeLength`] | `project_ui_fades_locked`（`D_FADE*LEN`） |
/// | [`LostField::LoopSource`] | `project_host_take_facts_locked`（item 级 `B_LOOPSRC`） |
/// | [`LostField::ItemGain`] | `display_item_gain`（`D_VOL`） |
/// | [`LostField::TempoMap`] | 宿主 ARA 音乐上下文的 `Tempo` / `BarSignatures` 内容（`read_host_musical_content`）；读不到时退回 VST3 `ProcessContext` 的单点 tempo |
/// | [`LostField::SourceFileFingerprint`] | `Clip::source_file_fingerprint`（宿主文件名 + 内容版本） |
///
/// 【TempoMap 现在怎么补】`create_musical_context` 与 `update_musical_context_content`
/// 调 `read_host_musical_content` 读入宿主的 `Tempo` / `BarSignatures`，存进
/// `DocumentSession::host_tempo_map`。投影（`project_plugin_musical_context_locked`）
/// 按每个音阶点的**位置**取该处的宿主 BPM 与拍号，而不是全曲一个值；该 map 同时是
/// 投影缓存键的一部分，因此宿主变速会立刻重建网格。读不到内容时退回
/// `ProcessContext` 的单点 tempo（`host_meter`），行为与改动前一致。
///
/// 秒域换算不受影响 —— 曲线 basis 存源坐标，与 tempo 无关。
///
/// 【关键限定：这张表的补回点全是**原生扩展**】ARA 2.x 本身**没有**方向位、循环源、
/// 声道模式、item 增益这些概念（`ARAPlaybackRegion` 只给四段几何、`isTimestretchEnabled`
/// 与两个 content-based fade 布尔）。因此在**只提供 ARA 的宿主**（Studio One / Cubase /
/// Nuendo / Logic …）上，上表每一行都**补不回来** —— 插件会以安全默认渲染（正放 /
/// 不循环 / 声道模式 0 / 无 item 增益），而不是拿到错误的值。这不是"还没实现"，是
/// 这些概念在该宿主里**根本不存在**。此前这里的注释写成"都已经补回来、不再是丢失"，
/// 对 ARA-only 后端是**不准确的**。
///
/// 【为什么保留这份清单】它是**可审计的边界声明**：任何"ARA 给不了、只能问宿主"的输入
/// 都应先在这里登记，再决定它是否要进渲染缓存键（`PreparedVersion`）。同时它也是
/// "哪些功能天生依赖原生扩展"的唯一出处 —— 前端据此把对应控件在 ARA-only 上标成只读。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LostField {
    /// 倒放：ARA 的 playback transformation 里**没有**反向位。
    Reversed,
    /// 淡化形状与曲率：只有"头/尾是否有基于内容的淡化"两个布尔。
    FadeShapeAndCurvature,
    /// 淡化长度。
    FadeLength,
    /// Loop source。
    LoopSource,
    /// Tempo Map。
    ///
    /// 【为什么仍留在表里】它**不是**"ARA 表达不到"的字段 —— `Tempo` / `BarSignatures`
    /// 是 ARA 2.0 的一等内容类型，插件现在真的读它（`read_host_musical_content`）。
    /// 留在表里的理由是这张表的另一个用途：它是"哪些输入依赖宿主扩展"的出处。
    /// Tempo map 依赖的是**内容读取**（另一种宿主扩展），与方向位/循环源那几项同属
    /// "宿主不给就只能降级"，因此一并登记，只是补回点不同。
    TempoMap,
    /// Item / Take 增益。
    ItemGain,
    /// 源文件内容指纹（ARA 只给路径）。
    SourceFileFingerprint,
}

/// 无法从 ARA 本体取得的渲染输入清单；每项的宿主补回点见 [`LostField`]。
pub const LOST_FIELDS: &[LostField] = &[
    LostField::Reversed,
    LostField::FadeShapeAndCurvature,
    LostField::FadeLength,
    LostField::LoopSource,
    LostField::TempoMap,
    LostField::ItemGain,
    LostField::SourceFileFingerprint,
];

/// 映射失败的原因。
#[derive(Debug)]
pub enum MappingError {
    /// JSON 形状不符。
    Json(serde_json::Error),
    /// region 引用了不存在的源。
    UnknownSource(String),
    /// region 引用了不存在的修改。
    UnknownModification(String),
    /// region 归属越界。
    UnknownRegionSequence(usize),
    /// 播放时长为 0 或非有限值。
    NonPositivePlaybackDuration,
}

impl std::fmt::Display for MappingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(error) => write!(f, "ara document json: {error}"),
            Self::UnknownSource(id) => write!(f, "playback region references unknown source {id}"),
            Self::UnknownModification(id) => {
                write!(f, "playback region references unknown modification {id}")
            }
            Self::UnknownRegionSequence(index) => {
                write!(f, "playback region references region sequence {index}")
            }
            Self::NonPositivePlaybackDuration => {
                write!(f, "playback region has a non-positive playback duration")
            }
        }
    }
}

impl std::error::Error for MappingError {}

impl From<serde_json::Error> for MappingError {
    fn from(error: serde_json::Error) -> Self {
        Self::Json(error)
    }
}

/// 反序列化一份 ARA 文档。
pub fn ara_document_from_json(text: &str) -> Result<AraDocument, MappingError> {
    Ok(serde_json::from_str(text)?)
}

/// 可接受的工程采样率区间。与 `render/source.rs` 的素材读取门保持一致，
/// 避免一边拒绝、一边又把它当成权威速率。
const PLAUSIBLE_SAMPLE_RATE_RANGE: std::ops::RangeInclusive<f64> = 8000.0..=384_000.0;

/// 解析出的工程采样率，连同它是怎么来的。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectRate {
    /// 工程采样率（Hz）。
    pub rate: f64,
    /// 来源，供日志与取证。
    pub origin: ProjectRateOrigin,
}

/// 工程采样率的来源。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectRateOrigin {
    /// 宿主经 ARA companion API（VST3 `ProcessSetup`）通报 —— 唯一权威来源。
    Host,
    /// 拿不到任何信号。
    Unknown,
}

/// 解析工程采样率。
///
/// 【为什么需要它】素材采样率与工程采样率不同时，宿主把
/// `durationInModificationTime` 按**工程**速率折算（实测 Cubase 15：48 kHz / 1526332 帧
/// 素材放进 44.1 kHz 工程，给出 `durationMod = durationPlay = 34.610703`，而
/// 34.610703 × 44100 恰好等于源帧数）。映射层若把修改时长当**源**速率秒，就会多要
/// 8.2% 的素材，`playback_rate` 也恒等于 1 —— 用户听感是"ARA 前后不一致"。
///
/// ARA 本体给不出这个速率：`ARADocumentProperties` 只有 `structSize` 与 `name`
/// （`ARAInterface.h:670-682`），全 SDK 唯一的 `sampleRate` 在
/// `ARAAudioSourceProperties` 上（`:856`），那是**源**速率。唯一权威来源是 ARA 的
/// companion API —— 插件侧就是 VST3 `setupProcessing` 的 `ProcessSetup::sampleRate`。
///
/// 【为什么没有"推导"这一级】曾经有一级 `sampleCount / durationMod` 的推导，已删除。
/// 它在数学上**不可识别**：
///
/// ```text
/// 源跨度（源秒） = durPlay × playback_rate
///              = durPlay × (durMod / durPlay) × (D / sr)
///              = durMod × D / sr = sampleCount / sr      ← 与 D 无关，恒等式
/// ```
///
/// 也就是说，"素材率 ≠ 工程率的整条 region"与"被裁剪过的 region"给出的数据**完全一样**，
/// 任何判据都无法区分。真实反例：REAPER 夹具 44100 Hz / 88200 帧，region 取 0.5 s，
/// 推导给出 176400 Hz 并据此把源窗口放大 4 倍，参数曲线锚点随之错位。
/// 宁可没有校正（退回夹窗口、保音高），也不要一个会把未裁剪素材放大四倍的假信号。
pub fn resolve_project_rate(doc: &AraDocument) -> ProjectRate {
    if let Some(rate) = doc
        .project_sample_rate
        .filter(|rate| rate.is_finite() && PLAUSIBLE_SAMPLE_RATE_RANGE.contains(rate))
    {
        return ProjectRate {
            rate,
            origin: ProjectRateOrigin::Host,
        };
    }
    ProjectRate {
        rate: 0.0,
        origin: ProjectRateOrigin::Unknown,
    }
}

/// 宿主声明的「修改时间」以哪个采样率为秒的基准。
///
/// 【为什么必须显式建模】ARA 2.0 只说"秒"，两个实测宿主却给了两个不同的秒：
/// Cubase 15 按**工程**率折算（`durationMod × projectRate == sampleCount`），
/// REAPER 按**源**率折算（`durationMod × sourceRate == sampleCount`，且
/// `startMod` 与 take 的 `SOFFS` 逐位相等）。用一个隐式约定去兼容两者，等于让
/// 其中一台宿主整体偏移 8.8% —— 而偏移的表现是"后面几段素材消失 / 整体快 8.8%"，
/// 与"素材真的有这么长"在日志里长得一模一样。
///
/// 【为什么起点比终点危险】终点走 `durationPlay × playback_rate`，那个乘积在两条域下
/// 都成立（见 [`region_playback_rate`] 的推导）；起点没有这层保护，域判错就直接
/// 把一个正确的源秒放大 / 缩小 8.8%，于是越界、被丢弃、片段消失。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModificationTimeDomain {
    /// 修改时间是**源域**秒（REAPER 实测；ARA 2.0 的字面语义）。
    Source,
    /// 修改时间是**工程域**秒（Cubase 15 实测）。
    Project,
    /// 判不出来：保持历史行为（按工程域折算），并**必须**在日志里留一行读数。
    Unknown,
}

impl ModificationTimeDomain {
    /// 语言无关的分类名，供日志与诊断包使用。
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::Project => "project",
            Self::Unknown => "unknown",
        }
    }

    /// 起点 / 窗口位置是否需要乘 `projectRate / sourceRate`。
    ///
    /// 【为什么 `Unknown` 与 `Project` 同路】判不出来时**不能**改变历史行为：删掉
    /// 乘法会让 Cubase 那条已经修好的路径整体前移 8.8%（"分割后片段失踪"会回来）。
    /// `Unknown` 与 `Project` 的唯一差别是日志里那行读数。
    pub const fn scales_positions(self) -> bool {
        matches!(self, Self::Project | Self::Unknown)
    }
}

/// `HFS_ARA_TIME_DOMAIN` 的显式覆盖（`source` / `project`；其余值 = 自动判定）。
///
/// 【为什么留逃生阀】域判定一旦判错，用户侧的症状是"整体快 8.8% 或整体偏后 8.8%"，
/// 而那是可以靠一个环境变量当场纠正的：不必等一次发版。
fn forced_time_domain() -> Option<ModificationTimeDomain> {
    let raw = std::env::var("HFS_ARA_TIME_DOMAIN").ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "source" => Some(ModificationTimeDomain::Source),
        "project" => Some(ModificationTimeDomain::Project),
        _ => None,
    }
}

/// `HFS_ARA_DROP_OUT_OF_RANGE=1`：恢复"整窗越界 ⇒ 整条跳过"的历史行为。
///
/// 【为什么留这个开关】"越界只降级一段音频"（I9）改变了**跳过的语义**：出问题的
/// 片段从"消失"变成"在、但静音"。若某台宿主上这个降级反而让用户更难发现真实故障
/// （例如整轨全是退化片段），一键回到旧行为比等一次发版快。
fn drop_out_of_range_enabled() -> bool {
    std::env::var("HFS_ARA_DROP_OUT_OF_RANGE")
        .ok()
        .is_some_and(|raw| matches!(raw.trim(), "1" | "true" | "TRUE" | "True"))
}

/// 文档级的域证据：`(源域成立, 工程域成立)`。
///
/// 两条指纹都只用**可验算**的量（源帧数 / 源时长 / 两个采样率），不看宿主名：
///
/// 1. **整条覆盖**：region 覆盖整份源时，`durationMod` 乘上"它自己那个域的速率"
///    必然等于源帧数（Cubase 15：34.610703 × 44100 = 1 526 332 = sampleCount）。
/// 2. **窗口落在源内**：源域假设要求 `startMod + durationMod <= 源时长`；工程域假设
///    要求 `(startMod + durationMod) × projectRate / sourceRate <= 源时长`。两条同时
///    成立 ⇒ 无证据；只有一条成立 ⇒ 那一条就是域。
///
/// 【为什么需要第二条】参考工程（52 个短 item）里没有任何一条覆盖整份源，第一条
/// 指纹**永远**不成立；而 item #47 的 `startMod = 307.45` 在工程域假设下要落到
/// 334.6 s —— 越过 332.40 s 的素材末尾。正是这一条把域钉死为源域。
fn domain_evidence(doc: &AraDocument) -> (bool, bool) {
    let project_rate = resolve_project_rate(doc).rate;
    let mut source_evidence = false;
    let mut project_evidence = false;
    for region in &doc.playback_regions {
        let Some(source) = doc
            .audio_sources
            .iter()
            .find(|source| source.persistent_id == region.audio_source_persistent_id)
        else {
            continue;
        };
        let duration = region.duration_in_modification_time;
        let start = region.start_in_modification_time;
        if !(duration.is_finite() && duration > 0.0) || !start.is_finite() {
            continue;
        }
        let source_rate = source.sample_rate;
        let rates_known = source_rate.is_finite()
            && source_rate > 0.0
            && project_rate.is_finite()
            && project_rate > 0.0;
        // 指纹一：整条 region 覆盖整份源。
        let frames = source.sample_count as f64;
        if rates_known && frames > 0.0 {
            let tolerance = (frames * 1e-3).max(1.0);
            let hit_source = (duration * source_rate - frames).abs() <= tolerance;
            let hit_project = (duration * project_rate - frames).abs() <= tolerance;
            if hit_source && !hit_project {
                source_evidence = true;
            }
            if hit_project && !hit_source {
                project_evidence = true;
            }
        }
        // 指纹二：两种假设各自解出的源窗口都必须落在源之内。
        let span = source.duration_seconds;
        if rates_known && span.is_finite() && span > 0.0 {
            let epsilon = 1.0 / source_rate.max(1.0);
            let fits_source = start >= -epsilon && start + duration <= span + epsilon;
            let ratio = project_rate / source_rate;
            let fits_project =
                start * ratio >= -epsilon && (start + duration) * ratio <= span + epsilon;
            if fits_source && !fits_project {
                source_evidence = true;
            }
            if fits_project && !fits_source {
                project_evidence = true;
            }
        }
    }
    (source_evidence, project_evidence)
}

/// 整份文档的「修改时间」域判定。判据是两条可验算的指纹（见 [`domain_evidence`]）。
///
/// 判定顺序固定，先严后宽：
/// 1. 只有源域成立 ⇒ [`ModificationTimeDomain::Source`]；
/// 2. 只有工程域成立 ⇒ [`ModificationTimeDomain::Project`]；
/// 3. 都不成立（短 region、无整份指纹）或自相矛盾 ⇒ [`ModificationTimeDomain::Unknown`]：
///    沿用历史行为，并**限流打一行**四个数 —— 下一次有宿主不符合这两条指纹时，
///    不必再从"某几段消失"反推。
pub fn resolve_modification_domain(doc: &AraDocument) -> ModificationTimeDomain {
    if let Some(forced) = forced_time_domain() {
        return forced;
    }
    // 【为什么没有 region 就不判】没有 region 就没有"修改时间"这回事；此时域判定
    // 的两条指纹都必然不成立，旧实现会为**每一个**编辑器/视图实例打一条"判不出来"
    // 的 WARN —— 而它描述的是一个不存在的问题。宁可安静地返回历史默认值。
    if doc.playback_regions.is_empty() {
        return ModificationTimeDomain::Unknown;
    }
    let (source_evidence, project_evidence) = domain_evidence(doc);
    let resolved = match (source_evidence, project_evidence) {
        (true, false) => ModificationTimeDomain::Source,
        (false, true) => ModificationTimeDomain::Project,
        _ => ModificationTimeDomain::Unknown,
    };
    if resolved == ModificationTimeDomain::Unknown {
        // 【为什么带上四个数】"判不出来"本身不是结论，能回答"为什么"的只有现场读数。
        // 一次报障就能看出是哪一边越界（或两边都成立），不必再要一份工程。
        let (region, source) = doc
            .playback_regions
            .iter()
            .find_map(|region| {
                let source = doc
                    .audio_sources
                    .iter()
                    .find(|source| source.persistent_id == region.audio_source_persistent_id)?;
                Some((region, source))
            })
            .map_or((None, None), |(region, source)| {
                (Some(region), Some(source))
            });
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "ara.mapping.domain-unknown",
            format_args!(
                "[ara] the modification-time domain is undecidable for this document \
                 (neither the whole-source fingerprint nor the source-window bound singles out \
                 one): startMod={:.6} durMod={:.6} sourceRate={} projectRate={} sampleCount={}; \
                 keeping the historical project-domain scaling",
                region.map_or(0.0, |region| region.start_in_modification_time),
                region.map_or(0.0, |region| region.duration_in_modification_time),
                source.map_or(0.0, |source| source.sample_rate),
                resolve_project_rate(doc).rate,
                source.map_or(0, |source| source.sample_count),
            ),
        );
    }
    resolved
}

/// 先导映射尚未读取ARA Tempo Map；插件层再叠加有效VST3宿主tempo，初始用本体默认值。
pub const fn default_bpm() -> f64 {
    120.0
}

/// 样本里出现的所有源采样率。
pub fn source_sample_rates(doc: &AraDocument) -> Vec<u32> {
    doc.audio_sources
        .iter()
        .map(|source| source.sample_rate as u32)
        .collect()
}

/// 一条 region 的播放速率（源秒 / 工程秒）。
///
/// 【为什么不能只用时长比值】`durationInModificationTime` 与 `durationInPlaybackTime`
/// 在**同一个**域里，它们的比值只表达"宿主自己算出的拉伸"，**不含**素材率与工程率之差。
/// 素材 48 kHz、工程 44.1 kHz 且宿主没做拉伸时比值是 1，真实速率却是 44100/48000：
/// 31.7986 s 的源内容要铺满 34.6107 s 的工程时间。缺了 `project_rate / source_rate`
/// 这一项，素材被按自身速率播完、剩下的工程时间留白，用户听感即"ARA 前后不一致"。
///
/// 【为什么域由调用方传入】域是**文档级**事实，必须只判定一次（见
/// [`resolve_modification_domain`]）。此前本函数在**每条 region** 上各自判一次，
/// 而判据是"整条 region 覆盖整份源"—— 一个 52 条短 item 的工程里那条指纹永远不成立，
/// 于是同一个文档里的每条 region 都退回工程域假设，速率与起点一起偏 8.8%。
///
/// 拿不到工程速率时（`project_rate` 为 0 / 非有限）**不猜**，按宿主比值原样返回，
/// 由调用方走夹窗口降级。
fn region_playback_rate(
    region: &AraPlaybackRegion,
    source_rate: f64,
    project_rate: f64,
    domain: ModificationTimeDomain,
) -> f64 {
    if !(region.duration_in_playback_time.is_finite() && region.duration_in_playback_time > 0.0) {
        return 1.0;
    }
    let host_ratio = region.duration_in_modification_time / region.duration_in_playback_time;
    if !host_ratio.is_finite() {
        return 1.0;
    }
    if !(project_rate.is_finite() && project_rate > 0.0)
        || !(source_rate.is_finite() && source_rate > 0.0)
    {
        return host_ratio;
    }
    // 【源域下为什么直接返回 host_ratio】时长是真实秒：采样率不同不构成拉伸，一秒就是
    // 一秒。旧算式在这里给出 0.919，于是 `source_end = source_start + tl_len × 0.919`
    // 把源窗口砍掉 8.8%，保音高的伸缩器再把 2.136 s 铺满 2.324 s —— 用户听到的就是
    // "整体慢了 8.8%、音高没变"。同一个 0.919 也让前端把源帧按工程率换算，播放光标
    // 系统性领跑 8.8%（t ≈ 17 s 处正好 1.5 s）。
    let rate = if domain.scales_positions() {
        host_ratio * (project_rate / source_rate)
    } else {
        host_ratio
    };
    if rate.is_finite() {
        rate
    } else {
        host_ratio
    }
}

/// 样本里是否存在真正的播放速率偏离 1 —— 即 ARA 是否真的表达了拉伸。
///
/// 【为什么不能直接比较两个时长】宿主按工程速率折算修改时长时（见 [`resolve_project_rate`]），
/// 两个时长会**相等**而真实速率不是 1。那条路径上时长比较给出 false，调用方据此走"直通"
/// 绕过内核拉伸，音频就是错的。所以这里用映射层同一条速率算式。
pub fn has_observed_time_stretch(doc: &AraDocument) -> bool {
    let project_rate = resolve_project_rate(doc).rate;
    let domain = resolve_modification_domain(doc);
    doc.playback_regions.iter().any(|region| {
        let source = doc
            .audio_sources
            .iter()
            .find(|source| source.persistent_id == region.audio_source_persistent_id);
        let source_rate = source.map_or(0.0, |source| source.sample_rate);
        (region_playback_rate(region, source_rate, project_rate, domain) - 1.0).abs() > 1e-9
    })
}

/// 每条 region 归属的 region sequence 下标（**未压缩的扁平槽位**）。
fn region_sequence_of(doc: &AraDocument) -> Result<Vec<usize>, MappingError> {
    // 【首选：按宿主句柄解析】`sequence_model_ref` 在文档内稳定，不受"宿主销毁一条
    // 序列再建一条"影响。`region_sequence_index` 是扁平位置下标，序列重建后会让
    // 存活 region 指向一个语义已变的槽位 —— 那正是"分割后同一批 clip 分裂到两条轨"
    // 的来源。
    if !doc.sequence_refs.is_empty() {
        let mut ref_to_slot: std::collections::HashMap<u64, usize> =
            std::collections::HashMap::new();
        for (slot, reference) in doc.sequence_refs.iter().enumerate() {
            if *reference != 0 {
                ref_to_slot.entry(*reference).or_insert(slot);
            }
        }
        let mut unresolved = 0usize;
        let resolved = doc
            .playback_regions
            .iter()
            .map(|region| {
                let by_ref = region
                    .sequence_model_ref
                    .and_then(|reference| ref_to_slot.get(&reference).copied());
                if by_ref.is_none() && region.sequence_model_ref.is_some() {
                    unresolved += 1;
                }
                by_ref
                    // 句柄查不到（旧宿主 / 探针 dump）：退回 region 自己记的位置。
                    .or(region.region_sequence_index)
                    // 两者都没有：归到首序列（与既有兜底同口径）。
                    .unwrap_or(0)
            })
            .collect();
        if unresolved > 0 {
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.region-sequence-ref",
                format_args!(
                    "[ara] {unresolved} playback region(s) reference an unknown region \
                     sequence; falling back to their recorded slot"
                ),
            );
        }
        return Ok(resolved);
    }
    if doc
        .playback_regions
        .iter()
        .all(|region| region.region_sequence_index.is_some())
    {
        return Ok(doc
            .playback_regions
            .iter()
            .map(|region| region.region_sequence_index.unwrap_or(0))
            .collect());
    }

    let mut declared_counts = Vec::new();
    for context in &doc.musical_contexts {
        for sequence in &context.region_sequences {
            declared_counts.push(sequence.playback_region_count.max(0) as usize);
        }
    }
    let declared_total: i64 = declared_counts.iter().map(|count| *count as i64).sum();
    // 【为什么不再整份失败】声明数量与扁平列表对不上时，此前直接返回
    // `SequenceCountMismatch` ⇒ **整份文档**映射失败 ⇒ 插件里一片空白。宿主（尤其
    // 非 REAPER）可能既不填 `playbackRegionCount`（恒 0）也不给 region→sequence 边 ——
    // 那不是"文档损坏"，而是"归属信息缺失"。此时退回**顺序归属**：按声明数量切分，
    // 多出来的 region 归到第一条序列（下标 0，调用点的 `unwrap_or(0)` 已实现）。
    // 宁可把片段放在首轨，也不要什么都不显示；真实布局缺失只记一行限流告警。
    if !doc.playback_regions.is_empty() && declared_total != doc.playback_regions.len() as i64 {
        hifishifter_kernel::log_limiter::emit_limited_key(
            log::Level::Warn,
            "ara.region-sequence-count",
            format_args!(
                "[ara] region sequences declare {declared_total} region(s) but the flat list has {}; \
                 attributing the surplus to the first sequence",
                doc.playback_regions.len()
            ),
        );
    }

    let mut owned = Vec::with_capacity(doc.playback_regions.len());
    for (index, count) in declared_counts.iter().enumerate() {
        for _ in 0..*count {
            owned.push(index);
        }
    }
    Ok(owned)
}

/// 一条被跳过的 region 及其原因。
///
/// 【为什么跳过而不是失败】一个零长度 item、一个 MIDI item（ARA 不给音频源）、
/// 一条引用了已删除源的 region —— 都是**局部**问题。此前任何一条都会让整份映射
/// `Err`，进而把 `DocumentSession::ready` 打成 `false`、整个实例永久砖化。
/// 现在逐 region 隔离：坏的那条不产生 clip，其余照常。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkippedRegion {
    /// 在 `doc.playback_regions` 里的下标。
    pub index: usize,
    /// 跳过原因（语言无关的分类名，文案由上层本地化）。
    pub reason: SkipReason,
}

/// 跳过原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    /// region 指向了不存在的 region sequence。
    UnknownRegionSequence,
    /// region 引用了不存在的音频源。
    UnknownSource,
    /// region 引用了不存在的修改。
    UnknownModification,
    /// 播放时长为 0 或非有限值（零长度 item）。
    NonPositivePlaybackDuration,
    /// 播放位置非有限（`NaN` / `±inf`）。
    ///
    /// 【为什么与"时长非正"分开】两者成因不同：时长非正是宿主表达了一个零长度 item；
    /// 位置非有限是宿主的几何**坏了**。此前这一条在映射层完全没有校验，坏值一路带进
    /// `RenderInput::render_with_progress` 的 min/max 守卫，在那里变成**整份**渲染失败
    /// （`unsupported host position`），8 次重试后自动渲染永久停摆。放到这里逐条跳过，
    /// 其余片段照常发布。
    InvalidPlaybackPosition,
    /// region 的源窗口整条落在源之外，没有任何可读素材。
    ///
    /// 【为什么与"源不存在"分开】成因不同、下一步也不同：源不存在是宿主模型有问题；
    /// 这一条是宿主给的修改时长时间整体越界（素材与工程采样率不同时宿主会按工程速率
    /// 折算修改时长）。合并会让日志指错方向。
    ///
    /// 【现在只在逃生阀下出现】默认行为已改为产出一条**退化行**（I9：任何映射异常都
    /// 只允许降级一段音频，绝不允许让片段从时间线上消失）。这个原因码保留给
    /// `HFS_ARA_DROP_OUT_OF_RANGE=1` 的历史行为，以及"这一条确实无法显示"的诊断。
    SourceWindowOutsideSource,
    /// 这条 region 属于一个 **MIDI item**：它没有音频，MIDI 内容由插件清单侧接管。
    ///
    /// 【为什么需要单独一类】MIDI item 在 ARA 里没有音频源。若把它归到
    /// `UnknownSource`，日志与 "waiting_clips" 会把一个**正常**的 MIDI item 报成
    /// 宿主模型损坏，用户会去修一个不存在的问题。这类跳过是信息，不是故障。
    MidiItemWithoutAudio,
}

impl SkipReason {
    /// 语言无关的分类名，供日志与逐 clip 状态复用。
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnknownRegionSequence => "unknown_region_sequence",
            Self::UnknownSource => "unknown_source",
            Self::UnknownModification => "unknown_modification",
            Self::NonPositivePlaybackDuration => "non_positive_duration",
            Self::InvalidPlaybackPosition => "invalid_playback_position",
            Self::SourceWindowOutsideSource => "source_window_outside_source",
            Self::MidiItemWithoutAudio => "midi_item_without_audio",
        }
    }

    /// 这类跳过是否属于"没有音频，但不是故障"（不计入等待音频的 clip）。
    pub const fn is_expected_silence(self) -> bool {
        matches!(self, Self::MidiItemWithoutAudio)
    }
}

/// 逐 region 映射的结果。
pub struct MappingOutcome {
    /// 映射出的时间线（只含成功映射的 region）。
    pub timeline: TimelineState,
    /// 与 `timeline.clips` **一一对应**：该 clip 来自 `doc.playback_regions` 的哪个下标。
    ///
    /// 【为什么必须带回这份对齐】调用方（`ModelHandle::remap_and_log`）要把 clip 身份
    /// 挂回 region key。此前它靠"文档顺序 zip 存活 region"来对齐 —— 一旦有 region
    /// 被跳过，这个 zip 就整体错位，把身份挂到错误的 clip 上。带回来就不会错。
    pub clip_regions: Vec<usize>,
    /// 被跳过的 region。
    pub skipped: Vec<SkippedRegion>,
}

/// ARA 文档的**装配输入**：一张轨道表 + 一张 region 表。
///
/// 【为什么不是时间线】装配器（[`hifishifter_kernel::editor::assembly`]）是唯一决定
/// "有哪些 clip"的地方。本结构只搬运 ARA 的读数 —— 一条 region 一行，**不是一条 clip**。
/// 于是"循环延伸的 item 按循环节给出多条 region"不会再变成多条片段：它们挂在同一条
/// item 上，产出的是**一条** clip。
pub struct MappingRows {
    /// 轨道表（region sequence → 模型轨道）。
    pub tracks: Vec<TrackRow>,
    /// region 表（每条成功的 playback region 一行）。
    pub rows: Vec<RegionRow>,
    /// 与 `rows` **一一对应**：该行来自 `doc.playback_regions` 的哪个下标。
    pub clip_regions: Vec<usize>,
    /// 被跳过的 region。
    pub skipped: Vec<SkippedRegion>,
}

/// 调用方提供的**稳定身份**，按 `doc.playback_regions` 的下标对齐。
///
/// 【为什么需要它】位置派生的身份（`ara-clip-{index+1}` / `ara-track-{N}`）在宿主
/// 删除、移动或重排 region / track 之后会**整体前移**，而参数表（`params_by_root_track`、
/// parameter atlas、`track_bindings`）全部按身份索引 —— 于是一次删除就让其余片段的编辑
/// 挂到错误的 clip 上，或干脆查不到身份。`region_key` 是 ARA 在同一文档内保证稳定的
/// 令牌，用它派生身份即可消除整类错位。
///
/// 【为什么 region 没有 persistentID】`ARAPlaybackRegionProperties` 只有
/// `transformationFlags`、四段时间、`regionSequenceRef`、`name`、`color`（`ARAInterface.h:1012-1073`）
/// —— **没有** persistentID。所以会话内身份只能取自 region key（model-ref 键）；
/// 跨会话身份另见 `TrackBindings` 的 (modification, sequence) 签名。
#[derive(Debug, Clone, Default)]
pub struct MappingIdentities {
    /// 每条 region 的 ARA region key（0 = 未知，退回位置身份）。
    pub region_keys: Vec<u64>,
    /// 每条 region sequence 的宿主 **model-ref key**（空串 = 未知，退回位置身份）。
    ///
    /// 【为什么不是 persistentID】`ARARegionSequenceProperties` 没有这个字段（见上方
    /// `AraRegionSequence` 的说明），宿主给的稳定令牌只有 model-ref key。
    ///
    /// 【为什么是**全长度**（含已销毁槽位）】它与 `AraDocument::sequence_refs`、
    /// `region_sequence_index` 共用同一套扁平下标。过滤掉已销毁槽位会让后续所有
    /// 身份整体前移一位 —— 新序列拿到别人的 id、真正的新轨退回位置身份，
    /// 正是"分割后多出一条轨"的形状。已销毁槽位在这里留空串，由
    /// [`Self::live_sequences`] 单独表达"这条轨不该出现"。
    pub sequence_ids: Vec<String>,
    /// 与 `sequence_ids` 同下标的存活位（`false` = 该序列已被宿主销毁）。
    ///
    /// 【为什么必须与 `sequence_ids` 分开】空串既可能是"已销毁"，也可能是
    /// "宿主没给 key 的活序列"。前者不该出现在时间线上，后者应按位置身份保留。
    pub live_sequences: Vec<bool>,
}

/// ARA 文档 → `TimelineState`（整份成功或整份失败）。
///
/// 供只需要时间线、不关心跳过明细的调用方使用；坏 region 会被静默丢弃。
/// 需要逐 region 明细时用 [`ara_document_to_timeline_reporting`]。
pub fn ara_document_to_timeline(doc: &AraDocument) -> Result<TimelineState, MappingError> {
    Ok(ara_document_to_timeline_reporting(doc)?.timeline)
}

/// ARA 文档 → `TimelineState`，带**稳定身份**（推荐入口）。
///
/// 与 [`ara_document_to_timeline_reporting`] 同口径，差别只在 clip / track 的身份来源：
/// 传了 [`MappingIdentities`] 就按 region key 与 sequence model-ref key 派生，
/// 否则退回位置派生。生产路径（`ModelHandle::remap_and_log`）必须用这一个。
pub fn ara_document_to_timeline_with_identities(
    doc: &AraDocument,
    identities: &MappingIdentities,
) -> Result<MappingOutcome, MappingError> {
    ara_document_to_timeline_reporting_with_identities(doc, Some(identities))
}

/// ARA 文档 → `TimelineState`，并回报逐 region 的跳过明细。
///
/// 映射口径见模块文档；拉伸按 `durationInModificationTime / durationInPlaybackTime`
/// 落到 take 的 `playback_rate`，而不是读 `isTimestretchEnabled` 标志位。
///
/// 【只有文档级结构不一致才整份失败】`Json`（无法解析）保留为致命错误 —— 连形状都
/// 读不出来时没有可映射的东西；单条 region 的问题一律降级为跳过，region→sequence
/// 归属缺失则退回顺序归属（见 [`region_sequence_of`]），不再整份失败。
pub fn ara_document_to_timeline_reporting(
    doc: &AraDocument,
) -> Result<MappingOutcome, MappingError> {
    ara_document_to_timeline_reporting_with_identities(doc, None)
}

/// [`ara_document_to_timeline_reporting`] 的实现；`identities` 为 `None` 时用位置身份。
/// [`ara_document_to_timeline_reporting`] 的实现；`identities` 为 `None` 时用位置身份。
///
/// 【为什么现在只是一层薄壳】造 clip 那一步已经搬进
/// [`hifishifter_kernel::editor::assembly`]（装配器）。这里保留原签名，是为了让
/// "只看 ARA 文档、不看宿主清单"的调用方（测试、诊断、ARA-only 宿主）继续拿到一份
/// 时间线，且与旧实现的产物**逐字相同** —— 那条路径等价于 `assemble(&[], &rows)`。
fn ara_document_to_timeline_reporting_with_identities(
    doc: &AraDocument,
    identities: Option<&MappingIdentities>,
) -> Result<MappingOutcome, MappingError> {
    let mapped = ara_document_to_rows(doc, identities)?;
    let assembly = hifishifter_kernel::editor::assembly::assemble(&[], &mapped.rows);
    Ok(MappingOutcome {
        timeline: assembly.timeline(&mapped.tracks, default_bpm()),
        clip_regions: mapped.clip_regions,
        skipped: mapped.skipped,
    })
}

/// ARA 文档 → **装配输入**：一条 playback region 一行，**不是一条 clip**。
///
/// 【为什么要把"造 clip"这一步拿走】插件里同一个 Clip 曾经同时由 region 与宿主 item
/// 两处产生，而两者之间的关联判据是"四项几何全等" —— 循环延伸的 item 按循环节给出
/// 多条 region，与整段 item 永远不全等，于是它们既拿不到 item 身份、也不会被归并，
/// 结果就是"延伸出一个循环，界面上多出 N 条片段"。装配器让 clip 只有一个来源，
/// 本函数只负责把 ARA 的读数翻译成它认得的那张表。
///
/// 【折算口径全部留在这里】工程速率 / 源速率的换算、SECTION 与镜像窗口的解算、
/// "落在源之外"的跳过与限流读数 —— 这些都是**映射**的事实，与装配无关。
pub fn ara_document_to_rows(
    doc: &AraDocument,
    identities: Option<&MappingIdentities>,
) -> Result<MappingRows, MappingError> {
    let project = resolve_project_rate(doc);
    // 【域只判定一次】起点 / 终点 / 速率三者必须落在同一个域里（I10）。判定见
    // `resolve_modification_domain`：两条可验算的指纹，不看宿主名。
    let domain = resolve_modification_domain(doc);
    let sources: HashMap<&str, &AraAudioSource> = doc
        .audio_sources
        .iter()
        .map(|source| (source.persistent_id.as_str(), source))
        .collect();
    let modifications: HashMap<&str, &str> = doc
        .audio_modifications
        .iter()
        .map(|modification| {
            (
                modification.persistent_id.as_str(),
                modification.audio_source_persistent_id.as_str(),
            )
        })
        .collect();

    let mut tracks: Vec<TrackRow> = Vec::new();
    // 【为什么是 Option】已销毁的序列槽位在时间线上**不该出现**。宿主分割时
    // 常销毁旧序列、建新序列；旧槽位若仍生成一条 ara-track-{position} 轨，
    // 用户就会看到"原轨空了、新轨有片段"的两轨中间态。None 让该槽位不产生
    // 轨道，但保留下标对齐（ownership 用的仍是未压缩的扁平槽位）。
    let mut track_ids: Vec<Option<String>> = Vec::new();
    let live_sequences = identities.map(|ids| ids.live_sequences.as_slice());
    // 【每条扁平序列槽位上有几条 region】
    //
    // 【为什么需要这个计数】本函数为**每一条 region sequence** 建一条轨道行，而宿主
    // 会为它自己新建的轨道建出**还没有任何 region** 的空序列。那种序列在本实例里
    // 没有任何可见内容：画出来就是一行谁也操作不了的空轨 —— 用户报的"ARA 里导入
    // 音频后凭空多出一条轨道，重载之后才恢复"就是它。
    //
    // 【为什么这条判据不误杀用户在宿主里新建的空轨】那种轨道的权威在**宿主清单**
    // （`present_host_inventory` 会为 `ui_tracks` 里的每一条轨建行，哪怕它一个
    // item 都没有）。这里只需要保证"映射层不替宿主凭空造一条它没报告过的轨"。
    //
    // 【为什么是"零 region"而不是"零 clip"】region 是宿主文档里的事实，clip 是装配
    // 产物；一条 region 被跳过（源缺失等）时仍应留下那一行，好让缺口可见。
    let ownership = region_sequence_of(doc)?;
    let mut regions_per_sequence = vec![
        0_usize;
        doc.musical_contexts
            .iter()
            .map(|context| context.region_sequences.len())
            .sum()
    ];
    for slot in &ownership {
        if let Some(count) = regions_per_sequence.get_mut(*slot) {
            *count += 1;
        }
    }
    for (position, sequence) in doc
        .musical_contexts
        .iter()
        .flat_map(|context| context.region_sequences.iter())
        .enumerate()
    {
        let live = live_sequences
            .and_then(|live| live.get(position))
            .copied()
            .unwrap_or(true);
        if !live {
            track_ids.push(None);
            continue;
        }
        // 【身份用宿主的 model-ref key，不是 persistentID】ARARegionSequenceProperties
        // 只有 name / orderIndex / musicalContextRef / color（ARAInterface.h:775-793）
        // —— **没有** persistentID（audio source / modification / processing algorithm
        // 才有）。能拿到的稳定令牌是宿主的 model-ref key，由 ModelHandle 经
        // MappingIdentities 传入；拿不到时才退回位置，后者会在宿主删掉一条序列之后
        // 让其余 track 的身份整体前移。
        let id = identities
            .and_then(|ids| ids.sequence_ids.get(position))
            .filter(|id| !id.is_empty())
            .map(|id| format!("ara-sequence-{id}"))
            .unwrap_or_else(|| format!("ara-track-{position}"));
        // 【为什么 order 取宿主的 orderIndex 而不是枚举序号】枚举序号是"宿主交给我们的
        // 顺序"，而 orderIndex 是"宿主认为的轨道次序"。两者在宿主重排后不一致，而
        // 内核按 order 排序（state/model.rs 的 siblings.sort_by_key）—— 用枚举
        // 序号会让插件里的轨道顺序停在宿主重排之前。这里**只改排序值**：track_ids
        // 仍按扁平位置排列，因为 region_sequence_of 返回的就是扁平下标，
        // 重排数组会让 region→track 归属整体错位。
        // 零 region 的序列不产出轨道行（判据见上面 `regions_per_sequence` 的说明）。
        // 槽位仍按扁平下标保留为 `None`：那是"这个槽位没有轨道"的既有语义，
        // 于是即使某条 region 因宿主下标错乱而指到这里，也会落回第一条存活轨，
        // 而不是指向一条不存在的行。
        if regions_per_sequence.get(position).copied().unwrap_or(0) == 0 {
            track_ids.push(None);
            continue;
        }
        tracks.push(TrackRow {
            id: id.clone(),
            name: sequence.name.clone().unwrap_or_default(),
            order: sequence.order_index,
            // 轨道色取宿主给的序列色（无则空串 ⇒ 内核用默认色）。
            color: sequence.color.clone().unwrap_or_default(),
        });
        track_ids.push(Some(id));
    }
    // 第一条存活轨道：region 指向已销毁序列时的落点（同一批片段不能因为宿主
    // 重建序列而整批消失）。
    let fallback_track = track_ids.iter().flatten().next().cloned();

    let mut rows: Vec<RegionRow> = Vec::new();
    let mut clip_regions: Vec<usize> = Vec::new();
    let mut skipped: Vec<SkippedRegion> = Vec::new();
    for (index, region) in doc.playback_regions.iter().enumerate() {
        let sequence_index = ownership.get(index).copied().unwrap_or(0);
        // 【越界与"已销毁槽位"是两件事】越界说明文档本身不一致（宿主给了不存在的
        // 下标）—— 跳过，与既有语义一致。已销毁槽位（Some(None)）则是宿主分割时
        // 重建序列的常态：落回第一条存活轨道，片段不能因此整批消失。
        let track_id = match track_ids.get(sequence_index) {
            Some(slot) => slot.clone().or_else(|| fallback_track.clone()),
            None => None,
        };
        let Some(track_id) = track_id else {
            skipped.push(SkippedRegion {
                index,
                reason: SkipReason::UnknownRegionSequence,
            });
            continue;
        };

        let Some(source) = sources
            .get(region.audio_source_persistent_id.as_str())
            .copied()
        else {
            skipped.push(SkippedRegion {
                index,
                reason: SkipReason::UnknownSource,
            });
            continue;
        };
        if !modifications.contains_key(region.audio_modification_persistent_id.as_str()) {
            skipped.push(SkippedRegion {
                index,
                reason: SkipReason::UnknownModification,
            });
            continue;
        }
        if !(region.duration_in_playback_time.is_finite() && region.duration_in_playback_time > 0.0)
        {
            skipped.push(SkippedRegion {
                index,
                reason: SkipReason::NonPositivePlaybackDuration,
            });
            continue;
        }
        if !region.start_in_playback_time.is_finite() {
            skipped.push(SkippedRegion {
                index,
                reason: SkipReason::InvalidPlaybackPosition,
            });
            continue;
        }

        // 【速率】宿主声明的时长比值，再乘"工程速率 / 源速率"的校正。后者修正的是
        // "宿主按工程速率折算修改时长"这一事实（见 region_playback_rate）：
        // 48 kHz 素材进 44.1 kHz 工程且宿主不拉伸时，比值 1 × 44100/48000 = 0.91875。
        let playback_rate = region_playback_rate(region, source.sample_rate, project.rate, domain);
        // 【身份优先用 region key】位置派生的 id 会在宿主删掉靠前一条 region 之后整体前移，
        // 而所有参数表都按 clip id 索引 —— 那正是"编辑操作不更新 ARA"的直接机理。
        // key 是 ARA 在同一文档内保证稳定的令牌（宿主把它当作不透明句柄），
        // 销毁只摘除不复用已活 key，所以它不会因删除而重排。
        let key = identities
            .and_then(|ids| ids.region_keys.get(index).copied())
            .filter(|key| *key != 0);
        let clip_id = key
            .map(|key| format!("ara-region-{key}"))
            .unwrap_or_else(|| format!("ara-clip-{}", index + 1));
        let clip_name = region
            .name
            .clone()
            .or_else(|| source.name.clone())
            .unwrap_or_else(|| clip_id.clone());

        // 【源窗口：整段工程区间一起折算，起点与终点必须同域】
        //
        // 宿主给的 startInModificationTime 与 durationInModificationTime 同处**工程**速率域
        // （素材率 ≠ 工程率时宿主把修改时间按工程速率折算 —— 见 region_playback_rate 的说明）。
        // 内核消费的源跨度由 durationPlay × playback_rate 决定，而 playback_rate 里**已经含了**
        // projectRate / sourceRate 这一项，所以终点的折算一直是**对的**，起点却不是 ——
        // 这就是"分割越靠后越容易丢片段"的根因：
        //
        //     越界量 = startMod × (1 − projectRate / sourceRate)
        //
        // 实测 Cubase 15：48 kHz / 1526332 帧素材放进 44.1 kHz 工程，一条在
        // 10 / 16 / 20 / 22 / 26 / 28 / 30 s 处被连续分割的 region，日志里
        // consumed source window 的越界量依次是
        // 0.8125 / 1.3000 / 1.6250 / 1.7875 / 2.1125 / 2.2750 / 2.4375 s，
        // 与上式**逐条误差为 0**（0.08125 = 1 − 44100/48000）。起点 ≥ 31.1 s 的片段因此整条被判成
        // "落在源外"（SourceWindowOutsideSource）而跳过 —— 用户看到的就是"分割后某个片段失踪"；
        // 未被跳过的那些则内容整体后移、长度偏短。
        //
        // 【为什么起点用 projectRate / sourceRate 而不是 playback_rate】playback_rate 还含
        // 宿主自带的拉伸比值（durMod / durPlay），对真正被拉伸过的 region 不等于速率校正分量。
        // **位置与拉伸无关**，所以起点只乘速率校正分量；终点仍走内核实际消费的跨度
        // durationPlay × playback_rate（它恒等于 durMod × projectRate/sourceRate）。
        //
        // 【为什么夹而不是报错】拿不到速率时（宿主没通报），整个窗口都在工程秒域，夹是**保音高**的：
        // 源按自身速率播放，缺的部分留白（ARA 对"读到源尾之后"的定义就是静音）。此前这段越界
        // 一路带到渲染校验，被 SnapshotError::InvalidGeometry 拒绝，而那是**致命**的：整条时间线
        // 一条片段都发布不出来。一个越界的源窗口绝不该赔上整条时间线。
        //
        // 【为什么只在时长已知时才夹】duration_seconds 由 sampleCount / sampleRate 推出，
        // 宿主没给样本数时它是 0（"未知"，不是"零长"）。把未知当零长会把每条 region 都夹成空、
        // 进而全部跳过 —— 那比原来的致命拒绝还糟。
        let rate_known = project.rate.is_finite()
            && project.rate > 0.0
            && source.sample_rate.is_finite()
            && source.sample_rate > 0.0;
        let rate_ratio = if rate_known {
            project.rate / source.sample_rate
        } else {
            1.0
        };
        // 【起点按域取值】源域 ⇒ 原样（宿主报的就是源秒）；工程域 / 判不出来 ⇒ 乘
        // `projectRate / sourceRate`。**只有起点需要这一层**：终点走
        // `durationPlay × playback_rate`，而 `playback_rate` 里已经含了同一个速率校正
        // 分量，两条域下都成立（见 `region_playback_rate`）。此前这里**无条件**乘，
        // 于是 REAPER（源域）的每一条 region 起点都后移 8.8%，靠后的几段越界被丢弃 ——
        // 用户看到的就是"后面的片段消失、一直等待宿主音频"。
        let start_scale = if rate_known && domain.scales_positions() {
            rate_ratio
        } else {
            1.0
        };
        let raw_start = region.start_in_modification_time * start_scale;
        let raw_end = raw_start
            + if rate_known {
                region.duration_in_playback_time * playback_rate
            } else {
                region.duration_in_modification_time
            };
        let known_duration = source.duration_seconds > 0.0;
        let source_span_end = if known_duration {
            raw_end.min(source.duration_seconds)
        } else {
            raw_end
        };
        let source_span_start = if known_duration {
            raw_start.min(source_span_end)
        } else {
            raw_start
        };
        if known_duration && source_span_end <= source_span_start {
            // 【I9：整窗越界只降级一段音频，绝不让片段消失】
            //
            // 这条分支此前是"整条 region 不存在"：不产出 `RegionRow` ⇒ 装配时该 item
            // 拿不到媒体身份 ⇒ 界面上一条没有波形、没有原始音高线、永远"正在等待宿主
            // 完成音频分配"的占位 ⇒ 它永远进不了 `document.clip_ids` ⇒ 显示/分析两份
            // 投影从此**永久不同**（那正是自激渲染的燃料）。
            //
            // 现在：产出一条**退化行**（空源窗口、位置夹到源内），clip 的媒体身份 / 名称 /
            // 几何全部保留，渲染侧对空窗口输出静音。用户看到的是"一条有名字、静音的片段"，
            // 而不是"片段不见了"。
            //
            // 【为什么带上现场数字】此前只有 index:reason，下一轮取证必须靠日志反推是哪个窗口
            // 越界（本轮的根因就是这么找到的）。把四个量直接打出来，下一次不必再反推。
            let outside = raw_start.clamp(0.0, source.duration_seconds);
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.mapping.window-outside-source",
                format_args!(
                    "[ara] playback_region #{index}: source window [{raw_start:.6}, {raw_end:.6}] \
                     (startMod={:.6} durPlay={:.6} durMod={:.6} ratio={rate_ratio:.6} domain={}) lies \
                     outside the source ({:.6}s at {} Hz); the clip is kept and plays silence",
                    region.start_in_modification_time,
                    region.duration_in_playback_time,
                    region.duration_in_modification_time,
                    domain.as_str(),
                    source.duration_seconds,
                    source.sample_rate,
                ),
            );
            if drop_out_of_range_enabled() {
                // 逃生阀：恢复"整条跳过"的历史行为（见 `HFS_ARA_DROP_OUT_OF_RANGE`）。
                skipped.push(SkippedRegion {
                    index,
                    reason: SkipReason::SourceWindowOutsideSource,
                });
                continue;
            }
            let key = identities
                .and_then(|ids| ids.region_keys.get(index).copied())
                .filter(|key| *key != 0);
            let clip_id = key
                .map(|key| format!("ara-region-{key}"))
                .unwrap_or_else(|| format!("ara-clip-{}", index + 1));
            let clip_name = region
                .name
                .clone()
                .or_else(|| source.name.clone())
                .unwrap_or_else(|| clip_id.clone());
            rows.push(RegionRow {
                key: key.unwrap_or(0),
                clip_id,
                track_id,
                start_sec: region.start_in_playback_time,
                duration_sec: region.duration_in_playback_time.max(0.0),
                source_start_sec: outside,
                source_end_sec: outside,
                playback_rate,
                name: clip_name,
                source_id: source.persistent_id.clone(),
                modification_id: region.audio_modification_persistent_id.clone(),
                source_sample_rate: source.sample_rate,
                source_duration_sec: source.duration_seconds,
                source_channels: source.channel_count,
                degenerate: true,
            });
            clip_regions.push(index);
            continue;
        }
        // 【为什么带容差】终点是 raw_start + durPlay × playback_rate 算出来的，与
        // duration = sampleCount / sampleRate 之间必然有**浮点尾差**（实测 Cubase：
        // 整段素材的 region 打出 [0.000000, 31.798583] exceeds (31.798583s)，两者
        // 只差最后一个 ulp）。原来的严格 < 让**每一条覆盖到源尾的 region** 都命中，
        // 真机日志里刷了 187 次，把真正需要关注的越界淹掉。容差取一个源采样周期：
        // 亚采样的越界本来就是 ARA 定义的"读作静音"，不构成需要留痕的事实。
        let span_epsilon = 1.0 / source.sample_rate.max(1.0);
        if raw_end > source_span_end + span_epsilon {
            // 修好起点折算后这条**不应再出现**（折算后的窗口恰好落在源内）。保留它作为回归哨兵：
            // 一旦宿主换了折算口径，它会是第一个报警的地方。限流，避免每 region 每次重算都打。
            hifishifter_kernel::log_limiter::emit_limited_key(
                log::Level::Warn,
                "ara.mapping.window-clamped",
                format_args!(
                    "[ara] playback_region #{index}: consumed source window [{raw_start:.6}, {raw_end:.6}] \
                     exceeds the source ({:.6}s at {} Hz); clamping to the source so the tail renders as \
                     silence instead of failing the whole timeline",
                    source.duration_seconds,
                    source.sample_rate,
                ),
            );
        }

        rows.push(RegionRow {
            key: key.unwrap_or(0),
            clip_id,
            track_id,
            start_sec: region.start_in_playback_time,
            // 【为什么不把长度夹到"可渲染的源跨度"】工程长度是**宿主**的事实：插件里的
            // clip 必须与宿主里那条 item 一样长，否则界面会显示一个比宿主短的片段。
            // "源窗口被夹短"造成的样本缺口由渲染层补零（见 render/input.rs）：
            // ARA 对"读到源尾之后"的定义就是静音，缺的那截不是错误。
            duration_sec: region.duration_in_playback_time.max(0.0),
            source_start_sec: source_span_start,
            source_end_sec: source_span_end,
            playback_rate,
            name: clip_name,
            source_id: source.persistent_id.clone(),
            modification_id: region.audio_modification_persistent_id.clone(),
            source_sample_rate: source.sample_rate,
            source_duration_sec: source.duration_seconds,
            source_channels: source.channel_count,
            degenerate: false,
        });
        // 下标是**原文档下标**（ara-clip-{index+1} 与它一致），所以身份在
        // "中间有 region 被跳过"时也保持稳定 —— 不会因为跳过而整体前移。
        clip_regions.push(index);
    }

    Ok(MappingRows {
        tracks,
        rows,
        clip_regions,
        skipped,
    })
}

/// 一行可核对的摘要。
///
/// 【为什么把格式钉死】采集日志要能被 diff：判据 A1（"插件看到的数与工程实际一致"）
/// 就是靠比对这一行得出的。字段顺序与拼写变了，历史日志就不可比。
pub fn summary_line(document: &AraDocument, timeline: &TimelineState) -> String {
    let region_sequences: usize = document
        .musical_contexts
        .iter()
        .map(|context| context.region_sequences.len())
        .sum();
    format!(
        "ara: sources={} modifications={} regionSequences={} playbackRegions={} clips={}",
        document.audio_sources.len(),
        document.audio_modifications.len(),
        region_sequences,
        document.playback_regions.len(),
        timeline.clips.len(),
    )
}

/// 记录每个 clip 的播放起点，供宿主移动 item 后核对 ARA 更新。
///
/// 【为什么只打前 8 项】这一行此前是**全量数组**：104 个 clip 就是约 1.5 KB，而它在
/// 每一次收口（宿主每做一次编辑）都会打一遍 —— 现场那份 3 小时日志里它是纯体积。
/// 它要回答的问题只有两个："这一轮有哪些 clip"与"前几个的起点对不对"，而后者看
/// 前 8 个就够。总数仍在行里，于是"少了几个"依然读得出来。
pub fn clip_starts_line(timeline: &TimelineState) -> String {
    const HEAD: usize = 8;
    let total = timeline.clips.len();
    let starts = timeline
        .clips
        .iter()
        .take(HEAD)
        .map(|clip| format!("{:.6}", clip.start_sec))
        .collect::<Vec<_>>();
    format!("ara: clipStartsSec=[{}] n={total}", starts.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 一份与探针 Task 1 采集形状一致的文档：一条源、一条修改、一条序列、两条 region。
    ///
    /// region 0 表达拉伸（`durationMod=1.0` / `durationPlay=2.0` ⇒ rate 0.5），
    /// region 1 不拉伸（rate 1.0）。
    fn probe_shaped_document() -> AraDocument {
        ara_document_from_json(
            r#"{
                "documentName": "session",
                "audioSources": [
                    { "persistentID": "C:/audio/one.wav", "name": "one", "sampleRate": 48000.0,
                      "sampleCount": 144000, "durationSeconds": 3.0, "channelCount": 2,
                      "sampleAccessEnabled": true }
                ],
                "musicalContexts": [
                    { "name": "ctx", "regionSequences": [
                        { "name": "Track A", "orderIndex": 0, "playbackRegionCount": 2 }
                    ] }
                ],
                "audioModifications": [
                    { "persistentID": "mod-1", "audioSourcePersistentID": "C:/audio/one.wav" }
                ],
                "playbackRegions": [
                    { "name": "clip a", "audioSourcePersistentID": "C:/audio/one.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 0.5, "durationInModificationTime": 1.0,
                      "startInPlaybackTime": 4.0, "durationInPlaybackTime": 2.0,
                      "isTimestretchEnabled": false },
                    { "audioSourcePersistentID": "C:/audio/one.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 1.5, "durationInModificationTime": 0.5,
                      "startInPlaybackTime": 6.0, "durationInPlaybackTime": 0.5 }
                ]
            }"#,
        )
        .expect("probe-shaped document parses")
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "expected {expected}, got {actual}"
        );
    }

    /// take 的 `playback_rate` 在 JSON 里是 **f32**（内核模型的列类型），
    /// 所以按 f32 精度比较，不能用 f64 的 1e-9。
    fn assert_rate(actual: f32, expected: f64) {
        assert!(
            (f64::from(actual) - expected).abs() < 1e-6,
            "expected {expected}, got {}",
            actual
        );
    }

    /// **Cubase 15 的现场读数**：48 kHz / 1526332 帧素材放进 44.1 kHz 工程。
    ///
    /// `durationMod = durationPlay = 34.610703`，而 34.610703 × 44100 恰好等于源帧数 ——
    /// 宿主把修改时长按**工程**速率折算。真实播放速率是 44100/48000 = 0.91875：
    /// 31.7986 s 的源内容要铺满 34.6107 s 的工程时间。
    fn cubase_rate_mismatched_document() -> AraDocument {
        let mut doc = ara_document_from_json(
            r#"{
                "documentName": "session",
                "audioSources": [
                    { "persistentID": "C:/media/Vocal-5-1.wav", "name": "vocal",
                      "sampleRate": 48000.0, "sampleCount": 1526332,
                      "durationSeconds": 31.798583333333334, "channelCount": 2,
                      "sampleAccessEnabled": true }
                ],
                "musicalContexts": [
                    { "name": "ctx", "regionSequences": [
                        { "name": "Vocal", "orderIndex": 0, "playbackRegionCount": 1 }
                    ] }
                ],
                "audioModifications": [
                    { "persistentID": "mod-1", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav" }
                ],
                "playbackRegions": [
                    { "name": "vocal", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 0.0, "durationInModificationTime": 34.610703,
                      "startInPlaybackTime": 0.0, "durationInPlaybackTime": 34.610703 }
                ]
            }"#,
        )
        .expect("rate-mismatched document parses");
        doc.project_sample_rate = Some(44100.0);
        doc
    }

    /// **Cubase 15 连续分割的现场读数**：同一条源，七条半段的 `startMod` / `durPlay`
    /// 直接取自 2026-10-13 真机日志（22:21–22:22 会话）。见
    /// [`tests::a_nonzero_modification_start_is_converted_into_source_seconds`]。
    fn cubase_split_document() -> AraDocument {
        let mut doc = ara_document_from_json(
            r#"
            {
                "documentName": "session",
                "audioSources": [
                    { "persistentID": "C:/media/Vocal-5-1.wav", "name": "vocal",
                      "sampleRate": 48000.0, "sampleCount": 1526332,
                      "durationSeconds": 31.798583333333334, "channelCount": 2,
                      "sampleAccessEnabled": true }
                ],
                "musicalContexts": [
                    { "name": "ctx", "regionSequences": [
                        { "name": "Vocal", "orderIndex": 0, "playbackRegionCount": 8 }
                    ] }
                ],
                "audioModifications": [
                    { "persistentID": "mod-1", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav" }
                ],
                "playbackRegions": [
                    { "name": "s10", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 10.0, "durationInModificationTime": 24.610703,
                      "startInPlaybackTime": 10.0, "durationInPlaybackTime": 24.610703 },
                    { "name": "s16", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 16.0, "durationInModificationTime": 18.610703,
                      "startInPlaybackTime": 16.0, "durationInPlaybackTime": 18.610703 },
                    { "name": "s20", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 20.0, "durationInModificationTime": 14.610703,
                      "startInPlaybackTime": 20.0, "durationInPlaybackTime": 14.610703 },
                    { "name": "s22", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 22.0, "durationInModificationTime": 12.610703,
                      "startInPlaybackTime": 22.0, "durationInPlaybackTime": 12.610703 },
                    { "name": "s26", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 26.0, "durationInModificationTime": 8.610703,
                      "startInPlaybackTime": 26.0, "durationInPlaybackTime": 8.610703 },
                    { "name": "s28", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 28.0, "durationInModificationTime": 6.610703,
                      "startInPlaybackTime": 28.0, "durationInPlaybackTime": 6.610703 },
                    { "name": "s30", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 30.0, "durationInModificationTime": 4.610703,
                      "startInPlaybackTime": 30.0, "durationInPlaybackTime": 4.610703 },
                    { "name": "s32", "audioSourcePersistentID": "C:/media/Vocal-5-1.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 32.0, "durationInModificationTime": 2.610703,
                      "startInPlaybackTime": 32.0, "durationInPlaybackTime": 2.610703 }
                ]
            }"#,
        )
        .expect("split document parses");
        doc.project_sample_rate = Some(44100.0);
        doc
    }

    /// 宿主通报工程速率时，48 kHz 素材进 44.1 kHz 工程必须得到 0.91875 的播放速率，
    /// 且**不能**再夹源窗口 —— 31.7986 s 的源内容要完整消费。
    ///
    /// 【为什么这是回归测试】此前 `playback_rate = durationMod / durationPlay`，两个数同在
    /// 工程速率域，比值恒为 1；真实速率被抹平后，素材按自身速率播完、剩下的工程时间留白，
    /// 用户听感是"ARA 前后不一致"。而夹窗口那个缓解恰好相反：它保音高、丢内容。
    #[test]
    fn a_rate_mismatched_source_is_stretched_not_clamped_when_the_host_reports_the_project_rate() {
        let doc = cubase_rate_mismatched_document();
        assert_eq!(
            resolve_project_rate(&doc).origin,
            ProjectRateOrigin::Host,
            "宿主通报的速率必须优先于推导"
        );
        assert!(
            has_observed_time_stretch(&doc),
            "两个时长相等但速率不是 1：这条 region 确实在拉伸"
        );

        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert!(outcome.skipped.is_empty(), "{:?}", outcome.skipped);
        let clip = &outcome.timeline.clips[0];
        let take = &clip.takes[0];
        assert_rate(take.playback_rate, 44100.0 / 48000.0);
        assert_close(take.source_start_sec, 0.0);
        // 源窗口是**折算后**的消费跨度：34.610703 × 0.91875 ≈ 31.7986 s，正好整条源。
        // 用 1e-5 而不是 1e-9：`playback_rate` 经 JSON 落到 f32，回读时已损失一位。
        assert!(
            (take.source_end_sec - 31.798583333333334).abs() < 1e-5,
            "got {}",
            take.source_end_sec
        );
        assert_close(clip.length_sec, 34.610703);
    }

    /// **Cubase 15 连续分割的现场读数**：48 kHz / 31.798583 s 素材放进 44.1 kHz 工程，
    /// 一条 region 在 10 / 16 / 20 / 22 / 26 / 28 / 30 s 处被分割后的七条半段。
    ///
    /// 【为什么必须钉住这一条】前三轮（共 75 项）把"分割报错 / 片段消失"归因于祖先歧义与
    /// 身份派生，全部修完、日志证明生效，用户仍然报错 —— 因为真因是这里：
    /// `source_span_start` 取了**工程秒**的 `startInModificationTime` 却当成**源秒**用。
    /// 越界量 = `startMod × (1 − 44100/48000)`，实测七条依次是
    /// 0.8125 / 1.3000 / 1.6250 / 1.7875 / 2.1125 / 2.2750 / 2.4375 s，与上式**误差为 0**。
    /// 起点 ≥ 31.1 s 的片段因此整条被判"落在源外"而跳过（"片段失踪"）。
    ///
    /// 【为什么既有测试没抓到】所有既有夹具的 `startInModificationTime` 都是 0，而
    /// `0 × 0.91875 = 0` —— 缺陷在起点为 0 时完全不可见。本测试是全仓第一个起点非零的夹具。
    #[test]
    fn a_nonzero_modification_start_is_converted_into_source_seconds() {
        let doc = cubase_split_document();
        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert!(outcome.skipped.is_empty(), "{:?}", outcome.skipped);
        assert_eq!(outcome.timeline.clips.len(), 8);

        let ratio = 44100.0 / 48000.0;
        // 八条半段的 `startMod + durPlay` 都等于整条素材的工程秒长度 34.610703，
        // 所以折算后**每一条的源窗终点都恰好落在源尾**，一条都不该被夹、更不该被跳过。
        //
        // 【为什么最后一条是 32.0 s】它是"片段失踪"的边界：`32.0 > 31.798583`（源长），
        // 所以**起点不折算**时 `source_span_start` 会被夹成源尾、与 `source_span_end` 相等，
        // 整条被判 `SourceWindowOutsideSource` 跳过 —— 这正是用户看到的"分割后片段失踪"。
        for (clip, (start_mod, dur_play)) in outcome.timeline.clips.iter().zip([
            (10.0, 24.610703),
            (16.0, 18.610703),
            (20.0, 14.610703),
            (22.0, 12.610703),
            (26.0, 8.610703),
            (28.0, 6.610703),
            (30.0, 4.610703),
            (32.0, 2.610703),
        ]) {
            let take = &clip.takes[0];
            // 时间线位置与长度是**工程秒**，原样透传（只有源窗需要折算）。
            assert!((clip.start_sec - start_mod).abs() < 1e-6);
            assert!((clip.length_sec - dur_play).abs() < 1e-6);
            let expected_start = start_mod * ratio;
            assert!(
                (take.source_start_sec - expected_start).abs() < 1e-6,
                "startMod={start_mod}: expected source_start={expected_start}, got {}",
                take.source_start_sec
            );
            // 终点是整条源（34.610703 × 0.91875 = 31.798583）—— 折算把起点带上之后，
            // 它不再越界；越界曾经正是"片段失踪"的成因。
            assert!(
                (take.source_end_sec - 31.798583333333334).abs() < 1e-5,
                "startMod={start_mod}: expected source_end≈31.7986, got {}",
                take.source_end_sec
            );
            assert_rate(take.playback_rate, ratio);
            // 位置（不是时长）决定窗口起点，所以 playback_rate 的拉伸分量不参与它。
            assert!(
                take.source_end_sec <= 31.798583333333334 + 1e-6,
                "startMod={start_mod}: window must stay inside the source"
            );
        }
    }

    /// 拿不到工程速率时**不猜**：退回夹窗口 + 保音高的既有降级，并记下现场数字。
    #[test]
    fn a_rate_mismatched_source_falls_back_to_clamping_when_no_project_rate_is_known() {
        let mut doc = cubase_rate_mismatched_document();
        doc.project_sample_rate = None;
        // 推导路径被 `startInModificationTime > 0` 之外的判据挡住前先确认：
        // 这条 region 覆盖整条源，所以推导**会**成功 —— 要测"未知"必须连源帧数一并抹掉。
        doc.audio_sources[0].sample_count = 0;
        assert_eq!(
            resolve_project_rate(&doc).origin,
            ProjectRateOrigin::Unknown
        );

        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert!(outcome.skipped.is_empty(), "{:?}", outcome.skipped);
        let take = &outcome.timeline.clips[0].takes[0];
        // 速率退回宿主比值（1.0），源窗口夹到源的真实长度。
        assert_rate(take.playback_rate, 1.0);
        assert_close(take.source_end_sec, 31.798583333333334);
    }

    /// 宿主没通报工程速率时**不猜** —— 这条契约曾经被违反过，必须钉住。
    ///
    /// 【为什么不能推导】`sampleCount / durationMod` 看似给出工程速率，但它在数学上
    /// **不可识别**：源跨度折算后恒等于 `sampleCount / sr`，与推导值无关（见
    /// [`resolve_project_rate`] 的推导）。也就是说"素材率 ≠ 工程率的整条 region"与
    /// "被裁剪过的 region"给出的数据**完全一样**。真实反例是 REAPER 夹具：44100 Hz /
    /// 88200 帧、region 取 0.5 s，推导给出 176400 Hz 并据此把源窗口放大 4 倍，
    /// 参数曲线锚点随之整体错位（`source_parameter_atlas_moves_and_stretches_…`
    /// 因此由 0.5 步进变成 0.125 步进）。
    ///
    /// 所以这里断言：没有宿主通报就没有速率，映射退回夹窗口 + 保音高。
    #[test]
    fn no_project_rate_means_no_correction_rather_than_a_guess() {
        let mut doc = cubase_rate_mismatched_document();
        doc.project_sample_rate = None;
        let resolved = resolve_project_rate(&doc);
        assert_eq!(resolved.origin, ProjectRateOrigin::Unknown);
        assert_eq!(resolved.rate, 0.0);

        let take = &ara_document_to_timeline_reporting(&doc)
            .expect("document maps")
            .timeline
            .clips[0]
            .takes[0];
        // 速率退回宿主比值，源窗口夹到源的真实长度 —— 音高保住了，尾部留白。
        assert_rate(take.playback_rate, 1.0);
        assert_close(take.source_end_sec, 31.798583333333334);
    }

    /// 宿主自己声明的拉伸必须**保留**，不能被速率校正抹掉。
    #[test]
    fn a_host_declared_stretch_survives_the_rate_correction() {
        let doc = probe_shaped_document();
        let clip = &ara_document_to_timeline(&doc).unwrap().clips[0];
        // 源率 48000、工程率未知 ⇒ 校正因子缺席，比值 0.5 原样保留。
        assert_rate(clip.takes[0].playback_rate, 0.5);
    }

    /// 同源同工程率下，宿主的拉伸比值与速率校正**相乘**。
    #[test]
    fn the_rate_correction_multiplies_the_host_ratio() {
        let mut doc = probe_shaped_document();
        doc.project_sample_rate = Some(44100.0);
        // 48 kHz 源、44.1 kHz 工程、宿主声明 0.5 ⇒ 0.5 × 44100/48000。
        let clip = &ara_document_to_timeline(&doc).unwrap().clips[0];
        assert_rate(clip.takes[0].playback_rate, 0.5 * 44100.0 / 48000.0);
    }

    /// 明显荒谬的工程速率必须被拒，不能拿去折算任何东西。
    #[test]
    fn an_implausible_reported_project_rate_is_ignored() {
        let mut doc = cubase_rate_mismatched_document();
        doc.project_sample_rate = Some(1.0);
        doc.audio_sources[0].sample_count = 0;
        assert_eq!(
            resolve_project_rate(&doc).origin,
            ProjectRateOrigin::Unknown,
            "1 Hz 不是可信的工程速率"
        );
    }

    /// **REAPER 现场读数（2026-12-12 18:28–18:31）**：44.1 kHz / 332.397279 s 的素材放进
    /// 48 kHz 工程，两条 item 的 `SOFFS` 分别是 315.3503275 与 307.4496206。
    ///
    /// 【为什么这两条能判死域】"修改时间是工程域"这一假设要求源窗口落在
    /// `[0, 332.397279 ÷ (48000/44100) = 305.390000]` 之内 —— 而这两条都越过它，
    /// 于是假设被**证伪**，域只能是源域。旧实现无条件乘 `projectRate/sourceRate`，
    /// 把它们算到 343.24 s / 334.6 s 并整条丢弃（现场日志 `#16` / `#46`）。
    fn reaper_late_region_document() -> AraDocument {
        let mut doc = ara_document_from_json(
            r#"{
                "documentName": "session",
                "audioSources": [
                    { "persistentID": "C:/media/take.wav", "name": "take", "sampleRate": 44100.0,
                      "sampleCount": 14658720, "durationSeconds": 332.39727891156463,
                      "channelCount": 1, "sampleAccessEnabled": true }
                ],
                "musicalContexts": [
                    { "name": "ctx", "regionSequences": [
                        { "name": "Track", "orderIndex": 0, "playbackRegionCount": 2 }
                    ] }
                ],
                "audioModifications": [
                    { "persistentID": "mod-1", "audioSourcePersistentID": "C:/media/take.wav" }
                ],
                "playbackRegions": [
                    { "name": "late", "audioSourcePersistentID": "C:/media/take.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 315.350327, "durationInModificationTime": 0.475302,
                      "startInPlaybackTime": 200.0, "durationInPlaybackTime": 0.475302 },
                    { "name": "later", "audioSourcePersistentID": "C:/media/take.wav",
                      "audioModificationPersistentID": "mod-1", "regionSequenceIndex": 0,
                      "startInModificationTime": 307.449621, "durationInModificationTime": 0.335675,
                      "startInPlaybackTime": 201.0, "durationInPlaybackTime": 0.335675 }
                ]
            }"#,
        )
        .expect("reaper-shaped document parses");
        doc.project_sample_rate = Some(48000.0);
        doc
    }

    /// **域 = 源域时，靠后的 region 必须原样落在源内。**
    ///
    /// 【为什么这是本轮最关键的一条回归】用户报的"片段不显示 + 永远等待宿主音频"，
    /// 真因就是这两条 region 被算到源外并整条丢弃；而它们越界的**唯一**原因是起点被
    /// 无条件乘了 48000/44100 = 1.088435。
    #[test]
    fn reaper_source_domain_keeps_late_regions_inside_the_source() {
        let doc = reaper_late_region_document();
        assert_eq!(
            resolve_modification_domain(&doc),
            ModificationTimeDomain::Source,
            "两条越界的 startMod 证伪了工程域假设"
        );
        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert!(outcome.skipped.is_empty(), "{:?}", outcome.skipped);
        assert_eq!(outcome.timeline.clips.len(), 2, "两条都必须映射出来");

        let take = &outcome.timeline.clips[0].takes[0];
        assert_close(take.source_start_sec, 315.350327);
        assert!(
            (take.source_end_sec - (315.350327 + 0.475302)).abs() < 1e-5,
            "got {}",
            take.source_end_sec
        );
        // 源域下"一秒就是一秒"：PLAYRATE 1.0 的 item 不该被再乘一次速率校正。
        assert_rate(take.playback_rate, 1.0);
    }

    /// **Cubase 15 的工程域仍然必须乘速率校正**（不能因为修 REAPER 把这条路径删掉）。
    #[test]
    fn cubase_project_domain_still_scales_the_start() {
        let doc = cubase_split_document();
        assert_eq!(
            resolve_modification_domain(&doc),
            ModificationTimeDomain::Project
        );
        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert!(outcome.skipped.is_empty(), "{:?}", outcome.skipped);
        let take = &outcome.timeline.clips[0].takes[0];
        // s10：startMod = 10 ⇒ 源窗口起点 10 × 44100/48000 = 9.1875。
        assert!(
            (take.source_start_sec - 9.1875).abs() < 1e-6,
            "{}",
            take.source_start_sec
        );
        assert_rate(take.playback_rate, 44100.0 / 48000.0);
    }

    /// **工程率 == 源率时两种域逐位相同**：乘法是恒等，判定结果不影响任何读数。
    #[test]
    fn equal_rates_make_the_domain_irrelevant() {
        let mut doc = reaper_late_region_document();
        doc.project_sample_rate = Some(44100.0);
        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert!(outcome.skipped.is_empty(), "{:?}", outcome.skipped);
        let take = &outcome.timeline.clips[0].takes[0];
        assert_close(take.source_start_sec, 315.350327);
        assert_rate(take.playback_rate, 1.0);
    }

    /// **判不出来时保持历史行为**（按工程域折算），并限流报一行读数。
    ///
    /// 【为什么必须保留这一支】两条指纹都不成立时（短 region、没有任何整份覆盖），
    /// 任何"猜一个域"的做法都会在另一台宿主上整体偏 8.8%。宁可保持改动前的行为，
    /// 也不能把判据建立在不可识别的数据上。
    #[test]
    fn unknown_domain_keeps_the_legacy_scale_and_reports_once() {
        let mut doc = probe_shaped_document();
        doc.project_sample_rate = Some(44100.0);
        // region 0：startMod 0.5 / durMod 1.0，源 3.0 s ⇒ 两种假设都落在源内 ⇒ 无证据。
        assert_eq!(
            resolve_modification_domain(&doc),
            ModificationTimeDomain::Unknown
        );
        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        let take = &outcome.timeline.clips[0].takes[0];
        assert_close(take.source_start_sec, 0.5 * 44100.0 / 48000.0);
    }

    /// **域判定与速率算式必须同源**：域说"源域"⇒ 速率恰为宿主比值；否则恰为比值 × 校正。
    ///
    /// 【为什么钉这条】两者此前各判一次（`region_playback_rate` 内部自带一份指纹），
    /// 判据迟早分叉 —— 本次现场就是分叉的现场。
    #[test]
    fn domain_resolution_agrees_with_region_playback_rate() {
        for doc in [
            reaper_late_region_document(),
            cubase_rate_mismatched_document(),
            cubase_split_document(),
        ] {
            let domain = resolve_modification_domain(&doc);
            let project_rate = resolve_project_rate(&doc).rate;
            for region in &doc.playback_regions {
                let source = doc
                    .audio_sources
                    .iter()
                    .find(|source| source.persistent_id == region.audio_source_persistent_id)
                    .expect("fixture region points at a known source");
                let host_ratio =
                    region.duration_in_modification_time / region.duration_in_playback_time;
                let rate = region_playback_rate(region, source.sample_rate, project_rate, domain);
                let expected = if domain.scales_positions() {
                    host_ratio * (project_rate / source.sample_rate)
                } else {
                    host_ratio
                };
                assert!(
                    (rate - expected).abs() < 1e-9,
                    "domain={} rate={rate} expected={expected}",
                    domain.as_str()
                );
            }
        }
    }

    #[test]
    fn json_round_trip_reads_the_probe_shape() {
        let doc = probe_shaped_document();
        assert_eq!(doc.document_name, "session");
        assert_eq!(doc.audio_sources.len(), 1);
        assert_eq!(doc.audio_sources[0].persistent_id, "C:/audio/one.wav");
        assert_eq!(doc.audio_sources[0].name.as_deref(), Some("one"));
        assert!(doc.audio_sources[0].sample_access_enabled);
        assert_eq!(doc.audio_modifications[0].persistent_id, "mod-1");
        assert_eq!(doc.playback_regions[0].region_sequence_index, Some(0));
        assert_eq!(doc.playback_regions[1].name, None);
    }

    #[test]
    fn source_rates_and_stretch_are_read_from_the_document() {
        let doc = probe_shaped_document();
        assert_eq!(source_sample_rates(&doc), vec![48000]);
        // region 0 的 mod/play 时长不等 ⇒ 观察到拉伸。
        assert!(has_observed_time_stretch(&doc));

        let untimed = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0 }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [{ "playbackRegionCount": 1 }] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "durationInModificationTime": 1.0, "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .expect("untimed document parses");
        assert_eq!(source_sample_rates(&untimed), vec![44100]);
        assert!(!has_observed_time_stretch(&untimed));
    }

    #[test]
    fn mapping_projects_track_and_clip_geometry_and_take_media() {
        let doc = probe_shaped_document();
        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");

        assert!(outcome.skipped.is_empty());
        assert_eq!(outcome.clip_regions, vec![0, 1]);

        assert_eq!(outcome.timeline.tracks.len(), 1);
        let track = &outcome.timeline.tracks[0];
        assert_eq!(track.id, "ara-track-0");
        assert_eq!(track.name, "Track A");
        assert_eq!(track.order, 0);

        assert_eq!(outcome.timeline.clips.len(), 2);
        let clip = &outcome.timeline.clips[0];
        assert_eq!(clip.id, "ara-clip-1");
        assert_eq!(clip.track_id, "ara-track-0");
        assert_eq!(clip.name, "clip a");
        assert_close(clip.start_sec, 4.0);
        assert_close(clip.length_sec, 2.0);

        // take 物化到扁平投影：源窗口是**正放口径**（startMod .. startMod+durMod）。
        assert_eq!(clip.source_path.as_deref(), Some("C:/audio/one.wav"));
        assert_close(clip.source_start_sec, 0.5);
        assert_close(clip.source_end_sec, 1.5);
        assert_eq!(clip.source_sample_rate, Some(48000));
        assert_eq!(clip.source_channels, Some(2));
        assert_eq!(clip.duration_sec, Some(3.0));
        // 拉伸由时长比值表达，而不是 isTimestretchEnabled 旗标。
        assert!((clip.playback_rate - 0.5).abs() < 1e-6);

        // 第二条 region 名字缺席时回退到源名，且不拉伸。
        let second = &outcome.timeline.clips[1];
        assert_eq!(second.id, "ara-clip-2");
        assert_eq!(second.name, "one");
        assert_close(second.start_sec, 6.0);
        assert!((second.playback_rate - 1.0).abs() < 1e-6);
    }

    #[test]
    fn playback_rate_comes_from_the_duration_ratio_not_the_stretch_flag() {
        // 旗标为 false，但时长确实不等：映射仍必须按比值给出速率。
        let doc = probe_shaped_document();
        assert!(!doc.playback_regions[0].is_timestretch_enabled);
        let clip = &ara_document_to_timeline(&doc).unwrap().clips[0];
        assert!((clip.playback_rate - 0.5).abs() < 1e-6);
    }

    /// 宿主给的修改时长可以超出源本身，而这不是它的错：素材采样率与工程采样率不同时，
    /// 宿主按**工程**速率折算修改时长。
    ///
    /// 实测 Cubase 15：48kHz / 1526332 帧素材进 44.1kHz 工程，宿主给
    /// `durationMod = durationPlay = 34.610703`，而 34.610703 × 44100 = 1526332，恰好是
    /// 源帧数；乘源速率 48000 则得 1661314，凭空多出 8.2%。
    ///
    /// 旧行为把这个越界一路带到渲染校验，被 `SnapshotError::InvalidGeometry` **致命**
    /// 拒绝 —— 整条时间线一条片段都发布不出来，用户看到
    /// "尚未应用：unsupported host region: InvalidGeometry"。这里钉住：越界绝不赔上整条时间线。
    ///
    /// 【本用例为什么退回夹窗口】这个夹具没有宿主通报的工程速率（`project_sample_rate`
    /// 缺席），而推导路径已被证明不可识别（见 [`resolve_project_rate`]）。所以速率保持
    /// 宿主比值 1.0、源窗口夹到源长度 —— 这是**已知会丢尾部内容**的降级，但它保音高、
    /// 不发明拉伸。真正带速率的那条路径由
    /// `a_rate_mismatched_source_is_stretched_not_clamped_…` 覆盖。
    #[test]
    fn a_modification_window_beyond_the_source_is_not_fatal() {
        // 源：48000 Hz / 144000 帧 = 3.0 s。region 声明的修改窗口 3.2635 s = 144000/44100，
        // 正是"宿主按工程速率折算"的形状。
        let doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 48000.0, "sampleCount": 144000,
                      "durationSeconds": 3.0, "channelCount": 2, "sampleAccessEnabled": true }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [{ "playbackRegionCount": 1 }] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "startInModificationTime": 0.0, "durationInModificationTime": 3.2635,
                      "startInPlaybackTime": 0.0, "durationInPlaybackTime": 3.2635 }
                ]
            }"#,
        )
        .expect("document parses");

        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        // 关键断言：**不跳过、不失败** —— clip 必须发布出来。
        assert!(
            outcome.skipped.is_empty(),
            "a window past the source must not drop the clip: {:?}",
            outcome.skipped.iter().map(|s| s.reason).collect::<Vec<_>>()
        );
        assert_eq!(outcome.timeline.clips.len(), 1);

        let clip = &outcome.timeline.clips[0];
        // 播放几何保持宿主原值：clip 仍是 3.2635 s。
        assert_close(clip.length_sec, 3.2635);
        // 没有工程速率 ⇒ 不猜，速率保持宿主比值。
        assert_rate(clip.takes[0].playback_rate, 1.0);
        assert_close(clip.source_start_sec, 0.0);
        // 源窗口夹到源的真实长度：越界部分由渲染读成静音，而不是去读不存在的样本。
        assert_close(clip.source_end_sec, 3.0);
    }

    /// **身份必须来自 region key，而不是 region 在文档里的位置。**
    ///
    /// 【为什么这是回归测试】`ara-clip-{index+1}` 是位置派生的：宿主删掉靠前一条 region
    /// 之后，其后所有 clip 的 id 整体前移，而参数表（`params_by_root_track`、
    /// parameter atlas、`track_bindings`）全部按 id 索引 —— 于是编辑挂到错误的 clip 上，
    /// 或干脆查不到身份。这正是 Cubase 下"编辑操作不更新 ARA"的直接机理。
    ///
    /// 这条测试构造"删掉第一条 region"前后的两份文档，断言**存活** clip 的身份不变。
    #[test]
    fn clip_identity_comes_from_the_region_key_not_the_position() {
        // 三条 region，key 分别是 11 / 22 / 33（同一条源、同一条修改）。
        let mut doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0, "sampleCount": 88200,
                      "durationSeconds": 2.0, "channelCount": 2, "sampleAccessEnabled": true }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [{ "name": "T", "orderIndex": 0, "playbackRegionCount": 3 }] }
                ],
                "playbackRegions": [
                    { "name": "a", "audioSourcePersistentID": "s",
                      "audioModificationPersistentID": "m", "regionSequenceIndex": 0,
                      "startInModificationTime": 0.0, "durationInModificationTime": 0.5,
                      "startInPlaybackTime": 0.0, "durationInPlaybackTime": 0.5 },
                    { "name": "b", "audioSourcePersistentID": "s",
                      "audioModificationPersistentID": "m", "regionSequenceIndex": 0,
                      "startInModificationTime": 0.5, "durationInModificationTime": 0.5,
                      "startInPlaybackTime": 0.5, "durationInPlaybackTime": 0.5 },
                    { "name": "c", "audioSourcePersistentID": "s",
                      "audioModificationPersistentID": "m", "regionSequenceIndex": 0,
                      "startInModificationTime": 1.0, "durationInModificationTime": 0.5,
                      "startInPlaybackTime": 1.0, "durationInPlaybackTime": 0.5 }
                ]
            }"#,
        )
        .expect("document parses");
        let identities = MappingIdentities {
            region_keys: vec![11, 22, 33],
            sequence_ids: vec![String::new()],
            live_sequences: vec![true],
        };
        let before =
            ara_document_to_timeline_with_identities(&doc, &identities).expect("document maps");
        assert_eq!(
            before
                .timeline
                .clips
                .iter()
                .map(|c| c.id.as_str())
                .collect::<Vec<_>>(),
            vec!["ara-region-11", "ara-region-22", "ara-region-33"]
        );

        // 宿主销毁了第一条 region：文档里只剩 b 与 c，而**它们的 key 不变**。
        doc.playback_regions.remove(0);
        let after = ara_document_to_timeline_with_identities(
            &doc,
            &MappingIdentities {
                region_keys: vec![22, 33],
                sequence_ids: vec![String::new()],
                live_sequences: vec![true],
            },
        )
        .expect("document maps");
        assert_eq!(
            after
                .timeline
                .clips
                .iter()
                .map(|c| c.id.as_str())
                .collect::<Vec<_>>(),
            vec!["ara-region-22", "ara-region-33"],
            "删除靠前的 region 不能改变其余 clip 的身份"
        );
        // 几何也跟着走：b 仍在 0.5 s 起。
        assert_close(after.timeline.clips[0].start_sec, 0.5);
    }

    /// **track 的排序值取宿主的 `orderIndex`，而 region→track 归属仍按扁平位置。**
    ///
    /// 【为什么两件事必须分开】内核按 `order` 排序显示轨道，所以 `orderIndex` 是"宿主
    /// 认为的次序"；而 `region_sequence_of` 返回的是**扁平位置**下标，`track_ids` 必须
    /// 按同一顺序排列，否则 region 会挂到错误的轨道上。把数组按 orderIndex 重排会同时
    /// 破坏归属 —— 所以这里只改排序值。
    #[test]
    fn track_order_follows_the_host_order_index_while_attribution_stays_positional() {
        let doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0, "sampleCount": 88200,
                      "durationSeconds": 2.0, "channelCount": 2, "sampleAccessEnabled": true }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [
                        { "name": "second", "orderIndex": 5, "playbackRegionCount": 1 },
                        { "name": "first", "orderIndex": 1, "playbackRegionCount": 1 }
                    ] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "regionSequenceIndex": 0, "startInModificationTime": 0.0,
                      "durationInModificationTime": 0.5, "startInPlaybackTime": 0.0,
                      "durationInPlaybackTime": 0.5 },
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "regionSequenceIndex": 1, "startInModificationTime": 0.5,
                      "durationInModificationTime": 0.5, "startInPlaybackTime": 0.5,
                      "durationInPlaybackTime": 0.5 }
                ]
            }"#,
        )
        .expect("document parses");
        let timeline = ara_document_to_timeline(&doc).expect("document maps");
        // 排序值来自 orderIndex（5 与 1），不是枚举序号（0 与 1）。
        assert_eq!(timeline.tracks[0].order, 5);
        assert_eq!(timeline.tracks[1].order, 1);
        // 而归属仍按位置：第 0 条 region 挂第 0 条 track，第 1 条挂第 1 条。
        assert_eq!(timeline.clips[0].track_id, timeline.tracks[0].id);
        assert_eq!(timeline.clips[1].track_id, timeline.tracks[1].id);
    }

    /// 没有身份信息时退回位置派生 —— 探针/测试夹具仍可工作。
    #[test]
    fn identity_falls_back_to_the_position_when_no_key_is_supplied() {
        let doc = probe_shaped_document();
        let timeline = ara_document_to_timeline(&doc).expect("document maps");
        assert_eq!(timeline.clips[0].id, "ara-clip-1");
        assert_eq!(timeline.tracks[0].id, "ara-track-0");
    }

    /// 整条 region 都落在源之外时跳过该 clip —— 与"源不存在"分开记因，但同样不失败。
    #[test]
    fn a_region_entirely_outside_the_source_keeps_the_clip_and_plays_silence() {
        let doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 48000.0, "sampleCount": 144000,
                      "durationSeconds": 3.0, "channelCount": 2, "sampleAccessEnabled": true }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [{ "playbackRegionCount": 1 }] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "startInModificationTime": 5.0, "durationInModificationTime": 1.0,
                      "startInPlaybackTime": 0.0, "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .expect("document parses");

        // 【I9：整窗越界只降级一段音频，绝不让片段消失】
        //
        // 旧行为是"这条 region 不存在"：不产出行 ⇒ 装配时该 item 拿不到媒体身份 ⇒
        // 界面上一条永远"正在等待宿主完成音频分配"的占位 ⇒ 它进不了 `clip_ids` ⇒
        // 显示/分析两份投影永久不同（自激渲染的燃料）。现在它是一条**退化 clip**：
        // 有名字、有几何、有媒体身份，源窗口收成空 ⇒ 渲染输出静音。
        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert!(
            outcome.skipped.is_empty(),
            "越界不再计入跳过：{:?}",
            outcome.skipped
        );
        assert_eq!(outcome.timeline.clips.len(), 1, "片段必须仍然存在");
        let take = &outcome.timeline.clips[0].takes[0];
        assert_close(take.source_start_sec, 3.0);
        assert_close(take.source_end_sec, 3.0);
        assert_eq!(
            SkipReason::SourceWindowOutsideSource.as_str(),
            "source_window_outside_source"
        );
    }

    #[test]
    fn zero_length_region_is_skipped_without_failing_the_document() {
        let doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0 }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [{ "playbackRegionCount": 1 }] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "durationInPlaybackTime": 0.0 }
                ]
            }"#,
        )
        .expect("document parses");

        // 整份映射**不**失败（这正是"一个零长度 item 打死整个插件"的修复点）。
        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert!(outcome.timeline.clips.is_empty());
        assert_eq!(
            outcome.skipped,
            vec![SkippedRegion {
                index: 0,
                reason: SkipReason::NonPositivePlaybackDuration,
            }]
        );
        assert_eq!(
            SkipReason::NonPositivePlaybackDuration.as_str(),
            "non_positive_duration"
        );
    }

    #[test]
    fn unknown_source_and_modification_are_skipped_locally_with_reasons() {
        let doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0 }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [{ "playbackRegionCount": 2 }] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "missing", "audioModificationPersistentID": "m",
                      "durationInPlaybackTime": 1.0 },
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "missing",
                      "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .expect("document parses");

        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert!(outcome.timeline.clips.is_empty());
        assert_eq!(
            outcome.skipped,
            vec![
                SkippedRegion {
                    index: 0,
                    reason: SkipReason::UnknownSource,
                },
                SkippedRegion {
                    index: 1,
                    reason: SkipReason::UnknownModification,
                },
            ]
        );
        assert_eq!(SkipReason::UnknownSource.as_str(), "unknown_source");
        assert_eq!(
            SkipReason::UnknownModification.as_str(),
            "unknown_modification"
        );
    }

    #[test]
    fn clip_regions_keeps_original_indices_when_a_middle_region_is_skipped() {
        // 【为什么钉这条】调用方靠 `clip_regions` 把身份挂回 region key；一旦有 region
        // 被跳过，按顺序 zip 就会整体错位，把身份挂到错误的 clip 上。
        let doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0 }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [{ "playbackRegionCount": 3 }] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "startInPlaybackTime": 0.0, "durationInPlaybackTime": 1.0 },
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "startInPlaybackTime": 1.0, "durationInPlaybackTime": 0.0 },
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "startInPlaybackTime": 2.0, "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .expect("document parses");

        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert_eq!(outcome.clip_regions, vec![0, 2]);
        assert_eq!(
            outcome.skipped,
            vec![SkippedRegion {
                index: 1,
                reason: SkipReason::NonPositivePlaybackDuration,
            }]
        );
        // clip id 也按**原文档下标**生成，跳过后不前移。
        let ids = outcome
            .timeline
            .clips
            .iter()
            .map(|clip| clip.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["ara-clip-1", "ara-clip-3"]);
    }

    #[test]
    fn fallback_ownership_splits_by_declared_region_counts() {
        // 没有 regionSequenceIndex 的探针 dump：按各序列声明的数量顺序切分。
        let doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0 }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [
                        { "name": "A", "playbackRegionCount": 1 },
                        { "name": "B", "playbackRegionCount": 1 }
                    ] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "startInPlaybackTime": 0.0, "durationInPlaybackTime": 1.0 },
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "startInPlaybackTime": 1.0, "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .expect("document parses");

        let timeline = ara_document_to_timeline(&doc).expect("document maps");
        assert_eq!(timeline.tracks.len(), 2);
        assert_eq!(timeline.tracks[0].id, "ara-track-0");
        assert_eq!(timeline.tracks[1].id, "ara-track-1");
        assert_eq!(timeline.clips[0].track_id, "ara-track-0");
        assert_eq!(timeline.clips[1].track_id, "ara-track-1");
    }

    /// 声明数量与扁平列表对不上**不再整份失败**：按声明数量切分，多出来的 region 归到
    /// 第一条序列。宿主不填 `playbackRegionCount` 时插件仍要能显示片段，而不是一片空白。
    #[test]
    fn declared_count_mismatch_falls_back_to_the_first_sequence() {
        let doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0 }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [{ "playbackRegionCount": 1 }] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "durationInPlaybackTime": 1.0 },
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .expect("document parses");

        // 声明 1 条、实际 2 条 ⇒ 两条都落在首条序列上，映射成功而不是整份失败。
        let timeline = ara_document_to_timeline(&doc).expect("mismatch must not be fatal");
        assert_eq!(timeline.clips.len(), 2);
        assert!(timeline
            .clips
            .iter()
            .all(|clip| clip.track_id == "ara-track-0"));
    }

    /// 完全没有 region sequence 时，region 无轨可归 —— 如实逐条跳过，而不是整份失败。
    #[test]
    fn regions_without_any_sequence_are_skipped_individually() {
        let doc = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0 }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .expect("document parses");
        let outcome = ara_document_to_timeline_reporting(&doc).expect("must not be fatal");
        assert!(outcome.timeline.clips.is_empty());
        assert_eq!(outcome.skipped.len(), 1);
        assert_eq!(outcome.skipped[0].reason, SkipReason::UnknownRegionSequence);
    }

    #[test]
    fn explicit_region_sequence_index_wins_and_out_of_range_is_skipped() {
        // 显式边存在时**不**做声明数量一致性检查。
        let explicit = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0 }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [
                        { "playbackRegionCount": 0 },
                        { "playbackRegionCount": 0 }
                    ] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "regionSequenceIndex": 1, "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .expect("document parses");
        let outcome =
            ara_document_to_timeline_reporting(&explicit).expect("explicit ownership maps");
        assert!(outcome.skipped.is_empty());
        assert_eq!(outcome.timeline.clips[0].track_id, "ara-track-1");

        // 越界的显式下标 ⇒ 该 region 被跳过，其余照常。
        let out_of_range = ara_document_from_json(
            r#"{
                "audioSources": [
                    { "persistentID": "s", "sampleRate": 44100.0 }
                ],
                "audioModifications": [
                    { "persistentID": "m", "audioSourcePersistentID": "s" }
                ],
                "musicalContexts": [
                    { "regionSequences": [{ "playbackRegionCount": 0 }] }
                ],
                "playbackRegions": [
                    { "audioSourcePersistentID": "s", "audioModificationPersistentID": "m",
                      "regionSequenceIndex": 5, "durationInPlaybackTime": 1.0 }
                ]
            }"#,
        )
        .expect("document parses");
        let outcome = ara_document_to_timeline_reporting(&out_of_range).expect("document maps");
        assert!(outcome.timeline.clips.is_empty());
        assert_eq!(
            outcome.skipped,
            vec![SkippedRegion {
                index: 0,
                reason: SkipReason::UnknownRegionSequence,
            }]
        );
        assert_eq!(
            SkipReason::UnknownRegionSequence.as_str(),
            "unknown_region_sequence"
        );
    }

    #[test]
    fn summary_and_clip_start_lines_are_stable() {
        let doc = probe_shaped_document();
        let timeline = ara_document_to_timeline(&doc).expect("document maps");
        assert_eq!(
            summary_line(&doc, &timeline),
            "ara: sources=1 modifications=1 regionSequences=1 playbackRegions=2 clips=2"
        );
        assert_eq!(
            clip_starts_line(&timeline),
            "ara: clipStartsSec=[4.000000,6.000000] n=2"
        );
    }

    #[test]
    fn default_bpm_is_pinned() {
        assert_eq!(default_bpm(), 120.0);
    }

    /// **宿主给的序列颜色必须透到轨道上。**
    ///
    /// 【为什么值得一条测试】`ARARegionSequenceProperties::color` 是 ARA 2.0 Draft 就
    /// 有的字段（`ARAInterface.h:793`），而此前它被解析后即丢弃 —— 插件里的轨道全是
    /// 默认色，多轨工程里认不出谁是谁。这条钉住"读进来的颜色确实到了时间线上"。
    #[test]
    fn a_host_sequence_color_becomes_the_track_color() {
        // 【为什么是 `r##"`】载荷里有 `"#3366cc"`，而 `"#` 会提前结束 `r#"` 原始串。
        let doc = ara_document_from_json(
            r##"{
                "documentName": "session",
                "audioSources": [{ "persistentID": "C:/a.wav", "name": "a", "sampleRate": 48000.0,
                    "sampleCount": 48000, "durationSeconds": 1.0, "channelCount": 1,
                    "sampleAccessEnabled": true }],
                "musicalContexts": [{ "name": "ctx", "regionSequences": [
                    { "name": "Vocal", "orderIndex": 0, "color": "#3366cc",
                      "playbackRegionCount": 1 }] }],
                "audioModifications": [{ "persistentID": "m1", "audioSourcePersistentID": "C:/a.wav" }],
                "playbackRegions": [{ "name": "r", "audioSourcePersistentID": "C:/a.wav",
                    "audioModificationPersistentID": "m1", "regionSequenceIndex": 0,
                    "startInModificationTime": 0.0, "durationInModificationTime": 1.0,
                    "startInPlaybackTime": 0.0, "durationInPlaybackTime": 1.0 }]
            }"##,
        )
        .expect("document with a colored sequence parses");
        let outcome = ara_document_to_timeline_reporting(&doc).expect("document maps");
        assert_eq!(outcome.timeline.tracks.len(), 1);
        assert_eq!(
            outcome.timeline.tracks[0].color, "#3366cc",
            "宿主的序列颜色必须成为轨道颜色"
        );
    }

    /// **回归：一条没有任何 playback region 的 region sequence 不得变成一行轨道。**
    ///
    /// 【现场】ARA 里用"文件 → 导入音频"：宿主为它新建了一条轨，那条轨没有被本实例
    /// 采纳（不在 `ui_scope` 里），它的 item 于是永远进不了清单 —— 而 ARA 文档里那条
    /// **空** region sequence 反而被映射成一行轨。用户看到的是"凭空多出一条轨道"，
    /// 重载之后又消失（重载后 `ui_scope` 仍不含它，于是它不再被呈现；音频却留在
    /// 错的地方）。
    ///
    /// 【契约】映射层只按**宿主文档里真实存在的 region** 造轨：零 region 的序列在本
    /// 实例里没有任何可见内容。用户在宿主里自己新建的空轨不受影响 —— 它的权威在
    /// 宿主清单（`present_host_inventory` 会为 `ui_tracks` 的每一条轨建行）。
    #[test]
    fn a_region_sequence_with_no_playback_region_is_not_a_track() {
        let mut doc: AraDocument = serde_json::from_str(
            r#"{
                "audioSources": [{ "persistentID": "src", "sampleRate": 48000, "sampleCount": 480000 }],
                "audioModifications": [{ "persistentID": "mod", "audioSourcePersistentID": "src" }],
                "musicalContexts": [{ "regionSequences": [
                    { "name": "with regions", "orderIndex": 0 },
                    { "name": "host made it and never used it", "orderIndex": 1 }] }],
                "playbackRegions": [
                    { "audioSourcePersistentID": "src", "audioModificationPersistentID": "mod",
                      "regionSequenceRef": 11,
                      "startInModificationTime": 0.0, "durationInModificationTime": 1.0,
                      "startInPlaybackTime": 0.0, "durationInPlaybackTime": 1.0 }]
            }"#,
        )
        .expect("document parses");
        doc.sequence_refs = vec![11, 22];
        let identities = MappingIdentities {
            region_keys: vec![7],
            sequence_ids: vec!["a".into(), "b".into()],
            live_sequences: vec![true, true],
        };
        let outcome =
            ara_document_to_timeline_with_identities(&doc, &identities).expect("document maps");
        let ids: Vec<&str> = outcome
            .timeline
            .tracks
            .iter()
            .map(|track| track.id.as_str())
            .collect();
        assert_eq!(
            ids,
            vec!["ara-sequence-a"],
            "零 region 的序列不得产出一行空轨：{ids:?}"
        );
        assert_eq!(
            outcome.timeline.clips.len(),
            1,
            "有 region 的那条必须照常出现"
        );
        assert_eq!(outcome.timeline.clips[0].track_id, "ara-sequence-a");
    }

    /// **宿主重建 region sequence 不得把同一批片段拆到两条轨。**
    ///
    /// 【为什么这是问题四的主回归】宿主分割 item 时常 `destroyRegionSequence(旧)` +
    /// `createRegionSequence(新)`。旧实现按扁平位置下标归属，新序列换 slot 后
    /// 存活 region 仍指向旧槽 ⇒ 旧槽生成一条空轨、新槽生成一条有片段的轨 ——
    /// 用户看到"第 1 次分割多出一条轨，第 2 次分割旧轨才消失"。
    #[test]
    fn a_rebuilt_region_sequence_does_not_split_one_take_across_two_tracks() {
        let mut doc: AraDocument = serde_json::from_str(
            r#"{
                "audioSources": [{ "persistentID": "src", "sampleRate": 48000, "sampleCount": 480000 }],
                "audioModifications": [{ "persistentID": "mod", "audioSourcePersistentID": "src" }],
                "musicalContexts": [{ "regionSequences": [
                    { "name": "old", "orderIndex": 0 },
                    { "name": "new", "orderIndex": 0 }] }],
                "playbackRegions": [
                    { "audioSourcePersistentID": "src", "audioModificationPersistentID": "mod",
                      "regionSequenceIndex": 1, "regionSequenceRef": 42,
                      "startInModificationTime": 0.0, "durationInModificationTime": 0.5,
                      "startInPlaybackTime": 0.0, "durationInPlaybackTime": 0.5 },
                    { "audioSourcePersistentID": "src", "audioModificationPersistentID": "mod",
                      "regionSequenceIndex": 1, "regionSequenceRef": 42,
                      "startInModificationTime": 0.5, "durationInModificationTime": 0.5,
                      "startInPlaybackTime": 0.5, "durationInPlaybackTime": 0.5 }]
            }"#,
        )
        .expect("document parses");
        // 旧序列 7 已被宿主销毁，新序列 42 存活。
        doc.sequence_refs = vec![7, 42];
        let identities = MappingIdentities {
            region_keys: vec![11, 22],
            sequence_ids: vec!["old".into(), "new".into()],
            live_sequences: vec![false, true],
        };
        let outcome =
            ara_document_to_timeline_with_identities(&doc, &identities).expect("document maps");
        assert_eq!(
            outcome.timeline.tracks.len(),
            1,
            "已销毁的序列不得留下一条空轨"
        );
        assert_eq!(outcome.timeline.clips.len(), 2, "两个半段都必须保留");
        assert!(
            outcome
                .timeline
                .clips
                .iter()
                .all(|clip| clip.track_id == "ara-sequence-new"),
            "两个半段必须落在同一条存活轨道上：{:?}",
            outcome
                .timeline
                .clips
                .iter()
                .map(|clip| clip.track_id.as_str())
                .collect::<Vec<_>>()
        );
    }
}
