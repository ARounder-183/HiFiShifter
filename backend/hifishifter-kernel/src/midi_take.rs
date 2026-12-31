//! MIDI Take 的数据模型、迁移与派生算法。
//!
//! ## 这一层为什么存在
//!
//! 历史上 `ClipTake.midi_note_data` 同时承担两件事：保存音符内容，以及
//! “覆盖这一段原始音高线”。前者是**内容**，后者是**派生**。两者混在一个
//! `Option<Vec<MidiNoteEvent>>` 里，于是任何看到非空音符的消费者都只能猜：
//! 这是一条 MIDI 片段，还是一条音高参考块？
//!
//! 本模块把两者拆开：
//!
//! - [`MidiTakeData`] 是 Take 级 MIDI 内容的权威；
//! - [`MidiTakeData::pitch_source`] 是它**作为音高来源**的派生规则（可选）；
//! - `ClipTake::midi_note_data` 降为**旧版本兼容镜像**。
//!
//! ## 为什么是“派生”而不是“角色”
//!
//! 角色是互斥枚举：一条 take 要么是音符内容，要么是音高参考。而“这条贝斯既是
//! 我要编辑的 MIDI，也是人声音高线的来源”是最常见的需求。派生是内容的一个
//! **函数**，不是内容的另一种形态 —— 于是它可以与内容正交存在、可以原地开关、
//! 可以跟着编辑实时变化，而且永远不需要落盘。
//!
//! 旧实现把“提取一部分音符当参考”表达成“复制出一个新片段”，代价是两份数据：
//! 改了源音符，参考线不跟着变，而用户以为它们是一份。派生模型下，“提取”只是
//! 给 take 设一个字段（外加可选的静音），没有第二个来源。
//!
//! 所有时间仍是**源域秒**，与音频 Take、内核渲染和现有 `MidiNoteEvent` 完全
//! 同一把尺子。这里刻意不引入 beats 时钟：MIDI 导入后应当和音频一样，在工程
//! BPM 改变时保持绝对时间不变。

use crate::midi_import::MidiNoteEvent;
use serde::{Deserialize, Serialize};

/// Take 内容长度的**物理上限**（秒）：24 小时。
///
/// 【为什么与前端同一个数】前端 `MIDI_TAKE_LENGTH.max` 与它逐字同构：两个数一旦
/// 分家，就会出现一段"画得出来、存不下"的区间 —— 用户在 24 小时之后画的东西
/// 会在下一次 normalize 时被悄悄丢掉。
pub const MIDI_TAKE_MAX_SEC: f64 = 86_400.0;

/// 旧工程的 MIDI Take 用途（**只读迁移类型**）。
///
/// 【为什么还留着】它是 `MidiTakeData.role` 的反序列化目标：旧工程文件里写着
/// `role: "pitch_reference"`，[`MidiTakeData::normalize`] 把它折算进
/// `pitch_source` 之后立刻清空，此后永不落盘（见 `skip_serializing`）。
/// 新代码不得再读它 —— 判据是 [`MidiTakeData::has_pitch_source`]。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MidiTakeRole {
    #[default]
    MidiTake,
    PitchReference,
}

/// 复调压平策略。
///
/// 【为什么没有 `Channel(u8)` 了】“只要通道 3”与“通道 1 和 3”是同一个概念的
/// 两个取值，不是两种模式。通道选择搬到 [`PitchSourceOptions::channels`] 之后，
/// 压平方式只剩“同时发声时取哪个”，两者正交。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MidiFlattenMode {
    /// 同时发声的音符取最高音（旧行为）。
    #[default]
    Highest,
    /// 同时发声的音符取最低音。
    Lowest,
}

/// 音高来源：这条 take 作为 `pitch_orig` 的一个来源。
///
/// 【为什么不是“角色”】角色是互斥的，而“这条 MIDI 既是内容又是参考”是最常见的
/// 需求。派生是内容的一个函数，不是内容的另一种形态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PitchSourceOptions {
    /// 参与派生的通道掩码（bit i = 通道 i）。0xFFFF = 全部通道。
    ///
    /// 【为什么是掩码而不是 `Channel(u8)`】“只要通道 3”与“通道 1 和 3”是同一个
    /// 概念的两个取值，不是两种模式。旧实现的 `MidiFlattenMode::Channel(u8)` 只能
    /// 表达前者，于是“按通道提取”不得不为每个通道各建一条片段。
    #[serde(default = "default_pitch_source_channels")]
    pub channels: u16,
    /// 复调压平：同时发声的音符取最高 / 最低。
    #[serde(default)]
    pub flatten: MidiFlattenMode,
    /// 首尾音符之间是否填满（旧 `midi_fill_gaps`，装配时生效）。
    #[serde(default)]
    pub fill_gaps: bool,
}

/// 音高来源的**状态**：开关与规则是两个字段。
///
/// 【为什么不是 Option<PitchSourceOptions>】「是否启用」与「用什么规则」是两个
/// 问题。合成一个可空字段的后果是：关掉来源就等于**忘掉规则**，重开时只能拿
/// 当前选区重新猜一遍 —— 用户明明选过「只要第 3 通道、取最低音」，关一次再开
/// 就变成了整条 take。
///
/// 现在关闭只翻 enabled，options 原样保留。它同时是「关闭来源不改动任何音符」
/// 的前提：开关不是内容，只是这条内容的一个只读投影开关。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct PitchSourceState {
    /// 是否作为音高来源参与派生 / 装配 / 导出。
    pub enabled: bool,
    /// 派生规则。关闭时仍然保留（见类型说明）。
    pub options: PitchSourceOptions,
}

impl PitchSourceState {
    /// 启用并给出规则（菜单里「选一个规则」= 一次点击同时打开）。
    pub fn enabled_with(options: PitchSourceOptions) -> Self {
        Self {
            enabled: true,
            options,
        }
    }

    /// 是否是「出厂默认」（关闭且规则也是默认）—— 落盘时省略这种状态。
    pub fn is_default(&self) -> bool {
        !self.enabled && self.options == PitchSourceOptions::default()
    }
}

/// 旧工程里的两种形状，读到就折算成 PitchSourceState。
#[derive(Deserialize)]
#[serde(untagged)]
enum PitchSourceStateRepr {
    /// 新形状：{ enabled, options }。enabled 必填，否则任何对象都能匹配。
    State {
        enabled: bool,
        #[serde(default)]
        options: PitchSourceOptions,
    },
    /// 旧形状：{ channels, flatten, fill_gaps } = 已启用。
    Legacy(PitchSourceOptions),
}

impl<'de> Deserialize<'de> for PitchSourceState {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let repr = PitchSourceStateRepr::deserialize(deserializer)?;
        Ok(match repr {
            PitchSourceStateRepr::State { enabled, options } => Self { enabled, options },
            PitchSourceStateRepr::Legacy(options) => Self {
                enabled: true,
                options,
            },
        })
    }
}

/// 全部 16 个通道都参与派生。
pub fn default_pitch_source_channels() -> u16 {
    0xFFFF
}

/// 音高的**全序键**：把 f32 映射成保序的 u32（负数取反、非负数翻符号位）。
///
/// 【为什么要它】派生压平需要"按音高排序的活动音符集合"，而 `f32` 没有
/// `Ord`。逐个用 `total_cmp` 比较在有序容器里做不到 O(log n)；映射成 u32 之后
/// `BTreeSet<(u32, usize)>` 的键序与 `total_cmp` 完全一致（音符已被
/// `normalize` 夹在 0..=127，不含 NaN）。
pub fn pitch_order_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

impl Default for PitchSourceOptions {
    fn default() -> Self {
        Self {
            channels: default_pitch_source_channels(),
            flatten: MidiFlattenMode::Highest,
            fill_gaps: false,
        }
    }
}

impl PitchSourceOptions {
    /// 该通道是否参与派生（越界通道按“开”处理，避免旧数据把音符吞掉）。
    pub fn channel_enabled(&self, channel: u8) -> bool {
        if channel >= 16 {
            return true;
        }
        self.channels & (1 << channel) != 0
    }

    /// 掩码里唯一的那个通道（用于“只以通道 N 为来源”的菜单勾选态）。
    pub fn single_channel(&self) -> Option<u8> {
        let mut found = None;
        for channel in 0..16u8 {
            if self.channels & (1 << channel) == 0 {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(channel);
        }
        found
    }

    /// 掩码是否为空（与“空内容”同义；菜单里“恢复为全部通道”永远可用）。
    pub fn is_empty(&self) -> bool {
        // `channels` 是 u16，掩码本身就是 16 位；再 `& 0xFFFF` 是无操作。
        self.channels == 0
    }
}

/// 音高线**取自哪里**（独立 App 的「取自 MIDI 片段」出处）。
///
/// 【为什么独立于 [`PitchSourceState`]】`PitchSourceState` 是 `Copy` 的三个标量规则，
/// 而「取自哪条片段」带一个 id 字符串。把 id 塞进规则会让规则不再是 `Copy` ——
/// 而 `Copy` 是 `options == PitchSourceOptions::default()` 这类判据与试听热路径的
/// 前提。
///
/// 【为什么是「出处」而不是「再算一遍」】`attach_midi_pitch_source` 把源音符
/// **写进目标 take 本身**（I707，与 ARA 同构：一个 item 的 take 同时持有音频与
/// MIDI）。因此压平只有一条路径（[`MidiTakeData::flatten_with`]，I705），本字段
/// 不参与压平 —— 它只回答两个问题：横幅上的「取自「Bass」」写谁，以及源片段被
/// 删掉之后这条参考还算不算数。
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PitchSourceTarget {
    /// 自己的音符（默认值；插件里恒为它）。
    #[default]
    Own,
    /// 独立 App 的「取自 MIDI 片段」：音符已经写进本 take，这里只留出处。
    Clip {
        clip_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        take_id: Option<String>,
    },
}

impl PitchSourceTarget {
    /// 是不是「自己的音符」——落盘时省略该状态。
    pub fn is_own(&self) -> bool {
        matches!(self, Self::Own)
    }

    /// 出处片段 id（自己的音符没有出处）。
    pub fn clip_id(&self) -> Option<&str> {
        match self {
            Self::Own => None,
            Self::Clip { clip_id, .. } => Some(clip_id),
        }
    }

    /// 出处 take id（空 = 源片段的 active take）。
    pub fn take_id(&self) -> Option<&str> {
        match self {
            Self::Own => None,
            Self::Clip { take_id, .. } => take_id.as_deref().filter(|id| !id.is_empty()),
        }
    }
}

/// 旧压平方式（含已删除的 `Channel(u8)`）。只用于读旧工程。
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MidiFlattenModeLegacy {
    #[default]
    Highest,
    Lowest,
    Channel(u8),
}

/// 旧 `pitch_reference` 选项。只用于读旧工程。
///
/// 【为什么不写一份自定义 Deserialize】只为一个字段手写反序列化，会让
/// `deny_unknown_fields` / 默认值 / 别名三件事全部退化成手工维护。一个
/// `skip_serializing` 的私有字段把这笔债关在 [`MidiTakeData::normalize`] 里。
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
pub struct LegacyPitchReferenceOptions {
    #[serde(default)]
    pub fill_gaps: bool,
    #[serde(default)]
    pub flatten: MidiFlattenModeLegacy,
}

/// 不影响音符配对的 MIDI 表情/控制事件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MidiExpressionEvent {
    pub time_sec: f64,
    pub kind: MidiExpressionKind,
}

/// 一类 MIDI 表情事件。保留原始语义，不执行任何设备逻辑。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MidiExpressionKind {
    ControlChange {
        channel: u8,
        controller: u8,
        value: u8,
    },
    /// -8192..=8191（MIDI 1.0 的 14-bit 弯音，中心为 0）。
    PitchBend {
        channel: u8,
        value: i16,
    },
    ProgramChange {
        channel: u8,
        program: u8,
    },
    ChannelAftertouch {
        channel: u8,
        value: u8,
    },
    PolyAftertouch {
        channel: u8,
        key: u8,
        value: u8,
    },
    SysEx {
        data: Vec<u8>,
    },
    Meta {
        kind: u8,
        data: Vec<u8>,
    },
    /// 宿主事件表里无法语义化、但必须原样写回的 message。
    ///
    /// 【为什么不是丢弃】SysEx / Meta / 私有状态一旦被翻译成语义事件，就必然
    /// 在“重新编码”时丢掉一部分字节。Raw 保存完整 message，事件列表可以只读，
    /// 但写回是逐字节无损的。
    Raw {
        data: Vec<u8>,
    },
}

/// 控制器事件能否**无损**写回宿主。
///
/// 【为什么这是一个显式能力位，而不是“暂时不做”】插件写回走
/// `MIDI_SetAllEvts`（整表替换），而 `encode_events` 只编码 CC / PB / PC /
/// channel AT / poly AT —— sys_ex 与 meta 会被**静默抹掉**。因此读取时就要
/// 算出来：这条 take 里有没有“我们写不回去”的事件。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ExpressionRoundTrip {
    /// 写回是无损的（独立 App，或这条 take 里没有 sys_ex / meta）。
    Full,
    /// 只能写回音符与控制器事件；sys_ex / meta 会丢，因此控制器行只读。
    NotesAndControllersOnly,
}

/// MIDI 试听设置。只影响监听，不进入 `pitch_orig`、混音导出或渲染缓存。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MidiPreviewSettings {
    #[serde(default = "default_preview_enabled")]
    pub enabled: bool,
    #[serde(default = "default_preview_gain_db")]
    pub gain_db: f32,
    #[serde(default)]
    pub timbre: MidiPreviewTimbre,
    #[serde(default = "default_preview_polyphony")]
    pub polyphony: u16,
    /// 试听通道掩码：bit i 置位表示通道 i 参与试听（默认全开）。
    ///
    /// 【为什么属于试听而不是片段属性】它回答的是“这段 MIDI 我想听哪几路”，
    /// 不是“这段 MIDI 是什么”。放在这里，切通道就只是一次试听设置变更，
    /// 不触碰音符、不改 content_hash、也不会被写回宿主。
    #[serde(default = "default_preview_channels")]
    pub channels: u16,
}

/// 全部 16 个通道都参与试听。
fn default_preview_channels() -> u16 {
    0xFFFF
}

impl MidiPreviewSettings {
    /// 该通道是否参与试听（越界通道按“开”处理，避免旧数据把音符吞掉）。
    pub fn channel_enabled(&self, channel: u8) -> bool {
        if channel >= 16 {
            return true;
        }
        self.channels & (1 << channel) != 0
    }
}

fn default_preview_enabled() -> bool {
    true
}
fn default_preview_gain_db() -> f32 {
    -12.0
}
fn default_preview_polyphony() -> u16 {
    32
}
/// 试听设置的**补丁**：只改传入的字段，其余保持不变。
///
/// 【为什么不是整份设置】试听设置还有音色/复音数等字段；每次开关都构造一份
/// `MidiPreviewSettings::default()` 会把用户调过的音色与复音数静默重置。
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MidiPreviewPatch {
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub gain_db: Option<f32>,
    #[serde(default)]
    pub timbre: Option<MidiPreviewTimbre>,
    #[serde(default)]
    pub polyphony: Option<u16>,
    /// 试听通道掩码（bit i = 通道 i）。
    #[serde(default)]
    pub channels: Option<u16>,
}

impl MidiPreviewPatch {
    pub fn apply(self, settings: &mut MidiPreviewSettings) {
        if let Some(enabled) = self.enabled {
            settings.enabled = enabled;
        }
        if let Some(gain) = self.gain_db.filter(|gain| gain.is_finite()) {
            settings.gain_db = gain.clamp(-60.0, 12.0);
        }
        if let Some(timbre) = self.timbre {
            settings.timbre = timbre;
        }
        if let Some(polyphony) = self.polyphony {
            settings.polyphony = polyphony.clamp(1, 64);
        }
        if let Some(channels) = self.channels {
            settings.channels = channels;
        }
    }
}

impl Default for MidiPreviewSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            gain_db: -12.0,
            timbre: MidiPreviewTimbre::default(),
            polyphony: 32,
            channels: default_preview_channels(),
        }
    }
}

/// 试听音色。不是 GM 还原，只提供三种轻量参考音色。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MidiPreviewTimbre {
    #[default]
    SoftSine,
    Triangle,
    Saw,
}

pub fn default_pitch_bend_ranges() -> [f32; 16] {
    [2.0; 16]
}

/// Take 级 MIDI 内容的**权威**表示。
///
/// 音符的 `start_sec` / `end_sec` 是 Take 源域秒；允许重叠（复调）。
/// `length_sec` 是内容总长度，空 MIDI item 也仍然可循环/裁剪。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MidiTakeData {
    /// 音高来源的状态（开关 + 规则）。派生规则，**不是**内容。
    ///
    /// 【为什么不进 content_hash】改了来源通道或开关，音符一个都没变，撤销栈里
    /// 不该出现一次「内容变更」。派生规则与内容正交，见 refresh_hash。
    #[serde(default, skip_serializing_if = "PitchSourceState::is_default")]
    pub pitch_source: PitchSourceState,

    /// 这条 take 的音高线**取自哪里**（出处，不参与压平）。见 [`PitchSourceTarget`]。
    ///
    /// 关闭来源时保留（与 options 一样）；`pitch_reference()` 只在 enabled 时
    /// 把它暴露给界面，于是关闭后横幅 / 徽标消失，重开仍能看见「取自 X」。
    #[serde(default, skip_serializing_if = "PitchSourceTarget::is_own")]
    pub pitch_target: PitchSourceTarget,

    /// 旧工程迁移：读到 `role` 就折算进 `pitch_source`，随后清空，永不落盘。
    #[serde(default, skip_serializing, rename = "role")]
    pub legacy_role: Option<MidiTakeRole>,

    /// 旧工程迁移：旧的 `pitch_reference` 选项（含 `Channel(n)`）。
    #[serde(default, skip_serializing, rename = "pitch_reference")]
    pub legacy_pitch_reference: Option<LegacyPitchReferenceOptions>,

    #[serde(default)]
    pub notes: Vec<MidiNoteEvent>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expression: Vec<MidiExpressionEvent>,
    #[serde(default)]
    pub length_sec: f64,
    #[serde(default)]
    pub source_bpm: f64,
    #[serde(default)]
    pub ticks_per_beat: u16,
    #[serde(default = "default_pitch_bend_ranges")]
    pub pitch_bend_ranges: [f32; 16],
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tempo_map: Vec<MidiTempoEvent>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub time_signatures: Vec<MidiTimeSignatureEvent>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub key_signatures: Vec<MidiKeySignatureEvent>,
    #[serde(default)]
    pub name: String,
    /// 产生这份内容的 MIDI 源文件路径（仅当内容来自一次文件导入）。
    ///
    /// 【为什么它属于内容而不是片段】“按轨道拆分”必须重读**原始文件**：多轨合并
    /// 之后，音符已经没有“来自第几条轨道”的标记，而角色 / BPM 这些重建片段的
    /// 参数也属于同一份内容。放在 Take 上让复制 / 换 take 都能带着来源走。
    /// 剪贴板来源没有文件路径，保持空串（拆分入口据此不出现）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source_path: String,
    /// 运行时缓存键；不落盘。加载后由 [`Self::refresh_hash`] 重算。
    #[serde(default, skip_serializing)]
    pub content_hash: String,
    /// 试听设置。与音高来源正交：成为来源**不**关掉试听。
    #[serde(default)]
    pub preview: MidiPreviewSettings,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MidiTempoEvent {
    pub time_sec: f64,
    pub bpm: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MidiTimeSignatureEvent {
    pub time_sec: f64,
    pub numerator: u32,
    pub denominator: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MidiKeySignatureEvent {
    pub time_sec: f64,
    pub sharps_flats: i8,
    #[serde(default)]
    pub minor: bool,
}

impl MidiTakeData {
    /// 从旧音高参考音符迁移。旧数据没有“来源”概念，因此固定为音高来源。
    pub fn from_legacy_notes(notes: Vec<MidiNoteEvent>, fill_gaps: bool, name: String) -> Self {
        let length_sec = notes.iter().map(|n| n.end_sec).fold(0.0f64, f64::max);
        Self {
            pitch_source: PitchSourceState::enabled_with(PitchSourceOptions {
                fill_gaps,
                ..PitchSourceOptions::default()
            }),
            pitch_target: PitchSourceTarget::default(),
            legacy_role: None,
            legacy_pitch_reference: None,
            notes,
            expression: Vec::new(),
            length_sec,
            source_bpm: 0.0,
            ticks_per_beat: 0,
            pitch_bend_ranges: default_pitch_bend_ranges(),
            tempo_map: Vec::new(),
            time_signatures: Vec::new(),
            key_signatures: Vec::new(),
            name,
            source_path: String::new(),
            content_hash: String::new(),
            preview: MidiPreviewSettings {
                enabled: false,
                ..MidiPreviewSettings::default()
            },
        }
    }

    pub fn new_midi_take(notes: Vec<MidiNoteEvent>, length_sec: f64, name: String) -> Self {
        let mut data = Self {
            pitch_source: PitchSourceState::default(),
            notes,
            length_sec,
            name,
            ..Default::default()
        };
        data.normalize();
        data.refresh_hash();
        data
    }

    /// 这条 take 是不是音高来源（I20 的唯一判据）。
    ///
    /// 【只看 enabled】规则是否存在不再等于「是不是来源」：关闭之后规则仍被
    /// 保留（见 PitchSourceState），判据必须只看开关。
    pub fn has_pitch_source(&self) -> bool {
        self.pitch_source.enabled
    }

    /// 只是音符内容、不是来源（旧二态入口读它）。
    pub fn is_pure_midi_take(&self) -> bool {
        !self.pitch_source.enabled
    }

    /// 音高线是否**取自另一条片段**（独立 App 的「取自 MIDI 片段」）。
    ///
    /// 【为什么与 `has_pitch_source` 分开】「是不是来源」与「音符从哪来」是两个
    /// 问题：插件里永远只有前者（恒为自己的音符），独立 App 才有后者。
    pub fn pitch_reference(&self) -> Option<&PitchSourceTarget> {
        if !self.pitch_source.enabled {
            return None;
        }
        (!self.pitch_target.is_own()).then_some(&self.pitch_target)
    }

    /// Take 的**内容长度**（内容长度 / 循环周期，源域秒）。
    ///
    /// 【为什么是 max 而不是「显式值优先」】内容长度描述的是「这段内容有多长」，
    /// 而内容的末端由最后一个音符决定。如果允许显式值**小于**内容末端，用户
    /// 就会得到一条「内容长度 4 秒、却有一个 12 秒的音符」的 take：Loop 周期是 4 秒，
    /// 12 秒的音符永远落在循环之外，试听里根本听不到它，而画布上它明明在。
    ///
    /// 所以这里只有一条规则：
    /// 内容长度 = max(显式内容长度, 最后一个音符末端, 最后一个控制器事件, 0)。
    /// 它可以比内容更长（尾部静音 / 循环留白），但永远不会更短。
    ///
    /// 【为什么控制器事件也算内容】CC / 弯音同样是内容：在 8 秒处画一个 CC、
    /// 而 take 长度停在 4 秒，Loop 周期就是 4 秒 —— 那个 CC **永远不会播**，
    /// 而它明明画在画布上。旧实现只看音符。
    /// [`Self::normalize`] 会把结果写回 length_sec，因此「长度不变量」只有
    /// 一个写入口。前端 features/midiEditor/takeLength.ts 的
    /// resolveTakeLength 与本函数逐字同构（同一组测试向量钉住）。
    pub fn effective_length_sec(&self) -> f64 {
        let explicit = if self.length_sec.is_finite() {
            self.length_sec
        } else {
            0.0
        };
        let last_note_end = self
            .notes
            .iter()
            .map(|n| n.end_sec)
            .filter(|end| end.is_finite())
            .fold(0.0f64, f64::max);
        let last_expression = self
            .expression
            .iter()
            .map(|event| event.time_sec)
            .filter(|time| time.is_finite())
            .fold(0.0f64, f64::max);
        // 所有输入都已过滤成有限值（显式值非有限时归零、音符末端与控制器时间
        // 都先经 is_finite 过滤），因此这里与 max(0.0) 再 min(上限) 逐字等价。
        explicit
            .max(last_note_end)
            .max(last_expression)
            .clamp(0.0, MIDI_TAKE_MAX_SEC)
    }

    /// 旧版本兼容镜像只允许承载音高来源；普通 MIDI Take 必须显式返回空。
    pub fn legacy_mirror_notes(&self) -> Option<Vec<MidiNoteEvent>> {
        if self.has_pitch_source() {
            Some(self.baked_notes())
        } else {
            None
        }
    }

    /// 把所有时间/音高/力度整理成合法、稳定排序的数据。坏事件丢弃。
    ///
    /// 同时完成**旧工程的一次性迁移**：`role` / `pitch_reference` 折算进
    /// `pitch_source`，随后清空。之后旧字段永远是 `None`，落盘时被
    /// `skip_serializing` 抹掉 —— 工程文件因此是单向升级，不产生新旧两份字段。
    pub fn normalize(&mut self) {
        self.migrate_legacy_pitch_source();
        // 【出处与 options 一样，关闭时保留】`pitch_reference()` 只在 enabled 时
        // 返回出处（横幅与徽标随之消失），但 `pitch_target` 本身不清：关闭再打开
        // 必须还能看见「取自 X」。清除只发生在源片段 / 源 take 失效（见
        // `TimelineState::project_pitch_references`）或用户显式重新 attach 时。
        // 旧实现在这里把出处清成 Own，于是 set(enabled:false) 后再 set(enabled:true)
        // 的「取自」时有时无 —— 同一个开关的两次点击得到两种状态。
        self.notes.retain(|n| {
            n.start_sec.is_finite()
                && n.end_sec.is_finite()
                && n.start_sec >= 0.0
                && n.end_sec > n.start_sec
                && n.note.is_finite()
                && (0.0..=127.0).contains(&n.note)
                && n.channel < 16
                && n.velocity <= 127
        });
        for note in &mut self.notes {
            note.end_sec = note.end_sec.max(note.start_sec + 1e-6);
        }
        self.notes.sort_by(|a, b| {
            a.start_sec
                .total_cmp(&b.start_sec)
                .then_with(|| a.note.total_cmp(&b.note))
                .then_with(|| a.channel.cmp(&b.channel))
        });
        self.expression.retain(|event| {
            event.time_sec.is_finite()
                && event.time_sec >= 0.0
                // 物理上界：超过 24 小时的事件一定是坏数据（前端同样夹在这个数）。
                && event.time_sec <= MIDI_TAKE_MAX_SEC
                && match &event.kind {
                    MidiExpressionKind::PitchBend { channel, value } => {
                        *channel < 16 && (-8192..=8191).contains(value)
                    }
                    MidiExpressionKind::ControlChange {
                        channel,
                        controller,
                        value,
                    } => *channel < 16 && *controller <= 127 && *value <= 127,
                    MidiExpressionKind::ProgramChange { channel, program } => {
                        *channel < 16 && *program <= 127
                    }
                    MidiExpressionKind::ChannelAftertouch { channel, value } => {
                        *channel < 16 && *value <= 127
                    }
                    MidiExpressionKind::PolyAftertouch {
                        channel,
                        key,
                        value,
                    } => *channel < 16 && *key <= 127 && *value <= 127,
                    MidiExpressionKind::SysEx { .. }
                    | MidiExpressionKind::Meta { .. }
                    | MidiExpressionKind::Raw { .. } => true,
                }
        });
        self.expression
            .sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        self.length_sec = self.effective_length_sec();
        for range in &mut self.pitch_bend_ranges {
            if !range.is_finite() || *range <= 0.0 || *range > 96.0 {
                *range = 2.0;
            }
        }
        if !self.source_bpm.is_finite() || self.source_bpm <= 0.0 {
            self.source_bpm = 0.0;
        }
        if self.name.is_empty() {
            self.name = "MIDI".to_string();
        }
    }

    /// 把旧 `role` / `pitch_reference` 折算成 `pitch_source`，然后清空旧字段。
    fn migrate_legacy_pitch_source(&mut self) {
        let legacy_role = self.legacy_role.take();
        let legacy = self.legacy_pitch_reference.take();
        if self.pitch_source.enabled {
            return;
        }
        if !matches!(legacy_role, Some(MidiTakeRole::PitchReference)) {
            return;
        }
        self.pitch_source = PitchSourceState::enabled_with(PitchSourceOptions {
            channels: legacy
                .as_ref()
                .map(|options| match options.flatten {
                    MidiFlattenModeLegacy::Channel(n) => 1u16 << n.min(15),
                    _ => default_pitch_source_channels(),
                })
                .unwrap_or_else(default_pitch_source_channels),
            flatten: legacy
                .as_ref()
                .map(|options| match options.flatten {
                    MidiFlattenModeLegacy::Lowest => MidiFlattenMode::Lowest,
                    _ => MidiFlattenMode::Highest,
                })
                .unwrap_or_default(),
            fill_gaps: legacy
                .as_ref()
                .map(|options| options.fill_gaps)
                .unwrap_or(false),
        });
    }

    /// 重新计算内容哈希（音符 + 表情 + 长度 + tempo/拍号/调号）。
    ///
    /// **不含 `pitch_source`**：派生规则不是内容。
    pub fn refresh_hash(&mut self) {
        let canonical = serde_json::json!({
            "notes": self.notes,
            "expression": self.expression,
            "length_sec": self.length_sec,
            "source_bpm": self.source_bpm,
            "ticks_per_beat": self.ticks_per_beat,
            "tempo_map": self.tempo_map,
            "time_signatures": self.time_signatures,
            "key_signatures": self.key_signatures,
        });
        let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
        self.content_hash = blake3::hash(&bytes).to_hex().to_string();
    }

    /// 把弯音烘焙进音符并切分，得到旧音高路径可直接消费的单段音高事件。
    ///
    /// 新路径的音符保存**名义音高**；任何需要“音高线”的消费者（旧镜像、
    /// 参数编辑器基线、音高来源压平）都通过本函数取得已经含弯音的值。
    pub fn baked_notes(&self) -> Vec<MidiNoteEvent> {
        if !self
            .expression
            .iter()
            .any(|event| matches!(event.kind, MidiExpressionKind::PitchBend { .. }))
        {
            return self.notes.clone();
        }
        let mut out = Vec::new();
        for note in &self.notes {
            let channel = note.channel.min(15);
            let range = self.pitch_bend_ranges[channel as usize];
            let mut points: Vec<(f64, f32)> = self
                .expression
                .iter()
                .filter_map(|event| match event.kind {
                    MidiExpressionKind::PitchBend {
                        channel: event_channel,
                        value,
                    } if event_channel == channel
                        && event.time_sec <= note.end_sec
                        && event.time_sec > note.start_sec =>
                    {
                        Some((
                            event.time_sec,
                            (value as f32 / 8192.0 * range).clamp(-96.0, 96.0),
                        ))
                    }
                    _ => None,
                })
                .collect();
            points.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut cursor = note.start_sec;
            let mut bend = self
                .expression
                .iter()
                .filter(|event| event.time_sec <= note.start_sec)
                .filter_map(|event| match event.kind {
                    MidiExpressionKind::PitchBend {
                        channel: event_channel,
                        value,
                    } if event_channel == channel => {
                        Some((value as f32 / 8192.0 * range).clamp(-96.0, 96.0))
                    }
                    _ => None,
                })
                // 反向取最后一条匹配：`next_back` 从尾部起跳，`last` 会扫完整条
                // 迭代器（这里每个音符都要调用一次）。
                .next_back()
                .unwrap_or(0.0);
            for (time, next_bend) in points {
                if time > cursor + 1e-9 {
                    out.push(MidiNoteEvent {
                        start_sec: cursor,
                        end_sec: time,
                        note: (note.note + bend).clamp(0.0, 127.0),
                        velocity: note.velocity,
                        channel,
                        muted: note.muted,
                        release_velocity: note.release_velocity,
                    });
                }
                cursor = time;
                bend = next_bend;
            }
            if note.end_sec > cursor + 1e-9 {
                out.push(MidiNoteEvent {
                    start_sec: cursor,
                    end_sec: note.end_sec,
                    note: (note.note + bend).clamp(0.0, 127.0),
                    velocity: note.velocity,
                    channel,
                    muted: note.muted,
                    release_velocity: note.release_velocity,
                });
            }
        }
        out.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
        out
    }

    /// 按倍率缩放所有时间（BPM 模式/工程 BPM 对齐用）。
    pub fn scale_time(&mut self, factor: f64) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        for note in &mut self.notes {
            note.start_sec *= factor;
            note.end_sec *= factor;
        }
        for event in &mut self.expression {
            event.time_sec *= factor;
        }
        for event in &mut self.tempo_map {
            event.time_sec *= factor;
        }
        for event in &mut self.time_signatures {
            event.time_sec *= factor;
        }
        for event in &mut self.key_signatures {
            event.time_sec *= factor;
        }
        self.length_sec *= factor;
        self.refresh_hash();
    }

    /// 去掉开头空白：所有事件减去第一个音符/事件的时间（不会产生负时间）。
    pub fn trim_leading_silence(&mut self) {
        let first = self
            .notes
            .iter()
            .map(|note| note.start_sec)
            .chain(self.expression.iter().map(|event| event.time_sec))
            .fold(f64::INFINITY, f64::min);
        if !first.is_finite() {
            return;
        }
        let shift = |time: &mut f64| {
            *time = (*time - first).max(0.0);
        };
        for note in &mut self.notes {
            shift(&mut note.start_sec);
            shift(&mut note.end_sec);
        }
        for event in &mut self.expression {
            shift(&mut event.time_sec);
        }
        for event in &mut self.tempo_map {
            shift(&mut event.time_sec);
        }
        for event in &mut self.time_signatures {
            shift(&mut event.time_sec);
        }
        for event in &mut self.key_signatures {
            shift(&mut event.time_sec);
        }
        self.length_sec = (self.length_sec - first).max(0.0);
        self.refresh_hash();
    }

    /// 把另一条轨道的 MIDI 内容并入本 Take（多轨合并）。保留通道与表情。
    pub fn merge_from(&mut self, other: &MidiTakeData, time_offset_sec: f64) {
        // Tempo map, time/key signatures, PPQ and source BPM are file-global.
        // The first track merged into an empty take owns that metadata; later
        // tracks must not overwrite it. Without this, a merged import silently
        // lost its tempo map and exported with a fallback BPM.
        if self.notes.is_empty()
            && self.expression.is_empty()
            && self.source_bpm <= 0.0
            && self.ticks_per_beat == 0
            && self.tempo_map.is_empty()
            && self.time_signatures.is_empty()
            && self.key_signatures.is_empty()
        {
            self.source_bpm = other.source_bpm;
            self.ticks_per_beat = other.ticks_per_beat;
            self.pitch_bend_ranges = other.pitch_bend_ranges;
            self.tempo_map = other.tempo_map.clone();
            self.time_signatures = other.time_signatures.clone();
            self.key_signatures = other.key_signatures.clone();
        }
        for note in &other.notes {
            let mut note = *note;
            note.start_sec += time_offset_sec;
            note.end_sec += time_offset_sec;
            self.notes.push(note);
        }
        for event in &other.expression {
            let mut event = event.clone();
            event.time_sec += time_offset_sec;
            self.expression.push(event);
        }
        self.length_sec = self
            .length_sec
            .max(other.effective_length_sec() + time_offset_sec);
        self.normalize();
        self.refresh_hash();
    }

    /// 这条 take 的派生行（None = 不是音高来源）。
    pub fn pitch_source_notes(&self) -> Option<Vec<MidiNoteEvent>> {
        if !self.pitch_source.enabled {
            return None;
        }
        Some(self.flatten_with(self.pitch_source.options))
    }

    /// 按给定规则压平。**唯一的 flatten 实现**（I20）。
    ///
    /// 三处与旧实现的差别，都是等价化简：
    /// 1. 静音过滤提到扫描**之前**（旧实现每个区间都 `filter` 一次）；
    /// 2. 通道过滤也提到扫描之前（旧实现每个区间都 `retain` 一次）；
    /// 3. `Channel(n)` 的语义变成“掩码里只有第 n 位”，由迁移保证旧数据等价。
    pub fn flatten_with(&self, options: PitchSourceOptions) -> Vec<MidiNoteEvent> {
        let source: Vec<MidiNoteEvent> = self
            .baked_notes()
            .into_iter()
            .filter(|note| !note.muted)
            .filter(|note| options.channel_enabled(note.channel))
            .collect();
        if source.is_empty() {
            return Vec::new();
        }
        /*
         * 【为什么是扫描线】旧实现对每个边界区间重新扫一遍全部音符：n 枚音符约
         * 2n 个区间 × n 次比较 = O(n²)。1000 枚约 200 万次，20000 枚约 8 亿次 ——
         * 而本函数在**每次读快照**、**每次参数块布局键**、**每次分析缓存键**、
         * **每次装配**里都会被调用，且不缓存。扫描线把"当前在响的音符"做成一个
         * 按 (音高, 序号) 排序的有序集合，每个边界只做 O(log n) 次增删。
         *
         * 【等价性为什么成立】边界是去重后的 b[0] < … < b[m-1]。旧实现里区间
         * (b[i], b[i+1]) 的活动集合是 `start < b[i+1] - 1e-9 && end > b[i] + 1e-9`；
         * 由于每个 start / end 本身就是某个边界、而相邻边界相距 > 1e-9，这两条
         * 等价于 `start <= b[i]` 与 `end >= b[i+1]`。于是"走过边界 b[i] 时先移除
         * end == b[i] 的、再加入 start == b[i] 的"恰好给出该区间的活动集合。
         *
         * 【并列取值为什么照旧】`max_by` 在并列时返回**最后**一个、`min_by` 返回
         * **第一个**（std 的承诺）。有序集合的键是 (音高, 源序号)，于是
         * `next_back()` / `next()` 分别给出"最大音高里序号最大"与"最小音高里
         * 序号最小"——与旧实现逐位相同。
         */
        let mut times: Vec<f64> = Vec::with_capacity(source.len() * 2);
        for note in &source {
            times.push(note.start_sec);
            times.push(note.end_sec);
        }
        times.sort_by(f64::total_cmp);
        /*
         * 去重规则必须与 `Vec::dedup_by` 逐位相同：拿**当前元素与最后一个保留
         * 元素**比较（而不是与前一个元素），容差 1e-9。写成"相邻比较"会在
         * 1.0 / 1.0+0.6e-9 / 1.0+1.2e-9 这种链上给出不同的边界集合。
         */
        let mut bounds: Vec<f64> = Vec::with_capacity(times.len());
        for time in times {
            let same_as_last = bounds
                .last()
                .is_some_and(|last| (time - *last).abs() <= 1e-9);
            if !same_as_last {
                bounds.push(time);
            }
        }
        // 每个音符的起止落在哪个边界上（边界是所在等值段的**首个**时间，恒 <= 该时间）。
        let bound_index = |time: f64| -> usize {
            bounds
                .partition_point(|bound| *bound <= time)
                .saturating_sub(1)
        };
        let mut starts_at: Vec<Vec<usize>> = vec![Vec::new(); bounds.len()];
        let mut stops_at: Vec<Vec<usize>> = vec![Vec::new(); bounds.len()];
        for (index, note) in source.iter().enumerate() {
            starts_at[bound_index(note.start_sec)].push(index);
            stops_at[bound_index(note.end_sec)].push(index);
        }
        let mut active: std::collections::BTreeSet<(u32, usize)> =
            std::collections::BTreeSet::new();
        let mut out: Vec<MidiNoteEvent> = Vec::new();
        for index in 0..bounds.len() {
            for note_index in &stops_at[index] {
                active.remove(&(pitch_order_key(source[*note_index].note), *note_index));
            }
            for note_index in &starts_at[index] {
                active.insert((pitch_order_key(source[*note_index].note), *note_index));
            }
            let Some(end) = bounds.get(index + 1).copied() else {
                break;
            };
            let start = bounds[index];
            if end <= start + 1e-9 {
                continue;
            }
            let selected = match options.flatten {
                MidiFlattenMode::Lowest => active.iter().next().copied(),
                MidiFlattenMode::Highest => active.iter().next_back().copied(),
            };
            let Some((_, selected_index)) = selected else {
                continue;
            };
            let selected = &source[selected_index];
            if let Some(last) = out.last_mut() {
                if last.channel == selected.channel
                    && (last.end_sec - start).abs() <= 1e-6
                    && (last.note - selected.note).abs() <= 1e-6
                {
                    last.end_sec = end;
                    continue;
                }
            }
            out.push(MidiNoteEvent {
                start_sec: start,
                end_sec: end,
                note: selected.note,
                velocity: selected.velocity,
                channel: selected.channel,
                muted: false,
                release_velocity: selected.release_velocity,
            });
        }
        out
    }
}

impl Default for MidiTakeData {
    fn default() -> Self {
        Self {
            pitch_source: PitchSourceState::default(),
            pitch_target: PitchSourceTarget::default(),
            legacy_role: None,
            legacy_pitch_reference: None,
            notes: Vec::new(),
            expression: Vec::new(),
            length_sec: 0.0,
            source_bpm: 0.0,
            ticks_per_beat: 0,
            pitch_bend_ranges: default_pitch_bend_ranges(),
            tempo_map: Vec::new(),
            time_signatures: Vec::new(),
            key_signatures: Vec::new(),
            name: "MIDI".to_string(),
            source_path: String::new(),
            content_hash: String::new(),
            preview: MidiPreviewSettings::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(start: f64, end: f64, pitch: f32, channel: u8) -> MidiNoteEvent {
        MidiNoteEvent {
            start_sec: start,
            end_sec: end,
            note: pitch,
            velocity: 100,
            channel,
            muted: false,
            release_velocity: 0,
        }
    }

    fn masked(channels: u16) -> PitchSourceOptions {
        PitchSourceOptions {
            channels,
            ..PitchSourceOptions::default()
        }
    }

    /// I20：新建 take 默认**不是**音高来源。
    #[test]
    fn pitch_source_defaults_to_none() {
        let data = MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0, 0)], 1.0, "x".into());
        assert!(!data.pitch_source.enabled);
        assert!(data.is_pure_midi_take());
        assert!(data.pitch_source_notes().is_none());
        assert!(data.legacy_mirror_notes().is_none());
    }

    /// 通道掩码是“只要哪几路”的唯一表达方式。
    #[test]
    fn pitch_source_filters_channels() {
        let mut data = MidiTakeData::new_midi_take(
            vec![
                note(0.0, 1.0, 60.0, 0),
                note(0.0, 1.0, 64.0, 1),
                note(0.0, 1.0, 72.0, 2),
            ],
            1.0,
            "x".into(),
        );
        data.pitch_source = PitchSourceState::enabled_with(masked(1 << 2));
        let derived = data.pitch_source_notes().unwrap();
        assert!(!derived.is_empty());
        assert!(derived.iter().all(|event| event.channel == 2));
        assert!(derived.iter().all(|event| (event.note - 72.0).abs() < 1e-6));
    }

    /// 静音的音符不参与派生（“仅以选中音符为来源”用静音表达）。
    #[test]
    fn pitch_source_skips_muted() {
        let mut data = MidiTakeData::new_midi_take(
            vec![note(0.0, 1.0, 60.0, 0), note(0.0, 1.0, 72.0, 0)],
            1.0,
            "x".into(),
        );
        data.pitch_source = PitchSourceState::enabled_with(PitchSourceOptions::default());
        assert!(data
            .pitch_source_notes()
            .unwrap()
            .iter()
            .all(|event| (event.note - 72.0).abs() < 1e-6));
        data.notes[1].muted = true;
        assert!(data
            .pitch_source_notes()
            .unwrap()
            .iter()
            .all(|event| (event.note - 60.0).abs() < 1e-6));
    }

    /// I20：派生规则不是内容 —— 开关来源前后 content_hash 相等。
    #[test]
    fn pitch_source_is_not_content() {
        let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0, 0)], 1.0, "x".into());
        data.refresh_hash();
        let before = data.content_hash.clone();
        data.pitch_source = PitchSourceState::enabled_with(masked(1 << 3));
        data.refresh_hash();
        assert_eq!(data.content_hash, before);
        data.pitch_source = PitchSourceState::default();
        data.refresh_hash();
        assert_eq!(data.content_hash, before);
    }

    /// 旧工程：`role: pitch_reference` + `flatten: Channel(2)` ⇒ 掩码 = 1 << 2。
    #[test]
    fn legacy_role_migrates_to_pitch_source() {
        let json = serde_json::json!({
            "role": "pitch_reference",
            "pitch_reference": { "fill_gaps": true, "flatten": { "channel": 2 } },
            "notes": [{ "start_sec": 0.0, "end_sec": 1.0, "note": 60.0, "velocity": 100,
                        "channel": 0, "muted": false, "release_velocity": 0 }],
            "length_sec": 1.0,
        });
        let mut data: MidiTakeData = serde_json::from_value(json).unwrap();
        data.normalize();
        assert!(data.pitch_source.enabled, "旧角色必须迁移成来源");
        let source = data.pitch_source.options;
        assert_eq!(source.channels, 1 << 2);
        assert_eq!(source.flatten, MidiFlattenMode::Highest);
        assert!(source.fill_gaps);
        assert!(data.legacy_role.is_none());
        assert!(data.legacy_pitch_reference.is_none());
    }

    /// 旧工程：`role: midi_take` 或缺省 ⇒ 不是来源。
    #[test]
    fn legacy_midi_take_migrates_to_none() {
        for json in [
            serde_json::json!({ "role": "midi_take", "length_sec": 1.0 }),
            serde_json::json!({ "length_sec": 1.0 }),
        ] {
            let mut data: MidiTakeData = serde_json::from_value(json).unwrap();
            data.normalize();
            assert!(!data.pitch_source.enabled);
        }
    }

    /// 迁移是单向的：落盘时旧字段消失、新字段出现。
    #[test]
    fn migration_never_writes_the_legacy_fields_back() {
        let json = serde_json::json!({
            "role": "pitch_reference",
            "pitch_reference": { "fill_gaps": false, "flatten": "lowest" },
            "length_sec": 1.0,
        });
        let mut data: MidiTakeData = serde_json::from_value(json).unwrap();
        data.normalize();
        let written = serde_json::to_value(&data).unwrap();
        assert!(written.get("role").is_none(), "旧 role 不得回写");
        assert!(written.get("pitch_reference").is_none(), "旧选项不得回写");
        // 落盘形状是 { enabled, options }：开关与规则分开存，关掉也不会丢规则。
        assert_eq!(written["pitch_source"]["enabled"], true);
        assert_eq!(written["pitch_source"]["options"]["flatten"], "lowest");
    }

    /// 关掉来源之后音符一枚都不少（旧实现的真实用户期待）。
    #[test]
    fn disabling_the_source_keeps_every_note() {
        let notes = vec![note(0.0, 1.0, 60.0, 0), note(0.5, 1.5, 64.0, 1)];
        let mut data = MidiTakeData::new_midi_take(notes.clone(), 2.0, "x".into());
        data.pitch_source = PitchSourceState::enabled_with(PitchSourceOptions::default());
        let before = data.notes.clone();
        data.pitch_source = PitchSourceState::default();
        assert_eq!(data.notes, before);
        assert_eq!(data.notes, notes);
    }

    #[test]
    fn flatten_highest_and_lowest_are_the_two_ways_to_pick() {
        let mut data = MidiTakeData::new_midi_take(
            vec![note(0.0, 1.0, 60.0, 0), note(0.25, 0.75, 72.0, 1)],
            1.0,
            "x".into(),
        );
        data.pitch_source = PitchSourceState::enabled_with(PitchSourceOptions::default());
        assert_eq!(data.pitch_source_notes().unwrap()[1].note, 72.0);
        data.pitch_source = PitchSourceState::enabled_with(PitchSourceOptions {
            flatten: MidiFlattenMode::Lowest,
            ..PitchSourceOptions::default()
        });
        assert!(data
            .pitch_source_notes()
            .unwrap()
            .iter()
            .all(|event| event.note <= 60.0));
    }

    /// 空的通道掩码与空内容同义（不是“覆盖成 0”）。
    #[test]
    fn an_empty_mask_yields_an_empty_derivation() {
        let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0, 0)], 1.0, "x".into());
        data.pitch_source = PitchSourceState::enabled_with(masked(0));
        assert!(data.pitch_source_notes().unwrap().is_empty());
    }

    #[test]
    fn pitch_bend_is_baked_without_mutating_the_source_notes() {
        let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0, 0)], 1.0, "x".into());
        data.expression.push(MidiExpressionEvent {
            time_sec: 0.5,
            kind: MidiExpressionKind::PitchBend {
                channel: 0,
                value: 4096,
            },
        });
        let baked = data.baked_notes();
        assert_eq!(baked.len(), 2);
        assert_eq!(data.notes[0].note, 60.0);
        assert!(baked[1].note > 60.0);
    }

    #[test]
    fn normalize_drops_non_finite_and_out_of_range_events() {
        let mut data = MidiTakeData::default();
        data.notes.push(note(f64::NAN, 1.0, 60.0, 0));
        data.notes.push(note(0.0, 1.0, 200.0, 0));
        data.notes.push(note(0.0, 1.0, 60.0, 0));
        data.length_sec = 0.0;
        data.normalize();
        assert_eq!(data.notes.len(), 1);
        assert_eq!(data.length_sec, 1.0);
    }

    #[test]
    fn legacy_notes_become_a_pitch_source_even_when_empty() {
        let data = MidiTakeData::from_legacy_notes(vec![note(0.0, 1.0, 60.0, 0)], true, "x".into());
        assert!(data.pitch_source.enabled, "旧镜像按历史语义就是音高来源");
        let source = data.pitch_source.options;
        assert!(source.fill_gaps);
        assert_eq!(data.legacy_mirror_notes().unwrap().len(), 1);
    }

    #[test]
    fn single_channel_reports_only_a_lone_bit() {
        assert_eq!(masked(1 << 3).single_channel(), Some(3));
        assert_eq!(masked(0b101).single_channel(), None);
        assert_eq!(masked(0).single_channel(), None);
    }

    /// 旧实现的**逐字复制**（对每个边界区间全扫一遍）。
    ///
    /// 【为什么留在测试里】扫描线必须与它逐位相同：并列取值（`max_by` 取最后、
    /// `min_by` 取第一）、边界去重（与最后一个保留值比较，容差 1e-9）、相邻段
    /// 合并（1e-6）三件事只要有一处不同，用户就会看到"升级之后派生线变了"。
    /// 参考实现 + 伪随机输入比手写夹具更能钉住这三件事。
    fn flatten_reference(data: &MidiTakeData, options: PitchSourceOptions) -> Vec<MidiNoteEvent> {
        let source: Vec<MidiNoteEvent> = data
            .baked_notes()
            .into_iter()
            .filter(|note| !note.muted)
            .filter(|note| options.channel_enabled(note.channel))
            .collect();
        if source.is_empty() {
            return Vec::new();
        }
        let mut bounds: Vec<f64> = Vec::with_capacity(source.len() * 2);
        for note in &source {
            bounds.push(note.start_sec);
            bounds.push(note.end_sec);
        }
        bounds.sort_by(f64::total_cmp);
        bounds.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
        let mut out: Vec<MidiNoteEvent> = Vec::new();
        for pair in bounds.windows(2) {
            let start = pair[0];
            let end = pair[1];
            if end <= start + 1e-9 {
                continue;
            }
            let active: Vec<&MidiNoteEvent> = source
                .iter()
                .filter(|note| note.start_sec < end - 1e-9 && note.end_sec > start + 1e-9)
                .collect();
            if active.is_empty() {
                continue;
            }
            let selected = match options.flatten {
                MidiFlattenMode::Lowest => active
                    .iter()
                    .min_by(|a, b| a.note.total_cmp(&b.note))
                    .copied(),
                MidiFlattenMode::Highest => active
                    .iter()
                    .max_by(|a, b| a.note.total_cmp(&b.note))
                    .copied(),
            };
            let Some(selected) = selected else {
                continue;
            };
            if let Some(last) = out.last_mut() {
                if last.channel == selected.channel
                    && (last.end_sec - start).abs() <= 1e-6
                    && (last.note - selected.note).abs() <= 1e-6
                {
                    last.end_sec = end;
                    continue;
                }
            }
            out.push(MidiNoteEvent {
                start_sec: start,
                end_sec: end,
                note: selected.note,
                velocity: selected.velocity,
                channel: selected.channel,
                muted: false,
                release_velocity: selected.release_velocity,
            });
        }
        out
    }

    /// 确定性伪随机（测试不用 rand：同一条种子必须给出同一组音符）。
    struct Lcg(u64);

    impl Lcg {
        fn next_u32(&mut self, bound: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) % u64::from(bound.max(1))) as u32
        }

        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
    }

    /// 扫描线压平与参考实现**逐位相同**（含并列取值 / 边界去重 / 合并）。
    #[test]
    fn flatten_matches_the_brute_force_reference() {
        const PITCHES: [f32; 5] = [60.0, 64.0, 67.0, 67.0, 72.0];
        for seed in 0..40u64 {
            let mut rng = Lcg(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xDEAD_BEEF);
            let count = 4 + rng.next_u32(14) as usize;
            let mut notes = Vec::with_capacity(count);
            for index in 0..count {
                // 起点 / 长度量化到 1/8 秒：同一时刻、同一长度的碰撞因此经常发生。
                let start = f64::from(rng.next_u32(24)) * 0.125;
                let length = f64::from(1 + rng.next_u32(8)) * 0.125;
                // 每 7 枚里有 1 枚故意偏 5e-10：钉住"与最后一个保留值比较"的去重。
                let jitter = if index % 7 == 0 { 5e-10 } else { 0.0 };
                notes.push(MidiNoteEvent {
                    start_sec: start + jitter,
                    end_sec: start + length + jitter,
                    note: PITCHES[rng.next_u32(5) as usize],
                    velocity: 20 + rng.next_u32(100) as u8,
                    channel: rng.next_u32(3) as u8,
                    muted: rng.next_u32(11) == 0,
                    release_velocity: rng.next_u32(64) as u8,
                });
            }
            let data = MidiTakeData::new_midi_take(notes, 8.0, "parity".into());
            for flatten in [MidiFlattenMode::Highest, MidiFlattenMode::Lowest] {
                for channels in [0xFFFFu16, 0b001, 0b011, 0b100, 0] {
                    let options = PitchSourceOptions {
                        channels,
                        flatten,
                        fill_gaps: false,
                    };
                    assert_eq!(
                        data.flatten_with(options),
                        flatten_reference(&data, options),
                        "seed={seed} flatten={flatten:?} channels={channels:#06b}"
                    );
                }
            }
        }
    }

    /// 扫描线的成本必须随音符数**近似线性**增长（旧实现是 O(n²)）。
    ///
    /// 预算按构建类型分开：release 下 50ms（计划里的门禁），debug 下 2s ——
    /// 旧实现在 20000 枚音符上要跑 8 亿次比较，debug 下是分钟级，因此 2s 已经
    /// 足以证明"不再是平方级"，而不会把门禁变成对机器速度的赌注。
    #[test]
    fn flatten_perf() {
        let mut rng = Lcg(0x5EED);
        let mut notes = Vec::with_capacity(20_000);
        for _ in 0..20_000 {
            let start = rng.next_f64() * 900.0;
            notes.push(MidiNoteEvent {
                start_sec: start,
                end_sec: start + 0.05 + rng.next_f64() * 1.5,
                note: 36.0 + (rng.next_u32(60) as f32),
                velocity: 100,
                channel: rng.next_u32(16) as u8,
                muted: false,
                release_velocity: 0,
            });
        }
        let data = MidiTakeData::new_midi_take(notes, 900.0, "perf".into());
        let options = PitchSourceOptions::default();
        let started = std::time::Instant::now();
        let derived = data.flatten_with(options);
        let elapsed = started.elapsed();
        assert!(!derived.is_empty());
        let budget_ms = if cfg!(debug_assertions) {
            2_000.0
        } else {
            50.0
        };
        assert!(
            elapsed.as_secs_f64() * 1000.0 < budget_ms,
            "20000 枚音符压平用了 {elapsed:?}，超出 {budget_ms}ms 预算"
        );
    }

    /// 音高 0（C-1）是**一个音高**，不是"无音高"。
    #[test]
    fn pitch_zero_is_a_real_pitch() {
        let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 0.0, 0)], 1.0, "x".into());
        data.pitch_source = PitchSourceState::enabled_with(PitchSourceOptions::default());
        let derived = data.pitch_source_notes().unwrap();
        assert_eq!(derived.len(), 1);
        assert_eq!(derived[0].note, 0.0);
    }

    /// 空 take 的内容长度是 0（不是 1，也不是 NaN）。
    #[test]
    fn an_empty_take_has_a_zero_length() {
        let data = MidiTakeData::default();
        assert_eq!(data.effective_length_sec(), 0.0);
    }

    /// 内容长度永远 >= 内容末端：这是"内容长度"这个词的唯一算术表达。
    #[test]
    fn the_length_never_falls_below_the_last_note_end() {
        let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 2.0, 60.0, 0)], 2.0, "x".into());
        data.length_sec = 0.5;
        data.normalize();
        assert_eq!(data.length_sec, 2.0);

        // 更长的显式内容长度被保留：尾部静音 / 循环留白是合法内容。
        data.length_sec = 8.0;
        data.normalize();
        assert_eq!(data.length_sec, 8.0);
    }

    /// 追加一个更远的音符之后，内容长度在同一次 normalize 里被抬到它。
    #[test]
    fn a_far_note_raises_the_length_on_normalize() {
        let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0, 0)], 1.0, "x".into());
        data.notes.push(note(12.0, 13.5, 64.0, 0));
        data.normalize();
        assert_eq!(data.length_sec, 13.5);
    }

    /// ★ 控制器事件也是内容：一条远处的 CC 把内容长度抬到它。
    ///
    /// 【为什么这条必须与音符那条并列】旧实现只看 `last_note_end`：在 8 秒处画
    /// 一个 CC，而 take 长度停在 4 秒 —— Loop 周期就是 4 秒，那个 CC **永远不会播**，
    /// 而它明明画在画布上。
    #[test]
    fn a_far_expression_raises_the_length_on_normalize() {
        let mut data = MidiTakeData::new_midi_take(vec![], 4.0, "x".into());
        data.expression.push(MidiExpressionEvent {
            time_sec: 8.0,
            kind: MidiExpressionKind::ControlChange {
                channel: 0,
                controller: 11,
                value: 64,
            },
        });
        data.normalize();
        assert_eq!(data.length_sec, 8.0);
        // 音符更远时仍然取音符（取最大，不是相加）。
        data.notes.push(note(0.0, 12.0, 60.0, 0));
        data.normalize();
        assert_eq!(data.length_sec, 12.0);
    }

    /// 弯音同样算内容（它不是"音符的附属品"，是一条独立的事件表）。
    #[test]
    fn a_far_pitch_bend_raises_the_length_on_normalize() {
        let mut data = MidiTakeData::new_midi_take(vec![], 2.0, "x".into());
        data.expression.push(MidiExpressionEvent {
            time_sec: 6.0,
            kind: MidiExpressionKind::PitchBend {
                channel: 0,
                value: 100,
            },
        });
        data.normalize();
        assert_eq!(data.length_sec, 6.0);
    }

    /// ★ 物理上界：24 小时之外的事件是坏数据，normalize 直接丢弃。
    ///
    /// 【为什么必须丢】前端把编辑时间夹在同一个数上（`MIDI_TIME_MAX_SEC`）。
    /// 两个数一旦分家，就会出现一段"画得出来、存不下"的区间。
    #[test]
    fn expression_time_is_clamped_to_physical_max() {
        let mut data = MidiTakeData::new_midi_take(vec![], 1.0, "x".into());
        data.expression.push(MidiExpressionEvent {
            time_sec: MIDI_TAKE_MAX_SEC + 1.0,
            kind: MidiExpressionKind::ControlChange {
                channel: 0,
                controller: 7,
                value: 100,
            },
        });
        data.expression.push(MidiExpressionEvent {
            time_sec: 2.0,
            kind: MidiExpressionKind::ControlChange {
                channel: 0,
                controller: 7,
                value: 50,
            },
        });
        data.normalize();
        assert_eq!(data.expression.len(), 1);
        assert_eq!(data.expression[0].time_sec, 2.0);
        assert_eq!(data.length_sec, 2.0);
    }

    /// 非有限的内容长度被当成 0，不会把整个时间轴污染成 NaN。
    #[test]
    fn a_non_finite_length_is_ignored() {
        let mut data = MidiTakeData::new_midi_take(vec![note(0.0, 3.0, 60.0, 0)], 3.0, "x".into());
        data.length_sec = f64::NAN;
        data.normalize();
        assert_eq!(data.length_sec, 3.0);
        data.length_sec = f64::INFINITY;
        data.normalize();
        assert_eq!(data.length_sec, 3.0);
    }
    /// Multi-track merge keeps the file-global tempo metadata of the first track.
    #[test]
    fn merging_midi_tracks_keeps_file_global_tempo_metadata() {
        let mut first =
            MidiTakeData::new_midi_take(vec![note(0.0, 1.0, 60.0, 0)], 1.0, "first".into());
        first.source_bpm = 132.0;
        first.ticks_per_beat = 960;
        first.tempo_map = vec![MidiTempoEvent {
            time_sec: 0.0,
            bpm: 132.0,
        }];
        first.time_signatures = vec![MidiTimeSignatureEvent {
            time_sec: 0.0,
            numerator: 3,
            denominator: 4,
        }];
        first.key_signatures = vec![MidiKeySignatureEvent {
            time_sec: 0.0,
            sharps_flats: -2,
            minor: true,
        }];
        first.pitch_bend_ranges = [3.0; 16];
        let mut second =
            MidiTakeData::new_midi_take(vec![note(0.0, 0.5, 64.0, 1)], 0.5, "second".into());
        second.source_bpm = 99.0;
        second.ticks_per_beat = 480;
        second.tempo_map = vec![MidiTempoEvent {
            time_sec: 0.0,
            bpm: 99.0,
        }];

        let mut merged = MidiTakeData::default();
        merged.merge_from(&first, 0.0);
        merged.merge_from(&second, 0.0);
        assert_eq!(merged.notes.len(), 2);
        assert_eq!(merged.source_bpm, 132.0);
        assert_eq!(merged.ticks_per_beat, 960);
        assert_eq!(merged.tempo_map.len(), 1);
        assert_eq!(merged.tempo_map[0].bpm, 132.0);
        assert_eq!(merged.time_signatures[0].numerator, 3);
        assert_eq!(merged.key_signatures[0].sharps_flats, -2);
        assert!(merged.key_signatures[0].minor);
        assert_eq!(merged.pitch_bend_ranges, [3.0; 16]);
    }
}

/// **跨语言一致性**：显示侧的派生行（`features/midiEditor/pitchRow.ts`）必须与
/// 音频侧的 `flatten_with` 逐段相同。
///
/// 【为什么夹具在前端目录】它同时被 TS（`pitchRow.parity.test.ts`）与这里读。
/// 放在任何一侧都会让另一侧跨仓库引用；放在 `frontend/tests/fixtures` 是因为
/// 那个目录已经存在，且 `frontend/` 是 vitest 的工作目录，TS 侧读它更自然。
/// 这里用 `CARGO_MANIFEST_DIR` 反向定位，路径不对时测试会直接报"目录不可读"，
/// 不会静默跳过。
#[cfg(test)]
mod parity {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Fixture {
        name: String,
        notes: Vec<MidiNoteEvent>,
        #[serde(default)]
        expression: Vec<MidiExpressionEvent>,
        #[serde(default = "default_pitch_bend_ranges")]
        pitch_bend_ranges: [f32; 16],
        cases: Vec<Case>,
    }

    #[derive(Deserialize)]
    struct Case {
        options: PitchSourceOptions,
        expected: Vec<ExpectedSegment>,
    }

    #[derive(Deserialize)]
    struct ExpectedSegment {
        start_sec: f64,
        end_sec: f64,
        note: f32,
        velocity: u8,
        channel: u8,
    }

    fn fixture_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("frontend")
            .join("tests")
            .join("fixtures")
            .join("pitch-row")
    }

    /// 夹具逐段比对（容差 1e-6，与 TS 侧同值）。
    #[test]
    fn the_display_projection_matches_the_audio_projection() {
        let dir = fixture_dir();
        let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
            .unwrap_or_else(|error| panic!("夹具目录不可读 {}: {error}", dir.display()))
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        paths.sort();
        assert!(paths.len() >= 10, "夹具太少：{}", paths.len());
        let mut checked = 0usize;
        for path in paths {
            let text = std::fs::read_to_string(&path).unwrap();
            let fixture: Fixture = serde_json::from_str(&text)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            let length = fixture
                .notes
                .iter()
                .map(|note| note.end_sec)
                .fold(0.0f64, f64::max);
            let mut data =
                MidiTakeData::new_midi_take(fixture.notes, length.max(1.0), fixture.name.clone());
            data.expression = fixture.expression;
            data.pitch_bend_ranges = fixture.pitch_bend_ranges;
            for (index, case) in fixture.cases.iter().enumerate() {
                let actual = data.flatten_with(case.options);
                assert_eq!(
                    actual.len(),
                    case.expected.len(),
                    "{} 用例 {}：段数不同",
                    fixture.name,
                    index + 1
                );
                for (at, expected) in case.expected.iter().enumerate() {
                    let got = &actual[at];
                    let label = format!("{} 用例 {} 段 {}", fixture.name, index + 1, at);
                    assert!(
                        (got.start_sec - expected.start_sec).abs() <= 1e-6,
                        "{label}：起点 {} != {}",
                        got.start_sec,
                        expected.start_sec
                    );
                    assert!(
                        (got.end_sec - expected.end_sec).abs() <= 1e-6,
                        "{label}：终点 {} != {}",
                        got.end_sec,
                        expected.end_sec
                    );
                    assert!(
                        (got.note - expected.note).abs() <= 1e-6,
                        "{label}：音高 {} != {}",
                        got.note,
                        expected.note
                    );
                    assert_eq!(got.velocity, expected.velocity, "{label}：力度");
                    assert_eq!(got.channel, expected.channel, "{label}：通道");
                }
                checked += 1;
            }
        }
        assert!(checked >= 10, "用例太少：{checked}");
    }

    /// 关闭音高来源只翻 `enabled`：options 与出处都要原样保留，重开能恢复「取自」。
    #[test]
    fn disabling_a_pitch_source_keeps_its_options_and_provenance() {
        let mut data = MidiTakeData::new_midi_take(
            vec![MidiNoteEvent {
                start_sec: 0.0,
                end_sec: 1.0,
                note: 60.0,
                velocity: 100,
                channel: 0,
                muted: false,
                release_velocity: 0,
            }],
            1.0,
            "x".into(),
        );
        data.pitch_source = PitchSourceState::enabled_with(PitchSourceOptions {
            channels: 1 << 2,
            flatten: MidiFlattenMode::Lowest,
            fill_gaps: true,
        });
        data.pitch_target = PitchSourceTarget::Clip {
            clip_id: "source-clip".into(),
            take_id: Some("source-take".into()),
        };
        let options = data.pitch_source.options;

        data.pitch_source.enabled = false;
        data.normalize();
        assert!(!data.pitch_source.enabled);
        assert_eq!(data.pitch_source.options, options, "关闭不得丢掉规则");
        assert_eq!(
            data.pitch_target,
            PitchSourceTarget::Clip {
                clip_id: "source-clip".into(),
                take_id: Some("source-take".into()),
            },
            "关闭不得丢掉出处"
        );
        assert!(data.pitch_reference().is_none(), "关闭时界面不显示取自");

        data.pitch_source.enabled = true;
        data.normalize();
        assert_eq!(
            data.pitch_reference().and_then(|target| target.clip_id()),
            Some("source-clip"),
            "重开之后「取自」必须回来"
        );
    }
}
