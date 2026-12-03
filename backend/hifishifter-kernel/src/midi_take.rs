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

/// 全部 16 个通道都参与派生。
pub fn default_pitch_source_channels() -> u16 {
    0xFFFF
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
        self.channels & 0xFFFF == 0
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
    /// 音高来源（None = 只是音符内容）。派生规则，**不是**内容。
    ///
    /// 【为什么不进 content_hash】改了来源通道，音符一个都没变，撤销栈里不该
    /// 出现一次“内容变更”。派生规则与内容正交，见 [`Self::refresh_hash`]。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_source: Option<PitchSourceOptions>,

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
            pitch_source: Some(PitchSourceOptions {
                fill_gaps,
                ..PitchSourceOptions::default()
            }),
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
            pitch_source: None,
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
    pub fn has_pitch_source(&self) -> bool {
        self.pitch_source.is_some()
    }

    /// 只是音符内容、不是来源（旧二态入口读它）。
    pub fn is_pure_midi_take(&self) -> bool {
        self.pitch_source.is_none()
    }

    pub fn effective_length_sec(&self) -> f64 {
        if self.length_sec.is_finite() && self.length_sec > 1e-9 {
            return self.length_sec;
        }
        self.notes
            .iter()
            .map(|n| n.end_sec)
            .fold(0.0f64, f64::max)
            .max(0.0)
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
                    MidiExpressionKind::SysEx { .. } | MidiExpressionKind::Meta { .. } => true,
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
        if self.pitch_source.is_some() {
            return;
        }
        if !matches!(legacy_role, Some(MidiTakeRole::PitchReference)) {
            return;
        }
        self.pitch_source = Some(PitchSourceOptions {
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
                .last()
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
        let options = self.pitch_source?;
        Some(self.flatten_with(options))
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
}

impl Default for MidiTakeData {
    fn default() -> Self {
        Self {
            pitch_source: None,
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
        assert!(data.pitch_source.is_none());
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
        data.pitch_source = Some(masked(1 << 2));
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
        data.pitch_source = Some(PitchSourceOptions::default());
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
        data.pitch_source = Some(masked(1 << 3));
        data.refresh_hash();
        assert_eq!(data.content_hash, before);
        data.pitch_source = None;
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
        let source = data.pitch_source.expect("旧角色必须迁移成来源");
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
            assert!(data.pitch_source.is_none());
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
        assert_eq!(written["pitch_source"]["flatten"], "lowest");
    }

    /// 关掉来源之后音符一枚都不少（旧实现的真实用户期待）。
    #[test]
    fn disabling_the_source_keeps_every_note() {
        let notes = vec![note(0.0, 1.0, 60.0, 0), note(0.5, 1.5, 64.0, 1)];
        let mut data = MidiTakeData::new_midi_take(notes.clone(), 2.0, "x".into());
        data.pitch_source = Some(PitchSourceOptions::default());
        let before = data.notes.clone();
        data.pitch_source = None;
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
        data.pitch_source = Some(PitchSourceOptions::default());
        assert_eq!(data.pitch_source_notes().unwrap()[1].note, 72.0);
        data.pitch_source = Some(PitchSourceOptions {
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
        data.pitch_source = Some(masked(0));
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
        let source = data.pitch_source.expect("旧镜像按历史语义就是音高来源");
        assert!(source.fill_gaps);
        assert_eq!(data.legacy_mirror_notes().unwrap().len(), 1);
    }

    #[test]
    fn single_channel_reports_only_a_lone_bit() {
        assert_eq!(masked(1 << 3).single_channel(), Some(3));
        assert_eq!(masked(0b101).single_channel(), None);
        assert_eq!(masked(0).single_channel(), None);
    }
}
