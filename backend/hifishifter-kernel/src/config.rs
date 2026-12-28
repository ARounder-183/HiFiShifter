use crate::project::CustomScale;
use crate::time_stretch::UserStretchAlgorithm;
use crate::vibrato::VibratoPreset;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

/// 时间轴吸附/网格设置（对标 REAPER Snap/Grid Settings）。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct TimelineSnapSettings {
    #[serde(default = "default_true")]
    pub grid_visible: bool,
    #[serde(default = "default_grid_min_spacing_px")]
    pub grid_min_spacing_px: u32,
    #[serde(default)]
    pub swing_enabled: bool,
    #[serde(default)]
    pub swing_percent: u32,
    #[serde(default = "default_true")]
    pub adjust_clips_on_swing_change: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_snap_distance_px")]
    pub snap_distance_px: u32,
    #[serde(default)]
    pub snap_relative_to_grid: bool,
    /// 拖拽时显示吸附竖线高亮（纯视觉开关，不影响吸附行为）。
    #[serde(default = "default_true")]
    pub snap_highlight_enabled: bool,
    #[serde(default = "default_true")]
    pub snap_clips_to_selection_markers_cursor: bool,
    #[serde(default = "default_true")]
    pub snap_clips_to_grid: bool,
    #[serde(default = "default_true")]
    pub snap_selection_to_selection_markers_cursor: bool,
    #[serde(default = "default_true")]
    pub snap_selection_to_grid: bool,
    #[serde(default = "default_true")]
    pub snap_cursor_to_selection_markers_cursor: bool,
    #[serde(default = "default_true")]
    pub snap_cursor_to_grid: bool,
    #[serde(
        default = "default_true",
        alias = "gridSnapFollowsGridVisibility",
        alias = "grid_snap_follows_grid_visibility"
    )]
    pub snap_follows_grid_visibility: bool,
    #[serde(default)]
    pub snap_to_grid_any_distance: bool,
    #[serde(default)]
    pub use_independent_snap_spacing: bool,
    #[serde(default = "default_grid_size")]
    pub snap_spacing: String,
    #[serde(default = "default_grid_min_spacing_px")]
    pub snap_spacing_min_px: u32,
    #[serde(default = "default_true")]
    pub snap_clip_edges: bool,
    #[serde(default = "default_true")]
    pub snap_clip_snap_offset: bool,
    #[serde(default = "default_true")]
    pub snap_across_tracks: bool,
    #[serde(default)]
    pub snap_track_distance: u32,
    #[serde(default = "default_true")]
    pub snap_razor_edits: bool,
    #[serde(default)]
    pub snap_to_project_sample_rate: bool,
    #[serde(default = "default_true")]
    pub snap_clips_to_source_media: bool,
    #[serde(default)]
    pub force_selections_to_multiples: bool,
    #[serde(default = "default_grid_size")]
    pub selection_multiple: String,
    /// 双击 MIDI Clip 主体是否打开 MIDI 编辑器（默认开）。
    #[serde(default = "default_true")]
    pub double_click_midi_clip_opens_editor: bool,
    /// 参数编辑器是否绘制只读 MIDI 音符层（默认开）。
    #[serde(default = "default_true")]
    pub show_midi_notes_in_param_editor: bool,
    /// MIDI 音高吸附范围：clip / root / reference。
    #[serde(default = "default_midi_pitch_snap_scope")]
    pub midi_pitch_snap_scope: String,
    /// REAPER 工程 / REAPER 剪贴板导入的 MIDI item 是否**作为音高来源**。
    ///
    /// 【为什么默认是 true】REAPER 里 MIDI item 最常见的用途是给人声当参考线
    /// （覆盖 pitch 曲线）；改成 false 会静默改变既有工程的打开效果。想要"只是
    /// 一段 MIDI 内容"，用户在片段右键里取消来源即可 —— 而且**不必**再选一次，
    /// 因为来源与内容现在可以同时成立。
    #[serde(default = "default_reaper_midi_import_pitch_source")]
    pub reaper_midi_import_pitch_source: bool,
    /// 旧设置（字符串角色）。读到就折算进上面的布尔，随后清空，永不落盘。
    #[serde(default, skip_serializing, rename = "reaperMidiImportRole")]
    pub legacy_reaper_midi_import_role: Option<String>,
}

fn default_reaper_midi_import_pitch_source() -> bool {
    true
}

fn default_midi_pitch_snap_scope() -> String {
    "root".to_string()
}

fn default_grid_min_spacing_px() -> u32 {
    8
}

fn default_snap_distance_px() -> u32 {
    4
}

impl Default for TimelineSnapSettings {
    fn default() -> Self {
        Self {
            grid_visible: true,
            grid_min_spacing_px: default_grid_min_spacing_px(),
            swing_enabled: false,
            swing_percent: 0,
            adjust_clips_on_swing_change: true,
            enabled: true,
            snap_distance_px: default_snap_distance_px(),
            snap_relative_to_grid: false,
            snap_highlight_enabled: true,
            snap_clips_to_selection_markers_cursor: true,
            snap_clips_to_grid: true,
            snap_selection_to_selection_markers_cursor: true,
            snap_selection_to_grid: true,
            snap_cursor_to_selection_markers_cursor: true,
            snap_cursor_to_grid: true,
            snap_follows_grid_visibility: true,
            snap_to_grid_any_distance: false,
            use_independent_snap_spacing: false,
            snap_spacing: default_grid_size(),
            snap_spacing_min_px: default_grid_min_spacing_px(),
            snap_clip_edges: true,
            snap_clip_snap_offset: true,
            snap_across_tracks: true,
            snap_track_distance: 0,
            snap_razor_edits: true,
            snap_to_project_sample_rate: false,
            snap_clips_to_source_media: true,
            force_selections_to_multiples: false,
            selection_multiple: default_grid_size(),
            double_click_midi_clip_opens_editor: true,
            show_midi_notes_in_param_editor: true,
            midi_pitch_snap_scope: default_midi_pitch_snap_scope(),
            reaper_midi_import_pitch_source: default_reaper_midi_import_pitch_source(),
            legacy_reaper_midi_import_role: None,
        }
    }
}

impl TimelineSnapSettings {
    /// 网格取值的白名单（`1/1` … `1/64t`，共 21 项）。
    ///
    /// 【为什么公开】独立 App 的 `normalize_grid_size` 与插件侧的同名校验此前各抄了
    /// 一份清单，改一处就会让两边接受的取值分叉 —— 用户在一个形态里设得进去的网格，
    /// 在另一个形态里会被静默打回 `1/4`。这里是唯一一份。
    pub fn valid_grid(value: &str) -> bool {
        matches!(
            value,
            "1/1"
                | "1/2"
                | "1/4"
                | "1/8"
                | "1/16"
                | "1/32"
                | "1/64"
                | "1/1d"
                | "1/2d"
                | "1/4d"
                | "1/8d"
                | "1/16d"
                | "1/32d"
                | "1/64d"
                | "1/1t"
                | "1/2t"
                | "1/4t"
                | "1/8t"
                | "1/16t"
                | "1/32t"
                | "1/64t"
        )
    }

    /// 归一化网格取值：白名单外一律回落 `1/4`。
    ///
    /// 与 [`Self::valid_grid`] 一起构成网格取值的唯一一份判据。
    pub fn normalize_grid_size(raw: &str) -> String {
        if Self::valid_grid(raw) {
            raw.to_string()
        } else {
            "1/4".to_string()
        }
    }

    pub fn normalize(&mut self) {
        self.grid_min_spacing_px = self.grid_min_spacing_px.clamp(2, 200);
        self.swing_percent = self.swing_percent.clamp(0, 100);
        self.snap_distance_px = self.snap_distance_px.clamp(0, 200);
        self.snap_spacing_min_px = self.snap_spacing_min_px.clamp(2, 200);
        self.snap_track_distance = self.snap_track_distance.clamp(0, 32);
        if !Self::valid_grid(&self.snap_spacing) {
            self.snap_spacing = default_grid_size();
        }
        if !Self::valid_grid(&self.selection_multiple) {
            self.selection_multiple = default_grid_size();
        }
        // 旧设置迁移：`"midi_take"` ⇒ 不设来源；其余（含手改坏的取值）⇒ 设来源。
        // 【为什么坏值按"是来源"处理】默认值是 true；把坏值当成 false 会让一份
        // 手改坏的配置静默改变所有旧工程的打开效果。
        if let Some(role) = self.legacy_reaper_midi_import_role.take() {
            self.reaper_midi_import_pitch_source = role != "midi_take";
        }
    }

    /// REAPER 导入时 MIDI item 是否作为音高来源。
    pub fn reaper_midi_import_pitch_source(&self) -> bool {
        self.reaper_midi_import_pitch_source
    }
}

// 最小合理窗口尺寸与坐标阈值，用于校验从磁盘读取到的窗口状态，避免异常值导致窗口无法显示。
const MIN_WINDOW_WIDTH: f64 = 200.0;
const MIN_WINDOW_HEIGHT: f64 = 160.0;
// 某些平台/环境会把不可用的位置写成 -32768 之类的哨兵值，认为这是无效坐标。
const INVALID_COORD_MIN: i32 = -32000;
// 也拒绝极端大的坐标值（防止溢出或误写入极端数值）
const MAX_COORD_ABS: i32 = 1_000_000;

/// UI 设置（持久化到 app_config.json）
///
/// 该文件负责管理应用的可序列化配置项，包括 UI 相关的偏好
/// 以及窗口状态。窗口状态用于在程序重启后恢复上次的窗口尺寸、位置和最大化/全屏状态。
/// 静音检测对话框的上次使用参数。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SilenceDetectSettings {
    #[serde(default = "default_silence_method")]
    pub method: String,
    #[serde(default = "default_silence_threshold")]
    pub threshold_db: f64,
    #[serde(default)]
    pub adaptive: bool,
    #[serde(default = "default_silence_min_silence")]
    pub min_silence_ms: f64,
    #[serde(default)]
    pub min_sound_ms: f64,
    #[serde(default = "default_silence_padding")]
    pub padding_ms: f64,
    #[serde(default = "default_silence_cut_fade")]
    pub cut_fade_ms: f64,
    #[serde(default = "default_silence_action")]
    pub action: String,
    #[serde(default = "default_true_value")]
    pub delete_silent_clips: bool,
    #[serde(default)]
    pub sync_all_takes: bool,
}

impl Default for SilenceDetectSettings {
    fn default() -> Self {
        Self {
            method: default_silence_method(),
            threshold_db: default_silence_threshold(),
            adaptive: false,
            min_silence_ms: default_silence_min_silence(),
            min_sound_ms: 0.0,
            padding_ms: default_silence_padding(),
            cut_fade_ms: default_silence_cut_fade(),
            action: default_silence_action(),
            delete_silent_clips: true,
            sync_all_takes: false,
        }
    }
}

fn default_silence_method() -> String {
    "rms".to_string()
}
fn default_silence_threshold() -> f64 {
    -50.0
}
fn default_silence_min_silence() -> f64 {
    120.0
}
fn default_silence_padding() -> f64 {
    10.0
}
fn default_silence_cut_fade() -> f64 {
    5.0
}
fn default_silence_action() -> String {
    "close".to_string()
}
fn default_true_value() -> bool {
    true
}
fn default_false_value() -> bool {
    false
}
fn default_search_mode() -> String {
    "smart".to_string()
}

/// 搜索匹配设置（持久化到 `app_config.json` 的 `ui.search`）。
///
/// 【为什么「总开关 + 模式」是两个字段】用户说「我想关掉」和「我想收紧」是两件事。
/// 合成一个三态枚举会让两者互相干扰：把宽严从 fuzzy 调回 smart 会顺带把功能打开，
/// 而用户上次明明是关掉的。分开之后，总开关负责「这个功能存不存在」，模式负责
/// 「匹配得多宽」。
///
/// 【为什么 mode 用字符串而不是枚举】手改坏的配置值（`"offf"`）必须能被规范化回
/// 默认；枚举反序列化失败会让**整份** `UiSettings` 回退成默认值 —— 用户的其他设置
/// 会被一起清掉。取值合法性由前端收口（与 `param_axis_units` 同一策略）。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SearchSettings {
    /// 转写匹配总开关（默认开启）。关闭等价于 `mode = "off"`。
    #[serde(default = "default_true_value")]
    pub translit: bool,
    /// `"off"` / `"smart"`（默认）/ `"fuzzy"`。
    #[serde(default = "default_search_mode")]
    pub mode: String,
    /// 多音字展开（默认开启）。
    #[serde(default = "default_true_value")]
    pub heteronym: bool,
    /// 日文长音宽松匹配（默认开启）：`bokaru` 也命中「ボーカル」。
    #[serde(default = "default_true_value")]
    pub japanese_long_vowel: bool,
    /// 韩文初声匹配（默认开启）：`hg` 也命中「한국어」。
    #[serde(default = "default_true_value")]
    pub korean_choseong: bool,
    /// 结果里显示「为什么命中」（默认关闭：纯展示偏好，列表默认保持紧凑）。
    #[serde(default = "default_false_value")]
    pub show_match_reason: bool,
}

impl Default for SearchSettings {
    fn default() -> Self {
        Self {
            translit: true,
            mode: default_search_mode(),
            heteronym: true,
            japanese_long_vowel: true,
            korean_choseong: true,
            show_match_reason: false,
        }
    }
}

/// 文件浏览器的视图选项。
///
/// 字段与前端 `features/fileBrowser/fileBrowserViewOptions.ts` 一一对应（camelCase
/// 序列化后同名）。取值合法性由前端的 `normalizeFileBrowserViewOptions` 收口 ——
/// 后端只做透传存储，不重复校验枚举（否则"支持哪些取值"这个业务知识要在两处各写
/// 一遍，正是 `param_axis_units` 注释里说明过的理由）。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct FileBrowserViewSettings {
    /// 行密度：`"compact"`（默认）/ `"comfortable"`。
    #[serde(default = "default_file_browser_density")]
    pub density: String,
    /// 排序依据：`"name"`（默认）/ `"date"` / `"size"`。
    #[serde(default = "default_file_browser_sort_mode")]
    pub sort_mode: String,
    /// 是否降序。默认 false —— 与前端"名称升序"的自然方向一致；切到日期/大小时
    /// 由前端改成 true（`DEFAULT_SORT_DESCENDING`）。
    #[serde(default)]
    pub sort_descending: bool,
    /// 目录是否始终排在文件之前（默认是）。
    #[serde(default = "default_true_value")]
    pub folders_first: bool,
    /// 是否显示隐藏文件（默认否）。
    #[serde(default = "default_false_value")]
    pub show_hidden_files: bool,
    /// 详情列：`"size"`（默认）/ `"date"` / `"none"`。
    #[serde(default = "default_file_browser_details_column")]
    pub details_column: String,
    /// 非搜索模式下是否也显示文件所在目录（默认否）。
    #[serde(default = "default_false_value")]
    pub show_path_hint: bool,
    /// 仅显示可导入的媒体文件（默认否）。
    #[serde(default = "default_false_value")]
    pub media_only: bool,
    /// 点击（左键单击 / 键盘回车）媒体文件时试听（默认是）。
    #[serde(default = "default_true_value")]
    pub preview_on_click: bool,
    /// 键盘光标移动时自动试听（默认否）。
    #[serde(default = "default_false_value")]
    pub preview_on_navigate: bool,
    /// 显示底部状态行（默认是）。
    #[serde(default = "default_true_value")]
    pub status_bar_visible: bool,
}

/// 目录导入的选项。
///
/// 字段与前端 `features/fileBrowser/folderImportOptions.ts` 一一对应（camelCase
/// 序列化后同名）。与 `FileBrowserViewSettings` 同样的分工：后端只做透传存储，
/// 取值合法性由前端的 `normalizeFolderImportOptions` 收口。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct FolderImportSettings {
    /// 排布方式：`"across-time"` / `"across-tracks"`（默认）/ `"as-takes"`。
    #[serde(default = "default_folder_import_mode")]
    pub mode: String,
    /// 递归导入子目录中的文件（默认否，与 REAPER 的默认一致）。
    #[serde(default = "default_false_value")]
    pub recursive: bool,
    /// 为每个文件夹创建轨道组（默认是；仅 `across-tracks` 时有效）。
    #[serde(default = "default_true_value")]
    pub create_folder_tracks: bool,
}

fn default_folder_import_mode() -> String {
    // 与前端 `DEFAULT_FOLDER_IMPORT_OPTIONS.mode` 一致：它是唯一能让
    // `createFolderTracks` 生效的模式，默认值之间必须自洽。
    "across-tracks".to_string()
}

/// 手写 `Default` 而不是派生：派生会给 `mode` 一个空串、给 `create_folder_tracks`
/// 一个 `false`，与前端默认值不一致 —— 配置里缺这一项时（老用户首次升级），
/// 后端读出来的默认值就成了"排布方式未知、不建轨道组"。
impl Default for FolderImportSettings {
    fn default() -> Self {
        Self {
            mode: default_folder_import_mode(),
            recursive: false,
            create_folder_tracks: true,
        }
    }
}

fn default_file_browser_density() -> String {
    "compact".to_string()
}

fn default_file_browser_sort_mode() -> String {
    "name".to_string()
}

fn default_file_browser_details_column() -> String {
    "size".to_string()
}

impl Default for FileBrowserViewSettings {
    fn default() -> Self {
        Self {
            density: default_file_browser_density(),
            sort_mode: default_file_browser_sort_mode(),
            sort_descending: false,
            folders_first: true,
            show_hidden_files: false,
            details_column: default_file_browser_details_column(),
            show_path_hint: false,
            media_only: false,
            preview_on_click: true,
            preview_on_navigate: false,
            status_bar_visible: true,
        }
    }
}

/// MIDI 编辑器自己的网格 / 吸附 / 默认值设置片。
///
/// 字段表由前端 `features/midiEditor/settings.ts` 决定，两侧由门禁
/// `G-SETTINGS-PERSISTED` 对齐（camelCase 序列化后同名）。与
/// `TimelineSnapSettings` 同样的分工：后端只做透传存储，取值合法性由前端的
/// `normalizeMidiEditorSettings` 收口 —— 这里再写一份校验会让"支持哪些网格"的
/// 业务知识在两处各写一遍。
///
/// 【为什么必须有 `extra`】这一层是**透传存储**。前端加一个字段而后端忘了加时，
/// 没有兜底就会在**下一次保存**时把它静默丢掉 —— 用户看到的是"设置重启就没了"，
/// 而没有任何一处日志会说这件事（见计划 §0.5：24 个字段里有 15 个曾经这样丢掉）。
///
/// 【为什么必须是独立字段而不是复用 `snap_enabled` / `grid_size`】时间轴吸附服务
/// 于 clip 边界与光标，MIDI 吸附服务于音符起止：常用划分不同（时间轴 1/4、MIDI 1/16）、
/// 作用对象不同。共用一份会让"为了把音符对到 1/16 而改整个工程网格"成为唯一路径。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct MidiEditorSettings {
    /// 显示网格 / 吸附划分（`1/16` 等，与前端 `GridSize` 同一词表）。
    #[serde(default = "default_midi_editor_grid")]
    pub grid: String,
    /// MIDI 吸附总开关（与时间轴 `snap_enabled` 无关）。
    #[serde(default = "default_true")]
    pub snap_enabled: bool,
    /// Swing 网格开关。
    #[serde(default)]
    pub swing_enabled: bool,
    /// Swing 强度 0..100。
    #[serde(default)]
    pub swing_percent: f64,
    /// 新音符默认长度。
    #[serde(default = "default_midi_editor_grid")]
    pub note_length: String,
    /// 新音符默认力度 0..127。
    #[serde(default = "default_midi_editor_velocity")]
    pub default_velocity: u8,
    /// 新音符默认通道 0..15。
    #[serde(default)]
    pub default_channel: u8,
    /// 是否显示同片段其他 take 的鬼影音符。
    #[serde(default)]
    pub show_ghosts: bool,
    /// 显示网格是否跟随工程全局网格（只影响显示，不影响吸附）。
    #[serde(default)]
    pub follow_arrange_grid: bool,
    /// 试听总开关（点击 / 绘制 / 拖动时发一个短音）。
    #[serde(default = "default_true")]
    pub audition_enabled: bool,
    /// **编辑时试听**：画音符 / 拖音符音高时各发一个短音。
    ///
    /// 【为什么是一个字段】画与拖是同一个动作的两个粒度，它们回答同一个问题 ——
    /// "我改内容的时候要不要听见它"。两个字段的后果是"一半有声音"的编辑器，
    /// 而界面上没有任何东西解释为什么（见前端 `MidiEditorSettings`）。
    #[serde(default = "default_true")]
    pub audition_while_editing: bool,
    /// 时间轴选中 MIDI 片段时是否自动换源。
    #[serde(default)]
    pub follow_selection: bool,
    /// 控制器**行栈**。
    ///
    /// `None` = 配置里没有这个字段（新装 / 旧版本），前端因此可以用自己的出厂
    /// 行栈；`Some` = 用户搭过一份，原样存回去。**不写默认值**是刻意的：后端不认识
    /// 行栈的内部形状，也就没有资格替用户决定"默认是哪几条行"。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lanes: Option<serde_json::Value>,
    /// 行栈是否展开（与 `lanes` 正交：隐藏不丢配置）。
    #[serde(default = "default_true")]
    pub lane_visible: bool,
    /// 新音符是否吸附到当前音阶。
    #[serde(default)]
    pub scale_snap: bool,
    /// 与其他 take 的差异高亮。
    #[serde(default)]
    pub highlight_take_diff: bool,
    /// 音符着色模式（`channel` / `velocity` / `pitch`）。
    #[serde(default = "default_midi_note_color_mode")]
    pub note_color_mode: String,
    /// 音符块上的**标签**：`none` / `channel` / `length` / `both`。
    ///
    /// 【为什么是一个四值枚举而不是两个布尔】"通道号"与"时值"写在同一枚音符的
    /// 右端，两个布尔能造出四种状态，其中两种要靠用户自己记住哪个开关对应哪个
    /// 数字。一个枚举把四种状态变成四个**名字**。
    #[serde(default = "default_midi_note_labels")]
    pub note_labels: String,
    /// 上一次用过的试听掩码（16 位）。
    #[serde(default = "default_channel_mask")]
    pub last_audible_channels: u32,
    /// 可见通道掩码（16 位，1 = 画出来 / 可选）。
    #[serde(default = "default_channel_mask")]
    pub visible_channels: u32,
    /// 参数编辑器的预览是否跟随可见通道过滤。
    #[serde(default = "default_true")]
    pub preview_follows_channel_filter: bool,
    /// 吸附目标集合（形状同 `lanes`：`None` = 配置里没有）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snap_targets: Option<serde_json::Value>,
    /// 标尺单位（`barBeats` / `barDivisions` / `seconds` / `clock`）。
    ///
    /// 【为什么 MIDI 有自己的一份】卷帘的网格是**音乐**时值（十六分音符、小节线），
    /// 而工程的主单位默认是秒 —— 同一根标尺上"格子是小节、刻度是秒"就是两个坐标系。
    #[serde(default = "default_midi_ruler_unit")]
    pub ruler_unit: String,
    /// 前端新增、后端还没认识的字段：**原样保留**。
    ///
    /// 【为什么必须有】见类型注释。这一条是"下一次加字段不会再丢"的唯一保证。
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

fn default_midi_editor_grid() -> String {
    "1/16".to_string()
}

fn default_midi_editor_velocity() -> u8 {
    100
}

fn default_midi_note_color_mode() -> String {
    "channel".to_string()
}

/// 音符标签的出厂值：两者都写（见 `MidiEditorSettings::note_labels`）。
fn default_midi_note_labels() -> String {
    "both".to_string()
}

/// 卷帘标尺的默认单位：**小节.拍**（与网格同一个坐标系）。
fn default_midi_ruler_unit() -> String {
    "barBeats".to_string()
}

/// 16 位通道掩码的满值（"全部通道"）。
fn default_channel_mask() -> u32 {
    0xffff
}

impl Default for MidiEditorSettings {
    fn default() -> Self {
        Self {
            grid: default_midi_editor_grid(),
            snap_enabled: true,
            swing_enabled: false,
            swing_percent: 0.0,
            note_length: default_midi_editor_grid(),
            default_velocity: default_midi_editor_velocity(),
            default_channel: 0,
            show_ghosts: false,
            follow_arrange_grid: false,
            audition_enabled: true,
            audition_while_editing: true,
            follow_selection: false,
            lanes: None,
            lane_visible: true,
            scale_snap: false,
            highlight_take_diff: false,
            note_color_mode: default_midi_note_color_mode(),
            note_labels: default_midi_note_labels(),
            last_audible_channels: default_channel_mask(),
            visible_channels: default_channel_mask(),
            preview_follows_channel_filter: true,
            snap_targets: None,
            ruler_unit: default_midi_ruler_unit(),
            extra: serde_json::Map::new(),
        }
    }
}

impl MidiEditorSettings {
    /// 收敛越界值（配置是运行时不可信输入）。
    pub fn normalize(&mut self) {
        if !TimelineSnapSettings::valid_grid(&self.grid) {
            self.grid = default_midi_editor_grid();
        }
        if !TimelineSnapSettings::valid_grid(&self.note_length) {
            self.note_length = default_midi_editor_grid();
        }
        if !self.swing_percent.is_finite() {
            self.swing_percent = 0.0;
        }
        self.swing_percent = self.swing_percent.clamp(0.0, 100.0);
        self.default_velocity = self.default_velocity.min(127);
        self.default_channel = self.default_channel.min(15);
        if !["none", "channel", "length", "both"].contains(&self.note_labels.as_str()) {
            self.note_labels = default_midi_note_labels();
        }
        // 掩码是 16 位宽：这是**物理**上界，不是业务规则。
        self.last_audible_channels = self.last_audible_channels.min(0xffff);
        self.visible_channels = self.visible_channels.min(0xffff);
    }
}

/// Agent MCP 的持久化首选项（写入 app_config.json 的 `ui.mcp`）。
///
/// App 设置窗口写自己的字段，插件写 `plugin_token_enabled`；MCP 工具无法修改它们。
/// 默认关闭访问令牌、默认不随 App 启动开启、权限保持只读。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct McpSettings {
    /// 是否要求 HTTP 请求携带本次启用生成的 Bearer token。默认关闭。
    #[serde(default)]
    pub token_enabled: bool,
    /// 插件 Hub 的访问令牌偏好（独立于 App 的 token_enabled，默认关闭）。
    #[serde(default)]
    pub plugin_token_enabled: bool,
    /// 是否在 App 启动时自动启用 MCP。默认关闭。
    #[serde(default)]
    pub start_on_launch: bool,
    /// Preferred local loopback port. Omitted in old configs => 39393;
    /// explicit null => OS-assigned ephemeral port.
    #[serde(default = "default_mcp_preferred_port")]
    pub preferred_port: Option<u16>,
    /// 与现有 McpControl 权限开关同义的持久化副本。
    #[serde(default)]
    pub permissions: McpPermissionSettings,
}

fn default_mcp_preferred_port() -> Option<u16> {
    Some(39393)
}

impl Default for McpSettings {
    fn default() -> Self {
        Self {
            token_enabled: false,
            plugin_token_enabled: false,
            start_on_launch: false,
            preferred_port: default_mcp_preferred_port(),
            permissions: McpPermissionSettings::default(),
        }
    }
}

/// MCP 的持久化权限开关。字段名与 App 内权限状态一致。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct McpPermissionSettings {
    #[serde(default)]
    pub edit_project: bool,
    #[serde(default)]
    pub control_ui: bool,
    #[serde(default)]
    pub allow_overwrite: bool,
    #[serde(default)]
    pub file_roots: Vec<String>,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct UiSettings {
    #[serde(default = "default_true")]
    pub auto_crossfade: bool,
    /// 空间足够时在 Clip 内显示全部 Take 波形。
    #[serde(default = "default_true")]
    pub show_all_takes: bool,
    #[serde(default = "default_true")]
    pub split_transition_enabled: bool,
    #[serde(default = "default_split_transition_mode")]
    pub split_transition_mode: String,
    #[serde(default = "default_split_transition_duration_unit")]
    pub split_transition_duration_unit: String,
    #[serde(default = "default_split_transition_duration_sec")]
    pub split_transition_duration_sec: f64,
    #[serde(default = "default_split_transition_duration_percent")]
    pub split_transition_duration_percent: f64,
    #[serde(default = "default_split_transition_curve")]
    pub split_transition_curve: String,
    #[serde(default = "default_split_transition_overlap_crossfade")]
    pub split_transition_overlap_crossfade: String,
    #[serde(default = "default_true", alias = "gridSnap", alias = "grid_snap")]
    pub snap_enabled: bool,
    #[serde(default = "default_grid_size")]
    pub grid_size: String,
    /// 完整时间轴吸附/网格设置。
    #[serde(default)]
    pub timeline_snap: TimelineSnapSettings,
    /// MIDI 编辑器自己的网格 / 吸附 / 默认值设置片。
    ///
    /// 【为什么必须在这里有字段】`save_ui_settings` 是「读-改-写整个配置文件」：
    /// 本结构缺字段时前端每次保存都会把它**静默丢弃**，用户改完 MIDI 吸附重开就回到默认。
    #[serde(default)]
    pub midi_editor: MidiEditorSettings,
    /// Tempo Map 标尺行可见性（默认开启）。
    #[serde(default = "default_true")]
    pub tempo_map_visible: bool,
    #[serde(default = "default_primary_time_unit")]
    pub primary_time_unit: String,
    #[serde(default = "default_secondary_time_unit")]
    pub secondary_time_unit: String,
    #[serde(default = "default_ruler_label_spacing_px")]
    pub ruler_label_spacing_px: u32,
    /// 旧字段：只作为**迁移来源**保留（读盘时仍要能认出旧配置）。
    #[serde(default = "default_true")]
    pub show_playhead_time_in_track_header: bool,
    /// 播放光标时间读数的放置位置：`auto` / `toolbar` / `statusBar` /
    /// `trackHeader` / `hidden`。`None` = 旧配置（前端按旧布尔迁移）。
    ///
    /// 【为什么是 Option 而不是带默认值的字符串】"没有这个字段"与"用户选了 auto"
    /// 是两件事：前者要按旧布尔迁移（轨道头 / 自动），后者是用户明确的决定。
    /// 用默认值填平这个差别，会让所有老用户的读数从轨道头被悄悄挪到状态栏。
    #[serde(default)]
    pub playhead_time_placement: Option<String>,
    #[serde(default = "default_true")]
    pub param_editor_sync_timeline: bool,
    #[serde(default = "default_true")]
    pub param_editor_timeline_click_select_track: bool,
    #[serde(default)]
    pub pitch_snap: bool,
    #[serde(default = "default_pitch_snap_unit")]
    pub pitch_snap_unit: String,
    #[serde(default)]
    pub pitch_snap_tolerance_cents: u32,
    /// 音阶吸附使用的音阶（默认 C）。与前端 pitchSnapScale 对应。
    #[serde(default = "default_pitch_snap_scale")]
    pub pitch_snap_scale: String,
    /// 参数块图层可见性（本地记忆，默认关闭）。
    #[serde(default)]
    pub param_blocks_visible: bool,
    #[serde(default)]
    pub playhead_zoom: bool,
    #[serde(default)]
    pub auto_scroll: bool,
    /// 自动滚屏模式：`"scroll"`（滚动式，实时跟随，默认）/ `"page"`（翻页式，越界翻一页）。
    ///
    /// 【为什么必须在这里有字段】`save_ui_settings` 是「读-改-写整个配置文件」：
    /// 本结构缺字段时前端每次保存都会把它**静默丢弃** —— 用户选完模式重开就回到默认，
    /// 而症状是"设置偶尔丢失"，极难复现（与 `search` / `file_browser` 同一条约束）。
    #[serde(default = "default_auto_scroll_mode")]
    pub auto_scroll_mode: String,
    #[serde(default = "default_true")]
    pub param_editor_seek_playhead: bool,
    #[serde(default = "default_true")]
    pub show_clipboard_preview: bool,
    #[serde(default = "default_true")]
    pub show_param_value_popup: bool,
    /// 音高模式下是否绘制各 Clip 自己的源音高参考线（视图菜单的显示开关）。
    ///
    /// 与 `pv.orig`（根轨道组的单值合成基线）互补：Clip 重合、音高参考块覆盖时，
    /// 只有它还能表达「每个 Clip 原本的音高」。纯展示开关，不进工程。
    #[serde(default = "default_true")]
    pub show_clip_pitch_overlay: bool,
    /// 「自动写入 Take 音高」：插件里**每一次对音高参数的编辑**是否自动写成 REAPER 的
    /// take 音高包络（`D_PITCH` 归零、`PITCHENV` 整块替换，与手动转换同一条命令）。
    ///
    /// 【为什么默认关闭】它是本仓库里唯一会在用户**没点任何东西**的情况下改写宿主工程
    /// 数据的开关。自动化的边界只能由用户自己划：默认关、明确打开才生效；关着的时候
    /// 一个字节都不碰宿主，也不留待办（免得打开开关的一瞬间补写历史编辑）。
    ///
    /// 【为什么不在这里判断宿主】字段是纯存储：只有 REAPER 能表达 take 音高
    /// （其他宿主上 `takePitchBridge` 能力位恒假，消费方自己会短路），把宿主判断塞进
    /// 配置层会让"这个值是什么"依赖"谁在读它"。
    ///
    /// 【为什么消费方读进程级副本而不是这个字段】它由会话 actor 的心跳每 100 ms 读一次，
    /// 而 `UiSettings` 有几十个字段（含若干 `Value` 与 `Vec`）。见
    /// [`reaper_auto_take_pitch_write`]。
    #[serde(default)]
    pub reaper_auto_take_pitch_write: bool,
    /// 纵轴标尺的展示单位（参数 id → `"ratio"` / `"db"`）。
    ///
    /// 只对音量 / 动态这类线性幅值倍率参数有意义（`1× = 0 dB`）：同一个值既能读成
    /// 倍率也能读成 dB，用户按习惯选择读法。空映射 = 全部按倍率（历史行为）。
    ///
    /// 取值合法性由前端收口（`normalizeParamAxisUnits`），后端只做透传存储 ——
    /// 这里加一份校验会让"支持哪些参数"这个业务知识在两处各写一遍。
    #[serde(default)]
    pub param_axis_units: std::collections::HashMap<String, String>,
    /// 参数编辑器纵轴方向（参数 id → `"left-bottom"` / `"left-top"`）。
    ///
    /// 目前只有声像使用；取值合法性由前端 normalizePanAxisDirections 收口，
    /// 后端只做透传存储（与 param_axis_units 同一约定）。
    #[serde(default)]
    pub param_axis_directions: std::collections::HashMap<String, String>,
    #[serde(default = "default_true")]
    pub lock_param_lines: bool,

    // ── 节拍器（Metronome）──
    /// 是否启用（传输栏节拍器按钮 / playback.metronome 快捷键切换）。
    #[serde(default)]
    pub metronome_enabled: bool,
    /// 音量 0..1（默认 0.5）。
    #[serde(default = "default_metronome_gain")]
    pub metronome_gain: f64,
    /// 细分模式：grid（跟随网格标尺，默认）/ beat（仅每拍）/ bar（仅小节首）。
    #[serde(default = "default_metronome_mode")]
    pub metronome_mode: String,
    /// 是否强调小节首（重音音色）。
    #[serde(default = "default_true")]
    pub metronome_accent: bool,
    /// 音色：click（默认）/ woodblock / beep（程序化合成）。
    #[serde(default = "default_metronome_sound")]
    pub metronome_sound: String,

    /// 静音检测对话框的上次使用参数。
    #[serde(default)]
    pub silence_detect_options: SilenceDetectSettings,

    /// 搜索匹配设置（转写 / 宽严 / 各语言子开关）。
    ///
    /// 【为什么必须在这里有字段】`save_ui_settings` 是「读-改-写整个配置文件」：
    /// 它把合并后的 JSON 反序列化成 `UiSettings` 再落盘。若本结构没有这个字段，
    /// 前端每次保存都会把 `ui.search` **静默丢弃** —— 用户改完设置重开就回到默认。
    #[serde(default)]
    pub search: SearchSettings,

    /// 应用级命令带的最近使用 command id（最多 8 条；删掉的命令由前端读时过滤）。
    /// 与 `search` 同理，本字段必须存在，否则 save_ui_settings 的读改写会把它吞掉。
    #[serde(default)]
    pub command_palette_recent: Vec<String>,

    /// 文件浏览器的视图选项（排序 / 密度 / 隐藏文件 / 详情列 …）。
    ///
    /// 【为什么必须在这里有字段】同 `search`：`save_ui_settings` 是「读-改-写整个
    /// 配置文件」，本结构缺字段时前端每次保存都会把它**静默丢弃**。
    #[serde(default)]
    pub file_browser: FileBrowserViewSettings,

    /// 文件浏览器的常用位置（用户固定的目录，按固定顺序）。
    ///
    /// 单独一个字段而不是塞进 `file_browser`：那是"视图怎么画"，这是"常去哪里"，
    /// 两者的变更原因与校验规则都不同（前者是受白名单约束的枚举，后者是任意路径）。
    #[serde(default)]
    pub file_browser_favorites: Vec<String>,

    /// 目录导入的选项（排布方式 / 递归 / 建轨道组）。
    ///
    /// 【为什么必须在这里有字段】同 `file_browser`：`save_ui_settings` 是「读-改-写
    /// 整个配置文件」，本结构缺字段时前端每次保存都会把它**静默丢弃**。
    #[serde(default)]
    pub folder_import: FolderImportSettings,

    #[serde(default)]
    pub quick_search_auto_normalize: bool,
    /// 新建工程默认是否保存 UNDO 操作记录数据（工程级开关的初值）。
    ///
    /// 只决定**新工程**的初始值：保存时是否写出 UNDO 由工程自身字段
    /// （`ProjectFile::save_undo_history`）决定；打开工程时总是尝试读取
    /// UNDO 数据。默认关闭（记录含完整时间线快照，按需开启）。
    #[serde(default)]
    pub save_undo_history_by_default: bool,
    #[serde(default)]
    pub visible_reference_root_track_ids: Vec<String>,
    #[serde(default)]
    pub default_stretch_algorithm: UserStretchAlgorithm,
    #[serde(default = "default_hifigan_mel_stretch")]
    pub default_hifigan_mel_stretch: bool,
    #[serde(default = "default_drag_direction")]
    pub drag_direction: String,
    #[serde(default = "default_drag_direction")]
    pub select_drag_direction: String,
    #[serde(default = "default_draw_drag_direction")]
    pub draw_drag_direction: String,
    #[serde(default = "default_draw_drag_direction")]
    pub line_vibrato_drag_direction: String,
    /// 参数编辑器上次使用的工具（`select` / `draw` / `line` / `vibrato`）。
    ///
    /// `None` = 从未设置过（旧配置没有这一项），由前端回落出厂默认（绘制工具）。
    /// 与拖动方向同属"本地记忆"，因此不需要配置迁移。
    #[serde(default)]
    pub param_editor_tool: Option<String>,
    /// 参数编辑器选择族子模式：`range` / `block`。`None` = range。
    ///
    /// block 不是独立工具族，而是选择工具的对象级子模式；旧配置没有这一项时
    /// 前端按 range 回落，不需要迁移。
    #[serde(default)]
    pub param_editor_selection_mode: Option<String>,
    #[serde(default, alias = "edgeSmoothnessPercent")]
    pub smoothness_percent: u32,
    #[serde(default = "default_scale_highlight_mode")]
    pub scale_highlight_mode: String,
    #[serde(default)]
    pub custom_scale_presets: Vec<CustomScale>,
    /// 用户自定义颤音预设。
    ///
    /// 系统预设（`builtin.*` 前缀）只存在于前端代码，不会写进这里 —— 因此这份
    /// 列表只是"用户自己捏出来的那些"。形状、取值范围与默认值由前端收口，
    /// 后端只做透传存储（与 `custom_scale_presets` 同一约定）。
    #[serde(default)]
    pub vibrato_presets: Vec<VibratoPreset>,
    /// 当前活动颤音预设的 id（`builtin.natural` 一类的系统预设 id 也合法）。
    ///
    /// 存 id 而不是"用户列表里的下标"：预设被删除或重排后，下标会静默指向
    /// 另一个预设；而 id 失效只会回落到出厂默认（见前端
    /// `resolveActiveVibratoPreset`），不存在"指向了别的音色"这种错法。
    #[serde(default)]
    pub active_vibrato_preset_id: Option<String>,
    /// 被停用的颤音预设 id（系统与用户预设共用一份名单）。
    ///
    /// 只影响前端的工具栏列表与拖拽中的循环切换，后端同样只做透传存储。
    #[serde(default)]
    pub disabled_vibrato_preset_ids: Vec<String>,
    /// 系统预设的自定义顺序（id 列表）。空 = 出厂顺序。
    #[serde(default)]
    pub builtin_vibrato_preset_order: Vec<String>,
    #[serde(default)]
    pub ignore_grouping: bool,
    /// 波纹编辑（自动跟进）总开关。
    ///
    /// 【为什么是 `Option<bool>` 而不是 `bool`】它是"这个键在文件里根本不存在"的
    /// 显式表达 —— 那正是旧配置的形状。旧版把开关与方向压成了一个三值字符串
    /// `rippleMode`（off / track / all）。若这里用 `#[serde(default)] bool`，
    /// "用户关掉了它"与"没有这个键"就混成一件事：旧配置里 `rippleMode: "track"`
    /// （用户是**开着**的）会被读成关闭，升级后用户会发现"我什么都没改，波纹编辑
    /// 却关了"。`None` 专表示后者，由 `normalize_ripple_mode` 推断成 `Some`，
    /// 此后永远是 `Some`。
    #[serde(default)]
    pub ripple_enabled: Option<bool>,
    /// 波纹编辑方向：`track`（仅被编辑轨道，默认）/ `all`（全部轨道）。
    ///
    /// 【与旧版的区别】这里曾是三值（含 `off`），开关与方向压在一起；
    /// `normalize_ripple_mode` 会把旧值迁移过来（`off` → 关闭 + 按轨道）。
    /// 引擎读的是"开关 × 方向"的折算结果，见 `commands/timeline.rs::ripple_settings`。
    #[serde(default = "default_ripple_mode")]
    pub ripple_mode: String,

    #[serde(default = "default_midi_import_position")]
    pub midi_import_position: String,
    #[serde(default)]
    pub midi_fill_gaps: bool,
    #[serde(default = "default_true")]
    pub midi_multi_track_merge: bool,
    #[serde(default)]
    pub midi_import_bpm_as_project: bool,
    #[serde(default = "default_midi_note_bpm_mode")]
    pub midi_note_bpm_mode: String,
    /// 指定 BPM 模式使用的 BPM 值（默认 120，与前端输入框初始值一致）。
    #[serde(default = "default_midi_specified_bpm")]
    pub midi_specified_bpm: Option<f64>,
    #[serde(default = "default_true")]
    pub midi_close_leading_gap: bool,
    /// MIDI 导入目标（统一弹窗）：pitchRef = 创建音高参考块，pitchParam = 导入到音高参数。
    /// 两个导入场景分别持久化、分别存储：
    /// - 时间轴场景（文件菜单导入 / 拖拽到轨道视图）：默认 pitchRef；
    /// - 参数编辑器场景（编辑器内导入按钮 / 拖拽到编辑器内）：默认 pitchParam。
    /// （旧版单一字段 midiImportTarget 已移除，不再做读取兼容。）
    #[serde(default = "default_midi_import_target_timeline")]
    pub midi_import_target_menu: String,
    #[serde(default = "default_midi_import_target_timeline")]
    pub midi_import_target_drag_drop: String,
    #[serde(default = "default_midi_import_target_param_editor")]
    pub midi_import_target_param_editor: String,
    #[serde(default = "default_midi_import_target_param_editor")]
    pub midi_import_target_reaper_clipboard: String,
    /// MIDI 导入为 Tempo Map（默认关闭）。
    #[serde(default)]
    pub midi_import_as_tempo_map: bool,
    /// 导入 Tempo（默认开启）。
    #[serde(default = "default_true")]
    pub midi_import_tempo_map_tempo: bool,
    /// 导入拍号（默认开启）。
    #[serde(default = "default_true")]
    pub midi_import_tempo_map_time_signature: bool,
    /// 导入音阶（默认关闭：大多数 MIDI 文件只写默认 C 大调）。
    #[serde(default)]
    pub midi_import_tempo_map_key_signature: bool,
    /// 音高线导出 MIDI：上次使用的分段模式（`auto` / `legacy`）。
    ///
    /// 这是用户偏好，不是工程数据；保存后重开弹窗 / 重启应用继续沿用。
    /// 非法值由 `normalize_pitch_midi_export` 回落 `auto`，前端也做同样校验。
    #[serde(default = "default_pitch_midi_export_segmentation_mode")]
    pub pitch_midi_export_segmentation_mode: String,
    /// 音高线导出 MIDI：是否把滑音导出为弯音轮（默认关闭）。
    ///
    /// 默认关闭；用户勾选后持久化，下一次打开弹窗沿用。
    #[serde(default)]
    pub pitch_midi_export_slides_as_pitch_bend: bool,
    /// 音高线导出 MIDI：是否把导出区域移到 MIDI 开头（默认关闭）。
    ///
    /// 默认关闭时音符位于工程绝对时间位置；勾选后以导出区域最早起点为 0。
    #[serde(default)]
    pub pitch_midi_export_move_region_to_start: bool,
    /// 音高线导出 MIDI：上次选择的输出路径。
    ///
    /// 只是下一次打开时的预填值，不参与工程保存；为空表示没有记忆。
    #[serde(default)]
    pub pitch_midi_export_output_path: Option<String>,
    /// ONNX Runtime execution provider preference ("auto", "cpu", "gpu").
    /// Persisted so the user's GPU/CPU choice survives restarts.
    #[serde(default = "default_ort_ep")]
    pub ort_ep: String,
    /// 选定的 DirectML 适配器：**稳定的 PCI 标识** `vendor:device`（如 `4318:9634`）。
    ///
    /// 【为什么不是 DXGI 序号】序号是**本进程**的，在混合显卡笔记本上会随进程
    /// 变化。实测同一分钟内：独立 App 进程枚举到 `RTX 3050 = 1 / Intel UHD = 0`，
    /// 而 VEGAS 插件进程枚举到 `RTX 3050 = 0 / Intel UHD = 1`。于是持久化的 `1`
    /// 在 App 里是独显、在插件里是集显 —— 同一份设置，两种硬件：插件里 47.6 s 的
    /// 烟测探针在集显上 10 s 不返回，整条 DirectML 被禁用，而 App 里 420 ms 跑完。
    /// 换成 PCI 标识后与枚举顺序无关，由
    /// `vocoder_ort_session::dml_device_index_for_key` 在每个进程内换算成本地序号。
    ///
    /// `None` = 自动选择（专用显存最大的那块）。
    #[serde(default)]
    pub ort_device_key: Option<String>,
    /// GPU 设备 ID（对应前端 gpuDeviceId，0 表示默认）。
    #[serde(default)]
    pub gpu_device_id: i32,
    /// 后台预渲染：启用后，当编辑操作使渲染缓存失效时，
    /// 立即在后台启动预渲染，而不是等到用户按下播放时才渲染。
    /// 用户可在渲染进行中随时开始播放已渲染完成的部分。
    /// Background pre-render: when enabled, immediately start
    /// rendering in the background after editing invalidates the
    /// render cache. Users can play already-rendered content
    /// at any time during rendering.
    #[serde(default = "default_true")]
    pub auto_background_render: bool,
    /// 自动重新加载已修改的媒体文件（默认开启）。
    /// 启用后，窗口重新获得焦点并检测到媒体内容变化时，
    /// 后端会在后台直接重新加载原路径，无需弹出确认窗口。
    #[serde(default = "default_true")]
    pub auto_reload_modified_media: bool,
    /// 为新的音频块启用循环（Loop / 循环源，默认开启）。
    ///
    /// 作用范围（仅影响"新 Clip"，绝不自动修改时间轴上已有 Clip）：
    /// - 导入新媒体作为 Clip（文件导入/拖放/录音等）时的初始 Loop 属性；
    /// - 打开旧版本工程（v3 及更早，Clip 不携带 loop_enabled 字段）时的迁移默认值；
    /// - REAPER 工程导入 / REAPER 剪贴板粘贴中未显式写出 LOOP 标记的 ITEM 的默认值；
    /// - VocalShifter 等其他格式导入生成的音频 Clip 的默认值。
    #[serde(default = "default_true")]
    pub loop_new_clips: bool,
    /// 同步编辑所有 Take：启用后，对 active Take 的内容级编辑
    /// （源偏移、播放速率、倒放、Loop、增益）会尝试同步到同一 Clip 的其余 Take。
    #[serde(default = "default_true")]
    pub sync_edits_across_takes: bool,
    /// 渲染缓存：把渲染结果落盘，重新打开工程时直接复用。
    #[serde(default)]
    pub render_cache: RenderCacheSettings,
    /// 导入媒体时的声道处理策略（假立体声 → 单声道）。
    #[serde(default)]
    pub channel_import_policy: ChannelImportPolicy,
    /// take 音高包络里**未识别帧**（辅音、气口、静音）的填充策略。
    ///
    /// `"zero"` | `"hold"` | `"bridge"` | `"dry"`，缺省 `"bridge"`。语义见
    /// [`crate::pitch_bridge::UnvoicedFill`]：宿主包络是**连续控制信号**，把逐帧的
    /// "这一帧没有音高"写成显式 0 点，等于让宿主的移调器在每个辅音处把比率从 +12
    /// 拉到 0 再拉回 +12。
    ///
    /// 【为什么是字符串而不是 serde 枚举】配置是手可编辑的文本，一个拼写错误不该
    /// 让整份设置加载失败（与 `ExportSettings` 的既有惯例一致）。解析走
    /// `UnvoicedFill::from_name`，非法值回退 `bridge`。
    #[serde(default = "default_unvoiced_pitch_policy")]
    pub unvoiced_pitch_policy: String,
    /// 记事本（Notebook）设置。
    ///
    /// **后端只做透传存储**：字段语义、取值合法性与默认值都在前端收口
    /// （`components/layout/notebook/notebookSettings.ts` 的
    /// `normalizeNotebookSettings`），理由与 `param_axis_units` 相同 ——
    /// "支持哪些取值"属于业务知识，写两遍必然漂移。
    ///
    /// 用 `serde_json::Value` 而不是具体结构体还有一个实际好处：前端新增
    /// 字段时后端不必同步改结构体，用户降级运行旧版本时未知字段也会原样保留。
    #[serde(default)]
    pub notebook: serde_json::Value,
    /// 停靠窗体系统设置与布局。
    ///
    /// 结构与 `notebook` 同理：**后端只做透传存储**，字段语义、合法性与默认
    /// 值都在前端收口（`features/dock/dockSettings.ts` 的 `normalizeDockSettings`
    /// 与 `dockSchema.ts` 的 `normalizeDockLayout`）。
    ///
    /// 用 `serde_json::Value` 而非具体结构体的额外理由：布局 schema 会随功能
    /// 演进反复增删字段，强类型会让每次演进都触发后端改动与迁移代码，而这份
    /// 数据的使用者自始至终只有前端。
    ///
    /// 注意：`"dock"` 必须在 `commands/ui_settings.rs` 的深度合并白名单里，
    /// 否则"只保存行为选项"的部分写入会把 `layout` 子键整个清掉。
    #[serde(default)]
    pub dock: serde_json::Value,
    /// 插件形态的停靠布局（与 `dock` **同形**，但两者互不干扰）。
    ///
    /// 【为什么必须分开】插件窗口下限是 640×400，而独立 App 是整屏。用户在插件里
    /// 为了能用必然折叠面板、把分隔条拖到极端比例；这份布局若与 App 共用同一个字段，
    /// 下次在 2560×1440 上开 App 恢复的就是一个为小视口调过的排布，反之亦然 ——
    /// 两个形态会互相覆盖对方的布局，谁都留不住。
    ///
    /// 【为什么新建字段而不是给 `dock` 加模式子键】`dock` 的值是一个扁平对象
    /// （行为选项平铺 + 一份 `layout`），前端按字段名读写；加一层子键要同时改
    /// 前端的两处 thunk 与深度合并语义，而新增顶层字段只需前端按 `hostMode()` 选名字。
    ///
    /// 判据：**凡是"正确取值取决于窗口有多少像素"的设置分模式，凡是"取决于用户是谁"
    /// 的共享**（locale / 快捷键 / 主题 / 设备选择仍然共用）。
    #[serde(default)]
    pub dock_plugin: serde_json::Value,
    /// 移动形态的停靠布局（与 `dock` / `dock_plugin` **同形**，三者互不干扰）。
    ///
    /// 【为什么需要第三个槽位】移动端不是"更小的桌面"：390×844 上文件浏览器一开就
    /// 只剩 134px 给时间轴（实测最小可用宽度是 684px），用户必然把面板全关掉、只留
    /// 一个标签组。那份布局放到桌面上是"只剩一个面板"，放到插件里是"6 个面板全关"，
    /// 都不是用户想要的。三个形态各留一份，谁也不覆盖谁。
    ///
    /// 判据与 `dock_plugin` 完全一致：**凡是"正确取值取决于视口有多少像素"的设置
    /// 分形态**；locale / 快捷键 / 主题 / 设备选择仍然共用。
    ///
    /// 同样必须在 `editor::settings::DEEP_MERGE_KEYS` 里，否则一次"只改一个行为
    /// 开关"的部分保存会把 `layout` 子键整块抹掉。
    #[serde(default)]
    pub dock_mobile: serde_json::Value,
    /// 插件形态的音乐上下文。
    ///
    /// 【为什么必须存在】REAPER **没有工程调号概念**（`src-tauri/src/import/reaper_import.rs`
    /// 里明写"音阶全部为跟随工程音阶"），所以音阶只能是 HiFiShifter 自有的用户设置。
    /// 而插件的 `ProjectState` 是 per-ARA-document、且**从不落盘**的 —— 不存这里，
    /// 用户在插件里选的音阶会在换工程/重启后归零。
    ///
    /// 这不是一个"可有可无的偏好"：HiFiShifter 的音高吸附、级数渲染与**渲染缓存键**
    /// （`render_key.rs` 的 `scale-signature`）全都锚定音阶。音阶丢了，渲染结果与
    /// 缓存键一起错。
    ///
    /// BPM 与拍号**不在这里**：它们由宿主提供（`render::transport` 从 VST3 进程上下文
    /// 读），是只读的宿主权威，持久化只会造出第二个写入者。
    #[serde(default)]
    pub plugin_musical_context: PluginMusicalContext,
    /// Agent MCP 的持久化用户首选项（令牌认证、启动时启用、权限与授权目录）。
    ///
    /// 必须作为 UiSettings 的字段，否则 `save_ui_settings` 的读-改-写会把
    /// 整块首选项静默丢掉（与 `search` / `file_browser` 同一条约束）。
    #[serde(default)]
    pub mcp: McpSettings,

    /// 指针设备（触控板 / 数位板 / 触控笔 / 触摸）的输入偏好。
    ///
    /// 与 `notebook` / `dock` 同理：**后端只做透传存储**，字段语义、取值范围与
    /// 默认值都在前端收口（`services/api/settings.ts` 的
    /// `DEFAULT_PEN_INPUT_SETTINGS` 与 `normalizePenInputSettings`）。
    ///
    /// 用 `serde_json::Value` 而非具体结构体：这是一批纯前端手感参数，未来会随
    /// 设备测试反复增删字段，强类型会让每次微调都触发后端改动与迁移代码。
    ///
    /// 注意：`"penInput"` 同样必须在 `commands/ui_settings.rs` 的深度合并白名单里，
    /// 否则"只改压感一项"的部分写入会把其余子键整个清掉。
    #[serde(default)]
    pub pen_input: serde_json::Value,
}

/// "为新的音频块启用循环"的进程级生效值（默认 true）。
///
/// 由 `commands::ui_settings::get_ui_settings` / `save_ui_settings` 在加载与
/// 保存设置时同步；供 `TimelineState::add_clip`、各格式 importer、旧工程
/// 迁移等无法访问 AppState 的创建点读取。
pub static LOOP_NEW_CLIPS_DEFAULT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// 读取当前生效的"新 Clip 默认 Loop 属性"。
pub fn loop_new_clips_default() -> bool {
    LOOP_NEW_CLIPS_DEFAULT.load(std::sync::atomic::Ordering::Relaxed)
}

/// 同步"新 Clip 默认 Loop 属性"的进程级生效值。
pub fn set_loop_new_clips_default(enabled: bool) {
    LOOP_NEW_CLIPS_DEFAULT.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// "同步编辑所有 Take"的进程级生效值（默认开启）。
pub static SYNC_EDITS_ACROSS_TAKES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

pub fn sync_edits_across_takes() -> bool {
    SYNC_EDITS_ACROSS_TAKES.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_sync_edits_across_takes(enabled: bool) {
    SYNC_EDITS_ACROSS_TAKES.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// 「自动写入 Take 音高」的进程级生效值（默认关闭）。
///
/// 与 `SYNC_EDITS_ACROSS_TAKES` / `CHANNEL_IMPORT_POLICY` 同款：由
/// `ui_settings_apply::apply` 在加载与保存设置时同步。
///
/// 【为什么不能直接读 `UiSettings`】消费方是**会话 actor 的心跳**（100 ms 一轮），
/// 每轮克隆整份设置只为读一个布尔，代价与收益完全不成比例（与
/// `REAPER_AUTO_TAKE_PITCH` 的自动导入同一条理由）。
pub static REAPER_AUTO_TAKE_PITCH_WRITE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// 当前是否开启「自动写入 Take 音高」。
pub fn reaper_auto_take_pitch_write() -> bool {
    REAPER_AUTO_TAKE_PITCH_WRITE.load(std::sync::atomic::Ordering::Relaxed)
}

/// 同步「自动写入 Take 音高」的进程级生效值。
pub fn set_reaper_auto_take_pitch_write(enabled: bool) {
    REAPER_AUTO_TAKE_PITCH_WRITE.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// 导入声道处理策略的进程级生效值（默认"智能转换"）。
///
/// 与 `LOOP_NEW_CLIPS_DEFAULT` / `SYNC_EDITS_ACROSS_TAKES` 同款：由
/// `commands::ui_settings` 在加载与保存设置时同步；供 `TimelineState::add_clip`、
/// 各格式 importer、旧工程迁移等无法访问 `AppState` 的创建点读取。
static CHANNEL_IMPORT_POLICY: std::sync::OnceLock<std::sync::RwLock<ChannelImportPolicy>> =
    std::sync::OnceLock::new();

fn channel_import_policy_cell() -> &'static std::sync::RwLock<ChannelImportPolicy> {
    CHANNEL_IMPORT_POLICY.get_or_init(|| std::sync::RwLock::new(ChannelImportPolicy::default()))
}

/// 读取当前生效的导入声道策略。
pub fn channel_import_policy() -> ChannelImportPolicy {
    channel_import_policy_cell()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// 同步导入声道策略的进程级生效值（入参先规范化）。
pub fn set_channel_import_policy(policy: &ChannelImportPolicy) {
    let normalized = policy.normalized();
    *channel_import_policy_cell()
        .write()
        .unwrap_or_else(|e| e.into_inner()) = normalized;
}

/// take 音高包络里未识别帧填充策略的进程级生效值（默认 `bridge`）。
///
/// 与 `CHANNEL_IMPORT_POLICY` 同款：由 `ui_settings_apply::apply` 下发，供导出边界
/// （`pitch_editing::take_pitch_fill_policy`）读取。插件与独立 App 共用同一份
/// `app_config.json`，因此这一个单元格同时决定两侧的导出行为 —— 不需要第二套机制。
static UNVOICED_PITCH_POLICY: std::sync::OnceLock<
    std::sync::RwLock<crate::pitch_bridge::UnvoicedFill>,
> = std::sync::OnceLock::new();

fn unvoiced_pitch_policy_cell() -> &'static std::sync::RwLock<crate::pitch_bridge::UnvoicedFill> {
    UNVOICED_PITCH_POLICY
        .get_or_init(|| std::sync::RwLock::new(crate::pitch_bridge::UnvoicedFill::default()))
}

/// 读取当前生效的未识别帧填充策略。
pub fn unvoiced_pitch_policy() -> crate::pitch_bridge::UnvoicedFill {
    *unvoiced_pitch_policy_cell()
        .read()
        .unwrap_or_else(|e| e.into_inner())
}

/// 同步未识别帧填充策略的进程级生效值（**宽松解析**，非法值回退默认）。
///
/// 【为什么不做去重、不做校验失败上报】它是一次纯赋值，代价为零；而"配置里写了
/// `dry`、导出却按 `bridge` 跑"这类不一致没有任何别的信号能暴露出来。
pub fn set_unvoiced_pitch_policy(value: &str) {
    *unvoiced_pitch_policy_cell()
        .write()
        .unwrap_or_else(|e| e.into_inner()) = crate::pitch_bridge::UnvoicedFill::from_name(value);
}

/// 测试专用：串行化所有会改写**进程级设置**的测试。
///
/// 这些设置（导入声道策略、Loop 默认值、同步编辑所有 Take…）是进程级单例，
/// 而 `cargo test` 默认并行跑用例 —— 一个用例把它设成 `off`、另一个用例依赖
/// `smart` 时，会得到随机的假失败。所有触碰这些全局的测试都必须先拿这把锁。
///
/// 【为什么不加 `#[cfg(test)]`】app 侧还有一批测试（如 `project_tests.rs`）也要用它，
/// 而那些测试跑在**另一个 crate 的 test 构建**里 —— 内核的 `#[cfg(test)]` 对它们不可见。
/// 它就是一把锁，留在发布构建里也只是几十字节的静态量，不值得为它开一条条件编译。
pub fn channel_policy_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn default_ort_ep() -> String {
    "auto".to_string()
}

/// take 音高包络未识别帧填充的缺省档位。
///
/// 【为什么默认 `bridge`】它是"短间隙插值 + 长可闻间隙 hold"的折中：既消掉辅音处
/// 的比率跳变，又不在长气口里凭空造出一个谁也没画过的中间调。另外三档取决于素材
/// 与算法，靠本配置项或 `HIFISHIFTER_TAKE_PITCH_UNVOICED` A/B，不需要重新编译。
///
/// 名字取自枚举本身（`as_name`）而不是手写字符串：默认值只能有一个来源。
fn default_unvoiced_pitch_policy() -> String {
    crate::pitch_bridge::UnvoicedFill::default()
        .as_name()
        .to_string()
}

/// 导出音频设置（持久化到 app_config.json）
///
/// 用于记住导出窗口中不同导出类型的输出目录与文件名设置。
///
/// 新增的格式 / 编码参数字段沿用本文件既有惯例以字符串存枚举值
/// （如 `"wav"`、`"tpdf"`），解析由 `crate::encode` 的 `from_name`
/// 宽松完成，非法值回退默认，避免手改配置破坏整体加载。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ExportSettings {
    #[serde(default)]
    pub project_output_dir: Option<String>,
    #[serde(default)]
    pub project_file_name: Option<String>,
    #[serde(default)]
    pub separated_output_dir: Option<String>,
    #[serde(default)]
    pub separated_file_name_pattern: Option<String>,
    #[serde(default = "default_export_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_export_bit_depth")]
    pub bit_depth: u32,
    /// 输出格式："wav" | "mp3" | "flac"（缺省 → wav）。
    #[serde(default)]
    pub format: Option<String>,
    /// 导出声道："stereo" | "mono"（缺省 → stereo）。
    #[serde(default)]
    pub channel_mode: Option<String>,
    /// 抖动："none" | "tpdf"（缺省 → none）。
    #[serde(default)]
    pub dither: Option<String>,
    /// MP3 码率模式："cbr" | "vbr"（缺省 → vbr）。
    #[serde(default)]
    pub mp3_mode: Option<String>,
    #[serde(default)]
    pub mp3_bitrate_kbps: Option<u32>,
    #[serde(default)]
    pub mp3_vbr_quality_index: Option<u8>,
    #[serde(default)]
    pub mp3_tags: Option<crate::encode::Mp3Tags>,
    /// FLAC 位深："i16" | "i24"（缺省 → i24）。
    #[serde(default)]
    pub flac_bit_depth: Option<String>,
    #[serde(default)]
    pub flac_compression_level: Option<u8>,
}

/// 自动备份设置（持久化到 app_config.json）
///
/// - `save_on_save_enabled`: 手动保存/另存为时，保存前先轮换目标文件为备份副本。
/// - `timed_backup_enabled`: 是否启用定时备份。
/// - `timed_backup_interval_sec`: 定时备份判定间隔（秒）。
/// - `timed_backup_path_template`: 备份目标路径模板，支持占位符与时间格式。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct AutoBackupSettings {
    #[serde(default = "default_true")]
    pub save_on_save_enabled: bool,
    #[serde(default)]
    pub timed_backup_enabled: bool,
    #[serde(default = "default_timed_backup_interval_sec")]
    pub timed_backup_interval_sec: u32,
    #[serde(default = "default_timed_backup_path_template")]
    pub timed_backup_path_template: String,
}

fn default_timed_backup_interval_sec() -> u32 {
    300
}

fn default_timed_backup_path_template() -> String {
    "<ProjectFolder>/HiFiShifter Backup/<ProjectName>_%Y-%m-%d-%H-%M-%S.hshp".to_string()
}

impl Default for AutoBackupSettings {
    fn default() -> Self {
        Self {
            save_on_save_enabled: true,
            timed_backup_enabled: false,
            timed_backup_interval_sec: default_timed_backup_interval_sec(),
            timed_backup_path_template: default_timed_backup_path_template(),
        }
    }
}

impl AutoBackupSettings {
    pub fn normalized(&self) -> Self {
        let interval = self.timed_backup_interval_sec.clamp(1, 86_400);
        let template = {
            let trimmed = self.timed_backup_path_template.trim();
            if trimmed.is_empty() {
                default_timed_backup_path_template()
            } else {
                trimmed.to_string()
            }
        };

        Self {
            save_on_save_enabled: self.save_on_save_enabled,
            timed_backup_enabled: self.timed_backup_enabled,
            timed_backup_interval_sec: interval,
            timed_backup_path_template: template,
        }
    }
}

/// 渲染缓存设置（持久化到 app_config.json）
///
/// 渲染缓存把整 Clip 的合成结果（含气声 stem）按内容哈希落盘，
/// 使"重新打开工程"不再重新合成未变更的片段。这里的每一项都对应管理面板上的
/// 一个可调项；容量/年龄通过 `normalized()` 钳制，损坏的配置值不会让缓存失控。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RenderCacheSettings {
    /// 总开关：渲染结果写入磁盘并在重新打开工程时复用（关闭后行为与旧版本一致）。
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// 磁盘占用上限（MB；0 = 不限制）。超出后按最旧优先回收到 90% 水位。
    #[serde(default = "default_render_cache_max_size_mb")]
    pub max_size_mb: u32,
    /// 超过 N 天未写入的条目自动清理（0 = 不限龄）。
    #[serde(default = "default_render_cache_max_age_days")]
    pub max_age_days: u32,
    /// 小于该时长的片段不落盘（秒；**0 = 不设时长下限，出厂默认**）。
    ///
    /// ★ 时长不是渲染成本的代理变量。渲染开销由模型推理 / 解码 / 重采样这些
    /// **固定**环节主导，与片段时长几乎无关（实测：0.2 s 片段 158 ms，0.45 s
    /// 片段 203 ms —— 时长差 3 倍，耗时只差 1.3 倍）；而存储开销与时长线性相关。
    /// 因此「按秒数过滤」恰好剔除了性价比最高的一类条目：短片段每 KB 换回的
    /// 渲染时间约为长片段的 2.3 倍。
    ///
    /// 该判据历史上出厂为 `0.5`，实测使一个 465 片段的工程有 175 个（37.6%）
    /// 永久无法落盘、每次打开都必须重新合成，而它们总共只值约 9.8 MB。
    /// 现默认关闭，仅作为用户显式需要的可选闸门保留；真正防退化的是
    /// [`Self::min_entry_kb`]（字节下限）。
    #[serde(default = "default_render_cache_min_clip_secs")]
    pub min_clip_secs: f64,
    /// 小于该大小的条目不落盘（KB；0 = 不限制，出厂 4 KB）。
    ///
    /// 字节才是准入判据的正确变量：它直接对应"这份产物值不值得占一个文件"。
    /// 4 KB ≈ 10 ms @48 kHz 立体声 f32，只用于挡住空 / 单帧一类的退化条目。
    #[serde(default = "default_render_cache_min_entry_kb")]
    pub min_entry_kb: u32,
    /// 单条缓存上限（MB；0 = 不限制），防止单个巨型片段挤掉整库。
    #[serde(default = "default_render_cache_max_entry_mb")]
    pub max_entry_mb: u32,
    /// 写入模式：`"immediate"`（渲染完即异步落盘，默认）/ `"onExit"`（退出时
    /// 批量落盘）/ `"manual"`（仅保存工程时落盘）。
    #[serde(default = "default_render_cache_write_mode")]
    pub write_mode: String,
    /// 缓存位置：`"system"`（应用缓存目录，默认）/ `"custom"`（自定义目录）。
    #[serde(default = "default_render_cache_location")]
    pub location: String,
    /// 自定义缓存目录（`location = "custom"` 时生效；不可写时自动回退系统目录）。
    #[serde(default)]
    pub custom_dir: Option<String>,
    /// 读取时校验 payload 完整性（默认开启；关闭仅省极少 CPU，不建议）。
    #[serde(default = "default_true")]
    pub verify_checksum: bool,
    /// 可用磁盘空间低于该值（MB）时暂停写入（0 = 不检查）。
    #[serde(default = "default_render_cache_min_free_disk_mb")]
    pub min_free_disk_mb: u32,
    /// 打开工程后显示命中统计（默认开启）。
    #[serde(default = "default_true")]
    pub show_hit_stats: bool,
    /// 导出音频时复用渲染缓存（默认开启）。
    ///
    /// 关闭后导出总是自行渲染（与引入复用之前的行为一致）。做成设置而不只是环境
    /// 变量，是为了让用户能在管理面板里对比"复用 / 重渲染"的产物，也便于一键回退。
    #[serde(default = "default_true")]
    pub export_reuse_enabled: bool,
    /// 准入策略版本（迁移标记，不面向用户）。
    ///
    /// `0`（缺省）= 出厂于"时长下限 0.5 s"时代的配置。升级到字节准入后，
    /// [`crate::config::AppConfig::migrated`] 会把**恰好等于旧默认值**的
    /// `min_clip_secs` 重置为 0 并把本字段置 2，避免存量用户的 `app_config.json`
    /// 里的 0.5 永久锁死命中率。
    ///
    /// 版本号随 `save_ui_settings` 落盘：用户此后即使显式把时长设回 0.5，
    /// 也不会被再次重置（迁移只认"仍是旧默认值"的配置）。
    #[serde(default)]
    pub policy_version: u32,
}

/// 当前渲染缓存准入策略版本（见 [`RenderCacheSettings::policy_version`]）。
pub const RENDER_CACHE_POLICY_VERSION: u32 = 2;

/// 旧版出厂时长下限：只有恰好等于它的配置才会被迁移重置。
const LEGACY_DEFAULT_MIN_CLIP_SECS: f64 = 0.5;

fn default_render_cache_max_size_mb() -> u32 {
    4096
}
fn default_render_cache_max_age_days() -> u32 {
    90
}
fn default_render_cache_min_clip_secs() -> f64 {
    // 0 = 不设时长下限。见 `RenderCacheSettings::min_clip_secs` 的说明：
    // 时长与渲染成本弱相关，用它当准入闸门会剔除性价比最高的短片段。
    0.0
}
fn default_render_cache_min_entry_kb() -> u32 {
    4
}
fn default_render_cache_max_entry_mb() -> u32 {
    512
}
fn default_render_cache_write_mode() -> String {
    // 出厂默认「仅保存工程时写入」（`manual`）。
    //
    // 【为什么不是 `immediate`】渲染产物动辄几十到几百 MB，"渲染完成就写盘"把每一次
    // 试听 / 微调都变成一次大文件写入 —— 而用户当时并没有要求留档，只是在调音。落到
    // "保存工程"这一明确意图上，写入时机与用户对成本的预期一致；要更早留档的人可以
    // 在设置里显式改成 `immediate`。
    //
    // 【只改出厂默认】`app_config.json` 里已有显式取值的用户不受影响。前端
    // `DEFAULT_RENDER_CACHE_SETTINGS` 必须与本函数保持一致（出厂值有两份，因为前端
    // 要在后端还没应答时就能显示设置）。
    "manual".to_string()
}
fn default_render_cache_location() -> String {
    "system".to_string()
}
fn default_render_cache_min_free_disk_mb() -> u32 {
    512
}

impl Default for RenderCacheSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            max_size_mb: default_render_cache_max_size_mb(),
            max_age_days: default_render_cache_max_age_days(),
            min_clip_secs: default_render_cache_min_clip_secs(),
            min_entry_kb: default_render_cache_min_entry_kb(),
            max_entry_mb: default_render_cache_max_entry_mb(),
            write_mode: default_render_cache_write_mode(),
            location: default_render_cache_location(),
            custom_dir: None,
            verify_checksum: true,
            min_free_disk_mb: default_render_cache_min_free_disk_mb(),
            show_hit_stats: true,
            export_reuse_enabled: true,
            policy_version: RENDER_CACHE_POLICY_VERSION,
        }
    }
}

impl RenderCacheSettings {
    /// 规范化：钳制数值、校验枚举字符串（非法值回退默认，避免手改配置破坏行为）。
    pub fn normalized(&self) -> Self {
        let mut s = self.clone();
        s.max_size_mb = s.max_size_mb.min(1024 * 1024); // ≤ 1 TB
        s.max_age_days = s.max_age_days.min(3650);
        if !s.min_clip_secs.is_finite() {
            s.min_clip_secs = default_render_cache_min_clip_secs();
        }
        s.min_clip_secs = s.min_clip_secs.clamp(0.0, 60.0);
        s.min_entry_kb = s.min_entry_kb.min(64 * 1024); // ≤ 64 MB
        s.max_entry_mb = s.max_entry_mb.min(64 * 1024); // ≤ 64 GB
        s.min_free_disk_mb = s.min_free_disk_mb.min(1024 * 1024);
        if !matches!(s.write_mode.as_str(), "immediate" | "onExit" | "manual") {
            s.write_mode = default_render_cache_write_mode();
        }
        if !matches!(s.location.as_str(), "system" | "custom") {
            s.location = default_render_cache_location();
        }
        s.custom_dir = s
            .custom_dir
            .as_ref()
            .map(|dir| dir.trim().to_string())
            .filter(|dir| !dir.is_empty());
        s
    }

    /// 占用上限（字节；0 = 不限）。
    pub fn max_size_bytes(&self) -> u64 {
        (self.max_size_mb as u64) * 1024 * 1024
    }

    /// 超龄阈值（秒；0 = 不限）。
    pub fn max_age_secs(&self) -> u64 {
        (self.max_age_days as u64) * 86_400
    }

    /// 单条上限（字节；0 = 不限）。
    pub fn max_entry_bytes(&self) -> u64 {
        (self.max_entry_mb as u64) * 1024 * 1024
    }

    /// 单条下限（字节；0 = 不限）。
    pub fn min_entry_bytes(&self) -> u64 {
        (self.min_entry_kb as u64) * 1024
    }

    /// 磁盘保留空间（字节；0 = 不检查）。
    pub fn min_free_disk_bytes(&self) -> u64 {
        (self.min_free_disk_mb as u64) * 1024 * 1024
    }

    /// 准入策略迁移（幂等；只在**配置读取边界**调用，见 `AppConfig::migrated`）。
    ///
    /// 出厂默认从"时长下限 0.5 s"改为"字节下限 4 KB"后，存量用户的
    /// `app_config.json` 里仍写着 `minClipSecs: 0.5`（那是旧默认值被序列化的结果，
    /// 而非用户的主动选择）。不做迁移，这些用户的命中率会永久停留在旧行为上。
    ///
    /// 只重置**恰好等于旧默认值**的配置：刻意设过其他值的用户不受影响。
    /// 方向也是安全的 —— 只会让更多片段落盘，绝不会产出错误音频。
    ///
    /// ★ 不可放进 `normalized()`：那是"每次读写都跑"的值钳制函数，放在那里会
    /// 让用户日后显式设回 0.5 的选择被反复清掉。此处只认版本号，一次性生效。
    pub fn migrate_admission_policy(&mut self) {
        if self.policy_version >= RENDER_CACHE_POLICY_VERSION {
            return;
        }
        // 只处理"旧出厂时长下限"。字节下限无需迁移：旧配置根本没有该字段，
        // serde 的 `default = "default_render_cache_min_entry_kb"` 会补上出厂值
        // （若在此处按 0 判断重置，反而会覆盖用户显式设置的 0 = 不设下限）。
        if (self.min_clip_secs - LEGACY_DEFAULT_MIN_CLIP_SECS).abs() < f64::EPSILON {
            self.min_clip_secs = default_render_cache_min_clip_secs();
        }
        self.policy_version = RENDER_CACHE_POLICY_VERSION;
    }
}

/// 导入媒体时的声道处理策略（持久化到 app_config.json 的 `ui.channelImportPolicy`）。
///
/// 背景：真立体声源在渲染时会把整条处理器链按声道跑两遍，耗时翻倍。大量
/// "人力"素材实际是单声道内容被混流成双声道（两声道逐样本相同），折叠为
/// 单声道后听感不变、耗时减半。
///
/// **作用范围仅限"无声道权威来源"的新建 Take**：媒体导入、`add_clip`、
/// VocalShifter 导入、以及 v4 及更早工程的 Take 升级。REAPER 导入/导出
/// 自带 `CHANMODE`，一律不走本策略（见 `import::channel_policy` 的模块说明）。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ChannelImportPolicy {
    /// 总策略：`"smart"`（智能判定，默认）/ `"alwaysMono"` / `"off"`。
    #[serde(default = "default_channel_import_mode")]
    pub mode: String,
    /// 抽样窗口时长（秒）。
    #[serde(default = "default_detect_window_sec")]
    pub window_sec: f64,
    /// 抽样窗口数（0 = 不限，扫描整个消费区间）。
    #[serde(default = "default_detect_window_count")]
    pub window_count: usize,
    /// 逐样本绝对差容差（覆盖有损编码的量化噪声）。
    ///
    /// 默认 1e-2（1%，约 -40 dBFS）：有损编码——尤其 mp3 joint stereo 的 M/S
    /// 量化残留——解码后左右声道本就带着这个量级的差异，容差过严会把大量"内容
    /// 其实一致"的素材判成真立体声（漏折叠）。判定是"任一样本超出即真立体声"，
    /// 所以偏松只会让**几乎就是单声道**的素材被折叠（差异小于 -40 dB 本就听不出
    /// 声像），不会把真立体声折错 —— 后者的差异比它大好几个数量级。
    /// 归一化范围 `[0, 1]`（0 = 逐样本完全一致，1 = 满幅，界面按百分比 0~100%
    /// 呈现）。
    #[serde(default = "default_detect_tolerance")]
    pub tolerance: f32,
    /// 转换目标模式：2 = 混合为单声道（默认）/ 3 = 仅左 / 4 = 仅右。
    ///
    /// 假立体声 L == R，故 `(L+R)/2 == L == R` 逐样本等价；默认取 2 是因为
    /// 语义更诚实，且对**容差内**的近似假立体声，混合比丢弃一个声道更保真
    /// （两声道量化噪声部分抵消）。
    #[serde(default = "default_mono_target_mode")]
    pub mono_target_mode: i32,
    /// 容差默认值的迁移标记（迁移用，不面向用户）。
    ///
    /// `0`（缺省）= 出厂于"容差 0.1%"时代的配置。有损编码——尤其 mp3 joint
    /// stereo 的 M/S 残留——解码后左右本就带着 1% 量级的差异，0.1% 会把大量
    /// "内容其实一致"的素材判成真立体声（漏折叠）。读取边界会把**恰好等于旧
    /// 默认值**的容差抬到新默认值，避免存量 `app_config.json` 里的 `0.001`
    /// 永久锁死漏判。
    ///
    /// 版本号随保存落盘（它在 `DEEP_MERGE_KEYS` 的深合并里会被保留）：用户此后
    /// 即使显式把容差设回 0.1%，也不会被再次重置 —— 迁移只认"仍是旧默认值"
    /// 的配置。
    #[serde(default)]
    pub tolerance_version: u32,
}

/// 当前容差默认值的版本（见 [`ChannelImportPolicy::tolerance_version`]）。
pub const CHANNEL_TOLERANCE_VERSION: u32 = 1;

/// 旧版出厂容差：只有**恰好等于它**的配置才会被迁移抬高。
pub const LEGACY_DEFAULT_TOLERANCE: f32 = 1e-3;

fn default_channel_import_mode() -> String {
    "smart".to_string()
}
fn default_detect_window_sec() -> f64 {
    0.25
}
fn default_detect_window_count() -> usize {
    12
}
fn default_detect_tolerance() -> f32 {
    // 单一事实来源：判定模块定义默认容差，策略层只引用它 —— 避免两处各自
    // 维护一个字面量而悄悄漂移（这已经在"非有限值回退"上发生过一次）。
    crate::stereo_detect::DEFAULT_TOLERANCE
}
fn default_mono_target_mode() -> i32 {
    2
}

impl Default for ChannelImportPolicy {
    fn default() -> Self {
        Self {
            mode: default_channel_import_mode(),
            window_sec: default_detect_window_sec(),
            window_count: default_detect_window_count(),
            tolerance: default_detect_tolerance(),
            mono_target_mode: default_mono_target_mode(),
            tolerance_version: CHANNEL_TOLERANCE_VERSION,
        }
    }
}

impl ChannelImportPolicy {
    /// 规范化：校验枚举、钳制数值（非法值回退默认，避免手改配置破坏行为）。
    pub fn normalized(&self) -> Self {
        let mode = match self.mode.as_str() {
            "smart" | "alwaysMono" | "off" => self.mode.clone(),
            _ => default_channel_import_mode(),
        };
        let window_sec = if self.window_sec.is_finite() {
            self.window_sec.clamp(0.05, 5.0)
        } else {
            default_detect_window_sec()
        };
        let tolerance = if self.tolerance.is_finite() {
            // 容差以满幅为 1：1%（默认）挡编解码量化噪声，上限放到 100%
            //（= 任何差异都判"假立体声"）交由用户自担语义。
            self.tolerance.clamp(0.0, 1.0)
        } else {
            default_detect_tolerance()
        };
        let mono_target_mode = match self.mono_target_mode {
            2..=4 => self.mono_target_mode,
            _ => default_mono_target_mode(),
        };

        Self {
            mode,
            window_sec,
            window_count: self.window_count.min(256),
            tolerance,
            mono_target_mode,
            // 迁移标记不属于"值钳制"：原样带过，别在每次读写时把它抹掉
            //（抹掉会让下面的迁移反复判定，用户显式设回旧值也留不住）。
            tolerance_version: self.tolerance_version,
        }
    }

    /// 容差默认值迁移（幂等；只在**配置读取边界**调用，见 `AppConfig::migrated`）。
    ///
    /// 出厂默认从 0.1%（`1e-3`）抬到 1%（`1e-2`）后，存量用户的
    /// `app_config.json` 里仍写着 `"tolerance": 0.001` —— 那是旧默认值被序列化
    /// 的结果，而非用户的主动选择。不做迁移，这些用户的漏判会永久停留在旧行为
    /// 上（有损编码的左右残留常达 1% 量级，0.1% 会把它们判成真立体声）。
    ///
    /// 只抬**恰好等于旧默认值**的配置：刻意设过其他值的用户不受影响。
    /// 方向也是安全的 —— 只会让更多"几乎就是单声道"的素材被折叠，绝不会把
    /// 真立体声折错（后者差异比 1% 大几个数量级）。
    ///
    /// ★ 不可放进 `normalized()`：那是"每次读写都跑"的值钳制函数，放在那里会
    /// 让用户日后显式设回 0.1% 的选择被反复清掉。此处只认版本号，一次性生效。
    pub fn migrate_tolerance(&mut self) {
        if self.tolerance_version >= CHANNEL_TOLERANCE_VERSION {
            return;
        }
        if (self.tolerance - LEGACY_DEFAULT_TOLERANCE).abs() < f32::EPSILON {
            self.tolerance = default_detect_tolerance();
        }
        self.tolerance_version = CHANNEL_TOLERANCE_VERSION;
    }

    /// 是否启用"智能判定"（需要解码音频内容）。
    pub fn is_smart(&self) -> bool {
        self.mode == "smart"
    }

    /// 是否完全关闭自动转换。
    pub fn is_off(&self) -> bool {
        self.mode == "off"
    }

    /// 供**显式**扫描命令（右键"扫描假立体声并转换"）使用的判定参数。
    ///
    /// `mode` 是**自动**导入策略：`off` = 不自动转换、`alwaysMono` = 全部折叠。
    /// 显式命令两条都不能直接用：
    /// - `off` 会让命令静默变成空操作（用户点了却什么都不发生）；
    /// - `alwaysMono` 会让它无差别折叠**真立体声** —— 一个叫"扫描假立体声"
    ///   的命令不该有这种破坏力。
    ///
    /// 因此显式命令一律按**检测**语义执行，只沿用用户调好的窗口/容差/目标模式；
    /// 想无条件折叠应该用声道模式子菜单里的"混合为单声道"。
    pub fn for_explicit_scan(&self) -> Self {
        Self {
            mode: "smart".to_string(),
            ..self.normalized()
        }
    }

    /// 转换到判定模块所需的参数。
    ///
    /// 容器解码预算取**后台扫描**口径（[`crate::stereo_detect::DEFAULT_CONTAINER_BUDGET_SEC`]）：
    /// 导入路径若想换取更低的同步延迟，自行用
    /// `DetectOptions::with_container_budget_sec` 收窄 —— 预算计入策略签名，
    /// 因此短预算得出的结论不会顶掉长预算的结论。
    pub fn detect_options(&self) -> crate::stereo_detect::DetectOptions {
        let n = self.normalized();
        crate::stereo_detect::DetectOptions {
            window_sec: n.window_sec,
            window_count: n.window_count,
            tolerance: n.tolerance,
            container_budget_sec: crate::stereo_detect::DEFAULT_CONTAINER_BUDGET_SEC,
        }
        .normalized()
    }
}

/// 录音设置（持久化到 app_config.json）
///
/// - `source_device`：录音源 ID。`"default"` 表示系统默认录音设备；
///   `"input:<name>"` 表示具体录音设备；`"loopback:<name>"` 表示系统声音回环
///   （Windows WASAPI 下可直接捕获播放器输出）。
/// - `path_template`：输出路径模板，支持 `<ProjectFolder>`、`<ProjectName>`
///   与 strftime 时间格式（例如 `%Y-%m-%d-%H-%M-%S`）。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RecordingSettings {
    #[serde(default = "default_recording_source_device")]
    pub source_device: String,
    /// "device" (microphone), "loopback" (system sound) or "application".
    #[serde(default = "default_recording_capture_mode")]
    pub capture_mode: String,
    /// Output device used for system-sound capture: "default" or an endpoint
    /// id / legacy device name.
    #[serde(default = "default_recording_loopback_device")]
    pub loopback_device: String,
    /// Selected application id, e.g. "pid:1234".
    #[serde(default)]
    pub capture_app_id: String,
    /// Display name of the selected application (UI convenience only).
    #[serde(default)]
    pub capture_app_name: String,
    /// Executable name of the selected application, used to re-match the app
    /// after it restarts with a new PID.
    #[serde(default)]
    pub capture_app_process: String,
    #[serde(default = "default_recording_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_recording_bit_depth")]
    pub bit_depth: u32,
    #[serde(default = "default_recording_channels")]
    pub channels: u16,
    #[serde(default = "default_recording_gain_db")]
    pub input_gain_db: f32,
    #[serde(default)]
    pub monitor_enabled: bool,
    #[serde(default = "default_recording_gain_db")]
    pub monitor_gain_db: f32,
    #[serde(default)]
    pub countdown_sec: u32,
    #[serde(default)]
    pub auto_normalize: bool,
    #[serde(default)]
    pub auto_stop_at_selection_end: bool,
    #[serde(default = "default_recording_path_template")]
    pub path_template: String,
}

fn default_recording_source_device() -> String {
    "default".to_string()
}

fn default_recording_capture_mode() -> String {
    "device".to_string()
}

fn default_recording_loopback_device() -> String {
    "default".to_string()
}

fn default_recording_sample_rate() -> u32 {
    48_000
}

fn default_recording_bit_depth() -> u32 {
    24
}

fn default_recording_channels() -> u16 {
    2
}

fn default_recording_gain_db() -> f32 {
    0.0
}

fn default_recording_path_template() -> String {
    "<ProjectFolder>/HiFiShifter Record/%Y-%m-%d-%H-%M-%S.wav".to_string()
}

impl Default for RecordingSettings {
    fn default() -> Self {
        Self {
            source_device: default_recording_source_device(),
            capture_mode: default_recording_capture_mode(),
            loopback_device: default_recording_loopback_device(),
            capture_app_id: String::new(),
            capture_app_name: String::new(),
            capture_app_process: String::new(),
            sample_rate: default_recording_sample_rate(),
            bit_depth: default_recording_bit_depth(),
            channels: default_recording_channels(),
            input_gain_db: default_recording_gain_db(),
            monitor_enabled: false,
            monitor_gain_db: default_recording_gain_db(),
            countdown_sec: 0,
            auto_normalize: false,
            auto_stop_at_selection_end: false,
            path_template: default_recording_path_template(),
        }
    }
}

impl RecordingSettings {
    pub fn normalized(&self) -> Self {
        let source_device = {
            let trimmed = self.source_device.trim();
            if trimmed.is_empty() {
                default_recording_source_device()
            } else {
                trimmed.to_string()
            }
        };
        let capture_mode = {
            let trimmed = self.capture_mode.trim();
            match trimmed {
                "loopback" | "application" => trimmed.to_string(),
                // Migrate legacy `source_device = "loopback:<name>"` values
                // saved by older builds into the new capture mode.
                _ if source_device.starts_with("loopback:") => "loopback".to_string(),
                _ => default_recording_capture_mode(),
            }
        };
        let loopback_device = {
            let trimmed = self.loopback_device.trim();
            if trimmed.is_empty() {
                if let Some(name) = source_device.strip_prefix("loopback:") {
                    name.trim().to_string()
                } else {
                    default_recording_loopback_device()
                }
            } else {
                trimmed.to_string()
            }
        };
        let sample_rate = if (8_000..=192_000).contains(&self.sample_rate) {
            self.sample_rate
        } else {
            default_recording_sample_rate()
        };
        let bit_depth = match self.bit_depth {
            16 | 32 => self.bit_depth,
            _ => 24,
        };
        let channels = if self.channels == 1 { 1 } else { 2 };
        let input_gain_db = self.input_gain_db.clamp(-24.0, 24.0);
        let monitor_gain_db = self.monitor_gain_db.clamp(-24.0, 24.0);
        let path_template = {
            let trimmed = self.path_template.trim();
            if trimmed.is_empty() {
                default_recording_path_template()
            } else {
                trimmed.to_string()
            }
        };

        Self {
            source_device,
            capture_mode,
            loopback_device,
            capture_app_id: self.capture_app_id.trim().to_string(),
            capture_app_name: self.capture_app_name.trim().to_string(),
            capture_app_process: self.capture_app_process.trim().to_string(),
            sample_rate,
            bit_depth,
            channels,
            input_gain_db,
            monitor_enabled: self.monitor_enabled,
            monitor_gain_db,
            countdown_sec: self.countdown_sec.clamp(0, 10),
            auto_normalize: self.auto_normalize,
            auto_stop_at_selection_end: self.auto_stop_at_selection_end,
            path_template,
        }
    }
}

fn default_export_sample_rate() -> u32 {
    48_000
}

fn default_export_bit_depth() -> u32 {
    32
}

impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            project_output_dir: None,
            project_file_name: None,
            separated_output_dir: None,
            separated_file_name_pattern: None,
            sample_rate: default_export_sample_rate(),
            bit_depth: default_export_bit_depth(),
            format: None,
            channel_mode: None,
            dither: None,
            mp3_mode: None,
            mp3_bitrate_kbps: None,
            mp3_vbr_quality_index: None,
            mp3_tags: None,
            flac_bit_depth: None,
            flac_compression_level: None,
        }
    }
}

fn default_true() -> bool {
    true
}
fn default_pitch_snap_unit() -> String {
    "semitone".to_string()
}
fn default_pitch_snap_scale() -> String {
    "C".to_string()
}
fn default_grid_size() -> String {
    "1/4".to_string()
}
fn default_primary_time_unit() -> String {
    "barBeats".to_string()
}
fn default_secondary_time_unit() -> String {
    "clock".to_string()
}
fn default_ruler_label_spacing_px() -> u32 {
    110
}
fn default_drag_direction() -> String {
    "y-only".to_string()
}
fn default_draw_drag_direction() -> String {
    "free".to_string()
}

fn default_hifigan_mel_stretch() -> bool {
    true
}

/// 波纹编辑的出厂**方向**：按轨道。
///
/// 【为什么不是"全部轨道"】旧版三值循环里"关闭"的下一个状态就是"按轨道"，用户打开
/// 开关时期待的就是这个最小作用范围；"全部轨道"会一次推动所有轨道，属于需要显式
/// 选择的更大动作，不该是默认。
fn default_ripple_mode() -> String {
    "track".to_string()
}

/// 自动滚屏模式的出厂值：滚动式（与引入翻页式之前的行为逐值一致）。
fn default_auto_scroll_mode() -> String {
    "scroll".to_string()
}

fn default_metronome_gain() -> f64 {
    0.5
}

fn default_metronome_mode() -> String {
    "grid".to_string()
}

fn default_metronome_sound() -> String {
    "click".to_string()
}

fn default_split_transition_mode() -> String {
    "overlap".to_string()
}

fn default_split_transition_duration_sec() -> f64 {
    0.01
}

fn default_split_transition_duration_unit() -> String {
    "seconds".to_string()
}

fn default_split_transition_duration_percent() -> f64 {
    1.0
}

/// 分割过渡“淡化曲线”：新版 REAPER 预设 id；"keep"（默认）= 分割后保留
/// 原 Clip 的淡化曲线类型，不再修改。
fn default_split_transition_curve() -> String {
    "keep".to_string()
}

fn default_split_transition_overlap_crossfade() -> String {
    "auto".to_string()
}

fn default_scale_highlight_mode() -> String {
    "off".to_string()
}

fn default_midi_import_position() -> String {
    "selection".to_string()
}

/// 音高线导出 MIDI 的默认分段模式：智能分段（与弹窗出厂默认一致）。
fn default_pitch_midi_export_segmentation_mode() -> String {
    "auto".to_string()
}

fn default_midi_note_bpm_mode() -> String {
    "midi".to_string()
}

/// 指定 BPM 模式的默认值（与前端输入框初始值一致）。
fn default_midi_specified_bpm() -> Option<f64> {
    Some(120.0)
}

/// 时间轴 MIDI 导入场景（文件菜单 / 拖拽到轨道视图）的默认导入目标。
fn default_midi_import_target_timeline() -> String {
    "pitchRef".to_string()
}

/// 参数编辑器 MIDI 导入场景（编辑器导入按钮 / 拖拽到编辑器内）的默认导入目标。
fn default_midi_import_target_param_editor() -> String {
    "pitchParam".to_string()
}

impl Default for UiSettings {
    fn default() -> Self {
        Self {
            auto_crossfade: true,
            show_all_takes: true,
            split_transition_enabled: true,
            split_transition_mode: default_split_transition_mode(),
            split_transition_duration_unit: default_split_transition_duration_unit(),
            split_transition_duration_sec: default_split_transition_duration_sec(),
            split_transition_duration_percent: default_split_transition_duration_percent(),
            split_transition_curve: default_split_transition_curve(),
            split_transition_overlap_crossfade: default_split_transition_overlap_crossfade(),
            snap_enabled: true,
            grid_size: default_grid_size(),
            timeline_snap: TimelineSnapSettings::default(),
            midi_editor: MidiEditorSettings::default(),
            tempo_map_visible: true,
            primary_time_unit: default_primary_time_unit(),
            secondary_time_unit: default_secondary_time_unit(),
            ruler_label_spacing_px: default_ruler_label_spacing_px(),
            show_playhead_time_in_track_header: true,
            playhead_time_placement: None,
            param_editor_sync_timeline: true,
            param_editor_timeline_click_select_track: true,
            pitch_snap: false,
            pitch_snap_unit: default_pitch_snap_unit(),
            pitch_snap_tolerance_cents: 0,
            pitch_snap_scale: default_pitch_snap_scale(),
            param_blocks_visible: false,
            playhead_zoom: false,
            auto_scroll: false,
            auto_scroll_mode: default_auto_scroll_mode(),
            param_editor_seek_playhead: true,
            show_clipboard_preview: true,
            show_param_value_popup: true,
            show_clip_pitch_overlay: true,
            // 自动改写用户数据的功能默认关（见字段说明）。
            reaper_auto_take_pitch_write: false,
            param_axis_units: std::collections::HashMap::new(),
            param_axis_directions: std::collections::HashMap::new(),
            lock_param_lines: true,
            metronome_enabled: false,
            metronome_gain: default_metronome_gain(),
            metronome_mode: default_metronome_mode(),
            metronome_accent: true,
            metronome_sound: default_metronome_sound(),
            silence_detect_options: SilenceDetectSettings::default(),
            search: SearchSettings::default(),
            command_palette_recent: Vec::new(),
            file_browser: FileBrowserViewSettings::default(),
            file_browser_favorites: Vec::new(),
            folder_import: FolderImportSettings::default(),
            quick_search_auto_normalize: false,
            save_undo_history_by_default: false,
            visible_reference_root_track_ids: Vec::new(),
            default_stretch_algorithm: UserStretchAlgorithm::default(),
            default_hifigan_mel_stretch: default_hifigan_mel_stretch(),
            drag_direction: default_drag_direction(),
            select_drag_direction: default_drag_direction(),
            draw_drag_direction: default_draw_drag_direction(),
            line_vibrato_drag_direction: default_draw_drag_direction(),
            param_editor_tool: None,
            param_editor_selection_mode: None,
            smoothness_percent: 0,
            scale_highlight_mode: default_scale_highlight_mode(),
            custom_scale_presets: Vec::new(),
            vibrato_presets: Vec::new(),
            // None = "还没选过"，由前端回落到出厂默认（直线）。
            active_vibrato_preset_id: None,
            disabled_vibrato_preset_ids: Vec::new(),
            builtin_vibrato_preset_order: Vec::new(),
            ignore_grouping: false,
            ripple_enabled: Some(false),
            ripple_mode: default_ripple_mode(),

            midi_import_position: default_midi_import_position(),
            midi_fill_gaps: false,
            midi_multi_track_merge: true,
            midi_import_bpm_as_project: false,
            midi_note_bpm_mode: default_midi_note_bpm_mode(),
            midi_specified_bpm: default_midi_specified_bpm(),
            midi_close_leading_gap: true,
            midi_import_target_menu: default_midi_import_target_timeline(),
            midi_import_target_drag_drop: default_midi_import_target_timeline(),
            midi_import_target_param_editor: default_midi_import_target_param_editor(),
            midi_import_target_reaper_clipboard: default_midi_import_target_param_editor(),
            midi_import_as_tempo_map: false,
            midi_import_tempo_map_tempo: true,
            midi_import_tempo_map_time_signature: true,
            midi_import_tempo_map_key_signature: false,
            pitch_midi_export_segmentation_mode: default_pitch_midi_export_segmentation_mode(),
            pitch_midi_export_slides_as_pitch_bend: false,
            pitch_midi_export_move_region_to_start: false,
            pitch_midi_export_output_path: None,
            ort_ep: default_ort_ep(),
            ort_device_key: None,
            gpu_device_id: 0,
            auto_background_render: true,
            auto_reload_modified_media: true,
            loop_new_clips: true,
            sync_edits_across_takes: true,
            render_cache: RenderCacheSettings::default(),
            channel_import_policy: ChannelImportPolicy::default(),
            unvoiced_pitch_policy: default_unvoiced_pitch_policy(),
            notebook: serde_json::Value::Null,
            dock: serde_json::Value::Null,
            dock_plugin: serde_json::Value::Null,
            dock_mobile: serde_json::Value::Null,
            plugin_musical_context: PluginMusicalContext::default(),
            mcp: McpSettings::default(),
            pen_input: serde_json::Value::Null,
        }
    }
}

impl UiSettings {
    /// 规范化分割过渡相关设置，避免损坏/越界的持久化值影响编辑行为。
    ///
    /// 【历史命名】本函数早已不只是"分割过渡"：它是**整份 `UiSettings` 的规范化
    /// 总入口**（`get_ui_settings` / `save_ui_settings` / `ui_settings_snapshot`
    /// 三条读路径都调它），波纹模式、时间显示、时间轴吸附与自动滚屏模式都在这里
    /// 收口。新增一个需要"读盘即清洗"的字段时，挂在函数末尾即可，不必去改那 6 个
    /// 调用点；名字保留是因为重命名会把一次纯机械的改动扩散到整个 crate。
    pub fn normalize_split_transition(&mut self) {
        if !["fade", "overlap"].contains(&self.split_transition_mode.as_str()) {
            self.split_transition_mode = default_split_transition_mode();
        }
        if !self.split_transition_duration_sec.is_finite() {
            self.split_transition_duration_sec = default_split_transition_duration_sec();
        } else {
            self.split_transition_duration_sec =
                self.split_transition_duration_sec.clamp(0.001, 10.0);
        }
        if !["seconds", "percent"].contains(&self.split_transition_duration_unit.as_str()) {
            self.split_transition_duration_unit = default_split_transition_duration_unit();
        }
        if !self.split_transition_duration_percent.is_finite() {
            self.split_transition_duration_percent = default_split_transition_duration_percent();
        } else {
            self.split_transition_duration_percent =
                self.split_transition_duration_percent.clamp(0.01, 100.0);
        }
        // 新版预设 id（"keep" + FADE_PRESETS）；旧命名曲线（淡化模型重构前）
        // 在此迁移到等价预设：exponential→lateSlight、logarithmic→convexSlight、
        // sine/scurve→sSlight、linear→linear；其余未知值回退默认 "keep"。
        self.split_transition_curve = match self.split_transition_curve.as_str() {
            "keep" | "linear" | "convexSlight" | "lateSlight" | "convexSharp" | "lateSharp"
            | "sSlight" | "sSharp" => self.split_transition_curve.clone(),
            "exponential" => "lateSlight".to_string(),
            "logarithmic" => "convexSlight".to_string(),
            "sine" | "scurve" => "sSlight".to_string(),
            _ => default_split_transition_curve(),
        };
        if !["auto", "always"].contains(&self.split_transition_overlap_crossfade.as_str()) {
            self.split_transition_overlap_crossfade = default_split_transition_overlap_crossfade();
        }
        self.normalize_time_display();
        self.normalize_playhead_time_placement();
        self.timeline_snap.normalize();
        self.midi_editor.normalize();
        self.normalize_ripple_mode();
        self.normalize_auto_scroll_mode();
        self.normalize_command_palette_recent();
        self.normalize_pitch_midi_export();
    }

    /// 规范化音高线导出 MIDI 的持久化选项。
    ///
    /// 分段模式只接受 `auto` / `legacy`；输出路径去掉首尾空白，空串等同于
    /// 没有记忆。滑音 / 区域开关是布尔值，不需要清洗。
    pub fn normalize_pitch_midi_export(&mut self) {
        if !["auto", "legacy"].contains(&self.pitch_midi_export_segmentation_mode.as_str()) {
            self.pitch_midi_export_segmentation_mode =
                default_pitch_midi_export_segmentation_mode();
        }
        self.pitch_midi_export_output_path = self
            .pitch_midi_export_output_path
            .take()
            .map(|path| path.trim().to_string())
            .filter(|path| !path.is_empty());
    }

    /// 命令带最近使用: 去空、去重、截断。只做纯数据清洗, 不判断命令是否存在 (命令表在前端)。
    fn normalize_command_palette_recent(&mut self) {
        let mut seen = std::collections::HashSet::new();
        self.command_palette_recent
            .retain(|id| !id.is_empty() && seen.insert(id.clone()));
        self.command_palette_recent.truncate(8);
    }

    /// 规范化波纹编辑设置，并把旧版的三值编码迁移成"开关 + 方向"。
    ///
    /// 【迁移规则】
    /// - 没有 `rippleEnabled` 且 `rippleMode` 是 `track` / `all` → 开关为**开**，
    ///   方向照旧（旧编码里这两个值就代表开着）；
    /// - 没有 `rippleEnabled` 且 `rippleMode` 是 `off` / 未知值 → 开关为关，
    ///   方向回到默认；
    /// - 已有 `rippleEnabled` → 开关照旧，方向只做值域清洗（未知值 → 默认方向，
    ///   并把开关落到关 —— 手改坏的配置不该让波纹编辑意外开启）。
    pub fn normalize_ripple_mode(&mut self) {
        let legacy_scope = match self.ripple_mode.as_str() {
            "track" => Some("track"),
            "all" => Some("all"),
            _ => None,
        };
        self.ripple_enabled = Some(match self.ripple_enabled {
            // 没有这一项 = 旧配置：三值编码里的 "off" 就是关闭。
            None => legacy_scope.is_some(),
            Some(enabled) => enabled && legacy_scope.is_some(),
        });
        self.ripple_mode = match legacy_scope {
            Some(scope) => scope.to_string(),
            None => default_ripple_mode(),
        };
    }

    /// 规范化自动滚屏模式，避免损坏 / 未知的持久化值影响跟随行为。
    ///
    /// 前端也有一份归一化（`normalizeAutoScrollMode`）：两处职责不同 —— 这里守住
    /// 磁盘与插件形态，那里守住水合进 Redux 的那一步。任何一侧缺失，脏值都会在
    /// "保存一次再读回来"的往返里活下来。
    pub fn normalize_auto_scroll_mode(&mut self) {
        if !["scroll", "page"].contains(&self.auto_scroll_mode.as_str()) {
            self.auto_scroll_mode = default_auto_scroll_mode();
        }
    }

    /// 规范化播放光标时间读数的放置位置。
    ///
    /// 【为什么非法值置 None 而不是默认值】`None` 是"没有这一项"，前端据此走**旧布尔
    /// 迁移**；把非法值改写成 `"auto"` 会让一份手改坏的配置把老用户的读数从轨道头
    /// 挪到状态栏 —— 脏数据不该改变用户的既有选择。
    pub fn normalize_playhead_time_placement(&mut self) {
        const VALID: [&str; 5] = ["auto", "toolbar", "statusBar", "trackHeader", "hidden"];
        if self
            .playhead_time_placement
            .as_deref()
            .is_some_and(|value| !VALID.contains(&value))
        {
            self.playhead_time_placement = None;
        }
    }

    /// 规范化时间轴时间显示相关设置，避免损坏/越界的持久化值影响界面。
    pub fn normalize_time_display(&mut self) {
        const VALID_UNITS: [&str; 4] = ["barBeats", "barDivisions", "seconds", "clock"];
        if !VALID_UNITS.contains(&self.primary_time_unit.as_str()) {
            self.primary_time_unit = default_primary_time_unit();
        }
        if self.secondary_time_unit != "none"
            && !VALID_UNITS.contains(&self.secondary_time_unit.as_str())
        {
            self.secondary_time_unit = default_secondary_time_unit();
        }
        self.ruler_label_spacing_px = self.ruler_label_spacing_px.clamp(40, 320);
    }
}

#[cfg(test)]
mod tests {
    use super::{acquire_config_file_lock, UiSettings};
    use crate::time_stretch::UserStretchAlgorithm;

    /// **前端 23 个 MIDI 字段必须原样往返。**
    ///
    /// 【为什么钉这一条】这一层是透传存储；字段表两侧不一致时，用户的表现是
    /// "行栈重启就没了"，而没有任何一处日志会说这件事（计划 §0.5：24 个字段里
    /// 有 15 个曾经在每一次保存时被静默丢弃）。
    #[test]
    fn every_frontend_midi_field_survives_a_save_and_load() {
        let payload = serde_json::json!({
            "grid": "1/16",
            "snapEnabled": true,
            "swingEnabled": true,
            "swingPercent": 25.0,
            "noteLength": "1/8",
            "defaultVelocity": 96,
            "defaultChannel": 2,
            "showGhosts": true,
            "followArrangeGrid": false,
            "auditionEnabled": false,
            "auditionWhileEditing": false,
            "followSelection": true,
            "lanes": [{ "id": "lane-1", "heightPx": 96 }],
            "laneVisible": false,
            "scaleSnap": true,
            "highlightTakeDiff": true,
            "noteColorMode": "velocity",
            "noteLabels": "channel",
            "lastAudibleChannels": 5,
            "visibleChannels": 3,
            "previewFollowsChannelFilter": false,
            "snapTargets": { "grid": true, "contentEnd": false, "playhead": true, "note": true },
            "rulerUnit": "barBeats"
        });
        let settings: UiSettings =
            serde_json::from_value(serde_json::json!({ "midiEditor": payload.clone() }))
                .expect("配置必须能读");
        let back = serde_json::to_value(&settings).expect("配置必须能写");
        assert_eq!(back["midiEditor"], payload, "23 个字段必须一个不少地回来");
    }

    /// 前端**明天**加的字段也不能丢（`extra` 兜底）。
    ///
    /// 【为什么这一条比上一条更重要】上一条钉的是"这一次补齐了"；这一条钉的是
    /// "下一次加字段不会重演"。没有它，本轮的修复只是把同一个缺陷推迟一轮。
    #[test]
    fn unknown_midi_fields_are_preserved() {
        let payload = serde_json::json!({ "grid": "1/16", "brandNewField": { "a": 1 } });
        let settings: UiSettings =
            serde_json::from_value(serde_json::json!({ "midiEditor": payload.clone() }))
                .expect("配置必须能读");
        let back = serde_json::to_value(&settings).expect("配置必须能写");
        assert_eq!(
            back["midiEditor"]["brandNewField"],
            serde_json::json!({ "a": 1 })
        );
    }

    /// 没有写过的 `lanes` / `snapTargets` 不许凭空长出一个值。
    ///
    /// 【为什么是"缺席"而不是"默认值"】后端不认识行栈的内部形状，也就没有资格替
    /// 用户决定"默认是哪几条行"。它写一个空数组回来，前端会把它读成"用户把行栈
    /// 清空了"—— 一条没人做过的决定。
    #[test]
    fn absent_midi_shapes_stay_absent() {
        let settings: UiSettings =
            serde_json::from_value(serde_json::json!({ "midiEditor": { "grid": "1/8" } }))
                .expect("配置必须能读");
        let back = serde_json::to_value(&settings).expect("配置必须能写");
        assert!(back["midiEditor"].get("lanes").is_none());
        assert!(back["midiEditor"].get("snapTargets").is_none());
        assert_eq!(back["midiEditor"]["grid"], serde_json::json!("1/8"));
        // 而缺席的布尔 / 数字字段按默认值补齐（它们与前端出厂值一致）。
        assert_eq!(back["midiEditor"]["laneVisible"], serde_json::json!(true));
        assert_eq!(
            back["midiEditor"]["noteColorMode"],
            serde_json::json!("channel")
        );
        assert_eq!(
            back["midiEditor"]["visibleChannels"],
            serde_json::json!(0xffff)
        );
    }

    /// REAPER 导入的 MIDI 默认**作为音高来源**；旧字符串设置单向迁移。
    ///
    /// 【为什么要钉死默认值】它决定"打开一个旧 .rpp"看到的是音高参考线还是
    /// 一段普通 MIDI 内容；默认值一变，所有既有工程的打开效果都会跟着变。
    #[test]
    fn reaper_midi_import_defaults_to_a_pitch_source() {
        let settings: UiSettings =
            serde_json::from_value(serde_json::json!({})).expect("空配置必须能读");
        assert!(settings.timeline_snap.reaper_midi_import_pitch_source());
        assert!(settings
            .timeline_snap
            .legacy_reaper_midi_import_role
            .is_none());

        let explicit: UiSettings = serde_json::from_value(serde_json::json!({
            "timelineSnap": { "reaperMidiImportPitchSource": false }
        }))
        .expect("显式配置必须能读");
        assert!(!explicit.timeline_snap.reaper_midi_import_pitch_source());

        // 旧设置：`"midi_take"` ⇒ 不设来源。
        let mut legacy: UiSettings = serde_json::from_value(serde_json::json!({
            "timelineSnap": { "reaperMidiImportRole": "midi_take" }
        }))
        .expect("旧配置必须能读");
        legacy.timeline_snap.normalize();
        assert!(!legacy.timeline_snap.reaper_midi_import_pitch_source());
        assert!(legacy
            .timeline_snap
            .legacy_reaper_midi_import_role
            .is_none());

        // 旧设置：`"pitch_reference"` / 手改坏的值 ⇒ 是来源（默认值优先）。
        for role in ["pitch_reference", "nonsense"] {
            let mut legacy: UiSettings = serde_json::from_value(serde_json::json!({
                "timelineSnap": { "reaperMidiImportRole": role }
            }))
            .expect("旧配置必须能读");
            legacy.timeline_snap.normalize();
            assert!(
                legacy.timeline_snap.reaper_midi_import_pitch_source(),
                "{role}"
            );
        }

        // 迁移是单向的：落盘不再写旧键。
        let mut migrated: UiSettings = serde_json::from_value(serde_json::json!({
            "timelineSnap": { "reaperMidiImportRole": "midi_take" }
        }))
        .expect("旧配置必须能读");
        migrated.timeline_snap.normalize();
        let written = serde_json::to_value(&migrated).unwrap();
        assert!(written["timelineSnap"]
            .get("reaperMidiImportRole")
            .is_none());
        assert_eq!(
            written["timelineSnap"]["reaperMidiImportPitchSource"],
            serde_json::json!(false)
        );
    }

    /// 新旧配置都必须能反序列化出 `dockPlugin` 键（旧文件里没有它）。
    #[test]
    fn a_config_without_the_plugin_layout_still_loads() {
        let settings: UiSettings =
            serde_json::from_value(serde_json::json!({ "autoCrossfade": false }))
                .expect("旧配置必须能读");
        assert!(settings.dock_plugin.is_null());
    }

    /// 旧配置（出厂时长下限 0.5 s 被序列化进文件、没有 policyVersion）必须被迁移。
    #[test]
    fn legacy_duration_floor_is_migrated_away() {
        let mut s = super::RenderCacheSettings {
            min_clip_secs: 0.5,
            policy_version: 0,
            ..Default::default()
        };
        s.migrate_admission_policy();
        assert_eq!(s.min_clip_secs, 0.0, "旧出厂时长下限必须被清掉");
        assert_eq!(s.policy_version, super::RENDER_CACHE_POLICY_VERSION);
    }

    /// 用户刻意设过的其他时长值不受迁移影响。
    #[test]
    fn migration_leaves_deliberate_values_alone() {
        let mut s = super::RenderCacheSettings {
            min_clip_secs: 2.5,
            policy_version: 0,
            ..Default::default()
        };
        s.migrate_admission_policy();
        assert_eq!(s.min_clip_secs, 2.5, "非旧默认值不得被重置");
    }

    /// 迁移幂等：版本号已推进后不再改动任何值。
    ///
    /// 这是"用户日后显式把时长设回 0.5"能存活的前提 —— 保存会带上版本号，
    /// 因此后续加载不会再把它清掉。
    #[test]
    fn migration_is_idempotent_and_respects_later_choices() {
        let mut s = super::RenderCacheSettings {
            min_clip_secs: 0.5,
            policy_version: 0,
            ..Default::default()
        };
        s.migrate_admission_policy();
        assert_eq!(s.min_clip_secs, 0.0);

        // 用户显式设回 0.5 并保存（版本号随之落盘）。
        s.min_clip_secs = 0.5;
        s.migrate_admission_policy();
        assert_eq!(s.min_clip_secs, 0.5, "已迁移过的配置不得再次被重置");
    }

    /// 存量配置里写着旧出厂容差（0.1%）时抬到新默认（1%）。
    #[test]
    fn legacy_default_tolerance_is_raised_to_the_new_default() {
        let mut p = super::ChannelImportPolicy {
            tolerance: super::LEGACY_DEFAULT_TOLERANCE,
            tolerance_version: 0,
            ..Default::default()
        };
        p.migrate_tolerance();
        assert_eq!(
            p.tolerance,
            crate::stereo_detect::DEFAULT_TOLERANCE,
            "旧默认容差应当被抬到新默认值"
        );
        assert_eq!(p.tolerance_version, super::CHANNEL_TOLERANCE_VERSION);
    }

    /// 用户刻意设过的其他容差不受迁移影响。
    #[test]
    fn tolerance_migration_leaves_deliberate_values_alone() {
        let mut p = super::ChannelImportPolicy {
            tolerance: 0.05,
            tolerance_version: 0,
            ..Default::default()
        };
        p.migrate_tolerance();
        assert_eq!(p.tolerance, 0.05, "非旧默认值不得被改写");
    }

    /// 迁移幂等：版本号推进后不再改动，用户显式设回 0.1% 也能存活。
    #[test]
    fn tolerance_migration_is_idempotent_and_respects_later_choices() {
        let mut p = super::ChannelImportPolicy {
            tolerance: super::LEGACY_DEFAULT_TOLERANCE,
            tolerance_version: 0,
            ..Default::default()
        };
        p.migrate_tolerance();
        assert_eq!(p.tolerance, crate::stereo_detect::DEFAULT_TOLERANCE);

        // 用户显式设回 0.1% 并保存（版本号随之落盘）。
        p.tolerance = super::LEGACY_DEFAULT_TOLERANCE;
        p.migrate_tolerance();
        assert_eq!(
            p.tolerance,
            super::LEGACY_DEFAULT_TOLERANCE,
            "已迁移过的配置不得再次被改写"
        );
    }

    /// 迁移标记必须原样穿过 `normalized()`，否则每次读写都会把它抹掉，
    /// 让"用户显式设回旧值"在下次加载时又被重置。
    #[test]
    fn normalized_preserves_the_tolerance_migration_marker() {
        let p = super::ChannelImportPolicy {
            tolerance: super::LEGACY_DEFAULT_TOLERANCE,
            tolerance_version: super::CHANNEL_TOLERANCE_VERSION,
            ..Default::default()
        };
        assert_eq!(
            p.normalized().tolerance_version,
            super::CHANNEL_TOLERANCE_VERSION
        );
    }

    /// 存量 app_config.json（无迁移标记）在读取边界被抬到新默认值。
    #[test]
    fn legacy_config_file_tolerance_is_migrated_on_load() {
        let ui: super::UiSettings = serde_json::from_value(serde_json::json!({
            "channelImportPolicy": {
                "mode": "smart",
                "windowSec": 0.25,
                "windowCount": 12,
                "tolerance": 0.001,
                "monoTargetMode": 2
            }
        }))
        .expect("legacy ui settings must parse");
        assert_eq!(
            ui.channel_import_policy.tolerance_version, 0,
            "旧配置无标记"
        );
        let mut cfg = super::AppConfig::default();
        cfg.ui = ui;
        // `migrated` 是私有的读取边界钩子，这里直接调策略层的迁移（同一副作用）。
        cfg.ui.channel_import_policy.migrate_tolerance();
        assert_eq!(
            cfg.ui.channel_import_policy.tolerance,
            crate::stereo_detect::DEFAULT_TOLERANCE,
            "旧配置里的 0.001 必须被抬到 1%"
        );
    }

    /// 出厂默认本身就是"不设时长下限"。
    #[test]
    fn factory_default_has_no_duration_floor() {
        let s = super::RenderCacheSettings::default();
        assert_eq!(s.min_clip_secs, 0.0);
        assert_eq!(s.min_entry_kb, 4);
        assert_eq!(s.min_entry_bytes(), 4 * 1024);
    }

    /// 端到端迁移：真实旧配置文件（`minClipSecs: 0.5`、无 `policyVersion`、
    /// 无 `minEntryKb`）经 serde 默认值 + 读取边界迁移后，必须落到
    /// "不设时长下限、字节下限 4 KB"。
    ///
    /// 这条测试覆盖的是**反序列化路径**，而不是手工构造的结构体 —— 迁移逻辑
    /// 之所以放在 `load_config`，正是因为 serde 默认值与迁移必须协同工作，
    /// 只测结构体测不出这一层。
    #[test]
    fn legacy_config_file_migrates_on_load() {
        let dir = std::env::temp_dir().join(format!(
            "hifishifter_config_migration_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        std::fs::write(
            dir.join("app_config.json"),
            r#"{"ui":{"renderCache":{"enabled":true,"minClipSecs":0.5}}}"#,
        )
        .expect("write legacy config");

        let ui = super::load_ui_settings(&dir);
        assert_eq!(
            ui.render_cache.min_clip_secs, 0.0,
            "旧出厂时长下限必须被迁移掉"
        );
        assert_eq!(ui.render_cache.min_entry_kb, 4, "缺失的字节下限取出厂值");
        assert_eq!(
            ui.render_cache.policy_version,
            super::RENDER_CACHE_POLICY_VERSION
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn channel_import_policy_default_is_smart() {
        let p = super::ChannelImportPolicy::default();
        assert_eq!(p.mode, "smart");
        assert!(p.is_smart());
        assert!(!p.is_off());
        assert_eq!(p.mono_target_mode, 2);
        assert_eq!(
            p.tolerance,
            crate::stereo_detect::DEFAULT_TOLERANCE,
            "默认容差取判定模块的默认值（满幅 1%）"
        );
    }

    #[test]
    fn channel_import_policy_normalizes_out_of_range_values() {
        let p = super::ChannelImportPolicy {
            mode: "bogus".into(),
            window_sec: 999.0,
            window_count: 99_999,
            tolerance: 5.0,
            mono_target_mode: 7,
            ..Default::default()
        };
        let n = p.normalized();
        assert_eq!(n.mode, "smart", "非法枚举回落默认");
        assert!(n.window_sec <= 5.0 && n.window_sec >= 0.05);
        assert_eq!(n.window_count, 256);
        assert!(n.tolerance <= 1.0);
        assert_eq!(n.mono_target_mode, 2, "7 不在 {{2,3,4}} → 回落 2");
    }

    #[test]
    fn channel_import_policy_keeps_valid_values() {
        let p = super::ChannelImportPolicy {
            mode: "alwaysMono".into(),
            window_sec: 1.0,
            window_count: 4,
            tolerance: 1e-4,
            mono_target_mode: 3,
            ..Default::default()
        };
        let n = p.normalized();
        assert_eq!(n.mode, "alwaysMono");
        assert_eq!(n.window_sec, 1.0);
        assert_eq!(n.window_count, 4);
        assert_eq!(n.mono_target_mode, 3);
        assert_eq!(n.tolerance, 1e-4);
    }

    #[test]
    fn channel_import_policy_handles_non_finite_numbers() {
        let p = super::ChannelImportPolicy {
            window_sec: f64::NAN,
            tolerance: f32::NAN,
            ..Default::default()
        };
        let n = p.normalized();
        assert_eq!(n.window_sec, 0.25);
        assert_eq!(n.tolerance, crate::stereo_detect::DEFAULT_TOLERANCE);
    }

    #[test]
    fn channel_import_policy_detect_options_mirror_policy() {
        let p = super::ChannelImportPolicy {
            window_sec: 0.5,
            window_count: 3,
            tolerance: 1e-5,
            ..Default::default()
        };
        let o = p.detect_options();
        assert_eq!(o.window_sec, 0.5);
        assert_eq!(o.window_count, 3);
        assert_eq!(o.tolerance, 1e-5);
    }

    #[test]
    fn explicit_scan_always_detects_regardless_of_the_import_mode() {
        // 回归：显式命令（右键"扫描假立体声并转换"）曾经直接套用导入策略的
        // mode —— `off` 让它静默变成空操作，`alwaysMono` 让它无差别折叠
        // 真立体声。两者都与"扫描假立体声"这个命令名不符。
        for mode in ["off", "alwaysMono", "smart"] {
            let policy = super::ChannelImportPolicy {
                mode: mode.into(),
                mono_target_mode: 3,
                tolerance: 1e-2,
                ..Default::default()
            }
            .normalized();
            let scan = policy.for_explicit_scan();
            assert!(scan.is_smart(), "{mode}: 显式扫描必须按检测语义执行");
            assert!(!scan.is_off());
            // 用户的偏好参数原样保留：只换判定语义，不动窗口/容差/目标模式。
            assert_eq!(scan.mono_target_mode, 3, "{mode}: 目标模式必须保留");
            assert_eq!(scan.tolerance, 1e-2, "{mode}: 容差必须保留");
        }
    }

    /// 未识别帧填充策略：缺省 `bridge`、宽松解析、`set` 之后 `get` 立刻反映。
    #[test]
    fn unvoiced_pitch_policy_defaults_and_parses_loosely() {
        let _guard = super::channel_policy_test_guard();
        let original = super::unvoiced_pitch_policy();
        assert_eq!(
            super::default_unvoiced_pitch_policy(),
            "bridge",
            "缺省档位必须是 bridge（唯一被论证过的折中）"
        );
        for (text, expected) in [
            ("zero", crate::pitch_bridge::UnvoicedFill::Zero),
            ("HOLD", crate::pitch_bridge::UnvoicedFill::Hold),
            (" dry ", crate::pitch_bridge::UnvoicedFill::Dry),
            ("bridge", crate::pitch_bridge::UnvoicedFill::Bridge),
            // 手改配置写错一个字母不该让整份设置加载失败，也不该静默换到别的档。
            ("brodge", crate::pitch_bridge::UnvoicedFill::Bridge),
            ("", crate::pitch_bridge::UnvoicedFill::Bridge),
        ] {
            super::set_unvoiced_pitch_policy(text);
            assert_eq!(
                super::unvoiced_pitch_policy(),
                expected,
                "配置值 {text:?} 解析错"
            );
        }
        super::set_unvoiced_pitch_policy(original.as_name());
    }

    /// 旧配置（没有这个键）必须落到 `bridge`，而不是空串或 `zero`。
    ///
    /// 【为什么这条比看起来重要】`zero` 是"今天的行为"，把它当缺省会让升级后的
    /// 用户一个字节的变化都看不到 —— 功能等于没上线；而空串会让 `from_name` 之外
    /// 的所有读取点拿到一个不存在的档位。
    #[test]
    fn a_config_without_the_unvoiced_policy_key_defaults_to_bridge() {
        let settings: super::UiSettings = serde_json::from_str("{}").expect("deserialize");
        assert_eq!(settings.unvoiced_pitch_policy, "bridge");
        assert_eq!(
            settings.unvoiced_pitch_policy,
            super::UiSettings::default().unvoiced_pitch_policy,
            "serde 缺省与 Default 必须一致"
        );
    }

    #[test]
    fn process_level_policy_round_trips_and_normalizes() {
        let _guard = super::channel_policy_test_guard();
        let original = super::channel_import_policy();
        super::set_channel_import_policy(&super::ChannelImportPolicy {
            mode: "off".into(),
            window_sec: 12345.0,
            ..Default::default()
        });
        let read = super::channel_import_policy();
        assert_eq!(read.mode, "off");
        assert!(read.window_sec <= 5.0, "写入时即规范化");
        // 还原，避免影响同进程其它测试。
        super::set_channel_import_policy(&original);
    }

    #[test]
    fn search_settings_default_to_smart_and_all_translit_on() {
        let settings = UiSettings::default();
        assert!(settings.search.translit);
        assert_eq!(settings.search.mode, "smart");
        assert!(settings.search.heteronym);
        assert!(settings.search.japanese_long_vowel);
        assert!(settings.search.korean_choseong);
        assert!(!settings.search.show_match_reason);
    }

    #[test]
    fn search_settings_round_trip_and_tolerate_partial_json() {
        // 前端总是发全量，但旧配置里没有这一项 —— 缺省必须补成默认值而不是报错
        // （报错会让整份 UiSettings 回退成默认，用户的其他设置一起被清掉）。
        let settings: UiSettings = serde_json::from_value(serde_json::json!({
            "search": { "mode": "fuzzy", "koreanChoseong": false }
        }))
        .expect("partial search settings must deserialize");
        assert_eq!(settings.search.mode, "fuzzy");
        assert!(!settings.search.korean_choseong);
        // 未发送的子键取默认。
        assert!(settings.search.translit);
        assert!(settings.search.heteronym);

        // 回写后仍能读回（`save_ui_settings` 是读-改-写整个结构）。
        let encoded = serde_json::to_value(&settings).expect("serialize");
        assert_eq!(encoded["search"]["mode"], serde_json::json!("fuzzy"));
    }

    #[test]
    fn ui_settings_defaults_to_signalsmith_and_hifigan_mel_stretch_on() {
        let settings = UiSettings::default();
        assert_eq!(
            settings.default_stretch_algorithm,
            UserStretchAlgorithm::Signalsmith
        );
        assert!(settings.default_hifigan_mel_stretch);
        assert!(settings.sync_edits_across_takes);
        assert!(settings.split_transition_enabled);
        assert_eq!(settings.split_transition_mode, "overlap");
        assert_eq!(settings.split_transition_duration_unit, "seconds");
        assert!((settings.split_transition_duration_sec - 0.01).abs() < 1e-12);
        assert!((settings.split_transition_duration_percent - 1.0).abs() < 1e-12);
        assert_eq!(settings.split_transition_curve, "keep");
        assert_eq!(settings.split_transition_overlap_crossfade, "auto");
    }

    #[test]
    fn pitch_midi_export_preferences_default_and_round_trip() {
        let defaults = UiSettings::default();
        assert_eq!(defaults.pitch_midi_export_segmentation_mode, "auto");
        assert!(!defaults.pitch_midi_export_slides_as_pitch_bend);
        assert!(!defaults.pitch_midi_export_move_region_to_start);
        assert!(defaults.pitch_midi_export_output_path.is_none());

        // 旧配置没有这些字段时必须补默认，不能把整份 UiSettings 读坏。
        let legacy: UiSettings = serde_json::from_value(serde_json::json!({
            "autoCrossfade": true
        }))
        .expect("旧配置必须能读");
        assert_eq!(legacy.pitch_midi_export_segmentation_mode, "auto");
        assert!(!legacy.pitch_midi_export_slides_as_pitch_bend);
        assert!(!legacy.pitch_midi_export_move_region_to_start);
        assert!(legacy.pitch_midi_export_output_path.is_none());

        let parsed: UiSettings = serde_json::from_value(serde_json::json!({
            "pitchMidiExportSegmentationMode": "legacy",
            "pitchMidiExportSlidesAsPitchBend": true,
            "pitchMidiExportMoveRegionToStart": true,
            "pitchMidiExportOutputPath": "  /tmp/take.mid  "
        }))
        .expect("音高导出偏好必须能读");
        let mut parsed = parsed;
        parsed.normalize_pitch_midi_export();
        assert_eq!(parsed.pitch_midi_export_segmentation_mode, "legacy");
        assert!(parsed.pitch_midi_export_slides_as_pitch_bend);
        assert!(parsed.pitch_midi_export_move_region_to_start);
        assert_eq!(
            parsed.pitch_midi_export_output_path.as_deref(),
            Some("/tmp/take.mid")
        );

        let encoded = serde_json::to_value(&parsed).expect("serialize");
        assert_eq!(
            encoded["pitchMidiExportSegmentationMode"],
            serde_json::json!("legacy")
        );
        assert_eq!(
            encoded["pitchMidiExportSlidesAsPitchBend"],
            serde_json::json!(true)
        );
        assert_eq!(
            encoded["pitchMidiExportMoveRegionToStart"],
            serde_json::json!(true)
        );
        assert_eq!(
            encoded["pitchMidiExportOutputPath"],
            serde_json::json!("/tmp/take.mid")
        );

        let mut bogus = UiSettings {
            pitch_midi_export_segmentation_mode: "weird".to_string(),
            pitch_midi_export_output_path: Some("   ".to_string()),
            ..UiSettings::default()
        };
        bogus.normalize_pitch_midi_export();
        assert_eq!(bogus.pitch_midi_export_segmentation_mode, "auto");
        assert!(bogus.pitch_midi_export_output_path.is_none());
    }

    #[test]
    fn ui_settings_normalizes_split_transition_values() {
        let mut settings = UiSettings {
            split_transition_mode: "bogus".to_string(),
            split_transition_duration_unit: "frames".to_string(),
            split_transition_duration_sec: 9999.0,
            split_transition_duration_percent: 999.0,
            split_transition_curve: "nope".to_string(),
            split_transition_overlap_crossfade: "sometimes".to_string(),
            ..UiSettings::default()
        };
        settings.normalize_split_transition();
        assert_eq!(settings.split_transition_mode, "overlap");
        assert_eq!(settings.split_transition_duration_unit, "seconds");
        assert!((settings.split_transition_duration_sec - 10.0).abs() < 1e-12);
        assert!((settings.split_transition_duration_percent - 100.0).abs() < 1e-12);
        assert_eq!(settings.split_transition_curve, "keep");
        assert_eq!(settings.split_transition_overlap_crossfade, "auto");
    }

    #[test]
    fn ui_settings_migrates_legacy_split_transition_curve_names() {
        // 旧命名曲线（淡化模型重构前）→ 新版预设 id；未知值回退 "keep"。
        let migrate = |curve: &str| {
            let mut settings = UiSettings {
                split_transition_curve: curve.to_string(),
                ..UiSettings::default()
            };
            settings.normalize_split_transition();
            settings.split_transition_curve
        };
        assert_eq!(migrate("keep"), "keep");
        assert_eq!(migrate("linear"), "linear");
        assert_eq!(migrate("lateSharp"), "lateSharp");
        assert_eq!(migrate("sine"), "sSlight");
        assert_eq!(migrate("scurve"), "sSlight");
        assert_eq!(migrate("exponential"), "lateSlight");
        assert_eq!(migrate("logarithmic"), "convexSlight");
        assert_eq!(migrate("bogus"), "keep");
    }

    /// **放置策略的脏值必须回到"没有这一项"，而不是被改写成默认值。**
    ///
    /// 【为什么这条重要】`None` 是"旧配置"，前端据此按旧布尔迁移（轨道头 / 自动）；
    /// 把非法值改写成 `"auto"` 会让一份手改坏的配置把老用户的读数从轨道头悄悄挪到
    /// 状态栏 —— 脏数据不该改变用户的既有选择。
    #[test]
    fn ui_settings_rejects_an_unknown_playhead_time_placement() {
        let legacy: UiSettings =
            serde_json::from_value(serde_json::json!({ "autoCrossfade": true }))
                .expect("旧配置必须能读");
        assert_eq!(
            legacy.playhead_time_placement, None,
            "缺字段必须读成 None（= 交给前端按旧布尔迁移）"
        );

        let mut bogus = UiSettings {
            playhead_time_placement: Some("somewhere".to_string()),
            ..UiSettings::default()
        };
        bogus.normalize_split_transition();
        assert_eq!(bogus.playhead_time_placement, None, "非法值必须置 None");

        for valid in ["auto", "toolbar", "statusBar", "trackHeader", "hidden"] {
            let mut settings = UiSettings {
                playhead_time_placement: Some(valid.to_string()),
                ..UiSettings::default()
            };
            settings.normalize_split_transition();
            assert_eq!(settings.playhead_time_placement.as_deref(), Some(valid));
        }
    }

    #[test]
    fn ui_settings_normalizes_auto_scroll_mode() {
        let settings = UiSettings::default();
        assert_eq!(settings.auto_scroll_mode, "scroll");

        let mut bogus = UiSettings {
            auto_scroll_mode: "teleport".to_string(),
            ..UiSettings::default()
        };
        bogus.normalize_auto_scroll_mode();
        assert_eq!(bogus.auto_scroll_mode, "scroll");

        let mut page = UiSettings {
            auto_scroll_mode: "page".to_string(),
            ..UiSettings::default()
        };
        page.normalize_auto_scroll_mode();
        assert_eq!(page.auto_scroll_mode, "page");
    }

    /// 旧配置（没有 autoScrollMode）必须能读；新值必须能原样回写。
    #[test]
    fn auto_scroll_mode_round_trips_and_tolerates_missing() {
        let legacy: UiSettings = serde_json::from_value(serde_json::json!({ "autoScroll": true }))
            .expect("旧配置必须能读");
        assert_eq!(legacy.auto_scroll_mode, "scroll");
        assert!(legacy.auto_scroll);

        let page: UiSettings =
            serde_json::from_value(serde_json::json!({ "autoScrollMode": "page" }))
                .expect("新字段必须能读");
        assert_eq!(page.auto_scroll_mode, "page");

        let encoded = serde_json::to_value(&page).expect("serialize");
        assert_eq!(encoded["autoScrollMode"], serde_json::json!("page"));
    }

    #[test]
    fn ui_settings_normalizes_ripple_mode() {
        let settings = UiSettings::default();
        assert_eq!(settings.ripple_enabled, Some(false));
        assert_eq!(settings.ripple_mode, "track");

        // 未知方向：方向回默认，开关落到关（手改坏的配置不该让波纹编辑意外开启）。
        let mut bogus = UiSettings {
            ripple_mode: "sideways".to_string(),
            ripple_enabled: Some(true),
            ..UiSettings::default()
        };
        bogus.normalize_ripple_mode();
        assert_eq!(bogus.ripple_enabled, Some(false));
        assert_eq!(bogus.ripple_mode, "track");

        // 合法方向原样保留，开关照旧。
        let mut all_mode = UiSettings {
            ripple_mode: "all".to_string(),
            ripple_enabled: Some(true),
            ..UiSettings::default()
        };
        all_mode.normalize_ripple_mode();
        assert_eq!(all_mode.ripple_enabled, Some(true));
        assert_eq!(all_mode.ripple_mode, "all");
    }

    /// 旧配置（只有一个三值 `rippleMode`）必须被迁移成"开关 + 方向"，
    /// 且**不能**把用户的"开着"读成"关着"。
    #[test]
    fn legacy_ripple_mode_migrates_to_enabled_plus_scope() {
        let migrate = |value: &str| {
            let mut settings: UiSettings =
                serde_json::from_value(serde_json::json!({ "rippleMode": value }))
                    .expect("旧配置必须能读");
            assert!(
                settings.ripple_enabled.is_none(),
                "旧配置里不该有 rippleEnabled"
            );
            settings.normalize_ripple_mode();
            (settings.ripple_enabled, settings.ripple_mode)
        };
        assert_eq!(migrate("off"), (Some(false), "track".to_string()));
        assert_eq!(migrate("track"), (Some(true), "track".to_string()));
        assert_eq!(migrate("all"), (Some(true), "all".to_string()));
        // 手改坏的值：关掉，方向回默认。
        assert_eq!(migrate("sideways"), (Some(false), "track".to_string()));
    }

    /// 新配置：关闭时仍要记住方向（重启后打开开关不该被重置成"按轨道"）。
    #[test]
    fn new_ripple_settings_keep_scope_while_disabled() {
        let mut settings: UiSettings = serde_json::from_value(
            serde_json::json!({ "rippleEnabled": false, "rippleMode": "all" }),
        )
        .expect("新配置必须能读");
        settings.normalize_ripple_mode();
        assert_eq!(settings.ripple_enabled, Some(false));
        assert_eq!(settings.ripple_mode, "all");

        // 回写时 rippleEnabled 必须是布尔值而不是 null。
        let encoded = serde_json::to_value(&settings).expect("serialize");
        assert_eq!(encoded["rippleEnabled"], serde_json::json!(false));
        assert_eq!(encoded["rippleMode"], serde_json::json!("all"));
    }

    // ── 窗口状态：清洗 / 合并 / 显示器交集校验 ────────────────────────────────

    use super::{
        centered_position, clamp_size_to_bounds, load_window_state, merge_window_state,
        overlap_size, sanitize_window_state, save_window_state, PhysicalRect, WindowState,
        MIN_VISIBLE_OVERLAP_H, MIN_VISIBLE_OVERLAP_W,
    };

    #[test]
    fn sanitize_window_state_rejects_degenerate_sizes() {
        // 历史版本最小化时落盘的 width=0.0 必须被清洗
        let ws = WindowState {
            x: Some(100),
            y: Some(100),
            width: Some(0.0),
            height: Some(-5.0),
            maximized: Some(false),
            fullscreen: Some(false),
        };
        let clean = sanitize_window_state(ws);
        assert_eq!(clean.width, None);
        assert_eq!(clean.height, None);
        assert_eq!(clean.x, Some(100));
        assert_eq!(clean.y, Some(100));

        let bad = WindowState {
            width: Some(f64::NAN),
            height: Some(100_000_000.0),
            ..WindowState::default()
        };
        let clean = sanitize_window_state(bad);
        assert_eq!(clean.width, None);
        assert_eq!(clean.height, None);

        let ok = WindowState {
            width: Some(1280.0),
            height: Some(800.0),
            ..WindowState::default()
        };
        let clean = sanitize_window_state(ok);
        assert_eq!(clean.width, Some(1280.0));
        assert_eq!(clean.height, Some(800.0));
    }

    #[test]
    fn sanitize_window_state_coordinate_rules() {
        // 多显示器布局下 -25600 是合法坐标（左侧副屏），不得被阈值误杀 ——
        // 是否在已连接显示器内由恢复侧交集校验负责
        let ws = WindowState {
            x: Some(-25600),
            y: Some(-25600),
            ..WindowState::default()
        };
        let clean = sanitize_window_state(ws);
        assert_eq!(clean.x, Some(-25600));
        assert_eq!(clean.y, Some(-25600));

        // Windows 最小化停泊哨兵（物理 -32000 经低倍缩放换算后仍 ≤ -32000
        // 的原始值）与超界坐标必须拒绝
        let ws = WindowState {
            x: Some(-32000),
            y: Some(-32000),
            ..WindowState::default()
        };
        let clean = sanitize_window_state(ws);
        assert_eq!(clean.x, None);
        assert_eq!(clean.y, None);

        let ws = WindowState {
            x: Some(5_000_000),
            y: Some(-5_000_000),
            ..WindowState::default()
        };
        let clean = sanitize_window_state(ws);
        assert_eq!(clean.x, None);
        assert_eq!(clean.y, None);
    }

    #[test]
    fn merge_window_state_keeps_last_good_geometry_when_capture_unavailable() {
        // 最小化/最大化/全屏/隐藏关闭时几何捕获不到（全 None）→ 保留上一次好值
        let prev = WindowState {
            x: Some(100),
            y: Some(200),
            width: Some(1280.0),
            height: Some(800.0),
            maximized: Some(false),
            fullscreen: Some(false),
        };
        let incoming = WindowState {
            maximized: Some(true),
            ..WindowState::default()
        };
        let merged = merge_window_state(prev, incoming);
        assert_eq!(merged.x, Some(100));
        assert_eq!(merged.y, Some(200));
        assert_eq!(merged.width, Some(1280.0));
        assert_eq!(merged.height, Some(800.0));
        assert_eq!(merged.maximized, Some(true));
    }

    #[test]
    fn merge_window_state_self_heals_poisoned_geometry() {
        // 历史污染文件（width=0.0）在下一次保存时被清洗掉
        let prev = WindowState {
            x: Some(-25600),
            y: Some(-25600),
            width: Some(0.0),
            height: Some(0.0),
            maximized: Some(false),
            fullscreen: Some(false),
        };
        let incoming = WindowState {
            maximized: Some(false),
            ..WindowState::default()
        };
        let merged = merge_window_state(prev, incoming);
        assert_eq!(merged.width, None);
        assert_eq!(merged.height, None);
        // 坐标在合法值域内保留（屏幕外与否交给恢复侧交集校验）
        assert_eq!(merged.x, Some(-25600));
        assert_eq!(merged.y, Some(-25600));
    }

    #[test]
    fn overlap_and_fallback_geometry_helpers() {
        let monitor = PhysicalRect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        // 最小化停泊矩形与显示器不相交
        let parked = PhysicalRect {
            x: -32000.0,
            y: -32000.0,
            width: 1280.0,
            height: 800.0,
        };
        assert_eq!(overlap_size(&parked, &monitor), (0.0, 0.0));

        // 部分可见但低于阈值 → 判定屏幕外
        let barely = PhysicalRect {
            x: monitor.width - 100.0,
            y: 0.0,
            width: 1280.0,
            height: 800.0,
        };
        let (ow, oh) = overlap_size(&barely, &monitor);
        assert_eq!((ow, oh), (100.0, 800.0));
        assert!(ow < MIN_VISIBLE_OVERLAP_W || oh < MIN_VISIBLE_OVERLAP_H);

        // 完整在屏内
        let inside = PhysicalRect {
            x: 10.0,
            y: 10.0,
            width: 800.0,
            height: 600.0,
        };
        assert_eq!(overlap_size(&inside, &monitor), (800.0, 600.0));

        // 尺寸钳制与居中回退
        assert_eq!(
            clamp_size_to_bounds(4000.0, 3000.0, &monitor),
            (1920.0, 1080.0)
        );
        assert_eq!(centered_position((800.0, 600.0), &monitor), (560, 240));
        // 窗口大于显示器时贴左上角
        assert_eq!(centered_position((3840.0, 2160.0), &monitor), (0, 0));
    }

    /// 文件锁必须真正互斥：持有者未释放前，另一把句柄（同进程内开的第二个
    /// fd 也一样 —— flock/LockFileEx 都按打开描述计锁）拿不到锁。这是"两个
    /// 进程不会插进彼此的读-改-写"的可测替身。
    #[test]
    fn config_file_lock_is_actually_exclusive() {
        let dir = std::env::temp_dir().join(format!(
            "hifishifter_cfg_lock_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp config dir");

        let held = acquire_config_file_lock(&dir).expect("first acquire");
        let second = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("app_config.json.lock"))
            .expect("second open");
        assert!(
            second.try_lock().is_err(),
            "second handle must not acquire while the first is held"
        );
        drop(held);
        let reacquired = acquire_config_file_lock(&dir).expect("re-acquire after release");
        drop(reacquired);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn save_window_state_round_trip_merges_and_self_heals() {
        let dir = std::env::temp_dir().join(format!(
            "hifishifter_cfg_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp config dir");

        // 正常保存 → 读回一致
        save_window_state(
            &dir,
            &WindowState {
                x: Some(120),
                y: Some(48),
                width: Some(1440.0),
                height: Some(900.0),
                maximized: Some(false),
                fullscreen: Some(false),
            },
        );
        let ws = load_window_state(&dir);
        assert_eq!(ws.x, Some(120));
        assert_eq!(ws.y, Some(48));
        assert_eq!(ws.width, Some(1440.0));
        assert_eq!(ws.height, Some(900.0));

        // 模拟历史污染文件（0.0 尺寸 / 停泊坐标）直接落盘
        let poisoned = r#"{"window":{"x":-25600,"y":-25600,"width":0.0,"height":0.0,"maximized":false,"fullscreen":false}}"#;
        std::fs::write(dir.join("app_config.json"), poisoned).expect("write poisoned config");

        // 最小化关闭：几何捕获不到（全 None）→ 合并保留污染几何 → 清洗尺寸
        save_window_state(
            &dir,
            &WindowState {
                maximized: Some(true),
                ..WindowState::default()
            },
        );
        let ws = load_window_state(&dir);
        assert_eq!(ws.width, None);
        assert_eq!(ws.height, None);
        assert_eq!(ws.x, Some(-25600));
        assert_eq!(ws.y, Some(-25600));
        assert_eq!(ws.maximized, Some(true));

        // 恢复正常关闭 → 几何被新值覆盖
        save_window_state(
            &dir,
            &WindowState {
                x: Some(10),
                y: Some(20),
                width: Some(1280.0),
                height: Some(720.0),
                maximized: Some(false),
                fullscreen: Some(false),
            },
        );
        let ws = load_window_state(&dir);
        assert_eq!((ws.x, ws.y), (Some(10), Some(20)));
        assert_eq!((ws.width, ws.height), (Some(1280.0), Some(720.0)));

        let _ = std::fs::remove_dir_all(&dir);
    }

    // ── 前端偏好 ────────────────────────────────────────────────────────

    /// 每个测试用独立临时目录：这些函数真的落盘，共用目录会让并行测试互相踩。
    fn prefs_scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("hfs-prefs-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    /// 并发的读-改-写不得互相丢更新。
    ///
    /// 【为什么这是回归测试】每个 `save_*` 都是"读整份 → 改一个字段 → 整体写回"。没有
    /// 串行化时，两个调用者交错会让后写的那份覆盖先写的改动（Tauri 命令跑在线程池上，
    /// 同进程内就能并发）。这里两个线程各写**不同**的键：锁失效时几乎必然丢掉一边。
    #[test]
    fn concurrent_preference_writes_do_not_lose_updates() {
        let dir = prefs_scratch("concurrent");
        std::thread::scope(|scope| {
            let a = dir.clone();
            scope.spawn(move || {
                for _ in 0..200 {
                    let mut patch = std::collections::BTreeMap::new();
                    patch.insert("hifishifter.a".to_string(), "1".to_string());
                    super::save_frontend_prefs(&a, &patch);
                }
            });
            let b = dir.clone();
            scope.spawn(move || {
                for _ in 0..200 {
                    let mut patch = std::collections::BTreeMap::new();
                    patch.insert("hifishifter.b".to_string(), "2".to_string());
                    super::save_frontend_prefs(&b, &patch);
                }
            });
        });
        let prefs = super::load_frontend_prefs(&dir);
        assert_eq!(prefs.get("hifishifter.a").map(String::as_str), Some("1"));
        assert_eq!(prefs.get("hifishifter.b").map(String::as_str), Some("2"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 写入的前端偏好必须能原样读回（这就是"设置持久化"的最小契约）。
    #[test]
    fn frontend_prefs_round_trip() {
        let dir = prefs_scratch("round-trip");
        let mut patch = std::collections::BTreeMap::new();
        patch.insert("hifishifter.locale".to_string(), "ja-JP".to_string());
        patch.insert(
            "hifishifter.keybindings".to_string(),
            "{\"a\":1}".to_string(),
        );

        let saved = super::save_frontend_prefs(&dir, &patch);
        assert_eq!(
            saved.get("hifishifter.locale").map(String::as_str),
            Some("ja-JP")
        );

        // 重新读盘（模拟宿主重启）：值必须还在。
        let loaded = super::load_frontend_prefs(&dir);
        assert_eq!(loaded, saved, "重启后前端偏好丢失");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 部分保存只覆盖给出的键 —— 前端一次只发变更项，抹掉其余等于"改一个设置丢一批"。
    #[test]
    fn frontend_prefs_patch_keeps_untouched_keys() {
        let dir = prefs_scratch("patch");
        let mut first = std::collections::BTreeMap::new();
        first.insert("hifishifter.locale".to_string(), "ko-KR".to_string());
        first.insert("hifishifter.pxPerSec".to_string(), "120".to_string());
        super::save_frontend_prefs(&dir, &first);

        let mut second = std::collections::BTreeMap::new();
        second.insert("hifishifter.pxPerSec".to_string(), "240".to_string());
        super::save_frontend_prefs(&dir, &second);

        let loaded = super::load_frontend_prefs(&dir);
        assert_eq!(
            loaded.get("hifishifter.pxPerSec").map(String::as_str),
            Some("240")
        );
        assert_eq!(
            loaded.get("hifishifter.locale").map(String::as_str),
            Some("ko-KR"),
            "未参与本次保存的键不得丢失"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 删除键后读不回来（"重置为默认"的落点）。
    #[test]
    fn frontend_prefs_delete_removes_only_the_named_keys() {
        let dir = prefs_scratch("delete");
        let mut patch = std::collections::BTreeMap::new();
        patch.insert("hifishifter.appearance".to_string(), "dark".to_string());
        patch.insert("hifishifter.customThemes".to_string(), "[]".to_string());
        super::save_frontend_prefs(&dir, &patch);

        let after = super::delete_frontend_prefs(&dir, &["hifishifter.appearance".to_string()]);
        assert!(!after.contains_key("hifishifter.appearance"));
        assert!(
            after.contains_key("hifishifter.customThemes"),
            "只该删指定的键"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 前端偏好与 UI 设置互不干扰：写偏好不能重置 UI 设置，反之亦然。
    ///
    /// 【为什么单独钉这一条】两者共用一个文件。若偏好写走"整体替换"，用户每改一次
    /// 缩放就会把整套 UI 设置打回默认 —— 而症状是"设置偶尔丢失"，极难复现。
    #[test]
    fn frontend_prefs_and_ui_settings_do_not_clobber_each_other() {
        let dir = prefs_scratch("no-clobber");
        let mut ui = super::load_ui_settings(&dir);
        ui.auto_crossfade = true;
        ui.ruler_label_spacing_px = 123;
        super::save_ui_settings(&dir, &ui);

        let mut patch = std::collections::BTreeMap::new();
        patch.insert("hifishifter.locale".to_string(), "zh-TW".to_string());
        super::save_frontend_prefs(&dir, &patch);

        let ui_after = super::load_ui_settings(&dir);
        assert!(ui_after.auto_crossfade, "写偏好不得重置 UI 设置");
        assert_eq!(ui_after.ruler_label_spacing_px, 123);
        assert_eq!(
            super::load_frontend_prefs(&dir)
                .get("hifishifter.locale")
                .map(String::as_str),
            Some("zh-TW")
        );

        // 反向：再写一次 UI 设置，偏好必须还在。
        let mut ui2 = super::load_ui_settings(&dir);
        ui2.auto_crossfade = false;
        super::save_ui_settings(&dir, &ui2);
        assert_eq!(
            super::load_frontend_prefs(&dir)
                .get("hifishifter.locale")
                .map(String::as_str),
            Some("zh-TW"),
            "写 UI 设置不得丢掉前端偏好"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 原子替换必须真的覆盖已存在的目标文件（Windows 上 `rename` 做不到，
    /// 而"先删再改名"会留下一个目标文件不存在的窗口）。
    #[test]
    fn atomic_replace_overwrites_an_existing_file() {
        let dir = prefs_scratch("atomic");
        let target = dir.join("app_config.json");
        let tmp = dir.join("app_config.json.tmp");
        std::fs::write(&target, b"old").unwrap();
        std::fs::write(&tmp, b"new").unwrap();

        super::replace_file_atomically(&tmp, &target).expect("replace must succeed");
        assert_eq!(std::fs::read(&target).unwrap(), b"new");
        assert!(!tmp.exists(), "临时文件应已被改名消耗掉");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_preferences_default_off_and_round_trip() {
        let ui = UiSettings::default();
        assert!(!ui.mcp.token_enabled);
        assert!(!ui.mcp.plugin_token_enabled);
        assert!(!ui.mcp.start_on_launch);
        assert!(!ui.mcp.permissions.edit_project);
        assert!(!ui.mcp.permissions.control_ui);
        assert!(!ui.mcp.permissions.allow_overwrite);
        assert!(ui.mcp.permissions.file_roots.is_empty());

        let parsed: UiSettings = serde_json::from_value(serde_json::json!({
            "mcp": {
                "tokenEnabled": true,
                "pluginTokenEnabled": true,
                "startOnLaunch": true,
                "permissions": {
                    "editProject": true,
                    "controlUi": true,
                    "allowOverwrite": true,
                    "fileRoots": ["C:\\audio"]
                }
            }
        }))
        .expect("MCP preferences must deserialize");
        assert!(parsed.mcp.token_enabled);
        assert!(parsed.mcp.plugin_token_enabled);
        assert!(parsed.mcp.start_on_launch);
        assert!(parsed.mcp.permissions.edit_project);
        assert_eq!(parsed.mcp.permissions.file_roots, vec!["C:\\audio"]);
        let encoded = serde_json::to_value(&parsed).expect("serialize");
        assert_eq!(encoded["mcp"]["tokenEnabled"], serde_json::json!(true));
        assert_eq!(
            encoded["mcp"]["pluginTokenEnabled"],
            serde_json::json!(true)
        );
        assert_eq!(
            encoded["mcp"]["permissions"]["controlUi"],
            serde_json::json!(true)
        );
    }
}

/// 持久化配置根结构。
#[derive(serde::Serialize, serde::Deserialize, Default, Clone, Debug)]
struct AppConfig {
    #[serde(default)]
    recent: Vec<String>,
    #[serde(default)]
    ui: UiSettings,
    #[serde(default)]
    export: ExportSettings,
    #[serde(default)]
    auto_backup: AutoBackupSettings,
    #[serde(default)]
    recording: RecordingSettings,
    /// 持久化的窗口状态（可选）。
    #[serde(default)]
    window: WindowState,
    /// 前端偏好（原 `localStorage` 里的 `hifishifter.*` 键）。
    ///
    /// 【为什么是独立顶层字段而不是塞进 `ui`】这些值前端只按字符串读写，形状不由
    /// `UiSettings` 约束。放进 `ui` 就得给 `UiSettings` 加一个 `BTreeMap`，而
    /// `save_ui_settings` 的合并白名单（`DEEP_MERGE_KEYS`）是按对象做子键合并的 ——
    /// 前端一次只发几个键的部分保存会把其余偏好整块抹掉。独立字段让两条写入路径
    /// 互不干扰：`ui` 由 `save_ui_settings` 管，这里只由 KV 命令管。
    #[serde(default)]
    frontend_prefs: std::collections::BTreeMap<String, String>,
}

impl AppConfig {
    /// 读取边界上的配置迁移（幂等）。
    ///
    /// 放在这里而不是 `RenderCacheSettings::normalized()`：后者是"每次读写都跑"
    /// 的值钳制函数，把一次性迁移塞进去会让用户后续的显式选择被反复覆盖。
    /// 放在 `load_config` 则保证**所有**读者（`get_ui_settings`、
    /// `save_ui_settings` 的基线、导出/备份设置…）看到同一份已迁移的值，
    /// 迁移结果也会随下一次保存自然落盘。
    fn migrated(mut self) -> Self {
        self.ui.render_cache.migrate_admission_policy();
        self.ui.channel_import_policy.migrate_tolerance();
        self
    }
}

/// 插件形态的音乐上下文（音阶）。
///
/// 与 `ProjectState` 的同名字段同形，但**持久化在用户设置里**而不是某个 ARA 文档里 ——
/// 理由见 [`UiSettings::plugin_musical_context`]。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct PluginMusicalContext {
    /// 基准音阶键名（`SCALE_KEYS` 之一）。
    #[serde(default = "crate::project::default_base_scale")]
    pub base_scale: String,
    /// 是否使用自定义音阶（覆盖 `base_scale`）。
    #[serde(default)]
    pub use_custom_scale: bool,
    /// 自定义音阶（`use_custom_scale` 为真时生效）。
    #[serde(default)]
    pub custom_scale: Option<crate::project::CustomScale>,
    /// 音阶变化点（Tempo Map 的**音阶轴**），按 `position_sec` 升序。
    ///
    /// 【为什么只存音阶轴】Tempo Map 的三个轴里，BPM 与拍号是**宿主权威**
    /// （`render::transport` 从 VST3 进程上下文读，插件不写）；只有音阶是
    /// HiFiShifter 自有的。把整份 Tempo Map 存进来会造出第二个 BPM 写入者。
    ///
    /// 【为什么不复用 `TempoPointData`】后者带 `bpm` / `numerator` / `denominator`
    /// 三个宿主权威字段，复用等于承认"插件存了一份宿主真相"。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scale_points: Vec<PluginScalePoint>,
}

/// 一个音阶变化点：位置（秒）+ 该位置起的生效音阶。
///
/// 与 `TempoScaleData` 同形，但**不带**任何宿主权威字段（见
/// [`PluginMusicalContext::scale_points`]）。
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PluginScalePoint {
    /// 变化点位置（秒）；负值在规范化时钳到 0。
    #[serde(default)]
    pub position_sec: f64,
    /// 内置音阶键（`SCALE_KEYS` 之一）。
    #[serde(default)]
    pub key: Option<String>,
    /// 自定义音阶名（仅用于显示）。
    #[serde(default)]
    pub name: Option<String>,
    /// 自定义音阶音级集合（0..12）。
    #[serde(default)]
    pub notes: Option<Vec<u8>>,
}

impl PluginScalePoint {
    /// 规范化为内核可消费的形式；无有效音阶内容时返回 `None`（该点被丢弃）。
    ///
    /// 钳制口径与 `TimelineState::normalize_tempo_map` 一致：位置不为负、
    /// 音级取模 12 后排序去重。
    pub fn normalized(&self) -> Option<Self> {
        if !self.position_sec.is_finite() {
            return None;
        }
        let key = self
            .key
            .as_deref()
            .map(str::trim)
            .filter(|key| crate::state::scale_notes_for_key(key).is_some())
            .map(str::to_owned);
        let notes = self.notes.as_ref().map(|notes| {
            let mut normalized: Vec<u8> = notes.iter().map(|n| n % 12).collect();
            normalized.sort_unstable();
            normalized.dedup();
            normalized
        });
        if key.is_none() && notes.as_ref().is_none_or(Vec::is_empty) {
            return None;
        }
        Some(Self {
            position_sec: self.position_sec.max(0.0),
            key,
            name: self.name.clone().filter(|name| !name.trim().is_empty()),
            notes,
        })
    }
}

impl Default for PluginMusicalContext {
    fn default() -> Self {
        Self {
            base_scale: "C".to_string(),
            use_custom_scale: false,
            custom_scale: None,
            scale_points: Vec::new(),
        }
    }
}

/// 窗口状态（持久化）
#[derive(serde::Serialize, serde::Deserialize, Default, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct WindowState {
    /// 窗口左上角 x（屏幕坐标，逻辑像素）
    pub x: Option<i32>,
    /// 窗口左上角 y（屏幕坐标，逻辑像素）
    pub y: Option<i32>,
    /// 窗口宽度（逻辑像素）
    pub width: Option<f64>,
    /// 窗口高度（逻辑像素）
    pub height: Option<f64>,
    /// 是否最大化
    pub maximized: Option<bool>,
    /// 是否全屏
    pub fullscreen: Option<bool>,
}

fn load_config(config_dir: &Path) -> AppConfig {
    let path = config_dir.join("app_config.json");
    let Ok(data) = fs::read_to_string(&path) else {
        return AppConfig::default();
    };
    match serde_json::from_str::<AppConfig>(&data) {
        Ok(cfg) => cfg.migrated(),
        Err(e) => {
            // 解析失败不能无痕回退默认值：那会静默丢掉全部用户设置。
            log::error!("app_config.json parse failed ({e}); trying .bak fallback");
            let bak = config_dir.join("app_config.json.bak");
            if let Ok(bak_data) = fs::read_to_string(&bak) {
                if let Ok(cfg) = serde_json::from_str::<AppConfig>(&bak_data) {
                    return cfg.migrated();
                }
            }
            AppConfig::default()
        }
    }
}

use crate::util::replace_file_atomically;

// `app_config.json` 的原子写与 `log_settings.json` 共用同一份实现：Windows 的
// `MoveFileExW` 语义只有一处，两个写盘点不会各自漂移。

/// 配置文件的读-改-写串行化锁（进程内）。
///
/// 【为什么必须有】每个 `save_*` 都是 `load_config` → 改**一个**字段 → 整体写回。两个
/// 调用者交错时（Tauri 命令跑在线程池上，同一进程内就能并发），后写的那份会把先写的
/// 那次改动丢掉 —— 用户表现为"刚调好的设置自己变回去了"。
///
/// 进程间的串行化由 [`acquire_config_file_lock`] 补上，两层锁缺一不可。
static CONFIG_WRITE: Mutex<()> = Mutex::new(());

/// 跨进程配置写锁：配置同目录下 `app_config.json.lock` 上的**排他文件锁**。
///
/// 【为什么进程内 Mutex 不够】独立 App 与 DAW 里的插件是两个进程（这正是产品的
/// 正常形态），两边同时读-改-写时，后写者会用自己 load 时的快照把对方刚写的字段
/// 盖掉 —— "偶发、无法复现"的设置丢失报障。文件锁把两个进程的读-改-写串行化；
/// 锁文件与配置同目录，跟着同一份用户配置走。锁经 `File::lock`（Windows 上
/// `LockFileEx`、unix 上 `flock`），不引入新依赖；锁文件本身永不被读写，只是
/// 锁的挂靠对象，随配置目录存在，无需清理。
///
/// 【失败语义】个别文件系统不支持锁（某些网络卷）：记日志后放行 —— 退化为
/// 没有跨进程锁的行为，而不是让设置保存直接失败。
fn acquire_config_file_lock(config_dir: &Path) -> Option<std::fs::File> {
    let path = config_dir.join("app_config.json.lock");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .ok()?;
    match file.lock() {
        Ok(()) => Some(file),
        Err(error) => {
            log::warn!(
                "app_config cross-process lock unavailable ({error}); continuing without it"
            );
            None
        }
    }
}

/// 在两层串行化锁内做一次读-改-写；所有 `save_*` 都经它，不各自 `load_config`。
///
/// 文件锁在 `load` **之前**拿到、函数返回才释放：另一个进程的写入不会插进
/// load 与 save 之间。进程内 Mutex 仍在外层 —— 同进程的并发写不必每个都开
/// 一个文件句柄。
fn update_config(config_dir: &Path, update: impl FnOnce(&mut AppConfig)) {
    let _guard = CONFIG_WRITE
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let _cross_process = acquire_config_file_lock(config_dir);
    let mut cfg = load_config(config_dir);
    update(&mut cfg);
    save_config(config_dir, &cfg);
}

fn save_config(config_dir: &Path, cfg: &AppConfig) {
    let path = config_dir.join("app_config.json");
    if let Ok(data) = serde_json::to_string_pretty(cfg) {
        // 原子写：先写临时文件再替换，避免进程中断留下半截 JSON，
        // 下次启动解析失败导致全部设置静默回退默认值。
        let tmp = config_dir.join("app_config.json.tmp");
        match fs::write(&tmp, &data).and_then(|()| replace_file_atomically(&tmp, &path)) {
            Ok(()) => {
                // 保留上一份成功写入的副本，供解析失败时兜底恢复。
                let _ = fs::write(config_dir.join("app_config.json.bak"), &data);
            }
            Err(e) => {
                log::error!("app_config.json save failed: {e}");
                let _ = fs::remove_file(&tmp);
            }
        }
    }
}

/// 读取持久化的窗口状态，如果不存在则返回默认值
fn sanitize_window_state(mut ws: WindowState) -> WindowState {
    // 宽高校验：必须是有限数且不小于最小尺寸，过大的值视为异常
    if let Some(w) = ws.width {
        if !w.is_finite() || !(MIN_WINDOW_WIDTH..=100_000.0).contains(&w) {
            ws.width = None;
        }
    }
    if let Some(h) = ws.height {
        if !h.is_finite() || !(MIN_WINDOW_HEIGHT..=100_000.0).contains(&h) {
            ws.height = None;
        }
    }

    // 坐标校验：拒绝典型的哨兵值（如 -32768）或极端不合理的坐标。
    // 注意：-25600 这类"中等偏移"在多显示器布局下是合法坐标（如左侧
    // 副屏），不能靠阈值过滤 —— 是否落在已连接显示器内由恢复侧的
    // 显示器交集校验负责（见 PhysicalRect / overlap_size）。
    if let Some(x) = ws.x {
        if x <= INVALID_COORD_MIN || x.abs() > MAX_COORD_ABS {
            ws.x = None;
        }
    }
    if let Some(y) = ws.y {
        if y <= INVALID_COORD_MIN || y.abs() > MAX_COORD_ABS {
            ws.y = None;
        }
    }

    ws
}

/// 保存时合并：几何字段为 None（最小化/最大化/全屏/隐藏窗口时捕获不到
/// 有意义的值）时保留上一次的好值；标志位总是更新。合并后再清洗一次，
/// 保证任何情况下落盘的窗口状态都不会是明显的垃圾值（如历史版本在
/// 最小化时落盘的 width=0.0）。
fn merge_window_state(mut prev: WindowState, incoming: WindowState) -> WindowState {
    if incoming.x.is_some() {
        prev.x = incoming.x;
    }
    if incoming.y.is_some() {
        prev.y = incoming.y;
    }
    if incoming.width.is_some() {
        prev.width = incoming.width;
    }
    if incoming.height.is_some() {
        prev.height = incoming.height;
    }
    if incoming.maximized.is_some() {
        prev.maximized = incoming.maximized;
    }
    if incoming.fullscreen.is_some() {
        prev.fullscreen = incoming.fullscreen;
    }
    sanitize_window_state(prev)
}

pub fn load_window_state(config_dir: &Path) -> WindowState {
    let ws = load_config(config_dir).window;
    sanitize_window_state(ws)
}

/// 将窗口状态写回配置文件（保留其他字段）。
pub fn save_window_state(config_dir: &Path, ws: &WindowState) {
    update_config(config_dir, |cfg| {
        cfg.window = merge_window_state(cfg.window.clone(), ws.clone());
    });
}

// ── 窗口恢复的显示器交集校验（纯函数，lib.rs 在启动时调用） ────────────────

/// 物理像素矩形（f64，便于交集/钳制运算）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

/// 恢复的窗口与显示器的可见重叠阈值：窗口至少要有这么大的区域落在某台
/// 已连接显示器内，否则视为"屏幕外"，回退主显示器内居中。取值只需保证
/// 用户能看到并拖到标题栏即可，不必覆盖大部分窗口。
pub const MIN_VISIBLE_OVERLAP_W: f64 = 120.0;
pub const MIN_VISIBLE_OVERLAP_H: f64 = 60.0;

/// 两矩形的相交宽高（不相交时为 (0, 0)）。
pub fn overlap_size(a: &PhysicalRect, b: &PhysicalRect) -> (f64, f64) {
    let w = (a.x + a.width).min(b.x + b.width) - a.x.max(b.x);
    let h = (a.y + a.height).min(b.y + b.height) - a.y.max(b.y);
    (w.max(0.0), h.max(0.0))
}

/// 把窗口尺寸钳制到显示器边界内（窗口不允许大于显示器）。
pub fn clamp_size_to_bounds(width: f64, height: f64, bounds: &PhysicalRect) -> (f64, f64) {
    (
        width.min(bounds.width).max(1.0),
        height.min(bounds.height).max(1.0),
    )
}

/// 在显示器内居中放置窗口；窗口不小于显示器时贴左上角。
/// 返回物理像素坐标（配合 `Position::Physical` 使用）。
pub fn centered_position(window: (f64, f64), bounds: &PhysicalRect) -> (i32, i32) {
    let x = bounds.x + ((bounds.width - window.0) / 2.0).max(0.0);
    let y = bounds.y + ((bounds.height - window.1) / 2.0).max(0.0);
    (x.round() as i32, y.round() as i32)
}

/// 从 config dir 读取最近工程列表；读取失败时返回空列表。
pub fn load_recent(config_dir: &Path) -> Vec<String> {
    load_config(config_dir).recent
}

/// 将最近工程列表写入 config dir；写入失败时静默忽略。
/// 保留现有配置中的其他字段（如 UI 设置）。
pub fn save_recent(config_dir: &Path, recent: &[String]) {
    update_config(config_dir, |cfg| cfg.recent = recent.to_vec());
}

/// 从 config dir 读取 UI 设置。
pub fn load_ui_settings(config_dir: &Path) -> UiSettings {
    load_config(config_dir).ui
}

/// 将 UI 设置写入 config dir；保留现有配置中的其他字段。
pub fn save_ui_settings(config_dir: &Path, ui: &UiSettings) {
    update_config(config_dir, |cfg| cfg.ui = ui.clone());
}

/// 在两层串行化锁内做一次 UI 设置的读-改-写，返回写回的最终值。
///
/// 【为什么不是调用方 load → 合并 → save_ui_settings】那样合并基准（load）在
/// 文件锁**之外**读：插件进程在这中间保存过的 UI 字段会被本进程的旧快照盖掉
/// —— 正是文件锁要消灭的"偶发、无法复现的设置丢失"。`f` 在锁内收到**当前**
/// 的 `cfg.ui`（而不是调用方启动时的快照），返回要写回的值；返回值把最终值
/// 带回调用方，供进程内缓存与"这次真的变了什么"检测使用。
pub fn update_ui_settings_with(
    config_dir: &Path,
    f: impl FnOnce(UiSettings) -> UiSettings,
) -> UiSettings {
    let mut result: Option<UiSettings> = None;
    update_config(config_dir, |cfg| {
        let next = f(cfg.ui.clone());
        cfg.ui = next.clone();
        result = Some(next);
    });
    // update_config 的闭包一定被调用一次，因此 result 必为 Some。兜底显式失败
    // 而不是退回 load_ui_settings：后者会把本次补丁整个丢掉，却仍向前端回
    // `ok: true`（用户看到"保存成功"但值没变），比报错更难排查。
    result.expect("update_config must invoke its update closure")
}

/// 从 config dir 读取导出设置。
pub fn load_export_settings(config_dir: &Path) -> ExportSettings {
    load_config(config_dir).export
}

/// 将导出设置写入 config dir；保留现有配置中的其他字段。
pub fn save_export_settings(config_dir: &Path, export: &ExportSettings) {
    update_config(config_dir, |cfg| cfg.export = export.clone());
}

/// 从 config dir 读取自动备份设置。
pub fn load_auto_backup_settings(config_dir: &Path) -> AutoBackupSettings {
    load_config(config_dir).auto_backup.normalized()
}

/// 将自动备份设置写入 config dir；保留现有配置中的其他字段。
pub fn save_auto_backup_settings(config_dir: &Path, settings: &AutoBackupSettings) {
    update_config(config_dir, |cfg| cfg.auto_backup = settings.normalized());
}

// ── 前端偏好（原 localStorage 的 `hifishifter.*` 键）───────────────────────
//
// 【为什么搬到后端】这些值原先只存在 WebView 的 localStorage 里，而插件窗口的
// WebView2 用户数据目录是**每进程**的临时目录 —— 退出 REAPER 即丢，连"上次选的
// 语言"都留不住。搬到配置文件后两个形态共用同一份，用户在 App 里调好的外观与
// 快捷键在插件里直接生效。
//
// 键名沿用原来的 `hifishifter.*` 字符串：迁移时不必做映射表，排查时也能直接把
// 浏览器里看到的键名对上。

/// 读取全部前端偏好。
pub fn load_frontend_prefs(config_dir: &Path) -> std::collections::BTreeMap<String, String> {
    load_config(config_dir).frontend_prefs
}

/// 合并写入若干前端偏好（只覆盖给出的键，其余保持原样）。
///
/// 返回写入后的完整快照，调用方不必再读一次盘。
pub fn save_frontend_prefs(
    config_dir: &Path,
    patch: &std::collections::BTreeMap<String, String>,
) -> std::collections::BTreeMap<String, String> {
    let mut snapshot = std::collections::BTreeMap::new();
    update_config(config_dir, |cfg| {
        for (key, value) in patch {
            cfg.frontend_prefs.insert(key.clone(), value.clone());
        }
        snapshot = cfg.frontend_prefs.clone();
    });
    snapshot
}

/// 删除若干前端偏好键（"重置为默认"用）。
pub fn delete_frontend_prefs(
    config_dir: &Path,
    keys: &[String],
) -> std::collections::BTreeMap<String, String> {
    let mut snapshot = std::collections::BTreeMap::new();
    update_config(config_dir, |cfg| {
        for key in keys {
            cfg.frontend_prefs.remove(key);
        }
        snapshot = cfg.frontend_prefs.clone();
    });
    snapshot
}

/// 从 config dir 读取录音设置。
pub fn load_recording_settings(config_dir: &Path) -> RecordingSettings {
    load_config(config_dir).recording.normalized()
}

/// 将录音设置写入 config dir；保留现有配置中的其他字段。
pub fn save_recording_settings(config_dir: &Path, settings: &RecordingSettings) {
    update_config(config_dir, |cfg| cfg.recording = settings.normalized());
}
