//! 宿主事实 → 时间线 clip 的**唯一**投影（不变量 I-1）。
//!
//! # 为什么必须只有一处
//!
//! 宿主事实（item 位置 / 长度 / 倍率、方向、循环源、声道模式、静音、增益）此前由
//! 四五个函数各写一部分：`present_host_inventory` 写编辑器时间线的位置与长度，
//! `project_host_item_geometry_locked` 写渲染时间线的位置与长度，
//! `project_host_take_facts_locked` 只写方向 / 循环 / 声道，`display_item_gain` 只写
//! item 增益…… **每加一个字段就要记得改两处，而漏掉一处是编译期完全无声的**。
//!
//! 这正是外场那条报障的结构成因：`Clip::playback_rate` 从来没有被任何一条宿主投影
//! 写过，于是«在 REAPER 里拉伸一个 item» 在插件内部**不存在** —— 布局键不变、原线
//! 不重新组装、渲染器的 F0 映射也不变。用户看到的是一根纹丝不动的虚线，听到的是一
//! 段按旧倍率合成的音频。
//!
//! 现在只有 [`HostFacts::project`] 能把这些字段写进 clip（静态闸
//! `scripts/checks/check-host-projection.py` 钉住这条）。新增字段只需改这里一处。
//!
//! # 为什么倍率要按 take 写
//!
//! `Clip::playback_rate` 是 **active take 的扁平投影**，由 `Clip::normalize_takes` 从
//! `clip_playback_rate × take.playback_rate` 算出。宿主读到的 `D_PLAYRATE` 是**有效
//! 倍率**（REAPER 里 item 拉伸与 take 倍率本来就是同一个旋钮），因此写进 take 层之前
//! 要反除 clip 层倍率 —— 只写 flat 字段会被下一次 `normalize_takes` 覆盖回去，而两处
//! 都写就会把倍率**乘两遍**。

use hifishifter_kernel::state::Clip;
use std::collections::BTreeMap;

use super::geometry::host_value_compatible;
use super::{UiItem, UiTrack};

/// 投影的作用域。
///
/// 【为什么需要区分】两个时间线的字段集**完全一样**（这正是本模块存在的理由）。区别
/// 只在调用时机与读者：编辑器时间线服务显示与参数几何，渲染时间线服务音频。保留这个
/// 参数是为了让调用点自解释，而不是让两支写出不同的字段。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectScope {
    /// 编辑器时间线（id 带 GUI 命名空间）。
    Editor,
    /// 渲染输入时间线（文档域 id）。
    Render,
}

impl ProjectScope {
    /// 诊断读数用（`[geom]` 一行会带上作用域）。
    #[allow(dead_code)]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Editor => "editor",
            Self::Render => "render",
        }
    }
}

/// 一次投影的结果。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProjectReport {
    /// 这条 clip 在宿主清单里找到了对应 item。
    pub applied: bool,
    /// 有字段真的被改写（用于«要不要让渲染缓存失效»）。
    pub changed: bool,
}

/// 一个 item 的宿主事实（从清单**冻结**下来的一份）。
#[derive(Clone, Debug)]
struct ItemFacts {
    start_sec: f64,
    length_sec: f64,
    /// `D_PLAYRATE` 的幅值 = 有效播放倍率。
    playback_rate: f64,
    reversed: bool,
    loop_source: bool,
    channel_mode: i32,
    muted: bool,
    item_gain: f64,
    group_id: i32,
    snap_offset_sec: f64,
    /// 逐 take 的倍率（take id → `D_PLAYRATE` 幅值）。
    takes: Vec<(String, f64)>,
}

/// 宿主清单的一份**只读快照**：item GUID → 事实。
///
/// 【为什么冻结而不是借用】调用方（`present_host_inventory` /
/// `project_host_take_facts_locked`）在遍历 `&mut timeline.clips` 的同时还要读
/// `ui_tracks`。持着 `ui_tracks` 的锁去写时间线是既有的锁序禁忌（见 `document.rs`
/// 的层级声明），而这些字段又只有几个 `f64`/`bool` —— 克隆一份比冒险持锁便宜。
#[derive(Debug, Default)]
pub(crate) struct HostFacts {
    items: BTreeMap<String, ItemFacts>,
}

impl HostFacts {
    /// 空表：没有原生清单的宿主（ARA-only）走这一支。
    #[allow(dead_code)]
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    /// 从一份宿主清单快照构造。
    pub(crate) fn from_tracks<'a>(tracks: impl IntoIterator<Item = &'a UiTrack>) -> Self {
        let mut items = BTreeMap::new();
        for track in tracks {
            for item in &track.items {
                items.insert(item.geometry.item_id.clone(), item_facts(item));
            }
        }
        Self { items }
    }

    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// 这条 item 的宿主倍率（诊断用；写路径只经 [`Self::project`]）。
    #[allow(dead_code)]
    pub(crate) fn playback_rate(&self, guid: &str) -> Option<f64> {
        self.items.get(guid).map(|facts| facts.playback_rate)
    }

    /// 把宿主事实写进 `clip`。
    ///
    /// 【契约】这是**唯一**允许写这些字段的地方：
    ///
    /// - 位置 / 长度：只在宿主读数有限且长度为正时写（垃圾读数不许把片段挪走）；
    /// - 倍率：先写 take 层，再由 `normalize_takes` 物化 flat 字段；
    /// - 方向 / 循环源 / 声道模式：写 take 与 flat 投影（两者必须同时）；
    /// - 静音 / item 增益 / 编组 / 吸附偏移：item 级事实。
    pub(crate) fn project(
        &self,
        clip: &mut Clip,
        guid: &str,
        _scope: ProjectScope,
    ) -> ProjectReport {
        let Some(facts) = self.items.get(guid) else {
            return ProjectReport::default();
        };
        let mut changed = false;
        if facts.start_sec.is_finite() && facts.length_sec.is_finite() && facts.length_sec > 0.0 {
            changed |= write_f64(&mut clip.start_sec, facts.start_sec);
            changed |= write_f64(&mut clip.length_sec, facts.length_sec);
        }
        if facts.snap_offset_sec.is_finite() {
            changed |= write_f64(&mut clip.snap_offset_sec, facts.snap_offset_sec);
        }
        let group = if facts.group_id == 0 {
            None
        } else {
            Some(format!("host-group-{}", facts.group_id))
        };
        if clip.group_id != group {
            clip.group_id = group;
            changed = true;
        }
        if clip.muted != facts.muted {
            clip.muted = facts.muted;
            changed = true;
        }
        changed |= write_item_gain(clip, facts.item_gain);
        // ── take 级事实 ──
        //
        // clip 层倍率是 `clip_playback_rate`（item 层），take 层是它相对的那一半。
        // 宿主的 `D_PLAYRATE` 是**有效**倍率，所以反除一次再写。
        let clip_rate = if clip.clip_playback_rate.is_finite() && clip.clip_playback_rate > 1e-6 {
            clip.clip_playback_rate as f64
        } else {
            1.0
        };
        // 【方向 / 循环源 / 声道模式只写 active take】`item.geometry` 是本实例绑定
        // 的那一条 take 的事实；盖到 inactive take 上会污染它们各自的几何。
        let active_index = clip
            .active_take_id
            .as_deref()
            .and_then(|id| clip.takes.iter().position(|take| take.id == id));
        let mut takes_changed = false;
        let channel =
            hifishifter_kernel::channel_mode::TakeChannelMode::normalize_raw(facts.channel_mode);
        for (index, take) in clip.takes.iter_mut().enumerate() {
            let host_rate = facts
                .takes
                .iter()
                .find(|(id, _)| id == &take.id || take.id.ends_with(id.as_str()))
                .map(|(_, rate)| *rate)
                .unwrap_or(facts.playback_rate);
            if host_rate.is_finite() && host_rate > 0.0 {
                let wanted = (host_rate / clip_rate).clamp(0.1, 10.0) as f32;
                if !host_value_compatible(take.playback_rate as f64, wanted as f64) {
                    take.playback_rate = wanted;
                    takes_changed = true;
                }
            }
            let is_active = active_index.is_none_or(|active| active == index);
            if !is_active {
                continue;
            }
            if take.reversed != facts.reversed {
                take.reversed = facts.reversed;
                takes_changed = true;
            }
            if take.loop_enabled != facts.loop_source {
                take.loop_enabled = facts.loop_source;
                takes_changed = true;
            }
            if take.channel_mode != channel {
                take.channel_mode = channel;
                takes_changed = true;
            }
        }
        if clip.reversed != facts.reversed {
            clip.reversed = facts.reversed;
            changed = true;
        }
        if clip.loop_enabled != facts.loop_source {
            clip.loop_enabled = facts.loop_source;
            changed = true;
        }
        let channel =
            hifishifter_kernel::channel_mode::TakeChannelMode::normalize_raw(facts.channel_mode);
        if clip.channel_mode != channel {
            clip.channel_mode = channel;
            changed = true;
        }
        if takes_changed {
            // 【为什么必须物化】`clip.playback_rate` / `reversed` / `loop_enabled` 是
            // active take 的扁平投影，而所有渲染读者（`render/input.rs`、布局键、
            // `pitch_analysis`）读的都是这些扁平字段。只写 take 层而不物化，等于
            // 在内存里改了一份没有人读的副本。
            clip.normalize_takes();
            changed = true;
        }
        ProjectReport {
            applied: true,
            changed,
        }
    }
}

fn item_facts(item: &UiItem) -> ItemFacts {
    let g = &item.geometry;
    ItemFacts {
        start_sec: g.start_sec,
        length_sec: g.duration_sec,
        playback_rate: g.playback_rate,
        reversed: g.reversed,
        loop_source: g.loop_source,
        channel_mode: g.channel_mode,
        muted: g.muted,
        item_gain: g.item_gain,
        group_id: g.group_id,
        snap_offset_sec: g.snap_offset_sec,
        takes: item
            .takes
            .iter()
            .map(|take| (take.geometry.take_id.clone(), take.geometry.playback_rate))
            .collect(),
    }
}

/// 写一个 f64 字段，返回是否真的变了。
fn write_f64(target: &mut f64, value: f64) -> bool {
    if host_value_compatible(*target, value) {
        return false;
    }
    *target = value;
    true
}

/// 只写 item 静音（`project_host_mutes_locked` 的写口）。
pub(crate) fn write_mute(clip: &mut Clip, muted: bool) -> bool {
    if clip.muted == muted {
        return false;
    }
    clip.muted = muted;
    true
}

/// 只写 item 增益（`display_item_gain` 的写口）。
///
/// 【契约】只写 item 层，绝不写 `clip.gain`（active take 投影），也绝不写
/// `takes[].gain`。宿主已经在这个 item 上施加过 `D_VOL`，插件再乘一次就是把同一个
/// 旋钮乘两遍；而把 item 写进 take 投影会让下一次 `sync_take_from_flat` 把 take 层
/// 覆盖成 item 值，用户的 take 音量静默消失。
pub(crate) fn write_item_gain(clip: &mut Clip, gain: f64) -> bool {
    let gain = hifishifter_kernel::gain::clamp_gain(gain as f32);
    if host_value_compatible(clip.clip_gain as f64, gain as f64) {
        return false;
    }
    clip.clip_gain = gain;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::geometry::HostClipGeometry;

    fn geometry(rate: f64, start: f64, length: f64) -> HostClipGeometry {
        HostClipGeometry {
            item_id: "item-1".into(),
            take_id: "take-1".into(),
            start_sec: start,
            source_start_sec: 0.0,
            duration_sec: length,
            snap_offset_sec: 0.0,
            playback_rate: rate,
            play_rate_signed: rate,
            reversed: false,
            section: None,
            preserve_pitch: false,
            channel_mode: 0,
            take_pitch: 0.0,
            item_timebase: 0,
            auto_stretch: false,
            muted: false,
            item_gain: 1.0,
            group_id: 0,
            take_gain: 1.0,
            markers: Vec::new(),
            fade_in_sec: 0.0,
            fade_out_sec: 0.0,
            fade_in_shape: 0.0,
            fade_out_shape: 0.0,
            fade_in_dir: 0.0,
            fade_out_dir: 0.0,
            fade_in_dir_new: 0.0,
            fade_out_dir_new: 0.0,
            fade_in_dir2_new: 0.0,
            fade_out_dir2_new: 0.0,
            fade_axes_v2: None,
            auto_fade_in_sec: 0.0,
            auto_fade_out_sec: 0.0,
            auto_fade_in_sec_host: 0.0,
            auto_fade_out_sec_host: 0.0,
            loop_source: false,
            source_file_name: None,
            source_length_sec: None,
        }
    }

    fn host_facts(rate: f64, start: f64, length: f64) -> HostFacts {
        let g = geometry(rate, start, length);
        let mut facts = HostFacts::empty();
        facts.items.insert(
            "item-1".into(),
            ItemFacts {
                start_sec: g.start_sec,
                length_sec: g.duration_sec,
                playback_rate: g.playback_rate,
                reversed: g.reversed,
                loop_source: g.loop_source,
                channel_mode: g.channel_mode,
                muted: g.muted,
                item_gain: g.item_gain,
                group_id: g.group_id,
                snap_offset_sec: g.snap_offset_sec,
                takes: vec![("take-1".to_string(), g.playback_rate)],
            },
        );
        facts
    }

    fn clip() -> Clip {
        serde_json::from_value(serde_json::json!({
            "id":"ara-item-item-1","track_id":"t","name":"c",
            "start_sec":0.0,"length_sec":1.0,
            "takes":[{"id":"take-1","source_start_sec":0.0,"source_end_sec":1.0}]
        }))
        .expect("clip parses")
    }

    /// **不变量：宿主倍率必须进 clip。**
    ///
    /// 【为什么钉死】这是外场那条«拉伸一个 item，虚线纹丝不动、声音也不对»的根因：
    /// 投影只写位置与长度，倍率留在 1.0 ⇒ 布局键不变 ⇒ 原线不重组装 ⇒ 渲染 F0 映射错。
    #[test]
    fn the_host_playback_rate_reaches_the_clip() {
        let mut clip = clip();
        let report = host_facts(2.0, 0.0, 0.5).project(&mut clip, "item-1", ProjectScope::Render);
        assert!(report.applied && report.changed);
        assert!(
            (clip.playback_rate - 2.0).abs() < 1e-6,
            "got {}",
            clip.playback_rate
        );
        assert!((clip.takes[0].playback_rate - 2.0).abs() < 1e-6);
        assert!((clip.length_sec - 0.5).abs() < 1e-9);
    }

    /// **不变量：同一份宿主事实重复投影不得再报«变了»。**
    ///
    /// 浮点抖动每轮算一次«变化»会让渲染缓存永久失效（空闲工程 4–30 Hz 重渲）。
    #[test]
    fn projecting_the_same_facts_twice_converges() {
        let mut clip = clip();
        let facts = host_facts(0.6646, 3.25, 1.627033);
        assert!(
            facts
                .project(&mut clip, "item-1", ProjectScope::Render)
                .changed
        );
        let second = facts.project(&mut clip, "item-1", ProjectScope::Render);
        assert!(!second.changed, "second projection must be a no-op");
    }

    /// **不变量：item 层倍率与 take 层倍率不能乘两遍。**
    #[test]
    fn the_clip_level_rate_is_not_multiplied_twice() {
        let mut clip = clip();
        clip.clip_playback_rate = 2.0;
        clip.normalize_takes();
        host_facts(2.0, 0.0, 1.0).project(&mut clip, "item-1", ProjectScope::Render);
        assert!(
            (clip.playback_rate - 2.0).abs() < 1e-6,
            "got {}",
            clip.playback_rate
        );
    }

    /// **不变量：没有宿主 item 时一个字段都不写。**
    #[test]
    fn a_clip_without_a_host_item_is_untouched() {
        let mut clip = clip();
        let before = serde_json::to_value(&clip).unwrap();
        let report = host_facts(2.0, 9.0, 9.0).project(&mut clip, "item-2", ProjectScope::Editor);
        assert!(!report.applied && !report.changed);
        assert_eq!(before, serde_json::to_value(&clip).unwrap());
    }
}
