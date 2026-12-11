//! clip id ↔ 宿主 MIDI target 的唯一换算。
//!
//! 【为什么单独成模块】同一个 clip 在两个地方有名字：呈现层给它带上本实例的命名空间
//! 前缀（`hfs-ui-{pid}-{n}-host-item-{guid}`），而命令层只认裸身份（`host-item-{guid}`）。
//! 换算此前散落在每个命令的 `strip_prefix("host-item-")` 里 —— 一处漏改的表现是
//! "界面上看得见、点了说找不到这条片段"。收成一个函数之后，"怎么算裸身份"只有一个答案。
//!
//! 【为什么按**最后一次**出现切，而不是 `strip_prefix`】前缀只在呈现层加，而呈现层
//! 加的是**本实例的**命名空间 —— 它自己也可能包含 `host-item-` 这样的字样（工程名、
//! 轨道名参与拼装时）。取最后一次出现的位置，两种形态（裸的 / 带命名空间的）都会
//! 落到同一个键上，且不会把命名空间里的字样误当成身份的一部分。

use super::midi_workspace::HostMidiTarget;
use std::collections::BTreeMap;

/// 非 ARA（Capture）形态下 clip id 的固定前缀。
pub(crate) const HOST_ITEM_PREFIX: &str = "host-item-";

/// 宿主 item GUID → clip id。
pub(crate) fn clip_id_for_item(item_guid: &str) -> String {
    format!("{HOST_ITEM_PREFIX}{item_guid}")
}

/// 去掉呈现层的命名空间前缀，只留 `host-item-{guid}` 这一段。
///
/// 不是宿主 MIDI item 的 id（例如 ARA 的 `ara-item-{guid}`）原样返回：调用方拿它去
/// 查表查不到，得到的正是"这条不属于非 ARA 工作区"这个结论。
pub(crate) fn bare_clip_id(clip_id: &str) -> &str {
    match clip_id.rfind(HOST_ITEM_PREFIX) {
        Some(index) => &clip_id[index..],
        None => clip_id,
    }
}

/// clip id → 宿主 item GUID；不是非 ARA 的宿主 item 时返回 `None`。
pub(crate) fn item_guid_of(clip_id: &str) -> Option<&str> {
    bare_clip_id(clip_id)
        .strip_prefix(HOST_ITEM_PREFIX)
        .filter(|guid| !guid.is_empty())
}

/// target 表的解析失败。
///
/// 【为什么只有一个变体】"找不到"是唯一可能的失败：换算本身不会失败（任何字符串
/// 都能算出一个键），而"算出来的键不在表里"是同一个结论。给它一个**协议码**而不是
/// 一句中文，前端才能把它分类成 `midi_fail_*` 文案，而不是把宿主原文摊给用户。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MidiTargetError {
    TargetNotFound,
}

impl MidiTargetError {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::TargetNotFound => "target_not_found",
        }
    }
}

impl std::fmt::Display for MidiTargetError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.code())
    }
}

impl std::error::Error for MidiTargetError {}

/// 在 target 表里解析一条 clip 身份（裸 id 与带命名空间的 id 都认）。
pub(crate) fn resolve<'a>(
    targets: &'a BTreeMap<String, HostMidiTarget>,
    clip_id: &str,
) -> Result<&'a HostMidiTarget, MidiTargetError> {
    targets
        .get(bare_clip_id(clip_id))
        .ok_or(MidiTargetError::TargetNotFound)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 两种 id（裸的 / 带命名空间的）必须落到**同一个键**上。
    #[test]
    fn both_id_shapes_resolve_to_the_same_key() {
        assert_eq!(bare_clip_id("host-item-{A}"), "host-item-{A}");
        assert_eq!(
            bare_clip_id("hfs-ui-4242-7-host-item-{A}"),
            "host-item-{A}"
        );
        assert_eq!(item_guid_of("host-item-{A}"), Some("{A}"));
        assert_eq!(item_guid_of("hfs-ui-4242-7-host-item-{A}"), Some("{A}"));
    }

    /// 命名空间里**也**含 `host-item-` 字样时，身份仍然只取最后一段。
    #[test]
    fn a_namespace_that_mentions_the_prefix_does_not_steal_the_identity() {
        assert_eq!(
            item_guid_of("host-item-old-host-item-{B}"),
            Some("{B}")
        );
    }

    /// 不是宿主 MIDI item 的 id 原样返回 —— 查表查不到就是"不属于这个工作区"。
    #[test]
    fn an_ara_id_is_not_a_capture_id() {
        assert_eq!(bare_clip_id("ara-item-{C}"), "ara-item-{C}");
        assert_eq!(item_guid_of("ara-item-{C}"), None);
        assert_eq!(item_guid_of("host-item-"), None);
    }

    /// 不存在的 id 必须给出**协议码**，而不是一句含混的"失败"。
    #[test]
    fn an_unknown_id_is_target_not_found() {
        let targets: BTreeMap<String, HostMidiTarget> = BTreeMap::new();
        let Err(error) = resolve(&targets, "hfs-ui-1-2-host-item-{D}") else {
            panic!("未知 id 必须失败");
        };
        assert_eq!(error, MidiTargetError::TargetNotFound);
        assert_eq!(error.code(), "target_not_found");
        assert_eq!(error.to_string(), "target_not_found");
    }
}
