//! 宿主 tempo map 的双来源仲裁：REAPER 原生 marker 与 ARA musical context。
//!
//! 两条来源回答同一个问题，但可靠性不同：原生 marker 是宿主工程结构的直接读数，
//! ARA musical context 是宿主交给插件的音乐内容。它们绝不能互相覆盖成一个单槽，
//! 否则谁后到谁赢；读取失败也不能被当成“没有 map”。

use hifishifter_kernel::state::HostTempoMap;

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum HostTempoRead {
    Unsupported,
    Empty,
    Map(HostTempoMap),
    Failed(String),
}

impl Default for HostTempoRead {
    fn default() -> Self {
        HostTempoRead::Unsupported
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct HostTempoSources {
    native: HostTempoRead,
    /// 最近一次成功读到的 native map；`Failed` 时继续使用它。
    last_good_native: Option<HostTempoMap>,
    ara: Option<HostTempoMap>,
    revision: u64,
}

impl HostTempoSources {
    /// 写入原生读取结果。`Ok(None)` = API 在但没有 marker（Empty）；`Err` = 读取失败。
    /// 返回 effective map 是否真的变了。
    pub(crate) fn set_native(&mut self, result: Result<Option<HostTempoMap>, String>) -> bool {
        let before = self.effective().cloned();
        match result {
            Ok(Some(map)) if !map.is_empty() => {
                self.last_good_native = Some(map.clone());
                self.native = HostTempoRead::Map(map);
            }
            Ok(_) => {
                self.last_good_native = None;
                self.native = HostTempoRead::Empty;
            }
            Err(reason) => {
                // 失败保留上一份好值；它只影响 effective 的兜底，不伪装成 Empty。
                self.native = HostTempoRead::Failed(reason);
            }
        }
        self.finish(before)
    }

    /// 原生扩展没有 tempo map API（不是读取失败）。
    pub(crate) fn set_native_unsupported(&mut self) -> bool {
        let before = self.effective().cloned();
        self.last_good_native = None;
        self.native = HostTempoRead::Unsupported;
        self.finish(before)
    }

    /// 写入 ARA 读取结果。只更新 ARA 槽。
    pub(crate) fn set_ara(&mut self, map: Option<HostTempoMap>) -> bool {
        let before = self.effective().cloned();
        self.ara = map.filter(|map| !map.is_empty());
        self.finish(before)
    }

    fn finish(&mut self, before: Option<HostTempoMap>) -> bool {
        let after = self.effective().cloned();
        if before != after {
            self.revision = self.revision.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// 当前生效的 map：native Map > 上一份有效 native（仅 Failed 时）> ARA。
    pub(crate) fn effective(&self) -> Option<&HostTempoMap> {
        match &self.native {
            HostTempoRead::Map(map) => Some(map),
            HostTempoRead::Failed(_) => self.last_good_native.as_ref().or(self.ara.as_ref()),
            HostTempoRead::Empty | HostTempoRead::Unsupported => self.ara.as_ref(),
        }
    }

    pub(crate) fn effective_cloned(&self) -> Option<HostTempoMap> {
        self.effective().cloned()
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn native(&self) -> &HostTempoRead {
        &self.native
    }

    pub(crate) fn ara(&self) -> Option<&HostTempoMap> {
        self.ara.as_ref()
    }

    /// 诊断读数：来源名字（native / native-last-good / ara / none）。
    pub(crate) fn source_name(&self) -> &'static str {
        match &self.native {
            HostTempoRead::Map(_) => "native",
            HostTempoRead::Failed(_) if self.last_good_native.is_some() => "native-last-good",
            _ if self.ara.is_some() => "ara",
            _ => "none",
        }
    }

    /// 清空（文档关闭/测试）。
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(bpm: f64) -> HostTempoMap {
        HostTempoMap {
            tempo: vec![(0.0, bpm)],
            meter: vec![(0.0, 4, 4)],
        }
    }

    #[test]
    fn native_map_wins_over_ara() {
        let mut sources = HostTempoSources::default();
        assert!(sources.set_ara(Some(map(100.0))));
        assert!(sources.set_native(Ok(Some(map(120.0)))));
        assert_eq!(sources.effective().and_then(|m| m.bpm_at(0.0)), Some(120.0));
        assert_eq!(sources.source_name(), "native");
    }

    #[test]
    fn failed_native_keeps_last_good() {
        let mut sources = HostTempoSources::default();
        sources.set_native(Ok(Some(map(120.0))));
        sources.set_ara(Some(map(100.0)));
        // effective 仍是上一份好值：权限不翻转、revision 也不该推进。
        assert!(!sources.set_native(Err("boom".into())));
        assert_eq!(sources.effective().and_then(|m| m.bpm_at(0.0)), Some(120.0));
        assert_eq!(sources.source_name(), "native-last-good");
    }

    #[test]
    fn empty_native_falls_back_to_ara() {
        let mut sources = HostTempoSources::default();
        sources.set_native(Ok(Some(map(120.0))));
        sources.set_ara(Some(map(100.0)));
        assert!(sources.set_native(Ok(None)));
        assert_eq!(sources.effective().and_then(|m| m.bpm_at(0.0)), Some(100.0));
        assert_eq!(sources.source_name(), "ara");
    }

    #[test]
    fn unsupported_native_uses_ara_and_clear_resets() {
        let mut sources = HostTempoSources::default();
        sources.set_ara(Some(map(90.0)));
        assert_eq!(sources.effective().and_then(|m| m.bpm_at(0.0)), Some(90.0));
        assert!(sources.set_ara(None));
        assert!(sources.effective().is_none());
        sources.clear();
        assert_eq!(sources.source_name(), "none");
    }

    #[test]
    fn identical_updates_do_not_bump_revision() {
        let mut sources = HostTempoSources::default();
        assert!(sources.set_ara(Some(map(100.0))));
        let revision = sources.revision();
        assert!(!sources.set_ara(Some(map(100.0))));
        assert_eq!(sources.revision(), revision);
    }
}
