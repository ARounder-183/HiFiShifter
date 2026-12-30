//! 宿主 MIDI 命令面的 **target 表**。
//!
//! 两套适配器指的不是两个类型，而是两种"这条 MIDI 属于谁"的来源：
//!
//! * ARA：`DocumentSession` 告诉我们哪些 item 被本实例认领；
//! * Capture（普通 VST3 / CLAP 插入）：没有文档，只有 `NativeHost` 的 UI 清单。
//!
//! 【为什么要有这一层】命令层此前每条命令各自回答三个问题："这个 clip 是谁"、
//! "能不能写"、"写完要不要再读一次"。三个答案各写一遍，于是同一条 take 在
//! `get_midi_take` 里可读、在 `edit_midi_take` 里"不存在"，用户看到的是
//! "打开正常、一改就说找不到"。把"这个 clip 是谁"收进一个服务之后，命令层只剩
//! "要什么"；而"怎么写"只有一条路 —— [`HostMidiTarget::target`] 给出的
//! `HostClipTarget`，它的 `read_midi_take` / `write_midi_take` / `create_midi_item`
//! 是宿主 MIDI 的**唯一**读写口（授权与宿主线程纪律都在那一层）。
//!
//! 铁律（与计划 §1.1 逐条对应）：
//!
//! 1. 命令层不再自己 `strip_prefix`；换算走 [`super::midi_target_registry`]。
//! 2. `read` 三态：`Ok(Some)` 读到了（**空 take 也是 Some**）、`Ok(None)` 不是 MIDI、
//!    `Err` 宿主说是 MIDI 但读不出来。把空 take 压成 `None` 会让"清空音符"变成
//!    "这条 take 不存在"，用户再也画不进第二个音符。
//! 3. 写完必须**回读**，且回读结果就是交给命令层的快照 —— 第二次读会把"我写的"
//!    和"宿主现在的"混成两份真值。
//! 4. 所有宿主调用继续经过 checked 授权（`authorized`）与宿主线程纪律 —— 这一层
//!    不自己起线程，也不自己判"能不能写"，只把宿主的话原样传上去。

use super::midi_target_registry::{resolve, MidiTargetError};
use super::midi_workspace::{HostMidiTarget, HostMidiWorkspace};
use super::reaper::{HostTrackTarget, NativeHost};
use crate::sync::MutexExt;
use std::sync::{Arc, Mutex};

/// 宿主 MIDI 的**唯一**入口。
///
/// 内部只持有一份 target 表（[`HostMidiWorkspace`]）；"怎么从宿主拿到这张表"由
/// 调用方按形态决定（见 `EditorSession::refresh_host_midi_workspace`）。把刷新留在
/// 会话层是因为它需要 owner（授权闭包、是否已关闭），而服务只回答"表里有什么"。
#[derive(Default)]
pub(crate) struct HostMidiService {
    workspace: Mutex<HostMidiWorkspace>,
}

impl HostMidiService {
    /// 刷新 target 表。
    ///
    /// 只读 `NativeHost::ui_scope`，**不要求文档** —— 普通插入没有 DocumentSession，
    /// 而这正是非 ARA 形态唯一能用的枚举入口。
    pub(crate) fn refresh(
        &self,
        host: &Arc<NativeHost>,
        authorized: &impl Fn() -> bool,
        adopted: &[String],
    ) -> Result<(), String> {
        self.workspace
            .lock_or_recover()
            .refresh(host, authorized, adopted)
    }

    /// 用同一轮已经枚举好的宿主清单重建 target 表（ARA 文档路径）。
    pub(crate) fn refresh_from_tracks(&self, tracks: Vec<crate::host::UiTrack>, writable: bool) {
        self.workspace
            .lock_or_recover()
            .refresh_from_tracks(tracks, writable);
    }

    /// 借出整张表做一次只读投影（呈现层用）。
    ///
    /// 【为什么是闭包而不是返回引用】锁必须留在服务里：把 `&` 交给调用方等于把
    /// "锁会活多久"交给调用方，而它的调用点里就有一段会去写时间线 —— 一旦那条
    /// 路径再回头取同一把锁，就是自锁（本仓踩过两次）。
    pub(crate) fn with_workspace<T>(&self, read: impl FnOnce(&HostMidiWorkspace) -> T) -> T {
        let workspace = self.workspace.lock_or_recover();
        read(&workspace)
    }

    /// 按 clip id 取 target；不存在时 `target_not_found`。
    pub(crate) fn target(&self, clip_id: &str) -> Result<HostMidiTarget, MidiTargetError> {
        let workspace = self.workspace.lock_or_recover();
        resolve(workspace.targets_map(), clip_id).cloned()
    }

    /// 同上，但"不存在"是 `None`（给"要不要显示这一条"这类判据用）。
    pub(crate) fn find(&self, clip_id: &str) -> Option<HostMidiTarget> {
        self.target(clip_id).ok()
    }

    /// 工作区里的轨道写目标（新建 item 用）。
    pub(crate) fn track_target(&self, bare_track_id: &str) -> Option<HostTrackTarget> {
        self.workspace.lock_or_recover().track_target(bare_track_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::reaper::MockHost;

    /// 刚建的服务是空的：没有清单就没有 target，而"没有"必须能被查询。
    #[test]
    fn a_fresh_service_has_no_targets() {
        let service = HostMidiService::default();
        assert_eq!(
            service.with_workspace(|workspace| workspace.targets().count()),
            0
        );
        assert!(service.find("host-item-{A}").is_none());
        assert!(service.track_target("track-1").is_none());
    }

    /// 未知 clip id：解析在**碰宿主之前**就给出 `target_not_found`。
    #[test]
    fn an_unknown_clip_id_never_reaches_the_host() {
        let service = HostMidiService::default();
        let error = service
            .target("hfs-ui-1-2-host-item-{B}")
            .err()
            .expect("unknown clip id must fail");
        assert_eq!(error.code(), "target_not_found");
    }

    /// 刷新一次真实（假宿主）清单：没有 MIDI API 时得到**空**工作区，而不是报错。
    ///
    /// 【为什么这条重要】"宿主没有 MIDI 接口"与"宿主说这条读不出来"是两种处境：
    /// 前者应当安静地给出空清单（界面显示"这里没有 MIDI"），后者必须报错。
    #[test]
    fn refreshing_without_a_midi_api_yields_an_empty_workspace() {
        let fixture = MockHost::new();
        fixture.enable_writer();
        fixture.enable_media();
        fixture.inventory_enabled.set(true);
        let host = Arc::new(fixture.client());
        let service = HostMidiService::default();
        service.refresh(&host, &|| true, &[]).expect("refresh");
        assert_eq!(
            service.with_workspace(|workspace| workspace.targets().count()),
            0
        );
        service
            .refresh(&host, &|| true, &[])
            .expect("refresh twice");
        assert_eq!(
            service.with_workspace(|workspace| workspace.targets().count()),
            0
        );
    }
}
