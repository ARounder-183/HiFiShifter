//! 宿主 MIDI 命令面：**一个 target 表，两套适配器**。
//!
//! 两套适配器指的不是两个类型，而是两种"这条 MIDI 属于谁"的来源：
//!
//! * ARA：`DocumentSession` 告诉我们哪些 item 被本实例认领；
//! * Capture（普通 VST3 / CLAP 插入）：没有文档，只有 `NativeHost` 的 UI 清单。
//!
//! 【为什么要有这一层】命令层此前每条命令各自回答三个问题："这个 clip 是谁"、
//! "能不能写"、"写完要不要再读一次"。三个答案各写一遍，于是同一条 take 在
//! `get_midi_take` 里可读、在 `edit_midi_take` 里"不存在"，用户看到的是
//! "打开正常、一改就说找不到"。把三个答案收进一个服务之后，命令层只剩"要什么"。
//!
//! 铁律（与计划 §1.1 逐条对应）：
//!
//! 1. 命令层不再自己 `strip_prefix`；换算走 [`super::midi_target_registry`]。
//! 2. `read` 三态：`Ok(Some)` 读到了（**空 take 也是 Some**）、`Ok(None)` 不是 MIDI、
//!    `Err` 宿主说是 MIDI 但读不出来。把空 take 压成 `None` 会让"清空音符"变成
//!    "这条 take 不存在"，用户再也画不进第二个音符。
//! 3. `write` 返回**写后回读**的快照；调用方不得自己再读一次（第二次读会把
//!    "我写的"和"宿主现在的"混成两份真值）。
//! 4. 所有宿主调用继续经过 checked 授权（`authorized`）与宿主线程纪律 —— 这一层
//!    不自己起线程，也不自己判"能不能写"，只把宿主的话原样传上去。

use super::midi_target_registry::{resolve, MidiTargetError};
use super::midi_workspace::{HostMidiTarget, HostMidiWorkspace};
use super::reaper::{expression_round_trip, HostTrackTarget, MidiTakeSnapshot, NativeHost};
use crate::sync::MutexExt;
use hifishifter_kernel::midi_take::{ExpressionRoundTrip, MidiTakeData};
use std::sync::{Arc, Mutex};

/// 一次读到的宿主 MIDI 内容。
///
/// 【为什么把 target 一起带回来】快照的读者（命令层）几乎总要先回答"这是谁的"：
/// 写回的目标、撤销块的归属、界面上显示的名字。分开取会让"读到了内容但目标已经
/// 换了"变成一个可表达的状态 —— 那正是这一轮要消掉的那类中间态。
pub(crate) struct HostMidiSnapshot {
    pub target: HostMidiTarget,
    pub data: MidiTakeData,
    /// 宿主的变更令牌；`None` = 宿主没有提供（空 take / 版本差异）。
    pub host_token: Option<String>,
    /// 规范化内容的 CAS 令牌（`MidiTakeData::content_hash`）。
    pub content_hash: String,
    /// 这次读回的表达事件覆盖度（SysEx / Meta / 未知事件能否原样写回）。
    pub expression_round_trip: ExpressionRoundTrip,
}

impl HostMidiSnapshot {
    fn new(target: HostMidiTarget, data: MidiTakeData, host_token: Option<String>) -> Self {
        let expression_round_trip = expression_round_trip(&data);
        Self {
            target,
            content_hash: data.content_hash.clone(),
            data,
            host_token,
            expression_round_trip,
        }
    }
}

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
    /// 清单内容的代次：内容不变就不推进（见 `HostMidiWorkspace::refresh`）。
    pub(crate) fn revision(&self) -> u64 {
        self.workspace.lock_or_recover().revision()
    }

    /// 当前可编辑的宿主 MIDI target（按 clip id 排序，稳定）。
    pub(crate) fn inventory(&self) -> Vec<HostMidiTarget> {
        self.workspace.lock_or_recover().targets().cloned().collect()
    }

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

    /// 工作区里缓存的快照（空 take 也返回 `Some`）。
    pub(crate) fn snapshot(&self, clip_id: &str) -> Option<Arc<MidiTakeSnapshot>> {
        self.workspace
            .lock_or_recover()
            .target_for_clip(clip_id)
            .and_then(|target| target.snapshot.clone())
    }

    /// 工作区里的轨道写目标（新建 item 用）。
    pub(crate) fn track_target(&self, bare_track_id: &str) -> Option<HostTrackTarget> {
        self.workspace
            .lock_or_recover()
            .track_target(bare_track_id)
    }

    /// 读一条 take。三态见模块文档第 2 条。
    pub(crate) fn read(
        &self,
        clip_id: &str,
        authorized: &impl Fn() -> bool,
    ) -> Result<Option<HostMidiSnapshot>, String> {
        let target = self.target(clip_id).map_err(|error| error.to_string())?;
        let Some(snapshot) = target.target.read_midi_take(authorized)? else {
            return Ok(None);
        };
        Ok(Some(HostMidiSnapshot::new(
            target,
            snapshot.data.clone(),
            snapshot.host_token.clone(),
        )))
    }

    /// 写一条 take，并把**写后回读**的结果交回去（模块文档第 3 条）。
    pub(crate) fn write(
        &self,
        clip_id: &str,
        data: &MidiTakeData,
        authorized: &impl Fn() -> bool,
    ) -> Result<HostMidiSnapshot, String> {
        let target = self.target(clip_id).map_err(|error| error.to_string())?;
        target.target.write_midi_take(data, authorized)?;
        let snapshot = target
            .target
            .read_midi_take(authorized)?
            .ok_or("host midi take is unavailable after write")?;
        Ok(HostMidiSnapshot::new(
            target,
            snapshot.data.clone(),
            snapshot.host_token.clone(),
        ))
    }

    /// 在一条宿主轨道上新建 MIDI item，返回宿主 GUID。
    ///
    /// undo block 由调用方开（宿主撤销栈是**工程级**的，服务不替它决定边界）。
    pub(crate) fn create(
        &self,
        track: &HostTrackTarget,
        start_sec: f64,
        length_sec: f64,
        data: &MidiTakeData,
        name: &str,
        authorized: &impl Fn() -> bool,
    ) -> Result<String, String> {
        track.create_midi_item(start_sec, length_sec, data, name, authorized)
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
        assert!(service.inventory().is_empty());
        assert_eq!(service.revision(), 0);
        assert!(service.snapshot("host-item-{A}").is_none());
        assert!(service.track_target("track-1").is_none());
    }

    /// 未知 clip id：读 / 写都在**碰宿主之前**给出 `target_not_found`。
    #[test]
    fn an_unknown_clip_id_never_reaches_the_host() {
        let service = HostMidiService::default();
        let authorized = || true;
        let read = service.read("hfs-ui-1-2-host-item-{B}", &authorized);
        assert_eq!(read.err().as_deref(), Some("target_not_found"));
        let data = MidiTakeData::default();
        let write = service.write("host-item-{B}", &data, &authorized);
        assert_eq!(write.err().as_deref(), Some("target_not_found"));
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
        assert!(service.inventory().is_empty());
        assert_eq!(service.revision(), 0, "空清单不推进代次");
        service.refresh(&host, &|| true, &[]).expect("refresh twice");
        assert_eq!(service.revision(), 0, "内容不变不推进代次");
    }
}
