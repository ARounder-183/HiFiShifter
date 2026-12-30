//! 非 ARA 形态的宿主 MIDI 工作区。
//!
//! ARA 文档会告诉我们哪些 item 属于本实例；普通 VST3 / CLAP 插入没有文档，
//! 只有 NativeHost 的 UI 清单。旧实现因此把整个 MIDI 面判成不可用。
//!
//! 本模块把 UI 清单里真正是 MIDI 的 take 收成一份稳定的 target 表。它不猜
//! 名字、不按位置匹配；target 的唯一身份是宿主 GUID。

use super::midi_target_registry::clip_id_for_item;
use super::reaper::MidiTakeSnapshot;
use super::{HostClipTarget, HostTrackTarget, NativeHost, UiItem, UiTake, UiTrack};
use hifishifter_kernel::midi_take::MidiTakeData;
use std::collections::BTreeMap;
use std::sync::Arc;

/// 一个可编辑的宿主 MIDI target。
#[derive(Clone)]
pub(crate) struct HostMidiTarget {
    pub clip_id: String,
    pub track_guid: String,
    pub item_name: String,
    pub take_name: String,
    pub start_sec: f64,
    pub length_sec: f64,
    pub playback_rate: f64,
    pub reversed: bool,
    pub writable: bool,
    pub item: UiItem,
    pub target: HostClipTarget,
    pub snapshot: Option<Arc<MidiTakeSnapshot>>,
}

impl HostMidiTarget {
    pub(crate) fn data(&self) -> Option<&MidiTakeData> {
        self.snapshot.as_ref().map(|snapshot| &snapshot.data)
    }
}

/// 非 ARA 的宿主 MIDI 工作区。
#[derive(Default)]
pub(crate) struct HostMidiWorkspace {
    tracks: Vec<UiTrack>,
    targets: BTreeMap<String, HostMidiTarget>,
}

impl HostMidiWorkspace {
    pub(crate) fn tracks(&self) -> &[UiTrack] {
        &self.tracks
    }

    pub(crate) fn targets(&self) -> impl Iterator<Item = &HostMidiTarget> {
        self.targets.values()
    }

    /// target 表本身（`midi_target_registry::resolve` 的输入）。
    pub(crate) fn targets_map(&self) -> &BTreeMap<String, HostMidiTarget> {
        &self.targets
    }

    /// 轨道写目标（新建 MIDI item 用）。`bare_track_id` 是宿主身份，不带命名空间。
    pub(crate) fn track_target(&self, bare_track_id: &str) -> Option<HostTrackTarget> {
        self.tracks
            .iter()
            .find(|track| track.id == bare_track_id)
            .map(|track| track.target.clone())
    }

    pub(crate) fn refresh(
        &mut self,
        host: &Arc<NativeHost>,
        authorized: &impl Fn() -> bool,
        adopted: &[String],
    ) -> Result<(), String> {
        // 每一轮都**整份重建**：清单是宿主对"现在有什么"的回答，缓存差异只会让
        // "用户在宿主里改了音符"这种变化被漏掉（快照参与比较才看得见，而比较一旦
        // 写漏一个字段，界面就永远停在上一轮）。重建之后所有读者看到的都是这一轮
        // 的事实。
        let tracks = host.ui_scope(authorized, adopted)?;
        self.refresh_from_tracks(tracks.tracks, host.can_write_midi());
        Ok(())
    }

    /// 用调用方已经枚举好的同一份清单重建 target 表。
    ///
    /// ARA 文档的清单刷新已经拿到了 `ui_scope`；为了 MIDI 再枚举一次宿主不仅浪费，
    /// 还可能在两次枚举之间看到不同代的轨道。这里只消费现成的 `UiTrack`。
    pub(crate) fn refresh_from_tracks(&mut self, tracks: Vec<UiTrack>, writable: bool) {
        self.targets = targets_for_tracks(&tracks, writable);
        self.tracks = tracks;
    }
}

/// 清单 → target 表。
///
/// 【为什么抽成自由函数】它是这一层的**全部判断**（哪些 take 是 MIDI、身份怎么算、
/// 名字从哪来），而刷新那一步只是"问宿主要清单"。分开之后，判断可以拿一份现成的
/// `UiTrack` 直接喂进去断言 —— 不需要一个真的 MIDI 宿主。
fn targets_for_tracks(tracks: &[UiTrack], writable: bool) -> BTreeMap<String, HostMidiTarget> {
    let mut targets = BTreeMap::new();
    for track in tracks {
        for item in &track.items {
            let Some(take) = active_or_first_take(&item.takes) else {
                continue;
            };
            // 【判据是"宿主说这是 MIDI"】空 take 的 `midi` 也是 `Some`（0 个音符
            // 仍然是 MIDI take）；而宿主没有 MIDI API 时两者都是 `None` —— 那才是
            // "这条不是 MIDI"。只用 `midi.is_some()` 会把空 take 判成音频。
            if take.midi.is_none() && !take.midi_is_midi {
                continue;
            }
            let clip_id = clip_id_for_item(&item.geometry.item_id);
            targets.insert(
                clip_id.clone(),
                HostMidiTarget {
                    clip_id,
                    track_guid: track.guid.clone(),
                    item_name: item.name.clone(),
                    take_name: take.name.clone(),
                    start_sec: item.geometry.start_sec,
                    length_sec: item.geometry.duration_sec,
                    playback_rate: item.geometry.play_rate_signed,
                    reversed: take.reversed,
                    writable,
                    item: item.clone(),
                    target: item.target.clone(),
                    snapshot: take.midi.clone(),
                },
            );
        }
    }
    targets
}

/// 一个 item 上"本实例要编辑的那条 take"。
///
/// 优先 active：轨道 FX 下它就是用户在宿主里选中的那条；宿主没报 active（枚举期间
/// 用户切换过）时退回第一条，宁可多列一条也不让整个 item 消失。
fn active_or_first_take(takes: &[UiTake]) -> Option<&UiTake> {
    takes
        .iter()
        .find(|take| take.active)
        .or_else(|| takes.first())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::reaper::MockHost;

    fn midi_snapshot(notes: &[f64]) -> Arc<MidiTakeSnapshot> {
        let notes = notes
            .iter()
            .map(|pitch| hifishifter_kernel::midi_import::MidiNoteEvent {
                start_sec: 0.0,
                end_sec: 0.5,
                note: *pitch as f32,
                velocity: 100,
                channel: 0,
                muted: false,
                release_velocity: 0,
            })
            .collect();
        let mut data = MidiTakeData::new_midi_take(notes, 1.0, "take".into());
        data.refresh_hash();
        Arc::new(MidiTakeSnapshot {
            host_token: None,
            data,
            read_path: crate::host::reaper::MidiReadPath::EventTable,
        })
    }

    /// 清单里的一条轨道（真实夹具：几何 / GUID 都由假宿主给）。
    fn track_from_host() -> (Arc<NativeHost>, UiTrack) {
        let fixture = MockHost::new();
        fixture.enable_writer();
        fixture.enable_media();
        fixture.inventory_enabled.set(true);
        let host = Arc::new(fixture.client());
        let track = host.ui_track(&|| true).expect("track");
        (host, track)
    }

    /// 空 take 也是 MIDI：`midi` 有快照、0 个音符，必须成为 target。
    #[test]
    fn an_empty_midi_take_is_still_a_target() {
        let (_host, mut track) = track_from_host();
        let item_guid = track.items[0].geometry.item_id.clone();
        let take = &mut track.items[0].takes[0];
        take.midi_is_midi = true;
        take.midi = Some(midi_snapshot(&[]));

        let targets = targets_for_tracks(&[track], true);
        assert_eq!(targets.len(), 1);
        let target = targets.values().next().unwrap();
        assert_eq!(target.clip_id, clip_id_for_item(&item_guid));
        assert_eq!(target.data().map(|data| data.notes.len()), Some(0));
        assert!(target.writable);
    }

    /// 音频 item 不是 target：宿主没报 MIDI 时它必须**消失**，而不是变成一个空 MIDI 块。
    #[test]
    fn an_audio_item_is_not_a_target() {
        let (_host, track) = track_from_host();
        assert!(targets_for_tracks(&[track], true).is_empty());
    }

    /// 多条 take 时取 active 那一条：否则编辑会写进用户没在看的 take。
    #[test]
    fn the_active_take_is_the_target() {
        let fixture = MockHost::new();
        fixture.enable_writer();
        fixture.enable_media();
        fixture.enable_takes(1);
        let host = Arc::new(fixture.client());
        let mut track = host.ui_track(&|| true).expect("track");
        // 每条 take 的音符各不相同：选错了 take，读回来的音高就不是 active 那条的。
        for (index, take) in track.items[0].takes.iter_mut().enumerate() {
            take.midi_is_midi = true;
            take.midi = Some(midi_snapshot(&[60.0 + index as f64]));
        }
        let active_pitch = track.items[0]
            .takes
            .iter()
            .position(|take| take.active)
            .expect("active take") as f64
            + 60.0;

        let targets = targets_for_tracks(&[track], false);
        assert_eq!(targets.len(), 1);
        let data = targets.values().next().unwrap().data().expect("midi data");
        assert_eq!(data.notes.len(), 1);
        assert_eq!(data.notes[0].note, active_pitch as f32);
    }

    /// 刷新一次真实（假宿主）清单：没有 MIDI API 时工作区为空。
    #[test]
    fn refreshing_without_midi_api_keeps_an_empty_workspace() {
        let (host, _track) = track_from_host();
        let mut workspace = HostMidiWorkspace::default();
        workspace.refresh(&host, &|| true, &[]).expect("refresh");
        assert_eq!(workspace.targets().count(), 0);
        assert!(workspace.targets_map().is_empty());
    }
}
