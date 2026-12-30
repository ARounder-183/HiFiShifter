//! 时间线来源账本：每条 clip / track 由哪一层产出。
//!
//! 来源不是持久化字段，而是每次合成时由各 presenter 显式登记；前端只读这份账本，
//! 不再用 `ara-item-` / `host-item-` / `capture-midi-` 前缀猜测所有权。

use hifishifter_kernel::state::TimelineState;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ClipOrigin {
    HostAudio,
    HostMidi,
    LocalAudio,
    LocalMidi,
}

impl ClipOrigin {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            ClipOrigin::HostAudio => "host_audio",
            ClipOrigin::HostMidi => "host_midi",
            ClipOrigin::LocalAudio => "local_audio",
            ClipOrigin::LocalMidi => "local_midi",
        }
    }

    pub(crate) const fn is_local(self) -> bool {
        matches!(self, ClipOrigin::LocalAudio | ClipOrigin::LocalMidi)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum TrackOrigin {
    Host,
    Local,
}

impl TrackOrigin {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            TrackOrigin::Host => "host",
            TrackOrigin::Local => "local",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TimelineOrigins {
    clips: BTreeMap<String, ClipOrigin>,
    tracks: BTreeMap<String, TrackOrigin>,
}

impl TimelineOrigins {
    pub(crate) fn clear(&mut self) {
        self.clips.clear();
        self.tracks.clear();
    }

    /// 以一份时间线为基底：未被子层覆盖的对象都属于基底层。
    pub(crate) fn seed(&mut self, timeline: &TimelineState, clip: ClipOrigin, track: TrackOrigin) {
        self.clips = timeline
            .clips
            .iter()
            .map(|item| (item.id.clone(), clip))
            .collect();
        self.tracks = timeline
            .tracks
            .iter()
            .map(|item| (item.id.clone(), track))
            .collect();
    }

    pub(crate) fn mark_clip(&mut self, id: &str, origin: ClipOrigin) {
        self.clips.insert(id.to_owned(), origin);
    }

    pub(crate) fn mark_track(&mut self, id: &str, origin: TrackOrigin) {
        self.tracks.insert(id.to_owned(), origin);
    }

    pub(crate) fn clip(&self, id: &str) -> Option<ClipOrigin> {
        self.clips.get(id).copied()
    }

    pub(crate) fn track(&self, id: &str) -> Option<TrackOrigin> {
        self.tracks.get(id).copied()
    }

    pub(crate) fn prune(&mut self, timeline: &TimelineState) {
        self.clips
            .retain(|id, _| timeline.clips.iter().any(|clip| &clip.id == id));
        self.tracks
            .retain(|id, _| timeline.tracks.iter().any(|track| &track.id == id));
    }

    /// 把来源写进时间线 JSON 载荷。未知对象不写，前端按运行形态保守回退。
    pub(crate) fn decorate(&self, payload: &mut serde_json::Value) {
        if let Some(clips) = payload["clips"].as_array_mut() {
            for clip in clips {
                let Some(id) = clip["id"].as_str() else {
                    continue;
                };
                if let Some(origin) = self.clips.get(id) {
                    clip["origin"] = serde_json::json!(origin.as_str());
                }
            }
        }
        if let Some(tracks) = payload["tracks"].as_array_mut() {
            for track in tracks {
                let Some(id) = track["id"].as_str() else {
                    continue;
                };
                if let Some(origin) = self.tracks.get(id) {
                    track["track_origin"] = serde_json::json!(origin.as_str());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timeline() -> TimelineState {
        serde_json::from_value(serde_json::json!({
            "tracks": [{"id":"t1","name":"T","order":0},{"id":"t2","name":"U","order":1}],
            "clips": [{"id":"c1","track_id":"t1","name":"A","start_sec":0.0,"length_sec":1.0}],
            "bpm": 120.0, "project_sec": 1.0
        }))
        .unwrap()
    }

    #[test]
    fn seed_marks_base_and_overrides_are_explicit() {
        let tl = timeline();
        let mut origins = TimelineOrigins::default();
        origins.seed(&tl, ClipOrigin::HostAudio, TrackOrigin::Host);
        origins.mark_clip("c1", ClipOrigin::LocalMidi);
        origins.mark_track("t2", TrackOrigin::Local);
        assert_eq!(origins.clip("c1"), Some(ClipOrigin::LocalMidi));
        assert_eq!(origins.track("t1"), Some(TrackOrigin::Host));
        assert_eq!(origins.track("t2"), Some(TrackOrigin::Local));
    }

    #[test]
    fn prune_drops_removed_objects_only() {
        let mut tl = timeline();
        let mut origins = TimelineOrigins::default();
        origins.seed(&tl, ClipOrigin::LocalAudio, TrackOrigin::Local);
        tl.clips.clear();
        origins.prune(&tl);
        assert!(origins.clip("c1").is_none());
        assert_eq!(origins.track("t1"), Some(TrackOrigin::Local));
    }

    #[test]
    fn decorate_writes_snake_case_origin_fields() {
        let tl = timeline();
        let mut origins = TimelineOrigins::default();
        origins.seed(&tl, ClipOrigin::LocalAudio, TrackOrigin::Local);
        let mut payload = tl.to_payload();
        let mut value = serde_json::to_value(&mut payload).unwrap();
        origins.decorate(&mut value);
        assert_eq!(value["clips"][0]["origin"], "local_audio");
        assert_eq!(value["tracks"][1]["track_origin"], "local");
    }
}
