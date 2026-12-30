//! 插件自有时间线层：Capture 的本地音频编排与所有形态的本地 MIDI/轨道。
//!
//! 这些对象不属于宿主：没有 region、没有宿主 item、没有宿主 undo。它们随
//! `CaptureEdits`（Capture）或 `EditState.local_timeline`（ARA）持久化，并在每次
//! 时间线合成时叠加到宿主层之上。

use crate::state_channel::ClipLocalState;
use hifishifter_kernel::midi_take::MidiTakeData;
use hifishifter_kernel::state::model::PitchAnalysisAlgo;
use hifishifter_kernel::state::{Clip, TimelineState, Track};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const LOCAL_TIMELINE_SCHEMA: u32 = 1;
pub(crate) const LOCAL_MIDI_CLIP_PREFIX: &str = "local-midi-";
pub(crate) const LOCAL_AUDIO_CLIP_PREFIX: &str = "local-audio-";
pub(crate) const LOCAL_TRACK_PREFIX: &str = "local-track-";
/// 旧版本 Capture 的本地 MIDI id 前缀；读入后继续保留 id，以便旧工程中的引用
/// （音高来源的“取自”、参数选择）仍能命中。
pub(crate) const LEGACY_CAPTURE_MIDI_PREFIX: &str = "capture-midi-";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct LocalTimeline {
    #[serde(default)]
    pub schema: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tracks: Vec<LocalTrack>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub midi_clips: Vec<LocalMidiClip>,
    #[serde(default, skip_serializing_if = "CaptureArrangement::is_empty")]
    pub capture: CaptureArrangement,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub removed_tracks: BTreeSet<String>,
}

impl LocalTimeline {
    pub(crate) fn is_empty(&self) -> bool {
        self.tracks.is_empty()
            && self.midi_clips.is_empty()
            && self.capture.is_empty()
            && self.removed_tracks.is_empty()
    }

    /// 本地层载荷的硬上限：组件 state 只收元数据与 MIDI 音符，不收 PCM/波形。
    pub(crate) fn validate_budget(&self) -> Result<(), String> {
        if self.tracks.len() > 512 {
            return Err("local track budget exceeded".into());
        }
        if self.midi_clips.len() > 4096 {
            return Err("local MIDI clip budget exceeded".into());
        }
        let notes: usize = self
            .midi_clips
            .iter()
            .map(|clip| clip.take.notes.len())
            .sum();
        if notes > 262_144 {
            return Err("local MIDI note budget exceeded".into());
        }
        if self.capture.extra_clips.len() > 4096 {
            return Err("capture clip budget exceeded".into());
        }
        Ok(())
    }

    pub(crate) fn normalize_schema(&mut self) {
        if self.schema == 0 {
            self.schema = LOCAL_TIMELINE_SCHEMA;
        }
    }

    /// 去掉会话命名空间，得到稳定 id（写盘前 / 解码后）。
    pub(crate) fn stabilize(&mut self, namespace: &str) {
        for track in &mut self.tracks {
            track.id = strip_ns(&track.id, namespace);
            track.parent_id = track.parent_id.take().map(|id| strip_ns(&id, namespace));
        }
        for clip in &mut self.midi_clips {
            clip.id = strip_ns(&clip.id, namespace);
            clip.track_id = strip_ns(&clip.track_id, namespace);
        }
        self.capture.stabilize(namespace);
        let old = std::mem::take(&mut self.removed_tracks);
        for id in old {
            self.removed_tracks.insert(strip_ns(&id, namespace));
        }
    }

    /// 绑定到当前会话的命名空间。
    pub(crate) fn bind_to_namespace(&mut self, namespace: &str) {
        for track in &mut self.tracks {
            track.id = bind_ns(&track.id, namespace);
            track.parent_id = track.parent_id.take().map(|id| bind_ns(&id, namespace));
        }
        for clip in &mut self.midi_clips {
            clip.id = bind_ns(&clip.id, namespace);
            clip.track_id = bind_ns(&clip.track_id, namespace);
        }
        self.capture.bind_to_namespace(namespace);
        let old = std::mem::take(&mut self.removed_tracks);
        for id in old {
            self.removed_tracks.insert(bind_ns(&id, namespace));
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct LocalTrack {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub order: i32,
    #[serde(default)]
    pub muted: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default = "default_volume")]
    pub volume: f32,
    #[serde(default)]
    pub compose_enabled: bool,
    #[serde(default)]
    pub pitch_analysis_algo: PitchAnalysisAlgo,
    #[serde(default)]
    pub color: String,
}

fn default_volume() -> f32 {
    1.0
}

impl LocalTrack {
    pub(crate) fn from_track(track: &Track) -> Self {
        Self {
            id: track.id.clone(),
            name: track.name.clone(),
            parent_id: track.parent_id.clone(),
            order: track.order,
            muted: track.muted,
            solo: track.solo,
            volume: track.volume,
            compose_enabled: track.compose_enabled,
            pitch_analysis_algo: track.pitch_analysis_algo.clone(),
            color: track.color.clone(),
        }
    }

    pub(crate) fn to_track(&self) -> Track {
        Track {
            id: self.id.clone(),
            name: self.name.clone(),
            parent_id: self.parent_id.clone(),
            order: self.order,
            muted: self.muted,
            solo: self.solo,
            volume: self.volume,
            compose_enabled: self.compose_enabled,
            pitch_analysis_algo: self.pitch_analysis_algo.clone(),
            color: self.color.clone(),
        }
    }

    pub(crate) fn apply_to(&self, track: &mut Track) {
        track.name = self.name.clone();
        track.parent_id = self.parent_id.clone();
        track.order = self.order;
        track.muted = self.muted;
        track.solo = self.solo;
        track.volume = self.volume;
        track.compose_enabled = self.compose_enabled;
        track.pitch_analysis_algo = self.pitch_analysis_algo.clone();
        track.color = self.color.clone();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LocalMidiClip {
    pub id: String,
    pub track_id: String,
    pub name: String,
    pub start_sec: f64,
    pub length_sec: f64,
    pub take: MidiTakeData,
    #[serde(default)]
    pub state: ClipLocalState,
}

impl LocalMidiClip {
    pub(crate) fn from_clip(clip: &Clip) -> Option<Self> {
        let take = clip.midi_take.clone()?;
        Some(Self {
            id: clip.id.clone(),
            track_id: clip.track_id.clone(),
            name: clip.name.clone(),
            start_sec: clip.start_sec,
            length_sec: clip.length_sec,
            take,
            state: ClipLocalState {
                color: Some(clip.color.clone()),
                formant_morph: clip.formant_morph.clone(),
                muted: Some(clip.muted),
                take_gain: Some(clip.gain),
                item_gain: Some(clip.clip_gain),
                fade_in_sec: Some(clip.fade_in_sec),
                fade_out_sec: Some(clip.fade_out_sec),
                fade_in_shape: Some(clip.fade_in_shape),
                fade_out_shape: Some(clip.fade_out_shape),
                fade_in_dir: Some(clip.fade_in_dir),
                fade_out_dir: Some(clip.fade_out_dir),
                fade_in_s: Some(clip.fade_in_s),
                fade_out_s: Some(clip.fade_out_s),
                name: Some(clip.name.clone()),
                group_id: clip.group_id.clone(),
            },
        })
    }

    /// 叠加到时间线：缺轨时按本地轨补一条，已有同 id clip 则更新内容与状态。
    pub(crate) fn apply_to_timeline(&self, timeline: &mut TimelineState) {
        if !timeline
            .tracks
            .iter()
            .any(|track| track.id == self.track_id)
        {
            if let Ok(track) = serde_json::from_value::<Track>(serde_json::json!({
                "id": self.track_id,
                "name": self.track_id,
                "order": timeline.tracks.len() as i32,
                "compose_enabled": true,
            })) {
                timeline.tracks.push(track);
            }
        }
        if !timeline.clips.iter().any(|clip| clip.id == self.id) {
            let new_id = timeline.add_clip(
                Some(self.track_id.clone()),
                Some(self.name.clone()),
                Some(self.start_sec),
                Some(self.length_sec.max(0.01)),
                None,
            );
            if let Some(created) = timeline.clips.iter_mut().find(|clip| clip.id == new_id) {
                created.id = self.id.clone();
            }
            if timeline.selected_clip_id.as_deref() == Some(new_id.as_str()) {
                timeline.selected_clip_id = Some(self.id.clone());
            }
        }
        if let Some(clip) = timeline.clips.iter_mut().find(|clip| clip.id == self.id) {
            clip.track_id = self.track_id.clone();
            clip.name = self.name.clone();
            clip.start_sec = self.start_sec;
            clip.length_sec = self.length_sec.max(0.01);
            clip.set_midi_take(self.take.clone());
            clip.source_path = None;
            clip.source_path_relative = None;
            clip.color = self.state.color.clone().unwrap_or_else(|| "blue".into());
            clip.muted = self.state.muted.unwrap_or(false);
            clip.gain = self.state.take_gain.unwrap_or(1.0);
            clip.clip_gain = self.state.item_gain.unwrap_or(1.0);
            clip.fade_in_sec = self.state.fade_in_sec.unwrap_or(0.0);
            clip.fade_out_sec = self.state.fade_out_sec.unwrap_or(0.0);
            clip.fade_in_shape = self.state.fade_in_shape.unwrap_or(0.0);
            clip.fade_out_shape = self.state.fade_out_shape.unwrap_or(0.0);
            clip.fade_in_dir = self.state.fade_in_dir.unwrap_or(0.0);
            clip.fade_out_dir = self.state.fade_out_dir.unwrap_or(0.0);
            clip.fade_in_s = self.state.fade_in_s.unwrap_or(0.0);
            clip.fade_out_s = self.state.fade_out_s.unwrap_or(0.0);
            clip.formant_morph = self.state.formant_morph.clone();
            clip.group_id = self.state.group_id.clone();
            clip.normalize_takes();
        }
        timeline.project_sec = timeline
            .project_sec
            .max(self.start_sec + self.length_sec.max(0.01));
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct CaptureArrangement {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub edits: BTreeMap<CaptureClipKey, CaptureClipEdit>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub tombstones: BTreeSet<CaptureClipKey>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_clips: Vec<LocalAudioClip>,
}

impl CaptureArrangement {
    pub(crate) fn is_empty(&self) -> bool {
        self.edits.is_empty() && self.tombstones.is_empty() && self.extra_clips.is_empty()
    }

    pub(crate) fn stabilize(&mut self, namespace: &str) {
        let old = std::mem::take(&mut self.edits);
        for (key, edit) in old {
            let mut key = key;
            key.clip_id = strip_ns(&key.clip_id, namespace);
            self.edits.insert(key, edit);
        }
        let old = std::mem::take(&mut self.tombstones);
        for mut key in old {
            key.clip_id = strip_ns(&key.clip_id, namespace);
            self.tombstones.insert(key);
        }
        for clip in &mut self.extra_clips {
            clip.id = strip_ns(&clip.id, namespace);
            clip.track_id = strip_ns(&clip.track_id, namespace);
        }
    }

    pub(crate) fn bind_to_namespace(&mut self, namespace: &str) {
        let old = std::mem::take(&mut self.edits);
        for (key, edit) in old {
            let mut key = key;
            key.clip_id = bind_ns(&key.clip_id, namespace);
            self.edits.insert(key, edit);
        }
        let old = std::mem::take(&mut self.tombstones);
        for mut key in old {
            key.clip_id = bind_ns(&key.clip_id, namespace);
            self.tombstones.insert(key);
        }
        for clip in &mut self.extra_clips {
            clip.id = bind_ns(&clip.id, namespace);
            clip.track_id = bind_ns(&clip.track_id, namespace);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct CaptureClipKey {
    pub clip_id: String,
    #[serde(default)]
    pub content_generation: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct CaptureClipEdit {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub track_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_start_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_end_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playback_rate: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reversed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<ClipLocalState>,
}

impl CaptureClipEdit {
    pub(crate) fn from_clip(clip: &Clip) -> Self {
        Self {
            track_id: Some(clip.track_id.clone()),
            start_sec: Some(clip.start_sec),
            length_sec: Some(clip.length_sec),
            source_start_sec: Some(clip.source_start_sec),
            source_end_sec: Some(clip.source_end_sec),
            playback_rate: Some(clip.playback_rate),
            loop_enabled: Some(clip.loop_enabled),
            reversed: Some(clip.reversed),
            state: Some(ClipLocalState {
                color: Some(clip.color.clone()),
                formant_morph: clip.formant_morph.clone(),
                muted: Some(clip.muted),
                take_gain: Some(clip.gain),
                item_gain: Some(clip.clip_gain),
                fade_in_sec: Some(clip.fade_in_sec),
                fade_out_sec: Some(clip.fade_out_sec),
                fade_in_shape: Some(clip.fade_in_shape),
                fade_out_shape: Some(clip.fade_out_shape),
                fade_in_dir: Some(clip.fade_in_dir),
                fade_out_dir: Some(clip.fade_out_dir),
                fade_in_s: Some(clip.fade_in_s),
                fade_out_s: Some(clip.fade_out_s),
                name: Some(clip.name.clone()),
                group_id: clip.group_id.clone(),
            }),
        }
    }

    pub(crate) fn apply_to(&self, clip: &mut Clip) {
        if let Some(track_id) = &self.track_id {
            clip.track_id = track_id.clone();
        }
        if let Some(value) = self.start_sec {
            clip.start_sec = value;
        }
        if let Some(value) = self.length_sec {
            clip.length_sec = value;
        }
        if let Some(value) = self.source_start_sec {
            clip.source_start_sec = value;
        }
        if let Some(value) = self.source_end_sec {
            clip.source_end_sec = value;
        }
        if let Some(value) = self.playback_rate {
            clip.playback_rate = value;
        }
        if let Some(value) = self.loop_enabled {
            clip.loop_enabled = value;
        }
        if let Some(value) = self.reversed {
            clip.reversed = value;
        }
        if let Some(state) = &self.state {
            apply_clip_local_state(clip, state);
        }
        clip.normalize_takes();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LocalAudioClip {
    pub id: String,
    pub track_id: String,
    #[serde(default)]
    pub name: String,
    pub start_sec: f64,
    pub length_sec: f64,
    /// 捕获内容 id（`capture://...`）。加载时用 CaptureStore 的源表校验。
    pub source_id: String,
    pub source_start_sec: f64,
    pub source_end_sec: f64,
    #[serde(default = "default_volume")]
    pub playback_rate: f32,
    #[serde(default)]
    pub loop_enabled: bool,
    #[serde(default)]
    pub reversed: bool,
    #[serde(default)]
    pub state: ClipLocalState,
}

impl LocalAudioClip {
    pub(crate) fn from_clip(clip: &Clip) -> Self {
        Self {
            id: clip.id.clone(),
            track_id: clip.track_id.clone(),
            name: clip.name.clone(),
            start_sec: clip.start_sec,
            length_sec: clip.length_sec,
            source_id: clip.content_id.clone().unwrap_or_default(),
            source_start_sec: clip.source_start_sec,
            source_end_sec: clip.source_end_sec,
            playback_rate: clip.playback_rate,
            loop_enabled: clip.loop_enabled,
            reversed: clip.reversed,
            state: ClipLocalState {
                color: Some(clip.color.clone()),
                formant_morph: clip.formant_morph.clone(),
                muted: Some(clip.muted),
                take_gain: Some(clip.gain),
                item_gain: Some(clip.clip_gain),
                fade_in_sec: Some(clip.fade_in_sec),
                fade_out_sec: Some(clip.fade_out_sec),
                fade_in_shape: Some(clip.fade_in_shape),
                fade_out_shape: Some(clip.fade_out_shape),
                fade_in_dir: Some(clip.fade_in_dir),
                fade_out_dir: Some(clip.fade_out_dir),
                fade_in_s: Some(clip.fade_in_s),
                fade_out_s: Some(clip.fade_out_s),
                name: Some(clip.name.clone()),
                group_id: clip.group_id.clone(),
            },
        }
    }

    /// 把本地音频片段叠回时间线。源在 CaptureStore 里必须仍存在。
    pub(crate) fn apply_to_timeline(
        &self,
        timeline: &mut TimelineState,
        sources: &BTreeSet<String>,
    ) -> bool {
        if !self.source_id.is_empty() && !sources.contains(&self.source_id) {
            log::warn!(
                "[capture] dropping local audio clip {}: source {} is gone",
                self.id,
                self.source_id
            );
            return false;
        }
        if !timeline
            .tracks
            .iter()
            .any(|track| track.id == self.track_id)
        {
            if let Ok(track) = serde_json::from_value::<Track>(serde_json::json!({
                "id": self.track_id,
                "name": self.track_id,
                "order": timeline.tracks.len() as i32,
                "compose_enabled": true,
            })) {
                timeline.tracks.push(track);
            }
        }
        if !timeline.clips.iter().any(|clip| clip.id == self.id) {
            let new_id = timeline.add_clip(
                Some(self.track_id.clone()),
                Some(self.name.clone()),
                Some(self.start_sec),
                Some(self.length_sec.max(0.01)),
                None,
            );
            if let Some(created) = timeline.clips.iter_mut().find(|clip| clip.id == new_id) {
                created.id = self.id.clone();
            }
            if timeline.selected_clip_id.as_deref() == Some(new_id.as_str()) {
                timeline.selected_clip_id = Some(self.id.clone());
            }
        }
        if let Some(clip) = timeline.clips.iter_mut().find(|clip| clip.id == self.id) {
            clip.track_id = self.track_id.clone();
            clip.name = self.name.clone();
            clip.start_sec = self.start_sec;
            clip.length_sec = self.length_sec.max(0.01);
            clip.content_id = Some(self.source_id.clone());
            clip.source_path = Some(self.source_id.clone());
            clip.source_start_sec = self.source_start_sec;
            clip.source_end_sec = self.source_end_sec;
            clip.playback_rate = self.playback_rate;
            clip.loop_enabled = self.loop_enabled;
            clip.reversed = self.reversed;
            if let Some(take) = clip.takes.first_mut() {
                take.source_path = Some(self.source_id.clone());
                take.content_id = Some(self.source_id.clone());
                take.source_start_sec = self.source_start_sec;
                take.source_end_sec = self.source_end_sec;
                take.playback_rate = self.playback_rate;
                take.loop_enabled = self.loop_enabled;
                take.reversed = self.reversed;
            }
            apply_clip_local_state(clip, &self.state);
            clip.normalize_takes();
        }
        timeline.project_sec = timeline.project_sec.max(self.start_sec + self.length_sec);
        true
    }
}

pub(crate) fn apply_clip_local_state(clip: &mut Clip, state: &ClipLocalState) {
    if let Some(value) = &state.color {
        clip.color = value.clone();
    }
    if let Some(value) = &state.formant_morph {
        clip.formant_morph = Some(value.clone());
    }
    if let Some(value) = state.muted {
        clip.muted = value;
    }
    if let Some(value) = state.take_gain {
        clip.gain = value;
    }
    if let Some(value) = state.item_gain {
        clip.clip_gain = value;
    }
    if let Some(value) = state.fade_in_sec {
        clip.fade_in_sec = value;
    }
    if let Some(value) = state.fade_out_sec {
        clip.fade_out_sec = value;
    }
    if let Some(value) = state.fade_in_shape {
        clip.fade_in_shape = value;
    }
    if let Some(value) = state.fade_out_shape {
        clip.fade_out_shape = value;
    }
    if let Some(value) = state.fade_in_dir {
        clip.fade_in_dir = value;
    }
    if let Some(value) = state.fade_out_dir {
        clip.fade_out_dir = value;
    }
    if let Some(value) = state.fade_in_s {
        clip.fade_in_s = value;
    }
    if let Some(value) = state.fade_out_s {
        clip.fade_out_s = value;
    }
    if let Some(value) = &state.name {
        clip.name = value.clone();
    }
    clip.group_id = state.group_id.clone();
}

/// 把 Capture 本地层叠到 CaptureStore 的默认投影上。
///
/// `generations` 是 content id → 内容指纹；编辑键带内容代次，素材换代后旧编辑自动失效。
pub(crate) fn apply_capture_local(
    timeline: &mut TimelineState,
    local: &mut LocalTimeline,
    generations: &std::collections::HashMap<String, u64>,
) {
    // 1. 本地轨：更新/补齐；被删除的本地轨移除。
    for track in &local.tracks {
        if let Some(existing) = timeline.tracks.iter_mut().find(|item| item.id == track.id) {
            track.apply_to(existing);
        } else {
            timeline.tracks.push(track.to_track());
        }
    }
    timeline
        .tracks
        .retain(|track| !local.removed_tracks.contains(&track.id));
    // 2. 捕获默认片段的字段级编辑 / 墓碑。
    let mut stale_keys: Vec<CaptureClipKey> = Vec::new();
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();
    for clip in &mut timeline.clips {
        if clip.midi_take.is_some() {
            continue;
        }
        let bare = clip.id.clone();
        if bare.starts_with(LOCAL_AUDIO_CLIP_PREFIX) {
            continue;
        }
        seen_ids.insert(bare.clone());
        let generation = generations
            .get(clip.content_id.as_deref().unwrap_or_default())
            .copied()
            .or_else(|| clip.source_file_fingerprint)
            .unwrap_or(0);
        clip.source_file_fingerprint = Some(generation);
        let key = CaptureClipKey {
            clip_id: bare.clone(),
            content_generation: generation,
        };
        if local.capture.tombstones.contains(&key) {
            clip.length_sec = 0.0;
            clip.muted = true;
            continue;
        }
        if let Some(edit) = local.capture.edits.get(&key) {
            edit.apply_to(clip);
        }
    }
    // 同一 clip id 上其它代次的编辑是旧内容，清掉；不套到新内容上。
    for key in local.capture.edits.keys() {
        if seen_ids.contains(&key.clip_id)
            && !timeline.clips.iter().any(|clip| {
                clip.id == key.clip_id && content_generation_of(clip) == key.content_generation
            })
        {
            stale_keys.push(key.clone());
        }
    }
    for key in local.capture.tombstones.iter() {
        if seen_ids.contains(&key.clip_id)
            && !timeline.clips.iter().any(|clip| {
                clip.id == key.clip_id && content_generation_of(clip) == key.content_generation
            })
        {
            stale_keys.push(key.clone());
        }
    }
    for key in &stale_keys {
        local.capture.edits.remove(key);
        local.capture.tombstones.remove(key);
    }
    // 墓碑：把默认片段从时间线上真正移除（前面只标了静音占位）。
    timeline.clips.retain(|clip| {
        if clip.midi_take.is_some() {
            return true;
        }
        let generation = generations
            .get(clip.content_id.as_deref().unwrap_or_default())
            .copied()
            .or_else(|| clip.source_file_fingerprint)
            .unwrap_or(0);
        !local.capture.tombstones.contains(&CaptureClipKey {
            clip_id: clip.id.clone(),
            content_generation: generation,
        })
    });
    // 3. 额外片段（split/duplicate/复制）。源必须仍在捕获存储里。
    local.capture.extra_clips.retain(|extra| {
        if !extra.source_id.is_empty() && !generations.contains_key(&extra.source_id) {
            log::warn!(
                "[capture] dropping local audio clip {}: source {} is gone",
                extra.id,
                extra.source_id
            );
            return false;
        }
        let mut extra = extra.clone();
        if let Some(generation) = generations.get(&extra.source_id) {
            extra.state.group_id = extra.state.group_id.clone();
            let _ = generation;
        }
        extra.apply_to_timeline(timeline, &generations.keys().cloned().collect());
        true
    });
    // 4. 本地 MIDI。
    for clip in &local.midi_clips {
        clip.apply_to_timeline(timeline);
    }
    timeline
        .clips
        .sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    timeline.project_sec = timeline
        .clips
        .iter()
        .map(|clip| clip.start_sec + clip.length_sec)
        .fold(0.0_f64, f64::max);
}

/// 从当前时间线抽出本地层（稳定 id 由调用方给命名空间后再 strip）。
pub(crate) fn extract_local_layer(
    timeline: &TimelineState,
    namespace: &str,
    capture: CaptureArrangement,
) -> LocalTimeline {
    let mut local = LocalTimeline {
        schema: LOCAL_TIMELINE_SCHEMA,
        tracks: timeline.tracks.iter().map(LocalTrack::from_track).collect(),
        midi_clips: timeline
            .clips
            .iter()
            .filter(|clip| clip.midi_take.is_some())
            // 只收插件自有的 MIDI 片段；宿主 MIDI item（id 前缀不同）不属于 Capture 存档。
            .filter(|clip| {
                let bare = strip_ns(&clip.id, namespace);
                bare.starts_with(LOCAL_MIDI_CLIP_PREFIX)
                    || bare.starts_with(LEGACY_CAPTURE_MIDI_PREFIX)
            })
            .filter_map(LocalMidiClip::from_clip)
            .collect(),
        capture,
        removed_tracks: BTreeSet::new(),
    };
    local.stabilize(namespace);
    local
}

pub(crate) fn clip_is_local_midi(clip: &Clip) -> bool {
    clip.midi_take.is_some()
}

pub(crate) fn clip_is_local_audio(clip: &Clip, namespace: &str) -> bool {
    let bare = strip_ns(&clip.id, namespace);
    bare.starts_with(LOCAL_AUDIO_CLIP_PREFIX)
}

pub(crate) fn content_generation_of(clip: &Clip) -> u64 {
    clip.source_file_fingerprint.unwrap_or_else(|| {
        clip.content_id
            .as_deref()
            .map(hifishifter_kernel::pitch_clip::content_generation)
            .unwrap_or(0)
    })
}

/// 更新 Capture 编排：只记录本轮命令实际触碰的默认片段 / 额外片段 / 墓碑。
pub(crate) fn sync_capture_arrangement(
    before: &TimelineState,
    after: &TimelineState,
    namespace: &str,
    arrangement: &mut CaptureArrangement,
) {
    let strip = |id: &str| strip_ns(id, namespace);
    let before_by_id: BTreeMap<&str, &Clip> = before
        .clips
        .iter()
        .map(|clip| (clip.id.as_str(), clip))
        .collect();
    let after_by_id: BTreeMap<&str, &Clip> = after
        .clips
        .iter()
        .map(|clip| (clip.id.as_str(), clip))
        .collect();
    // 新增/变更的默认捕获片段：记录字段级快照（全字段）。
    for clip in &after.clips {
        let bare = strip(&clip.id);
        if clip.midi_take.is_some() {
            continue;
        }
        if bare.starts_with("capture-clip-") {
            let previous = before_by_id.get(clip.id.as_str()).copied();
            if previous.is_none_or(|old| !same_clip_geometry_and_state(old, clip)) {
                let key = CaptureClipKey {
                    clip_id: clip.id.clone(),
                    content_generation: content_generation_of(clip),
                };
                arrangement.tombstones.remove(&key);
                arrangement
                    .edits
                    .insert(key, CaptureClipEdit::from_clip(clip));
            }
        } else if bare.starts_with(LOCAL_AUDIO_CLIP_PREFIX) {
            let extra = LocalAudioClip::from_clip(clip);
            if let Some(slot) = arrangement
                .extra_clips
                .iter_mut()
                .find(|item| item.id == extra.id)
            {
                *slot = extra;
            } else {
                arrangement.extra_clips.push(extra);
            }
        }
    }
    // 被删除的默认片段：墓碑（按删除前的内容代次）。
    for clip in &before.clips {
        if after_by_id.contains_key(clip.id.as_str()) || clip.midi_take.is_some() {
            continue;
        }
        let bare = strip(&clip.id);
        if bare.starts_with("capture-clip-") {
            let key = CaptureClipKey {
                clip_id: clip.id.clone(),
                content_generation: content_generation_of(clip),
            };
            arrangement.edits.remove(&key);
            arrangement.tombstones.insert(key);
        }
    }
    // 被删除的额外片段：移出列表。
    arrangement
        .extra_clips
        .retain(|extra| after_by_id.contains_key(extra.id.as_str()));
}

fn same_clip_geometry_and_state(a: &Clip, b: &Clip) -> bool {
    a.track_id == b.track_id
        && a.start_sec == b.start_sec
        && a.length_sec == b.length_sec
        && a.source_start_sec == b.source_start_sec
        && a.source_end_sec == b.source_end_sec
        && a.playback_rate == b.playback_rate
        && a.loop_enabled == b.loop_enabled
        && a.reversed == b.reversed
        && a.muted == b.muted
        && a.gain == b.gain
        && a.clip_gain == b.clip_gain
        && a.fade_in_sec == b.fade_in_sec
        && a.fade_out_sec == b.fade_out_sec
        && a.fade_in_shape == b.fade_in_shape
        && a.fade_out_shape == b.fade_out_shape
        && a.fade_in_dir == b.fade_in_dir
        && a.fade_out_dir == b.fade_out_dir
        && a.fade_in_s == b.fade_in_s
        && a.fade_out_s == b.fade_out_s
        && a.name == b.name
        && a.color == b.color
        && a.group_id == b.group_id
}

fn strip_ns(key: &str, namespace: &str) -> String {
    if !namespace.is_empty() {
        if let Some(stripped) = key.strip_prefix(namespace) {
            return stripped.to_owned();
        }
    }
    crate::editor::capture_edits::strip_session_namespace(key).to_owned()
}

fn bind_ns(key: &str, namespace: &str) -> String {
    if namespace.is_empty() {
        return strip_ns(key, "");
    }
    format!("{namespace}{}", strip_ns(key, namespace))
}

/// 从 ARA 的 `EditState.local_timeline` 呈现本地 MIDI / 本地轨到编辑器时间线。
pub(crate) fn present_local_layer(
    timeline: &mut TimelineState,
    local: &LocalTimeline,
    namespace: &str,
    origins: &mut crate::editor::origins::TimelineOrigins,
) {
    for track in &local.tracks {
        let id = bind_ns(&track.id, namespace);
        if !timeline.tracks.iter().any(|item| item.id == id) {
            let mut created = track.to_track();
            created.id = id.clone();
            created.parent_id = track
                .parent_id
                .as_ref()
                .map(|parent| bind_ns(parent, namespace));
            timeline.tracks.push(created);
        }
        origins.mark_track(&id, crate::editor::origins::TrackOrigin::Local);
    }
    for clip in &local.midi_clips {
        let mut bound = clip.clone();
        bound.id = bind_ns(&clip.id, namespace);
        bound.track_id = bind_ns(&clip.track_id, namespace);
        bound.apply_to_timeline(timeline);
        origins.mark_clip(&bound.id, crate::editor::origins::ClipOrigin::LocalMidi);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timeline() -> TimelineState {
        serde_json::from_value(serde_json::json!({
            "tracks": [{"id":"capture-track","name":"Capture","order":0}],
            "clips": [{"id":"capture-clip-1-0","track_id":"capture-track","name":"A","start_sec":1.0,"length_sec":2.0}],
            "bpm": 120.0, "project_sec": 3.0
        }))
        .unwrap()
    }

    #[test]
    fn namespace_round_trip_is_idempotent() {
        let mut local = LocalTimeline {
            schema: LOCAL_TIMELINE_SCHEMA,
            tracks: vec![LocalTrack {
                id: "local-track-1".into(),
                name: "Local".into(),
                parent_id: Some("capture-track".into()),
                order: 1,
                muted: false,
                solo: false,
                volume: 1.0,
                compose_enabled: true,
                pitch_analysis_algo: Default::default(),
                color: String::new(),
            }],
            midi_clips: vec![LocalMidiClip {
                id: "local-midi-1".into(),
                track_id: "local-track-1".into(),
                name: "M".into(),
                start_sec: 0.0,
                length_sec: 1.0,
                take: MidiTakeData::default(),
                state: Default::default(),
            }],
            capture: CaptureArrangement::default(),
            removed_tracks: BTreeSet::new(),
        };
        local.bind_to_namespace("ns-");
        assert_eq!(local.tracks[0].id, "ns-local-track-1");
        assert_eq!(
            local.tracks[0].parent_id.as_deref(),
            Some("ns-capture-track")
        );
        assert_eq!(local.midi_clips[0].id, "ns-local-midi-1");
        local.stabilize("ns-");
        assert_eq!(local.tracks[0].id, "local-track-1");
        assert_eq!(local.midi_clips[0].id, "local-midi-1");
    }

    #[test]
    fn capture_edit_records_changed_default_clip_and_tombstones_removed() {
        let before = timeline();
        let mut after = before.clone();
        after.clips[0].start_sec = 4.0;
        let mut arrangement = CaptureArrangement::default();
        sync_capture_arrangement(&before, &after, "", &mut arrangement);
        assert_eq!(arrangement.edits.len(), 1);
        let key = arrangement.edits.keys().next().unwrap();
        assert_eq!(key.clip_id, "capture-clip-1-0");
        assert_eq!(arrangement.edits[key].start_sec, Some(4.0));
        after.clips.clear();
        sync_capture_arrangement(&before, &after, "", &mut arrangement);
        assert!(arrangement
            .tombstones
            .iter()
            .any(|key| key.clip_id == "capture-clip-1-0"));
    }

    #[test]
    fn local_midi_apply_creates_blue_clip_without_audio_source() {
        let mut timeline = timeline();
        let clip = LocalMidiClip {
            id: "local-midi-1".into(),
            track_id: "capture-track".into(),
            name: "M".into(),
            start_sec: 0.5,
            length_sec: 1.5,
            take: MidiTakeData::default(),
            state: Default::default(),
        };
        clip.apply_to_timeline(&mut timeline);
        let added = timeline
            .clips
            .iter()
            .find(|clip| clip.id == "local-midi-1")
            .unwrap();
        assert!(added.midi_take.is_some());
        assert!(added.source_path.is_none());
    }
}
