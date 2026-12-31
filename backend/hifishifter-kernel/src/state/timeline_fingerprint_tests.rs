//! 时间线内容指纹（可见量变化才推进）的契约测试。

use super::*;

fn timeline() -> TimelineState {
    serde_json::from_value(serde_json::json!({
        "tracks": [{"id": "track", "name": "t", "order": 0}],
        "clips": [{
            "id": "ara-item-a", "track_id": "track", "name": "A",
            "start_sec": 0.0, "length_sec": 2.0,
            "takes": [{"id": "take", "source_start_sec": 0.0, "source_end_sec": 2.0}]
        }],
        "bpm": 120.0, "project_sec": 2.0
    }))
    .unwrap()
}

/// 同一份时间线算两次必须相同 —— 否则"没变"永远判不出来，通知就退化成原来的
/// 无条件广播。
#[test]
fn the_fingerprint_is_stable_for_identical_timelines() {
    assert_eq!(
        timeline_fingerprint(&timeline()),
        timeline_fingerprint(&timeline())
    );
}

/// GUI 会看到的每一个量变化都必须改变指纹。这一条是"漏一个字段 = 界面停在旧值"
/// 的护栏：它比逐字段断言更宽，但足以抓住"新加了字段却忘了并进指纹"。
#[test]
fn every_user_visible_change_moves_the_fingerprint() {
    let base = timeline_fingerprint(&timeline());
    let mutations: Vec<(&str, fn(&mut TimelineState))> = vec![
        ("clip geometry", |t| t.clips[0].start_sec = 1.0),
        ("clip length", |t| t.clips[0].length_sec = 3.0),
        ("clip name", |t| t.clips[0].name = "B".into()),
        ("clip mute", |t| t.clips[0].muted = true),
        ("clip loop", |t| t.clips[0].loop_enabled = true),
        ("clip window", |t| t.clips[0].source_end_sec = 1.5),
        ("take rate", |t| t.clips[0].takes[0].playback_rate = 2.0),
        ("track name", |t| t.tracks[0].name = "u".into()),
        ("track mute", |t| t.tracks[0].muted = true),
        ("track volume", |t| t.tracks[0].volume = 0.5),
        ("track order", |t| t.tracks[0].order = 3),
        ("bpm", |t| t.bpm = 90.0),
        ("project length", |t| t.project_sec = 9.0),
        ("scale", |t| t.project_scale_notes = vec![0, 1]),
        ("param curve", |t| {
            t.params_by_root_track.insert(
                "track".into(),
                serde_json::from_value(serde_json::json!({"pitch_edit": [1.0, 2.0]})).unwrap(),
            );
        }),
    ];
    for (label, mutate) in mutations {
        let mut changed = timeline();
        mutate(&mut changed);
        assert_ne!(
            timeline_fingerprint(&changed),
            base,
            "{label} 变化必须改变指纹，否则界面会停在旧值"
        );
    }
}

/// **音高原线落地必须改变指纹，否则界面永远停在"没有原线"。**
///
/// 【为什么这条是现场报障的正身】捕获结束后分析把 `pitch_orig` 从全 0 填成
/// 真实 F0，而 `plugin_host_changed` 是"该重取了"的唯一通用信号。旧指纹只哈希
/// `pitch_edit`：这次变化纹丝不动 ⇒ 前端不重取 ⇒ 用户看到一片空白，直到他自己
/// 画一笔（那次写入改了 `pitch_edit` 才顺带触发重取）——正是"捕获完毕后没有
/// 立即展示原始音高线、必须手动画线才开始分析"的成因。
#[test]
fn a_landed_pitch_baseline_moves_the_fingerprint() {
    let mut timeline = timeline();
    timeline.params_by_root_track.insert(
        "track".into(),
        serde_json::from_value(serde_json::json!({
            "pitch_orig": [0.0, 0.0],
            "pitch_edit": [0.0, 0.0],
        }))
        .unwrap(),
    );
    let before = timeline_fingerprint(&timeline);
    {
        let entry = timeline.params_by_root_track.get_mut("track").unwrap();
        entry.pitch_orig = vec![60.0, 62.0];
        entry.pitch_orig_key = Some("analysis-key".into());
    }
    assert_ne!(
        timeline_fingerprint(&timeline),
        before,
        "分析算完的原线必须让界面重取，否则用户永远等不到那条线"
    );
}

/// 选区必须进指纹（插件里没有别的通道把它送到 GUI），播放头**不**进
/// （它每帧都在变，且由 `get_playback_state` 单独送）。
#[test]
fn selection_moves_the_fingerprint_but_the_playhead_does_not() {
    let base = timeline_fingerprint(&timeline());
    let mut playhead = timeline();
    playhead.playhead_sec = 42.0;
    assert_eq!(timeline_fingerprint(&playhead), base);
    let mut selected = timeline();
    selected.selected_clip_id = Some("ara-item-a".into());
    assert_ne!(timeline_fingerprint(&selected), base);
}

/// Build a normalized local MIDI take (not just a legacy pitch-reference mirror).
fn midi_timeline() -> TimelineState {
    let mut tl: TimelineState = serde_json::from_value(serde_json::json!({
        "tracks": [{"id": "track", "name": "t", "order": 0}],
        "clips": [{
            "id": "clip", "track_id": "track", "name": "MIDI",
            "start_sec": 0.0, "length_sec": 2.0,
            "takes": [{
                "id": "take", "name": "take-name",
                "source_start_sec": 0.0, "source_end_sec": 2.0,
                "midi_take": {
                    "notes": [{
                        "start_sec": 0.0, "end_sec": 0.5,
                        "note": 60.0, "velocity": 100, "channel": 0
                    }],
                    "length_sec": 2.0, "name": "take-name"
                }
            }]
        }],
        "bpm": 120.0, "project_sec": 2.0
    }))
    .unwrap();
    tl.normalize_clip_takes();
    tl
}

fn refresh_midi_hash(tl: &mut TimelineState) {
    tl.clips[0].takes[0]
        .midi_take
        .as_mut()
        .expect("midi take")
        .refresh_hash();
}

/// MIDI 编辑不一定改 clip 的几何或曲线。只改一个音符的力度 / 音高 / 通道，
/// 或者只翻 pitch_source 开关，也必须让编辑指纹推进；否则 MCP 的 revision、
/// scope CAS 与 `committed` 都会停在旧值上。
#[test]
fn midi_take_content_and_derived_state_move_both_fingerprints() {
    let base = midi_timeline();
    let base_full = timeline_fingerprint(&base);
    let base_edit = timeline_edit_fingerprint(&base);
    let mutations: Vec<(&str, fn(&mut TimelineState))> = vec![
        ("note pitch", |t| {
            t.clips[0].takes[0].midi_take.as_mut().unwrap().notes[0].note = 61.0;
            refresh_midi_hash(t);
        }),
        ("note velocity", |t| {
            t.clips[0].takes[0].midi_take.as_mut().unwrap().notes[0].velocity = 90;
            refresh_midi_hash(t);
        }),
        ("note channel", |t| {
            t.clips[0].takes[0].midi_take.as_mut().unwrap().notes[0].channel = 1;
            refresh_midi_hash(t);
        }),
        ("note muted", |t| {
            t.clips[0].takes[0].midi_take.as_mut().unwrap().notes[0].muted = true;
            refresh_midi_hash(t);
        }),
        ("note time", |t| {
            let data = t.clips[0].takes[0].midi_take.as_mut().unwrap();
            data.notes[0].start_sec = 0.1;
            data.notes[0].end_sec = 0.6;
            refresh_midi_hash(t);
        }),
        ("midi expression", |t| {
            let data = t.clips[0].takes[0].midi_take.as_mut().unwrap();
            data.expression.push(
                serde_json::from_value(serde_json::json!({
                    "time_sec": 0.25,
                    "kind": {
                        "type": "control_change",
                        "channel": 0, "controller": 64, "value": 127
                    }
                }))
                .unwrap(),
            );
            refresh_midi_hash(t);
        }),
        ("take name", |t| {
            t.clips[0].takes[0].midi_take.as_mut().unwrap().name = "renamed".into();
        }),
        ("pitch-source switch", |t| {
            let data = t.clips[0].takes[0].midi_take.as_mut().unwrap();
            data.pitch_source.enabled = !data.pitch_source.enabled;
        }),
        ("pitch-source options", |t| {
            let data = t.clips[0].takes[0].midi_take.as_mut().unwrap();
            data.pitch_source.options.channels = 0x0001;
            data.pitch_source.options.fill_gaps = true;
        }),
        ("pitch-source target", |t| {
            t.clips[0].takes[0].midi_take.as_mut().unwrap().pitch_target =
                crate::midi_take::PitchSourceTarget::Clip {
                    clip_id: "other-clip".into(),
                    take_id: None,
                };
        }),
        ("preview settings", |t| {
            let data = t.clips[0].takes[0].midi_take.as_mut().unwrap();
            data.preview.enabled = !data.preview.enabled;
        }),
        ("bend range", |t| {
            t.clips[0].takes[0]
                .midi_take
                .as_mut()
                .unwrap()
                .pitch_bend_ranges[0] = 12.0;
        }),
        ("source path", |t| {
            t.clips[0].takes[0].midi_take.as_mut().unwrap().source_path =
                "C:/music/input.mid".into();
        }),
    ];
    for (label, mutate) in mutations {
        let mut changed = midi_timeline();
        mutate(&mut changed);
        assert_ne!(
            timeline_fingerprint(&changed),
            base_full,
            "{label} must move the GUI/render fingerprint"
        );
        assert_ne!(
            timeline_edit_fingerprint(&changed),
            base_edit,
            "{label} must move the MCP edit fingerprint"
        );
    }
}

/// Editing a non-active take must move the fingerprint just like editing the active one.
#[test]
fn an_inactive_midi_take_change_moves_the_fingerprint() {
    let mut tl = midi_timeline();
    let mut second = tl.clips[0].takes[0].clone();
    second.id = "take-2".into();
    second.name = "second".into();
    second.midi_take.as_mut().unwrap().name = "second".into();
    tl.clips[0].takes.push(second);
    let before_full = timeline_fingerprint(&tl);
    let before_edit = timeline_edit_fingerprint(&tl);
    let data = tl.clips[0].takes[1].midi_take.as_mut().unwrap();
    data.notes[0].velocity = 42;
    data.refresh_hash();
    assert_ne!(timeline_fingerprint(&tl), before_full);
    assert_ne!(timeline_edit_fingerprint(&tl), before_edit);
}
