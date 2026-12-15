//! 增益分层提升（旧工程唯一增益 → item 层）的回归测试。

use super::*;

/// 旧工程里"唯一那层增益"必须被提升到 item 层，且**可听增益不变**。
///
/// 【为什么这条是回归】旋钮从此编辑 item 层。若不提升，用户打开旧工程会看到
/// 旋钮停在 0 dB，却仍听见当初那个 −6 dB —— 界面与听感对不上。
#[test]
fn legacy_take_gain_is_hoisted_into_the_item_layer() {
    let mut timeline = TimelineState::default();
    let track_id = timeline.tracks[0].id.clone();
    let clip_id = timeline.add_clip(
        Some(track_id),
        Some("Legacy".into()),
        Some(0.0),
        Some(1.0),
        Some("C:/audio/a.wav".into()),
    );
    {
        // 旧工程的样子：增益只有一层，且躺在 take 上。
        let clip = timeline.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.takes[0].gain = 0.5;
        clip.gain = 0.5;
        clip.clip_gain = 1.0;
    }
    let audible_before = timeline
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .unwrap()
        .audible_gain();

    {
        let clip = timeline.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // v8 起层间搬移只由一次性迁移负责；normalize 只物化投影。
        clip.migrate_legacy_gain_split();
        assert!(
            (clip.clip_gain - 0.5).abs() < 1e-6,
            "the single gain must move to the item layer, got {}",
            clip.clip_gain
        );
        assert!(
            (clip.audible_gain() - audible_before).abs() < 1e-6,
            "hoisting must not change what the clip sounds like"
        );
        // 幂等：再跑一遍不会把值乘两次。
        clip.migrate_legacy_gain_split();
        assert!((clip.audible_gain() - audible_before).abs() < 1e-6);
    }
}
/// **T11：移动带编辑的片段时，未编辑帧取新位置的原始值。**
///
/// 【为什么这条必须存在】独立 App 此前把整段 `pitch_edit` 切片搬走 —— 未编辑帧
/// 带的是**旧位置**的 `pitch_orig`。用户看到的是"移动之后，原始线还是旧的"。
/// 编辑帧的优先级高于未编辑帧（I8），所以它们必须原样落到新位置。
#[test]
fn app_move_recomposes_unedited_frames_from_the_new_pitch_orig() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(
        Some(track_id.clone()),
        Some("MoveEdited".into()),
        Some(0.0),
        Some(2.0),
        Some("C:/audio/a.mp3".into()),
    );
    let root = tl.resolve_root_track_id(&track_id).unwrap();
    tl.ensure_params_for_root(&root);
    let frames = 800usize; // 4 s @ 5 ms
    {
        let entry = tl.params_by_root_track.get_mut(&root).unwrap();
        entry.pitch_orig = (0..frames).map(|i| 50.0 + i as f32 * 0.01).collect();
        // 0 = 未编辑；只有旧范围 100..=120 是用户画的 70。
        entry.pitch_edit = vec![0.0; frames];
        for frame in 100..=120 {
            entry.pitch_edit[frame] = 70.0;
        }
        entry.pitch_edit_user_modified = true;
    }
    tl.move_clips(
        &[MoveClipPayload {
            clip_id,
            start_sec: 1.0,
            track_id: None,
            ..Default::default()
        }],
        true,
    );
    let entry = tl.params_by_root_track.get(&root).unwrap();
    assert!(
        (entry.pitch_edit[300] - 70.0).abs() < 1e-4,
        "编辑帧必须落到新位置（300），got {}",
        entry.pitch_edit[300]
    );
    assert_eq!(
        entry.pitch_edit[250], 0.0,
        "未编辑帧保持 0 哨兵；显示层会回退到新位置的原始值"
    );
    assert_eq!(
        entry.pitch_edit[200], 0.0,
        "新范围起点同样保持 0 哨兵（读取侧回退到新原始值）"
    );
}
