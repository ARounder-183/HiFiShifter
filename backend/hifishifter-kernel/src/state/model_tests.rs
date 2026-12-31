//! `state/model.rs` 及其各域 `impl` 块的行为测试（自 `model.rs` 内联模块机械外移）。

use super::*;
use crate::midi_import::MidiNoteEvent;
use crate::models::PitchRange;
use std::collections::HashSet;

/// 拖放导入的显示名必须是**原始文件名**，而不是磁盘上的 \`import_<uuid>\`。
///
/// 【为什么这条是用户可见的正确性】拖进来的音频块此前一律叫 \`import_a1b2c3d4\`
/// —— 用户在时间线上完全认不出哪个是哪个，而磁盘名恰恰是为了避免同名覆盖才
/// 变成 UUID 的。两者必须分开表达。
#[test]
fn import_audio_item_uses_the_display_name_for_the_clip() {
    let dir = std::env::temp_dir().join(format!("hfs-display-name-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("import_deadbeef.wav");
    std::fs::write(&path, b"RIFF").unwrap();

    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("Track".to_string()), None, None);
    timeline.import_audio_item(
        &path.to_string_lossy(),
        Some(track.clone()),
        Some(0.0),
        crate::channel_policy::ChannelResolution::NOOP,
        Some("01 Take.wav"),
    );
    assert_eq!(timeline.clips[0].name, "01 Take.wav");

    // 不传显示名时退回磁盘文件名（按路径导入走这条路）。
    timeline.import_audio_item(
        &path.to_string_lossy(),
        Some(track),
        Some(0.0),
        crate::channel_policy::ChannelResolution::NOOP,
        None,
    );
    assert_eq!(timeline.clips[1].name, "import_deadbeef.wav");

    let _ = std::fs::remove_dir_all(&dir);
}

/// 串行化触及进程级“同步编辑所有 Take”开关的测试：该设置是全局原子，
/// 无 per-test 作用域，并行测试会互相踩踏（一个测试把开关改回 true 时，
/// 另一个正在断言“关闭同步”行为的测试就会读到错误的值）。
static SYNC_EDITS_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// **内核不得把"用户数据"标记的音高曲线当陈旧分析结果清掉，也不得在读路径上改状态。**
///
/// 【契约（I7）】缓存键的失效只发生在**写者**身上
/// （`invalidate_pitch_caches_for_projection_change`），而 `ensure_params_for_root` 是
/// **读路径**（GUI 每次取参数都会调）—— 它只补长度、只迁移旧键，不比较、不清键。
/// 这条测试同时钉住两件事：
/// 1. 用户曲线（`pitch_edit` / `pitch_orig`）在任何路径下都不得被清空；
/// 2. "键变了"这件事由写者清、由读者留 —— 反过来的话，一次投影不一致会被读放大成
///    每秒数次的整轨重组装（现场 389 条 INVALIDATE / 86 s）。
#[test]
fn a_stale_key_survives_a_read_and_the_writer_clears_it() {
    let mut timeline = TimelineState::default();
    timeline.bpm = 120.;
    timeline.params_by_root_track.insert(
        "root".into(),
        TrackParamsState {
            frame_period_ms: 250.,
            pitch_edit_user_modified: true,
            pitch_orig: vec![57.; 4],
            pitch_edit: vec![60.; 4],
            pitch_orig_key: Some("stale-key".into()),
            ..Default::default()
        },
    );
    timeline.ensure_params_for_root("root");
    let entry = &timeline.params_by_root_track["root"];
    assert!(
        entry.pitch_edit.len() >= 4 && entry.pitch_edit[..4].iter().all(|v| *v == 60.),
        "用户音高曲线必须保留（数组会被补齐到工程长度，但值不得被清掉）：{:?}",
        &entry.pitch_edit[..entry.pitch_edit.len().min(8)]
    );
    assert!(
        entry.pitch_orig[..4].iter().all(|v| *v == 57.),
        "原线不得被清空（它仍是我们手上最可信的一份）：{:?}",
        &entry.pitch_orig[..entry.pitch_orig.len().min(8)]
    );
    // 【读路径无副作用】键仍是那个旧值：`ensure_params_for_root` 不再比较键。
    assert_eq!(
        entry.pitch_orig_key.as_deref(),
        Some("stale-key"),
        "读路径不得改键 —— 失效归写者"
    );

    // 【写者清它】投影算出来的键与记着的那个不符 ⇒ 作废（重分析才会发生）。
    assert_eq!(timeline.invalidate_pitch_caches_for_projection_change(), 1);
    let entry = &timeline.params_by_root_track["root"];
    assert!(
        entry.pitch_orig_key.is_none(),
        "写者必须清掉过期键，否则重分析不会发生"
    );
    assert!(
        entry.pitch_orig[..4].iter().all(|v| *v == 57.),
        "失效 ≠ 用户数据消失"
    );
}
/// 算法 id 是前后端与工程文件共用的规范字符串：必须与 serde 的 wire 形式
/// 逐字一致，且能往返解析。
#[test]
fn pitch_algo_id_round_trips_and_accepts_historical_aliases() {
    for algo in [
        PitchAnalysisAlgo::WorldDll,
        PitchAnalysisAlgo::NsfHifiganOnnx,
        PitchAnalysisAlgo::VocalShifterVslib,
        PitchAnalysisAlgo::None,
        PitchAnalysisAlgo::Unknown,
    ] {
        assert_eq!(PitchAnalysisAlgo::from_id(algo.id()), algo);
        assert_eq!(
            serde_json::to_string(&algo).unwrap(),
            format!("\"{}\"", algo.id()),
            "规范 id 与 serde 取值必须一致（工程文件 / 前端都按它读写）"
        );
    }

    // 历史别名（旧工程与前端都出现过）。
    assert_eq!(
        PitchAnalysisAlgo::from_id("nsf_hifigan"),
        PitchAnalysisAlgo::NsfHifiganOnnx
    );
    assert_eq!(
        PitchAnalysisAlgo::from_id("vocalshifter_vslib"),
        PitchAnalysisAlgo::VocalShifterVslib
    );

    // 不认识的字符串归入 `Unknown` 而**不是**直接给默认值：先把"不认识"
    // 记下来，回退口径由 `effective` 一处决定。
    assert_eq!(
        PitchAnalysisAlgo::from_id("world_onnx_2027"),
        PitchAnalysisAlgo::Unknown
    );
}

/// 工程里存着一个本构建不认识的算法名时，必须按**工程默认算法**执行，
/// 而不是 WORLD。
///
/// 回归对象：`SynthPipelineKind::from_track_algo` 曾用 `_ => WorldVocoder`
/// 兜底，于是未知算法被静默渲染成 WORLD 声码器，而前端下拉按同一规则
/// 显示的是 nsf-hifigan —— 界面与声音对不上。
#[test]
fn unknown_pitch_algo_degrades_to_the_default_not_to_world() {
    let unknown = PitchAnalysisAlgo::Unknown;

    assert_eq!(unknown.effective(), PitchAnalysisAlgo::default());
    assert_eq!(
        SynthPipelineKind::from_track_algo(&unknown),
        SynthPipelineKind::from_track_algo(&PitchAnalysisAlgo::NsfHifiganOnnx),
        "未知算法与默认算法必须走同一条合成链路"
    );
    assert_ne!(
        SynthPipelineKind::from_track_algo(&unknown),
        SynthPipelineKind::WorldVocoder,
        "未知算法不得落到 WORLD"
    );
}

fn find_clip_start(timeline: &TimelineState, clip_id: &str) -> f64 {
    timeline
        .clips
        .iter()
        .find(|clip| clip.id == clip_id)
        .map(|clip| clip.start_sec)
        .unwrap_or(f64::NAN)
}

#[test]
fn track_color_rotation_starts_with_gray_and_cycles() {
    // 调色板以灰色开头（与前端取色器顺序一致：灰→蓝→紫→绿→橙→
    // 粉→洋红→黄→红）：新建工程的初始 Main 轨道 = palette[0]（灰）。
    let mut tl = TimelineState::default();
    assert_eq!(tl.tracks[0].color, track_palette_color(0));
    assert_eq!(tl.tracks[0].color, "#74787e");

    // 「添加轨道」按当前轨道总数轮转：蓝 → 紫 → … → 红 → 灰 → 蓝…
    // 验证前 12 条新轨道（覆盖完整一轮 + 回到灰色后再出发）。
    let mut ids = Vec::new();
    for i in 1..=12 {
        let id = tl.add_track(Some(format!("T{i}")), None, None);
        let color = tl.tracks.iter().find(|t| t.id == id).unwrap().color.clone();
        let expected = track_palette_color(i); // Main 已占 index 0
        assert_eq!(color, expected, "add_track #{i} 的颜色");
        ids.push(id);
    }

    // 完整一轮：第 9 条新轨道回到灰色（palette 长度 = 9）。
    assert_eq!(
        tl.tracks.iter().find(|t| t.id == ids[8]).unwrap().color,
        "#74787e"
    );
    // 第 10 条新轨道重新从蓝色开始。
    assert_eq!(
        tl.tracks.iter().find(|t| t.id == ids[9]).unwrap().color,
        "#4a8fd1"
    );
}

// ── 批量建轨道（目录导入的"为每个文件夹创建轨道组"）──────────────────

fn node(name: &str, parent_index: Option<usize>) -> TrackTreeNode {
    TrackTreeNode {
        name: name.to_string(),
        parent_index,
    }
}

/// 新建工程自带一条 Main 根轨道，测试里先清空以便下标可预期。
fn empty_timeline() -> TimelineState {
    let mut tl = TimelineState::default();
    tl.tracks.clear();
    tl
}

fn name_of(tl: &TimelineState, id: &str) -> String {
    tl.tracks
        .iter()
        .find(|t| t.id == id)
        .map(|t| t.name.clone())
        .unwrap_or_else(|| panic!("轨道不存在: {id}"))
}

fn parent_of(tl: &TimelineState, id: &str) -> Option<String> {
    tl.tracks
        .iter()
        .find(|t| t.id == id)
        .and_then(|t| t.parent_id.clone())
}

#[test]
fn add_track_tree_builds_the_nested_tree_in_dfs_order() {
    let mut tl = empty_timeline();
    // Takes 是根；take_01 挂在它下面；Sub 也挂在它下面；deep 挂在 Sub 下面。
    let ids = tl.add_track_tree(
        &[
            node("Takes", None),
            node("take_01", Some(0)),
            node("Sub", Some(0)),
            node("deep", Some(2)),
        ],
        None,
    );
    assert_eq!(ids.len(), 4);
    assert_eq!(name_of(&tl, &ids[0]), "Takes");
    assert_eq!(parent_of(&tl, &ids[0]), None);
    assert_eq!(parent_of(&tl, &ids[1]), Some(ids[0].clone()));
    assert_eq!(parent_of(&tl, &ids[2]), Some(ids[0].clone()));
    assert_eq!(parent_of(&tl, &ids[3]), Some(ids[2].clone()));

    // Vec 顺序 == DFS 显示顺序：Takes → take_01 → Sub → deep。
    let order: Vec<String> = tl.tracks.iter().map(|t| t.name.clone()).collect();
    assert_eq!(order, vec!["Takes", "take_01", "Sub", "deep"]);
    // 选中第一条根轨道（而不是"最后建的那条"）。
    assert_eq!(tl.selected_track_id, Some(ids[0].clone()));
}

#[test]
fn add_track_tree_inserts_roots_at_the_requested_position() {
    let mut tl = empty_timeline();
    let first = tl.add_track(Some("A".into()), None, None);
    let second = tl.add_track(Some("B".into()), None, None);
    // 在 A 之后（根级下标 1）插入两棵新树。
    let ids = tl.add_track_tree(
        &[
            node("F1", None),
            node("f1_child", Some(0)),
            node("F2", None),
        ],
        Some(1),
    );
    let order: Vec<String> = tl.tracks.iter().map(|t| t.name.clone()).collect();
    // F1 的整棵子树在 F2 之前 —— 第二条根轨道紧随第一条，而不是被插进它的子树里。
    assert_eq!(order, vec!["A", "F1", "f1_child", "F2", "B"]);
    assert_eq!(name_of(&tl, &first), "A");
    assert_eq!(name_of(&tl, &second), "B");
    assert_eq!(parent_of(&tl, &ids[1]), Some(ids[0].clone()));
    assert_eq!(parent_of(&tl, &ids[2]), None);
}

#[test]
fn add_track_tree_treats_forward_parent_reference_as_root() {
    let mut tl = empty_timeline();
    // 父下标指向自己之后（悬空）：必须退化成根轨道，而不是建出断链。
    // `normalize_track_vec` 的孤儿修复会兜住，但这里从源头就不该产生悬空。
    let ids = tl.add_track_tree(&[node("orphan", Some(3)), node("real", None)], None);
    assert_eq!(parent_of(&tl, &ids[0]), None);
    assert_eq!(parent_of(&tl, &ids[1]), None);
}

#[test]
fn add_track_tree_on_empty_input_is_a_noop() {
    let mut tl = empty_timeline();
    assert!(tl.add_track_tree(&[], None).is_empty());
    assert!(tl.tracks.is_empty());
}

#[test]
fn clip_take_switch_cycle_and_remove_keep_projection_in_sync() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("TakeTest".into()),
            Some(0.0),
            Some(4.0),
            Some("C:/audio/a.wav".into()),
        )
        .clone();

    let second = {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        let mut take = clip.active_take().clone();
        take.id = new_id("take");
        take.name = "Take B".to_string();
        take.source_start_sec = 3.0;
        take.source_end_sec = 7.0;
        take
    };
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.add_take(second.clone());
    }

    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        let original_active = clip.active_take_id.clone().unwrap();
        clip.switch_active_take(&second.id).unwrap();
        assert_eq!(clip.source_start_sec, 3.0);
        assert_eq!(clip.source_end_sec, 7.0);
        clip.cycle_active_take(1);
        assert_eq!(
            clip.active_take_id.as_deref(),
            Some(original_active.as_str())
        );
        assert_eq!(clip.source_start_sec, 0.0);
        assert!(clip.remove_take(&second.id).is_ok());
        assert_eq!(clip.takes.len(), 1);
        let last_id = clip.takes[0].id.clone();
        assert!(
            clip.remove_take(&last_id).is_err(),
            "last take cannot be removed"
        );
    }
}

#[test]
fn split_clip_splits_every_take_independent_of_sync_setting() {
    let _sync_guard = SYNC_EDITS_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("Multi".into()),
            Some(0.0),
            Some(4.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    let take_ids = {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        let first_id = clip.takes[0].id.clone();
        let mut second = clip.active_take().clone();
        second.id = new_id("take");
        second.name = "Take B".to_string();
        second.source_path = Some("C:/b.wav".to_string());
        second.duration_sec = Some(30.0);
        second.duration_frames = None;
        second.source_sample_rate = None;
        second.source_start_sec = 20.0;
        second.source_end_sec = 30.0;
        // 本测试考察非 Loop 分割：克隆自默认 Loop 的 active take 会带上
        // loop=true，必须显式关闭。
        second.loop_enabled = false;
        clip.add_take(second);
        // 本测试考察非 Loop 分割的窗口数学：add_clip 按进程级默认开启
        // Loop，须显式关闭并 sync 回全部 Take 后再分割。
        clip.loop_enabled = false;
        clip.sync_take_from_flat();
        vec![first_id, clip.takes[1].id.clone()]
    };

    // 显式关闭进程级同步设置：分割仍然必须作用于全部 Take。
    crate::config::set_sync_edits_across_takes(false);
    let right_id = tl.split_clip(&clip_id, 2.0).unwrap();

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    assert_eq!(left.takes.len(), 2);
    assert_eq!(right.takes.len(), 2);

    assert!((left.takes[0].source_start_sec - 0.0).abs() < 1e-9);
    assert!((left.takes[0].source_end_sec - 2.0).abs() < 1e-9);
    assert!((right.takes[0].source_start_sec - 2.0).abs() < 1e-9);
    assert!((right.takes[0].source_end_sec - 4.0).abs() < 1e-9);

    assert!(
        (left.takes[1].source_start_sec - 20.0).abs() < 1e-9,
        "left.take1 ss = {}",
        left.takes[1].source_start_sec
    );
    assert!(
        (left.takes[1].source_end_sec - 22.0).abs() < 1e-9,
        "left.take1 se = {} (loop={})",
        left.takes[1].source_end_sec,
        left.takes[1].loop_enabled
    );
    assert!(
        (right.takes[1].source_start_sec - 22.0).abs() < 1e-9,
        "right.take1 ss = {}",
        right.takes[1].source_start_sec
    );
    assert!(
        (right.takes[1].source_end_sec - 24.0).abs() < 1e-9,
        "right.take1 se = {}",
        right.takes[1].source_end_sec
    );

    assert_eq!(
        take_ids.len(),
        2,
        "original ids captured for mapping sanity"
    );
    crate::config::set_sync_edits_across_takes(true);
}

#[test]
fn pack_and_explode_clips_into_takes_roundtrip_geometry() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let a = tl
        .add_clip(
            Some(track_id.clone()),
            Some("A".into()),
            Some(1.0),
            Some(2.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    let b = tl
        .add_clip(
            Some(track_id),
            Some("B".into()),
            Some(0.0),
            Some(2.5),
            Some("C:/b.wav".into()),
        )
        .clone();
    // Clip 级拉伸速率应并入聚合后的 Take 自身速率，新 Clip 级速率为 1。
    // 平铺 playback_rate 是组合有效速率（权威）：倍率与有效速率须一致地
    // 设为 2，sync 后 Take 自身速率保持 1，pack 才能把组合速率 2 并入。
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == a).unwrap();
        clip.clip_playback_rate = 2.0;
        clip.playback_rate = 2.0;
        clip.sync_take_from_flat();
    }

    let packed = tl.pack_clips_into_takes(&[a.clone(), b.clone()]).unwrap();
    let clip = tl.clips.iter().find(|c| c.id == packed).unwrap();
    assert_eq!(clip.takes.len(), 2);
    assert!((clip.start_sec - 0.0).abs() < 1e-9);
    // 打包容器覆盖源 Clip 的并集区间：A [1,3] ∪ B [0,2.5] → [0,3]。
    assert!((clip.length_sec - 3.0).abs() < 1e-9);
    assert!((clip.clip_playback_rate - 1.0).abs() < f32::EPSILON);
    assert!(
        (clip.takes[0].playback_rate - 2.0).abs() < f32::EPSILON,
        "A 的 Clip×Take 速率应并入第一个 Take，实际 = {}",
        clip.takes[0].playback_rate
    );
    assert_eq!(
        tl.clips.iter().filter(|c| c.id == a || c.id == b).count(),
        0
    );

    let exploded = tl.explode_clip_takes(&packed);
    assert_eq!(exploded.len(), 2);
    assert_eq!(tl.clips.len(), 2);
}

/// "将 Take 展开为独立音频块"向下展开回归：第 idx 个 Take 放到源轨道
/// 可视顺序下方第 idx 行；下方没有现成轨道时克隆源轨道设置新建。
/// R2-07: candidate takes of different durations must keep their own source
/// window through pack, load-boundary normalization and explode.
#[test]
fn candidate_take_windows_survive_pack_and_load_normalization() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let durations = [1.352_f64, 1.263, 0.719, 1.1425];
    let mut ids = Vec::new();
    for (index, duration) in durations.iter().enumerate() {
        let id = tl.add_clip(
            Some(track_id.clone()),
            Some(format!("Take{}", index + 1)),
            Some(0.0),
            Some(*duration),
            None,
        );
        let clip = tl.clips.iter_mut().find(|c| c.id == id).unwrap();
        clip.duration_sec = Some(*duration);
        clip.source_start_sec = 0.0;
        clip.source_end_sec = *duration;
        clip.loop_enabled = false;
        clip.sync_take_from_flat();
        ids.push(id);
    }

    let packed = tl.pack_clips_into_takes(&ids).unwrap();
    {
        let clip = tl.clips.iter().find(|c| c.id == packed).unwrap();
        assert_eq!(clip.takes.len(), 4);
        assert!((clip.length_sec - durations[0]).abs() < 1e-9);
        for (index, take) in clip.takes.iter().enumerate() {
            assert!(
                (take.source_end_sec - durations[index]).abs() < 1e-9,
                "take {index} window must be its own duration, got {}",
                take.source_end_sec
            );
        }
    }

    let mut normalized = tl.clone();
    for clip in &mut normalized.clips {
        crate::state::normalize_nonloop_source_window(clip);
        crate::state::normalize_nonloop_all_take_windows(clip);
    }
    {
        let clip = normalized.clips.iter().find(|c| c.id == packed).unwrap();
        for (index, take) in clip.takes.iter().enumerate() {
            assert!(
                (take.source_end_sec - durations[index]).abs() < 1e-9,
                "load normalization must keep take {index} at {}, got {}",
                durations[index],
                take.source_end_sec
            );
        }
    }

    let exploded = normalized.explode_clip_takes(&packed);
    assert_eq!(exploded.len(), 4);
    for (index, id) in exploded.iter().enumerate() {
        let clip = normalized.clips.iter().find(|c| c.id == *id).unwrap();
        assert!(
            (clip.length_sec - durations[index]).abs() < 1e-6,
            "exploded clip {index} length {} != {}",
            clip.length_sec,
            durations[index]
        );
        let take = &clip.takes[0];
        assert!((take.source_end_sec - durations[index]).abs() < 1e-9);
    }
}

#[test]
fn explode_clip_takes_places_takes_downward_across_tracks() {
    let mut tl = TimelineState::default();
    let track_a = tl.tracks[0].id.clone();
    let track_b = tl.add_track(Some("B".into()), None, None);
    let track_c = tl.add_track(Some("C".into()), None, None);

    let clip_id = tl.add_clip(
        Some(track_a.clone()),
        Some("Multi".into()),
        Some(0.0),
        Some(2.0),
        Some("C:/audio/a.wav".into()),
    );
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        for n in 1..4 {
            let mut take = clip.active_take().clone();
            take.id = new_id("take");
            take.name = format!("Take {n}");
            clip.add_take(take);
        }
    }
    assert_eq!(tl.tracks.len(), 3);

    let exploded = tl.explode_clip_takes(&clip_id);
    assert_eq!(exploded.len(), 4);

    let track_of = |cid: &String| {
        tl.clips
            .iter()
            .find(|c| c.id == *cid)
            .map(|c| c.track_id.clone())
            .unwrap()
    };
    assert_eq!(track_of(&exploded[0]), track_a, "take 1 stays on track A");
    assert_eq!(track_of(&exploded[1]), track_b, "take 2 lands on track B");
    assert_eq!(track_of(&exploded[2]), track_c, "take 3 lands on track C");

    // 第 4 个 Take：下方没有现成轨道 → 新建轨道 D（克隆 A 的设置）。
    let track_d = track_of(&exploded[3]);
    assert_ne!(track_d, track_a, "take 4 must get a new track");
    assert_eq!(tl.tracks.len(), 4, "one track auto-created for take 4");
    let track_a_meta = tl.tracks.iter().find(|t| t.id == track_a).unwrap();
    let track_d_meta = tl.tracks.iter().find(|t| t.id == track_d).unwrap();
    assert_eq!(track_d_meta.parent_id, track_a_meta.parent_id);
    assert_eq!(
        track_d_meta.pitch_analysis_algo,
        track_a_meta.pitch_analysis_algo
    );
    assert_eq!(track_d_meta.name, track_a_meta.name);
    assert_eq!(track_d_meta.volume, track_a_meta.volume);

    // 可视顺序自上而下为 A、B、C、D。
    assert_eq!(
        tl.visual_track_ids(),
        vec![track_a, track_b, track_c, track_d]
    );
}

#[test]
fn clip_take_remap_preserves_active_pointer() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(Some(track_id), Some("R".into()), Some(0.0), Some(2.0), None)
        .clone();
    let old_ids = {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        let mut take = clip.active_take().clone();
        take.id = new_id("take");
        let second_id = take.id.clone();
        clip.add_take(take);
        clip.switch_active_take(&second_id).unwrap();
        let ids: Vec<String> = clip.takes.iter().map(|t| t.id.clone()).collect();
        ids
    };
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.remap_take_ids();
        let new_ids: Vec<String> = clip.takes.iter().map(|t| t.id.clone()).collect();
        assert_ne!(old_ids, new_ids);
        assert_eq!(
            clip.active_take_id.as_deref(),
            Some(new_ids[1].as_str()),
            "active 指向重映射后的第二个 take"
        );
    }
}

// ── 方向翻转（倒放）的源窗口/锚点换算 ──────────────────────────────

/// 核心回归：非 Loop 正放 Clip 的存储 se 可能是陈旧值（派生窗口模型下
/// 不参与消费数学）。右键“倒放”翻转方向时必须以原消费窗口 [ss, ss+len·r)
/// 推导新锚点 se —— 否则裁剪过的 Clip 倒放后会播到陈旧 se 所指的文件末段。
#[test]
fn reverse_flip_preserves_consumed_window_with_stale_source_end() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("R".into()),
            Some(0.0),
            Some(8.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = false;
        clip.sync_take_from_flat();
        clip.source_start_sec = 10.0;
        // 模拟陈旧存储：长度 8、组合速率 1 的有效消费终点是 18，
        // 存储 se 停留在导入期的文件末端值。
        clip.source_end_sec = 30.0;
        clip.sync_take_from_flat();
    }
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            reversed: Some(true),
            ..Default::default()
        },
    );
    let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    assert!(clip.reversed);
    assert!(
        (clip.source_end_sec - 18.0).abs() < 1e-9,
        "se 应换算为原消费窗口终点 18，实际 {}",
        clip.source_end_sec
    );
    assert!((clip.source_start_sec - 10.0).abs() < 1e-9);
    let (win_start, win_end) = clip_playback_window_sec(clip);
    assert!((win_start - 10.0).abs() < 1e-9);
    assert!((win_end - 18.0).abs() < 1e-9);
    let take = clip.active_take();
    assert!(take.reversed);
    assert!((take.source_end_sec - 18.0).abs() < 1e-9);
}

/// 倒放 → 正放的对称方向：以倒放消费窗口 [se−len·r, se) 的起点换算
/// 新锚点 ss，存储中的陈旧 ss（不参与倒放消费数学）必须被覆盖。
#[test]
fn unreverse_flip_preserves_consumed_window_with_stale_source_start() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("R".into()),
            Some(0.0),
            Some(8.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = false;
        clip.reversed = true;
        clip.source_end_sec = 18.0;
        // 陈旧 ss：倒放消费窗口 [10, 18) 不读该字段。
        clip.source_start_sec = 999.0;
        clip.sync_take_from_flat();
    }
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            reversed: Some(false),
            ..Default::default()
        },
    );
    let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    assert!(!clip.reversed);
    assert!(
        (clip.source_start_sec - 10.0).abs() < 1e-9,
        "ss 应换算为原倒放窗口起点 10，实际 {}",
        clip.source_start_sec
    );
    let (win_start, win_end) = clip_playback_window_sec(clip);
    assert!((win_start - 10.0).abs() < 1e-9);
    assert!((win_end - 18.0).abs() < 1e-9);
}

/// “同步编辑所有 Take”下的方向翻转：每个 Take 按自身组合消费速率
/// （clip 倍率 × take 速率）换算窗口，不能共享 flat 的同一窗口。
#[test]
fn reverse_flip_sync_converts_every_take_with_own_rate() {
    let _sync_guard = SYNC_EDITS_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    crate::config::set_sync_edits_across_takes(true);
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("Multi".into()),
            Some(0.0),
            Some(4.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = false;
        clip.sync_take_from_flat();
        clip.source_start_sec = 10.0;
        clip.source_end_sec = 14.0;
        let mut second = clip.active_take().clone();
        second.id = new_id("take");
        second.playback_rate = 2.0;
        second.source_start_sec = 5.0;
        second.source_end_sec = 20.0;
        clip.add_take(second);
    }
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            reversed: Some(true),
            ..Default::default()
        },
    );
    let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    assert!(clip.reversed);
    let take1 = &clip.takes[0];
    assert!(take1.reversed);
    assert!(
        (take1.source_end_sec - 14.0).abs() < 1e-9,
        "take1 se = {}",
        take1.source_end_sec
    );
    let take2 = &clip.takes[1];
    assert!(take2.reversed);
    assert!(
        (take2.source_end_sec - 13.0).abs() < 1e-9,
        "take2（rate 2）se 应为 5 + 4×2 = 13，实际 {}",
        take2.source_end_sec
    );
    crate::config::set_sync_edits_across_takes(true);
}

/// 关闭同步设置时，Clip 级倒放只翻转 active take；inactive take 的
/// 方向与窗口保持不变。
#[test]
fn reverse_flip_without_sync_touches_active_take_only() {
    let _sync_guard = SYNC_EDITS_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    crate::config::set_sync_edits_across_takes(false);
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("Multi".into()),
            Some(0.0),
            Some(4.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = false;
        clip.sync_take_from_flat();
        clip.source_start_sec = 10.0;
        clip.source_end_sec = 14.0;
        let mut second = clip.active_take().clone();
        second.id = new_id("take");
        second.source_start_sec = 20.0;
        second.source_end_sec = 24.0;
        clip.add_take(second);
    }
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            reversed: Some(true),
            ..Default::default()
        },
    );
    let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    assert!(clip.reversed);
    assert!(clip.takes[0].reversed);
    assert!((clip.takes[0].source_end_sec - 14.0).abs() < 1e-9);
    assert!(!clip.takes[1].reversed, "inactive take 不被翻转");
    assert!((clip.takes[1].source_start_sec - 20.0).abs() < 1e-9);
    assert!((clip.takes[1].source_end_sec - 24.0).abs() < 1e-9);
    crate::config::set_sync_edits_across_takes(true);
}

/// 单 Take 倒放命令：翻转目标 Take 的窗口按其自身速率换算；inactive
/// take 不动 flat 投影，active take 物化到 flat。
#[test]
fn set_clip_take_reversed_flips_only_target_take() {
    let _sync_guard = SYNC_EDITS_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    crate::config::set_sync_edits_across_takes(false);
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("Multi".into()),
            Some(0.0),
            Some(4.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    let take2_id = {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = false;
        clip.sync_take_from_flat();
        clip.source_start_sec = 10.0;
        clip.source_end_sec = 14.0;
        clip.sync_take_from_flat();
        let mut second = clip.active_take().clone();
        second.id = new_id("take");
        second.playback_rate = 2.0;
        second.source_start_sec = 5.0;
        second.source_end_sec = 20.0;
        let id = second.id.clone();
        clip.add_take(second);
        id
    };
    // 翻转 inactive take：返回 false，flat 与其它 take 不变。
    let flipped_active = tl
        .set_clip_take_reversed(&clip_id, &take2_id, true)
        .unwrap();
    assert!(!flipped_active);
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!(!clip.reversed, "inactive take 翻转不改 flat 投影");
        assert!(!clip.takes[0].reversed);
        let take2 = &clip.takes[1];
        assert!(take2.reversed);
        assert!(
            (take2.source_end_sec - 13.0).abs() < 1e-9,
            "take2 se 应为 5 + 4×1×2 = 13，实际 {}",
            take2.source_end_sec
        );
    }
    // 翻转 active take：返回 true，flat 投影随 take 物化。
    let take1_id = {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        clip.takes[0].id.clone()
    };
    let flipped_active = tl
        .set_clip_take_reversed(&clip_id, &take1_id, true)
        .unwrap();
    assert!(flipped_active);
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!(clip.reversed);
        assert!((clip.source_end_sec - 14.0).abs() < 1e-9);
        assert!((clip.source_start_sec - 10.0).abs() < 1e-9);
        assert!(clip.active_take().reversed);
    }
    // 幂等：目标方向与当前一致时不改动窗口。
    let flipped_active = tl
        .set_clip_take_reversed(&clip_id, &take1_id, true)
        .unwrap();
    assert!(flipped_active);
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!((clip.source_end_sec - 14.0).abs() < 1e-9);
    }
    crate::config::set_sync_edits_across_takes(true);
}

/// Loop take 的方向翻转以**原方向消费区间**为准换算锚点：正放锚 12、
/// D=30、span=4 → 翻为倒放后锚定消费终点 mod(12+4, 30) = 16（自 16 降奏
/// 覆盖 [12,16) 的镜像），而非正放起点 12；翻回正放还原 mod(16−4, 30)=12。
#[test]
fn reverse_flip_loop_anchors_at_consumption_end() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("L".into()),
            Some(0.0),
            Some(4.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = true;
        clip.duration_sec = Some(30.0);
        clip.sync_take_from_flat();
        clip.source_start_sec = 12.0;
        clip.sync_take_from_flat();
    }
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            reversed: Some(true),
            ..Default::default()
        },
    );
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!(clip.reversed);
        assert!(
            (clip.source_end_sec - 16.0).abs() < 1e-9,
            "Loop 倒放锚应为消费终点 mod(12+4, 30) = 16，实际 {}",
            clip.source_end_sec
        );
        assert!((clip.source_start_sec - 12.0).abs() < 1e-9);
    }
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            reversed: Some(false),
            ..Default::default()
        },
    );
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!(!clip.reversed);
        assert!(
            (clip.source_start_sec - 12.0).abs() < 1e-9,
            "Loop 正放锚应还原为消费起点 mod(16−4, 30) = 12，实际 {}",
            clip.source_start_sec
        );
    }
}

/// 用户场景回归：10s 媒体、Loop 开启（应用默认）、Clip 修剪为源 [2,4)
/// （存储 se 停留在导入期的 10），倒放必须锚定消费终点 4 —— 自 4 降奏
/// 覆盖 4~2s，而不是从正放锚 2 向下降奏到 [0,2)。
#[test]
fn reverse_flip_loop_trimmed_region_plays_backwards_in_place() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("L".into()),
            Some(0.0),
            Some(2.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = true;
        clip.duration_sec = Some(10.0);
        clip.sync_take_from_flat();
        clip.source_start_sec = 2.0;
        // 陈旧存储：导入期的文件末端值。
        clip.source_end_sec = 10.0;
        clip.sync_take_from_flat();
    }
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            reversed: Some(true),
            ..Default::default()
        },
    );
    let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    assert!(clip.reversed);
    assert!(
        (clip.source_end_sec - 4.0).abs() < 1e-9,
        "Loop 倒放锚应为 mod(2+2, 10) = 4，实际 {}",
        clip.source_end_sec
    );
    assert!((clip.source_start_sec - 2.0).abs() < 1e-9);
}

/// 变速下的 Loop 翻转：span 按组合速率换算 —— 源窗口锚 2、组合速率 2
/// （clip 长 2s 消费 4 源秒）→ 倒放锚 mod(2 + 2×2, 10) = 6。
#[test]
fn reverse_flip_loop_with_rate_uses_combined_span() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("L".into()),
            Some(0.0),
            Some(2.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = true;
        clip.duration_sec = Some(10.0);
        clip.sync_take_from_flat();
        clip.source_start_sec = 2.0;
        clip.playback_rate = 2.0;
        clip.sync_take_from_flat();
    }
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            reversed: Some(true),
            ..Default::default()
        },
    );
    let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    assert!(clip.reversed);
    assert!(
        (clip.source_end_sec - 6.0).abs() < 1e-9,
        "Loop 倒放锚应为 mod(2+2×2, 10) = 6，实际 {}",
        clip.source_end_sec
    );
}

/// 显式携带源窗口的 reversed 请求（粘贴/导入模板路径）以调用方窗口为准，
/// 不做方向换算。
#[test]
fn reverse_patch_with_explicit_window_skips_conversion() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("R".into()),
            Some(0.0),
            Some(8.0),
            Some("C:/a.wav".into()),
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = false;
        clip.sync_take_from_flat();
        clip.source_start_sec = 10.0;
        clip.source_end_sec = 30.0;
        clip.sync_take_from_flat();
    }
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            reversed: Some(true),
            source_start_sec: Some(2.0),
            source_end_sec: Some(6.0),
            ..Default::default()
        },
    );
    let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    assert!(clip.reversed);
    assert!((clip.source_start_sec - 2.0).abs() < 1e-9);
    assert!((clip.source_end_sec - 6.0).abs() < 1e-9);
}

/// Loop 音符放置：D == 窗口时与"窗口内相对偏移 + 镜像 + 周期平铺"的
/// 既有约定等价（fp=10ms、rate=1）。
#[test]
fn loop_note_placement_matches_window_semantics_when_cycle_equals_window() {
    // 窗口 [2, 6)，D = 窗口跨度 4s（纯 MIDI clip 场景）。
    let cycle = 4.0f64;
    let fwd_anchor = 2.0f64;
    // 倒放锚点传**原始** source_end（函数内部用 rem_euclid 归一），
    // 与音频路径约定一致 —— 不得在调用方预 clamp。
    let rev_anchor_end = 6.0f64;
    let fp = 10.0f64;

    // 正放：音符源位置 3.0~4.5 → 首现于消费 1.0s（= 帧 100）。
    let p =
        place_note_occurrence_frames(false, 1.0, fp, fwd_anchor, rev_anchor_end, cycle, 3.0, 4.5)
            .expect("valid placement");
    assert_eq!(p.first_start_frame, 100);
    assert_eq!(p.len_frames, 150);
    assert_eq!(p.cycle_frames, 400);

    // 倒放：(6−4.5) mod 4 = 1.5s（= 帧 150）—— 与窗口镜像语义等价。
    let p_rev =
        place_note_occurrence_frames(true, 1.0, fp, fwd_anchor, rev_anchor_end, cycle, 3.0, 4.5)
            .expect("valid placement");
    assert_eq!(p_rev.first_start_frame, 150);

    // 负锚点环绕：anchor=-1 对 D=4 → 首现于消费 1.0s（floor_mod(-1+u)）。
    let p_neg =
        place_note_occurrence_frames(false, 1.0, fp, -1.0, rev_anchor_end, cycle, -0.5, 0.5)
            .expect("valid placement");
    assert_eq!(p_neg.first_start_frame, 50);
}

/// 纯 MIDI（无媒体元数据）slip 窗口的倒放锚点不得被跨度 clamp 改写：
/// 窗口 [2,7] 的跨度是 5，若把 rev 锚点 clamp 成 min(7,5)=5，
/// 结束于 7s 的音符首现于 (5−7) mod 5 = 3s；正确行为是保持锚点 7 →
/// 首现于 0s（窗口 exclusive 末端即入口）。
#[test]
fn loop_placement_reversed_window_span_keeps_raw_source_end_anchor() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("M".into()),
            Some(0.0),
            Some(10.0),
            None,
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = true;
        clip.reversed = true;
        clip.source_start_sec = 2.0;
        clip.source_end_sec = 7.0;
        // 无 duration_sec / duration_frames 元数据 → 周期退化为窗口跨度。
    }
    let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let p = place_note_occurrence_in_loop(clip, 6.0, 7.0, 10.0).expect("valid placement");
    assert_eq!(
        p.first_start_frame, 0,
        "note ending at window end is heard first"
    );
    assert_eq!(p.cycle_frames, 500);
}

/// Loop 音符放置：裁剪窗口（窗口 ≠ 媒体时长）时按媒体 D 的锚点回绕 ——
/// 与音频渲染 floor_mod(anchor ± u, D) 同相位。
#[test]
fn loop_note_placement_uses_media_cycle_for_trimmed_windows() {
    // 媒体 10s，窗口 [1, 3]；split 右段 start=3.5 > end=3.0（环绕窗口）。
    // 音频在消费 u 秒处播放 floor_mod(3.5 + u, 10)：
    //   u ∈ [0, 6.5) → 源 3.5~10；u ∈ [6.5, 10) → 源 0~3.5。
    let cycle = 10.0f64;
    let fwd_anchor = 3.5f64;
    let fp = 10.0f64;

    // 音符源 8.0~9.5：出现在 u = 4.5s（帧 450），每 10s 重复一次。
    let p = place_note_occurrence_frames(false, 1.0, fp, fwd_anchor, 9.9, cycle, 8.0, 9.5)
        .expect("valid placement");
    assert_eq!(p.first_start_frame, 450);
    assert_eq!(p.cycle_frames, 1000);

    // 音符源 1.0~2.0：环绕后首现于 u = floor_mod(1−3.5, 10) = 7.5s（帧 750）。
    let p2 = place_note_occurrence_frames(false, 1.0, fp, fwd_anchor, 9.9, cycle, 1.0, 2.0)
        .expect("valid placement");
    assert_eq!(p2.first_start_frame, 750);

    // 倒放锚点末端 min(source_end=3.0, D)：音符源 1.0~2.0 首现于
    // w = 3.0 − 2.0 = 1.0s（帧 100）。
    let pr = place_note_occurrence_frames(true, 1.0, fp, fwd_anchor, 3.0, cycle, 1.0, 2.0)
        .expect("valid placement");
    assert_eq!(pr.first_start_frame, 100);
}

/// Loop 平铺必须包含**上一圈溢回**的那一段：源位置落在音符内部就发声
/// （与试听 `note_age` 同一判据）。
///
/// 现场：一条 Loop 片段（周期 = 内容长度 20 s、放置 20 s）左缘向右修剪 0.3 s。
/// 相位随之回绕到 ~19.7 s —— 越过片段末端。旧实现据此**什么都不写**，于是"刚被
/// 越过"的那几枚音符整块从渲染 / 导出里消失，而试听里它们的年龄仍是 0.22 s，
/// 照常在响。
#[test]
fn loop_note_write_ranges_include_the_tail_wrapped_in_from_the_previous_cycle() {
    let cycle = 20.0f64;
    let fp = 5.0f64;
    // 修剪后：锚点 0.3，音符源 0.08~20。
    let p = place_note_occurrence_frames(false, 1.0, fp, 0.3, 20.0, cycle, 0.08, 20.0)
        .expect("valid placement");
    assert_eq!(p.first_start_frame, 3956, "相位回绕到周期末端");
    assert_eq!(p.cycle_frames, 4000);

    // 片段放置 19.7 s = 3940 帧：唯一可见区间是整条片段（上一圈的尾音）。
    let ranges: Vec<(usize, usize)> = p.write_ranges(3940).collect();
    assert_eq!(ranges, vec![(0, 3940)]);

    // 更长的片段：先铺上一圈的尾音，再铺这一圈与下一圈的起点（末端裁到片段长）。
    let ranges: Vec<(usize, usize)> = p.write_ranges(8000).collect();
    assert_eq!(ranges, vec![(0, 3940), (3956, 7940), (7956, 8000)]);

    // 不越过周期时没有溢回：区间就是"从相位开始"。
    let plain = place_note_occurrence_frames(false, 1.0, fp, 0.0, 20.0, cycle, 1.0, 2.0)
        .expect("valid placement");
    assert_eq!(
        plain.write_ranges(4000).collect::<Vec<_>>(),
        vec![(200, 400)]
    );
}

#[test]
fn clip_loop_cycle_span_prefers_media_duration_and_falls_back_to_window() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("L".into()),
            Some(0.0),
            Some(12.0),
            None,
        )
        .clone();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = true;
        // 无媒体元数据：退化为窗口跨度。
        clip.source_start_sec = 1.0;
        clip.source_end_sec = 5.0;
    }
    let span_window = {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        clip_loop_cycle_span_sec(clip)
    };
    assert!((span_window.unwrap() - 4.0).abs() < 1e-9);

    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // 有媒体元数据：取媒体总时长（与音频整文件回绕一致）。
        clip.duration_sec = Some(10.0);
    }
    let span_media = {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        clip_loop_cycle_span_sec(clip)
    };
    assert!((span_media.unwrap() - 10.0).abs() < 1e-9);

    // 未启用 Loop：None。
    let span_off = {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = false;
        clip_loop_cycle_span_sec(clip)
    };
    assert!(span_off.is_none());
}

/// 消费窗口模型：正放锚定 ss、倒放锚定 se —— 倒放的 ss 不参与消费数学，
/// 域外窗口（se>D / 窗口下探 <0）由方向性前导静音表达。
#[test]
fn playback_window_and_leading_silence_directional() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(Some(track_id), Some("W".into()), Some(0.0), Some(4.0), None)
        .clone();
    {
        let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        c.source_start_sec = 2.0;
        c.source_end_sec = 6.0;
        c.duration_sec = Some(10.0);
        c.playback_rate = 1.0;
        // add_clip 按进程级默认（loop_new_clips_default）开启 Loop；
        // 本测试考察的是**非 Loop** 消费窗口/前导静音模型，须显式关闭
        // （末尾 Loop 分支会再显式置 true）。否则前导静音恒为 0、
        // 倒放窗口断言走锚点分支 —— 与被测语义无关地失败。
        c.loop_enabled = false;
    }
    fn read<'a>(tl: &'a TimelineState, cid: &str) -> &'a super::Clip {
        tl.clips.iter().find(|c| c.id == cid).unwrap()
    }

    // 正放：win=[ss, ss+len·r)。
    let (ws, we) = clip_playback_window_sec(read(&tl, &clip_id));
    assert!((ws - 2.0).abs() < 1e-9 && (we - 6.0).abs() < 1e-9);
    // 正放 ss<0 → 前导静音。
    {
        let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        c.source_start_sec = -1.0;
    }
    assert!((clip_leading_silence_sec(read(&tl, &clip_id), Some(10.0)) - 1.0).abs() < 1e-9);

    // 倒放：win=[se−len·r, se)，ss 完全不参与（即使为负/陈旧）。
    {
        let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        c.reversed = true;
        c.source_start_sec = -99.0; // 历史字段：不得影响窗口
        c.source_end_sec = 6.0;
    }
    let (ws, we) = clip_playback_window_sec(read(&tl, &clip_id));
    assert!((ws - 2.0).abs() < 1e-9 && (we - 6.0).abs() < 1e-9);
    // 倒放窗口在媒体内 → 无前导静音；ss<0 是尾部静音，不产生前导静音。
    assert!(clip_leading_silence_sec(read(&tl, &clip_id), Some(10.0)).abs() < 1e-12);

    // 倒放 se 越过媒体末端（trim_left 延伸/split 过渡可达）→ 前导静音。
    {
        let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        c.source_end_sec = 12.0;
    }
    let (ws, we) = clip_playback_window_sec(read(&tl, &clip_id));
    assert!((ws - 8.0).abs() < 1e-9 && (we - 12.0).abs() < 1e-9);
    assert!((clip_leading_silence_sec(read(&tl, &clip_id), Some(10.0)) - 2.0).abs() < 1e-9);

    // Loop：恒无前导静音；窗口原样返回（调用方走锚点回绕分支）。
    {
        let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        c.loop_enabled = true;
        c.source_start_sec = -5.0;
    }
    assert!(clip_leading_silence_sec(read(&tl, &clip_id), Some(10.0)).abs() < 1e-12);

    // trim 窗口重定向：非 Loop 倒放传 [se−len·r, se]，其余透传。
    {
        let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        c.loop_enabled = false;
    }
    let (ts, te) = clip_pitch_trim_window_sec(read(&tl, &clip_id));
    assert!((ts - 8.0).abs() < 1e-9 && (te - 12.0).abs() < 1e-9);
    {
        let c = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        c.reversed = false;
        c.source_start_sec = 3.0;
        c.source_end_sec = 7.0;
    }
    let (ts, te) = clip_pitch_trim_window_sec(read(&tl, &clip_id));
    assert!((ts - 3.0).abs() < 1e-9 && (te - 7.0).abs() < 1e-9);
}

/// 加载期规范化：存储字段 == 消费窗口（正放派生终点、倒放派生起点、
/// Loop 不触碰）。
#[test]
fn normalize_nonloop_source_window_matches_consumed_window() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    fn mk(tl: &mut TimelineState, track_id: &str, rev: bool) -> String {
        let id = tl.add_clip(
            Some(track_id.to_string()),
            Some("N".into()),
            Some(0.0),
            Some(3.0),
            None,
        );
        {
            let c = tl.clips.iter_mut().find(|c| c.id == id).unwrap();
            c.reversed = rev;
            c.loop_enabled = false;
            c.playback_rate = 1.0;
        }
        id
    }
    let fwd_id = mk(&mut tl, &track_id, false);
    let rev_id = mk(&mut tl, &track_id, true);
    {
        let c = tl.clips.iter_mut().find(|c| c.id == fwd_id).unwrap();
        c.source_start_sec = 2.0;
        c.source_end_sec = 99.0; // 陈旧值
    }
    {
        let c = tl.clips.iter_mut().find(|c| c.id == rev_id).unwrap();
        c.source_start_sec = 99.0; // 陈旧值
        c.source_end_sec = -1.5; // 媒体下方静音段（合法）
    }
    let mut fwd = tl.clips.iter().find(|c| c.id == fwd_id).unwrap().clone();
    normalize_nonloop_source_window(&mut fwd);
    assert!(
        (fwd.source_end_sec - 5.0).abs() < 1e-9,
        "forward end derives from start+len"
    );
    assert!((fwd.source_start_sec - 2.0).abs() < 1e-9);

    let mut rev = tl.clips.iter().find(|c| c.id == rev_id).unwrap().clone();
    normalize_nonloop_source_window(&mut rev);
    assert!(
        (rev.source_start_sec - (-4.5)).abs() < 1e-9,
        "reversed start derives from end−len"
    );
    assert!(
        (rev.source_end_sec - (-1.5)).abs() < 1e-9,
        "negative anchor preserved"
    );

    // Loop：字段承载锚点相位，规范化不得触碰。
    let mut lp = rev.clone();
    lp.loop_enabled = true;
    lp.source_start_sec = -77.0;
    normalize_nonloop_source_window(&mut lp);
    assert!((lp.source_start_sec - (-77.0)).abs() < 1e-12);
}

#[test]
fn render_scale_signature_ignores_non_scale_tempo_map_changes() {
    let base = TimelineState::default();
    let no_map = base.render_scale_signature();

    let initial = TempoPointData {
        id: "initial".to_string(),
        position_sec: 0.0,
        bpm: 120.0,
        numerator: Some(4),
        denominator: Some(4),
        scale: Some(TempoScaleData {
            key: Some("C".to_string()),
            name: None,
            notes: Some(base.project_scale_notes.clone()),
        }),
    };

    // 仅创建“初始点 = 工程基准”的 Tempo Map：实际生效音阶不变。
    let mut initial_only = base.clone();
    initial_only.tempo_map = Some(vec![initial.clone()]);
    assert_eq!(no_map, initial_only.render_scale_signature());

    // 只有 BPM / 拍号变化、没有音阶变化的变化点：实际生效音阶不变。
    let mut tempo_only = base.clone();
    tempo_only.tempo_map = Some(vec![
        initial.clone(),
        TempoPointData {
            id: "tempo".to_string(),
            position_sec: 5.0,
            bpm: 90.0,
            numerator: Some(3),
            denominator: Some(4),
            scale: None,
        },
    ]);
    assert_eq!(no_map, tempo_only.render_scale_signature());

    let scale_at = |sec: f64, key: &str| TempoPointData {
        id: format!("scale_{sec}"),
        position_sec: sec,
        bpm: 120.0,
        numerator: Some(4),
        denominator: Some(4),
        scale: Some(TempoScaleData {
            key: Some(key.to_string()),
            name: None,
            notes: None,
        }),
    };

    // 添加真正的音阶变化点：签名必须改变。
    let mut scaled = base.clone();
    scaled.tempo_map = Some(vec![initial.clone(), scale_at(5.0, "G")]);
    let scaled_sig = scaled.render_scale_signature();
    assert_ne!(no_map, scaled_sig);

    // 挪动真正的音阶变化点：签名必须改变。
    let mut moved = base.clone();
    moved.tempo_map = Some(vec![initial.clone(), scale_at(6.0, "G")]);
    assert_ne!(scaled_sig, moved.render_scale_signature());

    // 清除 Tempo Map：回到工程基准签名。
    let mut cleared = scaled.clone();
    cleared.tempo_map = None;
    assert_eq!(no_map, cleared.render_scale_signature());
}

/// 窗口签名的 Tempo Map 变化点构造器（`key: None` = 该点不改音阶）。
fn scale_point_for_window_sig(sec: f64, key: Option<&str>) -> TempoPointData {
    TempoPointData {
        id: format!("tp_{sec}"),
        position_sec: sec,
        bpm: 120.0,
        numerator: Some(4),
        denominator: Some(4),
        scale: key.map(|key| TempoScaleData {
            key: Some(key.to_string()),
            name: None,
            notes: None,
        }),
    }
}

#[test]
fn render_scale_signature_for_frame_window_includes_segment_active_at_start() {
    let mut tl = TimelineState::default();
    tl.tempo_map = Some(vec![
        scale_point_for_window_sig(0.0, Some("C")),
        scale_point_for_window_sig(5.0, Some("G")),
    ]);

    // 窗口 2s..3s（5ms 帧：400..600）：起点落在 C 段内，段位置点（0s）在窗口外也必须入签。
    let sig = tl.render_scale_signature_for_frame_window(400, 600, 5.0);
    assert_eq!(sig, "0.000000:0,2,4,5,7,9,11");

    // 窗口 2s..6s：G 段起点 5s 落在窗口内，相对秒 = 3.0。
    let sig2 = tl.render_scale_signature_for_frame_window(400, 1200, 5.0);
    assert_eq!(
        sig2,
        "0.000000:0,2,4,5,7,9,11|3.000000:7,9,11,0,2,4,6"
    );
}

#[test]
fn render_scale_signature_for_frame_window_ignores_change_points_outside_window() {
    let mut a = TimelineState::default();
    a.tempo_map = Some(vec![
        scale_point_for_window_sig(0.0, Some("C")),
        scale_point_for_window_sig(10.0, Some("G")),
    ]);
    let mut b = a.clone();
    b.tempo_map = Some(vec![scale_point_for_window_sig(0.0, Some("C"))]);
    assert_eq!(
        a.render_scale_signature_for_frame_window(0, 1000, 5.0),
        b.render_scale_signature_for_frame_window(0, 1000, 5.0),
        "10s 处的变化点不影响 0..5s 窗口的签名"
    );
    assert_ne!(
        a.render_scale_signature_for_frame_window(0, 3000, 5.0),
        b.render_scale_signature_for_frame_window(0, 3000, 5.0),
        "窗口覆盖到 10s 后必须看得到该变化点"
    );

    // 半开边界：窗口的「最后一帧时刻」是 time_at_frame(end_frame - 1)。
    let mut edge = TimelineState::default();
    edge.tempo_map = Some(vec![
        scale_point_for_window_sig(0.0, Some("C")),
        scale_point_for_window_sig(1.0, Some("G")),
    ]);
    // end_frame=200 → 最后一帧时刻 0.995s < 1.0s ⇒ 变化点不在窗口内。
    assert_eq!(
        edge.render_scale_signature_for_frame_window(0, 200, 5.0),
        "0.000000:0,2,4,5,7,9,11"
    );
    // end_frame=201 → 最后一帧时刻 1.0s ⇒ 正好覆盖变化点（相对秒 1.0）。
    assert_eq!(
        edge.render_scale_signature_for_frame_window(0, 201, 5.0),
        "0.000000:0,2,4,5,7,9,11|1.000000:7,9,11,0,2,4,6"
    );
}

#[test]
fn render_scale_signature_for_frame_window_equals_global_for_full_range() {
    let mut tl = TimelineState::default();
    tl.tempo_map = Some(vec![
        scale_point_for_window_sig(0.0, Some("C")),
        scale_point_for_window_sig(5.0, Some("G")),
        scale_point_for_window_sig(12.0, Some("A")),
    ]);
    assert_eq!(
        tl.render_scale_signature_for_frame_window(0, 3000, 5.0),
        tl.render_scale_signature(),
        "覆盖全部分段的窗口签名必须与全工程签名逐字一致"
    );
}

#[test]
fn render_scale_signature_for_frame_window_collapses_adjacent_identical_notes() {
    let mut with_tempo_point = TimelineState::default();
    with_tempo_point.tempo_map = Some(vec![
        scale_point_for_window_sig(0.0, Some("C")),
        scale_point_for_window_sig(5.0, None), // 只有 BPM，音阶不变
    ]);
    let mut without = TimelineState::default();
    without.tempo_map = Some(vec![scale_point_for_window_sig(0.0, Some("C"))]);
    assert_eq!(
        with_tempo_point.render_scale_signature_for_frame_window(0, 2000, 5.0),
        without.render_scale_signature_for_frame_window(0, 2000, 5.0),
        "相邻同音阶段必须折叠，中间无音阶变化点不得改变签名"
    );
}

#[test]
fn render_scale_signature_for_frame_window_without_tempo_map_returns_project_scale() {
    let tl = TimelineState::default();
    let sig = tl.render_scale_signature_for_frame_window(0, 100, 5.0);
    assert_eq!(sig, "0.000000:0,2,4,5,7,9,11");
    assert_eq!(sig, tl.render_scale_signature());
    assert_eq!(
        tl.render_scale_signature_for_frame_window(10, 10, 5.0),
        "",
        "空窗口返回空串"
    );
    assert_eq!(tl.render_scale_signature_for_frame_window(10, 5, 5.0), "");
}

#[test]
fn tempo_map_normalize_materializes_initial_time_signature() {
    let mut timeline = TimelineState::default();
    timeline.bpm = 150.0;
    timeline.tempo_map = Some(vec![
        TempoPointData {
            id: "a".to_string(),
            position_sec: 0.0,
            bpm: 120.0,
            numerator: None,
            denominator: None,
            scale: None,
        },
        TempoPointData {
            id: "b".to_string(),
            position_sec: 2.0,
            bpm: 120.0,
            numerator: None,
            denominator: None,
            scale: None,
        },
        TempoPointData {
            id: "c".to_string(),
            position_sec: 4.0,
            bpm: 120.0,
            numerator: Some(6),
            denominator: Some(8),
            scale: None,
        },
    ]);
    timeline.normalize_tempo_map();
    let points = timeline.tempo_map.as_ref().unwrap();
    // 初始点必须显式携带拍号（工程基准记录不存在“之前”可跟随）。
    assert_eq!(points[0].numerator, Some(4));
    assert_eq!(points[0].denominator, Some(4));
    // 其它点保持“跟随之前的拍号”。
    assert_eq!(points[1].numerator, None);
    assert_eq!(points[1].denominator, None);
    // 生效拍号解析：跟随点解析为 4/4，显式点解析为 6/8。
    assert_eq!(
        TimelineState::effective_time_signature_at(points, 1),
        (4, 4)
    );
    assert_eq!(
        TimelineState::effective_time_signature_at(points, 2),
        (6, 8)
    );
}

#[test]
fn patch_clips_state_updates_multiple_clips_in_one_pass() {
    let mut timeline = TimelineState::default();
    let track_id = timeline.add_track(Some("Track".to_string()), None, None);
    timeline.add_clip(
        Some(track_id.clone()),
        Some("A".into()),
        Some(0.0),
        Some(1.0),
        None,
    );
    timeline.add_clip(Some(track_id), Some("B".into()), Some(1.0), Some(1.0), None);

    let ids: Vec<String> = timeline.clips.iter().map(|clip| clip.id.clone()).collect();
    timeline.patch_clips_state(&[
        BulkClipStatePatch {
            clip_id: ids[0].clone(),
            patch: ClipStatePatch {
                take_gain: Some(1.5),
                ..Default::default()
            },
        },
        BulkClipStatePatch {
            clip_id: ids[1].clone(),
            patch: ClipStatePatch {
                muted: Some(true),
                fade_in_sec: Some(0.25),
                ..Default::default()
            },
        },
    ]);

    assert_eq!(timeline.clips[0].gain, 1.5);
    assert!(timeline.clips[1].muted);
    assert_eq!(timeline.clips[1].fade_in_sec, 0.25);
}

/// 造一个带两个 Take 的 Clip（active = 第一个），返回 (timeline, clip_id)。
fn timeline_with_two_takes() -> (TimelineState, String) {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(
        Some(track_id),
        Some("T".into()),
        Some(0.0),
        Some(2.0),
        Some("C:/audio/a.wav".into()),
    );
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.sync_take_from_flat();
        let mut second = clip.takes[0].clone();
        second.id = "take_b".into();
        clip.takes.push(second);
        clip.active_take_id = Some(clip.takes[0].id.clone());
    }
    (tl, clip_id)
}

/// “同步编辑所有 Take”必须把源窗口编辑当成**相对位移**：
/// - 只改 Clip 起点 / 长度 / 拉伸，绝不触碰其他 Take 的窗口；
/// - Slip 两端同移时，其他 Take 按自己的速率平移同样长的时间；
/// - trim 单端移动时，按该 Take 自己的方向改对应端点（不写绝对窗口）。
#[test]
fn sync_edits_apply_source_edits_as_relative_deltas() {
    let _sync_guard = SYNC_EDITS_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let original = crate::config::sync_edits_across_takes();
    crate::config::set_sync_edits_across_takes(true);

    let (mut tl, clip_id) = timeline_with_two_takes();
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = false;
        clip.length_sec = 2.0;
        clip.source_start_sec = 10.0;
        clip.source_end_sec = 12.0;
        clip.playback_rate = 1.0;
        clip.clip_playback_rate = 1.0;
        clip.sync_take_from_flat();
        let second = &mut clip.takes[1];
        second.playback_rate = 2.0;
        second.source_start_sec = 100.0;
        second.source_end_sec = 104.0;
        second.reversed = false;
        second.loop_enabled = false;
    }

    // ① 只移动 Clip 起点：容器级编辑，其他 Take 的源窗口一字不动。
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            start_sec: Some(5.0),
            ..Default::default()
        },
    );
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!((clip.takes[1].source_start_sec - 100.0).abs() < 1e-9);
        assert!((clip.takes[1].source_end_sec - 104.0).abs() < 1e-9);
    }

    // ② Slip：active 源窗口整体 +0.5s；第二个 Take 速率 2 ⇒ 源域 +1.0s。
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            source_start_sec: Some(10.5),
            source_end_sec: Some(12.5),
            ..Default::default()
        },
    );
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!((clip.source_start_sec - 10.5).abs() < 1e-9);
        assert!((clip.source_end_sec - 12.5).abs() < 1e-9);
        assert!((clip.takes[1].source_start_sec - 101.0).abs() < 1e-9);
        assert!((clip.takes[1].source_end_sec - 105.0).abs() < 1e-9);
    }

    // ③ 左缘裁切 +0.5s：active 的 ss 10.5→11.0、se 不变；第二个 Take
    // 速率 2 ⇒ ss +1.0（se 固定），窗口长度仍由新 Clip 长度×速率决定。
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            start_sec: Some(5.5),
            length_sec: Some(1.5),
            source_start_sec: Some(11.0),
            source_end_sec: Some(12.5),
            ..Default::default()
        },
    );
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!((clip.takes[1].source_start_sec - 102.0).abs() < 1e-9);
        assert!((clip.takes[1].source_end_sec - 105.0).abs() < 1e-9);
    }

    // ④ 拉伸（长度 + Clip 倍率）：仍然不写其他 Take 的源窗口。
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            length_sec: Some(1.0),
            clip_playback_rate: Some(2.0),
            ..Default::default()
        },
    );
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert!((clip.takes[1].source_start_sec - 102.0).abs() < 1e-9);
        assert!((clip.takes[1].source_end_sec - 105.0).abs() < 1e-9);
    }

    crate::config::set_sync_edits_across_takes(original);
}

#[test]
fn bulk_patch_channel_mode_follows_the_global_sync_setting() {
    // 复用本模块既有的同步设置守卫：该全局的其它用例也持有同一把锁。
    let _sync_guard = SYNC_EDITS_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let original = crate::config::sync_edits_across_takes();

    let (mut tl, clip_id) = timeline_with_two_takes();
    crate::config::set_sync_edits_across_takes(true);
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            channel_mode: Some(2),
            ..Default::default()
        },
    );
    {
        let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        assert_eq!(clip.takes[1].channel_mode, 2, "全局开启时同步到全部 take");
    }

    let (mut tl2, clip_id2) = timeline_with_two_takes();
    crate::config::set_sync_edits_across_takes(false);
    tl2.patch_clip_state(
        &clip_id2,
        ClipStatePatch {
            channel_mode: Some(2),
            ..Default::default()
        },
    );
    {
        let clip = tl2.clips.iter().find(|c| c.id == clip_id2).unwrap();
        assert_eq!(clip.channel_mode, 2, "active 投影始终同步");
        assert_eq!(clip.takes[0].channel_mode, 2);
        assert_eq!(clip.takes[1].channel_mode, 0, "全局关闭时只改 active take");
    }

    crate::config::set_sync_edits_across_takes(original);
}

#[test]
fn bulk_patch_normalizes_out_of_range_channel_mode() {
    let (mut tl, clip_id) = timeline_with_two_takes();
    tl.patch_clip_state(
        &clip_id,
        ClipStatePatch {
            channel_mode: Some(42),
            ..Default::default()
        },
    );
    let clip = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    assert_eq!(clip.channel_mode, 0, "越界模式回落 Normal");
    assert_eq!(clip.takes[0].channel_mode, 0);
    assert_eq!(clip.takes[1].channel_mode, 0);
}

#[test]
fn bulk_patch_channel_mode_applies_to_every_selected_clip() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let a = tl.add_clip(
        Some(track_id.clone()),
        Some("A".into()),
        Some(0.0),
        Some(1.0),
        None,
    );
    let b = tl.add_clip(Some(track_id), Some("B".into()), Some(2.0), Some(1.0), None);
    tl.patch_clips_state(&[
        BulkClipStatePatch {
            clip_id: a.clone(),
            patch: ClipStatePatch {
                channel_mode: Some(2),
                ..Default::default()
            },
        },
        BulkClipStatePatch {
            clip_id: b.clone(),
            patch: ClipStatePatch {
                channel_mode: Some(4),
                ..Default::default()
            },
        },
    ]);
    let find = |id: &str| tl.clips.iter().find(|c| c.id == id).unwrap();
    assert_eq!(find(&a).channel_mode, 2);
    assert_eq!(find(&b).channel_mode, 4);
}

#[test]
fn ripple_track_mode_moves_following_clips_on_same_track_only() {
    let mut timeline = TimelineState::default();
    let track_a = timeline.add_track(Some("A".into()), None, None);
    let track_b = timeline.add_track(Some("B".into()), None, None);

    let a0 = timeline.add_clip(
        Some(track_a.clone()),
        Some("a0".into()),
        Some(0.0),
        Some(2.0),
        None,
    );
    let a1 = timeline.add_clip(
        Some(track_a.clone()),
        Some("a1".into()),
        Some(2.0),
        Some(2.0),
        None,
    );
    let a2 = timeline.add_clip(
        Some(track_a.clone()),
        Some("a2".into()),
        Some(4.0),
        Some(2.0),
        None,
    );
    let b0 = timeline.add_clip(
        Some(track_b.clone()),
        Some("b0".into()),
        Some(2.0),
        Some(2.0),
        None,
    );

    let edited: Vec<&str> = vec![a1.as_str()];
    let affected: HashSet<String> = HashSet::from([track_a]);
    let shifted = timeline.ripple_shift_clips(&edited, Some(&affected), 2.0, 1.0, false);

    // A 轨上的后续剪辑 a2 右移 1s。
    assert!(shifted.contains(&a2));
    // 被编辑的 a1 与更早的 a0 不动。
    assert!(!shifted.contains(&a1));
    assert!(!shifted.contains(&a0));
    // B 轨上的 b0（与 a1 同时刻）不动（Track 模式）。
    assert!(!shifted.contains(&b0));

    assert_eq!(find_clip_start(&timeline, &a0), 0.0);
    assert_eq!(find_clip_start(&timeline, &a1), 2.0);
    assert_eq!(find_clip_start(&timeline, &a2), 5.0);
    assert_eq!(find_clip_start(&timeline, &b0), 2.0);
}

#[test]
fn ripple_all_mode_moves_following_clips_on_every_track() {
    let mut timeline = TimelineState::default();
    let track_a = timeline.add_track(Some("A".into()), None, None);
    let track_b = timeline.add_track(Some("B".into()), None, None);

    let a1 = timeline.add_clip(
        Some(track_a.clone()),
        Some("a1".into()),
        Some(2.0),
        Some(2.0),
        None,
    );
    let a2 = timeline.add_clip(
        Some(track_a.clone()),
        Some("a2".into()),
        Some(4.0),
        Some(2.0),
        None,
    );
    let b0 = timeline.add_clip(
        Some(track_b.clone()),
        Some("b0".into()),
        Some(2.0),
        Some(4.0),
        None,
    );

    // 删除 a1（2~4s）：All 模式下所有轨道上 start >= 2 的后续剪辑左移 2s。
    let delta = 2.0 - 4.0; // origin - old_right_edge
    let edited: Vec<&str> = vec![a1.as_str()];
    let shifted = timeline.ripple_shift_clips(&edited, None, 2.0, delta, false);

    assert_eq!(find_clip_start(&timeline, &a2), 2.0);
    // b0 起点 2 >= origin 2，被平移左移 2s → 0。
    assert_eq!(find_clip_start(&timeline, &b0), 0.0);
    assert!(shifted.contains(&a2));
    assert!(shifted.contains(&b0));
}

#[test]
fn ripple_off_and_zero_delta_are_noops() {
    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("A".into()), None, None);
    let _a0 = timeline.add_clip(
        Some(track.clone()),
        Some("a0".into()),
        Some(0.0),
        Some(2.0),
        None,
    );
    let a1 = timeline.add_clip(
        Some(track.clone()),
        Some("a1".into()),
        Some(2.0),
        Some(2.0),
        None,
    );
    let a2 = timeline.add_clip(
        Some(track.clone()),
        Some("a2".into()),
        Some(4.0),
        Some(2.0),
        None,
    );

    // delta = 0（如“锁定参数线关闭时的纯纵向/无位移编辑”）不产生平移。
    let shifted = timeline.ripple_shift_clips(&[a1.as_str()], None, 2.0, 0.0, false);
    assert!(shifted.is_empty());
    assert_eq!(find_clip_start(&timeline, &a2), 4.0);
}

#[test]
fn close_gaps_anchors_on_previous_clip_tail() {
    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("A".into()), None, None);
    let other = timeline.add_track(Some("B".into()), None, None);
    let _a0 = timeline.add_clip(
        Some(track.clone()),
        Some("a0".into()),
        Some(1.0),
        Some(2.0),
        None,
    );
    let _a1 = timeline.add_clip(
        Some(track.clone()),
        Some("a1".into()),
        Some(8.0),
        Some(1.0),
        None,
    );
    let _a2 = timeline.add_clip(
        Some(track.clone()),
        Some("a2".into()),
        Some(12.0),
        Some(2.0),
        None,
    );
    let _a3 = timeline.add_clip(
        Some(track.clone()),
        Some("a3".into()),
        Some(14.5),
        Some(0.5),
        None,
    );
    // 其他轨道不受影响。
    let _b0 = timeline.add_clip(
        Some(other.clone()),
        Some("b0".into()),
        Some(8.0),
        Some(1.0),
        None,
    );

    let start_of = |tl: &TimelineState, name: &str| {
        tl.clips
            .iter()
            .find(|c| c.name == name)
            .map(|c| c.start_sec)
            .unwrap_or(f64::NAN)
    };

    // 在 a0、a1 之间的空隙（T0=6.0）右键：a1 头对齐 a0 尾（3.0），后续依次首尾相连。
    let moves = timeline.close_track_gaps_moves(&track, 6.0);
    timeline.move_clips(&moves, false);
    assert_eq!(start_of(&timeline, "a0"), 1.0);
    assert_eq!(start_of(&timeline, "a1"), 3.0);
    assert_eq!(start_of(&timeline, "a2"), 4.0);
    assert_eq!(start_of(&timeline, "a3"), 6.0);
    assert_eq!(start_of(&timeline, "b0"), 8.0);
    // 移动集只包含受影响轨道上 T0 之后的 Clip。
    assert_eq!(moves.len(), 3);
    assert!(moves.iter().all(|m| {
        let c = timeline.clips.iter().find(|c| c.id == m.clip_id).unwrap();
        c.track_id == track
    }));
}

#[test]
fn close_gaps_without_previous_clip_anchors_at_project_start() {
    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("A".into()), None, None);
    let a0 = timeline.add_clip(
        Some(track.clone()),
        Some("a0".into()),
        Some(10.0),
        Some(2.0),
        None,
    );
    let a1 = timeline.add_clip(
        Some(track.clone()),
        Some("a1".into()),
        Some(15.0),
        Some(1.0),
        None,
    );

    // 前方无 Clip：第一个受影响 Clip 对齐工程最开头（0）。
    let moves = timeline.close_track_gaps_moves(&track, 5.0);
    timeline.move_clips(&moves, false);
    assert_eq!(find_clip_start(&timeline, &a0), 0.0);
    assert_eq!(find_clip_start(&timeline, &a1), 2.0);
}

#[test]
fn close_gaps_treats_clip_containing_click_as_anchor_and_keeps_overlaps() {
    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("A".into()), None, None);
    // a1 重叠在 a0 尾部上（不动）；a3 与 a2 原本重叠（跟随 a2 的位移，
    // 保持交叠）；a4 与 a3 之间有正向间隙（闭合到重叠群末端）。
    let a0 = timeline.add_clip(
        Some(track.clone()),
        Some("a0".into()),
        Some(1.0),
        Some(3.0),
        None,
    );
    let a1 = timeline.add_clip(
        Some(track.clone()),
        Some("a1".into()),
        Some(3.5),
        Some(1.0),
        None,
    );
    let a2 = timeline.add_clip(
        Some(track.clone()),
        Some("a2".into()),
        Some(6.0),
        Some(2.0),
        None,
    );
    let a3 = timeline.add_clip(
        Some(track.clone()),
        Some("a3".into()),
        Some(7.0),
        Some(1.0),
        None,
    );
    let a4 = timeline.add_clip(
        Some(track.clone()),
        Some("a4".into()),
        Some(20.0),
        Some(1.0),
        None,
    );

    // T0=2.0 落在 a0 内：a0/a1 不动；a2 闭合 a1 尾后的间隙（→4.5）；
    // a3 与 a2 原本重叠 → 继承 a2 的 -1.5 位移（→5.5）；a4 闭合到
    // 就位内容尾端 6.5。
    let moves = timeline.close_track_gaps_moves(&track, 2.0);
    timeline.move_clips(&moves, false);
    assert_eq!(find_clip_start(&timeline, &a0), 1.0);
    assert_eq!(find_clip_start(&timeline, &a1), 3.5);
    assert_eq!(find_clip_start(&timeline, &a2), 4.5);
    assert_eq!(find_clip_start(&timeline, &a3), 5.5);
    assert_eq!(find_clip_start(&timeline, &a4), 6.5);
}

#[test]
fn silence_removal_close_splits_removes_and_compacts() {
    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("A".into()), None, None);
    let clip_id = timeline.add_clip(
        Some(track.clone()),
        Some("a".into()),
        Some(0.0),
        Some(10.0),
        None,
    );

    let outcome = timeline.apply_silence_removal(
        &[(clip_id.clone(), vec![(2.0, 4.0), (6.0, 8.0)])],
        SilenceRemovalAction::Close,
        true,
        0.005,
        false,
    );
    // 3 个发声段保留：[0,2] [2,4] [4,6]，静音段被删除。
    assert_eq!(outcome.kept_clip_ids.len(), 3);
    assert_eq!(timeline.clips.len(), 3);
    let mut starts: Vec<f64> = timeline.clips.iter().map(|c| c.start_sec).collect();
    starts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(starts, vec![0.0, 2.0, 4.0]);
    // 切边淡化：首段无 fade-in、有 fade-out；中间段两者皆有；末段反之。
    let first = timeline.clips.iter().find(|c| c.start_sec == 0.0).unwrap();
    assert!(first.fade_in_sec.abs() < 1e-9);
    assert!((first.fade_out_sec - 0.005).abs() < 1e-9);
    let middle = timeline.clips.iter().find(|c| c.start_sec == 2.0).unwrap();
    assert!((middle.fade_in_sec - 0.005).abs() < 1e-9);
    assert!((middle.fade_out_sec - 0.005).abs() < 1e-9);
    let last = timeline.clips.iter().find(|c| c.start_sec == 4.0).unwrap();
    assert!((last.fade_in_sec - 0.005).abs() < 1e-9);
    assert!(last.fade_out_sec.abs() < 1e-9);
    assert!(outcome.removed_clip_ids.len() == 2);
    let _ = clip_id;
}

#[test]
fn silence_removal_keep_preserves_gaps() {
    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("A".into()), None, None);
    let clip_id = timeline.add_clip(
        Some(track.clone()),
        Some("a".into()),
        Some(0.0),
        Some(10.0),
        None,
    );

    let outcome = timeline.apply_silence_removal(
        &[(clip_id.clone(), vec![(2.0, 4.0), (6.0, 8.0)])],
        SilenceRemovalAction::Keep,
        true,
        0.0,
        false,
    );
    // 保留间隙：发声段位置不变。
    assert_eq!(outcome.kept_clip_ids.len(), 3);
    let mut starts: Vec<f64> = timeline.clips.iter().map(|c| c.start_sec).collect();
    starts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_eq!(starts, vec![0.0, 4.0, 8.0]);
}

#[test]
fn silence_removal_split_keeps_silent_pieces() {
    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("A".into()), None, None);
    let clip_id = timeline.add_clip(
        Some(track.clone()),
        Some("a".into()),
        Some(0.0),
        Some(10.0),
        None,
    );

    let outcome = timeline.apply_silence_removal(
        &[(clip_id.clone(), vec![(2.0, 4.0)])],
        SilenceRemovalAction::Split,
        true,
        0.0,
        false,
    );
    // 仅切分：全部段（含静音段）保留，不做淡化。
    assert_eq!(outcome.kept_clip_ids.len(), 3);
    assert_eq!(outcome.removed_clip_ids.len(), 0);
    assert!(timeline.clips.iter().all(|c| c.fade_in_sec.abs() < 1e-9));
}

#[test]
fn silence_removal_fully_silent_clip_is_removed_or_kept() {
    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("A".into()), None, None);
    let clip_id = timeline.add_clip(
        Some(track.clone()),
        Some("a".into()),
        Some(1.0),
        Some(4.0),
        None,
    );

    // 删除全静音 Clip。
    let outcome = timeline.apply_silence_removal(
        &[(clip_id.clone(), vec![(1.0, 5.0)])],
        SilenceRemovalAction::Close,
        true,
        0.0,
        false,
    );
    assert_eq!(outcome.removed_clip_ids, vec![clip_id.clone()]);
    assert!(timeline.clips.is_empty());

    // delete_silent_clips = false → 保留原样。
    let clip_id2 = timeline.add_clip(
        Some(track.clone()),
        Some("b".into()),
        Some(1.0),
        Some(4.0),
        None,
    );
    let outcome = timeline.apply_silence_removal(
        &[(clip_id2.clone(), vec![(1.0, 5.0)])],
        SilenceRemovalAction::Close,
        false,
        0.0,
        false,
    );
    assert_eq!(outcome.kept_clip_ids, vec![clip_id2]);
    assert_eq!(timeline.clips.len(), 1);
}

#[test]
fn close_gaps_click_after_last_clip_is_noop() {
    let mut timeline = TimelineState::default();
    let track = timeline.add_track(Some("A".into()), None, None);
    let _a0 = timeline.add_clip(
        Some(track.clone()),
        Some("a0".into()),
        Some(1.0),
        Some(2.0),
        None,
    );
    // 点击位置在所有 Clip 之后 → 无受影响 Clip。
    assert!(timeline.close_track_gaps_moves(&track, 10.0).is_empty());
}

#[test]
fn create_clips_bulk_creates_multiple_snapshot_clips() {
    let mut timeline = TimelineState::default();
    let track_id = timeline.add_track(Some("Track".to_string()), None, None);

    let created = timeline.create_clips_bulk(&CreateClipsBulkPayload {
        templates: vec![
            CreateClipTemplatePayload {
                track_id: track_id.clone(),
                name: "Snap A".into(),
                start_sec: 1.0,
                length_sec: 2.0,
                source_clip_id: None,
                source_path: Some("a.wav".into()),
                gain: Some(1.25),
                clip_gain: None,
                muted: Some(true),
                source_start_sec: Some(0.3),
                source_end_sec: Some(1.8),
                playback_rate: Some(0.8),
                reversed: Some(true),
                loop_enabled: None,
                snap_offset_sec: None,
                fade_in_sec: Some(0.15),
                fade_out_sec: Some(0.25),
                fade_in_shape: Some(5.0),
                fade_out_shape: Some(1.0),
                fade_in_dir: Some(-0.25),
                fade_out_dir: None,
                auto_fade_in_sec: None,
                auto_fade_out_sec: None,
                linked_params: None,
                midi_fill_gaps: Some(false),
                midi_note_data: None,
            },
            CreateClipTemplatePayload {
                track_id,
                name: "Snap B".into(),
                start_sec: 4.0,
                length_sec: 1.5,
                source_clip_id: None,
                source_path: None,
                gain: Some(0.9),
                clip_gain: None,
                muted: Some(false),
                source_start_sec: Some(0.0),
                source_end_sec: Some(1.5),
                playback_rate: Some(1.0),
                reversed: Some(false),
                loop_enabled: None,
                snap_offset_sec: None,
                fade_in_sec: Some(0.05),
                fade_out_sec: Some(0.1),
                fade_in_shape: Some(0.0),
                fade_out_shape: Some(5.0),
                fade_in_dir: None,
                fade_out_dir: None,
                auto_fade_in_sec: None,
                auto_fade_out_sec: None,
                linked_params: None,
                midi_fill_gaps: Some(false),
                midi_note_data: None,
            },
        ],
        select_created_clips: true,
    });

    assert_eq!(created.len(), 2);
    let first = timeline
        .clips
        .iter()
        .find(|clip| clip.id == created[0])
        .expect("first created clip");
    assert_eq!(first.name, "Snap A");
    assert!((first.start_sec - 1.0).abs() < 1e-6);
    assert_eq!(first.gain, 1.25);
    assert!(first.muted);
    assert!((first.source_start_sec - 0.3).abs() < 1e-6);
    assert!((first.source_end_sec - 1.8).abs() < 1e-6);
    assert_eq!(first.fade_in_shape, 5.0);
    assert_eq!(first.fade_out_shape, 1.0);
    assert_eq!(
        timeline.selected_clip_id.as_deref(),
        Some(created[0].as_str())
    );
}

#[test]
fn create_clips_bulk_uses_source_clip_id_when_available() {
    let mut timeline = TimelineState::default();
    let track_id = timeline.add_track(Some("Track".to_string()), None, None);
    let source_clip_id = timeline.add_clip(
        Some(track_id.clone()),
        Some("Source".into()),
        Some(0.5),
        Some(1.0),
        Some("source.wav".into()),
    );

    timeline.patch_clip_state(
        &source_clip_id,
        ClipStatePatch {
            take_gain: Some(1.5),
            muted: Some(true),
            source_start_sec: Some(0.25),
            source_end_sec: Some(0.9),
            playback_rate: Some(0.8),
            reversed: Some(true),
            fade_in_sec: Some(0.1),
            fade_out_sec: Some(0.2),
            fade_in_dir: Some(-0.5),
            fade_out_dir: Some(0.75),
            ..Default::default()
        },
    );
    if let Some(source_clip) = timeline
        .clips
        .iter_mut()
        .find(|clip| clip.id == source_clip_id)
    {
        source_clip.color = "amber".into();
    }

    let created = timeline.create_clips_bulk(&CreateClipsBulkPayload {
        templates: vec![CreateClipTemplatePayload {
            track_id: track_id.clone(),
            name: "Pasted".into(),
            start_sec: 3.0,
            length_sec: 1.0,
            source_clip_id: Some(source_clip_id.clone()),
            source_path: Some("source.wav".into()),
            gain: Some(1.5),
            clip_gain: None,
            muted: Some(true),
            source_start_sec: Some(0.25),
            source_end_sec: Some(0.9),
            playback_rate: Some(0.8),
            reversed: Some(true),
            loop_enabled: None,
            snap_offset_sec: None,
            fade_in_sec: Some(0.1),
            fade_out_sec: Some(0.2),
            fade_in_shape: Some(6.0),
            fade_out_shape: Some(3.0),
            fade_in_dir: Some(0.4),
            fade_out_dir: None,
            auto_fade_in_sec: None,
            auto_fade_out_sec: None,
            linked_params: None,
            midi_fill_gaps: Some(false),
            midi_note_data: None,
        }],
        select_created_clips: true,
    });

    let pasted = timeline
        .clips
        .iter()
        .find(|clip| clip.id == created[0])
        .expect("pasted clip");
    assert_eq!(pasted.name, "Pasted");
    assert!((pasted.start_sec - 3.0).abs() < 1e-6);
    assert_eq!(pasted.color, "amber");
    assert_eq!(pasted.source_path.as_deref(), Some("source.wav"));
    assert_eq!(pasted.gain, 1.5);
    assert!(pasted.muted);
    assert!(pasted.reversed);
    // Paste/clone path: explicit template fields override the source, dir is
    // clamped to [-1, 1].
    assert_eq!(pasted.fade_out_shape, 3.0);
    assert!((pasted.fade_in_dir - 0.4).abs() < 1e-9);
    assert!((pasted.fade_out_dir - 0.75).abs() < 1e-9);
}

#[test]
fn duplicate_clips_bulk_duplicates_multiple_clips_with_delta() {
    let mut timeline = TimelineState::default();
    let track_id = timeline.add_track(Some("Track".to_string()), None, None);
    timeline.add_clip(
        Some(track_id.clone()),
        Some("A".into()),
        Some(0.0),
        Some(1.0),
        None,
    );
    timeline.add_clip(Some(track_id), Some("B".into()), Some(2.0), Some(1.5), None);

    let source_ids: Vec<String> = timeline.clips.iter().map(|clip| clip.id.clone()).collect();
    let created = timeline.duplicate_clips_bulk(&DuplicateClipsBulkPayload {
        source_clip_ids: source_ids,
        delta_sec: 1.25,
        track_mode: DuplicateClipsTrackMode::SameTrack,
        copy_linked_params: false,
        select_created_clips: true,
        apply_auto_crossfade: false,
        place_on_selected_track: false,
        rename_copies: None,
    });

    assert_eq!(created.len(), 2);
    assert_eq!(timeline.clips.len(), 4);
    assert!(timeline
        .clips
        .iter()
        .any(|clip| (clip.start_sec - 1.25).abs() < 1e-6));
    assert!(timeline
        .clips
        .iter()
        .any(|clip| (clip.start_sec - 3.25).abs() < 1e-6));
    assert!(timeline.clips.iter().any(|clip| clip.name == "A Copy"));
}

#[test]
fn duplicate_clips_bulk_can_preserve_source_names() {
    let mut timeline = TimelineState::default();
    let track_id = timeline.add_track(Some("Track".to_string()), None, None);
    timeline.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(1.0), None);

    let source_clip_id = timeline.clips[0].id.clone();
    let created = timeline.duplicate_clips_bulk(&DuplicateClipsBulkPayload {
        source_clip_ids: vec![source_clip_id],
        delta_sec: 1.0,
        track_mode: DuplicateClipsTrackMode::SameTrack,
        copy_linked_params: false,
        select_created_clips: true,
        apply_auto_crossfade: false,
        place_on_selected_track: false,
        rename_copies: Some(false),
    });

    let duplicated = timeline
        .clips
        .iter()
        .find(|clip| clip.id == created[0])
        .expect("duplicated clip");
    assert_eq!(duplicated.name, "A");
}

#[test]
fn duplicate_clips_bulk_new_tracks_follow_source_track_order() {
    let mut timeline = TimelineState::default();
    let low_track_id = timeline.add_track(Some("Low".to_string()), None, None);
    let high_track_id = timeline.add_track(Some("High".to_string()), None, None);
    timeline.add_clip(
        Some(low_track_id.clone()),
        Some("Low Clip".into()),
        Some(0.0),
        Some(1.0),
        None,
    );
    timeline.add_clip(
        Some(high_track_id.clone()),
        Some("High Clip".into()),
        Some(0.5),
        Some(1.0),
        None,
    );

    let low_clip_id = timeline
        .clips
        .iter()
        .find(|clip| clip.track_id == low_track_id)
        .map(|clip| clip.id.clone())
        .expect("low clip");
    let high_clip_id = timeline
        .clips
        .iter()
        .find(|clip| clip.track_id == high_track_id)
        .map(|clip| clip.id.clone())
        .expect("high clip");

    let created = timeline.duplicate_clips_bulk(&DuplicateClipsBulkPayload {
        source_clip_ids: vec![high_clip_id, low_clip_id],
        delta_sec: 2.0,
        track_mode: DuplicateClipsTrackMode::NewTracks,
        copy_linked_params: false,
        select_created_clips: false,
        apply_auto_crossfade: false,
        place_on_selected_track: false,
        rename_copies: None,
    });

    assert_eq!(created.len(), 2);

    let original_track_count = 3usize;
    let new_tracks = &timeline.tracks[original_track_count..];
    assert_eq!(new_tracks.len(), 2);

    let low_duplicate = timeline
        .clips
        .iter()
        .find(|clip| created.contains(&clip.id) && clip.name == "Low Clip Copy")
        .expect("low duplicate");
    let high_duplicate = timeline
        .clips
        .iter()
        .find(|clip| created.contains(&clip.id) && clip.name == "High Clip Copy")
        .expect("high duplicate");

    assert_eq!(low_duplicate.track_id, new_tracks[0].id);
    assert_eq!(high_duplicate.track_id, new_tracks[1].id);
}

#[test]
fn clip_formant_morph_defaults_to_disabled_when_missing() {
    // Clip 的持久化格式是 snake_case（无 rename_all）；
    // formant_morph 缺失时必须反序列化为 None → 默认禁用。
    let json = serde_json::json!({
        "id": "clip-1",
        "track_id": "track_main",
        "name": "clip",
        "start_sec": 0.0,
        "length_sec": 1.0,
        "color": "#fff",
        "source_path": "demo.wav",
        "source_start_sec": 0.0,
        "source_end_sec": 1.0,
        "playback_rate": 1.0,
        "gain": 1.0,
        "muted": false,
        "fade_in_sec": 0.0,
        "fade_out_sec": 0.0,
        "fade_in_curve": "sine",
        "fade_out_curve": "sine"
    });

    let clip: Clip = serde_json::from_value(json).expect("clip should deserialize");
    let morph = clip.formant_morph.unwrap_or_default();
    assert!(!morph.enabled);
    assert_eq!(morph.target_f1_hz, 800.0);
    assert_eq!(morph.target_f2_hz, 1400.0);
    assert!((morph.strength - 0.50).abs() < 1e-6);
}

#[test]
fn pitch_reference_content_duration_uses_note_extent() {
    // 纯音高参考块（无源媒体）的内容时长 = 音符内容最大结束时间，
    // 使其 Loop 周期与普通媒体 Clip 完全一致（回绕整个内容，
    // 而非窗口跨度 [source_start, source_end]）。
    let json = serde_json::json!({
        "id": "pref-1",
        "track_id": "track_main",
        "name": "ref",
        "start_sec": 0.0,
        "length_sec": 4.5,
        "source_start_sec": 1.0,
        "source_end_sec": 2.0,
        "playback_rate": 1.0,
        "gain": 1.0,
        "muted": false,
        "fade_in_sec": 0.0,
        "fade_out_sec": 0.0,
        "fade_in_curve": "sine",
        "fade_out_curve": "sine",
        "midi_note_data": [
            {"startSec": 1.0, "endSec": 2.0, "note": 60.0, "velocity": 100, "channel": 0},
            {"startSec": 2.0, "endSec": 4.25, "note": 62.0, "velocity": 100, "channel": 0}
        ]
    });
    let mut clip: Clip = serde_json::from_value(json).expect("clip should deserialize");
    assert!(clip.source_path.is_none());
    assert_eq!(
        clip_source_media_duration_sec(&clip),
        Some(4.25),
        "content duration must come from note extent"
    );
    assert_ne!(
        clip_loop_cycle_span_sec(&clip),
        Some(1.0),
        "must NOT use the window span as cycle"
    );
    clip.loop_enabled = true;
    assert_eq!(clip_loop_cycle_span_sec(&clip), Some(4.25));
}

// ── 音高参考块（Pitch Reference）的分割：不变式 PN ──────────────

/// 造一个纯音高参考块（无源媒体），音符铺满 `[0, length_sec]`。
/// 返回 `(timeline, clip_id, 原始音符)`。
fn make_pitch_reference_clip(length_sec: f64) -> (TimelineState, String, Vec<MidiNoteEvent>) {
    let mut tl = TimelineState::default();
    let tid = tl.add_track(Some("T1".into()), None, None);
    let id = tl.add_clip(
        Some(tid),
        Some("ref".into()),
        Some(0.0),
        Some(length_sec),
        None,
    );
    // 四个逐秒音符：60 / 61 / 62 / 63 —— 分割后能一眼看出左右两段各显示哪一半。
    let notes: Vec<MidiNoteEvent> = (0..4)
        .map(|i| MidiNoteEvent {
            start_sec: i as f64,
            end_sec: i as f64 + 1.0,
            note: 60.0 + i as f32,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        })
        .collect();
    let clip = tl.clips.iter_mut().find(|c| c.id == id).unwrap();
    clip.midi_note_data = Some(notes.clone());
    clip.midi_fill_gaps = true;
    clip.color = "cyan".into();
    clip.pitch_range = Some(PitchRange {
        min: 0.0,
        max: 127.0,
    });
    // 不变式 PN 的基准形态：窗口 == 音符内容域。
    clip.source_start_sec = 0.0;
    clip.source_end_sec = length_sec;
    clip.playback_rate = 1.0;
    clip.reversed = false;
    clip.loop_enabled = false;
    clip.sync_take_from_flat();
    (tl, id, notes)
}

/// 分割音高参考块后，**两段都保留完整音符**，只有窗口按常规 Clip 的规则派生。
///
/// 回归背景：旧实现在 `split_clip_take_window` 里把右段音符平移 `-left_len`
/// 并裁剪/丢弃越界音符，与同一函数按**源域**派生的窗口坐标系不一致 ——
/// 右段的音符整体落在自己的窗口之外，音高线直接消失；Loop 下还会让内容
/// 时长 D 漂移，永久改变回绕周期。
#[test]
fn split_pitch_reference_keeps_full_notes_in_both_halves() {
    let (mut tl, clip_id, original) = make_pitch_reference_clip(4.0);
    let right_id = tl
        .split_clip(&clip_id, 2.0)
        .expect("splitting inside the clip must succeed");

    let left = tl
        .clips
        .iter()
        .find(|c| c.id == clip_id)
        .expect("left half");
    let right = tl
        .clips
        .iter()
        .find(|c| c.id == right_id)
        .expect("right half");

    // 音符一个字节都没动（这是"完全不影响音高线数据"的字面含义）。
    assert_eq!(left.midi_note_data.as_deref(), Some(original.as_slice()));
    assert_eq!(right.midi_note_data.as_deref(), Some(original.as_slice()));

    // 窗口/几何按常规 Clip 的规则派生。
    assert!((left.length_sec - 2.0).abs() < 1e-9);
    assert!((left.source_start_sec - 0.0).abs() < 1e-9);
    assert!((left.source_end_sec - 2.0).abs() < 1e-9);
    assert!((right.start_sec - 2.0).abs() < 1e-9);
    assert!((right.length_sec - 2.0).abs() < 1e-9);
    assert!((right.source_start_sec - 2.0).abs() < 1e-9);
    assert!((right.source_end_sec - 4.0).abs() < 1e-9);
}

/// 右段显示的必须是音高线的**后半段**（而不是空白、也不是整条线）。
///
/// 用生产路径 `build_fallback_pitch_from_midi`（引擎 / assemble / export
/// 共用的音符 → 可见曲线映射）来判定，避免在测试里复刻一份渲染数学。
#[test]
fn split_pitch_reference_right_half_shows_second_half_of_curve() {
    let (mut tl, clip_id, _) = make_pitch_reference_clip(4.0);
    let right_id = tl.split_clip(&clip_id, 2.0).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();

    let fp = 5.0;
    let (src_start, src_end, loop_cycle) = midi_remap_context(right);
    let curve = TimelineState::build_fallback_pitch_from_midi(
        right.length_sec,
        fp,
        right.midi_note_data.as_deref().unwrap_or(&[]),
        right.playback_rate,
        right.reversed,
        src_start,
        src_end,
        loop_cycle,
    );

    // 右段窗口 [2,4] → 只应出现 62 / 63；左半段的 60 / 61 一律不得出现。
    assert!(
        curve.iter().all(|&v| v == 0.0 || v >= 62.0),
        "left-half pitches leaked into the right half: {:?}",
        curve
    );
    assert_eq!(curve.first().copied(), Some(62.0));
    assert_eq!(curve.get(200).copied(), Some(63.0));
    // 4s 的音高线在右段里应当铺满 2s，而不是只剩零头。
    assert!(curve.iter().filter(|&&v| v > 0.0).count() >= 380);
}

/// Loop 下分割不得改变内容时长 D（= 音符最大结束时间），否则回绕周期漂移。
#[test]
fn split_pitch_reference_loop_keeps_content_duration() {
    let (mut tl, clip_id, _) = make_pitch_reference_clip(4.0);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = true;
        clip.sync_take_from_flat();
    }
    let right_id = tl.split_clip(&clip_id, 2.0).unwrap();

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();

    // 两段的内容时长仍是完整音符跨度 —— 裁剪音符会让它掉到 2.0。
    assert_eq!(clip_source_media_duration_sec(left), Some(4.0));
    assert_eq!(clip_source_media_duration_sec(right), Some(4.0));
    // Loop 左段保留原锚点；右段锚点按左段消费量对 D 回绕。
    assert!((left.source_start_sec - 0.0).abs() < 1e-9);
    assert!((right.source_start_sec - 2.0).abs() < 1e-9);
}

// ── can_split_at ─────────────────────────────────────────────
/// **不变量：`can_split_at` 与 `split_clip` 的判据逐点一致。**
///
/// 命令层靠 `can_split_at` 决定「要不要打撤销点」（空操作分割不得在历史里
/// 留下一步），前端靠它决定「在此处分割」是否可点。三者只要有一处漂移，
/// 就会重现用户报的两种症状之一：按了没反应，或撤销栈里塞满空步。
///
/// 这里用**同一批采样点**分别跑两个函数，断言二者同真同假 —— 比各自写死
/// 期望值更能防住将来的常数改动（比如把 1e-6 改成 1e-3）。
#[test]
fn can_split_at_matches_split_clip_edge_convention() {
    let mut tl = TimelineState::default();
    let tid = tl.add_track(Some("T1".into()), None, None);
    let clip = tl.add_clip(Some(tid), Some("A".into()), Some(1.0), Some(2.0), None);
    // 片段覆盖 [1.0, 3.0]。
    let samples = [
        -1.0,
        0.0,
        0.999,
        1.0,
        1.0 + 1e-9,
        1.0 + 1e-7,
        1.0 + 1e-5,
        1.5,
        3.0 - 1e-5,
        3.0 - 1e-7,
        3.0 - 1e-9,
        3.0,
        3.5,
        10.0,
        f64::NAN,
        f64::INFINITY,
    ];
    for t in samples {
        let mut probe = tl.clone();
        let cut = probe.split_clip(&clip, t).is_some();
        assert_eq!(
            tl.can_split_at(&clip, t),
            cut,
            "can_split_at 与 split_clip 在 t={t} 处不一致"
        );
    }
    // 不存在的 clip 一律不可分割（命令层据此直接返回，不打点）。
    assert!(!tl.can_split_at("no-such-clip", 1.5));
}

/// 空操作分割必须**零副作用**：不能新建 clip、不能改几何、不能动工程长度。
#[test]
fn split_at_edge_is_noop() {
    let mut tl = TimelineState::default();
    let tid = tl.add_track(Some("T1".into()), None, None);
    let clip = tl.add_clip(Some(tid), Some("A".into()), Some(1.0), Some(2.0), None);
    let before_clips = tl.clips.len();
    let before_project_sec = tl.project_sec;
    for t in [1.0, 3.0, 0.5, 99.0] {
        assert!(!tl.can_split_at(&clip, t), "t={t} 不该可分割");
        assert!(tl.split_clip(&clip, t).is_none(), "t={t} 不该产生右段");
    }
    assert_eq!(tl.clips.len(), before_clips);
    assert_eq!(tl.project_sec, before_project_sec);
}

// ── split_clips_at tests ──────────────────────────────────────
/// Split a grouped clip: left half keeps original group_id, right half gets new group_id.
#[test]
fn split_clips_at_basic() {
    let mut tl = TimelineState::default();
    let tid = tl.add_track(Some("T1".into()), None, None);
    let c1 = tl.add_clip(
        Some(tid.clone()),
        Some("A".into()),
        Some(0.0),
        Some(2.0),
        None,
    );
    let c2 = tl.add_clip(Some(tid), Some("B".into()), Some(3.0), Some(2.0), None);
    tl.group_clips(&[c1.clone(), c2.clone()]);

    let orig_group = tl
        .clips
        .iter()
        .find(|c| c.id == c1)
        .unwrap()
        .group_id
        .clone();
    assert!(orig_group.is_some());

    tl.split_clips_at(std::slice::from_ref(&c1), 1.0);

    // Left half (start_sec ≈ 0.0) keeps original group
    let left = tl
        .clips
        .iter()
        .find(|c| c.start_sec < 0.5 && c.id != c2)
        .unwrap();
    assert_eq!(left.group_id, orig_group);

    // Right half (start_sec ≈ 1.0) gets new group
    let right = tl
        .clips
        .iter()
        .find(|c| c.start_sec >= 0.5 && c.id != c2)
        .unwrap();
    assert!(right.group_id.is_some());
    assert_ne!(right.group_id, orig_group);
}

/// Right-side group with only 1 member gets dissolved after split.
#[test]
fn split_clips_at_dissolves_small_groups() {
    let mut tl = TimelineState::default();
    let tid = tl.add_track(Some("T1".into()), None, None);
    // c1 at 0.0..2.0, c2 at 0.5..0.8 (entirely left of split point at 1.0)
    let c1 = tl.add_clip(
        Some(tid.clone()),
        Some("A".into()),
        Some(0.0),
        Some(2.0),
        None,
    );
    let c2 = tl.add_clip(Some(tid), Some("B".into()), Some(0.5), Some(0.3), None);
    tl.group_clips(&[c1.clone(), c2.clone()]);

    // Split c1 at 1.0. c2 starts at 0.5 < 1.0 so stays in original (left) group.
    // Left group: left half of c1 + c2 = 2 members → survives.
    // Right group: right half of c1 only → 1 member → dissolved.
    tl.split_clips_at(std::slice::from_ref(&c1), 1.0);

    // Right half of c1 should have no group (dissolved)
    let right_half = tl
        .clips
        .iter()
        .find(|c| c.start_sec >= 0.9 && c.id != c2)
        .unwrap();
    assert!(
        right_half.group_id.is_none(),
        "right half should have no group"
    );

    // Left half and c2 should still be in the original group
    let left_half = tl
        .clips
        .iter()
        .find(|c| c.start_sec < 0.5 && c.id != c2)
        .unwrap();
    assert!(left_half.group_id.is_some(), "left half should keep group");
    assert!(
        tl.clips
            .iter()
            .find(|c| c.id == c2)
            .unwrap()
            .group_id
            .is_some(),
        "c2 should keep group"
    );
}

/// Unsplit clip entirely to the right of the split point moves to the new group.
#[test]
fn split_clips_at_unsplit_member_to_right() {
    let mut tl = TimelineState::default();
    let tid = tl.add_track(Some("T1".into()), None, None);
    let c1 = tl.add_clip(
        Some(tid.clone()),
        Some("left".into()),
        Some(0.0),
        Some(2.0),
        None,
    );
    let c2 = tl.add_clip(Some(tid), Some("right".into()), Some(2.5), Some(1.0), None);
    tl.group_clips(&[c1.clone(), c2.clone()]);

    let orig_group = tl
        .clips
        .iter()
        .find(|c| c.id == c1)
        .unwrap()
        .group_id
        .clone();

    // Split c1 at 1.0; c2 is at 2.5 > 1.0 so it goes to the right group
    tl.split_clips_at(std::slice::from_ref(&c1), 1.0);

    // c2 should have moved to the new right group
    let c2_after = tl.clips.iter().find(|c| c.id == c2).unwrap();
    assert!(c2_after.group_id.is_some());
    assert_ne!(c2_after.group_id, orig_group);
}

/// Unsplit clip to the left of the split point keeps the original group.
#[test]
fn split_clips_at_unsplit_member_stays_left() {
    let mut tl = TimelineState::default();
    let tid = tl.add_track(Some("T1".into()), None, None);
    let c1 = tl.add_clip(
        Some(tid.clone()),
        Some("early".into()),
        Some(0.0),
        Some(1.0),
        None,
    );
    let c2 = tl.add_clip(Some(tid), Some("later".into()), Some(3.0), Some(2.0), None);
    tl.group_clips(&[c1.clone(), c2.clone()]);

    let orig_group = tl
        .clips
        .iter()
        .find(|c| c.id == c1)
        .unwrap()
        .group_id
        .clone();

    // Split c2 at 4.0; c1 is at 0.0 < 4.0 so it stays in original group
    tl.split_clips_at(std::slice::from_ref(&c2), 4.0);

    let c1_after = tl.clips.iter().find(|c| c.id == c1).unwrap();
    assert_eq!(c1_after.group_id, orig_group);
}

/// Splitting clips from different groups simultaneously assigns distinct right-side groups.
#[test]
fn split_clips_at_mixed_groups() {
    let mut tl = TimelineState::default();
    let tid = tl.add_track(Some("T1".into()), None, None);

    // Group A
    let a1 = tl.add_clip(
        Some(tid.clone()),
        Some("A1".into()),
        Some(0.0),
        Some(2.0),
        None,
    );
    let a2 = tl.add_clip(
        Some(tid.clone()),
        Some("A2".into()),
        Some(3.0),
        Some(1.0),
        None,
    );
    tl.group_clips(&[a1.clone(), a2.clone()]);
    let group_a = tl
        .clips
        .iter()
        .find(|c| c.id == a1)
        .unwrap()
        .group_id
        .clone();

    // Group B
    let b1 = tl.add_clip(Some(tid), Some("B1".into()), Some(5.0), Some(2.0), None);
    let b2 = tl.add_clip(None, Some("B2".into()), Some(8.0), Some(1.0), None);
    tl.group_clips(&[b1.clone(), b2.clone()]);
    let group_b = tl
        .clips
        .iter()
        .find(|c| c.id == b1)
        .unwrap()
        .group_id
        .clone();

    assert_ne!(group_a, group_b);

    // Split one clip from each group（切割点必须落在对应 clip 范围内，
    // 否则 split 是无操作、不会产生右组 —— 见 split_clips_at 的 clamp 规则）
    tl.split_clips_at(std::slice::from_ref(&a1), 1.0);
    tl.split_clips_at(std::slice::from_ref(&b1), 6.0);

    // Each group should have at least 2 distinct group_ids after split (original + new)
    let mut groups: std::collections::HashSet<String> = std::collections::HashSet::new();
    for clip in &tl.clips {
        if let Some(ref gid) = clip.group_id {
            groups.insert(gid.clone());
        }
    }
    // Original group_a, new right group for A, original group_b, new right group for B
    assert!(
        groups.len() >= 4,
        "expected >=4 groups, got {}",
        groups.len()
    );
}

#[test]
fn split_clip_with_transition_fade_only_sets_boundary_fades() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(2.0), None);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // 本用例验证**非 Loop** 的分割窗口推进语义（新建 Clip 默认 Loop 开启）。
        clip.loop_enabled = false;
        clip.source_start_sec = 1.0;
        clip.source_end_sec = 5.0;
        clip.playback_rate = 2.0;
    }

    let options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::FadeOnly,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.1,
        duration_percent: 1.0,
        curve: Some("lateSlight".to_string()),
        overlap_fades: false,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 0.5, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    assert!((left.length_sec - 0.5).abs() < 1e-9);
    assert!((left.fade_out_sec - 0.1).abs() < 1e-9);
    assert!((left.source_end_sec - 2.0).abs() < 1e-9);
    assert!((right.start_sec - 0.5).abs() < 1e-9);
    assert!((right.length_sec - 1.5).abs() < 1e-9);
    assert!((right.fade_in_sec - 0.1).abs() < 1e-9);
    assert!((right.source_start_sec - 2.0).abs() < 1e-9);
    // 新版预设（lateSlight = 形状 2）：淡出侧默认曲率 -1、淡入侧 +1。
    assert_eq!(left.fade_out_shape, 2.0);
    assert_eq!(left.fade_out_dir, -1.0);
    assert_eq!(right.fade_in_shape, 2.0);
    assert_eq!(right.fade_in_dir, 1.0);
}

#[test]
fn split_transition_keep_preserves_original_fade_curves() {
    // "keep"（curve=None）= 分割后保留原 Clip 的淡化曲线类型，不再修改：
    // 只写淡化时长，不碰 shape/dir。
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(2.0), None);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.fade_out_shape = 3.5; // 小数变体（基础族 3）
        clip.fade_out_dir = 0.6;
        clip.fade_in_shape = 5.1;
        clip.fade_in_dir = -0.4;
    }

    let options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::FadeOnly,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.1,
        duration_percent: 1.0,
        curve: None, // "keep" → 调用层映射为 None
        overlap_fades: false,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 0.5, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    // 时长照常写入……
    assert!((left.fade_out_sec - 0.1).abs() < 1e-9);
    assert!((right.fade_in_sec - 0.1).abs() < 1e-9);
    // ……但曲线类型（形状/曲率）原样保留，包括小数变体。
    assert_eq!(left.fade_out_shape, 3.5);
    assert_eq!(left.fade_out_dir, 0.6);
    assert_eq!(right.fade_in_shape, 5.1);
    assert_eq!(right.fade_in_dir, -0.4);
}

/// 活跃 Take 为 MIDI 时，分割过渡（淡化 / 延伸重叠）必须被忽略：
/// 分割照常发生，但不得在 MIDI 块上写 fade / auto fade / 延长几何。
#[test]
fn split_transition_is_ignored_for_midi_active_take() {
    let note = MidiNoteEvent {
        start_sec: 0.0,
        end_sec: 1.0,
        note: 60.0,
        velocity: 100,
        channel: 0,
        muted: false,
        release_velocity: 0,
    };
    let make_clip = |tl: &mut TimelineState| -> String {
        let track_id = tl.add_track(Some("MIDI".to_string()), None, None);
        let clip_id = tl
            .add_clip(
                Some(track_id),
                Some("MIDI".into()),
                Some(0.0),
                Some(2.0),
                None,
            )
            .clone();
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.loop_enabled = false;
        clip.set_midi_take(crate::midi_take::MidiTakeData::new_midi_take(
            vec![note],
            2.0,
            "MIDI".into(),
        ));
        clip_id
    };

    // ① 淡化模式：不写 fade。
    let mut tl = TimelineState::default();
    let clip_id = make_clip(&mut tl);
    let fade_options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::FadeOnly,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.2,
        duration_percent: 1.0,
        curve: Some("linear".to_string()),
        overlap_fades: false,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 1.0, &fade_options)
        .expect("split should create right clip");
    {
        let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
        let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
        assert!((left.length_sec - 1.0).abs() < 1e-9);
        assert!((right.length_sec - 1.0).abs() < 1e-9);
        assert!((left.fade_out_sec - 0.0).abs() < 1e-9);
        assert!((right.fade_in_sec - 0.0).abs() < 1e-9);
    }

    // ② 延伸重叠模式：分割几何保持原样，不产生重叠/auto fade。
    let mut tl2 = TimelineState::default();
    let clip_id2 = make_clip(&mut tl2);
    let overlap_options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::ExtendOverlap,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.5,
        duration_percent: 1.0,
        curve: None,
        overlap_fades: true,
    };
    let right_id2 = tl2
        .split_clip_with_transition(&clip_id2, 1.0, &overlap_options)
        .expect("split should create right clip");
    {
        let left = tl2.clips.iter().find(|c| c.id == clip_id2).unwrap();
        let right = tl2.clips.iter().find(|c| c.id == right_id2).unwrap();
        assert!((left.length_sec - 1.0).abs() < 1e-9);
        assert!((right.start_sec - 1.0).abs() < 1e-9);
        assert!((right.length_sec - 1.0).abs() < 1e-9);
        assert!((left.auto_fade_out_sec - 0.0).abs() < 1e-9);
        assert!((right.auto_fade_in_sec - 0.0).abs() < 1e-9);
    }
}

#[test]
fn split_clip_with_transition_extend_overlap_preserves_source_position() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(2.0), None);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // 非 Loop 语义用例（新建 Clip 默认 Loop 开启）。
        clip.loop_enabled = false;
        clip.source_start_sec = 1.0;
        clip.source_end_sec = 5.0;
        clip.playback_rate = 2.0;
    }

    let options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::ExtendOverlap,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.1,
        duration_percent: 1.0,
        curve: Some("sSlight".to_string()),
        overlap_fades: true,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 0.5, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    assert!((left.length_sec - 0.6).abs() < 1e-9);
    assert!((left.source_end_sec - 2.2).abs() < 1e-9);
    assert!((left.auto_fade_out_sec - 0.2).abs() < 1e-9);
    assert!((left.fade_out_sec - 0.0).abs() < 1e-9);
    assert!((right.start_sec - 0.4).abs() < 1e-9);
    assert!((right.length_sec - 1.6).abs() < 1e-9);
    assert!((right.source_start_sec - 1.8).abs() < 1e-9);
    assert!((right.auto_fade_in_sec - 0.2).abs() < 1e-9);
    assert!((right.fade_in_sec - 0.0).abs() < 1e-9);

    // At the split point, both clips must still reference the same source position.
    let left_source_at_split = left.source_end_sec - (left.length_sec - 0.5) * 2.0;
    let right_source_at_split = right.source_start_sec + (0.5 - right.start_sec) * 2.0;
    assert!((left_source_at_split - 2.0).abs() < 1e-9);
    assert!((right_source_at_split - 2.0).abs() < 1e-9);
}

#[test]
fn split_clip_loop_keeps_window_and_wraps_right_piece() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(
        Some(track_id),
        Some("Looped".into()),
        Some(0.0),
        Some(6.0),
        None,
    );
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // 媒体总长 10s；Clip 锚点从 1s 进入，窗口 [1,3]。
        clip.source_start_sec = 1.0;
        clip.source_end_sec = 3.0;
        clip.duration_sec = Some(10.0);
        clip.playback_rate = 1.0;
        clip.loop_enabled = true;
    }

    let options = SplitTransitionOptions {
        enabled: false,
        mode: SplitTransitionMode::FadeOnly,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.0,
        duration_percent: 1.0,
        curve: None,
        overlap_fades: false,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 2.5, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();

    // 左段：保持锚点与窗口不变，仅缩短长度。
    assert!((left.length_sec - 2.5).abs() < 1e-9);
    assert!((left.source_start_sec - 1.0).abs() < 1e-9);
    assert!((left.source_end_sec - 3.0).abs() < 1e-9);
    assert!(left.loop_enabled);

    // 右段：切割点在整个媒体上的环绕位置 = floor_mod(1 + 2.5, 10) = 3.5
    // （Loop 模式下音频只依赖锚点与媒体时长，另一端字段保持原值）。
    assert!((right.start_sec - 2.5).abs() < 1e-9);
    assert!((right.length_sec - 3.5).abs() < 1e-9);
    assert!(right.loop_enabled);
    assert!((right.source_start_sec - 3.5).abs() < 1e-9);
    assert!((right.source_end_sec - 3.0).abs() < 1e-9);
}

#[test]
fn split_transition_extend_overlap_allows_loop_growth_beyond_media() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(2.0), None);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // 媒体只有 2 秒（duration 未设置时 source_file_duration_sec 回退
        // 到 source_end），窗口即整个媒体；Loop 下延伸不再受其限制。
        clip.source_start_sec = 0.0;
        clip.source_end_sec = 2.0;
        clip.duration_sec = Some(2.0);
        clip.loop_enabled = true;
    }

    let options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::ExtendOverlap,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.5,
        duration_percent: 1.0,
        curve: None,
        overlap_fades: false,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 1.0, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    // 左段向右延伸 0.5s：源窗口保持不变（循环回绕填充）。
    assert!((left.length_sec - 1.5).abs() < 1e-9);
    assert!((left.source_start_sec - 0.0).abs() < 1e-9);
    assert!((left.source_end_sec - 2.0).abs() < 1e-9);
    // 右段向左延伸 0.5s：锚点沿消费方向**等价回退并环绕**
    // （floor_mod(1.0 − 0.5, 2) = 0.5），保持原有内容的绝对时间线位置
    // —— 与非 Loop 分支"扩展窗口保内容位置"的语义一致；否则重叠区内
    // 左尾与右头会播放错相的内容。另一端字段在 Loop 下不参与渲染。
    assert!((right.start_sec - 0.5).abs() < 1e-9);
    assert!((right.length_sec - 1.5).abs() < 1e-9);
    assert!((right.source_start_sec - 0.5).abs() < 1e-9);
    assert!((right.source_end_sec - 2.0).abs() < 1e-9);
}

#[test]
fn split_clip_with_transition_percent_uses_combined_clip_length() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(2.0), None);

    let options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::FadeOnly,
        duration_unit: SplitTransitionDurationUnit::Percent,
        duration_sec: 999.0,
        duration_percent: 1.0,
        curve: None,
        overlap_fades: false,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 0.5, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    // 前 0.5s + 后 1.5s = 2.0s，1% = 0.02s
    assert!((left.fade_out_sec - 0.02).abs() < 1e-9);
    assert!((right.fade_in_sec - 0.02).abs() < 1e-9);
    assert!((left.length_sec - 0.5).abs() < 1e-9);
    assert!((right.length_sec - 1.5).abs() < 1e-9);
}

#[test]
fn split_clip_with_transition_overlap_without_fades_keeps_zero_fades() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(2.0), None);

    let options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::ExtendOverlap,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.1,
        duration_percent: 1.0,
        curve: None,
        overlap_fades: false,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 0.5, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    assert!((left.fade_out_sec - 0.0).abs() < 1e-9);
    assert!((right.fade_in_sec - 0.0).abs() < 1e-9);
    assert!((left.length_sec - 0.6).abs() < 1e-9);
    assert!((right.start_sec - 0.4).abs() < 1e-9);
    assert!((left.auto_fade_out_sec - 0.0).abs() < 1e-9);
    assert!((right.auto_fade_in_sec - 0.0).abs() < 1e-9);
}

#[test]
fn split_clip_with_transition_overlap_handles_reversed_clips() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(2.0), None);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // 非 Loop 语义用例（新建 Clip 默认 Loop 开启）。
        clip.loop_enabled = false;
        clip.source_start_sec = 3.0;
        clip.source_end_sec = 7.0;
        clip.playback_rate = 2.0;
        clip.reversed = true;
    }

    let options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::ExtendOverlap,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.1,
        duration_percent: 1.0,
        curve: Some("sSlight".to_string()),
        overlap_fades: true,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 0.5, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    assert!((left.length_sec - 0.6).abs() < 1e-9);
    assert!((left.source_start_sec - 5.8).abs() < 1e-9);
    assert!((right.start_sec - 0.4).abs() < 1e-9);
    assert!((right.length_sec - 1.6).abs() < 1e-9);
    assert!((right.source_end_sec - 6.2).abs() < 1e-9);
}

#[test]
fn split_clip_with_transition_overlap_clamps_near_timeline_start() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(2.0), None);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.source_start_sec = 1.0;
        clip.source_end_sec = 5.0;
        clip.playback_rate = 2.0;
    }

    let options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::ExtendOverlap,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.1,
        duration_percent: 1.0,
        curve: None,
        overlap_fades: true,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 0.005, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    assert!((left.length_sec - 0.105).abs() < 1e-9);
    assert!((right.start_sec - 0.0).abs() < 1e-9);
    assert!((right.length_sec - 2.0).abs() < 1e-9);
    assert!((right.source_start_sec - 1.0).abs() < 1e-9);
    assert!((left.auto_fade_out_sec - 0.105).abs() < 1e-9);
    assert!((right.auto_fade_in_sec - 0.105).abs() < 1e-9);
}

#[test]
fn split_clip_with_transition_overlap_grows_into_silence_beyond_material() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("A".into()), Some(0.0), Some(1.0), None);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // 非 Loop：向左/向右延伸均无界 —— 左段尾部越过素材末尾(3.0)的
        // 部分渲染为静音；不再按素材可用量钳制。
        clip.loop_enabled = false;
        clip.source_start_sec = 2.0;
        clip.source_end_sec = 3.0;
        clip.duration_sec = Some(3.0);
        clip.playback_rate = 1.0;
    }

    let options = SplitTransitionOptions {
        enabled: true,
        mode: SplitTransitionMode::ExtendOverlap,
        duration_unit: SplitTransitionDurationUnit::Seconds,
        duration_sec: 0.1,
        duration_percent: 1.0,
        curve: None,
        overlap_fades: true,
    };
    let right_id = tl
        .split_clip_with_transition(&clip_id, 0.95, &options)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();
    assert!((left.length_sec - 1.05).abs() < 1e-9);
    assert!((left.source_end_sec - 3.05).abs() < 1e-9);
    assert!((right.start_sec - 0.85).abs() < 1e-9);
    // 右段内容长度 0.05 + 头部延伸 0.1 = 0.15（尾部保持在原 clip 末端 1.0，
    // 延伸只向外侧扩展）。
    assert!((right.length_sec - 0.15).abs() < 1e-9);
    assert!((right.source_start_sec - 2.85).abs() < 1e-9);
    // 重叠 = 左尾增长 + 右头增长 = 0.2；写入时按各自长度钳制
    //（右段长 0.15 < 重叠 0.2）。
    assert!((left.auto_fade_out_sec - 0.2).abs() < 1e-9);
    assert!((right.auto_fade_in_sec - 0.15).abs() < 1e-9);
}

#[test]
fn split_clip_clears_auto_fades_on_cut_edges() {
    let mut tl = TimelineState::default();
    let track_id = tl.add_track(Some("Track".to_string()), None, None);
    let clip_id = tl.add_clip(Some(track_id), Some("B".into()), Some(0.0), Some(3.0), None);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // B 与左侧邻居的自动交叉淡化在 fadeIn，与右侧邻居的自动交叉淡化在 fadeOut。
        clip.fade_in_sec = 0.1;
        clip.fade_out_sec = 0.2;
        clip.auto_fade_in_sec = 0.4;
        clip.auto_fade_out_sec = 0.5;
    }

    let right_id = tl
        .split_clip(&clip_id, 1.5)
        .expect("split should create right clip");

    let left = tl.clips.iter().find(|c| c.id == clip_id).unwrap();
    let right = tl.clips.iter().find(|c| c.id == right_id).unwrap();

    // 切割产生的新边缘（左 clip 右缘、右 clip 左缘）不继承任何淡化（手动/自动）。
    assert!((left.fade_out_sec - 0.0).abs() < 1e-9);
    assert!((left.auto_fade_out_sec - 0.0).abs() < 1e-9);
    assert!((right.fade_in_sec - 0.0).abs() < 1e-9);
    assert!((right.auto_fade_in_sec - 0.0).abs() < 1e-9);

    // 外缘仍然保留对应侧淡化，并按新长度钳制。
    assert!((left.fade_in_sec - 0.1).abs() < 1e-9);
    assert!((left.auto_fade_in_sec - 0.4).abs() < 1e-9);
    assert!((right.fade_out_sec - 0.2).abs() < 1e-9);
    assert!((right.auto_fade_out_sec - 0.5).abs() < 1e-9);
}

#[test]
fn check_source_files_changed_uses_persisted_fingerprint_after_open_baseline_refresh() {
    let test_path = std::env::temp_dir().join(format!(
        "hifishifter_fingerprint_check_{}.bin",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&test_path);

    // 保存工程时磁盘上是内容 A。
    std::fs::write(&test_path, b"content-A").unwrap();
    let saved_fingerprint =
        crate::audio_utils::compute_file_fingerprint(&test_path).expect("fingerprint A");

    // 关闭工程后，用户在资源管理器中用内容 B 替换了同名文件。
    std::fs::write(&test_path, b"content-B-different").unwrap();

    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(
        Some(track_id),
        Some("A".into()),
        Some(0.0),
        Some(1.0),
        Some(test_path.display().to_string()),
    );

    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        // 模拟打开工程后的状态：持久化指纹仍是 A，但 mtime/size 已按 B 刷新。
        let meta = std::fs::metadata(&test_path).unwrap();
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs());
        clip.source_file_fingerprint = Some(saved_fingerprint);
        clip.source_file_size = Some(meta.len());
        clip.source_file_mtime = mtime;
        clip.sync_take_from_flat();
    }

    let changed = tl.check_source_files_changed().changed;
    assert!(
        changed.iter().any(|item| {
            item.clip_id == clip_id
                && item.source_path == test_path.display().to_string()
                && item.change == "modified"
        }),
        "fingerprint change must be detected even when mtime/size match the just-opened file"
    );

    // 用户重新加载 B 后，运行时指纹更新为 B，不应再报告变更。
    if let Some(clip) = tl.clips.iter_mut().find(|c| c.id == clip_id) {
        clip.source_file_fingerprint = crate::audio_utils::compute_file_fingerprint(&test_path);
        clip.sync_take_from_flat();
    }
    let changed = tl.check_source_files_changed().changed;
    assert!(
        changed.is_empty(),
        "same fingerprint must not report a change"
    );

    let _ = std::fs::remove_file(&test_path);
}

/// 验证"锁定参数线"移动剪辑时，pitch / tension / 自动化曲线（extra curves）
/// 都必须搬运到新位置，旧位置恢复默认。
#[test]
fn move_clips_linked_params_carry_all_curves() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(
        Some(track_id.clone()),
        Some("MoveLinked".into()),
        Some(0.0),
        Some(2.0),
        Some("C:/audio/a.wav".into()),
    );
    let root_track_id = tl.resolve_root_track_id(&track_id).unwrap();
    tl.ensure_params_for_root(&root_track_id);

    // 构造：用户编辑过的 pitch、非默认 tension、非默认 volume 自动化曲线。
    {
        let entry = tl.params_by_root_track.get_mut(&root_track_id).unwrap();
        let frames = (2.0f64 * 1000.0 / 5.0).ceil() as usize; // 2s @ 5ms = 400 帧
        for i in 0..frames {
            entry.pitch_edit[i] = 60.0 + (i as f32) * 0.1;
            entry.tension_edit[i] = 10.0 + (i as f32) * 0.05;
        }
        entry
            .extra_curves
            .insert("volume".to_string(), vec![0.8; frames]);
        entry.pitch_edit_user_modified = true;
    }

    // 向右移动 1 秒（锁定参数线开启）。
    tl.move_clips(
        &[MoveClipPayload {
            clip_id: clip_id.clone(),
            start_sec: 1.0,
            track_id: None,
            ..Default::default()
        }],
        true,
    );

    let fp = 5.0f64;
    let old_start = 0.0f64;
    let new_start = 1.0f64;
    let frames = (2.0 * 1000.0 / fp).ceil() as usize;
    let old_idx = (old_start * 1000.0 / fp) as usize; // 0
    let new_idx = (new_start * 1000.0 / fp) as usize; // 200

    let entry = tl.params_by_root_track.get(&root_track_id).unwrap();

    // 新范围：pitch / tension / volume 都应搬运到位。
    assert!(
        (entry.pitch_edit[new_idx] - 60.0).abs() < 1e-4,
        "pitch must follow the clip, got {}",
        entry.pitch_edit[new_idx]
    );
    assert!(
        (entry.tension_edit[new_idx] - 10.0).abs() < 1e-4,
        "tension must follow the clip, got {}",
        entry.tension_edit[new_idx]
    );
    let volume = entry
        .extra_curves
        .get("volume")
        .expect("volume curve must exist");
    assert!(
        (volume[new_idx] - 0.8).abs() < 1e-4,
        "volume curve must follow the clip, got {}",
        volume[new_idx]
    );

    // 旧范围：应恢复默认（tension=0、volume 默认值；pitch 在用户编辑过时被清 0）。
    assert!(
        entry.pitch_edit[old_idx] == 0.0,
        "vacated pitch range must be cleared, got {}",
        entry.pitch_edit[old_idx]
    );
    assert!(
        entry.tension_edit[old_idx] == 0.0,
        "vacated tension range must be cleared, got {}",
        entry.tension_edit[old_idx]
    );
    assert!(
        (volume[old_idx] - 1.0).abs() < 1e-4,
        "vacated volume range must be restored to default 1.0, got {}",
        volume[old_idx]
    );

    let _ = frames;
}

/// **锁定参数线移动**：曲线必须落在新片段**自己**的帧窗口上，旧位置不能留残渣。
///
/// 【回归对象】抽取 / 写回 / 清空都用 `floor`+`ceil`，而组装写原线用 `round`+`round`。
/// 起点小数部分 ≥ 0.5 时窗口整体早一帧：开头多带一帧邻居、**末尾漏掉片段自己的
/// 最后一帧**；清空窗口的终点又可能比片段末帧少一帧，旧位置留下残渣。
/// 抽取与写回的 `floor` 曾经互相抵消，所以这个缺陷只在"末帧丢失 + 旧位置残渣"
/// 这两处露头 —— 更难被当成"差一帧"来发现。
#[test]
fn move_clips_linked_params_land_on_the_fractional_clip_window() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    // 0.0026 s × 200 = 0.52 ⇒ 片段的第 0 帧在工程帧 1（`floor` 会给 0）。
    let clip_id = tl.add_clip(
        Some(track_id.clone()),
        Some("FractionalMove".into()),
        Some(0.0026),
        Some(1.0),
        Some("C:/audio/a.wav".into()),
    );
    let root_track_id = tl.resolve_root_track_id(&track_id).unwrap();
    tl.ensure_params_for_root(&root_track_id);

    let (old_start, old_end) = crate::frame_grid::clip_frame_window(0.0026, 1.0, 5.0);
    assert_eq!((old_start, old_end), (1, 201), "夹具前提");
    {
        let entry = tl.params_by_root_track.get_mut(&root_track_id).unwrap();
        if entry.pitch_edit.len() < old_end {
            entry.pitch_edit.resize(old_end, 0.0);
        }
        for frame in old_start..old_end {
            entry.pitch_edit[frame] = 64.0;
        }
        entry.pitch_edit_user_modified = true;
    }

    // 2.0026 s × 200 = 400.52 ⇒ 新窗口起点是工程帧 401。
    let new_start_sec = 2.0026;
    tl.move_clips(
        &[MoveClipPayload {
            clip_id,
            start_sec: new_start_sec,
            track_id: None,
            ..Default::default()
        }],
        true,
    );

    let (new_start, new_end) = crate::frame_grid::clip_frame_window(new_start_sec, 1.0, 5.0);
    assert_eq!((new_start, new_end), (401, 601), "夹具前提");
    let entry = tl.params_by_root_track.get(&root_track_id).unwrap();
    assert!(
        (entry.pitch_edit[new_start] - 64.0).abs() < 1e-4,
        "曲线必须落在新片段自己的首帧 {new_start}，实际 {}",
        entry.pitch_edit[new_start]
    );
    assert!(
        entry.pitch_edit[new_start - 1] <= 0.0,
        "新窗口之前不得有值（早一帧 ⇒ 开头多写一帧邻居的数据）"
    );
    assert!(
        (entry.pitch_edit[new_end - 1] - 64.0).abs() < 1e-4,
        "片段自己的最后一帧必须跟着走（旧窗口比片段早一帧时会漏掉它），实际 {}",
        entry.pitch_edit[new_end - 1]
    );
    for frame in old_start..old_end {
        assert!(
            entry.pitch_edit[frame] <= 0.0,
            "旧窗口第 {frame} 帧没清干净（残渣）"
        );
    }
}

/// 验证"锁定参数线"拉伸剪辑时，pitch / tension / 自动化曲线都被时域映射
/// 到新范围，且旧范围中不再被新范围覆盖的帧恢复为参考值。
/// 回归背景：旧前端实现只映射 pitch+tension，其余自动化曲线遗留在旧位置。
#[test]
fn stretch_linked_params_maps_all_curves() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let _clip_id = tl.add_clip(
        Some(track_id.clone()),
        Some("StretchLinked".into()),
        Some(1.0),
        Some(2.0),
        Some("C:/audio/a.wav".into()),
    );
    let root_track_id = tl.resolve_root_track_id(&track_id).unwrap();
    tl.ensure_params_for_root(&root_track_id);

    // 在 1~3s（帧 200..600）写入非默认曲线：pitch=60+0.1i、tension=10、volume=0.8。
    {
        let entry = tl.params_by_root_track.get_mut(&root_track_id).unwrap();
        let start_f = 200usize;
        for i in 0..400usize {
            entry.pitch_edit[start_f + i] = 60.0 + (i as f32) * 0.1;
            entry.tension_edit[start_f + i] = 10.0;
        }
        let mut volume = vec![1.0f32; entry.pitch_edit.len()];
        for value in &mut volume[start_f..start_f + 400] {
            *value = 0.8;
        }
        entry.extra_curves.insert("volume".to_string(), volume);
        entry.pitch_edit_user_modified = true;
    }

    // 拉伸并左移：[1.0s, 3.0s) → [0.0s, 1.0s)。
    tl.stretch_linked_params_in_root_range(
        &root_track_id,
        &[StretchLinkedRangeSec {
            old_start_sec: 1.0,
            old_length_sec: 2.0,
            new_start_sec: 0.0,
            new_length_sec: 1.0,
        }],
    );

    let entry = tl.params_by_root_track.get(&root_track_id).unwrap();
    // 新范围帧 0..200 应有映射后的值；旧范围帧 200..600 中不再被覆盖的
    // 部分应恢复参考值（tension→0、volume→1.0、pitch→pitch_orig=0）。
    assert!(
        (entry.tension_edit[0] - 10.0).abs() < 1e-4
            && (entry.tension_edit[100] - 10.0).abs() < 1e-4,
        "tension must follow the stretched clip"
    );
    assert!(
        entry.tension_edit[250] == 0.0,
        "vacated tension range must be reset, got {}",
        entry.tension_edit[250]
    );

    let volume = entry
        .extra_curves
        .get("volume")
        .expect("volume curve must exist");
    assert!(
        (volume[0] - 0.8).abs() < 1e-4 && (volume[100] - 0.8).abs() < 1e-4,
        "volume curve must follow the stretched clip"
    );
    assert!(
        (volume[250] - 1.0).abs() < 1e-4,
        "vacated volume range must be restored to default, got {}",
        volume[250]
    );

    assert!(
        (entry.pitch_edit[0] - 60.0).abs() < 1e-4,
        "pitch must follow the stretched clip, got {}",
        entry.pitch_edit[0]
    );
    assert!(
        entry.pitch_edit[250] == 0.0,
        "vacated pitch range must be restored to orig, got {}",
        entry.pitch_edit[250]
    );
    assert!(
        entry.pitch_edit_user_modified,
        "mapped pitch edits must keep the user-modified flag"
    );

    // 没有数据的参数不应被映射过程物化出来。
    assert!(
        !entry.extra_curves.contains_key("breath_gain"),
        "stretch mapping must not materialize curves for untouched params"
    );
}

/// ★ 回归：拉伸**不得把 `dyn` 的未画帧物化成显式目标电平**。
///
/// 症状（用户报告）：拉伸拖拽期间波形正常，**松手后反而崩溃**。原因是提交时
/// `stretch_linked_params_in_root_range` 用通用线性重采样处理 `dyn`，在
/// 「沿用原声」哨兵（−1）与相邻真实目标之间插出一串中间值；落进 `(0, 目标)`
/// 的那些被增益语义当成显式目标 ⇒ 该段被压成静音。因为写的是持久状态，
/// 撤销前不会恢复。
#[test]
fn stretch_linked_params_keeps_dyn_sentinels_unset() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    tl.add_clip(
        Some(track_id.clone()),
        Some("DynStretch".into()),
        Some(1.0),
        Some(2.0),
        Some("C:/audio/a.wav".into()),
    );
    let root_track_id = tl.resolve_root_track_id(&track_id).unwrap();
    tl.ensure_params_for_root(&root_track_id);

    // 1~3s（帧 200..600）里只在 [300, 500) 画了 0.6，其余全未画。
    const DRAWN: f32 = 0.6;
    {
        let entry = tl.params_by_root_track.get_mut(&root_track_id).unwrap();
        let len = entry.pitch_edit.len();
        let mut dyn_curve = vec![crate::renderer::common_params::DYN_FOLLOW_ORIG; len];
        for value in &mut dyn_curve[300..500] {
            *value = DRAWN;
        }
        entry.extra_curves.insert("dyn".to_string(), dyn_curve);
    }

    // 压缩一半：[1.0s, 3.0s) → [1.0s, 2.0s)。
    tl.stretch_linked_params_in_root_range(
        &root_track_id,
        &[StretchLinkedRangeSec {
            old_start_sec: 1.0,
            old_length_sec: 2.0,
            new_start_sec: 1.0,
            new_length_sec: 1.0,
        }],
    );

    let curve = tl
        .params_by_root_track
        .get(&root_track_id)
        .unwrap()
        .extra_curves
        .get("dyn")
        .expect("dyn curve must exist");
    for (idx, &value) in curve.iter().enumerate() {
        assert!(
            value == crate::renderer::common_params::DYN_FOLLOW_ORIG
                || (value - DRAWN).abs() < 1e-4,
            "frame {idx}: 拉伸把未画帧物化成了显式目标电平 {value} \
             （跨哨兵插值的中间值）—— 这正是「松手后响度崩溃」的根因"
        );
    }
    // 已画的段落仍应被搬到新范围里（修复不能变成"整条曲线不动"）。
    assert!(
        curve[..400].iter().any(|&v| (v - DRAWN).abs() < 1e-4),
        "已画段落必须仍然被重采样进新范围"
    );
}

/// 拉伸**已画满**的 `dyn` 曲线时，走的是常规线性插值（与其它 extra 曲线同口径）。
///
/// 与上一条互为回归守护：只做"不跨哨兵"而不做插值会让曲线变成阶梯。
#[test]
fn stretch_linked_params_interpolates_drawn_dyn_curve() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    tl.add_clip(
        Some(track_id.clone()),
        Some("DynRamp".into()),
        Some(1.0),
        Some(2.0),
        Some("C:/audio/a.wav".into()),
    );
    let root_track_id = tl.resolve_root_track_id(&track_id).unwrap();
    tl.ensure_params_for_root(&root_track_id);

    // 在 clip 范围 [200, 600) 上画一条 0.2 → 1.0 的斜坡，范围外平延。全部是显式值
    //（无哨兵），从而"两端都是显式 ⇒ 仍然线性插值"这一条能被真正检验。
    {
        let entry = tl.params_by_root_track.get_mut(&root_track_id).unwrap();
        let len = entry.pitch_edit.len();
        let mut dyn_curve = vec![0.2f32; len];
        for (i, value) in dyn_curve.iter_mut().enumerate() {
            let t = ((i as f32) - 200.0) / 400.0;
            *value = 0.2 + 0.8 * t.clamp(0.0, 1.0);
        }
        entry.extra_curves.insert("dyn".to_string(), dyn_curve);
    }

    tl.stretch_linked_params_in_root_range(
        &root_track_id,
        &[StretchLinkedRangeSec {
            old_start_sec: 1.0,
            old_length_sec: 2.0,
            new_start_sec: 1.0,
            new_length_sec: 1.0,
        }],
    );

    let curve = tl
        .params_by_root_track
        .get(&root_track_id)
        .unwrap()
        .extra_curves
        .get("dyn")
        .unwrap();
    // 单调不减（插值未制造折点），且首尾仍落在原斜坡上。
    for pair in curve[200..400].windows(2) {
        assert!(pair[1] + 1e-5 >= pair[0], "已画曲线必须保持单调");
    }
    assert!((curve[200] - 0.2).abs() < 0.02, "got {}", curve[200]);
    assert!((curve[399] - 1.0).abs() < 0.03, "got {}", curve[399]);
}

/// 跨根轨道移动：曲线必须从旧 root 搬到新 root（旧 root 恢复默认）。
#[test]
fn move_clips_linked_params_cross_root_track() {
    let mut tl = TimelineState::default();
    let track_a = tl.tracks[0].id.clone();
    let track_b = tl.add_track(Some("B".to_string()), None, None);
    let clip_id = tl.add_clip(
        Some(track_a.clone()),
        Some("CrossRoot".into()),
        Some(0.0),
        Some(2.0),
        Some("C:/audio/a.wav".into()),
    );

    let root_a = tl.resolve_root_track_id(&track_a).unwrap();
    let root_b = tl.resolve_root_track_id(&track_b).unwrap();
    tl.ensure_params_for_root(&root_a);
    {
        let entry = tl.params_by_root_track.get_mut(&root_a).unwrap();
        for i in 0..400usize {
            entry.tension_edit[i] = 10.0;
        }
        entry
            .extra_curves
            .insert("volume".to_string(), vec![0.8; 400]);
    }

    tl.move_clips(
        &[MoveClipPayload {
            clip_id: clip_id.clone(),
            start_sec: 0.0,
            track_id: Some(track_b.clone()),
            ..Default::default()
        }],
        true,
    );

    let entry_a = tl.params_by_root_track.get(&root_a).unwrap();
    let entry_b = tl.params_by_root_track.get(&root_b).unwrap();
    assert!(
        (entry_b.tension_edit[0] - 10.0).abs() < 1e-4,
        "tension must follow the clip to the new root track"
    );
    assert!(
        (entry_b
            .extra_curves
            .get("volume")
            .expect("volume must exist on new root")[0]
            - 0.8)
            .abs()
            < 1e-4,
        "volume must follow the clip to the new root track"
    );
    assert!(
        entry_a.tension_edit[0] == 0.0,
        "old root range must be cleared after cross-root move"
    );
}

/// 拖拽复制（copyLinkedParams）：副本必须携带全部曲线，且不影响源曲线。
#[test]
fn duplicate_clips_bulk_copies_all_linked_curves() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(
        Some(track_id.clone()),
        Some("DupLinked".into()),
        Some(0.0),
        Some(2.0),
        Some("C:/audio/a.wav".into()),
    );
    let root = tl.resolve_root_track_id(&track_id).unwrap();
    tl.ensure_params_for_root(&root);
    {
        let entry = tl.params_by_root_track.get_mut(&root).unwrap();
        for i in 0..400usize {
            entry.tension_edit[i] = 10.0;
        }
        entry
            .extra_curves
            .insert("volume".to_string(), vec![0.8; 400]);
    }

    let created = tl.duplicate_clips_bulk(&DuplicateClipsBulkPayload {
        source_clip_ids: vec![clip_id],
        delta_sec: 3.0,
        track_mode: DuplicateClipsTrackMode::SameTrack,
        copy_linked_params: true,
        select_created_clips: true,
        apply_auto_crossfade: false,
        place_on_selected_track: false,
        rename_copies: None,
    });
    assert_eq!(created.len(), 1);

    let entry = tl.params_by_root_track.get(&root).unwrap();
    // 源范围保持不变。
    assert!(
        (entry.tension_edit[0] - 10.0).abs() < 1e-4,
        "source tension intact"
    );
    // 新范围（3s → 帧 600）携带副本曲线。
    assert!(
        (entry.tension_edit[600] - 10.0).abs() < 1e-4,
        "duplicate must carry tension, got {}",
        entry.tension_edit[600]
    );
    assert!(
        (entry.extra_curves.get("volume").expect("volume must exist")[600] - 0.8).abs() < 1e-4,
        "duplicate must carry volume curve"
    );
}

/// ⭐ 核心回归（用户实测场景）：extra 曲线不是工程长度 ——
/// `set_param_frames` 只把它增长到最后一次写入的帧。当剪辑范围超出
/// 曲线数组末尾（剪辑包含该参数的最后一个有效点、其后全是默认值）时，
/// 旧实现的 `get(start..end)` 返回 None → 提取为空 → 移动时旧范围被
/// 清除而新范围什么都没写，曲线被整体销毁（表现为"被初始化"）。
#[test]
fn move_clips_survives_extra_curve_shorter_than_clip_range() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(
        Some(track_id.clone()),
        Some("ShortCurve".into()),
        Some(0.0),
        Some(2.0), // 剪辑 [0s, 2s) = 帧 0..400
        Some("C:/audio/a.wav".into()),
    );
    let root_track_id = tl.resolve_root_track_id(&track_id).unwrap();
    tl.ensure_params_for_root(&root_track_id);

    {
        let entry = tl.params_by_root_track.get_mut(&root_track_id).unwrap();
        // tension 是工程长度曲线：整个剪辑范围都有数据。
        for value in entry.tension_edit.iter_mut().take(400) {
            *value = 10.0;
        }
        // volume 模拟 set_param_frames 的增长语义：只写到 0..1s（帧 0..200），
        // 数组长度 = 200。剪辑后半段（200..400）超出数组 = 默认值 1.0，
        // 且 200 就是"最后一个有效参数点"之后的数组末尾。
        entry
            .extra_curves
            .insert("volume".to_string(), vec![0.5; 200]);
    }

    // 向右移动 1s：剪辑 [1s, 3s) = 帧 200..600。
    tl.move_clips(
        &[MoveClipPayload {
            clip_id: clip_id.clone(),
            start_sec: 1.0,
            track_id: None,
            ..Default::default()
        }],
        true,
    );

    let entry = tl.params_by_root_track.get(&root_track_id).unwrap();
    // 有效数据搬运到新范围前半段（帧 200..400）。
    let volume = entry
        .extra_curves
        .get("volume")
        .expect("volume curve must exist");
    assert!(
        (volume[200] - 0.5).abs() < 1e-4 && (volume[399] - 0.5).abs() < 1e-4,
        "drawn volume data must survive the move, got {}..{}",
        volume[200],
        volume[399]
    );
    // 剪辑内有效点之后的部分仍是默认值（帧 400..600）。
    assert!(
        (volume[500] - 1.0).abs() < 1e-4,
        "frames past the last valid point must stay default, got {}",
        volume[500]
    );
    // 旧范围恢复默认。
    assert!(
        (volume[0] - 1.0).abs() < 1e-4 && (volume[100] - 1.0).abs() < 1e-4,
        "vacated range must be restored to default"
    );
    // tension 照常搬运。
    assert!(
        (entry.tension_edit[200] - 10.0).abs() < 1e-4,
        "tension must follow the clip"
    );
}

// ─── 轨道顺序单一事实来源（normalize_track_vec 不变式） ───

fn track_ids_in_vec_order(timeline: &TimelineState) -> Vec<String> {
    timeline.tracks.iter().map(|t| t.id.clone()).collect()
}

#[test]
fn move_root_track_reorders_vec_and_sibling_ranks() {
    let mut tl = TimelineState::default(); // 预置 Main 根轨道
    let a = tl.tracks[0].id.clone();
    let b = tl.add_track(Some("B".into()), None, None);
    let c = tl.add_track(Some("C".into()), None, None);
    assert_eq!(
        track_ids_in_vec_order(&tl),
        vec![a.clone(), b.clone(), c.clone()]
    );

    // 把 C 拖到第一位（同级 index 0，不含自身计数）。
    tl.move_track(&c, 0, None);
    assert_eq!(
        track_ids_in_vec_order(&tl),
        vec![c.clone(), a.clone(), b.clone()],
        "Vec 顺序必须立即反映拖拽结果（REAPER 导出按 Vec 序）"
    );
    // 同级序号连续、与 Vec 顺序一致。
    let orders: Vec<i32> = tl.tracks.iter().map(|t| t.order).collect();
    assert_eq!(orders, vec![0, 1, 2]);
    assert_eq!(tl.next_track_order, 4);

    // 拖回中间位。
    tl.move_track(&c, 1, None);
    assert_eq!(track_ids_in_vec_order(&tl), vec![a, c, b]);
}

#[test]
fn move_child_between_parents_keeps_dfs_vec_invariant() {
    let mut tl = TimelineState::default();
    let a = tl.tracks[0].id.clone();
    let b = tl.add_track(Some("B".into()), None, None);
    let a1 = tl.add_track(Some("A1".into()), Some(a.clone()), None);
    // DFS：A, A1, B。
    assert_eq!(
        track_ids_in_vec_order(&tl),
        vec![a.clone(), a1.clone(), b.clone()]
    );

    // 把 A1 拖到 B 之下（B 的子级末尾）。
    tl.move_track(&a1, 0, Some(b.clone()));
    // DFS：A, B, A1 —— 子轨道物理紧跟其父轨道。
    assert_eq!(track_ids_in_vec_order(&tl), vec![a, b, a1.clone()]);
    // 同级序号按各自 parent 独立编号。
    assert_eq!(tl.tracks.iter().find(|t| t.id == a1).unwrap().order, 0);
}

#[test]
fn duplicate_child_track_places_clone_after_source_without_order_collision() {
    let mut tl = TimelineState::default();
    let root = tl.tracks[0].id.clone();
    let s1 = tl.add_track(Some("S1".into()), Some(root.clone()), None);
    let s2 = tl.add_track(Some("S2".into()), Some(root.clone()), None);
    assert_eq!(
        track_ids_in_vec_order(&tl),
        vec![root.clone(), s1.clone(), s2.clone()]
    );

    let clone = tl.duplicate_track(&s1);
    assert_eq!(clone.len(), 1);
    let clone_id = &clone[0];
    // 克隆紧贴源轨道之后，且同级序号互不冲突（旧实现"源后整体 +1"在
    // 拖拽重排后的稀疏 order 上会产生重复序号）。
    assert_eq!(
        track_ids_in_vec_order(&tl),
        vec![root.clone(), s1.clone(), clone_id.clone(), s2.clone()]
    );
    let ranks: Vec<i32> = tl
        .tracks
        .iter()
        .filter(|t| t.parent_id.as_deref() == Some(root.as_str()))
        .map(|t| t.order)
        .collect();
    assert_eq!(ranks, vec![0, 1, 2]);
}

#[test]
fn duplicate_root_subtree_places_clone_group_after_source() {
    let mut tl = TimelineState::default();
    let a = tl.tracks[0].id.clone();
    let a_child = tl.add_track(Some("A1".into()), Some(a.clone()), None);
    let b = tl.add_track(Some("B".into()), None, None);

    let clones = tl.duplicate_track(&a);
    let a_copy = clones[0].clone();
    let a1_copy = clones[1].clone();
    // DFS：A, A1, A(Copy), A1(Copy), B —— 克隆子树整块插在源根之后。
    assert_eq!(
        track_ids_in_vec_order(&tl),
        vec![a.clone(), a_child, a_copy, a1_copy, b]
    );
}

#[test]
fn remove_track_closes_sibling_ranks_and_keeps_vec_invariant() {
    let mut tl = TimelineState::default();
    let a = tl.tracks[0].id.clone();
    let b = tl.add_track(Some("B".into()), None, None);
    let c = tl.add_track(Some("C".into()), None, None);
    tl.move_track(&c, 0, None); // Vec: C, A, B

    tl.remove_track(&a);
    assert_eq!(track_ids_in_vec_order(&tl), vec![c.clone(), b.clone()]);
    let orders: Vec<i32> = tl.tracks.iter().map(|t| t.order).collect();
    assert_eq!(orders, vec![0, 1], "删除后同级序号必须闭合空洞");
}

#[test]
fn normalize_repairs_orphan_parent_as_root() {
    let mut tl = TimelineState::default();
    let a = tl.tracks[0].id.clone();
    // 直接构造孤儿数据（parent 指向不存在的轨道）。
    tl.tracks.push(crate::state::Track {
        id: "orphan_t".to_string(),
        name: "Orphan".to_string(),
        parent_id: Some("missing_parent".to_string()),
        order: 0,
        muted: false,
        solo: false,
        volume: 1.0,
        compose_enabled: false,
        pitch_analysis_algo: PitchAnalysisAlgo::default(),
        color: "#888888".to_string(),
    });
    tl.normalize_track_vec();
    assert_eq!(track_ids_in_vec_order(&tl), vec![a, "orphan_t".to_string()]);
    // 悬空 parent_id 修复为 None（真根）：visual_track_ids 与
    // build_track_payload 才能与 Vec 顺序一致地呈现该轨道。
    assert_eq!(tl.tracks[1].parent_id, None);
    // 修复为真根后与既有根同级连续编号（sibling_rank 按 None 键累计，
    // Main=0、孤儿=1）。
    assert_eq!(tl.tracks[1].order, 1, "孤儿作为真根同级连续编号");
    // 三处消费者的不变式：payload 顺序 == Vec 顺序。
    let payload_ids = build_track_payload(&tl.tracks)
        .iter()
        .map(|t| t.id.clone())
        .collect::<Vec<_>>();
    assert_eq!(payload_ids, track_ids_in_vec_order(&tl));
}

#[test]
fn add_track_with_index_inserts_at_display_position() {
    let mut tl = TimelineState::default();
    let a = tl.tracks[0].id.clone();
    let b = tl.add_track(Some("B".into()), None, None);
    let inserted = tl.add_track(Some("New".into()), None, Some(1));
    assert_eq!(
        track_ids_in_vec_order(&tl),
        vec![a, inserted, b],
        "指定插入位时新轨道落在该显示位"
    );
}

// ── 旧工程迁移：气声/张力曲线非默认 ⇒ 自动置位分离开关 ──────────────
//
// 背景：旧版张力是渲染后处理，**开关关闭时也生效**。改版后张力依赖分离，
// 若不迁移，这些工程会静默失去张力效果。详见
// `TimelineState::migrate_legacy_breath_separation`。

/// 张力曲线非默认 + 开关未开 ⇒ 迁移后开关被置位。
#[test]
fn migration_enables_switch_for_non_default_tension() {
    let mut tl = TimelineState::default();
    let root = tl.tracks[0].id.clone();
    {
        let entry = tl.params_by_root_track.entry(root.clone()).or_default();
        entry
            .extra_curves
            .insert("hifigan_tension".to_string(), vec![0.0, 80.0, 0.0]);
    }

    tl.migrate_legacy_breath_separation(5);

    let on = tl
        .params_by_root_track
        .get(&root)
        .map(|e| crate::pitch_editing::extra_param_enabled(&e.extra_params, "breath_enabled"))
        .unwrap_or(false);
    assert!(
        on,
        "a non-default tension curve must enable separation on migration"
    );
}

/// 气声曲线非默认 + 开关未开 ⇒ 同样置位。
#[test]
fn migration_enables_switch_for_non_default_breath_gain() {
    let mut tl = TimelineState::default();
    let root = tl.tracks[0].id.clone();
    {
        let entry = tl.params_by_root_track.entry(root.clone()).or_default();
        // breath_gain 默认 1.0，0.5 表示用户真的调过
        entry
            .extra_curves
            .insert("breath_gain".to_string(), vec![1.0, 0.5, 1.0]);
    }

    tl.migrate_legacy_breath_separation(5);

    let on = tl
        .params_by_root_track
        .get(&root)
        .map(|e| crate::pitch_editing::extra_param_enabled(&e.extra_params, "breath_enabled"))
        .unwrap_or(false);
    assert!(
        on,
        "a non-default breath gain curve must enable separation on migration"
    );
}

/// 曲线**存在但全为默认值** ⇒ **不得**置位。
///
/// 这是"无端触发一次 HNSEP 分离"的防线：空曲线与全默认曲线语义等价，
/// 按存在性判断会让仅被物化过的曲线也打开开关，用户会莫名经历一次慢渲染。
#[test]
fn migration_ignores_curves_that_are_all_default() {
    let mut tl = TimelineState::default();
    let root = tl.tracks[0].id.clone();
    {
        let entry = tl.params_by_root_track.entry(root.clone()).or_default();
        entry
            .extra_curves
            .insert("hifigan_tension".to_string(), vec![0.0, 0.0, 0.0]);
        entry
            .extra_curves
            .insert("breath_gain".to_string(), vec![1.0, 1.0, 1.0]);
    }

    tl.migrate_legacy_breath_separation(5);

    let on = tl
        .params_by_root_track
        .get(&root)
        .map(|e| crate::pitch_editing::extra_param_enabled(&e.extra_params, "breath_enabled"))
        .unwrap_or(false);
    assert!(
        !on,
        "curves that exist but hold only default values must not enable separation"
    );
}

/// 完全没有曲线 ⇒ 不置位（绝大多数工程的路径，须完全无感知）。
#[test]
fn migration_is_a_noop_without_curves() {
    let mut tl = TimelineState::default();
    let root = tl.tracks[0].id.clone();
    tl.migrate_legacy_breath_separation(5);
    let on = tl
        .params_by_root_track
        .get(&root)
        .map(|e| crate::pitch_editing::extra_param_enabled(&e.extra_params, "breath_enabled"))
        .unwrap_or(false);
    assert!(!on, "a project with no curves must be untouched");
}

/// 开关**已开启**时迁移不得改动它（尊重用户选择，且结果幂等）。
#[test]
fn migration_keeps_an_already_enabled_switch() {
    let mut tl = TimelineState::default();
    let root = tl.tracks[0].id.clone();
    {
        let entry = tl.params_by_root_track.entry(root.clone()).or_default();
        entry.extra_params.insert("breath_enabled".to_string(), 1.0);
    }

    tl.migrate_legacy_breath_separation(5);
    tl.migrate_legacy_breath_separation(5); // 幂等

    assert_eq!(
        tl.params_by_root_track
            .get(&root)
            .and_then(|e| e.extra_params.get("breath_enabled"))
            .copied(),
        Some(1.0)
    );
}

/// clip 级覆盖里有非默认张力曲线 ⇒ 其所属 root track 也要置位。
///
/// 覆盖必须被考虑到：clip 可自带曲线并绕过轨道级设置，
/// 只看轨道级会漏掉这类工程。
#[test]
fn migration_considers_clip_level_overrides() {
    let mut tl = TimelineState::default();
    let root = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(Some(root.clone()), None, None, None, None);
    {
        let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
        clip.extra_curves = Some(
            [("hifigan_tension".to_string(), vec![0.0, 60.0])]
                .into_iter()
                .collect(),
        );
    }

    tl.migrate_legacy_breath_separation(5);

    let on = tl
        .params_by_root_track
        .get(&root)
        .map(|e| crate::pitch_editing::extra_param_enabled(&e.extra_params, "breath_enabled"))
        .unwrap_or(false);
    assert!(
        on,
        "a clip-level non-default tension curve must enable separation"
    );
}

/// 非有限值（NaN/Inf）不算"非默认" —— 否则损坏的数据会无端打开开关。
#[test]
fn migration_ignores_non_finite_values() {
    let mut tl = TimelineState::default();
    let root = tl.tracks[0].id.clone();
    {
        let entry = tl.params_by_root_track.entry(root.clone()).or_default();
        entry.extra_curves.insert(
            "hifigan_tension".to_string(),
            vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        );
    }

    tl.migrate_legacy_breath_separation(5);

    let on = tl
        .params_by_root_track
        .get(&root)
        .map(|e| crate::pitch_editing::extra_param_enabled(&e.extra_params, "breath_enabled"))
        .unwrap_or(false);
    assert!(!on, "NaN/Inf must not count as a user edit");
}

/// v6 工程里用户手动**关掉**的开关，必须在再次打开工程时保持关闭。
///
/// 【为什么单独钉住】迁移的本意是"打开旧工程的开关"，一旦它变成
/// "保证开关是打开的"，用户关掉开关的选择就会在每次打开工程时被静默
/// 撤销：张力重新出现、音频变化、还要白跑一次 HNSEP。曾因缺少版本门控
/// 而真实存在此 bug。
#[test]
fn v6_project_keeps_user_disabled_separation_switch() {
    let mut tl = TimelineState::default();
    let track = tl.tracks[0].id.clone();
    // 非默认张力曲线（迁移的触发条件）
    tl.params_by_root_track
        .entry(track.clone())
        .or_default()
        .extra_curves
        .insert("hifigan_tension".to_string(), vec![0.0, 0.0, 0.6, 0.0]);
    // 用户显式关闭
    tl.params_by_root_track
        .get_mut(&track)
        .unwrap()
        .extra_params
        .insert("breath_enabled".to_string(), 0.0);

    // 以 v6 打开：不得改写
    tl.migrate_legacy_breath_separation(6);
    let v = tl
        .params_by_root_track
        .get(&track)
        .and_then(|e| e.extra_params.get("breath_enabled"))
        .copied();
    assert_eq!(
        v,
        Some(0.0),
        "v6 project must keep the user's explicit OFF choice"
    );

    // 反复打开也不得漂移
    tl.migrate_legacy_breath_separation(6);
    tl.migrate_legacy_breath_separation(6);
    let v2 = tl
        .params_by_root_track
        .get(&track)
        .and_then(|e| e.extra_params.get("breath_enabled"))
        .copied();
    assert_eq!(v2, Some(0.0), "reopening a v6 project must stay OFF");
}

/// 旧工程（< v6）仍要被迁移打开，且只在此后的版本里不再重复。
#[test]
fn legacy_project_is_migrated_once_then_respects_user() {
    let mut tl = TimelineState::default();
    let track = tl.tracks[0].id.clone();
    tl.params_by_root_track
        .entry(track.clone())
        .or_default()
        .extra_curves
        .insert("hifigan_tension".to_string(), vec![0.0, 0.5, 0.0]);

    // v5 打开 ⇒ 迁移置位
    tl.migrate_legacy_breath_separation(5);
    assert_eq!(
        tl.params_by_root_track
            .get(&track)
            .and_then(|e| e.extra_params.get("breath_enabled"))
            .copied(),
        Some(1.0),
        "legacy v5 project with edited tension must be migrated ON"
    );

    // 用户随后关掉并保存为 v6 ⇒ 再次打开不得改回
    tl.params_by_root_track
        .get_mut(&track)
        .unwrap()
        .extra_params
        .insert("breath_enabled".to_string(), 0.0);
    tl.migrate_legacy_breath_separation(6);
    assert_eq!(
        tl.params_by_root_track
            .get(&track)
            .and_then(|e| e.extra_params.get("breath_enabled"))
            .copied(),
        Some(0.0),
        "after the one-shot migration, the user's choice must stick"
    );
}

/// 阈值需与 `TENSION_ACTIVE_EPSILON`（1e-3）同源：肉眼不可见、按全 codebase
/// 口径都算"未编辑"的极小值**不得**触发迁移（否则白跑一次 HNSEP）。
#[test]
fn migration_ignores_sub_threshold_curve_noise() {
    let mut tl = TimelineState::default();
    let track = tl.tracks[0].id.clone();
    tl.params_by_root_track
        .entry(track.clone())
        .or_default()
        .extra_curves
        .insert("hifigan_tension".to_string(), vec![0.0, 1.0e-6, 0.0]);
    tl.migrate_legacy_breath_separation(5);
    assert!(
        tl.params_by_root_track
            .get(&track)
            .and_then(|e| e.extra_params.get("breath_enabled"))
            .is_none(),
        "a curve below TENSION_ACTIVE_EPSILON must not be treated as edited"
    );
}

// ─── 源窗口不变量（第二轮）───────────────────────────────────────────────────
//
// 崩溃现场唯一稳定复现的状态破坏是"Slip 一次就把 115 秒 MIDI Take 的窗口塌成
// 零宽"。零跨度是所有 Loop / 回绕 / 平铺数学的周期来源，归零之后代价放大
// 23 042 倍 —— 所以它必须在**两侧**都被拒绝，并且历史数据必须被修好。

/// 造一条可以自由改窗口的片段。
fn clip_with_window(length_sec: f64, rate: f32) -> Clip {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    let clip_id = tl
        .add_clip(
            Some(track_id),
            Some("W".into()),
            Some(0.0),
            Some(length_sec),
            None,
        )
        .clone();
    let mut clip = tl.clips.iter().find(|c| c.id == clip_id).cloned().unwrap();
    clip.playback_rate = rate;
    clip
}

#[test]
fn normalize_source_window_repairs_a_collapsed_forward_window() {
    let mut clip = clip_with_window(115.211, 1.0);
    clip.source_start_sec = 99.211;
    clip.source_end_sec = 99.211;
    assert!(
        clip.normalize_source_window(),
        "collapsed window must be repaired"
    );
    assert!((clip.source_start_sec - 99.211).abs() < 1e-9);
    // 正放：终点 = 起点 + 长度 × 速率。
    assert!((clip.source_end_sec - (99.211 + 115.211)).abs() < 1e-6);
}

#[test]
fn normalize_source_window_uses_one_cycle_for_a_collapsed_loop_window() {
    let mut clip = clip_with_window(115.211, 1.0);
    clip.loop_enabled = true;
    // 纯 MIDI 内容时长 = 4 s（Loop 的回绕周期）。
    clip.duration_sec = Some(4.0);
    clip.source_start_sec = 3.0;
    clip.source_end_sec = 3.0;
    assert!(clip.normalize_source_window());
    assert!((clip.source_end_sec - 7.0).abs() < 1e-9);
}

#[test]
fn normalize_source_window_leaves_a_healthy_anchor_alone() {
    /*
     * Loop / 倒放的 `source_end_sec` 是**独立锚点**：它与"起点 + 长度 × 速率"
     * 不相等是合法且必要的。无条件按派生公式重写会把锚点语义整条抹掉。
     */
    let mut clip = clip_with_window(4.0, 1.0);
    clip.loop_enabled = true;
    clip.duration_sec = Some(10.0);
    clip.source_start_sec = 2.0;
    clip.source_end_sec = 7.0; // 跨度 5，而长度 × 速率 = 4 —— 合法。
    assert!(
        !clip.normalize_source_window(),
        "a healthy window must not be touched"
    );
    assert!((clip.source_start_sec - 2.0).abs() < 1e-9);
    assert!((clip.source_end_sec - 7.0).abs() < 1e-9);
}

#[test]
fn normalize_source_window_repairs_a_non_finite_end() {
    let mut clip = clip_with_window(4.0, 2.0);
    clip.source_start_sec = -3.0;
    clip.source_end_sec = f64::NAN;
    assert!(clip.normalize_source_window());
    assert!((clip.source_start_sec + 3.0).abs() < 1e-9);
    // 跨度 = 长度 × 速率 = 8。
    assert!((clip.source_end_sec - 5.0).abs() < 1e-9);
}

#[test]
fn normalize_source_window_clears_a_degenerate_loop_period() {
    let mut clip = clip_with_window(4.0, 1.0);
    clip.loop_enabled = true;
    clip.source_start_sec = 0.0;
    clip.source_end_sec = 4.0;
    clip.loop_period_sec = Some(1e-7);
    assert!(
        clip.normalize_source_window(),
        "a sub-frame loop period must be cleared"
    );
    assert_eq!(
        clip.loop_period_sec, None,
        "the degenerate period must not survive"
    );
    // 窗口本身健康：不能被顺手改写（Loop 的终点是独立锚点）。
    assert!(clip.source_start_sec.abs() < 1e-9);
    assert!((clip.source_end_sec - 4.0).abs() < 1e-9);
}

#[test]
fn normalize_source_window_keeps_a_healthy_loop_period() {
    let mut clip = clip_with_window(4.0, 1.0);
    clip.loop_enabled = true;
    clip.source_start_sec = 0.0;
    clip.source_end_sec = 4.0;
    clip.loop_period_sec = Some(2.27);
    assert!(!clip.normalize_source_window());
    assert_eq!(clip.loop_period_sec, Some(2.27));
}

#[test]
fn normalize_source_window_repairs_an_inside_out_loop_window() {
    /*
     * 现场记录里的真实片段：`window=[-54.855,-170.066) span=-115.211 loop=true`。
     * 旧守卫只看 `|end − start|`，内翻的绝对值是正的，于是被当成健康放行 ——
     * 而回绕数学随后整体反向，前端按「每音符 ceil(跨度/周期) 块」展开时爆掉。
     */
    let mut clip = clip_with_window(257.711, 1.0);
    clip.loop_enabled = true;
    clip.duration_sec = Some(115.211);
    clip.source_start_sec = -54.855;
    clip.source_end_sec = -170.066;
    assert!(
        clip.normalize_source_window(),
        "an inside-out loop window must be repaired"
    );
    assert!((clip.source_start_sec + 54.855).abs() < 1e-9);
    // 用一个完整回绕周期把窗口翻回正向。
    assert!((clip.source_end_sec - (-54.855 + 115.211)).abs() < 1e-6);
}

#[test]
fn normalize_clip_source_windows_reports_how_many_it_fixed() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    for index in 0..3 {
        let clip_id = tl
            .add_clip(
                Some(track_id.clone()),
                Some(format!("C{index}")),
                Some(index as f64),
                Some(4.0),
                None,
            )
            .clone();
        if index < 2 {
            let clip = tl.clips.iter_mut().find(|c| c.id == clip_id).unwrap();
            clip.source_start_sec = 1.0;
            clip.source_end_sec = 1.0;
        }
    }
    assert_eq!(tl.normalize_clip_source_windows(), 2);
    for clip in &tl.clips {
        assert!((clip.source_end_sec - clip.source_start_sec).abs() > 1e-9);
    }
    // 幂等：再跑一次什么都不用修。
    assert_eq!(tl.normalize_clip_source_windows(), 0);
}

// ─── 退化周期（D-11 / E-2）───────────────────────────────────────────────────

/// 周期小到不足一帧时必须**拒绝平铺**，而不是 `max(1)` 兜底。
///
/// 【为什么这条比"能跑通"重要】`max(1)` 把一个非法状态变成了一个看起来完全
/// 合法的 1 帧周期，于是下游 `while cycle_offset < total_frames` 会转
/// `total_frames` 轮 —— 一条 115 秒片段（23 042 帧）乘以音符数就是天文数字，
/// 而日志里一个异常都没有。返回 None 让调用方走非循环路径。
#[test]
fn place_note_occurrence_refuses_a_cycle_shorter_than_one_frame() {
    // fp = 5 ms、rate = 1：1e-9 秒的周期换算成帧是 0。
    let placement = place_note_occurrence_frames(false, 1.0, 5.0, 0.0, 0.0, 2e-9, 0.0, 0.5);
    assert!(
        placement.is_none(),
        "a sub-frame cycle must not become a 1-frame cycle"
    );
}

#[test]
fn place_note_occurrence_still_tiles_a_representable_cycle() {
    // fp = 5 ms、rate = 1：50 ms 的周期 = 10 帧，可以平铺。
    let placement = place_note_occurrence_frames(false, 1.0, 5.0, 0.0, 0.0, 0.05, 0.0, 0.01)
        .expect("a representable cycle still tiles");
    assert_eq!(placement.cycle_frames, 10);
}

/// **读路径不得按值归一化**：VocalShifter 形状的导入（pitch_edit 是目标、
/// pitch_orig 初始为空）在第一次 ensure_params_for_root 之后目标必须原样保留。
#[test]
fn a_dense_pitch_target_survives_ensure_params_for_root() {
    let mut timeline = TimelineState::default();
    let target: Vec<f32> = (0..40).map(|i| 60.0 + (i % 5) as f32).collect();
    timeline.params_by_root_track.insert(
        "root".into(),
        TrackParamsState {
            frame_period_ms: 5.0,
            pitch_edit: target.clone(),
            pitch_edit_user_modified: true,
            ..Default::default()
        },
    );
    timeline.ensure_params_for_root("root");
    {
        let entry = &timeline.params_by_root_track["root"];
        assert_eq!(
            entry.pitch_edit[..40],
            target[..],
            "the first read must not zero an imported pitch target"
        );
        assert!(entry.pitch_edit_user_modified);
    }
    let first_edit = timeline.params_by_root_track["root"].pitch_edit.clone();
    let first_orig = timeline.params_by_root_track["root"].pitch_orig.clone();
    timeline.ensure_params_for_root("root");
    let entry = &timeline.params_by_root_track["root"];
    assert_eq!(
        entry.pitch_edit, first_edit,
        "a second read must change nothing"
    );
    assert_eq!(
        entry.pitch_orig, first_orig,
        "a second read must change nothing"
    );
}

/// **target == orig 是合法目标**：读路径不得把“和原线相等”当没编辑。
#[test]
fn ensure_params_for_root_never_normalises_a_target_equal_to_the_original() {
    let mut timeline = TimelineState::default();
    let curve: Vec<f32> = (0..40).map(|i| 60.0 + i as f32 * 0.01).collect();
    timeline.params_by_root_track.insert(
        "root".into(),
        TrackParamsState {
            frame_period_ms: 5.0,
            pitch_orig: curve.clone(),
            pitch_edit: curve.clone(),
            pitch_edit_user_modified: true,
            ..Default::default()
        },
    );
    timeline.ensure_params_for_root("root");
    timeline.ensure_params_for_root("root");
    let entry = &timeline.params_by_root_track["root"];
    assert_eq!(entry.pitch_edit[..40], curve[..]);
    assert!(
        entry.pitch_edit_user_modified,
        "an explicit target equal to the analysis baseline is still an edit"
    );
}

/// 加载迁移：旧 dense 副本整条清零；sparse 的目标（中间有 0 洞）即使个别帧等于
/// 原线也必须原样保留。
#[test]
fn legacy_dense_pitch_edit_normalises_only_the_whole_curve_copy_shape() {
    let mut timeline = TimelineState::default();
    let dense: Vec<f32> = (0..8).map(|i| 55.0 + i as f32).collect();
    timeline.params_by_root_track.insert(
        "dense".into(),
        TrackParamsState {
            frame_period_ms: 5.0,
            pitch_orig: dense.clone(),
            pitch_edit: dense.clone(),
            pitch_edit_user_modified: true,
            ..Default::default()
        },
    );
    let sparse_orig = vec![60.0f32; 8];
    let mut sparse_edit = sparse_orig.clone();
    sparse_edit[4] = 0.0;
    timeline.params_by_root_track.insert(
        "sparse".into(),
        TrackParamsState {
            frame_period_ms: 5.0,
            pitch_orig: sparse_orig.clone(),
            pitch_edit: sparse_edit.clone(),
            pitch_edit_user_modified: true,
            ..Default::default()
        },
    );
    let cleared = timeline.migrate_legacy_dense_pitch_edit();
    assert_eq!(cleared, 1);
    let dense_entry = &timeline.params_by_root_track["dense"];
    assert!(dense_entry.pitch_edit.iter().all(|value| *value == 0.0));
    assert!(!dense_entry.pitch_edit_user_modified);
    assert_eq!(
        timeline.params_by_root_track["sparse"].pitch_edit,
        sparse_edit
    );
    assert!(timeline.params_by_root_track["sparse"].pitch_edit_user_modified);
}

/// 拉伸后重算 user-modified 不能用 `|edit - orig|`：target 恰好等于原线时
/// 仍然是显式目标（旧实现会在此处把标记清成 false）。
#[test]
fn stretch_keeps_a_target_equal_to_the_original() {
    let mut tl = TimelineState::default();
    let track_id = tl.tracks[0].id.clone();
    tl.add_clip(
        Some(track_id.clone()),
        Some("StretchEqual".into()),
        Some(1.0),
        Some(2.0),
        Some("C:/audio/a.wav".into()),
    );
    let root_track_id = tl.resolve_root_track_id(&track_id).unwrap();
    tl.ensure_params_for_root(&root_track_id);
    {
        let entry = tl.params_by_root_track.get_mut(&root_track_id).unwrap();
        let len = entry.pitch_edit.len();
        entry.pitch_orig = vec![60.0f32; len];
        entry.pitch_edit = vec![60.0f32; len];
        entry.pitch_edit_user_modified = true;
    }
    tl.stretch_linked_params_in_root_range(
        &root_track_id,
        &[StretchLinkedRangeSec {
            old_start_sec: 1.0,
            old_length_sec: 2.0,
            new_start_sec: 0.0,
            new_length_sec: 1.0,
        }],
    );
    let entry = tl.params_by_root_track.get(&root_track_id).unwrap();
    assert!(
        entry.pitch_edit_user_modified,
        "target == orig must stay an explicit target after a stretch"
    );
    assert!((entry.pitch_edit[0] - 60.0).abs() < 1e-4);
}
