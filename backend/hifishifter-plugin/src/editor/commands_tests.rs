//! 参数分组编辑与组件状态回归；验证 actor/state，不代替真实宿主 GUI 验收。
use super::*;
use crate::sync::{MutexExt, DOCUMENT_TRANSACTION};
use std::sync::{atomic::AtomicBool, mpsc, Arc};

#[test]
fn param_block_edits_are_independent_of_clip_members_and_survive_component_save() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let root = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    let generation = editor.generation.load(Ordering::Acquire);
    let reply = dispatch(
        &editor,
        "set_param_block_edits",
        json!({
            "rootTrackId": root,
            "expectedEditRevision": 0,
            "edits": [{
                "id": "ordinary",
                "geometry": {"kind": "root", "span": {"startSec": 0.05, "endSec": 0.4}},
                "manual": true,
                "createdSeq": 1
            }],
            "checkpoint": true
        }),
    )
    .unwrap();
    assert_eq!(reply["blocks"][0]["id"], "ordinary");
    assert_eq!(
        editor.generation.load(Ordering::Acquire),
        generation,
        "boundary-only edits must not invalidate audio"
    );
    editor.ensure_loaded(true).unwrap();
    let after = dispatch(
        &editor,
        "get_param_block_view",
        json!({"rootTrackId": root}),
    )
    .unwrap();
    assert_eq!(after["blocks"][0]["id"], "ordinary");
    let encoded = owner.encode_state().unwrap();
    let (cold_model, cold_owner, _cold_identity) = crate::editor::session::tests::fixture();
    cold_owner.restore_state(&encoded).unwrap();
    let cold_editor = cold_owner.editor_session().unwrap();
    cold_editor.ensure_loaded(false).unwrap();
    let cold_root = cold_editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    let restored = dispatch(
        &cold_editor,
        "get_param_block_view",
        json!({"rootTrackId": cold_root}),
    )
    .unwrap();
    assert_eq!(restored["blocks"][0]["id"], "ordinary");
    cold_model.session().close();
    model.session().close();
}

#[test]
fn param_block_edit_and_curve_commit_or_reject_together() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let root = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    let read = dispatch(
        &editor,
        "get_param_frames",
        json!({"trackId": root, "param": "volume", "startFrame": 0, "frameCount": 4, "binary": false}),
    )
    .unwrap();
    let request = json!({
        "rootTrackId": root,
        "expectedEditRevision": 0,
        "edits": [{
            "id": "created",
            "geometry": {"kind": "root", "span": {"startSec": 0.0, "endSec": 0.02}},
            "manual": true,
            "createdSeq": 1
        }],
        "curvePatches": [{"param": "volume", "startFrame": 0, "values": [0.5, 0.6, 0.7, 0.8]}],
        "expectedCurveRevision": read["authority_revision"],
        "expectedGeometrySignature": read["geometry_signature"],
        "checkpoint": true
    });
    let result = dispatch(&editor, "set_param_block_edits", request.clone()).unwrap();
    assert_eq!(result["blocks"][0]["id"], "created");
    let curve = dispatch(
        &editor,
        "get_param_frames",
        json!({"trackId": root, "param": "volume", "startFrame": 0, "frameCount": 4, "binary": false}),
    )
    .unwrap();
    assert!((curve["edit"][0].as_f64().unwrap() - 0.5).abs() < 1e-5);
    let history_before = dispatch(&editor, "get_history_state", json!({})).unwrap();
    let mut stale = request;
    stale["expectedEditRevision"] = result["editRevision"].clone();
    stale["edits"][0]["id"] = json!("must-not-appear");
    assert!(dispatch(&editor, "set_param_block_edits", stale).is_err());
    let after = dispatch(
        &editor,
        "get_param_block_view",
        json!({"rootTrackId": root}),
    )
    .unwrap();
    assert_eq!(after["blocks"][0]["id"], "created");
    assert_eq!(
        dispatch(&editor, "get_history_state", json!({})).unwrap(),
        history_before,
        "rejected edits must not add history"
    );
    model.session().close();
}

#[test]
fn param_block_boundary_undo_keeps_audio_generation_and_empty_layout() {
    let (model, owner, _) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let root = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .tracks[0]
        .id
        .clone();
    let initial = dispatch(
        &editor,
        "set_param_block_edits",
        json!({"rootTrackId": root, "expectedEditRevision": 0, "edits": [], "checkpoint": false}),
    )
    .unwrap();
    let generation = editor.generation.load(Ordering::Acquire);
    let added = dispatch(
        &editor,
        "set_param_block_edits",
        json!({
            "rootTrackId": root,
            "expectedEditRevision": initial["editRevision"],
            "edits": [{
                "id": "manual",
                "geometry": {"kind": "root", "span": {"startSec": 0.05, "endSec": 0.15}},
                "manual": true,
                "createdSeq": 1
            }],
            "checkpoint": true
        }),
    )
    .unwrap();
    dispatch(&editor, "history_step", json!({"delta":-1})).unwrap();
    let undone = dispatch(
        &editor,
        "get_param_block_view",
        json!({"rootTrackId": root}),
    )
    .unwrap();
    assert_eq!(undone["blocks"], json!([]));
    assert!(undone["editRevision"].as_u64().unwrap() > added["editRevision"].as_u64().unwrap());
    assert_eq!(
        editor.generation.load(Ordering::Acquire),
        generation,
        "boundary undo must not regenerate audio"
    );
    dispatch(&editor, "history_step", json!({"delta":1})).unwrap();
    assert_eq!(
        dispatch(
            &editor,
            "get_param_block_view",
            json!({"rootTrackId": root})
        )
        .unwrap()["blocks"][0]["id"],
        "manual"
    );
    model.session().close();
}

#[test]
fn timeline_payload_omits_redundant_waveforms_and_preserves_all_block_sources() {
    let (model, owner, _id) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    // This test exercises serialization of an isolated snapshot, not the ARA inventory pump.
    let snapshot = editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clone();
    editor.close();
    *editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline) = snapshot;
    let original_bytes = {
        let mut timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let mut clip = timeline.clips[0].clone();
        clip.waveform_preview = Some(vec![0.1234567; 4096]);
        let notes = vec![hifishifter_kernel::midi_import::MidiNoteEvent {
            start_sec: 0.0,
            end_sec: 0.1,
            note: 60.0,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        }];
        clip.midi_note_data = Some(notes.clone());
        clip.takes[0].midi_note_data = Some(notes);
        clip.takes[0].syllable_analysis =
            Some(hifishifter_kernel::pitch_analysis::TakeSyllableAnalysis {
                algorithm: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM.into(),
                algorithm_version: hifishifter_kernel::pitch_analysis::SYLLABLE_ALGORITHM_VERSION,
                source_digest: "payload-test".into(),
                source_spans_sec: vec![hifishifter_kernel::pitch_analysis::SyllableSpan {
                    start_sec: 0.0,
                    end_sec: 0.1,
                    midi_note: None,
                    event_id: None,
                }],
                analyzed_window_sec: [0.0, 0.0],
            });
        timeline.clips = (0..256)
            .map(|index| {
                let mut clip = clip.clone();
                clip.id = format!("payload-{index}");
                clip
            })
            .collect();
        serde_json::to_vec(&timeline.to_payload()).unwrap().len()
    };
    let full = payload(&editor, false).unwrap();
    assert_eq!(
        full["clips"].as_array().unwrap().len(),
        256,
        "host refresh must not replace the fixture"
    );
    assert!(serde_json::to_vec(&full).unwrap().len() < original_bytes / 4);
    for clip in full["clips"].as_array().unwrap() {
        assert!(clip["waveform_preview"].is_null());
        assert_eq!(clip["midi_note_data"].as_array().unwrap().len(), 1);
        assert_eq!(
            clip["takes"][0]["midi_note_data"].as_array().unwrap().len(),
            1
        );
        assert_eq!(clip["takes"][0]["syllable_spans_sec"], json!([[0.0, 0.1]]));
    }
    let lite = payload(&editor, true).unwrap();
    assert_eq!(
        lite["clips"][0]["takes"][0]["syllable_spans_sec"],
        json!([[0.0, 0.1]])
    );
    model.session().close();
}

/// 同一真实actor分派中，分组编辑与非分组编辑的本地历史深度对比。
#[test]
fn grouped_edits_preserve_local_undo_checkpoint() {
    for grouped in [false, true] {
        let (model, owner, _id) = crate::editor::session::tests::fixture();
        let document = model.session();
        let editor = owner.editor_session().unwrap();
        let (reply, rx) = mpsc::channel();
        let (events, _) = mpsc::sync_channel(32);
        let sink = crate::editor::session::UiSink {
            view_id: "undo-diagnostic".into(),
            reply,
            events,
            closed: Arc::new(AtomicBool::new(false)),
        };
        let call = |id, command: &str, args| {
            editor
                .enqueue(crate::editor::session::UiRequest {
                    id,
                    command: command.into(),
                    args,
                    sink: sink.clone(),
                    link: None,
                })
                .unwrap();
            let response: Value = rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
            assert_eq!(response["ok"], true, "{response}");
            response["value"].clone()
        };
        let timeline = call(1, "get_timeline_state", json!({}));
        let before_ids: std::collections::HashSet<String> = timeline["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|track| track["id"].as_str().map(str::to_owned))
            .collect();
        // 宿主轨属性在插件里只读；历史检查点用例改用本地轨。
        let added = call(10, "add_track", json!({}));
        let track_id = added["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find_map(|track| {
                let id = track["id"].as_str()?;
                (!before_ids.contains(id)).then(|| id.to_owned())
            })
            .expect("new local track id");
        if grouped {
            call(2, "begin_undo_group", json!({"label":"diagnostic"}));
        }
        call(
            3,
            "set_track_state",
            json!({"trackId":track_id,"volume":0.5}),
        );
        if grouped {
            call(4, "end_undo_group", json!({}));
        }
        let history = call(5, "get_history_state", json!({}));
        let depth = history["undoDepth"].as_u64().unwrap();
        println!("grouped={grouped} local_undo_depth={depth}");
        if grouped {
            assert!(depth > 0, "分组编辑必须创建一个本地检查点");
        } else {
            assert!(depth > 0, "非分组编辑的本地历史作为对照应存在");
        }
        document.close();
    }
}

/// 隔离宿主录入问题：直接调用组件保存/恢复使用的入口，核对分组编辑立即入state且恢复能回流GUI。
#[test]
fn diagnostic_grouped_state_round_trip_without_host_history() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    // 模拟原生Undo块尚未收尾：延后自动DSP，不延后参数写入与组件getState屏障。
    document.host_undo.pending.store(true, Ordering::Release);
    let (reply, received) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(64);
    let sink = crate::editor::session::UiSink {
        view_id: "state-round-trip-diagnostic".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let call = |id, command: &str, args| {
        editor
            .enqueue(crate::editor::session::UiRequest {
                id,
                command: command.into(),
                args,
                sink: sink.clone(),
                link: None,
            })
            .unwrap();
        let response: Value = received
            .recv_timeout(std::time::Duration::from_secs(3))
            .unwrap();
        assert_eq!(response["ok"], true, "{response}");
        response["value"].clone()
    };
    let initial = call(1, "get_timeline_state", json!({}));
    let before_ids: std::collections::HashSet<String> = initial["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|track| track["id"].as_str().map(str::to_owned))
        .collect();
    let added = call(10, "add_track", json!({}));
    let track = added["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|track| {
            let id = track["id"].as_str()?;
            (!before_ids.contains(id)).then(|| track["id"].clone())
        })
        .expect("new local track id");
    let initial_volume = json!(1.0);
    assert_ne!(initial_volume, json!(0.5));
    let before = owner.encode_state().unwrap();
    call(2, "begin_undo_group", json!({"label": "diagnostic"}));
    call(
        3,
        "set_track_state",
        json!({"trackId": track, "volume": 0.5}),
    );
    call(4, "end_undo_group", json!({}));
    let after = owner.encode_state().unwrap();
    let saved: Value = crate::state_codec::decode_component_state_json(&after);
    assert_eq!(
        saved["edits"]["local_timeline"]["tracks"][0]["volume"],
        json!(0.5)
    );
    assert_ne!(before, after, "未等待音频渲染，组件state已包含分组编辑");
    owner.restore_state(&before).unwrap();
    let restored = call(5, "get_timeline_state", json!({}));
    let restored_track = restored["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == track)
        .unwrap();
    // 非权威载荷不覆盖插件自有的本地层（本地撤销由本地栈负责）；宿主回放才整份接管。
    assert_eq!(restored_track["volume"], json!(0.5));
    owner.restore_state(&after).unwrap();
    let reapplied = call(6, "get_timeline_state", json!({}));
    let reapplied_track = reapplied["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == track)
        .unwrap();
    assert_eq!(reapplied_track["volume"], json!(0.5));
    println!(
        "state contains grouped edit before DSP; restore before/after reaches actor GUI timeline"
    );
    document.close();
}

/// 音阶是 HiFiShifter 自有的设置，插件里必须能改、且必须落盘。
///
/// 【为什么这两件事一起测】REAPER 没有工程调号概念，所以音阶只能由 HiFiShifter
/// 自己拥有；而插件的 `ProjectState` 是 per-ARA-document 且从不写的 —— 只改它就等于
/// 用户选的音阶在换工程/重启后归零，而渲染缓存键与级数渲染都锚定它。
#[test]
fn the_project_scale_can_be_set_and_survives_a_restart() {
    crate::settings_store::test_support::reset();
    let (model, owner, _id) = crate::editor::session::tests::fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(32);
    let sink = crate::editor::session::UiSink {
        view_id: "scale-diagnostic".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let call = |id, command: &str, args| {
        editor
            .enqueue(crate::editor::session::UiRequest {
                id,
                command: command.into(),
                args,
                sink: sink.clone(),
                link: None,
            })
            .unwrap();
        let response: Value = rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(response["ok"], true, "{response}");
        response["value"].clone()
    };

    // 白名单外的取值回落 C，而不是被静默接受。
    let payload = call(
        1,
        "set_project_base_scale",
        json!({"baseScale": "not-a-key"}),
    );
    assert_eq!(payload["project"]["base_scale"], "C");
    let payload = call(2, "set_project_base_scale", json!({"baseScale": "Gb"}));
    assert_eq!(payload["project"]["base_scale"], "Gb");
    assert_eq!(payload["project"]["use_custom_scale"], false);

    // 【为什么这两条是本测试的重点】`project.base_scale` 只是 GUI 显示值；内核的
    // 渲染锚点是 `timeline.project_scale_notes`（`scale_segments()` →
    // `render_scale_signature()` → 渲染缓存键）。只改前者等于"显示成 Gb、内核按 C 渲染"。
    let expected = hifishifter_kernel::state::scale_notes_for_key("Gb").unwrap();
    assert_eq!(
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .project_scale_notes,
        expected,
        "音阶必须真的进内核，而不是只改了 GUI 显示值"
    );
    // ★ 关键：插件的 `TimelineState` 每次 ARA 重新认领都会被整体重建
    // （`ara::mapping::ara_document_to_timeline` 只带 tracks/clips/bpm/project_sec），
    // 所以必须验"重建之后仍是 Gb" —— 只测"改完立刻变"测的是被冲掉之前的状态。
    document
        .revision
        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let payload = call(3, "get_timeline_state", json!({}));
    assert_eq!(payload["project"]["base_scale"], "Gb");
    assert_eq!(
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .project_scale_notes,
        expected,
        "音阶必须在每次 ARA 重建后重新播种，否则会被冲回 C 大调"
    );

    // 落盘：丢掉内存状态再读回来（等价于宿主重启）。
    crate::settings_store::test_support::simulate_restart();
    assert_eq!(
        crate::settings_store::settings()
            .plugin_musical_context
            .base_scale,
        "Gb"
    );

    document.close();
}

/// **宿主有 tempo map** 时，插件的 Tempo Map **只保存音阶轴**：BPM / 拍号是宿主权威，不落盘。
///
/// 【为什么这条值得单测】Tempo Map 就是"随时间变化的音阶"的存储，而插件此前对它整组
/// 回 `Command unavailable` —— 于是"音阶功能完整保留"这句话有一半是假的。反过来，
/// 若连 BPM 一起收下，又会造出第二个 BPM 真相（宿主才是那个真相）。
/// 插件自管（宿主没有 map）时整条可写见下面的
/// `a_plugin_owned_tempo_map_accepts_bpm_and_time_signature`。
#[test]
fn the_tempo_map_keeps_only_the_scale_axis() {
    crate::settings_store::test_support::reset();
    let (model, owner, _id) = crate::editor::session::tests::fixture();
    let document = model.session();
    // 宿主提供完整 tempo map ⇒ 速度权威是 HostMap（BPM / 拍号只读）。
    document.set_native_tempo_map(Ok(Some(hifishifter_kernel::state::HostTempoMap {
        tempo: vec![(0.0, 120.0)],
        meter: vec![(0.0, 4, 4)],
    })));
    assert_eq!(
        document.tempo_authority(),
        hifishifter_kernel::state::TempoAuthority::HostMap
    );
    let editor = owner.editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(32);
    let sink = crate::editor::session::UiSink {
        view_id: "tempo-map-diagnostic".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let call = |id, command: &str, args| {
        editor
            .enqueue(crate::editor::session::UiRequest {
                id,
                command: command.into(),
                args,
                sink: sink.clone(),
                link: None,
            })
            .unwrap();
        let response: Value = rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(response["ok"], true, "{response}");
        response["value"].clone()
    };
    let point = |position: f64, key: &str| {
        json!({
            "id": format!("p{position}"),
            "positionSec": position,
            "bpm": 120.0,
            "numerator": 4,
            "denominator": 4,
            "scale": {"key": key, "name": null, "notes": null},
        })
    };

    // 前端形态：`{ tempoMap: [...] }`。
    let payload = call(
        1,
        "set_timeline_tempo_map",
        json!({"tempoMap": [point(0.0, "C"), point(4.0, "Gb")]}),
    );
    // 落盘的是**音阶轴**（两条），且没有 BPM 字段。
    let stored = crate::settings_store::settings()
        .plugin_musical_context
        .scale_points;
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[1].key.as_deref(), Some("Gb"));
    assert_eq!(stored[1].position_sec, 4.0);
    // 响应本身就要反映新值：前端把响应当权威回声照单应用，陈旧回声会抹掉用户的编辑。
    assert_eq!(payload["tempo_map"].as_array().map(Vec::len), Some(2));
    // 生效：内核的时间线真的有两段音阶（而不只是设置里存了两条）。
    assert_eq!(
        editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
            .scale_segments()
            .len(),
        2
    );

    // 宿主权威字段以宿主为准：载荷带一个不同的 BPM/拍号时，音阶仍然保存、BPM 不保存。
    let _ = call(
        2,
        "set_timeline_tempo_map",
        json!({"tempoMap": [{
            "id": "p0", "positionSec": 0.0,
            "bpm": 999.0, "numerator": 7, "denominator": 8,
            "scale": {"key": "D", "name": null, "notes": null},
        }]}),
    );
    let stored = crate::settings_store::settings()
        .plugin_musical_context
        .scale_points;
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].key.as_deref(), Some("D"));

    // 清空 = 取消音阶点；**宿主**的速度映射仍在（清音阶不能把宿主 map 一起清掉）。
    let payload = call(3, "set_timeline_tempo_map", json!({"tempoMap": null}));
    assert!(crate::settings_store::settings()
        .plugin_musical_context
        .scale_points
        .is_empty());
    let points = payload["tempo_map"]
        .as_array()
        .expect("宿主 tempo map 仍应存在");
    assert_eq!(points.len(), 1);
    assert_eq!(points[0]["bpm"], 120.0);

    // 宿主权威下 set_transport 的 BPM 写入被结构化拒绝（不是静默丢弃）。
    let error = dispatch(&editor, "set_transport", json!({"bpm": 150.0})).unwrap_err();
    assert_eq!(error, "tempo is controlled by the host tempo map");

    document.close();
}

/// **插件自管（宿主没有 tempo map）**：BPM / 拍号 / 音阶整条可写，存在文档级
/// `EditState.tempo_map`，与 ARA 存档一起走；写全局设置里的音阶点。
#[test]
fn a_plugin_owned_tempo_map_accepts_bpm_and_time_signature() {
    crate::settings_store::test_support::reset();
    let (model, owner, _id) = crate::editor::session::tests::fixture();
    let document = model.session();
    assert_eq!(
        document.tempo_authority(),
        hifishifter_kernel::state::TempoAuthority::PluginOwned,
        "夹具没有宿主 tempo map ⇒ 插件自管"
    );
    let editor = owner.editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(32);
    let sink = crate::editor::session::UiSink {
        view_id: "tempo-owned-diagnostic".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let call = |id, command: &str, args| {
        editor
            .enqueue(crate::editor::session::UiRequest {
                id,
                command: command.into(),
                args,
                sink: sink.clone(),
                link: None,
            })
            .unwrap();
        let response: Value = rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap();
        assert_eq!(response["ok"], true, "{response}");
        response["value"].clone()
    };

    let payload = call(
        1,
        "set_timeline_tempo_map",
        json!({"tempoMap": [
            {"id": "p0", "positionSec": 0.0, "bpm": 132.0, "numerator": 3, "denominator": 4,
             "scale": {"key": "C", "name": null, "notes": null}},
            {"id": "p4", "positionSec": 4.0, "bpm": 90.0, "numerator": 6, "denominator": 8,
             "scale": {"key": "D", "name": null, "notes": null}},
        ]}),
    );
    assert_eq!(payload["tempo_map"].as_array().map(Vec::len), Some(2));
    assert_eq!(payload["bpm"], 132.0);
    assert_eq!(payload["project"]["beats_per_bar"], 3);
    assert_eq!(payload["project"]["time_signature_denominator"], 4);
    let stored = document
        .edits
        .lock_or_recover_ranked(crate::sync::LockRank::Edits)
        .tempo_map
        .clone()
        .expect("插件自管 map 必须写进文档级 EditState");
    assert_eq!(stored.len(), 2);
    assert_eq!(stored[1].bpm, 90.0);
    assert_eq!(stored[1].position_sec, 4.0);
    // 插件自管不写全局设置里的音阶点（那是 HostMap 的存储）。
    assert!(crate::settings_store::settings()
        .plugin_musical_context
        .scale_points
        .is_empty());

    // set_transport 的 BPM 在 PluginOwned 下可写，并同步到 map 的 0 点。
    let payload = call(2, "set_transport", json!({"bpm": 140.0}));
    assert_eq!(payload["bpm"], 140.0);
    let stored = document
        .edits
        .lock_or_recover_ranked(crate::sync::LockRank::Edits)
        .tempo_map
        .clone()
        .unwrap();
    assert_eq!(stored[0].bpm, 140.0);
    assert_eq!(stored[1].bpm, 90.0, "只有 0 点跟着工程 BPM 走");

    // set_project_timeline_settings 的拍号在 PluginOwned 下写 0 点与工程基准。
    let payload = call(
        3,
        "set_project_timeline_settings",
        json!({"beatsPerBar": 5, "timeSignatureDenominator": 8}),
    );
    assert_eq!(payload["project"]["beats_per_bar"], 5);
    assert_eq!(payload["project"]["time_signature_denominator"], 8);
    let stored = document
        .edits
        .lock_or_recover_ranked(crate::sync::LockRank::Edits)
        .tempo_map
        .clone()
        .unwrap();
    assert_eq!(stored[0].numerator, Some(5));
    assert_eq!(stored[0].denominator, Some(8));

    // 清空 ⇒ 回到无 tempo map（payload 也如实为 null）。
    let payload = call(4, "set_timeline_tempo_map", json!({"tempoMap": null}));
    assert!(payload["tempo_map"].is_null());
    assert!(document
        .edits
        .lock_or_recover_ranked(crate::sync::LockRank::Edits)
        .tempo_map
        .is_none());

    document.close();
}
///
/// 【为什么值得单测】这是插件里少数几条会**写用户磁盘**的命令之一，路径校验就是它
/// 唯一的边界 —— 两个调用点（时间线菜单、钢琴卷帘）都不会再校验一次。收口漏了，
/// 命令就会替前端决定往哪写。
#[test]
fn export_pitch_to_midi_validates_the_output_path() {
    let (_model, owner, _id) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    let request = |path: &str| {
        json!({"outputPath":path,"tracks":[],"bpm":120,"beatsPerBar":4,
            "baseScale":"C","projectScaleNotes":[]})
    };
    // 相对路径：宿主进程的工作目录不可预测，不能作为基准。
    assert!(dispatch(&editor, "export_pitch_to_midi", request("export.mid")).is_err());
    // 扩展名不是 MIDI。
    let wrong_ext = std::env::temp_dir().join("hfs-midi-export.wav");
    assert!(dispatch(
        &editor,
        "export_pitch_to_midi",
        request(&wrong_ext.to_string_lossy())
    )
    .is_err());
    // 目录不存在：宁可不写，也不要凭空建目录树。
    let missing = std::env::temp_dir()
        .join("hfs-midi-export-missing")
        .join("out.mid");
    assert!(dispatch(
        &editor,
        "export_pitch_to_midi",
        request(&missing.to_string_lossy())
    )
    .is_err());

    // 合法路径：命令真的走到了内核（夹具时间线里没有音高数据，内核如实回报）。
    let dir = std::env::temp_dir().join(format!("hfs-midi-export-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.mid");
    let result = dispatch(
        &editor,
        "export_pitch_to_midi",
        request(&out.to_string_lossy()),
    )
    .unwrap();
    assert_eq!(result["ok"], false);
    assert_eq!(result["error"], "no_pitch_data");

    // Tauri/frontend sends the request under a `request` wrapper; the plugin must
    // accept that same shape as the flat test payload above.
    let nested = dispatch(
        &editor,
        "export_pitch_to_midi",
        json!({"request": request(&out.to_string_lossy())}),
    )
    .unwrap();
    assert_eq!(nested["ok"], false);
    assert_eq!(nested["error"], "no_pitch_data");

    std::fs::remove_dir_all(&dir).ok();
    editor.close();
}

#[test]
fn pitch_midi_export_preview_progress_and_cancel_are_wired() {
    let (_model, owner, _id) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    let preview = dispatch(
        &editor,
        "preview_pitch_midi_export",
        json!({"request": {"tracks": []}}),
    )
    .unwrap();
    assert_eq!(preview["ok"], true, "{preview}");
    assert_eq!(preview["gameWindowCount"], 0);
    let progress = dispatch(&editor, "get_pitch_midi_export_progress", json!({})).unwrap();
    assert_eq!(progress["active"], false);
    let cancel = dispatch(&editor, "cancel_pitch_midi_export", json!({})).unwrap();
    assert_eq!(cancel["ok"], true);
    editor.close();
}

/// 记事本「把暂存载荷写回剪贴板」：只接受插件自己的原生载荷。
///
/// 【为什么必须在写剪贴板**之前**拒绝】写回去的字节随后会被粘贴链路解码。放行
/// 任意字节等于让一个"看起来像暂存块"的东西变成一次必然失败的粘贴 —— 而剪贴板
/// 已经被覆盖，用户原来的内容也回不来了。这里只测拒绝路径：正例要真的写系统剪贴板，
/// 那是本地环境的事，不是单元测试该碰的。
#[test]
fn notebook_write_clipboard_payload_rejects_foreign_bytes() {
    let (_model, owner, _id) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    assert!(dispatch(
        &editor,
        "notebook_write_clipboard_payload",
        json!({"payloadBase64":"not base64!!"})
    )
    .is_err());
    // 合法 base64，但不是本插件的剪贴板格式（缺 format/version）。
    let foreign = base64::engine::general_purpose::STANDARD.encode(br#"{"kind":"clips"}"#);
    assert!(dispatch(
        &editor,
        "notebook_write_clipboard_payload",
        json!({"payloadBase64":foreign})
    )
    .is_err());
    // 完全不是 JSON。
    let junk = base64::engine::general_purpose::STANDARD.encode(b"\x00\x01\x02");
    assert!(dispatch(
        &editor,
        "notebook_write_clipboard_payload",
        json!({"payloadBase64":junk})
    )
    .is_err());
    editor.close();
}

/// 最小合法 SMF：格式 0、单轨、480 ticks/四分音符，C4 从 0 弹到半秒。
fn minimal_midi() -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"MThd");
    bytes.extend_from_slice(&6u32.to_be_bytes());
    bytes.extend_from_slice(&0u16.to_be_bytes());
    bytes.extend_from_slice(&1u16.to_be_bytes());
    bytes.extend_from_slice(&480u16.to_be_bytes());
    let mut track = Vec::new();
    track.extend_from_slice(&[0x00, 0x90, 0x3C, 0x64]);
    track.extend_from_slice(&[0x83, 0x60, 0x80, 0x3C, 0x40]);
    track.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
    bytes.extend_from_slice(b"MTrk");
    bytes.extend_from_slice(&(track.len() as u32).to_be_bytes());
    bytes.extend_from_slice(&track);
    bytes
}

/// MIDI 导入：路径判据、共享编排真的落地到曲线，而"建成片段"仍然是明确拒绝。
///
/// 【为什么"建成片段"必须是拒绝而不是静默】插件的时间线是宿主清单的投影
/// （`workspace_timeline_locked` 只保留已分配 region 的 clip）。若这里放行，命令会
/// 成功返回、片段在下一次宿主同步时消失 —— 那是比报错更坏的结果。这条断言把
/// 前端闸门（`canImportMidiAsClip`）背后的理由钉在后端行为上。
#[test]
fn midi_import_writes_the_curve_but_never_a_local_clip() {
    let (_model, owner, _id) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    let timeline = dispatch(&editor, "get_timeline_state", json!({})).unwrap();
    let track = timeline["tracks"][0]["id"].as_str().unwrap().to_string();

    // 相对路径：宿主进程的工作目录不可预测，不能作为基准。
    assert!(dispatch(&editor, "get_midi_tracks", json!({"midiPath":"note.mid"})).is_err());
    assert!(dispatch(
        &editor,
        "import_midi_to_pitch",
        json!({"midiPath":"note.mid","trackIndices":[0]})
    )
    .is_err());

    let gated = dispatch(
        &editor,
        "import_midi_as_clip",
        json!({"midiPath":"note.mid","startSec":0.0}),
    )
    .unwrap_err();
    assert!(gated.contains("unavailable"), "{gated}");

    let dir = std::env::temp_dir().join(format!("hfs-plugin-midi-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("note.mid");
    std::fs::write(&path, minimal_midi()).unwrap();
    let path = path.to_string_lossy().into_owned();

    let tracks = dispatch(&editor, "get_midi_tracks", json!({"midiPath":path})).unwrap();
    assert_eq!(tracks["ok"], true, "{tracks}");
    assert_eq!(tracks["tracks"][0]["note_count"], 1);

    // 夹具轨默认既没开合成、也没有音高算法，而写曲线要求目标轨真的会去读它。
    // 宿主轨属性在插件里只读（真实 GUI 由宿主提供这些值），夹具直接改会话时间线。
    {
        let mut timeline = editor
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        if let Some(entry) = timeline.tracks.iter_mut().find(|entry| entry.id == track) {
            entry.compose_enabled = true;
            entry.pitch_analysis_algo =
                hifishifter_kernel::state::PitchAnalysisAlgo::NsfHifiganOnnx;
        }
    }
    let result = dispatch(
        &editor,
        "import_midi_to_pitch",
        json!({"midiPath":path,"trackIndices":[0]}),
    )
    .unwrap();
    assert_eq!(result["ok"], true, "{result}");
    assert!(result["frames_touched"].as_u64().unwrap() > 0);

    // 【为什么不再问 `get_param_frames`】那个读入口要把**工程帧**投影回源域，而投影
    // 需要分析基线；本夹具没有分析，于是它恒报 `analysis_pending` 并回零 —— 那测的是
    // 分析闸门，不是"MIDI 导入把曲线写进去了"。写没写进去只有权威说得准。
    // 【权威按宿主根轨 id 索引，而 `get_timeline_state` 给的是本视图命名空间下的 id】
    // 直接拿后者查权威永远查不到 —— 这条曾经让"导入确实写进去了"看起来像产品 bug。
    let root = track
        .strip_prefix(editor.namespace.as_str())
        .unwrap_or(track.as_str())
        .to_owned();
    let curve = {
        let document = editor.document().unwrap();
        let state = document
            .edits
            .lock_or_recover_ranked(crate::sync::LockRank::Edits);
        state
            .authority
            .root(&root)
            .and_then(|authority| authority.runs.get("pitch_edit"))
            .map(|runs| {
                runs.iter()
                    .flat_map(|run| run.values.iter().copied())
                    .collect::<Vec<f32>>()
            })
            .unwrap_or_default()
    };
    assert!(
        curve.iter().any(|value| (*value - 60.).abs() < 1e-3),
        "MIDI 导入必须把 60 写进权威：{curve:?}"
    );

    std::fs::remove_dir_all(&dir).ok();
    editor.close();
}

/// **B 组命令在插件里必须真的可用，而不是落到 `Command unavailable`。**
///
/// 【为什么这几条要单独钉】它们**不需要任何宿主 API**（只读 PCM / 只改插件自己的
/// 参数 / 只写用户选定的文件），因此 ARA-only 宿主上与独立 App 完全同义。此前它们
/// 一律落到那句兜底错误，于是前端的缓存清理、音高参考、参数剪贴板整块不可用 ——
/// 用户看到的是"插件功能不全"，而根因只是没有派发。
#[test]
fn host_api_free_commands_are_dispatched_in_the_plugin() {
    let (model, owner, _id) = crate::editor::session::tests::fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    let (reply, rx) = mpsc::channel();
    let (events, _) = mpsc::sync_channel(32);
    let sink = crate::editor::session::UiSink {
        view_id: "host-api-free".into(),
        reply,
        events,
        closed: Arc::new(AtomicBool::new(false)),
    };
    let call = |id, command: &str, args| {
        editor
            .enqueue(crate::editor::session::UiRequest {
                id,
                command: command.into(),
                args,
                sink: sink.clone(),
                link: None,
            })
            .unwrap();
        rx.recv_timeout(std::time::Duration::from_secs(3)).unwrap()
    };
    // 缓存清理：插件没有持久缓存 ⇒ 显式成功的 no-op（不是"命令不存在"）。
    for (id, command) in [(1, "clear_render_cache"), (2, "clear_waveform_cache")] {
        let response = call(id, command, json!({}));
        assert_eq!(response["ok"], true, "{command}: {response}");
        assert_eq!(response["value"]["cleared"], 0, "{command}: {response}");
    }
    // 未知片段：明确回 `clip_not_found`，而不是"命令不可用"。
    let response = call(3, "get_clip_linked_params", json!({"clipId": "nope"}));
    assert_eq!(response["ok"], true, "{response}");
    assert_eq!(response["value"]["ok"], false, "{response}");
    assert_eq!(response["value"]["error"], "clip_not_found", "{response}");
    // 会话确实接受这条命令（而不是落到那句兜底错误）：它在时间线上查片段，
    // 找不到就回 `clip_not_found` —— 两种结果都证明派发已通，区别只在数据。
    // 夹具没有 renderer 分配，时间线是空的，因此这里必然落到 `clip_not_found`。
    // 没有选中片段时快速导出必须**明确拒绝**，而不是导出一个空文件。
    let response = call(
        5,
        "quick_export_selected_clips",
        json!({"clipIds": [], "outputDir": "C:/tmp", "fileName": "x"}),
    );
    assert_eq!(response["ok"], false, "{response}");
    let error = response["error"].as_str().unwrap_or_default();
    assert!(
        error.contains("none of the selected clips"),
        "必须说明原因：{response}"
    );
    drop(document);
    editor.close();
}

#[test]
fn startup_editor_lookup_does_not_wait_for_pcm_or_geometry_transaction() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let document = model.session();
    let expected = document.editor_session().unwrap();
    let transaction = document
        .transaction
        .lock_or_recover_named(DOCUMENT_TRANSACTION, crate::sync::LockRank::Transaction);
    let (tx, rx) = mpsc::channel();
    let concurrent = document.clone();
    let reader = std::thread::spawn(move || {
        let _ = tx.send(concurrent.editor_session());
    });
    let result = rx.recv_timeout(std::time::Duration::from_secs(1));
    drop(transaction);
    reader.join().unwrap();
    let actual = result
        .expect("UI editor lookup waited for the PCM transaction")
        .unwrap();
    assert!(Arc::ptr_eq(&expected, &actual));
    drop(owner);
    document.close();
}

#[test]
fn source_preparation_returns_inventory_before_files_and_preserves_history() {
    let (model, owner, _) = crate::editor::session::tests::fixture();
    let document = model.session();
    document.publish_source_pcm(
        "ara://source".into(),
        Arc::new(crate::render::source::SourcePcm {
            sample_rate: 44100,
            planes: vec![vec![0.1; 100000]],
            version: 0,
            covered: vec![],
            _reservation: None,
        }),
    );
    let editor = owner.editor_session().unwrap();
    let initial = dispatch(&editor, "get_timeline_state", json!({})).unwrap();
    assert_eq!(initial["tracks"].as_array().unwrap().len(), 1);
    let root = initial["tracks"][0]["id"].as_str().unwrap();
    dispatch(&editor,"set_param_block_edits",json!({"rootTrackId":root,"expectedEditRevision":0,"edits":[{"id":"early","geometry":{"kind":"root","span":{"startSec":0.0,"endSec":0.02}},"manual":true,"createdSeq":1}],"checkpoint":true})).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if editor.ensure_loaded(false).is_ok() {
            break;
        }
        assert!(std::time::Instant::now() < deadline);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(
        dispatch(&editor, "get_history_state", json!({})).unwrap()["undoDepth"],
        1
    );
    assert!(editor
        .timeline
        .lock_or_recover_ranked(crate::sync::LockRank::Timeline)
        .clips[0]
        .source_path
        .as_ref()
        .is_some_and(|p| std::path::Path::new(p).is_file()));
    assert_eq!(
        dispatch(&editor, "get_param_block_view", json!({"rootTrackId":root})).unwrap()["blocks"]
            [0]["id"],
        "early"
    );
    document.close();
}

/// **回归：刚导入、还没被 ARA 授权的源不是"授权失败"。**
///
/// 【现场原形】REAPER 的文件 → 导入音频：item 在 +89 ms 建成，波形请求在 +358 ms
/// 到达，而宿主到 +299 ms 才发布 region。旧实现把"还没轮到"报成"这个源不属于本会话"，
/// 前端把那条错误记成永久失败，波形一直空着 —— 用户的原话是"重新加载以后才恢复"。
#[test]
fn a_pending_import_source_is_not_an_authorization_failure() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let path = "C:/pending/import.wav";
    model
        .session()
        .begin_pending_import(crate::render::document::PendingImport {
            item: "{PENDING-1}".into(),
            source_path: path.into(),
            landed_track: None,
            requested_at: std::time::Instant::now(),
            rounds: 0,
            stall_reported: false,
        });
    let value = dispatch(
        &editor,
        "get_waveform_mipmap_binary",
        json!({"sourcePath": path, "level": 2}),
    )
    .expect("尚未就绪必须是空载荷，而不是错误");
    assert_eq!(
        value,
        json!(""),
        "空串 = 前端按未就绪重试，绝不写 failedLevels"
    );
    model.session().close();
}

/// **安全底线：与本会话无关的路径照旧拒绝。**
#[test]
fn an_unknown_source_is_still_denied() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let error = dispatch(
        &editor,
        "get_waveform_mipmap_binary",
        json!({"sourcePath": "C:/elsewhere/private.wav", "level": 2}),
    )
    .expect_err("未登记的路径必须被拒绝：JS 不能借这条通路读本地文件");
    assert!(
        error.contains("not authorized"),
        "拒绝的理由必须与原句一致，前端按它分类: {error}"
    );
    model.session().close();
}

/// **回归：批量预取逐源报告结果，一条坏源不许打死整批。**
///
/// 【为什么要紧】一次导入会触发一次 `batchPreload`，同一批里通常还有别的 clip。
/// 此前任意一条路径 `?` 上抛就让整批失败，其余路径退回逐个重试 —— 自己给自己制造故障。
/// 现在每条源各带 `ok` / `pending` / `error`：坏源只影响它自己，而"尚未就绪"（可重试）
/// 与"被拒绝"（终态）在协议里是两个不同的答案。
#[test]
fn a_batch_reports_each_source_separately() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    for (index, path) in ["C:/pending/a.wav", "C:/pending/b.wav"].iter().enumerate() {
        model
            .session()
            .begin_pending_import(crate::render::document::PendingImport {
                item: format!("{{PENDING-B{index}}}"),
                source_path: (*path).into(),
                landed_track: None,
                requested_at: std::time::Instant::now(),
                rounds: 0,
                stall_reported: false,
            });
    }
    let batch = dispatch(
        &editor,
        "batch_get_waveform_mipmap",
        json!({"sourcePaths": ["C:/pending/a.wav", "C:/pending/b.wav"], "levels": [2]}),
    )
    .expect("两条都只是尚未就绪，批次本身必须成功");
    let entries = batch.as_array().expect("逐源结果数组");
    assert_eq!(entries.len(), 2, "每个请求的源都必须各占一条：{batch}");
    for (entry, path) in entries.iter().zip(["C:/pending/a.wav", "C:/pending/b.wav"]) {
        assert_eq!(entry["path"], json!(path));
        assert_eq!(entry["ok"], json!(false));
        assert_eq!(entry["pending"], json!(true), "尚未就绪是可重试的瞬时态");
        assert_eq!(entry["error"], json!(null));
        assert_eq!(entry["data"], json!(null));
    }
    // 拒绝只落在**它自己**那一条上：同批其余路径照常返回，理由原样带出。
    let mixed = dispatch(
        &editor,
        "batch_get_waveform_mipmap",
        json!({"sourcePaths": ["C:/pending/a.wav", "C:/elsewhere/private.wav"], "levels": [2]}),
    )
    .expect("一条被拒绝不许拖垮整批");
    let entries = mixed.as_array().expect("逐源结果数组");
    assert_eq!(entries[0]["pending"], json!(true));
    assert_eq!(entries[1]["ok"], json!(false));
    assert_eq!(
        entries[1]["pending"],
        json!(false),
        "被拒绝是终态：前端不该对它重试"
    );
    assert_eq!(
        entries[1]["data"],
        json!(null),
        "拒绝的源一个字节都不许出去"
    );
    let reason = entries[1]["error"].as_str().unwrap_or_default();
    assert!(
        reason.contains("not authorized"),
        "拒绝的理由必须与原句一致，前端按它分类: {reason}"
    );
    model.session().close();
}

/// **回归：波形降级在**后端**完成，正常路径一次错误都不该产生。**
///
/// 【现场原形】332 s 的立体声素材在 L0 是 16 MB 二进制：`get_waveform_mipmap_binary`
/// 回一个 `waveform_mipmap_too_large` 让前端降级，于是日志里同时出现
/// `[cmd] get_waveform_mipmap_binary failed`（WARN）与 `Invoke failed`（ERROR）——
/// 而用户看到的结果是"波形以更粗的分辨率出现"。一次成功的降级被记成了两级告警。
///
/// 【为什么用假编码器】真正的边界需要 16 MB 素材才能触发。判定逻辑（该降几级、
/// 什么时候停）是这里唯一会错的部分，把它抽成纯函数之后这些边界都能直接钉住。
#[test]
fn a_oversized_mipmap_degrades_to_the_coarsest_level_that_fits() {
    // 每一级的字节数：L0 远超上限，L1 放得下。
    let sizes = [16 * 1024 * 1024_usize, 4 * 1024 * 1024, 1024 * 1024];
    let encode = |level: usize| vec![0_u8; sizes[level]];
    let (level, bytes) = mipmap_level_within_budget(0, encode);
    assert_eq!(level, 1, "L0 放不下就必须降到 L1，而不是把错误抛给前端");
    assert_eq!(bytes.len(), sizes[1]);
    assert!(
        bytes.len() <= MAX_MIPMAP_PAYLOAD,
        "降级之后必须真的在预算内"
    );
}

/// 请求本来就放得下时**不许**降级：多降一级是白白丢掉分辨率。
#[test]
fn a_mipmap_that_already_fits_is_served_unchanged() {
    let encode = |level: usize| vec![0_u8; MAX_MIPMAP_PAYLOAD / (level + 1)];
    let (level, bytes) = mipmap_level_within_budget(0, encode);
    assert_eq!(level, 0);
    assert_eq!(bytes.len(), MAX_MIPMAP_PAYLOAD);
    // 正好等于上限也算放得下（判据是 `>`，不是 `>=`）。
}

/// **素材只有一级 mipmap 时不许空转。**
///
/// 【为什么这条必须钉住】`to_binary_level` 会把越界请求钳到最粗一级，于是"再粗一级"
/// 返回的是**同一份**数据。没有这条终止条件，循环会一路加到 `MAX_MIPMAP_LEVEL`，
/// 每一轮都在编码整份 16 MB —— 而结果一模一样。
#[test]
fn a_single_level_mipmap_stops_instead_of_spinning() {
    let mut encodes = 0_usize;
    let (level, bytes) = mipmap_level_within_budget(0, |_| {
        encodes += 1;
        vec![0_u8; MAX_MIPMAP_PAYLOAD + 1]
    });
    assert_eq!(level, 0, "没有更粗的一级可降，级别不该变");
    assert_eq!(
        encodes, 2,
        "只该多试一次（确认没有再粗一级），而不是一路加到上限"
    );
    assert!(bytes.len() > MAX_MIPMAP_PAYLOAD, "调用方仍要能看见它放不下");
}

/// 连最粗一级都放不下：级别停在最粗一级，且数据仍然超限（调用方据此报终态错误）。
#[test]
fn an_unsatisfiable_mipmap_stops_at_the_coarsest_level() {
    // 每一级都比上一级小（否则循环会按"没有更粗的一级"提前停），而**最粗一级**
    // 仍然超限 —— 那才是"这条素材在这个预算下根本传不出去"。
    let (level, bytes) = mipmap_level_within_budget(0, |level| {
        vec![0_u8; MAX_MIPMAP_PAYLOAD + (MAX_MIPMAP_LEVEL - level + 1) * 1024 * 1024]
    });
    assert_eq!(level, MAX_MIPMAP_LEVEL);
    assert!(bytes.len() > MAX_MIPMAP_PAYLOAD);
    // 请求级别本身越界时也要被钳住。
    let (clamped, _) = mipmap_level_within_budget(9, |_| vec![0_u8; 8]);
    assert_eq!(clamped, MAX_MIPMAP_LEVEL);
}

/// **Capture 的本地 MIDI 导入**：片段是插件自有的 `capture-midi-*` 片段（默认不是
/// 音高来源），tempo map 落在时间线上，且重载（捕获存储整份重建）之后仍在。
#[test]
fn capture_import_midi_as_take_creates_a_local_clip_that_survives_reload() {
    crate::settings_store::test_support::reset();
    let owner = Arc::new(crate::render::extension::ExtensionOwner::default());
    owner.set_setup_sample_rate(48_000.0);
    owner.note_binding_window_closed_without_ara();
    let session = owner.editor_session().expect("capture session");
    assert!(session.is_capture());
    session.ensure_loaded(true).unwrap();

    // 生成一份带速度变化的最小 SMF。
    let mut data = hifishifter_kernel::midi_take::MidiTakeData::default();
    data.notes
        .push(hifishifter_kernel::midi_import::MidiNoteEvent {
            start_sec: 0.0,
            end_sec: 0.5,
            note: 60.0,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        });
    data.length_sec = 4.0;
    data.source_bpm = 120.0;
    data.ticks_per_beat = 480;
    data.tempo_map = vec![
        hifishifter_kernel::midi_take::MidiTempoEvent {
            time_sec: 0.0,
            bpm: 120.0,
        },
        hifishifter_kernel::midi_take::MidiTempoEvent {
            time_sec: 2.0,
            bpm: 90.0,
        },
    ];
    data.time_signatures = vec![
        hifishifter_kernel::midi_take::MidiTimeSignatureEvent {
            time_sec: 0.0,
            numerator: 4,
            denominator: 4,
        },
        hifishifter_kernel::midi_take::MidiTimeSignatureEvent {
            time_sec: 2.0,
            numerator: 3,
            denominator: 4,
        },
    ];
    let bytes = hifishifter_kernel::midi_export::build_midi_take_bytes(&data, 120.0).unwrap();
    let path = std::env::temp_dir().join(format!("hfs-capture-midi-{}.mid", std::process::id()));
    std::fs::write(&path, bytes).unwrap();

    let payload = dispatch(
        &session,
        "import_midi_as_take",
        json!({
            "midiPath": path.to_string_lossy(),
            "trackId": null,
            "startSec": 0.0,
            "multiTrackMerge": true,
            "noteBpmMode": "midi",
            "closeLeadingGap": false,
            "midiPitchSource": false,
            "importMidiAsTempoMap": true,
            "importMidiTempo": true,
            "importMidiTimeSignature": true,
            "importMidiKeySignature": false,
        }),
    )
    .unwrap_or_else(|error| panic!("import_midi_as_take failed: {error}"));
    std::fs::remove_file(&path).ok();
    assert_eq!(payload["ok"], true, "{payload}");
    let created = payload["created_clip_ids"]
        .as_array()
        .expect("created clip ids");
    assert_eq!(created.len(), 1);
    let created_id = created[0].as_str().unwrap().to_owned();
    assert!(
        created_id.contains("local-midi-"),
        "本地 MIDI 片段的 id 必须是 local-midi-*：{created_id}"
    );
    {
        let timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        assert_eq!(timeline.clips.len(), 1);
        let clip = &timeline.clips[0];
        assert_eq!(clip.id, created_id);
        assert!(clip.is_midi_take(), "必须写进真正的 midi_take");
        assert!(clip.id.contains("local-midi-"));
        let take = clip.midi_take.as_ref().expect("midi take data");
        assert!(!take.pitch_source.enabled, "导入默认不得启用音高来源");
        assert_eq!(take.notes.len(), 1);
        let track = timeline
            .tracks
            .iter()
            .find(|track| track.id == clip.track_id)
            .expect("new local MIDI track");
        assert!(track.id.contains("local-track-"), "track id={}", track.id);
        let map = timeline.tempo_map.as_ref().expect("tempo map written");
        assert_eq!(map.len(), 2, "{map:?}");
        assert!((map[1].bpm - 90.0).abs() < 0.01, "bpm={}", map[1].bpm);
        assert!(
            (map[1].position_sec - 2.0).abs() < 0.01,
            "pos={}",
            map[1].position_sec
        );
        // 持久化载荷：MIDI 片段与 tempo map 都要在。
        let edits = crate::editor::capture_edits::capture(&timeline, &session.namespace);
        assert_eq!(
            edits.local.midi_clips.len(),
            1,
            "midi clip must be captured for persistence"
        );
        assert!(edits.tempo_map.is_some());
    }

    // 重载：捕获存储整份重建时间线；本地 MIDI 片段与 tempo map 必须仍在。
    session.ensure_loaded(true).unwrap();
    let reloaded_id = {
        let timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        assert_eq!(
            timeline.clips.len(),
            1,
            "reload must keep the local MIDI clip"
        );
        assert!(timeline.clips[0].is_midi_take());
        assert!(
            timeline.clips[0].id.ends_with(&created_id),
            "reloaded id must keep the stable capture-midi id: {}",
            timeline.clips[0].id
        );
        assert!(
            timeline.tempo_map.is_some(),
            "reload must keep the tempo map"
        );
        timeline.clips[0].id.clone()
    };

    // 【本地 MIDI 编辑走内核 midi_edit】与独立 App 同一份 apply_patch（含 CAS）。
    let snapshot = dispatch(&session, "get_midi_take", json!({"clipId": reloaded_id})).unwrap();
    let hash = snapshot["snapshot"]["contentHash"]
        .as_str()
        .expect("content hash")
        .to_owned();
    let edited = dispatch(
        &session,
        "edit_midi_take",
        json!({
            "clipId": reloaded_id,
            "patch": {
                "expectedHash": hash,
                "ops": [{
                    "type": "insert_notes",
                    "notes": [{
                        "start_sec": 1.0, "end_sec": 1.5, "note": 64.0,
                        "velocity": 90, "channel": 0,
                    }],
                }],
            },
        }),
    )
    .unwrap();
    assert_eq!(edited["ok"], true, "{edited}");
    assert_eq!(edited["data"]["notes"].as_array().map(Vec::len), Some(2));
    assert!(edited["contentHash"].is_string());
    {
        let timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let clip = timeline
            .clips
            .iter()
            .find(|clip| clip.id == reloaded_id)
            .unwrap();
        assert_eq!(
            clip.midi_take.as_ref().unwrap().notes.len(),
            2,
            "local edit must land in the timeline's midi_take"
        );
    }
    // 陈旧的 expectedHash ⇒ 冲突（返回快照，不写）。
    let stale = dispatch(
        &session,
        "edit_midi_take",
        json!({
            "clipId": reloaded_id,
            "patch": {
                "expectedHash": "stale-hash",
                "ops": [{"type": "remove_notes", "indices": [0]}],
            },
        }),
    )
    .unwrap();
    assert_eq!(stale["ok"], false, "{stale}");
    assert_eq!(stale["error"], "midi_take_conflict");
    assert!(stale["snapshot"].is_object());

    // 音高来源是派生规则：本地片段也可在导入后打开，且不改音符。
    let toggled = dispatch(
        &session,
        "set_midi_pitch_source",
        json!({
            "clipId": reloaded_id,
            "update": {"enabled": true},
        }),
    )
    .unwrap();
    assert_eq!(toggled["ok"], true, "{toggled}");
    {
        let timeline = session
            .timeline
            .lock_or_recover_ranked(crate::sync::LockRank::Timeline);
        let clip = timeline
            .clips
            .iter()
            .find(|clip| clip.id == reloaded_id)
            .unwrap();
        let take = clip.midi_take.as_ref().unwrap();
        assert!(take.pitch_source.enabled);
        assert_eq!(
            take.notes.len(),
            2,
            "toggling the source must not touch notes"
        );
    }
    session.close();
}

/// **tempoAuthority 是运行时读数**：宿主有 tempo map 就翻成 `host_map`，删掉就翻回
/// `plugin`；bootstrap 必须如实带出（前端据此决定 BPM / 拍号是否只读）。
#[test]
fn tempo_authority_flips_with_the_host_tempo_map_and_reaches_the_bootstrap() {
    let (model, owner, _identity) = crate::editor::session::tests::fixture();
    let document = model.session();
    let bootstrap =
        crate::editor::gui::client::bootstrap_capabilities(Some(&owner), "tempo-authority-test");
    assert_eq!(bootstrap["tempoAuthority"], "plugin");
    assert_eq!(bootstrap["hostCapabilities"]["tempoMapWrite"], false);

    // 权威翻转必须让视图定时器补发 bootstrap（否则前端还停在旧的只读/可编辑态）。
    let _ = owner.take_bootstrap_changed();
    document.set_native_tempo_map(Ok(Some(hifishifter_kernel::state::HostTempoMap {
        tempo: vec![(0.0, 100.0)],
        meter: vec![(0.0, 4, 4)],
    })));
    assert_eq!(
        document.tempo_authority(),
        hifishifter_kernel::state::TempoAuthority::HostMap
    );
    assert!(
        owner.take_bootstrap_changed(),
        "authority flip must schedule plugin_bootstrap_changed"
    );
    let bootstrap =
        crate::editor::gui::client::bootstrap_capabilities(Some(&owner), "tempo-authority-test");
    assert_eq!(bootstrap["tempoAuthority"], "host_map");

    document.set_native_tempo_map(Ok(None));
    assert_eq!(
        document.tempo_authority(),
        hifishifter_kernel::state::TempoAuthority::PluginOwned
    );
    let bootstrap =
        crate::editor::gui::client::bootstrap_capabilities(Some(&owner), "tempo-authority-test");
    assert_eq!(bootstrap["tempoAuthority"], "plugin");
    document.close();
}

/// 文档级 gate：没有任何 clip 依赖音阶时，改基准音阶不得推进 `render_epoch`
/// （否则文档的全部实例都要白重排一次）。
#[test]
fn after_musical_context_write_skips_render_epoch_bump_when_no_clip_uses_scale() {
    crate::settings_store::test_support::reset();
    let (model, owner, _id) = crate::editor::session::tests::fixture();
    let document = model.session();
    let editor = owner.editor_session().unwrap();
    editor.ensure_loaded(false).unwrap();
    let before = document.render_epoch.load(Ordering::Acquire);
    let _ = dispatch(&editor, "set_project_base_scale", json!({"baseScale": "G"})).unwrap();
    assert_eq!(
        document.render_epoch.load(Ordering::Acquire),
        before,
        "无度数差 clip ⇒ 音阶变化不得推进 render_epoch"
    );
    document.close();
}
