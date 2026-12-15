use super::*;
use crate::mcp::host::HeadlessMcpHost;
use base64::Engine as _;

fn write_sine_wav(path: &std::path::Path, freq_hz: f64, duration_sec: f64) {
    let sr = 44_100u32;
    let total = ((sr as f64) * duration_sec).round() as usize;
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    for i in 0..total {
        let t = i as f64 / sr as f64;
        writer
            .write_sample(((std::f64::consts::TAU * freq_hz * t).sin() * 0.25) as f32)
            .unwrap();
    }
    writer.finalize().unwrap();
}

/// 复现：冷缓存时 wait(pitch_analysis) 在后台逐 clip 分析完成前误报 ready，
/// 紧随的 query 读到旧的占位零曲线。用不可变缓存内容的可控 fixture：
/// 让 clip 的内容身份不依赖真实 WAV，以便补上「该分析已完成」的缓存条目。
#[test]
fn wait_pitch_analysis_stays_pending_until_live_curve_is_published() {
    let host = HeadlessMcpHost::default();
    let root = {
        let mut tl = host.app_state.timeline.lock().unwrap();
        let root = tl.tracks[0].id.clone();
        tl.tracks[0].compose_enabled = true;
        tl.project_sec = 2.0;
        tl.clips.push(
            serde_json::from_value::<hifishifter_kernel::state::Clip>(json!({
                "id": "pending-clip",
                "track_id": root,
                "name": "pending-clip",
                "start_sec": 0.0,
                "length_sec": 0.2,
                "source_path": "/hfs-wait-pending-fixture.wav",
                "content_id": format!("wait-pending-test-{}", std::process::id()),
            }))
            .unwrap(),
        );
        tl.clips[0].source_end_sec = 0.2;
        root
    };

    // 用内核的键函数取得真实 clip 缓存键，不复制内部哈希。
    let clip_cache_key = {
        let tl = host.app_state.timeline.lock().unwrap();
        let clip = &tl.clips[0];
        let key_result =
            hifishifter_kernel::pitch_clip::get_clip_pitch_midi_global(&tl, clip, &root, 5.0);
        assert!(key_result.is_none(), "cold cache starts empty");
        hifishifter_kernel::pitch_clip::clip_pitch_cache_key(&tl, clip, &root, 5.0)
            .expect("fixture clip must have a pitch key")
    };

    // 先验证真实 wait 不会提前 ready。给足时间让修复前的旧路径立即误报。
    let wait: WaitRequest = serde_json::from_value(json!({
        "targets": ["pitch_analysis"],
        "track_ids": [root],
        "timeout_ms": 150
    }))
    .unwrap();
    let before = execute_with_host(&host, EditorRequest::Wait(wait.clone()));
    assert_eq!(before["ok"], true);
    assert_eq!(
        before["ready"], false,
        "cold cache must not report ready: {before}"
    );
    assert_eq!(before["timed_out"], true);
    assert_eq!(
        before["status"]["pitch_analysis"]["pending_root_tracks"],
        json!([root])
    );
    assert_eq!(
        host.clip_pitch_schedule_requests.load(Ordering::Relaxed),
        1,
        "wait must enqueue the real per-clip analysis work"
    );

    // 在真正发布根原线前立即 query：仍为 pending，且不能把占位零当作分析结果。
    let query: QueryRequest = serde_json::from_value(json!({
        "kind": "curve",
        "track_id": root,
        "param": "pitch",
        "start_frame": 0,
        "frame_count": 10
    }))
    .unwrap();
    let first = execute_with_host(&host, EditorRequest::Query(query.clone()));
    assert_eq!(first["data"]["analysis_pending"], true);
    assert!(first["data"]["orig"]
        .as_array()
        .unwrap()
        .iter()
        .all(|v| v == 0.0));

    // 补上分析完成的缓存条目，模拟后台 worker 已产出结果；此时 wait 应自行
    // 组装 live 根原线并且紧接着的 query 读取同一版本，不再是 pending。
    {
        let midi = vec![60.0f32; 100];
        let level = vec![0.25f32; 100];
        let weight = ((midi.len() + level.len()) * std::mem::size_of::<f32>()) as u64
            + clip_cache_key.len() as u64;
        let mut cache = hifishifter_kernel::pitch_clip::global_cache()
            .lock()
            .unwrap();
        cache.insert(
            clip_cache_key.clone(),
            hifishifter_kernel::pitch_clip::CachedClipPitch {
                key: clip_cache_key,
                midi,
                level,
            },
            weight,
        );
    }
    let after = execute_with_host(&host, EditorRequest::Wait(wait));
    assert_eq!(after["ok"], true);
    assert_eq!(
        after["ready"], true,
        "published cache must converge: {after}"
    );
    assert_eq!(after["timed_out"], false);
    let immediate = execute_with_host(&host, EditorRequest::Query(query.clone()));
    assert_eq!(immediate["data"]["analysis_pending"], false);
    assert!(immediate["data"]["orig"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v != 0.0));
    assert_eq!(
        after["revision"], immediate["revision"],
        "wait and immediate query see same revision"
    );

    // 热缓存复读：直接 ready，结果与刚发布时的版本和曲线一致。
    let wait_hot: WaitRequest = serde_json::from_value(json!({
        "targets": ["pitch_analysis"],
        "track_ids": [root],
        "timeout_ms": 150
    }))
    .unwrap();
    let hot = execute_with_host(&host, EditorRequest::Wait(wait_hot));
    assert_eq!(hot["ready"], true);
    assert_eq!(hot["revision"], immediate["revision"]);
    let again = execute_with_host(&host, EditorRequest::Query(query.clone()));
    assert_eq!(again["data"]["orig"], immediate["data"]["orig"]);

    // 读取本身也可能成为第一次收敛：清掉根轨的发布标记但缓存仍全命中，
    // query 必须重读刚组装好的 entry，而不是把调用前的占位零原样返回。
    {
        let mut tl = host.app_state.timeline.lock().unwrap();
        let entry = tl.params_by_root_track.get_mut(&root).unwrap();
        entry.pitch_orig.fill(0.0);
        entry.pitch_orig_key = None;
        entry.pitch_layout_key = None;
        entry.pitch_assembly_partial = true;
    }
    let refreshed = execute_with_host(&host, EditorRequest::Query(query));
    assert_eq!(refreshed["data"]["analysis_pending"], false);
    assert!(refreshed["data"]["orig"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v != 0.0));
}

#[test]
fn scoped_cas_allows_concurrent_human_and_agent_edits_on_separate_root_tracks() {
    let host = HeadlessMcpHost::default();
    let lead_id = {
        let mut tl = host
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tl.tracks.clear();
        tl.clips.clear();
        let lead = tl.add_track(Some("Lead Vocal".into()), None, None);
        let harm = tl.add_track(Some("Agent Harmony".into()), None, None);
        tl.set_track_state(&lead, None, None, None, Some(true), None, None, None);
        tl.set_track_state(&harm, None, None, None, Some(true), None, None, None);
        (lead, harm)
    };
    let (lead_track, harm_track) = lead_id;

    // 1. Agent reads context before human edits Lead Vocal.
    let ctx = execute_with_host(&host, EditorRequest::Context);
    assert_eq!(ctx["ok"], true);
    let tempo_rev = ctx["scope_revisions"]["tempo_revision"]
        .as_str()
        .unwrap()
        .to_string();
    let harm_rev = ctx["scope_revisions"]["track_revisions"][&harm_track]
        .as_str()
        .unwrap()
        .to_string();
    let stale_global_rev = ctx["revision"].as_str().unwrap().to_string();

    // 2. Human concurrently edits Lead Vocal (mutates volume & bumps timeline_version).
    {
        let mut tl = host
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tl.set_track_state(
            &lead_track,
            None,
            None,
            Some(0.72),
            None,
            None,
            None,
            Some("Lead (Human Edited)".into()),
        );
    }
    host.app_state.bump_timeline_version();

    // Whole-project CAS properly detects the change:
    let global_attempt: EditRequest = serde_json::from_value(json!({
        "expected_revision": stale_global_rev,
        "idempotency_key": "global-stale",
        "operations": [
            { "kind": "patch_track", "track_id": harm_track, "patch": { "volume": 0.5 } }
        ]
    }))
    .unwrap();
    let global_res = execute_with_host(&host, EditorRequest::Edit(global_attempt));
    assert_eq!(global_res["ok"], false);
    assert_eq!(global_res["code"], "REVISION_CONFLICT");

    // 3. Root-track scoped CAS on `harm_track` succeeds cleanly AND preserves human's Lead edit!
    let scoped_attempt: EditRequest = serde_json::from_value(json!({
        "expected_scope": {
            "mode": "root_track",
            "root_track_id": harm_track,
            "track_revision": harm_rev,
            "tempo_revision": tempo_rev
        },
        "idempotency_key": "scoped-harm-edit-1",
        "label": "Shape harmony volume",
        "operations": [
            { "kind": "patch_track", "track_id": harm_track, "patch": { "volume": 0.55 } },
            { "kind": "write_curve", "track_id": harm_track, "param": "volume", "start_frame": 0, "values": [0.5, 0.6, 0.7] }
        ]
    }))
    .unwrap();
    let scoped_res = execute_with_host(&host, EditorRequest::Edit(scoped_attempt.clone()));
    assert_eq!(scoped_res["ok"], true, "{scoped_res}");
    assert_eq!(scoped_res["committed"], true);
    assert_eq!(scoped_res["replayed"], false);

    // Idempotent retry returns cached reply with replayed=true:
    let replay_res = execute_with_host(&host, EditorRequest::Edit(scoped_attempt));
    assert_eq!(replay_res["ok"], true);
    assert_eq!(replay_res["replayed"], true);

    // IsolatedNewTracks also succeeds concurrently when creating a scratch candidate track:
    let isolated_attempt: EditRequest = serde_json::from_value(json!({
        "expected_scope": {
            "mode": "isolated_new_tracks",
            "tempo_revision": tempo_rev
        },
        "idempotency_key": "isolated-candidate-1",
        "operations": [
            { "kind": "create_track", "client_id": "cand", "name": "Agent Candidate B" },
            { "kind": "patch_track", "track_id": "cand", "patch": { "muted": true } }
        ]
    }))
    .unwrap();
    let iso_res = execute_with_host(&host, EditorRequest::Edit(isolated_attempt));
    assert_eq!(iso_res["ok"], true, "{iso_res}");

    // Verify Lead Vocal still has human's edits AND Harmony + Candidate B have Agent's edits!
    let tl = host
        .app_state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let lead = tl.tracks.iter().find(|t| t.id == lead_track).unwrap();
    assert_eq!(lead.name, "Lead (Human Edited)");
    assert!((lead.volume - 0.72).abs() < 1e-5);
    let harm = tl.tracks.iter().find(|t| t.id == harm_track).unwrap();
    assert!((harm.volume - 0.55).abs() < 1e-5);
    assert_eq!(tl.tracks.len(), 3);
}

#[test]
fn notebook_fenced_sections_preserve_human_notes_and_ledger_records_batches() {
    let host = HeadlessMcpHost::default();
    {
        let mut p = host
            .app_state
            .project
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        p.notes_markdown = "# Human Production Notes\n\nKeep chorus breathy.\n".into();
    }

    let upsert1: NotebookRequest = serde_json::from_value(json!({
        "action": {
            "kind": "upsert_agent_section",
            "section_id": "review-v1",
            "title": "Agent Review Checklist",
            "markdown_body": "- [ ] Note n04 (`ka`) @ 1.42s: cross-take consonant splice"
        }
    }))
    .unwrap();
    let r1 = execute_with_host(&host, EditorRequest::Notebook(upsert1));
    assert_eq!(r1["ok"], true, "{r1}");
    assert_eq!(r1["agent_sections"].as_array().unwrap().len(), 1);

    // Updating the same section replaces only the fenced block, leaving human notes intact.
    let upsert2: NotebookRequest = serde_json::from_value(json!({
        "action": {
            "kind": "upsert_agent_section",
            "section_id": "review-v1",
            "title": "Agent Review Checklist (Updated)",
            "markdown_body": "- [x] Note n04 verified\n- [ ] Note n09 (`shi`) OOV fallback"
        }
    }))
    .unwrap();
    let r2 = execute_with_host(&host, EditorRequest::Notebook(upsert2));
    assert_eq!(r2["ok"], true);

    let q_nb: QueryRequest = serde_json::from_value(json!({ "kind": "notebook" })).unwrap();
    let nb = execute_with_host(&host, EditorRequest::Query(q_nb));
    let md = nb["data"]["markdown"].as_str().unwrap();
    assert!(md.starts_with("# Human Production Notes\n\nKeep chorus breathy."));
    assert!(md.contains("Note n09 (`shi`) OOV fallback"));
    assert!(!md.contains("cross-take consonant splice"));

    // Remove fenced section cleanly:
    let rm: NotebookRequest = serde_json::from_value(json!({
        "action": { "kind": "remove_agent_section", "section_id": "review-v1" }
    }))
    .unwrap();
    let r3 = execute_with_host(&host, EditorRequest::Notebook(rm));
    assert_eq!(r3["ok"], true);
    assert_eq!(r3["removed"], true);
}

#[test]
fn voicebank_p0_plan_apply_compare_and_review_round_trip() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let phrases_dir = root.join("phrases");
    std::fs::create_dir_all(&phrases_dir).unwrap();
    let wav = phrases_dir.join("line01.wav");
    write_sine_wav(&wav, 220.0, 1.0);
    let digest = hifishifter_mcp::voicebank::sha256_file(&wav).unwrap();
    let marks = json!({
        "schema_version": 1,
        "phrase_id": "line01",
        "wav_rel_path": "phrases/line01.wav",
        "content_sha256": digest,
        "sample_rate": 44100,
        "duration_sec": 1.0,
        "language": "ja",
        "review_state": "auto_draft",
        "phones": [
            {"id":"p1","label":"k","start_sec":0.05,"end_sec":0.12,"role":"onset","provenance":"auto","confidence":0.9},
            {"id":"p2","label":"a","start_sec":0.12,"end_sec":0.48,"role":"nucleus","provenance":"auto","confidence":0.95}
        ],
        "syllables": [{
            "id":"s1","reading":"ka","start_sec":0.05,"end_sec":0.48,
            "phone_ids":["p1","p2"],"vowel_onset_sec":0.12,
            "stable_vowel_regions_sec":[[0.16,0.42]],"f0_median_midi":62.5,
            "review_state":"auto_draft","provenance":"auto"
        }],
        "transitions": [],
        "tags": []
    });
    std::fs::write(
        phrases_dir.join("line01.marks.json"),
        serde_json::to_vec_pretty(&marks).unwrap(),
    )
    .unwrap();
    let manifest = json!({
        "schema_version": 1,
        "library_id": "demo-ja",
        "name": "Demo",
        "default_language": "ja",
        "phrases": [{
            "phrase_id": "line01",
            "wav_rel_path": "phrases/line01.wav",
            "marks_rel_path": "phrases/line01.marks.json",
            "content_sha256": digest,
            "duration_sec": 1.0,
            "review_state": "auto_draft",
            "tags": []
        }]
    });
    let manifest_path = root.join("voicebank.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let host = HeadlessMcpHost::default();
    let lead_track = {
        let mut tl = host
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tl.tracks.clear();
        tl.clips.clear();
        let lead = tl.add_track(Some("Lead".into()), None, None);
        tl.set_track_state(&lead, None, None, None, Some(true), None, None, None);
        lead
    };
    let ctx = execute_with_host(&host, EditorRequest::Context);
    let revision = ctx["revision"].as_str().unwrap().to_string();

    let open: VoicebankOpenRequest = serde_json::from_value(json!({
        "manifest_path": manifest_path.to_string_lossy(),
    }))
    .unwrap();
    let opened = execute_with_host(&host, EditorRequest::VoicebankOpen(open));
    assert_eq!(opened["ok"], true, "{opened}");
    assert_eq!(opened["library_id"], "demo-ja");
    let library_revision = opened["library_revision"].as_str().unwrap().to_string();

    let query: VoicebankQueryRequest = serde_json::from_value(json!({
        "library_id": "demo-ja",
        "reading": "ka",
        "allow_unconfirmed_auto": true
    }))
    .unwrap();
    let queried = execute_with_host(&host, EditorRequest::VoicebankQuery(query));
    assert_eq!(queried["ok"], true, "{queried}");
    let candidate_id = queried["candidates"][0]["candidate_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Auto-draft trials require a current-revision model/listening audit.
    let audit_review: VoicebankReviewRequest = serde_json::from_value(json!({
        "library_id": "demo-ja",
        "expected_library_revision": library_revision,
        "phrase_id": "line01",
        "patch": { "review_state": "auto_draft" },
        "audit": {
            "object_id": "s1",
            "source_version": library_revision,
            "method": "agent_listen_review",
            "heard_issue": "none",
            "change": "audit for auto_draft trial",
            "result": "ok",
            "remaining_doubt": "none"
        }
    }))
    .unwrap();
    let audited = execute_with_host(&host, EditorRequest::VoicebankReview(audit_review));
    assert_eq!(audited["ok"], true, "{audited}");
    let library_revision = audited["library_revision"].as_str().unwrap().to_string();

    let plan: PlanSyllablesRequest = serde_json::from_value(json!({
        "library_id": "demo-ja",
        "library_revision": library_revision,
        "root_track_id": lead_track,
        "expected_revision": revision,
        "allow_unconfirmed_auto": true,
        "units": [{
            "unit_id": "ka",
            "candidate_id": candidate_id,
            "anchor_sec": 1.0,
            "end_sec": 1.62,
            "fade_sec": 0.012
        }]
    }))
    .unwrap();
    let planned = execute_with_host(&host, EditorRequest::PlanSyllables(plan));
    assert_eq!(planned["ok"], true, "{planned}");
    let plan_id = planned["plan_id"].as_str().unwrap().to_string();
    assert_eq!(planned["units"][0]["ok"], true, "{planned}");

    let compare: ComparePreviewRequest = serde_json::from_value(json!({
        "start_sec": 0.9,
        "end_sec": 1.8,
        "groups": [
            {"group_id": "existing", "track_ids": [lead_track]},
            {"group_id": "candidate", "plan_id": plan_id}
        ],
        "include_audio": false
    }))
    .unwrap();
    let compared = execute_with_host(&host, EditorRequest::ComparePreview(compare));
    assert_eq!(compared["ok"], true, "{compared}");
    assert_eq!(compared["groups"].as_array().unwrap().len(), 2);

    let edit: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "voicebank-apply-1",
        "operations": [{
            "kind": "apply_syllable_plan",
            "plan_id": plan_id,
            "library_revision": library_revision
        }]
    }))
    .unwrap();
    let applied = execute_with_host(&host, EditorRequest::Edit(edit));
    assert_eq!(applied["ok"], true, "{applied}");
    assert_eq!(applied["committed"], true);
    assert!(!applied["syllable_plan_units"][0]["clip_ids"]
        .as_array()
        .unwrap()
        .is_empty());
    let new_revision = applied["revision"].as_str().unwrap().to_string();

    let export_output = root.join("long-export.wav");
    let project_copy = root.join("copy-project.hshp");
    let export: ExportAudioRequest = serde_json::from_value(json!({
        "output_path": export_output.to_string_lossy(),
        "start_sec": 0.9,
        "end_sec": 1.8,
        "track_ids": [lead_track],
        "sample_rate": 44100,
        "apply_pitch_edit": false,
        "collect_media_dir": root.join("collected").to_string_lossy(),
        "library_id": "demo-ja",
        "phrase_ids": ["line01"],
        "project_copy_path": project_copy.to_string_lossy(),
        "overwrite": true
    }))
    .unwrap();
    let exported = execute_with_host(&host, EditorRequest::ExportAudio(export));
    assert_eq!(exported["ok"], true, "{exported}");
    assert!(export_output.is_file());
    assert_eq!(exported["last_word"], "ka");
    assert!(exported["missing_media"].as_array().unwrap().is_empty());
    assert!(project_copy.is_file());
    assert_eq!(
        exported["project_copy"]["path"],
        project_copy.to_string_lossy().as_ref()
    );
    let copy_bytes = std::fs::read(&project_copy).unwrap();
    let copy_file =
        hifishifter_kernel::project::load_project_file(&copy_bytes).expect("project copy parses");
    let (resolved, missing) = hifishifter_kernel::project::resolve_source_paths_on_open(
        copy_file.timeline,
        &project_copy,
    );
    assert!(
        missing.is_empty(),
        "project copy media missing: {missing:?}"
    );
    assert!(!resolved.clips.is_empty());
    assert!(resolved
        .clips
        .iter()
        .filter_map(|clip| clip.source_path.as_deref())
        .all(|path| std::path::Path::new(path).is_file()));

    let bad_review: VoicebankReviewRequest = serde_json::from_value(json!({
        "library_id": "demo-ja",
        "expected_library_revision": library_revision,
        "phrase_id": "line01",
        "patch": { "review_state": "confirmed" },
        "audit": { "object_id": "s1" }
    }))
    .unwrap();
    let denied = execute_with_host(&host, EditorRequest::VoicebankReview(bad_review));
    assert_eq!(denied["ok"], false, "{denied}");
    assert_eq!(denied["code"], "REVIEW_REQUIRED", "{denied}");

    let good_review: VoicebankReviewRequest = serde_json::from_value(json!({
        "library_id": "demo-ja",
        "expected_library_revision": library_revision,
        "phrase_id": "line01",
        "patch": { "review_state": "needs_review" },
        "audit": {
            "object_id": "s1",
            "method": "agent_listen_review",
            "heard_issue": "consonant slightly long",
            "change": "syllable review state",
            "result": "needs producer review",
            "remaining_doubt": "vowel onset"
        }
    }))
    .unwrap();
    let reviewed = execute_with_host(&host, EditorRequest::VoicebankReview(good_review));
    assert_eq!(reviewed["ok"], true, "{reviewed}");
    assert_ne!(reviewed["library_revision"], library_revision);

    let phrases: QueryRequest = serde_json::from_value(json!({
        "kind": "phrases",
        "library_id": "demo-ja",
        "phrase_ids": ["line01"],
        "root_track_id": lead_track
    }))
    .unwrap();
    let inspected = execute_with_host(&host, EditorRequest::Query(phrases));
    assert_eq!(inspected["ok"], true, "{inspected}");
    assert_eq!(
        inspected["data"]["phrases"][0]["phrase"]["phrase_id"],
        "line01"
    );
    assert!(!inspected["data"]["phrases"][0]["instances"]
        .as_array()
        .unwrap()
        .is_empty());
    let _ = new_revision;
}

#[test]
fn wait_barrier_and_render_preview_deliver_closed_loop_audio_qa() {
    let dir = tempfile::tempdir().unwrap();
    let wav_in = dir.path().join("tone.wav");
    let wav_out = dir.path().join("preview.wav");
    write_sine_wav(&wav_in, 440.0, 0.5);

    let host = HeadlessMcpHost::default();
    let ctx = execute_with_host(&host, EditorRequest::Context);
    let rev = ctx["revision"].as_str().unwrap().to_string();
    let main_track = "track_main";

    let edit: EditRequest = serde_json::from_value(json!({
        "expected_revision": rev,
        "idempotency_key": "place-sine-1",
        "label": "Place test tone",
        "operations": [
            {
                "kind": "import_clip",
                "client_id": "tone",
                "track_id": main_track,
                "path": wav_in.to_string_lossy(),
                "start_sec": 0.1,
                "length_sec": 0.4
            }
        ]
    }))
    .unwrap();
    let edited = execute_with_host(&host, EditorRequest::Edit(edit));
    assert_eq!(edited["ok"], true, "{edited}");

    // Acknowledge GUI view and test hfs_wait_ready:
    let new_rev = edited["revision"].as_str().unwrap().to_string();
    *host
        .mcp_control
        .view_revision
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(new_rev);

    let wait_req: WaitRequest = serde_json::from_value(json!({
        "targets": ["clip_render", "gui_view"],
        "timeout_ms": 100
    }))
    .unwrap();
    let waited = execute_with_host(&host, EditorRequest::Wait(wait_req));
    assert_eq!(waited["ok"], true, "{waited}");
    assert_eq!(waited["ready"], true);

    // Offline render preview + acoustic QA metrics + noclobber safety:
    let preview_req: RenderPreviewRequest = serde_json::from_value(json!({
        "start_sec": 0.0,
        "end_sec": 0.6,
        "apply_pitch_edit": false,
        "include_audio": true,
        "output_wav_path": wav_out.to_string_lossy()
    }))
    .unwrap();
    let rendered = execute_with_host(&host, EditorRequest::RenderPreview(preview_req.clone()));
    assert_eq!(rendered["ok"], true, "{rendered}");
    assert!(wav_out.is_file());
    let audio_b64 = rendered["audio_base64"].as_str().unwrap();
    let audio_bytes = base64::engine::general_purpose::STANDARD
        .decode(audio_b64)
        .unwrap();
    assert_eq!(&audio_bytes[..4], b"RIFF");
    let inline_preview = execute_with_host(
        &host,
        EditorRequest::RenderPreview(
            serde_json::from_value(json!({
                "start_sec": 0.0,
                "end_sec": 0.3,
                "apply_pitch_edit": false,
                "include_audio": true
            }))
            .unwrap(),
        ),
    );
    assert_eq!(inline_preview["ok"], true, "{inline_preview}");
    assert_eq!(inline_preview["output_wav_path"], Value::Null);
    assert_eq!(
        &base64::engine::general_purpose::STANDARD
            .decode(inline_preview["audio_base64"].as_str().unwrap())
            .unwrap()[..4],
        b"RIFF"
    );
    assert!(rendered["metrics"]["peak_dbfs"].as_f64().unwrap() > -25.0);
    assert_eq!(rendered["metrics"]["clipped_samples"], 0);
    assert_eq!(rendered["metrics"]["non_finite_samples"], 0);
    let render_elapsed_ms = rendered["render_elapsed_ms"].as_f64().unwrap();
    assert!(render_elapsed_ms >= 0.0);
    eprintln!("headless MCP audio preview: {render_elapsed_ms:.2} ms");
    assert_eq!(
        rendered["metrics"]["boundary_checks"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    // Second render to existing path without overwrite=true must refuse cleanly:
    let clobber = execute_with_host(&host, EditorRequest::RenderPreview(preview_req));
    assert_eq!(clobber["ok"], false);
    assert_eq!(clobber["code"], "SAVE_FAILED");

    // Audit ledger captured the edit batch:
    let ledger_q: QueryRequest = serde_json::from_value(json!({ "kind": "ledger" })).unwrap();
    let ledger_res = execute_with_host(&host, EditorRequest::Query(ledger_q));
    assert_eq!(ledger_res["data"]["total_retained"], 1);
    assert_eq!(
        ledger_res["data"]["entries"][0]["idempotency_key"],
        "place-sine-1"
    );
}
