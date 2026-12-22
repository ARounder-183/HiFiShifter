use super::*;
use crate::mcp::host::HeadlessMcpHost;
use hifishifter_mcp::*;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;

/// Grant the user permissions a headless test needs. Tests that exercise the
/// default read-only boundary call `execute_with_host` before granting.
fn grant_permissions(host: &HeadlessMcpHost, roots: &[&std::path::Path]) {
    let file_roots = roots
        .iter()
        .map(|root| std::fs::canonicalize(root).unwrap())
        .collect();
    host.mcp_control
        .set_permissions(crate::mcp::McpPermissions {
            edit_project: true,
            control_ui: true,
            allow_overwrite: false,
            file_roots,
            ..Default::default()
        });
}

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
        let key_result = hifishifter_kernel::pitch_clip::get_clip_pitch_midi_global(clip, 5.0);
        assert!(key_result.is_none(), "cold cache starts empty");
        hifishifter_kernel::pitch_clip::clip_pitch_cache_key(clip, 5.0)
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
    grant_permissions(&host, &[]);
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
    grant_permissions(&host, &[]);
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
    grant_permissions(&host, &[root]);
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
    assert_eq!(
        audited["audit"][0]["origin"], "agent_self_report",
        "{audited}"
    );
    let library_revision = audited["library_revision"].as_str().unwrap().to_string();

    // R3: an Agent self-reported audit is recorded but never unlocks the
    // auto_draft quality gate, even with method/result fields that look valid.
    let blocked_plan: PlanSyllablesRequest = serde_json::from_value(json!({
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
    let blocked = execute_with_host(&host, EditorRequest::PlanSyllables(blocked_plan));
    assert_eq!(blocked["ok"], false, "{blocked}");
    assert_eq!(blocked["code"], "REVIEW_REQUIRED", "{blocked}");

    // The App/Producer review path is the trusted listening source: a producer
    // save writes a producer_ui audit bound to the resulting library revision.
    let producer_patch: hifishifter_mcp::voicebank::MarksPatch =
        serde_json::from_value(json!({ "review_state": "auto_draft" })).unwrap();
    let producer_outcome = hifishifter_mcp::voicebank::publish_review_update(
        &manifest_path,
        &hifishifter_mcp::voicebank::ReviewPublishRequest {
            expected_library_revision: library_revision.clone(),
            phrase_id: "line01".into(),
            actor: hifishifter_mcp::voicebank::ReviewActor::Producer,
            patch: producer_patch,
            source: None,
            audit: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(
        producer_outcome.audit[0].origin.as_deref(),
        Some("producer_ui")
    );
    let library_revision = producer_outcome.library_revision.clone();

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

    // Applied units expose a stable server-side part mapping; replace uses it
    // instead of any query array index.
    let first_parts = applied["syllable_plan_units"][0]["parts"]
        .as_array()
        .expect("parts binding");
    assert_eq!(first_parts.len(), 3);
    assert_eq!(first_parts[0]["role"], "head");
    assert_eq!(first_parts[1]["role"], "vowel");
    assert_eq!(first_parts[2]["role"], "tail");
    for (index, part) in first_parts.iter().enumerate() {
        assert_eq!(part["part_index"], index);
        assert!(part["client_id"].as_str().is_some());
        assert!(part["clip_id"].as_str().is_some());
        assert!(part["take_id"].as_str().is_some(), "{part}");
        assert!(part["source_window_sec"].is_array(), "{part}");
        assert!(part["project_window_sec"].is_array(), "{part}");
        assert!(part["fade_in_sec"].is_number(), "{part}");
        assert!(part["fade_out_sec"].is_number(), "{part}");
    }
    let old_clip_ids: Vec<String> = applied["syllable_plan_units"][0]["clip_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_str().unwrap().to_owned())
        .collect();
    let replace: PlanSyllablesRequest = serde_json::from_value(json!({
        "library_id": "demo-ja",
        "library_revision": library_revision,
        "root_track_id": lead_track,
        "expected_revision": new_revision,
        "allow_unconfirmed_auto": true,
        "replace": { "source_plan_id": plan_id, "unit_ids": ["ka"] },
        "units": [{ "unit_id": "ka", "candidate_id": candidate_id }]
    }))
    .unwrap();
    let planned_replace = execute_with_host(&host, EditorRequest::PlanSyllables(replace));
    assert_eq!(planned_replace["ok"], true, "{planned_replace}");
    assert_eq!(
        planned_replace["units"][0]["replaced_clip_ids"],
        serde_json::to_value(&old_clip_ids).unwrap()
    );
    assert_eq!(planned_replace["operations"][0]["kind"], "remove_clip");
    assert!(planned_replace["operations"]
        .as_array()
        .unwrap()
        .iter()
        .any(|operation| operation["kind"] == "import_clip"));
    let replacement_plan_id = planned_replace["plan_id"].as_str().unwrap().to_string();

    // A plan that was never applied is not a valid replace source.
    let unapplied_replace: PlanSyllablesRequest = serde_json::from_value(json!({
        "library_id": "demo-ja",
        "library_revision": library_revision,
        "root_track_id": lead_track,
        "expected_revision": new_revision,
        "allow_unconfirmed_auto": true,
        "replace": { "source_plan_id": replacement_plan_id, "unit_ids": ["ka"] },
        "units": [{ "unit_id": "ka", "candidate_id": candidate_id }]
    }))
    .unwrap();
    let refused = execute_with_host(&host, EditorRequest::PlanSyllables(unapplied_replace));
    assert_eq!(refused["ok"], false, "{refused}");
    assert_eq!(refused["code"], "PLAN_STALE", "{refused}");

    let replace_edit: EditRequest = serde_json::from_value(json!({
        "expected_revision": new_revision,
        "idempotency_key": "voicebank-replace-1",
        "operations": [{
            "kind": "apply_syllable_plan",
            "plan_id": replacement_plan_id,
            "library_revision": library_revision
        }]
    }))
    .unwrap();
    let replaced = execute_with_host(&host, EditorRequest::Edit(replace_edit));
    assert_eq!(replaced["ok"], true, "{replaced}");
    let replaced_unit = &replaced["syllable_plan_units"][0];
    assert_eq!(replaced_unit["unit_id"], "ka");
    let replaced_clip_ids: Vec<String> = replaced_unit["clip_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_str().unwrap().to_owned())
        .collect();
    assert_eq!(replaced_clip_ids.len(), old_clip_ids.len());
    assert_ne!(replaced_clip_ids, old_clip_ids);
    {
        let tl = host
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert!(old_clip_ids
            .iter()
            .all(|id| tl.clips.iter().all(|clip| &clip.id != id)));
        assert!(replaced_clip_ids
            .iter()
            .all(|id| tl.clips.iter().any(|clip| &clip.id == id)));
        assert_eq!(
            tl.clips.len(),
            replaced_clip_ids.len(),
            "replace must atomically swap the unit's clips"
        );
    }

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
    grant_permissions(&host, &[dir.path()]);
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
    assert!(rendered.get("audio_base64").is_none(), "{rendered}");
    assert_eq!(rendered["local_file"], true);
    let audio_bytes = std::fs::read(&wav_out).unwrap();
    assert_eq!(&audio_bytes[..4], b"RIFF");
    assert_eq!(rendered["bytes_written"], audio_bytes.len() as u64);
    assert_eq!(rendered["sha256"].as_str().unwrap().len(), 64);
    assert!(rendered["warnings"]
        .as_array()
        .is_some_and(|warnings| warnings
            .iter()
            .any(|w| w["code"] == "INCLUDE_AUDIO_IGNORED_LOCAL_FILES_ONLY")));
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
    assert!(
        inline_preview.get("audio_base64").is_none(),
        "{inline_preview}"
    );
    let local_preview = inline_preview["output_wav_path"].as_str().unwrap();
    assert!(
        std::path::Path::new(local_preview).is_file(),
        "{local_preview}"
    );
    assert_eq!(&std::fs::read(local_preview).unwrap()[..4], b"RIFF");
    assert!(inline_preview["manifest_path"].as_str().is_some());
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
    assert_eq!(clobber["code"], "MCP_OVERWRITE_DENIED");

    // Audit ledger captured the edit batch:
    let ledger_q: QueryRequest = serde_json::from_value(json!({ "kind": "ledger" })).unwrap();
    let ledger_res = execute_with_host(&host, EditorRequest::Query(ledger_q));
    assert_eq!(ledger_res["data"]["total_retained"], 1);
    assert_eq!(
        ledger_res["data"]["entries"][0]["idempotency_key"],
        "place-sine-1"
    );
}

#[test]
fn edit_receipts_show_requested_actual_rate_and_reject_raw157_clamp() {
    let dir = tempfile::tempdir().unwrap();
    let wav = dir.path().join("rate.wav");
    write_sine_wav(&wav, 220.0, 1.0);
    let host = HeadlessMcpHost::default();
    grant_permissions(&host, &[]);
    let ctx = execute_with_host(&host, EditorRequest::Context);
    let rev = ctx["revision"].as_str().unwrap().to_string();
    let main_track = "track_main";

    let request = |rate: f64| -> EditRequest {
        serde_json::from_value(json!({
            "expected_revision": rev,
            "idempotency_key": format!("rate-{rate}"),
            "operations": [{
                "kind": "import_clip",
                "client_id": "rate_clip",
                "track_id": main_track,
                "path": wav.to_string_lossy(),
                "start_sec": 0.0,
                "source_start_sec": 0.0,
                "length_sec": 1.0 / rate,
                "playback_rate": rate
            }]
        }))
        .unwrap()
    };

    let rejected = execute_with_host(&host, EditorRequest::Edit(request(0.075757)));
    assert_eq!(rejected["ok"], false, "{rejected}");
    assert_eq!(rejected["code"], "INVALID_ARGUMENT");
    assert_eq!(rejected["details"]["field"], "playback_rate");
    assert!(rejected["details"]["actual"].is_null());
    assert_eq!(rejected["details"]["min"], 0.1);
    assert_eq!(rejected["details"]["max"], 10.0);
    assert_eq!(rejected["details"]["reason"], "playback_rate_out_of_range");
    assert!(host.app_state.timeline.lock().unwrap().clips.is_empty());

    let accepted = execute_with_host(&host, EditorRequest::Edit(request(0.125)));
    assert_eq!(accepted["ok"], true, "{accepted}");
    assert_eq!(accepted["write_receipts"][0]["field"], "clip.playback_rate");
    assert_eq!(accepted["write_receipts"][0]["requested"], 0.125);
    assert_eq!(accepted["write_receipts"][0]["actual"], 0.125);
    assert_eq!(accepted["write_receipts"][0]["matches_request"], true);
    assert_eq!(
        accepted["write_receipts"][0]["effective_source"],
        "readback from timeline clip after applying the edit batch"
    );
    let clip_id = accepted["created_ids"]["rate_clip"].as_str().unwrap();
    assert_eq!(accepted["write_receipts"][0]["clip_id"], clip_id);
}

#[test]
fn query_projection_and_curve_contracts_are_compatible_and_actionable() {
    let dir = tempfile::tempdir().unwrap();
    let wav = dir.path().join("tone.wav");
    write_sine_wav(&wav, 330.0, 0.8);
    let host = HeadlessMcpHost::default();
    grant_permissions(&host, &[]);
    let ctx = execute_with_host(&host, EditorRequest::Context);
    let rev = ctx["revision"].as_str().unwrap().to_string();
    let main_track = "track_main";

    let edit: EditRequest = serde_json::from_value(json!({
        "expected_revision": rev,
        "idempotency_key": "query-contract-clip",
        "operations": [
            {
                "kind": "import_clip",
                "client_id": "tone",
                "track_id": main_track,
                "path": wav.to_string_lossy(),
                "start_sec": 0.0,
                "length_sec": 0.6,
                "playback_rate": 0.5
            },
            {
                "kind": "patch_clip",
                "clip_id": "tone",
                "patch": { "fade_in_sec": 0.03, "fade_out_sec": 0.04, "gain": 0.6 }
            }
        ]
    }))
    .unwrap();
    let applied = execute_with_host(&host, EditorRequest::Edit(edit));
    assert_eq!(applied["ok"], true, "{applied}");

    // Explicit opt-in still carries the legacy inline waveform and all existing fields.
    let legacy: QueryRequest =
        serde_json::from_value(json!({"kind":"clips", "include_waveform": true})).unwrap();
    let legacy = execute_with_host(&host, EditorRequest::Query(legacy));
    assert_eq!(legacy["ok"], true, "{legacy}");
    assert!(legacy["data"][0]["waveform_preview"].is_array());
    assert!(legacy["data"][0]["takes"].is_array());

    // Lightweight readback drops waveforms but keeps source window, fades, takes and gains.
    let project_fields = json!([
        "track_id",
        "source_path",
        "source_start_sec",
        "source_end_sec",
        "start_sec",
        "length_sec",
        "fade_in_sec",
        "fade_out_sec",
        "takes",
        "gain",
        "clip_gain",
        "playback_rate"
    ]);
    let light: QueryRequest = serde_json::from_value(json!({
        "kind": "clips",
        "include_waveform": false,
        "fields": project_fields
    }))
    .unwrap();
    let light = execute_with_host(&host, EditorRequest::Query(light));
    assert_eq!(light["ok"], true, "{light}");
    let clip = light["data"][0].as_object().unwrap();
    assert!(clip.contains_key("id"));
    assert_eq!(clip.len(), 13);
    assert_eq!(clip["source_start_sec"], 0.0);
    assert!(
        !clip.contains_key("played"),
        "unknown fields are never silently added"
    );
    assert!(clip["takes"]
        .as_array()
        .is_some_and(|takes| !takes.is_empty()));
    assert_eq!(clip["fade_in_sec"].as_f64().unwrap(), 0.03);
    assert!((clip["gain"].as_f64().unwrap() - 0.6).abs() < 1e-6);
    assert!(!clip.contains_key("waveform_preview"));

    let light_only: QueryRequest = serde_json::from_value(json!({
        "kind": "clips",
        "include_waveform": false
    }))
    .unwrap();
    let light_only = execute_with_host(&host, EditorRequest::Query(light_only));
    assert_eq!(light_only["ok"], true, "{light_only}");
    assert!(light_only["data"][0]["waveform_preview"].is_null());
    assert_eq!(light_only["meta"]["waveform_preview_storage"], "local_file");
    let waveform_file = light_only["data"][0]["waveform_preview_file"]
        .as_str()
        .expect("default clip query must return a local waveform SVG path");
    assert!(waveform_file.ends_with(".svg"), "{waveform_file}");
    assert!(
        std::path::Path::new(waveform_file).is_file(),
        "{waveform_file}"
    );
    let waveform_json = light_only["data"][0]["waveform_preview_json_file"]
        .as_str()
        .expect("local waveform JSON path");
    assert!(
        std::path::Path::new(waveform_json).is_file(),
        "{waveform_json}"
    );
    assert_eq!(
        light_only["data"][0]["waveform_preview_summary"]["points"],
        4096
    );
    let default_only: QueryRequest = serde_json::from_value(json!({"kind":"clips"})).unwrap();
    let default_only = execute_with_host(&host, EditorRequest::Query(default_only));
    assert_eq!(default_only["ok"], true, "{default_only}");
    assert_eq!(default_only["meta"]["include_waveform"], false);
    assert!(default_only["data"][0]["waveform_preview"].is_null());
    let legacy_chars = legacy.to_string().len();
    let light_chars = default_only.to_string().len();
    assert!(
        light_chars < legacy_chars,
        "{light_chars} !< {legacy_chars}"
    );

    let typo: QueryRequest = serde_json::from_value(json!({
        "kind": "clips",
        "fields": ["id", "source_windw"]
    }))
    .unwrap();
    let typo = execute_with_host(&host, EditorRequest::Query(typo));
    assert_eq!(typo["ok"], false);
    assert_eq!(typo["code"], "INVALID_ARGUMENT");
    assert_eq!(typo["details"]["unknown_fields"], json!(["source_windw"]));
    assert!(typo["details"]["available_fields"]
        .as_array()
        .is_some_and(|fields| fields.iter().any(|field| field == "source_start_sec")));

    // The field-report spelling now works as an alias instead of a bare INVALID_ARGUMENT.
    let alias_curve: QueryRequest = serde_json::from_value(json!({
        "kind": "curve",
        "root_track_id": main_track,
        "param": "pitch",
        "frame_count": 10
    }))
    .unwrap();
    let alias_curve = execute_with_host(&host, EditorRequest::Query(alias_curve));
    assert_eq!(alias_curve["ok"], true, "{alias_curve}");
    assert_eq!(alias_curve["data"]["track_id_alias_used"], true);
    assert_eq!(alias_curve["data"]["target_track_id"], main_track);
    assert_eq!(alias_curve["data"]["edited"], json!([]));

    // Missing both spellings is still an actionable INVALID_ARGUMENT.
    let missing_curve: QueryRequest = serde_json::from_value(json!({
        "kind": "curve",
        "param": "pitch"
    }))
    .unwrap();
    let missing_curve = execute_with_host(&host, EditorRequest::Query(missing_curve));
    assert_eq!(missing_curve["ok"], false);
    assert_eq!(missing_curve["code"], "INVALID_ARGUMENT");
    assert_eq!(
        missing_curve["details"]["missing_fields"],
        json!(["track_id"])
    );
    assert_eq!(missing_curve["details"]["example"]["kind"], "curve");

    // Compose is off on the fixture: `edited` is still present (empty), with explicit semantics.
    let curve: QueryRequest = serde_json::from_value(json!({
        "kind": "curve",
        "track_id": main_track,
        "param": "pitch",
        "start_frame": 0,
        "frame_count": 10
    }))
    .unwrap();
    let curve = execute_with_host(&host, EditorRequest::Query(curve));
    assert_eq!(curve["ok"], true, "{curve}");
    assert_eq!(curve["data"]["edited"], json!([]));
    assert!(curve["data"]["orig"].is_array());
    assert!(curve["data"]["edit"].is_array());
    assert_eq!(curve["data"]["compose_enabled"], false);
    assert_eq!(curve["data"]["empty_reason"], "compose_disabled");
    assert_eq!(curve["data"]["analysis_pending"], false);
    assert_eq!(curve["data"]["target_track_id"], main_track);

    let caps = execute_with_host(
        &host,
        EditorRequest::Capabilities(TargetRequest {
            track_id: Some(main_track.into()),
            summary: None,
        }),
    );
    assert_eq!(caps["ok"], true, "{caps}");
    assert_eq!(caps["playback_rate_range"]["min"], 0.1);
    assert_eq!(caps["playback_rate_range"]["max"], 10.0);
    assert_eq!(
        caps["query_contracts"]["curve"]["required_fields"],
        json!(["track_id", "param"])
    );
    assert_eq!(caps["query_contracts"]["curve"]["example"]["kind"], "curve");
    assert_eq!(
        caps["query_contracts"]["curve"]["always_present_response_fields"],
        json!([
            "orig",
            "edit",
            "edited",
            "analysis_pending",
            "compose_enabled",
            "empty_reason"
        ])
    );
    assert_eq!(
        caps["wait_contracts"]["pitch_analysis"]["root_track_field"],
        "root_track_id"
    );
    assert!(caps["wait_contracts"]["common"]["notes"]
        .as_str()
        .is_some_and(|notes| notes.contains("does not take expected_revision")));
}

#[test]
fn workspace_setting_drives_local_preview_files_without_server_transfer() {
    let host = HeadlessMcpHost::default();
    let dir = tempfile::tempdir().unwrap();
    grant_permissions(&host, &[dir.path()]);
    let target = dir.path().join("工作 区");
    let set: WorkspaceRequest =
        serde_json::from_value(json!({"path": target.to_string_lossy()})).unwrap();
    let status = execute_with_host(&host, EditorRequest::Workspace(set));
    assert_eq!(status["ok"], true, "{status}");
    assert_eq!(status["configured"], true);
    assert_eq!(status["local_file_only"], true);
    let canonical = std::fs::canonicalize(&target).unwrap();
    let canonical_text = crate::mcp::path_safety::path_string(&canonical);
    assert_eq!(status["path"], canonical_text.as_str());
    assert!(!status["path"].as_str().unwrap().starts_with(r"\\?\"));

    let ctx = execute_with_host(&host, EditorRequest::Context);
    assert_eq!(ctx["preview_transport"], "local_wav_files_only");
    assert_eq!(ctx["workspace"]["configured"], true);
    assert_eq!(ctx["workspace"]["path"], canonical_text.as_str());

    let preview: RenderPreviewRequest = serde_json::from_value(json!({
        "start_sec": 0.0,
        "end_sec": 0.2,
        "include_audio": true
    }))
    .unwrap();
    let rendered = execute_with_host(&host, EditorRequest::RenderPreview(preview));
    assert_eq!(rendered["ok"], true, "{rendered}");
    assert!(rendered.get("audio_base64").is_none(), "{rendered}");
    assert_eq!(rendered["local_file"], true);
    let path = rendered["output_wav_path"].as_str().unwrap();
    assert!(
        std::path::Path::new(path).starts_with(std::path::Path::new(&canonical_text)),
        "{path} must stay inside {canonical_text}"
    );
    assert!(std::path::Path::new(path).is_file());
    assert!(rendered["manifest_path"]
        .as_str()
        .is_some_and(|manifest| std::path::Path::new(manifest).is_file()));
    assert!(rendered["warnings"]
        .as_array()
        .is_some_and(|warnings| warnings
            .iter()
            .any(|warning| warning["code"] == "INCLUDE_AUDIO_IGNORED_LOCAL_FILES_ONLY")));

    let clear: WorkspaceRequest = serde_json::from_value(json!({"clear": true})).unwrap();
    let cleared = execute_with_host(&host, EditorRequest::Workspace(clear));
    assert_eq!(cleared["configured"], false);
    assert!(std::path::Path::new(path).is_file());
}

#[test]
fn beat_query_and_edit_revision_ignore_analysis_only() {
    let mut tl = hifishifter_kernel::state::TimelineState::default();
    tl.bpm = 120.;
    let (pos, q) = beat_position(&tl, 2.75);
    assert_eq!(pos["bar"], 2);
    assert_eq!(pos["beat"], 2);
    assert_eq!(pos["fraction"], 0.5);
    assert_eq!(q, 5.5);
    let id = tl.add_track(None, None, None);
    tl.ensure_params_for_root(&id);
    let fp = hifishifter_kernel::state::timeline_edit_fingerprint;
    let before = fp(&tl);
    let p = tl.params_by_root_track.get_mut(&id).unwrap();
    p.pitch_orig = vec![64.; 50];
    p.pitch_orig_key = Some("ready".into());
    p.dyn_orig = vec![0.1; 50];
    assert_eq!(fp(&tl), before);
    tl.params_by_root_track.get_mut(&id).unwrap().pitch_edit = vec![66.; 50];
    assert_ne!(fp(&tl), before);
}

#[test]
fn midi_mcp_create_query_edit_pitch_source_and_conflict_are_atomic() {
    let host = HeadlessMcpHost::default();
    grant_permissions(&host, &[]);
    let (track_id, revision) = {
        let mut tl = host
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tl.project_sec = 10.0;
        let track_id = tl.tracks[0].id.clone();
        (track_id, {
            drop(tl);
            let context = execute_with_host(&host, EditorRequest::Context);
            context["revision"].as_str().unwrap().to_owned()
        })
    };

    let create: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-create-1",
        "operations": [{
            "kind": "create_midi_clip",
            "client_id": "lead-midi",
            "track_id": track_id,
            "start_sec": 0.5,
            "length_sec": 2.0,
            "name": "Lead MIDI",
            "notes": [
                {"start_sec": 0.0, "end_sec": 0.5, "note": 60.0, "velocity": 100, "channel": 0},
                {"start_sec": 0.6, "end_sec": 1.0, "note": 64.0, "velocity": 80, "channel": 1}
            ],
            "expression": [
                {"time_sec": 0.25, "kind": {"type": "control_change", "channel": 0, "controller": 64, "value": 127}}
            ]
        }]
    }))
    .unwrap();
    let created = execute_with_host(&host, EditorRequest::Edit(create));
    assert_eq!(created["ok"], true, "{created}");
    assert_eq!(created["committed"], true, "{created}");
    let clip_id = created["created_ids"]["lead-midi"]
        .as_str()
        .expect("created clip alias")
        .to_owned();
    assert_eq!(created["midi_receipts"][0]["kind"], "create_midi_clip");
    assert_eq!(created["midi_receipts"][0]["note_count"], 2);
    assert_eq!(created["midi_receipts"][0]["expression_count"], 1);
    assert_eq!(created["midi_receipts"][0]["content_changed"], true);
    let revision = created["revision"].as_str().unwrap().to_owned();

    let query = |value: Value| -> Value {
        let request: QueryRequest = serde_json::from_value(value).unwrap();
        execute_with_host(&host, EditorRequest::Query(request))
    };
    let take = query(json!({"kind": "midi_take", "clip_id": clip_id}));
    assert_eq!(take["ok"], true, "{take}");
    assert_eq!(take["data"]["note_count"], 2);
    assert_eq!(take["data"]["expression_count"], 1);
    assert_eq!(take["data"]["name"], "Lead MIDI");
    assert_eq!(take["data"]["pitch_source"]["enabled"], false);
    let content_hash = take["data"]["content_hash"]
        .as_str()
        .expect("midi content hash")
        .to_owned();
    assert_eq!(content_hash.len(), 64);

    let page = query(json!({
        "kind": "midi_notes", "clip_id": clip_id, "offset": 1, "limit": 1
    }));
    assert_eq!(page["data"]["total"], 2);
    assert_eq!(page["data"]["returned"], 1);
    assert_eq!(page["data"]["has_more"], false);
    assert_eq!(page["data"]["notes"][0]["index"], 1);
    assert_eq!(page["data"]["notes"][0]["note"], 64.0);
    assert_eq!(page["data"]["notes"][0]["channel"], 1);
    let expression = query(json!({"kind": "midi_expression", "clip_id": clip_id}));
    assert_eq!(expression["data"]["total"], 1);
    assert_eq!(expression["data"]["events"][0]["index"], 0);
    assert_eq!(
        expression["data"]["events"][0]["kind"]["type"],
        "control_change"
    );

    let edit: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-edit-1",
        "operations": [{
            "kind": "edit_midi_take",
            "clip_id": clip_id,
            "expected_content_hash": content_hash,
            "ops": [
                {
                    "kind": "insert_notes",
                    "notes": [{"start_sec": 1.2, "end_sec": 1.4, "note": 67.0, "velocity": 90, "channel": 0}]
                },
                {
                    "kind": "update_notes",
                    "updates": [{
                        "index": 0,
                        "note": {"start_sec": 0.0, "end_sec": 0.4, "note": 61.0, "velocity": 110, "channel": 0}
                    }]
                }
            ]
        }]
    }))
    .unwrap();
    let edited = execute_with_host(&host, EditorRequest::Edit(edit));
    assert_eq!(edited["ok"], true, "{edited}");
    assert_eq!(edited["committed"], true, "{edited}");
    assert_eq!(edited["midi_receipts"][0]["note_count"], 3);
    assert_eq!(edited["midi_receipts"][0]["content_changed"], true);
    let revision = edited["revision"].as_str().unwrap().to_owned();
    let after_edit = query(json!({"kind": "midi_notes", "clip_id": clip_id, "limit": 100}));
    assert_eq!(after_edit["data"]["notes"][0]["note"], 61.0);
    assert_eq!(after_edit["data"]["notes"][0]["velocity"], 110);
    let next_hash = after_edit["data"]["content_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(next_hash, content_hash);

    let before_stale = hifishifter_kernel::state::timeline_fingerprint(
        &host
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    let stale: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-stale-1",
        "operations": [{
            "kind": "edit_midi_take",
            "clip_id": clip_id,
            "expected_content_hash": content_hash,
            "ops": [{"kind": "insert_notes", "notes": [{"start_sec": 2.0, "end_sec": 2.1, "note": 70.0, "velocity": 100, "channel": 0}]}]
        }]
    }))
    .unwrap();
    let failed = execute_with_host(&host, EditorRequest::Edit(stale));
    assert_eq!(failed["ok"], false, "{failed}");
    assert_eq!(failed["code"], "MIDI_CONTENT_CONFLICT", "{failed}");
    assert_eq!(
        hifishifter_kernel::state::timeline_fingerprint(
            &host
                .app_state
                .timeline
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        ),
        before_stale,
        "a stale content hash must not mutate the timeline"
    );

    let source: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-pitch-source-1",
        "operations": [{
            "kind": "set_midi_pitch_source",
            "clip_id": clip_id,
            "expected_content_hash": next_hash,
            "enabled": true,
            "options": {"channels": 1, "flatten": "lowest", "fill_gaps": true}
        }]
    }))
    .unwrap();
    let sourced = execute_with_host(&host, EditorRequest::Edit(source));
    assert_eq!(sourced["ok"], true, "{sourced}");
    assert_eq!(sourced["committed"], true, "{sourced}");
    let revision = sourced["revision"].as_str().unwrap().to_owned();
    assert_eq!(sourced["midi_receipts"][0]["kind"], "set_midi_pitch_source");
    assert_eq!(sourced["midi_receipts"][0]["content_hash"], next_hash);
    let sourced_take = query(json!({"kind": "midi_take", "clip_id": clip_id}));
    assert_eq!(sourced_take["data"]["pitch_source"]["enabled"], true);
    assert_eq!(
        sourced_take["data"]["pitch_source"]["options"]["channels"],
        1
    );
    assert_eq!(
        sourced_take["data"]["pitch_source"]["options"]["flatten"],
        "lowest"
    );
    assert_eq!(
        sourced_take["data"]["pitch_source"]["options"]["fill_gaps"],
        true
    );

    let keep: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-pitch-source-2",
        "operations": [{
            "kind": "set_midi_pitch_source",
            "clip_id": clip_id,
            "expected_content_hash": next_hash,
            "keep_indices": [2]
        }]
    }))
    .unwrap();
    let kept = execute_with_host(&host, EditorRequest::Edit(keep));
    assert_eq!(kept["ok"], true, "{kept}");
    let revision = kept["revision"].as_str().unwrap().to_owned();
    let kept_notes = query(json!({"kind": "midi_notes", "clip_id": clip_id}));
    assert_eq!(kept_notes["data"]["notes"][0]["muted"], true);
    assert_eq!(kept_notes["data"]["notes"][2]["muted"], false);
    assert_ne!(kept_notes["data"]["content_hash"], next_hash);

    // Clip listings are summaries only; note/CC arrays live behind the paged queries.
    let clips = query(json!({
        "kind": "clips",
        "clip_id": clip_id,
        "fields": ["midi_take_note_count", "midi_take_content_hash", "midi_pitch_source", "midi_content_kind"]
    }));
    assert_eq!(clips["data"][0]["id"], clip_id);
    assert_eq!(clips["data"][0]["midi_take_note_count"], 3);
    assert_eq!(clips["data"][0]["midi_content_kind"], "midi_take");
    assert!(clips["data"][0].get("midi_take_note_data").is_none());
    assert!(clips["data"][0].get("midi_note_data").is_none());
    assert_eq!(clips["data"][0]["midi_pitch_source"]["enabled"], true);

    let hash_before_quantize = kept_notes["data"]["content_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let quantize: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-quantize-1",
        "operations": [{
            "kind": "quantize_midi_take",
            "clip_id": clip_id,
            "expected_content_hash": hash_before_quantize,
            "grid_sec": 0.5,
            "target": "start",
            "strength": 1.0
        }]
    }))
    .unwrap();
    let quantized = execute_with_host(&host, EditorRequest::Edit(quantize));
    assert_eq!(quantized["ok"], true, "{quantized}");
    assert_eq!(quantized["committed"], true, "{quantized}");
    assert_eq!(quantized["midi_receipts"][0]["kind"], "quantize_midi_take");
    let revision = quantized["revision"].as_str().unwrap().to_owned();
    let after_quantize = query(json!({"kind": "midi_notes", "clip_id": clip_id}));
    assert_eq!(after_quantize["data"]["notes"][1]["start_sec"], 0.5);
    assert_eq!(after_quantize["data"]["notes"][2]["start_sec"], 1.0);
    let hash_after_quantize = after_quantize["data"]["content_hash"]
        .as_str()
        .unwrap()
        .to_owned();

    let transpose: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-transpose-1",
        "operations": [{
            "kind": "transpose_midi_take",
            "clip_id": clip_id,
            "expected_content_hash": hash_after_quantize,
            "semitones": 1,
            "selection": [0]
        }]
    }))
    .unwrap();
    let transposed = execute_with_host(&host, EditorRequest::Edit(transpose));
    assert_eq!(transposed["ok"], true, "{transposed}");
    let revision = transposed["revision"].as_str().unwrap().to_owned();
    let after_transpose = query(json!({"kind": "midi_notes", "clip_id": clip_id}));
    assert_eq!(after_transpose["data"]["notes"][0]["note"], 62.0);
    assert_eq!(after_transpose["data"]["notes"][1]["note"], 64.0);
    let hash_after_transpose = after_transpose["data"]["content_hash"]
        .as_str()
        .unwrap()
        .to_owned();

    let legato: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-legato-1",
        "operations": [{
            "kind": "legato_midi_take",
            "clip_id": clip_id,
            "expected_content_hash": hash_after_transpose,
            "mode": {"type": "fixed_length", "length_sec": 0.2}
        }]
    }))
    .unwrap();
    let legato = execute_with_host(&host, EditorRequest::Edit(legato));
    assert_eq!(legato["ok"], true, "{legato}");
    let after_legato = query(json!({"kind": "midi_notes", "clip_id": clip_id}));
    for note in after_legato["data"]["notes"].as_array().unwrap() {
        let start = note["start_sec"].as_f64().unwrap();
        let end = note["end_sec"].as_f64().unwrap();
        assert!((end - start - 0.2).abs() < 1e-6, "{note}");
    }

    // Invalid field values are rejected before anything is committed.
    let revision = legato["revision"].as_str().unwrap().to_owned();
    let bad_hash = after_legato["data"]["content_hash"]
        .as_str()
        .unwrap()
        .to_owned();
    let before_bad = hifishifter_kernel::state::timeline_fingerprint(
        &host
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    let bad: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-bad-velocity-1",
        "operations": [{
            "kind": "edit_midi_take",
            "clip_id": clip_id,
            "expected_content_hash": bad_hash,
            "ops": [{"kind": "insert_notes", "notes": [{
                "start_sec": 0.0, "end_sec": 0.1, "note": 60.0, "velocity": 200, "channel": 0
            }]}]
        }]
    }))
    .unwrap();
    let rejected = execute_with_host(&host, EditorRequest::Edit(bad));
    assert_eq!(rejected["ok"], false, "{rejected}");
    assert_eq!(rejected["code"], "INVALID_ARGUMENT", "{rejected}");
    assert_eq!(
        hifishifter_kernel::state::timeline_fingerprint(
            &host
                .app_state
                .timeline
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        ),
        before_bad
    );

    let missing_clip: QueryRequest = serde_json::from_value(json!({"kind": "midi_notes"})).unwrap();
    let missing = execute_with_host(&host, EditorRequest::Query(missing_clip));
    assert_eq!(missing["ok"], false, "{missing}");
    assert_eq!(missing["code"], "INVALID_ARGUMENT", "{missing}");
}

#[test]
fn midi_file_query_import_export_replace_preview_attach_and_bake_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let seed_path = dir.path().join("seed.mid");
    let exported_path = dir.path().join("exported.mid");
    let selected_path = dir.path().join("selected.mid");
    let replacement_path = dir.path().join("replacement.mid");
    let fixture = |name: &str, first_note: f32| -> hifishifter_kernel::midi_take::MidiTakeData {
        serde_json::from_value(json!({
            "name": name,
            "notes": [
                {"start_sec": 0.0, "end_sec": 0.5, "note": first_note, "velocity": 100, "channel": 0},
                {"start_sec": 0.6, "end_sec": 1.0, "note": first_note + 4.0, "velocity": 80, "channel": 1}
            ],
            "expression": [
                {"time_sec": 0.25, "kind": {"type": "control_change", "channel": 0, "controller": 64, "value": 127}}
            ],
            "length_sec": 1.2,
            "source_bpm": 120.0,
            "ticks_per_beat": 480,
            "tempo_map": [{"time_sec": 0.0, "bpm": 120.0}]
        }))
        .unwrap()
    };
    std::fs::write(
        &seed_path,
        hifishifter_kernel::midi_export::build_midi_take_bytes(&fixture("Seed", 60.0), 120.0)
            .unwrap(),
    )
    .unwrap();
    std::fs::write(
        &replacement_path,
        hifishifter_kernel::midi_export::build_midi_take_bytes(
            &fixture("Replacement", 62.0),
            120.0,
        )
        .unwrap(),
    )
    .unwrap();

    let host = HeadlessMcpHost::default();
    // An edit permission alone does not grant file access: the folder must be authorized.
    host.mcp_control
        .set_permissions(crate::mcp::McpPermissions {
            edit_project: true,
            ..Default::default()
        });
    let revision = execute_with_host(&host, EditorRequest::Context)["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let unauthorized_query: QueryRequest =
        serde_json::from_value(json!({"kind": "midi_file", "path": seed_path})).unwrap();
    let unauthorized = execute_with_host(&host, EditorRequest::Query(unauthorized_query));
    assert_eq!(unauthorized["ok"], false, "{unauthorized}");
    assert_eq!(
        unauthorized["code"], "MCP_PATH_NOT_ALLOWED",
        "{unauthorized}"
    );
    let unauthorized_import: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "midi-unauthorized-import",
        "operations": [{
            "kind": "import_midi_take", "client_id": "denied", "path": seed_path,
            "track_id": "track_main", "start_sec": 0.0, "as_pitch_source": false
        }]
    }))
    .unwrap();
    let denied = execute_with_host(&host, EditorRequest::Edit(unauthorized_import));
    assert_eq!(denied["ok"], false, "{denied}");
    assert_eq!(denied["code"], "MCP_PATH_NOT_ALLOWED", "{denied}");
    assert!(host
        .app_state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clips
        .is_empty());

    grant_permissions(&host, &[dir.path()]);
    let query = |value: Value| -> Value {
        execute_with_host(
            &host,
            EditorRequest::Query(serde_json::from_value(value).unwrap()),
        )
    };
    let summary = query(json!({"kind": "midi_file", "path": seed_path}));
    assert_eq!(summary["ok"], true, "{summary}");
    assert_eq!(summary["data"]["note_count"], 2);
    assert_eq!(summary["data"]["track_count"], 2);
    assert_eq!(summary["data"]["initial_bpm"], 120.0);
    assert_eq!(summary["data"]["has_tempo"], true);
    assert_eq!(summary["data"]["ticks_per_beat"], 480.0);
    assert_eq!(summary["data"]["duration_sec"], 1.0);
    assert_eq!(
        summary["data"]["path"],
        crate::mcp::path_safety::path_string(&std::fs::canonicalize(&seed_path).unwrap())
    );
    let track_index = summary["data"]["tracks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|track| track["note_count"] == 2)
        .expect("music track summary")["index"]
        .as_u64()
        .unwrap();

    let imported = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": summary["revision"],
                "idempotency_key": "midi-file-import-1",
                "label": "MIDI file import",
                "operations": [{
                    "kind": "import_midi_take",
                    "client_id": "seed-midi",
                    "path": seed_path,
                    "track_id": "track_main",
                    "start_sec": 0.5,
                    "track_indices": [track_index],
                    "as_pitch_source": true
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(imported["ok"], true, "{imported}");
    assert_eq!(imported["committed"], true, "{imported}");
    let clip_id = imported["created_ids"]["seed-midi"]
        .as_str()
        .expect("created clip alias")
        .to_owned();
    assert_eq!(imported["midi_receipts"][0]["kind"], "import_midi_take");
    assert_eq!(imported["midi_receipts"][0]["clip_id"], clip_id);
    assert_eq!(imported["midi_receipts"][0]["note_count"], 2);
    assert_eq!(imported["midi_receipts"][0]["expression_count"], 1);
    assert_eq!(
        imported["midi_receipts"][0]["pitch_source"]["enabled"],
        true
    );
    assert_eq!(imported["midi_receipts"][0]["preview"]["enabled"], false);
    assert_eq!(imported["midi_receipts"][0]["created_clip_ids"][0], clip_id);

    let take = query(json!({"kind": "midi_take", "clip_id": clip_id}));
    assert_eq!(take["ok"], true, "{take}");
    assert_eq!(take["data"]["note_count"], 2);
    assert_eq!(take["data"]["pitch_source"]["enabled"], true);
    let content_hash = take["data"]["content_hash"]
        .as_str()
        .expect("content hash")
        .to_owned();
    assert_eq!(content_hash.len(), 64);

    let exported = execute_with_host(
        &host,
        EditorRequest::ExportMidi(
            serde_json::from_value(json!({
                "clip_id": clip_id,
                "output_path": exported_path,
                "expected_revision": imported["revision"]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(exported["ok"], true, "{exported}");
    assert_eq!(exported["snapshot_revision"], imported["revision"]);
    assert_eq!(exported["note_count"], 2);
    assert_eq!(exported["expression_count"], 1);
    assert_eq!(
        exported["bytes_written"],
        std::fs::metadata(&exported_path).unwrap().len()
    );
    assert_eq!(exported["sha256"].as_str().unwrap().len(), 64);
    assert_eq!(
        exported["output_path"],
        crate::mcp::path_safety::path_string(&std::fs::canonicalize(&exported_path).unwrap())
    );
    assert_eq!(
        execute_with_host(&host, EditorRequest::Context)["revision"],
        imported["revision"],
        "exporting MIDI must not edit the project or undo history"
    );
    let exported_summary = query(json!({"kind": "midi_file", "path": exported_path}));
    assert_eq!(exported_summary["ok"], true, "{exported_summary}");
    assert_eq!(exported_summary["data"]["note_count"], 2);

    // Selecting global note indices writes only the selected note.
    let selected = execute_with_host(
        &host,
        EditorRequest::ExportMidi(
            serde_json::from_value(json!({
                "clip_id": clip_id,
                "note_indices": [1],
                "output_path": selected_path,
                "expected_revision": imported["revision"]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(selected["ok"], true, "{selected}");
    assert_eq!(selected["note_count"], 1);
    assert_eq!(selected["selected_note_indices"], json!([1]));
    let selected_summary = query(json!({"kind": "midi_file", "path": selected_path}));
    assert_eq!(selected_summary["data"]["note_count"], 1);

    // Existing files are never overwritten without the explicit overwrite flag.
    let overwrite_refused = execute_with_host(
        &host,
        EditorRequest::ExportMidi(
            serde_json::from_value(json!({
                "clip_id": clip_id,
                "output_path": exported_path,
                "expected_revision": imported["revision"]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(overwrite_refused["ok"], false, "{overwrite_refused}");
    assert_eq!(
        overwrite_refused["code"], "MCP_OVERWRITE_DENIED",
        "{overwrite_refused}"
    );

    // Export -> re-import round-trip keeps notes, velocities, channels, CC and tempo.
    let reimported = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": imported["revision"],
                "idempotency_key": "midi-file-reimport-1",
                "operations": [{
                    "kind": "import_midi_take",
                    "client_id": "roundtrip",
                    "path": exported_path,
                    "track_id": "track_main",
                    "start_sec": 2.0,
                    "as_pitch_source": false
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(reimported["ok"], true, "{reimported}");
    let roundtrip_clip_id = reimported["created_ids"]["roundtrip"]
        .as_str()
        .unwrap()
        .to_owned();
    let roundtrip_take = query(json!({"kind": "midi_take", "clip_id": roundtrip_clip_id}));
    assert_eq!(roundtrip_take["data"]["note_count"], 2);
    assert_eq!(roundtrip_take["data"]["expression_count"], 1);
    assert_eq!(roundtrip_take["data"]["pitch_source"]["enabled"], false);
    assert_eq!(roundtrip_take["data"]["preview"]["enabled"], true);
    assert_eq!(roundtrip_take["data"]["source_bpm"], 120.0);
    assert_eq!(roundtrip_take["data"]["ticks_per_beat"], 480);
    assert_eq!(roundtrip_take["data"]["tempo_map_count"], 1);
    let roundtrip_notes = query(json!({
        "kind": "midi_notes", "clip_id": roundtrip_clip_id, "limit": 10
    }));
    assert_eq!(roundtrip_notes["data"]["notes"][0]["note"], 60.0);
    assert_eq!(roundtrip_notes["data"]["notes"][0]["velocity"], 100);
    assert_eq!(roundtrip_notes["data"]["notes"][0]["channel"], 0);
    assert_eq!(roundtrip_notes["data"]["notes"][1]["note"], 64.0);
    assert_eq!(roundtrip_notes["data"]["notes"][1]["velocity"], 80);
    assert_eq!(roundtrip_notes["data"]["notes"][1]["channel"], 1);
    let roundtrip_expression = query(json!({
        "kind": "midi_expression", "clip_id": roundtrip_clip_id
    }));
    assert_eq!(roundtrip_expression["data"]["total"], 1);
    assert_eq!(
        roundtrip_expression["data"]["events"][0]["kind"]["type"],
        "control_change"
    );
    assert_eq!(
        roundtrip_expression["data"]["events"][0]["kind"]["controller"],
        64
    );
    assert_eq!(
        roundtrip_expression["data"]["events"][0]["kind"]["value"],
        127
    );

    // Preview settings are patch-style, affect only audition, and keep the content hash.
    let preview_edit = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": reimported["revision"],
                "idempotency_key": "midi-preview-1",
                "operations": [{
                    "kind": "set_midi_preview",
                    "clip_id": clip_id,
                    "enabled": true,
                    "gain_db": -6.0,
                    "timbre": "triangle",
                    "polyphony": 8,
                    "channels": 3
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(preview_edit["ok"], true, "{preview_edit}");
    assert_eq!(preview_edit["midi_receipts"][0]["kind"], "set_midi_preview");
    let preview = &preview_edit["midi_receipts"][0]["preview"];
    assert_eq!(preview["enabled"], true);
    assert_eq!(preview["gain_db"], -6.0);
    assert_eq!(preview["timbre"], "triangle");
    assert_eq!(preview["polyphony"], 8);
    assert_eq!(preview["channels"], 3);
    assert_eq!(
        preview_edit["midi_receipts"][0]["content_hash"],
        content_hash
    );
    assert_eq!(preview_edit["midi_receipts"][0]["content_changed"], false);

    let fingerprint = || {
        hifishifter_kernel::state::timeline_fingerprint(
            &host
                .app_state
                .timeline
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        )
    };
    let before_replace = fingerprint();
    let bad_hash = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": preview_edit["revision"],
                "idempotency_key": "midi-replace-bad-hash",
                "operations": [{
                    "kind": "replace_midi_take",
                    "clip_id": clip_id,
                    "expected_content_hash": "0".repeat(64),
                    "path": replacement_path
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(bad_hash["ok"], false, "{bad_hash}");
    assert_eq!(bad_hash["code"], "MIDI_CONTENT_CONFLICT", "{bad_hash}");
    assert_eq!(fingerprint(), before_replace);

    let stale_revision = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": imported["revision"],
                "idempotency_key": "midi-replace-stale-revision",
                "operations": [{
                    "kind": "replace_midi_take",
                    "clip_id": clip_id,
                    "expected_content_hash": content_hash,
                    "path": replacement_path
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(stale_revision["ok"], false, "{stale_revision}");
    assert_eq!(
        stale_revision["code"], "REVISION_CONFLICT",
        "{stale_revision}"
    );
    assert_eq!(fingerprint(), before_replace);

    let replaced = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": preview_edit["revision"],
                "idempotency_key": "midi-replace-1",
                "operations": [{
                    "kind": "replace_midi_take",
                    "clip_id": clip_id,
                    "expected_content_hash": content_hash,
                    "path": replacement_path,
                    "track_indices": [track_index]
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(replaced["ok"], true, "{replaced}");
    let replace_receipt = &replaced["midi_receipts"][0];
    assert_eq!(replace_receipt["kind"], "replace_midi_take");
    assert_eq!(replace_receipt["note_count"], 2);
    assert_eq!(replace_receipt["previous_content_hash"], content_hash);
    assert_ne!(replace_receipt["content_hash"], content_hash);
    assert_eq!(replace_receipt["pitch_source"]["enabled"], true);
    assert_eq!(replace_receipt["preview"]["gain_db"], -6.0);
    assert_eq!(replace_receipt["preview"]["timbre"], "triangle");
    assert_eq!(replace_receipt["preview"]["polyphony"], 8);
    assert_eq!(replace_receipt["preview"]["channels"], 3);
    let replaced_take = query(json!({"kind": "midi_take", "clip_id": clip_id}));
    assert_eq!(replaced_take["data"]["note_count"], 2);
    let replaced_notes = query(json!({"kind": "midi_notes", "clip_id": clip_id}));
    assert_eq!(replaced_notes["data"]["notes"][0]["note"], 62.0);
    assert_eq!(replaced_notes["data"]["notes"][1]["note"], 66.0);

    // Attach the MIDI take to an audio clip, then bake the derived pitch source.
    let wav_path = dir.path().join("voice.wav");
    write_sine_wav(&wav_path, 220.0, 1.0);
    let voice_import = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": replaced["revision"],
                "idempotency_key": "midi-attach-target-import",
                "operations": [{
                    "kind": "import_clip",
                    "client_id": "voice",
                    "track_id": "track_main",
                    "path": wav_path,
                    "start_sec": 0.0
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(voice_import["ok"], true, "{voice_import}");
    let voice_clip_id = voice_import["created_ids"]["voice"]
        .as_str()
        .unwrap()
        .to_owned();
    let attached = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": voice_import["revision"],
                "idempotency_key": "midi-attach-1",
                "operations": [{
                    "kind": "attach_midi_pitch_source",
                    "clip_id": voice_clip_id,
                    "source_clip_id": clip_id,
                    "options": {"channels": 3, "flatten": "lowest", "fill_gaps": true}
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(attached["ok"], true, "{attached}");
    assert_eq!(
        attached["midi_receipts"][0]["kind"],
        "attach_midi_pitch_source"
    );
    let attached_take = query(json!({"kind": "midi_take", "clip_id": voice_clip_id}));
    assert_eq!(attached_take["ok"], true, "{attached_take}");
    assert_eq!(attached_take["data"]["note_count"], 2);
    assert_eq!(attached_take["data"]["pitch_source"]["enabled"], true);
    assert_eq!(
        attached_take["data"]["pitch_source"]["options"]["channels"],
        3
    );
    assert_eq!(
        attached_take["data"]["pitch_source"]["options"]["flatten"],
        "lowest"
    );
    assert_eq!(
        attached_take["data"]["pitch_source"]["options"]["fill_gaps"],
        true
    );
    assert_eq!(attached_take["data"]["pitch_target"]["kind"], "clip");
    assert_eq!(attached_take["data"]["pitch_target"]["clip_id"], clip_id);
    assert_eq!(attached_take["data"]["preview"]["enabled"], false);

    let baked = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": attached["revision"],
                "idempotency_key": "midi-bake-1",
                "label": "Bake pitch source",
                "operations": [{
                    "kind": "bake_midi_pitch_source",
                    "source_clip_id": voice_clip_id,
                    "expected_content_hash": attached_take["data"]["content_hash"],
                    "target": "same_track",
                    "name": "Baked"
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(baked["ok"], true, "{baked}");
    let bake_receipt = &baked["midi_receipts"][0];
    assert_eq!(bake_receipt["kind"], "bake_midi_pitch_source");
    let baked_clip_id = bake_receipt["clip_id"]
        .as_str()
        .expect("baked clip id")
        .to_owned();
    assert_eq!(bake_receipt["created_clip_ids"][0], baked_clip_id);
    assert!(baked["created_clip_ids"]
        .as_array()
        .unwrap()
        .iter()
        .any(|id| id == &json!(baked_clip_id)));
    let baked_take = query(json!({"kind": "midi_take", "clip_id": baked_clip_id}));
    assert_eq!(baked_take["ok"], true, "{baked_take}");
    assert_eq!(baked_take["data"]["pitch_source"]["enabled"], true);
    assert_eq!(baked_take["data"]["name"], "Baked");
    assert!(baked_take["data"]["note_count"].as_u64().unwrap() > 0);

    // The whole bake batch is one undo step and reports its Agent source and label.
    let undo = execute_with_host(
        &host,
        EditorRequest::History(
            serde_json::from_value(json!({
                "expected_revision": baked["revision"],
                "action": "undo"
            }))
            .unwrap(),
        ),
    );
    assert_eq!(undo["ok"], true, "{undo}");
    assert_eq!(undo["undone_step"]["source"], "agent");
    assert_eq!(undo["undone_step"]["detail_label"], "Bake pitch source");
    let after_undo = query(json!({"kind": "midi_take", "clip_id": baked_clip_id}));
    assert_eq!(after_undo["ok"], false, "{after_undo}");
    assert_eq!(after_undo["code"], "CLIP_NOT_FOUND", "{after_undo}");
}

#[test]
fn midi_file_budgets_and_import_write_limits_are_enforced_before_mutation() {
    use hifishifter_kernel::midi_import::MidiNoteEvent;
    use hifishifter_kernel::midi_take::{MidiExpressionEvent, MidiExpressionKind, MidiTakeData};

    let dir = tempfile::tempdir().unwrap();
    let host = HeadlessMcpHost::default();
    grant_permissions(&host, &[dir.path()]);
    let query = |path: &std::path::Path| -> Value {
        execute_with_host(
            &host,
            EditorRequest::Query(
                serde_json::from_value(json!({"kind": "midi_file", "path": path})).unwrap(),
            ),
        )
    };
    let revision = execute_with_host(&host, EditorRequest::Context)["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    let fingerprint = || {
        hifishifter_kernel::state::timeline_fingerprint(
            &host
                .app_state
                .timeline
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        )
    };
    let baseline = fingerprint();

    let notes: Vec<MidiNoteEvent> = (0..MIDI_MAX_NOTES_PER_EDIT + 1)
        .map(|index| MidiNoteEvent {
            start_sec: index as f64 * 0.001,
            end_sec: index as f64 * 0.001 + 0.0005,
            note: 60.0,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        })
        .collect();
    let too_many_notes_path = dir.path().join("too_many_notes.mid");
    let note_data = MidiTakeData::new_midi_take(notes, 10.0, "Too many notes".to_owned());
    std::fs::write(
        &too_many_notes_path,
        hifishifter_kernel::midi_export::build_midi_take_bytes(&note_data, 120.0).unwrap(),
    )
    .unwrap();
    let note_summary = query(&too_many_notes_path);
    assert_eq!(note_summary["ok"], true, "{note_summary}");
    assert_eq!(
        note_summary["data"]["note_count"],
        MIDI_MAX_NOTES_PER_EDIT + 1
    );
    let rejected_notes = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": revision,
                "idempotency_key": "midi-import-too-many-notes",
                "operations": [{
                    "kind": "import_midi_take",
                    "client_id": "too-many-notes",
                    "path": too_many_notes_path,
                    "track_id": "track_main",
                    "start_sec": 0.0,
                    "as_pitch_source": false
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(rejected_notes["ok"], false, "{rejected_notes}");
    assert_eq!(
        rejected_notes["code"], "MCP_RESOURCE_LIMIT",
        "{rejected_notes}"
    );
    assert_eq!(rejected_notes["details"]["reason"], "midi_budget_exceeded");
    assert_eq!(rejected_notes["details"]["scope"], "notes");
    assert_eq!(rejected_notes["details"]["limit"], MIDI_MAX_NOTES_PER_EDIT);
    assert_eq!(fingerprint(), baseline);

    let too_many_events_path = dir.path().join("too_many_events.mid");
    let mut event_data = MidiTakeData::new_midi_take(
        vec![MidiNoteEvent {
            start_sec: 0.0,
            end_sec: 0.5,
            note: 60.0,
            velocity: 100,
            channel: 0,
            muted: false,
            release_velocity: 0,
        }],
        1.0,
        "Too many events".to_owned(),
    );
    event_data.expression = (0..MIDI_MAX_EXPRESSION_EVENTS_PER_EDIT + 1)
        .map(|index| MidiExpressionEvent {
            time_sec: index as f64 * 0.0001,
            kind: MidiExpressionKind::ControlChange {
                channel: 0,
                controller: 11,
                value: (index % 128) as u8,
            },
        })
        .collect();
    event_data.refresh_hash();
    std::fs::write(
        &too_many_events_path,
        hifishifter_kernel::midi_export::build_midi_take_bytes(&event_data, 120.0).unwrap(),
    )
    .unwrap();
    let event_summary = query(&too_many_events_path);
    assert_eq!(event_summary["ok"], true, "{event_summary}");
    let rejected_events = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision": revision,
                "idempotency_key": "midi-import-too-many-events",
                "operations": [{
                    "kind": "import_midi_take",
                    "client_id": "too-many-events",
                    "path": too_many_events_path,
                    "track_id": "track_main",
                    "start_sec": 0.0,
                    "as_pitch_source": false
                }]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(rejected_events["ok"], false, "{rejected_events}");
    assert_eq!(
        rejected_events["code"], "MCP_RESOURCE_LIMIT",
        "{rejected_events}"
    );
    assert_eq!(rejected_events["details"]["reason"], "midi_budget_exceeded");
    assert_eq!(rejected_events["details"]["scope"], "expression_events");
    assert_eq!(
        rejected_events["details"]["limit"],
        MIDI_MAX_EXPRESSION_EVENTS_PER_EDIT
    );
    assert_eq!(fingerprint(), baseline);

    let too_big_path = dir.path().join("too_big.mid");
    let file = std::fs::File::create(&too_big_path).unwrap();
    file.set_len(MAX_MIDI_FILE_BYTES + 1).unwrap();
    drop(file);
    let size_rejected = query(&too_big_path);
    assert_eq!(size_rejected["ok"], false, "{size_rejected}");
    assert_eq!(
        size_rejected["code"], "MCP_RESOURCE_LIMIT",
        "{size_rejected}"
    );
    assert_eq!(size_rejected["details"]["reason"], "midi_budget_exceeded");
    assert_eq!(size_rejected["details"]["scope"], "file_bytes");
    assert_eq!(size_rejected["details"]["limit"], MAX_MIDI_FILE_BYTES);
    assert_eq!(fingerprint(), baseline);
    assert!(host
        .app_state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clips
        .is_empty());
}

#[test]
fn loose_wav_plan_preview_apply_replace_and_media_guards() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("か.wav");
    let b = dir.path().join("あ.wav");
    write_sine_wav(&a, 220., 1.);
    write_sine_wav(&b, 330., 1.);
    let host = HeadlessMcpHost::default();
    grant_permissions(&host, &[dir.path()]);
    let track = host
        .app_state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .tracks[0]
        .id
        .clone();
    let context = || execute_with_host(&host, EditorRequest::Context);
    let revision = context()["revision"].clone();
    let plan = |body: Value| {
        execute_with_host(
            &host,
            EditorRequest::PlanArrangement(serde_json::from_value(body).unwrap()),
        )
    };
    let compare = |id: &Value| {
        execute_with_host(
            &host,
            EditorRequest::ComparePreview(
                serde_json::from_value(json!({
                    "start_sec":0.9,"end_sec":1.8,"workspace":{"directory":dir.path()},
                    "groups":[{"group_id":"candidate","track_ids":[track],"plan_id":id}]
                }))
                .unwrap(),
            ),
        )
    };
    let apply = |id: &Value, rev: &Value, key: &str| {
        execute_with_host(
            &host,
            EditorRequest::Edit(
                serde_json::from_value(json!({
                    "expected_revision":rev,"idempotency_key":key,
                    "operations":[{"kind":"apply_arrangement_plan","plan_id":id}]
                }))
                .unwrap(),
            ),
        )
    };
    let request = json!({"root_track_id":track,"expected_revision":revision,
        "units":[{"unit_id":"ka","normalize":{"mode":"peak","target_dbfs":-3.0},
          "fragments":[{"path":a,"source_window_sec":[0.0,0.2],"start_sec":1.0,"fade_out_sec":0.01},
            {"path":b,"source_window_sec":[0.1,0.4],"gap_sec":-0.01,"playback_rate":0.5,"fade_in_sec":0.01}]}]});
    for bad in [
        json!({"path":"relative.wav","source_window_sec":[0,0.2],"start_sec":1.0}),
        json!({"path":a,"source_window_sec":[0,1.2],"start_sec":1.0}),
        json!({"path":a,"source_window_sec":[0,0.2],"start_sec":1.0,"gap_sec":0.0}),
        json!({"path":a,"source_window_sec":[0,0.2],"start_sec":1.0,"playback_rate":0.01}),
    ] {
        let mut invalid = request.clone();
        invalid["units"][0]["fragments"][0] = bad;
        let failed = plan(invalid);
        assert_eq!(failed["ok"], false, "{failed}");
    }
    let p = plan(request.clone());
    assert_eq!(p["ok"], true, "{p}");
    assert!(p.get("library_id").is_none());
    let id = &p["plan_id"];
    let u = &p["units"][0];
    assert_eq!(u["normalization"]["scope"], "unit_parts_union");
    assert_eq!(u["parts"][0]["gain"], u["parts"][1]["gain"]);
    assert!(u["parts"][0]["gain"].as_f64().unwrap() > 1.);
    assert!((u["end_sec"].as_f64().unwrap() - 1.79).abs() < 1e-6);
    assert_eq!(u["parts"][1]["path"], json!(b));
    assert_eq!(u["overlaps"][0]["source_overlap_sec"], 0.0);
    let appended = plan(
        json!({"root_track_id":track,"expected_revision":revision,"append_from_plan_id":id,
        "units":[{"unit_id":"a","fragments":[{"path":a,"source_window_sec":[0.1,0.3],"gap_sec":0.1}]}]}),
    );
    assert_eq!(appended["ok"], true, "{appended}");
    assert!((appended["units"][1]["anchor_sec"].as_f64().unwrap() - 1.89).abs() < 1e-6);
    let preview = compare(id);
    let wrong_kind = execute_with_host(
        &host,
        EditorRequest::Edit(
            serde_json::from_value(json!({
                "expected_revision":revision, "idempotency_key":"wrong-kind",
                "operations":[{"kind":"apply_syllable_plan","library_revision":"","plan_id":id}]
            }))
            .unwrap(),
        ),
    );
    assert_eq!(wrong_kind["code"], "PLAN_STALE");
    let scope = &context()["scope_revisions"];
    let mut scoped = request.clone();
    scoped["expected_revision"] = Value::Null;
    scoped["expected_scope"] = json!({"mode":"root_track","root_track_id":track,
        "track_revision":scope["track_revisions"][&track],"tempo_revision":scope["tempo_revision"]});
    let scoped_plan = plan(scoped);
    assert_eq!(scoped_plan["ok"], true, "{scoped_plan}");
    assert_ne!(scoped_plan["plan_id"], *id);
    assert_eq!(preview["ok"], true, "{preview}");
    let wav = preview["groups"][0]["path"].as_str().unwrap();
    assert!(hound::WavReader::open(wav)
        .unwrap()
        .samples::<f32>()
        .any(|v| v.unwrap().abs() > 0.01));
    assert_eq!(context()["revision"], revision);
    write_sine_wav(&b, 440., 1.);
    assert_eq!(compare(id)["code"], "MEDIA_HASH_MISMATCH");
    assert_eq!(
        apply(id, &revision, "changed")["code"],
        "MEDIA_HASH_MISMATCH"
    );
    assert_eq!(context()["revision"], revision);
    let fresh = plan(request);
    let new_id = &fresh["plan_id"];
    assert_ne!(new_id, id);
    let result = apply(new_id, &revision, "one");
    assert_eq!(result["committed"], true, "{result}");
    let clips = &result["arrangement_plan_units"][0]["clip_ids"];
    assert_eq!(clips.as_array().unwrap().len(), 2);
    assert_eq!(result["syllable_plan_units"], json!([]));
    let parts = &result["arrangement_plan_units"][0]["parts"];
    assert_eq!(parts[1]["playback_rate"], 0.5);
    assert_eq!(parts[0]["gain"], parts[1]["gain"]);
    assert_eq!(parts[0]["fade_out_sec"], 0.01);
    assert!(parts[1]["take_id"].is_string());
    assert_eq!(apply(new_id, &revision, "one")["replayed"], true);
    let rev = &result["revision"];
    assert_eq!(apply(new_id, rev, "stale")["code"], "PLAN_STALE");
    let replacement = plan(json!({"root_track_id":track,"expected_revision":rev,
        "replace":{"source_plan_id":new_id,"unit_ids":["ka"]},
        "units":[{"unit_id":"ka","fragments":[{"path":a,"source_window_sec":[0.0,0.79]}]}]}));
    assert_eq!(replacement["ok"], true, "{replacement}");
    assert_eq!(replacement["units"][0]["replaced_clip_ids"], *clips);
    let replaced = apply(&replacement["plan_id"], rev, "two");
    assert_eq!(replaced["committed"], true, "{replaced}");
    let timeline = host
        .app_state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(timeline.clips.len(), 1);
    assert_eq!(
        replaced["arrangement_plan_units"][0]["clip_ids"][0],
        timeline.clips[0].id
    );
}

#[test]
fn arrangement_automation_and_partial_replacement_preserve_other_units() {
    let dir = tempfile::tempdir().unwrap();
    let wav = dir.path().join("continuous.wav");
    write_sine_wav(&wav, 440., 1.);
    let host = HeadlessMcpHost::default();
    grant_permissions(&host, &[]);
    let root = {
        let mut tl = host
            .app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tl.project_sec = 4.;
        tl.tracks[0].compose_enabled = true;
        tl.tracks[0].id.clone()
    };
    let context = execute_with_host(&host, EditorRequest::Context);
    let revision = &context["revision"];
    let plan = |request: Value| {
        execute_with_host(
            &host,
            EditorRequest::PlanArrangement(serde_json::from_value(request).unwrap()),
        )
    };
    let apply = |id: &Value, rev: &Value, key: &str| {
        execute_with_host(
            &host,
            EditorRequest::Edit(
                serde_json::from_value(json!({"expected_revision":rev, "idempotency_key":key,
        "operations":[{"kind":"apply_arrangement_plan","plan_id":id}]}))
                .unwrap(),
            ),
        )
    };
    let req = json!({
        "root_track_id":root,"expected_revision":revision,
        "units":[
          {"unit_id":"left","fragments":[{"path":wav,"source_window_sec":[0.0,0.4],"start_sec":0.2}],
           "pitch_contour":[{"time_sec":0.2,"value":69.0},{"time_sec":0.6,"value":69.5}],
           "expression":{"volume":[{"time_sec":0.2,"value":0.9},{"time_sec":0.6,"value":1.0}]}},
          {"unit_id":"right","fragments":[{"path":wav,"source_window_sec":[0.6,1.0],"gap_sec":0.05}]}
        ]
    });
    let mut invalid = req.clone();
    invalid["units"][0]["target_pitch_midi"] = json!(67.);
    assert_eq!(plan(invalid)["code"], "INVALID_ARGUMENT");
    // No FCPE in --no-default-features. Seed only the source analysis for the
    // fixture; projection, curve writes, edits and replacement use the real kernel.
    let source: hifishifter_kernel::state::Clip = serde_json::from_value(json!({
        "id":"source","track_id":root,"name":"source","start_sec":0.0,"length_sec":1.0,
        "source_path":wav
    }))
    .unwrap();
    use hifishifter_kernel::pitch_clip::{
        clip_pitch_cache_key, store_clip_pitch_cache, CachedClipPitch,
    };
    store_clip_pitch_cache(CachedClipPitch {
        key: clip_pitch_cache_key(&source, 5.).unwrap(),
        midi: vec![69.; 200],
        level: vec![0.25; 200],
    });
    let p = plan(req);
    assert_eq!(p["ok"], true, "{p}");
    let params: Vec<_> = p["operations"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|op| op["param"].as_str())
        .collect();
    assert_eq!(params, vec!["volume", "pitch"]);
    let applied = apply(&p["plan_id"], revision, "apply-two");
    assert_eq!(applied["committed"], true, "{applied}");
    let query_pitch =
        || {
            execute_with_host(&host,EditorRequest::Query(serde_json::from_value(json!({
        "kind":"curve","track_id":root,"param":"pitch","start_frame":50,"frame_count":40
    })).unwrap()))
        };
    let pitch = query_pitch();
    assert_eq!(pitch["data"]["edited"][20], true, "{pitch}");
    assert!(pitch["data"]["edit"][20].as_f64().unwrap() > 69.);
    let left = &applied["arrangement_plan_units"][0]["clip_ids"][0];
    let right = &applied["arrangement_plan_units"][1]["clip_ids"][0];
    let mut replace = json!({"root_track_id":root,"expected_revision":applied["revision"],
       "replace":{"source_plan_id":p["plan_id"],"unit_ids":["right"]},
       "units":[{"unit_id":"right","fragments":[{"path":wav,"source_window_sec":[0.2,0.6]}]}]});
    let replacement = plan(replace.clone());
    assert_eq!(replacement["ok"], true, "{replacement}");
    let new = apply(&replacement["plan_id"], &applied["revision"], "swap-right");
    assert_eq!(new["committed"], true, "{new}");
    assert_eq!(query_pitch()["data"]["edit"], pitch["data"]["edit"]);
    replace["expected_revision"] = new["revision"].clone();
    replace["units"][0]["end_sec"] = json!(1.9);
    assert_eq!(plan(replace)["code"], "INVALID_ARGUMENT");
    let tl = host
        .app_state
        .timeline
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    assert_eq!(tl.clips.len(), 2);
    assert!(tl.clips.iter().any(|c| left == &c.id));
    assert!(!tl.clips.iter().any(|c| right == &c.id));
}

#[test]
fn permission_switches_gate_edit_history_ui_and_review_before_side_effects() {
    let host = HeadlessMcpHost::default();
    let ctx = execute_with_host(&host, EditorRequest::Context);
    assert_eq!(ctx["permissions"]["edit_project"], false);
    assert_eq!(ctx["permissions"]["control_ui"], false);
    assert_eq!(ctx["permissions"]["allow_overwrite"], false);
    let revision = ctx["revision"].as_str().unwrap().to_string();
    let fingerprint = || {
        hifishifter_kernel::state::timeline_fingerprint(
            &host
                .app_state
                .timeline
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        )
    };
    let before = fingerprint();

    let edit = |key: &str| -> EditRequest {
        serde_json::from_value(json!({
            "expected_revision": revision,
            "idempotency_key": key,
            "operations": [{
                "kind": "patch_track",
                "track_id": "track_main",
                "patch": { "volume": 0.42 }
            }]
        }))
        .unwrap()
    };
    let denied = execute_with_host(&host, EditorRequest::Edit(edit("readonly-1")));
    assert_eq!(denied["ok"], false);
    assert_eq!(denied["code"], "MCP_READ_ONLY", "{denied}");
    assert_eq!(denied["details"]["permission"], "edit_project");
    assert_eq!(denied["details"]["retryable"], false);
    assert!(denied["details"]["next_action"]
        .as_str()
        .is_some_and(|next| next.contains("Agent MCP")));
    assert_eq!(
        fingerprint(),
        before,
        "denied edit must not touch the timeline"
    );

    let notebook: NotebookRequest = serde_json::from_value(json!({
        "action": {
            "kind": "upsert_agent_section",
            "section_id": "gate",
            "title": "Gate",
            "markdown_body": "blocked"
        }
    }))
    .unwrap();
    let denied_notebook = execute_with_host(&host, EditorRequest::Notebook(notebook.clone()));
    assert_eq!(
        denied_notebook["code"], "MCP_READ_ONLY",
        "{denied_notebook}"
    );
    assert!(host
        .app_state
        .project
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .notes_markdown
        .is_empty());

    let history: HistoryRequest =
        serde_json::from_value(json!({"expected_revision": revision, "action": "undo"})).unwrap();
    assert_eq!(
        execute_with_host(&host, EditorRequest::History(history))["code"],
        "MCP_READ_ONLY"
    );
    let settings: SettingsRequest = serde_json::from_value(json!({
        "change": {
            "action": "set_project_stretch",
            "expected_revision": revision,
            "algorithm_override": null,
            "hifigan_mel_stretch_override": null
        }
    }))
    .unwrap();
    assert_eq!(
        execute_with_host(&host, EditorRequest::Settings(settings))["code"],
        "MCP_READ_ONLY"
    );
    let review: VoicebankReviewRequest = serde_json::from_value(json!({
        "library_id": "not-loaded",
        "patch": { "review_state": "needs_review" }
    }))
    .unwrap();
    assert_eq!(
        execute_with_host(&host, EditorRequest::VoicebankReview(review))["code"],
        "MCP_READ_ONLY"
    );

    // Read-only surfaces stay available while the connection is read-only.
    let read_settings: SettingsRequest =
        serde_json::from_value(json!({"change": {"action": "read"}})).unwrap();
    assert_eq!(
        execute_with_host(&host, EditorRequest::Settings(read_settings))["ok"],
        true
    );
    let read_notebook: NotebookRequest =
        serde_json::from_value(json!({"action": {"kind": "read"}})).unwrap();
    assert_eq!(
        execute_with_host(&host, EditorRequest::Notebook(read_notebook))["ok"],
        true
    );
    let view_read: ViewRequest = serde_json::from_value(json!({})).unwrap();
    assert_eq!(
        execute_with_host(&host, EditorRequest::View(view_read))["ok"],
        true
    );

    let view_write: ViewRequest = serde_json::from_value(json!({"tool_mode": "draw"})).unwrap();
    let denied_view = execute_with_host(&host, EditorRequest::View(view_write.clone()));
    assert_eq!(
        denied_view["code"], "MCP_UI_CONTROL_DISABLED",
        "{denied_view}"
    );
    assert_eq!(denied_view["details"]["permission"], "control_ui");
    assert_eq!(
        host.last_view.lock().unwrap_or_else(|e| e.into_inner())["tool_mode"],
        "select",
        "a denied view write must not change the editor view"
    );
    let transport: TransportRequest =
        serde_json::from_value(json!({"action": "seek", "position_sec": 1.25})).unwrap();
    let denied_transport = execute_with_host(&host, EditorRequest::Transport(transport.clone()));
    assert_eq!(denied_transport["code"], "MCP_UI_CONTROL_DISABLED");
    assert_eq!(
        host.app_state
            .timeline
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .playhead_sec,
        0.0
    );

    // Enabling edit_project immediately allows writes (and still blocks UI control).
    host.mcp_control
        .set_permissions(crate::mcp::McpPermissions {
            edit_project: true,
            ..Default::default()
        });
    let applied = execute_with_host(&host, EditorRequest::Edit(edit("readonly-1")));
    assert_eq!(applied["ok"], true, "{applied}");
    assert_eq!(applied["committed"], true, "{applied}");
    let after_edit = fingerprint();
    assert_ne!(after_edit, before);
    let written = execute_with_host(&host, EditorRequest::Notebook(notebook));
    assert_eq!(written["ok"], true, "{written}");
    assert_eq!(
        execute_with_host(&host, EditorRequest::View(view_write))["code"],
        "MCP_UI_CONTROL_DISABLED"
    );

    // Revoking edit_project blocks the next write again.
    host.mcp_control
        .set_permissions(crate::mcp::McpPermissions::default());
    let next_revision = applied["revision"].as_str().unwrap().to_string();
    let second: EditRequest = serde_json::from_value(json!({
        "expected_revision": next_revision,
        "idempotency_key": "readonly-2",
        "operations": [{
            "kind": "patch_track",
            "track_id": "track_main",
            "patch": { "volume": 0.31 }
        }]
    }))
    .unwrap();
    let denied_again = execute_with_host(&host, EditorRequest::Edit(second));
    assert_eq!(denied_again["code"], "MCP_READ_ONLY", "{denied_again}");
    assert_eq!(fingerprint(), after_edit, "revoked edits must not commit");

    // Enabling control_ui allows view writes and transport, without enabling edits.
    host.mcp_control
        .set_permissions(crate::mcp::McpPermissions {
            control_ui: true,
            ..Default::default()
        });
    let view_write: ViewRequest = serde_json::from_value(json!({"tool_mode": "draw"})).unwrap();
    let allowed_view = execute_with_host(&host, EditorRequest::View(view_write));
    assert_eq!(allowed_view["ok"], true, "{allowed_view}");
    assert_eq!(allowed_view["tool_mode"], "draw");
    let allowed_transport = execute_with_host(&host, EditorRequest::Transport(transport));
    assert_eq!(allowed_transport["ok"], true, "{allowed_transport}");
    assert_eq!(allowed_transport["playhead_sec"], 1.25);
}

#[tokio::test]
async fn wait_ready_awaits_async_timer_without_blocking_worker() {
    let host = HeadlessMcpHost::default();
    let wait: WaitRequest = serde_json::from_value(json!({
        "targets": ["gui_view"],
        "timeout_ms": 60
    }))
    .unwrap();
    let started = std::time::Instant::now();
    let ticked_ms = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let ticked_ms_for_task = ticked_ms.clone();
    let (value, _) = tokio::join!(
        async { run(&host, None, EditorRequest::Wait(wait)).await.unwrap() },
        async {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
            ticked_ms_for_task.store(
                started.elapsed().as_millis() as u64,
                std::sync::atomic::Ordering::SeqCst,
            );
        }
    );
    assert_eq!(value["ok"], true, "{value}");
    assert_eq!(value["timed_out"], true, "{value}");
    assert_eq!(value["timeout_code"], "WAIT_TIMEOUT");
    let tick_ms = ticked_ms.load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        tick_ms < 45,
        "the async tick was delayed by the wait loop ({tick_ms}ms); wait must not block the runtime"
    );
    assert!(started.elapsed() >= std::time::Duration::from_millis(55));
}

#[test]
fn export_audio_supports_mp3_flac_and_rejects_format_quality_mismatches() {
    let dir = tempfile::tempdir().unwrap();
    let wav_in = dir.path().join("export-source.wav");
    write_sine_wav(&wav_in, 440.0, 0.4);

    let host = HeadlessMcpHost::default();
    grant_permissions(&host, &[dir.path()]);
    let context = execute_with_host(&host, EditorRequest::Context);
    let revision = context["revision"].as_str().unwrap().to_string();
    let edit: EditRequest = serde_json::from_value(json!({
        "expected_revision": revision,
        "idempotency_key": "export-format-import",
        "operations": [{
            "kind": "import_clip",
            "client_id": "tone",
            "track_id": "track_main",
            "path": wav_in.to_string_lossy(),
            "start_sec": 0.0,
            "length_sec": 0.4
        }]
    }))
    .unwrap();
    assert_eq!(
        execute_with_host(&host, EditorRequest::Edit(edit))["ok"],
        true
    );

    let mp3_path = dir.path().join("out.mp3");
    let mp3: ExportAudioRequest = serde_json::from_value(json!({
        "output_path": mp3_path.to_string_lossy(),
        "track_ids": ["track_main"],
        "start_sec": 0.0,
        "end_sec": 0.4,
        "sample_rate": 44100,
        "apply_pitch_edit": false,
        "format": "mp3",
        "quality": {"mp3_bitrate": {"mode": "cbr", "bitrate_kbps": 128}}
    }))
    .unwrap();
    let mp3_result = execute_with_host(&host, EditorRequest::ExportAudio(mp3));
    assert_eq!(mp3_result["ok"], true, "{mp3_result}");
    assert!(mp3_path.is_file());
    assert!(std::fs::metadata(&mp3_path).unwrap().len() > 1000);

    let flac_path = dir.path().join("out.flac");
    let flac: ExportAudioRequest = serde_json::from_value(json!({
        "output_path": flac_path.to_string_lossy(),
        "track_ids": ["track_main"],
        "start_sec": 0.0,
        "end_sec": 0.4,
        "sample_rate": 44100,
        "apply_pitch_edit": false,
        "format": "flac",
        "quality": {"bit_depth": "i24", "flac_compression_level": 4}
    }))
    .unwrap();
    let flac_result = execute_with_host(&host, EditorRequest::ExportAudio(flac));
    assert_eq!(flac_result["ok"], true, "{flac_result}");
    assert_eq!(&std::fs::read(&flac_path).unwrap()[..4], b"fLaC");

    let mismatch_path = dir.path().join("mismatch.wav");
    let mismatch: ExportAudioRequest = serde_json::from_value(json!({
        "output_path": mismatch_path.to_string_lossy(),
        "track_ids": ["track_main"],
        "start_sec": 0.0,
        "end_sec": 0.4,
        "sample_rate": 44100,
        "format": "mp3"
    }))
    .unwrap();
    let rejected = execute_with_host(&host, EditorRequest::ExportAudio(mismatch));
    assert_eq!(rejected["code"], "INVALID_ARGUMENT", "{rejected}");
    assert!(!mismatch_path.exists());

    let wrong_quality: ExportAudioRequest = serde_json::from_value(json!({
        "output_path": dir.path().join("wrong-quality.wav").to_string_lossy(),
        "track_ids": ["track_main"],
        "start_sec": 0.0,
        "end_sec": 0.4,
        "sample_rate": 44100,
        "quality": {"mp3_bitrate": {"mode": "cbr", "bitrate_kbps": 128}}
    }))
    .unwrap();
    let wrong_quality_result = execute_with_host(&host, EditorRequest::ExportAudio(wrong_quality));
    assert_eq!(
        wrong_quality_result["code"], "INVALID_ARGUMENT",
        "{wrong_quality_result}"
    );

    let bad_mp3_rate: ExportAudioRequest = serde_json::from_value(json!({
        "output_path": dir.path().join("bad-rate.mp3").to_string_lossy(),
        "track_ids": ["track_main"],
        "start_sec": 0.0,
        "end_sec": 0.4,
        "sample_rate": 96000,
        "format": "mp3"
    }))
    .unwrap();
    let bad_mp3_rate_result = execute_with_host(&host, EditorRequest::ExportAudio(bad_mp3_rate));
    assert_eq!(
        bad_mp3_rate_result["code"], "INVALID_ARGUMENT",
        "{bad_mp3_rate_result}"
    );
    assert_eq!(
        bad_mp3_rate_result["details"]["reason"],
        "mp3_unsupported_sample_rate"
    );
}

#[test]
fn hfs_project_status_is_read_only_and_mutations_require_edit_permission() {
    let host = HeadlessMcpHost::default();
    let status: ProjectRequest =
        serde_json::from_value(json!({"action": {"kind": "status"}})).unwrap();
    let read = execute_with_host(&host, EditorRequest::Project(status));
    assert_eq!(read["ok"], true, "{read}");
    assert_eq!(read["action"], "status");
    assert!(read["revision"].is_string());

    let new_project: ProjectRequest =
        serde_json::from_value(json!({"action": {"kind": "new"}})).unwrap();
    let denied = execute_with_host(&host, EditorRequest::Project(new_project));
    assert_eq!(denied["code"], "MCP_READ_ONLY", "{denied}");
    assert_eq!(denied["details"]["permission"], "edit_project");
}
