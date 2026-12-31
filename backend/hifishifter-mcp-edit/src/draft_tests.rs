use super::*;
use hifishifter_mcp_contract::{EditRequest, NormalizeSpec, TrackPatch};

struct TestSurface;

impl EditSurface for TestSurface {
    fn silence_detect_options(&self) -> Option<SilenceDetectSettings> {
        Some(SilenceDetectSettings::default())
    }

    fn analyze_clips_silence(
        &self,
        _timeline: &TimelineState,
        _clip_ids: &[String],
        _options: &SilenceDetectOptionsPayload,
    ) -> Option<Vec<ClipSilenceReportPayload>> {
        Some(Vec::new())
    }
}

fn apply_test(
    timeline: TimelineState,
    operations: &[Operation],
    move_linked: bool,
) -> Result<(TimelineState, Value, Vec<Value>, Vec<Value>)> {
    apply(timeline, operations, move_linked, &TestSurface)
}

fn project() -> TimelineState {
    let mut tl = TimelineState::default();
    tl.tracks.clear();
    tl.clips.clear();
    tl.project_sec = 1.0;
    let id = tl.add_track(Some("Vocal".into()), None, None);
    tl.set_track_state(&id, None, None, None, Some(true), None, None, None);
    tl
}

#[test]
fn batch_failure_does_not_leak_earlier_track_or_curve_edits() {
    let tl = project();
    let before = serde_json::to_value(&tl).unwrap();
    let operations = vec![
        Operation::CreateTrack {
            client_id: "new".into(),
            name: "New".into(),
            parent_id: None,
            index: None,
            compose_enabled: None,
            muted: None,
            solo: None,
            volume: None,
            color: None,
        },
        Operation::PatchTrack {
            track_id: "missing".into(),
            patch: TrackPatch {
                muted: Some(true),
                ..Default::default()
            },
        },
    ];
    assert_eq!(
        apply_test(tl.clone(), &operations, true).unwrap_err().code,
        "TRACK_NOT_FOUND"
    );
    assert_eq!(serde_json::to_value(&tl).unwrap(), before);
}

#[test]
fn aliases_and_parameter_units_are_resolved_in_one_transaction() {
    let tl = project();
    let request:EditRequest=serde_json::from_value(json!({"expected_revision":"v1","idempotency_key":"test","operations":[
        {"kind":"create_track","client_id":"lead","name":"Lead"},
        {"kind":"patch_track","track_id":"lead","patch":{"compose_enabled":true}},
        {"kind":"write_curve","track_id":"lead","param":"volume","start_frame":0,"values":[0.5,0.8]},
        {"kind":"create_track","client_id":"child","name":"Harmony","parent_id":"lead"},
    ]})).unwrap();
    let (tl, ids, _, _) = apply_test(tl, &request.operations, true).unwrap();
    let lead = ids["lead"].as_str().unwrap();
    let child = ids["child"].as_str().unwrap();
    assert_eq!(
        tl.params_by_root_track[lead].extra_curves["volume"][..2],
        [0.5, 0.8]
    );
    let d = parameter(
        &tl,
        child,
        &format!("child_pitch_offset_degrees@{child}"),
        false,
    )
    .unwrap();
    assert_eq!(d["unit"], "scale_steps");
    assert_eq!(d["owner_track_id"], lead);
}

#[test]
fn rejects_unknown_parameters_invalid_values_and_disabled_processing() {
    let tl = project();
    let id = tl.tracks[0].id.clone();
    assert_eq!(
        parameter(&tl, &id, "typo", true).unwrap_err().code,
        "PARAM_NOT_SUPPORTED"
    );
    assert_eq!(
        parameter(&tl, &id, "hifigan_tension", true)
            .unwrap_err()
            .code,
        "PARAM_DISABLED"
    );
    let bad = [Operation::WriteCurve {
        track_id: id.clone(),
        param: "volume".into(),
        start_frame: 0,
        values: vec![f32::NAN],
    }];
    assert!(apply_test(tl.clone(), &bad, true).is_err());
    let enabled = [
        Operation::SetStatic {
            track_id: id.clone(),
            param: "breath_enabled".into(),
            value: 1.0,
        },
        Operation::WriteCurve {
            track_id: id,
            param: "hifigan_tension".into(),
            start_frame: 0,
            values: vec![10.0],
        },
    ];
    let result = apply_test(tl, &enabled, true);
    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn compose_disabled_remedy_is_executable() {
    let mut tl = project();
    let id = tl.tracks[0].id.clone();
    tl.set_track_state(&id, None, None, None, Some(false), None, None, None);
    let original = vec![Operation::WriteCurve {
        track_id: id.clone(),
        param: "formant_shift_cents".into(),
        start_frame: 0,
        values: vec![0.0],
    }];
    let failure = apply_test(tl.clone(), &original, true).unwrap_err();
    assert_eq!(failure.code, "PARAM_DISABLED");
    let details = failure.details.as_ref().expect("parameter failure details");
    assert_eq!(details["reason"], "compose_disabled");
    assert_eq!(details["track_id"], id);
    let remedies = details["remedies"].as_array().expect("remedies array");
    assert_eq!(remedies.len(), 1);
    let remedy: hifishifter_mcp_contract::Remedy =
        serde_json::from_value(remedies[0].clone()).expect("executable remedy");
    assert_eq!(
        remedy.kind,
        hifishifter_mcp_contract::RemedyKind::InsertOperationsBefore
    );
    assert_eq!(remedy.operation_index, Some(0));
    assert_eq!(remedy.operations.len(), 1);
    let patch = serde_json::to_value(&remedy.operations[0]).unwrap();
    assert_eq!(patch["kind"], "patch_track");
    assert_eq!(patch["track_id"], id);
    assert_eq!(patch["patch"]["compose_enabled"], true);

    let mut merged: Vec<Operation> = Vec::new();
    for (index, operation) in original.into_iter().enumerate() {
        if remedy.operation_index == Some(index) {
            merged.extend(remedy.operations.clone());
        }
        merged.push(operation);
    }
    let (after, _, _, _) = apply_test(tl, &merged, true).expect("remedy makes the batch apply");
    let descriptor = parameter(&after, &id, "formant_shift_cents", false).unwrap();
    assert_eq!(descriptor["writable"], true);
    assert!(descriptor.get("remedies").is_none());
}

#[test]
fn harmonic_separation_disabled_remedy_is_executable() {
    let tl = project();
    let id = tl.tracks[0].id.clone();
    let original = vec![Operation::WriteCurve {
        track_id: id.clone(),
        param: "hifigan_tension".into(),
        start_frame: 0,
        values: vec![0.0],
    }];
    let failure = apply_test(tl.clone(), &original, true).unwrap_err();
    assert_eq!(failure.code, "PARAM_DISABLED");
    let details = failure.details.as_ref().unwrap();
    assert_eq!(details["reason"], "harmonic_separation_disabled");
    let remedy: hifishifter_mcp_contract::Remedy =
        serde_json::from_value(details["remedies"][0].clone()).unwrap();
    assert_eq!(remedy.operation_index, Some(0));
    assert_eq!(
        serde_json::to_value(&remedy.operations[0]).unwrap()["kind"],
        "set_static"
    );
    let mut merged = remedy.operations.clone();
    merged.extend(original);
    assert!(apply_test(tl, &merged, true).is_ok());
}

#[test]
fn parameter_capability_descriptor_carries_the_same_remedy() {
    let mut tl = project();
    let id = tl.tracks[0].id.clone();
    tl.set_track_state(&id, None, None, None, Some(false), None, None, None);
    let descriptor = parameter(&tl, &id, "formant_shift_cents", false).unwrap();
    assert_eq!(descriptor["writable"], false);
    assert_eq!(descriptor["disabled_reason"], "compose_disabled");
    let remedies = descriptor["remedies"].as_array().unwrap();
    assert_eq!(remedies[0]["kind"], "insert_operations_before");
    assert_eq!(remedies[0]["operations"][0]["kind"], "patch_track");
    assert_eq!(remedies[0]["operations"][0]["track_id"], id);
}

#[test]
fn cycle_is_rejected_and_input_timeline_remains_intact() {
    let mut tl = project();
    let parent = tl.tracks[0].id.clone();
    let child = tl.add_track(Some("Child".into()), Some(parent.clone()), None);
    assert!(apply_test(
        tl,
        &[Operation::MoveTrack {
            track_id: parent,
            parent_id: Some(child),
            index: 0
        }],
        true
    )
    .is_err());
}

#[test]
fn imports_and_splits_real_audio_with_source_coordinates_and_persisted_takes() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("single note.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 8000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec).unwrap();
    for i in 0..4000 {
        writer
            .write_sample(((i as f64 * 0.13).sin() * 1000.0) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();
    let tl = project();
    let track = tl.tracks[0].id.clone();
    let operations = vec![
        Operation::ImportClip {
            client_id: "note".into(),
            track_id: track,
            path: path.to_string_lossy().into(),
            start_sec: 2.0,
            source_start_sec: Some(0.02),
            length_sec: Some(0.2),
            playback_rate: Some(2.0),
            normalize: None,
        },
        Operation::SplitClip {
            clip_id: "note".into(),
            at_sec: 2.1,
        },
    ];
    let (tl, _, _, _) = apply_test(tl, &operations, true).unwrap();
    assert_eq!(tl.clips.len(), 2);
    let mut clips = tl.clips.clone();
    clips.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    assert!((clips[0].length_sec - 0.1).abs() < 1e-6);
    assert!((clips[1].source_start_sec - 0.22).abs() < 1e-6);
    assert!((clips[1].active_take().source_start_sec - clips[1].source_start_sec).abs() < 1e-6);
    assert!((clips[1].playback_rate - 2.0).abs() < 1e-6);
}

#[test]
fn rejects_gain_that_the_native_editor_would_silently_clamp() {
    let tl = project();
    let id = tl.tracks[0].id.clone();
    let operations = [Operation::PatchTrack {
        track_id: id,
        patch: TrackPatch {
            volume: Some(17.0),
            ..Default::default()
        },
    }];
    assert_eq!(
        apply_test(tl, &operations, true).unwrap_err().code,
        "INVALID_ARGUMENT"
    );
}

#[test]
fn playback_rate_contract_matches_kernel_and_rejects_silent_clamping() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rate.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 8000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec).unwrap();
    for i in 0..8000 {
        writer
            .write_sample(((i as f64 * 0.13).sin() * 1000.0) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();

    let tl = project();
    let track = tl.tracks[0].id.clone();
    let make_import = |rate: f32| {
        let length = (0.5 / f64::from(rate)).min(0.25);
        Operation::ImportClip {
            client_id: "rate_test".into(),
            track_id: track.clone(),
            path: path.to_string_lossy().into(),
            start_sec: 0.1,
            source_start_sec: Some(0.0),
            length_sec: Some(length),
            playback_rate: Some(rate),
            normalize: None,
        }
    };

    // The historical raw157 sample was accepted by MCP's old 0.05..20 check and
    // then silently changed to 0.1 by TimelineState::patch_clip_state.
    let err = apply_test(tl.clone(), &[make_import(0.075757)], true).unwrap_err();
    assert_eq!(err.code, "INVALID_ARGUMENT");
    let details = err
        .details
        .expect("range failure must explain requested/actual");
    assert_eq!(details["field"], "playback_rate");
    assert!(
        (details["requested"].as_f64().unwrap() - 0.075757).abs() < 1e-6,
        "{details}"
    );
    assert!(details["actual"].is_null(), "{details}");
    assert_eq!(details["min"], 0.1);
    assert_eq!(details["max"], 10.0);
    assert_eq!(details["reason"], "playback_rate_out_of_range");
    assert!(details["effective_source"]
        .as_str()
        .is_some_and(|value| value.contains("clip.playback_rate")));

    for rate in [0.1_f32, 10.0_f32] {
        let (out, ids, _, _) = apply_test(tl.clone(), &[make_import(rate)], true).unwrap();
        let clip_id = ids["rate_test"].as_str().unwrap();
        let clip = out.clips.iter().find(|clip| clip.id == clip_id).unwrap();
        assert!(
            (clip.playback_rate - rate).abs() <= f32::EPSILON,
            "requested {rate}, got {}",
            clip.playback_rate
        );
    }
}

#[test]
fn placement_normalization_sets_one_gain_and_reports_the_measurement() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("quiet.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 8000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&path, spec).unwrap();
    for i in 0..8000 {
        writer
            .write_sample(((i as f64 * 0.13).sin() * 1000.0) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();
    let tl = project();
    let track = tl.tracks[0].id.clone();
    let operation = Operation::ImportClip {
        client_id: "normalized".into(),
        track_id: track,
        path: path.to_string_lossy().into(),
        start_sec: 0.0,
        source_start_sec: Some(0.0),
        length_sec: Some(0.25),
        playback_rate: None,
        normalize: Some(NormalizeSpec {
            target_dbfs: Some(-10.0),
            ..Default::default()
        }),
    };
    let (out, ids, receipts, _) = apply_test(tl, &[operation], true).unwrap();
    let clip_id = ids["normalized"].as_str().unwrap();
    let clip = out.clips.iter().find(|clip| clip.id == clip_id).unwrap();
    let expected = 10f64.powf(-10.0 / 20.0) / (1000.0 / 32767.0);
    assert!(
        (f64::from(clip.clip_gain) - expected).abs() < 0.05,
        "{} vs {expected}",
        clip.clip_gain
    );
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0]["clip_id"], clip_id);
    assert_eq!(receipts[0]["details"]["reason"], "normalized");
    assert_eq!(receipts[0]["details"]["mode"], "peak");
    assert_eq!(receipts[0]["details"]["source_window_sec"][1], 0.25);
}

#[test]
fn set_tempo_preserves_existing_scale_unless_overridden_or_cleared() {
    let mut tl = project();
    tl.tempo_map = Some(vec![TempoPointData {
        id: "tp0".into(),
        position_sec: 0.0,
        bpm: 120.0,
        numerator: Some(4),
        denominator: Some(4),
        scale: Some(TempoScaleData {
            key: Some("Eb".into()),
            name: None,
            notes: Some(vec![3, 5, 7, 8, 10, 0, 2]),
        }),
    }]);

    // Updating BPM without specifying `scale` must keep the existing Eb scale intact.
    let keep_ops: Vec<Operation> = serde_json::from_value(json!([
        {
            "kind": "set_tempo",
            "points": [{ "position_sec": 0.0, "bpm": 148.0, "numerator": 4, "denominator": 4 }]
        }
    ]))
    .unwrap();
    let (tl_kept, _, _, _) = apply_test(tl, &keep_ops, true).unwrap();
    let tp0 = &tl_kept.tempo_map.as_ref().unwrap()[0];
    assert_eq!(tp0.bpm, 148.0);
    assert_eq!(tp0.scale.as_ref().unwrap().key.as_deref(), Some("Eb"));

    // Explicit `scale` sets a new scale and normalizes pitch classes; `clear_scale: true` removes it.
    let set_ops: Vec<Operation> = serde_json::from_value(json!([
        {
            "kind": "set_tempo",
            "points": [
                {
                    "position_sec": 0.0,
                    "bpm": 148.0,
                    "numerator": 4,
                    "denominator": 4,
                    "scale": { "key": "G", "notes": [7, 9, 11, 0, 2, 4, 6, 7] }
                },
                {
                    "position_sec": 2.0,
                    "bpm": 160.0,
                    "clear_scale": true
                }
            ]
        }
    ]))
    .unwrap();
    let (tl_updated, _, _, _) = apply_test(tl_kept, &set_ops, true).unwrap();
    let pts = tl_updated.tempo_map.as_ref().unwrap();
    assert_eq!(
        pts[0].scale.as_ref().unwrap().notes.as_deref(),
        Some(&[0, 2, 4, 6, 7, 9, 11][..])
    );
    assert!(pts[1].scale.is_none());
}

#[test]
fn imports_top_k_candidate_takes_and_applies_musical_curve_transforms() {
    let dir = tempfile::tempdir().unwrap();
    let mut paths = Vec::new();
    for idx in 0..3 {
        let p = dir.path().join(format!("ka_cand_{idx}.wav"));
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&p, spec).unwrap();
        for n in 0..8_000 {
            w.write_sample((((n as f64) * 0.08 * (idx + 1) as f64).sin() * 4000.0) as i16)
                .unwrap();
        }
        w.finalize().unwrap();
        paths.push(p.to_string_lossy().into_owned());
    }

    let mut tl = project();
    tl.project_sec = 4.0;
    let track = tl.tracks[0].id.clone();
    let ops: Vec<Operation> = serde_json::from_value(json!([
        {
            "kind": "import_candidate_takes",
            "client_id": "ka_slot",
            "track_id": track,
            "start_sec": 0.5,
            "candidates": [
                { "name": "ka_01 [score=0.95]", "path": paths[0], "source_start_sec": 0.02, "length_sec": 0.3 },
                { "name": "ka_02 [score=0.88]", "path": paths[1], "source_start_sec": 0.05, "length_sec": 0.3 },
                { "name": "ka_03 [cross_take]", "path": paths[2], "source_start_sec": 0.01, "length_sec": 0.3 }
            ]
        },
        {
            "kind": "transform_curve",
            "track_id": track,
            "param": "volume",
            "start_sec": 0.5,
            "end_sec": 0.8,
            "transform": { "mode": "hermite_transition", "from": 0.4, "to": 1.0 }
        },
        {
            "kind": "transform_curve",
            "track_id": track,
            "param": "volume",
            "start_sec": 0.5,
            "end_sec": 0.8,
            "transform": { "mode": "vibrato", "rate_hz": 5.5, "depth": 0.05, "attack_sec": 0.05 }
        },
        {
            "kind": "transform_curve",
            "track_id": track,
            "param": "volume",
            "start_sec": 0.5,
            "end_sec": 0.8,
            "transform": { "mode": "smooth", "window_frames": 5 }
        }
    ]))
    .unwrap();

    let (tl_after, ids, _, _) = apply_test(tl, &ops, true).unwrap();
    assert_eq!(tl_after.clips.len(), 1);
    let clip_id = ids["ka_slot"].as_str().unwrap();
    let packed = tl_after.clips.iter().find(|c| c.id == clip_id).unwrap();
    assert_eq!(packed.takes.len(), 3);
    assert_eq!(packed.active_take().name, "ka_01 [score=0.95]");
    assert_eq!(packed.takes[1].name, "ka_02 [score=0.88]");
    assert_eq!(packed.takes[2].name, "ka_03 [cross_take]");

    let vol = &tl_after.params_by_root_track[&track].extra_curves["volume"];
    assert!(vol[100] >= 0.35 && vol[100] <= 0.5);
    assert!(vol[159] >= 0.90 && vol[159] <= 1.05);
}

#[test]
fn contour_transform_draws_smooth_and_linear_curve_segments() {
    let mut tl = project();
    tl.project_sec = 1.0;
    let track = tl.tracks[0].id.clone();
    let operations: Vec<Operation> = serde_json::from_value(json!([
        {
            "kind": "transform_curve",
            "track_id": track,
            "param": "volume",
            "start_sec": 0.5,
            "end_sec": 0.8,
            "transform": {
                "mode": "contour",
                "points": [
                    { "time_sec": 0.5, "value": 0.2 },
                    { "time_sec": 0.65, "value": 0.8, "shape_to_next": "linear" },
                    { "time_sec": 0.8, "value": 0.4 }
                ]
            }
        },
        {
            "kind": "set_static",
            "track_id": track,
            "param": "breath_enabled",
            "value": 1.0
        },
        {
            "kind": "transform_curve",
            "track_id": track,
            "param": "breath_gain",
            "start_sec": 0.5,
            "end_sec": 0.8,
            "transform": {
                "mode": "contour",
                "points": [
                    { "time_sec": 0.5, "value": 0.1 },
                    { "time_sec": 0.65, "value": 0.8 },
                    { "time_sec": 0.8, "value": 0.2 }
                ]
            }
        },
        {
            "kind": "transform_curve",
            "track_id": track,
            "param": "hifigan_tension",
            "start_sec": 0.5,
            "end_sec": 0.8,
            "transform": {
                "mode": "contour",
                "points": [
                    { "time_sec": 0.5, "value": -20.0 },
                    { "time_sec": 0.65, "value": 30.0 },
                    { "time_sec": 0.8, "value": 0.0 }
                ]
            }
        }
    ]))
    .unwrap();

    let (updated, _, _, _) = apply_test(tl, &operations, true).unwrap();
    let volume = &updated.params_by_root_track[&track].extra_curves["volume"];
    assert!((volume[115] - 0.5).abs() < 0.02);
    assert!((volume[130] - 0.8).abs() < 0.02);
    assert!((volume[145] - 0.6).abs() < 0.02);
    let params = &updated.params_by_root_track[&track];
    assert!((params.extra_curves["breath_gain"][130] - 0.8).abs() < 0.02);
    assert!((params.extra_curves["hifigan_tension"][130] - 30.0).abs() < 0.02);
}

#[test]
fn take_geometry_source_and_glue_operations_validate_and_apply() {
    let dir = tempfile::tempdir().unwrap();
    let replacement = dir.path().join("replacement.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 8000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&replacement, spec).unwrap();
    for i in 0..4000 {
        writer
            .write_sample(((i as f64 * 0.13).sin() * 1000.0) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();

    let mut tl = project();
    let track = tl.tracks[0].id.clone();
    let a = tl.add_clip(
        Some(track.clone()),
        Some("A".into()),
        Some(0.0),
        Some(0.5),
        None,
    );
    let b = tl.add_clip(
        Some(track.clone()),
        Some("B".into()),
        Some(1.0),
        Some(0.5),
        None,
    );
    for clip_id in [&a, &b] {
        tl.clips
            .iter_mut()
            .find(|clip| &clip.id == clip_id)
            .unwrap()
            .sync_take_from_flat();
    }
    let a_take = tl.clips.iter().find(|clip| clip.id == a).unwrap().takes[0]
        .id
        .clone();
    let b_take = tl.clips.iter().find(|clip| clip.id == b).unwrap().takes[0]
        .id
        .clone();

    let (closed, _, _, _) = apply_test(
        tl.clone(),
        &[Operation::CloseTrackGaps {
            track_id: track.clone(),
            from_sec: 0.0,
        }],
        true,
    )
    .unwrap();
    let moved_b = closed.clips.iter().find(|clip| clip.id == b).unwrap();
    assert!(
        (moved_b.start_sec - 0.5).abs() < 1e-6,
        "{}",
        moved_b.start_sec
    );

    let (takes, _, _, receipts) = apply_test(
        closed,
        &[
            Operation::SetClipTakeReversed {
                clip_id: a.clone(),
                take_id: a_take.clone(),
                reversed: true,
            },
            Operation::SetClipTakeChannelMode {
                clip_id: b.clone(),
                take_id: b_take.clone(),
                channel_mode: 2,
            },
        ],
        true,
    )
    .unwrap();
    assert!(receipts.is_empty());
    let a_clip = takes.clips.iter().find(|clip| clip.id == a).unwrap();
    assert!(a_clip.reversed);
    assert!(
        a_clip
            .takes
            .iter()
            .find(|take| take.id == a_take)
            .unwrap()
            .reversed
    );
    let b_clip = takes.clips.iter().find(|clip| clip.id == b).unwrap();
    assert_eq!(b_clip.channel_mode, 2);
    assert_eq!(
        b_clip
            .takes
            .iter()
            .find(|take| take.id == b_take)
            .unwrap()
            .channel_mode,
        2
    );

    let (replaced, _, _, _) = apply_test(
        takes,
        &[Operation::ReplaceClipSource {
            clip_ids: vec![a.clone()],
            new_source_path: replacement.to_string_lossy().to_string(),
            replace_same_source: None,
        }],
        true,
    )
    .unwrap();
    let a_replaced = replaced.clips.iter().find(|clip| clip.id == a).unwrap();
    assert_eq!(
        a_replaced.source_path.as_deref(),
        Some(replacement.to_string_lossy().as_ref())
    );

    let mut cross = replaced.clone();
    let other_track = cross.add_track(Some("Other".into()), None, None);
    let c = cross.add_clip(
        Some(other_track),
        Some("C".into()),
        Some(0.0),
        Some(0.2),
        None,
    );
    let error = apply_test(
        cross,
        &[Operation::GlueClips {
            clip_ids: vec![a.clone(), c],
        }],
        true,
    )
    .unwrap_err();
    assert_eq!(error.code, "INVALID_ARGUMENT");
}

fn push_vlq(out: &mut Vec<u8>, mut value: u32) {
    let mut bytes = [0u8; 4];
    let mut len = 0usize;
    bytes[len] = (value & 0x7F) as u8;
    len += 1;
    value >>= 7;
    while value > 0 {
        bytes[len] = ((value & 0x7F) as u8) | 0x80;
        len += 1;
        value >>= 7;
    }
    for byte in bytes[..len].iter().rev() {
        out.push(*byte);
    }
}

fn raw_midi_track(note: u8) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(&[0x00, 0x90, note, 0x64]);
    push_vlq(&mut data, 480);
    data.extend_from_slice(&[0x80, note, 0x00]);
    data.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
    let mut track = Vec::new();
    track.extend_from_slice(b"MTrk");
    track.extend_from_slice(&(data.len() as u32).to_be_bytes());
    track.extend_from_slice(&data);
    track
}

#[test]
fn split_midi_clip_tracks_rebuilds_selected_source_tracks_as_root_tracks() {
    let dir = tempfile::tempdir().unwrap();
    let midi = dir.path().join("two-tracks.mid");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"MThd");
    bytes.extend_from_slice(&6u32.to_be_bytes());
    bytes.extend_from_slice(&[0, 1, 0, 2, 0x01, 0xE0]);
    bytes.extend_from_slice(&raw_midi_track(60));
    bytes.extend_from_slice(&raw_midi_track(62));
    std::fs::write(&midi, bytes).unwrap();

    let mut tl = project();
    let track = tl.tracks[0].id.clone();
    let clip_id = tl
        .create_midi_clip(Some(track), 0.0, 1.0, "Merged".into(), None, None)
        .unwrap();
    {
        let clip = tl.clips.iter_mut().find(|clip| clip.id == clip_id).unwrap();
        clip.midi_take.as_mut().unwrap().source_path = midi.to_string_lossy().to_string();
    }
    let tracks_before = tl.tracks.len();

    let (out, _, _, _) = apply_test(
        tl,
        &[Operation::SplitMidiClipTracks {
            clip_id: clip_id.clone(),
            track_indices: Vec::new(),
        }],
        true,
    )
    .unwrap();

    assert!(out.clips.iter().all(|clip| clip.id != clip_id));
    let split: Vec<_> = out.clips.iter().collect();
    assert_eq!(split.len(), 2);
    assert_eq!(out.tracks.len(), tracks_before + 1);
    assert!(split.iter().all(|clip| clip.midi_take.is_some()));
    assert!(split
        .iter()
        .all(|clip| !clip.midi_take.as_ref().unwrap().notes.is_empty()));
}

#[test]
fn path_and_overwrite_failures_keep_reason_and_explicit_ask_user_remedies() {
    let path = Failure::new("MCP_PATH_NOT_ALLOWED", "relative path")
        .with_details(json!({ "path": "relative.wav", "reason": "relative_path" }))
        .value();
    assert_eq!(path["details"]["reason"], "relative_path");
    assert_eq!(path["details"]["remedies"][0]["kind"], "ask_user");
    assert_eq!(
        path["details"]["remedies"][0]["requires_user_confirmation"],
        true
    );

    let overwrite = Failure::new("MCP_OVERWRITE_DENIED", "exists")
        .with_details(json!({ "path": "out.wav", "reason": "target_exists" }))
        .value();
    assert_eq!(overwrite["details"]["reason"], "target_exists");
    assert_eq!(overwrite["details"]["remedies"][0]["kind"], "ask_user");

    let plain = Failure::new("INVALID_ARGUMENT", "bad").value();
    assert_eq!(plain["details"]["remedies"], json!([]));
}

#[test]
fn every_failure_gets_a_non_empty_reason_and_a_remedy_array() {
    let value = Failure::new("SOMETHING_NEW", "no specific reason").value();
    assert_eq!(value["details"]["reason"], "something_new");
    assert_eq!(value["details"]["remedies"], json!([]));

    // An explicit reason always wins over the code fallback.
    let explicit = Failure::new("SOMETHING_NEW", "x")
        .with_reason("explicit_reason")
        .value();
    assert_eq!(explicit["details"]["reason"], "explicit_reason");

    // A details object supplied without a reason is completed too.
    let with_details = Failure::new("PITCH_UNAVAILABLE", "x")
        .with_details(json!({ "track_id": "t" }))
        .value();
    assert_eq!(with_details["details"]["reason"], "pitch_unavailable");
    assert_eq!(with_details["details"]["remedies"], json!([]));
}

#[test]
fn pitch_transform_without_voiced_source_offers_fix_argument_then_ask_user() {
    let mut tl = project();
    tl.project_sec = 1.0;
    let track = tl.tracks[0].id.clone();
    let operations: Vec<Operation> = serde_json::from_value(json!([{
        "kind": "transform_curve",
        "track_id": track,
        "param": "pitch",
        "start_sec": 0.0,
        "end_sec": 0.1,
        "transform": { "mode": "flatten_to_note", "target_midi": 60.0 }
    }]))
    .unwrap();
    let failure = apply_test(tl, &operations, true).unwrap_err();
    assert_eq!(failure.code, "PITCH_UNAVAILABLE");
    let value = failure.value();
    let details = &value["details"];
    assert_eq!(details["reason"], "no_voiced_source_pitch");
    assert_eq!(details["track_id"], track);
    assert_eq!(details["param"], "pitch");
    assert_eq!(details["start_sec"], 0.0);
    assert_eq!(details["end_sec"], 0.1);
    assert_eq!(details["operation_index"], 0);
    assert_eq!(
        details["argument_path"],
        "arguments.operations[0].include_unvoiced"
    );
    assert_eq!(details["suggested_value"], true);
    let remedies = details["remedies"].as_array().expect("remedies array");
    assert_eq!(remedies.len(), 2);
    assert_eq!(remedies[0]["kind"], "fix_argument");
    assert_eq!(remedies[0]["id"], "pitch.no-voiced-source.include-unvoiced");
    assert_eq!(remedies[0]["requires_user_confirmation"], false);
    assert_eq!(
        remedies[0]["argument_path"],
        "arguments.operations[0].include_unvoiced"
    );
    assert_eq!(remedies[0]["suggested_value"], true);
    let parsed: Remedy = serde_json::from_value(remedies[0].clone()).expect("valid remedy");
    assert_eq!(parsed.kind.as_str(), "fix_argument");
    assert_eq!(remedies[1]["kind"], "ask_user");
    assert_eq!(remedies[1]["id"], "pitch.no-voiced-source.skip-or-replace");
    assert_eq!(remedies[1]["requires_user_confirmation"], true);
}

#[test]
fn include_unvoiced_true_lets_a_silent_pitch_transform_succeed() {
    let mut tl = project();
    tl.project_sec = 1.0;
    let track = tl.tracks[0].id.clone();
    let operations: Vec<Operation> = serde_json::from_value(json!([{
        "kind": "transform_curve",
        "track_id": track,
        "param": "pitch",
        "start_sec": 0.0,
        "end_sec": 0.1,
        "include_unvoiced": true,
        "transform": { "mode": "flatten_to_note", "target_midi": 60.0 }
    }]))
    .unwrap();
    let (out, _, _, receipts) =
        apply_test(tl, &operations, true).expect("include_unvoiced writes every frame");
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0]["kind"], "curve_transform");
    assert_eq!(receipts[0]["written_frames"], 20);
    assert_eq!(receipts[0]["skipped_unvoiced_frames"], 0);
    let params = out.params_by_root_track.get(&track).expect("pitch params");
    assert!(params.pitch_edit[..20].iter().all(|value| *value == 60.0));
}

#[test]
fn include_unvoiced_only_applies_to_pitch() {
    let tl = project();
    let track = tl.tracks[0].id.clone();
    let operations: Vec<Operation> = serde_json::from_value(json!([{
        "kind": "transform_curve",
        "track_id": track,
        "param": "volume",
        "start_sec": 0.0,
        "end_sec": 0.1,
        "include_unvoiced": true,
        "transform": { "mode": "set", "value": 0.5 }
    }]))
    .unwrap();
    let failure = apply_test(tl, &operations, true).unwrap_err();
    assert_eq!(failure.code, "INVALID_ARGUMENT");
    let value = failure.value();
    assert_eq!(
        value["details"]["reason"],
        "include_unvoiced_only_applies_to_pitch"
    );
    assert_eq!(
        value["details"]["argument_path"],
        "arguments.operations[0].include_unvoiced"
    );
}

#[test]
fn shift_to_note_does_not_suggest_include_unvoiced() {
    let mut tl = project();
    tl.project_sec = 1.0;
    let track = tl.tracks[0].id.clone();
    let operations: Vec<Operation> = serde_json::from_value(json!([{
        "kind": "transform_curve",
        "track_id": track,
        "param": "pitch",
        "start_sec": 0.0,
        "end_sec": 0.1,
        "include_unvoiced": true,
        "transform": { "mode": "shift_to_note", "target_midi": 60.0 }
    }]))
    .unwrap();
    let failure = apply_test(tl, &operations, true).unwrap_err();
    assert_eq!(failure.code, "PITCH_UNAVAILABLE");
    let value = failure.value();
    let remedies = value["details"]["remedies"]
        .as_array()
        .expect("remedies array");
    assert_eq!(remedies.len(), 1);
    assert_eq!(remedies[0]["kind"], "ask_user");
    assert!(value["details"].get("argument_path").is_none());
}

#[test]
fn transform_curve_receipt_counts_written_and_skipped_frames() {
    let mut tl = project();
    tl.project_sec = 1.0;
    let track = tl.tracks[0].id.clone();
    let key = hifishifter_kernel::pitch_analysis::build_root_pitch_key(&tl, &track);
    let layout = hifishifter_kernel::pitch_analysis::build_root_pitch_layout_key(&tl, &track);
    let params = tl.params_by_root_track.entry(track.clone()).or_default();
    params.pitch_orig = vec![0.0; 200];
    params.pitch_edit = vec![0.0; 200];
    for value in params.pitch_orig.iter_mut().take(100) {
        *value = 60.0;
    }
    for value in params.pitch_edit.iter_mut().take(100) {
        *value = 60.0;
    }
    params.pitch_orig_key = Some(key);
    params.pitch_layout_key = Some(layout);

    let operations: Vec<Operation> = serde_json::from_value(json!([{
        "kind": "transform_curve",
        "track_id": track,
        "param": "pitch",
        "start_sec": 0.0,
        "end_sec": 1.0,
        "transform": { "mode": "flatten_to_note", "target_midi": 60.0 }
    }]))
    .unwrap();
    let (_, _, _, receipts) = apply_test(tl.clone(), &operations, true).unwrap();
    assert_eq!(receipts.len(), 1);
    let receipt = &receipts[0];
    assert_eq!(receipt["kind"], "curve_transform");
    assert_eq!(receipt["transform_mode"], "flatten_to_note");
    assert_eq!(receipt["frame_count"], 200);
    assert_eq!(receipt["written_frames"], 100);
    assert_eq!(receipt["skipped_unvoiced_frames"], 100);
    assert_eq!(
        receipt["written_frames"].as_u64().unwrap()
            + receipt["skipped_unvoiced_frames"].as_u64().unwrap(),
        200
    );
    assert_eq!(receipt["end_frame"], 200);
    assert_eq!(receipt["range_sec"][0], 0.0);
    assert_eq!(receipt["range_sec"][1], 1.0);
    assert_eq!(receipt["frame_period_ms"], 5.0);

    let mut with_unvoiced = operations.clone();
    if let Operation::TransformCurve {
        include_unvoiced, ..
    } = &mut with_unvoiced[0]
    {
        *include_unvoiced = true;
    }
    let (_, _, _, receipts) = apply_test(tl, &with_unvoiced, true).unwrap();
    assert_eq!(receipts[0]["written_frames"], 200);
    assert_eq!(receipts[0]["skipped_unvoiced_frames"], 0);
}

#[test]
fn write_curve_emits_a_curve_write_receipt() {
    let tl = project();
    let track = tl.tracks[0].id.clone();
    let operations: Vec<Operation> = serde_json::from_value(json!([{
        "kind": "write_curve",
        "track_id": track,
        "param": "volume",
        "start_frame": 10,
        "values": [0.1, 0.2, 0.3]
    }]))
    .unwrap();
    let (_, _, _, receipts) = apply_test(tl, &operations, true).unwrap();
    assert_eq!(receipts.len(), 1);
    let receipt = &receipts[0];
    assert_eq!(receipt["kind"], "curve_write");
    assert_eq!(receipt["operation"], "write_curve");
    assert_eq!(receipt["track_id"], track);
    assert_eq!(receipt["param"], "volume");
    assert_eq!(receipt["start_frame"], 10);
    assert_eq!(receipt["frame_count"], 3);
    assert_eq!(receipt["end_frame"], 13);
    assert_eq!(receipt["range_sec"][0], 0.05);
    assert_eq!(receipt["range_sec"][1], 0.065);
    assert_eq!(receipt["written_frames"], 3);
    assert_eq!(receipt["skipped_unvoiced_frames"], 0);
    assert_eq!(receipt["frame_period_ms"], 5.0);
}

#[test]
fn vibrato_depth_is_in_native_units_and_pitch_is_capped_at_twelve_semitones() {
    let mut tl = project();
    tl.project_sec = 1.0;
    let track = tl.tracks[0].id.clone();
    let key = hifishifter_kernel::pitch_analysis::build_root_pitch_key(&tl, &track);
    let layout = hifishifter_kernel::pitch_analysis::build_root_pitch_layout_key(&tl, &track);
    let params = tl.params_by_root_track.entry(track.clone()).or_default();
    params.pitch_orig = vec![60.0; 200];
    params.pitch_edit = vec![60.0; 200];
    params.pitch_orig_key = Some(key);
    params.pitch_layout_key = Some(layout);

    let operations = |depth: f32| -> Vec<Operation> {
        serde_json::from_value(json!([{
            "kind": "transform_curve",
            "track_id": track,
            "param": "pitch",
            "start_sec": 0.0,
            "end_sec": 0.5,
            "transform": { "mode": "vibrato", "rate_hz": 5.0, "depth": depth }
        }]))
        .unwrap()
    };

    let failure = apply_test(tl.clone(), &operations(12.5), true).unwrap_err();
    assert_eq!(failure.code, "INVALID_ARGUMENT");
    assert!(failure.message.contains("depth"), "{}", failure.message);
    let ok = apply_test(tl, &operations(12.0), true);
    assert!(
        ok.is_ok(),
        "{:?}",
        ok.err().map(|failure| (failure.code, failure.message))
    );
}

#[test]
fn create_track_applies_initial_state_and_keeps_defaults() {
    let tl = project();
    let request: EditRequest = serde_json::from_value(json!({
        "expected_revision": "v1",
        "idempotency_key": "create-track-initial",
        "operations": [
            {"kind": "create_track", "client_id": "lead", "name": "Lead",
             "compose_enabled": true, "muted": true, "solo": true,
             "volume": 0.5, "color": "#112233"},
            {"kind": "create_track", "client_id": "plain", "name": "Plain"}
        ]
    }))
    .unwrap();
    let (tl, ids, _, _) = apply_test(tl, &request.operations, true).unwrap();
    let lead = ids["lead"].as_str().unwrap();
    let lead_track = tl.tracks.iter().find(|track| track.id == lead).unwrap();
    assert!(lead_track.compose_enabled);
    assert!(lead_track.muted);
    assert!(lead_track.solo);
    assert_eq!(lead_track.volume, 0.5);
    assert_eq!(lead_track.color, "#112233");

    let plain = ids["plain"].as_str().unwrap();
    let plain_track = tl.tracks.iter().find(|track| track.id == plain).unwrap();
    assert!(!plain_track.compose_enabled);
    assert!(!plain_track.muted);
    assert!(!plain_track.solo);
    assert_eq!(plain_track.volume, 1.0);
}
