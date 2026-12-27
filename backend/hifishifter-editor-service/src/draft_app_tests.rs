//! App-only `EditSurface` hooks: the fake-stereo scan needs the App channel policy
//! and stereo detector, so its regression test lives here rather than in the
//! shared `hifishifter-mcp-edit` crate.

use super::*;
use crate::document::DocumentRuntime;
use crate::state::TimelineState;
use hifishifter_mcp::Operation;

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
fn fake_stereo_scan_defaults_to_dry_run_and_only_applies_when_requested() {
    let dir = tempfile::tempdir().unwrap();
    let wav = dir.path().join("fake-stereo.wav");
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: 44_100,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(&wav, spec).unwrap();
    for i in 0..44_100 {
        let value = (i as f32 * 0.01).sin() * 0.4;
        writer.write_sample(value).unwrap();
        writer.write_sample(value).unwrap();
    }
    writer.finalize().unwrap();

    let mut tl = project();
    let track = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(
        Some(track),
        Some("fake".into()),
        Some(0.0),
        Some(1.0),
        Some(wav.to_string_lossy().to_string()),
    );
    {
        let clip = tl.clips.iter_mut().find(|clip| clip.id == clip_id).unwrap();
        clip.sync_take_from_flat();
        clip.takes[0].channel_mode = 0;
        clip.takes[0].channel_decision = None;
        hifishifter_kernel::state::TimelineState::populate_clip_file_metadata(clip);
    }

    let state = DocumentRuntime::default();
    let (dry, _, _, receipts) = apply(
        tl.clone(),
        &[Operation::ScanFakeStereo {
            clip_ids: Some(vec![clip_id.clone()]),
            dry_run: None,
        }],
        true,
        &state,
    )
    .unwrap();
    assert_eq!(receipts[0]["kind"], "scan_fake_stereo");
    assert_eq!(receipts[0]["dry_run"], true);
    assert_eq!(
        dry.clips
            .iter()
            .find(|clip| clip.id == clip_id)
            .unwrap()
            .takes[0]
            .channel_mode,
        0
    );

    let (applied, _, _, receipts) = apply(
        tl,
        &[Operation::ScanFakeStereo {
            clip_ids: Some(vec![clip_id.clone()]),
            dry_run: Some(false),
        }],
        true,
        &state,
    )
    .unwrap();
    assert_eq!(receipts[0]["dry_run"], false);
    assert_eq!(
        applied
            .clips
            .iter()
            .find(|clip| clip.id == clip_id)
            .unwrap()
            .takes[0]
            .channel_mode,
        2
    );
}

#[test]
fn remove_clip_silence_blocks_when_a_clip_report_fails() {
    let state = DocumentRuntime::default();
    let mut tl = project();
    let track = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(
        Some(track),
        Some("empty".into()),
        Some(0.0),
        Some(1.0),
        None,
    );
    let failure = apply(
        tl,
        &[Operation::RemoveClipSilence {
            clip_ids: vec![clip_id],
            options: Default::default(),
        }],
        true,
        &state,
    )
    .unwrap_err();
    assert_eq!(failure.code, "PREFLIGHT_BLOCKED");
    let details = failure.details.as_ref().unwrap();
    assert_eq!(details["reason"], "no_audio_source");
    assert_eq!(details["reports_ok"], 0);
    assert_eq!(details["reports_failed"], 1);
    assert_eq!(details["effective_options"]["method"], "rms");
}

#[test]
fn remove_clip_silence_note_blocks_requires_generated_blocks() {
    let dir = tempfile::tempdir().unwrap();
    let wav = dir.path().join("tone.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 44_100,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&wav, spec).unwrap();
    for i in 0..44_100u32 {
        let value = (i as f32 * 0.05).sin() * 0.3;
        writer
            .write_sample((value * i16::MAX as f32) as i16)
            .unwrap();
    }
    writer.finalize().unwrap();

    let state = DocumentRuntime::default();
    let mut tl = project();
    let track = tl.tracks[0].id.clone();
    let clip_id = tl.add_clip(
        Some(track),
        Some("tone".into()),
        Some(0.0),
        Some(1.0),
        Some(wav.to_string_lossy().to_string()),
    );
    tl.clips
        .iter_mut()
        .find(|clip| clip.id == clip_id)
        .unwrap()
        .sync_take_from_flat();
    let failure = apply(
        tl,
        &[Operation::RemoveClipSilence {
            clip_ids: vec![clip_id],
            options: hifishifter_mcp::SilenceRemovalOptionsSpec {
                method: Some("note_blocks".to_string()),
                ..Default::default()
            },
        }],
        true,
        &state,
    )
    .unwrap_err();
    assert_eq!(failure.code, "PREFLIGHT_BLOCKED");
    let details = failure.details.as_ref().unwrap();
    assert!(details["reason"]
        .as_str()
        .unwrap()
        .starts_with("note_blocks"));
    assert!(details["remedies"]
        .as_array()
        .unwrap()
        .iter()
        .any(|remedy| remedy["id"] == "silence.note-blocks.use-rms"));
}
