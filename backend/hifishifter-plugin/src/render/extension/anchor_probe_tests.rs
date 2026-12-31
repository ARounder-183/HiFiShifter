//! Tape-index alignment integration tests.
//!
//! These tests exercise the production path: a block is looked up in the
//! exhaustive tape index, candidates are tracked, and only a unique set locks.
//! The host hint is never a candidate source in the pinned domain.

use super::*;
use hifishifter_capture::project_map::{
    AnchorPolicy, AnchorPositionDomain, AnchorSource, ProjectMapSegment,
};
use hifishifter_capture::tape_index::{ProbeBlock, TapeSamples};

const RATE: i64 = 48_000;
const BLOCK: usize = 960;

struct TestTape {
    origin: i64,
    left: Vec<f32>,
}

impl TapeSamples for TestTape {
    fn origin(&self) -> i64 {
        self.origin
    }
    fn left(&self) -> &[f32] {
        &self.left
    }
    fn right(&self) -> &[f32] {
        &[]
    }
    fn covered(&self) -> &[std::ops::Range<i64>] {
        &[]
    }
}

fn noise(frames: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..frames)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1_u64 << 24) as f32) - 0.5
        })
        .collect()
}

fn fixture_at(left: Vec<f32>, project_start: i64) -> (Arc<ExtensionOwner>, Vec<f32>) {
    let owner = Arc::new(ExtensionOwner::default());
    let tape = TestTape {
        origin: project_start,
        left,
    };
    let samples = tape.left.clone();
    owner.capture().publish_project_map_for_test(
        3,
        &[ProjectMapSegment {
            tape_start: 0,
            tape_end: samples.len() as i64,
            project_start,
            take: 1,
        }],
    );
    owner.capture().publish_tape_probe(Arc::new(tape));
    (owner, samples)
}

fn fixture() -> (Arc<ExtensionOwner>, Vec<f32>) {
    fixture_at(noise(4 * RATE as usize, 23), 16 * RATE)
}

fn project(owner: &ExtensionOwner, tape_frame: i64, hint: i64, block: &[f32]) -> i64 {
    let block = ProbeBlock {
        left: block,
        right: &[],
        frames_before: tape_frame,
    };
    owner.project_position_for_stream_probed(
        ProcessStream::Realtime,
        tape_frame,
        hint,
        hint,
        Some(block),
    )
}

fn anchor_source(owner: &ExtensionOwner) -> Option<AnchorSource> {
    AnchorSource::from_code(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_source
            .load(Ordering::Acquire),
    )
}

fn anchor_zero(owner: &ExtensionOwner) -> i64 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_project_zero
        .load(Ordering::Acquire)
}

fn absence(owner: &ExtensionOwner) -> AnchorAbsence {
    AnchorAbsence::from_code(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_absent
            .load(Ordering::Acquire),
    )
}

fn confirm_latency(owner: &ExtensionOwner) -> i64 {
    owner.streams[ProcessStream::Realtime.index()]
        .alignment_lock_latency_frames
        .load(Ordering::Acquire)
}

#[test]
fn a_preview_starting_before_the_clip_anchors_inside_the_preroll() {
    let (owner, samples) = fixture();
    let clip_start = 16 * RATE;
    let preview_start = clip_start - 6_000;
    let block = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 6_000, preview_start, &block), clip_start);
    assert_eq!(anchor_zero(&owner), preview_start);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(confirm_latency(&owner), 0);
}

#[test]
fn a_preview_starting_after_the_clip_stays_passthrough() {
    let (owner, _samples) = fixture();
    let block = noise(BLOCK, 9);
    assert_eq!(
        project(&owner, 0, 16 * RATE + 2 * RATE, &block),
        NO_POSITION
    );
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
}

#[test]
fn a_preview_starting_inside_the_clip_anchors_on_the_first_block() {
    let (owner, samples) = fixture();
    let start = 2_983usize;
    let hint = 16 * RATE + start as i64;
    let block = samples[start..start + BLOCK].to_vec();
    assert_eq!(project(&owner, 0, hint, &block), hint);
    assert_eq!(anchor_zero(&owner), hint);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(confirm_latency(&owner), 0);
}

#[test]
fn a_render_with_a_stale_hint_anchors_at_the_first_captured_block() {
    let (owner, samples) = fixture();
    let clip_start = 16 * RATE;
    let offset = 384usize;
    let frames_before = clip_start - 5 * RATE + offset as i64;
    let block = samples[offset..offset + BLOCK].to_vec();
    assert_eq!(
        project(&owner, frames_before, 0, &block),
        clip_start + offset as i64
    );
    assert_eq!(anchor_zero(&owner), 5 * RATE);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
}

#[test]
fn the_same_render_range_with_a_good_hint_and_a_bad_hint_agree() {
    let clip_start = 16 * RATE;
    let offset = 384usize;
    let frames_before = clip_start - 5 * RATE + offset as i64;
    let (bad_owner, samples) = fixture();
    let block = samples[offset..offset + BLOCK].to_vec();
    let bad = project(&bad_owner, frames_before, 0, &block);
    let (good_owner, _samples) = fixture();
    let good = project(&good_owner, frames_before, 5 * RATE, &block);
    assert_eq!(bad, clip_start + offset as i64);
    assert_eq!(good, clip_start + offset as i64);
    assert_eq!(anchor_zero(&bad_owner), anchor_zero(&good_owner));
}

#[test]
fn a_boundary_in_the_last_511_samples_no_longer_loses_the_anchor() {
    let (owner, samples) = fixture();
    let clip_start = 16 * RATE;
    let prefix = 560usize;
    let mut straddling = noise(prefix, 5);
    straddling.extend_from_slice(&samples[0..BLOCK - prefix]);
    assert_eq!(
        project(&owner, clip_start - prefix as i64, 0, &straddling),
        NO_POSITION
    );
    assert_eq!(anchor_source(&owner), None);
    let next = samples[BLOCK - prefix..BLOCK - prefix + BLOCK].to_vec();
    assert_eq!(
        project(&owner, clip_start + (BLOCK - prefix) as i64, 0, &next),
        clip_start + (BLOCK - prefix) as i64
    );
    assert_eq!(anchor_zero(&owner), 0);
}

#[test]
fn the_5_865_second_repeat_is_ambiguous_until_a_unique_block() {
    let mut left = noise(4 * RATE as usize, 31);
    let repeat_start = 24_000usize;
    let other_start = 96_000usize;
    let repeated = left[repeat_start..repeat_start + BLOCK].to_vec();
    left[other_start..other_start + BLOCK].copy_from_slice(&repeated);
    let (owner, samples) = fixture_at(left, 16 * RATE);
    let first = samples[repeat_start..repeat_start + BLOCK].to_vec();
    assert_eq!(project(&owner, 0, 0, &first), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    let second = samples[repeat_start + BLOCK..repeat_start + 2 * BLOCK].to_vec();
    assert_eq!(
        project(&owner, BLOCK as i64, 0, &second),
        16 * RATE + repeat_start as i64 + BLOCK as i64
    );
    assert_eq!(anchor_zero(&owner), 16 * RATE + repeat_start as i64);
}

#[test]
fn a_forced_playhead_policy_is_unchanged() {
    let (owner, _samples) = fixture();
    let hint = 17 * RATE;
    let outcome = owner.capture().feed_anchor_alignment_probe(
        hint,
        AnchorPolicy::Playhead,
        None,
        AnchorPositionDomain::Pinned,
        &[],
    );
    let anchor = outcome.anchor.expect("forced Playhead must anchor");
    assert_eq!(anchor.source, AnchorSource::Playhead);
    assert_eq!(anchor.project(0), Some(hint));
}

#[test]
fn a_pinned_auto_feed_never_emits_playhead() {
    let (owner, _samples) = fixture();
    let hint = 17 * RATE;
    let block = noise(BLOCK, 15);
    assert_eq!(project(&owner, 0, hint, &block), NO_POSITION);
    assert_ne!(anchor_source(&owner), Some(AnchorSource::Playhead));
    assert_eq!(anchor_source(&owner), None);
}

#[test]
fn a_covered_block_that_contradicts_a_locked_anchor_clears_it() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, 0, &first), 16 * RATE);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    let contradictory = noise(BLOCK, 1234);
    assert_eq!(
        project(&owner, BLOCK as i64, 0, &contradictory),
        NO_POSITION
    );
    assert_eq!(anchor_source(&owner), None);
    assert!(
        owner.streams[ProcessStream::Realtime.index()]
            .alignment_contradictions
            .load(Ordering::Acquire)
            > 0
    );
}

#[test]
fn the_diagnostics_are_cleared_on_reset() {
    let (owner, samples) = fixture();
    let block = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, 0, &block), 16 * RATE);
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    assert!(geometry.alignment_lookup_blocks.load(Ordering::Acquire) > 0);
    assert_eq!(
        geometry.alignment_locked_zero.load(Ordering::Acquire),
        16 * RATE
    );
    owner.reset_transport_session("test");
    assert_eq!(geometry.alignment_lookup_blocks.load(Ordering::Acquire), 0);
    assert_eq!(
        geometry.alignment_candidate_blocks.load(Ordering::Acquire),
        0
    );
    assert_eq!(
        geometry.alignment_ambiguous_blocks.load(Ordering::Acquire),
        0
    );
    assert_eq!(geometry.alignment_contradictions.load(Ordering::Acquire), 0);
    assert_eq!(
        geometry.alignment_locked_zero.load(Ordering::Acquire),
        NO_POSITION
    );
    assert_eq!(project(&owner, 0, 0, &block), 16 * RATE);
    assert_eq!(geometry.alignment_lookup_blocks.load(Ordering::Acquire), 1);
}

#[test]
fn no_hint_is_used_as_a_zero_source() {
    let (owner, _samples) = fixture();
    let block = noise(BLOCK, 777);
    assert_eq!(project(&owner, 0, 16 * RATE, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    let (other, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&other, 0, 0, &first), 16 * RATE);
    assert_eq!(anchor_zero(&other), 16 * RATE);
}

#[test]
fn the_alignment_diagnostics_are_visible() {
    let (owner, samples) = fixture();
    let block = samples[2_983..2_983 + BLOCK].to_vec();
    assert_eq!(
        project(&owner, 0, 16 * RATE + 2_983, &block),
        16 * RATE + 2_983
    );
    let diagnostics = owner.block_diagnostics_json(0);
    let stream = &diagnostics["streams"]["realtime"];
    assert_eq!(stream["alignment_index_ready"].as_bool(), Some(true));
    assert_eq!(stream["alignment_lookup_blocks"].as_u64(), Some(1));
    assert!(stream["alignment_window_hits"].as_u64().unwrap() > 0);
    assert_eq!(stream["alignment_candidate_blocks"].as_u64(), Some(1));
    assert_eq!(
        stream["alignment_locked_zero"].as_i64(),
        Some(16 * RATE + 2_983)
    );
    assert_eq!(stream["alignment_lock_latency_frames"].as_i64(), Some(0));
}
