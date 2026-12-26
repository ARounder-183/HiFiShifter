//! Anchor position-proof integration tests: hint proof, boundary proof, and the
//! guarantee that an interior similarity never creates a candidate.

use super::*;
use hifishifter_capture::anchor_proof::{AnchorProofKind, ProbeBlock, TapeSamples};
use hifishifter_capture::project_map::{
    AnchorPolicy, AnchorPositionDomain, AnchorSource, ProjectMapSegment,
};

const RATE: i64 = 48_000;
const CLIP_START: i64 = 15 * RATE;
const CURSOR: i64 = 1_891_012;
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
    fixture_at(noise(4 * RATE as usize, 23), CLIP_START)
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

fn anchor_proof_kind(owner: &ExtensionOwner) -> AnchorProofKind {
    AnchorProofKind::from_code(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_proof_kind
            .load(Ordering::Acquire),
    )
}

fn candidate_blocks(owner: &ExtensionOwner) -> u32 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_candidate_blocks
        .load(Ordering::Acquire)
}

fn candidate_rejected(owner: &ExtensionOwner) -> u64 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_candidate_rejected
        .load(Ordering::Acquire)
}

fn candidate_zero(owner: &ExtensionOwner) -> Option<i64> {
    let geometry = &owner.streams[ProcessStream::Realtime.index()];
    (geometry.anchor_candidate_blocks.load(Ordering::Acquire) > 0)
        .then(|| geometry.anchor_candidate_zero.load(Ordering::Acquire))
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
        .anchor_confirm_latency_frames
        .load(Ordering::Acquire)
}

fn hint_proofs(owner: &ExtensionOwner) -> u64 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_hint_proofs
        .load(Ordering::Acquire)
}

fn boundary_proofs(owner: &ExtensionOwner) -> u64 {
    owner.streams[ProcessStream::Realtime.index()]
        .anchor_boundary_proofs
        .load(Ordering::Acquire)
}

/// Render As with a stale cursor anchors at the capture-segment boundary, not the cursor.
#[test]
fn a_render_anchored_on_the_cursor_is_moved_to_the_boundary() {
    let (owner, samples) = fixture();
    let block = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &block), CLIP_START);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(anchor_proof_kind(&owner), AnchorProofKind::ClipBoundary);
    assert_eq!(anchor_zero(&owner), CLIP_START);
    assert_eq!(boundary_proofs(&owner), 1);
}

/// 5.wav: the 16.000 s boundary proves anchor zero = 0; the false 767933 cursor does not.
#[test]
fn the_16_000_boundary_confirms_anchor_zero() {
    let (owner, samples) = fixture_at(noise(16 * RATE as usize, 41), 16 * RATE);
    let block = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 16 * RATE, 767_933, &block), 16 * RATE);
    assert_eq!(anchor_zero(&owner), 0);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(anchor_proof_kind(&owner), AnchorProofKind::ClipBoundary);
    assert_eq!(boundary_proofs(&owner), 1);
    assert_eq!(candidate_blocks(&owner), 0);
}

/// 4.073 s was a repeated interior match in the old probe; it must never become a candidate.
#[test]
fn the_4_073_false_content_block_never_creates_a_candidate() {
    let (owner, samples) = fixture_at(noise(16 * RATE as usize, 43), 16 * RATE);
    let block = samples[195_520..195_520 + BLOCK].to_vec();
    assert_eq!(project(&owner, 195_520, 767_933, &block), NO_POSITION);
    assert_eq!(candidate_blocks(&owner), 0);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
}

/// Preview at 16.062 s: the exact 2983-frame offset is proven by HintProof on the first block.
#[test]
fn a_preview_at_16_062_anchors_on_the_first_block() {
    let (owner, samples) = fixture_at(noise(16 * RATE as usize, 47), 16 * RATE);
    let start = 2_983;
    let hint = 16 * RATE + start as i64;
    let block = samples[start..start + BLOCK].to_vec();
    assert_eq!(project(&owner, 0, hint, &block), hint);
    assert_eq!(anchor_zero(&owner), hint);
    assert_eq!(anchor_proof_kind(&owner), AnchorProofKind::Hint);
    assert_eq!(hint_proofs(&owner), 1);
    assert_eq!(confirm_latency(&owner), 0);
    assert_eq!(candidate_blocks(&owner), 0);
}

/// Preview at 16.000 s keeps the first-block fast path.
#[test]
fn a_preview_at_16_000_keeps_the_fast_path() {
    let (owner, samples) = fixture_at(noise(16 * RATE as usize, 49), 16 * RATE);
    let hint = 16 * RATE;
    let block = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, hint, &block), hint);
    assert_eq!(anchor_zero(&owner), hint);
    assert_eq!(anchor_proof_kind(&owner), AnchorProofKind::ClipBoundary);
}

/// A hint just before the clip proves once its target enters the segment.
#[test]
fn a_preview_just_before_the_clip_anchors_when_target_enters() {
    let (owner, samples) = fixture_at(noise(16 * RATE as usize, 51), 16 * RATE);
    let hint = 16 * RATE - 1_008;
    let noise_block = noise(BLOCK, 7);
    assert_eq!(project(&owner, 0, hint, &noise_block), NO_POSITION);
    assert_eq!(
        project(&owner, BLOCK as i64, hint, &noise_block),
        NO_POSITION
    );
    let offset = 912;
    let block = samples[offset..offset + BLOCK].to_vec();
    assert_eq!(
        project(&owner, 1_920, hint, &block),
        16 * RATE + offset as i64
    );
    assert_eq!(anchor_zero(&owner), hint);
    assert_eq!(anchor_proof_kind(&owner), AnchorProofKind::Hint);
}

/// A preview outside the clip stays passthrough.
#[test]
fn a_preview_outside_the_clip_stays_passthrough() {
    let (owner, _samples) = fixture_at(noise(4 * RATE as usize, 53), 16 * RATE);
    let block = noise(BLOCK, 9);
    assert_eq!(project(&owner, 0, 0, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
}

/// A stale hint inside the clip fails HintProof; the later boundary still proves.
#[test]
fn a_stale_hint_inside_the_clip_is_rejected_by_hint_proof() {
    let (owner, samples) = fixture_at(noise(16 * RATE as usize, 55), 16 * RATE);
    let hint = 1_146_000;
    let block = noise(BLOCK, 11);
    assert_eq!(project(&owner, 0, hint, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(candidate_blocks(&owner), 0);
    let boundary = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 16 * RATE, hint, &boundary), 16 * RATE);
    assert_eq!(anchor_zero(&owner), 0);
    assert_eq!(anchor_proof_kind(&owner), AnchorProofKind::ClipBoundary);
}

/// 4.wav: the 2.836 s false content never starts a candidate; 13.000 s boundary anchors 3 s.
#[test]
fn the_4_wav_render_confirms_at_three_seconds() {
    let (owner, samples) = fixture_at(noise(16 * RATE as usize, 57), 16 * RATE);
    let false_block = noise(BLOCK, 13);
    assert_eq!(project(&owner, 136_128, CURSOR, &false_block), NO_POSITION);
    assert_eq!(candidate_blocks(&owner), 0);
    let block = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 624_000, CURSOR, &block), 16 * RATE);
    assert_eq!(anchor_zero(&owner), 144_000);
    assert_eq!(anchor_proof_kind(&owner), AnchorProofKind::ClipBoundary);
}

/// A forced Playhead policy still anchors on the cursor for A/B.
#[test]
fn a_forced_playhead_policy_still_anchors_on_the_cursor() {
    let (owner, _samples) = fixture();
    let hint = CLIP_START + RATE;
    let outcome = owner.capture().feed_anchor_probed(
        hint,
        AnchorPolicy::Playhead,
        None,
        AnchorPositionDomain::Pinned,
    );
    let anchor = outcome.anchor.expect("forced Playhead must anchor");
    assert_eq!(anchor.source, AnchorSource::Playhead);
    assert_eq!(anchor.project(0), Some(hint));
    assert!(outcome.proof.is_none());
}

/// Pinned Auto never emits Playhead, no matter how often the hint falls inside.
#[test]
fn a_pinned_auto_feed_still_never_emits_playhead() {
    let (owner, _samples) = fixture();
    let hint = CLIP_START + RATE;
    let block = noise(BLOCK, 15);
    assert_eq!(project(&owner, 0, hint, &block), NO_POSITION);
    assert_ne!(anchor_source(&owner), Some(AnchorSource::Playhead));
    assert_eq!(anchor_source(&owner), None);
}

/// The confirmed anchor is immutable for the rest of the feed.
#[test]
fn the_anchor_is_assigned_exactly_once_per_feed() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &first), CLIP_START);
    let mut tape_frame = BLOCK as i64;
    for index in 1..150 {
        tape_frame += BLOCK as i64;
        let offset = (index * BLOCK) % (samples.len() - BLOCK);
        let block = samples[offset..offset + BLOCK].to_vec();
        assert_eq!(
            project(&owner, tape_frame, CURSOR, &block),
            CLIP_START + tape_frame
        );
    }
}

/// A decided anchor never changes mid-feed even when the input content changes.
#[test]
fn a_decided_anchor_never_changes_mid_feed() {
    let (owner, samples) = fixture();
    let first = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &first), CLIP_START);
    let other = noise(BLOCK, 99);
    assert_eq!(
        project(&owner, 2 * BLOCK as i64, CURSOR, &other),
        CLIP_START + 2 * BLOCK as i64
    );
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
}

/// Silent and short heads say why they have no anchor.
#[test]
fn a_silent_head_says_why_it_has_no_anchor() {
    let (owner, _samples) = fixture();
    let silence = vec![0.0_f32; BLOCK];
    assert_eq!(project(&owner, 0, CURSOR, &silence), NO_POSITION);
    assert_eq!(absence(&owner), AnchorAbsence::Silent);
    assert!(absence(&owner).is_expected());
}

#[test]
fn a_block_shorter_than_the_proof_needs_says_short() {
    let (owner, samples) = fixture();
    let short = samples[0..128].to_vec();
    assert_eq!(project(&owner, 0, CURSOR, &short), NO_POSITION);
    assert_eq!(absence(&owner), AnchorAbsence::Short);
    assert!(absence(&owner).is_expected());
}

/// An empty map is never an expected absence.
#[test]
fn an_empty_map_is_never_an_expected_absence() {
    let owner = Arc::new(ExtensionOwner::default());
    let block = noise(BLOCK, 7);
    assert_eq!(project(&owner, 0, CURSOR, &block), NO_POSITION);
    assert_eq!(absence(&owner), AnchorAbsence::Mapping);
    assert!(!absence(&owner).is_expected());
}

#[test]
fn every_absence_round_trips_and_only_the_expected_ones_are_quiet() {
    let all = [
        AnchorAbsence::None,
        AnchorAbsence::Mapping,
        AnchorAbsence::Silent,
        AnchorAbsence::Short,
        AnchorAbsence::Unmapped,
        AnchorAbsence::NoRaw,
        AnchorAbsence::PastEnd,
        AnchorAbsence::Unconfirmed,
    ];
    for absence in all {
        assert_eq!(AnchorAbsence::from_code(absence.code()), absence);
        let expected = matches!(
            absence,
            AnchorAbsence::Silent | AnchorAbsence::Short | AnchorAbsence::Unconfirmed
        );
        assert_eq!(absence.is_expected(), expected, "{}", absence.as_str());
    }
}

/// A preview from before the item gets no anchor; the attempt counter still proves it ran.
#[test]
fn a_preview_from_before_the_item_gets_no_anchor() {
    let (owner, _samples) = fixture();
    let block = noise(BLOCK, 101);
    assert_eq!(project(&owner, 0, 0, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
    assert_eq!(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_probe_attempts
            .load(Ordering::Acquire),
        1
    );
}

/// Pinned Auto with an in-window hint and no proof stays passthrough and records suppression.
#[test]
fn a_pinned_render_never_anchors_on_a_cursor_inside_the_clip() {
    let (owner, _samples) = fixture();
    let hint = CLIP_START + RATE;
    let block = noise(BLOCK, 777);
    assert_eq!(project(&owner, 0, hint, &block), NO_POSITION);
    assert_eq!(anchor_source(&owner), None);
    assert_eq!(absence(&owner), AnchorAbsence::Unconfirmed);
    assert_eq!(candidate_blocks(&owner), 0);
    assert_eq!(
        owner.streams[ProcessStream::Realtime.index()]
            .anchor_position_suppressed
            .load(Ordering::Acquire),
        1
    );
}

/// A render from zero anchors when the boundary block arrives; zero is the project frame.
#[test]
fn a_render_from_zero_anchors_at_the_boundary_when_the_item_is_reached() {
    let (owner, samples) = fixture();
    let before = noise(BLOCK, 500);
    assert_eq!(project(&owner, 0, 0, &before), NO_POSITION);
    let block = samples[0..BLOCK].to_vec();
    assert_eq!(project(&owner, CLIP_START, 0, &block), CLIP_START);
    assert_eq!(anchor_zero(&owner), 0);
    assert_eq!(anchor_source(&owner), Some(AnchorSource::Content));
    assert_eq!(anchor_proof_kind(&owner), AnchorProofKind::ClipBoundary);
}

/// Proof counters and NCC are visible in blockDiagnostics.
#[test]
fn the_proof_diagnostics_are_visible() {
    let (owner, samples) = fixture_at(noise(16 * RATE as usize, 61), 16 * RATE);
    let start = 2_983;
    let hint = 16 * RATE + start as i64;
    let block = samples[start..start + BLOCK].to_vec();
    assert_eq!(project(&owner, 0, hint, &block), hint);
    let diagnostics = owner.block_diagnostics_json(0);
    let stream = &diagnostics["streams"]["realtime"];
    assert_eq!(stream["anchor_hint_proofs"].as_u64(), Some(1));
    assert_eq!(stream["anchor_boundary_proofs"].as_u64(), Some(0));
    assert_eq!(stream["anchor_proof_kind"].as_u64(), Some(1));
    assert!((stream["anchor_proof_ncc"].as_f64().unwrap() - 1.0).abs() < 1e-3);
    assert_eq!(stream["anchor_confirm_latency_frames"].as_i64(), Some(0));
}

/// A weak (0.99–0.999) proof starts a candidate; a contradicting next block rejects it.
#[test]
fn a_candidate_rejected_by_continuation_is_counted() {
    let (owner, samples) = fixture();
    let hint = CLIP_START;
    let mut weak = samples[0..BLOCK].to_vec();
    let n = noise(BLOCK, 21);
    for (sample, noise) in weak.iter_mut().zip(n) {
        *sample += noise * 0.1;
    }
    assert_eq!(project(&owner, 0, hint, &weak), NO_POSITION);
    assert_eq!(candidate_blocks(&owner), 1);
    assert_eq!(candidate_zero(&owner), Some(CLIP_START));
    let contradicting = noise(BLOCK, 999);
    assert_eq!(
        project(&owner, BLOCK as i64, hint, &contradicting),
        NO_POSITION
    );
    assert_eq!(candidate_blocks(&owner), 0);
    assert_eq!(candidate_rejected(&owner), 1);
    assert_eq!(anchor_source(&owner), None);
}

/// Boundary proof inside the block: a block straddling the segment start still proves.
#[test]
fn a_boundary_inside_the_block_anchors_with_the_right_zero() {
    let (owner, samples) = fixture_at(noise(16 * RATE as usize, 63), 16 * RATE);
    let prefix = 300;
    let mut block = noise(prefix, 5);
    block.extend_from_slice(&samples[0..BLOCK - prefix]);
    let frames_before = 16 * RATE - prefix as i64;
    assert_eq!(project(&owner, frames_before, CURSOR, &block), NO_POSITION);
    assert_eq!(anchor_zero(&owner), 0);
    assert_eq!(anchor_proof_kind(&owner), AnchorProofKind::ClipBoundary);
    let next = samples[BLOCK - prefix..BLOCK - prefix + BLOCK].to_vec();
    assert_eq!(
        project(&owner, frames_before + BLOCK as i64, CURSOR, &next),
        16 * RATE + (BLOCK - prefix) as i64
    );
}
