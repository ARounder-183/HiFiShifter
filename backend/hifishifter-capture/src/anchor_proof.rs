//! Anchor position proofs: answer where feed frame 0 lives in the project.
//!
//! The anchor is a property of the whole feed stream, not of one block. A block
//! matching the capture tape somewhere is only a similarity observation; it can
//! never name the feed origin. Only two hypotheses can prove that origin:
//!
//! * [`prove_hint`] — the host's current position is the *single* hypothesis
//!   (`hint + frames_before`), verified sample-for-sample against the tape;
//! * [`prove_clip_boundary`] — a known capture-segment start is a landmark; a
//!   block suffix must match the tape from that segment's first frame.
//!
//! Both proofs are sample-level: no 64-frame envelope quantisation, no global
//! similarity search. A repeated phrase in the middle of the feed is never a
//! candidate.

use std::ops::Range;
use std::sync::Arc;
use std::sync::OnceLock;

use crate::project_map::ProjectMapSegment;

/// Strong proof threshold (also the one-block confirmation threshold).
pub const ANCHOR_PROOF_MIN_NCC: f32 = 0.999;
/// Weak proof threshold: a candidate may start here, but needs two blocks.
pub const ANCHOR_PROOF_WEAK_MIN_NCC: f32 = 0.99;
/// Continuation threshold for every block after a candidate starts.
pub const ANCHOR_CONTINUATION_MIN_NCC: f32 = 0.99;
/// Minimum frames in a proof block or suffix.
pub const ANCHOR_PROOF_MIN_FRAMES: usize = 512;
/// Independent supporting blocks required for a non-fast confirmation.
pub const ANCHOR_PROOF_CONFIRM_BLOCKS: u32 = 2;
/// Total supporting frames required for a non-fast confirmation.
pub const ANCHOR_PROOF_CONFIRM_FRAMES: u32 = 1024;
/// A candidate with no evidence for this long is discarded.
pub const ANCHOR_PROOF_GRACE_FRAMES: i64 = 12_000;
/// Tiny host rounding allowance around `hint + frames_before`.
pub const ANCHOR_PROOF_MAX_FRAME_SKEW: i64 = 2;
/// Below this block RMS the block is digital silence and proves nothing.
pub const ANCHOR_PROOF_MIN_RMS: f32 = 1e-4;

const BOUNDARY_COARSE_POINTS: usize = 16;
const BOUNDARY_SHORTLIST: usize = 4;

/// Which legal proof produced an anchor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AnchorProofKind {
    #[default]
    None,
    Hint,
    ClipBoundary,
}

impl AnchorProofKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Hint => "hint",
            Self::ClipBoundary => "boundary",
        }
    }

    pub fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Hint => 1,
            Self::ClipBoundary => 2,
        }
    }

    pub fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Hint,
            2 => Self::ClipBoundary,
            _ => Self::None,
        }
    }
}

/// Why this block did not produce a proof (diagnostic only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorProofFailure {
    Silent,
    Short,
    NoProof,
}

impl AnchorProofFailure {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Silent => "silent",
            Self::Short => "short",
            Self::NoProof => "no-proof",
        }
    }
}

/// The sample view shared by the capture tape and the render snapshot.
pub trait TapeSamples: Send + Sync {
    /// Project frame of sample 0.
    fn origin(&self) -> i64;
    fn left(&self) -> &[f32];
    /// Empty = identical to the left plane (mono storage).
    fn right(&self) -> &[f32];
    /// Project-frame intervals really owned by this tape. Empty = all of it.
    fn covered(&self) -> &[Range<i64>];
}

/// The capture tape used by proofs. It deliberately holds only the sample view:
/// the old envelope is no longer part of the anchor decision.
pub struct TapeProbe {
    pub samples: Arc<dyn TapeSamples>,
}

impl TapeProbe {
    pub fn new(samples: Arc<dyn TapeSamples>) -> Option<TapeProbe> {
        let frames = tape_len(samples.as_ref());
        (frames > 0).then_some(TapeProbe { samples })
    }
}

/// One feed block plus its position in feed frames.
#[derive(Clone, Copy, Debug)]
pub struct ProbeBlock<'a> {
    pub left: &'a [f32],
    /// Empty = same as left (mono).
    pub right: &'a [f32],
    /// Feed frames already fed before this block.
    pub frames_before: i64,
}

impl ProbeBlock<'_> {
    pub fn frames(&self) -> usize {
        if self.right.is_empty() {
            self.left.len()
        } else {
            self.left.len().min(self.right.len())
        }
    }

    pub(crate) fn mono(&self, index: usize) -> f32 {
        let left = self.left[index];
        let right = if self.right.is_empty() {
            left
        } else {
            self.right[index]
        };
        (left + right) * 0.5
    }
}

/// A proof that feed frame 0 maps to `project_zero`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnchorProof {
    pub kind: AnchorProofKind,
    /// Project frame of feed frame 0.
    pub project_zero: i64,
    pub frames_before: i64,
    /// Frames in the matching part of this block.
    pub frames: u32,
    /// For a boundary proof: where the segment start sits inside the block.
    pub offset_in_block: u32,
    /// Sample-level normalised correlation of the proof match.
    pub ncc: f32,
    pub take: u64,
}

/// `HFS_CAPTURE_PROBE=off`: disable proof attempts for A/B (Auto then has no
/// pinned anchor, exactly like any other no-evidence block).
pub fn proof_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("HFS_CAPTURE_PROBE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("off") | Some("0") | Some("false")
        )
    })
}

/// `HintProof`: use the host hint as the only hypothesis and prove it at sample
/// precision. The tiny skew allowance only absorbs host rounding around
/// `hint + frames_before`; it never expands to a 64-frame envelope cell.
pub fn prove_hint(
    block: &ProbeBlock<'_>,
    hint: i64,
    segments: &[ProjectMapSegment],
    tape: &dyn TapeSamples,
) -> Option<AnchorProof> {
    let frames = block.frames();
    if frames < ANCHOR_PROOF_MIN_FRAMES || segments.is_empty() {
        return None;
    }
    let base = hint.checked_add(block.frames_before)?;
    let mut best: Option<(f32, i64, u64)> = None;
    for delta in -ANCHOR_PROOF_MAX_FRAME_SKEW..=ANCHOR_PROOF_MAX_FRAME_SKEW {
        let target = base.checked_add(delta)?;
        let Some(segment) = segments
            .iter()
            .find(|segment| target >= segment.project_start && target < segment.project_end())
        else {
            continue;
        };
        let Some(sample_start) = sample_start_for_project(tape, target) else {
            continue;
        };
        if !tape_covers(tape, target, frames) {
            continue;
        }
        let Some(ncc) = correlation_at(block, tape, 0, sample_start, frames) else {
            continue;
        };
        if ncc < ANCHOR_PROOF_WEAK_MIN_NCC {
            continue;
        }
        if best.is_none_or(|(score, _, _)| ncc > score) {
            best = Some((ncc, target, segment.take));
        }
    }
    let (ncc, target, take) = best?;
    Some(AnchorProof {
        kind: AnchorProofKind::Hint,
        project_zero: target.saturating_sub(block.frames_before),
        frames_before: block.frames_before,
        frames: frames_u32(frames),
        offset_in_block: 0,
        ncc,
        take,
    })
}

/// `ClipBoundaryProof`: find a block suffix equal to the tape starting at a known
/// segment start. The coarse pass is only a shortlist over that one template;
/// the decision is sample-level NCC.
pub fn prove_clip_boundary(
    block: &ProbeBlock<'_>,
    segments: &[ProjectMapSegment],
    tape: &dyn TapeSamples,
) -> Option<AnchorProof> {
    let frames = block.frames();
    if frames < ANCHOR_PROOF_MIN_FRAMES {
        return None;
    }
    let max_k = frames - ANCHOR_PROOF_MIN_FRAMES;
    let mut best: Option<(f32, i64, u32, u64)> = None;
    for segment in segments {
        let Some(template_sample) = sample_start_for_project(tape, segment.project_start) else {
            continue;
        };
        if segment.frames() < ANCHOR_PROOF_MIN_FRAMES as i64 {
            continue;
        }
        let mut shortlist = [(f32::NEG_INFINITY, usize::MAX); BOUNDARY_SHORTLIST];
        for k in 0..=max_k {
            let suffix = frames - k;
            if suffix as i64 > segment.frames() {
                continue;
            }
            if !tape_covers(tape, segment.project_start, suffix) {
                continue;
            }
            let Some(score) = coarse_boundary_score(block, tape, k, template_sample, suffix) else {
                continue;
            };
            insert_shortlist(&mut shortlist, score, k);
        }
        for (_, k) in shortlist {
            if k == usize::MAX {
                continue;
            }
            let suffix = frames - k;
            if !tape_covers(tape, segment.project_start, suffix) {
                continue;
            }
            let Some(ncc) = correlation_at(block, tape, k, template_sample, suffix) else {
                continue;
            };
            if ncc < ANCHOR_PROOF_WEAK_MIN_NCC {
                continue;
            }
            let zero = segment
                .project_start
                .saturating_sub(block.frames_before)
                .saturating_sub(k as i64);
            let candidate = (ncc, zero, k as u32, segment.take);
            if best.is_none_or(|(score, _, _, _)| ncc > score) {
                best = Some(candidate);
            }
        }
    }
    let (ncc, project_zero, offset_in_block, take) = best?;
    let suffix = frames.saturating_sub(offset_in_block as usize);
    Some(AnchorProof {
        kind: AnchorProofKind::ClipBoundary,
        project_zero,
        frames_before: block.frames_before,
        frames: frames_u32(suffix),
        offset_in_block,
        ncc,
        take,
    })
}

/// Continuation check for a live candidate: compare this block at
/// `candidate.zero + frames_before`. `None` means no comparable evidence
/// (outside every segment, uncovered tape, or an undefined/silent signal).
pub fn continuation_ncc(
    block: &ProbeBlock<'_>,
    zero: i64,
    segments: &[ProjectMapSegment],
    tape: &dyn TapeSamples,
) -> Option<f32> {
    let frames = block.frames();
    if frames == 0 {
        return None;
    }
    let target = zero.checked_add(block.frames_before)?;
    if !segments
        .iter()
        .any(|segment| target >= segment.project_start && target < segment.project_end())
    {
        return None;
    }
    if !tape_covers(tape, target, frames) {
        return None;
    }
    let sample_start = sample_start_for_project(tape, target)?;
    correlation_at(block, tape, 0, sample_start, frames)
}

/// Classify a block that produced no proof.
pub fn proof_failure(block: &ProbeBlock<'_>) -> AnchorProofFailure {
    let frames = block.frames();
    if frames < ANCHOR_PROOF_MIN_FRAMES {
        return AnchorProofFailure::Short;
    }
    let mut sum = 0.0_f64;
    for index in 0..frames {
        let value = f64::from(block.mono(index));
        sum += value * value;
    }
    let rms = (sum / frames.max(1) as f64).sqrt() as f32;
    if !rms.is_finite() || rms < ANCHOR_PROOF_MIN_RMS {
        AnchorProofFailure::Silent
    } else {
        AnchorProofFailure::NoProof
    }
}

fn frames_u32(frames: usize) -> u32 {
    u32::try_from(frames).unwrap_or(u32::MAX)
}

fn tape_len(tape: &dyn TapeSamples) -> usize {
    if tape.right().is_empty() {
        tape.left().len()
    } else {
        tape.left().len().min(tape.right().len())
    }
}

fn sample_start_for_project(tape: &dyn TapeSamples, project_frame: i64) -> Option<usize> {
    let index = project_frame.checked_sub(tape.origin())?;
    if index < 0 {
        return None;
    }
    let index = usize::try_from(index).ok()?;
    (index < tape_len(tape)).then_some(index)
}

fn tape_covers(tape: &dyn TapeSamples, start_project: i64, frames: usize) -> bool {
    if frames == 0 {
        return false;
    }
    let Some(start_index) = sample_start_for_project(tape, start_project) else {
        return false;
    };
    if start_index.saturating_add(frames) > tape_len(tape) {
        return false;
    }
    if tape.covered().is_empty() {
        return true;
    }
    let end = start_project.saturating_add(frames as i64);
    let mut cursor = start_project;
    for range in tape.covered() {
        if range.end <= cursor {
            continue;
        }
        if range.start > cursor {
            return false;
        }
        cursor = range.end.min(end);
        if cursor >= end {
            return true;
        }
    }
    false
}

fn tape_mono(tape: &dyn TapeSamples, index: usize) -> f32 {
    let left = tape.left()[index];
    let right = if tape.right().is_empty() {
        left
    } else {
        tape.right()[index]
    };
    (left + right) * 0.5
}

fn correlation_at(
    block: &ProbeBlock<'_>,
    tape: &dyn TapeSamples,
    block_offset: usize,
    tape_offset: usize,
    frames: usize,
) -> Option<f32> {
    if frames < 2 || block_offset.saturating_add(frames) > block.frames() {
        return None;
    }
    if tape_offset.saturating_add(frames) > tape_len(tape) {
        return None;
    }
    let mut sum_block = 0.0_f64;
    let mut sum_tape = 0.0_f64;
    for index in 0..frames {
        sum_block += f64::from(block.mono(block_offset + index));
        sum_tape += f64::from(tape_mono(tape, tape_offset + index));
    }
    let mean_block = sum_block / frames as f64;
    let mean_tape = sum_tape / frames as f64;
    let mut dot = 0.0_f64;
    let mut var_block = 0.0_f64;
    let mut var_tape = 0.0_f64;
    for index in 0..frames {
        let a = f64::from(block.mono(block_offset + index)) - mean_block;
        let b = f64::from(tape_mono(tape, tape_offset + index)) - mean_tape;
        dot += a * b;
        var_block += a * a;
        var_tape += b * b;
    }
    let denominator = (var_block * var_tape).sqrt();
    if denominator <= f64::EPSILON {
        None
    } else {
        Some((dot / denominator) as f32)
    }
}

fn coarse_boundary_score(
    block: &ProbeBlock<'_>,
    tape: &dyn TapeSamples,
    block_offset: usize,
    tape_offset: usize,
    suffix: usize,
) -> Option<f32> {
    let count = BOUNDARY_COARSE_POINTS.min(suffix);
    if count < 2 {
        return None;
    }
    let mut block_values = [0.0_f64; BOUNDARY_COARSE_POINTS];
    let mut tape_values = [0.0_f64; BOUNDARY_COARSE_POINTS];
    for index in 0..count {
        let at = index * (suffix - 1) / (count - 1);
        block_values[index] = f64::from(block.mono(block_offset + at));
        tape_values[index] = f64::from(tape_mono(tape, tape_offset + at));
    }
    let mean_block = block_values[..count].iter().sum::<f64>() / count as f64;
    let mean_tape = tape_values[..count].iter().sum::<f64>() / count as f64;
    let mut dot = 0.0_f64;
    let mut var_block = 0.0_f64;
    let mut var_tape = 0.0_f64;
    for index in 0..count {
        let a = block_values[index] - mean_block;
        let b = tape_values[index] - mean_tape;
        dot += a * b;
        var_block += a * a;
        var_tape += b * b;
    }
    let denominator = (var_block * var_tape).sqrt();
    if denominator <= f64::EPSILON {
        None
    } else {
        Some((dot / denominator) as f32)
    }
}

fn insert_shortlist(top: &mut [(f32, usize); BOUNDARY_SHORTLIST], score: f32, index: usize) {
    if !score.is_finite() {
        return;
    }
    for slot in 0..top.len() {
        if score > top[slot].0 {
            for shift in (slot + 1..top.len()).rev() {
                top[shift] = top[shift - 1];
            }
            top[slot] = (score, index);
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORIGIN: i64 = 768_000;
    const BLOCK: usize = 960;

    struct TestTape {
        origin: i64,
        left: Vec<f32>,
        covered: Vec<Range<i64>>,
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
        fn covered(&self) -> &[Range<i64>] {
            &self.covered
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

    fn tape(frames: usize) -> TestTape {
        TestTape {
            origin: ORIGIN,
            left: noise(frames, 17),
            covered: Vec::new(),
        }
    }

    fn segment(project_start: i64, frames: i64) -> ProjectMapSegment {
        ProjectMapSegment {
            tape_start: 0,
            tape_end: frames,
            project_start,
            take: 1,
        }
    }

    fn block<'a>(left: &'a [f32], frames_before: i64) -> ProbeBlock<'a> {
        ProbeBlock {
            left,
            right: &[],
            frames_before,
        }
    }

    #[test]
    fn a_hint_proof_matches_an_exact_non_hop_offset() {
        let tape = tape(ORIGIN as usize + 4 * 48_000);
        let hint = ORIGIN + 2_983;
        let samples = tape.left[2_983..2_983 + BLOCK].to_vec();
        let proof = prove_hint(
            &block(&samples, 0),
            hint,
            &[segment(ORIGIN, 16 * 48_000)],
            &tape,
        )
        .expect("exact hint must prove");
        assert_eq!(proof.kind, AnchorProofKind::Hint);
        assert_eq!(proof.project_zero, hint);
        assert!((proof.ncc - 1.0).abs() < 1e-4);
    }

    #[test]
    fn a_hint_proof_fails_when_the_hint_is_stale() {
        let tape = tape(ORIGIN as usize + 4 * 48_000);
        let samples = tape.left[0..BLOCK].to_vec();
        assert!(prove_hint(
            &block(&samples, 0),
            ORIGIN + 2_983,
            &[segment(ORIGIN, 4 * 48_000)],
            &tape
        )
        .is_none());
    }

    #[test]
    fn a_hint_proof_fails_when_target_is_outside_every_segment() {
        let tape = tape(ORIGIN as usize + 4 * 48_000);
        let samples = tape.left[0..BLOCK].to_vec();
        assert!(prove_hint(
            &block(&samples, 0),
            ORIGIN - 10,
            &[segment(ORIGIN, 4 * 48_000)],
            &tape
        )
        .is_none());
    }

    #[test]
    fn a_hint_proof_accepts_a_hint_before_the_clip_until_target_enters() {
        let tape = tape(ORIGIN as usize + 4 * 48_000);
        let hint = ORIGIN - 1_008;
        let samples = tape.left[0..BLOCK].to_vec();
        assert!(prove_hint(
            &block(&samples, 0),
            hint,
            &[segment(ORIGIN, 4 * 48_000)],
            &tape
        )
        .is_none());
        let proof = prove_hint(
            &block(&samples, 1_008),
            hint,
            &[segment(ORIGIN, 4 * 48_000)],
            &tape,
        )
        .expect("target entered the segment");
        assert_eq!(proof.project_zero, hint);
    }

    #[test]
    fn a_hint_proof_allows_only_tiny_rounding_skew() {
        let tape = tape(ORIGIN as usize + 4 * 48_000);
        let samples = tape.left[2_983..2_983 + BLOCK].to_vec();
        let proof = prove_hint(
            &block(&samples, 0),
            ORIGIN + 2_982,
            &[segment(ORIGIN, 4 * 48_000)],
            &tape,
        )
        .expect("one-frame rounding must be absorbed");
        assert_eq!(proof.project_zero, ORIGIN + 2_983);
    }

    #[test]
    fn a_clip_boundary_proof_anchors_the_segment_start_without_a_hint() {
        let tape = tape(4 * 48_000);
        let samples = tape.left[0..BLOCK].to_vec();
        let proof = prove_clip_boundary(&block(&samples, 0), &[segment(ORIGIN, 4 * 48_000)], &tape)
            .expect("boundary at block start");
        assert_eq!(proof.kind, AnchorProofKind::ClipBoundary);
        assert_eq!(proof.project_zero, ORIGIN);
        assert_eq!(proof.offset_in_block, 0);
        assert!((proof.ncc - 1.0).abs() < 1e-4);
    }

    #[test]
    fn a_clip_boundary_proof_finds_a_start_inside_the_block() {
        let tape = tape(4 * 48_000);
        let mut samples = noise(300, 5);
        samples.extend_from_slice(&tape.left[0..BLOCK - 300]);
        let frames_before = ORIGIN - 300;
        let proof = prove_clip_boundary(
            &block(&samples, frames_before),
            &[segment(ORIGIN, 4 * 48_000)],
            &tape,
        )
        .expect("boundary inside block");
        assert_eq!(proof.offset_in_block, 300);
        assert_eq!(proof.project_zero, 0);
        assert_eq!(proof.frames, (BLOCK - 300) as u32);
    }

    #[test]
    fn an_interior_repeated_block_is_not_a_proof() {
        let mut left = noise(8 * 48_000, 23);
        let repeat = left[48_000..48_000 + BLOCK].to_vec();
        left[4 * 48_000..4 * 48_000 + BLOCK].copy_from_slice(&repeat);
        let tape = TestTape {
            origin: ORIGIN,
            left,
            covered: Vec::new(),
        };
        let samples = tape.left[4 * 48_000..4 * 48_000 + BLOCK].to_vec();
        assert!(
            prove_clip_boundary(&block(&samples, 0), &[segment(ORIGIN, 8 * 48_000)], &tape)
                .is_none()
        );
        assert!(prove_hint(
            &block(&samples, 0),
            ORIGIN + 96_000,
            &[segment(ORIGIN, 8 * 48_000)],
            &tape
        )
        .is_none());
    }

    #[test]
    fn a_short_or_silent_block_has_no_proof_and_a_reason() {
        let tape = tape(4 * 48_000);
        let short = noise(128, 3);
        assert!(prove_hint(
            &block(&short, 0),
            ORIGIN,
            &[segment(ORIGIN, 4 * 48_000)],
            &tape
        )
        .is_none());
        assert_eq!(proof_failure(&block(&short, 0)), AnchorProofFailure::Short);
        let silent = vec![0.0_f32; BLOCK];
        assert_eq!(
            proof_failure(&block(&silent, 0)),
            AnchorProofFailure::Silent
        );
    }

    #[test]
    fn continuation_checks_the_candidate_zero_and_rejects_a_mismatch() {
        let tape = tape(4 * 48_000);
        let segments = [segment(ORIGIN, 4 * 48_000)];
        let matching = tape.left[BLOCK..2 * BLOCK].to_vec();
        let ncc = continuation_ncc(&block(&matching, BLOCK as i64), ORIGIN, &segments, &tape)
            .expect("matching continuation");
        assert!(ncc > 0.999);
        let mismatch = noise(BLOCK, 99);
        let ncc = continuation_ncc(&block(&mismatch, BLOCK as i64), ORIGIN, &segments, &tape)
            .expect("defined mismatch");
        assert!(ncc < 0.99);
        assert!(continuation_ncc(
            &block(&matching, BLOCK as i64),
            ORIGIN - 48_000,
            &segments,
            &tape
        )
        .is_none());
    }
}
