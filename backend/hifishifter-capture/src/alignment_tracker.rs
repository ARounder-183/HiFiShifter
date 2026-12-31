//! Alignment candidate state machine driven by tape-index candidates.
//!
//! The state is a pure value: no atomics, no I/O.  A candidate is only ever
//! created from an exhaustive block candidate set (`Z_b`); the host hint is not
//! an input.  The candidate set is a set of all `project_zero` values that can
//! explain the feed seen so far.  It locks only when the set has exactly one
//! element; ambiguity is preserved, never scored or tie-broken.

use crate::tape_index::{BlockCandidateSet, MATCH_MIN_NCC};

/// Maximum live candidates.  Exceeding this is explicit ambiguity, never a
/// top-k truncation.
pub const MAX_ALIGNMENT_CANDIDATES: usize = 8;
/// Minimum support frames before a unique candidate may become an anchor.
pub const ALIGNMENT_LOCK_MIN_FRAMES: u32 = 512;
/// Sample-level continuation threshold.
pub const ALIGNMENT_MIN_NCC: f32 = MATCH_MIN_NCC;

/// One live zero hypothesis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AlignmentCandidate {
    /// Project frame for feed frame 0.
    pub zero: i64,
    /// Capture take containing the matched tape position.
    pub take: u64,
    /// Number of supporting blocks.
    pub support_blocks: u32,
    /// Sum of frames in supporting blocks.
    pub support_frames: u32,
    /// `frames_before` of the first supporting block.
    pub first_before: i64,
    /// Feed frame immediately after the latest supporting block.
    pub last_end: i64,
}

/// The visible state of a tracker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlignmentState {
    #[default]
    Searching,
    Tracking,
    Locked,
}

impl AlignmentState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Searching => "searching",
            Self::Tracking => "tracking",
            Self::Locked => "locked",
        }
    }
}

/// One live candidate's continuation measurement for this block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlignmentContinuation {
    pub zero: i64,
    /// `None` = no comparable evidence (prediction outside covered tape).
    pub ncc: Option<f32>,
}

/// What changed after one observation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlignmentAction {
    None,
    CandidateDropped {
        candidate: AlignmentCandidate,
        ncc: f32,
    },
    Locked {
        candidate: AlignmentCandidate,
        latency_frames: i64,
    },
    Contradiction {
        candidate: AlignmentCandidate,
        ncc: f32,
    },
    Cleared,
}

/// Pure per-stream alignment candidate state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignmentTracker {
    candidates: [Option<AlignmentCandidate>; MAX_ALIGNMENT_CANDIDATES],
    overflow: bool,
    revision: u64,
    first_raw: i64,
    initialized: bool,
    locked: Option<AlignmentCandidate>,
}

impl Default for AlignmentTracker {
    fn default() -> Self {
        Self {
            candidates: [None; MAX_ALIGNMENT_CANDIDATES],
            overflow: false,
            revision: 0,
            first_raw: 0,
            initialized: false,
            locked: None,
        }
    }
}

impl AlignmentTracker {
    /// Restore a tracker from the per-stream atomics snapshot.
    pub fn from_snapshot(
        candidates: &[AlignmentCandidate],
        overflow: bool,
        revision: u64,
        first_raw: i64,
    ) -> Self {
        let mut tracker = Self::default();
        for (slot, candidate) in tracker.candidates.iter_mut().zip(candidates.iter()) {
            *slot = Some(*candidate);
        }
        tracker.overflow = overflow;
        tracker.revision = revision;
        tracker.first_raw = first_raw;
        tracker.initialized = !candidates.is_empty() || overflow;
        tracker
    }

    pub fn candidates(&self) -> &[Option<AlignmentCandidate>] {
        &self.candidates
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn first_raw(&self) -> i64 {
        self.first_raw
    }

    pub fn candidate_count(&self) -> usize {
        self.candidates.iter().filter(|slot| slot.is_some()).count()
    }

    pub fn overflowed(&self) -> bool {
        self.overflow
    }

    pub fn locked(&self) -> Option<AlignmentCandidate> {
        self.locked
    }

    pub fn state(&self) -> AlignmentState {
        if self.locked.is_some() {
            AlignmentState::Locked
        } else if self.candidate_count() == 0 {
            AlignmentState::Searching
        } else {
            AlignmentState::Tracking
        }
    }

    pub fn clear(&mut self) -> AlignmentAction {
        let had = self.candidate_count() > 0 || self.overflow || self.locked.is_some();
        self.candidates = [None; MAX_ALIGNMENT_CANDIDATES];
        self.overflow = false;
        self.locked = None;
        if had {
            AlignmentAction::Cleared
        } else {
            AlignmentAction::None
        }
    }

    /// Drop all candidates when the map revision or feed identity changed.
    pub fn expire(&mut self, revision: u64, first_raw: i64) -> AlignmentAction {
        if !self.initialized {
            self.initialized = true;
            self.revision = revision;
            self.first_raw = first_raw;
            return AlignmentAction::None;
        }
        if self.revision != revision || self.first_raw != first_raw {
            let had = self.candidate_count() > 0 || self.overflow || self.locked.is_some();
            self.candidates = [None; MAX_ALIGNMENT_CANDIDATES];
            self.overflow = false;
            self.locked = None;
            self.revision = revision;
            self.first_raw = first_raw;
            return if had {
                AlignmentAction::Cleared
            } else {
                AlignmentAction::None
            };
        }
        AlignmentAction::None
    }

    /// Observe one block.  `continuations` correspond to the candidates that
    /// existed before this block; `block` is this block's complete `Z_b`.
    pub fn observe(
        &mut self,
        block: &BlockCandidateSet,
        continuations: &[AlignmentContinuation],
        frames_before: i64,
        frames: u32,
        revision: u64,
        first_raw: i64,
    ) -> AlignmentAction {
        if !self.initialized {
            self.initialized = true;
            self.revision = revision;
            self.first_raw = first_raw;
        } else if self.revision != revision || self.first_raw != first_raw {
            let had = self.candidate_count() > 0 || self.overflow || self.locked.is_some();
            self.candidates = [None; MAX_ALIGNMENT_CANDIDATES];
            self.overflow = false;
            self.locked = None;
            self.revision = revision;
            self.first_raw = first_raw;
            return if had {
                AlignmentAction::Cleared
            } else {
                AlignmentAction::None
            };
        }

        if let Some(locked) = self.locked {
            let ncc = continuation_for(continuations, locked.zero);
            if let Some(ncc) = ncc {
                if ncc < ALIGNMENT_MIN_NCC {
                    self.locked = None;
                    self.candidates = [None; MAX_ALIGNMENT_CANDIDATES];
                    self.overflow = false;
                    return AlignmentAction::Contradiction {
                        candidate: locked,
                        ncc,
                    };
                }
            }
            return AlignmentAction::None;
        }

        let mut dropped: Option<(AlignmentCandidate, f32)> = None;
        for slot in self.candidates.iter_mut() {
            let Some(mut candidate) = *slot else {
                continue;
            };
            match continuation_for(continuations, candidate.zero) {
                Some(ncc) if ncc < ALIGNMENT_MIN_NCC => {
                    *slot = None;
                    if dropped.is_none() {
                        dropped = Some((candidate, ncc));
                    }
                }
                Some(_) => {
                    advance_candidate(&mut candidate, frames_before, frames);
                    *slot = Some(candidate);
                }
                None => {}
            }
        }

        if block.overflowed() {
            self.overflow = true;
            self.candidates = [None; MAX_ALIGNMENT_CANDIDATES];
            return dropped
                .map(|(candidate, ncc)| AlignmentAction::CandidateDropped { candidate, ncc })
                .unwrap_or(AlignmentAction::None);
        }
        if self.overflow {
            self.candidates = [None; MAX_ALIGNMENT_CANDIDATES];
            self.overflow = false;
        }

        for block_candidate in block.candidates() {
            if let Some(existing) = self.candidates.iter_mut().find_map(|slot| {
                slot.as_mut().filter(|candidate| {
                    candidate.zero == block_candidate.zero && candidate.take == block_candidate.take
                })
            }) {
                advance_candidate(existing, frames_before, frames);
            } else if let Some(empty) = self.candidates.iter_mut().find(|slot| slot.is_none()) {
                *empty = Some(AlignmentCandidate {
                    zero: block_candidate.zero,
                    take: block_candidate.take,
                    support_blocks: 1,
                    support_frames: frames,
                    first_before: frames_before,
                    last_end: frames_before.saturating_add(frames as i64),
                });
            } else {
                self.overflow = true;
                self.candidates = [None; MAX_ALIGNMENT_CANDIDATES];
                return dropped
                    .map(|(candidate, ncc)| AlignmentAction::CandidateDropped { candidate, ncc })
                    .unwrap_or(AlignmentAction::None);
            }
        }

        if self.candidate_count() == 1 && !self.overflow {
            let candidate = self
                .candidates
                .iter()
                .flatten()
                .next()
                .copied()
                .expect("one candidate");
            if candidate.support_frames >= ALIGNMENT_LOCK_MIN_FRAMES {
                self.candidates = [None; MAX_ALIGNMENT_CANDIDATES];
                self.locked = Some(candidate);
                return AlignmentAction::Locked {
                    candidate,
                    latency_frames: frames_before.saturating_sub(candidate.first_before),
                };
            }
        }

        dropped
            .map(|(candidate, ncc)| AlignmentAction::CandidateDropped { candidate, ncc })
            .unwrap_or(AlignmentAction::None)
    }
}

fn continuation_for(continuations: &[AlignmentContinuation], zero: i64) -> Option<f32> {
    continuations
        .iter()
        .find(|continuation| continuation.zero == zero)
        .and_then(|continuation| continuation.ncc)
}

fn advance_candidate(candidate: &mut AlignmentCandidate, frames_before: i64, frames: u32) {
    if frames_before < candidate.last_end {
        return;
    }
    candidate.support_blocks = candidate.support_blocks.saturating_add(1);
    candidate.support_frames = candidate.support_frames.saturating_add(frames);
    candidate.last_end = frames_before.saturating_add(frames as i64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tape_index::{BlockCandidate, BlockCandidateSet};

    fn block(zeros: &[i64]) -> BlockCandidateSet {
        let mut set = BlockCandidateSet::default();
        for &zero in zeros {
            set.push(BlockCandidate {
                zero,
                take: 1,
                support_windows: 1,
            });
        }
        set
    }

    fn cont(zero: i64, ncc: Option<f32>) -> AlignmentContinuation {
        AlignmentContinuation { zero, ncc }
    }

    #[test]
    fn a_unique_block_locks_the_zero_on_the_first_block() {
        let mut tracker = AlignmentTracker::default();
        let action = tracker.observe(&block(&[100]), &[], 0, 960, 1, 7);
        assert!(
            matches!(action, AlignmentAction::Locked { candidate, .. } if candidate.zero == 100)
        );
        assert_eq!(tracker.state(), AlignmentState::Locked);
    }

    #[test]
    fn two_identical_zeros_from_one_block_are_tracked_not_locked() {
        let mut tracker = AlignmentTracker::default();
        let action = tracker.observe(&block(&[100, 200]), &[], 0, 960, 1, 7);
        assert_eq!(action, AlignmentAction::None);
        assert_eq!(tracker.candidate_count(), 2);
        assert_eq!(tracker.state(), AlignmentState::Tracking);
    }

    #[test]
    fn a_second_block_eliminates_the_false_candidate() {
        let mut tracker = AlignmentTracker::default();
        tracker.observe(&block(&[100, 200]), &[], 0, 960, 1, 7);
        let action = tracker.observe(
            &block(&[]),
            &[cont(100, Some(1.0)), cont(200, Some(0.5))],
            960,
            960,
            1,
            7,
        );
        assert!(
            matches!(action, AlignmentAction::Locked { candidate, .. } if candidate.zero == 100)
        );
        assert_eq!(tracker.candidate_count(), 0);
        assert_eq!(tracker.state(), AlignmentState::Locked);
    }

    #[test]
    fn a_contradiction_drops_only_that_candidate() {
        let mut tracker = AlignmentTracker::default();
        tracker.observe(&block(&[100, 200]), &[], 0, 960, 1, 7);
        tracker.observe(
            &block(&[]),
            &[cont(100, Some(1.0)), cont(200, Some(0.1))],
            960,
            960,
            1,
            7,
        );
        assert_eq!(tracker.state(), AlignmentState::Locked);
        assert_eq!(tracker.locked().unwrap().zero, 100);
    }

    #[test]
    fn a_covered_block_that_mismatches_a_locked_zero_clears_the_lock() {
        let mut tracker = AlignmentTracker::default();
        tracker.observe(&block(&[100]), &[], 0, 960, 1, 7);
        assert_eq!(tracker.state(), AlignmentState::Locked);
        let action = tracker.observe(&block(&[]), &[cont(100, Some(0.2))], 960, 960, 1, 7);
        assert!(matches!(action, AlignmentAction::Contradiction { .. }));
        assert_eq!(tracker.state(), AlignmentState::Searching);
    }

    #[test]
    fn a_block_outside_every_segment_is_not_a_contradiction() {
        let mut tracker = AlignmentTracker::default();
        tracker.observe(&block(&[100]), &[], 0, 960, 1, 7);
        let action = tracker.observe(&block(&[]), &[cont(100, None)], 960, 960, 1, 7);
        assert_eq!(action, AlignmentAction::None);
        assert_eq!(tracker.state(), AlignmentState::Locked);
    }

    #[test]
    fn revision_or_first_raw_change_clears_the_candidates() {
        let mut tracker = AlignmentTracker::default();
        tracker.observe(&block(&[100, 200]), &[], 0, 960, 1, 7);
        assert!(matches!(tracker.expire(2, 7), AlignmentAction::Cleared));
        assert_eq!(tracker.candidate_count(), 0);
        tracker.observe(&block(&[100, 200]), &[], 0, 960, 2, 7);
        assert!(matches!(tracker.expire(2, 8), AlignmentAction::Cleared));
        assert_eq!(tracker.candidate_count(), 0);
    }

    #[test]
    fn a_new_candidate_is_never_created_from_the_hint() {
        let mut tracker = AlignmentTracker::default();
        // No block candidate set and no continuation can name a zero.
        let action = tracker.observe(&BlockCandidateSet::default(), &[], 0, 960, 1, 7);
        assert_eq!(action, AlignmentAction::None);
        assert_eq!(tracker.candidate_count(), 0);
    }

    #[test]
    fn an_ambiguous_set_never_locks_even_when_it_scores_better() {
        let mut tracker = AlignmentTracker::default();
        tracker.observe(&block(&[100, 200]), &[], 0, 960, 1, 7);
        let action = tracker.observe(
            &block(&[100, 200]),
            &[cont(100, Some(1.0)), cont(200, Some(0.9995))],
            960,
            960,
            1,
            7,
        );
        assert_eq!(action, AlignmentAction::None);
        assert_eq!(tracker.candidate_count(), 2);
        assert_ne!(tracker.state(), AlignmentState::Locked);
    }

    #[test]
    fn more_than_the_candidate_cap_is_ambiguous_not_truncated() {
        let mut set = BlockCandidateSet::default();
        for zero in 0..=MAX_ALIGNMENT_CANDIDATES as i64 {
            assert!(
                set.push(BlockCandidate {
                    zero,
                    take: 1,
                    support_windows: 1
                }) || set.overflowed()
            );
        }
        let mut tracker = AlignmentTracker::default();
        let action = tracker.observe(&set, &[], 0, 960, 1, 7);
        assert_eq!(action, AlignmentAction::None);
        assert!(tracker.overflowed());
        assert_eq!(tracker.candidate_count(), 0);
    }
}
