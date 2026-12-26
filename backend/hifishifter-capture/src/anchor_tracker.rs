//! Anchor position-proof candidate state machine.
//!
//! A proof names `project_zero` (where feed frame 0 lives). Before confirmation a
//! candidate must be corroborated by every following block: the continuation at
//! `zero + frames_before` must still match the capture tape. A contradiction
//! rejects the candidate immediately; a block outside the capture tape is only a
//! miss and ages the candidate out after the grace window.
//!
//! This module is pure: no atomics, no I/O. Playback snapshots the per-stream
//! candidate into it, observes one block, and writes the candidate back.

use crate::anchor_proof::{
    AnchorProof, AnchorProofKind, ANCHOR_PROOF_CONFIRM_BLOCKS, ANCHOR_PROOF_CONFIRM_FRAMES,
    ANCHOR_PROOF_GRACE_FRAMES, ANCHOR_PROOF_MIN_FRAMES, ANCHOR_PROOF_MIN_NCC,
};

/// Continuation correlation required after a candidate starts.
const CONTINUATION_MIN_NCC: f32 = crate::anchor_proof::ANCHOR_CONTINUATION_MIN_NCC;

/// A live anchor candidate. None of these fields is written into the committed
/// anchor atomics until the action is `Confirmed`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnchorProofCandidate {
    /// Project frame for feed frame 0.
    pub zero: i64,
    /// Which legal proof established the candidate.
    pub kind: AnchorProofKind,
    /// Capture take that supplied the proof (diagnostic / map identity).
    pub take: u64,
    /// Number of independent supporting blocks.
    pub support_blocks: u32,
    /// Sum of the frames in those supporting blocks.
    pub support_frames: u32,
    /// `frames_before` of the first supporting block.
    pub first_evidence_before: i64,
    /// Feed frame immediately after the latest supporting block.
    pub last_evidence_end: i64,
    /// Blocks observed while live that gave no comparable evidence.
    pub misses: u32,
    /// Project-map revision this candidate belongs to.
    pub revision: u64,
    /// `first_raw` of the feed this candidate belongs to.
    pub first_raw: i64,
}

impl AnchorProofCandidate {
    pub fn from_proof(proof: &AnchorProof, revision: u64, first_raw: i64) -> Self {
        Self {
            zero: proof.project_zero,
            kind: proof.kind,
            take: proof.take,
            support_blocks: 1,
            support_frames: proof.frames,
            first_evidence_before: proof.frames_before,
            last_evidence_end: proof.frames_before.saturating_add(proof.frames as i64),
            misses: 0,
            revision,
            first_raw,
        }
    }

    fn confirmable(&self) -> bool {
        self.support_blocks >= ANCHOR_PROOF_CONFIRM_BLOCKS
            && self.support_frames >= ANCHOR_PROOF_CONFIRM_FRAMES
    }
}

/// Why a candidate was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorRejectReason {
    ContinuationMismatch,
    Replaced,
    Expired,
    Stale,
}

impl AnchorRejectReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ContinuationMismatch => "continuation-mismatch",
            Self::Replaced => "replaced",
            Self::Expired => "expired",
            Self::Stale => "stale",
        }
    }
}

/// What changed after one observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorProofAction {
    None,
    Started {
        candidate: AnchorProofCandidate,
    },
    Advanced {
        candidate: AnchorProofCandidate,
    },
    Replaced {
        previous: AnchorProofCandidate,
        candidate: AnchorProofCandidate,
    },
    Confirmed {
        candidate: AnchorProofCandidate,
        previous: Option<AnchorProofCandidate>,
        fast: bool,
    },
    Rejected {
        candidate: AnchorProofCandidate,
        reason: AnchorRejectReason,
    },
    Expired {
        previous: AnchorProofCandidate,
    },
    Cleared {
        previous: AnchorProofCandidate,
    },
}

/// Pure per-stream proof tracker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnchorProofTracker {
    candidate: Option<AnchorProofCandidate>,
}

impl AnchorProofTracker {
    pub fn from_candidate(candidate: Option<AnchorProofCandidate>) -> Self {
        Self { candidate }
    }

    pub fn candidate(&self) -> Option<AnchorProofCandidate> {
        self.candidate
    }

    /// Drop a candidate whose map revision / feed identity changed, or whose last
    /// evidence is older than the grace window.
    pub fn expire(
        &mut self,
        frames_before: Option<i64>,
        revision: u64,
        first_raw: i64,
    ) -> AnchorProofAction {
        let Some(candidate) = self.candidate else {
            return AnchorProofAction::None;
        };
        if candidate.revision != revision || candidate.first_raw != first_raw {
            self.candidate = None;
            return AnchorProofAction::Cleared {
                previous: candidate,
            };
        }
        if let Some(frames_before) = frames_before {
            if frames_before
                > candidate
                    .last_evidence_end
                    .saturating_add(ANCHOR_PROOF_GRACE_FRAMES)
            {
                self.candidate = None;
                return AnchorProofAction::Expired {
                    previous: candidate,
                };
            }
        }
        AnchorProofAction::None
    }

    /// Observe one block. `proof` is a fresh legal position proof; `continuation`
    /// is the sample NCC at the live candidate's `zero + frames_before` (None =
    /// no comparable evidence).
    #[allow(clippy::too_many_arguments)]
    pub fn observe(
        &mut self,
        proof: Option<AnchorProof>,
        continuation: Option<f32>,
        frames_before: i64,
        frames: u32,
        revision: u64,
        first_raw: i64,
        fast_enabled: bool,
    ) -> AnchorProofAction {
        let expiry = self.expire(Some(frames_before), revision, first_raw);
        if let Some(proof) = proof {
            if let Some(candidate) = self.candidate {
                if candidate.zero == proof.project_zero {
                    if frames_before < candidate.last_evidence_end {
                        return AnchorProofAction::None;
                    }
                    let mut advanced = candidate;
                    advanced.support_blocks = advanced.support_blocks.saturating_add(1);
                    advanced.support_frames = advanced.support_frames.saturating_add(proof.frames);
                    advanced.last_evidence_end = frames_before.saturating_add(proof.frames as i64);
                    if advanced.confirmable() {
                        self.candidate = None;
                        return AnchorProofAction::Confirmed {
                            candidate: advanced,
                            previous: None,
                            fast: false,
                        };
                    }
                    self.candidate = Some(advanced);
                    return AnchorProofAction::Advanced {
                        candidate: advanced,
                    };
                }
            }
            let previous = match expiry {
                AnchorProofAction::Expired { previous }
                | AnchorProofAction::Cleared { previous } => Some(previous),
                _ => self.candidate.take(),
            };
            let candidate = AnchorProofCandidate::from_proof(&proof, revision, first_raw);
            if fast_enabled && is_strong_proof(&proof) {
                self.candidate = None;
                return AnchorProofAction::Confirmed {
                    candidate,
                    previous,
                    fast: true,
                };
            }
            self.candidate = Some(candidate);
            return match previous {
                Some(previous) => AnchorProofAction::Replaced {
                    previous,
                    candidate,
                },
                None => AnchorProofAction::Started { candidate },
            };
        }
        match expiry {
            AnchorProofAction::None => {}
            action => return action,
        }
        let Some(candidate) = self.candidate.as_mut() else {
            return AnchorProofAction::None;
        };
        match continuation {
            Some(ncc) if ncc >= CONTINUATION_MIN_NCC => {
                if frames_before < candidate.last_evidence_end {
                    return AnchorProofAction::None;
                }
                candidate.support_blocks = candidate.support_blocks.saturating_add(1);
                candidate.support_frames = candidate.support_frames.saturating_add(frames);
                candidate.last_evidence_end = frames_before.saturating_add(frames as i64);
                if candidate.confirmable() {
                    let confirmed = *candidate;
                    self.candidate = None;
                    AnchorProofAction::Confirmed {
                        candidate: confirmed,
                        previous: None,
                        fast: false,
                    }
                } else {
                    AnchorProofAction::Advanced {
                        candidate: *candidate,
                    }
                }
            }
            Some(_) => {
                let candidate = *candidate;
                self.candidate = None;
                AnchorProofAction::Rejected {
                    candidate,
                    reason: AnchorRejectReason::ContinuationMismatch,
                }
            }
            None => {
                candidate.misses = candidate.misses.saturating_add(1);
                AnchorProofAction::None
            }
        }
    }
}

/// Whether the one-block strong-proof confirmation is enabled.
/// `HFS_CAPTURE_ANCHOR_FAST=0` turns it off for A/B.
pub fn fast_confirm_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("HFS_CAPTURE_ANCHOR_FAST")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0") | Some("false") | Some("off")
        )
    })
}

fn is_strong_proof(proof: &AnchorProof) -> bool {
    proof.ncc >= ANCHOR_PROOF_MIN_NCC && proof.frames as usize >= ANCHOR_PROOF_MIN_FRAMES
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proof(zero: i64, ncc: f32, frames: u32) -> AnchorProof {
        AnchorProof {
            kind: AnchorProofKind::Hint,
            project_zero: zero,
            frames_before: 0,
            frames,
            offset_in_block: 0,
            ncc,
            take: 1,
        }
    }

    #[test]
    fn a_strong_proof_confirms_in_one_block() {
        let mut tracker = AnchorProofTracker::default();
        let action = tracker.observe(Some(proof(0, 1.0, 960)), None, 0, 960, 1, 7, true);
        assert!(matches!(
            action,
            AnchorProofAction::Confirmed {
                fast: true,
                previous: None,
                ..
            }
        ));
        assert!(tracker.candidate().is_none());
    }

    #[test]
    fn a_proof_with_weak_ncc_needs_two_blocks() {
        let mut tracker = AnchorProofTracker::default();
        let action = tracker.observe(Some(proof(0, 0.995, 960)), None, 0, 960, 1, 7, true);
        assert!(matches!(action, AnchorProofAction::Started { .. }));
        let action = tracker.observe(None, Some(0.999), 960, 960, 1, 7, true);
        assert!(matches!(
            action,
            AnchorProofAction::Confirmed { fast: false, .. }
        ));
    }

    #[test]
    fn fast_confirmation_can_be_disabled() {
        let mut tracker = AnchorProofTracker::default();
        let action = tracker.observe(Some(proof(0, 1.0, 960)), None, 0, 960, 1, 7, false);
        assert!(matches!(action, AnchorProofAction::Started { .. }));
        let action = tracker.observe(None, Some(1.0), 960, 960, 1, 7, false);
        assert!(matches!(
            action,
            AnchorProofAction::Confirmed { fast: false, .. }
        ));
    }

    #[test]
    fn a_hint_proof_requires_continuation_and_a_mismatch_rejects() {
        let mut tracker = AnchorProofTracker::default();
        tracker.observe(Some(proof(100, 0.995, 960)), None, 0, 960, 1, 7, true);
        let action = tracker.observe(None, Some(0.2), 960, 960, 1, 7, true);
        assert!(matches!(
            action,
            AnchorProofAction::Rejected {
                reason: AnchorRejectReason::ContinuationMismatch,
                ..
            }
        ));
        assert!(tracker.candidate().is_none());
    }

    #[test]
    fn a_clip_boundary_proof_requires_continuation() {
        let mut proof = proof(0, 0.995, 960);
        proof.kind = AnchorProofKind::ClipBoundary;
        let mut tracker = AnchorProofTracker::default();
        tracker.observe(Some(proof), None, 0, 960, 1, 7, true);
        let action = tracker.observe(None, Some(0.1), 960, 960, 1, 7, true);
        assert!(matches!(action, AnchorProofAction::Rejected { .. }));
    }

    #[test]
    fn no_evidence_never_starts_a_candidate() {
        let mut tracker = AnchorProofTracker::default();
        assert_eq!(
            tracker.observe(None, None, 0, 960, 1, 7, true),
            AnchorProofAction::None
        );
        assert!(tracker.candidate().is_none());
    }

    #[test]
    fn a_candidate_ages_out_without_evidence() {
        let mut tracker = AnchorProofTracker::default();
        tracker.observe(Some(proof(0, 0.995, 960)), None, 0, 960, 1, 7, true);
        let action = tracker.observe(
            None,
            None,
            960 + ANCHOR_PROOF_GRACE_FRAMES + 1,
            960,
            1,
            7,
            true,
        );
        assert!(matches!(action, AnchorProofAction::Expired { .. }));
        assert!(tracker.candidate().is_none());
    }

    #[test]
    fn a_new_proof_for_a_different_zero_replaces_the_candidate() {
        let mut tracker = AnchorProofTracker::default();
        tracker.observe(Some(proof(100, 0.995, 960)), None, 0, 960, 1, 7, true);
        let action = tracker.observe(Some(proof(200, 0.995, 960)), None, 960, 960, 1, 7, true);
        assert!(matches!(action, AnchorProofAction::Replaced { .. }));
        assert_eq!(tracker.candidate().unwrap().zero, 200);
    }

    #[test]
    fn revision_and_first_raw_changes_clear_the_candidate() {
        let mut tracker = AnchorProofTracker::default();
        tracker.observe(Some(proof(0, 0.995, 960)), None, 0, 960, 1, 7, true);
        assert!(matches!(
            tracker.expire(None, 2, 7),
            AnchorProofAction::Cleared { .. }
        ));
        assert!(tracker.candidate().is_none());
        tracker.observe(Some(proof(0, 0.995, 960)), None, 0, 960, 1, 7, true);
        assert!(matches!(
            tracker.expire(None, 1, 8),
            AnchorProofAction::Cleared { .. }
        ));
    }

    #[test]
    fn overlapping_evidence_is_not_independent() {
        let mut tracker = AnchorProofTracker::default();
        tracker.observe(Some(proof(0, 0.995, 960)), None, 0, 960, 1, 7, true);
        assert_eq!(
            tracker.observe(Some(proof(0, 0.995, 960)), None, 0, 960, 1, 7, true),
            AnchorProofAction::None
        );
        assert_eq!(tracker.candidate().unwrap().support_blocks, 1);
    }
}
