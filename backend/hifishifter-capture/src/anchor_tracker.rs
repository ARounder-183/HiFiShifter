//! Content-only anchor candidate state machine.
//!
//! The probe's `Ambiguous` outcome means "this block is not unique enough to name a
//! position". It is a diagnostic, never evidence: a repeated phrase can produce the
//! same ambiguous best offset on several adjacent blocks, and treating those blocks
//! as mutual confirmation locks the feed onto a false anchor.
//!
//! This module is pure: it owns no atomics and does no I/O. The playback layer
//! snapshots the per-stream candidate into this tracker, observes one block, and
//! writes the resulting candidate back. Keeping the transition rules here makes them
//! testable without an audio callback or a host.

use crate::anchor_probe::{ProbeOutcome, ProbeVerdict, PROBE_MIN_FRAMES};
use crate::project_map::FeedAnchor;

/// Number of independent `Content` blocks required to confirm a candidate.
pub const CONTENT_CONFIRM_BLOCKS: u32 = 2;
/// Minimum total frames across the confirming `Content` blocks.
pub const CONTENT_CONFIRM_FRAMES: u32 = 1024;
/// A candidate with no new `Content` evidence for this long is discarded.
pub const CANDIDATE_GRACE_FRAMES: i64 = 12_000;
/// Refinement noise tolerance when comparing two `Content` zeros.
pub const CONTENT_ZERO_TOLERANCE_FRAMES: i64 = 2;
/// Strict hint-corroborated fast path: minimum score.
pub const FAST_CONFIRM_MIN_SCORE: f32 = 0.95;
/// Strict hint-corroborated fast path: minimum `score - second`.
pub const FAST_CONFIRM_MIN_MARGIN: f32 = 0.20;

/// A live content-anchor candidate. All fields are evidence about the same
/// candidate zero; none of them is written into the committed anchor atomics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContentAnchorCandidate {
    /// Refined project frame for feed frame 0.
    pub zero: i64,
    /// Number of independent `Content` blocks supporting this zero.
    pub support_blocks: u32,
    /// Sum of the frames in those `Content` blocks.
    pub support_frames: u32,
    /// `frames_before` of the first supporting `Content` block.
    pub first_evidence_before: i64,
    /// Feed frame immediately after the latest supporting `Content` block.
    pub last_evidence_end: i64,
    /// Blocks observed while the candidate was live that gave no evidence.
    pub misses: u32,
    /// Project-map revision this candidate belongs to.
    pub revision: u64,
    /// `first_raw` of the feed this candidate belongs to.
    pub first_raw: i64,
}

impl ContentAnchorCandidate {
    /// Build the first candidate from one `Content` block.
    pub fn from_content(
        zero: i64,
        frames_before: i64,
        frames: u32,
        revision: u64,
        first_raw: i64,
    ) -> Self {
        Self {
            zero,
            support_blocks: 1,
            support_frames: frames,
            first_evidence_before: frames_before,
            last_evidence_end: frames_before.saturating_add(frames as i64),
            misses: 0,
            revision,
            first_raw,
        }
    }

    fn confirmable(&self) -> bool {
        self.support_blocks >= CONTENT_CONFIRM_BLOCKS
            && self.support_frames >= CONTENT_CONFIRM_FRAMES
    }
}

/// What changed in the tracker after one observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContentAnchorAction {
    /// No candidate state change.
    None,
    /// First `Content` evidence at this zero.
    Started { candidate: ContentAnchorCandidate },
    /// Another independent `Content` block at the same zero.
    Advanced { candidate: ContentAnchorCandidate },
    /// New `Content` evidence replaced an older candidate.
    Replaced {
        previous: ContentAnchorCandidate,
        candidate: ContentAnchorCandidate,
    },
    /// The candidate met the confirmation thresholds.
    Confirmed { candidate: ContentAnchorCandidate },
    /// No evidence for too long; the candidate was dropped.
    Expired { previous: ContentAnchorCandidate },
    /// Revision or `first_raw` changed; the candidate was dropped.
    Cleared { previous: ContentAnchorCandidate },
}

/// Pure per-stream candidate tracker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContentAnchorTracker {
    candidate: Option<ContentAnchorCandidate>,
}

impl ContentAnchorTracker {
    pub fn from_candidate(candidate: Option<ContentAnchorCandidate>) -> Self {
        Self { candidate }
    }

    pub fn candidate(&self) -> Option<ContentAnchorCandidate> {
        self.candidate
    }

    /// Drop a candidate whose map revision / feed identity changed, or whose last
    /// `Content` evidence is older than [`CANDIDATE_GRACE_FRAMES`].
    pub fn expire(
        &mut self,
        frames_before: Option<i64>,
        revision: u64,
        first_raw: i64,
    ) -> ContentAnchorAction {
        let Some(candidate) = self.candidate else {
            return ContentAnchorAction::None;
        };
        if candidate.revision != revision || candidate.first_raw != first_raw {
            self.candidate = None;
            return ContentAnchorAction::Cleared {
                previous: candidate,
            };
        }
        if let Some(frames_before) = frames_before {
            if frames_before
                > candidate
                    .last_evidence_end
                    .saturating_add(CANDIDATE_GRACE_FRAMES)
            {
                self.candidate = None;
                return ContentAnchorAction::Expired {
                    previous: candidate,
                };
            }
        }
        ContentAnchorAction::None
    }

    /// Observe one feed block.
    ///
    /// `content_zero` is `Some` only for `ProbeOutcome::Content` whose best offset
    /// maps onto a project segment. Every other outcome passes `None`: it may age a
    /// candidate out, but it never creates or confirms one and never clears a live
    /// candidate.
    pub fn observe(
        &mut self,
        content_zero: Option<i64>,
        frames_before: i64,
        frames: u32,
        revision: u64,
        first_raw: i64,
    ) -> ContentAnchorAction {
        let expired = self.expire(Some(frames_before), revision, first_raw);
        let Some(zero) = content_zero else {
            if expired != ContentAnchorAction::None {
                return expired;
            }
            if let Some(candidate) = self.candidate.as_mut() {
                candidate.misses = candidate.misses.saturating_add(1);
            }
            return ContentAnchorAction::None;
        };

        if let Some(candidate) = self.candidate.as_mut() {
            if zero.abs_diff(candidate.zero) <= CONTENT_ZERO_TOLERANCE_FRAMES as u64 {
                // Re-observing an overlapping block is not independent evidence.
                if frames_before < candidate.last_evidence_end {
                    return ContentAnchorAction::None;
                }
                candidate.support_blocks = candidate.support_blocks.saturating_add(1);
                candidate.support_frames = candidate.support_frames.saturating_add(frames);
                candidate.last_evidence_end = frames_before.saturating_add(frames as i64);
                if candidate.confirmable() {
                    let confirmed = *candidate;
                    self.candidate = None;
                    return ContentAnchorAction::Confirmed {
                        candidate: confirmed,
                    };
                }
                return ContentAnchorAction::Advanced {
                    candidate: *candidate,
                };
            }
        }

        let previous = match expired {
            ContentAnchorAction::Expired { previous }
            | ContentAnchorAction::Cleared { previous } => Some(previous),
            _ => self.candidate.take(),
        };
        let candidate =
            ContentAnchorCandidate::from_content(zero, frames_before, frames, revision, first_raw);
        self.candidate = Some(candidate);
        match previous {
            Some(previous) => ContentAnchorAction::Replaced {
                previous,
                candidate,
            },
            None => ContentAnchorAction::Started { candidate },
        }
    }
}

/// Whether the strict hint-corroborated fast path is enabled.
///
/// It is not "trust the hint": it still requires a unique `Content` verdict whose
/// refined zero happens to equal the hint, with a stronger score and margin than the
/// ordinary candidate threshold. `HFS_CAPTURE_ANCHOR_FAST=0` turns it off for A/B.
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

/// Strict single-block confirmation: the content verdict is unique, high-confidence,
/// and its refined zero equals the hint. This is only allowed when no candidate is
/// already live (the tracker's Idle state).
pub fn strict_hint_match(
    verdict: &ProbeVerdict,
    anchor: &FeedAnchor,
    hint: i64,
    block_frames: usize,
) -> bool {
    verdict.outcome == ProbeOutcome::Content
        && verdict.score >= FAST_CONFIRM_MIN_SCORE
        && verdict.score - verdict.second >= FAST_CONFIRM_MIN_MARGIN
        && verdict.offset == hint
        && anchor.project_zero == hint
        && verdict.frames >= PROBE_MIN_FRAMES
        && block_frames >= PROBE_MIN_FRAMES
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project_map::AnchorSource;

    #[test]
    fn two_content_blocks_at_the_same_zero_confirm() {
        let mut tracker = ContentAnchorTracker::default();
        assert!(matches!(
            tracker.observe(Some(0), 0, 960, 1, 7),
            ContentAnchorAction::Started { .. }
        ));
        assert!(matches!(
            tracker.observe(Some(0), 960, 960, 1, 7),
            ContentAnchorAction::Confirmed { .. }
        ));
        assert!(
            tracker.candidate().is_none(),
            "confirmed candidate is consumed"
        );
    }

    #[test]
    fn no_evidence_never_starts_or_confirms_a_candidate() {
        let mut tracker = ContentAnchorTracker::default();
        assert_eq!(
            tracker.observe(None, 0, 960, 1, 7),
            ContentAnchorAction::None
        );
        assert!(tracker.candidate().is_none());
    }

    #[test]
    fn no_evidence_does_not_clear_a_content_candidate() {
        let mut tracker = ContentAnchorTracker::default();
        tracker.observe(Some(0), 0, 960, 1, 7);
        assert_eq!(
            tracker.observe(None, 960, 960, 1, 7),
            ContentAnchorAction::None
        );
        assert_eq!(tracker.candidate().unwrap().support_blocks, 1);
        assert!(matches!(
            tracker.observe(Some(0), 1920, 960, 1, 7),
            ContentAnchorAction::Confirmed { .. }
        ));
    }

    #[test]
    fn a_candidate_ages_out_without_evidence() {
        let mut tracker = ContentAnchorTracker::default();
        tracker.observe(Some(0), 0, 960, 1, 7);
        let action = tracker.observe(None, 960 + CANDIDATE_GRACE_FRAMES + 1, 960, 1, 7);
        assert!(matches!(action, ContentAnchorAction::Expired { .. }));
        assert!(tracker.candidate().is_none());
    }

    #[test]
    fn a_different_content_zero_replaces_the_candidate() {
        let mut tracker = ContentAnchorTracker::default();
        tracker.observe(Some(100), 0, 960, 1, 7);
        let action = tracker.observe(Some(200), 960, 960, 1, 7);
        assert!(matches!(action, ContentAnchorAction::Replaced { .. }));
        assert_eq!(tracker.candidate().unwrap().zero, 200);
    }

    #[test]
    fn overlapping_content_is_not_independent_evidence() {
        let mut tracker = ContentAnchorTracker::default();
        tracker.observe(Some(0), 0, 960, 1, 7);
        assert_eq!(
            tracker.observe(Some(0), 0, 960, 1, 7),
            ContentAnchorAction::None
        );
        assert_eq!(tracker.candidate().unwrap().support_blocks, 1);
    }

    #[test]
    fn revision_and_first_raw_changes_clear_the_candidate() {
        let mut tracker = ContentAnchorTracker::default();
        tracker.observe(Some(0), 0, 960, 1, 7);
        assert!(matches!(
            tracker.expire(None, 2, 7),
            ContentAnchorAction::Cleared { .. }
        ));
        assert!(tracker.candidate().is_none());
        tracker.observe(Some(0), 0, 960, 1, 7);
        assert!(matches!(
            tracker.expire(None, 1, 8),
            ContentAnchorAction::Cleared { .. }
        ));
    }

    #[test]
    fn support_frames_must_reach_the_confirmation_threshold() {
        let mut tracker = ContentAnchorTracker::default();
        tracker.observe(Some(0), 0, 400, 1, 7);
        assert!(matches!(
            tracker.observe(Some(0), 400, 400, 1, 7),
            ContentAnchorAction::Advanced { .. }
        ));
    }

    #[test]
    fn strict_hint_match_requires_a_unique_content_verdict_at_the_hint() {
        let anchor = FeedAnchor {
            project_zero: 0,
            feed_end: 10_000,
            take: 1,
            source: AnchorSource::Content,
        };
        let good = ProbeVerdict {
            outcome: ProbeOutcome::Content,
            offset: 0,
            score: 1.0,
            second: 0.1,
            second_offset: 0,
            frames: PROBE_MIN_FRAMES,
        };
        assert!(strict_hint_match(&good, &anchor, 0, PROBE_MIN_FRAMES));
        let mut wrong = good;
        wrong.offset = 1;
        assert!(!strict_hint_match(&wrong, &anchor, 0, PROBE_MIN_FRAMES));
        let mut weak = good;
        weak.second = 0.9;
        assert!(!strict_hint_match(&weak, &anchor, 0, PROBE_MIN_FRAMES));
    }
}
