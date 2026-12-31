//! Exhaustive tape content index and per-block alignment candidates.
//!
//! The captured tape is a read-only dictionary: a window of `TAPE_WINDOW`
//! samples names every tape position where that exact window occurs.  There is
//! no top-k list, no score ranking and no approximation.  A feed block is
//! turned into a small set of possible `project_zero` values; only a singleton
//! candidate set may become an anchor.
//!
//! The index is immutable after publication and is only queried from the audio
//! thread through shared references.  All per-block scratch storage is a fixed
//! stack array: queries do not allocate and do not take locks.

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use crate::project_map::ProjectMapSegment;

/// Number of samples in one dictionary window.
pub const TAPE_WINDOW: usize = 512;
/// Offset step used to take several windows from one block.
pub const TAPE_WINDOW_STEP: usize = 128;
/// Above this size the optional index is not built; the safe answer is no
/// candidate (passthrough), never a scored search.
pub const MAX_INDEX_FRAMES: usize = 2_000_000;
/// Maximum number of candidates a block may carry before it is explicitly
/// ambiguous.  This is a safety valve, not a top-k selection.
pub const MAX_BLOCK_CANDIDATES: usize = 8;
/// Silent windows are never evidence: they occur everywhere.
pub const WINDOW_MIN_RMS: f32 = 1e-4;
/// Sample-level agreement required for candidate validation and continuation.
pub const MATCH_MIN_NCC: f32 = 0.999;

/// The sample view shared by the capture tape and the render snapshot.
pub trait TapeSamples: Send + Sync {
    /// Project frame of sample 0.
    fn origin(&self) -> i64;
    fn left(&self) -> &[f32];
    /// Empty = identical to the left plane (mono storage).
    fn right(&self) -> &[f32];
    /// Project-frame intervals really owned by this tape. Empty = all of it.
    fn covered(&self) -> &[Range<i64>];

    /// Number of samples visible in both planes.
    fn frames(&self) -> usize {
        if self.right().is_empty() {
            self.left().len()
        } else {
            self.left().len().min(self.right().len())
        }
    }

    /// Mono mix used by the index: `(L + R) / 2` (or left when mono).
    fn mono(&self, index: usize) -> f32 {
        let left = self.left()[index];
        let right = if self.right().is_empty() {
            left
        } else {
            self.right()[index]
        };
        (left + right) * 0.5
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

    pub fn mono(&self, index: usize) -> f32 {
        let left = self.left[index];
        let right = if self.right.is_empty() {
            left
        } else {
            self.right[index]
        };
        (left + right) * 0.5
    }

    /// RMS of the whole block (diagnostic classification only).
    pub fn rms(&self) -> f32 {
        let frames = self.frames();
        if frames == 0 {
            return 0.0;
        }
        let mut sum = 0.0_f64;
        for index in 0..frames {
            let value = f64::from(self.mono(index));
            sum += value * value;
        }
        (sum / frames as f64).sqrt() as f32
    }
}

/// A published tape probe: the sample view plus its optional content index.
///
/// Both fields belong to the same publication generation.  If the index is
/// unavailable (tape too large / too short), lookups answer no candidate and
/// the feed safely stays on passthrough.
pub struct TapeProbe {
    pub samples: Arc<dyn TapeSamples>,
    pub index: Option<Arc<TapeIndex>>,
}

impl TapeProbe {
    pub fn new(samples: Arc<dyn TapeSamples>) -> Option<TapeProbe> {
        if samples.frames() == 0 {
            return None;
        }
        let index = TapeIndex::build(samples.as_ref()).map(Arc::new);
        Some(TapeProbe { samples, index })
    }
}

/// `HFS_CAPTURE_ALIGN=off` (legacy alias `HFS_CAPTURE_PROBE=off`): disable
/// tape-index alignment for A/B.  Auto then has no pinned anchor, exactly like
/// any other block without evidence.
pub fn alignment_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let value = std::env::var("HFS_CAPTURE_ALIGN")
            .ok()
            .or_else(|| std::env::var("HFS_CAPTURE_PROBE").ok());
        !matches!(
            value.as_deref().map(str::trim),
            Some("off") | Some("0") | Some("false")
        )
    })
}

/// One zero hypothesis supported by at least one exact window occurrence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockCandidate {
    /// Project frame for feed frame 0.
    pub zero: i64,
    /// Capture take containing the matched tape position.
    pub take: u64,
    /// Number of window offsets in this block that voted for this candidate.
    pub support_windows: u32,
}

/// The candidate set produced by one block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockCandidateSet {
    candidates: [BlockCandidate; MAX_BLOCK_CANDIDATES],
    len: u8,
    overflow: bool,
    usable_windows: u32,
    window_hits: u64,
}

impl BlockCandidateSet {
    pub fn candidate_count(&self) -> usize {
        self.len as usize
    }

    pub fn candidates(&self) -> &[BlockCandidate] {
        &self.candidates[..self.len as usize]
    }

    pub fn is_empty(&self) -> bool {
        self.candidate_count() == 0
    }

    pub fn overflowed(&self) -> bool {
        self.overflow
    }

    pub fn usable_windows(&self) -> u32 {
        self.usable_windows
    }

    pub fn window_hits(&self) -> u64 {
        self.window_hits
    }

    pub fn is_ambiguous(&self) -> bool {
        self.overflow || self.candidate_count() > 1
    }

    /// Add a candidate.  Returns `false` when the fixed cap is full; the set
    /// is then marked ambiguous and must not be treated as a complete list.
    pub fn push(&mut self, candidate: BlockCandidate) -> bool {
        let index = self.len as usize;
        if index >= MAX_BLOCK_CANDIDATES {
            self.overflow = true;
            return false;
        }
        self.candidates[index] = candidate;
        self.len += 1;
        true
    }
}

/// Immutable exhaustive index over a captured tape's mono mix.
pub struct TapeIndex {
    origin: i64,
    frames: usize,
    mono: Vec<f32>,
    keys: Vec<u32>,
    sa: Vec<u32>,
    covered: Vec<Range<i64>>,
}

impl TapeIndex {
    /// Build the suffix array on a non-audio thread.
    pub fn build(samples: &dyn TapeSamples) -> Option<TapeIndex> {
        let frames = samples.frames();
        if !(TAPE_WINDOW..=MAX_INDEX_FRAMES).contains(&frames) {
            return None;
        }
        let origin = samples.origin();
        let mut mono = Vec::with_capacity(frames);
        let mut keys = Vec::with_capacity(frames);
        for index in 0..frames {
            let value = normalize_sample(samples.mono(index));
            mono.push(value);
            keys.push(f32_order_key(value));
        }
        let mut sa = build_suffix_array(&keys);
        let valid = valid_window_mask(origin, frames, samples.covered(), TAPE_WINDOW);
        sa.retain(|position| valid[*position as usize]);
        Some(TapeIndex {
            origin,
            frames,
            mono,
            keys,
            sa,
            covered: samples.covered().to_vec(),
        })
    }

    /// Every tape position whose first `TAPE_WINDOW` samples equal `window`.
    /// The slice is complete (no top-k); an empty slice means no occurrence.
    pub fn occurrences(&self, window: &[f32]) -> &[u32] {
        if window.len() < TAPE_WINDOW || self.sa.is_empty() {
            return &[];
        }
        let mut keys = [0u32; TAPE_WINDOW];
        for (index, value) in window[..TAPE_WINDOW].iter().enumerate() {
            keys[index] = f32_order_key(normalize_sample(*value));
        }
        self.occurrences_keys(&keys)
    }

    fn occurrences_keys(&self, target: &[u32; TAPE_WINDOW]) -> &[u32] {
        if self.sa.is_empty() {
            return &[];
        }
        let lower = self.lower_bound(target);
        let mut upper = lower;
        let mut hi = self.sa.len();
        while upper < hi {
            let mid = upper + (hi - upper) / 2;
            match self.cmp_suffix(self.sa[mid], target) {
                Ordering::Greater => hi = mid,
                _ => upper = mid + 1,
            }
        }
        &self.sa[lower..upper]
    }

    fn lower_bound(&self, target: &[u32; TAPE_WINDOW]) -> usize {
        let mut lo = 0usize;
        let mut hi = self.sa.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.cmp_suffix(self.sa[mid], target) == Ordering::Less {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn cmp_suffix(&self, position: u32, target: &[u32; TAPE_WINDOW]) -> Ordering {
        let start = position as usize;
        for (index, &key) in self.keys[start..start + TAPE_WINDOW].iter().enumerate() {
            match key.cmp(&target[index]) {
                Ordering::Equal => {}
                other => return other,
            }
        }
        Ordering::Equal
    }

    /// Turn one feed block into the complete set of zero hypotheses supported
    /// by exact window occurrences.  The candidate is validated over every
    /// covered sample of the block; a mismatch drops it.
    pub fn match_block(
        &self,
        block: &ProbeBlock<'_>,
        segments: &[ProjectMapSegment],
    ) -> BlockCandidateSet {
        let frames = block.frames();
        if frames < TAPE_WINDOW || self.sa.is_empty() {
            return BlockCandidateSet::default();
        }
        let mut votes = [BlockCandidate::default(); MAX_BLOCK_CANDIDATES];
        let mut vote_len = 0usize;
        let mut usable_windows = 0u32;
        let mut window_hits = 0u64;
        let mut overflow = false;
        let max_offset = frames - TAPE_WINDOW;
        let mut offset = 0usize;
        loop {
            let mut window = [0.0_f32; TAPE_WINDOW];
            let mut square_sum = 0.0_f64;
            for (index, slot) in window.iter_mut().enumerate() {
                let value = block.mono(offset + index);
                *slot = value;
                let wide = f64::from(value);
                square_sum += wide * wide;
            }
            let rms = (square_sum / TAPE_WINDOW as f64).sqrt() as f32;
            if rms.is_finite() && rms >= WINDOW_MIN_RMS {
                let mut target = [0u32; TAPE_WINDOW];
                for index in 0..TAPE_WINDOW {
                    target[index] = f32_order_key(normalize_sample(window[index]));
                }
                let occurrences = self.occurrences_keys(&target);
                if !occurrences.is_empty() {
                    usable_windows = usable_windows.saturating_add(1);
                    window_hits = window_hits.saturating_add(occurrences.len() as u64);
                    for &position in occurrences {
                        let tape_frame = position as i64;
                        let project_frame = self.origin.saturating_add(tape_frame);
                        let Some(take) = take_at(segments, project_frame) else {
                            continue;
                        };
                        let Some(zero) = self
                            .origin
                            .checked_add(tape_frame)
                            .and_then(|value| value.checked_sub(block.frames_before))
                            .and_then(|value| value.checked_sub(offset as i64))
                        else {
                            continue;
                        };
                        if let Some(candidate) = votes[..vote_len]
                            .iter_mut()
                            .find(|candidate| candidate.zero == zero && candidate.take == take)
                        {
                            candidate.support_windows = candidate.support_windows.saturating_add(1);
                        } else if vote_len < MAX_BLOCK_CANDIDATES {
                            votes[vote_len] = BlockCandidate {
                                zero,
                                take,
                                support_windows: 1,
                            };
                            vote_len += 1;
                        } else {
                            overflow = true;
                            break;
                        }
                    }
                }
            }
            if overflow || offset == max_offset {
                break;
            }
            offset = (offset + TAPE_WINDOW_STEP).min(max_offset);
        }
        if overflow {
            return BlockCandidateSet {
                candidates: [BlockCandidate::default(); MAX_BLOCK_CANDIDATES],
                len: 0,
                overflow: true,
                usable_windows,
                window_hits,
            };
        }
        let threshold = usable_windows.clamp(1, 2);
        let mut set = BlockCandidateSet {
            usable_windows,
            window_hits,
            ..BlockCandidateSet::default()
        };
        for candidate in &votes[..vote_len] {
            if candidate.support_windows < threshold {
                continue;
            }
            if self
                .continuation_ncc(block, candidate.zero, block.frames_before)
                .is_some_and(|ncc| ncc >= MATCH_MIN_NCC)
            {
                set.push(*candidate);
            }
        }
        set
    }

    /// Sample-level NCC at `zero + frames_before`, over every covered overlap
    /// between the block and the tape.  `None` means no comparable evidence.
    pub fn continuation_ncc(
        &self,
        block: &ProbeBlock<'_>,
        zero: i64,
        frames_before: i64,
    ) -> Option<f32> {
        let target = zero.checked_add(frames_before)?;
        self.correlation_at_target(block, target)
    }

    fn correlation_at_target(&self, block: &ProbeBlock<'_>, target: i64) -> Option<f32> {
        let frames = block.frames();
        if frames < 2 {
            return None;
        }
        let block_end = target.checked_add(frames as i64)?;
        let mut count = 0u64;
        let mut sum_a = 0.0_f64;
        let mut sum_b = 0.0_f64;
        let mut sum_aa = 0.0_f64;
        let mut sum_bb = 0.0_f64;
        let mut sum_ab = 0.0_f64;
        self.for_each_overlap(target, block_end, |block_offset, tape_index| {
            let a = f64::from(block.mono(block_offset));
            let b = f64::from(self.mono[tape_index]);
            count += 1;
            sum_a += a;
            sum_b += b;
            sum_aa += a * a;
            sum_bb += b * b;
            sum_ab += a * b;
        });
        if count < 2 {
            return None;
        }
        let n = count as f64;
        let covariance = sum_ab - sum_a * sum_b / n;
        let variance_a = sum_aa - sum_a * sum_a / n;
        let variance_b = sum_bb - sum_b * sum_b / n;
        let denominator = (variance_a * variance_b).sqrt();
        if denominator <= f64::EPSILON {
            None
        } else {
            Some((covariance / denominator) as f32)
        }
    }

    fn for_each_overlap(&self, target: i64, block_end: i64, mut visit: impl FnMut(usize, usize)) {
        let tape_end = self.origin.saturating_add(self.frames as i64);
        if self.covered.is_empty() {
            self.visit_range(self.origin, tape_end, target, block_end, &mut visit);
        } else {
            for range in &self.covered {
                self.visit_range(range.start, range.end, target, block_end, &mut visit);
            }
        }
    }

    fn visit_range(
        &self,
        range_start: i64,
        range_end: i64,
        target: i64,
        block_end: i64,
        visit: &mut impl FnMut(usize, usize),
    ) {
        let range_start = range_start.max(self.origin);
        let range_end = range_end.min(self.origin.saturating_add(self.frames as i64));
        let start = target.max(range_start);
        let end = block_end.min(range_end);
        if start >= end {
            return;
        }
        let block_offset = (start - target) as usize;
        let tape_index = (start - self.origin) as usize;
        let count = (end - start) as usize;
        for offset in 0..count {
            let block_at = block_offset + offset;
            let tape_at = tape_index + offset;
            if tape_at < self.frames {
                visit(block_at, tape_at);
            }
        }
    }
}

fn take_at(segments: &[ProjectMapSegment], project_frame: i64) -> Option<u64> {
    segments
        .iter()
        .find(|segment| {
            project_frame >= segment.project_start && project_frame < segment.project_end()
        })
        .map(|segment| segment.take)
}

fn normalize_sample(value: f32) -> f32 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

/// IEEE total-order key for f32, with `-0.0` normalised to `+0.0`.
fn f32_order_key(value: f32) -> u32 {
    let bits = if value == 0.0 { 0 } else { value.to_bits() };
    if bits & 0x8000_0000 == 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    }
}

fn valid_window_mask(
    origin: i64,
    frames: usize,
    covered: &[Range<i64>],
    window: usize,
) -> Vec<bool> {
    let mut mask = vec![false; frames];
    if frames < window {
        return mask;
    }
    if covered.is_empty() {
        for slot in &mut mask[..=frames - window] {
            *slot = true;
        }
        return mask;
    }
    let tape_end = origin.saturating_add(frames as i64);
    let mut ranges: Vec<(usize, usize)> = covered
        .iter()
        .filter_map(|range| {
            let start = range.start.max(origin);
            let end = range.end.min(tape_end);
            (end > start).then_some(((start - origin) as usize, (end - origin) as usize))
        })
        .collect();
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((start, end));
    }
    for (start, end) in merged {
        if end.saturating_sub(start) >= window {
            for slot in &mut mask[start..=end - window] {
                *slot = true;
            }
        }
    }
    mask
}

/// Prefix-doubling suffix array with counting sort over integer ranks.
fn build_suffix_array(keys: &[u32]) -> Vec<u32> {
    let n = keys.len();
    if n == 0 {
        return Vec::new();
    }
    let mut sa: Vec<u32> = (0..n as u32).collect();
    sa.sort_unstable_by_key(|position| keys[*position as usize]);
    let mut rank = vec![0u32; n];
    let mut classes = 1u32;
    for index in 1..n {
        if keys[sa[index] as usize] != keys[sa[index - 1] as usize] {
            classes += 1;
        }
        rank[sa[index] as usize] = classes - 1;
    }
    if classes == n as u32 {
        return sa;
    }
    let mut tmp = vec![0u32; n];
    let mut new_rank = vec![0u32; n];
    let mut counts = vec![0u32; n + 1];
    let mut step = 1usize;
    while step < n && classes < n as u32 {
        let max_key = classes as usize + 1;
        for count in &mut counts[..=max_key] {
            *count = 0;
        }
        for index in 0..n {
            let second = if index + step < n {
                rank[index + step] + 1
            } else {
                0
            };
            counts[second as usize] += 1;
        }
        prefix_counts(&mut counts[..=max_key]);
        for index in 0..n {
            let second = if index + step < n {
                rank[index + step] + 1
            } else {
                0
            } as usize;
            let at = counts[second] as usize;
            tmp[at] = index as u32;
            counts[second] += 1;
        }
        for count in &mut counts[..=max_key] {
            *count = 0;
        }
        for &index in &tmp {
            counts[rank[index as usize] as usize + 1] += 1;
        }
        prefix_counts(&mut counts[..=max_key]);
        for &index in &tmp {
            let first = rank[index as usize] as usize + 1;
            let at = counts[first] as usize;
            sa[at] = index;
            counts[first] += 1;
        }
        new_rank[sa[0] as usize] = 0;
        let mut new_classes = 1u32;
        for index in 1..n {
            let current = sa[index] as usize;
            let previous = sa[index - 1] as usize;
            let current_second = if current + step < n {
                rank[current + step] + 1
            } else {
                0
            };
            let previous_second = if previous + step < n {
                rank[previous + step] + 1
            } else {
                0
            };
            if rank[current] != rank[previous] || current_second != previous_second {
                new_classes += 1;
            }
            new_rank[current] = new_classes - 1;
        }
        std::mem::swap(&mut rank, &mut new_rank);
        classes = new_classes;
        step = step.saturating_mul(2);
    }
    sa
}

fn prefix_counts(counts: &mut [u32]) {
    let mut sum = 0u32;
    for count in counts.iter_mut() {
        let value = *count;
        *count = sum;
        sum = sum.saturating_add(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            origin: 768_000,
            left: noise(frames, 17),
            covered: Vec::new(),
        }
    }

    fn segment(tape_start: i64, tape_end: i64, project_start: i64, take: u64) -> ProjectMapSegment {
        ProjectMapSegment {
            tape_start,
            tape_end,
            project_start,
            take,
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
    fn a_unique_window_yields_one_zero_at_a_non_hop_offset() {
        let tape = tape(8_192);
        let index = TapeIndex::build(&tape).unwrap();
        let start = 2_983;
        let samples = tape.left[start..start + 960].to_vec();
        let set = index.match_block(&block(&samples, 0), &[segment(0, 8_192, tape.origin, 1)]);
        assert_eq!(set.candidate_count(), 1);
        assert_eq!(set.candidates()[0].zero, tape.origin + start as i64);
        assert_eq!(set.candidates()[0].take, 1);
    }

    #[test]
    fn a_repeated_window_yields_every_occurrence_not_a_best_one() {
        let mut left = noise(8_192, 19);
        let window = left[100..100 + TAPE_WINDOW].to_vec();
        left[4_000..4_000 + TAPE_WINDOW].copy_from_slice(&window);
        let tape = TestTape {
            origin: 0,
            left,
            covered: Vec::new(),
        };
        let index = TapeIndex::build(&tape).unwrap();
        let occurrences = index.occurrences(&tape.left[100..100 + TAPE_WINDOW]);
        assert!(occurrences.contains(&100));
        assert!(occurrences.contains(&4_000));
        assert_eq!(occurrences.len(), 2);
    }

    #[test]
    fn a_silent_window_is_never_a_candidate() {
        let tape = TestTape {
            origin: 0,
            left: vec![0.0; 4_096],
            covered: Vec::new(),
        };
        let index = TapeIndex::build(&tape).unwrap();
        let silent = vec![0.0_f32; 960];
        let set = index.match_block(&block(&silent, 0), &[segment(0, 4_096, 0, 1)]);
        assert!(set.is_empty());
    }

    #[test]
    fn a_block_that_straddles_a_segment_start_still_locates_itself() {
        let tape = tape(5_000);
        let index = TapeIndex::build(&tape).unwrap();
        let prefix = 300usize;
        let mut samples = noise(prefix, 5);
        samples.extend_from_slice(&tape.left[..960 - prefix]);
        let frames_before = tape.origin - prefix as i64;
        let set = index.match_block(
            &block(&samples, frames_before),
            &[segment(0, 5_000, tape.origin, 1)],
        );
        assert_eq!(set.candidate_count(), 1);
        assert_eq!(set.candidates()[0].zero, 0);
    }

    #[test]
    fn a_block_with_no_tape_content_yields_no_candidate() {
        let tape = tape(5_000);
        let index = TapeIndex::build(&tape).unwrap();
        let samples = noise(960, 99);
        let set = index.match_block(&block(&samples, 0), &[segment(0, 5_000, tape.origin, 1)]);
        assert!(set.is_empty());
    }

    #[test]
    fn a_window_crossing_a_coverage_hole_is_not_used() {
        let tape = TestTape {
            origin: 0,
            left: noise(4_096, 23),
            covered: vec![0..1_000, 1_500..3_000],
        };
        let index = TapeIndex::build(&tape).unwrap();
        let window = &tape.left[800..800 + TAPE_WINDOW];
        assert!(index.occurrences(window).is_empty());
    }

    #[test]
    fn a_candidate_names_its_take() {
        let tape = tape(5_000);
        let index = TapeIndex::build(&tape).unwrap();
        let samples = tape.left[2_600..2_600 + 960].to_vec();
        let segments = [
            segment(0, 2_500, tape.origin, 1),
            segment(2_500, 5_000, tape.origin + 2_500, 2),
        ];
        let set = index.match_block(&block(&samples, 0), &segments);
        assert_eq!(set.candidate_count(), 1);
        assert_eq!(set.candidates()[0].take, 2);
    }

    #[test]
    fn a_window_that_occurs_more_than_the_cap_is_ambiguous_not_truncated() {
        let mut left = noise(12_000, 29);
        let pattern = noise(TAPE_WINDOW, 31);
        for index in 0..10 {
            let at = index * 1_000;
            left[at..at + TAPE_WINDOW].copy_from_slice(&pattern);
        }
        let tape = TestTape {
            origin: 0,
            left,
            covered: Vec::new(),
        };
        let index = TapeIndex::build(&tape).unwrap();
        let mut samples = noise(960, 37);
        samples[..TAPE_WINDOW].copy_from_slice(&pattern);
        let set = index.match_block(&block(&samples, 0), &[segment(0, 12_000, 0, 1)]);
        assert!(set.overflowed());
        assert_eq!(set.candidate_count(), 0);
    }

    #[test]
    fn an_empty_or_tiny_tape_builds_no_index() {
        let empty = TestTape {
            origin: 0,
            left: Vec::new(),
            covered: Vec::new(),
        };
        assert!(TapeIndex::build(&empty).is_none());
        let tiny = TestTape {
            origin: 0,
            left: vec![0.25; 100],
            covered: Vec::new(),
        };
        assert!(TapeIndex::build(&tiny).is_none());
    }

    #[test]
    fn the_suffix_array_lookup_agrees_with_bruteforce_on_random_tapes() {
        let left = noise(3_000, 41);
        let tape = TestTape {
            origin: 0,
            left,
            covered: Vec::new(),
        };
        let index = TapeIndex::build(&tape).unwrap();
        for start in [0usize, 17, 511, 1_003, 2_000] {
            let window = &tape.left[start..start + TAPE_WINDOW];
            let mut expected = Vec::new();
            for candidate in 0..=tape.left.len() - TAPE_WINDOW {
                let same = (0..TAPE_WINDOW).all(|offset| {
                    f32_order_key(tape.left[candidate + offset])
                        == f32_order_key(tape.left[start + offset])
                });
                if same {
                    expected.push(candidate as u32);
                }
            }
            assert_eq!(index.occurrences(window), expected.as_slice());
        }
    }
}
