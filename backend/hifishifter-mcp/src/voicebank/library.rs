//! Deterministic voicebank loading, revisioning, coverage statistics, indexes
//! and candidate search for v1 phrase marks.

use super::issue::{VoicebankError, VoicebankErrorCode};
use super::types::*;
use super::validate::{inspect_library, sha256_bytes, WavInfo, TIME_EPS};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct LoadedPhrase {
    pub entry: PhraseIndexEntry,
    pub marks: PhraseMarks,
    pub wav: WavInfo,
    pub marks_path: PathBuf,
    pub wav_path: PathBuf,
}

/// Serializable phrase view with relative paths only (safe to return over MCP).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhraseView {
    pub phrase_id: String,
    pub wav_rel_path: String,
    pub marks_rel_path: String,
    pub content_sha256: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames: u64,
    pub duration_sec: f64,
    pub language: String,
    pub lyric: Option<String>,
    pub lyric_summary: Option<String>,
    pub review_state: ReviewState,
    pub tags: Vec<String>,
    pub marks: PhraseMarks,
}

impl LoadedPhrase {
    pub fn view(&self) -> PhraseView {
        PhraseView {
            phrase_id: self.entry.phrase_id.clone(),
            wav_rel_path: self.entry.wav_rel_path.clone(),
            marks_rel_path: self.entry.marks_rel_path.clone(),
            content_sha256: self.entry.content_sha256.clone(),
            sample_rate: self.wav.sample_rate,
            channels: self.wav.channels,
            frames: self.wav.frames,
            duration_sec: self.entry.duration_sec,
            language: self.marks.language.clone(),
            lyric: self.marks.lyric.clone(),
            lyric_summary: self.entry.lyric_summary.clone(),
            review_state: self.marks.review_state,
            tags: self.entry.tags.clone(),
            marks: self.marks.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ObjectRef {
    pub phrase_id: String,
    pub kind: CandidateKind,
    pub object_id: String,
    pub reading: String,
    pub content_sha256: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LibraryIndex {
    pub phrases: Vec<ObjectRef>,
    pub by_phrase: BTreeMap<String, Vec<ObjectRef>>,
    pub by_reading: BTreeMap<String, Vec<ObjectRef>>,
    pub by_vowel: BTreeMap<String, Vec<ObjectRef>>,
    pub by_transition_kind: BTreeMap<String, Vec<ObjectRef>>,
    pub by_tag: BTreeMap<String, Vec<ObjectRef>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReviewStateCounts {
    pub total: usize,
    pub auto_draft: usize,
    pub needs_review: usize,
    pub confirmed: usize,
    pub disabled: usize,
}

impl ReviewStateCounts {
    pub fn record(&mut self, state: ReviewState) {
        self.total += 1;
        match state {
            ReviewState::AutoDraft => self.auto_draft += 1,
            ReviewState::NeedsReview => self.needs_review += 1,
            ReviewState::Confirmed => self.confirmed += 1,
            ReviewState::Disabled => self.disabled += 1,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingReviewStats {
    pub phrases_needs_review: usize,
    pub phrases_auto_draft: usize,
    pub syllables_needs_review: usize,
    pub syllables_auto_draft: usize,
    pub transitions_needs_review: usize,
    pub transitions_auto_draft: usize,
    pub total_needs_review: usize,
    pub total_auto_draft: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CoverageStats {
    pub readings: BTreeMap<String, usize>,
    pub vowels: BTreeMap<String, usize>,
    pub transition_readings: BTreeMap<String, usize>,
    pub transition_kinds: BTreeMap<String, usize>,
    pub tags: BTreeMap<String, usize>,
    pub pitch_min_midi: Option<f32>,
    pub pitch_max_midi: Option<f32>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LibraryStats {
    pub phrase_count: usize,
    pub syllable_count: usize,
    pub transition_count: usize,
    pub phone_count: usize,
    pub distinct_readings: usize,
    pub distinct_vowels: usize,
    pub distinct_transition_readings: usize,
    pub distinct_tags: usize,
    pub total_duration_sec: f64,
    pub total_stable_vowel_sec: f64,
    pub phrase_review: ReviewStateCounts,
    pub syllable_review: ReviewStateCounts,
    pub transition_review: ReviewStateCounts,
    pub pending_review: PendingReviewStats,
    pub coverage: CoverageStats,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LibrarySummary {
    pub library_id: String,
    pub name: String,
    pub default_language: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub singer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aligner_revision: Option<String>,
    pub library_revision: String,
    pub stats: LibraryStats,
    pub pending_review_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidatePhone {
    pub id: String,
    pub label: String,
    pub role: PhoneRole,
    pub start_sec: f64,
    pub end_sec: f64,
    pub provenance: MarkProvenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditionWindow {
    pub start_sec: f64,
    pub end_sec: f64,
    pub focus_start_sec: f64,
    pub focus_end_sec: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankingReason {
    pub code: String,
    pub detail: String,
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub candidate_id: String,
    pub phrase_id: String,
    pub object_id: String,
    pub kind: CandidateKind,
    pub reading: String,
    pub lyric: Option<String>,
    pub language: String,
    pub sample_rate: u32,
    pub wav_rel_path: String,
    pub content_sha256: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
    pub vowel_onset_sec: Option<f64>,
    pub stable_vowel_regions_sec: Vec<[f64; 2]>,
    pub f0_median_midi: Option<f32>,
    pub review_state: ReviewState,
    pub phrase_review_state: ReviewState,
    pub effective_review_state: ReviewState,
    pub provenance: MarkProvenance,
    pub phones: Vec<CandidatePhone>,
    pub vowel: Option<String>,
    pub vowels: Vec<String>,
    pub previous_phone: Option<String>,
    pub next_phone: Option<String>,
    pub transition_kind: Option<TransitionKind>,
    pub from_syllable_id: Option<String>,
    pub to_syllable_id: Option<String>,
    pub boundary_sec: Option<f64>,
    pub tags: Vec<String>,
    pub context_window: AuditionWindow,
    pub estimated_rate: f64,
    pub score: f64,
    pub ranking_reasons: Vec<RankingReason>,
}

impl Candidate {
    /// Expected playback rate when the plan must fill `target_duration_sec`.
    /// `None` / shorter targets are served at original speed (trim tail).
    pub fn estimate_playback_rate(&self, target_duration_sec: Option<f64>) -> f64 {
        let Some(target) = target_duration_sec else {
            return 1.0;
        };
        if !target.is_finite() || target <= 0.0 {
            return 1.0;
        }
        let natural = self.duration_sec;
        if natural <= 0.0 || target <= natural + TIME_EPS {
            return 1.0;
        }
        let Some(region) = self.stable_vowel_regions_sec.first() else {
            return 1.0;
        };
        let stable_len = region[1] - region[0];
        if !stable_len.is_finite() || stable_len <= 0.0 {
            return 1.0;
        }
        let fixed = natural - stable_len;
        let target_body = target - fixed;
        if target_body <= TIME_EPS {
            return 1.0;
        }
        let rate = stable_len / target_body;
        if rate.is_finite() && rate > 0.0 {
            rate
        } else {
            1.0
        }
    }

    pub fn version_hash_bound(&self) -> &str {
        &self.content_sha256
    }
}

pub fn make_candidate_id(phrase_id: &str, kind: CandidateKind, object_id: &str) -> String {
    format!("{phrase_id}::{}::{object_id}", kind.as_str())
}

pub(crate) fn normalize_reading(value: &str) -> String {
    value.trim().to_ascii_lowercase()
}

pub(crate) fn normalize_phone(value: &str) -> String {
    value.trim().to_ascii_lowercase()
}

pub(crate) fn normalize_tag(value: &str) -> String {
    value
        .trim()
        .trim_start_matches('#')
        .trim()
        .to_ascii_lowercase()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibraryQuery {
    pub phrase_id: Option<String>,
    pub reading: Option<String>,
    pub vowel: Option<String>,
    pub kind: Option<QueryKind>,
    pub previous: Option<String>,
    pub next: Option<String>,
    pub pitch_min_midi: Option<f32>,
    pub pitch_max_midi: Option<f32>,
    pub duration_min_sec: Option<f64>,
    pub duration_max_sec: Option<f64>,
    pub tags: Vec<String>,
    pub allow_unconfirmed_auto: bool,
    pub limit: Option<usize>,
    pub offset: usize,
    #[serde(default)]
    pub target_pitch_midi: Option<f32>,
    #[serde(default)]
    pub target_duration_sec: Option<f64>,
}

impl Default for LibraryQuery {
    fn default() -> Self {
        Self {
            phrase_id: None,
            reading: None,
            vowel: None,
            kind: None,
            previous: None,
            next: None,
            pitch_min_midi: None,
            pitch_max_midi: None,
            duration_min_sec: None,
            duration_max_sec: None,
            tags: Vec::new(),
            allow_unconfirmed_auto: false,
            limit: None,
            offset: 0,
            target_pitch_midi: None,
            target_duration_sec: None,
        }
    }
}

impl From<crate::contract::VoicebankQueryKind> for QueryKind {
    fn from(kind: crate::contract::VoicebankQueryKind) -> Self {
        match kind {
            crate::contract::VoicebankQueryKind::Phrase => QueryKind::Phrase,
            crate::contract::VoicebankQueryKind::Syllable => QueryKind::Syllable,
            crate::contract::VoicebankQueryKind::Vowel => QueryKind::Vowel,
            crate::contract::VoicebankQueryKind::Onset => QueryKind::Onset,
            crate::contract::VoicebankQueryKind::Transition => QueryKind::Transition,
            crate::contract::VoicebankQueryKind::CrossSyllableVc => QueryKind::CrossSyllableVc,
            crate::contract::VoicebankQueryKind::IntraSyllableVc => QueryKind::IntraSyllableVc,
            crate::contract::VoicebankQueryKind::Vv => QueryKind::Vv,
        }
    }
}

impl From<&crate::contract::VoicebankQueryRequest> for LibraryQuery {
    fn from(request: &crate::contract::VoicebankQueryRequest) -> Self {
        Self {
            phrase_id: request.phrase_id.clone(),
            reading: request.reading.clone(),
            vowel: request.vowel.clone(),
            kind: request.kind.map(QueryKind::from),
            previous: request.previous.clone(),
            next: request.next.clone(),
            pitch_min_midi: request.pitch_min_midi,
            pitch_max_midi: request.pitch_max_midi,
            duration_min_sec: request.duration_min_sec,
            duration_max_sec: request.duration_max_sec,
            tags: request.tags.clone().unwrap_or_default(),
            allow_unconfirmed_auto: request.allow_unconfirmed_auto.unwrap_or(false),
            limit: request.limit,
            offset: request.offset.unwrap_or(0),
            target_pitch_midi: request.target_pitch_midi,
            target_duration_sec: request.target_duration_sec,
        }
    }
}

impl LibraryQuery {
    pub fn validate(&self) -> Result<(), VoicebankError> {
        let invalid = |message: String| -> VoicebankError {
            VoicebankError::new(VoicebankErrorCode::InvalidArgument, message)
        };
        if let Some(value) = self.pitch_min_midi {
            if !value.is_finite() {
                return Err(invalid("pitch_min_midi must be finite".into()));
            }
        }
        if let Some(value) = self.pitch_max_midi {
            if !value.is_finite() {
                return Err(invalid("pitch_max_midi must be finite".into()));
            }
        }
        if let (Some(min), Some(max)) = (self.pitch_min_midi, self.pitch_max_midi) {
            if min > max {
                return Err(invalid(
                    "pitch_min_midi must not exceed pitch_max_midi".into(),
                ));
            }
        }
        for (name, value) in [
            ("duration_min_sec", self.duration_min_sec),
            ("duration_max_sec", self.duration_max_sec),
            ("target_duration_sec", self.target_duration_sec),
        ] {
            if let Some(value) = value {
                if !value.is_finite() || value < 0.0 {
                    return Err(invalid(format!("{name} must be finite and >= 0")));
                }
            }
        }
        if let (Some(min), Some(max)) = (self.duration_min_sec, self.duration_max_sec) {
            if min > max {
                return Err(invalid(
                    "duration_min_sec must not exceed duration_max_sec".into(),
                ));
            }
        }
        if let Some(target) = self.target_pitch_midi {
            if !target.is_finite() {
                return Err(invalid("target_pitch_midi must be finite".into()));
            }
        }
        for tag in &self.tags {
            if normalize_tag(tag).is_empty() {
                return Err(invalid("tag filters must not be empty".into()));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QueryResult {
    pub library_id: String,
    pub library_revision: String,
    /// Eligible matches before offset/limit pagination.
    pub total: usize,
    pub offset: usize,
    pub limit: Option<usize>,
    pub candidates: Vec<Candidate>,
    pub excluded_by_review: ReviewStateCounts,
}

/// Compute a deterministic library revision from the manifest and all marks.
/// Phrase order in the manifest does not affect the revision; any content,
/// review state, tag, path or media hash change does.
pub fn compute_library_revision(
    manifest: &VoicebankManifest,
    marks_by_phrase: &BTreeMap<String, PhraseMarks>,
) -> String {
    #[derive(Serialize)]
    struct RevisionEnvelope<'a> {
        schema: &'static str,
        schema_version: u32,
        library_id: &'a str,
        name: &'a str,
        singer: &'a Option<String>,
        default_language: &'a str,
        aligner_revision: &'a Option<String>,
        phrases: Vec<RevisionPhrase<'a>>,
    }
    #[derive(Serialize)]
    struct RevisionPhrase<'a> {
        index: &'a PhraseIndexEntry,
        marks: &'a PhraseMarks,
    }
    let mut ordered: Vec<&PhraseIndexEntry> = manifest.phrases.iter().collect();
    ordered.sort_by(|a, b| a.phrase_id.cmp(&b.phrase_id));
    let phrases = ordered
        .into_iter()
        .filter_map(|entry| {
            marks_by_phrase
                .get(&entry.phrase_id)
                .map(|marks| RevisionPhrase {
                    index: entry,
                    marks,
                })
        })
        .collect();
    let envelope = RevisionEnvelope {
        schema: "hifi-voicebank-revision-v1",
        schema_version: manifest.schema_version,
        library_id: &manifest.library_id,
        name: &manifest.name,
        singer: &manifest.singer,
        default_language: &manifest.default_language,
        aligner_revision: &manifest.aligner_revision,
        phrases,
    };
    let serialized = serde_json::to_vec(&envelope).unwrap_or_default();
    let mut bytes = Vec::with_capacity(serialized.len() + 32);
    bytes.extend_from_slice(b"hifi-voicebank-revision-v1\0");
    bytes.extend_from_slice(&serialized);
    format!("vb1-{}", sha256_bytes(&bytes))
}

#[derive(Debug, Clone)]
pub struct LoadedLibrary {
    pub root: PathBuf,
    pub manifest_path: PathBuf,
    pub manifest: VoicebankManifest,
    pub library_revision: String,
    pub phrases: BTreeMap<String, LoadedPhrase>,
    pub index: LibraryIndex,
    pub stats: LibraryStats,
}

/// Load and fully validate a v1 voicebank. Any validation issue is returned in
/// a structured `VoicebankError` with every detected issue.
pub fn load_library(manifest_path: &Path) -> Result<LoadedLibrary, VoicebankError> {
    let (report, inspected) = inspect_library(manifest_path);
    if !report.ok {
        return Err(VoicebankError::from_issues(report.issues));
    }
    let Some(inspected) = inspected else {
        return Err(VoicebankError::new(
            VoicebankErrorCode::VoicebankSchemaInvalid,
            "voicebank inspection produced no data",
        ));
    };
    let marks_by_phrase: BTreeMap<String, PhraseMarks> = inspected
        .manifest
        .phrases
        .iter()
        .filter_map(|entry| {
            inspected
                .marks
                .get(&entry.phrase_id)
                .map(|marks| (entry.phrase_id.clone(), marks.clone()))
        })
        .collect();
    let library_revision = compute_library_revision(&inspected.manifest, &marks_by_phrase);
    let mut phrases: BTreeMap<String, LoadedPhrase> = BTreeMap::new();
    for entry in &inspected.manifest.phrases {
        let Some(marks) = inspected.marks.get(&entry.phrase_id) else {
            return Err(VoicebankError::new(
                VoicebankErrorCode::VoicebankSchemaInvalid,
                format!("missing marks for phrase '{}'", entry.phrase_id),
            ));
        };
        let Some(wav) = inspected.wav_infos.get(&entry.phrase_id) else {
            return Err(VoicebankError::new(
                VoicebankErrorCode::VoicebankSchemaInvalid,
                format!("missing WAV info for phrase '{}'", entry.phrase_id),
            ));
        };
        let Some(marks_path) = inspected.marks_paths.get(&entry.phrase_id) else {
            return Err(VoicebankError::new(
                VoicebankErrorCode::VoicebankSchemaInvalid,
                format!("missing marks path for phrase '{}'", entry.phrase_id),
            ));
        };
        let Some(wav_path) = inspected.wav_paths.get(&entry.phrase_id) else {
            return Err(VoicebankError::new(
                VoicebankErrorCode::VoicebankSchemaInvalid,
                format!("missing WAV path for phrase '{}'", entry.phrase_id),
            ));
        };
        phrases.insert(
            entry.phrase_id.clone(),
            LoadedPhrase {
                entry: entry.clone(),
                marks: marks.clone(),
                wav: wav.clone(),
                marks_path: marks_path.clone(),
                wav_path: wav_path.clone(),
            },
        );
    }
    let stats = compute_stats(&phrases);
    let index = build_index(&phrases);
    Ok(LoadedLibrary {
        root: inspected.root,
        manifest_path: inspected.manifest_path,
        manifest: inspected.manifest,
        library_revision,
        phrases,
        index,
        stats,
    })
}

fn review_state_sort_key(
    kind: CandidateKind,
    phrase_id: &str,
    object_id: &str,
) -> (u8, String, String) {
    (kind.rank(), phrase_id.to_owned(), object_id.to_owned())
}

fn sort_refs(refs: &mut Vec<ObjectRef>) {
    refs.sort_by(|a, b| {
        review_state_sort_key(a.kind, &a.phrase_id, &a.object_id).cmp(&review_state_sort_key(
            b.kind,
            &b.phrase_id,
            &b.object_id,
        ))
    });
}

fn compute_stats(phrases: &BTreeMap<String, LoadedPhrase>) -> LibraryStats {
    let mut stats = LibraryStats::default();
    for phrase in phrases.values() {
        stats.phrase_count += 1;
        stats.phone_count += phrase.marks.phones.len();
        stats.total_duration_sec += phrase.wav.duration_sec;
        stats.phrase_review.record(phrase.marks.review_state);
        if phrase.marks.review_state == ReviewState::NeedsReview {
            stats.pending_review.phrases_needs_review += 1;
        }
        if phrase.marks.review_state == ReviewState::AutoDraft {
            stats.pending_review.phrases_auto_draft += 1;
        }
        for tag in &phrase.entry.tags {
            let key = normalize_tag(tag);
            if !key.is_empty() {
                *stats.coverage.tags.entry(key).or_insert(0) += 1;
            }
        }
        for syllable in &phrase.marks.syllables {
            stats.syllable_count += 1;
            stats.syllable_review.record(syllable.review_state);
            if syllable.review_state == ReviewState::NeedsReview {
                stats.pending_review.syllables_needs_review += 1;
            }
            if syllable.review_state == ReviewState::AutoDraft {
                stats.pending_review.syllables_auto_draft += 1;
            }
            let reading = normalize_reading(&syllable.reading);
            if !reading.is_empty() {
                *stats.coverage.readings.entry(reading).or_insert(0) += 1;
            }
            for region in &syllable.stable_vowel_regions_sec {
                let len = region[1] - region[0];
                if len.is_finite() && len > 0.0 {
                    stats.total_stable_vowel_sec += len;
                }
            }
            if let Some(f0) = syllable.f0_median_midi {
                if f0.is_finite() {
                    stats.coverage.pitch_min_midi = Some(match stats.coverage.pitch_min_midi {
                        Some(existing) => existing.min(f0),
                        None => f0,
                    });
                    stats.coverage.pitch_max_midi = Some(match stats.coverage.pitch_max_midi {
                        Some(existing) => existing.max(f0),
                        None => f0,
                    });
                }
            }
            let nuclei = syllable_nuclei(&phrase.marks, syllable);
            for vowel in nuclei {
                let key = normalize_phone(&vowel);
                if !key.is_empty() {
                    *stats.coverage.vowels.entry(key).or_insert(0) += 1;
                }
            }
        }
        for transition in &phrase.marks.transitions {
            stats.transition_count += 1;
            stats.transition_review.record(transition.review_state);
            if transition.review_state == ReviewState::NeedsReview {
                stats.pending_review.transitions_needs_review += 1;
            }
            if transition.review_state == ReviewState::AutoDraft {
                stats.pending_review.transitions_auto_draft += 1;
            }
            let reading = normalize_reading(&transition.reading);
            if !reading.is_empty() {
                *stats
                    .coverage
                    .transition_readings
                    .entry(reading)
                    .or_insert(0) += 1;
            }
            *stats
                .coverage
                .transition_kinds
                .entry(transition.kind.as_str().to_owned())
                .or_insert(0) += 1;
        }
        let candidates = candidates_for_phrase(phrase);
        for candidate in &candidates {
            for tag in &candidate.tags {
                let key = normalize_tag(tag);
                if !key.is_empty() {
                    *stats.coverage.tags.entry(key).or_insert(0) += 1;
                }
            }
        }
    }
    stats.distinct_readings = stats.coverage.readings.len();
    stats.distinct_vowels = stats.coverage.vowels.len();
    stats.distinct_transition_readings = stats.coverage.transition_readings.len();
    stats.distinct_tags = stats.coverage.tags.len();
    stats.pending_review.total_needs_review = stats.pending_review.phrases_needs_review
        + stats.pending_review.syllables_needs_review
        + stats.pending_review.transitions_needs_review;
    stats.pending_review.total_auto_draft = stats.pending_review.phrases_auto_draft
        + stats.pending_review.syllables_auto_draft
        + stats.pending_review.transitions_auto_draft;
    stats
}

fn build_index(phrases: &BTreeMap<String, LoadedPhrase>) -> LibraryIndex {
    let mut index = LibraryIndex::default();
    for (phrase_id, phrase) in phrases {
        let candidates = candidates_for_phrase(phrase);
        for candidate in candidates {
            let object_ref = ObjectRef {
                phrase_id: candidate.phrase_id.clone(),
                kind: candidate.kind,
                object_id: candidate.object_id.clone(),
                reading: candidate.reading.clone(),
                content_sha256: candidate.content_sha256.clone(),
            };
            if candidate.kind == CandidateKind::Phrase {
                index.phrases.push(object_ref.clone());
            }
            index
                .by_phrase
                .entry(phrase_id.clone())
                .or_default()
                .push(object_ref.clone());
            if candidate.kind != CandidateKind::Phrase {
                let reading_key = normalize_reading(&candidate.reading);
                if !reading_key.is_empty() {
                    index
                        .by_reading
                        .entry(reading_key)
                        .or_default()
                        .push(object_ref.clone());
                }
                for vowel in &candidate.vowels {
                    let key = normalize_phone(vowel);
                    if !key.is_empty() {
                        index
                            .by_vowel
                            .entry(key)
                            .or_default()
                            .push(object_ref.clone());
                    }
                }
            }
            if let Some(kind) = candidate.transition_kind {
                index
                    .by_transition_kind
                    .entry(kind.as_str().to_owned())
                    .or_default()
                    .push(object_ref.clone());
            }
            for tag in &candidate.tags {
                let key = normalize_tag(tag);
                if !key.is_empty() {
                    index
                        .by_tag
                        .entry(key)
                        .or_default()
                        .push(object_ref.clone());
                }
            }
        }
    }
    sort_refs(&mut index.phrases);
    for refs in index.by_phrase.values_mut() {
        sort_refs(refs);
    }
    for refs in index.by_reading.values_mut() {
        sort_refs(refs);
    }
    for refs in index.by_vowel.values_mut() {
        sort_refs(refs);
    }
    for refs in index.by_transition_kind.values_mut() {
        sort_refs(refs);
    }
    for refs in index.by_tag.values_mut() {
        sort_refs(refs);
    }
    index
}

fn syllable_nuclei(marks: &PhraseMarks, syllable: &SyllableSegment) -> Vec<String> {
    let phone_map: HashMap<&str, &PhoneSegment> = marks
        .phones
        .iter()
        .map(|phone| (phone.id.as_str(), phone))
        .collect();
    let mut vowels = Vec::new();
    let mut seen = HashSet::new();
    for phone_id in &syllable.phone_ids {
        if let Some(phone) = phone_map.get(phone_id.as_str()) {
            if phone.role == PhoneRole::Nucleus && seen.insert(phone.label.clone()) {
                vowels.push(phone.label.clone());
            }
        }
    }
    vowels
}

fn collect_tags(
    phrase: &LoadedPhrase,
    involved_syllables: &[&str],
    span: Option<(f64, f64)>,
) -> Vec<String> {
    let mut tags: BTreeSet<String> = BTreeSet::new();
    for tag in &phrase.entry.tags {
        let trimmed = tag.trim();
        if !trimmed.is_empty() {
            tags.insert(trimmed.to_owned());
        }
    }
    for scoped in &phrase.marks.tags {
        let trimmed = scoped.tag.trim();
        if trimmed.is_empty() {
            continue;
        }
        let applies = match &scoped.scope {
            TagScope::Phrase => span.is_some() || involved_syllables.is_empty(),
            TagScope::Syllable { syllable_id } => {
                involved_syllables.iter().any(|id| *id == syllable_id)
            }
            TagScope::Span { start_sec, end_sec } => match span {
                Some((start, end)) => *start_sec < end && *end_sec > start,
                None => true,
            },
        };
        if applies {
            tags.insert(trimmed.to_owned());
        }
    }
    tags.into_iter().collect()
}

fn state_of_phone(_: &PhoneSegment) -> MarkProvenance {
    MarkProvenance::Auto
}

fn candidate_phone(phone: &PhoneSegment) -> CandidatePhone {
    let _ = state_of_phone(phone);
    CandidatePhone {
        id: phone.id.clone(),
        label: phone.label.clone(),
        role: phone.role,
        start_sec: phone.start_sec,
        end_sec: phone.end_sec,
        provenance: phone.provenance,
        confidence: phone.confidence,
    }
}

fn context_from_indices(
    marks: &PhraseMarks,
    phone_indices: &[usize],
    focus_start: f64,
    focus_end: f64,
    duration: f64,
) -> (Option<String>, Option<String>, AuditionWindow) {
    if phone_indices.is_empty() {
        let start = focus_start.clamp(0.0, duration.max(0.0));
        let end = focus_end.clamp(0.0, duration.max(0.0));
        return (
            None,
            None,
            AuditionWindow {
                start_sec: start,
                end_sec: end,
                focus_start_sec: focus_start,
                focus_end_sec: focus_end,
            },
        );
    }
    let min = *phone_indices.iter().min().unwrap_or(&0);
    let max = *phone_indices.iter().max().unwrap_or(&0);
    let previous = if min > 0 {
        Some(marks.phones[min - 1].label.clone())
    } else {
        None
    };
    let next = if max + 1 < marks.phones.len() {
        Some(marks.phones[max + 1].label.clone())
    } else {
        None
    };
    let mut start = focus_start;
    if min > 0 {
        let prev_start = marks.phones[min - 1].start_sec;
        if prev_start.is_finite() {
            start = start.min(prev_start);
        }
    }
    let mut end = focus_end;
    if max + 1 < marks.phones.len() {
        let next_end = marks.phones[max + 1].end_sec;
        if next_end.is_finite() {
            end = end.max(next_end);
        }
    }
    start = start.clamp(0.0, duration.max(0.0));
    end = end.clamp(0.0, duration.max(0.0));
    if end < start {
        end = start;
    }
    (
        previous,
        next,
        AuditionWindow {
            start_sec: start,
            end_sec: end,
            focus_start_sec: focus_start,
            focus_end_sec: focus_end,
        },
    )
}

pub(crate) fn candidates_for_phrase(phrase: &LoadedPhrase) -> Vec<Candidate> {
    let marks = &phrase.marks;
    let entry = &phrase.entry;
    let duration = marks.duration_sec;
    let phrase_state = marks.review_state;
    let phone_map: HashMap<&str, &PhoneSegment> = marks
        .phones
        .iter()
        .map(|phone| (phone.id.as_str(), phone))
        .collect();
    let phone_index: HashMap<&str, usize> = marks
        .phones
        .iter()
        .enumerate()
        .map(|(index, phone)| (phone.id.as_str(), index))
        .collect();
    let syllable_map: HashMap<&str, &SyllableSegment> = marks
        .syllables
        .iter()
        .map(|syllable| (syllable.id.as_str(), syllable))
        .collect();
    let mut candidates = Vec::new();

    // Phrase-level candidate
    let mut phrase_effective = phrase_state;
    for syllable in &marks.syllables {
        phrase_effective = phrase_effective.strictest(syllable.review_state);
    }
    for transition in &marks.transitions {
        phrase_effective = phrase_effective.strictest(transition.review_state);
    }
    let phrase_reading = marks
        .lyric
        .clone()
        .or_else(|| entry.lyric_summary.clone())
        .unwrap_or_default()
        .trim()
        .to_owned();
    let phrase_phones: Vec<usize> = (0..marks.phones.len()).collect();
    let phrase_context = AuditionWindow {
        start_sec: 0.0,
        end_sec: duration,
        focus_start_sec: 0.0,
        focus_end_sec: duration,
    };
    let _ = phrase_phones;
    candidates.push(Candidate {
        candidate_id: make_candidate_id(&entry.phrase_id, CandidateKind::Phrase, &entry.phrase_id),
        phrase_id: entry.phrase_id.clone(),
        object_id: entry.phrase_id.clone(),
        kind: CandidateKind::Phrase,
        reading: phrase_reading,
        lyric: marks.lyric.clone(),
        language: marks.language.clone(),
        sample_rate: marks.sample_rate,
        wav_rel_path: entry.wav_rel_path.clone(),
        content_sha256: entry.content_sha256.clone(),
        start_sec: 0.0,
        end_sec: duration,
        duration_sec: duration,
        vowel_onset_sec: None,
        stable_vowel_regions_sec: Vec::new(),
        f0_median_midi: None,
        review_state: phrase_state,
        phrase_review_state: phrase_state,
        effective_review_state: phrase_effective,
        provenance: MarkProvenance::Auto,
        phones: marks.phones.iter().map(candidate_phone).collect(),
        vowel: None,
        vowels: Vec::new(),
        previous_phone: None,
        next_phone: None,
        transition_kind: None,
        from_syllable_id: None,
        to_syllable_id: None,
        boundary_sec: None,
        tags: collect_tags(phrase, &[], None),
        context_window: phrase_context,
        estimated_rate: 1.0,
        score: 0.0,
        ranking_reasons: Vec::new(),
    });

    // Syllable candidates
    for syllable in &marks.syllables {
        let mut indices = Vec::new();
        let mut phones = Vec::new();
        for phone_id in &syllable.phone_ids {
            if let Some(phone) = phone_map.get(phone_id.as_str()) {
                phones.push(candidate_phone(phone));
                if let Some(index) = phone_index.get(phone_id.as_str()) {
                    indices.push(*index);
                }
            }
        }
        let vowels = syllable_nuclei(marks, syllable);
        let vowel = vowels.first().cloned();
        let effective = phrase_state.strictest(syllable.review_state);
        let (previous_phone, next_phone, context_window) = context_from_indices(
            marks,
            &indices,
            syllable.start_sec,
            syllable.end_sec,
            duration,
        );
        let tags = collect_tags(
            phrase,
            &[syllable.id.as_str()],
            Some((syllable.start_sec, syllable.end_sec)),
        );
        let mut candidate = Candidate {
            candidate_id: make_candidate_id(
                &entry.phrase_id,
                CandidateKind::Syllable,
                &syllable.id,
            ),
            phrase_id: entry.phrase_id.clone(),
            object_id: syllable.id.clone(),
            kind: CandidateKind::Syllable,
            reading: syllable.reading.clone(),
            lyric: marks.lyric.clone(),
            language: marks.language.clone(),
            sample_rate: marks.sample_rate,
            wav_rel_path: entry.wav_rel_path.clone(),
            content_sha256: entry.content_sha256.clone(),
            start_sec: syllable.start_sec,
            end_sec: syllable.end_sec,
            duration_sec: syllable.end_sec - syllable.start_sec,
            vowel_onset_sec: syllable.vowel_onset_sec,
            stable_vowel_regions_sec: syllable.stable_vowel_regions_sec.clone(),
            f0_median_midi: syllable.f0_median_midi,
            review_state: syllable.review_state,
            phrase_review_state: phrase_state,
            effective_review_state: effective,
            provenance: syllable.provenance,
            phones,
            vowel: vowel.clone(),
            vowels,
            previous_phone,
            next_phone,
            transition_kind: None,
            from_syllable_id: None,
            to_syllable_id: None,
            boundary_sec: None,
            tags,
            context_window,
            estimated_rate: 1.0,
            score: 0.0,
            ranking_reasons: Vec::new(),
        };
        candidate.estimated_rate = candidate.estimate_playback_rate(None);
        candidates.push(candidate);
    }

    // Transition candidates
    for transition in &marks.transitions {
        let overlap_indices: Vec<usize> = marks
            .phones
            .iter()
            .enumerate()
            .filter(|(_, phone)| {
                phone.start_sec < transition.end_sec - TIME_EPS
                    && phone.end_sec > transition.start_sec + TIME_EPS
            })
            .map(|(index, _)| index)
            .collect();
        let phones: Vec<CandidatePhone> = overlap_indices
            .iter()
            .filter_map(|index| marks.phones.get(*index))
            .map(candidate_phone)
            .collect();
        let from_syllable = syllable_map
            .get(transition.from_syllable_id.as_str())
            .copied();
        let to_syllable = transition
            .to_syllable_id
            .as_deref()
            .and_then(|id| syllable_map.get(id).copied());
        let mut vowels = from_syllable
            .map(|syllable| syllable_nuclei(marks, syllable))
            .unwrap_or_default();
        if vowels.is_empty() {
            if let Some(to) = to_syllable {
                vowels = syllable_nuclei(marks, to);
            }
        }
        let vowel = vowels.first().cloned();
        let mut effective = phrase_state.strictest(transition.review_state);
        let mut involved_syllables: Vec<&str> = Vec::new();
        if let Some(syllable) = from_syllable {
            effective = effective.strictest(syllable.review_state);
            involved_syllables.push(syllable.id.as_str());
        }
        if let Some(syllable) = to_syllable {
            effective = effective.strictest(syllable.review_state);
            involved_syllables.push(syllable.id.as_str());
        }
        let f0 = from_syllable
            .and_then(|syllable| syllable.f0_median_midi)
            .or_else(|| to_syllable.and_then(|syllable| syllable.f0_median_midi));
        let (previous_phone, next_phone, context_window) = context_from_indices(
            marks,
            &overlap_indices,
            transition.start_sec,
            transition.end_sec,
            duration,
        );
        let tags = collect_tags(
            phrase,
            &involved_syllables,
            Some((transition.start_sec, transition.end_sec)),
        );
        let candidate = Candidate {
            candidate_id: make_candidate_id(
                &entry.phrase_id,
                CandidateKind::Transition,
                &transition.id,
            ),
            phrase_id: entry.phrase_id.clone(),
            object_id: transition.id.clone(),
            kind: CandidateKind::Transition,
            reading: transition.reading.clone(),
            lyric: marks.lyric.clone(),
            language: marks.language.clone(),
            sample_rate: marks.sample_rate,
            wav_rel_path: entry.wav_rel_path.clone(),
            content_sha256: entry.content_sha256.clone(),
            start_sec: transition.start_sec,
            end_sec: transition.end_sec,
            duration_sec: transition.end_sec - transition.start_sec,
            vowel_onset_sec: None,
            stable_vowel_regions_sec: Vec::new(),
            f0_median_midi: f0,
            review_state: transition.review_state,
            phrase_review_state: phrase_state,
            effective_review_state: effective,
            provenance: transition.provenance,
            phones,
            vowel,
            vowels,
            previous_phone,
            next_phone,
            transition_kind: Some(transition.kind),
            from_syllable_id: Some(transition.from_syllable_id.clone()),
            to_syllable_id: transition.to_syllable_id.clone(),
            boundary_sec: Some(transition.boundary_sec),
            tags,
            context_window,
            estimated_rate: 1.0,
            score: 0.0,
            ranking_reasons: Vec::new(),
        };
        candidates.push(candidate);
    }
    candidates
}

#[derive(Debug, Clone)]
struct CandidateStableKey<'a> {
    kind_rank: u8,
    phrase_id: &'a str,
    object_id: &'a str,
    candidate_id: &'a str,
}

impl<'a> CandidateStableKey<'a> {
    fn of(candidate: &'a Candidate) -> Self {
        Self {
            kind_rank: candidate.kind.rank(),
            phrase_id: &candidate.phrase_id,
            object_id: &candidate.object_id,
            candidate_id: &candidate.candidate_id,
        }
    }
}

fn add_reason(
    score: &mut f64,
    reasons: &mut Vec<RankingReason>,
    code: &str,
    detail: impl Into<String>,
    points: f64,
) {
    *score += points;
    reasons.push(RankingReason {
        code: code.to_owned(),
        detail: detail.into(),
        score: points,
    });
}

impl LoadedLibrary {
    pub fn library_id(&self) -> &str {
        &self.manifest.library_id
    }

    pub fn phrase(&self, phrase_id: &str) -> Option<&LoadedPhrase> {
        self.phrases.get(phrase_id)
    }

    pub fn phrase_view(&self, phrase_id: &str) -> Option<PhraseView> {
        self.phrases.get(phrase_id).map(LoadedPhrase::view)
    }

    pub fn summary(&self) -> LibrarySummary {
        LibrarySummary {
            library_id: self.manifest.library_id.clone(),
            name: self.manifest.name.clone(),
            default_language: self.manifest.default_language.clone(),
            singer: self.manifest.singer.clone(),
            aligner_revision: self.manifest.aligner_revision.clone(),
            library_revision: self.library_revision.clone(),
            stats: self.stats.clone(),
            pending_review_count: self.stats.pending_review.total_needs_review,
        }
    }

    pub fn candidate_by_id(&self, candidate_id: &str) -> Option<Candidate> {
        for phrase in self.phrases.values() {
            for candidate in candidates_for_phrase(phrase) {
                if candidate.candidate_id == candidate_id {
                    return Some(candidate);
                }
            }
        }
        None
    }

    pub fn find_phrase_by_candidate_id(
        &self,
        candidate_id: &str,
    ) -> Option<(&LoadedPhrase, Candidate)> {
        for phrase in self.phrases.values() {
            for candidate in candidates_for_phrase(phrase) {
                if candidate.candidate_id == candidate_id {
                    return Some((phrase, candidate));
                }
            }
        }
        None
    }

    pub fn query(&self, query: &LibraryQuery) -> Result<QueryResult, VoicebankError> {
        query.validate()?;
        let phrase_filter = query.phrase_id.as_deref();
        let reading_filter = query.reading.as_deref().map(normalize_reading);
        let vowel_filter = query.vowel.as_deref().map(normalize_phone);
        let previous_filter = query.previous.as_deref().map(normalize_phone);
        let next_filter = query.next.as_deref().map(normalize_phone);
        let tag_filters: Vec<String> = query.tags.iter().map(|tag| normalize_tag(tag)).collect();
        let mut matched: Vec<Candidate> = Vec::new();
        let mut excluded_by_review = ReviewStateCounts::default();

        for phrase in self.phrases.values() {
            if let Some(filter) = phrase_filter {
                if phrase.entry.phrase_id != filter {
                    continue;
                }
            }
            for mut candidate in candidates_for_phrase(phrase) {
                if let Some(kind) = query.kind {
                    let kind_ok = match kind {
                        QueryKind::Phrase => candidate.kind == CandidateKind::Phrase,
                        QueryKind::Syllable => candidate.kind == CandidateKind::Syllable,
                        QueryKind::Vowel => {
                            candidate.kind == CandidateKind::Syllable
                                && !candidate.vowels.is_empty()
                        }
                        QueryKind::Onset => {
                            candidate.kind == CandidateKind::Syllable
                                && candidate
                                    .phones
                                    .iter()
                                    .any(|phone| phone.role == PhoneRole::Onset)
                        }
                        QueryKind::Transition => candidate.kind == CandidateKind::Transition,
                        QueryKind::CrossSyllableVc => {
                            candidate.kind == CandidateKind::Transition
                                && candidate.transition_kind
                                    == Some(TransitionKind::CrossSyllableVc)
                        }
                        QueryKind::IntraSyllableVc => {
                            candidate.kind == CandidateKind::Transition
                                && candidate.transition_kind
                                    == Some(TransitionKind::IntraSyllableVc)
                        }
                        QueryKind::Vv => {
                            candidate.kind == CandidateKind::Transition
                                && candidate.transition_kind == Some(TransitionKind::Vv)
                        }
                    };
                    if !kind_ok {
                        continue;
                    }
                } else if candidate.kind == CandidateKind::Phrase {
                    continue;
                }
                if let Some(filter) = &reading_filter {
                    if normalize_reading(&candidate.reading) != *filter {
                        continue;
                    }
                }
                if let Some(filter) = &vowel_filter {
                    if !candidate
                        .vowels
                        .iter()
                        .any(|vowel| normalize_phone(vowel) == *filter)
                    {
                        continue;
                    }
                }
                if let Some(filter) = &previous_filter {
                    match candidate.previous_phone.as_deref() {
                        Some(actual) if normalize_phone(actual) == *filter => {}
                        _ => continue,
                    }
                }
                if let Some(filter) = &next_filter {
                    match candidate.next_phone.as_deref() {
                        Some(actual) if normalize_phone(actual) == *filter => {}
                        _ => continue,
                    }
                }
                if query.pitch_min_midi.is_some() || query.pitch_max_midi.is_some() {
                    let Some(f0) = candidate.f0_median_midi else {
                        continue;
                    };
                    if let Some(min) = query.pitch_min_midi {
                        if f0 < min {
                            continue;
                        }
                    }
                    if let Some(max) = query.pitch_max_midi {
                        if f0 > max {
                            continue;
                        }
                    }
                }
                if let Some(min) = query.duration_min_sec {
                    if candidate.duration_sec < min - TIME_EPS {
                        continue;
                    }
                }
                if let Some(max) = query.duration_max_sec {
                    if candidate.duration_sec > max + TIME_EPS {
                        continue;
                    }
                }
                if !tag_filters.is_empty() {
                    let candidate_tags: HashSet<String> = candidate
                        .tags
                        .iter()
                        .map(|tag| normalize_tag(tag))
                        .collect();
                    if !tag_filters.iter().all(|tag| candidate_tags.contains(tag)) {
                        continue;
                    }
                }
                match candidate.effective_review_state {
                    ReviewState::Confirmed => {}
                    ReviewState::AutoDraft => {
                        if !query.allow_unconfirmed_auto {
                            excluded_by_review.record(ReviewState::AutoDraft);
                            continue;
                        }
                    }
                    ReviewState::NeedsReview => {
                        excluded_by_review.record(ReviewState::NeedsReview);
                        continue;
                    }
                    ReviewState::Disabled => {
                        excluded_by_review.record(ReviewState::Disabled);
                        continue;
                    }
                }
                let mut score = 0.0;
                let mut reasons = Vec::new();
                if let Some(reading) = query.reading.as_deref() {
                    add_reason(
                        &mut score,
                        &mut reasons,
                        "READING_MATCH",
                        format!("reading '{reading}' matches exactly"),
                        100.0,
                    );
                }
                if let Some(kind) = query.kind {
                    add_reason(
                        &mut score,
                        &mut reasons,
                        "KIND_MATCH",
                        format!("kind matches query {kind:?}"),
                        10.0,
                    );
                }
                if let Some(vowel) = query.vowel.as_deref() {
                    add_reason(
                        &mut score,
                        &mut reasons,
                        "VOWEL_MATCH",
                        format!("nucleus vowel '{vowel}' matches"),
                        25.0,
                    );
                }
                if let Some(previous) = query.previous.as_deref() {
                    add_reason(
                        &mut score,
                        &mut reasons,
                        "PREVIOUS_PHONE_MATCH",
                        format!("preceding phone '{previous}' matches"),
                        15.0,
                    );
                }
                if let Some(next) = query.next.as_deref() {
                    add_reason(
                        &mut score,
                        &mut reasons,
                        "NEXT_PHONE_MATCH",
                        format!("following phone '{next}' matches"),
                        15.0,
                    );
                }
                for tag in &query.tags {
                    add_reason(
                        &mut score,
                        &mut reasons,
                        "TAG_MATCH",
                        format!("tag '{}' applies", tag.trim()),
                        8.0,
                    );
                }
                if candidate.effective_review_state == ReviewState::Confirmed {
                    add_reason(
                        &mut score,
                        &mut reasons,
                        "REVIEW_CONFIRMED",
                        "confirmed marks are preferred",
                        5.0,
                    );
                } else {
                    add_reason(
                        &mut score,
                        &mut reasons,
                        "REVIEW_AUTO_DRAFT_ALLOWED",
                        "auto_draft selected with allow_unconfirmed_auto",
                        1.0,
                    );
                }
                if let Some(target) = query.target_pitch_midi {
                    match candidate.f0_median_midi {
                        Some(f0) => {
                            let delta = (f0 - target).abs() as f64;
                            let points = (20.0 - delta * 2.0).max(0.0);
                            add_reason(
                                &mut score,
                                &mut reasons,
                                "TARGET_PITCH_CLOSER",
                                format!(
                                    "source median {f0:.2} MIDI differs from target {target:.2} by {delta:.2} semitones"
                                ),
                                points,
                            );
                        }
                        None => {
                            add_reason(
                                &mut score,
                                &mut reasons,
                                "PITCH_UNKNOWN",
                                "source has no reliable f0_median_midi",
                                0.0,
                            );
                        }
                    }
                }
                if let Some(target_duration) = query.target_duration_sec {
                    candidate.estimated_rate =
                        candidate.estimate_playback_rate(Some(target_duration));
                    let delta = (candidate.duration_sec - target_duration).abs();
                    let points = (10.0 - delta * 5.0).max(0.0);
                    add_reason(
                        &mut score,
                        &mut reasons,
                        "DURATION_CLOSER",
                        format!(
                            "natural duration {:.3}s vs target {:.3}s; estimated rate {:.3}",
                            candidate.duration_sec, target_duration, candidate.estimated_rate
                        ),
                        points,
                    );
                } else {
                    candidate.estimated_rate = candidate.estimate_playback_rate(None);
                }
                if let Some(region) = candidate.stable_vowel_regions_sec.first() {
                    let stable_len = region[1] - region[0];
                    if stable_len > 0.0 && stable_len.is_finite() {
                        add_reason(
                            &mut score,
                            &mut reasons,
                            "STABLE_REGION_AVAILABLE",
                            format!("has stable vowel region of {stable_len:.3}s"),
                            2.0,
                        );
                    }
                }
                candidate.score = score;
                candidate.ranking_reasons = reasons;
                matched.push(candidate);
            }
        }

        matched.sort_by(|a, b| {
            b.score.total_cmp(&a.score).then_with(|| {
                let ka = CandidateStableKey::of(a);
                let kb = CandidateStableKey::of(b);
                (ka.kind_rank, ka.phrase_id, ka.object_id, ka.candidate_id).cmp(&(
                    kb.kind_rank,
                    kb.phrase_id,
                    kb.object_id,
                    kb.candidate_id,
                ))
            })
        });
        let total = matched.len();
        let offset = query.offset.min(total);
        let mut candidates: Vec<Candidate> = matched.into_iter().skip(offset).collect();
        if let Some(limit) = query.limit {
            candidates.truncate(limit);
        }
        Ok(QueryResult {
            library_id: self.manifest.library_id.clone(),
            library_revision: self.library_revision.clone(),
            total,
            offset,
            limit: query.limit,
            candidates,
            excluded_by_review,
        })
    }
}
