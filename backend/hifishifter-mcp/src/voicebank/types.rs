//! Unified phrase-first voicebank & companion `*.marks.json` contract.
//!
//! Shared across:
//! 1. External voicebank preparation / forced-alignment CLIs (`auto_draft` / `needs_review`),
//! 2. HiFiShifter's built-in Voicebank Calibration Workspace (`confirmed` / `disabled` + tags),
//! 3. `Ctrl+F` quick vowel-first / VC-transition search, and
//! 4. Full-phrase Agent arrangement planners feeding `hfs_edit` (`ImportClip` / `ImportCandidateTakes`).
//!
//! Single-sample legacy voicebanks (`ka.wav`) are represented identically as a
//! degenerate 1-syllable `PhraseMarks` file (`ka.marks.json`), eliminating any
//! split between single-note JSONL indices and phrase-level mark sidecars.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const VOICEBANK_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReviewState {
    #[default]
    AutoDraft,
    NeedsReview,
    Confirmed,
    Disabled,
}

impl ReviewState {
    /// Whether this item is protected from being overwritten by a re-run of automated alignment
    /// or by an Agent-path review patch.
    pub fn is_human_locked(self) -> bool {
        matches!(self, Self::Confirmed | Self::Disabled)
    }

    /// Whether ordinary candidate search (`Ctrl+F` or Agent planner) may select this item.
    pub fn is_selectable(self, allow_unconfirmed_auto: bool) -> bool {
        match self {
            Self::Confirmed => true,
            Self::AutoDraft => allow_unconfirmed_auto,
            Self::NeedsReview | Self::Disabled => false,
        }
    }

    /// Restriction severity: `Confirmed < AutoDraft < NeedsReview < Disabled`.
    pub fn severity(self) -> u8 {
        match self {
            Self::Confirmed => 0,
            Self::AutoDraft => 1,
            Self::NeedsReview => 2,
            Self::Disabled => 3,
        }
    }

    /// Strictest state wins when a phrase, object and involved syllables are combined.
    pub fn strictest(self, other: Self) -> Self {
        if other.severity() > self.severity() {
            other
        } else {
            self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema, Default)]
#[serde(rename_all = "snake_case")]
pub enum MarkProvenance {
    #[default]
    Auto,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PhoneRole {
    Onset,
    Nucleus,
    Coda,
    Silence,
    Breath,
}

impl PhoneRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Onset => "onset",
            Self::Nucleus => "nucleus",
            Self::Coda => "coda",
            Self::Silence => "silence",
            Self::Breath => "breath",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TransitionKind {
    /// Natural cross-syllable VC transition (e.g. `a -> t` inside `ka ta`).
    CrossSyllableVc,
    /// Intra-syllable vowel-to-coda transition (e.g. `a -> n` inside `kan`).
    IntraSyllableVc,
    /// Vowel-to-vowel continuous transition (e.g. `a -> i`).
    Vv,
}

impl TransitionKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CrossSyllableVc => "cross_syllable_vc",
            Self::IntraSyllableVc => "intra_syllable_vc",
            Self::Vv => "vv",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VoicebankManifest {
    pub schema_version: u32,
    pub library_id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub singer: Option<String>,
    pub default_language: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aligner_revision: Option<String>,
    pub phrases: Vec<PhraseIndexEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PhraseIndexEntry {
    pub phrase_id: String,
    pub wav_rel_path: String,
    pub marks_rel_path: String,
    pub content_sha256: String,
    pub duration_sec: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lyric_summary: Option<String>,
    #[serde(default)]
    pub review_state: ReviewState,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PhraseMarks {
    pub schema_version: u32,
    pub phrase_id: String,
    pub wav_rel_path: String,
    pub content_sha256: String,
    pub sample_rate: u32,
    pub duration_sec: f64,
    pub language: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lyric: Option<String>,
    #[serde(default)]
    pub review_state: ReviewState,
    #[serde(default)]
    pub phones: Vec<PhoneSegment>,
    #[serde(default)]
    pub syllables: Vec<SyllableSegment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transitions: Vec<TransitionSegment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<ScopedTag>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PhoneSegment {
    pub id: String,
    pub label: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub role: PhoneRole,
    #[serde(default)]
    pub provenance: MarkProvenance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SyllableSegment {
    pub id: String,
    pub reading: String,
    pub start_sec: f64,
    pub end_sec: f64,
    #[serde(default)]
    pub phone_ids: Vec<String>,
    /// Vowel anchor (`A`) used for beat alignment and vowel-first crossfades.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vowel_onset_sec: Option<f64>,
    /// Safe time-stretch sub-spans inside the vowel nucleus (`[start_sec, end_sec]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stable_vowel_regions_sec: Vec<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f0_median_midi: Option<f32>,
    #[serde(default)]
    pub review_state: ReviewState,
    #[serde(default)]
    pub provenance: MarkProvenance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TransitionSegment {
    pub id: String,
    /// Searchable transition token such as `"at"` (from `ka` -> `ta`).
    pub reading: String,
    pub kind: TransitionKind,
    pub from_syllable_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_syllable_id: Option<String>,
    pub start_sec: f64,
    /// Acoustic handoff anchor (e.g. consonant closure / onset start).
    pub boundary_sec: f64,
    pub end_sec: f64,
    #[serde(default)]
    pub review_state: ReviewState,
    #[serde(default)]
    pub provenance: MarkProvenance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScopedTag {
    pub tag: String,
    pub scope: TagScope,
    #[serde(default)]
    pub provenance: MarkProvenance,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TagScope {
    Phrase,
    Syllable { syllable_id: String },
    Span { start_sec: f64, end_sec: f64 },
}

/// Stable candidate kind shared by queries, plans and review queues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateKind {
    Phrase,
    Syllable,
    Transition,
}

impl CandidateKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Phrase => "phrase",
            Self::Syllable => "syllable",
            Self::Transition => "transition",
        }
    }

    pub const fn rank(self) -> u8 {
        match self {
            Self::Phrase => 0,
            Self::Syllable => 1,
            Self::Transition => 2,
        }
    }
}

/// Searchable object kind used by [`LibraryQuery`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryKind {
    Phrase,
    Syllable,
    Vowel,
    Onset,
    Transition,
    CrossSyllableVc,
    IntraSyllableVc,
    Vv,
}
