//! Voicebank review workflow: single-phrase mark patches with Agent/Producer
//! permissions, review queue, audit/source records, revision-checked atomic
//! publishing, auto-draft merge and migration differences.

use super::issue::{ValidationIssue, VoicebankError, VoicebankErrorCode, VoicebankIssueCode};
use super::library::{
    candidates_for_phrase, compute_library_revision, load_library, normalize_tag, AuditionWindow,
    LoadedLibrary,
};
use super::types::*;
use super::validate::{check_relative_path, is_linklike, sha256_bytes};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static REVIEW_WRITER: Mutex<()> = Mutex::new(());
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Explicit caller identity. Agent paths (MCP) may never write `confirmed` or
/// `manual`; the Producer path is only wired by the App UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewActor {
    Agent,
    Producer,
}

impl ReviewActor {
    pub const fn is_producer(self) -> bool {
        matches!(self, Self::Producer)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Producer => "producer",
        }
    }

    pub const fn default_review_method(self) -> &'static str {
        match self {
            Self::Agent => "agent_listen_review",
            Self::Producer => "producer_listen_review",
        }
    }
}

/// Patch shape mirroring the MCP review request. `Some(layer)` replaces that
/// layer; Agent patches automatically preserve human-locked/manual items.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarksPatch {
    #[serde(default)]
    pub review_state: Option<ReviewState>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub lyric: Option<String>,
    #[serde(default)]
    pub phones: Option<Vec<PhoneSegment>>,
    #[serde(default)]
    pub syllables: Option<Vec<SyllableSegment>>,
    #[serde(default)]
    pub transitions: Option<Vec<TransitionSegment>>,
    #[serde(default)]
    pub tags: Option<Vec<ScopedTag>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreservedHumanItem {
    pub layer: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object_id: Option<String>,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditChange {
    pub field_path: String,
    pub before: Value,
    pub after: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchOutcome {
    pub marks: PhraseMarks,
    pub changed: bool,
    pub preserved: Vec<PreservedHumanItem>,
    pub changes: Vec<AuditChange>,
}

trait LayerObject: Clone + Serialize {
    fn id(&self) -> &str;
    fn content_eq(&self, other: &Self) -> bool;
    fn review_state(&self) -> Option<ReviewState>;
    fn set_review_state(&mut self, state: ReviewState);
    fn provenance(&self) -> MarkProvenance;
    fn set_provenance(&mut self, provenance: MarkProvenance);
}

impl LayerObject for PhoneSegment {
    fn id(&self) -> &str {
        &self.id
    }

    fn content_eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.label == other.label
            && self.start_sec == other.start_sec
            && self.end_sec == other.end_sec
            && self.role == other.role
            && self.confidence == other.confidence
    }

    fn review_state(&self) -> Option<ReviewState> {
        None
    }

    fn set_review_state(&mut self, _state: ReviewState) {}

    fn provenance(&self) -> MarkProvenance {
        self.provenance
    }

    fn set_provenance(&mut self, provenance: MarkProvenance) {
        self.provenance = provenance;
    }
}

impl LayerObject for SyllableSegment {
    fn id(&self) -> &str {
        &self.id
    }

    fn content_eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.reading == other.reading
            && self.start_sec == other.start_sec
            && self.end_sec == other.end_sec
            && self.phone_ids == other.phone_ids
            && self.vowel_onset_sec == other.vowel_onset_sec
            && self.stable_vowel_regions_sec == other.stable_vowel_regions_sec
            && self.f0_median_midi == other.f0_median_midi
    }

    fn review_state(&self) -> Option<ReviewState> {
        Some(self.review_state)
    }

    fn set_review_state(&mut self, state: ReviewState) {
        self.review_state = state;
    }

    fn provenance(&self) -> MarkProvenance {
        self.provenance
    }

    fn set_provenance(&mut self, provenance: MarkProvenance) {
        self.provenance = provenance;
    }
}

impl LayerObject for TransitionSegment {
    fn id(&self) -> &str {
        &self.id
    }

    fn content_eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.reading == other.reading
            && self.kind == other.kind
            && self.from_syllable_id == other.from_syllable_id
            && self.to_syllable_id == other.to_syllable_id
            && self.start_sec == other.start_sec
            && self.boundary_sec == other.boundary_sec
            && self.end_sec == other.end_sec
    }

    fn review_state(&self) -> Option<ReviewState> {
        Some(self.review_state)
    }

    fn set_review_state(&mut self, state: ReviewState) {
        self.review_state = state;
    }

    fn provenance(&self) -> MarkProvenance {
        self.provenance
    }

    fn set_provenance(&mut self, provenance: MarkProvenance) {
        self.provenance = provenance;
    }
}

fn permission_error(
    code: VoicebankIssueCode,
    phrase_id: Option<&str>,
    field_path: &str,
    message: impl Into<String>,
) -> VoicebankError {
    let message = message.into();
    let issue = ValidationIssue::new(
        code,
        VoicebankErrorCode::ReviewRequired,
        "voicebank",
        phrase_id.map(str::to_owned),
        field_path,
        message.clone(),
    );
    VoicebankError::from_issues(vec![issue])
}

fn merge_layer<T: LayerObject>(
    layer_name: &str,
    old: &[T],
    incoming: &[T],
    actor: ReviewActor,
    phrase_id: Option<&str>,
    preserved: &mut Vec<PreservedHumanItem>,
) -> Result<Vec<T>, VoicebankError> {
    let old_by_id: HashMap<&str, &T> = old.iter().map(|item| (item.id(), item)).collect();

    if actor == ReviewActor::Agent {
        for item in incoming {
            if item.review_state() == Some(ReviewState::Confirmed) {
                let allowed = old_by_id.get(item.id()).is_some_and(|existing| {
                    existing.review_state() == Some(ReviewState::Confirmed)
                });
                if !allowed {
                    return Err(permission_error(
                        VoicebankIssueCode::ConfirmedRequiresProducer,
                        phrase_id,
                        &format!("{layer_name}[{}].review_state", item.id()),
                        format!(
                            "confirmed may only be written by the Producer path (object '{}')",
                            item.id()
                        ),
                    ));
                }
            }
        }
    }

    let mut result: Vec<T> = Vec::new();
    let mut incoming_ids: HashSet<&str> = HashSet::new();
    for item in incoming {
        incoming_ids.insert(item.id());
        match actor {
            ReviewActor::Producer => {
                if let Some(existing) = old_by_id.get(item.id()) {
                    if existing.content_eq(item) {
                        let mut merged = (*existing).clone();
                        if let Some(state) = item.review_state() {
                            merged.set_review_state(state);
                        }
                        if item.provenance() == MarkProvenance::Manual {
                            merged.set_provenance(MarkProvenance::Manual);
                        }
                        result.push(merged);
                    } else {
                        let mut merged = item.clone();
                        merged.set_provenance(MarkProvenance::Manual);
                        result.push(merged);
                    }
                } else {
                    let mut merged = item.clone();
                    merged.set_provenance(MarkProvenance::Manual);
                    result.push(merged);
                }
            }
            ReviewActor::Agent => {
                if let Some(existing) = old_by_id.get(item.id()) {
                    let protected = existing.provenance() == MarkProvenance::Manual
                        || existing
                            .review_state()
                            .is_some_and(ReviewState::is_human_locked);
                    if protected {
                        let unchanged = existing.content_eq(item)
                            && existing.review_state() == item.review_state()
                            && existing.provenance() == item.provenance();
                        result.push((*existing).clone());
                        if !unchanged {
                            preserved.push(PreservedHumanItem {
                                layer: layer_name.to_owned(),
                                object_id: Some(existing.id().to_owned()),
                                reason: "human-locked or manual mark preserved against Agent patch"
                                    .to_owned(),
                            });
                        }
                    } else {
                        let mut merged = item.clone();
                        merged.set_provenance(MarkProvenance::Auto);
                        result.push(merged);
                    }
                } else {
                    if item.review_state() == Some(ReviewState::Confirmed) {
                        return Err(permission_error(
                            VoicebankIssueCode::ConfirmedRequiresProducer,
                            phrase_id,
                            &format!("{layer_name}[{}].review_state", item.id()),
                            format!(
                                "confirmed may only be written by the Producer path (new object '{}')",
                                item.id()
                            ),
                        ));
                    }
                    let mut merged = item.clone();
                    merged.set_provenance(MarkProvenance::Auto);
                    result.push(merged);
                }
            }
        }
    }
    if actor == ReviewActor::Agent {
        for existing in old {
            if incoming_ids.contains(existing.id()) {
                continue;
            }
            let protected = existing.provenance() == MarkProvenance::Manual
                || existing
                    .review_state()
                    .is_some_and(ReviewState::is_human_locked);
            if protected {
                preserved.push(PreservedHumanItem {
                    layer: layer_name.to_owned(),
                    object_id: Some(existing.id().to_owned()),
                    reason: "human-locked or manual mark preserved (omitted by Agent patch)"
                        .to_owned(),
                });
                result.push(existing.clone());
            }
        }
    }
    Ok(result)
}

fn same_tag_scope(a: &ScopedTag, b: &ScopedTag) -> bool {
    a.scope == b.scope && normalize_tag(&a.tag) == normalize_tag(&b.tag)
}

fn merge_tags(
    old: &[ScopedTag],
    incoming: &[ScopedTag],
    actor: ReviewActor,
    preserved: &mut Vec<PreservedHumanItem>,
) -> Vec<ScopedTag> {
    match actor {
        ReviewActor::Producer => {
            let mut result = Vec::with_capacity(incoming.len());
            for tag in incoming {
                let existing = old.iter().find(|old_tag| same_tag_scope(old_tag, tag));
                let mut merged = tag.clone();
                match existing {
                    Some(old_tag) if old_tag.provenance == MarkProvenance::Manual => {
                        merged.provenance = MarkProvenance::Manual;
                    }
                    Some(_) => {
                        if tag.provenance == MarkProvenance::Manual {
                            merged.provenance = MarkProvenance::Manual;
                        }
                    }
                    None => {
                        merged.provenance = MarkProvenance::Manual;
                    }
                }
                result.push(merged);
            }
            result
        }
        ReviewActor::Agent => {
            let mut result: Vec<ScopedTag> = Vec::new();
            let mut matched_old_manual: HashSet<usize> = HashSet::new();
            for tag in incoming {
                if let Some((index, old_tag)) = old
                    .iter()
                    .enumerate()
                    .find(|(_, old_tag)| same_tag_scope(old_tag, tag))
                {
                    if old_tag.provenance == MarkProvenance::Manual {
                        matched_old_manual.insert(index);
                        if !result.iter().any(|existing| same_tag_scope(existing, tag)) {
                            result.push(old_tag.clone());
                        }
                    } else {
                        let mut merged = tag.clone();
                        merged.provenance = MarkProvenance::Auto;
                        result.push(merged);
                    }
                } else {
                    let mut merged = tag.clone();
                    merged.provenance = MarkProvenance::Auto;
                    result.push(merged);
                }
            }
            for (index, old_tag) in old.iter().enumerate() {
                if old_tag.provenance != MarkProvenance::Manual {
                    continue;
                }
                if matched_old_manual.contains(&index) {
                    continue;
                }
                if !result
                    .iter()
                    .any(|existing| same_tag_scope(existing, old_tag))
                {
                    preserved.push(PreservedHumanItem {
                        layer: "tags".to_owned(),
                        object_id: Some(old_tag.tag.clone()),
                        reason: "manual tag preserved (omitted by Agent patch)".to_owned(),
                    });
                    result.push(old_tag.clone());
                }
            }
            result
        }
    }
}

fn marks_field_value(marks: &PhraseMarks, field: &str) -> Value {
    match field {
        "review_state" => serde_json::to_value(marks.review_state).unwrap_or(Value::Null),
        "language" => Value::String(marks.language.clone()),
        "lyric" => serde_json::to_value(&marks.lyric).unwrap_or(Value::Null),
        "phones" => serde_json::to_value(&marks.phones).unwrap_or(Value::Null),
        "syllables" => serde_json::to_value(&marks.syllables).unwrap_or(Value::Null),
        "transitions" => serde_json::to_value(&marks.transitions).unwrap_or(Value::Null),
        "tags" => serde_json::to_value(&marks.tags).unwrap_or(Value::Null),
        _ => Value::Null,
    }
}

fn diff_marks(before: &PhraseMarks, after: &PhraseMarks) -> Vec<AuditChange> {
    let mut changes = Vec::new();
    for field in [
        "review_state",
        "language",
        "lyric",
        "phones",
        "syllables",
        "transitions",
        "tags",
    ] {
        let old_value = marks_field_value(before, field);
        let new_value = marks_field_value(after, field);
        if old_value != new_value {
            changes.push(AuditChange {
                field_path: field.to_owned(),
                before: old_value,
                after: new_value,
            });
        }
    }
    changes
}

/// Apply a single-phrase marks patch with explicit actor permissions.
/// Returns all preserved human items and top-level changes; rejects invalid
/// final marks before anything can be published.
pub fn apply_marks_patch(
    current: &PhraseMarks,
    patch: &MarksPatch,
    actor: ReviewActor,
) -> Result<PatchOutcome, VoicebankError> {
    let phrase_opt = if current.phrase_id.trim().is_empty() {
        None
    } else {
        Some(current.phrase_id.as_str())
    };
    let mut next = current.clone();
    let mut preserved: Vec<PreservedHumanItem> = Vec::new();

    if let Some(requested) = patch.review_state {
        if actor == ReviewActor::Agent {
            if requested == ReviewState::Confirmed && current.review_state != ReviewState::Confirmed
            {
                return Err(permission_error(
                    VoicebankIssueCode::ConfirmedRequiresProducer,
                    phrase_opt,
                    "review_state",
                    "confirmed phrase review_state may only be written by the Producer path",
                ));
            }
            if current.review_state.is_human_locked() && requested != current.review_state {
                preserved.push(PreservedHumanItem {
                    layer: "review_state".to_owned(),
                    object_id: None,
                    reason: "human-locked phrase review_state preserved against Agent patch"
                        .to_owned(),
                });
            } else {
                next.review_state = requested;
            }
        } else {
            next.review_state = requested;
        }
    }

    if let Some(language) = &patch.language {
        next.language = language.clone();
    }
    if let Some(lyric) = &patch.lyric {
        next.lyric = Some(lyric.clone());
    }
    if let Some(phones) = &patch.phones {
        next.phones = merge_layer(
            "phones",
            &current.phones,
            phones,
            actor,
            phrase_opt,
            &mut preserved,
        )?;
    }
    if let Some(syllables) = &patch.syllables {
        next.syllables = merge_layer(
            "syllables",
            &current.syllables,
            syllables,
            actor,
            phrase_opt,
            &mut preserved,
        )?;
    }
    if let Some(transitions) = &patch.transitions {
        next.transitions = merge_layer(
            "transitions",
            &current.transitions,
            transitions,
            actor,
            phrase_opt,
            &mut preserved,
        )?;
    }
    if let Some(tags) = &patch.tags {
        next.tags = merge_tags(&current.tags, tags, actor, &mut preserved);
    }

    let virtual_file = format!("{}.marks.json", current.phrase_id);
    let issues = next.collect_issues(&virtual_file);
    if !issues.is_empty() {
        let mut error = VoicebankError::from_issues(issues);
        if let Some(phrase_id) = phrase_opt {
            error = error.with_object(phrase_id);
        }
        return Err(error);
    }
    let changes = diff_marks(current, &next);
    let changed = !changes.is_empty();
    Ok(PatchOutcome {
        marks: next,
        changed,
        preserved,
        changes,
    })
}

pub fn set_phrase_review_state(
    current: &PhraseMarks,
    state: ReviewState,
    actor: ReviewActor,
) -> Result<PatchOutcome, VoicebankError> {
    let patch = MarksPatch {
        review_state: Some(state),
        ..Default::default()
    };
    apply_marks_patch(current, &patch, actor)
}

pub fn set_syllable_review_state(
    current: &PhraseMarks,
    syllable_id: &str,
    state: ReviewState,
    actor: ReviewActor,
) -> Result<PatchOutcome, VoicebankError> {
    let mut syllables = current.syllables.clone();
    let Some(target) = syllables.iter_mut().find(|item| item.id == syllable_id) else {
        return Err(VoicebankError::new(
            VoicebankErrorCode::InvalidArgument,
            format!("unknown syllable_id '{syllable_id}'"),
        )
        .with_object(syllable_id));
    };
    target.review_state = state;
    let patch = MarksPatch {
        syllables: Some(syllables),
        ..Default::default()
    };
    apply_marks_patch(current, &patch, actor)
}

pub fn set_transition_review_state(
    current: &PhraseMarks,
    transition_id: &str,
    state: ReviewState,
    actor: ReviewActor,
) -> Result<PatchOutcome, VoicebankError> {
    let mut transitions = current.transitions.clone();
    let Some(target) = transitions.iter_mut().find(|item| item.id == transition_id) else {
        return Err(VoicebankError::new(
            VoicebankErrorCode::InvalidArgument,
            format!("unknown transition_id '{transition_id}'"),
        )
        .with_object(transition_id));
    };
    target.review_state = state;
    let patch = MarksPatch {
        transitions: Some(transitions),
        ..Default::default()
    };
    apply_marks_patch(current, &patch, actor)
}

pub fn disable_phrase(
    current: &PhraseMarks,
    actor: ReviewActor,
) -> Result<PatchOutcome, VoicebankError> {
    set_phrase_review_state(current, ReviewState::Disabled, actor)
}

pub fn disable_syllable(
    current: &PhraseMarks,
    syllable_id: &str,
    actor: ReviewActor,
) -> Result<PatchOutcome, VoicebankError> {
    set_syllable_review_state(current, syllable_id, ReviewState::Disabled, actor)
}

pub fn disable_transition(
    current: &PhraseMarks,
    transition_id: &str,
    actor: ReviewActor,
) -> Result<PatchOutcome, VoicebankError> {
    set_transition_review_state(current, transition_id, ReviewState::Disabled, actor)
}

// ---------------------------------------------------------------------------
// Review queue
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewQueueQuery {
    pub pending_only: bool,
    pub limit: Option<usize>,
    pub offset: usize,
}

impl Default for ReviewQueueQuery {
    fn default() -> Self {
        Self {
            pending_only: true,
            limit: None,
            offset: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewQueueItem {
    pub phrase_id: String,
    pub object_id: String,
    pub kind: CandidateKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reading: Option<String>,
    pub review_state: ReviewState,
    pub effective_review_state: ReviewState,
    pub phrase_review_state: ReviewState,
    pub wav_rel_path: String,
    pub content_sha256: String,
    pub start_sec: f64,
    pub end_sec: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<MarkProvenance>,
    pub tags: Vec<String>,
    pub context_window: AuditionWindow,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReviewQueuePage {
    pub total: usize,
    pub offset: usize,
    pub limit: Option<usize>,
    pub items: Vec<ReviewQueueItem>,
}

impl LoadedLibrary {
    pub fn review_queue(&self, query: &ReviewQueueQuery) -> ReviewQueuePage {
        let mut items: Vec<ReviewQueueItem> = Vec::new();
        for phrase in self.phrases.values() {
            let candidates = candidates_for_phrase(phrase);
            for candidate in candidates {
                if query.pending_only {
                    let include = match candidate.kind {
                        CandidateKind::Phrase => candidate.review_state == ReviewState::NeedsReview,
                        _ => {
                            candidate.review_state == ReviewState::NeedsReview
                                || (candidate.phrase_review_state != ReviewState::NeedsReview
                                    && candidate.effective_review_state == ReviewState::NeedsReview)
                        }
                    };
                    if !include {
                        continue;
                    }
                }
                let mut reasons = Vec::new();
                if candidate.review_state == ReviewState::NeedsReview {
                    reasons.push(format!(
                        "{}_review_state=needs_review",
                        candidate.kind.as_str()
                    ));
                }
                if candidate.effective_review_state == ReviewState::NeedsReview
                    && candidate.review_state != ReviewState::NeedsReview
                {
                    reasons.push("effective_review_state=needs_review".to_owned());
                }
                if !query.pending_only {
                    reasons.push(format!(
                        "listed with pending_only=false (state={:?})",
                        candidate.review_state
                    ));
                }
                items.push(ReviewQueueItem {
                    phrase_id: candidate.phrase_id.clone(),
                    object_id: candidate.object_id.clone(),
                    kind: candidate.kind,
                    reading: if candidate.reading.trim().is_empty() {
                        None
                    } else {
                        Some(candidate.reading.clone())
                    },
                    review_state: candidate.review_state,
                    effective_review_state: candidate.effective_review_state,
                    phrase_review_state: candidate.phrase_review_state,
                    wav_rel_path: candidate.wav_rel_path.clone(),
                    content_sha256: candidate.content_sha256.clone(),
                    start_sec: candidate.start_sec,
                    end_sec: candidate.end_sec,
                    provenance: if candidate.kind == CandidateKind::Phrase {
                        None
                    } else {
                        Some(candidate.provenance)
                    },
                    tags: candidate.tags.clone(),
                    context_window: candidate.context_window.clone(),
                    reasons,
                });
            }
        }
        items.sort_by(|a, b| {
            a.phrase_id
                .cmp(&b.phrase_id)
                .then_with(|| a.kind.rank().cmp(&b.kind.rank()))
                .then_with(|| a.object_id.cmp(&b.object_id))
        });
        let total = items.len();
        let offset = query.offset.min(total);
        let mut page_items: Vec<ReviewQueueItem> = items.into_iter().skip(offset).collect();
        if let Some(limit) = query.limit {
            page_items.truncate(limit);
        }
        ReviewQueuePage {
            total,
            offset,
            limit: query.limit,
            items: page_items,
        }
    }
}

// ---------------------------------------------------------------------------
// Sources / audit records
// ---------------------------------------------------------------------------

/// Canonical source record shape documented for `review/sources.json`. The
/// publish API accepts arbitrary JSON records, but this typed form guarantees
/// all required provenance fields.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRecord {
    pub phrase_id: String,
    pub source_sha256: String,
    pub source_sample_rate: u32,
    pub source_channels: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_channel: Option<u16>,
    pub start_sample: u64,
    pub end_sample: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_file: Option<String>,
}

/// Origin of an audit record. MCP callers can only ever write
/// `agent_self_report` records; only the App/Producer UI path writes
/// `producer_ui` records, which are the sole records that satisfy
/// `allow_unconfirmed_auto` quality gates.
pub const AUDIT_ORIGIN_AGENT_SELF_REPORT: &str = "agent_self_report";
pub const AUDIT_ORIGIN_PRODUCER_UI: &str = "producer_ui";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewAuditRecord {
    /// Provenance marker written by the publishing host; callers cannot forge
    /// it because `publish_review_update` always overrides this field from the
    /// actor identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wav_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub marks_sha256: Option<String>,
    pub phrase_id: String,
    pub object_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_window_sec: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heard_issue: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub change: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_doubt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<ReviewActor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recorded_at_unix_ms: Option<u64>,
}

impl ReviewAuditRecord {
    pub fn new(phrase_id: impl Into<String>, object_id: impl Into<String>) -> Self {
        Self {
            origin: None,
            wav_sha256: None,
            marks_sha256: None,
            phrase_id: phrase_id.into(),
            object_id: object_id.into(),
            time_window_sec: None,
            source_version: None,
            method: None,
            heard_issue: None,
            change: None,
            result: None,
            remaining_doubt: None,
            actor: None,
            recorded_at_unix_ms: None,
        }
    }
}

fn unix_ms_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn path_error(
    code: VoicebankIssueCode,
    file: &str,
    field_path: &str,
    message: impl Into<String>,
) -> VoicebankError {
    let message = message.into();
    let issue = ValidationIssue::new(
        code,
        VoicebankErrorCode::VoicebankSchemaInvalid,
        file,
        None,
        field_path,
        message.clone(),
    );
    VoicebankError::from_issues(vec![issue]).with_object(file)
}

fn io_error(message: impl Into<String>) -> VoicebankError {
    VoicebankError::new(VoicebankErrorCode::IoError, message)
}

fn resolve_manifest_root(manifest_path: &Path) -> Result<(PathBuf, PathBuf), VoicebankError> {
    let canonical = std::fs::canonicalize(manifest_path)
        .map_err(|error| io_error(format!("cannot resolve voicebank manifest: {error}")))?;
    let metadata = std::fs::metadata(&canonical)
        .map_err(|error| io_error(format!("cannot inspect voicebank manifest: {error}")))?;
    if !metadata.is_file() {
        return Err(io_error("voicebank manifest is not a regular file"));
    }
    let root = canonical
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| io_error("voicebank manifest has no parent directory"))?;
    Ok((root, canonical))
}

fn read_safe_optional(root: &Path, rel: &str) -> Result<Option<Vec<u8>>, VoicebankError> {
    if let Err((code, message)) = check_relative_path(rel) {
        return Err(path_error(code, rel, rel, message));
    }
    let mut current = root.to_path_buf();
    let segments: Vec<&str> = rel.split('/').collect();
    for (index, segment) in segments.iter().enumerate() {
        current.push(segment);
        let metadata = match std::fs::symlink_metadata(&current) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(io_error(format!("cannot inspect '{rel}': {error}"))),
        };
        if is_linklike(&metadata) {
            return Err(path_error(
                VoicebankIssueCode::SymlinkNotAllowed,
                rel,
                rel,
                format!("review file '{rel}' must not traverse or be a symlink"),
            ));
        }
        let is_last = index + 1 == segments.len();
        if !is_last && !metadata.is_dir() {
            return Err(io_error(format!(
                "path component of '{rel}' is not a directory"
            )));
        }
        if is_last && !metadata.is_file() {
            return Err(io_error(format!("'{rel}' is not a regular file")));
        }
    }
    std::fs::read(&current)
        .map(Some)
        .map_err(|error| io_error(format!("cannot read '{rel}': {error}")))
}

fn parse_sources_bytes(bytes: &[u8]) -> Result<Vec<Value>, VoicebankError> {
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    if bytes.iter().all(|byte| byte.is_ascii_whitespace()) {
        return Ok(Vec::new());
    }
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|error| io_error(format!("invalid review/sources.json: {error}")))?;
    match value {
        Value::Array(items) => Ok(items),
        Value::Object(mut object) => match object.remove("sources") {
            Some(Value::Array(items)) => Ok(items),
            _ => Err(io_error(
                "review/sources.json must be an array or an object with a sources array",
            )),
        },
        _ => Err(io_error(
            "review/sources.json must be an array or an object with a sources array",
        )),
    }
}

/// Read the optional `review/sources.json` entries.
pub fn read_review_sources(manifest_path: &Path) -> Result<Vec<Value>, VoicebankError> {
    let (root, _) = resolve_manifest_root(manifest_path)?;
    match read_safe_optional(&root, "review/sources.json")? {
        Some(bytes) => parse_sources_bytes(&bytes),
        None => Ok(Vec::new()),
    }
}

/// Read `review/audit.jsonl` records.
pub fn read_review_audit(manifest_path: &Path) -> Result<Vec<ReviewAuditRecord>, VoicebankError> {
    let (root, _) = resolve_manifest_root(manifest_path)?;
    let Some(bytes) = read_safe_optional(&root, "review/audit.jsonl")? else {
        return Ok(Vec::new());
    };
    let text = String::from_utf8(bytes)
        .map_err(|error| io_error(format!("review/audit.jsonl is not UTF-8: {error}")))?;
    let mut records = Vec::new();
    for (line_index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record: ReviewAuditRecord = serde_json::from_str(line).map_err(|error| {
            io_error(format!(
                "invalid audit.jsonl line {}: {error}",
                line_index + 1
            ))
        })?;
        records.push(record);
    }
    Ok(records)
}

fn normalize_source_value(value: Value, phrase_id: &str) -> Result<Vec<Value>, VoicebankError> {
    let items = match value {
        Value::Object(_) => vec![value],
        Value::Array(items) => items,
        _ => {
            return Err(VoicebankError::new(
                VoicebankErrorCode::InvalidArgument,
                "source record must be a JSON object or an array of JSON objects",
            ))
        }
    };
    let mut records = Vec::with_capacity(items.len());
    for item in items {
        let Value::Object(mut object) = item else {
            return Err(VoicebankError::new(
                VoicebankErrorCode::InvalidArgument,
                "source record array entries must be JSON objects",
            ));
        };
        match object.get("phrase_id") {
            Some(Value::String(existing)) if existing == phrase_id => {}
            Some(Value::String(existing)) => {
                return Err(VoicebankError::new(
                    VoicebankErrorCode::InvalidArgument,
                    format!(
                        "source record phrase_id '{existing}' does not match request phrase_id '{phrase_id}'"
                    ),
                )
                .with_object(phrase_id));
            }
            Some(_) => {
                return Err(VoicebankError::new(
                    VoicebankErrorCode::InvalidArgument,
                    "source record phrase_id must be a string",
                ))
            }
            None => {
                object.insert("phrase_id".to_owned(), Value::String(phrase_id.to_owned()));
            }
        }
        records.push(Value::Object(object));
    }
    Ok(records)
}

fn build_sources_document(records: &[Value]) -> Result<Vec<u8>, VoicebankError> {
    let document = json!({
        "schema_version": 1,
        "sources": records,
    });
    let mut bytes = serde_json::to_vec_pretty(&document)
        .map_err(|error| io_error(format!("cannot serialize review/sources.json: {error}")))?;
    bytes.push(b'\n');
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// Atomic multi-file publish
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LibraryFileUpdate {
    pub rel_path: String,
    pub bytes: Vec<u8>,
}

struct StagedFile {
    rel_path: String,
    target: PathBuf,
    temp: PathBuf,
    original: Option<Vec<u8>>,
}

fn unique_temp_path(parent: &Path, file_name: &str) -> PathBuf {
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        counter
    ))
}

fn stage_file(
    target: &Path,
    original: &Option<Vec<u8>>,
    bytes: &[u8],
    rel_path: &str,
) -> Result<StagedFile, VoicebankError> {
    let parent = target
        .parent()
        .ok_or_else(|| io_error(format!("target '{rel_path}' has no parent directory")))?;
    let file_name = target
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "file".into());
    let mut last_error = None;
    for _ in 0..128 {
        let temp = unique_temp_path(parent, &file_name);
        match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(mut file) => {
                let write_result = file.write_all(bytes).and_then(|_| file.sync_all());
                drop(file);
                if let Err(error) = write_result {
                    let _ = std::fs::remove_file(&temp);
                    return Err(io_error(format!(
                        "cannot write staged file for '{rel_path}': {error}"
                    )));
                }
                return Ok(StagedFile {
                    rel_path: rel_path.to_owned(),
                    target: target.to_path_buf(),
                    temp,
                    original: original.clone(),
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                last_error = Some(error);
                continue;
            }
            Err(error) => {
                return Err(io_error(format!(
                    "cannot create staged file for '{rel_path}': {error}"
                )))
            }
        }
    }
    Err(io_error(format!(
        "cannot allocate staged file name for '{rel_path}': {}",
        last_error
            .map(|error| error.to_string())
            .unwrap_or_else(|| "collision".into())
    )))
}

fn restore_original(target: &Path, original: &Option<Vec<u8>>) -> Result<(), String> {
    match original {
        Some(bytes) => {
            let parent = target
                .parent()
                .ok_or_else(|| "target has no parent directory".to_owned())?;
            let file_name = target
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "file".into());
            let temp = unique_temp_path(parent, &file_name);
            std::fs::write(&temp, bytes)
                .map_err(|error| format!("write rollback temp failed: {error}"))?;
            if let Err(error) = std::fs::rename(&temp, target) {
                let _ = std::fs::remove_file(&temp);
                return Err(format!("rename rollback temp failed: {error}"));
            }
            Ok(())
        }
        None => match std::fs::remove_file(target) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(format!("remove newly created file failed: {error}")),
        },
    }
}

fn atomic_publish_files_unlocked(
    root: &Path,
    updates: &[LibraryFileUpdate],
) -> Result<Vec<String>, VoicebankError> {
    if updates.is_empty() {
        return Ok(Vec::new());
    }
    let canonical_root = std::fs::canonicalize(root)
        .map_err(|error| io_error(format!("cannot resolve voicebank root: {error}")))?;
    if !canonical_root.is_dir() {
        return Err(io_error("voicebank root is not a directory"));
    }
    let mut seen_rel: HashSet<&str> = HashSet::new();
    struct PlannedUpdate<'a> {
        rel_path: &'a str,
        target: PathBuf,
        original: Option<Vec<u8>>,
    }
    let mut planned: Vec<PlannedUpdate<'_>> = Vec::with_capacity(updates.len());
    let mut dirs_to_create: Vec<PathBuf> = Vec::new();
    for update in updates {
        if !seen_rel.insert(update.rel_path.as_str()) {
            return Err(VoicebankError::new(
                VoicebankErrorCode::InvalidArgument,
                format!("duplicate file update '{}'", update.rel_path),
            ));
        }
        if let Err((code, message)) = check_relative_path(&update.rel_path) {
            return Err(path_error(
                code,
                &update.rel_path,
                &update.rel_path,
                message,
            ));
        }
        let segments: Vec<&str> = update.rel_path.split('/').collect();
        let mut current = canonical_root.clone();
        let mut missing_at: Option<usize> = None;
        for (index, segment) in segments.iter().enumerate() {
            current.push(segment);
            match std::fs::symlink_metadata(&current) {
                Ok(metadata) => {
                    if is_linklike(&metadata) {
                        return Err(path_error(
                            VoicebankIssueCode::SymlinkNotAllowed,
                            &update.rel_path,
                            &update.rel_path,
                            format!(
                                "publish target '{}' must not traverse or be a symlink",
                                update.rel_path
                            ),
                        ));
                    }
                    let is_last = index + 1 == segments.len();
                    if !is_last && !metadata.is_dir() {
                        return Err(io_error(format!(
                            "publish target '{}' has a non-directory path component",
                            update.rel_path
                        )));
                    }
                    if is_last && !metadata.is_file() {
                        return Err(io_error(format!(
                            "publish target '{}' is not a regular file",
                            update.rel_path
                        )));
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    missing_at = Some(index);
                    break;
                }
                Err(error) => {
                    return Err(io_error(format!(
                        "cannot inspect publish target '{}': {error}",
                        update.rel_path
                    )))
                }
            }
        }
        if let Some(missing_index) = missing_at {
            let mut dir = canonical_root.clone();
            for segment in &segments[..missing_index] {
                dir.push(segment);
            }
            for segment in &segments[missing_index..segments.len().saturating_sub(1)] {
                dir.push(segment);
                if !dirs_to_create.contains(&dir) {
                    dirs_to_create.push(dir.clone());
                }
            }
            let mut target = canonical_root.clone();
            for segment in &segments {
                target.push(segment);
            }
            planned.push(PlannedUpdate {
                rel_path: &update.rel_path,
                target,
                original: None,
            });
        } else {
            let mut target = canonical_root.clone();
            for segment in &segments {
                target.push(segment);
            }
            let original = std::fs::read(&target).map_err(|error| {
                io_error(format!(
                    "cannot read existing publish target '{}': {error}",
                    update.rel_path
                ))
            })?;
            planned.push(PlannedUpdate {
                rel_path: &update.rel_path,
                target,
                original: Some(original),
            });
        }
    }

    dirs_to_create.sort_by_key(|path| path.components().count());
    dirs_to_create.dedup();
    let mut created_dirs: Vec<PathBuf> = Vec::new();
    let cleanup_created_dirs = |created: &mut Vec<PathBuf>| {
        while let Some(dir) = created.pop() {
            let _ = std::fs::remove_dir(&dir);
        }
    };
    for dir in &dirs_to_create {
        if dir.exists() {
            continue;
        }
        if let Err(error) = std::fs::create_dir(dir) {
            if error.kind() != std::io::ErrorKind::AlreadyExists {
                cleanup_created_dirs(&mut created_dirs);
                return Err(io_error(format!(
                    "cannot create review directory '{}': {error}",
                    dir.display()
                )));
            }
        } else {
            created_dirs.push(dir.clone());
        }
    }

    let mut staged: Vec<StagedFile> = Vec::with_capacity(planned.len());
    for (update, plan) in updates.iter().zip(planned.iter()) {
        match stage_file(&plan.target, &plan.original, &update.bytes, plan.rel_path) {
            Ok(file) => staged.push(file),
            Err(error) => {
                for file in &staged {
                    let _ = std::fs::remove_file(&file.temp);
                }
                cleanup_created_dirs(&mut created_dirs);
                return Err(error);
            }
        }
    }

    let mut committed: Vec<usize> = Vec::new();
    for (index, file) in staged.iter().enumerate() {
        match std::fs::rename(&file.temp, &file.target) {
            Ok(()) => committed.push(index),
            Err(error) => {
                let mut rollback_errors = Vec::new();
                for &committed_index in committed.iter().rev() {
                    let file = &staged[committed_index];
                    if let Err(rollback_error) = restore_original(&file.target, &file.original) {
                        rollback_errors.push(format!("{}: {rollback_error}", file.rel_path));
                    }
                }
                for file in staged.iter().skip(index) {
                    let _ = std::fs::remove_file(&file.temp);
                }
                for file in staged.iter().take(index) {
                    let _ = std::fs::remove_file(&file.temp);
                }
                cleanup_created_dirs(&mut created_dirs);
                let mut message =
                    format!("failed to publish '{}': {error}", staged[index].rel_path);
                if !rollback_errors.is_empty() {
                    message.push_str("; rollback warnings: ");
                    message.push_str(&rollback_errors.join("; "));
                }
                return Err(io_error(message).with_details(json!({
                    "failed_file": staged[index].rel_path,
                    "rolled_back": committed.iter().map(|&i| staged[i].rel_path.clone()).collect::<Vec<_>>(),
                    "rollback_warnings": rollback_errors,
                })));
            }
        }
    }
    Ok(updates
        .iter()
        .map(|update| update.rel_path.clone())
        .collect())
}

/// Atomically stage and publish one or more bank-relative UTF-8/byte files.
/// Staged files live next to their targets and are cleaned up on any failure;
/// already committed files are rolled back to their original bytes.
pub fn atomic_publish_files(
    root: &Path,
    updates: &[LibraryFileUpdate],
) -> Result<Vec<String>, VoicebankError> {
    let _guard = REVIEW_WRITER
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    atomic_publish_files_unlocked(root, updates)
}

// ---------------------------------------------------------------------------
// Review publish
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReviewPublishRequest {
    pub expected_library_revision: String,
    pub phrase_id: String,
    pub actor: ReviewActor,
    pub patch: MarksPatch,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audit: Vec<ReviewAuditRecord>,
}

impl ReviewPublishRequest {
    pub fn new(
        expected_library_revision: impl Into<String>,
        phrase_id: impl Into<String>,
        actor: ReviewActor,
        patch: MarksPatch,
    ) -> Self {
        Self {
            expected_library_revision: expected_library_revision.into(),
            phrase_id: phrase_id.into(),
            actor,
            patch,
            source: None,
            audit: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewPublishOutcome {
    pub library_id: String,
    pub library_revision: String,
    pub previous_library_revision: String,
    pub phrase_id: String,
    pub marks: PhraseMarks,
    pub changed: bool,
    pub preserved: Vec<PreservedHumanItem>,
    pub changes: Vec<AuditChange>,
    pub written_files: Vec<String>,
    pub audit: Vec<ReviewAuditRecord>,
}

fn serialize_pretty_json<T: Serialize>(value: &T) -> Result<Vec<u8>, VoicebankError> {
    let mut bytes = serde_json::to_vec_pretty(value)
        .map_err(|error| io_error(format!("cannot serialize JSON document: {error}")))?;
    bytes.push(b'\n');
    Ok(bytes)
}

/// Read and fully validate one phrase's marks (and its WAV metadata).
pub fn read_phrase_marks(
    manifest_path: &Path,
    phrase_id: &str,
) -> Result<super::library::LoadedPhrase, VoicebankError> {
    let library = load_library(manifest_path)?;
    library.phrase(phrase_id).cloned().ok_or_else(|| {
        VoicebankError::new(
            VoicebankErrorCode::PhraseNotFound,
            format!("phrase '{phrase_id}' not found in voicebank"),
        )
        .with_object(phrase_id)
    })
}

/// Publish a single-phrase review update atomically. Checks
/// `expected_library_revision` before touching disk, preserves human items on
/// Agent patches, requires audit records for Agent updates and rolls back all
/// files if any write fails.
pub fn publish_review_update(
    manifest_path: &Path,
    request: &ReviewPublishRequest,
) -> Result<ReviewPublishOutcome, VoicebankError> {
    let _guard = REVIEW_WRITER
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if request.expected_library_revision.trim().is_empty() {
        return Err(VoicebankError::new(
            VoicebankErrorCode::InvalidArgument,
            "expected_library_revision must be non-empty",
        ));
    }
    let library = load_library(manifest_path)?;
    if library.library_revision != request.expected_library_revision {
        return Err(VoicebankError::new(
            VoicebankErrorCode::RevisionConflict,
            format!(
                "library revision conflict: expected '{}' but current is '{}'",
                request.expected_library_revision, library.library_revision
            ),
        )
        .with_object(&request.phrase_id)
        .with_details(json!({
            "expected_library_revision": request.expected_library_revision,
            "current_library_revision": library.library_revision,
            "library_id": library.manifest.library_id,
        })));
    }
    let phrase = library.phrase(&request.phrase_id).cloned().ok_or_else(|| {
        VoicebankError::new(
            VoicebankErrorCode::PhraseNotFound,
            format!("phrase '{}' not found in voicebank", request.phrase_id),
        )
        .with_object(&request.phrase_id)
    })?;
    let outcome = apply_marks_patch(&phrase.marks, &request.patch, request.actor)?;
    let next_marks = outcome.marks;

    let mut new_manifest = library.manifest.clone();
    let Some(entry) = new_manifest
        .phrases
        .iter_mut()
        .find(|entry| entry.phrase_id == request.phrase_id)
    else {
        return Err(VoicebankError::new(
            VoicebankErrorCode::PhraseNotFound,
            format!("phrase '{}' not present in manifest", request.phrase_id),
        )
        .with_object(&request.phrase_id));
    };
    let entry_state_changed = entry.review_state != next_marks.review_state;
    entry.review_state = next_marks.review_state;
    let manifest_issues = new_manifest.collect_issues(
        library
            .manifest_path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| "voicebank.json".into())
            .as_str(),
    );
    if !manifest_issues.is_empty() {
        return Err(VoicebankError::from_issues(manifest_issues).with_object(&request.phrase_id));
    }
    let consistency_issues = next_marks.validate_against_index(
        &new_manifest
            .phrases
            .iter()
            .find(|entry| entry.phrase_id == request.phrase_id)
            .cloned()
            .unwrap_or_else(|| phrase.entry.clone()),
        library
            .manifest_path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| "voicebank.json".into())
            .as_str(),
        &phrase.entry.marks_rel_path,
        None,
    );
    if !consistency_issues.is_empty() {
        return Err(VoicebankError::from_issues(consistency_issues).with_object(&request.phrase_id));
    }

    let previous_revision = library.library_revision.clone();
    let mut audit_records = request.audit.clone();
    if request.actor == ReviewActor::Agent && audit_records.is_empty() {
        let issue = ValidationIssue::new(
            VoicebankIssueCode::AuditRequired,
            VoicebankErrorCode::ReviewRequired,
            "voicebank",
            Some(request.phrase_id.clone()),
            "audit",
            "Agent review updates require at least one audit record",
        );
        return Err(VoicebankError::from_issues(vec![issue]).with_object(&request.phrase_id));
    }
    let change_summary = if outcome.changes.is_empty() {
        "no mark changes".to_owned()
    } else {
        format!(
            "changed fields: {}",
            outcome
                .changes
                .iter()
                .map(|change| change.field_path.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    for record in &mut audit_records {
        // The publishing host owns the origin marker: MCP callers can only
        // produce `agent_self_report` records, while the App UI Producer path
        // produces trusted `producer_ui` records. Callers cannot forge either.
        record.origin = Some(match request.actor {
            ReviewActor::Agent => AUDIT_ORIGIN_AGENT_SELF_REPORT.to_owned(),
            ReviewActor::Producer => AUDIT_ORIGIN_PRODUCER_UI.to_owned(),
        });
        if record.phrase_id.trim().is_empty() {
            record.phrase_id = request.phrase_id.clone();
        }
        if record.phrase_id != request.phrase_id {
            return Err(VoicebankError::new(
                VoicebankErrorCode::InvalidArgument,
                format!(
                    "audit record phrase_id '{}' does not match request phrase_id '{}'",
                    record.phrase_id, request.phrase_id
                ),
            ));
        }
        if record.object_id.trim().is_empty() {
            return Err(VoicebankError::new(
                VoicebankErrorCode::InvalidArgument,
                "audit record object_id must be non-empty",
            ));
        }
        if record.source_version.as_deref().is_none_or(str::is_empty) {
            record.source_version = Some(previous_revision.clone());
        }
        if record.actor.is_none() {
            record.actor = Some(request.actor);
        }
        if record.method.as_deref().is_none_or(str::is_empty) {
            record.method = Some(request.actor.default_review_method().to_owned());
        }
        if record.change.as_deref().is_none_or(str::is_empty) {
            record.change = Some(change_summary.clone());
        }
        if record.recorded_at_unix_ms.is_none() {
            record.recorded_at_unix_ms = Some(unix_ms_now());
        }
        if let Some(window) = record.time_window_sec {
            if !window[0].is_finite()
                || !window[1].is_finite()
                || window[0] < -super::validate::TIME_EPS
                || window[1] <= window[0]
                || window[1] > phrase.marks.duration_sec + super::validate::TIME_EPS
            {
                return Err(VoicebankError::new(
                    VoicebankErrorCode::InvalidArgument,
                    format!(
                        "audit time_window_sec [{}, {}) must be finite, ordered and within [0, {}]",
                        window[0], window[1], phrase.marks.duration_sec
                    ),
                ));
            }
        }
    }

    let manifest_file = library
        .manifest_path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| "voicebank.json".into());
    let mut marks_by_phrase: BTreeMap<String, PhraseMarks> = BTreeMap::new();
    for (phrase_id, loaded) in &library.phrases {
        if phrase_id == &request.phrase_id {
            marks_by_phrase.insert(phrase_id.clone(), next_marks.clone());
        } else {
            marks_by_phrase.insert(phrase_id.clone(), loaded.marks.clone());
        }
    }
    let new_revision = compute_library_revision(&new_manifest, &marks_by_phrase);

    // A Producer save originates from the App UI. It is the trusted human
    // listening/review action: record a phrase-level audit bound to the
    // resulting library revision (plus media and marks hashes) so
    // `allow_unconfirmed_auto` can accept this exact revision's auto_draft
    // candidates. Agent records (above) are tagged `agent_self_report` and
    // never satisfy that gate.
    if request.actor == ReviewActor::Producer
        && audit_records.is_empty()
        && matches!(
            next_marks.review_state,
            ReviewState::AutoDraft | ReviewState::Confirmed
        )
    {
        let next_marks_bytes = serialize_pretty_json(&next_marks)?;
        audit_records.push(ReviewAuditRecord {
            origin: Some(AUDIT_ORIGIN_PRODUCER_UI.to_owned()),
            wav_sha256: Some(phrase.entry.content_sha256.clone()),
            marks_sha256: Some(sha256_bytes(&next_marks_bytes)),
            phrase_id: request.phrase_id.clone(),
            object_id: request.phrase_id.clone(),
            time_window_sec: Some([0.0, phrase.marks.duration_sec]),
            source_version: Some(new_revision.clone()),
            method: Some("listening".to_owned()),
            heard_issue: None,
            change: Some(change_summary.clone()),
            result: Some("passed".to_owned()),
            remaining_doubt: None,
            actor: Some(ReviewActor::Producer),
            recorded_at_unix_ms: Some(unix_ms_now()),
        });
    }

    let mut updates: Vec<LibraryFileUpdate> = Vec::new();
    let marks_changed = outcome.changed;
    if marks_changed || entry_state_changed {
        updates.push(LibraryFileUpdate {
            rel_path: manifest_file.clone(),
            bytes: serialize_pretty_json(&new_manifest)?,
        });
        updates.push(LibraryFileUpdate {
            rel_path: phrase.entry.marks_rel_path.clone(),
            bytes: serialize_pretty_json(&next_marks)?,
        });
    }

    if let Some(source_value) = request.source.clone() {
        let new_records = normalize_source_value(source_value, &request.phrase_id)?;
        let existing = match read_safe_optional(&library.root, "review/sources.json")? {
            Some(bytes) => parse_sources_bytes(&bytes)?,
            None => Vec::new(),
        };
        let mut merged: Vec<Value> = existing
            .into_iter()
            .filter(|entry| {
                entry.get("phrase_id").and_then(Value::as_str) != Some(request.phrase_id.as_str())
            })
            .collect();
        merged.extend(new_records);
        updates.push(LibraryFileUpdate {
            rel_path: "review/sources.json".to_owned(),
            bytes: build_sources_document(&merged)?,
        });
    }

    if !audit_records.is_empty() {
        let mut bytes =
            read_safe_optional(&library.root, "review/audit.jsonl")?.unwrap_or_default();
        if !bytes.is_empty() && !bytes.ends_with(b"\n") {
            bytes.push(b'\n');
        }
        for record in &audit_records {
            let line = serde_json::to_vec(record)
                .map_err(|error| io_error(format!("cannot serialize audit record: {error}")))?;
            bytes.extend_from_slice(&line);
            bytes.push(b'\n');
        }
        updates.push(LibraryFileUpdate {
            rel_path: "review/audit.jsonl".to_owned(),
            bytes,
        });
    }

    let written_files = atomic_publish_files_unlocked(&library.root, &updates)?;
    Ok(ReviewPublishOutcome {
        library_id: library.manifest.library_id.clone(),
        library_revision: new_revision,
        previous_library_revision: previous_revision,
        phrase_id: request.phrase_id.clone(),
        marks: next_marks,
        changed: outcome.changed,
        preserved: outcome.preserved,
        changes: outcome.changes,
        written_files,
        audit: audit_records,
    })
}

// ---------------------------------------------------------------------------
// Auto-draft merge / review-state merge / migration differences
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationItem {
    pub layer: String,
    pub id: String,
    pub reason: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationDiff {
    pub hash_changed: bool,
    pub old_content_sha256: String,
    pub new_content_sha256: String,
    pub added_phones: Vec<String>,
    pub removed_phones: Vec<String>,
    pub added_syllables: Vec<String>,
    pub removed_syllables: Vec<String>,
    pub added_transitions: Vec<String>,
    pub removed_transitions: Vec<String>,
    pub modified_syllables: Vec<String>,
    pub modified_transitions: Vec<String>,
    pub preserved_manual_phones: Vec<String>,
    pub preserved_manual_syllables: Vec<String>,
    pub preserved_manual_transitions: Vec<String>,
    pub preserved_locked_syllables: Vec<String>,
    pub preserved_locked_transitions: Vec<String>,
    pub preserved_manual_tag_count: usize,
    pub manual_items_requiring_migration: Vec<MigrationItem>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoDraftMergeOutcome {
    pub merged: PhraseMarks,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserved_previous: Option<PhraseMarks>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unapplied_fresh_auto: Option<PhraseMarks>,
    pub diff: MigrationDiff,
}

fn ids_of<T>(items: &[T], id: impl Fn(&T) -> &str) -> Vec<String> {
    items.iter().map(|item| id(item).to_owned()).collect()
}

fn added_removed(old_ids: &[String], new_ids: &[String]) -> (Vec<String>, Vec<String>) {
    let old_set: HashSet<&str> = old_ids.iter().map(String::as_str).collect();
    let new_set: HashSet<&str> = new_ids.iter().map(String::as_str).collect();
    let added = new_ids
        .iter()
        .filter(|id| !old_set.contains(id.as_str()))
        .cloned()
        .collect();
    let removed = old_ids
        .iter()
        .filter(|id| !new_set.contains(id.as_str()))
        .cloned()
        .collect();
    (added, removed)
}

fn base_migration_diff(old: &PhraseMarks, fresh: &PhraseMarks) -> MigrationDiff {
    let old_phones = ids_of(&old.phones, |item| item.id.as_str());
    let new_phones = ids_of(&fresh.phones, |item| item.id.as_str());
    let (added_phones, removed_phones) = added_removed(&old_phones, &new_phones);
    let old_syllables = ids_of(&old.syllables, |item| item.id.as_str());
    let new_syllables = ids_of(&fresh.syllables, |item| item.id.as_str());
    let (added_syllables, removed_syllables) = added_removed(&old_syllables, &new_syllables);
    let old_transitions = ids_of(&old.transitions, |item| item.id.as_str());
    let new_transitions = ids_of(&fresh.transitions, |item| item.id.as_str());
    let (added_transitions, removed_transitions) =
        added_removed(&old_transitions, &new_transitions);
    let old_syllable_map: HashMap<&str, &SyllableSegment> = old
        .syllables
        .iter()
        .map(|item| (item.id.as_str(), item))
        .collect();
    let mut modified_syllables = Vec::new();
    for syllable in &fresh.syllables {
        if let Some(existing) = old_syllable_map.get(syllable.id.as_str()) {
            if !existing.content_eq(syllable) {
                modified_syllables.push(syllable.id.clone());
            }
        }
    }
    let old_transition_map: HashMap<&str, &TransitionSegment> = old
        .transitions
        .iter()
        .map(|item| (item.id.as_str(), item))
        .collect();
    let mut modified_transitions = Vec::new();
    for transition in &fresh.transitions {
        if let Some(existing) = old_transition_map.get(transition.id.as_str()) {
            if !existing.content_eq(transition) {
                modified_transitions.push(transition.id.clone());
            }
        }
    }
    MigrationDiff {
        hash_changed: old.content_sha256 != fresh.content_sha256,
        old_content_sha256: old.content_sha256.clone(),
        new_content_sha256: fresh.content_sha256.clone(),
        added_phones,
        removed_phones,
        added_syllables,
        removed_syllables,
        added_transitions,
        removed_transitions,
        modified_syllables,
        modified_transitions,
        ..Default::default()
    }
}

impl PhraseMarks {
    /// Re-running automated alignment must NEVER overwrite human-confirmed,
    /// human-disabled, or manually edited boundaries and tags.
    pub fn merge_auto_draft(&self, fresh_auto: PhraseMarks) -> PhraseMarks {
        self.merge_auto_draft_report(fresh_auto).merged
    }

    /// Detailed auto-draft merge: preserves human boundaries, tags,
    /// `confirmed` and `disabled` objects, merges review states by strictness
    /// and reports migration differences when the audio hash or IDs change.
    pub fn merge_auto_draft_report(&self, fresh_auto: PhraseMarks) -> AutoDraftMergeOutcome {
        let mut diff = base_migration_diff(self, &fresh_auto);
        let hash_changed = diff.hash_changed;
        if hash_changed {
            for phone in &self.phones {
                if phone.provenance == MarkProvenance::Manual {
                    diff.manual_items_requiring_migration.push(MigrationItem {
                        layer: "phones".into(),
                        id: phone.id.clone(),
                        reason: "content_sha256 changed; manual phone needs re-check/migration"
                            .into(),
                    });
                }
            }
            for syllable in &self.syllables {
                if syllable.provenance == MarkProvenance::Manual
                    || syllable.review_state.is_human_locked()
                {
                    diff.manual_items_requiring_migration.push(MigrationItem {
                        layer: "syllables".into(),
                        id: syllable.id.clone(),
                        reason: "content_sha256 changed; manual/confirmed/disabled syllable needs re-check/migration".into(),
                    });
                }
            }
            for transition in &self.transitions {
                if transition.provenance == MarkProvenance::Manual
                    || transition.review_state.is_human_locked()
                {
                    diff.manual_items_requiring_migration.push(MigrationItem {
                        layer: "transitions".into(),
                        id: transition.id.clone(),
                        reason: "content_sha256 changed; manual/confirmed/disabled transition needs re-check/migration".into(),
                    });
                }
            }
            for tag in &self.tags {
                if tag.provenance == MarkProvenance::Manual {
                    diff.manual_items_requiring_migration.push(MigrationItem {
                        layer: "tags".into(),
                        id: tag.tag.clone(),
                        reason: "content_sha256 changed; manual tag needs re-check/migration"
                            .into(),
                    });
                }
            }
            diff.notes
                .push("audio content_sha256 changed; old marks preserved for migration".into());
            return AutoDraftMergeOutcome {
                merged: self.clone(),
                preserved_previous: Some(self.clone()),
                unapplied_fresh_auto: Some(fresh_auto),
                diff,
            };
        }
        if self.review_state.is_human_locked() {
            diff.manual_items_requiring_migration.push(MigrationItem {
                layer: "phrase".into(),
                id: self.phrase_id.clone(),
                reason: format!(
                    "phrase review_state {:?} is human-locked; fresh auto draft not applied",
                    self.review_state
                ),
            });
            diff.notes
                .push("phrase is human-locked; fresh auto draft kept unapplied".into());
            return AutoDraftMergeOutcome {
                merged: self.clone(),
                preserved_previous: Some(self.clone()),
                unapplied_fresh_auto: Some(fresh_auto),
                diff,
            };
        }

        let mut merged = fresh_auto.clone();
        merged.review_state = self.review_state.strictest(fresh_auto.review_state);

        // Phones: preserve matching manual phones.
        let manual_phones: HashMap<&str, &PhoneSegment> = self
            .phones
            .iter()
            .filter(|phone| phone.provenance == MarkProvenance::Manual)
            .map(|phone| (phone.id.as_str(), phone))
            .collect();
        for phone in &mut merged.phones {
            if let Some(existing) = manual_phones.get(phone.id.as_str()) {
                *phone = (*existing).clone();
                diff.preserved_manual_phones.push(phone.id.clone());
            }
        }
        for old_phone in &self.phones {
            if old_phone.provenance == MarkProvenance::Manual
                && !merged.phones.iter().any(|phone| phone.id == old_phone.id)
            {
                diff.manual_items_requiring_migration.push(MigrationItem {
                    layer: "phones".into(),
                    id: old_phone.id.clone(),
                    reason: "old manual phone id disappeared from fresh auto draft".into(),
                });
            }
        }

        // Syllables: preserve matching manual/human-locked items; merge states.
        let old_syllables: HashMap<&str, &SyllableSegment> = self
            .syllables
            .iter()
            .map(|item| (item.id.as_str(), item))
            .collect();
        for syllable in &mut merged.syllables {
            if let Some(existing) = old_syllables.get(syllable.id.as_str()) {
                let manual = existing.provenance == MarkProvenance::Manual;
                let locked = existing.review_state.is_human_locked();
                if manual || locked {
                    *syllable = (*existing).clone();
                    if manual {
                        diff.preserved_manual_syllables.push(syllable.id.clone());
                    }
                    if locked {
                        diff.preserved_locked_syllables.push(syllable.id.clone());
                    }
                } else {
                    syllable.review_state = existing.review_state.strictest(syllable.review_state);
                }
            }
        }
        for old_syllable in &self.syllables {
            if !merged
                .syllables
                .iter()
                .any(|syllable| syllable.id == old_syllable.id)
                && (old_syllable.provenance == MarkProvenance::Manual
                    || old_syllable.review_state.is_human_locked())
            {
                diff.manual_items_requiring_migration.push(MigrationItem {
                    layer: "syllables".into(),
                    id: old_syllable.id.clone(),
                    reason: "old manual/confirmed/disabled syllable id disappeared from fresh auto draft".into(),
                });
            }
        }

        // Transitions: preserve matching manual/human-locked items; merge states.
        let old_transitions: HashMap<&str, &TransitionSegment> = self
            .transitions
            .iter()
            .map(|item| (item.id.as_str(), item))
            .collect();
        for transition in &mut merged.transitions {
            if let Some(existing) = old_transitions.get(transition.id.as_str()) {
                let manual = existing.provenance == MarkProvenance::Manual;
                let locked = existing.review_state.is_human_locked();
                if manual || locked {
                    *transition = (*existing).clone();
                    if manual {
                        diff.preserved_manual_transitions
                            .push(transition.id.clone());
                    }
                    if locked {
                        diff.preserved_locked_transitions
                            .push(transition.id.clone());
                    }
                } else {
                    transition.review_state =
                        existing.review_state.strictest(transition.review_state);
                }
            }
        }
        for old_transition in &self.transitions {
            if !merged
                .transitions
                .iter()
                .any(|transition| transition.id == old_transition.id)
                && (old_transition.provenance == MarkProvenance::Manual
                    || old_transition.review_state.is_human_locked())
            {
                diff.manual_items_requiring_migration.push(MigrationItem {
                    layer: "transitions".into(),
                    id: old_transition.id.clone(),
                    reason: "old manual/confirmed/disabled transition id disappeared from fresh auto draft".into(),
                });
            }
        }

        // Tags: keep fresh auto tags and preserve manual tags when still valid.
        let merged_syllable_ids: HashSet<&str> = merged
            .syllables
            .iter()
            .map(|syllable| syllable.id.as_str())
            .collect();
        let fresh_tags = fresh_auto.tags.clone();
        for old_tag in &self.tags {
            if old_tag.provenance != MarkProvenance::Manual {
                continue;
            }
            let valid_scope = match &old_tag.scope {
                TagScope::Phrase => true,
                TagScope::Syllable { syllable_id } => {
                    merged_syllable_ids.contains(syllable_id.as_str())
                }
                TagScope::Span { start_sec, end_sec } => {
                    start_sec.is_finite()
                        && end_sec.is_finite()
                        && *start_sec >= -super::validate::TIME_EPS
                        && *end_sec > *start_sec
                        && *end_sec <= merged.duration_sec + super::validate::TIME_EPS
                }
            };
            if !valid_scope {
                diff.manual_items_requiring_migration.push(MigrationItem {
                    layer: "tags".into(),
                    id: old_tag.tag.clone(),
                    reason: "manual tag scope no longer exists in merged marks".into(),
                });
                continue;
            }
            diff.preserved_manual_tag_count += 1;
            if let Some(existing) = merged
                .tags
                .iter_mut()
                .find(|fresh_tag| same_tag_scope(fresh_tag, old_tag))
            {
                *existing = old_tag.clone();
            } else if !merged.tags.contains(old_tag) {
                merged.tags.push(old_tag.clone());
            }
        }
        let _ = fresh_tags;
        if self.lyric.is_some() {
            merged.lyric = self.lyric.clone();
        }

        let had_removed_ids = !diff.removed_phones.is_empty()
            || !diff.removed_syllables.is_empty()
            || !diff.removed_transitions.is_empty();
        let preserved_previous =
            if had_removed_ids || !diff.manual_items_requiring_migration.is_empty() {
                Some(self.clone())
            } else {
                None
            };
        if had_removed_ids {
            diff.notes
                .push("old IDs disappeared; previous marks preserved for migration".into());
        }
        AutoDraftMergeOutcome {
            merged,
            preserved_previous,
            unapplied_fresh_auto: None,
            diff,
        }
    }
}

/// Minimal legacy single-note migration: build a one-syllable draft phrase
/// (marked `needs_review`) for a producer to calibrate.
#[allow(clippy::too_many_arguments)]
pub fn draft_legacy_single_note_marks(
    phrase_id: &str,
    wav_rel_path: &str,
    content_sha256: &str,
    sample_rate: u32,
    duration_sec: f64,
    language: &str,
    reading: &str,
    lyric: Option<String>,
) -> Result<PhraseMarks, VoicebankError> {
    if reading.trim().is_empty() {
        return Err(VoicebankError::new(
            VoicebankErrorCode::InvalidArgument,
            "legacy single-note draft requires a non-empty reading",
        ));
    }
    if sample_rate == 0 || !duration_sec.is_finite() || duration_sec <= 0.0 {
        return Err(VoicebankError::new(
            VoicebankErrorCode::InvalidArgument,
            "legacy single-note draft requires positive sample_rate and duration_sec",
        ));
    }
    let marks = PhraseMarks {
        schema_version: VOICEBANK_SCHEMA_VERSION,
        phrase_id: phrase_id.to_owned(),
        wav_rel_path: wav_rel_path.to_owned(),
        content_sha256: content_sha256.to_owned(),
        sample_rate,
        duration_sec,
        language: language.to_owned(),
        lyric,
        review_state: ReviewState::NeedsReview,
        phones: vec![PhoneSegment {
            id: "p0".to_owned(),
            label: reading.trim().to_owned(),
            start_sec: 0.0,
            end_sec: duration_sec,
            role: PhoneRole::Nucleus,
            provenance: MarkProvenance::Auto,
            confidence: None,
        }],
        syllables: vec![SyllableSegment {
            id: "s0".to_owned(),
            reading: reading.trim().to_owned(),
            start_sec: 0.0,
            end_sec: duration_sec,
            phone_ids: vec!["p0".to_owned()],
            vowel_onset_sec: Some(0.0),
            stable_vowel_regions_sec: Vec::new(),
            f0_median_midi: None,
            review_state: ReviewState::NeedsReview,
            provenance: MarkProvenance::Auto,
        }],
        transitions: Vec::new(),
        tags: vec![ScopedTag {
            tag: "legacy_single_note".to_owned(),
            scope: TagScope::Phrase,
            provenance: MarkProvenance::Manual,
        }],
    };
    let issues = marks.collect_issues("legacy.marks.json");
    if !issues.is_empty() {
        return Err(VoicebankError::from_issues(issues));
    }
    Ok(marks)
}

impl From<&crate::contract::VoicebankReviewPatch> for MarksPatch {
    fn from(patch: &crate::contract::VoicebankReviewPatch) -> Self {
        Self {
            review_state: patch.review_state,
            language: patch.language.clone(),
            lyric: patch.lyric.clone(),
            phones: patch.phones.clone(),
            syllables: patch.syllables.clone(),
            transitions: patch.transitions.clone(),
            tags: patch.tags.clone(),
        }
    }
}

impl ReviewAuditRecord {
    /// Convert the MCP review audit request into a persisted audit record,
    /// filling the phrase id supplied by the enclosing review request.
    pub fn from_contract(phrase_id: &str, audit: &crate::contract::VoicebankAuditRequest) -> Self {
        Self {
            origin: None,
            phrase_id: phrase_id.to_owned(),
            object_id: audit.object_id.clone(),
            wav_sha256: None,
            marks_sha256: None,
            time_window_sec: audit.time_window_sec,
            source_version: audit.source_version.clone(),
            method: audit.method.clone(),
            heard_issue: audit.heard_issue.clone(),
            change: audit.change.clone(),
            result: audit.result.clone(),
            remaining_doubt: audit.remaining_doubt.clone(),
            actor: None,
            recorded_at_unix_ms: None,
        }
    }
}

impl ReviewPublishRequest {
    /// Build a publish request from the MCP contract shape with an explicit
    /// actor chosen by the host (MCP always passes `ReviewActor::Agent`).
    pub fn from_contract(
        request: &crate::contract::VoicebankReviewRequest,
        actor: ReviewActor,
    ) -> Result<Self, VoicebankError> {
        let expected_library_revision = request
            .expected_library_revision
            .clone()
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| {
                VoicebankError::new(
                    VoicebankErrorCode::InvalidArgument,
                    "review publish requires expected_library_revision",
                )
            })?;
        let phrase_id = request
            .phrase_id
            .clone()
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| {
                VoicebankError::new(
                    VoicebankErrorCode::InvalidArgument,
                    "review publish requires phrase_id",
                )
            })?;
        let patch = request
            .patch
            .as_ref()
            .map(MarksPatch::from)
            .ok_or_else(|| {
                VoicebankError::new(
                    VoicebankErrorCode::InvalidArgument,
                    "review publish requires patch",
                )
            })?;
        let audit = request
            .audit
            .as_ref()
            .map(|audit| vec![ReviewAuditRecord::from_contract(&phrase_id, audit)])
            .unwrap_or_default();
        Ok(Self {
            expected_library_revision,
            phrase_id,
            actor,
            patch,
            source: request.source.clone(),
            audit,
        })
    }
}
