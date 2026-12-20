//! Structured validation and operation errors shared by the voicebank core.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Coarse error code returned at the MCP/domain boundary. The first seven
/// variants mirror the v1 requirements document; the rest cover local file
/// and lookup failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum VoicebankErrorCode {
    VoicebankSchemaInvalid,
    MediaHashMismatch,
    MarkReferenceInvalid,
    ReviewRequired,
    InsufficientPreroll,
    NoStableRegion,
    PlanStale,
    RevisionConflict,
    IdempotencyConflict,
    InvalidArgument,
    PhraseNotFound,
    CandidateNotFound,
    IoError,
}

impl VoicebankErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VoicebankSchemaInvalid => "VOICEBANK_SCHEMA_INVALID",
            Self::MediaHashMismatch => "MEDIA_HASH_MISMATCH",
            Self::MarkReferenceInvalid => "MARK_REFERENCE_INVALID",
            Self::ReviewRequired => "REVIEW_REQUIRED",
            Self::InsufficientPreroll => "INSUFFICIENT_PREROLL",
            Self::NoStableRegion => "NO_STABLE_REGION",
            Self::PlanStale => "PLAN_STALE",
            Self::RevisionConflict => "REVISION_CONFLICT",
            Self::IdempotencyConflict => "IDEMPOTENCY_CONFLICT",
            Self::InvalidArgument => "INVALID_ARGUMENT",
            Self::PhraseNotFound => "PHRASE_NOT_FOUND",
            Self::CandidateNotFound => "CANDIDATE_NOT_FOUND",
            Self::IoError => "IO_ERROR",
        }
    }
}

/// Fine-grained issue code attached to a single problem in a validation report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum VoicebankIssueCode {
    InvalidJson,
    UnknownField,
    SchemaInvalid,
    UnsupportedSchemaVersion,
    EmptyField,
    DuplicatePhraseId,
    DuplicateLayerId,
    InvalidPath,
    MarksPathMismatch,
    PathEscape,
    SymlinkNotAllowed,
    FileNotFound,
    FileNotRegular,
    FileReadError,
    InvalidHashFormat,
    MediaHashMismatch,
    ManifestMarksMismatch,
    DurationMismatch,
    SampleRateMismatch,
    WavInvalid,
    TimeNotFinite,
    InvalidSpan,
    PhoneNotOrdered,
    PhoneOverlap,
    ConfidenceOutOfRange,
    InvalidPhoneReference,
    DuplicatePhoneReference,
    PhoneReferenceNotOrdered,
    PhoneOutsideSyllable,
    EmptyPhoneList,
    AnchorNotInNucleus,
    StableRegionInvalid,
    StableRegionNotInNucleus,
    StableRegionOverlap,
    InvalidPitch,
    InvalidTransitionReference,
    TransitionKindMismatch,
    TransitionNotAdjacent,
    TransitionBoundaryOutOfRange,
    InvalidTagScope,
    ConfirmedRequiresProducer,
    ReviewPermissionDenied,
    AuditRequired,
    RevisionConflict,
    PlanConflict,
}

impl VoicebankIssueCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidJson => "INVALID_JSON",
            Self::UnknownField => "UNKNOWN_FIELD",
            Self::SchemaInvalid => "SCHEMA_INVALID",
            Self::UnsupportedSchemaVersion => "UNSUPPORTED_SCHEMA_VERSION",
            Self::EmptyField => "EMPTY_FIELD",
            Self::DuplicatePhraseId => "DUPLICATE_PHRASE_ID",
            Self::DuplicateLayerId => "DUPLICATE_LAYER_ID",
            Self::InvalidPath => "INVALID_PATH",
            Self::MarksPathMismatch => "MARKS_PATH_MISMATCH",
            Self::PathEscape => "PATH_ESCAPE",
            Self::SymlinkNotAllowed => "SYMLINK_NOT_ALLOWED",
            Self::FileNotFound => "FILE_NOT_FOUND",
            Self::FileNotRegular => "FILE_NOT_REGULAR",
            Self::FileReadError => "FILE_READ_ERROR",
            Self::InvalidHashFormat => "INVALID_HASH_FORMAT",
            Self::MediaHashMismatch => "MEDIA_HASH_MISMATCH",
            Self::ManifestMarksMismatch => "MANIFEST_MARKS_MISMATCH",
            Self::DurationMismatch => "DURATION_MISMATCH",
            Self::SampleRateMismatch => "SAMPLE_RATE_MISMATCH",
            Self::WavInvalid => "WAV_INVALID",
            Self::TimeNotFinite => "TIME_NOT_FINITE",
            Self::InvalidSpan => "INVALID_SPAN",
            Self::PhoneNotOrdered => "PHONE_NOT_ORDERED",
            Self::PhoneOverlap => "PHONE_OVERLAP",
            Self::ConfidenceOutOfRange => "CONFIDENCE_OUT_OF_RANGE",
            Self::InvalidPhoneReference => "INVALID_PHONE_REFERENCE",
            Self::DuplicatePhoneReference => "DUPLICATE_PHONE_REFERENCE",
            Self::PhoneReferenceNotOrdered => "PHONE_REFERENCE_NOT_ORDERED",
            Self::PhoneOutsideSyllable => "PHONE_OUTSIDE_SYLLABLE",
            Self::EmptyPhoneList => "EMPTY_PHONE_LIST",
            Self::AnchorNotInNucleus => "ANCHOR_NOT_IN_NUCLEUS",
            Self::StableRegionInvalid => "STABLE_REGION_INVALID",
            Self::StableRegionNotInNucleus => "STABLE_REGION_NOT_IN_NUCLEUS",
            Self::StableRegionOverlap => "STABLE_REGION_OVERLAP",
            Self::InvalidPitch => "INVALID_PITCH",
            Self::InvalidTransitionReference => "INVALID_TRANSITION_REFERENCE",
            Self::TransitionKindMismatch => "TRANSITION_KIND_MISMATCH",
            Self::TransitionNotAdjacent => "TRANSITION_NOT_ADJACENT",
            Self::TransitionBoundaryOutOfRange => "TRANSITION_BOUNDARY_OUT_OF_RANGE",
            Self::InvalidTagScope => "INVALID_TAG_SCOPE",
            Self::ConfirmedRequiresProducer => "CONFIRMED_REQUIRES_PRODUCER",
            Self::ReviewPermissionDenied => "REVIEW_PERMISSION_DENIED",
            Self::AuditRequired => "AUDIT_REQUIRED",
            Self::RevisionConflict => "REVISION_CONFLICT",
            Self::PlanConflict => "PLAN_CONFLICT",
        }
    }
}

/// One issue found while validating a library or applying a review patch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationIssue {
    /// Fine-grained structured issue code.
    pub code: VoicebankIssueCode,
    /// Coarse MCP/domain error category.
    pub category: VoicebankErrorCode,
    /// File the problem was found in, relative to the bank root when possible.
    pub file: String,
    /// Phrase associated with the issue, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phrase_id: Option<String>,
    /// JSON-like field path, e.g. `syllables[1].stable_vowel_regions_sec[0]`.
    pub field_path: String,
    pub message: String,
}

impl ValidationIssue {
    pub fn new(
        code: VoicebankIssueCode,
        category: VoicebankErrorCode,
        file: impl Into<String>,
        phrase_id: Option<String>,
        field_path: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            category,
            file: file.into(),
            phrase_id,
            field_path: field_path.into(),
            message: message.into(),
        }
    }
}

/// Structured error returned by fallible core operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoicebankError {
    pub code: VoicebankErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub issues: Vec<ValidationIssue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<serde_json::Value>,
}

impl VoicebankError {
    pub fn new(code: VoicebankErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            issues: Vec::new(),
            object: None,
            details: None,
        }
    }

    pub fn with_object(mut self, object: impl Into<String>) -> Self {
        self.object = Some(object.into());
        self
    }

    pub fn with_details(mut self, details: serde_json::Value) -> Self {
        self.details = Some(details);
        self
    }

    pub fn with_issue(mut self, issue: ValidationIssue) -> Self {
        self.issues.push(issue);
        self
    }

    pub fn from_issues(issues: Vec<ValidationIssue>) -> Self {
        let code = choose_error_code(&issues);
        let message = issues
            .first()
            .map(|issue| issue.message.clone())
            .unwrap_or_else(|| "voicebank validation failed".into());
        Self {
            code,
            message,
            issues,
            object: None,
            details: None,
        }
    }

    pub fn permission(
        code: VoicebankIssueCode,
        field_path: &str,
        message: impl Into<String>,
    ) -> Self {
        let message = message.into();
        let issue = ValidationIssue::new(
            code,
            VoicebankErrorCode::ReviewRequired,
            "voicebank",
            None,
            field_path,
            message.clone(),
        );
        Self {
            code: VoicebankErrorCode::ReviewRequired,
            message,
            issues: vec![issue],
            object: None,
            details: None,
        }
    }
}

pub(crate) fn choose_error_code(issues: &[ValidationIssue]) -> VoicebankErrorCode {
    if issues
        .iter()
        .any(|issue| issue.category == VoicebankErrorCode::MediaHashMismatch)
    {
        return VoicebankErrorCode::MediaHashMismatch;
    }
    if issues
        .iter()
        .any(|issue| issue.category == VoicebankErrorCode::MarkReferenceInvalid)
    {
        return VoicebankErrorCode::MarkReferenceInvalid;
    }
    if let Some(first) = issues.first() {
        return first.category;
    }
    VoicebankErrorCode::VoicebankSchemaInvalid
}

impl fmt::Display for VoicebankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code.as_str(), self.message)
    }
}

impl std::error::Error for VoicebankError {}
