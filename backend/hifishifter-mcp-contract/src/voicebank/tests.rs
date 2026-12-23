use super::*;
use crate::contract::{
    CurveAnchor, CurveSegmentShape, NormalizeMode, NormalizeSpec, PlanSeamOverride,
    PlanSyllableMode, SyllablePlanSeams,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "hfs_vb_{}_{}_{}",
            name,
            std::process::id(),
            TEST_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_wav(path: &Path, sample_rate: u32, channels: u16, frames: usize) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let spec = hound::WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    let total = frames * channels as usize;
    for index in 0..total {
        let sample = if index % 2 == 0 { 1200i16 } else { -1200i16 };
        writer.write_sample(sample).unwrap();
    }
    writer.finalize().unwrap();
}

fn sample_marks(hash: &str) -> PhraseMarks {
    PhraseMarks {
        schema_version: VOICEBANK_SCHEMA_VERSION,
        phrase_id: "line01".into(),
        wav_rel_path: "phrases/line01.wav".into(),
        content_sha256: hash.into(),
        sample_rate: 44_100,
        duration_sec: 1.0,
        language: "ja".into(),
        lyric: None,
        review_state: ReviewState::AutoDraft,
        phones: vec![
            PhoneSegment {
                id: "p1".into(),
                label: "k".into(),
                start_sec: 0.05,
                end_sec: 0.12,
                role: PhoneRole::Onset,
                provenance: MarkProvenance::Auto,
                confidence: Some(0.92),
            },
            PhoneSegment {
                id: "p2".into(),
                label: "a".into(),
                start_sec: 0.12,
                end_sec: 0.48,
                role: PhoneRole::Nucleus,
                provenance: MarkProvenance::Auto,
                confidence: Some(0.97),
            },
            PhoneSegment {
                id: "p3".into(),
                label: "t".into(),
                start_sec: 0.48,
                end_sec: 0.56,
                role: PhoneRole::Onset,
                provenance: MarkProvenance::Auto,
                confidence: Some(0.90),
            },
            PhoneSegment {
                id: "p4".into(),
                label: "a".into(),
                start_sec: 0.56,
                end_sec: 0.95,
                role: PhoneRole::Nucleus,
                provenance: MarkProvenance::Auto,
                confidence: None,
            },
        ],
        syllables: vec![
            SyllableSegment {
                id: "s1".into(),
                reading: "ka".into(),
                start_sec: 0.05,
                end_sec: 0.48,
                phone_ids: vec!["p1".into(), "p2".into()],
                vowel_onset_sec: Some(0.12),
                stable_vowel_regions_sec: vec![[0.16, 0.42]],
                f0_median_midi: Some(62.5),
                review_state: ReviewState::AutoDraft,
                provenance: MarkProvenance::Auto,
            },
            SyllableSegment {
                id: "s2".into(),
                reading: "ta".into(),
                start_sec: 0.48,
                end_sec: 0.95,
                phone_ids: vec!["p3".into(), "p4".into()],
                vowel_onset_sec: Some(0.56),
                stable_vowel_regions_sec: vec![[0.60, 0.89]],
                f0_median_midi: Some(64.0),
                review_state: ReviewState::AutoDraft,
                provenance: MarkProvenance::Auto,
            },
        ],
        transitions: vec![TransitionSegment {
            id: "tr1".into(),
            reading: "at".into(),
            kind: TransitionKind::CrossSyllableVc,
            from_syllable_id: "s1".into(),
            to_syllable_id: Some("s2".into()),
            start_sec: 0.39,
            boundary_sec: 0.48,
            end_sec: 0.59,
            review_state: ReviewState::AutoDraft,
            provenance: MarkProvenance::Auto,
        }],
        tags: vec![ScopedTag {
            tag: "soft".into(),
            scope: TagScope::Syllable {
                syllable_id: "s1".into(),
            },
            provenance: MarkProvenance::Auto,
        }],
    }
}

fn sample_manifest(hash: &str, duration_sec: f64) -> VoicebankManifest {
    VoicebankManifest {
        schema_version: VOICEBANK_SCHEMA_VERSION,
        library_id: "demo-ja".into(),
        name: "清唱示例".into(),
        singer: None,
        default_language: "ja".into(),
        aligner_revision: None,
        phrases: vec![PhraseIndexEntry {
            phrase_id: "line01".into(),
            wav_rel_path: "phrases/line01.wav".into(),
            marks_rel_path: "phrases/line01.marks.json".into(),
            content_sha256: hash.into(),
            duration_sec,
            lyric_summary: None,
            review_state: ReviewState::AutoDraft,
            tags: Vec::new(),
        }],
    }
}

fn write_manifest_and_marks(
    dir: &Path,
    manifest: &VoicebankManifest,
    marks: &PhraseMarks,
) -> PathBuf {
    let marks_path = dir.join(&marks.wav_rel_path).with_extension("marks.json");
    if let Some(parent) = marks_path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(&marks_path, serde_json::to_vec_pretty(marks).unwrap()).unwrap();
    let manifest_path = dir.join("voicebank.json");
    fs::write(&manifest_path, serde_json::to_vec_pretty(manifest).unwrap()).unwrap();
    manifest_path
}

fn create_bank(dir: &Path) -> (PathBuf, String, VoicebankManifest, PhraseMarks) {
    let wav = dir.join("phrases/line01.wav");
    write_wav(&wav, 44_100, 1, 44_100);
    let hash = sha256_file(&wav).unwrap();
    let marks = sample_marks(&hash);
    let manifest = sample_manifest(&hash, 1.0);
    let manifest_path = write_manifest_and_marks(dir, &manifest, &marks);
    (manifest_path, hash, manifest, marks)
}

fn create_two_phrase_bank(
    dir: &Path,
) -> (PathBuf, VoicebankManifest, BTreeMap<String, PhraseMarks>) {
    let wav1 = dir.join("phrases/line01.wav");
    let wav2 = dir.join("phrases/line02.wav");
    write_wav(&wav1, 44_100, 1, 44_100);
    write_wav(&wav2, 44_100, 1, 44_100);
    let hash1 = sha256_file(&wav1).unwrap();
    let hash2 = sha256_file(&wav2).unwrap();
    let mut marks1 = sample_marks(&hash1);
    marks1.lyric = None;
    let mut marks2 = sample_marks(&hash2);
    marks2.phrase_id = "line02".into();
    marks2.wav_rel_path = "phrases/line02.wav".into();
    marks2.lyric = None;
    let manifest = VoicebankManifest {
        schema_version: VOICEBANK_SCHEMA_VERSION,
        library_id: "demo-ja".into(),
        name: "清唱示例".into(),
        singer: None,
        default_language: "ja".into(),
        aligner_revision: None,
        phrases: vec![
            PhraseIndexEntry {
                phrase_id: "line01".into(),
                wav_rel_path: "phrases/line01.wav".into(),
                marks_rel_path: "phrases/line01.marks.json".into(),
                content_sha256: hash1,
                duration_sec: 1.0,
                lyric_summary: None,
                review_state: ReviewState::AutoDraft,
                tags: vec!["phrase_tag".into()],
            },
            PhraseIndexEntry {
                phrase_id: "line02".into(),
                wav_rel_path: "phrases/line02.wav".into(),
                marks_rel_path: "phrases/line02.marks.json".into(),
                content_sha256: hash2,
                duration_sec: 1.0,
                lyric_summary: None,
                review_state: ReviewState::AutoDraft,
                tags: Vec::new(),
            },
        ],
    };
    let marks1_path = dir.join("phrases/line01.marks.json");
    let marks2_path = dir.join("phrases/line02.marks.json");
    fs::write(&marks1_path, serde_json::to_vec_pretty(&marks1).unwrap()).unwrap();
    fs::write(&marks2_path, serde_json::to_vec_pretty(&marks2).unwrap()).unwrap();
    let manifest_path = dir.join("voicebank.json");
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    let mut map = BTreeMap::new();
    map.insert("line01".to_owned(), marks1);
    map.insert("line02".to_owned(), marks2);
    (manifest_path, manifest, map)
}

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-7, "expected {b}, got {a}");
}

#[test]
fn valid_library_loads_indexes_queries_and_is_deterministic() {
    let dir = TempDir::new("valid");
    let (manifest_path, hash, _manifest, _marks) = create_bank(dir.path());
    let report = validate_library(&manifest_path);
    assert!(report.ok, "unexpected issues: {:?}", report.issues);
    assert!(report.issues.is_empty());
    assert!(report.root.is_some());

    let library = load_library(&manifest_path).unwrap();
    assert_eq!(library.library_id(), "demo-ja");
    assert!(library.library_revision.starts_with("vb1-"));
    assert_eq!(library.library_revision.len(), 4 + 64);
    let reloaded = load_library(&manifest_path).unwrap();
    assert_eq!(library.library_revision, reloaded.library_revision);
    let mut marks_map = BTreeMap::new();
    marks_map.insert("line01".to_owned(), sample_marks(&hash));
    let mut reversed = library.manifest.clone();
    reversed.phrases.reverse();
    assert_eq!(
        compute_library_revision(&reversed, &marks_map),
        library.library_revision
    );

    let summary = library.summary();
    assert_eq!(summary.stats.phrase_count, 1);
    assert_eq!(summary.stats.syllable_count, 2);
    assert_eq!(summary.stats.transition_count, 1);
    assert_eq!(summary.stats.phone_count, 4);
    assert_eq!(summary.stats.phrase_review.auto_draft, 1);
    assert_eq!(summary.stats.syllable_review.auto_draft, 2);
    assert_eq!(summary.stats.transition_review.auto_draft, 1);
    assert_eq!(summary.stats.pending_review.total_auto_draft, 4);
    assert_eq!(summary.stats.pending_review.total_needs_review, 0);
    approx(summary.stats.total_stable_vowel_sec, 0.55);
    assert!(summary.stats.coverage.readings.contains_key("ka"));
    assert!(summary.stats.coverage.vowels.contains_key("a"));
    assert!(summary.stats.coverage.tags.contains_key("soft"));
    assert_eq!(summary.stats.coverage.pitch_min_midi, Some(62.5));
    assert_eq!(summary.stats.coverage.pitch_max_midi, Some(64.0));

    assert_eq!(library.index.phrases.len(), 1);
    assert_eq!(
        library.index.by_reading["ka"]
            .iter()
            .map(|r| r.object_id.as_str())
            .collect::<Vec<_>>(),
        vec!["s1"]
    );
    assert_eq!(
        library.index.by_transition_kind["cross_syllable_vc"].len(),
        1
    );
    assert!(!library.index.by_tag["soft"].is_empty());
    assert_eq!(library.index.by_phrase["line01"].len(), 4);

    let mut query = LibraryQuery {
        reading: Some("ka".into()),
        allow_unconfirmed_auto: true,
        ..Default::default()
    };
    let result = library.query(&query).unwrap();
    assert_eq!(result.total, 1);
    assert_eq!(result.library_id, "demo-ja");
    assert_eq!(result.library_revision, library.library_revision);
    let candidate = &result.candidates[0];
    assert_eq!(candidate.candidate_id, "line01::syllable::s1");
    assert_eq!(candidate.phrase_id, "line01");
    assert_eq!(candidate.object_id, "s1");
    assert_eq!(candidate.kind, CandidateKind::Syllable);
    assert_eq!(candidate.content_sha256, hash);
    assert_eq!(candidate.vowel.as_deref(), Some("a"));
    assert_eq!(candidate.f0_median_midi, Some(62.5));
    assert_eq!(candidate.vowel_onset_sec, Some(0.12));
    assert_eq!(candidate.stable_vowel_regions_sec, vec![[0.16, 0.42]]);
    assert_eq!(candidate.effective_review_state, ReviewState::AutoDraft);
    assert_eq!(candidate.previous_phone, None);
    assert_eq!(candidate.next_phone.as_deref(), Some("t"));
    assert!(candidate.tags.contains(&"soft".to_owned()));
    assert_eq!(candidate.context_window.focus_start_sec, 0.05);
    assert_eq!(candidate.context_window.focus_end_sec, 0.48);
    approx(candidate.context_window.start_sec, 0.05);
    approx(candidate.context_window.end_sec, 0.56);
    approx(candidate.estimated_rate, 1.0);
    assert!(candidate
        .ranking_reasons
        .iter()
        .any(|reason| reason.code == "READING_MATCH"));

    query.target_duration_sec = Some(0.69);
    let result = library.query(&query).unwrap();
    approx(result.candidates[0].estimated_rate, 0.5);
    assert!(result.candidates[0]
        .ranking_reasons
        .iter()
        .any(|reason| reason.code == "DURATION_CLOSER"));

    // ordinary search excludes auto_draft unless explicitly allowed
    let blocked = library
        .query(&LibraryQuery {
            reading: Some("ka".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(blocked.total, 0);
    assert_eq!(blocked.excluded_by_review.auto_draft, 1);

    let allow = |kind: Option<QueryKind>| LibraryQuery {
        kind,
        allow_unconfirmed_auto: true,
        ..Default::default()
    };
    assert_eq!(
        library
            .query(&allow(Some(QueryKind::Phrase)))
            .unwrap()
            .total,
        1
    );
    assert_eq!(
        library
            .query(&allow(Some(QueryKind::Syllable)))
            .unwrap()
            .total,
        2
    );
    assert_eq!(
        library.query(&allow(Some(QueryKind::Vowel))).unwrap().total,
        2
    );
    assert_eq!(
        library.query(&allow(Some(QueryKind::Onset))).unwrap().total,
        2
    );
    assert_eq!(
        library
            .query(&allow(Some(QueryKind::Transition)))
            .unwrap()
            .total,
        1
    );
    assert_eq!(
        library
            .query(&allow(Some(QueryKind::CrossSyllableVc)))
            .unwrap()
            .total,
        1
    );
    assert_eq!(library.query(&allow(Some(QueryKind::Vv))).unwrap().total, 0);

    let at = library
        .query(&LibraryQuery {
            reading: Some("AT".into()),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(at.candidates[0].kind, CandidateKind::Transition);
    assert_eq!(
        at.candidates[0].transition_kind,
        Some(TransitionKind::CrossSyllableVc)
    );
    assert_eq!(at.candidates[0].from_syllable_id.as_deref(), Some("s1"));
    assert_eq!(at.candidates[0].to_syllable_id.as_deref(), Some("s2"));
    assert_eq!(at.candidates[0].boundary_sec, Some(0.48));

    let vowel_a = library
        .query(&LibraryQuery {
            vowel: Some("a".into()),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(vowel_a.total, 3);

    let tagged = library
        .query(&LibraryQuery {
            tags: vec!["#soft".into()],
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(tagged.total, 2);

    let next_t = library
        .query(&LibraryQuery {
            next: Some("t".into()),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        next_t
            .candidates
            .iter()
            .map(|c| c.object_id.as_str())
            .collect::<Vec<_>>(),
        vec!["s1"]
    );
    let prev_a = library
        .query(&LibraryQuery {
            previous: Some("a".into()),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        prev_a
            .candidates
            .iter()
            .map(|c| c.object_id.as_str())
            .collect::<Vec<_>>(),
        vec!["s2"]
    );

    let pitched = library
        .query(&LibraryQuery {
            kind: Some(QueryKind::Syllable),
            pitch_min_midi: Some(62.0),
            pitch_max_midi: Some(63.0),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(pitched.total, 1);
    assert_eq!(pitched.candidates[0].object_id, "s1");

    let paged = library
        .query(&LibraryQuery {
            kind: Some(QueryKind::Syllable),
            allow_unconfirmed_auto: true,
            limit: Some(1),
            offset: 1,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(paged.total, 2);
    assert_eq!(paged.candidates.len(), 1);
    assert_eq!(paged.candidates[0].object_id, "s2");

    let phrase = library
        .query(&LibraryQuery {
            kind: Some(QueryKind::Phrase),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(phrase.candidates[0].candidate_id, "line01::phrase::line01");
    assert_eq!(phrase.candidates[0].duration_sec, 1.0);

    let view = library.phrase_view("line01").unwrap();
    assert_eq!(view.marks.phrase_id, "line01");
    assert_eq!(view.sample_rate, 44_100);
    assert_eq!(view.frames, 44_100);
    assert!(library.phrase_view("missing").is_none());
    assert_eq!(
        read_phrase_marks(&manifest_path, "line01")
            .unwrap()
            .marks
            .syllables
            .len(),
        2
    );
    assert_eq!(
        read_phrase_marks(&manifest_path, "missing")
            .unwrap_err()
            .code,
        VoicebankErrorCode::PhraseNotFound
    );

    assert_eq!(
        library
            .query(&LibraryQuery {
                pitch_min_midi: Some(70.0),
                pitch_max_midi: Some(60.0),
                ..Default::default()
            })
            .unwrap_err()
            .code,
        VoicebankErrorCode::InvalidArgument
    );
    assert_eq!(
        library
            .query(&LibraryQuery {
                reading: Some("nope".into()),
                allow_unconfirmed_auto: true,
                ..Default::default()
            })
            .unwrap()
            .total,
        0
    );
}

#[test]
fn validation_reports_unknown_fields_all_issues_and_path_restrictions() {
    let dir = TempDir::new("validation");
    let (manifest_path, _hash, manifest, marks) = create_bank(dir.path());

    // 1) Unknown fields in manifest, marks, phone and entry, plus a
    // manifest/marks state mismatch. All of them must be reported together.
    let mut manifest_value = serde_json::to_value(&manifest).unwrap();
    manifest_value["extra_manifest"] = json!(true);
    manifest_value["phrases"][0]["extra_entry"] = json!("x");
    manifest_value["phrases"][0]["review_state"] = json!("needs_review");
    let mut marks_value = serde_json::to_value(&marks).unwrap();
    marks_value["unknown_top"] = json!(1);
    marks_value["phones"][0]["extra_phone"] = json!(2);
    marks_value["tags"][0]["scope"]["extra_scope"] = json!(3);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest_value).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.path().join("phrases/line01.marks.json"),
        serde_json::to_vec_pretty(&marks_value).unwrap(),
    )
    .unwrap();
    let report = validate_library(&manifest_path);
    assert!(!report.ok);
    let codes: Vec<VoicebankIssueCode> = report.issues.iter().map(|i| i.code).collect();
    for expected in [
        VoicebankIssueCode::UnknownField,
        VoicebankIssueCode::ManifestMarksMismatch,
    ] {
        assert!(
            codes.contains(&expected),
            "missing {expected:?} in {codes:?}"
        );
    }
    let unknown_paths: Vec<(&str, &str)> = report
        .issues
        .iter()
        .filter(|i| i.code == VoicebankIssueCode::UnknownField)
        .map(|i| (i.file.as_str(), i.field_path.as_str()))
        .collect();
    assert!(unknown_paths.contains(&("voicebank.json", "extra_manifest")));
    assert!(unknown_paths.contains(&("voicebank.json", "phrases[0].extra_entry")));
    assert!(unknown_paths
        .iter()
        .any(|(file, path)| { *file == "phrases/line01.marks.json" && *path == "unknown_top" }));
    assert!(unknown_paths.iter().any(|(file, path)| {
        *file == "phrases/line01.marks.json" && *path == "phones[0].extra_phone"
    }));
    assert!(unknown_paths.iter().any(|(file, path)| {
        *file == "phrases/line01.marks.json" && *path == "tags[0].scope.extra_scope"
    }));
    let mismatch = report
        .issues
        .iter()
        .find(|i| i.code == VoicebankIssueCode::ManifestMarksMismatch)
        .unwrap();
    assert_eq!(mismatch.file, "voicebank.json");
    assert_eq!(mismatch.field_path, "phrases[0].review_state");
    assert_eq!(mismatch.phrase_id.as_deref(), Some("line01"));

    // 2) Hash/duration/sample-rate mismatches and WAV tampering.
    let dir2 = TempDir::new("mismatch");
    let (manifest_path2, hash2, manifest2, mut marks2) = create_bank(dir2.path());
    let mut manifest_bad = manifest2.clone();
    manifest_bad.phrases[0].content_sha256 = "0".repeat(64);
    manifest_bad.phrases[0].duration_sec = 1.2;
    marks2.content_sha256 = "0".repeat(64);
    marks2.duration_sec = 1.2;
    marks2.sample_rate = 48_000;
    let manifest_bad_path = write_manifest_and_marks(dir2.path(), &manifest_bad, &marks2);
    let report2 = validate_library(&manifest_bad_path);
    let codes2: Vec<VoicebankIssueCode> = report2.issues.iter().map(|i| i.code).collect();
    for expected in [
        VoicebankIssueCode::MediaHashMismatch,
        VoicebankIssueCode::DurationMismatch,
        VoicebankIssueCode::SampleRateMismatch,
    ] {
        assert!(
            codes2.contains(&expected),
            "missing {expected:?} in {codes2:?}"
        );
    }
    assert!(report2.issues.iter().any(|i| {
        i.code == VoicebankIssueCode::MediaHashMismatch
            && i.file == "voicebank.json"
            && i.field_path == "phrases[0].content_sha256"
    }));
    assert!(report2.issues.iter().any(|i| {
        i.code == VoicebankIssueCode::MediaHashMismatch
            && i.file == "phrases/line01.marks.json"
            && i.field_path == "content_sha256"
    }));
    assert!(report2.issues.iter().any(|i| {
        i.code == VoicebankIssueCode::DurationMismatch
            && i.file == "phrases/line01.marks.json"
            && i.field_path == "duration_sec"
    }));
    assert!(report2.issues.iter().any(|i| {
        i.code == VoicebankIssueCode::SampleRateMismatch
            && i.file == "phrases/line01.marks.json"
            && i.field_path == "sample_rate"
    }));

    // Rebuild good files then tamper only the WAV bytes.
    write_manifest_and_marks(dir2.path(), &manifest2, &sample_marks(&hash2));
    let wav_path = dir2.path().join("phrases/line01.wav");
    let mut bytes = fs::read(&wav_path).unwrap();
    bytes.push(0);
    fs::write(&wav_path, bytes).unwrap();
    let report_tampered = validate_library(&manifest_path2);
    assert!(report_tampered
        .issues
        .iter()
        .any(|i| i.code == VoicebankIssueCode::MediaHashMismatch));

    // 3) Duration tolerance: one WAV sample period is allowed, two are not.
    let dir3 = TempDir::new("duration");
    let wav3 = dir3.path().join("phrases/line01.wav");
    write_wav(&wav3, 44_100, 1, 44_100);
    let hash3 = sha256_file(&wav3).unwrap();
    for (extra_samples, expect_ok) in [(1.0_f64, true), (2.0_f64, false)] {
        let duration = 1.0 + extra_samples / 44_100.0;
        let manifest3 = sample_manifest(&hash3, duration);
        let mut marks3 = sample_marks(&hash3);
        marks3.duration_sec = duration;
        let path3 = write_manifest_and_marks(dir3.path(), &manifest3, &marks3);
        let report3 = validate_library(&path3);
        if expect_ok {
            assert!(report3.ok, "unexpected issues: {:?}", report3.issues);
        } else {
            assert!(report3
                .issues
                .iter()
                .any(|i| i.code == VoicebankIssueCode::DurationMismatch));
        }
    }

    // 4) Path traversal, absolute paths, backslashes and mismatched companion names.
    let dir4 = TempDir::new("paths");
    let (_, hash4, manifest4, _) = create_bank(dir4.path());
    let cases = [
        ("../outside.wav", VoicebankIssueCode::PathEscape),
        ("/abs/outside.wav", VoicebankIssueCode::PathEscape),
        ("C:outside.wav", VoicebankIssueCode::PathEscape),
        ("phrases\\line01.wav", VoicebankIssueCode::InvalidPath),
        ("phrases//line01.wav", VoicebankIssueCode::InvalidPath),
    ];
    for (bad_path, expected_code) in cases {
        let mut bad_manifest = manifest4.clone();
        bad_manifest.phrases[0].wav_rel_path = bad_path.into();
        bad_manifest.phrases[0].marks_rel_path = "phrases/line01.marks.json".into();
        let manifest_path4 = dir4.path().join("voicebank.json");
        fs::write(
            &manifest_path4,
            serde_json::to_vec_pretty(&bad_manifest).unwrap(),
        )
        .unwrap();
        let report4 = validate_library(&manifest_path4);
        assert!(
            report4.issues.iter().any(|issue| {
                issue.code == expected_code
                    && issue.file == "voicebank.json"
                    && issue.field_path == "phrases[0].wav_rel_path"
            }),
            "case {bad_path}: {:?}",
            report4.issues
        );
    }
    let mut mismatch_manifest = manifest4.clone();
    mismatch_manifest.phrases[0].marks_rel_path = "phrases/other.marks.json".into();
    let manifest_path4 = dir4.path().join("voicebank.json");
    fs::write(
        &manifest_path4,
        serde_json::to_vec_pretty(&mismatch_manifest).unwrap(),
    )
    .unwrap();
    let report4 = validate_library(&manifest_path4);
    assert!(report4.issues.iter().any(|issue| {
        issue.code == VoicebankIssueCode::MarksPathMismatch
            || (issue.code == VoicebankIssueCode::FileNotFound)
    }));
    // restore a valid manifest; then test a symlink escape (if creation is permitted)
    write_manifest_and_marks(dir4.path(), &manifest4, &sample_marks(&hash4));
    let outside = dir4
        .path()
        .parent()
        .unwrap()
        .join(format!("hfs_vb_outside_{}.wav", std::process::id()));
    write_wav(&outside, 44_100, 1, 100);
    let link = dir4.path().join("phrases/link.wav");
    let symlink_ok = {
        #[cfg(windows)]
        {
            std::os::windows::fs::symlink_file(&outside, &link).is_ok()
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, &link).is_ok()
        }
    };
    if symlink_ok {
        let mut link_manifest = manifest4.clone();
        link_manifest.phrases[0].wav_rel_path = "phrases/link.wav".into();
        link_manifest.phrases[0].marks_rel_path = "phrases/link.marks.json".into();
        let mut link_marks = sample_marks(&hash4);
        link_marks.wav_rel_path = "phrases/link.wav".into();
        write_manifest_and_marks(dir4.path(), &link_manifest, &link_marks);
        let report_link = validate_library(&dir4.path().join("voicebank.json"));
        assert!(
            report_link
                .issues
                .iter()
                .any(|issue| issue.code == VoicebankIssueCode::SymlinkNotAllowed),
            "{:?}",
            report_link.issues
        );
    }
    let _ = fs::remove_file(&outside);
}

#[test]
fn in_memory_marks_semantics_report_all_layer_problems() {
    let mut marks = sample_marks(&"a".repeat(64));
    // phones: overlap, confidence, duplicate id
    marks.phones[1].start_sec = 0.10;
    marks.phones[0].confidence = Some(1.5);
    marks.phones[2].id = "p1".into();
    // syllables: unknown/duplicate/out-of-order refs, anchor, stable regions, pitch, duplicate id, f0
    marks.syllables[0].phone_ids = vec!["p1".into(), "p999".into(), "p1".into()];
    marks.syllables[0].vowel_onset_sec = Some(0.90);
    marks.syllables[0].stable_vowel_regions_sec = vec![[0.13, 0.20], [0.18, 0.25], [0.30, 0.49]];
    marks.syllables[0].f0_median_midi = Some(f32::NAN);
    // transitions: boundary, kind semantics, adjacency, unknown refs, dup id
    marks.transitions[0].boundary_sec = 0.70;
    marks.transitions.push(TransitionSegment {
        id: "tr2".into(),
        reading: "an".into(),
        kind: TransitionKind::IntraSyllableVc,
        from_syllable_id: "s1".into(),
        to_syllable_id: Some("s2".into()),
        start_sec: 0.10,
        boundary_sec: 0.20,
        end_sec: 0.30,
        review_state: ReviewState::AutoDraft,
        provenance: MarkProvenance::Auto,
    });
    marks.transitions.push(TransitionSegment {
        id: "tr3".into(),
        reading: "ta".into(),
        kind: TransitionKind::Vv,
        from_syllable_id: "s2".into(),
        to_syllable_id: Some("s1".into()),
        start_sec: 0.10,
        boundary_sec: 0.20,
        end_sec: 0.30,
        review_state: ReviewState::AutoDraft,
        provenance: MarkProvenance::Auto,
    });
    marks.transitions.push(TransitionSegment {
        id: "tr1".into(),
        reading: "??".into(),
        kind: TransitionKind::CrossSyllableVc,
        from_syllable_id: "nope".into(),
        to_syllable_id: None,
        start_sec: 0.10,
        boundary_sec: 0.20,
        end_sec: 0.30,
        review_state: ReviewState::AutoDraft,
        provenance: MarkProvenance::Auto,
    });
    // tags: unknown syllable scope, out-of-range span
    marks.tags.push(ScopedTag {
        tag: "x".into(),
        scope: TagScope::Syllable {
            syllable_id: "missing".into(),
        },
        provenance: MarkProvenance::Auto,
    });
    marks.tags.push(ScopedTag {
        tag: "y".into(),
        scope: TagScope::Span {
            start_sec: 0.9,
            end_sec: 1.1,
        },
        provenance: MarkProvenance::Auto,
    });
    // phrase-level schema/contract issues
    marks.schema_version = 2;
    marks.language = " ".into();

    let issues = marks.collect_issues("test.marks.json");
    let codes: Vec<VoicebankIssueCode> = issues.iter().map(|i| i.code).collect();
    for expected in [
        VoicebankIssueCode::UnsupportedSchemaVersion,
        VoicebankIssueCode::EmptyField,
        VoicebankIssueCode::PhoneOverlap,
        VoicebankIssueCode::ConfidenceOutOfRange,
        VoicebankIssueCode::DuplicateLayerId,
        VoicebankIssueCode::DuplicatePhoneReference,
        VoicebankIssueCode::InvalidPhoneReference,
        VoicebankIssueCode::AnchorNotInNucleus,
        VoicebankIssueCode::StableRegionOverlap,
        VoicebankIssueCode::StableRegionNotInNucleus,
        VoicebankIssueCode::InvalidPitch,
        VoicebankIssueCode::TransitionBoundaryOutOfRange,
        VoicebankIssueCode::TransitionKindMismatch,
        VoicebankIssueCode::TransitionNotAdjacent,
        VoicebankIssueCode::InvalidTransitionReference,
        VoicebankIssueCode::InvalidTagScope,
        VoicebankIssueCode::InvalidSpan,
    ] {
        assert!(
            codes.contains(&expected),
            "missing {expected:?} in {codes:?}"
        );
    }
    assert!(issues
        .iter()
        .all(|i| i.file == "test.marks.json" && i.phrase_id.as_deref() == Some("line01")));
    assert!(issues.iter().any(|i| i.field_path.starts_with("phones[1]")));
    assert!(issues
        .iter()
        .any(|i| i.field_path == "syllables[0].vowel_onset_sec"));
    assert!(issues
        .iter()
        .any(|i| i.field_path == "syllables[0].stable_vowel_regions_sec[1]"));
    assert!(issues
        .iter()
        .any(|i| i.field_path == "tags[1].scope.syllable_id"));
    assert!(issues.iter().any(|i| i.field_path == "tags[2].scope"));
    assert!(marks.validate().is_err());

    // Manifest-level structural checks in one pass too.
    let mut manifest = sample_manifest(&"a".repeat(64), 1.0);
    manifest.schema_version = 9;
    manifest.library_id = " ".into();
    manifest.phrases.push(manifest.phrases[0].clone());
    manifest.phrases[0].content_sha256 = "xyz".into();
    manifest.phrases[0].duration_sec = f64::NAN;
    let manifest_issues = manifest.collect_issues("voicebank.json");
    let manifest_codes: Vec<VoicebankIssueCode> = manifest_issues.iter().map(|i| i.code).collect();
    for expected in [
        VoicebankIssueCode::UnsupportedSchemaVersion,
        VoicebankIssueCode::EmptyField,
        VoicebankIssueCode::DuplicatePhraseId,
        VoicebankIssueCode::InvalidHashFormat,
        VoicebankIssueCode::TimeNotFinite,
    ] {
        assert!(
            manifest_codes.contains(&expected),
            "missing {expected:?} in {manifest_codes:?}"
        );
    }
    assert!(manifest.validate().is_err());
}

#[test]
fn review_permissions_merge_review_queue_and_atomic_publish() {
    let dir = TempDir::new("review");
    let (manifest_path, _hash, _manifest, original_marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let initial_revision = library.library_revision.clone();

    // Agent cannot write confirmed (phrase or object) and keeps provenance auto.
    assert_eq!(
        set_phrase_review_state(&original_marks, ReviewState::Confirmed, ReviewActor::Agent)
            .unwrap_err()
            .code,
        VoicebankErrorCode::ReviewRequired
    );
    assert_eq!(
        set_syllable_review_state(
            &original_marks,
            "s1",
            ReviewState::Confirmed,
            ReviewActor::Agent
        )
        .unwrap_err()
        .code,
        VoicebankErrorCode::ReviewRequired
    );
    let mut agent_manual_marks = original_marks.clone();
    agent_manual_marks.syllables[0].vowel_onset_sec = Some(0.13);
    agent_manual_marks.syllables[0].provenance = MarkProvenance::Manual;
    agent_manual_marks.syllables[0].review_state = ReviewState::Confirmed;
    let err = apply_marks_patch(
        &original_marks,
        &MarksPatch {
            syllables: Some(agent_manual_marks.syllables.clone()),
            ..Default::default()
        },
        ReviewActor::Agent,
    )
    .unwrap_err();
    assert_eq!(err.code, VoicebankErrorCode::ReviewRequired);
    assert!(err
        .issues
        .iter()
        .any(|issue| issue.code == VoicebankIssueCode::ConfirmedRequiresProducer));

    // Agent edits an auto-draft object: behavior kept, provenance forced auto.
    let mut agent_patch_marks = original_marks.syllables.clone();
    agent_patch_marks[0].vowel_onset_sec = Some(0.13);
    agent_patch_marks[0].provenance = MarkProvenance::Manual;
    let outcome = apply_marks_patch(
        &original_marks,
        &MarksPatch {
            syllables: Some(agent_patch_marks),
            ..Default::default()
        },
        ReviewActor::Agent,
    )
    .unwrap();
    assert!(outcome.changed);
    assert_eq!(outcome.marks.syllables[0].vowel_onset_sec, Some(0.13));
    assert_eq!(outcome.marks.syllables[0].provenance, MarkProvenance::Auto);
    assert_eq!(
        outcome.marks.syllables[0].review_state,
        ReviewState::AutoDraft
    );
    assert!(outcome.preserved.is_empty());

    // Producer confirms phrase + objects.
    let mut confirmed_syllables = original_marks.syllables.clone();
    for syllable in &mut confirmed_syllables {
        syllable.review_state = ReviewState::Confirmed;
    }
    let mut confirmed_transitions = original_marks.transitions.clone();
    for transition in &mut confirmed_transitions {
        transition.review_state = ReviewState::Confirmed;
    }
    let confirm_patch = MarksPatch {
        review_state: Some(ReviewState::Confirmed),
        syllables: Some(confirmed_syllables.clone()),
        transitions: Some(confirmed_transitions.clone()),
        ..Default::default()
    };
    let confirm_outcome =
        apply_marks_patch(&original_marks, &confirm_patch, ReviewActor::Producer).unwrap();
    assert_eq!(confirm_outcome.marks.review_state, ReviewState::Confirmed);
    assert!(confirm_outcome
        .marks
        .syllables
        .iter()
        .all(|s| s.review_state == ReviewState::Confirmed));

    let publish_confirm = publish_review_update(
        &manifest_path,
        &ReviewPublishRequest {
            expected_library_revision: initial_revision.clone(),
            phrase_id: "line01".into(),
            actor: ReviewActor::Producer,
            patch: confirm_patch.clone(),
            source: None,
            audit: vec![],
        },
    )
    .unwrap();
    assert!(publish_confirm.changed);
    assert_eq!(publish_confirm.previous_library_revision, initial_revision);
    assert_ne!(publish_confirm.library_revision, initial_revision);
    assert_eq!(publish_confirm.written_files.len(), 3);
    assert_eq!(
        publish_confirm.audit[0].origin.as_deref(),
        Some(AUDIT_ORIGIN_PRODUCER_UI)
    );
    let reloaded = load_library(&manifest_path).unwrap();
    assert_eq!(reloaded.library_revision, publish_confirm.library_revision);
    let selectable = reloaded
        .query(&LibraryQuery {
            reading: Some("ka".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(selectable.total, 1);
    assert_eq!(
        selectable.candidates[0].effective_review_state,
        ReviewState::Confirmed
    );

    // Agent patch against human-confirmed objects preserves them entirely.
    let mut tampered = reloaded.phrase("line01").unwrap().marks.syllables.clone();
    tampered[0].vowel_onset_sec = Some(0.14);
    tampered[0].provenance = MarkProvenance::Auto;
    let preserved_outcome = apply_marks_patch(
        &reloaded.phrase("line01").unwrap().marks,
        &MarksPatch {
            syllables: Some(tampered),
            ..Default::default()
        },
        ReviewActor::Agent,
    )
    .unwrap();
    assert_eq!(
        preserved_outcome.marks.syllables[0].vowel_onset_sec,
        Some(0.12)
    );
    assert!(preserved_outcome
        .preserved
        .iter()
        .any(|item| item.layer == "syllables" && item.object_id.as_deref() == Some("s1")));
    assert!(!preserved_outcome.changed);

    // Agent omitting confirmed objects cannot delete them.
    let omit_outcome = apply_marks_patch(
        &reloaded.phrase("line01").unwrap().marks,
        &MarksPatch {
            syllables: Some(Vec::new()),
            ..Default::default()
        },
        ReviewActor::Agent,
    )
    .unwrap();
    assert_eq!(omit_outcome.marks.syllables.len(), 2);
    assert_eq!(omit_outcome.preserved.len(), 2);

    // Producer disables s2 -> ta and associated transition "at" disappear, ka stays.
    let disabled = reloaded.phrase("line01").unwrap().marks.clone();
    let disable_outcome = disable_syllable(&disabled, "s2", ReviewActor::Producer).unwrap();
    let disable_patch = MarksPatch {
        syllables: Some(disable_outcome.marks.syllables.clone()),
        ..Default::default()
    };
    let publish_disable = publish_review_update(
        &manifest_path,
        &ReviewPublishRequest {
            expected_library_revision: reloaded.library_revision.clone(),
            phrase_id: "line01".into(),
            actor: ReviewActor::Producer,
            patch: disable_patch,
            source: None,
            audit: vec![],
        },
    )
    .unwrap();
    assert_eq!(publish_disable.library_revision.len(), 4 + 64);
    let after_disable = load_library(&manifest_path).unwrap();
    let ka = after_disable
        .query(&LibraryQuery {
            reading: Some("ka".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(ka.total, 1);
    let ta = after_disable
        .query(&LibraryQuery {
            reading: Some("ta".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(ta.total, 0);
    let at = after_disable
        .query(&LibraryQuery {
            reading: Some("at".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(at.total, 0);
    assert_eq!(at.excluded_by_review.disabled, 1);

    // Review queue contains s2 (needs_review? now disabled; pending_only omits)
    // and, on a fresh needs_review bank, lists the object.
    let queue_page = after_disable.review_queue(&ReviewQueueQuery::default());
    assert_eq!(queue_page.total, 0);
    let all_page = after_disable.review_queue(&ReviewQueueQuery {
        pending_only: false,
        limit: Some(2),
        offset: 0,
    });
    assert_eq!(all_page.items.len(), 2);
    assert_eq!(all_page.total, 4);

    // Revision conflict leaves files untouched and creates no temp files.
    let before_conflict = fs::read(&manifest_path).unwrap();
    let before_audit = fs::read(dir.path().join("review/audit.jsonl")).ok();
    let err = publish_review_update(
        &manifest_path,
        &ReviewPublishRequest::new(
            "wrong-revision",
            "line01",
            ReviewActor::Producer,
            MarksPatch::default(),
        ),
    )
    .unwrap_err();
    assert_eq!(err.code, VoicebankErrorCode::RevisionConflict);
    assert_eq!(
        err.details.as_ref().unwrap()["current_library_revision"],
        after_disable.library_revision
    );
    assert_eq!(fs::read(&manifest_path).unwrap(), before_conflict);
    assert_eq!(
        fs::read(dir.path().join("review/audit.jsonl")).ok(),
        before_audit
    );

    // Agent update requires an audit record.
    let err = publish_review_update(
        &manifest_path,
        &ReviewPublishRequest {
            expected_library_revision: after_disable.library_revision.clone(),
            phrase_id: "line01".into(),
            actor: ReviewActor::Agent,
            patch: MarksPatch {
                review_state: Some(ReviewState::AutoDraft),
                ..Default::default()
            },
            source: None,
            audit: vec![],
        },
    )
    .unwrap_err();
    assert_eq!(err.code, VoicebankErrorCode::ReviewRequired);
    assert!(err
        .issues
        .iter()
        .any(|issue| issue.code == VoicebankIssueCode::AuditRequired));

    // Agent update with audit + source publishes atomically and keeps auto.
    let mut new_syllables = after_disable
        .phrase("line01")
        .unwrap()
        .marks
        .syllables
        .clone();
    new_syllables[0].vowel_onset_sec = Some(0.13);
    let agent_request = ReviewPublishRequest {
        expected_library_revision: after_disable.library_revision.clone(),
        phrase_id: "line01".into(),
        actor: ReviewActor::Agent,
        patch: MarksPatch {
            syllables: Some(new_syllables),
            ..Default::default()
        },
        source: Some(json!({
            "source_sha256": "b".repeat(64),
            "source_sample_rate": 44100,
            "source_channels": 1,
            "start_sample": 0,
            "end_sample": 44100,
        })),
        audit: vec![ReviewAuditRecord {
            origin: None,
            wav_sha256: None,
            marks_sha256: None,
            phrase_id: "line01".into(),
            object_id: "s1".into(),
            time_window_sec: Some([0.05, 0.48]),
            method: None,
            heard_issue: Some("vowel onset slightly late".into()),
            change: None,
            remaining_doubt: Some("check tail".into()),
            source_version: None,
            result: Some("adjusted".into()),
            actor: None,
            recorded_at_unix_ms: None,
        }],
    };
    let publish_agent = publish_review_update(&manifest_path, &agent_request).unwrap();
    // s1 was confirmed above, so the Agent patch preserves its boundary and
    // only the audit/source records are published.
    assert!(!publish_agent.changed);
    assert_eq!(publish_agent.marks.syllables[0].vowel_onset_sec, Some(0.12));
    assert_eq!(
        publish_agent.marks.syllables[0].provenance,
        MarkProvenance::Auto
    );
    assert!(publish_agent
        .preserved
        .iter()
        .any(|item| item.layer == "syllables" && item.object_id.as_deref() == Some("s1")));
    assert!(publish_agent
        .written_files
        .contains(&"review/audit.jsonl".to_owned()));
    assert!(publish_agent
        .written_files
        .contains(&"review/sources.json".to_owned()));
    assert!(!publish_agent
        .written_files
        .contains(&"phrases/line01.marks.json".to_owned()));
    assert!(!publish_agent
        .written_files
        .contains(&"voicebank.json".to_owned()));
    let audit = read_review_audit(&manifest_path).unwrap();
    // Earlier Producer saves also recorded trusted audits; the newest record is
    // the Agent's self-report.
    let last = audit.last().expect("agent audit record");
    assert_eq!(last.actor, Some(ReviewActor::Agent));
    assert_eq!(last.origin.as_deref(), Some(AUDIT_ORIGIN_AGENT_SELF_REPORT));
    assert_eq!(
        last.source_version.as_deref(),
        Some(after_disable.library_revision.as_str())
    );
    assert_eq!(last.method.as_deref(), Some("agent_listen_review"));
    assert_eq!(last.change.as_deref(), Some("no mark changes"));
    assert!(last.recorded_at_unix_ms.is_some());
    let sources = read_review_sources(&manifest_path).unwrap();
    assert_eq!(sources.len(), 1);
    assert_eq!(sources[0]["phrase_id"], "line01");
    assert_eq!(sources[0]["source_channels"], 1);
    let final_library = load_library(&manifest_path).unwrap();
    assert!(validate_library(&manifest_path).ok);
    assert_eq!(
        final_library.library_revision,
        publish_agent.library_revision
    );
    assert_eq!(
        final_library.library_revision,
        after_disable.library_revision
    );
    assert_eq!(
        final_library.phrase("line01").unwrap().marks.phrase_id,
        "line01"
    );
    // No temp files left behind.
    for directory in [
        dir.path().to_path_buf(),
        dir.path().join("review"),
        dir.path().join("phrases"),
    ] {
        if directory.exists() {
            for entry in fs::read_dir(&directory).unwrap() {
                let name = entry.unwrap().file_name().to_string_lossy().to_string();
                assert!(!name.ends_with(".tmp"), "leftover temp file {name}");
            }
        }
    }
}

#[test]
fn agent_publish_on_auto_draft_writes_audit_source_and_new_revision() {
    let dir = TempDir::new("agent_publish");
    let (manifest_path, hash, _manifest, original_marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let initial_revision = library.library_revision.clone();
    let mut new_syllables = original_marks.syllables.clone();
    new_syllables[0].vowel_onset_sec = Some(0.13);
    let request = ReviewPublishRequest {
        expected_library_revision: initial_revision.clone(),
        phrase_id: "line01".into(),
        actor: ReviewActor::Agent,
        patch: MarksPatch {
            syllables: Some(new_syllables),
            ..Default::default()
        },
        source: Some(json!({
            "source_sha256": "c".repeat(64),
            "source_sample_rate": 44100,
            "source_channels": 1,
            "start_sample": 0,
            "end_sample": 44100,
        })),
        audit: vec![ReviewAuditRecord::new("line01", "s1")],
    };
    let outcome = publish_review_update(&manifest_path, &request).unwrap();
    assert!(outcome.changed);
    assert_eq!(outcome.previous_library_revision, initial_revision);
    assert_ne!(outcome.library_revision, initial_revision);
    assert_eq!(outcome.marks.syllables[0].vowel_onset_sec, Some(0.13));
    assert_eq!(outcome.marks.syllables[0].provenance, MarkProvenance::Auto);
    assert_eq!(
        outcome.marks.syllables[0].review_state,
        ReviewState::AutoDraft
    );
    assert!(outcome.written_files.contains(&"voicebank.json".to_owned()));
    assert!(outcome
        .written_files
        .contains(&"phrases/line01.marks.json".to_owned()));
    assert!(outcome
        .written_files
        .contains(&"review/audit.jsonl".to_owned()));
    assert!(outcome
        .written_files
        .contains(&"review/sources.json".to_owned()));
    let audit = read_review_audit(&manifest_path).unwrap();
    assert_eq!(audit.len(), 1);
    assert_eq!(audit[0].actor, Some(ReviewActor::Agent));
    assert_eq!(
        audit[0].origin.as_deref(),
        Some(AUDIT_ORIGIN_AGENT_SELF_REPORT)
    );
    assert_eq!(
        audit[0].source_version.as_deref(),
        Some(initial_revision.as_str())
    );
    assert_eq!(
        audit[0].change.as_deref(),
        Some("changed fields: syllables")
    );
    assert_eq!(audit[0].method.as_deref(), Some("agent_listen_review"));
    assert!(audit[0].recorded_at_unix_ms.is_some());
    let sources = read_review_sources(&manifest_path).unwrap();
    assert_eq!(sources.len(), 1);
    assert_eq!(sources[0]["phrase_id"], "line01");
    assert_eq!(sources[0]["source_channels"], 1);
    let reloaded = load_library(&manifest_path).unwrap();
    assert!(validate_library(&manifest_path).ok);
    assert_eq!(reloaded.library_revision, outcome.library_revision);
    assert_eq!(
        reloaded.phrase("line01").unwrap().entry.content_sha256,
        hash
    );
    assert_eq!(
        reloaded.phrase("line01").unwrap().marks.syllables[0].vowel_onset_sec,
        Some(0.13)
    );
    // stale expected revision now conflicts and touches nothing
    let before = fs::read(&manifest_path).unwrap();
    let err = publish_review_update(&manifest_path, &request).unwrap_err();
    assert_eq!(err.code, VoicebankErrorCode::RevisionConflict);
    assert_eq!(fs::read(&manifest_path).unwrap(), before);
}

#[test]
fn atomic_publish_cleanup_on_failure_and_path_escape() {
    let dir = TempDir::new("atomic");
    // A file blocking a path component rejects the whole batch before any write.
    fs::write(dir.path().join("blocker"), b"keep").unwrap();
    let err = atomic_publish_files(
        dir.path(),
        &[
            LibraryFileUpdate {
                rel_path: "nested/ok.txt".into(),
                bytes: b"x".to_vec(),
            },
            LibraryFileUpdate {
                rel_path: "blocker/child.txt".into(),
                bytes: b"y".to_vec(),
            },
        ],
    )
    .unwrap_err();
    assert_eq!(err.code, VoicebankErrorCode::IoError);
    assert!(!dir.path().join("nested").exists());
    assert_eq!(fs::read(dir.path().join("blocker")).unwrap(), b"keep");

    // Path escapes and duplicates are rejected without writing.
    for rel in ["../escape.txt", "/abs.txt", "a/../../b.txt"] {
        let err = atomic_publish_files(
            dir.path(),
            &[LibraryFileUpdate {
                rel_path: rel.into(),
                bytes: b"bad".to_vec(),
            }],
        )
        .unwrap_err();
        assert_eq!(err.code, VoicebankErrorCode::VoicebankSchemaInvalid);
    }
    let err = atomic_publish_files(
        dir.path(),
        &[
            LibraryFileUpdate {
                rel_path: "dup.txt".into(),
                bytes: b"a".to_vec(),
            },
            LibraryFileUpdate {
                rel_path: "dup.txt".into(),
                bytes: b"b".to_vec(),
            },
        ],
    )
    .unwrap_err();
    assert_eq!(err.code, VoicebankErrorCode::InvalidArgument);

    // Failure while staging the second file cleans up staged temps and newly
    // created directories, leaving the first target untouched.
    let too_long = format!("{}{}", "z".repeat(300), ".txt");
    let long_rel = format!("newdir/{too_long}");
    let err = atomic_publish_files(
        dir.path(),
        &[
            LibraryFileUpdate {
                rel_path: "newdir/first.txt".into(),
                bytes: b"data".to_vec(),
            },
            LibraryFileUpdate {
                rel_path: long_rel,
                bytes: b"data2".to_vec(),
            },
        ],
    )
    .unwrap_err();
    assert_eq!(err.code, VoicebankErrorCode::IoError);
    assert!(!dir.path().join("newdir").exists());
    for entry in fs::read_dir(dir.path()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().to_string();
        assert!(!name.ends_with(".tmp"), "leftover temp {name}");
    }

    // Successful multi-file publish removes temp files and writes all files.
    let written = atomic_publish_files(
        dir.path(),
        &[
            LibraryFileUpdate {
                rel_path: "review/audit.jsonl".into(),
                bytes: b"{}\n".to_vec(),
            },
            LibraryFileUpdate {
                rel_path: "top.txt".into(),
                bytes: b"ok".to_vec(),
            },
        ],
    )
    .unwrap();
    assert_eq!(written.len(), 2);
    assert_eq!(fs::read(dir.path().join("top.txt")).unwrap(), b"ok");
    assert_eq!(
        fs::read(dir.path().join("review/audit.jsonl")).unwrap(),
        b"{}\n"
    );
    for directory in [dir.path().to_path_buf(), dir.path().join("review")] {
        for entry in fs::read_dir(&directory).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.ends_with(".tmp"), "leftover temp {name}");
        }
    }
}

#[test]
fn auto_draft_merge_preserves_human_items_and_reports_migration() {
    let hash = "a".repeat(64);
    let mut old = sample_marks(&hash);
    old.syllables[0].vowel_onset_sec = Some(0.135);
    old.syllables[0].provenance = MarkProvenance::Manual;
    old.syllables[0].review_state = ReviewState::Confirmed;
    old.syllables[1].review_state = ReviewState::NeedsReview;
    old.transitions[0].review_state = ReviewState::Disabled;
    old.tags[0].provenance = MarkProvenance::Manual;
    old.phones[0].provenance = MarkProvenance::Manual;
    old.lyric = Some("ka ta".into());

    let mut fresh = sample_marks(&hash);
    fresh.syllables[0].vowel_onset_sec = Some(0.11);
    fresh.syllables[1].f0_median_midi = Some(65.25);
    fresh.tags.clear();
    let outcome = old.merge_auto_draft_report(fresh);
    assert_eq!(outcome.merged.syllables[0].vowel_onset_sec, Some(0.135));
    assert_eq!(
        outcome.merged.syllables[0].provenance,
        MarkProvenance::Manual
    );
    assert_eq!(
        outcome.merged.syllables[0].review_state,
        ReviewState::Confirmed
    );
    assert_eq!(outcome.merged.syllables[1].f0_median_midi, Some(65.25));
    // review_state merge keeps the stricter NeedsReview state
    assert_eq!(
        outcome.merged.syllables[1].review_state,
        ReviewState::NeedsReview
    );
    assert_eq!(
        outcome.merged.transitions[0].review_state,
        ReviewState::Disabled
    );
    assert_eq!(outcome.merged.phones[0].provenance, MarkProvenance::Manual);
    assert_eq!(outcome.merged.tags.len(), 1);
    assert_eq!(outcome.merged.tags[0].tag, "soft");
    assert_eq!(outcome.merged.tags[0].provenance, MarkProvenance::Manual);
    assert_eq!(outcome.merged.lyric.as_deref(), Some("ka ta"));
    assert!(outcome.preserved_previous.is_none());
    assert!(outcome.unapplied_fresh_auto.is_none());
    assert!(!outcome.diff.hash_changed);
    assert_eq!(outcome.diff.preserved_manual_phones, vec!["p1"]);
    assert_eq!(outcome.diff.preserved_manual_syllables, vec!["s1"]);
    assert_eq!(outcome.diff.preserved_locked_syllables, vec!["s1"]);
    assert_eq!(outcome.diff.preserved_locked_transitions, vec!["tr1"]);
    assert_eq!(outcome.diff.preserved_manual_tag_count, 1);
    outcome
        .merged
        .validate()
        .expect("merged marks remain valid");

    // Hash change preserves old version and reports manual items to migrate.
    let mut fresh_hash = sample_marks(&"b".repeat(64));
    fresh_hash.syllables[0].start_sec = 0.055;
    let hash_outcome = old.merge_auto_draft_report(fresh_hash.clone());
    assert!(hash_outcome.diff.hash_changed);
    assert_eq!(hash_outcome.merged.content_sha256, hash);
    assert_eq!(
        hash_outcome
            .preserved_previous
            .as_ref()
            .unwrap()
            .content_sha256,
        hash
    );
    assert_eq!(
        hash_outcome
            .unapplied_fresh_auto
            .as_ref()
            .unwrap()
            .content_sha256,
        fresh_hash.content_sha256
    );
    assert!(hash_outcome
        .diff
        .manual_items_requiring_migration
        .iter()
        .any(|item| item.layer == "syllables" && item.id == "s1"));
    assert!(hash_outcome
        .diff
        .manual_items_requiring_migration
        .iter()
        .any(|item| item.layer == "transitions" && item.id == "tr1"));

    // Phrase human lock refuses auto overwrite but exposes fresh draft.
    let mut locked = sample_marks(&hash);
    locked.review_state = ReviewState::Confirmed;
    let locked_outcome = locked.merge_auto_draft_report(sample_marks(&hash));
    assert_eq!(locked_outcome.merged.review_state, ReviewState::Confirmed);
    assert!(locked_outcome.preserved_previous.is_some());
    assert!(locked_outcome.unapplied_fresh_auto.is_some());
    assert!(locked_outcome
        .diff
        .manual_items_requiring_migration
        .iter()
        .any(|item| item.layer == "phrase"));

    // Disappearing IDs preserve the previous version and report migration.
    let mut fresh_missing = sample_marks(&hash);
    fresh_missing.syllables.retain(|s| s.id != "s1");
    fresh_missing.transitions.clear();
    fresh_missing.phones.retain(|p| p.id != "p1");
    let missing_outcome = old.merge_auto_draft_report(fresh_missing);
    assert!(missing_outcome.preserved_previous.is_some());
    assert!(missing_outcome
        .diff
        .removed_syllables
        .contains(&"s1".to_owned()));
    assert!(missing_outcome
        .diff
        .removed_transitions
        .contains(&"tr1".to_owned()));
    assert!(missing_outcome
        .diff
        .removed_phones
        .contains(&"p1".to_owned()));
    assert!(missing_outcome
        .diff
        .manual_items_requiring_migration
        .iter()
        .any(|item| item.layer == "syllables" && item.id == "s1"));
    assert!(missing_outcome
        .diff
        .manual_items_requiring_migration
        .iter()
        .any(|item| item.layer == "transitions" && item.id == "tr1"));
    assert!(missing_outcome
        .diff
        .manual_items_requiring_migration
        .iter()
        .any(|item| item.layer == "tags"));

    // Legacy single-note draft is a valid one-syllable needs_review phrase.
    let draft =
        draft_legacy_single_note_marks("ka", "ka.wav", &hash, 44_100, 0.5, "ja", "ka", None)
            .unwrap();
    assert_eq!(draft.review_state, ReviewState::NeedsReview);
    assert_eq!(draft.syllables.len(), 1);
    assert_eq!(draft.phones.len(), 1);
    assert_eq!(draft.syllables[0].review_state, ReviewState::NeedsReview);
    draft.validate().unwrap();
    assert!(
        draft_legacy_single_note_marks("ka", "ka.wav", &hash, 44_100, 0.5, "ja", " ", None)
            .is_err()
    );
}

fn plan_unit(candidate_id: &str, anchor_sec: f64, end_sec: f64) -> PlanUnitInput {
    PlanUnitInput {
        fragments: None,
        expression: None,
        unit_id: "u1".into(),
        candidate_id: candidate_id.into(),
        lyric: None,
        anchor_sec,
        end_sec,
        stable_vowel_region_sec: None,
        transition: None,
        mode: None,
        previous_vowel: None,
        transition_candidate_id: None,
        fade_sec: Some(0.012),
        fade_in_sec: None,
        fade_out_sec: None,
        seams: None,
        pitch_contour: None,
        normalize: None,
        gain: None,
        target_pitch_midi: None,
        allow_unconfirmed_auto: None,
    }
}

fn plan_input(library: &LoadedLibrary, units: Vec<PlanUnitInput>) -> PlanSyllablesInput {
    PlanSyllablesInput {
        library_id: library.manifest.library_id.clone(),
        library_revision: library.library_revision.clone(),
        root_track_id: "lead".into(),
        expected_revision: Some("proj-rev-1".into()),
        expected_scope: Some(json!({
            "mode": "root_track",
            "root_track_id": "lead",
            "track_revision": "track-rev-1",
            "tempo_revision": "tempo-1"
        })),
        replace: None,
        units,
    }
}

#[test]
fn plan_matches_documented_three_part_example_and_revalidates() {
    let dir = TempDir::new("plan_example");
    let (manifest_path, hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s1_id = make_candidate_id("line01", CandidateKind::Syllable, "s1");
    assert_eq!(s1_id, "line01::syllable::s1");
    let input = plan_input(&library, vec![plan_unit(&s1_id, 2.0, 2.62)]);
    let output = plan_syllables(&library, &input);
    assert!(output.ok, "conflicts: {:?}", output.conflicts);
    assert!(output.conflicts.is_empty());
    assert!(output.plan_id.starts_with("plan-vb1-"));
    assert_eq!(output.library_id, "demo-ja");
    assert_eq!(output.library_revision, library.library_revision);
    assert_eq!(output.root_track_id, "lead");
    assert_eq!(output.expected_revision.as_deref(), Some("proj-rev-1"));
    assert_eq!(output.expected_scope, input.expected_scope);
    assert_eq!(output.media_hashes.get("line01"), Some(&hash));
    let unit = &output.units[0];
    assert!(unit.ok);
    assert_eq!(unit.parts.len(), 3);
    assert_eq!(unit.operation_indices, vec![0, 1, 2, 3, 4, 5]);
    approx(unit.project_start_sec, 1.93);
    approx(unit.project_end_sec, 2.62);
    approx(unit.duration_sec, 0.69);

    let head = &unit.parts[0];
    assert_eq!(head.role, PlanPartRole::Head);
    assert_eq!(head.source_window_sec, [0.05, 0.172]);
    assert_eq!(head.project_window_sec, [1.93, 2.052]);
    approx(head.length_sec, 0.122);
    approx(head.playback_rate, 1.0);
    approx(head.fade_in_sec, 0.0);
    approx(head.fade_out_sec, 0.012);
    approx(head.gain, 1.0);
    assert_eq!(head.name, "ka · head");

    let vowel = &unit.parts[1];
    assert_eq!(vowel.role, PlanPartRole::Vowel);
    approx(vowel.source_start_sec, 0.16);
    approx(vowel.source_end_sec, 0.42);
    approx(vowel.project_start_sec, 2.04);
    approx(vowel.project_end_sec, 2.56);
    approx(vowel.length_sec, 0.52);
    approx(vowel.playback_rate, 0.5);
    approx(vowel.fade_in_sec, 0.012);
    approx(vowel.fade_out_sec, 0.012);

    let tail = &unit.parts[2];
    assert_eq!(tail.role, PlanPartRole::Tail);
    approx(tail.source_start_sec, 0.408);
    approx(tail.source_end_sec, 0.48);
    approx(tail.project_start_sec, 2.548);
    approx(tail.project_end_sec, 2.62);
    approx(tail.length_sec, 0.072);
    approx(tail.playback_rate, 1.0);
    approx(tail.fade_in_sec, 0.012);
    approx(tail.fade_out_sec, 0.0);

    assert_eq!(unit.overlaps.len(), 2);
    for (index, overlap) in unit.overlaps.iter().enumerate() {
        assert_eq!(overlap.left_part_index, index);
        assert_eq!(overlap.right_part_index, index + 1);
        approx(overlap.project_overlap_sec, 0.012);
        approx(overlap.source_overlap_sec, 0.012);
        approx(overlap.fade_out_sec, 0.012);
        approx(overlap.fade_in_sec, 0.012);
    }

    assert_eq!(output.operations.len(), 6);
    match &output.operations[0] {
        PlanOperation::ImportClip {
            client_id,
            track_id,
            start_sec,
            source_start_sec,
            length_sec,
            playback_rate,
            media_rel_path,
            content_sha256,
            ..
        } => {
            assert_eq!(client_id, "vb_u0_0_head");
            assert_eq!(track_id, "lead");
            approx(*start_sec, 1.93);
            approx(*source_start_sec, 0.05);
            approx(*length_sec, 0.122);
            approx(*playback_rate, 1.0);
            assert_eq!(media_rel_path, "phrases/line01.wav");
            assert_eq!(content_sha256, &hash);
        }
        other => panic!("unexpected op {other:?}"),
    }
    match &output.operations[1] {
        PlanOperation::PatchClip { clip_id, patch, .. } => {
            assert_eq!(clip_id, "vb_u0_0_head");
            assert_eq!(patch.name, "ka · head");
            approx(patch.fade_out_sec, 0.012);
            assert_eq!(patch.auto_fade_in_sec, 0.0);
            assert_eq!(patch.auto_fade_out_sec, 0.0);
        }
        other => panic!("unexpected op {other:?}"),
    }
    match &output.operations[2] {
        PlanOperation::ImportClip {
            client_id,
            playback_rate,
            length_sec,
            ..
        } => {
            assert_eq!(client_id, "vb_u0_1_vowel");
            approx(*playback_rate, 0.5);
            approx(*length_sec, 0.52);
        }
        other => panic!("unexpected op {other:?}"),
    }

    let edit_ops = output.edit_operations();
    assert_eq!(edit_ops.len(), 6);
    match &edit_ops[0] {
        crate::contract::Operation::ImportClip {
            client_id,
            playback_rate,
            length_sec,
            source_start_sec,
            ..
        } => {
            assert_eq!(client_id, "vb_u0_0_head");
            approx(length_sec.unwrap(), 0.122);
            approx(source_start_sec.unwrap(), 0.05);
            approx(playback_rate.unwrap() as f64, 1.0);
        }
        other => panic!("unexpected edit op {other:?}"),
    }
    match &edit_ops[1] {
        crate::contract::Operation::PatchClip { clip_id, patch } => {
            assert_eq!(clip_id, "vb_u0_0_head");
            assert!(patch.fade_out_sec.is_some());
            assert_eq!(patch.auto_fade_out_sec, Some(0.0));
        }
        other => panic!("unexpected edit op {other:?}"),
    }

    let scope = input.expected_scope.clone().unwrap();
    revalidate_plan_for_apply(&library, &output, Some("proj-rev-1"), Some(&scope)).unwrap();
    assert_eq!(
        revalidate_plan_for_apply(&library, &output, Some("proj-rev-2"), Some(&scope))
            .unwrap_err()
            .code,
        VoicebankErrorCode::PlanStale
    );
    assert_eq!(
        revalidate_plan_for_apply(
            &library,
            &output,
            Some("proj-rev-1"),
            Some(&json!({"mode":"other"}))
        )
        .unwrap_err()
        .code,
        VoicebankErrorCode::PlanStale
    );
    assert_eq!(
        revalidate_plan_for_apply(&library, &output, None, None)
            .unwrap_err()
            .code,
        VoicebankErrorCode::PlanStale
    );
    let mut tampered_ops = output.clone();
    if let PlanOperation::ImportClip { start_sec, .. } = &mut tampered_ops.operations[0] {
        *start_sec += 0.01;
    }
    assert_eq!(
        revalidate_plan_for_apply(&library, &tampered_ops, Some("proj-rev-1"), Some(&scope))
            .unwrap_err()
            .code,
        VoicebankErrorCode::PlanStale
    );
    let mut tampered_rev = output.clone();
    tampered_rev.library_revision = "wrong".into();
    assert_eq!(
        revalidate_plan_for_apply(&library, &tampered_rev, Some("proj-rev-1"), Some(&scope))
            .unwrap_err()
            .code,
        VoicebankErrorCode::PlanStale
    );
    let mut tampered_plan_id = output.clone();
    tampered_plan_id.plan_id = "plan-vb1-wrong".into();
    assert_eq!(
        revalidate_plan_for_apply(
            &library,
            &tampered_plan_id,
            Some("proj-rev-1"),
            Some(&scope)
        )
        .unwrap_err()
        .code,
        VoicebankErrorCode::PlanStale
    );

    // Deterministic plan IDs / operations for the same input.
    let again = plan_syllables(&library, &input);
    assert_eq!(again.plan_id, output.plan_id);
    assert_eq!(again.operations, output.operations);

    // Whole-speed plan when target matches natural vowel span.
    let whole = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&s1_id, 2.0, 2.36)]),
    );
    assert!(whole.ok);
    assert_eq!(whole.units[0].parts.len(), 1);
    assert_eq!(whole.units[0].parts[0].role, PlanPartRole::Whole);
    approx(whole.units[0].parts[0].source_start_sec, 0.05);
    approx(whole.units[0].parts[0].source_end_sec, 0.48);
    approx(whole.units[0].parts[0].project_start_sec, 1.93);
    approx(whole.units[0].parts[0].project_end_sec, 2.36);
    approx(whole.units[0].parts[0].playback_rate, 1.0);
    assert_eq!(whole.operations.len(), 2);

    // Shorter target stretch with original-speed trim alternative.
    let shorter = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&s1_id, 2.0, 2.30)]),
    );
    assert!(shorter.ok);
    approx(shorter.units[0].parts[1].playback_rate, 1.3);
    assert!(shorter.units[0]
        .alternatives
        .iter()
        .any(|a| a.code == "TRIM_TAIL_ORIGINAL_SPEED"));
    let trim = shorter.units[0]
        .alternatives
        .iter()
        .find(|a| a.code == "TRIM_TAIL_ORIGINAL_SPEED")
        .unwrap();
    approx(trim.playback_rate.unwrap(), 1.0);
    let trim_source = trim.source_window_sec.unwrap();
    approx(trim_source[0], 0.05);
    approx(trim_source[1], 0.12 + (2.30 - 2.0));
    let trim_project = trim.project_window_sec.unwrap();
    approx(trim_project[0], 1.93);
    approx(trim_project[1], 2.30);

    // Project-time-zero preroll violation reports unit/op indices + alternatives.
    let preroll = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&s1_id, 0.05, 2.62)]),
    );
    assert!(!preroll.ok);
    let conflict = preroll
        .conflicts
        .iter()
        .find(|c| c.code == "INSUFFICIENT_PREROLL")
        .unwrap();
    assert_eq!(conflict.category, VoicebankErrorCode::InsufficientPreroll);
    assert_eq!(conflict.unit_id.as_deref(), Some("u1"));
    assert_eq!(conflict.unit_index, Some(0));
    assert_eq!(conflict.candidate_index, Some(0));
    assert_eq!(conflict.operation_index, Some(0));
    let move_right = preroll.units[0]
        .alternatives
        .iter()
        .find(|a| a.code == "MOVE_TARGET_RIGHT")
        .unwrap();
    approx(move_right.anchor_sec.unwrap(), 0.07);
    approx(move_right.end_sec.unwrap(), 2.64);
    let err = plan_syllables_checked(
        &library,
        &plan_input(&library, vec![plan_unit(&s1_id, 0.05, 2.62)]),
    )
    .unwrap_err();
    assert_eq!(err.code, VoicebankErrorCode::InsufficientPreroll);
    assert_eq!(
        revalidate_plan_for_apply(
            &library,
            &preroll,
            Some("proj-rev-1"),
            Some(&input.expected_scope.clone().unwrap())
        )
        .unwrap_err()
        .code,
        VoicebankErrorCode::InvalidArgument
    );

    // Target too short, invalid explicit stable region and missing stable region.
    let too_short = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&s1_id, 2.0, 2.02)]),
    );
    assert!(!too_short.ok);
    assert!(too_short
        .conflicts
        .iter()
        .any(|c| c.code == "TARGET_DURATION_TOO_SHORT"));
    assert!(too_short.units[0]
        .alternatives
        .iter()
        .any(|a| a.code == "TRIM_TAIL_ORIGINAL_SPEED"));

    let mut invalid_region = plan_unit(&s1_id, 2.0, 2.62);
    invalid_region.stable_vowel_region_sec = Some([0.10, 0.15]);
    let invalid_region_plan = plan_syllables(&library, &plan_input(&library, vec![invalid_region]));
    assert!(!invalid_region_plan.ok);
    assert!(invalid_region_plan
        .conflicts
        .iter()
        .any(|c| c.code == "INVALID_STABLE_REGION"));
    let region_alt = invalid_region_plan.units[0]
        .alternatives
        .iter()
        .find(|a| a.code == "USE_STABLE_REGION")
        .unwrap();
    assert_eq!(region_alt.stable_region_sec, Some([0.16, 0.42]));

    // Optional transition is aligned by boundary_sec to the vowel anchor.
    let mut with_transition = plan_unit(&s1_id, 2.0, 2.62);
    with_transition.transition = Some("at".into());
    let with_transition_plan =
        plan_syllables(&library, &plan_input(&library, vec![with_transition]));
    assert!(
        with_transition_plan.ok,
        "{:?}",
        with_transition_plan.conflicts
    );
    assert_eq!(with_transition_plan.units[0].parts.len(), 4);
    let transition_part = &with_transition_plan.units[0].parts[3];
    assert_eq!(transition_part.role, PlanPartRole::Transition);
    approx(transition_part.source_start_sec, 0.39);
    approx(transition_part.source_end_sec, 0.59);
    approx(transition_part.project_start_sec, 1.91);
    approx(transition_part.project_end_sec, 2.11);
    approx(transition_part.playback_rate, 1.0);
    approx(transition_part.fade_in_sec, 0.0);
    approx(transition_part.fade_out_sec, 0.0);
    assert_eq!(
        with_transition_plan.units[0].parts[3].candidate_id,
        "line01::transition::tr1"
    );
    assert_eq!(with_transition_plan.operations.len(), 8);

    let mut bad_transition = plan_unit(&s1_id, 2.0, 2.62);
    bad_transition.transition = Some("zz".into());
    let bad_transition_plan = plan_syllables(&library, &plan_input(&library, vec![bad_transition]));
    assert!(!bad_transition_plan.ok);
    assert!(bad_transition_plan
        .conflicts
        .iter()
        .any(|c| c.code == "TRANSITION_NOT_FOUND"));

    // Transition as primary candidate: original speed, anchored on boundary.
    let tr_id = make_candidate_id("line01", CandidateKind::Transition, "tr1");
    let tr_natural = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&tr_id, 2.0, 2.11)]),
    );
    assert!(tr_natural.ok, "{:?}", tr_natural.conflicts);
    assert_eq!(tr_natural.units[0].parts.len(), 1);
    let tr_part = &tr_natural.units[0].parts[0];
    assert_eq!(tr_part.role, PlanPartRole::Whole);
    approx(tr_part.source_start_sec, 0.39);
    approx(tr_part.source_end_sec, 0.59);
    approx(tr_part.project_start_sec, 1.91);
    approx(tr_part.project_end_sec, 2.11);
    assert_eq!(tr_natural.operations.len(), 2);
    let tr_trimmed = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&tr_id, 2.0, 2.05)]),
    );
    assert!(tr_trimmed.ok);
    approx(tr_trimmed.units[0].parts[0].source_end_sec, 0.53);
    approx(tr_trimmed.units[0].parts[0].project_end_sec, 2.05);
    let tr_too_long = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&tr_id, 2.0, 2.2)]),
    );
    assert!(!tr_too_long.ok);
    assert!(tr_too_long
        .conflicts
        .iter()
        .any(|c| c.code == "NO_STABLE_REGION"));
    assert!(tr_too_long.units[0]
        .alternatives
        .iter()
        .any(|a| a.code == "USE_NATURAL_TRANSITION_END"));

    // Target pitch + gain creates a curve operation convertible to hfs_edit.
    let mut with_pitch = plan_unit(&s1_id, 2.0, 2.62);
    with_pitch.target_pitch_midi = Some(60.0);
    with_pitch.gain = Some(0.5);
    let pitched = plan_syllables(&library, &plan_input(&library, vec![with_pitch]));
    assert!(pitched.ok);
    assert_eq!(pitched.operations.len(), 7);
    approx(pitched.units[0].parts[0].gain, 0.5);
    match &pitched.operations[6] {
        PlanOperation::TransformCurve {
            track_id,
            param,
            start_sec,
            end_sec,
            target_pitch_midi,
            transform,
            ..
        } => {
            assert_eq!(track_id, "lead");
            assert_eq!(param, "pitch");
            approx(*start_sec, 1.93);
            approx(*end_sec, 2.62);
            assert_eq!(*target_pitch_midi, 60.0);
            assert_eq!(transform, "shift_to_note");
        }
        other => panic!("unexpected pitch op {other:?}"),
    }
    match &pitched.edit_operations()[6] {
        crate::contract::Operation::TransformCurve {
            track_id,
            param,
            transform,
            ..
        } => {
            assert_eq!(track_id, "lead");
            assert_eq!(param, "pitch");
            match transform {
                crate::contract::CurveTransform::ShiftToNote { target_midi } => {
                    assert_eq!(*target_midi, 60.0);
                }
                other => panic!("unexpected transform {other:?}"),
            }
        }
        other => panic!("unexpected edit op {other:?}"),
    }

    // Multiple units report all anomalies with unit/candidate indices.
    let mut bad_candidate = plan_unit("line01::syllable::missing", 2.0, 2.62);
    bad_candidate.unit_id = "u_bad".into();
    let mut bad_preroll = plan_unit(&s1_id, 0.05, 2.62);
    bad_preroll.unit_id = "u_pre".into();
    let multi = plan_syllables(
        &library,
        &plan_input(&library, vec![bad_candidate, bad_preroll]),
    );
    assert!(!multi.ok);
    assert_eq!(multi.units.len(), 2);
    assert!(multi.units.iter().all(|unit| !unit.ok));
    assert!(multi
        .conflicts
        .iter()
        .any(|c| c.unit_id.as_deref() == Some("u_bad")
            && c.unit_index == Some(0)
            && c.candidate_index == Some(0)));
    assert!(multi
        .conflicts
        .iter()
        .any(|c| c.unit_id.as_deref() == Some("u_pre") && c.unit_index == Some(1)));
    let err = multi.to_error().unwrap();
    assert_eq!(err.code, VoicebankErrorCode::CandidateNotFound);
    assert!(err.details.is_some());

    // Stale library revision and media hash tampering are detected by plan & revalidate.
    let mut stale_input = plan_input(&library, vec![plan_unit(&s1_id, 2.0, 2.62)]);
    stale_input.library_revision = "wrong".into();
    let stale_plan = plan_syllables(&library, &stale_input);
    assert!(!stale_plan.ok);
    assert!(stale_plan
        .conflicts
        .iter()
        .any(|c| c.code == "PLAN_LIBRARY_REVISION_MISMATCH"
            && c.category == VoicebankErrorCode::PlanStale));

    let wav_path = dir.path().join("phrases/line01.wav");
    let mut bytes = fs::read(&wav_path).unwrap();
    bytes.push(0);
    fs::write(&wav_path, bytes).unwrap();
    let media_plan = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&s1_id, 2.0, 2.62)]),
    );
    assert!(!media_plan.ok);
    assert!(media_plan
        .conflicts
        .iter()
        .any(|c| c.code == "MEDIA_HASH_MISMATCH"
            && c.category == VoicebankErrorCode::MediaHashMismatch));
    assert_eq!(
        revalidate_plan_for_apply(&library, &output, Some("proj-rev-1"), Some(&scope))
            .unwrap_err()
            .code,
        VoicebankErrorCode::MediaHashMismatch
    );
}

#[test]
fn plan_rejects_the_raw157_stretch_before_it_can_be_silently_clamped() {
    let dir = TempDir::new("plan_rate_contract");
    let (manifest_path, _hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s1_id = make_candidate_id("line01", CandidateKind::Syllable, "s1");
    // 0.26s stable region / 3.432s body ~= 0.075757. The old planner accepted
    // this (0.05..20), then the native clip state silently clamped it to 0.1.
    let output = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&s1_id, 2.0, 5.532)]),
    );
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "PLAYBACK_RATE_OUT_OF_RANGE")
        .expect("raw157 stretch must be a plan conflict");
    let details = conflict.details.as_ref().expect("rate conflict details");
    let rate = details["playback_rate"].as_f64().unwrap();
    assert!((rate - 0.075757).abs() < 0.0002, "{rate}");
    assert_eq!(MIN_PLAYBACK_RATE, crate::contract::PLAYBACK_RATE_MIN);
    assert_eq!(MAX_PLAYBACK_RATE, crate::contract::PLAYBACK_RATE_MAX);
    assert_eq!(MIN_PLAYBACK_RATE, 0.1);
    assert_eq!(MAX_PLAYBACK_RATE, 10.0);
}

#[test]
fn multi_phrase_no_lyric_queries_tie_break_and_revision_changes() {
    let dir = TempDir::new("multi");
    let (manifest_path, manifest, marks_map) = create_two_phrase_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    assert_eq!(library.stats.phrase_count, 2);
    assert_eq!(library.stats.syllable_count, 4);
    assert_eq!(library.stats.transition_count, 2);
    assert_eq!(library.stats.distinct_readings, 2);

    let ka = library
        .query(&LibraryQuery {
            reading: Some("ka".into()),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(ka.total, 2);
    assert_eq!(
        ka.candidates
            .iter()
            .map(|c| (c.phrase_id.as_str(), c.object_id.as_str()))
            .collect::<Vec<_>>(),
        vec![("line01", "s1"), ("line02", "s1")]
    );
    assert_eq!(ka.candidates[0].lyric, None);
    assert_ne!(ka.candidates[0].candidate_id, ka.candidates[1].candidate_id);
    assert_eq!(ka.candidates[0].content_sha256.len(), 64);

    let page = library
        .query(&LibraryQuery {
            reading: Some("ka".into()),
            allow_unconfirmed_auto: true,
            limit: Some(1),
            offset: 1,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(page.total, 2);
    assert_eq!(page.candidates.len(), 1);
    assert_eq!(page.candidates[0].phrase_id, "line02");

    let only_phrase = library
        .query(&LibraryQuery {
            phrase_id: Some("line02".into()),
            reading: Some("ka".into()),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(only_phrase.total, 1);
    assert_eq!(only_phrase.candidates[0].phrase_id, "line02");

    let mut reversed = manifest.clone();
    reversed.phrases.reverse();
    assert_eq!(
        compute_library_revision(&reversed, &marks_map),
        library.library_revision
    );
    let mut changed_marks = marks_map.clone();
    changed_marks.get_mut("line01").unwrap().review_state = ReviewState::NeedsReview;
    assert_ne!(
        compute_library_revision(&manifest, &changed_marks),
        library.library_revision
    );

    // Changing review state in the file changes the loaded revision.
    let mut updated = marks_map["line01"].clone();
    updated.review_state = ReviewState::NeedsReview;
    let mut updated_manifest = manifest.clone();
    updated_manifest.phrases[0].review_state = ReviewState::NeedsReview;
    fs::write(
        dir.path().join("phrases/line01.marks.json"),
        serde_json::to_vec_pretty(&updated).unwrap(),
    )
    .unwrap();
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&updated_manifest).unwrap(),
    )
    .unwrap();
    let updated_library = load_library(&manifest_path).unwrap();
    assert_ne!(updated_library.library_revision, library.library_revision);
    // phrase needs_review makes every candidate in line01 excluded by effective state
    let excluded = updated_library
        .query(&LibraryQuery {
            phrase_id: Some("line01".into()),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(excluded.total, 0);
    assert!(excluded.excluded_by_review.needs_review > 0);
    // line02 still usable
    let usable = updated_library
        .query(&LibraryQuery {
            phrase_id: Some("line02".into()),
            reading: Some("ka".into()),
            allow_unconfirmed_auto: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(usable.total, 1);
    let phrase_view = updated_library.phrase_view("line01").unwrap();
    assert_eq!(phrase_view.review_state, ReviewState::NeedsReview);
    assert!(phrase_view.lyric.is_none());
}

#[test]
fn plan_applies_fine_fades_seams_pitch_contour_and_edits() {
    let dir = TempDir::new("plan_fine");
    let (manifest_path, _hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s1_id = make_candidate_id("line01", CandidateKind::Syllable, "s1");
    let mut unit = plan_unit(&s1_id, 2.0, 2.62);
    unit.fade_in_sec = Some(0.02);
    unit.fade_out_sec = Some(0.03);
    unit.transition = Some("at".into());
    unit.seams = Some(SyllablePlanSeams {
        left: Some(PlanSeamOverride {
            fade_in_sec: Some(0.025),
            shape: Some(2.0),
            fade_in_shape: Some(1.5),
            ..Default::default()
        }),
        right: Some(PlanSeamOverride {
            fade_out_sec: Some(0.018),
            shape: Some(2.5),
            fade_out_shape: Some(0.5),
            ..Default::default()
        }),
        vowel: Some(PlanSeamOverride {
            fade_sec: Some(0.02),
            fade_in_shape: Some(3.0),
            ..Default::default()
        }),
        transition: Some(PlanSeamOverride {
            fade_sec: Some(0.005),
            shape: Some(1.2),
            ..Default::default()
        }),
        ..Default::default()
    });
    let contour = vec![
        CurveAnchor {
            time_sec: 1.93,
            value: 60.0,
            shape_to_next: Some(CurveSegmentShape::Linear),
        },
        CurveAnchor {
            time_sec: 2.20,
            value: 62.0,
            shape_to_next: Some(CurveSegmentShape::SmoothStep),
        },
        CurveAnchor {
            time_sec: 2.62,
            value: 64.0,
            shape_to_next: None,
        },
    ];
    unit.pitch_contour = Some(contour.clone());
    let roundtrip: PlanUnitInput =
        serde_json::from_value(serde_json::to_value(&unit).unwrap()).unwrap();
    assert_eq!(roundtrip, unit);

    let input = plan_input(&library, vec![unit]);
    let output = plan_syllables(&library, &input);
    assert!(output.ok, "conflicts: {:?}", output.conflicts);
    let unit_plan = &output.units[0];
    assert_eq!(unit_plan.parts.len(), 4);

    let head = &unit_plan.parts[0];
    assert_eq!(head.role, PlanPartRole::Head);
    assert_eq!(head.part_index, 0);
    assert_eq!(head.client_id, "vb_u0_0_head");
    approx(head.fade_in_sec, 0.025);
    approx(head.fade_out_sec, 0.012);
    approx(head.fade_in_shape, 1.5);
    approx(head.fade_out_shape, 1.0);
    approx(head.source_fade_in_sec, 0.025);
    approx(head.source_fade_out_sec, 0.012);

    let vowel = &unit_plan.parts[1];
    assert_eq!(vowel.role, PlanPartRole::Vowel);
    assert_eq!(vowel.part_index, 1);
    assert_eq!(vowel.client_id, "vb_u0_1_vowel");
    approx(vowel.fade_in_sec, 0.02);
    approx(vowel.fade_out_sec, 0.02);
    approx(vowel.fade_in_shape, 3.0);
    approx(vowel.fade_out_shape, 1.0);
    approx(vowel.source_fade_in_sec, 0.01);
    approx(vowel.source_fade_out_sec, 0.01);

    let tail = &unit_plan.parts[2];
    assert_eq!(tail.role, PlanPartRole::Tail);
    assert_eq!(tail.part_index, 2);
    assert_eq!(tail.client_id, "vb_u0_2_tail");
    approx(tail.fade_in_sec, 0.012);
    approx(tail.fade_out_sec, 0.018);
    approx(tail.fade_in_shape, 1.0);
    approx(tail.fade_out_shape, 0.5);

    let transition = &unit_plan.parts[3];
    assert_eq!(transition.role, PlanPartRole::Transition);
    assert_eq!(transition.part_index, 3);
    assert_eq!(transition.client_id, "vb_u0_3_transition");
    approx(transition.fade_in_sec, 0.005);
    approx(transition.fade_out_sec, 0.005);
    approx(transition.fade_in_shape, 1.2);
    approx(transition.fade_out_shape, 1.2);

    let head_vowel = unit_plan
        .overlaps
        .iter()
        .find(|overlap| overlap.left_part_index == 0 && overlap.right_part_index == 1)
        .unwrap();
    approx(head_vowel.fade_out_sec, 0.012);
    approx(head_vowel.fade_in_sec, 0.02);
    let vowel_tail = unit_plan
        .overlaps
        .iter()
        .find(|overlap| overlap.left_part_index == 1 && overlap.right_part_index == 2)
        .unwrap();
    approx(vowel_tail.fade_out_sec, 0.02);
    approx(vowel_tail.fade_in_sec, 0.012);

    // 4 parts * (ImportClip + PatchClip) + 1 TransformContour.
    assert_eq!(output.operations.len(), 9);
    assert_eq!(unit_plan.operation_indices, (0..9).collect::<Vec<usize>>());
    match &output.operations[1] {
        PlanOperation::PatchClip {
            clip_id,
            patch,
            part_index,
            part_role,
            ..
        } => {
            assert_eq!(clip_id, "vb_u0_0_head");
            assert_eq!(*part_index, 0);
            assert_eq!(*part_role, PlanPartRole::Head);
            approx(patch.fade_in_sec, 0.025);
            approx(patch.fade_out_sec, 0.012);
            approx(patch.fade_in_shape, 1.5);
            approx(patch.fade_out_shape, 1.0);
            approx(f64::from(patch.gain), 1.0);
        }
        other => panic!("unexpected patch op {other:?}"),
    }
    match output.operations[1].to_edit_operation() {
        crate::contract::Operation::PatchClip { clip_id, patch } => {
            assert_eq!(clip_id, "vb_u0_0_head");
            assert_eq!(patch.fade_in_sec, Some(0.025));
            assert_eq!(patch.fade_out_sec, Some(0.012));
            assert_eq!(patch.fade_in_shape, Some(1.5));
            assert_eq!(patch.fade_out_shape, Some(1.0));
        }
        other => panic!("unexpected edit op {other:?}"),
    }
    match output.operations[0].to_edit_operation() {
        crate::contract::Operation::ImportClip { normalize, .. } => {
            assert!(normalize.is_none());
        }
        other => panic!("unexpected import edit op {other:?}"),
    }

    match &output.operations[8] {
        PlanOperation::TransformContour {
            unit_id,
            unit_index,
            candidate_index,
            candidate_id,
            track_id,
            param,
            start_sec,
            end_sec,
            points,
        } => {
            assert_eq!(unit_id, "u1");
            assert_eq!(*unit_index, 0);
            assert_eq!(*candidate_index, 0);
            assert_eq!(candidate_id, &s1_id);
            assert_eq!(track_id, "lead");
            assert_eq!(param, "pitch");
            approx(*start_sec, 1.93);
            approx(*end_sec, 2.62);
            assert_eq!(points, &contour);
        }
        other => panic!("unexpected contour op {other:?}"),
    }
    assert_eq!(unit_plan.pitch_contour.as_ref(), Some(&contour));
    match output.operations[8].to_edit_operation() {
        crate::contract::Operation::TransformCurve {
            track_id,
            param,
            start_sec,
            end_sec,
            transform,
            ..
        } => {
            assert_eq!(track_id, "lead");
            assert_eq!(param, "pitch");
            approx(start_sec, 1.93);
            approx(end_sec, 2.62);
            match transform {
                crate::contract::CurveTransform::Contour { points } => {
                    assert_eq!(points, contour);
                }
                other => panic!("unexpected contour transform {other:?}"),
            }
        }
        other => panic!("unexpected contour edit op {other:?}"),
    }

    let scope = input.expected_scope.clone().unwrap();
    revalidate_plan_for_apply(&library, &output, Some("proj-rev-1"), Some(&scope)).unwrap();
    let recomputed = recompute_plan(&library, &output);
    assert_eq!(recomputed.plan_id, output.plan_id);
    assert_eq!(recomputed.operations, output.operations);

    // Whole clips use independent explicit outer fades (or fall back to
    // unit.fade_sec) instead of the internal three-part overlap default.
    let whole = plan_syllables(
        &library,
        &plan_input(&library, vec![plan_unit(&s1_id, 2.0, 2.36)]),
    );
    assert!(whole.ok, "{:?}", whole.conflicts);
    approx(whole.units[0].parts[0].fade_in_sec, 0.012);
    approx(whole.units[0].parts[0].fade_out_sec, 0.012);
    let mut whole_outer = plan_unit(&s1_id, 2.0, 2.36);
    whole_outer.fade_sec = None;
    whole_outer.fade_in_sec = Some(0.004);
    whole_outer.fade_out_sec = Some(0.006);
    let whole_outer_plan = plan_syllables(&library, &plan_input(&library, vec![whole_outer]));
    assert!(whole_outer_plan.ok, "{:?}", whole_outer_plan.conflicts);
    approx(whole_outer_plan.units[0].parts[0].fade_in_sec, 0.004);
    approx(whole_outer_plan.units[0].parts[0].fade_out_sec, 0.006);
}

#[test]
fn plan_rejects_invalid_pitch_contours_and_conflicting_targets() {
    let dir = TempDir::new("plan_contour_invalid");
    let (manifest_path, _hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s1_id = make_candidate_id("line01", CandidateKind::Syllable, "s1");

    // Boundaries must match the main unit window [1.93, 2.62] within 1e-3.
    let mut boundary = plan_unit(&s1_id, 2.0, 2.62);
    boundary.pitch_contour = Some(vec![
        CurveAnchor {
            time_sec: 1.94,
            value: 60.0,
            shape_to_next: None,
        },
        CurveAnchor {
            time_sec: 2.63,
            value: 64.0,
            shape_to_next: None,
        },
    ]);
    let output = plan_syllables(&library, &plan_input(&library, vec![boundary]));
    assert!(!output.ok);
    let range_conflicts: Vec<&PlanConflict> = output
        .conflicts
        .iter()
        .filter(|conflict| conflict.code == "PITCH_CONTOUR_RANGE_MISMATCH")
        .collect();
    assert_eq!(range_conflicts.len(), 2, "{:?}", output.conflicts);
    assert!(range_conflicts
        .iter()
        .any(|conflict| conflict.field_path == "pitch_contour[0].time_sec"));
    assert!(range_conflicts
        .iter()
        .any(|conflict| conflict.field_path == "pitch_contour[1].time_sec"));
    assert!(range_conflicts
        .iter()
        .all(|conflict| conflict.category == VoicebankErrorCode::InvalidArgument));
    assert!(output.operations.is_empty());

    // Strictly increasing times.
    let mut non_increasing = plan_unit(&s1_id, 2.0, 2.62);
    non_increasing.pitch_contour = Some(vec![
        CurveAnchor {
            time_sec: 1.93,
            value: 60.0,
            shape_to_next: None,
        },
        CurveAnchor {
            time_sec: 1.93,
            value: 61.0,
            shape_to_next: None,
        },
        CurveAnchor {
            time_sec: 2.62,
            value: 64.0,
            shape_to_next: None,
        },
    ]);
    let output = plan_syllables(&library, &plan_input(&library, vec![non_increasing]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "PITCH_CONTOUR_INVALID")
        .unwrap();
    assert_eq!(conflict.field_path, "pitch_contour[1].time_sec");

    // Value range 0..=127 and finite.
    let mut bad_value = plan_unit(&s1_id, 2.0, 2.62);
    bad_value.pitch_contour = Some(vec![
        CurveAnchor {
            time_sec: 1.93,
            value: 60.0,
            shape_to_next: None,
        },
        CurveAnchor {
            time_sec: 2.62,
            value: 128.0,
            shape_to_next: None,
        },
    ]);
    let output = plan_syllables(&library, &plan_input(&library, vec![bad_value]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "PITCH_CONTOUR_INVALID")
        .unwrap();
    assert_eq!(conflict.field_path, "pitch_contour[1].value");

    // At least two points and at most 512 points.
    let mut one_point = plan_unit(&s1_id, 2.0, 2.62);
    one_point.pitch_contour = Some(vec![CurveAnchor {
        time_sec: 1.93,
        value: 60.0,
        shape_to_next: None,
    }]);
    let output = plan_syllables(&library, &plan_input(&library, vec![one_point]));
    assert!(!output.ok);
    assert!(output
        .conflicts
        .iter()
        .any(|conflict| conflict.code == "PITCH_CONTOUR_INVALID"
            && conflict.field_path == "pitch_contour"));

    let mut too_many = plan_unit(&s1_id, 2.0, 2.62);
    let step = (2.62_f64 - 1.93_f64) / 512.0;
    too_many.pitch_contour = Some(
        (0..=512)
            .map(|index| CurveAnchor {
                time_sec: 1.93 + step * index as f64,
                value: 60.0,
                shape_to_next: None,
            })
            .collect(),
    );
    let output = plan_syllables(&library, &plan_input(&library, vec![too_many]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "PITCH_CONTOUR_INVALID")
        .unwrap();
    assert_eq!(conflict.field_path, "pitch_contour");
    assert_eq!(
        conflict.details.as_ref().unwrap()["point_count"].as_u64(),
        Some(513)
    );

    // Mutually exclusive with target_pitch_midi.
    let mut conflicting = plan_unit(&s1_id, 2.0, 2.62);
    conflicting.target_pitch_midi = Some(60.0);
    conflicting.pitch_contour = Some(vec![
        CurveAnchor {
            time_sec: 1.93,
            value: 60.0,
            shape_to_next: Some(CurveSegmentShape::Linear),
        },
        CurveAnchor {
            time_sec: 2.62,
            value: 64.0,
            shape_to_next: None,
        },
    ]);
    let output = plan_syllables(&library, &plan_input(&library, vec![conflicting]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "CONFLICTING_PITCH_TARGETS")
        .expect("conflicting pitch targets must be reported");
    assert_eq!(conflict.category, VoicebankErrorCode::InvalidArgument);
    assert_eq!(conflict.field_path, "pitch_contour");
    assert!(output
        .conflicts
        .iter()
        .all(|conflict| conflict.code != "INVALID_TARGET_PITCH"));
    assert!(output.operations.is_empty());
}

#[test]
fn plan_normalization_scales_unit_parts_and_changes_plan_id() {
    let dir = TempDir::new("plan_normalize");
    let (manifest_path, _hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s1_id = make_candidate_id("line01", CandidateKind::Syllable, "s1");
    let plain = plan_unit(&s1_id, 2.0, 2.62);
    let plain_output = plan_syllables(&library, &plan_input(&library, vec![plain.clone()]));
    assert!(plain_output.ok, "{:?}", plain_output.conflicts);
    assert!(plain_output.units[0].normalization.is_none());

    let mut normalized = plain.clone();
    normalized.gain = Some(0.5);
    normalized.normalize = Some(NormalizeSpec {
        mode: Some(NormalizeMode::Rms),
        ..Default::default()
    });
    let input = plan_input(&library, vec![normalized]);
    let output = plan_syllables(&library, &input);
    assert!(output.ok, "conflicts: {:?}", output.conflicts);
    let unit = &output.units[0];
    assert_ne!(output.plan_id, plain_output.plan_id);
    let normalization = unit.normalization.as_ref().expect("normalization details");
    assert_eq!(normalization["reason"], "normalized");
    assert_eq!(normalization["mode"], "rms");
    assert_eq!(normalization["field"], "normalize");
    assert_eq!(normalization["scope"], "unit_parts_union");
    assert_eq!(normalization["unit_gain"].as_f64(), Some(0.5));
    approx(
        normalization["source_window_sec"][0].as_f64().unwrap(),
        0.05,
    );
    approx(
        normalization["source_window_sec"][1].as_f64().unwrap(),
        0.48,
    );
    let source_windows = normalization["source_windows"].as_array().unwrap();
    assert_eq!(source_windows.len(), 1);
    approx(source_windows[0]["start_sec"].as_f64().unwrap(), 0.05);
    approx(source_windows[0]["end_sec"].as_f64().unwrap(), 0.48);
    let measured_gain = normalization["gain"].as_f64().unwrap();
    let applied_gain = normalization["applied_normalization_gain"]
        .as_f64()
        .unwrap();
    assert!(measured_gain > 1.0, "gain {measured_gain}");
    assert!((measured_gain - applied_gain).abs() < 1e-5);
    assert_eq!(unit.parts.len(), 3);
    for part in &unit.parts {
        assert!((part.gain - 0.5 * applied_gain).abs() < 1e-9);
        assert!(part.gain > 0.5);
    }
    let serialized = serde_json::to_value(&output).unwrap();
    assert_eq!(
        serialized["units"][0]["normalization"]["reason"],
        "normalized"
    );
    let serialized_gain = serialized["units"][0]["parts"][0]["gain"].as_f64().unwrap();
    assert!((serialized_gain - 0.5 * applied_gain).abs() < 1e-9);
    match &output.operations[1] {
        PlanOperation::PatchClip { patch, .. } => {
            assert!((f64::from(patch.gain) - 0.5 * applied_gain).abs() < 1e-5);
        }
        other => panic!("unexpected patch op {other:?}"),
    }

    let recomputed = recompute_plan(&library, &output);
    assert_eq!(recomputed.plan_id, output.plan_id);
    assert_eq!(recomputed.units[0].normalization, unit.normalization);
    let scope = input.expected_scope.clone().unwrap();
    revalidate_plan_for_apply(&library, &output, Some("proj-rev-1"), Some(&scope)).unwrap();

    // Default peak normalization is clamped by the native max gain (16x).
    let mut peak = plain.clone();
    peak.normalize = Some(NormalizeSpec::default());
    let peak_output = plan_syllables(&library, &plan_input(&library, vec![peak]));
    assert!(peak_output.ok, "{:?}", peak_output.conflicts);
    let peak_details = peak_output.units[0]
        .normalization
        .as_ref()
        .expect("peak normalization details");
    assert_eq!(peak_details["reason"], "max_gain_clamped");
    assert_eq!(peak_details["gain"].as_f64().unwrap(), 16.0);
    for part in &peak_output.units[0].parts {
        approx(part.gain, 16.0);
    }
    assert_ne!(peak_output.plan_id, plain_output.plan_id);

    // A zero placed gain stays exactly zero even when normalization is requested.
    let mut zero = plain.clone();
    zero.gain = Some(0.0);
    zero.normalize = Some(NormalizeSpec {
        mode: Some(NormalizeMode::Rms),
        ..Default::default()
    });
    let zero_output = plan_syllables(&library, &plan_input(&library, vec![zero]));
    assert!(zero_output.ok, "{:?}", zero_output.conflicts);
    assert!(zero_output.units[0].normalization.is_some());
    for part in &zero_output.units[0].parts {
        approx(part.gain, 0.0);
    }

    // Invalid normalization specs surface as NORMALIZATION_FAILED.
    let mut invalid = plain.clone();
    invalid.normalize = Some(NormalizeSpec {
        target_dbfs: Some(12.0),
        ..Default::default()
    });
    let invalid_output = plan_syllables(&library, &plan_input(&library, vec![invalid]));
    assert!(!invalid_output.ok);
    let conflict = invalid_output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "NORMALIZATION_FAILED")
        .expect("invalid normalization must fail the plan");
    assert_eq!(conflict.category, VoicebankErrorCode::InvalidArgument);
    assert_eq!(conflict.field_path, "normalize");
    assert!(conflict.details.is_some());
    assert!(invalid_output.units[0].normalization.is_none());
    assert!(invalid_output.operations.is_empty());
}

#[test]
fn plan_replace_removes_old_clips_before_imports_and_revalidates() {
    let dir = TempDir::new("plan_replace");
    let (manifest_path, _hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s1_id = make_candidate_id("line01", CandidateKind::Syllable, "s1");
    let s2_id = make_candidate_id("line01", CandidateKind::Syllable, "s2");
    let mut first = plan_unit(&s1_id, 2.0, 2.62);
    first.unit_id = "u1".into();
    let mut second = plan_unit(&s2_id, 3.0, 3.39);
    second.unit_id = "u2".into();
    let base_output = plan_syllables(
        &library,
        &plan_input(&library, vec![first.clone(), second.clone()]),
    );
    assert!(base_output.ok, "{:?}", base_output.conflicts);
    assert_eq!(base_output.operations.len(), 8);

    let mut input = plan_input(&library, vec![first, second]);
    input.replace = Some(PlanReplaceInput {
        source_plan_id: base_output.plan_id.clone(),
        unit_ids: vec!["u1".into(), "u2".into()],
        old_clips: vec![PlanReplaceClips {
            unit_id: "u1".into(),
            clip_ids: vec!["old_head".into(), "old_vowel".into(), "old_tail".into()],
        }],
    });
    let output = plan_syllables(&library, &input);
    assert!(output.ok, "conflicts: {:?}", output.conflicts);
    assert_eq!(output.operations.len(), 11);
    for (index, expected) in ["old_head", "old_vowel", "old_tail"].iter().enumerate() {
        match &output.operations[index] {
            PlanOperation::RemoveClip {
                unit_id,
                unit_index,
                clip_id,
            } => {
                assert_eq!(unit_id, "u1");
                assert_eq!(*unit_index, 0);
                assert_eq!(clip_id, expected);
            }
            other => panic!("expected RemoveClip at {index}, got {other:?}"),
        }
    }
    match output.operations[0].to_edit_operation() {
        crate::contract::Operation::RemoveClip { clip_id } => {
            assert_eq!(clip_id, "old_head");
        }
        other => panic!("unexpected remove edit op {other:?}"),
    }
    match &output.operations[3] {
        PlanOperation::ImportClip {
            client_id, unit_id, ..
        } => {
            assert_eq!(unit_id, "u1");
            assert_eq!(client_id, "vb_u0_0_head");
        }
        other => panic!("expected first import after removes, got {other:?}"),
    }
    match &output.operations[4] {
        PlanOperation::PatchClip { clip_id, .. } => {
            assert_eq!(clip_id, "vb_u0_0_head");
        }
        other => panic!("expected first patch after import, got {other:?}"),
    }
    assert_eq!(
        output.units[0].replaced_clip_ids,
        vec!["old_head", "old_vowel", "old_tail"]
    );
    assert_eq!(output.units[0].operation_indices, vec![3, 4, 5, 6, 7, 8]);
    assert!(output.units[1].replaced_clip_ids.is_empty());
    assert_eq!(output.units[1].operation_indices, vec![9, 10]);
    assert_eq!(output.replace, input.replace);
    assert_ne!(output.plan_id, base_output.plan_id);
    assert_eq!(output.plan_id, plan_syllables(&library, &input).plan_id);

    let serialized = serde_json::to_value(&output).unwrap();
    assert_eq!(
        serialized["replace"]["source_plan_id"],
        json!(base_output.plan_id)
    );
    assert_eq!(serialized["units"][0]["replaced_clip_ids"][0], "old_head");

    let recomputed = recompute_plan(&library, &output);
    assert_eq!(recomputed.plan_id, output.plan_id);
    assert_eq!(recomputed.operations, output.operations);
    assert_eq!(recomputed.replace, output.replace);
    let scope = input.expected_scope.clone().unwrap();
    revalidate_plan_for_apply(&library, &output, Some("proj-rev-1"), Some(&scope)).unwrap();

    let mut tampered = output.clone();
    tampered.replace.as_mut().unwrap().old_clips[0].clip_ids[0] = "different".into();
    assert_eq!(
        revalidate_plan_for_apply(&library, &tampered, Some("proj-rev-1"), Some(&scope))
            .unwrap_err()
            .code,
        VoicebankErrorCode::PlanStale
    );
}

#[test]
fn plan_replace_rejects_unit_id_mismatch_without_removals() {
    let dir = TempDir::new("plan_replace_invalid");
    let (manifest_path, _hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s1_id = make_candidate_id("line01", CandidateKind::Syllable, "s1");
    let s2_id = make_candidate_id("line01", CandidateKind::Syllable, "s2");
    let mut first = plan_unit(&s1_id, 2.0, 2.62);
    first.unit_id = "u1".into();
    let mut second = plan_unit(&s2_id, 3.0, 3.39);
    second.unit_id = "u2".into();
    let cases: Vec<Vec<String>> = vec![
        Vec::new(),
        vec!["u1".into()],
        vec!["u1".into(), "u2".into(), "ghost".into()],
        vec!["u1".into(), "u1".into(), "u2".into()],
    ];
    for unit_ids in cases {
        let mut input = plan_input(&library, vec![first.clone(), second.clone()]);
        input.replace = Some(PlanReplaceInput {
            source_plan_id: "plan-vb1-source".into(),
            unit_ids: unit_ids.clone(),
            old_clips: vec![PlanReplaceClips {
                unit_id: "u1".into(),
                clip_ids: vec!["old_head".into()],
            }],
        });
        let output = plan_syllables(&library, &input);
        assert!(!output.ok, "case {unit_ids:?}");
        let conflict = output
            .conflicts
            .iter()
            .find(|conflict| {
                conflict.code == "REPLACE_UNIT_MISMATCH"
                    && conflict.field_path == "replace.unit_ids"
            })
            .unwrap_or_else(|| {
                panic!(
                    "missing REPLACE_UNIT_MISMATCH for {unit_ids:?}: {:?}",
                    output.conflicts
                )
            });
        assert_eq!(conflict.category, VoicebankErrorCode::InvalidArgument);
        assert_eq!(
            output
                .operations
                .iter()
                .filter(|operation| matches!(operation, PlanOperation::RemoveClip { .. }))
                .count(),
            0,
            "invalid replace must not emit removals for {unit_ids:?}"
        );
    }
}

#[test]
fn plan_rejects_invalid_fade_values_and_overlong_explicit_outer_fades() {
    let dir = TempDir::new("plan_fade_invalid");
    let (manifest_path, _hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s1_id = make_candidate_id("line01", CandidateKind::Syllable, "s1");
    let mut invalid = plan_unit(&s1_id, 2.0, 2.62);
    invalid.fade_in_sec = Some(-0.01);
    invalid.seams = Some(SyllablePlanSeams {
        head: Some(PlanSeamOverride {
            fade_in_sec: Some(-0.1),
            fade_in_shape: Some(-1.0),
            ..Default::default()
        }),
        vowel: Some(PlanSeamOverride {
            fade_out_sec: Some(f64::NAN),
            ..Default::default()
        }),
        ..Default::default()
    });
    let output = plan_syllables(&library, &plan_input(&library, vec![invalid]));
    assert!(!output.ok);
    let invalid_fades: Vec<&PlanConflict> = output
        .conflicts
        .iter()
        .filter(|conflict| conflict.code == "INVALID_FADE")
        .collect();
    for expected_path in [
        "fade_in_sec",
        "unit[0].seams.head.fade_in_sec",
        "unit[0].seams.head.fade_in_shape",
        "unit[0].seams.vowel.fade_out_sec",
    ] {
        assert!(
            invalid_fades
                .iter()
                .any(|conflict| conflict.field_path == expected_path),
            "missing INVALID_FADE path {expected_path}: {:?}",
            output.conflicts
        );
    }
    assert!(output.operations.is_empty());

    // Explicit outer fades are not silently clamped to the part length.
    let mut overlong = plan_unit(&s1_id, 2.0, 2.62);
    overlong.fade_in_sec = Some(0.2);
    let output = plan_syllables(&library, &plan_input(&library, vec![overlong]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "SEGMENT_TOO_SHORT")
        .expect("overlong explicit outer fade must be rejected");
    assert_eq!(conflict.field_path, "unit[0].parts[0].length_sec");
    approx(output.units[0].parts[0].fade_in_sec, 0.2);
}

#[test]
fn plan_supports_cv_vcv_cvvc_handoff_geometry() {
    let dir = TempDir::new("plan_modes");
    let (manifest_path, _hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s2_id = make_candidate_id("line01", CandidateKind::Syllable, "s2");
    let tr1_id = make_candidate_id("line01", CandidateKind::Transition, "tr1");
    assert_eq!(s2_id, "line01::syllable::s2");
    assert_eq!(tr1_id, "line01::transition::tr1");
    let scope = plan_input(&library, vec![]).expected_scope.unwrap();

    // CV: existing target-syllable-only window.
    let cv_unit = plan_unit(&s2_id, 2.0, 2.39);
    let cv_output = plan_syllables(&library, &plan_input(&library, vec![cv_unit.clone()]));
    assert!(cv_output.ok, "{:?}", cv_output.conflicts);
    let cv_plan = &cv_output.units[0];
    assert_eq!(cv_plan.mode, PlanSyllableMode::Cv);
    assert_eq!(cv_plan.parts.len(), 1);
    let cv_part = &cv_plan.parts[0];
    assert_eq!(cv_part.role, PlanPartRole::Whole);
    approx(cv_part.source_start_sec, 0.48);
    approx(cv_part.source_end_sec, 0.95);
    approx(cv_part.project_start_sec, 1.92);
    approx(cv_part.project_end_sec, 2.39);
    let cv_handoff = cv_plan.handoff.as_ref().expect("cv handoff");
    assert_eq!(cv_handoff.mode, PlanSyllableMode::Cv);
    approx(cv_handoff.vowel_anchor_sec, 2.0);
    approx(cv_handoff.target_start_sec, 1.92);
    approx(cv_handoff.target_end_sec, 2.39);
    assert_eq!(cv_handoff.boundary_sec, None);
    assert_eq!(cv_handoff.previous_window_sec, None);
    assert_eq!(cv_handoff.previous_vowel, None);
    assert_eq!(cv_handoff.transition_candidate_id, None);
    assert_eq!(cv_handoff.fallback_reason, None);
    assert_eq!(cv_output.operations.len(), 2);

    // VCV whole: previous vowel + target is one continuous window.
    let mut vcv_unit = cv_unit.clone();
    vcv_unit.mode = Some(PlanSyllableMode::Vcv);
    vcv_unit.previous_vowel = Some("a".into());
    vcv_unit.transition_candidate_id = Some(tr1_id.clone());
    let vcv_output = plan_syllables(&library, &plan_input(&library, vec![vcv_unit.clone()]));
    assert!(vcv_output.ok, "{:?}", vcv_output.conflicts);
    let vcv_plan = &vcv_output.units[0];
    assert_eq!(vcv_plan.mode, PlanSyllableMode::Vcv);
    assert_eq!(vcv_plan.previous_vowel.as_deref(), Some("a"));
    assert_eq!(
        vcv_plan.transition_candidate_id.as_deref(),
        Some(tr1_id.as_str())
    );
    assert_eq!(vcv_plan.parts.len(), 1);
    let vcv_part = &vcv_plan.parts[0];
    assert_eq!(vcv_part.role, PlanPartRole::Whole);
    approx(vcv_part.source_start_sec, 0.39);
    approx(vcv_part.source_end_sec, 0.95);
    approx(vcv_part.project_start_sec, 1.83);
    approx(vcv_part.project_end_sec, 2.39);
    approx(vcv_plan.project_start_sec, 1.83);
    approx(vcv_plan.project_end_sec, 2.39);
    approx(vcv_plan.duration_sec, 0.56);
    approx(vcv_part.fade_in_sec, 0.006);
    approx(vcv_part.fade_out_sec, 0.018);
    let vcv_handoff = vcv_plan.handoff.as_ref().expect("vcv handoff");
    assert_eq!(vcv_handoff.mode, PlanSyllableMode::Vcv);
    approx(vcv_handoff.vowel_anchor_sec, 2.0);
    approx(vcv_handoff.target_start_sec, 1.92);
    approx(vcv_handoff.target_end_sec, 2.39);
    approx(vcv_handoff.boundary_sec.unwrap(), 1.92);
    let vcv_prev = vcv_handoff.previous_window_sec.unwrap();
    approx(vcv_prev[0], 1.83);
    approx(vcv_prev[1], 1.92);
    assert_eq!(vcv_handoff.previous_vowel.as_deref(), Some("a"));
    assert_eq!(
        vcv_handoff.transition_candidate_id.as_deref(),
        Some(tr1_id.as_str())
    );
    assert_eq!(vcv_handoff.fallback_reason, None);
    assert_eq!(vcv_output.operations.len(), 2);
    assert_ne!(vcv_output.plan_id, cv_output.plan_id);
    revalidate_plan_for_apply(&library, &vcv_output, Some("proj-rev-1"), Some(&scope)).unwrap();
    let vcv_recomputed = recompute_plan(&library, &vcv_output);
    assert_eq!(vcv_recomputed.plan_id, vcv_output.plan_id);
    assert_eq!(vcv_recomputed.operations, vcv_output.operations);
    assert_eq!(vcv_recomputed.units[0].handoff, vcv_plan.handoff);

    // VCV accepts the legacy transition selector as a same-phrase fallback.
    let mut vcv_legacy = cv_unit.clone();
    vcv_legacy.mode = Some(PlanSyllableMode::Vcv);
    vcv_legacy.previous_vowel = Some("a".into());
    vcv_legacy.transition = Some("at".into());
    let vcv_legacy_output = plan_syllables(&library, &plan_input(&library, vec![vcv_legacy]));
    assert!(vcv_legacy_output.ok, "{:?}", vcv_legacy_output.conflicts);
    assert_eq!(
        vcv_legacy_output.units[0]
            .handoff
            .as_ref()
            .unwrap()
            .transition_candidate_id
            .as_deref(),
        Some(tr1_id.as_str())
    );
    assert_eq!(vcv_legacy_output.units[0].parts.len(), 1);

    // CVVC whole: VC bridge first, then the whole target with incoming fade.
    let mut cvvc_unit = cv_unit.clone();
    cvvc_unit.mode = Some(PlanSyllableMode::Cvvc);
    cvvc_unit.previous_vowel = Some("a".into());
    cvvc_unit.transition_candidate_id = Some(tr1_id.clone());
    let cvvc_output = plan_syllables(&library, &plan_input(&library, vec![cvvc_unit]));
    assert!(cvvc_output.ok, "{:?}", cvvc_output.conflicts);
    let cvvc_plan = &cvvc_output.units[0];
    assert_eq!(cvvc_plan.mode, PlanSyllableMode::Cvvc);
    assert_eq!(cvvc_plan.parts.len(), 2);
    let vc_part = &cvvc_plan.parts[0];
    assert_eq!(vc_part.role, PlanPartRole::Vc);
    assert_eq!(vc_part.part_index, 0);
    assert_eq!(vc_part.client_id, "vb_u0_0_vc");
    assert_eq!(vc_part.candidate_id, tr1_id);
    assert_eq!(vc_part.phrase_id, "line01");
    approx(vc_part.source_start_sec, 0.39);
    approx(vc_part.source_end_sec, 0.492);
    approx(vc_part.length_sec, 0.102);
    approx(vc_part.project_start_sec, 1.83);
    approx(vc_part.project_end_sec, 1.932);
    approx(vc_part.playback_rate, 1.0);
    approx(vc_part.gain, 1.0);
    approx(vc_part.fade_in_sec, 0.006);
    approx(vc_part.fade_out_sec, 0.012);
    approx(vc_part.fade_in_shape, 1.0);
    let target_part = &cvvc_plan.parts[1];
    assert_eq!(target_part.role, PlanPartRole::Whole);
    assert_eq!(target_part.part_index, 1);
    assert_eq!(target_part.client_id, "vb_u0_1_whole");
    assert_eq!(target_part.candidate_id, s2_id);
    approx(target_part.source_start_sec, 0.48);
    approx(target_part.source_end_sec, 0.95);
    approx(target_part.project_start_sec, 1.92);
    approx(target_part.project_end_sec, 2.39);
    approx(target_part.fade_in_sec, 0.012);
    approx(target_part.fade_out_sec, 0.018);
    approx(cvvc_plan.project_start_sec, 1.83);
    approx(cvvc_plan.project_end_sec, 2.39);
    approx(cvvc_plan.duration_sec, 0.56);
    let overlap = cvvc_plan
        .overlaps
        .iter()
        .find(|overlap| overlap.left_part_index == 0 && overlap.right_part_index == 1)
        .expect("vc/target overlap");
    approx(overlap.project_overlap_sec, 0.012);
    approx(overlap.source_overlap_sec, 0.012);
    approx(overlap.fade_out_sec, 0.012);
    approx(overlap.fade_in_sec, 0.012);
    let cvvc_handoff = cvvc_plan.handoff.as_ref().expect("cvvc handoff");
    assert_eq!(cvvc_handoff.mode, PlanSyllableMode::Cvvc);
    approx(cvvc_handoff.vowel_anchor_sec, 2.0);
    approx(cvvc_handoff.target_start_sec, 1.92);
    approx(cvvc_handoff.target_end_sec, 2.39);
    approx(cvvc_handoff.boundary_sec.unwrap(), 1.92);
    let cvvc_prev = cvvc_handoff.previous_window_sec.unwrap();
    approx(cvvc_prev[0], 1.83);
    approx(cvvc_prev[1], 1.932);
    assert_eq!(cvvc_handoff.previous_vowel.as_deref(), Some("a"));
    assert_eq!(
        cvvc_handoff.transition_candidate_id.as_deref(),
        Some(tr1_id.as_str())
    );
    assert_eq!(cvvc_handoff.fallback_reason, None);
    assert_eq!(cvvc_plan.pitch_contour, None);

    // VC operations precede target operations and carry the Vc role.
    assert_eq!(cvvc_output.operations.len(), 4);
    assert_eq!(cvvc_plan.operation_indices, vec![0, 1, 2, 3]);
    match &cvvc_output.operations[0] {
        PlanOperation::ImportClip {
            part_index,
            part_role,
            client_id,
            start_sec,
            source_start_sec,
            length_sec,
            playback_rate,
            ..
        } => {
            assert_eq!(*part_index, 0);
            assert_eq!(*part_role, PlanPartRole::Vc);
            assert_eq!(client_id, "vb_u0_0_vc");
            approx(*start_sec, 1.83);
            approx(*source_start_sec, 0.39);
            approx(*length_sec, 0.102);
            approx(*playback_rate, 1.0);
        }
        other => panic!("expected vc import first, got {other:?}"),
    }
    match &cvvc_output.operations[1] {
        PlanOperation::PatchClip {
            clip_id,
            part_role,
            patch,
            ..
        } => {
            assert_eq!(clip_id, "vb_u0_0_vc");
            assert_eq!(*part_role, PlanPartRole::Vc);
            approx(patch.fade_in_sec, 0.006);
            approx(patch.fade_out_sec, 0.012);
        }
        other => panic!("expected vc patch second, got {other:?}"),
    }
    match &cvvc_output.operations[2] {
        PlanOperation::ImportClip {
            part_index,
            part_role,
            client_id,
            start_sec,
            source_start_sec,
            length_sec,
            ..
        } => {
            assert_eq!(*part_index, 1);
            assert_eq!(*part_role, PlanPartRole::Whole);
            assert_eq!(client_id, "vb_u0_1_whole");
            approx(*start_sec, 1.92);
            approx(*source_start_sec, 0.48);
            approx(*length_sec, 0.47);
        }
        other => panic!("expected target import third, got {other:?}"),
    }
    match cvvc_output.operations[1].to_edit_operation() {
        crate::contract::Operation::PatchClip { clip_id, patch } => {
            assert_eq!(clip_id, "vb_u0_0_vc");
            assert_eq!(patch.fade_in_sec, Some(0.006));
            assert_eq!(patch.fade_out_sec, Some(0.012));
        }
        other => panic!("unexpected vc edit op {other:?}"),
    }
    assert_eq!(
        serde_json::to_value(&cvvc_plan.parts[0]).unwrap()["role"],
        "vc"
    );
    assert_eq!(serde_json::to_value(cvvc_plan).unwrap()["mode"], "cvvc");
    assert_ne!(cvvc_output.plan_id, cv_output.plan_id);
    assert_ne!(cvvc_output.plan_id, vcv_output.plan_id);
    revalidate_plan_for_apply(&library, &cvvc_output, Some("proj-rev-1"), Some(&scope)).unwrap();
    let cvvc_recomputed = recompute_plan(&library, &cvvc_output);
    assert_eq!(cvvc_recomputed.plan_id, cvvc_output.plan_id);
    assert_eq!(cvvc_recomputed.operations, cvvc_output.operations);

    // VCV split: previous-vowel head uses the default outer fade; tail uses outer out.
    let mut vcv_split = plan_unit(&s2_id, 2.0, 2.69);
    vcv_split.mode = Some(PlanSyllableMode::Vcv);
    vcv_split.previous_vowel = Some("a".into());
    vcv_split.transition_candidate_id = Some(tr1_id.clone());
    let vcv_split_output = plan_syllables(&library, &plan_input(&library, vec![vcv_split]));
    assert!(vcv_split_output.ok, "{:?}", vcv_split_output.conflicts);
    let vcv_split_plan = &vcv_split_output.units[0];
    assert_eq!(vcv_split_plan.parts.len(), 3);
    let head = &vcv_split_plan.parts[0];
    assert_eq!(head.role, PlanPartRole::Head);
    approx(head.source_start_sec, 0.39);
    approx(head.length_sec, 0.222);
    approx(head.fade_in_sec, 0.006);
    approx(head.fade_out_sec, 0.012);
    approx(head.project_start_sec, 1.83);
    approx(vcv_split_plan.parts[1].fade_in_sec, 0.012);
    approx(vcv_split_plan.parts[1].fade_out_sec, 0.012);
    let vcv_tail = &vcv_split_plan.parts[2];
    assert_eq!(vcv_tail.role, PlanPartRole::Tail);
    approx(vcv_tail.fade_in_sec, 0.012);
    approx(vcv_tail.fade_out_sec, 0.018);
    approx(vcv_split_plan.project_start_sec, 1.83);
    approx(vcv_split_plan.project_end_sec, 2.69);
    let split_handoff = vcv_split_plan.handoff.as_ref().unwrap();
    approx(split_handoff.target_start_sec, 1.92);
    approx(split_handoff.target_end_sec, 2.69);
    approx(split_handoff.boundary_sec.unwrap(), 1.92);

    // CVVC split: target head uses incoming fade, tail uses outer out; VC first.
    let mut cvvc_split = plan_unit(&s2_id, 2.0, 2.69);
    cvvc_split.mode = Some(PlanSyllableMode::Cvvc);
    cvvc_split.previous_vowel = Some("a".into());
    cvvc_split.transition_candidate_id = Some(tr1_id.clone());
    let cvvc_split_output = plan_syllables(&library, &plan_input(&library, vec![cvvc_split]));
    assert!(cvvc_split_output.ok, "{:?}", cvvc_split_output.conflicts);
    let cvvc_split_plan = &cvvc_split_output.units[0];
    assert_eq!(cvvc_split_plan.parts.len(), 4);
    let roles: Vec<PlanPartRole> = cvvc_split_plan.parts.iter().map(|p| p.role).collect();
    assert_eq!(
        roles,
        vec![
            PlanPartRole::Vc,
            PlanPartRole::Head,
            PlanPartRole::Vowel,
            PlanPartRole::Tail
        ]
    );
    approx(cvvc_split_plan.parts[0].fade_in_sec, 0.006);
    approx(cvvc_split_plan.parts[0].fade_out_sec, 0.012);
    let cvvc_head = &cvvc_split_plan.parts[1];
    approx(cvvc_head.source_start_sec, 0.48);
    approx(cvvc_head.length_sec, 0.132);
    approx(cvvc_head.fade_in_sec, 0.012);
    approx(cvvc_head.fade_out_sec, 0.012);
    approx(cvvc_split_plan.parts[2].fade_in_sec, 0.012);
    approx(cvvc_split_plan.parts[2].fade_out_sec, 0.012);
    let cvvc_tail = &cvvc_split_plan.parts[3];
    approx(cvvc_tail.fade_in_sec, 0.012);
    approx(cvvc_tail.fade_out_sec, 0.018);
    approx(cvvc_split_plan.project_start_sec, 1.83);
    approx(cvvc_split_plan.project_end_sec, 2.69);
    let cvvc_split_handoff = cvvc_split_plan.handoff.as_ref().unwrap();
    approx(cvvc_split_handoff.target_start_sec, 1.92);
    approx(cvvc_split_handoff.target_end_sec, 2.69);
    let split_prev = cvvc_split_handoff.previous_window_sec.unwrap();
    approx(split_prev[0], 1.83);
    approx(split_prev[1], 1.932);

    // Explicit outer fades override Skill defaults: fade_in affects VC start,
    // fade_out affects the target tail, while target head fade stays incoming.
    let mut explicit = plan_unit(&s2_id, 2.0, 2.69);
    explicit.mode = Some(PlanSyllableMode::Cvvc);
    explicit.previous_vowel = Some("a".into());
    explicit.transition_candidate_id = Some(tr1_id);
    explicit.fade_in_sec = Some(0.004);
    explicit.fade_out_sec = Some(0.03);
    let explicit_output = plan_syllables(&library, &plan_input(&library, vec![explicit]));
    assert!(explicit_output.ok, "{:?}", explicit_output.conflicts);
    let explicit_plan = &explicit_output.units[0];
    assert_eq!(explicit_plan.parts.len(), 4);
    approx(explicit_plan.parts[0].fade_in_sec, 0.004);
    approx(explicit_plan.parts[0].fade_out_sec, 0.012);
    approx(explicit_plan.parts[1].fade_in_sec, 0.012);
    approx(explicit_plan.parts[3].fade_out_sec, 0.03);
}

#[test]
fn plan_cvvc_accepts_cross_phrase_vc_and_normalizes_unit_union() {
    let dir = TempDir::new("plan_cross_phrase_vc");
    let (manifest_path, _manifest, _marks_map) = create_two_phrase_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let target_id = make_candidate_id("line01", CandidateKind::Syllable, "s2");
    let transition_id = make_candidate_id("line02", CandidateKind::Transition, "tr1");
    assert_eq!(transition_id, "line02::transition::tr1");
    let mut unit = plan_unit(&target_id, 2.0, 2.39);
    unit.mode = Some(PlanSyllableMode::Cvvc);
    unit.previous_vowel = Some("a".into());
    unit.transition_candidate_id = Some(transition_id.clone());
    let output = plan_syllables(&library, &plan_input(&library, vec![unit.clone()]));
    assert!(output.ok, "{:?}", output.conflicts);
    let plan = &output.units[0];
    assert_eq!(plan.parts.len(), 2);
    assert_eq!(plan.parts[0].role, PlanPartRole::Vc);
    assert_eq!(plan.parts[0].candidate_id, transition_id);
    assert_eq!(plan.parts[0].phrase_id, "line02");
    assert_eq!(plan.parts[0].media_rel_path, "phrases/line02.wav");
    assert_eq!(plan.parts[1].candidate_id, target_id);
    assert_eq!(plan.parts[1].phrase_id, "line01");
    assert_eq!(plan.parts[1].media_rel_path, "phrases/line01.wav");
    approx(plan.parts[0].source_start_sec, 0.39);
    approx(plan.parts[0].source_end_sec, 0.492);
    approx(plan.parts[1].source_start_sec, 0.48);
    approx(plan.parts[1].source_end_sec, 0.95);
    assert!(output.media_hashes.contains_key("line01"));
    assert!(output.media_hashes.contains_key("line02"));
    match &output.operations[0] {
        PlanOperation::ImportClip {
            media_rel_path,
            part_role,
            ..
        } => {
            assert_eq!(media_rel_path, "phrases/line02.wav");
            assert_eq!(*part_role, PlanPartRole::Vc);
        }
        other => panic!("expected cross-phrase vc import first, got {other:?}"),
    }
    match &output.operations[2] {
        PlanOperation::ImportClip {
            media_rel_path,
            part_role,
            ..
        } => {
            assert_eq!(media_rel_path, "phrases/line01.wav");
            assert_eq!(*part_role, PlanPartRole::Whole);
        }
        other => panic!("expected target import third, got {other:?}"),
    }
    let handoff = plan.handoff.as_ref().unwrap();
    assert_eq!(handoff.mode, PlanSyllableMode::Cvvc);
    assert_eq!(
        handoff.transition_candidate_id.as_deref(),
        Some(transition_id.as_str())
    );
    let scope = plan_input(&library, vec![]).expected_scope.unwrap();
    revalidate_plan_for_apply(&library, &output, Some("proj-rev-1"), Some(&scope)).unwrap();

    // Unit-scope normalization spans both phrase files and shares one gain.
    let mut normalized = unit;
    normalized.gain = Some(0.5);
    normalized.normalize = Some(NormalizeSpec {
        mode: Some(NormalizeMode::Rms),
        ..Default::default()
    });
    let normalized_output = plan_syllables(&library, &plan_input(&library, vec![normalized]));
    assert!(normalized_output.ok, "{:?}", normalized_output.conflicts);
    let normalized_plan = &normalized_output.units[0];
    let normalization = normalized_plan
        .normalization
        .as_ref()
        .expect("unit union normalization details");
    assert_eq!(normalization["scope"], "unit_parts_union");
    assert_eq!(normalization["reason"], "normalized");
    assert_eq!(normalization["unit_gain"].as_f64(), Some(0.5));
    assert!(
        normalization["source_window_sec"].is_null(),
        "cross-phrase windows must not collapse into one source_window_sec"
    );
    let windows = normalization["source_windows"].as_array().unwrap();
    assert_eq!(windows.len(), 2, "{normalization}");
    let mut spans: Vec<(f64, f64)> = windows
        .iter()
        .map(|window| {
            (
                window["start_sec"].as_f64().unwrap(),
                window["end_sec"].as_f64().unwrap(),
            )
        })
        .collect();
    spans.sort_by(|left, right| left.0.total_cmp(&right.0));
    assert!((spans[0].0 - 0.39).abs() < 1e-9 && (spans[0].1 - 0.492).abs() < 1e-9);
    assert!((spans[1].0 - 0.48).abs() < 1e-9 && (spans[1].1 - 0.95).abs() < 1e-9);
    let applied = normalization["applied_normalization_gain"]
        .as_f64()
        .unwrap();
    assert!(applied > 1.0);
    assert_eq!(normalized_plan.parts.len(), 2);
    for part in &normalized_plan.parts {
        assert!((part.gain - 0.5 * applied).abs() < 1e-9, "{part:?}");
    }
    let normalized_again = recompute_plan(&library, &normalized_output);
    assert_eq!(normalized_again.plan_id, normalized_output.plan_id);
    assert_eq!(
        normalized_again.units[0].normalization,
        normalized_plan.normalization
    );
    revalidate_plan_for_apply(
        &library,
        &normalized_output,
        Some("proj-rev-1"),
        Some(&scope),
    )
    .unwrap();

    // VCV must stay within one phrase; cross-phrase CVVC id is rejected.
    let mut vcv_cross = plan_unit(&target_id, 2.0, 2.39);
    vcv_cross.mode = Some(PlanSyllableMode::Vcv);
    vcv_cross.previous_vowel = Some("a".into());
    vcv_cross.transition_candidate_id = Some(transition_id);
    let vcv_cross_output = plan_syllables(&library, &plan_input(&library, vec![vcv_cross]));
    assert!(!vcv_cross_output.ok);
    let conflict = vcv_cross_output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "TRANSITION_PHRASE_MISMATCH")
        .expect("cross-phrase vcv must be rejected");
    assert_eq!(conflict.field_path, "transition_candidate_id");
}

#[test]
fn plan_rejects_invalid_mode_combinations_and_transition_geometry() {
    let dir = TempDir::new("plan_modes_invalid");
    let (manifest_path, _hash, _manifest, _marks) = create_bank(dir.path());
    let library = load_library(&manifest_path).unwrap();
    let s1_id = make_candidate_id("line01", CandidateKind::Syllable, "s1");
    let s2_id = make_candidate_id("line01", CandidateKind::Syllable, "s2");
    let tr1_id = make_candidate_id("line01", CandidateKind::Transition, "tr1");

    // mode=cv cannot carry any previous-vowel/transition fields.
    let mut cv_conflict = plan_unit(&s2_id, 2.0, 2.39);
    cv_conflict.mode = Some(PlanSyllableMode::Cv);
    cv_conflict.previous_vowel = Some("a".into());
    cv_conflict.transition_candidate_id = Some(tr1_id.clone());
    cv_conflict.transition = Some("at".into());
    let output = plan_syllables(&library, &plan_input(&library, vec![cv_conflict]));
    assert!(!output.ok);
    for expected_path in ["previous_vowel", "transition_candidate_id", "transition"] {
        assert!(
            output.conflicts.iter().any(|conflict| {
                conflict.code == "MODE_CONFLICTS"
                    && conflict.category == VoicebankErrorCode::InvalidArgument
                    && conflict.field_path == expected_path
            }),
            "missing MODE_CONFLICTS {expected_path}: {:?}",
            output.conflicts
        );
    }
    assert!(output.operations.is_empty());

    // Ambiguous mode-less previous-vowel/transition fields require a mode.
    let mut required = plan_unit(&s2_id, 2.0, 2.39);
    required.previous_vowel = Some("a".into());
    required.transition_candidate_id = Some(tr1_id.clone());
    let output = plan_syllables(&library, &plan_input(&library, vec![required]));
    assert!(!output.ok);
    for expected_path in ["previous_vowel", "transition_candidate_id"] {
        let conflict = output
            .conflicts
            .iter()
            .find(|conflict| {
                conflict.code == "MODE_REQUIRED" && conflict.field_path == expected_path
            })
            .unwrap_or_else(|| {
                panic!(
                    "missing MODE_REQUIRED {expected_path}: {:?}",
                    output.conflicts
                )
            });
        assert_eq!(conflict.category, VoicebankErrorCode::InvalidArgument);
        assert!(conflict.message.contains("mode"));
    }

    // VCV requires a non-empty previous_vowel.
    let mut missing_vowel = plan_unit(&s2_id, 2.0, 2.39);
    missing_vowel.mode = Some(PlanSyllableMode::Vcv);
    missing_vowel.transition_candidate_id = Some(tr1_id.clone());
    let output = plan_syllables(&library, &plan_input(&library, vec![missing_vowel]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "PREVIOUS_VOWEL_REQUIRED")
        .expect("missing previous vowel");
    assert_eq!(conflict.field_path, "previous_vowel");

    // Mismatched previous vowel label.
    let mut mismatch = plan_unit(&s2_id, 2.0, 2.39);
    mismatch.mode = Some(PlanSyllableMode::Vcv);
    mismatch.previous_vowel = Some("i".into());
    mismatch.transition_candidate_id = Some(tr1_id.clone());
    let output = plan_syllables(&library, &plan_input(&library, vec![mismatch]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "PREVIOUS_VOWEL_MISMATCH")
        .expect("previous vowel label mismatch");
    assert_eq!(conflict.field_path, "previous_vowel");

    // VCV non-adjacent: tr1 leads from s1 to s2, not to target s1.
    let mut non_adjacent = plan_unit(&s1_id, 2.0, 2.36);
    non_adjacent.mode = Some(PlanSyllableMode::Vcv);
    non_adjacent.previous_vowel = Some("a".into());
    non_adjacent.transition_candidate_id = Some(tr1_id.clone());
    let output = plan_syllables(&library, &plan_input(&library, vec![non_adjacent]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "TRANSITION_NOT_ADJACENT")
        .expect("non-adjacent transition must be rejected");
    assert_eq!(conflict.field_path, "transition_candidate_id");

    // Selecting a syllable candidate as the transition source is invalid.
    let mut wrong_kind = plan_unit(&s2_id, 2.0, 2.39);
    wrong_kind.mode = Some(PlanSyllableMode::Vcv);
    wrong_kind.previous_vowel = Some("a".into());
    wrong_kind.transition_candidate_id = Some(s1_id.clone());
    let output = plan_syllables(&library, &plan_input(&library, vec![wrong_kind]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "INVALID_TRANSITION_CANDIDATE")
        .expect("non-transition candidate must be rejected");
    assert_eq!(conflict.field_path, "transition_candidate_id");
    assert_eq!(conflict.category, VoicebankErrorCode::MarkReferenceInvalid);

    // Transition review state uses the transition_candidate_id field path.
    let mut strict = plan_unit(&s2_id, 2.0, 2.39);
    strict.mode = Some(PlanSyllableMode::Vcv);
    strict.previous_vowel = Some("a".into());
    strict.transition_candidate_id = Some(tr1_id.clone());
    strict.allow_unconfirmed_auto = Some(false);
    let output = plan_syllables(&library, &plan_input(&library, vec![strict]));
    assert!(!output.ok);
    assert!(
        output.conflicts.iter().any(|conflict| {
            conflict.code == "REVIEW_REQUIRED"
                && conflict.category == VoicebankErrorCode::ReviewRequired
                && conflict.field_path == "transition_candidate_id"
        }),
        "{:?}",
        output.conflicts
    );

    // CVVC requires at least 1ms of overlap between the VC bridge and target.
    let mut tight_overlap = plan_unit(&s2_id, 0.481, 0.871);
    tight_overlap.mode = Some(PlanSyllableMode::Cvvc);
    tight_overlap.previous_vowel = Some("a".into());
    tight_overlap.transition_candidate_id = Some(tr1_id.clone());
    let output = plan_syllables(&library, &plan_input(&library, vec![tight_overlap]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "INSUFFICIENT_VC_OVERLAP")
        .expect("tiny overlap must be rejected");
    assert_eq!(conflict.field_path, "transition_candidate_id");
    assert_eq!(conflict.category, VoicebankErrorCode::InvalidArgument);

    // Boundary not aligned to previous-vowel end / consonant start.
    let bad_dir = TempDir::new("plan_modes_bad_boundary");
    let (_, _hash2, manifest2, mut marks2) = create_bank(bad_dir.path());
    marks2.transitions[0].boundary_sec = 0.49;
    let bad_manifest_path = write_manifest_and_marks(bad_dir.path(), &manifest2, &marks2);
    let bad_library = load_library(&bad_manifest_path).unwrap();
    let mut bad_boundary = plan_unit(&s2_id, 2.0, 2.39);
    bad_boundary.mode = Some(PlanSyllableMode::Vcv);
    bad_boundary.previous_vowel = Some("a".into());
    bad_boundary.transition_candidate_id = Some(tr1_id);
    let output = plan_syllables(&bad_library, &plan_input(&bad_library, vec![bad_boundary]));
    assert!(!output.ok);
    let conflict = output
        .conflicts
        .iter()
        .find(|conflict| conflict.code == "TRANSITION_BOUNDARY_INVALID")
        .expect("misaligned boundary must be rejected");
    assert_eq!(conflict.field_path, "transition_candidate_id");
    assert_eq!(conflict.category, VoicebankErrorCode::MarkReferenceInvalid);
}

#[test]
fn explicit_fragments_preserve_cross_sample_windows_gaps_gain_and_expression() {
    let dir = TempDir::new("explicit_fragments");
    let (manifest, _, _) = create_two_phrase_bank(dir.path());
    let lib = load_library(&manifest).unwrap();
    let unit:crate::SyllablePlanUnit=serde_json::from_value(json!({
    "unit_id":"ka","candidate_id":"line01::syllable::s1",
    "fragments":[{"source_window_sec":[0.05,0.15],"start_sec":1.0},
    {"candidate_id":"line02::syllable::s1","source_window_sec":[0.16,0.36],"gap_sec":-0.01,"playback_rate":0.5,"fade_in_sec":0.01}],
    "normalize":{"mode":"peak"},
    "expression":{"volume":[{"time_sec":1.0,"value":0.8},{"time_sec":1.48,"value":1.0}]}
 })).unwrap();
    let mut unit = PlanUnitInput::from(&unit);
    unit.allow_unconfirmed_auto = Some(true);
    let mut next = unit.clone();
    next.unit_id = "next".into();
    next.expression = None;
    let frag = &mut next.fragments.as_mut().unwrap()[0];
    frag.start_sec = None;
    frag.gap_sec = Some(0.035);
    let plan = plan_syllables(&lib, &plan_input(&lib, vec![unit.clone(), next]));
    assert!(plan.ok, "{:?}", plan.conflicts);
    let parts = &plan.units[0].parts;
    assert_eq!(parts.len(), 2);
    approx(parts[1].project_start_sec, 1.09);
    approx(plan.units[1].project_start_sec, 1.525);
    assert_eq!(parts[1].phrase_id, "line02");
    approx(parts[0].gain, parts[1].gain);
    assert!(
        matches!(&plan.operations[4],PlanOperation::TransformContour{param,..} if param=="volume")
    );
    assert_eq!(recompute_plan(&lib, &plan).plan_id, plan.plan_id);
    unit.fragments.as_mut().unwrap()[0].source_window_sec = [0.0, 0.15];
    assert!(!plan_syllables(&lib, &plan_input(&lib, vec![unit])).ok);
}

#[test]
fn producer_review_records_trusted_audit_bound_to_revision_and_marks() {
    let dir = TempDir::new("producer_audit_origin");
    let (manifest_path, hash, _manifest, marks) = create_bank(dir.path());
    let initial = load_library(&manifest_path)
        .unwrap()
        .library_revision
        .clone();
    let outcome = publish_review_update(
        &manifest_path,
        &ReviewPublishRequest {
            expected_library_revision: initial.clone(),
            phrase_id: "line01".into(),
            actor: ReviewActor::Producer,
            patch: MarksPatch {
                lyric: Some("producer reviewed".into()),
                ..Default::default()
            },
            source: None,
            audit: Vec::new(),
        },
    )
    .unwrap();
    let audit = read_review_audit(&manifest_path).unwrap();
    assert_eq!(audit.len(), 1);
    assert_eq!(audit[0].origin.as_deref(), Some(AUDIT_ORIGIN_PRODUCER_UI));
    assert_eq!(audit[0].actor, Some(ReviewActor::Producer));
    assert_eq!(audit[0].method.as_deref(), Some("listening"));
    assert_eq!(audit[0].result.as_deref(), Some("passed"));
    assert_eq!(audit[0].object_id, "line01");
    assert_eq!(audit[0].time_window_sec, Some([0.0, marks.duration_sec]));
    assert_eq!(audit[0].wav_sha256.as_deref(), Some(hash.as_str()));
    assert_eq!(
        audit[0].source_version.as_deref(),
        Some(outcome.library_revision.as_str())
    );
    let marks_bytes = fs::read(dir.path().join("phrases/line01.marks.json")).unwrap();
    assert_eq!(
        audit[0].marks_sha256.as_deref(),
        Some(sha256_bytes(&marks_bytes).as_str())
    );

    // Any later marks change produces a new library revision, so the old
    // trusted audit no longer matches the current revision.
    let mut changed = marks.clone();
    changed.lyric = Some("changed again".into());
    let changed_manifest = load_library(&manifest_path).unwrap().manifest.clone();
    let changed_path = write_manifest_and_marks(dir.path(), &changed_manifest, &changed);
    let changed_library = load_library(&changed_path).unwrap();
    assert_ne!(changed_library.library_revision, initial);
    assert_ne!(
        audit[0].source_version.as_deref(),
        Some(changed_library.library_revision.as_str())
    );
}
