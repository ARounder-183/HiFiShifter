use super::*;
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
    assert_eq!(publish_confirm.written_files.len(), 2);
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
    assert!(!dir.path().join("review").exists());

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
    assert_eq!(audit.len(), 1);
    assert_eq!(audit[0].actor, Some(ReviewActor::Agent));
    assert_eq!(
        audit[0].source_version.as_deref(),
        Some(after_disable.library_revision.as_str())
    );
    assert_eq!(audit[0].method.as_deref(), Some("agent_listen_review"));
    assert_eq!(audit[0].change.as_deref(), Some("no mark changes"));
    assert!(audit[0].recorded_at_unix_ms.is_some());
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
        unit_id: "u1".into(),
        candidate_id: candidate_id.into(),
        anchor_sec,
        end_sec,
        stable_vowel_region_sec: None,
        transition: None,
        fade_sec: Some(0.012),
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
