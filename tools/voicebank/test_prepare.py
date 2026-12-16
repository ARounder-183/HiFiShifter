"""Run from repo root: python -m unittest discover -s tools/voicebank."""

import argparse
import copy
import hashlib
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import plan_syllable
import prepare


def write_wav(path: Path, samples, sr=16000, channels=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setparams((channels, 2, sr, 0, "NONE", "not compressed"))
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class PreparationTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2] / "temp" / "voicebank-tests"
        root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=root)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.audio = self.source / "xkatax.wav"
        sr = 16000
        rng = np.random.default_rng(42)
        samples = np.r_[
            np.zeros(1600),
            rng.normal(0, 0.03, 1280),
            np.sin(np.arange(6400) * 2 * np.pi * 220 / sr) * 0.4,
            rng.normal(0, 0.03, 1600),
            np.sin(np.arange(9600) * 2 * np.pi * 330 / sr) * 0.4,
            np.zeros(1600),
        ]
        write_wav(self.audio, samples, sr=sr)

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, **overrides):
        ns = argparse.Namespace(
            input=self.source,
            output=self.root / "bank",
            name="test",
            transcripts=None,
            alignment_dir=None,
            language=None,
            library_id=None,
            singer=None,
            aligner_revision=None,
            lyrics=None,
        )
        for key, value in overrides.items():
            setattr(ns, key, value)
        return ns

    # ------------------------------------------------------------------
    # v1 publish structure, hashes and semantics
    # ------------------------------------------------------------------

    def test_v1_structure_hashes_and_semantics(self):
        self.assertEqual(prepare.prepare(self.args()), 0)
        bank = self.root / "bank"
        manifest = load_json(bank / "voicebank.json")
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["name"], "test")
        self.assertEqual(manifest["default_language"], "ja")
        self.assertEqual(manifest["library_id"], "test")
        self.assertEqual(len(manifest["phrases"]), 1)
        entry = manifest["phrases"][0]
        self.assertEqual(entry["phrase_id"], "xkatax")
        self.assertEqual(entry["wav_rel_path"], "phrases/xkatax.wav")
        self.assertEqual(entry["marks_rel_path"], "phrases/xkatax.marks.json")
        self.assertNotIn("\\", entry["wav_rel_path"])
        self.assertNotIn("\\", entry["marks_rel_path"])
        wav = bank / entry["wav_rel_path"]
        marks_path = bank / entry["marks_rel_path"]
        self.assertTrue(wav.is_file())
        self.assertTrue(marks_path.is_file())
        actual_sha = hashlib.sha256(wav.read_bytes()).hexdigest()
        self.assertEqual(entry["content_sha256"], actual_sha)
        self.assertRegex(entry["content_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(entry["review_state"], "auto_draft")
        self.assertEqual(entry["lyric_summary"], "kata")

        marks = load_json(marks_path)
        self.assertEqual(marks["schema_version"], 1)
        for key in ("phrase_id", "wav_rel_path", "content_sha256", "duration_sec"):
            self.assertEqual(marks[key], entry[key])
        self.assertEqual(marks["sample_rate"], 16000)
        self.assertEqual(marks["language"], "ja")
        self.assertEqual(marks["lyric"], "kata")
        self.assertEqual(marks["review_state"], "auto_draft")
        for old_key in ("version", "duration", "automatic", "warnings", "text", "source"):
            self.assertNotIn(old_key, marks)
        self.assertEqual(prepare.validate_library(bank), [])

        # Phones: v1 keys only, ordered non-overlapping, auto provenance.
        self.assertEqual([p["id"] for p in marks["phones"]], ["p1", "p2", "p3", "p4"])
        self.assertEqual(
            [p["role"] for p in marks["phones"]],
            ["onset", "nucleus", "onset", "nucleus"],
        )
        previous_end = 0.0
        for phone in marks["phones"]:
            self.assertNotIn("start", phone)
            self.assertNotIn("end", phone)
            self.assertEqual(phone["provenance"], "auto")
            self.assertNotIn("confidence", phone)
            self.assertTrue(0 <= phone["start_sec"] < phone["end_sec"] <= marks["duration_sec"])
            self.assertGreaterEqual(phone["start_sec"], previous_end)
            previous_end = phone["end_sec"]
        self.assertGreater(marks["phones"][0]["start_sec"], 0)

        # Syllables: auto_draft, anchors/stable regions inside the nucleus.
        self.assertEqual([s["reading"] for s in marks["syllables"]], ["ka", "ta"])
        self.assertEqual([s["id"] for s in marks["syllables"]], ["s1", "s2"])
        phone_by_id = {p["id"]: p for p in marks["phones"]}
        for syllable in marks["syllables"]:
            self.assertEqual(syllable["review_state"], "auto_draft")
            self.assertEqual(syllable["provenance"], "auto")
            self.assertEqual(syllable["review_state"], "auto_draft")
            refs = [phone_by_id[pid] for pid in syllable["phone_ids"]]
            self.assertEqual(
                [p["id"] for p in refs],
                [p["id"] for p in marks["phones"] if p["id"] in syllable["phone_ids"]],
            )
            nuclei = [p for p in refs if p["role"] == "nucleus"]
            self.assertEqual(len(nuclei), 1)
            nucleus = nuclei[0]
            anchor = syllable["vowel_onset_sec"]
            self.assertTrue(nucleus["start_sec"] <= anchor < nucleus["end_sec"])
            self.assertTrue(syllable["start_sec"] <= anchor <= syllable["end_sec"])
            self.assertTrue(syllable["stable_vowel_regions_sec"])
            for region in syllable["stable_vowel_regions_sec"]:
                self.assertEqual(len(region), 2)
                self.assertTrue(region[0] < region[1])
                self.assertTrue(nucleus["start_sec"] <= region[0])
                self.assertTrue(region[1] <= nucleus["end_sec"])
            if "f0_median_midi" in syllable:
                self.assertTrue(np.isfinite(syllable["f0_median_midi"]))

        transitions = marks["transitions"]
        self.assertTrue(transitions)
        cross = [t for t in transitions if t["kind"] == "cross_syllable_vc"]
        self.assertEqual(len(cross), 1)
        transition = cross[0]
        self.assertEqual(transition["reading"], "at")
        self.assertEqual(transition["id"], "tr1")
        self.assertEqual(transition["from_syllable_id"], "s1")
        self.assertEqual(transition["to_syllable_id"], "s2")
        self.assertTrue(
            transition["start_sec"]
            <= transition["boundary_sec"]
            <= transition["end_sec"]
        )
        self.assertEqual(transition["provenance"], "auto")
        self.assertEqual(transition["review_state"], "auto_draft")
        self.assertEqual(marks["tags"], [])

        # review/sources.json: original recording, half-open sample range, status.
        sources = load_json(bank / "review" / "sources.json")
        self.assertEqual(sources["schema_version"], 1)
        self.assertEqual(len(sources["phrases"]), 1)
        phrase_source = sources["phrases"][0]
        self.assertEqual(phrase_source["phrase_id"], "xkatax")
        self.assertEqual(phrase_source["wav_rel_path"], "phrases/xkatax.wav")
        self.assertEqual(
            phrase_source["original_sha256"],
            hashlib.sha256(self.audio.read_bytes()).hexdigest(),
        )
        self.assertEqual(phrase_source["original_sample_rate"], 16000)
        self.assertEqual(phrase_source["channels"], 1)
        self.assertEqual(phrase_source["start_sample"], 0)
        self.assertEqual(phrase_source["end_sample"], 22080)
        self.assertTrue(phrase_source["half_open"])
        self.assertEqual(phrase_source["review_state"], "auto_draft")
        source_copy = bank / phrase_source["source_rel_path"]
        self.assertEqual(source_copy.read_bytes(), self.audio.read_bytes())
        self.assertEqual(len(sources["recordings"]), 1)

        # review/audit.jsonl: truthful automatic draft record.
        audit_path = bank / "review" / "audit.jsonl"
        audit_lines = [
            json.loads(line)
            for line in audit_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(audit_lines), 1)
        audit = audit_lines[0]
        for key in (
            "object_id",
            "wav_window_sec",
            "source_version",
            "review_method",
            "heard_issues",
            "changes",
            "outcome",
            "remaining_doubts",
        ):
            self.assertIn(key, audit)
        self.assertEqual(audit["outcome"], "auto_draft")
        self.assertEqual(audit["listened_ranges_sec"], [])
        self.assertEqual(audit["source_version"], entry["content_sha256"])

        report = load_json(bank / "review" / "preparation-report.json")
        self.assertEqual(report["files"][0]["status"], "draft")
        self.assertTrue(report["files"][0]["warnings"])
        self.assertEqual(report["errors"], [])

    # ------------------------------------------------------------------
    # re-run preservation and merge
    # ------------------------------------------------------------------

    def test_rerun_preserves_manual_fields_and_syncs_manifest(self):
        args = self.args()
        self.assertEqual(prepare.prepare(args), 0)
        bank = args.output
        marks_path = bank / "phrases" / "xkatax.marks.json"
        wav_path = bank / "phrases" / "xkatax.wav"
        marks = load_json(marks_path)
        marks["review_state"] = "needs_review"
        marks["lyric"] = "かた"
        phone = marks["phones"][0]
        phone["provenance"] = "manual"
        phone["end_sec"] = round(phone["end_sec"] - 0.002, 6)
        syllable = marks["syllables"][0]
        syllable["provenance"] = "manual"
        syllable["review_state"] = "confirmed"
        marks["tags"] = [
            {
                "tag": "soft",
                "scope": {"kind": "syllable", "syllable_id": "s1"},
                "provenance": "manual",
            },
            {
                "tag": "phrase_end",
                "scope": {"kind": "span", "start_sec": 0.5, "end_sec": 0.9},
                "provenance": "manual",
            },
        ]
        prepare.validate_marks(marks)
        marks_path.write_text(
            json.dumps(marks, ensure_ascii=False, indent=4), encoding="utf-8"
        )
        before_marks = marks_path.read_bytes()
        before_wav = wav_path.read_bytes()

        self.assertEqual(prepare.prepare(args), 0)
        self.assertEqual(before_marks, marks_path.read_bytes())
        self.assertEqual(before_wav, wav_path.read_bytes())
        after = load_json(marks_path)
        self.assertEqual(after["review_state"], "needs_review")
        self.assertEqual(after["lyric"], "かた")
        self.assertEqual(after["phones"][0]["provenance"], "manual")
        self.assertEqual(after["phones"][0]["end_sec"], phone["end_sec"])
        self.assertEqual(after["syllables"][0]["review_state"], "confirmed")
        self.assertEqual(after["syllables"][0]["provenance"], "manual")
        self.assertEqual(len(after["tags"]), 2)

        manifest = load_json(bank / "voicebank.json")
        entry = manifest["phrases"][0]
        self.assertEqual(entry["review_state"], "needs_review")
        self.assertEqual(entry["lyric_summary"], "かた")
        self.assertEqual(set(entry["tags"]), {"soft", "phrase_end"})
        self.assertEqual(prepare.validate_library(bank), [])

        # Phrase-level human locks (confirmed / disabled) freeze the whole sidecar.
        for state in ("confirmed", "disabled"):
            locked = load_json(marks_path)
            locked["review_state"] = state
            marks_path.write_text(
                json.dumps(locked, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            before = marks_path.read_bytes()
            self.assertEqual(prepare.prepare(args), 0)
            self.assertEqual(before, marks_path.read_bytes())
            manifest = load_json(bank / "voicebank.json")
            self.assertEqual(manifest["phrases"][0]["review_state"], state)
            self.assertEqual(prepare.validate_library(bank), [])

    def test_rerun_audio_hash_change_preserves_old_and_reports_diff(self):
        args = self.args()
        self.assertEqual(prepare.prepare(args), 0)
        bank = args.output
        wav_path = bank / "phrases" / "xkatax.wav"
        marks_path = bank / "phrases" / "xkatax.marks.json"
        old_wav = wav_path.read_bytes()
        old_marks = marks_path.read_bytes()
        old_hash = hashlib.sha256(old_wav).hexdigest()

        sr = 16000
        rng = np.random.default_rng(7)
        changed = np.r_[
            rng.normal(0, 0.02, 1600),
            np.sin(np.arange(6400) * 2 * np.pi * 220 / sr) * 0.4,
            np.zeros(1600),
            np.sin(np.arange(9600) * 2 * np.pi * 330 / sr) * 0.4,
            np.zeros(1600),
        ]
        write_wav(self.audio, changed, sr=sr)
        new_source_hash = hashlib.sha256(self.audio.read_bytes()).hexdigest()
        self.assertNotEqual(old_hash, new_source_hash)

        self.assertEqual(prepare.prepare(args), 1)
        self.assertEqual(old_wav, wav_path.read_bytes())
        self.assertEqual(old_marks, marks_path.read_bytes())
        report = load_json(bank / "review" / "preparation-report.json")
        file_report = report["files"][0]
        self.assertEqual(file_report["status"], "preserved_audio_hash_changed")
        self.assertEqual(
            file_report["migration_diff"]["old_content_sha256"], old_hash
        )
        self.assertEqual(
            file_report["migration_diff"]["new_source_sha256"], new_source_hash
        )
        self.assertTrue(report["errors"])
        self.assertEqual(prepare.validate_library(bank), [])

    def test_rerun_id_migration_preserves_old_version(self):
        args = self.args()
        self.assertEqual(prepare.prepare(args), 0)
        bank = args.output
        marks_path = bank / "phrases" / "xkatax.marks.json"
        marks = load_json(marks_path)
        marks["syllables"][1]["provenance"] = "manual"
        prepare.validate_marks(marks)
        marks_path.write_text(json.dumps(marks, ensure_ascii=False), encoding="utf-8")
        before = marks_path.read_bytes()

        transcripts = self.root / "short-transcripts.json"
        transcripts.write_text(
            json.dumps({"xkatax.wav": "ka"}), encoding="utf-8"
        )
        args.transcripts = transcripts
        self.assertEqual(prepare.prepare(args), 1)
        self.assertEqual(before, marks_path.read_bytes())
        report = load_json(bank / "review" / "preparation-report.json")
        file_report = report["files"][0]
        self.assertEqual(file_report["status"], "preserved_id_migration")
        self.assertIn(
            "s2", file_report["migration_diff"]["missing_locked_syllable_ids"]
        )
        self.assertEqual(prepare.validate_library(bank), [])

    def test_invalid_or_legacy_sidecar_is_preserved(self):
        args = self.args()
        self.assertEqual(prepare.prepare(args), 0)
        bank = args.output
        marks_path = bank / "phrases" / "xkatax.marks.json"
        legacy = {
            "version": 1,
            "duration": 1.38,
            "phones": [{"id": "p0", "label": "k", "start": 0.1, "end": 0.2}],
            "syllables": [],
        }
        raw = json.dumps(legacy, ensure_ascii=False).encode("utf-8")
        marks_path.write_bytes(raw)
        self.assertEqual(prepare.prepare(args), 1)
        self.assertEqual(raw, marks_path.read_bytes())
        report = load_json(bank / "review" / "preparation-report.json")
        self.assertEqual(
            report["files"][0]["status"], "preserved_legacy_sidecar"
        )
        self.assertTrue(report["errors"])

    # ------------------------------------------------------------------
    # external alignment, validation and single-note drafts
    # ------------------------------------------------------------------

    def test_external_alignment_and_bounds(self):
        args = self.args()
        alignment_dir = self.root / "aligned"
        alignment_dir.mkdir()
        aligned = [
            {"label": "k", "start": 0.1, "end": 0.18},
            {"label": "a", "start": 0.18, "end": 0.58, "confidence": 0.9},
            {"label": "t", "start": 0.58, "end": 0.68},
            {"label": "a", "start": 0.68, "end": 1.28},
        ]
        (alignment_dir / "xkatax.phones.json").write_text(
            json.dumps(aligned), encoding="utf-8"
        )
        args.alignment_dir = alignment_dir
        self.assertEqual(prepare.prepare(args), 0)
        marks = load_json(args.output / "phrases" / "xkatax.marks.json")
        self.assertEqual([p["start_sec"] for p in marks["phones"]], [0.1, 0.18, 0.58, 0.68])
        self.assertEqual([p["end_sec"] for p in marks["phones"]], [0.18, 0.58, 0.68, 1.28])
        self.assertEqual(marks["phones"][1]["confidence"], 0.9)
        self.assertNotIn("confidence", marks["phones"][0])
        for phone in marks["phones"]:
            self.assertEqual(phone["provenance"], "auto")
        self.assertEqual(prepare.validate_library(args.output), [])
        report = load_json(args.output / "review" / "preparation-report.json")
        self.assertEqual(report["files"][0]["status"], "draft")

        bad = copy.deepcopy(aligned)
        bad[-1]["end"] = 999
        samples, sr = prepare.read_wav(self.audio)
        with self.assertRaises(ValueError):
            prepare.document(samples, sr, "kata", bad)

        bad_args = self.args(output=self.root / "bad-bank")
        bad_args.alignment_dir = alignment_dir
        (alignment_dir / "xkatax.phones.json").write_text(
            json.dumps(bad), encoding="utf-8"
        )
        self.assertEqual(prepare.prepare(bad_args), 1)
        self.assertFalse(
            (self.root / "bad-bank" / "phrases" / "xkatax.marks.json").exists()
        )

    def test_semantic_validation_rejects_bad_anchors_and_windows(self):
        args = self.args()
        self.assertEqual(prepare.prepare(args), 0)
        bank = args.output
        marks = load_json(bank / "phrases" / "xkatax.marks.json")
        prepare.validate_marks(marks)

        bad_anchor = copy.deepcopy(marks)
        syllable = bad_anchor["syllables"][0]
        syllable["vowel_onset_sec"] = syllable["start_sec"]
        with self.assertRaises(ValueError):
            prepare.validate_marks(bad_anchor)

        bad_region = copy.deepcopy(marks)
        syllable = bad_region["syllables"][0]
        onset = bad_region["phones"][0]
        syllable["stable_vowel_regions_sec"] = [
            [syllable["start_sec"], onset["end_sec"]]
        ]
        with self.assertRaises(ValueError):
            prepare.validate_marks(bad_region)

        bad_transition = copy.deepcopy(marks)
        transition = bad_transition["transitions"][0]
        transition["boundary_sec"] = transition["end_sec"] + 0.05
        with self.assertRaises(ValueError):
            prepare.validate_marks(bad_transition)

        manifest_path = bank / "voicebank.json"
        manifest = load_json(manifest_path)
        manifest["phrases"][0]["content_sha256"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        issues = prepare.validate_library(bank)
        self.assertTrue(any("content_sha256" in issue for issue in issues))

    def test_single_note_generates_single_syllable_draft(self):
        single_source = self.root / "single-source"
        single_source.mkdir()
        sr = 16000
        samples = np.r_[
            np.zeros(800),
            np.sin(np.arange(6400) * 2 * np.pi * 220 / sr) * 0.4,
            np.zeros(800),
        ]
        write_wav(single_source / "ka.wav", samples, sr=sr)
        bank = self.root / "single-bank"
        args = self.args(input=single_source, output=bank, name="single")
        self.assertEqual(prepare.prepare(args), 0)
        manifest = load_json(bank / "voicebank.json")
        self.assertEqual([p["phrase_id"] for p in manifest["phrases"]], ["ka"])
        marks = load_json(bank / "phrases" / "ka.marks.json")
        self.assertEqual(len(marks["syllables"]), 1)
        self.assertEqual(marks["syllables"][0]["reading"], "ka")
        self.assertEqual(len(marks["phones"]), 2)
        self.assertEqual(marks["transitions"], [])
        self.assertEqual(marks["review_state"], "auto_draft")
        self.assertEqual(prepare.validate_library(bank), [])

    def test_moraic_n_groups_as_coda_and_creates_intra_transition(self):
        self.assertEqual(
            prepare.phonemize("kan"),
            [("kan", [("k", "onset"), ("a", "nucleus"), ("n", "coda")])],
        )
        geminate = prepare.phonemize("katta")
        self.assertEqual([label for label, _ in geminate], ["ka", "t", "ta"])
        self.assertEqual(geminate[1][1], [("t", "coda")])

        source = self.root / "kan-source"
        source.mkdir()
        sr = 16000
        samples = np.r_[
            np.zeros(800),
            np.sin(np.arange(11000) * 2 * np.pi * 220 / sr) * 0.35,
            np.zeros(800),
        ]
        write_wav(source / "kan.wav", samples, sr=sr)
        bank = self.root / "kan-bank"
        self.assertEqual(
            prepare.prepare(
                self.args(input=source, output=bank, name="kan-bank")
            ),
            0,
        )
        marks = load_json(bank / "phrases" / "kan.marks.json")
        self.assertEqual([s["reading"] for s in marks["syllables"]], ["kan"])
        self.assertEqual(len(marks["phones"]), 3)
        intra = [
            t for t in marks["transitions"] if t["kind"] == "intra_syllable_vc"
        ]
        self.assertEqual(len(intra), 1)
        self.assertEqual(intra[0]["reading"], "an")
        self.assertEqual(intra[0]["from_syllable_id"], "s1")
        self.assertNotIn("to_syllable_id", intra[0])
        self.assertEqual(intra[0]["boundary_sec"], marks["phones"][2]["start_sec"])
        self.assertEqual(prepare.validate_library(bank), [])

    # ------------------------------------------------------------------
    # split -> prepare workflow
    # ------------------------------------------------------------------

    def test_split_candidates_export_and_prepare(self):
        sr = 16000
        tone1 = np.sin(np.arange(int(0.6 * sr)) * 2 * np.pi * 220 / sr) * 0.4
        tone2 = np.sin(np.arange(int(0.6 * sr)) * 2 * np.pi * 330 / sr) * 0.4
        long_audio = self.root / "long.wav"
        long_samples = np.r_[
            np.zeros(int(0.2 * sr)),
            tone1,
            np.zeros(int(0.6 * sr)),
            tone2,
            np.zeros(int(0.4 * sr)),
        ]
        write_wav(long_audio, long_samples, sr=sr)
        session = self.root / "session"
        split_args = argparse.Namespace(
            input=long_audio,
            output=session,
            plan=None,
            threshold_db=-35,
            min_pause=0.3,
            min_phrase=0.3,
        )
        self.assertEqual(prepare.split(split_args), 0)
        plan_path = session / "phrases.json"
        self.assertTrue(plan_path.is_file())
        plan = load_json(plan_path)
        self.assertEqual(len(plan), 2)
        for index, entry in enumerate(plan):
            self.assertEqual(entry["phrase_id"], f"line{index + 1:02d}")
            self.assertIn("start_sample", entry)
            self.assertIn("end_sample", entry)
            self.assertEqual(entry["text"], "")
            self.assertTrue(
                0 <= entry["start_sample"] < entry["end_sample"] <= len(long_samples)
            )
        self.assertFalse(list((session / "phrases").glob("*.wav")) if (session / "phrases").exists() else False)
        self.assertFalse((session / "phrases").exists())
        self.assertFalse((session / "review").exists())

        plan[0]["text"] = "ka"
        plan[0]["lyric"] = "か"
        plan[1]["text"] = "ta"
        plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")

        export_args = argparse.Namespace(
            input=long_audio,
            output=session,
            plan=plan_path,
            threshold_db=-35,
            min_pause=0.3,
            min_phrase=0.3,
        )
        self.assertEqual(prepare.split(export_args), 0)
        original_copy = session / "review" / "source" / "long.wav"
        self.assertEqual(original_copy.read_bytes(), long_audio.read_bytes())
        transcripts = load_json(session / "transcripts.json")
        lyrics = load_json(session / "lyrics.json")
        self.assertEqual(transcripts["phrases/line01.wav"], "ka")
        self.assertEqual(transcripts["phrases/line02.wav"], "ta")
        self.assertEqual(lyrics["phrases/line01.wav"], "か")
        sources = load_json(session / "review" / "sources.json")
        self.assertEqual(len(sources["phrases"]), 2)
        self.assertEqual(
            sources["recordings"][0]["sha256"],
            hashlib.sha256(long_audio.read_bytes()).hexdigest(),
        )
        split_audit = [
            json.loads(line)
            for line in (session / "review" / "audit.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertEqual([entry["event"] for entry in split_audit], ["split_export", "split_export"])
        with wave.open(str(long_audio), "rb") as reader:
            for index, entry in enumerate(plan):
                phrase_id = entry["phrase_id"]
                target = session / "phrases" / f"{phrase_id}.wav"
                self.assertTrue(target.is_file())
                with wave.open(str(target), "rb") as exported:
                    self.assertEqual(
                        exported.getnframes(),
                        entry["end_sample"] - entry["start_sample"],
                    )
                    actual = exported.readframes(exported.getnframes())
                reader.setpos(entry["start_sample"])
                expected = reader.readframes(
                    entry["end_sample"] - entry["start_sample"]
                )
                self.assertEqual(actual, expected)
                phrase_source = sources["phrases"][index]
                self.assertEqual(phrase_source["phrase_id"], phrase_id)
                self.assertEqual(phrase_source["start_sample"], entry["start_sample"])
                self.assertEqual(phrase_source["end_sample"], entry["end_sample"])
                self.assertTrue(phrase_source["half_open"])
                self.assertEqual(phrase_source["channels"], 1)
                self.assertEqual(phrase_source["original_sample_rate"], sr)
                self.assertEqual(
                    phrase_source["original_sha256"],
                    hashlib.sha256(long_audio.read_bytes()).hexdigest(),
                )
                self.assertEqual(phrase_source["review_state"], "auto_draft")
                self.assertTrue((session / phrase_source["source_rel_path"]).is_file())
        before_export = (session / "phrases" / "line01.wav").read_bytes()
        with self.assertRaises(ValueError):
            prepare.split(export_args)
        self.assertEqual(
            before_export, (session / "phrases" / "line01.wav").read_bytes()
        )

        bank = self.root / "prepared"
        prep_args = self.args(input=session, output=bank, name="session")
        self.assertEqual(prepare.prepare(prep_args), 0)
        manifest = load_json(bank / "voicebank.json")
        self.assertEqual(
            [entry["phrase_id"] for entry in manifest["phrases"]],
            ["line01", "line02"],
        )
        self.assertEqual(manifest["phrases"][0]["lyric_summary"], "か")
        for index, phrase_id in enumerate(("line01", "line02")):
            marks = load_json(bank / "phrases" / f"{phrase_id}.marks.json")
            self.assertEqual(marks["phrase_id"], phrase_id)
            expected_reading = ["ka", "ta"][index]
            self.assertEqual(marks["syllables"][0]["reading"], expected_reading)
            self.assertEqual(marks["content_sha256"], manifest["phrases"][index]["content_sha256"])
            exported_phrase = session / "phrases" / f"{phrase_id}.wav"
            self.assertEqual(
                (bank / "phrases" / f"{phrase_id}.wav").read_bytes(),
                exported_phrase.read_bytes(),
            )
        prepared_sources = load_json(bank / "review" / "sources.json")
        self.assertEqual(len(prepared_sources["phrases"]), 2)
        for index, phrase_source in enumerate(prepared_sources["phrases"]):
            self.assertEqual(phrase_source["phrase_id"], plan[index]["phrase_id"])
            self.assertEqual(phrase_source["start_sample"], plan[index]["start_sample"])
            self.assertEqual(phrase_source["end_sample"], plan[index]["end_sample"])
            self.assertEqual(phrase_source["cut_method"], "split_plan")
            self.assertEqual(
                phrase_source["original_sha256"],
                hashlib.sha256(long_audio.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                (bank / phrase_source["source_rel_path"]).read_bytes(),
                long_audio.read_bytes(),
            )
        self.assertEqual(prepare.validate_library(bank), [])

    def test_invalid_plan_never_exports_partial_phrases(self):
        plan = self.root / "plan.json"
        plan.write_text(
            json.dumps(
                [
                    {"phrase_id": "line01", "start": 0, "end": 0.5, "text": "ka"},
                    {"phrase_id": "line02", "start": 0.5, "end": 999, "text": "ta"},
                ]
            ),
            encoding="utf-8",
        )
        output = self.root / "split"
        args = argparse.Namespace(
            input=self.audio,
            output=output,
            plan=plan,
            threshold_db=-35,
            min_pause=0.45,
            min_phrase=1,
        )
        with self.assertRaises(ValueError):
            prepare.split(args)
        self.assertFalse(list(output.glob("phrases/*.wav")))

    # ------------------------------------------------------------------
    # compatibility with the skill's plan_syllable.py
    # ------------------------------------------------------------------

    def test_plan_syllable_reads_v1_library(self):
        args = self.args()
        self.assertEqual(prepare.prepare(args), 0)
        bank = args.output
        marks = load_json(bank / "phrases" / "xkatax.marks.json")
        syllable = marks["syllables"][0]
        self.assertEqual(syllable["id"], "s1")
        region = syllable["stable_vowel_regions_sec"][0]
        anchor = 2.0
        delta = 0.15
        end = anchor + (syllable["end_sec"] - syllable["vowel_onset_sec"]) + delta
        plan_args = argparse.Namespace(
            manifest=bank / "voicebank.json",
            phrase="xkatax",
            syllable="s1",
            track="lead",
            prefix="line01_ka",
            anchor=anchor,
            end=end,
            region=0,
            fade=0.012,
            allow_draft=True,
        )
        operations = plan_syllable.plan(plan_args)
        self.assertEqual(len(operations), 6)
        imports = [op for op in operations if op["kind"] == "import_clip"]
        self.assertEqual([op["client_id"] for op in imports], [
            "line01_ka_head",
            "line01_ka_vowel",
            "line01_ka_tail",
        ])
        self.assertEqual(
            Path(imports[0]["path"]).resolve(),
            (bank / "phrases" / "xkatax.wav").resolve(),
        )
        vowel = imports[1]
        self.assertAlmostEqual(vowel["source_start_sec"], region[0])
        self.assertAlmostEqual(
            vowel["playback_rate"],
            (region[1] - region[0]) / (region[1] - region[0] + delta),
        )
        for op in imports:
            self.assertGreaterEqual(op["playback_rate"], 0.1)
            self.assertLessEqual(op["playback_rate"], 10)
            self.assertLessEqual(
                op["source_start_sec"] + op["length_sec"] * op["playback_rate"],
                marks["duration_sec"] + 1e-7,
            )
        patches = [op for op in operations if op["kind"] == "patch_clip"]
        self.assertEqual(len(patches), 3)
        self.assertAlmostEqual(patches[1]["patch"]["fade_in_sec"], 0.012)

        blocked = copy.copy(plan_args)
        blocked.allow_draft = False
        with self.assertRaises(ValueError):
            plan_syllable.plan(blocked)

        # The helper and plan/apply contract use the native 0.1..10 range;
        # accepting a wider range here produces a silent kernel clamp later.
        too_slow = copy.copy(plan_args)
        too_slow.end = anchor + 50.0
        with self.assertRaises(ValueError):
            plan_syllable.plan(too_slow)


if __name__ == "__main__":
    unittest.main()
