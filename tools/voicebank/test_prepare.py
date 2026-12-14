"""Run from repo root: python -m unittest discover -s tools/voicebank."""

import argparse
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import prepare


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
        with wave.open(str(self.audio), "wb") as w:
            w.setparams((1, 2, sr, 0, "NONE", "not compressed"))
            w.writeframes((samples * 32767).astype("<i2").tobytes())

    def tearDown(self):
        self.tmp.cleanup()

    def args(self):
        return argparse.Namespace(
            input=self.source,
            output=self.root / "bank",
            name="test",
            transcripts=None,
            alignment_dir=None,
        )

    def test_filename_and_draft_invariants(self):
        self.assertEqual(prepare.prepare(self.args()), 0)
        d = json.loads((self.root / "bank/xkatax.marks.json").read_text("utf-8"))
        self.assertEqual(d["text"], "kata")
        self.assertEqual([s["label"] for s in d["syllables"]], ["ka", "ta"])
        self.assertEqual(len(d["phones"]), 4)
        self.assertTrue(d["warnings"])
        self.assertEqual(d["automatic"]["phones"], d["phones"])
        for p in d["phones"]:
            self.assertTrue(0 <= p["start"] < p["end"] <= d["duration"])
        self.assertGreater(d["phones"][0]["start"], 0)
        self.assertNotAlmostEqual(
            d["phones"][0]["end"] - d["phones"][0]["start"],
            d["phones"][1]["end"] - d["phones"][1]["start"],
        )

    def test_rerun_preserves_manual_bytes_and_audio(self):
        args = self.args()
        prepare.prepare(args)
        marks = args.output / "xkatax.marks.json"
        d = json.loads(marks.read_text("utf-8"))
        d.update(source="manual", review="disabled", tags=["soft"])
        d["phones"][0]["end"] -= 0.005
        marks.write_text(json.dumps(d), encoding="utf-8")
        before = marks.read_bytes()
        audio = (args.output / self.audio.name).read_bytes()
        prepare.prepare(args)
        self.assertEqual(before, marks.read_bytes())
        self.assertEqual(audio, (args.output / self.audio.name).read_bytes())

    def test_external_alignment_and_bounds(self):
        args = self.args()
        args.alignment_dir = self.root / "aligned"
        args.alignment_dir.mkdir()
        path = args.alignment_dir / "xkatax.phones.json"
        aligned = [
            {"label": label, "start": start, "end": end}
            for label, start, end in [
                ("k", 0.1, 0.18),
                ("a", 0.18, 0.58),
                ("t", 0.58, 0.68),
                ("a", 0.68, 1.28),
            ]
        ]
        path.write_text(json.dumps(aligned), encoding="utf-8")
        self.assertEqual(prepare.prepare(args), 0)
        d = json.loads((args.output / "xkatax.marks.json").read_text("utf-8"))
        self.assertEqual(d["warnings"], [])
        self.assertEqual(d["phones"][2]["start"], 0.58)
        aligned[-1]["end"] = 999
        samples, sr = prepare.read_wav(self.audio)
        with self.assertRaises(ValueError):
            prepare.document(samples, sr, "kata", aligned)

    def test_invalid_plan_never_exports_partial_phrases(self):
        plan = self.root / "plan.json"
        plan.write_text(
            json.dumps(
                [
                    {"start": 0, "end": 0.5, "text": "ka"},
                    {"start": 0.5, "end": 999, "text": "ta"},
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
        self.assertFalse(list(output.glob("*.wav")))


if __name__ == "__main__":
    unittest.main()
