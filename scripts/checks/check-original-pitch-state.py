#!/usr/bin/env python3
"""Gate: the original-pitch tri-state is **derived**, and the layout key has one writer.

The tri-state (Absent / Stale / Ready) used to be a stored field on
`TrackParamsState`. Nothing maintained it: `RootBaseline::display()` rebuilds that
struct with `..Default::default()` on every display composition, so the field was
reset to Absent each round and the frontend never drew the dashed original-pitch
line at all. A second, independent defect: two non-assemblers stamped a *current*
layout key onto a curve assembled for an *older* layout, so `build_pitch_job`
believed the curve was up to date and the only reassembly path was short-circuited
forever.

Neither is a compile error, so they are gates.

Rules:
  1. no `pitch_state` field or assignment may exist -- the tri-state is a pure
     function of (curve, content key, layout key, current layout);
  2. `pitch_layout_key = Some(` may only appear inside `editor/pitch_ledger.rs`
     (the assembler) -- a key written anywhere else is a curve/key mismatch;
  3. every `orig_state:` in a payload must come from `original_pitch_state(` or
     `pitch_ledger::state_of(` -- a literal would drift from the derivation.

Every anchor must be found; a renamed function would otherwise make this gate scan
an empty set and print clean, which is the worst failure mode a static gate has.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import blank_test_modules, line_of, read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
BACKEND = os.path.join(REPO_ROOT, 'backend')
LEDGER = os.path.join(BACKEND, 'hifishifter-kernel', 'src', 'editor', 'pitch_ledger.rs')

STATE_FIELD = re.compile(r"\bpitch_state\b")
LAYOUT_WRITE = re.compile(r"pitch_layout_key\s*=\s*Some\s*\(")
ORIG_STATE = re.compile(r"orig_state\s*:")


def main() -> int:
    problems = []
    if not os.path.exists(LEDGER):
        print("original-pitch gate: FAILED")
        print("  - missing editor/pitch_ledger.rs: the single assembler is gone")
        return 1

    ledger_src = strip_comments_and_strings(read_source(LEDGER))
    for anchor in ("pub fn original_pitch_state(", "pub fn apply_assembled_pitch(",
                   "pub fn invalidate_layout(", "pub struct PitchLedger"):
        if anchor not in ledger_src:
            problems.append(f"pitch_ledger.rs: missing anchor {anchor!r}")

    for path in _rust_files():
        raw = read_source(path)
        src = strip_comments_and_strings(blank_test_modules(raw))
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, "/")

        for match in STATE_FIELD.finditer(src):
            problems.append(
                f"{rel}:{line_of(src, match.start())}: a stored `pitch_state` is back; "
                "the tri-state must be derived from the curve and the two keys"
            )

        for match in LAYOUT_WRITE.finditer(src):
            if os.path.abspath(path) != os.path.abspath(LEDGER):
                problems.append(
                    f"{rel}:{line_of(src, match.start())}: writes pitch_layout_key outside "
                    "the assembler; a key written next to a curve it does not belong to "
                    "freezes the reference line forever"
                )

        for match in ORIG_STATE.finditer(src):
            tail = src[match.end():match.end() + 400]
            # `orig_state: None` is the honest "this parameter has no reference"
            # (every non-pitch parameter). Only a *value* has to be derived.
            if tail.lstrip().startswith("None") or tail.lstrip().startswith("Option<"):
                continue
            if "original_pitch_state(" in tail or "state_of(" in tail:
                continue
            problems.append(
                f"{rel}:{line_of(src, match.start())}: orig_state is not derived; "
                "it must come from original_pitch_state() / pitch_ledger::state_of()"
            )

    if problems:
        print("original-pitch gate: FAILED")
        for problem in problems:
            print("  - " + problem)
        return 1
    print("original-pitch gate: ok")
    return 0


def _rust_files():
    found = []
    for base, dirs, files in os.walk(BACKEND):
        dirs[:] = [d for d in dirs if d not in ('target', 'third_party', 'node_modules')]
        for name in files:
            if name.endswith('.rs'):
                found.append(os.path.join(base, name))
    return found


if __name__ == '__main__':
    sys.exit(main())
