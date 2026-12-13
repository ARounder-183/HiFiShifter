#!/usr/bin/env python3
"""Gate: `pitch_orig_key = None` may not mean "please reassemble".

The original-pitch key answers exactly one question: does the curve I hold
describe the content that is on the timeline now? Three different intents used
to be encoded as `None`, and their correct handling is opposite:

  * no curve at all            -> the render gate must wait (`Absent`)
  * curve is for an old layout -> draw it, render it, replace it next round (`Stale`)
  * curve is for other content -> do not use it (`Absent`)

When a pure layout change (move / stretch / split) cleared the content key, the
render gate waited for an analysis that was not even scheduled, and the reference
line went grey. Nothing about that is a compile error, so it is a gate.

Rule: in the pitch pipeline, every `pitch_orig_key = None` must sit next to an
`OriginalPitchState::Absent` assignment (the two statements the `Absent` state
consists of). Marking a layout change must touch `pitch_layout_key` instead.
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
KERNEL = os.path.join(REPO_ROOT, 'backend', 'hifishifter-kernel', 'src')
PLUGIN = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')

SCANNED = (
    os.path.join(KERNEL, 'pitch_analysis', 'schedule.rs'),
    os.path.join(KERNEL, 'state', 'params.rs'),
    os.path.join(PLUGIN, 'editor', 'session', 'analysis.rs'),
)

CLEAR = re.compile(r'pitch_orig_key\s*=\s*None')
ABSENT = 'OriginalPitchState::Absent'
WINDOW = 6


def main() -> int:
    problems = []
    for path in SCANNED:
        if not os.path.exists(path):
            problems.append(f'missing file: {path}')
            continue
        raw = read_source(path)
        src = strip_comments_and_strings(blank_test_modules(raw))
        lines = src.split(chr(10))
        for match in CLEAR.finditer(src):
            line = line_of(src, match.start())
            low = max(0, line - 1 - WINDOW)
            high = min(len(lines), line + WINDOW)
            if ABSENT not in chr(10).join(lines[low:high]):
                problems.append(
                    f'{os.path.relpath(path, REPO_ROOT)}:{line}: clears pitch_orig_key '
                    'without marking OriginalPitchState::Absent -- a layout change '
                    'must invalidate pitch_layout_key instead'
                )

    if problems:
        print('original-pitch state gate: FAILED')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('original-pitch state gate: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
