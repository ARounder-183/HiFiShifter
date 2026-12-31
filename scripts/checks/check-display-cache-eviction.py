#!/usr/bin/env python3
"""Gate: the display-waveform cache may not treat one absent round as a deletion.

`ui_tracks` is a read that can be incomplete: an authorization blip, a folder-child
read failure, or a region that has not been re-sent yet all make an item vanish for
one round. The cache used to `retain` only the ids seen this round, so muting an item
and unmuting it left the clip with no `source_path` -- the only restore path was the
cache itself. The field symptom is a clip that never gets its waveform back until the
project is reloaded.

Rule: `retain_display_waveforms` must (a) consult `inventory_is_complete`, (b) count
consecutive misses against a named threshold, and (c) have a second restore source
that does not come from the cache (`PcmFacts` / `edit_sources`).
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import blank_test_modules, read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PUBLISH_RS = os.path.join(
    REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'editor', 'session', 'publish.rs'
)


def function_body(src, name):
    match = re.search(r'\bfn\s+%s\s*\(' % re.escape(name), src)
    if not match:
        return None
    open_brace = src.find('{', match.end())
    if open_brace < 0:
        return None
    depth = 0
    for index in range(open_brace, len(src)):
        char = src[index]
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return src[open_brace:index + 1]
    return None


def main() -> int:
    problems = []
    src = strip_comments_and_strings(blank_test_modules(read_source(PUBLISH_RS)))
    body = function_body(src, 'retain_display_waveforms')
    if body is None:
        print('display cache gate: FAILED')
        print('  - missing anchor fn retain_display_waveforms(')
        return 1
    for needle, why in (
        ('inventory_is_complete', 'a missing enumeration must not be read as a deletion'),
        ('WAVEFORM_MISS_ROUNDS', 'eviction needs a consecutive-miss threshold'),
        ('PcmFacts', 'restore needs a source that is not the cache itself'),
    ):
        if needle not in body:
            problems.append(f'retain_display_waveforms: missing {needle} -- {why}')
    if problems:
        print('display cache gate: FAILED')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('display cache gate: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
