#!/usr/bin/env python3
"""Gate: the document-level geometry revision may only move on a document-level fact.

REAPER creates one ARA instance per playback region (53 in the reference session).
Every instance independently noticed that its own geometry cache had changed -- the
predicate includes the model generation -- and each one bumped the **document**
revision. The editor therefore reloaded its whole timeline several times per second:
projection epoch grew 2031 in six minutes with nobody touching the project, and the
GUI received 306 KB/s of payload.

Rule: `refresh_host_geometry` (an instance-level path) must not touch
`ui_geometry_revision` directly; it goes through `note_document_geometry_changed`,
which collapses one model generation into one bump.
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
BINDING_RS = os.path.join(
    REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'render', 'extension', 'binding.rs'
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
    src = strip_comments_and_strings(blank_test_modules(read_source(BINDING_RS)))
    body = function_body(src, 'refresh_host_geometry')
    if body is None:
        print('document scoped revisions gate: FAILED')
        print('  - missing anchor refresh_host_geometry(')
        return 1
    problems = []
    if re.search(r'ui_geometry_revision\s*\.\s*fetch_add', body):
        problems.append(
            'refresh_host_geometry: bumps the document revision directly -- one '
            'instance change must not reload every other instance'
        )
    if 'note_document_geometry_changed' not in body:
        problems.append(
            'refresh_host_geometry: does not call note_document_geometry_changed -- '
            'the document revision would never move on a real geometry change'
        )
    if problems:
        print('document scoped revisions gate: FAILED')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('document scoped revisions gate: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
