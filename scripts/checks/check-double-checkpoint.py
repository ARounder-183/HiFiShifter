#!/usr/bin/env python3
"""Gate: one explicit undo group opens and closes exactly one parameter gesture."""
from __future__ import annotations

import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
COMMANDS_RS = os.path.join(
    REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'editor', 'commands.rs'
)


def main() -> int:
    problems = []
    raw = read_source(COMMANDS_RS)
    stripped = strip_comments_and_strings(raw)

    begin = _arm_body(raw, stripped, '"begin_undo_group"')
    end = _arm_body(raw, stripped, '"end_undo_group"')
    if begin is None:
        problems.append('editor/commands.rs: no "begin_undo_group" arm -- anchor lost')
    if end is None:
        problems.append('editor/commands.rs: no "end_undo_group" arm -- anchor lost')

    if begin is not None:
        if len(re.findall(r'\bsession\s*\.\s*begin_undo_group\s*\(', begin)) != 1:
            problems.append(
                'begin_undo_group must open exactly one ParamHistory gesture via session.begin_undo_group(..)'
            )
        if 'checkpoint_authority_step' in begin:
            problems.append(
                'begin_undo_group must not call checkpoint_authority_step anymore; the gesture itself is the checkpoint'
            )
        if re.search(r'history\s*::\s*checkpoint\s*\(', begin):
            problems.append(
                'begin_undo_group must not push a timeline checkpoint as well -- that is the old two-steps-per-gesture bug'
            )

    if end is not None:
        if len(re.findall(r'\bsession\s*\.\s*end_undo_group\s*\(', end)) != 1:
            problems.append('end_undo_group must close the ParamHistory gesture via session.end_undo_group()')
        if 'suppress_history' in end:
            problems.append(
                'end_undo_group still mentions suppress_history; that boolean was retired in favour of the gesture state'
            )

    if 'suppress_history' in stripped:
        problems.append(
            'suppress_history is retired; a second boolean silently merges independent gestures'
        )

    if problems:
        print('one explicit undo group must be exactly one gesture:')
        for problem in problems:
            print('  ' + problem)
        print()
        print('See docs/plans/2026-12-15-reaper-ara-undo-granularity-param-flicker-and-batch-freeze.md (WP-3/WP-4).')
        return 1

    print('double checkpoint gate: clean')
    return 0


def _arm_body(raw, stripped, literal):
    """Body of the `literal => { ... }` match arm, located in the raw text."""
    index = raw.find(literal)
    if index == -1:
        return None
    brace = stripped.find('{', index + len(literal))
    if brace == -1:
        return None
    depth = 0
    for position in range(brace, len(stripped)):
        if stripped[position] == '{':
            depth += 1
        elif stripped[position] == '}':
            depth -= 1
            if depth == 0:
                return stripped[brace:position]
    return None


if __name__ == '__main__':
    sys.exit(main())
