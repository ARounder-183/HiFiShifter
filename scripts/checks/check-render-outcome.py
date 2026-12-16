#!/usr/bin/env python3
"""Gate: a terminal render round may not be reported as Deferred (WP-7 / WP-12)."""
from __future__ import annotations

import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ARA = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'render', 'extension', 'ara.rs')
MOD = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'render', 'extension', 'mod.rs')

TERMINAL = ('repeat-suppressed', 'nothing-to-render', 'silence-expected')


def read(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as handle:
        return handle.read()


def main() -> int:
    problems = []
    ara = read(ARA)
    mod = read(MOD)
    for reason in TERMINAL:
        if re.search(r'defer_round\(\s*"' + re.escape(reason) + r'"\s*\)', ara):
            problems.append(f'ara.rs: {reason} must be Ok(PrepareOutcome::Settled), not defer_round')
        if f'settle_round("{reason}"' not in ara:
            problems.append(f'ara.rs: missing settle_round("{reason}")')
    for match in re.finditer(r'RenderOutcome::(Nothing|Silence)', ara):
        window = ara[match.end() : match.end() + 1400]
        if 'defer_round' in window and 'settle_round' not in window:
            problems.append(
                f'ara.rs: RenderOutcome::{match.group(1)} branch still returns Deferred'
            )
    if "Settled(&'static str)" not in mod:
        problems.append('mod.rs: PrepareOutcome::Settled(&str) is missing')
    if 'Self::Published | Self::Settled(_)' not in mod:
        problems.append('mod.rs: clears_dirty() must accept Published and Settled')
    if 'self.settle_round("repeat-suppressed"' not in ara:
        problems.append('ara.rs: repeat-suppressed is not routed through settle_round')
    if problems:
        print('render outcome violations:')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('render outcome gate: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
