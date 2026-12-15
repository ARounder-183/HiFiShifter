#!/usr/bin/env python3
"""Gate: every kernel gesture commit settles the bulk snapshot before it reads state (WP-9 / WP-12)."""
from __future__ import annotations

import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HOOKS = os.path.join(REPO_ROOT, 'frontend', 'src', 'components', 'layout', 'timeline', 'hooks')
HELPER = os.path.join(REPO_ROOT, 'frontend', 'src', 'features', 'session', 'commitBulkAtGestureEnd.ts')

REQUIRED = {
    'useTimelineKernelTrim.ts': 3,
    'useTimelineKernelFade.ts': 1,
    'useTimelineKernelGainCrossfade.ts': 2,
    'useTimelineClipActions.ts': 1,
    'autoCrossfade.ts': 1,
}


def read(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as handle:
        return handle.read()


def main() -> int:
    problems = []
    helper = read(HELPER)
    for needle in ('settlesGesture: true', 'timelineRevision', 'gesture snapshot not settled', '.unwrap()'):
        if needle not in helper:
            problems.append(f'commitBulkAtGestureEnd.ts: missing {needle!r}')
    for name in os.listdir(HOOKS):
        if not name.endswith('.ts'):
            continue
        if 'Kernel' not in name and name != 'autoCrossfade.ts':
            continue
        text = read(os.path.join(HOOKS, name))
        for match in re.finditer(r'setClipsStateBulkRemote\s*\(', text):
            window = text[match.start() : match.start() + 1400]
            if 'settlesGesture: true' not in window:
                line = text.count('\n', 0, match.start()) + 1
                problems.append(
                    f'{name}:{line}: direct setClipsStateBulkRemote call without settlesGesture: true '
                    '(use commitBulkAtGestureEnd)'
                )
    for name, minimum in REQUIRED.items():
        text = read(os.path.join(HOOKS, name))
        count = len(re.findall(r'commitBulkAtGestureEnd\s*\(', text))
        if count < minimum:
            problems.append(
                f'{name}: expected at least {minimum} commitBulkAtGestureEnd call(s), found {count}'
            )
    seek = read(os.path.join(HOOKS, 'useTimelineKernelSeekDrag.ts'))
    if 'commitBulkAtGestureEnd(' not in seek:
        problems.append('useTimelineKernelSeekDrag.ts: the slip commit no longer settles through commitBulkAtGestureEnd')
    if 'setClipsStateBulkRemote(' in seek:
        problems.append('useTimelineKernelSeekDrag.ts: direct setClipsStateBulkRemote dispatch is back; use commitBulkAtGestureEnd')
    if 'Slip 是**唯一**' in seek:
        problems.append('useTimelineKernelSeekDrag.ts: the stale "Slip is the only" comment is back')
    if problems:
        print('gesture settle violations:')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('gesture settle gate: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
