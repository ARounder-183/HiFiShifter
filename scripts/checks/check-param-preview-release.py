#!/usr/bin/env python3
"""Gate: the parameter preview may only retire on a fail-closed proof (WP-8 / WP-12)."""
from __future__ import annotations

import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
FRONTEND = os.path.join(REPO_ROOT, 'frontend', 'src')
PIANO = os.path.join(FRONTEND, 'components', 'layout', 'pianoRoll')

# Direct clears are only legal on failure / scope switch / timeout, or behind
# the block-handoff's own fail-closed isParamBlockAuthorityVisible proof.
ALLOWED_CLEAR_FILES = {
    'useLiveParamEditing.ts',
    'usePianoRollPanelModel.tsx',
    'useParamBlockDragHandoff.ts',
}


def read(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as handle:
        return handle.read()


def strip_ts_comments(text):
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
    text = re.sub(r'//[^\n]*', '', text)
    return text


def main() -> int:
    problems = []
    for root, dirs, files in os.walk(PIANO):
        dirs[:] = [d for d in dirs if d not in ('node_modules', 'dist')]
        for name in files:
            if not (name.endswith('.ts') or name.endswith('.tsx')):
                continue
            path = os.path.join(root, name)
            text = strip_ts_comments(read(path))
            if 'clearLiveEditOverride()' not in text:
                continue
            if name not in ALLOWED_CLEAR_FILES:
                problems.append(f'{name}: calls clearLiveEditOverride() outside the allowlisted fail-closed paths')
    live = read(os.path.join(PIANO, 'useLiveParamEditing.ts'))
    for needle in (
        'authoritySnapshot.requestSeq > ticket.requestSeqAtCommit',
        'authoritySnapshot.curveRevision >= ticket.curveRevisionAtCommit',
        'paramViewContainsCommittedSegments',
        'liveEditCaughtUp',
    ):
        if needle not in live:
            problems.append(f'useLiveParamEditing.ts: missing fail-closed condition {needle!r}')
    blocks = read(os.path.join(PIANO, 'paramBlocks.ts'))
    if 'firstIndex > lastIndex' not in blocks or 'return false' not in blocks:
        problems.append('paramBlocks.ts: paramViewContainsCommittedSegments must fail closed on an empty sample grid')
    stroke = read(os.path.join(PIANO, 'strokeBuffer.ts'))
    if 'coversAnySampledFrame' not in stroke or 'liveEditCaughtUp' not in stroke:
        problems.append('strokeBuffer.ts: liveEditCaughtUp must require sampled-frame coverage')
    handoff = read(os.path.join(PIANO, 'useParamBlockDragHandoff.ts'))
    if 'isParamBlockAuthorityVisible' not in handoff or 'if (!curveSettled' not in handoff:
        problems.append('useParamBlockDragHandoff.ts: the success clear is no longer guarded by isParamBlockAuthorityVisible')
    data = read(os.path.join(PIANO, 'usePianoRollData.ts'))
    if 'lastCommitWatermarkRef' not in data or 'requestSeq <= lastCommitWatermarkRef.current' not in data:
        problems.append('usePianoRollData.ts: old pre-commit responses must be rejected by lastCommitWatermarkRef')
    if problems:
        print('parameter preview release violations:')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('parameter preview release gate: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
