#!/usr/bin/env python3
"""Gate: the assembly must not re-run for inputs it has already consumed (WP-4).

Why this exists
---------------
`end_editing` calls `rebuild_timeline_locked` twice. The second call was written when
the inventory refresh still happened between them; it does not any more, so the second
call received byte-identical inputs and re-assembled the whole timeline anyway --
O(items x regions) of pure CPU, on the host's main thread, while the user did nothing.

The early-out is two conditions on facts that already exist (assembly_dirty and
assembly_consumed). Deleting it compiles, changes no answer, and only makes the host
thread busy again. Hence a gate.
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
DOCUMENT = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'render',
                        'document.rs')


def function_body(src, name):
    match = re.search(r'\bfn\s+' + re.escape(name) + r'\b', src)
    if not match:
        return None
    brace = src.find('{', match.end())
    if brace == -1:
        return None
    depth = 0
    for index in range(brace, len(src)):
        if src[index] == '{':
            depth += 1
        elif src[index] == '}':
            depth -= 1
            if depth == 0:
                return src[brace:index + 1]
    return None


def main() -> int:
    problems = []
    if not os.path.exists(DOCUMENT):
        print('assembly early-out gate: FAILED')
        print('  - missing file: ' + DOCUMENT)
        return 1
    src = strip_comments_and_strings(blank_test_modules(read_source(DOCUMENT)))
    body = function_body(src, 'rebuild_timeline_locked')
    if body is None:
        print('assembly early-out gate: FAILED')
        print('  - rebuild_timeline_locked not found')
        return 1

    for needle, message in (
        ('assembly_dirty',
         'rebuild_timeline_locked must check assembly_dirty before it re-assembles: '
         '"nobody registered a change" is the first half of "nothing to do"'),
        ('assembly_consumed',
         'rebuild_timeline_locked must compare against assembly_consumed: the input '
         'generation pair is what says "these are the inputs already published"'),
    ):
        if needle not in body:
            problems.append(message)

    dirty_at = body.find('assembly_dirty')
    model_at = body.find('ara_model_seen')
    if dirty_at == -1 or (model_at != -1 and dirty_at > model_at):
        problems.append('the "no new inputs" early-out must come first: if it sits after '
                        'ara_model_seen the expensive path is already running')

    if problems:
        print('assembly early-out gate: FAILED')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('assembly early-out gate: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
