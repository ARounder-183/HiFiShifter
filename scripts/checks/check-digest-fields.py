#!/usr/bin/env python3
"""Gate: the user-data digest must never see `revision`.

The digest answers "is this the same user data as the live authority?" and
"has this payload already been merged?". Both questions were answered by
hashing `encode()` bytes, and those bytes contain `revision` -- which we bump
ourselves on every merge. So both answers were always "no": one Ctrl+Z handed
the same component state to all 52 instances and every one of them ran a full
merge (clone the whole `EditState`, walk the host item graph, recompose every
root), followed by 146 render-invalidation requests.

`EditState::user_data_digest()` fixes that by zeroing `revision` in a copy of
the *same* normalised payload `encode()` writes (shared via `archive_payload`),
so the digest describes exactly what would be persisted. Putting `revision`
back in is a one-character edit that no test would catch in a small project --
which is why this is a gate.

Rules (all must hold inside `fn user_data_digest`):
  * it goes through `archive_payload()` -- one stripping rule, not two;
  * it writes `\"revision\"` with the value `0`;
  * it does **not** hash `encode()`.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
STATE = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'state_channel.rs')


def main() -> int:
    raw = read_source(STATE)
    src = strip_comments_and_strings(raw)
    body = function_body(src, 'user_data_digest')
    # The field name is a *string literal*, so it only survives in the raw text.
    body_raw = function_body(raw, 'user_data_digest')
    if body is None or body_raw is None:
        print('state_channel.rs: `fn user_data_digest` is missing')
        return 1
    problems = []
    if 'archive_payload(' not in body:
        problems.append(
            'user_data_digest must build its payload through archive_payload() so the '
            'digest and the archive strip exactly the same fields'
        )
    if '"revision"' not in body_raw or 'from(0)' not in body_raw:
        problems.append(
            'user_data_digest must zero the "revision" field (insert("revision", '
            'Value::from(0)))'
        )
    if re.search(r'\.encode\s*\(', body):
        problems.append(
            'user_data_digest must not hash encode(): those bytes carry revision, and '
            'we bump revision ourselves on every merge'
        )
    if 'archive_payload' not in src:
        problems.append('state_channel.rs: `fn archive_payload` is missing')
    if problems:
        print('the user-data digest must ignore `revision`:')
        for problem in problems:
            print('  ' + problem)
        return 1
    print('user-data digest gate: clean')
    return 0


def function_body(src, name):
    match = re.search(r'\bfn\s+' + re.escape(name) + r'\s*\(', src)
    if match is None:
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
                return src[brace:index]
    return None


if __name__ == '__main__':
    sys.exit(main())
