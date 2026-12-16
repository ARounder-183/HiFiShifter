#!/usr/bin/env python3
"""Gate: only three named functions may write `model_settled`.

`DocumentSession::ready` used to answer three questions at once (model settled /
input readable / may publish), and it had three writers that disagreed about
which one they meant. One of them -- `revoke_snapshots` -- fires on a
*temporary* PCM access revocation, so a render job that had already spent
hundreds of milliseconds read `!ready` at its exit and reported `Conflict: host
model changed` (code 17): the snapshot was dropped, and the waveform and the
audio disappeared together (field session E6).

The flag is now `model_settled` and it has exactly three writers:

  * `prepare_renderers`            -> true   (the model settled);
  * `clear_renderers_locked`       -> false  (the host changed content);
  * `mark_model_unsettled`         -> false  (the graph never mapped at all).

A fourth ad-hoc `store(false)` is a compile error away from nothing: it just
means a fourth definition of "settled", and the next symptom will be a render
that is silently refused for an unrelated reason.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import (  # noqa: E402
    blank_test_modules,
    enclosing_function,
    line_of,
    read_source,
    strip_comments_and_strings,
)

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PLUGIN = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')

ALLOWED = ('prepare_renderers', 'clear_renderers_locked', 'mark_model_unsettled')


def main() -> int:
    problems = []
    seen = set()
    for path in rust_files():
        if is_test_file(path):
            continue
        src = blank_test_modules(strip_comments_and_strings(read_source(path)))
        for match in re.finditer(r'model_settled\s*\.\s*store\s*\(', src):
            name = enclosing_function(src, match.start())
            seen.add(name)
            if name not in ALLOWED:
                rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
                problems.append(
                    f'{rel}:{line_of(src, match.start())}: `model_settled` is written from '
                    f'{name or "<unknown>"}(); only {", ".join(ALLOWED)} may write it'
                )
    for name in ALLOWED:
        if name not in seen:
            problems.append(
                f'anchor missing: no `model_settled.store(...)` inside `{name}` (renamed?)'
            )
    if problems:
        print('only the three named writers may change `model_settled`:')
        for problem in problems:
            print('  ' + problem)
        return 1
    print('model-settled writer gate: clean')
    return 0


def is_test_file(path):
    name = os.path.basename(path)
    return name == 'tests.rs' or name.endswith('_tests.rs')


def rust_files():
    found = []
    for base, dirs, files in os.walk(PLUGIN):
        dirs[:] = [d for d in dirs if d not in ('target', 'third_party', 'node_modules')]
        for name in files:
            if name.endswith('.rs'):
                found.append(os.path.join(base, name))
    return found


if __name__ == '__main__':
    sys.exit(main())
