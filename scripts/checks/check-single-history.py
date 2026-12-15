#!/usr/bin/env python3
"""Gate: there is exactly one parameter history (WP-4 / WP-12)."""
from __future__ import annotations

import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import blank_test_modules, line_of, read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PLUGIN_SRC = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')
BANNED = re.compile(r'\b(authority_history|block_edit_history|param_positions|undo_journal|suppress_history)\b')


def main() -> int:
    problems = []
    old_journal = os.path.join(PLUGIN_SRC, 'render', 'undo_journal.rs')
    if os.path.exists(old_journal):
        problems.append('render/undo_journal.rs is back; ParamHistory is the only parameter history')
    param_history = os.path.join(PLUGIN_SRC, 'render', 'param_history.rs')
    if not os.path.exists(param_history):
        problems.append('render/param_history.rs is missing')
    for root, dirs, files in os.walk(PLUGIN_SRC):
        dirs[:] = [d for d in dirs if d not in ('target', 'third_party')]
        for name in files:
            if not name.endswith('.rs'):
                continue
            path = os.path.join(root, name)
            raw = read_source(path)
            stripped = blank_test_modules(strip_comments_and_strings(raw))
            rel = os.path.relpath(path, PLUGIN_SRC).replace(os.sep, '/')
            for match in BANNED.finditer(stripped):
                problems.append(
                    f'{rel}:{line_of(stripped, match.start())}: retired history structure '
                    f'{match.group(1)!r} is back; keep one ParamHistory'
                )
    doc = read_source(os.path.join(PLUGIN_SRC, 'render', 'document.rs'))
    if 'pub(crate) param_history: Mutex<crate::render::param_history::ParamHistory>' not in doc:
        problems.append('DocumentSession no longer owns the single param_history field')
    if problems:
        print('parameter history is no longer single:')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('single history gate: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
