#!/usr/bin/env python3
"""Gate: authority writes stay inside the explicit document transaction methods (WP-4 / WP-12)."""
from __future__ import annotations

import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import blank_test_modules, enclosing_function, line_of, read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PLUGIN_SRC = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')

# Explicit authority-apply entry points. Anything else that mutates the live
# edit authority is a second writer and must be routed through ParamHistory.
ALLOWED = {
    ('render/document.rs', 'replace_authority_with_edits'),
    ('render/document.rs', 'commit_param_block_edits'),
    ('render/document.rs', 'write_authority_range'),
    ('render/document.rs', 'restore_authority_range'),
    ('render/document.rs', 'reconcile_parameter_geometry_locked'),
    ('render/document.rs', 'merge_partial_restores'),
    ('render/document.rs', 'accept_workspace_edits_with_groups'),
    ('render/document.rs', 'merge_restore_locked'),
    ('host/reaper/clipboard.rs', 'execute_paste'),
}

MUTATIONS = [
    re.compile(r'edits\.authority\s*=(?!=)'),
    re.compile(r'edits\.authority\.(?:write_range|restore_range|place_runs_from_window|sanitize|remap_roots|retain_roots|adopt_legacy_display)\s*\('),
    re.compile(r'edits\.authority\.roots\s*\.(?:insert|remove|retain|clear|extend)\s*\('),
    re.compile(r'&mut\s+edits\.authority'),
    re.compile(r'\*\s*edits\s*=(?!=)'),
]


def main() -> int:
    problems = []
    for root, dirs, files in os.walk(PLUGIN_SRC):
        dirs[:] = [d for d in dirs if d not in ('target', 'third_party')]
        for name in files:
            if not name.endswith('.rs'):
                continue
            path = os.path.join(root, name)
            raw = read_source(path)
            stripped = blank_test_modules(strip_comments_and_strings(raw))
            rel = os.path.relpath(path, PLUGIN_SRC).replace(os.sep, '/')
            for pattern in MUTATIONS:
                for match in pattern.finditer(stripped):
                    function = enclosing_function(stripped, match.start())
                    if rel == 'render/param_history.rs':
                        continue
                    if (rel, function) in ALLOWED:
                        continue
                    problems.append(
                        f'{rel}:{line_of(stripped, match.start())}: {function or "<top-level>"} '
                        f'mutates edits.authority outside the documented writer: {match.group(0).strip()}'
                    )
    if problems:
        print('authority writer violations:')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('authority writer gate: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
