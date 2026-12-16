#!/usr/bin/env python3
"""Gate: the document lock graph stays acyclic and short-lived (WP-5 / WP-12)."""
from __future__ import annotations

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
PLUGIN_SRC = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')
CORE_SRC = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin-core', 'src')

# Functions that legitimately hold document.transaction and then ask for the
# workspace timeline. The timeline read is snapshot-based now, so this is a
# bounded, documented list rather than a free-for-all.
ALLOWED_TRANSACTION_WORKSPACE = {
    ('render/document.rs', 'workspace_view'),
    ('render/document.rs', 'selected_source_parameters'),
    ('render/document.rs', 'workspace_snapshot'),
    ('render/document.rs', 'accept_workspace_edits_with_groups'),
    ('render/document.rs', 'apply_workspace_edits_with_progress'),
    ('render/document.rs', 'replace_authority_with_edits'),
    ('render/document.rs', 'read_authority_frames'),
    ('render/document.rs', 'commit_param_block_edits'),
    ('render/document.rs', 'write_authority_range'),
    ('render/document.rs', 'restore_authority_range'),
    ('render/document.rs', 'reconcile_parameter_geometry'),
    ('render/document.rs', 'reconcile_parameter_geometry_locked'),
    ('render/document.rs', 'prepare_renderers'),
    ('render/document.rs', 'refresh_workspace_tracks_locked'),
    ('editor/workspace.rs', 'private_parameter_views'),
    ('editor/workspace.rs', 'workspace_timeline'),
    ('render/extension/session.rs', 'encode_state'),
}

UNRANKED = re.compile(
    r'\.(transaction|edits|timeline|ui_tracks|region_items)\.lock_or_recover\(\)'
)


def sources():
    for base in (PLUGIN_SRC, CORE_SRC):
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ('target', 'third_party')]
            for name in files:
                if name.endswith('.rs'):
                    yield os.path.join(root, name)


def functions(src):
    for match in re.finditer(r'\bfn\s+(\w+)\s*(?:<[^>]*>)?\s*\(', src):
        brace = src.find('{', match.end())
        if brace == -1:
            continue
        depth = 0
        for index in range(brace, len(src)):
            if src[index] == '{':
                depth += 1
            elif src[index] == '}':
                depth -= 1
                if depth == 0:
                    yield match.group(1), src[brace:index + 1]
                    break


def main() -> int:
    problems = []
    checked = 0
    for path in sources():
        raw = read_source(path)
        stripped = blank_test_modules(strip_comments_and_strings(raw))
        if os.path.commonpath([path, PLUGIN_SRC]) == PLUGIN_SRC:
            rel = os.path.relpath(path, PLUGIN_SRC).replace(os.sep, '/')
        else:
            rel = 'core/' + os.path.relpath(path, CORE_SRC).replace(os.sep, '/')
        if 'ui_tracks_guard' in stripped:
            for match in re.finditer(r'ui_tracks_guard', stripped):
                problems.append(
                    f'{rel}:{line_of(stripped, match.start())}: ui_tracks_guard is retired; '
                    'take an Arc snapshot with ui_tracks_snapshot()'
                )
        for match in UNRANKED.finditer(stripped):
            problems.append(
                f'{rel}:{line_of(stripped, match.start())}: unranked {match.group(0)} -- '
                'use lock_or_recover_ranked(...)'
            )
        for name, body in functions(stripped):
            checked += 1
            holds_transaction = 'DOCUMENT_TRANSACTION' in body or '.transaction.lock' in body
            reads_workspace = (
                'workspace_timeline_locked' in body
                or 'refresh_workspace_tracks_locked' in body
            )
            if holds_transaction and reads_workspace:
                if (rel, name) not in ALLOWED_TRANSACTION_WORKSPACE:
                    problems.append(
                        f'{rel}: function {name} holds document.transaction and calls the '
                        'workspace timeline; add it to the documented allowlist only if the '
                        'call is snapshot-based'
                    )
    if problems:
        print('document lock order violations:')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print(f'document lock order gate: clean ({checked} functions checked)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
