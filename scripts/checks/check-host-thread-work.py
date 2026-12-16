#!/usr/bin/env python3
"""Gate: host callbacks stay inside the cheap-work whitelist (WP-6 / WP-12)."""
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
    line_of,
    read_source,
    strip_comments_and_strings,
)

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PLUGIN_SRC = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')

# Explicit host-callback entry points. ARA model callbacks are discovered by the
# `AraCallbackGuard::enter(..)` marker so a renamed callback cannot escape the scan.
EXPLICIT = {
    'render/extension/lifecycle.rs': (
        'component_activated',
        'component_deactivated',
        'processing_started',
        'processing_stopped',
    ),
    'render/extension/session.rs': ('encode_state',),
}

# Documented exception: the host calls getState synchronously to encode its save/undo
# snapshot. That path must hold the transaction to produce one consistent document
# view; the lock-order gate already pins its place in the transaction -> workspace
# chain, and the callback ledger measures its cost.
ALLOWED = {
    ('render/extension/session.rs', 'encode_state'),
}

BANNED = (
    (
        re.compile(r'\.transaction\s*\.\s*lock(?:_or_recover(?:_named|_ranked)?)?\s*\('),
        'blocking document.transaction lock (host callbacks may only try_lock)',
    ),
    (
        re.compile(r'\bworkspace_timeline_locked\s*\('),
        'workspace_timeline_locked (a full projection on the host callback)',
    ),
    (
        re.compile(r'\.edits\s*\.\s*lock_or_recover\w*\s*\([^)]*\)\s*\.\s*clone\s*\('),
        'whole-EditState clone',
    ),
    (
        re.compile(r'\.edits\s*\.\s*clone\s*\('),
        'whole-EditState clone',
    ),
    (
        re.compile(r'\bsnapshot_edit_state\s*\('),
        'whole-EditState snapshot',
    ),
)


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


def violations(rel, src):
    found = []
    stripped = blank_test_modules(strip_comments_and_strings(src))
    bodies = []
    if rel == 'ara/model.rs':
        for name, body in functions(stripped):
            if 'AraCallbackGuard::enter(' in body:
                bodies.append((name, body))
        if not bodies:
            found.append('ara/model.rs: no AraCallbackGuard callback found; the scan would be empty')
    for name in EXPLICIT.get(rel, ()):
        body = next((body for fn, body in functions(stripped) if fn == name), None)
        if body is None:
            found.append(f'{rel}: {name} not found; the scan would otherwise skip it')
            continue
        bodies.append((name, body))
    for name, body in bodies:
        if (rel, name) in ALLOWED:
            continue
        for pattern, message in BANNED:
            for match in pattern.finditer(body):
                found.append(
                    f'{rel}:{line_of(stripped, stripped.find(body) + match.start())}: '
                    f'{name} does {message}: {match.group(0).strip()}'
                )
    return found


def self_test():
    clean = '''fn create_playback_region(&mut self) {
    let _callback = AraCallbackGuard::enter("create_playback_region");
    self.session.note_instance_created();
    self.session.region_items_snapshot();
}'''
    if violations('ara/model.rs', clean):
        raise SystemExit('check-host-thread-work: self-test failed (clean callback flagged)')
    planted_tx = '''fn end_editing(&mut self) {
    let _callback = AraCallbackGuard::enter("end_editing");
    let _transaction = self.session.transaction.lock_or_recover_named("document.transaction", rank);
}'''
    if not violations('ara/model.rs', planted_tx):
        raise SystemExit('check-host-thread-work: self-test failed (transaction lock accepted)')
    planted_edits = '''fn begin_editing(&mut self) {
    let _callback = AraCallbackGuard::enter("begin_editing");
    let edits = self.session.edits.lock_or_recover_ranked(rank).clone();
}'''
    if not violations('ara/model.rs', planted_edits):
        raise SystemExit('check-host-thread-work: self-test failed (whole edits clone accepted)')
    planted_workspace = '''fn component_activated(&self) {
    self.session.workspace_timeline_locked();
}'''
    if not violations('render/extension/lifecycle.rs', planted_workspace):
        raise SystemExit('check-host-thread-work: self-test failed (workspace timeline accepted)')
    allowlisted = '''fn encode_state(&self) {
    let _transaction = self.document.transaction.lock_or_recover_named("document.transaction", rank);
}'''
    if violations('render/extension/session.rs', allowlisted):
        raise SystemExit('check-host-thread-work: self-test failed (documented getState exception flagged)')


def main() -> int:
    self_test()
    problems = []
    for rel in ('ara/model.rs', 'render/extension/lifecycle.rs', 'render/extension/session.rs'):
        path = os.path.join(PLUGIN_SRC, *rel.split('/'))
        if not os.path.isfile(path):
            problems.append(f'{rel}: missing')
            continue
        problems.extend(violations(rel, read_source(path)))
    if problems:
        print('host callback work violations:')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('host callback work gate: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
