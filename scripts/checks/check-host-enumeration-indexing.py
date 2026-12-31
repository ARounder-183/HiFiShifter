#!/usr/bin/env python3
"""Gate: host enumeration must be total -- never index a host-derived table.

The UI inventory walks a live host project. Every read can fail mid-enumeration
because the host revokes sample access or reassigns regions while we walk:
REAPER spawns one plug-in instance per playback region, so an assignment flap in
one instance revokes the enumeration of another. When every take read fails the
take table is empty -- and a bare `takes[bound_index]` index panics. The reference
session had 40 of those in 136 seconds, each one truncating a whole enumeration
half-way.

Invariant I4: enumeration is a total function. A failed read produces 'this row
is degraded or skipped', never a panic and never 'the whole inventory is gone'.

Rule: in the host enumeration modules (test code excluded), the take table and
the item table are only read through `.get(..)` with an explicit degraded branch.
When an index really is provably in bounds, put a reason-bearing
`allow(host-enumeration-indexing)` comment on the line above it.

Modeled on check-ffi-guards.py: same exit style, and it proves it can still fail
(a self-test on a synthetic fixture) before trusting its own verdict.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PLUGIN_HOST = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'host', 'reaper')

SCANNED_FILES = ['ui_inventory.rs', 'media.rs', 'take_chunk.rs', 'item_chunk.rs']

# The two tables the enumeration walk builds from host reads. Everything else in
# these files is string parsing over a project chunk, where an index is bounded by
# its own split and a failure is a malformed chunk, not a revoked enumeration.
HOST_TABLE_INDEX_RE = re.compile(r'\b(takes|items)\s*\[\s*[^\]]+?\s*\]')


def strip_comments_and_strings(src):
    """Blank out comments and string literals (a doc comment that mentions
    `takes[bound_index]` must not trip the gate)."""
    out = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            j = src.find('\n', i)
            j = n if j == -1 else j
            out.append(' ' * (j - i))
            i = j
            continue
        if c == '/' and i + 1 < n and src[i + 1] == '*':
            j = src.find('*/', i + 2)
            j = n if j == -1 else j + 2
            out.append(''.join(ch if ch == '\n' else ' ' for ch in src[i:j]))
            i = j
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if src[j] == '\\':
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(''.join(ch if ch == '\n' else ' ' for ch in src[i:j]))
            i = j
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def strip_test_modules(src):
    """Blank `#[cfg(test)] mod ...` bodies: test fixtures index their own Vecs
    freely, and a gate that red-lights fixtures is a gate nobody keeps green."""
    lines = src.splitlines(keepends=True)
    out = []
    skipping = False
    depth = 0
    pending = False
    for line in lines:
        if not skipping and line.strip() == '#[cfg(test)]':
            pending = True
            out.append('\n' if line.endswith('\n') else '')
            continue
        if pending and not skipping:
            if re.match(r'\s*(pub\(crate\)\s+)?mod\s+\w+\s*\{', line):
                skipping = True
                depth = line.count('{') - line.count('}')
                pending = False
                out.append('\n' if line.endswith('\n') else '')
                continue
            pending = False
        if skipping:
            depth += line.count('{') - line.count('}')
            if depth <= 0:
                skipping = False
            out.append('\n' if line.endswith('\n') else '')
            continue
        out.append(line)
    return ''.join(out)


def violations(text):
    code = strip_test_modules(strip_comments_and_strings(text))
    raw_lines = strip_test_modules(text).splitlines()
    found = []
    allow_next = False
    for index, line in enumerate(code.splitlines()):
        raw = raw_lines[index] if index < len(raw_lines) else ''
        if 'allow(host-enumeration-indexing)' in raw:
            allow_next = True
            continue
        if allow_next:
            allow_next = False
            continue
        for match in HOST_TABLE_INDEX_RE.finditer(line):
            found.append((index + 1, match.group(0).strip()))
    return found


def self_test():
    """A gate that cannot fail is decoration: prove it still catches the exact
    shape that crashed, still ignores test fixtures, and honours the allow
    comment."""
    if not violations('let g = takes[bound_index].0.geometry.clone();'):
        raise SystemExit('check-host-enumeration-indexing: self-test failed (bare take index not caught)')
    if not violations('let g = items[bound_index].geometry.clone();'):
        raise SystemExit('check-host-enumeration-indexing: self-test failed (bare item index not caught)')
    if violations('let g = takes.get(bound_index);'):
        raise SystemExit('check-host-enumeration-indexing: self-test failed (.get flagged)')
    fixture = '#[cfg(test)]\nmod tests {\n    fn f() { let _ = items[0]; }\n}\n'
    if violations(fixture):
        raise SystemExit('check-host-enumeration-indexing: self-test failed (test module flagged)')
    allowed = '// allow(host-enumeration-indexing): fixed shape\nlet x = takes[0];'
    if violations(allowed):
        raise SystemExit('check-host-enumeration-indexing: self-test failed (allow comment ignored)')


def main():
    self_test()
    failures = []
    scanned = 0
    for name in SCANNED_FILES:
        path = os.path.join(PLUGIN_HOST, name)
        if not os.path.isfile(path):
            failures.append(f'{name}: missing (the gate would otherwise scan nothing)')
            continue
        scanned += 1
        with open(path, encoding='utf-8') as handle:
            text = handle.read()
        for line_no, snippet in violations(text):
            failures.append(f'{name}:{line_no}: unchecked host-table index: {snippet}')
    if scanned == 0:
        raise SystemExit('check-host-enumeration-indexing: no files scanned')
    if failures:
        print('host enumeration indexing violations:')
        for failure in failures:
            print(f'  {failure}')
        print('')
        print('Host enumeration must be total: use .get(..) plus an explicit degraded branch,')
        print('or add a reason-bearing allow comment when the index is provably in bounds.')
        return 1
    print(f'host enumeration indexing: {scanned} file(s) clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
