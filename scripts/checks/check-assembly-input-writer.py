#!/usr/bin/env python3
"""Gate: the assembly inputs have exactly one writer.

`region_rows` / `region_tracks` are the ARA half of the timeline assembly's input.
The assembler decides whether to re-run by comparing the *pair of generation
counters* (`ui_tracks_stamp`, `region_rows_stamp`) it consumed last time against
the current ones, so "write the table" and "bump the generation" and "mark the
assembly dirty" have to be one indivisible act.

They used to be three separate statements in the model-remap path, and the
"mark dirty" one was missing entirely. The shape that falls through is: the host
moves or splits one item, the region table is rebuilt, the item geometry does not
change, so nothing else notices -- the clips keep the placeholder they were born
with (no `source_path`), the placeholder counts as "waiting for host audio", and
that count pushes the host-audio readout back to "waiting". A self-locking loop
that looks exactly like "the host has not delivered anything yet".

So there is one writer, `DocumentSession::replace_region_rows`, and one
test-only escape hatch for the case that has to express "the table changed but
nothing registered it".

Reverse-verification: deleting either call site, or adding a second
`region_rows.lock_or_recover() = ...` anywhere else, fails with a line number.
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

# The only functions allowed to write the inputs / bump the generation.
ALLOWED = ('replace_region_rows', 'install_region_rows_unmarked')

INPUTS = ('region_rows', 'region_tracks')
# Any of these right after `lock_or_recover()` is a mutation of the guarded table.
MUTATORS = ('=', '.push(', '.extend(', '.clear(', '.retain(', '.insert(', '.remove(', '.sort')

WRITE = re.compile(
    r'\b(region_rows|region_tracks)\s*\.\s*lock_or_recover\s*\(\s*\)\s*(\.\s*(push|extend|clear|retain|insert|remove|sort)\s*\(|=)'
)
STAMP = re.compile(r'\bregion_rows_stamp\s*\.\s*fetch_add\s*\(')


def main() -> int:
    problems = []
    seen = set()
    for path in rust_files():
        src = blank_test_modules(strip_comments_and_strings(read_source(path)))
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
        for pattern, what in ((WRITE, 'writes an assembly input'), (STAMP, 'bumps region_rows_stamp')):
            for match in pattern.finditer(src):
                name = enclosing_function(src, match.start())
                seen.add(name)
                if name not in ALLOWED:
                    problems.append(
                        f'{rel}:{line_of(src, match.start())}: {name or "<unknown>"}() {what}; '
                        f'only {", ".join(ALLOWED)} may do that'
                    )
    for name in ALLOWED:
        if name not in seen:
            problems.append(
                f'anchor missing: no assembly-input write inside `{name}` (renamed?)'
            )
    if problems:
        print('the assembly inputs have exactly one writer:')
        for problem in problems:
            print('  ' + problem)
        return 1
    print('assembly-input writer gate: clean')
    return 0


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
