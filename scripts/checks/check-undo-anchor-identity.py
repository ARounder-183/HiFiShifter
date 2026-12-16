#!/usr/bin/env python3
"""Gate: host undo identity must be the project-state anchor, not the cursor index.

REAPER 7.85 has no per-entry undo state counter. The old implementation assumed one
and fell back to the entry index, so the supposed "state" was only an alias of the
index. REAPER reuses indices after undo + new edit, which made the old host_state
comparison unable to fire: the snapshot at entry 2 was applied again.

Identity is now the P_EXT:HiFiShifterUndoAnchor token written inside every parameter
gesture's undo block and restored by undo/redo. This gate keeps the old shape from
coming back:

  * no Undo_GetCurState reading;
  * no host_state field and no unwrap_or(entry) fallback;
  * read_undo_anchor / host_anchor must exist (an empty scan is not a pass);
  * ParamHistory::resolve must search by host_anchor, not by host_entry <=.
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
PARAM_HISTORY = os.path.join(
    REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'render', 'param_history.rs'
)


def _rust_files():
    found = []
    for base, dirs, files in os.walk(os.path.join(REPO_ROOT, 'backend')):
        dirs[:] = [d for d in dirs if d not in ('target', 'third_party', 'node_modules')]
        for name in files:
            if name.endswith('.rs'):
                found.append(os.path.join(base, name))
    return found


def main() -> int:
    problems = []

    for path in _rust_files():
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
        raw = read_source(path)
        if 'Undo_GetCurState' in raw:
            for number, line in enumerate(raw.splitlines(), 1):
                if 'Undo_GetCurState' in line:
                    problems.append(f'{rel}:{number}: Undo_GetCurState is not a REAPER 7.85 API')
        code = strip_comments_and_strings(raw)
        for match in re.finditer(r'\bhost_state\b', code):
            line = code.count('\n', 0, match.start()) + 1
            problems.append(f'{rel}:{line}: host_state is not an identity (use host_anchor)')
        if 'unwrap_or(entry)' in code:
            line = code.count('\n', 0, code.index('unwrap_or(entry)')) + 1
            problems.append(f'{rel}:{line}: unwrap_or(entry) makes the index its own state')

    if not os.path.exists(PARAM_HISTORY):
        problems.append('missing param_history.rs')
    else:
        src = strip_comments_and_strings(read_source(PARAM_HISTORY))
        for needle in ('pub host_anchor: Option<u64>', 'fn resolve(', 'num_entries'):
            if needle not in src:
                problems.append(f'param_history.rs: missing {needle!r}')
        resolve_at = src.find('fn resolve(')
        if resolve_at == -1:
            problems.append('param_history.rs: resolve() not found')
        else:
            body = src[resolve_at:resolve_at + 2500]
            if 'host_anchor' not in body:
                problems.append('param_history.rs: resolve() must match on host_anchor')

    anchor_source = ''
    for path in _rust_files():
        if os.path.basename(path) == 'write.rs' and 'host\\reaper' in path:
            anchor_source = strip_comments_and_strings(read_source(path))
    for needle in ('fn read_undo_anchor', 'fn set_undo_anchor'):
        if needle not in anchor_source:
            problems.append(f'host/reaper/write.rs: missing {needle!r}')

    if problems:
        print('host undo identity must be the project-state anchor:')
        for problem in problems:
            print('  ' + problem)
        return 1
    print('undo anchor identity gate: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
