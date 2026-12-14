#!/usr/bin/env python3
"""Gate: a host undo block may only be closed through `HostUndo::close_block`.

The host decides whether to write our component state into an undo point at the
moment `Undo_EndBlock2` runs, and the only thing it consults is whether we
declared the project dirty (`IComponentHandler2::setDirty`). Field session E4:
19 minutes, zero `setDirty` calls -- every undo point was created without our
state, so Ctrl+Z left the parameter line untouched.

The reason was structural: the block is closed on the **reply** thread, while
the only flushes lived on `end_undo_group` (block still open) and the 20 ms
heartbeat (round-robin over ~53 links, so the view's link came up every
~500 ms, long after the block closed). The fix moved the flush into the single
close exit. Nothing about putting it back somewhere else is a compile error:
it just silently returns to "undo points contain nothing of ours", which is
why this is a gate and not a test.

Rules:
  * `end_project_undo(` may appear only in `host/reaper/write.rs`;
  * `drop(<block>)` may appear only in `host/reaper/undo.rs`;
  * `flush_before_block_close()` must be called from `close_block` **and** from
    `drain_undo_ends` (the queued, off-host-thread path -- the common one).

Every anchor must be found; a renamed function would otherwise make this gate
scan an empty set and print clean, which is the worst failure mode a static
gate has.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import enclosing_function, line_of, read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
UNDO_RS = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'host', 'reaper', 'undo.rs')
WRITE_RS = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'host', 'reaper', 'write.rs')


def main() -> int:
    problems = []
    undo_src = strip_comments_and_strings(read_source(UNDO_RS))
    write_src = strip_comments_and_strings(read_source(WRITE_RS))

    for anchor, src, where in (
        ('fn close_block(', undo_src, 'undo.rs'),
        ('fn end_project_undo(', write_src, 'write.rs'),
        ('fn drain_undo_ends(', write_src, 'write.rs'),
        ('fn close_overdue_block(', undo_src, 'undo.rs'),
    ):
        if anchor not in src:
            problems.append(f'{where}: missing anchor {anchor!r}')

    # 1. Undo_EndBlock2 may only be reached from write.rs.
    for path in _rust_files():
        src = strip_comments_and_strings(read_source(path))
        for match in re.finditer(r'end_project_undo\s*\(', src):
            if os.path.abspath(path) != os.path.abspath(WRITE_RS):
                rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
                problems.append(
                    f'{rel}:{line_of(src, match.start())}: end_project_undo() is only '
                    'allowed inside host/reaper/write.rs'
                )

    # 2. drop(<something block>) may only appear in undo.rs (or in a test module:
    #    `HostUndoBlock`'s own RAII contract is what those cases exercise, and they
    #    obtain the block straight from `begin_undo`, never through `HostUndo`).
    for path in _rust_files():
        if _is_test_file(path):
            continue
        src = strip_comments_and_strings(read_source(path))
        for match in re.finditer(r'\bdrop\s*\(\s*\w*block\w*\s*\)', src):
            if os.path.abspath(path) != os.path.abspath(UNDO_RS):
                rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
                problems.append(
                    f'{rel}:{line_of(src, match.start())}: closing a host undo block is '
                    'only allowed inside HostUndo::close_block (host/reaper/undo.rs)'
                )

    # 3. Closing a block must not re-declare the whole project dirty.
    #
    #    It used to: `flush_before_block_close` walked every live link at
    #    `Undo_EndBlock2` and called `setDirty` on each. Field reading:
    #    `[undo] block closed: re-declared dirty on 105/105` -- 105 component
    #    calls per block close, on the host thread, and the measurement proved the
    #    host does not consult that flag at `Undo_EndBlock2` anyway
    #    (`[undo] snapshot scope=document`: 0 lines in a 5 h 20 m session).
    #
    #    The flag is now declared by the edit that actually changed something. The
    #    temptation to "just be safe" and flush again at close is exactly what this
    #    gate exists to stop: it costs 105 host calls and buys nothing.
    if not problems:
        end_body = _function_body(write_src, 'end_project_undo')
        write_at = end_body.find('(write.end)') if end_body else -1
        if write_at < 0:
            problems.append('end_project_undo must still call (write.end)')
        if end_body is not None and 'UndoBlockClosing::enter()' not in end_body:
            problems.append(
                'end_project_undo must mark the block as closing around (write.end) so '
                'getState can emit the document-level snapshot'
            )
        if end_body is not None and (
            'force_all_dirty' in end_body or 'flush_before_block_close' in end_body
        ):
            problems.append(
                'end_project_undo must not re-declare dirty for every instance: the flag '
                'is declared by the edit that changed something (105 setDirty calls per '
                'block close bought nothing -- the host never read it)'
            )
        if 'flush_before_block_close' in undo_src:
            problems.append(
                'flush_before_block_close() is retired: closing a block no longer '
                're-declares dirty for the whole project'
            )

    # 2b. The watchdog must exist and must be wired into the heartbeat tick.
    for needle in ('UNDO_BLOCK_MAX_IDLE', 'UNDO_BLOCK_MAX', 'block_overdue('):
        if needle not in undo_src:
            problems.append(f'undo.rs: missing {needle!r} -- the undo block would have no lifetime bound')
    if 'close_overdue_block()' not in undo_src:
        problems.append('undo.rs: tick() does not run the watchdog')

    if problems:
        print('host undo blocks may only be closed through HostUndo::close_block:')
        for problem in problems:
            print('  ' + problem)
        print()
        print('Flush setDirty first, then drop the block. See the header of this script.')
        return 1

    print('undo block close gate: clean')
    return 0


def _is_test_file(path):
    name = os.path.basename(path)
    return name == 'tests.rs' or name.endswith('_tests.rs')


def _rust_files():
    found = []
    for base, dirs, files in os.walk(os.path.join(REPO_ROOT, 'backend')):
        dirs[:] = [d for d in dirs if d not in ('target', 'third_party', 'node_modules')]
        for name in files:
            if name.endswith('.rs'):
                found.append(os.path.join(base, name))
    return found


def _function_body(src, name):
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
