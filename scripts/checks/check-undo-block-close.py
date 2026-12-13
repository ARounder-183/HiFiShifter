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
        ('fn flush_before_block_close(', undo_src, 'undo.rs'),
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

    # 3. The flush must sit at the **single** `(write.end)` site.
    #
    #    It used to live in `close_block` and in `drain_undo_ends`, i.e. on two of
    #    the three paths that can close a block -- and the one it missed was the
    #    common one. There is exactly one place that calls `Undo_EndBlock2` now,
    #    so there is exactly one place that must declare dirty first.
    if not problems:
        end_body = _function_body(write_src, 'end_project_undo')
        flush_at = end_body.find('flush_before_block_close') if end_body else -1
        write_at = end_body.find('(write.end)') if end_body else -1
        if flush_at < 0 or write_at < 0 or flush_at > write_at:
            problems.append(
                'end_project_undo must call flush_before_block_close() before (write.end)'
            )
        if end_body is not None and 'UndoBlockClosing::enter()' not in end_body:
            problems.append(
                'end_project_undo must mark the block as closing around (write.end) so '
                'getState can emit the document-level snapshot'
            )

        flush_body = _function_body(undo_src, 'flush_before_block_close')
        if flush_body is None or 'force_all_dirty' not in flush_body:
            problems.append(
                'flush_before_block_close must re-declare dirty when the heartbeat '
                'already cleared the flag (setDirty is an event, not a level)'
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
