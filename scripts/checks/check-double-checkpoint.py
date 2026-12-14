#!/usr/bin/env python3
"""Gate: one gesture pushes exactly one undo step.

Field symptom (§2 R3): "one drawn line needs two Ctrl+Z, and the second one does
nothing". The cause was structural, not cosmetic: `begin_undo_group` pushed two
checkpoints back to back --

  * `checkpoint_authority_step` itself pushes one (it has to: the snapshot it
    hangs on the *current* position is the "before the write" authority), and
  * the command arm pushed another one explicitly.

so `position` advanced p -> p+2 while **both** snapshots held the same
"before" authority. The first undo restored the curve; the second restored
nothing. Every gesture therefore consumed two undo steps, and the redo tail
pointed at a step that never existed.

Zero is just as wrong as two: group-internal writes pass `checkpoint: false`,
so with no checkpoint at the group's start there is no snapshot to restore and
the whole gesture is un-undoable ("right-click reset did nothing").

Nothing about either shape is a compile error, so it is a gate.

Rules:
  * the `begin_undo_group` arm calls `checkpoint_authority_step*` exactly once;
  * the same arm must not call `history::checkpoint` (that is the *timeline*
    checkpoint; two of them is the same p+2 bug with a different name);
  * `end_undo_group` must clear `suppress_history` -- leaving it set silences
    every later checkpoint in the session.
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
COMMANDS_RS = os.path.join(
    REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'editor', 'commands.rs'
)


def main() -> int:
    problems = []
    raw = read_source(COMMANDS_RS)
    stripped = strip_comments_and_strings(raw)

    begin = _arm_body(raw, stripped, '"begin_undo_group"')
    end = _arm_body(raw, stripped, '"end_undo_group"')
    if begin is None:
        problems.append('editor/commands.rs: no "begin_undo_group" arm -- anchor lost')
    if end is None:
        problems.append('editor/commands.rs: no "end_undo_group" arm -- anchor lost')

    if begin is not None:
        pushes = len(re.findall(r'checkpoint_authority_step', begin))
        if pushes != 1:
            problems.append(
                f'begin_undo_group pushes {pushes} authority checkpoints; exactly one is '
                'correct (0 = the gesture is un-undoable, 2 = every gesture eats two undos)'
            )
        if re.search(r'history\s*::\s*checkpoint\s*\(', begin):
            problems.append(
                'begin_undo_group must not push a timeline checkpoint as well -- that is '
                'the same two-steps-per-gesture bug under a different name'
            )

    if end is not None and 'suppress_history' not in end:
        problems.append(
            'end_undo_group must clear suppress_history; leaving it set silences every '
            'later checkpoint in the session'
        )

    if problems:
        print('one gesture must push exactly one undo step:')
        for problem in problems:
            print('  ' + problem)
        print()
        print('See the header of this script for the field symptom.')
        return 1

    print('double checkpoint gate: clean')
    return 0


def _arm_body(raw, stripped, literal):
    """Body of the `literal => { ... }` match arm, located in the raw text.

    The arm literal is a **string**, so it is blanked in `stripped` -- the offset
    is taken from the raw text and the braces are matched in the blanked text,
    where comments and strings can no longer unbalance the count.
    """
    index = raw.find(literal)
    if index == -1:
        return None
    brace = stripped.find('{', index + len(literal))
    if brace == -1:
        return None
    depth = 0
    for position in range(brace, len(stripped)):
        if stripped[position] == '{':
            depth += 1
        elif stripped[position] == '}':
            depth -= 1
            if depth == 0:
                return stripped[brace:position]
    return None


if __name__ == '__main__':
    sys.exit(main())
