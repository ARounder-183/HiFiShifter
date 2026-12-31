#!/usr/bin/env python3
"""Gate: there is exactly **one** undo/redo command, and it says where it went.

Field evidence (§2 R3.1): the same "undo" button position sent two different
commands depending on the entry point. The keyboard inside the piano roll sent
`undo_parameter_edit` (the plugin's own parameter authority) while the toolbar,
menu, notebook and mobile shells all sent `undo_timeline` (which the view layer
unconditionally turned into the host's `Undo_DoUndo2`). Consequences, all of
them silent:

  * the toolbar button could not undo a parameter line at all;
  * the keyboard and the button did different things at the same pixel;
  * the host path froze REAPER for 2-3 s (52 instances x region rebuild);
  * `set_history_position` walked the host stack in a fixed 10 000-iteration
    loop, so a host that did not move was re-undone ten thousand times.

The fix collapsed all five names into two commands whose destination is decided
by *who owns the step*:

    history_step  { delta: -1 | +1 }
    history_seek  { position: u32 }

Nothing about adding a third name back is a compile error, so it is a gate.

Rules:
  * the banned command literals may not appear in production sources;
  * every anchor must exist (a renamed command would otherwise make this gate
    scan an empty set and print clean -- the worst failure a gate has);
  * `history_jump_to` must converge by **real distance** and must refuse to
    repeat a jump that did not advance.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import line_of, read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PLUGIN_SRC = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')
WRITE_RS = os.path.join(PLUGIN_SRC, 'host', 'reaper', 'write.rs')
COMMANDS_RS = os.path.join(PLUGIN_SRC, 'editor', 'commands.rs')
CLIENT_RS = os.path.join(PLUGIN_SRC, 'editor', 'gui', 'client.rs')
INVOKE_TS = os.path.join(REPO_ROOT, 'frontend', 'src', 'services', 'invoke.ts')
TIMELINE_TS = os.path.join(REPO_ROOT, 'frontend', 'src', 'services', 'api', 'timeline.ts')
TAURI_SRC = os.path.join(REPO_ROOT, 'backend', 'src-tauri', 'src')
APP_LIB_RS = os.path.join(TAURI_SRC, 'lib.rs')
APP_CORE_COMMANDS_RS = os.path.join(TAURI_SRC, 'commands', 'core_commands.rs')

# The standalone app keeps its historical wrappers (undo_timeline / redo_timeline /
# set_history_position) because internal callers still use them. The frontend must
# never send these names again; that is what the banned-literal rule is about.
LEGACY_APP_WRAPPER_STRINGS = {
    '"undo_timeline"',
    '"redo_timeline"',
    '"set_history_position"',
}

# 【为什么是带引号的字面量】本仓的注释一律用反引号提到旧命令名（"此前发的是
# `undo_timeline`"），那是历史说明，不是调用点。带引号才是真的发给后端的名字。
BANNED = [
    '"undo_timeline"',
    '"redo_timeline"',
    '"set_history_position"',
    '"undo_parameter_edit"',
    '"redo_parameter_edit"',
]


def main() -> int:
    problems = []

    # 1. No production source may name a retired history command.
    for path in _sources():
        text = read_source(path)
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
        for banned in BANNED:
            if path == APP_CORE_COMMANDS_RS and banned in LEGACY_APP_WRAPPER_STRINGS:
                continue
            index = text.find(banned)
            while index != -1:
                problems.append(
                    f'{rel}:{line_of(text, index)}: {banned} is retired -- send '
                    'history_step { delta } or history_seek { position }'
                )
                index = text.find(banned, index + 1)

    # 2. Anchors. A gate that scans an empty set prints clean, which is worse
    #    than a red gate.
    for path, needles in (
        (COMMANDS_RS, ['"history_step"', '"history_seek"']),
        (CLIENT_RS, ['"history_step"', '"history_seek"']),
        (INVOKE_TS, ['"history_step"', '"history_seek"']),
        (TIMELINE_TS, ['"history_step"', '"history_seek"']),
        (APP_LIB_RS, [
            'commands::core_commands::history_step',
            'commands::core_commands::history_seek',
        ]),
        (APP_CORE_COMMANDS_RS, ['"history_step"', '"history_seek"']),
    ):
        text = read_source(path)
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
        for needle in needles:
            if needle not in text:
                problems.append(f'{rel}: missing anchor {needle}')

    # 3. The host seek must converge by real distance.
    #
    #    The old shape was `for _ in 0..10000 { ... }`: harmless when the target
    #    was three entries away (it returned on arrival) and catastrophic when the
    #    host did not move at all -- every repetition was another full undo, i.e.
    #    another round of 105 instance rebuilds. Field reading:
    #    `[host] STALL history.jump for 2402ms`.
    write_raw = read_source(WRITE_RS)
    write_stripped = strip_comments_and_strings(write_raw)
    span = _function_span(write_stripped, 'history_jump_to')
    if span is None:
        problems.append('host/reaper/write.rs: history_jump_to() is gone')
    else:
        start, stop = span
        if re.search(r'for\s+\w+\s+in\s+0\s*\.\.', write_stripped[start:stop]):
            problems.append(
                'history_jump_to must not use a fixed-count loop -- converge on the '
                'distance to the target instead'
            )
        # 【为什么在 raw 上找】这条判据是一句**日志/错误文本**，而 `stripped`
        # 把字符串整段抹掉了 —— 在抹掉的副本上找它永远找不到。
        if 'did not advance' not in write_raw[start:stop]:
            problems.append(
                'history_jump_to must refuse to repeat a jump that did not advance'
            )

    if problems:
        print('there is exactly one undo/redo command pair:')
        for problem in problems:
            print('  ' + problem)
        print()
        print('Send history_step { delta } / history_seek { position }. See this script.')
        return 1

    print('history command gate: clean')
    return 0


def _sources():
    found = []
    for base, dirs, files in os.walk(PLUGIN_SRC):
        dirs[:] = [d for d in dirs if d not in ('target', 'third_party')]
        for name in files:
            if name.endswith('.rs'):
                found.append(os.path.join(base, name))
    for base, dirs, files in os.walk(os.path.join(REPO_ROOT, 'frontend', 'src')):
        dirs[:] = [d for d in dirs if d not in ('node_modules', 'dist')]
        for name in files:
            if name.endswith('.ts') or name.endswith('.tsx'):
                found.append(os.path.join(base, name))
    for base, dirs, files in os.walk(TAURI_SRC):
        dirs[:] = [d for d in dirs if d not in ('target', 'gen')]
        for name in files:
            if name.endswith('.rs'):
                found.append(os.path.join(base, name))
    return found


def _function_span(src, name):
    """`(body_start, body_end)` of `fn name(...)`, or None.

    Offsets are valid in **both** the stripped and the raw source (the blanking
    keeps every byte position), so a caller can run structural checks on the
    stripped text and literal checks on the raw one.
    """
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
                return (brace, index)
    return None


if __name__ == '__main__':
    sys.exit(main())
