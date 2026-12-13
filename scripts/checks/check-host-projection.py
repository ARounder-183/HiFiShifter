#!/usr/bin/env python3
"""Gate: host facts may only reach a clip through `host::facts::HostFacts::project`.

Why this is a gate and not a test: the bug it pins produced no error anywhere.
`Clip::playback_rate` is a member of the original-pitch layout key and of the
render F0 mapping, but **no host projection ever wrote it**. Stretching an item in
REAPER therefore changed `start_sec` / `length_sec` and nothing else: the layout key
stayed byte-identical, `build_pitch_job` returned None, the reference line never
moved, and the renderer kept the old rate. Two writers (`present_host_inventory` for
the editor timeline, `project_host_item_geometry_locked` for the render timeline)
each wrote half the field set, so forgetting one half is silent by construction.

Rules:
  * `host/facts.rs::project` must keep writing every protected clip field;
  * the three projection functions in `editor/workspace.rs` must not assign any of
    them directly -- they must call `HostFacts::project` instead.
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
    line_of,
    read_source,
    strip_comments_and_strings,
)

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PLUGIN_SRC = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')
FACTS_RS = os.path.join(PLUGIN_SRC, 'host', 'facts.rs')
WORKSPACE_RS = os.path.join(PLUGIN_SRC, 'editor', 'workspace.rs')

# field -> the pattern that proves `project` still writes it. `playback_rate` is the
# flat projection of the active take, so `normalize_takes()` is its write.
PROTECTED = {
    'start_sec': r'&mut clip\.start_sec',
    'length_sec': r'&mut clip\.length_sec',
    'snap_offset_sec': r'&mut clip\.snap_offset_sec',
    'playback_rate': r'clip\.normalize_takes\(\)',
    'reversed': r'clip\.reversed\s*=',
    'loop_enabled': r'clip\.loop_enabled\s*=',
    'channel_mode': r'clip\.channel_mode\s*=',
    'muted': r'clip\.muted\s*=',
    'group_id': r'clip\.group_id\s*=',
    'clip_gain': r'write_item_gain\(clip',
}

PROJECTIONS = (
    'present_host_inventory',
    'project_host_item_geometry_locked',
    'project_host_take_facts_locked',
)

ASSIGN = re.compile(r'\b(?:clip|take)\.(%s)\s*=' % '|'.join(PROTECTED))


def function_body(src, name):
    """Body of `fn <name>(...)`, by brace matching. None when absent."""
    match = re.search(r'\bfn\s+%s\s*\(' % re.escape(name), src)
    if not match:
        return None
    open_brace = src.find('{', match.end())
    if open_brace < 0:
        return None
    depth = 0
    for index in range(open_brace, len(src)):
        char = src[index]
        if char == '{':
            depth += 1
        elif char == '}':
            depth -= 1
            if depth == 0:
                return src[open_brace:index + 1]
    return None


def main() -> int:
    problems = []

    facts = strip_comments_and_strings(blank_test_modules(read_source(FACTS_RS)))
    project = function_body(facts, 'project')
    if project is None:
        problems.append('host/facts.rs: missing anchor fn project(')
    else:
        for field, pattern in PROTECTED.items():
            if not re.search(pattern, project):
                problems.append(
                    f'host/facts.rs: project() no longer writes {field} -- '
                    'a host fact silently stops reaching the clip'
                )

    workspace = strip_comments_and_strings(blank_test_modules(read_source(WORKSPACE_RS)))
    for name in PROJECTIONS:
        body = function_body(workspace, name)
        if body is None:
            problems.append(f'editor/workspace.rs: missing anchor fn {name}(')
            continue
        if '.project(' not in body:
            problems.append(
                f'{name}: does not call HostFacts::project -- the projection was '
                'open-coded again'
            )
        start = workspace.index(body)
        for match in ASSIGN.finditer(body):
            problems.append(
                f'{name}:{line_of(workspace, start + match.start())}: writes '
                f'clip.{match.group(1)} directly; route it through HostFacts::project'
            )

    if problems:
        print('host projection gate: FAILED')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('host projection gate: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
