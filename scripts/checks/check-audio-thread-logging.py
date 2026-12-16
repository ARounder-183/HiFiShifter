#!/usr/bin/env python3
"""Gate: the audio callback must not log.

`[capture] pass begin` used to be a `log::debug!` **inside** `process`: it takes the
logger's process-wide mutex and formats a string. On the realtime thread that is an
unpredictable block -- one missed deadline is a click or a dropped block, and the line
it printed described the *normal* case (a new pass every second).

A rate limiter does not fix this: the cost is the lock, not the volume. The only shape
that is safe is "the audio thread stores a few atomics, somebody else formats them"
(see `ExtensionOwner::report_capture_passes`).

The functions below are the realtime path. Any `log::`/`println!`/`eprintln!` inside
them is a defect, not a style question -- and none of it is a compile error.

Reverse-verification: putting a `log::debug!` back into `note_stream_geometry` fails
with a line number.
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
PLUGIN = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')

# The realtime path, by name. Every one of them runs on the audio callback.
AUDIO_FUNCTIONS = (
    'process_audio',
    'render_block',
    'render_block_inner',
    'note_stream_geometry',
    'note_processing_block',
)

# The one documented exception, with a tripwire.
#
# `note_stream_geometry_probed` prints "feed begin / feed end" -- the two lines that say
# "this time axis just became a time axis". They fire on a **feed-kind transition**, which
# is at most a couple of times per playback session (and never on a loop or a seek). Two
# host calls' worth of logger work twice per session is not the click risk; a line per
# block is. So they stay, and the count is pinned: a third log call in there fails.
TRANSITION_FUNCTION = 'note_stream_geometry_probed'
TRANSITION_BUDGET = 2

# Anything that can block on the logger, or allocate for it.
FORBIDDEN = re.compile(r'\b(log\s*::\s*\w+!|println!|eprintln!)')


def main() -> int:
    problems = []
    seen = set()
    for path in rust_files():
        src = blank_test_modules(strip_comments_and_strings(read_source(path)))
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
        for name in AUDIO_FUNCTIONS:
            body = function_body(src, name)
            if body is None:
                continue
            seen.add(name)
            start, text = body
            for match in FORBIDDEN.finditer(text):
                problems.append(
                    f'{rel}:{line_of(src, start + match.start())}: {name}() logs on the '
                    f'audio thread ({match.group(0)}); store an atomic and let a host tick '
                    f'format it'
                )
    for name in AUDIO_FUNCTIONS:
        if name not in seen:
            problems.append(f'anchor missing: no function named `{name}` (renamed?)')
    for path in rust_files():
        src = blank_test_modules(strip_comments_and_strings(read_source(path)))
        body = function_body(src, TRANSITION_FUNCTION)
        if body is None:
            continue
        seen.add(TRANSITION_FUNCTION)
        start, text = body
        hits = list(FORBIDDEN.finditer(text))
        if len(hits) > TRANSITION_BUDGET:
            rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
            problems.append(
                f'{rel}:{line_of(src, start + hits[TRANSITION_BUDGET].start())}: '
                f'{TRANSITION_FUNCTION}() logs more than the {TRANSITION_BUDGET} documented '
                f'feed-transition lines; a per-block line there is an audio-thread block'
            )
    if TRANSITION_FUNCTION not in seen:
        problems.append(f'anchor missing: no function named `{TRANSITION_FUNCTION}` (renamed?)')
    if problems:
        print('the audio callback must not log:')
        for problem in problems:
            print('  ' + problem)
        return 1
    print('audio-thread logging gate: clean')
    return 0


def function_body(src, name):
    """`(offset, body_text)` for the first `fn <name>` in `src`, or `None`."""
    match = re.search(r'\bfn\s+' + re.escape(name) + r'\b', src)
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
                return brace, src[brace : index + 1]
    return None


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
