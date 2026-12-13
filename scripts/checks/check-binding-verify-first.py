#!/usr/bin/env python3
"""Gate: the region -> item binding must verify before it re-solves (WP-9), and the
solve must match the published inventory instead of enumerating per instance (WP-6).

Why this exists
---------------
Rebuilding a binding used to be the *only* thing this path could do. Every geometry
refresh therefore enumerated the whole track tree for every instance, and REAPER
builds one instance per playback region: 52 items x 53 instances = ~2756 host calls
per structural change, all of them on the host's main thread. That is what "the host
freezes for a few seconds when I paste 52 items" was made of.

Two rules keep it gone:

  1. host_geometries must ask verify_cached_bindings FIRST. A binding that still
     holds (item still in the published inventory, still containing the region's
     playback window) must cost zero host calls.
  2. When a solve *is* needed it must try solve_from_published_inventory before it
     enumerates, and it must not consult ui_scope before that.

Reordering these calls is not a compile error and changes nothing about the answers
-- only the number of times we ask the host. So it has to be a gate.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import blank_test_modules, read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
BINDING = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'render',
                       'extension', 'binding.rs')


def function_body(src, name):
    """Body text of `fn name` (brace matched), or None."""
    match = re.search(r'\bfn\s+' + re.escape(name) + r'\s*[(<]', src)
    if not match:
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
                return src[brace:index + 1]
    return None


def require(problems, body, needle, message):
    if body is None:
        problems.append('missing function: ' + message)
        return
    if needle not in body:
        problems.append(message)


def main() -> int:
    problems = []
    if not os.path.exists(BINDING):
        print('binding gate: FAILED')
        print('  - missing file: ' + BINDING)
        return 1
    src = strip_comments_and_strings(blank_test_modules(read_source(BINDING)))

    body = function_body(src, 'host_geometries')
    require(problems, body, 'verify_cached_bindings',
            'host_geometries must verify the cached binding before it re-solves: a '
            'binding that still holds costs zero host calls')
    require(problems, body, 'may_solve',
            'host_geometries must consult the bounded retry gate before it re-solves')
    require(problems, body, 'solve_from_published_inventory',
            'host_geometries must try the published inventory before enumerating')

    if body is not None:
        verify_at = body.find('verify_cached_bindings')
        native_at = body.find('native_host()')
        if native_at != -1 and (verify_at == -1 or verify_at > native_at):
            problems.append('host_geometries must call verify_cached_bindings before it '
                            'reaches for the native host interface (otherwise the '
                            'verification is unreachable in the normal path)')
        published_at = body.find('solve_from_published_inventory')
        enumerate_at = body.find('ui_scope')
        if enumerate_at != -1 and (published_at == -1 or published_at > enumerate_at):
            problems.append('host_geometries must try solve_from_published_inventory '
                            'before it calls ui_scope: enumerating the whole project per '
                            'instance is the O(instances x items) path')

    published = function_body(src, 'solve_from_published_inventory')
    require(problems, published, 'inventory_is_complete',
            'solve_from_published_inventory must refuse an incomplete inventory: '
            '"absent" only means "deleted" when the enumeration finished')
    require(problems, published, 'is_take_fx',
            'solve_from_published_inventory must exclude take-FX instances: the '
            'document inventory is the union of every instance, so a take instance '
            'would be matched against items that belong to other takes')

    if problems:
        print('binding verify-first gate: FAILED')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('binding verify-first gate: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
