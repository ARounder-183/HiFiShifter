#!/usr/bin/env python3
"""Shared helpers for the static gates: read a Rust/TS source with comments and
string literals blanked out, keeping line numbers intact.

Why blank them: the checks in this directory are full of comments that *mention*
the very names they ban ("why we do not call drop(block) here"), and a naive
substring scan would flag its own documentation. Blanking keeps the byte offsets
and the newlines, so a match position still maps to the right line.
"""
import os


def read_source(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as handle:
        return handle.read()


def strip_comments_and_strings(src):
    """Blank out `//`, `/* */`, quoted strings and raw strings, keeping newlines."""
    out = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            j = src.find(chr(10), i)
            j = n if j == -1 else j
            out.append(' ' * (j - i))
            i = j
            continue
        if c == '/' and i + 1 < n and src[i + 1] == '*':
            j = src.find('*/', i + 2)
            j = n if j == -1 else j + 2
            out.append(''.join(ch if ch == chr(10) else ' ' for ch in src[i:j]))
            i = j
            continue
        if c == 'r' and i + 1 < n and (src[i + 1] == '"' or src[i + 1] == '#'):
            hashes = 0
            k = i + 1
            while k < n and src[k] == '#':
                hashes += 1
                k += 1
            if k < n and src[k] == '"':
                closing = '"' + '#' * hashes
                j = src.find(closing, k + 1)
                j = n if j == -1 else j + len(closing)
                out.append(''.join(ch if ch == chr(10) else ' ' for ch in src[i:j]))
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
            out.append(''.join(ch if ch == chr(10) else ' ' for ch in src[i:j]))
            i = j
            continue
        out.append(c)
        i += 1
    return ''.join(out)


TEST_ATTR = __import__('re').compile(r'#\[cfg\((?:test|any\(test[^)]*\))\)\]')


def blank_test_modules(src):
    """Blank out `#[cfg(test)] mod tests { ... }` bodies (inline unit tests).

    Gates are about production paths; a test fixture that sets a flag directly is
    not a second writer of anything. Only whole `mod` items are blanked -- an
    attribute on a single function is left alone, because the production code
    that follows it must still be scanned.
    """
    import re
    out = list(src)
    for match in TEST_ATTR.finditer(src):
        k = match.end()
        while True:
            while k < len(src) and src[k].isspace():
                k += 1
            if src.startswith('#[', k):
                end = src.find(']', k)
                if end == -1:
                    break
                k = end + 1
                continue
            break
        if not src.startswith('mod ', k):
            continue
        brace = src.find('{', k)
        if brace == -1:
            continue
        depth = 0
        for index in range(brace, len(src)):
            if src[index] == '{':
                depth += 1
            elif src[index] == '}':
                depth -= 1
                if depth == 0:
                    for pos in range(match.start(), index + 1):
                        if out[pos] != chr(10):
                            out[pos] = ' '
                    break
    return ''.join(out)


def line_of(src, offset):
    return src.count(chr(10), 0, offset) + 1


def enclosing_function(src, offset):
    """Best-effort name of the `fn` that contains `offset` (nearest one above)."""
    head = src[:offset]
    matches = list(__import__('re').finditer(r'\bfn\s+(\w+)', head))
    return matches[-1].group(1) if matches else None
