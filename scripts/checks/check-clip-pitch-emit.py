#!/usr/bin/env python3
"""Gate: a clip reference curve is only 'sent' once it was really built.

Two independent regressions made the parameter editor's clip pitch reference line
disappear for good:

  * `build_clip_pitch_curve` returns `None` while the content cache is cold (the
    analysis has not finished). The old emit loop advanced the "already sent" key
    anyway, so once the analysis landed the fingerprint matched and nothing was
    ever pushed again -- the reference session had 54 clips stuck in exactly that
    state.
  * the incremental geometry path (`refresh_ui_geometry`) never pushed curves at
    all; only a full reload did. A move looked fine (the source window does not
    change), but a stretch or a trim left the old curve behind and the frontend
    judged it stale forever.

Rule: in `plan_clip_pitch_emit`, the cache-miss arm must not insert into the
"already sent" table; and `refresh_ui_geometry` must call
`emit_clip_pitch_data_if_changed`.

Modeled on check-host-enumeration-indexing.py: same exit style, and it proves it
can still fail before trusting its own verdict.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
SESSION_DIR = os.path.join(
    REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'editor', 'session'
)
ANALYSIS = os.path.join(SESSION_DIR, 'analysis.rs')
PUBLISH = os.path.join(SESSION_DIR, 'publish.rs')


def strip_comments_and_strings(src):
    out = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            j = src.find('\n', i)
            j = n if j == -1 else j
            out.append(' ' * (j - i))
            i = j
            continue
        if c == '/' and i + 1 < n and src[i + 1] == '*':
            j = src.find('*/', i + 2)
            j = n if j == -1 else j + 2
            out.append(''.join(ch if ch == '\n' else ' ' for ch in src[i:j]))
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
            out.append(''.join(ch if ch == '\n' else ' ' for ch in src[i:j]))
            i = j
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def strip_test_modules(src):
    lines = src.splitlines(keepends=True)
    out = []
    skipping = False
    depth = 0
    pending = False
    for line in lines:
        if not skipping and line.strip() == '#[cfg(test)]':
            pending = True
            out.append('\n' if line.endswith('\n') else '')
            continue
        if pending and not skipping:
            if re.match(r'\s*(pub\(crate\)\s+)?mod\s+\w+\s*\{', line):
                skipping = True
                depth = line.count('{') - line.count('}')
                pending = False
                out.append('\n' if line.endswith('\n') else '')
                continue
            pending = False
        if skipping:
            depth += line.count('{') - line.count('}')
            if depth <= 0:
                skipping = False
            out.append('\n' if line.endswith('\n') else '')
            continue
        out.append(line)
    return ''.join(out)


def function_body(src, name):
    match = re.search(r'\bfn\s+' + re.escape(name) + r'\s*[<(]', src)
    if not match:
        return None
    index = src.find('{', match.end())
    if index < 0:
        return None
    depth = 0
    for cursor in range(index, len(src)):
        if src[cursor] == '{':
            depth += 1
        elif src[cursor] == '}':
            depth -= 1
            if depth == 0:
                return src[index + 1:cursor]
    return None


def miss_arm_inserts(body):
    """True when the cache-miss (`None`) arm writes into the 'already sent' table."""
    index = body.find('None =>')
    if index < 0:
        return False
    tail = body[index:]
    # The arm ends at the next arm at the same indentation.
    end = tail.find('Some(')
    arm = tail if end < 0 else tail[:end]
    return bool(re.search(r'next\s*\.\s*insert', arm))


def violations(analysis, publish):
    found = []
    body = function_body(analysis, 'plan_clip_pitch_emit')
    if body is None:
        found.append('plan_clip_pitch_emit not found (the gate would otherwise scan nothing)')
    elif miss_arm_inserts(body):
        found.append(
            'plan_clip_pitch_emit records a curve as sent even when it could not be built'
        )
    geometry = function_body(publish, 'refresh_ui_geometry')
    if geometry is None:
        found.append('refresh_ui_geometry not found')
    elif 'emit_clip_pitch_data_if_changed' not in geometry:
        found.append(
            'refresh_ui_geometry must push the changed reference curves '
            '(emit_clip_pitch_data_if_changed)'
        )
    return found


GOOD_ANALYSIS = '''
fn plan_clip_pitch_emit() {
    match build(clip) {
        Some(curve) => { next.insert(clip.id.clone(), entry); payloads.push(curve); }
        None => { misses += 1; }
    }
}
'''
BAD_ANALYSIS = '''
fn plan_clip_pitch_emit() {
    match build(clip) {
        Some(curve) => { payloads.push(curve); }
        None => { }
    }
    next.insert(clip.id.clone(), key);
}
'''
GOOD_PUBLISH = '''
fn refresh_ui_geometry(&self) { self.emit_clip_pitch_data_if_changed(); }
'''
BAD_PUBLISH = 'fn refresh_ui_geometry(&self) { self.notify_timeline(); }'


def self_test():
    if violations(GOOD_ANALYSIS, GOOD_PUBLISH):
        raise SystemExit('check-clip-pitch-emit: self-test failed (clean shape flagged)')
    if not violations(BAD_ANALYSIS, GOOD_PUBLISH):
        raise SystemExit('check-clip-pitch-emit: self-test failed (unconditional insert accepted)')
    if not violations(GOOD_ANALYSIS, BAD_PUBLISH):
        raise SystemExit('check-clip-pitch-emit: self-test failed (geometry path without emit accepted)')
    if not violations('fn other() {}', GOOD_PUBLISH):
        raise SystemExit('check-clip-pitch-emit: self-test failed (missing planner accepted)')


def main():
    self_test()
    for path in (ANALYSIS, PUBLISH):
        if not os.path.isfile(path):
            raise SystemExit(f'check-clip-pitch-emit: missing {path}')
    with open(ANALYSIS, encoding='utf-8') as handle:
        analysis = strip_test_modules(strip_comments_and_strings(handle.read()))
    with open(PUBLISH, encoding='utf-8') as handle:
        publish = strip_test_modules(strip_comments_and_strings(handle.read()))
    problems = violations(analysis, publish)
    if problems:
        print('clip pitch emit violations:')
        for problem in problems:
            print(f'  {problem}')
        print('')
        print('A reference curve that was never built must stay pending, and every path')
        print('that changes clip geometry must push the curves it invalidated.')
        return 1
    print('clip pitch emit: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
