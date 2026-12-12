#!/usr/bin/env python3
"""Gate: one document, one heartbeat leader.

REAPER builds one ARA instance per playback region, so the reference session ran
53 of them (52 playback + 1 editor). The 20 ms host heartbeat visited every owner:
with a 2 ms / 32 job budget a full sweep took about 0.5 s, which is just past the
500 ms foreground-resume threshold, so **every** visit concluded "the view timer
just resumed", cleared the document-wide inventory sample time and ran a full
enumeration. The log showed about 100 resume events per second, about 190
workspace derivations per second and about 1750 snapshot readouts per second.

Invariant: transport sampling, geometry refresh, inventory enumeration and model
flush are document-level facts. Exactly one owner per document drives them; the
others only sample their own bypass state.

Rule:
  * `host_heartbeat` must pick leaders through `live_document_leaders(..)` and must
    never round-robin the raw owner list into `refresh_host_transport_tick`;
  * `refresh_host_transport_tick` must keep the view-attached assertion that says
    out loud it only runs on a leader;
  * `resume_resync` has exactly two call sites: the host's own activation
    (`setActive(true)`, a genuine foreground signal) and the leader tick. A third
    one means somebody is resyncing per instance again.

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
PLUGIN_SRC = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src')
CLIENT = os.path.join(PLUGIN_SRC, 'editor', 'gui', 'client.rs')
BINDING = os.path.join(PLUGIN_SRC, 'render', 'extension', 'binding.rs')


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
    """Return the body text of the first `fn name(` definition, brace-matched."""
    match = re.search(r'\bfn\s+' + re.escape(name) + r'\s*\(', src)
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


def clean(path):
    with open(path, encoding='utf-8') as handle:
        text = handle.read()
    return strip_test_modules(strip_comments_and_strings(text))


def violations(heartbeat, tick, binding, resume_calls):
    found = []
    if 'live_document_leaders' not in heartbeat:
        found.append('host_heartbeat must pick leaders through live_document_leaders(..)')
    if re.search(r'round_robin\s*\(\s*&\s*owners', heartbeat):
        found.append('host_heartbeat must not round-robin every owner into the transport tick')
    if 'view_attached' not in tick:
        found.append('refresh_host_transport_tick must keep the leader (view_attached) assertion')
    if resume_calls != 2:
        found.append(
            'resume_resync must have exactly two call sites (setActive + the leader tick), found '
            + str(resume_calls)
        )
    if 'resume_resync' not in tick:
        found.append('the leader tick must be one of the resume_resync call sites')
    return found


def self_test():
    ok_heartbeat = 'let (leaders, followers) = live_document_leaders();'
    ok_tick = 'debug_assert!(cfg!(test) || self.view_attached()); self.resume_resync();'
    if violations(ok_heartbeat, ok_tick, '', 2):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (clean shape flagged)')
    if not violations('let owners = live_owners();', ok_tick, '', 2):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (raw owner list accepted)')
    if not violations(ok_heartbeat, ok_tick, '', 3):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (extra resume caller accepted)')
    if not violations(ok_heartbeat, 'debug_assert!(self.view_attached());', '', 2):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (tick without resume accepted)')
    if not violations(ok_heartbeat, 'fn f() {}', '', 2):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (missing assertion accepted)')


def main():
    self_test()
    for path in (CLIENT, BINDING):
        if not os.path.isfile(path):
            raise SystemExit(f'check-heartbeat-single-leader: missing {path}')

    client = clean(CLIENT)
    binding = clean(BINDING)

    heartbeat = function_body(client, 'host_heartbeat')
    tick = function_body(binding, 'refresh_host_transport_tick')
    if heartbeat is None:
        raise SystemExit('check-heartbeat-single-leader: host_heartbeat not found')
    if tick is None:
        raise SystemExit('check-heartbeat-single-leader: refresh_host_transport_tick not found')

    resume_calls = 0
    for root, _dirs, files in os.walk(PLUGIN_SRC):
        for name in files:
            if not name.endswith('.rs'):
                continue
            with open(os.path.join(root, name), encoding='utf-8') as handle:
                resume_calls += strip_test_modules(
                    strip_comments_and_strings(handle.read())
                ).count('.resume_resync(')

    problems = violations(heartbeat, tick, binding, resume_calls)
    if problems:
        print('heartbeat single-leader violations:')
        for problem in problems:
            print(f'  {problem}')
        print('')
        print('One document must have one heartbeat leader. See the module docs of')
        print('editor/routing.rs::live_document_leaders for why.')
        return 1
    print('heartbeat single-leader: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
