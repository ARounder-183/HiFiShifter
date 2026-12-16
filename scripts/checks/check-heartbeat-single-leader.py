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
  * `resume_resync` has exactly one call site: the leader tick. `setActive(true)`
    only registers `note_instance_activated` (a document-level pending resync
    that the structure settle merges into one enumeration); calling
    `resume_resync` synchronously from the host callback is O(N) per instance and
    was the WP-6 batch-paste stall. `note_instance_activated` must have exactly
    one call site, in `component_activated`.

【本轮追加】`end_editing` 的方法体里不得出现 `refresh_ui_inventory(`。

收口点是"宿主刚把一批图变更交完"的那一刻，看起来正是刷新清单的好时机 —— 但它跑在
宿主主线程上。一次粘贴 52 个 item 就是 52 次 create，收口时再同步跑一次全工程枚举，
宿主窗口就会在用户松开鼠标之后卡住十几秒（标题栏"未响应"，日志同时停止，因为写日志
的线程正是被占住的那一个）。清单刷新属于文档级事实，应当由领导者 tick 在**非宿主
线程**上按预算分片完成，而不是在回调里顺手做掉。这一句同样编译不出来。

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
# 收口回调（end_editing）在 ARA 模型实现里；它同样跑在宿主主线程上。
ARA_MODEL = os.path.join(PLUGIN_SRC, 'ara', 'model.rs')
# setActive(true) 的入口：只许登记文档级重同步，不许同步枚举。
LIFECYCLE = os.path.join(PLUGIN_SRC, 'render', 'extension', 'lifecycle.rs')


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


def violations(heartbeat, tick, resume_calls, activated_calls, activation, end_editing):
    found = []
    if 'live_document_leaders' not in heartbeat:
        found.append('host_heartbeat must pick leaders through live_document_leaders(..)')
    if re.search(r'round_robin\s*\(\s*&\s*owners', heartbeat):
        found.append('host_heartbeat must not round-robin every owner into the transport tick')
    if 'view_attached' not in tick:
        found.append('refresh_host_transport_tick must keep the leader (view_attached) assertion')
    if resume_calls != 1:
        found.append(
            'resume_resync must have exactly one call site (the leader tick), found '
            + str(resume_calls)
        )
    if 'resume_resync' not in tick:
        found.append('the leader tick must be the resume_resync call site')
    if activated_calls != 1:
        found.append(
            'note_instance_activated must have exactly one call site (component_activated), found '
            + str(activated_calls)
        )
    if activation is None:
        found.append('component_activated not found (the gate would otherwise scan nothing)')
    else:
        if 'note_instance_activated(' not in activation:
            found.append('component_activated must register note_instance_activated(..)')
        for banned in ('resume_resync(', 'refresh_ui_inventory(', 'refresh_host_geometry('):
            if banned in activation:
                found.append(
                    'component_activated must not do O(N) host work on the host callback '
                    f'({banned} found)'
                )
    # 收口点只许记账：全工程枚举要留给非宿主线程上的领导者 tick。
    if end_editing is None:
        found.append('end_editing not found (the gate would otherwise scan nothing)')
    elif 'refresh_ui_inventory(' in end_editing:
        found.append(
            'end_editing must not enumerate the whole project on the host thread '
            '(refresh_ui_inventory)'
        )
    return found


def self_test():
    ok_heartbeat = 'let (leaders, followers) = live_document_leaders();'
    ok_tick = 'debug_assert!(cfg!(test) || self.view_attached()); self.resume_resync();'
    ok_activation = 'self.note_instance_activated();'
    bad_activation = 'self.resume_resync(); self.note_instance_activated();'
    # 收口只做一次 swap，不做全工程枚举。
    ok_end = 'self.session.flush_content_invalidation(); self.session.note_remap_requested();'
    # 坏样本：收口时在宿主主线程上同步跑一次全工程枚举（"粘贴 52 个 item 卡住宿主"）。
    bad_end = 'self.session.flush_content_invalidation(); self.refresh_ui_inventory();'
    if violations(ok_heartbeat, ok_tick, 1, 1, ok_activation, ok_end):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (clean shape flagged)')
    if not violations('let owners = live_owners();', ok_tick, 1, 1, ok_activation, ok_end):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (raw owner list accepted)')
    if not violations(ok_heartbeat, ok_tick, 2, 1, ok_activation, ok_end):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (extra resume caller accepted)')
    if not violations(ok_heartbeat, 'debug_assert!(self.view_attached());', 1, 1, ok_activation, ok_end):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (tick without resume accepted)')
    if not violations(ok_heartbeat, 'fn f() {}', 1, 1, ok_activation, ok_end):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (missing assertion accepted)')
    if not violations(ok_heartbeat, ok_tick, 1, 2, ok_activation, ok_end):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (extra activation caller accepted)')
    if not violations(ok_heartbeat, ok_tick, 1, 1, bad_activation, ok_end):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (sync resync in setActive accepted)')
    if not violations(ok_heartbeat, ok_tick, 1, 1, None, ok_end):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (missing component_activated accepted)')
    if not violations(ok_heartbeat, ok_tick, 1, 1, ok_activation, bad_end):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (inventory in end_editing accepted)')
    if not violations(ok_heartbeat, ok_tick, 1, 1, ok_activation, None):
        raise SystemExit('check-heartbeat-single-leader: self-test failed (missing end_editing accepted)')


def main():
    self_test()
    for path in (CLIENT, BINDING, ARA_MODEL, LIFECYCLE):
        if not os.path.isfile(path):
            raise SystemExit(f'check-heartbeat-single-leader: missing {path}')

    client = clean(CLIENT)
    binding = clean(BINDING)
    model = clean(ARA_MODEL)
    lifecycle = clean(LIFECYCLE)

    heartbeat = function_body(client, 'host_heartbeat')
    tick = function_body(binding, 'refresh_host_transport_tick')
    end_editing = function_body(model, 'end_editing')
    activation = function_body(lifecycle, 'component_activated')
    if heartbeat is None:
        raise SystemExit('check-heartbeat-single-leader: host_heartbeat not found')
    if tick is None:
        raise SystemExit('check-heartbeat-single-leader: refresh_host_transport_tick not found')

    resume_calls = 0
    activated_calls = 0
    for root, _dirs, files in os.walk(PLUGIN_SRC):
        for name in files:
            if not name.endswith('.rs'):
                continue
            with open(os.path.join(root, name), encoding='utf-8') as handle:
                text = strip_test_modules(strip_comments_and_strings(handle.read()))
                resume_calls += text.count('.resume_resync(')
                activated_calls += text.count('.note_instance_activated(')

    problems = violations(heartbeat, tick, resume_calls, activated_calls, activation, end_editing)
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
