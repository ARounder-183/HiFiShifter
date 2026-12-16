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

【本轮追加】`clip_pitch_data` 的返回载荷必须同时带 `geometry_key` 与 `emit_seq`。

推送（`clip_pitch_data` 事件）与补取（`get_clip_pitch_data`）走的是同一个前端版本
守卫，而守卫只比较这两个字段：少了它们，前端读到的就是 `undefined`，比较恒不成立
（或者恒成立）。前者让一次晚到的补取覆盖刚刚推送的新曲线（移动 / 拉伸 Clip 之后参考线
停在上一个位置）；后者让守卫对补取完全失效，且会把下一次比较也一起写坏。这条同样
编译不出来 —— 载荷是一个 `json!` 宏，多一个字段少一个字段都是合法 Rust。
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
# 补取入口：它返回的载荷与推送共用同一个序号空间。
COMMANDS = os.path.join(
    REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'editor', 'commands.rs'
)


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


def strip_comments_keep_strings(src):
    """只剥注释、保留字符串字面量 —— 要判定的正是载荷里的字段名。

    与 strip_comments_and_strings 同一套扫描，区别只在于字符串原样拷贝：字段名是
    字符串字面量，剥掉它就没法判定"载荷里有没有这一项"了。
    """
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
            out.append(src[i:j])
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


def violations(analysis, publish, commands):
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
    # 补取的载荷必须带齐版本守卫要比较的两个字段（推送与补取共用一个序号空间）。
    payload = function_body(commands, 'clip_pitch_data')
    if payload is None:
        found.append('clip_pitch_data not found (the gate would otherwise scan nothing)')
    else:
        for key in ('"geometry_key"', '"emit_seq"'):
            if key not in payload:
                found.append(
                    'clip_pitch_data returns a payload without ' + key
                    + ': a late pull can overwrite a curve that was just pushed'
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

# 补取载荷：带齐版本守卫要比较的两个字段。
GOOD_COMMANDS = '''
fn clip_pitch_data(session: &EditorSession, input: &Value) -> Result<Value, String> {
    let (geometry_key, emit_seq) = session.clip_pitch_emit_identity(clip);
    payloads.push(json!({
        "clip_id": curve.clip_id,
        "geometry_key": geometry_key,
        "emit_seq": emit_seq,
    }));
    Ok(json!({"ok": true, "payloads": payloads}))
}
'''

# 坏样本：载荷只带曲线本身 —— 前端的版本守卫拿不到可比的东西。
BAD_COMMANDS = '''
fn clip_pitch_data(session: &EditorSession, input: &Value) -> Result<Value, String> {
    payloads.push(json!({
        "clip_id": curve.clip_id,
        "midi_curve": curve.midi_curve,
    }));
    Ok(json!({"ok": true, "payloads": payloads}))
}
'''

# 坏样本：这两个名字只出现在注释里 —— 注释不能当成"载荷带了这一项"。
BAD_COMMANDS_COMMENT_ONLY = '''
fn clip_pitch_data(session: &EditorSession, input: &Value) -> Result<Value, String> {
    // TODO: 这里应该补上 "geometry_key" 与 "emit_seq"
    payloads.push(json!({ "clip_id": curve.clip_id }));
    Ok(json!({"ok": true, "payloads": payloads}))
}
'''


def clean_rust(src):
    """自检样本与真实仓库走同一条剥离流程，否则自检证明的不是门禁的行为。"""
    return strip_test_modules(strip_comments_and_strings(src))


def clean_commands(src):
    return strip_test_modules(strip_comments_keep_strings(src))


def self_test():
    good_analysis = clean_rust(GOOD_ANALYSIS)
    bad_analysis = clean_rust(BAD_ANALYSIS)
    good_publish = clean_rust(GOOD_PUBLISH)
    bad_publish = clean_rust(BAD_PUBLISH)
    good_commands = clean_commands(GOOD_COMMANDS)
    if violations(good_analysis, good_publish, good_commands):
        raise SystemExit('check-clip-pitch-emit: self-test failed (clean shape flagged)')
    if not violations(bad_analysis, good_publish, good_commands):
        raise SystemExit('check-clip-pitch-emit: self-test failed (unconditional insert accepted)')
    if not violations(good_analysis, bad_publish, good_commands):
        raise SystemExit('check-clip-pitch-emit: self-test failed (geometry path without emit accepted)')
    if not violations(clean_rust('fn other() {}'), good_publish, good_commands):
        raise SystemExit('check-clip-pitch-emit: self-test failed (missing planner accepted)')
    if not violations(good_analysis, good_publish, clean_commands(BAD_COMMANDS)):
        raise SystemExit('check-clip-pitch-emit: self-test failed (payload without emit_seq accepted)')
    if not violations(good_analysis, good_publish, clean_commands(BAD_COMMANDS_COMMENT_ONLY)):
        raise SystemExit('check-clip-pitch-emit: self-test failed (keys in a comment accepted)')
    if not violations(good_analysis, good_publish, clean_commands('fn other() {}')):
        raise SystemExit('check-clip-pitch-emit: self-test failed (missing pull accepted)')


def main():
    self_test()
    for path in (ANALYSIS, PUBLISH, COMMANDS):
        if not os.path.isfile(path):
            raise SystemExit(f'check-clip-pitch-emit: missing {path}')
    with open(ANALYSIS, encoding='utf-8') as handle:
        analysis = clean_rust(handle.read())
    with open(PUBLISH, encoding='utf-8') as handle:
        publish = clean_rust(handle.read())
    # 这里保留字符串字面量：要判定的正是载荷里的字段名。
    with open(COMMANDS, encoding='utf-8') as handle:
        commands = clean_commands(handle.read())
    problems = violations(analysis, publish, commands)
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
