#!/usr/bin/env python3
"""Gate: the parameter window key must carry the parameter revision.

The dashed original-pitch line is assembled from the per-clip analysis cache
using the **current clip layout**, so "the same window" does not mean "the same
array": stretching an item leaves the window byte-identical while the whole
reference curve changes.

The key used for both the coverage check (`paramCoversVisible`) and the response
arbitration (`shouldAcceptParamPayload`) had no version in it, so coverage stayed
true, no fetch happened, and the dashed line kept the old array until the user
drew another stroke. Two readers, one fact -- and the fact has to be in the key
they share.

Rules:
  * `paramWindowKey` exists and its body mentions `paramsEpoch`;
  * `paramWindowScope` and `paramWindowEpoch` exist (the readers must share the
    same format);
  * `usePianoRollData.ts` builds no window key inline (`v2|` / `v3|` template
    literals) -- every key comes from the helper, so the format cannot drift.

An anchor that cannot be found is a failure: a renamed helper would otherwise
make this gate scan nothing and print clean.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
POLICY = os.path.join(
    REPO_ROOT, 'frontend', 'src', 'components', 'layout', 'pianoRoll', 'paramRefreshPolicy.ts'
)
HOOK = os.path.join(
    REPO_ROOT, 'frontend', 'src', 'components', 'layout', 'pianoRoll', 'usePianoRollData.ts'
)


def main() -> int:
    problems = []
    policy = read(POLICY)
    hook = read(HOOK)
    for name in ('paramWindowKey', 'paramWindowScope', 'paramWindowEpoch'):
        if not re.search(r'export function ' + name + r'\b', policy):
            problems.append(f'paramRefreshPolicy.ts: `{name}` is missing')
    body = function_body(policy, 'paramWindowKey')
    if body is not None and 'paramsEpoch' not in body:
        problems.append(
            'paramWindowKey must include `paramsEpoch`: a new revision means the cached '
            'array describes the previous layout'
        )
    scope = function_body(policy, 'paramWindowScope')
    if scope is not None and 'PARAM_WINDOW_KEY_VERSION' not in scope:
        problems.append(
            'paramWindowScope must be built from PARAM_WINDOW_KEY_VERSION so it cannot '
            'drift away from paramWindowKey'
        )
    for match in re.finditer(r'`v[0-9]+\|', hook):
        problems.append(
            f'usePianoRollData.ts:{line_of(hook, match.start())}: window keys must come '
            'from paramWindowKey(), not from an inline literal'
        )
    if problems:
        print('the parameter window key must carry the parameter revision:')
        for problem in problems:
            print('  ' + problem)
        return 1
    print('param fetch key gate: clean')
    return 0


def read(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as handle:
        return handle.read()


def line_of(src, offset):
    return src.count(chr(10), 0, offset) + 1


def function_body(src, name):
    match = re.search(r'export function ' + re.escape(name) + r'\b', src)
    if match is None:
        return None
    # 【必须先跳过参数表】参数里带着对象类型字面量（`args: { ... }`），直接找第一个
    # `{` 会把**类型**当成函数体 —— 于是"参数名还在"会让一条已经坏掉的实现通过。
    paren = src.find('(', match.end())
    if paren == -1:
        return None
    depth = 0
    close = -1
    for index in range(paren, len(src)):
        if src[index] == '(':
            depth += 1
        elif src[index] == ')':
            depth -= 1
            if depth == 0:
                close = index
                break
    if close == -1:
        return None
    brace = src.find('{', close)
    if brace == -1:
        return None
    depth = 0
    for index in range(brace, len(src)):
        if src[index] == '{':
            depth += 1
        elif src[index] == '}':
            depth -= 1
            if depth == 0:
                return src[brace:index]
    return None


if __name__ == '__main__':
    sys.exit(main())
