#!/usr/bin/env python3
"""门禁：参数帧写入必须落在一次宿主撤销组的作用域里。

前端把逐帧参数写回后端只有两个入口：`setParamFrames` 与 `restoreParamFrames`。宿主
（REAPER / 独立 App）把"一次用户操作"记成一个撤销步，而"一次操作"的边界不是我们
自己划的 —— 它由后端转发的 `beginUndoGroup` / `endUndoGroup` 两个 IPC 调用划出来。
漏掉这一对调用，代码照样编译、照样写库、画面照样变化，只是：

  * 一次拖动会在宿主的撤销栈里留下几十个步骤（用户按 Ctrl+Z 要按几十次才回到拖动前）；
  * 或者整批写入根本不进撤销栈（用户按 Ctrl+Z 撤掉的是**上一次**操作，看起来像
    "撤销错位"）。

这两种症状都不会抛异常、不会写 ERROR 日志，只会以"撤销不好用"的形式出现，所以只能
由静态门禁记住它。

判定（AST 级启发式，够用即可）：pianoRoll 目录下（递归，排除 *.test.ts / *.test.tsx）
每一个 `setParamFrames(` / `restoreParamFrames(` 的调用点，至少满足下列一条：

  1. 同一文件内、调用点**向上 60 行**内出现组标记（withParamUndoGroup( /
     beginParamUndoGroup( / beginUndoGroup(）；
  2. 调用点所在的**具名函数**函数体里出现组标记 —— 组把整个函数体包住了，标记可能
     在 60 行以外；
  3. 该具名函数被某个**已被组包住**的具名函数调用（可跨文件，按名字固定点传播）。
     这正是"调用点可能在别的文件里"的那种形状：真正开组的是调用方
     （例如编辑操作的分发入口），而写入落在另一个文件的具名写回函数里。

已知允许清单写在 ALLOWLIST 里（按文件名），理由逐条写在注释里。

两条纪律与其它静态门禁一致：找不到任何调用点也算失败（扫空集合不是通过），自检里
备了"裸写"与"距离过远"两份坏样本，先证明门禁会失败，再相信它说的 clean。
"""
import bisect
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PIANO_ROLL = os.path.join(
    REPO_ROOT, 'frontend', 'src', 'components', 'layout', 'pianoRoll'
)

# 写回逐帧参数的唯二入口。
WRITE_CALLS = ('setParamFrames', 'restoreParamFrames')

# 撤销组的三个入口：一个"包住一段异步代码"，两个"手动开 / 关"。
GROUP_MARKERS = ('withParamUndoGroup', 'beginParamUndoGroup', 'beginUndoGroup')

# 调用点向上多少行内出现组标记就算被包住。
WINDOW = 60

# 已知允许清单（按文件名）。写在这里的每个文件都必须能说清"为什么它不需要本地组标记"。
ALLOWLIST = {
    # 撤销组的实现本身：这里出现的 beginUndoGroup 就是宿主调用，不能再包一层组。
    'withParamUndoGroup.ts': '撤销组的实现本身（begin/end 在这里发往宿主）',
    # 笔画提交路径：commitStroke 在外层（param_curve）组里写回内存缓冲，组边界由笔画
    # 生命周期统一持有，逐笔再开组会把一次笔画拆成多个撤销步。
    'useLiveParamEditing.ts': '笔画提交路径：外层 commitStroke 已持有组，写回内存缓冲',
}


def strip_comments_and_strings(src):
    """剥掉 TS 的注释与字符串字面量（含模板串），保留换行与长度。

    只剥这两样就够做括号配平：注释里的括号会把函数体配平算错，字符串里的括号同理。
    模板串里的 ${...} 按字符串处理（不展开），对配平无影响。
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
        if c in ('"', "'", '`'):
            j = i + 1
            while j < n:
                if src[j] == '\\':
                    j += 2
                    continue
                if src[j] == c:
                    j += 1
                    break
                j += 1
            out.append(''.join(ch if ch == '\n' else ' ' for ch in src[i:j]))
            i = j
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def match_pair(src, index):
    """从 src[index] 的 ( 或 { 出发，返回配对的闭括号下标（找不到返回 -1）。"""
    opener = src[index]
    closer = ')' if opener == '(' else '}'
    depth = 0
    for cursor in range(index, len(src)):
        if src[cursor] == opener:
            depth += 1
        elif src[cursor] == closer:
            depth -= 1
            if depth == 0:
                return cursor
    return -1


def skip_space(src, index):
    while index < len(src) and src[index] in ' \t\r\n':
        index += 1
    return index


def find_body(src, index):
    """从签名末尾往后找函数体：返回 (起始下标, 结束下标)，表达式体按语句近似。"""
    n = len(src)
    cursor = index
    while cursor < n:
        c = src[cursor]
        if c == '{':
            end = match_pair(src, cursor)
            return cursor, (end if end >= 0 else n - 1)
        if c == ';':
            return None
        if c == '=' and src.startswith('=>', cursor):
            cursor += 2
            brace = src.find('{', cursor)
            semi = src.find(';', cursor)
            if brace >= 0 and (semi < 0 or brace < semi):
                continue
            return cursor, (semi if semi >= 0 else min(n - 1, cursor + 400))
        cursor += 1
    return None


DECLARATION = re.compile(
    r'\b(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)'
)
ASSIGNMENT = re.compile(
    r'\b(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=\n]+)?=\s*'
)


def parse_functions(src):
    """返回 [(名字, 起始行, 结束行, 函数体文本)]。

    覆盖三种写法：function 声明、const/let/var 赋值（含 useCallback(...) 这类把箭头
    函数当参数传进去的写法）、单参数箭头函数。解析失败就跳过 —— 这个门禁要的是
    "绝大多数写入能被认出属于哪个具名函数"，不是完整的 TS 语法树。
    """
    starts = [0]
    for index, ch in enumerate(src):
        if ch == '\n':
            starts.append(index + 1)

    def line_of(offset):
        return bisect.bisect_right(starts, offset)

    found = []
    for pattern in (DECLARATION, ASSIGNMENT):
        for match in pattern.finditer(src):
            name = match.group(1)
            cursor = skip_space(src, match.end())
            if cursor >= len(src):
                continue
            if pattern is DECLARATION:
                opener = src.find('(', cursor)
                if opener < 0:
                    continue
            else:
                if src.startswith('async', cursor):
                    cursor = skip_space(src, cursor + 5)
                if src.startswith('function', cursor):
                    opener = src.find('(', cursor)
                    if opener < 0:
                        continue
                elif src[cursor] == '(':
                    opener = cursor
                else:
                    # 初始化表达式是一次调用（useCallback / useMemo ...）：把括号里
                    # 第一个箭头函数当作这个具名函数的本体。
                    call_open = src.find('(', cursor)
                    if call_open < 0:
                        continue
                    call_close = match_pair(src, call_open)
                    if call_close < 0:
                        continue
                    if src.find('=>', call_open, call_close) < 0:
                        continue
                    opener = call_open
            close = match_pair(src, opener)
            if close < 0:
                continue
            body = find_body(src, close + 1)
            if body is None:
                continue
            start, end = body
            if end <= start:
                continue
            found.append((name, line_of(match.start()), line_of(end), src[start:end + 1]))
    return found


def enclosing_function(functions, line):
    """返回包含该行的**最内层**具名函数（没有则 None）。"""
    best = None
    for function in functions:
        name, start, end, _body = function
        if start <= line <= end:
            if best is None or start > best[1]:
                best = function
    return best


def find_markers(src):
    """组标记出现的行号列表。"""
    lines = []
    for name in GROUP_MARKERS:
        for match in re.finditer(r'\b' + re.escape(name) + r'\s*\(', src):
            lines.append(src.count('\n', 0, match.start()) + 1)
    return sorted(lines)


def find_call_sites(src):
    """返回 [(行号, 调用的名字)]。声明处（function / const / var 之后）不算调用点。"""
    sites = []
    for name in WRITE_CALLS:
        for match in re.finditer(r'\b' + re.escape(name) + r'\s*\(', src):
            head = src[max(0, match.start() - 40):match.start()]
            if re.search(r'\b(?:function|const|let|var)\s+$', head):
                continue
            sites.append((src.count('\n', 0, match.start()) + 1, name))
    return sorted(sites)


def violations(sources, allowlist=None):
    """纯函数：sources 是 {文件名: 已剥离注释与字符串的源码}，返回问题清单。"""
    allow = ALLOWLIST if allowlist is None else allowlist
    found = []
    functions = {}
    markers = {}
    calls = {}
    for key, src in sources.items():
        functions[key] = parse_functions(src)
        markers[key] = find_markers(src)
        calls[key] = find_call_sites(src)

    if not any(calls.values()):
        found.append('一个 setParamFrames( / restoreParamFrames( 调用点都没找到：门禁扫的是空集合')

    # 具名函数索引：名字 -> [(文件, 下标)]
    by_name = {}
    for key, definitions in functions.items():
        for index, function in enumerate(definitions):
            by_name.setdefault(function[0], []).append((key, index))

    # 初始组：组标记所在的具名函数（标记在模块顶层则整份模块顶层算组内）。
    grouped = set()
    for key, lines in markers.items():
        for line in lines:
            scope = enclosing_function(functions[key], line)
            grouped.add((key, scope[0] if scope else ''))

    # 固定点传播：组包住了一个具名函数，它调用的具名函数也在组内。
    expanded = set()
    changed = True
    while changed:
        changed = False
        for key, definitions in functions.items():
            for name, _start, _end, body in definitions:
                ident = (key, name)
                if ident not in grouped or ident in expanded:
                    continue
                expanded.add(ident)
                changed = True
                for callee in set(re.findall(r'([A-Za-z_$][\w$]*)\s*\(', body)):
                    for target_key, target_index in by_name.get(callee, ()):
                        target = (target_key, functions[target_key][target_index][0])
                        if target not in grouped:
                            grouped.add(target)

    for key, sites in calls.items():
        if os.path.basename(key) in allow:
            continue
        for line, callee in sites:
            if any(0 <= line - marker <= WINDOW for marker in markers[key]):
                continue
            scope = enclosing_function(functions[key], line)
            if (key, scope[0] if scope else '') in grouped:
                continue
            found.append(
                key + ':' + str(line) + ': ' + callee
                + '( 不在任何宿主撤销组的作用域里（向上 ' + str(WINDOW) + ' 行内没有组标记，'
                '所在具名函数也没有被组包住）'
            )
    return found


GOOD_NEAR = '''
export async function writeErase(trackId: string) {
    return withParamUndoGroup("param_erase", async () => {
        const written = await paramsApi.setParamFrames(trackId, "pitch", 0, [0], true, [true]);
        return written;
    });
}
'''

GOOD_ENCLOSING = '''
export async function writeSmooth(trackId: string) {
    const started = await beginParamUndoGroup("param_smooth");
    try {
        const result = await paramsApi.restoreParamFrames(trackId, "pitch", 0, [0], true);
        return result;
    } finally {
        if (started) await endParamUndoGroup();
    }
}
'''

# 坏样本 1：一处裸的写入，没有任何组。
BAD_BARE = '''
export async function writeBare(trackId: string) {
    const written = await paramsApi.setParamFrames(trackId, "pitch", 0, [0], true, [true]);
    return written;
}
'''

# 坏样本 2：restoreParamFrames 距离最近的组标记超过 60 行，且不在被组包住的函数里。
BAD_FAR = (
    'export async function wrappedErase(trackId: string) {\n'
    '    return withParamUndoGroup("param_erase", async () => {\n'
    '        return paramsApi.restoreParamFrames(trackId, "pitch", 0, [0], true);\n'
    '    });\n'
    '}\n'
    + '\n' * 70 +
    'export async function strayRestore(trackId: string) {\n'
    '    return paramsApi.restoreParamFrames(trackId, "pitch", 0, [0], true);\n'
    '}\n'
)

# 干净样本：写入落在别的文件的具名写回函数里，组由调用方持有（固定点传播）。
GOOD_CROSS_FILE = {
    'panel/editOperations.ts': '''
export async function runEditOp(op: string) {
    return withParamUndoGroup("param_edit", () => runEditOpBody(op));
}
async function runEditOpBody(op: string) {
    return uploadFullResCurve({ trackId: "t", param: "pitch" });
}
''',
    'selectionEditData.ts': '''
export async function uploadFullResCurve(args: { trackId: string }) {
    const result = await paramsApi.setParamFrames(args.trackId, "pitch", 0, [0], true, [true]);
    return result;
}
''',
}


def self_test():
    if violations({'a.ts': strip_comments_and_strings(GOOD_NEAR)}, {}):
        raise SystemExit('check-undo-group-coverage: self-test failed (near group flagged)')
    if violations({'a.ts': strip_comments_and_strings(GOOD_ENCLOSING)}, {}):
        raise SystemExit('check-undo-group-coverage: self-test failed (enclosing group flagged)')
    if not violations({'a.ts': strip_comments_and_strings(BAD_BARE)}, {}):
        raise SystemExit('check-undo-group-coverage: self-test failed (bare write accepted)')
    if not violations({'a.ts': strip_comments_and_strings(BAD_FAR)}, {}):
        raise SystemExit('check-undo-group-coverage: self-test failed (distant group accepted)')
    cross = {key: strip_comments_and_strings(src) for key, src in GOOD_CROSS_FILE.items()}
    if violations(cross, {}):
        raise SystemExit('check-undo-group-coverage: self-test failed (cross-file group flagged)')
    # 扫空集合不是通过：一个调用点都没有时必须报错。
    if not violations({'a.ts': strip_comments_and_strings('export const x = 1;')}, {}):
        raise SystemExit('check-undo-group-coverage: self-test failed (empty scan set accepted)')
    # 允许清单必须真的生效（否则它只是一段注释）。
    allowed = {'useLiveParamEditing.ts': strip_comments_and_strings(BAD_BARE)}
    if violations(allowed):
        raise SystemExit('check-undo-group-coverage: self-test failed (allowlist ignored)')


def iter_sources():
    for root, _dirs, files in os.walk(PIANO_ROLL):
        for name in sorted(files):
            if not (name.endswith('.ts') or name.endswith('.tsx')):
                continue
            if name.endswith('.test.ts') or name.endswith('.test.tsx'):
                continue
            path = os.path.join(root, name)
            with open(path, encoding='utf-8') as handle:
                yield path, handle.read()


def main():
    self_test()
    if not os.path.isdir(PIANO_ROLL):
        raise SystemExit('check-undo-group-coverage: missing ' + PIANO_ROLL)
    sources = {}
    for path, text in iter_sources():
        sources[os.path.relpath(path, REPO_ROOT)] = strip_comments_and_strings(text)
    problems = violations(sources)
    if problems:
        print('param undo group coverage violations:')
        for problem in problems:
            print('  ' + problem)
        print('')
        print('逐帧参数写入必须落在一次宿主撤销组里：否则一次拖动会在宿主的撤销栈里')
        print('留下几十个步骤，或者整批写入根本不进撤销栈（Ctrl+Z 撤掉上一次操作）。')
        return 1
    print('param undo group coverage: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
