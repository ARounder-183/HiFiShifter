#!/usr/bin/env python3
"""门禁：逐实体循环体里不得直接打日志。

"逐实体"指 `for clip in &timeline.clips` / `for item in items` / `for owner in &owners`
这一类的循环：它们的迭代次数由**工程规模**决定，而工程规模是用户数据。在这样的
循环里写一行 `log::debug!`，在 2 个 item 的测试工程里毫无问题，在 104 个 item 的
现场工程里就是每轮 104 行 —— 现场日志 57.3% 的行来自同一种逐 clip 打点。

这类缺陷编译不出来、测试也过，只在"实例多、item 多"的工程里现形，而且现形的样子
是"日志把事故现场冲掉了"，不是"插件报错"。所以只能由静态门禁记住它。

判定：扫描内核与插件两个 crate 的非测试源码，对每一个 `for … in <集合> {` 循环，
若被迭代的表达式里出现下列**集合名词**（clips / items / owners / regions / …），
则循环体内不得出现 `log::debug!` / `log::info!` / `log::warn!` / `log::error!` /
`debug_eprintln!`。

三个刻意的设计：

  * **`log::trace!` 豁免**。它默认关闭，而"逐实体的细节"确实需要一个能开、能关的
    档位；禁掉它只会逼人把这些细节删掉，那是诊断能力的倒退。
  * **只认集合名词，不认所有循环**。`for index in 0..frames` 是逐样本循环，那里本来
    就不该有日志；但它不是本门禁要管的事，混进来只会让规则变糊、让人去关掉门禁。
  * **一个循环都找不到 = 失败**。解析逻辑被改坏时，门禁会安静地扫一个空集合然后
    打印 clean —— 那是所有静态门禁最坏的失败形态。
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))

# 被扫描的源码根目录。
ROOTS = (
    'backend/hifishifter-kernel/src',
    'backend/hifishifter-plugin/src',
)

# 循环体里不许出现的打点入口（`log::trace!` 豁免，见文件头）。
BANNED = (
    'log::debug!',
    'log::info!',
    'log::warn!',
    'log::error!',
    'debug_eprintln!',
)

# "这一次迭代是一个实体"的集合名词。循环的迭代表达式里出现其一即按逐实体处理。
ENTITY_NOUNS = (
    'clips', 'items', 'owners', 'regions', 'tracks', 'blocks', 'notes',
    'windows', 'sources', 'segments', 'layers', 'takes', 'edits', 'bindings',
    'snapshots', 'publishers', 'sessions', 'instances', 'renderers', 'voices',
    'jobs', 'entries', 'curves', 'params',
)

# 【为什么 frames / channels 不在表里】它们几乎总是以 `0..frames` 的形式出现 ——
# 那是逐样本循环，不是逐实体循环。把它们算进来只会让规则变糊，然后有人去关掉门禁。

# 允许清单（相对路径）。写在这里的每个文件都必须能说清"为什么它的循环不是逐实体"。
ALLOWLIST = {}


def strip_comments_and_strings(src):
    """剥掉 Rust 的注释与字符串字面量，保留换行与长度（行号因此不变）。"""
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
        raw = re.match(r'(?:b)?r(#*)"', src[i:i + 16])
        if raw is not None:
            hashes = raw.group(1)
            terminator = '"' + hashes
            start = i + raw.end()
            end = src.find(terminator, start)
            end = n if end == -1 else end + len(terminator)
            out.append(''.join(ch if ch == chr(10) else ' ' for ch in src[i:end]))
            i = end
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if src[j] == chr(92):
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


def strip_test_modules(src):
    """把 `#[cfg(test)]` 模块整段抹掉（测试里的循环与日志不是生产路径）。"""
    lines = src.splitlines(keepends=True)
    out = []
    skipping = False
    depth = 0
    pending = False
    for line in lines:
        if not skipping and line.strip() == '#[cfg(test)]':
            pending = True
            out.append(chr(10) if line.endswith(chr(10)) else '')
            continue
        if pending and not skipping:
            if re.match(r'\s*(pub\(crate\)\s+)?mod\s+\w+\s*\{', line):
                skipping = True
                depth = line.count('{') - line.count('}')
                pending = False
                out.append(chr(10) if line.endswith(chr(10)) else '')
                continue
            pending = False
        if skipping:
            depth += line.count('{') - line.count('}')
            if depth <= 0:
                skipping = False
            out.append(chr(10) if line.endswith(chr(10)) else '')
            continue
        out.append(line)
    return ''.join(out)


FOR_HEADER = re.compile(r'\bfor\s+(?:' + chr(39) + r'\w+\s+)?[^;{]{0,200}?\bin\b')


def loop_bodies(src):
    """返回 [(迭代表达式文本, 循环体起始下标, 循环体结束下标)]。

    只处理带花括号的 `for` 循环；`for` 出现在字符串 / 注释里的情况已被剥离。
    迭代表达式取 `in` 之后到循环体 `{` 之前的那一段。
    """
    bodies = []
    for match in FOR_HEADER.finditer(src):
        in_at = src.find(' in ', match.start(), match.start() + 400)
        if in_at < 0:
            continue
        brace = src.find('{', in_at)
        if brace < 0:
            continue
        # `for x in y.map(|| { ... })` 这类：`{` 属于闭包，不是循环体。
        between = src[in_at:brace]
        if between.count('(') != between.count(')'):
            continue
        depth = 0
        end = -1
        for cursor in range(brace, len(src)):
            if src[cursor] == '{':
                depth += 1
            elif src[cursor] == '}':
                depth -= 1
                if depth == 0:
                    end = cursor
                    break
        if end < 0:
            continue
        bodies.append((between, brace + 1, end))
    return bodies


def is_entity_loop(iterated):
    """迭代表达式里出现集合名词 ⇒ 这一次迭代是一个实体。"""
    for noun in ENTITY_NOUNS:
        if re.search(r'\b' + re.escape(noun) + r'\b', iterated):
            return True
    return False


def entity_loops_in(sources, allowlist=None):
    """纯函数：返回 [(路径, 迭代表达式, 循环体, 循环体起始下标)]，只含逐实体循环。"""
    allow = ALLOWLIST if allowlist is None else allowlist
    loops = []
    for key in sorted(sources):
        if os.path.basename(key) in allow:
            continue
        src = sources[key]
        for iterated, start, end in loop_bodies(src):
            if is_entity_loop(iterated):
                loops.append((key, iterated, src[start:end], start))
    return loops


def violations(sources, allowlist=None):
    """纯函数：`sources` 是 {路径: 已剥离注释 / 字符串 / 测试模块的源码}。

    【为什么不在这里判"扫了空集合"】空集合要按**整份语料**判（见 `main`）。
    单看一个文件，"它没有逐实体循环"是完全正常的；而把两者混在一起会让每个
    自检样本都必须先造一个无关的循环，自检于是不再说明任何事。
    """
    found = []
    for key, iterated, body, start in entity_loops_in(sources, allowlist):
        src = sources[key]
        for name in BANNED:
            for match in re.finditer(re.escape(name) + r'\s*[!(]', body):
                line = src.count(chr(10), 0, start + match.start()) + 1
                found.append(
                    key + ':' + str(line) + ': ' + name + '('
                    + ' 出现在逐实体循环体内（' + iterated.strip() + '）'
                )
    return found


GOOD_TRACE = """
pub fn note(timeline: &Timeline) {
    for clip in &timeline.clips {
        log::trace!("clip {}", clip.id);
    }
}
"""

GOOD_SUMMARY = """
pub fn note(timeline: &Timeline) {
    let mut built = 0;
    for clip in &timeline.clips {
        built += 1;
    }
    pass_summary!("pitch:emit", built = built);
}
"""

# 坏样本 1：逐 clip 一行 debug。
BAD_DEBUG = """
pub fn note(timeline: &Timeline) {
    for clip in &timeline.clips {
        log::debug!("clip {}", clip.id);
    }
}
"""

# 坏样本 2：逐 owner 一行 warn（内层循环同样算）。
BAD_NESTED = """
pub fn note(document: &Document) {
    for owner in &document.owners {
        for snapshot in &owner.snapshots {
            log::warn!("miss {}", snapshot.misses);
        }
    }
}
"""

# 干净样本：注释里提到这些名字不算违规。
GOOD_COMMENT_ONLY = """
pub fn note(timeline: &Timeline) {
    for clip in &timeline.clips {
        // 这里不写 log::debug!(...) —— 逐 clip 的读数会走汇总。
        let _ = clip;
    }
}
"""

# 干净样本：非逐实体的循环（`0..frames`）不归本门禁管。
GOOD_RANGE_LOOP = """
pub fn note(frames: usize) {
    for index in 0..frames {
        log::debug!("frame {}", index);
    }
}
"""


def self_test():
    if violations({'a.rs': strip_comments_and_strings(GOOD_TRACE)}, {}):
        raise SystemExit('check-log-budget: self-test failed (trace flagged)')
    if violations({'a.rs': strip_comments_and_strings(GOOD_SUMMARY)}, {}):
        raise SystemExit('check-log-budget: self-test failed (summary flagged)')
    if not violations({'a.rs': strip_comments_and_strings(BAD_DEBUG)}, {}):
        raise SystemExit('check-log-budget: self-test failed (per-clip debug accepted)')
    if not violations({'a.rs': strip_comments_and_strings(BAD_NESTED)}, {}):
        raise SystemExit('check-log-budget: self-test failed (per-owner warn accepted)')
    if violations({'a.rs': strip_comments_and_strings(GOOD_COMMENT_ONLY)}, {}):
        raise SystemExit('check-log-budget: self-test failed (a comment was judged as a call)')
    if violations({'a.rs': strip_comments_and_strings(GOOD_RANGE_LOOP)}, {}):
        raise SystemExit('check-log-budget: self-test failed (a range loop was flagged)')
    # 空语料必须能被识别出来（`main` 据此报错，而不是打印 clean）。
    empty = {'a.rs': strip_comments_and_strings('pub const X: u8 = 1;')}
    if entity_loops_in(empty, {}):
        raise SystemExit('check-log-budget: self-test failed (a non-loop was counted)')
    # 允许清单必须真的生效（否则它只是一段注释）。
    allowed = {'pitch_clip.rs': strip_comments_and_strings(BAD_DEBUG)}
    if violations(allowed, {'pitch_clip.rs': 'test'}):
        raise SystemExit('check-log-budget: self-test failed (allowlist ignored)')


def iter_sources():
    for root in ROOTS:
        directory = os.path.join(REPO_ROOT, root.replace('/', os.sep))
        for base, _dirs, files in os.walk(directory):
            for name in sorted(files):
                if not name.endswith('.rs'):
                    continue
                if name == 'tests.rs' or name.endswith('_tests.rs'):
                    continue
                path = os.path.join(base, name)
                with open(path, encoding='utf-8') as handle:
                    yield os.path.relpath(path, REPO_ROOT).replace(os.sep, '/'), handle.read()


def main():
    self_test()
    sources = {}
    for key, text in iter_sources():
        sources[key] = strip_test_modules(strip_comments_and_strings(text))
    if not entity_loops_in(sources):
        raise SystemExit(
            'check-log-budget: 一个逐实体循环都没找到：门禁扫的是空集合，不能当成通过'
        )
    problems = violations(sources)
    if problems:
        print('per-entity log budget violations:')
        for problem in problems:
            print('  ' + problem)
        print('')
        print('逐实体循环的迭代次数由工程规模决定，而工程规模是用户数据。')
        print('循环里的一行日志在 104 个 item 的工程里就是每轮 104 行，')
        print('而它冲掉的是事故现场本身。改用：')
        print('  log::trace!（默认关闭）/ pass_summary!（一轮一行）/')
        print('  emit_limited_key / emit_on_change（限流或边沿触发）')
        return 1
    print('per-entity log budget: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())