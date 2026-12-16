#!/usr/bin/env python3
"""门禁：ARA 回调只许做 O(1) 记账，不许在宿主主线程上做 O(n) 工作。

`begin_editing` / `create_playback_region` / `update_playback_region` /
`destroy_playback_region` / `end_editing` 是宿主**直接**进入我们的五个回调，它们跑在
宿主自己的主线程（ARA 模型线程）上。宿主在这个线程上同时负责画窗口、泵消息、响应
用户的每一次点击 —— 我们在这里多花一毫秒，宿主就少一毫秒。

一次粘贴 52 个 item 的真实现场是：宿主连续送 52 次 `create_playback_region`，每一次
都顺手把整份派生表重建一遍（`sync_session_derived_tables`：遍历全部 region、克隆
每一条、再逐键 `contains` 查存活），收口时 `end_editing` 又在同一个线程上跑一次全量
重映射与清单枚举。52 次 O(项目规模) 串起来就是"粘贴一下，宿主卡十几秒"。用户看到的是
宿主窗口变灰、标题栏写"未响应"，日志里连一行都不再增加（写日志的线程正在忙）。

这条约定**编译不出来**：上面每一个调用都是普通方法调用，类型正确、借用正确、测试也
能过。它只在"实例多、item 多"的工程里才现形，而且现形的样子是"宿主卡住"而不是
"插件报错"，从崩溃栈里也读不出来。所以只能由静态门禁记住它。

判定分两档，因为"逐条回调"与"收口点"的职责本来就不同：

  * **逐条回调**（`begin_editing` / `create_playback_region` /
    `update_playback_region` / `destroy_playback_region`）：一次粘贴就是 52 次，
    所以它们连"重映射"都不许做。禁用
    `refresh_ui_inventory(` / `ui_scope(` / `clear_renderers(` /
    `publish_remap_now(` / `rebuild_timeline_locked(` /
    `sync_session_derived_tables(` / `thread::sleep(`。
  * **收口点**（`end_editing`）：ARA 约定它一次编辑只来一次，全量重映射**必须**
    在这里发生（`publish_remap_now` 就是它该做的事，突发连发由
    `defer_remap_if_recent` 合并）。它仍然不许枚举清单、不许取宿主侧锁、不许
    全量重建派生表、不许睡线程：禁用 `refresh_ui_inventory(` / `ui_scope(` /
    `clear_renderers(` / `sync_session_derived_tables(` / `thread::sleep(`。

这些名字要么遍历整个文档，要么取宿主侧的锁，要么直接睡线程 —— 全部与"宿主主线程"
互斥。逐条回调要做的事应该记成一个请求（原子量 / 待办），交给收口点或视图定时器
那条有预算、可续跑的路径去做。

三点刻意的设计：

  * **注释里提到这些名字不算违规**。本文件里恰恰有大量"为什么这里不调用
    clear_renderers()"的说明，先把注释与字符串字面量剥掉再扫，才不会被自己的
    解释文档判成违规。
  * `flush_content_invalidation()` 不在禁用名单里：它只做一次 swap（把累计的失效
    计数取走），不遍历任何表，正是"收口只做记账"该有的形状。
  * **一个同名函数都找不到 = 失败**。函数被改名或搬走时，门禁会静默地扫一个空集合
    然后打印 clean —— 那是所有静态门禁最坏的失败形态。找不到就报错。
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
MODEL = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'ara', 'model.rs')

# 宿主主线程上直接进入、且**每个 item 各来一次**的四个回调。
PER_ITEM_CALLBACKS = (
    'begin_editing',
    'create_playback_region',
    'update_playback_region',
    'destroy_playback_region',
)

# 宿主主线程上直接进入、一次编辑只来一次的收口点。
SETTLE_CALLBACKS = (
    'end_editing',
)

# 五个都在宿主主线程上：缺任何一个都说明门禁扫的是空集合。
CALLBACKS = PER_ITEM_CALLBACKS + SETTLE_CALLBACKS

# 会遍历整个文档 / 取宿主侧锁 / 睡线程的调用：它们与宿主主线程互斥，
# **五个回调一个都不许**。
BANNED_EVERYWHERE = (
    'refresh_ui_inventory(',
    'ui_scope(',
    'clear_renderers(',
    'sync_session_derived_tables(',
    'thread::sleep(',
)

# 全量重映射：收口点**必须**做（它就是在那里发生的），逐条回调一次都不许。
BANNED_PER_ITEM = BANNED_EVERYWHERE + (
    'publish_remap_now(',
    'rebuild_timeline_locked(',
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


def function_bodies(src, name):
    """返回**所有**同名 fn 的方法体：[(方法体起始下标, 方法体文本)]。

    同名函数可能定义在多个 impl 块里（trait 默认实现 + 具体实现），所以不能像只有
    一处定义那样只取第一个：漏掉的那一个正是最容易把 O(n) 工作写回去的地方。
    带上起始下标是为了把违规报到**行号**上 —— 报"某个函数里有问题"没法直接去改。
    """
    bodies = []
    for match in re.finditer(r'\bfn\s+' + re.escape(name) + r'\s*[<(]', src):
        index = src.find('{', match.end())
        if index < 0:
            continue
        depth = 0
        for cursor in range(index, len(src)):
            if src[cursor] == '{':
                depth += 1
            elif src[cursor] == '}':
                depth -= 1
                if depth == 0:
                    bodies.append((index + 1, src[index + 1:cursor]))
                    break
    return bodies


def clean(src):
    """剥掉注释、字符串字面量与 #[cfg(test)] 模块 —— 注释里提到这些名字不算违规。"""
    return strip_test_modules(strip_comments_and_strings(src))


def violations(src):
    """纯函数：给一份（已剥离注释 / 字符串 / 测试模块的）源码，返回问题清单。"""
    found = []
    for name in CALLBACKS:
        bodies = function_bodies(src, name)
        if not bodies:
            found.append(name + ' 一个都没找到：门禁扫的是空集合，不能当成通过')
            continue
        banned_names = BANNED_EVERYWHERE if name in SETTLE_CALLBACKS else BANNED_PER_ITEM
        for index, (body_start, body) in enumerate(bodies):
            for banned in banned_names:
                at = body.find(banned)
                if at < 0:
                    continue
                line = src.count('\n', 0, body_start + at) + 1
                where = name if len(bodies) == 1 else name + ' 第 ' + str(index + 1) + ' 处定义'
                found.append(
                    where + '（第 ' + str(line) + ' 行）调用了 ' + banned
                    + '：这是宿主主线程上的 O(n) 工作'
                )
    return found


GOOD_MODEL = '''
impl Editing for ModelHandle {
    fn begin_editing(&mut self, _document: &mut Self::Document) -> Result<(), AraError> {
        self.editing = true;
        self.session.set_in_edit_session(true);
        Ok(())
    }

    fn end_editing(&mut self, _document: &mut Self::Document) -> Result<(), AraError> {
        // 收口只做一次 swap：把累计的内容变化交给视图定时器去失效。
        self.session.flush_content_invalidation();
        self.session.note_remap_requested();
        Ok(())
    }
}

impl PlaybackRegions for ModelHandle {
    fn create_playback_region(&mut self) -> Result<usize, AraError> {
        self.session.note_content_invalidation();
        Ok(index)
    }

    fn update_playback_region(&mut self) -> Result<(), AraError> {
        self.session.note_content_invalidation();
        Ok(())
    }

    fn destroy_playback_region(&mut self, state: usize) {
        self.session.note_content_invalidation();
    }
}
'''

# 坏样本 1：end_editing 里同步跑一次全工程枚举（"粘贴 52 个 item 卡住宿主"的主因之一）。
BAD_END_EDITING = GOOD_MODEL.replace(
    '        self.session.note_remap_requested();',
    '        self.refresh_ui_inventory();',
)

# 坏样本 2：create_playback_region 里逐个失效渲染缓存（一次粘贴 = 52 次 revision 推进）。
BAD_CREATE = GOOD_MODEL.replace(
    '        self.session.note_content_invalidation();\n        Ok(index)',
    '        self.session.clear_renderers();\n        Ok(index)',
)

# 干净样本：这些名字只出现在注释里 —— 解释性文档不该被自己的门禁判成违规。
GOOD_COMMENT_ONLY = GOOD_MODEL.replace(
    '        self.session.note_remap_requested();',
    '        // 这里不调用 refresh_ui_inventory()，也不 publish_remap_now(now)。\n'
    '        self.session.note_remap_requested();',
)

# 坏样本 3：逐条回调里做全量重映射 —— 一次粘贴 52 次重映射，宿主必卡。
BAD_PER_ITEM_REMAP = GOOD_MODEL.replace(
    '        self.session.note_content_invalidation();\n        Ok(index)',
    '        self.publish_remap_now(now);\n        Ok(index)',
)

# 干净样本：收口点做全量重映射是**它该做的事**，不该被判成违规。
GOOD_SETTLE_REMAP = GOOD_MODEL.replace(
    '        self.session.note_remap_requested();',
    '        self.publish_remap_now(now);',
)

# 坏样本 4：收口点枚举宿主清单 —— 那是有预算的视图定时器该做的事。
BAD_SETTLE_INVENTORY = GOOD_MODEL.replace(
    '        self.session.note_remap_requested();',
    '        self.refresh_ui_inventory();',
)

# 坏样本 5：函数被改名 / 搬走 —— 门禁必须报错，而不是安静地扫空集合。
MISSING_CALLBACK = '''
fn begin_editing(&mut self) -> Result<(), AraError> {
    self.editing = true;
    Ok(())
}
'''


def self_test():
    if violations(clean(GOOD_MODEL)):
        raise SystemExit('check-host-callback-o1: self-test failed (clean shape flagged)')
    if not violations(clean(BAD_END_EDITING)):
        raise SystemExit('check-host-callback-o1: self-test failed (inventory in end_editing accepted)')
    if not violations(clean(BAD_PER_ITEM_REMAP)):
        raise SystemExit('check-host-callback-o1: self-test failed (remap in create accepted)')
    if violations(clean(GOOD_SETTLE_REMAP)):
        raise SystemExit('check-host-callback-o1: self-test failed (settle-point remap flagged)')
    if not violations(clean(BAD_SETTLE_INVENTORY)):
        raise SystemExit('check-host-callback-o1: self-test failed (inventory in end_editing accepted)')
    if not violations(clean(BAD_CREATE)):
        raise SystemExit('check-host-callback-o1: self-test failed (renderer clear in create accepted)')
    if violations(clean(GOOD_COMMENT_ONLY)):
        raise SystemExit('check-host-callback-o1: self-test failed (a comment was judged as a call)')
    if not violations(clean(MISSING_CALLBACK)):
        raise SystemExit('check-host-callback-o1: self-test failed (empty scan set accepted)')


def main():
    self_test()
    if not os.path.isfile(MODEL):
        raise SystemExit('check-host-callback-o1: missing ' + MODEL)
    with open(MODEL, encoding='utf-8') as handle:
        model = clean(handle.read())
    problems = violations(model)
    if problems:
        print('host callback O(1) violations:')
        for problem in problems:
            print('  ' + problem)
        print('')
        print('ARA 回调跑在宿主主线程上：它们只许记账（置原子量 / 登记请求），')
        print('真正的枚举、装配与失效要交给视图定时器那条有预算、可续跑的路径。')
        return 1
    print('host callback O(1): clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
