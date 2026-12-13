#!/usr/bin/env python3
"""门禁：已知热路径文件里的 Warn / Error 必须走限流或边沿触发入口。

热路径指的是"被 per-clip / per-item / per-block 代码反复走到"的文件。在这类文件里
直接写 `log::warn!` / `log::error!` 不会报错、也不会崩，它只会让 WARN 渠道变成
"全部输出"：现场一份 84 秒的会话写了 8.3 MB，其中 `hifishifter_kernel::pitch_clip`
占 57.3% —— 而那些行全是逐 clip 的进度与降级读数，级别却都是 WARN。用户上报时唯一
能看到的那份 8 MiB 轮转里，真正的告警早就被它们冲掉了。

判定：下列文件里不得出现 `log::warn!(` / `log::error!(`。要记的读数走
`emit_limited_key` / `emit_limited` / `emit_limited_lazy` / `emit_on_change` /
`emit_pass_summary`（`pass_summary!`）—— 它们要么限流，要么只在结论变化时输出，
要么把一轮压成一行。

三点刻意的设计：

  * **注释与字符串里提到这些名字不算违规**。源码里有大量"这里为什么不用 log::warn!"
    的解释，先把注释与字符串字面量剥掉再扫，才不会被自己的说明判成违规。
  * **`log::trace!` 不在禁用名单里**：默认级别下它是关的，而"逐实体的细节"确实需要
    一个能开、能关的档位。
  * **任何一个热路径文件找不到 = 失败**。文件被改名或搬走时，门禁会安静地扫一个空
    集合然后打印 clean —— 那是所有静态门禁最坏的失败形态。
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))

# 被 per-clip / per-item / per-block 代码反复走到的文件。
HOT_FILES = (
    'backend/hifishifter-kernel/src/pitch_clip.rs',
    'backend/hifishifter-kernel/src/mixdown.rs',
    'backend/hifishifter-plugin/src/render/extension/ara.rs',
    'backend/hifishifter-plugin/src/render/extension/binding.rs',
    # Per-gesture / per-instance paths: the undo close exit runs on every gesture and the
    # editor link registry is walked by the 20 ms host tick.
    'backend/hifishifter-plugin/src/host/reaper/undo.rs',
    'backend/hifishifter-plugin/src/editor/routing.rs',
)

# 不许直接出现的两个级别入口。
BANNED = (
    'log::warn!',
    'log::error!',
)

# 允许的替代入口（报错信息里会列出来，作者不必再翻文档）。
SANCTIONED = (
    'emit_limited_key',
    'emit_limited_lazy',
    'emit_limited',
    'emit_on_change',
    'emit_pass_summary',
    'pass_summary!',
)


def strip_comments_and_strings(src):
    """剥掉 Rust 的注释与字符串字面量，保留换行与长度（行号因此不变）。

    原始串（`r"…"` / `r#"…"#`）也要认，否则一条含引号的原始串会把后面整段吃掉。
    """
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
    """把 `#[cfg(test)]` 模块整段抹掉：测试里的 WARN 不进生产日志。"""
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


def violations(sources):
    """纯函数：`sources` 是 {路径: 已剥离注释 / 字符串 / 测试模块的源码}。"""
    found = []
    for key in sorted(sources):
        src = sources[key]
        for name in BANNED:
            for match in re.finditer(re.escape(name) + r'\s*\(', src):
                line = src.count(chr(10), 0, match.start()) + 1
                found.append(
                    key + ':' + str(line) + ': 直接用了 ' + name + '('
                    + ' —— 热路径上的 Warn / Error 必须走限流或边沿触发入口'
                )
    return found


GOOD_LIMITED = """
pub fn note(clip: &Clip) {
    hifishifter_kernel::log_limiter::emit_limited_key(
        log::Level::Warn,
        "pitch_clip.unproducible",
        format_args!("clip {} produced nothing", clip.id),
    );
}
"""

GOOD_EDGE = """
pub fn note(flags: u32) {
    crate::log_limiter::emit_on_change(log::Level::Warn, "effect-flags", flags, || {
        format!("flags={flags}")
    });
}
"""

# 坏样本 1：逐 clip 的裸 WARN。
BAD_WARN = """
pub fn note(clip: &Clip) {
    log::warn!("clip {} produced nothing", clip.id);
}
"""

# 坏样本 2：裸 ERROR（同样会把真正独有的那条冲掉）。
BAD_ERROR = """
pub fn note(e: Error) {
    log::error!("mixdown failed: {e}");
}
"""

# 干净样本：这些名字只出现在注释里 —— 解释性文档不该被自己的门禁判成违规。
GOOD_COMMENT_ONLY = """
pub fn note(clip: &Clip) {
    // 这里不写 log::warn!(...) 也不写 log::error!(...)：逐 clip 的读数走限流入口。
    let _ = clip;
}
"""


def self_test():
    if violations({'a.rs': strip_comments_and_strings(GOOD_LIMITED)}):
        raise SystemExit('check-log-limiter-usage: self-test failed (limited call flagged)')
    if violations({'a.rs': strip_comments_and_strings(GOOD_EDGE)}):
        raise SystemExit('check-log-limiter-usage: self-test failed (edge call flagged)')
    if not violations({'a.rs': strip_comments_and_strings(BAD_WARN)}):
        raise SystemExit('check-log-limiter-usage: self-test failed (bare warn accepted)')
    if not violations({'a.rs': strip_comments_and_strings(BAD_ERROR)}):
        raise SystemExit('check-log-limiter-usage: self-test failed (bare error accepted)')
    if violations({'a.rs': strip_comments_and_strings(GOOD_COMMENT_ONLY)}):
        raise SystemExit('check-log-limiter-usage: self-test failed (a comment was judged as a call)')


def main():
    self_test()
    sources = {}
    missing = []
    for relative in HOT_FILES:
        path = os.path.join(REPO_ROOT, relative.replace('/', os.sep))
        if not os.path.isfile(path):
            missing.append(relative)
            continue
        with open(path, encoding='utf-8') as handle:
            sources[relative] = strip_test_modules(
                strip_comments_and_strings(handle.read())
            )
    if missing:
        raise SystemExit('check-log-limiter-usage: missing ' + ', '.join(missing))
    problems = violations(sources)
    if problems:
        print('hot-path log limiter violations:')
        for problem in problems:
            print('  ' + problem)
        print('')
        print('这些文件被 per-clip / per-item / per-block 代码反复走到。')
        print('直接写 WARN / ERROR 会让真正的告警被自己的读数冲掉，改用：')
        print('  ' + ' / '.join(SANCTIONED))
        print('逐实体的细节留给 log::trace!（默认关闭、可显式打开）。')
        return 1
    print('hot-path log limiter usage: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())