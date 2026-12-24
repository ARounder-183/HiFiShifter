#!/usr/bin/env python3
"""Headless CLI surface gate.

The CLI is only usable if its --help actually explains every flag and if the
manual talks about the same flag set.  This gate pins the surface facts that
tend to rot silently:

  * every #[arg(long ...)] in hifs.rs has help text (a help= attribute or a doc
    comment on the field) -- clap prints an empty line otherwise;
  * every Command variant has a doc comment (a command with no summary is
    invisible in "hifs --help");
  * every --flag mentioned in docs/headless-cli.md exists in hifs.rs, and every
    long flag in hifs.rs is mentioned in the manual;
  * the dead no-op flags removed from the CLI (--temp-dir / --cache-dir /
    --keep-temp / --prepare) do not come back.
"""

import json
import os
import re
import sys

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, "..", ".."))
HFS_RS = os.path.join(REPO_ROOT, "backend", "hifishifter-headless", "src", "bin", "hifs.rs")
DOC = os.path.join(REPO_ROOT, "docs", "headless-cli.md")
LOCALES_DIR = os.path.join(REPO_ROOT, "backend", "hifishifter-headless", "locales")
LOCALE_FILES = ("zh-CN.json", "en-US.json", "zh-TW.json", "ja-JP.json", "ko-KR.json")

CLAP_BUILTIN_FLAGS = {"--help", "--version"}
DEAD_FLAGS = ("--temp-dir", "--cache-dir", "--keep-temp", "--prepare")


def read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def arg_attrs(lines):
    """Yield (start_line, end_line, attribute_text) for every #[arg(...)]."""
    i = 0
    while i < len(lines):
        if "#[arg(" in lines[i]:
            depth = 0
            j = i
            buf = []
            while j < len(lines):
                buf.append(lines[j])
                depth += lines[j].count("(") - lines[j].count(")")
                if depth <= 0:
                    break
                j += 1
            yield i, j, "\n".join(buf)
            i = j + 1
        else:
            i += 1


def has_doc_comment(lines, start):
    """A doc comment sits directly above the attribute (allow attribute lines)."""
    k = start - 1
    while k >= 0 and start - k <= 8:
        stripped = lines[k].strip()
        if stripped.startswith("///"):
            return True
        if stripped.startswith("#["):
            k -= 1
            continue
        if stripped == "":
            k -= 1
            continue
        # Attribute continuation lines (inside a multi-line #[arg(...)]) look
        # like string lists; tolerate them.
        if stripped.startswith(("\"", "]", ")")):
            k -= 1
            continue
        break
    return False


def field_name_after(lines, end_line):
    for k in range(end_line + 1, min(end_line + 6, len(lines))):
        match = re.match(r"^\s*(?:pub\s+)?([a-z_][a-z0-9_]*)\s*:", lines[k])
        if match:
            return match.group(1)
    return None


def source_long_flags(text, lines):
    flags = set(re.findall(r'long\s*=\s*"([a-z0-9-]+)"', text))
    flags = {"--" + f for f in flags}
    for start, end, attr in arg_attrs(lines):
        if re.search(r"\blong\b", attr) and not re.search(r"long\s*=", attr):
            name = field_name_after(lines, end)
            if name:
                flags.add("--" + name.replace("_", "-"))
    return flags


def main():
    failures = []
    source = read(HFS_RS)
    lines = source.splitlines()
    doc = read(DOC)

    # 1) every long option has help text.
    for start, end, attr in arg_attrs(lines):
        if not re.search(r"\blong\b", attr):
            continue
        if "help" in attr or has_doc_comment(lines, start):
            continue
        name = field_name_after(lines, end) or "<unknown>"
        failures.append(f"hifs.rs:{start + 1}: --{name.replace('_', '-')} has no help text or doc comment")

    # 2) every Command variant has a doc comment.
    command_block = re.search(r"enum Command \{(.*?)\n\}\n", source, re.S)
    if not command_block:
        failures.append("hifs.rs: could not locate enum Command")
    else:
        block = command_block.group(1)
        block_lines = block.splitlines()
        previous_end = 0
        for idx, line in enumerate(block_lines):
            match = re.match(r"^    ([A-Z][A-Za-z0-9]*)\s*[{(,]", line)
            if not match:
                continue
            segment = "\n".join(block_lines[previous_end:idx])
            if "///" not in segment:
                failures.append(f"hifs.rs: Command::{match.group(1)} has no doc comment")
            previous_end = idx

    # 3) docs <-> source flag parity.
    doc_flags = set(re.findall(r"--[a-z][a-z0-9-]*", doc)) - CLAP_BUILTIN_FLAGS
    source_flags = source_long_flags(source, lines)
    for flag in sorted(doc_flags - source_flags):
        failures.append(f"docs/headless-cli.md mentions {flag}, which does not exist in hifs.rs")
    for flag in sorted(source_flags - doc_flags):
        failures.append(f"hifs.rs defines {flag}, but docs/headless-cli.md never mentions it")

    # 4) no dead flags or no-op parameter patterns.
    for flag in DEAD_FLAGS:
        if flag in source or flag in doc:
            failures.append(f"dead no-op flag {flag} must not come back")
    for pattern in ("let _ = keep_temp", "prepare: _", "keep_temp:", "temp_dir:", "cache_dir:"):
        if pattern in source:
            failures.append(f"no-op pattern '{pattern}' found in hifs.rs")

    # 5) all five locale catalogs must be a closed, non-empty set of stable keys.
    catalogs = {}
    for name in LOCALE_FILES:
        path = os.path.join(LOCALES_DIR, name)
        if not os.path.isfile(path):
            failures.append(f"missing CLI locale catalog: {name}")
            continue
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        catalogs[name] = data
        if not isinstance(data, dict) or not data:
            failures.append(f"CLI locale catalog {name} is empty")
        elif any(not str(value).strip() for value in data.values()):
            failures.append(f"CLI locale catalog {name} has empty translations")
        elif any(not key.startswith("cli.") for key in data):
            failures.append(f"CLI locale catalog {name} has a non-namespaced key")
    if len(catalogs) == len(LOCALE_FILES):
        first = set(catalogs[LOCALE_FILES[0]])
        for name in LOCALE_FILES[1:]:
            missing = first - set(catalogs[name])
            extra = set(catalogs[name]) - first
            if missing or extra:
                failures.append(
                    f"CLI locale catalog {name} key set differs: missing={sorted(missing)[:3]} extra={sorted(extra)[:3]}"
                )

    # 6) source files must not carry raw user-facing Chinese CLI copy.
    for path in (HFS_RS, os.path.join(REPO_ROOT, "backend", "hifishifter-headless", "src", "describe.rs"), os.path.join(REPO_ROOT, "backend", "hifishifter-headless", "src", "envelope.rs")):
        for number, line in enumerate(read(path).splitlines(), 1):
            if re.search(r"[\u3400-\u9fff]", line):
                failures.append(f"{os.path.basename(path)}:{number}: raw Chinese CLI copy must move to locales/zh-CN.json")

    # 7) clap-visible doc comments are message keys and must exist in every catalog.
    doc_keys = set(re.findall(r"^\s*///\s*(cli\.[a-z0-9_.]+)\s*$", source, re.M))
    if doc_keys and len(catalogs) == len(LOCALE_FILES):
        for key in sorted(doc_keys):
            for name in LOCALE_FILES:
                if key not in catalogs[name]:
                    failures.append(f"hifs.rs doc comment key {key} is missing from {name}")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print(
        f"headless CLI surface OK: {len(source_flags)} long flags documented, "
        "all args have help text, all commands have doc comments, "
        f"{len(LOCALE_FILES)} locale catalogs aligned"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
