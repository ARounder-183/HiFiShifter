#!/usr/bin/env python3
"""Gate for the user-facing MCP / Agent documentation language policy.

Canonical agent-facing docs are Simplified Chinese. Machine identifiers stay
English, and human UI strings are localized separately. This gate rejects
English-only regressions and parallel locale-specific copies.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = ROOT / "skills" / "hfs-use"
AGENT_DOCS = (
    ROOT / "docs" / "mcp.md",
    ROOT / "docs" / "mcp-api-reference.md",
)
GUIDE_RS = ROOT / "backend" / "hifishifter-mcp-contract" / "src" / "guide.rs"
GOVERNANCE = ROOT / "docs" / "documentation-governance.md"
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LOCALE_SUFFIX = re.compile(r"(?:[._-](?:en|ja|ko|zh-tw|zh-cn|zh-hans|zh-hant))\.md$", re.IGNORECASE)
SKILL_DOC_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*\.md$")
SKILL_DIR_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
REPO_SKILLS = ROOT / ".github" / "skills"

findings: list[str] = []


def report(message: str) -> None:
    findings.append(message)


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        report("cannot read %s: %s" % (path.relative_to(ROOT), error))
        return ""


def cjk_count(text: str) -> int:
    return len(CJK_RE.findall(text))


def require_chinese(path: Path, minimum: int, label: str) -> str:
    text = read(path)
    if text and cjk_count(text) < minimum:
        report(
            "%s (%s) must use the canonical Simplified Chinese prose (found %d CJK characters, expected at least %d)"
            % (path.relative_to(ROOT), label, cjk_count(text), minimum),
        )
    return text


def check_skill_file_names() -> None:
    """Skill docs use lowercase kebab-case ASCII names; loader names are fixed."""
    for path in sorted(SKILL_DIR.rglob("*")):
        rel = path.relative_to(ROOT).as_posix()
        if path.is_dir():
            if path.name != "agents" and not SKILL_DIR_NAME.fullmatch(path.name):
                report("skill directory name must be lowercase kebab-case: %s" % rel)
        elif path.suffix == ".md" and path.name != "SKILL.md" and not SKILL_DOC_NAME.fullmatch(path.name):
            report("skill document name must be lowercase kebab-case: %s" % rel)
    for path in sorted(REPO_SKILLS.rglob("*")):
        rel = path.relative_to(ROOT).as_posix()
        if path.is_dir():
            if not SKILL_DIR_NAME.fullmatch(path.name):
                report("skill directory name must be lowercase kebab-case: %s" % rel)
        elif path.is_file() and path.name != "SKILL.md":
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*\.[a-z0-9]+", path.name):
                report("skill file name must be lowercase kebab-case: %s" % rel)


def check_agent_docs() -> None:
    for path in sorted(SKILL_DIR.rglob("*.md")):
        require_chinese(path, 100, "agent skill document")
        if LOCALE_SUFFIX.search(path.name):
            report("locale-specific agent skill copy is not allowed: %s" % path.relative_to(ROOT))
    for path in AGENT_DOCS:
        require_chinese(path, 1000, "MCP reference")
    for path in (ROOT / "docs").glob("mcp*.md"):
        if LOCALE_SUFFIX.search(path.name):
            report("locale-specific MCP document copy is not allowed: %s" % path.relative_to(ROOT))

    skill = read(SKILL_DIR / "SKILL.md")
    if "用户使用的语言" not in skill or "automationId" not in skill:
        report("skills/hfs-use/SKILL.md must keep the agent language convention")
    mcp = read(ROOT / "docs" / "mcp.md")
    if "用户使用的语言" not in mcp:
        report("docs/mcp.md must keep the agent language convention")

    governance = read(GOVERNANCE)
    if governance and cjk_count(governance) < 300:
        report("docs/documentation-governance.md must be written in Simplified Chinese")


def check_embedded_plugin_guide() -> None:
    text = read(GUIDE_RS)
    marker = "pub const PLUGIN_START_MARKDOWN"
    if marker not in text:
        report("guide.rs has no PLUGIN_START_MARKDOWN constant")
        return
    block = text.split(marker, 1)[1].split('"#;', 1)[0]
    if cjk_count(block) < 500:
        report("PLUGIN_START_MARKDOWN must use the canonical Simplified Chinese prose")


def main() -> int:
    check_skill_file_names()
    check_agent_docs()
    check_embedded_plugin_guide()
    if findings:
        print("MCP / Agent documentation language policy is inconsistent:")
        for finding in findings:
            print("  - " + finding)
        return 1
    print("MCP / Agent documentation language policy OK: canonical Chinese docs, no locale forks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
