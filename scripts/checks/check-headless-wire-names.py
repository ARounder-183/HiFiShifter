#!/usr/bin/env python3
"""Headless wire namespace gate.

The headless CLI has never shipped, so its wire names are still free to change.
This gate pins the namespace that AGENTS.md now requires: every headless wire
schema is `hifs-...`, revisions are `hifs1:<16 hex>`, and the temporary
`--hfs` / `HFS_BIN` compatibility aliases are gone.

It also guards the committed JSON Schema snapshots and the post-build smoke
script, which are the two places where a stale name would otherwise survive a
mechanical source rename.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Constants that define the wire namespace.  Values are pinned exactly so a
# later rename cannot quietly drift away from the documentation.
CONSTANTS = (
    ("backend/hifishifter-headless/src/envelope.rs", "HEADLESS_SCHEMA", "hifs-headless/1"),
    ("backend/hifishifter-headless/src/batch.rs", "BATCH_SCHEMA", "hifs-headless-batch/1"),
    ("backend/hifishifter-headless/src/batch.rs", "REPORT_SCHEMA", "hifs-headless-report/1"),
    ("backend/hifishifter-headless/src/batch.rs", "OUTPUTS_SCHEMA", "hifs-headless-outputs/1"),
    ("backend/hifishifter-headless/src/process.rs", "PROCESS_SCHEMA", "hifs-process/1"),
    ("backend/hifishifter-mcp-contract/src/agent_contract.rs", "AGENT_CONTRACT_VERSION", "hifs-agent-contract/1"),
)

# Built from fragments so this gate does not match itself when it scans
# scripts/checks.
LEGACY_PATTERNS = (
    "hfs" + "-headless/",
    "hfs" + "-headless-",
    "hfs" + "-process/",
    "hfs" + "-agent-contract/",
    "hfs" + "1:",
    "hfs" + ".log",
)

SCAN_DIRS = (
    ROOT / "backend" / "hifishifter-headless",
    ROOT / "backend" / "hifishifter-mcp-contract",
    ROOT / "docs",
    ROOT / "skills",
    ROOT / "scripts" / "checks",
)

SNAPSHOTS = (
    "hifs-headless-envelope.schema.json",
    "hifs-headless-batch.schema.json",
    "hifs-headless-report.schema.json",
    "hifs-headless-outputs.schema.json",
    "hifs-process.schema.json",
)


def read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def main() -> int:
    failures: list[str] = []

    for relative, name, expected in CONSTANTS:
        path = ROOT / relative
        text = read_text(path)
        if text is None:
            failures.append(f"missing constant file: {relative}")
            continue
        match = re.search(
            r'pub\s+const\s+' + re.escape(name) + r'\s*:\s*&str\s*=\s*"([^"]+)"\s*;',
            text,
        )
        if not match:
            failures.append(f"{relative}: cannot find constant {name}")
        elif match.group(1) != expected:
            failures.append(
                f"{relative}: {name} is {match.group(1)!r}, expected {expected!r}"
            )

    for directory in SCAN_DIRS:
        if not directory.is_dir():
            failures.append(f"missing scan directory: {directory.relative_to(ROOT)}")
            continue
        for root, dirs, files in os.walk(directory):
            dirs[:] = [name for name in dirs if name != "__pycache__"]
            for filename in files:
                path = Path(root) / filename
                relative = path.relative_to(ROOT).as_posix()
                if relative.startswith("docs/plans/"):
                    continue
                if path.suffix in {".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2"}:
                    continue
                text = read_text(path)
                if text is None:
                    continue
                for number, line in enumerate(text.splitlines(), 1):
                    for pattern in LEGACY_PATTERNS:
                        if pattern in line:
                            failures.append(
                                f"{relative}:{number}: legacy headless wire name {pattern!r}"
                            )

    schemas = ROOT / "docs" / "schemas"
    for path in sorted(schemas.glob("hfs" + "-headless*")):
        failures.append(f"legacy schema snapshot still exists: {path.name}")
    legacy_process = schemas / ("hfs" + "-process.schema.json")
    if legacy_process.exists():
        failures.append(f"legacy schema snapshot still exists: {legacy_process.name}")
    for name in SNAPSHOTS:
        if not (schemas / name).is_file():
            failures.append(f"missing headless schema snapshot: docs/schemas/{name}")

    smoke = ROOT / "scripts" / "checks" / "smoke-headless-cli.py"
    smoke_text = read_text(smoke)
    if smoke_text is None:
        failures.append("missing scripts/checks/smoke-headless-cli.py")
    else:
        if "--hifs" not in smoke_text:
            failures.append("smoke-headless-cli.py no longer accepts --hifs")
        if "HIFS_BIN" not in smoke_text:
            failures.append("smoke-headless-cli.py no longer reads HIFS_BIN")
        if "--hfs" in smoke_text:
            failures.append("smoke-headless-cli.py still accepts --hfs")
        if "HFS_BIN" in smoke_text:
            failures.append("smoke-headless-cli.py still reads HFS_BIN")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("headless wire names OK: hifs-* schemas, hifs1 revisions, no legacy aliases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
