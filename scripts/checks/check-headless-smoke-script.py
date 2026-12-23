#!/usr/bin/env python3
"""Headless smoke script gate.

scripts/checks/smoke-headless-cli.py is the post-build contract smoke for a
built hifs binary. No test harness imports it, so a stale local variable name
(hfs vs hifs) compiles fine and only explodes when a release manager runs the
script. This gate keeps the script runnable:

  * the source compiles as Python;
  * --help documents --hifs and no longer carries the --hfs compatibility alias;
  * pointing --hifs at a non-executable temp file fails through the script's
    own AssertionError path (exit 1), never a NameError traceback;
  * the old `hfs.` attribute access never comes back;
  * HIFS_BIN is the only binary override env var.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "checks" / "smoke-headless-cli.py"


def main() -> int:
    failures: list[str] = []
    source = SCRIPT.read_text(encoding="utf-8")

    try:
        compile(source, str(SCRIPT), "exec")
    except SyntaxError as error:
        failures.append(f"smoke-headless-cli.py does not compile: {error}")

    if re.search(r"\bhfs\s*\.", source):
        failures.append("smoke-headless-cli.py still reads an hfs.<attr> name (rename to hifs)")

    for needle in ("HIFS_BIN", "find_default_hifs"):
        if needle not in source:
            failures.append(f"smoke-headless-cli.py is missing {needle}")
    if "HFS_BIN" in source:
        failures.append("smoke-headless-cli.py still accepts the HFS_BIN compatibility env var")
    if "--hfs" in source:
        failures.append("smoke-headless-cli.py still accepts the --hfs compatibility alias")

    help_result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    help_text = (help_result.stdout or "") + (help_result.stderr or "")
    if help_result.returncode != 0:
        failures.append(f"smoke-headless-cli.py --help exited {help_result.returncode}")
    if "--hifs" not in help_text:
        failures.append("smoke-headless-cli.py --help does not document --hifs")
    if "--hfs" in help_text:
        failures.append("smoke-headless-cli.py --help still documents the --hfs alias")

    with tempfile.TemporaryDirectory(prefix="hfs-smoke-gate-") as tmp:
        fake = Path(tmp) / "not-a-hifs-binary"
        fake.write_text("not a hifs binary", encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--hifs", str(fake)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        output = (result.stdout or "") + (result.stderr or "")
        if "Traceback" in output or "NameError" in output:
            failures.append("smoke-headless-cli.py crashed with a traceback/NameError on a fake --hifs path")
        elif result.returncode != 1:
            failures.append(
                f"smoke-headless-cli.py on a fake --hifs path exited {result.returncode}, expected 1"
            )
        elif "smoke-headless-cli FAILED" not in output:
            failures.append("smoke-headless-cli.py did not report its own AssertionError message")

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        return 1
    print("headless smoke script OK: --hifs, HIFS_BIN and the error path are intact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
