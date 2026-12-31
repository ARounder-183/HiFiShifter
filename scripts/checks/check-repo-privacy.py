#!/usr/bin/env python3
"""Repository privacy gate: no concrete developer or CI machine paths in committed files.

[Why this gate exists] Hardcoded drive letters, user names, worktree locations, and
personal test-song directories leak developer privacy in source, comments, docs,
locales, and fixtures. Generic cross-platform fixtures such as `/tmp/song.wav`,
`C:/audio/a.wav`, or `C:/Program Files/...` are allowed; this gate rejects
concrete user names, project/worktree roots, and machine-specific folders.
CI does not run tests, so this static check is the enforcement boundary.

Exit codes: 0 = compliant, 1 = violation found.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[2]

# Generic patterns for concrete developer / runner identifiers, not generic fixtures.
# No literal developer usernames or personal project names belong in this file.
FORBIDDEN_PATTERNS = [
    # Any concrete home-user segment on Windows/Unix (generic placeholders exempt).
    r"(?:[A-Za-z]:[/\\]|[/\\])Users[/\\](?!me[/\\]|Me[/\\]|User[/\\]|user[/\\]|someone[/\\]|Someone[/\\]|Sample User[/\\]|Test User[/\\]|Runner[/\\]|runner[/\\]|a[/\\]|A[/\\]|x[/\\]|X[/\\]|y[/\\]|Y[/\\])[A-Za-z][A-Za-z0-9._-]*[/\\]",
    r"[/\\]home[/\\](?!(?:me|user|someone|u|a|x|runner|sample|example|demo)[/\\])[a-z][a-z0-9._-]*[/\\]",
    # Concrete checkout / worktree locations.
    r"[A-Za-z]:[/\\][^/\s]*\.worktrees[/\\]",
    r"[A-Za-z]:[/\\](?:Projects|code)[/\\]HiFiShifter(?:[/\\]|$)",
    r"(?:/Users/|/home/)[^/\s]+/code/HiFiShifter(?:[/\\]|$)",
    r"[A-Za-z]:[/\\][^/\s(),;]*[\u4e00-\u9fff][^/\s(),;]*[/\\][A-Za-z0-9_.-]+\\.(?:wav|ini|mid|midi)",
    r"[A-Za-z]:[/\\][^/\s(),;]*[\u4e00-\u9fff][^/\s(),;]*[/\\][A-Za-z0-9_.-]+[/\\]",
    r"[A-Za-z]:[/\\]VST[/\\]",
    r"[A-Za-z]:[/\\]Softwares[/\\]REAPER",
    r"[A-Za-z]:[/\\](?:Desktop|Documents|Downloads)[/\\]",
    r"[A-Za-z]:[/\\](?:pcm|private)[/\\]hfs-ui",
    r"[A-Za-z]:[/\\][^/\\\s]*hifishifter[-_][^/\\\s]*[/\\]",
    r"[/\\]Users[/\\]runner(?:[/\\]|$)",
    r"[/\\]home[/\\]runner(?:[/\\]|$)",
]
ALLOWED_SKIP_DIRS = {".git", "node_modules", "target", "dist", "backend/target"}
ALLOWED_SKIP_SUFFIXES = (".lock", ".png", ".jpg", ".jpeg", ".ico", ".svg", ".woff", ".woff2", ".zip", ".onnx", ".wav", ".mid", ".midi", ".exe", ".dll", ".so", ".dylib", ".aiff", ".flac", ".mp3")



def git_tracked_and_untracked_files():
    out = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
    )
    return [item.decode("utf-8", "surrogateescape") for item in out.split(b"\0") if item]



def main():
    compiled = [(pattern, re.compile(pattern)) for pattern in FORBIDDEN_PATTERNS]
    files = git_tracked_and_untracked_files()
    failures = []
    for rel in files:
        path = ROOT / rel
        if not path.is_file() or any(part in ALLOWED_SKIP_DIRS for part in path.parts):
            continue
        if path.name.endswith(ALLOWED_SKIP_SUFFIXES):
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            clean = re.sub(r"https?://\S+", "<URL>", line)
            for pattern, rx in compiled:
                if rx.search(clean):
                    failures.append(f"  - {rel}:{lineno} matches forbidden path pattern '{pattern}'")
                    break
    if failures:
        print("Repository privacy gate FAILED:")
        print("\n".join(failures[:80]))
        return 1
    print("Repository privacy gate OK: no concrete developer / CI paths in committed files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
