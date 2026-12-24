#!/usr/bin/env python3
"""Headless boundary gate.

The whole point of the headless runtime is that it must never pull a GUI or
audio-device stack into the process: no tauri, cpal, wry, webkit, rfd, trash or
tauri plugins in the dependency closure of `hifishifter-headless` or
`hifishifter-editor-service`.

This gate parses the workspace Cargo manifests (stdlib only, no cargo metadata)
and walks the local path-dependency closure of both crates.
"""

import os
import re
import sys

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, "..", ".."))
BACKEND = os.path.join(REPO_ROOT, "backend")

BANNED = ("tauri", "cpal", "wry", "webkit2gtk", "webkit", "rfd", "trash", "tauri-plugin")

TARGETS = ("hifishifter-headless", "hifishifter-editor-service")


def read_manifest(package_dir):
    path = os.path.join(BACKEND, package_dir, "Cargo.toml")
    with open(path, encoding="utf-8") as f:
        return f.read()


def parse_deps(text):
    """Return (name, path-or-None) pairs from [dependencies] and target tables."""
    deps = []
    section = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line.strip("[]")
            continue
        if section is None:
            continue
        if "dependencies" not in section:
            continue
        m = re.match(r"^([A-Za-z0-9_-]+)\s*=\s*(.+)$", line)
        if not m:
            continue
        name, value = m.group(1), m.group(2)
        path_match = re.search(r'path\s*=\s*"([^"]+)"', value)
        deps.append((name, path_match.group(1) if path_match else None))
    return deps


def main():
    failures = []
    visited = set()
    queue = list(TARGETS)
    while queue:
        name = queue.pop()
        if name in visited:
            continue
        visited.add(name)
        pkg_dir = os.path.join(BACKEND, name)
        if not os.path.isdir(pkg_dir):
            failures.append(f"missing crate directory: backend/{name}")
            continue
        text = read_manifest(name)
        for dep, path in parse_deps(text):
            lower = dep.lower()
            if any(lower == b or lower.startswith(b) for b in BANNED):
                failures.append(
                    f"{name} depends on banned GUI/audio-device crate '{dep}'"
                )
            if path:
                dep_dir = os.path.normpath(os.path.join(BACKEND, name, path))
                dep_name = os.path.basename(dep_dir)
                if os.path.isdir(dep_dir):
                    queue.append(dep_name)

    # Source-level guard: no tauri:: references in the two crates.
    for target in TARGETS:
        src_dir = os.path.join(BACKEND, target, "src")
        if not os.path.isdir(src_dir):
            continue
        for root, _dirs, files in os.walk(src_dir):
            for fname in files:
                if not fname.endswith(".rs"):
                    continue
                path = os.path.join(root, fname)
                with open(path, encoding="utf-8", errors="replace") as f:
                    text = f.read()
                if re.search(r"\btauri::", text) or re.search(r"^use\s+tauri\b", text, re.M):
                    failures.append(
                        f"{os.path.relpath(path, REPO_ROOT)} references tauri"
                    )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        return 1
    print(
        "headless boundary OK: no tauri/cpal/wry/webkit/rfd/trash in "
        + ", ".join(TARGETS)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
