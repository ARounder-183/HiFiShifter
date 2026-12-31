#!/usr/bin/env python3
"""Build path sanitization gate: keep build-machine paths out of shipped artifacts.

[Why this gate exists] `--remap-path-prefix` and the debug-only
`env!("CARGO_MANIFEST_DIR")` fallbacks regress easily: one missing env script,
cc/CMake call site, or unguarded compile-time path puts developer / CI user names
back into panics, logs, symbol tables, or diagnostic bundles. This repository
must not hardcode any developer or runner-specific path. CI does not run unit
tests, so a static gate is required to pin this contract down.

Checks:
1. No hardcoded developer / CI path prefixes in build config or sanitizer sources;
2. `.cargo/config.toml` does not set `[target.*] rustflags` that override
   dynamic `RUSTFLAGS` with stale static prefixes;
3. `scripts/env/build-sanitize.ps1` derives `--remap-path-scope=all` and
   `--remap-path-prefix` from the current environment;
4. Native C/C++ build points (kernel build.rs cc/CMake) use build_sanitize;
5. No bare `env!("CARGO_MANIFEST_DIR")` in shipped Rust sources (only
   debug-guarded helpers or tests are allowed);
6. Vite explicitly disables sourcemaps;
7. CI workflows set dynamic sanitization flags and do not override them.

Exit codes: 0 = compliant, 1 = violation found.
"""

from __future__ import annotations

import pathlib
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[2]
CARGO_CONFIG = ROOT / ".cargo" / "config.toml"
SANITIZE_RS = ROOT / "backend" / "build-support" / "build_sanitize.rs"
SANITIZE_PS1 = ROOT / "scripts" / "env" / "build-sanitize.ps1"
KERNEL_BUILD_RS = ROOT / "backend" / "hifishifter-kernel" / "build.rs"
VITE_CONFIG = ROOT / "frontend" / "vite.config.ts"
BUILD_YML = ROOT / ".github" / "workflows" / "build.yml"
MOBILE_YML = ROOT / ".github" / "workflows" / "mobile.yml"

SHIPPED_RUST_SOURCES = [
    ROOT / "backend" / "hifishifter-kernel" / "src",
    ROOT / "backend" / "hifishifter-plugin" / "src",
    ROOT / "backend" / "src-tauri" / "src",
    ROOT / "backend" / "hifishifter-headless" / "src",
    ROOT / "backend" / "hifishifter-editor-service" / "src",
    ROOT / "backend" / "hifishifter-mcp" / "src",
]

# Build config must derive prefixes from the current environment; no concrete
# drive-letter / user / runner workspace path may be committed.
FORBIDDEN_PATTERNS = [
    r"[A-Za-z]:[/\\](?:Projects|Users|a)[/\\]",
    r"[/\\]Users[/\\]runner(?:[/\\]|$)",
    r"[/\\]home[/\\]runner(?:[/\\]|$)",
]


def main() -> int:
    failures: list[str] = []
    config = CARGO_CONFIG.read_text(encoding="utf-8")
    sanitize = SANITIZE_RS.read_text(encoding="utf-8")
    ps1 = SANITIZE_PS1.read_text(encoding="utf-8")

    # 1. No hardcoded build-machine paths anywhere in the sanitization layer.
    for path, text in (
        (CARGO_CONFIG, config),
        (SANITIZE_RS, sanitize),
        (SANITIZE_PS1, ps1),
    ):
        for prefix in FORBIDDEN_PATTERNS:
            if re.search(prefix, text):
                failures.append(f"{path.name} hardcodes build-machine path pattern {prefix!r}")

    # 2. Dynamic RUSTFLAGS comes from the env script, not static [target.*] rustflags.
    if re.search(r"^\[target\.[^\]]+\]\s*\nrustflags\s*=", config, re.M):
        failures.append(".cargo/config.toml must not override dynamic RUSTFLAGS with static rustflags")

    # 3. Env script derives flags from the current environment and stays idempotent.
    # rustc rejects a repeated '--remap-path-scope', so dot-sourcing the script
    # twice (for example via msvc-env.ps1 and a CI step) must not duplicate flags.
    for needle in (
        "--remap-path-scope=all",
        "--remap-path-prefix=",
        "HFS_BUILD_ROOT",
        "HFS_BUILD_HOME",
        "GITHUB_WORKSPACE",
        "USERPROFILE",
        "HOME",
        "Set-BuildPathSanitization",
        "-notlike '--remap-path-scope*'",
        "-notlike '--remap-path-prefix*'",
    ):
        if needle not in ps1:
            failures.append(f"scripts/env/build-sanitize.ps1 missing {needle}")
    for env_script in (ROOT / "scripts" / "env" / "msvc-env.ps1", ROOT / "scripts" / "env" / "android-env.ps1"):
        if "build-sanitize.ps1" in env_script.read_text(encoding="utf-8"):
            failures.append(f"{env_script.name} dot-sources build-sanitize.ps1 unconditionally; callers must dot-source it once")
    # Every PowerShell entrypoint that invokes cargo must dot-source the
    # sanitizer exactly once (the script is idempotent, so overlapping imports
    # from verify.ps1 / build.ps1 cannot duplicate rustc flags).
    for cargo_script in (
        ROOT / "scripts" / "build" / "build.ps1",
        ROOT / "scripts" / "build" / "android.ps1",
        ROOT / "scripts" / "clap" / "windows" / "build.ps1",
        ROOT / "scripts" / "clap" / "windows" / "verify.ps1",
        ROOT / "scripts" / "setup" / "export-msvc-env.ps1",
    ):
        text = cargo_script.read_text(encoding="utf-8")
        if "build-sanitize.ps1" not in text:
            failures.append(f"{cargo_script.relative_to(ROOT).as_posix()} runs cargo but does not dot-source build-sanitize.ps1")

    # 4. Native C/C++ build points must use the shared sanitizer.
    kernel = KERNEL_BUILD_RS.read_text(encoding="utf-8")
    for needle in [
        '#[path = "../build-support/build_sanitize.rs"]',
        "build_sanitize::sanitize_cc(",
        "build_sanitize::sanitize_cmake(",
    ]:
        if needle not in kernel:
            failures.append(f"kernel build.rs missing {needle}")
    if "-ffile-prefix-map=" not in sanitize or "/Brepro" not in sanitize:
        failures.append("build_sanitize.rs must cover both GCC/Clang and MSVC")

    # 5. No unguarded env!("CARGO_MANIFEST_DIR") in shipped Rust sources.
    for source_dir in SHIPPED_RUST_SOURCES:
        for path in sorted(source_dir.rglob("*.rs")):
            lines = path.read_text(encoding="utf-8").splitlines()
            for idx, line in enumerate(lines):
                if 'env!("CARGO_MANIFEST_DIR")' not in line:
                    continue
                context = "\n".join(lines[max(0, idx - 12) : idx + 1])
                wider = "\n".join(lines[max(0, idx - 40) : idx + 1])
                mod_at = max(
                    (i for i in range(idx, -1, -1) if re.match(r"\s*mod \w+ \{", lines[i])),
                    default=-1,
                )
                module_attrs = "\n".join(lines[max(0, mod_at - 3) : mod_at + 1]) if mod_at >= 0 else ""
                if (
                    "if !cfg!(debug_assertions)" in wider
                    or "cfg!(debug_assertions)" in wider
                    or "cfg(test)" in context
                    or "#[cfg(test)]" in wider
                    or "#[test]" in wider
                    or "cfg(test)" in module_attrs
                ):
                    continue
                rel = path.relative_to(ROOT).as_posix()
                failures.append(f"unguarded CARGO_MANIFEST_DIR in {rel}:{idx + 1}")

    # 6. Vite keeps sourcemaps off.
    if "sourcemap: false" not in VITE_CONFIG.read_text(encoding="utf-8"):
        failures.append("frontend/vite.config.ts must pin sourcemap: false")

    # 7. CI invokes the dynamic sanitizer and does not set RUSTFLAGS as a workflow env.
    for workflow in (BUILD_YML, MOBILE_YML):
        text = workflow.read_text(encoding="utf-8")
        if re.search(r"^\s*RUSTFLAGS\s*:", text, re.M):
            failures.append(f"{workflow.name} sets RUSTFLAGS directly; call build-sanitize.ps1 instead")
    for prefix in FORBIDDEN_PATTERNS:
        if re.search(prefix, BUILD_YML.read_text(encoding="utf-8")) or re.search(prefix, MOBILE_YML.read_text(encoding="utf-8")):
            failures.append(f"workflow hardcodes build-machine path pattern {prefix!r}")

    if failures:
        print("Build path sanitization gate FAILED:")
        for failure in failures:
            print("  - " + failure)
        return 1
    print("Build path sanitization gate OK: no hardcoded paths; dynamic rustc/cc/CMake/frontend sanitization")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
