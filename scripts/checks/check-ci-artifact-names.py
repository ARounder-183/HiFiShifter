#!/usr/bin/env python3
"""Mechanical gate for the CI artifact names and the Windows toolchain import.

Every deliverable (CI artifact name and the file inside it) follows one scheme:
`HiFiShifter_v<version>_<platform-tag>-<kind>`, where <platform-tag> is the
build.yml matrix leg name and <kind> is installer / portable / unified / packages.

The cross-platform workflow builds five legs and uploads one artifact per leg.  Two
things can go wrong without any compiler ever running:

  * the upload glob is built from the matrix entry name, while the file itself is
    named by scripts/build/unix/package.sh from HFS_TAG (scripts/plugin/unix/lib.sh).
    Linux arm64 is spelled `aarch64` there (dpkg spelling, already part of published
    file names), so a leg named `linux-arm64` uploads nothing -- run 45953527512
    produced a 257 MB tarball and then failed with 'No files were found'.
  * a Windows leg that builds through an action instead of build.ps1 never imports
    the MSVC environment, so the pinned CMake generator (NMake Makefiles) has no
    nmake.exe and the kernel build script dies inside cmake configure.
  * the universal macOS leg is the one leg whose tag does not come from `uname`: it
    cross-compiles both architectures, so the packaging step has to preset
    HFS_PLATFORM_ARCH. Without it the artifact is named after the host and the upload
    glob matches nothing -- the same failure as the first bullet, from the other end.
  * Windows used to name its installer `windows-x64` and its portable zip a completely
    different `HiFiShifter-v<version>-portable-win-<arch>.zip`, so the uploaded artifact
    names disagreed with the files and with the other platforms.
  * macOS package.sh wrote `.sha256` sidecars next to the .pkg and uninstaller zip; the
    CI upload glob swept them into the artifact alongside GitHub's own digest.

All of them are naming/wiring mistakes, invisible to typecheck and to every unit test.
Exit code 0 when every rule holds.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/build.yml"
BUILD_PS1 = ROOT / "scripts/build/build.ps1"
LIB_SH = ROOT / "scripts/plugin/unix/lib.sh"
PACKAGE_SH = ROOT / "scripts/build/unix/package.sh"


def read(path: pathlib.Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise SystemExit("check-ci-artifact-names: cannot read %s: %s" % (path, error))


def matrix_entries(workflow: str) -> list[dict]:
    """Every `fromJSON(...)` matrix literal in the workflow (the shared five-leg matrix)."""
    entries: list[dict] = []
    for literal in re.findall(r"'(\[\{.*?\}\])'", workflow, re.DOTALL):
        try:
            parsed = json.loads(literal)
        except json.JSONDecodeError as error:
            raise SystemExit("check-ci-artifact-names: matrix literal is not JSON: %s" % error)
        if isinstance(parsed, list):
            entries.extend(item for item in parsed if isinstance(item, dict))
    if not entries:
        raise SystemExit("check-ci-artifact-names: no matrix literal found in build.yml")
    return entries


def platform_tag(name: str) -> str:
    """The tag scripts/plugin/unix/lib.sh computes for this leg (os + platform arch).

    The `-universal` leg is the exception: lib.sh takes HFS_PLATFORM_ARCH from the environment
    there (it has no single host architecture to describe), so the name is only honest if the
    packaging step presets it -- which rule 2b checks.
    """
    os_name, _, arch = name.partition("-")
    # lib.sh: Linux keeps dpkg's spelling for arm64; everything else uses uname's.
    platform_arch = "aarch64" if (os_name == "linux" and arch == "arm64") else arch
    return "%s-%s" % (os_name, platform_arch)


def code_only(text: str) -> str:
    """The text with whole-line comments removed, so a comment cannot satisfy a rule."""
    return "\n".join(line for line in text.splitlines() if not line.strip().startswith("#"))


def code_only_powershell(text: str) -> str:
    return code_only(text)


def step_block(workflow: str, step_name: str) -> str | None:
    """The YAML lines belonging to one step (up to the next `- name:` at the same level)."""
    lines = workflow.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "- name: " + step_name:
            indent = len(line) - len(line.lstrip())
            block = [line]
            for follow in lines[index + 1 :]:
                stripped = follow.strip()
                if stripped.startswith("- name:") and (len(follow) - len(follow.lstrip())) == indent:
                    break
                block.append(follow)
            return "\n".join(block)
    return None


def main() -> int:
    workflow = read(WORKFLOW)
    lib_sh = read(LIB_SH)
    package_sh = read(PACKAGE_SH)
    findings: list[str] = []

    # ── 1. The naming rule the gate encodes must still be the one the script uses ──
    if 'HFS_PLATFORM_ARCH="aarch64"' not in lib_sh:
        findings.append(
            "scripts/plugin/unix/lib.sh: the linux-arm64 -> aarch64 mapping disappeared; "
            "this gate's platform_tag() is now stale"
        )
    if '"$OUT_DIR/HiFiShifter_v${PRODUCT_VERSION}_${HFS_TAG}-unified"' not in package_sh:
        findings.append(
            "scripts/build/unix/package.sh: the macOS artifact is no longer "
            "HiFiShifter_v<version>_<tag>-unified.*; the upload glob must follow it"
        )
    if '"$OUT_DIR/HiFiShifter_v${PRODUCT_VERSION}_${HFS_TAG}-packages"' not in package_sh:
        findings.append(
            "scripts/build/unix/package.sh: the Linux artifact is no longer "
            "HiFiShifter_v<version>_<tag>-packages/; the upload glob must follow it"
        )

    # ── 2. Every matrix leg name must equal the tag the packager will emit ──
    for entry in matrix_entries(workflow):
        name = str(entry.get("name", ""))
        expected = platform_tag(name)
        if name != expected:
            findings.append(
                "build.yml matrix: leg %r uploads/announces %r, but package.sh names the "
                "artifact with tag %r -- the upload glob would match no file"
                % (name, name, expected)
            )

    # ── 2b. A universal leg's tag cannot come from uname ──
    packaging = step_block(workflow, "Package installers (Unix)") or ""
    for entry in matrix_entries(workflow):
        name = str(entry.get("name", ""))
        if name.endswith("-universal") and "HFS_PLATFORM_ARCH=universal" not in packaging:
            findings.append(
                "build.yml: leg %r is universal, but the packaging step never exports "
                "HFS_PLATFORM_ARCH=universal -- lib.sh would derive the tag from the host "
                "architecture and the upload glob would match nothing" % name
            )

    # ── 3. Each upload must glob the tag and the suffix its platform actually writes ──
    # Every upload follows the same tag/filename scheme; the glob suffix is what differs
    # between Windows (installer/portable), macOS (unified pkg/uninstaller zip) and Linux
    # (a directory of native packages plus the portable bundle).
    uploads = [
        ("Upload installer (Windows)", "installer", "-setup.exe"),
        ("Upload portable (Windows)", "portable", "-portable.zip"),
        ("Upload unified package (macOS)", "unified", "-unified.pkg"),
        ("Upload Linux packages", "packages", "-packages/**"),
    ]
    for step_name, kind, glob_suffix in uploads:
        upload = code_only(step_block(workflow, step_name) or "")
        if not upload:
            findings.append("build.yml: step %r is missing" % step_name)
            continue
        if "matrix.name" not in upload:
            findings.append(
                "build.yml: %r must glob ${{ matrix.name }} so it follows the matrix "
                "instead of a copy-pasted arch spelling" % step_name
            )
        if "HiFiShifter" not in upload or glob_suffix not in upload:
            findings.append(
                "build.yml: %r must upload HiFiShifter_*_${{ matrix.name }}%s"
                % (step_name, glob_suffix)
            )
        if ("steps.artifact-name.outputs.artifact-name }}" + "-%s" % kind) not in upload:
            findings.append(
                "build.yml: %r must name its artifact <product>_v<version>_<tag>-%s"
                % (step_name, kind)
            )
        if step_name == "Upload unified package (macOS)":
            for ext in ("-unified.pkg", "-uninstaller.zip"):
                if ext not in upload:
                    findings.append(
                        "build.yml: %r must upload the %s file" % (step_name, ext)
                    )
            for forbidden in (".sha256", "-unified.*", "-uninstaller.*"):
                if forbidden in upload:
                    findings.append(
                        "build.yml: %r must not sweep up macOS .sha256 sidecars "
                        "(found %r)" % (step_name, forbidden)
                    )

    # ── 3b. Windows files and CI artifact tags must agree with the matrix ──
    naming = code_only(step_block(workflow, "Determine artifact name") or "")
    if naming:
        for needle in ("tauri.conf.json", "matrix.name", "windows-x86_64", "windows-arm64", "artifact-name="):
            if needle not in naming:
                findings.append(
                    "build.yml: 'Determine artifact name' lost %r; the artifact tag must come "
                    "from tauri.conf.json and the matrix leg name" % needle
                )
    else:
        findings.append("build.yml: step 'Determine artifact name' is missing")
    for retired in ("Determine bundles artifact name", "Determine Windows installer artifact name",
                    "Determine Windows portable artifact name"):
        if retired in workflow:
            findings.append("build.yml: retired naming step %r is still present" % retired)

    build_ps1 = code_only_powershell(read(BUILD_PS1))
    for needle, why in (
        ("$hfsArch = if ($arch -eq 'arm64') { 'arm64' } else { 'x86_64' }",
         "Windows no longer maps its artifact tag to NSIS's x64 spelling"),
        ("'HiFiShifter_v' + $version + '_windows-' + $hfsArch + '-setup.exe'",
         "the installer filename no longer follows HiFiShifter_v<version>_<tag>-setup.exe"),
        ('"HiFiShifter_v${version}_windows-${hfsArch}-portable.zip"',
         "the portable zip filename no longer follows HiFiShifter_v<version>_<tag>-portable.zip"),
    ):
        if needle not in build_ps1:
            findings.append("scripts/build/build.ps1: %s" % why)
    for retired in ("portable-win-", "*portable*.zip"):
        if retired in build_ps1:
            findings.append("scripts/build/build.ps1: retired Windows artifact spelling %r is still present" % retired)

    # ── 3c. macOS must not emit .sha256 sidecars ──
    package_code = code_only(package_sh)
    if '"$pkg.sha256"' in package_code or '"$UNINSTALLER_BASE.zip.sha256"' in package_code:
        findings.append(
            "scripts/build/unix/package.sh: macOS still writes .sha256 sidecars; the CI upload "
            "would ship them alongside GitHub's own artifact digest"
        )

    # ── 4. Every Windows leg must go through build.ps1 ─────────────────────
    # [Why] Windows arm64 used to build through tauri-action: a separate process that never
    # imported the MSVC environment (nmake was missing) and produced a different,
    # Tauri-templated NSIS installer. Both Windows legs now share one build.ps1 step, which
    # dot-sources scripts/env/msvc-env.ps1 in-process and selects the arm64 toolset from
    # HFS_MSVC_TARGET_ARCH (derived from the host architecture).
    windows_build = step_block(workflow, "Build and package (Windows)")
    if windows_build is None:
        findings.append("build.yml: step 'Build and package (Windows)' is missing")
    else:
        if "build.ps1" not in windows_build:
            findings.append("build.yml: 'Build and package (Windows)' must call build.ps1")
        if "runner.os == 'Windows'" not in windows_build:
            findings.append("build.yml: 'Build and package (Windows)' must cover every Windows leg")
    if "Build and bundle (Windows arm64)" in workflow:
        findings.append(
            "build.yml: the Windows arm64 tauri-action step is back; both Windows legs must use build.ps1"
        )
    if "Import MSVC environment (Windows)" in workflow:
        findings.append(
            "build.yml: the Windows MSVC export step only serves a separate tauri-action process; "
            "build.ps1 imports the environment itself"
        )

    if findings:
        for finding in findings:
            print("check-ci-artifact-names: %s" % finding, file=sys.stderr)
        return 1
    print(
        "check-ci-artifact-names: every deliverable follows "
        "HiFiShifter_v<version>_<tag>-<kind>, macOS emits no .sha256 sidecars, "
        "and both Windows legs share the build.ps1 step"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())