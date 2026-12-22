#!/usr/bin/env python3
"""Headless distribution gate.

The Headless CLI only exists for users if every build/packaging leg actually
builds and ships `hfs`.  A change can leave `cargo build -p hifishifter-headless`
green while the installers quietly stop carrying the binary.

This gate pins the wiring for all distribution legs, including the optional
install shape the user-facing installers expose:

  * Windows x86_64   build.ps1 -> optional headless stage -> installer bin + portable bin
  * Windows arm64    workflow step + tauri.conf.windows-arm64.json resource
  * macOS unified    package.sh -> hifishifter-hfs launcher + HiFiShifter.app/Contents/MacOS/hfs
  * Linux AppImage   linux-appimage.sh -> usr/bin/hifishifter-hfs
  * Linux deb/rpm    linux-packages contents_hfs -> /usr/bin/hifishifter-hfs
  * Linux portable   install-user.sh -> ~/.local/bin/hifishifter-hfs (optional hfs component)

It also pins the headless crate's default feature set: without `onnx` the
pitch analyser and vocoder fall back to stubs and `hfs` can never flatten a
pitch curve.
"""

import os
import sys

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, "..", ".."))


def read(relative):
    path = os.path.join(REPO_ROOT, relative)
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read()
    except OSError as error:
        return ""


failures = []


def require(text, needle, message):
    if needle not in text:
        failures.append(message)


def forbid(text, needle, message):
    if needle in text:
        failures.append(message)


build_ps1 = read("scripts/build/build.ps1")
require(build_ps1, "hifishifter-headless", "build.ps1 does not build hifishifter-headless")
require(build_ps1, "Write-HeadlessStage", "build.ps1 has no optional headless staging function")
require(build_ps1, "headless\\hfs.exe", "build.ps1 does not require the staged Headless CLI payload")
require(build_ps1, "hifishifter-hfs.cmd", "build.ps1 does not create the unambiguous command alias")
require(build_ps1, "/DHEADLESS_DIR=", "build.ps1 does not pass HEADLESS_DIR to the installer")
require(build_ps1, "Write-McpDocs $app", "build.ps1 does not write the docs bundle with the App payload")
# The CLI directory is added to PATH: docs staged there become command names and
# PATH-scanning agents' reading targets. Docs live in the App payload only.
forbid(build_ps1, "headless\\AGENT.md", "build.ps1 stages AGENT.md in the PATH-visible CLI payload")
forbid(build_ps1, "headless\\docs\\headless-cli.md", "build.ps1 stages the CLI manual in the PATH-visible CLI payload")
forbid(build_ps1, "headless\\skills\\hfs-use", "build.ps1 stages the skill in the PATH-visible CLI payload")

nsi = read("scripts/release/merged-installer.nsi")
require(nsi, "HFS_COMPONENT_HFS", "merged-installer.nsi has no Headless CLI component")
require(nsi, "AGENT.md", "merged-installer.nsi does not delete the installed agent protocol on uninstall")
require(nsi, "docs\\headless-cli.md", "merged-installer.nsi does not delete the installed CLI manual on uninstall")
require(nsi, "HEADLESS_DIR", "merged-installer.nsi does not consume the Headless CLI payload")
require(nsi, "HFS_GROUP_CLI", "merged-installer.nsi has no top-level Headless CLI group")
require(nsi, "HfsCliPage", "merged-installer.nsi has no Headless CLI directory page")
require(nsi, "HfsCliDir", "merged-installer.nsi has no customizable Headless CLI directory")
require(nsi, 'StrCpy $HfsCliDir "$INSTDIR\\bin"', "the Headless CLI directory does not default to the app's bin folder")
require(nsi, "HeadlessDir", "merged-installer.nsi does not record the Headless CLI directory for uninstall")
require(nsi, "HfsRemoveOldHeadlessPath", "merged-installer.nsi does not remove the old Headless CLI PATH entry on upgrade")
require(nsi, "HFS_COMPONENT_HFS_PATH", "merged-installer.nsi has no optional Headless CLI PATH component")
require(nsi, "HfsRemoveHeadlessPath", "merged-installer.nsi does not remove the Headless CLI PATH entry on uninstall")
require(nsi, "HFS_PATH_KEY", "merged-installer.nsi has no PATH registry key definition")
groups = [
    'SectionGroup /e "$(HFS_GROUP_APP)"',
    'SectionGroup /e "$(HFS_GROUP_CLI)"',
    'SectionGroup /e "$(HFS_GROUP_PLUGINS)"',
]
group_positions = [nsi.find(group) for group in groups]
if -1 in group_positions or group_positions != sorted(group_positions):
    failures.append(
        "merged-installer.nsi component groups must be ordered main program -> CLI -> plug-ins"
    )

package_sh = read("scripts/build/unix/package.sh")
require(
    package_sh,
    "scripts/build/headless/unix/build.sh",
    "package.sh does not call the Headless CLI build script",
)
require(package_sh, "Contents/MacOS/hfs", "package.sh is missing the macOS hfs binary")
require(package_sh, "/usr/local/bin/hifishifter-hfs", "package.sh does not stage the macOS CLI launcher")
require(package_sh, "macos_component_pkg hfs", "package.sh does not build the macOS hfs component")
require(package_sh, "stage/app/hifishifter-hfs", "package.sh does not stage hifishifter-hfs for Linux")
require(package_sh, '"$work/hifishifter-hfs"', "package.sh does not ship hifishifter-hfs in the Linux portable bundle")

linux_appimage = read("scripts/build/linux-appimage.sh")
require(linux_appimage, "usr/bin/hifishifter-hfs", "linux-appimage.sh does not require usr/bin/hifishifter-hfs")
require(
    linux_appimage,
    "scripts/build/headless/unix/build.sh",
    "linux-appimage.sh does not build hfs for the AppDir",
)

linux_packages = read("scripts/release/linux-packages/build.sh")
require(linux_packages, "contents_hfs", "linux-packages has no contents_hfs")
require(linux_packages, "/usr/bin/hifishifter-hfs", "linux-packages contents_hfs does not install hifishifter-hfs")
require(linux_packages, "hifishifter-hfs", "linux-packages does not build the hifishifter-hfs package")

install_user = read("scripts/release/linux-portable/install-user.sh")
require(install_user, "hifishifter-hfs", "install-user.sh does not install ~/.local/bin/hifishifter-hfs")
require(install_user, "has_component hfs", "install-user.sh does not make the Headless CLI an optional component")

workflow = read(".github/workflows/build.yml")
require(workflow, "hifishifter-headless", "build.yml does not build hifishifter-headless")
require(workflow, "tauri.conf.windows-arm64.json", "build.yml does not use the arm64 hfs resource config")
require(workflow, "Contents/MacOS/hfs", "build.yml does not assert the macOS hfs payload")
require(workflow, "/usr/bin/hifishifter-hfs", "build.yml does not assert the Linux hifishifter-hfs payload")
require(workflow, "usr/local/bin/hifishifter-hfs", "build.yml does not assert the macOS hifishifter-hfs launcher")

arm64_conf = read("backend/src-tauri/tauri.conf.windows-arm64.json")
require(arm64_conf, "hfs.exe", "tauri.conf.windows-arm64.json does not declare the hfs.exe resource")
require(arm64_conf, "installerHooks", "tauri.conf.windows-arm64.json does not wire the Headless CLI choice hook")
forbid(arm64_conf, "bin/AGENT.md", "tauri.conf.windows-arm64.json puts AGENT.md in the PATH-visible CLI directory")
forbid(arm64_conf, "bin/docs/headless-cli.md", "tauri.conf.windows-arm64.json puts the CLI manual in the PATH-visible CLI directory")
forbid(arm64_conf, "bin/skills/hfs-use", "tauri.conf.windows-arm64.json puts the skill in the PATH-visible CLI directory")

arm64_hook = read("scripts/release/windows-arm64-headless-hook.nsh")
require(arm64_hook, "NSIS_HOOK_PREINSTALL", "the arm64 headless hook does not ask before installing")
require(arm64_hook, "NSIS_HOOK_POSTINSTALL", "the arm64 headless hook cannot remove a declined CLI")
require(arm64_hook, "HFS_HEADLESS_PATH_HINT", "the arm64 headless hook has no PATH hint after installing the CLI")
require(arm64_hook, "AGENT.md", "the arm64 headless hook cannot remove AGENT.md when CLI is declined")
require(arm64_hook, "docs\\headless-cli.md", "the arm64 headless hook cannot remove the CLI manual when CLI is declined")

macos_generator = read("scripts/release/build-macos-pkg.mjs")
require(macos_generator, "installer_component_hfs", "the macOS installer does not offer the Headless CLI choice")

installer_strings = read("scripts/release/installer/installer_strings.nsh")
require(installer_strings, "HFS_GROUP_CLI", "installer_strings.nsh has no top-level CLI group label")
require(installer_strings, "HFS_CLI_DIR_TEXT", "installer_strings.nsh has no Headless CLI directory page copy")
require(installer_strings, "HFS_COMPONENT_HFS_PATH", "installer_strings.nsh has no HFS_COMPONENT_HFS_PATH label")
require(installer_strings, "HFS_DESC_HFS_PATH", "installer_strings.nsh has no HFS_DESC_HFS_PATH description")

mcp_docs = read("scripts/release/mcp-docs.json")
require(mcp_docs, "headless-agent-protocol.md", "mcp-docs.json does not bundle the agent protocol with the App")

headless_manifest = read("backend/hifishifter-headless/Cargo.toml")
require(
    headless_manifest,
    'default = ["onnx"]',
    "hifishifter-headless must enable onnx by default (pitch analysis would be a stub)",
)
require(
    headless_manifest,
    "hifishifter-kernel/onnx",
    "hifishifter-headless does not forward the onnx feature to the kernel",
)

if failures:
    print("Headless distribution wiring is incomplete:")
    for failure in failures:
        print("  - " + failure)
    sys.exit(1)

print("Headless distribution wiring is complete (Windows x64/arm64, macOS, Linux AppImage/deb/rpm/portable)")
