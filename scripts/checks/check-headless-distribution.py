#!/usr/bin/env python3
"""Headless distribution gate.

The Headless CLI only exists for users if every build/packaging leg actually
builds and ships `hfs`.  A change can leave `cargo build -p hifishifter-headless`
green while the installers quietly stop carrying the binary.

This gate pins the wiring for all distribution legs, including the optional
install shape the user-facing installers expose:

  * Windows x86_64   build.ps1 -> optional headless stage -> installer bin + portable bin
  * Windows arm64    same build.ps1 + merged-installer.nsi (HFS_APP_ONLY, no VST3/CLAP)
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
require(workflow, "Build and package (Windows)", "build.yml has no Windows build step shared by x86_64 and arm64")
require(workflow, "build.ps1 -Target All -SkipFrontend -SkipVerify", "the Windows build step does not call build.ps1")
require(workflow, "Contents/MacOS/hfs", "build.yml does not assert the macOS hfs payload")
require(workflow, "/usr/bin/hifishifter-hfs", "build.yml does not assert the Linux hifishifter-hfs payload")
require(workflow, "usr/local/bin/hifishifter-hfs", "build.yml does not assert the macOS hifishifter-hfs launcher")
forbid(workflow, "tauri.conf.windows-arm64.json", "build.yml still routes arm64 through a Tauri-specific config")

# Windows arm64 shares build.ps1 + merged-installer.nsi with x86_64. The only differences are
# the missing VST3/CLAP payload (compiled out with HFS_APP_ONLY) and no vslib_x64.dll.
if os.path.exists(os.path.join(REPO_ROOT, "backend/src-tauri/tauri.conf.windows-arm64.json")):
    failures.append("tauri.conf.windows-arm64.json is back: arm64 must share build.ps1 + merged-installer.nsi")
if os.path.exists(os.path.join(REPO_ROOT, "scripts/release/windows-arm64-headless-hook.nsh")):
    failures.append("windows-arm64-headless-hook.nsh is back: arm64 must share merged-installer.nsi")
require(nsi, "HFS_APP_ONLY", "merged-installer.nsi has no HFS_APP_ONLY switch for the arm64 installer")
require(build_ps1, "HFS_APP_ONLY", "build.ps1 does not compile the arm64 installer with HFS_APP_ONLY")
require(build_ps1, "$isArm64", "build.ps1 has no arm64 branch")
require(build_ps1, "if (!$isArm64) { $headlessBuild += @('--features', 'vslib') }", "build.ps1 no longer keeps vslib off the arm64 headless build")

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
