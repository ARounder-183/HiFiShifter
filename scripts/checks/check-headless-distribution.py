#!/usr/bin/env python3
"""Headless distribution gate.

The headless CLI only exists for users if every build/packaging leg actually
builds and ships `hfs`.  A change can leave `cargo build -p hifishifter-headless`
green while the installers quietly stop carrying the binary.

This gate pins the wiring for all distribution legs:

  * Windows x86_64   build.ps1 -> app payload + portable zip
  * Windows arm64    workflow step + tauri.conf.windows-arm64.json resource
  * macOS unified    package.sh -> HiFiShifter.app/Contents/MacOS/hfs
  * Linux AppImage   linux-appimage.sh -> usr/bin/hfs
  * Linux deb/rpm    linux-packages contents_app -> /usr/bin/hfs
  * Linux portable   install-user.sh -> ~/.local/bin/hfs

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


build_ps1 = read("scripts/build/build.ps1")
require(build_ps1, "hifishifter-headless", "build.ps1 does not build hifishifter-headless")
require(build_ps1, "hfs.exe", "build.ps1 does not stage hfs.exe")
require(build_ps1, "app\\hfs.exe", "build.ps1 does not require app\\hfs.exe in the installer stage")

package_sh = read("scripts/build/unix/package.sh")
require(
    package_sh,
    "scripts/build/headless/unix/build.sh",
    "package.sh does not call the headless build script",
)
require(package_sh, "Contents/MacOS/hfs", "package.sh does not put hfs in the macOS App bundle")
require(package_sh, "stage/app/hfs", "package.sh does not stage hfs for the Linux payload")
require(package_sh, '"$work/hfs"', "package.sh does not ship hfs in the Linux portable bundle")

linux_appimage = read("scripts/build/linux-appimage.sh")
require(linux_appimage, "usr/bin/hfs", "linux-appimage.sh does not require usr/bin/hfs")
require(
    linux_appimage,
    "scripts/build/headless/unix/build.sh",
    "linux-appimage.sh does not build hfs for the AppDir",
)

linux_packages = read("scripts/release/linux-packages/build.sh")
require(linux_packages, "/usr/bin/hfs", "linux-packages contents_app does not install /usr/bin/hfs")

install_user = read("scripts/release/linux-portable/install-user.sh")
require(install_user, "$HFS_BIN_DIR/hfs", "install-user.sh does not install ~/.local/bin/hfs")

workflow = read(".github/workflows/build.yml")
require(workflow, "hifishifter-headless", "build.yml does not build hifishifter-headless")
require(workflow, "tauri.conf.windows-arm64.json", "build.yml does not use the arm64 hfs resource config")
require(workflow, "Contents/MacOS/hfs", "build.yml does not assert the macOS hfs payload")
require(workflow, "/usr/bin/hfs", "build.yml does not assert the Linux /usr/bin/hfs payload")

arm64_conf = read("backend/src-tauri/tauri.conf.windows-arm64.json")
require(arm64_conf, "hfs.exe", "tauri.conf.windows-arm64.json does not declare the hfs.exe resource")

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
