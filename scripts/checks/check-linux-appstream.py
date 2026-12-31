#!/usr/bin/env python3
"""Linux AppStream metadata gate.

The Linux desktop integration needs a valid AppStream metainfo file: GNOME Software
and KDE Discover read the name, summary, licence, keywords and release history
from it, and appimagetool validates it during the repack. Without the file the
AppImage build can only silence the "AppStream upstream metadata is missing"
warning with --no-appstream -- which hides the gap instead of fixing it.

This gate pins:
  * the metainfo file exists and parses as AppStream 1.0 desktop-application;
  * id / launchable / desktop file agree and the required fields are non-empty;
  * the newest release version equals backend/src-tauri/tauri.conf.json and the
    version manifest tracks it (one source of truth for version bumps);
  * deb/rpm, AppImage and portable install points all reference the same file;
  * the AppImage repack no longer passes --no-appstream and CI validates it.

Run: python scripts/checks/check-linux-appstream.py
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
METAINFO = ROOT / "scripts" / "release" / "linux-packages" / "assets" / "com.arounder.hifishifter.metainfo.xml"
TAURI = ROOT / "backend" / "src-tauri" / "tauri.conf.json"
BUILD = ROOT / "scripts" / "release" / "linux-packages" / "build.sh"
APPIMAGE = ROOT / "scripts" / "build" / "linux-appimage.sh"
PORTABLE_INSTALL = ROOT / "scripts" / "release" / "linux-portable" / "install-user.sh"
PORTABLE_LIB = ROOT / "scripts" / "release" / "linux-portable" / "lib.sh"
PORTABLE_PACKAGE = ROOT / "scripts" / "build" / "unix" / "package.sh"
WORKFLOW = ROOT / ".github" / "workflows" / "build.yml"
VERSION_SOURCES = ROOT / "scripts" / "release" / "version-sources.json"
DESKTOP = ROOT / "scripts" / "release" / "linux-packages" / "assets" / "hifishifter.desktop"

findings: list[str] = []


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        raise SystemExit("check-linux-appstream: cannot read %s: %s" % (path, error))


def report(message: str) -> None:
    findings.append(message)


def text_of(parent: ET.Element, tag: str) -> str:
    node = parent.find(tag)
    if node is None or node.text is None:
        return ""
    return node.text.strip()


def main() -> int:
    if not METAINFO.is_file():
        print("missing AppStream metadata: %s" % METAINFO.relative_to(ROOT), file=sys.stderr)
        return 1

    source = read(METAINFO)
    try:
        root = ET.fromstring(source)
    except ET.ParseError as error:
        print("AppStream metadata is not valid XML: %s" % error, file=sys.stderr)
        return 1

    if root.tag != "component":
        report("root element must be <component>")
    if root.attrib.get("type") != "desktop-application":
        report("component type must be desktop-application")

    if text_of(root, "id") != "com.arounder.hifishifter":
        report("component id must be com.arounder.hifishifter")
    if text_of(root, "metadata_license") != "CC0-1.0":
        report("metadata_license must be CC0-1.0")
    if text_of(root, "project_license") != "MIT":
        report("project_license must be MIT")

    name = text_of(root, "name")
    if not name:
        report("missing <name>")
    summary = text_of(root, "summary")
    if not summary:
        report("missing <summary>")
    elif len(summary) > 80:
        report("summary is longer than 80 characters: %d" % len(summary))
    description_node = root.find("description")
    description = "".join(description_node.itertext()).strip() if description_node is not None else ""
    if not description:
        report("missing <description>")
    elif description == summary:
        report("description repeats the summary")

    launchables = [
        node.text.strip()
        for node in root.findall("launchable")
        if node.attrib.get("type") == "desktop-id" and node.text
    ]
    if launchables != ["hifishifter.desktop"]:
        report("launchable type=desktop-id must be hifishifter.desktop (found %r)" % launchables)
    if not DESKTOP.is_file():
        report("the referenced desktop file is missing: %s" % DESKTOP.relative_to(ROOT))

    homepage = [node.text.strip() for node in root.findall("url") if node.attrib.get("type") == "homepage" and node.text]
    if not homepage or not homepage[0].startswith("https://"):
        report("missing https homepage <url type=\"homepage\">")

    developer = root.find("developer")
    if developer is None or not text_of(developer, "name"):
        report("missing <developer><name>")
    elif not developer.attrib.get("id"):
        report("developer must carry an id")

    categories = [node.text.strip() for node in root.findall("categories/category") if node.text]
    if "AudioVideo" not in categories:
        report("categories must include AudioVideo")
    keywords = [node.text.strip() for node in root.findall("keywords/keyword") if node.text]
    if not keywords:
        report("missing <keywords>")

    provides = [node.text.strip() for node in root.findall("provides/mediatype") if node.text]
    if "application/x-hifishifter-project" not in provides:
        report("provides must include application/x-hifishifter-project")

    tauri = json.loads(read(TAURI))
    version = str(tauri.get("version", ""))
    releases = root.findall("releases/release")
    if not releases:
        report("missing <releases>")
    else:
        newest = releases[0].attrib.get("version", "")
        if newest != version:
            report("newest release version %r != tauri.conf.json version %r" % (newest, version))
        date = releases[0].attrib.get("date", "")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            report("release date must be YYYY-MM-DD: %r" % date)

    version_sources = json.loads(read(VERSION_SOURCES))
    if not any(
        source.get("path") == METAINFO.relative_to(ROOT).as_posix() and int(source.get("occurrences", 0)) >= 1
        for source in version_sources.get("sources", [])
    ):
        report("version-sources.json does not track the AppStream release version")

    build_sh = read(BUILD)
    if "/usr/share/metainfo/com.arounder.hifishifter.metainfo.xml" not in build_sh:
        report("linux-packages/build.sh does not install /usr/share/metainfo/com.arounder.hifishifter.metainfo.xml")
    if "$ASSETS_DIR/com.arounder.hifishifter.metainfo.xml" not in build_sh:
        report("linux-packages/build.sh does not reference the AppStream asset")

    appimage = read(APPIMAGE)
    if "usr/share/metainfo/com.arounder.hifishifter.metainfo.xml" not in appimage:
        report("linux-appimage.sh does not install the AppStream metadata")
    if "--no-appstream" in appimage:
        report("linux-appimage.sh still passes --no-appstream to appimagetool")

    install_sh = read(PORTABLE_INSTALL)
    if "com.arounder.hifishifter.metainfo.xml" not in install_sh:
        report("portable install-user.sh does not install the AppStream metadata")
    if "HFS_METAINFO_DIR" not in install_sh:
        report("portable install-user.sh does not use HFS_METAINFO_DIR")

    portable_lib = read(PORTABLE_LIB)
    if 'HFS_METAINFO_DIR="$data/metainfo"' not in portable_lib:
        report("portable lib.sh does not define HFS_METAINFO_DIR=$data/metainfo")

    if "com.arounder.hifishifter.metainfo.xml" not in read(PORTABLE_PACKAGE):
        report("scripts/build/unix/package.sh does not stage the AppStream metadata in the portable bundle")

    workflow = read(WORKFLOW)
    if "appstreamcli validate --no-net" not in workflow:
        report("build.yml does not run appstreamcli validate --no-net")
    if "com.arounder.hifishifter.metainfo.xml" not in workflow:
        report("build.yml does not assert the packaged AppStream metadata path")

    if findings:
        print("Linux AppStream metadata is inconsistent:")
        for finding in findings:
            print("  - " + finding)
        return 1

    print("Linux AppStream metadata OK: id=%s launchable=hifishifter.desktop version=%s" % ("com.arounder.hifishifter", version))
    return 0


if __name__ == "__main__":
    sys.exit(main())
