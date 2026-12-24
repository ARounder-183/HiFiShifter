#!/usr/bin/env python3
"""Gate for the user-facing MCP documentation bundle (docs + schemas + skill scripts)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path
from urllib.parse import unquote

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "scripts" / "release" / "mcp-docs.json"
TAURI_CONF = ROOT / "backend" / "src-tauri" / "tauri.conf.json"
BUILD_PS1 = ROOT / "scripts" / "build" / "build.ps1"
PACKAGE_SH = ROOT / "scripts" / "build" / "unix" / "package.sh"
LINUX_BUILD_SH = ROOT / "scripts" / "release" / "linux-packages" / "build.sh"
CHECK_INSTALLER = ROOT / "scripts" / "checks" / "check-installer.ps1"
CHECK_LINUX = ROOT / "scripts" / "checks" / "check-linux-packages.py"
WORKFLOW = ROOT / ".github" / "workflows" / "build.yml"
LINUX_APPIMAGE = ROOT / "scripts" / "build" / "linux-appimage.sh"
PLUGIN_LIB_SH = ROOT / "scripts" / "plugin" / "unix" / "lib.sh"
VST3_UNIX_BUILD = ROOT / "scripts" / "vst3" / "unix" / "build.sh"
CLAP_UNIX_BUILD = ROOT / "scripts" / "clap" / "unix" / "build.sh"
CLAP_WIN_BUILD = ROOT / "scripts" / "clap" / "windows" / "build.ps1"
PLUGIN_HUB_RS = ROOT / "backend" / "hifishifter-plugin" / "src" / "mcp" / "hub.rs"
PLUGIN_COMMANDS_RS = ROOT / "backend" / "hifishifter-plugin" / "src" / "editor" / "commands.rs"
MCP_DOCS = (ROOT / "docs" / "mcp.md", ROOT / "docs" / "mcp-api-reference.md")

REPO_ONLY_LINK_PREFIXES = ("../backend/", "../frontend/", "plans/", "../scripts/")

findings: list[str] = []


def report(message: str) -> None:
    findings.append(message)


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        report("cannot read %s: %s" % (path.relative_to(ROOT), error))
        return ""


def load_json(path: Path) -> dict:
    try:
        return json.loads(read(path))
    except json.JSONDecodeError as error:
        report("%s is not valid JSON: %s" % (path.relative_to(ROOT), error))
        return {}


def normalize_rel(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    text = text.rstrip("/")
    if not text or text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        return None
    parts = text.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return "/".join(parts)


def code_only_powershell(text: str) -> str:
    """Drop full-line comments and block comments; strings stay untouched."""
    text = re.sub(r"(?s)<#.*?#>", "", text)
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def code_only_shell(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def function_body(text: str, name: str, powershell: bool = False) -> str:
    if powershell:
        match = re.search(r"(?im)^\s*function\s+%s\b[^{\n]*\{" % re.escape(name), text)
    else:
        match = re.search(r"(?m)^%s\(\)\s*\{" % re.escape(name), text)
    if not match:
        return ""
    start = match.start()
    depth = 0
    in_string: str | None = None
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == in_string:
                in_string = None
            continue
        if char in ("'", '"'):
            in_string = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return text[start:]


def load_manifest() -> dict:
    manifest = load_json(MANIFEST)
    items = manifest.get("items")
    required = manifest.get("required_files")
    if not isinstance(items, list) or not items:
        report("mcp-docs.json has no non-empty items array")
        return {"items": [], "required_files": []}
    if not isinstance(required, list) or not required:
        report("mcp-docs.json has no non-empty required_files array")
        return {"items": [], "required_files": []}

    normalized_items: list[dict] = []
    destinations: dict[str, str] = {}
    for index, raw in enumerate(items):
        if not isinstance(raw, dict):
            report("items[%d] is not an object" % index)
            continue
        source = normalize_rel(raw.get("source"))
        destination = normalize_rel(raw.get("destination"))
        if source is None:
            report("items[%d].source is not a safe relative path: %r" % (index, raw.get("source")))
            continue
        if destination is None:
            report("items[%d].destination is not a safe relative path: %r" % (index, raw.get("destination")))
            continue
        key = destination.lower()
        if key in destinations:
            report("duplicate destination %s (also %s)" % (destination, destinations[key]))
        destinations[key] = destination
        source_path = ROOT / source
        if not source_path.exists():
            report("manifest source is missing: %s" % source)
        normalized_items.append(
            {"source": source, "destination": destination, "source_path": source_path}
        )

    sorted_items = sorted(normalized_items, key=lambda item: item["destination"].lower())
    for previous, current in zip(sorted_items, sorted_items[1:]):
        if current["destination"].lower().startswith(previous["destination"].lower() + "/"):
            report(
                "overlapping destinations: %s and %s"
                % (previous["destination"], current["destination"]),
            )

    required_files: list[str] = []
    for index, raw in enumerate(required):
        value = normalize_rel(raw)
        if value is None:
            report("required_files[%d] is not a safe relative path: %r" % (index, raw))
            continue
        covered = any(
            value == item["destination"] or value.startswith(item["destination"] + "/")
            for item in normalized_items
        )
        if not covered:
            report("required file %s is not covered by a manifest destination" % value)
        else:
            owner = next(
                item
                for item in normalized_items
                if value == item["destination"] or value.startswith(item["destination"] + "/")
            )
            remainder = value[len(owner["destination"]) :].lstrip("/")
            source_path = owner["source_path"]
            if remainder:
                source_path = source_path / remainder
            if not source_path.is_file():
                report("required file %s has no source file at %s" % (value, source_path.relative_to(ROOT)))
        required_files.append(value)
    return {"items": normalized_items, "required_files": required_files}


def check_tauri_resources(manifest: dict) -> None:
    config = load_json(TAURI_CONF)
    raw = (config.get("bundle") or {}).get("resources")
    if isinstance(raw, list):
        resources = {str(entry): str(entry) for entry in raw}
    elif isinstance(raw, dict):
        resources = {str(key): str(value) for key, value in raw.items()}
    else:
        report("tauri.conf.json has no bundle.resources map")
        return
    by_destination: dict[str, tuple[Path, str]] = {}
    for source, destination in resources.items():
        normalized = normalize_rel(destination)
        if normalized is not None:
            by_destination[normalized] = ((TAURI_CONF.parent / source).resolve(), source)
    for item in manifest["items"]:
        entry = by_destination.get(item["destination"])
        if entry is None:
            report(
                "tauri.conf.json bundle.resources does not declare %s (required by mcp-docs.json)"
                % item["destination"],
            )
            continue
        declared_source, raw_source = entry
        if declared_source != item["source_path"].resolve():
            report(
                "tauri.conf.json resource %s maps to %s, expected %s"
                % (raw_source, declared_source, item["source_path"]),
            )


def stages_docs(text: str) -> bool:
    return (
        "stage-mcp-docs.mjs" in text
        or ("docs" in text and "skills" in text and ("Copy-Item" in text or "cp -R" in text))
    )


def check_windows_build() -> None:
    text = code_only_powershell(read(BUILD_PS1))
    helper = function_body(text, "Write-McpDocs", powershell=True)
    if not helper:
        report("build.ps1 has no Write-McpDocs helper")
    elif "stage-mcp-docs.mjs" not in helper:
        report("build.ps1 Write-McpDocs does not call stage-mcp-docs.mjs")
    app = function_body(text, "Write-AppPayload", powershell=True)
    if not app:
        report("build.ps1 has no Write-AppPayload function")
    elif not ("Write-McpDocs" in app or stages_docs(app)):
        report("build.ps1 Write-AppPayload does not stage the MCP docs bundle")
    portable_index = text.find("$portable = Join-Path $dist 'HiFiShifter'")
    portable = text[portable_index:] if portable_index >= 0 else ""
    if not portable:
        report("build.ps1 has no Windows portable staging section")
    elif not ("Write-McpDocs" in portable or stages_docs(portable)):
        report("build.ps1 portable zip section does not stage the MCP docs bundle")
    if "check-mcp-docs-bundle.py" not in text or "--zip" not in text:
        report("build.ps1 does not verify the actual portable zip entries with check-mcp-docs-bundle.py --zip")


def check_unix_build() -> None:
    text = code_only_shell(read(PACKAGE_SH))
    stage_linux = function_body(text, "stage_linux_payload")
    if not stage_linux:
        report("package.sh has no stage_linux_payload function")
    else:
        for needle, why in (
            ("$app_dir/usr/lib/HiFiShifter/docs", "AppDir docs"),
            ("$app_dir/usr/lib/HiFiShifter/skills", "AppDir skills"),
            ("$stage/app/docs", "stage/app/docs"),
            ("$stage/app/skills", "stage/app/skills"),
            ("docs/mcp.md", "docs/mcp.md presence check"),
        ):
            if needle not in stage_linux:
                report("package.sh stage_linux_payload does not handle %s (%s)" % (needle, why))
    macos = function_body(text, "package_macos_unified")
    if not macos:
        report("package.sh has no package_macos_unified function")
    elif "stage-mcp-docs.mjs" not in macos or "Contents/Resources" not in macos:
        report("package_macos_unified does not verify Contents/Resources MCP docs")

    linux_packager = code_only_shell(read(LINUX_BUILD_SH))
    contents_app = function_body(linux_packager, "contents_app")
    if not contents_app:
        report("linux-packages/build.sh has no contents_app function")
    else:
        for needle in ("/usr/lib/HiFiShifter/docs", "/usr/lib/HiFiShifter/skills"):
            if needle not in contents_app:
                report("linux-packages/build.sh contents_app does not install %s" % needle)


def check_plugin_resources() -> None:
    build_ps = code_only_powershell(read(BUILD_PS1))
    if "Write-McpDocs $resources" not in build_ps:
        report("build.ps1 does not stage MCP docs into the VST3 resource directory")
    if "Write-McpDocs $clapRes" not in build_ps:
        report("build.ps1 does not stage MCP docs into the CLAP resource directory")

    lib = code_only_shell(read(PLUGIN_LIB_SH))
    if "stage-mcp-docs.mjs" not in lib or "hfs_stage_mcp_docs" not in lib:
        report("plugin unix lib.sh has no shared MCP docs staging helper")
    for path, label in ((VST3_UNIX_BUILD, "VST3"), (CLAP_UNIX_BUILD, "CLAP")):
        if "hfs_stage_mcp_docs" not in code_only_shell(read(path)):
            report("%s unix build does not stage the MCP docs bundle" % label)
    if "stage-mcp-docs.mjs" not in read(CLAP_WIN_BUILD):
        report("clap/windows/build.ps1 does not stage the MCP docs bundle")
    hub = read(PLUGIN_HUB_RS)
    if "open_docs" not in hub or "resources_dir" not in hub:
        report("plugin MCP hub does not expose the bundled docs path/open entry")
    if '"plugin_mcp_open_docs"' not in read(PLUGIN_COMMANDS_RS):
        report("plugin editor commands do not dispatch plugin_mcp_open_docs")


def check_artifact_assertions() -> None:
    installer = code_only_powershell(read(CHECK_INSTALLER))
    for needle in (
        "docs\\mcp.md",
        "docs\\headless-agent-protocol.md",
        "docs\\schemas\\mcp-tools.schema.json",
        "skills\\hfs-use\\SKILL.md",
    ):
        if needle not in installer:
            report("check-installer.ps1 does not assert installed %s" % needle)

    linux_check = read(CHECK_LINUX)
    for needle in ("/usr/lib/HiFiShifter/docs", "/usr/lib/HiFiShifter/skills"):
        if needle not in linux_check:
            report("check-linux-packages.py does not check %s" % needle)

    appimage = read(LINUX_APPIMAGE)
    for needle in (
        "usr/lib/HiFiShifter/docs/mcp.md",
        "usr/lib/HiFiShifter/docs/schemas/mcp-tools.schema.json",
        "usr/lib/HiFiShifter/skills/hfs-use/SKILL.md",
    ):
        if needle not in appimage:
            report("linux-appimage.sh verify does not assert %s" % needle)

    workflow = read(WORKFLOW)
    required_workflow_paths = (
        "usr/lib/HiFiShifter/docs/mcp.md",
        "usr/lib/HiFiShifter/docs/schemas/mcp-tools.schema.json",
        "usr/lib/HiFiShifter/skills/hfs-use/SKILL.md",
        "usr/lib/HiFiShifter/skills/hfs-use/voicebank-production/prepare_voicebank.py",
        "Applications/HiFiShifter.app/Contents/Resources/docs/mcp.md",
        "Applications/HiFiShifter.app/Contents/Resources/skills/hfs-use/SKILL.md",
    )
    for needle in required_workflow_paths:
        if needle not in workflow:
            report("build.yml does not assert packaged %s" % needle)
    if "Assert Windows arm64 installer MCP docs" not in workflow:
        report("build.yml has no Windows arm64 installed-payload MCP docs assertion")


def check_doc_links(manifest: dict) -> None:
    covered_sources = [item["source"] for item in manifest["items"]]
    for doc in MCP_DOCS:
        if not doc.is_file():
            continue
        text = read(doc)
        for raw_link in re.findall(r"\[[^\]]*\]\(([^)]+)\)", text):
            link = raw_link.strip().strip("<>")
            if not link or link.startswith(("http://", "https://", "mailto:", "#")):
                continue
            link = unquote(link.split("#", 1)[0])
            if not link or link.startswith(REPO_ONLY_LINK_PREFIXES):
                continue
            target = (doc.parent / link).resolve()
            try:
                relative = target.relative_to(ROOT).as_posix()
            except ValueError:
                report("%s links outside the repository: %s" % (doc.relative_to(ROOT), raw_link))
                continue
            if not target.exists():
                report("%s has a broken relative link: %s" % (doc.relative_to(ROOT), raw_link))
                continue
            if relative.startswith(("docs/", "skills/")) and not any(
                relative == source or relative.startswith(source + "/")
                for source in covered_sources
            ):
                report(
                    "%s links to %s, which is not part of the MCP docs bundle"
                    % (doc.relative_to(ROOT), relative),
                )


def check_zip(zip_path: Path, manifest: dict) -> None:
    try:
        with zipfile.ZipFile(zip_path) as archive:
            names = {name.replace("\\", "/") for name in archive.namelist()}
    except (OSError, zipfile.BadZipFile) as error:
        report("cannot read zip %s: %s" % (zip_path, error))
        return
    for required in manifest["required_files"]:
        if not any(name == required or name.endswith("/" + required) for name in names):
            report("zip %s is missing %s" % (zip_path, required))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip",
        action="append",
        default=[],
        help="also assert that the given Windows portable zip contains the bundle",
    )
    args = parser.parse_args()

    manifest = load_manifest()
    check_tauri_resources(manifest)
    check_windows_build()
    check_unix_build()
    check_plugin_resources()
    check_artifact_assertions()
    check_doc_links(manifest)
    for zip_name in args.zip:
        check_zip(Path(zip_name), manifest)

    if findings:
        print("MCP docs bundle is inconsistent:")
        for finding in findings:
            print("  - " + finding)
        return 1

    print(
        "MCP docs bundle is consistent (%d item(s), %d required file(s))"
        % (len(manifest["items"]), len(manifest["required_files"])),
    )
    if args.zip:
        print("zip payload verified: " + ", ".join(args.zip))
    return 0


if __name__ == "__main__":
    sys.exit(main())
