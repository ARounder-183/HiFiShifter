#!/usr/bin/env python3
"""Static gate for the built-in `hifs flow` library.

The built-in flows are product surface: IDs are stable, params are typed and
bounded, their .hifs text must stay parseable, and the documentation catalog
must match the compiled-in registry in order. This gate catches drift before
a flow can be advertised but fail to parse or appear out of order.
"""

from __future__ import annotations

import json
import math
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FLOW_DIR = ROOT / "backend" / "hifishifter-headless" / "flow-definitions"
SOURCE = ROOT / "backend" / "hifishifter-headless" / "src" / "flow_builtins.rs"
STEP_SOURCE = ROOT / "backend" / "hifishifter-headless" / "src" / "flow_steps.rs"
DOC = ROOT / "docs" / "headless-scripting.md"
LOCALES_DIR = ROOT / "backend" / "hifishifter-headless" / "locales"
LOCALES = ("zh-CN", "zh-TW", "en-US", "ja-JP", "ko-KR")
FAST_GATES = ROOT / "scripts" / "checks" / "run-fast-gates.py"

NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
PARAM_RE = re.compile(
    r"^param\s+([A-Za-z_][A-Za-z0-9_]*)\s+(number|boolean|string)\s*=\s*(.+?)(?:\s+\[\s*(-?[0-9.]+)\s*\.\.\s*(-?[0-9.]+)\s*\])?\s*$"
)
VAR_RE = re.compile(r"^var\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$")
DIRECTIVES = {"param", "var", "step", "raw", "output"}

failures: list[str] = []


def fail(message: str) -> None:
    failures.append(message)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        fail(f"cannot read {path.relative_to(ROOT)}: {error}")
        return ""


def load_json(path: Path):
    try:
        return json.loads(read_text(path))
    except json.JSONDecodeError as error:
        fail(f"{path.relative_to(ROOT)} is not valid JSON: {error}")
        return None


def registry() -> list[tuple[str, str]]:
    """Return (id, include file) in declaration order."""
    text = read_text(SOURCE)
    entries: list[tuple[str, str]] = []
    for block in re.finditer(r"EmbeddedFlow\s*\{([^}]*)\}", text):
        body = block.group(1)
        id_match = re.search(r'id:\s*"([^"]+)"', body)
        file_match = re.search(r'file:\s*"([^"]+)"', body)
        if id_match and file_match:
            entries.append((id_match.group(1), file_match.group(1)))
    includes = re.findall(r'include_str!\("../flow-definitions/([^"]+)"\)', text)
    return entries, includes


def locale_catalogs() -> dict[str, dict[str, str]]:
    catalogs: dict[str, dict[str, str]] = {}
    for locale in LOCALES:
        path = LOCALES_DIR / f"{locale}.json"
        data = load_json(path)
        if isinstance(data, dict):
            catalogs[locale] = data
        else:
            fail(f"{path.relative_to(ROOT)} is not a JSON object")
    return catalogs


def require_locale_key(catalogs: dict[str, dict[str, str]], key: str, where: str) -> None:
    if not isinstance(key, str) or not key.strip():
        fail(f"{where} has an empty message key")
        return
    for locale, catalog in catalogs.items():
        if not str(catalog.get(key, "")).strip():
            fail(f"{where} key {key} is missing or empty in {locale}.json")


def step_names() -> set[str]:
    text = read_text(STEP_SOURCE)
    return set(re.findall(r'name:\s*"([a-z0-9-]+)"', text)) | {"raw"}


def check_param(flow_id: str, match: re.Match, catalogs: dict[str, dict[str, str]]) -> tuple[str, str] | None:
    name, kind, raw_default, raw_min, raw_max = match.groups()
    if not NAME_RE.match(name):
        fail(f"{flow_id}: invalid param name {name!r}")
        return None
    default_text = raw_default.strip()
    if kind == "number":
        try:
            default = float(default_text)
        except ValueError:
            fail(f"{flow_id}: param {name} number default is not numeric: {default_text!r}")
            return None
        if not math.isfinite(default):
            fail(f"{flow_id}: param {name} number default is not finite")
        if raw_min is not None and raw_max is not None:
            minimum, maximum = float(raw_min), float(raw_max)
            if minimum > maximum:
                fail(f"{flow_id}: param {name} min must not exceed max")
            if default < minimum or default > maximum:
                fail(f"{flow_id}: param {name} default {default} is outside {minimum}..{maximum}")
    elif kind == "boolean":
        if default_text not in ("true", "false"):
            fail(f"{flow_id}: param {name} boolean default must be true or false")
    elif kind == "string":
        if not (default_text.startswith('"') and default_text.endswith('"')) and not default_text:
            fail(f"{flow_id}: param {name} string default must be a quoted string")
    return name, kind


def check_flow(flow_id: str, path: Path, catalogs: dict[str, dict[str, str]]) -> list[str]:
    text = read_text(path)
    params: list[str] = []
    variables: list[str] = []
    available: set[str] = set()
    known_steps = step_names()
    saw_step = False
    for number, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        pieces = stripped.split(maxsplit=1)
        directive = pieces[0]
        rest = pieces[1].strip() if len(pieces) > 1 else ""
        if directive not in DIRECTIVES:
            fail(f"{path.name}:{number}: unknown directive {directive!r}")
            continue
        if directive == "param":
            match = PARAM_RE.match(stripped)
            if not match:
                fail(f"{path.name}:{number}: malformed param line")
                continue
            checked = check_param(flow_id, match, catalogs)
            if checked is None:
                continue
            name, _kind = checked
            if name in available:
                fail(f"{path.name}:{number}: duplicate param {name}")
            params.append(name)
            available.add(name)
        elif directive == "var":
            match = VAR_RE.match(stripped)
            if not match:
                fail(f"{path.name}:{number}: malformed var line")
                continue
            name, expr = match.groups()
            if name in available:
                fail(f"{path.name}:{number}: duplicate var {name}")
            for referenced in re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", expr):
                if referenced not in available:
                    fail(f"{path.name}:{number}: var {name} references unknown ${referenced}")
            variables.append(name)
            available.add(name)
        elif directive == "step":
            saw_step = True
            try:
                tokens = shlex.split(rest)
            except ValueError as error:
                fail(f"{path.name}:{number}: cannot parse step: {error}")
                continue
            if not tokens:
                fail(f"{path.name}:{number}: step needs a name")
                continue
            if tokens[0] not in known_steps:
                fail(f"{path.name}:{number}: unknown step {tokens[0]!r}")
            for token in tokens[1:]:
                if "=" not in token:
                    fail(f"{path.name}:{number}: step argument {token!r} is not KEY=VALUE")
                    continue
                _, value = token.split("=", 1)
                for referenced in re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", value):
                    if referenced not in available:
                        fail(f"{path.name}:{number}: step references unknown ${referenced}")
        elif directive == "raw":
            try:
                operation = json.loads(rest)
            except json.JSONDecodeError as error:
                fail(f"{path.name}:{number}: raw is not valid JSON: {error}")
                continue
            if not isinstance(operation, dict) or not isinstance(operation.get("kind"), str):
                fail(f"{path.name}:{number}: raw must be an object with a string kind")
            saw_step = True
        elif directive == "output":
            if not rest:
                fail(f"{path.name}:{number}: empty output line")
    if not saw_step:
        fail(f"{path.name}: flow has no step or raw line")
    for param in params:
        require_locale_key(catalogs, f"cli.flow.{flow_id.replace('-', '_')}.param.{param}", f"flow {flow_id}")
    require_locale_key(catalogs, f"cli.flow.{flow_id.replace('-', '_')}.title", f"flow {flow_id}")
    require_locale_key(catalogs, f"cli.flow.{flow_id.replace('-', '_')}.summary", f"flow {flow_id}")
    return params


def check_docs(order: list[str]) -> None:
    text = read_text(DOC)
    heading = re.search(r"^##\s+(?:\d+\.\s*)?内置 flow\s*$", text, re.MULTILINE)
    if not heading:
        fail(f"{DOC.relative_to(ROOT)} has no 内置 flow section")
        return
    rest = text[heading.end():]
    next_heading = re.search(r"^##\s", rest, re.MULTILINE)
    section = rest[: next_heading.start()] if next_heading else rest
    ids = re.findall(r"^\|\s*`([a-z0-9-]+)`\s*\|", section, re.MULTILINE)
    if ids != order:
        fail(f"docs/headless-scripting.md flow catalog {ids} does not match registry order {order}")


def main() -> int:
    catalogs = locale_catalogs()
    entries, includes = registry()
    order = [entry[0] for entry in entries]
    files = [entry[1] for entry in entries]
    if not order:
        fail("flow_builtins.rs declares no EmbeddedFlow entries")
    if len(order) != len(set(order)):
        fail(f"flow_builtins.rs declares duplicate flow ids: {order}")
    if files != includes:
        fail(f"flow_builtins.rs include order {includes} does not match EmbeddedFlow order {files}")
    disk = sorted(path.name for path in FLOW_DIR.glob("*.hifs"))
    if set(files) != set(disk):
        fail(f"flow files on disk {disk} do not match flow_builtins.rs registry {files}")
    for flow_id in order:
        if not ID_RE.match(flow_id):
            fail(f"flow id {flow_id!r} is not lowercase kebab-case")
    for flow_id, filename in entries:
        path = FLOW_DIR / filename
        if not path.is_file():
            fail(f"flow_builtins.rs includes missing file {filename}")
            continue
        if path.stem != flow_id:
            fail(f"{filename}: file stem does not match flow id {flow_id!r}")
        check_flow(flow_id, path, catalogs)
    check_docs(order)
    gates = read_text(FAST_GATES)
    if "check-headless-flow-library.py" not in gates:
        fail("run-fast-gates.py does not run check-headless-flow-library.py")
    if failures:
        print("Headless flow library gate FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(f"Headless flow library OK: {len(order)} flows, docs catalog and five locales agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
