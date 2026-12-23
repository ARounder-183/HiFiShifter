#!/usr/bin/env python3
"""Static gate for the built-in `hifs recipe` template library.

The templates are product surface: IDs are stable, inputs are typed and bounded,
their rendered recipes must be valid `hifs-process/1` documents, and the docs
catalog must match the compiled-in registry. This gate catches drift before a
template can be advertised but fail to render or appear out of order.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = ROOT / "backend" / "hifishifter-headless" / "recipe-templates"
SOURCE = ROOT / "backend" / "hifishifter-headless" / "src" / "recipe_templates.rs"
DOC = ROOT / "docs" / "headless-scripting.md"
LOCALES_DIR = ROOT / "backend" / "hifishifter-headless" / "locales"
LOCALES = ("zh-CN", "zh-TW", "en-US", "ja-JP", "ko-KR")
FAST_GATES = ROOT / "scripts" / "checks" / "run-fast-gates.py"

NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
TEMPLATE_KEYS = {"schema", "id", "title_key", "summary_key", "requires", "inputs", "recipe"}
INPUT_KEYS = {"name", "type", "default", "min", "max", "unit", "description_key"}
RECIPE_KEYS = {"schema", "name", "track", "vars", "operations", "output"}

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


def source_order() -> list[str]:
    text = read_text(SOURCE)
    return re.findall(r'include_str!\("../recipe-templates/([^"]+)"\)', text)


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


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


def check_input(template_id: str, index: int, raw, catalogs: dict[str, dict[str, str]]) -> tuple[str, str] | None:
    where = f"template {template_id} inputs[{index}]"
    if not isinstance(raw, dict):
        fail(f"{where} is not an object")
        return None
    unknown = set(raw) - INPUT_KEYS
    if unknown:
        fail(f"{where} has unknown fields: {sorted(unknown)}")
    missing = {"name", "type", "default"} - set(raw)
    if missing:
        fail(f"{where} is missing required fields: {sorted(missing)}")
        return None
    name = raw.get("name")
    kind = raw.get("type")
    if not isinstance(name, str) or not NAME_RE.match(name):
        fail(f"{where} has invalid input name: {name!r}")
        return None
    if kind not in ("number", "boolean", "string"):
        fail(f"{where} has unsupported type: {kind!r}")
        return None
    default = raw.get("default")
    if kind == "number":
        if not is_number(default):
            fail(f"{where} number default must be finite, got {default!r}")
        minimum = raw.get("min")
        maximum = raw.get("max")
        if minimum is not None and not is_number(minimum):
            fail(f"{where} min must be a finite number")
        if maximum is not None and not is_number(maximum):
            fail(f"{where} max must be a finite number")
        if is_number(minimum) and is_number(maximum) and minimum > maximum:
            fail(f"{where} min must not exceed max")
        if is_number(default):
            if is_number(minimum) and default < minimum:
                fail(f"{where} default {default} is below min {minimum}")
            if is_number(maximum) and default > maximum:
                fail(f"{where} default {default} is above max {maximum}")
    elif kind == "boolean":
        if not isinstance(default, bool):
            fail(f"{where} boolean default must be true or false")
        if raw.get("min") is not None or raw.get("max") is not None:
            fail(f"{where} boolean input cannot declare min/max")
    else:
        if not isinstance(default, str):
            fail(f"{where} string default must be a string")
        if raw.get("min") is not None or raw.get("max") is not None:
            fail(f"{where} string input cannot declare min/max")
    unit = raw.get("unit")
    if unit is not None and (not isinstance(unit, str) or not unit.strip()):
        fail(f"{where} unit must be a non-empty string when present")
    description_key = raw.get("description_key")
    if description_key is not None:
        require_locale_key(catalogs, description_key, f"{where} description_key")
    return name, kind


def check_recipe(template_id: str, recipe, input_names: set[str]) -> None:
    where = f"template {template_id} recipe"
    if not isinstance(recipe, dict):
        fail(f"{where} is not an object")
        return
    unknown = set(recipe) - RECIPE_KEYS
    if unknown:
        fail(f"{where} has unknown top-level fields: {sorted(unknown)}")
    if recipe.get("schema") != "hifs-process/1":
        fail(f"{where} schema must be hifs-process/1, got {recipe.get('schema')!r}")
    operations = recipe.get("operations")
    if not isinstance(operations, list):
        fail(f"{where} operations must be an array")
    else:
        for index, operation in enumerate(operations):
            if not isinstance(operation, dict) or not isinstance(operation.get("kind"), str):
                fail(f"{where} operations[{index}] must be an object with a string kind")
    vars_raw = recipe.get("vars", [])
    if not isinstance(vars_raw, list):
        fail(f"{where} vars must be an array")
        return
    names: set[str] = set()
    for index, spec in enumerate(vars_raw):
        if not isinstance(spec, dict):
            fail(f"{where} vars[{index}] is not an object")
            continue
        name = spec.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            fail(f"{where} vars[{index}] has invalid name {name!r}")
            continue
        if name in names:
            fail(f"{where} has duplicate var {name}")
        names.add(name)
        if name in input_names:
            fail(f"{where} var {name} collides with a template input")
        has_value = "value" in spec
        has_expr = "expr" in spec
        if has_value == has_expr:
            fail(f"{where} vars[{index}] must have exactly one of value or expr")
    if len(vars_raw) + len(input_names) > 256:
        fail(f"{where} expands to more than 256 vars")


def check_template(path: Path, catalogs: dict[str, dict[str, str]]) -> str | None:
    data = load_json(path)
    if not isinstance(data, dict):
        fail(f"{path.relative_to(ROOT)} is not a JSON object")
        return None
    unknown = set(data) - TEMPLATE_KEYS
    if unknown:
        fail(f"{path.name} has unknown fields: {sorted(unknown)}")
    missing = {"schema", "id", "title_key", "summary_key", "recipe"} - set(data)
    if missing:
        fail(f"{path.name} is missing required fields: {sorted(missing)}")
        return None
    if data.get("schema") != "hifs-recipe-template/1":
        fail(f"{path.name} schema must be hifs-recipe-template/1, got {data.get('schema')!r}")
    template_id = data.get("id")
    if not isinstance(template_id, str) or not ID_RE.match(template_id):
        fail(f"{path.name} id must be lowercase kebab-case, got {template_id!r}")
        return None
    if path.stem != template_id:
        fail(f"{path.name} id {template_id!r} must match the file stem")
    require_locale_key(catalogs, data.get("title_key"), f"{path.name} title_key")
    require_locale_key(catalogs, data.get("summary_key"), f"{path.name} summary_key")
    requires = data.get("requires", [])
    if not isinstance(requires, list) or any(not isinstance(item, str) for item in requires):
        fail(f"{path.name} requires must be an array of strings")
    inputs = data.get("inputs", [])
    if not isinstance(inputs, list):
        fail(f"{path.name} inputs must be an array")
        return template_id
    input_names: set[str] = set()
    for index, raw in enumerate(inputs):
        checked = check_input(template_id, index, raw, catalogs)
        if checked is None:
            continue
        name, _kind = checked
        if name in input_names:
            fail(f"{path.name} has duplicate input {name}")
        input_names.add(name)
    check_recipe(template_id, data.get("recipe"), input_names)
    return template_id


def check_docs(order: list[str]) -> None:
    text = read_text(DOC)
    heading = re.search(r"^##\s+(?:\d+\.\s*)?内置配方\s*$", text, re.MULTILINE)
    if not heading:
        fail(f"{DOC.relative_to(ROOT)} has no 内置配方 section")
        return
    rest = text[heading.end():]
    next_heading = re.search(r"^##\s", rest, re.MULTILINE)
    section = rest[: next_heading.start()] if next_heading else rest
    ids = re.findall(r"^\|\s*`([a-z0-9-]+)`\s*\|", section, re.MULTILINE)
    if ids != order:
        fail(f"docs/headless-scripting.md template catalog {ids} does not match registry order {order}")
def main() -> int:
    catalogs = locale_catalogs()
    order = source_order()
    if not order:
        fail("recipe_templates.rs does not include any recipe-templates/*.json file")
    if len(order) != len(set(order)):
        fail(f"recipe_templates.rs includes a template more than once: {order}")
    disk = sorted(path.name for path in TEMPLATE_DIR.glob("*.json"))
    if set(order) != set(disk):
        fail(f"template files on disk {disk} do not match recipe_templates.rs registry {order}")
    ids: list[str] = []
    for filename in order:
        path = TEMPLATE_DIR / filename
        if not path.is_file():
            fail(f"recipe_templates.rs includes missing file {filename}")
            continue
        template_id = check_template(path, catalogs)
        if template_id:
            ids.append(template_id)
    if len(ids) != len(set(ids)):
        fail(f"duplicate template ids: {ids}")
    check_docs(ids)
    gates = read_text(FAST_GATES)
    if "check-headless-recipe-library.py" not in gates:
        fail("run-fast-gates.py does not run check-headless-recipe-library.py")
    if failures:
        print("Headless recipe library gate FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print(f"Headless recipe library OK: {len(ids)} templates, docs catalog and five locales agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
