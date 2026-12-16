#!/usr/bin/env python3
"""Gate: a Tauri command's named arguments must match what buildTauriArgs sends.

[Why this exists] check-command-gating.py only answers "is there some backend
that knows this method name?". It cannot see whether the *argument names* line
up. Tauri calls are JSON-object based: serde expects snake_case-ish names that
the #[tauri::command(rename_all = "camelCase")] attribute turns into camelCase
in JS. A mismatch is a runtime error on every call:

    invalid args `targets` for command `set_gain_preview`:
    missing field `clip_id`

That exact shape was in the field logs (92 + 21 lines) and no gate could see
it because the field was nested inside a serde enum whose enum-level
`rename_all` does not rename struct-variant fields.

Rules:
  * for every method that has a Tauri command, every literal key returned by
    buildTauriArgs must exist on the Rust side (as camelCase), and every
    non-injected Rust parameter must be sent by at least one branch;
  * a serde enum consumed from the frontend (GainPreviewTarget) must declare
    rename_all_fields = "camelCase" (or per-variant rename_all) when its
    variants have snake_case fields.
"""

from __future__ import annotations

import pathlib
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[2]
INVOKE = ROOT / "frontend" / "src" / "services" / "invoke.ts"
TAURI_COMMANDS = ROOT / "backend" / "src-tauri" / "src" / "commands"
ENGINE_COMMAND = ROOT / "backend" / "hifishifter-kernel" / "src" / "engine_command.rs"

INJECTED_TYPES = ("State<", "AppHandle", "Window", "WebviewWindow", "Webview", "Channel<")


def snake_to_camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


def balanced(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Index just after the balanced pair that begins at `start` (or -1)."""
    depth = 0
    i = start
    while i < len(text):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def tauri_commands() -> dict[str, dict[str, bool]]:
    """command name -> {camelCase JS argument name: required?}."""
    commands: dict[str, dict[str, bool]] = {}
    for path in sorted(TAURI_COMMANDS.glob("*.rs")):
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(r"#\[tauri::command[^\]]*\]\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)\s*\(", text):
            name = match.group(1)
            open_index = match.end() - 1
            close_index = balanced(text, open_index, "(", ")")
            if close_index < 0:
                continue
            args = text[open_index + 1 : close_index - 1]
            pieces: list[str] = []
            depth = 0
            current = ""
            for ch in args:
                if ch in "([{<":
                    depth += 1
                elif ch in ")]}>":
                    depth -= 1
                if ch == "," and depth == 0:
                    pieces.append(current)
                    current = ""
                else:
                    current += ch
            pieces.append(current)
            keys: dict[str, bool] = {}
            for piece in pieces:
                if ":" not in piece:
                    continue
                arg_name = piece.split(":", 1)[0].strip().split()[-1]
                arg_type = piece.split(":", 1)[1].strip()
                if any(t in arg_type for t in INJECTED_TYPES):
                    continue
                if arg_name not in ("self",):
                    keys[snake_to_camel(arg_name)] = "Option<" not in arg_type
            commands.setdefault(name, {}).update(keys)
    return commands


def build_args_literal_keys() -> dict[str, set[str]]:
    """method -> union of literal object keys returned by buildTauriArgs."""
    text = INVOKE.read_text(encoding="utf-8")
    start = text.find("export function buildTauriArgs")
    if start < 0:
        return {}
    body_start = text.find("{", start)
    body_end = balanced(text, body_start, "{", "}")
    body = text[body_start:body_end]
    result: dict[str, set[str]] = {}
    case_re = re.compile(r'case\s+"([A-Za-z0-9_]+)"\s*:')
    matches = list(case_re.finditer(body))
    for index, match in enumerate(matches):
        name = match.group(1)
        stop = matches[index + 1].start() if index + 1 < len(matches) else body.find("default:", match.end())
        if stop < 0:
            stop = len(body)
        block = body[match.end() : stop]
        keys: set[str] = set()
        # Scan every balanced object literal (including nested ternaries such as
        # `...(args[3] !== undefined ? { keepIndices: args[3] } : {})`).
        pos = 0
        while True:
            brace = block.find("{", pos)
            if brace < 0:
                break
            end = balanced(block, brace, "{", "}")
            if end < 0:
                break
            literal = block[brace + 1 : end - 1]
            depth = 0
            segment = ""
            pieces = []
            for ch in literal:
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                if ch == "," and depth == 0:
                    pieces.append(segment)
                    segment = ""
                else:
                    segment += ch
            pieces.append(segment)
            for piece in pieces:
                piece = piece.strip()
                if not piece or piece.startswith("..."):
                    continue
                m = re.match(r'"?([A-Za-z0-9_]+)"?\s*:', piece)
                if m:
                    keys.add(m.group(1))
            pos = brace + 1
        if keys:
            result.setdefault(name, set()).update(keys)
    return result


def main() -> int:
    commands = tauri_commands()
    literals = build_args_literal_keys()
    problems: list[str] = []
    checked = 0
    for method, keys in sorted(literals.items()):
        params = commands.get(method)
        if params is None:
            continue  # plugin-only or app-only stream; not a Tauri command
        checked += 1
        unknown = sorted(keys - set(params))
        missing = sorted(k for k, required in params.items() if required and k not in keys)
        if unknown:
            problems.append(
                f"buildTauriArgs({method}) sends {unknown}, but the Tauri command "
                f"takes {sorted(params)}"
            )
        if missing:
            problems.append(
                f"Tauri command {method} requires {missing}, but buildTauriArgs never sends it"
            )

    engine = ENGINE_COMMAND.read_text(encoding="utf-8")
    enum_pos = engine.find("pub enum GainPreviewTarget")
    if enum_pos < 0:
        problems.append("engine_command.rs: GainPreviewTarget enum is gone")
    else:
        before = engine[max(0, enum_pos - 400) : enum_pos]
        if "rename_all_fields" not in before and "camelCase" not in before:
            problems.append(
                "GainPreviewTarget: enum-level rename_all does not rename struct variant "
                "fields; add rename_all_fields = \"camelCase\""
            )
        body = engine[enum_pos : balanced(engine, engine.find("{", enum_pos), "{", "}")]
        snake_field = re.search(r"\n\s*([a-z][a-z0-9]*_[a-z0-9_]+)\s*:", body)
        if snake_field and "rename_all_fields" not in before:
            problems.append(
                f"GainPreviewTarget.{snake_field.group(1)} is snake_case but the enum has "
                "no rename_all_fields = \"camelCase\""
            )

    if problems:
        print("command argument contract mismatch:")
        for problem in problems:
            print("  - " + problem)
        return 1
    print(f"command argument gate: clean ({checked} Tauri commands checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
