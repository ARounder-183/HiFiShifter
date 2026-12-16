#!/usr/bin/env python3
"""Heavy work must not run inline on the WebView IPC thread.

A synchronous Tauri command runs on the thread that pumps the window's
message loop (see `commands/common.rs`). Anything that costs O(clips) or
O(notes) there is, by definition, a frozen window: the app keeps drawing
nothing while the command runs, and if it takes long enough Windows declares
"stopped interacting with Windows" and closes the process.

That is exactly what happened with Alt+Slip on a 115 second MIDI take: the
slip commit goes through `set_clips_state_bulk`, which cloned the whole
timeline, built a full payload and emitted it — all on the message-pump
thread. The log simply ended, because the thread that writes it had stopped
running.

Two rules:

  A. A non-async command body must not contain heavy work. The wrappers in
     `commands/*_commands.rs` are supposed to be thin; this rule keeps them
     thin.
  B. A curated list of commands must be `async`. Rule A cannot see through
     a delegating call (`playback::start_background_render(app)` contains no
     heavy token), so the ones that are known to be heavy are named here with
     the reason they are heavy.

Exit code 0 when both rules hold.
"""

from __future__ import annotations

import pathlib
import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCAN_ROOT = ROOT / "backend" / "src-tauri" / "src" / "commands"

# Inline escape hatch, same convention as check-timeline-payload-gate.py.
ESCAPE = "main-thread-work: allow"

# Rule A: tokens that mean "this body does work proportional to the project".
HEAVY_TOKENS = (
    "collect_clips_needing_render",
    "retain_clips_needing_work",
    "ensure_capacity",
    "global_rendered_clip_cache",
    "mixdown::render_",
    "for clip in",
    "for take in",
)

# Rule A: a timeline lock followed by a clone within this many lines is a deep
# copy of the whole timeline (every clip, every take, every MIDI note).
LOCK_CLONE_WINDOW = 8
LOCK_PATTERN = re.compile(r"\.timeline\s*\.\s*lock\s*\(")
CLONE_PATTERN = re.compile(r"\.clone\s*\(\s*\)")

# Rule B: commands that must be async. The value is why.
MUST_BE_ASYNC = {
    "start_background_render": (
        "collects the clips needing render, hashes render keys, grows the render "
        "cache and emits progress events"
    ),
    "set_clips_state_bulk": (
        "applies N clip patches, deep-copies the timeline for the audio engine and "
        "builds a scoped payload; this is the slip commit path"
    ),
    "get_param_frames": (
        "the frontend asks for it 19-30 times a second while a slip gesture is "
        "running (1137 times in one 60 second window in the field log); each call "
        "takes the timeline lock, fills three arrays frame by frame and may schedule "
        "background pitch analysis. Rule A cannot see this one because the cost is "
        "in the callee, so it is pinned by name instead"
    ),
}

COMMAND_ATTRIBUTE = re.compile(r"#\[tauri::command")
FUNCTION_HEAD = re.compile(
    r"^\s*pub\s+(async\s+)?fn\s+([A-Za-z0-9_]+)\s*(?:<[^>]*>)?\s*\(",
    re.MULTILINE,
)


def strip_noise(text: str) -> str:
    """Blank out comments and string literals so brace matching is reliable."""
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "/" and index + 1 < length and text[index + 1] == "/":
            while index < length and text[index] != "\n":
                out.append(" ")
                index += 1
            continue
        if char == "/" and index + 1 < length and text[index + 1] == "*":
            while index < length and not (text[index] == "*" and index + 1 < length and text[index + 1] == "/"):
                out.append("\n" if text[index] == "\n" else " ")
                index += 1
            out.append("  ")
            index += 2
            continue
        if char == "'":
            # Rust reuses the quote for lifetimes (`State<'_, AppState>`), so a
            # bare "'" must NOT start a literal — only 'x' and '\n' do.
            if index + 1 < length and text[index + 1] == "\\":
                out.append("   ")
                index += 4
                continue
            if index + 2 < length and text[index + 2] == "'":
                out.append("   ")
                index += 3
                continue
            out.append(char)
            index += 1
            continue
        if char == '"':
            quote = char
            out.append(" ")
            index += 1
            while index < length:
                if text[index] == "\\":
                    out.append(" ")
                    index += 1
                    if index < length:
                        out.append(" " if text[index] != "\n" else "\n")
                        index += 1
                    continue
                if text[index] == quote:
                    out.append(" ")
                    index += 1
                    break
                out.append(" " if text[index] != "\n" else "\n")
                index += 1
            continue
        out.append(char)
        index += 1
    return "".join(out)


def body_range(clean: str, open_index: int) -> int:
    """Index of the matching closing brace for the brace at `open_index`."""
    depth = 0
    for index in range(open_index, len(clean)):
        char = clean[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return len(clean) - 1


def line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def collect_commands(path: pathlib.Path):
    """Yield (name, is_async, body, body_offset) for every tauri command here."""
    raw = path.read_text(encoding="utf-8")
    clean = strip_noise(raw)
    for match in COMMAND_ATTRIBUTE.finditer(clean):
        # The attribute is followed by the function signature on a later line.
        head = FUNCTION_HEAD.search(clean, match.end())
        if head is None:
            continue
        # Guard against picking up a function from a different, later attribute.
        if "#[" in clean[match.end() : head.start()]:
            continue
        name = head.group(2)
        is_async = head.group(1) is not None
        paren_open = clean.index("(", head.start())
        paren_close = clean.index(")", paren_open)
        brace = clean.find("{", paren_close)
        if brace < 0:
            continue
        end = body_range(clean, brace)
        yield name, is_async, raw[brace : end + 1], brace


def main() -> int:
    if not SCAN_ROOT.is_dir():
        raise SystemExit(f"check-main-thread-work: missing {SCAN_ROOT}")

    findings: list[str] = []
    seen: dict[str, bool] = {}

    for path in sorted(SCAN_ROOT.rglob("*.rs")):
        relative = path.relative_to(ROOT).as_posix()
        for name, is_async, body, offset in collect_commands(path):
            seen[name] = is_async
            lines = body.splitlines()
            start_line = line_of(path.read_text(encoding="utf-8"), offset)

            if not is_async:
                for number, line in enumerate(lines, start=start_line):
                    if ESCAPE in line:
                        continue
                    for token in HEAVY_TOKENS:
                        if token in line:
                            findings.append(
                                f"{relative}:{number}: sync command '{name}' does work "
                                f"proportional to the project ({token})"
                            )
                    if LOCK_PATTERN.search(line):
                        window = "\n".join(lines[number - start_line : number - start_line + LOCK_CLONE_WINDOW])
                        if CLONE_PATTERN.search(window):
                            findings.append(
                                f"{relative}:{number}: sync command '{name}' clones the "
                                "whole timeline while holding the lock"
                            )

    for name, reason in sorted(MUST_BE_ASYNC.items()):
        if name not in seen:
            findings.append(f"command '{name}' not found (it is on the must-be-async list)")
        elif not seen[name]:
            findings.append(f"command '{name}' must be async: it {reason}")

    if findings:
        print(f"check-main-thread-work: {len(findings)} command(s) do heavy work on the IPC thread:")
        for finding in findings:
            print(f"  - {finding}")
        print(
            "\nSynchronous Tauri commands run inline on the thread that pumps the window\n"
            "message loop, so anything O(clips) or O(notes) there freezes the window.\n"
            "Make the command `async` and move the body into\n"
            "    tauri::async_runtime::spawn_blocking(move || { let state: State<'_, AppState> = app.state(); ... })\n"
            "See commands/playback_commands.rs::start_background_render.\n"
            f'If a line genuinely must stay, append "{ESCAPE}".'
        )
        return 1

    print(
        f"check-main-thread-work: {len(seen)} command(s) checked; none does heavy work on the IPC thread"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
