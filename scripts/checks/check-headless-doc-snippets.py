#!/usr/bin/env python3
"""Execute the classified headless CLI documentation snippets.

Every fenced block in docs/headless-cli.md, docs/headless-agent-protocol.md
and skills/hfs-use/headless.md must carry an explicit snippet class in its
fence info string: execute, fixture, model-required, synopsis, or illustrative.
Nothing is skipped silently. `execute` blocks run in a fresh temporary workspace
against the built hifs binary; model-required blocks are listed and skipped in
the fast gate unless --run-model is passed. Bash/PowerShell alternatives that
do not apply to the current platform are reported as platform skips.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
DOC_FILES = (
    ROOT / "docs" / "headless-cli.md",
    ROOT / "docs" / "headless-agent-protocol.md",
    ROOT / "docs" / "headless-scripting.md",
    ROOT / "skills" / "hfs-use" / "headless.md",
)
CLASSES = {"execute", "fixture", "model-required", "synopsis", "illustrative"}
FENCE = re.compile(r"^```([^\s`]+)([^\n]*)\n(.*?)^```\s*$", re.MULTILINE | re.DOTALL)


def fail(message: str) -> None:
    print(f"doc snippets: {message}", file=sys.stderr)
    raise SystemExit(1)


def find_hfs() -> Path:
    """Locate the CLI binary; docs use `hifs` on every platform."""
    explicit = os.environ.get("HIFS_BIN")
    names = ["hifs.exe", "hifs"]
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    for base in (ROOT / "backend" / "target" / "debug", ROOT / "backend" / "target" / "dist", ROOT / "dist" / "_stage" / "installer" / "headless"):
        candidates.extend(base / name for name in names)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    fail("no built hifs binary found; build hifishifter-headless or set HIFS_BIN")


def write_wav(path: Path, seconds: float, sample_rate: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        frames = bytearray()
        for index in range(int(seconds * sample_rate)):
            value = int(math.sin(2.0 * math.pi * 220.0 * index / sample_rate) * 0.2 * 32767)
            frames.extend(struct.pack("<h", value))
        output.writeframes(frames)


def make_environment(temp_root: Path, hifs: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = str(hifs.parent) + os.pathsep + env.get("PATH", "")
    env["HIFISHIFTER_CONFIG_DIR"] = str(temp_root / "config")
    env["HIFISHIFTER_LOG_DIR"] = str(temp_root / "logs")
    env["HIFISHIFTER_LANG"] = "en-US"
    env["HOME"] = str(temp_root)
    (temp_root / "config").mkdir(parents=True, exist_ok=True)
    return env


def path_map(temp_root: Path) -> list[tuple[str, str]]:
    def p(value: Path) -> str:
        return value.as_posix()
    return [
        ("D:/work/flatten.report.json", p(temp_root / "flatten.report.json")),
        ("D:/work/flatten-out", p(temp_root / "work" / "flatten-out")),
        ("D:/in/clip-01.wav", p(temp_root / "in" / "clip-01.wav")),
        ("D:/work/voice", p(temp_root / "work" / "voice")),
        ("D:/in/voice.wav", p(temp_root / "in" / "voice.wav")),
        ("D:/in", p(temp_root / "in")),
        ("/in/voice.wav", p(temp_root / "in" / "voice.wav")),
    ]


def rewrite_paths(text: str, mapping: list[tuple[str, str]]) -> str:
    # Replace to sentinels first: the replacement path itself contains
    # `/in/voice.wav`, so a later plain replace would rewrite it again.
    for index, (old, _new) in enumerate(mapping):
        text = text.replace(old, f"\x00HFS_PATH_{index}\x00")
    for index, (_old, new) in enumerate(mapping):
        text = text.replace(f"\x00HFS_PATH_{index}\x00", new)
    return text


def run_commands(commands: str, temp_root: Path, env: dict[str, str], timeout: int) -> None:
    for raw in commands.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        argv = shlex.split(line, posix=True)
        if not argv:
            continue
        resolved = shutil.which(argv[0], path=env.get("PATH"))
        if resolved:
            argv[0] = resolved
        try:
            result = subprocess.run(
                argv,
                cwd=temp_root,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            fail(f"cannot run command {line!r}: {error}")
        if result.returncode != 0:
            fail(
                f"command failed ({result.returncode}): {line}\n"
                f"stdout: {result.stdout[-3000:]}\nstderr: {result.stderr[-3000:]}"
            )


def run_powershell(script: str, temp_root: Path, env: dict[str, str], timeout: int) -> None:
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if not pwsh:
        fail("PowerShell is required to run the documented PowerShell snippet")
    snippet = temp_root / "snippet.ps1"
    wrapper = temp_root / "snippet-wrapper.ps1"
    snippet.write_text(script, encoding="utf-8")
    wrapper.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) { $PSNativeCommandUseErrorActionPreference = $true }\n"
        f". '{snippet.as_posix()}'\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [pwsh, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(wrapper)],
        cwd=temp_root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if result.returncode != 0:
        fail(
            f"PowerShell snippet failed ({result.returncode})\n"
            f"stdout: {result.stdout[-3000:]}\nstderr: {result.stderr[-3000:]}"
        )


def run_bash(script: str, temp_root: Path, env: dict[str, str], timeout: int) -> None:
    bash = shutil.which("bash")
    if not bash:
        fail("bash is required to run the documented bash snippet")
    path = temp_root / "snippet.sh"
    path.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [bash, str(path)],
        cwd=temp_root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if result.returncode != 0:
        fail(
            f"bash snippet failed ({result.returncode})\n"
            f"stdout: {result.stdout[-3000:]}\nstderr: {result.stderr[-3000:]}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-model", action="store_true", help="also execute model-required snippets")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()

    hifs = find_hfs()
    counts: dict[str, int] = {name: 0 for name in sorted(CLASSES)}
    model_skipped = 0
    platform_skipped = 0
    executed = 0
    total_blocks = 0

    with tempfile.TemporaryDirectory(prefix="hfs-doc-snippets-") as temp_dir:
        temp_root = Path(temp_dir)
        if " " in str(temp_root):
            fail(f"temporary workspace contains a space, cannot safely substitute unquoted doc paths: {temp_root}")
        mapping = path_map(temp_root)
        write_wav(temp_root / "in" / "voice.wav", 10.0)
        write_wav(temp_root / "in" / "clip-01.wav", 2.0)
        (temp_root / "work" / "voice").mkdir(parents=True, exist_ok=True)
        (temp_root / "work" / "flatten-out").mkdir(parents=True, exist_ok=True)
        env = make_environment(temp_root, hifs)

        for doc in DOC_FILES:
            if not doc.is_file():
                fail(f"missing documentation source {doc}")
            text = doc.read_text(encoding="utf-8")
            for match in FENCE.finditer(text):
                total_blocks += 1
                language = match.group(1)
                info = match.group(2).split()
                classes = [token for token in info if token in CLASSES]
                if len(classes) != 1:
                    line = text.count("\n", 0, match.start()) + 1
                    fail(
                        f"{doc.relative_to(ROOT)}:{line} must carry exactly one snippet class "
                        f"({', '.join(sorted(CLASSES))}); found {classes or 'none'}"
                    )
                klass = classes[0]
                counts[klass] += 1
                body = rewrite_paths(match.group(3), mapping)
                if klass == "synopsis":
                    for raw in body.splitlines():
                        line = raw.strip()
                        if line and not line.startswith("hifs"):
                            fail(f"synopsis block in {doc.name} has non-hifs line: {line!r}")
                    continue
                if klass == "illustrative":
                    if language == "json":
                        try:
                            json.loads(body)
                        except json.JSONDecodeError as error:
                            fail(f"illustrative JSON in {doc.name} is invalid: {error}")
                    continue
                if klass == "fixture":
                    try:
                        fixture = json.loads(body)
                    except json.JSONDecodeError as error:
                        fail(f"fixture JSON in {doc.name} is invalid: {error}")
                    schema = fixture.get("schema")
                    if schema == "hifs-headless-batch/1":
                        (temp_root / "flatten.json").write_text(body, encoding="utf-8")
                    elif schema == "hifs-process/1":
                        (temp_root / "process-recipe.json").write_text(body, encoding="utf-8")
                    elif schema == "hifs-recipe-template/1":
                        (temp_root / "recipe-template.json").write_text(body, encoding="utf-8")
                    else:
                        fail(f"unhandled fixture schema in {doc.name}: {schema!r}")
                    continue
                if klass == "model-required":
                    if not args.run_model:
                        model_skipped += 1
                        print(f"[model-required] {doc.relative_to(ROOT)}: {body.splitlines()[0][:100]}")
                        continue
                    if os.name == "nt" and language == "bash":
                        platform_skipped += 1
                        print(f"[platform-skip] bash model-required alternative on Windows: {doc.relative_to(ROOT)}")
                        continue
                if language == "text":
                    run_commands(body, temp_root, env, args.timeout)
                elif language == "powershell":
                    run_powershell(body, temp_root, env, args.timeout)
                elif language == "bash":
                    if os.name == "nt":
                        platform_skipped += 1
                        print(f"[platform-skip] bash snippet on Windows: {doc.relative_to(ROOT)}")
                        continue
                    run_bash(body, temp_root, env, args.timeout)
                else:
                    fail(f"cannot execute snippet language {language!r} in {doc.name}")
                executed += 1
                print(f"[ok] {klass} {language} in {doc.relative_to(ROOT)}")

    print(
        f"Doc snippets OK: {total_blocks} classified blocks "
        f"({', '.join(f'{k}={v}' for k, v in counts.items())}); "
        f"executed={executed}, model-required-skipped={model_skipped}, platform-skipped={platform_skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
