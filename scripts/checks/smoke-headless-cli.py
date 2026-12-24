#!/usr/bin/env python3
"""Post-build / pre-release smoke for a built `hifs` binary.

Checks the user-facing contract without the Rust test harness:

  * `hifs version --json` returns a hifs-headless/1 envelope with the product version;
  * `hifs describe --check` reports a readable workspace (read-only);
  * `hifs project new` -> `hifs edit` (create track + import a generated WAV) ->
    `hifs validate` succeeds;
  * when models are ready, `hifs render` + `hifs verify` succeed too.

Run after a release build (and after installing a package):

    python scripts/checks/smoke-headless-cli.py --hifs <path to hifs>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def find_default_hifs() -> Path | None:
    env = os.environ.get("HIFS_BIN")
    if env and Path(env).is_file():
        return Path(env)
    for name in ("hifs.exe", "hifs"):
        for sub in ("backend/target/release", "backend/target/debug"):
            candidate = REPO_ROOT / sub / name
            if candidate.is_file():
                return candidate
    return None


def write_sine_wav(path: Path, seconds: float = 1.0, sample_rate: int = 44100) -> None:
    frames = int(seconds * sample_rate)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        samples = bytearray()
        for index in range(frames):
            value = math.sin(2.0 * math.pi * 220.0 * index / sample_rate) * 0.2
            samples += struct.pack("<h", int(value * 32767))
        handle.writeframes(bytes(samples))


class Smoke:
    def __init__(self, hifs: Path, workspace: Path) -> None:
        self.hifs = hifs
        self.workspace = workspace
        self.env = dict(os.environ)
        self.env["HIFISHIFTER_CONFIG_DIR"] = str(workspace / "config")
        self.env["HIFISHIFTER_LOG_DIR"] = str(workspace / "logs")
        self.env.setdefault("HIFISHIFTER_LANG", "en-US")
        (workspace / "config").mkdir(parents=True, exist_ok=True)

    def run(self, args: list[str], expect: int = 0) -> tuple[dict, subprocess.CompletedProcess]:
        argv = list(args)
        if "--json" not in argv:
            argv.append("--json")
        try:
            completed = subprocess.run(
                [str(self.hifs), *argv],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=self.env,
                cwd=self.workspace,
            )
        except OSError as error:
            raise AssertionError(f"cannot run hifs binary {self.hifs}: {error}") from error
        if completed.returncode != expect:
            raise AssertionError(
                f"hifs {' '.join(argv)} exited {completed.returncode}, expected {expect}\n"
                f"stdout: {completed.stdout}\nstderr: {completed.stderr}"
            )
        try:
            value = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise AssertionError(f"hifs {' '.join(argv)} stdout is not JSON: {completed.stdout!r}") from error
        if value.get("schema") != "hifs-headless/1":
            raise AssertionError(f"hifs {' '.join(argv)} returned schema {value.get('schema')!r}")
        return value, completed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hifs",
        dest="hifs",
        type=Path,
        default=None,
        help="path to the hifs binary",
    )
    parser.add_argument(
        "--require-render",
        action="store_true",
        help="fail when models are unavailable instead of skipping the render step",
    )
    options = parser.parse_args()

    hifs = options.hifs or find_default_hifs()
    if not hifs or not hifs.is_file():
        print("smoke-headless-cli: hifs binary not found; pass --hifs <path>", file=sys.stderr)
        return 2
    hifs = hifs.resolve()

    product_version = None
    conf = REPO_ROOT / "backend" / "src-tauri" / "tauri.conf.json"
    if conf.is_file():
        product_version = json.loads(conf.read_text(encoding="utf-8")).get("version")

    with tempfile.TemporaryDirectory(prefix="hfs-smoke-") as tmp:
        workspace = Path(tmp)
        smoke = Smoke(hifs, workspace)

        version, _ = smoke.run(["version"])
        if not version.get("ok"):
            raise AssertionError(f"hifs version not ok: {version}")
        if product_version and version["result"].get("version") != product_version:
            raise AssertionError(
                f"hifs version is {version['result'].get('version')!r}, product is {product_version!r}"
            )
        clap_version = subprocess.run(
            [str(hifs), "--version"], capture_output=True, text=True, env=smoke.env
        )
        if clap_version.returncode != 0 or (product_version and product_version not in clap_version.stdout):
            raise AssertionError(f"hifs --version failed: {clap_version.stdout!r} {clap_version.stderr!r}")

        describe, _ = smoke.run(["describe", "--check", "--workspace", str(workspace)])
        check = describe["result"].get("check", {})
        if not check.get("workspace_exists"):
            raise AssertionError(f"describe --check did not see the workspace: {check}")
        models_ready = bool(check.get("models_ready"))

        project = workspace / "smoke.hshp"
        smoke.run(["project", "new", str(project), "--name", "smoke", "--bpm", "120", "--project-sec", "2"])

        wav = workspace / "tone.wav"
        write_sine_wav(wav)
        ops = workspace / "ops.json"
        ops.write_text(
            json.dumps(
                [
                    {"kind": "create_track", "client_id": "voice", "name": "Voice"},
                    {"kind": "import_clip", "client_id": "clip", "track_id": "voice", "path": str(wav), "start_sec": 0.0},
                ]
            ),
            encoding="utf-8",
        )
        smoke.run(["edit", str(project), "--operations", str(ops), "--save"])
        validate, _ = smoke.run(["validate", str(project), "--check-media"])

        rendered = False
        if models_ready:
            out_wav = workspace / "smoke.wav"
            manifest = workspace / "smoke.outputs.json"
            smoke.run(
                [
                    "render",
                    str(project),
                    "--tracks",
                    "all",
                    "--output",
                    str(out_wav),
                    "--manifest",
                    str(manifest),
                ]
            )
            if not out_wav.is_file() or out_wav.stat().st_size == 0:
                raise AssertionError("render produced no output WAV")
            verify, _ = smoke.run(["verify", str(manifest), "--deep"])
            if verify["result"].get("checked", 0) < 1:
                raise AssertionError(f"verify checked no outputs: {verify}")
            rendered = True
        elif options.require_render:
            raise AssertionError("models are not ready but --require-render was requested")

        print(
            "smoke-headless-cli OK: "
            f"version={version['result'].get('version')} "
            f"validate_ok={validate.get('ok')} "
            f"render={'yes' if rendered else 'skipped (models unavailable)'}"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssertionError as error:
        print(f"smoke-headless-cli FAILED: {error}", file=sys.stderr)
        sys.exit(1)
