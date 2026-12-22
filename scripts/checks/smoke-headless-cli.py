#!/usr/bin/env python3
"""Post-build / pre-release smoke for a built `hfs` binary.

Checks the user-facing contract without the Rust test harness:

  * `hfs --version` returns a hfs-headless/1 envelope with the product version;
  * `hfs describe --check` reports a readable workspace (read-only);
  * `hfs project new` -> `hfs edit` (create track + import a generated WAV) ->
    `hfs validate` succeeds;
  * when models are ready, `hfs render` + `hfs verify` succeed too.

Run after a release build (and after installing a package):

    python scripts/checks/smoke-headless-cli.py --hfs <path to hfs>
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


def find_default_hfs() -> Path | None:
    env = os.environ.get("HFS_BIN")
    if env and Path(env).is_file():
        return Path(env)
    for name in ("hfs.exe", "hfs", "hifishifter-hfs"):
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
    def __init__(self, hfs: Path, workspace: Path) -> None:
        self.hfs = hfs
        self.workspace = workspace
        self.env = dict(os.environ)
        self.env["HIFISHIFTER_CONFIG_DIR"] = str(workspace / "config")
        self.env["HIFISHIFTER_LOG_DIR"] = str(workspace / "logs")
        self.env.setdefault("HIFISHIFTER_LANG", "en-US")
        (workspace / "config").mkdir(parents=True, exist_ok=True)

    def run(self, args: list[str], expect: int = 0) -> tuple[dict, subprocess.CompletedProcess]:
        completed = subprocess.run(
            [str(self.hfs), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=self.env,
            cwd=self.workspace,
        )
        if completed.returncode != expect:
            raise AssertionError(
                f"hfs {' '.join(args)} exited {completed.returncode}, expected {expect}\n"
                f"stdout: {completed.stdout}\nstderr: {completed.stderr}"
            )
        try:
            value = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise AssertionError(f"hfs {' '.join(args)} stdout is not JSON: {completed.stdout!r}") from error
        if value.get("schema") != "hfs-headless/1":
            raise AssertionError(f"hfs {' '.join(args)} returned schema {value.get('schema')!r}")
        return value, completed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hfs", type=Path, default=None, help="path to the hfs binary")
    parser.add_argument(
        "--require-render",
        action="store_true",
        help="fail when models are unavailable instead of skipping the render step",
    )
    options = parser.parse_args()

    hfs = options.hfs or find_default_hfs()
    if not hfs or not hfs.is_file():
        print("smoke-headless-cli: hfs binary not found; pass --hfs <path>", file=sys.stderr)
        return 2
    hfs = hfs.resolve()

    product_version = None
    conf = REPO_ROOT / "backend" / "src-tauri" / "tauri.conf.json"
    if conf.is_file():
        product_version = json.loads(conf.read_text(encoding="utf-8")).get("version")

    with tempfile.TemporaryDirectory(prefix="hfs-smoke-") as tmp:
        workspace = Path(tmp)
        smoke = Smoke(hfs, workspace)

        version, _ = smoke.run(["version"])
        if not version.get("ok"):
            raise AssertionError(f"hfs version not ok: {version}")
        if product_version and version["result"].get("version") != product_version:
            raise AssertionError(
                f"hfs version is {version['result'].get('version')!r}, product is {product_version!r}"
            )
        clap_version = subprocess.run(
            [str(hfs), "--version"], capture_output=True, text=True, env=smoke.env
        )
        if clap_version.returncode != 0 or (product_version and product_version not in clap_version.stdout):
            raise AssertionError(f"hfs --version failed: {clap_version.stdout!r} {clap_version.stderr!r}")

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
