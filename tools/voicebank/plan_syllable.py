"""Plan one v1 syllable as hfs_edit operations. No network or file writes.

Synced copy of the skill script `hfs-voicebank/scripts/plan_syllable.py`. Reads a
v1 `voicebank.json` + phrase `*.marks.json` pair and emits only a JSON operations
array; reviewing and submitting the operations is left to the Agent.
"""
import argparse
import hashlib
import json
import math
import sys
import wave
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_asset(root, name):
    path = (root / name).resolve(strict=True)
    require(not Path(name).is_absolute() and path.is_relative_to(root), "Invalid bank path")
    return path


def unique(items, key, value):
    matches = [item for item in items if item[key] == value]
    require(len(matches) == 1, f"Expected exactly one {key}={value}")
    return matches[0]


def plan(args):
    root = args.manifest.resolve().parent
    library = read_json(args.manifest)
    entry = unique(library["phrases"], "phrase_id", args.phrase)
    marks = read_json(resolve_asset(root, entry["marks_rel_path"]))
    require(library["schema_version"] == marks["schema_version"] == 1, "Expected v1")
    for key in ("phrase_id", "wav_rel_path", "content_sha256", "duration_sec"):
        require(entry[key] == marks[key], f"Stale index: {key}")
    syllable = unique(marks["syllables"], "id", args.syllable)
    allowed = {"confirmed"}
    if args.allow_draft:
        allowed.add("auto_draft")
    for obj in (entry, marks, syllable):
        require(obj.get("review_state", "auto_draft") in allowed, "Review state blocks selection")

    path = resolve_asset(root, marks["wav_rel_path"])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(digest == marks["content_sha256"], "WAV hash mismatch")
    with wave.open(str(path), "rb") as audio:
        rate = audio.getframerate()
        duration = audio.getnframes() / rate
    require(rate == marks["sample_rate"], "Sample rate mismatch")
    require(abs(marks["duration_sec"] - duration) <= 1 / rate, "Duration mismatch")

    start, end = syllable["start_sec"], syllable["end_sec"]
    anchor = syllable.get("vowel_onset_sec")
    require(anchor is not None and 0 <= start <= anchor < end <= duration, "Check vowel anchor")
    phones = [unique(marks["phones"], "id", pid) for pid in syllable["phone_ids"]]
    nuclei = [p for p in phones if p["role"] == "nucleus" and
              start <= p["start_sec"] <= anchor < p["end_sec"] <= end]
    require(len(nuclei) == 1, "Anchor must belong to one nucleus")
    project_start = args.anchor - (anchor - start)
    require(math.isfinite(project_start) and project_start >= 0, "Insufficient pre-roll")
    require(math.isfinite(args.end) and args.end > args.anchor, "Invalid project end")
    require(math.isfinite(args.fade) and args.fade > 0, "Invalid fade length")
    operations = []

    def add(part, source, position, length, speed, fade_in, fade_out):
        require(0.05 <= speed <= 20, "Choose another sample or stable region")
        require(length >= 0.001 and length >= fade_in + fade_out, "Segment too short")
        require(source >= 0 and source + length * speed <= duration + 1e-7, "Source overflow")
        alias = f"{args.prefix}_{part}"
        operations.append(dict(kind="import_clip", client_id=alias, track_id=args.track,
                               path=path.as_posix(), start_sec=position, source_start_sec=source,
                               length_sec=length, playback_rate=speed))
        patch = dict(name=f"{syllable['reading']} · {part}", fade_in_sec=fade_in,
                     fade_out_sec=fade_out, auto_fade_in_sec=0, auto_fade_out_sec=0)
        operations.append(dict(kind="patch_clip", clip_id=alias, patch=patch))

    delta = (args.end - args.anchor) - (end - anchor)
    if abs(delta) < 1e-9:
        add("whole", start, project_start, end - start, 1, 0, 0)
    else:
        regions = syllable.get("stable_vowel_regions_sec", [])
        require(0 <= args.region < len(regions), "Select a usable stable region")
        left, right = regions[args.region]
        require(anchor <= left < right <= nuclei[0]["end_sec"], "Region outside nucleus")
        body = right - left + delta
        require(body > 0, "Fixed attack and release exceed target duration")
        join = args.anchor + (left - anchor)
        fade = min(args.fade, body / 4, (right - left) / 4)
        add("head", start, project_start, left - start + fade, 1, 0, fade)
        add("vowel", left, join, body, (right - left) / body, fade, fade)
        add("tail", right - fade, join + body - fade, end - right + fade, 1, fade, 0)
    return operations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    for name in ("phrase", "syllable", "track", "prefix"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--anchor", type=float, required=True, help="Project vowel onset in seconds")
    parser.add_argument("--end", type=float, required=True, help="Project release end in seconds")
    parser.add_argument("--region", type=int, default=0)
    parser.add_argument("--fade", type=float, default=0.012)
    parser.add_argument("--allow-draft", action="store_true")
    args = parser.parse_args()
    try:
        result = plan(args)
    except (ValueError, KeyError, TypeError, OSError, EOFError, wave.Error) as exc:
        parser.error(str(exc))
    json.dump(result, sys.stdout, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
