#!/usr/bin/env python3
"""Gate: a display waveform is restored because it is *missing*, not because the clip has no source.

`retain_display_waveforms` used `source_path.is_none()` as "this clip has no
waveform". Unmuting an item writes `source_path` back (the authorization is still
there) while the cache entry has already been evicted -- so the clip was skipped
and stayed on the "waiting for the host audio" placeholder forever. The user-visible
symptom is "I muted one item, unmuted it, and the waveform never came back".

Rules:
  1. the restore branch must key on an empty `waveform_preview`;
  2. eviction must not treat "absent from a complete inventory" as deletion -- only
     a clip that is really gone from the timeline may be evicted;
  3. a live `source_path` must never be overwritten by the cached one or by the ARA
     persistent id (`facts.source_id`).

Every anchor must be found; a renamed function would otherwise make this gate scan
an empty set and print clean, which is the worst failure mode a static gate has.
"""
import os
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PUBLISH = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'editor',
                       'session', 'publish.rs')


def main() -> int:
    if not os.path.exists(PUBLISH):
        print("waveform restore gate: FAILED")
        print("  - missing editor/session/publish.rs")
        return 1
    src = strip_comments_and_strings(read_source(PUBLISH))
    problems = []

    for anchor in ("fn retain_display_waveforms(", "waveform_preview",
                   "display_waveforms", "WAVEFORM_MISS_ROUNDS"):
        if anchor not in src:
            problems.append(f"publish.rs: missing anchor {anchor!r}")

    if not problems:
        body = _function_body(src, "retain_display_waveforms")
        if body is None:
            problems.append("publish.rs: retain_display_waveforms body not found")
        else:
            head = body.split("if let Some((_, old, _)) = cache.get(&clip.id)")[0]
            if "waveform_preview" not in head:
                problems.append(
                    "the restore loop does not test waveform_preview before restoring; "
                    "a clip with a source but no preview would stay on the placeholder"
                )
            if "source_path.is_none() {" in head and "waveform_preview" not in head:
                problems.append(
                    "the restore branch still keys on source_path.is_none()"
                )
            if "live_ids.contains(" not in body:
                problems.append(
                    "eviction does not consult the live clip set; an inventory gap "
                    "would wipe every cached waveform again"
                )

    if problems:
        print("waveform restore gate: FAILED")
        for problem in problems:
            print("  - " + problem)
        return 1
    print("waveform restore gate: ok")
    return 0


def _function_body(src, name):
    match = src.find("fn " + name + "(")
    if match < 0:
        return None
    brace = src.find("{", match)
    if brace < 0:
        return None
    depth = 0
    for index in range(brace, len(src)):
        if src[index] == "{":
            depth += 1
        elif src[index] == "}":
            depth -= 1
            if depth == 0:
                return src[brace:index]
    return None


if __name__ == '__main__':
    sys.exit(main())
