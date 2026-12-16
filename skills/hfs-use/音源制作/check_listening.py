"""Check recorded review coverage and file identity. Actual listening is a model task."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_audit(root):
    latest = {}
    with (root / "review" / "audit.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row.get("method") == "model_listening" and row.get("object_id") == row["phrase_id"]:
                    latest[row["phrase_id"]] = row
    return latest


def check_review(row, marks, marks_path, require_pass=True):
    if not row or row.get("result") not in ("passed", "needs_review"):
        raise ValueError("Missing listening record")
    if require_pass and row["result"] != "passed":
        raise ValueError("Phrase still needs review")
    if row.get("wav_sha256") != marks["content_sha256"] or row.get("marks_sha256") != digest(marks_path):
        raise ValueError("Listening record belongs to another WAV or marks version")
    if not row.get("observation", "").strip() or not row.get("heard_reading", "").strip():
        raise ValueError("Missing listening observations")
    if row["result"] == "needs_review" and not row.get("issues"):
        raise ValueError("Review issue missing")
    duration = marks["duration_sec"]
    tolerance = 1 / marks["sample_rate"]
    covered = 0
    for start, end in sorted(row["heard_sec"]):
        if not 0 <= start < end <= duration + tolerance or start > covered + tolerance:
            raise ValueError("Invalid listening window or gap in coverage")
        covered = max(covered, end)
    if not math.isfinite(duration) or duration <= 0 or covered < duration - tolerance or covered == 0:
        raise ValueError("Incomplete listening coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("sources", type=Path, help="Original job's complete list of slices")
    args = parser.parse_args()
    root = args.manifest.resolve().parent
    sources = json.loads(args.sources.read_text(encoding="utf-8-sig"))
    entries = json.loads(args.manifest.read_text(encoding="utf-8-sig"))["phrases"]
    ids = {item["phrase_id"] for item in sources}
    if not ids or len(ids) != len(sources) or len(ids) != len(entries) or ids != {e["phrase_id"] for e in entries}:
        parser.error("Source and published phrase IDs differ or contain duplicates")
    audit = read_audit(root)
    failed = []
    pending = []
    for item in entries:
        pid = item["phrase_id"]
        try:
            path = (root / item["marks_rel_path"]).resolve()
            audio = (root / item["wav_rel_path"]).resolve()
            if not path.is_relative_to(root) or not audio.is_relative_to(root):
                raise ValueError("Invalid bank path")
            marks = json.loads(path.read_text(encoding="utf-8-sig"))
            if any(item[key] != marks[key] for key in ("phrase_id", "wav_rel_path", "content_sha256", "duration_sec")):
                raise ValueError("Stale manifest")
            if digest(audio) != marks["content_sha256"]:
                raise ValueError("WAV changed")
            row = audit.get(pid)
            check_review(row, marks, path, require_pass=False)
            if row["result"] == "needs_review":
                pending.append(pid)
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            failed.append([pid, str(exc)])
    print(json.dumps(dict(total=len(ids), reviewed=len(ids)-len(failed), unresolved=pending, invalid=failed)))
    if failed or pending:
        raise SystemExit(1 if failed else 2)


if __name__ == "__main__":
    main()
