"""Read one UTAU oto.ini and print candidate WAV windows as JSON Lines."""

import argparse
import json
import math
from pathlib import Path
import sys
import wave


def read_entry(root, line, alias_filter):
    filename, fields = line.split("=", 1)
    name, *values = fields.split(",")
    relative = Path(filename.strip().replace("\\", "/"))
    alias = name.strip() or relative.stem
    if alias_filter and alias != alias_filter:
        return None
    if len(values) != 5 or relative.is_absolute():
        raise ValueError("expected relative WAV=alias,offset,consonant,cutoff,preutter,overlap")
    wav = (root / relative).resolve()
    if not wav.is_relative_to(root):
        raise ValueError("file outside oto.ini directory")
    times = [float(v.strip() or 0) / 1000 for v in values]
    if not all(math.isfinite(t) for t in times):
        raise ValueError("non-finite timing")
    offset, consonant, cutoff, preutter, overlap = times
    with wave.open(str(wav), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
    end = offset - cutoff if cutoff < 0 else duration - cutoff
    if not (0 <= offset < end <= duration + 1e-7 and
            0 <= preutter <= end - offset + 1e-7 and
            0 <= consonant < end - offset and overlap <= end - offset + 1e-7):
        raise ValueError("timing outside the usable WAV window")
    return {
        "alias": alias,
        "fragment": {"path": str(wav), "source_window_sec": [offset, min(end, duration)]},
        "preutter_sec": preutter,
        "fixed_end_source_sec": offset + consonant,
        "overlap_sec": overlap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oto", type=Path)
    parser.add_argument("--alias", help="Exact alias, including any pitch suffix")
    parser.add_argument("--encoding", help="Override UTF-8 / CP932 detection")
    args = parser.parse_args()
    raw = args.oto.read_bytes()
    try:
        text = raw.decode(args.encoding or "utf-8-sig")
    except UnicodeDecodeError:
        if args.encoding:
            raise
        text = raw.decode("cp932")
    root = args.oto.resolve().parent
    found = failed = False
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith(("#", ";")):
            continue
        try:
            row = read_entry(root, line, args.alias)
        except (OSError, ValueError, wave.Error, EOFError) as exc:
            print(f"{args.oto}:{number}: {exc}", file=sys.stderr)
            failed = True
            continue
        if row:
            print(json.dumps({"line": number, **row}, ensure_ascii=False))
            found = True
    return 2 if failed else (0 if found else 1)


if __name__ == "__main__":
    sys.exit(main())
