"""Offline phrase preparation. No model/runtime dependency is shipped with the app.

The built-in acoustic bootstrap produces REVIEW DRAFTS, not model-quality alignment.
For singing-aligner output, supply --alignment-dir with per-phrase phone JSON files.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import re
import shutil
import sys
import wave
from pathlib import Path

import numpy as np

VOWELS = "aeiou"


def phonemize(text: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Continuous romaji (incl. shi/chi/tsu, yoon, moraic n and geminates)."""
    text = text.lower().replace("’", "'")
    if re.search(r"[^a-z\s'_-]", text):
        raise ValueError("内置 G2P 支持罗马字；其他语言请提供逐句音素对齐 JSON")
    output = []
    for word in re.split(r"[\s'_-]+", text):
        i = 0
        while i < len(word):
            if word[i] == "n" and (
                i + 1 == len(word) or word[i + 1] not in VOWELS + "y"
            ):
                output.append(("n", [("n", "coda")]))
                i += 1
                continue
            if i + 1 < len(word) and word[i] == word[i + 1] and word[i] not in VOWELS:
                output.append((word[i], [(word[i], "coda")]))
                i += 1
                continue
            j = i
            while j < len(word) and word[j] not in VOWELS:
                j += 1
            if j == len(word):
                if output:
                    label, phones = output[-1]
                    output[-1] = (label + word[i:], phones + [(word[i:], "coda")])
                    break
                raise ValueError(f"无法解析发音：{word}")
            onset, vowel = word[i:j], word[j]
            output.append(
                (
                    word[i : j + 1],
                    ([(onset, "onset")] if onset else []) + [(vowel, "nucleus")],
                )
            )
            i = j + 1
    if not output:
        raise ValueError("发音序列为空")
    return output


def read_wav(path: Path):
    with wave.open(str(path), "rb") as w:
        sr, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width == 2:
        samples = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | b[:, 1] << 8 | b[:, 2] << 16
        samples = ((v ^ 0x800000) - 0x800000).astype(np.float32) / 8388608
    elif width == 1:
        samples = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 4:
        samples = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    else:
        raise ValueError(f"不支持 PCM 位宽：{width}")
    return samples.reshape(-1, channels).mean(axis=1), sr


def features(samples, sr):
    stride = max(1, math.ceil(sr / 16000))
    samples, sr = samples[::stride], sr / stride
    hop = max(1, round(sr * 0.01))
    # 30 ms frames, 10 ms hop, energy + spectral change + zero crossing rate.
    frame = max(32, round(sr * 0.03))
    padded = np.pad(samples, (0, frame))
    windows = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop][
        : math.ceil(len(samples) / hop)
    ]
    rms = np.sqrt(np.mean(windows**2, axis=1) + 1e-10)
    zcr = np.mean(windows[:, 1:] * windows[:, :-1] < 0, axis=1)
    spectra = np.abs(np.fft.rfft(windows * np.hanning(frame), axis=1))
    spectra /= np.maximum(spectra.sum(axis=1, keepdims=True), 1e-8)
    flux = np.r_[0, np.abs(np.diff(spectra, axis=0)).sum(axis=1)]
    return hop / sr, rms, zcr, flux


def acoustic_boundaries(samples, sr, syllables):
    """Monotonic duration-constrained acoustic DP, with broad singing duration priors.

    Boundary cost rewards spectral changes and energy troughs. Nucleus spans reward
    voiced energy; consonants reward aperiodicity. Never uniform filename slicing.
    """
    step, rms, zcr, flux = features(samples, sr)
    threshold = max(float(np.max(rms)) * 0.025, 0.0005)
    active = np.flatnonzero(rms > threshold)
    if not len(active):
        raise ValueError("音频没有可用的有声范围")
    start, end = max(0, int(active[0]) - 2), min(len(rms), int(active[-1]) + 4)
    phones = [p for _, ps in syllables for p in ps]
    n, m = len(phones), end - start
    if m < n * 2:
        raise ValueError("音频过短，无法容纳给定音素序列")
    energy = rms[start:end] / max(float(np.percentile(rms[start:end], 90)), 1e-6)
    noise = np.clip(zcr[start:end] * 8, 0, 1)
    change = np.clip(flux[start:end] * 2, 0, 1)
    weights = np.array([1.0 if r == "nucleus" else 0.26 for _, r in phones])
    expected = weights / weights.sum() * m
    dp = np.full((n + 1, m + 1), np.inf)
    back = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[0, 0] = 0
    for i, (_, role) in enumerate(phones):
        wanted = expected[i]
        min_len = 2 if role != "nucleus" else 4
        max_len = min(
            m, max(min_len + 1, int(wanted * (4 if role == "nucleus" else 3)))
        )
        # Span cost is O(1) using prefix sums.
        cost = (
            (noise * 0.25 + np.maximum(0, 0.15 - energy) * 0.5)
            if role == "nucleus"
            else (1 - noise) * 0.06
        )
        cumulative = np.r_[0, np.cumsum(cost)]
        for stop in range(min_len, m + 1):
            begins = np.arange(max(0, stop - max_len), stop - min_len + 1)
            length = stop - begins
            prior = (np.log(np.maximum(length, 1) / max(wanted, 1))) ** 2 * 1.3
            boundary = (
                0
                if stop == m
                else (1 - change[stop]) * 0.8 + min(float(energy[stop]), 1) * 0.25
            )
            scores = (
                dp[i, begins]
                + prior
                + (cumulative[stop] - cumulative[begins]) * 0.08
                + boundary
            )
            best = int(np.argmin(scores))
            dp[i + 1, stop], back[i + 1, stop] = scores[best], begins[best]
    if not np.isfinite(dp[n, m]):
        raise ValueError("给定歌词与音频时长不兼容")
    bounds, stop = [end * step], m
    for i in range(n, 0, -1):
        stop = int(back[i, stop])
        bounds.append((start + stop) * step)
    return list(reversed(bounds)), step


def estimate_pitch(samples, sr, start, end):
    # Robust median of short autocorrelation estimates, used only for candidate ranking.
    values = []
    stride = max(1, sr // 12000)
    rate = sr / stride
    chunk = samples[int(start * sr) : int(end * sr) : stride]
    frame = int(rate * 0.05)
    for offset in range(0, max(0, len(chunk) - frame), max(1, frame // 2)):
        x = chunk[offset : offset + frame].astype(np.float64)
        x -= x.mean()
        if np.sqrt(np.mean(x * x)) < 0.003:
            continue
        x *= np.hanning(len(x))
        ac = np.correlate(x, x, "full")[len(x) - 1 :]
        low, high = int(rate / 1100), min(len(ac) - 1, int(rate / 65))
        peaks = np.flatnonzero((ac[1:-1] > ac[:-2]) & (ac[1:-1] >= ac[2:])) + 1
        peaks = peaks[(peaks >= low) & (peaks <= high)]
        if len(peaks):
            lag = peaks[np.argmax(ac[peaks])]
            if ac[lag] > ac[0] * 0.45:
                values.append(69 + 12 * np.log2(rate / lag / 440))
    return round(float(np.median(values)), 2) if values else None


def document(samples, sr, text, aligned=None):
    syllables = phonemize(text)
    duration = len(samples) / sr
    bounds, _ = (
        acoustic_boundaries(samples, sr, syllables) if aligned is None else (None, None)
    )
    phones, groups, idx = [], [], 0
    for sindex, (label, members) in enumerate(syllables):
        ids, nucleus = [], None
        for sound, role in members:
            if aligned is not None:
                a = aligned[idx]
                if a["label"] != sound:
                    raise ValueError(f"对齐音素不匹配：{a['label']} != {sound}")
                start, end = float(a["start"]), float(a["end"])
            else:
                start, end = bounds[idx], bounds[idx + 1]
            if aligned is not None and end > duration + 1e-6:
                raise ValueError("外部对齐终点超过 WAV 时长")
            end = min(duration, end)
            if (
                start < 0
                or end <= start
                or (phones and start < phones[-1]["end"] - 1e-6)
            ):
                raise ValueError("对齐范围越界或重叠")
            p = {
                "id": f"p{idx}",
                "label": sound,
                "role": role,
                "start": round(start, 6),
                "end": round(end, 6),
                "tags": [],
                "review": "draft",
            }
            phones.append(p)
            ids.append(p["id"])
            if role == "nucleus":
                nucleus = p
            idx += 1
        first, _last = phones[-len(ids)], phones[-1]
        v = nucleus or first
        anchor = v["start"]
        groups.append(
            {
                "id": f"s{sindex}",
                "label": label,
                "phones": ids,
                "vowelAnchor": anchor,
                "stableStart": round(anchor + (v["end"] - anchor) * 0.15, 6),
                "stableEnd": round(v["end"] - (v["end"] - anchor) * 0.2, 6),
                "pitch": estimate_pitch(samples, sr, v["start"], v["end"]),
                "tags": [],
                "review": "draft",
            }
        )
    if aligned is not None and len(aligned) != idx:
        raise ValueError("对齐 JSON 含多余音素")
    warnings = (
        []
        if aligned is not None
        else [
            "声学引导草稿（非模型强制对齐）；请试听并校准，尤其是长元音、鼻音和弱辅音。"
        ]
    )
    return {
        "version": 1,
        "revision": 0,
        "duration": duration,
        "text": text,
        "language": "ja-romaji",
        "source": "automatic",
        "review": "draft",
        "tags": [],
        "phones": phones,
        "syllables": groups,
        "automatic": {
            "phones": copy.deepcopy(phones),
            "syllables": copy.deepcopy(groups),
        },
        "warnings": warnings,
    }


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def prepare(args):
    source, output = args.input.resolve(), args.output.resolve()
    if source == output or source in output.parents:
        raise ValueError("输出目录必须位于输入音源目录之外")
    output.mkdir(parents=True, exist_ok=True)
    transcript = (
        json.loads(args.transcripts.read_text(encoding="utf-8-sig"))
        if args.transcripts
        else {}
    )
    files = sorted(source.rglob("*.wav")) if source.is_dir() else [source]
    base = source if source.is_dir() else source.parent
    results, errors = [], []
    for audio in files:
        rel = audio.relative_to(base)
        dest, marks = output / rel, (output / rel).with_suffix(".marks.json")
        if marks.exists():
            # Re-running must not touch manual fields, tags, reviews or audio.
            results.append({"file": rel.as_posix(), "status": "preserved"})
            continue
        try:
            text = transcript.get(rel.as_posix(), audio.stem.strip("xX"))
            samples, sr = read_wav(audio)
            if len(samples) / sr > 180:
                raise ValueError("单句超过 180 秒；请用 split 子命令按自然停顿断句")
            aligned = None
            if args.alignment_dir:
                aligned = json.loads(
                    (args.alignment_dir / rel.with_suffix(".phones.json")).read_text(
                        encoding="utf-8-sig"
                    )
                )
            doc = document(samples, sr, text, aligned)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(audio, dest)
            atomic_json(marks, doc)
            results.append(
                {
                    "file": rel.as_posix(),
                    "status": "draft",
                    "syllables": len(doc["syllables"]),
                    "phones": len(doc["phones"]),
                }
            )
            print(f"DRAFT {rel} ({len(doc['syllables'])} syllables)", flush=True)
        except (
            OSError,
            EOFError,
            wave.Error,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
        ) as e:
            errors.append({"file": rel.as_posix(), "error": str(e)})
            print(f"ERROR {rel}: {e}", file=sys.stderr, flush=True)
    atomic_json(
        output / "library.json",
        {"version": 1, "name": args.name, "files": [r["file"] for r in results]},
    )
    atomic_json(
        output / "preparation-report.json", {"files": results, "errors": errors}
    )
    print(f"{len(results)} phrases; {len(errors)} errors")
    return 1 if errors else 0


def split(args):
    """Propose long natural pauses; export only after explicit transcript assignment."""
    samples, sr = read_wav(args.input)
    step, rms, _, _ = features(samples, sr)
    silent = rms < max(float(rms.max()) * 10 ** (args.threshold_db / 20), 0.0002)
    spans, begin = [], None
    for i, quiet in enumerate(np.r_[silent, False]):
        if quiet and begin is None:
            begin = i
        elif not quiet and begin is not None:
            if (i - begin) * step >= args.min_pause:
                spans.append((begin * step, i * step))
            begin = None
    cuts = (
        [0]
        + [
            (a + b) / 2
            for a, b in spans
            if a > args.min_phrase and b < len(samples) / sr - args.min_phrase
        ]
        + [len(samples) / sr]
    )
    proposals = []
    for a, b in itertools.pairwise(cuts):
        if b - a < args.min_phrase and proposals:
            proposals[-1]["end"] = b
        else:
            proposals.append({"start": round(a, 4), "end": round(b, 4), "text": ""})
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "phrases.json"
    if not args.plan:
        if plan_path.exists():
            raise ValueError(
                "phrases.json 已存在；请编辑并使用 --plan 导出，或选择新输出目录"
            )
        atomic_json(plan_path, proposals)
        print(
            f"已生成 {len(proposals)} 个候选句段：{plan_path}；填写 text 并确认 start/end 后使用 --plan 导出"
        )
        return 0
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    for i, p in enumerate(plan):
        a, b = float(p["start"]), float(p["end"])
        if not p["text"].strip() or not 0 <= a < b <= len(samples) / sr + 1e-6:
            raise ValueError(f"第 {i + 1} 句边界或歌词无效")
        if (args.output / f"{i + 1:03}.wav").exists():
            raise ValueError(f"拒绝覆盖已有句子：{i + 1:03}.wav")
    transcript = {}
    with wave.open(str(args.input), "rb") as w:
        for i, p in enumerate(plan):
            a, b = float(p["start"]), float(p["end"])
            if not p["text"].strip() or not 0 <= a < b <= w.getnframes() / sr + 1e-6:
                raise ValueError(f"第 {i + 1} 句边界或歌词无效")
            dest = args.output / f"{i + 1:03}.wav"
            if dest.exists():
                raise ValueError(f"拒绝覆盖已有句子：{dest}")
            w.setpos(round(a * sr))
            with wave.open(str(dest), "wb") as out:
                out.setparams(w.getparams())
                out.writeframes(w.readframes(round((b - a) * sr)))
            transcript[dest.name] = p["text"]
    atomic_json(args.output / "transcripts.json", transcript)
    return 0


def main():
    parser = argparse.ArgumentParser(description="HiFiShifter 独立音源制备工具")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "prepare", help="逐句自动打标；默认从文件名移除头尾 x 得到罗马字"
    )
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--name", default="Voicebank")
    p.add_argument("--transcripts", type=Path, help="相对 WAV 路径 -> 罗马字歌词 JSON")
    p.add_argument(
        "--alignment-dir",
        type=Path,
        help="外部强制对齐输出目录：同名 .phones.json 数组，含 label/start/end（句内秒）",
    )
    p = sub.add_parser(
        "split", help="自然停顿候选 -> 人工确认歌词/边界 -> 导出逐句 WAV"
    )
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--threshold-db", type=float, default=-35)
    p.add_argument("--min-pause", type=float, default=0.45)
    p.add_argument("--min-phrase", type=float, default=1.0)
    args = parser.parse_args()
    try:
        return prepare(args) if args.command == "prepare" else split(args)
    except (
        OSError,
        EOFError,
        wave.Error,
        ValueError,
        TypeError,
        IndexError,
        KeyError,
    ) as e:
        print(str(e), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
