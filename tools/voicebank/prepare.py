"""Offline phrase preparation for HiFiShifter voicebank v1 libraries.

The built-in acoustic bootstrap produces REVIEW DRAFTS (``auto_draft`` with
``provenance: auto``), not model-quality alignment. For singing-aligner output,
supply ``--alignment-dir`` with per-phrase phone JSON files.

Output layout (see docs/plans/2026-12-14-voicebank-mcp-requirements.md and
docs/schemas/voicebank-marks.schema.json):

    bank/
      voicebank.json
      phrases/<phrase_id>.wav
      phrases/<phrase_id>.marks.json
      review/sources.json
      review/audit.jsonl
      review/preparation-report.json
      review/source/<original recording>

All times are local to the published phrase WAV (left-closed, right-open
intervals in seconds). SHA-256 is taken over the complete published WAV bytes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

VOWELS = "aeiou"
SCHEMA_VERSION = 1

REVIEW_STATES = {"auto_draft", "needs_review", "confirmed", "disabled"}
HUMAN_LOCKED_STATES = {"confirmed", "disabled"}
PROVENANCES = {"auto", "manual"}
PHONE_ROLES = {"onset", "nucleus", "coda", "silence", "breath"}
TRANSITION_KINDS = {"cross_syllable_vc", "intra_syllable_vc", "vv"}

HEX64 = re.compile(r"^[0-9a-f]{64}$")
PHRASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

AUTO_DRAFT_WARNING = (
    "声学引导草稿（非模型强制对齐）；请试听并校准，尤其是长元音、鼻音和弱辅音。"
)


# ---------------------------------------------------------------------------
# Text -> phones (built-in romaji G2P)
# ---------------------------------------------------------------------------


def phonemize(text: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Continuous romaji (incl. shi/chi/tsu, yoon, moraic n and geminates).

    Moraic ``n`` is attached as a coda to the preceding syllable when possible
    (``kan`` -> one syllable ``kan`` with phones k/onset, a/nucleus, n/coda), so
    intra-syllable VC transitions and the v1 contract line up. Geminate
    consonants stay standalone coda-only events (no vowel anchor).
    """
    text = text.lower().replace("’", "'")
    if re.search(r"[^a-z\s'_-]", text):
        raise ValueError("内置 G2P 支持罗马字；其他语言请提供逐句音素对齐 JSON")
    output: list[tuple[str, list[tuple[str, str]]]] = []
    for word in re.split(r"[\s'_-]+", text):
        i = 0
        while i < len(word):
            if word[i] == "n" and (
                i + 1 == len(word) or word[i + 1] not in VOWELS + "y"
            ):
                if output and any(role == "nucleus" for _, role in output[-1][1]):
                    label, phones = output[-1]
                    output[-1] = (label + "n", phones + [("n", "coda")])
                else:
                    output.append(("n", [("n", "coda")]))
                i += 1
                continue
            if (
                i + 1 < len(word)
                and word[i] == word[i + 1]
                and word[i] not in VOWELS
            ):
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


# ---------------------------------------------------------------------------
# WAV I/O and acoustic analysis
# ---------------------------------------------------------------------------


def _wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        if w.getcomptype() != "NONE":
            raise ValueError("仅支持未压缩 PCM WAV")
        return {
            "sample_rate": w.getframerate(),
            "channels": w.getnchannels(),
            "frames": w.getnframes(),
            "sample_width": w.getsampwidth(),
        }


def read_wav_details(path: Path):
    """Return (mono float32 samples, sample_rate, metadata dict)."""
    with wave.open(str(path), "rb") as w:
        if w.getcomptype() != "NONE":
            raise ValueError("仅支持未压缩 PCM WAV")
        sr, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.getnframes()
        raw = w.readframes(frames)
    if channels <= 0 or sr <= 0 or frames <= 0:
        raise ValueError("WAV 为空或参数无效")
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
    if len(samples) < frames * channels:
        raise ValueError("WAV 数据不完整")
    mono = samples.reshape(-1, channels).mean(axis=1).astype(np.float32)
    meta = {
        "sample_rate": sr,
        "channels": channels,
        "frames": frames,
        "sample_width": width,
    }
    return mono, sr, meta


def read_wav(path: Path):
    samples, sr, _ = read_wav_details(path)
    return samples, sr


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


# ---------------------------------------------------------------------------
# v1 document validation helpers
# ---------------------------------------------------------------------------


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _round_sec(value):
    return round(float(value), 6)


def _check_keys(obj, allowed, required, path):
    _require(isinstance(obj, dict), f"{path}: 必须是对象")
    extra = sorted(set(obj) - set(allowed))
    _require(not extra, f"{path}: 未知字段 {extra}")
    missing = [key for key in required if key not in obj]
    _require(not missing, f"{path}: 缺少字段 {missing}")


def _check_rel_path(value, path):
    _require(isinstance(value, str) and value, f"{path}: 必须是相对路径字符串")
    _require(
        "\\" not in value
        and not value.startswith("/")
        and not re.match(r"^[A-Za-z]:", value)
        and "\x00" not in value,
        f"{path}: 必须使用正斜杠相对路径",
    )
    _require(
        all(part not in ("", ".", "..") for part in value.split("/")),
        f"{path}: 路径不得越出库根",
    )


def _check_sha256(value, path):
    _require(
        isinstance(value, str) and HEX64.match(value) is not None,
        f"{path}: 必须是 64 位小写十六进制 SHA-256",
    )


def _check_span(start, end, duration, path):
    _require(
        _is_number(start) and _is_number(end),
        f"{path}: 时间必须是有限数值",
    )
    _require(
        start >= 0 and end > start and end <= duration + 1e-6,
        f"{path}: [{start}, {end}) 超出 [0, {duration}]",
    )


def _check_state(value, path):
    _require(value in REVIEW_STATES, f"{path}: 无效 review_state {value!r}")


def _check_provenance(value, path):
    _require(value in PROVENANCES, f"{path}: 无效 provenance {value!r}")


def validate_marks(doc):
    """Validate a PhraseMarks v1 document (structure, references and semantics).

    Mirrors backend/hifishifter-mcp/src/voicebank.rs plus the release rules in
    docs/plans/2026-12-14-voicebank-mcp-requirements.md (anchor inside nucleus,
    stable regions inside nucleus, adjacent transition syllables).
    """
    _check_keys(
        doc,
        {
            "schema_version",
            "phrase_id",
            "wav_rel_path",
            "content_sha256",
            "sample_rate",
            "duration_sec",
            "language",
            "lyric",
            "review_state",
            "phones",
            "syllables",
            "transitions",
            "tags",
        },
        {
            "schema_version",
            "phrase_id",
            "wav_rel_path",
            "content_sha256",
            "sample_rate",
            "duration_sec",
            "language",
        },
        "marks",
    )
    _require(
        doc["schema_version"] == SCHEMA_VERSION and _is_int(doc["schema_version"]),
        "marks.schema_version: 必须是 1",
    )
    _require(
        isinstance(doc["phrase_id"], str) and doc["phrase_id"].strip(),
        "marks.phrase_id: 不能为空",
    )
    _check_rel_path(doc["wav_rel_path"], "marks.wav_rel_path")
    _check_sha256(doc["content_sha256"], "marks.content_sha256")
    _require(
        _is_int(doc["sample_rate"]) and doc["sample_rate"] > 0,
        "marks.sample_rate: 必须是正整数",
    )
    _require(
        _is_number(doc["duration_sec"]) and doc["duration_sec"] > 0,
        "marks.duration_sec: 必须为正数",
    )
    _require(
        isinstance(doc["language"], str) and doc["language"].strip(),
        "marks.language: 不能为空",
    )
    if "lyric" in doc and doc["lyric"] is not None:
        _require(isinstance(doc["lyric"], str), "marks.lyric: 必须是字符串或 null")
    _check_state(doc.get("review_state", "auto_draft"), "marks.review_state")
    duration = float(doc["duration_sec"])

    phones = doc.get("phones", [])
    _require(isinstance(phones, list), "marks.phones: 必须是数组")
    phone_by_id = {}
    prev_end = 0.0
    for index, phone in enumerate(phones):
        path = f"phones[{index}]"
        _check_keys(
            phone,
            {
                "id",
                "label",
                "start_sec",
                "end_sec",
                "role",
                "provenance",
                "confidence",
            },
            {"id", "label", "start_sec", "end_sec", "role"},
            path,
        )
        _require(
            isinstance(phone["id"], str) and phone["id"].strip(),
            f"{path}.id: 不能为空",
        )
        _require(phone["id"] not in phone_by_id, f"{path}.id: 重复 {phone['id']}")
        _require(
            isinstance(phone["label"], str) and phone["label"].strip(),
            f"{path}.label: 不能为空",
        )
        _require(phone["role"] in PHONE_ROLES, f"{path}.role: 无效角色")
        _check_provenance(phone.get("provenance", "auto"), f"{path}.provenance")
        if "confidence" in phone and phone["confidence"] is not None:
            confidence = phone["confidence"]
            _require(
                _is_number(confidence) and 0 <= confidence <= 1,
                f"{path}.confidence: 必须在 0 到 1",
            )
        _check_span(
            phone["start_sec"], phone["end_sec"], duration, f"{path} 时间"
        )
        _require(
            phone["start_sec"] + 1e-6 >= prev_end,
            f"{path}: 音素时间重叠或未按时间排序",
        )
        prev_end = phone["end_sec"]
        phone_by_id[phone["id"]] = phone

    syllables = doc.get("syllables", [])
    _require(isinstance(syllables, list), "marks.syllables: 必须是数组")
    syllable_by_id = {}
    syllable_order = {}
    phone_order = {phone["id"]: index for index, phone in enumerate(phones)}
    for index, syllable in enumerate(syllables):
        path = f"syllables[{index}]"
        _check_keys(
            syllable,
            {
                "id",
                "reading",
                "start_sec",
                "end_sec",
                "phone_ids",
                "vowel_onset_sec",
                "stable_vowel_regions_sec",
                "f0_median_midi",
                "review_state",
                "provenance",
            },
            {"id", "reading", "start_sec", "end_sec"},
            path,
        )
        _require(
            isinstance(syllable["id"], str) and syllable["id"].strip(),
            f"{path}.id: 不能为空",
        )
        _require(
            syllable["id"] not in syllable_by_id,
            f"{path}.id: 重复 {syllable['id']}",
        )
        _require(
            isinstance(syllable["reading"], str) and syllable["reading"].strip(),
            f"{path}.reading: 不能为空",
        )
        _check_state(
            syllable.get("review_state", "auto_draft"), f"{path}.review_state"
        )
        _check_provenance(
            syllable.get("provenance", "auto"), f"{path}.provenance"
        )
        _check_span(
            syllable["start_sec"], syllable["end_sec"], duration, f"{path} 时间"
        )
        phone_ids = syllable.get("phone_ids", [])
        _require(
            isinstance(phone_ids, list)
            and all(isinstance(pid, str) for pid in phone_ids),
            f"{path}.phone_ids: 必须是字符串数组",
        )
        last_phone_index = -1
        referenced = []
        for pid in phone_ids:
            _require(pid in phone_by_id, f"{path}.phone_ids: 未知音素 {pid}")
            current = phone_order[pid]
            _require(
                current > last_phone_index,
                f"{path}.phone_ids: 必须按音素顺序引用且不重复",
            )
            last_phone_index = current
            referenced.append(phone_by_id[pid])
        nuclei = [phone for phone in referenced if phone["role"] == "nucleus"]

        vowel_onset = syllable.get("vowel_onset_sec")
        if vowel_onset is not None:
            _require(_is_number(vowel_onset), f"{path}.vowel_onset_sec: 必须是数值")
            _require(
                syllable["start_sec"] - 1e-6
                <= vowel_onset
                <= syllable["end_sec"] + 1e-6,
                f"{path}.vowel_onset_sec: 超出音节范围",
            )
            _require(
                any(
                    nucleus["start_sec"] - 1e-9
                    <= vowel_onset
                    < nucleus["end_sec"]
                    for nucleus in nuclei
                ),
                f"{path}.vowel_onset_sec: 必须落在韵核之内",
            )

        regions = syllable.get("stable_vowel_regions_sec", [])
        _require(isinstance(regions, list), f"{path}.stable_vowel_regions_sec: 必须是数组")
        prev_region_end = None
        for region_index, region in enumerate(regions):
            rpath = f"{path}.stable_vowel_regions_sec[{region_index}]"
            _require(
                isinstance(region, list)
                and len(region) == 2
                and _is_number(region[0])
                and _is_number(region[1]),
                f"{rpath}: 必须是 [start, end] 数值对",
            )
            rs, re_ = region
            _check_span(rs, re_, duration, rpath)
            _require(
                rs >= syllable["start_sec"] - 1e-6
                and re_ <= syllable["end_sec"] + 1e-6,
                f"{rpath}: 超出音节范围",
            )
            _require(
                any(
                    nucleus["start_sec"] - 1e-6 <= rs
                    and re_ <= nucleus["end_sec"] + 1e-6
                    for nucleus in nuclei
                ),
                f"{rpath}: 稳定区必须位于韵核之内",
            )
            if prev_region_end is not None:
                _require(
                    rs + 1e-6 >= prev_region_end,
                    f"{rpath}: 稳定区不得重叠且需按时间排序",
                )
            prev_region_end = re_
        if "f0_median_midi" in syllable and syllable["f0_median_midi"] is not None:
            _require(
                _is_number(syllable["f0_median_midi"]),
                f"{path}.f0_median_midi: 必须是数值",
            )
        syllable_by_id[syllable["id"]] = syllable
        syllable_order[syllable["id"]] = index

    transitions = doc.get("transitions", [])
    _require(isinstance(transitions, list), "marks.transitions: 必须是数组")
    transition_ids = set()
    for index, transition in enumerate(transitions):
        path = f"transitions[{index}]"
        _check_keys(
            transition,
            {
                "id",
                "reading",
                "kind",
                "from_syllable_id",
                "to_syllable_id",
                "start_sec",
                "boundary_sec",
                "end_sec",
                "review_state",
                "provenance",
            },
            {
                "id",
                "reading",
                "kind",
                "from_syllable_id",
                "start_sec",
                "boundary_sec",
                "end_sec",
            },
            path,
        )
        _require(
            isinstance(transition["id"], str) and transition["id"].strip(),
            f"{path}.id: 不能为空",
        )
        _require(
            transition["id"] not in transition_ids,
            f"{path}.id: 重复 {transition['id']}",
        )
        transition_ids.add(transition["id"])
        _require(
            isinstance(transition["reading"], str) and transition["reading"].strip(),
            f"{path}.reading: 不能为空",
        )
        _require(
            transition["kind"] in TRANSITION_KINDS,
            f"{path}.kind: 无效过渡类型",
        )
        _require(
            transition["from_syllable_id"] in syllable_by_id,
            f"{path}.from_syllable_id: 未知音节",
        )
        to_id = transition.get("to_syllable_id")
        if to_id is not None:
            _require(
                isinstance(to_id, str) and to_id in syllable_by_id,
                f"{path}.to_syllable_id: 未知音节",
            )
        if transition["kind"] in ("cross_syllable_vc", "vv"):
            _require(
                to_id is not None,
                f"{path}: {transition['kind']} 必须引用 to_syllable_id",
            )
            _require(
                syllable_order[to_id]
                == syllable_order[transition["from_syllable_id"]] + 1,
                f"{path}: 必须引用相邻音节",
            )
        _check_span(
            transition["start_sec"],
            transition["end_sec"],
            duration,
            f"{path} 时间",
        )
        boundary = transition["boundary_sec"]
        _require(_is_number(boundary), f"{path}.boundary_sec: 必须是数值")
        _require(
            transition["start_sec"] <= boundary <= transition["end_sec"],
            f"{path}.boundary_sec: 必须落在过渡窗口内",
        )
        _check_state(
            transition.get("review_state", "auto_draft"), f"{path}.review_state"
        )
        _check_provenance(
            transition.get("provenance", "auto"), f"{path}.provenance"
        )

    tags = doc.get("tags", [])
    _require(isinstance(tags, list), "marks.tags: 必须是数组")
    for index, tag in enumerate(tags):
        path = f"tags[{index}]"
        _check_keys(tag, {"tag", "scope", "provenance"}, {"tag", "scope"}, path)
        _require(
            isinstance(tag["tag"], str) and tag["tag"].strip(),
            f"{path}.tag: 不能为空",
        )
        _check_provenance(tag.get("provenance", "auto"), f"{path}.provenance")
        scope = tag["scope"]
        _require(isinstance(scope, dict), f"{path}.scope: 必须是对象")
        kind = scope.get("kind")
        if kind == "phrase":
            _check_keys(scope, {"kind"}, {"kind"}, f"{path}.scope")
        elif kind == "syllable":
            _check_keys(
                scope,
                {"kind", "syllable_id"},
                {"kind", "syllable_id"},
                f"{path}.scope",
            )
            _require(
                isinstance(scope["syllable_id"], str)
                and scope["syllable_id"] in syllable_by_id,
                f"{path}.scope.syllable_id: 未知音节",
            )
        elif kind == "span":
            _check_keys(
                scope,
                {"kind", "start_sec", "end_sec"},
                {"kind", "start_sec", "end_sec"},
                f"{path}.scope",
            )
            _check_span(
                scope["start_sec"],
                scope["end_sec"],
                duration,
                f"{path}.scope 时间",
            )
        else:
            raise ValueError(f"{path}.scope.kind: 无效作用域 {kind!r}")


def validate_manifest(doc):
    """Validate a VoicebankManifest v1 document."""
    _check_keys(
        doc,
        {
            "schema_version",
            "library_id",
            "name",
            "singer",
            "default_language",
            "aligner_revision",
            "phrases",
        },
        {"schema_version", "library_id", "name", "default_language", "phrases"},
        "voicebank.json",
    )
    _require(
        doc["schema_version"] == SCHEMA_VERSION and _is_int(doc["schema_version"]),
        "voicebank.json.schema_version: 必须是 1",
    )
    for key in ("library_id", "name", "default_language"):
        _require(
            isinstance(doc[key], str) and doc[key].strip(),
            f"voicebank.json.{key}: 不能为空",
        )
    for key in ("singer", "aligner_revision"):
        if key in doc and doc[key] is not None:
            _require(isinstance(doc[key], str), f"voicebank.json.{key}: 必须是字符串或 null")
    phrases = doc["phrases"]
    _require(isinstance(phrases, list), "voicebank.json.phrases: 必须是数组")
    seen = set()
    for index, entry in enumerate(phrases):
        path = f"phrases[{index}]"
        _check_keys(
            entry,
            {
                "phrase_id",
                "wav_rel_path",
                "marks_rel_path",
                "content_sha256",
                "duration_sec",
                "lyric_summary",
                "review_state",
                "tags",
            },
            {
                "phrase_id",
                "wav_rel_path",
                "marks_rel_path",
                "content_sha256",
                "duration_sec",
            },
            path,
        )
        _require(
            isinstance(entry["phrase_id"], str) and entry["phrase_id"].strip(),
            f"{path}.phrase_id: 不能为空",
        )
        _require(
            entry["phrase_id"] not in seen,
            f"{path}.phrase_id: 重复 {entry['phrase_id']}",
        )
        seen.add(entry["phrase_id"])
        _check_rel_path(entry["wav_rel_path"], f"{path}.wav_rel_path")
        _check_rel_path(entry["marks_rel_path"], f"{path}.marks_rel_path")
        _check_sha256(entry["content_sha256"], f"{path}.content_sha256")
        _require(
            _is_number(entry["duration_sec"]) and entry["duration_sec"] > 0,
            f"{path}.duration_sec: 必须为正数",
        )
        if entry.get("lyric_summary") is not None:
            _require(
                isinstance(entry["lyric_summary"], str),
                f"{path}.lyric_summary: 必须是字符串或 null",
            )
        _check_state(
            entry.get("review_state", "auto_draft"), f"{path}.review_state"
        )
        tags = entry.get("tags", [])
        _require(
            isinstance(tags, list) and all(isinstance(tag, str) for tag in tags),
            f"{path}.tags: 必须是字符串数组",
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_asset(root: Path, rel_path: str) -> Path:
    _check_rel_path(rel_path, "asset")
    resolved_root = root.resolve()
    candidate = (resolved_root / rel_path).resolve()
    _require(
        candidate.is_relative_to(resolved_root),
        f"路径越出库根：{rel_path}",
    )
    return candidate


def validate_library(root: Path) -> list[str]:
    """Return a list of validation issues for a published v1 library."""
    root = Path(root).resolve()
    issues: list[str] = []
    manifest_path = root / "voicebank.json"
    if not manifest_path.exists():
        return ["voicebank.json: 文件不存在"]
    try:
        manifest = _read_json(manifest_path)
        validate_manifest(manifest)
    except (OSError, ValueError, TypeError) as exc:
        return [f"voicebank.json: {exc}"]
    for index, entry in enumerate(manifest["phrases"]):
        prefix = f"phrases[{index}]({entry.get('phrase_id')})"
        try:
            wav_path = _resolve_asset(root, entry["wav_rel_path"])
            marks_path = _resolve_asset(root, entry["marks_rel_path"])
        except ValueError as exc:
            issues.append(f"{prefix}: {exc}")
            continue
        if not wav_path.is_file():
            issues.append(f"{prefix}: WAV 不存在 {entry['wav_rel_path']}")
            continue
        actual_hash = _sha256_file(wav_path)
        if actual_hash != entry["content_sha256"]:
            issues.append(
                f"{prefix}: 索引 content_sha256 与 WAV 不符"
            )
        info = _wav_info(wav_path)
        actual_duration = info["frames"] / info["sample_rate"]
        tolerance = 1.0 / info["sample_rate"] + 1e-9
        if abs(entry["duration_sec"] - actual_duration) > tolerance:
            issues.append(f"{prefix}: 索引 duration_sec 与 WAV 帧数不符")
        if not marks_path.is_file():
            issues.append(f"{prefix}: marks 不存在 {entry['marks_rel_path']}")
            continue
        try:
            marks = _read_json(marks_path)
            validate_marks(marks)
        except (OSError, ValueError, TypeError) as exc:
            issues.append(f"{prefix}: marks 无效：{exc}")
            continue
        if marks["phrase_id"] != entry["phrase_id"]:
            issues.append(f"{prefix}: marks phrase_id 不一致")
        if marks["wav_rel_path"] != entry["wav_rel_path"]:
            issues.append(f"{prefix}: marks wav_rel_path 不一致")
        if marks["content_sha256"] != entry["content_sha256"]:
            issues.append(f"{prefix}: marks content_sha256 不一致")
        if marks["content_sha256"] != actual_hash:
            issues.append(f"{prefix}: marks content_sha256 与 WAV 不符")
        if abs(marks["duration_sec"] - entry["duration_sec"]) > 1e-9:
            issues.append(f"{prefix}: marks duration_sec 不一致")
        if marks["sample_rate"] != info["sample_rate"]:
            issues.append(f"{prefix}: marks sample_rate 与 WAV 不符")
        if abs(marks["duration_sec"] - actual_duration) > tolerance:
            issues.append(f"{prefix}: marks duration_sec 与 WAV 帧数不符")
        if marks.get("review_state", "auto_draft") != entry.get(
            "review_state", "auto_draft"
        ):
            issues.append(f"{prefix}: marks 与索引 review_state 不一致")
    return issues


# ---------------------------------------------------------------------------
# v1 marks document generation
# ---------------------------------------------------------------------------


def _build_transitions(phones, syllables, duration):
    by_id = {phone["id"]: phone for phone in phones}
    transitions = []

    def add(reading, kind, from_id, to_id, start, boundary, end):
        start = _round_sec(max(0.0, min(float(start), duration)))
        end = _round_sec(max(0.0, min(float(end), duration)))
        boundary = _round_sec(float(boundary))
        if not (start <= boundary <= end) or not (start < end):
            return
        transition = {
            "id": f"tr{len(transitions) + 1}",
            "reading": reading,
            "kind": kind,
            "from_syllable_id": from_id,
        }
        if to_id is not None:
            transition["to_syllable_id"] = to_id
        transition.update(
            {
                "start_sec": start,
                "boundary_sec": boundary,
                "end_sec": end,
                "review_state": "auto_draft",
                "provenance": "auto",
            }
        )
        transitions.append(transition)

    pre, post = 0.09, 0.11
    max_gap = 0.05
    for index, syllable in enumerate(syllables):
        syllable_phones = [by_id[pid] for pid in syllable["phone_ids"]]
        # Intra-syllable vowel -> coda.
        for left, right in zip(syllable_phones, syllable_phones[1:]):
            if left["role"] == "nucleus" and right["role"] == "coda":
                boundary = right["start_sec"]
                add(
                    left["label"] + right["label"],
                    "intra_syllable_vc",
                    syllable["id"],
                    None,
                    max(left["start_sec"], boundary - pre),
                    boundary,
                    min(syllable["end_sec"], boundary + post),
                )
        if index + 1 >= len(syllables):
            continue
        nxt = syllables[index + 1]
        # Skip continuous transitions across a real pause.
        if nxt["start_sec"] - syllable["end_sec"] > max_gap:
            continue
        previous_nuclei = [
            phone for phone in syllable_phones if phone["role"] == "nucleus"
        ]
        if not previous_nuclei:
            continue
        previous_nucleus = previous_nuclei[-1]
        next_phones = [by_id[pid] for pid in nxt["phone_ids"]]
        if not next_phones:
            continue
        first = next_phones[0]
        boundary = nxt["start_sec"]
        if first["role"] in ("onset", "coda"):
            add(
                previous_nucleus["label"] + first["label"],
                "cross_syllable_vc",
                syllable["id"],
                nxt["id"],
                max(previous_nucleus["start_sec"], boundary - pre),
                boundary,
                min(nxt["end_sec"], boundary + post),
            )
        elif first["role"] == "nucleus":
            add(
                previous_nucleus["label"] + first["label"],
                "vv",
                syllable["id"],
                nxt["id"],
                max(previous_nucleus["start_sec"], boundary - pre),
                boundary,
                min(first["end_sec"], boundary + post),
            )
    return transitions


def document(
    samples,
    sr,
    text,
    aligned=None,
    *,
    phrase_id="line01",
    wav_rel_path="phrases/line01.wav",
    content_sha256=None,
    language="ja",
    lyric=None,
    frames=None,
    sample_rate=None,
):
    """Build a validated v1 PhraseMarks draft document."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("发音/歌词文本为空")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language 不能为空")
    if lyric is not None and not isinstance(lyric, str):
        raise ValueError("lyric 必须是字符串或 null")
    syllables_spec = phonemize(text)
    actual_sr = int(sample_rate if sample_rate is not None else sr)
    frame_count = int(frames if frames is not None else len(samples))
    if frame_count <= 0:
        raise ValueError("音频为空")
    duration = frame_count / actual_sr
    if content_sha256 is None:
        content_sha256 = "0" * 64
    flat_count = sum(len(members) for _, members in syllables_spec)
    if aligned is not None:
        if not isinstance(aligned, list):
            raise ValueError("对齐 JSON 必须是数组")
        if len(aligned) != flat_count:
            raise ValueError("对齐 JSON 含多余或缺失音素")
    bounds = None
    if aligned is None:
        bounds, _ = acoustic_boundaries(samples, actual_sr, syllables_spec)

    phones: list[dict] = []
    syllables_out: list[dict] = []
    index = 0
    for syllable_index, (label, members) in enumerate(syllables_spec):
        phone_ids: list[str] = []
        member_phones: list[dict] = []
        for sound, default_role in members:
            role = default_role
            confidence = None
            if aligned is not None:
                item = aligned[index]
                if not isinstance(item, dict):
                    raise ValueError("对齐项必须是对象")
                for key in ("label", "start", "end"):
                    if key not in item:
                        raise ValueError(f"对齐项缺少字段 {key}")
                if item["label"] != sound:
                    raise ValueError(f"对齐音素不匹配：{item['label']} != {sound}")
                if not _is_number(item["start"]) or not _is_number(item["end"]):
                    raise ValueError("对齐时间必须是有限数值")
                start, end = float(item["start"]), float(item["end"])
                if item.get("role") is not None:
                    if item["role"] not in PHONE_ROLES:
                        raise ValueError(f"对齐角色无效：{item['role']}")
                    role = item["role"]
                if item.get("confidence") is not None:
                    confidence = float(item["confidence"])
                    if not (0 <= confidence <= 1):
                        raise ValueError("对齐置信度需在 0 到 1")
            else:
                start, end = float(bounds[index]), float(bounds[index + 1])
            if not (math.isfinite(start) and math.isfinite(end)):
                raise ValueError("对齐时间必须是有限数值")
            if aligned is not None and end > duration + 1e-6:
                raise ValueError("外部对齐终点超过 WAV 时长")
            end = min(duration, end)
            start, end = _round_sec(start), _round_sec(end)
            if (
                start < 0
                or end <= start
                or (phones and start < phones[-1]["end_sec"] - 1e-6)
            ):
                raise ValueError("对齐范围越界或重叠")
            phone = {
                "id": f"p{index + 1}",
                "label": sound,
                "start_sec": start,
                "end_sec": end,
                "role": role,
                "provenance": "auto",
            }
            if confidence is not None:
                phone["confidence"] = confidence
            phones.append(phone)
            phone_ids.append(phone["id"])
            member_phones.append(phone)
            index += 1
        if not member_phones:
            raise ValueError("音节没有音素")
        syllable = {
            "id": f"s{syllable_index + 1}",
            "reading": label,
            "start_sec": member_phones[0]["start_sec"],
            "end_sec": member_phones[-1]["end_sec"],
            "phone_ids": phone_ids,
        }
        nuclei = [phone for phone in member_phones if phone["role"] == "nucleus"]
        if nuclei:
            nucleus = nuclei[0]
            anchor = _round_sec(nucleus["start_sec"])
            if not (nucleus["start_sec"] <= anchor < nucleus["end_sec"]):
                raise ValueError("元音落点必须位于韵核内")
            syllable["vowel_onset_sec"] = anchor
            regions = []
            span = nucleus["end_sec"] - nucleus["start_sec"]
            if span > 0:
                region_start = max(
                    _round_sec(nucleus["start_sec"] + span * 0.15),
                    nucleus["start_sec"],
                )
                region_end = min(
                    _round_sec(nucleus["end_sec"] - span * 0.20),
                    nucleus["end_sec"],
                )
                if region_end - region_start >= 0.01:
                    regions = [[region_start, region_end]]
            syllable["stable_vowel_regions_sec"] = regions
            pitch = estimate_pitch(
                samples, actual_sr, nucleus["start_sec"], nucleus["end_sec"]
            )
            if pitch is not None:
                syllable["f0_median_midi"] = round(float(pitch), 2)
        else:
            syllable["stable_vowel_regions_sec"] = []
        syllable["review_state"] = "auto_draft"
        syllable["provenance"] = "auto"
        syllables_out.append(syllable)

    transitions = _build_transitions(phones, syllables_out, duration)
    doc = {
        "schema_version": SCHEMA_VERSION,
        "phrase_id": phrase_id,
        "wav_rel_path": wav_rel_path,
        "content_sha256": content_sha256,
        "sample_rate": actual_sr,
        "duration_sec": duration,
        "language": language,
    }
    if lyric is not None:
        doc["lyric"] = lyric
    doc.update(
        {
            "review_state": "auto_draft",
            "phones": phones,
            "syllables": syllables_out,
            "transitions": transitions,
            "tags": [],
        }
    )
    validate_marks(doc)
    return doc


# ---------------------------------------------------------------------------
# Re-run merging / migration helpers
# ---------------------------------------------------------------------------


def _migration_diff(existing, fresh):
    existing_phone_ids = {p["id"] for p in existing.get("phones", [])}
    fresh_phone_ids = {p["id"] for p in fresh.get("phones", [])}
    existing_syllable_ids = {s["id"] for s in existing.get("syllables", [])}
    fresh_syllable_ids = {s["id"] for s in fresh.get("syllables", [])}
    existing_transition_ids = {t["id"] for t in existing.get("transitions", [])}
    fresh_transition_ids = {t["id"] for t in fresh.get("transitions", [])}

    manual_phone_ids = {
        p["id"]
        for p in existing.get("phones", [])
        if p.get("provenance", "auto") == "manual"
    }
    locked_syllables = [
        s
        for s in existing.get("syllables", [])
        if s.get("provenance", "auto") == "manual"
        or s.get("review_state", "auto_draft") in HUMAN_LOCKED_STATES
    ]
    locked_syllable_ids = {s["id"] for s in locked_syllables}
    locked_transitions = [
        t
        for t in existing.get("transitions", [])
        if t.get("provenance", "auto") == "manual"
        or t.get("review_state", "auto_draft") in HUMAN_LOCKED_STATES
    ]
    locked_transition_ids = {t["id"] for t in locked_transitions}

    locked_syllable_phone_refs = {
        pid for s in locked_syllables for pid in s.get("phone_ids", [])
    }
    locked_transition_refs = set()
    for t in locked_transitions:
        locked_transition_refs.add(t["from_syllable_id"])
        if t.get("to_syllable_id"):
            locked_transition_refs.add(t["to_syllable_id"])
    manual_tag_syllable_refs = {
        tag["scope"]["syllable_id"]
        for tag in existing.get("tags", [])
        if tag.get("provenance", "auto") == "manual"
        and isinstance(tag.get("scope"), dict)
        and tag["scope"].get("kind") == "syllable"
    }
    retained_tag_syllable_refs = {
        syllable_id
        for syllable_id in manual_tag_syllable_refs
        if syllable_id not in fresh_syllable_ids
    }

    diff = {
        "missing_phone_ids": sorted(existing_phone_ids - fresh_phone_ids),
        "missing_syllable_ids": sorted(existing_syllable_ids - fresh_syllable_ids),
        "missing_transition_ids": sorted(
            existing_transition_ids - fresh_transition_ids
        ),
        "missing_manual_phone_ids": sorted(manual_phone_ids - fresh_phone_ids),
        "missing_locked_syllable_ids": sorted(
            locked_syllable_ids - fresh_syllable_ids
        ),
        "missing_locked_transition_ids": sorted(
            locked_transition_ids - fresh_transition_ids
        ),
        "missing_locked_phone_refs": sorted(
            locked_syllable_phone_refs - fresh_phone_ids
        ),
        "missing_locked_transition_refs": sorted(
            locked_transition_refs - fresh_syllable_ids
        ),
        "missing_manual_tag_syllable_refs": sorted(retained_tag_syllable_refs),
    }
    human_loss = any(
        diff[key]
        for key in (
            "missing_manual_phone_ids",
            "missing_locked_syllable_ids",
            "missing_locked_transition_ids",
            "missing_locked_phone_refs",
            "missing_locked_transition_refs",
            "missing_manual_tag_syllable_refs",
        )
    )
    return diff, human_loss


def _merge_auto_draft(existing, fresh):
    """Merge fresh automatic analysis into existing marks (mirrors Rust contract)."""
    if (
        existing.get("review_state", "auto_draft") in HUMAN_LOCKED_STATES
        or existing.get("content_sha256") != fresh.get("content_sha256")
    ):
        return copy.deepcopy(existing)
    merged = copy.deepcopy(fresh)
    # Preserve human-set phrase state (needs_review) and lyric.
    if existing.get("review_state", "auto_draft") != "auto_draft":
        merged["review_state"] = existing["review_state"]
    if existing.get("lyric") is not None:
        merged["lyric"] = existing["lyric"]

    manual_phones = {
        p["id"]: p
        for p in existing.get("phones", [])
        if p.get("provenance", "auto") == "manual"
    }
    for idx, phone in enumerate(merged.get("phones", [])):
        if phone["id"] in manual_phones:
            merged["phones"][idx] = copy.deepcopy(manual_phones[phone["id"]])

    locked_syllables = {
        s["id"]: s
        for s in existing.get("syllables", [])
        if s.get("provenance", "auto") == "manual"
        or s.get("review_state", "auto_draft") in HUMAN_LOCKED_STATES
    }
    for idx, syllable in enumerate(merged.get("syllables", [])):
        if syllable["id"] in locked_syllables:
            merged["syllables"][idx] = copy.deepcopy(locked_syllables[syllable["id"]])

    locked_transitions = {
        t["id"]: t
        for t in existing.get("transitions", [])
        if t.get("provenance", "auto") == "manual"
        or t.get("review_state", "auto_draft") in HUMAN_LOCKED_STATES
    }
    for idx, transition in enumerate(merged.get("transitions", [])):
        if transition["id"] in locked_transitions:
            merged["transitions"][idx] = copy.deepcopy(
                locked_transitions[transition["id"]]
            )

    fresh_syllable_ids = {s["id"] for s in merged.get("syllables", [])}
    fresh_tags = merged.get("tags", [])
    for tag in existing.get("tags", []):
        scope = tag.get("scope") if isinstance(tag.get("scope"), dict) else {}
        if scope.get("kind") == "syllable" and scope.get(
            "syllable_id"
        ) not in fresh_syllable_ids:
            if tag.get("provenance", "auto") == "manual":
                # Guarded by migration_diff; keep unreachable safe behavior.
                fresh_tags.append(copy.deepcopy(tag))
            continue
        if tag.get("provenance", "auto") == "manual" or tag not in fresh_tags:
            if tag not in fresh_tags:
                fresh_tags.append(copy.deepcopy(tag))
    merged["tags"] = fresh_tags
    return merged


# ---------------------------------------------------------------------------
# JSON / filesystem helpers
# ---------------------------------------------------------------------------


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temp, path)


def _atomic_copy(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + f".tmp-{os.getpid()}")
    shutil.copyfile(source, temp)
    os.replace(temp, target)


def _normalize_mapping(value) -> dict:
    if not isinstance(value, dict):
        return {}
    result = {}
    for key, item in value.items():
        if isinstance(key, str):
            normalized = key.replace("\\", "/")
            while normalized.startswith("./"):
                normalized = normalized[2:]
            result[normalized] = item
    return result


def _lookup_mapping(mapping: dict, rel: str, phrase_id: str):
    candidates = [rel, Path(rel).name, Path(rel).stem, phrase_id]
    for key in candidates:
        if key in mapping:
            return mapping[key]
    return None


def _parse_transcript(value):
    if isinstance(value, str):
        reading = value.strip()
        if not reading:
            raise ValueError("transcript 为空")
        return reading, value
    if isinstance(value, dict):
        if "reading" in value:
            reading = value["reading"]
        elif "text" in value:
            reading = value["text"]
        else:
            raise ValueError("transcript 对象需要 reading 或 text")
        if not isinstance(reading, str) or not reading.strip():
            raise ValueError("transcript reading 为空")
        if "lyric" in value:
            lyric = value["lyric"]
            if lyric is not None and not isinstance(lyric, str):
                raise ValueError("transcript lyric 必须是字符串或 null")
        else:
            lyric = reading
        return reading.strip(), lyric
    raise ValueError("transcript 必须是字符串或对象")


def _sanitize_phrase_id(raw: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw)).strip("-._")
    if not sanitized:
        sanitized = "phrase"
    if not sanitized[0].isalnum():
        sanitized = "p-" + sanitized
    return sanitized


def _default_library_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "voicebank"


def _source_id(sha256: str) -> str:
    return f"src-{sha256[:12]}"


def _copy_source_to_review(output_root: Path, source: Path, parts, expected_sha=None):
    """Copy a source recording under review/source/, returning (rel_path, sha256)."""
    if expected_sha is not None:
        actual = _sha256_file(source)
        if actual != expected_sha:
            raise ValueError(
                f"来源原录音哈希不匹配：{actual[:12]}… != {expected_sha[:12]}…"
            )
    clean_parts = [part for part in parts if part not in ("", ".")]
    if not clean_parts or any(part == ".." for part in clean_parts):
        raise ValueError("来源录音目标路径无效")
    sha = expected_sha or _sha256_file(source)

    def try_target(extra_suffix=""):
        if extra_suffix:
            stem = Path(clean_parts[-1]).stem
            suffix = Path(clean_parts[-1]).suffix
            name = f"{stem}-{extra_suffix}{suffix}"
            parts_local = clean_parts[:-1] + [name]
        else:
            parts_local = clean_parts
        return "/".join(["review", "source", *parts_local])

    dest_rel = try_target()
    dest = output_root / dest_rel
    if dest.exists():
        if _sha256_file(dest) == sha:
            return dest_rel, sha
        dest_rel = try_target(sha[:8])
        dest = output_root / dest_rel
        if dest.exists():
            if _sha256_file(dest) == sha:
                return dest_rel, sha
            raise ValueError("无法保留来源录音：目标文件冲突")
    if dest.resolve() != source.resolve():
        _atomic_copy(source, dest)
    if _sha256_file(dest) != sha:
        raise ValueError("来源录音复制后哈希不匹配")
    return dest_rel, sha


def _now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _audit_entry(
    event,
    *,
    object_id,
    phrase_id,
    wav_rel_path,
    source_version,
    wav_window_sec,
    review_method,
    outcome,
    changes=None,
    remaining_doubts=None,
    listened_ranges_sec=None,
    heard_issues=None,
    **extra,
):
    entry = {
        "timestamp": _now_iso(),
        "event": event,
        "object_id": object_id,
        "phrase_id": phrase_id,
        "wav_rel_path": wav_rel_path,
        "source_version": source_version,
        "wav_window_sec": wav_window_sec,
        "listened_ranges_sec": listened_ranges_sec or [],
        "review_method": review_method,
        "heard_issues": heard_issues or [],
        "changes": changes or [],
        "outcome": outcome,
        "remaining_doubts": remaining_doubts or [],
    }
    entry.update(extra)
    return entry


def _append_audit(output_root: Path, entries):
    review_dir = output_root / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    path = review_dir / "audit.jsonl"
    if not entries:
        if not path.exists():
            path.write_text("", encoding="utf-8")
        return
    with path.open("a", encoding="utf-8") as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _archive_old_marks(output_root: Path, phrase_id: str, existing: dict) -> str:
    digest = hashlib.sha256(
        json.dumps(existing, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    rel_path = f"review/archive/{phrase_id}.{digest}.marks.json"
    target = output_root / rel_path
    if not target.exists():
        atomic_json(target, existing)
    return rel_path


def _make_manifest_entry(marks, marks_rel_path, existing_entry=None):
    entry = {
        "phrase_id": marks["phrase_id"],
        "wav_rel_path": marks["wav_rel_path"],
        "marks_rel_path": marks_rel_path,
        "content_sha256": marks["content_sha256"],
        "duration_sec": marks["duration_sec"],
    }
    lyric_summary = marks.get("lyric")
    if lyric_summary is None and existing_entry is not None:
        lyric_summary = existing_entry.get("lyric_summary")
    if lyric_summary is not None:
        entry["lyric_summary"] = lyric_summary
    entry["review_state"] = marks.get("review_state", "auto_draft")
    tag_names = {tag["tag"] for tag in marks.get("tags", [])}
    if existing_entry is not None:
        tag_names.update(existing_entry.get("tags", []) or [])
    if tag_names:
        entry["tags"] = sorted(tag_names)
    return entry


def _build_source_entry(
    output_root: Path,
    audio: Path,
    rel: str,
    phrase_id: str,
    wav_rel_path: str,
    marks: dict,
    input_entry,
    input_root: Path,
):
    """Build one review/sources.json phrase record. Returns (entry, warnings)."""
    warnings = []
    audio_info = _wav_info(audio)
    audio_sha = _sha256_file(audio)
    if input_entry is not None:
        orig_sha = input_entry.get("original_sha256") or input_entry.get(
            "source_sha256"
        )
        orig_sr = input_entry.get("original_sample_rate", input_entry.get("source_sample_rate"))
        channels = input_entry.get("channels", input_entry.get("source_channels"))
        start_sample = input_entry.get("start_sample")
        end_sample = input_entry.get("end_sample")
        cut_method = input_entry.get("cut_method") or "split_plan"
        original_frames = input_entry.get("original_frames")
        source_rel_path = None
        source_in_rel = input_entry.get("source_rel_path")
        if source_in_rel:
            _check_rel_path(source_in_rel, "sources.source_rel_path")
            source_file = _resolve_asset(input_root, source_in_rel)
            if source_file.is_file():
                if source_in_rel.startswith("review/source/"):
                    parts = source_in_rel.split("/")[2:]
                else:
                    parts = [Path(source_in_rel).name]
                source_rel_path, copied_sha = _copy_source_to_review(
                    output_root, source_file, parts, expected_sha=orig_sha
                )
                if orig_sha is None:
                    orig_sha = copied_sha
                source_info = _wav_info(source_file)
                original_frames = source_info["frames"]
                if orig_sr is None:
                    orig_sr = source_info["sample_rate"]
                if channels is None:
                    channels = source_info["channels"]
                if int(orig_sr) != source_info["sample_rate"]:
                    raise ValueError("来源原录音采样率与 sources 记录不一致")
                if int(channels) != source_info["channels"]:
                    raise ValueError("来源原录音声道数与 sources 记录不一致")
            else:
                warnings.append(f"来源原录音缺失：{source_in_rel}")
        if start_sample is None:
            start_sample = 0
        if end_sample is None:
            end_sample = int(original_frames) if original_frames is not None else audio_info["frames"]
        if not (_is_int(start_sample) and _is_int(end_sample)):
            raise ValueError("sources 采样范围必须是整数")
        if not (0 <= start_sample < end_sample):
            raise ValueError("sources 采样范围无效")
        if original_frames is not None and end_sample > int(original_frames):
            raise ValueError("sources 采样范围超过原录音帧数")
        if orig_sha is None:
            orig_sha = audio_sha
            warnings.append("来源原录音哈希缺失，使用发布句 WAV 哈希代替")
        if orig_sr is None:
            orig_sr = audio_info["sample_rate"]
        if channels is None:
            channels = audio_info["channels"]
    else:
        source_rel_path, orig_sha = _copy_source_to_review(
            output_root, audio, list(Path(rel).parts)
        )
        orig_sr = audio_info["sample_rate"]
        channels = audio_info["channels"]
        original_frames = audio_info["frames"]
        start_sample = 0
        end_sample = audio_info["frames"]
        cut_method = "full_file"

    entry = {
        "phrase_id": phrase_id,
        "wav_rel_path": wav_rel_path,
        "content_sha256": marks["content_sha256"],
        "source_id": _source_id(orig_sha),
        "original_sha256": orig_sha,
        "original_sample_rate": int(orig_sr),
        "channels": int(channels),
        "start_sample": int(start_sample),
        "end_sample": int(end_sample),
        "half_open": True,
        "cut_method": cut_method,
        "review_state": marks.get("review_state", "auto_draft"),
    }
    if source_rel_path:
        entry["source_rel_path"] = source_rel_path
    if original_frames is not None:
        entry["original_frames"] = int(original_frames)
    return entry, warnings


def _copy_existing_source_entry(existing, phrase_id, wav_rel_path, marks):
    if not isinstance(existing, dict):
        return None
    entry = copy.deepcopy(existing)
    entry["phrase_id"] = phrase_id
    entry["wav_rel_path"] = wav_rel_path
    entry["content_sha256"] = marks["content_sha256"]
    entry["review_state"] = marks.get("review_state", "auto_draft")
    return entry


def _fallback_source_entry(output_root: Path, dest_wav: Path, wav_rel_path, phrase_id, marks, cut_method):
    info = _wav_info(dest_wav)
    sha = _sha256_file(dest_wav)
    entry = {
        "phrase_id": phrase_id,
        "wav_rel_path": wav_rel_path,
        "content_sha256": marks["content_sha256"],
        "source_id": _source_id(sha),
        "original_sha256": sha,
        "original_sample_rate": info["sample_rate"],
        "channels": info["channels"],
        "start_sample": 0,
        "end_sample": info["frames"],
        "half_open": True,
        "cut_method": cut_method,
        "review_state": marks.get("review_state", "auto_draft"),
        "original_frames": info["frames"],
    }
    try:
        rel_path, _ = _copy_source_to_review(
            output_root, dest_wav, [dest_wav.name]
        )
        entry["source_rel_path"] = rel_path
    except (OSError, ValueError):
        pass
    return entry


# ---------------------------------------------------------------------------
# prepare subcommand
# ---------------------------------------------------------------------------


def _prepare_resolve_fresh_doc(
    audio: Path,
    rel: str,
    phrase_id: str,
    wav_rel_path: str,
    content_sha256: str,
    language: str,
    transcripts: dict,
    lyrics: dict,
    args,
):
    info = _wav_info(audio)
    samples, sr, meta = read_wav_details(audio)
    if meta["frames"] != info["frames"] or meta["sample_rate"] != info["sample_rate"]:
        raise ValueError("WAV 元数据读取不一致")
    supplied = _lookup_mapping(transcripts, rel, phrase_id)
    if supplied is None:
        reading = audio.stem.strip("xX")
        lyric = reading
    else:
        reading, lyric = _parse_transcript(supplied)
    lyric_override = _lookup_mapping(lyrics, rel, phrase_id)
    if lyric_override is not None:
        if not isinstance(lyric_override, str):
            raise ValueError("lyrics 映射值必须是字符串")
        lyric = lyric_override if lyric_override.strip() else None
    if not reading:
        raise ValueError("无法从文件名或 transcripts 得到读音")
    aligned = None
    if getattr(args, "alignment_dir", None):
        alignment_dir = Path(args.alignment_dir)
        candidates = [
            alignment_dir / Path(rel).with_suffix(".phones.json"),
            alignment_dir / f"{Path(rel).stem}.phones.json",
            alignment_dir / f"{phrase_id}.phones.json",
        ]
        alignment_path = next(
            (candidate for candidate in candidates if candidate.is_file()), None
        )
        if alignment_path is None:
            raise ValueError(f"找不到对齐文件：{rel}.phones.json")
        aligned = _read_json(alignment_path)
    doc = document(
        samples,
        sr,
        reading,
        aligned,
        phrase_id=phrase_id,
        wav_rel_path=wav_rel_path,
        content_sha256=content_sha256,
        language=language,
        lyric=lyric,
        frames=meta["frames"],
        sample_rate=meta["sample_rate"],
    )
    return doc, aligned is not None


def _prepare_one_phrase(
    *,
    args,
    output,
    audio,
    rel,
    phrase_id,
    input_sources_entry,
    input_root,
    existing_entry,
    existing_source_entry,
    transcripts,
    lyrics,
    language,
):
    phrases_dir = output / "phrases"
    dest_wav = phrases_dir / f"{phrase_id}.wav"
    dest_marks = phrases_dir / f"{phrase_id}.marks.json"
    wav_rel = f"phrases/{phrase_id}.wav"
    marks_rel = f"phrases/{phrase_id}.marks.json"
    report = {
        "file": rel,
        "phrase_id": phrase_id,
        "wav_rel_path": wav_rel,
        "marks_rel_path": marks_rel,
    }
    audit = []
    errors = []
    warnings = []

    src_hash = _sha256_file(audio)
    dest_exists = dest_wav.exists()
    dest_hash = _sha256_file(dest_wav) if dest_exists else None
    has_existing_marks = dest_marks.exists()

    def finish(
        status,
        marks,
        source_entry,
        *,
        extra_audit=None,
        error_messages=None,
        report_extra=None,
    ):
        report["status"] = status
        if warnings:
            report["warnings"] = list(warnings)
        if report_extra:
            report.update(report_extra)
        entry = (
            _make_manifest_entry(marks, marks_rel, existing_entry)
            if marks is not None
            else None
        )
        if source_entry is None and marks is not None and dest_wav.exists():
            source_entry = _fallback_source_entry(
                output, dest_wav, wav_rel, phrase_id, marks, "preserved_audio"
            )
        if error_messages:
            errors.extend(error_messages)
        result = {
            "report": report,
            "entry": entry,
            "source_entry": source_entry,
            "audit": audit,
            "errors": errors,
        }
        return result

    # 1. Published audio changed / differs from the source input: preserve old version.
    if dest_exists and dest_hash != src_hash:
        diff = {
            "phrase_id": phrase_id,
            "reason": "audio_hash_changed",
            "old_content_sha256": dest_hash,
            "new_source_sha256": src_hash,
        }
        report["migration_diff"] = diff
        old_marks = None
        if has_existing_marks:
            try:
                candidate = _read_json(dest_marks)
                validate_marks(candidate)
                if candidate.get("content_sha256") == dest_hash:
                    old_marks = candidate
            except (OSError, ValueError, TypeError):
                old_marks = None
        audit.append(
            _audit_entry(
                "prepare_rerun_conflict",
                object_id=phrase_id,
                phrase_id=phrase_id,
                wav_rel_path=wav_rel,
                source_version=src_hash,
                wav_window_sec=[0.0, 0.0],
                review_method="content_hash_check",
                outcome="preserved",
                changes=[
                    {
                        "field": "audio_hash",
                        "before": dest_hash,
                        "after": src_hash,
                    }
                ],
                remaining_doubts=["音频哈希变化，旧版 WAV 与 sidecar 保留；请人工迁移"],
            )
        )
        source_entry = (
            _copy_existing_source_entry(
                existing_source_entry, phrase_id, wav_rel, old_marks
            )
            if old_marks is not None and existing_source_entry is not None
            else None
        )
        if old_marks is not None and source_entry is None:
            source_entry = _fallback_source_entry(
                output, dest_wav, wav_rel, phrase_id, old_marks, "preserved_audio"
            )
        messages = [
            f"音频哈希变化：旧版保留（旧 {dest_hash[:12]}…，新源 {src_hash[:12]}…）；返回迁移差异"
        ]
        return finish(
            "preserved_audio_hash_changed",
            old_marks,
            source_entry,
            error_messages=messages,
        )

    # 2. Existing sidecar: preserve / merge / report.
    if has_existing_marks:
        if not dest_exists:
            messages = ["已有 sidecar 但缺少对应 WAV；未覆盖 sidecar"]
            audit.append(
                _audit_entry(
                    "prepare_preserved_incomplete",
                    object_id=phrase_id,
                    phrase_id=phrase_id,
                    wav_rel_path=wav_rel,
                    source_version=src_hash,
                    wav_window_sec=[0.0, 0.0],
                    review_method="existing_sidecar_preserved",
                    outcome="preserved",
                    remaining_doubts=["缺少 WAV，无法发布"],
                )
            )
            return finish(
                "preserved_incomplete",
                None,
                None,
                error_messages=messages,
            )
        try:
            existing = _read_json(dest_marks)
            validate_marks(existing)
        except (OSError, ValueError, TypeError) as exc:
            messages = [f"已有 sidecar 不是有效 v1，已保留未覆盖：{exc}"]
            audit.append(
                _audit_entry(
                    "prepare_preserved_legacy_sidecar",
                    object_id=phrase_id,
                    phrase_id=phrase_id,
                    wav_rel_path=wav_rel,
                    source_version=dest_hash,
                    wav_window_sec=[0.0, 0.0],
                    review_method="existing_sidecar_preserved",
                    outcome="preserved",
                    remaining_doubts=["旧版/无效 sidecar 未迁移；请人工处理"],
                )
            )
            entry = existing_entry
            source_entry = existing_source_entry
            report["status"] = "preserved_legacy_sidecar"
            report["warnings"] = list(warnings)
            if entry is not None:
                # Preserve existing manifest/source entries when available.
                pass
            errors.extend(messages)
            return {
                "report": report,
                "entry": entry,
                "source_entry": source_entry,
                "audit": audit,
                "errors": errors,
                "preserved_entry_only": True,
            }
        info = _wav_info(audio)
        duration = info["frames"] / info["sample_rate"]
        stale_reason = None
        if existing["content_sha256"] != dest_hash:
            stale_reason = "sidecar 内容哈希与发布 WAV 不符"
        elif existing["phrase_id"] != phrase_id:
            stale_reason = "sidecar phrase_id 与路径不一致"
        elif existing["wav_rel_path"] != wav_rel:
            stale_reason = "sidecar wav_rel_path 与索引路径不一致"
        elif existing["sample_rate"] != info["sample_rate"]:
            stale_reason = "sidecar sample_rate 与 WAV 不符"
        elif abs(existing["duration_sec"] - duration) > 1.0 / info["sample_rate"] + 1e-9:
            stale_reason = "sidecar duration_sec 与 WAV 不符"
        if stale_reason is not None:
            messages = [f"已有 sidecar 与当前 WAV 不一致（{stale_reason}），旧版保留未覆盖"]
            report["migration_diff"] = {
                "phrase_id": phrase_id,
                "reason": "stale_sidecar",
                "detail": stale_reason,
            }
            audit.append(
                _audit_entry(
                    "prepare_rerun_conflict",
                    object_id=phrase_id,
                    phrase_id=phrase_id,
                    wav_rel_path=wav_rel,
                    source_version=dest_hash,
                    wav_window_sec=[0.0, duration],
                    review_method="index_consistency_check",
                    outcome="preserved",
                    remaining_doubts=[stale_reason],
                )
            )
            source_entry = (
                _copy_existing_source_entry(
                    existing_source_entry, phrase_id, wav_rel, existing
                )
                if existing_source_entry is not None
                else _fallback_source_entry(
                    output, dest_wav, wav_rel, phrase_id, existing, "preserved_audio"
                )
            )
            return finish(
                "preserved_stale_sidecar",
                existing,
                source_entry,
                error_messages=messages,
            )

        # 2a. Phrase-level human lock: preserve whole sidecar untouched.
        if existing.get("review_state", "auto_draft") in HUMAN_LOCKED_STATES:
            report["status"] = "preserved_locked"
            report["warnings"] = list(warnings)
            audit.append(
                _audit_entry(
                    "prepare_rerun_preserved",
                    object_id=phrase_id,
                    phrase_id=phrase_id,
                    wav_rel_path=wav_rel,
                    source_version=existing["content_sha256"],
                    wav_window_sec=[0.0, existing["duration_sec"]],
                    review_method="existing_sidecar_preserved",
                    outcome=existing.get("review_state", "auto_draft"),
                    remaining_doubts=["人工锁定状态，自动分析未覆盖"],
                )
            )
            source_entry = (
                _copy_existing_source_entry(
                    existing_source_entry, phrase_id, wav_rel, existing
                )
                if existing_source_entry is not None
                else _fallback_source_entry(
                    output, dest_wav, wav_rel, phrase_id, existing, "preserved_locked"
                )
            )
            return finish("preserved_locked", existing, source_entry)

        # 2b. Recompute automatic draft and merge.
        try:
            fresh, used_alignment = _prepare_resolve_fresh_doc(
                audio,
                rel,
                phrase_id,
                wav_rel,
                dest_hash,
                language,
                transcripts,
                lyrics,
                args,
            )
        except (
            OSError,
            EOFError,
            wave.Error,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
        ) as exc:
            # Existing sidecar stays untouched; report the failure.
            return {
                "report": {
                    **report,
                    "status": "error",
                    "warnings": list(warnings),
                },
                "entry": None,
                "source_entry": None,
                "audit": audit,
                "errors": [str(exc)],
                "failed": True,
            }
        diff, human_loss = _migration_diff(existing, fresh)
        if human_loss:
            report["migration_diff"] = diff
            messages = [
                "稳定 ID / 引用变化会影响人工或已确认对象，旧版 sidecar 保留并返回迁移差异"
            ]
            audit.append(
                _audit_entry(
                    "prepare_rerun_conflict",
                    object_id=phrase_id,
                    phrase_id=phrase_id,
                    wav_rel_path=wav_rel,
                    source_version=existing["content_sha256"],
                    wav_window_sec=[0.0, existing["duration_sec"]],
                    review_method="stable_id_merge",
                    outcome="preserved",
                    changes=[{"field": "migration_diff", "after": diff}],
                    remaining_doubts=["需人工迁移后重新生成"],
                )
            )
            source_entry = (
                _copy_existing_source_entry(
                    existing_source_entry, phrase_id, wav_rel, existing
                )
                if existing_source_entry is not None
                else _fallback_source_entry(
                    output, dest_wav, wav_rel, phrase_id, existing, "preserved_audio"
                )
            )
            return finish(
                "preserved_id_migration",
                existing,
                source_entry,
                error_messages=messages,
            )

        merged = _merge_auto_draft(existing, fresh)
        validate_marks(merged)
        any_missing_ids = any(
            diff[key]
            for key in (
                "missing_phone_ids",
                "missing_syllable_ids",
                "missing_transition_ids",
            )
        )
        report_extra = {}
        if any_missing_ids:
            archived = _archive_old_marks(output, phrase_id, existing)
            report_extra["archived_old_version"] = archived
            report["migration_diff"] = diff
        if merged == existing:
            status = "preserved"
            final_marks = existing
            review_method = "existing_sidecar_preserved"
        else:
            atomic_json(dest_marks, merged)
            status = "merged"
            final_marks = merged
            review_method = "merge_auto_draft"
        audit.append(
            _audit_entry(
                "prepare_rerun_" + ("preserved" if status == "preserved" else "merged"),
                object_id=phrase_id,
                phrase_id=phrase_id,
                wav_rel_path=wav_rel,
                source_version=final_marks["content_sha256"],
                wav_window_sec=[0.0, final_marks["duration_sec"]],
                review_method=review_method,
                outcome=final_marks.get("review_state", "auto_draft"),
                remaining_doubts=["自动草稿仍需听审"] if status == "merged" else [],
            )
        )
        source_entry, source_warnings = (
            _build_source_entry(
                output,
                audio,
                rel,
                phrase_id,
                wav_rel,
                final_marks,
                input_sources_entry,
                input_root,
            )
            if input_sources_entry is not None or existing_source_entry is None
            else (
                _copy_existing_source_entry(
                    existing_source_entry, phrase_id, wav_rel, final_marks
                ),
                [],
            )
        )
        warnings.extend(source_warnings)
        return finish(
            status,
            final_marks,
            source_entry,
            report_extra=report_extra,
        )

    # 3. No existing sidecar: create a fresh v1 draft.
    try:
        fresh, used_alignment = _prepare_resolve_fresh_doc(
            audio,
            rel,
            phrase_id,
            wav_rel,
            src_hash,
            language,
            transcripts,
            lyrics,
            args,
        )
    except (
        OSError,
        EOFError,
        wave.Error,
        ValueError,
        TypeError,
        IndexError,
        KeyError,
    ) as exc:
        return {
            "report": {**report, "status": "error", "warnings": list(warnings)},
            "entry": None,
            "source_entry": None,
            "audit": audit,
            "errors": [str(exc)],
            "failed": True,
        }
    source_entry, source_warnings = _build_source_entry(
        output,
        audio,
        rel,
        phrase_id,
        wav_rel,
        fresh,
        input_sources_entry,
        input_root,
    )
    warnings.extend(source_warnings)
    if not dest_exists:
        _atomic_copy(audio, dest_wav)
    atomic_json(dest_marks, fresh)
    if not used_alignment:
        warnings.append(AUTO_DRAFT_WARNING)
    audit.append(
        _audit_entry(
            "prepare_auto_draft",
            object_id=phrase_id,
            phrase_id=phrase_id,
            wav_rel_path=wav_rel,
            source_version=fresh["content_sha256"],
            wav_window_sec=[0.0, fresh["duration_sec"]],
            review_method=(
                "external_forced_alignment"
                if used_alignment
                else "automatic_acoustic_bootstrap"
            ),
            outcome="auto_draft",
            remaining_doubts=[
                "未经人工听审；请复核读音、字头、元音落点、稳定区与过渡"
            ],
        )
    )
    if warnings:
        report["warnings"] = list(warnings)
    print(
        f"DRAFT {rel} ({len(fresh['syllables'])} syllables)",
        flush=True,
    )
    return finish("draft", fresh, source_entry)


def prepare(args):
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    if source == output or source in output.parents:
        raise ValueError("输出目录必须位于输入音源目录之外")
    if not source.exists():
        raise ValueError(f"输入不存在：{source}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "review").mkdir(parents=True, exist_ok=True)

    manifest_path = output / "voicebank.json"
    existing_manifest = None
    if manifest_path.exists():
        try:
            existing_manifest = _read_json(manifest_path)
            validate_manifest(existing_manifest)
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"已有 voicebank.json 无效，拒绝覆盖：{exc}") from exc
    existing_entries = {
        entry["phrase_id"]: entry
        for entry in (existing_manifest or {}).get("phrases", [])
    }

    existing_sources_doc = None
    existing_sources = {}
    existing_sources_path = output / "review" / "sources.json"
    if existing_sources_path.exists():
        try:
            candidate = _read_json(existing_sources_path)
            if isinstance(candidate, dict):
                existing_sources_doc = candidate
                for entry in candidate.get("phrases", []):
                    if isinstance(entry, dict) and isinstance(
                        entry.get("phrase_id"), str
                    ):
                        existing_sources[entry["phrase_id"]] = entry
        except (OSError, ValueError, TypeError):
            existing_sources_doc = None

    input_is_dir = source.is_dir()
    input_root = source if input_is_dir else source.parent
    input_sources_by_rel = {}
    input_sources_by_name = {}
    input_sources_by_id = {}
    if input_is_dir:
        input_sources_path = source / "review" / "sources.json"
        if input_sources_path.exists():
            try:
                input_sources_doc = _read_json(input_sources_path)
            except (OSError, ValueError, TypeError):
                input_sources_doc = {}
            for entry in input_sources_doc.get("phrases", []):
                if not isinstance(entry, dict):
                    continue
                phrase_id = entry.get("phrase_id")
                if isinstance(phrase_id, str):
                    input_sources_by_id[phrase_id] = entry
                rel = entry.get("wav_rel_path")
                if isinstance(rel, str):
                    normalized = rel.replace("\\", "/")
                    input_sources_by_rel[normalized] = entry
                    input_sources_by_name[Path(normalized).name] = entry

    transcripts = {}
    lyrics = {}
    if input_is_dir:
        for filename, target in (
            ("transcripts.json", transcripts),
            ("lyrics.json", lyrics),
        ):
            path = source / filename
            if path.exists():
                target.update(_normalize_mapping(_read_json(path)))
    if getattr(args, "transcripts", None):
        transcripts.update(_normalize_mapping(_read_json(Path(args.transcripts))))
    if getattr(args, "lyrics", None):
        lyrics.update(_normalize_mapping(_read_json(Path(args.lyrics))))

    name_arg = getattr(args, "name", None)
    existing_name = (existing_manifest or {}).get("name")
    name = name_arg if name_arg is not None else (existing_name or "Voicebank")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name 不能为空")
    language_arg = getattr(args, "language", None)
    if language_arg:
        language = language_arg
    elif existing_manifest is not None:
        language = existing_manifest.get("default_language", "ja")
    else:
        language = "ja"
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language 不能为空")
    library_id_arg = getattr(args, "library_id", None)
    if library_id_arg:
        library_id = library_id_arg
    elif existing_manifest is not None:
        library_id = existing_manifest.get("library_id")
    else:
        library_id = None
    if not library_id:
        library_id = _default_library_id(name)
    if not isinstance(library_id, str) or not library_id.strip():
        raise ValueError("library_id 不能为空")
    singer_arg = getattr(args, "singer", None)
    singer = (
        singer_arg
        if singer_arg is not None
        else (existing_manifest or {}).get("singer")
    )
    if singer is not None and not isinstance(singer, str):
        raise ValueError("singer 必须是字符串或 null")
    aligner_arg = getattr(args, "aligner_revision", None)
    aligner_revision = (
        aligner_arg
        if aligner_arg is not None
        else (existing_manifest or {}).get("aligner_revision")
    )
    if aligner_revision is not None and not isinstance(aligner_revision, str):
        raise ValueError("aligner_revision 必须是字符串或 null")

    errors = []
    report_files = []
    final_entries = {}
    final_sources = {}
    audit_entries = []

    if input_is_dir:
        files = [
            path
            for path in sorted(
                source.rglob("*"),
                key=lambda p: p.relative_to(source).as_posix(),
            )
            if path.is_file()
            and path.suffix.lower() == ".wav"
            and not any(
                part.lower() == "review"
                for part in path.relative_to(source).parts[:-1]
            )
        ]
    else:
        if not source.is_file():
            raise ValueError(f"输入不是 WAV 文件：{source}")
        files = [source]

    plan_items = []
    used_ids = set()
    for audio in files:
        rel = audio.name if not input_is_dir else audio.relative_to(source).as_posix()
        matched = (
            input_sources_by_rel.get(rel)
            or input_sources_by_name.get(Path(rel).name)
            or None
        )
        explicit_id = matched.get("phrase_id") if matched else None
        if explicit_id:
            phrase_id = str(explicit_id)
            if not PHRASE_ID_RE.match(phrase_id):
                errors.append(
                    {
                        "file": rel,
                        "phrase_id": phrase_id,
                        "error": "无效 phrase_id",
                    }
                )
                continue
            if phrase_id in used_ids:
                errors.append(
                    {
                        "file": rel,
                        "phrase_id": phrase_id,
                        "error": "phrase_id 重复",
                    }
                )
                continue
        else:
            base_id = _sanitize_phrase_id(Path(rel).stem)
            phrase_id = base_id
            suffix = 2
            while phrase_id in used_ids:
                phrase_id = f"{base_id}-{suffix}"
                suffix += 1
        used_ids.add(phrase_id)
        plan_items.append((audio, rel, phrase_id, matched))

    for audio, rel, phrase_id, input_sources_entry in plan_items:
        try:
            result = _prepare_one_phrase(
                args=args,
                output=output,
                audio=audio,
                rel=rel,
                phrase_id=phrase_id,
                input_sources_entry=input_sources_entry,
                input_root=input_root,
                existing_entry=existing_entries.get(phrase_id),
                existing_source_entry=existing_sources.get(phrase_id),
                transcripts=transcripts,
                lyrics=lyrics,
                language=language,
            )
        except (
            OSError,
            EOFError,
            wave.Error,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
        ) as exc:
            errors.append({"file": rel, "phrase_id": phrase_id, "error": str(exc)})
            report_files.append(
                {
                    "file": rel,
                    "phrase_id": phrase_id,
                    "status": "error",
                    "error": str(exc),
                }
            )
            print(f"ERROR {rel}: {exc}", file=sys.stderr, flush=True)
            continue
        report_files.append(result["report"])
        audit_entries.extend(result["audit"])
        if result.get("errors"):
            for message in result["errors"]:
                errors.append(
                    {"file": rel, "phrase_id": phrase_id, "error": message}
                )
                print(f"ERROR {rel}: {message}", file=sys.stderr, flush=True)
        if result.get("entry") is not None:
            final_entries[phrase_id] = result["entry"]
            if result.get("source_entry") is not None:
                final_sources[phrase_id] = result["source_entry"]

    # Preserve existing index entries whose phrases were not part of this input,
    # as long as their files still validate.
    for entry in (existing_manifest or {}).get("phrases", []):
        phrase_id = entry.get("phrase_id")
        if not isinstance(phrase_id, str) or phrase_id in final_entries:
            continue
        try:
            wav_path = _resolve_asset(output, entry["wav_rel_path"])
            marks_path = _resolve_asset(output, entry["marks_rel_path"])
            if not wav_path.is_file() or not marks_path.is_file():
                raise ValueError("WAV 或 marks 文件缺失")
            marks = _read_json(marks_path)
            validate_marks(marks)
            actual_hash = _sha256_file(wav_path)
            info = _wav_info(wav_path)
            duration = info["frames"] / info["sample_rate"]
            if actual_hash != entry["content_sha256"]:
                raise ValueError("WAV 哈希与索引不一致")
            if marks["content_sha256"] != entry["content_sha256"]:
                raise ValueError("marks 哈希与索引不一致")
            if marks["phrase_id"] != phrase_id:
                raise ValueError("marks phrase_id 不一致")
            if marks["wav_rel_path"] != entry["wav_rel_path"]:
                raise ValueError("marks wav_rel_path 不一致")
            if abs(entry["duration_sec"] - duration) > 1.0 / info["sample_rate"] + 1e-9:
                raise ValueError("duration 与 WAV 不一致")
            final_entries[phrase_id] = entry
            source_entry = existing_sources.get(phrase_id)
            if source_entry is None:
                source_entry = _fallback_source_entry(
                    output, wav_path, entry["wav_rel_path"], phrase_id, marks, "preserved_existing"
                )
            else:
                source_entry = _copy_existing_source_entry(
                    source_entry, phrase_id, entry["wav_rel_path"], marks
                )
            final_sources[phrase_id] = source_entry
            report_files.append(
                {
                    "file": entry["wav_rel_path"],
                    "phrase_id": phrase_id,
                    "status": "preserved_existing",
                }
            )
            audit_entries.append(
                _audit_entry(
                    "prepare_preserved_existing",
                    object_id=phrase_id,
                    phrase_id=phrase_id,
                    wav_rel_path=entry["wav_rel_path"],
                    source_version=entry["content_sha256"],
                    wav_window_sec=[0.0, duration],
                    review_method="existing_index_entry_preserved",
                    outcome=entry.get("review_state", "auto_draft"),
                )
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(
                {
                    "file": entry.get("marks_rel_path"),
                    "phrase_id": phrase_id,
                    "error": f"旧索引条目无法保留：{exc}",
                }
            )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "library_id": library_id,
        "name": name,
    }
    if singer is not None:
        manifest["singer"] = singer
    manifest["default_language"] = language
    if aligner_revision is not None:
        manifest["aligner_revision"] = aligner_revision
    manifest["phrases"] = [
        final_entries[phrase_id] for phrase_id in sorted(final_entries)
    ]
    validate_manifest(manifest)
    if existing_manifest != manifest or not manifest_path.exists():
        atomic_json(manifest_path, manifest)

    phrases_sources = []
    recordings = {}
    for phrase_id in sorted(final_entries):
        entry = final_entries[phrase_id]
        source_entry = final_sources.get(phrase_id)
        if source_entry is None or not isinstance(source_entry, dict):
            wav_path = output / entry["wav_rel_path"]
            marks = _read_json(output / entry["marks_rel_path"])
            source_entry = _fallback_source_entry(
                output, wav_path, entry["wav_rel_path"], phrase_id, marks, "unknown"
            )
        source_entry = copy.deepcopy(source_entry)
        source_entry["phrase_id"] = phrase_id
        source_entry["wav_rel_path"] = entry["wav_rel_path"]
        source_entry["content_sha256"] = entry["content_sha256"]
        source_entry["review_state"] = entry.get("review_state", "auto_draft")
        phrases_sources.append(source_entry)
        orig_sha = source_entry.get("original_sha256")
        if orig_sha:
            key = (orig_sha, source_entry.get("source_rel_path"))
            if key not in recordings:
                recording = {
                    "source_id": _source_id(orig_sha),
                    "sha256": orig_sha,
                    "sample_rate": source_entry.get("original_sample_rate"),
                    "channels": source_entry.get("channels"),
                }
                if source_entry.get("source_rel_path"):
                    recording["source_rel_path"] = source_entry["source_rel_path"]
                if source_entry.get("original_frames") is not None:
                    recording["frames"] = source_entry["original_frames"]
                recordings[key] = recording
    sources_doc = {
        "schema_version": SCHEMA_VERSION,
        "library_id": library_id,
        "recordings": sorted(
            recordings.values(),
            key=lambda rec: (rec.get("source_rel_path", ""), rec["sha256"]),
        ),
        "phrases": phrases_sources,
    }
    if existing_sources_doc != sources_doc or not existing_sources_path.exists():
        atomic_json(existing_sources_path, sources_doc)

    report_doc = {
        "schema_version": SCHEMA_VERSION,
        "library_id": library_id,
        "name": name,
        "default_language": language,
        "files": report_files,
        "errors": errors,
    }
    atomic_json(output / "review" / "preparation-report.json", report_doc)
    _append_audit(output, audit_entries)
    print(f"{len(report_files)} phrases; {len(errors)} errors")
    return 1 if errors else 0


# ---------------------------------------------------------------------------
# split subcommand
# ---------------------------------------------------------------------------


def _detect_split_candidates(samples, sr, frames, args):
    step, rms, _, _ = features(samples, sr)
    threshold = max(float(rms.max()) * 10 ** (args.threshold_db / 20), 0.0002)
    silent = rms < threshold
    spans = []
    begin = None
    for i, quiet in enumerate(np.r_[silent, False]):
        if quiet and begin is None:
            begin = i
        elif not quiet and begin is not None:
            if (i - begin) * step >= args.min_pause:
                spans.append((begin, i))
            begin = None
    duration = frames / sr
    cuts = [0]
    for a, b in spans:
        start_t, end_t = a * step, b * step
        if start_t > args.min_phrase and end_t < duration - args.min_phrase:
            midpoint = (start_t + end_t) / 2
            sample = int(round(midpoint * sr))
            if 0 < sample < frames:
                cuts.append(sample)
    cuts.append(frames)
    cuts = sorted(set(cuts))
    proposals = []
    for a, b in itertools.pairwise(cuts):
        if (b - a) / sr < args.min_phrase and proposals:
            proposals[-1]["end_sample"] = b
            proposals[-1]["end"] = round(b / sr, 6)
        else:
            proposals.append(
                {
                    "phrase_id": f"line{len(proposals) + 1:02d}",
                    "start": round(a / sr, 6),
                    "end": round(b / sr, 6),
                    "start_sample": a,
                    "end_sample": b,
                    "text": "",
                    "lyric": "",
                }
            )
    return proposals


def _resolve_plan_range(entry, info, index):
    sr = info["sample_rate"]
    frames = info["frames"]
    if "start" in entry or "end" in entry:
        if "start" not in entry or "end" not in entry:
            raise ValueError(f"第 {index + 1} 句缺少 start 或 end")
        start, end = entry["start"], entry["end"]
        if not (_is_number(start) and _is_number(end)):
            raise ValueError(f"第 {index + 1} 句边界必须是数值")
        start = float(start)
        end = float(end)
        if start < 0 or end <= start or end > frames / sr + 1e-6:
            raise ValueError(f"第 {index + 1} 句边界无效")
        # Preserve an explicitly recorded sample range when the edited seconds
        # still round-trip to it; otherwise seconds are authoritative.
        if "start_sample" in entry and "end_sample" in entry:
            provided_start = entry["start_sample"]
            provided_end = entry["end_sample"]
            if (
                _is_int(provided_start)
                and _is_int(provided_end)
                and 0 <= provided_start < provided_end <= frames
                and abs(start - provided_start / sr) <= 0.5 / sr + 1e-6
                and abs(end - provided_end / sr) <= 0.5 / sr + 1e-6
            ):
                return provided_start, provided_end
        start_sample = int(round(start * sr))
        end_sample = int(round(end * sr))
        start_sample = max(0, min(start_sample, frames))
        end_sample = max(0, min(end_sample, frames))
        if not (0 <= start_sample < end_sample <= frames):
            raise ValueError(f"第 {index + 1} 句采样范围无效")
        return start_sample, end_sample
    if "start_sample" not in entry or "end_sample" not in entry:
        raise ValueError(f"第 {index + 1} 句缺少边界")
    start_sample, end_sample = entry["start_sample"], entry["end_sample"]
    if not (_is_int(start_sample) and _is_int(end_sample)):
        raise ValueError(f"第 {index + 1} 句采样范围必须是整数")
    if not (0 <= start_sample < end_sample <= frames):
        raise ValueError(f"第 {index + 1} 句边界无效")
    return start_sample, end_sample


def _split_plan_entries(plan, input_path, info):
    if not isinstance(plan, list) or not plan:
        raise ValueError("断句计划必须是非空数组")
    normalized = []
    seen_ids = set()
    targets = set()
    for index, entry in enumerate(plan):
        if not isinstance(entry, dict):
            raise ValueError(f"第 {index + 1} 句必须是对象")
        phrase_id = entry.get("phrase_id")
        if phrase_id is None:
            phrase_id = f"line{index + 1:02d}"
        if not isinstance(phrase_id, str) or not PHRASE_ID_RE.match(phrase_id):
            raise ValueError(f"第 {index + 1} 句 phrase_id 无效")
        if phrase_id in seen_ids:
            raise ValueError(f"phrase_id 重复：{phrase_id}")
        seen_ids.add(phrase_id)
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"第 {index + 1} 句缺少歌词/罗马字 text")
        lyric = entry.get("lyric")
        if lyric is not None and not isinstance(lyric, str):
            raise ValueError(f"第 {index + 1} 句 lyric 必须是字符串或 null")
        if isinstance(lyric, str) and not lyric.strip():
            lyric = None
        start_sample, end_sample = _resolve_plan_range(entry, info, index)
        wav_rel_path = f"phrases/{phrase_id}.wav"
        if wav_rel_path in targets:
            raise ValueError(f"重复输出路径：{wav_rel_path}")
        targets.add(wav_rel_path)
        normalized.append(
            {
                "phrase_id": phrase_id,
                "reading": text.strip(),
                "lyric": lyric,
                "start_sample": start_sample,
                "end_sample": end_sample,
                "wav_rel_path": wav_rel_path,
            }
        )
    return normalized


def split(args):
    """Propose long natural pauses; export only after explicit transcript assignment."""
    input_path = Path(args.input).resolve()
    output = Path(args.output).resolve()
    if not input_path.is_file():
        raise ValueError(f"输入 WAV 不存在：{input_path}")
    if input_path == output:
        raise ValueError("输出路径不能与输入文件相同")
    info = _wav_info(input_path)
    sr = info["sample_rate"]
    duration = info["frames"] / sr

    if not args.plan:
        plan_path = output / "phrases.json"
        if plan_path.exists():
            raise ValueError(
                "phrases.json 已存在；请编辑并使用 --plan 导出，或选择新输出目录"
            )
        samples, _ = read_wav(input_path)
        proposals = _detect_split_candidates(samples, sr, info["frames"], args)
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(plan_path, proposals)
        print(
            f"已生成 {len(proposals)} 个候选句段：{plan_path}；填写 text 并确认 start/end 后使用 --plan 导出"
        )
        return 0

    plan = _read_json(Path(args.plan))
    normalized = _split_plan_entries(plan, input_path, info)
    for item in normalized:
        target = output / item["wav_rel_path"]
        if target.exists():
            raise ValueError(f"拒绝覆盖已有句子：{item['wav_rel_path']}")
        marks_target = output / "phrases" / f"{item['phrase_id']}.marks.json"
        if marks_target.exists():
            raise ValueError(f"拒绝覆盖已有句子标记：{marks_target.name}")

    output.mkdir(parents=True, exist_ok=True)
    source_rel, source_sha = _copy_source_to_review(
        output, input_path, [input_path.name]
    )
    temp_files = []
    try:
        with wave.open(str(input_path), "rb") as reader:
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            rate = reader.getframerate()
            for item in normalized:
                start_sample = item["start_sample"]
                end_sample = item["end_sample"]
                frame_count = end_sample - start_sample
                target = output / item["wav_rel_path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".tmp")
                reader.setpos(start_sample)
                data = reader.readframes(frame_count)
                expected_bytes = frame_count * channels * width
                if len(data) != expected_bytes:
                    raise ValueError(
                        f"读取 {item['phrase_id']} 采样范围失败：{len(data)} != {expected_bytes}"
                    )
                with wave.open(str(tmp), "wb") as writer:
                    writer.setparams(
                        (channels, width, rate, frame_count, "NONE", "not compressed")
                    )
                    writer.writeframes(data)
                temp_files.append((tmp, target))
        for tmp, target in temp_files:
            os.replace(tmp, target)
    except Exception:
        for tmp, _ in temp_files:
            if tmp.exists():
                tmp.unlink()
        raise
    temp_files = []

    transcripts = {
        item["wav_rel_path"]: item["reading"] for item in normalized
    }
    lyrics = {
        item["wav_rel_path"]: item["lyric"]
        for item in normalized
        if item.get("lyric") is not None
    }
    atomic_json(output / "transcripts.json", transcripts)
    atomic_json(output / "lyrics.json", lyrics)
    atomic_json(output / "review" / "split-plan.json", plan)

    phrases_sources = []
    audit_entries = []
    for item in normalized:
        wav_path = output / item["wav_rel_path"]
        content_sha = _sha256_file(wav_path)
        frame_count = item["end_sample"] - item["start_sample"]
        phrase_duration = frame_count / sr
        entry = {
            "phrase_id": item["phrase_id"],
            "wav_rel_path": item["wav_rel_path"],
            "content_sha256": content_sha,
            "source_id": _source_id(source_sha),
            "original_sha256": source_sha,
            "original_sample_rate": info["sample_rate"],
            "channels": info["channels"],
            "start_sample": item["start_sample"],
            "end_sample": item["end_sample"],
            "half_open": True,
            "cut_method": "split_plan",
            "review_state": "auto_draft",
            "original_frames": info["frames"],
            "source_rel_path": source_rel,
        }
        phrases_sources.append(entry)
        audit_entries.append(
            _audit_entry(
                "split_export",
                object_id=item["phrase_id"],
                phrase_id=item["phrase_id"],
                wav_rel_path=item["wav_rel_path"],
                source_version=source_sha,
                wav_window_sec=[0.0, phrase_duration],
                review_method="human_confirmed_split_plan",
                outcome="auto_draft",
                changes=[
                    {
                        "field": "cut",
                        "after": {
                            "start_sample": item["start_sample"],
                            "end_sample": item["end_sample"],
                            "half_open": True,
                        },
                    }
                ],
                remaining_doubts=["歌词/读音已由计划确认；标记尚未生成与听审"],
                source_window_sec=[
                    item["start_sample"] / sr,
                    item["end_sample"] / sr,
                ],
                source_sample_range={
                    "start_sample": item["start_sample"],
                    "end_sample": item["end_sample"],
                    "half_open": True,
                },
            )
        )
    recordings = [
        {
            "source_id": _source_id(source_sha),
            "sha256": source_sha,
            "sample_rate": info["sample_rate"],
            "channels": info["channels"],
            "frames": info["frames"],
            "source_rel_path": source_rel,
        }
    ]
    atomic_json(
        output / "review" / "sources.json",
        {
            "schema_version": SCHEMA_VERSION,
            "recordings": recordings,
            "phrases": phrases_sources,
        },
    )
    _append_audit(output, audit_entries)
    print(f"已导出 {len(normalized)} 句：{output / 'phrases'}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="HiFiShifter 独立音源制备工具（v1 库）")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "prepare", help="逐句自动打标并发布 v1 音源库；默认从文件名移除头尾 x 得到罗马字"
    )
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--name", default=None)
    p.add_argument("--library-id", dest="library_id", default=None)
    p.add_argument(
        "--language",
        "--default-language",
        dest="language",
        default=None,
        help="库默认语言/句语言，默认 ja",
    )
    p.add_argument("--singer", default=None)
    p.add_argument("--aligner-revision", dest="aligner_revision", default=None)
    p.add_argument(
        "--transcripts",
        type=Path,
        help="相对 WAV 路径 -> 罗马字歌词 JSON；值可为字符串或 {reading, lyric}",
    )
    p.add_argument(
        "--lyrics",
        type=Path,
        help="可选：相对 WAV 路径 -> 显示歌词 JSON（与读音文本分开）",
    )
    p.add_argument(
        "--alignment-dir",
        type=Path,
        help="外部强制对齐输出目录：同名 .phones.json 数组，含 label/start/end（句内秒）",
    )
    p = sub.add_parser(
        "split", help="自然停顿候选 -> 人工确认歌词/边界 -> 导出逐句 WAV 与来源记录"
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
