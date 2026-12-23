"""Run MakeDiffSinger's Python API in the same job as HiFiShifter voicebank preparation."""
import argparse
import hashlib
import json
from pathlib import Path


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def split_recording(args):
    from makediffsinger.slicing import plan_slices, replay_slices

    source = args.audio.resolve(strict=True)
    plan = plan_slices(source, recording_id="line01", keep_whole=args.one_phrase)
    if not plan.slices:
        raise ValueError("No phrases found. Check the source and slice settings.")
    args.job.mkdir(parents=True, exist_ok=False)
    plan.write(args.job / "slices.json")
    replay_slices(plan, args.job / "01-clips")
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(args.job / "sources.json", [
        dict(phrase_id=item.id, source_sha256=digest, source_sample_rate=plan.source["sample_rate"],
             source_channels=plan.source["channels"],
             start_sample=item.start_sample, end_sample=item.end_sample)
        for item in plan.slices
    ])
    if args.lyrics:
        text = args.lyrics.read_text(encoding="utf-8-sig")
        (args.job / "lyrics.txt").write_text(text, encoding="utf-8")
    print(f"Prepared {len(plan.slices)} phrases. Listen and pair each WAV with its sung text.")


def align(args):
    from makediffsinger.api import Pipeline, discover_pairs, save_result
    from makediffsinger.config import Resources, Runtime
    from makediffsinger.lyric_handoff import alignment_inputs

    clips = args.job / "01-clips"
    samples = alignment_inputs(discover_pairs(clips, language=args.language), args.job)
    if not samples:
        raise ValueError("No clips found")
    output = args.job / "03-annotations"
    if output.exists():
        raise FileExistsError("Existing annotations detected. Use scoped reannotation or a new job.")
    with Pipeline(Resources.read(args.resources), Runtime(device=args.device)) as session:
        result = session.align(samples)
        save_result(result, output)
    # Keep unresolved clips in the queue so a failed alignment cannot hide a phrase.
    rows = []
    for outcome in result.outcomes:
        annotation = outcome.annotation
        tiers = annotation.tiers if annotation and outcome.ok else {}
        rows.append(dict(
            phrase_id=outcome.sample.key,
            alignment=outcome.status,
            issues=[issue.message for issue in outcome.issues],
            tiers={name: [[seg.start, seg.end, seg.label] for seg in intervals]
                   for name, intervals in tiers.items()},
            breath_review=[
                dict(start_sec=seg.start, end_sec=seg.end, label=seg.label, listening="pending")
                for seg in tiers.get("phones", ())
                if str(seg.label).strip().upper() in {"SP", "AP"}
            ],
            listening="pending",
        ))
    write_json(args.job / "review_queue.json", rows)
    print(f"Queued {len(rows)} phrases for model listening, {len(result.problems)} alignment problems.")
    if result.problems:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prepare = commands.add_parser("split")
    prepare.add_argument("audio", type=Path, help="Prepared mono recording")
    prepare.add_argument("job", type=Path, help="New working directory")
    prepare.add_argument("--lyrics", type=Path, help="Optional full lyrics in UTF-8")
    prepare.add_argument("--one-phrase", action="store_true", help="Keep a single phrase intact")
    prepare.set_defaults(run=split_recording)
    annotate = commands.add_parser("align")
    annotate.add_argument("job", type=Path)
    annotate.add_argument("--language", required=True)
    annotate.add_argument("--resources", type=Path, required=True)
    annotate.add_argument("--device")
    annotate.set_defaults(run=align)
    args = parser.parse_args()
    args.job = args.job.resolve()
    try:
        args.run(args)
    except ModuleNotFoundError as exc:
        if exc.name == "makediffsinger" or exc.name.startswith("makediffsinger."):
            parser.error(
                "请在当前 Python 环境安装 MakeDiffSinger 的 agentic 分支。"
                "下载 https://github.com/openvpi/MakeDiffSinger/tree/agentic "
                "并按voicebank-production/workflow.md 检查子模块和模型。"
            )
        parser.error(f"当前环境缺少依赖 {exc.name}，请按voicebank-production/workflow.md 配置相应组件。")
    except FileNotFoundError as exc:
        if exc.filename and Path(exc.filename).name == "slicer2.py":
            parser.error(
                "缺少 GAME 切句器。请按voicebank-production/workflow.md 补齐 MakeDiffSinger 的固定子模块。"
                " https://github.com/openvpi/MakeDiffSinger/tree/agentic"
            )
        raise


if __name__ == "__main__":
    main()
