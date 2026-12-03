/**
 * 渲染模型侧「无源占位」标记的契约。
 *
 * 【为什么在模型层钉住】占位识别沿用 `source_path` 缺失这一既有判据（与后端
 * `retain_display_waveforms` 同源），所以这一层是"哪条 clip 被标成占位"的唯一决定点。
 * 占位只是视觉事实：插件里是等宿主音频，独立 App 里是媒体源缺失 —— 文案由
 * `hostMediaState` 按形态决定。
 */
import { expect, test } from "vitest";

import { buildSparseClipRenderModel } from "./timelineCanvasModel.js";
import { createTimelineAxis } from "../../renderKernel/timelineAxis.js";

type ClipInput = Parameters<
    typeof buildSparseClipRenderModel
>[0]["visibleTrackClipsById"][string][number];

function clip(extra: Partial<ClipInput>): ClipInput {
    return {
        id: "clip",
        trackId: "track",
        name: "clip",
        startSec: 0,
        lengthSec: 1,
        gain: 1,
        playbackRate: 1,
        muted: false,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 0,
        fadeInDir: 0,
        fadeOutShape: 0,
        fadeOutDir: 0,
        ...extra,
    };
}

function flags(clips: ClipInput[]): Array<boolean | undefined> {
    return buildSparseClipRenderModel({
        visibleTracks: [{ id: "track", color: "#ff7a00" }],
        startTrackIndex: 0,
        visibleTrackClipsById: { track: clips },
        axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 1000 }),
        rowHeight: 48,
        selectedClipId: null,
        multiSelectedClipIds: [],
        renamingClipId: null,
    }).drawClips.map((model) => model.audioPlaceholder);
}

test("a clip with a source file is not a placeholder", () => {
    expect(flags([clip({ id: "a", sourcePath: "ara://source" })])).toEqual([false]);
});

test("a clip with neither audio nor notes is marked as an audio placeholder", () => {
    expect(flags([clip({ id: "a" })])).toEqual([true]);
});

/* MIDI / 音高参考片段同样没有 `sourcePath`，但有音符内容可画 —— 不能标成占位。 */
test("a MIDI clip is not a placeholder", () => {
    expect(flags([clip({ id: "a", midiNoteCount: 3 })])).toEqual([false]);
});

/*
 * 【T-S2-5：占位永远画在底层】
 *
 * 画布按数组顺序绘制，后画的盖住先画的。占位是"缺少信息"的表达，它永远不该挡住
 * 已经有内容的东西 —— 哪怕后端又出现一次"同一个 item 两条 clip"，用户看到的也
 * 仍然是那条有波形的。
 */
test("placeholders paint underneath clips that have content", () => {
    const ordered = buildSparseClipRenderModel({
        visibleTracks: [{ id: "track", color: "#ff7a00" }],
        startTrackIndex: 0,
        visibleTrackClipsById: {
            track: [
                clip({ id: "placeholder", startSec: 0 }),
                clip({ id: "real", startSec: 0, sourcePath: "ara://source" }),
            ],
        },
        axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 1000 }),
        rowHeight: 48,
        selectedClipId: null,
        multiSelectedClipIds: [],
        renamingClipId: null,
    }).drawClips.map((model) => model.id);
    expect(ordered).toEqual(["placeholder", "real"]);
});

/* 同一层内的相对顺序承载"后来的在上"，必须原样保留。 */
test("clips with content keep their relative order", () => {
    const ordered = buildSparseClipRenderModel({
        visibleTracks: [{ id: "track", color: "#ff7a00" }],
        startTrackIndex: 0,
        visibleTrackClipsById: {
            track: [
                clip({ id: "first", startSec: 0, sourcePath: "ara://a" }),
                clip({ id: "second", startSec: 0.5, sourcePath: "ara://b" }),
            ],
        },
        axis: createTimelineAxis({ pxPerSec: 100, viewportWidthPx: 1000 }),
        rowHeight: 48,
        selectedClipId: null,
        multiSelectedClipIds: [],
        renamingClipId: null,
    }).drawClips.map((model) => model.id);
    expect(ordered).toEqual(["first", "second"]);
});
