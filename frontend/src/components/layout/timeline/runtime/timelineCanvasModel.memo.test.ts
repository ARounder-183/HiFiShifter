/**
 * 细节层复用表：**一次指针事件内每条 clip 至多重建一次**（I-S4）。
 *
 * 【要钉死什么】Slip 期间每一帧都会重跑整份模型。没有复用表时，**每一条可见的**
 * MIDI clip 都要重算折线与音符几何 —— 多选 20 条 Slip 时，单帧重建次数是
 * 「可见条数」而不是 20。判据用**对象引用**：命中复用表时返回的是上一次那份数组
 * （`toBe`），重算时一定是新对象。
 */
import { beforeEach, describe, expect, it } from "vitest";

import {
    buildSparseClipRenderModel,
    clearClipDetailMemo,
    clipDetailMemoSize,
} from "./timelineCanvasModel.js";
import { createTimelineAxis } from "../../renderKernel/timelineAxis.js";
import { resetMidiClipFactsForTests } from "../../../../features/midiEditor/clipFacts.js";
import { resetMidiClipPreviewCacheForTests } from "../../../../features/midiEditor/clipPreview.js";

function midiClip(id: string, startSec: number, sourceStartSec = 0) {
    return {
        id,
        trackId: "track",
        name: id,
        startSec,
        lengthSec: 8,
        gain: 1,
        playbackRate: 1,
        muted: false,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 1,
        fadeOutShape: 1,
        fadeInDir: 0,
        fadeOutDir: 0,
        sourceStartSec,
        sourceEndSec: 8,
        loopEnabled: false,
        reversed: false,
        midiContentKind: "midi_take" as const,
        midiTakeLengthSec: 8,
        midiTakeNoteCount: 4,
        midiTakeContentHash: "hash-" + id,
        midiTakeNoteData: [
            { startSec: 0, endSec: 1, note: 60 },
            { startSec: 1, endSec: 2, note: 62 },
            { startSec: 2, endSec: 3, note: 64 },
            { startSec: 3, endSec: 4, note: 65 },
        ],
    };
}

function pitchReferenceClip(id: string, startSec: number) {
    return {
        ...midiClip(id, startSec),
        midiContentKind: "pitch_reference" as const,
        midiTakeNoteData: undefined,
        midiTakeNoteCount: undefined,
        midiTakeContentHash: undefined,
        midiTakeLengthSec: undefined,
        midiNoteCount: 4,
        midiNoteData: [
            { startSec: 0, endSec: 1, note: 60 },
            { startSec: 1, endSec: 2, note: 62 },
            { startSec: 2, endSec: 3, note: 64 },
            { startSec: 3, endSec: 4, note: 65 },
        ],
    };
}

const axis = createTimelineAxis({ pxPerSec: 40, viewportWidthPx: 1200, dpr: 1 });

function build(clips: ReturnType<typeof midiClip>[], editedClipIds?: ReadonlySet<string>) {
    return buildSparseClipRenderModel({
        visibleTracks: [{ id: "track" }],
        startTrackIndex: 0,
        visibleTrackClipsById: { track: clips as never },
        axis,
        rowHeight: 96,
        selectedClipId: null,
        multiSelectedClipIds: [],
        renamingClipId: null,
        editedClipIds,
    });
}

beforeEach(() => {
    clearClipDetailMemo();
    resetMidiClipFactsForTests();
    resetMidiClipPreviewCacheForTests();
});

describe("buildSparseClipRenderModel · 细节复用", () => {
    it("同一份 clip 对象再建一次模型：细节数组是同一引用（零重建）", () => {
        const clips = [midiClip("a", 0), midiClip("b", 10)];
        const first = build(clips);
        const second = build(clips);
        for (let index = 0; index < first.drawClips.length; index += 1) {
            expect(second.drawClips[index]!.midiNotePreviewPx).toBe(
                first.drawClips[index]!.midiNotePreviewPx,
            );
            expect(second.drawClips[index]!.midiFactsLabel).toBe(
                first.drawClips[index]!.midiFactsLabel,
            );
        }
    });

    it("只有换了对象的那条被重建（多选 Slip 的真实形状）", () => {
        const clips = [midiClip("a", 0), midiClip("b", 10), midiClip("c", 20)];
        const first = build(clips);
        // Slip 只改 b 的源窗口：Immer 只会给 b 换一个新对象。
        const slipped = [clips[0]!, midiClip("b", 10, 0.5), clips[2]!];
        const second = build(slipped);
        const byId = new Map(first.drawClips.map((clip) => [clip.id, clip]));
        const after = new Map(second.drawClips.map((clip) => [clip.id, clip]));
        expect(after.get("a")!.midiNotePreviewPx).toBe(byId.get("a")!.midiNotePreviewPx);
        expect(after.get("c")!.midiNotePreviewPx).toBe(byId.get("c")!.midiNotePreviewPx);
        expect(after.get("b")!.midiNotePreviewPx).not.toBe(byId.get("b")!.midiNotePreviewPx);
    });

    it("editedClipIds 强制重算，哪怕对象引用没变", () => {
        // 音高参考片段的折线每次重算都会产出新数组（预览几何则有缓存），
        // 因此它是「细节层到底有没有重算」的可观测判据。
        const clips = [pitchReferenceClip("a", 0)];
        const first = build(clips as never);
        expect(first.drawClips[0]!.midiPitchCurvePx).toBeDefined();
        const reused = build(clips as never);
        expect(reused.drawClips[0]!.midiPitchCurvePx).toBe(first.drawClips[0]!.midiPitchCurvePx);
        const forced = build(clips as never, new Set(["a"]));
        expect(forced.drawClips[0]!.midiPitchCurvePx).not.toBe(
            first.drawClips[0]!.midiPitchCurvePx,
        );
    });

    it("缩放变化让所有条目失效（几何键进复用表）", () => {
        const clips = [midiClip("a", 0)];
        const first = build(clips);
        const zoomed = buildSparseClipRenderModel({
            visibleTracks: [{ id: "track" }],
            startTrackIndex: 0,
            visibleTrackClipsById: { track: clips as never },
            axis: createTimelineAxis({ pxPerSec: 80, viewportWidthPx: 1200, dpr: 1 }),
            rowHeight: 96,
            selectedClipId: null,
            multiSelectedClipIds: [],
            renamingClipId: null,
        });
        expect(zoomed.drawClips[0]!.midiNotePreviewPx).not.toBe(
            first.drawClips[0]!.midiNotePreviewPx,
        );
    });

    it("片段被删掉之后复用表同步收缩（不留死条目）", () => {
        build([midiClip("a", 0), midiClip("b", 10)]);
        expect(clipDetailMemoSize()).toBe(2);
        build([midiClip("a", 0)]);
        expect(clipDetailMemoSize()).toBe(1);
    });
});
