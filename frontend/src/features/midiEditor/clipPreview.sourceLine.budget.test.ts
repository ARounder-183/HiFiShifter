/**
 * 钢琴卷帘的**派生参考线**必须有界（D-01 的回归钉）。
 *
 * 【要钉死什么】`buildMidiSourceLine` 是上一轮**漏掉**的那个调用点：它调
 * `buildMidiNoteOccurrences` 时不传 `maxIterations`，而那个参数的缺省值当时是
 * `Infinity`。于是"退化周期 ⇒ 无界平铺"这条路径在参数编辑器里原封不动地活着 ——
 * 而崩溃现场恰好开着参数编辑器。
 *
 * 这个用例在修复前会跑不完（5.7e10 轮），修复后必须毫秒级返回。
 */
import { describe, expect, it } from "vitest";

import { buildMidiSourceLine, MAX_SCAN_OCCURRENCES, type MidiClipPreviewClip } from "./clipPreview";
import { DEFAULT_MIDI_PITCH_SOURCE } from "./pitchSource";
import type { BakedNoteLike } from "./pitchRow";

const CLIP_LENGTH = 115.211;

const notes: BakedNoteLike[] = [
    { startSec: 0, endSec: 4, note: 60, velocity: 100, channel: 0, muted: false },
    { startSec: 4, endSec: 8, note: 64, velocity: 100, channel: 0, muted: false },
];

function clip(overrides: Partial<MidiClipPreviewClip> = {}): MidiClipPreviewClip {
    return {
        id: "clip-source-line",
        startSec: 0,
        lengthSec: CLIP_LENGTH,
        playbackRate: 1,
        reversed: false,
        loopEnabled: true,
        sourceStartSec: 0,
        sourceEndSec: CLIP_LENGTH,
        // 2 ns：`resolveLoopCycleDescriptor` 允许的最小合法周期（下限 > 1e-9）。
        loopPeriodSec: 2e-9,
        sourcePath: undefined,
        durationSec: undefined,
        durationFrames: undefined,
        sourceSampleRate: undefined,
        midiTakeLengthSec: CLIP_LENGTH,
        midiTakeContentHash: "hash-source-line",
        midiTakeNoteCount: notes.length,
        ...overrides,
    };
}

const request = {
    notes,
    options: DEFAULT_MIDI_PITCH_SOURCE,
    pxPerSec: 20,
    valueCenter: 60,
    valueSpan: 24,
    heightPx: 200,
};

describe("buildMidiSourceLine · 迭代预算", () => {
    it("★ 退化周期下有界且快速返回（修复前跑不完）", () => {
        const started = performance.now();
        const segments = buildMidiSourceLine({ ...request, clip: clip() });
        const elapsedMs = performance.now() - started;
        // 上限是"桶数"的 2 倍（每桶保留首尾，见 maxOccurrences 的说明）。
        expect(segments.length).toBeLessThanOrEqual(2 * MAX_SCAN_OCCURRENCES);
        expect(elapsedMs).toBeLessThan(2_000);
    });

    it("正常 Loop（0.5 s 周期）仍然覆盖整条片段，不是被预算截断", () => {
        const segments = buildMidiSourceLine({
            ...request,
            clip: clip({ loopPeriodSec: 0.5 }),
        });
        expect(segments.length).toBeGreaterThan(0);
        const last = segments.reduce((max, item) => Math.max(max, item.leftPx), 0);
        expect(last).toBeGreaterThan(CLIP_LENGTH * request.pxPerSec * 0.9);
    });

    it("非 Loop 片段：每枚音符一段，预算不参与", () => {
        const segments = buildMidiSourceLine({
            ...request,
            clip: clip({ loopEnabled: false, loopPeriodSec: null }),
        });
        expect(segments.length).toBe(notes.length);
    });
});
