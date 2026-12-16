/**
 * 参数编辑器的来源参考线（M-15）。
 *
 * 四条用例对应四种"窗口解析抄错了就会错"的形态：基准、拉伸（rate 只改时间）、
 * Loop（重复）、倒放（镜像）。它们读的是 `buildMidiSourceLine` —— 与时间轴
 * 同一条 `derivePitchRow` + 同一份 `resolveMidiClipWindow`。
 */
import { describe, expect, it } from "vitest";

import { buildMidiSourceLine, type MidiClipPreviewClip } from "./clipPreview";

const PX_PER_SEC = 100;
const OPTIONS = { channels: 0xffff, flatten: "highest" as const, fillGaps: false };

function clip(overrides: Partial<MidiClipPreviewClip> = {}): MidiClipPreviewClip {
    return {
        id: "clip",
        startSec: 0,
        lengthSec: 2,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        sourceStartSec: 0,
        sourceEndSec: 2,
        loopPeriodSec: 2,
        sourcePath: null,
        durationSec: 0,
        durationFrames: 0,
        sourceSampleRate: 48000,
        midiTakeLengthSec: 2,
        midiTakeContentHash: "hash",
        midiTakeNoteCount: 1,
        ...overrides,
    } as MidiClipPreviewClip;
}

function note(startSec: number, endSec: number, pitch = 60, channel = 0) {
    return { startSec, endSec, note: pitch, velocity: 100, channel, muted: false };
}

function line(
    overrides: Partial<MidiClipPreviewClip> = {},
    notes = [note(0, 1)],
    extra: { valueSpan?: number } = {},
) {
    return buildMidiSourceLine({
        clip: clip(overrides),
        notes,
        options: OPTIONS,
        pxPerSec: PX_PER_SEC,
        valueCenter: 60,
        valueSpan: extra.valueSpan ?? 24,
        heightPx: 240,
    });
}

describe("buildMidiSourceLine", () => {
    it("基准：一段来源行投影成一段参考线", () => {
        const segments = line();
        expect(segments).toHaveLength(1);
        expect(segments[0]!.leftPx).toBeCloseTo(0, 6);
        expect(segments[0]!.widthPx).toBeCloseTo(PX_PER_SEC, 6);
        expect(segments[0]!.channel).toBe(0);
    });

    it("拉伸 2×：只改时间，线段的像素长度减半", () => {
        const segments = line({ lengthSec: 4, playbackRate: 2, sourceEndSec: 4 });
        expect(segments).toHaveLength(1);
        expect(segments[0]!.widthPx).toBeCloseTo(PX_PER_SEC / 2, 6);
    });

    it("Loop：同一个来源行按周期重复", () => {
        const segments = line({ lengthSec: 8, loopEnabled: true, loopPeriodSec: 2 });
        expect(segments).toHaveLength(4);
        expect(segments.map((segment) => segment.leftPx)).toEqual([0, 200, 400, 600]);
    });

    it("倒放：线段镜像到窗口另一端", () => {
        const segments = line({ lengthSec: 2, reversed: true, sourceEndSec: 2 }, [note(0, 1)]);
        expect(segments).toHaveLength(1);
        expect(segments[0]!.leftPx).toBeCloseTo(PX_PER_SEC, 6);
    });

    it("空来源行：没有线段（不画一条假的零长度线）", () => {
        const segments = buildMidiSourceLine({
            clip: clip(),
            notes: [],
            options: OPTIONS,
            pxPerSec: PX_PER_SEC,
            valueCenter: 60,
            valueSpan: 24,
            heightPx: 240,
        });
        expect(segments).toHaveLength(0);
    });

    it("纵向投影与音符块同一函数：音高行心 = pitchValueToY(note + 0.5)", () => {
        const segments = line({}, [note(0, 1, 66)]);
        // 轴心 60、跨度 24 ⇒ min = 48、每行 10px；66 号音的行心在 (1 − 18.5/24) × 240。
        expect(segments[0]!.centerPx).toBeCloseTo(55, 6);
    });
});
