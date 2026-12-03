import { describe, expect, it } from "vitest";
import { buildMidiClipPreview, type MidiClipPreviewClip } from "./clipPreview";
import { createTimelineAxis } from "../../components/layout/renderKernel/timelineAxis";

const axis = createTimelineAxis({ pxPerSec: 20, viewportWidthPx: 1645 });

function clip(overrides: Partial<MidiClipPreviewClip> = {}): MidiClipPreviewClip {
    return {
        id: "clip-1",
        startSec: 0,
        lengthSec: 82,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        sourceStartSec: 0,
        sourceEndSec: 82,
        loopPeriodSec: null,
        midiTakeLengthSec: 82,
        midiTakeContentHash: "hash-1",
        ...overrides,
    };
}

function denseNotes(count = 1000) {
    return Array.from({ length: count }, (_, index) => ({
        startSec: (index / count) * 82,
        endSec: (index / count) * 82 + 0.08,
        note: 36 + (index % 48),
        velocity: 100,
        channel: index % 16,
    }));
}

describe("buildMidiClipPreview", () => {
    it("1000 音符 / 1645px 走 grid", () => {
        const preview = buildMidiClipPreview({
            clip: clip(),
            notes: denseNotes(),
            widthPx: 1645,
            heightPx: 40,
            axis,
        });
        expect(preview.mode).toBe("grid");
    });

    it("40px 走 profile", () => {
        const preview = buildMidiClipPreview({
            clip: clip(),
            notes: denseNotes(),
            widthPx: 40,
            heightPx: 40,
            axis: createTimelineAxis({ pxPerSec: 20 }),
        });
        expect(preview.mode).toBe("profile");
    });

    it("trim / reverse / loop / sourceStart 使用共享窗口而不是第二份投影", () => {
        const notes = [{ startSec: 10, endSec: 11, note: 60, velocity: 100, channel: 0 }];
        for (const overrides of [
            { sourceStartSec: 10, sourceEndSec: 20, lengthSec: 2 },
            { reversed: true, sourceStartSec: 0, sourceEndSec: 11, lengthSec: 2 },
            {
                loopEnabled: true,
                loopPeriodSec: 8,
                sourceStartSec: 10,
                sourceEndSec: 18,
                lengthSec: 20,
            },
        ]) {
            const preview = buildMidiClipPreview({
                clip: clip(overrides),
                notes,
                widthPx: 400,
                heightPx: 40,
                axis: createTimelineAxis({ pxPerSec: 20 }),
            });
            expect(preview.mode).toBe("blocks");
            if (preview.mode === "blocks") {
                expect(preview.blocks[0]!.leftPx).toBeGreaterThanOrEqual(0);
            }
        }
    });

    it("同一个 clip 对象命中缓存但会因宽度变化失效", () => {
        const c = clip();
        const notes = denseNotes(50);
        const first = buildMidiClipPreview({ clip: c, notes, widthPx: 200, heightPx: 40, axis });
        const same = buildMidiClipPreview({ clip: c, notes, widthPx: 200, heightPx: 40, axis });
        expect(same).toBe(first);
        const wider = buildMidiClipPreview({ clip: c, notes, widthPx: 400, heightPx: 40, axis });
        expect(wider).not.toBe(first);
    });
});
