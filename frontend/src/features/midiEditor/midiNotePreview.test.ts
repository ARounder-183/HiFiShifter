/** 预览 LOD：blocks / grid / profile 与几何边界。 */
import { describe, expect, it } from "vitest";

import { MIDI_NOTE_PREVIEW_BLOCKS_MAX_NOTES_PER_PX, planMidiNotePreview } from "./midiNotePreview";
import type { MidiNoteOccurrence } from "../../components/layout/timeline/runtime/midiNoteGeometry";

function occurrence(
    startSec: number,
    endSec: number,
    note: number,
    overrides: Partial<MidiNoteOccurrence> = {},
): MidiNoteOccurrence {
    return {
        startSec,
        endSec,
        note,
        velocity: 100,
        channel: 0,
        muted: false,
        ...overrides,
    };
}

const RANGE = { min: 36, max: 84 };

function denseFixture(count: number, durationSec: number): MidiNoteOccurrence[] {
    return Array.from({ length: count }, (_, index) => {
        const start = (index / count) * durationSec;
        return occurrence(start, start + 0.08, 36 + (index % 48), {
            channel: index % 16,
        });
    });
}

describe("planMidiNotePreview", () => {
    it("稀疏音符 ⇒ blocks，纵向落在 body 内", () => {
        const preview = planMidiNotePreview({
            occurrences: [occurrence(0, 0.5, 60), occurrence(0.6, 1, 64)],
            widthPx: 200,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 100,
        });
        expect(preview.mode).toBe("blocks");
        if (preview.mode !== "blocks") return;
        expect(preview.blocks).toHaveLength(2);
        for (const block of preview.blocks) {
            expect(block.topPx).toBeGreaterThanOrEqual(0);
            expect(block.topPx + block.heightPx).toBeLessThanOrEqual(40);
            expect(block.widthPx).toBeGreaterThanOrEqual(1.25);
        }
        expect(preview.blocks[0]!.topPx).toBeGreaterThan(preview.blocks[1]!.topPx);
    });

    it("1000 音符 / 1645px ⇒ grid，runs 有上限且墨量 <= 35%", () => {
        const preview = planMidiNotePreview({
            occurrences: denseFixture(1000, 82),
            widthPx: 1645,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 20,
        });
        expect(preview.mode).toBe("grid");
        if (preview.mode !== "grid") return;
        expect(preview.runs.length).toBeLessThanOrEqual(1000);
        const ink = preview.runs.reduce((sum, run) => sum + run.widthPx * run.heightPx, 0);
        expect(ink / (1645 * 40)).toBeLessThanOrEqual(0.35);
        for (const run of preview.runs) {
            expect(run.heightPx).toBeLessThan(40);
        }
    });

    it("40px 宽 ⇒ profile，每列最多一条带与一条中线", () => {
        const preview = planMidiNotePreview({
            occurrences: denseFixture(1000, 82),
            widthPx: 40,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 20,
        });
        expect(preview.mode).toBe("profile");
        if (preview.mode !== "profile") return;
        expect(preview.columns.length).toBeLessThanOrEqual(40);
        for (const column of preview.columns) {
            expect(column.heightPx).toBeGreaterThan(0);
            expect(column.centerPx).toBeGreaterThanOrEqual(0);
        }
    });

    it("阈值仍是每像素音符数（宽片段 blocks、窄片段降级）", () => {
        const occurrences = Array.from({ length: 100 }, (_, index) =>
            occurrence(index * 0.01, index * 0.01 + 0.005, 60),
        );
        const wide = planMidiNotePreview({
            occurrences,
            widthPx: 1000,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 1000,
        });
        const narrow = planMidiNotePreview({
            occurrences,
            widthPx: 40,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 40,
        });
        expect(wide.mode).toBe("blocks");
        expect(narrow.mode).toBe("profile");
        expect(100 / 40).toBeGreaterThan(MIDI_NOTE_PREVIEW_BLOCKS_MAX_NOTES_PER_PX);
    });

    it("越界音符先被裁掉", () => {
        const preview = planMidiNotePreview({
            occurrences: [occurrence(-5, 0.2, 60), occurrence(0.9, 5, 64)],
            widthPx: 100,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 100,
        });
        expect(preview.mode).toBe("blocks");
        if (preview.mode !== "blocks") return;
        expect(preview.blocks).toHaveLength(2);
        expect(preview.blocks[0]!.leftPx).toBeGreaterThanOrEqual(0);
        expect(preview.blocks[1]!.leftPx).toBeLessThanOrEqual(100);
    });

    it("完全在片段之外的音符被丢弃", () => {
        const preview = planMidiNotePreview({
            occurrences: [occurrence(200, 201, 60)],
            widthPx: 100,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 1,
        });
        expect(preview).toEqual({ mode: "blocks", blocks: [] });
    });

    it("零宽 / 零高返回空，不产出 NaN", () => {
        expect(
            planMidiNotePreview({
                occurrences: [occurrence(0, 1, 60)],
                widthPx: 0,
                heightPx: 40,
                pitchRange: RANGE,
                pxPerSec: 100,
            }),
        ).toEqual({ mode: "blocks", blocks: [] });
    });

    it("同一输入两次逐字段相等", () => {
        const args = {
            occurrences: denseFixture(200, 10),
            widthPx: 600,
            heightPx: 60,
            pitchRange: RANGE,
            pxPerSec: 60,
        } as const;
        expect(planMidiNotePreview(args)).toEqual(planMidiNotePreview(args));
    });
});
