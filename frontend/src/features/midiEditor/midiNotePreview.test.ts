/**
 * 音符预览几何的单测：阈值两侧、密度列数、裁剪。
 */
import { describe, expect, it } from "vitest";

import { MIDI_NOTE_PREVIEW_DENSITY_THRESHOLD, planMidiNotePreview } from "./midiNotePreview";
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
        // 高音在上：60 的 topPx 大于 64 的 topPx。
        expect(preview.blocks[0]!.topPx).toBeGreaterThan(preview.blocks[1]!.topPx);
    });

    it("密集音符 ⇒ density，列数不超过宽度", () => {
        const occurrences: MidiNoteOccurrence[] = [];
        for (let index = 0; index < 3000; index += 1) {
            const start = (index / 3000) * 1;
            occurrences.push(
                occurrence(start, start + 0.02, 40 + (index % 40), { channel: index % 16 }),
            );
        }
        const preview = planMidiNotePreview({
            occurrences,
            widthPx: 100,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 100,
        });
        expect(preview.mode).toBe("density");
        if (preview.mode !== "density") return;
        expect(preview.columns.length).toBeLessThanOrEqual(100);
        expect(preview.columns.length).toBeGreaterThan(0);
        for (const column of preview.columns) {
            expect(column.leftPx).toBeGreaterThanOrEqual(0);
            expect(column.leftPx).toBeLessThan(100);
            expect(column.density).toBeGreaterThan(0);
            expect(column.density).toBeLessThanOrEqual(1);
            expect(column.heightPx).toBeGreaterThan(0);
        }
        // 混通道 ⇒ 主导通道为 null。
        expect(preview.columns.some((column) => column.channel === null)).toBe(true);
    });

    it("阈值就是每像素音符数（同一批音符，宽片段是 blocks、窄片段是 density）", () => {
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
            widthPx: 50,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 50,
        });
        expect(wide.mode).toBe("blocks");
        expect(narrow.mode).toBe("density");
        expect(100 / 50).toBeGreaterThan(MIDI_NOTE_PREVIEW_DENSITY_THRESHOLD);
    });

    it("越界音符先被裁掉（密度带不得因越界部分变宽）", () => {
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
            // 片段只有 100px 宽 = 100s（1px/s），这枚音符在 200s 处。
            occurrences: [occurrence(200, 201, 60)],
            widthPx: 100,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 1,
        });
        expect(preview).toEqual({ mode: "blocks", blocks: [] });
    });

    it("零宽 / 零高的 body 返回空（不产出 NaN 坐标）", () => {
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
});
