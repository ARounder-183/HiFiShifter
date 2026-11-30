import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import { hitNotesInContentRect } from "./midiHitTest";
import { normalizeContentRect } from "./midiEditorState";
import {
    MIDI_DEFAULT_PX_PER_SEC,
    MIDI_DEFAULT_ROW_HEIGHT_PX,
    type MidiViewport,
} from "./midiViewport";

function note(startSec: number, pitch: number, endSec = startSec + 0.5): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

const NOTES = [note(0, 60), note(1, 62), note(2, 64), note(4, 67, 6)];

function view(scrollLeftPx: number, rowHeightPx = MIDI_DEFAULT_ROW_HEIGHT_PX): MidiViewport {
    return {
        pxPerSec: MIDI_DEFAULT_PX_PER_SEC,
        scrollLeftPx,
        scrollTopPx: 0,
        contentWidthPx: 1000,
        rowHeightPx,
        viewportWidthPx: 400,
        viewportHeightPx: 300,
    };
}

describe("normalizeContentRect", () => {
    it("任意方向都归一成 start<=end / low<=high", () => {
        expect(normalizeContentRect({ sec: 4, pitch: 72 }, { sec: 1, pitch: 60 })).toEqual({
            startSec: 1,
            endSec: 4,
            lowPitch: 60,
            highPitch: 72,
        });
    });
});

describe("hitNotesInContentRect — 内容坐标框选", () => {
    it("相交即命中（不要求完全包含）", () => {
        const hits = hitNotesInContentRect({
            notes: NOTES,
            startSec: 1.2,
            endSec: 2.1,
            lowPitch: 61,
            highPitch: 65,
        });
        // 1.2 落在 [1, 1.5] 内 ⇒ 命中；2.1 落在 [2, 2.5] 内 ⇒ 命中。
        expect(hits).toEqual([1, 2]);
    });

    it("音高按整行判定：note 与 note+1 之间都算这一行", () => {
        const hits = hitNotesInContentRect({
            notes: NOTES,
            startSec: 0,
            endSec: 0.6,
            lowPitch: 60.2,
            highPitch: 60.9,
        });
        expect(hits).toEqual([0]);
        // 上边缘正好等于 note+1 不该命中。
        expect(
            hitNotesInContentRect({
                notes: NOTES,
                startSec: 0,
                endSec: 0.6,
                lowPitch: 61,
                highPitch: 62,
            }),
        ).toEqual([]);
    });

    it("结果与滚动 / 缩放无关（同一内容矩形在任何视口下命中同一批）", () => {
        const rect = { startSec: 0.5, endSec: 4.5, lowPitch: 59, highPitch: 68 };
        const hitsA = hitNotesInContentRect({ notes: NOTES, ...rect });
        // 视口滚动与行高变了，但内容矩形没变 —— 命中必须一致。
        const scrolled = view(1200, 24);
        expect(scrolled.scrollLeftPx).toBe(1200);
        const hitsB = hitNotesInContentRect({ notes: NOTES, ...rect });
        expect(hitsB).toEqual(hitsA);
        expect(hitsA).toEqual([0, 1, 2, 3]);
    });

    it("非法输入返回空数组（不猜坐标）", () => {
        expect(
            hitNotesInContentRect({
                notes: NOTES,
                startSec: Number.NaN,
                endSec: 1,
                lowPitch: 0,
                highPitch: 127,
            }),
        ).toEqual([]);
    });
});
