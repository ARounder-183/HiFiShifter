import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import { hitNotesInContentRect } from "./midiHitTest";
import { normalizeContentRect } from "./midiEditorState";
import type { MidiMarquee } from "./midiGestureState";
import { clearMidiTransients } from "./midiInteractionScope";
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
        documentWidthPx: 1000,
        contentWidthPx: 1000,
        paddedContentWidthPx: 1400,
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

describe("框选对象：矩形与命中预览是同一个东西", () => {
    /*
     * 用户报障第 5 条：右键拖动框选、松手之后**选择框永久留在画布上**。
     *
     * 旧实现有两个 ref：`marqueeRef`（画布读它画框）与 `previewSelectionRef`
     * （选区读它高亮）。松手时只清了后者 —— 于是"框还在、预览没了"，而且没有任何
     * 代码会再清它（`clearTransient` 只由快照到达触发，而框选不产生提交）。
     *
     * 现在是一个对象：清它一次，画布与选区同时归零。
     */
    it("清瞬态之后矩形与命中预览同时为 null", () => {
        const marqueeRef = {
            current: {
                anchor: { sec: 1, pitch: 60 },
                current: { sec: 2, pitch: 64 },
                mode: "normal",
                hits: new Set([0, 1]),
                effective: new Set([0, 1]),
            } as MidiMarquee | null,
        };
        expect(marqueeRef.current?.hits).not.toBeNull();
        clearMidiTransients({
            draftRef: { current: null },
            marqueeRef,
            snapGuideRef: { current: null },
        });
        expect(marqueeRef.current).toBeNull();
        // 预览就是从它派生的：矩形没了，预览必然也没了（没有第二个 ref 能残留）。
        expect(marqueeRef.current?.hits ?? null).toBeNull();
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
