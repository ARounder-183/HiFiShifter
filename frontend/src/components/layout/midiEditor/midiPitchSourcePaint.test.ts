/**
 * 派生音高线的几何单测。
 *
 * 钉住三件事：
 * 1. **y 与音高一一对应**：派生线的 y 必须等于 `yOfPitch`（G-PITCH-SOURCE-LINE 的
 *    纯函数版本）—— 差半行就是"线在音符中间"；
 * 2. **台阶而不是折线**：相邻两段不同音高时在边界画竖线，同一音高时**不画**；
 * 3. **越界段单独给出**：它们不参与装配，但必须画成虚线而不是消失。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import { MIDI_DEFAULT_ROW_HEIGHT_PX, yOfPitch, type MidiViewport } from "./midiViewport";
import { planPitchSourceLine } from "./midiPitchSourcePaint";

function view(overrides: Partial<MidiViewport> = {}): MidiViewport {
    return {
        pxPerSec: 64,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        contentWidthPx: 512,
        paddedContentWidthPx: 1312,
        rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
        viewportWidthPx: 800,
        viewportHeightPx: 432,
        ...overrides,
    };
}

function note(startSec: number, endSec: number, pitch: number): MidiNote {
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

describe("派生音高线", () => {
    it("每一段都是水平线，y 等于该音高的行中心", () => {
        const v = view();
        const line = planPitchSourceLine({
            view: v,
            notes: [note(0, 1, 60), note(1, 2, 60)],
            windowStartSec: 0,
            windowEndSec: 4,
        });
        // 同一音高的两段之间**没有**竖线。
        expect(line.segments).toHaveLength(2);
        for (const segment of line.segments) {
            expect(segment.y1).toBeCloseTo(yOfPitch(v, 60), 6);
            expect(segment.y2).toBeCloseTo(segment.y1, 6);
        }
        expect(line.excluded).toHaveLength(0);
    });

    it("相邻两段音高不同时在边界补一条竖线", () => {
        const v = view();
        const line = planPitchSourceLine({
            view: v,
            notes: [note(0, 1, 60), note(1, 2, 64)],
            windowStartSec: 0,
            windowEndSec: 4,
        });
        const vertical = line.segments.filter((segment) => segment.x1 === segment.x2);
        expect(vertical).toHaveLength(1);
        expect(vertical[0]!.y1).toBeCloseTo(yOfPitch(v, 60), 6);
        expect(vertical[0]!.y2).toBeCloseTo(yOfPitch(v, 64), 6);
    });

    it("窗口之外的派生段进 excluded（虚线），不进实线", () => {
        const v = view();
        const line = planPitchSourceLine({
            view: v,
            notes: [note(0, 1, 60), note(5, 6, 62)],
            windowStartSec: 0,
            windowEndSec: 4,
        });
        expect(line.segments).toHaveLength(1);
        expect(line.excluded).toHaveLength(1);
        expect(line.excluded[0]!.y1).toBeCloseTo(yOfPitch(v, 62), 6);
    });

    it("完全在视口左侧的段被丢掉，且不留下跨视口的竖线", () => {
        const v = view({ scrollLeftPx: 64 * 4 });
        const line = planPitchSourceLine({
            view: v,
            notes: [note(0, 1, 60), note(5, 6, 62)],
            windowStartSec: 0,
            windowEndSec: 8,
        });
        expect(line.segments).toHaveLength(1);
        expect(line.segments[0]!.x1).toBeGreaterThan(0);
    });
});
