/**
 * 行栈几何的**唯一一份**换算（绘制 / 命中 / 手势共用）。
 *
 * 三条：
 * 1. 值 ↔ y 是同一个反函数（来回一次回到原值）；
 * 2. 弯音的中线在**正中**（它是双向的，0 不在底边）；
 * 3. 参考线的值与左列刻度是同一份。
 */
import { describe, expect, it } from "vitest";

import {
    hitMidiExpressionPoint,
    midiLaneGeometry,
    midiLaneReferenceValues,
    midiLaneValueAtY,
    midiLaneValueRange,
    midiLaneValueToY,
} from "./midiLaneModel";
import { MIDI_LANE_PADDING_PX } from "./midiLaneGeometry";
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";

const HEIGHT = 120;

describe("lane 几何", () => {
    it("可用高度 = 高度 − 上下留白", () => {
        expect(midiLaneGeometry(10, HEIGHT)).toEqual({
            topPx: 10,
            heightPx: HEIGHT,
            usablePx: HEIGHT - MIDI_LANE_PADDING_PX * 2,
        });
    });

    it("极端高度也不会除零（可用高度恒 ≥ 1）", () => {
        expect(midiLaneGeometry(0, 0).usablePx).toBe(1);
        expect(midiLaneGeometry(0, 3).usablePx).toBe(1);
    });

    it("值域：弯音是 14-bit 有符号，其余是 7-bit", () => {
        expect(midiLaneValueRange({ kind: "pitch_bend" })).toEqual({ min: -8192, max: 8191 });
        expect(midiLaneValueRange({ kind: "velocity" })).toEqual({ min: 0, max: 127 });
        expect(midiLaneValueRange({ kind: "control_change", controller: 11 })).toEqual({
            min: 0,
            max: 127,
        });
    });

    it("弯音的 0 在中线（双向），CC 的 0 在底边", () => {
        const bendZero = midiLaneValueToY({ kind: "pitch_bend" }, 0, HEIGHT);
        expect(Math.abs(bendZero - HEIGHT / 2)).toBeLessThanOrEqual(1);
        const ccZero = midiLaneValueToY({ kind: "control_change", controller: 11 }, 0, HEIGHT);
        expect(ccZero).toBeCloseTo(HEIGHT - MIDI_LANE_PADDING_PX, 5);
    });

    it("值 → y → 值 回到原值（三种源各测三档）", () => {
        for (const source of [
            { kind: "velocity" as const },
            { kind: "pitch_bend" as const },
            { kind: "control_change" as const, controller: 11 },
        ]) {
            const range = midiLaneValueRange(source);
            for (const value of [range.min, 0, range.max]) {
                const y = midiLaneValueToY(source, value, HEIGHT);
                expect(midiLaneValueAtY(source, y, HEIGHT)).toBe(value);
            }
        }
    });

    it("超出值域的值被夹住（画与命中都不会跑到范围外）", () => {
        expect(midiLaneValueAtY({ kind: "pitch_bend" }, -1000, HEIGHT)).toBe(8191);
        expect(midiLaneValueAtY({ kind: "pitch_bend" }, 1000, HEIGHT)).toBe(-8192);
        expect(midiLaneValueAtY({ kind: "velocity" }, -1000, HEIGHT)).toBe(127);
    });

    it("参考线与左列刻度同源", () => {
        expect(midiLaneReferenceValues({ kind: "velocity" })).toEqual([127, 64, 0]);
        expect(midiLaneReferenceValues({ kind: "control_change", controller: 11 })).toEqual([
            127, 64, 0,
        ]);
        expect(midiLaneReferenceValues({ kind: "pitch_bend" })).toEqual([8191, 0, -8192]);
    });
});

describe("控制器点命中", () => {
    const events: readonly MidiExpressionEvent[] = [
        { timeSec: 1, kind: { type: "control_change", channel: 0, controller: 11, value: 64 } },
        { timeSec: 2, kind: { type: "control_change", channel: 0, controller: 11, value: 32 } },
        { timeSec: 2, kind: { type: "control_change", channel: 0, controller: 7, value: 99 } },
    ];
    const view = {
        pxPerSec: 100,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        documentWidthPx: 1000,
        contentWidthPx: 1000,
        paddedContentWidthPx: 1400,
        rowHeightPx: 12,
        viewportWidthPx: 400,
        viewportHeightPx: HEIGHT,
    };

    it("命中同一个源的那个点，别的控制器不算", () => {
        const y = midiLaneValueToY({ kind: "control_change", controller: 11 }, 32, HEIGHT);
        const hit = hitMidiExpressionPoint({
            events,
            source: { kind: "control_change", controller: 11 },
            channel: null,
            view,
            xPx: 200,
            yPx: y,
            heightPx: HEIGHT,
            tolerancePx: 6,
        });
        expect(hit?.index).toBe(1);
    });

    it("离得远就不命中", () => {
        const hit = hitMidiExpressionPoint({
            events,
            source: { kind: "control_change", controller: 11 },
            channel: null,
            view,
            xPx: 200,
            yPx: 0,
            heightPx: HEIGHT,
            tolerancePx: 2,
        });
        expect(hit).toBeNull();
    });
});
