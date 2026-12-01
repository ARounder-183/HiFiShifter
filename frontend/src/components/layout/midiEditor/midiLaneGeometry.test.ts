import { describe, expect, it } from "vitest";

import {
    MIDI_LANE_PADDING_PX,
    laneUsableHeight,
    velocityValueAtY,
    velocityValueToY,
} from "./midiLaneGeometry";

describe("控制器行几何", () => {
    it("值 ↔ y 互逆（力度）", () => {
        for (const height of [28, 72, 96, 320]) {
            for (const value of [0, 1, 64, 127]) {
                expect(velocityValueAtY(velocityValueToY(value, height), height)).toBe(value);
            }
        }
    });

    it("极端高度也不会除零", () => {
        expect(laneUsableHeight(0)).toBe(1);
        expect(laneUsableHeight(Number.NaN)).toBe(1);
    });

    it("上下留白只来自一个常量", () => {
        expect(velocityValueToY(127, 96)).toBe(MIDI_LANE_PADDING_PX);
    });
});
