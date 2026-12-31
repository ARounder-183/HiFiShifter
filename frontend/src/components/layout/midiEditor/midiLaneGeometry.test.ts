import { describe, expect, it } from "vitest";

import {
    MIDI_LANE_PADDING_PX,
    MIDI_VELOCITY_FINE_PX_PER_UNIT,
    laneUsableHeight,
    velocityDeltaAtY,
    velocityFineDeltaAtY,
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

/*
 * ★ 相对手势的几何（§3.1.2）。
 *
 * 这里的每一条都在钉同一件事：增量是**两个 y 之差**的函数，而不是"某个 y 对应
 * 哪个值"。前者在抓取点不编码值的手势里成立，后者只对绝对手势成立。
 */
describe("力度增量几何", () => {
    it("向上拖 = 正值，向下拖 = 负值（屏幕 y 向下增长）", () => {
        expect(velocityDeltaAtY(50, 40, 96)).toBeGreaterThan(0);
        expect(velocityDeltaAtY(40, 50, 96)).toBeLessThan(0);
    });

    it("同一个位移量在不同起点给出同一个增量（抓取点无关）", () => {
        const a = velocityDeltaAtY(10, 20, 96);
        const b = velocityDeltaAtY(70, 80, 96);
        expect(a).toBeCloseTo(b, 10);
    });

    it("满量程 = 可用高度：走完一整个可用高度正好 ±127", () => {
        const height = 96;
        const usable = laneUsableHeight(height);
        expect(velocityDeltaAtY(0, usable, height)).toBeCloseTo(-127, 10);
        expect(velocityDeltaAtY(usable, 0, height)).toBeCloseTo(127, 10);
    });

    it("拖回起点精确归零（无漂移、无棘轮）", () => {
        expect(velocityDeltaAtY(37.5, 37.5, 96)).toBe(0);
    });

    it("非有限的 y 当作 0，不产生 NaN", () => {
        expect(Number.isNaN(velocityDeltaAtY(Number.NaN, 10, 96))).toBe(false);
        expect(Number.isNaN(velocityDeltaAtY(10, Number.POSITIVE_INFINITY, 96))).toBe(false);
    });

    it("精细模式：固定 4px = 1 力度，与行高无关", () => {
        expect(MIDI_VELOCITY_FINE_PX_PER_UNIT).toBe(4);
        expect(velocityFineDeltaAtY(20, 16)).toBe(1);
        expect(velocityFineDeltaAtY(20, 24)).toBe(-1);
        // 行高不参与：这是"数得清"的前提（508px = 127 力度，比任何一行都长）。
        expect(velocityFineDeltaAtY(508, 0)).toBe(127);
    });
});
