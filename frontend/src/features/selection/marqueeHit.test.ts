import { describe, expect, it } from "vitest";
import { pitchBandIntersects, rowBandIntersects, timeBandIntersects } from "./marqueeHit";

describe("marqueeHit", () => {
    it("时间区间相交（闭区间，相切即命中）", () => {
        expect(timeBandIntersects(0, 1, 1, 2)).toBe(true);
        expect(timeBandIntersects(0, 1, 1.0001, 2)).toBe(false);
        expect(timeBandIntersects(2, 1, 0, 1.5)).toBe(true);
    });

    it("音高区间相交（闭区间）", () => {
        expect(pitchBandIntersects(60, 64, 64, 67)).toBe(true);
        expect(pitchBandIntersects(60, 64, 65, 67)).toBe(false);
    });

    it("轨道行相交：行高与纵向带相切也命中", () => {
        expect(rowBandIntersects(0, 20, 20, 40)).toBe(true);
        expect(rowBandIntersects(0, 20, 20.01, 40)).toBe(false);
    });

    it("非法值不猜坐标", () => {
        expect(timeBandIntersects(Number.NaN, 1, 0, 1)).toBe(false);
        expect(pitchBandIntersects(60, 64, Number.NaN, 67)).toBe(false);
        expect(rowBandIntersects(0, Number.NaN, 0, 10)).toBe(false);
    });

    it("反向输入也按规范化区间处理", () => {
        expect(timeBandIntersects(2, 0, 1, 1)).toBe(true);
        expect(pitchBandIntersects(64, 60, 61, 61)).toBe(true);
        expect(rowBandIntersects(20, 20, 0, 0)).toBe(false);
    });

    it("空区间（起点=终点）仍然是一个点", () => {
        expect(timeBandIntersects(1, 1, 1, 1)).toBe(true);
        expect(pitchBandIntersects(60, 60, 60, 60)).toBe(true);
    });
});
