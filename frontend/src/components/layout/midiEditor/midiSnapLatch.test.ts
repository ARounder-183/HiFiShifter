import { describe, expect, it } from "vitest";

import { testGrid } from "../../../test/midiGrid";

import { latchSnap, liveEndLatch, snapWithLatch } from "./midiSnapLatch";

describe("吸附时机", () => {
    it("按下时冻结网格与总开关", () => {
        const latch = latchSnap({ grid: testGrid(0.25), snapEnabled: true, noSnapModifier: false });
        expect(snapWithLatch(latch, 0.31)).toBeCloseTo(0.25, 9);
    });

    it("按下时按住免吸附键：起点不吸", () => {
        const latch = latchSnap({ grid: testGrid(0.25), snapEnabled: true, noSnapModifier: true });
        expect(snapWithLatch(latch, 0.31)).toBeCloseTo(0.31, 9);
    });

    it("终点可以独立解除吸附，起点不变", () => {
        const latch = latchSnap({ grid: testGrid(0.25), snapEnabled: true, noSnapModifier: false });
        const end = liveEndLatch(latch, true);
        expect(snapWithLatch(latch, 0.31)).toBeCloseTo(0.25, 9);
        expect(snapWithLatch(end, 0.31)).toBeCloseTo(0.31, 9);
    });

    it("步长非法时回退到 1/4，负时间夹到 0", () => {
        const latch = latchSnap({
            grid: testGrid(Number.NaN),
            snapEnabled: true,
            noSnapModifier: false,
        });
        expect(snapWithLatch(latch, -3)).toBe(0);
        expect(snapWithLatch(latch, 0.31)).toBeCloseTo(0.25, 9);
    });
});
