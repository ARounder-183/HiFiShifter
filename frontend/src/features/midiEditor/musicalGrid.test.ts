import { describe, expect, it } from "vitest";

import { buildTempoGridLines, type TempoMap } from "../../utils/tempoMap";
import { createMidiMusicalGrid, gridStepBeats } from "./musicalGrid";

const base = {
    bpm: 120,
    beatsPerBar: 4,
    grid: "1/4" as const,
    tempoMap: null,
    swingPercent: 0,
};

describe("MidiMusicalGrid", () => {
    it("直线网格：1/4 在 120 BPM = 0.5s", () => {
        const grid = createMidiMusicalGrid(base);
        expect(grid.stepSecAt(0)).toBeCloseTo(0.5, 9);
        expect(grid.snapSec(1.13)).toBeCloseTo(1, 9);
        expect(grid.barSecAt(0)).toBeCloseTo(2, 9);
    });

    it("附点 / 三连音步长", () => {
        expect(gridStepBeats("1/8d")).toBeCloseTo(0.75, 9);
        expect(gridStepBeats("1/8t")).toBeCloseTo(1 / 3, 9);
    });

    it("Swing 50%：奇数格右移半步，吸附落在显示线上", () => {
        const grid = createMidiMusicalGrid({
            ...base,
            grid: "1/8",
            swingPercent: 50,
        });
        const lines = buildTempoGridLines({
            startSec: 0,
            endSec: 2,
            map: null,
            stepBeats: grid.stepBeats,
            fallbackBpm: 120,
            fallbackBeatsPerBar: 4,
            swingPercent: 50,
        }).filter((line) => !line.isBar);
        const target = 0.31;
        const nearest = lines.reduce((best, line) =>
            Math.abs(line.sec - target) < Math.abs(best.sec - target) ? line : best,
        );
        expect(grid.snapSec(target)).toBeCloseTo(nearest.sec, 9);
        expect(Math.abs(grid.snapSec(0.25) - 0.25)).toBeGreaterThan(0.01);
    });

    it("Tempo Map 两段：第二段 60 BPM 的一拍是 1s", () => {
        const tempoMap: TempoMap = {
            points: [
                {
                    id: "a",
                    positionSec: 0,
                    bpm: 120,
                    timeSignature: { numerator: 4, denominator: 4 },
                    scale: null,
                },
                {
                    id: "b",
                    positionSec: 4,
                    bpm: 60,
                    timeSignature: { numerator: 4, denominator: 4 },
                    scale: null,
                },
            ],
        };
        const grid = createMidiMusicalGrid({ ...base, tempoMap });
        expect(grid.stepSecAt(5)).toBeCloseTo(1, 6);
        expect(grid.snapSec(5.4)).toBeGreaterThanOrEqual(5);
    });

    it("负位置夹到 0，不产生负吸附点", () => {
        const grid = createMidiMusicalGrid(base);
        expect(grid.snapSec(-4)).toBe(0);
    });
});
