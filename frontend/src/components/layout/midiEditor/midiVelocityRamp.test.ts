import { describe, expect, it } from "vitest";

import { planVelocityRamp } from "./midiVelocityRamp";
import type { MidiNote } from "../../../features/midiEditor/types";

function note(startSec: number): MidiNote {
    return {
        note: 60,
        startSec,
        endSec: startSec + 0.5,
        velocity: 64,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    };
}

describe("力度渐变", () => {
    it("按起点时间线性插值", () => {
        const notes = [note(0), note(0.5), note(1)];
        const next = planVelocityRamp({
            notes,
            indices: [0, 1, 2],
            fromSec: 0,
            toSec: 1,
            fromValue: 0,
            toValue: 100,
        });
        expect(next.map((entry) => entry.velocity)).toEqual([0, 50, 100]);
    });

    it("区间外的选中音符夹到端点值", () => {
        const notes = [note(-1), note(2)];
        const next = planVelocityRamp({
            notes,
            indices: [0, 1],
            fromSec: 0,
            toSec: 1,
            fromValue: 10,
            toValue: 90,
        });
        expect(next.map((entry) => entry.velocity)).toEqual([10, 90]);
    });
});
