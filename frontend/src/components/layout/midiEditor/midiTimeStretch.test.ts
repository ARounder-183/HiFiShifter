import { describe, expect, it } from "vitest";

import { stretchNotes } from "./midiTimeStretch";
import type { MidiNote } from "../../../features/midiEditor/types";

function note(startSec: number, endSec: number): MidiNote {
    return {
        note: 60,
        startSec,
        endSec,
        velocity: 100,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    };
}

describe("时间伸缩", () => {
    it("起点锚点：终点按比例移动", () => {
        const next = stretchNotes({
            notes: [note(1, 2), note(3, 4)],
            indices: [0, 1],
            factor: 2,
            anchor: "start",
            gridSec: 0.25,
        })!;
        expect(next[0]!.startSec).toBeCloseTo(1, 9);
        expect(next[0]!.endSec).toBeCloseTo(3, 9);
        expect(next[1]!.startSec).toBeCloseTo(5, 9);
    });

    it("中心锚点：两端对称展开", () => {
        const next = stretchNotes({
            notes: [note(1, 3)],
            indices: [0],
            factor: 2,
            anchor: "center",
            gridSec: 0.25,
        })!;
        expect(next[0]!.startSec).toBeCloseTo(0, 9);
        expect(next[0]!.endSec).toBeCloseTo(4, 9);
    });

    it("空选区返回 null", () => {
        expect(
            stretchNotes({
                notes: [note(0, 1)],
                indices: [],
                factor: 2,
                anchor: "start",
                gridSec: 0.25,
            }),
        ).toBeNull();
    });
});
