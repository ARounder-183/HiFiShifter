import { describe, expect, it } from "vitest";

import { midiNoteHoverLines } from "./midiNoteHover";
import type { MidiNote } from "../../../features/midiEditor/types";

const note: MidiNote = {
    note: 60,
    startSec: 1,
    endSec: 1.5,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
};

const args = {
    note,
    formatPosition: (sec: number) => sec.toFixed(3) + "s",
    formatDuration: (sec: number) => sec.toFixed(3) + "s",
    t: (key: string) => key,
    tVars: (key: string, vars: Record<string, string | number>) =>
        key + ":" + Object.values(vars).join("|"),
    beyondClip: false,
};

describe("音符悬停读数", () => {
    it("两行：音高/力度/通道 + 起点/时长", () => {
        const lines = midiNoteHoverLines(args);
        expect(lines.line1).toContain("C4");
        expect(lines.line1).toContain("100");
        expect(lines.line1).toContain("1");
        expect(lines.line2).toContain("1.000s");
        expect(lines.line2).toContain("0.500s");
    });

    it("静音与越界都追加标注", () => {
        const lines = midiNoteHoverLines({
            ...args,
            note: { ...note, muted: true },
            beyondClip: true,
        });
        expect(lines.line2).toContain("midi_readout_muted");
        expect(lines.line2).toContain("midi_readout_beyond");
    });
});
