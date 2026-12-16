/**
 * 和弦印章（F-03）。
 *
 * 【要钉死什么】三件：预设的音程就是教科书上的那几个；超界音被**丢掉**（不折叠八度、
 * 不夹到 0/127）；力度 / 通道 / 静音跟着根音走（和弦音属于同一句话）。
 */
import { describe, expect, it } from "vitest";

import { CHORD_PRESETS, buildChordNotes, chordIntervals } from "./chordStamp";
import type { MidiNote } from "./types";

function note(pitch: number, channel = 0, velocity = 100): MidiNote {
    return {
        startSec: 1,
        endSec: 2,
        note: pitch,
        velocity,
        channel,
        muted: false,
        releaseVelocity: 0,
    };
}

describe("chordIntervals", () => {
    it("大三 / 小三 / 五度 / 七和弦的音程是教科书上的那几个", () => {
        expect(chordIntervals("major")).toEqual([4, 7]);
        expect(chordIntervals("minor")).toEqual([3, 7]);
        expect(chordIntervals("power")).toEqual([7]);
        expect(chordIntervals("maj7")).toEqual([4, 7, 11]);
        expect(chordIntervals("min7")).toEqual([3, 7, 10]);
        expect(chordIntervals("dom7")).toEqual([4, 7, 10]);
        expect(chordIntervals("dim")).toEqual([3, 6]);
        expect(chordIntervals("aug")).toEqual([4, 8]);
        expect(chordIntervals("sus4")).toEqual([5, 7]);
        expect(chordIntervals("octave")).toEqual([12]);
    });

    it("未知 id 退回大三和弦（不产生空和弦）", () => {
        expect(chordIntervals("nope" as never)).toEqual([4, 7]);
    });

    it("每个预设都至少有一个音程，且都不含 0（根音由原音符承担）", () => {
        for (const preset of CHORD_PRESETS) {
            expect(preset.intervals.length).toBeGreaterThan(0);
            expect(preset.intervals).not.toContain(0);
        }
    });
});

describe("buildChordNotes", () => {
    it("C4 上的大三和弦 = E4 + G4（不含 C4 自己）", () => {
        const added = buildChordNotes({ notes: [note(60)], preset: "major" });
        expect(added.map((n) => n.note)).toEqual([64, 67]);
    });

    it("多个选中音符各自成和弦", () => {
        const added = buildChordNotes({ notes: [note(60), note(62)], preset: "power" });
        expect(added.map((n) => n.note)).toEqual([67, 69]);
    });

    it("超界音被丢掉，不折叠八度、不夹到 127", () => {
        const added = buildChordNotes({ notes: [note(125)], preset: "major" });
        // 125 + 4 = 129（超出）⇒ 丢；125 + 7 = 132（超出）⇒ 丢。
        expect(added).toEqual([]);
    });

    it("低音端不会越界：音程恒为正，1 + 4 / 1 + 7 都合法", () => {
        expect(buildChordNotes({ notes: [note(1)], preset: "major" }).map((n) => n.note)).toEqual([
            5, 8,
        ]);
    });

    it("力度 / 通道 / 时间跟着根音走", () => {
        const added = buildChordNotes({ notes: [note(60, 5, 42)], preset: "minor" });
        expect(added).toHaveLength(2);
        for (const entry of added) {
            expect(entry.velocity).toBe(42);
            expect(entry.channel).toBe(5);
            expect(entry.startSec).toBe(1);
            expect(entry.endSec).toBe(2);
            expect(entry.muted).toBe(false);
        }
    });

    it("没有选中时不产生音符", () => {
        expect(buildChordNotes({ notes: [], preset: "major" })).toEqual([]);
    });
});
