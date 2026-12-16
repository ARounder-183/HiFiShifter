/**
 * take 差异（F-07）。
 *
 * 【要钉死什么】三条：同一音高 + 起点在容差内 = 同一个音符；终点不同**不算**差异
 * （否则「拉长一点」会显示成删一枚 + 加一枚）；按下标配对会让中间插入一枚之后的
 * 全部错位 —— 这里钉住它不会发生。
 */
import { describe, expect, it } from "vitest";

import { diffTakeNotes, takeDiffKey } from "./takeDiff";
import type { MidiNote } from "./types";

function note(startSec: number, endSec: number, pitch = 60): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

describe("diffTakeNotes", () => {
    it("完全相同：没有差异", () => {
        const diff = diffTakeNotes({ active: [note(0, 1)], other: [note(0, 1)] });
        expect([...diff.added]).toEqual([]);
        expect([...diff.removed]).toEqual([]);
        expect(diff.shared).toBe(1);
    });

    it("终点不同不算差异（拉长不是删 + 加）", () => {
        const diff = diffTakeNotes({ active: [note(0, 2)], other: [note(0, 1)] });
        expect([...diff.added]).toEqual([]);
        expect([...diff.removed]).toEqual([]);
    });

    it("只在对照里有的音符进 added", () => {
        const diff = diffTakeNotes({ active: [note(0, 1)], other: [note(0, 1), note(2, 3)] });
        expect([...diff.added]).toEqual([takeDiffKey(note(2, 3))]);
        expect([...diff.removed]).toEqual([]);
    });

    it("只在当前里有的音符进 removed", () => {
        const diff = diffTakeNotes({ active: [note(0, 1), note(4, 5)], other: [note(0, 1)] });
        expect([...diff.removed]).toEqual([takeDiffKey(note(4, 5))]);
        expect([...diff.added]).toEqual([]);
    });

    it("中间插入一枚不会让后面的全部错位（不按下标配对）", () => {
        const active = [note(0, 1), note(2, 3)];
        const other = [note(0, 1), note(1, 1.5), note(2, 3)];
        const diff = diffTakeNotes({ active, other });
        expect([...diff.added]).toEqual([takeDiffKey(note(1, 1.5))]);
        expect([...diff.removed]).toEqual([]);
        expect(diff.shared).toBe(2);
    });

    it("音高不同 = 两个音符（同起点也算差异）", () => {
        const diff = diffTakeNotes({ active: [note(0, 1, 60)], other: [note(0, 1, 62)] });
        expect([...diff.added]).toEqual([takeDiffKey(note(0, 1, 62))]);
        expect([...diff.removed]).toEqual([takeDiffKey(note(0, 1, 60))]);
    });

    it("容差内视为同一个音符，容差外不是", () => {
        expect([
            ...diffTakeNotes({ active: [note(0, 1)], other: [note(0.0005, 1)] }).added,
        ]).toEqual([]);
        expect([...diffTakeNotes({ active: [note(0, 1)], other: [note(0.002, 1)] }).added]).toEqual(
            [takeDiffKey(note(0.002, 1))],
        );
    });

    it("同一音高的多枚音符各自配对（不会一枚吃掉两枚）", () => {
        const diff = diffTakeNotes({
            active: [note(0, 1), note(1, 2)],
            other: [note(0, 1), note(1, 2)],
        });
        expect(diff.shared).toBe(2);
        expect([...diff.added]).toEqual([]);
        expect([...diff.removed]).toEqual([]);
    });

    it("空表：全部差异", () => {
        const diff = diffTakeNotes({ active: [], other: [note(0, 1)] });
        expect([...diff.added]).toEqual([takeDiffKey(note(0, 1))]);
        expect(diff.shared).toBe(0);
    });
});
