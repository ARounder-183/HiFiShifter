/**
 * 量化落点预览（F-02）。
 *
 * 【要钉死什么】预览**就是**提交的结果：`planQuantizePreview` 与真正的量化共用
 * `quantizeNotesLocal`，因此任何强度 / 目标 / Swing 组合下"预览的落点"与
 * "提交后的位置"必须逐值相等。第二条：不动的音符不出现在预览里（否则满屏强调）。
 */
import { describe, expect, it } from "vitest";

import { createMidiMusicalGrid } from "./musicalGrid";
import { quantizeNotesLocal } from "./midiEditorModel";
import { planQuantizePreview } from "./quantizePreview";
import type { MidiNote } from "./types";

/** 120 BPM / 4/4 / 1/16 网格 ⇒ 一拍 0.5 s、一格 0.125 s。 */
const GRID = createMidiMusicalGrid({
    bpm: 120,
    beatsPerBar: 4,
    grid: "1/16",
    tempoMap: null,
    swingPercent: 0,
});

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

describe("planQuantizePreview", () => {
    it("落点与提交结果逐值相等（预览不是第二份实现）", () => {
        const notes = [note(0.13, 0.29), note(0.31, 0.52), note(1.02, 1.4)];
        const indices = [0, 1, 2];
        const moves = planQuantizePreview({
            notes,
            indices,
            grid: GRID,
            strength: 1,
            target: "both",
        });
        const committed = quantizeNotesLocal({
            notes,
            indices,
            grid: GRID,
            strength: 1,
            target: "both",
        });
        // 每一枚移动过的音符都能在提交结果里找到同名同值的落点。
        for (const move of moves) {
            const match = committed.find(
                (entry) =>
                    Math.abs(entry.startSec - move.startSec) < 1e-9 &&
                    Math.abs(entry.endSec - move.endSec) < 1e-9,
            );
            expect(match, "预览落点不在提交结果里").toBeDefined();
        }
        // 反向：提交后位置变了的音符，一个都不能漏。
        const moved = indices.filter(
            (index) =>
                Math.abs(committed[index]!.startSec - notes[index]!.startSec) > 1e-9 ||
                Math.abs(committed[index]!.endSec - notes[index]!.endSec) > 1e-9,
        );
        expect(moves.length).toBe(moved.length);
    });

    it("不动的音符不进预览（满屏强调等于没有强调）", () => {
        // 恰好落在格上的音符：量化前后完全相同。
        const notes = [note(0.25, 0.5), note(0.5, 0.75)];
        expect(
            planQuantizePreview({
                notes,
                indices: [0, 1],
                grid: GRID,
                strength: 1,
                target: "both",
            }),
        ).toEqual([]);
    });

    it("只动起点 / 只动终点各自成立", () => {
        const notes = [note(0.13, 0.29)];
        const startOnly = planQuantizePreview({
            notes,
            indices: [0],
            grid: GRID,
            strength: 1,
            target: "start",
        });
        expect(startOnly).toHaveLength(1);
        expect(startOnly[0]!.endSec).toBeCloseTo(0.29, 9);
        const endOnly = planQuantizePreview({
            notes,
            indices: [0],
            grid: GRID,
            strength: 1,
            target: "end",
        });
        expect(endOnly).toHaveLength(1);
        expect(endOnly[0]!.startSec).toBeCloseTo(0.13, 9);
    });

    it("强度 0 = 什么都不动（预览为空）", () => {
        const notes = [note(0.13, 0.29)];
        expect(
            planQuantizePreview({ notes, indices: [0], grid: GRID, strength: 0, target: "both" }),
        ).toEqual([]);
    });

    it("空选区不产生预览（也不崩）", () => {
        expect(
            planQuantizePreview({
                notes: [note(0, 1)],
                indices: [],
                grid: GRID,
                strength: 1,
                target: "both",
            }),
        ).toEqual([]);
    });

    it("越界下标被跳过（选区与表可能短暂不同步）", () => {
        expect(
            planQuantizePreview({
                notes: [note(0.13, 0.29)],
                indices: [0, 7],
                grid: GRID,
                strength: 1,
                target: "both",
            }),
        ).toHaveLength(1);
    });

    it("带上原来的位置（画布要画「从哪里来」）", () => {
        const notes = [note(0.13, 0.29, 64)];
        const [move] = planQuantizePreview({
            notes,
            indices: [0],
            grid: GRID,
            strength: 1,
            target: "both",
        });
        expect(move!.fromStartSec).toBeCloseTo(0.13, 9);
        expect(move!.fromEndSec).toBeCloseTo(0.29, 9);
        expect(move!.note).toBe(64);
    });
});
