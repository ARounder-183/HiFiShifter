/**
 * 重复的**两种落点**（I310 的交互补齐）：按网格 / 按选区跨度。
 *
 * 【为什么这条值得测】两种模式的差别只在"下一份落在哪里"。写错的表现是"复制出来的
 * 音符和原来重叠"或者"每按一次偏一点"—— 都不会崩，只会让用户放弃这个键。
 */
import { describe, expect, it } from "vitest";

import { createMidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { resolveClipConsumption } from "../../../features/timeline/clipConsumption";
import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { applyMidiOpsLocally } from "./midiEditorState";
import { duplicateSelected, type MidiCommandContext } from "./midiCommandActions";

const CONSUMPTION = resolveClipConsumption({
    startSec: 0,
    lengthSec: 16,
    sourceStartSec: 0,
    sourceEndSec: 16,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
});

/** 120 BPM 的 1/4 网格 = 0.5 秒一格。 */
const GRID = createMidiMusicalGrid({
    bpm: 120,
    beatsPerBar: 4,
    grid: "1/4",
    tempoMap: null,
    swingPercent: 0,
});

function note(over: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 1,
        endSec: 1.25,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...over,
    };
}

async function duplicate(notes: readonly MidiNote[], mode: "grid" | "span") {
    let table = [...notes];
    const ctx = {
        baseNotes: () => table,
        commitOps: async (ops: readonly MidiEditOp[]) => {
            table = applyMidiOpsLocally(table, [...ops]) ?? table;
            return true;
        },
        grid: GRID,
        consumption: CONSUMPTION,
        takeLengthSec: 16,
        selectedIndices: () => notes.map((_note, index) => index),
        showNotice: () => undefined,
        t: (key: string) => key,
    } as unknown as MidiCommandContext;
    await duplicateSelected(ctx, mode);
    return table;
}

describe("duplicateSelected", () => {
    it("默认按网格：一份 0.25 秒的音符复制到**下一格**（0.5 秒后）", async () => {
        const after = await duplicate([note()], "grid");
        expect(after).toHaveLength(2);
        expect(after[1]!.startSec).toBeCloseTo(1.5, 9);
    });

    it("按跨度：复制的起点正好是原选区末端（1.25 秒）", async () => {
        const after = await duplicate([note()], "span");
        expect(after[1]!.startSec).toBeCloseTo(1.25, 9);
    });

    it("零跨度选区（同一时刻的几枚）在两种模式下都退化为**一格**", async () => {
        const chord = [note({ endSec: 1 }), note({ note: 64, endSec: 1 })];
        for (const mode of ["grid", "span"] as const) {
            const after = await duplicate(chord, mode);
            expect(after).toHaveLength(4);
            expect(after[2]!.startSec, mode).toBeCloseTo(1.5, 9);
        }
    });

    it("多枚音符一起复制时，相对形状不变", async () => {
        const pair = [note({ startSec: 1 }), note({ startSec: 1.125, note: 64 })];
        const after = await duplicate(pair, "span");
        expect(after).toHaveLength(4);
        const added = after.slice(2);
        expect(added[1]!.startSec - added[0]!.startSec).toBeCloseTo(0.125, 9);
    });
});
