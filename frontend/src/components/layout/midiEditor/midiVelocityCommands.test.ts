/**
 * 力度命令：**一个动作一个实现、下限 0**（I103）。
 *
 * 这里曾经有两份实现：
 *
 * | 位置 | 下限 | 作用域 |
 * |---|---|---|
 * | 卷帘的 changeVelocity | 0 | 选区 |
 * | 力度行的 laneChangeVelocity | **1** | 命中的柱子 |
 *
 * 同一个量两条规则，其中一条是错的：在力度行里把力度调到 0 是不可能的（菜单里的
 * 「设为力度 0」会静默变成 1），而在卷帘里用「力度 −」可以到 0。
 *
 * 现在只有 `changeVelocity(ctx, delta, indices?)`：作用域是参数，算术只有一份。
 */
import { describe, expect, it } from "vitest";

import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { createMidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { resolveClipConsumption } from "../../../features/timeline/clipConsumption";
import type { MidiLaneSpec } from "../../../features/midiEditor/lanes";
import { changeVelocity, laneSetVelocity, type MidiCommandContext } from "./midiCommandActions";
import { applyMidiOpsLocally } from "./midiEditorState";
import type { MidiLaneMenuContext } from "./useMidiEditorMenu";

const GRID = createMidiMusicalGrid({
    bpm: 120,
    beatsPerBar: 4,
    grid: "1/16",
    tempoMap: null,
    swingPercent: 0,
});

const WINDOW = resolveClipConsumption({
    startSec: 0,
    lengthSec: 4,
    sourceStartSec: 0,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
});

function note(velocity: number, startSec = 0): MidiNote {
    return {
        startSec,
        endSec: startSec + 0.5,
        note: 60,
        velocity,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

interface Harness {
    readonly ctx: MidiCommandContext;
    current(): MidiNote[];
}

function harness(initial: readonly MidiNote[], barIndices: readonly number[] = []): Harness {
    let table = [...initial];
    const laneMenu: MidiLaneMenuContext = {
        laneId: "lane-1",
        surface: "laneVelocityBar",
        barIndices: [...barIndices],
        pointIndex: -1,
        timeSec: 0,
        value: 0,
        muted: false,
        bend: false,
    };
    const ctx = {
        baseNotes: () => table,
        selectedIndices: () => [0],
        grid: GRID,
        consumption: WINDOW,
        commitNotes: async () => undefined,
        commitOps: async (ops: readonly MidiEditOp[]) => {
            table = applyMidiOpsLocally(table, [...ops]) ?? table;
            return true;
        },
        laneMenuRef: { current: laneMenu },
        lanes: [] as readonly MidiLaneSpec[],
        showNotice: () => undefined,
        showError: () => undefined,
        t: (key: string) => key,
    } as unknown as MidiCommandContext;
    return { ctx, current: () => table };
}

describe("changeVelocity（唯一实现）", () => {
    it("卷帘：选区 −10，下限是 **0**", async () => {
        const h = harness([note(5)]);
        await changeVelocity(h.ctx, -10);
        expect(h.current()[0]!.velocity).toBe(0);
    });

    it("力度行：同一个函数 + 显式作用域，结果一致", async () => {
        const h = harness([note(5)], [0]);
        await changeVelocity(h.ctx, -10, [0]);
        expect(h.current()[0]!.velocity).toBe(0);
    });

    it("显式作用域只为那几枚服务（其余原样）", async () => {
        const h = harness([note(100, 0), note(100, 1), note(100, 2)]);
        await changeVelocity(h.ctx, 10, [1]);
        expect(h.current().map((entry) => entry.velocity)).toEqual([100, 110, 100]);
    });

    it("空作用域 ⇒ 一条都不写", async () => {
        const h = harness([note(100)]);
        await changeVelocity(h.ctx, 10, []);
        expect(h.current()[0]!.velocity).toBe(100);
    });

    it("上限仍是 127", async () => {
        const h = harness([note(120)]);
        await changeVelocity(h.ctx, 10);
        expect(h.current()[0]!.velocity).toBe(127);
    });
});

describe("laneSetVelocity", () => {
    it("可以设为 0（-∞ 之前的下限 1 是错的）", () => {
        const h = harness([note(64)], [0]);
        laneSetVelocity(h.ctx, 0);
        expect(h.current()[0]!.velocity).toBe(0);
    });

    it("命中的柱子优先于选区", () => {
        const h = harness([note(64, 0), note(64, 1)], [1]);
        laneSetVelocity(h.ctx, 20);
        expect(h.current().map((entry) => entry.velocity)).toEqual([64, 20]);
    });
});
