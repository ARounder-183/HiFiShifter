/**
 * 写入漏斗的**窗口夹取**（I21）。
 *
 * 【为什么这组测试比任何一条命令的测试都重要】"片段边界只有一个真值"（I15）在
 * 上一轮只落实了一半：`insertNotesAt` 有夹取，而 `commitNextNotes` —— 所有变换的
 * 唯一漏斗 —— 没有。于是微移可以把音符推到窗口之外（不可听、不可导出、画布上
 * 只是"更靠左"），时间伸缩可以越过片段末端。
 *
 * 这一组用**同一个夹具**（窗口 [2, 4]）覆盖每一条写入路径。
 */
import { describe, expect, it } from "vitest";

import { createMidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { resolveMidiItemWindow } from "../../../features/midiEditor/itemWindow";
import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { applyMidiOpsLocally } from "./midiEditorState";
import { itemBoundsOf } from "./midiItemBounds";
import { commitNotes, insertNotesAt, type MidiCommandContext } from "./midiCommandActions";

/** 夹具：片段从源域 2s 开始、长 2s（窗口 [2, 4)）。 */
const WINDOW = resolveMidiItemWindow({
    startSec: 0,
    lengthSec: 2,
    sourceStartSec: 2,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
});

const BOUNDS = itemBoundsOf(WINDOW);

const GRID = createMidiMusicalGrid({
    bpm: 120,
    beatsPerBar: 4,
    grid: "1/16",
    tempoMap: null,
    swingPercent: 0,
});

function note(over: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 2.5,
        endSec: 3,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...over,
    };
}

interface Harness {
    readonly ctx: MidiCommandContext;
    readonly notices: string[];
    /** 当前表（每次提交后自动应用补丁，模拟一次往返）。 */
    current(): MidiNote[];
}

function harness(initial: readonly MidiNote[]): Harness {
    let table = [...initial];
    const notices: string[] = [];
    const ctx = {
        baseNotes: () => table,
        commitOps: async (ops: readonly MidiEditOp[]) => {
            table = applyMidiOpsLocally(table, [...ops]) ?? table;
            return true;
        },
        grid: GRID,
        itemWindow: WINDOW,
        itemBounds: BOUNDS,
        showNotice: (text: string) => notices.push(text),
        t: (key: string) => key,
    } as unknown as MidiCommandContext;
    return { ctx, notices, current: () => table };
}

describe("I21 一条写入漏斗：变换不越界", () => {
    it("微移到窗口之前被钉在窗口起点", async () => {
        const h = harness([note({ startSec: 2.1, endSec: 2.6 })]);
        await commitNotes(h.ctx, [note({ startSec: 1.975, endSec: 2.475 })], [0]);
        expect(h.current()[0]!.startSec).toBeCloseTo(2, 9);
        expect(h.current()[0]!.endSec).toBeCloseTo(2.475, 9);
        expect(h.notices).toContain("midi_notice_truncated");
    });

    it("连按 20 次 ← 之后起点不再减小", async () => {
        const h = harness([note({ startSec: 2.2, endSec: 2.6 })]);
        const step = GRID.stepSecAt(2.2);
        for (let index = 0; index < 20; index += 1) {
            const current = h.current()[0]!;
            await commitNotes(
                h.ctx,
                [{ ...current, startSec: current.startSec - step, endSec: current.endSec - step }],
                [0],
            );
        }
        expect(h.current()[0]!.startSec).toBeCloseTo(BOUNDS.startSec, 9);
    });

    it("时间伸缩越过末端时终点被夹到窗口末端", async () => {
        const h = harness([note({ startSec: 2.2, endSec: 2.6 })]);
        await commitNotes(h.ctx, [note({ startSec: 2.2, endSec: 9 })], [0]);
        expect(h.current()[0]!.endSec).toBeCloseTo(BOUNDS.endSec, 9);
        expect(h.notices.filter((text) => text === "midi_notice_truncated")).toHaveLength(1);
    });

    it("钉取永不丢弃：整枚越界的音符仍然在表里", async () => {
        const h = harness([note({ startSec: 2.2, endSec: 2.6 })]);
        await commitNotes(h.ctx, [note({ startSec: 0.1, endSec: 0.2 })], [0]);
        expect(h.current()).toHaveLength(1);
        expect(h.current()[0]!.startSec).toBeCloseTo(BOUNDS.startSec, 9);
    });

    it("未触及的音符原样保留（导入的越界素材不被悄悄挪动）", async () => {
        const outside = note({ startSec: 0.5, endSec: 1 });
        const h = harness([outside, note({ startSec: 2.5, endSec: 3 })]);
        await commitNotes(h.ctx, [outside, note({ startSec: 2.5, endSec: 3, velocity: 40 })], [1]);
        expect(h.current()[0]).toEqual(outside);
        expect(h.current()[1]!.velocity).toBe(40);
    });

    it("窗口内的变换不触发任何提示", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await commitNotes(h.ctx, [note({ startSec: 2.6, endSec: 3.1 })], [0]);
        expect(h.notices).toEqual([]);
    });
});

describe("I21 一条写入漏斗：插入仍然丢弃放不下的", () => {
    it("起点在窗口之前的音符被丢弃，放得下的留下", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await insertNotesAt(h.ctx, [
            note({ startSec: 1, endSec: 1.5, note: 61 }),
            note({ startSec: 3.2, endSec: 3.6, note: 62 }),
        ]);
        const notes = h.current();
        expect(notes).toHaveLength(2);
        expect(notes.map((entry) => entry.note)).toEqual([60, 62]);
        expect(h.notices).toContain("midi_notice_truncated");
    });

    it("全部放不下时只给一次「超出片段」提示，表不变", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await insertNotesAt(h.ctx, [note({ startSec: 0.1, endSec: 0.2, note: 61 })]);
        expect(h.current()).toHaveLength(1);
        expect(h.notices).toEqual(["midi_notice_beyond_item"]);
    });

    it("粘贴走的是 insert_notes（末尾追加），不是整表替换", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        const ops: MidiEditOp[] = [];
        const ctx = {
            ...h.ctx,
            commitOps: async (next: readonly MidiEditOp[]) => {
                ops.push(...next);
                return true;
            },
        } as unknown as MidiCommandContext;
        await insertNotesAt(ctx, [note({ startSec: 3.2, endSec: 3.6, note: 62 })]);
        expect(ops).toHaveLength(1);
        expect(ops[0]!.type).toBe("insert_notes");
    });
});
