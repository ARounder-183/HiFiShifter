/**
 * 写入漏斗的**编辑域夹取**（I21）。
 *
 * 【为什么这组测试比任何一条命令的测试都重要】"边界只有一个真值"（I15）在
 * 上一轮只落实了一半：`insertNotesAt` 有夹取，而 `commitNextNotes` —— 所有变换的
 * 唯一漏斗 —— 没有。于是微移可以把音符推到编辑域之外（不可听、不可导出、画布上
 * 只是"更靠左"），时间伸缩可以越过末端。
 *
 * 这一组用**同一个夹具**（编辑域 [2, 4)）覆盖每一条写入路径。
 *
 * 【编辑域是谁】它是 `resolveTakeExtent` 的结果 —— take 的长度、音符首尾、取用
 * 窗口三者的并集，与画布画的是同一个区间（见文件末尾那组"编辑域是 take"）。
 * 它不是片段窗口：窗口只决定"播哪一段"。
 */
import { describe, expect, it } from "vitest";

import { createMidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { resolveMidiItemWindow } from "../../../features/midiEditor/itemWindow";
import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { applyMidiOpsLocally } from "./midiEditorState";
import type { MidiItemBounds } from "./midiItemBounds";
import { commitNotes, insertNotesAt, type MidiCommandContext } from "./midiCommandActions";

/** 夹具：片段从源域 2s 开始、长 2s（窗口 [2, 4)），take 也只有 2s。 */
const WINDOW = resolveMidiItemWindow({
    startSec: 0,
    lengthSec: 2,
    sourceStartSec: 2,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
});

/** 编辑域 = take 的范围（与画布同一个数，来自 `resolveTakeExtent`）。 */
const BOUNDS: MidiItemBounds = { startSec: 2, endSec: 4 };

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

function harness(initial: readonly MidiNote[], bounds: MidiItemBounds = BOUNDS): Harness {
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
        editBounds: bounds,
        showNotice: (text: string) => notices.push(text),
        t: (key: string) => key,
    } as unknown as MidiCommandContext;
    return { ctx, notices, current: () => table };
}

describe("I21 一条写入漏斗：变换不越界", () => {
    it("微移到编辑域之前被钉在编辑域起点", async () => {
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

    it("时间伸缩越过末端时终点被夹到编辑域末端", async () => {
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

    it("编辑域内的变换不触发任何提示", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await commitNotes(h.ctx, [note({ startSec: 2.6, endSec: 3.1 })], [0]);
        expect(h.notices).toEqual([]);
    });
});

describe("I21 一条写入漏斗：插入仍然丢弃放不下的", () => {
    it("起点在编辑域之前的音符被丢弃，放得下的留下", async () => {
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

/*
 * ★ 编辑域是 **take**，不是片段取用窗口（§16）。
 *
 * 现场症状：Slip 过的片段（take 10 s，只取用 [2, 4)）里，8 s 处那枚音符看得见、
 * 选得中、拖得动 —— 松手却被钉回 4 s。用户的操作被一个**看不见的窗口**拒绝，
 * 而画布从没画过那条线。
 */
describe("★ 编辑域是 take：窗口之外的内容仍然可编辑", () => {
    /** take [0, 10)，片段只取用 [2, 4)。 */
    const TAKE: MidiItemBounds = { startSec: 0, endSec: 10 };

    it("窗口之外的音符拖动后停在落点（不被拉回窗口末端）", async () => {
        const h = harness([note({ startSec: 8, endSec: 8.5 })], TAKE);
        await commitNotes(h.ctx, [note({ startSec: 8.25, endSec: 8.75 })], [0]);
        expect(h.current()[0]!.startSec).toBeCloseTo(8.25, 9);
        expect(h.current()[0]!.endSec).toBeCloseTo(8.75, 9);
        expect(h.notices).toEqual([]);
    });

    it("窗口之外仍然可以新建音符（画布看得见就画得下）", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })], TAKE);
        await insertNotesAt(h.ctx, [note({ startSec: 9, endSec: 9.5, note: 67 })]);
        expect(h.current().map((entry) => entry.note)).toEqual([60, 67]);
        expect(h.notices).toEqual([]);
    });

    it("take 之外的那一步仍然被钉住（边界还在，只是搬到了 take 上）", async () => {
        const h = harness([note({ startSec: 9.5, endSec: 9.9 })], TAKE);
        await commitNotes(h.ctx, [note({ startSec: 12, endSec: 12.4 })], [0]);
        const pinned = h.current()[0]!;
        // 钉在末端：终点正好是 take 的末端，起点让出最后一格最小长度。
        expect(pinned.endSec).toBeCloseTo(TAKE.endSec, 9);
        expect(pinned.startSec).toBeLessThan(TAKE.endSec);
        expect(h.notices).toContain("midi_notice_truncated");
    });

    it("窗口右边之外插入也照样进表（不再报「超出片段」）", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })], TAKE);
        await insertNotesAt(h.ctx, [note({ startSec: 7, endSec: 7.5, note: 62 })]);
        expect(h.current()).toHaveLength(2);
        expect(h.notices).toEqual([]);
    });
});
