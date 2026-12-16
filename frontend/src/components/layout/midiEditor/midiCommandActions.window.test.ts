/**
 * 写入漏斗的**时间范围夹取**（I21 / I99）。
 *
 * 【为什么这组测试比任何一条命令的测试都重要】所有音符写入（11 条变换 + 5 个对话框 +
 * 检查器 + 3 条插入路径）都经过同一对函数：`pinNotesToTimeRange`（变换：**永不丢弃**）
 * 与 `clampNotesToTimeRange`（插入：放不下的丢掉）。
 *
 * # 边界只有 [0, 24 小时]
 *
 * 这里曾经有一条"编辑域"：`[0, canvasLengthSec]`，而画布长度是
 * max(内容, 工程, 4 小节) + 1 小节 —— 用户没设过它，它还会跟着工程里别的片段变。
 * 于是"把音符拖到内容之外"被一个派生的数拒绝了，提示是「超出可编辑范围」。
 *
 * 现在唯一的上界是 `MIDI_TIME_MAX_SEC`（物理上限）。内容长度是**结果**：
 * 音符拖到哪里，`normalize()` 就把内容长度抬到那里。
 */
import { describe, expect, it } from "vitest";

import { createMidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { resolveClipConsumption } from "../../../features/timeline/clipConsumption";
import { MIDI_TIME_MAX_SEC } from "../../../features/midiEditor/takeLength";
import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { applyMidiOpsLocally } from "./midiEditorState";
import { commitNotes, insertNotesAt, type MidiCommandContext } from "./midiCommandActions";

/** 片段从源域 2s 开始、长 2s（窗口 [2, 4)）。窗口**不是**编辑边界。 */
const WINDOW = resolveClipConsumption({
    startSec: 0,
    lengthSec: 2,
    sourceStartSec: 2,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
});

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
        consumption: WINDOW,
        takeLengthSec: 2,
        showNotice: (text: string) => notices.push(text),
        t: (key: string) => key,
    } as unknown as MidiCommandContext;
    return { ctx, notices, current: () => table };
}

describe("变换：永不丢弃，只钉到 [0, 24h]", () => {
    it("推到 0 之前被钉在 0", async () => {
        const h = harness([note({ startSec: 0.1, endSec: 0.6 })]);
        await commitNotes(h.ctx, [note({ startSec: -0.025, endSec: 0.475 })], [0]);
        expect(h.current()[0]!.startSec).toBeCloseTo(0, 9);
        expect(h.current()[0]!.endSec).toBeCloseTo(0.475, 9);
        expect(h.notices).toContain("midi_notice_truncated");
    });

    it("连按 20 次 ← 之后起点不再减小", async () => {
        const h = harness([note({ startSec: 0.2, endSec: 0.6 })]);
        const step = GRID.stepSecAt(0.2);
        for (let index = 0; index < 20; index += 1) {
            const current = h.current()[0]!;
            await commitNotes(
                h.ctx,
                [{ ...current, startSec: current.startSec - step, endSec: current.endSec - step }],
                [0],
            );
        }
        expect(h.current()[0]!.startSec).toBeCloseTo(0, 9);
    });

    it("时间伸缩越过 24 小时时终点被夹到物理上限", async () => {
        const h = harness([note({ startSec: 2.2, endSec: 2.6 })]);
        await commitNotes(h.ctx, [note({ startSec: 2.2, endSec: MIDI_TIME_MAX_SEC + 100 })], [0]);
        expect(h.current()[0]!.endSec).toBeCloseTo(MIDI_TIME_MAX_SEC, 9);
        expect(h.notices.filter((text) => text === "midi_notice_truncated")).toHaveLength(1);
    });

    it("钉取永不丢弃：整枚越界的音符仍然在表里", async () => {
        const h = harness([note({ startSec: 2.2, endSec: 2.6 })]);
        await commitNotes(h.ctx, [note({ startSec: -3, endSec: -2.9 })], [0]);
        expect(h.current()).toHaveLength(1);
        expect(h.current()[0]!.startSec).toBeCloseTo(0, 9);
    });

    it("未触及的音符原样保留（导入的越界素材不被悄悄挪动）", async () => {
        const outside = note({ startSec: -1, endSec: -0.5 });
        const h = harness([outside, note({ startSec: 2.5, endSec: 3 })]);
        await commitNotes(h.ctx, [outside, note({ startSec: 2.5, endSec: 3, velocity: 40 })], [1]);
        expect(h.current()[0]).toEqual(outside);
        expect(h.current()[1]!.velocity).toBe(40);
    });

    it("**内容长度之外**的落点不被改写：它只是内容变长了", async () => {
        /*
         * 这条是问题 5 的回归钉：take 的内容长度是 2 秒（harness 的 takeLengthSec），
         * 而把音符拖到 8 秒必须**原样落库** —— 后端 normalize() 随后把内容长度抬到
         * 8 秒。旧实现会把它钉回"画布末端"（内容 + 1 小节）并弹一句「超出可编辑范围」。
         */
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await commitNotes(h.ctx, [note({ startSec: 8, endSec: 8.5 })], [0]);
        expect(h.current()[0]!.startSec).toBeCloseTo(8, 9);
        expect(h.current()[0]!.endSec).toBeCloseTo(8.5, 9);
        expect(h.notices).toEqual([]);
    });

    it("范围之内的变换不触发任何提示", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await commitNotes(h.ctx, [note({ startSec: 2.6, endSec: 3.1 })], [0]);
        expect(h.notices).toEqual([]);
    });
});

describe("插入：放不下的丢掉，放得下的一枚不丢", () => {
    it("起点在 0 之前的音符被丢弃，其余留下", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await insertNotesAt(h.ctx, [
            note({ startSec: -1, endSec: -0.5, note: 61 }),
            note({ startSec: 3.2, endSec: 3.6, note: 62 }),
            note({ startSec: 9, endSec: 9.4, note: 63 }),
        ]);
        const notes = h.current();
        expect(notes.map((entry) => entry.note)).toEqual([60, 62, 63]);
        expect(h.notices).toContain("midi_notice_truncated");
    });

    it("全部放不下时只给一次提示，表不变", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await insertNotesAt(h.ctx, [note({ startSec: -1, endSec: -0.9, note: 61 })]);
        expect(h.current()).toHaveLength(1);
        expect(h.notices).toEqual(["midi_notice_truncated"]);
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
 * ★ 内容长度**不是**编辑墙（问题 5）。
 *
 * 现场症状：把音符一路向右拖，画面到"内容 + 1 小节"就停住，再拖只会把音符压扁；
 * 在内容末端之外双击新建，回答是「超出可编辑范围」。用户的操作被一个**他自己
 * 从来没设过**的数拒绝，而画布上那条线也不存在。
 */
describe("★ 内容长度是结果，不是墙", () => {
    it("内容长度之外画音符：进表，不提示", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await insertNotesAt(h.ctx, [note({ startSec: 30, endSec: 30.5, note: 67 })]);
        expect(h.current().map((entry) => entry.note)).toEqual([60, 67]);
        expect(h.notices).toEqual([]);
    });

    it("内容长度之外拖音符：停在落点", async () => {
        const h = harness([note({ startSec: 2.5, endSec: 3 })]);
        await commitNotes(h.ctx, [note({ startSec: 42, endSec: 42.5 })], [0]);
        expect(h.current()[0]!.startSec).toBeCloseTo(42, 9);
        expect(h.notices).toEqual([]);
    });

    it("片段取用窗口之外的内容同样可编辑（窗口只决定播哪一段）", async () => {
        const h = harness([note({ startSec: 8, endSec: 8.5 })]);
        await commitNotes(h.ctx, [note({ startSec: 8.25, endSec: 8.75 })], [0]);
        expect(h.current()[0]!.startSec).toBeCloseTo(8.25, 9);
        expect(h.notices).toEqual([]);
    });
});
