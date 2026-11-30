/**
 * 手势状态机的单测。
 *
 * 每条用例对应一条**用户能看见的语义**，而不是实现细节：
 * 和弦拖动后不变形、越界时整组停、擦除去重、复制拖动插入的是副本。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    addErasedIndex,
    buildNoteIndex,
    buildOpsForNextNotes,
    diffNoteUpdates,
    indicesToSelection,
    minNoteLengthSec,
    normalizeIndices,
    normalizeContentRect,
    noteKey,
    noteId,
    notesDiffer,
    planCopyMoveNotes,
    planDrawNote,
    planDrawResize,
    planMoveNotes,
    planResizeNotes,
    planVelocity,
    primaryIndexOf,
    selectionToIndices,
} from "./midiEditorState";

function note(overrides: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 0,
        endSec: 0.5,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...overrides,
    };
}

/** 一个 C 大三和弦：起点各不相同，用来验证"吸附只作用在主音符"。 */
const CHORD: readonly MidiNote[] = [
    note({ startSec: 0.03, endSec: 0.53, note: 60 }),
    note({ startSec: 0.06, endSec: 0.56, note: 64 }),
    note({ startSec: 0.09, endSec: 0.59, note: 67 }),
];

describe("身份键与选区映射", () => {
    it("同一枚音符的身份键稳定，不同音符不撞键", () => {
        const a = note({ startSec: 1.5, note: 61 });
        expect(noteId(a)).toBe(noteId({ ...a }));
        expect(noteId(a)).not.toBe(noteId({ ...a, note: 62 }));
        expect(noteId(a)).not.toBe(noteId({ ...a, startSec: 1.6 }));
    });

    it("下标 → 选区 → 下标 往返一致", () => {
        const notes = [note({ startSec: 0 }), note({ startSec: 1 }), note({ startSec: 2 })];
        const selection = indicesToSelection(notes, [0, 2]);
        expect(selection.size).toBe(2);
        expect(selectionToIndices(notes, selection)).toEqual([0, 2]);
    });

    it("删除前面的音符后，剩下的选区仍指向同一批音符（下标平移不丢选区）", () => {
        const notes = [note({ startSec: 0 }), note({ startSec: 1 }), note({ startSec: 2 })];
        const selection = indicesToSelection(notes, [1, 2]);
        const afterRemoval = [notes[1]!, notes[2]!];
        expect(selectionToIndices(afterRemoval, selection)).toEqual([0, 1]);
    });

    it("buildNoteIndex 用“值 + 同值序号”区分完全重复的音符", () => {
        const notes = [note({ startSec: 0 }), note({ startSec: 0 })];
        const map = buildNoteIndex(notes);
        // 两枚逐字段相同的音符必须各有一个键：共用键会让“选中第二枚”变成不可能。
        expect(map.size).toBe(2);
        expect(map.get(noteKey(notes, 0))).toBe(0);
        expect(map.get(noteKey(notes, 1))).toBe(1);
        // 值键本身仍然相同（noteId 不含序号）。
        expect(noteId(notes[0]!)).toBe(noteId(notes[1]!));
        expect(noteKey(notes, 0)).not.toBe(noteKey(notes, 1));
    });

    it("删除第一枚重复音符后，第二枚的键收敛为 #0", () => {
        const notes = [note({ startSec: 0 }), note({ startSec: 0 })];
        const second = noteKey(notes, 1);
        const afterRemoval = [notes[1]!];
        // 选区按“值 + 序号”收敛：它指的是“这个值的第 1 枚”，删掉 #0 之后
        // 剩下的那一枚现在就是第 0 枚 —— 于是旧键自然失效，不会指到别的音符。
        expect(noteKey(afterRemoval, 0)).not.toBe(second);
        expect(noteKey(afterRemoval, 0).endsWith("#0")).toBe(true);
    });

    it("normalizeIndices 去重、排序、过滤越界", () => {
        expect(normalizeIndices([2, 0, 2, -1, 9], 3)).toEqual([0, 2]);
        expect(normalizeIndices([1.5], 3)).toEqual([]);
    });

    it("主音符是选区里最早开始的那一枚", () => {
        expect(primaryIndexOf(CHORD, [0, 1, 2])).toBe(0);
        expect(primaryIndexOf(CHORD, [2, 1])).toBe(1);
        expect(primaryIndexOf(CHORD, [])).toBe(-1);
    });
});

describe("移动", () => {
    it("吸附作用在主音符上：和弦整体平移，内部相对位置不变", () => {
        // 主音符 0.03s，向右拖 0.05s → 0.08s，网格 1/4（0.25s @ 120bpm 不适用）
        // 这里用 0.1s 网格：0.03 + 0.05 = 0.08 → 吸附到 0.1
        const plan = planMoveNotes({
            base: CHORD,
            indices: [0, 1, 2],
            primaryIndex: 0,
            dxPx: 50,
            dyPx: 0,
            pxPerSec: 1000,
            rowHeightPx: 12,
            gridSec: 0.1,
            snapEnabled: true,
        });
        expect(plan).not.toBeNull();
        const delta = plan!.deltaSec;
        expect(delta).toBeCloseTo(0.07, 9); // 0.1 - 0.03
        const gaps = [
            plan!.notes[1]!.startSec - plan!.notes[0]!.startSec,
            plan!.notes[2]!.startSec - plan!.notes[1]!.startSec,
        ];
        expect(gaps[0]).toBeCloseTo(0.03, 9);
        expect(gaps[1]).toBeCloseTo(0.03, 9);
    });

    it("关掉吸附时按像素精确平移", () => {
        const plan = planMoveNotes({
            base: CHORD,
            indices: [0],
            primaryIndex: 0,
            dxPx: 33,
            dyPx: 0,
            pxPerSec: 100,
            rowHeightPx: 12,
            gridSec: 0.1,
            snapEnabled: false,
        });
        expect(plan!.deltaSec).toBeCloseTo(0.33, 9);
    });

    it("纵向按行高取整，音高写成整数", () => {
        const plan = planMoveNotes({
            base: [note({ note: 60.37 })],
            indices: [0],
            primaryIndex: 0,
            dxPx: 0,
            dyPx: -24,
            pxPerSec: 100,
            rowHeightPx: 12,
            gridSec: 0.1,
            snapEnabled: false,
        });
        expect(plan!.deltaPitch).toBe(2);
        expect(plan!.notes[0]!.note).toBe(62);
        expect(Number.isInteger(plan!.notes[0]!.note)).toBe(true);
    });

    it("越界时整组停：不逐个夹紧（和弦不变形）", () => {
        const low = [note({ startSec: 0.1, note: 1 }), note({ startSec: 0.2, note: 5 })];
        const plan = planMoveNotes({
            base: low,
            indices: [0, 1],
            primaryIndex: 0,
            dxPx: 0,
            dyPx: 120, // 向下 10 行
            pxPerSec: 100,
            rowHeightPx: 12,
            gridSec: 0.1,
            snapEnabled: false,
        });
        // 最低音 1 只能降到 0，因此整组只降 1
        expect(plan!.deltaPitch).toBe(-1);
        expect(plan!.notes[0]!.note).toBe(0);
        expect(plan!.notes[1]!.note).toBe(4);
    });

    it("左边界同理：整组停在 0", () => {
        const plan = planMoveNotes({
            base: [note({ startSec: 0.1 }), note({ startSec: 0.5 })],
            indices: [0, 1],
            primaryIndex: 0,
            dxPx: -1000,
            dyPx: 0,
            pxPerSec: 100,
            rowHeightPx: 12,
            gridSec: 0.1,
            snapEnabled: false,
        });
        expect(plan!.notes[0]!.startSec).toBeCloseTo(0, 9);
        expect(plan!.notes[1]!.startSec).toBeCloseTo(0.4, 9);
    });

    it("没有可移动的音符时返回 null", () => {
        expect(
            planMoveNotes({
                base: CHORD,
                indices: [],
                primaryIndex: -1,
                dxPx: 10,
                dyPx: 0,
                pxPerSec: 100,
                rowHeightPx: 12,
                gridSec: 0.1,
                snapEnabled: true,
            }),
        ).toBeNull();
    });
});

describe("拉伸", () => {
    it("右缘拉伸不越过最小长度", () => {
        const plan = planResizeNotes({
            base: [note({ startSec: 1, endSec: 2 })],
            indices: [0],
            primaryIndex: 0,
            edge: "right",
            dxPx: -10000,
            pxPerSec: 100,
            gridSec: 0.5,
            snapEnabled: false,
        });
        expect(plan!.notes[0]!.endSec).toBeGreaterThan(plan!.notes[0]!.startSec);
        expect(plan!.notes[0]!.endSec - plan!.notes[0]!.startSec).toBeCloseTo(
            minNoteLengthSec(0.5),
            9,
        );
    });

    it("左缘拉伸不会越过右缘，也不会到负时间", () => {
        const plan = planResizeNotes({
            base: [note({ startSec: 1, endSec: 1.2 })],
            indices: [0],
            primaryIndex: 0,
            edge: "left",
            dxPx: -10000,
            pxPerSec: 100,
            gridSec: 0.1,
            snapEnabled: false,
        });
        expect(plan!.notes[0]!.startSec).toBeGreaterThanOrEqual(0);
        expect(plan!.notes[0]!.startSec).toBeLessThan(plan!.notes[0]!.endSec);
    });

    it("左缘吸附到网格", () => {
        const plan = planResizeNotes({
            base: [note({ startSec: 0.31, endSec: 2 })],
            indices: [0],
            primaryIndex: 0,
            edge: "left",
            dxPx: 2,
            pxPerSec: 100,
            gridSec: 0.25,
            snapEnabled: true,
        });
        // 0.31 + 0.02 = 0.33 → 最近格点是 0.25（1.32 舍入到 1）
        expect(plan!.notes[0]!.startSec).toBeCloseTo(0.25, 9);
    });
});

describe("绘制", () => {
    it("长度默认一个网格步长，音高取整并夹紧", () => {
        const created = planDrawNote({
            startSec: 0.3,
            pitch: 60.6,
            gridSec: 0.25,
            velocity: 100,
            channel: 3,
            snapEnabled: true,
        });
        expect(created.startSec).toBeCloseTo(0.25, 9);
        expect(created.endSec - created.startSec).toBeCloseTo(0.25, 9);
        expect(created.note).toBe(61);
        expect(created.channel).toBe(3);
    });

    it("不吸附时保留精确位置", () => {
        const created = planDrawNote({
            startSec: 0.313,
            pitch: 60,
            gridSec: 0.25,
            velocity: 100,
            channel: 0,
            snapEnabled: false,
        });
        expect(created.startSec).toBeCloseTo(0.313, 9);
    });

    it("拖长时终点不小于最小长度", () => {
        const created = planDrawNote({
            startSec: 1,
            pitch: 60,
            gridSec: 0.25,
            velocity: 100,
            channel: 0,
            snapEnabled: true,
        });
        const stretched = planDrawResize(created, 0.2, 0.25, true);
        expect(stretched.endSec).toBeGreaterThan(stretched.startSec);
    });

    it("音高与力度/通道都被夹到合法范围", () => {
        const created = planDrawNote({
            startSec: 0,
            pitch: 200,
            gridSec: 0.25,
            velocity: 999,
            channel: 99,
            snapEnabled: false,
        });
        expect(created.note).toBe(127);
        expect(created.velocity).toBe(127);
        expect(created.channel).toBe(15);
    });
});

describe("擦除", () => {
    it("同一个下标只记一次", () => {
        const erased = new Set<number>();
        expect(addErasedIndex(erased, 3)).toBe(true);
        expect(addErasedIndex(erased, 3)).toBe(false);
        expect(erased.size).toBe(1);
    });

    it("非法下标不入集合", () => {
        const erased = new Set<number>();
        expect(addErasedIndex(erased, -1)).toBe(false);
        expect(addErasedIndex(erased, 1.5)).toBe(false);
        expect(erased.size).toBe(0);
    });
});

describe("力度", () => {
    it("相对模式保持整组的力度差", () => {
        const notes = [note({ velocity: 100 }), note({ velocity: 80 })];
        const next = planVelocity({
            base: notes,
            indices: [0, 1],
            primaryIndex: 0,
            value: 110,
            relative: true,
        });
        expect(next[0]!.velocity).toBe(110);
        expect(next[1]!.velocity).toBe(90);
    });

    it("绝对模式整组设为同值", () => {
        const notes = [note({ velocity: 100 }), note({ velocity: 80 })];
        const next = planVelocity({
            base: notes,
            indices: [0, 1],
            primaryIndex: 0,
            value: 40,
            relative: false,
        });
        expect(next.map((entry) => entry.velocity)).toEqual([40, 40]);
    });

    it("夹到 0..127", () => {
        const notes = [note({ velocity: 10 })];
        const next = planVelocity({
            base: notes,
            indices: [0],
            primaryIndex: 0,
            value: -50,
            relative: false,
        });
        expect(next[0]!.velocity).toBe(0);
    });
});

describe("复制拖动", () => {
    it("返回的是副本，原音符不动", () => {
        const base = [note({ startSec: 1, endSec: 2, note: 60 })];
        const copies = planCopyMoveNotes({
            base,
            indices: [0],
            primaryIndex: 0,
            dxPx: 100,
            dyPx: 0,
            pxPerSec: 100,
            rowHeightPx: 12,
            gridSec: 0.1,
            snapEnabled: false,
        });
        expect(copies).toHaveLength(1);
        expect(copies[0]!.startSec).toBeCloseTo(2, 9);
        expect(base[0]!.startSec).toBe(1);
    });
});

describe("提交补丁最小化", () => {
    it("长度不变时只发改动过的那几枚", () => {
        const base = [note({ startSec: 0 }), note({ startSec: 1 }), note({ startSec: 2 })];
        const next = [base[0]!, { ...base[1]!, note: 72 }, base[2]!];
        const ops = buildOpsForNextNotes(base, next);
        expect(ops).toHaveLength(1);
        expect(ops[0]!.type).toBe("update_notes");
        const updates = (ops[0] as { updates: Array<{ index: number }> }).updates;
        expect(updates.map((entry) => entry.index)).toEqual([1]);
    });

    it("没有任何改动时不发补丁", () => {
        const base = [note({ startSec: 0 })];
        expect(buildOpsForNextNotes(base, [base[0]!])).toEqual([]);
    });

    it("长度变化时退回 replace_notes", () => {
        const base = [note({ startSec: 0 }), note({ startSec: 1 })];
        const ops = buildOpsForNextNotes(base, [base[0]!]);
        expect(ops).toHaveLength(1);
        expect(ops[0]!.type).toBe("replace_notes");
    });

    it("diffNoteUpdates 忽略亚纳秒级浮点差", () => {
        const base = [note({ startSec: 1 })];
        const next = [{ ...base[0]!, startSec: 1 + 1e-12 }];
        expect(diffNoteUpdates(base, next)).toEqual([]);
        expect(notesDiffer(base[0], next[0])).toBe(false);
    });

    it("长度不一致时 notesDiffer 判为不同", () => {
        expect(notesDiffer(undefined, note())).toBe(true);
    });
});

describe("框选矩形归一化", () => {
    it("内容坐标的框选矩形从右下往左上也是正区间", () => {
        expect(normalizeContentRect({ sec: 4, pitch: 72 }, { sec: 1, pitch: 60 })).toEqual({
            startSec: 1,
            endSec: 4,
            lowPitch: 60,
            highPitch: 72,
        });
    });
});
