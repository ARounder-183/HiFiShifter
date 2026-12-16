/**
 * `midiNoteIdentity` 的五条不变量。
 *
 * 这些断言看起来像"字符串拼接的细节"，实际钉的是**用户能看见的语义**：
 * 两枚完全相同的音符能不能分别选中、删掉其中一枚之后选区还指不指着剩下那枚。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    handleAt,
    handlesOfIndices,
    indicesOfHandles,
    noteHandles,
    remapHandles,
    type MidiNoteHandle,
} from "./midiNoteIdentity";

function note(overrides: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 1,
        endSec: 1.5,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...overrides,
    };
}

/** 一枚三音和弦（同起点、不同音高）：最常用的"下标与身份不同步"的场景。 */
const CHORD: readonly MidiNote[] = [
    note({ startSec: 0, endSec: 1, note: 60 }),
    note({ startSec: 0, endSec: 1, note: 64 }),
    note({ startSec: 0, endSec: 1, note: 67 }),
];

describe("I1 · 两种算法对同一下标给出同一个 handle", () => {
    it("逐下标一致（和弦 + 重复音符 + 乱序起点）", () => {
        const tables: Array<readonly MidiNote[]> = [
            CHORD,
            [],
            [note()],
            [note({ startSec: 2 }), note({ startSec: 0 }), note({ startSec: 2 })],
            [note(), note(), note({ note: 62 }), note()],
        ];
        for (const notes of tables) {
            const all = noteHandles(notes);
            expect(all).toHaveLength(notes.length);
            notes.forEach((_entry, index) => {
                expect(handleAt(notes, index)).toBe(all[index]);
            });
        }
    });

    it("越界下标返回 null，不抛", () => {
        expect(handleAt(CHORD, 3)).toBeNull();
        expect(handleAt(CHORD, -1)).toBeNull();
        expect(handleAt([], 0)).toBeNull();
    });
});

describe("I2 · 逐字段相同的两枚音符得到不同的 handle", () => {
    it("同值音符按出现顺序拿到 #0 / #1", () => {
        const notes = [note(), note()];
        const handles = noteHandles(notes);
        expect(handles[0]).not.toBe(handles[1]);
        expect(handles[0]!.endsWith("#0")).toBe(true);
        expect(handles[1]!.endsWith("#1")).toBe(true);
        // 前缀（值键）必须相同 —— 序号是唯一的区别。
        expect(handles[0]!.slice(0, handles[0]!.lastIndexOf("#"))).toBe(
            handles[1]!.slice(0, handles[1]!.lastIndexOf("#")),
        );
    });

    it("值键只看起点 / 终点 / 音高 / 通道（力度不同仍算同一个值）", () => {
        const handles = noteHandles([note(), note({ velocity: 40 }), note({ note: 61 })]);
        const base = (handle: string) => handle.slice(0, handle.lastIndexOf("#"));
        // 力度不进值键：前两枚是同值的第 0 / 第 1 枚。
        expect(base(handles[0]!)).toBe(base(handles[1]!));
        // 音高进值键：第三枚是另一个值。
        expect(base(handles[2]!)).not.toBe(base(handles[0]!));
    });

    it("1e-9 的浮点抖动被 6 位小数吸收（同一个值，不同序号）", () => {
        const jitter = noteHandles([note({ startSec: 1 }), note({ startSec: 1 + 1e-9 })]);
        const base = (handle: string) => handle.slice(0, handle.lastIndexOf("#"));
        expect(base(jitter[0]!)).toBe(base(jitter[1]!));
        expect(jitter[0]).not.toBe(jitter[1]);
    });
});

describe("I3 · 下标 → handle → 下标 是恒等变换", () => {
    it("去重升序后与原下标一致", () => {
        const cases: number[][] = [[], [0], [2, 0], [0, 1, 2], [1, 1, 2]];
        for (const indices of cases) {
            const handles = handlesOfIndices(CHORD, indices);
            const round = indicesOfHandles(CHORD, handles);
            const expected = [...new Set(indices)].sort((a, b) => a - b);
            expect(round).toEqual(expected);
        }
    });

    it("重复音符的两个下标各自映射到不同的 handle", () => {
        const notes = [note(), note()];
        const handles = handlesOfIndices(notes, [0, 1]);
        expect(handles.size).toBe(2);
        expect(indicesOfHandles(notes, handles)).toEqual([0, 1]);
    });
});

describe("I4 · 删掉同值音符里的第一枚，选区收敛到剩下那枚", () => {
    it("handle 从 #1 变成 #0，remapHandles 保留它", () => {
        const before = [note(), note()];
        const selected = handlesOfIndices(before, [1]);
        expect([...selected][0]!.endsWith("#1")).toBe(true);

        const after = [before[1]!];
        expect(noteHandles(after)[0]!.endsWith("#0")).toBe(true);
        const kept = remapHandles(after, selected);
        expect(kept.size).toBe(1);
        expect(kept.has(noteHandles(after)[0]!)).toBe(true);
        // 收敛之后必须仍然指着"该值的第 0 枚"，而不是空集。
        expect(indicesOfHandles(after, kept)).toEqual([0]);
    });

    it("值键整个消失时选区清空（不指到别的音符上）", () => {
        const before = [note(), note({ note: 62 })];
        const selected = handlesOfIndices(before, [0]);
        const after = [before[1]!];
        expect(remapHandles(after, selected).size).toBe(0);
    });

    it("同一份表上 remapHandles 是恒等变换（撤销不该动选区）", () => {
        const selected = handlesOfIndices(CHORD, [0, 2]);
        expect([...remapHandles(CHORD, selected)].sort()).toEqual([...selected].sort());
    });
});

describe("I5 · 空表与坏输入不抛", () => {
    it("空表 / 空集合 / 越界一律返回空", () => {
        expect(noteHandles([])).toEqual([]);
        expect(indicesOfHandles([], new Set<MidiNoteHandle>())).toEqual([]);
        expect(handlesOfIndices([], [0, 1]).size).toBe(0);
        expect(remapHandles([], new Set<MidiNoteHandle>()).size).toBe(0);
        expect(indicesOfHandles(CHORD, new Set<MidiNoteHandle>())).toEqual([]);
        // 越界下标被忽略，不产生 undefined 键。
        const handles = handlesOfIndices(CHORD, [-1, 9, 1]);
        expect(handles.size).toBe(1);
        expect(indicesOfHandles(CHORD, handles)).toEqual([1]);
    });
});
