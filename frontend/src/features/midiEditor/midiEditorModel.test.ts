/**
 * MIDI 编辑器里"整批音符"的四个纯函数：复制、粘贴、重复、微移。
 *
 * 【要钉死什么】
 * 1. 剪贴板以**最早起点为 0** 存放 —— 跨片段粘贴时音符之间的相对位置不能变；
 * 2. 粘贴/重复只做整体平移，力度、通道、静音位、释放力度一律原样带过去；
 * 3. 重复的位移至少 1ms（否则副本与原件完全重合，看上去像"什么都没发生"）；
 * 4. 微移**整批拒绝**越界：任一枚移出 0..127 就返回 null，不允许把越界的那枚夹到边上
 *    （那会把和弦压成同音）。
 */
import { expect, test } from "vitest";

import {
    copyNotesRelative,
    duplicateNotes,
    nudgeNotes,
    pasteNotesRelative,
} from "./midiEditorModel";
import type { MidiNote } from "./types";

function note(patch: Partial<MidiNote> = {}): MidiNote {
    return {
        startSec: 1,
        endSec: 2,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
        ...patch,
    };
}

test("copyNotesRelative 把最早起点归零并保持相对位置", () => {
    const notes = [
        note({ startSec: 4, endSec: 5, note: 60 }),
        note({ startSec: 6, endSec: 7, note: 64, velocity: 80, channel: 3 }),
        note({ startSec: 99, endSec: 100, note: 67 }),
    ];
    const clipboard = copyNotesRelative(notes, [0, 1]);
    expect(clipboard).toHaveLength(2);
    expect(clipboard[0]!.startSec).toBeCloseTo(0, 9);
    expect(clipboard[0]!.endSec).toBeCloseTo(1, 9);
    expect(clipboard[1]!.startSec).toBeCloseTo(2, 9);
    expect(clipboard[1]!.note).toBe(64);
    expect(clipboard[1]!.velocity).toBe(80);
    expect(clipboard[1]!.channel).toBe(3);
});

test("copyNotesRelative 对空选区与越界下标返回空表", () => {
    expect(copyNotesRelative([note()], [])).toEqual([]);
    expect(copyNotesRelative([note()], [5])).toEqual([]);
});

test("pasteNotesRelative 整体平移到锚点，负锚点夹到 0", () => {
    const clipboard = [note({ startSec: 0, endSec: 0.5 }), note({ startSec: 1, endSec: 1.5 })];
    const pasted = pasteNotesRelative(clipboard, 8);
    expect(pasted.map((entry) => entry.startSec)).toEqual([8, 9]);
    expect(pasted.map((entry) => entry.endSec)).toEqual([8.5, 9.5]);
    const clamped = pasteNotesRelative(clipboard, -4);
    expect(clamped[0]!.startSec).toBe(0);
    expect(clamped[1]!.startSec).toBe(1);
});

test("duplicateNotes 按给定位移复制，位移过小时至少 1ms", () => {
    const notes = [note({ startSec: 2, endSec: 3 }), note({ startSec: 5, endSec: 6, note: 62 })];
    const moved = duplicateNotes(notes, [0, 1], 4);
    expect(moved.map((entry) => entry.startSec)).toEqual([6, 9]);
    expect(moved.map((entry) => entry.note)).toEqual([60, 62]);
    const tiny = duplicateNotes(notes, [0], 0);
    expect(tiny[0]!.startSec).toBeCloseTo(2.001, 9);
});

test("nudgeNotes 同时移时间与音高，未选中的音符原样返回", () => {
    const notes = [note({ startSec: 1, endSec: 2, note: 60 }), note({ startSec: 9, note: 72 })];
    const next = nudgeNotes(notes, [0], 0.5, 2);
    expect(next).not.toBeNull();
    expect(next![0]!.startSec).toBeCloseTo(1.5, 9);
    expect(next![0]!.endSec).toBeCloseTo(2.5, 9);
    expect(next![0]!.note).toBe(62);
    expect(next![1]).toBe(notes[1]);
});

test("nudgeNotes 起点夹在 0，音高越界整批拒绝", () => {
    const notes = [note({ startSec: 0.1, endSec: 0.2, note: 0 })];
    const clamped = nudgeNotes(notes, [0], -1, 0);
    expect(clamped![0]!.startSec).toBe(0);
    expect(nudgeNotes(notes, [0], 0, -1)).toBeNull();
    expect(nudgeNotes([note({ note: 127 })], [0], 0, 1)).toBeNull();
    expect(nudgeNotes(notes, [], 1, 1)).not.toBeNull();
});
