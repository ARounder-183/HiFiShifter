/**
 * 选择命令与三个变换的纯函数契约（node，无 DOM）。
 *
 * 【为什么单独一个文件】它们与手势状态机没有共享状态：一个是"哪些下标被选中"，
 * 另一个是"选中的那些怎么改"。分开之后，每条的失败都能直接指向一条用户语义，
 * 而不是埋在一份 400 行的状态机测试里。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    humanizeNotes,
    indicesByChannel,
    indicesByLength,
    indicesByPitch,
    indicesByVelocity,
    invertIndices,
    MIDI_HUMANIZE_SEED,
    removeOverlaps,
    reverseNotes,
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

describe("选择命令", () => {
    const notes: readonly MidiNote[] = [
        note({ startSec: 0, note: 60, channel: 0 }),
        note({ startSec: 1, note: 64, channel: 0 }),
        note({ startSec: 2, note: 60, channel: 3 }),
        note({ startSec: 3, note: 67, channel: 3 }),
    ];

    it("selectSamePitch 选中所有同音高（含不同通道）", () => {
        expect(indicesByPitch(notes, [60])).toEqual([0, 2]);
        expect(indicesByPitch(notes, [60, 67])).toEqual([0, 2, 3]);
    });

    it("selectChannel 选中所有同通道（含不同音高）", () => {
        expect(indicesByChannel(notes, [3])).toEqual([2, 3]);
        expect(indicesByChannel(notes, [0])).toEqual([0, 1]);
    });

    it("空集合不选中任何音符（不是选中全部）", () => {
        expect(indicesByPitch(notes, [])).toEqual([]);
        expect(indicesByChannel(notes, [])).toEqual([]);
        expect(indicesByVelocity(notes, [])).toEqual([]);
        expect(indicesByLength(notes, [])).toEqual([]);
    });

    it("selectSameVelocity 按整数力度选中（绘制路径上可能是浮点）", () => {
        const withVelocity: readonly MidiNote[] = [
            note({ startSec: 0, velocity: 96 }),
            note({ startSec: 1, velocity: 96.4 }),
            note({ startSec: 2, velocity: 40 }),
        ];
        expect(indicesByVelocity(withVelocity, [96])).toEqual([0, 1]);
        expect(indicesByVelocity(withVelocity, [40])).toEqual([2]);
        // 非法值既不匹配也不崩。
        expect(indicesByVelocity(withVelocity, [Number.NaN])).toEqual([]);
    });

    it("selectSameLength 按 1ms 容差选中（同一时值在不同网格下会差最后几位）", () => {
        const withLength: readonly MidiNote[] = [
            note({ startSec: 0, endSec: 0.25 }),
            note({ startSec: 1, endSec: 1.2500001 }),
            note({ startSec: 2, endSec: 2.5 }),
        ];
        expect(indicesByLength(withLength, [0.25])).toEqual([0, 1]);
        expect(indicesByLength(withLength, [0.5])).toEqual([2]);
        expect(indicesByLength(withLength, [Number.NaN])).toEqual([]);
    });

    it("invertSelection 是全表减选区，且返回升序", () => {
        expect(invertIndices(4, [0, 2])).toEqual([1, 3]);
        expect(invertIndices(4, [])).toEqual([0, 1, 2, 3]);
        expect(invertIndices(4, [0, 1, 2, 3])).toEqual([]);
        // 越界 / 重复下标被忽略，不会把反选算成"少一个"。
        expect(invertIndices(3, [-1, 1, 1, 9])).toEqual([0, 2]);
    });
});

describe("人性化", () => {
    const notes: readonly MidiNote[] = [
        note({ startSec: 1, endSec: 1.5, velocity: 100 }),
        note({ startSec: 2, endSec: 2.5, velocity: 40 }),
        note({ startSec: 3, endSec: 3.5, velocity: 127 }),
    ];

    it("同一个种子重复执行得到逐位相同的结果", () => {
        const args = {
            notes,
            indices: [0, 1, 2],
            velocityRange: 20,
            timingRangeSec: 0.02,
            seed: MIDI_HUMANIZE_SEED,
        };
        expect(humanizeNotes(args)).toEqual(humanizeNotes(args));
    });

    it("力度与时间都不超过给定半径，且未选中的音符原样保留", () => {
        const next = humanizeNotes({
            notes,
            indices: [0, 1],
            velocityRange: 20,
            timingRangeSec: 0.02,
            seed: MIDI_HUMANIZE_SEED,
        });
        for (const index of [0, 1]) {
            expect(Math.abs(next[index]!.velocity - notes[index]!.velocity)).toBeLessThanOrEqual(
                20,
            );
            expect(Math.abs(next[index]!.startSec - notes[index]!.startSec)).toBeLessThanOrEqual(
                0.02 + 1e-12,
            );
            // 长度不因人化而改变（起点与终点同移）。
            expect(next[index]!.endSec - next[index]!.startSec).toBeCloseTo(
                notes[index]!.endSec - notes[index]!.startSec,
                9,
            );
        }
        expect(next[2]).toBe(notes[2]);
    });

    it("力度夹在 1..127（0 是 note-off，不是很轻的音）", () => {
        const loud = [note({ velocity: 127 })];
        const next = humanizeNotes({
            notes: loud,
            indices: [0],
            velocityRange: 64,
            timingRangeSec: 0,
            seed: 7,
        });
        expect(next[0]!.velocity).toBeLessThanOrEqual(127);
        expect(next[0]!.velocity).toBeGreaterThanOrEqual(1);
        const quiet = [note({ velocity: 1 })];
        const down = humanizeNotes({
            notes: quiet,
            indices: [0],
            velocityRange: 64,
            timingRangeSec: 0,
            seed: 7,
        });
        expect(down[0]!.velocity).toBeGreaterThanOrEqual(1);
    });
});

describe("反向", () => {
    it("在选区的时间范围内镜像起止，整组仍落在同一段里", () => {
        const notes = [
            note({ startSec: 1, endSec: 1.25 }),
            note({ startSec: 1.5, endSec: 2 }),
            note({ startSec: 5, endSec: 6 }),
        ];
        const next = reverseNotes(notes, [0, 1], { startSec: 1, endSec: 2 });
        expect(next[0]!.startSec).toBeCloseTo(1.75, 9);
        expect(next[0]!.endSec).toBeCloseTo(2, 9);
        expect(next[1]!.startSec).toBeCloseTo(1, 9);
        expect(next[1]!.endSec).toBeCloseTo(1.5, 9);
        // 未选中的音符不参与反向。
        expect(next[2]).toBe(notes[2]);
    });

    it("单枚音符在自己的范围里反向等于不动", () => {
        const notes = [note({ startSec: 2, endSec: 2.5 })];
        const next = reverseNotes(notes, [0], { startSec: 2, endSec: 2.5 });
        expect(next[0]!.startSec).toBeCloseTo(2, 9);
        expect(next[0]!.endSec).toBeCloseTo(2.5, 9);
    });
});

describe("删除重叠", () => {
    it("同音高同通道的相邻音符：前一枚终点收到后一枚起点", () => {
        const notes = [
            note({ startSec: 0, endSec: 1, note: 60 }),
            note({ startSec: 0.5, endSec: 1.5, note: 60 }),
        ];
        const next = removeOverlaps(notes, [0, 1]);
        expect(next[0]!.endSec).toBeCloseTo(0.5, 9);
        expect(next[1]).toBe(notes[1]);
    });

    it("不同音高或不同通道的叠置是和弦，不是重叠", () => {
        const notes = [
            note({ startSec: 0, endSec: 1, note: 60, channel: 0 }),
            note({ startSec: 0.5, endSec: 1.5, note: 64, channel: 0 }),
            note({ startSec: 0.5, endSec: 1.5, note: 60, channel: 1 }),
        ];
        expect(removeOverlaps(notes, [0, 1, 2])).toEqual([...notes]);
    });

    it("未选中的音符不参与裁剪（不拿上下文去削选区）", () => {
        const notes = [
            note({ startSec: 0, endSec: 1, note: 60 }),
            note({ startSec: 0.5, endSec: 1.5, note: 60 }),
        ];
        // 只选第二枚：第一枚虽与它重叠，但不在选区里，不能被改。
        expect(removeOverlaps(notes, [1])).toEqual([...notes]);
    });

    it("三枚连叠时每一枚都收到下一枚的起点", () => {
        const notes = [
            note({ startSec: 0, endSec: 2, note: 60 }),
            note({ startSec: 0.5, endSec: 2, note: 60 }),
            note({ startSec: 1, endSec: 2, note: 60 }),
        ];
        const next = removeOverlaps(notes, [0, 1, 2]);
        expect(next[0]!.endSec).toBeCloseTo(0.5, 9);
        expect(next[1]!.endSec).toBeCloseTo(1, 9);
        expect(next[2]!.endSec).toBeCloseTo(2, 9);
    });
});
