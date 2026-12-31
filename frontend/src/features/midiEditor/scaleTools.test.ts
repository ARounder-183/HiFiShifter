// @vitest-environment node
/**
 * 量化到音阶（M-04）。
 *
 * 五条契约：已在音阶上的不动、±1 半音内吸过去、超阈值不动、强度按比例插值、
 * 音阶按 **`startSec`** 分段而不是按"当前播放头"。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "./types";
import {
    nearestScalePitch,
    pitchQuantizeChanged,
    quantizePitchToScale,
    scalePitchClassesAt,
    scaleSegmentAt,
    type MidiScaleSegment,
} from "./scaleTools";

/** C 大调（0/2/4/5/7/9/11）。 */
const C_MAJOR = [0, 2, 4, 5, 7, 9, 11];

function note(startSec: number, pitch: number): MidiNote {
    return {
        startSec,
        endSec: startSec + 0.5,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

const SEGMENTS: MidiScaleSegment[] = [
    { startSec: 0, endSec: 4, pitchClasses: C_MAJOR },
    // 4 秒起换成 F 大调（含 A#/降 B：10）。
    { startSec: 4, endSec: 100, pitchClasses: [0, 2, 4, 5, 7, 9, 10] },
];

describe("scaleSegmentAt", () => {
    it("按时间取段", () => {
        expect(scaleSegmentAt(SEGMENTS, 1)?.pitchClasses).toEqual(C_MAJOR);
        expect(scaleSegmentAt(SEGMENTS, 5)?.pitchClasses).toContain(10);
    });

    it("越界时取最近的一段（琴键 / 行带不该整块熄灭）", () => {
        expect(scaleSegmentAt(SEGMENTS, -10)?.startSec).toBe(0);
        expect(scaleSegmentAt(SEGMENTS, 999)?.startSec).toBe(4);
    });

    it("空分段返回 null", () => {
        expect(scaleSegmentAt([], 1)).toBeNull();
    });
});

describe("scalePitchClassesAt", () => {
    it("按秒取音级集合（琴键列 / 读数共用这一处）", () => {
        expect(scalePitchClassesAt(SEGMENTS, 1)).toEqual(C_MAJOR);
        expect(scalePitchClassesAt(SEGMENTS, 5)).toContain(10);
    });

    it("没有分段时是空集合，不是 0 秒那一段", () => {
        // 【为什么重要】F-12 的形态就是"任何地方都退回 0 秒"。空集合 = 不高亮，
        // 它不会替用户宣布一个可能是错的调。
        expect(scalePitchClassesAt([], 5)).toEqual([]);
    });

    it("段内无音阶时也是空集合", () => {
        expect(scalePitchClassesAt([{ startSec: 0, endSec: 4, pitchClasses: [] }], 1)).toEqual([]);
    });
});

describe("nearestScalePitch", () => {
    it("已在音阶上：距离 0，音高不变", () => {
        expect(nearestScalePitch(60, C_MAJOR)).toEqual({ pitch: 60, distance: 0 });
    });

    it("半音内：吸到最近的音级", () => {
        // C#4 = 61 → C4 = 60（距离 1）。
        expect(nearestScalePitch(61, C_MAJOR)).toEqual({ pitch: 60, distance: 1 });
    });

    it("等距时向下取（降号优先，结果可预测）", () => {
        // 只含 0 与 4 的集合里，62 距 60 与 64 都是 2 ⇒ 取 60。
        expect(nearestScalePitch(62, [0, 4]).pitch).toBe(60);
    });

    it("结果夹在 0..127", () => {
        expect(nearestScalePitch(127, C_MAJOR).pitch).toBeLessThanOrEqual(127);
        expect(nearestScalePitch(0, C_MAJOR).pitch).toBeGreaterThanOrEqual(0);
    });
});

describe("quantizePitchToScale", () => {
    const notes = [note(0, 61), note(0, 64), note(5, 62)];

    it("±1 半音内才动", () => {
        const next = quantizePitchToScale({
            notes,
            indices: [0, 2],
            segments: SEGMENTS,
            strength: 1,
            maxDistanceSemitones: 1,
        })!;
        expect(next[0]!.note).toBe(60);
        // 5 秒处是 F 大调（含 10），62 = D 本来就在音阶上 ⇒ 不动。
        expect(next[2]!.note).toBe(62);
    });

    it("超阈值不动", () => {
        // 66 = F#，距 C 大调最近的音级（67 = G）1 个半音 —— 阈值设 0 就不动。
        const next = quantizePitchToScale({
            notes: [note(0, 66)],
            indices: [0],
            segments: SEGMENTS,
            strength: 1,
            maxDistanceSemitones: 0,
        })!;
        expect(next[0]!.note).toBe(66);
    });

    it("null 阈值 = 总是量化", () => {
        const next = quantizePitchToScale({
            notes: [note(0, 66)],
            indices: [0],
            segments: SEGMENTS,
            strength: 1,
            maxDistanceSemitones: null,
        })!;
        // 66 = F#，距 F(65) 与 G(67) 都是 1 ⇒ 等距向下取 65。
        expect(next[0]!.note).toBe(65);
    });

    it("强度 50%：半音距离走一半后仍是原值，两半音走一半才真的动", () => {
        // 三音集合（C E G）才有 2 个半音的空档：62(D) 距 60 与 64 都是 2。
        const triad: MidiScaleSegment[] = [{ startSec: 0, endSec: 100, pitchClasses: [0, 4, 7] }];
        /*
         * 【为什么这条要写清楚】音高是整数半音：距离 1 的目标在 50% 强度下落在
         * 60.5，取整回 61 —— 也就是"没动"。这不是缺陷，而是"半个半音不存在"的
         * 必然结果。距离 2（62 → 60）走一半是 61，那才是 50% 真正可见的地方。
         */
        const half = quantizePitchToScale({
            notes: [note(0, 61), note(0, 62)],
            indices: [0, 1],
            segments: triad,
            strength: 0.5,
            maxDistanceSemitones: null,
        })!;
        // 61 → 目标 60，走一半是 60.5，取整回 61：**没动**。
        expect(half[0]!.note).toBe(61);
        // 62 → 目标 60，走一半是 61：真的动了一格。
        expect(half[1]!.note).toBe(61);
    });

    it("跨段：同一个音高在不同段落到不同的音级", () => {
        const next = quantizePitchToScale({
            notes: [note(0, 70), note(5, 70)],
            indices: [0, 1],
            segments: SEGMENTS,
            strength: 1,
            maxDistanceSemitones: null,
        })!;
        // 70 = A#/降 B：C 大调里吸到 69（A）或 71（B），F 大调里它就在音阶上。
        expect(next[0]!.note).not.toBe(70);
        expect(next[1]!.note).toBe(70);
    });

    it("空音阶 / 空选区返回 null", () => {
        expect(
            quantizePitchToScale({
                notes,
                indices: [0],
                segments: [],
                strength: 1,
                maxDistanceSemitones: null,
            }),
        ).toBeNull();
        expect(
            quantizePitchToScale({
                notes,
                indices: [],
                segments: SEGMENTS,
                strength: 1,
                maxDistanceSemitones: null,
            }),
        ).toBeNull();
    });

    it("只改音高，不动起止 / 力度 / 通道", () => {
        const source = [note(0, 61)];
        const next = quantizePitchToScale({
            notes: source,
            indices: [0],
            segments: SEGMENTS,
            strength: 1,
            maxDistanceSemitones: null,
        })!;
        expect(next[0]).toEqual({ ...source[0], note: 60 });
        expect(source[0]!.note).toBe(61);
    });
});

describe("pitchQuantizeChanged", () => {
    it("没有变化时为 false（不产生空撤销步）", () => {
        const notes = [note(0, 60)];
        expect(pitchQuantizeChanged(notes, notes.slice())).toBe(false);
        expect(pitchQuantizeChanged(notes, [{ ...notes[0]!, note: 62 }])).toBe(true);
        expect(pitchQuantizeChanged(notes, null)).toBe(false);
    });
});
