/**
 * 力度缩放 / 渐变的算术（M-04）。
 *
 * 【为什么这组测试值得单独存在】两个入口（拖动 / 命令）必须给出**同一套**结果；
 * 而"缩放 10%"最容易犯的错是把一枚力度 1 的音符算成 0 —— 在 SMF 里 0 是 note-off，
 * 那等于静默删掉这枚音符。
 */
import { describe, expect, it } from "vitest";

import { MIDI_VELOCITY_MIN, scaleVelocities } from "./velocity";
import { clampNoteVelocity } from "./clamps";
import type { MidiNote } from "./types";
import { planVelocityRamp } from "../../components/layout/midiEditor/midiVelocityRamp";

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

describe("力度缩放", () => {
    it("50% 把整批减半", () => {
        const notes = [note(100), note(64), note(32)];
        const next = scaleVelocities(notes, [0, 1, 2], 50);
        expect(next.map((entry) => entry.velocity)).toEqual([50, 32, 16]);
    });

    it("只改选中的那几枚", () => {
        const notes = [note(100), note(100)];
        const next = scaleVelocities(notes, [1], 50);
        expect(next.map((entry) => entry.velocity)).toEqual([100, 50]);
    });

    it("永不产生 0（0 在 SMF 里等于删音符）", () => {
        const notes = [note(1), note(2)];
        const next = scaleVelocities(notes, [0, 1], 10);
        expect(next.every((entry) => entry.velocity >= MIDI_VELOCITY_MIN)).toBe(true);
        expect(next.map((entry) => entry.velocity)).toEqual([1, 1]);
    });

    it("非法百分比按 100% 处理（而不是把力度清零）", () => {
        const notes = [note(80)];
        expect(scaleVelocities(notes, [0], Number.NaN)[0]!.velocity).toBe(80);
    });

    it("clampNoteVelocity 夹到 0..127（0 是用户能表达的'最轻'）", () => {
        expect(clampNoteVelocity(-5)).toBe(0);
        expect(clampNoteVelocity(0)).toBe(0);
        expect(clampNoteVelocity(127.4)).toBe(127);
        expect(clampNoteVelocity(200)).toBe(127);
    });
});

describe("力度渐变", () => {
    it("三枚音符按起点时间线性插值（与拖动版同一份算术）", () => {
        const notes = [note(64, 0), note(64, 0.5), note(64, 1)];
        const next = planVelocityRamp({
            notes,
            indices: [0, 1, 2],
            fromSec: 0,
            toSec: 1,
            fromValue: 40,
            toValue: 110,
        });
        expect(next.map((entry) => entry.velocity)).toEqual([40, 75, 110]);
    });
});
