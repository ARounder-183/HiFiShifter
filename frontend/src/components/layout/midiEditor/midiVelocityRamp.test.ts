import { describe, expect, it } from "vitest";

import { planVelocityRamp } from "./midiVelocityRamp";
import type { MidiNote } from "../../../features/midiEditor/types";

function note(startSec: number): MidiNote {
    return {
        note: 60,
        startSec,
        endSec: startSec + 0.5,
        velocity: 64,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    };
}

describe("力度渐变", () => {
    it("按起点时间线性插值", () => {
        const notes = [note(0), note(0.5), note(1)];
        const next = planVelocityRamp({
            notes,
            indices: [0, 1, 2],
            fromSec: 0,
            toSec: 1,
            fromValue: 0,
            toValue: 100,
        });
        expect(next.map((entry) => entry.velocity)).toEqual([0, 50, 100]);
    });

    it("区间外的选中音符夹到端点值", () => {
        const notes = [note(-1), note(2)];
        const next = planVelocityRamp({
            notes,
            indices: [0, 1],
            fromSec: 0,
            toSec: 1,
            fromValue: 10,
            toValue: 90,
        });
        expect(next.map((entry) => entry.velocity)).toEqual([10, 90]);
    });

    /*
     * 三种曲线（M-04）。端点必须**恒等于**用户填的两个值 —— 曲线改的是中间形状，
     * 不是首尾。随机曲线也必须端点不动，否则"从 40 渐强到 110"会给出一个
     * 首尾都不是用户填的数的结果。
     */
    it("ease：两端平、中间快（中点的 t 被 smoothstep 抬高）", () => {
        const notes = [note(0), note(0.5), note(1)];
        const linear = planVelocityRamp({
            notes,
            indices: [0, 1, 2],
            fromSec: 0,
            toSec: 1,
            fromValue: 0,
            toValue: 100,
            curve: "linear",
        });
        const ease = planVelocityRamp({
            notes,
            indices: [0, 1, 2],
            fromSec: 0,
            toSec: 1,
            fromValue: 0,
            toValue: 100,
            curve: "ease",
        });
        expect(linear.map((entry) => entry.velocity)).toEqual([0, 50, 100]);
        // t = 0.5 ⇒ smoothstep = 0.5（中点相同），所以换个中间位置比。
        const mid = [note(0), note(0.25), note(1)];
        const easeMid = planVelocityRamp({
            notes: mid,
            indices: [0, 1, 2],
            fromSec: 0,
            toSec: 1,
            fromValue: 0,
            toValue: 100,
            curve: "ease",
        });
        // t = 0.25 ⇒ smoothstep = 0.15625 ⇒ 16。
        expect(easeMid[1]!.velocity).toBe(16);
        expect(ease.map((entry) => entry.velocity)).toEqual([0, 50, 100]);
    });

    it("random：端点不动，中间有抖动，且**可复现**", () => {
        const notes = Array.from({ length: 9 }, (_, index) => note(index / 8));
        const args = {
            notes,
            indices: notes.map((_note, index) => index),
            fromSec: 0,
            toSec: 1,
            fromValue: 40,
            toValue: 110,
            curve: "random" as const,
        };
        const first = planVelocityRamp(args);
        const second = planVelocityRamp(args);
        expect(first.map((entry) => entry.velocity)).toEqual(second.map((entry) => entry.velocity));
        expect(first[0]!.velocity).toBe(40);
        expect(first[first.length - 1]!.velocity).toBe(110);
        // 中间至少有一枚与线性结果不同（否则这条曲线没生效）。
        const linear = planVelocityRamp({ ...args, curve: "linear" });
        expect(first.some((entry, index) => entry.velocity !== linear[index]!.velocity)).toBe(true);
    });

    it("坏曲线名退回线性", () => {
        const notes = [note(0), note(1)];
        const next = planVelocityRamp({
            notes,
            indices: [0, 1],
            fromSec: 0,
            toSec: 1,
            fromValue: 0,
            toValue: 100,
            curve: "nonsense" as never,
        });
        expect(next.map((entry) => entry.velocity)).toEqual([0, 100]);
    });
});
