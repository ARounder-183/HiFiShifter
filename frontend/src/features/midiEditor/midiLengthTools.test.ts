/**
 * 长度工具（M-03）：一键到下一个 / 到末端。
 *
 * 两条命令都**只改终点**（起点是用户排好的位置，改它等于移动音符），都受最小
 * 长度约束，且"下一个"按**同通道**找 —— 不同通道是不同声部。
 */
import { describe, expect, it } from "vitest";

import {
    lengthToItemEnd,
    lengthToNextNote,
} from "../../components/layout/midiEditor/midiEditorState";
import type { MidiNote } from "./types";

function note(startSec: number, endSec: number, channel = 0, pitch = 60): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel,
        muted: false,
        releaseVelocity: 0,
    };
}

const MIN = 0.01;

describe("lengthToNextNote", () => {
    it("延到同通道下一个音符的起点", () => {
        const notes = [note(0, 0.2), note(1, 1.5)];
        const next = lengthToNextNote({
            notes,
            indices: [0],
            minLengthSec: MIN,
            itemEndSec: 4,
        });
        expect(next[0]!.endSec).toBe(1);
        expect(next[1]!.endSec).toBe(1.5);
    });

    it("没有下一个就延到片段末端", () => {
        const notes = [note(0, 0.2)];
        const next = lengthToNextNote({
            notes,
            indices: [0],
            minLengthSec: MIN,
            itemEndSec: 4,
        });
        expect(next[0]!.endSec).toBe(4);
    });

    it("按**通道**找下一个（不同声部不互相吞尾巴）", () => {
        const notes = [note(0, 0.2, 0), note(0.5, 0.6, 3), note(2, 2.2, 0)];
        const next = lengthToNextNote({
            notes,
            indices: [0],
            minLengthSec: MIN,
            itemEndSec: 4,
        });
        // 通道 0 的下一个是 2s 的那一枚，不是 0.5s 的通道 3。
        expect(next[0]!.endSec).toBe(2);
    });

    it("下一个音符比最小长度还近时，至少留 minLength", () => {
        const notes = [note(0, 0.2), note(0.001, 0.5)];
        const next = lengthToNextNote({
            notes,
            indices: [0],
            minLengthSec: 0.05,
            itemEndSec: 4,
        });
        expect(next[0]!.endSec).toBeCloseTo(0.05, 9);
    });

    it("空选区 / 空下标 ⇒ 原表原样返回", () => {
        const notes = [note(0, 0.2)];
        expect(
            lengthToNextNote({ notes, indices: [], minLengthSec: MIN, itemEndSec: 4 })[0]!.endSec,
        ).toBe(0.2);
    });
});

describe("lengthToItemEnd", () => {
    it("全部延到片段末端", () => {
        const notes = [note(0, 0.2), note(1, 1.5)];
        const next = lengthToItemEnd({
            notes,
            indices: [0, 1],
            minLengthSec: MIN,
            itemEndSec: 4,
        });
        expect(next.map((entry) => entry.endSec)).toEqual([4, 4]);
    });

    it("未选中的音符不动", () => {
        const notes = [note(0, 0.2), note(1, 1.5)];
        const next = lengthToItemEnd({
            notes,
            indices: [1],
            minLengthSec: MIN,
            itemEndSec: 4,
        });
        expect(next[0]!.endSec).toBe(0.2);
        expect(next[1]!.endSec).toBe(4);
    });

    it("片段末端早于起点时仍留 minLength（不会产出负长度）", () => {
        const notes = [note(3, 3.2)];
        const next = lengthToItemEnd({
            notes,
            indices: [0],
            minLengthSec: 0.5,
            itemEndSec: 1,
        });
        expect(next[0]!.endSec).toBeCloseTo(3.5, 9);
    });
});
