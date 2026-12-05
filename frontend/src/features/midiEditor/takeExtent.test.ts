/**
 * ★ 画布画的是 **take**，不是「这条片段取用的那一段」。
 *
 * 【要钉死什么】画布曾经按「可编辑区」展开，而那是 Loop 的一个周期 —— 于是
 * Slip 一下画布整块跳，take 里真实存在、只是这一圈没播到的音符被画成「区外」。
 * 这条文件钉住三件事：take 决定两端、Slip 不移动画布、圈数不移动画布。
 */
import { describe, expect, it } from "vitest";

import { resolveMidiItemWindow, type MidiItemWindowInput } from "./itemWindow";
import { MIDI_TAKE_MIN_LENGTH_SEC, resolveTakeExtent } from "./takeExtent";

const base: MidiItemWindowInput = {
    startSec: 10,
    lengthSec: 2,
    sourceStartSec: 2,
    sourceEndSec: 6,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
    loopPeriodSec: null,
};

function windowOf(overrides: Partial<MidiItemWindowInput> = {}) {
    return resolveMidiItemWindow({ ...base, ...overrides });
}

function note(startSec: number, endSec: number) {
    return { startSec, endSec };
}

describe("画布时间域", () => {
    it("take 长度决定画布右端（片段只有 2 秒也画到 take 末端）", () => {
        const extent = resolveTakeExtent({
            notes: [note(0, 4)],
            takeLengthSec: 12,
            window: windowOf({ lengthSec: 2 }),
        });
        expect(extent).toEqual({ startSec: 0, endSec: 12, lengthSec: 12 });
    });

    it("★ Slip 不移动画布：取用窗口挪到别处，画布一个像素都不动", () => {
        const before = resolveTakeExtent({
            notes: [note(0, 4)],
            takeLengthSec: 12,
            window: windowOf({ sourceStartSec: 0, lengthSec: 2 }),
        });
        const after = resolveTakeExtent({
            notes: [note(0, 4)],
            takeLengthSec: 12,
            window: windowOf({ sourceStartSec: 8, lengthSec: 2 }),
        });
        expect(after).toEqual(before);
    });

    it("★ 圈数不改变画布（旧实现会把 5 圈展开成 768 秒）", () => {
        const one = resolveTakeExtent({
            notes: [note(0, 4)],
            takeLengthSec: 12,
            window: windowOf({ loopEnabled: true, loopPeriodSec: 2, lengthSec: 2 }),
        });
        const many = resolveTakeExtent({
            notes: [note(0, 4)],
            takeLengthSec: 12,
            window: windowOf({ loopEnabled: true, loopPeriodSec: 2, lengthSec: 300 }),
        });
        expect(many).toEqual(one);
    });

    it("音符越过 take 长度时画布跟着长（画到边上就看不见是不允许的）", () => {
        const extent = resolveTakeExtent({ notes: [note(0, 20)], takeLengthSec: 12, window: null });
        expect(extent.endSec).toBe(20);
    });

    it("负音符起点把左端推到 0 之前", () => {
        const extent = resolveTakeExtent({ notes: [note(-3, 4)], takeLengthSec: 12, window: null });
        expect(extent.startSec).toBe(-3);
        expect(extent.lengthSec).toBe(15);
    });

    it("取用窗口落在 take 之前时并进来（前导静音仍然看得见）", () => {
        const extent = resolveTakeExtent({
            notes: [note(0, 4)],
            takeLengthSec: 12,
            window: windowOf({ sourceStartSec: -6, lengthSec: 2 }),
        });
        expect(extent.startSec).toBe(-6);
    });

    it("空 take 至少有最小长度", () => {
        const extent = resolveTakeExtent({ notes: [], takeLengthSec: null, window: null });
        expect(extent.startSec).toBe(0);
        expect(extent.lengthSec).toBe(MIDI_TAKE_MIN_LENGTH_SEC);
    });

    it("非法 take 长度被忽略（NaN 不能变成画布宽度）", () => {
        const extent = resolveTakeExtent({ notes: [], takeLengthSec: Number.NaN, window: null });
        expect(extent.lengthSec).toBe(MIDI_TAKE_MIN_LENGTH_SEC);
    });
});
