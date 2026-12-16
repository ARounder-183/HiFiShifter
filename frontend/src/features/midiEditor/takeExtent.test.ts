/**
 * ★ 画布画的是 **take**，不是「这条片段取用的那一段」。
 *
 * 【要钉死什么】画布曾经按「可编辑区」展开，而那是 Loop 的一个周期 —— 于是
 * Slip 一下画布整块跳，take 里真实存在、只是这一圈没播到的音符被画成「区外」。
 *
 * 现在这件事是**结构性的**：本函数根本不收片段窗口（见 G-TAKE-ONLY-SURFACE），
 * 所以画布不可能跟着 Slip、圈数、速率或倒放动。这条文件钉住 take 自己的事实。
 */
import { describe, expect, it } from "vitest";

import { MIDI_TAKE_MIN_LENGTH_SEC, resolveTakeExtent } from "./takeExtent";

function note(startSec: number, endSec: number) {
    return { startSec, endSec };
}

describe("画布时间域", () => {
    it("take 长度决定画布右端（片段只有 2 秒也画到 take 末端）", () => {
        const extent = resolveTakeExtent({ notes: [note(0, 4)], takeLengthSec: 12 });
        expect(extent).toEqual({ startSec: 0, endSec: 12, lengthSec: 12 });
    });

    it("★ 只有 take 的事实能移动画布：同一份 take 两次解析完全相同", () => {
        const first = resolveTakeExtent({ notes: [note(0, 4)], takeLengthSec: 12 });
        const second = resolveTakeExtent({ notes: [note(0, 4)], takeLengthSec: 12 });
        expect(second).toEqual(first);
        expect(first.lengthSec).toBe(12);
    });

    it("音符越过 take 长度时画布跟着长（画到边上就看不见是不允许的）", () => {
        const extent = resolveTakeExtent({ notes: [note(0, 20)], takeLengthSec: 12 });
        expect(extent.endSec).toBe(20);
    });

    it("负音符起点把左端推到 0 之前", () => {
        const extent = resolveTakeExtent({ notes: [note(-3, 4)], takeLengthSec: 12 });
        expect(extent.startSec).toBe(-3);
        expect(extent.lengthSec).toBe(15);
    });

    it("空 take 至少有最小长度", () => {
        const extent = resolveTakeExtent({ notes: [], takeLengthSec: null });
        expect(extent.startSec).toBe(0);
        expect(extent.lengthSec).toBe(MIDI_TAKE_MIN_LENGTH_SEC);
    });

    it("非法 take 长度被忽略（NaN 不能变成画布宽度）", () => {
        const extent = resolveTakeExtent({ notes: [], takeLengthSec: Number.NaN });
        expect(extent.lengthSec).toBe(MIDI_TAKE_MIN_LENGTH_SEC);
    });

    /*
     * ★ 控制器事件同样是内容：只画一个 8 秒处的 CC 时，take 范围必须覆盖到 8 秒 ——
     * 否则「缩放到片段」会把唯一看得见的东西缩到画面外。
     */
    it("只有控制器事件时，范围覆盖到它", () => {
        const extent = resolveTakeExtent({
            notes: [],
            expression: [{ timeSec: 8 }],
            takeLengthSec: 4,
        });
        expect(extent.endSec).toBe(8);
    });

    it("音符比控制器更远时取音符", () => {
        const extent = resolveTakeExtent({
            notes: [note(0, 12)],
            expression: [{ timeSec: 8 }],
            takeLengthSec: 4,
        });
        expect(extent.endSec).toBe(12);
    });

    it("非法 / 负的控制器时间被忽略", () => {
        const extent = resolveTakeExtent({
            notes: [],
            expression: [{ timeSec: Number.NaN }, { timeSec: -5 }],
            takeLengthSec: null,
        });
        expect(extent.endSec).toBe(MIDI_TAKE_MIN_LENGTH_SEC);
    });
});
