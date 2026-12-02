import { describe, expect, it } from "vitest";

import {
    isSourceBeyondWindow,
    projectToSource,
    resolveMidiItemWindow,
    sourceToProject,
} from "./itemWindow";

const base = {
    startSec: 10,
    lengthSec: 2,
    sourceStartSec: 2,
    sourceEndSec: 6,
    playbackRate: 1,
    reversed: false,
    loopEnabled: false,
    loopPeriodSec: null,
} as const;

describe("resolveMidiItemWindow", () => {
    it("正放只读 sourceStart + length × rate（陈旧 sourceEnd 不参与）", () => {
        const window = resolveMidiItemWindow({ ...base, sourceEndSec: 99, playbackRate: 2 });
        expect(window.sourceStartSec).toBe(2);
        expect(window.sourceEndSec).toBe(6);
        expect(window.sourceSpanSec).toBe(4);
        expect(window.projectStartSec).toBe(10);
        expect(window.projectLengthSec).toBe(2);
    });

    it("倒放从 sourceEnd 向左展开", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, playbackRate: 0.5 });
        expect(window.sourceStartSec).toBe(5);
        expect(window.sourceEndSec).toBe(6);
    });

    it("Loop 原样使用存储窗口", () => {
        const window = resolveMidiItemWindow({ ...base, loopEnabled: true, lengthSec: 20 });
        expect(window.sourceStartSec).toBe(2);
        expect(window.sourceEndSec).toBe(6);
        expect(window.sourceSpanSec).toBe(4);
    });

    it("非法 rate / length 有确定兜底", () => {
        const window = resolveMidiItemWindow({
            ...base,
            playbackRate: Number.NaN,
            lengthSec: Number.NaN,
        });
        expect(window.playbackRate).toBe(1);
        expect(window.projectLengthSec).toBe(0);
        expect(window.sourceEndSec).toBe(2);
    });
});

describe("窗口双向投影", () => {
    it("正放 / 工程起点不为 0", () => {
        const window = resolveMidiItemWindow({ ...base, playbackRate: 2 });
        expect(sourceToProject(window, 4)).toBe(11);
        expect(projectToSource(window, 11)).toBe(4);
        expect(sourceToProject(window, 1.999)).toBeNull();
    });

    it("倒放从右端量起", () => {
        const window = resolveMidiItemWindow({ ...base, reversed: true, lengthSec: 2 });
        expect(sourceToProject(window, 6)).toBe(10);
        expect(projectToSource(window, 11)).toBe(5);
    });

    it("Loop 在窗口内回绕", () => {
        const window = resolveMidiItemWindow({
            ...base,
            loopEnabled: true,
            loopPeriodSec: 2,
            lengthSec: 5,
        });
        expect(sourceToProject(window, 2)).toBe(10);
        // 周期 2 秒：源 4 的偏移也是 2 ⇒ 折回 0 ⇒ 与源 2 落在同一个工程时刻。
        expect(sourceToProject(window, 4)).toBe(10);
        expect(sourceToProject(window, 3)).toBe(11);
        expect(projectToSource(window, 11)).toBe(3);
    });

    it("窗口前后的判定同源", () => {
        const window = resolveMidiItemWindow(base);
        expect(isSourceBeyondWindow({ startSec: 1, endSec: 3 }, window)).toEqual({
            start: true,
            end: false,
        });
        expect(isSourceBeyondWindow({ startSec: 3, endSec: 7 }, window)).toEqual({
            start: false,
            end: true,
        });
        // 正放窗口是 [2, 2 + 2 × 1) = [2, 4)：`base.sourceEndSec` 是陈旧字段，不参与。
        expect(isSourceBeyondWindow({ startSec: 2, endSec: 4 }, window)).toEqual({
            start: false,
            end: false,
        });
    });
});
