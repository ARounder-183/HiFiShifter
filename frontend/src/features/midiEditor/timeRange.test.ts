/**
 * 时间范围的状态机与命中（M-02）。
 */
import { afterEach, describe, expect, it, vi } from "vitest";

import {
    indicesInMidiTimeRange,
    resolveTimeRangeSelection,
    midiTimeRangeContains,
    normalizeMidiTimeRange,
    readMidiTimeRange,
    resetMidiTimeRangeForTests,
    setMidiTimeRange,
    subscribeMidiTimeRange,
} from "./timeRange";

afterEach(() => resetMidiTimeRangeForTests());

describe("normalizeMidiTimeRange", () => {
    it("反向拖动也得到正序范围", () => {
        expect(normalizeMidiTimeRange(3, 1)).toEqual({ startSec: 1, endSec: 3 });
    });

    it("零跨度与非法端点返回 null", () => {
        expect(normalizeMidiTimeRange(2, 2)).toBeNull();
        expect(normalizeMidiTimeRange(Number.NaN, 2)).toBeNull();
        expect(normalizeMidiTimeRange(0, Number.POSITIVE_INFINITY)).toBeNull();
    });
});

describe("setMidiTimeRange", () => {
    it("设置会通知订阅者，重复设置不重复通知", () => {
        const listener = vi.fn();
        subscribeMidiTimeRange(listener);
        setMidiTimeRange({ startSec: 0, endSec: 1 });
        expect(listener).toHaveBeenCalledTimes(1);
        setMidiTimeRange({ startSec: 0, endSec: 1 });
        expect(listener).toHaveBeenCalledTimes(1);
        expect(readMidiTimeRange()).toEqual({ startSec: 0, endSec: 1 });
    });

    it("silent 只写值不通知（拖动中的每一帧）", () => {
        const listener = vi.fn();
        subscribeMidiTimeRange(listener);
        setMidiTimeRange({ startSec: 0, endSec: 2 }, { silent: true });
        expect(listener).not.toHaveBeenCalled();
        expect(readMidiTimeRange()).toEqual({ startSec: 0, endSec: 2 });
    });
});

describe("范围命中", () => {
    it("左闭右开：起点在范围内才算", () => {
        const range = { startSec: 1, endSec: 2 };
        expect(midiTimeRangeContains(range, 1)).toBe(true);
        expect(midiTimeRangeContains(range, 1.999)).toBe(true);
        expect(midiTimeRangeContains(range, 2)).toBe(false);
        expect(midiTimeRangeContains(range, 0.5)).toBe(false);
    });

    it("没有范围时一枚都不命中", () => {
        expect(indicesInMidiTimeRange([{ startSec: 0 }, { startSec: 1 }], null)).toEqual([]);
    });

    it("按下标返回范围内的音符", () => {
        const notes = [{ startSec: 0 }, { startSec: 1.2 }, { startSec: 3 }];
        expect(indicesInMidiTimeRange(notes, { startSec: 1, endSec: 2 })).toEqual([1]);
    });
});

describe("resolveTimeRangeSelection", () => {
    const notes = [{ startSec: 0 }, { startSec: 1 }, { startSec: 2 }];
    const range = { startSec: 0.5, endSec: 2.5 };

    it("没有原选区：范围里的全部音符", () => {
        expect(resolveTimeRangeSelection({ notes, range, previousIndices: [] })).toEqual([1, 2]);
    });

    it("有原选区：取交集（范围只缩小，不扩大）", () => {
        expect(resolveTimeRangeSelection({ notes, range, previousIndices: [0, 1] })).toEqual([1]);
    });

    it("没有范围：空选区", () => {
        expect(resolveTimeRangeSelection({ notes, range: null, previousIndices: [0] })).toEqual([]);
    });
});
