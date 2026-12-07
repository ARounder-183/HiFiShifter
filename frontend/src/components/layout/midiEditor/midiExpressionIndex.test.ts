/**
 * 控制器点的**时间索引**（纯函数）。
 *
 * 【为什么这条值得单测】它是"命中一个点"从 O(n) 降到 O(log n + k) 的唯一依据。
 * 索引建错（没排序 / 通道漏过滤 / 窗口端点算错）不会崩，只会"点不中"或"点中了
 * 隔壁通道的点" —— 后者在 16 个通道各有一条 CC 时几乎是必然的。
 */
import { describe, expect, it } from "vitest";

import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import {
    expressionIndexFor,
    expressionLeadPoint,
    expressionWindowPoints,
} from "./midiExpressionIndex";

const CC11 = { kind: "control_change", controller: 11 } as const;

function cc(timeSec: number, value: number, channel = 0): MidiExpressionEvent {
    return { timeSec, kind: { type: "control_change", channel, controller: 11, value } };
}

function pb(timeSec: number, value: number, channel = 0): MidiExpressionEvent {
    return { timeSec, kind: { type: "pitch_bend", channel, value } };
}

describe("expressionIndexFor", () => {
    it("只收本曲线的事件，并按时间升序", () => {
        const events = [cc(4, 40), pb(1, 100), cc(1, 10), cc(2, 20)];
        const index = expressionIndexFor(events, CC11, 0);
        expect(index.points.map((point) => point.timeSec)).toEqual([1, 2, 4]);
        expect(index.points.map((point) => point.value)).toEqual([10, 20, 40]);
    });

    it("通道过滤生效（同一号 CC 在别的通道上的点不进来）", () => {
        const events = [cc(1, 10, 0), cc(1, 99, 1), cc(2, 20, 0)];
        expect(expressionIndexFor(events, CC11, 0).points).toHaveLength(2);
        expect(expressionIndexFor(events, CC11, 1).points).toHaveLength(1);
        // channel = null ⇒ 所有通道
        expect(expressionIndexFor(events, CC11, null).points).toHaveLength(3);
    });

    it("同一个事件表引用返回同一个对象（缓存）", () => {
        const events = [cc(1, 10)];
        expect(expressionIndexFor(events, CC11, 0)).toBe(expressionIndexFor(events, CC11, 0));
    });

    it("换一个事件表引用就重建", () => {
        const first = expressionIndexFor([cc(1, 10)], CC11, 0);
        const second = expressionIndexFor([cc(1, 10)], CC11, 0);
        expect(second).not.toBe(first);
        expect(second.points).toEqual(first.points);
    });
});

describe("expressionWindowPoints", () => {
    const events = [cc(0, 1), cc(1, 2), cc(2, 3), cc(3, 4), cc(4, 5)];
    const index = expressionIndexFor(events, CC11, 0);

    it("窗口两端都含端点", () => {
        expect(expressionWindowPoints(index, 1, 3).map((point) => point.timeSec)).toEqual([
            1, 2, 3,
        ]);
    });

    it("窗口落在点之间时只取窗口内的", () => {
        expect(expressionWindowPoints(index, 1.5, 2.5).map((point) => point.timeSec)).toEqual([2]);
    });

    it("空窗口 / 反向窗口返回空", () => {
        expect(expressionWindowPoints(index, 1.2, 1.3)).toEqual([]);
        expect(expressionWindowPoints(index, 3, 1)).toEqual([]);
    });

    it("窗口覆盖整表时就是整表", () => {
        expect(expressionWindowPoints(index, -10, 10)).toHaveLength(5);
    });
});

describe("expressionLeadPoint", () => {
    const index = expressionIndexFor([cc(1, 10), cc(3, 30)], CC11, 0);

    it("给的是严格早于 sec 的最后一个点", () => {
        expect(expressionLeadPoint(index, 2)?.value).toBe(10);
        expect(expressionLeadPoint(index, 3.5)?.value).toBe(30);
    });

    it("早于第一个点时没有引导点", () => {
        expect(expressionLeadPoint(index, 0.5)).toBeNull();
    });
});
