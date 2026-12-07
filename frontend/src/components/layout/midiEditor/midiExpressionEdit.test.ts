/**
 * 控制器行编辑原语的四条不变量（见 `midiExpressionEdit` 头注）。
 *
 * 每条用例都对应一条**会丢用户数据**的真实缺陷：删错事件、旧点没被覆盖、
 * 点被拖出值域、写回顺序不确定。
 */
import { describe, expect, it } from "vitest";

import { testGrid } from "../../../test/midiGrid";

import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import {
    applyStroke,
    expressionSourceKey,
    expressionValueAt,
    matchingPoints,
    movePoint,
    normalizeExpression,
    removePoints,
    snapExpressionTime,
} from "./midiExpressionEdit";

function cc(
    timeSec: number,
    channel: number,
    controller: number,
    value: number,
): MidiExpressionEvent {
    return { timeSec, kind: { type: "control_change", channel, controller, value } };
}

function bend(timeSec: number, channel: number, value: number): MidiExpressionEvent {
    return { timeSec, kind: { type: "pitch_bend", channel, value } };
}

/*
 * ★ 悬停读数的取值方式：**CC 是阶梯、弯音是折线**。
 *
 * 【为什么两种】CC 的值一直保持到下一个点；弯音在两点之间线性插值（DAW 的通行
 * 语义）。旧读数统一取"最后一个点"，于是弯音在两点之间显示的永远是左边那个点的
 * 值 —— 数字与屏幕上那条斜线对不上。
 */
describe("expressionValueAt", () => {
    const CC = { kind: "control_change", controller: 11 } as const;
    const BEND = { kind: "pitch_bend" } as const;

    it("CC：取最后一个 timeSec <= sec 的点（阶梯保持）", () => {
        const events = [cc(1, 0, 11, 10), cc(2, 0, 11, 20), cc(4, 0, 11, 40)];
        expect(expressionValueAt({ events, source: CC, channel: 0, sec: 0.5 })).toBeNull();
        expect(expressionValueAt({ events, source: CC, channel: 0, sec: 1 })).toBe(10);
        expect(expressionValueAt({ events, source: CC, channel: 0, sec: 3.9 })).toBe(20);
        expect(expressionValueAt({ events, source: CC, channel: 0, sec: 99 })).toBe(40);
    });

    it("弯音：两点之间线性插值", () => {
        const events = [bend(0, 0, 0), bend(2, 0, 100)];
        expect(expressionValueAt({ events, source: BEND, channel: 0, sec: 1 })).toBeCloseTo(50, 9);
        expect(expressionValueAt({ events, source: BEND, channel: 0, sec: 0.5 })).toBeCloseTo(
            25,
            9,
        );
    });

    it("弯音：第一个点之前取第一个点的值（不外推）", () => {
        const events = [bend(1, 0, 200), bend(2, 0, 400)];
        expect(expressionValueAt({ events, source: BEND, channel: 0, sec: 0 })).toBe(200);
    });

    it("没有点时为 null", () => {
        expect(expressionValueAt({ events: [], source: CC, channel: 0, sec: 1 })).toBeNull();
    });

    it("通道过滤生效", () => {
        const events = [cc(1, 0, 11, 10), cc(1, 1, 11, 99)];
        expect(expressionValueAt({ events, source: CC, channel: 0, sec: 1 })).toBe(10);
        expect(expressionValueAt({ events, source: CC, channel: 1, sec: 1 })).toBe(99);
        // null = 所有通道：同一时刻最后一个赢（与 normalizeExpression 口径一致）。
        expect(expressionValueAt({ events, source: CC, channel: null, sec: 1 })).toBe(99);
    });
});

describe("expressionSourceKey", () => {
    it("弯音与 CC 各有稳定键", () => {
        expect(expressionSourceKey({ kind: "pitch_bend" })).toBe("pitch_bend");
        expect(expressionSourceKey({ kind: "control_change", controller: 11 })).toBe("cc:11");
    });
});

describe("applyStroke", () => {
    it("只替换匹配的 kind + channel，其它事件（含 sysex / meta）原样保留", () => {
        const events: MidiExpressionEvent[] = [
            cc(1, 0, 1, 10),
            cc(2, 1, 1, 20), // 别的通道：不能动
            bend(3, 0, 100), // 别的 kind：不能动
            { timeSec: 4, kind: { type: "sys_ex", data: [0x7e] } },
            { timeSec: 5, kind: { type: "meta", kind: 3, data: [1, 2] } },
        ];
        const next = applyStroke({
            events,
            source: { kind: "control_change", controller: 1 },
            channel: 0,
            samples: [
                { timeSec: 1.5, value: 64 },
                { timeSec: 1.8, value: 65 },
            ],
        });
        // 区间 [1.5, 1.8] 之外的事件全部保留。
        expect(next).toContainEqual(cc(2, 1, 1, 20));
        expect(next).toContainEqual(bend(3, 0, 100));
        expect(next).toContainEqual({ timeSec: 4, kind: { type: "sys_ex", data: [0x7e] } });
        expect(next).toContainEqual({ timeSec: 5, kind: { type: "meta", kind: 3, data: [1, 2] } });
        // 区间内原来的 CC1@ch0 被替换成两个新点。
        expect(next).toContainEqual(cc(1.5, 0, 1, 64));
        expect(next).toContainEqual(cc(1.8, 0, 1, 65));
    });

    it("同一 x 只留最后一个采样（后画的覆盖先画的）", () => {
        const next = applyStroke({
            events: [],
            source: { kind: "control_change", controller: 7 },
            channel: 0,
            samples: [
                { timeSec: 1, value: 10 },
                { timeSec: 1, value: 99 },
            ],
        });
        expect(next).toHaveLength(1);
        expect(next[0]!.kind).toMatchObject({ type: "control_change", value: 99 });
    });
});

describe("movePoint", () => {
    it("时间夹在 [0, length]，值夹在各自值域", () => {
        const events = [bend(1, 0, 0)];
        const late = movePoint({ events, index: 0, timeSec: 99, value: 99999, lengthSec: 4 });
        expect(late[0]!.timeSec).toBe(4);
        expect(late[0]!.kind).toMatchObject({ value: 8191 });
        const early = movePoint({ events, index: 0, timeSec: -3, value: -99999, lengthSec: 4 });
        expect(early[0]!.timeSec).toBe(0);
        expect(early[0]!.kind).toMatchObject({ value: -8192 });
        // 越界下标不动原表（也不抛）。
        expect(movePoint({ events, index: 5, timeSec: 1, value: 1, lengthSec: 4 })).toEqual(events);
    });
});

describe("removePoints", () => {
    it("下标去重、越界忽略，且只删指定的那几条", () => {
        const events = [cc(0, 0, 1, 1), cc(1, 0, 1, 2), cc(2, 0, 1, 3)];
        expect(removePoints({ events, indices: [1, 1, 9, -1] })).toEqual([events[0]!, events[2]!]);
        expect(removePoints({ events, indices: [] })).toEqual(events);
    });
});

describe("normalizeExpression", () => {
    it("按时间排序，同 (time, kind, channel, controller) 保留最后一个", () => {
        const events = [cc(2, 0, 1, 30), cc(1, 0, 1, 10), cc(1, 0, 1, 20), bend(1, 0, 5)];
        const next = normalizeExpression(events);
        expect(next.map((event) => event.timeSec)).toEqual([1, 1, 2]);
        // 同一时刻的两条 CC1 只留最后一条（值 20）。
        const ccs = next.filter(
            (event) => event.kind.type === "control_change" && event.kind.controller === 1,
        );
        expect(ccs).toHaveLength(2);
        expect(ccs[0]!.kind).toMatchObject({ value: 20 });
        // 同一时刻的弯音是**另一种**事件，不能被 CC 的去重吞掉。
        expect(next.some((event) => event.kind.type === "pitch_bend")).toBe(true);
    });

    it("同 x 的两条 sysex 是两条消息，不能合并", () => {
        const events: MidiExpressionEvent[] = [
            { timeSec: 1, kind: { type: "sys_ex", data: [1] } },
            { timeSec: 1, kind: { type: "sys_ex", data: [2] } },
        ];
        expect(normalizeExpression(events)).toHaveLength(2);
    });
});

describe("matchingPoints", () => {
    it("按源与通道过滤，并给出原表下标", () => {
        const events = [cc(0, 0, 1, 10), cc(1, 1, 1, 20), cc(2, 0, 7, 30), bend(3, 0, 5)];
        expect(matchingPoints(events, { kind: "control_change", controller: 1 }, 0)).toEqual([
            { index: 0, timeSec: 0, value: 10 },
        ]);
        expect(matchingPoints(events, { kind: "control_change", controller: 1 }, null)).toEqual([
            { index: 0, timeSec: 0, value: 10 },
            { index: 1, timeSec: 1, value: 20 },
        ]);
        expect(matchingPoints(events, { kind: "pitch_bend" }, null)).toEqual([
            { index: 3, timeSec: 3, value: 5 },
        ]);
    });
});

describe("snapExpressionTime", () => {
    const base = { grid: testGrid(0.25), snapEnabled: true, noSnap: false, lengthSec: 4 };

    it("吸附开启：落到最近的网格线", () => {
        expect(snapExpressionTime({ ...base, timeSec: 1.13 })).toBe(1.25);
        expect(snapExpressionTime({ ...base, timeSec: 1.06 })).toBe(1);
    });

    it("吸附关闭 / 按住免吸附修饰键：保持原始时间（仍夹在片段内）", () => {
        expect(snapExpressionTime({ ...base, snapEnabled: false, timeSec: 1.13 })).toBe(1.13);
        expect(snapExpressionTime({ ...base, noSnap: true, timeSec: 1.13 })).toBe(1.13);
    });

    it("结果夹在 [0, lengthSec]：吸附不会把点推出去", () => {
        expect(snapExpressionTime({ ...base, timeSec: 3.99 })).toBe(4);
        expect(snapExpressionTime({ ...base, timeSec: -2 })).toBe(0);
        expect(snapExpressionTime({ ...base, noSnap: true, timeSec: 9 })).toBe(4);
    });

    it("步长非法时网格回退到 1/4；非有限时间不产生 NaN", () => {
        expect(snapExpressionTime({ ...base, grid: testGrid(0), timeSec: 1.13 })).toBe(1.25);
        expect(Number.isFinite(snapExpressionTime({ ...base, timeSec: Number.NaN }))).toBe(true);
    });
});
