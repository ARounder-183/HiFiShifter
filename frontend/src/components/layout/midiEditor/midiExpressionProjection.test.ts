/**
 * 控制器点的**可见投影**（绘制专用）。
 *
 * 【为什么这条值得单测】一条 5000 点的 CC 曲线整表 `map + sort` 是每帧 O(n log n)。
 * 投影只处理窗口内的点，并按「事件表引用 + 视口」缓存。缓存键漏一项（高度 / dpr）
 * 不会崩，只会画出上一帧的 y —— 拖动行高时点会"跟不上"。
 */
import { describe, expect, it } from "vitest";

import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import { laneExpressionProjection } from "./midiExpressionProjection";
import type { MidiViewport } from "./midiViewport";
import { MIDI_DEFAULT_ROW_HEIGHT_PX } from "./midiViewport";

const CC11 = { kind: "control_change", controller: 11 } as const;

function cc(timeSec: number, value: number): MidiExpressionEvent {
    return { timeSec, kind: { type: "control_change", channel: 0, controller: 11, value } };
}

const VIEW: MidiViewport = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    documentWidthPx: 100_000,
    contentWidthPx: 100_000,
    paddedContentWidthPx: 100_400,
    rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
    viewportWidthPx: 400,
    viewportHeightPx: 120,
};

function many(count: number): MidiExpressionEvent[] {
    return Array.from({ length: count }, (_unused, index) => cc(index * 0.5, index % 128));
}

describe("laneExpressionProjection", () => {
    it("5000 个点只投影视口里那几十个", () => {
        const events = many(5000);
        const projection = laneExpressionProjection({
            events,
            source: CC11,
            channel: 0,
            view: VIEW,
            heightPx: 120,
            dpr: 1,
        });
        // 视口 400px / 100px-per-sec = 4 秒；每 0.5 秒一个点 ⇒ 9 个 + 1 个引导点。
        expect(projection.points.length).toBeLessThan(20);
        expect(projection.points.length).toBeGreaterThan(1);
    });

    it("左侧多带一个引导点（阶梯曲线的当前值来自它）", () => {
        const events = [cc(0, 10), cc(10, 20), cc(11, 30)];
        const projection = laneExpressionProjection({
            events,
            source: CC11,
            channel: 0,
            view: { ...VIEW, scrollLeftPx: 500 }, // 视口从 5 秒开始
            heightPx: 120,
            dpr: 1,
        });
        expect(projection.points[0]!.timeSec).toBe(0);
        expect(projection.firstVisible).toBe(1);
    });

    it("同一个事件表 + 同一个视口返回同一份（缓存）", () => {
        const events = many(100);
        const args = {
            events,
            source: CC11,
            channel: 0,
            view: VIEW,
            heightPx: 120,
            dpr: 1,
        };
        expect(laneExpressionProjection(args)).toBe(laneExpressionProjection(args));
    });

    it("滚动 / 缩放 / 高度 / dpr 变化都让缓存失效", () => {
        const events = many(100);
        const base = { events, source: CC11, channel: 0, view: VIEW, heightPx: 120, dpr: 1 };
        const first = laneExpressionProjection(base);
        expect(laneExpressionProjection({ ...base, view: { ...VIEW, scrollLeftPx: 50 } })).not.toBe(
            first,
        );
        expect(laneExpressionProjection({ ...base, view: { ...VIEW, pxPerSec: 200 } })).not.toBe(
            first,
        );
        expect(laneExpressionProjection({ ...base, heightPx: 60 })).not.toBe(first);
        expect(laneExpressionProjection({ ...base, dpr: 2 })).not.toBe(first);
    });

    it("空表返回空投影", () => {
        const projection = laneExpressionProjection({
            events: [],
            source: CC11,
            channel: 0,
            view: VIEW,
            heightPx: 120,
            dpr: 1,
        });
        expect(projection.points).toEqual([]);
        expect(projection.firstVisible).toBe(0);
    });
});
