/**
 * 力度柱投影的**预算**与**失效**（§3.8）。
 *
 * 【为什么是"迭代次数"而不是"耗时"】耗时取决于机器与 JIT，写在测试里只会变成一条
 * 偶发红灯。真正要钉的是复杂度：**一次悬停不许碰整张音符表**。
 *
 * 三条断言：
 *
 * 1. 首次投影是 O(全部音符) —— 一帧一次，这是它的上界；
 * 2. 同一帧的第二次投影**零次**读音符（缓存命中，返回同一个数组对象）；
 * 3. 一次"悬停命中"（投影 + 按点命中）在 5000 枚音符、可见 40 列时 ≤ 60 次迭代。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiViewport } from "./midiViewport";
import { laneVelocityBars } from "./midiLaneProjection";
import { velocityBarAtPoint } from "./midiVelocityLayout";

function view(): MidiViewport {
    const pxPerSec = 10;
    const contentWidthPx = 6000 * pxPerSec;
    return {
        pxPerSec,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        documentWidthPx: contentWidthPx,
        contentWidthPx,
        paddedContentWidthPx: contentWidthPx + 400,
        rowHeightPx: 12,
        viewportWidthPx: 400,
        viewportHeightPx: 96,
    };
}

function noteAt(startSec: number): MidiNote {
    return {
        startSec,
        endSec: startSec + 0.5,
        note: 60,
        velocity: 100,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    };
}

/** 计数用的音符表：读一次下标就 +1。 */
function counting(notes: readonly MidiNote[]) {
    const counter = { reads: 0 };
    const proxy = new Proxy(notes as MidiNote[], {
        get(target, prop, receiver) {
            if (typeof prop === "string" && /^[0-9]+$/.test(prop)) counter.reads += 1;
            return Reflect.get(target, prop, receiver);
        },
    });
    return { proxy, counter };
}

describe("力度柱投影", () => {
    it("同一帧的第二次投影不再读音符（返回同一个数组对象）", () => {
        const notes = Array.from({ length: 5000 }, (_unused, index) => noteAt(index));
        const { proxy, counter } = counting(notes);
        const v = view();

        const first = laneVelocityBars({ notes: proxy, view: v, dpr: 1 });
        expect(counter.reads).toBeGreaterThan(0);

        counter.reads = 0;
        const second = laneVelocityBars({ notes: proxy, view: v, dpr: 1 });
        expect(counter.reads).toBe(0);
        expect(second).toBe(first);
    });

    it("可见区间之外不建组：5000 枚音符只投影出可见的那几十列", () => {
        const notes = Array.from({ length: 5000 }, (_unused, index) => noteAt(index));
        const bars = laneVelocityBars({ notes, view: view(), dpr: 1 });
        // 400px / 10px 每秒 = 40 秒可见，每枚音符 1 秒 ⇒ 40 根柱（+ 余量）。
        expect(bars.length).toBeLessThanOrEqual(60);
        expect(bars.length).toBeGreaterThanOrEqual(35);
    });

    it("一次悬停命中 ≤ 60 次迭代（5000 枚音符、可见 40 列）", () => {
        const notes = Array.from({ length: 5000 }, (_unused, index) => noteAt(index));
        const { proxy, counter } = counting(notes);
        const v = view();
        // 预热：第一帧的投影（O(全部音符)）不算在"悬停"里。
        const rects = laneVelocityBars({ notes: proxy, view: v, dpr: 1 });

        counter.reads = 0;
        velocityBarAtPoint({
            notes: proxy,
            v,
            xPx: 200,
            yPx: 80,
            heightPx: 96,
            tolerancePx: 6,
            rects,
        });
        expect(counter.reads).toBeLessThanOrEqual(60);
    });

    it("音符表换了（draft / pending / confirmed 换层）⇒ 缓存结构性失效", () => {
        const first = Array.from({ length: 3 }, (_unused, index) => noteAt(index));
        const v = view();
        const before = laneVelocityBars({ notes: first, view: v, dpr: 1 });
        // 新数组 = 新键：即便内容一模一样，也必须重算（旧数组不会再有调用方）。
        const second = first.map((note) => ({ ...note }));
        const after = laneVelocityBars({ notes: second, view: v, dpr: 1 });
        expect(after).not.toBe(before);
        expect(after).toHaveLength(before.length);
    });

    it("滚动 / 缩放 / 行高之外的变化也会失效（宽度与 dpr）", () => {
        const notes = Array.from({ length: 10 }, (_unused, index) => noteAt(index));
        const v = view();
        const base = laneVelocityBars({ notes, view: v, dpr: 1 });
        expect(laneVelocityBars({ notes, view: { ...v, viewportWidthPx: 800 }, dpr: 1 })).not.toBe(
            base,
        );
        expect(laneVelocityBars({ notes, view: v, dpr: 2 })).not.toBe(base);
    });
});
