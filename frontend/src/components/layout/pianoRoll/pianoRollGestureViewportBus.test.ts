/**
 * 手势视口总线：合并、早退、只走微任务。
 *
 * 【本轮的关键契约】它**不是绘制通道** —— 绘制读 `panel/renderViewport.ts`。
 * 这里只钉住重放语义（同一微任务多次发布合并成一次、值不变不广播）。
 */
import { describe, expect, it, vi } from "vitest";

import {
    isSameGestureViewport,
    pianoRollGestureViewportBus,
    type PianoRollGestureViewport,
} from "./pianoRollGestureViewportBus";

const base: PianoRollGestureViewport = {
    scrollLeftPx: 0,
    pxPerSec: 150,
    viewportWidthPx: 800,
    viewportHeightPx: 600,
    param: "pitch",
    valueCenter: 60,
    valueSpan: 24,
    dpr: 1,
};

describe("pianoRollGestureViewportBus", () => {
    it("同步读回最新值", () => {
        const unsubscribe = pianoRollGestureViewportBus.subscribe(() => {});
        pianoRollGestureViewportBus.publish(base);
        /*
         * 【为什么是 toEqual 而不是 toBe】publish 对"值没变"是早退的（那正是
         * 下一条用例要钉的语义）。若前面的用例已经发布过一份逐字段相等的视口，
         * current 保留的就是**那一个对象**，toBe 会因为身份不同而红 —— 那是
         * 用例顺序在说话，不是行为错。这里要验的是"同步就能读回最新值"。
         */
        expect(pianoRollGestureViewportBus.get()).toEqual(base);
        unsubscribe();
    });

    it("值不变不广播", async () => {
        const listener = vi.fn();
        const unsubscribe = pianoRollGestureViewportBus.subscribe(listener);
        pianoRollGestureViewportBus.publish({ ...base, scrollLeftPx: 0 });
        await Promise.resolve();
        listener.mockClear();
        pianoRollGestureViewportBus.publish({ ...base, scrollLeftPx: 0 });
        await Promise.resolve();
        expect(listener).not.toHaveBeenCalled();
        unsubscribe();
    });

    it("同一微任务内的多次发布只投递最后一个", async () => {
        const listener = vi.fn();
        const unsubscribe = pianoRollGestureViewportBus.subscribe(listener);
        pianoRollGestureViewportBus.publish({ ...base, scrollLeftPx: 1 });
        pianoRollGestureViewportBus.publish({ ...base, scrollLeftPx: 2 });
        pianoRollGestureViewportBus.publish({ ...base, scrollLeftPx: 3 });
        await Promise.resolve();
        expect(listener).toHaveBeenCalledTimes(1);
        expect(listener.mock.calls[0]![0].scrollLeftPx).toBe(3);
        unsubscribe();
    });

    it("isSameGestureViewport 逐字段比较", () => {
        expect(isSameGestureViewport(base, { ...base })).toBe(true);
        expect(isSameGestureViewport(base, { ...base, valueCenter: 61 })).toBe(false);
        expect(isSameGestureViewport(null, base)).toBe(false);
    });
});
