/**
 * 画布文字省略的**测量次数**契约。
 *
 * 【为什么单独钉测量次数】肉眼看不出来：省略结果完全正确，只是每帧对每枚音符
 * 重新 `measureText` 一次。低缩放下 1000 枚 × 60fps 就是 6 万次测量/秒 ——
 * 表现为拖动时的可感抖动，而不是一个"错误"。
 */
import { beforeEach, describe, expect, it, vi } from "vitest";

const measure = vi.hoisted(() =>
    vi.fn((text: string, fontStyle: string, _fontFamily: string) => {
        const size = Number(/(\d+(?:\.\d+)?)px/.exec(fontStyle)?.[1] ?? 12);
        return text.length * size * 0.55;
    }),
);

vi.mock("../timeline/runtime/timelineCanvasStyle", () => ({
    measureTextWidth: (text: string, fontStyle: string, fontFamily: string) =>
        measure(text, fontStyle, fontFamily),
}));

import { clearCanvasTextCache, ellipsizeCanvasText } from "./canvasText";

beforeEach(() => {
    clearCanvasTextCache();
    measure.mockClear();
});

describe("ellipsizeCanvasText 的省略缓存", () => {
    it("同一字符串第二次调用不再测量", () => {
        const first = ellipsizeCanvasText("C#4", 20, "sans-serif");
        const callsAfterFirst = measure.mock.calls.length;
        expect(callsAfterFirst).toBeGreaterThan(0);

        const second = ellipsizeCanvasText("C#4", 20, "sans-serif");
        expect(second).toBe(first);
        expect(measure.mock.calls.length).toBe(callsAfterFirst);
    });

    it("可用宽变化（半像素以上）会重新测量，且结果随宽度变化", () => {
        const wide = ellipsizeCanvasText("C#4", 40, "sans-serif");
        const calls = measure.mock.calls.length;
        const narrow = ellipsizeCanvasText("C#4", 12, "sans-serif");
        expect(measure.mock.calls.length).toBeGreaterThan(calls);
        expect(narrow.length).toBeLessThanOrEqual(wide.length);
    });

    it("亚半像素抖动不打破缓存（缩放拖动时每帧 width 都差 0.03px）", () => {
        ellipsizeCanvasText("C#4", 20, "sans-serif");
        const calls = measure.mock.calls.length;
        ellipsizeCanvasText("C#4", 20.04, "sans-serif");
        expect(measure.mock.calls.length).toBe(calls);
    });

    it("字体不同不串键", () => {
        ellipsizeCanvasText("C#4", 20, "sans-serif");
        const calls = measure.mock.calls.length;
        ellipsizeCanvasText("C#4", 20, "serif");
        expect(measure.mock.calls.length).toBeGreaterThan(calls);
    });

    it("可用宽 ≤ 0 直接返回空串，不测量", () => {
        expect(ellipsizeCanvasText("C#4", 0, "sans-serif")).toBe("");
        expect(measure.mock.calls.length).toBe(0);
    });
});
