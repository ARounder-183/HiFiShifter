/**
 * 渲染视口的发布 / 订阅语义，以及"只有一个发布者"的源码门禁。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
    isSameRenderViewport,
    publishRenderViewport,
    readRenderViewport,
    resetRenderViewportForTests,
    subscribeRenderViewport,
} from "./renderViewport";

const base = {
    param: "pitch",
    pxPerSec: 150,
    scrollLeftPx: 0,
    widthPx: 800,
    heightPx: 600,
    valueCenter: 60,
    valueSpan: 24,
    dpr: 1,
};

beforeEach(() => {
    resetRenderViewportForTests();
});

describe("renderViewport", () => {
    it("发布后可同步读回，并派生同参数的轴", () => {
        const published = publishRenderViewport(base);
        expect(readRenderViewport()).toBe(published);
        expect(published.axis.pxPerSec).toBe(150);
        expect(published.axis.scrollLeftPx).toBe(0);
        expect(published.axis.viewportWidthPx).toBe(800);
        expect(published.axis.dpr).toBe(1);
    });

    it("任何字段变化都让 revision +1；无变化不 +1", () => {
        const first = publishRenderViewport(base);
        expect(first.revision).toBe(1);
        const same = publishRenderViewport({ ...base });
        expect(same.revision).toBe(1);
        const moved = publishRenderViewport({ ...base, scrollLeftPx: 40 });
        expect(moved.revision).toBe(2);
    });

    it("订阅是同步的（同一任务内重绘，滚动不会差一帧）", () => {
        const seen: number[] = [];
        subscribeRenderViewport((next) => seen.push(next.revision));
        publishRenderViewport(base);
        // 没有 await：回调必须已经跑过。
        expect(seen).toEqual([1]);
    });

    it("退订后不再收到", () => {
        const listener = vi.fn();
        const unsubscribe = subscribeRenderViewport(listener);
        unsubscribe();
        publishRenderViewport(base);
        expect(listener).not.toHaveBeenCalled();
    });

    it("isSameRenderViewport 忽略派生字段、逐字段比较", () => {
        expect(isSameRenderViewport(base, { ...base })).toBe(true);
        expect(isSameRenderViewport(base, { ...base, valueSpan: 25 })).toBe(false);
        expect(isSameRenderViewport(base, { ...base, param: "volume" })).toBe(false);
    });

    it("非法尺寸不会让轴除零（钳到安全值）", () => {
        const published = publishRenderViewport({ ...base, widthPx: 0, pxPerSec: 0 });
        expect(published.axis.viewportWidthPx).toBeGreaterThanOrEqual(1);
        expect(published.axis.pxPerSec).toBeGreaterThan(0);
    });
});

describe("renderViewport 源码门禁", () => {
    // vitest 的 cwd 是 frontend/（与 midiEditorChrome.test.ts 同一口径）。
    const root = join("src", "components", "layout", "pianoRoll");

    function stripComments(text: string): string {
        return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^\s*\/\/.*$/gm, "");
    }

    it("绘制层只从渲染视口取投影", () => {
        const canvas = stripComments(
            readFileSync(join(root, "MidiNotePreviewCanvas.tsx"), "utf8"),
        );
        expect(canvas).toContain("readRenderViewport()");
        expect(canvas).toContain("subscribeRenderViewport");
        expect(canvas).not.toContain("GestureViewportBus");
        expect(canvas).not.toContain("createTimelineAxis");
    });

    it("主画布的帧入口是唯一的发布点", () => {
        const draw = stripComments(
            readFileSync(join(root, "panel", "drawFrame.ts"), "utf8"),
        );
        expect(draw).toContain("publishRenderViewport(");
    });
});
