// @vitest-environment jsdom
/**
 * 自绘滚动条的行为契约。
 *
 * 【为什么必须用 DOM 测】"滚动条拖不动"是一条**行为**缺陷：几何算得再对，没有
 * `pointerdown` 就还是拖不动。旧门禁断言的是源码里出现过某个函数名，它通过了，
 * 滚动条仍然不能拖 —— 这里改成真的发指针事件。
 */
import { describe, expect, it, vi } from "vitest";

import { attachDomScrollbar, syncDomScrollbar } from "./domScrollbar";
import type { ScrollbarGeometry } from "../renderKernel/scrollbars";

function makeBar() {
    const track = document.createElement("div");
    const thumb = document.createElement("div");
    track.append(thumb);
    document.body.append(track);
    track.getBoundingClientRect = () =>
        ({ left: 0, top: 0, width: 200, height: 8, right: 200, bottom: 8, x: 0, y: 0 }) as DOMRect;
    return { track, thumb };
}

function pointer(type: string, init: { clientX?: number; clientY?: number } = {}) {
    return new MouseEvent(type, { bubbles: true, cancelable: true, ...init });
}

const geometry: ScrollbarGeometry = {
    trackLengthPx: 200,
    thumbStartPx: 20,
    thumbLengthPx: 50,
    scrollable: true,
};

describe("attachDomScrollbar", () => {
    it("拖 thumb 100px → 滚动量 = delta × maxScroll / (track - thumb)", () => {
        const { track, thumb } = makeBar();
        let scroll = 0;
        const dispose = attachDomScrollbar({
            axis: "x",
            track,
            thumb,
            getGeometry: () => geometry,
            getScroll: () => scroll,
            getViewportSize: () => 200,
            getMaxScroll: () => 1000,
            setScroll: (next) => {
                scroll = next;
            },
        });

        thumb.dispatchEvent(pointer("pointerdown", { clientX: 30 }));
        window.dispatchEvent(pointer("pointermove", { clientX: 130 }));
        window.dispatchEvent(pointer("pointerup", { clientX: 130 }));

        // 100 / (200 - 50) × 1000 = 666.67
        expect(scroll).toBeCloseTo(666.67, 1);
        dispose();
    });

    it("点轨道前后各翻一页", () => {
        const { track, thumb } = makeBar();
        let scroll = 300;
        const dispose = attachDomScrollbar({
            axis: "x",
            track,
            thumb,
            getGeometry: () => geometry,
            getScroll: () => scroll,
            getViewportSize: () => 200,
            getMaxScroll: () => 1000,
            setScroll: (next) => {
                scroll = next;
            },
        });

        // thumb 之后（20 + 50 = 70 之后）。
        track.dispatchEvent(pointer("pointerdown", { clientX: 150 }));
        expect(scroll).toBe(500);
        // thumb 之前。
        track.dispatchEvent(pointer("pointerdown", { clientX: 5 }));
        expect(scroll).toBe(300);
        dispose();
    });

    it("不可滚动时不吞事件", () => {
        const { track, thumb } = makeBar();
        const dispose = attachDomScrollbar({
            axis: "x",
            track,
            thumb,
            getGeometry: () => ({ ...geometry, scrollable: false }),
            getScroll: () => 0,
            getViewportSize: () => 200,
            getMaxScroll: () => 0,
            setScroll: () => undefined,
        });
        const event = pointer("pointerdown", { clientX: 150 });
        track.dispatchEvent(event);
        expect(event.defaultPrevented).toBe(false);
        dispose();
    });

    it("数位笔 / 触摸不拖 thumb", () => {
        const { track, thumb } = makeBar();
        const setScroll = vi.fn();
        const dispose = attachDomScrollbar({
            axis: "x",
            track,
            thumb,
            getGeometry: () => geometry,
            getScroll: () => 0,
            getViewportSize: () => 200,
            getMaxScroll: () => 1000,
            setScroll,
        });
        const down = new MouseEvent("pointerdown", {
            bubbles: true,
            cancelable: true,
            clientX: 30,
        });
        Object.defineProperty(down, "pointerType", { value: "pen" });
        thumb.dispatchEvent(down);
        window.dispatchEvent(pointer("pointermove", { clientX: 130 }));
        expect(setScroll).not.toHaveBeenCalled();
        dispose();
    });
});

describe("syncDomScrollbar", () => {
    it("不可滚动时隐藏 thumb 并让轨道不吃指针", () => {
        const { track, thumb } = makeBar();
        syncDomScrollbar({
            axis: "x",
            track,
            thumb,
            geometry: { ...geometry, scrollable: false },
        });
        expect(thumb.style.display).toBe("none");
        expect(track.style.pointerEvents).toBe("none");
    });

    it("可滚动时按几何写位置与长度（含 inset）", () => {
        const { track, thumb } = makeBar();
        syncDomScrollbar({ axis: "x", track, thumb, geometry, insetPx: 56 });
        expect(thumb.style.display).toBe("");
        expect(thumb.style.left).toBe("76px");
        expect(thumb.style.width).toBe("50px");
    });
});
