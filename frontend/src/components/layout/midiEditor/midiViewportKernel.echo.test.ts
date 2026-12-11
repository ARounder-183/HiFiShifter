// @vitest-environment jsdom
/**
 * 回声判据：**程序化写入触发的 scroll 事件不得被当成用户滚动**。
 *
 * 旧实现的 `onScroll` 无条件采纳 `scroller.scrollLeft`。缩放时内核先写滚动位置、
 * 浏览器按**旧**范围夹取、再触发 scroll —— 被夹取的值就这样永久写回了视口。
 */
import { describe, expect, it } from "vitest";

import { createMidiViewportKernel } from "./midiViewportController";

function fakeScroller(width = 400, height = 300) {
    const element = document.createElement("div");
    Object.defineProperties(element, {
        clientWidth: { get: () => width },
        clientHeight: { get: () => height },
    });
    element.getBoundingClientRect = () =>
        ({ left: 0, top: 0, width, height, right: width, bottom: height, x: 0, y: 0 }) as DOMRect;
    return element;
}

describe("MidiViewportKernel 回声判据", () => {
    it("镜像回写引起的 scroll 事件不改变 live，也不触发重绘", () => {
        const kernel = createMidiViewportKernel({ lengthSec: 10 });
        const scroller = fakeScroller();
        kernel.attach({ scroller, spacer: null });
        kernel.setSize(400, 300);

        let notified = 0;
        kernel.subscribe(() => {
            notified += 1;
        });

        kernel.commit({ scrollLeftPx: 120, scrollTopPx: 0, reason: "scroll" });
        const base = notified;
        // 浏览器把写进去的值原样报回来（量化误差 0.5px 以内）。
        scroller.scrollLeft = 120;
        scroller.scrollTop = 0;
        kernel.onNativeScroll();
        expect(notified).toBe(base);
        expect(kernel.read().scrollLeftPx).toBe(120);
    });

    it("用户滚动（不同的值）会被采纳", () => {
        const kernel = createMidiViewportKernel({ lengthSec: 10 });
        const scroller = fakeScroller();
        kernel.attach({ scroller, spacer: null });
        kernel.setSize(400, 300);
        kernel.commit({ scrollLeftPx: 120, scrollTopPx: 0, reason: "scroll" });

        scroller.scrollLeft = 180;
        kernel.onNativeScroll();
        expect(kernel.read().scrollLeftPx).toBe(180);
    });
});
