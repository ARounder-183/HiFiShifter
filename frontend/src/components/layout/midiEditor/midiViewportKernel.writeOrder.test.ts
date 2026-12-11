// @vitest-environment jsdom
/**
 * 写入顺序：**先 spacer 尺寸，后滚动位置**。
 *
 * 【为什么这条是承重的】缩放时 `contentWidth = pxPerSec × length` 会变大。若先写
 * `scrollLeft`，浏览器按**旧**的 scrollWidth 夹取目标值，再触发 scroll —— 回声判据
 * 会正确地忽略它，但 live 已经停在被夹取的位置上了，用户看到"缩放后位置漂了"。
 *
 * 这里用一个会**按当前 spacer 宽度夹取**的 scroller 桩复现那个浏览器行为。
 */
import { describe, expect, it } from "vitest";

import { createMidiViewportKernel } from "./midiViewportController";
import { planZoom } from "./midiViewport";

function clampingScroller(width: number, height: number, readContentWidth: () => number) {
    const element = document.createElement("div");
    let left = 0;
    let top = 0;
    const order: string[] = [];
    Object.defineProperties(element, {
        clientWidth: { get: () => width },
        clientHeight: { get: () => height },
        scrollLeft: {
            get: () => left,
            set: (value: number) => {
                order.push("scrollLeft");
                const max = Math.max(0, readContentWidth() - width);
                left = Math.max(0, Math.min(max, value));
            },
        },
        scrollTop: {
            get: () => top,
            set: (value: number) => {
                order.push("scrollTop");
                top = Math.max(0, Math.min(Math.max(0, 128 * 12 - height), value));
            },
        },
    });
    element.getBoundingClientRect = () =>
        ({ left: 0, top: 0, width, height, right: width, bottom: height, x: 0, y: 0 }) as DOMRect;
    return { element, order };
}

describe("MidiViewportKernel 写入顺序", () => {
    it("缩放时先写 spacer 宽度、后写 scrollLeft，位置不被旧范围夹取", () => {
        const spacer = document.createElement("div");
        // 浏览器读的是 scrollWidth —— 它由 spacer 的当前宽度决定。
        const readContentWidth = () => Number.parseFloat(spacer.style.width) || 0;
        const { element, order } = clampingScroller(400, 300, readContentWidth);
        const kernel = createMidiViewportKernel({ lengthSec: 4 });
        kernel.attach({ scroller: element, spacer });
        kernel.setSize(400, 300);

        /*
         * spacer 是**内容外层**宽（= 内容宽 + 视口宽），与原生 `scrollWidth` 同口径：
         * 4 秒 × 64px/s = 256，加视口 400 ⇒ 656。桩按 `宽 − 视口` 夹取，正好等于
         * 内核允许的上限（= 内容宽），两者不会分叉。
         */
        spacer.style.width = "656px";
        kernel.commit({ scrollLeftPx: 200, scrollTopPx: 0, reason: "scroll" });
        expect(kernel.read().scrollLeftPx).toBe(200);

        order.length = 0;
        const zoom = planZoom({ view: kernel.read(), lengthSec: 4 }, 2, 0);
        expect(zoom).not.toBeNull();
        kernel.commit(zoom!);
        // 4 秒 × 128px/s = 512，加视口 400 ⇒ 912。
        expect(spacer.style.width).toBe("912px");
        // 指针在 x=0、锚点秒 = 200/64 = 3.125 ⇒ 目标 = 3.125 × 128 = 400。
        expect(kernel.read().scrollLeftPx).toBeCloseTo(400, 5);
        // 写入顺序：scrollLeft 只在 spacer 已更新之后发生（内容宽度在 setter 里读到的
        // 就是新值，因此没有被夹到旧上限 272）。
        expect(order[0]).toBe("scrollLeft");
    });
});
