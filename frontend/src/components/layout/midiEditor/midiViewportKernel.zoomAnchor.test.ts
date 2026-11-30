// @vitest-environment jsdom
/**
 * 缩放锚点：连续缩放 20 次，指针下的**内容秒**误差 < 0.5ms。
 *
 * 【为什么用秒而不是像素】像素误差会随缩放率变化（放大后同样的秒差是更多像素），
 * 而用户感知的是"我指着的那个音符跑了没有"——那是秒。
 */
import { describe, expect, it } from "vitest";

import { createMidiViewportKernel } from "./midiViewportKernel";
import { xToSec } from "./midiViewport";

function fakeScroller(width = 800, height = 400) {
    const element = document.createElement("div");
    Object.defineProperties(element, {
        clientWidth: { get: () => width },
        clientHeight: { get: () => height },
    });
    element.getBoundingClientRect = () =>
        ({ left: 0, top: 0, width, height, right: width, bottom: height, x: 0, y: 0 }) as DOMRect;
    return element;
}

describe("MidiViewportKernel 缩放锚点", () => {
    it("20 次缩放后指针下的秒数误差 < 0.5ms", () => {
        const kernel = createMidiViewportKernel({ lengthSec: 60 });
        kernel.attach({ scroller: fakeScroller(), spacer: document.createElement("div") });
        kernel.setSize(800, 400);
        kernel.setScroll(400, 0);

        const anchorX = 300;
        const before = xToSec(kernel.read(), anchorX);
        for (let index = 0; index < 20; index += 1) {
            kernel.zoomBy(index % 4 === 3 ? 1 / 1.25 : 1.25, anchorX);
        }
        const after = xToSec(kernel.read(), anchorX);
        expect(Math.abs(after - before)).toBeLessThan(0.0005);
    });
});
