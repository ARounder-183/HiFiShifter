// @vitest-environment jsdom
/**
 * 缩放锚点：连续缩放 20 次，指针下的**内容秒**误差 < 0.5ms。
 *
 * 【为什么用秒而不是像素】像素误差会随缩放率变化（放大后同样的秒差是更多像素），
 * 而用户感知的是"我指着的那个音符跑了没有"——那是秒。
 *
 * 【为什么这里驱动的是 `planZoom` 而不是内核】缩放锚点的**算术**在 2026-12-03 搬进了
 * `midiViewport.planZoom`（纯函数）：内核只负责把算好的目标写进 DOM。锚点保真度是
 * 策略的性质，不是 DOM 的性质 —— 在这里断言它，才能同时在 node 环境里跑（不需要
 * jsdom 的 scroller 桩）。内核侧由 `midiViewportKernel.writeOrder.test.ts` 覆盖。
 */
import { describe, expect, it } from "vitest";

import { createMidiViewportKernel } from "./midiViewportController";
import { applyCommitToView, planZoom, xToSec, type MidiViewport } from "./midiViewport";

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

describe("MIDI 视口缩放锚点", () => {
    it("20 次缩放后指针下的秒数误差 < 0.5ms", () => {
        const kernel = createMidiViewportKernel({ lengthSec: 60 });
        kernel.attach({ scroller: fakeScroller(), spacer: document.createElement("div") });
        kernel.setSize(800, 400);
        kernel.commit({ scrollLeftPx: 400, scrollTopPx: 0, reason: "scroll" });

        const anchorX = 300;
        let view: MidiViewport = kernel.read();
        const before = xToSec(view, anchorX);
        for (let index = 0; index < 20; index += 1) {
            const target = planZoom(
                { view, lengthSec: 60 },
                index % 4 === 3 ? 1 / 1.25 : 1.25,
                anchorX,
            );
            expect(target).not.toBeNull();
            view = applyCommitToView(view, target, 60);
        }
        const after = xToSec(view, anchorX);
        expect(Math.abs(after - before)).toBeLessThan(0.0005);
    });
});
