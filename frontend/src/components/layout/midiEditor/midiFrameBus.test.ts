// @vitest-environment jsdom
/**
 * 帧总线：同一帧内多次 `requestFrame` 只跑一次，且图层按注册顺序绘制。
 */
import { describe, expect, it } from "vitest";

import { createMidiViewportKernel } from "./midiViewportKernel";

function fakeScroller() {
    const element = document.createElement("div");
    Object.defineProperties(element, {
        clientWidth: { get: () => 400 },
        clientHeight: { get: () => 300 },
    });
    element.getBoundingClientRect = () =>
        ({
            left: 0,
            top: 0,
            width: 400,
            height: 300,
            right: 400,
            bottom: 300,
            x: 0,
            y: 0,
        }) as DOMRect;
    return element;
}

const nextFrame = () => new Promise((resolve) => setTimeout(resolve, 32));

describe("MidiViewportKernel 帧总线", () => {
    it("同一帧内多次 requestFrame 只跑一次，层序固定", async () => {
        const kernel = createMidiViewportKernel({ lengthSec: 10 });
        kernel.attach({ scroller: fakeScroller(), spacer: null });
        kernel.setSize(400, 300);

        const painted: string[] = [];
        kernel.subscribeFrame({ name: "grid", paint: () => painted.push("grid") });
        kernel.subscribeFrame({ name: "notes", paint: () => painted.push("notes") });
        kernel.subscribeFrame({ name: "lane", paint: () => painted.push("lane") });

        painted.length = 0;
        kernel.requestFrame();
        kernel.requestFrame();
        kernel.requestFrame();
        await nextFrame();

        expect(painted).toEqual(["grid", "notes", "lane"]);
    });
});
