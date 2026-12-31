// @vitest-environment jsdom
/**
 * 帧总线：同一帧内多次 `requestFrame` 只跑一次，且图层按注册顺序绘制。
 *
 * 【为什么要自己接管 rAF】内核在**模块求值期**就把 `globalThis.requestAnimationFrame`
 * 取进了闭包（见 `midiViewportKernel.ts` 的 `const raf = ...`），之后再 `spyOn`
 * 已经晚了。所以这里先装一个手动泵、再 `await import` 内核 —— 帧什么时候到由
 * 用例说了算。
 *
 * 【为什么不"睡一觉再断言"】等真实帧的写法把结论绑在机器负载上：满载时帧可以
 * 晚到任意长时间，断言看到的是"一次都没画"，而产品行为其实是对的。手动泵让
 * 这条契约（帧前 0 次、帧后每层各 1 次、顺序固定）变成确定的事实。
 */
import { describe, expect, it } from "vitest";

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

describe("MidiViewportKernel 帧总线", () => {
    it("同一帧内多次 requestFrame 只跑一次，层序固定", async () => {
        const queue: FrameRequestCallback[] = [];
        const originalRaf = globalThis.requestAnimationFrame;
        const originalCancel = globalThis.cancelAnimationFrame;
        globalThis.requestAnimationFrame = ((callback: FrameRequestCallback) => {
            queue.push(callback);
            return queue.length;
        }) as typeof globalThis.requestAnimationFrame;
        globalThis.cancelAnimationFrame = ((id: number) => {
            queue[id - 1] = () => undefined;
        }) as typeof globalThis.cancelAnimationFrame;
        try {
            // 内核在模块求值期捕获 rAF，因此必须在装好泵之后再 import。
            const { createMidiViewportKernel } = await import("./midiViewportController");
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

            // 帧还没到：一次都不该画，而且只排了**一帧**（三次请求合并）。
            expect(painted).toEqual([]);
            expect(queue).toHaveLength(1);

            for (const callback of queue.splice(0)) callback(0);

            // 一帧：三个图层按注册顺序各画一次。
            expect(painted).toEqual(["grid", "notes", "lane"]);
        } finally {
            globalThis.requestAnimationFrame = originalRaf;
            globalThis.cancelAnimationFrame = originalCancel;
        }
    });
});
