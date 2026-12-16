// @vitest-environment jsdom
/**
 * 视口总线 / 网格帧提交的回归。
 *
 * 【为什么必须钉在 DOM 上】本轮最贵的一个缺陷是"网格从来没被提交过"：
 * 传给 BackgroundGrid 的总线 register 是空函数，而帧日志里的 gridScrollLeft
 * 由网格自己 getAxis() 时回报 —— 门禁问的是"网格用了哪个偏移"，缺陷是
 * "这一帧根本没有网格的绘制"。这里用一条**真的**总线把两者连起来，
 * 断言 "内核滚动 → 网格真的画了 → 回报的正是新偏移"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test } from "vitest";

import { BackgroundGrid } from "../timeline/BackgroundGrid";
import { createMidiViewportKernel } from "./midiViewportController";
import { axisOfFrame, createMidiViewportBus } from "./midiViewportController";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

function makeKernel() {
    const kernel = createMidiViewportKernel({ lengthSec: 100 });
    kernel.attach({ scroller: null, spacer: null });
    kernel.setSize(800, 400);
    return kernel;
}

test("kernel frames reach every registered layer with the live projection", () => {
    const kernel = makeKernel();
    const bus = createMidiViewportBus(kernel);
    const painted: number[] = [];
    bus.register({ name: "probe", paint: (axis) => painted.push(axis.scrollLeftPx) }, 10);
    bus.register({ name: "probe-2", paint: () => {} }, 20);
    bus.register({ name: "probe-3", paint: () => {} }, 40);

    kernel.commit({ scrollLeftPx: 74, scrollTopPx: 0, reason: "scroll" });
    kernel.commit({ scrollLeftPx: 148, scrollTopPx: 0, reason: "scroll" });

    expect(painted).toEqual([74, 148]);
    expect(bus.layerCount()).toBe(3);
    bus.dispose();
});

test("axisOfFrame copies the kernel clock one-to-one", () => {
    const kernel = makeKernel();
    const frame = kernel.read();
    const axis = axisOfFrame(frame);
    expect(axis.pxPerSec).toBe(frame.pxPerSec);
    expect(axis.scrollLeftPx).toBe(frame.scrollLeftPx);
    expect(axis.scrollTopPx).toBe(frame.scrollTopPx);
    expect(axis.viewportWidthPx).toBe(frame.viewportWidthPx);
    expect(axis.dpr).toBe(frame.dpr);
});

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
});

afterEach(() => {
    act(() => root.unmount());
    host.remove();
});

/**
 * 网格真的画了，而且用的是**新**偏移。
 *
 * 这条用例在本轮之前必然失败：BackgroundGrid 拿到的 register 是空函数，
 * onPainted 永远不会被调用（网格只在 React 因量化锚点重渲染时顺带画一次）。
 */
test("grid repaints on every viewport frame and reports the offset it used", () => {
    const kernel = makeKernel();
    const bus = createMidiViewportBus(kernel);
    const painted: number[] = [];

    act(() => {
        root.render(
            <BackgroundGrid
                contentWidth={6400}
                contentHeight={400}
                viewportWidth={800}
                pxPerBeat={64}
                grid="1/4"
                beatsPerBar={4}
                viewportBus={bus}
                layerOrder={10}
                weakLineXs={[0, 64, 128, 192, 256]}
                strongLineXs={[0, 256]}
                sticky
                onPainted={(axis) => painted.push(axis.scrollLeftPx)}
            />,
        );
    });

    // 挂载时的那一帧（偏移 0）也会回报一次；之后的两次滚动必须各回报一次新偏移。
    painted.length = 0;
    act(() => {
        kernel.commit({ scrollLeftPx: 74, scrollTopPx: 0, reason: "scroll" });
        kernel.commit({ scrollLeftPx: 149.5, scrollTopPx: 0, reason: "scroll" });
    });

    expect(painted).toEqual([74, 149.5]);
    bus.dispose();
});
