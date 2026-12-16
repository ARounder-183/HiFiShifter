// @vitest-environment jsdom
/**
 * **文档宽 / 可滚上限 / 可见滚动条**三者的分离（I101）。
 *
 * 用户报告的"每一次拖拽都会让底部水平滚动条的总长度变化"，根因只有一个：
 * 手势期间写的是**文档长度**。本文件钉住修复后的三条性质：
 *
 * 1. 扩展**只**推远可滚上限，`documentWidthPx` 一个像素都不动；
 * 2. 滚动条的 thumb 长度在整个扩展期间完全相同；
 * 3. 交还是两阶段的：文档真的变了才按新文档重算，没变则下一帧交还。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { useMidiViewportState, type MidiEditorViewportApi } from "./useMidiViewportState";
import { midiScrollbarGeometry } from "./midiScrollbar";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const WHEEL_BINDINGS = {
    horizontalZoom: { key: "Control", ctrl: true, shift: false, alt: false },
    verticalZoom: { key: "Alt", ctrl: false, shift: false, alt: true },
    scrollHorizontal: { key: "Shift", ctrl: false, shift: true, alt: false },
    scrollVertical: { key: "", ctrl: false, shift: false, alt: false },
    keysVerticalScroll: { key: "", ctrl: false, shift: false, alt: false },
    keysVerticalZoom: { key: "Alt", ctrl: false, shift: false, alt: true },
    keysHorizontalZoom: { key: "Control", ctrl: true, shift: false, alt: false },
    scrollbarZoom: { key: "Control", ctrl: true, shift: false, alt: false },
};

const ROOT_REF = { current: null } as React.RefObject<HTMLElement | null>;

function Harness({
    onReady,
    tick,
    lengthSec,
}: {
    onReady: (api: MidiEditorViewportApi) => void;
    tick: number;
    lengthSec: number;
}) {
    const api = useMidiViewportState({
        lengthSec,
        primaryUnit: "seconds",
        secondaryUnit: "none",
        bpm: 120,
        beatsPerBar: 4,
        grid: "1/16",
        minLabelSpacingPx: 60,
        minGridSpacingPx: 8,
        swingPercent: 0,
        tempoMap: null,
        wheelBindings: WHEEL_BINDINGS as never,
        initialViewport: null,
        restoreKey: "k",
        playheadZoomEnabled: false,
        readPlayheadSourceSec: () => null,
        rootRef: ROOT_REF,
    });
    onReady(api);
    // `tick` 只用来强制一次无关的 React 提交（模拟"拖动期间别的状态变了"）。
    return (
        <div data-tick={tick} data-length={lengthSec}>
            <div ref={api.setScroller} style={{ width: 800, height: 400 }}>
                <div ref={api.setSpacer} />
            </div>
        </div>
    );
}

let host: HTMLDivElement;
let root: Root;
let api: MidiEditorViewportApi | null = null;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    api = null;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(lengthSec = 30, tick = 0): Promise<MidiEditorViewportApi> {
    await act(async () => {
        root.render(<Harness tick={tick} lengthSec={lengthSec} onReady={(next) => (api = next)} />);
    });
    expect(api).not.toBeNull();
    return api!;
}

async function rerender(lengthSec: number, tick: number): Promise<void> {
    await act(async () => {
        root.render(<Harness tick={tick} lengthSec={lengthSec} onReady={(next) => (api = next)} />);
    });
}

/** 跑一帧 rAF（交还的兜底路径要它）。 */
async function nextFrame(): Promise<void> {
    await act(async () => {
        await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
    });
}

/** 内核此刻的**文档**宽（CSS px）。 */
function documentWidthPx(target: MidiEditorViewportApi): number {
    return target.kernel.read().documentWidthPx;
}

/** 内核此刻的**可滚上限**（CSS px）。 */
function contentWidthPx(target: MidiEditorViewportApi): number {
    return target.kernel.read().contentWidthPx;
}

describe("extendContentTo / releaseContentExtension", () => {
    it("扩展绝不缩短文档：指针在 2 秒处也不会把 30 秒的文档改成 4 秒", async () => {
        const viewport = await mount(30);
        const documentBefore = documentWidthPx(viewport);
        expect(documentBefore).toBeGreaterThanOrEqual(30 * 64 - 1);

        // 指针在 2 秒处 + 一小节（2 秒）= 4 秒：远小于文档。
        await act(async () => viewport.extendContentTo(4));

        expect(documentWidthPx(viewport)).toBe(documentBefore);
        expect(contentWidthPx(viewport)).toBe(documentBefore);
    });

    it("扩展只推远可滚上限：documentWidthPx 不变，contentWidthPx 变大", async () => {
        const viewport = await mount(30);
        const documentBefore = documentWidthPx(viewport);

        await act(async () => viewport.extendContentTo(40));

        expect(documentWidthPx(viewport)).toBe(documentBefore);
        expect(contentWidthPx(viewport)).toBeCloseTo(40 * 64, 0);
        expect(contentWidthPx(viewport)).toBeGreaterThan(documentBefore);

        // 往回收的请求被忽略（一次手势只会把边界推得更远）。
        await act(async () => viewport.extendContentTo(35));
        expect(contentWidthPx(viewport)).toBeCloseTo(40 * 64, 0);
    });

    it("滚动条的 thumb 长度在整个扩展期间完全相同", async () => {
        const viewport = await mount(30);
        const before = midiScrollbarGeometry(viewport.kernel.read(), "x");

        await act(async () => viewport.extendContentTo(40));
        const during = midiScrollbarGeometry(viewport.kernel.read(), "x");

        expect(during.trackLengthPx).toBe(before.trackLengthPx);
        expect(during.thumbLengthPx).toBe(before.thumbLengthPx);
        expect(during.thumbStartPx).toBe(before.thumbStartPx);
    });

    it("手势期间一次无关的 React 渲染不会把它收回去", async () => {
        const viewport = await mount(30);
        await act(async () => viewport.extendContentTo(400));
        const extended = contentWidthPx(viewport);
        expect(extended).toBeGreaterThan(300 * 64);

        // 一次无关提交（文档长度写入的 layout effect 会重跑）。
        await rerender(30, 1);
        expect(contentWidthPx(viewport)).toBeCloseTo(extended, 6);
        expect(documentWidthPx(viewport)).toBeCloseTo(30 * 64, 6);
    });

    it("文档长度没变：下一帧交还，可滚上限回到文档", async () => {
        const viewport = await mount(30);
        const documentBefore = documentWidthPx(viewport);
        await act(async () => viewport.extendContentTo(400));
        expect(contentWidthPx(viewport)).toBeGreaterThan(documentBefore);

        await act(async () => viewport.releaseContentExtension());
        await nextFrame();

        expect(contentWidthPx(viewport)).toBeCloseTo(documentBefore, 6);
        expect(documentWidthPx(viewport)).toBeCloseTo(documentBefore, 6);
    });

    it("文档长度真的变了：按**新**文档交还，不先缩回旧文档", async () => {
        const viewport = await mount(30);
        await act(async () => viewport.extendContentTo(40));
        expect(contentWidthPx(viewport)).toBeGreaterThan(30 * 64);

        await act(async () => viewport.releaseContentExtension());
        // 同一次提交把文档改到 40 秒（内容被拖远了）。
        await rerender(40, 1);

        expect(documentWidthPx(viewport)).toBeCloseTo(40 * 64, 6);
        expect(contentWidthPx(viewport)).toBeCloseTo(40 * 64, 6);

        // 兜底 rAF 不再改变任何东西。
        const settled = contentWidthPx(viewport);
        await nextFrame();
        expect(contentWidthPx(viewport)).toBeCloseTo(settled, 6);
    });

    it("release 是幂等的", async () => {
        const viewport = await mount(30);
        const documentBefore = documentWidthPx(viewport);
        await act(async () => viewport.extendContentTo(400));

        await act(async () => viewport.releaseContentExtension());
        await nextFrame();
        await act(async () => viewport.releaseContentExtension());
        await nextFrame();

        expect(contentWidthPx(viewport)).toBeCloseTo(documentBefore, 6);
    });

    it("交还之后仍能再扩展（第二次手势）", async () => {
        const viewport = await mount(30);
        const documentBefore = documentWidthPx(viewport);

        await act(async () => viewport.extendContentTo(400));
        await act(async () => viewport.releaseContentExtension());
        await nextFrame();
        expect(contentWidthPx(viewport)).toBeCloseTo(documentBefore, 6);

        await act(async () => viewport.extendContentTo(40));
        expect(contentWidthPx(viewport)).toBeGreaterThan(documentBefore);
        expect(documentWidthPx(viewport)).toBeCloseTo(documentBefore, 6);
    });
});
