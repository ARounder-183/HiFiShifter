// @vitest-environment jsdom
/**
 * **手势期间的可滚范围延长**（I101）。
 *
 * 墙拆掉之后还剩一个**物理**约束：视口只能滚到 `canvasLengthSec`。把音符拖到右缘
 * 时，边缘自动滚屏会撞在这个上限上 —— 于是"能拖多远"仍然取决于**拖动前**的画布长度。
 *
 * 三条性质：
 * 1. `extendContentTo` 把可滚动的右界推到这一秒（**只增不减**）；
 * 2. 手势期间一次无关的 React 渲染**不会**把它收回去（内核写的是 max）；
 * 3. `releaseContentExtension` 交还给 React 侧的画布长度。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { useMidiViewportState, type MidiEditorViewportApi } from "./useMidiViewportState";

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
const LENGTH_SEC = 30;

function Harness({
    onReady,
    tick,
}: {
    onReady: (api: MidiEditorViewportApi) => void;
    tick: number;
}) {
    const api = useMidiViewportState({
        lengthSec: LENGTH_SEC,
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
        <div data-tick={tick}>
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

async function mount(tick = 0): Promise<MidiEditorViewportApi> {
    await act(async () => {
        root.render(<Harness tick={tick} onReady={(next) => (api = next)} />);
    });
    expect(api).not.toBeNull();
    return api!;
}

/** 内核此刻的右界（秒）：内容宽 ÷ 缩放。 */
function contentLengthSec(target: MidiEditorViewportApi): number {
    const frame = target.kernel.read();
    return frame.contentWidthPx / frame.pxPerSec;
}

describe("extendContentTo / releaseContentExtension", () => {
    it("把可滚动的右界推到这一秒（只增不减）", async () => {
        const viewport = await mount();
        const before = contentLengthSec(viewport);
        expect(before).toBeGreaterThanOrEqual(LENGTH_SEC - 1e-6);

        await act(async () => viewport.extendContentTo(before + 40));
        const extended = contentLengthSec(viewport);
        expect(extended).toBeGreaterThan(before + 39);

        // 往回收的请求被忽略（手势只会把边界推得更远）。
        await act(async () => viewport.extendContentTo(before + 10));
        expect(contentLengthSec(viewport)).toBeCloseTo(extended, 6);
    });

    it("手势期间一次无关的 React 渲染不会把它收回去", async () => {
        const viewport = await mount();
        await act(async () => viewport.extendContentTo(400));
        const extended = contentLengthSec(viewport);
        expect(extended).toBeGreaterThan(300);

        // 一次无关提交（内核的长度写入 effect 会重跑）。
        await act(async () => {
            root.render(<Harness tick={1} onReady={(next) => (api = next)} />);
        });
        expect(contentLengthSec(viewport)).toBeCloseTo(extended, 6);
    });

    it("release 之后交还给 React 侧的画布长度", async () => {
        const viewport = await mount();
        const before = contentLengthSec(viewport);
        await act(async () => viewport.extendContentTo(400));
        expect(contentLengthSec(viewport)).toBeGreaterThan(before);

        await act(async () => viewport.releaseContentExtension());
        expect(contentLengthSec(viewport)).toBeCloseTo(before, 6);
        // 幂等：再 release 一次什么都不改。
        await act(async () => viewport.releaseContentExtension());
        expect(contentLengthSec(viewport)).toBeCloseTo(before, 6);
    });
});
