// @vitest-environment jsdom
/**
 * 播放头叠加层的三条像素契约：
 *
 * 1. **fillRect 左缘语义**：`playheadLineLeftViewportPx` 返回的是左缘，线体
 *    必须从那里开始填，而不是以它为中心描边（否则跨两列、发虚）；
 * 2. **整数设备像素宽**：`wholeDevicePxLength(1, dpr)`；
 * 3. **尺寸变化必重绘**：停止播放后展开 / 收起 lane 不得留下残影。
 */
import React from "react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { MidiPlayheadOverlay, type MidiPlayheadCanvasHandle } from "./MidiPlayheadOverlay";
import { resolveMidiEditorColors } from "./midiEditorColors";
import type { MidiViewport } from "./midiViewport";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    static callbacks: Array<() => void> = [];
    constructor(callback: () => void) {
        ResizeObserverStub.callbacks.push(callback);
    }
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

interface RectCall {
    readonly x: number;
    readonly y: number;
    readonly width: number;
    readonly height: number;
}

function createRecordingContext(): {
    ctx: CanvasRenderingContext2D;
    fills: RectCall[];
    clears: RectCall[];
} {
    const fills: RectCall[] = [];
    const clears: RectCall[] = [];
    const noop = () => undefined;
    const ctx = {
        fillStyle: "",
        fillRect(x: number, y: number, width: number, height: number) {
            fills.push({ x, y, width, height });
        },
        clearRect(x: number, y: number, width: number, height: number) {
            clears.push({ x, y, width, height });
        },
        setTransform: noop,
    };
    return {
        ctx: ctx as unknown as CanvasRenderingContext2D,
        fills,
        clears,
    };
}

const VIEW: MidiViewport = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    documentWidthPx: 4000,
    contentWidthPx: 4000,
    paddedContentWidthPx: 4400,
    viewportWidthPx: 400,
    viewportHeightPx: 200,
    rowHeightPx: 12,
};

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    ResizeObserverStub.callbacks = [];
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    vi.restoreAllMocks();
});

function setCanvasSize(canvas: HTMLCanvasElement, width: number, height: number) {
    Object.defineProperty(canvas, "clientWidth", { configurable: true, value: width });
    Object.defineProperty(canvas, "clientHeight", { configurable: true, value: height });
}

async function mount(dpr: number) {
    Object.defineProperty(window, "devicePixelRatio", { configurable: true, value: dpr });
    const recorded = createRecordingContext();
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(
        () => recorded.ctx as never,
    );
    const handleRef: React.RefObject<MidiPlayheadCanvasHandle | null> = { current: null };
    await act(async () => {
        root.render(
            <MidiPlayheadOverlay
                readViewport={() => VIEW}
                subscribePaint={() => () => undefined}
                colors={resolveMidiEditorColors(true)}
                handleRef={handleRef}
            />,
        );
    });
    const canvas = host.querySelector("canvas")!;
    setCanvasSize(canvas, 400, 200);
    return { handleRef, canvas, recorded };
}

describe("MIDI 播放头叠加层", () => {
    it.each([1, 1.25, 1.5, 2])("dpr=%s：线体从左侧缘 fillRect，宽为整数设备像素", async (dpr) => {
        const { handleRef, recorded } = await mount(dpr);
        await act(async () => handleRef.current!.draw(1));
        const fill = recorded.fills.at(-1)!;
        const width = Math.max(1, Math.round(1 * dpr)) / dpr;
        const snapped = Math.round(100 * dpr) / dpr;
        const left =
            (Math.round(width * dpr) % 2 === 1 ? snapped + 0.5 / dpr : snapped) - width / 2;
        expect(fill.x).toBeCloseTo(left, 6);
        expect(fill.width).toBeCloseTo(width, 6);
        expect(fill.y).toBe(0);
        expect(fill.height).toBe(200);
        // 先清整块 backing store（否则旧像素会留在底部）。
        expect(recorded.clears.at(-1)).toMatchObject({ x: 0, y: 0 });
    });

    it("尺寸变化触发重绘（停止播放后不留残影）", async () => {
        const { canvas, recorded } = await mount(1);
        const before = recorded.clears.length;
        setCanvasSize(canvas, 500, 240);
        await act(async () => {
            for (const callback of ResizeObserverStub.callbacks) callback();
        });
        expect(recorded.clears.length).toBeGreaterThan(before);
        expect(recorded.clears.at(-1)).toMatchObject({ x: 0, y: 0, width: 500, height: 240 });
    });
});
