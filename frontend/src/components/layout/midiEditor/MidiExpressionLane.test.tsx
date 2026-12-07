// @vitest-environment jsdom
/**
 * 控制器行的两条上屏契约。
 *
 * 1. CC 画成**阶梯**（水平段 + 垂直跳变），不是折线 —— 画错会让"值什么时候变"读错；
 * 2. 只读形态**不接** pointerdown（含 sys_ex / meta 的 take 不能写）。
 *
 * jsdom 没有 2D 上下文：这里桩一个记录型上下文，只断言"画了哪些点 / 哪些线"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import { resolveMidiEditorColors } from "./midiEditorColors";
import { MidiExpressionLane } from "./MidiExpressionLane";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const COLORS = resolveMidiEditorColors(true);
const VIEWPORT = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    contentWidthPx: 1000,
    paddedContentWidthPx: 1400,
    rowHeightPx: 12,
    viewportWidthPx: 400,
    viewportHeightPx: 72,
};

const CC_EVENTS: readonly MidiExpressionEvent[] = [
    { timeSec: 0.5, kind: { type: "control_change", channel: 0, controller: 11, value: 20 } },
    { timeSec: 1.5, kind: { type: "control_change", channel: 0, controller: 11, value: 100 } },
];

interface Recording {
    points: Array<{ x: number; y: number }>;
    lines: Array<{ x: number; y: number }>;
}

function createRecordingContext(): { ctx: CanvasRenderingContext2D; rec: Recording } {
    const rec: Recording = { points: [], lines: [] };
    const noop = () => undefined;
    const ctx = {
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
        globalAlpha: 1,
        font: "",
        textBaseline: "",
        textAlign: "",
        fillRect(x: number, y: number, width: number) {
            if (String(this.fillStyle) === COLORS.expressionPoint && width > 0) {
                rec.points.push({ x, y });
            }
        },
        clearRect: noop,
        strokeRect: noop,
        beginPath: noop,
        moveTo: noop,
        lineTo(x: number, y: number) {
            rec.lines.push({ x, y });
        },
        stroke: noop,
        save: noop,
        restore: noop,
        rect: noop,
        clip: noop,
        fillText: noop,
        setTransform: noop,
        measureText: () => ({ width: 10 }),
    };
    return { ctx: ctx as unknown as CanvasRenderingContext2D, rec };
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

function stubCanvasRect(): void {
    HTMLCanvasElement.prototype.getBoundingClientRect = function () {
        return {
            x: 0,
            y: 0,
            width: 400,
            height: 72,
            top: 0,
            left: 0,
            right: 400,
            bottom: 72,
            toJSON: () => ({}),
        } as DOMRect;
    } as never;
}

async function mount(
    events: readonly MidiExpressionEvent[],
    options: { readOnly?: boolean; onPointerDown?: () => void } = {},
): Promise<Recording> {
    stubCanvasRect();
    const { ctx, rec } = createRecordingContext();
    HTMLCanvasElement.prototype.getContext = (() => ctx) as never;
    await act(async () => {
        root.render(
            <MidiExpressionLane
                ticks={[]}
                readEvents={() => events}
                readNotes={() => []}
                readSelected={() => new Set()}
                source={{ kind: "control_change", controller: 11 }}
                channel={0}
                colors={COLORS}
                fontFamily="sans-serif"
                readViewport={() => VIEWPORT}
                subscribePaint={() => () => undefined}
                readOnly={options.readOnly}
                onPointerDown={options.onPointerDown}
                onPointerMove={() => undefined}
                onPointerLeave={() => undefined}
            />,
        );
    });
    return rec;
}

describe("MidiExpressionLane", () => {
    it("CC 画成阶梯：水平段 + 垂直跳变，两个点都上屏", async () => {
        const rec = await mount(CC_EVENTS);
        // 两个点各一个 2.5px 方点。
        expect(rec.points).toHaveLength(2);
        expect(rec.points[0]!.x).toBeLessThan(rec.points[1]!.x);
        // 阶梯 = 两次 lineTo（水平到下一个 x、再垂直跳变）。
        expect(rec.lines.length).toBeGreaterThanOrEqual(2);
        const [horizontal, vertical] = rec.lines.slice(-2);
        // 点被 `Math.round` 到整像素（2.5px 方点），线保留小数：差 ≤2px 即同一个点。
        expect(Math.abs(horizontal!.x - rec.points[1]!.x)).toBeLessThanOrEqual(2);
        expect(Math.abs(vertical!.x - rec.points[1]!.x)).toBeLessThanOrEqual(2);
        expect(vertical!.y).not.toBeCloseTo(horizontal!.y, 5);
    });

    it("只读形态不接 pointerdown（含 sys_ex / meta 的 take 不能写）", async () => {
        const onPointerDown = vi.fn();
        await mount(CC_EVENTS, { readOnly: true, onPointerDown });
        const canvas = host.querySelector<HTMLCanvasElement>("[data-hs-midi-expression-lane]")!;
        await act(async () => {
            canvas.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true }));
        });
        expect(onPointerDown).not.toHaveBeenCalled();
    });
});
