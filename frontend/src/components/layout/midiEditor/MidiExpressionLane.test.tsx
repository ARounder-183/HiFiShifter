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
    documentWidthPx: 1000,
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
    /** 每一次 fillRect（含光晕 / 选中环 / 参考线），带当时的填充色。 */
    rects: Array<{ fill: string; x: number; y: number; width: number; height: number }>;
    /** 每一次 fillText（空行提示）。 */
    texts: string[];
}

function createRecordingContext(): { ctx: CanvasRenderingContext2D; rec: Recording } {
    const rec: Recording = { points: [], lines: [], rects: [], texts: [] };
    const noop = () => undefined;
    const ctx = {
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
        globalAlpha: 1,
        font: "",
        textBaseline: "",
        textAlign: "",
        fillRect(x: number, y: number, width: number, height: number) {
            const fill = String(this.fillStyle);
            rec.rects.push({ fill, x, y, width, height });
            if (fill === COLORS.expressionPoint && width > 0) {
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
        fillText(text: string) {
            rec.texts.push(text);
        },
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
    options: {
        readOnly?: boolean;
        onPointerDown?: () => void;
        readSelectedPointIndex?: () => number | null;
        readHoverPointIndex?: () => number | null;
        onKeyDown?: (event: React.KeyboardEvent<HTMLCanvasElement>) => void;
        emptyHint?: string;
    } = {},
): Promise<Recording> {
    stubCanvasRect();
    const { ctx, rec } = createRecordingContext();
    HTMLCanvasElement.prototype.getContext = (() => ctx) as never;
    await act(async () => {
        root.render(
            <MidiExpressionLane
                ticks={[]}
                readEvents={() => events}
                source={{ kind: "control_change", controller: 11 }}
                channel={0}
                colors={COLORS}
                readViewport={() => VIEWPORT}
                subscribePaint={() => () => undefined}
                readOnly={options.readOnly}
                readSelectedPointIndex={options.readSelectedPointIndex}
                readHoverPointIndex={options.readHoverPointIndex}
                onPointerDown={options.onPointerDown}
                onPointerMove={() => undefined}
                onPointerLeave={() => undefined}
                onKeyDown={options.onKeyDown}
                emptyHint={options.emptyHint}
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

    /*
     * ★ 记号：点至少 3 CSS px，悬停 / 选中画在**外面**。
     *
     * 1 物理像素的点在 dpr 1.25 的屏幕上几乎不可见，而它是唯一的抓取目标；
     * 而"把点的颜色换掉"会让"值"与"被选中"共用同一个视觉通道。
     */
    it("点是 3 CSS px 的方块（不是 1 物理像素）", async () => {
        const rec = await mount(CC_EVENTS);
        const dots = rec.rects.filter((rect) => rect.fill === COLORS.expressionPoint);
        expect(dots).toHaveLength(2);
        for (const dot of dots) {
            expect(dot.width).toBeCloseTo(3, 6);
            expect(dot.height).toBeCloseTo(3, 6);
        }
    });

    it("悬停点画 7px 光晕，选中点画 7px 环（都在点的外面）", async () => {
        const hovered = await mount(CC_EVENTS, { readHoverPointIndex: () => 0 });
        expect(
            hovered.rects.some(
                (rect) => rect.fill === COLORS.expressionPointHover && rect.width >= 7,
            ),
        ).toBe(true);

        const selected = await mount(CC_EVENTS, { readSelectedPointIndex: () => 1 });
        expect(
            selected.rects.some(
                (rect) => rect.fill === COLORS.expressionPointSelected && rect.width >= 7,
            ),
        ).toBe(true);
        // 点本身仍然是 3px：选中不改变"值在哪"。
        expect(
            selected.rects.filter((rect) => rect.fill === COLORS.expressionPoint)[0]!.width,
        ).toBeCloseTo(3, 6);
    });

    it("没有悬停 / 选中时不画环（默认形态只有点）", async () => {
        const rec = await mount(CC_EVENTS);
        expect(rec.rects.some((rect) => rect.fill === COLORS.expressionPointHover)).toBe(false);
        expect(rec.rects.some((rect) => rect.fill === COLORS.expressionPointSelected)).toBe(false);
    });

    /*
     * ★ 键盘：控制器行是可编辑的一等表面。
     *
     * 只读时 tabIndex = -1（没有可做的事，不该占 Tab 序），可写时 0 并接 onKeyDown。
     */
    it("可写时可聚焦并接键盘；只读时 tabIndex = -1 且不接", async () => {
        const onKeyDown = vi.fn();
        await mount(CC_EVENTS, { onKeyDown });
        let canvas = host.querySelector<HTMLCanvasElement>("[data-hs-midi-expression-lane]")!;
        expect(canvas.tabIndex).toBe(0);
        expect(canvas.getAttribute("role")).toBe("application");
        await act(async () => {
            canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "Delete", bubbles: true }));
        });
        expect(onKeyDown).toHaveBeenCalledTimes(1);

        await act(async () => root.unmount());
        root = createRoot(host);
        await mount(CC_EVENTS, { readOnly: true, onKeyDown });
        canvas = host.querySelector<HTMLCanvasElement>("[data-hs-midi-expression-lane]")!;
        expect(canvas.tabIndex).toBe(-1);
        expect(canvas.getAttribute("aria-readonly")).toBe("true");
    });

    /*
     * ★ 空行提示：手势语法只在这一行还是空的时候出现。
     *
     * 它不是 tooltip（G-NO-PROSE-TOOLTIP）：用户需要知道"这块空白能怎么操作"的
     * 时机，正是"这一行什么都没有"的时候。
     */
    it("空行画一句提示；有内容就不画", async () => {
        const empty = await mount([], { emptyHint: "drag" });
        expect(empty.texts).toContain("drag");
        const filled = await mount(CC_EVENTS, { emptyHint: "drag" });
        expect(filled.texts).not.toContain("drag");
    });

    it("只读的空行不画提示（没有可做的事）", async () => {
        const rec = await mount([], { readOnly: true, emptyHint: "drag" });
        expect(rec.texts).not.toContain("drag");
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
