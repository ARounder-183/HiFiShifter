// @vitest-environment jsdom
/**
 * 力度行的两条**上屏 / 命中**契约（D4 的回归）。
 *
 * 【为什么必须钉住】同起点的和弦在旧实现里三根柱画在同一个 x 上：看起来只有一根，
 * 拖它却只能改到"最后一枚"的力度。这里用记录型上下文断言**画出来的 x 互不相同**，
 * 再用**同一份几何**（`velocityBarRects` / `velocityBarAtColumnX`）验证"点第三根柱
 * 命中第三枚音符" —— 画与命中只要分叉，这两条里必有一条失败。
 *
 * jsdom 没有 2D 上下文，也没有布局：画布矩形恒为 0×0，必须桩成真实面板尺寸。
 */
import type React from "react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import { resolveMidiEditorColors } from "./midiEditorColors";
import { MidiVelocityLane } from "./MidiVelocityLane";
import { velocityBarAtColumnX, velocityBarRects } from "./midiVelocityLayout";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const COLORS = resolveMidiEditorColors(true);

/** 三音和弦：同起点、不同音高（DAW 里最典型的"一根柱还是三根柱"场景）。 */
const CHORD: readonly MidiNote[] = [
    {
        startSec: 0,
        endSec: 0.5,
        note: 60,
        velocity: 100,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    },
    {
        startSec: 0,
        endSec: 0.5,
        note: 64,
        velocity: 80,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    },
    {
        startSec: 0,
        endSec: 0.5,
        note: 67,
        velocity: 60,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    },
];

const VIEWPORT = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    documentWidthPx: 1000,
    contentWidthPx: 1000,
    paddedContentWidthPx: 1400,
    rowHeightPx: 12,
    viewportWidthPx: 400,
    viewportHeightPx: 120,
};

interface FillCall {
    readonly style: string;
    readonly x: number;
    readonly y: number;
    readonly width: number;
    readonly height: number;
}

function createRecordingContext(): { ctx: CanvasRenderingContext2D; fills: FillCall[] } {
    const fills: FillCall[] = [];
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
            fills.push({ style: String(this.fillStyle), x, y, width, height });
        },
        clearRect: noop,
        strokeRect: noop,
        beginPath: noop,
        moveTo: noop,
        lineTo: noop,
        stroke: noop,
        save: noop,
        restore: noop,
        rect: noop,
        clip: noop,
        fillText: noop,
        setTransform: noop,
        measureText: () => ({ width: 10 }),
    };
    return { ctx: ctx as unknown as CanvasRenderingContext2D, fills };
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
            height: 120,
            top: 0,
            left: 0,
            right: 400,
            bottom: 120,
            toJSON: () => ({}),
        } as DOMRect;
    } as never;
}

async function mountLane(
    notes: readonly MidiNote[],
    options: {
        readonly onDoubleClick?: (event: React.MouseEvent<HTMLCanvasElement>) => void;
        readonly onKeyDown?: (event: React.KeyboardEvent<HTMLCanvasElement>) => void;
        readonly selected?: ReadonlySet<number>;
        readonly readOnly?: boolean;
        readonly ariaLabel?: string;
    } = {},
): Promise<FillCall[]> {
    stubCanvasRect();
    const recording = createRecordingContext();
    HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
    await act(async () => {
        root.render(
            <MidiVelocityLane
                ticks={[]}
                readNotes={() => notes}
                readSelected={() => options.selected ?? new Set<number>()}
                colors={COLORS}
                readViewport={() => VIEWPORT}
                subscribePaint={() => () => undefined}
                onPointerDown={() => undefined}
                onPointerMove={() => undefined}
                onPointerLeave={() => undefined}
                onDoubleClick={options.onDoubleClick}
                onKeyDown={options.onKeyDown}
                readOnly={options.readOnly}
                ariaLabel={options.ariaLabel}
            />,
        );
    });
    return recording.fills;
}

describe("MidiVelocityLane", () => {
    it("三音和弦画成三根 x 互不相同的柱（不是叠在一根上）", async () => {
        const fills = await mountLane(CHORD);
        const bars = fills.filter((fill) => fill.style === COLORS.velocityBar);
        expect(bars).toHaveLength(3);
        const xs = bars.map((bar) => bar.x);
        expect(new Set(xs).size).toBe(3);
        // 扇开量必须是 1px 级：再多就会在密集和弦上糊成一片。
        expect(Math.max(...xs) - Math.min(...xs)).toBe(2);
    });

    it("点第三根柱命中第三枚音符（画与命中同一份几何）", async () => {
        const fills = await mountLane(CHORD);
        const bars = fills.filter((fill) => fill.style === COLORS.velocityBar);
        const third = bars[2]!;
        const hit = velocityBarAtColumnX({
            notes: CHORD,
            v: VIEWPORT,
            xPx: third.x + 1,
            tolerancePx: 2,
        });
        expect(hit).not.toBeNull();
        expect(hit!.index).toBe(2);
        expect(hit!.indices).toEqual([2]);
        // 反向：第三根柱的 x 也确实来自同一份几何。
        const rects = velocityBarRects(CHORD, VIEWPORT);
        expect(rects[2]!.x).toBe(third.x);
    });

    /*
     * ★ 选择只改变**被选对象本身**的样式，不铺背景。
     *
     * 【这条缺陷长什么样】选中一枚音符，力度行里出现一块整行高的半透明矩形，
     * 盖住网格、还看不出是哪一根柱属于它。而柱子本身**已经**按选中上色了 ——
     * 同一件事画了两遍，其中一遍是错的。
     */
    it("选中一枚音符：只有那根柱换色，没有任何整行高的矩形", async () => {
        const fills = await mountLane(CHORD, { selected: new Set([1]) });
        // 背景是唯一允许的整行高矩形，而且它是底色、不是选择色。
        const fullHeight = fills.filter((fill) => fill.height === VIEWPORT.viewportHeightPx);
        expect(fullHeight.map((fill) => fill.style)).toEqual([COLORS.laneBackground]);
        // 被选中的那根柱用的是选中色，其余两根仍是默认色。
        expect(fills.filter((fill) => fill.style === COLORS.velocityBarSelected)).toHaveLength(1);
        expect(fills.filter((fill) => fill.style === COLORS.velocityBar)).toHaveLength(2);
    });

    it("未选中时一根选中色的柱都没有", async () => {
        const fills = await mountLane(CHORD);
        expect(fills.filter((fill) => fill.style === COLORS.velocityBarSelected)).toHaveLength(0);
    });

    /**
     * D-15：双击柱子必须真的**冒到组件外**。
     *
     * 【为什么只断言"转发"】柱子的命中与预填值由 `planVelocityBarEdit` 的单测覆盖；
     * 这条门禁只回答另一个问题：画布上的 dblclick 有没有被组件吃掉。吃掉的表现是
     * 双击毫无反应 —— 而"毫无反应"在截图里看不出来，只能靠事件计数。
     */
    /*
     * ★ 力度行是**一等编辑表面**（I126）。
     *
     * 【这条缺陷长什么样】同一个行栈里，控制器行可 Tab 进来、Delete / ←→ / ↑↓ /
     * Home / End / Enter 都能用；力度行（最常用的那一条）只能鼠标。实测它的画布
     * `tabIndex = -1`、`role` 与 `aria-label` 皆空 —— 键盘用户到不了这一行。
     */
    it("可写时是可聚焦、可编辑的表面", async () => {
        await mountLane(CHORD, { ariaLabel: "Velocity lane" });
        const canvas = document.querySelector<HTMLCanvasElement>("[data-hs-midi-velocity-lane]");
        expect(canvas).not.toBeNull();
        expect(canvas!.tabIndex).toBe(0);
        expect(canvas!.getAttribute("role")).toBe("application");
        expect(canvas!.getAttribute("aria-label")).toBe("Velocity lane");
        expect(canvas!.getAttribute("aria-readonly")).toBeNull();
    });

    it("只读时 tabIndex = -1 且 aria-readonly（不能改，但仍然是可读的表面）", async () => {
        await mountLane(CHORD, { ariaLabel: "Velocity lane", readOnly: true });
        const canvas = document.querySelector<HTMLCanvasElement>("[data-hs-midi-velocity-lane]")!;
        expect(canvas.tabIndex).toBe(-1);
        expect(canvas.getAttribute("aria-readonly")).toBe("true");
    });

    it("按键转发给 onKeyDown（键盘路径真的接在这一行上）", async () => {
        const seen: string[] = [];
        await mountLane(CHORD, { onKeyDown: (event) => seen.push(event.key) });
        const canvas = document.querySelector<HTMLCanvasElement>("[data-hs-midi-velocity-lane]")!;
        await act(async () => {
            canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true }));
        });
        expect(seen).toEqual(["ArrowUp"]);
    });

    it("只读时不接按键（没有可做的事，不该抢全局快捷键）", async () => {
        const seen: string[] = [];
        await mountLane(CHORD, { onKeyDown: (event) => seen.push(event.key), readOnly: true });
        const canvas = document.querySelector<HTMLCanvasElement>("[data-hs-midi-velocity-lane]")!;
        await act(async () => {
            canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true }));
        });
        expect(seen).toEqual([]);
    });

    it("双击画布会转发给 onDoubleClick（而不是被组件吞掉）", async () => {
        const seen: number[] = [];
        await mountLane(CHORD, { onDoubleClick: () => seen.push(1) });
        const canvas = document.querySelector<HTMLCanvasElement>("[data-hs-midi-velocity-lane]");
        expect(canvas).not.toBeNull();
        await act(async () => {
            canvas!.dispatchEvent(new MouseEvent("dblclick", { bubbles: true, clientX: 10 }));
        });
        expect(seen).toHaveLength(1);
    });
});
