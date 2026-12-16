// @vitest-environment jsdom
/**
 * 画布图层原语的**时序契约**。
 *
 * 【为什么需要它】六块画布共用这一个原语之后，"什么时候重绘"变成了一条必须被钉住
 * 的规则：内容层每次提交都画（任何一次提交都可能改了数据），琴键列只在依赖变化时画
 * （选中一个音符不该重画 128 个键）。这条区别在 jsdom 里唯一能观测的方式就是**数帧**。
 *
 * jsdom 没有 2D 上下文，也没有布局：这里桩掉上下文与画布矩形，只验证"画了几帧、
 * 画的尺寸是多少"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { useCanvasLayer, type CanvasFrame } from "./canvasLayer";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

interface Draw {
    readonly width: number;
    readonly height: number;
    readonly dpr: number;
}

let draws: Draw[] = [];
let backing: { width: number; height: number } = { width: 0, height: 0 };

/** 记录型上下文：只要 `clearRect` 与属性可写，就够原语跑完一帧。 */
function stubContext(): void {
    const ctx = {
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
        globalAlpha: 1,
        font: "",
        textBaseline: "",
        textAlign: "",
        setTransform: () => undefined,
        clearRect: () => undefined,
        fillRect: () => undefined,
        strokeRect: () => undefined,
        beginPath: () => undefined,
        moveTo: () => undefined,
        lineTo: () => undefined,
        stroke: () => undefined,
        fill: () => undefined,
        closePath: () => undefined,
        fillText: () => undefined,
        measureText: () => ({ width: 8 }),
    };
    HTMLCanvasElement.prototype.getContext = (() => ctx) as never;
    HTMLCanvasElement.prototype.getBoundingClientRect = (() =>
        ({ width: 200, height: 100, left: 0, top: 0 }) as DOMRect) as never;
    Object.defineProperty(HTMLCanvasElement.prototype, "clientWidth", {
        configurable: true,
        get: () => 200,
    });
    Object.defineProperty(HTMLCanvasElement.prototype, "clientHeight", {
        configurable: true,
        get: () => 100,
    });
    Object.defineProperty(HTMLCanvasElement.prototype, "width", {
        configurable: true,
        get: () => backing.width,
        set: (value: number) => {
            backing.width = value;
        },
    });
    Object.defineProperty(HTMLCanvasElement.prototype, "height", {
        configurable: true,
        get: () => backing.height,
        set: (value: number) => {
            backing.height = value;
        },
    });
}

let host: HTMLDivElement;
let root: Root;
let layer: { frameCount: () => number } | null = null;

beforeEach(() => {
    draws = [];
    backing = { width: 0, height: 0 };
    layer = null;
    stubContext();
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

interface ProbeProps {
    readonly value: number;
    /** true = 内容层行为（每次提交都画）。 */
    readonly always?: boolean;
    readonly subscribe?: (repaint: () => void) => () => void;
    readonly measure?: "rect" | "client";
}

function Probe({ value, always, subscribe, measure }: ProbeProps) {
    const canvas = useCanvasLayer({
        data: null,
        paint: (frame: CanvasFrame) => {
            draws.push({ width: frame.width, height: frame.height, dpr: frame.dpr });
        },
        subscribe,
        deps: always ? undefined : [value],
        measure,
    });
    layer = canvas;
    return <canvas ref={canvas.canvasRef} />;
}

async function render(props: ProbeProps): Promise<void> {
    await act(async () => {
        root.render(<Probe {...props} />);
    });
}

describe("提交后重绘", () => {
    it("挂载即画一帧，尺寸取 CSS 像素、backing store 按 dpr 放大", async () => {
        await render({ value: 1 });
        expect(draws).toHaveLength(1);
        expect(draws[0]).toMatchObject({ width: 200, height: 100 });
        // jsdom 的 devicePixelRatio 是 1；放大倍数仍然要被原语用上。
        expect(backing.width).toBe(Math.round(200 * draws[0]!.dpr));
        expect(backing.height).toBe(Math.round(100 * draws[0]!.dpr));
    });

    it("给了 deps：依赖没变就不重画（D-25）", async () => {
        await render({ value: 1 });
        const first = layer!.frameCount();
        await render({ value: 1 });
        await render({ value: 1 });
        expect(layer!.frameCount()).toBe(first);
        // 依赖变了才画。
        await render({ value: 2 });
        expect(layer!.frameCount()).toBe(first + 1);
    });

    it("没给 deps：每次提交都画（内容层）", async () => {
        await render({ value: 1, always: true });
        const first = layer!.frameCount();
        await render({ value: 1, always: true });
        await render({ value: 1, always: true });
        expect(layer!.frameCount()).toBe(first + 2);
    });

    it("订阅触发重绘（视口帧 / 播放时钟不经过 React）", async () => {
        let notify: (() => void) | null = null;
        const subscribe = (repaint: () => void): (() => void) => {
            notify = repaint;
            return () => {
                notify = null;
            };
        };
        await render({ value: 1, subscribe });
        const first = layer!.frameCount();
        await act(async () => notify?.());
        expect(layer!.frameCount()).toBe(first + 1);
    });

    it("measure: client 取布局盒（叠加层不受父级 transform 影响）", async () => {
        await render({ value: 1, measure: "client" });
        expect(draws[0]).toMatchObject({ width: 200, height: 100 });
    });
});
