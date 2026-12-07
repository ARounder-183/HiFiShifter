// @vitest-environment jsdom
/**
 * 值轴画布的**重绘时机**（I92 / I93）。
 *
 * 拖动行高时行高是直接写 `style.height` 的（React 不参与），因此值轴唯一能跟上的
 * 路径是**内核帧**：`onLiveLaneHeight` 请求一帧 ⇒ 模型的 `subscribePaint` 广播
 * ⇒ 轴画布量到**新的**高度并重画。这一组用"假的帧通道 + 可变的量测矩形"复现它，
 * 记录的是**真实组件画出来的**那些文字（不自己重算几何）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { resolveMidiEditorColors } from "./midiEditorColors";
import { MidiLaneAxisCanvas } from "./MidiLaneAxisCanvas";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const COLORS = resolveMidiEditorColors(true);

/** 一次重绘（以 clearRect 为界）画出来的文字纵坐标。 */
interface FrameRecord {
    readonly height: number;
    readonly labelYs: number[];
}

let host: HTMLDivElement;
let root: Root;
let listeners: Set<() => void>;
let canvasHeight: number;
let frames: FrameRecord[];

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    listeners = new Set();
    canvasHeight = 77;
    frames = [];
    HTMLCanvasElement.prototype.getBoundingClientRect = function () {
        return {
            x: 0,
            y: 0,
            width: 56,
            height: canvasHeight,
            top: 0,
            left: 0,
            right: 56,
            bottom: canvasHeight,
            toJSON: () => ({}),
        } as DOMRect;
    } as never;
    HTMLCanvasElement.prototype.getContext = (() => {
        const noop = () => undefined;
        return {
            fillStyle: "",
            globalAlpha: 1,
            font: "",
            textAlign: "start",
            textBaseline: "alphabetic",
            fillRect: noop,
            save: noop,
            restore: noop,
            setTransform: noop,
            // 每次重绘先清屏：用它当"一帧开始"的界标。
            clearRect() {
                frames.push({ height: canvasHeight, labelYs: [] });
            },
            fillText(_text: string, _x: number, y: number) {
                frames[frames.length - 1]?.labelYs.push(y);
            },
        } as unknown as CanvasRenderingContext2D;
    }) as never;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(): Promise<void> {
    await act(async () => {
        root.render(
            <MidiLaneAxisCanvas
                source={{ kind: "velocity" }}
                colors={COLORS}
                fontFamily="sans-serif"
                subscribePaint={(listener) => {
                    listeners.add(listener);
                    return () => listeners.delete(listener);
                }}
            />,
        );
    });
}

describe("MidiLaneAxisCanvas", () => {
    it("挂载即画一帧：127 / 64 / 0 三个数字，用的是这块画布自己的高度", async () => {
        await mount();
        expect(frames.length).toBeGreaterThan(0);
        const last = frames[frames.length - 1]!;
        expect(last.height).toBe(77);
        expect(last.labelYs).toHaveLength(3);
        // 三档数字自上而下（值越大 y 越小）。
        expect(last.labelYs[0]!).toBeLessThan(last.labelYs[1]!);
        expect(last.labelYs[1]!).toBeLessThan(last.labelYs[2]!);
    });

    it("拖动行高：请求一帧之后用**新的**高度重画（刻度同帧跟手）", async () => {
        await mount();
        const before = frames.length;
        canvasHeight = 120;
        await act(async () => {
            for (const listener of listeners) listener();
        });
        expect(frames.length).toBe(before + 1);
        const last = frames[frames.length - 1]!;
        expect(last.height).toBe(120);
        expect(last.labelYs).toHaveLength(3);
    });

    it("轴列太矮时一个数字都不画", async () => {
        canvasHeight = 20;
        await mount();
        const last = frames[frames.length - 1]!;
        expect(last.height).toBe(20);
        expect(last.labelYs).toEqual([]);
    });
});
