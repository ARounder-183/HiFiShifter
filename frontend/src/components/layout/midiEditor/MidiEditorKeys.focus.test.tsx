// @vitest-environment jsdom
/**
 * 琴键列的**焦点带**只属于键盘（R-03）。
 *
 * 【这条缺陷长什么样】点一下琴键（只想听个音），128 行里留下一条高亮带，而且它
 * 不会自己消失。原因是那条带挂在 `focus` 上，而 Chromium 在 `mousedown` 时就
 * 会给可聚焦元素发 focus —— 鼠标点击因此被当成"键盘操作"。
 *
 * 这里用记录型上下文断言**画出来的颜色**：指针按下之后不得出现
 * `keyboardFocusRow`，方向键之后必须出现。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { MidiEditorKeys } from "./MidiEditorKeys";
import { resolveMidiEditorColors } from "./midiEditorColors";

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
    viewportHeightPx: 600,
};

function createRecordingContext(): { ctx: CanvasRenderingContext2D; styles: string[] } {
    const styles: string[] = [];
    const noop = () => undefined;
    const ctx = {
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
        globalAlpha: 1,
        font: "",
        textBaseline: "",
        textAlign: "",
        fillRect() {
            styles.push(String(this.fillStyle));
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
    return { ctx: ctx as unknown as CanvasRenderingContext2D, styles };
}

let host: HTMLDivElement;
let root: Root;
let recording: { ctx: CanvasRenderingContext2D; styles: string[] };
let listeners: Set<() => void>;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    listeners = new Set();
    recording = createRecordingContext();
    HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
    HTMLCanvasElement.prototype.getBoundingClientRect = function () {
        return {
            x: 0,
            y: 0,
            width: 56,
            height: 600,
            top: 0,
            left: 0,
            right: 56,
            bottom: 600,
            toJSON: () => ({}),
        } as DOMRect;
    } as never;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(): Promise<HTMLCanvasElement> {
    await act(async () => {
        root.render(
            <MidiEditorKeys
                isDark
                fontFamily="sans-serif"
                readViewport={() => VIEWPORT}
                subscribePaint={(listener) => {
                    listeners.add(listener);
                    return () => listeners.delete(listener);
                }}
                audition={
                    {
                        start: vi.fn(),
                        stop: vi.fn(),
                        stopAll: vi.fn(),
                    } as never
                }
                label="keys"
                keysMenu={() => []}
                t={(key: string) => key}
            />,
        );
    });
    const canvas = document.querySelector<HTMLCanvasElement>("[data-hs-midi-keys]");
    expect(canvas).not.toBeNull();
    return canvas!;
}

async function repaint(): Promise<void> {
    await act(async () => {
        for (const listener of listeners) listener();
    });
}

describe("MidiEditorKeys 的焦点带", () => {
    it("鼠标按下不点亮焦点带", async () => {
        const canvas = await mount();
        await act(async () => {
            canvas.dispatchEvent(
                new MouseEvent("pointerdown", { bubbles: true, clientX: 20, clientY: 300 }),
            );
        });
        recording.styles.length = 0;
        await repaint();
        expect(recording.styles).not.toContain(COLORS.keyboardFocusRow);
    });

    it("方向键点亮焦点带（键盘停在哪一行）", async () => {
        const canvas = await mount();
        await act(async () => {
            canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true }));
        });
        recording.styles.length = 0;
        await repaint();
        expect(recording.styles).toContain(COLORS.keyboardFocusRow);
    });

    it("键盘点亮之后再用鼠标点：带子收掉", async () => {
        const canvas = await mount();
        await act(async () => {
            canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }));
        });
        await act(async () => {
            canvas.dispatchEvent(
                new MouseEvent("pointerdown", { bubbles: true, clientX: 20, clientY: 300 }),
            );
        });
        recording.styles.length = 0;
        await repaint();
        expect(recording.styles).not.toContain(COLORS.keyboardFocusRow);
    });
});
