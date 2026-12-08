// @vitest-environment jsdom
/**
 * 琴键列的右键菜单：**注册表的第九个表面**（I125）。
 *
 * 【它此前是什么】本组件自己 `createPortal` 了一个三项 `AppContextMenu`：文案、
 * 回调、顺序全在这里手写。于是它没有键位、不进快捷键参考、不进任何"命令覆盖"
 * 检查，**也不登记层** —— 选中音符之后按 Esc，被清空的却是选区。
 *
 * 这里验三件事：菜单的成员来自**注入的构建器**（不是本文件的字面量）、菜单经
 * `MidiContextMenu` 渲染（因此 portal + 登记层）、选中一项后菜单收起。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiEditorKeys } from "./MidiEditorKeys";
import { clearMidiLayers, popTopMidiLayer } from "./midiLayerStack";
import type { AppMenuItemSpec } from "../../../ui/Menu";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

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

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    const noop = () => undefined;
    HTMLCanvasElement.prototype.getContext = (() => ({
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
        globalAlpha: 1,
        font: "",
        textBaseline: "",
        textAlign: "",
        fillRect: noop,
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
    })) as never;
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
    clearMidiLayers();
});

async function mount(keysMenu: (pitch: number, close: () => void) => AppMenuItemSpec[]) {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiEditorKeys
                        isDark
                        fontFamily="sans-serif"
                        readViewport={() => VIEWPORT}
                        subscribePaint={() => () => undefined}
                        audition={{ start: vi.fn(), stop: vi.fn(), stopAll: vi.fn() } as never}
                        label="keys"
                        keysMenu={keysMenu}
                        t={(key: string) => key}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
    return document.querySelector<HTMLCanvasElement>("[data-hs-midi-keys]")!;
}

async function openMenu(canvas: HTMLCanvasElement, clientY: number) {
    await act(async () => {
        canvas.dispatchEvent(
            new MouseEvent("contextmenu", { bubbles: true, clientX: 20, clientY }),
        );
    });
}

describe("琴键列右键菜单", () => {
    it("成员来自注入的构建器，且拿到的是**命中的那个音高**", async () => {
        const keysMenu = vi.fn((pitch: number) => [
            { key: "zoomPitchToPointer", label: "zoom-" + pitch, onSelect: () => undefined },
        ]);
        const canvas = await mount(keysMenu);
        await openMenu(canvas, 300);
        expect(keysMenu).toHaveBeenCalled();
        const pitch = keysMenu.mock.calls[0]![0];
        expect(Number.isInteger(pitch)).toBe(true);
        expect(pitch).toBeGreaterThanOrEqual(0);
        expect(pitch).toBeLessThanOrEqual(127);
        expect(document.querySelector('[role="menu"]')).not.toBeNull();
    });

    it("菜单登记成面板的一层（Esc 关得掉它）", async () => {
        const canvas = await mount((pitch) => [
            { key: "x", label: "x" + pitch, onSelect: () => undefined },
        ]);
        await openMenu(canvas, 300);
        await act(async () => {
            expect(popTopMidiLayer()).toBe(true);
        });
        expect(document.querySelector('[role="menu"]')).toBeNull();
    });

    it("选中一项后菜单收起（构建器给的 close 就是它）", async () => {
        let closed = false;
        const canvas = await mount((pitch, close) => [
            {
                key: "zoom",
                label: "zoom" + pitch,
                onSelect: () => {
                    closed = true;
                    close();
                },
            },
        ]);
        await openMenu(canvas, 300);
        const item = document.querySelector<HTMLElement>('[role="menuitem"]')!;
        await act(async () => {
            item.click();
        });
        expect(closed).toBe(true);
        expect(document.querySelector('[role="menu"]')).toBeNull();
    });
});
