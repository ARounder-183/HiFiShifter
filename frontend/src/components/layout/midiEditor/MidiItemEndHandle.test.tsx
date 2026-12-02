// @vitest-environment jsdom
/**
 * 片段末端手柄的可访问性契约。
 *
 * 【为什么值得一条组件测试】它曾经是 `role="separator"` 的 11×6 像素 div：
 * 没有 `tabIndex`、没有 `aria-valuenow`，**键盘用户没有任何办法改片段长度**。
 * 这里钉住"它是一个真正的 slider"：Tab 可达、方向键可改、aria 值跟着变、
 * 一次按键一个撤销单元。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import { MidiItemEndHandle } from "./MidiItemEndHandle";
import type { MidiViewport } from "./midiViewport";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const VIEW = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    rowHeightPx: 12,
    topPitch: 96,
    viewportWidthPx: 800,
    viewportHeightPx: 400,
    contentWidthPx: 4000,
} as unknown as MidiViewport;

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

function mount(overrides: Partial<Record<string, unknown>> = {}) {
    const props = {
        readViewport: () => VIEW,
        readItemEndSec: () => 2.5,
        onDraft: vi.fn(),
        onCommit: vi.fn(),
        onReset: vi.fn(),
        subscribePaint: () => () => {},
        gridSec: 0.25,
        snapEnabled: true,
        label: "Item end",
        tooltip: "Drag to change the clip length",
        isNoSnap: () => false,
        formatLength: (sec: number) => sec.toFixed(2) + "s",
        ...overrides,
    };
    act(() => {
        root.render(<MidiItemEndHandle {...props} />);
    });
    const element = host.querySelector<HTMLElement>("[data-hs-midi-item-end]");
    if (!element) throw new Error("handle not rendered");
    return { element, props };
}

test("是 role=slider，Tab 可达，aria 值域与当前值都在", () => {
    const { element } = mount();
    expect(element.getAttribute("role")).toBe("slider");
    expect(element.getAttribute("tabindex")).toBe("0");
    expect(element.getAttribute("aria-valuemin")).toBe(String(MIDI_ITEM_LENGTH.min));
    expect(element.getAttribute("aria-valuemax")).toBe(String(MIDI_ITEM_LENGTH.max));
    expect(element.getAttribute("aria-valuenow")).toBe("2.5");
    expect(element.getAttribute("aria-valuetext")).toBe("2.50s");
    // 不再是 separator（旧实现的形态）。
    expect(element.getAttribute("role")).not.toBe("separator");
});

test("→ 一步网格，一次按键一条 set_length", () => {
    const { element, props } = mount();
    act(() => {
        element.dispatchEvent(
            new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }),
        );
    });
    expect(props.onCommit).toHaveBeenCalledTimes(1);
    expect(props.onCommit).toHaveBeenCalledWith(2.75);
});

test("按住「免吸附」键时步长变成 1ms（不是写死 Shift）", () => {
    const { element, props } = mount({ isNoSnap: () => true });
    act(() => {
        element.dispatchEvent(
            new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }),
        );
    });
    expect(props.onCommit).toHaveBeenCalledWith(2.501);
});

test("Home / End 到值域两端，Enter 复位", () => {
    const { element, props } = mount();
    act(() => {
        element.dispatchEvent(
            new KeyboardEvent("keydown", { key: "Home", bubbles: true, cancelable: true }),
        );
    });
    expect(props.onCommit).toHaveBeenCalledWith(MIDI_ITEM_LENGTH.min);

    act(() => {
        element.dispatchEvent(
            new KeyboardEvent("keydown", { key: "End", bubbles: true, cancelable: true }),
        );
    });
    expect(props.onCommit).toHaveBeenCalledWith(MIDI_ITEM_LENGTH.max);

    act(() => {
        element.dispatchEvent(
            new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }),
        );
    });
    expect(props.onReset).toHaveBeenCalledTimes(1);
});

test("已经在上界时按 → 不产生空提交", () => {
    const { element, props } = mount({ readItemEndSec: () => MIDI_ITEM_LENGTH.max });
    act(() => {
        element.dispatchEvent(
            new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }),
        );
    });
    expect(props.onCommit).not.toHaveBeenCalled();
});
