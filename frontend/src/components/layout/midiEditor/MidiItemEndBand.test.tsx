// @vitest-environment jsdom
/**
 * 片段末端**命中带**的两组契约。
 *
 * # 1. 可访问性（继承自旧手柄，一条不删）
 *
 * 它曾经是 `role="separator"` 的 11×6 像素 div：没有 `tabIndex`、没有
 * `aria-valuenow`，**键盘用户没有任何办法改片段长度**。这里钉住"它是一个真正的
 * slider"：Tab 可达、方向键可改、aria 值跟着变、一次按键一个撤销单元。
 *
 * # 2. 整宽命中带（本轮新增）
 *
 * 命中面从"末端那 11×6 像素"变成"标尺底部整条 6px"。这条变化修的不是手感，而是
 * 一个**不可达**：末端跑出视口之后，那枚浮块跟着一起跑出去了，用户没有任何办法
 * 把它拖回来。这里用一条完整的 `pointerdown → pointermove → pointerup` 序列钉住
 * 它 —— 旧实现从来没有被这样的序列驱动过（F-18）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import {
    resolveMidiDraftWindow,
    resolveMidiItemWindow,
    withWindowLength,
    type MidiItemWindow,
} from "../../../features/midiEditor/itemWindow";
import { testGrid } from "../../../test/midiGrid";
import { MIDI_ITEM_END_HIT_PX, MidiItemEndBand } from "./MidiItemEndBand";
import type { MidiViewport } from "./midiViewport";

const VIEW = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    contentWidthPx: 4000,
    paddedContentWidthPx: 4800,
    rowHeightPx: 12,
    viewportWidthPx: 800,
    viewportHeightPx: 400,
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

/**
 * 造一个指针事件。
 *
 * 【为什么不直接用 `new PointerEvent`】jsdom 对 `PointerEvent` 的支持随版本变化，
 * 而 React 只读 `nativeEvent.pointerId` / `buttons`。用一个 MouseEvent + 补两个只读
 * 字段，在任何 jsdom 版本上行为一致。
 */
function pointerEvent(
    type: string,
    init: { pointerId: number; clientX: number; clientY: number; button?: number },
): Event {
    const Ctor = (globalThis as { PointerEvent?: typeof MouseEvent }).PointerEvent ?? MouseEvent;
    const event = new Ctor(type, {
        bubbles: true,
        cancelable: true,
        clientX: init.clientX,
        clientY: init.clientY,
        button: init.button ?? 0,
    });
    Object.defineProperty(event, "pointerId", { value: init.pointerId, configurable: true });
    Object.defineProperty(event, "buttons", { value: 1, configurable: true });
    return event;
}

/** 基线片段窗口：0 起点、2.5s 长度、无速率（拖动草稿在它之上换长度）。 */
const BASE_WINDOW = resolveMidiDraftWindow(2.5);

function mount(
    overrides: Partial<Record<string, unknown>> = {},
    baseWindow: MidiItemWindow = BASE_WINDOW,
) {
    /*
     * 草稿与读取器必须**连起来**：面板的 `readItemWindow` 读的就是 `onDraft` 写进去
     * 的那个 ref（`itemEndDraftRef`）。把它们各造一个常量，测的就不是真实接线 ——
     * 拖动时锚点会不会跟手，只有连起来才测得到。
     */
    let draft: number | null = null;
    const props = {
        readViewport: () => VIEW,
        readItemWindow: () => withWindowLength(baseWindow, draft ?? baseWindow.projectLengthSec),
        onDraft: vi.fn((next: number | null) => {
            draft = next;
        }),
        onCommit: vi.fn(),
        onReset: vi.fn(),
        onReadout: vi.fn(),
        onReadoutEnd: vi.fn(),
        subscribePaint: () => () => {},
        // 工程网格：一步 0.25s、一小节 8 步（= 2s）。
        projectGrid: testGrid(0.25, 8),
        snapEnabled: true,
        label: "Item end",
        tooltip: "Drag to change the clip length",
        disabledTooltip: "The host does not allow resizing this item",
        canResize: true,
        isNoSnap: () => false,
        formatLength: (sec: number) => sec.toFixed(2) + "s",
        ...overrides,
    };
    act(() => {
        root.render(<MidiItemEndBand {...props} />);
    });
    const element = host.querySelector<HTMLElement>("[data-hs-midi-item-end]");
    if (!element) throw new Error("band not rendered");
    return { element, props };
}

function press(element: HTMLElement, key: string) {
    act(() => {
        element.dispatchEvent(
            new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }),
        );
    });
}

test("是 role=slider，Tab 可达，aria 值域与当前值都在", () => {
    const { element } = mount();
    expect(element.getAttribute("role")).toBe("slider");
    expect(element.getAttribute("tabindex")).toBe("0");
    expect(element.getAttribute("aria-valuemin")).toBe(String(MIDI_ITEM_LENGTH.min));
    expect(element.getAttribute("aria-valuemax")).toBe(String(MIDI_ITEM_LENGTH.max));
    expect(element.getAttribute("aria-valuenow")).toBe("2.5");
    expect(element.getAttribute("aria-valuetext")).toBe("2.50s");
    expect(element.getAttribute("role")).not.toBe("separator");
});

test("命中带是整宽的 6px，锚点不可点", () => {
    const { element } = mount();
    expect(MIDI_ITEM_END_HIT_PX).toBe(6);
    expect(element.style.height).toBe("6px");
    // 整宽：左右都贴边（旧实现是 `-translate-x-1/2` + `left: x`）。
    expect(element.className).toContain("left-0");
    expect(element.className).toContain("right-0");
    expect(element.className).toContain("cursor-col-resize");
    // 锚点只是视觉锚点：它不能吃掉命中面积。
    const anchor = element.firstElementChild as HTMLElement;
    expect(anchor.className).toContain("pointer-events-none");
    // 末端在 2.5s × 100px/s = 250px 处。
    expect(anchor.style.left).toBe("250px");
});

test("末端跑出视口时只藏锚点，命中带仍在（这是它存在的理由）", () => {
    const { element } = mount({ readItemWindow: () => withWindowLength(BASE_WINDOW, 100) });
    const anchor = element.firstElementChild as HTMLElement;
    expect(anchor.style.display).toBe("none");
    expect(element.style.height).toBe("6px");
});

test("完整 down → move × 3 → up：草稿跟手、读数上屏、松手一条提交", () => {
    const { element, props } = mount();
    act(() => {
        element.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 300, clientY: 10 }),
        );
    });
    // 每帧都写草稿 + 读数（今天拖末端手柄完全没有数值反馈，S-15）。
    for (const clientX of [340, 380, 400]) {
        act(() => {
            window.dispatchEvent(
                pointerEvent("pointermove", { pointerId: 1, clientX, clientY: 10 }),
            );
        });
    }
    expect(props.onDraft).toHaveBeenLastCalledWith(3.5);
    expect(props.onReadout).toHaveBeenCalled();
    const anchor = element.firstElementChild as HTMLElement;
    // 3.5s × 100px/s = 350px。
    expect(anchor.style.left).toBe("350px");

    act(() => {
        window.dispatchEvent(
            pointerEvent("pointerup", { pointerId: 1, clientX: 400, clientY: 10 }),
        );
    });
    expect(props.onDraft).toHaveBeenLastCalledWith(null);
    expect(props.onReadoutEnd).toHaveBeenCalled();
    expect(props.onCommit).toHaveBeenCalledTimes(1);
    expect(props.onCommit).toHaveBeenCalledWith(3.5);
});

test("拖回原位（零改动）不产生提交，但草稿与读数都要收干净", () => {
    const { element, props } = mount();
    act(() => {
        element.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 300, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointermove", { pointerId: 1, clientX: 302, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointerup", { pointerId: 1, clientX: 302, clientY: 10 }),
        );
    });
    expect(props.onCommit).not.toHaveBeenCalled();
    expect(props.onDraft).toHaveBeenLastCalledWith(null);
    expect(props.onReadoutEnd).toHaveBeenCalled();
});

test("pointercancel 回滚：不提交", () => {
    const { element, props } = mount();
    act(() => {
        element.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 300, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointermove", { pointerId: 1, clientX: 400, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointercancel", { pointerId: 1, clientX: 400, clientY: 10 }),
        );
    });
    expect(props.onCommit).not.toHaveBeenCalled();
    expect(props.onDraft).toHaveBeenLastCalledWith(null);
});

test("→ 一步网格，一次按键一条提交", () => {
    const { element, props } = mount();
    press(element, "ArrowRight");
    expect(props.onCommit).toHaveBeenCalledTimes(1);
    expect(props.onCommit).toHaveBeenCalledWith(2.75);
});

test("按住「免吸附」键时步长变成 1ms（不是写死 Shift）", () => {
    const { element, props } = mount({ isNoSnap: () => true });
    press(element, "ArrowRight");
    expect(props.onCommit).toHaveBeenCalledWith(2.501);
});

test("Home / End 到值域两端，Enter 复位", () => {
    const { element, props } = mount();
    press(element, "Home");
    expect(props.onCommit).toHaveBeenCalledWith(MIDI_ITEM_LENGTH.min);
    press(element, "End");
    expect(props.onCommit).toHaveBeenCalledWith(MIDI_ITEM_LENGTH.max);
    press(element, "Enter");
    expect(props.onReset).toHaveBeenCalledTimes(1);
});

test("PageUp / PageDown = ±1 小节（DAW 的通用步长）", () => {
    const { element, props } = mount();
    press(element, "PageUp");
    expect(props.onCommit).toHaveBeenCalledWith(4.5);
    press(element, "PageDown");
    expect(props.onCommit).toHaveBeenCalledWith(0.5);
});

test("已经在上界时按 → 不产生空提交", () => {
    const { element, props } = mount({
        readItemWindow: () => withWindowLength(BASE_WINDOW, MIDI_ITEM_LENGTH.max),
    });
    press(element, "ArrowRight");
    expect(props.onCommit).not.toHaveBeenCalled();
});

/*
 * ★ 倒放 / Loop 上"末端在哪儿"与"往哪边拖变长"（I23 / D-06）。
 *
 * 旧实现把这两种情况判成"不能拖"，理由是"拖了不会带来更多内容"。而
 * `clip.lengthSec` 是**裁剪窗**：Loop 拖长 = 多播几圈，倒放拖长 = 往前多取一段。
 * 这两条用例钉的是几何事实 —— 倒放片段的工程末端在源窗口**左缘**，所以"往左拖
 * 变长"，而且锚点必须画在左缘而不是右缘。
 */
test("倒放片段：末端锚点在源窗口左缘，往左拖变长", () => {
    const reversed = resolveMidiItemWindow({
        startSec: 0,
        lengthSec: 2.5,
        sourceStartSec: 3.5,
        sourceEndSec: 6,
        playbackRate: 1,
        reversed: true,
        loopEnabled: false,
        loopPeriodSec: null,
    });
    const { element, props } = mount({}, reversed);
    const anchor = element.firstElementChild as HTMLElement;
    // 末端 = 6 − 2.5 = 3.5s ⇒ 350px（不是右缘的 600px）。
    expect(anchor.style.left).toBe("350px");

    act(() => {
        element.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 350, clientY: 10 }),
        );
    });
    // 指针左移 100px ⇒ 末端到 2.5s ⇒ 长度 (6 − 2.5) / 1 = 3.5s。
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointermove", { pointerId: 1, clientX: 250, clientY: 10 }),
        );
    });
    expect(props.onDraft).toHaveBeenLastCalledWith(3.5);
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointerup", { pointerId: 1, clientX: 250, clientY: 10 }),
        );
    });
    expect(props.onCommit).toHaveBeenCalledWith(3.5);
});

test("★ Loop 片段：末端锚点画在工程末端，但手柄本身被禁用（§16）", () => {
    /*
     * 锚点仍然按 `midiItemEndSourceSec` 画：0 + 2.5 × 1 = 2.5s。
     *
     * 但**拖动**被禁用 —— 在 Loop 片段上拖它改的是「播几遍」，那是放置语义。
     * 判据在 `resolveItemEndResizeBlock`（返回 "loop"），组件只读 `canResize`。
     */
    const looped = resolveMidiItemWindow({
        startSec: 0,
        lengthSec: 2.5,
        sourceStartSec: 0,
        sourceEndSec: 2,
        playbackRate: 1,
        reversed: false,
        loopEnabled: true,
        loopPeriodSec: 2,
    });
    const { element, props } = mount({ canResize: false, disabledTooltip: "循环片段" }, looped);
    const anchor = element.firstElementChild as HTMLElement;
    expect(anchor.style.left).toBe("250px");
    expect(element.getAttribute("aria-disabled")).toBe("true");
    expect(element.getAttribute("data-tooltip")).toBe("循环片段");

    act(() => {
        element.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 250, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointermove", { pointerId: 1, clientX: 300, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointerup", { pointerId: 1, clientX: 300, clientY: 10 }),
        );
    });
    expect(props.onDraft).not.toHaveBeenCalled();
    expect(props.onCommit).not.toHaveBeenCalled();
});

test("宿主不允许改长度：aria-disabled、tooltip 换成原因、拖动与按键都不写", () => {
    const { element, props } = mount({ canResize: false });
    expect(element.getAttribute("aria-disabled")).toBe("true");
    expect(element.getAttribute("data-tooltip")).toBe("The host does not allow resizing this item");
    act(() => {
        element.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 300, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointermove", { pointerId: 1, clientX: 400, clientY: 10 }),
        );
    });
    expect(props.onDraft).not.toHaveBeenCalled();
    press(element, "ArrowRight");
    expect(props.onCommit).not.toHaveBeenCalled();
    // 仍然可聚焦：用户需要知道"这里有东西，只是宿主不允许"。
    expect(element.getAttribute("tabindex")).toBe("0");
});
