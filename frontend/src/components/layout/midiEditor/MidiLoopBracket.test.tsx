// @vitest-environment jsdom
/**
 * 循环括号的**两个把手**（F-01 / F-12 / S-11 / S-12）。
 *
 * # 钉住什么
 *
 * | 契约 | 为什么 |
 * |---|---|
 * | 右端 = 周期、`×K` = 圈数 | 每个可见的边只拥有**一个**数（否则 S-12 的"看起来像改长度、实际改圈数"会原样复现） |
 * | 两个把手都是真控件 | 可 Tab 到达、有 `aria-valuenow` / `aria-valuetext`、键盘能改 |
 * | 拖动只写草稿，松手才提交 | 一次拖动 = 一个撤销单元（与末端手柄同一条路径） |
 * | 不可拖时**说明原因** | "拖了没反应"是这轮要消灭的症状之一 |
 *
 * # 为什么用完整的 down → move → up 序列
 *
 * 手势的真实路径是 `startPointerGesture` + window 上的 move / up。只调 `onCommit`
 * 就等于测了一个不存在的入口 —— 旧实现在这类"组件看起来可拖"的地方翻过车
 * （末端手柄在草稿态上"线跟手走、松手弹回"）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import {
    resolveMidiItemWindow,
    withWindowSourceEnd,
    type MidiItemWindow,
} from "../../../features/midiEditor/itemWindow";
import { MIDI_LOOP_CYCLE, MIDI_LOOP_REPEAT } from "../../../features/midiEditor/loopCycle";
import { testGrid } from "../../../test/midiGrid";
import { MIDI_LOOP_BRACKET_HEIGHT_PX, MidiLoopBracket } from "./MidiLoopBracket";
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

/** 一条 9 s 的 Loop 片段：源窗口 [2, 4) ⇒ 周期 2 s、圈数 round(9 / 2) = 5。 */
const LOOP_WINDOW: MidiItemWindow = resolveMidiItemWindow({
    startSec: 10,
    lengthSec: 9,
    sourceStartSec: 2,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: true,
    loopPeriodSec: null,
});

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

const EDITABLE = {
    label: "Loop cycle",
    tooltip: "Drag to change how long one loop cycle is",
    blockedTooltip: "The host sets the loop cycle",
    editable: true,
};

function mount(
    overrides: Partial<Record<string, unknown>> = {},
    baseWindow: MidiItemWindow = LOOP_WINDOW,
) {
    /*
     * 草稿与读取器必须**连起来**（同 `MidiItemEndBand.test.tsx`）：面板的
     * `readItemWindow` 读的就是 `onDraft` 写进去的那个 ref。各造一个常量，
     * 测的就不是真实接线 —— 拖动时括号会不会跟手，只有连起来才测得到。
     */
    let draft: number | null = null;
    const props = {
        readViewport: () => VIEW,
        readItemWindow: () => (draft == null ? baseWindow : withWindowSourceEnd(baseWindow, draft)),
        subscribePaint: () => () => {},
        handles: { cycle: EDITABLE, repeats: { ...EDITABLE, label: "Loop repeats" } },
        // 源域吸附：一步 0.25 s、一小节 8 步（= 2 s）。
        snapCycle: (sec: number) => testGrid(0.25, 8).snapSec(sec),
        isNoSnap: () => false,
        stepSecAt: () => 0.25,
        barSecAt: () => 2,
        onDraft: vi.fn((next: number | null) => {
            draft = next;
        }),
        onCommitCycle: vi.fn(),
        onCommitRepeats: vi.fn(),
        onResetCycle: vi.fn(),
        onReadout: vi.fn(),
        onReadoutEnd: vi.fn(),
        formatRepeat: (cycles: number) => "loop ×" + cycles,
        formatLength: (sec: number) => sec.toFixed(2) + "s",
        color: "#888",
        ...overrides,
    };
    act(() => {
        root.render(<MidiLoopBracket {...props} />);
    });
    const bracket = host.querySelector<HTMLElement>("[data-hs-midi-loop-bracket]");
    const cycle = host.querySelector<HTMLElement>("[data-hs-midi-loop-end]");
    const repeat = host.querySelector<HTMLElement>("[data-hs-midi-loop-repeat]");
    if (!bracket || !cycle || !repeat) throw new Error("bracket not rendered");
    return { bracket, cycle, repeat, props };
}

function press(element: HTMLElement, key: string) {
    act(() => {
        element.dispatchEvent(
            new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }),
        );
    });
}

test("非 Loop 片段整组隐藏（没有「一份内容多长」这个问题）", () => {
    const { bracket } = mount(
        {},
        resolveMidiItemWindow({
            startSec: 0,
            lengthSec: 2,
            sourceStartSec: 0,
            sourceEndSec: 2,
            playbackRate: 1,
            reversed: false,
            loopEnabled: false,
            loopPeriodSec: null,
        }),
    );
    expect(bracket.style.display).toBe("none");
});

test("Loop 片段：周期把手是 slider，圈数把手是 spinbutton，两者各有 aria 值", () => {
    const { bracket, cycle, repeat } = mount();
    expect(bracket.style.display).toBe("");
    expect(cycle.getAttribute("role")).toBe("slider");
    expect(cycle.getAttribute("tabindex")).toBe("0");
    expect(cycle.getAttribute("aria-valuemin")).toBe(String(MIDI_LOOP_CYCLE.min * 1000));
    expect(cycle.getAttribute("aria-valuemax")).toBe(String(MIDI_LOOP_CYCLE.max * 1000));
    // 周期 2 s ⇒ 2000 ms（毫秒整数是稳定、可比较的数）。
    expect(cycle.getAttribute("aria-valuenow")).toBe("2000");
    expect(cycle.getAttribute("aria-valuetext")).toBe("2.00s");

    expect(repeat.getAttribute("role")).toBe("spinbutton");
    expect(repeat.getAttribute("tabindex")).toBe("0");
    expect(repeat.getAttribute("aria-valuemin")).toBe(String(MIDI_LOOP_REPEAT.min));
    expect(repeat.getAttribute("aria-valuemax")).toBe(String(MIDI_LOOP_REPEAT.max));
    expect(repeat.getAttribute("aria-valuenow")).toBe("5");
    expect(repeat.textContent).toBe("loop ×5");
});

test("两个把手落在括号右端：周期把手骑在端点上，×K 贴在它右边", () => {
    const { bracket, cycle, repeat } = mount();
    // 括号高 10px（视觉 5px 的竖线 + 可抓的命中面积），底边让开末端命中带。
    expect(bracket.style.height).toBe(MIDI_LOOP_BRACKET_HEIGHT_PX + "px");
    // 端点 4 s × 100 px/s = 400px；把手宽 8px ⇒ left = 396px。
    expect(cycle.style.left).toBe("396px");
    expect(cycle.style.width).toBe("8px");
    expect(repeat.style.left).toBe("404px");
});

test("键盘：← / → 一步、PageUp/Down 一小节、Home/End 到端点、Enter 收口", () => {
    const { cycle, props } = mount();
    press(cycle, "ArrowRight");
    expect(props.onCommitCycle).toHaveBeenLastCalledWith(2.25);
    press(cycle, "ArrowLeft");
    expect(props.onCommitCycle).toHaveBeenLastCalledWith(1.75);
    press(cycle, "PageUp");
    expect(props.onCommitCycle).toHaveBeenLastCalledWith(4);
    // 2 - 2 = 0 ⇒ 夹到下限（0 秒的周期会让整条片段塌成 0 宽）。
    press(cycle, "PageDown");
    expect(props.onCommitCycle).toHaveBeenLastCalledWith(MIDI_LOOP_CYCLE.min);
    press(cycle, "Home");
    expect(props.onCommitCycle).toHaveBeenLastCalledWith(MIDI_LOOP_CYCLE.min);
    press(cycle, "End");
    expect(props.onCommitCycle).toHaveBeenLastCalledWith(MIDI_LOOP_CYCLE.max);
    press(cycle, "Enter");
    expect(props.onResetCycle).toHaveBeenCalledTimes(1);
});

test("键盘：圈数一次一圈，PageUp/Down 四圈，Home/End 到端点", () => {
    const { repeat, props } = mount();
    press(repeat, "ArrowUp");
    expect(props.onCommitRepeats).toHaveBeenLastCalledWith(6);
    press(repeat, "ArrowDown");
    expect(props.onCommitRepeats).toHaveBeenLastCalledWith(4);
    press(repeat, "PageUp");
    expect(props.onCommitRepeats).toHaveBeenLastCalledWith(9);
    press(repeat, "PageDown");
    expect(props.onCommitRepeats).toHaveBeenLastCalledWith(1);
    press(repeat, "Home");
    expect(props.onCommitRepeats).toHaveBeenLastCalledWith(MIDI_LOOP_REPEAT.min);
    press(repeat, "End");
    expect(props.onCommitRepeats).toHaveBeenLastCalledWith(MIDI_LOOP_REPEAT.max);
});

test("不可拖时：aria-disabled、说明原因、键盘与拖动都不生效", () => {
    const { cycle, repeat, props } = mount({
        handles: {
            cycle: { ...EDITABLE, editable: false },
            repeats: { ...EDITABLE, editable: false },
        },
    });
    expect(cycle.getAttribute("aria-disabled")).toBe("true");
    expect(cycle.getAttribute("data-tooltip")).toBe(EDITABLE.blockedTooltip);
    expect(repeat.getAttribute("aria-disabled")).toBe("true");
    press(cycle, "ArrowRight");
    press(repeat, "ArrowUp");
    expect(props.onCommitCycle).not.toHaveBeenCalled();
    expect(props.onCommitRepeats).not.toHaveBeenCalled();
    act(() => {
        cycle.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 400, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointermove", { pointerId: 1, clientX: 450, clientY: 10 }),
        );
    });
    expect(props.onDraft).not.toHaveBeenCalled();
});

test("拖周期：草稿跟手、读数上屏、松手一条提交", () => {
    const { cycle, props } = mount();
    act(() => {
        cycle.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 400, clientY: 10 }),
        );
    });
    for (const clientX of [420, 450]) {
        act(() => {
            window.dispatchEvent(
                pointerEvent("pointermove", { pointerId: 1, clientX, clientY: 10 }),
            );
        });
    }
    // 位移 +50px = +0.5 s ⇒ 周期 2.5 s ⇒ 右缘 2 + 2.5 = 4.5 s。
    expect(props.onDraft).toHaveBeenLastCalledWith(4.5);
    expect(props.onReadout).toHaveBeenLastCalledWith(expect.anything(), {
        kind: "cycle",
        sec: 2.5,
    });
    // 括号自己跟手：4.5 s × 100 px/s - 4 = 446px。
    expect(cycle.style.left).toBe("446px");
    expect(cycle.getAttribute("aria-valuenow")).toBe("2500");

    act(() => {
        window.dispatchEvent(
            pointerEvent("pointerup", { pointerId: 1, clientX: 450, clientY: 10 }),
        );
    });
    expect(props.onDraft).toHaveBeenLastCalledWith(null);
    expect(props.onReadoutEnd).toHaveBeenCalled();
    expect(props.onCommitCycle).toHaveBeenCalledTimes(1);
    expect(props.onCommitCycle).toHaveBeenCalledWith(2.5);
});

test("拖周期带吸附：位移落在两个格之间时吸到最近的一格", () => {
    const { cycle, props } = mount();
    act(() => {
        cycle.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 400, clientY: 10 }),
        );
    });
    // +38px = +0.38 s ⇒ 右缘 4.38 → 吸附到 4.5（0.25 s 网格）⇒ 周期 2.5。
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointermove", { pointerId: 1, clientX: 438, clientY: 10 }),
        );
    });
    expect(props.onDraft).toHaveBeenLastCalledWith(4.5);
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointerup", { pointerId: 1, clientX: 438, clientY: 10 }),
        );
    });
    expect(props.onCommitCycle).toHaveBeenCalledWith(2.5);
});

test("拖回原位（零改动）不产生提交，但草稿与读数都要收干净", () => {
    const { cycle, props } = mount();
    act(() => {
        cycle.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 400, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointermove", { pointerId: 1, clientX: 401, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointerup", { pointerId: 1, clientX: 401, clientY: 10 }),
        );
    });
    expect(props.onCommitCycle).not.toHaveBeenCalled();
    expect(props.onDraft).toHaveBeenLastCalledWith(null);
    expect(props.onReadoutEnd).toHaveBeenCalled();
});

test("拖圈数：16px 一圈、只提交不写长度草稿（两个把手不共用草稿）", () => {
    const { repeat, props } = mount();
    act(() => {
        repeat.dispatchEvent(
            pointerEvent("pointerdown", { pointerId: 1, clientX: 404, clientY: 10 }),
        );
    });
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointermove", { pointerId: 1, clientX: 436, clientY: 10 }),
        );
    });
    // +32px = +2 圈 ⇒ 7 圈。
    expect(props.onReadout).toHaveBeenLastCalledWith(expect.anything(), {
        kind: "repeats",
        cycles: 7,
    });
    // 圈数改的是长度，不是源窗口：拖动期间括号**不该**动。
    expect(props.onDraft).not.toHaveBeenCalled();
    act(() => {
        window.dispatchEvent(
            pointerEvent("pointerup", { pointerId: 1, clientX: 436, clientY: 10 }),
        );
    });
    expect(props.onCommitRepeats).toHaveBeenCalledWith(7);
});

test("整组滚出视口时隐藏（把手不会贴在边缘上闪）", () => {
    const { bracket } = mount({
        readViewport: () => ({ ...VIEW, scrollLeftPx: 5000 }),
    });
    expect(bracket.style.display).toBe("none");
});
