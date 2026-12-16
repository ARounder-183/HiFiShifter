// @vitest-environment jsdom
/**
 * 吸附按钮的"有效视觉状态"（I24）：它报告的是"现在会不会吸附"。
 *
 * 【为什么值得五条】这条按钮最容易被写成 `active={snapEnabled}` —— 那个值在
 * 用户按住免吸附键时是**错的**。四条分别钉住：按住就变灰、没拖就不预测、不按就
 * 保持亮（含取反方向）、以及改绑之后旧键失灵新键生效。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test } from "vitest";

import type { Keybinding } from "../../../features/keybindings/types";
import { beginSnapGesture, endSnapGesture } from "../../../utils/timelineSnapping";
import { useMidiSnapVisual, type MidiSnapVisual } from "./midiSnapVisual";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

/** 与默认绑定同形（`modifier.noteNoSnap`）。 */
const SHIFT: Keybinding = { key: "shift", modifierOnly: true, shift: true };
const ALT: Keybinding = { key: "alt", modifierOnly: true, alt: true };

let host: HTMLDivElement;
let root: Root;
let latest: MidiSnapVisual | null = null;

function Probe(props: { snapEnabled: boolean; keybinding: Keybinding | undefined }) {
    latest = useMidiSnapVisual(props);
    return null;
}

async function mount(
    args: {
        snapEnabled?: boolean;
        keybinding?: Keybinding | undefined;
    } = {},
) {
    const props = {
        snapEnabled: args.snapEnabled ?? true,
        keybinding: "keybinding" in args ? args.keybinding : SHIFT,
    };
    await act(async () => {
        root.render(<Probe snapEnabled={props.snapEnabled} keybinding={props.keybinding} />);
    });
    return () => latest!;
}

async function press(type: "keydown" | "keyup", init: KeyboardEventInit) {
    await act(async () => {
        window.dispatchEvent(new KeyboardEvent(type, init));
    });
}

async function gesture(start: boolean) {
    await act(async () => {
        if (start) beginSnapGesture("midi");
        else endSnapGesture("midi");
    });
}

beforeEach(() => {
    latest = null;
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

test("拖动中按住免吸附键：按钮当场变灰，松开就恢复（开关始终是开的）", async () => {
    const read = await mount({ snapEnabled: true });
    expect(read().effective).toBe(true);

    await gesture(true);
    await press("keydown", { key: "Shift", shiftKey: true });
    expect(read().gestureActive).toBe(true);
    expect(read().modifierHeld).toBe(true);
    expect(read().effective).toBe(false);

    await press("keyup", { key: "Shift", shiftKey: false });
    expect(read().modifierHeld).toBe(false);
    expect(read().effective).toBe(true);

    await gesture(false);
    expect(read().gestureActive).toBe(false);
});

test("没有拖拽时按住修饰键：按钮不预测未来，仍然亮着", async () => {
    const read = await mount({ snapEnabled: true });
    await press("keydown", { key: "Shift", shiftKey: true });
    expect(read().modifierHeld).toBe(true);
    expect(read().gestureActive).toBe(false);
    expect(read().effective).toBe(true);
});

test("拖动中不按修饰键：按钮保持亮；开关关着时按住键则临时**打开**吸附", async () => {
    const read = await mount({ snapEnabled: true });
    await gesture(true);
    expect(read().effective).toBe(true);
    await gesture(false);

    /* 取反方向：与时间轴共用 `computeEffectiveSnap` 的同一条语义。 */
    await mount({ snapEnabled: false });
    await gesture(true);
    await press("keydown", { key: "Shift", shiftKey: true });
    expect(read().effective).toBe(true);
    await gesture(false);
});

test("改绑之后旧键失灵、新键生效（不写死 Shift）", async () => {
    const read = await mount({ snapEnabled: true, keybinding: ALT });
    await gesture(true);

    await press("keydown", { key: "Shift", shiftKey: true });
    expect(read().modifierHeld).toBe(false);
    expect(read().effective).toBe(true);

    await press("keydown", { key: "Alt", altKey: true });
    expect(read().modifierHeld).toBe(true);
    expect(read().effective).toBe(false);
    await gesture(false);
});

test("绑定为「无」：按住什么都不发生，也不崩", async () => {
    const read = await mount({ snapEnabled: true, keybinding: { key: "__none__" } });
    await gesture(true);
    await press("keydown", { key: "Shift", shiftKey: true });
    expect(read().modifierHeld).toBe(false);
    expect(read().effective).toBe(true);
    await gesture(false);
});
