// @vitest-environment jsdom
/**
 * 命令带的表面：过滤、键盘导航、执行、禁用、portal。
 *
 * 【为什么这些必须在 DOM 里验】模型的判据（哪一行禁用、哪一行排第一）由
 * `midiCommandPaletteModel.test.ts` 钉死；这里只验"用户按下去发生了什么" ——
 * 尤其是**禁用行不能被 Enter 执行**（一条只读的行被回车执行，是这一类界面里
 * 最容易漏的一条）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { MidiCommandPalette } from "./MidiCommandPalette";
import type { MidiCommandState } from "./midiCommandSpecs";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const t = (key: keyof typeof enUS) => String(enUS[key]);

function state(overrides: Partial<MidiCommandState> = {}): MidiCommandState {
    return {
        canWrite: true,
        caps: {
            canWrite: true,
            canCopyMidi: true,
            canExportMidi: true,
            canOpenHostEditor: false,
            canChangePitchSource: true,
            canMuteOthers: true,
            canAttachPitchReference: true,
            canBakePitchSource: true,
        },
        selectionCount: 1,
        noteCount: 4,
        clipboardCount: 0,
        playheadInClip: true,
        selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
        single: {
            pitch: 60,
            startSec: 1,
            lengthSec: 0.5,
            velocity: 100,
            channel: 0,
            muted: false,
        },
        common: { channel: 0, muted: false },
        pitchSource: false,
        pitchSourceOptions: null,
        selectionChannels: [0],
        view: { ghostNotes: false, showMidiLayer: true },
        midiSnapEnabled: true,
        midiGrid: "1/16",
        laneValue: null,
        laneBend: false,
        pointerPitch: null,
        t,
        ...overrides,
    } as MidiCommandState;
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

function render(props: {
    onRun: (command: string) => void;
    onClose?: () => void;
    state?: MidiCommandState;
    recent?: readonly string[];
}) {
    return act(async () => {
        root.render(
            <MidiCommandPalette
                state={props.state ?? state()}
                shortcuts={{ quantize: "Q" }}
                recent={props.recent ?? []}
                onRun={props.onRun as never}
                onClose={props.onClose ?? (() => undefined)}
                t={t as never}
            />,
        );
    });
}

function panel(): HTMLElement {
    const element = document.querySelector<HTMLElement>("[data-hs-midi-command-palette]");
    if (!element) throw new Error("命令带没有挂载");
    return element;
}

function input(): HTMLInputElement {
    const element = panel().querySelector<HTMLInputElement>("input");
    if (!element) throw new Error("命令带没有输入框");
    return element;
}

function rows(): HTMLElement[] {
    return [...panel().querySelectorAll<HTMLElement>("[data-hs-midi-palette-row]")];
}

async function type(text: string) {
    const element = input();
    await act(async () => {
        // React 的受控 input：走原生 setter + input 事件。
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
        setter?.call(element, text);
        element.dispatchEvent(new Event("input", { bubbles: true }));
    });
}

async function press(key: string) {
    await act(async () => {
        input().dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true }));
    });
}

test("portal 到 body：面板不在挂载点里", async () => {
    await render({ onRun: () => undefined });
    expect(host.querySelector("[data-hs-midi-command-palette]")).toBeNull();
    expect(document.body.contains(panel())).toBe(true);
});

test("空查询列出全部命令，并带「最近」一节", async () => {
    await render({ onRun: () => undefined, recent: ["quantize"] });
    const recent = document.querySelector("[data-hs-midi-palette-section='recent']");
    expect(recent).not.toBeNull();
    expect(rows().length).toBeGreaterThan(50);
});

test("输入即过滤：quant 只留与量化相关的行，且第一行就是它", async () => {
    await render({ onRun: () => undefined });
    await type("quant");
    const commands = rows().map((row) => row.dataset.hsMidiPaletteRow);
    expect(commands[0]).toBe("quantize");
    expect(commands.length).toBeLessThan(10);
    // 键位列显示当前绑定。
    expect(rows()[0]!.textContent).toContain("Q");
});

test("↑↓ 移动、Enter 执行当前行", async () => {
    const onRun = vi.fn();
    await render({ onRun });
    await type("quant");
    await press("ArrowDown");
    await press("ArrowUp");
    await press("Enter");
    expect(onRun).toHaveBeenCalledWith("quantize");
});

test("Esc 关闭", async () => {
    const onClose = vi.fn();
    await render({ onRun: () => undefined, onClose });
    await press("Escape");
    expect(onClose).toHaveBeenCalled();
});

test("禁用行：列出、标记 aria-disabled，且点击 / 回车都不执行", async () => {
    const onRun = vi.fn();
    // 空选区 ⇒ 「剪切」禁用（与右键菜单同一条判据）。
    await render({ onRun, state: state({ selectionCount: 0 }) });
    await type("Cut");
    const row = rows().find((entry) => entry.dataset.hsMidiPaletteRow === "cut");
    expect(row).toBeDefined();
    expect(row!.getAttribute("aria-disabled")).toBe("true");
    expect(row!.dataset.disabled).toBe("true");
    await act(async () => row!.click());
    await press("Enter");
    expect(onRun).not.toHaveBeenCalled();
});

test("有选区时同一条命令可执行", async () => {
    const onRun = vi.fn();
    await render({ onRun, state: state({ selectionCount: 1 }) });
    await type("Cut");
    const row = rows().find((entry) => entry.dataset.hsMidiPaletteRow === "cut");
    await act(async () => row!.click());
    expect(onRun).toHaveBeenCalledWith("cut");
});
