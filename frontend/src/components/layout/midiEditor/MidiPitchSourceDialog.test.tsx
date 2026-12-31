// @vitest-environment jsdom
/**
 * 音高参考对话框：**一次提交 = 一个撤销步**，摘要由草稿 + 当前音符实时算出。
 *
 * 钉住：
 * 1. 确定只提交一次，提交的是草稿里那份规则；取消不提交；
 * 2. 通道选择器显示每个通道的真实音符数；
 * 3. 参与数按草稿实时算，0 参与禁用主按钮；读取中禁用主按钮；
 * 4. 没有教程描述段落。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import {
    DEFAULT_MIDI_PITCH_SOURCE,
    type MidiPitchSourceOptions,
} from "../../../features/midiEditor/pitchSource";
import type { MidiNote } from "../../../features/midiEditor/types";
import { MidiPitchSourceDialog, type MidiPitchSourceContext } from "./MidiPitchSourceDialog";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
if ((globalThis as { ResizeObserver?: unknown }).ResizeObserver === undefined) {
    (globalThis as { ResizeObserver: unknown }).ResizeObserver = class {
        observe(): void {}
        unobserve(): void {}
        disconnect(): void {}
    };
}

const t = (key: keyof typeof enUS) => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_match, name: string) => String(vars[name] ?? ""));

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
});

afterEach(() => {
    act(() => root.unmount());
    host.remove();
    document.body.innerHTML = "";
});

function note(channel: number, muted = false): MidiNote {
    return {
        startSec: 0,
        endSec: 1,
        note: 60,
        velocity: 100,
        channel,
        muted,
        releaseVelocity: 0,
    };
}

/** 通道 0 两枚（一枚静音），通道 2 两枚 —— 参与数一眼可辨。 */
const NOTES: MidiNote[] = [note(0), note(0, true), note(2), note(2)];

function makeContext(overrides: Partial<MidiPitchSourceContext> = {}): MidiPitchSourceContext {
    return {
        notes: NOTES,
        theme: "dark",
        scopeLabel: null,
        setPitchSourceOptions: vi.fn(),
        t,
        tVars,
        ...overrides,
    };
}

function render(
    ctx: MidiPitchSourceContext,
    options: MidiPitchSourceOptions = DEFAULT_MIDI_PITCH_SOURCE,
    onClose = vi.fn(),
    onPatch = vi.fn(),
) {
    act(() => {
        root.render(
            <MidiPitchSourceDialog
                dialog={{ kind: "pitchSourceRules", options }}
                ctx={ctx}
                onPatch={onPatch}
                onClose={onClose}
            />,
        );
    });
    const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    expect(dialog).toBeTruthy();
    return { dialog, onClose, onPatch };
}

function actionButton(dialog: HTMLElement, label: string): HTMLButtonElement {
    const button = Array.from(dialog.querySelectorAll("button")).find(
        (candidate) => (candidate.textContent ?? "").trim() === label,
    );
    expect(button, "找不到按钮：" + label).toBeTruthy();
    return button as HTMLButtonElement;
}

function clickAction(dialog: HTMLElement, label: string) {
    const button = actionButton(dialog, label);
    act(() => {
        button.click();
    });
}

describe("音高参考对话框", () => {
    it("确定提交一次，提交的是草稿里那份规则", () => {
        const ctx = makeContext();
        const draft: MidiPitchSourceOptions = {
            channels: 1 << 2,
            flatten: "lowest",
            fillGaps: true,
        };
        const { dialog, onClose } = render(ctx, draft);
        clickAction(dialog, String(enUS.ok));
        expect(ctx.setPitchSourceOptions).toHaveBeenCalledTimes(1);
        expect(ctx.setPitchSourceOptions).toHaveBeenCalledWith(draft);
        expect(onClose).toHaveBeenCalled();
    });

    it("取消不提交", () => {
        const ctx = makeContext();
        const { dialog, onClose } = render(ctx);
        clickAction(dialog, String(enUS.cancel));
        expect(ctx.setPitchSourceOptions).not.toHaveBeenCalled();
        expect(onClose).toHaveBeenCalled();
    });

    it("没有教程描述段落（旧 help 不再出现）", () => {
        const ctx = makeContext();
        const { dialog } = render(ctx);
        expect(dialog.textContent).not.toContain("derived from these notes");
    });

    it("用 4x4 通道选择器，每格写真实音符数", () => {
        const ctx = makeContext();
        const { dialog } = render(ctx);
        const picker = dialog.querySelector<HTMLElement>("[data-hs-midi-channel-picker]");
        expect(picker).not.toBeNull();
        const buttons = picker!.querySelectorAll<HTMLElement>(
            "[data-hs-midi-channel-picker-button]",
        );
        expect(buttons).toHaveLength(16);
        expect(picker!.querySelector(".grid-cols-4")).not.toBeNull();
        expect(dialog.querySelector("[data-hs-midi-channel-matrix]")).toBeNull();
        expect(dialog.textContent).toContain("16 / 16");
        expect(buttons[0]!.textContent).toContain("Channel 1 · 2 notes");
        expect(buttons[2]!.textContent).toContain("Channel 3 · 2 notes");
        expect(buttons[1]!.textContent).toContain("Channel 2 · 0 notes");
        expect(buttons[0]!.getAttribute("aria-label")).toBe("Channel 1 · 2 notes");
    });

    it("参与数由草稿 + 当前音符实时算（不是快照里的旧值）", () => {
        const all = render(makeContext(), DEFAULT_MIDI_PITCH_SOURCE);
        expect(all.dialog.textContent).toContain("3/4 notes feeding");
        act(() => root.unmount());
        host.remove();
        host = document.createElement("div");
        document.body.appendChild(host);
        root = createRoot(host);
        const onlyZero = render(makeContext(), { ...DEFAULT_MIDI_PITCH_SOURCE, channels: 1 << 0 });
        expect(onlyZero.dialog.textContent).toContain("1/4 notes feeding");
    });

    it("没有音符参与时显示 empty 且禁用确定", () => {
        const ctx = makeContext();
        const { dialog } = render(ctx, { ...DEFAULT_MIDI_PITCH_SOURCE, channels: 1 << 1 });
        expect(dialog.textContent).toContain(String(enUS.midi_pitch_source_empty));
        expect(actionButton(dialog, String(enUS.ok)).disabled).toBe(true);
        expect(dialog.textContent).not.toContain(String(enUS.midi_pitch_source_mask_none));
    });

    it("读取中（notes=null）禁用确定", () => {
        const ctx = makeContext({ notes: null });
        const { dialog } = render(ctx);
        expect(actionButton(dialog, String(enUS.ok)).disabled).toBe(true);
        expect(dialog.textContent).toContain(String(enUS.midi_loading));
    });

    it("作用范围行来自调用方（根轨名）", () => {
        const ctx = makeContext({ scopeLabel: 'Scope: root track "Vocal"' });
        const { dialog } = render(ctx);
        expect(dialog.querySelector("[data-hs-midi-pitch-scope]")?.textContent).toContain("Vocal");
    });

    it("点通道选择器的一格只改那份草稿，不提交", () => {
        const ctx = makeContext();
        const onPatch = vi.fn();
        const { dialog } = render(
            ctx,
            { ...DEFAULT_MIDI_PITCH_SOURCE, channels: 0xffff },
            vi.fn(),
            onPatch,
        );
        const first = dialog.querySelector<HTMLElement>("[data-hs-midi-channel-picker-button]");
        act(() => first!.click());
        expect(onPatch).toHaveBeenCalledWith({
            kind: "pitchSourceRules",
            options: { ...DEFAULT_MIDI_PITCH_SOURCE, channels: 0xfffe },
        });
        expect(ctx.setPitchSourceOptions).not.toHaveBeenCalled();
    });

    it("重叠时用分段控制；不再有解释性 hint", () => {
        const ctx = makeContext();
        const onPatch = vi.fn();
        const { dialog } = render(ctx, DEFAULT_MIDI_PITCH_SOURCE, vi.fn(), onPatch);
        expect(dialog.textContent).toContain(String(enUS.midi_pitch_source_overlap_label));
        const low = Array.from(dialog.querySelectorAll<HTMLElement>('[role="radio"]')).find(
            (button) => (button.textContent ?? "").trim() === String(enUS.midi_pitch_source_lowest),
        );
        expect(low).not.toBeUndefined();
        act(() => low!.click());
        expect(onPatch).toHaveBeenCalledWith({
            kind: "pitchSourceRules",
            options: { ...DEFAULT_MIDI_PITCH_SOURCE, flatten: "lowest" },
        });
    });
});
