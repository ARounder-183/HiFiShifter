// @vitest-environment jsdom
/**
 * 音高参考规则对话框：**一次提交 = 一个撤销步**。
 *
 * 【它取代了检查器「来源」页】那一页是逐控件即时提交：改通道掩码与压平方式是
 * 两次撤销，而用户按一次 Ctrl+Z 只退一半。这里钉住三件事：
 *
 * 1. 确定只提交**一次**，提交的是草稿里那份规则；
 * 2. 取消不提交；
 * 3. 派生音符数来自快照，不是前端自己数。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import {
    DEFAULT_MIDI_PITCH_SOURCE,
    type MidiPitchSourceOptions,
} from "../../../features/midiEditor/pitchSource";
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

function makeContext(overrides: Partial<MidiPitchSourceContext> = {}): MidiPitchSourceContext {
    return {
        derivedNotes: 7,
        theme: "dark",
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

function clickAction(dialog: HTMLElement, label: string) {
    const button = Array.from(dialog.querySelectorAll("button")).find(
        (candidate) => (candidate.textContent ?? "").trim() === label,
    );
    expect(button, "找不到按钮：" + label).toBeTruthy();
    act(() => {
        button!.click();
    });
}

/**
 * 对话框关掉即可，不要求"恰好一次"：`AppDialog` 的动作按钮在 `onClick` 之后还会
 * 自己回调 `onOpenChange(false)`（见 ui/Dialog.tsx 的 `autoClose`），两次都幂等。
 * 真正要数的次数是**写入**（`setPitchSourceOptions`），那一条恒为 1。
 */
describe("音高参考规则对话框", () => {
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

    it("派生音符数来自快照，不是前端自己数", () => {
        const ctx = makeContext({ derivedNotes: 42 });
        const { dialog } = render(ctx);
        expect(dialog.textContent).toContain("42");
    });

    it("用 4x4 通道选择器，不再用单列通道矩阵", () => {
        const ctx = makeContext();
        const { dialog } = render(ctx);
        const picker = dialog.querySelector<HTMLElement>("[data-hs-midi-channel-picker]");
        expect(picker).not.toBeNull();
        expect(picker!.querySelectorAll("[data-hs-midi-channel-picker-button]")).toHaveLength(16);
        expect(picker!.querySelector(".grid-cols-4")).not.toBeNull();
        expect(dialog.querySelector("[data-hs-midi-channel-matrix]")).toBeNull();
        expect(dialog.textContent).toContain("16 / 16");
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

    it("重叠时用分段控制，说明在对话框顶部", () => {
        const ctx = makeContext();
        const onPatch = vi.fn();
        const { dialog } = render(ctx, DEFAULT_MIDI_PITCH_SOURCE, vi.fn(), onPatch);
        expect(dialog.textContent).toContain(String(enUS.midi_pitch_source_overlap_label));
        expect(dialog.textContent).toContain(String(enUS.midi_pitch_source_help));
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
