// @vitest-environment jsdom
/**
 * MIDI 面板**装配层**的契约（空态分支）。
 *
 * 【为什么先钉这一段】用户实际撞到的是这里的两种失败形态：
 *
 * 1. **"这个宿主没有 MIDI item"与"面板坏了"长得一模一样** —— 纯 ARA 宿主上
 *    根本没有 MIDI item 这一层，新建按钮必须**禁用并说明**，而不是让用户点一次
 *    吃一个字符串错误。反过来，能建的时候必须真的可点。
 * 2. **片段被删之后面板炸掉** —— 面板按 `clipId` 从 store 里找片段，删掉之后
 *    查找结果是 `null`；这条路径必须回到空态，而不是对着 `undefined` 继续渲染。
 *
 * 另外钉住焦点面的声明：根节点上的 `data-hs-surface="midiEditor"` 曾经是一个
 * **系统不认识**的值（不在 `EditSurfaceId` 里），于是面板里按 Ctrl+C 复制的是
 * 片段。声明一个系统不认识的表面比不声明更糟 —— 它看起来是对的。
 *
 * 有 MIDI 内容的完整形态由 `useMidiEditorModel` 的测试与集成路径覆盖；这里
 * 只验证"给定一个没有 MIDI 内容的面板，它必须长成这样"。
 */
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiEditorPanel } from "./MidiEditorPanel";
import type { MidiEditorModel } from "./useMidiEditorModel";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

/** 面板从 store 里读的那几个字段（`NewMidiClipDialog` 也会读三个）。 */
const store = vi.hoisted(() => ({
    session: {
        clips: [] as Array<{ id: string; activeTakeId?: string; name: string }>,
        selectedClipId: "" as string,
        tracks: [] as Array<{ id: string; name: string }>,
        selectedTrackId: null as string | null,
        playheadSec: 0,
    },
}));

/** 面板真正读到的模型字段（空态分支只读两个）。 */
const model = vi.hoisted(() => ({
    value: { isMidiClip: false, canImportMidiAsClip: () => true } as Partial<MidiEditorModel>,
}));

vi.mock("../../../app/hooks", () => ({
    useAppSelector: (selector: (state: unknown) => unknown) => selector({ session: store.session }),
    useAppDispatch: () => () => undefined,
}));

vi.mock("./useMidiEditorModel", () => ({
    useMidiEditorModel: () => model.value as MidiEditorModel,
    setActiveMidiEditorRoot: () => undefined,
}));

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    store.session.clips = [];
    store.session.selectedClipId = "";
    model.value = { isMidiClip: false, canImportMidiAsClip: () => true };
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(children: ReactNode = <MidiEditorPanel />) {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>{children}</I18nProvider>
            </AppThemeProvider>,
        );
    });
}

function surfaceRoot(): HTMLElement | null {
    return host.querySelector<HTMLElement>('[data-hs-surface="midiEditor"]');
}

function buttonLabelled(label: string): HTMLButtonElement | null {
    return (
        Array.from(host.querySelectorAll<HTMLButtonElement>("button")).find(
            (node) => (node.textContent ?? "").trim() === label,
        ) ?? null
    );
}

test("根节点声明了系统认识的焦点面", async () => {
    await mount();
    expect(surfaceRoot()).not.toBeNull();
});

test("没有 MIDI 内容时是空态，且能建片段时按钮可点", async () => {
    await mount();
    const text = host.textContent ?? "";
    expect(text).toContain(enUS.midi_editor_empty);
    expect(text).toContain(enUS.midi_editor_empty_hint);
    // 按钮要说出**建什么**，而不是一个没有宾语的「创建」。
    const create = buttonLabelled(enUS.midi_new_clip_title);
    expect(create, "空态里没有新建按钮").not.toBeNull();
    expect(create!.disabled).toBe(false);
    expect(buttonLabelled(enUS.midi_new_clip_create)).toBeNull();
});

test("宿主不提供 MIDI item 时：按钮禁用并说明原因", async () => {
    model.value = { isMidiClip: false, canImportMidiAsClip: () => false };
    await mount();
    const create = buttonLabelled(enUS.midi_new_clip_title);
    expect(create, "空态里没有新建按钮").not.toBeNull();
    expect(create!.disabled).toBe(true);
    expect(host.textContent ?? "").toContain(enUS.midi_editor_requires_midi_item);
    // 不可用的时候**不能**再给一句"点这里新建"的诱导文案。
    expect(host.textContent ?? "").not.toContain(enUS.midi_editor_empty_hint);
});

test("片段被删（选中 id 还在、clip 已不在）时回到空态，不崩", async () => {
    store.session.selectedClipId = "clip-gone";
    store.session.clips = [];
    await mount();
    expect(surfaceRoot()).not.toBeNull();
    expect(host.textContent ?? "").toContain(enUS.midi_editor_empty);
});
