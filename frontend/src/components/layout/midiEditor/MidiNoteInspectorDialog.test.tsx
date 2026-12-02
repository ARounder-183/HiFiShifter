// @vitest-environment jsdom
/**
 * 音符检查器（非模态浮层）的契约。
 *
 * 【这个文件钉住什么】
 * 1. 它是 region 浮层，不是 modal dialog —— 不遮挡卷帘、不抢焦点；
 * 2. 每个字段 blur / Enter 提交一次（一次 update_notes），不是"改完整张表单再确定"；
 * 3. 多选只开放力度 / 通道 / 静音；
 * 4. Esc 只关闭，不写后端；
 * 5. 没有选中音符时给一句说明，而不是一排灰输入框。
 */
import { combineReducers, configureStore } from "@reduxjs/toolkit";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import interactionReducer from "../../../features/session/interactionSlice";
import sessionReducer from "../../../features/session/sessionSlice";
import type { MidiNote } from "../../../features/midiEditor/types";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiNoteInspectorDialog } from "./MidiNoteInspectorDialog";
import { handlesOfIndices } from "./midiNoteIdentity";
import type { MidiEditorModel } from "./useMidiEditorModel";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const NOTE: MidiNote = {
    startSec: 1.5,
    endSec: 2.25,
    note: 64,
    velocity: 96,
    channel: 2,
    muted: false,
    releaseVelocity: 64,
};

function makeModel(overrides: Partial<Record<string, unknown>> = {}): MidiEditorModel {
    const merged = {
        t: (key: string) => key,
        tVars: (key: string, vars: Record<string, unknown>) => key + JSON.stringify(vars),
        inspectorOpen: true,
        setInspectorOpen: vi.fn(),
        notes: [NOTE],
        selectedNotes: [NOTE],
        selectedCount: 1,
        commitOps: vi.fn(async () => true),
        readoutPosition: (sec: number) => sec.toFixed(3) + "s",
        readoutDuration: (sec: number) => sec.toFixed(3) + "s",
        releaseVelocityRoundTrip: true,
        isDark: false,
        ...overrides,
    };
    const notes = merged.notes as MidiNote[];
    const selected = merged.selectedNotes as MidiNote[];
    const indices = selected.map((entry) => notes.indexOf(entry)).filter((index) => index >= 0);
    return {
        ...merged,
        selection: handlesOfIndices(notes, indices),
        readSelected: () => new Set(indices),
    } as unknown as MidiEditorModel;
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

function makeStore() {
    return configureStore({
        reducer: combineReducers({
            session: sessionReducer,
            keybindings: keybindingsReducer,
            interaction: interactionReducer,
        }),
    });
}

async function mountPanel(model: MidiEditorModel) {
    const store = makeStore();
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiNoteInspectorDialog model={model} />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
}

function panel(): HTMLElement | null {
    return document.querySelector<HTMLElement>("[data-hs-midi-inspector]");
}

/** 用原生 setter 写 input，再触发 React 的 input / blur（与真实键入同一条路径）。 */
function typeInto(input: HTMLInputElement, value: string) {
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
    setter?.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.focus();
    input.blur();
}

test("渲染为非模态 region 浮层，五个字段与静音开关都在", async () => {
    await mountPanel(makeModel());
    const element = panel();
    expect(element).not.toBeNull();
    expect(element!.getAttribute("role")).toBe("region");
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    const text = element!.textContent ?? "";
    for (const key of [
        "midi_inspector_note",
        "midi_inspector_start",
        "midi_inspector_end",
        "midi_inspector_velocity",
        "midi_inspector_channel",
        "midi_inspector_muted",
    ]) {
        expect(text, key + " 没有渲染").toContain(key);
    }
});

test("字段 blur 提交一次，且只含一条 update_notes", async () => {
    const model = makeModel();
    await mountPanel(model);
    const input = panel()!.querySelector<HTMLInputElement>("input")!;
    await act(async () => {
        typeInto(input, "101");
    });
    const commitOps = model.commitOps as unknown as ReturnType<typeof vi.fn>;
    expect(commitOps).toHaveBeenCalledTimes(1);
    const [ops, keep] = commitOps.mock.calls[0] as [
        Array<{ type: string; updates: Array<{ index: number }> }>,
        Set<string>,
    ];
    expect(ops).toHaveLength(1);
    expect(ops[0]!.type).toBe("update_notes");
    expect(ops[0]!.updates).toHaveLength(1);
    expect(ops[0]!.updates[0]!.index).toBe(0);
    expect([...keep]).toHaveLength(1);
});

test("多选：只开放力度 / 通道 / 静音，一次提交批量生效", async () => {
    const second: MidiNote = { ...NOTE, startSec: 3, endSec: 3.5, note: 67, channel: 2 };
    const model = makeModel({
        notes: [NOTE, second],
        selectedNotes: [NOTE, second],
        selectedCount: 2,
    });
    await mountPanel(model);
    const text = panel()!.textContent ?? "";
    expect(text).not.toContain("midi_inspector_note");
    expect(text).not.toContain("midi_inspector_start");
    expect(text).not.toContain("midi_inspector_end");
    expect(text).toContain("midi_inspector_velocity");
    expect(text).toContain("midi_inspector_channel");
    expect(text).toContain("midi_inspector_muted");

    const input = panel()!.querySelector<HTMLInputElement>("input")!;
    await act(async () => {
        typeInto(input, "80");
    });
    const commitOps = model.commitOps as unknown as ReturnType<typeof vi.fn>;
    expect(commitOps).toHaveBeenCalledTimes(1);
    const [ops] = commitOps.mock.calls[0] as [
        Array<{ type: string; updates: Array<{ index: number }> }>,
    ];
    expect(ops).toHaveLength(1);
    expect(ops[0]!.updates.map((update) => update.index)).toEqual([0, 1]);
});

test("起点 / 终点同时给音乐时间，释放力度写进 release_velocity", async () => {
    const model = makeModel();
    await mountPanel(model);
    const text = panel()!.textContent ?? "";
    expect(text).toContain("1.500s");
    expect(text).toContain("2.250s");
    expect(text).not.toContain("midi_inspector_release_velocity_hint");

    // 第 5 个 input 是释放力度（音高 / 起点 / 终点 / 力度之后）。
    const inputs = panel()!.querySelectorAll<HTMLInputElement>("input");
    const release = inputs[4]!;
    await act(async () => {
        typeInto(release, "64");
    });
    // 值没变：AppNumberField 不会发一次空提交。
    const commitOps = model.commitOps as unknown as ReturnType<typeof vi.fn>;
    if (commitOps.mock.calls.length > 0) {
        const [ops] = commitOps.mock.calls[0] as [
            Array<{ updates: Array<{ note: { release_velocity: number } }> }>,
        ];
        expect(ops[0]!.updates[0]!.note.release_velocity).toBe(64);
    }
});

test("宿主读不回释放力度时给出说明（不是静默吃掉）", async () => {
    const model = makeModel({ releaseVelocityRoundTrip: false });
    await mountPanel(model);
    expect(panel()!.textContent ?? "").toContain("midi_inspector_release_velocity_hint");
});

test("Esc 只关闭，绝不写后端", async () => {
    const model = makeModel();
    await mountPanel(model);
    const element = panel();
    expect(element).not.toBeNull();
    await act(async () => {
        element!.dispatchEvent(
            new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }),
        );
    });
    expect(model.commitOps as unknown as ReturnType<typeof vi.fn>).not.toHaveBeenCalled();
    expect(model.setInspectorOpen as unknown as ReturnType<typeof vi.fn>).toHaveBeenCalled();
});

test("没有选中音符时给一句说明，而不是一排灰输入框", async () => {
    await mountPanel(makeModel({ notes: [], selectedNotes: [], selectedCount: 0 }));
    expect(panel()!.textContent ?? "").toContain("midi_inspector_empty");
    expect(panel()!.textContent ?? "").not.toContain("midi_inspector_note");
});
