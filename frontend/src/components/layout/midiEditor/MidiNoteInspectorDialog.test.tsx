// @vitest-environment jsdom
/**
 * 音符属性对话框的契约。
 *
 * 【这个文件钉住什么】旧实现是常驻面板底部的检查器：4 个裸 `<input type="number">`
 * 加 1 个裸 checkbox，吃掉约 40px 高度；更糟的是它 450ms 防抖提交 —— 用户改完
 * 最后一个数字直接关面板，`clearTimeout` 把改动静默丢掉。改成对话框之后有三条
 * 必须被钉住的语义：
 *
 * 1. **一次确定 = 一次 IPC**：`commitOps` 只被调用一次，且只含一条 `update_notes`；
 * 2. **Esc 不提交**：取消路径绝不能写后端；
 * 3. **没有选中音符时不是空表单**：给一句说明，而不是让用户对着一排灰输入框。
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

/**
 * 只填本组件真正读到的字段。
 *
 * 【为什么可以只填一部分】这个对话框是**受控视图**：所有状态与提交都在
 * `useMidiEditorModel` 里，组件只读 8 个字段。造一整个模型反而会把测试绑在
 * 与它无关的四十多个成员上 —— 那些字段的契约由 `useMidiEditorModel` 自己的
 * 测试与集成测试负责。因此这里一次显式断言型转换，把边界写清楚。
 */
function makeModel(overrides: Partial<Record<string, unknown>> = {}): MidiEditorModel {
    const merged = {
        t: (key: string) => key,
        tVars: (key: string, vars: Record<string, unknown>) => key + JSON.stringify(vars),
        dialogs: { inspector: true },
        setDialogs: vi.fn(),
        notes: [NOTE],
        selectedNotes: [NOTE],
        selectedCount: 1,
        commitOps: vi.fn(async () => true),
        readoutPosition: (sec: number) => sec.toFixed(3) + "s",
        readoutDuration: (sec: number) => sec.toFixed(3) + "s",
        releaseVelocityRoundTrip: true,
        ...overrides,
    };
    /*
     * 选区与下标必须由**同一份 notes** 推出来。
     *
     * 写死 `selection: handlesOfIndices([NOTE], [0])` 会让 overrides 里的 notes 与
     * 选区脱节（多选用例给了两枚音符，选区却只有第一枚 —— 提交就只改一枚）。
     */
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
    // Radix 把对话框 portal 到 document.body，不在挂载点里。
    document.body.innerHTML = "";
});

/**
 * 真实的三个切片，不是替身。
 *
 * 【为什么必须给 store】`AppNumberField` 内部读键位（`useFineAdjustModifier` →
 * `selectKeybinding`）来支持"按住精细调整键" —— 少一层 Provider 会直接抛
 * "could not find react-redux context value"，而不是退化成默认行为。
 */
function makeStore() {
    return configureStore({
        reducer: combineReducers({
            session: sessionReducer,
            keybindings: keybindingsReducer,
            interaction: interactionReducer,
        }),
    });
}

async function mountDialog(model: MidiEditorModel) {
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

function dialog(): HTMLElement | null {
    return document.querySelector<HTMLElement>('[role="dialog"]');
}

function actionButton(name: string): HTMLButtonElement | null {
    return (
        Array.from(document.querySelectorAll<HTMLButtonElement>("button")).find(
            (node) => (node.textContent ?? "").trim() === name,
        ) ?? null
    );
}

test("渲染五个字段与静音开关（全部走 AppField / AppSwitchRow）", async () => {
    await mountDialog(makeModel());
    expect(dialog()).not.toBeNull();
    const text = document.body.textContent ?? "";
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

test("一次确定 = 一次提交，且只含一条 update_notes", async () => {
    const model = makeModel();
    await mountDialog(model);
    const ok = actionButton("ok");
    expect(ok, "找不到确定按钮").not.toBeNull();
    await act(async () => {
        ok!.click();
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
    // 提交后选区要按稳定 id 跟上，否则下一次操作会落在旧下标上。
    expect([...keep]).toHaveLength(1);
    // 关闭也走同一次点击，不再留一个"提交了但没关"的状态。
    expect(model.setDialogs as unknown as ReturnType<typeof vi.fn>).toHaveBeenCalled();
});

test("多选：只开放力度 / 通道 / 静音，一次提交批量生效", async () => {
    const second: MidiNote = { ...NOTE, startSec: 3, endSec: 3.5, note: 67, channel: 2 };
    const model = makeModel({
        notes: [NOTE, second],
        selectedNotes: [NOTE, second],
        selectedCount: 2,
    });
    await mountDialog(model);

    // 逐音符无关的字段不渲染（结构性不可用 ⇒ 不渲染，而不是灰掉）。
    const text = document.body.textContent ?? "";
    expect(text).not.toContain("midi_inspector_note");
    expect(text).not.toContain("midi_inspector_start");
    expect(text).not.toContain("midi_inspector_end");
    // 可整批设定的三个字段仍在。
    expect(text).toContain("midi_inspector_velocity");
    expect(text).toContain("midi_inspector_channel");
    expect(text).toContain("midi_inspector_muted");

    const ok = actionButton("ok");
    await act(async () => {
        ok!.click();
    });
    const commitOps = model.commitOps as unknown as ReturnType<typeof vi.fn>;
    expect(commitOps).toHaveBeenCalledTimes(1);
    const [ops] = commitOps.mock.calls[0] as [
        Array<{ type: string; updates: Array<{ index: number }> }>,
        Set<string>,
    ];
    // 一条 op、两枚音符 —— 一个手势一个撤销单元。
    expect(ops).toHaveLength(1);
    expect(ops[0]!.updates.map((update) => update.index)).toEqual([0, 1]);
});

test("起点 / 终点同时给音乐时间，释放力度写进 release_velocity", async () => {
    const model = makeModel();
    await mountDialog(model);
    const text = document.body.textContent ?? "";
    // 音乐时间是阅读单位：秒输入下面必须有一行格式化后的时间。
    expect(text).toContain("1.500s");
    expect(text).toContain("2.250s");
    // 宿主能往返时不显示"读不回来"的说明。
    expect(text).not.toContain("midi_inspector_release_velocity_hint");

    const ok = actionButton("ok");
    await act(async () => {
        ok!.click();
    });
    const commitOps = model.commitOps as unknown as ReturnType<typeof vi.fn>;
    const [ops] = commitOps.mock.calls[0] as [
        Array<{ updates: Array<{ note: { release_velocity: number } }> }>,
    ];
    expect(ops[0]!.updates[0]!.note.release_velocity).toBe(64);
});

test("宿主读不回释放力度时给出说明（不是静默吃掉）", async () => {
    const model = makeModel({ releaseVelocityRoundTrip: false });
    await mountDialog(model);
    expect(document.body.textContent ?? "").toContain("midi_inspector_release_velocity_hint");
});

test("Esc 只关闭，绝不写后端", async () => {
    const model = makeModel();
    await mountDialog(model);
    const content = dialog();
    expect(content).not.toBeNull();
    await act(async () => {
        content!.dispatchEvent(
            new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }),
        );
    });
    expect(model.commitOps as unknown as ReturnType<typeof vi.fn>).not.toHaveBeenCalled();
});

test("没有选中音符时给一句说明，而不是一排灰输入框", async () => {
    await mountDialog(makeModel({ notes: [], selectedNotes: [], selectedCount: 0 }));
    expect(document.body.textContent ?? "").toContain("midi_inspector_empty");
    expect(document.body.textContent ?? "").not.toContain("midi_inspector_note");
});
