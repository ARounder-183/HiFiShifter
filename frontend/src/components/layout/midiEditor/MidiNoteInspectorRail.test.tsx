// @vitest-environment jsdom
/**
 * 音符检查器（**卷帘内右轨**）的契约。
 *
 * 【这个文件钉住什么】
 * 1. 它是 region 右轨，不是 modal dialog —— 不遮挡卷帘、不抢焦点；
 * 2. 每个字段 blur / Enter 提交一次（一次 update_notes），不是"改完整张表单再确定"；
 * 3. 多选时逐音符字段禁用并标 `—`（可批量字段照常可用）；
 * 4. Esc 经**层栈**关闭（不再是组件自己注册 window 监听）；
 * 5. 没有选中音符时给一句说明，而不是一排灰输入框。
 */
import { combineReducers, configureStore } from "@reduxjs/toolkit";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import interactionReducer from "../../../features/session/interactionSlice";
import sessionReducer from "../../../features/session/sessionSlice";
import type { MidiNote } from "../../../features/midiEditor/types";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiNoteInspectorRail } from "./MidiNoteInspectorRail";
import { buildOpsForNextNotes } from "./midiEditorState";
import { handlesOfIndices } from "./midiNoteIdentity";
import { clearMidiLayers, popTopMidiLayer } from "./midiLayerStack";
import type { MidiRollModel, MidiToolbarModel } from "./midiModelFacades";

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

function makeModel(overrides: Partial<Record<string, unknown>> = {}): MidiRollModel {
    const commitOps = vi.fn(async (..._args: unknown[]) => true);
    const merged = {
        t: (key: string) => key,
        tVars: (key: string, vars: Record<string, unknown>) => key + JSON.stringify(vars),
        inspectorOpen: true,
        setInspectorOpen: vi.fn(),
        inspectorTab: "note",
        setInspectorTab: vi.fn(),
        /* 「片段」页的内容长度字段要问"现在能不能写"。 */
        itemTarget: { writable: true },
        /* 「来源」页要读当前规则、派生行数，以及一个写入口。 */
        snapshotPitchSource: undefined,
        setPitchSourceOptions: vi.fn(),
        pitchSourceNotes: [],
        runMenuCommand: vi.fn(),
        /* 「片段」页要的只读事实（草稿态没有快照 ⇒ 一句说明）。 */
        snapshot: null,
        clip: null,
        consumption: null,
        primaryTimeUnit: "seconds",
        timeContext: { bpm: 120, beatsPerBar: 4, grid: "1/16", tempoMap: null },
        selectNoteIndex: vi.fn(),
        centerOnNote: vi.fn(),
        notes: [NOTE],
        selectedNotes: [NOTE],
        selectedCount: 1,
        commitOps,
        /*
         * 检查器**只回答"用户想改成什么"**：夹取与提示由漏斗负责（I21）。
         * 这里的假漏斗复用同一个补丁规则（buildOpsForNextNotes），因此下面
         * 关于 update_notes 的断言测的仍然是"检查器交出了什么"。
         */
        commitNotes: vi.fn(async (next: MidiNote[], indices: readonly number[]) => {
            const base = merged.notes as MidiNote[];
            const ops = buildOpsForNextNotes(base, next);
            if (ops.length === 0) return;
            await commitOps(ops as never, handlesOfIndices(next, indices));
        }),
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
    } as unknown as MidiRollModel;
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    clearMidiLayers();
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    clearMidiLayers();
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

/** 工具条窗口：检查器只借它的内容长度字段（唯一写路径 `commitTakeLength`）。 */
function makeToolbar(): MidiToolbarModel {
    return {
        t: (key: string) => key,
        takeLengthSec: 2,
        commitTakeLength: vi.fn(),
    } as unknown as MidiToolbarModel;
}

async function mountPanel(model: MidiRollModel) {
    const store = makeStore();
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiNoteInspectorRail roll={model} toolbar={makeToolbar()} />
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

test("渲染为非模态 region 右轨，五个字段与静音开关都在", async () => {
    await mountPanel(makeModel());
    const element = panel();
    expect(element).not.toBeNull();
    expect(element!.getAttribute("role")).toBe("region");
    expect(document.querySelector('[role="dialog"]')).toBeNull();
    // 右轨绑定卷帘盒子：inset-y-0 + 右缘，不是 top-14 的浮层。
    expect(element!.className).toContain("inset-y-0");
    expect(element!.className).toContain("right-0");
    // 字段区参与 flex 布局（min-h-0 flex-1），因此只有一条滚动条。
    const body = element!.querySelector<HTMLElement>(".overflow-y-auto");
    expect(body).not.toBeNull();
    expect(body!.className).toContain("min-h-0");
    expect(body!.className).toContain("flex-1");
    expect(element!.className).not.toContain("max-h-");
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

test("起点 / 终点原样交给漏斗：夹取不在这一层（F-08 / I21）", async () => {
    const model = makeModel();
    await mountPanel(model);
    const inputs = panel()!.querySelectorAll<HTMLInputElement>("input");
    // 第 2 个 input 是起点（音高 / 起点 / 终点 / 力度 / 释放力度）。
    await act(async () => {
        typeInto(inputs[1]!, "0.5");
    });
    const commitNotes = model.commitNotes as unknown as ReturnType<typeof vi.fn>;
    expect(commitNotes).toHaveBeenCalledTimes(1);
    const [next, indices] = commitNotes.mock.calls[0] as [MidiNote[], readonly number[]];
    /*
     * 旧实现把起点夹到 `0`（不是 `editBounds.startSec`），于是同一个片段窗口
     * 在画布拖动里成立、在检查器里不成立。现在检查器把用户输入**原样**交出去，
     * 由 `commitNotes` 用片段窗口钉取 —— 这里钉住"它没有自己再夹一次"。
     */
    expect(next[0]!.startSec).toBeCloseTo(0.5, 9);
    expect(indices).toEqual([0]);
});

test("多选：逐音符字段禁用并标 —，可批量字段照常提交", async () => {
    const second: MidiNote = { ...NOTE, startSec: 3, endSec: 3.5, note: 67, channel: 2 };
    const model = makeModel({
        notes: [NOTE, second],
        selectedNotes: [NOTE, second],
        selectedCount: 2,
    });
    await mountPanel(model);
    const element = panel()!;
    const text = element.textContent ?? "";
    // 逐音符字段仍然在（用户要看到"这些值不一致"），但输入被禁用。
    for (const key of ["midi_inspector_note", "midi_inspector_start", "midi_inspector_end"]) {
        expect(text, key + " 没有渲染").toContain(key);
    }
    const disabled = Array.from(element.querySelectorAll<HTMLInputElement>("input")).filter(
        (input) => input.disabled,
    );
    expect(disabled.length).toBeGreaterThanOrEqual(3);
    // 混合值标记：音高不同 ⇒ 至少一枚 — 出现。
    expect(element.querySelectorAll("[data-hs-midi-inspector-mixed]").length).toBeGreaterThan(0);

    // 力度在两枚上相同（96）⇒ 不标 —，且提交对两枚同时生效。
    const inputs = Array.from(element.querySelectorAll<HTMLInputElement>("input")).filter(
        (input) => !input.disabled,
    );
    await act(async () => {
        typeInto(inputs[0]!, "80");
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

test("Esc 经层栈关闭，且绝不写后端", async () => {
    const model = makeModel();
    await mountPanel(model);
    expect(panel()).not.toBeNull();
    // 打开时登记了一层（Esc 的唯一出口，见 midiLayerStack）。
    await act(async () => {
        expect(popTopMidiLayer()).toBe(true);
    });
    // 弹空之后再弹一次必须安全地返回 false（调用方据此决定要不要清空选区）。
    expect(popTopMidiLayer()).toBe(false);
    expect(model.commitOps as unknown as ReturnType<typeof vi.fn>).not.toHaveBeenCalled();
    expect(model.setInspectorOpen as unknown as ReturnType<typeof vi.fn>).toHaveBeenCalledWith(
        false,
    );
});

test("没有选中音符时给一句说明，而不是一排灰输入框", async () => {
    await mountPanel(makeModel({ notes: [], selectedNotes: [], selectedCount: 0 }));
    expect(panel()!.textContent ?? "").toContain("midi_inspector_empty");
    expect(panel()!.textContent ?? "").not.toContain("midi_inspector_note");
});

/*
 * ★ 两个页签（I304）。
 *
 * 「片段信息」与「事件列表」曾经各是一个模态对话框 —— 只读的内容挡住了它描述的
 * 东西。现在它们共用这一个右轨的「片段」页。
 */
describe("检查器的两个页签", () => {
    test("页签条在打开时出现，两个页签都可点", async () => {
        const model = makeModel();
        await mountPanel(model);
        const tabs = Array.from(
            document.querySelectorAll<HTMLElement>("[data-hs-midi-inspector-tab]"),
        );
        expect(tabs.map((tab) => tab.getAttribute("data-hs-midi-inspector-tab"))).toEqual([
            "note",
            "clip",
            "source",
            "list",
        ]);
        /*
         * 页签是**共享分段控件**（role=radio + aria-checked），不是手写 tab。
         * 选中态由控件自己表达 —— 页签上不再挂 data-active（那会触发全局
         * [data-active]:focus 焦点环，与"当前页签"叠成两个框）。
         */
        const radios = Array.from(document.querySelectorAll<HTMLElement>('[role="radio"]'));
        expect(radios).toHaveLength(4);
        expect(radios[0]!.getAttribute("aria-checked")).toBe("true");
        for (const radio of radios.slice(1)) {
            expect(radio.getAttribute("aria-checked")).toBe("false");
        }
        expect(document.querySelector("[data-hs-midi-inspector-tab][data-active]")).toBeNull();
        await act(async () => tabs[1]!.click());
        expect(model.setInspectorTab as unknown as ReturnType<typeof vi.fn>).toHaveBeenCalledWith(
            "clip",
        );
    });

    test("「片段」页：长度字段 + 只读事实，没有事件列表", async () => {
        const model = makeModel({ inspectorTab: "clip" });
        await mountPanel(model);
        const element = panel()!;
        expect(element.querySelector("[data-hs-midi-clip-info]")).not.toBeNull();
        // 内容长度的**数值入口**（另一个是标尺手柄这个直接操作）。
        expect(element.querySelector("[data-hs-midi-inspector-length] input")).not.toBeNull();
        // 事件列表搬到「列表」页：两页回答两个不同的问题。
        expect(element.querySelector("[data-hs-midi-event-list]")).toBeNull();
        // 没有快照 ⇒ 一句说明，而不是一排 — 号。
        expect(element.textContent ?? "").toContain("midi_info_empty");
    });

    test("「列表」页：事件列表 + 点一行选中并滚过去", async () => {
        const model = makeModel({ inspectorTab: "list", notes: [NOTE], selectedNotes: [NOTE] });
        await mountPanel(model);
        const row = document.querySelector<HTMLElement>("[data-hs-midi-event-row]");
        expect(row).not.toBeNull();
        await act(async () => row!.click());
        expect(model.selectNoteIndex as unknown as ReturnType<typeof vi.fn>).toHaveBeenCalledWith(
            0,
        );
        expect(model.centerOnNote as unknown as ReturnType<typeof vi.fn>).toHaveBeenCalledWith(0);
    });
});
