// @vitest-environment jsdom
/**
 * MIDI 工具条的结构契约：**文本优先**、右上角零文本、控件槽位常挂载。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import sessionReducer from "../../../features/session/sessionSlice";
import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiEditorToolbar } from "./MidiEditorToolbar";
import { MIDI_TOOLBAR_TIERS } from "./midiToolbarSlots";
import type { MidiShellModel, MidiToolbarModel } from "./midiModelFacades";
import { DEFAULT_MIDI_LANES } from "../../../features/midiEditor/lanes";
import { resolveClipConsumption } from "../../../features/timeline/clipConsumption";

type ToolbarHarness = MidiToolbarModel & MidiShellModel;

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

function makeModel(overrides: Partial<Record<string, unknown>> = {}) {
    const openDialog = vi.fn();
    const base = {
        t: (key: keyof typeof enUS) => enUS[key],
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) => {
            const template = String(enUS[key]);
            return template.replace(/\{(\w+)\}/g, (_match, name: string) =>
                String(vars[name] ?? ""),
            );
        },
        runCommand: vi.fn(),
        dialogs: { current: { kind: "none" }, open: openDialog, patch: vi.fn(), close: vi.fn() },
        openDialog,
        grid: "1/16",
        snapEnabled: true,
        phase: "ready",
        isMidiTarget: true,
        itemTarget: {
            kind: "take" as const,
            clipId: "clip",
            takeId: null,
            trackId: "track",
            startSec: 0,
            consumption: resolveClipConsumption({
                startSec: 0,
                lengthSec: 8,
                sourceStartSec: 0,
                sourceEndSec: 8,
                playbackRate: 1,
                reversed: false,
                loopEnabled: false,
                loopPeriodSec: null,
            }),
            role: "midi_take" as const,
            writable: true,
        },
        clip: null,
        canImportMidiAsClip: () => true,
        patchMidiSettings: vi.fn(),
        laneSpecs: DEFAULT_MIDI_LANES,
        laneVisible: true,
        setLaneVisible: vi.fn(),
        toggleChannelFilter: vi.fn(),
        addLane: vi.fn(),
        removeLane: vi.fn(),
        setLaneSource: vi.fn(),
        setLaneChannel: vi.fn(),
        setLaneHeight: vi.fn(),
        laneReadonlyFor: () => false,
        laneReadonlyReasonFor: () => null,
        expressionEditChannelFor: () => 0,
        canWrite: true,
        takeReadonly: false,
        errorDetail: "",
        busy: false,
        error: "",
        notice: "",
        snapshot: { role: "midi_take" },
        preview: {
            enabled: true,
            gainDb: -12,
            timbre: "soft_sine",
            polyphony: 32,
            channels: 0xffff,
        },
        patchPreview: vi.fn(),
        isPlaying: false,
        locateClipStart: vi.fn(),
        selectedCount: 0,
        selectedNotes: [] as unknown[],
        notes: [] as unknown[],
        takeLengthSec: 8,
        commitTakeLength: vi.fn(),
        noteCount: 8,
        readoutPosition: (sec: number) => sec.toFixed(2) + "s",
        readoutDuration: (sec: number) => sec.toFixed(2) + "s",
        readoutTakeLength: (sec: number) => sec.toFixed(2) + " s",
        primaryTimeUnit: "seconds" as const,
        noteClipboard: [] as unknown[],
        followArrangeGrid: false,
        midiSettings: { defaultChannel: 0, noteLength: "1/16", visibleChannels: 0xffff },
        snapModifierKeybinding: { key: "shift" },
        pitchSourceMenuEntries: [],
        isDark: false,
        expressionRoundTrip: true,
    };
    return { ...base, ...overrides } as unknown as ToolbarHarness;
}

const store = configureStore({
    reducer: { session: sessionReducer, keybindings: keybindingsReducer },
});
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

async function mount(model: ToolbarHarness) {
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiEditorToolbar
                            toolbar={model}
                            shell={model}
                            onCreateClip={() => undefined}
                        />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
}

function byControl(control: string): HTMLElement | null {
    return host.querySelector<HTMLElement>('[data-toolbar-control="' + control + '"]');
}

test("网格 / 默认长度 / 内容长度都有可见名词（选择器必须能被直接读出来）", async () => {
    await mount(makeModel());
    const text = host.textContent ?? "";
    expect(text).toContain(enUS.midi_toolbar_grid + ":");
    expect(text).toContain(enUS.midi_settings_note_length + ":");
    expect(text).toContain(enUS.midi_take_length + ":");
    expect(byControl("midiGrid")?.querySelector(".hs-type-muted")?.textContent).toContain(
        enUS.midi_toolbar_grid,
    );
    expect(byControl("midiNoteLength")?.querySelector(".hs-type-muted")?.textContent).toContain(
        enUS.midi_settings_note_length,
    );
    // 读屏仍然要拿到完整名词。
    expect(byControl("midiGrid")?.querySelector("[aria-label]")).not.toBeNull();
    expect(byControl("midiNoteLength")?.querySelector("[aria-label]")).not.toBeNull();
});

test("内容长度字段是一个可直接编辑的数值输入（不是打开对话框的按钮）", async () => {
    const commitTakeLength = vi.fn(async () => true);
    await mount(makeModel({ takeLengthSec: 12.5, commitTakeLength }));
    const field = byControl("midiTakeLength");
    expect(field).not.toBeNull();
    // 名词 + **单位**并排（值是输入框里的内容，不是文本节点）。
    expect(field!.textContent ?? "").toContain(enUS.midi_take_length);
    expect(field!.textContent ?? "").toContain(enUS.midi_take_length_unit_suffix);
    /*
     * 【为什么钉这个形状】它曾经是一个"读数按钮"，点开一个模态对话框 —— 同一个数
     * 抄两遍，而对话框不提供任何新信息。DAW 的数值字段是就地可编辑的。
     */
    const input = field!.querySelector("input");
    expect(input, "内容长度不是输入框").not.toBeNull();
    expect(Number(input!.value)).toBeCloseTo(12.5, 6);
    // 唯一写路径：字段不拼补丁，走 commitTakeLength。
    expect(field!.textContent ?? "").not.toContain("…");
});

test("右上角没有任何文本 / 读数 / 状态片", async () => {
    await mount(makeModel({ error: "boom" }));
    expect(host.querySelector("[data-hs-midi-selection-readout]")).toBeNull();
    expect(host.querySelector("[data-hs-midi-status-line]")).toBeNull();
    expect(host.querySelector(".app-status-chip")).toBeNull();
    // 工具条右端不再渲染任何 span。
    const row = host.firstElementChild as HTMLElement;
    expect(row.lastElementChild?.tagName ?? "").not.toBe("SPAN");
});

test("图标按钮与项目其余工具条同一套：按钮内没有可见文字", async () => {
    await mount(makeModel());
    for (const control of [
        "midiSnap",
        "midiLane",
        "midiPitchSource",
        "midiPreview",
        "midiChannelFilter",
        "midiSettings",
    ]) {
        const button =
            byControl(control)?.querySelector<HTMLElement>("button") ?? byControl(control);
        expect(button, control + " 不是按钮").not.toBeNull();
        expect(
            button?.classList.contains("app-icon-button"),
            control + " 不是项目标准图标按钮",
        ).toBe(true);
        expect((button?.textContent ?? "").trim(), control + " 仍有可见文字").toBe("");
        expect(button?.getAttribute("aria-label") ?? "", control + " 缺少 aria-label").not.toBe("");
    }
});

/*
 * ★ 传输是**全局的**（I306）：这个面板只留「定位片段头」。
 *
 * 播放 / 停止曾经在这里也有一份 —— 而全局工具条每一块面板上都有完整传输组，
 * 参数编辑器工具条一枚都没有。同一个应用里两个编辑器两种结构，用户会先怀疑
 * "这个面板坏了"。定位是这个面板**自己的**动作（滚到 take 的窗口起点），
 * 因此它留下。
 */
test("传输只留定位：没有播放 / 停止", async () => {
    await mount(makeModel());
    expect(
        host.querySelector('button[aria-label="' + enUS.midi_transport_locate + '"]'),
    ).not.toBeNull();
    // 播放 / 停止的按钮与它们的文案一起消失（文案本身也已从词典里删除）。
    expect(host.querySelector('[aria-label*="playback"]')).toBeNull();
    expect(host.textContent ?? "").not.toContain("Play");
    expect(host.textContent ?? "").not.toContain("Stop");
});

test("工具条里没有面板名：窗口身份由 dock 标签回答", async () => {
    await mount(makeModel());
    /*
     * 面板名是"我现在在哪个编辑器里"的重复提示：dock 标签已经回答了同一个问题，
     * 而它又是横向不足时第一个让位的槽位 —— 一个永远先消失的标题不值得存在。
     */
    expect(host.textContent ?? "").not.toContain(enUS.panel_midi_editor);
});

test("内容长度有独立档位：比默认长度更晚让位", async () => {
    await mount(makeModel());
    const slot = byControl("midiTakeLength")?.closest<HTMLElement>("[data-hide-at]");
    expect(slot?.dataset.hideAt).toBe(String(MIDI_TOOLBAR_TIERS.takeLength));
    expect(MIDI_TOOLBAR_TIERS.takeLength).toBeGreaterThan(MIDI_TOOLBAR_TIERS.noteLength);
});

test("默认长度与网格不在同一档：它紧随网格让位", async () => {
    await mount(makeModel());
    const slot = byControl("midiNoteLength")?.closest<HTMLElement>("[data-hide-at]");
    expect(slot?.dataset.hideAt).toBe(String(MIDI_TOOLBAR_TIERS.noteLength));
    expect(MIDI_TOOLBAR_TIERS.noteLength).toBeGreaterThan(MIDI_TOOLBAR_TIERS.grid);
});

test("试听关闭时图标按钮的 aria-label 说关，aria-pressed 为 false", async () => {
    await mount(makeModel({ preview: { ...makeModel().preview, enabled: false } }));
    const button =
        byControl("midiPreview")?.querySelector<HTMLElement>("button") ?? byControl("midiPreview");
    expect(button?.getAttribute("aria-label")).toContain(enUS.midi_preview_off);
    expect(button?.getAttribute("aria-pressed")).toBe("false");
});

test("没有 MIDI 片段时新建入口可用；宿主不支持时禁用", async () => {
    await mount(makeModel({ isMidiTarget: false }));
    const create = byControl("midiNewClip") as HTMLButtonElement | null;
    expect(create).not.toBeNull();
    expect(create!.disabled).toBe(false);
});

test("宿主不提供 MIDI item 时新建按钮禁用，原因进 aria-label", async () => {
    await mount(makeModel({ isMidiTarget: false, canImportMidiAsClip: () => false }));
    const create = byControl("midiNewClip") as HTMLButtonElement | null;
    expect(create).not.toBeNull();
    expect(create!.disabled).toBe(true);
    expect(create!.getAttribute("aria-label") ?? "").toContain(enUS.midi_editor_requires_midi_item);
});

test("工具条没有自动滚屏按钮（全局视图行为只有一个入口）", async () => {
    await mount(makeModel());
    expect(host.querySelector('[data-toolbar-control="autoScroll"]')).toBeNull();
});
