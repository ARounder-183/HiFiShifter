// @vitest-environment jsdom
/**
 * 工具条的**交互协议**（用户报告的第 6 条与第 7 条的同族缺陷）。
 *
 * 一条判据：**左键 = 立刻做那件事；右键 = 在这枚按钮下方展开它的完整设置。**
 * `menuCaret` 只在"确实有右键菜单"时出现，左键绝不打开菜单 —— 除非这个控件
 * 本身就是选择器（"源"与"网格"是下拉）。
 *
 * 为什么只能用组件测试钉：这些按钮都"能打开一个菜单"，源代码里看起来一模一样。
 * 区别只在"按下哪个键之后发生了什么"。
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
import type { MidiShellModel, MidiToolbarModel } from "./midiModelFacades";
import { DEFAULT_MIDI_LANES } from "../../../features/midiEditor/lanes";

/** 工具条读到的两个窗口（外壳状态片 + 控件）。 */
type ToolbarHarness = MidiToolbarModel & MidiShellModel;

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

function makeModel(overrides: Partial<Record<string, unknown>> = {}) {
    /*
     * `openDialog` 与 `dialogs.open` 是**同一个函数**：模型里前者就是后者的
     * 稳定别名（见 `midiModelFacades`）。测试断言其一即可，两者必须一致 ——
     * 否则"右键开了设置"这条断言会在换了入口之后静默失效。
     */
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
            lengthSec: 8,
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
        selectedCount: 0,
        selectedNotes: [] as unknown[],
        notes: [] as unknown[],
        takeLengthSec: 8,
        commitTakeLength: vi.fn(),
        noteCount: 0,
        readoutPosition: (sec: number) => sec.toFixed(2) + "s",
        readoutDuration: (sec: number) => sec.toFixed(2) + "s",
        readoutTakeLength: (sec: number) => sec.toFixed(2) + " s",
        primaryTimeUnit: "seconds" as const,
        noteClipboard: [] as unknown[],

        dialogs: { current: { kind: "none" }, open: openDialog, patch: vi.fn(), close: vi.fn() },
        openDialog,
        isPlaying: false,
        locateClipStart: vi.fn(),
        midiSettings: { defaultChannel: 0, noteLength: "1/16", visibleChannels: 0xffff },
        snapModifierKeybinding: { key: "shift" },
        pitchSourceMenuEntries: [],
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
    vi.restoreAllMocks();
});

async function mount(model: ToolbarHarness) {
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiEditorToolbar toolbar={model} shell={model} />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
}

function control(name: string): HTMLButtonElement {
    const element = host.querySelector<HTMLButtonElement>('[data-toolbar-control="' + name + '"]');
    if (!element) throw new Error("missing control: " + name);
    return element;
}

function openMenu(): HTMLElement | null {
    return document.body.querySelector<HTMLElement>('[data-hs-context-menu="1"]');
}

async function rightClick(element: HTMLElement) {
    await act(async () => {
        element.dispatchEvent(new MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
    });
}

test("控制器行：左键翻转显隐，**不**打开菜单", async () => {
    const model = makeModel({ laneVisible: true });
    await mount(model);
    const button = control("midiLane");
    expect(button.getAttribute("aria-pressed")).toBe("true");
    await act(async () => {
        button.click();
    });
    expect(model.setLaneVisible).toHaveBeenCalledWith(false);
    expect(openMenu()).toBeNull();
});

test("行栈：右键打开菜单，且菜单里没有「隐藏」单选组", async () => {
    await mount(makeModel());
    await rightClick(control("midiLane"));
    const menu = openMenu();
    expect(menu).not.toBeNull();
    // 菜单是"显隐 + 添加 + 删除"三组；添加子菜单里才有具体的源。
    expect(menu!.textContent ?? "").toContain(enUS.midi_lane_add);
    expect(menu!.textContent ?? "").toContain(enUS.midi_lane_remove);
    // 「隐藏」不是一条 lane：菜单里不该出现任何"隐藏"项（显隐归按钮左键）。
    expect((menu!.textContent ?? "").toLowerCase()).not.toContain("hidden");
});

test("控制器行 tooltip：功能名 + 当前 lane；隐藏时不追加状态词", async () => {
    await mount(makeModel({ laneVisible: true }));
    expect(control("midiLane").getAttribute("aria-label")).toBe(
        enUS.midi_lane_tooltip.replace("{lane}", enUS.midi_velocity_lane),
    );
    await act(async () => root.unmount());
    root = createRoot(host);
    await mount(makeModel({ laneVisible: false }));
    expect(control("midiLane").getAttribute("aria-label")).toBe(
        enUS.midi_lane_tooltip.replace("{lane}", enUS.midi_velocity_lane),
    );
});

test("设置：左键开对话框、右键开它自己的菜单", async () => {
    const model = makeModel();
    await mount(model);
    await act(async () => {
        control("midiSettings").click();
    });
    expect(model.dialogs.open).toHaveBeenCalledWith("settings");
    expect(openMenu()).toBeNull();
    await rightClick(control("midiSettings"));
    const menu = openMenu();
    expect(menu).not.toBeNull();
    expect(menu!.textContent ?? "").toContain(enUS.midi_settings_reset);
});

test("通道过滤：左键切换全部 ↔ 上次掩码，右键打开**三列**矩阵", async () => {
    const model = makeModel();
    await mount(model);
    await act(async () => {
        control("midiChannelFilter").click();
    });
    expect(model.toggleChannelFilter).toHaveBeenCalledTimes(1);
    expect(openMenu()).toBeNull();
    await rightClick(control("midiChannelFilter"));
    const menu = openMenu();
    expect(menu).not.toBeNull();
    /*
     * 三列（听 / 看 / 写）是**三个子菜单**：16 × 3 的网格放进菜单会撑到半屏。
     * 判据是"三列的列头都在" —— 它们来自同一个 `MidiChannelState`（I305）。
     */
    const text = menu!.textContent ?? "";
    for (const label of [
        enUS.midi_channel_filter,
        enUS.midi_settings_visible_channels,
        enUS.midi_settings_channel,
    ]) {
        expect(text, "缺少一列：" + label).toContain(label);
    }
});

test("试听：左键开关；右键**贴按钮**落到设置的试听节（不走 runCommand）", async () => {
    const model = makeModel();
    await mount(model);
    await act(async () => {
        control("midiPreview").click();
    });
    expect(model.patchPreview).toHaveBeenCalledTimes(1);
    await rightClick(control("midiPreview"));
    expect(model.runCommand).not.toHaveBeenCalledWith("previewSettings");
    expect(model.dialogs.open).toHaveBeenCalledTimes(1);
    /*
     * ★ 一个试听表面（I307）：右键打开的是**设置对话框的试听节**，不是第二个对话框。
     * 节名是载荷的一部分 —— 于是"打开之后滚到哪"与"打开的是哪个表面"是同一个事实。
     */
    expect(model.dialogs.open).toHaveBeenCalledWith("settings", { section: "audition" });
});
