// @vitest-environment jsdom
/**
 * MIDI settings: five tabs, one section panel at a time, every field reachable.
 *
 * The old tests walked one tall scrolling column. They now first click the tab
 * that owns a field; that is the point of the redesign (no more scroll-to-find).
 */
import { combineReducers, configureStore } from "@reduxjs/toolkit";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import interactionReducer from "../../../features/session/interactionSlice";
import sessionReducer from "../../../features/session/sessionSlice";
import { DEFAULT_MIDI_EDITOR_SETTINGS } from "../../../features/midiEditor/settings";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiSettingsDialog } from "./MidiSettingsDialog";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

function makeProps(overrides: Partial<Record<string, unknown>> = {}) {
    return {
        t: (key: string) => key,
        tVars: (key: string, vars: Record<string, string | number>) => key + JSON.stringify(vars),
        snapModifierKeybinding: { key: "shift", modifierOnly: true, shift: true },
        settings: { ...DEFAULT_MIDI_EDITOR_SETTINGS } as MidiEditorSettings,
        preview: {
            enabled: true,
            gainDb: -12,
            timbre: "soft_sine" as const,
            polyphony: 32,
            channels: 0xffff,
        },
        applyPreview: vi.fn(),
        channelTheme: "dark" as const,
        patchSettings: vi.fn(),
        scaleHighlightAlways: false,
        toggleScaleHighlight: vi.fn(),
        showMidiLayer: false,
        onToggleMidiLayer: vi.fn(),
        onClose: vi.fn(),
        ...overrides,
    };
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

async function mountDialog(props: ReturnType<typeof makeProps>) {
    await act(async () => {
        root.render(
            <Provider store={makeStore()}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiSettingsDialog {...props} />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
}

async function selectTab(name: string) {
    const tab = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-settings-tab="' + name + '"]',
    );
    expect(tab, "找不到 tab：" + name).not.toBeNull();
    await act(async () => {
        tab!.click();
    });
}

function section(name: string): HTMLElement {
    const node = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-settings-section="' + name + '"]',
    );
    expect(node, "找不到节：" + name).not.toBeNull();
    return node!;
}

function switchByLabel(labelText: string): HTMLElement | null {
    return (
        Array.from(document.querySelectorAll<HTMLElement>('[role="switch"]')).find((node) => {
            const label = node.id ? document.querySelector('label[for="' + node.id + '"]') : null;
            return (label?.textContent ?? "") === labelText;
        }) ?? null
    );
}

test("五个 tab 按固定顺序出现，初始只渲染 notes 一节", async () => {
    await mountDialog(makeProps());
    const tabs = Array.from(document.querySelectorAll<HTMLElement>("[data-hs-midi-settings-tab]"));
    expect(tabs.map((tab) => tab.getAttribute("data-hs-midi-settings-tab"))).toEqual([
        "notes",
        "grid",
        "display",
        "channels",
        "sound",
    ]);
    expect(tabs.every((tab) => tab.getAttribute("role") === "tab")).toBe(true);
    expect(
        tabs
            .find((tab) => tab.getAttribute("aria-selected") === "true")
            ?.getAttribute("data-hs-midi-settings-tab"),
    ).toBe("notes");
    expect(document.body.querySelectorAll("[data-hs-midi-settings-section]")).toHaveLength(1);
    expect(section("notes").textContent ?? "").toContain("midi_settings_section_notes");
});

test("点每个 tab 后只出现该节的 panel", async () => {
    await mountDialog(makeProps());
    for (const name of ["notes", "grid", "display", "channels", "sound"]) {
        await selectTab(name);
        const sections = Array.from(
            document.body.querySelectorAll<HTMLElement>("[data-hs-midi-settings-section]"),
        );
        expect(sections).toHaveLength(1);
        expect(sections[0]!.getAttribute("data-hs-midi-settings-section")).toBe(name);
        expect(
            document.body
                .querySelector<HTMLElement>('[role="tab"][aria-selected="true"]')
                ?.getAttribute("data-hs-midi-settings-tab"),
        ).toBe(name);
    }
});

test("keyboard moves the vertical tablist and activates the next tab", async () => {
    await mountDialog(makeProps());
    const notes = document.body.querySelector<HTMLElement>('[data-hs-midi-settings-tab="notes"]')!;
    await act(async () => {
        notes.focus();
        notes.dispatchEvent(
            new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true, cancelable: true }),
        );
    });
    expect(
        document.body
            .querySelector<HTMLElement>('[role="tab"][aria-selected="true"]')
            ?.getAttribute("data-hs-midi-settings-tab"),
    ).toBe("grid");
    expect(section("grid")).not.toBeNull();
});

test("新音符默认值全部有入口", async () => {
    await mountDialog(makeProps());
    const notes = section("notes");
    const text = notes.textContent ?? "";
    for (const key of [
        "midi_settings_velocity",
        "midi_settings_note_length",
        "midi_color_mode",
        "midi_settings_note_labels",
    ]) {
        expect(text, key + " 没有渲染").toContain(key);
    }
});

test("改默认力度立刻 patch（没有确定 / 取消）", async () => {
    const model = makeProps();
    await mountDialog(model);
    const input = Array.from(document.querySelectorAll<HTMLInputElement>("input")).find(
        (node) => node.value === "100",
    );
    expect(input, "找不到默认力度输入").not.toBeNull();
    await act(async () => {
        input!.focus();
        input!.dispatchEvent(
            new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true, cancelable: true }),
        );
    });
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 40));
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ defaultVelocity: 101 });
});

test("网格与吸附一节包含跟随网格、四个目标、Swing 与免吸附说明", async () => {
    await mountDialog(makeProps());
    await selectTab("grid");
    const text = section("grid").textContent ?? "";
    for (const key of [
        "midi_settings_follow_grid",
        "midi_snap_target_grid",
        "midi_snap_target_content_end",
        "midi_snap_target_playhead",
        "midi_snap_target_note",
        "midi_settings_swing",
        "midi_settings_swing_percent",
        "midi_settings_snap_modifier",
    ]) {
        expect(text, key + " 不在网格节").toContain(key);
    }
    expect(
        document.body
            .querySelector("[data-hs-midi-snap-modifier-hint]")
            ?.getAttribute("data-hs-midi-snap-modifier-hint"),
    ).toBe("Shift");
});

test("打开「跟随时间轴网格」立刻 patch followArrangeGrid", async () => {
    const model = makeProps();
    await mountDialog(model);
    await selectTab("grid");
    const toggle = switchByLabel("midi_settings_follow_grid");
    expect(toggle, "找不到跟随网格开关").not.toBeNull();
    await act(async () => {
        toggle!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ followArrangeGrid: true });
});

test("试听关掉时「编辑时也发声」整行灰掉", async () => {
    const model = makeProps({
        settings: {
            ...DEFAULT_MIDI_EDITOR_SETTINGS,
            auditionEnabled: false,
        } as MidiEditorSettings,
    });
    await mountDialog(model);
    await selectTab("sound");
    const child = switchByLabel("midi_settings_audition_while_editing");
    expect(child, "找不到编辑时试听开关").not.toBeNull();
    expect(child!.hasAttribute("disabled") || child!.getAttribute("data-disabled") != null).toBe(
        true,
    );
});

test("编辑时试听开关有入口且立刻 patch", async () => {
    const model = makeProps();
    await mountDialog(model);
    await selectTab("sound");
    const toggle = switchByLabel("midi_settings_audition_while_editing");
    expect(toggle, "找不到编辑时试听开关").not.toBeNull();
    await act(async () => {
        toggle!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ auditionWhileEditing: false });
});

test("免吸附键绑定为「无」时不写这句话", async () => {
    await mountDialog(makeProps({ snapModifierKeybinding: { key: "__none__" } }));
    await selectTab("grid");
    expect(document.body.querySelector("[data-hs-midi-snap-modifier-hint]")).toBeNull();
});

test("通道节是一张真表格：三列、16 行、写列一个 radiogroup", async () => {
    await mountDialog(makeProps());
    await selectTab("channels");
    const channels = section("channels");
    const matrix = channels.querySelector<HTMLElement>("[data-hs-midi-channel-matrix]");
    expect(matrix, "找不到通道矩阵").not.toBeNull();
    expect(matrix!.tagName).toBe("TABLE");
    expect(matrix!.getAttribute("aria-label")).toBe("midi_settings_section_channels");
    for (const column of ["audible", "visible", "write"]) {
        expect(
            matrix!.querySelector('[data-hs-midi-channel-column-head="' + column + '"]'),
            "缺少一列：" + column,
        ).not.toBeNull();
        expect(
            matrix!.querySelectorAll('[data-hs-midi-channel-column="' + column + '"]'),
        ).toHaveLength(16);
    }
    expect(matrix!.querySelectorAll("[data-hs-midi-channel-column-head]")).toHaveLength(3);
    expect(matrix!.querySelectorAll("[data-hs-midi-channel-row]")).toHaveLength(16);
    const radioGroup = matrix!.querySelector<HTMLElement>('[role="radiogroup"]');
    expect(radioGroup, "写列缺少 radiogroup").not.toBeNull();
    expect(radioGroup!.querySelectorAll('[role="radio"]')).toHaveLength(16);
    expect(matrix!.querySelector('[data-hs-midi-channel-all="write"]')).toBeNull();
    expect(matrix!.querySelector('[data-hs-midi-channel-all="audible"]')?.textContent).toContain(
        "midi_channel_select_all",
    );
});

test("通道节的说明写在表前，摘要保留", async () => {
    await mountDialog(makeProps());
    await selectTab("channels");
    const channels = section("channels");
    const text = channels.textContent ?? "";
    expect(text).toContain("midi_settings_visible_channels_hint");
    expect(channels.textContent).toContain("midi_settings_channel_summary");
});

test("点「可见」列的一格立刻 patch visibleChannels（不碰试听）", async () => {
    const model = makeProps({
        settings: {
            ...DEFAULT_MIDI_EDITOR_SETTINGS,
            visibleChannels: 0xffff,
        } as MidiEditorSettings,
    });
    await mountDialog(model);
    await selectTab("channels");
    const cell = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-channel-column="visible"]',
    );
    expect(cell, "找不到「可见」列").not.toBeNull();
    await act(async () => {
        cell!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ visibleChannels: 0xfffe });
    expect(model.applyPreview as unknown as ReturnType<typeof vi.fn>).not.toHaveBeenCalled();
});

test("显示节包含卷帘与参数编辑器两个小标题和相应开关", async () => {
    await mountDialog(makeProps());
    await selectTab("display");
    const display = section("display");
    const text = display.textContent ?? "";
    for (const key of [
        "midi_settings_display_roll",
        "midi_settings_display_param_editor",
        "midi_settings_preview_follow_channels",
        "midi_show_notes_in_param_editor",
    ]) {
        expect(text, key + " 不在显示节").toContain(key);
    }
    expect(text).not.toContain("midi_settings_section_preview");
    expect(text).not.toContain("midi_settings_preview_scope");
});

test("关掉「跟随可见通道过滤」立刻 patch previewFollowsChannelFilter", async () => {
    const model = makeProps();
    await mountDialog(model);
    await selectTab("display");
    const toggle = switchByLabel("midi_settings_preview_follow_channels");
    expect(toggle, "找不到跟随通道过滤开关").not.toBeNull();
    await act(async () => {
        toggle!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ previewFollowsChannelFilter: false });
});

test("默认通道只有一个入口（通道矩阵的「写」列）", async () => {
    await mountDialog(makeProps());
    expect(section("notes").textContent ?? "").not.toContain("midi_settings_channel");
    await selectTab("channels");
    expect(section("channels").querySelectorAll("[data-hs-midi-channel-matrix]").length).toBe(1);
    expect(section("channels").textContent ?? "").toContain("midi_settings_channel");
});

test("每一节都至少有一个控件，通道节恰好一张三列表", async () => {
    await mountDialog(makeProps());
    for (const name of ["notes", "grid", "display", "channels", "sound"]) {
        await selectTab(name);
        const current = section(name);
        const controls = current.querySelectorAll('button, input, [role="switch"], [role="group"]');
        expect(controls.length, name + " 一节里一个控件都没有").toBeGreaterThan(0);
        if (name === "channels") {
            expect(current.querySelectorAll("[data-hs-midi-channel-matrix]").length).toBe(1);
        }
        if (name === "sound") {
            for (const key of [
                "midi_monitor_gain",
                "midi_monitor_timbre",
                "midi_monitor_polyphony",
            ]) {
                expect(current.textContent ?? "", key + " 不在试听节").toContain(key);
            }
        }
    }
});

test("initialSection 直接选中 sound 并把焦点落到 tabpanel", async () => {
    await act(async () => {
        root.render(
            <Provider store={makeStore()}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiSettingsDialog {...makeProps()} initialSection="sound" />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(
        document.body
            .querySelector<HTMLElement>('[data-hs-midi-settings-tab="sound"]')
            ?.getAttribute("aria-selected"),
    ).toBe("true");
    const panel = document.body.querySelector<HTMLElement>('[role="tabpanel"]');
    expect(panel).not.toBeNull();
    expect(panel!.contains(document.activeElement), "焦点没有落进 tabpanel").toBe(true);
    expect(section("sound")).not.toBeNull();
});

test("每个 tab 都有 aria-controls 与一个 visible tabpanel", async () => {
    await mountDialog(makeProps());
    const panel = document.body.querySelector<HTMLElement>('[role="tabpanel"]')!;
    for (const tab of Array.from(document.querySelectorAll<HTMLElement>('[role="tab"]'))) {
        expect(tab.getAttribute("aria-controls")).toBe(panel.id);
    }
});

test("没有 MIDI 快照时，监听列禁用并说明原因（可见 / 写入列不受影响）", async () => {
    await mountDialog(makeProps({ preview: null }));
    await selectTab("channels");
    const channels = section("channels");
    expect(channels.textContent).toContain("midi_settings_audible_unavailable");
    const audible = channels.querySelector<HTMLButtonElement>(
        '[data-hs-midi-channel-column="audible"]',
    );
    expect(audible?.disabled).toBe(true);
    const audibleAll = channels.querySelector<HTMLButtonElement>(
        '[data-hs-midi-channel-all="audible"]',
    );
    expect(audibleAll?.disabled).toBe(true);
    const visible = channels.querySelector<HTMLButtonElement>(
        '[data-hs-midi-channel-column="visible"]',
    );
    expect(visible?.disabled).toBe(false);
});
