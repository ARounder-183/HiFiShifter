// @vitest-environment jsdom
/**
 * MIDI 设置对话框：**有字段就必须有入口**（D7）。
 *
 * 【为什么值得一条组件测试】`noteLength` / `defaultVelocity` / `defaultChannel` 曾经
 * 只有字段、没有 UI —— 用户画出来的音符一直用着一份他改不了的默认值。这里钉住
 * "五个字段真的渲染"，以及"每次改动立刻 patch（没有确定/取消）"。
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

/** 对话框真正读到的那些 props（不是整个面板模型）。 */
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

test("新音符默认值 / Swing / 跟随时间轴网格 全部有入口", async () => {
    await mountDialog(makeProps());
    const text = document.body.textContent ?? "";
    for (const key of [
        "midi_settings_section_notes",
        "midi_settings_velocity",
        "midi_settings_channel",
        "midi_settings_note_length",
        "midi_settings_swing",
        "midi_settings_swing_percent",
        "midi_settings_follow_grid",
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
    // 数字框的提交走帧合并（一次滚轮手势最多一帧一次），等一帧再断言。
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 40));
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ defaultVelocity: 101 });
});

test("打开「跟随时间轴网格」立刻 patch followArrangeGrid", async () => {
    const model = makeProps();
    await mountDialog(model);
    /*
     * AppSwitchRow 用 <label htmlFor> 关联控件，没有 aria-label：
     * 按"标签文本"找那一个开关，而不是取第一个（第一个是 Swing）。
     */
    const toggle = Array.from(document.querySelectorAll<HTMLElement>('[role="switch"]')).find(
        (node) => {
            const label = node.id ? document.querySelector(`label[for="${node.id}"]`) : null;
            return (label?.textContent ?? "") === "midi_settings_follow_grid";
        },
    );
    expect(toggle, "找不到跟随网格开关").not.toBeNull();
    await act(async () => {
        toggle!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ followArrangeGrid: true });
});

test("绘制试听开关有入口且立刻 patch", async () => {
    const model = makeProps();
    await mountDialog(model);
    const toggle = Array.from(document.querySelectorAll<HTMLElement>('[role="switch"]')).find(
        (node) => {
            const label = node.id ? document.querySelector(`label[for="${node.id}"]`) : null;
            return (label?.textContent ?? "") === "midi_settings_audition_while_drawing";
        },
    );
    expect(toggle, "找不到绘制试听开关").not.toBeNull();
    await act(async () => {
        toggle!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ auditionWhileDrawing: false });
});
/*
 * 免吸附修饰键的说明：**只**在设置对话框里说一次（工具条上没有那句提示了）。
 * 这条测试同时钉住"键名来自绑定"——写死 Shift 的文案在用户改绑之后就是错的。
 */
test("网格与吸附一节解释免吸附修饰键，键名来自绑定", async () => {
    await mountDialog(makeProps());
    const hint = document.body.querySelector<HTMLElement>("[data-hs-midi-snap-modifier-hint]");
    expect(hint, "设置对话框里没有免吸附修饰键说明").not.toBeNull();
    expect(hint!.getAttribute("data-hs-midi-snap-modifier-hint")).toBe("Shift");
    expect(document.body.textContent ?? "").toContain("midi_settings_snap_modifier");
});

test("免吸附键绑定为「无」时不写这句话（没有键可按住）", async () => {
    await mountDialog(makeProps({ snapModifierKeybinding: { key: "__none__" } }));
    expect(document.body.querySelector("[data-hs-midi-snap-modifier-hint]")).toBeNull();
});
/*
 * 通道一节（D-12 / S-08）：可见与试听是**两枚**矩阵，而且可见那一条要写清
 * "隐藏 ≠ 静音"。合成一枚会造出"我看不见它，所以它也听不见"这条错误推论。
 */
test("通道一节：可见与试听两枚矩阵都在，且各有无障碍名", async () => {
    await mountDialog(makeProps());
    const groups = Array.from(document.body.querySelectorAll<HTMLElement>('[role="group"]'));
    const labels = groups.map((node) => node.getAttribute("aria-label") ?? "");
    expect(labels).toContain("midi_settings_visible_channels");
    expect(labels).toContain("midi_settings_audible_channels");
    // 16 位矩阵 = 16 颗按钮，两枚共 32 颗。
    expect(
        groups
            .filter(
                (node) => node.getAttribute("aria-label") === "midi_settings_visible_channels",
            )[0]!
            .querySelectorAll("button").length,
    ).toBe(16);
});

test("可见通道的说明写清「隐藏 ≠ 静音」", async () => {
    await mountDialog(makeProps());
    const text = document.body.textContent ?? "";
    expect(text).toContain("midi_settings_visible_channels_hint");
    expect(text).toContain("midi_settings_audible_channels_hint");
});

test("点可见矩阵里的通道立刻 patch visibleChannels", async () => {
    const model = makeProps({
        settings: {
            ...DEFAULT_MIDI_EDITOR_SETTINGS,
            visibleChannels: 0xffff,
        } as MidiEditorSettings,
    });
    await mountDialog(model);
    const group = Array.from(document.body.querySelectorAll<HTMLElement>('[role="group"]')).find(
        (node) => node.getAttribute("aria-label") === "midi_settings_visible_channels",
    );
    expect(group, "找不到可见通道矩阵").not.toBeNull();
    await act(async () => {
        group!.querySelectorAll("button")[0]!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ visibleChannels: 0xfffe });
});

/*
 * 参数编辑器预览（D-13 / N-01）：**有字段就必须有入口**。
 *
 * 这两项此前只存在于"计划里"：`previewScope` 与 `previewFollowsChannelFilter`
 * 如果只写进设置片而没有 UI，等于永远停在出厂值 —— 正是本文件头注说的那种缺陷。
 */
test("参数编辑器预览一节：作用域下拉与跟随通道开关都在", async () => {
    await mountDialog(makeProps());
    const text = document.body.textContent ?? "";
    expect(text).toContain("midi_settings_section_preview");
    expect(text).toContain("midi_settings_preview_scope");
    expect(text).toContain("midi_settings_preview_follow_channels");
});

test("作用域下拉显示的是设置里的当前值（不是硬编码默认值）", async () => {
    await mountDialog(
        makeProps({
            settings: { ...DEFAULT_MIDI_EDITOR_SETTINGS, previewScope: "track" },
        }),
    );
    // 对话框里不止一个下拉（默认通道、音符长度…）：按"当前值"认出作用域那一个。
    const triggers = Array.from(document.body.querySelectorAll<HTMLElement>('[role="combobox"]'));
    const scoped = triggers.filter((node) =>
        (node.textContent ?? "").includes("midi_settings_preview_scope_"),
    );
    expect(scoped, "找不到作用域下拉").toHaveLength(1);
    expect(scoped[0]!.textContent ?? "").toContain("midi_settings_preview_scope_track");
});

test("关掉「跟随可见通道过滤」立刻 patch previewFollowsChannelFilter", async () => {
    const model = makeProps();
    await mountDialog(model);
    const toggle = Array.from(document.querySelectorAll<HTMLElement>('[role="switch"]')).find(
        (node) => {
            const label = node.id ? document.querySelector(`label[for="${node.id}"]`) : null;
            return (label?.textContent ?? "") === "midi_settings_preview_follow_channels";
        },
    );
    expect(toggle, "找不到跟随通道过滤开关").not.toBeNull();
    await act(async () => {
        toggle!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ previewFollowsChannelFilter: false });
});
