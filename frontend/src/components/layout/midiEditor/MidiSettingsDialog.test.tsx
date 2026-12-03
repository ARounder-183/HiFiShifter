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
        patchSettings: vi.fn(),
        scaleHighlightAlways: false,
        toggleScaleHighlight: vi.fn(),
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
