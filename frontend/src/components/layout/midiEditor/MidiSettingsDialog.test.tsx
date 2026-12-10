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

/*
 * ★ 声音两个开关（I306）：试听关掉时，"编辑时也发声"是**灰的**。
 *
 * 【为什么它是子项】"画的时候要不要响"这个问题在"试听"关着时不存在。做成两个
 * 平级开关，用户就会看到两个都关着的行 —— 而它们其实是一个开关加一个修饰。
 */
test("试听关掉时「编辑时也发声」整行灰掉", async () => {
    const model = makeProps({
        settings: {
            ...DEFAULT_MIDI_EDITOR_SETTINGS,
            auditionEnabled: false,
        } as MidiEditorSettings,
    });
    await mountDialog(model);
    const child = Array.from(document.querySelectorAll<HTMLElement>('[role="switch"]')).find(
        (node) => {
            const label = node.id ? document.querySelector(`label[for="${node.id}"]`) : null;
            return (label?.textContent ?? "") === "midi_settings_audition_while_editing";
        },
    );
    expect(child, "找不到编辑时试听开关").not.toBeNull();
    expect(child!.hasAttribute("disabled") || child!.getAttribute("data-disabled") != null).toBe(
        true,
    );
});

test("编辑时试听开关有入口且立刻 patch", async () => {
    const model = makeProps();
    await mountDialog(model);
    const toggle = Array.from(document.querySelectorAll<HTMLElement>('[role="switch"]')).find(
        (node) => {
            const label = node.id ? document.querySelector(`label[for="${node.id}"]`) : null;
            return (label?.textContent ?? "") === "midi_settings_audition_while_editing";
        },
    );
    expect(toggle, "找不到编辑时试听开关").not.toBeNull();
    await act(async () => {
        toggle!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ auditionWhileEditing: false });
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
 * 通道一节（I305）：**一张三列表**（听 / 看 / 写），而不是两枚 4×4 矩阵。
 *
 * 【为什么合成一张】三列是同一个通道的三个问题；分居两枚矩阵（可见 / 试听）
 * 与音符属性的一个下拉（写入通道）时，用户要回答"这条 take 的通道状态"必须
 * 打开三个地方 —— 而三处的"第 13 个是哪一位"还可能不一致。
 *
 * 【为什么"隐藏 ≠ 静音"的说明还在】合成一张表**不**等于合并语义：两列并排
 * 恰恰让"我看不见它，所以它也听不见"这条错误推论一眼被推翻。
 */
test("通道一节：一张三列表，列头就是听 / 看 / 写", async () => {
    await mountDialog(makeProps());
    const matrix = document.body.querySelector<HTMLElement>("[data-hs-midi-channel-matrix]");
    expect(matrix, "找不到通道矩阵").not.toBeNull();
    for (const column of ["audible", "visible", "write"]) {
        expect(
            matrix!.querySelector('[data-hs-midi-channel-column-head="' + column + '"]'),
            "缺少一列：" + column,
        ).not.toBeNull();
        // 每列 16 格 —— 三列共用同一张通道表。
        expect(
            matrix!.querySelectorAll('[data-hs-midi-channel-column="' + column + '"]'),
        ).toHaveLength(16);
    }
    expect(matrix!.getAttribute("aria-label")).toBe("midi_settings_section_channels");
});

test("可见通道的说明写清「隐藏 ≠ 静音」", async () => {
    await mountDialog(makeProps());
    const text = document.body.textContent ?? "";
    expect(text).toContain("midi_settings_visible_channels_hint");
    expect(text).toContain("midi_settings_audible_channels_hint");
});

test("点「看」列的一格立刻 patch visibleChannels（不碰试听）", async () => {
    const model = makeProps({
        settings: {
            ...DEFAULT_MIDI_EDITOR_SETTINGS,
            visibleChannels: 0xffff,
        } as MidiEditorSettings,
    });
    await mountDialog(model);
    const cell = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-channel-column="visible"]',
    );
    expect(cell, "找不到「看」列").not.toBeNull();
    await act(async () => {
        cell!.click();
    });
    const patch = model.patchSettings as unknown as ReturnType<typeof vi.fn>;
    expect(patch).toHaveBeenCalledWith({ visibleChannels: 0xfffe });
    // 「看」不产生一次试听写：两个袋子各归各的（I305）。
    expect(model.applyPreview as unknown as ReturnType<typeof vi.fn>).not.toHaveBeenCalled();
});

/*
 * 参数编辑器预览（N-01）：**有字段就必须有入口**。
 *
 * 【为什么"显示片段"下拉没了】参数编辑器现在映射工程里的**全部** MIDI 片段，
 * 片段范围不再是一个用户可选项（见 `MidiNotePreviewCanvas`）。留下的两项都不是
 * "片段范围"：跟随开关决定通道掩码要不要跟过来，总开关决定这一层画不画。
 */
test("参数编辑器预览的两项住在「显示」节里，没有作用域下拉", async () => {
    await mountDialog(makeProps());
    const text = document.body.textContent ?? "";
    /*
     * 【为什么不再有自己的节】两个开关都是"画什么"，与「显示」节其余项同义。
     * 为两个开关开一节，等于让"显示"这个语义被拆成两处回答。
     */
    expect(text).not.toContain("midi_settings_section_preview");
    const display = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-settings-section="display"]',
    )!;
    expect(display.textContent ?? "").toContain("midi_settings_preview_follow_channels");
    expect(display.textContent ?? "").toContain("midi_show_notes_in_param_editor");
    // 作用域已经不是一个设置项：任何形如旧下拉的文本都不该出现。
    expect(text).not.toContain("midi_settings_preview_scope");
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

/*
 * ★ G-SETTINGS-SECTIONS：**五节**，每个字段恰好一个入口（I311）。
 *
 * 2026-12-10 从六节收到五节：
 * - 「参数编辑器预览」只剩两个"画什么"的开关，并进「显示」—— 为两个开关开一节，
 *   等于让"显示"这个语义被拆成两处回答；
 * - 音符节里的「默认通道」下拉删掉：写入通道的唯一入口是通道矩阵的「写」列。
 */
test("五节按语义分好，且顺序稳定", async () => {
    await mountDialog(makeProps());
    const sections = Array.from(
        document.body.querySelectorAll<HTMLElement>("[data-hs-midi-settings-section]"),
    ).map((node) => node.getAttribute("data-hs-midi-settings-section"));
    expect(sections).toEqual(["notes", "grid", "display", "channels", "audition"]);
});

test("默认通道只有一个入口（通道矩阵的「写」列）", async () => {
    await mountDialog(makeProps());
    /*
     * 音符节里不再有「默认通道」下拉：同一个字段两个下拉时，用户无法判断
     * "我改的是不是生效的那一个"。矩阵的「写」列是唯一写入口。
     */
    const notes = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-settings-section="notes"]',
    )!;
    expect(notes.textContent ?? "").not.toContain("midi_settings_channel");
    const channels = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-settings-section="channels"]',
    )!;
    expect(channels.querySelectorAll("[data-hs-midi-channel-matrix]").length).toBe(1);
});

test("每节都至少有一个控件，且通道节恰好一张三列表", async () => {
    await mountDialog(makeProps());
    const sections = Array.from(
        document.body.querySelectorAll<HTMLElement>("[data-hs-midi-settings-section]"),
    );
    for (const section of sections) {
        const name = section.getAttribute("data-hs-midi-settings-section");
        const controls = section.querySelectorAll('button, input, [role="switch"], [role="group"]');
        expect(controls.length, name + " 一节里一个控件都没有").toBeGreaterThan(0);
    }
    const channels = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-settings-section="channels"]',
    )!;
    /*
     * **一张**矩阵，不多不少：三列（听 / 看 / 写）在同一个 `role="group"` 里。
     * 第二张矩阵就是"同一个通道状态有两个入口"那条缺陷（I305）。
     */
    expect(channels.querySelectorAll('[role="group"]').length).toBe(1);
    expect(channels.querySelectorAll("[data-hs-midi-channel-matrix]").length).toBe(1);
    // 试听节里没有矩阵 —— 它只回答"响不响、多响、什么音色"。
    const audition = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-settings-section="audition"]',
    )!;
    expect(audition.querySelectorAll('[role="group"]').length).toBe(0);
    for (const key of ["midi_preview_gain", "midi_preview_timbre", "midi_preview_polyphony"]) {
        expect(audition.textContent ?? "", key + " 不在试听节").toContain(key);
    }
});

test("initialSection 会把焦点落到那一节", async () => {
    await act(async () => {
        root.render(
            <Provider store={makeStore()}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiSettingsDialog {...makeProps()} initialSection="audition" />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
    // 焦点延后一帧（Radix 自己的焦点管理会覆盖同步调用）。
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 20));
    });
    const section = document.body.querySelector<HTMLElement>(
        '[data-hs-midi-settings-section="audition"]',
    );
    expect(section).not.toBeNull();
    expect(section!.contains(document.activeElement), "焦点没有落进试听节").toBe(true);
});
