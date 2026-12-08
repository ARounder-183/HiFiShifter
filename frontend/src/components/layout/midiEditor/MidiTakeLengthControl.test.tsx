// @vitest-environment jsdom
/**
 * 内容长度字段（工具条）：**名词 + 值 + 单位**，点击打开编辑器。
 *
 * 【这条钉的是什么】读数是裸数字（`0.050`）时，用户分不清是秒、小节还是毫秒；
 * 编辑器的正文曾经是一整句解释（"原长是这条 take 的内容长度与循环周期；它不改变
 * 片段在时间轴上的长度"）。工具条回答"现在能做什么"，不回答"这个概念的语义"。
 *
 * 【为什么这里不再验编辑器长什么样】编辑器已经搬进 `MidiDialogHost`（它是对话框
 * 联合里的一支，见 `MidiTakeLengthDialog` 自己的测试）。字段只剩"显示 + 打开"，
 * 因此这里验的是"它把**哪两个数**交给了那个唯一的入口"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";

import sessionReducer from "../../../features/session/sessionSlice";
import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { enUS } from "../../../i18n/en-US";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiTakeLengthControl } from "./MidiTakeLengthControl";
import type { MidiToolbarModel } from "./midiModelFacades";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

/** 数字字段读「精细调整修饰键」，它来自键位表 —— 因此要一个真的 store。 */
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

function makeToolbar(overrides: Partial<Record<string, unknown>> = {}): MidiToolbarModel {
    const base = {
        takeLengthSec: 4,
        primaryTimeUnit: "seconds",
        readoutTakeLength: (sec: number) => sec.toFixed(3) + " s",
        readoutDuration: (sec: number) => sec.toFixed(3),
        commitTakeLength: vi.fn(),
        openTakeLengthDialog: vi.fn(),
        t: (key: keyof typeof enUS) => String(enUS[key] ?? key),
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) => {
            let out = String(enUS[key] ?? key);
            for (const [name, value] of Object.entries(vars)) {
                out = out.split("{" + name + "}").join(String(value));
            }
            return out;
        },
        ...overrides,
    };
    return base as unknown as MidiToolbarModel;
}

async function mount(toolbar: MidiToolbarModel, writable = true): Promise<void> {
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiTakeLengthControl
                            toolbar={toolbar}
                            contentEndSec={2}
                            writable={writable}
                        />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
}

function field(): HTMLElement | null {
    return host.querySelector<HTMLElement>("[data-toolbar-control='midiTakeLength']");
}

describe("MidiTakeLengthControl", () => {
    it("读数是**带单位**的，不是裸数字", async () => {
        await mount(makeToolbar({ takeLengthSec: 4 }));
        const text = field()?.textContent ?? "";
        expect(text).toContain("Content length:");
        expect(text).toContain("4.000 s");
        // 裸读数（没有后缀）不得单独出现。
        expect(text).not.toBe("Content length:4.000");
    });

    it("点读数打开编辑器，交出去的是**当前值 + 内容末端**", async () => {
        const toolbar = makeToolbar();
        await mount(toolbar);
        const button = field()?.querySelector("button");
        await act(async () => {
            button!.dispatchEvent(new MouseEvent("click", { bubbles: true }));
        });
        // 两个数都必须来自**屏幕**：草稿是当前长度，"收口到内容"的落点是内容末端。
        expect(toolbar.openTakeLengthDialog).toHaveBeenCalledWith(4, 2);
    });

    it("不可写时按钮不打开编辑器，tooltip 说明原因", async () => {
        const toolbar = makeToolbar();
        await mount(toolbar, false);
        const button = field()?.querySelector("button");
        expect(button?.getAttribute("data-tooltip")).toBe(enUS.midi_fail_take_readonly);
        await act(async () => {
            button!.dispatchEvent(new MouseEvent("click", { bubbles: true }));
        });
        expect(toolbar.openTakeLengthDialog).not.toHaveBeenCalled();
    });
});
