// @vitest-environment jsdom
/**
 * 内容长度编辑器：**对话框挂载点里的一支**，不是工具条字段的私有弹层。
 *
 * 【为什么它必须搬家】它此前是 `MidiTakeLengthControl` 里内联渲染的一个
 * `AppDialog` —— 绕过了 `MidiDialogHost` 这个"唯一挂载点"，于是两件事同时
 * 不成立：① 它不登记 `midiLayerStack`，Esc 关不掉它却会清空选区；② "同一时刻
 * 至多一个对话框"从结构上不再成立（字段里的这一个与联合里的十一个互不知道）。
 *
 * 【它验的三件事】预填的是**屏幕上那个数**（不是上次的草稿）；「收口到内容」写的是
 * 内容末端；取消什么都不写。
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
import { MidiTakeLengthDialog } from "./MidiTakeLengthDialog";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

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

const t = (key: keyof typeof enUS) => String(enUS[key] ?? key);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) => {
    let out = String(enUS[key] ?? key);
    for (const [name, value] of Object.entries(vars)) {
        out = out.split("{" + name + "}").join(String(value));
    }
    return out;
};
const readout = (sec: number) => sec.toFixed(3) + " s";

async function mount(
    draftSec: number,
    contentEndSec: number,
    overrides: Partial<Parameters<typeof MidiTakeLengthDialog>[0]> = {},
) {
    const patch = vi.fn();
    const commit = vi.fn();
    const onClose = vi.fn();
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiTakeLengthDialog
                            dialog={{ kind: "takeLength", draftSec, contentEndSec }}
                            patch={patch}
                            commit={commit}
                            currentSec={draftSec}
                            readout={readout}
                            primaryTimeUnit="seconds"
                            onClose={onClose}
                            t={t}
                            tVars={tVars}
                            {...overrides}
                        />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
    return { patch, commit, onClose };
}

function buttonNamed(label: string): HTMLButtonElement {
    const found = Array.from(document.querySelectorAll("button")).find(
        (node) => (node.textContent ?? "").trim() === label,
    );
    expect(found, "找不到按钮：" + label).toBeDefined();
    return found as HTMLButtonElement;
}

describe("MidiTakeLengthDialog", () => {
    it("预填的是传进来的草稿（不是上一次的记忆）", async () => {
        await mount(6.5, 8);
        const input = document.querySelector<HTMLInputElement>("input");
        expect(input).not.toBeNull();
        expect(Number(input!.value)).toBeCloseTo(6.5);
    });

    it("「确定」写的是草稿值", async () => {
        const { commit, onClose } = await mount(6.5, 8);
        await act(async () => {
            buttonNamed(String(enUS.ok)).click();
        });
        expect(commit).toHaveBeenCalledWith(6.5);
        expect(onClose).toHaveBeenCalled();
    });

    it("「收口到内容」写的是内容末端", async () => {
        const { commit } = await mount(6.5, 8);
        await act(async () => {
            buttonNamed(String(enUS.midi_take_length_to_content)).click();
        });
        expect(commit).toHaveBeenCalledWith(8);
    });

    it("已经在内容末端时「收口到内容」不可点（不是空操作）", async () => {
        await mount(8, 8);
        expect(buttonNamed(String(enUS.midi_take_length_to_content)).disabled).toBe(true);
    });

    it("取消什么都不写", async () => {
        const { commit, onClose } = await mount(6.5, 8);
        await act(async () => {
            buttonNamed(String(enUS.cancel)).click();
        });
        expect(commit).not.toHaveBeenCalled();
        expect(onClose).toHaveBeenCalled();
    });
});
