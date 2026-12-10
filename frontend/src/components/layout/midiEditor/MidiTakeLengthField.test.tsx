// @vitest-environment jsdom
/**
 * 内容长度字段：工具条里必须是 **compact 24px**，且写入只走 commitTakeLength。
 *
 * 32px 的字段塞进 32px 的工具条行里没有上下呼吸，会顶到分隔线；而"同一个数
 * 有两个写入口"是这一轮要消灭的重复 —— 字段只调 toolbar.commitTakeLength。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiTakeLengthField } from "./MidiTakeLengthField";
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import type { MidiToolbarModel } from "./midiModelFacades";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const t = (key: keyof typeof enUS) => String(enUS[key]);

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
});

afterEach(() => {
    act(() => root.unmount());
    host.remove();
});

function render(
    args: { value?: number; writable?: boolean; commit?: (next: number) => void } = {},
) {
    const commitTakeLength = args.commit ?? vi.fn();
    const toolbar = {
        t,
        takeLengthSec: args.value ?? 4,
        commitTakeLength,
    } as unknown as MidiToolbarModel;
    const store = configureStore({ reducer: { keybindings: keybindingsReducer } });
    act(() => {
        root.render(
            <Provider store={store}>
                <I18nProvider>
                    <AppThemeProvider>
                        <MidiTakeLengthField toolbar={toolbar} writable={args.writable ?? true} />
                    </AppThemeProvider>
                </I18nProvider>
            </Provider>,
        );
    });
    const input = document.querySelector(
        'input[aria-label="' + t("midi_take_length") + '"]',
    ) as HTMLInputElement;
    return { input, commitTakeLength };
}

function type(input: HTMLInputElement, value: string) {
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    act(() => {
        setter.call(input, value);
        input.dispatchEvent(new Event("input", { bubbles: true }));
    });
}

describe("内容长度字段", () => {
    it("以 compact 密度渲染（24px 档），不是默认 32px", () => {
        const { input } = render();
        const field = input.closest("[data-density]") as HTMLElement;
        expect(field.dataset.density).toBe("compact");
    });

    it("Enter 提交解析后的秒数，走唯一写路径", () => {
        const commit = vi.fn();
        const { input } = render({ value: 4, commit });
        type(input, "7.25");
        act(() => {
            input.dispatchEvent(
                new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }),
            );
        });
        expect(commit).toHaveBeenCalledTimes(1);
        expect(commit.mock.calls[0]![0]).toBeCloseTo(7.25, 6);
    });

    it("只读时字段禁用，且不提交", () => {
        const commit = vi.fn();
        const { input } = render({ writable: false, commit });
        expect(input.disabled).toBe(true);
        type(input, "9");
        act(() => {
            input.dispatchEvent(
                new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }),
            );
        });
        expect(commit).not.toHaveBeenCalled();
    });

    it("上下界来自 MIDI_TAKE_LENGTH：超界值被夹紧后提交", () => {
        const commit = vi.fn();
        const { input } = render({ value: 4, commit });
        type(input, "9999");
        act(() => {
            input.dispatchEvent(
                new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }),
            );
        });
        expect(commit.mock.calls[0]![0]).toBeLessThanOrEqual(MIDI_TAKE_LENGTH.max);
    });
});
