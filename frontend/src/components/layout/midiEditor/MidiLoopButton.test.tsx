// @vitest-environment jsdom
/**
 * 循环开关：激活态必须是 accent，而不是"实心灰"（F25 / I307）。
 *
 * 同一排工具条上的吸附 / 音高来源激活时都是主题强调色。循环此前是唯一一个
 * 用默认灰实心的开关 —— 用户读到的不是"另一种按钮"，而是"这枚不能用"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiLoopButton } from "./MidiLoopButton";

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

function render(loopEnabled: boolean, loopAvailable = true, onToggle = vi.fn()) {
    act(() => {
        root.render(
            <I18nProvider>
                <AppThemeProvider>
                    <MidiLoopButton
                        tier={0}
                        loopEnabled={loopEnabled}
                        loopAvailable={loopAvailable}
                        onToggle={onToggle}
                        t={t}
                    />
                </AppThemeProvider>
            </I18nProvider>,
        );
    });
    return document.querySelector('[data-toolbar-control="midiLoop"]') as HTMLButtonElement;
}

describe("MIDI 循环开关", () => {
    it("开着时声明 accent 并处于按下态", () => {
        const button = render(true);
        expect(button).toBeTruthy();
        expect(button.dataset.emphasis).toBe("accent");
        expect(button.getAttribute("aria-pressed")).toBe("true");
        expect(button.dataset.hsMidiLoop).toBe("on");
    });

    it("关着时仍是 accent 家族的开关，只是没有按下", () => {
        const button = render(false);
        expect(button.dataset.emphasis).toBe("accent");
        expect(button.getAttribute("aria-pressed")).toBe("false");
        expect(button.dataset.hsMidiLoop).toBe("off");
    });

    it("片段不比内容长时禁用，并把原因写进 tooltip", () => {
        const button = render(false, false);
        expect(button.disabled).toBe(true);
        expect(button.getAttribute("aria-label")).toBe(t("midi_loop_unavailable"));
    });

    it("点击发出唯一一次 toggle", () => {
        const onToggle = vi.fn();
        const button = render(false, true, onToggle);
        act(() => button.click());
        expect(onToggle).toHaveBeenCalledTimes(1);
    });
});
