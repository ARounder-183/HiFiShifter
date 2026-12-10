// @vitest-environment jsdom
/**
 * 循环开关：激活态必须是 accent，而且**永远可用**（F25 / I307 / I513）。
 *
 * 同一排工具条上的吸附 / 行栈 / 监听激活时都是主题强调色。循环此前是唯一一个
 * 用默认灰实心的开关 —— 用户读到的不是"另一种按钮"，而是"这枚不能用"。
 *
 * 【为什么有一条"恒可用"的用例】旧实现拿 `clip.lengthSec > contentEndSec` 当
 * 可用判据，于是"片段不比内容长"时按钮被禁用并附一句"循环不会有第二次"。
 * 循环是片段容器的**状态** —— 用户画满内容、再打开循环是完全正常的顺序。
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

function render(loopEnabled: boolean, onToggle = vi.fn()) {
    act(() => {
        root.render(
            <I18nProvider>
                <AppThemeProvider>
                    <MidiLoopButton tier={0} loopEnabled={loopEnabled} onToggle={onToggle} t={t} />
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

    it("**恒可用**：没有 disabled，也没有'为什么不能'的 tooltip", () => {
        const button = render(false);
        expect(button.disabled).toBe(false);
        expect(button.getAttribute("aria-label")).toBe(t("midi_loop"));
    });

    it("点击发出唯一一次 toggle", () => {
        const onToggle = vi.fn();
        const button = render(false, onToggle);
        act(() => button.click());
        expect(onToggle).toHaveBeenCalledTimes(1);
    });
});
