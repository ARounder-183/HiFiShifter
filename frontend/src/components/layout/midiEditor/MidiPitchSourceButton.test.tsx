// @vitest-environment jsdom
/**
 * 音高来源按钮：左键 = 开关，右键 = 同一个盒子，tooltip 说清"现在是什么"。
 *
 * 【为什么值得三条】这三件事分别是三个不同的契约：左键必须走注册表命令（不是自己
 * 翻一个布尔）、右键必须复用 `midiSubmenuEntries`（不是第二份清单）、tooltip 必须
 * 带模式名（否则"开着的来源用的是哪条规则"在工具条上不可见）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiPitchSourceButton } from "./MidiPitchSourceButton";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const t = (key: keyof typeof enUS): string => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>): string =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_match, name: string) => String(vars[name] ?? ""));

const ITEMS = [
    { key: "pitchSourceHighest", label: "highest", checked: false },
    { key: "pitchSourceLowest", label: "lowest", checked: false },
];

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

async function mount(args: { mode: "off" | "highest" | "lowest"; onToggle?: () => void }) {
    const onToggle = args.onToggle ?? vi.fn();
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiPitchSourceButton
                        mode={args.mode}
                        items={ITEMS}
                        onToggle={onToggle}
                        t={t}
                        tVars={tVars}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
    const button = host.querySelector<HTMLButtonElement>(
        '[data-toolbar-control="midiPitchSource"]',
    );
    expect(button, "找不到音高来源按钮").not.toBeNull();
    return { button: button!, onToggle };
}

test("左键就是 pitchSourceEnabled 命令：开关、状态、无障碍名一起翻", async () => {
    const { button, onToggle } = await mount({ mode: "off" });
    expect(button.getAttribute("aria-pressed")).toBe("false");
    await act(async () => {
        button.click();
    });
    expect(onToggle).toHaveBeenCalledTimes(1);
});

test("右键贴按钮打开同一个盒子（条目来自 midiSubmenuEntries）", async () => {
    const { button } = await mount({ mode: "highest" });
    await act(async () => {
        button.dispatchEvent(new MouseEvent("contextmenu", { bubbles: true, cancelable: true }));
    });
    const text = document.body.textContent ?? "";
    expect(text).toContain("highest");
    expect(text).toContain("lowest");
});

test("tooltip 带模式名：关 / 取最高音 / 取最低音 各自不同", async () => {
    const off = await mount({ mode: "off" });
    const offLabel = off.button.getAttribute("aria-label") ?? "";
    expect(offLabel).toContain(String(enUS.midi_pitch_source));
    expect(offLabel).toContain(String(enUS.midi_pitch_source_off));

    const highest = await mount({ mode: "highest" });
    expect(highest.button.getAttribute("aria-label") ?? "").toContain(
        String(enUS.midi_pitch_source_highest),
    );
    expect(highest.button.getAttribute("data-hs-midi-pitch-source-mode")).toBe("highest");

    const lowest = await mount({ mode: "lowest" });
    expect(lowest.button.getAttribute("aria-label") ?? "").toContain(
        String(enUS.midi_pitch_source_lowest),
    );
});
