// @vitest-environment jsdom
/**
 * 和弦对话框：**Enter 执行插入，不执行取消**（F23 / I421）。
 *
 * 【为什么必须用真实对话框壳】这条缺陷不在按钮的 onClick 里 —— 两个回调都写得对。
 * 错的是**顺序**：`AppDialog` 把最后一个非 danger 的 end 动作当成 Enter 的默认
 * 动作；插入排在取消前面时，用户按最自然的键得到"什么都没发生"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiChordDialog } from "./MidiChordDialog";
import type { MidiNote } from "../../../features/midiEditor/types";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
if ((globalThis as { ResizeObserver?: unknown }).ResizeObserver === undefined) {
    (globalThis as { ResizeObserver: unknown }).ResizeObserver = class {
        observe(): void {}
        unobserve(): void {}
        disconnect(): void {}
    };
}

const t = (key: keyof typeof enUS) => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_match, name: string) => String(vars[name] ?? ""));

const selected: MidiNote[] = [
    {
        note: 60,
        startSec: 0,
        endSec: 1,
        velocity: 100,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    },
];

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

function render(onInsert = vi.fn(), onClose = vi.fn()) {
    act(() => {
        root.render(
            <I18nProvider>
                <AppThemeProvider>
                    <MidiChordDialog
                        preset="major"
                        onPatch={() => undefined}
                        selected={selected}
                        onInsert={onInsert}
                        onClose={onClose}
                        t={t}
                        tVars={tVars}
                    />
                </AppThemeProvider>
            </I18nProvider>,
        );
    });
    const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    expect(dialog).toBeTruthy();
    return { dialog, onInsert, onClose };
}

describe("和弦对话框", () => {
    it("页脚顺序是 [取消] [插入]，插入是主按钮", () => {
        const { dialog } = render();
        const footer = dialog.querySelector(".app-dialog__footer") as HTMLElement;
        expect(footer).toBeTruthy();
        const buttons = Array.from(footer.querySelectorAll("button"));
        expect(buttons.map((button) => (button.textContent ?? "").trim())).toEqual([
            t("cancel"),
            t("midi_chord_insert"),
        ]);
        expect(buttons.at(-1)!.className).toContain("rt-variant-solid");
        expect(buttons[0]!.className).not.toContain("rt-variant-solid");
    });

    it("Enter（表单提交）执行插入，而不是取消", () => {
        const { dialog, onInsert, onClose } = render();
        const form = dialog.querySelector("form") as HTMLFormElement;
        expect(form).toBeTruthy();
        act(() => {
            form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
        });
        expect(onInsert).toHaveBeenCalled();
        expect(onInsert.mock.calls[0]![0].length).toBeGreaterThan(0);
        expect(onClose).toHaveBeenCalled();
    });

    it("没有选中音符时插入禁用，Enter 不提交", () => {
        act(() => {
            root.render(
                <I18nProvider>
                    <AppThemeProvider>
                        <MidiChordDialog
                            preset="major"
                            onPatch={() => undefined}
                            selected={[]}
                            onInsert={() => undefined}
                            onClose={() => undefined}
                            t={t}
                            tVars={tVars}
                        />
                    </AppThemeProvider>
                </I18nProvider>,
            );
        });
        const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
        const form = dialog.querySelector("form") as HTMLFormElement;
        act(() => {
            form.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
        });
        // 表单仍在：空选区时对话框没有被关掉。
        expect(document.querySelector('[role="dialog"]')).toBeTruthy();
    });
});
