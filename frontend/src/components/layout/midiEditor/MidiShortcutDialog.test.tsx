// @vitest-environment jsdom
/**
 * 快捷键参考表（F-09）。
 *
 * 【要钉死什么】表里出现的每一行都必须是**当前真的能按**的：有绑定的命令才出现，
 * 键位文本与键位表逐字一致，顺序按用户看到的文字排（不是按命令名）。一张"参考表"
 * 列出 `（无）` 只是在告诉用户"这里曾经有一条命令"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiShortcutDialog } from "./MidiShortcutDialog";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

const t = (key: keyof typeof enUS) => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_m, name: string) => String(vars[name] ?? ""));

function mount(labels: Record<string, string>) {
    act(() => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiShortcutDialog labels={labels} onClose={vi.fn()} t={t} tVars={tVars} />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
    /*
     * `AppDialog` 渲染在 portal 里（Radix Dialog）—— 查 `document.body`，不是宿主
     * 节点。查宿主会得到一棵空树，而"空树"看起来恰好和"没有绑定"一样。
     */
    return document.body;
}

test("只列有绑定的命令，键位文本原样显示", () => {
    const el = mount({ quantize: "Q", nudgeLeft: "←" });
    const rows = el.querySelectorAll("[data-hs-midi-shortcut]");
    expect(rows).toHaveLength(2);
    const text = el.textContent ?? "";
    expect(text).toContain("Q");
    expect(text).toContain("←");
    expect(text).toContain(String(enUS.midi_quantize));
});

test("没有任何绑定时给出空态（不是一张空表）", () => {
    const el = mount({});
    expect(el.querySelectorAll("[data-hs-midi-shortcut]")).toHaveLength(0);
    expect(el.textContent ?? "").toContain(String(enUS.midi_shortcuts_empty));
});

test("按标签排序，而不是按命令名", () => {
    const el = mount({ nudgeLeft: "1", quantize: "2", delete: "3" });
    const rows = [...el.querySelectorAll<HTMLElement>("[data-hs-midi-shortcut]")];
    const labels = rows.map((row) => row.firstElementChild?.textContent ?? "");
    const sorted = [...labels].sort((a, b) => a.localeCompare(b));
    expect(labels).toEqual(sorted);
});
