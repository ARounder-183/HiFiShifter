// @vitest-environment jsdom
/**
 * 「界面线程卡住过」的横幅：读数必须能被用户看见、能被关掉，且两种来源各说各的话。
 *
 * 【为什么值得一条用例】这条横幅存在的理由正是"日志里有、屏幕上没有"那个断层。
 * 它一旦静默失效，症状会**回到**"插件坏了"—— 而那正是这一轮要消灭的误判。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { I18nProvider } from "../../i18n/I18nProvider";
import { AppThemeProvider } from "../../theme/AppThemeProvider";
import { UiHealthNotice } from "./UiHealthNotice";
import {
    blockSeconds,
    dismissUiBlock,
    reportUiBlock,
    resetUiBlockReportForTests,
} from "../../services/uiHealth";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let container: HTMLDivElement;
let root: Root;

const LOCALE_KEY = "hifishifter.locale";

beforeEach(() => {
    localStorage.setItem(LOCALE_KEY, "en-US");
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    container.remove();
    document.body.innerHTML = "";
    localStorage.removeItem(LOCALE_KEY);
    resetUiBlockReportForTests();
    vi.restoreAllMocks();
});

async function render() {
    await act(async () =>
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <UiHealthNotice />
                </I18nProvider>
            </AppThemeProvider>,
        ),
    );
}

test("no reading means no banner", async () => {
    await render();
    expect(container.querySelector('[role="status"]')).toBeNull();
});

test("a stall in this session says how many seconds", async () => {
    reportUiBlock({ kind: "stall", stage: "pianoroll.assemble", elapsedMs: 36998, at: 1 });
    await render();
    const notice = container.querySelector('[role="status"]');
    expect(notice).toBeTruthy();
    const text = notice?.textContent ?? "";
    expect(text).toContain("unresponsive");
    // 36 998 ms ⇒ 37 秒。
    expect(text).toContain("37 seconds");
});

test("a hang from the previous session names the stage", async () => {
    reportUiBlock({ kind: "hang", stage: "pianoroll.assemble", elapsedMs: 12000, at: 1 });
    await render();
    const text = container.querySelector('[role="status"]')?.textContent ?? "";
    expect(text).toContain("froze in the last session");
    expect(text).toContain("pianoroll.assemble");
});

test("dismissing removes the banner", async () => {
    reportUiBlock({ kind: "stall", stage: "idle", elapsedMs: 5000, at: 1 });
    await render();
    const button = container.querySelector("button");
    expect(button).toBeTruthy();
    await act(async () => button?.click());
    expect(container.querySelector('[role="status"]')).toBeNull();
    expect(dismissUiBlock).toBeTypeOf("function");
});

test("seconds round up and never go below one", () => {
    expect(blockSeconds(1)).toBe(1);
    expect(blockSeconds(1200)).toBe(2);
    expect(blockSeconds(36_998)).toBe(37);
});
