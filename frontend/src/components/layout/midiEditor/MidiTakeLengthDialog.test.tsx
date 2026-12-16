// @vitest-environment jsdom
/**
 * 内容长度对话框：**一个数 + 三个预设 + 一次提交**（D4）。
 *
 * 【它取代了检查器「片段」页里那个常驻输入框】那个字段在面板里永远占着一行，
 * 而用户改长度的高频动作是拖标尺手柄 —— 常驻字段只是把"偶尔要精确"变成"永远
 * 看得到"。现在数值只在需要时出现，写路径仍然只有一条。
 *
 * 这里钉住三件事：
 * 1. 确定只提交**一次**，用的是草稿里的那个数；
 * 2. 取消不提交；
 * 3. 三个预设各自走它自己的命令，并且关掉对话框（用户已经在画布上看到结果）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { configureStore } from "@reduxjs/toolkit";
import { Provider } from "react-redux";

import { enUS } from "../../../i18n/en-US";
import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import sessionReducer from "../../../features/session/sessionSlice";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiTakeLengthDialog, type MidiTakeLengthContext } from "./MidiTakeLengthDialog";
import type { MidiEditCommand } from "./midiCommandSpecs";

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

let host: HTMLDivElement;
let root: Root;
let store: ReturnType<typeof createTestStore>;

function createTestStore() {
    return configureStore({
        reducer: { keybindings: keybindingsReducer, session: sessionReducer },
    });
}

beforeEach(() => {
    store = createTestStore();
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
});

afterEach(() => {
    act(() => root.unmount());
    host.remove();
    document.body.innerHTML = "";
});

function makeContext(overrides: Partial<MidiTakeLengthContext> = {}): MidiTakeLengthContext {
    return {
        takeLengthSec: 4,
        commitTakeLength: vi.fn(async () => true),
        writable: true,
        runCommand: vi.fn(),
        readoutTakeLength: (sec: number) => sec.toFixed(2) + "s",
        t,
        tVars,
        ...overrides,
    };
}

function render(ctx: MidiTakeLengthContext, seconds = 4, onClose = vi.fn(), onPatch = vi.fn()) {
    act(() => {
        root.render(
            <Provider store={store}>
                <I18nProvider>
                    <AppThemeProvider>
                        <MidiTakeLengthDialog
                            dialog={{ kind: "takeLength", seconds }}
                            ctx={ctx}
                            onPatch={onPatch}
                            onClose={onClose}
                        />
                    </AppThemeProvider>
                </I18nProvider>
            </Provider>,
        );
    });
    const dialog = document.querySelector('[role="dialog"]') as HTMLElement;
    expect(dialog).toBeTruthy();
    return { dialog, onClose, onPatch };
}

function clickAction(dialog: HTMLElement, label: string) {
    const button = Array.from(dialog.querySelectorAll("button")).find(
        (candidate) => (candidate.textContent ?? "").trim() === label,
    );
    expect(button, "找不到按钮：" + label).toBeTruthy();
    act(() => {
        button!.click();
    });
}

function clickText(dialog: HTMLElement, label: string) {
    const button = Array.from(dialog.querySelectorAll("button")).find((candidate) =>
        (candidate.textContent ?? "").trim().startsWith(label),
    );
    expect(button, "找不到按钮：" + label).toBeTruthy();
    act(() => {
        button!.click();
    });
}

/**
 * 对话框关掉即可，不要求"恰好一次"。
 *
 * 【为什么不数次数】`AppDialog` 的动作按钮在 `onClick` 之后还会自己回调
 * `onOpenChange(false)`（见 ui/Dialog.tsx 的 `autoClose`），因此宿主会收到两次
 * "关掉" —— 两次都幂等。真正要数的次数是**写入**（见每个用例里的
 * `commitTakeLength`），那一条恒为 1。
 */
describe("内容长度对话框", () => {
    it("确定提交一次，用的是草稿里的那个数", () => {
        const ctx = makeContext();
        const { dialog, onClose } = render(ctx, 6.5);
        clickAction(dialog, String(enUS.ok));
        expect(ctx.commitTakeLength).toHaveBeenCalledTimes(1);
        expect(ctx.commitTakeLength).toHaveBeenCalledWith(6.5);
        expect(onClose).toHaveBeenCalled();
    });

    it("取消不提交", () => {
        const ctx = makeContext();
        const { dialog, onClose } = render(ctx);
        clickAction(dialog, String(enUS.cancel));
        expect(ctx.commitTakeLength).not.toHaveBeenCalled();
        expect(onClose).toHaveBeenCalled();
    });

    it("只读时确定不写（但对话框仍然关得掉）", () => {
        const ctx = makeContext({ writable: false });
        const { dialog, onClose } = render(ctx);
        clickAction(dialog, String(enUS.ok));
        expect(ctx.commitTakeLength).not.toHaveBeenCalled();
        expect(onClose).toHaveBeenCalled();
    });

    it("三个预设各自走它自己的命令，并关掉对话框", () => {
        const cases: Array<[keyof typeof enUS, MidiEditCommand]> = [
            ["midi_take_length_to_content", "takeLengthToContent"],
            ["midi_take_length_from_selection", "takeLengthFromSelection"],
            ["midi_take_length_to_playhead", "takeLengthToPlayhead"],
        ];
        for (const [labelKey, command] of cases) {
            const ctx = makeContext();
            const { dialog, onClose } = render(ctx);
            clickText(dialog, String(enUS[labelKey]));
            expect(ctx.runCommand).toHaveBeenCalledWith(command);
            // 预设是"一次点击就完成"，没有第二个确定要按。
            expect(ctx.commitTakeLength).not.toHaveBeenCalled();
            expect(onClose).toHaveBeenCalled();
            act(() => root.unmount());
            root = createRoot(host);
        }
    });
});
