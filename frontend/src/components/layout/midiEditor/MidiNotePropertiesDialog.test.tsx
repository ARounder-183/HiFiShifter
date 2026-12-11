// @vitest-environment jsdom
/**
 * 音符属性对话框：**七枚字段一次提交**（D3）。
 *
 * 【它取代了检查器的「音符」页】那一页是逐字段即时提交：改一个和弦的音高与力度
 * 是两次撤销，用户按一次 Ctrl+Z 只退一半。这里钉住三件事：
 *
 * 1. 确定只提交**一次**（一个撤销步），而且多选时音高与起止不被批量改写；
 * 2. 多选时那三枚字段禁用并标 `—`；
 * 3. 取消不提交。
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
import {
    MidiNotePropertiesDialog,
    type MidiNotePropertiesContext,
} from "./MidiNotePropertiesDialog";
import { handlesOfIndices } from "./midiNoteIdentity";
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

function note(overrides: Partial<MidiNote> = {}): MidiNote {
    return {
        note: 60,
        startSec: 0,
        endSec: 1,
        velocity: 100,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
        ...overrides,
    };
}

/**
 * 极简 store：只挂本组件真正读的两个切片。
 *
 * 【为什么需要它】`AppNumberField` 读"精细调整"修饰键（`useFineAdjustModifier`），
 * 而那个 hook 走 `useAppSelector`。少了 Provider，整棵树在第一次渲染就崩 ——
 * 这与"数字字段在面板里能跑"是同一份依赖，不是测试专用的假件。
 */
function createTestStore() {
    return configureStore({
        reducer: { keybindings: keybindingsReducer, session: sessionReducer },
    });
}

let host: HTMLDivElement;
let root: Root;
let store: ReturnType<typeof createTestStore>;

beforeEach(() => {
    store = createTestStore();
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
});

afterEach(() => {
    act(() => root.unmount());
    host.remove();
});

function makeContext(
    notes: readonly MidiNote[],
    indices: readonly number[],
): MidiNotePropertiesContext {
    return {
        notes,
        selection: handlesOfIndices(notes, indices),
        selectedNotes: indices.map((index) => notes[index]!),
        commitNotes: vi.fn(async () => undefined),
        readoutPosition: (sec: number) => sec.toFixed(2) + "s",
        releaseVelocityRoundTrip: true,
        t,
        tVars,
    };
}

function render(ctx: MidiNotePropertiesContext, onClose = vi.fn(), onPatch = vi.fn()) {
    const draft = {
        note: ctx.selectedNotes[0]?.note ?? 60,
        startSec: ctx.selectedNotes[0]?.startSec ?? 0,
        endSec: ctx.selectedNotes[0]?.endSec ?? 1,
        velocity: ctx.selectedNotes[0]?.velocity ?? 100,
        releaseVelocity: 0,
        channel: ctx.selectedNotes[0]?.channel ?? 0,
        muted: false,
    };
    act(() => {
        root.render(
            <Provider store={store}>
                <I18nProvider>
                    <AppThemeProvider>
                        <MidiNotePropertiesDialog
                            dialog={{ kind: "noteProperties", draft }}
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

describe("音符属性对话框", () => {
    it("单枚音符：确定提交一次，七枚字段一起写", () => {
        const notes = [note(), note({ note: 64, startSec: 2, endSec: 3 })];
        const ctx = makeContext(notes, [1]);
        const { dialog, onClose } = render(ctx);
        clickAction(dialog, t("ok"));
        expect(ctx.commitNotes).toHaveBeenCalledTimes(1);
        const [next, indices] = (ctx.commitNotes as unknown as { mock: { calls: unknown[][] } })
            .mock.calls[0] as [MidiNote[], number[]];
        expect(indices).toEqual([1]);
        expect(next[1]!.note).toBe(64);
        // 未被选中的那一枚原样返回（同一个引用）。
        expect(next[0]).toBe(notes[0]);
        expect(onClose).toHaveBeenCalled();
    });

    it("多选：音高与起止禁用，且不被批量改写", () => {
        const notes = [note({ note: 60 }), note({ note: 67 })];
        const ctx = makeContext(notes, [0, 1]);
        const { dialog } = render(ctx);
        const inputs = Array.from(dialog.querySelectorAll("input"));
        // 前三个数字字段是音高 / 起点 / 终点。
        expect(inputs[0]!.disabled).toBe(true);
        expect(inputs[1]!.disabled).toBe(true);
        expect(inputs[2]!.disabled).toBe(true);
        // 混着不同的值 ⇒ 标 —。
        expect(
            dialog.querySelectorAll("[data-hs-midi-note-properties-mixed]").length,
        ).toBeGreaterThan(0);
        clickAction(dialog, t("ok"));
        const [next] = (ctx.commitNotes as unknown as { mock: { calls: unknown[][] } }).mock
            .calls[0] as [MidiNote[]];
        // 两枚音符的音高各自保留。
        expect(next.map((entry) => entry.note)).toEqual([60, 67]);
    });

    it("取消不提交", () => {
        const ctx = makeContext([note()], [0]);
        const { dialog, onClose } = render(ctx);
        clickAction(dialog, t("cancel"));
        expect(ctx.commitNotes).not.toHaveBeenCalled();
        expect(onClose).toHaveBeenCalled();
    });

    it("释放力度不可写回时给一句提示，而不是假装它生效了", () => {
        const ctx = { ...makeContext([note()], [0]), releaseVelocityRoundTrip: false };
        const { dialog } = render(ctx);
        expect(dialog.textContent).toContain(t("midi_note_release_velocity_hint"));
    });

    it("作用域行说出这次改几枚", () => {
        const ctx = makeContext([note(), note({ note: 67 })], [0, 1]);
        const { dialog } = render(ctx);
        const scope = dialog.querySelector("[data-hs-midi-note-properties-scope]");
        expect(scope?.getAttribute("data-hs-midi-note-properties-scope")).toBe("2");
    });
});
