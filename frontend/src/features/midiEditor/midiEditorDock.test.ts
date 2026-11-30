/**
 * MIDI 编辑器的**停靠落点、多实例与标题**回归测试。
 *
 * 【它防的是什么】
 *
 * 1. 面板没有声明 defaultPlacement.tabWith 时，openPanelInLayout 取
 *    { side: "center" }，placeForm 于是并入**主标签组**（独立 App 里就是时间轴
 *    那一组）—— 用户双击 MIDI 片段后，编辑器出现在"时间轴"旁边。
 * 2. 复用规则写成"任意可见 MIDI 窗体就改绑"时，打开片段 B 会把 A 的编辑器**变成**
 *    B（A 上刚排的音符"消失"）。
 * 3. 标题写进 form.title 时，用户改名会被下一次打开覆盖。
 *
 * 三条都是纯数据层的事，因此全部在 node 里用真实的 store 验证。
 */

import { describe, expect, it, beforeAll } from "vitest";
import { configureStore } from "@reduxjs/toolkit";

import {
    PANEL_MIDI_EDITOR,
    PANEL_PARAM_EDITOR,
    registerBuiltinPanels,
} from "../../components/dock/registerBuiltinPanels";
import { getPanel, resetPanelRegistryForTests } from "../../features/dock/panelRegistry";
import { midiEditorTitle, openMidiEditor } from "./openMidiEditor";
import type { RootState } from "../../app/store";
import dockReducer from "../dock/dockSlice";
import sessionReducer from "../session/sessionSlice";
import keybindingsReducer from "../keybindings/keybindingsSlice";
import interactionReducer from "../session/interactionSlice";
import { createDefaultDockLayout } from "../dock/dockSchema";
import { displayTitleOf } from "../dock/dockPanel";

describe("MIDI 音符编辑器的默认落点", () => {
    beforeAll(() => {
        resetPanelRegistryForTests();
        registerBuiltinPanels();
    });

    it("与参数编辑器同组（tabWith）", () => {
        const panel = getPanel(PANEL_MIDI_EDITOR);
        expect(panel).not.toBeNull();
        expect(panel?.defaultPlacement?.side).toBe("center");
        expect(panel?.defaultPlacement?.tabWith).toBe(PANEL_PARAM_EDITOR);
    });

    it("面板 id 稳定（持久化布局里它就是键）", () => {
        expect(PANEL_MIDI_EDITOR).toBe("midiEditor");
    });

    it("可多实例、可拆独立窗口", () => {
        const panel = getPanel(PANEL_MIDI_EDITOR);
        expect(panel?.singleton).toBe(false);
        expect(panel?.detachable).toBe(true);
    });
});

describe("midiEditorTitle", () => {
    it("没有片段时只用面板名", () => {
        expect(midiEditorTitle("MIDI 音符编辑器", "", "", 1)).toBe("MIDI 音符编辑器");
    });

    it("单 take 时是「面板名 · 片段名」", () => {
        expect(midiEditorTitle("MIDI 音符编辑器", "函数", "Take 1", 1)).toBe(
            "MIDI 音符编辑器 · 函数",
        );
    });

    it("多 take 且 take 名与片段名不同才追加（避免「函数 · 函数」）", () => {
        expect(midiEditorTitle("MIDI 音符编辑器", "函数", "Take 2", 3)).toBe(
            "MIDI 音符编辑器 · 函数（Take 2）",
        );
        expect(midiEditorTitle("MIDI 音符编辑器", "函数", "函数", 3)).toBe(
            "MIDI 音符编辑器 · 函数",
        );
        expect(midiEditorTitle("MIDI 音符编辑器", "函数", "", 3)).toBe("MIDI 音符编辑器 · 函数");
    });

    it("英文用半角括号", () => {
        expect(midiEditorTitle("MIDI Note Editor", "Fn", "Take 2", 2, " (", ")")).toBe(
            "MIDI Note Editor · Fn (Take 2)",
        );
    });
});

/** 最小 store：停靠 + 会话 + 键位 + 交互（面板会读它们，本组只验证停靠层）。 */
function makeStore() {
    const layout = createDefaultDockLayout("standalone");
    // 用 reducer 自己的初值再覆盖 layout：手写一个残缺的 preloadedState 会与
    // DockState 的必填字段（mode / settings / hydrated…）分叉。
    const dock = { ...dockReducer(undefined, { type: "@@INIT" }), layout };
    return configureStore({
        reducer: {
            dock: dockReducer,
            session: sessionReducer,
            keybindings: keybindingsReducer,
            interaction: interactionReducer,
        },
        preloadedState: { dock },
    });
}

type Store = ReturnType<typeof makeStore>;

function openAt(store: Store, clipId: string, takeId?: string) {
    openMidiEditor(
        store.dispatch as never,
        () => store.getState() as unknown as RootState,
        clipId,
        takeId ?? null,
    );
}

function midiForms(store: Store) {
    const layout = store.getState().dock.layout;
    return layout.order.filter((id) => layout.forms[id]?.panelId === PANEL_MIDI_EDITOR);
}

describe("一个片段一个实例", () => {
    beforeAll(() => {
        resetPanelRegistryForTests();
        registerBuiltinPanels();
    });

    it("同一个片段再次打开只聚焦，不新建", () => {
        const store = makeStore();
        openAt(store, "clip-a");
        const first = midiForms(store);
        expect(first).toHaveLength(1);
        openAt(store, "clip-a");
        expect(midiForms(store)).toEqual(first);
    });

    it("不同片段各开一个实例，活动标签跟着切换", () => {
        const store = makeStore();
        openAt(store, "clip-a");
        openAt(store, "clip-b");
        const forms = midiForms(store);
        expect(forms).toHaveLength(2);
        // 第二个实例必须成为活动标签 —— 否则界面停在第一个上。
        expect(store.getState().dock.activeFormId).toBe(forms[1]);
        expect(store.getState().dock.layout.forms[forms[1]!]?.props?.clipId).toBe("clip-b");
    });

    it("再打开第一个片段时聚焦它，不新建", () => {
        const store = makeStore();
        openAt(store, "clip-a");
        openAt(store, "clip-b");
        const forms = midiForms(store);
        openAt(store, "clip-a");
        expect(midiForms(store)).toEqual(forms);
        expect(store.getState().dock.activeFormId).toBe(forms[0]);
    });
});

describe("标题优先级", () => {
    beforeAll(() => {
        resetPanelRegistryForTests();
        registerBuiltinPanels();
    });

    it("autoTitle 参与显示，用户 title 永远优先", () => {
        const store = makeStore();
        openAt(store, "clip-a");
        const formId = midiForms(store)[0]!;
        store.dispatch({
            type: "dock/setFormAutoTitle",
            payload: { formId, title: "MIDI 音符编辑器 · 函数" },
        });
        const translate = (key: string) => key;
        expect(displayTitleOf(store.getState().dock.layout, formId, translate as never)).toBe(
            "MIDI 音符编辑器 · 函数",
        );

        store.dispatch({ type: "dock/renameForm", payload: { formId, title: "主旋律" } });
        expect(displayTitleOf(store.getState().dock.layout, formId, translate as never)).toBe(
            "主旋律",
        );

        // 清空用户标题 → 派生标题回来。
        store.dispatch({ type: "dock/renameForm", payload: { formId, title: "   " } });
        expect(displayTitleOf(store.getState().dock.layout, formId, translate as never)).toBe(
            "MIDI 音符编辑器 · 函数",
        );
    });

    it("autoTitle 为空时回落到注册表标题", () => {
        const store = makeStore();
        openAt(store, "clip-a");
        const formId = midiForms(store)[0]!;
        const translate = (key: string) => key;
        expect(displayTitleOf(store.getState().dock.layout, formId, translate as never)).toBe(
            "panel_midi_editor",
        );
    });
});
