/**
 * 「打开即给足」（I300）与「只抢一次」（I311）的门禁。
 *
 * 【它防的是什么】编辑器此前从不声明自己需要多大：默认面板 296px、卷帘 90px、
 * 力度行 96px。用户在双击片段之后必须先拉一下分割线，而缩放与滚动是会话状态 ——
 * 每开一个新片段都要重新找位置。
 *
 * 【为什么是纯 store 测试】这条判据完全发生在数据层：`openMidiEditor` 读布局、
 * 可能派发一次 `toggleMaximizeActive`。DOM 里能看到的只是结果，而"为什么这一次
 * 抢了、那一次没抢"只有状态说得清。
 */
import { beforeAll, describe, expect, it } from "vitest";
import { configureStore } from "@reduxjs/toolkit";

import type { RootState } from "../../app/store";
import { registerBuiltinPanels } from "../../components/dock/registerBuiltinPanels";
import { resetPanelRegistryForTests } from "../dock/panelRegistry";
import { createDefaultDockLayout } from "../dock/dockSchema";
import { MAIN_ROOT_ID } from "../dock/dockTypes";
import dockReducer, { toggleMaximizeActive } from "../dock/dockSlice";
import sessionReducer from "../session/sessionSlice";
import keybindingsReducer from "../keybindings/keybindingsSlice";
import interactionReducer from "../session/interactionSlice";
import { DEFAULT_MIDI_EDITOR_SETTINGS } from "./settings";
import { openMidiEditor } from "./openMidiEditor";

/** 默认布局里"下半屏"的高度：col 分割 0.6 + 4px 分隔条。 */
const bottomHalf = (windowHeightPx: number) => (windowHeightPx - 4) * 0.4;

function makeStore(options: { maximizeOnOpen?: boolean } = {}) {
    const layout = createDefaultDockLayout("standalone");
    const dock = { ...dockReducer(undefined, { type: "@@INIT" }), layout };
    const session = {
        ...sessionReducer(undefined, { type: "@@INIT" }),
        midiEditor: {
            ...DEFAULT_MIDI_EDITOR_SETTINGS,
            maximizeOnOpen: options.maximizeOnOpen ?? true,
        },
    };
    return configureStore({
        reducer: {
            dock: dockReducer,
            session: sessionReducer,
            keybindings: keybindingsReducer,
            interaction: interactionReducer,
        },
        preloadedState: { dock, session },
    });
}

type Store = ReturnType<typeof makeStore>;

function open(store: Store, clipId: string, windowHeightPx = 900) {
    openMidiEditor(
        store.dispatch as never,
        () => store.getState() as unknown as RootState,
        clipId,
        null,
        { readRootRect: () => ({ w: 1200, h: windowHeightPx }) },
    );
}

describe("打开即给足（I300）", () => {
    beforeAll(() => {
        resetPanelRegistryForTests();
        registerBuiltinPanels();
    });

    it("默认 900px 窗口（下半屏 358px < 420）⇒ 打开即最大化", () => {
        const store = makeStore();
        open(store, "clip-a");
        const maximized = store.getState().dock.maximized;
        expect(maximized).not.toBeNull();
        expect(maximized?.rootId).toBe(MAIN_ROOT_ID);
    });

    it("窗口够高（1400px ⇒ 下半屏 558px）⇒ 不动布局", () => {
        const store = makeStore();
        open(store, "clip-a", 1400);
        expect(store.getState().dock.maximized).toBeNull();
    });

    it("量不到根矩形 ⇒ 不动布局（宁少给一点，也不抢）", () => {
        const store = makeStore();
        openMidiEditor(
            store.dispatch as never,
            () => store.getState() as unknown as RootState,
            "clip-a",
        );
        expect(store.getState().dock.maximized).toBeNull();
    });

    it("maximizeOnOpen = false ⇒ 只写绑定、不动布局", () => {
        const store = makeStore({ maximizeOnOpen: false });
        open(store, "clip-a");
        expect(store.getState().dock.maximized).toBeNull();
        expect(store.getState().session.midiEditorBinding).toEqual({
            clipId: "clip-a",
            takeId: null,
        });
    });
});

describe("只抢一次（I311）", () => {
    beforeAll(() => {
        resetPanelRegistryForTests();
        registerBuiltinPanels();
    });

    it("在编辑器里换源（再点另一个片段）不会把最大化还原掉", () => {
        const store = makeStore();
        open(store, "clip-a");
        expect(store.getState().dock.maximized).not.toBeNull();
        open(store, "clip-b");
        // 再抢一次会走 toggleMaximizeActive 的"还原"分支 —— 判据就是它还在。
        expect(store.getState().dock.maximized).not.toBeNull();
    });

    it("用户手动还原之后，只要还在编辑器里就不再抢", () => {
        const store = makeStore();
        open(store, "clip-a");
        store.dispatch(toggleMaximizeActive());
        expect(store.getState().dock.maximized).toBeNull();
        open(store, "clip-b");
        expect(store.getState().dock.maximized).toBeNull();
    });

    it("切走再回来是**新的一次打开**，仍然按 I300 给足", () => {
        const store = makeStore();
        open(store, "clip-a");
        store.dispatch(toggleMaximizeActive());
        // 用户去时间轴点了一下（活动窗体不再是编辑器）。
        store.dispatch({ type: "dock/focusForm", payload: "timeline" });
        open(store, "clip-b");
        expect(store.getState().dock.maximized).not.toBeNull();
    });

    it("绑定永远写进 session，不写进布局", () => {
        const store = makeStore();
        open(store, "clip-a", 1400);
        const layout = store.getState().dock.layout;
        for (const form of Object.values(layout.forms)) {
            expect(form.props).toBeUndefined();
            expect(form.title).toBeUndefined();
        }
        expect(store.getState().session.midiEditorBinding).toEqual({
            clipId: "clip-a",
            takeId: null,
        });
    });
});

describe("下半屏高度的算法与面板门槛自洽", () => {
    it("900px 窗口的下半屏确实低于 420，1400px 的确实高于 420", () => {
        expect(bottomHalf(900)).toBeLessThan(420);
        expect(bottomHalf(1400)).toBeGreaterThan(420);
    });
});
