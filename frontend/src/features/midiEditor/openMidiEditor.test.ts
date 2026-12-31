/**
 * 「打开编辑器不改写布局」的门禁。
 *
 * 【它防的是什么】2026-12-09 的版本在面板矮于 420px 时派发 `toggleMaximizeActive`，
 * 而停靠系统的最大化是"整棵树只留当前窗体" —— 双击一条 MIDI 片段、或者往时间轴
 * 拖一个 .mid，时间轴就从工作区里消失了。本产品是人声编辑工具，时间轴是主表面：
 * 这条回归必须被钉住，而不是靠"记得别再加回去"。
 *
 * 【为什么是纯 store 测试】这条判据完全发生在数据层：`openMidiEditor` 写绑定、
 * 开面板、聚焦。DOM 里能看到的只是结果，而"布局到底有没有被改写"只有布局树说得清
 * —— 浏览器验收只能量到"时间轴还在屏幕上"，量不到"分割比例一个都没动"。
 */
import { beforeAll, describe, expect, it } from "vitest";
import { configureStore } from "@reduxjs/toolkit";

import type { RootState } from "../../app/store";
import { registerBuiltinPanels, PANEL_TIMELINE } from "../../components/dock/registerBuiltinPanels";
import { resetPanelRegistryForTests } from "../dock/panelRegistry";
import { createDefaultDockLayout, findVisibleFormForPanel } from "../dock/dockSchema";
import { MAIN_ROOT_ID, type DockNode } from "../dock/dockTypes";
import dockReducer from "../dock/dockSlice";
import sessionReducer from "../session/sessionSlice";
import keybindingsReducer from "../keybindings/keybindingsSlice";
import interactionReducer from "../session/interactionSlice";
import { openMidiEditor } from "./openMidiEditor";

function makeStore() {
    const layout = createDefaultDockLayout("standalone");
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

function open(store: Store, clipId: string, takeId: string | null = null) {
    openMidiEditor(
        store.dispatch as never,
        () => store.getState() as unknown as RootState,
        clipId,
        takeId,
    );
}

/**
 * 布局树的**骨架签名**：分割方向、比例、固定像素。
 *
 * 【为什么不直接比 JSON】打开面板必然会往标签组里加一个 tab —— 那是这一步的
 * **目的**。要钉住的是"除了多一个标签页，树一个数都没变"。
 */
function splitSignature(node: DockNode | undefined): string {
    if (!node) return "";
    if (node.t === "tabset") return "tabset";
    const fixed = node.fixed ? node.fixed.side + ":" + String(node.fixed.px) : "-";
    return (
        "split(" +
        node.dir +
        "|" +
        node.ratio.toFixed(6) +
        "|" +
        fixed +
        ")[" +
        splitSignature(node.a) +
        "," +
        splitSignature(node.b) +
        "]"
    );
}

function mainRoot(store: Store): DockNode | undefined {
    return store.getState().dock.layout.roots[MAIN_ROOT_ID];
}

describe("打开编辑器不改写布局", () => {
    beforeAll(() => {
        resetPanelRegistryForTests();
        registerBuiltinPanels();
    });

    it("默认 900px 窗口（下半屏 358px，比旧门槛 420 矮）⇒ 不最大化", () => {
        const store = makeStore();
        open(store, "clip-a");
        expect(store.getState().dock.maximized).toBeNull();
    });

    it("时间轴仍然在布局里（这正是用户报的那条）", () => {
        const store = makeStore();
        const before = findVisibleFormForPanel(store.getState().dock.layout, PANEL_TIMELINE);
        expect(before).not.toBeNull();
        open(store, "clip-a");
        expect(findVisibleFormForPanel(store.getState().dock.layout, PANEL_TIMELINE)).toBe(before);
    });

    it("分割方向 / 比例 / 固定像素一个都没动", () => {
        const store = makeStore();
        const before = splitSignature(mainRoot(store));
        open(store, "clip-a");
        expect(splitSignature(mainRoot(store))).toBe(before);
    });

    it("面板矮到装不下一行时也不抢（判据里没有「高度」这一项）", () => {
        const store = makeStore();
        const before = splitSignature(mainRoot(store));
        // 旧实现会在这里读根矩形；现在它连读都不读 —— 没有尺寸输入就没有尺寸判据。
        open(store, "clip-a");
        expect(store.getState().dock.maximized).toBeNull();
        expect(splitSignature(mainRoot(store))).toBe(before);
    });

    it("用户自己最大化着的时候，打开编辑器不会把它还原掉", () => {
        const store = makeStore();
        store.dispatch({ type: "dock/toggleMaximizeActive" });
        expect(store.getState().dock.maximized).not.toBeNull();
        open(store, "clip-a");
        // 布局是用户的：他没点还原，谁都不许替他点。
        expect(store.getState().dock.maximized).not.toBeNull();
    });

    it("换源（在编辑器里点另一个片段）同样不动布局", () => {
        const store = makeStore();
        open(store, "clip-a");
        const before = splitSignature(mainRoot(store));
        open(store, "clip-b");
        expect(splitSignature(mainRoot(store))).toBe(before);
        expect(store.getState().session.midiEditorBinding).toEqual({
            clipId: "clip-b",
            takeId: null,
        });
    });

    it("绑定永远写进 session，不写进布局", () => {
        const store = makeStore();
        open(store, "clip-a", "take-1");
        const layout = store.getState().dock.layout;
        for (const form of Object.values(layout.forms)) {
            expect(form.props).toBeUndefined();
            expect(form.title).toBeUndefined();
        }
        expect(store.getState().session.midiEditorBinding).toEqual({
            clipId: "clip-a",
            takeId: "take-1",
        });
    });
});
