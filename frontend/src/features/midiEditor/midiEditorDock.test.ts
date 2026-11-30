/**
 * MIDI 编辑器的**单例、绑定与标题**回归测试。
 *
 * 【它防的是什么】
 *
 * 1. 面板声明 `singleton: false` + 每个 `(clipId, takeId)` 一个实例 ⇒ 双击不同片段
 *    越开越多（现场布局里积了 5 个）。
 * 2. 绑定写进 `dock.forms[id].props` ⇒ 跨工程、跨崩溃存活；换工程后旧窗口仍绑着
 *    上个工程的片段，双击新片段只会追加第六个。
 * 3. 标题把派生值写进 `form.title`（用户改名位）⇒ 用户看到 `函数 · 函数`，而且
 *    改派生逻辑永远无效（`displayTitleOf` 的优先级是 title > autoTitle > 注册表）。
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
import { openMidiEditor } from "./openMidiEditor";
import type { RootState } from "../../app/store";
import dockReducer from "../dock/dockSlice";
import sessionReducer from "../session/sessionSlice";
import keybindingsReducer from "../keybindings/keybindingsSlice";
import interactionReducer from "../session/interactionSlice";
import { createDefaultDockLayout, migrateDockLayout } from "../dock/dockSchema";
import { displayTitleOf } from "../dock/dockPanel";
import { DOCK_LAYOUT_SCHEMA, type DockLayout } from "../dock/dockTypes";

describe("MIDI 音符编辑器面板声明", () => {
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

    it("**单例**、可拆独立窗口", () => {
        const panel = getPanel(PANEL_MIDI_EDITOR);
        expect(panel?.singleton).toBe(true);
        expect(panel?.detachable).toBe(true);
    });
});

/** 最小 store：停靠 + 会话 + 键位 + 交互（面板会读它们，本组只验证停靠层）。 */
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

describe("一个窗口，换源不换窗", () => {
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

    it("不同片段复用同一个窗体，绑定跟着换", () => {
        const store = makeStore();
        openAt(store, "clip-a");
        const forms = midiForms(store);
        openAt(store, "clip-b");
        expect(midiForms(store)).toEqual(forms);
        expect(store.getState().session.midiEditorBinding).toEqual({
            clipId: "clip-b",
            takeId: null,
        });
        // 绑定**不**写进布局：窗口只描述"在哪、多大"。
        expect(store.getState().dock.layout.forms[forms[0]!]?.props).toBeUndefined();
    });

    it("绑定属于会话：打开片段只写 session，不写 form.title / autoTitle / props", () => {
        const store = makeStore();
        openAt(store, "clip-a", "take-2");
        const formId = midiForms(store)[0]!;
        const form = store.getState().dock.layout.forms[formId]!;
        expect(form.title).toBeUndefined();
        expect(form.autoTitle).toBeUndefined();
        expect(form.props).toBeUndefined();
        expect(store.getState().session.midiEditorBinding).toEqual({
            clipId: "clip-a",
            takeId: "take-2",
        });
    });

    it("标题永远只是面板名（不含内容、不含 ·）", () => {
        const store = makeStore();
        openAt(store, "clip-a");
        const formId = midiForms(store)[0]!;
        const translate = (key: string) => key;
        expect(displayTitleOf(store.getState().dock.layout, formId, translate as never)).toBe(
            "panel_midi_editor",
        );
    });
});

/** 现场那份 v2 布局的最小复刻：5 个 MIDI 窗体 + 一个 `函数 · 函数` 标题。 */
function legacyFiveMidiLayout(): Record<string, unknown> {
    const forms: Record<string, Record<string, unknown>> = {
        timeline: { id: "timeline", panelId: "timeline", float: null, floating: false },
        paramEditor: { id: "paramEditor", panelId: "paramEditor", float: null, floating: false },
    };
    const tabs = ["paramEditor"];
    for (let index = 1; index <= 5; index += 1) {
        const id = index === 1 ? "midiEditor" : `midiEditor:${index}`;
        forms[id] = {
            id,
            panelId: "midiEditor",
            float: null,
            floating: false,
            props: { clipId: `clip_${index}`, takeId: null },
            autoTitle: "MIDI 音符编辑器",
            ...(index === 1 ? { title: "函数 · 函数" } : {}),
        };
        tabs.push(id);
    }
    return {
        schema: 2,
        forms,
        order: [
            "timeline",
            "paramEditor",
            "midiEditor",
            "midiEditor:2",
            "midiEditor:3",
            "midiEditor:4",
            "midiEditor:5",
        ],
        floatOrder: [],
        roots: {
            main: {
                t: "split",
                id: "split-1",
                ratio: 0.5,
                a: { t: "tabset", id: "zone-main", tabs: ["timeline"], active: "timeline" },
                b: { t: "tabset", id: "zone-editors", tabs, active: "paramEditor" },
            },
        },
        activeFormId: "midiEditor",
    };
}

function collectTabIds(layout: DockLayout): string[] {
    const out: string[] = [];
    const walk = (node: unknown) => {
        const value = node as { t?: string; tabs?: string[]; a?: unknown; b?: unknown };
        if (!value || typeof value !== "object") return;
        if (value.t === "tabset") out.push(...(value.tabs ?? []));
        else {
            walk(value.a);
            walk(value.b);
        }
    };
    for (const tree of Object.values(layout.roots)) walk(tree);
    return out;
}

describe("布局 v2 → v3", () => {
    beforeAll(() => {
        resetPanelRegistryForTests();
        registerBuiltinPanels();
    });

    it("五个 MIDI 窗体折叠成一个，标题与绑定痕迹全部清空", () => {
        const migrated = migrateDockLayout(legacyFiveMidiLayout()) as Record<string, unknown>;
        expect(migrated.schema).toBe(DOCK_LAYOUT_SCHEMA);
        expect(DOCK_LAYOUT_SCHEMA).toBe(3);
        const forms = migrated.forms as Record<string, Record<string, unknown>>;
        const midiIds = Object.keys(forms).filter((id) => forms[id]?.panelId === "midiEditor");
        expect(midiIds).toEqual(["midiEditor"]);
        expect(forms.midiEditor?.title).toBeUndefined();
        expect(forms.midiEditor?.autoTitle).toBeUndefined();
        expect(forms.midiEditor?.props).toBeUndefined();
        // 其它面板逐字不变。
        const before = legacyFiveMidiLayout().forms as Record<string, unknown>;
        expect(forms.timeline).toEqual(before.timeline);
        expect(forms.paramEditor).toEqual(before.paramEditor);
        const order = migrated.order as string[];
        expect(order).toContain("timeline");
        expect(order).toContain("paramEditor");
        expect(order).not.toContain("midiEditor:2");
    });

    it("树里只剩一个 MIDI 标签", () => {
        const migrated = migrateDockLayout(legacyFiveMidiLayout()) as Record<string, unknown>;
        const layout = migrated as unknown as DockLayout;
        const tabs = collectTabIds(layout);
        expect(tabs.filter((id) => id === "midiEditor")).toHaveLength(1);
        expect(tabs.filter((id) => id.startsWith("midiEditor:"))).toHaveLength(0);
    });

    it("用户真的改过名也清空（旧版无法区分派生与改名）", () => {
        const raw = legacyFiveMidiLayout();
        const forms = raw.forms as Record<string, Record<string, unknown>>;
        forms.midiEditor = { ...forms.midiEditor, title: "我的编辑器" };
        const migrated = migrateDockLayout(raw) as Record<string, unknown>;
        const next = migrated.forms as Record<string, Record<string, unknown>>;
        expect(next.midiEditor?.title).toBeUndefined();
    });

    it("幂等：已经是 v3 的布局再跑一次原样返回", () => {
        const once = migrateDockLayout(legacyFiveMidiLayout());
        const twice = migrateDockLayout(once);
        expect(twice).toEqual(once);
    });
});
