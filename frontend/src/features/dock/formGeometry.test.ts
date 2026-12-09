/**
 * 「窗体有多高」的门禁。
 *
 * 【为什么不能靠 DOM】`openMidiEditor` 要在 `openPanel` 之后**同一段同步代码**里
 * 决定要不要最大化，而那一刻 React 还没重渲染 —— `getBoundingClientRect()` 读到的是
 * 上一次布局。表现是一个"差一次"的缺陷。这里断言的是**树 + 根矩形**这条纯路径。
 */
import { describe, expect, it } from "vitest";

import { formRectInRoot } from "./dockTree";
import { DOCK_SPLITTER_PX, type DockLayout, type DockNode } from "./dockTypes";
import { readFormHeightPx } from "./formGeometry";

/** 出厂布局的形状：col 分割 0.6，下半屏是参数编辑器（MIDI 与它同组）。 */
function layoutWithSplit(ratio: number): DockLayout {
    const tree: DockNode = {
        t: "split",
        id: "z1",
        dir: "col",
        ratio,
        fixed: null,
        a: { t: "tabset", id: "z2", tabs: ["timeline"], active: "timeline" },
        b: { t: "tabset", id: "z3", tabs: ["paramEditor", "midiEditor"], active: "midiEditor" },
    };
    return {
        schema: 3,
        roots: { main: tree },
        forms: {
            timeline: { id: "timeline", panelId: "timeline", float: null, floating: false },
            paramEditor: {
                id: "paramEditor",
                panelId: "paramEditor",
                float: null,
                floating: false,
            },
            midiEditor: { id: "midiEditor", panelId: "midiEditor", float: null, floating: false },
            floatingOne: {
                id: "floatingOne",
                panelId: "notebook",
                float: { x: 0, y: 0, w: 420, h: 333 },
                floating: true,
            },
        },
        order: ["timeline", "paramEditor", "midiEditor", "floatingOne"],
        floatOrder: ["floatingOne"],
        gutters: { timelineTrackHeaderPx: 256 },
        tabPosition: "bottom",
        presets: {},
        activePreset: null,
    } as DockLayout;
}

describe("formRectInRoot", () => {
    it("标签组里的每个窗体都拿到整块矩形", () => {
        const layout = layoutWithSplit(0.6);
        const root = { x: 0, y: 0, w: 1200, h: 900 };
        const rect = formRectInRoot(layout.roots.main!, root, "midiEditor", DOCK_SPLITTER_PX);
        const available = 900 - DOCK_SPLITTER_PX;
        expect(rect).not.toBeNull();
        expect(rect!.x).toBe(0);
        expect(rect!.w).toBe(1200);
        expect(rect!.y).toBeCloseTo(available * 0.6 + DOCK_SPLITTER_PX, 6);
        expect(rect!.h).toBeCloseTo(available * 0.4, 6);
    });

    it("不在树里的窗体返回 null", () => {
        const layout = layoutWithSplit(0.6);
        expect(
            formRectInRoot(
                layout.roots.main!,
                { x: 0, y: 0, w: 1200, h: 900 },
                "nope",
                DOCK_SPLITTER_PX,
            ),
        ).toBeNull();
    });

    it("折叠的标签组只占 collapsedPx", () => {
        const tree: DockNode = {
            t: "tabset",
            id: "z1",
            tabs: ["midiEditor"],
            active: "midiEditor",
            collapsed: true,
            collapsedPx: 24,
        };
        expect(formRectInRoot(tree, { x: 0, y: 0, w: 1200, h: 900 }, "midiEditor", 4)).toEqual({
            x: 0,
            y: 0,
            w: 1200,
            h: 24,
        });
    });
});

describe("readFormHeightPx", () => {
    it("停靠窗体：高度来自树 + 根矩形（不读 DOM）", () => {
        const layout = layoutWithSplit(0.6);
        const height = readFormHeightPx(layout, "midiEditor", () => ({ w: 1200, h: 900 }));
        expect(height).toBeCloseTo((900 - DOCK_SPLITTER_PX) * 0.4, 6);
    });

    it("根矩形量不到 ⇒ null（调用方据此什么都不做）", () => {
        const layout = layoutWithSplit(0.6);
        expect(readFormHeightPx(layout, "midiEditor", () => null)).toBeNull();
    });

    it("浮窗直接读它记住的几何", () => {
        const layout = layoutWithSplit(0.6);
        expect(readFormHeightPx(layout, "floatingOne", () => null)).toBe(333);
    });

    it("不存在的窗体 ⇒ null", () => {
        const layout = layoutWithSplit(0.6);
        expect(readFormHeightPx(layout, "ghost", () => ({ w: 10, h: 10 }))).toBeNull();
    });

    it("同一个根矩形下，比例不同 ⇒ 高度不同（不是常量）", () => {
        const tall = readFormHeightPx(layoutWithSplit(0.3), "midiEditor", () => ({
            w: 1200,
            h: 900,
        }));
        const short = readFormHeightPx(layoutWithSplit(0.7), "midiEditor", () => ({
            w: 1200,
            h: 900,
        }));
        expect(tall!).toBeGreaterThan(short!);
    });
});
