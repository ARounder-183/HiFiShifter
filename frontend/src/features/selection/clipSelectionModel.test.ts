import { describe, expect, it } from "vitest";

import {
    EMPTY_CLIP_SELECTION,
    clearClipSelection,
    isClipSelected,
    mergeClipSelection,
    normalizeClipSelection,
    replaceClipSelection,
    selectClipRange,
    selectOnlyClip,
    toggleClipInSelection,
} from "./clipSelectionModel";

describe("normalizeClipSelection", () => {
    it("去重并保持顺序", () => {
        const next = normalizeClipSelection({
            ids: ["a", "b", "a"],
            primaryId: "a",
            intentional: true,
            anchorId: "b",
        });
        expect(next.ids).toEqual(["a", "b"]);
        expect(next.primaryId).toBe("a");
    });

    it("primary 不在集合里时退到末位（不允许「焦点没被选中」）", () => {
        const next = normalizeClipSelection({
            ids: ["a", "b"],
            primaryId: "zzz",
            intentional: true,
            anchorId: null,
        });
        expect(next.primaryId).toBe("b");
    });

    it("空集合必须没有焦点", () => {
        const next = normalizeClipSelection({
            ids: [],
            primaryId: "a",
            intentional: true,
            anchorId: "a",
        });
        expect(next.primaryId).toBeNull();
        expect(next.anchorId).toBeNull();
    });
});

describe("普通点击 / Ctrl 点击 / Shift 范围", () => {
    it("普通点击 = 只选中它，锚点也是它", () => {
        const next = selectOnlyClip("a");
        expect(next.ids).toEqual(["a"]);
        expect(next.primaryId).toBe("a");
        expect(next.anchorId).toBe("a");
        expect(next.intentional).toBe(true);
    });

    it("Ctrl 点击加入：焦点落在新加入的那个", () => {
        const next = toggleClipInSelection(selectOnlyClip("a"), "b");
        expect(next.ids).toEqual(["a", "b"]);
        expect(next.primaryId).toBe("b");
    });

    it("Ctrl 点击移除：焦点落到仍然存在的末位，不会指向已移除的对象", () => {
        const base = replaceClipSelection(["a", "b", "c"]);
        const next = toggleClipInSelection(base, "b");
        expect(next.ids).toEqual(["a", "c"]);
        expect(next.primaryId).toBe("c");
        expect(next.ids).not.toContain("b");
    });

    it("Ctrl 把最后一个也移除 ⇒ 空集合、无焦点（合法状态）", () => {
        const next = toggleClipInSelection(selectOnlyClip("a"), "a");
        expect(next.ids).toEqual([]);
        expect(next.primaryId).toBeNull();
    });

    it("Shift 范围 = 替换当前集合，锚点更新为被点的对象", () => {
        const next = selectClipRange(["a", "b", "c"], "c");
        expect(next.ids).toEqual(["a", "b", "c"]);
        expect(next.primaryId).toBe("c");
        expect(next.anchorId).toBe("c");
    });
});

describe("mergeClipSelection（框选）", () => {
    it("replace：命中集就是结果", () => {
        const next = mergeClipSelection({ origin: ["a"], hits: ["b", "c"], mode: "replace" });
        expect(next.ids).toEqual(["b", "c"]);
    });

    it("toggle：与旧集合做对称差", () => {
        const next = mergeClipSelection({ origin: ["a", "b"], hits: ["b", "c"], mode: "toggle" });
        expect(next.ids).toEqual(["a", "c"]);
    });

    it("toggle 扫过全部已选 ⇒ 空集合（用户报告的「还剩一个」必须消失）", () => {
        const next = mergeClipSelection({
            origin: ["a", "b", "c"],
            hits: ["a", "b", "c"],
            mode: "toggle",
        });
        expect(next.ids).toEqual([]);
        expect(next.primaryId).toBeNull();
    });

    it("空命中 + replace ⇒ 清空", () => {
        const next = mergeClipSelection({ origin: ["a"], hits: [], mode: "replace" });
        expect(next.ids).toEqual([]);
        expect(next.primaryId).toBeNull();
    });
});

describe("clearClipSelection / isClipSelected", () => {
    it("清空后既没有集合也没有焦点", () => {
        expect(clearClipSelection()).toEqual(EMPTY_CLIP_SELECTION);
    });

    it("是否选中只问集合", () => {
        expect(isClipSelected(replaceClipSelection(["a"]), "a")).toBe(true);
        expect(isClipSelected(replaceClipSelection(["a"]), "b")).toBe(false);
    });
});
