import { describe, expect, it } from "vitest";

import { mergeMarqueeIds, mergeMarqueeIndices } from "./marqueeSelection";

describe("mergeMarqueeIndices", () => {
    it("replace：命中集就是结果", () => {
        expect([
            ...mergeMarqueeIndices({
                origin: new Set([0]),
                hits: new Set([1, 2]),
                mode: "replace",
            }),
        ]).toEqual([1, 2]);
    });

    it("toggle：对称差", () => {
        expect([
            ...mergeMarqueeIndices({
                origin: new Set([0, 1]),
                hits: new Set([1, 2]),
                mode: "toggle",
            }),
        ]).toEqual([0, 2]);
    });

    it("toggle 全命中 ⇒ 空集", () => {
        expect([
            ...mergeMarqueeIndices({
                origin: new Set([0, 1]),
                hits: new Set([0, 1]),
                mode: "toggle",
            }),
        ]).toEqual([]);
    });

    it("空命中 + replace ⇒ 空集", () => {
        expect([
            ...mergeMarqueeIndices({ origin: new Set([0]), hits: new Set(), mode: "replace" }),
        ]).toEqual([]);
    });
});

describe("mergeMarqueeIds（与索引版同构）", () => {
    it("replace 与 toggle 的结果与索引版逐项一致", () => {
        for (const mode of ["replace", "toggle"] as const) {
            const byIndex = [
                ...mergeMarqueeIndices({ origin: new Set([0, 1]), hits: new Set([1, 2]), mode }),
            ];
            const byId = mergeMarqueeIds({ origin: ["a", "b"], hits: ["b", "c"], mode });
            const nameOf = (index: number) => ["a", "b", "c"][index]!;
            expect(byId).toEqual(byIndex.map(nameOf));
        }
    });

    it("保持旧集合顺序，新命中追加在后（末位 = 最后加入的）", () => {
        expect(mergeMarqueeIds({ origin: ["b", "a"], hits: ["c"], mode: "toggle" })).toEqual([
            "b",
            "a",
            "c",
        ]);
    });
});
