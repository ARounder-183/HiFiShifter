/**
 * 框选提交的三种修饰键语义（replace / add / toggle）。
 *
 * 预览在手势期间只算下标；松手时下标转 key 再按这里合并 —— 三种模式各一条。
 */
import { describe, expect, it } from "vitest";

import { mergeMarqueeSelection } from "./midiSelection";

const origin = new Set(["a", "b"]);
const hits = new Set(["b", "c"]);

describe("mergeMarqueeSelection", () => {
    it("replace：选区 = 命中集", () => {
        expect([
            ...mergeMarqueeSelection({ originSelection: origin, hitKeys: hits, mode: "replace" }),
        ]).toEqual(["b", "c"]);
    });

    it("add：并集", () => {
        expect([
            ...mergeMarqueeSelection({ originSelection: origin, hitKeys: hits, mode: "add" }),
        ]).toEqual(["a", "b", "c"]);
    });

    it("toggle：命中集内逐个翻转", () => {
        expect([
            ...mergeMarqueeSelection({ originSelection: origin, hitKeys: hits, mode: "toggle" }),
        ]).toEqual(["a", "c"]);
    });
});
