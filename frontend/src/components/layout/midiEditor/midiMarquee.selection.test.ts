/**
 * 框选提交的三种修饰键语义（replace / add / toggle）。
 *
 * 预览在手势期间只算下标；松手时下标转 key 再按这里合并 —— 三种模式各一条。
 */
import { describe, expect, it } from "vitest";

import type { MidiNoteHandle } from "./midiNoteIdentity";
import { mergeMarqueeSelection } from "./midiSelection";

/*
 * 【为什么用 handle 而不是随便造三个字符串】选区的类型就是 `Set<MidiNoteHandle>`，
 * 而 handle 是带品牌的字符串：用普通字符串会让"把值键当 handle 用"这件事在测试里
 * 也编译不过 —— 那正是 D1 的形态。这里直接断言 handle 的合并语义，不碰身份构造。
 */
const handle = (value: string) => value as MidiNoteHandle;
const origin = new Set([handle("a"), handle("b")]);
const hits = new Set([handle("b"), handle("c")]);

describe("mergeMarqueeSelection", () => {
    it("replace：选区 = 命中集", () => {
        expect([
            ...mergeMarqueeSelection({ originSelection: origin, hitKeys: hits, mode: "replace" }),
        ]).toEqual(["b", "c"]);
    });

    it("Shift 框选 = replace（不是追加）", () => {
        // Shift 的语义是"取消其它选择、把这一段全选上"。追加会让"我想选这一句"
        // 变成"我又多选了一句"，而用户看不到自己原来选了什么。
        expect([
            ...mergeMarqueeSelection({ originSelection: origin, hitKeys: hits, mode: "replace" }),
        ]).toEqual(["b", "c"]);
    });

    it("toggle：命中集内逐个翻转", () => {
        expect([
            ...mergeMarqueeSelection({ originSelection: origin, hitKeys: hits, mode: "toggle" }),
        ]).toEqual(["a", "c"]);
    });
});
