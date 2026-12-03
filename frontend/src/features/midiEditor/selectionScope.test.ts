/**
 * 选择作用域：隐藏通道的音符**不可被选中**。
 *
 * 隐藏通道此前只约束了命中 / 框选 / 全选三条路径，"反选 / 按音高 / 通道 / 力度 /
 * 长度选择"五条都不过滤掩码 —— 用户隐藏通道 3 之后按"反选"，选区里一半是他看不见
 * 的音符，下一次 Delete 就删掉了它们。
 */
import { describe, expect, it } from "vitest";

import { invertScopedSelection, scopedSelection, selectableIndices } from "./selectionScope";
import type { MidiNote } from "./types";

function note(channel: number): MidiNote {
    return {
        startSec: 0,
        endSec: 0.5,
        note: 60,
        velocity: 100,
        channel,
        muted: false,
        releaseVelocity: 0,
    };
}

const NOTES = [note(0), note(3), note(0), note(3)];

describe("selectableIndices", () => {
    it("隐藏的通道不可选", () => {
        expect(selectableIndices(NOTES, 1 << 0)).toEqual([0, 2]);
        expect(selectableIndices(NOTES, 1 << 3)).toEqual([1, 3]);
    });

    it("全掩码 = 全部可选", () => {
        expect(selectableIndices(NOTES, 0xffff)).toEqual([0, 1, 2, 3]);
    });

    it("越界通道按可见处理（旧数据不得被吞掉）", () => {
        const weird = [note(99)];
        expect(selectableIndices(weird, 0)).toEqual([0]);
    });
});

describe("scopedSelection", () => {
    it("把候选收窄到作用域内，并保持升序", () => {
        expect(scopedSelection(NOTES, 1 << 0, [3, 2, 1, 0])).toEqual([0, 2]);
    });

    it("空候选 → 空结果", () => {
        expect(scopedSelection(NOTES, 0xffff, [])).toEqual([]);
    });
});

describe("invertScopedSelection", () => {
    it("反选只在作用域内取补集（隐藏通道不会被选进来）", () => {
        expect(invertScopedSelection(NOTES, 1 << 0, [0])).toEqual([2]);
    });

    it("全选之后反选为空", () => {
        expect(invertScopedSelection(NOTES, 1 << 0, [0, 2])).toEqual([]);
    });

    it("掩码全空 ⇒ 什么都选不中", () => {
        expect(invertScopedSelection(NOTES, 0, [])).toEqual([]);
    });
});
