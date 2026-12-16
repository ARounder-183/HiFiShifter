/**
 * 读数优先级的 **24 格**逐条断言（I5 的可机械检查形态）。
 *
 * 【为什么逐格】这张表的每一格都是一条交互契约：手势期间悬停不能抢、收尾时"只藏
 * 悬停"必须被忽略、轴列是独立节点。少写一格不会有任何报错，只会让某一个顺序下
 * 气泡停在屏幕上 —— 用户报障的第 1 条正是其中一格。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_READOUT_OWNER_TABLE,
    decideMidiReadoutOwner,
    readoutNodeHiddenBy,
    type MidiReadoutOwner,
    type MidiReadoutRequest,
} from "./midiReadoutOwner";

const OWNERS: readonly MidiReadoutOwner[] = ["none", "gesture", "hover", "axis"];
const REQUESTS: readonly MidiReadoutRequest[] = [
    "showGesture",
    "showHover",
    "showAxis",
    "hideHover",
    "hidePointer",
    "hideAxis",
];

describe("MIDI 读数持有者表", () => {
    it("四个持有者 × 六条请求 = 24 格，一格不缺", () => {
        expect(Object.keys(MIDI_READOUT_OWNER_TABLE).sort()).toEqual([...OWNERS].sort());
        for (const owner of OWNERS) {
            expect(Object.keys(MIDI_READOUT_OWNER_TABLE[owner]).sort()).toEqual(
                [...REQUESTS].sort(),
            );
        }
    });

    it("手势期间悬停与轴列都被忽略（手势赢）", () => {
        expect(decideMidiReadoutOwner("gesture", "showHover")).toBeNull();
        expect(decideMidiReadoutOwner("gesture", "showAxis")).toBeNull();
    });

    it("手势期间 hideHover 被忽略 —— 这是气泡留在屏幕上的那一格（F-01）", () => {
        expect(decideMidiReadoutOwner("gesture", "hideHover")).toBeNull();
    });

    it("手势期间 hidePointer 一定被采纳并交还持有者", () => {
        expect(decideMidiReadoutOwner("gesture", "hidePointer")).toBe("none");
    });

    it("任何持有者都允许被手势读数接管", () => {
        for (const owner of OWNERS) {
            expect(decideMidiReadoutOwner(owner, "showGesture")).toBe("gesture");
        }
    });

    it("悬停读数在 none / hover / axis 下都采纳，在 gesture 下忽略", () => {
        expect(decideMidiReadoutOwner("none", "showHover")).toBe("hover");
        expect(decideMidiReadoutOwner("hover", "showHover")).toBe("hover");
        expect(decideMidiReadoutOwner("axis", "showHover")).toBe("hover");
        expect(decideMidiReadoutOwner("gesture", "showHover")).toBeNull();
    });

    it("轴列读数在 none / axis 下采纳，在 gesture / hover 下忽略", () => {
        expect(decideMidiReadoutOwner("none", "showAxis")).toBe("axis");
        expect(decideMidiReadoutOwner("axis", "showAxis")).toBe("axis");
        expect(decideMidiReadoutOwner("hover", "showAxis")).toBeNull();
        expect(decideMidiReadoutOwner("gesture", "showAxis")).toBeNull();
    });

    it("hideAxis 只在持有者是 axis 时交还持有者（独立节点）", () => {
        expect(decideMidiReadoutOwner("axis", "hideAxis")).toBe("none");
        expect(decideMidiReadoutOwner("gesture", "hideAxis")).toBe("gesture");
        expect(decideMidiReadoutOwner("hover", "hideAxis")).toBe("hover");
    });

    it("隐藏请求幂等：持有者已经是 none 时仍然是 none", () => {
        for (const request of ["hideHover", "hidePointer", "hideAxis"] as const) {
            expect(decideMidiReadoutOwner("none", request)).toBe("none");
        }
    });

    it("每条请求都指向唯一一个节点（不存在的组合返回 null）", () => {
        expect(readoutNodeHiddenBy("hideHover")).toBe("pointer");
        expect(readoutNodeHiddenBy("hidePointer")).toBe("pointer");
        expect(readoutNodeHiddenBy("hideAxis")).toBe("axis");
        for (const request of ["showGesture", "showHover", "showAxis"] as const) {
            expect(readoutNodeHiddenBy(request)).toBeNull();
        }
    });
});
