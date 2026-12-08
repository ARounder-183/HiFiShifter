/**
 * 力度行的键盘映射（纯函数）。
 *
 * 【为什么值得单独一组】力度行此前只有鼠标路径。映射表抽出来之后，"↑/↓ 改多少、
 * Home/End 设成什么、Enter 开哪个对话框"可以在不渲染面板的情况下逐条钉住。
 */
import { describe, expect, it } from "vitest";

import { velocityKeyEdit, withVelocity } from "./midiVelocityKeyMap";
import type { MidiNote } from "../../../features/midiEditor/types";

const NOTE: MidiNote = {
    startSec: 0,
    endSec: 0.5,
    note: 60,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
};

describe("velocityKeyEdit", () => {
    it("↑/↓ 是 ±1；细调修饰键是 ±10", () => {
        expect(velocityKeyEdit("ArrowUp", false)).toEqual({ kind: "delta", amount: 1 });
        expect(velocityKeyEdit("ArrowDown", false)).toEqual({ kind: "delta", amount: -1 });
        expect(velocityKeyEdit("ArrowUp", true)).toEqual({ kind: "delta", amount: 10 });
        expect(velocityKeyEdit("ArrowDown", true)).toEqual({ kind: "delta", amount: -10 });
    });

    it("Home / End 是 0 / 127（显式动作允许 0，见模块头）", () => {
        expect(velocityKeyEdit("Home", false)).toEqual({ kind: "absolute", value: 0 });
        expect(velocityKeyEdit("End", false)).toEqual({ kind: "absolute", value: 127 });
    });

    it("Enter 打开「固定力度…」", () => {
        expect(velocityKeyEdit("Enter", false)).toEqual({ kind: "dialog" });
    });

    it("withVelocity 允许 0（显式动作），并夹在 0..127", () => {
        expect(withVelocity(NOTE, 0).velocity).toBe(0);
        expect(withVelocity(NOTE, 127).velocity).toBe(127);
        expect(withVelocity(NOTE, 200).velocity).toBe(127);
        expect(withVelocity(NOTE, -5).velocity).toBe(0);
        // 其它字段一律不动（它是"改力度"，不是"换一枚音符"）。
        expect(withVelocity(NOTE, 0)).toEqual({ ...NOTE, velocity: 0 });
    });

    it("其它键一律不接（Tab / 方向键以外的键必须继续往下传）", () => {
        for (const key of [
            "Tab",
            "Delete",
            "Backspace",
            "ArrowLeft",
            "ArrowRight",
            " ",
            "Escape",
        ]) {
            expect(velocityKeyEdit(key, false), key).toBeNull();
        }
    });
});
